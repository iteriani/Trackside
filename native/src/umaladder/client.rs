//! WinHTTP client for uploading Independent Training runs to `training.umaladder.moe/api/runs`.
//!
//! Protocol matches `uma_it_plugin` v1.1.3 and `uma-it-extract.exe`:
//!   - `POST <api_url>/api/runs`
//!   - `Authorization: Bearer <token>`
//!   - `X-Filename: <YYYYMMDDTHHMMSS>_scen<N>_uma<N>.json`
//!   - `Content-Type: application/json`
//!   - Body: raw capture JSON bytes
//!
//! Responses:
//!   - 200 / 201 -> `UploadOutcome::Created { url }`
//!   - 409       -> `UploadOutcome::Duplicate` (already uploaded; treat as success)
//!   - 4xx / 5xx -> `UploadOutcome::HttpError { code, body_snippet }`

#![allow(dead_code)]

use std::ffi::c_void;
use std::ptr;

use windows_sys::Win32::Networking::WinHttp::{
    WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryDataAvailable,
    WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse, WinHttpSendRequest,
    WinHttpSetTimeouts, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE,
    WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
};

const UA: &str = "trackside-umaladder/1.1.3";
const MAX_RESPONSE_BYTES: usize = 256 * 1024;
const TIMEOUT_MS: i32 = 30_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UploadOutcome {
    Created { url: Option<String> },
    Duplicate,
    HttpError { code: u16, body_snippet: String },
    Transport(String),
    NotConfigured,
}

struct Handle(*mut c_void);
impl Drop for Handle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { WinHttpCloseHandle(self.0) };
        }
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_url(url: &str) -> Result<ParsedUrl, String> {
    let cleaned = url.trim();
    let (https, rest) = if let Some(r) = cleaned.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = cleaned.strip_prefix("http://") {
        (false, r)
    } else {
        return Err("URL must start with https:// or http://".into());
    };

    let slash = rest.find('/').unwrap_or(rest.len());
    let host_port = &rest[..slash];
    let path = if slash < rest.len() {
        rest[slash..].to_string()
    } else {
        "/".to_string()
    };

    let (host, port) = if let Some((h, p)) = host_port.rsplit_once(':') {
        let port_n = p.parse::<u16>().map_err(|_| "invalid port in URL".to_string())?;
        (h.to_string(), port_n)
    } else {
        (host_port.to_string(), if https { 443 } else { 80 })
    };

    if host.is_empty() {
        return Err("URL missing host".into());
    }
    if !https && !matches!(host.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1") {
        return Err("plain http:// is only allowed for localhost".into());
    }

    Ok(ParsedUrl {
        https,
        host,
        port,
        path,
    })
}

fn extract_url_field(body: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let u = v.get("url")?.as_str()?.trim();
    if u.starts_with("https://") || u.starts_with("http://") {
        Some(u.to_string())
    } else {
        None
    }
}

fn snippet(body: &str) -> String {
    let clean = body.trim();
    let mut s: String = clean.chars().take(120).collect();
    if clean.chars().count() > 120 {
        s.push('\u{2026}');
    }
    s
}

/// Blocking HTTPS POST to `<api_url>/api/runs`. Always call from a background worker thread.
pub fn upload_run(
    api_url: &str,
    token: &str,
    filename: &str,
    json_body: &[u8],
) -> UploadOutcome {
    let base = api_url.trim().trim_end_matches('/');
    let tok = token.trim();
    if base.is_empty() || tok.is_empty() {
        return UploadOutcome::NotConfigured;
    }

    let endpoint = format!("{base}/api/runs");
    let parsed = match parse_url(&endpoint) {
        Ok(p) => p,
        Err(e) => return UploadOutcome::Transport(e),
    };

    let headers = format!(
        "Authorization: Bearer {tok}\r\nX-Filename: {filename}\r\nContent-Type: application/json\r\n"
    );

    let ua_w = wide(UA);
    let host_w = wide(&parsed.host);
    let path_w = wide(&parsed.path);
    let verb_w = wide("POST");
    let headers_w = wide(&headers);

    unsafe {
        let session = Handle(WinHttpOpen(
            ua_w.as_ptr(),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            ptr::null(),
            ptr::null(),
            0,
        ));
        if session.0.is_null() {
            return UploadOutcome::Transport("WinHttpOpen failed".into());
        }
        WinHttpSetTimeouts(session.0, 10_000, 15_000, TIMEOUT_MS, TIMEOUT_MS);

        let connect = Handle(WinHttpConnect(session.0, host_w.as_ptr(), parsed.port, 0));
        if connect.0.is_null() {
            return UploadOutcome::Transport("WinHttpConnect failed".into());
        }

        let flags = if parsed.https { WINHTTP_FLAG_SECURE } else { 0 };
        let request = Handle(WinHttpOpenRequest(
            connect.0,
            verb_w.as_ptr(),
            path_w.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            flags,
        ));
        if request.0.is_null() {
            return UploadOutcome::Transport("WinHttpOpenRequest failed".into());
        }

        let bptr = if json_body.is_empty() {
            ptr::null()
        } else {
            json_body.as_ptr() as *const c_void
        };
        let blen = json_body.len() as u32;

        if WinHttpSendRequest(
            request.0,
            headers_w.as_ptr(),
            (headers_w.len() - 1) as u32,
            bptr,
            blen,
            blen,
            0,
        ) == 0
        {
            return UploadOutcome::Transport("network send failed (check connection)".into());
        }
        if WinHttpReceiveResponse(request.0, ptr::null_mut()) == 0 {
            return UploadOutcome::Transport("no response from server".into());
        }

        let mut status: u32 = 0;
        let mut slen: u32 = 4;
        WinHttpQueryHeaders(
            request.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            ptr::null(),
            &mut status as *mut u32 as *mut c_void,
            &mut slen,
            ptr::null_mut(),
        );

        let mut resp_bytes = Vec::new();
        loop {
            let mut avail: u32 = 0;
            if WinHttpQueryDataAvailable(request.0, &mut avail) == 0 || avail == 0 {
                break;
            }
            let to_read = (avail as usize).min(MAX_RESPONSE_BYTES.saturating_sub(resp_bytes.len()));
            if to_read == 0 {
                break;
            }
            let mut buf = vec![0u8; to_read];
            let mut read: u32 = 0;
            if WinHttpReadData(
                request.0,
                buf.as_mut_ptr() as *mut c_void,
                to_read as u32,
                &mut read,
            ) == 0
                || read == 0
            {
                break;
            }
            buf.truncate(read as usize);
            resp_bytes.extend_from_slice(&buf);
        }

        let body_str = String::from_utf8_lossy(&resp_bytes);
        match status {
            200 | 201 => UploadOutcome::Created {
                url: extract_url_field(&body_str),
            },
            409 => UploadOutcome::Duplicate,
            code => UploadOutcome::HttpError {
                code: code as u16,
                body_snippet: snippet(&body_str),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_url_handles_https_and_localhost() {
        let p = parse_url("https://training.umaladder.moe/api/runs").unwrap();
        assert!(p.https);
        assert_eq!(p.host, "training.umaladder.moe");
        assert_eq!(p.port, 443);
        assert_eq!(p.path, "/api/runs");

        let local = parse_url("http://127.0.0.1:5000/api/runs").unwrap();
        assert!(!local.https);
        assert_eq!(local.host, "127.0.0.1");
        assert_eq!(local.port, 5000);

        assert!(parse_url("http://example.com/api/runs").is_err());
    }

    #[test]
    fn extract_url_reads_created_response() {
        let body = r#"{"id": 42, "filename": "x.json", "url": "https://training.umaladder.moe/runs/42"}"#;
        assert_eq!(
            extract_url_field(body).as_deref(),
            Some("https://training.umaladder.moe/runs/42")
        );
        assert_eq!(extract_url_field(r#"{"url": "javascript:alert(1)"}"#), None);
    }

    #[test]
    fn upload_returns_not_configured_when_token_empty() {
        assert_eq!(
            upload_run("https://training.umaladder.moe", "", "test.json", b"{}"),
            UploadOutcome::NotConfigured
        );
    }
}
