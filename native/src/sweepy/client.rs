//! WinHTTP client for the Sweepy Brain API (Grand Live & Grand Masters).
//!
//! Protocol-compatible with SweepTosher/umamusume-sweepy (`X-Sweepy-Client: 2.0`,
//! gzip JSON request/response bodies, `X-Sweepy-Async: 1` + `/v1/gm/jobs/{job_id}` polling
//! with progressive backoff on transient 502/503/504 & network failures, automatic
//! `key_exhausted` key refresh via `/v1/keys`).

#![allow(dead_code)]

use std::ffi::c_void;
use std::io::{Read, Write};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value as J};
use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::Networking::WinHttp::{
    WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryDataAvailable,
    WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse, WinHttpSendRequest,
    WinHttpSetOption, WinHttpSetTimeouts, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE,
    WINHTTP_OPTION_REDIRECT_POLICY, WINHTTP_OPTION_REDIRECT_POLICY_NEVER, WINHTTP_QUERY_FLAG_NUMBER,
    WINHTTP_QUERY_STATUS_CODE,
};

const UA: &str = "Trackside-Sweepy/2.0";
const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_READ_CHUNK_BYTES: usize = 64 * 1024;
const GM_JOB_MAX_WAIT_SECS: u64 = 600;

const VALID_BRAIN_OPS: &[&str] = &[
    "rpc_step",
    "race_macro",
    "race_resume_macro",
    "venus_race_macro",
    "terminal_skills",
    "terminal_finish",
];

#[derive(Debug, Clone)]
pub struct BrainError {
    pub message: String,
    pub status_code: Option<u16>,
    pub code: Option<String>,
    pub cancelled: bool,
}

impl BrainError {
    pub fn msg(m: impl Into<String>) -> Self {
        Self {
            message: m.into(),
            status_code: None,
            code: None,
            cancelled: false,
        }
    }

    pub fn cancelled() -> Self {
        Self {
            message: "cancelled".into(),
            status_code: None,
            code: Some("cancelled".into()),
            cancelled: true,
        }
    }

    pub fn http(message: impl Into<String>, status: u16, code: Option<String>) -> Self {
        Self {
            message: message.into(),
            status_code: Some(status),
            code,
            cancelled: false,
        }
    }
}

struct Handle(*mut c_void);
impl Drop for Handle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { WinHttpCloseHandle(self.0) };
        }
    }
}

/// Process-wide WinHTTP session handle. Microsoft documents `WinHttpOpen` HINTERNET session
/// handles as thread-safe and explicitly recommends reusing one per process so HTTP keep-alive
/// connection pooling & TLS session resumption stay warm instead of churning sockets on every
/// 200-500ms `/v1/gm/jobs` poll.
struct SharedSession(*mut c_void);
unsafe impl Send for SharedSession {}
unsafe impl Sync for SharedSession {}

fn shared_session() -> Result<*mut c_void, BrainError> {
    static SESS: OnceLock<SharedSession> = OnceLock::new();
    let ptr = SESS
        .get_or_init(|| {
            let ua = wide(UA);
            let h = unsafe {
                WinHttpOpen(
                    ua.as_ptr(),
                    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                    ptr::null(),
                    ptr::null(),
                    0,
                )
            };
            SharedSession(h)
        })
        .0;
    if ptr.is_null() {
        Err(BrainError::msg("WinHttpOpen failed"))
    } else {
        Ok(ptr)
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_url(url: &str) -> Result<ParsedUrl, BrainError> {
    let cleaned = url.trim();
    let (https, rest) = if let Some(r) = cleaned.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = cleaned.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(BrainError::msg("api_url must start with https:// or http://"));
    };
    let slash = rest.find('/').unwrap_or(rest.len());
    let host_port = &rest[..slash];
    let path = if slash < rest.len() {
        rest[slash..].to_string()
    } else {
        "/".to_string()
    };
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some(after_open) = host_port.strip_prefix('[') {
        let close = after_open
            .find(']')
            .ok_or_else(|| BrainError::msg("unclosed IPv6 host in api_url"))?;
        let h = &after_open[..close];
        let rem = &after_open[close + 1..];
        let p = if rem.is_empty() {
            default_port
        } else if let Some(ps) = rem.strip_prefix(':') {
            ps.parse::<u16>().map_err(|_| BrainError::msg("bad port in api_url"))?
        } else {
            return Err(BrainError::msg("bad host/port in api_url"));
        };
        (h.to_string(), p)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        let port_n = p.parse::<u16>().map_err(|_| BrainError::msg("bad port in api_url"))?;
        (h.to_string(), port_n)
    } else {
        (host_port.to_string(), default_port)
    };
    if host.is_empty() {
        return Err(BrainError::msg("api_url missing host"));
    }
    if !https && !matches!(host.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1") {
        return Err(BrainError::msg("http api_url only allowed for loopback hosts"));
    }
    Ok(ParsedUrl { https, host, port, path })
}

struct RawResp {
    status: u16,
    body: Vec<u8>,
}

fn http_request(
    method: &str,
    url: &str,
    headers: &str,
    body: Option<&[u8]>,
    timeout_ms: i32,
) -> Result<RawResp, BrainError> {
    let parsed = parse_url(url)?;
    let session = shared_session()?;
    let host_w = wide(&parsed.host);
    let path_w = wide(&parsed.path);
    let verb_w = wide(method);
    let headers_w = wide(headers);

    unsafe {
        let connect = Handle(WinHttpConnect(session, host_w.as_ptr(), parsed.port, 0));
        if connect.0.is_null() {
            let err = GetLastError();
            return Err(BrainError::msg(format!("WinHttpConnect failed (err={err})")));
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
            let err = GetLastError();
            return Err(BrainError::msg(format!("WinHttpOpenRequest failed (err={err})")));
        }

        WinHttpSetTimeouts(request.0, 10_000, 15_000, timeout_ms, timeout_ms);

        let policy: u32 = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        WinHttpSetOption(
            request.0,
            WINHTTP_OPTION_REDIRECT_POLICY,
            &policy as *const u32 as *const c_void,
            4,
        );

        let (hptr, hlen) = if headers.is_empty() {
            (ptr::null(), 0u32)
        } else {
            (headers_w.as_ptr(), headers_w.len().saturating_sub(1) as u32)
        };
        let (bptr, blen) = match body {
            Some(b) if !b.is_empty() => {
                let len_u32 = u32::try_from(b.len())
                    .map_err(|_| BrainError::msg("request body too large"))?;
                (b.as_ptr() as *const c_void, len_u32)
            }
            _ => (ptr::null(), 0u32),
        };

        if WinHttpSendRequest(request.0, hptr, hlen, bptr, blen, blen, 0) == 0 {
            let err = GetLastError();
            return Err(BrainError::msg(format!(
                "{method} request failed ({url}): WinHttpSendRequest (err={err})"
            )));
        }
        if WinHttpReceiveResponse(request.0, ptr::null_mut()) == 0 {
            let err = GetLastError();
            return Err(BrainError::msg(format!(
                "{method} request failed ({url}): WinHttpReceiveResponse (err={err})"
            )));
        }

        let mut status: u32 = 0;
        let mut slen: u32 = 4;
        if WinHttpQueryHeaders(
            request.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            ptr::null(),
            &mut status as *mut u32 as *mut c_void,
            &mut slen,
            ptr::null_mut(),
        ) == 0
        {
            let err = GetLastError();
            return Err(BrainError::msg(format!("WinHttpQueryHeaders failed (err={err})")));
        }

        let mut out = Vec::new();
        loop {
            let mut avail: u32 = 0;
            if WinHttpQueryDataAvailable(request.0, &mut avail) == 0 {
                let err = GetLastError();
                return Err(BrainError::msg(format!(
                    "WinHttpQueryDataAvailable failed (err={err})"
                )));
            }
            if avail == 0 {
                break;
            }
            let old_len = out.len();
            if old_len.checked_add(avail as usize).map_or(true, |n| n > MAX_RESPONSE_BYTES) {
                return Err(BrainError::msg("response too large"));
            }
            let to_read = (avail as usize).min(MAX_READ_CHUNK_BYTES);
            out.resize(old_len + to_read, 0);
            let mut read: u32 = 0;
            if WinHttpReadData(
                request.0,
                out[old_len..].as_mut_ptr() as *mut c_void,
                to_read as u32,
                &mut read,
            ) == 0
            {
                let err = GetLastError();
                return Err(BrainError::msg(format!("WinHttpReadData failed (err={err})")));
            }
            out.truncate(old_len + read as usize);
            if read == 0 {
                break;
            }
        }

        Ok(RawResp {
            status: status as u16,
            body: out,
        })
    }
}

/// Plain (non-gzip) HTTPS JSON POST helper reused by the Gemini Strategy Coach.
pub(crate) fn post_json_plain(
    url: &str,
    extra_headers: &str,
    body: &J,
    timeout_ms: i32,
) -> Result<(u16, Vec<u8>), BrainError> {
    let raw = serde_json::to_vec(body).map_err(|e| BrainError::msg(format!("json encode: {e}")))?;
    let mut headers = String::from("Content-Type: application/json\r\nAccept: application/json\r\n");
    if !extra_headers.is_empty() {
        headers.push_str(extra_headers);
        if !headers.ends_with("\r\n") {
            headers.push_str("\r\n");
        }
    }
    let resp = http_request("POST", url, &headers, Some(&raw), timeout_ms)?;
    Ok((resp.status, resp.body))
}

fn gzip_compress(raw: &[u8]) -> Result<Vec<u8>, BrainError> {
    let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 3 + 64), Compression::default());
    enc.write_all(raw).map_err(|e| BrainError::msg(format!("gzip encode: {e}")))?;
    enc.finish().map_err(|e| BrainError::msg(format!("gzip finish: {e}")))
}

fn decode_body_json(raw: &[u8]) -> Result<J, BrainError> {
    if raw.is_empty() {
        return Err(BrainError::msg("empty response body"));
    }
    let decoded_bytes: Vec<u8>;
    let slice: &[u8] = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut dec = GzDecoder::new(raw);
        let mut limited = dec.by_ref().take((MAX_RESPONSE_BYTES + 1) as u64);
        let mut buf = Vec::new();
        limited
            .read_to_end(&mut buf)
            .map_err(|e| BrainError::msg(format!("bad gzip: {e}")))?;
        if buf.len() > MAX_RESPONSE_BYTES {
            return Err(BrainError::msg("response too large after gunzip"));
        }
        decoded_bytes = buf;
        &decoded_bytes
    } else {
        raw
    };
    let parsed: J = serde_json::from_slice(slice).map_err(|e| BrainError::msg(format!("bad json: {e}")))?;
    if !parsed.is_object() {
        return Err(BrainError::msg("response root is not an object"));
    }
    Ok(parsed)
}

/// Parse both `code` and `detail` in a single gunzip + JSON decode pass.
fn error_code_and_detail_from_body(raw: &[u8]) -> (Option<String>, Option<String>) {
    let Ok(parsed) = decode_body_json(raw) else {
        return (None, None);
    };
    let mut code = None;
    for key in ["code", "error"] {
        if let Some(val) = parsed.get(key) {
            if let Some(s) = val.as_str() {
                let t = s.trim();
                if !t.is_empty() {
                    code = Some(t.to_string());
                    break;
                }
            } else if let Some(inner) = val.get("code").and_then(|v| v.as_str()) {
                let t = inner.trim();
                if !t.is_empty() {
                    code = Some(t.to_string());
                    break;
                }
            }
        }
    }
    let detail = parsed.get("detail").and_then(|d| {
        let s = if let Some(s) = d.as_str() {
            s
        } else if let Some(s) = d.get("message").and_then(|v| v.as_str()) {
            s
        } else if let Some(s) = d.get("detail").and_then(|v| v.as_str()) {
            s
        } else {
            return None;
        };
        let compact = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if compact.is_empty() {
            None
        } else {
            Some(compact.chars().take(200).collect())
        }
    });
    (code, detail)
}

fn scenario_seg(scenario_id: i64) -> &'static str {
    if scenario_id == 5 { "gm" } else { "gl" }
}

fn auth_headers(api_key: &str, extra: &str) -> String {
    let mut h = String::from("Accept: application/json\r\nAccept-Encoding: gzip\r\nX-Sweepy-Client: 2.0\r\n");
    if !api_key.trim().is_empty() {
        h.push_str(&format!("Authorization: Bearer {}\r\n", api_key.trim()));
    }
    if !extra.is_empty() {
        h.push_str(extra);
    }
    h
}

fn sleep_cancellable(dur: Duration, cancel: &Arc<AtomicBool>) -> Result<(), BrainError> {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        if cancel.load(Ordering::Relaxed) {
            return Err(BrainError::cancelled());
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(rem.min(Duration::from_millis(50)));
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(BrainError::cancelled());
    }
    Ok(())
}

pub fn meta(api_url: &str, api_key: &str) -> Result<J, BrainError> {
    let url = format!("{}/v1/meta", api_url.trim_end_matches('/'));
    let resp = http_request("GET", &url, &auth_headers(api_key, ""), None, 15_000)?;
    if resp.status != 200 {
        let (code, detail_opt) = error_code_and_detail_from_body(&resp.body);
        let detail = detail_opt.unwrap_or_else(|| format!("meta: HTTP {}", resp.status));
        return Err(BrainError::http(detail, resp.status, code));
    }
    let parsed = decode_body_json(&resp.body)?;
    if parsed.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err(BrainError::msg("meta missing ok"));
    }
    Ok(parsed)
}

pub fn request_new_key(api_url: &str) -> Result<String, BrainError> {
    let url = format!("{}/v1/keys", api_url.trim_end_matches('/'));
    let resp = http_request("POST", &url, &auth_headers("", ""), Some(&[]), 15_000)?;
    if resp.status != 200 {
        let (code, detail_opt) = error_code_and_detail_from_body(&resp.body);
        let detail = detail_opt.unwrap_or_else(|| format!("keys: HTTP {}", resp.status));
        return Err(BrainError::http(detail, resp.status, code));
    }
    let parsed = decode_body_json(&resp.body)?;
    let key = parsed
        .get("api_key")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if key.is_empty() {
        return Err(BrainError::msg("key response missing api_key"));
    }
    Ok(key)
}

pub fn close_career(api_url: &str, api_key: &str, viewer_id_hash: &str, scenario_id: i64) -> Result<J, BrainError> {
    if api_key.trim().is_empty() || viewer_id_hash.trim().is_empty() {
        return Ok(json!({"ok": false}));
    }
    let seg = scenario_seg(scenario_id);
    let url = format!("{}/v1/{seg}/close", api_url.trim_end_matches('/'));
    let raw = serde_json::to_vec(&json!({ "viewer_id_hash": viewer_id_hash }))
        .map_err(|e| BrainError::msg(e.to_string()))?;
    let gz = gzip_compress(&raw)?;
    let hdr = auth_headers(api_key, "Content-Type: application/json\r\nContent-Encoding: gzip\r\n");
    let resp = http_request("POST", &url, &hdr, Some(&gz), 15_000)?;
    if resp.status != 200 {
        let (code, detail_opt) = error_code_and_detail_from_body(&resp.body);
        let detail = detail_opt.unwrap_or_else(|| format!("close: HTTP {}", resp.status));
        return Err(BrainError::http(detail, resp.status, code));
    }
    decode_body_json(&resp.body)
}

fn validate_decision(parsed: J) -> Result<J, BrainError> {
    let op = parsed.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let params_ok = parsed.get("params").map(|v| v.is_object()).unwrap_or(false);
    if !VALID_BRAIN_OPS.contains(&op) || !params_ok {
        return Err(BrainError::msg(format!("bad decision: op={op:?}")));
    }
    Ok(parsed)
}

pub fn decide<FWait, FKey>(
    api_url: &str,
    api_key: &mut String,
    viewer_id_hash: &str,
    state: &J,
    delta: &J,
    options: &J,
    scenario_id: i64,
    cancel: &Arc<AtomicBool>,
    mut on_wait: FWait,
    mut on_key_refresh: FKey,
) -> Result<J, BrainError>
where
    FWait: FnMut(&J),
    FKey: FnMut(&str),
{
    if api_key.trim().is_empty() {
        return Err(BrainError::msg("No Sweepy API key set (open Insert -> Gameplay -> Sweepy Advisor)"));
    }
    if viewer_id_hash.trim().is_empty() {
        return Err(BrainError::msg("viewer_id_hash is empty"));
    }
    let seg = scenario_seg(scenario_id);
    let base = api_url.trim_end_matches('/');
    let url = format!("{base}/v1/{seg}/decide");
    let body_obj = json!({
        "viewer_id_hash": viewer_id_hash,
        "state": state,
        "delta": delta,
        "options": options,
    });
    let raw = serde_json::to_vec(&body_obj).map_err(|e| BrainError::msg(e.to_string()))?;
    let gz = gzip_compress(&raw)?;
    let timeout_ms = if seg == "gm" { 120_000 } else { 20_000 };
    let extra = if seg == "gm" {
        "Content-Type: application/json\r\nContent-Encoding: gzip\r\nX-Sweepy-Async: 1\r\n"
    } else {
        "Content-Type: application/json\r\nContent-Encoding: gzip\r\n"
    };

    let mut refreshed_key = false;
    let mut transient_retries: u32 = 0;
    let resp = loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(BrainError::cancelled());
        }
        let hdr = auth_headers(api_key, extra);
        let r = match http_request("POST", &url, &hdr, Some(&gz), timeout_ms) {
            Ok(r) => r,
            Err(e) => {
                if transient_retries < 2 {
                    transient_retries += 1;
                    let backoff = Duration::from_millis(500 * transient_retries as u64);
                    sleep_cancellable(backoff, cancel)?;
                    continue;
                }
                return Err(BrainError::msg(format!(
                    "decide request failed ({url}): {}",
                    e.message
                )));
            }
        };
        if !refreshed_key && r.status == 403 {
            let (code, _) = error_code_and_detail_from_body(&r.body);
            if code.as_deref() == Some("key_exhausted") {
                refreshed_key = true;
                let new_key = request_new_key(base)?;
                *api_key = new_key.clone();
                on_key_refresh(&new_key);
                continue;
            }
        }
        if matches!(r.status, 502 | 503 | 504) && transient_retries < 2 {
            let (code, _) = error_code_and_detail_from_body(&r.body);
            if !matches!(code.as_deref(), Some("gm_disabled") | Some("scenario_unavailable")) {
                transient_retries += 1;
                let backoff = Duration::from_millis(600 * transient_retries as u64);
                sleep_cancellable(backoff, cancel)?;
                continue;
            }
        }
        break r;
    };

    if resp.status == 202 && seg == "gm" {
        let queued = decode_body_json(&resp.body)?;
        let job_id = queued
            .get("job_id")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if job_id.is_empty() {
            return Err(BrainError::msg("async decide response missing job_id"));
        }
        return poll_gm_job(base, api_key, &job_id, &queued, cancel, &mut on_wait);
    }

    if resp.status != 200 {
        let (code, detail_opt) = error_code_and_detail_from_body(&resp.body);
        if seg == "gm"
            && (resp.status == 404 || (resp.status == 503 && code.as_deref() == Some("gm_disabled")))
        {
            return Err(BrainError::http(
                "Grand Masters endpoint (/v1/gm/decide) is not live on this server yet",
                resp.status,
                Some("scenario_unavailable".into()),
            ));
        }
        let detail = detail_opt.unwrap_or_else(|| format!("decide: HTTP {}", resp.status));
        return Err(BrainError::http(detail, resp.status, code));
    }

    validate_decision(decode_body_json(&resp.body)?)
}

fn poll_gm_job<FWait>(
    base_url: &str,
    api_key: &str,
    job_id: &str,
    initial: &J,
    cancel: &Arc<AtomicBool>,
    on_wait: &mut FWait,
) -> Result<J, BrainError>
where
    FWait: FnMut(&J),
{
    let poll_url = format!("{base_url}/v1/gm/jobs/{job_id}");
    let deadline = Instant::now() + Duration::from_secs(GM_JOB_MAX_WAIT_SECS);
    on_wait(initial);

    let mut transient_errors: u32 = 0;
    let mut poll_idx: u32 = 0;

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(BrainError::cancelled());
        }
        if Instant::now() >= deadline {
            return Err(BrainError::http(
                "GM decision timed out waiting in queue",
                504,
                Some("job_timeout".into()),
            ));
        }
        let wait_ms: u64 = if poll_idx < 3 {
            200
        } else if poll_idx < 8 {
            350
        } else {
            500
        };
        poll_idx += 1;
        sleep_cancellable(Duration::from_millis(wait_ms), cancel)?;

        let resp = match http_request("GET", &poll_url, &auth_headers(api_key, ""), None, 20_000) {
            Ok(r) => r,
            Err(exc) => {
                transient_errors += 1;
                if transient_errors >= 5 {
                    return Err(BrainError::msg(format!(
                        "job poll failed ({poll_url}): {}",
                        exc.message
                    )));
                }
                let backoff_ms = ((800 * transient_errors) as u64).min(4000);
                sleep_cancellable(Duration::from_millis(backoff_ms), cancel)?;
                continue;
            }
        };

        if resp.status == 202 {
            transient_errors = 0;
            if let Ok(info) = decode_body_json(&resp.body) {
                on_wait(&info);
            }
            continue;
        }
        if resp.status == 200 {
            return validate_decision(decode_body_json(&resp.body)?);
        }

        let (code, detail_opt) = error_code_and_detail_from_body(&resp.body);
        if matches!(resp.status, 502 | 503 | 504)
            && !matches!(code.as_deref(), Some("gm_disabled") | Some("scenario_unavailable"))
        {
            transient_errors += 1;
            if transient_errors < 5 {
                let backoff_ms = ((900 * transient_errors) as u64).min(4500);
                sleep_cancellable(Duration::from_millis(backoff_ms), cancel)?;
                continue;
            }
        }
        let detail = detail_opt.unwrap_or_else(|| format!("job poll: HTTP {}", resp.status));
        return Err(BrainError::http(detail, resp.status, code));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_url_supports_https_loopback_and_ipv6_brackets() {
        let u1 = parse_url("https://mayano.top/sweepy/v1/meta").unwrap();
        assert!(u1.https);
        assert_eq!(u1.host, "mayano.top");
        assert_eq!(u1.port, 443);
        assert_eq!(u1.path, "/sweepy/v1/meta");

        let u2 = parse_url("http://127.0.0.1:8787/v1/gm/decide").unwrap();
        assert!(!u2.https);
        assert_eq!(u2.host, "127.0.0.1");
        assert_eq!(u2.port, 8787);

        let u3 = parse_url("http://[::1]:9000/v1/meta").unwrap();
        assert!(!u3.https);
        assert_eq!(u3.host, "::1");
        assert_eq!(u3.port, 9000);
        assert_eq!(u3.path, "/v1/meta");

        let u4 = parse_url("http://[::1]/v1/meta").unwrap();
        assert!(!u4.https);
        assert_eq!(u4.host, "::1");
        assert_eq!(u4.port, 80);

        // Plain HTTP to non-loopback host must be rejected
        assert!(parse_url("http://example.com/v1/meta").is_err());
        assert!(parse_url("http://[2001:db8::1]:80/v1/meta").is_err());
        assert!(parse_url("http://[::1/v1/meta").is_err());
    }

    #[test]
    fn error_code_and_detail_decodes_plain_and_gzip_in_one_pass() {
        let raw = br#"{"code":"key_exhausted","detail":{"message":"  daily   quota reached  "}}"#;
        let (code, detail) = error_code_and_detail_from_body(raw);
        assert_eq!(code.as_deref(), Some("key_exhausted"));
        assert_eq!(detail.as_deref(), Some("daily quota reached"));

        let gz = gzip_compress(raw).unwrap();
        let (code2, detail2) = error_code_and_detail_from_body(&gz);
        assert_eq!(code2.as_deref(), Some("key_exhausted"));
        assert_eq!(detail2.as_deref(), Some("daily quota reached"));
    }

    #[test]
    fn decode_body_json_rejects_oversized_gzip_bomb() {
        let big = vec![b' '; MAX_RESPONSE_BYTES + 128];
        let gz = gzip_compress(&big).unwrap();
        let err = decode_body_json(&gz).unwrap_err();
        assert!(err.message.contains("too large"));
    }
}
