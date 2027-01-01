//! Standalone Pop-Out Desktop Window for Sweepy Advisor (`127.0.0.1` loopback HTTP/1.1).
//!
//! Serves a sleek self-contained dark web app (`web_ui.html`) on `127.0.0.1:17421` (with fallback
//! `17422..=17430`), exposes live telemetry/advice/MCTS/config over `/api/state` and `/api/action`,
//! and launches a borderless Edge/Chrome `--app` desktop window movable anywhere across monitors.
//!
//! Security guarantees:
//!   - Binds strictly to `127.0.0.1` (loopback only) and verifies `peer_addr().ip().is_loopback()`.
//!   - Strictly validates `Content-Length <= 65536` (64 KiB).
//!   - ALWAYS scrubs `api_key`, `account_salt`, and `strategy_coach.api_key` from every JSON response.
//!   - Never accepts or logs secret credentials over HTTP.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use serde_json::{json, Map as JsonMap, Value as J};

use crate::sweepy::autoplay;
use crate::sweepy::gemini::{
    self, AncestorsState, CoachRuntimeStatus, GmPyramid, PaceCheckpoint, BLUEPRINT_PRESETS,
};
use crate::sweepy::memory::{self, TraineeMemory};
use crate::sweepy::{
    aptitude_letter, audit_full_schedule, auto_fit_mile_dirt_schedule, effective_schedule_presets,
    get_config, get_ui_snapshot, j_i64, latest_state_for_guard, load_external_schedule_presets,
    matching_mile_dirt_preset_slug, normalize_preset_slug, reask_now, recent_logs,
    reload_config_from_disk, reset_session, schedule_goal_clashes, update_config,
    validate_schedule_entries, validate_schedule_pick, CustomSchedulePreset,
    ScheduleValidationCtx, SweepyConfig, UiSnapshot,
};

const WEB_UI_HTML: &str = include_str!("web_ui.html");
const PORT_MIN: u16 = 17421;
const PORT_MAX: u16 = 17430;
const MAX_BODY_BYTES: usize = 64 * 1024;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_CONCURRENT_CONNS: usize = 24;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static BOUND_PORT: AtomicU16 = AtomicU16::new(0);
static STARTED: OnceLock<()> = OnceLock::new();
static ACTIVE_CONNS: AtomicUsize = AtomicUsize::new(0);
/// Process-lifetime Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
/// Kept open until `UmamusumePrettyDerby.exe` exits so the OS kernel immediately closes any
/// spawned Edge/Chrome `--app` pop-out window (and all its child processes) on normal quit,
/// Alt+F4, crash, or Task Manager termination.
static POPOUT_JOB: OnceLock<usize> = OnceLock::new();

fn popout_job_handle() -> usize {
    *POPOUT_JOB.get_or_init(|| {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                wlog("CreateJobObjectW failed; pop-out will rely on JS disconnect auto-close");
                return 0;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                wlog("SetInformationJobObject(KILL_ON_JOB_CLOSE) failed; falling back to JS auto-close");
                return 0;
            }
            job as usize
        }
    })
}

fn assign_popout_to_job(child: &Child) -> bool {
    let job = popout_job_handle();
    if job == 0 {
        return false;
    }
    unsafe {
        let ok = windows_sys::Win32::System::JobObjects::AssignProcessToJobObject(
            job as windows_sys::Win32::Foundation::HANDLE,
            child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE,
        );
        ok != 0
    }
}

fn wlog(msg: &str) {
    crate::tools::log(&format!("[sweepy-web] {msg}"));
}

/// Returns the currently bound loopback port (or `0` if not started yet).
pub fn current_port() -> u16 {
    BOUND_PORT.load(Ordering::Acquire)
}

/// Ensures the loopback HTTP server is running and returns its bound port (`17421..=17430`).
pub fn ensure_started() -> u16 {
    STARTED.get_or_init(|| {
        let mut bound: Option<(TcpListener, u16)> = None;
        for port in PORT_MIN..=PORT_MAX {
            let addr = SocketAddr::from(([127, 0, 0, 1], port));
            if let Ok(listener) = TcpListener::bind(addr) {
                bound = Some((listener, port));
                break;
            }
        }
        let Some((listener, port)) = bound else {
            wlog(&format!(
                "Failed to bind loopback server on 127.0.0.1:{PORT_MIN}-{PORT_MAX}"
            ));
            return;
        };
        BOUND_PORT.store(port, Ordering::Release);
        wlog(&format!("Loopback UI server listening on http://127.0.0.1:{port}/"));

        let _ = std::thread::Builder::new()
            .name("trackside-sweepy-web".into())
            .spawn(move || {
                // Small fixed worker pool (4 threads) eliminates ~5,500 OS thread spawns/hour
                // and their process-wide DllMain(DLL_THREAD_ATTACH/DETACH) overhead.
                let (tx, rx) = std::sync::mpsc::sync_channel::<TcpStream>(MAX_CONCURRENT_CONNS);
                let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
                for idx in 0..4usize {
                    let rx_c = std::sync::Arc::clone(&rx);
                    let _ = std::thread::Builder::new()
                        .name(format!("sweepy-web-w{idx}"))
                        .spawn(move || loop {
                            let stream = match rx_c.lock() {
                                Ok(g) => match g.recv() {
                                    Ok(s) => s,
                                    Err(_) => break,
                                },
                                Err(_) => break,
                            };
                            struct ConnGuard;
                            impl Drop for ConnGuard {
                                fn drop(&mut self) {
                                    ACTIVE_CONNS.fetch_sub(1, Ordering::Relaxed);
                                }
                            }
                            let _guard = ConnGuard;
                            handle_connection(stream);
                        });
                }

                for incoming in listener.incoming() {
                    let Ok(stream) = incoming else { continue };
                    let is_loopback = stream
                        .peer_addr()
                        .map(|a| a.ip().is_loopback())
                        .unwrap_or(false);
                    if !is_loopback {
                        continue;
                    }
                    ACTIVE_CONNS.fetch_add(1, Ordering::Relaxed);
                    if let Err(err) = tx.try_send(stream) {
                        ACTIVE_CONNS.fetch_sub(1, Ordering::Relaxed);
                        let s = match err {
                            std::sync::mpsc::TrySendError::Full(s)
                            | std::sync::mpsc::TrySendError::Disconnected(s) => s,
                        };
                        let _ = write_response(
                            &mut &s,
                            503,
                            "Service Unavailable",
                            "text/plain; charset=utf-8",
                            b"Too many concurrent connections",
                        );
                    }
                }
            });
    });
    current_port()
}

/// Opens the standalone Sweepy Advisor desktop pop-out window (Edge/Chrome `--app` mode,
/// falling back to the system default browser) pointed at `http://127.0.0.1:<port>/`.
pub fn open_popout_window() {
    let port = ensure_started();
    if port == 0 {
        wlog("Cannot open pop-out window: loopback server failed to bind");
        return;
    }
    let url = format!("http://127.0.0.1:{port}/");
    let app_arg = format!("--app={url}");
    // Match original in-game HUD width (440px) and exact compact content height (~134px + ~40px frame).
    let size_arg = "--window-size=440,174";
    // Dedicated lightweight profile dir so Edge/Chrome spawns an independent app window that
    // actually honors `--window-size` instead of handing off to an existing full-size browser window.
    let profile_dir = std::env::var("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("trackside-sweepy-app");
    let _ = std::fs::create_dir_all(&profile_dir);
    let profile_arg = format!("--user-data-dir={}", profile_dir.display());

    let candidates: &[&str] = &[
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "chrome.exe",
    ];

    let mut launched = false;
    let mut job_bound = false;
    for &exe in candidates {
        if exe.contains('\\') && !Path::new(exe).is_file() {
            continue;
        }
        let res = Command::new(exe)
            .args([
                app_arg.as_str(),
                size_arg,
                profile_arg.as_str(),
                "--no-first-run",
                "--no-default-browser-check",
                "--noerrdialogs",
                "--disable-extensions",
                "--disable-background-mode",
                "--disable-background-networking",
                "--disable-sync",
                "--disable-component-update",
                "--disable-session-crashed-bubble",
                "--hide-crash-restore-bubble",
                "--disable-features=Translate,msEdgeSidebarV2",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
        if let Ok(child) = res {
            job_bound = assign_popout_to_job(&child);
            launched = true;
            break;
        }
    }

    if !launched {
        let _ = Command::new("cmd.exe")
            .args(["/C", "start", "", &url])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }

    wlog(&format!(
        "Pop-out window opened at {url} (auto_close_job={job_bound})"
    ));
}

/// Launches the pop-out window on a detached background thread AFTER Unity finishes its D3D11
/// swapchain/device init so Edge/Chrome's GPU process never contends with game startup.
pub fn open_popout_window_deferred() {
    static AUTO_OPEN_STARTED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);
    if AUTO_OPEN_STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("sweepy-popout-defer".into())
        .spawn(|| {
            // Wait for Unity to finish creating D3D11 device & presenting (up to 90s cap).
            // Never launch Edge mid-boot while Unity is still initializing D3D11/input.
            let mut waited_ms = 0u64;
            let mut ready = false;
            while waited_ms < 90_000 {
                #[cfg(feature = "banner")]
                let r = crate::intro_player::is_captured() || crate::startup_probe::is_title();
                #[cfg(not(feature = "banner"))]
                let r = waited_ms >= 2_000;
                if r {
                    ready = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(250));
                waited_ms += 250;
            }
            if !ready {
                wlog("Auto-open pop-out skipped: Unity D3D11 not captured within 90s");
                return;
            }
            // Brief settle so Unity presents its first frame uncontested.
            std::thread::sleep(Duration::from_millis(800));
            if get_config().auto_open_popout {
                open_popout_window();
            }
        });
}

// ── Minimal HTTP/1.1 Parser & Dispatcher (zero external crates) ──────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StateQueryOpts {
    pub include_logs: bool,
    pub include_sched: bool,
    pub include_commentary: bool,
    pub include_full: bool,
}

pub(crate) fn parse_query_flag(query: &str, key: &str) -> bool {
    query.split('&').any(|pair| {
        let (k, v) = pair.split_once('=').unwrap_or((pair, "1"));
        k == key && matches!(v, "1" | "true" | "yes")
    })
}

pub(crate) fn parse_state_query_opts(query: &str) -> StateQueryOpts {
    StateQueryOpts {
        include_logs: parse_query_flag(query, "logs"),
        include_sched: parse_query_flag(query, "sched"),
        include_commentary: parse_query_flag(query, "commentary"),
        include_full: parse_query_flag(query, "full"),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HttpParseError {
    BadRequest(&'static str),
    PayloadTooLarge,
}

pub(crate) fn parse_http_request(raw: &[u8]) -> Result<HttpRequest, HttpParseError> {
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or(HttpParseError::BadRequest("incomplete headers"))?;
    let header_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| HttpParseError::BadRequest("invalid utf8 headers"))?;
    let mut lines = header_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or(HttpParseError::BadRequest("missing request line"))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or(HttpParseError::BadRequest("missing method"))?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or(HttpParseError::BadRequest("missing target"))?;
    let (path_s, query_s) = raw_target
        .split_once('?')
        .unwrap_or((raw_target, ""));
    let path = path_s.to_string();
    let query = query_s.to_string();

    let mut content_len: usize = 0;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| HttpParseError::BadRequest("invalid content-length"))?;
                if content_len > MAX_BODY_BYTES {
                    return Err(HttpParseError::PayloadTooLarge);
                }
            }
        }
    }

    let body_start = header_end + 4;
    let body_slice = &raw[body_start..];
    if content_len > 0 && body_slice.len() < content_len {
        return Err(HttpParseError::BadRequest("truncated body"));
    }
    let body = if content_len > 0 {
        body_slice[..content_len].to_vec()
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method,
        path,
        query,
        body,
    })
}

fn read_http_stream(stream: &mut TcpStream) -> Result<HttpRequest, HttpParseError> {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1500)));

    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 2048];
    let mut header_end: Option<usize> = None;
    let mut expected_total: Option<usize> = None;

    loop {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        buf.extend_from_slice(&tmp[..n]);

        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos);
                let hdr_str = std::str::from_utf8(&buf[..pos])
                    .map_err(|_| HttpParseError::BadRequest("invalid utf8 headers"))?;
                let mut clen = 0usize;
                for line in hdr_str.split("\r\n").skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            clen = v
                                .trim()
                                .parse::<usize>()
                                .map_err(|_| HttpParseError::BadRequest("invalid content-length"))?;
                            if clen > MAX_BODY_BYTES {
                                return Err(HttpParseError::PayloadTooLarge);
                            }
                        }
                    }
                }
                expected_total = Some(pos + 4 + clen);
            } else if buf.len() > MAX_HEADER_BYTES {
                return Err(HttpParseError::BadRequest("headers too large"));
            }
        }

        if let Some(total) = expected_total {
            if buf.len() >= total {
                break;
            }
        }
        if buf.len() > MAX_HEADER_BYTES + MAX_BODY_BYTES {
            return Err(HttpParseError::PayloadTooLarge);
        }
    }

    parse_http_request(&buf)
}

fn write_response<W: Write>(
    w: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    w.write_all(header.as_bytes())?;
    w.write_all(body)?;
    w.flush()
}

fn handle_connection(mut stream: TcpStream) {
    let req = match read_http_stream(&mut stream) {
        Ok(r) => r,
        Err(HttpParseError::PayloadTooLarge) => {
            let _ = write_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json; charset=utf-8",
                br#"{"ok":false,"error":"payload too large"}"#,
            );
            return;
        }
        Err(_) => {
            let _ = write_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json; charset=utf-8",
                br#"{"ok":false,"error":"bad request"}"#,
            );
            return;
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = write_response(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                WEB_UI_HTML.as_bytes(),
            );
        }
        ("GET", "/api/state") => {
            let opts = parse_state_query_opts(&req.query);
            let payload = build_live_state_json_opts(opts);
            let bytes = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());
            let _ = write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &bytes,
            );
        }
        ("GET", "/api/schedule_catalog") => {
            let payload = build_schedule_catalog_json();
            let bytes = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());
            let _ = write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &bytes,
            );
        }
        ("POST", "/api/action") => {
            let (status, reason, body) = handle_action_post(&req.body);
            let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec());
            let _ = write_response(
                &mut stream,
                status,
                reason,
                "application/json; charset=utf-8",
                &bytes,
            );
        }
        _ => {
            let _ = write_response(
                &mut stream,
                404,
                "Not Found",
                "application/json; charset=utf-8",
                br#"{"ok":false,"error":"not found"}"#,
            );
        }
    }
}

// ── Live State Serialization (with strict secret scrubbing!) ─────────────────

fn mood_label(mood: i64) -> &'static str {
    match mood {
        1 => "Awful",
        2 => "Bad",
        3 => "Normal",
        4 => "Good",
        5 => "Great",
        _ => "?",
    }
}

fn round2(val: f32) -> f64 {
    ((val as f64) * 100.0).round() / 100.0
}

fn parse_nn_pace_detail(detail: &str) -> (Option<f32>, Option<f32>, Option<(usize, usize)>) {
    let mut v_opt: Option<f32> = None;
    let mut dv_opt: Option<f32> = None;
    let mut bond_opt: Option<(usize, usize)> = None;

    if let Some(rest) = detail.strip_prefix("V ") {
        if let Some(v_tok) = rest.split_whitespace().next() {
            if let Ok(v) = v_tok.parse::<f32>() {
                if v.is_finite() {
                    v_opt = Some(v);
                }
            }
        }
        if let Some(open) = rest.find('(') {
            let after = &rest[open + 1..];
            let dv_tok = after
                .split(|c: char| c == ')' || c.is_whitespace())
                .next()
                .unwrap_or("");
            if let Ok(dv) = dv_tok.parse::<f32>() {
                if dv.is_finite() {
                    dv_opt = Some(dv);
                }
            }
        }
    }

    if let Some(idx) = detail.find("Bond ") {
        let after = &detail[idx + 5..];
        let tok = after.split_whitespace().next().unwrap_or("");
        if let Some((a, b)) = tok.split_once('/') {
            if let (Ok(bonded), Ok(total)) = (a.parse::<usize>(), b.parse::<usize>()) {
                bond_opt = Some((bonded, total));
            }
        }
    }

    (v_opt, dv_opt, bond_opt)
}

fn extract_support_bonds(
    raw_state: Option<&J>,
    anc_partner_pos: Option<i64>,
) -> Option<(usize, usize)> {
    let arr = raw_state?
        .get("chara_info")?
        .get("evaluation_info_array")?
        .as_array()?;
    let mut total = 0usize;
    let mut bonded = 0usize;
    for row in arr {
        let pid = j_i64(row.get("target_id")).max(j_i64(row.get("training_partner_id")));
        if (1..=6).contains(&pid) && anc_partner_pos != Some(pid) {
            total += 1;
            if j_i64(row.get("evaluation")) >= 80 {
                bonded += 1;
            }
        }
    }
    if total > 0 {
        Some((bonded, total))
    } else {
        None
    }
}

/// Builds structured run-pace JSON synchronized with Trackside's `nn_ev::evaluate_nn_run_pace`
/// (Critic V(s) percentile, tier, Door alert, and non-Ancestors support bond progress).
pub(crate) fn build_pace_json(
    cp_opt: Option<&PaceCheckpoint>,
    projected_value: Option<f32>,
    raw_state: Option<&J>,
    anc_partner_pos: Option<i64>,
) -> J {
    let live_bonds = extract_support_bonds(raw_state, anc_partner_pos);

    let Some(cp) = cp_opt else {
        let (bond_bonded, bond_total) = live_bonds.unwrap_or((0, 0));
        return json!({
            "available": false,
            "v": projected_value.map(round2).unwrap_or(0.0),
            "has_v": projected_value.is_some(),
            "v_delta": 0.0,
            "has_v_delta": false,
            "percentile": 50.0,
            "top_pct": 50,
            "tier": "ON PACE",
            "badge_text": "",
            "door_alert": false,
            "is_door_alert": false,
            "summary": "",
            "bond_bonded": bond_bonded,
            "bond_total": bond_total,
            "checkpoint_turn": 0,
            "label": "",
            "verdict": "",
            "headline": "",
            "detail": "",
            "effective_gap": 0,
        });
    };

    let (v_opt, dv_opt, detail_bonds) = parse_nn_pace_detail(&cp.detail);
    let (bond_bonded, bond_total) = live_bonds.or(detail_bonds).unwrap_or((0, 0));

    if cp.verdict == "parent" {
        let v_from_detail = cp
            .detail
            .split('·')
            .map(str::trim)
            .find_map(|seg| seg.strip_prefix("V "))
            .and_then(|tok| tok.split_whitespace().next())
            .and_then(|tok| tok.parse::<f32>().ok())
            .filter(|v| v.is_finite());
        let eff_v = v_opt.or(v_from_detail).or(projected_value);
        let summary = if cp.detail.is_empty() {
            cp.headline.clone()
        } else {
            format!("{} · {}", cp.headline, cp.detail)
        };
        return json!({
            "available": true,
            "v": eff_v.map(round2).unwrap_or(0.0),
            "has_v": eff_v.is_some(),
            "v_delta": 0.0,
            "has_v_delta": false,
            "percentile": 0.0,
            "top_pct": 0,
            "tier": "PARENT",
            "badge_text": cp.headline,
            "door_alert": false,
            "is_door_alert": false,
            "summary": summary,
            "bond_bonded": bond_bonded,
            "bond_total": bond_total,
            "checkpoint_turn": cp.checkpoint_turn,
            "label": cp.label,
            "verdict": cp.verdict,
            "headline": cp.headline,
            "detail": cp.detail,
            "effective_gap": cp.effective_gap,
        });
    }

    let is_nn = v_opt.is_some();
    let eff_v = v_opt.or(projected_value);

    let pct_i64: i64 = if is_nn {
        cp.effective_gap.clamp(1, 99)
    } else {
        match cp.verdict.as_str() {
            "ahead" => 85,
            "on_track" => 55,
            "behind" => 25,
            "restart" => 8,
            _ => 50,
        }
    };
    let percentile = pct_i64 as f32;
    let top_pct: i32 = (100 - pct_i64).clamp(1, 99) as i32;
    let door_alert = cp.verdict == "restart";
    let is_early = cp.verdict == "early";

    // Exact tier classification matching `nn_ev::evaluate_nn_run_pace` thresholds:
    //   - `verdict == "restart"` (Junior structural Door or T36..68 <=12%) => "GLUE" (door_alert)
    //   - `pct >= 80` (Top 20%)                                            => "HIGH-ROLL"
    //   - `pct >= 60` (60th..79th pct, Top 21-40%)                         => "ABOVE AVG"
    //   - `pct >= 35` or (`pct > 25 && verdict != "behind"`)               => "ON PACE"
    //   - `pct <= 12 && !is_early`                                         => "GLUE"
    //   - otherwise (`pct <= 25` Below Pace / `turn >= 69 && pct < 35`)    => "LOW-ROLL"
    let (tier, badge_text) = if door_alert {
        let badge = if pct_i64 <= 35 {
            format!("BOT {pct_i64}% · GLUE / DOOR!")
        } else {
            format!("{pct_i64}% · GLUE / DOOR!")
        };
        ("GLUE", badge)
    } else if pct_i64 >= 80 {
        ("HIGH-ROLL", format!("TOP {top_pct}% · HIGH-ROLL"))
    } else if pct_i64 >= 60 {
        ("ABOVE AVG", format!("TOP {top_pct}% · ABOVE AVG"))
    } else if pct_i64 >= 35 || (pct_i64 > 25 && cp.verdict != "behind") {
        ("ON PACE", format!("{pct_i64}% · ON PACE"))
    } else if pct_i64 <= 12 && !is_early {
        ("GLUE", format!("BOT {pct_i64}% · GLUE"))
    } else {
        let badge = if pct_i64 <= 25 {
            format!("BOT {pct_i64}% · LOW-ROLL")
        } else {
            format!("{pct_i64}% · LOW-ROLL")
        };
        ("LOW-ROLL", badge)
    };

    let summary = if cp.detail.is_empty() {
        cp.headline.clone()
    } else {
        format!("{} · {}", cp.headline, cp.detail)
    };

    json!({
        "available": true,
        "v": eff_v.map(round2).unwrap_or(0.0),
        "has_v": eff_v.is_some(),
        "v_delta": dv_opt.map(round2).unwrap_or(0.0),
        "has_v_delta": dv_opt.is_some(),
        "percentile": percentile,
        "top_pct": top_pct,
        "tier": tier,
        "badge_text": badge_text,
        "door_alert": door_alert,
        "is_door_alert": door_alert,
        "summary": summary,
        "bond_bonded": bond_bonded,
        "bond_total": bond_total,
        "checkpoint_turn": cp.checkpoint_turn,
        "label": cp.label,
        "verdict": cp.verdict,
        "headline": cp.headline,
        "detail": cp.detail,
        "effective_gap": cp.effective_gap,
    })
}

/// Produces a strictly scrubbed JSON view of `SweepyConfig`:
/// `api_key`, `account_salt`, and `strategy_coach.api_key` are ALWAYS cleared to `""`,
/// while boolean `has_api_key` / `has_sweepy_api_key` flags indicate availability.
pub(crate) fn build_scrubbed_config_json(cfg: &SweepyConfig, env_gemini_key: bool) -> J {
    let has_coach_key = !cfg.strategy_coach.api_key.trim().is_empty() || env_gemini_key;
    let has_sweepy_key = !cfg.api_key.trim().is_empty();

    let mut clean = cfg.clone();
    clean.api_key.clear();
    clean.account_salt.clear();
    clean.strategy_coach.api_key.clear();

    let mut val = serde_json::to_value(&clean).unwrap_or_else(|_| json!({}));
    if let Some(obj) = val.as_object_mut() {
        obj.insert("api_key".into(), J::String(String::new()));
        obj.insert("account_salt".into(), J::String(String::new()));
        obj.insert("has_api_key".into(), json!(has_coach_key));
        obj.insert("has_sweepy_api_key".into(), json!(has_sweepy_key));
        obj.insert(
            "auto_buy_target_skills".into(),
            json!(clean.parent_config.auto_buy_target_skills),
        );
        if let Some(sc) = obj.get_mut("strategy_coach").and_then(|v| v.as_object_mut()) {
            sc.insert("api_key".into(), J::String(String::new()));
            sc.insert("has_api_key".into(), json!(has_coach_key));
        }
    }
    val
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_state_json_from(
    port: u16,
    cfg: &SweepyConfig,
    env_gemini_key: bool,
    snap: &UiSnapshot,
    raw_state: Option<&J>,
    ap_enabled: bool,
    ap_status: &str,
    ap_busy: bool,
    ap_runs: u32,
    coach_rt: &CoachRuntimeStatus,
    logs: &[String],
    mem: Option<&TraineeMemory>,
) -> J {
    let t = &snap.telemetry;
    let stats = [
        t.stats[0].0,
        t.stats[1].0,
        t.stats[2].0,
        t.stats[3].0,
        t.stats[4].0,
    ];
    let caps = [
        t.stats[0].1,
        t.stats[1].1,
        t.stats[2].1,
        t.stats[3].1,
        t.stats[4].1,
    ];

    let pyr_opt: Option<GmPyramid> = raw_state
        .filter(|_| t.scenario_id == 5)
        .and_then(gemini::parse_gm_pyramid);
    let gm_pyramid = if t.scenario_id == 5 {
        if let Some(ref p) = pyr_opt {
            let mut slots_map = JsonMap::new();
            for (slot, (col, st)) in &p.bottom_slots {
                slots_map.insert(slot.to_string(), json!({ "color": col, "stat": st }));
            }
            json!({
                "levels": p.levels,
                "bottom_count": p.bottom_count,
                "bottom_slots": slots_map,
                "counts": p.counts,
                "ready_burst": p.ready_burst,
                "active_goddess": p.active_goddess,
                "projected_burst": p.projected_burst,
                "slot1": p.slot1,
                "slot5": p.slot5,
                "red_locked": p.red_locked,
            })
        } else {
            json!({
                "levels": t.gm_levels,
                "bottom_count": t.gm_fragments.min(8),
                "bottom_slots": {},
                "counts": [0, 0, 0],
                "ready_burst": J::Null,
                "active_goddess": if t.gm_active_goddess.is_empty() { J::Null } else { json!(t.gm_active_goddess) },
                "projected_burst": "",
                "slot1": J::Null,
                "slot5": J::Null,
                "red_locked": false,
            })
        }
    } else {
        J::Null
    };

    let anc: AncestorsState = raw_state
        .map(gemini::detect_ancestors_state)
        .unwrap_or_default();
    let ancestors = json!({
        "present": anc.partner_pos.is_some(),
        "unlocked": anc.outing_unlocked,
        "passion": anc.passion_active,
        "dates_remaining": anc.dates_remaining,
    });

    // 5-facility training board (prefer rich live table from decrypted packet, fallback to TelemetrySnap)
    const FAC_NAMES: [&str; 5] = ["SPD", "STA", "POW", "GUT", "WIT"];
    let empty_shards = std::collections::BTreeMap::new();
    let shards_ref = pyr_opt
        .as_ref()
        .map(|p| &p.command_shards)
        .unwrap_or(&empty_shards);
    let rich_rows = raw_state
        .map(|st| gemini::extract_facility_table(st, shards_ref))
        .unwrap_or_default();
    let board: Vec<J> = if rich_rows.len() == 5 {
        rich_rows
            .iter()
            .map(|r| {
                let shard_j = r.shard.as_ref().map(|sh| {
                    json!({
                        "color": sh.color,
                        "stat": sh.stat,
                        "double": sh.double,
                    })
                });
                json!({
                    "idx": r.facility_idx,
                    "name": FAC_NAMES.get(r.facility_idx).copied().unwrap_or("?"),
                    "enabled": r.enabled,
                    "gains": r.gains,
                    "total_stat": r.total_stat,
                    "sp": r.sp,
                    "energy": r.energy,
                    "fail_pct": r.fail_pct,
                    "partners": r.partners,
                    "has_ancestors": r.has_ancestors,
                    "shard": shard_j,
                    "is_pick": snap.advice.highlight_facility == Some(r.facility_idx),
                })
            })
            .collect()
    } else {
        (0..5)
            .map(|idx| {
                let f = &t.facilities[idx];
                json!({
                    "idx": idx,
                    "name": FAC_NAMES[idx],
                    "enabled": true,
                    "gains": [0, 0, 0, 0, 0],
                    "total_stat": f.stat,
                    "sp": f.sp,
                    "energy": f.energy,
                    "fail_pct": f.fail,
                    "partners": J::Null,
                    "has_ancestors": false,
                    "shard": J::Null,
                    "is_pick": snap.advice.highlight_facility == Some(idx),
                })
            })
            .collect()
    };

    let (event_title, event_choices) = match &snap.event_view {
        Some(ev) => (
            ev.title.clone(),
            ev.choices
                .iter()
                .map(|c| json!({ "slot": c.slot, "summary": c.summary }))
                .collect::<Vec<J>>(),
        ),
        None => (String::new(), Vec::new()),
    };

    let meta = &snap.decision_meta;
    let advice = json!({
        "category": snap.advice.category,
        "headline": snap.advice.headline,
        "subline": snap.advice.subline,
        "extra_lines": snap.advice.extra_lines,
        "highlight_facility": snap.advice.highlight_facility,
        "highlight_choice_slot": snap.advice.highlight_choice_slot,
        "source": meta.source,
        "engine_tag": meta.engine_tag,
        "projected_value": meta.projected_value,
        "candidates": meta.candidates,
        "close_call": meta.close_call,
        "event_title": event_title,
        "event_choices": event_choices,
    });

    let pace = build_pace_json(
        t.pace_checkpoint.as_ref(),
        meta.projected_value,
        raw_state,
        anc.partner_pos,
    );

    let presets: Vec<J> = BLUEPRINT_PRESETS
        .iter()
        .map(|p| json!({ "slug": p.slug, "label": p.label }))
        .collect();

    let memory_j = mem.map(|m| {
        json!({
            "trainee_name": m.trainee_name,
            "recent_runs": m.recent_runs,
            "learned_lessons": m.learned_lessons,
            "nn_bug_flags": m.nn_bug_flags,
        })
    });

    let theme_accent = theme_accent_hex();

    json!({
        "port": port,
        "active": t.active,
        "hide_all_ui": crate::overlay::is_all_ingame_ui_hidden(),
        "theme_accent": theme_accent,
        "brain_status": snap.brain_status,
        "brain_detail": snap.brain_detail,
        "turn": t.turn,
        "scenario_id": t.scenario_id,
        "scenario_label": t.scenario_label,
        "card_id": t.card_id,
        "trainee_name": t.chara_name,
        "stats": stats,
        "caps": caps,
        "target_stats": cfg.strategy_coach.blueprint.target_stats,
        "vital": t.vital,
        "max_vital": t.max_vital,
        "mood": t.mood,
        "mood_label": mood_label(t.mood),
        "skill_points": t.sp,
        "fans": t.fans,
        "summer_countdown": crate::sweepy::ui::summer_countdown(t.turn),
        "gm_pyramid": gm_pyramid,
        "ancestors": ancestors,
        "advice": advice,
        "board": board,
        "autoplay": {
            "enabled": ap_enabled,
            "status": ap_status,
            "dry_run": cfg.autoplay_dry_run,
            "busy_loop_task": ap_busy,
            "auto_loop_runs": ap_runs,
        },
        "pace": pace,
        "coach": {
            "state": coach_rt.state,
            "detail": coach_rt.detail,
            "llm_paused": coach_rt.llm_paused,
            "overrides": coach_rt.overrides,
            "agrees": coach_rt.agrees,
        },
        "presets": presets,
        "config": build_scrubbed_config_json(cfg, env_gemini_key),
        "weights_update": crate::sweepy::weights_updater::status_json(),
        "logs": logs,
        "memory": memory_j,
    })
}

/// Ultra-compact 1-line Live Commentary verdict (zero LLM calls, <0.01ms, computed on demand).
pub(crate) fn build_commentary_verdict(snap: &UiSnapshot, pace: &J, mode_parent: bool) -> J {
    let t = &snap.telemetry;
    if !t.active || t.turn <= 0 {
        return json!({
            "tag": "IDLE",
            "tone": "dim",
            "text": "Start a career for live verdict"
        });
    }
    let tier = pace.get("tier").and_then(|v| v.as_str()).unwrap_or("ON PACE");
    let pct = pace.get("percentile").and_then(|v| v.as_f64()).unwrap_or(50.0).round() as i64;
    let top_pct = pace.get("top_pct").and_then(|v| v.as_i64()).unwrap_or((100 - pct).max(1));
    let door = pace.get("door_alert").and_then(|v| v.as_bool()).unwrap_or(false);
    let verdict = pace.get("verdict").and_then(|v| v.as_str()).unwrap_or("");
    let gm_s = if t.scenario_id == 5 {
        format!("R{}/B{}/Y{}", t.gm_levels[0], t.gm_levels[1], t.gm_levels[2])
    } else {
        String::new()
    };
    let fcm_ok = t.scenario_id == 5
        && t.gm_levels[0] >= 3
        && t.gm_levels[1] >= 3
        && t.gm_levels[2] >= 3;

    if mode_parent || verdict == "parent" || tier == "PARENT" {
        let ge600 = t.stats.iter().filter(|(cur, _)| *cur >= 600).count();
        let ge1100 = t.stats.iter().filter(|(cur, _)| *cur >= 1100).count();
        let parent_hl = pace
            .get("headline")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| s.starts_with("PARENT"));
        let base = if let Some(h) = parent_hl {
            h.to_string()
        } else if ge1100 > 0 {
            format!("PARENT · {ge600}/5 600+ ({ge1100} 1100+)")
        } else {
            format!("PARENT · {ge600}/5 600+")
        };
        let text = if !gm_s.is_empty() {
            format!("{base} · {gm_s}")
        } else {
            base
        };
        return json!({ "tag": "PARENT", "tone": "info", "text": text });
    }

    if door || tier == "GLUE" {
        let reason = pace
            .get("headline")
            .and_then(|v| v.as_str())
            .and_then(|h| h.strip_prefix("DOOR?"))
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let text = match reason {
            Some(r) => format!("DOOR · {r} — restart recommended"),
            None => format!("DOOR · {pct}% glue — restart recommended"),
        };
        return json!({ "tag": "DOOR", "tone": "bad", "text": text });
    }
    if verdict == "early" || t.turn < 15 {
        let tail = if t.scenario_id == 5 { "build bonds & first burst" } else { "build early bonds" };
        return json!({
            "tag": "EARLY",
            "tone": "dim",
            "text": format!("EARLY · T{} · {tail}", t.turn)
        });
    }
    if tier == "HIGH-ROLL" {
        let note = if fcm_ok {
            format!("KEEP · Top {top_pct}% high-roll · {gm_s} FCM ready")
        } else if !gm_s.is_empty() {
            format!("KEEP · Top {top_pct}% high-roll · {gm_s}")
        } else {
            format!("KEEP · Top {top_pct}% high-roll")
        };
        return json!({ "tag": "KEEP", "tone": "good", "text": note });
    }
    if tier == "ABOVE AVG" {
        let note = if !gm_s.is_empty() {
            format!("STRONG · Top {top_pct}% · {gm_s}")
        } else {
            format!("STRONG · Top {top_pct}% above avg")
        };
        return json!({ "tag": "STRONG", "tone": "good", "text": note });
    }
    if tier == "LOW-ROLL" {
        let hint = if !mode_parent && t.scenario_id == 5 && !fcm_ok && t.turn >= 45 {
            format!("WATCH · {pct}% low-roll · push {gm_s} to 3/3/3")
        } else if !gm_s.is_empty() {
            format!("WATCH · {pct}% low-roll · {gm_s}")
        } else {
            format!("WATCH · {pct}% low-roll · door if no high-roll")
        };
        return json!({ "tag": "WATCH", "tone": "warn", "text": hint });
    }
    let note = if !gm_s.is_empty() {
        format!("ON PACE · {pct}% · {gm_s}")
    } else {
        format!("ON PACE · {pct}% steady")
    };
    json!({ "tag": "PACE", "tone": "info", "text": note })
}

fn theme_accent_hex() -> String {
    let ac = crate::theme::accent();
    format!(
        "#{:02x}{:02x}{:02x}",
        (ac[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (ac[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (ac[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

/// Fast query-gated `/api/state` builder: when all optional drawer toggles are OFF (the default),
/// skips `latest_state_for_guard` cloning, `catalog()` lazy parsing, logs, board extraction, and
/// memory reads so polling costs <0.05ms and zero extra boot/runtime overhead!
pub(crate) fn build_live_state_json_opts(opts: StateQueryOpts) -> J {
    let cfg = get_config();
    let snap = get_ui_snapshot();
    let ap_enabled = autoplay::is_enabled();
    let ap_status = autoplay::status();

    if opts.include_full {
        let raw_state = latest_state_for_guard();
        let ap_busy = autoplay::has_active_loop_task();
        let ap_runs = autoplay::auto_loop_runs_completed();
        let coach_rt = gemini::get_runtime_status();
        let logs = recent_logs(40);
        let mem = memory::get_trainee_memory(snap.telemetry.card_id);
        return build_state_json_from(
            current_port(),
            &cfg,
            gemini::has_env_gemini_key(),
            &snap,
            raw_state.as_ref(),
            ap_enabled,
            &ap_status,
            ap_busy,
            ap_runs,
            &coach_rt,
            &logs,
            mem.as_ref(),
        );
    }

    let t = &snap.telemetry;
    let pace = build_pace_json(
        t.pace_checkpoint.as_ref(),
        snap.decision_meta.projected_value,
        None,
        None,
    );
    let commentary = if opts.include_commentary {
        build_commentary_verdict(&snap, &pace, cfg.mode == "parent_farmer")
    } else {
        J::Null
    };
    let logs: Vec<String> = if opts.include_logs {
        recent_logs(16)
    } else {
        Vec::new()
    };
    let (presets, schedule_presets) = if opts.include_sched {
        let bp: Vec<J> = BLUEPRINT_PRESETS
            .iter()
            .map(|p| json!({ "slug": p.slug, "label": p.label }))
            .collect();
        let mut sp: Vec<J> = effective_schedule_presets()
            .iter()
            .map(|p| {
                json!({
                    "slug": p.slug,
                    "label": p.label,
                    "count": p.schedule.len(),
                    "custom": false
                })
            })
            .collect();
        for (slug, cp) in &cfg.parent_config.custom_presets {
            sp.push(json!({
                "slug": slug,
                "label": cp.label,
                "count": cp.schedule.len(),
                "custom": true
            }));
        }
        (bp, sp)
    } else {
        (Vec::new(), Vec::new())
    };

    json!({
        "port": current_port(),
        "active": t.active,
        "hide_all_ui": crate::overlay::is_all_ingame_ui_hidden(),
        "theme_accent": theme_accent_hex(),
        "brain_status": snap.brain_status,
        "brain_detail": snap.brain_detail,
        "turn": t.turn,
        "card_id": t.card_id,
        "fans": t.fans,
        "advice": {
            "category": snap.advice.category,
            "headline": snap.advice.headline,
        },
        "autoplay": {
            "enabled": ap_enabled,
            "status": ap_status,
            "dry_run": cfg.autoplay_dry_run,
        },
        "pace": pace,
        "commentary": commentary,
        "presets": presets,
        "schedule_presets": schedule_presets,
        "schedule_count": cfg.parent_config.race_schedule.len(),
        "weights_update": crate::sweepy::weights_updater::status_json(),
        "config": build_scrubbed_config_json(&cfg, gemini::has_env_gemini_key()),
        "logs": logs,
    })
}

/// Builds the lazy-loaded `/api/schedule_catalog` payload (verified G1/G2/G3 turns, built-in &
/// custom presets, active trainee career goal locks, and full schedule audit warnings).
pub(crate) fn build_schedule_catalog_json_from(
    cfg: &SweepyConfig,
    snap: &UiSnapshot,
    raw_state: Option<&J>,
) -> J {
    let cat = crate::sweepy::catalog::catalog();
    let ctx = ScheduleValidationCtx::from_live(snap, raw_state, cfg);
    let audit = audit_full_schedule(&cfg.parent_config.race_schedule, &ctx);
    let clashes = schedule_goal_clashes(&cfg.parent_config.race_schedule, ctx.card_id);

    let turns: Vec<J> = cat
        .schedule_turns
        .iter()
        .map(|st| {
            let races: Vec<J> = st
                .races
                .iter()
                .map(|r| {
                    let dist_label = match r.dist_cat {
                        0 => "Spr",
                        1 => "Mile",
                        2 => "Med",
                        3 => "Long",
                        _ => "",
                    };
                    let surface = if r.ground == 2 { "Dirt" } else { "Turf" };
                    json!({
                        "program_id": r.program_id,
                        "name": r.name,
                        "grade": r.grade,
                        "grade_label": r.grade_label,
                        "distance": r.distance,
                        "dist_cat": r.dist_cat,
                        "dist_label": dist_label,
                        "ground": r.ground,
                        "surface": surface,
                        "track": r.track,
                        "need_fans": r.need_fans,
                        "fans_1st": r.fans_1st,
                        "filly_only": r.filly_only,
                    })
                })
                .collect();
            json!({
                "turn": st.turn,
                "year": st.year,
                "label": st.label,
                "races": races,
            })
        })
        .collect();

    let builtin_presets: Vec<J> = effective_schedule_presets()
        .iter()
        .map(|p| {
            json!({
                "slug": p.slug,
                "label": p.label,
                "count": p.schedule.len(),
                "custom": false,
            })
        })
        .collect();

    let custom_presets: Vec<J> = cfg
        .parent_config
        .custom_presets
        .iter()
        .map(|(slug, p)| {
            json!({
                "slug": slug,
                "label": p.label,
                "count": p.schedule.len(),
                "custom": true,
            })
        })
        .collect();

    let goals_slice = cat.career_goals_for_card(ctx.card_id);
    let career_goals: Vec<J> = goals_slice
        .iter()
        .filter(|g| g.kind == 1 && g.cond_id > 0)
        .map(|g| {
            let info = cat.race_info(g.cond_id);
            let req = match g.req1 {
                0 => "Run".to_string(),
                1 => "1st".to_string(),
                n => format!("Top {n}"),
            };
            json!({
                "turn": g.turn,
                "turn_label": cat.turn_label(g.turn),
                "program_id": g.cond_id,
                "name": info.name,
                "grade": info.grade,
                "distance": info.distance,
                "surface": info.ground,
                "req": req,
            })
        })
        .collect();

    let goal_clashes: Vec<J> = clashes
        .into_iter()
        .map(|(turn, message)| json!({ "turn": turn, "message": message }))
        .collect();

    let has_apt = ctx.aptitudes[0] > 0 || ctx.aptitudes[1] > 0;
    let trainee_name = if !snap.telemetry.chara_name.is_empty() {
        snap.telemetry.chara_name.clone()
    } else if ctx.card_id > 0 {
        cat.chara_name(ctx.card_id)
    } else {
        String::new()
    };

    json!({
        "ok": true,
        "turns": turns,
        "builtin_presets": builtin_presets,
        "custom_presets": custom_presets,
        "schedule": cfg.parent_config.race_schedule,
        "schedule_preset": cfg.parent_config.schedule_preset,
        "mode_parent": ctx.mode_parent,
        "trainee": {
            "active": snap.telemetry.active,
            "card_id": ctx.card_id,
            "name": trainee_name,
            "turn": ctx.current_turn,
            "fans": ctx.current_fans,
            "has_aptitudes": has_apt,
            "aptitudes": {
                "turf": aptitude_letter(ctx.aptitudes[0]),
                "dirt": aptitude_letter(ctx.aptitudes[1]),
                "short": aptitude_letter(ctx.aptitudes[2]),
                "mile": aptitude_letter(ctx.aptitudes[3]),
                "middle": aptitude_letter(ctx.aptitudes[4]),
                "long": aptitude_letter(ctx.aptitudes[5]),
            },
            "has_career_goals": !goals_slice.is_empty(),
        },
        "career_goals": career_goals,
        "warnings": audit.warnings,
        "warnings_by_turn": audit.by_turn,
        "total_warnings": audit.total_warnings,
        "goal_clashes": goal_clashes,
    })
}

pub(crate) fn build_schedule_catalog_json() -> J {
    let cfg = get_config();
    let snap = get_ui_snapshot();
    let raw_state = latest_state_for_guard();
    build_schedule_catalog_json_from(&cfg, &snap, raw_state.as_ref())
}

// ── Action & Safe Non-Secret Config Patching ─────────────────────────────────

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct PatchOutcome {
    pub mode_changed: bool,
    pub should_reask: bool,
}

/// Applies ONLY whitelisted non-secret config fields. Secret keys (`api_key`, `account_salt`,
/// `strategy_coach.api_key`) are strictly ignored.
pub(crate) fn apply_config_patch(cfg: &mut SweepyConfig, patch: &JsonMap<String, J>) -> PatchOutcome {
    let mut out = PatchOutcome::default();

    if let Some(v) = patch.get("enabled").and_then(|v| v.as_bool()) {
        let was = cfg.enabled;
        cfg.enabled = v;
        if v && !was {
            out.should_reask = true;
        }
    }
    if let Some(v) = patch.get("show_hud").and_then(|v| v.as_bool()) {
        cfg.show_hud = v;
    }
    if let Some(v) = patch.get("auto_open_popout").and_then(|v| v.as_bool()) {
        cfg.auto_open_popout = v;
    }
    if let Some(v) = patch.get("hud_layout_mode").and_then(|v| v.as_str()) {
        if matches!(v, "auto" | "portrait" | "landscape") {
            cfg.hud_layout_mode = v.to_string();
        }
    }
    if let Some(v) = patch.get("portrait_dock").and_then(|v| v.as_str()) {
        if matches!(v, "top" | "mid" | "bottom") {
            cfg.portrait_dock = v.to_string();
        }
    }
    if let Some(v) = patch.get("mode").and_then(|v| v.as_str()) {
        let norm = if v.eq_ignore_ascii_case("parent_farmer") {
            "parent_farmer"
        } else {
            "scoremaxxer"
        };
        if cfg.mode != norm {
            cfg.mode = norm.to_string();
            out.mode_changed = true;
        }
    }
    if let Some(v) = patch.get("brain_engine").and_then(|v| v.as_str()) {
        if matches!(v, "nn_ev" | "local_ev" | "sweepy_rl") {
            cfg.brain_engine = v.to_string();
            out.should_reask = true;
        }
    }
    if let Some(v) = patch.get("nn_model_profile").and_then(|v| v.as_str()) {
        if matches!(v, "auto" | "generalist" | "satono_cm24") {
            cfg.nn_model_profile = v.to_string();
            out.should_reask = true;
        }
    }
    if let Some(v) = patch.get("auto_download_weights").and_then(|v| v.as_bool()) {
        let was = cfg.auto_download_weights;
        cfg.auto_download_weights = v;
        #[cfg(not(test))]
        if v && !was {
            crate::sweepy::weights_updater::check_async(false);
        }
        #[cfg(test)]
        let _ = was;
    }
    if let Some(v) = patch.get("search_enabled").and_then(|v| v.as_bool()) {
        cfg.search_enabled = v;
        out.should_reask = true;
    }
    if let Some(v) = patch.get("search_rollouts").and_then(|v| v.as_u64()) {
        cfg.search_rollouts = (v as usize).clamp(16, 16_384);
        out.should_reask = true;
    }
    if let Some(v) = patch.get("search_depth").and_then(|v| v.as_u64()) {
        cfg.search_depth = (v as usize).clamp(1, 78);
        out.should_reask = true;
    }
    if let Some(v) = patch.get("search_threads").and_then(|v| v.as_u64()) {
        cfg.search_threads = (v as usize).clamp(1, 32);
    }
    if let Some(v) = patch.get("radical_factor").and_then(|v| v.as_f64()) {
        if v.is_finite() {
            cfg.radical_factor = v.clamp(0.0, 10.0);
            out.should_reask = true;
        }
    }
    if let Some(v) = patch.get("autoplay_dry_run").and_then(|v| v.as_bool()) {
        cfg.autoplay_dry_run = v;
    }
    if let Some(v) = patch.get("autoplay_delay_ms").and_then(|v| v.as_u64()) {
        cfg.autoplay_delay_ms = v.clamp(250, 3000);
    }
    if let Some(v) = patch
        .get("burn_clocks_for_mandatory")
        .or_else(|| patch.get("burn_clocks"))
        .and_then(|v| v.as_bool())
    {
        cfg.burn_clocks = v;
    }
    if let Some(v) = patch.get("advise_skills").and_then(|v| v.as_bool()) {
        cfg.advise_skills = v;
        out.should_reask = true;
    }
    if let Some(v) = patch
        .get("force_schedule_in_scoremaxxer")
        .and_then(|v| v.as_bool())
    {
        cfg.force_schedule_in_scoremaxxer = v;
        out.should_reask = true;
    }
    if let Some(v) = patch.get("auto_buy_ramonu_skills").and_then(|v| v.as_bool()) {
        cfg.auto_buy_ramonu_skills = v;
    }
    if let Some(v) = patch.get("auto_buy_min_hint_lvl3").and_then(|v| v.as_bool()) {
        cfg.auto_buy_min_hint_lvl3 = v;
    }
    if let Some(v) = patch
        .get("auto_buy_target_skills")
        .or_else(|| {
            patch
                .get("parent_config")
                .and_then(|p| p.get("auto_buy_target_skills"))
        })
        .and_then(|v| v.as_bool())
    {
        cfg.parent_config.auto_buy_target_skills = v;
    }
    if let Some(v) = patch.get("terminal_skill_mode").and_then(|v| v.as_str()) {
        if matches!(v, "skip" | "optimal" | "parent_targets") {
            cfg.terminal_skill_mode = v.to_string();
        }
    } else if let Some(v) = patch
        .get("auto_buy_terminal_skills")
        .and_then(|v| v.as_bool())
    {
        cfg.terminal_skill_mode = if v { "optimal".into() } else { "skip".into() };
    }
    if let Some(v) = patch
        .get("pause_on_junior_door")
        .or_else(|| patch.get("pause_on_restart_pace"))
        .and_then(|v| v.as_bool())
    {
        cfg.pause_on_restart_pace = v;
    }
    if let Some(v) = patch
        .get("pause_after_first_inspo")
        .and_then(|v| v.as_bool())
    {
        cfg.pause_after_first_inspo = v;
    }
    if let Some(v) = patch.get("auto_loop_careers").and_then(|v| v.as_bool()) {
        cfg.auto_loop_careers = v;
    }
    if let Some(v) = patch.get("auto_retire_on_brick").and_then(|v| v.as_bool()) {
        cfg.auto_retire_on_brick = v;
    }

    if let Some(sc_patch) = patch.get("strategy_coach").and_then(|v| v.as_object()) {
        if let Some(v) = sc_patch.get("enabled").and_then(|v| v.as_bool()) {
            cfg.strategy_coach.enabled = v;
            out.should_reask = true;
        }
        if let Some(v) = sc_patch.get("tier1_rules").and_then(|v| v.as_bool()) {
            cfg.strategy_coach.tier1_rules = v;
            out.should_reask = true;
        }
        if let Some(v) = sc_patch.get("backend").and_then(|v| v.as_str()) {
            if matches!(v, "gemini" | "agy" | "rules") {
                cfg.strategy_coach.backend = v.to_string();
                out.should_reask = true;
            }
        }
        if let Some(v) = sc_patch.get("gate_mode").and_then(|v| v.as_str()) {
            if matches!(v, "smart" | "always") {
                cfg.strategy_coach.gate_mode = v.to_string();
            }
        }
        if let Some(v) = sc_patch.get("pacing_mode").and_then(|v| v.as_str()) {
            if matches!(v, "three_phase" | "post_summer1" | "full_run") {
                cfg.strategy_coach.pacing_mode = v.to_string();
            }
        }
        if let Some(bp_patch) = sc_patch.get("blueprint").and_then(|v| v.as_object()) {
            if let Some(slug) = bp_patch.get("preset_slug").and_then(|v| v.as_str()) {
                let slug = slug.trim();
                if slug == "custom" {
                    cfg.strategy_coach.blueprint.preset_slug = "custom".into();
                } else if !slug.is_empty() {
                    cfg.strategy_coach.blueprint = gemini::blueprint_preset(slug);
                    out.should_reask = true;
                }
            }
            if let Some(gp) = bp_patch.get("goal_prompt").and_then(|v| v.as_str()) {
                let explicit_stats = bp_patch.get("target_stats").is_some();
                let explicit_gods = bp_patch.get("target_goddess_levels").is_some();
                if !explicit_stats && !explicit_gods {
                    gemini::apply_goal_prompt(&mut cfg.strategy_coach.blueprint, gp);
                } else {
                    cfg.strategy_coach.blueprint.goal_prompt = gp.trim().to_string();
                    cfg.strategy_coach.blueprint.custom_notes = gp.trim().to_string();
                    cfg.strategy_coach.blueprint.preset_slug = "custom".into();
                }
                out.should_reask = true;
            }
            if let Some(arr) = bp_patch.get("target_stats").and_then(|v| v.as_array()) {
                if arr.len() == 5 {
                    for (i, item) in arr.iter().enumerate() {
                        if let Some(n) = item.as_i64() {
                            cfg.strategy_coach.blueprint.target_stats[i] = n.clamp(300, 1800);
                        }
                    }
                    out.should_reask = true;
                }
            }
            if let Some(arr) = bp_patch
                .get("target_goddess_levels")
                .and_then(|v| v.as_array())
            {
                if arr.len() == 3 {
                    for (i, item) in arr.iter().enumerate() {
                        if let Some(n) = item.as_i64() {
                            cfg.strategy_coach.blueprint.target_goddess_levels[i] = n.clamp(0, 6);
                        }
                    }
                    out.should_reask = true;
                }
            }
            if let Some(v) = bp_patch.get("prefer_red_anchors").and_then(|v| v.as_bool()) {
                cfg.strategy_coach.blueprint.prefer_red_anchors = v;
                out.should_reask = true;
            }
        }
    }

    gemini::normalize_coach_config(&mut cfg.strategy_coach);
    out
}

fn handle_action_post(body: &[u8]) -> (u16, &'static str, J) {
    let Ok(val) = serde_json::from_slice::<J>(body) else {
        return (400, "Bad Request", json!({ "ok": false, "error": "invalid json" }));
    };
    let Some(action) = val.get("action").and_then(|v| v.as_str()) else {
        return (400, "Bad Request", json!({ "ok": false, "error": "missing action" }));
    };

    match action {
        "toggle_autoplay" => {
            autoplay::toggle("Pop-out Web UI");
            (200, "OK", json!({ "ok": true, "enabled": autoplay::is_enabled() }))
        }
        "set_autoplay" => {
            let Some(on) = val.get("enabled").and_then(|v| v.as_bool()) else {
                return (400, "Bad Request", json!({ "ok": false, "error": "missing enabled bool" }));
            };
            autoplay::set_enabled(on, "Pop-out Web UI");
            (200, "OK", json!({ "ok": true, "enabled": autoplay::is_enabled() }))
        }
        "reask" => {
            reask_now();
            (200, "OK", json!({ "ok": true }))
        }
        "reset" => {
            reset_session();
            (200, "OK", json!({ "ok": true }))
        }
        "toggle_hide_all_ui" => {
            let nxt = !crate::overlay::is_all_ingame_ui_hidden();
            crate::overlay::set_all_ingame_ui_hidden(nxt);
            wlog(&format!("All in-game UI (Sweepy + Trackside) hidden={nxt}"));
            (200, "OK", json!({ "ok": true, "hide_all_ui": nxt }))
        }
        "set_hide_all_ui" => {
            let Some(hide) = val.get("hidden").and_then(|v| v.as_bool()) else {
                return (400, "Bad Request", json!({ "ok": false, "error": "missing hidden bool" }));
            };
            crate::overlay::set_all_ingame_ui_hidden(hide);
            wlog(&format!("All in-game UI (Sweepy + Trackside) hidden={hide}"));
            (200, "OK", json!({ "ok": true, "hide_all_ui": hide }))
        }
        "set_schedule_race" => {
            let Some(turn) = val.get("turn").and_then(|v| v.as_i64()) else {
                return (400, "Bad Request", json!({ "ok": false, "error": "missing turn integer" }));
            };
            let pid_opt = match val.get("program_id") {
                None | Some(J::Null) => None,
                Some(v) => match v.as_i64() {
                    Some(pid) if pid > 0 => Some(pid),
                    Some(_) => None,
                    None => {
                        return (
                            400,
                            "Bad Request",
                            json!({ "ok": false, "error": "invalid program_id" }),
                        );
                    }
                },
            };
            let cfg = get_config();
            let snap = get_ui_snapshot();
            let raw_state = latest_state_for_guard();
            let ctx = ScheduleValidationCtx::from_live(&snap, raw_state.as_ref(), &cfg);

            if let Some(pid) = pid_opt {
                let pick_warnings = match validate_schedule_pick(
                    turn,
                    pid,
                    &cfg.parent_config.race_schedule,
                    &ctx,
                ) {
                    Ok(ws) => ws,
                    Err(reason) => {
                        return (400, "Bad Request", json!({ "ok": false, "error": reason }));
                    }
                };
                let mut new_sched = cfg.parent_config.race_schedule.clone();
                new_sched.insert(turn.to_string(), pid);
                let audit = audit_full_schedule(&new_sched, &ctx);
                let clashes: Vec<J> = schedule_goal_clashes(&new_sched, ctx.card_id)
                    .into_iter()
                    .map(|(t, m)| json!({ "turn": t, "message": m }))
                    .collect();
                update_config(
                    |c| {
                        c.parent_config.race_schedule.insert(turn.to_string(), pid);
                        c.parent_config.schedule_preset = "custom".into();
                    },
                    false,
                    false,
                );
                reask_now();
                (
                    200,
                    "OK",
                    json!({
                        "ok": true,
                        "turn": turn,
                        "program_id": pid,
                        "pick_warnings": pick_warnings,
                        "warnings": audit.warnings,
                        "warnings_by_turn": audit.by_turn,
                        "total_warnings": audit.total_warnings,
                        "goal_clashes": clashes,
                        "schedule": new_sched,
                        "schedule_preset": "custom",
                    }),
                )
            } else {
                let mut new_sched = cfg.parent_config.race_schedule.clone();
                new_sched.remove(&turn.to_string());
                let new_preset = if new_sched.is_empty() { "none" } else { "custom" };
                let audit = audit_full_schedule(&new_sched, &ctx);
                let clashes: Vec<J> = schedule_goal_clashes(&new_sched, ctx.card_id)
                    .into_iter()
                    .map(|(t, m)| json!({ "turn": t, "message": m }))
                    .collect();
                update_config(
                    |c| {
                        c.parent_config.race_schedule.remove(&turn.to_string());
                        c.parent_config.schedule_preset = if c.parent_config.race_schedule.is_empty() {
                            "none".into()
                        } else {
                            "custom".into()
                        };
                    },
                    false,
                    false,
                );
                reask_now();
                (
                    200,
                    "OK",
                    json!({
                        "ok": true,
                        "removed": true,
                        "turn": turn,
                        "warnings": audit.warnings,
                        "warnings_by_turn": audit.by_turn,
                        "total_warnings": audit.total_warnings,
                        "goal_clashes": clashes,
                        "schedule": new_sched,
                        "schedule_preset": new_preset,
                    }),
                )
            }
        }
        "save_custom_preset" => {
            let raw_name = val.get("name").and_then(|v| v.as_str()).unwrap_or("").trim();
            if raw_name.is_empty() {
                return (
                    400,
                    "Bad Request",
                    json!({ "ok": false, "error": "Enter a preset name first." }),
                );
            }
            let slug = normalize_preset_slug(raw_name);
            if slug.is_empty() {
                return (
                    400,
                    "Bad Request",
                    json!({ "ok": false, "error": "Preset name must include at least one letter or number." }),
                );
            }
            let label: String = raw_name.chars().take(48).collect();
            let cfg = get_config();
            let sched_to_save = cfg.parent_config.race_schedule.clone();
            if sched_to_save.is_empty() {
                return (
                    400,
                    "Bad Request",
                    json!({ "ok": false, "error": "Pick at least one race before saving a preset." }),
                );
            }
            let entries: Vec<(i64, i64)> = sched_to_save
                .iter()
                .filter_map(|(k, &pid)| k.parse::<i64>().ok().map(|t| (t, pid)))
                .collect();
            let clean_ctx = ScheduleValidationCtx::default();
            let (clean_sched, _) = match validate_schedule_entries(&entries, &clean_ctx) {
                Ok(ok) => ok,
                Err(reason) => {
                    return (400, "Bad Request", json!({ "ok": false, "error": reason }));
                }
            };
            let count = clean_sched.len();
            let slug_c = slug.clone();
            let label_c = label.clone();
            let sched_c = clean_sched.clone();
            update_config(
                |c| {
                    c.parent_config.custom_presets.insert(
                        slug_c.clone(),
                        CustomSchedulePreset {
                            label: label_c,
                            schedule: sched_c,
                        },
                    );
                    c.parent_config.schedule_preset = slug_c;
                },
                false,
                false,
            );
            let updated = get_config();
            let custom_presets: Vec<J> = updated
                .parent_config
                .custom_presets
                .iter()
                .map(|(s, p)| json!({ "slug": s, "label": p.label, "count": p.schedule.len(), "custom": true }))
                .collect();
            (
                200,
                "OK",
                json!({
                    "ok": true,
                    "slug": slug,
                    "label": label,
                    "count": count,
                    "schedule_preset": slug,
                    "custom_presets": custom_presets,
                }),
            )
        }
        "delete_custom_preset" => {
            let Some(slug) = val.get("slug").and_then(|v| v.as_str()).map(str::trim) else {
                return (400, "Bad Request", json!({ "ok": false, "error": "missing slug" }));
            };
            let cfg = get_config();
            if !cfg.parent_config.custom_presets.contains_key(slug) {
                return (
                    400,
                    "Bad Request",
                    json!({ "ok": false, "error": "Only saved custom presets can be deleted." }),
                );
            }
            let slug_owned = slug.to_string();
            update_config(
                |c| {
                    c.parent_config.custom_presets.remove(&slug_owned);
                    if c.parent_config.schedule_preset == slug_owned {
                        c.parent_config.schedule_preset = if c.parent_config.race_schedule.is_empty() {
                            "none".into()
                        } else {
                            "custom".into()
                        };
                    }
                },
                false,
                false,
            );
            let updated = get_config();
            let custom_presets: Vec<J> = updated
                .parent_config
                .custom_presets
                .iter()
                .map(|(s, p)| json!({ "slug": s, "label": p.label, "count": p.schedule.len(), "custom": true }))
                .collect();
            (
                200,
                "OK",
                json!({
                    "ok": true,
                    "slug": slug,
                    "schedule_preset": updated.parent_config.schedule_preset,
                    "custom_presets": custom_presets,
                }),
            )
        }
        "apply_schedule_preset" => {
            let Some(slug) = val.get("slug").and_then(|v| v.as_str()) else {
                return (400, "Bad Request", json!({ "ok": false, "error": "missing slug" }));
            };
            let slug = slug.trim();
            if slug == "none" {
                update_config(
                    |c| {
                        c.parent_config.schedule_preset = "none".into();
                        c.parent_config.race_schedule.clear();
                    },
                    false,
                    false,
                );
                reask_now();
                return (
                    200,
                    "OK",
                    json!({
                        "ok": true,
                        "slug": "none",
                        "count": 0,
                        "warnings": [],
                        "warnings_by_turn": {},
                        "total_warnings": 0,
                        "goal_clashes": [],
                        "schedule": {},
                        "schedule_preset": "none",
                    }),
                );
            }
            let cfg = get_config();
            let all_presets = effective_schedule_presets();
            let (p_slug, p_sched) = if let Some(preset) = all_presets.iter().find(|p| p.slug == slug) {
                (preset.slug.clone(), preset.schedule.clone())
            } else if let Some(cp) = cfg.parent_config.custom_presets.get(slug) {
                (slug.to_string(), cp.schedule.clone())
            } else {
                return (400, "Bad Request", json!({ "ok": false, "error": "unknown schedule preset" }));
            };

            let snap = get_ui_snapshot();
            let raw_state = latest_state_for_guard();
            let ctx = ScheduleValidationCtx::from_live(&snap, raw_state.as_ref(), &cfg);
            let entries: Vec<(i64, i64)> = p_sched
                .iter()
                .filter_map(|(k, &pid)| k.parse::<i64>().ok().map(|t| (t, pid)))
                .collect();
            let (clean_sched, audit) = match validate_schedule_entries(&entries, &ctx) {
                Ok(ok) => ok,
                Err(reason) => {
                    return (400, "Bad Request", json!({ "ok": false, "error": reason }));
                }
            };
            let count = clean_sched.len();
            let p_slug_c = p_slug.clone();
            let p_sched_c = clean_sched.clone();
            update_config(
                |c| {
                    c.parent_config.schedule_preset = p_slug_c;
                    c.parent_config.race_schedule = p_sched_c;
                },
                false,
                false,
            );
            reask_now();
            (
                200,
                "OK",
                json!({
                    "ok": true,
                    "slug": p_slug,
                    "count": count,
                    "warnings": audit.warnings,
                    "warnings_by_turn": audit.by_turn,
                    "total_warnings": audit.total_warnings,
                    "goal_clashes": [],
                    "schedule": clean_sched,
                    "schedule_preset": p_slug,
                }),
            )
        }
        "auto_fit_mile_dirt" => {
            let cfg = get_config();
            let snap = get_ui_snapshot();
            let raw_state = latest_state_for_guard();
            let mut ctx = ScheduleValidationCtx::from_live(&snap, raw_state.as_ref(), &cfg);
            let override_card_id = val.get("card_id").and_then(|v| v.as_i64()).unwrap_or(0);
            let card_id = if override_card_id > 0 {
                override_card_id
            } else {
                ctx.card_id
            };
            if card_id <= 0 {
                return (
                    400,
                    "Bad Request",
                    json!({
                        "ok": false,
                        "error": "Start or load a career first so Sweepy knows which horse to fit (or pick one of the built-in Mile+Dirt presets above)."
                    }),
                );
            }
            ctx.card_id = card_id;

            let fitted = auto_fit_mile_dirt_schedule(card_id);
            let preset_slug = matching_mile_dirt_preset_slug(card_id, &fitted);
            let audit = audit_full_schedule(&fitted, &ctx);
            let clashes: Vec<J> = schedule_goal_clashes(&fitted, card_id)
                .into_iter()
                .map(|(t, m)| json!({ "turn": t, "message": m }))
                .collect();
            let cat = crate::sweepy::catalog::catalog();
            let chara_name = if override_card_id <= 0 && !snap.telemetry.chara_name.is_empty() {
                snap.telemetry.chara_name.clone()
            } else {
                cat.chara_name(card_id)
            };
            let count = fitted.len();
            let slug_c = preset_slug.clone();
            let sched_c = fitted.clone();
            update_config(
                |c| {
                    c.parent_config.schedule_preset = slug_c;
                    c.parent_config.race_schedule = sched_c;
                },
                false,
                false,
            );
            reask_now();
            (
                200,
                "OK",
                json!({
                    "ok": true,
                    "card_id": card_id,
                    "chara_name": chara_name,
                    "count": count,
                    "slug": preset_slug,
                    "schedule_preset": preset_slug,
                    "schedule": fitted,
                    "warnings": audit.warnings,
                    "warnings_by_turn": audit.by_turn,
                    "total_warnings": audit.total_warnings,
                    "goal_clashes": clashes,
                }),
            )
        }
        "update_weights" => {
            crate::sweepy::weights_updater::check_async(true);
            (
                200,
                "OK",
                json!({
                    "ok": true,
                    "weights_update": crate::sweepy::weights_updater::status_json(),
                }),
            )
        }
        "reload_config" => {
            let ext_presets = load_external_schedule_presets();
            match reload_config_from_disk() {
                Ok((new_cfg, mode_changed)) => {
                    if mode_changed {
                        reset_session();
                    } else {
                        gemini::clear_llm_pause();
                        reask_now();
                    }
                    (
                        200,
                        "OK",
                        json!({
                            "ok": true,
                            "mode": new_cfg.mode,
                            "schedule_preset": new_cfg.parent_config.schedule_preset,
                            "schedule_count": new_cfg.parent_config.race_schedule.len(),
                            "external_presets_count": ext_presets.len(),
                            "config": build_scrubbed_config_json(&new_cfg, gemini::has_env_gemini_key()),
                        }),
                    )
                }
                Err(reason) => (
                    400,
                    "Bad Request",
                    json!({
                        "ok": false,
                        "error": reason,
                        "external_presets_count": ext_presets.len(),
                    }),
                ),
            }
        }
        "update_config" => {
            let Some(patch) = val.get("patch").and_then(|v| v.as_object()) else {
                return (400, "Bad Request", json!({ "ok": false, "error": "missing patch object" }));
            };
            let mut outcome = PatchOutcome::default();
            update_config(
                |c| {
                    outcome = apply_config_patch(c, patch);
                },
                false,
                false,
            );
            if outcome.mode_changed {
                reset_session();
            } else if outcome.should_reask {
                gemini::clear_llm_pause();
                reask_now();
            }
            (200, "OK", json!({ "ok": true }))
        }
        _ => (400, "Bad Request", json!({ "ok": false, "error": "unknown action" })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_json_always_scrubs_secrets_and_reports_has_api_key() {
        let mut cfg = SweepyConfig::default();
        cfg.api_key = "SUPER_SECRET_SWEEPY_KEY_999".into();
        cfg.account_salt = "SUPER_SECRET_ACCOUNT_SALT_888".into();
        cfg.strategy_coach.api_key = "AIzaSy_SUPER_SECRET_GEMINI_KEY_777".into();

        let snap = UiSnapshot::default();
        let coach_rt = CoachRuntimeStatus::default();
        let state_json = build_state_json_from(
            17421,
            &cfg,
            false,
            &snap,
            None,
            false,
            "Off",
            false,
            0,
            &coach_rt,
            &[],
            None,
        );

        let serialized = serde_json::to_string(&state_json).expect("serialize state");
        assert!(!serialized.contains("SUPER_SECRET_SWEEPY_KEY_999"));
        assert!(!serialized.contains("SUPER_SECRET_ACCOUNT_SALT_888"));
        assert!(!serialized.contains("AIzaSy_SUPER_SECRET_GEMINI_KEY_777"));

        assert_eq!(state_json["config"]["api_key"], "");
        assert_eq!(state_json["config"]["account_salt"], "");
        assert_eq!(state_json["config"]["strategy_coach"]["api_key"], "");
        assert_eq!(state_json["config"]["has_api_key"], true);
        assert_eq!(state_json["config"]["has_sweepy_api_key"], true);

        // When no saved key and no env key -> has_api_key == false
        cfg.strategy_coach.api_key.clear();
        cfg.api_key.clear();
        let scrubbed_empty = build_scrubbed_config_json(&cfg, false);
        assert_eq!(scrubbed_empty["has_api_key"], false);
        assert_eq!(scrubbed_empty["has_sweepy_api_key"], false);

        // When env key is present -> has_api_key == true, api_key still ""
        let scrubbed_env = build_scrubbed_config_json(&cfg, true);
        assert_eq!(scrubbed_env["has_api_key"], true);
        assert_eq!(scrubbed_env["strategy_coach"]["api_key"], "");
    }

    #[test]
    fn parse_http_request_validates_get_post_and_rejects_oversized_body() {
        let raw_get = b"GET /api/state?t=123 HTTP/1.1\r\nHost: 127.0.0.1:17421\r\n\r\n";
        let req = parse_http_request(raw_get).expect("valid GET");
        assert_eq!(req.method, "GET");
        assert_eq!(req.path, "/api/state");
        assert!(req.body.is_empty());

        let body = br#"{"action":"reask"}"#;
        let raw_post = format!(
            "POST /api/action HTTP/1.1\r\nHost: 127.0.0.1:17421\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            std::str::from_utf8(body).unwrap()
        );
        let req_post = parse_http_request(raw_post.as_bytes()).expect("valid POST");
        assert_eq!(req_post.method, "POST");
        assert_eq!(req_post.path, "/api/action");
        assert_eq!(req_post.body, body);

        let raw_huge = format!(
            "POST /api/action HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        assert_eq!(
            parse_http_request(raw_huge.as_bytes()),
            Err(HttpParseError::PayloadTooLarge)
        );
    }

    #[test]
    fn apply_config_patch_updates_fields_reapplies_preset_and_ignores_secrets() {
        let mut cfg = SweepyConfig::default();
        cfg.api_key = "KEEP_ME".into();
        cfg.account_salt = "KEEP_SALT".into();
        cfg.strategy_coach.api_key = "KEEP_GEMINI".into();

        let patch_val = json!({
            "show_hud": false,
            "hud_layout_mode": "portrait",
            "portrait_dock": "top",
            "mode": "parent_farmer",
            "search_rollouts": 1536,
            "search_depth": 7,
            "radical_factor": 1.25,
            "burn_clocks_for_mandatory": true,
            "pause_on_junior_door": true,
            "auto_buy_terminal_skills": false,
            "api_key": "HACKED",
            "account_salt": "HACKED",
            "strategy_coach": {
                "enabled": true,
                "tier1_rules": false,
                "api_key": "HACKED",
                "blueprint": {
                    "preset_slug": "cm_mile_ace"
                }
            }
        });
        let outcome = apply_config_patch(&mut cfg, patch_val.as_object().unwrap());

        assert!(outcome.mode_changed);
        assert!(outcome.should_reask);
        assert!(!cfg.show_hud);
        assert_eq!(cfg.hud_layout_mode, "portrait");
        assert_eq!(cfg.portrait_dock, "top");
        assert_eq!(cfg.mode, "parent_farmer");
        assert_eq!(cfg.search_rollouts, 1536);
        assert_eq!(cfg.search_depth, 7);
        assert!((cfg.radical_factor - 1.25).abs() < 1e-6);
        assert!(cfg.burn_clocks);
        assert!(cfg.pause_on_restart_pace);
        assert_eq!(cfg.terminal_skill_mode, "skip");
        assert!(cfg.strategy_coach.enabled);
        assert!(!cfg.strategy_coach.tier1_rules);
        assert_eq!(cfg.strategy_coach.blueprint.preset_slug, "cm_mile_ace");
        assert_eq!(cfg.strategy_coach.blueprint.target_stats, [1500, 650, 1300, 1100, 1200]);

        // Secrets must be untouched!
        assert_eq!(cfg.api_key, "KEEP_ME");
        assert_eq!(cfg.account_salt, "KEEP_SALT");
        assert_eq!(cfg.strategy_coach.api_key, "KEEP_GEMINI");
    }

    #[test]
    fn structured_pace_json_maps_tiers_percentiles_badges_and_door_alerts() {
        let cfg = SweepyConfig::default();
        let coach_rt = CoachRuntimeStatus::default();

        // 1) HIGH-ROLL (Top 2%) with Bond 4/5 parsed from detail
        let mut snap = UiSnapshot::default();
        snap.telemetry.active = true;
        snap.telemetry.turn = 48;
        snap.telemetry.pace_checkpoint = Some(PaceCheckpoint {
            checkpoint_turn: 48,
            label: "T48".into(),
            verdict: "ahead".into(),
            headline: "Run: Top 2% HIGH-ROLL".into(),
            detail: "V 31.85 (+1.92) · Bond 4/5".into(),
            effective_gap: 98,
        });
        let st_hi = build_state_json_from(
            17421, &cfg, false, &snap, None, false, "Off", false, 0, &coach_rt, &[], None,
        );
        assert_eq!(st_hi["pace"]["available"], true);
        assert_eq!(st_hi["pace"]["tier"], "HIGH-ROLL");
        assert!((st_hi["pace"]["percentile"].as_f64().unwrap() - 98.0).abs() < 1e-6);
        assert_eq!(st_hi["pace"]["top_pct"], 2);
        assert_eq!(st_hi["pace"]["badge_text"], "TOP 2% · HIGH-ROLL");
        assert_eq!(st_hi["pace"]["door_alert"], false);
        assert!((st_hi["pace"]["v"].as_f64().unwrap() - 31.85).abs() < 1e-6);
        assert!((st_hi["pace"]["v_delta"].as_f64().unwrap() - 1.92).abs() < 1e-6);
        assert_eq!(st_hi["pace"]["bond_bonded"], 4);
        assert_eq!(st_hi["pace"]["bond_total"], 5);
        assert!(st_hi["pace"]["summary"]
            .as_str()
            .unwrap()
            .contains("Run: Top 2% HIGH-ROLL"));

        // 2) ABOVE AVG (72nd pct -> Top 28%)
        let cp_above = PaceCheckpoint {
            checkpoint_turn: 42,
            label: "T42".into(),
            verdict: "on_track".into(),
            headline: "Run: 72nd pct".into(),
            detail: "V 30.25 (+0.62) · Bond 3/5".into(),
            effective_gap: 72,
        };
        let p_above = build_pace_json(Some(&cp_above), None, None, None);
        assert_eq!(p_above["tier"], "ABOVE AVG");
        assert_eq!(p_above["top_pct"], 28);
        assert_eq!(p_above["badge_text"], "TOP 28% · ABOVE AVG");
        assert_eq!(p_above["door_alert"], false);

        // 3) ON PACE (48%)
        let cp_pace = PaceCheckpoint {
            checkpoint_turn: 48,
            label: "T48".into(),
            verdict: "on_track".into(),
            headline: "Run: 48%".into(),
            detail: "V 29.55 (-0.04) · Bond 4/5".into(),
            effective_gap: 48,
        };
        let p_pace = build_pace_json(Some(&cp_pace), None, None, None);
        assert_eq!(p_pace["tier"], "ON PACE");
        assert!((p_pace["percentile"].as_f64().unwrap() - 48.0).abs() < 1e-6);
        assert_eq!(p_pace["top_pct"], 52);
        assert_eq!(p_pace["badge_text"], "48% · ON PACE");
        assert_eq!(p_pace["door_alert"], false);

        // 4) LOW-ROLL (18th pct)
        let cp_low = PaceCheckpoint {
            checkpoint_turn: 30,
            label: "T30".into(),
            verdict: "behind".into(),
            headline: "Run: 18th pct (Below Pace)".into(),
            detail: "V 28.65 (-0.91) · Bond 2/5".into(),
            effective_gap: 18,
        };
        let p_low = build_pace_json(Some(&cp_low), None, None, None);
        assert_eq!(p_low["tier"], "LOW-ROLL");
        assert_eq!(p_low["top_pct"], 82);
        assert_eq!(p_low["badge_text"], "BOT 18% · LOW-ROLL");
        assert_eq!(p_low["door_alert"], false);

        // 5) GLUE / DOOR! (Bottom 4% restart alert) + live raw_state bonds excluding Ancestors
        let cp_door = PaceCheckpoint {
            checkpoint_turn: 48,
            label: "T48".into(),
            verdict: "restart".into(),
            headline: "DOOR? Bottom 4%".into(),
            detail: "V 27.60 (-1.99 vs p50 29.6)".into(),
            effective_gap: 4,
        };
        let raw_state = json!({
            "chara_info": {
                "evaluation_info_array": [
                    { "target_id": 1, "evaluation": 100 },
                    { "target_id": 2, "evaluation": 85 },
                    { "target_id": 3, "evaluation": 80 },
                    { "target_id": 4, "evaluation": 65 },
                    { "target_id": 5, "evaluation": 50 },
                    { "target_id": 6, "evaluation": 90 }
                ]
            }
        });
        let p_door = build_pace_json(Some(&cp_door), None, Some(&raw_state), Some(6));
        assert_eq!(p_door["available"], true);
        assert_eq!(p_door["tier"], "GLUE");
        assert!((p_door["percentile"].as_f64().unwrap() - 4.0).abs() < 1e-6);
        assert_eq!(p_door["top_pct"], 96);
        assert_eq!(p_door["badge_text"], "BOT 4% · GLUE / DOOR!");
        assert_eq!(p_door["door_alert"], true);
        assert_eq!(p_door["is_door_alert"], true);
        assert!((p_door["v"].as_f64().unwrap() - 27.6).abs() < 1e-6);
        assert!((p_door["v_delta"].as_f64().unwrap() - (-1.99)).abs() < 1e-6);
        assert_eq!(p_door["bond_bonded"], 3);
        assert_eq!(p_door["bond_total"], 5);

        // 6) Parent-Farmer checkpoint -> tier "PARENT", never door_alert / GLUE
        let cp_parent = PaceCheckpoint {
            checkpoint_turn: 48,
            label: "T48".into(),
            verdict: "parent".into(),
            headline: "PARENT · 8 G1 · 3/5 600+".into(),
            detail: "SP 1420 · V 32.34".into(),
            effective_gap: 0,
        };
        let p_parent = build_pace_json(Some(&cp_parent), Some(32.34), None, None);
        assert_eq!(p_parent["available"], true);
        assert_eq!(p_parent["tier"], "PARENT");
        assert_eq!(p_parent["door_alert"], false);
        assert_eq!(p_parent["is_door_alert"], false);
        assert_eq!(p_parent["badge_text"], "PARENT · 8 G1 · 3/5 600+");
        assert!((p_parent["v"].as_f64().unwrap() - 32.34).abs() < 1e-4);
        assert_eq!(p_parent["has_v_delta"], false);

        // 7) Unavailable pace returns clean structured standby object
        let p_none = build_pace_json(None, None, None, None);
        assert_eq!(p_none["available"], false);
        assert_eq!(p_none["door_alert"], false);
    }

    #[test]
    fn hide_all_ui_action_toggles_global_overlay_flag() {
        crate::overlay::set_all_ingame_ui_hidden(false);
        assert!(!crate::overlay::is_all_ingame_ui_hidden());

        let (st1, _, b1) = handle_action_post(br#"{"action":"toggle_hide_all_ui"}"#);
        assert_eq!(st1, 200);
        assert_eq!(b1["hide_all_ui"], true);
        assert!(crate::overlay::is_all_ingame_ui_hidden());

        let (st2, _, b2) = handle_action_post(br#"{"action":"set_hide_all_ui","hidden":false}"#);
        assert_eq!(st2, 200);
        assert_eq!(b2["hide_all_ui"], false);
        assert!(!crate::overlay::is_all_ingame_ui_hidden());
    }

    #[test]
    fn query_opts_commentary_verdict_and_schedule_presets_work_cleanly() {
        // 1) Query flag parsing (default all OFF)
        let req = parse_http_request(
            b"GET /api/state?logs=1&sched=1&commentary=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        .expect("parse query");
        assert_eq!(req.path, "/api/state");
        assert_eq!(req.query, "logs=1&sched=1&commentary=1");
        let opts = parse_state_query_opts(&req.query);
        assert!(opts.include_logs && opts.include_sched && opts.include_commentary && !opts.include_full);
        assert_eq!(parse_state_query_opts(""), StateQueryOpts::default());

        // 2) Live Commentary verdict covers IDLE / EARLY / HIGH-ROLL / LOW-ROLL / DOOR / ON PACE
        let mut snap = UiSnapshot::default();
        let idle = build_commentary_verdict(&snap, &json!({}), false);
        assert_eq!(idle["tag"], "IDLE");

        snap.telemetry.active = true;
        snap.telemetry.scenario_id = 5;
        snap.telemetry.turn = 48;
        snap.telemetry.gm_levels = [3, 3, 3];
        let hi = build_commentary_verdict(
            &snap,
            &json!({ "tier": "HIGH-ROLL", "percentile": 92.0, "top_pct": 8, "door_alert": false }),
            false,
        );
        assert_eq!(hi["tag"], "KEEP");
        assert_eq!(hi["tone"], "good");
        assert!(hi["text"].as_str().unwrap().contains("Top 8%"));

        let door = build_commentary_verdict(
            &snap,
            &json!({ "tier": "GLUE", "percentile": 5.0, "door_alert": true, "headline": "DOOR? Bottom 5%" }),
            false,
        );
        assert_eq!(door["tag"], "DOOR");
        assert_eq!(door["tone"], "bad");

        // Parent mode must NEVER emit DOOR even if passed a stale GLUE/door_alert pace payload!
        snap.telemetry.stats = [(720, 1500), (615, 1400), (640, 1500), (410, 1300), (520, 1300)];
        let par_stale = build_commentary_verdict(
            &snap,
            &json!({ "tier": "GLUE", "percentile": 1.0, "door_alert": true, "headline": "DOOR? Bottom 1%" }),
            true,
        );
        assert_eq!(par_stale["tag"], "PARENT");
        assert_eq!(par_stale["tone"], "info");
        assert!(par_stale["text"].as_str().unwrap().contains("3/5 600+"));
        assert!(!par_stale["text"].as_str().unwrap().contains("DOOR"));

        let par_clean = build_commentary_verdict(
            &snap,
            &json!({ "tier": "PARENT", "verdict": "parent", "door_alert": false, "headline": "PARENT · 8 G1 · 3/5 600+" }),
            true,
        );
        assert_eq!(par_clean["tag"], "PARENT");
        assert_eq!(par_clean["tone"], "info");
        assert_eq!(par_clean["text"], "PARENT · 8 G1 · 3/5 600+ · R3/B3/Y3");

        // 3) Lightweight default `/api/state` omits logs & schedule presets; opted-in includes them
        let light = build_live_state_json_opts(StateQueryOpts::default());
        assert_eq!(light["logs"].as_array().unwrap().len(), 0);
        assert_eq!(light["schedule_presets"].as_array().unwrap().len(), 0);
        assert!(light["commentary"].is_null());

        let with_sched = build_live_state_json_opts(StateQueryOpts {
            include_sched: true,
            include_commentary: true,
            ..Default::default()
        });
        assert!(!with_sched["presets"].as_array().unwrap().is_empty());
        assert!(!with_sched["schedule_presets"].as_array().unwrap().is_empty());
        assert!(with_sched["commentary"].is_object());

        // 4) apply_schedule_preset rejects unknown slug & accepts "none"
        let (bad_st, _, _) =
            handle_action_post(br#"{"action":"apply_schedule_preset","slug":"__nonexistent__"}"#);
        assert_eq!(bad_st, 400);
    }

    #[test]
    fn schedule_catalog_and_race_preset_actions_enforce_validation_and_persistence() {
        // Snapshot & restore user's in-memory config so test never pollutes state
        let orig_parent = get_config().parent_config;

        // 1) Pure catalog builder exposes ONLY G1/G2/G3 turns, career goals & soft warnings
        let mut cfg = SweepyConfig::default();
        cfg.mode = "parent_farmer".into();
        cfg.parent_config.race_schedule.insert("45".into(), 77); // QEII Cup (G1)
        cfg.parent_config.race_schedule.insert("46".into(), 79); // Japan Cup (G1)
        let mut snap = UiSnapshot::default();
        snap.telemetry.active = true;
        snap.telemetry.card_id = 100101; // Special Week (T44 Kikuka Sho mandatory!)
        snap.telemetry.chara_name = "Special Week".into();
        snap.telemetry.turn = 20;
        snap.telemetry.fans = 2_000;
        snap.telemetry.aptitudes = [7, 1, 2, 5, 7, 7];

        let cat_json = build_schedule_catalog_json_from(&cfg, &snap, None);
        assert_eq!(cat_json["ok"], true);
        let turns = cat_json["turns"].as_array().expect("turns array");
        assert!(!turns.is_empty());
        for t in turns {
            for r in t["races"].as_array().expect("races") {
                let g = r["grade"].as_i64().unwrap_or(0);
                assert!(matches!(g, 100 | 200 | 300), "only G1/G2/G3 allowed in catalog");
                assert!(r["surface"].is_string());
                assert!(r["distance"].as_i64().unwrap_or(0) > 0);
            }
        }
        assert!(!cat_json["career_goals"].as_array().unwrap().is_empty());
        let warnings = cat_json["warnings"].as_array().unwrap();
        assert!(warnings.iter().any(|w| w["kind"] == "fans"));
        assert!(warnings.iter().any(|w| w["kind"] == "streak"));

        // 2) set_schedule_race rejects wrong-turn / Debut / non-G1-G3 without mutating schedule
        let (st_clear, _, _) = handle_action_post(br#"{"action":"apply_schedule_preset","slug":"none"}"#);
        assert_eq!(st_clear, 200);

        let (st_debut, _, b_debut) =
            handle_action_post(br#"{"action":"set_schedule_race","turn":12,"program_id":1069}"#);
        assert_eq!(st_debut, 400);
        assert!(b_debut["error"].as_str().unwrap().contains("Debut"));
        assert!(get_config().parent_config.race_schedule.is_empty());

        let (st_wrong, _, b_wrong) =
            handle_action_post(br#"{"action":"set_schedule_race","turn":34,"program_id":163}"#);
        assert_eq!(st_wrong, 400);
        assert!(b_wrong["error"].as_str().unwrap().contains("T31"));
        assert!(get_config().parent_config.race_schedule.is_empty());

        // 3) Valid G1 pick succeeds -> save custom preset -> clear -> reload custom preset -> delete
        let (st_ok, _, b_ok) =
            handle_action_post(br#"{"action":"set_schedule_race","turn":31,"program_id":163}"#);
        assert_eq!(st_ok, 200);
        assert_eq!(b_ok["schedule"]["31"], 163);

        let (st_save, _, b_save) =
            handle_action_post(br#"{"action":"save_custom_preset","name":"Unit Test Route"}"#);
        assert_eq!(st_save, 200);
        assert_eq!(b_save["slug"], "unit_test_route");
        assert_eq!(b_save["count"], 1);

        let (st_none, _, _) = handle_action_post(br#"{"action":"apply_schedule_preset","slug":"none"}"#);
        assert_eq!(st_none, 200);
        assert!(get_config().parent_config.race_schedule.is_empty());

        let (st_load, _, b_load) = handle_action_post(
            br#"{"action":"apply_schedule_preset","slug":"unit_test_route"}"#,
        );
        assert_eq!(st_load, 200);
        assert_eq!(b_load["count"], 1);
        assert_eq!(get_config().parent_config.race_schedule.get("31"), Some(&163));

        // Removing race via program_id: null works cleanly
        let (st_rm, _, b_rm) =
            handle_action_post(br#"{"action":"set_schedule_race","turn":31,"program_id":null}"#);
        assert_eq!(st_rm, 200);
        assert_eq!(b_rm["removed"], true);
        assert!(get_config().parent_config.race_schedule.is_empty());

        // Deleting built-in preset is rejected; deleting custom preset succeeds
        let (st_del_bi, _, _) =
            handle_action_post(br#"{"action":"delete_custom_preset","slug":"turf_med_long"}"#);
        assert_eq!(st_del_bi, 400);
        let (st_del_ok, _, _) =
            handle_action_post(br#"{"action":"delete_custom_preset","slug":"unit_test_route"}"#);
        assert_eq!(st_del_ok, 200);
        assert!(!get_config().parent_config.custom_presets.contains_key("unit_test_route"));

        // Restore original config cleanly
        update_config(|c| c.parent_config = orig_parent, false, false);
    }

    #[test]
    fn auto_fit_mile_dirt_action_fits_trainee_and_handles_missing_career() {
        let orig_parent = get_config().parent_config;

        // 1) Without an active career (and no override card_id), returns 400 with helpful guidance
        if get_ui_snapshot().telemetry.card_id <= 0 {
            let (st_no, _, b_no) = handle_action_post(br#"{"action":"auto_fit_mile_dirt"}"#);
            assert_eq!(st_no, 400);
            assert_eq!(b_no["ok"], false);
            assert!(b_no["error"]
                .as_str()
                .unwrap_or("")
                .contains("Start or load a career first"));
        }

        // 2) T.M. Opera O (101501) -> 21 G1s, matches built-in mile_dirt_opera, 0 goal clashes
        let (st_op, _, b_op) =
            handle_action_post(br#"{"action":"auto_fit_mile_dirt","card_id":101501}"#);
        assert_eq!(st_op, 200);
        assert_eq!(b_op["ok"], true);
        assert_eq!(b_op["count"], 21);
        assert_eq!(b_op["chara_name"], "T.M. Opera O");
        assert_eq!(b_op["schedule_preset"], "mile_dirt_opera");
        assert_eq!(b_op["goal_clashes"].as_array().unwrap().len(), 0);
        assert_eq!(b_op["schedule"]["46"], 78);
        assert!(b_op["schedule"].get("70").is_none());
        assert!(b_op["warnings"].is_array());
        assert_eq!(get_config().parent_config.race_schedule.len(), 21);
        assert_eq!(get_config().parent_config.schedule_preset, "mile_dirt_opera");

        // 3) Gold City (104001) -> 20 G1s with double swap (T46 Mile CS + T72 Tokyo Daishoten)
        let (st_gc, _, b_gc) =
            handle_action_post(br#"{"action":"auto_fit_mile_dirt","card_id":104001}"#);
        assert_eq!(st_gc, 200);
        assert_eq!(b_gc["count"], 20);
        assert_eq!(b_gc["schedule_preset"], "mile_dirt_gold_city");
        assert_eq!(b_gc["schedule"]["46"], 78);
        assert_eq!(b_gc["schedule"]["72"], 1027);

        // 4) Mayano Top Gun (102401) -> 21 G1s, matches built-in mile_dirt_mayano, 0 goal clashes
        let (st_my, _, b_my) =
            handle_action_post(br#"{"action":"auto_fit_mile_dirt","card_id":102401}"#);
        assert_eq!(st_my, 200);
        assert_eq!(b_my["count"], 21);
        assert_eq!(b_my["chara_name"], "Mayano Top Gun");
        assert_eq!(b_my["schedule_preset"], "mile_dirt_mayano");
        assert_eq!(b_my["goal_clashes"].as_array().unwrap().len(), 0);

        // 5) Non-curated trainee Special Week (100101) -> fits cleanly as "custom" with 0 clashes
        let (st_sw, _, b_sw) =
            handle_action_post(br#"{"action":"auto_fit_mile_dirt","card_id":100101}"#);
        assert_eq!(st_sw, 200);
        assert_eq!(b_sw["ok"], true);
        assert_eq!(b_sw["chara_name"], "Special Week");
        assert_eq!(b_sw["schedule_preset"], "custom");
        assert_eq!(b_sw["goal_clashes"].as_array().unwrap().len(), 0);
        assert_eq!(b_sw["schedule"]["46"], 78);
        assert!(b_sw["schedule"].get("70").is_none());

        // Restore original config cleanly
        update_config(|c| c.parent_config = orig_parent, false, false);
    }

    #[test]
    fn popout_job_object_creates_with_kill_on_close_and_html_has_disconnect_close() {
        let job = popout_job_handle();
        assert_ne!(job, 0, "Windows Job Object with KILL_ON_JOB_CLOSE must initialize");
        assert!(
            WEB_UI_HTML.contains("window.close()"),
            "web_ui.html should also attempt window.close() after game server disconnects"
        );
    }

    #[test]
    fn auto_buy_min_hint_lvl3_toggle_wires_through_patch_state_and_html() {
        let mut cfg = SweepyConfig::default();
        assert!(cfg.auto_buy_min_hint_lvl3);

        // Toggle OFF via config patch
        let patch_off = json!({ "auto_buy_min_hint_lvl3": false })
            .as_object()
            .unwrap()
            .clone();
        let out_off = apply_config_patch(&mut cfg, &patch_off);
        assert_eq!(out_off, PatchOutcome::default());
        assert!(!cfg.auto_buy_min_hint_lvl3);
        let state_off = build_scrubbed_config_json(&cfg, false);
        assert_eq!(state_off["auto_buy_min_hint_lvl3"], json!(false));

        // Toggle back ON via config patch
        let patch_on = json!({ "auto_buy_min_hint_lvl3": true })
            .as_object()
            .unwrap()
            .clone();
        let out_on = apply_config_patch(&mut cfg, &patch_on);
        assert_eq!(out_on, PatchOutcome::default());
        assert!(cfg.auto_buy_min_hint_lvl3);
        let state_on = build_scrubbed_config_json(&cfg, false);
        assert_eq!(state_on["auto_buy_min_hint_lvl3"], json!(true));

        // Pop-out HTML exposes the toggle button wired to data-cfg="auto_buy_min_hint_lvl3"
        assert!(
            WEB_UI_HTML.contains(r#"data-cfg="auto_buy_min_hint_lvl3""#),
            "Pop-out HTML must include toggle for auto_buy_min_hint_lvl3"
        );
    }
}
