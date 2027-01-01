//! Native Uma Ladder Independent Training (IT) capture & auto-upload module.
//!
//! Integrates `https://training.umaladder.moe` directly into Trackside — no Hachimi, no Frida,
//! no separate extractor exe needed:
//!   - On boot (`install`), loads `trackside-umaladder.json` (seeding from an existing
//!     `hachimi/uma_it_plugin_config.json` on first run if present) and resolves the 8 IL2CPP
//!     target classes used by `uma_it_plugin` v1.1.3.
//!   - When `jp_idle::note_response` sees an Independent Training result (`progress_log_info`),
//!     `note_idle_result()` arms a short delayed auto-capture schedule (2.0 s settle + up to 5
//!     retries spaced 1.5 s apart while the Training Log popup hydrates).
//!   - Users can also trigger a capture at any time with the **Extract & Upload IT Run** button
//!     in `Insert -> Plugins -> Uma Ladder (IT)`.
//!   - All IL2CPP GC scans execute safely on the Unity main thread inside `pump()` (driven by
//!     `ui_tempo::TweenManager.Update` under `seh::guard_void`), while disk writes + HTTPS POSTs
//!     run off-thread on a background worker so the game never stalls on network I/O.
//!   - Captures are ALWAYS written to `<game>\trackside-umaladder\<filename>` BEFORE uploading,
//!     so a failed POST or missing token never loses a run.

#![allow(dead_code)]

pub mod client;
pub mod scanner;
pub mod ui;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::umaladder::client::UploadOutcome;
use crate::umaladder::scanner::{CaptureError, CaptureOutput};

pub const DEFAULT_API_URL: &str = "https://training.umaladder.moe";
pub const TOKENS_PAGE_URL: &str = "https://training.umaladder.moe/settings/tokens";

const CONFIG_FILE: &str = "trackside-umaladder.json";
const CAPTURES_DIR: &str = "trackside-umaladder";
const MAX_HISTORY: usize = 6;
const AUTO_INITIAL_DELAY: Duration = Duration::from_millis(2000);
const AUTO_RETRY_INTERVAL: Duration = Duration::from_millis(1500);
const AUTO_MAX_ATTEMPTS: u8 = 5;

fn ulog(msg: &str) {
    crate::tools::log(&format!("[umaladder] {msg}"));
}

// ── Persisted Config (`trackside-umaladder.json`) ────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UmaLadderConfig {
    pub enabled: bool,
    pub auto_capture: bool,
    pub auto_upload: bool,
    pub api_url: String,
    pub api_token: String,
    pub open_after_upload: bool,
    pub toast_notifications: bool,
}

impl Default for UmaLadderConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            auto_capture: true,
            auto_upload: true,
            api_url: DEFAULT_API_URL.to_string(),
            api_token: String::new(),
            open_after_upload: false,
            toast_notifications: true,
        }
    }
}

impl UmaLadderConfig {
    pub fn has_token(&self) -> bool {
        !self.api_token.trim().is_empty() && !self.api_url.trim().is_empty()
    }
}

fn config_path() -> PathBuf {
    crate::paths::local_file(CONFIG_FILE)
}

pub fn captures_dir() -> PathBuf {
    crate::paths::local_file(CAPTURES_DIR)
}

/// Optional one-time migration: if the user previously configured `hachimi/uma_it_plugin_config.json`,
/// seed `api_url` / `api_token` / `open_after_upload` so they don't have to re-paste their token.
fn load_legacy_hachimi_config() -> Option<UmaLadderConfig> {
    let p = crate::paths::local_file("hachimi\\uma_it_plugin_config.json");
    let text = std::fs::read_to_string(&p).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let mut cfg = UmaLadderConfig::default();
    if let Some(u) = v.get("api_url").and_then(|x| x.as_str()) {
        if !u.trim().is_empty() {
            cfg.api_url = u.trim().to_string();
        }
    }
    if let Some(t) = v.get("api_token").and_then(|x| x.as_str()) {
        cfg.api_token = t.trim().to_string();
    }
    if let Some(o) = v.get("open_after_upload").and_then(|x| x.as_bool()) {
        cfg.open_after_upload = o;
    }
    Some(cfg)
}

fn load_config_from_disk() -> UmaLadderConfig {
    let p = config_path();
    if let Ok(text) = std::fs::read_to_string(&p) {
        if let Ok(mut cfg) = serde_json::from_str::<UmaLadderConfig>(&text) {
            if cfg.api_url.trim().is_empty() {
                cfg.api_url = DEFAULT_API_URL.to_string();
            }
            return cfg;
        }
    }
    if let Some(seeded) = load_legacy_hachimi_config() {
        ulog("seeded config from existing hachimi/uma_it_plugin_config.json");
        save_config_to_disk(&seeded);
        return seeded;
    }
    UmaLadderConfig::default()
}

fn save_config_to_disk(cfg: &UmaLadderConfig) {
    let p = config_path();
    if let Ok(json) = serde_json::to_string_pretty(cfg) {
        let _ = std::fs::write(&p, json);
    }
}

static CONFIG: OnceLock<Mutex<UmaLadderConfig>> = OnceLock::new();

fn config_lock() -> &'static Mutex<UmaLadderConfig> {
    CONFIG.get_or_init(|| Mutex::new(load_config_from_disk()))
}

pub fn get_config() -> UmaLadderConfig {
    config_lock()
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default()
}

pub fn update_config(f: impl FnOnce(&mut UmaLadderConfig)) {
    let updated = {
        let Ok(mut g) = config_lock().lock() else {
            return;
        };
        f(&mut g);
        g.clone()
    };
    std::thread::spawn(move || save_config_to_disk(&updated));
}

// ── Live Status & History Snapshot ───────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusKind {
    Idle,
    Busy,
    Ok,
    Duplicate,
    Warn,
    Error,
}

#[derive(Debug, Clone)]
pub struct CaptureRecord {
    pub filename: String,
    pub path: PathBuf,
    pub summary: String,
    pub status: String,
    pub kind: StatusKind,
    pub url: Option<String>,
}

#[derive(Debug, Clone)]
pub struct UiSnapshot {
    pub ready: bool,
    pub targets_resolved: usize,
    pub busy: bool,
    pub status_kind: StatusKind,
    pub status_text: String,
    pub last_run_url: Option<String>,
    pub saved_count: u32,
    pub uploaded_count: u32,
    pub dup_count: u32,
    pub history: Vec<CaptureRecord>,
}

struct RuntimeState {
    ready: bool,
    targets_resolved: usize,
    busy: bool,
    status_kind: StatusKind,
    status_text: String,
    last_run_url: Option<String>,
    last_fingerprint: Option<String>,
    saved_count: u32,
    uploaded_count: u32,
    dup_count: u32,
    history: VecDeque<CaptureRecord>,
    auto_due_at: Option<Instant>,
    auto_attempts_left: u8,
}

impl Default for RuntimeState {
    fn default() -> Self {
        Self {
            ready: false,
            targets_resolved: 0,
            busy: false,
            status_kind: StatusKind::Idle,
            status_text: "Initializing\u{2026}".into(),
            last_run_url: None,
            last_fingerprint: None,
            saved_count: 0,
            uploaded_count: 0,
            dup_count: 0,
            history: VecDeque::with_capacity(MAX_HISTORY + 1),
            auto_due_at: None,
            auto_attempts_left: 0,
        }
    }
}

static STATE: OnceLock<Mutex<RuntimeState>> = OnceLock::new();
static MANUAL_EXTRACT_REQ: AtomicBool = AtomicBool::new(false);
static AUTO_PENDING: AtomicBool = AtomicBool::new(false);

fn state_lock() -> &'static Mutex<RuntimeState> {
    STATE.get_or_init(|| Mutex::new(RuntimeState::default()))
}

pub fn get_ui_snapshot() -> UiSnapshot {
    let Ok(g) = state_lock().lock() else {
        return UiSnapshot {
            ready: false,
            targets_resolved: 0,
            busy: false,
            status_kind: StatusKind::Error,
            status_text: "state lock unavailable".into(),
            last_run_url: None,
            saved_count: 0,
            uploaded_count: 0,
            dup_count: 0,
            history: Vec::new(),
        };
    };
    UiSnapshot {
        ready: g.ready,
        targets_resolved: g.targets_resolved,
        busy: g.busy,
        status_kind: g.status_kind,
        status_text: g.status_text.clone(),
        last_run_url: g.last_run_url.clone(),
        saved_count: g.saved_count,
        uploaded_count: g.uploaded_count,
        dup_count: g.dup_count,
        history: g.history.iter().cloned().collect(),
    }
}

fn set_status(kind: StatusKind, text: impl Into<String>, busy: bool) {
    if let Ok(mut g) = state_lock().lock() {
        g.status_kind = kind;
        g.status_text = text.into();
        g.busy = busy;
    }
}

fn update_record(filename: &str, status: &str, kind: StatusKind, url: Option<String>) {
    if let Ok(mut g) = state_lock().lock() {
        if let Some(rec) = g.history.iter_mut().find(|r| r.filename == filename) {
            rec.status = status.to_string();
            rec.kind = kind;
            if url.is_some() {
                rec.url = url.clone();
            }
        }
        if let Some(u) = url {
            g.last_run_url = Some(u);
        }
        match kind {
            StatusKind::Ok => g.uploaded_count += 1,
            StatusKind::Duplicate => g.dup_count += 1,
            _ => {}
        }
        g.status_kind = kind;
        g.status_text = status.to_string();
        g.busy = false;
    }
}

// ── Background Save & Upload Worker ──────────────────────────────────────────

enum WorkerJob {
    SaveAndUpload {
        output: CaptureOutput,
        cfg: UmaLadderConfig,
    },
    RetryUpload {
        filename: String,
        path: PathBuf,
        cfg: UmaLadderConfig,
    },
}

static WORKER_TX: OnceLock<Sender<WorkerJob>> = OnceLock::new();

fn worker_tx() -> &'static Sender<WorkerJob> {
    WORKER_TX.get_or_init(|| {
        let (tx, rx) = channel::<WorkerJob>();
        std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                match job {
                    WorkerJob::SaveAndUpload { output, cfg } => {
                        handle_save_and_upload(output, cfg);
                    }
                    WorkerJob::RetryUpload {
                        filename,
                        path,
                        cfg,
                    } => {
                        handle_retry_upload(filename, path, cfg);
                    }
                }
            }
        });
        tx
    })
}

fn maybe_toast(cfg: &UmaLadderConfig, title: &str, body: &str) {
    if cfg.toast_notifications {
        crate::hunter::notify(title, body);
    }
}

fn handle_save_and_upload(output: CaptureOutput, cfg: UmaLadderConfig) {
    let dir = captures_dir();
    if let Err(e) = std::fs::create_dir_all(&dir) {
        let msg = format!("Failed creating {}: {e}", dir.display());
        ulog(&msg);
        set_status(StatusKind::Error, msg, false);
        return;
    }

    let path = dir.join(&output.filename);
    if let Err(e) = std::fs::write(&path, &output.bytes) {
        let msg = format!("Failed saving {}: {e}", output.filename);
        ulog(&msg);
        set_status(StatusKind::Error, msg, false);
        return;
    }
    ulog(&format!(
        "saved {} ({} bytes) -> {}",
        output.filename,
        output.bytes.len(),
        path.display()
    ));

    if let Ok(mut g) = state_lock().lock() {
        g.saved_count += 1;
        g.last_fingerprint = Some(output.fingerprint.clone());
        g.history.push_front(CaptureRecord {
            filename: output.filename.clone(),
            path: path.clone(),
            summary: output.summary.clone(),
            status: "Saved locally".into(),
            kind: StatusKind::Idle,
            url: None,
        });
        while g.history.len() > MAX_HISTORY {
            g.history.pop_back();
        }
    }

    if !cfg.auto_upload || !cfg.has_token() {
        let note = if !cfg.has_token() {
            format!("Saved {} (set API token to upload)", output.filename)
        } else {
            format!("Saved {} locally (auto-upload off)", output.filename)
        };
        update_record(&output.filename, &note, StatusKind::Warn, None);
        maybe_toast(&cfg, "Uma Ladder — Saved Locally", &output.summary);
        return;
    }

    set_status(
        StatusKind::Busy,
        format!("Uploading {}\u{2026}", output.filename),
        true,
    );
    perform_upload(&output.filename, &output.summary, &output.bytes, &cfg);
}

fn handle_retry_upload(filename: String, path: PathBuf, cfg: UmaLadderConfig) {
    if !cfg.has_token() {
        set_status(
            StatusKind::Warn,
            "Set an Uma Ladder API token before uploading",
            false,
        );
        return;
    }
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            let msg = format!("Could not read {}: {e}", path.display());
            ulog(&msg);
            update_record(&filename, &msg, StatusKind::Error, None);
            return;
        }
    };
    set_status(
        StatusKind::Busy,
        format!("Uploading {filename}\u{2026}"),
        true,
    );
    perform_upload(&filename, &filename, &bytes, &cfg);
}

fn perform_upload(filename: &str, summary: &str, bytes: &[u8], cfg: &UmaLadderConfig) {
    match client::upload_run(&cfg.api_url, &cfg.api_token, filename, bytes) {
        UploadOutcome::Created { url } => {
            ulog(&format!("uploaded {filename} -> {url:?}"));
            let msg = format!("Uploaded {filename}");
            update_record(filename, &msg, StatusKind::Ok, url.clone());
            maybe_toast(cfg, "Uma Ladder — Uploaded IT Run", summary);
            if cfg.open_after_upload {
                if let Some(u) = url {
                    crate::overlay::open_url(&u);
                }
            }
        }
        UploadOutcome::Duplicate => {
            ulog(&format!("{filename} already on server (409 duplicate)"));
            let msg = format!("Already uploaded ({filename})");
            update_record(filename, &msg, StatusKind::Duplicate, None);
            maybe_toast(cfg, "Uma Ladder — Already Uploaded", summary);
        }
        UploadOutcome::HttpError { code, body_snippet } => {
            ulog(&format!(
                "upload {filename} failed: HTTP {code} — {body_snippet}"
            ));
            let msg = if code == 401 || code == 403 {
                format!("Upload failed: HTTP {code} (check API token)")
            } else {
                format!("Upload failed: HTTP {code}")
            };
            update_record(filename, &msg, StatusKind::Error, None);
            maybe_toast(cfg, "Uma Ladder — Upload Failed", &msg);
        }
        UploadOutcome::Transport(err) => {
            ulog(&format!("upload {filename} network error: {err}"));
            let msg = format!("Upload network error: {err}");
            update_record(filename, &msg, StatusKind::Error, None);
            maybe_toast(cfg, "Uma Ladder — Network Error", &err);
        }
        UploadOutcome::NotConfigured => {
            let msg = format!("Saved {filename} (token missing)");
            update_record(filename, &msg, StatusKind::Warn, None);
        }
    }
}

// ── Public Lifecycle & Triggers ──────────────────────────────────────────────

/// Called once from `boot.rs` while the boot thread is attached to IL2CPP.
pub fn install() -> String {
    let cfg = get_config();
    match scanner::init() {
        Ok((resolved, total)) => {
            let text = if cfg.has_token() {
                format!("Ready ({resolved}/{total} classes · token set)")
            } else {
                format!("Ready ({resolved}/{total} classes · paste token to auto-upload)")
            };
            if let Ok(mut g) = state_lock().lock() {
                g.ready = true;
                g.targets_resolved = resolved;
                g.status_kind = if cfg.has_token() {
                    StatusKind::Ok
                } else {
                    StatusKind::Idle
                };
                g.status_text = text;
            }
            format!("ready ({resolved}/{total} classes)")
        }
        Err(e) => {
            if let Ok(mut g) = state_lock().lock() {
                g.ready = false;
                g.status_kind = StatusKind::Error;
                g.status_text = format!("Unavailable: {e}");
            }
            format!("unavailable ({e})")
        }
    }
}

/// Trigger an immediate manual IT run capture & upload (executed on the next main-thread tick).
pub fn request_extract() {
    let snap = get_ui_snapshot();
    if !snap.ready {
        set_status(
            StatusKind::Error,
            "Uma Ladder scanner not initialized yet",
            false,
        );
        return;
    }
    if snap.busy {
        return;
    }
    set_status(StatusKind::Busy, "Scanning IL2CPP heap\u{2026}", true);
    MANUAL_EXTRACT_REQ.store(true, Ordering::Release);
}

/// Retry uploading a previously saved local capture file.
pub fn retry_upload(filename: String, path: PathBuf) {
    let cfg = get_config();
    let _ = worker_tx().send(WorkerJob::RetryUpload {
        filename,
        path,
        cfg,
    });
}

/// Called from `jp_idle::note_response` whenever an Independent Training result (`progress_log_info`)
/// arrives on the wire. Arms the delayed auto-capture schedule.
pub fn note_idle_result() {
    let cfg = get_config();
    if !cfg.enabled || !cfg.auto_capture {
        return;
    }
    if let Ok(mut g) = state_lock().lock() {
        if !g.ready {
            return;
        }
        g.auto_due_at = Some(Instant::now() + AUTO_INITIAL_DELAY);
        g.auto_attempts_left = AUTO_MAX_ATTEMPTS;
    }
    AUTO_PENDING.store(true, Ordering::Release);
    ulog("IT result packet detected — auto-capture armed");
}

/// Main-thread per-frame pump (called from `ui_tempo::update_hook` inside `seh::guard_void`).
/// Strictly a single atomic load on idle frames; only scans on explicit click or after an IT result.
pub fn pump() {
    let manual = MANUAL_EXTRACT_REQ.swap(false, Ordering::AcqRel);
    let auto_flag = AUTO_PENDING.load(Ordering::Acquire);
    if !manual && !auto_flag {
        return;
    }

    if manual {
        run_scan(false);
        return;
    }

    // Auto-capture schedule check (cheap mutex peek only while an IT capture is pending).
    let due = {
        let Ok(mut g) = state_lock().lock() else {
            return;
        };
        if g.busy || g.auto_attempts_left == 0 {
            if g.auto_attempts_left == 0 {
                g.auto_due_at = None;
                AUTO_PENDING.store(false, Ordering::Release);
            }
            false
        } else if let Some(at) = g.auto_due_at {
            if Instant::now() >= at {
                g.auto_attempts_left = g.auto_attempts_left.saturating_sub(1);
                g.auto_due_at = if g.auto_attempts_left > 0 {
                    Some(Instant::now() + AUTO_RETRY_INTERVAL)
                } else {
                    None
                };
                true
            } else {
                false
            }
        } else {
            AUTO_PENDING.store(false, Ordering::Release);
            false
        }
    };

    if due {
        run_scan(true);
    }
}

fn run_scan(is_auto: bool) {
    let cfg = get_config();
    if !cfg.enabled && is_auto {
        AUTO_PENDING.store(false, Ordering::Release);
        return;
    }

    let t0 = Instant::now();
    match scanner::capture_it_run() {
        Ok(out) => {
            let ms = t0.elapsed().as_millis();
            // Auto-capture dedup: if the Training Log still holds the exact same run we already
            // captured, don't duplicate it (manual click always proceeds).
            if is_auto {
                let is_same = state_lock()
                    .lock()
                    .ok()
                    .and_then(|g| g.last_fingerprint.clone())
                    .map(|prev| prev == out.fingerprint)
                    .unwrap_or(false);
                if is_same {
                    // Keep retrying in case the new Training Log hasn't replaced the old objects yet.
                    let remaining = state_lock()
                        .lock()
                        .ok()
                        .map(|g| g.auto_attempts_left)
                        .unwrap_or(0);
                    if remaining == 0 {
                        AUTO_PENDING.store(false, Ordering::Release);
                    }
                    return;
                }
                // Captured a fresh run — cancel any remaining auto-capture retries.
                if let Ok(mut g) = state_lock().lock() {
                    g.auto_due_at = None;
                    g.auto_attempts_left = 0;
                }
                AUTO_PENDING.store(false, Ordering::Release);
            }

            ulog(&format!(
                "{} capture succeeded in {ms}ms: {} ({})",
                if is_auto { "auto" } else { "manual" },
                out.filename,
                out.summary
            ));
            set_status(StatusKind::Busy, format!("Saving {}\u{2026}", out.filename), true);
            let _ = worker_tx().send(WorkerJob::SaveAndUpload { output: out, cfg });
        }
        Err(CaptureError::NoRunFound) => {
            if is_auto {
                let remaining = state_lock()
                    .lock()
                    .ok()
                    .map(|g| g.auto_attempts_left)
                    .unwrap_or(0);
                if remaining == 0 {
                    AUTO_PENDING.store(false, Ordering::Release);
                    ulog("auto-capture: Training Log objects not found before timeout (click Extract manually while on Training Log)");
                }
            } else {
                ulog("manual extract: no IT run found on heap (open Training Log first)");
                set_status(
                    StatusKind::Warn,
                    "No IT run found \u{2014} open the IT Training Log popup first",
                    false,
                );
            }
        }
        Err(CaptureError::Other(msg)) => {
            if is_auto {
                if let Ok(mut g) = state_lock().lock() {
                    g.auto_due_at = None;
                    g.auto_attempts_left = 0;
                }
                AUTO_PENDING.store(false, Ordering::Release);
            }
            ulog(&format!("capture error: {msg}"));
            set_status(StatusKind::Error, format!("Extract failed: {msg}"), false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_training_umaladder_moe() {
        let cfg = UmaLadderConfig::default();
        assert_eq!(cfg.api_url, "https://training.umaladder.moe");
        assert!(cfg.enabled);
        assert!(cfg.auto_capture);
        assert!(cfg.auto_upload);
        assert!(!cfg.open_after_upload);
        assert!(!cfg.has_token());
    }

    #[test]
    fn config_roundtrips_json() {
        let cfg = UmaLadderConfig {
            enabled: true,
            auto_capture: false,
            auto_upload: true,
            api_url: "https://training.umaladder.moe".into(),
            api_token: "tok_secret_123".into(),
            open_after_upload: true,
            toast_notifications: false,
        };
        assert!(cfg.has_token());
        let s = serde_json::to_string(&cfg).unwrap();
        let back: UmaLadderConfig = serde_json::from_str(&s).unwrap();
        assert_eq!(back.api_token, "tok_secret_123");
        assert!(!back.auto_capture);
        assert!(back.open_after_upload);
    }
}
