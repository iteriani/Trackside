//! Append-to-file logging with wall-clock timestamps + levels.
//!
//! Two tiers:
//!   * `log` / `warn` / `error` — ALWAYS written to `trackside-native.log`, timestamped and
//!     level-tagged so events can be correlated in time and filtered by severity.
//!   * `debug` — only written when the **Verbose diagnostics** toggle is on. This is the tier
//!     that makes the toggle actually do something: flip it on, reproduce, send the log.
//!
//! `log_to` stays RAW (no prefix) for structured one-shot dumps (scan reports, the diag
//! report, loadprof CSV) where a per-line timestamp would corrupt the format.

use std::fmt::Write as FmtWrite;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Cap each log file at 8 MiB and keep at most 1 rotated backup (`*.1`), bounding total
/// disk footprint to <= 16 MiB per log file across multi-hour/multi-day sessions.
const MAX_LOG_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Shrink the reusable native line buffer if an unusually huge log line grew it past 16 KiB.
const LINE_BUF_SHRINK_THRESHOLD: usize = 16 * 1024;
const LINE_BUF_KEEP_CAP: usize = 4 * 1024;

// ── wall-clock timestamp (Win32, dependency-free, Windows-only target) ──────────
#[repr(C)]
#[derive(Default)]
struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}
extern "system" {
    fn GetLocalTime(t: *mut SystemTime);
}

#[inline]
fn local_time() -> SystemTime {
    let mut t = SystemTime::default();
    unsafe { GetLocalTime(&mut t) };
    t
}

// Monotonic line counter — a stable ordering key even if two lines land in the same
// millisecond, and a quick "how much happened" gauge.
static SEQ: AtomicUsize = AtomicUsize::new(0);

/// Cached `<dll_dir>/trackside-logs/` directory so logging never repeats `GetModuleHandleW`,
/// `GetModuleFileNameW`, or `create_dir_all` on every line.
fn log_dir() -> &'static PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let probe = crate::paths::log_file("trackside-native.log");
        probe.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
    })
}

fn backup_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".1");
    PathBuf::from(os)
}

/// If `path` exists and is at or above `max_bytes`, rotate it to `<path>.1` (replacing any
/// prior backup). Best-effort and silent on error — logging must never panic or take down a hook.
fn rotate_if_oversized(path: &Path, max_bytes: u64) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    if meta.len() < max_bytes {
        return;
    }
    let bak = backup_path_for(path);
    let _ = std::fs::remove_file(&bak);
    if std::fs::rename(path, &bak).is_err() {
        // Fallback if another reader holds a share-incompatible handle: truncate in place.
        let _ = OpenOptions::new().write(true).truncate(true).open(path);
    }
}

struct NativeLogState {
    path: PathBuf,
    file: Option<File>,
    written_bytes: u64,
    line_buf: String,
}

impl NativeLogState {
    fn new() -> Self {
        Self {
            path: log_dir().join("trackside-native.log"),
            file: None,
            written_bytes: 0,
            line_buf: String::with_capacity(512),
        }
    }

    fn ensure_open(&mut self) -> bool {
        if self.file.is_some() && self.written_bytes >= MAX_LOG_FILE_BYTES {
            self.file = None;
            rotate_if_oversized(&self.path, MAX_LOG_FILE_BYTES);
            self.written_bytes = 0;
        }
        if self.file.is_none() {
            rotate_if_oversized(&self.path, MAX_LOG_FILE_BYTES);
            let Ok(f) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
            else {
                return false;
            };
            self.written_bytes = f.metadata().map(|m| m.len()).unwrap_or(0);
            self.file = Some(f);
        }
        self.file.is_some()
    }

    fn write_formatted(&mut self, t: &SystemTime, level: &str, seq: usize, msg: &str) {
        format_native_line_into(&mut self.line_buf, t, level, seq, msg);
        let len = self.line_buf.len() as u64;
        if self.ensure_open() {
            let ok = self
                .file
                .as_mut()
                .map(|f| f.write_all(self.line_buf.as_bytes()).is_ok())
                .unwrap_or(false);
            if ok {
                self.written_bytes = self.written_bytes.saturating_add(len);
            } else {
                // Reopen on next write if handle went bad.
                self.file = None;
            }
        }
        if self.line_buf.capacity() > LINE_BUF_SHRINK_THRESHOLD {
            self.line_buf.clear();
            self.line_buf.shrink_to(LINE_BUF_KEEP_CAP);
        }
    }
}

fn format_native_line_into(buf: &mut String, t: &SystemTime, level: &str, seq: usize, msg: &str) {
    buf.clear();
    let _ = writeln!(
        buf,
        "[{:02}:{:02}:{:02}.{:03}] {level} #{seq:<6} {msg}",
        t.hour, t.minute, t.second, t.milliseconds
    );
}

fn native_state() -> &'static Mutex<NativeLogState> {
    static ST: OnceLock<Mutex<NativeLogState>> = OnceLock::new();
    ST.get_or_init(|| Mutex::new(NativeLogState::new()))
}

/// Raw append — no timestamp/level. For structured dumps. Silent on failure (logging must
/// never take down a hook). Rotates automatically if the file grows past 8 MiB.
pub fn log_to(file: &str, msg: &str) {
    let path = log_dir().join(file);
    rotate_if_oversized(&path, MAX_LOG_FILE_BYTES);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{msg}");
    }
}

/// Write one timestamped, level-tagged line to the native log.
/// Keeps a persistent file handle + reusable scratch buffer (zero per-line heap allocations
/// and zero per-line CreateFileW/CloseHandle syscalls).
fn native(level: &str, msg: &str) {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let t = local_time();
    if let Ok(mut st) = native_state().lock() {
        st.write_formatted(&t, level, n, msg);
    }
}

/// INFO — always written. (Every existing `tools::log(..)` call site routes here, so they all
/// gain timestamps/levels for free.)
pub fn log(msg: &str) {
    native("INFO ", msg);
}

/// WARN — always written. Recoverable oddities (a resolve miss with a fallback, a skipped item).
pub fn warn(msg: &str) {
    native("WARN ", msg);
}

/// ERROR — always written. A feature genuinely failed (hook didn't install, a call errored).
pub fn error(msg: &str) {
    native("ERROR", msg);
}

/// DEBUG — written ONLY when Verbose diagnostics is on. Detailed per-event tracing: packet
/// types, screen captures, per-click Apply steps, recommend inputs/outputs. Cheap when off
/// (one relaxed atomic load), so it's safe to sprinkle at event points — but keep it OUT of
/// per-frame hot loops.
pub fn debug(msg: &str) {
    if crate::diag::enabled() {
        native("DBG  ", msg);
    }
}

/// Is verbose (debug) logging on? For callers that want to skip building an expensive message.
pub fn debug_enabled() -> bool {
    crate::diag::enabled()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_native_line_into_reuses_buffer_with_expected_prefix() {
        let mut buf = String::with_capacity(256);
        let t = SystemTime {
            hour: 9,
            minute: 5,
            second: 7,
            milliseconds: 42,
            ..Default::default()
        };
        format_native_line_into(&mut buf, &t, "INFO ", 12, "hello");
        assert_eq!(buf, "[09:05:07.042] INFO  #12     hello\n");
        let ptr_before = buf.as_ptr();
        format_native_line_into(&mut buf, &t, "WARN ", 13, "world");
        assert_eq!(buf, "[09:05:07.042] WARN  #13     world\n");
        assert_eq!(buf.as_ptr(), ptr_before, "buffer should be reused without reallocating");
    }

    #[test]
    fn rotate_if_oversized_caps_disk_usage_and_keeps_single_backup() {
        let dir = std::env::temp_dir().join(format!("ts_log_rot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("test-native.log");
        let bak = backup_path_for(&p);

        std::fs::write(&p, vec![b'a'; 128]).unwrap();
        rotate_if_oversized(&p, 256);
        assert!(p.exists(), "under cap should not rotate");
        assert!(!bak.exists());

        rotate_if_oversized(&p, 64);
        assert!(!p.exists(), "oversized file should be moved to .1 backup");
        assert_eq!(std::fs::metadata(&bak).unwrap().len(), 128);

        // Second rotation overwrites .1 cleanly rather than accumulating backups
        std::fs::write(&p, vec![b'b'; 80]).unwrap();
        rotate_if_oversized(&p, 64);
        assert!(!p.exists());
        assert_eq!(std::fs::metadata(&bak).unwrap().len(), 80);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
