//! Background auto-downloader for Sweepy Grand Masters NN weight binaries
//! (`trackside-gm-generalist.bin` and `trackside-gm-satono.bin`).
//!
//! Design goals:
//! - **Zero boot impact:** runs strictly on a low-priority background thread after startup settles.
//! - **Dual-repo discovery:** checks `b4216/Tokei` and `iteriani/Trackside` GitHub Releases and
//!   selects the newest non-draft release asset for each managed `.bin` file independently.
//! - **Exact SHA-256 deduplication & verification:** uses GitHub's `digest: "sha256:..."` asset
//!   field to skip unchanged files without redundant traffic, verifies downloaded bytes before
//!   writing, and parses the downloaded temp file with `GmevModel::load_file` before atomically
//!   swapping it into place.
//! - **Dev-safe:** during automatic startup checks, if a local `.bin` file differs from the
//!   remote release, was not installed by this updater, and has a newer mtime than the remote
//!   asset, the local file is preserved (manual "Update .bin" overrides).
//! - **Zero-restart hot reload:** calls `nn_ev::reload_models()` + `reask_now()` immediately
//!   whenever any weight file is downloaded or updated.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};

use crate::sweepy::nn_ev::GmevModel;
use crate::sweepy::stripper::sha256_hex;

/// Managed weight filenames placed next to `trackside.dll`.
pub const WEIGHT_FILES: [&str; 2] = [
    "trackside-gm-generalist.bin",
    "trackside-gm-satono.bin",
];

/// GitHub repositories checked for non-draft releases carrying Sweepy weight assets.
/// Upstream `b4216/Tokei` is checked alongside `iteriani/Trackside`; the newest published
/// release asset wins per file.
const RELEASE_REPOS: [&str; 2] = ["b4216/Tokei", "iteriani/Trackside"];

const SIDECAR_FILE: &str = "trackside-gm-weights.json";
const MIN_WEIGHT_BYTES: usize = 16 * 1024;
const MAX_WEIGHT_BYTES: usize = 64 * 1024 * 1024;

pub const PHASE_IDLE: u8 = 0;
pub const PHASE_CHECKING: u8 = 1;
pub const PHASE_DOWNLOADING: u8 = 2;

static RUNNING: AtomicBool = AtomicBool::new(false);
static PHASE: AtomicU8 = AtomicU8::new(PHASE_IDLE);

#[derive(Debug, Clone, Default, Serialize)]
pub struct WeightsUpdateStatus {
    pub phase: u8,
    pub busy: bool,
    pub message: String,
    pub tag: String,
    pub error: String,
}

fn status_store() -> &'static Mutex<WeightsUpdateStatus> {
    static STORE: OnceLock<Mutex<WeightsUpdateStatus>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(WeightsUpdateStatus::default()))
}

fn set_status(phase: u8, message: impl Into<String>, tag: Option<String>, error: Option<String>) {
    PHASE.store(phase, Ordering::Relaxed);
    if let Ok(mut s) = status_store().lock() {
        s.phase = phase;
        s.busy = phase != PHASE_IDLE;
        s.message = message.into();
        if let Some(t) = tag {
            s.tag = t;
        }
        if let Some(e) = error {
            s.error = e;
        }
    }
}

pub fn is_busy() -> bool {
    RUNNING.load(Ordering::Relaxed)
}

pub fn status_snapshot() -> WeightsUpdateStatus {
    let mut snap = status_store()
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    snap.phase = PHASE.load(Ordering::Relaxed);
    snap.busy = RUNNING.load(Ordering::Relaxed);
    snap
}

pub fn status_json() -> J {
    let s = status_snapshot();
    json!({
        "phase": s.phase,
        "busy": s.busy,
        "message": s.message,
        "tag": s.tag,
        "error": s.error,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SidecarAsset {
    repo: String,
    tag: String,
    sha256: String,
    updated_at: String,
    size: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WeightsSidecar {
    files: BTreeMap<String, SidecarAsset>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RemoteAsset {
    pub repo: String,
    pub tag: String,
    pub name: String,
    pub download_url: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub published_at: String,
    pub updated_at: String,
    pub updated_epoch: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AssetDecision {
    UpToDate,
    KeepLocalNewer,
    Download(&'static str),
}

/// Returns true only for trusted GitHub HTTPS release-asset hosts.
pub(crate) fn is_allowed_download_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest.split('/').next().unwrap_or("");
    matches!(
        host,
        "github.com" | "objects.githubusercontent.com" | "release-assets.githubusercontent.com" | "api.github.com"
    )
}

/// Extract lowercase 64-hex SHA-256 from GitHub's `"sha256:<hex>"` asset digest field.
pub(crate) fn parse_sha256_digest(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    let hex = s.strip_prefix("sha256:").unwrap_or(s).trim();
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

/// Parse an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) into Unix epoch seconds.
pub(crate) fn parse_iso8601_utc_secs(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.len() < 20 || !s.is_ascii() || !s.ends_with('Z') {
        return None;
    }
    let b = s.as_bytes();
    if b[4] != b'-' || b[7] != b'-' || (b[10] != b'T' && b[10] != b't') || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: u32 = s[5..7].parse().ok()?;
    let day: u32 = s[8..10].parse().ok()?;
    let hour: u32 = s[11..13].parse().ok()?;
    let min: u32 = s[14..16].parse().ok()?;
    let sec: u32 = s[17..19].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 59 {
        return None;
    }
    // Howard Hinnant's days-from-civil algorithm (UTC proleptic Gregorian).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    Some(days * 86_400 + (hour as i64) * 3_600 + (min as i64) * 60 + (sec as i64))
}

/// Parse GitHub `/releases` JSON array for one repo and extract matching managed weight assets.
pub(crate) fn extract_release_assets(repo: &str, releases: &J) -> Vec<RemoteAsset> {
    let Some(arr) = releases.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for rel in arr {
        if rel.get("draft").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        let tag = rel
            .get("tag_name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if tag.is_empty() {
            continue;
        }
        let published_at = rel
            .get("published_at")
            .or_else(|| rel.get("created_at"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let Some(assets) = rel.get("assets").and_then(|v| v.as_array()) else {
            continue;
        };
        for a in assets {
            let Some(name) = a.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            if !WEIGHT_FILES.contains(&name) {
                continue;
            }
            let Some(url) = a.get("browser_download_url").and_then(|v| v.as_str()) else {
                continue;
            };
            if !is_allowed_download_url(url) {
                continue;
            }
            let size = a.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            if (size as usize) < MIN_WEIGHT_BYTES || (size as usize) > MAX_WEIGHT_BYTES {
                continue;
            }
            let updated_at = a
                .get("updated_at")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| published_at.clone());
            let updated_epoch = parse_iso8601_utc_secs(&updated_at)
                .or_else(|| parse_iso8601_utc_secs(&published_at));
            let sha256 = parse_sha256_digest(a.get("digest").and_then(|v| v.as_str()));
            out.push(RemoteAsset {
                repo: repo.to_string(),
                tag: tag.clone(),
                name: name.to_string(),
                download_url: url.to_string(),
                size,
                sha256,
                published_at: published_at.clone(),
                updated_at,
                updated_epoch,
            });
        }
    }
    out
}

/// Select the newest candidate per managed weight filename across all queried repos.
pub(crate) fn pick_newest_assets(candidates: Vec<RemoteAsset>) -> BTreeMap<String, RemoteAsset> {
    let mut best: BTreeMap<String, RemoteAsset> = BTreeMap::new();
    for cand in candidates {
        let replace = match best.get(&cand.name) {
            None => true,
            Some(cur) => {
                let c_ts = cand.updated_epoch.unwrap_or(0);
                let cur_ts = cur.updated_epoch.unwrap_or(0);
                if c_ts != cur_ts {
                    c_ts > cur_ts
                } else {
                    // Tie-breaker: prefer primary upstream repo (`b4216/Tokei`).
                    cur.repo != RELEASE_REPOS[0] && cand.repo == RELEASE_REPOS[0]
                }
            }
        };
        if replace {
            best.insert(cand.name.clone(), cand);
        }
    }
    best
}

/// Decide whether a managed weight file should be downloaded, skipped, or preserved locally.
pub(crate) fn decide_asset_action(
    local_exists: bool,
    local_sha256: Option<&str>,
    local_mtime_secs: Option<i64>,
    remote_sha256: Option<&str>,
    remote_updated_secs: Option<i64>,
    sidecar_sha256: Option<&str>,
    force: bool,
) -> AssetDecision {
    if !local_exists {
        return AssetDecision::Download("missing");
    }
    if let (Some(l), Some(r)) = (local_sha256, remote_sha256) {
        if l.eq_ignore_ascii_case(r) {
            return AssetDecision::UpToDate;
        }
    }
    if force {
        return AssetDecision::Download("manual update");
    }
    // If the file currently on disk was installed by our updater (matches sidecar hash),
    // automatically upgrade it to the newer release asset.
    if let (Some(l), Some(sc)) = (local_sha256, sidecar_sha256) {
        if l.eq_ignore_ascii_case(sc) {
            return AssetDecision::Download("newer release");
        }
    }
    // If the local file has no matching sidecar (e.g. bundled manually earlier) and is older
    // than the remote release asset, auto-upgrade it.
    if let (Some(l_ts), Some(r_ts)) = (local_mtime_secs, remote_updated_secs) {
        // 5-minute slack avoids clock skew triggering spurious overwrites.
        if l_ts + 300 < r_ts {
            return AssetDecision::Download("older local weights");
        }
        return AssetDecision::KeepLocalNewer;
    }
    AssetDecision::Download("update")
}

fn base_dir() -> PathBuf {
    crate::sweepy::config_path()
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(crate::paths::dll_dir)
}

fn sidecar_path(dir: &Path) -> PathBuf {
    dir.join(SIDECAR_FILE)
}

fn load_sidecar(dir: &Path) -> WeightsSidecar {
    fs::read_to_string(sidecar_path(dir))
        .ok()
        .and_then(|s| serde_json::from_str::<WeightsSidecar>(&s).ok())
        .unwrap_or_default()
}

fn save_sidecar(dir: &Path, sc: &WeightsSidecar) {
    let path = sidecar_path(dir);
    let tmp = path.with_extension("json.tmp");
    if let Ok(text) = serde_json::to_string_pretty(sc) {
        if fs::write(&tmp, text).is_ok() {
            if fs::rename(&tmp, &path).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        }
    }
}

fn file_mtime_epoch(path: &Path) -> Option<i64> {
    let mtime = fs::metadata(path).ok()?.modified().ok()?;
    mtime
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs() as i64)
}

fn file_sha256_hex(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    Some(sha256_hex(&bytes))
}

/// Validate downloaded bytes (size + optional SHA-256 + GMEV parse) and atomically swap into `dest`.
pub(crate) fn write_and_validate_weight(
    dest: &Path,
    bytes: &[u8],
    expected_sha256: Option<&str>,
) -> Result<String, String> {
    if bytes.len() < MIN_WEIGHT_BYTES || bytes.len() > MAX_WEIGHT_BYTES {
        return Err(format!(
            "unexpected weight size ({} bytes)",
            bytes.len()
        ));
    }
    let actual_sha = sha256_hex(bytes);
    if let Some(exp) = expected_sha256 {
        if !actual_sha.eq_ignore_ascii_case(exp) {
            return Err(format!(
                "SHA-256 mismatch (got {}…, expected {}…)",
                &actual_sha[..12.min(actual_sha.len())],
                &exp[..12.min(exp.len())]
            ));
        }
    }
    let tmp = dest.with_extension("bin.tmp");
    fs::write(&tmp, bytes).map_err(|e| format!("write temp weight: {e}"))?;
    if let Err(e) = GmevModel::load_file(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("invalid GMEV model payload: {e}"));
    }
    if let Err(e) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("atomic swap failed: {e}"));
    }
    Ok(actual_sha)
}

/// Spawn a non-blocking background check/download for Sweepy NN weights.
///
/// - `force = false`: startup auto-check (delays briefly so game boot & D3D11 init are untouched,
///   skips overwriting newer local dev weights).
/// - `force = true`: user-triggered check/update (starts immediately and overwrites differing files).
pub fn check_async(force: bool) {
    if RUNNING
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("sweepy-weights-updater".into())
        .spawn(move || {
            struct ResetGuard;
            impl Drop for ResetGuard {
                fn drop(&mut self) {
                    PHASE.store(PHASE_IDLE, Ordering::Relaxed);
                    RUNNING.store(false, Ordering::SeqCst);
                }
            }
            let _guard = ResetGuard;
            if !force {
                // Keep game startup & D3D11 initialization completely uncontended.
                std::thread::sleep(Duration::from_millis(2500));
                if !crate::sweepy::is_enabled() || !crate::sweepy::get_config().auto_download_weights {
                    return;
                }
            }
            run_check(force);
        });
    if spawned.is_err() {
        PHASE.store(PHASE_IDLE, Ordering::Relaxed);
        RUNNING.store(false, Ordering::SeqCst);
    }
}

fn run_check(force: bool) {
    set_status(PHASE_CHECKING, "Checking GitHub for Sweepy NN weights...", None, Some(String::new()));
    let mut candidates = Vec::new();
    let mut last_net_err = String::new();

    for repo in RELEASE_REPOS {
        let url = format!("https://api.github.com/repos/{repo}/releases?per_page=10");
        match crate::http::get_string(&url) {
            Ok(body) => match serde_json::from_str::<J>(&body) {
                Ok(val) => {
                    let found = extract_release_assets(repo, &val);
                    candidates.extend(found);
                }
                Err(e) => {
                    last_net_err = format!("{repo} JSON parse: {e}");
                }
            },
            Err(e) => {
                last_net_err = format!("{repo}: {e}");
            }
        }
    }

    let best = pick_newest_assets(candidates);
    if best.is_empty() {
        let msg = if last_net_err.is_empty() {
            "No published Sweepy NN weight assets found".to_string()
        } else {
            format!("Weight check failed ({last_net_err})")
        };
        crate::tools::log(&format!("[sweepy-weights] {msg}"));
        set_status(PHASE_IDLE, msg.clone(), None, Some(msg));
        return;
    }

    let dir = base_dir();
    let mut sidecar = load_sidecar(&dir);
    let mut downloaded = 0usize;
    let mut kept_local = 0usize;
    let mut errors: Vec<String> = Vec::new();
    let mut latest_tag = String::new();

    for name in WEIGHT_FILES {
        let Some(asset) = best.get(name) else {
            continue;
        };
        if latest_tag.is_empty() {
            latest_tag = asset.tag.clone();
        }
        let dest = dir.join(name);
        let local_exists = dest.is_file();
        let local_sha = if local_exists { file_sha256_hex(&dest) } else { None };
        let local_mtime = if local_exists { file_mtime_epoch(&dest) } else { None };
        let sidecar_sha = sidecar.files.get(name).map(|s| s.sha256.as_str());

        match decide_asset_action(
            local_exists,
            local_sha.as_deref(),
            local_mtime,
            asset.sha256.as_deref(),
            asset.updated_epoch,
            sidecar_sha,
            force,
        ) {
            AssetDecision::UpToDate => {
                // Seed sidecar so future releases know this file matches a published asset.
                if let Some(sha) = local_sha {
                    sidecar.files.insert(
                        name.to_string(),
                        SidecarAsset {
                            repo: asset.repo.clone(),
                            tag: asset.tag.clone(),
                            sha256: sha,
                            updated_at: asset.updated_at.clone(),
                            size: asset.size,
                        },
                    );
                }
            }
            AssetDecision::KeepLocalNewer => {
                kept_local += 1;
                crate::tools::log(&format!(
                    "[sweepy-weights] Keeping newer local {name} (release {} is older; click Update .bin to overwrite)",
                    asset.tag
                ));
            }
            AssetDecision::Download(reason) => {
                set_status(
                    PHASE_DOWNLOADING,
                    format!("Downloading {name} ({})...", asset.tag),
                    Some(asset.tag.clone()),
                    None,
                );
                crate::tools::log(&format!(
                    "[sweepy-weights] Downloading {name} from {}/{} ({reason}, {} bytes)",
                    asset.repo, asset.tag, asset.size
                ));
                match crate::http::get(&asset.download_url) {
                    Ok(bytes) => {
                        match write_and_validate_weight(&dest, &bytes, asset.sha256.as_deref()) {
                            Ok(sha) => {
                                downloaded += 1;
                                sidecar.files.insert(
                                    name.to_string(),
                                    SidecarAsset {
                                        repo: asset.repo.clone(),
                                        tag: asset.tag.clone(),
                                        sha256: sha,
                                        updated_at: asset.updated_at.clone(),
                                        size: bytes.len() as u64,
                                    },
                                );
                                crate::tools::log(&format!(
                                    "[sweepy-weights] Installed {name} ({}) cleanly",
                                    asset.tag
                                ));
                            }
                            Err(e) => {
                                crate::tools::log(&format!(
                                    "[sweepy-weights] Validation failed for {name}: {e}"
                                ));
                                errors.push(format!("{name}: {e}"));
                            }
                        }
                    }
                    Err(e) => {
                        crate::tools::log(&format!(
                            "[sweepy-weights] Download failed for {name}: {e}"
                        ));
                        errors.push(format!("{name}: {e}"));
                    }
                }
            }
        }
    }

    save_sidecar(&dir, &sidecar);

    if downloaded > 0 {
        crate::sweepy::nn_ev::reload_models();
        crate::sweepy::reask_now();
    }

    if !errors.is_empty() {
        let err = errors.join("; ");
        set_status(
            PHASE_IDLE,
            format!("Weights update partial error: {err}"),
            Some(latest_tag),
            Some(err),
        );
    } else if downloaded > 0 {
        set_status(
            PHASE_IDLE,
            format!("Updated {downloaded} weight file(s) ({latest_tag})"),
            Some(latest_tag),
            Some(String::new()),
        );
    } else if kept_local > 0 {
        set_status(
            PHASE_IDLE,
            format!("Local weights newer than {latest_tag} (kept)"),
            Some(latest_tag),
            Some(String::new()),
        );
    } else {
        set_status(
            PHASE_IDLE,
            format!("Weights up to date ({latest_tag})"),
            Some(latest_tag),
            Some(String::new()),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso8601_utc_parser_handles_known_dates() {
        assert_eq!(parse_iso8601_utc_secs("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(parse_iso8601_utc_secs("2026-12-31T23:59:59Z"), Some(1_798_761_599));
        assert_eq!(parse_iso8601_utc_secs("2027-01-01T00:25:14Z"), Some(1_798_763_114));
        assert_eq!(parse_iso8601_utc_secs("bad-date"), None);
    }

    #[test]
    fn parse_sha256_digest_accepts_prefixed_and_rejects_bad() {
        let h = "5bd112c2cf92dcc583043f91126e0c394fc17f938d3bd4140fe84ca7d89ad812";
        assert_eq!(parse_sha256_digest(Some(&format!("sha256:{h}"))), Some(h.to_string()));
        assert_eq!(parse_sha256_digest(Some("sha256:tooshort")), None);
        assert_eq!(parse_sha256_digest(None), None);
    }

    #[test]
    fn allowed_download_url_blocks_untrusted_hosts() {
        assert!(is_allowed_download_url(
            "https://github.com/iteriani/Trackside/releases/download/sweepy-weights-v21/trackside-gm-satono.bin"
        ));
        assert!(is_allowed_download_url(
            "https://objects.githubusercontent.com/github-production-release-asset/123"
        ));
        assert!(!is_allowed_download_url("http://github.com/foo/bar.bin"));
        assert!(!is_allowed_download_url("https://evil.example.com/trackside-gm-satono.bin"));
    }

    #[test]
    fn pick_newest_assets_prefers_latest_timestamp_across_repos() {
        let fork_rel = json!([{
            "tag_name": "sweepy-weights-v21",
            "draft": false,
            "published_at": "2027-01-01T00:25:15Z",
            "assets": [{
                "name": "trackside-gm-satono.bin",
                "size": 3687376,
                "updated_at": "2027-01-01T00:25:14Z",
                "digest": "sha256:7ca5b4c98aa969a19e9e7be99cc36011cf939d81b11dd1d989df0f6c0aceea75",
                "browser_download_url": "https://github.com/iteriani/Trackside/releases/download/sweepy-weights-v21/trackside-gm-satono.bin"
            }]
        }]);
        let upstream_rel = json!([{
            "tag_name": "v1.2.4",
            "draft": false,
            "published_at": "2027-01-05T12:00:00Z",
            "assets": [{
                "name": "trackside-gm-satono.bin",
                "size": 3687376,
                "updated_at": "2027-01-05T12:00:00Z",
                "digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "browser_download_url": "https://github.com/b4216/Tokei/releases/download/v1.2.4/trackside-gm-satono.bin"
            }]
        }]);
        let mut all = extract_release_assets("iteriani/Trackside", &fork_rel);
        all.extend(extract_release_assets("b4216/Tokei", &upstream_rel));
        let picked = pick_newest_assets(all);
        let sat = picked.get("trackside-gm-satono.bin").expect("picked");
        assert_eq!(sat.repo, "b4216/Tokei");
        assert_eq!(sat.tag, "v1.2.4");
    }

    #[test]
    fn decide_asset_action_dedupes_upgrades_and_protects_local_dev_weights() {
        let old_h = "1111111111111111111111111111111111111111111111111111111111111111";
        let new_h = "2222222222222222222222222222222222222222222222222222222222222222";
        // Missing -> download
        assert_eq!(
            decide_asset_action(false, None, None, Some(new_h), Some(2000), None, false),
            AssetDecision::Download("missing")
        );
        // Same SHA -> up to date (even on force!)
        assert_eq!(
            decide_asset_action(true, Some(new_h), Some(1000), Some(new_h), Some(2000), None, true),
            AssetDecision::UpToDate
        );
        // Managed by sidecar -> auto-upgrade
        assert_eq!(
            decide_asset_action(true, Some(old_h), Some(9999), Some(new_h), Some(2000), Some(old_h), false),
            AssetDecision::Download("newer release")
        );
        // Older local file without sidecar -> auto-upgrade
        assert_eq!(
            decide_asset_action(true, Some(old_h), Some(1000), Some(new_h), Some(2000), None, false),
            AssetDecision::Download("older local weights")
        );
        // Newer local dev file without sidecar -> keep on auto-check, download on manual force
        assert_eq!(
            decide_asset_action(true, Some(old_h), Some(5000), Some(new_h), Some(2000), None, false),
            AssetDecision::KeepLocalNewer
        );
        assert_eq!(
            decide_asset_action(true, Some(old_h), Some(5000), Some(new_h), Some(2000), None, true),
            AssetDecision::Download("manual update")
        );
    }

    #[test]
    fn write_and_validate_weight_rejects_corrupt_payload_without_touching_dest() {
        let dir = std::env::temp_dir().join(format!("sweepy_wt_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let dest = dir.join("trackside-gm-satono.bin");
        fs::write(&dest, b"original-sentinel").unwrap();

        let bad_payload = vec![0x42u8; 32 * 1024];
        let res = write_and_validate_weight(&dest, &bad_payload, None);
        assert!(res.is_err(), "corrupt bytes must be rejected by GMEV header parser");
        assert_eq!(fs::read(&dest).unwrap(), b"original-sentinel");
        assert!(!dest.with_extension("bin.tmp").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
