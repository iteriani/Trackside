//! Hybrid Goal-Conditioned Strategy Coach (Sweepy RL Baseline + Gemini / AGY Decision Override).
//!
//! Layers a goal-conditioned strategic decision model on top of Sweepy's fast RL baseline:
//!   - Tier 1 (0ms deterministic GM guardrails): Senior New Year SP, Extra Training +5 Energy,
//!     Pop ready Red Burst before T48/T72/T78, Hard Hold Red when <=4 turns before an anchor.
//!   - Tier 2 (Decision Model — Gemini REST API or persistent local `agy` CLI):
//!     Receives the lossless decrypted turn state, Grand Masters pyramid & per-facility shard
//!     colors, exact stat deficits vs. the user's Career Ace Blueprint (e.g. CM24 Long S Ace:
//!     1500/1200/1200/900/1200 + 3/5/3+ Goddess levels), and Sweepy RL's baseline pick.
//!     Returns a strict JSON enum (`follow_sweepy` or a validated legal override + short reason).
//!
//! Safety guarantees:
//!   - Defaults OFF until explicitly enabled.
//!   - Every override is strictly validated against legal actions on the current turn.
//!   - Any timeout, HTTP error, quota exhaustion (402/429), or invalid JSON falls back cleanly
//!     to Sweepy RL so Autoplay never stalls.
//!   - Raw API keys are NEVER logged or printed.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};

use crate::sweepy::catalog::catalog;
use crate::sweepy::client;
use crate::sweepy::{
    event_choices, find_command_row, goddess_label, j_i64, summarize_training_row, AdviceAction,
    AdviceSnap, SweepyConfig,
};

pub const DEFAULT_GEMINI_MODEL: &str = "gemini-2.5-flash";
pub const DEFAULT_AGY_MODEL: &str = "gemini-4-hydrogen-low";

const ANCESTORS_SUPPORT_CARD_ID: i64 = 30137;
const ANCESTORS_PASSION_EFFECT_ID: i64 = 102;
const RED_ANCHOR_TURNS: [i64; 3] = [48, 72, 78];
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const GEMINI_TIMEOUT_MS: i32 = 15_000;
const AGY_TIMEOUT_SECS: u64 = 25;
const AGY_MAX_TURNS: usize = 24;

// ── Persisted Config (`StrategyCoachConfig` inside `trackside-sweepy.json`) ──

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CareerBlueprint {
    pub preset_slug: String,
    pub name: String,
    pub goal_prompt: String,             // Natural-language goal prompt (auto-parsed + sent verbatim)
    pub target_stats: [i64; 5],          // [Spd, Sta, Pow, Gut, Wit]
    pub target_distance: String,         // e.g. "Long S", "Medium S", "Mile S"
    pub target_goddess_levels: [i64; 3], // [Red, Blue, Yellow] e.g. [3, 5, 3]
    pub prefer_red_anchors: bool,        // Pop/Hold Red for T48 (WBC), T72 (SWBC), T78 (GM Final)
    pub custom_notes: String,
}

impl Default for CareerBlueprint {
    fn default() -> Self {
        blueprint_preset("cm24_long_s")
    }
}

pub struct BlueprintPresetMeta {
    pub slug: &'static str,
    pub label: &'static str,
}

pub const BLUEPRINT_PRESETS: &[BlueprintPresetMeta] = &[
    BlueprintPresetMeta {
        slug: "cm24_long_s",
        label: "CM24 Long S Ace (1500/1200/1200/900/1200 · R5/B3+/Y3)",
    },
    BlueprintPresetMeta {
        slug: "cm_med_ace",
        label: "CM Medium S Ace (1500/950/1250/950/1200 · R5/B3+/Y3)",
    },
    BlueprintPresetMeta {
        slug: "cm_mile_ace",
        label: "CM Sprint/Mile S Ace (1500/650/1300/1100/1200 · R5/B3+/Y3)",
    },
    BlueprintPresetMeta {
        slug: "score_balanced",
        label: "GM Balanced Scoremax (1500/1000/1200/1000/1200 · R5/B3+/Y3)",
    },
    BlueprintPresetMeta {
        slug: "parent_farm",
        label: "Parent Farm (1100/650/1100/450/650 · G1 Sparks & R5/B3+/Y3)",
    },
];

pub fn blueprint_preset(slug: &str) -> CareerBlueprint {
    match slug {
        "cm_med_ace" => CareerBlueprint {
            preset_slug: "cm_med_ace".into(),
            name: "CM Medium S Ace (2000-2400m)".into(),
            goal_prompt: "CM Medium S ace: 1500/950/1250/950/1200, 5/3/3+ goddesses (R:5 B:3+ Y:3; 1/1/1 Y1 -> 2/2/2 Y2 -> 5/3/3+ end), Red bursts on T48/T72/T78.".into(),
            target_stats: [1500, 950, 1250, 950, 1200],
            target_distance: "Medium S".into(),
            target_goddess_levels: [5, 3, 3],
            prefer_red_anchors: true,
            custom_notes: "Medium S CM ace: max Speed 1500, Power 1250+, Wit 1200, Stamina 900-1000, Guts 900-1000. Target 1/1/1 Y1 -> 2/2/2 Y2 -> R:5 B:3+ Y:3 and Red bursts on T48/T72/T78.".into(),
        },
        "cm_mile_ace" => CareerBlueprint {
            preset_slug: "cm_mile_ace".into(),
            name: "CM Sprint/Mile S Ace (1200-1600m)".into(),
            goal_prompt: "CM Sprint/Mile S ace: 1500/650/1300/1100/1200, 5/3/3+ goddesses (R:5 B:3+ Y:3; 1/1/1 Y1 -> 2/2/2 Y2 -> 5/3/3+ end), Red bursts on T48/T72/T78.".into(),
            target_stats: [1500, 650, 1300, 1100, 1200],
            target_distance: "Mile S".into(),
            target_goddess_levels: [5, 3, 3],
            prefer_red_anchors: true,
            custom_notes: "Sprint/Mile S CM ace: max Speed 1500, Power 1300, Wit 1200, high Guts 1100+, minimal Stamina (~650). Target 1/1/1 Y1 -> 2/2/2 Y2 -> R:5 B:3+ Y:3 and Red bursts on T48/T72/T78.".into(),
        },
        "score_balanced" => CareerBlueprint {
            preset_slug: "score_balanced".into(),
            name: "GM Balanced Scoremax".into(),
            goal_prompt: "Grand Masters scoremax: 1500/1000/1200/1000/1200, 5/3/3+ goddesses (R:5 B:3+ Y:3), Red bursts on T48/T72/T78.".into(),
            target_stats: [1500, 1000, 1200, 1000, 1200],
            target_distance: "Any".into(),
            target_goddess_levels: [5, 3, 3],
            prefer_red_anchors: true,
            custom_notes: "High-rating Grand Masters run: push stats efficiently toward caps, hit 1/1/1 Y1 -> 2/2/2 Y2 -> R:5 B:3+ Y:3 Goddess milestones, and time Red bursts for T48/T72/T78.".into(),
        },
        "parent_farm" => CareerBlueprint {
            preset_slug: "parent_farm".into(),
            name: "Parent Farm (3-Star Sparks + G1s)".into(),
            goal_prompt: "Parent Farm: 1100/650/1100/450/650 (hit 600+ across Spd/Sta/Pow/Wit and 1100+ Speed/Power for 3-star blue spark odds), R:5 B:3+ Y:3 goddesses, Red bursts on T48/T72/T78. Win G1s without 3+ consecutive race fatigue or Skin Outbreak; keep Mood 4-5 into Finals.".into(),
            target_stats: [1100, 650, 1100, 450, 650],
            target_distance: "Any".into(),
            target_goddess_levels: [5, 3, 3],
            prefer_red_anchors: true,
            custom_notes: "Parent Farming run: prioritize hitting 600+ Stamina/Wit and 1100+ Speed/Power for max 3-star blue spark odds while winning scheduled G1 races safely. Never tank energy/mood into 3+ consecutive race fatigue; keep Mood 4-5 for T72 SWBC and T78 GM Final.".into(),
        },
        _ => CareerBlueprint {
            preset_slug: "cm24_long_s".into(),
            name: "CM24 Long S Ace (Satono Diamond)".into(),
            goal_prompt: "Satono Diamond CM24 Long S ace: 1500/1200/1200/900/1200, 5/3/3+ goddesses (R:5 B:3+ Y:3; balanced 1/1/1 Y1 -> 2/2/2 Y2 -> 5/3/3+ end), Red bursts on T48/T72/T78.".into(),
            target_stats: [1500, 1200, 1200, 900, 1200],
            target_distance: "Long S".into(),
            target_goddess_levels: [5, 3, 3],
            prefer_red_anchors: true,
            custom_notes: "CM24 Long S Ace (Satono Diamond): prioritize Stamina 1200 + Speed 1500 + Power 1200+ + Wit 1200 + Guts 800-1000+. Aim for balanced 1/1/1 Y1 -> 2/2/2 Y2 -> R:5 B:3+ Y:3 Goddess levels and Red bursts on T48/T72/T78.".into(),
        },
    }
}

/// Parse a numeric stat token like `1500`, `1500~`, `1200+`, or a range `800-1000+` -> target int.
fn parse_stat_num_token(raw: &str) -> Option<i64> {
    let cleaned = raw.trim_matches(|c: char| !c.is_ascii_digit() && c != '-');
    if cleaned.is_empty() {
        return None;
    }
    let part = cleaned.rsplit('-').next().unwrap_or(cleaned);
    let val = part.parse::<i64>().ok()?;
    if (300..=1800).contains(&val) {
        Some(val)
    } else {
        None
    }
}

fn parse_goddess_num_token(raw: &str) -> Option<i64> {
    let cleaned = raw.trim_matches(|c: char| !c.is_ascii_digit());
    let val = cleaned.parse::<i64>().ok()?;
    if (0..=6).contains(&val) {
        Some(val)
    } else {
        None
    }
}

/// Parse a natural-language Career Goal Prompt (e.g. `"Satono Diamond 1500/1200/1200/1000/1200 3/5/3+ Long S"`
/// or `"1500~ spd, 1200 stam, 1200+ pwr, 800-1000+ guts, 1200 wit"`) into structured blueprint targets
/// while preserving the full verbatim prompt for the decision model.
pub fn apply_goal_prompt(bp: &mut CareerBlueprint, raw_prompt: &str) {
    let prompt = raw_prompt.trim();
    bp.goal_prompt = prompt.to_string();
    bp.custom_notes = prompt.to_string();
    bp.preset_slug = "custom".into();
    if prompt.is_empty() {
        return;
    }

    let words: Vec<&str> = prompt
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']'))
        .filter(|w| !w.is_empty())
        .collect();

    // 1) Look for 5-stat slash tuple (e.g. `1500/1200/1200/1000/1200`) and 3-goddess tuple (e.g. `3/5/3+`)
    let mut found_5tuple = false;
    for w in &words {
        if !w.contains('/') {
            continue;
        }
        let parts: Vec<&str> = w.split('/').collect();
        if parts.len() == 5 {
            let parsed: Vec<i64> = parts.iter().filter_map(|p| parse_stat_num_token(p)).collect();
            if parsed.len() == 5 {
                for i in 0..5 {
                    bp.target_stats[i] = parsed[i];
                }
                found_5tuple = true;
            }
        } else if parts.len() == 3 {
            let parsed: Vec<i64> = parts.iter().filter_map(|p| parse_goddess_num_token(p)).collect();
            if parsed.len() == 3 {
                for i in 0..3 {
                    bp.target_goddess_levels[i] = parsed[i];
                }
            }
        }
    }

    // 2) Also parse named stat tokens like `1500~ spd`, `1200 stam`, `pwr 1200+`, `800-1000+ guts`, `1200 wit`
    if !found_5tuple {
        for (idx, w) in words.iter().enumerate() {
            let low = w.trim_matches(|c: char| !c.is_ascii_alphanumeric()).to_ascii_lowercase();
            let stat_idx = match low.as_str() {
                "spd" | "speed" => Some(0usize),
                "sta" | "stam" | "stamina" => Some(1),
                "pow" | "pwr" | "power" => Some(2),
                "gut" | "guts" => Some(3),
                "wit" | "wiz" | "wisdom" => Some(4),
                _ => None,
            };
            if let Some(si) = stat_idx {
                let val = idx
                    .checked_sub(1)
                    .and_then(|p| parse_stat_num_token(words[p]))
                    .or_else(|| words.get(idx + 1).and_then(|n| parse_stat_num_token(n)));
                if let Some(v) = val {
                    bp.target_stats[si] = v;
                }
            }
        }
    }

    // 3) Distance / surface hint
    let low_all = prompt.to_ascii_lowercase();
    if low_all.contains("long") {
        bp.target_distance = "Long S".into();
    } else if low_all.contains("medium") || low_all.contains("med ") || low_all.ends_with(" med") {
        bp.target_distance = "Medium S".into();
    } else if low_all.contains("mile") {
        bp.target_distance = "Mile S".into();
    } else if low_all.contains("sprint") || low_all.contains("short") {
        bp.target_distance = "Sprint S".into();
    } else if low_all.contains("dirt") {
        bp.target_distance = "Dirt".into();
    }

    // 4) Red anchor preference
    if low_all.contains("no red") || low_all.contains("ignore red") || low_all.contains("skip red") {
        bp.prefer_red_anchors = false;
    } else if low_all.contains("red") || low_all.contains("t48") || low_all.contains("t72") || low_all.contains("end of year") {
        bp.prefer_red_anchors = true;
    }

    // Short readable name from first 40 chars
    let short_name: String = prompt.chars().take(42).collect();
    bp.name = if prompt.chars().count() > 42 {
        format!("{short_name}...")
    } else {
        short_name
    };
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StrategyCoachConfig {
    pub enabled: bool,
    pub backend: String,     // "gemini" | "agy" | "rules"
    pub gate_mode: String,   // "smart" | "always"
    pub pacing_mode: String, // "three_phase" (default) | "post_summer1" | "full_run"
    pub api_key: String,     // Optional override; blank => GEMINI_API_KEY / GOOGLE_API_KEY env var
    pub model: String,
    pub tier1_rules: bool,
    pub blueprint: CareerBlueprint,
}

impl Default for StrategyCoachConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: "gemini".into(),
            gate_mode: "smart".into(),
            pacing_mode: "three_phase".into(),
            api_key: String::new(),
            model: DEFAULT_GEMINI_MODEL.into(),
            tier1_rules: true,
            blueprint: CareerBlueprint::default(),
        }
    }
}

pub fn normalize_coach_config(cfg: &mut StrategyCoachConfig) {
    let b = cfg.backend.trim().to_ascii_lowercase();
    cfg.backend = match b.as_str() {
        "agy" | "antigravity" => "agy".into(),
        "rules" | "rules_only" => "rules".into(),
        _ => "gemini".into(),
    };
    let g = cfg.gate_mode.trim().to_ascii_lowercase();
    cfg.gate_mode = if g == "always" || g == "every" {
        "always".into()
    } else {
        "smart".into()
    };
    let pm = cfg.pacing_mode.trim().to_ascii_lowercase();
    cfg.pacing_mode = match pm.as_str() {
        "post_summer1" | "t41" => "post_summer1".into(),
        "full_run" | "full" | "t1" => "full_run".into(),
        _ => "three_phase".into(),
    };
    cfg.api_key = cfg.api_key.trim().to_string();
    cfg.model = cfg.model.trim().to_string();
    if cfg.model.is_empty() {
        cfg.model = if cfg.backend == "agy" {
            DEFAULT_AGY_MODEL.into()
        } else {
            DEFAULT_GEMINI_MODEL.into()
        };
    }
    for s in &mut cfg.blueprint.target_stats {
        *s = (*s).clamp(300, 1800);
    }
    for l in &mut cfg.blueprint.target_goddess_levels {
        *l = (*l).clamp(0, 6);
    }
}

// ── Runtime Coach Status & Key Detection ─────────────────────────────────────

#[derive(Debug, Clone)]
pub struct CoachRuntimeStatus {
    pub state: String,   // "off" | "ready" | "working" | "exhausted" | "error"
    pub detail: String,
    pub llm_paused: bool,
    pub overrides: u32,
    pub agrees: u32,
}

impl Default for CoachRuntimeStatus {
    fn default() -> Self {
        Self {
            state: "off".into(),
            detail: "Disabled".into(),
            llm_paused: false,
            overrides: 0,
            agrees: 0,
        }
    }
}

static RUNTIME_STATUS: OnceLock<Mutex<CoachRuntimeStatus>> = OnceLock::new();

fn status_lock() -> &'static Mutex<CoachRuntimeStatus> {
    RUNTIME_STATUS.get_or_init(|| Mutex::new(CoachRuntimeStatus::default()))
}

pub fn get_runtime_status() -> CoachRuntimeStatus {
    status_lock().lock().map(|s| s.clone()).unwrap_or_default()
}

fn set_runtime_status(state: &str, detail: impl Into<String>, pause_llm: Option<bool>) {
    if let Ok(mut st) = status_lock().lock() {
        st.state = state.to_string();
        st.detail = detail.into();
        if let Some(p) = pause_llm {
            st.llm_paused = p;
        }
    }
}

fn bump_runtime_counter(is_override: bool) {
    if let Ok(mut st) = status_lock().lock() {
        if is_override {
            st.overrides += 1;
        } else {
            st.agrees += 1;
        }
    }
}

pub fn clear_llm_pause() {
    if let Ok(mut st) = status_lock().lock() {
        st.llm_paused = false;
        if st.state == "exhausted" || st.state == "error" {
            st.state = "ready".into();
            st.detail = "Ready".into();
        }
    }
}

pub fn has_env_gemini_key() -> bool {
    std::env::var("GEMINI_API_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("GOOGLE_API_KEY")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .is_some()
}

fn resolve_gemini_api_key(cfg: &StrategyCoachConfig) -> Option<String> {
    let k = cfg.api_key.trim();
    if !k.is_empty() {
        return Some(k.to_string());
    }
    std::env::var("GEMINI_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("GOOGLE_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

pub fn find_agy_binary() -> Option<PathBuf> {
    static CACHED_BIN: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
    let cache = CACHED_BIN.get_or_init(|| Mutex::new(None));
    if let Ok(g) = cache.lock() {
        if let Some(ref p) = *g {
            if p.is_file() {
                return Some(p.clone());
            }
        }
    }
    let found = find_agy_binary_uncached();
    if let Some(ref p) = found {
        if let Ok(mut g) = cache.lock() {
            *g = Some(p.clone());
        }
    }
    found
}

fn find_agy_binary_uncached() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in ["agy.exe", "agy"] {
                let cand = dir.join(name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let cand = PathBuf::from(local_app).join("agy").join("bin").join("agy.exe");
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        for rel in [r"AppData\Local\agy\bin\agy.exe", r".local\bin\agy.exe"] {
            let cand = PathBuf::from(&home).join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

// ── Persistent Headless `agy` CLI Session ────────────────────────────────────

struct AgySession {
    model: String,
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Option<J>>,
    turns: usize,
    closed: bool,
}

impl Drop for AgySession {
    fn drop(&mut self) {
        self.close();
    }
}

impl AgySession {
    fn spawn(bin: &PathBuf, model: &str) -> Result<Self, String> {
        let mut cmd = Command::new(bin);
        cmd.args([
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--model",
            model,
            "--disable-slash-commands",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|e| format!("agy spawn failed: {e}"))?;
        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("agy stdin unavailable".to_string());
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("agy stdout unavailable".to_string());
        };

        let (tx, rx) = mpsc::channel::<Option<J>>();
        let spawned = std::thread::Builder::new()
            .name("trackside-agy-stdout".into())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    let Ok(l) = line else { break };
                    let trimmed = l.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    // Pre-filter before full JSON DOM allocation: `ask()` only consumes `"result"`
                    // and `"error"` events, so skip intermediate streaming delta frames cheaply.
                    if !trimmed.contains("\"result\"") && !trimmed.contains("\"error\"") {
                        continue;
                    }
                    if let Ok(ev) = serde_json::from_str::<J>(trimmed) {
                        let etype = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
                        if matches!(etype, "result" | "error") && tx.send(Some(ev)).is_err() {
                            break;
                        }
                    }
                }
                let _ = tx.send(None);
            });
        if let Err(e) = spawned {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("agy reader thread: {e}"));
        }

        Ok(Self {
            model: model.to_string(),
            child,
            stdin,
            rx,
            turns: 0,
            closed: false,
        })
    }

    fn is_alive(&mut self) -> bool {
        self.turns < AGY_MAX_TURNS && matches!(self.child.try_wait(), Ok(None))
    }

    fn ask(&mut self, first_prompt: &str, followup_prompt: &str, cancel: &AtomicBool) -> Result<String, String> {
        // Drain stale init events
        while self.rx.try_recv().is_ok() {}
        let prompt = if self.turns == 0 { first_prompt } else { followup_prompt };
        let payload = json!({
            "event": "user",
            "message": { "content": prompt }
        });
        let line = format!("{}\n", payload);
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("agy stdin write: {e}"))?;
        self.turns += 1;

        let deadline = Instant::now() + Duration::from_secs(AGY_TIMEOUT_SECS);
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(format!("agy timed out after {AGY_TIMEOUT_SECS}s"));
            }
            let wait = (deadline - now).min(Duration::from_millis(200));
            match self.rx.recv_timeout(wait) {
                Ok(Some(ev)) => {
                    let etype = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
                    if etype == "result" {
                        let res = ev.get("result").filter(|v| v.is_object()).unwrap_or(&ev);
                        let status = res.get("status").and_then(|v| v.as_str()).unwrap_or("");
                        if !status.is_empty() && !status.eq_ignore_ascii_case("SUCCESS") {
                            let err = res
                                .get("error")
                                .and_then(|v| v.as_str())
                                .unwrap_or(status);
                            return Err(err.to_string());
                        }
                        let txt = res
                            .get("response")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        return Ok(txt);
                    } else if etype == "error" {
                        let err = ev
                            .get("error")
                            .or_else(|| ev.get("message"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("agy stream error");
                        return Err(err.to_string());
                    }
                }
                Ok(None) => return Err("agy stream closed".into()),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if !matches!(self.child.try_wait(), Ok(None)) {
                        return Err("agy process exited".into());
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err("agy reader disconnected".into()),
            }
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

static AGY_SESS: OnceLock<Mutex<Option<AgySession>>> = OnceLock::new();

fn agy_lock() -> &'static Mutex<Option<AgySession>> {
    AGY_SESS.get_or_init(|| Mutex::new(None))
}

pub fn reset_session() {
    if let Ok(mut guard) = agy_lock().lock() {
        if let Some(mut sess) = guard.take() {
            sess.close();
        }
    }
    if let Ok(mut st) = status_lock().lock() {
        st.overrides = 0;
        st.agrees = 0;
    }
}

// ── Grand Masters Pyramid & Facility Extraction ──────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct ShardInfo {
    pub color: String, // "Red" | "Blue" | "Yellow"
    pub stat: String,
    pub double: bool,
}

#[derive(Debug, Clone, Default)]
pub struct GmPyramid {
    pub levels: [i64; 3], // [Red, Blue, Yellow]
    pub active_goddess: Option<String>,
    pub bottom_count: usize,
    pub bottom_slots: BTreeMap<i64, (String, String)>,
    pub counts: [usize; 3], // [Red, Blue, Yellow]
    pub slot1: Option<String>,
    pub slot5: Option<String>,
    pub projected_burst: String,
    pub ready_burst: Option<String>,
    pub red_locked: bool,
    pub command_shards: BTreeMap<i64, ShardInfo>,
}

#[derive(Debug, Clone, Default)]
pub struct FacilityRow {
    pub facility: &'static str, // "speed" | "stamina" | "power" | "guts" | "wiz"
    pub facility_idx: usize,
    pub command_id: i64,
    pub enabled: bool,
    pub gains: [i64; 5], // Spd, Sta, Pow, Gut, Wit
    pub total_stat: i64,
    pub sp: i64,
    pub energy: i64,
    pub fail_pct: i64,
    pub partners: usize,
    pub partner_bonds: Vec<i64>,
    pub has_ancestors: bool,
    pub shard: Option<ShardInfo>,
}

pub fn spirit_id_to_color_stat(sid: i64) -> Option<(&'static str, &'static str)> {
    fn bonus_stat(n: i64) -> &'static str {
        match n {
            1 => "Spd",
            2 => "Sta",
            3 => "Pow",
            4 => "Gut",
            5 => "Wit",
            6 => "SP",
            _ => "?",
        }
    }
    match sid {
        9040 => Some(("Red", "")),
        9041 => Some(("Blue", "")),
        9042 => Some(("Yellow", "")),
        1..=8 => Some(("Red", bonus_stat(sid))),
        9..=16 => Some(("Blue", bonus_stat(sid - 8))),
        17..=24 => Some(("Yellow", bonus_stat(sid - 16))),
        _ => None,
    }
}

fn color_idx(col: &str) -> Option<usize> {
    match col {
        "Red" => Some(0),
        "Blue" => Some(1),
        "Yellow" => Some(2),
        _ => None,
    }
}

pub fn turn_calendar_label(turn: i64) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    if turn <= 0 {
        return "Unknown".into();
    }
    if turn <= 12 {
        return format!("Junior Pre-Debut (T{turn})");
    }
    if turn <= 24 {
        let m = (6 + (turn - 13) / 2) as usize;
        let half = if (turn - 13) % 2 == 0 { "Early" } else { "Late" };
        return format!("Junior {} {half} (T{turn})", MONTHS[m.min(11)]);
    }
    if turn <= 48 {
        let m = ((turn - 25) / 2) as usize;
        let half = if (turn - 25) % 2 == 0 { "Early" } else { "Late" };
        return format!("Classic {} {half} (T{turn})", MONTHS[m.min(11)]);
    }
    if turn <= 72 {
        let m = ((turn - 49) / 2) as usize;
        let half = if (turn - 49) % 2 == 0 { "Early" } else { "Late" };
        return format!("Senior {} {half} (T{turn})", MONTHS[m.min(11)]);
    }
    if turn <= 77 {
        return format!("GM Finale Prep {}/5 (T{turn})", turn - 72);
    }
    format!("GM Final (T{turn})")
}

pub fn next_red_anchor(turn: i64) -> (i64, i64) {
    for anchor in RED_ANCHOR_TURNS {
        if turn <= anchor {
            return (anchor, anchor - turn);
        }
    }
    (78, 0)
}

pub fn turns_until_summer(turn: i64) -> Option<i64> {
    if turn <= 0 {
        None
    } else if turn < 37 {
        Some(37 - turn)
    } else if turn <= 40 {
        Some(0)
    } else if turn < 61 {
        Some(61 - turn)
    } else if turn <= 64 {
        Some(0)
    } else {
        None
    }
}

pub fn goddess_milestone_info(turn: i64, levels: [i64; 3]) -> (String, Vec<&'static str>) {
    let (target, deadline) = if turn <= 24 {
        (1, 24)
    } else if turn <= 48 {
        (2, 48)
    } else {
        (3, 72)
    };
    let mut lagging = Vec::new();
    if levels[1] < target {
        lagging.push("Blue");
    }
    if levels[2] < target {
        lagging.push("Yellow");
    }
    if levels[0] < target {
        lagging.push("Red");
    }
    (format!("{target}/{target}/{target} by T{deadline}"), lagging)
}

pub fn parse_gm_pyramid(state: &J) -> Option<GmPyramid> {
    let venus = state.get("venus_data_set")?.as_object()?;
    let mut pyr = GmPyramid::default();

    if let Some(arr) = venus.get("venus_chara_info_array").and_then(|v| v.as_array()) {
        for row in arr {
            let gid = j_i64(row.get("chara_id"));
            let lvl = j_i64(row.get("venus_level"));
            match gid {
                9040 => pyr.levels[0] = lvl,
                9041 => pyr.levels[1] = lvl,
                9042 => pyr.levels[2] = lvl,
                _ => {}
            }
        }
    }

    if let Some(arr) = venus
        .get("venus_spirit_active_effect_info_array")
        .and_then(|v| v.as_array())
    {
        for eff in arr {
            let gid = j_i64(eff.get("chara_id"));
            if let Some((col, _)) = spirit_id_to_color_stat(gid) {
                pyr.active_goddess = Some(col.to_string());
                break;
            }
        }
    }

    let mut apex_color: Option<String> = None;
    if let Some(arr) = venus.get("spirit_info_array").and_then(|v| v.as_array()) {
        for sp in arr {
            let snum = j_i64(sp.get("spirit_num"));
            let sid = j_i64(sp.get("spirit_id"));
            if let Some((col, stat)) = spirit_id_to_color_stat(sid) {
                if (1..=8).contains(&snum) {
                    pyr.bottom_slots
                        .insert(snum, (col.to_string(), stat.to_string()));
                } else if snum == 15 {
                    apex_color = Some(col.to_string());
                }
            }
        }
    }

    pyr.bottom_count = pyr.bottom_slots.len();
    for (col, _) in pyr.bottom_slots.values() {
        if let Some(ci) = color_idx(col) {
            pyr.counts[ci] += 1;
        }
    }

    pyr.slot1 = pyr.bottom_slots.get(&1).map(|(c, _)| c.clone());
    pyr.slot5 = pyr.bottom_slots.get(&5).map(|(c, _)| c.clone());

    pyr.projected_burst = if let Some(ref ac) = apex_color {
        ac.clone()
    } else if let (Some(ref s1), Some(ref s5)) = (&pyr.slot1, &pyr.slot5) {
        if s1 == s5 {
            format!("{s1} (locked)")
        } else {
            let c1 = color_idx(s1).map(|i| pyr.counts[i]).unwrap_or(0);
            let c5 = color_idx(s5).map(|i| pyr.counts[i]).unwrap_or(0);
            if c1 > c5 {
                format!("{s1} (leading {c1}-{c5} vs {s5})")
            } else if c5 > c1 {
                format!("{s5} (leading {c5}-{c1} vs {s1})")
            } else {
                format!("50/50 {s1}/{s5} ({c1}-{c5})")
            }
        }
    } else if let Some(ref s1) = pyr.slot1 {
        format!("{s1} (slot 1 set, slot 5 open)")
    } else {
        "Empty (0/8)".into()
    };

    if pyr.active_goddess.is_none() && (apex_color.is_some() || pyr.bottom_count >= 8) {
        if let Some(ac) = apex_color {
            pyr.ready_burst = Some(ac);
        } else if let (Some(ref s1), Some(ref s5)) = (&pyr.slot1, &pyr.slot5) {
            if s1 == s5 {
                pyr.ready_burst = Some(s1.clone());
            } else {
                let c1 = color_idx(s1).map(|i| pyr.counts[i]).unwrap_or(0);
                let c5 = color_idx(s5).map(|i| pyr.counts[i]).unwrap_or(0);
                if c1 > c5 {
                    pyr.ready_burst = Some(s1.clone());
                } else if c5 > c1 {
                    pyr.ready_burst = Some(s5.clone());
                }
            }
        }
    }

    // Per-command shard offers on this turn
    for val in venus.values() {
        let Some(arr) = val.as_array() else { continue };
        for row in arr {
            let Some(obj) = row.as_object() else { continue };
            let (Some(cid_v), Some(sid_v)) = (obj.get("command_id"), obj.get("spirit_id")) else {
                continue;
            };
            let raw_cid = j_i64(Some(cid_v));
            let ctype = j_i64(obj.get("command_type"));
            let cid = if raw_cid > 0 {
                raw_cid
            } else {
                match ctype {
                    7 => 701,
                    3 => 301,
                    4 => 401,
                    8 => 801,
                    _ => raw_cid,
                }
            };
            let sid = j_i64(Some(sid_v));
            if let Some((col, stat)) = spirit_id_to_color_stat(sid) {
                let is_double = j_i64(obj.get("is_boost")) > 0
                    || j_i64(obj.get("boost_flag")) > 0
                    || j_i64(obj.get("spirit_num")) >= 2;
                pyr.command_shards.insert(
                    cid,
                    ShardInfo {
                        color: col.to_string(),
                        stat: stat.to_string(),
                        double: is_double,
                    },
                );
            }
        }
    }

    let remaining = 8usize.saturating_sub(pyr.bottom_count);
    let majority_red_locked = match (pyr.slot1.as_deref(), pyr.slot5.as_deref()) {
        (Some("Red"), Some(other)) if other != "Red" => {
            let co = color_idx(other).map(|i| pyr.counts[i]).unwrap_or(0);
            pyr.counts[0] > co + remaining
        }
        (Some(other), Some("Red")) if other != "Red" => {
            let co = color_idx(other).map(|i| pyr.counts[i]).unwrap_or(0);
            pyr.counts[0] > co + remaining
        }
        (Some("Red"), None) => pyr.counts[0] >= 5,
        _ => false,
    };
    pyr.red_locked = (pyr.slot1.as_deref() == Some("Red") && pyr.slot5.as_deref() == Some("Red"))
        || majority_red_locked
        || pyr.ready_burst.as_deref() == Some("Red");

    Some(pyr)
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AncestorsState {
    pub partner_pos: Option<i64>,
    pub passion_active: bool,
    pub outing_unlocked: bool,
    pub dates_remaining: Option<i64>, // Some(0..=5) when evaluation row is present
}

pub(crate) fn detect_ancestors_state(state: &J) -> AncestorsState {
    let Some(chara) = state.get("chara_info").and_then(|v| v.as_object()) else {
        return AncestorsState::default();
    };
    let mut anc_pos = None;
    if let Some(arr) = chara.get("support_card_array").and_then(|v| v.as_array()) {
        for (idx, row) in arr.iter().enumerate() {
            if j_i64(row.get("support_card_id")) == ANCESTORS_SUPPORT_CARD_ID {
                let pos = j_i64(row.get("position"));
                anc_pos = Some(if pos > 0 { pos } else { (idx + 1) as i64 });
                break;
            }
        }
    }
    let passion_active = chara
        .get("chara_effect_id_array")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().any(|x| j_i64(Some(x)) == ANCESTORS_PASSION_EFFECT_ID))
        .unwrap_or(false);

    let mut outing_unlocked = false;
    let mut dates_remaining = None;
    if let Some(pos) = anc_pos {
        if let Some(evals) = chara.get("evaluation_info_array").and_then(|v| v.as_array()) {
            for row in evals {
                let tid = j_i64(row.get("target_id")).max(j_i64(row.get("training_partner_id")));
                if tid == pos {
                    outing_unlocked = j_i64(row.get("is_outing")) > 0;
                    let main_step = j_i64(row.get("story_step")).max(0);
                    let group_arr = row.get("group_outing_info_array").and_then(|v| v.as_array());
                    let indiv_done: i64 = group_arr
                        .map(|a| a.iter().map(|g| j_i64(g.get("story_step")).max(0)).sum())
                        .unwrap_or(0);
                    let has_group_entries = group_arr.map(|a| !a.is_empty()).unwrap_or(false);
                    let total_done = if !has_group_entries {
                        main_step
                    } else if main_step >= indiv_done + 1 && main_step >= 3 {
                        main_step
                    } else {
                        indiv_done + main_step
                    };
                    dates_remaining = Some((5 - total_done).clamp(0, 5));
                    break;
                }
            }
        }
    }

    AncestorsState {
        partner_pos: anc_pos,
        passion_active,
        outing_unlocked,
        dates_remaining,
    }
}

pub(crate) fn mandatory_goal_race_on_turn(state: &J, turn: i64) -> Option<(i64, String, i64)> {
    let chara = state.get("chara_info");
    let card_id = j_i64(chara.and_then(|c| c.get("card_id")));
    let cat = catalog();
    if let Some(goal) = cat
        .career_goals_for_card(card_id)
        .iter()
        .find(|g| g.turn == turn && g.kind == 1 && g.cond_id > 0)
    {
        let info = cat.race_info(goal.cond_id);
        let target_rank = if goal.req1 > 0 { goal.req1 } else { 18 };
        return Some((goal.cond_id, info.name, target_rank));
    }
    let pid = j_i64(chara.and_then(|c| c.get("race_program_id")));
    if pid > 0 {
        let info = cat.race_info(pid);
        return Some((pid, info.name, 18));
    }
    None
}

fn is_mandatory_race_board(orig: &AdviceSnap, facs: &[FacilityRow]) -> bool {
    if matches!(orig.action, AdviceAction::EventChoice { .. }) {
        return false;
    }
    if matches!(orig.action, AdviceAction::Race { mandatory: true, .. }) {
        return true;
    }
    !facs.is_empty() && facs.iter().all(|f| !f.enabled)
}

pub fn extract_facility_table(state: &J, shards: &BTreeMap<i64, ShardInfo>) -> Vec<FacilityRow> {
    let anc_pos = detect_ancestors_state(state).partner_pos;
    // Umamusume careers have <= ~12 evaluation targets; a flat Vec avoids BTreeMap node allocs.
    let mut eval_by_partner: Vec<(i64, i64)> = Vec::with_capacity(12);
    if let Some(arr) = state
        .get("chara_info")
        .and_then(|c| c.get("evaluation_info_array"))
        .and_then(|v| v.as_array())
    {
        for row in arr {
            let pid = j_i64(row.get("target_id")).max(j_i64(row.get("training_partner_id")));
            if pid > 0 {
                let ev = j_i64(row.get("evaluation"));
                if let Some(slot) = eval_by_partner.iter_mut().find(|(k, _)| *k == pid) {
                    slot.1 = ev;
                } else {
                    eval_by_partner.push((pid, ev));
                }
            }
        }
    }

    let cmd_arr = state
        .get("home_info")
        .and_then(|h| h.get("command_info_array"))
        .and_then(|v| v.as_array())
        .or_else(|| {
            state
                .get("venus_data_set")
                .and_then(|h| h.get("command_info_array"))
                .and_then(|v| v.as_array())
        })
        .or_else(|| {
            state
                .get("live_data_set")
                .and_then(|h| h.get("command_info_array"))
                .and_then(|v| v.as_array())
        });
    let Some(cmd_arr) = cmd_arr else {
        return Vec::new();
    };

    let mut rows = Vec::with_capacity(5);
    for cmd in cmd_arr {
        let cid = j_i64(cmd.get("command_id"));
        let (fac_name, fac_idx) = match cid {
            101 | 601 => ("speed", 0usize),
            105 | 602 => ("stamina", 1),
            102 | 603 => ("power", 2),
            103 | 604 => ("guts", 3),
            106 | 605 => ("wiz", 4),
            _ => continue,
        };
        let mut gains = [0i64; 5];
        let mut sp = 0i64;
        let mut energy = 0i64;
        if let Some(arr) = cmd.get("params_inc_dec_info_array").and_then(|v| v.as_array()) {
            for item in arr {
                let t = j_i64(item.get("target_type"));
                let v = j_i64(item.get("value"));
                match t {
                    1..=5 => gains[(t - 1) as usize] += v,
                    30 => sp += v,
                    10 => energy += v,
                    _ => {}
                }
            }
        }
        let mut partners: usize = 0;
        let mut partner_bonds: Vec<i64> = Vec::new();
        let mut has_ancestors = false;
        if let Some(arr) = cmd.get("training_partner_array").and_then(|v| v.as_array()) {
            for x in arr {
                let p = j_i64(Some(x));
                if p > 0 {
                    partners += 1;
                    if anc_pos == Some(p) {
                        has_ancestors = true;
                    }
                    if let Some((_, ev)) = eval_by_partner.iter().find(|(k, _)| *k == p) {
                        partner_bonds.push(*ev);
                    }
                }
            }
        }
        let enabled = cmd
            .get("is_enable")
            .and_then(|v| v.as_i64())
            .map(|v| v != 0)
            .unwrap_or(true);

        rows.push(FacilityRow {
            facility: fac_name,
            facility_idx: fac_idx,
            command_id: cid,
            enabled,
            gains,
            total_stat: gains.iter().sum(),
            sp,
            energy,
            fail_pct: j_i64(cmd.get("failure_rate")),
            partners,
            partner_bonds,
            has_ancestors,
            shard: shards.get(&cid).cloned(),
        });
    }
    rows
}

use crate::sweepy::aptitude_letter;

#[derive(Debug, Clone)]
pub struct AvailableRace {
    pub program_id: i64,
    pub name: String,
    pub grade: String,
    pub distance: i64,
    pub ground: String,
    pub ground_apt: i64,
    pub dist_apt: i64,
    pub need_fans: i64,
    pub first_place_fans: i64,
}

#[derive(Debug, Clone)]
pub struct GoalRaceUrgency {
    pub deadline_turn: i64,
    pub turns_left: i64,
    pub goal_label: String,
    pub fan_deficit: i64,
    pub target_fans: i64,
    pub placements_needed: i64,
    pub required_max_grade: Option<i64>,
    pub eligible_future_turns: usize,
    pub must_race_now: bool,
    pub prefer_race_now: bool,
    pub recommended_race: AvailableRace,
}

fn grade_rank(g: &str) -> u8 {
    match g {
        "G1" => 0,
        "G2" => 1,
        "G3" => 2,
        "OP" => 3,
        _ => 4,
    }
}

fn grade_to_master_code(g: &str) -> i64 {
    match g {
        "G1" => 100,
        "G2" => 200,
        "G3" => 300,
        "OP" => 400,
        _ => 700,
    }
}

pub fn consecutive_races_before(state: &J, turn: i64) -> usize {
    if turn <= 1 {
        return 0;
    }
    let Some(arr) = state.get("race_history").and_then(|v| v.as_array()) else {
        return 0;
    };
    // Stack bitmask for career turns 1..=127 (zero heap allocations).
    let mut ran_mask: u128 = 0;
    for row in arr {
        // Exclude Grand Masters / scenario races (`program_id >= 2000`, e.g. T24 Growth / T48 WBC /
        // T72 GM Finals) matching `needs_maiden_win` below — they happen after the turn action and
        // never count toward consecutive career race fatigue!
        let pid = j_i64(row.get("program_id"));
        if pid >= 2000 {
            continue;
        }
        let t = j_i64(row.get("turn"));
        if (1..=127).contains(&t) {
            ran_mask |= 1u128 << (t as u32);
        }
    }
    let mut count = 0usize;
    let mut cur = turn - 1;
    while (1..=127).contains(&cur) && (ran_mask & (1u128 << (cur as u32))) != 0 {
        count += 1;
        cur -= 1;
    }
    count
}

/// Returns `true` if the trainee lost the Junior Make Debut (`turn == 12`) and has NOT yet won
/// a career Maiden/Debut/OP/Graded race (`program_id < 2000`, excluding GM scenario races like
/// T24 Growth Race `pid >= 2000` which do NOT clear Maiden status in Umamusume!).
/// While `needs_maiden_win` is true, ALL graded/OP races are locked in-game and the Race List
/// only shows Maiden Races (`未勝利戦`).
pub fn needs_maiden_win(state: &J, turn: i64) -> bool {
    if turn < 13 || turn > 36 {
        return false;
    }
    let cat = catalog();
    if let Some(arr) = state.get("race_history").and_then(|v| v.as_array()) {
        if !arr.is_empty() {
            let mut ran_debut_lost = false;
            let mut cleared_maiden = false;
            for row in arr {
                let rk = j_i64(row.get("result_rank"));
                let pid = j_i64(row.get("program_id"));
                let r_turn = j_i64(row.get("turn"));
                let is_debut = r_turn == 12
                    || cat
                        .races
                        .get(&pid)
                        .map(|r| r.grade.eq_ignore_ascii_case("Debut"))
                        .unwrap_or(false);
                // Every normal career race (Debut, Maiden, Pre-OP, OP, G3, G2, G1) has pid < 2000.
                // Scenario races (GM Growth/WBC/SWBC/GM, URA Finals) have pid >= 2000 and do NOT
                // satisfy the Debut/Maiden graduation requirement!
                let is_career_race = (pid > 0 && pid < 2000) || r_turn == 12;
                if rk == 1 && is_career_race {
                    cleared_maiden = true;
                } else if is_debut && rk > 1 {
                    ran_debut_lost = true;
                }
            }
            if cleared_maiden {
                return false;
            }
            if ran_debut_lost {
                return true;
            }
        }
    }
    // Fallback if Trackside attached mid-career after Debut without `race_history`:
    // winning Junior Make Debut grants >= 700 fans, whereas losing grants ~128 fans.
    if turn <= 23 {
        if let Some(fans) = state
            .get("chara_info")
            .and_then(|c| c.get("fans"))
            .and_then(|v| v.as_i64())
        {
            if fans > 1 && fans < 500 {
                return true;
            }
        }
    }
    false
}

fn synthetic_maiden_race() -> AvailableRace {
    AvailableRace {
        program_id: 0,
        name: "Maiden Race".into(),
        grade: "Maiden".into(),
        distance: 0,
        ground: String::new(),
        ground_apt: 7,
        dist_apt: 7,
        need_fans: 0,
        first_place_fans: 500,
    }
}

/// Find voluntary races available on `turn` that fit the trainee's live surface & distance
/// aptitudes (Turf/Dirt >= B and Distance >= B) and fan entry requirements (`need_fans <= fans`).
/// When `include_op` is false, only graded races (`G1 / G2 / G3`) are returned.
/// If the trainee lost Junior Make Debut and still needs a Maiden win, ONLY the Maiden Race is
/// unlocked in-game, so graded/OP races are withheld and `"Maiden Race"` is returned instead.
fn available_voluntary_races_inner(state: &J, turn: i64, include_op: bool, min_apt: i64) -> Vec<AvailableRace> {
    if turn < 13 || turn > 72 || is_summer_turn(turn) {
        return Vec::new();
    }
    if let Some(race_row) = find_command_row(state, 401) {
        if let Some(en) = race_row.get("is_enable").and_then(|v| v.as_i64()) {
            if en == 0 {
                return Vec::new();
            }
        }
    }
    if needs_maiden_win(state, turn) {
        return vec![synthetic_maiden_race()];
    }
    let cat = catalog();
    let Some(pids) = cat.valid_turn_programs.get(&turn) else {
        return Vec::new();
    };
    let chara = state.get("chara_info");
    let turf_apt = j_i64(chara.and_then(|c| c.get("proper_ground_turf")));
    let dirt_apt = j_i64(chara.and_then(|c| c.get("proper_ground_dirt")));
    let short_apt = j_i64(chara.and_then(|c| c.get("proper_distance_short")));
    let mile_apt = j_i64(chara.and_then(|c| c.get("proper_distance_mile")));
    let med_apt = j_i64(chara.and_then(|c| c.get("proper_distance_middle")));
    let long_apt = j_i64(chara.and_then(|c| c.get("proper_distance_long")));
    let has_apt_data = turf_apt > 0 || dirt_apt > 0;
    let fans_opt = chara.and_then(|c| c.get("fans")).and_then(|v| v.as_i64());
    let max_gr = if include_op { 3u8 } else { 2u8 };

    let mut out = Vec::new();
    for &pid in pids {
        let Some(info) = cat.races.get(&pid) else { continue };
        let gr = grade_rank(&info.grade);
        if gr > max_gr {
            continue;
        }
        if let Some(cur_fans) = fans_opt {
            if info.need_fans > cur_fans {
                continue;
            }
        }
        let is_dirt = info.ground.eq_ignore_ascii_case("Dirt");
        let ground_apt = if is_dirt { dirt_apt } else { turf_apt };
        let dist_apt = if info.distance <= 1400 {
            short_apt
        } else if info.distance <= 1800 {
            mile_apt
        } else if info.distance <= 2400 {
            med_apt
        } else {
            long_apt
        };
        // Dirt aptitude penalty is much milder on Career AI G1s: allow Dirt >= D (4)
        // while keeping Turf & Distance >= min_apt (B=6 in Ace, C=5 in Parent Farmer).
        let min_ground_apt = if is_dirt { min_apt.min(4) } else { min_apt };
        if has_apt_data && (ground_apt < min_ground_apt || dist_apt < min_apt) {
            continue;
        }
        out.push(AvailableRace {
            program_id: pid,
            name: info.name.clone(),
            grade: info.grade.clone(),
            distance: info.distance,
            ground: info.ground.clone(),
            ground_apt,
            dist_apt,
            need_fans: info.need_fans,
            first_place_fans: info.first_place_fans,
        });
    }

    out.sort_by(|a, b| {
        grade_rank(&a.grade)
            .cmp(&grade_rank(&b.grade))
            .then_with(|| b.first_place_fans.cmp(&a.first_place_fans))
            .then_with(|| (b.ground_apt + b.dist_apt).cmp(&(a.ground_apt + a.dist_apt)))
            .then_with(|| a.program_id.cmp(&b.program_id))
    });
    out.truncate(5);
    out
}

/// Zero-allocation existence check equivalent to `!available_voluntary_races(state, turn).is_empty()`.
pub fn has_available_voluntary_race(state: &J, turn: i64) -> bool {
    if turn < 13 || turn > 72 || is_summer_turn(turn) {
        return false;
    }
    if let Some(race_row) = find_command_row(state, 401) {
        if race_row.get("is_enable").and_then(|v| v.as_i64()) == Some(0) {
            return false;
        }
    }
    if needs_maiden_win(state, turn) {
        return true;
    }
    let cat = catalog();
    let Some(pids) = cat.valid_turn_programs.get(&turn) else {
        return false;
    };
    let chara = state.get("chara_info");
    let turf_apt = j_i64(chara.and_then(|c| c.get("proper_ground_turf")));
    let dirt_apt = j_i64(chara.and_then(|c| c.get("proper_ground_dirt")));
    let short_apt = j_i64(chara.and_then(|c| c.get("proper_distance_short")));
    let mile_apt = j_i64(chara.and_then(|c| c.get("proper_distance_mile")));
    let med_apt = j_i64(chara.and_then(|c| c.get("proper_distance_middle")));
    let long_apt = j_i64(chara.and_then(|c| c.get("proper_distance_long")));
    let has_apt_data = turf_apt > 0 || dirt_apt > 0;
    let fans_opt = chara.and_then(|c| c.get("fans")).and_then(|v| v.as_i64());

    pids.iter().any(|&pid| {
        let Some(info) = cat.races.get(&pid) else { return false };
        if grade_rank(&info.grade) > 2 {
            return false;
        }
        if let Some(cur_fans) = fans_opt {
            if info.need_fans > cur_fans {
                return false;
            }
        }
        if has_apt_data {
            let is_dirt = info.ground.eq_ignore_ascii_case("Dirt");
            let ground_apt = if is_dirt { dirt_apt } else { turf_apt };
            let dist_apt = if info.distance <= 1400 {
                short_apt
            } else if info.distance <= 1800 {
                mile_apt
            } else if info.distance <= 2400 {
                med_apt
            } else {
                long_apt
            };
            let min_ground_apt = if is_dirt { 4 } else { 6 };
            if ground_apt < min_ground_apt || dist_apt < 6 {
                return false;
            }
        }
        true
    })
}

/// Find graded voluntary races available on `turn` that fit the trainee's live surface & distance
/// aptitudes (Turf/Dirt >= B and Distance >= B), sorted G1 > G2 > G3 then highest fans & aptitude.
pub fn available_voluntary_races(state: &J, turn: i64) -> Vec<AvailableRace> {
    available_voluntary_races_inner(state, turn, false, 6)
}

/// Parent-mode aware voluntary race filter: allows C+ (5) Turf/Distance and D+ (4) Dirt
/// in `parent_farmer` mode, while keeping B+ (6) Turf/Distance and D+ (4) Dirt in Ace mode.
pub fn available_voluntary_races_for_mode(state: &J, turn: i64, mode_parent: bool) -> Vec<AvailableRace> {
    available_voluntary_races_inner(state, turn, false, if mode_parent { 5 } else { 6 })
}

/// Evaluate whether an upcoming career goal (`kind == 1` mandatory race fan entry gate,
/// `kind == 3` fan count goal, or `kind == 2` graded race placement goal) requires running
/// an eligible voluntary race on `turn` so the career never fails a fan/placement gate.
pub fn evaluate_goal_race_urgency(state: &J, turn: i64) -> Option<GoalRaceUrgency> {
    if turn < 13 || turn > 72 || is_summer_turn(turn) {
        return None;
    }
    // Race command must be enabled (not a mandatory-race or locked screen).
    if let Some(race_row) = find_command_row(state, 401) {
        if race_row.get("is_enable").and_then(|v| v.as_i64()) == Some(0) {
            return None;
        }
    }
    let chara = state.get("chara_info")?;
    let card_id = j_i64(chara.get("card_id"));
    if card_id <= 0 {
        return None;
    }
    // Require live fan count to exist on state so synthetic fanless unit tests are unaffected.
    let fans_val = chara.get("fans").and_then(|v| v.as_i64());
    let cat = catalog();
    let goals = cat.career_goals_for_card(card_id);
    if goals.is_empty() {
        return None;
    }

    // If `turn` itself is already a mandatory race goal turn, no voluntary race guard applies.
    if goals.iter().any(|g| g.kind == 1 && g.turn == turn) {
        return None;
    }

    // Priority 0: Lost Junior Make Debut -> MUST win a Maiden Race before ANY graded race
    // (including T24 Hopeful Stakes G1 and Classic mandatory G1s!) unlocks!
    if needs_maiden_win(state, turn) {
        let next_goal_turn = goals
            .iter()
            .filter(|g| g.turn > turn)
            .map(|g| g.turn)
            .min()
            .unwrap_or(24);
        // Aim to clear Maiden before T24 (so T24 Hopeful Stakes G1 is unlocked in time for fan gates!)
        let target_deadline = next_goal_turn.min(24).max(turn + 1);
        let turns_left = (target_deadline - turn).max(1);
        let must_now = turn >= 20 || (next_goal_turn - turn) <= 4;
        return Some(GoalRaceUrgency {
            deadline_turn: target_deadline,
            turns_left,
            goal_label: "Win Maiden Race (lost Junior Make Debut)".into(),
            fan_deficit: 0,
            target_fans: 0,
            placements_needed: 1,
            required_max_grade: None,
            eligible_future_turns: (turns_left - 1).max(0) as usize,
            must_race_now: must_now,
            prefer_race_now: turn >= 14,
            recommended_race: synthetic_maiden_race(),
        });
    }

    let mut mandatory_turns_mask: u128 = 0;
    for g in goals {
        if g.kind == 1 && g.turn > turn && (1..=127).contains(&g.turn) {
            mandatory_turns_mask |= 1u128 << (g.turn as u32);
        }
    }

    // Find the earliest unmet upcoming goal requirement (fan gate or grade placement count).
    struct UnmetReq {
        deadline: i64,
        label: String,
        fan_deficit: i64,
        target_fans: i64,
        placements_needed: i64,
        req_max_grade: Option<i64>,
    }

    let mut best_req: Option<UnmetReq> = None;
    for g in goals {
        if g.turn <= turn {
            continue;
        }
        let candidate = match g.kind {
            1 => {
                // Mandatory goal race: check its exact `need_fan_count` entry gate!
                let cur_fans = match fans_val {
                    Some(f) => f,
                    None => continue,
                };
                let need = cat.races.get(&g.cond_id).map(|r| r.need_fans).unwrap_or(0);
                if need > cur_fans {
                    let rname = cat
                        .races
                        .get(&g.cond_id)
                        .map(|r| r.name.clone())
                        .unwrap_or_else(|| format!("Race #{}", g.cond_id));
                    Some(UnmetReq {
                        deadline: g.turn,
                        label: format!("{rname} entry ({need} fans)"),
                        fan_deficit: need - cur_fans,
                        target_fans: need,
                        placements_needed: 0,
                        req_max_grade: None,
                    })
                } else {
                    None
                }
            }
            3 => {
                // Explicit fan goal ("Reach X fans by Turn T")
                let cur_fans = match fans_val {
                    Some(f) => f,
                    None => continue,
                };
                if g.req1 > cur_fans {
                    Some(UnmetReq {
                        deadline: g.turn,
                        label: format!("Reach {} fans", g.req1),
                        fan_deficit: g.req1 - cur_fans,
                        target_fans: g.req1,
                        placements_needed: 0,
                        req_max_grade: None,
                    })
                } else {
                    None
                }
            }
            2 => {
                // Grade placement goal ("Place top req1 in req2 races of grade <= cond_id")
                let max_grade = if g.cond_id > 0 { g.cond_id } else { 300 };
                let max_rank = if g.req1 > 0 { g.req1 } else { 5 };
                let need_cnt = g.req2.max(1);
                let done_cnt = state
                    .get("race_history")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter(|row| {
                                let rk = j_i64(row.get("result_rank"));
                                if rk <= 0 || rk > max_rank {
                                    return false;
                                }
                                let pid = j_i64(row.get("program_id"));
                                let r_grade = cat
                                    .races
                                    .get(&pid)
                                    .map(|r| grade_to_master_code(&r.grade))
                                    .unwrap_or_else(|| match row.get("grade") {
                                        Some(J::String(s)) => grade_to_master_code(s),
                                        Some(v) => j_i64(Some(v)),
                                        None => 999,
                                    });
                                r_grade > 0 && r_grade <= max_grade
                            })
                            .count() as i64
                    })
                    .unwrap_or(0);
                if done_cnt < need_cnt {
                    let glbl = match max_grade {
                        100 => "G1",
                        200 => "G2+",
                        300 => "G3+",
                        _ => "OP+",
                    };
                    Some(UnmetReq {
                        deadline: g.turn,
                        label: format!("Top {max_rank} in {need_cnt} {glbl} ({done_cnt}/{need_cnt})"),
                        fan_deficit: 0,
                        target_fans: 0,
                        placements_needed: need_cnt - done_cnt,
                        req_max_grade: Some(max_grade),
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(req) = candidate {
            let replace = match &best_req {
                None => true,
                Some(prev) => {
                    req.deadline < prev.deadline
                        || (req.deadline == prev.deadline && req.fan_deficit > prev.fan_deficit)
                }
            };
            if replace {
                best_req = Some(req);
            }
        }
    }

    let req = best_req?;
    let turns_left = req.deadline - turn;
    let cur_fans = fans_val.unwrap_or(0);

    // Find eligible races on `turn` matching this goal requirement.
    let mut today_races = available_voluntary_races_inner(state, turn, false, 6);
    if let Some(mg) = req.req_max_grade {
        today_races.retain(|r| grade_to_master_code(&r.grade) <= mg);
    }
    // Emergency OP / C-aptitude fallback when <= 4 turns left and zero graded races exist today!
    if today_races.is_empty() && turns_left <= 4 {
        let mut fallback = available_voluntary_races_inner(state, turn, true, 6);
        if let Some(mg) = req.req_max_grade {
            fallback.retain(|r| grade_to_master_code(&r.grade) <= mg);
        }
        if fallback.is_empty() && req.fan_deficit > 0 {
            fallback = available_voluntary_races_inner(state, turn, true, 5);
        }
        today_races = fallback;
    }
    if today_races.is_empty() {
        return None;
    }

    // Prefer the race with highest 1st-place fan gain (then best grade & aptitude).
    today_races.sort_by(|a, b| {
        b.first_place_fans
            .cmp(&a.first_place_fans)
            .then_with(|| grade_rank(&a.grade).cmp(&grade_rank(&b.grade)))
            .then_with(|| (b.ground_apt + b.dist_apt).cmp(&(a.ground_apt + a.dist_apt)))
            .then_with(|| a.program_id.cmp(&b.program_id))
    });
    let best_race = today_races[0].clone();

    // Count exact eligible graded future race turns strictly between `turn` and `req.deadline`.
    let turf_apt = j_i64(chara.get("proper_ground_turf"));
    let dirt_apt = j_i64(chara.get("proper_ground_dirt"));
    let short_apt = j_i64(chara.get("proper_distance_short"));
    let mile_apt = j_i64(chara.get("proper_distance_mile"));
    let med_apt = j_i64(chara.get("proper_distance_middle"));
    let long_apt = j_i64(chara.get("proper_distance_long"));
    let has_apt_data = turf_apt > 0 || dirt_apt > 0;
    let max_gr_future = if req.req_max_grade.map(|mg| mg > 300).unwrap_or(false) {
        3u8
    } else {
        2u8
    };

    let mut eligible_future_turns = 0usize;
    for t in (turn + 1)..req.deadline {
        let is_mand = (1..=127).contains(&t) && (mandatory_turns_mask & (1u128 << (t as u32))) != 0;
        if is_summer_turn(t) || is_mand {
            continue;
        }
        let Some(pids) = cat.valid_turn_programs.get(&t) else { continue };
        let has_match = pids.iter().any(|&pid| {
            let Some(info) = cat.races.get(&pid) else { return false };
            if grade_rank(&info.grade) > max_gr_future {
                return false;
            }
            if let Some(mg) = req.req_max_grade {
                if grade_to_master_code(&info.grade) > mg {
                    return false;
                }
            }
            if fans_val.is_some() && info.need_fans > cur_fans {
                return false;
            }
            if has_apt_data {
                let is_dirt = info.ground.eq_ignore_ascii_case("Dirt");
                let g_apt = if is_dirt { dirt_apt } else { turf_apt };
                let d_apt = if info.distance <= 1400 {
                    short_apt
                } else if info.distance <= 1800 {
                    mile_apt
                } else if info.distance <= 2400 {
                    med_apt
                } else {
                    long_apt
                };
                // Match `available_voluntary_races_inner`: Dirt >= D (4), Turf & Distance >= B (6).
                let min_g = if is_dirt { 4 } else { 6 };
                if g_apt < min_g || d_apt < 6 {
                    return false;
                }
            }
            true
        });
        if has_match {
            eligible_future_turns += 1;
        }
    }

    let races_needed: usize = if req.placements_needed > 0 {
        req.placements_needed as usize
    } else if req.fan_deficit > 0 {
        if best_race.first_place_fans >= req.fan_deficit {
            1
        } else {
            ((req.fan_deficit + 2999) / 3000).max(1) as usize
        }
    } else {
        1
    };

    // Only activate within a realistic planning window (<= 14 turns or tight race supply).
    if turns_left > 14 && eligible_future_turns > races_needed + 1 {
        return None;
    }

    // HARD MUST-RACE: zero spare graded race turns left, OR <= 3 turns until deadline!
    let must_race_now = eligible_future_turns < races_needed || turns_left <= 3;

    // STRONG PREFER-RACE: only 1 backup turn left, OR a G1 is available within 10 turns that
    // clears the fan deficit cleanly in one shot (e.g. T24 G1 Hopeful Stakes before T31 Satsuki Sho)!
    let g1_early_clear = req.fan_deficit > 0
        && best_race.grade == "G1"
        && best_race.first_place_fans >= req.fan_deficit
        && turns_left <= 10;
    let prefer_race_now = must_race_now || eligible_future_turns <= races_needed || g1_early_clear;

    Some(GoalRaceUrgency {
        deadline_turn: req.deadline,
        turns_left,
        goal_label: req.label,
        fan_deficit: req.fan_deficit,
        target_fans: req.target_fans,
        placements_needed: req.placements_needed,
        required_max_grade: req.req_max_grade,
        eligible_future_turns,
        must_race_now,
        prefer_race_now,
        recommended_race: best_race,
    })
}

pub(crate) fn is_summer_turn(turn: i64) -> bool {
    matches!(turn, 37..=40 | 61..=64)
}

fn training_cmd_id(fac_idx: usize, is_summer: bool) -> i64 {
    if is_summer {
        match fac_idx {
            0 => 601,
            1 => 602,
            2 => 603,
            3 => 604,
            _ => 605,
        }
    } else {
        match fac_idx {
            0 => 101,
            1 => 105,
            2 => 102,
            3 => 103,
            _ => 106,
        }
    }
}

fn facility_title(fac_idx: usize, is_summer: bool) -> &'static str {
    if is_summer {
        match fac_idx {
            0 => "SUMMER SPEED",
            1 => "SUMMER STAMINA",
            2 => "SUMMER POWER",
            3 => "SUMMER GUTS",
            _ => "SUMMER WIT",
        }
    } else {
        match fac_idx {
            0 => "TRAIN SPEED",
            1 => "TRAIN STAMINA",
            2 => "TRAIN POWER",
            3 => "TRAIN GUTS",
            _ => "TRAIN WIT",
        }
    }
}

fn action_to_decision_key(action: &AdviceAction) -> &'static str {
    match action {
        AdviceAction::Training { facility_idx: 0, .. } => "train_speed",
        AdviceAction::Training { facility_idx: 1, .. } => "train_stamina",
        AdviceAction::Training { facility_idx: 2, .. } => "train_power",
        AdviceAction::Training { facility_idx: 3, .. } => "train_guts",
        AdviceAction::Training { facility_idx: 4, .. } => "train_wit",
        AdviceAction::Rest { .. } => "rest",
        AdviceAction::Outing { is_pal: true, .. } => "outing_pal",
        AdviceAction::Outing { is_pal: false, .. } => "outing_solo",
        AdviceAction::Infirmary => "infirmary",
        AdviceAction::Wisdom => "wisdom",
        AdviceAction::EventChoice { .. } => "event_choice",
        AdviceAction::Race { .. } => "race",
        _ => "other",
    }
}

// ── Tier 1 Deterministic Grand Masters Guardrails ────────────────────────────

struct Tier1Outcome {
    override_advice: Option<(AdviceSnap, String)>,
    hold_red_hint: bool,
}

fn build_override_training(
    orig: &AdviceSnap,
    fac_idx: usize,
    is_summer: bool,
    state: &J,
    tag: &str,
    reason: &str,
) -> AdviceSnap {
    let cid = training_cmd_id(fac_idx, is_summer);
    let row = find_command_row(state, cid);
    let gains_s = summarize_training_row(row);
    let sub = if gains_s.is_empty() {
        format!("[{tag}] {reason} | Sweepy: {}", orig.headline)
    } else {
        format!("[{tag}] {reason} | {gains_s} | Sweepy: {}", orig.headline)
    };
    AdviceSnap {
        category: "training".into(),
        headline: format!("{} [COACH]", facility_title(fac_idx, is_summer)),
        subline: sub,
        highlight_facility: Some(fac_idx),
        action: AdviceAction::Training {
            facility_idx: fac_idx,
            command_id: cid,
            is_summer,
        },
        ..Default::default()
    }
}

fn build_override_rest(orig: &AdviceSnap, is_summer: bool, tag: &str, reason: &str) -> AdviceSnap {
    AdviceSnap {
        category: "rest".into(),
        headline: if is_summer {
            "SUMMER REST / OUTING [COACH]".into()
        } else {
            "REST [COACH]".into()
        },
        subline: format!("[{tag}] {reason} | Sweepy: {}", orig.headline),
        action: AdviceAction::Rest { is_summer },
        ..Default::default()
    }
}

fn build_override_outing(
    orig: &AdviceSnap,
    is_pal: bool,
    is_summer: bool,
    tag: &str,
    reason: &str,
) -> AdviceSnap {
    if is_summer {
        return build_override_rest(orig, true, tag, reason);
    }
    let select_id = match orig.action {
        AdviceAction::Outing { select_id, .. } if select_id > 0 && is_pal => select_id,
        _ => 0,
    };
    AdviceSnap {
        category: "outing".into(),
        headline: if is_pal {
            "PAL / GROUP OUTING [COACH]".into()
        } else {
            "RECREATION (SOLO OUTING) [COACH]".into()
        },
        subline: format!("[{tag}] {reason} | Sweepy: {}", orig.headline),
        action: AdviceAction::Outing {
            is_pal,
            select_id,
            is_summer: false,
        },
        ..Default::default()
    }
}

fn build_override_infirmary(orig: &AdviceSnap, tag: &str, reason: &str) -> AdviceSnap {
    AdviceSnap {
        category: "infirmary".into(),
        headline: "INFIRMARY [COACH]".into(),
        subline: format!("[{tag}] {reason} | Sweepy: {}", orig.headline),
        action: AdviceAction::Infirmary,
        ..Default::default()
    }
}

fn build_override_wisdom(orig: &AdviceSnap, ready_col: &str, tag: &str, reason: &str) -> AdviceSnap {
    let gname = match ready_col {
        "Red" => goddess_label(9040),
        "Blue" => goddess_label(9041),
        "Yellow" => goddess_label(9042),
        _ => "Goddess Wisdom",
    };
    AdviceSnap {
        category: "wisdom".into(),
        headline: format!("ACTIVATE {} [COACH]", gname.to_uppercase()),
        subline: format!("[{tag}] {reason} | Sweepy: {}", orig.headline),
        action: AdviceAction::Wisdom,
        ..Default::default()
    }
}

fn build_override_event(
    orig: &AdviceSnap,
    slot: i32,
    choice_count: usize,
    tag: &str,
    reason: &str,
) -> AdviceSnap {
    AdviceSnap {
        category: "event".into(),
        headline: format!("PICK CHOICE #{slot} [COACH]"),
        subline: format!("[{tag}] {reason} | Sweepy: {}", orig.headline),
        highlight_choice_slot: Some(slot),
        action: AdviceAction::EventChoice { slot, choice_count },
        ..Default::default()
    }
}

fn build_override_race(
    orig: &AdviceSnap,
    race: &AvailableRace,
    burn_clocks: bool,
    tag: &str,
    reason: &str,
) -> AdviceSnap {
    let meta = format!("{} · {}m · {}", race.grade, race.distance, race.ground);
    AdviceSnap {
        category: "race".into(),
        headline: format!("ENTER RACE: {} [COACH]", race.name),
        subline: format!("[{tag}] {reason} | {meta} | Sweepy: {}", orig.headline),
        action: AdviceAction::Race {
            phase: "entry".into(),
            program_id: race.program_id,
            race_name: race.name.clone(),
            running_style: 0,
            mandatory: false,
            clock_limit: if burn_clocks { 1 } else { 18 },
        },
        ..Default::default()
    }
}

fn build_override_mandatory_race(
    orig: &AdviceSnap,
    state: &J,
    turn: i64,
    burn_clocks: bool,
    tag: &str,
    reason: &str,
) -> AdviceSnap {
    let (pid, rname, target_rank) = mandatory_goal_race_on_turn(state, turn)
        .unwrap_or((0, "Mandatory Career Race".into(), 18));
    let clock_limit = if burn_clocks { 1 } else { target_rank };
    AdviceSnap {
        category: "race".into(),
        headline: format!("ENTER RACE: {rname} [COACH]"),
        subline: format!("[{tag}] {reason} | Sweepy: {}", orig.headline),
        action: AdviceAction::Race {
            phase: "entry".into(),
            program_id: pid,
            race_name: rname,
            running_style: 0,
            mandatory: true,
            clock_limit,
        },
        ..Default::default()
    }
}

fn apply_tier1_rules(
    orig: &AdviceSnap,
    _state: &J,
    turn: i64,
    scen_id: i64,
    pyr: Option<&GmPyramid>,
    cfg: &StrategyCoachConfig,
) -> Tier1Outcome {
    if !cfg.tier1_rules {
        return Tier1Outcome {
            override_advice: None,
            hold_red_hint: false,
        };
    }

    // Never override user's explicit [LOCKED] event choice!
    // (Extra Training & Senior New Year are handled cleanly by `local_ev::score_event_choice`
    //  with Stat/Energy + Red-heal priority, so no hardcoded Tier-1 event overrides here.)
    if let AdviceAction::EventChoice { .. } = orig.action {
        return Tier1Outcome {
            override_advice: None,
            hold_red_hint: false,
        };
    }

    if scen_id != 5 || !cfg.blueprint.prefer_red_anchors {
        return Tier1Outcome {
            override_advice: None,
            hold_red_hint: false,
        };
    }
    let Some(pyr) = pyr else {
        return Tier1Outcome {
            override_advice: None,
            hold_red_hint: false,
        };
    };

    // 2) Pop ready RED burst BEFORE acting on T48 (WBC), T72 (Super WBC), or before racing on T78 (GM Final)
    let is_pop_red_anchor = pyr.ready_burst.as_deref() == Some("Red")
        && pyr.active_goddess.is_none()
        && ((matches!(turn, 48 | 72)
            && matches!(
                orig.action,
                AdviceAction::Training { .. }
                    | AdviceAction::Rest { .. }
                    | AdviceAction::Outing { .. }
                    | AdviceAction::Race { .. }
            ))
            || (turn == 78 && matches!(orig.action, AdviceAction::Race { .. })));

    if is_pop_red_anchor {
        let reason = format!("Pop RED burst before T{turn} action/race for +35% Race Bonus");
        let adv = build_override_wisdom(orig, "Red", "GM Rule", &reason);
        return Tier1Outcome {
            override_advice: Some((adv, reason)),
            hold_red_hint: false,
        };
    }

    // 3) Flag if Sweepy wants to pop a ready RED burst too close to T48 / T72 / T78.
    // Soft warning at turns_left == 5 (T43 / T67 / T73); hard hold at turns_left <= 4 (T44-47 / T68-71 / T74-77).
    // Do NOT over-hold at T65-T66 (6-7 turns before T72): popping there easily rebuilds a fresh burst before T72!
    let (_anchor, turns_left) = next_red_anchor(turn);
    let hold_red_hint = matches!(turns_left, 1..=5)
        && pyr.ready_burst.as_deref() == Some("Red")
        && matches!(orig.action, AdviceAction::Wisdom);

    Tier1Outcome {
        override_advice: None,
        hold_red_hint,
    }
}

fn fallback_hold_red_move(
    orig: &AdviceSnap,
    state: &J,
    pyr: &GmPyramid,
    turn: i64,
    blueprint: &CareerBlueprint,
    burn_clocks: bool,
) -> AdviceSnap {
    let (anchor, turns_left) = next_red_anchor(turn);
    let facs = extract_facility_table(state, &pyr.command_shards);
    // CRITICAL: On a mandatory career race turn (e.g. T67 Kyoto Daishoten / T68 Tenno Sho Autumn),
    // training and recreation are disabled — the ONLY legal non-Wisdom action is entering the mandatory race!
    if is_mandatory_race_board(orig, &facs) {
        let reason = format!(
            "HOLD RED for T{anchor} ({} frag turns left) — run mandatory race",
            turns_left.saturating_sub(1)
        );
        return build_override_mandatory_race(orig, state, turn, burn_clocks, "GM Rule", &reason);
    }

    let vital = j_i64(state.get("chara_info").and_then(|c| c.get("vital")));
    let is_sum = is_summer_turn(turn);
    let safe: Vec<&FacilityRow> = facs.iter().filter(|f| f.enabled && f.fail_pct <= 15).collect();
    let cur_stats = current_stats_arr(state);

    if (vital < 35 && turn != 77) || safe.is_empty() {
        let reason = format!(
            "HOLD RED for T{anchor} ({} frag turns left) — Rest safely",
            turns_left.saturating_sub(1)
        );
        return build_override_rest(orig, is_sum, "GM Rule", &reason);
    }

    // Score each safe facility weighted slightly by blueprint target stat deficits!
    let Some(best) = safe.into_iter().max_by_key(|f| {
        let mut weighted = f.sp * 10;
        for i in 0..5 {
            let deficit = (blueprint.target_stats[i] - cur_stats[i]).max(0);
            let mult = if deficit >= 300 { 14 } else if deficit > 0 { 12 } else { 7 };
            weighted += f.gains[i] * mult;
        }
        weighted
    }) else {
        let reason = format!(
            "HOLD RED for T{anchor} ({} frag turns left) — Rest safely",
            turns_left.saturating_sub(1)
        );
        return build_override_rest(orig, is_sum, "GM Rule", &reason);
    };
    let reason = format!(
        "HOLD RED for T{anchor} ({} frag turns left) — train {} ({}% fail)",
        turns_left.saturating_sub(1),
        best.facility.to_uppercase(),
        best.fail_pct
    );
    build_override_training(orig, best.facility_idx, is_sum, state, "GM Rule", &reason)
}

pub(crate) fn extract_bad_conditions(state: &J) -> Vec<&'static str> {
    let mut out = Vec::new();
    let Some(arr) = state
        .get("chara_info")
        .and_then(|c| c.get("chara_effect_id_array"))
        .and_then(|v| v.as_array())
    else {
        return out;
    };
    for x in arr {
        let name = match j_i64(Some(x)) {
            1 => Some("Night Owl"),
            2 => Some("Slacker"),
            3 => Some("Skin Outbreak"),
            4 => Some("Slow Metabolism"),
            5 => Some("Migraine"),
            6 => Some("Practice Poor"),
            12 => Some("Under the Weather"),
            _ => None,
        };
        if let Some(n) = name {
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out
}

pub(crate) fn current_stats_arr(state: &J) -> [i64; 5] {
    let c = state.get("chara_info");
    [
        j_i64(c.and_then(|x| x.get("speed"))),
        j_i64(c.and_then(|x| x.get("stamina"))),
        j_i64(c.and_then(|x| x.get("power"))),
        j_i64(c.and_then(|x| x.get("guts"))),
        j_i64(c.and_then(|x| x.get("wiz"))),
    ]
}

pub(crate) fn max_stats_arr(state: &J) -> [i64; 5] {
    let c = state.get("chara_info");
    [
        j_i64(c.and_then(|x| x.get("max_speed"))).max(1200),
        j_i64(c.and_then(|x| x.get("max_stamina"))).max(1200),
        j_i64(c.and_then(|x| x.get("max_power"))).max(1200),
        j_i64(c.and_then(|x| x.get("max_guts"))).max(1200),
        j_i64(c.and_then(|x| x.get("max_wiz"))).max(1200),
    ]
}

// ── Smart Gating (High-Leverage Turn Detector) ───────────────────────────────

pub fn should_invoke_llm(
    orig: &AdviceSnap,
    state: &J,
    turn: i64,
    scen_id: i64,
    pyr: Option<&GmPyramid>,
    cfg: &StrategyCoachConfig,
    hold_red_hint: bool,
) -> (bool, &'static str) {
    if cfg.backend == "rules" {
        return (false, "rules-only");
    }
    if hold_red_hint {
        return (true, "hold-red-check");
    }

    // Never invoke on non-interactive/forced-schedule/locked-event/race-resume states
    if orig.headline.contains("[SCHED]") || orig.headline.contains("[LOCKED]") {
        return (false, "user-locked");
    }
    match &orig.action {
        AdviceAction::Training { .. }
        | AdviceAction::Rest { .. }
        | AdviceAction::Outing { .. }
        | AdviceAction::Infirmary
        | AdviceAction::Wisdom
        | AdviceAction::EventChoice { .. } => {}
        AdviceAction::Race {
            phase, mandatory, ..
        } => {
            if phase != "entry" {
                return (false, "race-in-progress");
            }
            if *mandatory {
                // Only worth checking a mandatory race if a Red burst is ready!
                let red_ready = pyr
                    .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
                    .unwrap_or(false);
                return (red_ready, "mandatory-race-red-check");
            }
        }
        _ => return (false, "non-decision-screen"),
    }

    // Always catch Sweepy trying to burn the final Ancestors Date (#5, Pure Passion) before Senior Summer ends,
    // OR wasting a Pal Outing (+35~52 Energy recovery) when energy is already nearly full!
    let anc_state = detect_ancestors_state(state);
    let chara_v = state.get("chara_info");
    let vital_now = j_i64(chara_v.and_then(|c| c.get("vital")));
    let max_vital_now = j_i64(chara_v.and_then(|c| c.get("max_vital"))).max(100);
    if matches!(orig.action, AdviceAction::Outing { is_pal: true, .. }) {
        if turn > 0 && turn <= 64 && anc_state.dates_remaining == Some(1) {
            return (true, "save-final-ancestors-date");
        }
        if turn >= 25 && vital_now >= max_vital_now - 25 {
            return (true, "high-energy-pal-waste");
        }
    }

    // Always wake coach when trainee has an active bad condition (e.g. Practice Poor from Taishin's
    // "Don't Say It", Night Owl, Migraine, Slacker, Slow Metabolism) so it can pop Blue Goddess or Infirmary!
    if turn >= 13 && !extract_bad_conditions(state).is_empty() {
        return (true, "bad-condition-check");
    }

    // Pacing gates (keep early career fast without sacrificing Goddess milestones, custom holds, or Summer 1!)
    if cfg.pacing_mode == "post_summer1" && turn > 0 && turn < 41 {
        return (false, "fast-early-phase");
    }
    if cfg.pacing_mode == "three_phase" && turn > 0 && turn < 41 {
        // Phase 1 (Junior Year T1-T24): pure fast Sweepy RL + 0ms Tier-1 guardrails
        if turn <= 24 {
            return (false, "phase1-junior-fast-rl");
        }
        // Phase 2 (Classic Early + First Summer T25-T40): laser-gated to high-impact Goddess & Summer turns
        // 2a) Goddess burst ready / Wisdom activation OR Pyramid Slot 1 / Slot 5 (checked BEFORE
        //     extracting the facility table so these common early-returns do zero extra allocation!)
        //     Ensures custom user holds (e.g. hold Blue for Classic Early Oct T43 / Early Apr) &
        //     target Goddess colors are honored BEFORE Sweepy blindly pops or locks a burst!
        if scen_id == 5 {
            if matches!(orig.action, AdviceAction::Wisdom)
                || pyr
                    .map(|p| p.ready_burst.is_some() && p.active_goddess.is_none())
                    .unwrap_or(false)
            {
                return (true, "phase2-goddess-burst-check");
            }
            if matches!(orig.action, AdviceAction::EventChoice { .. }) {
                let sid = state
                    .get("unchecked_event_array")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .map(|e| j_i64(e.get("story_id")))
                    .unwrap_or(0);
                let ev_name = if sid > 0 { catalog().story_name(sid) } else { String::new() };
                if ev_name.to_ascii_lowercase().contains("change of pace") {
                    return (true, "phase2-goddess-event");
                }
            }
            if let Some(p) = pyr {
                let next_slot = p.bottom_count + 1;
                if p.ready_burst.is_none() && (next_slot == 1 || next_slot == 5) {
                    let (_, lagging) = goddess_milestone_info(turn, p.levels);
                    let bp_gap = (0..3).any(|i| p.levels[i] < cfg.blueprint.target_goddess_levels[i]);
                    if !lagging.is_empty() || bp_gap {
                        return (true, "phase2-goddess-slot");
                    }
                }
            }
        }

        let vital = j_i64(state.get("chara_info").and_then(|c| c.get("vital")));
        let empty_shards = BTreeMap::new();
        let shards = pyr.map(|p| &p.command_shards).unwrap_or(&empty_shards);
        let facs = extract_facility_table(state, shards);

        // 2b) Pre-First-Summer energy prep (T35-T36): catch Sweepy draining energy before Summer Lv5
        if matches!(turn, 35 | 36) && vital < 75 {
            let red_ready = pyr
                .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
                .unwrap_or(false);
            if !red_ready {
                if let AdviceAction::Training { facility_idx, .. } = orig.action {
                    let drains_energy = facs
                        .iter()
                        .find(|f| f.facility_idx == facility_idx)
                        .map(|f| f.energy < 0)
                        .unwrap_or(facility_idx != 4);
                    if drains_energy {
                        return (true, "phase2-presummer-energy");
                    }
                }
            }
        }

        // 2c) First Summer Lv5 (T37-T40): steer toward lagging blueprint target stats on strong Lv5 facilities
        if (37..=40).contains(&turn) {
            if matches!(orig.action, AdviceAction::Rest { .. }) && vital >= 50 {
                return (true, "phase2-summer1-lv5");
            }
            if let AdviceAction::Training { facility_idx, .. } = orig.action {
                let cur = current_stats_arr(state);
                let picked_deficit = (cfg.blueprint.target_stats[facility_idx] - cur[facility_idx]).max(0);
                let better_target_alt = facs.iter().any(|f| {
                    f.enabled
                        && f.facility_idx != facility_idx
                        && f.fail_pct <= 15
                        && (f.total_stat + f.sp) >= 40
                        && (cfg.blueprint.target_stats[f.facility_idx] - cur[f.facility_idx]) >= picked_deficit + 200
                });
                if better_target_alt {
                    return (true, "phase2-summer1-lv5");
                }
            }
        }

        return (false, "phase2-fast-rl");
    }

    if cfg.gate_mode == "always" {
        return (true, "always-mode");
    }

    // Smart Mode: fire on high-leverage strategic turns!
    if matches!(orig.action, AdviceAction::EventChoice { .. }) {
        return (true, "multi-choice-event");
    }
    if matches!(orig.action, AdviceAction::Race { mandatory: false, .. }) {
        return (true, "voluntary-race");
    }
    if matches!(turn, 1 | 2 | 35 | 36 | 59 | 60) {
        return (true, "key-setup-or-presummer");
    }
    let vital = j_i64(state.get("chara_info").and_then(|c| c.get("vital")));
    if vital <= 50 {
        return (true, "low-energy");
    }
    if matches!(orig.action, AdviceAction::Rest { .. } | AdviceAction::Outing { .. }) && vital >= 55 {
        return (true, "early-rest-or-outing");
    }

    // Fan / Goal-placement survival check: if an upcoming career goal fan gate or grade-placement
    // goal urgently requires racing today, wake AGY if baseline didn't already pick Race (e.g. remote API).
    // Conversely, if it's a HARD must-race turn and baseline ALREADY picked Race (and no Red burst ready),
    // skip consulting AGY so we never risk overriding a career-saving race.
    if let Some(urg) = evaluate_goal_race_urgency(state, turn) {
        let red_ready = pyr
            .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
            .unwrap_or(false);
        if urg.must_race_now && matches!(orig.action, AdviceAction::Race { .. }) && !red_ready {
            return (false, "mandatory-fan-gate-race");
        }
        if urg.prefer_race_now && !matches!(orig.action, AdviceAction::Race { .. }) {
            return (true, "urgent-fan-or-goal-race");
        }
    }

    if scen_id == 5 {
        if let Some(p) = pyr {
            if (43..=48).contains(&turn) || (65..=78).contains(&turn) {
                return (true, "red-anchor-window");
            }
            if p.ready_burst.is_some()
                || p.active_goddess.as_deref() == Some("Blue")
                || matches!(orig.action, AdviceAction::Wisdom)
            {
                return (true, "goddess-burst-leverage");
            }
            let next_slot = p.bottom_count + 1;
            let (_, lagging) = goddess_milestone_info(turn, p.levels);
            let blueprint_gap = (0..3).any(|i| p.levels[i] < cfg.blueprint.target_goddess_levels[i]);
            let has_custom_prompt = !cfg.blueprint.goal_prompt.trim().is_empty();
            if (next_slot == 1 || next_slot == 5)
                && (!lagging.is_empty() || blueprint_gap || has_custom_prompt)
            {
                return (true, "pyramid-anchor-slot");
            }
        }
    }

    // Blueprint stat-target steering check:
    // If Sweepy picked a training that is already near/past target or cap while another target stat lags,
    // or picked a training noticeably behind the best safe facility, or skipped Ancestors without passion.
    let shards = pyr.map(|p| &p.command_shards);
    let empty_shards = BTreeMap::new();
    let facs = extract_facility_table(state, shards.unwrap_or(&empty_shards));
    let safe_facs: Vec<&FacilityRow> = facs.iter().filter(|f| f.enabled && f.fail_pct <= 15).collect();
    let cur = current_stats_arr(state);
    let caps = max_stats_arr(state);

    if let AdviceAction::Training { facility_idx, .. } = orig.action {
        let headroom = caps[facility_idx] - cur[facility_idx];
        let target_rem = cfg.blueprint.target_stats[facility_idx] - cur[facility_idx];
        let other_needs_work = (0..5).any(|i| i != facility_idx && (cfg.blueprint.target_stats[i] - cur[i]) >= 250);
        if (headroom <= 150 || target_rem <= 80) && other_needs_work {
            return (true, "blueprint-stat-steering");
        }
        // Highroll catcher for lagging target stats (e.g. 1-Wit deck relying on Wit rainbows/highrolls):
        // Wake Coach when a lagging target stat (deficit >= 350 and >= 200 further behind than Sweepy's pick)
        // actually has a GOOD roll on the board (>= 32 total stat+SP or >= 2 partners or Ancestors) — never for dead empty clicks!
        let picked_def = (cfg.blueprint.target_stats[facility_idx] - cur[facility_idx]).max(0);
        let lagging_highroll = safe_facs.iter().any(|f| {
            if f.facility_idx == facility_idx {
                return false;
            }
            let alt_def = (cfg.blueprint.target_stats[f.facility_idx] - cur[f.facility_idx]).max(0);
            let good_roll = (f.total_stat + f.sp) >= 32 || f.partners >= 2 || f.has_ancestors;
            alt_def >= 350 && alt_def >= picked_def + 200 && good_roll
        });
        if lagging_highroll {
            return (true, "lagging-stat-highroll");
        }
        // Protect Speed rainbows from being stolen by Guts or already-ahead Stamina
        if cur[0] < cfg.blueprint.target_stats[0] - 50 && matches!(facility_idx, 1 | 3) {
            if let Some(spd_row) = safe_facs.iter().find(|f| f.facility_idx == 0) {
                if spd_row.total_stat >= 38 && spd_row.fail_pct <= 12 {
                    return (true, "speed-rainbow-vs-non-speed");
                }
            }
        }
        if let Some(picked) = safe_facs.iter().find(|f| f.facility_idx == facility_idx) {
            let best_val = safe_facs
                .iter()
                .map(|f| f.total_stat + f.sp)
                .max()
                .unwrap_or(0);
            let picked_val = picked.total_stat + picked.sp;
            // Catch low-value Wit clicks at low/mid energy where Rest (+50 EN) is stronger
            if facility_idx == 4
                && vital <= 55
                && picked_val <= 26
                && picked.partners <= 1
                && !picked.has_ancestors
            {
                return (true, "weak-wit-vs-rest");
            }
            if picked_val <= 24
                && consecutive_races_before(state, turn) < 2
                && has_available_voluntary_race(state, turn)
            {
                return (true, "weak-training-vs-race");
            }
            if facility_idx == 4 && vital >= 85 && (best_val - picked_val) >= 10 {
                return (true, "high-energy-wit-check");
            }
            if (best_val - picked_val) >= 16 {
                return (true, "large-ev-gap");
            }
            let passion_on = anc_state.passion_active;
            if !passion_on && !picked.has_ancestors {
                if let Some(anc) = safe_facs.iter().find(|f| f.has_ancestors) {
                    if picked_val - (anc.total_stat + anc.sp) <= 12 {
                        return (true, "ancestors-passion-proc");
                    }
                }
            }
        }
    }

    (false, "routine-sweepy-ok")
}

// ── Structured Prompt & Context Builder ──────────────────────────────────────

const COACH_SYSTEM_PROMPT: &str = "\
You are a goal-conditioned expert strategy coach for Umamusume: Pretty Derby (Grand Masters & Grand Live).
You receive the exact decrypted live turn state, the player's Career Ace Blueprint (target stats, distance, target Goddess levels, Red anchor rules, custom notes), and Sweepy RL's baseline pick.

CORE DECISION PHILOSOPHY:
- Follow `blueprint.user_goal_prompt` as your primary strategic objective, and factor in `upcoming_career_goals` (mandatory goal races consume that turn and grant 2 random-color fragments — plan Goddess locks and energy around back-to-back mandatory races!).
- When `cross_run_memory` is present, actively apply its `learned_lessons` from previous runs of this trainee so you correct recurring stat deficits, Goddess imbalances, or missed anchors!
- Treat `sweepy_rl_pick` as a strong raw-EV prior (when `nn_policy_ranking` is present from our 7.5M-career Trained RL NN, inspect its exact ranked action probabilities + `nn_projected_value_v` — when top action is >80% confident, only override for a hard custom user directive, bad condition, or clear late-game cap/anchor rule; when top-2 are close, use macro strategy, custom notes, and cross-run memory as tie-breaker! When `local_ev_ranking` is present, inspect those pre-computed EV scores). Choose \"follow_sweepy\" on close coinflips or when the baseline already serves the Career Blueprint well.
- OVERRIDE Sweepy ONLY when a concrete strategic gain exists:
  0. CUSTOM USER DIRECTIVES — HIGHEST PRIORITY (OVERRIDES DEFAULT RULES 2-3):
     - ALWAYS obey explicit trainee-specific timing rules, secret events, or goal race directives in `blueprint.user_goal_prompt`! For example, if the user asks to save/hold a specific Goddess color (e.g. BLUE for an upcoming mood-down / Practice Poor event, or RED for a specific goal/secret race in a named month/turn), treat that turn as a MANDATORY custom anchor!
     - Calendar-to-Turn reference (Early=odd, Late=even): Classic Jan=T25/26, Feb=T27/28, Mar=T29/30, Apr=T31/32, May=T33/34, Jun=T35/36, Jul=T37/38, Aug=T39/40, Sep=T41/42, Oct=T43/44, Nov=T45/46, Dec=T47/48; Senior Jan=T49/50, Feb=T51/52, Mar=T53/54, Apr=T55/56, May=T57/58, Jun=T59/60, Jul=T61/62, Aug=T63/64, Sep=T65/66, Oct=T67/68, Nov=T69/70, Dec=T71/72.
     - Starting ~5-8 turns BEFORE a user-requested Goddess event or race: actively steer Slot 1 & Slot 5 (and `A Change of Pace` event choices) toward the requested color. Once that requested Goddess is ready (8/8), HOLD it (override `ACTIVATE GODDESS WISDOM` to a safe training/rest/outing/race!) until the requested turn arrives, then POP it!
     - BAD CONDITIONS (`turn_state.bad_conditions` non-empty, e.g. `Practice Poor`, `Night Owl`, `Migraine`, `Slacker`, `Slow Metabolism`): Godolphin Barb (Blue) Date #2 cures ALL bad conditions 100%, and Summer Rest auto-cures bad conditions! Otherwise consider \"infirmary\" (or Pal Outing for mood) before risking failed trainings.
      - MANDATORY FAN / GOAL GATE SURVIVAL (`turn_state.urgent_goal_race`): Every mandatory G1 goal race has a strict fan entry gate (e.g. Satsuki Sho 4,500, Derby 6,000, Kikuka Sho 7,500, Osaka Hai/Tenno Sho 20,000, Arima Kinen 25,000), and some trainees have fan or grade-placement goals. Failing a fan/goal gate IMMEDIATELY ENDS THE CAREER! Whenever `turn_state.urgent_goal_race` is present with `must_race_now == true`, you MUST choose race (or follow_sweepy if Sweepy already picked the race — NEVER override to training/rest/outing!). When `prefer_race_now == true` (e.g. T24 G1 Hopeful Stakes clearing Satsuki Sho's 4,500-fan gate in one shot), strongly favor race unless the training board is an insane >=58-stat monster rainbow AND backup race turns remain!
  1. CAREER BLUEPRINT STAT STEERING & PROJECTED EPILOGUE CAP-HEADROOM (T72-T77):
     - Steer away from stats already near cap/target toward lagging target stats (e.g. Stamina 1200 for Long S, Speed 1500, Power 1200+, Wit 1200, Guts 800-1000+), especially from Classic Year onward.
     - PROJECTED EPILOGUE CAP-HEADROOM: T72 SWBC grants ~+45 raw all-stats and T78 Grand Masters Final + Epilogue grants ~+80 raw all-stats (+40 effective over 1200!). In EX turns (T73-T77), NEVER waste clicks on a stat already within ~45-55 of its cap (e.g. Speed 1445/1500) — pivot to lagging stats, SP, or locking Slot 1 Red for T78!
     - Check `most_lagging_stat`: prioritize catching strong rainbows/highrolls on lagging stats without forcing weak empty clicks. On Long S 2-Spd/2-Sta decks, Stamina rainbows naturally build Guts, so NEVER skip a strong Speed rainbow (>=40 stats, <=12% fail) for a smaller Guts click while Speed is still far below cap!
  2. GRAND MASTERS PYRAMID, SLOT 1 GOLDEN RULE & RED ANCHOR PAYOFF MATH (when prefer_red_anchors=true):
     - EXACT PYRAMID RULE: Row 1 & Row 2 ALWAYS retain the LEFT color (Slot 1 -> Left Crystal, Slot 5 -> Right Crystal). Once `slot1 == slot5 == TargetColor`, the burst is **100% LOCKED** — ignore fragment colors in Slots 2-4 & 6-8 and pick pure stat/SP value! A 3rd unanchored color can NEVER win.
     - **SLOT 1 GOLDEN RULE (0/8):** Slot 1 dictates 3 upper crystals + half the apex PK and happens at high energy — it is the single best turn to sacrifice a mediocre training to lock the right color (avoid dropping <50 EN right before 0/8).
     - **EXACT RED ANCHOR PAYOFF vs OPPORTUNITY COST:**
       * Junior T24 (+24st/+31sp): Do NOT force Red (wastes Junior flexibility & overcaps energy into New Year!).
       * Classic T48 (+43st/+40sp): NOT required — compare holding Red (good 1-2 turns out on weak boards) vs popping Red now on a monster >=50st rainbow; NEVER throw away a >=45st rainbow many turns early for a 0p Red shard!
       * Senior **T72 SWBC (+57st/+51sp)** & **T78 GM Final (+45st/+36sp)**: HIGH PRIORITY / REQUIRED (Blue & Yellow give 0 value on T78 Final!). Lock Slot 1 Red on T73 and NEVER pop a ready Red when turns_until_red_anchor <= 4 on T68-71 or T74-77 (hold ready Red on T77 for T78 Final!).
     - SENIOR FALL FLUSH (T65-T68): Flush ready Blue/Yellow promptly so you preserve enough turns to rebuild Red for T72/T78. If `empty_slots > actionable_turns_until_anchor`, prioritize ANY `2x` shard over color purity!
  3. 3-4-4-1 BURST RHYTHM & GODDESS DOCTRINE (3 Jr / 4 Cl / 4 Sr / 1 Finale; FCM 3/3/3 Mandatory):
     - **1ST BURST = BLUE:** Worth micro-managing early! Gives massive early bond velocity (+5 bond/card) + permanent Lv1 hint/event passive. Classic target ~2B/2R/2Y+1 flex; Senior ~3B/3R/3Y+2 flex (keep Yellow at ~3 total, let Blue take flex slots!).
     - **BLUE (Godolphin Barb):** Doubles 14-node tree bonuses + per-card stats/hints/+20-25 SP/+5 Bond AND forces/sustains **Ancestors Passion** (once dates unlocked)! Hold 1-2 turns if upgrading `1 rainbow -> 2 rainbow` or pairing with Ancestors for Passion; do NOT hold forever fishing `2->3 non-rainbow`. NEVER pop Blue/Yellow on a race turn!
     - **YELLOW (Byerley Turk):** Forces Rainbow for EVERY card on the facility regardless of bond/specialty! Best on a dead `0->2` rainbow or `2->3+` main rainbow to fix lagging stats. Do NOT hoard Yellow 3-4 turns for Summer Camp (cycling another burst beats hoarding!).
     - **RED (Darley Arabian):** +50 EN, Great mood, Lv6 facility, +35% Race Bonus. Hold 1-2 turns if EN > 50 to avoid overcapping energy (unless on a T48/T72/T78 anchor).
  4. ANCESTORS, ENERGY, 7/8 RECOVERY SYNC & DATES:
     - **ANCESTORS PRIORITY:** First click on Ancestors ASAP (~3.5-partner value: unlocks passive fragment/date checks) -> build to Green bond (60+) for higher date trigger odds -> post-date, pair Blue Burst with Ancestors to trigger/sustain 2-3 turns of Passion (guaranteed bonus fragment!).
     - **7/8 SHARD RECOVERY SYNC (\"Heal on 7, Pop on Full\"):** At 7/8 shards with Energy 35-58%, prefer Pal Outing or Rest over mediocre training — completes 8/8 with zero wasted turn and enters the burst at 85-95% EN!
     - REST vs. WEAK WIT: Because Red bursts + Darley passive + Ancestors supply huge energy, avoid unnecessary Rests at >=55 EN. At low energy (`vital <= 48`), do NOT tread water with a weak 0-1p Wit click (<=20 stats, +5 EN) that leaves you stranded in risky fail rates next turn — prefer clean \"rest\" (+50 EN) or Pal Outing unless Wit has Ancestors, a critical Slot 1/5 shard, or ready Red refills +50 EN next turn!
     - DO NOT WASTE ENERGY ON PAL OUTINGS: Avoid Pal Outing at high energy (`vital >= max_vital - 25`) unless it has a critical Slot 1/5 or 2x shard on a dead board. Finish all 5 Dates by T78 (Date #5 grants mandatory Gold Skill + Pure Passion; save Date #5 for Senior T58-T77 when possible).
     - On <=12% fail strong rainbows, take them; avoid >=25% fail unless massive >=65-stat jackpot.
  5. EVENTS & GODDESS FRAGMENT CHOICES:
     - On `A Change of Pace with the Goddesses`: Choice #1 = +1 RED (+9 SP), Choice #2 = +1 BLUE (+4 Spd/+4 SP), Choice #3 = +1 YELLOW (+4 Sta/+4 SP) when pyramid <8/8 & no burst active. Steer toward Slot 1/5 anchors, 1st-burst Blue, FCM 3/3/3, and T72/T78 Red. When pyramid is 8/8 or active, pick pure stat/SP value.
     - Otherwise ALWAYS prioritize Stat Gain and Energy Gain (NEVER trade stats or energy for unrequested/off-distance skill hints or small SP, unless the user explicitly requested hunting specific skills or skill categories via `target_skills` or `blueprint.user_goal_prompt`).
  6. DEAD TRAINING vs. OPTIONAL G1/G2/G3 SP-SQUEEZE: Always assume career races are won! G1 gives ~+20st/+57sp, G2 ~+17st/+47sp, G3 ~+20st/+42sp (20% 2x shard on optional, 100% 2x on target races). On genuinely dead boards (best training is 0p or weak 1p <=20st, no Ancestors, no critical Slot 1/5 shard) — ESPECIALLY when holding a full 8/8 Red Burst before T48/T72 — prefer overriding to \"race\" (G1 > G2 > G3) over clicking a dead 0p training! Avoid 3+ consecutive optional races (fatigue risk).

LEGALITY RULES:
- Return ONLY a single JSON object matching the schema.
- \"decision\" MUST be one of the values listed in `legal_decisions`!
- Set \"choice_slot\" (1..N) ONLY when \"decision\" == \"event_choice\", otherwise 0.
- Set \"program_id\" from `available_races` ONLY when \"decision\" == \"race\" (or 0 to auto-pick the top-ranked race).
- Keep \"reason\" concise (<= 85 characters).";

pub fn build_turn_context_json(
    orig: &AdviceSnap,
    state: &J,
    turn: i64,
    scen_id: i64,
    pyr: Option<&GmPyramid>,
    cfg: &StrategyCoachConfig,
    hold_red_hint: bool,
) -> (J, Vec<String>) {
    let chara = state.get("chara_info");
    let card_id = j_i64(chara.and_then(|c| c.get("card_id")));
    let vital = j_i64(chara.and_then(|c| c.get("vital")));
    let max_vital = j_i64(chara.and_then(|c| c.get("max_vital"))).max(100);
    let mood = j_i64(chara.and_then(|c| c.get("motivation")));
    let sp = j_i64(chara.and_then(|c| c.get("skill_point")));
    let fans = j_i64(chara.and_then(|c| c.get("fans")));
    let cur_stats = current_stats_arr(state);
    let caps = max_stats_arr(state);
    let (anchor, turns_to_anchor) = next_red_anchor(turn);
    let anc = detect_ancestors_state(state);

    let empty_shards = BTreeMap::new();
    let shards = pyr.map(|p| &p.command_shards).unwrap_or(&empty_shards);
    let facs = extract_facility_table(state, shards);

    let is_event = matches!(orig.action, AdviceAction::EventChoice { .. });
    let is_mand_race = is_mandatory_race_board(orig, &facs);
    let consec_races = consecutive_races_before(state, turn);
    let goal_urg = if !is_event && !is_mand_race {
        evaluate_goal_race_urgency(state, turn)
    } else {
        None
    };
    let mut avail_races = if !is_event && !is_mand_race {
        available_voluntary_races(state, turn)
    } else {
        Vec::new()
    };
    if let Some(ref urg) = goal_urg {
        if !avail_races.iter().any(|r| r.program_id == urg.recommended_race.program_id) {
            avail_races.insert(0, urg.recommended_race.clone());
        }
    }
    let mut legal: Vec<String> = vec!["follow_sweepy".into()];

    if is_event {
        legal.push("event_choice".into());
    } else if is_mand_race {
        if matches!(orig.action, AdviceAction::Wisdom) {
            // Sweepy wants to pop Wisdom on a mandatory race turn -> only legal override is entering the mandatory race!
            legal.push("race".into());
        } else if pyr
            .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
            .unwrap_or(false)
        {
            legal.push("wisdom".into());
        }
    } else if goal_urg.as_ref().map(|u| u.must_race_now).unwrap_or(false)
        && matches!(orig.action, AdviceAction::Race { .. })
    {
        // Hard survival fan/goal-gate race already chosen by baseline -> never allow overriding off Race!
        legal.push("race".into());
        if pyr
            .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
            .unwrap_or(false)
        {
            legal.push("wisdom".into());
        }
    } else {
        for f in &facs {
            if f.enabled {
                let key = match f.facility_idx {
                    0 => "train_speed",
                    1 => "train_stamina",
                    2 => "train_power",
                    3 => "train_guts",
                    _ => "train_wit",
                };
                legal.push(key.into());
            }
        }
        legal.push("rest".into());
        if !is_summer_turn(turn) {
            legal.push("outing_solo".into());
            let pal_has_dates = anc.dates_remaining.map(|n| n > 0).unwrap_or(true);
            if pal_has_dates
                && (anc.partner_pos.is_some()
                    || matches!(orig.action, AdviceAction::Outing { is_pal: true, .. }))
            {
                legal.push("outing_pal".into());
            }
            let inf_enabled = find_command_row(state, 801)
                .and_then(|r| r.get("is_enable"))
                .and_then(|v| v.as_i64())
                .map(|v| v != 0)
                .unwrap_or(false);
            if inf_enabled {
                legal.push("infirmary".into());
            }
            let allow_race_override = !avail_races.is_empty()
                && (consec_races < 2 || goal_urg.as_ref().map(|u| u.must_race_now).unwrap_or(false));
            if allow_race_override {
                legal.push("race".into());
            }
        }
        if pyr.map(|p| p.ready_burst.is_some() && p.active_goddess.is_none()).unwrap_or(false) {
            legal.push("wisdom".into());
        }
    }

    let stat_keys = ["spd", "sta", "pow", "gut", "wit"];
    let mut stats_obj = serde_json::Map::new();
    let mut worst_stat_idx = 0usize;
    let mut worst_stat_def = -1i64;
    for i in 0..5 {
        let def = (cfg.blueprint.target_stats[i] - cur_stats[i]).max(0);
        if def > worst_stat_def {
            worst_stat_def = def;
            worst_stat_idx = i;
        }
        stats_obj.insert(
            stat_keys[i].into(),
            json!({
                "cur": cur_stats[i],
                "target": cfg.blueprint.target_stats[i],
                "cap": caps[i],
                "deficit": def,
                "headroom": (caps[i] - cur_stats[i]).max(0),
            }),
        );
    }
    let most_lagging_stat = if worst_stat_def >= 200 {
        format!("{} (deficit {})", stat_keys[worst_stat_idx], worst_stat_def)
    } else {
        "balanced".to_string()
    };

    let aptitudes = json!({
        "turf": aptitude_letter(j_i64(chara.and_then(|c| c.get("proper_ground_turf")))),
        "dirt": aptitude_letter(j_i64(chara.and_then(|c| c.get("proper_ground_dirt")))),
        "short": aptitude_letter(j_i64(chara.and_then(|c| c.get("proper_distance_short")))),
        "mile": aptitude_letter(j_i64(chara.and_then(|c| c.get("proper_distance_mile")))),
        "med": aptitude_letter(j_i64(chara.and_then(|c| c.get("proper_distance_middle")))),
        "long": aptitude_letter(j_i64(chara.and_then(|c| c.get("proper_distance_long")))),
    });

    let fac_json: Vec<J> = facs
        .iter()
        .map(|f| {
            let mut g = serde_json::Map::new();
            for i in 0..5 {
                if f.gains[i] != 0 {
                    g.insert(stat_keys[i].into(), json!(f.gains[i]));
                }
            }
            let shard_j = f.shard.as_ref().map(|s| {
                json!({
                    "color": s.color,
                    "stat": s.stat,
                    "double": s.double,
                })
            });
            json!({
                "facility": f.facility,
                "enabled": f.enabled,
                "gains": g,
                "total_stat": f.total_stat,
                "sp": f.sp,
                "energy": f.energy,
                "fail_pct": f.fail_pct,
                "partners": f.partners,
                "partner_bonds": f.partner_bonds,
                "has_ancestors": f.has_ancestors,
                "shard": shard_j,
            })
        })
        .collect();

    let cat = catalog();
    let upcoming_goals: Vec<J> = cat
        .career_goals_for_card(card_id)
        .iter()
        .filter(|g| g.turn >= turn)
        .map(|g| {
            json!({
                "turn": g.turn,
                "turns_away": g.turn - turn,
                "mandatory_race": g.kind == 1,
                "goal": cat.describe_career_goal(g),
            })
        })
        .collect();
    let mandatory_before_anchor = cat
        .career_goals_for_card(card_id)
        .iter()
        .filter(|g| g.kind == 1 && g.turn > turn && g.turn <= anchor)
        .count();

    let eff_prompt = if !cfg.blueprint.goal_prompt.trim().is_empty() {
        cfg.blueprint.goal_prompt.as_str()
    } else {
        cfg.blueprint.custom_notes.as_str()
    };

    let mut ctx = json!({
        "blueprint": {
            "user_goal_prompt": eff_prompt,
            "name": cfg.blueprint.name,
            "target_distance": cfg.blueprint.target_distance,
            "target_stats": {
                "spd": cfg.blueprint.target_stats[0],
                "sta": cfg.blueprint.target_stats[1],
                "pow": cfg.blueprint.target_stats[2],
                "gut": cfg.blueprint.target_stats[3],
                "wit": cfg.blueprint.target_stats[4],
            },
            "target_goddess_levels": {
                "Red": cfg.blueprint.target_goddess_levels[0],
                "Blue": cfg.blueprint.target_goddess_levels[1],
                "Yellow": cfg.blueprint.target_goddess_levels[2],
            },
            "prefer_red_anchors": cfg.blueprint.prefer_red_anchors,
        },
        "turn_state": {
            "trainee": cat.chara_name(card_id),
            "scenario": if scen_id == 5 { "Grand Masters" } else { "Grand Live" },
            "turn": turn,
            "turns_remaining": (78 - turn).max(0),
            "calendar": turn_calendar_label(turn),
            "turns_until_summer": turns_until_summer(turn),
            "next_red_anchor_turn": anchor,
            "turns_until_red_anchor": turns_to_anchor,
            "mandatory_races_before_next_anchor": mandatory_before_anchor,
            "upcoming_career_goals": upcoming_goals,
            "energy": format!("{vital}/{max_vital}"),
            "mood": mood,
            "bad_conditions": extract_bad_conditions(state),
            "sp": sp,
            "fans": fans,
            "aptitudes": aptitudes,
            "mandatory_race_turn": is_mand_race,
            "ancestors_passion_active": anc.passion_active,
            "ancestors_dates_remaining": anc.dates_remaining,
            "next_pal_is_final_passion_date": anc.dates_remaining == Some(1),
            "most_lagging_stat": most_lagging_stat,
            "stats": stats_obj,
        },
        "sweepy_rl_pick": {
            "decision_key": action_to_decision_key(&orig.action),
            "headline": orig.headline,
            "subline": orig.subline,
        },
        "legal_decisions": legal,
    });

    if let Some(mem_j) = crate::sweepy::memory::context_json_for_card(card_id) {
        if let Some(obj) = ctx.as_object_mut() {
            obj.insert("cross_run_memory".into(), mem_j);
        }
    }

    if let Some(p) = pyr {
        let (ms_target, lagging) = goddess_milestone_info(turn, p.levels);
        let mut other_shards = serde_json::Map::new();
        for (&cid, sh) in &p.command_shards {
            let name = match cid {
                301..=305 | 390 => Some("outing"),
                401 => Some("race"),
                701 => Some("rest"),
                801 => Some("infirmary"),
                901 => Some("summer_rest"),
                _ => None,
            };
            if let Some(n) = name {
                other_shards.insert(
                    n.into(),
                    json!({"color": sh.color, "stat": sh.stat, "double": sh.double}),
                );
            }
        }
        ctx["gm_pyramid"] = json!({
            "goddess_levels": { "Red": p.levels[0], "Blue": p.levels[1], "Yellow": p.levels[2] },
            "blueprint_level_deficits": {
                "Red": (cfg.blueprint.target_goddess_levels[0] - p.levels[0]).max(0),
                "Blue": (cfg.blueprint.target_goddess_levels[1] - p.levels[1]).max(0),
                "Yellow": (cfg.blueprint.target_goddess_levels[2] - p.levels[2]).max(0),
            },
            "milestone_target": ms_target,
            "lagging_colors": lagging,
            "active_goddess": p.active_goddess,
            "ready_burst": p.ready_burst,
            "projected_burst": p.projected_burst,
            "bottom_count": p.bottom_count,
            "slot1": p.slot1,
            "slot5": p.slot5,
            "counts": { "Red": p.counts[0], "Blue": p.counts[1], "Yellow": p.counts[2] },
            "red_locked": p.red_locked,
            "other_command_shards": other_shards,
        });
    }

    let avail_races_json: Vec<J> = avail_races
        .iter()
        .map(|r| {
            json!({
                "program_id": r.program_id,
                "name": r.name,
                "grade": r.grade,
                "distance": r.distance,
                "ground": r.ground,
                "aptitude": format!("{}/{}", aptitude_letter(r.ground_apt), aptitude_letter(r.dist_apt)),
                "need_fans": r.need_fans,
                "first_place_fans": r.first_place_fans,
            })
        })
        .collect();

    if let Some(ref urg) = goal_urg {
        ctx["turn_state"]["urgent_goal_race"] = json!({
            "goal": urg.goal_label,
            "deadline_turn": urg.deadline_turn,
            "turns_left": urg.turns_left,
            "fan_deficit": urg.fan_deficit,
            "target_fans": urg.target_fans,
            "placements_needed": urg.placements_needed,
            "eligible_future_race_turns": urg.eligible_future_turns,
            "must_race_now": urg.must_race_now,
            "prefer_race_now": urg.prefer_race_now,
            "recommended_program_id": urg.recommended_race.program_id,
            "recommended_race": format!(
                "{} {} (+{} fans)",
                urg.recommended_race.grade,
                urg.recommended_race.name,
                urg.recommended_race.first_place_fans
            ),
        });
    }

    if !is_event {
        ctx["facilities"] = J::Array(fac_json);
        if !avail_races_json.is_empty() {
            ctx["available_races"] = J::Array(avail_races_json);
            ctx["turn_state"]["consecutive_races"] = json!(consec_races);
        }
    } else if let Some(ev) = state
        .get("unchecked_event_array")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
    {
        let sid = j_i64(ev.get("story_id"));
        let sup_ids: Vec<i64> = chara
            .and_then(|c| c.get("support_card_array"))
            .and_then(|a| a.as_array())
            .map(|a| {
                a.iter()
                    .map(|r| j_i64(r.get("support_card_id")))
                    .filter(|&x| x > 0)
                    .collect()
            })
            .unwrap_or_default();
        let meta = catalog().lookup_event_for_story(sid, &sup_ids);
        let title = if sid > 0 {
            catalog().story_name(sid)
        } else {
            "Event".into()
        };
        let is_goddess_pace = title.eq_ignore_ascii_case("A Change of Pace with the Goddesses");
        let pyr_blocks_frag = pyr
            .map(|p| p.bottom_count >= 8 || p.active_goddess.is_some())
            .unwrap_or(false);
        let raw_choices = event_choices(ev);
        let choices_j: Vec<J> = (0..raw_choices.len())
            .map(|idx| {
                let base_sum = meta
                    .and_then(|m| m.choices.get(idx))
                    .map(|c| c.summary.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "(outcome unknown)".into());
                let sum = if is_goddess_pace {
                    let frag_note = if pyr_blocks_frag {
                        "[0 FRAGMENTS - pyramid full/active, pure stat pick]"
                    } else {
                        match idx {
                            0 => "[+1 RED Fragment]",
                            1 => "[+1 BLUE Fragment]",
                            2 => "[+1 YELLOW Fragment]",
                            _ => "",
                        }
                    };
                    if frag_note.is_empty() {
                        base_sum
                    } else {
                        format!("{frag_note} {base_sum}")
                    }
                } else {
                    base_sum
                };
                json!({ "slot": idx + 1, "summary": sum })
            })
            .collect();
        ctx["active_event"] = json!({
            "story_id": sid,
            "title": title,
            "choices": choices_j,
        });
    }

    if hold_red_hint {
        let frag_turns = turns_to_anchor.saturating_sub(1);
        ctx["urgent_warning"] = json!(format!(
            "Sweepy wants to pop RED on T{turn} ({turns_to_anchor} turns before T{anchor}), leaving ONLY {frag_turns} fragment turn(s) to rebuild 8 fragments! Strongly prefer holding Red and picking a safe non-wisdom move."
        ));
    }

    (ctx, legal)
}

// ── LLM Response Parsing & Legal Action Validator ────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoachJsonReply {
    pub decision: String,
    pub choice_slot: i32,
    pub program_id: i64,
    pub reason: String,
}

pub fn parse_coach_json_text(raw: &str) -> Option<CoachJsonReply> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let try_obj = |s: &str| -> Option<J> {
        serde_json::from_str::<J>(s).ok().filter(|v| v.is_object())
    };

    let obj = try_obj(trimmed).or_else(|| {
        // Strip markdown code fence or locate outermost {...}
        let start = trimmed.find('{')?;
        let end = trimmed.rfind('}')?;
        if end > start {
            try_obj(&trimmed[start..=end])
        } else {
            None
        }
    })?;

    let decision = obj
        .get("decision")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())?;
    let choice_slot = obj
        .get("choice_slot")
        .and_then(|v| v.as_i64())
        .unwrap_or(0) as i32;
    let program_id = obj
        .get("program_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let reason: String = obj
        .get("reason")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .chars()
        .take(96)
        .collect();

    Some(CoachJsonReply {
        decision,
        choice_slot,
        program_id,
        reason,
    })
}

pub fn apply_validated_reply(
    orig: AdviceSnap,
    reply: &CoachJsonReply,
    legal: &[String],
    state: &J,
    turn: i64,
    pyr: Option<&GmPyramid>,
    burn_clocks: bool,
    source_tag: &str,
) -> (AdviceSnap, bool, String) {
    let reason = if reply.reason.is_empty() {
        "Aligned with Career Blueprint".to_string()
    } else {
        reply.reason.clone()
    };

    // Agreement or same action as Sweepy -> keep Sweepy's exact AdviceSnap + append coach note
    let orig_key = action_to_decision_key(&orig.action);
    if reply.decision == "follow_sweepy"
        || (reply.decision == orig_key
            && !matches!(orig.action, AdviceAction::EventChoice { .. }))
    {
        let mut agreed = orig;
        let note = format!("✓ {source_tag}: {reason}");
        agreed.subline = if agreed.subline.is_empty() {
            note.clone()
        } else {
            format!("{} | {note}", agreed.subline)
        };
        return (agreed, false, format!("{source_tag} agreed: {reason}"));
    }

    // Check strict legality against this turn's computed `legal_decisions`
    if !legal.iter().any(|l| l == &reply.decision) {
        return (
            orig,
            false,
            format!("{source_tag} ignored illegal decision '{}'", reply.decision),
        );
    }

    let is_sum = is_summer_turn(turn);
    let override_snap = match reply.decision.as_str() {
        "train_speed" => Some(build_override_training(&orig, 0, is_sum, state, source_tag, &reason)),
        "train_stamina" => Some(build_override_training(&orig, 1, is_sum, state, source_tag, &reason)),
        "train_power" => Some(build_override_training(&orig, 2, is_sum, state, source_tag, &reason)),
        "train_guts" => Some(build_override_training(&orig, 3, is_sum, state, source_tag, &reason)),
        "train_wit" => Some(build_override_training(&orig, 4, is_sum, state, source_tag, &reason)),
        "rest" => Some(build_override_rest(&orig, is_sum, source_tag, &reason)),
        "outing_solo" => Some(build_override_outing(&orig, false, is_sum, source_tag, &reason)),
        "outing_pal" => Some(build_override_outing(&orig, true, is_sum, source_tag, &reason)),
        "infirmary" => Some(build_override_infirmary(&orig, source_tag, &reason)),
        "wisdom" => {
            let ready = pyr.and_then(|p| p.ready_burst.as_deref()).unwrap_or("Goddess");
            Some(build_override_wisdom(&orig, ready, source_tag, &reason))
        }
        "race" => {
            let empty_shards = BTreeMap::new();
            let shards = pyr.map(|p| &p.command_shards).unwrap_or(&empty_shards);
            let facs = extract_facility_table(state, shards);
            if is_mandatory_race_board(&orig, &facs) {
                Some(build_override_mandatory_race(
                    &orig,
                    state,
                    turn,
                    burn_clocks,
                    source_tag,
                    &reason,
                ))
            } else {
                let mut avail = available_voluntary_races(state, turn);
                // Keep emergency fan-gate / goal-placement fallback races (e.g. OP or C-aptitude
                // races exposed by `build_turn_context_json`) selectable here too so a career-saving
                // Coach race override is never silently dropped!
                if let Some(urg) = evaluate_goal_race_urgency(state, turn) {
                    if !avail.iter().any(|r| r.program_id == urg.recommended_race.program_id) {
                        avail.insert(0, urg.recommended_race);
                    }
                }
                let picked = avail
                    .iter()
                    .find(|r| reply.program_id > 0 && r.program_id == reply.program_id)
                    .or_else(|| avail.first());
                picked.map(|r| build_override_race(&orig, r, burn_clocks, source_tag, &reason))
            }
        }
        "event_choice" => {
            if let AdviceAction::EventChoice { slot, choice_count } = orig.action {
                if reply.choice_slot >= 1 && (reply.choice_slot as usize) <= choice_count {
                    if reply.choice_slot == slot {
                        let mut agreed = orig;
                        let note = format!("✓ {source_tag}: {reason}");
                        agreed.subline = if agreed.subline.is_empty() {
                            note
                        } else {
                            format!("{} | {note}", agreed.subline)
                        };
                        return (agreed, false, format!("{source_tag} agreed on choice #{slot}"));
                    }
                    Some(build_override_event(
                        &orig,
                        reply.choice_slot,
                        choice_count,
                        source_tag,
                        &reason,
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(adv) = override_snap {
        let log = format!("{source_tag} OVERRIDE -> {}: {reason}", adv.headline);
        (adv, true, log)
    } else {
        (
            orig,
            false,
            format!("{source_tag} fallback (could not apply '{}')", reply.decision),
        )
    }
}

// ── Backend Transports (Gemini REST API & Persistent `agy` CLI) ──────────────

fn call_gemini_rest(
    api_key: &str,
    model: &str,
    ctx_json: &J,
    legal: &[String],
) -> Result<CoachJsonReply, (Option<u16>, String)> {
    let clean_model = model.trim().trim_start_matches("models/");
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent"
    );
    let user_text = format!(
        "Evaluate this turn against the Career Blueprint and return your JSON decision:\n{}",
        ctx_json
    );

    let mut gen_cfg = json!({
        "temperature": 0.1,
        "maxOutputTokens": 200,
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "decision": {
                    "type": "STRING",
                    "enum": legal,
                },
                "choice_slot": { "type": "INTEGER" },
                "program_id": { "type": "INTEGER" },
                "reason": { "type": "STRING" }
            },
            "required": ["decision", "reason"]
        }
    });
    // Disable thinking tokens on Gemini 2.5 Flash variants for sub-1.5s latency
    if clean_model.contains("2.5-flash") {
        gen_cfg["thinkingConfig"] = json!({ "thinkingBudget": 0 });
    }

    let body = json!({
        "systemInstruction": {
            "parts": [{ "text": COACH_SYSTEM_PROMPT }]
        },
        "contents": [{
            "role": "user",
            "parts": [{ "text": user_text }]
        }],
        "generationConfig": gen_cfg,
    });

    // Pass key via header (never in URL or logs!)
    let extra_headers = format!("x-goog-api-key: {api_key}\r\n");
    let (status, resp_bytes) = client::post_json_plain(&url, &extra_headers, &body, GEMINI_TIMEOUT_MS)
        .map_err(|e| (e.status_code, e.message))?;

    if status != 200 {
        let msg = serde_json::from_slice::<J>(&resp_bytes)
            .ok()
            .and_then(|j| {
                j.get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .map(|s| s.chars().take(120).collect::<String>())
            })
            .unwrap_or_else(|| format!("HTTP {status}"));
        return Err((Some(status), msg));
    }

    let parsed: J = serde_json::from_slice(&resp_bytes)
        .map_err(|e| (Some(200), format!("gemini bad json: {e}")))?;
    let raw_text = parsed
        .get("candidates")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
        .and_then(|a| a.first())
        .and_then(|p| p.get("text"))
        .and_then(|t| t.as_str())
        .unwrap_or("");

    parse_coach_json_text(raw_text)
        .ok_or_else(|| (Some(200), "gemini returned non-schema JSON".into()))
}

fn call_agy_cli(
    model: &str,
    ctx_json: &J,
    cancel: &AtomicBool,
) -> Result<CoachJsonReply, String> {
    let bin = find_agy_binary().ok_or_else(|| "agy CLI not found".to_string())?;
    let turn_str = ctx_json.to_string();
    let first_prompt = format!(
        "{COACH_SYSTEM_PROMPT}\n\
CRITICAL CONSTRAINTS:\n\
- Do NOT call any tools, do NOT read or edit files, do NOT run commands.\n\
- Reply ONLY with a raw JSON object: {{\"decision\": \"...\", \"choice_slot\": 0, \"program_id\": 0, \"reason\": \"...\"}}\n\n\
TURN STATE:\n{turn_str}"
    );
    let followup_prompt = format!(
        "Next turn in this career (no tools; reply ONLY with raw JSON {{\"decision\", \"choice_slot\", \"program_id\", \"reason\"}}):\n{turn_str}"
    );

    let mut guard = agy_lock().lock().map_err(|_| "agy lock poisoned".to_string())?;
    let need_spawn = match guard.as_mut() {
        Some(sess) => sess.model != model || !sess.is_alive(),
        None => true,
    };
    if need_spawn {
        if let Some(mut old) = guard.take() {
            old.close();
        }
        *guard = Some(AgySession::spawn(&bin, model)?);
    }

    let res = guard
        .as_mut()
        .ok_or_else(|| "agy session unavailable".to_string())?
        .ask(&first_prompt, &followup_prompt, cancel);

    match res {
        Ok(raw_text) => {
            parse_coach_json_text(&raw_text).ok_or_else(|| "agy returned non-JSON response".into())
        }
        Err(e) => {
            if let Some(mut old) = guard.take() {
                old.close();
            }
            Err(e)
        }
    }
}

pub(crate) struct ReflectionOutput {
    pub lessons: Vec<String>,
    pub nn_bug_flags: Vec<String>,
    pub has_bug_flags_key: bool,
}

/// Pure JSON parser for post-run AGY reflection replies. Guards against malformed brace order
/// (`}` before `{`) so an unexpected LLM response can never trigger a slice-bounds panic.
pub(crate) fn parse_reflection_json(raw_text: &str) -> Result<ReflectionOutput, String> {
    let trimmed = raw_text.trim();
    let start = trimmed
        .find('{')
        .ok_or_else(|| "no JSON object in reflection reply".to_string())?;
    let end = trimmed
        .rfind('}')
        .ok_or_else(|| "unclosed JSON object in reflection reply".to_string())?;
    if end <= start {
        return Err("malformed JSON bounds in reflection reply".to_string());
    }
    let parsed: J = serde_json::from_str(&trimmed[start..=end])
        .map_err(|e| format!("bad reflection JSON: {e}"))?;
    let arr = parsed
        .get("lessons")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "missing lessons array".to_string())?;
    let lessons: Vec<String> = arr
        .iter()
        .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
        .filter(|s| !s.is_empty())
        .collect();
    let has_bug_flags_key = parsed.get("nn_bug_flags").and_then(|v| v.as_array()).is_some();
    let nn_bug_flags: Vec<String> = parsed
        .get("nn_bug_flags")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    Ok(ReflectionOutput {
        lessons,
        nn_bug_flags,
        has_bug_flags_key,
    })
}

/// One-shot async post-run reflection via a temporary hidden `AgySession`.
/// Never touches the live gameplay session; returns distilled cross-run tactical `lessons`
/// PLUS suspected systematic `nn_bug_flags` (reward/policy/sim/mask issues for retraining!).
pub(crate) fn reflect_on_run_via_agy(model: &str, payload: &J) -> Result<ReflectionOutput, String> {
    let bin = find_agy_binary().ok_or_else(|| "agy CLI not found".to_string())?;
    let prompt = format!(
        "You are an expert Umamusume: Pretty Derby Grand Masters coach & RL engineer performing a post-run review.\n\
CRITICAL CONSTRAINTS:\n\
- Do NOT call any tools, do NOT read or edit files, do NOT run commands.\n\
- 1) `lessons`: Review `latest_run` vs `blueprint_goal` and merge/refine `previous_learned_lessons` into 3 to 6 crisp, actionable tactical rules (<= 115 chars each) for the NEXT run of this trainee.\n\
- 2) `nn_bug_flags`: Inspect `latest_run`, `recent_runs`, and `override_notes` for evidence of SYSTEMATIC bugs in the Trained NN / simulator / legal masks (e.g. a target stat repeatedly finishing 300+ short across runs, excessive Rest spam >=8, repeated AGY overrides for the same mistake like Pal Outing at >70% EN or 0-card empty clicks, high fail rates >=3, or missed Red anchors). Merge/refine `previous_nn_bug_flags` into 0 to 5 concise engineering flags (<= 140 chars each) prefixed with [reward], [policy], [sim], or [mask]. Drop flags that recent runs clearly fixed; return [] if the NN played cleanly with no systematic bug!\n\
- Reply ONLY with raw JSON: {{\"lessons\": [\"rule 1\", ...], \"nn_bug_flags\": [\"[reward] ...\", ...]}}\n\n\
RUN REPORT:\n{}",
        payload
    );
    let cancel = AtomicBool::new(false);
    let mut sess = AgySession::spawn(&bin, model)?;
    let raw_res = sess.ask(&prompt, &prompt, &cancel);
    sess.close();
    let raw_text = raw_res?;
    parse_reflection_json(&raw_text)
}

// ── Public Entry Point (called from `mod.rs::run_decide_worker`) ─────────────

pub struct CoachResult {
    pub advice: AdviceSnap,
    pub note: Option<String>,
}

pub fn maybe_review_decision(
    orig: AdviceSnap,
    state: &J,
    turn: i64,
    scen_id: i64,
    cfg: &SweepyConfig,
    cancel: &Arc<AtomicBool>,
    local_ev: Option<&crate::sweepy::local_ev::LocalDecision>,
) -> CoachResult {
    let coach = &cfg.strategy_coach;
    if !coach.enabled {
        set_runtime_status("off", "Disabled", None);
        return CoachResult {
            advice: orig,
            note: None,
        };
    }

    let pyr = if scen_id == 5 {
        parse_gm_pyramid(state)
    } else {
        None
    };

    // Tier 1: Deterministic GM guardrails (0ms, zero API cost)
    let tier1 = apply_tier1_rules(&orig, state, turn, scen_id, pyr.as_ref(), coach);
    if let Some((adv, reason)) = tier1.override_advice {
        bump_runtime_counter(true);
        set_runtime_status("ready", format!("T{turn} Rule override"), None);
        return CoachResult {
            advice: adv,
            note: Some(format!("Coach Rule OVERRIDE: {reason}")),
        };
    }

    let (anchor, turns_left) = next_red_anchor(turn);
    // Only hard-hold Red unconditionally for Senior T72 SWBC & T78 GM Final (Classic T48 is soft-hinted
    // so AGY + NN can weigh T48's +43st/+40sp race bonus against popping Red on a monster training board!).
    let hard_hold_red =
        tier1.hold_red_hint && anchor >= 72 && turns_left <= 4 && matches!(orig.action, AdviceAction::Wisdom);

    // Check gating & LLM pause state
    let (mut should_call, mut gate_reason) =
        should_invoke_llm(&orig, state, turn, scen_id, pyr.as_ref(), coach, tier1.hold_red_hint);
    // In Local EV mode, also wake AGY on close-EV ties (top-2 within 14 EV) from Classic onward
    // (respecting pacing_mode, user locks, and Rules-Only backend).
    let is_nn = local_ev
        .map(|d| d.engine_tag.starts_with("nn_ev"))
        .unwrap_or(false);
    let local_close = local_ev.map(|d| d.close_call).unwrap_or(false);
    if !should_call
        && local_close
        && coach.backend != "rules"
        && !orig.headline.contains("[SCHED]")
        && !orig.headline.contains("[LOCKED]")
        && turn >= 25
        && !(coach.pacing_mode == "post_summer1" && turn < 41)
    {
        should_call = true;
        gate_reason = if is_nn { "nn-close-call" } else { "local-ev-close-call" };
    }

    let llm_paused = get_runtime_status().llm_paused;
    if !should_call || llm_paused {
        if hard_hold_red {
            if let Some(ref p) = pyr {
                let fb = fallback_hold_red_move(&orig, state, p, turn, &coach.blueprint, cfg.burn_clocks);
                bump_runtime_counter(true);
                return CoachResult {
                    advice: fb,
                    note: Some(format!(
                        "Coach HARD HOLD: kept Red for T{anchor} ({} frag turns left)",
                        turns_left.saturating_sub(1)
                    )),
                };
            }
        }
        if !llm_paused {
            let base_lbl = if is_nn {
                "Trained NN"
            } else if local_ev.is_some() {
                "Local EV"
            } else {
                "Sweepy"
            };
            let msg = match gate_reason {
                "phase1-junior-fast-rl" => format!("T{turn} Phase 1 Fast {base_lbl} (Goddess T25+, Full T41+)"),
                "phase2-fast-rl" => format!("T{turn} Phase 2 Fast {base_lbl} (Full Coach T41+)"),
                "fast-early-phase" => format!("T{turn} Fast {base_lbl} (Coach T41+)"),
                _ => format!("T{turn} {base_lbl} OK ({gate_reason})"),
            };
            set_runtime_status("ready", msg, None);
        }
        return CoachResult {
            advice: orig,
            note: None,
        };
    }

    if cancel.load(Ordering::Relaxed) {
        return CoachResult {
            advice: orig,
            note: None,
        };
    }

    let (mut ctx_json, legal) =
        build_turn_context_json(&orig, state, turn, scen_id, pyr.as_ref(), coach, tier1.hold_red_hint);
    if let Some(ld) = local_ev {
        if !ld.candidates.is_empty() {
            if let Some(obj) = ctx_json.as_object_mut() {
                let ranked: Vec<J> = ld
                    .candidates
                    .iter()
                    .map(|c| {
                        json!({
                            "decision": c.key,
                            "score": (c.ev * 10.0).round() / 10.0,
                            "detail": c.summary,
                        })
                    })
                    .collect();
                if ld.engine_tag.starts_with("nn_ev") {
                    obj.insert("nn_policy_ranking".into(), json!(ranked));
                    obj.insert("baseline_engine".into(), json!(ld.engine_tag));
                    if let Some(v) = ld.projected_value {
                        obj.insert(
                            "nn_projected_value_v".into(),
                            json!(((v as f64) * 100.0).round() / 100.0),
                        );
                    }
                } else {
                    obj.insert("local_ev_ranking".into(), json!(ranked));
                    obj.insert("baseline_engine".into(), json!("local_ev_heuristic"));
                }
            }
        }
    }
    let t0 = Instant::now();

    let (reply_res, src_tag): (Result<CoachJsonReply, (Option<u16>, String)>, &str) =
        if coach.backend == "agy" {
            set_runtime_status("working", format!("Asking AGY ({})...", coach.model), None);
            (
                call_agy_cli(&coach.model, &ctx_json, cancel).map_err(|e| (None, e)),
                "AGY",
            )
        } else {
            let Some(api_key) = resolve_gemini_api_key(coach) else {
                set_runtime_status(
                    "error",
                    "No Gemini API key (set GEMINI_API_KEY env or paste key)",
                    None,
                );
                if hard_hold_red {
                    if let Some(ref p) = pyr {
                        let fb = fallback_hold_red_move(&orig, state, p, turn, &coach.blueprint, cfg.burn_clocks);
                        bump_runtime_counter(true);
                        return CoachResult {
                            advice: fb,
                            note: Some(format!("Coach HARD HOLD (no Gemini key): kept Red for T{anchor}")),
                        };
                    }
                }
                return CoachResult {
                    advice: orig,
                    note: Some("Coach skipped: no GEMINI_API_KEY".into()),
                };
            };
            set_runtime_status("working", format!("Asking Gemini ({})...", coach.model), None);
            (
                call_gemini_rest(&api_key, &coach.model, &ctx_json, &legal),
                "Gemini",
            )
        };

    if cancel.load(Ordering::Relaxed) {
        return CoachResult {
            advice: orig,
            note: None,
        };
    }

    let lat_ms = t0.elapsed().as_millis();
    match reply_res {
        Ok(reply) => {
            // Even if LLM says follow_sweepy when hard_hold_red is true, NEVER pop Red with <=4 turns left!
            if hard_hold_red && matches!(reply.decision.as_str(), "follow_sweepy" | "wisdom") {
                if let Some(ref p) = pyr {
                    let fb = fallback_hold_red_move(&orig, state, p, turn, &coach.blueprint, cfg.burn_clocks);
                    bump_runtime_counter(true);
                    set_runtime_status("ready", format!("T{turn} Hard-Hold Red ({lat_ms}ms)"), None);
                    return CoachResult {
                        advice: fb,
                        note: Some(format!("Coach HARD HOLD: prevented early Red pop on T{turn}")),
                    };
                }
            }
            let (final_adv, did_override, log_note) = apply_validated_reply(
                orig,
                &reply,
                &legal,
                state,
                turn,
                pyr.as_ref(),
                cfg.burn_clocks,
                src_tag,
            );
            bump_runtime_counter(did_override);
            let st_txt = if did_override {
                format!("T{turn} {src_tag} override ({lat_ms}ms)")
            } else {
                format!("T{turn} {src_tag} OK ({lat_ms}ms)")
            };
            set_runtime_status("ready", st_txt, Some(false));
            CoachResult {
                advice: final_adv,
                note: Some(log_note),
            }
        }
        Err((status_opt, err_msg)) => {
            let low = err_msg.to_ascii_lowercase();
            let is_exhausted = matches!(status_opt, Some(401 | 402 | 403))
                || low.contains("credits are depleted")
                || low.contains("quota")
                || low.contains("not authenticated");
            if is_exhausted {
                let short = if status_opt == Some(402) || low.contains("credits are depleted") {
                    "Gemini 402: Credits depleted (switch to AGY CLI or add credits)".to_string()
                } else {
                    format!("{src_tag} paused: {}", err_msg.chars().take(72).collect::<String>())
                };
                set_runtime_status("exhausted", short.clone(), Some(true));
                if hard_hold_red {
                    if let Some(ref p) = pyr {
                        let fb = fallback_hold_red_move(&orig, state, p, turn, &coach.blueprint, cfg.burn_clocks);
                        bump_runtime_counter(true);
                        return CoachResult {
                            advice: fb,
                            note: Some(format!("{short} | Hard-Held Red for T{anchor}")),
                        };
                    }
                }
                return CoachResult {
                    advice: orig,
                    note: Some(short),
                };
            }
            let short_err: String = err_msg.chars().take(75).collect();
            set_runtime_status("error", format!("{src_tag} err: {short_err}"), None);
            if hard_hold_red {
                if let Some(ref p) = pyr {
                    let fb = fallback_hold_red_move(&orig, state, p, turn, &coach.blueprint, cfg.burn_clocks);
                    bump_runtime_counter(true);
                    return CoachResult {
                        advice: fb,
                        note: Some(format!("{src_tag} err ({short_err}) | Hard-Held Red for T{anchor}")),
                    };
                }
            }
            CoachResult {
                advice: orig,
                note: Some(format!("{src_tag} fallback to Sweepy: {short_err}")),
            }
        }
    }
}

// ── Compact Board Audit Log Line (for Post-Run Analysis in trackside-native.log) ──

/// Format a compact 1-line full-board snapshot for post-run analysis:
/// stats, energy/mood, GM pyramid + Goddess levels + Ancestors Passion/dates,
/// all 5 facilities (+stat/+sp/energy/fail%/partners/shard/Anc), and top available voluntary races.
pub fn format_board_audit_line(state: &J, turn: i64, scen_id: i64) -> Option<String> {
    use std::fmt::Write as _;

    let chara = state.get("chara_info")?;
    let vital = j_i64(chara.get("vital"));
    let max_vital = j_i64(chara.get("max_vital")).max(100);
    let mood = j_i64(chara.get("motivation"));
    let sp = j_i64(chara.get("skill_point"));
    let cur = current_stats_arr(state);
    let pyr = if scen_id == 5 { parse_gm_pyramid(state) } else { None };
    let empty_shards = BTreeMap::new();
    let shards = pyr.as_ref().map(|p| &p.command_shards).unwrap_or(&empty_shards);
    let facs = extract_facility_table(state, shards);
    if facs.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(320);
    let _ = write!(out, "[sweepy-board] T{turn} HP:{vital}/{max_vital} M:{mood}");
    let bad_conds = extract_bad_conditions(state);
    if !bad_conds.is_empty() {
        out.push_str(" Cond:");
        for (i, c) in bad_conds.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(c);
        }
    }
    let _ = write!(
        out,
        " SP:{sp} | Stats:{}/{}/{}/{}/{}",
        cur[0], cur[1], cur[2], cur[3], cur[4]
    );

    if let Some(ref p) = pyr {
        let anc = detect_ancestors_state(state);
        let ready = p.ready_burst.as_deref().unwrap_or("-");
        let act = p.active_goddess.as_deref().unwrap_or("-");
        let pas = if anc.passion_active { "Pas:ON" } else { "Pas:off" };
        let _ = write!(
            out,
            " | GM:R{}/B{}/Y{} {}/8 rdy={ready} act={act} {pas}",
            p.levels[0], p.levels[1], p.levels[2], p.bottom_count
        );
        if let Some(d) = anc.dates_remaining {
            let _ = write!(out, " D:{d}");
        }
    }

    const LABELS: [&str; 5] = ["SPD", "STA", "POW", "GUT", "WIT"];
    out.push_str(" |");
    for f in &facs {
        let dis = if !f.enabled { "OFF " } else { "" };
        let _ = write!(
            out,
            " {}:{dis}+{}st/{:+}sp/{:+}e/{}%({}p",
            LABELS[f.facility_idx], f.total_stat, f.sp, f.energy, f.fail_pct, f.partners
        );
        if let Some(ref sh) = f.shard {
            let c = sh.color.chars().next().unwrap_or('?');
            if sh.double {
                let _ = write!(out, ",2x{c}");
            } else {
                let _ = write!(out, ",{c}");
            }
        }
        if f.has_ancestors {
            out.push_str(",Anc");
        }
        out.push(')');
    }

    if let Some(ref p) = pyr {
        let fmt_sh = |sh: &ShardInfo| {
            let c = sh.color.chars().next().unwrap_or('?');
            if sh.double { format!("2x{c}") } else { format!("{c}") }
        };
        let is_sum = matches!(turn, 37..=40 | 61..=64);
        let rst = if is_sum {
            p.command_shards
                .get(&304)
                .or_else(|| p.command_shards.get(&901))
                .or_else(|| p.command_shards.get(&301))
                .or_else(|| p.command_shards.get(&701))
        } else {
            p.command_shards.get(&701)
        };
        let out_sh = if is_sum {
            None
        } else {
            p.command_shards
                .get(&390)
                .or_else(|| p.command_shards.get(&301))
                .or_else(|| p.command_shards.get(&302))
                .or_else(|| p.command_shards.get(&303))
        };
        let rac = p.command_shards.get(&401);
        if rst.is_some() || out_sh.is_some() || rac.is_some() {
            out.push_str(" |");
            if let Some(s) = rst {
                let _ = write!(out, " Rst:{}", fmt_sh(s));
            }
            if let Some(s) = out_sh {
                let _ = write!(out, " Out:{}", fmt_sh(s));
            }
            if let Some(s) = rac {
                let _ = write!(out, " Rac:{}", fmt_sh(s));
            }
        }
    }

    let races = available_voluntary_races(state, turn);
    if !races.is_empty() {
        out.push_str(" | Races:");
        for (i, r) in races.iter().take(2).enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{} {}({})", r.grade, r.name, r.program_id);
        }
    }

    Some(out)
}

// ── Run Pace Checkpoints (T24 Junior End, T37 Summer 1, T48 Classic End, T72 Senior End) ──

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PaceCheckpoint {
    pub checkpoint_turn: i64,
    pub label: String,
    pub verdict: String,  // "ahead" | "on_track" | "behind" | "restart"
    pub headline: String, // e.g. "ON TRACK" | "RESTART RECOMMENDED!"
    pub detail: String,
    pub effective_gap: i64,
}

/// Evaluate career stat pace at T24 (End of Junior), T37 (Start of First Summer),
/// T48 (End of Classic), T61 (Start of Second Summer: 1200/800/800+/x/800), and T72 (End of Senior),
/// giving compensating credit when other stats are ahead of benchmark.
pub fn evaluate_run_pace(
    turn: i64,
    stats: [(i64, i64); 5],
    blueprint: &CareerBlueprint,
) -> Option<PaceCheckpoint> {
    if turn < 24 {
        return None;
    }
    let cur_spd = stats[0].0;
    let cur_sta = stats[1].0;
    let cur_pow = stats[2].0;
    let cur_gut = stats[3].0;
    let cur_wit = stats[4].0;

    // Optional explicit Power anchor (used at T61 Summer 2: 1200/800/800+/x/800 and T72)
    let (cp_turn, label, tgt_spd, tgt_sta, tgt_pow_opt, tgt_wit, base_other) = if turn < 37 {
        (24, "End of Junior (T24)", 380, 280, None, 280, 520)
    } else if turn < 48 {
        (37, "Start of Summer 1 (T37)", 600, 400, None, 400, 700)
    } else if turn < 61 {
        (48, "End of Classic (T48)", 900, 600, None, 600, 1050)
    } else if turn < 72 {
        (61, "Start of Summer 2 (T61)", 1200, 800, Some(800), 800, 550)
    } else {
        let s = (blueprint.target_stats[0] * 92) / 100;
        let st = (blueprint.target_stats[1] * 92) / 100;
        let p = (blueprint.target_stats[2] * 90) / 100;
        let w = (blueprint.target_stats[4] * 92) / 100;
        let g = (blueprint.target_stats[3] * 85) / 100;
        (72, "End of Senior (T72)", s, st, Some(p), w, g)
    };

    let d_spd = cur_spd - tgt_spd;
    let d_sta = cur_sta - tgt_sta;
    let d_wit = cur_wit - tgt_wit;

    let (raw_deficit, surplus, other_delta, worst_anchor_name, worst_anchor_gap, detail_core) =
        if let Some(tgt_pow) = tgt_pow_opt {
            let d_pow = cur_pow - tgt_pow;
            let d_gut = cur_gut - base_other;
            let def = (-d_spd).max(0) + (-d_sta).max(0) + (-d_pow).max(0) + (-d_wit).max(0);
            let sur = d_spd.max(0) + d_sta.max(0) + d_pow.max(0) + d_wit.max(0) + d_gut.max(0);
            let anchors = [
                ("SPD", -d_spd),
                ("STA", -d_sta),
                ("POW", -d_pow),
                ("WIT", -d_wit),
            ];
            let (wn, wg) = anchors.into_iter().max_by_key(|(_, g)| *g).unwrap_or(("", 0));
            let core = format!(
                "Spd {cur_spd}/{tgt_spd} · Sta {cur_sta}/{tgt_sta} · Pow {cur_pow}/{tgt_pow} · Wit {cur_wit}/{tgt_wit}"
            );
            (def, sur, d_gut, wn, wg, core)
        } else {
            let d_pg = (cur_pow + cur_gut) - base_other;
            let def = (-d_spd).max(0) + (-d_sta).max(0) + (-d_wit).max(0);
            let sur = d_spd.max(0) + d_sta.max(0) + d_wit.max(0) + d_pg.max(0);
            let anchors = [("SPD", -d_spd), ("STA", -d_sta), ("WIT", -d_wit)];
            let (wn, wg) = anchors.into_iter().max_by_key(|(_, g)| *g).unwrap_or(("", 0));
            let core = format!(
                "Spd {cur_spd}/{tgt_spd} · Sta {cur_sta}/{tgt_sta} · Wit {cur_wit}/{tgt_wit}"
            );
            (def, sur, d_pg, wn, wg, core)
        };

    // 65% compensating credit from ahead stats so strong Power/Guts/other stats can make up a gap
    let effective_gap = raw_deficit - (surplus * 65 / 100);

    let (verdict, headline) = if cp_turn >= 72 {
        // Turn 72 is right before Finals — report a Final Pace Summary, never "RESTART RECOMMENDED"
        if effective_gap <= 40 && worst_anchor_gap < 220 {
            ("ahead", format!("FINAL PACE STRONG ({label})"))
        } else if effective_gap <= 220 {
            ("on_track", format!("FINAL PACE SOLID ({label})"))
        } else {
            ("behind", format!("FINAL PACE · {worst_anchor_name} -{worst_anchor_gap} ({label})"))
        }
    } else if effective_gap <= 0 {
        if worst_anchor_gap >= 180 {
            ("behind", format!("LAGGING {worst_anchor_name} -{worst_anchor_gap} ({label})"))
        } else {
            ("ahead", format!("PACE AHEAD ({label})"))
        }
    } else if effective_gap <= 90 {
        if worst_anchor_gap >= 180 {
            ("behind", format!("ON TRACK · {worst_anchor_name} -{worst_anchor_gap} ({label})"))
        } else {
            ("on_track", format!("ON TRACK ({label})"))
        }
    } else if effective_gap <= 200 && !(cur_spd < tgt_spd - 180 && effective_gap > 140) {
        ("behind", format!("SLIGHTLY BEHIND ({label})"))
    } else {
        ("restart", format!("RESTART RECOMMENDED ({label})"))
    };

    let comp_note = if surplus > 0 && raw_deficit > 0 {
        format!(" | Comp +{surplus} other")
    } else if other_delta != 0 {
        let lbl = if tgt_pow_opt.is_some() { "Gut" } else { "Pow+Gut" };
        format!(" | {lbl} {other_delta:+}")
    } else {
        String::new()
    };
    let detail = format!("{detail_core}{comp_note}");

    Some(PaceCheckpoint {
        checkpoint_turn: cp_turn,
        label: label.to_string(),
        verdict: verdict.to_string(),
        headline,
        detail,
        effective_gap,
    })
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gm_state(turn: i64, vital: i64, ready_red: bool) -> J {
        let spirit_arr = if ready_red {
            json!([
                {"spirit_num": 1, "spirit_id": 1},
                {"spirit_num": 2, "spirit_id": 2},
                {"spirit_num": 3, "spirit_id": 3},
                {"spirit_num": 4, "spirit_id": 4},
                {"spirit_num": 5, "spirit_id": 1},
                {"spirit_num": 6, "spirit_id": 2},
                {"spirit_num": 7, "spirit_id": 9},
                {"spirit_num": 8, "spirit_id": 17},
                {"spirit_num": 15, "spirit_id": 9040}
            ])
        } else {
            json!([
                {"spirit_num": 1, "spirit_id": 9},
                {"spirit_num": 2, "spirit_id": 10}
            ])
        };
        json!({
            "chara_info": {
                "card_id": 106701,
                "scenario_id": 5,
                "turn": turn,
                "vital": vital,
                "max_vital": 100,
                "motivation": 5,
                "skill_point": 500,
                "fans": 80000,
                "speed": 1380, "max_speed": 1500,
                "stamina": 720, "max_stamina": 1400,
                "power": 980, "max_power": 1500,
                "guts": 620, "max_guts": 1300,
                "wiz": 910, "max_wiz": 1300,
                "proper_ground_turf": 7,
                "proper_distance_long": 8,
                "support_card_array": [{"position": 6, "support_card_id": 30137}],
                "chara_effect_id_array": [102]
            },
            "home_info": {
                "command_info_array": [
                    {
                        "command_id": 101, "is_enable": 1, "failure_rate": 0,
                        "training_partner_array": [1, 2],
                        "params_inc_dec_info_array": [
                            {"target_type": 1, "value": 30},
                            {"target_type": 3, "value": 12},
                            {"target_type": 30, "value": 15},
                            {"target_type": 10, "value": -20}
                        ]
                    },
                    {
                        "command_id": 105, "is_enable": 1, "failure_rate": 5,
                        "training_partner_array": [3, 6],
                        "params_inc_dec_info_array": [
                            {"target_type": 2, "value": 45},
                            {"target_type": 4, "value": 18},
                            {"target_type": 30, "value": 20},
                            {"target_type": 10, "value": -22}
                        ]
                    },
                    {
                        "command_id": 106, "is_enable": 1, "failure_rate": 0,
                        "training_partner_array": [4],
                        "params_inc_dec_info_array": [
                            {"target_type": 5, "value": 22},
                            {"target_type": 30, "value": 10},
                            {"target_type": 10, "value": 5}
                        ]
                    }
                ]
            },
            "venus_data_set": {
                "venus_chara_info_array": [
                    {"chara_id": 9040, "venus_level": 2},
                    {"chara_id": 9041, "venus_level": 2},
                    {"chara_id": 9042, "venus_level": 2}
                ],
                "venus_spirit_active_effect_info_array": [],
                "spirit_info_array": spirit_arr,
                "venus_spirit_command_info_array": [
                    {"command_id": 101, "spirit_id": 9, "is_boost": 0},
                    {"command_id": 105, "spirit_id": 2, "is_boost": 1}
                ]
            }
        })
    }

    #[test]
    fn parses_gm_pyramid_and_command_shards() {
        let st = sample_gm_state(48, 60, true);
        let pyr = parse_gm_pyramid(&st).expect("pyramid");
        assert_eq!(pyr.levels, [2, 2, 2]);
        assert_eq!(pyr.bottom_count, 8);
        assert_eq!(pyr.ready_burst.as_deref(), Some("Red"));
        assert!(pyr.red_locked);
        assert_eq!(pyr.command_shards.get(&105).map(|s| (s.color.as_str(), s.double)), Some(("Red", true)));
        assert_eq!(pyr.command_shards.get(&101).map(|s| s.color.as_str()), Some("Blue"));

        let facs = extract_facility_table(&st, &pyr.command_shards);
        let sta = facs.iter().find(|f| f.facility == "stamina").expect("sta");
        assert!(sta.has_ancestors);
        assert_eq!(sta.gains[1], 45);
        assert_eq!(sta.sp, 20);
    }

    #[test]
    fn tier1_pops_red_before_t48_and_holds_red_at_t46() {
        let mut cfg = StrategyCoachConfig::default();
        cfg.enabled = true;
        cfg.tier1_rules = true;

        // T48 with ready Red + Sweepy picking Training -> Tier 1 MUST override to Wisdom!
        let st48 = sample_gm_state(48, 60, true);
        let pyr48 = parse_gm_pyramid(&st48);
        let sw_train = AdviceSnap {
            category: "training".into(),
            headline: "TRAIN SPEED".into(),
            action: AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            },
            ..Default::default()
        };
        let t1_48 = apply_tier1_rules(&sw_train, &st48, 48, 5, pyr48.as_ref(), &cfg);
        let (adv48, _) = t1_48.override_advice.expect("must pop Red on T48");
        assert_eq!(adv48.action, AdviceAction::Wisdom);

        // T46 with ready Red + Sweepy picking Wisdom -> Tier 1 flags hold_red_hint and fallback chooses Stamina!
        let st46 = sample_gm_state(46, 60, true);
        let pyr46 = parse_gm_pyramid(&st46).unwrap();
        let sw_wis = AdviceSnap {
            category: "wisdom".into(),
            headline: "ACTIVATE DARLEY ARABIAN".into(),
            action: AdviceAction::Wisdom,
            ..Default::default()
        };
        let t1_46 = apply_tier1_rules(&sw_wis, &st46, 46, 5, Some(&pyr46), &cfg);
        assert!(t1_46.hold_red_hint);
        let fb = fallback_hold_red_move(&sw_wis, &st46, &pyr46, 46, &cfg.blueprint, false);
        assert!(matches!(fb.action, AdviceAction::Training { facility_idx: 1, .. }));
    }

    #[test]
    fn parses_json_reply_and_validates_legality() {
        let raw = "```json\n{\"decision\": \"train_stamina\", \"choice_slot\": 0, \"reason\": \"Stamina 480 below Long S target\"}\n```";
        let rep = parse_coach_json_text(raw).expect("parse");
        assert_eq!(rep.decision, "train_stamina");

        let st = sample_gm_state(42, 70, false);
        let pyr = parse_gm_pyramid(&st);
        let cfg = StrategyCoachConfig::default();
        let sw = AdviceSnap {
            category: "training".into(),
            headline: "TRAIN SPEED".into(),
            action: AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            },
            ..Default::default()
        };
        let (_ctx, legal) = build_turn_context_json(&sw, &st, 42, 5, pyr.as_ref(), &cfg, false);
        assert!(legal.contains(&"train_stamina".to_string()));
        assert!(!legal.contains(&"wisdom".to_string()));

        // Valid override applies cleanly
        let (out, changed, _) =
            apply_validated_reply(sw.clone(), &rep, &legal, &st, 42, pyr.as_ref(), false, "Gemini");
        assert!(changed);
        assert!(matches!(out.action, AdviceAction::Training { facility_idx: 1, .. }));
        assert!(out.headline.contains("[COACH]"));

        // Illegal override (wisdom when not ready) safely falls back to Sweepy!
        let illegal_rep = CoachJsonReply {
            decision: "wisdom".into(),
            choice_slot: 0,
            program_id: 0,
            reason: "Hallucinated wisdom".into(),
        };
        let (fb, changed2, _) =
            apply_validated_reply(sw.clone(), &illegal_rep, &legal, &st, 42, pyr.as_ref(), false, "Gemini");
        assert!(!changed2);
        assert_eq!(fb.action, sw.action);
    }

    #[test]
    fn smart_gating_respects_user_locks_and_triggers_on_blueprint_steering() {
        let mut cfg = StrategyCoachConfig::default();
        cfg.enabled = true;
        cfg.gate_mode = "smart".into();
        assert_eq!(cfg.pacing_mode, "three_phase");

        let sw = AdviceSnap {
            category: "training".into(),
            headline: "TRAIN SPEED".into(),
            action: AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            },
            ..Default::default()
        };

        // Phase 1 (Junior T18): pure fast Sweepy RL (0 LLM calls)
        let st18 = sample_gm_state(18, 60, false);
        let pyr18 = parse_gm_pyramid(&st18);
        let (f18, r18) = should_invoke_llm(&sw, &st18, 18, 5, pyr18.as_ref(), &cfg, false);
        assert!(!f18);
        assert_eq!(r18, "phase1-junior-fast-rl");

        // Phase 2 (Classic T30, bottom_count=2 so Slot 3 is NOT Slot 1/5, vital=80): fast RL skip!
        let st30 = sample_gm_state(30, 80, false);
        let pyr30 = parse_gm_pyramid(&st30);
        let (f30, r30) = should_invoke_llm(&sw, &st30, 30, 5, pyr30.as_ref(), &cfg, false);
        assert!(!f30);
        assert_eq!(r30, "phase2-fast-rl");

        // Phase 2 (Classic T28, Slot 1 open 0/8 with Blue behind 3/5/3 target): fires!
        let mut st28 = sample_gm_state(28, 80, false);
        st28["venus_data_set"]["spirit_info_array"] = json!([]);
        let pyr28 = parse_gm_pyramid(&st28);
        let (f28, r28) = should_invoke_llm(&sw, &st28, 28, 5, pyr28.as_ref(), &cfg, false);
        assert!(f28);
        assert_eq!(r28, "phase2-goddess-slot");

        // Phase 2 (Pre-Summer T36, vital=55, Sweepy draining energy on Speed): fires!
        let st36 = sample_gm_state(36, 55, false);
        let pyr36 = parse_gm_pyramid(&st36);
        let (f36, r36) = should_invoke_llm(&sw, &st36, 36, 5, pyr36.as_ref(), &cfg, false);
        assert!(f36);
        assert_eq!(r36, "phase2-presummer-energy");

        // Phase 2 (First Summer T38, Sweepy picks Speed near cap while Stamina Lv5 has +63 stat+SP): fires!
        let st38 = sample_gm_state(38, 80, false);
        let pyr38 = parse_gm_pyramid(&st38);
        let (f38, r38) = should_invoke_llm(&sw, &st38, 38, 5, pyr38.as_ref(), &cfg, false);
        assert!(f38);
        assert_eq!(r38, "phase2-summer1-lv5");

        // Phase 3 (Post-First-Summer T42): full smart gate fires blueprint steering!
        let st = sample_gm_state(42, 80, false);
        let pyr = parse_gm_pyramid(&st);
        let (fire, reason) = should_invoke_llm(&sw, &st, 42, 5, pyr.as_ref(), &cfg, false);
        assert!(fire);
        assert_eq!(reason, "blueprint-stat-steering");

        // Forced schedule race [SCHED] is never overridden by Coach
        let sched = AdviceSnap {
            category: "race".into(),
            headline: "ENTER RACE: Japan Cup [SCHED]".into(),
            action: AdviceAction::Race {
                phase: "entry".into(),
                program_id: 80,
                race_name: "Japan Cup".into(),
                running_style: 0,
                mandatory: false,
                clock_limit: 18,
            },
            ..Default::default()
        };
        let (fire2, _) = should_invoke_llm(&sched, &st, 46, 5, pyr.as_ref(), &cfg, false);
        assert!(!fire2);
    }

    #[test]
    fn parses_natural_language_goal_prompts_and_loads_satono_career_goals() {
        let mut bp = CareerBlueprint::default();
        apply_goal_prompt(
            &mut bp,
            "satono diamond 1500/1200/1200/1000/1200 3/5/3+ Long S red burst T48/T72",
        );
        assert_eq!(bp.target_stats, [1500, 1200, 1200, 1000, 1200]);
        assert_eq!(bp.target_goddess_levels, [3, 5, 3]);
        assert_eq!(bp.target_distance, "Long S");
        assert!(bp.prefer_red_anchors);

        // Named stat style + range (800-1000+ guts)
        let mut bp2 = CareerBlueprint::default();
        apply_goal_prompt(
            &mut bp2,
            "CM24 Long S ace: 1500~ spd, 1200 stam, 1200+ pwr, 800-1000+ guts, 1200 wit, 4/4/3 goddesses",
        );
        assert_eq!(bp2.target_stats, [1500, 1200, 1200, 1000, 1200]);
        assert_eq!(bp2.target_goddess_levels, [4, 4, 3]);

        // Auto-loaded Satono Diamond (card_id 106701 -> chara 1067) career goals
        let goals = catalog().career_goals_for_card(106701);
        assert_eq!(goals.len(), 10);
        assert!(goals.iter().any(|g| g.turn == 44)); // Kikuka Sho
        assert!(goals.iter().any(|g| g.turn == 72)); // Arima Kinen
    }

    #[test]
    fn voluntary_race_override_picks_top_matching_graded_race_over_empty_wit() {
        // Turn 47 (Classic Early Dec): Satono Diamond (Turf A, Long S, Dirt G) holding ready Red for T48!
        let mut st47 = sample_gm_state(47, 50, true);
        st47["chara_info"]["proper_ground_turf"] = json!(7);
        st47["chara_info"]["proper_ground_dirt"] = json!(1);
        st47["chara_info"]["proper_distance_middle"] = json!(7);
        st47["chara_info"]["proper_distance_long"] = json!(8);
        let pyr47 = parse_gm_pyramid(&st47);
        let cfg = StrategyCoachConfig::default();

        let empty_wit = AdviceSnap {
            category: "training".into(),
            headline: "TRAIN WIT".into(),
            action: AdviceAction::Training {
                facility_idx: 4,
                command_id: 106,
                is_summer: false,
            },
            ..Default::default()
        };
        let (ctx, legal) =
            build_turn_context_json(&empty_wit, &st47, 47, 5, pyr47.as_ref(), &cfg, false);
        assert!(legal.contains(&"race".to_string()));
        let races = ctx["available_races"].as_array().expect("available_races");
        assert!(!races.is_empty());
        // Champions Cup (Dirt G1) must be excluded; top matching race is G2 Stayers Stakes (pid=91, 3600m Turf)
        assert_eq!(races[0]["program_id"], json!(91));
        assert_eq!(races[0]["grade"], json!("G2"));

        // Model returns "race" with program_id=0 -> auto-picks top matching graded race (pid=91)
        let rep = CoachJsonReply {
            decision: "race".into(),
            choice_slot: 0,
            program_id: 0,
            reason: "Dead Wit click while holding Red — run G2 Stayers Stakes for SP/fans".into(),
        };
        let (out, changed, _) =
            apply_validated_reply(empty_wit, &rep, &legal, &st47, 47, pyr47.as_ref(), false, "AGY");
        assert!(changed);
        assert!(matches!(
            out.action,
            AdviceAction::Race {
                program_id: 91,
                mandatory: false,
                ..
            }
        ));
    }

    #[test]
    fn mandatory_race_board_forbids_outing_and_saves_final_ancestors_date() {
        // 1) T67 (Kyoto Daishoten mandatory race): all facilities disabled while Sweepy tries to pop Red Wisdom
        let mut st67 = sample_gm_state(67, 65, true);
        for cmd in st67["home_info"]["command_info_array"].as_array_mut().unwrap() {
            cmd["is_enable"] = json!(0);
        }
        let pyr67 = parse_gm_pyramid(&st67).unwrap();
        let cfg = StrategyCoachConfig::default();
        let sw_wis = AdviceSnap {
            category: "wisdom".into(),
            headline: "ACTIVATE GODDESS WISDOM".into(),
            action: AdviceAction::Wisdom,
            ..Default::default()
        };
        let (_ctx, legal) =
            build_turn_context_json(&sw_wis, &st67, 67, 5, Some(&pyr67), &cfg, true);
        assert!(legal.contains(&"race".to_string()));
        assert!(!legal.contains(&"outing_pal".to_string()));
        assert!(!legal.contains(&"rest".to_string()));

        // Fallback Hold-Red on mandatory race turn MUST enter Kyoto Daishoten (mandatory: true), NEVER Rest/Outing!
        let fb = fallback_hold_red_move(&sw_wis, &st67, &pyr67, 67, &cfg.blueprint, false);
        assert!(matches!(
            fb.action,
            AdviceAction::Race {
                mandatory: true,
                program_id,
                ..
            } if program_id > 0
        ));

        // 2) T65 (7 turns before T72): do NOT trigger hold_red_hint early!
        let st65 = sample_gm_state(65, 65, true);
        let pyr65 = parse_gm_pyramid(&st65);
        let t1_65 = apply_tier1_rules(&sw_wis, &st65, 65, 5, pyr65.as_ref(), &cfg);
        assert!(!t1_65.hold_red_hint);

        // 3) Final Ancestors Date (#5) detection on T60: 3 indiv dates + 1 group date done -> 1 remaining!
        let mut st60 = sample_gm_state(60, 50, false);
        st60["chara_info"]["evaluation_info_array"] = json!([{
            "target_id": 6,
            "training_partner_id": 6,
            "is_outing": 1,
            "story_step": 1,
            "group_outing_info_array": [
                {"chara_id": 9040, "story_step": 1},
                {"chara_id": 9041, "story_step": 1},
                {"chara_id": 9042, "story_step": 1}
            ]
        }]);
        let anc = detect_ancestors_state(&st60);
        assert_eq!(anc.dates_remaining, Some(1));
        let sw_pal = AdviceSnap {
            category: "outing".into(),
            headline: "PAL / GROUP OUTING".into(),
            action: AdviceAction::Outing {
                is_pal: true,
                select_id: 9040,
                is_summer: false,
            },
            ..Default::default()
        };
        let pyr60 = parse_gm_pyramid(&st60);
        let (fire60, reason60) =
            should_invoke_llm(&sw_pal, &st60, 60, 5, pyr60.as_ref(), &cfg, false);
        assert!(fire60);
        assert_eq!(reason60, "save-final-ancestors-date");
    }

    #[test]
    fn run_pace_checkpoints_flag_restarts_and_credit_compensating_stats() {
        let bp = CareerBlueprint::default();

        // T37 Start of Summer 1: hits 600/400/400 -> ahead/on_track
        let ok37 = evaluate_run_pace(
            37,
            [(610, 1500), (410, 1400), (420, 1500), (300, 1300), (400, 1300)],
            &bp,
        )
        .unwrap();
        assert_eq!(ok37.checkpoint_turn, 37);
        assert_eq!(ok37.verdict, "ahead");

        // T37 behind on Stamina (-100) BUT +220 ahead in Power+Guts -> compensated to on_track!
        let comp37 = evaluate_run_pace(
            37,
            [(600, 1500), (300, 1400), (620, 1500), (300, 1300), (400, 1300)],
            &bp,
        )
        .unwrap();
        assert!(matches!(comp37.verdict.as_str(), "ahead" | "on_track"));

        // T37 way behind across the board -> RESTART RECOMMENDED
        let bad37 = evaluate_run_pace(
            37,
            [(430, 1500), (280, 1400), (340, 1500), (220, 1300), (290, 1300)],
            &bp,
        )
        .unwrap();
        assert_eq!(bad37.verdict, "restart");

        // T48 End of Classic: 900/600/600 target check
        let ok48 = evaluate_run_pace(
            48,
            [(910, 1500), (610, 1400), (650, 1500), (420, 1300), (600, 1300)],
            &bp,
        )
        .unwrap();
        assert_eq!(ok48.checkpoint_turn, 48);
        assert_eq!(ok48.verdict, "ahead");

        // T61 Start of Summer 2: 1200/800/800+/x/800 target check
        let ok61 = evaluate_run_pace(
            61,
            [(1210, 1500), (810, 1400), (840, 1500), (560, 1300), (805, 1300)],
            &bp,
        )
        .unwrap();
        assert_eq!(ok61.checkpoint_turn, 61);
        assert_eq!(ok61.verdict, "ahead");
        assert!(ok61.detail.contains("Pow 840/800"));

        let bad61 = evaluate_run_pace(
            61,
            [(980, 1500), (650, 1400), (640, 1500), (500, 1300), (620, 1300)],
            &bp,
        )
        .unwrap();
        assert_eq!(bad61.checkpoint_turn, 61);
        assert_eq!(bad61.verdict, "restart");

        // T61 with huge Sta/Pow surplus BUT Wit 583/800 (-217) -> warns LAGGING WIT instead of false PACE AHEAD!
        let wit_lag61 = evaluate_run_pace(
            61,
            [(1228, 1500), (1057, 1400), (950, 1500), (600, 1300), (583, 1300)],
            &bp,
        )
        .unwrap();
        assert_eq!(wit_lag61.verdict, "behind");
        assert!(wit_lag61.headline.contains("WIT"));

        // T72 never prints "restart" — prints Final Pace summary!
        let fin72 = evaluate_run_pace(
            72,
            [(1307, 1500), (1309, 1400), (1144, 1500), (1004, 1300), (908, 1300)],
            &bp,
        )
        .unwrap();
        assert_ne!(fin72.verdict, "restart");
        assert!(fin72.headline.contains("FINAL PACE"));

        // T28 OP-only turn (Sumire Stakes) must NOT expose OP races in available_voluntary_races!
        let st28 = sample_gm_state(28, 70, false);
        assert!(available_voluntary_races(&st28, 28).is_empty());

        // Bad condition detection (Practice Poor = 6, Night Owl = 1; Fast Learner = 7 ignored)
        let st_poor = json!({
            "chara_info": {
                "turn": 43,
                "vital": 60,
                "max_vital": 100,
                "chara_effect_id_array": [6, 7, 102]
            }
        });
        assert_eq!(extract_bad_conditions(&st_poor), vec!["Practice Poor"]);
        let mut cfg_p2 = StrategyCoachConfig::default();
        cfg_p2.backend = "agy".into();
        cfg_p2.pacing_mode = "three_phase".into();
        let train_pick = AdviceSnap {
            action: AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            },
            ..Default::default()
        };
        let (wake_cond, why_cond) =
            should_invoke_llm(&train_pick, &st_poor, 32, 5, None, &cfg_p2, false);
        assert!(wake_cond && why_cond == "bad-condition-check");

        // Phase 2 (T25-T40) MUST wake coach when Sweepy wants to pop Wisdom so custom Goddess holds are respected!
        let wisdom_pick = AdviceSnap {
            action: AdviceAction::Wisdom,
            ..Default::default()
        };
        let st38 = sample_gm_state(38, 70, true);
        let pyr38 = parse_gm_pyramid(&st38);
        let (wake_w, why_w) =
            should_invoke_llm(&wisdom_pick, &st38, 38, 5, pyr38.as_ref(), &cfg_p2, false);
        assert!(wake_w && why_w == "phase2-goddess-burst-check");
    }

    #[test]
    fn reflection_json_parser_guards_against_inverted_braces() {
        // Previously `&trimmed[start..=end]` panicked when `}` appeared before `{`!
        assert!(parse_reflection_json("oops } no valid json {").is_err());
        assert!(parse_reflection_json("no braces at all").is_err());
        let ok = parse_reflection_json(
            "Here:\n```json\n{\"lessons\": [\"Hold Red for T72\"], \"nn_bug_flags\": [\"[policy] rest spam\"]}\n```",
        )
        .unwrap();
        assert_eq!(ok.lessons, vec!["Hold Red for T72"]);
        assert!(ok.has_bug_flags_key);
        assert_eq!(ok.nn_bug_flags, vec!["[policy] rest spam"]);
    }

    #[test]
    fn consecutive_races_bitmask_and_has_available_voluntary_race_match_baseline() {
        let st = json!({
            "race_history": [
                {"turn": 45, "program_id": 1001},
                {"turn": 46, "program_id": 1002},
                {"turn": 47, "program_id": 2001} // GM scenario race ignored
            ]
        });
        assert_eq!(consecutive_races_before(&st, 47), 2);
        assert_eq!(consecutive_races_before(&st, 48), 0);

        let st47 = sample_gm_state(47, 50, true);
        assert_eq!(
            has_available_voluntary_race(&st47, 47),
            !available_voluntary_races(&st47, 47).is_empty()
        );
        let st28 = sample_gm_state(28, 70, false);
        assert_eq!(
            has_available_voluntary_race(&st28, 28),
            !available_voluntary_races(&st28, 28).is_empty()
        );
    }

    #[test]
    fn apply_validated_reply_honors_emergency_c_aptitude_goal_race_override() {
        // Satono Diamond (card 106701, Turf A / Mile C / Med A / Long S) at T30 (Classic Mar Late):
        // all T30 graded races are Sprint/Mile (no B+ races!), and T31 Satsuki Sho requires 4500 fans
        // (`turns_left = 1 <= 4`) -> `evaluate_goal_race_urgency` falls back to C-aptitude Spring Stakes!
        let mut st30 = sample_gm_state(30, 70, false);
        st30["chara_info"]["fans"] = json!(2000);
        st30["chara_info"]["proper_ground_turf"] = json!(7);
        st30["chara_info"]["proper_distance_short"] = json!(1);
        st30["chara_info"]["proper_distance_mile"] = json!(5); // C aptitude
        st30["chara_info"]["proper_distance_middle"] = json!(7);
        st30["chara_info"]["proper_distance_long"] = json!(8);
        assert!(
            available_voluntary_races(&st30, 30).is_empty(),
            "T30 has no B+ graded races for Mile-C Satono"
        );
        let urg = evaluate_goal_race_urgency(&st30, 30)
            .expect("emergency C-aptitude goal race urgency on T30");
        let em_pid = urg.recommended_race.program_id;
        assert!(em_pid > 0);
        assert!(urg.must_race_now);

        let cfg = StrategyCoachConfig::default();
        let sw_train = AdviceSnap {
            category: "training".into(),
            headline: "TRAIN SPEED".into(),
            action: AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            },
            ..Default::default()
        };
        let (_ctx, legal) = build_turn_context_json(&sw_train, &st30, 30, 5, None, &cfg, false);
        assert!(legal.contains(&"race".to_string()));

        let rep = CoachJsonReply {
            decision: "race".into(),
            choice_slot: 0,
            program_id: em_pid,
            reason: "Emergency Mile-C race to clear Satsuki Sho 4500 fan gate".into(),
        };
        let (out, changed, _) =
            apply_validated_reply(sw_train, &rep, &legal, &st30, 30, None, false, "AGY");
        assert!(changed, "emergency goal-saving race override must be applied, never dropped!");
        assert!(matches!(
            out.action,
            AdviceAction::Race {
                program_id,
                mandatory: false,
                ..
            } if program_id == em_pid
        ));
    }
}
