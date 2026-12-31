//! Native Sweepy Advisor inside Trackside (pure Sweepy Brain — no Frida, no Python, no Gemini).
//!
//! Reads live decrypted responses directly from `response_hook` and raw requests from `uma_bridge`,
//! maintains the career state & delta expected by `https://mayano.top/sweepy` (Grand Live & Grand
//! Masters, Scoremaxxer & Parent Farmer with spark filters, race schedules, target skills & event
//! locks), and renders both a floating in-game HUD and a Gameplay menu panel.

#![allow(dead_code)]

pub mod autoplay;
pub mod catalog;
pub mod client;
pub mod gemini;
pub(crate) mod gm_search;
pub mod local_ev;
pub mod memory;
pub mod nn_ev;
pub mod stripper;
pub mod ui;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map as JsonMap, Value as J};

use crate::msgpack::to_json;
use crate::sweepy::catalog::catalog;
use crate::sweepy::client::BrainError;
use crate::sweepy::stripper::{canonical_json_sha256, decode_player_rank, sha256_hex, strip_career_state};

pub const DEFAULT_API_URL: &str = "https://mayano.top/sweepy";
pub const PARENT_FILTER_ROW_WIDTHS: [u32; 9] = [14, 4, 2, 4, 2, 4, 4, 4, 2];
pub const PARENT_FILTER_FULL_MASKS: [u32; 9] = [16383, 15, 3, 15, 3, 15, 15, 15, 3];
pub const PARENT_SCHEDULE_TURN_MIN: i64 = 13;
pub const PARENT_SCHEDULE_TURN_MAX: i64 = 72;
pub const PARENT_MAX_TARGET_SKILLS: usize = 64;
pub const PARENT_MAX_EVENT_LOCKS: usize = 256;

const LEGACY_EVENT_ID: i64 = 205023;
const LEGACY_STORY_ID: i64 = 400005105;

const COMMON_WRAPPERS: &[&str] = &["single_mode_start_common", "single_mode_load_common"];
const LIFT_KEYS: &[&str] = &[
    "chara_info",
    "home_info",
    "unchecked_event_array",
    "race_condition_array",
    "race_random_program_array",
    "race_start_info",
    "race_history",
    "single_mode_finish_common",
    "venus_data_set",
    "succession_trained_chara_data",
    "single_mode_factor_select_common",
];
const CAREER_SIGNAL_KEYS: &[&str] = &[
    "chara_info",
    "home_info",
    "single_mode_start_common",
    "single_mode_load_common",
    "live_data_set",
    "venus_data_set",
    "unchecked_event_array",
    "race_start_info",
    "race_reward_info",
    "race_scenario",
    "command_result",
    "single_mode_finish_common",
    "single_mode_factor_select_common",
];

fn slog(msg: &str) {
    crate::tools::log(&format!("[sweepy] {msg}"));
}

// ── Persisted Config (`trackside-sweepy.json`) ───────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ParentConfig {
    pub filter_masks: Vec<u32>,
    pub race_schedule: BTreeMap<String, i64>,
    pub schedule_preset: String,
    pub filter_preset: String,
    pub target_skills: Vec<i64>,
    pub event_locks: BTreeMap<String, i32>,
}

impl Default for ParentConfig {
    fn default() -> Self {
        Self {
            filter_masks: PARENT_FILTER_FULL_MASKS.to_vec(),
            race_schedule: BTreeMap::new(),
            schedule_preset: "none".into(),
            filter_preset: "all".into(),
            target_skills: Vec::new(),
            event_locks: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SweepyConfig {
    pub enabled: bool,
    pub show_hud: bool,
    pub api_url: String,
    pub api_key: String,
    pub account_salt: String,
    pub burn_clocks: bool,
    pub advise_skills: bool,
    pub auto_ask: bool,
    pub brain_engine: String,     // "nn_ev" | "local_ev" | "sweepy_rl"
    pub nn_model_profile: String, // "auto" | "generalist" | "satono_cm24"
    pub mode: String,             // "scoremaxxer" | "parent_farmer"
    pub force_schedule_in_scoremaxxer: bool,
    pub parent_config: ParentConfig,
    pub strategy_coach: gemini::StrategyCoachConfig,
    pub pause_after_first_inspo: bool,
    pub pause_on_restart_pace: bool,
    pub autoplay_dry_run: bool,
    pub autoplay_delay_ms: u64,
    // Mid-run Ramonu skill auto-buy + Full Same-Parent Auto-Loop (all opt-in, default OFF)
    pub auto_buy_ramonu_skills: bool,
    pub ramonu_skill_count: u32,
    pub ramonu_max_sp: i32,
    pub ramonu_distance_filter: String, // "long" | "medium" | "mile" | "sprint" | ""
    pub auto_loop_careers: bool,
    pub auto_loop_max_runs: u32, // 0 = unlimited until TP/borrow/high-roll/F8 stop
    pub terminal_skill_mode: String, // "skip" | "optimal" | "parent_targets"
    pub auto_retire_on_brick: bool,
    pub high_roll_pause_sum: i32, // 0 = disabled; requires FCM 3/3/3
    pub high_roll_pause_sp: i32,  // 0 = disabled; requires FCM 3/3/3
    pub high_roll_pause_fast_learner: bool,
    // UmaAi-style Monte Carlo root search configuration
    pub search_enabled: bool,
    pub search_rollouts: usize,
    pub search_depth: usize,
    pub search_threads: usize,
    pub radical_factor: f64,
}

fn generate_salt() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    sha256_hex(format!("trackside-sweepy:{pid}:{nanos}").as_bytes())
}

impl Default for SweepyConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            show_hud: true,
            api_url: DEFAULT_API_URL.into(),
            api_key: String::new(),
            account_salt: generate_salt(),
            burn_clocks: false,
            advise_skills: false,
            auto_ask: true,
            brain_engine: "nn_ev".into(),
            nn_model_profile: "auto".into(),
            mode: "scoremaxxer".into(),
            force_schedule_in_scoremaxxer: false,
            parent_config: ParentConfig::default(),
            strategy_coach: gemini::StrategyCoachConfig::default(),
            pause_after_first_inspo: true,
            pause_on_restart_pace: false,
            autoplay_dry_run: false,
            autoplay_delay_ms: 650,
            auto_buy_ramonu_skills: false,
            ramonu_skill_count: 5,
            ramonu_max_sp: 900,
            ramonu_distance_filter: "long".into(),
            auto_loop_careers: false,
            auto_loop_max_runs: 5,
            terminal_skill_mode: "optimal".into(),
            auto_retire_on_brick: false,
            high_roll_pause_sum: 5650,
            high_roll_pause_sp: 2900,
            high_roll_pause_fast_learner: true,
            search_enabled: true,
            search_rollouts: 768,
            search_depth: 5,
            search_threads: 8,
            radical_factor: 0.35,
        }
    }
}

fn normalize_event_lock_key(raw: &str) -> Option<String> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    if let Some((a, b)) = text.split_once(':') {
        let sid = a.parse::<i64>().ok()?;
        let oid = b.parse::<i64>().ok()?;
        if sid > 0 && oid > 0 {
            return Some(format!("{sid}:{oid}"));
        }
        return None;
    }
    let sid = text.parse::<i64>().ok()?;
    if sid > 0 {
        Some(sid.to_string())
    } else {
        None
    }
}

pub fn normalize_parent_config(raw: &ParentConfig) -> ParentConfig {
    let cat = catalog();
    let mut filter_masks = PARENT_FILTER_FULL_MASKS.to_vec();
    for (idx, &width) in PARENT_FILTER_ROW_WIDTHS.iter().enumerate() {
        if let Some(&v) = raw.filter_masks.get(idx) {
            let full = (1u32 << width) - 1;
            let masked = v & full;
            filter_masks[idx] = if masked > 0 { masked } else { full };
        }
    }

    let mut race_schedule = BTreeMap::new();
    for (k, &pid) in &raw.race_schedule {
        if let Ok(turn) = k.parse::<i64>() {
            if (PARENT_SCHEDULE_TURN_MIN..=PARENT_SCHEDULE_TURN_MAX).contains(&turn) && pid > 0 {
                if !cat.valid_turn_programs.is_empty() {
                    if !cat
                        .valid_turn_programs
                        .get(&turn)
                        .map(|s| s.contains(&pid))
                        .unwrap_or(false)
                    {
                        continue;
                    }
                }
                race_schedule.insert(turn.to_string(), pid);
            }
        }
    }

    let mut schedule_preset = raw.schedule_preset.trim().to_string();
    if schedule_preset.is_empty() {
        schedule_preset = if race_schedule.is_empty() { "none".into() } else { "custom".into() };
    }
    if race_schedule.is_empty() && schedule_preset == "custom" {
        schedule_preset = "none".into();
    }

    let all_full = filter_masks
        .iter()
        .enumerate()
        .all(|(i, &m)| m == PARENT_FILTER_FULL_MASKS[i]);
    let mut filter_preset = raw.filter_preset.trim().to_string();
    if filter_preset.is_empty() {
        filter_preset = if all_full { "all".into() } else { "custom".into() };
    }
    if all_full && filter_preset == "custom" {
        filter_preset = "all".into();
    }

    let mut target_skills = Vec::new();
    for &sid in &raw.target_skills {
        if sid > 0 && !target_skills.contains(&sid) {
            target_skills.push(sid);
            if target_skills.len() >= PARENT_MAX_TARGET_SKILLS {
                break;
            }
        }
    }

    let mut event_locks = BTreeMap::new();
    for (k, &ci) in &raw.event_locks {
        if (0..=4).contains(&ci) {
            if let Some(nk) = normalize_event_lock_key(k) {
                event_locks.insert(nk, ci);
                if event_locks.len() >= PARENT_MAX_EVENT_LOCKS {
                    break;
                }
            }
        }
    }

    ParentConfig {
        filter_masks,
        race_schedule,
        schedule_preset,
        filter_preset,
        target_skills,
        event_locks,
    }
}

pub fn build_parent_brain_options(raw: &ParentConfig) -> JsonMap<String, J> {
    let cfg = normalize_parent_config(raw);
    let mut sched_pids79 = vec![0i64; 79];
    for (t_str, &pid) in &cfg.race_schedule {
        if let Ok(t) = t_str.parse::<usize>() {
            if t >= PARENT_SCHEDULE_TURN_MIN as usize && t <= PARENT_SCHEDULE_TURN_MAX as usize {
                sched_pids79[t] = pid;
            }
        }
    }
    let mut m = JsonMap::new();
    m.insert("parent_mode".into(), json!(true));
    m.insert("parent_filter_masks".into(), json!(cfg.filter_masks));
    m.insert("parent_race_schedule".into(), json!(cfg.race_schedule));
    m.insert("parent_sched_pids79".into(), json!(sched_pids79));
    m.insert("parent_target_skills".into(), json!(cfg.target_skills));
    m.insert("parent_event_locks".into(), json!(cfg.event_locks));
    m
}

pub(crate) fn config_path() -> std::path::PathBuf {
    crate::paths::local_file("trackside-sweepy.json")
}

fn load_config() -> SweepyConfig {
    let path = config_path();
    let mut cfg: SweepyConfig = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default();
    if cfg.api_url.trim().is_empty() {
        cfg.api_url = DEFAULT_API_URL.into();
    } else {
        cfg.api_url = cfg.api_url.trim().trim_end_matches('/').to_string();
    }
    cfg.api_key = cfg.api_key.trim().to_string();
    if cfg.account_salt.trim().len() < 32 {
        cfg.account_salt = generate_salt();
        save_config_async(&cfg);
    }
    cfg.mode = if cfg.mode.eq_ignore_ascii_case("parent_farmer") {
        "parent_farmer".into()
    } else {
        "scoremaxxer".into()
    };
    cfg.parent_config = normalize_parent_config(&cfg.parent_config);
    gemini::normalize_coach_config(&mut cfg.strategy_coach);
    cfg.autoplay_delay_ms = cfg.autoplay_delay_ms.clamp(250, 3000);
    cfg.ramonu_skill_count = cfg.ramonu_skill_count.clamp(1, 10);
    cfg.ramonu_max_sp = cfg.ramonu_max_sp.clamp(150, 2500);
    if !matches!(cfg.terminal_skill_mode.as_str(), "skip" | "optimal" | "parent_targets") {
        cfg.terminal_skill_mode = "optimal".into();
    }
    cfg.search_rollouts = cfg.search_rollouts.clamp(16, 16_384);
    cfg.search_depth = cfg.search_depth.clamp(1, 78);
    cfg.search_threads = cfg.search_threads.clamp(1, 32);
    if !cfg.radical_factor.is_finite() {
        cfg.radical_factor = 2.5;
    } else {
        cfg.radical_factor = cfg.radical_factor.clamp(0.0, 10.0);
    }
    cfg
}

static LAST_STATE_FOR_GUARD: OnceLock<Mutex<Option<J>>> = OnceLock::new();

pub(crate) fn latest_state_for_guard() -> Option<J> {
    LAST_STATE_FOR_GUARD
        .get_or_init(|| Mutex::new(None))
        .lock()
        .ok()
        .and_then(|g| g.clone())
}

/// High-Roll Ace Pause Guard: checked before auto-finishing / auto-buying terminal skills so
/// keeper CM aces (high stats + FCM 3/3/3, huge SP + FCM 3/3/3, or Fast Learner) pause cleanly
/// for manual CM skill selection & spark reroll.
pub fn is_high_roll_ace_guard(state: &J, cfg: &SweepyConfig) -> Option<String> {
    let cur = gemini::current_stats_arr(state);
    let stat_sum: i32 = cur.iter().map(|&x| x as i32).sum();
    let sp = j_i64(state.get("chara_info").and_then(|c| c.get("skill_point"))) as i32;
    let pyr = gemini::parse_gm_pyramid(state);
    let has_fcm = pyr
        .as_ref()
        .map(|p| p.levels[0] >= 3 && p.levels[1] >= 3 && p.levels[2] >= 3)
        .unwrap_or(false);
    let has_fl = state
        .get("chara_info")
        .and_then(|c| c.get("chara_effect_id_array"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().any(|x| matches!(j_i64(Some(x)), 7 | 9)))
        .unwrap_or(false)
        || crate::skill_advisor::has_fast_learner();

    if cfg.high_roll_pause_fast_learner && has_fl {
        return Some(format!(
            "HIGH-ROLL ACE (Fast Learner, Sum {stat_sum}, SP {sp}) — review CM skills & sparks!"
        ));
    }
    if has_fcm && cfg.high_roll_pause_sum > 0 && stat_sum >= cfg.high_roll_pause_sum {
        return Some(format!(
            "HIGH-ROLL ACE (Sum {stat_sum} >= {} + FCM 3/3/3) — review CM skills & sparks!",
            cfg.high_roll_pause_sum
        ));
    }
    if has_fcm && cfg.high_roll_pause_sp > 0 && sp >= cfg.high_roll_pause_sp {
        return Some(format!(
            "HIGH-ROLL ACE (SP {sp} >= {} + FCM 3/3/3) — review CM skills & sparks!",
            cfg.high_roll_pause_sp
        ));
    }
    None
}

fn save_config_async(cfg: &SweepyConfig) {
    static WRITE_LOCK: Mutex<()> = Mutex::new(());
    let Ok(text) = serde_json::to_string_pretty(cfg) else { return };
    std::thread::spawn(move || {
        let _g = WRITE_LOCK.lock();
        let _ = std::fs::write(config_path(), text);
    });
}

// ── UI Snapshot (read by render thread every frame — lock-free-fast!) ───────

#[derive(Debug, Clone, Default)]
pub struct FacilityGain {
    pub stat: i64,
    pub sp: i64,
    pub energy: i64,
    pub fail: i64,
}

#[derive(Debug, Clone, Default)]
pub struct TelemetrySnap {
    pub active: bool,
    pub card_id: i64,
    pub support_card_ids: Vec<i64>,
    pub chara_name: String,
    pub scenario_id: i64,
    pub scenario_label: String,
    pub turn: i64,
    pub vital: i64,
    pub max_vital: i64,
    pub mood: i64,
    pub sp: i64,
    pub fans: i64,
    pub stats: [(i64, i64); 5], // Spd, Sta, Pow, Gut, Wit (cur, cap)
    pub facilities: [FacilityGain; 5],
    pub gm_levels: [i64; 3],
    pub gm_active_goddess: String,
    pub gm_fragments: usize,
    pub live_perf: [i64; 5],
    pub live_mastered: usize,
    pub running_style: i64,
    pub aptitudes: [i64; 6], // [turf, dirt, short, mile, middle, long] (1=G..7=A, 8=S)
    pub pace_checkpoint: Option<gemini::PaceCheckpoint>,
}

#[derive(Debug, Clone)]
pub struct EventChoiceSnap {
    pub slot: i32,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct EventViewSnap {
    pub story_id: i64,
    pub title: String,
    pub choices: Vec<EventChoiceSnap>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AdviceAction {
    #[default]
    None,
    Searching,
    Training {
        facility_idx: usize,
        command_id: i64,
        is_summer: bool,
    },
    Rest {
        is_summer: bool,
    },
    Infirmary,
    Outing {
        is_pal: bool,
        select_id: i64,
        is_summer: bool,
    },
    EventChoice {
        slot: i32,
        choice_count: usize,
    },
    ContinueEvent,
    Wisdom,
    Race {
        phase: String,
        program_id: i64,
        race_name: String,
        running_style: i64,
        mandatory: bool,
        clock_limit: i64,
    },
    VenusRace {
        phase: String,
        running_style: i64,
    },
    RacePrediction {
        predicted_rank: i32,
        clock_limit: i32,
        alarm_clock: bool,
    },
    RaceEnd {
        result_rank: i32,
    },
    ChangeRunningStyle {
        running_style: i64,
    },
    LiveConcert,
    LiveSquare {
        square_id: i64,
        slot: Option<i64>,
        title: String,
    },
    ManualPause {
        reason: String,
    },
}

#[derive(Debug, Clone)]
pub struct AdviceSnap {
    pub category: String,
    pub headline: String,
    pub subline: String,
    pub extra_lines: Vec<String>,
    pub highlight_facility: Option<usize>, // 0=Spd, 1=Sta, 2=Pow, 3=Gut, 4=Wit
    pub highlight_choice_slot: Option<i32>,
    pub action: AdviceAction,
}

impl Default for AdviceSnap {
    fn default() -> Self {
        Self {
            category: "info".into(),
            headline: "WAITING FOR CAREER DATA...".into(),
            subline: "Open or continue a Grand Live / Grand Masters career".into(),
            extra_lines: Vec::new(),
            highlight_facility: None,
            highlight_choice_slot: None,
            action: AdviceAction::None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct UiSnapshot {
    pub brain_status: String,      // "ready" | "working" | "no_key" | "error"
    pub brain_detail: String,
    pub advice: AdviceSnap,
    pub telemetry: TelemetrySnap,
    pub event_view: Option<EventViewSnap>,
    pub logs: VecDeque<String>,
}

impl Default for UiSnapshot {
    fn default() -> Self {
        Self {
            brain_status: "working".into(),
            brain_detail: "Not checked yet".into(),
            advice: AdviceSnap::default(),
            telemetry: TelemetrySnap::default(),
            event_view: None,
            logs: VecDeque::with_capacity(24),
        }
    }
}

// ── Shared state & commands ──────────────────────────────────────────────────

static CONFIG: OnceLock<Mutex<SweepyConfig>> = OnceLock::new();
static UI_SNAP: OnceLock<Mutex<UiSnapshot>> = OnceLock::new();
static TX: OnceLock<Sender<EngineMsg>> = OnceLock::new();
static REQ_GEN: AtomicU64 = AtomicU64::new(0);

enum EngineMsg {
    Response(Vec<u8>),
    Request(Vec<u8>),
    Reask,
    ResetSession,
    CheckBrain,
    RequestFreeKey,
}

fn config_lock() -> &'static Mutex<SweepyConfig> {
    CONFIG.get_or_init(|| Mutex::new(load_config()))
}

fn ui_lock() -> &'static Mutex<UiSnapshot> {
    UI_SNAP.get_or_init(|| Mutex::new(UiSnapshot::default()))
}

fn push_log(msg: String) {
    slog(&msg);
    if let Ok(mut u) = ui_lock().lock() {
        if u.logs.len() >= 20 {
            u.logs.pop_front();
        }
        u.logs.push_back(msg);
    }
}

fn set_brain_status(status: &str, detail: impl Into<String>) {
    if let Ok(mut u) = ui_lock().lock() {
        u.brain_status = status.to_string();
        u.brain_detail = detail.into();
    }
}

fn set_advice(adv: AdviceSnap) {
    let (turn, scen_id, running_style) = ui_lock()
        .lock()
        .map(|mut u| {
            u.advice = adv.clone();
            (u.telemetry.turn, u.telemetry.scenario_id, u.telemetry.running_style)
        })
        .unwrap_or((0, 0, 0));
    autoplay::notify_advice(adv, turn, scen_id, running_style);
}

pub fn get_config() -> SweepyConfig {
    config_lock().lock().map(|c| c.clone()).unwrap_or_default()
}

pub fn get_ui_snapshot() -> UiSnapshot {
    ui_lock().lock().map(|u| u.clone()).unwrap_or_default()
}

pub fn is_enabled() -> bool {
    config_lock().lock().map(|c| c.enabled).unwrap_or(true)
}

pub fn is_hud_open() -> bool {
    config_lock()
        .lock()
        .map(|c| c.enabled && c.show_hud)
        .unwrap_or(false)
}

pub fn update_config<F: FnOnce(&mut SweepyConfig)>(f: F, reset_session: bool, recheck_brain: bool) {
    let mut snap = None;
    if let Ok(mut c) = config_lock().lock() {
        f(&mut c);
        c.parent_config = normalize_parent_config(&c.parent_config);
        gemini::normalize_coach_config(&mut c.strategy_coach);
        c.autoplay_delay_ms = c.autoplay_delay_ms.clamp(250, 3000);
        c.api_key = c.api_key.trim().to_string();
        c.api_url = c.api_url.trim().trim_end_matches('/').to_string();
        if c.api_url.is_empty() {
            c.api_url = DEFAULT_API_URL.into();
        }
        snap = Some(c.clone());
    }
    if let Some(cfg) = snap {
        save_config_async(&cfg);
    }
    if recheck_brain {
        send_cmd(EngineMsg::CheckBrain);
    }
    if reset_session {
        send_cmd(EngineMsg::ResetSession);
    }
}

pub fn reask_now() {
    send_cmd(EngineMsg::Reask);
}

pub fn reset_session() {
    send_cmd(EngineMsg::ResetSession);
}

pub fn check_brain() {
    send_cmd(EngineMsg::CheckBrain);
}

pub fn request_free_key() {
    send_cmd(EngineMsg::RequestFreeKey);
}

fn send_cmd(msg: EngineMsg) {
    let _ = ensure_engine().send(msg);
}

/// Called from `boot.rs` once Trackside finishes starting.
pub fn init() {
    let _ = config_lock();
    let _ = ensure_engine();
    send_cmd(EngineMsg::CheckBrain);
}

/// Called from `response_hook::on_response` (non-blocking).
pub fn note_response(plain: &[u8]) {
    if !is_enabled() || plain.is_empty() || plain.len() > 50 * 1024 * 1024 {
        return;
    }
    // Fast pre-filter before cloning: check for any career-relevant key substring
    let interesting = crate::msgpack::contains(plain, b"chara_info")
        || crate::msgpack::contains(plain, b"home_info")
        || crate::msgpack::contains(plain, b"venus_data_set")
        || crate::msgpack::contains(plain, b"live_data_set")
        || crate::msgpack::contains(plain, b"unchecked_event_array")
        || crate::msgpack::contains(plain, b"race_start_info")
        || crate::msgpack::contains(plain, b"race_reward_info")
        || crate::msgpack::contains(plain, b"race_scenario")
        || crate::msgpack::contains(plain, b"command_result")
        || crate::msgpack::contains(plain, b"single_mode_");
    if !interesting {
        return;
    }
    let _ = ensure_engine().send(EngineMsg::Response(plain.to_vec()));
}

/// Called from `uma_bridge::on_write` (non-blocking).
pub fn note_request(plain: &[u8]) {
    if !is_enabled() || plain.is_empty() || plain.len() > 65535 {
        return;
    }
    let interesting = crate::msgpack::contains(plain, b"command_id")
        || crate::msgpack::contains(plain, b"command_group_id")
        || crate::msgpack::contains(plain, b"choice_number")
        || crate::msgpack::contains(plain, b"gain_skill_info_array")
        || crate::msgpack::contains(plain, b"skill_select_array")
        || crate::msgpack::contains(plain, b"viewer_id");
    if !interesting {
        return;
    }
    let _ = ensure_engine().send(EngineMsg::Request(plain.to_vec()));
}

// ── Background Engine Thread ─────────────────────────────────────────────────

fn ensure_engine() -> &'static Sender<EngineMsg> {
    TX.get_or_init(|| {
        let (tx, rx) = channel::<EngineMsg>();
        std::thread::Builder::new()
            .name("trackside-sweepy-engine".into())
            .spawn(move || {
                let mut eng = EngineState::default();
                while let Ok(msg) = rx.recv() {
                    match msg {
                        EngineMsg::Response(bytes) => eng.handle_response_bytes(&bytes),
                        EngineMsg::Request(bytes) => eng.handle_request_bytes(&bytes),
                        EngineMsg::Reask => {
                            eng.last_fingerprint = None;
                            eng.schedule_decision(true);
                        }
                        EngineMsg::ResetSession => eng.reset_session(),
                        EngineMsg::CheckBrain => eng.spawn_check_brain(),
                        EngineMsg::RequestFreeKey => eng.spawn_request_free_key(),
                    }
                }
            })
            .expect("spawn sweepy engine thread");
        tx
    })
}

fn decode_msgpack_to_json(raw: &[u8], is_request: bool) -> Option<J> {
    let try_decode = |slice: &[u8]| -> Option<J> {
        let mut cur = std::io::Cursor::new(slice);
        let val = rmpv::decode::read_value(&mut cur).ok()?;
        let j = to_json(&val);
        if j.is_object() { Some(j) } else { None }
    };

    if let Some(j) = try_decode(raw) {
        return Some(j);
    }
    if raw.len() >= 4 {
        let offset = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if is_request {
            let hdr_size = 4usize.saturating_add(offset);
            if hdr_size > 4 && hdr_size < raw.len() {
                if let Some(j) = try_decode(&raw[hdr_size..]) {
                    return Some(j);
                }
            }
        }
        if offset > 0 && offset <= raw.len() - 4 {
            if let Some(j) = try_decode(&raw[4..4 + offset]) {
                return Some(j);
            }
        }
    }
    None
}

fn scenario_label(id: i64) -> &'static str {
    match id {
        1 => "URA Finale",
        2 => "Unity Cup",
        3 => "Grand Live",
        4 => "Trackblazer",
        5 => "Grand Masters",
        _ => "Unknown",
    }
}

pub(crate) fn goddess_label(id: i64) -> &'static str {
    match id {
        9040 => "Darley Arabian (Red)",
        9041 => "Godolphin Barb (Blue)",
        9042 => "Byerley Turk (Yellow)",
        _ => "Goddess Wisdom",
    }
}

fn running_style_label(id: i64) -> &'static str {
    match id {
        1 => "Front Runner",
        2 => "Pace Chaser",
        3 => "Late Surger",
        4 => "End Closer",
        5 => "Runaway",
        _ => "",
    }
}

fn cmd_facility_idx(cmd_id: i64) -> Option<usize> {
    match cmd_id {
        101 | 601 => Some(0), // speed
        105 | 602 => Some(1), // stamina
        102 | 603 => Some(2), // power
        103 | 604 => Some(3), // guts
        106 | 605 => Some(4), // wiz
        _ => None,
    }
}

pub(crate) fn j_i64(v: Option<&J>) -> i64 {
    v.and_then(|x| {
        x.as_i64()
            .or_else(|| x.as_u64().map(|u| u as i64))
            .or_else(|| x.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
    })
    .unwrap_or(0)
}

pub(crate) fn event_choices(ev: &J) -> Vec<&J> {
    if let Some(arr) = ev
        .get("event_contents_info")
        .and_then(|c| c.get("choice_array"))
        .and_then(|a| a.as_array())
    {
        if !arr.is_empty() {
            return arr.iter().collect();
        }
    }
    if let Some(arr) = ev.get("choice_array").and_then(|a| a.as_array()) {
        return arr.iter().collect();
    }
    Vec::new()
}

fn is_multi_choice_event(ev: &J) -> bool {
    let eid = j_i64(ev.get("event_id"));
    let sid = j_i64(ev.get("story_id"));
    event_choices(ev).len() > 1 || eid == LEGACY_EVENT_ID || sid == LEGACY_STORY_ID
}

fn normalize_update(data_block: &JsonMap<String, J>) -> JsonMap<String, J> {
    let mut state = data_block.clone();
    for &wk in COMMON_WRAPPERS {
        if let Some(J::Object(common)) = state.get(wk).cloned() {
            for &lk in LIFT_KEYS {
                let missing = matches!(state.get(lk), None | Some(J::Null));
                if missing {
                    if let Some(v) = common.get(lk) {
                        state.insert(lk.to_string(), v.clone());
                    }
                }
            }
        }
    }
    state
}

fn extract_facilities(state: &JsonMap<String, J>) -> [FacilityGain; 5] {
    let mut out: [FacilityGain; 5] = Default::default();
    let mut cmds: Vec<&J> = Vec::new();
    for k in ["home_info", "live_data_set", "venus_data_set", "free_data_set"] {
        if let Some(arr) = state
            .get(k)
            .and_then(|b| b.get("command_info_array"))
            .and_then(|a| a.as_array())
        {
            cmds.extend(arr.iter());
        }
    }
    if let Some(arr) = state.get("command_info_array").and_then(|a| a.as_array()) {
        cmds.extend(arr.iter());
    }
    for cmd in cmds {
        let cmd_id = j_i64(cmd.get("command_id"));
        let Some(idx) = cmd_facility_idx(cmd_id) else { continue };
        let Some(inc_dec) = cmd.get("params_inc_dec_info_array").and_then(|a| a.as_array()) else { continue };
        let mut stat = 0i64;
        let mut sp = 0i64;
        let mut energy = 0i64;
        for item in inc_dec {
            let t = j_i64(item.get("target_type"));
            let v = j_i64(item.get("value"));
            match t {
                1..=5 => stat += v,
                30 => sp += v,
                10 => energy += v,
                _ => {}
            }
        }
        out[idx] = FacilityGain {
            stat,
            sp,
            energy,
            fail: j_i64(cmd.get("failure_rate")),
        };
    }
    out
}

#[derive(Default)]
struct AdvisedRace {
    turn: i64,
    program_id: i64,
    mandatory: bool,
    target_rank: i32,
}

#[derive(Default)]
struct EngineState {
    viewer_id: String,
    viewer_id_hash: String,
    active_sm_cid: i64,
    scenario_id: i64,
    state: JsonMap<String, J>,
    resume_pending: bool,

    // Shared delta state cleared once a brain decision succeeds for the current generation
    pending_drained_stories: Vec<i64>,
    pending_settled_races: Vec<J>,
    last_command: Option<J>,
    last_req_command_id: i64,
    pending_skill_buy_req: bool,
    active_single_choice: Option<(i64, i64)>,
    rejected_skills: Vec<i64>,
    rejected_turn: i64,

    // Race tracking
    in_race_pid: i64,
    in_race_turn: i64,
    in_race_rank: i32,
    last_advised_race: Option<AdvisedRace>,
    last_advice_was_skills: bool,

    // First Inspiration pause & Pace checkpoint logging (reset per career)
    saw_first_inspo: bool,
    paused_after_first_inspo: bool,
    last_logged_pace_cp: i64,

    // Async coordination
    last_fingerprint: Option<String>,
    active_cancel: Option<Arc<AtomicBool>>,
    shared_advised: Arc<Mutex<Option<AdvisedRace>>>,
    shared_rejected: Arc<Mutex<(i64, Vec<i64>)>>,
    shared_deltas_consumed: Arc<AtomicBool>,
}

impl EngineState {
    fn ensure_viewer_hash(&mut self, raw_vid: Option<&J>) -> String {
        if let Some(v) = raw_vid {
            let s = match v {
                J::String(s) => s.trim().to_string(),
                J::Number(n) => n.to_string(),
                _ => String::new(),
            };
            if !s.is_empty() && s != "0" {
                self.viewer_id = s;
            }
        }
        let salt = get_config().account_salt;
        let material = if self.viewer_id.is_empty() {
            format!("{salt}:trackside-sweepy")
        } else {
            format!("{salt}:{}", self.viewer_id)
        };
        self.viewer_id_hash = sha256_hex(material.as_bytes());
        self.viewer_id_hash.clone()
    }

    fn reset_career(&mut self) {
        self.state.clear();
        self.pending_drained_stories.clear();
        self.pending_settled_races.clear();
        self.last_command = None;
        self.pending_skill_buy_req = false;
        self.active_single_choice = None;
        self.rejected_skills.clear();
        self.rejected_turn = 0;
        self.in_race_pid = 0;
        self.in_race_turn = 0;
        self.in_race_rank = 1;
        self.last_advised_race = None;
        self.last_fingerprint = None;
        self.resume_pending = true;
        self.saw_first_inspo = false;
        self.paused_after_first_inspo = false;
        self.last_logged_pace_cp = 0;
        memory::on_new_career(&get_config());
        gemini::reset_session();
    }

    fn reset_session(&mut self) {
        if let Some(c) = &self.active_cancel {
            c.store(true, Ordering::Relaxed);
        }
        gemini::reset_session();
        self.resume_pending = true;
        self.last_fingerprint = None;
        self.pending_drained_stories.clear();
        self.pending_settled_races.clear();
        self.last_command = None;
        self.rejected_skills.clear();
        self.rejected_turn = 0;
        if let Ok(mut sr) = self.shared_rejected.lock() {
            sr.1.clear();
        }
        let cfg = get_config();
        let vid_hash = self.viewer_id_hash.clone();
        let scen = self.scenario_id;
        if !vid_hash.is_empty() && matches!(scen, 3 | 5) {
            std::thread::spawn(move || {
                let _ = client::close_career(&cfg.api_url, &cfg.api_key, &vid_hash, scen);
            });
        }
        push_log("Brain session reset — requesting fresh advice".into());
        self.schedule_decision(true);
    }

    fn spawn_check_brain(&self) {
        let cfg = get_config();
        if cfg.api_key.trim().is_empty() {
            set_brain_status("no_key", "No API key (click Get Free Key)");
            return;
        }
        set_brain_status("working", "Checking server...");
        std::thread::spawn(move || match client::meta(&cfg.api_url, &cfg.api_key) {
            Ok(meta) => {
                let scenarios: Vec<String> = meta
                    .get("scenarios")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str()).map(|s| s.to_uppercase()).collect())
                    .unwrap_or_default();
                let parent_ready = meta
                    .get("gm_model")
                    .and_then(|g| g.get("parent_ready"))
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                let sc_str = if scenarios.is_empty() { "OK".into() } else { scenarios.join(", ") };
                let p_tag = if parent_ready { "+Parent" } else { "" };
                set_brain_status("ready", format!("Connected ({sc_str}{p_tag})"));
            }
            Err(e) => {
                set_brain_status("error", e.message.chars().take(80).collect::<String>());
            }
        });
    }

    fn spawn_request_free_key(&self) {
        let cfg = get_config();
        set_brain_status("working", "Requesting free key...");
        std::thread::spawn(move || match client::request_new_key(&cfg.api_url) {
            Ok(key) => {
                update_config(|c| c.api_key = key.clone(), false, false);
                set_brain_status("ready", "Key acquired & ready");
                push_log("Acquired new Sweepy API key".into());
                reask_now();
            }
            Err(e) => {
                set_brain_status("error", format!("Key error: {}", e.message));
                push_log(format!("Key error: {}", e.message));
            }
        });
    }

    fn handle_request_bytes(&mut self, raw: &[u8]) {
        let Some(decoded) = decode_msgpack_to_json(raw, true) else { return };
        let payload = decoded.get("payload").and_then(|p| p.as_object()).or_else(|| decoded.as_object());
        let Some(payload) = payload else { return };

        if let Some(vid) = payload.get("viewer_id") {
            self.ensure_viewer_hash(Some(vid));
        }
        if payload.contains_key("command_id") || payload.contains_key("command_group_id") {
            let cid = j_i64(payload.get("command_id"));
            self.last_req_command_id = if cid != 0 { cid } else { j_i64(payload.get("command_group_id")) };
        }
        if payload.contains_key("gain_skill_info_array")
            || payload.contains_key("skill_select_array")
            || payload.contains_key("skill_Select_array")
        {
            self.pending_skill_buy_req = true;
        }
    }

    fn handle_response_bytes(&mut self, raw: &[u8]) {
        let Some(decoded) = decode_msgpack_to_json(raw, false) else { return };
        let Some(root) = decoded.as_object() else { return };

        // Sync any deltas/advised race published by the previous worker thread
        if self.shared_deltas_consumed.swap(false, Ordering::Relaxed) {
            self.pending_drained_stories.clear();
            self.pending_settled_races.clear();
            self.last_command = None;
        }
        if let Ok(mut adv_r) = self.shared_advised.lock() {
            if let Some(r) = adv_r.take() {
                self.last_advised_race = Some(r);
            }
        }
        if let Ok(sr) = self.shared_rejected.lock() {
            if sr.0 == self.rejected_turn && !sr.1.is_empty() {
                self.rejected_skills = sr.1.clone();
            }
        }

        if let Some(headers) = root.get("data_headers").and_then(|h| h.as_object()) {
            if let Some(vid) = headers.get("viewer_id") {
                self.ensure_viewer_hash(Some(vid));
            }
            if let Some(rc) = headers.get("result_code").and_then(|x| x.as_i64()) {
                if rc != 1 {
                    return;
                }
            }
        }

        let Some(data_block) = root.get("data").and_then(|d| d.as_object()) else {
            return;
        };
        if !CAREER_SIGNAL_KEYS.iter().any(|&k| data_block.contains_key(k)) {
            return;
        }

        let update = normalize_update(data_block);
        let has_wrapper = COMMON_WRAPPERS
            .iter()
            .any(|&wk| data_block.get(wk).map(|v| v.is_object()).unwrap_or(false));

        // Detect manual skill buy
        let prev_chara = self.state.get("chara_info").and_then(|c| c.as_object()).cloned();
        let inc_chara_pre = update.get("chara_info").and_then(|c| c.as_object());
        let mut is_skill_buy_resp = false;
        if self.pending_skill_buy_req {
            self.pending_skill_buy_req = false;
            if inc_chara_pre.is_some() && !has_wrapper {
                is_skill_buy_resp = true;
            }
        } else if !has_wrapper {
            if let (Some(inc), Some(prev)) = (inc_chara_pre, prev_chara.as_ref()) {
                let signal_count = CAREER_SIGNAL_KEYS
                    .iter()
                    .filter(|&&k| data_block.contains_key(k))
                    .count();
                if signal_count == 1
                    && data_block.contains_key("chara_info")
                    && j_i64(inc.get("turn")) == j_i64(prev.get("turn"))
                    && j_i64(inc.get("playing_state")) == j_i64(prev.get("playing_state"))
                    && (inc.get("skill_array") != prev.get("skill_array")
                        || j_i64(inc.get("skill_point")) < j_i64(prev.get("skill_point")))
                {
                    is_skill_buy_resp = true;
                }
            }
        }

        // Detect career switch
        if let Some(inc) = update.get("chara_info").and_then(|c| c.as_object()) {
            let new_sm_cid = j_i64(inc.get("single_mode_chara_id"));
            if new_sm_cid > 0 && self.active_sm_cid > 0 && new_sm_cid != self.active_sm_cid {
                let cfg = get_config();
                let old_hash = self.viewer_id_hash.clone();
                let old_scen = self.scenario_id;
                if !old_hash.is_empty() && matches!(old_scen, 3 | 5) {
                    std::thread::spawn(move || {
                        let _ = client::close_career(&cfg.api_url, &cfg.api_key, &old_hash, old_scen);
                    });
                }
                self.reset_career();
            }
            if new_sm_cid > 0 {
                self.active_sm_cid = new_sm_cid;
            }
        }

        // Track last_command BEFORE overwriting home_info
        if let (Some(cmd_res), Some(prev_ci)) = (
            update.get("command_result").and_then(|v| v.as_object()),
            self.state.get("chara_info").and_then(|v| v.as_object()),
        ) {
            let pre_turn = j_i64(prev_ci.get("turn")).max(1);
            let cid_from_res = j_i64(cmd_res.get("command_id"));
            let eff_cmd_id = if cid_from_res != 0 { cid_from_res } else { self.last_req_command_id };
            let result_state = j_i64(cmd_res.get("result_state"));
            let mut partners: Vec<i64> = Vec::new();
            let cmd_array = self
                .state
                .get("home_info")
                .and_then(|h| h.get("command_info_array"))
                .and_then(|a| a.as_array())
                .or_else(|| {
                    self.state
                        .get("live_data_set")
                        .and_then(|l| l.get("command_info_array"))
                        .and_then(|a| a.as_array())
                });
            if let Some(arr) = cmd_array {
                for row in arr {
                    if j_i64(row.get("command_id")) == eff_cmd_id {
                        if let Some(pa) = row.get("training_partner_array").and_then(|x| x.as_array()) {
                            partners = pa.iter().map(|x| j_i64(Some(x))).collect();
                        }
                        break;
                    }
                }
            }
            if eff_cmd_id > 0 {
                self.last_command = Some(json!({
                    "turn": pre_turn,
                    "command_id": eff_cmd_id,
                    "result_state": result_state,
                    "partners": partners,
                }));
            }
            self.last_req_command_id = 0;
        }

        // Detect race exit
        let state_vds = self.state.get("venus_data_set").and_then(|v| v.as_object());
        let was_in_race = self.in_race_pid > 0
            || self.state.get("race_start_info").map(|v| !v.is_null()).unwrap_or(false)
            || self.state.get("race_reward_info").map(|v| !v.is_null()).unwrap_or(false)
            || state_vds.and_then(|v| v.get("race_start_info")).map(|v| !v.is_null()).unwrap_or(false)
            || state_vds.and_then(|v| v.get("race_reward_info")).map(|v| !v.is_null()).unwrap_or(false);

        let inc_vds = update.get("venus_data_set").and_then(|v| v.as_object());
        let inc_rsi = update
            .get("race_start_info")
            .filter(|v| !v.is_null())
            .or_else(|| inc_vds.and_then(|v| v.get("race_start_info")).filter(|v| !v.is_null()))
            .cloned();
        let inc_scen = update
            .get("race_scenario")
            .filter(|v| !v.is_null())
            .or_else(|| inc_vds.and_then(|v| v.get("race_scenario")).filter(|v| !v.is_null()))
            .cloned();
        let inc_reward = update
            .get("race_reward_info")
            .filter(|v| !v.is_null())
            .or_else(|| inc_vds.and_then(|v| v.get("race_reward_info")).filter(|v| !v.is_null()))
            .cloned();

        let inc_playing_state = update
            .get("chara_info")
            .map(|c| j_i64(c.get("playing_state")))
            .unwrap_or(0);
        let prev_turn = self
            .state
            .get("chara_info")
            .map(|c| j_i64(c.get("turn")))
            .unwrap_or(0);
        let inc_turn = update
            .get("chara_info")
            .map(|c| j_i64(c.get("turn")))
            .unwrap_or(prev_turn);

        let mut clear_race = false;
        if was_in_race && inc_rsi.is_none() && inc_scen.is_none() && inc_reward.is_none() {
            if update.get("home_info").map(|v| v.is_object()).unwrap_or(false)
                || matches!(inc_playing_state, 1 | 5 | 10)
                || (inc_turn > prev_turn && prev_turn > 0)
                || data_block.contains_key("race_history")
            {
                clear_race = true;
                if self.in_race_pid > 0 {
                    let t_settled = if self.in_race_turn > 0 {
                        self.in_race_turn
                    } else if prev_turn > 0 {
                        prev_turn
                    } else {
                        1
                    };
                    self.pending_settled_races.push(json!({
                        "turn": t_settled,
                        "program_id": self.in_race_pid,
                        "result_rank": self.in_race_rank,
                    }));
                }
                self.in_race_pid = 0;
                self.in_race_turn = 0;
                self.in_race_rank = 1;
                self.last_advised_race = None;
            }
        }

        // Merge state identically to MacroCareerRunner._merge_career_state
        if has_wrapper {
            self.state.clear();
            self.state.insert("unchecked_event_array".into(), json!([]));
            self.state.insert("race_condition_array".into(), json!([]));
        }

        for k in [
            "chara_info",
            "home_info",
            "live_data_set",
            "venus_data_set",
            "race_reward_info",
            "command_result",
            "single_mode_finish_common",
            "succession_trained_chara_data",
            "single_mode_factor_select_common",
        ] {
            if let Some(J::Object(val_obj)) = update.get(k) {
                if matches!(k, "live_data_set" | "venus_data_set") {
                    if let Some(J::Object(existing)) = self.state.get_mut(k) {
                        for (ek, ev) in val_obj {
                            existing.insert(ek.clone(), ev.clone());
                        }
                        continue;
                    }
                }
                self.state.insert(k.into(), J::Object(val_obj.clone()));
            }
        }

        for k in ["unchecked_event_array", "race_condition_array", "race_history"] {
            if data_block.contains_key(k) || has_wrapper {
                if let Some(J::Array(arr)) = update.get(k) {
                    self.state.insert(k.into(), J::Array(arr.clone()));
                }
            }
        }

        if clear_race {
            self.state.insert("race_start_info".into(), J::Null);
            self.state.insert("race_scenario".into(), J::Null);
            self.state.remove("race_reward_info");
            if let Some(J::Object(vds)) = self.state.get_mut("venus_data_set") {
                vds.remove("race_start_info");
                vds.remove("race_scenario");
                vds.remove("race_reward_info");
            }
        } else {
            if (data_block.contains_key("race_start_info") || has_wrapper)
                && update.get("race_start_info").map(|v| !v.is_null()).unwrap_or(false)
            {
                if let Some(v) = update.get("race_start_info") {
                    self.state.insert("race_start_info".into(), v.clone());
                }
            } else if let Some(ref rsi) = inc_rsi {
                self.state.insert("race_start_info".into(), rsi.clone());
            }
            if let Some(ref scen) = inc_scen {
                self.state.insert("race_scenario".into(), scen.clone());
            }
        }

        // Scenario ID
        let detected_scen = self
            .state
            .get("chara_info")
            .map(|c| j_i64(c.get("scenario_id")))
            .unwrap_or(0);
        if detected_scen > 0 {
            self.scenario_id = detected_scen;
        } else if self.state.get("venus_data_set").map(|v| v.is_object()).unwrap_or(false) {
            self.scenario_id = 5;
        } else if self.state.get("live_data_set").map(|v| v.is_object()).unwrap_or(false) {
            self.scenario_id = 3;
        }

        // Track drained single-choice events
        let current_events = self
            .state
            .get("unchecked_event_array")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if let Some((prev_eid, prev_sid)) = self.active_single_choice {
            let still_same = current_events
                .first()
                .map(|ev| j_i64(ev.get("event_id")) == prev_eid)
                .unwrap_or(false);
            if !still_same {
                if prev_sid > 0 {
                    self.pending_drained_stories.push(prev_sid);
                }
                self.active_single_choice = None;
            }
        }

        // Update UI telemetry, cross-run ledger & event view
        self.publish_telemetry();
        let finish_or_factor_now = self
            .state
            .get("single_mode_finish_common")
            .map(|v| v.is_object())
            .unwrap_or(false)
            || self
                .state
                .get("single_mode_factor_select_common")
                .map(|v| v.is_object())
                .unwrap_or(false);
        {
            let cfg_now = get_config();
            let state_j = J::Object(self.state.clone());
            if let Ok(mut g) = LAST_STATE_FOR_GUARD
                .get_or_init(|| Mutex::new(None))
                .lock()
            {
                *g = Some(state_j.clone());
            }
            memory::note_state(&state_j, self.scenario_id, &cfg_now.strategy_coach.blueprint);
            if self
                .state
                .get("single_mode_finish_common")
                .map(|v| v.is_object())
                .unwrap_or(false)
            {
                memory::finalize_current_run(true, &cfg_now);
            }
            let turn_now = self
                .state
                .get("chara_info")
                .map(|c| j_i64(c.get("turn")))
                .unwrap_or(0);
            if (finish_or_factor_now || turn_now > 78)
                && cfg_now.auto_loop_careers
                && autoplay::is_enabled()
                && !autoplay::has_active_loop_task()
            {
                if let Some(reason) = is_high_roll_ace_guard(&state_j, &cfg_now) {
                    autoplay::set_enabled(false, &reason);
                    push_log(format!("T{turn_now}: {reason}"));
                } else {
                    autoplay::start_finish_and_loop(cfg_now.terminal_skill_mode.clone());
                    push_log(format!(
                        "T{turn_now}: Auto-Loop finishing career (terminal skills: {}) -> wait AGY reflection -> restart with same parents",
                        cfg_now.terminal_skill_mode
                    ));
                }
            }
        }
        autoplay::notify_state_advanced();
        if data_block.contains_key("unchecked_event_array") || has_wrapper {
            self.publish_event_view(&current_events);
        }

        let cur_turn = self
            .state
            .get("chara_info")
            .map(|c| j_i64(c.get("turn")))
            .unwrap_or(0);

        // After First Inspiration (Classic Early Apr, T30->T31): auto-buy Ramonu skills OR pause!
        if cur_turn > 0 && cur_turn <= 36 {
            let inspo_now = current_events.iter().any(|ev| {
                let eid = j_i64(ev.get("event_id"));
                let sid = j_i64(ev.get("story_id"));
                matches!(eid, 7040 | 7044 | 7045)
                    || sid == 400000040
                    || (sid > 0 && catalog().story_name(sid).eq_ignore_ascii_case("Inspiration"))
            });
            if inspo_now {
                self.saw_first_inspo = true;
            } else if self.saw_first_inspo && !self.paused_after_first_inspo && current_events.is_empty() {
                self.paused_after_first_inspo = true;
                let cfg = get_config();
                if cfg.auto_buy_ramonu_skills && autoplay::is_enabled() {
                    autoplay::start_ramonu_skill_buy(
                        cfg.ramonu_skill_count as usize,
                        cfg.ramonu_max_sp,
                        cfg.ramonu_distance_filter.clone(),
                    );
                    push_log(format!(
                        "T{cur_turn}: First Inspiration complete — auto-buying up to {} cheap '{}' skills (max {} SP) for Ramonu",
                        cfg.ramonu_skill_count,
                        if cfg.ramonu_distance_filter.is_empty() { "any" } else { &cfg.ramonu_distance_filter },
                        cfg.ramonu_max_sp
                    ));
                } else if cfg.pause_after_first_inspo && autoplay::is_enabled() {
                    autoplay::set_enabled(
                        false,
                        "First Inspiration complete — buy Ramonu skills (F8 to resume)",
                    );
                    push_log(format!(
                        "T{cur_turn}: Paused Autoplay after First Inspiration — buy Ramonu skills (press F8 to resume)"
                    ));
                }
            }
        }

        // Log Live NN V(s) Run Quality at key milestones (T21, T24, T30, T36, T48, T60, T72)
        // & optionally auto-pause OR auto-retire+restart on Door / Brick alert!
        let cp_opt = ui_lock()
            .lock()
            .ok()
            .and_then(|u| u.telemetry.pace_checkpoint.clone());
        if let Some(cp) = cp_opt {
            let is_milestone = matches!(cur_turn, 21 | 24 | 30 | 36 | 48 | 60 | 72);
            let is_door_pause_turn = cp.verdict == "restart"
                && ((21..=25).contains(&cur_turn) || matches!(cur_turn, 36 | 48 | 60));
            if (is_milestone || is_door_pause_turn) && self.last_logged_pace_cp < cur_turn {
                self.last_logged_pace_cp = cur_turn;
                push_log(format!("T{cur_turn} PACE: {} — {}", cp.headline, cp.detail));
                let cfg = get_config();
                if is_door_pause_turn && autoplay::is_enabled() {
                    if cfg.auto_loop_careers && cfg.auto_retire_on_brick {
                        autoplay::start_retire_and_restart(&cp.headline);
                        push_log(format!(
                            "T{cur_turn}: Auto-Loop retiring brick run ({}) & restarting with same parents",
                            cp.headline
                        ));
                    } else if cfg.pause_on_restart_pace {
                        autoplay::set_enabled(
                            false,
                            &format!("{} — review or restart run (F8 to resume)", cp.headline),
                        );
                    }
                }
            }
        }
        let sm_cid = self
            .state
            .get("chara_info")
            .map(|c| j_i64(c.get("single_mode_chara_id")))
            .unwrap_or(0);

        if let Some(ref rsi) = inc_rsi {
            let pid = j_i64(rsi.get("program_id"));
            if pid > 0 {
                self.in_race_pid = pid;
                if cur_turn > 0 {
                    self.in_race_turn = cur_turn;
                }
            }
        }

        // Mid-race rank prediction
        if let Some(scen_b64) = inc_scen.as_ref().and_then(|v| v.as_str()) {
            let is_venus_race = inc_vds
                .and_then(|v| v.get("race_start_info").or_else(|| v.get("race_scenario")))
                .filter(|v| !v.is_null())
                .is_some()
                || self
                    .state
                    .get("venus_data_set")
                    .and_then(|v| v.get("race_start_info"))
                    .filter(|v| !v.is_null())
                    .is_some();
            let rsi_full = inc_rsi
                .as_ref()
                .or_else(|| self.state.get("race_start_info").filter(|v| v.is_object()))
                .or_else(|| {
                    self.state
                        .get("venus_data_set")
                        .and_then(|v| v.get("race_start_info"))
                        .filter(|v| v.is_object())
                });
            if let Some(horses) = rsi_full.and_then(|r| r.get("race_horse_data")).and_then(|a| a.as_array()) {
                if let Some(rank) = decode_player_rank(scen_b64, horses, sm_cid) {
                    self.in_race_rank = rank;
                    let cfg = get_config();
                    let (mut mandatory, mut target_rank) = self
                        .last_advised_race
                        .as_ref()
                        .map(|r| (r.mandatory, r.target_rank))
                        .unwrap_or((false, 18));
                    // Grand Masters end-of-year / finals races (Growth Race, WBC, SWBC, GM Final)
                    // are always must-win 1st-place races: pause & hand over to clock if P2+!
                    if is_venus_race {
                        mandatory = true;
                        target_rank = 1;
                    }
                    let clock_limit = if cfg.burn_clocks { 1 } else { target_rank };
                    let adv = if mandatory && rank > clock_limit {
                        let race_tag = if is_venus_race {
                            "GM Race requires 1st"
                        } else {
                            "Goal requires better finish"
                        };
                        push_log(format!(
                            "T{cur_turn}: PREDICTED FINISH: P{rank} — USE ALARM CLOCK! ({race_tag}, goal <= P{clock_limit})"
                        ));
                        AdviceSnap {
                            category: "infirmary".into(),
                            headline: format!("PREDICTED FINISH: P{rank} — USE ALARM CLOCK!"),
                            subline: format!("{race_tag} (goal <= P{clock_limit}) — click Try Again or Next manually"),
                            action: AdviceAction::RacePrediction {
                                predicted_rank: rank,
                                clock_limit,
                                alarm_clock: true,
                            },
                            ..Default::default()
                        }
                    } else {
                        AdviceSnap {
                            category: "race".into(),
                            headline: format!("RACE RUNNING · PREDICTED FINISH: P{rank}"),
                            subline: "Wait for race to finish and tap through results".into(),
                            action: AdviceAction::RacePrediction {
                                predicted_rank: rank,
                                clock_limit,
                                alarm_clock: false,
                            },
                            ..Default::default()
                        }
                    };
                    self.last_advice_was_skills = false;
                    set_advice(adv);
                    return;
                }
            }
        }

        if let Some(ref reward) = inc_reward {
            if let Some(rr) = reward.get("result_rank").and_then(|v| v.as_i64()) {
                self.in_race_rank = rr as i32;
                self.last_advice_was_skills = false;
                set_advice(AdviceSnap {
                    category: "race".into(),
                    headline: format!("RACE FINISHED: P{rr}"),
                    subline: "Tap Next to return to career screen".into(),
                    action: AdviceAction::RaceEnd { result_rank: rr as i32 },
                    ..Default::default()
                });
                return;
            }
        }

        if is_skill_buy_resp {
            let cfg = get_config();
            if !cfg.advise_skills || !self.last_advice_was_skills {
                return;
            }
        }

        if get_config().auto_ask {
            self.schedule_decision(false);
        }
    }

    fn publish_telemetry(&self) {
        let Some(chara) = self.state.get("chara_info").and_then(|c| c.as_object()) else {
            return;
        };
        let cat = catalog();
        let card_id = j_i64(chara.get("card_id"));
        let mut sup_pairs: Vec<(i64, i64)> = Vec::new();
        if let Some(arr) = chara.get("support_card_array").and_then(|a| a.as_array()) {
            for (idx, row) in arr.iter().enumerate() {
                let scid = j_i64(row.get("support_card_id"));
                let pos = j_i64(row.get("position"));
                if scid > 0 {
                    sup_pairs.push((if pos > 0 { pos } else { (idx + 1) as i64 }, scid));
                }
            }
        }
        sup_pairs.sort_by_key(|(pos, _)| *pos);
        let support_card_ids: Vec<i64> = sup_pairs.into_iter().map(|(_, id)| id).collect();

        let mut gm_levels = [0i64; 3];
        let mut gm_active = String::new();
        let mut gm_frags = 0usize;
        if let Some(vds) = self.state.get("venus_data_set").and_then(|v| v.as_object()) {
            if let Some(arr) = vds.get("venus_chara_info_array").and_then(|a| a.as_array()) {
                for row in arr {
                    let gid = j_i64(row.get("chara_id"));
                    let lvl = j_i64(row.get("venus_level"));
                    match gid {
                        9040 => gm_levels[0] = lvl,
                        9041 => gm_levels[1] = lvl,
                        9042 => gm_levels[2] = lvl,
                        _ => {}
                    }
                }
            }
            if let Some(arr) = vds.get("venus_spirit_active_effect_info_array").and_then(|a| a.as_array()) {
                for eff in arr {
                    let gid = j_i64(eff.get("chara_id"));
                    if matches!(gid, 9040..=9042) {
                        gm_active = goddess_label(gid).into();
                        break;
                    }
                }
            }
            if let Some(arr) = vds.get("spirit_info_array").and_then(|a| a.as_array()) {
                gm_frags = arr
                    .iter()
                    .filter(|s| {
                        let n = j_i64(s.get("spirit_num"));
                        (1..=15).contains(&n)
                    })
                    .count();
            }
        }

        let mut live_perf = [0i64; 5];
        let mut live_mastered = 0usize;
        if let Some(lds) = self.state.get("live_data_set").and_then(|v| v.as_object()) {
            if let Some(p) = lds.get("live_performance_info") {
                live_perf = [
                    j_i64(p.get("dance")),
                    j_i64(p.get("passion")),
                    j_i64(p.get("vocal")),
                    j_i64(p.get("visual")),
                    j_i64(p.get("mental")),
                ];
            }
            live_mastered = lds
                .get("master_live_id_array")
                .and_then(|a| a.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
        }

        let turn_val = j_i64(chara.get("turn"));
        let stats_arr = [
            (j_i64(chara.get("speed")), j_i64(chara.get("max_speed")).max(1200)),
            (j_i64(chara.get("stamina")), j_i64(chara.get("max_stamina")).max(1200)),
            (j_i64(chara.get("power")), j_i64(chara.get("max_power")).max(1200)),
            (j_i64(chara.get("guts")), j_i64(chara.get("max_guts")).max(1200)),
            (j_i64(chara.get("wiz")), j_i64(chara.get("max_wiz")).max(1200)),
        ];
        let cfg_now = get_config();
        let state_val = J::Object(self.state.clone());
        // Preserve last valid Home-board NN V(s) reading across empty `(+0)` event/transition packets
        let prev_pace = ui_lock()
            .lock()
            .ok()
            .and_then(|u| {
                if u.telemetry.card_id == card_id && turn_val >= u.telemetry.turn {
                    u.telemetry.pace_checkpoint.clone()
                } else {
                    None
                }
            });
        let pace_checkpoint = nn_ev::evaluate_nn_run_pace(&state_val, self.scenario_id, turn_val, &cfg_now)
            .or(prev_pace)
            .or_else(|| gemini::evaluate_run_pace(turn_val, stats_arr, &cfg_now.strategy_coach.blueprint));

        let snap = TelemetrySnap {
            active: true,
            card_id,
            support_card_ids,
            chara_name: cat.chara_name(card_id),
            scenario_id: self.scenario_id,
            scenario_label: scenario_label(self.scenario_id).into(),
            turn: turn_val,
            vital: j_i64(chara.get("vital")),
            max_vital: j_i64(chara.get("max_vital")).max(100),
            mood: j_i64(chara.get("motivation")),
            sp: j_i64(chara.get("skill_point")),
            fans: j_i64(chara.get("fans")),
            stats: stats_arr,
            facilities: extract_facilities(&self.state),
            gm_levels,
            gm_active_goddess: gm_active,
            gm_fragments: gm_frags,
            live_perf,
            live_mastered,
            running_style: j_i64(chara.get("running_style")),
            aptitudes: [
                j_i64(chara.get("proper_ground_turf")),
                j_i64(chara.get("proper_ground_dirt")),
                j_i64(chara.get("proper_distance_short")),
                j_i64(chara.get("proper_distance_mile")),
                j_i64(chara.get("proper_distance_middle")),
                j_i64(chara.get("proper_distance_long")),
            ],
            pace_checkpoint,
        };

        if let Ok(mut u) = ui_lock().lock() {
            u.telemetry = snap;
        }
    }

    fn publish_event_view(&self, current_events: &[J]) {
        let Some(ev) = current_events.first() else {
            if let Ok(mut u) = ui_lock().lock() {
                u.event_view = None;
            }
            return;
        };
        let choices_raw = event_choices(ev);
        if choices_raw.len() <= 1 {
            if let Ok(mut u) = ui_lock().lock() {
                u.event_view = None;
            }
            return;
        }
        let sid = j_i64(ev.get("story_id"));
        let cat = catalog();
        let sup_ids: Vec<i64> = self
            .state
            .get("chara_info")
            .and_then(|c| c.get("support_card_array"))
            .and_then(|a| a.as_array())
            .map(|a| a.iter().map(|r| j_i64(r.get("support_card_id"))).filter(|&x| x > 0).collect())
            .unwrap_or_default();
        let meta = cat.lookup_event_for_story(sid, &sup_ids);
        let title = if sid > 0 { cat.story_name(sid) } else { "Event".into() };
        let mut choices = Vec::new();
        for (idx, _) in choices_raw.iter().enumerate() {
            let summary = meta
                .and_then(|m| m.choices.get(idx))
                .map(|c| c.summary.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "(outcome not in database)".into());
            choices.push(EventChoiceSnap {
                slot: (idx + 1) as i32,
                summary,
            });
        }
        if let Ok(mut u) = ui_lock().lock() {
            u.event_view = Some(EventViewSnap { story_id: sid, title, choices });
        }
    }

    fn schedule_decision(&mut self, force: bool) {
        let Some(chara) = self.state.get("chara_info").and_then(|c| c.as_object()) else {
            return;
        };
        if !matches!(self.scenario_id, 3 | 5) {
            set_advice(AdviceSnap {
                category: "info".into(),
                headline: format!("UNSUPPORTED SCENARIO: {}", scenario_label(self.scenario_id)),
                subline: "Sweepy Brain supports Grand Live (3) and Grand Masters (5).".into(),
                ..Default::default()
            });
            return;
        }

        // Handle single-choice events locally without calling brain
        if let Some(ev) = self
            .state
            .get("unchecked_event_array")
            .and_then(|a| a.as_array())
            .and_then(|a| a.first())
        {
            if !is_multi_choice_event(ev) {
                let eid = j_i64(ev.get("event_id"));
                let sid = j_i64(ev.get("story_id"));
                self.active_single_choice = Some((eid, sid));
                let sub = if sid > 0 {
                    catalog().story_name(sid)
                } else {
                    format!("Single-choice event #{eid}")
                };
                set_advice(AdviceSnap {
                    category: "continue".into(),
                    headline: "CONTINUE EVENT (TAP THROUGH)".into(),
                    subline: sub,
                    action: AdviceAction::ContinueEvent,
                    ..Default::default()
                });
                return;
            }
        }

        let cur_turn = j_i64(chara.get("turn"));
        if cur_turn != self.rejected_turn {
            self.rejected_skills.clear();
            self.rejected_turn = cur_turn;
            if let Ok(mut sr) = self.shared_rejected.lock() {
                sr.0 = cur_turn;
                sr.1.clear();
            }
        }

        // Skip re-asking if already entered the exact race we advised this turn
        if !force {
            if let (Some(rsi), Some(adv_r)) = (
                self.state.get("race_start_info").and_then(|v| v.as_object()),
                self.last_advised_race.as_ref(),
            ) {
                let pid = j_i64(rsi.get("program_id"));
                if pid > 0 && adv_r.turn == cur_turn && adv_r.program_id == pid {
                    return;
                }
            }
        }

        let cfg = get_config();
        let advise_skills = cfg.advise_skills;
        let state_val = J::Object(self.state.clone());
        let mut stripped = strip_career_state(&state_val, Some(self.scenario_id));
        if !advise_skills {
            if let Some(J::Object(ci)) = stripped.get_mut("chara_info") {
                ci.insert("skill_point".into(), json!(0));
            }
        }

        let mut fp_src = stripped.clone();
        if !advise_skills {
            if let Some(m) = fp_src.as_object_mut() {
                m.remove("command_result");
                if let Some(J::Object(ci)) = m.get_mut("chara_info") {
                    ci.remove("skill_array");
                    ci.remove("skill_point");
                }
            }
        }
        let fp = canonical_json_sha256(&fp_src);
        if !force && self.last_fingerprint.as_deref() == Some(fp.as_str()) {
            return;
        }
        self.last_fingerprint = Some(fp);

        let use_offline = matches!(cfg.brain_engine.as_str(), "local_ev" | "nn_ev");
        if !use_offline && cfg.api_key.trim().is_empty() {
            set_advice(AdviceSnap {
                category: "error".into(),
                headline: "NO SWEEPY API KEY".into(),
                subline: "Open Insert -> Gameplay -> Sweepy Advisor -> Get Free Key (or switch to Local EV)".into(),
                ..Default::default()
            });
            return;
        }

        let viewer_hash = self.ensure_viewer_hash(None);
        let mut delta_map = JsonMap::new();
        delta_map.insert("drained_stories".into(), json!(self.pending_drained_stories));
        delta_map.insert("settled_races".into(), json!(self.pending_settled_races));
        delta_map.insert(
            "last_command".into(),
            self.last_command.clone().unwrap_or(J::Null),
        );
        delta_map.insert("needs_post_square_reload".into(), json!(false));
        delta_map.insert("rejected_programs".into(), json!([]));
        delta_map.insert("rejected_commands".into(), json!([]));
        delta_map.insert("rejected_squares".into(), json!([]));
        if self.scenario_id == 5 {
            delta_map.insert("rejected_skills".into(), json!(self.rejected_skills));
            delta_map.insert("rejected_wisdom".into(), json!(false));
        }
        let delta = J::Object(delta_map);

        let eff_mode = if cfg.mode == "parent_farmer" && self.scenario_id == 5 {
            "parent_farmer"
        } else {
            "scoremaxxer"
        };
        let mut opts_map = JsonMap::new();
        opts_map.insert("burn_clocks".into(), json!(cfg.burn_clocks));
        opts_map.insert("resume".into(), json!(self.resume_pending));
        opts_map.insert("scenario_id".into(), json!(self.scenario_id));
        opts_map.insert("mode".into(), json!(eff_mode));
        if eff_mode == "parent_farmer" {
            for (k, v) in build_parent_brain_options(&cfg.parent_config) {
                opts_map.insert(k, v);
            }
        }
        let options = J::Object(opts_map);
        self.resume_pending = false;

        if let Some(prev_cancel) = &self.active_cancel {
            prev_cancel.store(true, Ordering::Relaxed);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(cancel.clone());
        let my_gen = REQ_GEN.fetch_add(1, Ordering::SeqCst) + 1;

        let mode_tag = if eff_mode == "parent_farmer" { "Parent Farmer" } else { "Scoremaxxer" };
        set_advice(AdviceSnap {
            category: "searching".into(),
            headline: match cfg.brain_engine.as_str() {
                "nn_ev" => "TRAINED NN THINKING...".into(),
                "local_ev" => "LOCAL EV THINKING...".into(),
                _ => "ASKING SWEEPY...".into(),
            },
            subline: format!("Turn {cur_turn} · {} · {mode_tag}", scenario_label(self.scenario_id)),
            ..Default::default()
        });

        let state_snap = state_val;
        let scen_id = self.scenario_id;
        let burn_clocks = cfg.burn_clocks;
        let api_url = cfg.api_url.clone();
        let mut api_key = cfg.api_key.clone();
        let shared_advised = self.shared_advised.clone();
        let shared_rejected = self.shared_rejected.clone();
        let shared_consumed = self.shared_deltas_consumed.clone();

        std::thread::Builder::new()
            .name(format!("sweepy-decide-{my_gen}"))
            .spawn(move || {
                run_decide_worker(
                    my_gen,
                    cancel,
                    api_url,
                    &mut api_key,
                    viewer_hash,
                    stripped,
                    delta,
                    options,
                    state_snap,
                    scen_id,
                    cur_turn,
                    burn_clocks,
                    advise_skills,
                    shared_advised,
                    shared_rejected,
                    shared_consumed,
                );
            })
            .ok();
    }
}

fn extract_skill_buy_ids(decision: &J) -> (bool, Vec<i64>) {
    let op = decision.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let params = decision.get("params").and_then(|v| v.as_object());
    let raw_arr = if op == "terminal_skills" {
        params.and_then(|p| {
            p.get("gain_skill_info_array")
                .or_else(|| p.get("skill_select_array"))
                .or_else(|| p.get("skill_Select_array"))
        })
    } else if op == "rpc_step" {
        let ep = params
            .and_then(|p| p.get("endpoint"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if ep.ends_with("/gain_skills") {
            params.and_then(|p| p.get("payload")).and_then(|pl| {
                pl.get("gain_skill_info_array")
                    .or_else(|| pl.get("skill_select_array"))
                    .or_else(|| pl.get("skill_Select_array"))
            })
        } else {
            return (false, Vec::new());
        }
    } else {
        return (false, Vec::new());
    };

    let mut ids = Vec::new();
    if let Some(arr) = raw_arr.and_then(|v| v.as_array()) {
        for item in arr {
            let sid = item
                .get("skill_id")
                .and_then(|v| v.as_i64())
                .or_else(|| item.as_i64())
                .unwrap_or(0);
            if sid > 0 {
                ids.push(sid);
            }
        }
    }
    (true, ids)
}

#[allow(clippy::too_many_arguments)]
fn run_decide_worker(
    my_gen: u64,
    cancel: Arc<AtomicBool>,
    api_url: String,
    api_key: &mut String,
    viewer_hash: String,
    stripped: J,
    mut cur_delta: J,
    mut cur_options: J,
    state_snapshot: J,
    scen_id: i64,
    turn: i64,
    burn_clocks: bool,
    advise_skills: bool,
    shared_advised: Arc<Mutex<Option<AdvisedRace>>>,
    shared_rejected: Arc<Mutex<(i64, Vec<i64>)>>,
    shared_consumed: Arc<AtomicBool>,
) {
    let is_stale = || REQ_GEN.load(Ordering::SeqCst) != my_gen || cancel.load(Ordering::Relaxed);

    let mut rejected_skills: Vec<i64> = cur_delta
        .get("rejected_skills")
        .and_then(|a| a.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
        .unwrap_or_default();

    let mut transient_retries = 0u32;
    let mut stat_resets = 0u32;
    let mut probe_resets = 0u32;
    let mut skill_skips = 0u32;
    let mut decision: Option<J> = None;
    let mut local_decision: Option<local_ev::LocalDecision> = None;
    let mut last_err: Option<BrainError> = None;

    let cfg_start = get_config();
    if cfg_start.brain_engine == "nn_ev" {
        let ld = nn_ev::decide(&state_snapshot, scen_id, turn, &cfg_start);
        decision = Some(ld.decision.clone());
        local_decision = Some(ld);
    } else if cfg_start.brain_engine == "local_ev" {
        let ld = local_ev::decide(&state_snapshot, scen_id, turn, &cfg_start);
        decision = Some(ld.decision.clone());
        local_decision = Some(ld);
    } else {
    loop {
        if is_stale() {
            return;
        }
        if scen_id == 5 {
            if let Some(m) = cur_delta.as_object_mut() {
                m.insert("rejected_skills".into(), json!(rejected_skills));
            }
        }

        let res = client::decide(
            &api_url,
            api_key,
            &viewer_hash,
            &stripped,
            &cur_delta,
            &cur_options,
            scen_id,
            &cancel,
            |info| {
                if is_stale() {
                    return;
                }
                let elapsed_s = (info.get("elapsed_ms").and_then(|v| v.as_f64()).unwrap_or(0.0) / 1000.0).round() as i64;
                let q_depth = info.get("queue_depth").and_then(|v| v.as_i64()).unwrap_or(0);
                let st_lbl = info.get("status").and_then(|v| v.as_str()).unwrap_or("searching");
                let sub = if st_lbl == "queued" && q_depth > 0 {
                    format!("Queued (depth {q_depth}) · {elapsed_s}s")
                } else {
                    format!("Searching optimal line · {elapsed_s}s")
                };
                set_advice(AdviceSnap {
                    category: "searching".into(),
                    headline: "SWEEPY THINKING...".into(),
                    subline: sub,
                    action: AdviceAction::Searching,
                    ..Default::default()
                });
            },
            |new_key| {
                let k = new_key.to_string();
                update_config(|c| c.api_key = k, false, false);
                push_log("Sweepy API key refreshed automatically".into());
            },
        );

        let candidate = match res {
            Ok(d) => d,
            Err(err) => {
                if err.cancelled || is_stale() {
                    return;
                }
                let status = err.status_code;
                let code = err.code.as_deref();

                if status == Some(409) && code == Some("career_complete") {
                    let _ = client::close_career(&api_url, api_key, &viewer_hash, scen_id);
                    if !is_stale() {
                        set_advice(AdviceSnap {
                            category: "finish".into(),
                            headline: "CAREER COMPLETE!".into(),
                            subline: "Finish your career on the final screen".into(),
                            action: AdviceAction::ManualPause {
                                reason: "Career complete".into(),
                            },
                            ..Default::default()
                        });
                        set_brain_status("ready", format!("T{turn} Complete"));
                        push_log(format!("T{turn}: Career complete"));
                    }
                    return;
                }

                let is_transient_status = matches!(status, Some(502 | 503 | 504))
                    && !matches!(code, Some("scenario_unavailable" | "gm_disabled"));
                let is_transient_transport = status.is_none()
                    && code != Some("cancelled")
                    && (err.message.starts_with("decide request failed (")
                        || err.message.starts_with("job poll failed ("));
                if (is_transient_status || is_transient_transport) && transient_retries < 3 {
                    transient_retries += 1;
                    let lbl = status.map(|s| format!("HTTP {s}")).unwrap_or_else(|| "network error".into());
                    push_log(format!("T{turn}: Brain transient failure ({lbl}); retry {transient_retries}/3"));
                    std::thread::sleep(Duration::from_millis((1000 + 800 * (transient_retries - 1) as u64).min(3500)));
                    continue;
                }

                if status == Some(422) && code == Some("stat_regression") && stat_resets < 2 {
                    stat_resets += 1;
                    push_log(format!("T{turn}: Stats dropped; brain session reset {stat_resets}/2"));
                    let _ = client::close_career(&api_url, api_key, &viewer_hash, scen_id);
                    if let Some(m) = cur_options.as_object_mut() {
                        m.insert("resume".into(), json!(true));
                    }
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }

                if status == Some(429) && code == Some("probe_cap") && probe_resets < 4 {
                    probe_resets += 1;
                    push_log(format!("T{turn}: Probe cap reached; brain session reset {probe_resets}/4"));
                    let _ = client::close_career(&api_url, api_key, &viewer_hash, scen_id);
                    if let Some(m) = cur_options.as_object_mut() {
                        m.insert("resume".into(), json!(true));
                    }
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }

                last_err = Some(err);
                break;
            }
        };

        let (is_skill_buy, skill_ids) = extract_skill_buy_ids(&candidate);
        if !advise_skills && is_skill_buy {
            let mut added_new = false;
            for sid in skill_ids {
                if !rejected_skills.contains(&sid) {
                    rejected_skills.push(sid);
                    added_new = true;
                }
            }
            if scen_id == 5 && added_new && skill_skips < 12 {
                skill_skips += 1;
                if let Some(dm) = cur_delta.as_object_mut() {
                    dm.insert("drained_stories".into(), json!([]));
                    dm.insert("settled_races".into(), json!([]));
                    dm.insert("last_command".into(), J::Null);
                    dm.insert("rejected_skills".into(), json!(rejected_skills));
                }
                if let Some(om) = cur_options.as_object_mut() {
                    om.insert("resume".into(), json!(false));
                }
                set_advice(AdviceSnap {
                    category: "searching".into(),
                    headline: "SKIPPING SKILL BUY...".into(),
                    subline: format!("Asking Sweepy for non-skill action (T{turn})"),
                    action: AdviceAction::Searching,
                    ..Default::default()
                });
                continue;
            }
            if !is_stale() {
                shared_consumed.store(true, Ordering::Relaxed);
                if let Ok(mut sr) = shared_rejected.lock() {
                    sr.0 = turn;
                    sr.1 = rejected_skills;
                }
                set_advice(AdviceSnap {
                    category: if turn >= 78 { "finish".into() } else { "info".into() },
                    headline: if turn >= 78 { "FINISH CAREER".into() } else { "PROCEED (SKILL BUY SKIPPED)".into() },
                    subline: "Advise Skills is OFF — pick skills yourself or continue".into(),
                    action: AdviceAction::ManualPause {
                        reason: if turn >= 78 {
                            "Career finish / final skills".into()
                        } else {
                            "Skill buy skipped — review manually".into()
                        },
                    },
                    ..Default::default()
                });
                set_brain_status("ready", format!("T{turn} OK"));
            }
            return;
        }

        decision = Some(candidate);
        break;
    }
    }

    if is_stale() {
        return;
    }

    let Some(dec) = decision else {
        let msg = last_err
            .map(|e| e.message)
            .unwrap_or_else(|| "Unknown Sweepy error".into());
        set_advice(AdviceSnap {
            category: "error".into(),
            headline: "SWEEPY SERVER ERROR".into(),
            subline: msg.clone(),
            action: AdviceAction::ManualPause {
                reason: format!("Sweepy server error: {msg}"),
            },
            ..Default::default()
        });
        set_brain_status("error", msg.chars().take(80).collect::<String>());
        push_log(format!("T{turn}: ERROR {msg}"));
        return;
    };

    shared_consumed.store(true, Ordering::Relaxed);
    if scen_id == 5 {
        if let Ok(mut sr) = shared_rejected.lock() {
            sr.0 = turn;
            sr.1 = rejected_skills;
        }
    }

    let op = dec.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let params = dec.get("params").and_then(|v| v.as_object());
    if matches!(op, "race_macro" | "race_resume_macro") {
        let pid = params
            .and_then(|p| p.get("program_id"))
            .and_then(|v| v.as_i64())
            .filter(|&p| p > 0)
            .or_else(|| {
                state_snapshot
                    .get("race_start_info")
                    .and_then(|r| r.get("program_id"))
                    .and_then(|v| v.as_i64())
            })
            .or_else(|| {
                state_snapshot
                    .get("chara_info")
                    .and_then(|c| c.get("race_program_id"))
                    .and_then(|v| v.as_i64())
            })
            .unwrap_or(0);
        if pid > 0 {
            if let Ok(mut ar) = shared_advised.lock() {
                *ar = Some(AdvisedRace {
                    turn,
                    program_id: pid,
                    mandatory: params.and_then(|p| p.get("mandatory")).and_then(|v| v.as_bool()).unwrap_or(false),
                    target_rank: params.and_then(|p| p.get("target_rank")).and_then(|v| v.as_i64()).unwrap_or(18) as i32,
                });
            }
        }
    } else if op == "venus_race_macro" {
        // Grand Masters scenario races (Growth Race T24, WBC T48, SWBC T72, GM Final)
        // are always must-win 1st-place races: pause & hand over to clock if we finish P2+.
        if let Ok(mut ar) = shared_advised.lock() {
            *ar = Some(AdvisedRace {
                turn,
                program_id: 0,
                mandatory: true,
                target_rank: 1,
            });
        }
    }

    let cfg_now = get_config();
    let base_adv = apply_scoremaxxer_schedule_override(
        format_decision(&dec, &state_snapshot, burn_clocks),
        &state_snapshot,
        turn,
        &cfg_now,
    );
    // Log full-board snapshot (stats, GM pyramid, all 5 facilities + shards + races) for post-run analysis
    if matches!(
        base_adv.action,
        AdviceAction::Training { .. }
            | AdviceAction::Rest { .. }
            | AdviceAction::Outing { .. }
            | AdviceAction::Infirmary
            | AdviceAction::Wisdom
            | AdviceAction::Race { .. }
    ) {
        if let Some(board_line) = gemini::format_board_audit_line(&state_snapshot, turn, scen_id) {
            crate::tools::log(&board_line);
        }
    }
    let coach_res = gemini::maybe_review_decision(
        base_adv,
        &state_snapshot,
        turn,
        scen_id,
        &cfg_now,
        &cancel,
        local_decision.as_ref(),
    );
    if is_stale() {
        return;
    }
    let adv = coach_res.advice;
    let was_override = coach_res
        .note
        .as_deref()
        .map(|n| n.contains("OVERRIDE") || n.contains("HARD HOLD"))
        .unwrap_or(false);
    memory::note_decision(turn, &adv.action, was_override, coach_res.note.as_deref());
    if matches!(
        &adv.action,
        AdviceAction::ManualPause { reason } if reason.contains("Career finish") || reason.contains("Career complete")
    ) {
        memory::finalize_current_run(true, &cfg_now);
    }
    if let Some(coach_note) = coach_res.note {
        push_log(format!("T{turn}: {coach_note}"));
    }
    if let AdviceAction::Race {
        program_id: pid,
        mandatory,
        clock_limit,
        ..
    } = &adv.action
    {
        if *pid > 0 && !*mandatory {
            if let Ok(mut ar) = shared_advised.lock() {
                *ar = Some(AdvisedRace {
                    turn,
                    program_id: *pid,
                    mandatory: false,
                    target_rank: *clock_limit as i32,
                });
            }
        }
    }
    let log_line = if adv.subline.is_empty() {
        format!("T{turn}: {}", adv.headline)
    } else {
        format!("T{turn}: {} — {}", adv.headline, adv.subline)
    };
    set_advice(adv);
    set_brain_status("ready", format!("T{turn} OK"));
    push_log(log_line);
}

/// Check whether a scheduled race in `parent_config.race_schedule` should actually run on `turn`,
/// enforcing Parent-Farming safety guardrails:
///   1) Race command (`401`) must be enabled.
///   2) Aptitude Guard: skip races where trainee's surface or distance aptitude is C or worse (`< 6`).
///   3) Fatigue Death-Spiral Guard: never force a 3rd+ consecutive race if `energy < 45`, `mood <= 3`,
///      or any bad condition (e.g. Skin Outbreak) is active.
pub(crate) fn scheduled_race_for_turn(
    state: &J,
    turn: i64,
    cfg: &SweepyConfig,
) -> Result<Option<i64>, String> {
    if cfg.mode != "parent_farmer" && !cfg.force_schedule_in_scoremaxxer {
        return Ok(None);
    }
    let eff_turn = if turn > 0 {
        turn
    } else {
        j_i64(state.get("chara_info").and_then(|c| c.get("turn")))
    };
    if eff_turn <= 0 {
        return Ok(None);
    }
    let Some(&pid) = cfg.parent_config.race_schedule.get(&eff_turn.to_string()) else {
        return Ok(None);
    };
    if pid <= 0 {
        return Ok(None);
    }
    if let Some(race_row) = find_command_row(state, 401) {
        if let Some(en) = race_row.get("is_enable").and_then(|v| v.as_i64()) {
            if en == 0 {
                return Err("Race command disabled".into());
            }
        }
    }

    let info = catalog().race_info(pid);

    // Aptitude Guard: skip forced race if surface or distance aptitude is C or worse (< 6 = B)
    let chara = state.get("chara_info");
    let turf_apt = j_i64(chara.and_then(|c| c.get("proper_ground_turf")));
    let dirt_apt = j_i64(chara.and_then(|c| c.get("proper_ground_dirt")));
    if (turf_apt > 0 || dirt_apt > 0) && info.distance > 0 {
        let ground_apt = if info.ground.eq_ignore_ascii_case("Dirt") {
            dirt_apt
        } else {
            turf_apt
        };
        let dist_apt = if info.distance <= 1400 {
            j_i64(chara.and_then(|c| c.get("proper_distance_short")))
        } else if info.distance <= 1800 {
            j_i64(chara.and_then(|c| c.get("proper_distance_mile")))
        } else if info.distance <= 2400 {
            j_i64(chara.and_then(|c| c.get("proper_distance_middle")))
        } else {
            j_i64(chara.and_then(|c| c.get("proper_distance_long")))
        };
        if ground_apt < 6 || dist_apt < 6 {
            return Err(format!(
                "Skip [SCHED] {} ({}m {}): aptitude < B (ground={ground_apt}, dist={dist_apt})",
                info.name, info.distance, info.ground
            ));
        }
    }

    // Race Fatigue Death-Spiral Guard: only applies outside parent_farmer mode!
    // In parent_farmer mode, users intentionally schedule dense G1 chains (e.g. T67-T72 Senior Autumn G1s)
    // to farm white sparks/affinity and accept consecutive-race fatigue rather than skipping G1s.
    if cfg.mode != "parent_farmer" {
        let consec = gemini::consecutive_races_before(state, eff_turn);
        if consec >= 2 {
            let vital = j_i64(chara.and_then(|c| c.get("vital")));
            let mood = j_i64(chara.and_then(|c| c.get("motivation")));
            let bad = gemini::extract_bad_conditions(state);
            if vital < 45 || mood <= 3 || !bad.is_empty() {
                return Err(format!(
                    "Skip [SCHED] {}: {consec} consecutive races + low health (EN:{vital} M:{mood} bad:{})",
                    info.name,
                    if bad.is_empty() { "none".to_string() } else { bad.join(",") }
                ));
            }
        }
    }

    Ok(Some(pid))
}

/// Pure helper: when running Scoremaxxer with `force_schedule_in_scoremaxxer = true`, override
/// normal Home commands (`Training` / `Rest` / `Outing` / `Infirmary`) — AND training-only Blue/Yellow
/// Goddess Wisdom — on turns present in `parent_config.race_schedule` to enter that scheduled race,
/// while preserving Red Goddess Wisdom, monster >=65-stat rainbows, mandatory goal races, events,
/// and parent-farming fatigue/aptitude guardrails.
pub(crate) fn apply_scoremaxxer_schedule_override(
    advice: AdviceSnap,
    state: &J,
    turn: i64,
    cfg: &SweepyConfig,
) -> AdviceSnap {
    let enforce_sched = (cfg.mode == "parent_farmer" && cfg.brain_engine != "sweepy_api")
        || (cfg.mode != "parent_farmer" && cfg.force_schedule_in_scoremaxxer);
    if !enforce_sched {
        return advice;
    }
    // Never waste an ALREADY-ACTIVE Blue/Yellow training burst on an optional [SCHED] race!
    if matches!(
        gemini::parse_gm_pyramid(state).and_then(|p| p.active_goddess).as_deref(),
        Some("Blue" | "Yellow")
    ) {
        return advice;
    }
    let is_home_action = matches!(
        advice.action,
        AdviceAction::Training { .. }
            | AdviceAction::Rest { .. }
            | AdviceAction::Outing { .. }
            | AdviceAction::Infirmary
    );
    // On a [SCHED] race turn, NEVER waste a Blue or Yellow Goddess burst (training-only!) —
    // override them with the scheduled race. Only keep RED Goddess Wisdom (gives +35% Race Bonus!).
    let is_non_red_wisdom = if matches!(advice.action, AdviceAction::Wisdom) {
        let ready = gemini::parse_gm_pyramid(state).and_then(|p| p.ready_burst);
        matches!(ready.as_deref(), Some("Blue" | "Yellow"))
    } else {
        false
    };
    if !is_home_action && !is_non_red_wisdom {
        return advice;
    }

    let pid = match scheduled_race_for_turn(state, turn, cfg) {
        Ok(Some(pid)) => pid,
        Ok(None) => return advice,
        Err(reason) => {
            crate::tools::log(&format!("[sweepy] T{turn} {reason}"));
            return advice;
        }
    };

    // Monster Rainbow Guard: only let a >= +65 stat, <= 15% fail training beat an optional [SCHED]
    // race in Scoremaxxer mode — NEVER skip scheduled G1 races in Parent Farmer mode!
    if cfg.mode != "parent_farmer" {
        if let AdviceAction::Training { facility_idx, .. } = advice.action {
            let empty = std::collections::BTreeMap::new();
            let facs = gemini::extract_facility_table(state, &empty);
            if let Some(f) = facs.iter().find(|r| r.facility_idx == facility_idx) {
                if f.total_stat >= 65 && f.fail_pct <= 15 {
                    crate::tools::log(&format!(
                        "[sweepy] T{turn} Skip [SCHED] #{pid}: keeping monster {} rainbow (+{}st, {}%f)",
                        f.facility.to_uppercase(),
                        f.total_stat,
                        f.fail_pct
                    ));
                    return advice;
                }
            }
        }
    }

    let info = catalog().races.get(&pid).cloned().unwrap_or(catalog::RaceInfo {
        program_id: pid,
        name: format!("Race #{pid}"),
        grade: String::new(),
        track: String::new(),
        distance: 0,
        ground: String::new(),
        need_fans: 0,
        first_place_fans: 0,
    });
    let mut meta_bits = Vec::new();
    if !info.grade.is_empty() { meta_bits.push(info.grade.clone()); }
    if !info.track.is_empty() { meta_bits.push(info.track.clone()); }
    if info.distance > 0 { meta_bits.push(format!("{}m", info.distance)); }
    if !info.ground.is_empty() { meta_bits.push(info.ground.clone()); }
    let meta_str = meta_bits.join(" · ");
    let tag = if cfg.mode == "parent_farmer" {
        "Scheduled Parent Race"
    } else {
        "Forced schedule (Scoremaxxer)"
    };
    let subline = if meta_str.is_empty() {
        tag.into()
    } else {
        format!("{meta_str}  |  {tag}")
    };
    AdviceSnap {
        category: "race".into(),
        headline: format!("ENTER RACE: {} [SCHED]", info.name),
        subline,
        action: AdviceAction::Race {
            phase: "entry".into(),
            program_id: pid,
            race_name: info.name,
            running_style: 0,
            mandatory: false,
            clock_limit: if cfg.burn_clocks { 1 } else { 18 },
        },
        ..Default::default()
    }
}

// ── Human-Readable Decision Formatter ────────────────────────────────────────

pub(crate) fn find_command_row<'a>(state: &'a J, cmd_id: i64) -> Option<&'a J> {
    for k in ["home_info", "live_data_set", "venus_data_set"] {
        if let Some(arr) = state.get(k).and_then(|b| b.get("command_info_array")).and_then(|a| a.as_array()) {
            for row in arr {
                if j_i64(row.get("command_id")) == cmd_id {
                    return Some(row);
                }
            }
        }
    }
    if let Some(arr) = state.get("command_info_array").and_then(|a| a.as_array()) {
        for row in arr {
            if j_i64(row.get("command_id")) == cmd_id {
                return Some(row);
            }
        }
    }
    None
}

pub(crate) fn summarize_training_row(row: Option<&J>) -> String {
    let Some(row) = row else { return String::new() };
    let mut parts = Vec::new();
    let mut sp = 0i64;
    let mut energy = 0i64;
    if let Some(arr) = row.get("params_inc_dec_info_array").and_then(|a| a.as_array()) {
        for item in arr {
            let t = j_i64(item.get("target_type"));
            let v = j_i64(item.get("value"));
            if v == 0 {
                continue;
            }
            match t {
                1 => parts.push(format!("Spd {v:+}")),
                2 => parts.push(format!("Sta {v:+}")),
                3 => parts.push(format!("Pow {v:+}")),
                4 => parts.push(format!("Gut {v:+}")),
                5 => parts.push(format!("Wit {v:+}")),
                30 => sp += v,
                10 => energy += v,
                _ => {}
            }
        }
    }
    if sp != 0 {
        parts.push(format!("SP {sp:+}"));
    }
    if energy != 0 {
        parts.push(format!("Energy {energy:+}"));
    }
    let fail = j_i64(row.get("failure_rate"));
    if fail > 0 {
        parts.push(format!("Fail {fail}%"));
    }
    parts.join(" · ")
}

fn active_goddess_in_state(state: &J) -> &'static str {
    if let Some(arr) = state
        .get("venus_data_set")
        .and_then(|v| v.get("venus_spirit_active_effect_info_array"))
        .and_then(|a| a.as_array())
    {
        for eff in arr {
            let gid = j_i64(eff.get("chara_id"));
            if matches!(gid, 9040..=9042) {
                return goddess_label(gid);
            }
        }
    }
    "Goddess Wisdom"
}

fn format_skill_list(raw_arr: Option<&J>, title_prefix: &str) -> AdviceSnap {
    let cat = catalog();
    let mut names = Vec::new();
    if let Some(arr) = raw_arr.and_then(|v| v.as_array()) {
        for item in arr {
            let sid = item
                .get("skill_id")
                .and_then(|v| v.as_i64())
                .or_else(|| item.as_i64())
                .unwrap_or(0);
            if sid > 0 {
                names.push(cat.skill_name(sid));
            }
        }
    }
    if names.is_empty() {
        return AdviceSnap {
            category: "skills".into(),
            headline: "NO SKILLS TO BUY".into(),
            subline: "Proceed without buying skills".into(),
            action: AdviceAction::ManualPause {
                reason: "Skill screen (no skills to buy)".into(),
            },
            ..Default::default()
        };
    }
    let (headline, subline) = if names.len() == 1 {
        (
            format!("BUY SKILL: {}", names[0]),
            "Open Skills menu and purchase this skill".into(),
        )
    } else {
        let preview = names.iter().take(6).cloned().collect::<Vec<_>>().join(", ");
        let suffix = if names.len() > 6 {
            format!(" (+{} more)", names.len() - 6)
        } else {
            String::new()
        };
        (format!("{title_prefix} ({})", names.len()), format!("{preview}{suffix}"))
    };
    AdviceSnap {
        category: "skills".into(),
        headline: headline.clone(),
        subline,
        extra_lines: names,
        action: AdviceAction::ManualPause { reason: headline },
        ..Default::default()
    }
}

fn format_race_macro(op: &str, params: &JsonMap<String, J>, state: &J, burn_clocks: bool) -> AdviceSnap {
    let pid = j_i64(params.get("program_id"))
        .max(j_i64(state.get("race_start_info").and_then(|r| r.get("program_id"))))
        .max(j_i64(state.get("chara_info").and_then(|c| c.get("race_program_id"))));
    let turn_now = j_i64(state.get("chara_info").and_then(|c| c.get("turn")));
    let mandatory = params.get("mandatory").and_then(|v| v.as_bool()).unwrap_or(false);
    let info = if pid > 0 {
        catalog().race_info(pid)
    } else if !mandatory && gemini::needs_maiden_win(state, turn_now) {
        catalog::RaceInfo {
            program_id: 0,
            name: "Maiden Race".into(),
            grade: "Maiden".into(),
            track: String::new(),
            distance: 0,
            ground: String::new(),
            need_fans: 0,
            first_place_fans: 500,
        }
    } else {
        catalog::RaceInfo {
            program_id: 0,
            name: "Scheduled Race".into(),
            grade: String::new(),
            track: String::new(),
            distance: 0,
            ground: String::new(),
            need_fans: 0,
            first_place_fans: 0,
        }
    };
    let phase = params
        .get("phase")
        .and_then(|v| v.as_str())
        .unwrap_or(if op == "race_resume_macro" { "start" } else { "entry" });
    let style_id = j_i64(params.get("running_style"));
    let style_str = running_style_label(style_id);
    let target_rank = j_i64(params.get("target_rank"));
    let target_rank = if target_rank > 0 { target_rank } else { 18 };
    let clock_limit = if burn_clocks { 1 } else { target_rank };

    let mut meta_bits = Vec::new();
    if !info.grade.is_empty() { meta_bits.push(info.grade.clone()); }
    if !info.track.is_empty() { meta_bits.push(info.track.clone()); }
    if info.distance > 0 { meta_bits.push(format!("{}m", info.distance)); }
    if !info.ground.is_empty() { meta_bits.push(info.ground.clone()); }
    let meta_str = meta_bits.join(" · ");

    let (headline, subline) = if op == "race_resume_macro" && matches!(phase, "end" | "out") {
        (format!("FINISH RACE: {}", info.name), "Tap through the race results screen".into())
    } else if op == "race_resume_macro" {
        let mut parts = Vec::new();
        if !style_str.is_empty() { parts.push(format!("Style: {style_str}")); }
        if !meta_str.is_empty() { parts.push(meta_str); }
        if mandatory && clock_limit < 18 { parts.push(format!("Clock if > P{clock_limit}")); }
        let sub = if parts.is_empty() { "Start the race".into() } else { parts.join("  |  ") };
        (format!("START RACE: {}", info.name), sub)
    } else {
        let mut parts = Vec::new();
        if !meta_str.is_empty() { parts.push(meta_str); }
        if !style_str.is_empty() { parts.push(format!("Style: {style_str}")); }
        if mandatory && clock_limit < 18 { parts.push(format!("Clock if > P{clock_limit}")); }
        (format!("ENTER RACE: {}", info.name), parts.join("  |  "))
    };

    AdviceSnap {
        category: "race".into(),
        headline,
        subline,
        action: AdviceAction::Race {
            phase: phase.to_string(),
            program_id: pid,
            race_name: info.name,
            running_style: style_id,
            mandatory,
            clock_limit,
        },
        ..Default::default()
    }
}

pub fn format_decision(decision: &J, state: &J, burn_clocks: bool) -> AdviceSnap {
    let op = decision.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let empty_map = JsonMap::new();
    let params = decision.get("params").and_then(|v| v.as_object()).unwrap_or(&empty_map);

    if op == "rpc_step" {
        let endpoint = params.get("endpoint").and_then(|v| v.as_str()).unwrap_or("");
        let payload = params.get("payload").and_then(|v| v.as_object()).unwrap_or(&empty_map);

        if endpoint.ends_with("/exec_command") {
            let raw_cmd = j_i64(payload.get("command_id"));
            let grp_cmd = j_i64(payload.get("command_group_id"));
            let eff_cmd = if raw_cmd != 0 { raw_cmd } else { grp_cmd };
            let select_id = j_i64(payload.get("select_id"));
            let cmd_type = j_i64(payload.get("command_type"));

            let (mut headline, mut category, fac_idx): (String, String, Option<usize>) = match eff_cmd {
                101 => ("TRAIN SPEED".into(), "training".into(), Some(0)),
                105 => ("TRAIN STAMINA".into(), "training".into(), Some(1)),
                102 => ("TRAIN POWER".into(), "training".into(), Some(2)),
                103 => ("TRAIN GUTS".into(), "training".into(), Some(3)),
                106 => ("TRAIN WIT".into(), "training".into(), Some(4)),
                601 => ("SUMMER SPEED".into(), "training".into(), Some(0)),
                602 => ("SUMMER STAMINA".into(), "training".into(), Some(1)),
                603 => ("SUMMER POWER".into(), "training".into(), Some(2)),
                604 => ("SUMMER GUTS".into(), "training".into(), Some(3)),
                605 => ("SUMMER WIT".into(), "training".into(), Some(4)),
                701 => ("REST".into(), "rest".into(), None),
                801 => ("INFIRMARY".into(), "infirmary".into(), None),
                301..=303 => ("RECREATION (SOLO OUTING)".into(), "outing".into(), None),
                304 | 901 => ("SUMMER REST / OUTING".into(), "outing".into(), None),
                390 => ("PAL / GROUP OUTING".into(), "outing".into(), None),
                401 => ("RACE".into(), "race".into(), None),
                _ => (format!("COMMAND #{eff_cmd}"), "info".into(), None),
            };

            let subline = if category == "training" {
                let row = find_command_row(state, raw_cmd).or_else(|| find_command_row(state, eff_cmd));
                summarize_training_row(row)
            } else if category == "outing" || cmd_type == 3 {
                category = "outing".into();
                if eff_cmd == 390 || select_id > 0 {
                    headline = "PAL / GROUP OUTING".into();
                    if matches!(select_id, 9040..=9042) {
                        format!("Choose Recreation -> {}", goddess_label(select_id))
                    } else if select_id > 0 {
                        format!("Choose Recreation -> Pal / Date outing (slot {select_id})")
                    } else {
                        "Choose Recreation -> Pal / Group outing".into()
                    }
                } else if matches!(eff_cmd, 304 | 901) {
                    headline = "SUMMER REST / OUTING".into();
                    "Take Rest / Recreation during Summer Camp".into()
                } else {
                    headline = "RECREATION (SOLO OUTING)".into();
                    "Choose regular Recreation (not Pal outing)".into()
                }
            } else if category == "rest" {
                "Recover energy on the home screen".into()
            } else if category == "infirmary" {
                "Visit Infirmary to cure negative condition".into()
            } else {
                String::new()
            };

            let is_summer = matches!(eff_cmd, 601..=605 | 304 | 901)
                || matches!(
                    state.get("chara_info").map(|c| j_i64(c.get("turn"))).unwrap_or(0),
                    37..=40 | 61..=64
                );
            let action = if let Some(idx) = fac_idx {
                AdviceAction::Training {
                    facility_idx: idx,
                    command_id: eff_cmd,
                    is_summer,
                }
            } else if category == "outing" || cmd_type == 3 {
                if matches!(eff_cmd, 304 | 901) && select_id == 0 {
                    AdviceAction::Rest { is_summer: true }
                } else {
                    AdviceAction::Outing {
                        is_pal: eff_cmd == 390 || select_id > 0,
                        select_id,
                        is_summer,
                    }
                }
            } else if category == "rest" {
                AdviceAction::Rest { is_summer }
            } else if category == "infirmary" {
                AdviceAction::Infirmary
            } else if category == "race" {
                AdviceAction::Race {
                    phase: "entry".into(),
                    program_id: 0,
                    race_name: String::new(),
                    running_style: 0,
                    mandatory: true,
                    clock_limit: if burn_clocks { 1 } else { 18 },
                }
            } else {
                AdviceAction::ManualPause {
                    reason: headline.clone(),
                }
            };

            return AdviceSnap {
                category,
                headline,
                subline,
                highlight_facility: fac_idx,
                action,
                ..Default::default()
            };
        }

        if endpoint.ends_with("/check_event") {
            let mut choice_num = j_i64(payload.get("choice_number")) as i32;
            let ev = state
                .get("unchecked_event_array")
                .and_then(|a| a.as_array())
                .and_then(|a| a.first());
            let choice_count = ev.map(|e| event_choices(e).len()).unwrap_or(2);
            let sid = ev.map(|e| j_i64(e.get("story_id"))).unwrap_or(0);
            let ev_name = if sid > 0 {
                catalog().story_name(sid)
            } else {
                format!("Event #{}", j_i64(payload.get("event_id")))
            };
            // Honor user event_locks locally in BOTH Scoremaxxer and Parent Farmer modes!
            let mut locked_override = false;
            if sid > 0 && choice_count >= 2 {
                let cfg = get_config();
                let locks = &cfg.parent_config.event_locks;
                if !locks.is_empty() {
                    let card_id = state
                        .get("chara_info")
                        .map(|c| j_i64(c.get("card_id")))
                        .unwrap_or(0);
                    let sup_ids: Vec<i64> = state
                        .get("chara_info")
                        .and_then(|c| c.get("support_card_array"))
                        .and_then(|a| a.as_array())
                        .map(|a| a.iter().map(|r| j_i64(r.get("support_card_id"))).filter(|&x| x > 0).collect())
                        .unwrap_or_default();
                    let matched_ci = locks
                        .get(&format!("{sid}:{card_id}"))
                        .copied()
                        .or_else(|| {
                            sup_ids
                                .iter()
                                .find_map(|sc| locks.get(&format!("{sid}:{sc}")).copied())
                        })
                        .or_else(|| locks.get(&sid.to_string()).copied());
                    if let Some(ci) = matched_ci {
                        let slot = ci + 1;
                        if slot >= 1 && (slot as usize) <= choice_count {
                            choice_num = slot;
                            locked_override = true;
                        }
                    }
                }
            }
            if choice_num <= 0 {
                return AdviceSnap {
                    category: "continue".into(),
                    headline: "CONTINUE EVENT".into(),
                    subline: ev_name,
                    action: AdviceAction::ContinueEvent,
                    ..Default::default()
                };
            }
            let lock_tag = if locked_override { " [LOCKED]" } else { "" };
            return AdviceSnap {
                category: "event".into(),
                headline: format!("PICK CHOICE #{choice_num}{lock_tag}"),
                subline: format!("Event: {ev_name} (Choice {choice_num} from top)"),
                highlight_choice_slot: Some(choice_num),
                action: AdviceAction::EventChoice {
                    slot: choice_num,
                    choice_count,
                },
                ..Default::default()
            };
        }

        if endpoint.ends_with("/master_square") {
            let sq_id = j_i64(payload.get("square_id"));
            let sq_meta = catalog().square_info(sq_id);
            let lesson = params.get("lesson").and_then(|v| v.as_object());
            let title = lesson
                .and_then(|l| l.get("label"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().to_string())
                .unwrap_or(sq_meta.title);
            let effect = lesson
                .and_then(|l| l.get("detail"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().to_string())
                .unwrap_or(sq_meta.effect);
            let kind = lesson
                .and_then(|l| l.get("kind"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or(sq_meta.kind);

            let mut slot_num: Option<i64> = None;
            if let Some(board) = state
                .get("live_data_set")
                .and_then(|l| l.get("next_square_info_array"))
                .and_then(|a| a.as_array())
            {
                for (idx, row) in board.iter().enumerate() {
                    if j_i64(row.get("square_id")) == sq_id {
                        let sn = j_i64(row.get("square_num"));
                        slot_num = Some(if sn > 0 { sn } else { (idx + 1) as i64 });
                        break;
                    }
                }
            }
            let kind_word = if kind == "song" { "SONG" } else { "LESSON" };
            let slot_txt = slot_num.map(|n| format!(" (Slot #{n})")).unwrap_or_default();
            return AdviceSnap {
                category: "lesson".into(),
                headline: format!("BUY {kind_word}: {title}{slot_txt}"),
                subline: if effect.is_empty() { format!("Square ID {sq_id}") } else { effect },
                action: AdviceAction::LiveSquare {
                    square_id: sq_id,
                    slot: slot_num,
                    title,
                },
                ..Default::default()
            };
        }

        if endpoint.ends_with("/live_start") {
            return AdviceSnap {
                category: "concert".into(),
                headline: "START GRAND LIVE CONCERT".into(),
                subline: "Tap the Concert button to perform now".into(),
                action: AdviceAction::LiveConcert,
                ..Default::default()
            };
        }

        if endpoint.ends_with("/spirit_use") {
            let g = active_goddess_in_state(state);
            return AdviceSnap {
                category: "wisdom".into(),
                headline: format!("ACTIVATE {}", g.to_uppercase()),
                subline: "Use Goddess Wisdom on the home screen before training".into(),
                action: AdviceAction::Wisdom,
                ..Default::default()
            };
        }

        if endpoint.ends_with("/gain_skills") {
            let raw_arr = payload
                .get("gain_skill_info_array")
                .or_else(|| payload.get("skill_select_array"))
                .or_else(|| payload.get("skill_Select_array"));
            return format_skill_list(raw_arr, "BUY SKILLS");
        }

        if endpoint.ends_with("/factor_select") {
            let names: Vec<String> = payload
                .get("skill_id_array")
                .and_then(|a| a.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_i64()).map(|id| catalog().skill_name(id)).collect())
                .unwrap_or_default();
            if !names.is_empty() {
                return AdviceSnap {
                    category: "evolve".into(),
                    headline: format!("EVOLVE {} SKILL(S)", names.len()),
                    subline: names.join(", "),
                    extra_lines: names,
                    action: AdviceAction::ManualPause {
                        reason: "Skill evolution screen".into(),
                    },
                    ..Default::default()
                };
            }
            return AdviceSnap {
                category: "evolve".into(),
                headline: "CONFIRM SKILL EVOLUTION".into(),
                subline: "Confirm / skip evolution screen".into(),
                action: AdviceAction::ManualPause {
                    reason: "Skill evolution confirmation".into(),
                },
                ..Default::default()
            };
        }

        if endpoint.ends_with("/minigame_end") {
            return AdviceSnap {
                category: "minigame".into(),
                headline: "PLAY MINIGAME".into(),
                subline: "Complete the minigame (Claw Machine, etc.)".into(),
                action: AdviceAction::ManualPause {
                    reason: "Minigame (Claw Machine, etc.)".into(),
                },
                ..Default::default()
            };
        }

        if endpoint.ends_with("/finish") {
            return AdviceSnap {
                category: "finish".into(),
                headline: "FINISH CAREER".into(),
                subline: "Complete the career and roll sparks".into(),
                action: AdviceAction::ManualPause {
                    reason: "Career finish screen".into(),
                },
                ..Default::default()
            };
        }

        if endpoint.ends_with("/race_entry") {
            return format_race_macro("race_macro", payload, state, burn_clocks);
        }

        if endpoint.ends_with("/change_running_style") {
            let sid = j_i64(payload.get("running_style"));
            let sname = running_style_label(sid);
            return AdviceSnap {
                category: "race".into(),
                headline: format!(
                    "SET RUNNING STYLE: {}",
                    if sname.is_empty() { format!("STYLE #{sid}") } else { sname.to_uppercase() }
                ),
                subline: "Change running strategy before starting the race".into(),
                action: AdviceAction::ChangeRunningStyle { running_style: sid },
                ..Default::default()
            };
        }

        return AdviceSnap {
            category: "info".into(),
            headline: format!("STEP: {endpoint}"),
            subline: String::new(),
            action: AdviceAction::ManualPause {
                reason: format!("Unknown step: {endpoint}"),
            },
            ..Default::default()
        };
    }

    if matches!(op, "race_macro" | "race_resume_macro") {
        return format_race_macro(op, params, state, burn_clocks);
    }

    if op == "venus_race_macro" {
        let phase = params.get("phase").and_then(|v| v.as_str()).unwrap_or("entry");
        let style_id = j_i64(params.get("running_style"));
        let clock_note = " · Clock if not 1st";
        let (headline, subline) = match phase {
            "entry" => (
                "ENTER GRAND MASTERS RACE".into(),
                format!("Enter the Goddess Cup / Grand Masters race now{clock_note}"),
            ),
            "start" => (
                "START GRAND MASTERS RACE".into(),
                format!("Proceed to start the Grand Masters race{clock_note}"),
            ),
            _ => (
                format!("FINISH GRAND MASTERS RACE ({phase})"),
                "Tap through the race result screen".into(),
            ),
        };
        return AdviceSnap {
            category: "race".into(),
            headline,
            subline,
            action: AdviceAction::VenusRace {
                phase: phase.to_string(),
                running_style: style_id,
            },
            ..Default::default()
        };
    }

    if op == "terminal_skills" {
        let raw_arr = params
            .get("gain_skill_info_array")
            .or_else(|| params.get("skill_select_array"))
            .or_else(|| params.get("skill_Select_array"));
        return format_skill_list(raw_arr, "BUY FINAL SKILLS");
    }

    if op == "terminal_finish" {
        return AdviceSnap {
            category: "finish".into(),
            headline: "FINISH CAREER".into(),
            subline: "Complete the career on the final screen".into(),
            action: AdviceAction::ManualPause {
                reason: "Career finish screen".into(),
            },
            ..Default::default()
        };
    }

    AdviceSnap {
        category: "info".into(),
        headline: format!("ACTION: {op}"),
        subline: String::new(),
        action: AdviceAction::ManualPause {
            reason: format!("Unsupported action: {op}"),
        },
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_config_normalization_and_brain_options() {
        let mut cfg = ParentConfig::default();
        cfg.target_skills = vec![200012, 200022, 200012, -1];
        cfg.event_locks.insert("501001510".into(), 1);
        cfg.event_locks.insert("809001004:30021".into(), 0);
        cfg.event_locks.insert("bad_key".into(), 1);
        cfg.event_locks.insert("501001511".into(), 9);
        let norm = normalize_parent_config(&cfg);
        assert_eq!(norm.target_skills, vec![200012, 200022]);
        assert_eq!(norm.event_locks.get("501001510"), Some(&1));
        assert_eq!(norm.event_locks.get("809001004:30021"), Some(&0));
        assert!(!norm.event_locks.contains_key("bad_key"));
        assert!(!norm.event_locks.contains_key("501001511"));

        let opts = build_parent_brain_options(&norm);
        assert_eq!(opts.get("parent_mode"), Some(&json!(true)));
        assert_eq!(opts.get("parent_target_skills"), Some(&json!([200012, 200022])));
    }

    #[test]
    fn stripper_scrubs_private_and_selects_gm_keys() {
        let raw = json!({
            "viewer_id": 123456,
            "single_mode_load_common": {
                "chara_info": {
                    "scenario_id": 5,
                    "turn": 10,
                    "viewer_id": 123456,
                    "trainer_name": "Secret",
                },
                "home_info": {"command_info_array": []},
                "venus_data_set": {"venus_chara_info_array": []},
                "live_data_set": {"ignored_in_gm": true},
                "race_start_info": {"program_id": 42, "race_horse_data": [{"x": 1}]}
            }
        });
        let stripped = strip_career_state(&raw, Some(5));
        assert!(stripped.get("venus_data_set").is_some());
        assert!(stripped.get("live_data_set").is_none());
        assert!(stripped["chara_info"].get("viewer_id").is_none());
        assert!(stripped["chara_info"].get("trainer_name").is_none());
        assert_eq!(stripped["race_start_info"], json!({"program_id": 42}));
    }

    #[test]
    fn catalog_loads_embedded_datasets() {
        let cat = catalog();
        assert!(cat.races.len() > 100);
        assert!(cat.squares.len() > 50);
        assert!(cat.parent_skills.len() > 100);
        assert!(cat.parent_events.len() > 500);
        assert!(cat.skill_name(200012).contains("Right-Handed"));
        let ev = cat.lookup_event_for_story(809001004, &[30021]).expect("override");
        assert!(ev.choices[0].summary.contains("WIT +5"));
    }

    #[test]
    fn scoremaxxer_schedule_override_forces_scheduled_race_safely() {
        let mut cfg = SweepyConfig::default();
        cfg.mode = "scoremaxxer".into();
        cfg.force_schedule_in_scoremaxxer = true;
        cfg.parent_config.race_schedule.insert("46".into(), 78); // Mile Championship

        let state = json!({"chara_info": {"turn": 46}});
        let train = AdviceSnap {
            category: "training".into(),
            headline: "TRAIN SPEED".into(),
            action: AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            },
            ..Default::default()
        };
        let overridden = apply_scoremaxxer_schedule_override(train.clone(), &state, 46, &cfg);
        assert!(overridden.headline.contains("[SCHED]"));
        assert!(matches!(
            overridden.action,
            AdviceAction::Race {
                program_id: 78,
                mandatory: false,
                ..
            }
        ));

        // Never overrides Goddess Wisdom (let Wisdom fire first on the same turn!)
        let wisdom = AdviceSnap {
            category: "wisdom".into(),
            headline: "ACTIVATE GODDESS WISDOM".into(),
            action: AdviceAction::Wisdom,
            ..Default::default()
        };
        let keep_w = apply_scoremaxxer_schedule_override(wisdom, &state, 46, &cfg);
        assert_eq!(keep_w.action, AdviceAction::Wisdom);

        // Does not override on unscheduled turns (e.g. Senior Summer T61)
        let keep_t61 = apply_scoremaxxer_schedule_override(
            train.clone(),
            &json!({"chara_info": {"turn": 61}}),
            61,
            &cfg,
        );
        assert!(matches!(keep_t61.action, AdviceAction::Training { .. }));

        // Does not override when toggle is OFF
        cfg.force_schedule_in_scoremaxxer = false;
        let keep_off = apply_scoremaxxer_schedule_override(train, &state, 46, &cfg);
        assert!(matches!(keep_off.action, AdviceAction::Training { .. }));
    }
}
