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
pub mod web_ui;
pub mod weights_updater;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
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
pub const PARENT_MAX_CUSTOM_PRESETS: usize = 32;

/// Curated Front Runner-only velocity skills + universal mid-race velocity skills
/// (It's On! / Ramp Up, Slipstream, Playtime's Over!, Tail Held High).
pub const FRONT_RUNNER_VELOCITY_TARGET_SKILLS: &[i64] = &[
    200541, // Escape Artist
    200542, // Fast-Paced
    201251, // Front Runner Corners ◎
    201252, // Front Runner Corners ○
    201241, // Front Runner Straightaways ◎
    201242, // Front Runner Straightaways ○
    201271, // Top Runner
    201272, // Leader's Pride
    202391, // Givin' It 1000%
    202392, // Mad Dash
    202461, // Can't Even Catch My Shadow
    202462, // Firm Resolve
    200461, // It's On!
    200462, // Ramp Up
    201651, // Slipstream
    201661, // Playtime's Over!
    201611, // Tail Held High
];

/// Curated Pace Chaser-only velocity skills + universal velocity skills.
pub const PACE_CHASER_VELOCITY_TARGET_SKILLS: &[i64] = &[
    200581, // Speed Star
    200582, // Prepared to Pass
    201321, // Pace Chaser Corners ◎
    201322, // Pace Chaser Corners ○
    201311, // Pace Chaser Straightaways ◎
    201312, // Pace Chaser Straightaways ○
    202371, // Unstoppable
    202372, // On the Attack
    202411, // Ambitious Breeze
    202412, // Aspire
    202431, // Solid Strike
    202432, // Steady Gait
    202471, // Hot Pursuit
    202472, // Latch On
    200461, // It's On!
    200462, // Ramp Up
    201651, // Slipstream
    201661, // Playtime's Over!
    201611, // Tail Held High
];

/// Curated Late Surger-only velocity skills + universal velocity skills.
pub const LATE_SURGER_VELOCITY_TARGET_SKILLS: &[i64] = &[
    200591, // Fast & Furious
    200592, // Position Pilfer
    200611, // Rising Dragon
    200612, // Outer Swell
    201391, // Late Surger Corners ◎
    201392, // Late Surger Corners ○
    201383, // Sharp Streak
    201381, // Late Surger Straightaways ◎
    201382, // Late Surger Straightaways ○
    201411, // 15,000,000 CC
    201412, // 1,500,000 CC
    202121, // Dauntless
    202122, // Fearless
    202151, // Keep Going!
    202152, // Full Throttle
    202451, // Top Gear
    202452, // Pedal to the Metal
    202471, // Hot Pursuit
    202472, // Latch On
    200461, // It's On!
    200462, // Ramp Up
    201651, // Slipstream
    201661, // Playtime's Over!
    201611, // Tail Held High
];

/// Curated End Closer-only velocity skills + universal velocity skills.
pub const END_CLOSER_VELOCITY_TARGET_SKILLS: &[i64] = &[
    200631, // Sturm und Drang
    200632, // Masterful Gambit
    201461, // End Closer Corners ◎
    201462, // End Closer Corners ○
    201453, // Moonlit Flash
    201451, // End Closer Straightaways ◎
    201452, // End Closer Straightaways ○
    202021, // Daring Strike
    202022, // Early Start
    202381, // Breakin' Ahead
    202382, // Breakin' Out
    200461, // It's On!
    200462, // Ramp Up
    201651, // Slipstream
    201661, // Playtime's Over!
    201611, // Tail Held High
];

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CustomSchedulePreset {
    pub label: String,
    pub schedule: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ParentConfig {
    pub filter_masks: Vec<u32>,
    pub race_schedule: BTreeMap<String, i64>,
    pub schedule_preset: String,
    pub filter_preset: String,
    pub target_skills: Vec<i64>,
    pub event_locks: BTreeMap<String, i32>,
    #[serde(default)]
    pub custom_presets: BTreeMap<String, CustomSchedulePreset>,
    /// In Parent Farmer mode, auto-buy hinted & affordable skills in `target_skills` once after
    /// each Inspiration (1st Inspiration T31+, 2nd Inspiration T55+), including prerequisite tiers.
    pub auto_buy_target_skills: bool,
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
            custom_presets: BTreeMap::new(),
            auto_buy_target_skills: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SweepyConfig {
    pub enabled: bool,
    pub show_hud: bool,
    pub auto_open_popout: bool,
    pub hud_layout_mode: String, // "auto" | "portrait" | "landscape"
    pub portrait_dock: String,   // "top" | "mid" | "bottom"
    pub api_url: String,
    pub api_key: String,
    pub account_salt: String,
    pub burn_clocks: bool,
    pub advise_skills: bool,
    pub auto_ask: bool,
    pub brain_engine: String,     // "nn_ev" | "local_ev" | "sweepy_rl"
    pub nn_model_profile: String, // "auto" | "generalist" | "satono_cm24"
    pub auto_download_weights: bool,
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
    /// When true (default), mid-career auto-buy skills (Target Skills & Ramonu Velocity) only
    /// buy skills with Hint Lv3 or higher (>= 30% hint discount). Toggleable in Auto-Buy Skills UI.
    pub auto_buy_min_hint_lvl3: bool,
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
            auto_open_popout: true,
            hud_layout_mode: "auto".into(),
            portrait_dock: "mid".into(),
            api_url: DEFAULT_API_URL.into(),
            api_key: String::new(),
            account_salt: generate_salt(),
            burn_clocks: false,
            advise_skills: false,
            auto_ask: true,
            brain_engine: "nn_ev".into(),
            nn_model_profile: "auto".into(),
            auto_download_weights: true,
            mode: "scoremaxxer".into(),
            force_schedule_in_scoremaxxer: false,
            parent_config: ParentConfig::default(),
            strategy_coach: gemini::StrategyCoachConfig::default(),
            pause_after_first_inspo: true,
            pause_on_restart_pace: false,
            autoplay_dry_run: false,
            autoplay_delay_ms: 650,
            auto_buy_ramonu_skills: false,
            auto_buy_min_hint_lvl3: true,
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

pub fn normalize_preset_slug(raw: &str) -> String {
    let mut slug = String::new();
    let mut prev_us = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !slug.is_empty() {
            slug.push('_');
            prev_us = true;
        }
        if slug.len() >= 40 {
            break;
        }
    }
    while slug.ends_with('_') {
        slug.pop();
    }
    if slug.is_empty() {
        return String::new();
    }
    let cat = catalog();
    let is_reserved = slug == "none"
        || slug == "custom"
        || cat.schedule_presets.iter().any(|p| p.slug == slug);
    if is_reserved {
        format!("user_{slug}")
    } else {
        slug
    }
}

fn sanitize_schedule_map(raw: &BTreeMap<String, i64>) -> BTreeMap<String, i64> {
    let cat = catalog();
    let mut out = BTreeMap::new();
    for (k, &pid) in raw {
        if let Ok(turn) = k.parse::<i64>() {
            if (PARENT_SCHEDULE_TURN_MIN..=PARENT_SCHEDULE_TURN_MAX).contains(&turn) && pid > 0 {
                if !cat.valid_turn_programs.is_empty()
                    && !cat
                        .valid_turn_programs
                        .get(&turn)
                        .map(|s| s.contains(&pid))
                        .unwrap_or(false)
                {
                    continue;
                }
                out.insert(turn.to_string(), pid);
            }
        }
    }
    out
}

pub fn normalize_parent_config(raw: &ParentConfig) -> ParentConfig {
    let mut filter_masks = PARENT_FILTER_FULL_MASKS.to_vec();
    for (idx, &width) in PARENT_FILTER_ROW_WIDTHS.iter().enumerate() {
        if let Some(&v) = raw.filter_masks.get(idx) {
            let full = (1u32 << width) - 1;
            let masked = v & full;
            filter_masks[idx] = if masked > 0 { masked } else { full };
        }
    }

    let race_schedule = sanitize_schedule_map(&raw.race_schedule);

    let mut custom_presets = BTreeMap::new();
    for (raw_slug, preset) in &raw.custom_presets {
        if custom_presets.len() >= PARENT_MAX_CUSTOM_PRESETS {
            break;
        }
        let label = preset.label.trim().chars().take(48).collect::<String>();
        let slug_src = if raw_slug.trim().is_empty() {
            label.as_str()
        } else {
            raw_slug.as_str()
        };
        let slug = normalize_preset_slug(slug_src);
        if slug.is_empty() {
            continue;
        }
        let clean_sched = sanitize_schedule_map(&preset.schedule);
        if clean_sched.is_empty() {
            continue;
        }
        let final_label = if label.is_empty() { slug.clone() } else { label };
        custom_presets.insert(
            slug,
            CustomSchedulePreset {
                label: final_label,
                schedule: clean_sched,
            },
        );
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
        custom_presets,
        auto_buy_target_skills: raw.auto_buy_target_skills,
    }
}

// ── Race Schedule Validation & Soft Warning Engine ───────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScheduleWarning {
    pub turn: i64,
    pub program_id: i64,
    pub kind: String, // "aptitude" | "fans" | "streak"
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ScheduleAudit {
    pub warnings: Vec<ScheduleWarning>,
    pub by_turn: BTreeMap<String, Vec<ScheduleWarning>>,
    pub total_warnings: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ScheduleValidationCtx {
    pub card_id: i64,
    pub current_turn: i64,
    pub current_fans: Option<i64>,
    pub aptitudes: [i64; 6], // [turf, dirt, short, mile, middle, long] (1=G..7=A, 8=S)
    pub mode_parent: bool,
}

impl ScheduleValidationCtx {
    pub fn from_live(snap: &UiSnapshot, raw_state: Option<&J>, cfg: &SweepyConfig) -> Self {
        let t = &snap.telemetry;
        let chara = raw_state.and_then(|s| s.get("chara_info"));
        let card_id = if t.card_id > 0 {
            t.card_id
        } else {
            j_i64(chara.and_then(|c| c.get("card_id")))
        };
        let current_turn = if t.turn > 0 {
            t.turn
        } else {
            j_i64(chara.and_then(|c| c.get("turn")))
        };
        let current_fans = if t.active && t.turn > 0 {
            Some(t.fans)
        } else {
            chara.and_then(|c| c.get("fans")).and_then(|v| v.as_i64())
        };
        let mut aptitudes = t.aptitudes;
        if aptitudes.iter().all(|&a| a == 0) {
            if let Some(c) = chara {
                aptitudes = [
                    j_i64(c.get("proper_ground_turf")),
                    j_i64(c.get("proper_ground_dirt")),
                    j_i64(c.get("proper_distance_short")),
                    j_i64(c.get("proper_distance_mile")),
                    j_i64(c.get("proper_distance_middle")),
                    j_i64(c.get("proper_distance_long")),
                ];
            }
        }
        Self {
            card_id,
            current_turn,
            current_fans,
            aptitudes,
            mode_parent: cfg.mode == "parent_farmer",
        }
    }
}

pub fn aptitude_letter(val: i64) -> &'static str {
    match val {
        1 => "G",
        2 => "F",
        3 => "E",
        4 => "D",
        5 => "C",
        6 => "B",
        7 => "A",
        8 => "S",
        _ => "?",
    }
}

pub fn format_fans_commas(n: i64) -> String {
    let neg = n < 0;
    let s = n.unsigned_abs().to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3 + 1);
    if neg {
        out.push('-');
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn career_goal_clash_reason(turn: i64, pid: i64, race_name: &str, card_id: i64) -> Option<String> {
    if card_id <= 0 {
        return None;
    }
    let cat = catalog();
    for g in cat.career_goals_for_card(card_id) {
        if g.kind == 1 && g.cond_id > 0 && g.turn == turn {
            if g.cond_id == pid {
                continue;
            }
            let goal_info = cat.race_info(g.cond_id);
            // Allow character-specific variant IDs of the exact same mandatory race
            // (e.g. Narita Brian's Arima Kinen #1089 vs standard #81).
            if !goal_info.name.is_empty() && goal_info.name.eq_ignore_ascii_case(race_name) {
                continue;
            }
            let trainee = cat.chara_name(card_id);
            let t_lbl = cat.turn_label(turn);
            return Some(format!(
                "Clashes with {trainee}'s required career goal on T{turn} ({t_lbl}): {} — cannot schedule {race_name} on the same turn.",
                goal_info.name
            ));
        }
    }
    None
}

fn collect_race_turns_with_goals(schedule: &BTreeMap<String, i64>, card_id: i64) -> BTreeSet<i64> {
    let mut turns = BTreeSet::new();
    for tk in schedule.keys() {
        if let Ok(t) = tk.parse::<i64>() {
            if t > 0 {
                turns.insert(t);
            }
        }
    }
    if card_id > 0 {
        for g in catalog().career_goals_for_card(card_id) {
            if g.kind == 1 && g.turn > 0 {
                turns.insert(g.turn);
            }
        }
    }
    turns
}

fn compute_turn_warnings(
    turn: i64,
    race: &catalog::ScheduleRace,
    all_race_turns: &BTreeSet<i64>,
    ctx: &ScheduleValidationCtx,
) -> Vec<ScheduleWarning> {
    let mut warnings = Vec::new();

    // 1) Poor aptitude warning (when live trainee aptitude data is available)
    let has_apt = ctx.aptitudes[0] > 0 || ctx.aptitudes[1] > 0;
    if has_apt {
        let is_dirt = race.ground == 2;
        let ground_apt = if is_dirt {
            ctx.aptitudes[1]
        } else {
            ctx.aptitudes[0]
        };
        let min_dist_apt = if ctx.mode_parent { 5 } else { 6 }; // C in Parent, B in Scoremaxxer
        let min_ground_apt = if is_dirt { 4 } else { min_dist_apt }; // Dirt >= D (4)
        let surf_name = if is_dirt { "Dirt" } else { "Turf" };
        if ground_apt > 0 && ground_apt < min_ground_apt {
            let need_lbl = aptitude_letter(min_ground_apt);
            let cur_lbl = aptitude_letter(ground_apt);
            warnings.push(ScheduleWarning {
                turn,
                program_id: race.program_id,
                kind: "aptitude".into(),
                message: format!(
                    "Low {surf_name} aptitude ({cur_lbl}, needs {need_lbl}+) — may be skipped or lose"
                ),
            });
        }

        let (dist_name, dist_apt) = if race.distance > 0 {
            if race.distance <= 1400 {
                ("Sprint", ctx.aptitudes[2])
            } else if race.distance <= 1800 {
                ("Mile", ctx.aptitudes[3])
            } else if race.distance <= 2400 {
                ("Medium", ctx.aptitudes[4])
            } else {
                ("Long", ctx.aptitudes[5])
            }
        } else {
            match race.dist_cat {
                0 => ("Sprint", ctx.aptitudes[2]),
                1 => ("Mile", ctx.aptitudes[3]),
                2 => ("Medium", ctx.aptitudes[4]),
                _ => ("Long", ctx.aptitudes[5]),
            }
        };
        if dist_apt > 0 && dist_apt < min_dist_apt {
            let need_lbl = aptitude_letter(min_dist_apt);
            let cur_lbl = aptitude_letter(dist_apt);
            warnings.push(ScheduleWarning {
                turn,
                program_id: race.program_id,
                kind: "aptitude".into(),
                message: format!(
                    "Low {dist_name} aptitude ({cur_lbl}, needs {need_lbl}+) — may be skipped or lose"
                ),
            });
        }
    }

    // 2) Not enough fans warning (for current/upcoming turns when live fan count is known)
    if let Some(cur_fans) = ctx.current_fans {
        if race.need_fans > 0
            && cur_fans < race.need_fans
            && (ctx.current_turn <= 0 || turn >= ctx.current_turn)
        {
            warnings.push(ScheduleWarning {
                turn,
                program_id: race.program_id,
                kind: "fans".into(),
                message: format!(
                    "Needs {} fans (currently {})",
                    format_fans_commas(race.need_fans),
                    format_fans_commas(cur_fans)
                ),
            });
        }
    }

    // 3) 3+ consecutive races warning (scheduled + mandatory career goals combined)
    if all_race_turns.contains(&turn) {
        let mut start = turn;
        while all_race_turns.contains(&(start - 1)) {
            start -= 1;
        }
        let mut end = turn;
        while all_race_turns.contains(&(end + 1)) {
            end += 1;
        }
        let span = end - start + 1;
        if span >= 3 {
            warnings.push(ScheduleWarning {
                turn,
                program_id: race.program_id,
                kind: "streak".into(),
                message: format!(
                    "{span} races in a row (T{start}–T{end}): fatigue / Skin Outbreak risk"
                ),
            });
        }
    }

    warnings
}

/// Validates a single schedule pick `(turn, pid)` against hard rules (returns `Err(reason)` when
/// blocked) and computes soft warnings (aptitude, fans, 3+ consecutive races) when allowed.
pub fn validate_schedule_pick(
    turn: i64,
    pid: i64,
    current_schedule: &BTreeMap<String, i64>,
    ctx: &ScheduleValidationCtx,
) -> Result<Vec<ScheduleWarning>, String> {
    let cat = catalog();

    // Hard block 1: Debut / Finals / out of range
    if turn == 12 {
        return Err("Turn 12 (Junior Make Debut) is reserved for your required Debut race.".into());
    }
    if turn >= 73 {
        return Err(format!(
            "Turn {turn} is during the Finals — optional races can only be scheduled on T{PARENT_SCHEDULE_TURN_MIN}–T{PARENT_SCHEDULE_TURN_MAX}."
        ));
    }
    if !(PARENT_SCHEDULE_TURN_MIN..=PARENT_SCHEDULE_TURN_MAX).contains(&turn) {
        return Err(format!(
            "Turn {turn} is outside the schedulable career range (T{PARENT_SCHEDULE_TURN_MIN}–T{PARENT_SCHEDULE_TURN_MAX})."
        ));
    }

    // Hard block 2: No verified G1/G2/G3 races on this turn
    let t_lbl = cat.turn_label(turn);
    let Some(valid_pids) = cat.valid_turn_programs.get(&turn) else {
        return Err(format!(
            "No verified G1/G2/G3 races take place on T{turn} ({t_lbl})."
        ));
    };
    if valid_pids.is_empty() {
        return Err(format!(
            "No verified G1/G2/G3 races take place on T{turn} ({t_lbl})."
        ));
    }

    // Hard block 3: Race does not happen on this turn or is not a verified G1/G2/G3 race
    let Some(race) = cat.schedule_race_on_turn(turn, pid) else {
        let other_turns = cat.turns_for_program(pid);
        if !other_turns.is_empty() {
            let info = cat.race_info(pid);
            let when = other_turns
                .iter()
                .map(|t| format!("T{t} ({})", cat.turn_label(*t)))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "{} does not run on T{turn} ({t_lbl}); it runs on {when}.",
                info.name
            ));
        }
        if let Some(info) = cat.races.get(&pid) {
            if !matches!(info.grade.as_str(), "G1" | "G2" | "G3") {
                return Err(format!(
                    "{} ({}) is not a G1/G2/G3 race — only verified G1, G2, and G3 races can be scheduled.",
                    info.name,
                    if info.grade.is_empty() { "non-graded" } else { info.grade.as_str() }
                ));
            }
            return Err(format!(
                "{} (#{pid}) is not a verified voluntary race on T{turn} ({t_lbl}).",
                info.name
            ));
        }
        return Err(format!(
            "Race #{pid} is not a verified G1/G2/G3 race on T{turn} ({t_lbl})."
        ));
    };

    // Hard block 4: Clashes with active trainee's required career goal on this turn
    if let Some(clash_msg) = career_goal_clash_reason(turn, pid, &race.name, ctx.card_id) {
        return Err(clash_msg);
    }

    // Soft warnings computed on the resulting schedule (including this pick)
    let mut proposed = current_schedule.clone();
    proposed.insert(turn.to_string(), pid);
    let all_turns = collect_race_turns_with_goals(&proposed, ctx.card_id);
    Ok(compute_turn_warnings(turn, race, &all_turns, ctx))
}

/// Validates a full batch of `(turn, program_id)` entries (rejecting duplicate turns, invalid
/// turns/races, non-G1/G2/G3 races, and career goal clashes) and returns the clean schedule + audit.
pub fn validate_schedule_entries(
    entries: &[(i64, i64)],
    ctx: &ScheduleValidationCtx,
) -> Result<(BTreeMap<String, i64>, ScheduleAudit), String> {
    let mut seen_turns: BTreeMap<i64, i64> = BTreeMap::new();
    for &(turn, pid) in entries {
        if let Some(&prev_pid) = seen_turns.get(&turn) {
            let cat = catalog();
            let prev_name = cat.race_info(prev_pid).name;
            let new_name = cat.race_info(pid).name;
            return Err(format!(
                "Duplicate race on T{turn} ({}): cannot schedule both {prev_name} and {new_name} (only one race per turn).",
                cat.turn_label(turn)
            ));
        }
        seen_turns.insert(turn, pid);
    }

    let mut clean = BTreeMap::new();
    for (turn, pid) in &seen_turns {
        validate_schedule_pick(*turn, *pid, &clean, ctx)?;
        clean.insert(turn.to_string(), *pid);
    }
    let audit = audit_full_schedule(&clean, ctx);
    Ok((clean, audit))
}

/// Audits every turn in `schedule` and returns all soft warnings (aptitude, low fans, 3+ streak).
pub fn audit_full_schedule(
    schedule: &BTreeMap<String, i64>,
    ctx: &ScheduleValidationCtx,
) -> ScheduleAudit {
    let cat = catalog();
    let all_turns = collect_race_turns_with_goals(schedule, ctx.card_id);
    let mut warnings = Vec::new();
    let mut by_turn: BTreeMap<String, Vec<ScheduleWarning>> = BTreeMap::new();

    let mut sorted_entries: Vec<(i64, i64)> = schedule
        .iter()
        .filter_map(|(tk, &pid)| tk.parse::<i64>().ok().map(|t| (t, pid)))
        .collect();
    sorted_entries.sort_by_key(|(t, _)| *t);

    for (turn, pid) in sorted_entries {
        let Some(race) = cat.schedule_race_on_turn(turn, pid) else {
            continue;
        };
        let ws = compute_turn_warnings(turn, race, &all_turns, ctx);
        if !ws.is_empty() {
            warnings.extend(ws.iter().cloned());
            by_turn.insert(turn.to_string(), ws);
        }
    }
    let total_warnings = warnings.len();
    ScheduleAudit {
        warnings,
        by_turn,
        total_warnings,
    }
}

/// Checks if an already-saved schedule has any clashes with the currently active trainee's
/// required career goals (e.g. if the schedule was configured before starting the career).
pub fn schedule_goal_clashes(schedule: &BTreeMap<String, i64>, card_id: i64) -> Vec<(i64, String)> {
    if card_id <= 0 {
        return Vec::new();
    }
    let cat = catalog();
    let mut clashes = Vec::new();
    let mut sorted: Vec<(i64, i64)> = schedule
        .iter()
        .filter_map(|(tk, &pid)| tk.parse::<i64>().ok().map(|t| (t, pid)))
        .collect();
    sorted.sort_by_key(|(t, _)| *t);
    for (turn, pid) in sorted {
        let race_name = cat
            .schedule_race_on_turn(turn, pid)
            .map(|r| r.name.as_str())
            .unwrap_or("Scheduled race");
        if let Some(msg) = career_goal_clash_reason(turn, pid, race_name, card_id) {
            clashes.push((turn, msg));
        }
    }
    clashes
}

/// Generates a verified zero-clash Mile+Dirt G1 schedule tailored to `card_id` (any of the 75
/// trainees in `sweepy_career_goals.json`).
///
/// Starts from the built-in `dirt_g1` rotation, applies verified smart swaps on the T46/T70
/// (`Japan Cup #79` ↔ `Mile Championship #78`) and T48/T72 (`Tokyo Daishoten #1027` ↔
/// `Arima Kinen #81`) pairs whenever one turn is locked by a mandatory career goal and the
/// paired turn is free, and removes any remaining turns that clash with mandatory career goals.
pub fn auto_fit_mile_dirt_schedule(card_id: i64) -> BTreeMap<String, i64> {
    let cat = catalog();
    let mut sched: BTreeMap<String, i64> = cat
        .schedule_presets
        .iter()
        .find(|p| p.slug == "dirt_g1")
        .map(|p| p.schedule.clone())
        .unwrap_or_default();

    if card_id <= 0 || sched.is_empty() {
        return sched;
    }

    let mut mandatory_by_turn: BTreeMap<i64, i64> = BTreeMap::new();
    for g in cat.career_goals_for_card(card_id) {
        if g.kind == 1 && g.cond_id > 0 && g.turn > 0 {
            mandatory_by_turn.insert(g.turn, g.cond_id);
        }
    }
    if mandatory_by_turn.is_empty() {
        return sched;
    }

    let goal_matches = |goal_pid: i64, target_pid: i64, target_name: &str| -> bool {
        if goal_pid == target_pid {
            return true;
        }
        let name = cat.race_info(goal_pid).name;
        !name.is_empty()
            && name
                .to_ascii_lowercase()
                .contains(&target_name.to_ascii_lowercase())
    };

    // Smart Swap 1: T46 / T70 Pair (Japan Cup #79 <-> Mile Championship #78)
    let g46 = mandatory_by_turn.get(&46).copied();
    let g70 = mandatory_by_turn.get(&70).copied();
    if let (None, Some(p70)) = (g46, g70) {
        if goal_matches(p70, 79, "Japan Cup") {
            if cat.schedule_race_on_turn(46, 78).is_some() {
                sched.insert("46".into(), 78);
                sched.remove("70");
            }
        } else if goal_matches(p70, 78, "Mile Championship") {
            if cat.schedule_race_on_turn(46, 79).is_some() {
                sched.insert("46".into(), 79);
                sched.remove("70");
            }
        }
    } else if let (Some(p46), None) = (g46, g70) {
        if goal_matches(p46, 78, "Mile Championship") {
            if cat.schedule_race_on_turn(70, 79).is_some() {
                sched.insert("70".into(), 79);
                sched.remove("46");
            }
        } else if goal_matches(p46, 79, "Japan Cup") {
            if cat.schedule_race_on_turn(70, 78).is_some() {
                sched.insert("70".into(), 78);
                sched.remove("46");
            }
        }
    }

    // Smart Swap 2: T48 / T72 Pair (Tokyo Daishoten #1027 <-> Arima Kinen #81)
    let g48 = mandatory_by_turn.get(&48).copied();
    let g72 = mandatory_by_turn.get(&72).copied();
    if let (Some(p48), None) = (g48, g72) {
        if goal_matches(p48, 81, "Arima Kinen") {
            if cat.schedule_race_on_turn(72, 1027).is_some() {
                sched.insert("72".into(), 1027);
                sched.remove("48");
            }
        }
    } else if let (None, Some(p72)) = (g48, g72) {
        if goal_matches(p72, 1027, "Tokyo Daishoten") {
            if cat.schedule_race_on_turn(48, 81).is_some() {
                sched.insert("48".into(), 81);
                sched.remove("72");
            }
        }
    }

    // Remove any remaining clashing or unverified turns (same-race / variant IDs pass).
    sched.retain(|tk, &mut pid| {
        let Ok(turn) = tk.parse::<i64>() else {
            return false;
        };
        let Some(race) = cat.schedule_race_on_turn(turn, pid) else {
            return false;
        };
        career_goal_clash_reason(turn, pid, &race.name, card_id).is_none()
    });

    sched
}

/// Resolves the best matching built-in preset slug for an auto-fitted Mile+Dirt schedule
/// (matching the trainee's own curated `mile_dirt_*` preset or `dirt_g1` if identical, else `"custom"`).
pub fn matching_mile_dirt_preset_slug(card_id: i64, schedule: &BTreeMap<String, i64>) -> String {
    let presets = effective_schedule_presets();
    let chara_id = if card_id >= 10000 { card_id / 100 } else { card_id };
    let curated_slug = match chara_id {
        1006 => Some("mile_dirt_oguri"),
        1014 => Some("mile_dirt_pasa"),
        1015 => Some("mile_dirt_opera"),
        1040 => Some("mile_dirt_gold_city"),
        1026 => Some("mile_dirt_bourbon"),
        1004 => Some("mile_dirt_maruzensky"),
        1019 => Some("mile_dirt_digital"),
        1034 => Some("mile_dirt_inari"),
        1024 => Some("mile_dirt_mayano"),
        1020 => Some("mile_dirt_seiun"),
        1017 => Some("mile_dirt_rudolf"),
        _ => None,
    };
    if let Some(slug) = curated_slug {
        if presets
            .iter()
            .any(|p| p.slug == slug && &p.schedule == schedule)
        {
            return slug.to_string();
        }
    }
    if presets
        .iter()
        .any(|p| p.slug == "dirt_g1" && &p.schedule == schedule)
    {
        return "dirt_g1".to_string();
    }
    if schedule.is_empty() {
        "none".to_string()
    } else {
        "custom".to_string()
    }
}

// ── External Hot-Reloadable Schedule Presets Sidecar ─────────────────────────

pub(crate) fn external_presets_path() -> std::path::PathBuf {
    crate::paths::local_file("trackside-sweepy-presets.json")
}

fn clean_external_slug(raw: &str) -> String {
    let mut slug = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '_' || ch == '-' || ch.is_whitespace()) && !prev_sep && !slug.is_empty() {
            slug.push(if ch == '-' { '-' } else { '_' });
            prev_sep = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    while slug.ends_with('_') || slug.ends_with('-') {
        slug.pop();
    }
    slug
}

fn parse_one_external_preset(
    raw_slug: &str,
    obj: &JsonMap<String, J>,
    warnings: &mut Vec<String>,
) -> Option<catalog::SchedulePreset> {
    let cat = catalog();
    let slug = clean_external_slug(raw_slug);
    if slug.is_empty() || slug == "none" || slug == "custom" {
        warnings.push(format!("Skipped external preset with invalid/reserved slug '{raw_slug}'"));
        return None;
    }
    let label_raw = obj
        .get("label")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or("");
    let label: String = if label_raw.is_empty() {
        slug.clone()
    } else {
        label_raw.chars().take(64).collect()
    };
    let Some(smap) = obj.get("schedule").and_then(|v| v.as_object()) else {
        warnings.push(format!("Skipped external preset '{slug}': missing 'schedule' object"));
        return None;
    };

    let mut clean_sched = BTreeMap::new();
    for (tk, pv) in smap {
        let Ok(turn) = tk.trim().parse::<i64>() else {
            warnings.push(format!("Preset '{slug}': skipped non-numeric turn '{tk}'"));
            continue;
        };
        let Some(pid) = pv.as_i64().filter(|&p| p > 0) else {
            warnings.push(format!("Preset '{slug}': skipped invalid program_id on T{turn}"));
            continue;
        };
        if !(PARENT_SCHEDULE_TURN_MIN..=PARENT_SCHEDULE_TURN_MAX).contains(&turn) {
            warnings.push(format!("Preset '{slug}': skipped out-of-range turn T{turn}"));
            continue;
        }
        let is_valid = cat
            .valid_turn_programs
            .get(&turn)
            .map(|set| set.contains(&pid))
            .unwrap_or(false);
        if !is_valid {
            warnings.push(format!(
                "Preset '{slug}': skipped unverified/non-G1-G3 race #{pid} on T{turn}"
            ));
            continue;
        }
        clean_sched.insert(turn.to_string(), pid);
    }

    if clean_sched.is_empty() {
        warnings.push(format!("Skipped external preset '{slug}': no valid G1/G2/G3 races"));
        return None;
    }

    Some(catalog::SchedulePreset {
        slug,
        label,
        schedule: clean_sched,
    })
}

/// Parses an external `trackside-sweepy-presets.json` string into validated `SchedulePreset`s
/// plus non-fatal warning strings for any skipped/invalid entries.
///
/// Accepts:
/// 1) `{ "schedule_presets": [ { "slug": "...", "label": "...", "schedule": { "23": 624 } } ] }`
/// 2) `[ { "slug": "...", "label": "...", "schedule": { "23": 624 } } ]`
/// 3) `{ "my_slug": { "label": "...", "schedule": { "23": 624 } } }`
pub fn parse_external_schedule_presets_str(raw: &str) -> (Vec<catalog::SchedulePreset>, Vec<String>) {
    let mut out: Vec<catalog::SchedulePreset> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return (out, warnings);
    }
    let val: J = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            warnings.push(format!("Invalid JSON in trackside-sweepy-presets.json: {e}"));
            return (out, warnings);
        }
    };

    let push_or_replace = |list: &mut Vec<catalog::SchedulePreset>, preset: catalog::SchedulePreset| {
        if let Some(existing) = list.iter_mut().find(|p| p.slug == preset.slug) {
            *existing = preset;
        } else {
            list.push(preset);
        }
    };

    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(obj) = item.as_object() {
                let raw_slug = obj.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(p) = parse_one_external_preset(raw_slug, obj, &mut warnings) {
                    push_or_replace(&mut out, p);
                }
            }
        }
    } else if let Some(root) = val.as_object() {
        if let Some(arr) = root.get("schedule_presets").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let raw_slug = obj.get("slug").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(p) = parse_one_external_preset(raw_slug, obj, &mut warnings) {
                        push_or_replace(&mut out, p);
                    }
                }
            }
        } else if let Some(map_obj) = root.get("schedule_presets").and_then(|v| v.as_object()) {
            for (k, v) in map_obj {
                if let Some(obj) = v.as_object() {
                    let raw_slug = obj.get("slug").and_then(|s| s.as_str()).unwrap_or(k.as_str());
                    if let Some(p) = parse_one_external_preset(raw_slug, obj, &mut warnings) {
                        push_or_replace(&mut out, p);
                    }
                }
            }
        } else {
            for (k, v) in root {
                if let Some(obj) = v.as_object() {
                    if obj.get("schedule").is_some() {
                        let raw_slug = obj.get("slug").and_then(|s| s.as_str()).unwrap_or(k.as_str());
                        if let Some(p) = parse_one_external_preset(raw_slug, obj, &mut warnings) {
                            push_or_replace(&mut out, p);
                        }
                    }
                }
            }
        }
    } else {
        warnings.push("trackside-sweepy-presets.json root must be a JSON object or array".into());
    }

    (out, warnings)
}

#[derive(Default)]
struct ExternalPresetsCache {
    path: std::path::PathBuf,
    stamp: Option<(Option<SystemTime>, u64)>,
    presets: Vec<catalog::SchedulePreset>,
}

fn load_external_schedule_presets_with_cache(
    path: &std::path::Path,
    cache: &mut ExternalPresetsCache,
) -> Vec<catalog::SchedulePreset> {
    let Ok(meta) = std::fs::metadata(path) else {
        if cache.stamp.is_some() || !cache.presets.is_empty() {
            cache.path = path.to_path_buf();
            cache.stamp = None;
            cache.presets.clear();
        }
        return Vec::new();
    };
    let stamp = (meta.modified().ok(), meta.len());
    if cache.path == path && cache.stamp == Some(stamp) {
        return cache.presets.clone();
    }

    match std::fs::read_to_string(path) {
        Ok(raw) => {
            let (presets, warnings) = parse_external_schedule_presets_str(&raw);
            for w in &warnings {
                slog(&format!("external presets: {w}"));
            }
            slog(&format!(
                "Hot-loaded {} external schedule preset(s) from {}",
                presets.len(),
                path.display()
            ));
            cache.path = path.to_path_buf();
            cache.stamp = Some(stamp);
            cache.presets = presets.clone();
            presets
        }
        Err(e) => {
            slog(&format!(
                "external presets: failed to read {}: {e}",
                path.display()
            ));
            cache.presets.clone()
        }
    }
}

/// Loads optional hot-reloadable schedule presets from `trackside-sweepy-presets.json` next to
/// `trackside.dll`, caching by `(mtime, file_len)` so steady-state checks cost a single stat call.
pub fn load_external_schedule_presets() -> Vec<catalog::SchedulePreset> {
    static CACHE: OnceLock<Mutex<ExternalPresetsCache>> = OnceLock::new();
    let path = external_presets_path();
    let mut guard = CACHE
        .get_or_init(|| Mutex::new(ExternalPresetsCache::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    load_external_schedule_presets_with_cache(&path, &mut guard)
}

/// Merges external presets into built-in presets: matching slugs override in place, new slugs append.
pub fn merge_schedule_presets(
    base: &[catalog::SchedulePreset],
    external: &[catalog::SchedulePreset],
) -> Vec<catalog::SchedulePreset> {
    let mut merged = base.to_vec();
    for ext in external {
        if let Some(existing) = merged.iter_mut().find(|p| p.slug == ext.slug) {
            *existing = ext.clone();
        } else {
            merged.push(ext.clone());
        }
    }
    merged
}

/// Returns built-in embedded schedule presets merged with any hot-reloaded external presets from
/// `trackside-sweepy-presets.json`.
pub fn effective_schedule_presets() -> Vec<catalog::SchedulePreset> {
    let base = &catalog().schedule_presets;
    let ext = load_external_schedule_presets();
    if ext.is_empty() {
        base.clone()
    } else {
        merge_schedule_presets(base, &ext)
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

fn normalize_loaded_config(mut cfg: SweepyConfig, fallback_salt: Option<&str>) -> (SweepyConfig, bool) {
    if cfg.api_url.trim().is_empty() {
        cfg.api_url = DEFAULT_API_URL.into();
    } else {
        cfg.api_url = cfg.api_url.trim().trim_end_matches('/').to_string();
    }
    cfg.api_key = cfg.api_key.trim().to_string();
    let mut generated_salt = false;
    if cfg.account_salt.trim().len() < 32 {
        if let Some(existing) = fallback_salt.filter(|s| s.trim().len() >= 32) {
            cfg.account_salt = existing.to_string();
        } else {
            cfg.account_salt = generate_salt();
            generated_salt = true;
        }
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
    (cfg, generated_salt)
}

fn load_config() -> SweepyConfig {
    let path = config_path();
    let raw: SweepyConfig = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default();
    let (cfg, generated_salt) = normalize_loaded_config(raw, None);
    if generated_salt {
        save_config_async(&cfg);
    }
    cfg
}

/// Reads and normalizes a `SweepyConfig` JSON file from `path`, returning an error on missing or
/// malformed JSON so live config is never clobbered during manual editing.
pub fn parse_config_from_path(
    path: &std::path::Path,
    fallback_salt: Option<&str>,
) -> Result<SweepyConfig, String> {
    let raw_str = std::fs::read_to_string(path)
        .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
    let clean_str = raw_str.trim_start_matches('\u{feff}');
    let raw_val: J = serde_json::from_str(clean_str)
        .map_err(|e| format!("Invalid JSON in {}: {e}", path.display()))?;
    let has_explicit_salt = raw_val
        .get("account_salt")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().len() >= 32)
        .unwrap_or(false);
    let mut parsed: SweepyConfig = serde_json::from_value(raw_val)
        .map_err(|e| format!("Invalid SweepyConfig in {}: {e}", path.display()))?;
    if !has_explicit_salt {
        if let Some(existing) = fallback_salt.filter(|s| s.trim().len() >= 32) {
            parsed.account_salt = existing.to_string();
        }
    }
    let (cfg, _) = normalize_loaded_config(parsed, fallback_salt);
    Ok(cfg)
}

/// Hot-reloads `trackside-sweepy.json` from disk into live memory (zero restart / zero recompile).
/// Returns `(reloaded_config, mode_changed)`.
pub fn reload_config_from_disk() -> Result<(SweepyConfig, bool), String> {
    let path = config_path();
    let (existing_salt, old_mode) = config_lock()
        .lock()
        .map(|c| (c.account_salt.clone(), c.mode.clone()))
        .unwrap_or_default();
    let new_cfg = parse_config_from_path(&path, Some(existing_salt.as_str()))?;
    let mode_changed = new_cfg.mode != old_mode;
    if let Ok(mut guard) = config_lock().lock() {
        *guard = new_cfg.clone();
    }
    slog(&format!(
        "Hot-reloaded config from {} (mode={}, preset={}, races={})",
        path.display(),
        new_cfg.mode,
        new_cfg.parent_config.schedule_preset,
        new_cfg.parent_config.race_schedule.len()
    ));
    Ok((new_cfg, mode_changed))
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

/// Single coalescing atomic background config writer: eliminates thread-per-slider-frame storms,
/// prevents older snapshots from overwriting newer ones, and uses `.tmp` -> rename so a crash or
/// concurrent reload never reads a truncated `trackside-sweepy.json`.
fn save_config_async(cfg: &SweepyConfig) {
    use std::sync::Condvar;
    static WRITER: OnceLock<(Mutex<Option<String>>, Condvar)> = OnceLock::new();
    let Ok(text) = serde_json::to_string_pretty(cfg) else { return };
    let pair = WRITER.get_or_init(|| {
        let p = (Mutex::new(None::<String>), Condvar::new());
        let _ = std::thread::Builder::new()
            .name("sweepy-config-io".into())
            .spawn(move || {
                let Some((lock, cv)) = WRITER.get() else { return };
                loop {
                    let payload = {
                        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while g.is_none() {
                            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        g.take()
                    };
                    if let Some(json) = payload {
                        let path = config_path();
                        let tmp = path.with_extension("json.tmp");
                        if std::fs::write(&tmp, &json).is_ok() {
                            if std::fs::rename(&tmp, &path).is_err() {
                                let _ = std::fs::remove_file(&tmp);
                                let _ = std::fs::write(&path, &json);
                            }
                        } else {
                            let _ = std::fs::write(&path, &json);
                        }
                    }
                }
            });
        p
    });
    if let Ok(mut g) = pair.0.lock() {
        *g = Some(text);
        pair.1.notify_one();
    }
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

#[derive(Debug, Clone, Default, Serialize)]
pub struct CandidateSnap {
    pub key: String,
    pub ev: f64,
    pub summary: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct DecisionMetaSnap {
    pub source: String,
    pub engine_tag: String,
    pub projected_value: Option<f32>,
    pub close_call: bool,
    pub candidates: Vec<CandidateSnap>,
}

#[derive(Debug, Clone)]
pub struct UiSnapshot {
    pub brain_status: String,      // "ready" | "working" | "no_key" | "error"
    pub brain_detail: String,
    pub advice: AdviceSnap,
    pub decision_meta: DecisionMetaSnap,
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
            decision_meta: DecisionMetaSnap::default(),
            telemetry: TelemetrySnap::default(),
            event_view: None,
            logs: VecDeque::with_capacity(64),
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
        if u.logs.len() >= 60 {
            u.logs.pop_front();
        }
        u.logs.push_back(msg);
    }
}

pub fn recent_logs(max: usize) -> Vec<String> {
    ui_lock()
        .lock()
        .map(|u| {
            let skip = u.logs.len().saturating_sub(max);
            u.logs.iter().skip(skip).cloned().collect()
        })
        .unwrap_or_default()
}

fn set_decision_meta(meta: DecisionMetaSnap) {
    if let Ok(mut u) = ui_lock().lock() {
        u.decision_meta = meta;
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
    let cfg = get_config();
    let _ = ensure_engine();
    web_ui::ensure_started();
    if cfg.enabled && cfg.auto_open_popout {
        // Defer launching Edge/Chrome until Unity finishes D3D11 init so startup never stalls.
        web_ui::open_popout_window_deferred();
    }
    if cfg.enabled && cfg.auto_download_weights {
        weights_updater::check_async(false);
    }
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
        // Offline local engines (NN + MCTS / Local EV) need zero remote HTTP calls on boot!
        if cfg.brain_engine == "nn_ev" || cfg.brain_engine == "local_ev" {
            let label = if cfg.brain_engine == "nn_ev" {
                "Local NN ready"
            } else {
                "Local EV ready"
            };
            set_brain_status("ready", label);
            return;
        }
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
                    self.pending_skill_buy_req = false;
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
            if let (Some(inc), Some(prev)) = (inc_chara_pre, prev_chara.as_ref()) {
                let signal_count = CAREER_SIGNAL_KEYS
                    .iter()
                    .filter(|&&k| data_block.contains_key(k))
                    .count();
                if !has_wrapper
                    && signal_count == 1
                    && data_block.contains_key("chara_info")
                    && j_i64(inc.get("turn")) == j_i64(prev.get("turn"))
                {
                    is_skill_buy_resp = true;
                }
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
            let cfg = get_config();
            let is_milestone = matches!(cur_turn, 21 | 24 | 30 | 36 | 48 | 60 | 72);
            let is_door_pause_turn = cfg.mode != "parent_farmer"
                && cp.verdict == "restart"
                && ((21..=25).contains(&cur_turn) || matches!(cur_turn, 36 | 48 | 60));
            if (is_milestone || is_door_pause_turn) && self.last_logged_pace_cp < cur_turn {
                self.last_logged_pace_cp = cur_turn;
                push_log(format!("T{cur_turn} PACE: {} — {}", cp.headline, cp.detail));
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
                    // Umamusume only offers an Alarm Clock when a race actually fails its real
                    // placement requirement (or finishes P2+ on a GM Goddess / Finale race).
                    // Never clamp Top-3 / Top-5 mandatory goals down to P1 via `burn_clocks`,
                    // otherwise clearing a Top-5 goal at P2 falsely pauses Autoplay when no clock
                    // dialog even exists.
                    let clock_limit =
                        effective_clock_limit(mandatory, is_venus_race, cur_turn, target_rank);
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
        // Preserve last valid Home-board pace reading across empty `(+0)` event/transition packets
        // (only when the mode hasn't toggled between `parent_farmer` and `scoremaxxer`).
        let is_parent_mode = cfg_now.mode == "parent_farmer";
        let prev_pace = ui_lock()
            .lock()
            .ok()
            .and_then(|u| {
                if u.telemetry.card_id == card_id && turn_val >= u.telemetry.turn {
                    u.telemetry.pace_checkpoint.clone()
                } else {
                    None
                }
            })
            .filter(|cp| (cp.verdict == "parent") == is_parent_mode);
        let pace_checkpoint = if is_parent_mode {
            nn_ev::evaluate_nn_run_pace(&state_val, self.scenario_id, turn_val, &cfg_now)
                .or(prev_pace)
                .or_else(|| nn_ev::evaluate_parent_run_pace(&state_val, turn_val, None))
        } else {
            nn_ev::evaluate_nn_run_pace(&state_val, self.scenario_id, turn_val, &cfg_now)
                .or(prev_pace)
                .or_else(|| {
                    gemini::evaluate_run_pace(turn_val, stats_arr, &cfg_now.strategy_coach.blueprint)
                })
        };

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
        if *pid > 0 {
            if let Ok(mut ar) = shared_advised.lock() {
                *ar = Some(AdvisedRace {
                    turn,
                    program_id: *pid,
                    mandatory: *mandatory,
                    target_rank: *clock_limit as i32,
                });
            }
        }
    }
    maybe_trigger_parent_target_skills_buy(&state_snapshot, turn, &adv.action, &cfg_now);
    let meta = if let Some(ref ld) = local_decision {
        let src = if was_override {
            "Strategy Coach Override".to_string()
        } else if ld.engine_tag.contains("mcts") {
            "NN + MCTS".to_string()
        } else if cfg_start.brain_engine == "nn_ev" {
            "Trained NN".to_string()
        } else {
            "Local EV".to_string()
        };
        DecisionMetaSnap {
            source: src,
            engine_tag: ld.engine_tag.clone(),
            projected_value: ld.projected_value,
            close_call: ld.close_call,
            candidates: ld
                .candidates
                .iter()
                .take(8)
                .map(|c| CandidateSnap {
                    key: c.key.clone(),
                    ev: c.ev,
                    summary: c.summary.clone(),
                })
                .collect(),
        }
    } else {
        DecisionMetaSnap {
            source: if was_override {
                "Strategy Coach Override".into()
            } else {
                "Sweepy Server".into()
            },
            engine_tag: cfg_start.brain_engine.clone(),
            projected_value: None,
            close_call: false,
            candidates: Vec::new(),
        }
    };
    set_decision_meta(meta);
    let log_line = if adv.subline.is_empty() {
        format!("T{turn}: {}", adv.headline)
    } else {
        format!("T{turn}: {} — {}", adv.headline, adv.subline)
    };
    set_advice(adv);
    set_brain_status("ready", format!("T{turn} OK"));
    push_log(log_line);
}

const FAST_LEARNER_EFFECT_ID: i64 = 7;

fn skill_effective_cost(base_cost: i32, hint_level: i32, fast_learner: bool) -> i32 {
    const HINT_DISCOUNTS: [f64; 6] = [0.0, 0.10, 0.20, 0.30, 0.35, 0.40];
    let lvl = hint_level.clamp(0, 5) as usize;
    let mut discount = HINT_DISCOUNTS[lvl];
    if fast_learner {
        discount += 0.10;
    }
    let mult = (1.0 - discount).max(0.0);
    ((base_cost as f64) * mult + 1e-9).floor().max(0.0) as i32
}

pub(crate) const AUTO_BUY_MIN_HINT_LVL: i32 = 3;

/// Minimum hint level required for mid-career auto-buy skills (`3` when toggle is ON, `0` when OFF).
pub(crate) fn auto_buy_min_hint_level(cfg: &SweepyConfig) -> i32 {
    if cfg.auto_buy_min_hint_lvl3 {
        AUTO_BUY_MIN_HINT_LVL
    } else {
        0
    }
}

/// Pure planner: in Parent Farmer mode, pick any hinted, unowned, affordable skills from
/// `target_skills` (in priority order), automatically including prerequisite tiers (e.g.
/// Fast-Paced -> Escape Artist, Front Runner Corners ○ -> ◎).
/// When `min_hint_level > 0` (e.g. `3`), every skill step purchased must have a hint level of at
/// least `min_hint_level` in `skill_tips_array`.
pub(crate) fn plan_parent_target_skills(
    state: &J,
    target_skills: &[i64],
    min_hint_level: i32,
) -> Option<(Vec<i32>, String)> {
    if target_skills.is_empty() {
        return None;
    }
    let ci = state.get("chara_info")?;
    let mut avail_sp = j_i64(ci.get("skill_point")) as i32;
    if avail_sp <= 0 {
        return None;
    }
    let cat = catalog();
    let mut owned_ids = std::collections::HashSet::<i32>::new();
    let mut owned_max_tier = std::collections::HashMap::<i32, i32>::new();
    if let Some(arr) = ci.get("skill_array").and_then(|v| v.as_array()) {
        for s in arr {
            let sid = j_i64(s.get("skill_id")) as i32;
            if sid > 0 {
                owned_ids.insert(sid);
                if let Some(e) = cat.skill_entry(sid) {
                    owned_max_tier
                        .entry(e.group_id)
                        .and_modify(|m| *m = (*m).max(e.tier))
                        .or_insert(e.tier);
                } else if let Some(gid) = crate::skill_advisor::group_of(sid) {
                    // Gold/evolved tier-3+ skills absent from sweepy_skill_catalog.json (e.g.
                    // 201253 above Front Runner Corners ◎) supersede all lower tiers of that group.
                    owned_max_tier.insert(gid, i32::MAX);
                }
            }
        }
    }
    let fast_learner = ci
        .get("chara_effect_id_array")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().any(|x| j_i64(Some(x)) == FAST_LEARNER_EFFECT_ID))
        .unwrap_or(false);

    // Best hint level per `(group_id, rarity)` currently offered in `skill_tips_array`.
    let mut tips_map = std::collections::HashMap::<(i32, i32), i32>::new();
    if let Some(tips) = ci.get("skill_tips_array").and_then(|v| v.as_array()) {
        for t in tips {
            let gid = j_i64(t.get("group_id")) as i32;
            let rarity = j_i64(t.get("rarity")) as i32;
            let lv = j_i64(t.get("level")) as i32;
            if gid > 0 && rarity > 0 {
                tips_map
                    .entry((gid, rarity))
                    .and_modify(|m| *m = (*m).max(lv))
                    .or_insert(lv);
            }
        }
    }
    if tips_map.is_empty() {
        return None;
    }

    let mut picks: Vec<i32> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    let mut seen_picks = std::collections::HashSet::<i32>::new();

    for &raw_sid in target_skills {
        let sid = raw_sid as i32;
        if sid <= 0 || owned_ids.contains(&sid) || seen_picks.contains(&sid) {
            continue;
        }
        let Some(entry) = cat.skill_entry(sid) else {
            continue;
        };
        if entry.tier <= 0 || entry.base_cost <= 0 {
            continue;
        }
        let cur_tier = owned_max_tier.get(&entry.group_id).copied().unwrap_or(0);
        if cur_tier >= entry.tier {
            continue;
        }
        // Only buy skills explicitly hinted in this run so locked awakening innates never stall,
        // and enforce `min_hint_level` (e.g. Hint Lv3+) when enabled.
        let Some(&target_hint_lv) = tips_map.get(&(entry.group_id, entry.rarity)) else {
            continue;
        };
        if target_hint_lv < min_hint_level {
            continue;
        }
        // Collect prerequisite tiers from `cur_tier + 1` up to `entry.tier` within the group.
        let chain: Vec<catalog::SkillCatalogEntry> = cat
            .skill_group_tiers(entry.group_id)
            .iter()
            .copied()
            .filter(|e| e.tier > cur_tier && e.tier <= entry.tier && e.base_cost > 0)
            .collect();
        if chain.is_empty() || !chain.iter().any(|e| e.skill_id == sid) {
            continue;
        }
        let step_hints: Vec<i32> = chain
            .iter()
            .map(|e| tips_map.get(&(e.group_id, e.rarity)).copied().unwrap_or(0))
            .collect();
        let step_costs: Vec<i32> = chain
            .iter()
            .zip(step_hints.iter())
            .map(|(e, &lv)| skill_effective_cost(e.base_cost, lv, fast_learner))
            .collect();
        let full_cost: i32 = step_costs.iter().sum();
        let all_steps_meet_hint = min_hint_level <= 0
            || step_hints.iter().all(|&lv| lv >= min_hint_level);

        if avail_sp >= full_cost && all_steps_meet_hint {
            avail_sp -= full_cost;
            for e in &chain {
                if seen_picks.insert(e.skill_id) {
                    picks.push(e.skill_id);
                }
            }
            owned_max_tier.insert(entry.group_id, entry.tier);
            labels.push(cat.skill_name(sid as i64));
        } else if chain.len() > 1
            && avail_sp >= step_costs[0]
            && (min_hint_level <= 0 || step_hints[0] >= min_hint_level)
        {
            // Buy the prerequisite white/○ tier now if affordable (and meets hint threshold)
            // while waiting for gold/◎ SP.
            let first = chain[0];
            if !owned_ids.contains(&first.skill_id) && seen_picks.insert(first.skill_id) {
                avail_sp -= step_costs[0];
                picks.push(first.skill_id);
                owned_max_tier.insert(entry.group_id, first.tier);
                labels.push(cat.skill_name(first.skill_id as i64));
            }
        }
    }

    if picks.is_empty() {
        return None;
    }
    let summary = if labels.len() <= 2 {
        labels.join(" + ")
    } else {
        format!("{} + {} (+{} more)", labels[0], labels[1], labels.len() - 2)
    };
    Some((picks, summary))
}

/// Return which post-Inspiration Target Skills buy stage applies on `turn`:
/// - `0`: before 1st Inspiration (`turn < 31`) -> do not buy yet
/// - `1`: after 1st Inspiration (`31..=54`) -> buy once
/// - `2`: after 2nd Inspiration (`turn >= 55`) -> buy once
pub(crate) fn post_inspiration_buy_stage(turn: i64) -> u8 {
    if turn >= 55 {
        2
    } else if turn >= 31 {
        1
    } else {
        0
    }
}

/// True only when the advice action is a clean Career Home screen action (never mid-event or mid-race).
pub(crate) fn is_clean_home_action(action: &AdviceAction) -> bool {
    match action {
        AdviceAction::Training { .. }
        | AdviceAction::Rest { .. }
        | AdviceAction::Outing { .. }
        | AdviceAction::Infirmary
        | AdviceAction::Wisdom => true,
        AdviceAction::Race { phase, .. } => phase == "entry",
        _ => false,
    }
}

static LAST_TARGET_SKILL_STAGE: OnceLock<Mutex<(i64, u8)>> = OnceLock::new();

fn maybe_trigger_parent_target_skills_buy(
    state: &J,
    turn: i64,
    action: &AdviceAction,
    cfg: &SweepyConfig,
) {
    if cfg.mode != "parent_farmer"
        || !cfg.parent_config.auto_buy_target_skills
        || cfg.parent_config.target_skills.is_empty()
        || !autoplay::is_enabled()
        || autoplay::has_active_loop_task()
        || !is_clean_home_action(action)
    {
        return;
    }
    let stage = post_inspiration_buy_stage(turn);
    if stage == 0 {
        return;
    }
    let Some(ci) = state.get("chara_info") else {
        return;
    };
    let has_event = state
        .get("unchecked_event_array")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if j_i64(ci.get("playing_state")) != 1 || has_event {
        return;
    }
    let sm_cid = j_i64(ci.get("single_mode_chara_id"));
    // Mark this Inspiration stage done even if 0 skills are eligible right now, so we only
    // attempt once after 1st Inspiration (T31+) and once after 2nd Inspiration (T55+) — never
    // looping every turn.
    let mut g = LAST_TARGET_SKILL_STAGE
        .get_or_init(|| Mutex::new((0, 0)))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if g.0 == sm_cid && g.1 >= stage {
        return;
    }
    *g = (sm_cid, stage);
    let min_hint = auto_buy_min_hint_level(cfg);
    let Some((picks, label)) =
        plan_parent_target_skills(state, &cfg.parent_config.target_skills, min_hint)
    else {
        return;
    };
    let stage_lbl = if stage == 1 { "Post-1st Inspo" } else { "Post-2nd Inspo" };
    let hint_tag = if min_hint > 0 {
        format!(", Hint Lv{min_hint}+")
    } else {
        String::new()
    };
    autoplay::start_targeted_skill_buy(picks, label.clone());
    push_log(format!(
        "T{turn}: Target Skills ({stage_lbl}{hint_tag}) — auto-buying {label}"
    ));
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

    // Aptitude Guard: allow Dirt >= D (4); Turf/Distance >= C (5) in parent_farmer, >= B (6) in Ace.
    let chara = state.get("chara_info");
    let turf_apt = j_i64(chara.and_then(|c| c.get("proper_ground_turf")));
    let dirt_apt = j_i64(chara.and_then(|c| c.get("proper_ground_dirt")));
    if (turf_apt > 0 || dirt_apt > 0) && info.distance > 0 {
        let is_dirt = info.ground.eq_ignore_ascii_case("Dirt");
        let ground_apt = if is_dirt { dirt_apt } else { turf_apt };
        let dist_apt = if info.distance <= 1400 {
            j_i64(chara.and_then(|c| c.get("proper_distance_short")))
        } else if info.distance <= 1800 {
            j_i64(chara.and_then(|c| c.get("proper_distance_mile")))
        } else if info.distance <= 2400 {
            j_i64(chara.and_then(|c| c.get("proper_distance_middle")))
        } else {
            j_i64(chara.and_then(|c| c.get("proper_distance_long")))
        };
        let min_dist_apt = if cfg.mode == "parent_farmer" { 5 } else { 6 };
        let min_ground_apt = if is_dirt { 4 } else { min_dist_apt };
        if ground_apt < min_ground_apt || dist_apt < min_dist_apt {
            return Err(format!(
                "Skip [SCHED] {} ({}m {}): aptitude too low (ground={ground_apt}/{min_ground_apt}, dist={dist_apt}/{min_dist_apt})",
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
    let venus = state.get("venus_data_set");
    if let Some(arr) = venus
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
    // Before activating `/spirit_use`, `active_effect_info_array` is empty — read the ready apex (`spirit_num == 15`)!
    if let Some(arr) = venus
        .and_then(|v| v.get("spirit_info_array"))
        .and_then(|a| a.as_array())
    {
        for sp in arr {
            if j_i64(sp.get("spirit_num")) == 15 {
                let sid = j_i64(sp.get("spirit_id"));
                let gid = match sid {
                    9040 | 1..=8 => 9040,
                    9041 | 9..=16 => 9041,
                    9042 | 17..=24 => 9042,
                    _ => 0,
                };
                if gid > 0 {
                    return goddess_label(gid);
                }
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

/// Effective Alarm Clock threshold for a race:
/// - Grand Masters Goddess races (`is_venus_race`) and Finale turns (`turn >= 73`) always require P1.
/// - Mandatory career goals use their actual route `target_rank` (`1`, `3`, `5`, or `18` for Participate);
///   the game never offers an Alarm Clock when `rank <= target_rank` even if `burn_clocks` is enabled.
/// - Optional / scheduled non-mandatory races never offer an Alarm Clock (`18`).
pub(crate) fn effective_clock_limit(
    mandatory: bool,
    is_venus_race: bool,
    turn: i64,
    target_rank: i32,
) -> i32 {
    if is_venus_race || (mandatory && turn >= 73) {
        1
    } else if mandatory {
        if target_rank > 0 {
            target_rank.clamp(1, 18)
        } else {
            18
        }
    } else {
        18
    }
}

fn format_race_macro(op: &str, params: &JsonMap<String, J>, state: &J, _burn_clocks: bool) -> AdviceSnap {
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
    let clock_limit = effective_clock_limit(mandatory, false, turn_now, target_rank as i32) as i64;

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
                    clock_limit: 18,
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
            let raw_sid = ev.map(|e| j_i64(e.get("story_id"))).unwrap_or(0);
            let sid = if raw_sid == 400_005_430 { 400_005_105 } else { raw_sid };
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
        assert!(ev.title.len() > 0);
        // Active Goddess label resolves ready apex from spirit_info_array spirit_num==15
        let st_rdy = json!({
            "venus_data_set": {
                "venus_spirit_active_effect_info_array": [],
                "spirit_info_array": [
                    {"spirit_num": 15, "spirit_id": 9040}
                ]
            }
        });
        assert_eq!(active_goddess_in_state(&st_rdy), goddess_label(9040));
        // 400005430 canonicalizes to 400005105 story title
        assert_eq!(cat.story_name(400_005_430), cat.story_name(400_005_105));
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

    #[test]
    fn schedule_validation_hard_blocks_invalid_picks_and_goal_clashes() {
        let empty = BTreeMap::new();
        let ctx_sw = ScheduleValidationCtx {
            card_id: 100101, // Special Week (T12 Debut, T27 Kisaragi Sho, T34 Derby #166, T44 Kikuka Sho #168, T70 Japan Cup #79, T72 Arima #81)
            current_turn: 20,
            current_fans: Some(30_000),
            aptitudes: [7, 1, 2, 5, 7, 7], // Turf A, Dirt G, Spr F, Mile C, Med A, Long A
            mode_parent: true,
        };

        // 1) Debut (T12) and Finals (T73+) are hard-blocked
        let err_debut = validate_schedule_pick(12, 1069, &empty, &ctx_sw).unwrap_err();
        assert!(err_debut.contains("Debut"), "unexpected debut err: {err_debut}");
        let err_finals = validate_schedule_pick(73, 81, &empty, &ctx_sw).unwrap_err();
        assert!(err_finals.contains("Finals"), "unexpected finals err: {err_finals}");

        // 2) Turn with zero G1/G2/G3 races (T28 was OP-only and pruned!) is hard-blocked
        let err_t28 = validate_schedule_pick(28, 163, &empty, &ctx_sw).unwrap_err();
        assert!(err_t28.contains("No verified G1/G2/G3"), "unexpected t28 err: {err_t28}");

        // 3) Valid G1 race on the WRONG turn (Satsuki Sho #163 runs on T31, not T34) is hard-blocked
        let err_wrong_turn = validate_schedule_pick(34, 163, &empty, &ctx_sw).unwrap_err();
        assert!(err_wrong_turn.contains("does not run on T34"), "unexpected wrong-turn err: {err_wrong_turn}");
        assert!(err_wrong_turn.contains("T31"), "should tell user actual turn: {err_wrong_turn}");

        // 4) Non-G1/G2/G3 race (Debut #1069) on a valid turn is hard-blocked
        let err_non_g = validate_schedule_pick(31, 1069, &empty, &ctx_sw).unwrap_err();
        assert!(err_non_g.contains("G1/G2/G3"), "unexpected non-graded err: {err_non_g}");

        // 5) Career goal clash: Special Week's T34 goal is Derby (#166), so Japanese Oaks (#165) MUST be blocked!
        let err_clash = validate_schedule_pick(34, 165, &empty, &ctx_sw).unwrap_err();
        assert!(err_clash.contains("Special Week"), "should name trainee: {err_clash}");
        assert!(err_clash.contains("Tokyo Yushun"), "should name goal race: {err_clash}");
        assert!(err_clash.contains("Japanese Oaks"), "should name conflicting pick: {err_clash}");

        // Picking the exact same race as the goal (Derby #166 on T34) is allowed
        assert!(validate_schedule_pick(34, 166, &empty, &ctx_sw).is_ok());

        // Character-specific goal variant (Narita Brian #101601 has Arima Kinen #1089 on T48; standard #81 is the same race!)
        let ctx_nb = ScheduleValidationCtx {
            card_id: 101601,
            current_turn: 20,
            current_fans: Some(50_000),
            aptitudes: [7, 1, 2, 6, 7, 7],
            mode_parent: true,
        };
        assert!(validate_schedule_pick(48, 81, &empty, &ctx_nb).is_ok());
        // But Tokyo Daishoten (#1027) on T48 DOES clash with Narita Brian's Arima Kinen!
        assert!(validate_schedule_pick(48, 1027, &empty, &ctx_nb).is_err());

        // 6) Duplicate turn in bulk schedule validation is hard-blocked
        let dup_err = validate_schedule_entries(&[(31, 163), (31, 162)], &ScheduleValidationCtx::default())
            .unwrap_err();
        assert!(dup_err.contains("Duplicate race on T31"), "unexpected dup err: {dup_err}");
    }

    #[test]
    fn schedule_validation_soft_warnings_allow_pick_and_explain_risks() {
        let mut sched = BTreeMap::new();
        sched.insert("45".into(), 77); // Queen Elizabeth II Cup (G1)
        sched.insert("46".into(), 79); // Japan Cup (G1)

        // Special Week has mandatory Kikuka Sho on T44!
        // Adding T45 + T46 forms a 3-race streak T44-T46 with her career goal!
        let ctx = ScheduleValidationCtx {
            card_id: 100101,
            current_turn: 20,
            current_fans: Some(2_100), // Too low for Japan Cup (25,000) / Tokyo Daishoten (25,000)
            aptitudes: [7, 3, 2, 5, 7, 7], // Turf A, Dirt E (3), Sprint F (2), Mile C (5), Med A, Long A
            mode_parent: false, // Scoremaxxer requires Turf/Dist >= B (6)
        };

        // 1) Low Dirt aptitude (E) + low fans on Tokyo Daishoten (#1027 on T48) -> allowed with BOTH warnings!
        let warns_dirt = validate_schedule_pick(48, 1027, &sched, &ctx)
            .expect("poor aptitude & low fans should warn, not block");
        assert!(warns_dirt.iter().any(|w| w.kind == "aptitude" && w.message.contains("Dirt") && w.message.contains("(E")));
        assert!(warns_dirt.iter().any(|w| w.kind == "fans" && w.message.contains("2,100")));

        // 2) Full audit detects the 3-race streak T44-T46 (T44 Kikuka Sho goal + T45 + T46)
        let audit = audit_full_schedule(&sched, &ctx);
        assert!(
            audit
                .warnings
                .iter()
                .any(|w| w.kind == "streak" && w.message.contains("3 races in a row (T44–T46)")),
            "expected T44-T46 streak warning, got: {:?}",
            audit.warnings
        );
        assert!(audit.by_turn.contains_key("45"));
        assert!(audit.by_turn.contains_key("46"));

        // 3) Mile C (5): warns in Scoremaxxer (needs B+), does NOT warn in Parent Farmer (allows C+)
        let warns_mile_score = validate_schedule_pick(33, 164, &BTreeMap::new(), &ctx)
            .expect("low distance apt warns");
        assert!(warns_mile_score.iter().any(|w| w.kind == "aptitude" && w.message.contains("Mile")));
        let mut ctx_parent = ctx.clone();
        ctx_parent.mode_parent = true;
        let warns_mile_parent = validate_schedule_pick(33, 164, &BTreeMap::new(), &ctx_parent)
            .expect("mile C ok in parent mode");
        assert!(!warns_mile_parent.iter().any(|w| w.kind == "aptitude"));
    }

    #[test]
    fn custom_presets_backwards_compat_and_slug_normalization() {
        // Old trackside-sweepy.json without `custom_presets` must deserialize cleanly!
        let old_json = r#"{"filter_masks":[16383],"race_schedule":{"31":163},"schedule_preset":"custom","filter_preset":"all","target_skills":[],"event_locks":{}}"#;
        let parsed: ParentConfig = serde_json::from_str(old_json).expect("backwards compat");
        assert!(parsed.custom_presets.is_empty());
        assert_eq!(parsed.race_schedule.get("31"), Some(&163));

        // Reserved/built-in slugs get prefixed safely
        assert_eq!(normalize_preset_slug("My Turf Route!"), "my_turf_route");
        assert_eq!(normalize_preset_slug("none"), "user_none");
        assert_eq!(normalize_preset_slug("turf_med_long"), "user_turf_med_long");
        assert_eq!(normalize_preset_slug("   "), "");

        // Normalization keeps valid custom presets and strips invalid/non-G1-G3 entries inside them
        let mut cfg = ParentConfig::default();
        let mut sched = BTreeMap::new();
        sched.insert("31".into(), 163); // valid Satsuki Sho G1
        sched.insert("12".into(), 1069); // invalid Debut turn -> dropped
        cfg.custom_presets.insert(
            "My Route".into(),
            CustomSchedulePreset {
                label: "My Route".into(),
                schedule: sched,
            },
        );
        let norm = normalize_parent_config(&cfg);
        let saved = norm.custom_presets.get("my_route").expect("normalized slug");
        assert_eq!(saved.label, "My Route");
        assert_eq!(saved.schedule.len(), 1);
        assert_eq!(saved.schedule.get("31"), Some(&163));
    }

    #[test]
    fn curated_mile_dirt_presets_exist_and_have_zero_goal_clashes() {
        let cat = catalog();
        let expected: &[(&str, i64, usize)] = &[
            ("mile_dirt_oguri", 100601, 22),
            ("mile_dirt_pasa", 101401, 22),
            ("mile_dirt_opera", 101501, 21),
            ("mile_dirt_gold_city", 104001, 20),
            ("mile_dirt_bourbon", 102602, 23),
            ("mile_dirt_maruzensky", 100401, 23),
            ("mile_dirt_digital", 101901, 23),
            ("mile_dirt_inari", 103401, 22),
            ("mile_dirt_mayano", 102401, 21),
            ("mile_dirt_seiun", 102001, 22),
            ("mile_dirt_rudolf", 101701, 22),
        ];

        for &(slug, card_id, expected_count) in expected {
            let preset = cat
                .schedule_presets
                .iter()
                .find(|p| p.slug == slug)
                .unwrap_or_else(|| panic!("missing built-in preset '{slug}'"));
            assert_eq!(
                preset.schedule.len(),
                expected_count,
                "unexpected race count for preset '{slug}'"
            );
            for (tk, &pid) in &preset.schedule {
                let turn: i64 = tk.parse().expect("numeric turn");
                assert!(
                    cat.schedule_race_on_turn(turn, pid).is_some(),
                    "preset '{slug}' has invalid/non-G1-G3 race ({turn}, {pid})"
                );
            }
            let clashes = schedule_goal_clashes(&preset.schedule, card_id);
            assert!(
                clashes.is_empty(),
                "preset '{slug}' has career-goal clashes for card {card_id}: {clashes:?}"
            );
            // Must match universal auto_fit_mile_dirt_schedule output identically!
            let auto_fitted = auto_fit_mile_dirt_schedule(card_id);
            assert_eq!(
                preset.schedule, auto_fitted,
                "preset '{slug}' diverged from auto_fit_mile_dirt_schedule({card_id})"
            );
            assert_eq!(
                matching_mile_dirt_preset_slug(card_id, &auto_fitted),
                slug
            );
        }

        // Mayano Top Gun alt costume (102402) matches mile_dirt_mayano with 0 clashes and drops T48/T54/T60
        let my = auto_fit_mile_dirt_schedule(102402);
        assert_eq!(my.len(), 21);
        assert!(!my.contains_key("48"));
        assert!(!my.contains_key("54"));
        assert!(!my.contains_key("60"));
        assert_eq!(my.get("46"), Some(&79));
        assert_eq!(my.get("70"), Some(&78));
        assert_eq!(matching_mile_dirt_preset_slug(102402, &my), "mile_dirt_mayano");

        // Spot-check key smart swaps:
        // Gold City: double swap T46 -> Mile CS (#78) + T72 -> Tokyo Daishoten (#1027)
        let gc = auto_fit_mile_dirt_schedule(104001);
        assert_eq!(gc.get("46"), Some(&78));
        assert!(!gc.contains_key("70"));
        assert_eq!(gc.get("72"), Some(&1027));
        assert!(!gc.contains_key("48"));

        // Oguri Cap: T70 -> Japan Cup (#79), T46 removed (mandatory Mile CS)
        let og = auto_fit_mile_dirt_schedule(100601);
        assert_eq!(og.get("70"), Some(&79));
        assert!(!og.contains_key("46"));

        // Maruzensky: T72 -> Tokyo Daishoten (#1027), T48 removed (mandatory Arima Kinen)
        let mz = auto_fit_mile_dirt_schedule(100401);
        assert_eq!(mz.get("72"), Some(&1027));
        assert!(!mz.contains_key("48"));
    }

    #[test]
    fn external_schedule_presets_hot_reload_override_and_reject_invalid_entries() {
        let dir = std::env::temp_dir().join(format!(
            "trackside_ext_presets_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("trackside-sweepy-presets.json");

        // 1) Initial file: adds a new preset + overrides built-in `turf_med_long` + mixes invalid entries
        let v1 = r#"{
            "schedule_presets": [
                {
                    "slug": "my_live_route",
                    "label": "My Live Route",
                    "schedule": {
                        "31": 163,
                        "34": 166,
                        "12": 1069,
                        "34_bad": 166,
                        "70": 999999
                    }
                },
                {
                    "slug": "turf_med_long",
                    "label": "Overridden Turf Med/Long (2)",
                    "schedule": { "46": 79, "72": 81 }
                },
                {
                    "slug": "all_invalid",
                    "label": "Should Be Skipped",
                    "schedule": { "12": 1069, "73": 81 }
                },
                {
                    "slug": "none",
                    "label": "Reserved Slug",
                    "schedule": { "31": 163 }
                }
            ]
        }"#;
        std::fs::write(&path, v1).expect("write v1");

        let mut cache = ExternalPresetsCache::default();
        let ext1 = load_external_schedule_presets_with_cache(&path, &mut cache);
        assert_eq!(ext1.len(), 2, "only valid presets should load");
        let added = ext1.iter().find(|p| p.slug == "my_live_route").expect("added preset");
        assert_eq!(added.schedule.len(), 2, "invalid turns/pids must be stripped");
        assert_eq!(added.schedule.get("31"), Some(&163));
        assert_eq!(added.schedule.get("34"), Some(&166));
        assert!(!added.schedule.contains_key("12"));
        assert!(!added.schedule.contains_key("70"));

        let merged1 = merge_schedule_presets(&catalog().schedule_presets, &ext1);
        let overridden = merged1.iter().find(|p| p.slug == "turf_med_long").expect("overridden");
        assert_eq!(overridden.label, "Overridden Turf Med/Long (2)");
        assert_eq!(overridden.schedule.len(), 2);
        assert!(merged1.iter().any(|p| p.slug == "my_live_route"));

        // 2) Modify file on disk (different length/content) -> hot-reloads immediately without recompile!
        let v2 = r#"{
            "my_map_route": {
                "label": "Map Format Hot Reload",
                "schedule": { "23": 624, "52": 1, "60": 1022 }
            }
        }"#;
        std::fs::write(&path, v2).expect("write v2");
        let ext2 = load_external_schedule_presets_with_cache(&path, &mut cache);
        assert_eq!(ext2.len(), 1);
        assert_eq!(ext2[0].slug, "my_map_route");
        assert_eq!(ext2[0].label, "Map Format Hot Reload");
        assert_eq!(ext2[0].schedule.len(), 3);

        // 3) Plain array format + malformed JSON safety check
        let (arr_p, arr_w) = parse_external_schedule_presets_str(
            r#"[{"slug":"arr_test","label":"Array Preset","schedule":{"31":163,"28":163}}]"#,
        );
        assert_eq!(arr_p.len(), 1);
        assert_eq!(arr_p[0].schedule.len(), 1);
        assert!(!arr_w.is_empty(), "invalid T28 race should emit warning");

        let (bad_p, bad_w) = parse_external_schedule_presets_str("{ not valid json");
        assert!(bad_p.is_empty());
        assert!(!bad_w.is_empty());

        // 4) Config hot-reload parser preserves salt and rejects broken JSON
        let cfg_file = dir.join("trackside-sweepy.json");
        std::fs::write(
            &cfg_file,
            r#"{"mode":"parent_farmer","search_rollouts":1024,"parent_config":{"schedule_preset":"custom","race_schedule":{"31":163,"12":1069}}}"#,
        )
        .expect("write cfg");
        let reloaded = parse_config_from_path(&cfg_file, Some("0123456789abcdef0123456789abcdef"))
            .expect("parse config");
        assert_eq!(reloaded.mode, "parent_farmer");
        assert_eq!(reloaded.search_rollouts, 1024);
        assert_eq!(reloaded.account_salt, "0123456789abcdef0123456789abcdef");
        assert_eq!(reloaded.parent_config.race_schedule.len(), 1);
        assert_eq!(reloaded.parent_config.race_schedule.get("31"), Some(&163));

        std::fs::write(&cfg_file, "{ broken").expect("write broken");
        assert!(parse_config_from_path(&cfg_file, None).is_err());

        // Deleting external presets file clears cache cleanly
        let _ = std::fs::remove_file(&path);
        let ext3 = load_external_schedule_presets_with_cache(&path, &mut cache);
        assert!(ext3.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_fit_mile_dirt_zero_clashes_across_all_75_trainees() {
        let cat = catalog();
        assert_eq!(
            cat.career_goals.len(),
            75,
            "expected all 75 trainees in sweepy_career_goals.json"
        );
        for &chara_id in cat.career_goals.keys() {
            let card_id = chara_id * 100 + 1;
            let fitted = auto_fit_mile_dirt_schedule(card_id);
            assert!(
                !fitted.is_empty(),
                "empty schedule for chara {chara_id} ({})",
                cat.chara_name(card_id)
            );
            for (tk, &pid) in &fitted {
                let turn: i64 = tk.parse().expect("numeric turn");
                let race = cat.schedule_race_on_turn(turn, pid).unwrap_or_else(|| {
                    panic!(
                        "unverified/non-G1-G3 race ({turn}, {pid}) for chara {chara_id} ({})",
                        cat.chara_name(card_id)
                    )
                });
                assert!(matches!(race.grade, 100 | 200 | 300));
            }
            let clashes = schedule_goal_clashes(&fitted, card_id);
            assert!(
                clashes.is_empty(),
                "career-goal clash for chara {chara_id} ({}): {clashes:?}",
                cat.chara_name(card_id)
            );
            let entries: Vec<(i64, i64)> = fitted
                .iter()
                .map(|(k, &pid)| (k.parse::<i64>().unwrap(), pid))
                .collect();
            let ctx = ScheduleValidationCtx {
                card_id,
                ..Default::default()
            };
            assert!(
                validate_schedule_entries(&entries, &ctx).is_ok(),
                "validate_schedule_entries failed for chara {chara_id} ({})",
                cat.chara_name(card_id)
            );
        }
    }

    #[test]
    fn effective_clock_limit_respects_real_goal_rank_and_gm_races() {
        // Ines Fujin T23 Asahi Hai F.S. is a Top-5 mandatory goal: finishing P2 must NOT trigger Alarm Clock.
        let ines_st = json!({ "chara_info": { "card_id": 103102 } });
        let (_, _, req_rank) =
            gemini::mandatory_goal_race_on_turn(&ines_st, 23).expect("Ines Fujin T23 goal");
        assert!(req_rank >= 5, "expected Top-5 goal on T23, got {req_rank}");
        let lim = effective_clock_limit(true, false, 23, req_rank as i32);
        assert_eq!(lim, req_rank as i32);
        assert!(2 <= lim, "P2 clears Top-5 goal and cannot spend an Alarm Clock");
        assert!(6 > lim, "P6 fails Top-5 goal and triggers Alarm Clock pause");

        // Mandatory 1st-place goal & GM Goddess races / Finals (T73+) require P1.
        assert_eq!(effective_clock_limit(true, false, 60, 1), 1);
        assert_eq!(effective_clock_limit(false, true, 48, 18), 1);
        assert_eq!(effective_clock_limit(true, false, 78, 18), 1);

        // Optional / scheduled non-mandatory races never offer an Alarm Clock.
        assert_eq!(effective_clock_limit(false, false, 44, 1), 18);
    }

    #[test]
    fn plan_parent_target_skills_buys_hinted_targets_and_chains() {
        let targets = vec![200541, 201251, 201611, 201651]; // Escape Artist, FR Corners ◎, Tail Held High, Slipstream
        // 1) Toggle OFF (min_hint_level = 0): Hinted Escape Artist (gold g=20054 r=2 lv1 = 162, Fast-Paced base=180 -> 342)
        //    + Tail Held High (g=20161 r=1 lv2 = 80) with 450 SP -> buys [200542, 200541, 201611]
        let st = json!({
            "chara_info": {
                "skill_point": 450,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20054, "rarity": 2, "level": 1},
                    {"group_id": 20161, "rarity": 1, "level": 2}
                ]
            }
        });
        let (picks, lbl) = plan_parent_target_skills(&st, &targets, 0).expect("should plan targets");
        assert_eq!(picks, vec![200542, 200541, 201611]);
        assert!(lbl.contains("Escape Artist"));

        // 2) Same hints with partial SP (230 SP): cannot afford full Escape Artist (342),
        //    buys prereq Fast-Paced (180), 50 SP left < 80 for Tail Held High.
        let st_partial = json!({
            "chara_info": {
                "skill_point": 230,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20054, "rarity": 2, "level": 1},
                    {"group_id": 20161, "rarity": 1, "level": 2}
                ]
            }
        });
        let (picks_res, _) = plan_parent_target_skills(&st_partial, &targets, 0).expect("should buy prereq");
        assert_eq!(picks_res, vec![200542]);

        // 3) Front Runner Corners ◎ (201251, g=20125, r=1) when ○ (201252) is already owned -> upgrades to [201251]
        let st_dbl = json!({
            "chara_info": {
                "skill_point": 200,
                "skill_array": [{"skill_id": 201252}],
                "skill_tips_array": [{"group_id": 20125, "rarity": 1, "level": 2}]
            }
        });
        let (picks_dbl, _) = plan_parent_target_skills(&st_dbl, &targets, 0).expect("upgrade ◎");
        assert_eq!(picks_dbl, vec![201251]);

        // 4) Unhinted target skills must NOT trigger shop opens.
        let st_unhinted = json!({
            "chara_info": {
                "skill_point": 999,
                "skill_array": [],
                "skill_tips_array": []
            }
        });
        assert!(plan_parent_target_skills(&st_unhinted, &targets, 0).is_none());

        // 5) Owning tier-3 Gold/evolved skill (e.g. 201253 above Front Runner Corners ◎)
        //    must suppress re-buying lower tiers 201252 / 201251!
        let st_t3 = json!({
            "chara_info": {
                "skill_point": 600,
                "skill_array": [{"skill_id": 201253}],
                "skill_tips_array": [{"group_id": 20125, "rarity": 1, "level": 3}]
            }
        });
        assert!(plan_parent_target_skills(&st_t3, &[201252, 201251], AUTO_BUY_MIN_HINT_LVL).is_none());

        // 6) Post-Inspiration stage & clean Home action guards
        assert_eq!(post_inspiration_buy_stage(29), 0);
        assert_eq!(post_inspiration_buy_stage(30), 0);
        assert_eq!(post_inspiration_buy_stage(31), 1);
        assert_eq!(post_inspiration_buy_stage(54), 1);
        assert_eq!(post_inspiration_buy_stage(55), 2);
        assert_eq!(post_inspiration_buy_stage(72), 2);
        assert!(is_clean_home_action(&AdviceAction::Training {
            facility_idx: 0,
            command_id: 101,
            is_summer: false,
        }));
        assert!(is_clean_home_action(&AdviceAction::Race {
            phase: "entry".into(),
            program_id: 163,
            race_name: "Satsuki Sho".into(),
            running_style: 1,
            mandatory: true,
            clock_limit: 5,
        }));
        assert!(!is_clean_home_action(&AdviceAction::EventChoice {
            slot: 1,
            choice_count: 2,
        }));
        assert!(!is_clean_home_action(&AdviceAction::ContinueEvent));

        // 7) Every ID in all 4 style velocity presets must exist in the embedded skill catalog.
        let cat = catalog();
        for preset in [
            FRONT_RUNNER_VELOCITY_TARGET_SKILLS,
            PACE_CHASER_VELOCITY_TARGET_SKILLS,
            LATE_SURGER_VELOCITY_TARGET_SKILLS,
            END_CLOSER_VELOCITY_TARGET_SKILLS,
        ] {
            for &sid in preset {
                let e = cat
                    .skill_entry(sid as i32)
                    .unwrap_or_else(|| panic!("missing skill_entry for {sid}"));
                assert!(e.tier > 0 && e.base_cost > 0, "invalid preset skill {sid}");
            }
        }
    }

    #[test]
    fn auto_buy_min_hint_lvl3_enforces_hint_threshold_across_all_edge_cases() {
        let targets = vec![200541, 201251, 201611, 201651]; // Escape Artist, FR Corners ◎, Tail Held High, Slipstream

        // 1) Default config enables Hint Lv3+ gate; toggling OFF drops threshold to 0;
        //    missing JSON key defaults to true, explicit false loads false.
        let def = SweepyConfig::default();
        assert!(def.auto_buy_min_hint_lvl3);
        assert_eq!(auto_buy_min_hint_level(&def), 3);
        let mut off = def.clone();
        off.auto_buy_min_hint_lvl3 = false;
        assert_eq!(auto_buy_min_hint_level(&off), 0);
        let missing_key: SweepyConfig = serde_json::from_str("{}").expect("empty cfg");
        assert!(missing_key.auto_buy_min_hint_lvl3);
        let explicit_false: SweepyConfig =
            serde_json::from_str(r#"{"auto_buy_min_hint_lvl3":false}"#).expect("false cfg");
        assert!(!explicit_false.auto_buy_min_hint_lvl3);

        // 2) Rejects Lv0, Lv1, Lv2 — EVEN WITH Fast Learner (effect id 7, which adds +10% discount to 30% total!)
        let st_low = json!({
            "chara_info": {
                "skill_point": 1200,
                "chara_effect_id_array": [7],
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20161, "rarity": 1, "level": 0},
                    {"group_id": 20165, "rarity": 1, "level": 1},
                    {"group_id": 20125, "rarity": 1, "level": 2}
                ]
            }
        });
        assert!(
            plan_parent_target_skills(&st_low, &targets, AUTO_BUY_MIN_HINT_LVL).is_none(),
            "must NEVER buy Lv0/Lv1/Lv2 skills when Hint Lv3+ is enabled (even with Fast Learner)"
        );
        // Same state with toggle OFF (min_hint_level = 0) buys them!
        let (picks_off, _) = plan_parent_target_skills(&st_low, &targets, 0).expect("toggle OFF buys Lv0-2");
        assert!(picks_off.contains(&201611) && picks_off.contains(&201651));

        // 3) Accepts Lv3, Lv4, Lv5 and skips Lv2 in the same run.
        let st_mixed = json!({
            "chara_info": {
                "skill_point": 1200,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20161, "rarity": 1, "level": 3}, // Tail Held High -> PASS
                    {"group_id": 20165, "rarity": 1, "level": 4}, // Slipstream -> PASS
                    {"group_id": 20125, "rarity": 1, "level": 2}  // FR Corners -> REJECT
                ]
            }
        });
        let (picks_mixed, _) =
            plan_parent_target_skills(&st_mixed, &targets, AUTO_BUY_MIN_HINT_LVL).expect("Lv3/4 pass");
        assert_eq!(picks_mixed, vec![201611, 201651]);

        // Lv5 passes as well
        let st_lv5 = json!({
            "chara_info": {
                "skill_point": 500,
                "skill_array": [],
                "skill_tips_array": [{"group_id": 20161, "rarity": 1, "level": 5}]
            }
        });
        let (picks_lv5, _) =
            plan_parent_target_skills(&st_lv5, &[201611], AUTO_BUY_MIN_HINT_LVL).expect("Lv5 pass");
        assert_eq!(picks_lv5, vec![201611]);

        // 4) 2-tier white -> gold chain (Fast-Paced 200542 -> Escape Artist 200541):
        //    a) Gold is Lv3, White prereq is only Lv2 (unowned) -> MUST reject BOTH (never sneak-buy Lv2 prereq!)
        let st_gold3_white2 = json!({
            "chara_info": {
                "skill_point": 900,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20054, "rarity": 1, "level": 2},
                    {"group_id": 20054, "rarity": 2, "level": 3}
                ]
            }
        });
        assert!(
            plan_parent_target_skills(&st_gold3_white2, &[200541], AUTO_BUY_MIN_HINT_LVL).is_none(),
            "must NOT buy Lv2 prereq white skill to reach Lv3 gold"
        );

        //    b) Gold is Lv3, White prereq is unhinted -> MUST reject BOTH
        let st_gold3_white0 = json!({
            "chara_info": {
                "skill_point": 900,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20054, "rarity": 2, "level": 3}
                ]
            }
        });
        assert!(
            plan_parent_target_skills(&st_gold3_white0, &[200541], AUTO_BUY_MIN_HINT_LVL).is_none(),
            "must NOT buy unhinted white prereq to reach Lv3 gold"
        );

        //    c) BOTH White (Lv3) and Gold (Lv3) -> buys full chain [200542, 200541]
        let st_both3 = json!({
            "chara_info": {
                "skill_point": 900,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20054, "rarity": 1, "level": 3},
                    {"group_id": 20054, "rarity": 2, "level": 3}
                ]
            }
        });
        let (picks_both3, _) =
            plan_parent_target_skills(&st_both3, &[200541], AUTO_BUY_MIN_HINT_LVL).expect("both Lv3");
        assert_eq!(picks_both3, vec![200542, 200541]);

        //    d) Both White (Lv3) and Gold (Lv3), partial SP (140 SP -> covers discounted Fast-Paced 126 SP only) -> buys [200542]
        let st_both3_partial = json!({
            "chara_info": {
                "skill_point": 140,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20054, "rarity": 1, "level": 3},
                    {"group_id": 20054, "rarity": 2, "level": 3}
                ]
            }
        });
        let (picks_part3, _) =
            plan_parent_target_skills(&st_both3_partial, &[200541], AUTO_BUY_MIN_HINT_LVL)
                .expect("partial Lv3 white");
        assert_eq!(picks_part3, vec![200542]);

        //    e) White prereq ALREADY OWNED + Gold Lv3 (even with no white tip) -> buys [200541]
        let st_owned_w_gold3 = json!({
            "chara_info": {
                "skill_point": 400,
                "skill_array": [{"skill_id": 200542}],
                "skill_tips_array": [
                    {"group_id": 20054, "rarity": 2, "level": 3}
                ]
            }
        });
        let (picks_g3, _) =
            plan_parent_target_skills(&st_owned_w_gold3, &[200541], AUTO_BUY_MIN_HINT_LVL)
                .expect("owned white + Lv3 gold");
        assert_eq!(picks_g3, vec![200541]);

        // 5) Same-rarity ○ -> ◎ (Front Runner Corners 201252 -> 201251): Lv2 rejected even when ○ owned; Lv3 buys upgrade!
        let st_dbl_lv2 = json!({
            "chara_info": {
                "skill_point": 300,
                "skill_array": [{"skill_id": 201252}],
                "skill_tips_array": [{"group_id": 20125, "rarity": 1, "level": 2}]
            }
        });
        assert!(plan_parent_target_skills(&st_dbl_lv2, &[201251], AUTO_BUY_MIN_HINT_LVL).is_none());

        let st_dbl_lv3 = json!({
            "chara_info": {
                "skill_point": 300,
                "skill_array": [{"skill_id": 201252}],
                "skill_tips_array": [{"group_id": 20125, "rarity": 1, "level": 3}]
            }
        });
        let (picks_dbl3, _) =
            plan_parent_target_skills(&st_dbl_lv3, &[201251], AUTO_BUY_MIN_HINT_LVL).expect("Lv3 ◎");
        assert_eq!(picks_dbl3, vec![201251]);

        // 6) Duplicate tips for same (group_id, rarity) take max level: [lv=1, lv=4] -> max 4 >= 3 -> passes!
        let st_dup_tips = json!({
            "chara_info": {
                "skill_point": 400,
                "skill_array": [],
                "skill_tips_array": [
                    {"group_id": 20161, "rarity": 1, "level": 1},
                    {"group_id": 20161, "rarity": 1, "level": 4}
                ]
            }
        });
        let (picks_dup, _) =
            plan_parent_target_skills(&st_dup_tips, &[201611], AUTO_BUY_MIN_HINT_LVL).expect("max tip lv4");
        assert_eq!(picks_dup, vec![201611]);
    }
}
