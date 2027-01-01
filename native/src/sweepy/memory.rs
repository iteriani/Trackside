//! Cross-Run Learning Memory & Post-Run Reflection (`trackside-sweepy-memory.json`).
//!
//! Tracks a compact ledger during every career (stats vs blueprint targets at T37/T48/T61/Final,
//! Goddess levels, Red anchor hits/misses, training fails, bad conditions, Rest/Pal/Race counts),
//! persists run scorecards to `trackside-sweepy-memory.json`, and runs an async post-run AGY
//! reflection to distill concrete `learned_lessons` that seed the next career with zero context bloat.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};

use crate::sweepy::catalog::catalog;
use crate::sweepy::gemini::{
    self, current_stats_arr, extract_bad_conditions, parse_gm_pyramid, CareerBlueprint,
};
use crate::sweepy::{config_path, j_i64, AdviceAction, SweepyConfig};

const MAX_TRAINEES: usize = 32;
const MAX_RECENT_RUNS: usize = 5;
const MAX_LESSONS: usize = 8;
const MAX_BUG_FLAGS: usize = 6;
const MAX_HIGHLIGHTS: usize = 8;
const MAX_OVERRIDE_NOTES: usize = 10;
const MIN_REFLECT_TURN: i64 = 37; // Reflect on completed runs OR abandoned runs that reached Summer 1+

static REFLECT_IN_FLIGHT_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// True while one or more async post-run AGY reflection threads (`sweepy-reflect-*`) are running.
/// Used by the auto-restart loop to wait cleanly before starting Run N+1 so Run N's updated
/// lessons & bug flags are guaranteed to be persisted first.
pub fn reflection_in_flight() -> bool {
    REFLECT_IN_FLIGHT_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0
}

struct ReflectInFlightGuard;
impl Drop for ReflectInFlightGuard {
    fn drop(&mut self) {
        let _ = REFLECT_IN_FLIGHT_COUNT.fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |v| Some(v.saturating_sub(1)),
        );
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RunSummary {
    pub run_id: u64,
    pub trainee: String,
    pub end_turn: i64,
    pub completed: bool,
    pub final_stats: [i64; 5],
    pub target_stats: [i64; 5],
    pub sp: i64,
    pub goddess_levels: [i64; 3],
    pub target_goddess_levels: [i64; 3],
    pub red_anchors_hit: Vec<i64>,
    pub red_anchors_missed: Vec<i64>,
    pub pace_t37: Option<[i64; 5]>,
    pub pace_t48: Option<[i64; 5]>,
    pub pace_t61: Option<[i64; 5]>,
    pub rests: u32,
    pub pal_dates: u32,
    pub vol_races: u32,
    pub bad_cond_turns: u32,
    pub stat_drops: u32,
    pub coach_overrides: u32,
    pub override_notes: Vec<String>,
    pub highlights: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct TraineeMemory {
    pub card_id: i64,
    pub trainee_name: String,
    pub recent_runs: Vec<RunSummary>,
    pub learned_lessons: Vec<String>,
    pub nn_bug_flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MemoryStore {
    pub version: u32,
    pub next_run_id: u64,
    pub trainees: BTreeMap<String, TraineeMemory>,
}

#[derive(Debug, Clone, Default)]
struct ActiveLedger {
    active: bool,
    finalized: bool,
    card_id: i64,
    trainee_name: String,
    last_turn: i64,
    last_stats: [i64; 5],
    sp: i64,
    peak_sp: i64,
    goddess_levels: [i64; 3],
    target_stats: [i64; 5],
    target_goddess_levels: [i64; 3],
    red_anchors_hit: Vec<i64>,
    red_anchors_missed: Vec<i64>,
    checked_anchors: Vec<i64>,
    pace_t37: Option<[i64; 5]>,
    pace_t48: Option<[i64; 5]>,
    pace_t61: Option<[i64; 5]>,
    rests: u32,
    pal_dates: u32,
    vol_races: u32,
    bad_cond_turns: u32,
    stat_drops: u32,
    coach_overrides: u32,
    override_notes: Vec<String>,
    highlights: Vec<String>,
}

fn memory_path() -> &'static PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| config_path().with_file_name("trackside-sweepy-memory.json"))
}

fn store_lock() -> &'static Mutex<MemoryStore> {
    static ST: OnceLock<Mutex<MemoryStore>> = OnceLock::new();
    ST.get_or_init(|| Mutex::new(load_store()))
}

fn ledger_lock() -> &'static Mutex<ActiveLedger> {
    static LD: OnceLock<Mutex<ActiveLedger>> = OnceLock::new();
    LD.get_or_init(|| Mutex::new(ActiveLedger::default()))
}

fn mlog(msg: &str) {
    crate::tools::log(&format!("[sweepy-mem] {msg}"));
}

/// Enforce strict memory & disk size bounds on all collections in `MemoryStore` (including LRU
/// eviction by newest `run_id` when `trainees.len() > MAX_TRAINEES`).
fn enforce_store_bounds(store: &mut MemoryStore) {
    for tm in store.trainees.values_mut() {
        if tm.recent_runs.len() > MAX_RECENT_RUNS {
            let drop_n = tm.recent_runs.len() - MAX_RECENT_RUNS;
            tm.recent_runs.drain(0..drop_n);
        }
        for run in &mut tm.recent_runs {
            run.highlights.truncate(MAX_HIGHLIGHTS);
            run.override_notes.truncate(MAX_OVERRIDE_NOTES);
        }
        tm.learned_lessons.truncate(MAX_LESSONS);
        tm.nn_bug_flags.truncate(MAX_BUG_FLAGS);
    }
    while store.trainees.len() > MAX_TRAINEES {
        let oldest_key = store
            .trainees
            .iter()
            .min_by_key(|(k, tm)| {
                let newest_run = tm.recent_runs.iter().map(|r| r.run_id).max().unwrap_or(0);
                (newest_run, k.as_str())
            })
            .map(|(k, _)| k.clone());
        match oldest_key {
            Some(k) => {
                store.trainees.remove(&k);
            }
            None => break,
        }
    }
}

/// True when `note_state` must start a fresh `ActiveLedger`: inactive, already finalized (e.g.
/// same-trainee auto-loop Run N+1 without a preceding `on_new_career`), switched trainee, or
/// career turn jumped backwards by > 2 turns (fresh run started manually on same trainee).
fn should_reset_ledger(
    active: bool,
    finalized: bool,
    prev_card_id: i64,
    prev_turn: i64,
    card_id: i64,
    turn: i64,
) -> bool {
    !active || finalized || prev_card_id != card_id || turn.saturating_add(2) < prev_turn
}

fn load_store() -> MemoryStore {
    let p = memory_path();
    let Ok(txt) = std::fs::read_to_string(p) else {
        return MemoryStore {
            version: 1,
            next_run_id: 1,
            trainees: BTreeMap::new(),
        };
    };
    let mut s: MemoryStore = serde_json::from_str(&txt).unwrap_or_default();
    if s.version == 0 {
        s.version = 1;
    }
    if s.next_run_id == 0 {
        s.next_run_id = 1;
    }
    enforce_store_bounds(&mut s);
    s
}

fn write_store_atomic(path: &std::path::Path, store: &MemoryStore) -> std::io::Result<()> {
    // Compact JSON keeps `trackside-sweepy-memory.json` ~60% smaller and faster to parse/write.
    let txt = serde_json::to_string(store)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);
    std::fs::write(&tmp, txt.as_bytes())?;
    if std::fs::rename(&tmp, path).is_err() {
        let res = std::fs::write(path, txt.as_bytes());
        let _ = std::fs::remove_file(&tmp);
        return res;
    }
    Ok(())
}

fn save_store(store: &mut MemoryStore) {
    enforce_store_bounds(store);
    let _ = write_store_atomic(memory_path(), store);
}

fn push_hl(list: &mut Vec<String>, msg: String) {
    if list.len() < MAX_HIGHLIGHTS && !list.contains(&msg) {
        list.push(msg);
    }
}

/// Observe live career state updates (called on every server response in `mod.rs`).
pub fn note_state(state: &J, scen_id: i64, bp: &CareerBlueprint) {
    let Some(chara) = state.get("chara_info") else {
        return;
    };
    let card_id = j_i64(chara.get("card_id"));
    let turn = j_i64(chara.get("turn"));
    if card_id <= 0 || turn <= 0 {
        return;
    }
    let stats = current_stats_arr(state);
    let sp = j_i64(chara.get("skill_point"));
    let mood = j_i64(chara.get("motivation"));
    let bad = extract_bad_conditions(state);
    let pyr = if scen_id == 5 && state.get("venus_data_set").is_some() {
        parse_gm_pyramid(state)
    } else {
        None
    };

    let Ok(mut ld) = ledger_lock().lock() else {
        return;
    };
    if should_reset_ledger(ld.active, ld.finalized, ld.card_id, ld.last_turn, card_id, turn) {
        *ld = ActiveLedger {
            active: true,
            finalized: false,
            card_id,
            trainee_name: catalog().chara_name(card_id),
            last_turn: turn,
            last_stats: stats,
            sp,
            peak_sp: sp,
            target_stats: bp.target_stats,
            target_goddess_levels: bp.target_goddess_levels,
            ..Default::default()
        };
    }

    // Detect stat regression (failed training!)
    if turn >= ld.last_turn && ld.last_stats.iter().sum::<i64>() > 0 {
        let dropped = (0..5).any(|i| stats[i] + 3 < ld.last_stats[i]);
        if dropped {
            ld.stat_drops = ld.stat_drops.saturating_add(1);
            push_hl(&mut ld.highlights, format!("T{turn} stat drop / training fail"));
        }
    }

    // Snapshot key milestone turns
    if turn == 37 && ld.pace_t37.is_none() {
        ld.pace_t37 = Some(stats);
    } else if turn == 48 && ld.pace_t48.is_none() {
        ld.pace_t48 = Some(stats);
    } else if turn == 61 && ld.pace_t61.is_none() {
        ld.pace_t61 = Some(stats);
    }

    // Track bad conditions
    if !bad.is_empty() && turn > ld.last_turn {
        ld.bad_cond_turns = ld.bad_cond_turns.saturating_add(1);
        push_hl(
            &mut ld.highlights,
            format!("T{turn} {} (M:{mood})", bad.join(",")),
        );
    }

    // Track Goddess levels & Red anchor hits/misses at T48 / T72 / T78
    if let Some(ref p) = pyr {
        ld.goddess_levels = p.levels;
        if matches!(turn, 48 | 72 | 78) && !ld.checked_anchors.contains(&turn) {
            let has_red = p.active_goddess.as_deref() == Some("Red")
                || p.ready_burst.as_deref() == Some("Red");
            if has_red {
                ld.checked_anchors.push(turn);
                if !ld.red_anchors_hit.contains(&turn) {
                    ld.red_anchors_hit.push(turn);
                }
            }
        }
        // If we passed an anchor turn without ever having Red active/ready on it, record miss!
        for &anc in &[48i64, 72, 78] {
            if turn > anc && !ld.checked_anchors.contains(&anc) {
                ld.checked_anchors.push(anc);
                ld.red_anchors_missed.push(anc);
                push_hl(
                    &mut ld.highlights,
                    format!("Missed T{anc} Red anchor (R{}/B{}/Y{})", p.levels[0], p.levels[1], p.levels[2]),
                );
            }
        }
    }

    ld.last_turn = ld.last_turn.max(turn);
    ld.last_stats = stats;
    ld.sp = sp;
    ld.peak_sp = ld.peak_sp.max(sp);
    ld.target_stats = bp.target_stats;
    ld.target_goddess_levels = bp.target_goddess_levels;
}

/// Record chosen action counts (Rest / Pal Outing / Voluntary Race / Coach overrides & reasons).
pub fn note_decision(
    turn: i64,
    action: &AdviceAction,
    was_coach_override: bool,
    coach_note: Option<&str>,
) {
    let Ok(mut ld) = ledger_lock().lock() else {
        return;
    };
    if !ld.active || ld.finalized {
        return;
    }
    if was_coach_override {
        ld.coach_overrides = ld.coach_overrides.saturating_add(1);
        if let Some(note) = coach_note {
            let trimmed: String = note.trim().chars().take(120).collect();
            if !trimmed.is_empty() && ld.override_notes.len() < MAX_OVERRIDE_NOTES {
                let entry = format!("T{turn}: {trimmed}");
                if !ld.override_notes.contains(&entry) {
                    ld.override_notes.push(entry);
                }
            }
        }
    }
    match action {
        AdviceAction::Rest { .. } => ld.rests = ld.rests.saturating_add(1),
        AdviceAction::Outing { is_pal: true, .. } => ld.pal_dates = ld.pal_dates.saturating_add(1),
        AdviceAction::Race { mandatory: false, .. } => ld.vol_races = ld.vol_races.saturating_add(1),
        _ => {}
    }
}

/// Finalize the current active career (on Career Complete OR when starting a new career),
/// persist its scorecard, and trigger async AGY post-run reflection if it reached T37+.
pub fn finalize_current_run(completed: bool, cfg: &SweepyConfig) {
    let (snap, truly_completed) = {
        let Ok(mut ld) = ledger_lock().lock() else {
            return;
        };
        if !ld.active || ld.finalized || ld.card_id <= 0 {
            return;
        }
        // Giving up / retiring early also emits `single_mode_finish_common`, so only mark
        // `completed = true` when the career actually reached Turn 78 (GM Final)!
        let truly_completed = completed && ld.last_turn >= 78;
        let should_record = truly_completed || ld.last_turn >= MIN_REFLECT_TURN;
        ld.finalized = true;
        if !should_record {
            return;
        }
        (ld.clone(), truly_completed)
    };

    // Check missed T78 anchor only if career actually reached T78 without Red on T78
    let mut red_hit = snap.red_anchors_hit.clone();
    let mut red_missed = snap.red_anchors_missed.clone();
    if truly_completed && !snap.checked_anchors.contains(&78) {
        red_missed.push(78);
    }
    red_hit.sort();
    red_missed.sort();

    let recorded_sp = snap.peak_sp.max(snap.sp);

    let (run_summary, recent_compact_runs, existing_lessons, existing_bug_flags, card_key) = {
        let Ok(mut st) = store_lock().lock() else {
            return;
        };
        let run_id = st.next_run_id;
        st.next_run_id = st.next_run_id.saturating_add(1);
        let summary = RunSummary {
            run_id,
            trainee: snap.trainee_name.clone(),
            end_turn: snap.last_turn,
            completed: truly_completed,
            final_stats: snap.last_stats,
            target_stats: snap.target_stats,
            sp: recorded_sp,
            goddess_levels: snap.goddess_levels,
            target_goddess_levels: snap.target_goddess_levels,
            red_anchors_hit: red_hit,
            red_anchors_missed: red_missed,
            pace_t37: snap.pace_t37,
            pace_t48: snap.pace_t48,
            pace_t61: snap.pace_t61,
            rests: snap.rests,
            pal_dates: snap.pal_dates,
            vol_races: snap.vol_races,
            bad_cond_turns: snap.bad_cond_turns,
            stat_drops: snap.stat_drops,
            coach_overrides: snap.coach_overrides,
            override_notes: snap.override_notes.clone(),
            highlights: snap.highlights.clone(),
        };
        let key = snap.card_id.to_string();
        let entry = st.trainees.entry(key.clone()).or_insert_with(|| TraineeMemory {
            card_id: snap.card_id,
            trainee_name: snap.trainee_name.clone(),
            recent_runs: Vec::new(),
            learned_lessons: Vec::new(),
            nn_bug_flags: Vec::new(),
        });
        entry.trainee_name = snap.trainee_name.clone();
        entry.recent_runs.push(summary.clone());
        if entry.recent_runs.len() > MAX_RECENT_RUNS {
            let drop_n = entry.recent_runs.len() - MAX_RECENT_RUNS;
            entry.recent_runs.drain(0..drop_n);
        }
        // Seed deterministic fallback lessons & bug flags if AGY reflection isn't enabled or fails
        if entry.learned_lessons.is_empty() {
            entry.learned_lessons = deterministic_lessons(&summary);
        }
        if entry.nn_bug_flags.is_empty() {
            entry.nn_bug_flags = deterministic_nn_bug_flags(&entry.recent_runs);
        }
        let recent_compact: Vec<J> = entry
            .recent_runs
            .iter()
            .rev()
            .take(3)
            .map(|r| {
                json!({
                    "run_id": r.run_id,
                    "end_turn": r.end_turn,
                    "completed": r.completed,
                    "final_stats": r.final_stats,
                    "target_stats": r.target_stats,
                    "sp": r.sp,
                    "goddess_levels": r.goddess_levels,
                    "rests": r.rests,
                    "stat_drops": r.stat_drops,
                    "coach_overrides": r.coach_overrides,
                    "override_notes": r.override_notes,
                })
            })
            .collect();
        let lessons = entry.learned_lessons.clone();
        let bug_flags = entry.nn_bug_flags.clone();
        save_store(&mut st);
        (summary, recent_compact, lessons, bug_flags, key)
    };

    mlog(&format!(
        "Recorded Run #{} ({} T{} {}) — Stats {:?} SP:{} GM:R{}/B{}/Y{} Overrides:{}",
        run_summary.run_id,
        run_summary.trainee,
        run_summary.end_turn,
        if truly_completed { "COMPLETE" } else { "STOPPED" },
        run_summary.final_stats,
        run_summary.sp,
        run_summary.goddess_levels[0],
        run_summary.goddess_levels[1],
        run_summary.goddess_levels[2],
        run_summary.coach_overrides,
    ));

    // Spawn async 1-shot AGY post-run reflection (never blocks gameplay!)
    let coach = cfg.strategy_coach.clone();
    if coach.enabled && coach.backend == "agy" {
        REFLECT_IN_FLIGHT_COUNT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let spawned = std::thread::Builder::new()
            .name(format!("sweepy-reflect-{}", run_summary.run_id))
            .spawn(move || {
                let _guard = ReflectInFlightGuard;
                let prompt_json = json!({
                    "blueprint_goal": coach.blueprint.goal_prompt,
                    "latest_run": run_summary,
                    "recent_runs": recent_compact_runs,
                    "previous_learned_lessons": existing_lessons,
                    "previous_nn_bug_flags": existing_bug_flags,
                });
                match gemini::reflect_on_run_via_agy(&coach.model, &prompt_json) {
                    Ok(refl) => {
                        let cleaned_lessons: Vec<String> = refl
                            .lessons
                            .into_iter()
                            .map(|s| s.trim().chars().take(140).collect::<String>())
                            .filter(|s| !s.is_empty())
                            .take(MAX_LESSONS)
                            .collect();
                        let cleaned_bugs: Vec<String> = refl
                            .nn_bug_flags
                            .into_iter()
                            .map(|s| s.trim().chars().take(150).collect::<String>())
                            .filter(|s| !s.is_empty())
                            .take(MAX_BUG_FLAGS)
                            .collect();
                        if !cleaned_lessons.is_empty() || refl.has_bug_flags_key {
                            if let Ok(mut st) = store_lock().lock() {
                                if let Some(tm) = st.trainees.get_mut(&card_key) {
                                    if !cleaned_lessons.is_empty() {
                                        tm.learned_lessons = cleaned_lessons.clone();
                                    }
                                    if refl.has_bug_flags_key {
                                        tm.nn_bug_flags = cleaned_bugs.clone();
                                    }
                                    save_store(&mut st);
                                }
                            }
                            mlog(&format!(
                                "AGY reflection updated {} lesson(s) & {} NN bug flag(s) for {}!",
                                cleaned_lessons.len(),
                                cleaned_bugs.len(),
                                run_summary.trainee
                            ));
                        }
                    }
                    Err(e) => mlog(&format!("AGY reflection skipped: {e}")),
                }
            });
        if spawned.is_err() {
            let _ = REFLECT_IN_FLIGHT_COUNT.fetch_update(
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
                |v| Some(v.saturating_sub(1)),
            );
        }
    }
}

/// Reset the active ledger when a brand-new career starts (after finalizing any prior run!).
pub fn on_new_career(cfg: &SweepyConfig) {
    finalize_current_run(false, cfg);
    if let Ok(mut ld) = ledger_lock().lock() {
        *ld = ActiveLedger::default();
    }
}

fn deterministic_lessons(r: &RunSummary) -> Vec<String> {
    let mut out = Vec::new();
    let names = ["Speed", "Stamina", "Power", "Guts", "Wit"];
    let mut worst_i = 0usize;
    let mut worst_def = 0i64;
    for i in 0..5 {
        let def = r.target_stats[i] - r.final_stats[i];
        if def > worst_def {
            worst_def = def;
            worst_i = i;
        }
    }
    if worst_def >= 200 {
        out.push(format!(
            "{} finished {} below target ({}/{}) — prioritize strong {} rainbows earlier",
            names[worst_i], worst_def, r.final_stats[worst_i], r.target_stats[worst_i], names[worst_i]
        ));
    }
    let gnames = ["Red", "Blue", "Yellow"];
    for i in 0..3 {
        if r.goddess_levels[i] < r.target_goddess_levels[i] {
            out.push(format!(
                "{} Goddess finished short (Lv{}/{}) — steer Slot 1/5 toward {} earlier",
                gnames[i], r.goddess_levels[i], r.target_goddess_levels[i], gnames[i]
            ));
        }
    }
    if !r.red_anchors_missed.is_empty() {
        out.push(format!(
            "Missed Red anchor on {:?} — lock Slot 1/5 Red 5 turns ahead and hold ready Red",
            r.red_anchors_missed
        ));
    }
    if r.stat_drops >= 2 {
        out.push(format!(
            "{} training failures last run — avoid gambling >12% fail trainings without huge EV",
            r.stat_drops
        ));
    }
    out.truncate(MAX_LESSONS);
    out
}

/// Deterministic fallback NN/simulator bug detector across recent runs (used when AGY reflection
/// hasn't run yet or is disabled; AGY reflection refines/replaces these with richer diagnostics).
fn deterministic_nn_bug_flags(runs: &[RunSummary]) -> Vec<String> {
    let mut flags = Vec::new();
    let Some(last) = runs.last() else {
        return flags;
    };
    let names = ["SPD", "STA", "POW", "GUT", "WIT"];
    let completed: Vec<&RunSummary> = runs.iter().filter(|r| r.completed).collect();
    if !completed.is_empty() {
        for i in 0..5 {
            if last.target_stats[i] < 1000 {
                continue;
            }
            let severe_cnt = completed
                .iter()
                .filter(|r| r.target_stats[i] - r.final_stats[i] >= 300)
                .count();
            if severe_cnt >= 2 || (completed.len() == 1 && last.target_stats[i] - last.final_stats[i] >= 350) {
                flags.push(format!(
                    "[reward] {} repeatedly starved ({}/{} in {}/{} runs) — check {} reward weight/floor",
                    names[i],
                    last.final_stats[i],
                    last.target_stats[i],
                    severe_cnt,
                    completed.len(),
                    names[i]
                ));
            }
        }
    }
    if last.coach_overrides >= 5 {
        flags.push(format!(
            "[policy] High AGY override count ({} in Run #{}) — audit override_notes for NN blind spots",
            last.coach_overrides, last.run_id
        ));
    }
    if last.completed && last.rests >= 8 {
        flags.push(format!(
            "[reward] Excessive Rest clicks ({} rests in Run #{}) — NN may be under-valuing Wit rainbows",
            last.rests, last.run_id
        ));
    }
    if last.stat_drops >= 3 {
        flags.push(format!(
            "[policy] {} training fails in Run #{} — NN may be under-penalizing >12% fail risk",
            last.stat_drops, last.run_id
        ));
    }
    flags.truncate(MAX_BUG_FLAGS);
    flags
}

pub fn clear_nn_bug_flags(card_id: i64) {
    if let Ok(mut st) = store_lock().lock() {
        if card_id > 0 {
            if let Some(tm) = st.trainees.get_mut(&card_id.to_string()) {
                tm.nn_bug_flags.clear();
            }
        } else {
            for tm in st.trainees.values_mut() {
                tm.nn_bug_flags.clear();
            }
        }
        save_store(&mut st);
    }
    mlog(&format!("Cleared NN bug flags (card_id={card_id})"));
}

/// Compact JSON memory block injected into AGY's turn context (tiny ~150 tokens, zero bloat!).
pub fn context_json_for_card(card_id: i64) -> Option<J> {
    if card_id <= 0 {
        return None;
    }
    let st = store_lock().lock().ok()?;
    let tm = st.trainees.get(&card_id.to_string())?;
    if tm.recent_runs.is_empty() && tm.learned_lessons.is_empty() {
        return None;
    }
    let recent: Vec<J> = tm
        .recent_runs
        .iter()
        .rev()
        .take(3)
        .map(|r| {
            json!({
                "run": r.run_id,
                "end_turn": r.end_turn,
                "completed": r.completed,
                "stats": format!("{}/{}/{}/{}/{}", r.final_stats[0], r.final_stats[1], r.final_stats[2], r.final_stats[3], r.final_stats[4]),
                "sp": r.sp,
                "gm": format!("R{}/B{}/Y{}", r.goddess_levels[0], r.goddess_levels[1], r.goddess_levels[2]),
                "red_hit": r.red_anchors_hit,
                "red_missed": r.red_anchors_missed,
                "fails": r.stat_drops,
            })
        })
        .collect();
    Some(json!({
        "trainee": tm.trainee_name,
        "recent_runs": recent,
        "learned_lessons": tm.learned_lessons,
    }))
}

pub fn get_trainee_memory(card_id: i64) -> Option<TraineeMemory> {
    if card_id <= 0 {
        return None;
    }
    store_lock()
        .lock()
        .ok()
        .and_then(|st| st.trainees.get(&card_id.to_string()).cloned())
}

pub fn clear_trainee_memory(card_id: i64) {
    if let Ok(mut st) = store_lock().lock() {
        if card_id > 0 {
            st.trainees.remove(&card_id.to_string());
        } else {
            st.trainees.clear();
        }
        save_store(&mut st);
    }
    mlog(&format!("Cleared cross-run memory (card_id={card_id})"));
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_lessons_capture_stat_goddess_and_anchor_gaps() {
        let r = RunSummary {
            run_id: 1,
            trainee: "Satono Diamond".into(),
            end_turn: 78,
            completed: true,
            final_stats: [1320, 1180, 1140, 880, 820],
            target_stats: [1500, 1200, 1200, 900, 1200],
            sp: 2210,
            goddess_levels: [4, 5, 2],
            target_goddess_levels: [5, 3, 3],
            red_anchors_hit: vec![72, 78],
            red_anchors_missed: vec![48],
            stat_drops: 2,
            ..Default::default()
        };
        let lessons = deterministic_lessons(&r);
        assert!(lessons.iter().any(|l| l.contains("Wit")));
        assert!(lessons.iter().any(|l| l.contains("Yellow")));
        assert!(lessons.iter().any(|l| l.contains("48")));
        assert!(lessons.iter().any(|l| l.contains("training failures")));

        let r2 = RunSummary {
            run_id: 2,
            trainee: "Satono Diamond".into(),
            end_turn: 78,
            completed: true,
            final_stats: [1474, 1207, 1127, 963, 823],
            target_stats: [1500, 1200, 1200, 900, 1200],
            rests: 8,
            coach_overrides: 7,
            stat_drops: 3,
            ..Default::default()
        };
        let bugs = deterministic_nn_bug_flags(&[r, r2]);
        assert!(bugs.iter().any(|b| b.contains("[reward]") && b.contains("WIT")));
        assert!(bugs.iter().any(|b| b.contains("[policy]") && b.contains("override")));
        assert!(bugs.iter().any(|b| b.contains("Excessive Rest")));
        assert!(bugs.iter().any(|b| b.contains("training fails")));

        let clean = RunSummary {
            run_id: 3,
            end_turn: 78,
            completed: true,
            final_stats: [1420, 1205, 1160, 905, 1140],
            target_stats: [1500, 1200, 1200, 900, 1200],
            rests: 3,
            coach_overrides: 1,
            stat_drops: 0,
            ..Default::default()
        };
        assert!(deterministic_nn_bug_flags(&[clean]).is_empty());
    }

    #[test]
    fn ledger_resets_on_finalized_same_trainee_or_backward_turn_jump() {
        // Same trainee, active & not finalized, advancing normally -> keep ledger
        assert!(!should_reset_ledger(true, false, 106702, 24, 106702, 25));
        assert!(!should_reset_ledger(true, false, 106702, 24, 106702, 24));
        // Same trainee AFTER prior run finalized (same-parent Auto-Loop Run N+1!) -> MUST reset!
        assert!(should_reset_ledger(true, true, 106702, 78, 106702, 1));
        assert!(should_reset_ledger(true, true, 106702, 78, 106702, 78));
        // Same trainee manually restarted from T35 -> T1 without on_new_career -> MUST reset!
        assert!(should_reset_ledger(true, false, 106702, 35, 106702, 1));
        // Different trainee -> MUST reset!
        assert!(should_reset_ledger(true, false, 106702, 10, 100401, 10));
        // Inactive -> MUST reset!
        assert!(should_reset_ledger(false, false, 106702, 1, 106702, 1));
    }

    #[test]
    fn enforce_store_bounds_evicts_oldest_trainees_and_caps_fields() {
        let mut store = MemoryStore {
            version: 1,
            next_run_id: 200,
            trainees: BTreeMap::new(),
        };
        for i in 0..(MAX_TRAINEES + 5) {
            let run_id = (i as u64) + 1;
            let mut runs = Vec::new();
            for j in 0..(MAX_RECENT_RUNS + 3) {
                runs.push(RunSummary {
                    run_id: run_id * 10 + j as u64,
                    highlights: (0..20).map(|h| format!("h{h}")).collect(),
                    override_notes: (0..20).map(|n| format!("n{n}")).collect(),
                    ..Default::default()
                });
            }
            store.trainees.insert(
                format!("{}", 100000 + i),
                TraineeMemory {
                    card_id: 100000 + i as i64,
                    trainee_name: format!("Uma {i}"),
                    recent_runs: runs,
                    learned_lessons: (0..20).map(|l| format!("L{l}")).collect(),
                    nn_bug_flags: (0..20).map(|b| format!("B{b}")).collect(),
                },
            );
        }

        enforce_store_bounds(&mut store);
        assert_eq!(store.trainees.len(), MAX_TRAINEES);
        // Oldest 5 trainees (0..5) must have been evicted; newest kept.
        assert!(!store.trainees.contains_key("100000"));
        assert!(!store.trainees.contains_key("100004"));
        assert!(store.trainees.contains_key("100005"));
        for tm in store.trainees.values() {
            assert!(tm.recent_runs.len() <= MAX_RECENT_RUNS);
            assert!(tm.learned_lessons.len() <= MAX_LESSONS);
            assert!(tm.nn_bug_flags.len() <= MAX_BUG_FLAGS);
            for r in &tm.recent_runs {
                assert!(r.highlights.len() <= MAX_HIGHLIGHTS);
                assert!(r.override_notes.len() <= MAX_OVERRIDE_NOTES);
            }
        }
    }

    #[test]
    fn write_store_atomic_roundtrips_compact_json() {
        let dir = std::env::temp_dir().join(format!("ts_mem_atomic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("memory.json");

        let mut store = MemoryStore {
            version: 1,
            next_run_id: 7,
            trainees: BTreeMap::new(),
        };
        store.trainees.insert(
            "106702".into(),
            TraineeMemory {
                card_id: 106702,
                trainee_name: "Satono Diamond".into(),
                recent_runs: vec![RunSummary {
                    run_id: 6,
                    trainee: "Satono Diamond".into(),
                    end_turn: 78,
                    completed: true,
                    final_stats: [1480, 1200, 1180, 900, 1150],
                    ..Default::default()
                }],
                learned_lessons: vec!["Keep Red ready for T72/T78".into()],
                nn_bug_flags: vec![],
            },
        );
        write_store_atomic(&path, &store).unwrap();
        // Overwrite existing file atomically (tests Windows MoveFileEx replace)
        store.next_run_id = 8;
        write_store_atomic(&path, &store).unwrap();

        let txt = std::fs::read_to_string(&path).unwrap();
        assert!(!txt.contains('\n'), "serialized memory should be compact JSON");
        let parsed: MemoryStore = serde_json::from_str(&txt).unwrap();
        assert_eq!(parsed.next_run_id, 8);
        assert_eq!(parsed.trainees["106702"].recent_runs[0].run_id, 6);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
