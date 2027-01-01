//! Race summary — a post-race window with the finish order, every runner's stats, and the skills
//! that fired, built from the game's own race simulation. The stats-and-skills slice of what
//! Hakuraku shows for an uploaded race, in-game, the moment the result panel comes up.
//!
//! WHERE THE DATA COMES FROM. When a race's simulation lands on the live `RaceInfo` (the 3D path
//! and the skipped path both do this), `race_export` walks the whole managed object graph into a
//! `serde_json::Value` by reflection. That graph already contains everything this needs:
//!
//!   `<RaceHorse>k__BackingField[]`          name, trainer, finish order/time, popularity, and the
//!                                           response packet's stats/style under `_responseHorseData`
//!   `<SimData>k__BackingField`
//!     `_horseResultDataArray[]`             start delay, last-spurt distance per runner
//!     `_frameDataList._items[]`             per-frame `Time` + `HorseDataArray[i].Distance`
//!     `_simEvDataList._items[]`             events; `type == "Skill"` with
//!                                           `param[0]` = runner, `param[1]` = skill id,
//!                                           `param[4]` = bitmask of runners it targeted
//!   `<RaceCourseSet>`, `<RaceTrack>`, `<GroundCondition>`, `<Weather>`, `<Season>`, `<RaceType>`
//!
//! Field names verified 2026-09-13 against a saved export; the event semantics match Hakuraku's
//! reader (`RaceDataUtils.filterCharaSkills` / `filterCharaTargetedSkills`), which is MIT.
//!
//! WHEN IT SHOWS. The simulation - result included - is attached at race START on the 3D path.
//! Showing it then would spoil the race, so a built summary waits as PENDING and is revealed when
//! the race-result panel's own buttons go live (the per-button tick sees them, on both paths).
//!
//! Everything here is plain data: the parse runs on the exporter's worker thread, the overlay
//! reads a clone of a small struct. No IL2CPP is touched.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use serde_json::Value;

fn log(msg: &str) {
    crate::tools::log(&format!("[race-summary] {msg}"));
}

// ── the summary ─────────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, Default)]
pub struct SkillHit {
    pub skill_id: i32,
    pub name: String,
    pub time: f32,
    /// Runner's distance along the course when it fired (interpolated from the frame list).
    pub distance: f32,
    /// Other runners this skill targeted (a debuff), by horse index. Empty for self-only skills.
    pub targets: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Runner {
    pub horse_index: usize,
    pub name: String,
    pub trainer: String,
    pub chara_id: i32,
    pub card_id: i32,
    /// 1-based place.
    pub place: i32,
    pub finish_time: f32,
    /// Seconds behind the runner one place ahead (0 for the winner).
    pub gap_prev: f32,
    pub popularity: i32,
    /// 1 front, 2 pace, 3 late, 4 end.
    pub style: i32,
    pub speed: i32,
    pub stamina: i32,
    pub power: i32,
    pub guts: i32,
    pub wit: i32,
    pub motivation: i32,
    pub start_delay: f32,
    pub last_spurt_distance: f32,
    pub is_player: bool,
    pub skills: Vec<SkillHit>,
    /// Debuffs this runner was hit by: (caster horse index, skill).
    pub hit_by: Vec<(usize, SkillHit)>,
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub race_type: String,
    pub track: String,
    pub distance_m: i32,
    pub ground: String,
    pub condition: String,
    pub weather: String,
    pub season: String,
    pub runners: Vec<Runner>, // in finish order
    pub player_index: Option<usize>,
    pub built_at_ms: u64,
}

static CURRENT: Mutex<Option<Summary>> = Mutex::new(None);
static PENDING: AtomicBool = AtomicBool::new(false);
static WINDOW_OPEN: AtomicBool = AtomicBool::new(false);
/// True when an auto-revealed summary on an active `RaceResultList` panel is currently suppressed
/// by the global in-game UI hide toggle (so unhiding while still on results can restore it).
static SUPPRESSED_BY_HIDE: AtomicBool = AtomicBool::new(false);
/// True when the user manually reopened the window ("Show last race" / preview mock), false when
/// auto-revealed on the post-race result panel.
static MANUAL_OPEN: AtomicBool = AtomicBool::new(false);
/// True while the live `RaceResultList` advance button that triggered `reveal` is still ticking.
static RESULT_PANEL_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Raw pointer key of the live `RaceResultList` button we observed during `reveal`.
static RESULT_BUTTON_PTR: AtomicUsize = AtomicUsize::new(0);
/// Most recent `now_ms()` timestamp when `RESULT_BUTTON_PTR` ticked `ButtonCommon.Update`.
static RESULT_LAST_SEEN_MS: AtomicU64 = AtomicU64::new(0);
static REVEALED_AT: AtomicU64 = AtomicU64::new(0);
static LAST_LOG_PATH: Mutex<Option<usize>> = Mutex::new(None);

/// Grace period before declaring the `RaceResultList` panel closed once its advance button stops
/// ticking (well above any single-frame hitch, well below leaving results and toggling hide later).
const RESULT_LEAVE_GRACE_MS: u64 = 1_000;

fn now_ms() -> u64 {
    crate::tools::clock().elapsed().as_millis() as u64
}

pub fn enabled() -> bool {
    crate::settings::race_summary()
}

fn window_open_with_hidden(all_hidden: bool) -> bool {
    // Gate visual display on the global in-game UI hide toggle without clearing `CURRENT` or
    // affecting race data ingestion / autoplay / result auto-advance.
    !all_hidden
        && WINDOW_OPEN.load(Ordering::Relaxed)
        && enabled()
        && CURRENT.lock().map(|g| g.is_some()).unwrap_or(false)
}

pub fn window_open() -> bool {
    // enabled(): switching the toggle off also stops a summary that was already built or showing.
    window_open_with_hidden(crate::overlay::is_all_ingame_ui_hidden())
}

pub fn set_window_open(open: bool) {
    WINDOW_OPEN.store(open, Ordering::Relaxed);
    MANUAL_OPEN.store(open, Ordering::Relaxed);
    if !open {
        SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
    }
}

/// The summary the overlay draws (a clone; the struct is a few kilobytes).
pub fn current() -> Option<Summary> {
    CURRENT.lock().ok().and_then(|g| g.clone())
}

pub fn pending() -> bool {
    PENDING.load(Ordering::Relaxed)
}

// ── reveal ──────────────────────────────────────────────────────────────────────────────────────

/// Leaf names of the race-result panel's advance button, across race modes. Cheap prefilter so
/// the path walk below runs for a handful of buttons, not every one on screen.
const RESULT_BUTTONS: &[&str] = &["ButtonM00", "NextButton", "ButtonNext", "Next", "RaceResultNextButton"];

/// Called from the ButtonCommon.Update detour for every live button. Two relaxed atomic loads
/// when idle. Reveals the pending summary when the race-result list appears, and tracks when
/// the result panel is dismissed so a hidden race does not flash a stale summary turns later.
pub fn on_button_update(this: *mut std::ffi::c_void) {
    if this.is_null() {
        return;
    }
    let key = this as usize;
    if RESULT_PANEL_ACTIVE.load(Ordering::Relaxed) {
        observe_active_result_button(key, now_ms(), crate::overlay::is_all_ingame_ui_hidden());
        return;
    }
    if !PENDING.load(Ordering::Relaxed) {
        return;
    }
    let name = crate::ui_input::button_name(this);
    if !RESULT_BUTTONS.iter().any(|n| *n == name) {
        return;
    }
    // Each distinct button's path is computed once: the same pointer ticks every frame.
    if LAST_LOG_PATH.lock().map(|g| *g == Some(key)).unwrap_or(false) {
        return;
    }
    if let Ok(mut g) = LAST_LOG_PATH.lock() {
        *g = Some(key);
    }
    let path = unsafe { crate::roomwatch::bridge::object_path(this) };
    if path.contains("RaceResultList") {
        reveal_with_button(key, now_ms(), crate::overlay::is_all_ingame_ui_hidden());
    }
}

/// Lock-free liveness tracker for the active `RaceResultList` advance button.
/// While `btn_key == RESULT_BUTTON_PTR`, refreshes `RESULT_LAST_SEEN_MS`. Once another button
/// ticks after `RESULT_LEAVE_GRACE_MS` without the result button ticking, marks the panel left.
fn observe_active_result_button(btn_key: usize, now: u64, all_hidden: bool) {
    let expected = RESULT_BUTTON_PTR.load(Ordering::Relaxed);
    if expected != 0 && btn_key == expected {
        RESULT_LAST_SEEN_MS.store(now, Ordering::Relaxed);
        return;
    }
    let last = RESULT_LAST_SEEN_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) > RESULT_LEAVE_GRACE_MS {
        on_result_panel_left(all_hidden);
    }
}

/// Called when the game leaves the `RaceResultList` panel. If in-game UI is hidden at that point
/// (and the user did not manually open the summary from the menu), dismiss `WINDOW_OPEN` and
/// `SUPPRESSED_BY_HIDE` so turning hide OFF turns later never pops up a stale old race summary.
/// `CURRENT` stays intact.
fn on_result_panel_left(all_hidden: bool) {
    RESULT_PANEL_ACTIVE.store(false, Ordering::Relaxed);
    RESULT_BUTTON_PTR.store(0, Ordering::Relaxed);
    if all_hidden && !MANUAL_OPEN.load(Ordering::Relaxed) {
        let was_open = WINDOW_OPEN.swap(false, Ordering::Relaxed);
        let was_suppressed = SUPPRESSED_BY_HIDE.swap(false, Ordering::Relaxed);
        if was_open || was_suppressed {
            log("left result panel while in-game UI was hidden - dismissing summary");
        }
    }
}

/// Called by `overlay::set_all_ingame_ui_hidden(true)` when hiding all in-game UI.
/// Immediately closes any auto-revealed summary while remembering if the live result panel
/// is still active so unhiding while still on results restores it cleanly.
pub(crate) fn on_hide_ingame_ui() {
    if MANUAL_OPEN.load(Ordering::Relaxed) {
        return;
    }
    if WINDOW_OPEN.swap(false, Ordering::Relaxed) {
        if RESULT_PANEL_ACTIVE.load(Ordering::Relaxed) {
            SUPPRESSED_BY_HIDE.store(true, Ordering::Relaxed);
            log("in-game UI hidden while on result panel - hiding summary");
        } else {
            SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
        }
    }
}

/// Called by `overlay::set_all_ingame_ui_hidden(false)` right before restoring visibility.
/// Handles transitions (e.g. cutscenes or loading screens with no live buttons) where the
/// result panel closed while hidden before any other button ticked, and restores a suppressed
/// summary if the user unhides while still on the active result panel.
pub(crate) fn on_unhide_ingame_ui() {
    on_unhide_at(now_ms());
}

fn on_unhide_at(now: u64) {
    if !RESULT_PANEL_ACTIVE.load(Ordering::Relaxed) {
        SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
        return;
    }
    let last = RESULT_LAST_SEEN_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) > RESULT_LEAVE_GRACE_MS {
        on_result_panel_left(true);
    } else if SUPPRESSED_BY_HIDE.swap(false, Ordering::Relaxed) && enabled() {
        WINDOW_OPEN.store(true, Ordering::Relaxed);
        log("in-game UI restored while on result panel - showing the summary");
    }
}

fn reveal_with_button(btn_key: usize, now: u64, all_hidden: bool) {
    if !PENDING.swap(false, Ordering::Relaxed) || !enabled() {
        return;
    }
    REVEALED_AT.store(now, Ordering::Relaxed);
    MANUAL_OPEN.store(false, Ordering::Relaxed);
    RESULT_BUTTON_PTR.store(btn_key, Ordering::Relaxed);
    RESULT_LAST_SEEN_MS.store(now, Ordering::Relaxed);
    RESULT_PANEL_ACTIVE.store(btn_key != 0, Ordering::Relaxed);
    if all_hidden {
        WINDOW_OPEN.store(false, Ordering::Relaxed);
        SUPPRESSED_BY_HIDE.store(true, Ordering::Relaxed);
        log("result panel is up - hidden by In-Game UI toggle");
    } else {
        WINDOW_OPEN.store(true, Ordering::Relaxed);
        SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
        log("result panel is up - showing the summary");
    }
}

/// A new race started (sim imported): anything pending or still open from the last one is stale.
pub fn on_new_race() {
    PENDING.store(false, Ordering::Relaxed);
    WINDOW_OPEN.store(false, Ordering::Relaxed);
    SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
    MANUAL_OPEN.store(false, Ordering::Relaxed);
    RESULT_PANEL_ACTIVE.store(false, Ordering::Relaxed);
    RESULT_BUTTON_PTR.store(0, Ordering::Relaxed);
    RESULT_LAST_SEEN_MS.store(0, Ordering::Relaxed);
    if let Ok(mut g) = LAST_LOG_PATH.lock() {
        *g = None;
    }
}

// ── build ───────────────────────────────────────────────────────────────────────────────────────

fn s(v: &Value, k: &str) -> String {
    v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string()
}
fn i(v: &Value, k: &str) -> i32 {
    v.get(k).and_then(|x| x.as_i64()).unwrap_or(0) as i32
}
fn f(v: &Value, k: &str) -> f32 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32
}

/// Build a summary from the walked `RaceInfo` graph and park it as pending. Worker thread.
pub fn ingest(ri: &Value) {
    if !enabled() {
        return;
    }
    let Some(summary) = build(ri) else {
        log("could not build a summary from this RaceInfo (no runners)");
        return;
    };
    let n = summary.runners.len();
    let skills: usize = summary.runners.iter().map(|r| r.skills.len()).sum();
    if let Ok(mut g) = CURRENT.lock() {
        *g = Some(summary);
    }
    WINDOW_OPEN.store(false, Ordering::Relaxed);
    SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
    MANUAL_OPEN.store(false, Ordering::Relaxed);
    RESULT_PANEL_ACTIVE.store(false, Ordering::Relaxed);
    RESULT_BUTTON_PTR.store(0, Ordering::Relaxed);
    RESULT_LAST_SEEN_MS.store(0, Ordering::Relaxed);
    PENDING.store(true, Ordering::Relaxed);
    if let Ok(mut g) = LAST_LOG_PATH.lock() {
        *g = None;
    }
    log(&format!("built: {n} runners, {skills} skill activations - pending the result panel"));
}

fn build(ri: &Value) -> Option<Summary> {
    let horses = ri.get("<RaceHorse>k__BackingField")?.as_array()?;
    if horses.is_empty() {
        return None;
    }
    let sim = ri.get("<SimData>k__BackingField");
    let results = sim.and_then(|s| s.get("_horseResultDataArray")).and_then(|a| a.as_array());
    let frames: Vec<&Value> = sim
        .and_then(|s| s.get("_frameDataList"))
        .and_then(|l| l.get("_items"))
        .and_then(|a| a.as_array())
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let events: Vec<&Value> = sim
        .and_then(|s| s.get("_simEvDataList"))
        .and_then(|l| l.get("_items"))
        .and_then(|a| a.as_array())
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let player = ri.get("_playerHorseIndex").and_then(|x| x.as_i64()).filter(|&p| p >= 0).map(|p| p as usize);

    // Runners, keyed by horse index so events can be attached.
    let mut runners: Vec<Runner> = Vec::with_capacity(horses.len());
    for h in horses {
        let r = h.get("_responseHorseData").cloned().unwrap_or(Value::Null);
        let idx = i(h, "horseIndex").max(0) as usize;
        let res = results.and_then(|a| a.get(idx));
        runners.push(Runner {
            horse_index: idx,
            name: s(h, "<charaName>k__BackingField"),
            trainer: s(h, "<TrainerName>k__BackingField"),
            chara_id: i(h, "charaId"),
            card_id: i(&r, "card_id"),
            place: i(h, "FinishOrder") + 1,
            finish_time: f(h, "FinishTimeRaw"),
            gap_prev: f(h, "FinishDiffTimeFromPrev"),
            popularity: i(&r, "popularity"),
            style: i(&r, "running_style"),
            speed: i(&r, "speed"),
            stamina: i(&r, "stamina"),
            power: i(&r, "pow"),
            guts: i(&r, "guts"),
            wit: i(&r, "wiz"),
            motivation: i(&r, "motivation"),
            start_delay: res.map(|x| f(x, "StartDelayTime")).unwrap_or(0.0),
            last_spurt_distance: res.map(|x| f(x, "LastSpurtStartDistance")).unwrap_or(0.0),
            is_player: Some(idx) == player,
            skills: Vec::new(),
            hit_by: Vec::new(),
        });
    }

    // Distance of runner `idx` at time `t`, linearly interpolated across the sampled frames.
    let distance_at = |idx: usize, t: f32| -> f32 {
        if frames.is_empty() {
            return 0.0;
        }
        let dist = |fr: &Value| fr.get("HorseDataArray").and_then(|a| a.get(idx)).map(|h| f(h, "Distance")).unwrap_or(0.0);
        let mut prev = frames[0];
        for fr in &frames {
            let ft = f(fr, "Time");
            if ft >= t {
                let pt = f(prev, "Time");
                let (d0, d1) = (dist(prev), dist(fr));
                if ft <= pt {
                    return d1;
                }
                let k = ((t - pt) / (ft - pt)).clamp(0.0, 1.0);
                return d0 + (d1 - d0) * k;
            }
            prev = fr;
        }
        dist(frames[frames.len() - 1])
    };

    // Skill events: param[0] runner, param[1] skill id, param[4] target mask.
    let mut hits: Vec<(usize, SkillHit)> = Vec::new();
    for ev in &events {
        if s(ev, "type") != "Skill" {
            continue;
        }
        let Some(p) = ev.get("param").and_then(|x| x.as_array()) else { continue };
        let caster = p.first().and_then(|x| x.as_i64()).unwrap_or(-1);
        let skill_id = p.get(1).and_then(|x| x.as_i64()).unwrap_or(0) as i32;
        if caster < 0 || skill_id <= 0 {
            continue;
        }
        let caster = caster as usize;
        let mask = p.get(4).and_then(|x| x.as_i64()).unwrap_or(0);
        let t = f(ev, "frameTime");
        let targets: Vec<usize> = (0..runners.len()).filter(|&j| j != caster && (mask >> j) & 1 == 1).collect();
        let name = crate::skill_advisor::skill_name(skill_id);
        hits.push((
            caster,
            SkillHit { skill_id, name: if name.is_empty() { format!("skill {skill_id}") } else { name }, time: t, distance: distance_at(caster, t), targets },
        ));
    }
    for (caster, hit) in hits {
        for &tgt in &hit.targets {
            if let Some(r) = runners.iter_mut().find(|r| r.horse_index == tgt) {
                r.hit_by.push((caster, hit.clone()));
            }
        }
        if let Some(r) = runners.iter_mut().find(|r| r.horse_index == caster) {
            r.skills.push(hit);
        }
    }
    for r in &mut runners {
        r.skills.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(std::cmp::Ordering::Equal));
    }
    runners.sort_by_key(|r| r.place);

    let course = ri.get("<RaceCourseSet>k__BackingField").cloned().unwrap_or(Value::Null);
    let track_id = ri.get("<RaceTrack>k__BackingField").map(|t| i(t, "Id")).unwrap_or(0);
    Some(Summary {
        race_type: s(ri, "<RaceType>k__BackingField"),
        track: crate::race::track_name(track_id),
        distance_m: i(&course, "Distance"),
        ground: match i(&course, "Ground") {
            1 => "Turf".into(),
            2 => "Dirt".into(),
            _ => String::new(),
        },
        condition: s(ri, "<GroundCondition>k__BackingField"),
        weather: s(ri, "<Weather>k__BackingField"),
        season: s(ri, "<Season>k__BackingField"),
        runners,
        player_index: player,
        built_at_ms: now_ms(),
    })
}

/// Short label for a running style code.
pub fn style_label(style: i32) -> &'static str {
    match style {
        1 => "Front",
        2 => "Pace",
        3 => "Late",
        4 => "End",
        _ => "",
    }
}

/// "1:46.17" from seconds.
pub fn fmt_time(t: f32) -> String {
    if t <= 0.0 {
        return "-".into();
    }
    let m = (t / 60.0).floor() as i32;
    let sec = t - m as f32 * 60.0;
    format!("{m}:{sec:05.2}")
}

/// Preview-host design aid: a posed race so the window can be styled without the game.
pub fn mock_for_preview() {
    if std::env::var_os("TRACKSIDE_RSUM_MOCK").is_none() {
        return;
    }
    let mk = |idx: usize, name: &str, place: i32, t: f32, gap: f32, pop: i32, style: i32, st: [i32; 5], skills: &[(i32, &str, f32, f32)], player: bool| Runner {
        horse_index: idx,
        name: name.into(),
        trainer: "Trainer".into(),
        chara_id: 1000 + idx as i32,
        card_id: 0,
        place,
        finish_time: t,
        gap_prev: gap,
        popularity: pop,
        style,
        speed: st[0],
        stamina: st[1],
        power: st[2],
        guts: st[3],
        wit: st[4],
        motivation: 4,
        start_delay: 0.04,
        last_spurt_distance: 1468.0,
        is_player: player,
        skills: skills
            .iter()
            .map(|&(id, n, tm, d)| SkillHit { skill_id: id, name: n.into(), time: tm, distance: d, targets: Vec::new() })
            .collect(),
        hit_by: Vec::new(),
    };
    let runners = vec![
        mk(7, "Oguri Cap", 1, 105.39, 0.0, 1, 2, [1610, 1055, 1188, 640, 1183], &[(201591, "Concentration", 0.0, 0.0), (200152, "Corner Recovery", 21.4, 480.0), (100061, "Triumphant Pulse", 84.1, 1690.0)], true),
        mk(4, "Symboli Rudolf", 2, 105.46, 0.07, 3, 2, [1502, 1120, 1077, 700, 1050], &[(200142, "Straightaway Recovery", 32.0, 700.0)], false),
        mk(5, "Special Week", 3, 105.74, 0.28, 2, 3, [1571, 963, 1190, 585, 1022], &[(202051, "Escape Artist", 0.0, 0.0), (200062, "Focus", 55.5, 1210.0)], false),
        mk(1, "Gold Ship", 4, 106.12, 0.38, 6, 4, [1538, 642, 1210, 580, 839], &[], false),
        mk(0, "Eishin Flash", 5, 106.17, 0.05, 1, 3, [1569, 874, 1118, 738, 874], &[(200192, "Lane Change", 44.0, 960.0)], false),
        mk(2, "Grass Wonder", 6, 107.68, 1.51, 9, 4, [1245, 728, 853, 515, 1285], &[], false),
    ];
    if let Ok(mut g) = CURRENT.lock() {
        *g = Some(Summary {
            race_type: "RoomMatch".into(),
            track: "Kyoto".into(),
            distance_m: 2200,
            ground: "Turf".into(),
            condition: "Good".into(),
            weather: "Sunny".into(),
            season: "Fall".into(),
            runners,
            player_index: Some(7),
            built_at_ms: 0,
        });
    }
    RESULT_PANEL_ACTIVE.store(false, Ordering::Relaxed);
    RESULT_BUTTON_PTR.store(0, Ordering::Relaxed);
    RESULT_LAST_SEEN_MS.store(0, Ordering::Relaxed);
    SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
    MANUAL_OPEN.store(true, Ordering::Relaxed);
    WINDOW_OPEN.store(true, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock_test() -> std::sync::MutexGuard<'static, ()> {
        crate::settings::HIDE_UI_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    struct HideRestoreGuard;
    impl Drop for HideRestoreGuard {
        fn drop(&mut self) {
            crate::overlay::set_all_ingame_ui_hidden(false);
            reset_state_for_test();
        }
    }

    fn reset_state_for_test() {
        on_new_race();
        if let Ok(mut g) = CURRENT.lock() {
            *g = None;
        }
    }

    fn seed_pending_summary(track: &str) {
        if let Ok(mut g) = CURRENT.lock() {
            *g = Some(Summary {
                race_type: "Single".into(),
                track: track.into(),
                distance_m: 2000,
                ground: "Turf".into(),
                runners: vec![Runner {
                    horse_index: 0,
                    name: "Oguri Cap".into(),
                    place: 1,
                    is_player: true,
                    ..Default::default()
                }],
                player_index: Some(0),
                built_at_ms: 1234,
                ..Default::default()
            });
        }
        WINDOW_OPEN.store(false, Ordering::Relaxed);
        SUPPRESSED_BY_HIDE.store(false, Ordering::Relaxed);
        MANUAL_OPEN.store(false, Ordering::Relaxed);
        RESULT_PANEL_ACTIVE.store(false, Ordering::Relaxed);
        RESULT_BUTTON_PTR.store(0, Ordering::Relaxed);
        RESULT_LAST_SEEN_MS.store(0, Ordering::Relaxed);
        PENDING.store(true, Ordering::Relaxed);
    }

    #[test]
    fn hide_while_results_on_screen_hides_window_but_preserves_data_and_restores_on_unhide() {
        let _lock = lock_test();
        let _guard = HideRestoreGuard;
        reset_state_for_test();
        crate::overlay::set_all_ingame_ui_hidden(false);

        seed_pending_summary("Kyoto");
        let btn_ptr = 0x1000usize;
        let t0 = now_ms();
        reveal_with_button(btn_ptr, t0, false);

        // Visible initially while hide is OFF.
        assert!(window_open());
        assert_eq!(current().as_ref().map(|s| s.track.as_str()), Some("Kyoto"));

        // Case 1: Turn hide ON while after-race results are ALREADY on screen.
        crate::overlay::set_all_ingame_ui_hidden(true);
        assert!(!window_open(), "after-race summary must hide immediately when in-game UI is hidden");
        assert!(
            !WINDOW_OPEN.load(Ordering::Relaxed),
            "hiding in-game UI must close WINDOW_OPEN immediately"
        );
        assert!(
            SUPPRESSED_BY_HIDE.load(Ordering::Relaxed),
            "live result panel summary must be marked suppressed so unhiding restores it"
        );
        assert_eq!(
            current().as_ref().map(|s| s.track.as_str()),
            Some("Kyoto"),
            "hiding UI must not wipe race summary data"
        );

        // Result button keeps ticking while still on the result panel.
        observe_active_result_button(btn_ptr, now_ms(), true);

        // Case 2: Turn hide back OFF while results are STILL on screen -> restores cleanly!
        crate::overlay::set_all_ingame_ui_hidden(false);
        assert!(
            window_open(),
            "after-race summary must reappear when unhidden while still on the result screen"
        );
    }

    #[test]
    fn race_finishes_while_hidden_and_bot_advances_does_not_flash_stale_summary() {
        let _lock = lock_test();
        let _guard = HideRestoreGuard;
        reset_state_for_test();

        // Hide is ON before the race finishes.
        seed_pending_summary("Hanshin");
        let result_btn = 0x2000usize;
        let home_btn = 0x3000usize;
        reveal_with_button(result_btn, 10_000, true);

        // While hidden, reveal_with_button must NOT even flip WINDOW_OPEN to true, yet CURRENT stays populated.
        assert!(!WINDOW_OPEN.load(Ordering::Relaxed));
        assert!(SUPPRESSED_BY_HIDE.load(Ordering::Relaxed));
        assert!(!window_open_with_hidden(true));
        assert!(current().is_some());

        // Result button ticks briefly while bot reads the results and clicks Next.
        observe_active_result_button(result_btn, 10_200, true);
        observe_active_result_button(home_btn, 10_400, true);
        // Still inside grace window -> suppressed state still live.
        assert!(SUPPRESSED_BY_HIDE.load(Ordering::Relaxed));

        // Bot advances past results; other buttons tick past RESULT_LEAVE_GRACE_MS while hidden.
        observe_active_result_button(home_btn, 10_200 + RESULT_LEAVE_GRACE_MS + 100, true);
        assert!(!RESULT_PANEL_ACTIVE.load(Ordering::Relaxed));
        assert!(
            !WINDOW_OPEN.load(Ordering::Relaxed) && !SUPPRESSED_BY_HIDE.load(Ordering::Relaxed),
            "auto-revealed summary must dismiss once game leaves result panel while hidden"
        );

        // 5 turns later, user turns hide back OFF -> must NOT flash the stale old summary!
        on_unhide_at(10_200 + RESULT_LEAVE_GRACE_MS + 5_000);
        assert!(!window_open_with_hidden(false));
        // Yet CURRENT is still intact if the user later clicks "Show last race" in the menu.
        assert_eq!(current().as_ref().map(|s| s.track.as_str()), Some("Hanshin"));
    }

    #[test]
    fn race_finishes_while_hidden_and_stays_on_results_shows_on_unhide() {
        let _lock = lock_test();
        let _guard = HideRestoreGuard;
        reset_state_for_test();

        seed_pending_summary("Tokyo");
        let result_btn = 0x4000usize;
        reveal_with_button(result_btn, 20_000, true);
        assert!(!WINDOW_OPEN.load(Ordering::Relaxed));
        assert!(!window_open_with_hidden(true));

        // Still on the result screen (result button keeps ticking every frame).
        observe_active_result_button(result_btn, 20_500, true);
        observe_active_result_button(result_btn, 21_500, true);
        observe_active_result_button(result_btn, 22_000, true);

        // User turns hide OFF while still on the result panel -> summary appears immediately.
        on_unhide_at(22_200);
        assert!(window_open_with_hidden(false));
    }

    #[test]
    fn unhide_after_cutscene_without_buttons_dismisses_stale_result() {
        let _lock = lock_test();
        let _guard = HideRestoreGuard;
        reset_state_for_test();

        seed_pending_summary("Nakayama");
        let result_btn = 0x5000usize;
        reveal_with_button(result_btn, 30_000, true);

        // Result button stopped ticking (e.g. entered cutscene/loading with no other buttons).
        on_unhide_at(30_000 + RESULT_LEAVE_GRACE_MS + 500);
        assert!(!RESULT_PANEL_ACTIVE.load(Ordering::Relaxed));
        assert!(
            !window_open_with_hidden(false),
            "unhiding after result panel has gone stale must not flash old summary"
        );
    }

    #[test]
    fn hide_while_viewing_then_bot_advances_does_not_reopen_later() {
        let _lock = lock_test();
        let _guard = HideRestoreGuard;
        reset_state_for_test();

        // User was viewing results with hide OFF.
        seed_pending_summary("Chukyo");
        let result_btn = 0x6000usize;
        let training_btn = 0x7000usize;
        reveal_with_button(result_btn, 40_000, false);
        assert!(window_open_with_hidden(false));

        // User turns hide ON while on results, then bot advances past results.
        on_hide_ingame_ui();
        assert!(!window_open_with_hidden(true));
        observe_active_result_button(training_btn, 40_000 + RESULT_LEAVE_GRACE_MS + 200, true);

        // Turning hide OFF later must not reopen the dismissed result window.
        on_unhide_at(40_000 + RESULT_LEAVE_GRACE_MS + 500);
        assert!(!window_open_with_hidden(false));
    }

    #[test]
    fn manually_closed_summary_is_not_resurrected_by_hide_then_unhide() {
        let _lock = lock_test();
        let _guard = HideRestoreGuard;
        reset_state_for_test();

        seed_pending_summary("Niigata");
        let result_btn = 0x8000usize;
        reveal_with_button(result_btn, 50_000, false);
        assert!(window_open_with_hidden(false));

        // User explicitly clicks the close button on Race summary.
        set_window_open(false);
        assert!(!window_open_with_hidden(false));

        // Hiding and unhiding while still on the result panel must NOT reopen it.
        on_hide_ingame_ui();
        observe_active_result_button(result_btn, 50_200, true);
        on_unhide_at(50_300);
        assert!(!window_open_with_hidden(false));
    }

    #[test]
    fn new_race_clears_stale_open_window_and_manual_open_respects_hide() {
        let _lock = lock_test();
        let _guard = HideRestoreGuard;
        reset_state_for_test();

        seed_pending_summary("Sapporo");
        set_window_open(true);
        assert!(window_open_with_hidden(false));
        assert!(!window_open_with_hidden(true));

        // Starting a new race clears WINDOW_OPEN so stale summary cannot linger.
        on_new_race();
        assert!(!window_open_with_hidden(false));
        assert!(!pending());
    }
}
