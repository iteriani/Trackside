//! Native in-process Sweepy Career Autoplay for Trackside (Grand Masters & Grand Live).
//!
//! Drives the game's live `Gallop.ButtonCommon` instances directly on the Unity main thread
//! (observed via `skip::result::on_button_update`, paced and dispatched from `ui_tempo::update_hook`
//! under `seh::guard_void`). Never moves the OS mouse cursor, never uses OCR, and strictly ignores
//! Steam's right-hand sidebar (`RightUIRoot` / `RightDialogBaseRoot` / `SteamBigRoot`).
//!
//! Safety rails:
//!   - Always starts **OFF** at boot (never clicks unexpectedly on launch).
//!   - Global **F8** toggle hotkey + HUD & menu buttons.
//!   - Automatically pauses on Finish, Skill Buy, Skill Evolution, Minigame, Alarm Clock warning,
//!     Continue/Retry dialogs, Skill Learning screen, Retire confirmation, Error dialogs, or
//!     unrecognized/stuck screens (logging every play-pane live button path for diagnostics).
//!   - Dry-run mode logs exact matched buttons without clicking.
//!   - Suppressed automatically when Streamer Mode is active.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::il2cpp;
use crate::pruner::bridge::{invoke0, plain_string, unbox_i64};
use crate::sweepy::{get_config, AdviceAction, AdviceSnap};
use crate::tools::now_ms;

// ── Public state & controls ──────────────────────────────────────────────────

static ENABLED: AtomicBool = AtomicBool::new(false);
static F8_WAS_DOWN: AtomicBool = AtomicBool::new(false);

static ADVICE_GEN: AtomicU64 = AtomicU64::new(0);
static STATE_GEN: AtomicU64 = AtomicU64::new(0);

static LAST_ACTION_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PROGRESS_MS: AtomicU64 = AtomicU64::new(0);
static RACE_SKIP_SEEN_MS: AtomicU64 = AtomicU64::new(0);
static LAST_DIALOG_SEEN_MS: AtomicU64 = AtomicU64::new(0);
static LAST_WISDOM_FLASH_MS: AtomicU64 = AtomicU64::new(0);
static LAST_WISDOM_ABSORB_MS: AtomicU64 = AtomicU64::new(0);

const SETTLE_MS: u64 = 250;
const DIALOG_CLOSE_SETTLE_MS: u64 = 850;
const WISDOM_ABSORB_COOLDOWN_MS: u64 = 4_500;
const LEARN_AFTER_MS: u64 = 5_000;
const STUCK_PAUSE_MS: u64 = 16_000;
const BTN_FRESH_MS: u64 = 600;

#[derive(Debug, Clone)]
struct PendingAdvice {
    gen: u64,
    state_gen_at_receipt: u64,
    turn: i64,
    scenario_id: i64,
    running_style: i64,
    advice: AdviceSnap,
}

#[derive(Debug, Clone)]
struct LiveBtn {
    ptr: usize,
    name: String,
    path: String,
    last_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SkillBuyPhase {
    OpenShop,
    WaitShopAndApply,
    WaitApplyDone,
    ClickDecide,
    ConfirmPopup,
    LeaveShop,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FinishPhase {
    TerminalSkills(SkillBuyPhase),
    ClickFinishScreens,
    StartNextCareer,
    WaitRestartDone,
}

#[derive(Debug, Clone, Default)]
enum LoopTask {
    #[default]
    None,
    BuyRamonuSkills {
        phase: SkillBuyPhase,
        target_count: usize,
        max_sp: i32,
        distance: String,
        applied_count: usize,
        wait_ticks: u32,
    },
    FinishAndLoop {
        phase: FinishPhase,
        terminal_skill_mode: String,
        applied_count: usize,
        wait_ticks: u32,
    },
    RetireAndRestart {
        launched: bool,
        reason: String,
    },
}

static AUTO_LOOP_RUNS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[derive(Debug, Default)]
struct DriverState {
    pending: Option<PendingAdvice>,
    status: String,
    last_state_gen_seen: u64,
    selected_race_pid: i64,
    selected_race_gen: u64,
    race_scroll_gen: u64,
    race_scroll_step: u8,
    style_changed_gen: u64,
    steps_on_state_gen: u32,
    /// True while driving a Grand Masters scenario race (Growth Race / WBC / SWBC / GM Final)
    /// so the Result-screen safety net always hands over to the player if we don't finish 1st.
    in_venus_race: bool,
    /// Optional multi-screen side task (T31 Ramonu skill buy, Terminal finish + loop, or Brick retire).
    loop_task: LoopTask,
    /// Cached Transform paths for every `ButtonCommon` seen recently (keyed by pointer).
    path_cache: HashMap<usize, (String, String)>,
    /// Live play-pane buttons seen in the last `BTN_FRESH_MS` (excludes Steam's RightUIRoot!).
    live_buttons: HashMap<usize, LiveBtn>,
    /// Diagnostic log dedup when stuck on an unrecognized screen.
    learned_paths: HashSet<String>,
}

fn driver() -> &'static Mutex<DriverState> {
    static ST: OnceLock<Mutex<DriverState>> = OnceLock::new();
    ST.get_or_init(|| Mutex::new(DriverState::default()))
}

fn alog(msg: &str) {
    crate::tools::log(&format!("[sweepy-auto] {msg}"));
}

fn set_status(s: impl Into<String>) {
    if let Ok(mut g) = driver().lock() {
        g.status = s.into();
    }
}

pub fn is_enabled() -> bool {
    if crate::settings::streamer_mode() {
        return false;
    }
    ENABLED.load(Ordering::Relaxed)
}

pub fn status() -> String {
    driver().lock().map(|g| g.status.clone()).unwrap_or_default()
}

pub fn auto_loop_runs_completed() -> u32 {
    AUTO_LOOP_RUNS.load(Ordering::Relaxed)
}

pub fn reset_auto_loop_runs() {
    AUTO_LOOP_RUNS.store(0, Ordering::Relaxed);
}

pub fn has_active_loop_task() -> bool {
    driver()
        .lock()
        .map(|g| !matches!(g.loop_task, LoopTask::None))
        .unwrap_or(false)
}

pub fn start_ramonu_skill_buy(target_count: usize, max_sp: i32, distance: String) {
    LAST_PROGRESS_MS.store(now_ms(), Ordering::Relaxed);
    if let Ok(mut g) = driver().lock() {
        g.loop_task = LoopTask::BuyRamonuSkills {
            phase: SkillBuyPhase::OpenShop,
            target_count,
            max_sp,
            distance,
            applied_count: 0,
            wait_ticks: 0,
        };
        g.status = format!("Auto-buying up to {target_count} Ramonu skills...");
    }
}

pub fn start_finish_and_loop(terminal_skill_mode: String) {
    LAST_PROGRESS_MS.store(now_ms(), Ordering::Relaxed);
    let init_phase = if terminal_skill_mode == "skip" {
        FinishPhase::ClickFinishScreens
    } else {
        FinishPhase::TerminalSkills(SkillBuyPhase::OpenShop)
    };
    if let Ok(mut g) = driver().lock() {
        g.loop_task = LoopTask::FinishAndLoop {
            phase: init_phase,
            terminal_skill_mode,
            applied_count: 0,
            wait_ticks: 0,
        };
        g.status = "Auto-loop: finishing career...".into();
    }
}

pub fn start_retire_and_restart(reason: &str) {
    LAST_PROGRESS_MS.store(now_ms(), Ordering::Relaxed);
    if let Ok(mut g) = driver().lock() {
        g.loop_task = LoopTask::RetireAndRestart {
            launched: false,
            reason: reason.to_string(),
        };
        g.status = format!("Auto-loop retiring brick ({reason})...");
    }
}

pub fn set_enabled(on: bool, reason: &str) {
    if on && crate::settings::streamer_mode() {
        set_status("Blocked by Streamer Mode");
        return;
    }
    let prev = ENABLED.swap(on, Ordering::SeqCst);
    let now = now_ms();
    if on {
        LAST_PROGRESS_MS.store(now, Ordering::Relaxed);
        LAST_ACTION_MS.store(0, Ordering::Relaxed);
        RACE_SKIP_SEEN_MS.store(0, Ordering::Relaxed);
        if let Ok(mut g) = driver().lock() {
            g.steps_on_state_gen = 0;
            g.selected_race_pid = 0;
            g.selected_race_gen = 0;
            g.race_scroll_gen = 0;
            g.race_scroll_step = 0;
            g.style_changed_gen = 0;
            g.path_cache.clear();
            g.live_buttons.clear();
            g.learned_paths.clear();
            g.status = if get_config().autoplay_dry_run {
                "Dry-run active (logs only)".into()
            } else {
                "Active — waiting for screen".into()
            };
        }
        if !prev {
            alog(&format!("ENABLED ({reason})"));
        }
    } else {
        if let Ok(mut g) = driver().lock() {
            g.loop_task = LoopTask::None;
            g.path_cache.clear();
            g.live_buttons.clear();
            g.learned_paths.clear();
            g.status = if reason.is_empty() {
                "Off".into()
            } else {
                format!("Paused: {reason}")
            };
        }
        if prev {
            alog(&format!("DISABLED ({reason})"));
        }
    }
}

pub fn toggle(reason: &str) {
    set_enabled(!ENABLED.load(Ordering::Relaxed), reason);
}

pub fn notify_advice(advice: AdviceSnap, turn: i64, scenario_id: i64, running_style: i64) {
    let gen = ADVICE_GEN.fetch_add(1, Ordering::SeqCst) + 1;
    let sg = STATE_GEN.load(Ordering::Relaxed);
    let now = now_ms();
    LAST_PROGRESS_MS.store(now, Ordering::Relaxed);
    if let Ok(mut g) = driver().lock() {
        match &advice.action {
            AdviceAction::VenusRace { .. } => g.in_venus_race = true,
            AdviceAction::Training { .. }
            | AdviceAction::Rest { .. }
            | AdviceAction::Outing { .. }
            | AdviceAction::Infirmary
            | AdviceAction::Wisdom
            | AdviceAction::Race { .. } => g.in_venus_race = false,
            _ => {}
        }
        g.pending = Some(PendingAdvice {
            gen,
            state_gen_at_receipt: sg,
            turn,
            scenario_id,
            running_style,
            advice,
        });
        g.steps_on_state_gen = 0;
        g.learned_paths.clear();
    }
}

pub fn notify_state_advanced() {
    let sg = STATE_GEN.fetch_add(1, Ordering::SeqCst) + 1;
    let now = now_ms();
    LAST_PROGRESS_MS.store(now, Ordering::Relaxed);
    if let Ok(mut g) = driver().lock() {
        g.last_state_gen_seen = sg;
        g.steps_on_state_gen = 0;
        g.selected_race_pid = 0;
        g.race_scroll_gen = 0;
        g.race_scroll_step = 0;
        g.path_cache.clear();
        g.live_buttons.clear();
        g.learned_paths.clear();
    }
}

/// Pure decision helper: does this action require an automatic safety pause?
pub(crate) fn manual_pause_reason(action: &AdviceAction) -> Option<String> {
    match action {
        AdviceAction::ManualPause { reason } => Some(reason.clone()),
        AdviceAction::RacePrediction {
            predicted_rank,
            clock_limit,
            alarm_clock: true,
        } => Some(format!(
            "Alarm Clock needed! Predicted P{predicted_rank} (goal <= P{clock_limit})"
        )),
        _ => None,
    }
}

/// Filter out Steam's right-hand sidebar (Jukebox, Log, SteamBandMenu, Event Reward helper).
pub(crate) fn is_right_sidebar_path(path: &str) -> bool {
    path.contains("RightUIRoot")
        || path.contains("RightDialogBaseRoot")
        || path.contains("RightDialogCanvas")
        || path.contains("SteamBigRoot")
        || path.contains("SteamBandMenu")
        || path.contains("JukeBoxRoot")
        || path.contains("SingleModeLogDialog")
        || path.contains("DialogSingleModeStoryChoiceReward")
}

/// Normalize a race name for catalog / text matching: lowercase, unify curly/straight
/// apostrophes, collapse internal whitespace, and trim.
pub(crate) fn normalize_race_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        let mapped = match ch {
            '\u{2019}' | '\u{2018}' | '\u{02BC}' | '\u{FF07}' | '`' => '\'',
            c if c.is_whitespace() => ' ',
            c => c,
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in mapped.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RaceMatchKind {
    ExactProgramId,
    CatalogNameAlias,
    DescendantText,
}

/// Match a target voluntary race against visible `DialogSingleModeRaceListItem` entries with strict
/// priority:
///   1. Exact `item_pid == Some(program_id)`
///   2. Catalog name match (`cat.races.get(&pid).name` normalized == target normalized name) —
///      handles rotating-venue JBC races (e.g. JBC Classic `1026` vs `1112`/`1115`/`1118`/`1132`)
///   3. Descendant `TextCommon` substring fallback
pub(crate) fn match_race_list_item<F>(
    program_id: i64,
    race_name: &str,
    item_pids: &[Option<i64>],
    mut get_descendant_text: F,
    cat: &crate::sweepy::catalog::SweepyCatalog,
) -> Option<(usize, i64, String, RaceMatchKind)>
where
    F: FnMut(usize) -> String,
{
    let resolved_name = if !race_name.trim().is_empty() {
        race_name.trim()
    } else if program_id > 0 {
        cat.races
            .get(&program_id)
            .map(|r| r.name.as_str())
            .unwrap_or("")
    } else {
        ""
    };
    let needle_norm = normalize_race_name(resolved_name);

    // Priority 1: exact program_id match
    if program_id > 0 {
        for (idx, &item_pid) in item_pids.iter().enumerate() {
            if item_pid == Some(program_id) {
                let lbl = if !resolved_name.is_empty() {
                    resolved_name.to_string()
                } else {
                    format!("#{program_id}")
                };
                return Some((idx, program_id, lbl, RaceMatchKind::ExactProgramId));
            }
        }
    }

    // Priority 2: catalog name match (handles rotating-venue races like JBC Classic/Sprint/Ladies')
    if !needle_norm.is_empty() {
        for (idx, &item_pid) in item_pids.iter().enumerate() {
            if let Some(pid) = item_pid {
                if let Some(info) = cat.races.get(&pid) {
                    if normalize_race_name(&info.name) == needle_norm {
                        return Some((idx, pid, info.name.clone(), RaceMatchKind::CatalogNameAlias));
                    }
                }
            }
        }
    }

    // Priority 3: descendant TextCommon fallback
    if !needle_norm.is_empty() {
        for (idx, &item_pid) in item_pids.iter().enumerate() {
            let txt = get_descendant_text(idx);
            if normalize_race_name(&txt).contains(&needle_norm) {
                let lbl = if !resolved_name.is_empty() {
                    resolved_name.to_string()
                } else {
                    format!("#{}", item_pid.unwrap_or(program_id))
                };
                return Some((
                    idx,
                    item_pid.unwrap_or(program_id),
                    lbl,
                    RaceMatchKind::DescendantText,
                ));
            }
        }
    }

    None
}

// ── Per-button live observer (main thread, from skip::result::on_button_update) ──

/// Called from `Gallop.ButtonCommon.Update`. Costs a single atomic load when autoplay is OFF.
pub fn on_button_update(btn: *mut c_void) {
    if !ENABLED.load(Ordering::Relaxed) || btn.is_null() || crate::hooks::in_heaven() {
        return;
    }
    if crate::settings::streamer_mode() {
        return;
    }
    let key = btn as usize;
    let now = now_ms();

    // Fast path: reuse cached (name, path) for the current screen (cleared on every server
    // response / screen transition). NEVER trust `ui_input::button_name()` here because its
    // global NAME_CACHE can hold stale names for GC-recycled ButtonCommon pointers after a race
    // (which caused `HolidayButton` to masquerade as `TrainingButton`!). Always derive `name`
    // directly from the live Transform path leaf!
    let cached = driver()
        .lock()
        .ok()
        .and_then(|g| g.path_cache.get(&key).cloned());
    let (name, path) = match cached {
        Some(pair) => pair,
        None => {
            let p = unsafe { bridge::object_path(btn) };
            if p.is_empty() {
                return;
            }
            let n = p.rsplit('/').next().unwrap_or("").to_string();
            if n.is_empty() {
                return;
            }
            if let Ok(mut g) = driver().lock() {
                if g.path_cache.len() > 512 {
                    g.path_cache.clear();
                }
                g.path_cache.insert(key, (n.clone(), p.clone()));
            }
            (n, p)
        }
    };

    // Never track or click buttons inside Steam's right-hand sidebar!
    if is_right_sidebar_path(&path) {
        return;
    }

    // Fast path: in-race live Skip button (`Btn_skip` on Landscape Steam, or non-paddock `RaceSkipButton`).
    // IMPORTANT: Do NOT return early for Paddock's `RaceSkipButton` ("View Results") — it must be
    // recorded in `live_buttons` so `drive_paddock_if_present` can click View Results instead of Start Race!
    let is_live_race_skip = name == "Btn_skip"
        || (name.contains("RaceSkipButton") && !path.to_ascii_lowercase().contains("paddock"));
    if is_live_race_skip {
        let should_skip_race = driver()
            .lock()
            .ok()
            .and_then(|g| {
                g.pending.as_ref().map(|p| {
                    matches!(
                        p.advice.action,
                        AdviceAction::RacePrediction {
                            alarm_clock: false,
                            ..
                        } | AdviceAction::Race { .. }
                            | AdviceAction::VenusRace { .. }
                    )
                })
            })
            .unwrap_or(false);
        if should_skip_race {
            let first = RACE_SKIP_SEEN_MS.load(Ordering::Relaxed);
            if first == 0 {
                RACE_SKIP_SEEN_MS.store(now, Ordering::Relaxed);
            } else if now >= first + SETTLE_MS
                && now >= LAST_ACTION_MS.load(Ordering::Relaxed) + 900
            {
                if click_button_or_dry(btn, &format!("Live Race Skip [{name}]")) {
                    LAST_ACTION_MS.store(now, Ordering::Relaxed);
                    LAST_PROGRESS_MS.store(now, Ordering::Relaxed);
                    RACE_SKIP_SEEN_MS.store(0, Ordering::Relaxed);
                    set_status("Skipped live race (>>|)");
                }
            }
        }
    }

    let overdue = now >= LAST_PROGRESS_MS.load(Ordering::Relaxed) + LEARN_AFTER_MS;
    if let Ok(mut g) = driver().lock() {
        if g.live_buttons.len() > 256 {
            g.live_buttons.retain(|_, b| now.saturating_sub(b.last_ms) <= BTN_FRESH_MS);
        }
        g.live_buttons.insert(
            key,
            LiveBtn {
                ptr: key,
                name,
                path: path.clone(),
                last_ms: now,
            },
        );
        if overdue && g.learned_paths.len() < 48 && g.learned_paths.insert(path.clone()) {
            alog(&format!("[stuck-probe] play button: {path}"));
        }
    }
}

// ── Main-thread driver pump (called from ui_tempo::update_hook under SEH guard) ──

fn poll_f8_hotkey() {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F8};
    let down = unsafe { (GetAsyncKeyState(VK_F8 as i32) as u16 & 0x8000) != 0 };
    let was = F8_WAS_DOWN.swap(down, Ordering::Relaxed);
    if down && !was {
        toggle("F8 hotkey");
    }
}

pub fn pump() {
    poll_f8_hotkey();

    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    if crate::settings::streamer_mode() {
        set_enabled(false, "Streamer Mode enabled");
        return;
    }
    if !il2cpp::ready() || crate::hooks::in_heaven() || crate::ui_input::BUSY.load(Ordering::Relaxed) {
        return;
    }

    let now = now_ms();
    let cfg = get_config();
    let delay_ms = cfg.autoplay_delay_ms.clamp(250, 3000);
    if now < LAST_ACTION_MS.load(Ordering::Relaxed) + delay_ms {
        return;
    }

    let (pending, live_btns, in_venus_race, active_loop_task) = match driver().lock() {
        Ok(mut g) => {
            g.live_buttons
                .retain(|_, b| now.saturating_sub(b.last_ms) <= BTN_FRESH_MS);
            let btns: Vec<LiveBtn> = g.live_buttons.values().cloned().collect();
            (g.pending.clone(), btns, g.in_venus_race, g.loop_task.clone())
        }
        Err(_) => return,
    };

    // 0a) Auto-Loop trigger when `Gallop.SingleModeConfirmCompleteViewController` appears at end of T78
    //     (BEFORE `single_mode_finish_common` arrives, so High-Roll Ace guard pauses BEFORE skills/finish!)
    if matches!(active_loop_task, LoopTask::None)
        && cfg.auto_loop_careers
        && unsafe { bridge::first_of_class("Gallop.SingleModeConfirmCompleteViewController").is_some() }
    {
        if let Some(st) = crate::sweepy::latest_state_for_guard() {
            if let Some(reason) = crate::sweepy::is_high_roll_ace_guard(&st, &cfg) {
                set_enabled(false, &reason);
                crate::sweepy::push_log(reason);
                return;
            }
        }
        start_finish_and_loop(cfg.terminal_skill_mode.clone());
        crate::sweepy::push_log(format!(
            "End-of-career ConfirmComplete detected — starting Auto-Loop (terminal skills: {})",
            cfg.terminal_skill_mode
        ));
        return;
    }

    // 0) Active Auto-Loop / Ramonu Skill-Buy multi-screen side task (runs even across Home/Wizard!)
    if !matches!(active_loop_task, LoopTask::None) {
        let allow_skill = matches!(
            active_loop_task,
            LoopTask::BuyRamonuSkills { .. }
                | LoopTask::FinishAndLoop {
                    phase: FinishPhase::TerminalSkills(_),
                    ..
                }
        );
        let allow_retire = matches!(active_loop_task, LoopTask::RetireAndRestart { .. });
        if let Some(danger) = check_danger_screens_scoped(
            &live_btns,
            pending.as_ref(),
            in_venus_race,
            allow_skill,
            allow_retire,
        ) {
            set_enabled(false, &danger);
            return;
        }
        let mut next_task = active_loop_task;
        let acted = unsafe { step_loop_task(&mut next_task, &live_btns) };
        if let Ok(mut g) = driver().lock() {
            if ENABLED.load(Ordering::Relaxed) {
                g.loop_task = next_task;
            }
        }
        if acted {
            LAST_ACTION_MS.store(now, Ordering::Relaxed);
            LAST_PROGRESS_MS.store(now, Ordering::Relaxed);
        }
        return;
    }

    let Some(pend) = pending else {
        set_status("Active — waiting for Sweepy");
        return;
    };

    // 1) Immediate safety pause checks on the advice itself
    if let Some(reason) = manual_pause_reason(&pend.advice.action) {
        set_enabled(false, &reason);
        return;
    }
    if matches!(pend.advice.action, AdviceAction::None | AdviceAction::Searching) {
        set_status("Waiting for Sweepy decision...");
        return;
    }

    // 2) Stuck watchdog — pause cleanly and leave `[stuck-probe]` button paths in the log
    let idle_ms = now.saturating_sub(LAST_PROGRESS_MS.load(Ordering::Relaxed));
    if idle_ms >= STUCK_PAUSE_MS {
        let diag = unsafe {
            let show_dlg = bridge::is_show_dialog();
            let vflash = bridge::has_venus_flash_playing();
            let ff = bridge::forefront_dialog_transform()
                .map(|tf| bridge::object_path(tf))
                .unwrap_or_default();
            let train_en = bridge::first_of_class("Gallop.SingleModeMainViewTrainingFooter")
                .and_then(|f| {
                    let fk = il2cpp::object_class(f as il2cpp::Object);
                    il2cpp::field_offset(fk, "_onClickEnable")
                        .map(|o| *((f as usize + o) as *const u8) != 0)
                });
            format!("is_show_dialog={show_dlg} vflash={vflash} forefront='{ff}' train_onClickEnable={train_en:?}")
        };
        alog(&format!(
            "Stuck for {idle_ms}ms on '{}' — pausing cleanly ({} live play-pane buttons; {diag})",
            pend.advice.headline,
            live_btns.len()
        ));
        set_enabled(false, "Stuck — check log / continue manually");
        return;
    }

    // 3) Live danger screen checks (error dialogs, alarm clock/continue, skill learning, retire)
    if let Some(danger) = check_danger_screens(&live_btns, &pend, in_venus_race) {
        set_enabled(false, &danger);
        return;
    }

    // 4) Execute one paced UI step toward `pend.advice.action`
    let acted = unsafe { execute_one_step(&pend, &live_btns) };
    if acted {
        LAST_ACTION_MS.store(now, Ordering::Relaxed);
        if let Ok(mut g) = driver().lock() {
            g.steps_on_state_gen = g.steps_on_state_gen.saturating_add(1);
            if g.steps_on_state_gen == 1 {
                LAST_PROGRESS_MS.store(now, Ordering::Relaxed);
            }
        }
    }
}

/// Pure decision helper for the Race Result screen's `ContinueButton` (Alarm Clock / Try Again).
/// Returns a pause reason whenever autoplay must hand over to the player instead of clicking Next.
pub(crate) fn race_continue_pause_reason(
    has_continue_btn: bool,
    has_next_btn: bool,
    place: i32,
    continues_available: i32,
    action: &AdviceAction,
    in_venus_race: bool,
) -> Option<String> {
    if !has_continue_btn || continues_available == 0 {
        return None;
    }
    // If we won 1st place, `ContinueButton` is just a special result-advance button (never retry).
    if place == 1 {
        return None;
    }
    let is_gm_race = in_venus_race || matches!(action, AdviceAction::VenusRace { .. });
    if is_gm_race && place != 1 {
        let p_txt = if place > 1 { format!("P{place}") } else { "non-1st".into() };
        return Some(format!(
            "GM Race {p_txt} — Alarm Clock available (click Try Again / Next manually, F8 to resume)"
        ));
    }
    let failed_goal = match action {
        AdviceAction::RacePrediction {
            clock_limit,
            alarm_clock,
            ..
        } => *alarm_clock || (place > 1 && *clock_limit > 0 && place > *clock_limit),
        AdviceAction::Race {
            mandatory: true,
            clock_limit,
            ..
        } => place > 1 && *clock_limit > 0 && (place as i64) > *clock_limit,
        _ => false,
    };
    if failed_goal || !has_next_btn {
        let p_txt = if place > 1 { format!("P{place}") } else { "loss".into() };
        return Some(format!(
            "Race {p_txt} — Alarm Clock / Continue available (decide manually, F8 to resume)"
        ));
    }
    None
}

fn check_danger_screens(
    live_btns: &[LiveBtn],
    pend: &PendingAdvice,
    in_venus_race: bool,
) -> Option<String> {
    check_danger_screens_scoped(live_btns, Some(pend), in_venus_race, false, false)
}

fn check_danger_screens_scoped(
    live_btns: &[LiveBtn],
    pend: Option<&PendingAdvice>,
    in_venus_race: bool,
    allow_skill_screen: bool,
    allow_retire_dialog: bool,
) -> Option<String> {
    // 1) Check live play-pane button paths for critical modals/screens
    let mut has_continue_btn = false;
    let mut has_next_btn = false;
    for b in live_btns {
        let pl = b.path.to_ascii_lowercase();
        if pl.contains("routecontinue")
            || pl.contains("racecontinue")
            || pl.contains("scenariofree_racecontinue")
        {
            return Some("Alarm Clock / Continue dialog — decide manually".into());
        }
        if b.name == "ContinueButton" {
            has_continue_btn = true;
        }
        if b.name == "NextButton" || b.name == "SingleModeNextButton" {
            has_next_btn = true;
        }
        if !allow_skill_screen
            && (pl.contains("singlemodeskilllearningview") || pl.contains("skilllearningview"))
        {
            return Some("Skill Learning screen open".into());
        }
        if !allow_retire_dialog
            && (pl.contains("dialogsinglemodedeleteconfirm") || pl.contains("dialogdecideretire"))
        {
            return Some("Retire confirmation dialog open".into());
        }
        if pl.contains("dialogerror") || pl.contains("errordialog") {
            return Some("Game error dialog open".into());
        }
    }
    // 1b) Result-screen Alarm Clock ("Try Again" = `ContinueButton`) hand-off for GM races & failed goals
    if has_continue_btn {
        if let Some(p) = pend {
            #[cfg(feature = "raceread")]
            let (place, continues) = (
                crate::race::player_finish_order(),
                crate::race::continues_available(),
            );
            #[cfg(not(feature = "raceread"))]
            let (place, continues) = (0, -1);
            if let Some(reason) = race_continue_pause_reason(
                has_continue_btn,
                has_next_btn,
                place,
                continues,
                &p.advice.action,
                in_venus_race,
            ) {
                return Some(reason);
            }
        }
    }
    // 2) Also check DialogManager.get_IsShowErrorDialog() & Continue MonoBehaviours
    unsafe { bridge::check_danger_screens_scoped(allow_skill_screen, allow_retire_dialog) }
}

/// Pure safety filter for post-T78 finish-screen buttons: strictly rejects ANY Carat/Jewel,
/// Spark Reroll, Continue/Clock, Shop, Transfer/Delete, or Cancel/Back button!
pub(crate) fn is_safe_finish_button_path(name: &str, path: &str) -> bool {
    let nl = name.to_ascii_lowercase();
    let pl = path.to_ascii_lowercase();
    for forbidden in [
        "reroll",
        "changefactor",
        "factorreroll",
        "jewel",
        "carat",
        "shop",
        "purchase",
        "recovertp",
        "continue",
        "clock",
        "transfer",
        "delete",
        "retire",
        "cancel",
        "left",
        "back",
        "skill",
        "menu",
        "option",
        "help",
        "detail",
        "info",
    ] {
        if nl.contains(forbidden) || pl.contains(forbidden) {
            return false;
        }
    }
    matches!(
        nl.as_str(),
        "nextbutton"
            | "singlemodenextbutton"
            | "completebutton"
            | "finishbutton"
            | "decidebutton"
            | "okbutton"
            | "closebutton"
            | "skipbutton"
            | "homebutton"
            | "returntohomebutton"
            | "gotohomebutton"
            | "buttonright"
            | "buttoncenter"
    ) || nl.contains("complete")
        || nl.contains("finish")
        || nl.contains("tohome")
        || nl.contains("returnhome")
        || nl.contains("nextbutton")
}

/// Execute one paced UI step of an active `LoopTask` (T31 Ramonu skill buy, Terminal finish + loop,
/// or Brick auto-retire + restart). Main thread only.
unsafe fn step_loop_task(task: &mut LoopTask, btns: &[LiveBtn]) -> bool {
    match task {
        LoopTask::None => false,

        LoopTask::BuyRamonuSkills {
            phase,
            target_count,
            max_sp,
            distance,
            applied_count,
            wait_ticks,
        } => {
            let done = step_skill_buy_subflow(
                phase,
                btns,
                false,
                *target_count,
                *max_sp,
                distance,
                "",
                applied_count,
                wait_ticks,
            );
            if done {
                let n = *applied_count;
                alog(&format!("Ramonu skill buy complete ({n} skill(s)) — resuming career"));
                crate::sweepy::push_log(format!(
                    "Ramonu auto-buy finished ({n} skill(s)) — resuming career"
                ));
                *task = LoopTask::None;
                set_status("Ramonu skills bought — resuming career");
            }
            true
        }

        LoopTask::FinishAndLoop {
            phase,
            terminal_skill_mode,
            applied_count,
            wait_ticks,
        } => {
            // Hard safety pause if Veteran box full / Transfer prompt appears!
            if btns.iter().any(|b| {
                let pl = b.path.to_ascii_lowercase();
                pl.contains("transfer") || pl.contains("boxfull") || pl.contains("trainedcharalimit")
            }) {
                set_enabled(false, "Veteran box full / transfer prompt — clean up manually");
                return false;
            }
            match phase {
                FinishPhase::TerminalSkills(sb_phase) => {
                    let done = step_skill_buy_subflow(
                        sb_phase,
                        btns,
                        true,
                        0,
                        0,
                        "",
                        terminal_skill_mode,
                        applied_count,
                        wait_ticks,
                    );
                    if done {
                        alog(&format!(
                            "Terminal skill buy complete ({} skill(s)) — proceeding to finish career",
                            *applied_count
                        ));
                        *phase = FinishPhase::ClickFinishScreens;
                        *wait_ticks = 0;
                    }
                    true
                }
                FinishPhase::ClickFinishScreens => {
                    // Check if we're back on Home (`Gallop.HomeTrainingButton` live)!
                    if bridge::first_of_class("Gallop.HomeTrainingButton").is_some() {
                        *phase = FinishPhase::StartNextCareer;
                        *wait_ticks = 0;
                        set_status("Auto-loop: back on Home — preparing next run");
                        return true;
                    }
                    // Dismiss any safe finish/evolution confirm dialog (never Carat/Reroll/TP!)
                    if let Some(b) = find_btn(btns, |b| {
                        let pl = b.path.to_ascii_lowercase();
                        !pl.contains("reroll")
                            && !pl.contains("changefactor")
                            && !pl.contains("jewel")
                            && !pl.contains("recovertp")
                            && !pl.contains("transfer")
                            && is_safe_finish_button_path(&b.name, &b.path)
                    }) {
                        if press_or_click_live(b, "Auto-Loop Finish Next") {
                            set_status(format!("Auto-loop finishing ({})", b.name));
                            *wait_ticks = 0;
                            return true;
                        }
                    }
                    // Fallback tap on Story/Result full-screen TouchSprite if present
                    if let Some(b) = find_btn(btns, |b| {
                        b.name == "TouchSprite"
                            && (b.path.contains("StoryView") || b.path.contains("Result"))
                    }) {
                        if click_live(b, "Auto-Loop Result Tap") {
                            *wait_ticks = 0;
                            return true;
                        }
                    }
                    *wait_ticks += 1;
                    if *wait_ticks % 20 == 10 {
                        let sample: Vec<String> =
                            btns.iter().take(8).map(|b| format!("{}@{}", b.name, b.path)).collect();
                        alog(&format!(
                            "[auto-loop-finish-probe] waiting ({} ticks); live btns={:?}",
                            *wait_ticks, sample
                        ));
                    }
                    if *wait_ticks >= 90 {
                        set_enabled(
                            false,
                            "Auto-loop finish screen unrecognized — check trackside-native.log [auto-loop-finish-probe]",
                        );
                    }
                    false
                }
                FinishPhase::StartNextCareer => {
                    let cfg = get_config();
                    let done_runs = AUTO_LOOP_RUNS.fetch_add(1, Ordering::Relaxed) + 1;
                    if cfg.auto_loop_max_runs > 0 && done_runs >= cfg.auto_loop_max_runs {
                        set_enabled(
                            false,
                            &format!("Auto-loop complete ({done_runs}/{} runs)", cfg.auto_loop_max_runs),
                        );
                        *task = LoopTask::None;
                        return false;
                    }
                    alog(&format!(
                        "Auto-loop launching Run #{done_runs} from Home (same parents & deck, waiting for AGY reflection)"
                    ));
                    crate::reset_run::request_start_from_home(true);
                    *phase = FinishPhase::WaitRestartDone;
                    *wait_ticks = 0;
                    set_status("Auto-loop: restarting next career (same parents)...");
                    true
                }
                FinishPhase::WaitRestartDone => {
                    if crate::reset_run::is_active() {
                        let st = crate::reset_run::last_status();
                        if !st.is_empty() {
                            set_status(format!("Auto-loop: {st}"));
                        }
                        LAST_PROGRESS_MS.store(now_ms(), Ordering::Relaxed);
                        return false;
                    }
                    let code = crate::reset_run::last_status_code();
                    if code == crate::reset_run::status::STARTED {
                        alog("Auto-loop: next career started — resuming turn autoplay!");
                        crate::sweepy::push_log(
                            "Auto-loop: next career started with same parents & deck!".into(),
                        );
                        *task = LoopTask::None;
                        set_status("Auto-loop: new career active");
                    } else {
                        let msg = crate::reset_run::last_status();
                        let reason = if msg.is_empty() {
                            format!("Auto-loop restart stopped (code {code})")
                        } else {
                            format!("Auto-loop stopped: {msg}")
                        };
                        set_enabled(false, &reason);
                        *task = LoopTask::None;
                    }
                    false
                }
            }
        }

        LoopTask::RetireAndRestart { launched, reason } => {
            if !*launched {
                let cfg = get_config();
                let done_runs = AUTO_LOOP_RUNS.load(Ordering::Relaxed);
                if cfg.auto_loop_max_runs > 0 && done_runs >= cfg.auto_loop_max_runs {
                    set_enabled(
                        false,
                        &format!("Auto-loop run cap reached ({done_runs}/{})", cfg.auto_loop_max_runs),
                    );
                    *task = LoopTask::None;
                    return false;
                }
                alog(&format!("Auto-loop retiring brick ({reason}) -> restarting with same parents"));
                crate::reset_run::request_retire_and_restart(true);
                *launched = true;
                set_status(format!("Auto-loop retiring brick ({reason})..."));
                return true;
            }
            if crate::reset_run::is_active() {
                let st = crate::reset_run::last_status();
                if !st.is_empty() {
                    set_status(format!("Auto-loop: {st}"));
                }
                LAST_PROGRESS_MS.store(now_ms(), Ordering::Relaxed);
                return false;
            }
            let code = crate::reset_run::last_status_code();
            if code == crate::reset_run::status::STARTED {
                AUTO_LOOP_RUNS.fetch_add(1, Ordering::Relaxed);
                alog("Auto-loop: brick retired & fresh career started!");
                crate::sweepy::push_log("Auto-loop: brick retired & fresh career started!".into());
                *task = LoopTask::None;
                set_status("Auto-loop: fresh career active");
            } else {
                let msg = crate::reset_run::last_status();
                let stop = if msg.is_empty() {
                    format!("Auto-retire stopped (code {code})")
                } else {
                    format!("Auto-retire stopped: {msg}")
                };
                set_enabled(false, &stop);
                *task = LoopTask::None;
            }
            false
        }
    }
}

/// Shared paced UI sub-machine for BOTH T31 Ramonu skill buy and End-of-Run terminal skill buy.
/// Returns `true` once we have exited the Skill Learning screen cleanly.
#[allow(clippy::too_many_arguments)]
unsafe fn step_skill_buy_subflow(
    phase: &mut SkillBuyPhase,
    btns: &[LiveBtn],
    is_terminal: bool,
    target_count: usize,
    max_sp: i32,
    ramonu_dist: &str,
    terminal_mode: &str,
    applied_count: &mut usize,
    wait_ticks: &mut u32,
) -> bool {
    match phase {
        SkillBuyPhase::OpenShop => {
            if crate::skill_buyer::on_learn_screen() {
                *phase = SkillBuyPhase::WaitShopAndApply;
                *wait_ticks = 0;
                return false;
            }
            if !is_terminal && leave_training_if_open(btns) {
                return false;
            }
            // Click the Skill button on Career Home (`SingleModeMainViewStablesPanel`) or ConfirmComplete
            if let Some(b) = find_btn(btns, |b| {
                let nl = b.name.to_ascii_lowercase();
                let pl = b.path.to_ascii_lowercase();
                nl.contains("skill")
                    && !nl.contains("race")
                    && (pl.contains("stablespanel")
                        || pl.contains("confirmcomplete")
                        || pl.contains("mainview")
                        || pl.contains("footer"))
            }) {
                if click_live(b, "Open Skill Learning Screen") {
                    set_status("Opening Skills screen...");
                    *phase = SkillBuyPhase::WaitShopAndApply;
                    *wait_ticks = 0;
                    return false;
                }
            }
            *wait_ticks += 1;
            if *wait_ticks >= 30 {
                alog("Could not find Skill button — skipping auto skill buy");
                return true;
            }
            false
        }

        SkillBuyPhase::WaitShopAndApply => {
            if !crate::skill_buyer::on_learn_screen() {
                *wait_ticks += 1;
                if *wait_ticks >= 35 {
                    alog("Skill Learning screen did not open — skipping auto skill buy");
                    return true;
                }
                return false;
            }
            let costs = crate::skill_buyer::offered_skill_costs();
            if costs.is_empty() && *wait_ticks < 8 {
                *wait_ticks += 1;
                return false;
            }
            let picks: Vec<i32> = if !is_terminal {
                let ui_style = crate::settings::skill_filter_style();
                let ramonu_style: String = if !ui_style.is_empty() {
                    ui_style
                } else {
                    let rs = driver()
                        .lock()
                        .ok()
                        .and_then(|g| g.pending.as_ref().map(|p| p.running_style))
                        .unwrap_or(0);
                    match rs {
                        1 => "front".into(),
                        2 => "pace".into(),
                        3 => "late".into(),
                        4 => "end".into(),
                        _ => String::new(),
                    }
                };
                crate::skill_advisor::pick_ramonu_skills(
                    &costs,
                    target_count,
                    max_sp,
                    ramonu_dist,
                    &ramonu_style,
                )
            } else {
                let cfg = get_config();
                let dist = crate::settings::skill_filter_distance();
                let style = crate::settings::skill_filter_style();
                let preset = crate::settings::skill_filter_preset();
                let extra: Vec<i32> = if terminal_mode == "parent_targets" {
                    cfg.parent_config.target_skills.iter().map(|&id| id as i32).collect()
                } else {
                    Vec::new()
                };
                crate::skill_advisor::recommend_for_terminal(&dist, &style, preset, &extra)
                    .map(|r| r.apply_ids())
                    .unwrap_or_default()
            };

            if picks.is_empty() {
                alog("Auto skill buy: 0 eligible skills to buy — leaving Skills screen");
                *applied_count = 0;
                *phase = SkillBuyPhase::LeaveShop;
                *wait_ticks = 0;
                return false;
            }
            *applied_count = picks.len();
            alog(&format!("Auto skill buy: applying {} skill(s): {:?}", picks.len(), picks));
            set_status(format!("Selecting {} skill(s)...", picks.len()));
            crate::skill_buyer::request_apply(picks);
            *phase = SkillBuyPhase::WaitApplyDone;
            *wait_ticks = 0;
            false
        }

        SkillBuyPhase::WaitApplyDone => {
            if crate::skill_buyer::apply_in_flight() {
                return false;
            }
            *wait_ticks += 1;
            if *wait_ticks < 2 {
                // 1-2 paced ticks so RemainingPoint & selection UI settle
                return false;
            }
            if crate::skill_buyer::live_selected_ids().is_empty() {
                alog("Auto skill buy: no skills remained selected after affordability check — leaving");
                *phase = SkillBuyPhase::LeaveShop;
                *wait_ticks = 0;
                return false;
            }
            crate::skill_buyer::request_click_decide();
            set_status("Confirming skill purchase (Decide)...");
            *phase = SkillBuyPhase::ClickDecide;
            *wait_ticks = 0;
            false
        }

        SkillBuyPhase::ClickDecide => {
            let res = crate::skill_buyer::take_decide_result();
            if res == 1 {
                *phase = SkillBuyPhase::ConfirmPopup;
                *wait_ticks = 0;
                return false;
            }
            if res == 2 || *wait_ticks >= 4 {
                // Fallback: click visible Decide / Learn / Confirm ButtonCommon on the Skill view
                if let Some(b) = find_btn(btns, |b| {
                    let nl = b.name.to_ascii_lowercase();
                    let pl = b.path.to_ascii_lowercase();
                    pl.contains("skilllearning")
                        && (nl.contains("decide") || nl.contains("confirm") || nl.contains("learn"))
                }) {
                    if press_or_click_live(b, "Skill Learning Decide") {
                        *phase = SkillBuyPhase::ConfirmPopup;
                        *wait_ticks = 0;
                        return false;
                    }
                }
            }
            *wait_ticks += 1;
            if *wait_ticks >= 18 {
                set_enabled(false, "Could not press Decide on Skill Learning screen — confirm manually");
            }
            false
        }

        SkillBuyPhase::ConfirmPopup => {
            if has_open_play_dialog(btns) {
                if click_play_dialog_btn(btns, DialogSide::Right, "Confirm Learn Skills") {
                    set_status("Learning selected skills...");
                    *wait_ticks = 0;
                    return false;
                }
            }
            if crate::skill_buyer::live_selected_ids().is_empty() && !has_open_play_dialog(btns) {
                *phase = SkillBuyPhase::LeaveShop;
                *wait_ticks = 0;
                return false;
            }
            *wait_ticks += 1;
            if *wait_ticks >= 24 {
                *phase = SkillBuyPhase::LeaveShop;
                *wait_ticks = 0;
            }
            false
        }

        SkillBuyPhase::LeaveShop => {
            if !crate::skill_buyer::on_learn_screen() {
                return true;
            }
            if has_open_play_dialog(btns) {
                let _ = click_single_info_dialog(btns);
                return false;
            }
            if let Some(b) = find_btn(btns, |b| {
                let nl = b.name.to_ascii_lowercase();
                nl == "backbutton"
                    || nl == "returnbutton"
                    || (b.path.to_ascii_lowercase().contains("skilllearning")
                        && (nl.contains("back") || nl.contains("close")))
            }) {
                let _ = click_live(b, "Leave Skill Learning Screen");
                set_status("Returning from Skills screen...");
            }
            *wait_ticks += 1;
            if *wait_ticks >= 25 {
                alog("Timed out leaving Skills screen — continuing");
                return true;
            }
            false
        }
    }
}

fn click_button_or_dry(btn: *mut c_void, label: &str) -> bool {
    if btn.is_null() {
        return false;
    }
    if get_config().autoplay_dry_run {
        alog(&format!("[DRY-RUN] would click {label}"));
        set_status(format!("[DRY] {label}"));
        return true;
    }
    let ok = unsafe { crate::ui_input::click_now(btn) };
    if ok {
        alog(&format!("clicked {label}"));
    }
    ok
}

/// Invoke `UnityEngine.UI.Button.Press()` (or `get_onClick().Invoke()`) on a `ButtonCommon`,
/// bypassing `PointerEventData` screen-coordinate / `IsSameTappedButton` hit-test checks while
/// still respecting `ButtonCommon.IsLock()`.
unsafe fn press_ui_button_or_dry(btn: *mut c_void, label: &str) -> bool {
    if btn.is_null() || crate::ui_input::BUSY.load(Ordering::Relaxed) {
        return false;
    }
    let k = il2cpp::object_class(btn as il2cpp::Object);
    if unbox_i64(invoke0(btn, k, "IsLock")).unwrap_or(0) != 0 {
        return false;
    }
    if get_config().autoplay_dry_run {
        alog(&format!("[DRY-RUN] would Button.Press {label}"));
        set_status(format!("[DRY] {label}"));
        return true;
    }
    crate::ui_input::BUSY.store(true, Ordering::SeqCst);
    let mut fired = false;
    // 1) Try UnityEngine.UI.Button.get_onClick().Invoke()
    let on_click = invoke0(btn, k, "get_onClick");
    if !on_click.is_null() {
        let m_inv = bridge::method_on_instance(on_click, "Invoke", 0);
        if !m_inv.is_null() {
            let (_, exc) = il2cpp::runtime_invoke_exc(m_inv, on_click as il2cpp::Object, &mut []);
            if exc.is_null() {
                fired = true;
            } else {
                alog(&format!(
                    "onClick.Invoke {label} threw {}",
                    il2cpp::object_class_name(exc)
                ));
            }
        }
    }
    // 2) Fallback to UnityEngine.UI.Button.Press()
    if !fired {
        let m_press = bridge::method_on_instance(btn, "Press", 0);
        if !m_press.is_null() {
            let (_, exc) = il2cpp::runtime_invoke_exc(m_press, btn as il2cpp::Object, &mut []);
            if exc.is_null() {
                fired = true;
            }
        }
    }
    crate::ui_input::BUSY.store(false, Ordering::SeqCst);
    if fired {
        alog(&format!("pressed {label} (Button.onClick.Invoke)"));
    }
    fired
}

/// Full Unity pointer click lifecycle (`Enter -> Down -> Up -> Click -> Exit`) for widgets like
/// `StoryChoiceButton` that ignore bare `OnPointerClick` unless `OnPointerDown` ran first.
unsafe fn full_click_button_or_dry(btn: *mut c_void, label: &str) -> bool {
    if btn.is_null() || crate::ui_input::BUSY.load(Ordering::Relaxed) {
        return false;
    }
    if get_config().autoplay_dry_run {
        alog(&format!("[DRY-RUN] would full-click {label}"));
        set_status(format!("[DRY] {label}"));
        return true;
    }
    // Respect ButtonCommon.IsLock()
    let k = il2cpp::object_class(btn as il2cpp::Object);
    if unbox_i64(invoke0(btn, k, "IsLock")).unwrap_or(0) != 0 {
        return false;
    }
    let ped = crate::ui_input::make_pointer_event();
    if ped.is_null() {
        return click_button_or_dry(btn, label);
    }
    crate::ui_input::BUSY.store(true, Ordering::SeqCst);
    let mut threw = false;
    for mname in [
        "OnPointerEnter",
        "OnPointerDown",
        "OnPointerUp",
        "OnPointerClick",
        "OnPointerExit",
    ] {
        let m = bridge::method_on_instance(btn, mname, 1);
        if !m.is_null() {
            let mut args = [ped];
            let (_, exc) = il2cpp::runtime_invoke_exc(m, btn as il2cpp::Object, &mut args);
            if !exc.is_null() {
                alog(&format!(
                    "full-click {label}.{mname} threw {}",
                    il2cpp::object_class_name(exc)
                ));
                threw = true;
                break;
            }
        }
    }
    crate::ui_input::BUSY.store(false, Ordering::SeqCst);
    if threw {
        return false;
    }
    alog(&format!("full-clicked {label}"));
    true
}

unsafe fn full_click_live(b: &LiveBtn, label: &str) -> bool {
    if !verify_live_btn(b, label) {
        return false;
    }
    full_click_button_or_dry(b.ptr as *mut c_void, &format!("{label} [{}]", b.name))
}

fn verify_live_btn(b: &LiveBtn, label: &str) -> bool {
    // Re-verify the live leaf name right before clicking so a GC-recycled ButtonCommon pointer
    // can NEVER masquerade as a different button (e.g. HolidayButton reusing TrainingButton's ptr),
    // while still allowing DialogCommon canvas reparenting (NoImageEffectGameCanvas -> GameCanvas).
    let live_path = unsafe { bridge::object_path(b.ptr as *mut c_void) };
    let live_leaf = live_path.rsplit('/').next().unwrap_or("");
    if live_path.is_empty() || is_right_sidebar_path(&live_path) || live_leaf != b.name {
        alog(&format!(
            "aborted stale click for {label}: expected [{}] but live object is '{live_path}'",
            b.name
        ));
        if let Ok(mut g) = driver().lock() {
            g.path_cache.clear();
            g.live_buttons.clear();
        }
        return false;
    }
    true
}

fn click_live(b: &LiveBtn, label: &str) -> bool {
    if !verify_live_btn(b, label) {
        return false;
    }
    click_button_or_dry(b.ptr as *mut c_void, &format!("{label} [{}]", b.name))
}

unsafe fn press_or_click_live(b: &LiveBtn, label: &str) -> bool {
    if !verify_live_btn(b, label) {
        return false;
    }
    let full_lbl = format!("{label} [{}]", b.name);
    if press_ui_button_or_dry(b.ptr as *mut c_void, &full_lbl) {
        return true;
    }
    click_button_or_dry(b.ptr as *mut c_void, &full_lbl)
}

unsafe fn invoke0_or_dry(obj: *mut c_void, method_name: &str, label: &str) -> bool {
    if obj.is_null() {
        return false;
    }
    let m = bridge::method_on_instance(obj, method_name, 0);
    if m.is_null() {
        return false;
    }
    if get_config().autoplay_dry_run {
        alog(&format!("[DRY-RUN] would invoke {label} ({method_name})"));
        set_status(format!("[DRY] {label}"));
        return true;
    }
    let (_, exc) = il2cpp::runtime_invoke_exc(m, obj as il2cpp::Object, &mut []);
    if !exc.is_null() {
        alog(&format!(
            "{label} ({method_name}) threw {}",
            il2cpp::object_class_name(exc)
        ));
        return false;
    }
    alog(&format!("invoked {label} ({method_name})"));
    true
}

// ── Action State Machine (single step per paced tick) ────────────────────────

unsafe fn execute_one_step(pend: &PendingAdvice, btns: &[LiveBtn]) -> bool {
    let want_wisdom = matches!(pend.advice.action, AdviceAction::Wisdom);

    // 0a) Inspiration ceremony (`SingleModeSuccessionEventView(Clone)/.../SuccessionButton`)
    if let Some(b) = find_btn(btns, |b| {
        b.name == "SuccessionButton" || b.path.contains("SingleModeSuccessionEventView")
    }) {
        if click_live(b, "Inspiration (Succession)") {
            set_status("Triggering Inspiration");
            return true;
        }
    }

    // 0a2) Full-screen Goal Cleared / GM Race Schedule banners (`WithoutFrame/.../ButtonCommon`)
    //      Must run BEFORE `StoryView(Clone)/TouchSprite` because `StoryView` stays alive behind them!
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("DialogCanvas")
            && b.path.contains("WithoutFrame")
            && b.name == "ButtonCommon"
            && (b.path.contains("DialogSingleModeRouteClear")
                || b.path.contains("DialogSingleModeScenarioVenusScenarioRaceList"))
    }) {
        if press_or_click_live(b, "Goal / Schedule Banner Next") {
            set_status("Dismissing goal banner");
            return true;
        }
    }

    // 0b) Handle Grand Masters Goddess Wisdom popups/dialogs first — STRICTLY scoped to each
    //     dialog's OWN enclosing `DialogCommon(Clone)` AND gated on `DialogManager.GetForeFrontDialog()`
    //     so we NEVER click a dialog while another dialog is still closing/pushing on top of it.
    //     CRITICAL:
    //       1) Right after clicking `Confirm Absorb Wisdom [ButtonRight]`, Grand Masters plays a
    //          ~3s absorption cutscene inside `DialogSingleModeScenarioVenusSpiritTree` (protected
    //          from human clicks by `SteamInputBlock`, while `ButtonLeft.IsLock()` stays `false`!).
    //          Clicking `Close Insight Tree [ButtonLeft]` prematurely mid-cutscene destroys the
    //          dialog before the coroutine finishes, permanently leaking `DialogManager`'s camera
    //          blur & locking `ButtonCommon.IsLock() == true`! Wait a full `WISDOM_ABSORB_COOLDOWN_MS`
    //          (4.5s) after `Confirm Absorb Wisdom` so the cutscene completes and closes naturally.
    //       2) While the Goddess Wisdom Flash (`PartsSingleModeScenarioVenusSpiritTreeFlashPlayer`)
    //          is playing, WAIT (`return false`) + record `LAST_WISDOM_FLASH_MS`.
    //       3) For `DialogSingleModeScenarioVenusSpiritAcquired` ("Wisdom Acquired!"), ALWAYS dismiss
    //          it via `ButtonLeft` ("Close") first — NEVER chain-open `SpiritTree` via `ButtonRight`.
    let now = now_ms();
    let last_absorb = LAST_WISDOM_ABSORB_MS.load(Ordering::Relaxed);
    if last_absorb > 0 && now < last_absorb.saturating_add(WISDOM_ABSORB_COOLDOWN_MS) {
        LAST_PROGRESS_MS.store(now, Ordering::Relaxed);
        LAST_DIALOG_SEEN_MS.store(now, Ordering::Relaxed);
        set_status("Waiting for Goddess Wisdom animation...");
        return false;
    }
    if bridge::has_venus_flash_playing() {
        LAST_DIALOG_SEEN_MS.store(now, Ordering::Relaxed);
        LAST_WISDOM_FLASH_MS.store(now, Ordering::Relaxed);
        return false;
    }
    for (cls, want_right, r_lbl, l_lbl, r_st, l_st) in [
        (
            "Gallop.DialogSingleModeScenarioVenusSpiritActivateConfirm",
            want_wisdom,
            "Confirm Absorb Wisdom",
            "Close Wisdom Confirm",
            "Absorbing Goddess Wisdom (confirm)",
            "Closing Wisdom confirm dialog",
        ),
        (
            "Gallop.DialogSingleModeScenarioVenusSpiritTree",
            want_wisdom,
            "Insight Tree Absorb",
            "Close Insight Tree",
            "Clicking Insight Tree Absorb",
            "Closing Insight Tree",
        ),
        (
            "Gallop.DialogSingleModeScenarioVenusSpiritAcquired",
            false, // ALWAYS close first; step_wisdom opens Insight Tree cleanly from Home!
            "Wisdom Acquired Confirm",
            "Dismiss Wisdom Acquired",
            "Opening Insight Tree from popup",
            "Dismissing Wisdom Acquired popup",
        ),
    ] {
        if has_active_play_dialog_class(cls) {
            LAST_DIALOG_SEEN_MS.store(now, Ordering::Relaxed);
            // After Wisdom absorption Flash ends, wait briefly before closing Insight Tree
            // so its post-activation UI refresh & blur state settle cleanly.
            if !want_right && cls.ends_with("VenusSpiritTree") {
                let last_flash = LAST_WISDOM_FLASH_MS.load(Ordering::Relaxed);
                if last_flash > 0 && now < last_flash.saturating_add(1200) {
                    return false;
                }
            }
            let side = if want_right { DialogSide::Right } else { DialogSide::Left };
            let lbl = if want_right { r_lbl } else { l_lbl };
            if click_dialog_btn_for_class(cls, btns, side, lbl) {
                if want_right && cls.ends_with("VenusSpiritActivateConfirm") {
                    LAST_WISDOM_ABSORB_MS.store(now_ms(), Ordering::Relaxed);
                }
                set_status(if want_right { r_st } else { l_st });
                return true;
            }
            // Dialog is still animating/opening/closing or not forefront yet — wait!
            return false;
        }
    }

    match &pend.advice.action {
        AdviceAction::Training { facility_idx, .. } => step_training(*facility_idx, btns),
        AdviceAction::Rest { is_summer } => step_rest(*is_summer, btns),
        AdviceAction::Infirmary => step_infirmary(btns),
        AdviceAction::Outing {
            is_pal,
            select_id,
            is_summer,
        } => step_outing(*is_pal, *select_id, *is_summer, btns),
        AdviceAction::EventChoice { slot, .. } => step_event_choice(*slot, btns),
        AdviceAction::ContinueEvent => step_continue_event(btns),
        AdviceAction::Wisdom => step_wisdom(btns),
        AdviceAction::Race {
            phase,
            program_id,
            race_name,
            running_style,
            mandatory,
            ..
        } => step_race(
            pend,
            false,
            phase,
            *program_id,
            race_name,
            *running_style,
            *mandatory,
            btns,
        ),
        AdviceAction::VenusRace {
            phase,
            running_style,
        } => step_race(pend, true, phase, 0, "", *running_style, true, btns),
        AdviceAction::ChangeRunningStyle { running_style } => {
            step_change_running_style(pend, *running_style, btns)
        }
        AdviceAction::RacePrediction {
            alarm_clock: false, ..
        } => step_race_prediction(btns),
        AdviceAction::RaceEnd { .. } => step_race_end(btns),
        AdviceAction::LiveConcert => step_live_concert(btns),
        AdviceAction::LiveSquare { title, .. } => step_live_square(title, btns),
        _ => false,
    }
}

const FACILITY_NAMES: [&str; 5] = ["Speed", "Stamina", "Power", "Guts", "Wit"];

unsafe fn step_training(facility_idx: usize, btns: &[LiveBtn]) -> bool {
    let fname = FACILITY_NAMES.get(facility_idx).copied().unwrap_or("Training");

    // 1) Already inside the Training footer? (5 facility items: Speed/Stamina/Power/Guts/Wit)
    let mut items = bridge::all_of_class("Gallop.SingleModeMainViewTrainingFooterItem");
    if !items.is_empty() {
        items.sort_by_key(|&obj| bridge::sibling_index(obj).unwrap_or(i32::MAX));
        if let Some(&item) = items.get(facility_idx) {
            let k = il2cpp::object_class(item as il2cpp::Object);
            let is_sel = unbox_i64(invoke0(item, k, "get_IsSelect")).unwrap_or(0) != 0;
            let btn = invoke0(item, k, "get_Button");
            // Respect ButtonCommon.IsLock() so we never double-fire while an animation or RPC is in flight.
            if !btn.is_null() {
                let bk = il2cpp::object_class(btn as il2cpp::Object);
                if unbox_i64(invoke0(btn, bk, "IsLock")).unwrap_or(0) != 0 {
                    return false;
                }
            }
            if !is_sel {
                // Step 1: Select this facility via `OnDown()` (updates `_selectedMenu` & preview).
                let label = format!("Train {fname} (select)");
                if invoke0_or_dry(item, "OnDown", &label) {
                    set_status(format!("Selecting {fname}"));
                    return true;
                }
                if invoke0_or_dry(item, "SimulateOnClick", &label) {
                    set_status(format!("Selecting {fname}"));
                    return true;
                }
            } else {
                // Step 2: Already selected!
                // `SingleModeMainViewTrainingFooter.OnClickItem` only executes when
                // `_preSelectedMenu == _selectedMenu` (both are managed object references to the
                // active menu entry) and `_onClickEnable == true`. Sync `_preSelectedMenu` to
                // `_selectedMenu` (already rooted in the footer) before firing `onClick.Invoke()`.
                if let Some(footer) = bridge::first_of_class("Gallop.SingleModeMainViewTrainingFooter") {
                    let fk = il2cpp::object_class(footer as il2cpp::Object);
                    let en = il2cpp::field_offset(fk, "_onClickEnable")
                        .map(|o| *((footer as usize + o) as *const u8) != 0)
                        .unwrap_or(true);
                    if !en {
                        return false; // footer play-in animation not finished yet
                    }
                    if let (Some(off_sel), Some(off_pre)) = (
                        il2cpp::field_offset(fk, "_selectedMenu"),
                        il2cpp::field_offset(fk, "_preSelectedMenu"),
                    ) {
                        let sel_ptr = *((footer as usize + off_sel) as *const *mut c_void);
                        let pre_ptr = *((footer as usize + off_pre) as *const *mut c_void);
                        if !sel_ptr.is_null() && pre_ptr != sel_ptr && !get_config().autoplay_dry_run {
                            *((footer as usize + off_pre) as *mut *mut c_void) = sel_ptr;
                            alog(&format!(
                                "synced _preSelectedMenu -> _selectedMenu for {fname} (0x{:x})",
                                sel_ptr as usize
                            ));
                        }
                    }
                }
                let label = format!("Train {fname} (confirm)");
                if !btn.is_null() && press_ui_button_or_dry(btn, &label) {
                    set_status(format!("Executing {fname}"));
                    return true;
                }
                if !btn.is_null() && click_button_or_dry(btn, &label) {
                    set_status(format!("Executing {fname}"));
                    return true;
                }
                // Fallback: invoke `item.onClick` System.Action field directly if present
                if let Some(off) = il2cpp::field_offset(k, "onClick") {
                    let act = *((item as usize + off) as *const *mut c_void);
                    if !act.is_null() && invoke0_or_dry(act, "Invoke", &label) {
                        set_status(format!("Executing {fname}"));
                        return true;
                    }
                }
            }
            return false;
        }
    }

    // 1b) Pure button-path fallback for the 5 training menu buttons if FooterItem wasn't found
    let mut footer_btns: Vec<&LiveBtn> = btns
        .iter()
        .filter(|b| {
            (b.path.contains("TrainingFooter") || b.path.contains("TrainingMenu/Button"))
                && !b.path.contains("BackButton")
        })
        .collect();
    if footer_btns.len() >= 5 {
        footer_btns.sort_by_key(|b| {
            bridge::sibling_index_up(b.ptr as *mut c_void, 1)
                .or_else(|| bridge::sibling_index(b.ptr as *mut c_void))
                .unwrap_or(i32::MAX)
        });
        if let Some(b) = footer_btns.get(facility_idx) {
            if click_live(b, &format!("Train {fname} (footer)")) {
                set_status(format!("Training {fname}"));
                return true;
            }
        }
    }

    // 2) Single-button non-blocking info popup on Home? Dismiss it so TrainingButton unlocks.
    if click_single_info_dialog(btns) {
        return true;
    }

    // Never click Home buttons through an open modal / InputBlock!
    if has_open_play_dialog(btns) {
        return false;
    }

    // 3) On Career Home -> click the live TrainingButton directly!
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("SingleModeMainViewStablesPanel") && b.path.ends_with("/TrainingButton")
    }) {
        if click_live(b, &format!("Open Training -> {fname}")) {
            set_status(format!("Opening Training -> {fname}"));
            return true;
        }
    }

    false
}

unsafe fn step_rest(is_summer: bool, btns: &[LiveBtn]) -> bool {
    if leave_training_if_open(btns) {
        return true;
    }
    // Confirm dialog if game asks "Are you sure?" or Summer Outing Confirm
    if has_any_play_dialog_buttons(btns) {
        if click_play_dialog_btn(btns, DialogSide::Right, "Rest Confirm") {
            set_status("Confirming Rest");
            return true;
        }
    }
    if has_open_play_dialog(btns) {
        return false;
    }
    // Home Rest button: HolidayButton (or OutingSummerButton / OutingButton during Summer Camp)
    if is_summer {
        if let Some(b) = find_btn(btns, |b| {
            b.path.contains("SingleModeMainViewStablesPanel")
                && (b.path.ends_with("/OutingSummerButton")
                    || b.path.ends_with("/HolidayButton")
                    || b.path.ends_with("/OutingButton"))
        }) {
            if click_live(b, "Summer Rest / Outing") {
                set_status("Clicking Summer Rest / Outing");
                return true;
            }
        }
    }
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("SingleModeMainViewStablesPanel")
            && (b.path.ends_with("/HolidayButton") || b.path.ends_with("/OutingSummerButton"))
    }) {
        if click_live(b, "Rest") {
            set_status("Clicking Rest");
            return true;
        }
    }
    false
}

unsafe fn step_infirmary(btns: &[LiveBtn]) -> bool {
    if leave_training_if_open(btns) {
        return true;
    }
    if has_any_play_dialog_buttons(btns) {
        if click_play_dialog_btn(btns, DialogSide::Right, "Infirmary Confirm") {
            set_status("Confirming Infirmary");
            return true;
        }
    }
    if has_open_play_dialog(btns) {
        return false;
    }
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("SingleModeMainViewStablesPanel") && b.path.ends_with("/HospitalButton")
    }) {
        if click_live(b, "Infirmary") {
            set_status("Clicking Infirmary");
            return true;
        }
    }
    false
}

unsafe fn step_outing(is_pal: bool, select_id: i64, is_summer: bool, btns: &[LiveBtn]) -> bool {
    if leave_training_if_open(btns) {
        return true;
    }

    // 1) Partner selection modal open? (`DialogSingleModeOutingPartnerSelectItem`)
    let mut items = bridge::all_of_class("Gallop.DialogSingleModeOutingPartnerSelectItem");
    if !items.is_empty() {
        items.sort_by_key(|&obj| bridge::sibling_index(obj).unwrap_or(i32::MAX));
        let all_texts = bridge::all_of_class("Gallop.TextCommon");
        let mut annotated: Vec<(*mut c_void, bool, String)> = Vec::with_capacity(items.len());
        for &it in &items {
            let k = il2cpp::object_class(it as il2cpp::Object);
            let is_grp = unbox_i64(invoke0(it, k, "get_IsGroupAll")).unwrap_or(0) != 0;
            let txt = bridge::descendant_texts(it, &all_texts).to_ascii_lowercase();
            annotated.push((it, is_grp, txt));
        }

        let target = if !is_pal {
            // Solo outing: never pick Progenitors/Group/Goddess rows!
            annotated
                .iter()
                .find(|(_, grp, txt)| {
                    !*grp
                        && !txt.contains("progenitor")
                        && !txt.contains("guide")
                        && !txt.contains("darley")
                        && !txt.contains("godolphin")
                        && !txt.contains("byerley")
                })
                .or_else(|| annotated.last())
                .map(|(p, _, _)| *p)
        } else {
            // Sweepy sends GM Goddess chara_ids (9040=Darley, 9041=Godolphin, 9042=Byerley)
            // or legacy partner slots (2001/2002/2003).
            let goddess_needle = match select_id {
                9040 | 2001 => Some("darley"),
                9041 | 2002 => Some("godolphin"),
                9042 | 2003 => Some("byerley"),
                _ => None,
            };
            let summary: Vec<String> = annotated
                .iter()
                .enumerate()
                .map(|(i, (_, grp, txt))| format!("#{i}(grp={grp}):{:?}", txt.chars().take(36).collect::<String>()))
                .collect();
            alog(&format!(
                "outing partner modal (select_id={select_id}, needle={goddess_needle:?}): {}",
                summary.join(" | ")
            ));
            if let Some(needle) = goddess_needle {
                // Tier 1 (Modal 2): exact incomplete individual Goddess match (Darley / Godolphin / Byerley).
                //   Skip rows marked "Event Complete!" so Dates 4 & 5 (where Sweepy still sends 9040)
                //   fall through to the unlocked "Progenitors and Guides" group finale row!
                // Tier 2 (Modal 2): unlocked "Progenitors and Guides" finale row — MUST require `*grp`
                //   (`get_IsGroupAll == true`) and NOT match Modal 1's "group event ... progenitors"
                //   row behind Modal 2 (which has `grp=false` and would re-open Modal 2 in a loop!).
                // Tier 3 (Modal 1): click "group event" row to open Modal 2 — NEVER fall through to Solo trainee!
                annotated
                    .iter()
                    .find(|(_, _, txt)| {
                        txt.contains(needle) && !txt.contains("event complete")
                    })
                    .or_else(|| {
                        annotated.iter().find(|(_, grp, txt)| {
                            *grp
                                && !txt.contains("event complete")
                                && !txt.contains("complete all events")
                                && !txt.contains("group event")
                                && !txt.contains("trainee")
                        })
                    })
                    .or_else(|| {
                        annotated.iter().find(|(_, _, txt)| {
                            (txt.contains("group event")
                                || txt.contains("progenitor")
                                || txt.contains("goddess")
                                || txt.contains("three"))
                                && !txt.contains("event complete")
                                && !txt.contains("trainee")
                        })
                    })
                    .or_else(|| {
                        // Fallback for Modal 2 if text didn't load: Darley=0, Godolphin=1, Byerley=2
                        if annotated.len() >= 3 {
                            let idx = match select_id {
                                9040 | 2001 => 0,
                                9041 | 2002 => 1,
                                9042 | 2003 => 2,
                                _ => 0,
                            };
                            annotated.get(idx)
                        } else {
                            annotated.first()
                        }
                    })
                    .map(|(p, _, _)| *p)
            } else {
                // `select_id == 0` (e.g. Strategy Coach override to PAL / GROUP OUTING):
                // Check Modal 2 rows FIRST so we NEVER click Modal 1's "group event" card behind Modal 2!
                //   Tier 1 (Modal 2): incomplete individual Goddess (Darley -> Byerley -> Godolphin)
                //   Tier 2 (Modal 2): unlocked `*grp` Progenitors & Guides finale row
                //   Tier 3 (Modal 1): "group event" / Pal card row to open Modal 2
                let pick_goddess = |name: &str| {
                    annotated
                        .iter()
                        .find(|(_, _, txt)| txt.contains(name) && !txt.contains("event complete"))
                };
                pick_goddess("darley")
                    .or_else(|| pick_goddess("byerley"))
                    .or_else(|| pick_goddess("godolphin"))
                    .or_else(|| {
                        annotated.iter().find(|(_, grp, txt)| {
                            *grp
                                && !txt.contains("event complete")
                                && !txt.contains("complete all events")
                                && !txt.contains("group event")
                                && !txt.contains("trainee")
                        })
                    })
                    .or_else(|| {
                        annotated.iter().find(|(_, _, txt)| {
                            (txt.contains("group event")
                                || txt.contains("progenitor")
                                || txt.contains("guide")
                                || txt.contains("support"))
                                && !txt.contains("event complete")
                                && !txt.contains("complete all events")
                                && !txt.contains("trainee")
                        })
                    })
                    .or_else(|| annotated.first())
                    .map(|(p, _, _)| *p)
            }
        };

        if let Some(item) = target {
            if let Some(b) = find_button_under_component(btns, item) {
                let lbl = if is_pal {
                    format!("Outing Partner (pal select_id={select_id})")
                } else {
                    "Solo Outing".into()
                };
                if click_live(b, &lbl) {
                    set_status(lbl);
                    return true;
                }
            }
        }
        return false;
    }

    // 2) Summer Outing or generic Outing confirmation dialog
    if has_any_play_dialog_buttons(btns) {
        if click_play_dialog_btn(btns, DialogSide::Right, "Outing Confirm") {
            set_status("Confirming Recreation");
            return true;
        }
    }
    if has_open_play_dialog(btns) {
        return false;
    }

    // 3) Career Home -> OutingButton (or OutingSummerButton during Summer Camp)
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("SingleModeMainViewStablesPanel")
            && (b.path.ends_with("/OutingButton") || b.path.ends_with("/OutingSummerButton"))
    }) {
        let lbl = if is_summer || b.name == "OutingSummerButton" {
            "Summer Outing"
        } else {
            "Recreation"
        };
        if click_live(b, lbl) {
            set_status(format!("Clicking {lbl}"));
            return true;
        }
    }
    false
}

unsafe fn trigger_story_choice(slot: i32, btns: &[LiveBtn], attempt: u32) -> bool {
    let s = slot.max(1);
    let exact_name = format!("StoryViewChoiceButton{s:02}");
    let label = format!("Event Choice #{s}");

    // Locate the matching `Gallop.StoryChoiceButton` component by exact GameObject name
    let choice_comp = bridge::all_of_class("Gallop.StoryChoiceButton")
        .into_iter()
        .find(|&c| {
            let k = il2cpp::object_class(c as il2cpp::Object);
            plain_string(invoke0(c, k, "get_name")) == exact_name
        });

    // Locate the matching live `ButtonCommon`
    let choice_btn = find_btn(btns, |b| {
        b.path.contains("StoryView(Clone)/ContentsRoot/Choice/") && b.name == exact_name
    })
    .or_else(|| {
        let mut all: Vec<&LiveBtn> = btns
            .iter()
            .filter(|b| {
                b.path.contains("StoryView(Clone)/ContentsRoot/Choice/")
                    && b.name.starts_with("StoryViewChoiceButton")
            })
            .collect();
        all.sort_by(|a, b| a.name.cmp(&b.name));
        all.get((s - 1) as usize).copied()
    });

    if choice_comp.is_none() && choice_btn.is_none() {
        return false;
    }

    // Prioritize the live-verified choice submission path first:
    //   0: Set `_isPointerInside = true` + `StoryChoiceButton.OnClickChoice()` (verified live!)
    //   1: `Button.onClick.Invoke()` on `StoryViewChoiceButton0{slot}`
    //   2: `StoryChoiceButton.OnClickAutoSelect()`
    match attempt % 3 {
        0 => {
            if let Some(comp) = choice_comp {
                if !get_config().autoplay_dry_run {
                    let ck = il2cpp::object_class(comp as il2cpp::Object);
                    if let Some(off) = il2cpp::field_offset(ck, "_isPointerInside") {
                        *((comp as usize + off) as *mut u8) = 1;
                    }
                }
                if invoke0_or_dry(comp, "OnClickChoice", &label) {
                    set_status(label);
                    return true;
                }
            }
            if let Some(b) = choice_btn {
                if press_ui_button_or_dry(b.ptr as *mut c_void, &format!("{label} [{}]", b.name)) {
                    set_status(label);
                    return true;
                }
            }
        }
        1 => {
            if let Some(b) = choice_btn {
                if press_ui_button_or_dry(b.ptr as *mut c_void, &format!("{label} [{}]", b.name)) {
                    set_status(label);
                    return true;
                }
            }
            if let Some(comp) = choice_comp {
                if invoke0_or_dry(comp, "OnClickAutoSelect", &label) {
                    set_status(label);
                    return true;
                }
            }
        }
        _ => {
            if let Some(comp) = choice_comp {
                if invoke0_or_dry(comp, "OnClickAutoSelect", &label) {
                    set_status(label);
                    return true;
                }
            }
            if let Some(b) = choice_btn {
                if full_click_live(b, &label) {
                    set_status(label);
                    return true;
                }
            }
        }
    }
    false
}

unsafe fn step_event_choice(slot: i32, btns: &[LiveBtn]) -> bool {
    let s = slot.max(1);
    let attempt = driver().lock().map(|g| g.steps_on_state_gen).unwrap_or(0);

    // 1) Try submitting the visible choice button
    if trigger_story_choice(s, btns, attempt) {
        return true;
    }

    // 2) Choices haven't slid in yet -> tap `StoryView(Clone)/TouchSprite` to advance dialogue!
    if let Some(b) = find_btn(btns, |b| b.path.ends_with("StoryView(Clone)/TouchSprite")) {
        if full_click_live(b, &format!("Advance Story -> Choice #{s}")) {
            set_status(format!("Advancing event -> Choice #{s}"));
            return true;
        }
    }

    false
}

unsafe fn step_continue_event(btns: &[LiveBtn]) -> bool {
    // 0) View Results finish cut-in on SystemCanvas sits above Paddock!
    if click_race_result_cutin(btns) {
        return true;
    }
    // 1) If we actually landed on Paddock, drive Paddock instead.
    if drive_paddock_if_present(btns, 0, false) {
        return true;
    }

    // 2) Tutorial 2-choice prompt ("View Guide / Skip") during single-choice event -> pick bottom (02)
    let choice_count = btns
        .iter()
        .filter(|b| {
            b.path.contains("StoryView(Clone)/ContentsRoot/Choice/")
                && b.name.starts_with("StoryViewChoiceButton")
        })
        .count();
    if choice_count == 2 {
        let attempt = driver().lock().map(|g| g.steps_on_state_gen).unwrap_or(0);
        if trigger_story_choice(2, btns, attempt) {
            set_status("Dismissing tutorial choice");
            return true;
        }
    }

    // 3) Standard Story tap-through via `StoryView(Clone)/TouchSprite`
    if let Some(b) = find_btn(btns, |b| b.path.ends_with("StoryView(Clone)/TouchSprite")) {
        if full_click_live(b, "Continue Event") {
            set_status("Advancing event");
            return true;
        }
    }

    // 4) Single-button info/reward modal (e.g. Inspiration / Trophy / Fans)
    if click_single_info_dialog(btns) {
        return true;
    }

    // 5) Post-race Next/Close button if live
    if click_post_race_next(btns) {
        return true;
    }
    false
}

unsafe fn step_wisdom(btns: &[LiveBtn]) -> bool {
    if leave_training_if_open(btns) {
        return true;
    }
    if has_open_play_dialog(btns) {
        return false;
    }
    // Spirit dialogs are handled at top of `execute_one_step`.
    // On Home: click `PartsSingleModeScenarioVenusMainStablesPanelButton(Clone)` or `SpiritTreeButton`!
    if let Some(b) = find_btn(btns, |b| {
        b.name == "SpiritTreeButton"
            || (b.path.contains("SingleModeMainViewStablesPanel")
                && (b.name.contains("VenusMainStablesPanelButton") || b.path.contains("ScenarioVenus")))
    }) {
        if click_live(b, "Open Goddess Insight Tree") {
            set_status("Opening Goddess Insight Tree");
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
unsafe fn step_race(
    pend: &PendingAdvice,
    is_venus: bool,
    phase: &str,
    program_id: i64,
    race_name: &str,
    running_style: i64,
    mandatory: bool,
    btns: &[LiveBtn],
) -> bool {
    // 1) Running style dialog open?
    if let Some(dlg) = bridge::first_of_class("Gallop.DialogSetRunStyle") {
        return drive_run_style_dialog(dlg, running_style, btns);
    }

    // 1b) Race result cut-in overlay (`TeamStadiumResultCutinUI(Clone)/TapButton` on SystemCanvas
    //     after clicking View Results) renders ON TOP of Paddock — handle it before `on_paddock`!
    if click_race_result_cutin(btns) {
        return true;
    }

    // 2) Already on Paddock?
    if on_paddock(btns) {
        let already_changed = driver()
            .lock()
            .map(|g| g.style_changed_gen == pend.gen)
            .unwrap_or(false);
        let need_style = !already_changed
            && (1..=5).contains(&running_style)
            && running_style != pend.running_style;
        if need_style {
            if let Some(b) = find_btn(btns, |b| {
                let nl = b.name.to_ascii_lowercase();
                b.path.to_ascii_lowercase().contains("paddock")
                    && (nl.contains("runningstyle") || nl.contains("runstyle") || nl.contains("strategy"))
            }) {
                if let Ok(mut g) = driver().lock() {
                    g.style_changed_gen = pend.gen;
                }
                if click_live(b, &format!("Open Running Style -> #{running_style}")) {
                    set_status(format!("Opening Strategy -> #{running_style}"));
                    return true;
                }
            } else if let Some(paddock) = find_any_paddock() {
                if let Ok(mut g) = driver().lock() {
                    g.style_changed_gen = pend.gen;
                }
                if invoke0_or_dry(paddock, "OnClickRunningStyle", "Open Running Style") {
                    set_status(format!("Opening Strategy -> #{running_style}"));
                    return true;
                }
            }
        }
        if matches!(phase, "end" | "out") {
            return click_post_race_next(btns);
        }
        return drive_paddock_if_present(btns, running_style, is_venus);
    }

    // 3) Race entry / confirm / warning dialogs
    if has_play_dialog(btns, "RaceEntry")
        || has_play_dialog(btns, "RaceConfirm")
        || has_play_dialog(btns, "VenusScenarioRaceEntry")
        || has_play_dialog(btns, "RaceEntryWarning")
        || bridge::first_of_class("Gallop.DialogSingleModeScenarioVenusScenarioRaceEntry").is_some()
        || bridge::first_of_class("Gallop.DialogSingleModeRaceEntry").is_some()
        || bridge::first_of_class("Gallop.DialogSingleModeRaceConfirm").is_some()
        || bridge::first_of_class("Gallop.DialogSingleModeRaceEntryWarning").is_some()
    {
        if click_play_dialog_btn(btns, DialogSide::Right, "Confirm Race Entry") {
            set_status("Confirming race entry");
            return true;
        }
    }

    // 4) Grand Masters Goddess Race Top Screen (Growth / WBC / SWBC / GM)
    if let Some(b) = find_btn(btns, |b| {
        let pl = b.path.to_ascii_lowercase();
        let nl = b.name.to_ascii_lowercase();
        pl.contains("venusscenarioracetop")
            && nl.contains("race")
            && !nl.contains("skill")
            && !nl.contains("back")
    }) {
        if click_live(b, "Enter Grand Masters Race") {
            set_status("Entering Grand Masters race");
            return true;
        }
    }
    if let Some(vtop) =
        bridge::first_of_class("Gallop.SingleModeScenarioVenusScenarioRaceTopViewController")
    {
        if invoke0_or_dry(vtop, "OnClickRaceButton", "Enter Grand Masters Race") {
            set_status("Entering Grand Masters race");
            return true;
        }
    }

    // 5) Race List screen (`SingleModeRaceEntryView`)
    let on_race_list = btns.iter().any(|b| b.path.contains("SingleModeRaceEntryView"));
    if on_race_list {
        let entry_btn = find_btn(btns, |b| {
            let nl = b.name.to_ascii_lowercase();
            b.path.contains("SingleModeRaceEntryView")
                && (nl == "entry"
                    || nl.contains("entrybutton")
                    || nl == "racebutton"
                    || nl == "decidebutton")
        });
        if mandatory {
            if let Some(b) = entry_btn {
                if click_live(b, "Enter Mandatory Race") {
                    set_status("Entering mandatory race");
                    return true;
                }
            }
        } else {
            let expected_pid = if program_id > 0 { program_id } else { 1 };
            let already_selected = driver()
                .lock()
                .map(|g| {
                    g.selected_race_gen == pend.gen && g.selected_race_pid == expected_pid
                })
                .unwrap_or(false);
            if already_selected {
                if let Some(b) = entry_btn {
                    let lbl = if race_name.is_empty() {
                        "Enter Race".into()
                    } else {
                        format!("Enter {race_name}")
                    };
                    if click_live(b, &lbl) {
                        set_status(format!("Entering {}", if race_name.is_empty() { "race" } else { race_name }));
                        return true;
                    }
                }
            } else {
                let cat = crate::sweepy::catalog::catalog();
                let resolved_name = if !race_name.trim().is_empty() {
                    race_name.trim()
                } else if program_id > 0 {
                    cat.races
                        .get(&program_id)
                        .map(|r| r.name.as_str())
                        .unwrap_or("")
                } else {
                    ""
                };
                let items = bridge::all_of_class("Gallop.DialogSingleModeRaceListItem");
                let item_pids: Vec<Option<i64>> = items
                    .iter()
                    .map(|&it| bridge::race_list_item_program_id(it))
                    .collect();
                let all_texts = bridge::all_of_class("Gallop.TextCommon");
                let want_maiden = normalize_race_name(resolved_name).contains("maiden");
                let mut matched: Option<(*mut c_void, String)> = None;

                if !want_maiden {
                    if let Some((idx, matched_pid, lbl, kind)) = match_race_list_item(
                        program_id,
                        resolved_name,
                        &item_pids,
                        |i| bridge::descendant_texts(items[i], &all_texts),
                        cat,
                    ) {
                        if kind == RaceMatchKind::CatalogNameAlias && matched_pid != program_id {
                            alog(&format!(
                                "matched rotating-venue/alias race '{lbl}' (item pid={matched_pid}, advised pid={program_id})"
                            ));
                        }
                        matched = Some((items[idx], lbl));
                    }
                }

                // Maiden Race auto-picker: fires when advising a Maiden Race OR when the trainee
                // lost Junior Make Debut and ONLY Maiden Races exist in the race list!
                if matched.is_none() && !items.is_empty() {
                    let apts = crate::sweepy::get_ui_snapshot().telemetry.aptitudes; // [turf, dirt, short, mile, med, long]
                    let has_apts = apts[0] > 0 || apts[1] > 0;
                    let mut maiden_candidates: Vec<(*mut c_void, i64, String)> = Vec::new();
                    let mut all_items_are_maiden = true;
                    for (idx, &it) in items.iter().enumerate() {
                        let item_pid = item_pids[idx].unwrap_or(0);
                        let txt = bridge::descendant_texts(it, &all_texts);
                        let txt_l = txt.to_ascii_lowercase();
                        let info_opt = if item_pid > 0 { cat.races.get(&item_pid) } else { None };
                        let is_maiden = info_opt
                            .map(|r| r.grade.eq_ignore_ascii_case("Maiden"))
                            .unwrap_or(false)
                            || txt_l.contains("maiden")
                            || txt.contains("未勝利");
                        if !is_maiden {
                            all_items_are_maiden = false;
                            continue;
                        }
                        let mut score: i64 = 0;
                        let mut disp = "Maiden Race".to_string();
                        if let Some(info) = info_opt {
                            disp = format!("{} ({} {}m)", info.name, info.ground, info.distance);
                            if has_apts {
                                let g_apt = if info.ground.eq_ignore_ascii_case("Dirt") { apts[1] } else { apts[0] };
                                let d_apt = if info.distance <= 1400 {
                                    apts[2]
                                } else if info.distance <= 1800 {
                                    apts[3]
                                } else if info.distance <= 2400 {
                                    apts[4]
                                } else {
                                    apts[5]
                                };
                                score = g_apt * 10 + d_apt * 10 + (g_apt.min(d_apt) * 5);
                            }
                        } else if has_apts {
                            let g_apt = if txt_l.contains("dirt") { apts[1] } else { apts[0] };
                            let d_apt = if txt_l.contains("sprint") || txt_l.contains("short") {
                                apts[2]
                            } else if txt_l.contains("mile") {
                                apts[3]
                            } else if txt_l.contains("long") {
                                apts[5]
                            } else {
                                apts[4]
                            };
                            score = g_apt * 10 + d_apt * 10;
                        }
                        maiden_candidates.push((it, score, disp));
                    }
                    if (want_maiden || all_items_are_maiden) && !maiden_candidates.is_empty() {
                        maiden_candidates.sort_by(|a, b| b.1.cmp(&a.1));
                        let (best_it, best_score, best_lbl) = maiden_candidates[0].clone();
                        alog(&format!(
                            "auto-picking Maiden race '{best_lbl}' (apt_score={best_score}, candidates={})",
                            maiden_candidates.len()
                        ));
                        matched = Some((best_it, best_lbl));
                    }
                }

                if let Some((it, picked_lbl)) = matched {
                    if let Ok(mut g) = driver().lock() {
                        g.race_scroll_gen = pend.gen;
                        g.race_scroll_step = 0;
                    }
                    if let Some(b) = find_button_under_component(btns, it) {
                        if click_live(b, &format!("Select Race: {picked_lbl}")) {
                            if let Ok(mut g) = driver().lock() {
                                g.selected_race_pid = expected_pid;
                                g.selected_race_gen = pend.gen;
                            }
                            set_status(format!("Selected {picked_lbl}"));
                            return true;
                        }
                    }
                } else if !items.is_empty() {
                    const RACE_SCROLL_STOPS: [f32; 4] = [0.72, 0.45, 0.20, 0.0];
                    let step_idx = driver()
                        .lock()
                        .map(|mut g| {
                            if g.race_scroll_gen != pend.gen {
                                g.race_scroll_gen = pend.gen;
                                g.race_scroll_step = 0;
                            }
                            let cur = g.race_scroll_step as usize;
                            if cur < RACE_SCROLL_STOPS.len() {
                                g.race_scroll_step = g.race_scroll_step.saturating_add(1);
                            }
                            cur
                        })
                        .unwrap_or(RACE_SCROLL_STOPS.len());

                    let disp = if resolved_name.is_empty() {
                        format!("#{program_id}")
                    } else {
                        resolved_name.to_string()
                    };

                    if let Some(&pos) = RACE_SCROLL_STOPS.get(step_idx) {
                        if get_config().autoplay_dry_run {
                            alog(&format!(
                                "[DRY-RUN] would scroll race list to {pos:.2} (step {}/{}) searching for '{disp}'",
                                step_idx + 1,
                                RACE_SCROLL_STOPS.len()
                            ));
                            set_status(format!("[DRY] Scroll race list for {disp}"));
                            LAST_PROGRESS_MS.store(now_ms(), Ordering::Relaxed);
                            return true;
                        }
                        if bridge::scroll_race_entry_list(pos) {
                            alog(&format!(
                                "scrolled race list to {pos:.2} (step {}/{}) searching for '{disp}'",
                                step_idx + 1,
                                RACE_SCROLL_STOPS.len()
                            ));
                            set_status(format!("Scrolling race list for {disp}..."));
                            LAST_PROGRESS_MS.store(now_ms(), Ordering::Relaxed);
                            return true;
                        }
                    }

                    let msg = if resolved_name.is_empty() {
                        format!("Pick voluntary race #{program_id} manually")
                    } else {
                        format!("Scroll & pick race: {resolved_name}")
                    };
                    set_enabled(false, &msg);
                    return false;
                }
            }
        }
        return false;
    }

    // 6) Career Home screen -> click `SingleModeMainViewStablesPanel/.../RaceButton`
    if leave_training_if_open(btns) {
        return true;
    }
    if click_single_info_dialog(btns) {
        return true;
    }
    if has_open_play_dialog(btns) {
        return false;
    }
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("SingleModeMainViewStablesPanel")
            && b.name.to_ascii_lowercase().contains("race")
            && !b.name.to_ascii_lowercase().contains("skill")
    }) {
        let lbl = if is_venus {
            "Open Grand Masters Race"
        } else if mandatory {
            "Open Mandatory Race"
        } else {
            "Open Races List"
        };
        if click_live(b, lbl) {
            set_status(lbl);
            return true;
        }
    }
    false
}

unsafe fn step_change_running_style(
    pend: &PendingAdvice,
    running_style: i64,
    btns: &[LiveBtn],
) -> bool {
    if let Some(dlg) = bridge::first_of_class("Gallop.DialogSetRunStyle") {
        return drive_run_style_dialog(dlg, running_style, btns);
    }
    if on_paddock(btns) && (1..=5).contains(&running_style) && running_style != pend.running_style {
        if let Some(b) = find_btn(btns, |b| {
            let nl = b.name.to_ascii_lowercase();
            b.path.to_ascii_lowercase().contains("paddock")
                && (nl.contains("runningstyle") || nl.contains("runstyle") || nl.contains("strategy"))
        }) {
            if click_live(b, &format!("Open Running Style -> #{running_style}")) {
                set_status(format!("Opening Strategy -> #{running_style}"));
                return true;
            }
        }
    }
    false
}

unsafe fn drive_run_style_dialog(dlg: *mut c_void, want_style: i64, btns: &[LiveBtn]) -> bool {
    let k = il2cpp::object_class(dlg as il2cpp::Object);
    let cur = unbox_i64(invoke0(dlg, k, "GetSelectedRunningStyle")).unwrap_or(0);
    if (1..=5).contains(&want_style) && cur != want_style {
        let m = bridge::method_on_instance(dlg, "OnClickStyleButton", 1);
        if !m.is_null() {
            if get_config().autoplay_dry_run {
                alog(&format!("[DRY-RUN] would set RunningStyle={want_style}"));
                set_status(format!("[DRY] Style #{want_style}"));
                return true;
            }
            let mut val = want_style as i32;
            let mut args = [&mut val as *mut i32 as *mut c_void];
            let (_, exc) = il2cpp::runtime_invoke_exc(m, dlg as il2cpp::Object, &mut args);
            if exc.is_null() {
                alog(&format!("selected RunningStyle={want_style}"));
                set_status(format!("Selected strategy #{want_style}"));
                return true;
            }
        }
    }
    if click_play_dialog_btn(btns, DialogSide::Right, "Confirm Running Style") {
        set_status("Confirmed running strategy");
        return true;
    }
    false
}

fn on_paddock(btns: &[LiveBtn]) -> bool {
    btns.iter()
        .any(|b| b.path.to_ascii_lowercase().contains("paddock"))
}

unsafe fn drive_paddock_if_present(
    btns: &[LiveBtn],
    _running_style: i64,
    is_venus: bool,
) -> bool {
    if !on_paddock(btns) {
        return false;
    }
    // 1) Prefer View Results (`PaddockContentsHolder._raceSkipButton` / live `RaceSkipButton`) when unlocked!
    if let Some(b) = find_btn(btns, |b| {
        let pl = b.path.to_ascii_lowercase();
        let nl = b.name.to_ascii_lowercase();
        pl.contains("paddock")
            && (nl.contains("raceskip")
                || nl == "racestartbuttonleft"
                || nl.contains("skip")
                || nl.contains("result"))
    }) {
        if click_live(
            b,
            if is_venus {
                "GM Paddock View Results"
            } else {
                "Paddock View Results"
            },
        ) {
            set_status("Paddock -> View Results");
            return true;
        }
    }
    // 1b) Direct `PaddockContentsHolder._raceSkipButton` fallback (respects IsLock & lock icon!)
    if let Some(holder) = bridge::first_of_class("Gallop.PaddockContentsHolder") {
        let hk = il2cpp::object_class(holder as il2cpp::Object);
        if let Some(off_skip) = il2cpp::field_offset(hk, "_raceSkipButton") {
            let skip_btn = *((holder as usize + off_skip) as *const *mut c_void);
            if !skip_btn.is_null() {
                if click_button_or_dry(
                    skip_btn,
                    if is_venus {
                        "GM Paddock View Results (_raceSkipButton)"
                    } else {
                        "Paddock View Results (_raceSkipButton)"
                    },
                ) {
                    set_status("Paddock -> View Results");
                    return true;
                }
            }
        }
    }
    // 2) Fallback: Start Race (`RaceStartButtonRight` / `RaceStartButtonCenter` — e.g. Debut where quick skip is locked)
    if let Some(b) = find_btn(btns, |b| {
        let pl = b.path.to_ascii_lowercase();
        let nl = b.name.to_ascii_lowercase();
        pl.contains("paddock")
            && (nl == "racestartbuttonright"
                || nl == "racestartbuttoncenter"
                || nl.contains("racestart")
                || nl == "startbutton"
                || nl == "racebutton")
    }) {
        if click_live(
            b,
            if is_venus {
                "GM Paddock Start Race"
            } else {
                "Paddock Start Race"
            },
        ) {
            set_status("Paddock -> Start Race");
            return true;
        }
    }
    if let Some(paddock) = find_any_paddock() {
        let k = il2cpp::object_class(paddock as il2cpp::Object);
        let can_skip = unbox_i64(invoke0(paddock, k, "IsEnableRaceSkip")).unwrap_or(0) != 0;
        if can_skip && invoke0_or_dry(paddock, "OnClickRaceSkip", "Paddock View Results") {
            set_status("Paddock -> View Results");
            return true;
        }
        if invoke0_or_dry(paddock, "OnClickRaceStart", "Paddock Start Race") {
            set_status("Paddock -> Start Race");
            return true;
        }
    }
    false
}

unsafe fn step_race_prediction(btns: &[LiveBtn]) -> bool {
    // 1) View Results cut-in (`TeamStadiumResultCutinUI(Clone)/TapButton`) sits on SystemCanvas
    //    above Paddock right after clicking View Results — tap it before checking Paddock!
    if click_race_result_cutin(btns) {
        return true;
    }
    // 2) Post-race result / reward Next & ScreenTap buttons
    if click_post_race_next(btns) {
        return true;
    }
    // 3) Paddock (prefer View Results -> fallback Start Race)
    if drive_paddock_if_present(btns, 0, false) {
        return true;
    }
    // 4) Pre-race entry table "Start" button (`RaceEntryTablePanelLandscape(Clone)/BottomRoot/Button`)
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("RaceEntryTablePanel") && b.name == "Button"
    }) {
        if click_live(b, "Race Lineup Start") {
            set_status("Starting race lineup");
            return true;
        }
    }
    // 5) Live race skip (`Btn_skip` / `RaceSkipButton`) or start
    if let Some(b) = find_btn(btns, |b| {
        let nl = b.name.to_ascii_lowercase();
        nl == "btn_skip" || nl.contains("racestart") || nl.contains("raceskip")
    }) {
        if click_live(b, "Race Start / Skip") {
            set_status("Advancing live race");
            return true;
        }
    }
    false
}

unsafe fn step_race_end(btns: &[LiveBtn]) -> bool {
    if click_post_race_next(btns) {
        return true;
    }
    if click_single_info_dialog(btns) {
        return true;
    }
    false
}

unsafe fn step_live_concert(btns: &[LiveBtn]) -> bool {
    if has_play_dialog(btns, "ScenarioLiveConfirm") {
        if click_play_dialog_btn(btns, DialogSide::Right, "Grand Live Concert Confirm") {
            set_status("Confirming Grand Live Concert");
            return true;
        }
    }
    if let Some(b) = find_btn(btns, |b| {
        let pl = b.path.to_ascii_lowercase();
        let nl = b.name.to_ascii_lowercase();
        pl.contains("scenariolivetop") && (nl.contains("live") || nl.contains("start") || nl.contains("concert"))
    }) {
        if click_live(b, "Start Grand Live Concert") {
            set_status("Starting Grand Live Concert");
            return true;
        }
    }
    if leave_training_if_open(btns) {
        return true;
    }
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("SingleModeMainViewStablesPanel")
            && (b.name.contains("LiveMainStablesPanelButton") || b.path.contains("ScenarioLive"))
    }) {
        if click_live(b, "Open Grand Live Menu") {
            set_status("Opening Grand Live menu");
            return true;
        }
    }
    false
}

unsafe fn step_live_square(title: &str, btns: &[LiveBtn]) -> bool {
    if has_play_dialog(btns, "LiveSelectTreeConfirm") {
        if click_play_dialog_btn(btns, DialogSide::Right, &format!("Confirm GL: {title}")) {
            set_status(format!("Buying GL: {title}"));
            return true;
        }
    }
    let items = bridge::all_of_class("Gallop.PartsSingleModeScenarioLiveSelectTreeItem");
    if !items.is_empty() {
        let all_texts = bridge::all_of_class("Gallop.TextCommon");
        let needle = title.trim().to_ascii_lowercase();
        if !needle.is_empty() {
            for &it in &items {
                let txt = bridge::descendant_texts(it, &all_texts).to_ascii_lowercase();
                if txt.contains(&needle) {
                    if let Some(b) = find_button_under_component(btns, it) {
                        if click_live(b, &format!("Select GL: {title}")) {
                            set_status(format!("Selecting GL: {title}"));
                            return true;
                        }
                    }
                }
            }
        }
        set_enabled(false, &format!("Pick Grand Live lesson manually: {title}"));
        return false;
    }
    if leave_training_if_open(btns) {
        return true;
    }
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("SingleModeMainViewStablesPanel")
            && (b.name.contains("LiveMainStablesPanelButton") || b.path.contains("ScenarioLive"))
    }) {
        if click_live(b, "Open Grand Live Lessons") {
            set_status("Opening Grand Live lessons");
            return true;
        }
    }
    false
}

// ── Shared button-matching helpers ───────────────────────────────────────────

fn find_btn<'a, F: Fn(&LiveBtn) -> bool>(btns: &'a [LiveBtn], pred: F) -> Option<&'a LiveBtn> {
    btns.iter().find(|b| pred(b))
}

unsafe fn leave_training_if_open(btns: &[LiveBtn]) -> bool {
    let in_training = !bridge::all_of_class("Gallop.SingleModeMainViewTrainingFooterItem").is_empty()
        || btns
            .iter()
            .any(|b| b.path.contains("TrainingFooter") || b.path.contains("TrainingMenu/Button"));
    if !in_training {
        return false;
    }
    if let Some(b) = find_btn(btns, |b| {
        b.name == "BackButton"
            && (b.path.contains("FooterBackButton")
                || b.path.contains("SingleMode")
                || b.path.contains("CommonFooter"))
    }) {
        if click_live(b, "Back from Training") {
            set_status("Returning from Training to Home");
            return true;
        }
    }
    false
}

unsafe fn find_any_paddock() -> Option<*mut c_void> {
    bridge::first_of_class("Gallop.SingleModeScenarioVenusScenarioRacePaddockViewController")
        .or_else(|| bridge::first_of_class("Gallop.SingleModePaddockViewController"))
}

unsafe fn click_race_result_cutin(btns: &[LiveBtn]) -> bool {
    if let Some(b) = find_btn(btns, |b| {
        let pl = b.path.to_ascii_lowercase();
        let nl = b.name.to_ascii_lowercase();
        (pl.contains("resultcutin") || pl.contains("teamstadiumresultcutin"))
            && (nl == "tapbutton" || nl.contains("tap") || nl.contains("next"))
    }) {
        if press_or_click_live(b, "View Results Cut-in") {
            set_status("Advancing View Results cut-in");
            return true;
        }
    }
    false
}

unsafe fn click_post_race_next(btns: &[LiveBtn]) -> bool {
    if click_race_result_cutin(btns) {
        return true;
    }
    if let Some(b) = find_btn(btns, |b| {
        let nl = b.name.to_ascii_lowercase();
        let pl = b.path.to_ascii_lowercase();
        (pl.contains("result") || pl.contains("race") || pl.contains("reward"))
            && (nl.contains("next")
                || nl.contains("close")
                || nl == "buttonnext"
                || nl == "screentap")
            && !nl.contains("continue")
            && !nl.contains("clock")
            && !nl.contains("retry")
    }) {
        if click_live(b, "Race Result Next") {
            set_status("Advancing race result");
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DialogSide {
    Left,
    Right,
}

fn has_play_dialog(btns: &[LiveBtn], needle: &str) -> bool {
    let lo = needle.to_ascii_lowercase();
    btns.iter()
        .any(|b| b.path.contains("DialogCanvas") && b.path.to_ascii_lowercase().contains(&lo))
}

fn play_dialog_footer_buttons(btns: &[LiveBtn]) -> Vec<&LiveBtn> {
    btns.iter()
        .filter(|b| {
            b.path.contains("DialogCanvas")
                && (b.path.contains("/Footer/Buttons/")
                    || b.name.contains("ButtonRight")
                    || b.name.contains("ButtonLeft")
                    || b.name.contains("ButtonCenter")
                    || b.name.contains("RightButton")
                    || b.name.contains("LeftButton")
                    || b.name.contains("OkButton")
                    || b.name.contains("CloseButton")
                    || b.name.contains("CancelButton"))
        })
        .collect()
}

fn has_any_play_dialog_buttons(btns: &[LiveBtn]) -> bool {
    !play_dialog_footer_buttons(btns).is_empty()
}

/// True if any play-pane modal (`DialogManager.get_IsShowDialog()`, `DialogCommon(Clone)`,
/// `InputBlock`, or Goddess Wisdom Flash) is currently active OR closed less than
/// `DIALOG_CLOSE_SETTLE_MS` ago. Prevents clicking Home buttons (`TrainingButton`, `RaceButton`,
/// etc.) while `DialogManager` is still closing/unblurring, which can permanently softlock the
/// camera blur and training footer lock!
unsafe fn has_open_play_dialog(btns: &[LiveBtn]) -> bool {
    let now = now_ms();
    let btn_modal = btns.iter().any(|b| {
        b.path.contains("DialogCanvas")
            && !is_right_sidebar_path(&b.path)
            && (b.path.contains("DialogCommon") || b.name == "InputBlock")
    });
    if btn_modal || bridge::is_show_dialog() || bridge::has_venus_flash_playing() {
        LAST_DIALOG_SEEN_MS.store(now, Ordering::Relaxed);
        return true;
    }
    let last = LAST_DIALOG_SEEN_MS.load(Ordering::Relaxed);
    last > 0 && now < last.saturating_add(DIALOG_CLOSE_SETTLE_MS)
}

/// True if `class_name` has at least one active instance inside a play-pane `DialogCommon(Clone)`.
unsafe fn has_active_play_dialog_class(class_name: &str) -> bool {
    for comp in bridge::all_of_class(class_name) {
        if let Some(dlg_root) = bridge::dialog_common_root(comp) {
            let root_path = bridge::object_path(dlg_root);
            if !root_path.is_empty() && !is_right_sidebar_path(&root_path) {
                return true;
            }
        }
    }
    false
}

fn click_single_info_dialog(btns: &[LiveBtn]) -> bool {
    let footer = play_dialog_footer_buttons(btns);
    if footer.len() == 1 {
        let b = footer[0];
        if click_live(b, "Dismiss Info Dialog") {
            set_status("Dismissing popup");
            return true;
        }
    }
    // Full-screen WithoutFrame info banners (e.g. Goal Cleared / GM Race Schedule popup)
    if let Some(b) = find_btn(btns, |b| {
        b.path.contains("DialogCanvas")
            && b.path.contains("WithoutFrame")
            && b.name == "ButtonCommon"
            && (b.path.contains("DialogSingleModeRouteClear")
                || b.path.contains("DialogSingleModeScenarioVenusScenarioRaceList"))
    }) {
        if click_live(b, "Dismiss Banner Dialog") {
            set_status("Dismissing banner popup");
            return true;
        }
    }
    false
}

/// Click the Left or Right footer button belonging strictly to `class_name`'s own enclosing
/// `DialogCommon(Clone)`. Returns `false` if `class_name` is not open or has no live footer
/// button under its own `DialogCommon(Clone)` (never clicks a buried or unrelated dialog!).
unsafe fn click_dialog_btn_for_class(
    class_name: &str,
    btns: &[LiveBtn],
    side: DialogSide,
    label: &str,
) -> bool {
    let comps = bridge::all_of_class(class_name);
    if comps.is_empty() {
        return false;
    }
    let all_footer = play_dialog_footer_buttons(btns);
    if all_footer.is_empty() {
        return false;
    }
    let forefront_tf = bridge::forefront_dialog_transform();
    for comp in comps {
        let Some(dlg_root) = bridge::dialog_common_root(comp) else {
            continue;
        };
        // If DialogManager reports a forefront dialog, ONLY click if THIS dialog IS the forefront
        // (never click a dialog that is behind another dialog or still mid-push/mid-close!).
        if let Some(ff_tf) = forefront_tf {
            if dlg_root != ff_tf {
                continue;
            }
        }
        let root_path = bridge::object_path(dlg_root);
        if root_path.is_empty() || is_right_sidebar_path(&root_path) {
            continue;
        }
        let scoped: Vec<&LiveBtn> = all_footer
            .iter()
            .copied()
            .filter(|b| bridge::is_same_or_descendant_depth(b.ptr as *mut c_void, dlg_root, 14))
            .collect();
        if scoped.is_empty() {
            continue;
        }
        if pick_and_click_footer(&scoped, side, label) {
            return true;
        }
    }
    false
}

fn pick_and_click_footer(footer: &[&LiveBtn], side: DialogSide, label: &str) -> bool {
    if footer.is_empty() {
        return false;
    }
    let chosen = footer
        .iter()
        .find(|b| {
            let nl = b.name.to_ascii_lowercase();
            match side {
                DialogSide::Right => {
                    nl.contains("right")
                        || nl.contains("ok")
                        || nl.contains("decide")
                        || nl.contains("yes")
                        || nl.contains("confirm")
                        || nl.contains("center")
                }
                DialogSide::Left => {
                    nl.contains("left")
                        || nl.contains("cancel")
                        || nl.contains("close")
                        || nl.contains("no")
                }
            }
        })
        .or_else(|| match side {
            DialogSide::Right => footer.last(),
            DialogSide::Left => footer.first(),
        });
    if let Some(b) = chosen {
        return click_live(b, label);
    }
    false
}

fn click_play_dialog_btn(btns: &[LiveBtn], side: DialogSide, label: &str) -> bool {
    let footer = play_dialog_footer_buttons(btns);
    pick_and_click_footer(&footer, side, label)
}

/// Find the main clickable `ButtonCommon` under a list-item MonoBehaviour (`parent_comp`).
/// Always prefers the row's background/frame button (`Bg` / `BaseFrame`) over portrait or info
/// icons (like `CharacterButton(Clone)` inside `DialogSingleModeOutingPartnerSelectItem`).
unsafe fn find_button_under_component<'a>(
    btns: &'a [LiveBtn],
    parent_comp: *mut c_void,
) -> Option<&'a LiveBtn> {
    let parent_tf = bridge::component_transform(parent_comp)?;
    let matches: Vec<&'a LiveBtn> = btns
        .iter()
        .filter(|b| bridge::is_same_or_descendant(b.ptr as *mut c_void, parent_tf))
        .collect();
    matches
        .iter()
        .copied()
        .find(|b| b.name == "Bg" || b.name == "BaseFrame")
        .or_else(|| {
            matches.iter().copied().find(|b| {
                let nl = b.name.to_ascii_lowercase();
                !nl.contains("characterbutton")
                    && !nl.contains("info")
                    && !nl.contains("detail")
                    && !nl.contains("trophy")
            })
        })
        .or_else(|| matches.first().copied())
}

// ── IL2CPP bridge helpers (main thread only) ─────────────────────────────────

mod bridge {
    use super::*;

    fn plausible(p: *mut c_void) -> bool {
        let v = p as usize;
        v >= 0x10000 && v < 0x0000_8000_0000_0000
    }

    pub unsafe fn method_on_instance(obj: *mut c_void, name: &str, argc: i32) -> il2cpp::Method {
        if !plausible(obj) {
            return std::ptr::null_mut();
        }
        let mut k = il2cpp::object_class(obj as il2cpp::Object);
        for _ in 0..16 {
            if k.is_null() {
                break;
            }
            let m = il2cpp::method(k, name, argc);
            if !m.is_null() {
                return m;
            }
            k = il2cpp::class_parent(k);
        }
        std::ptr::null_mut()
    }

    fn find_objects_method() -> il2cpp::Method {
        static M: OnceLock<usize> = OnceLock::new();
        let ptr = *M.get_or_init(|| {
            let k = il2cpp::class("UnityEngine.Object");
            if k.is_null() {
                0
            } else {
                il2cpp::method(k, "FindObjectsOfType", 1) as usize
            }
        });
        ptr as il2cpp::Method
    }

    fn cached_type_object(class_name: &str) -> il2cpp::Object {
        static CACHE: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();
        let m = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(g) = m.lock() {
            if let Some(&v) = g.get(class_name) {
                return v as il2cpp::Object;
            }
        }
        let k = il2cpp::class(class_name);
        let ty = if k.is_null() {
            std::ptr::null_mut()
        } else {
            il2cpp::type_object(k)
        };
        if let Ok(mut g) = m.lock() {
            g.insert(class_name.to_string(), ty as usize);
        }
        ty
    }

    pub unsafe fn all_of_class(class_name: &str) -> Vec<*mut c_void> {
        let f = find_objects_method();
        let ty = cached_type_object(class_name);
        if f.is_null() || ty.is_null() {
            return Vec::new();
        }
        let mut args = [ty as *mut c_void];
        let (arr, exc) = il2cpp::runtime_invoke_exc(f, std::ptr::null_mut(), &mut args);
        if !exc.is_null() || arr.is_null() {
            return Vec::new();
        }
        let n = crate::htt_il2cpp::array_len(arr as *mut _);
        if n == 0 || n > 1024 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let elem = *((arr as usize + 0x20 + i * 8) as *const *mut c_void);
            if plausible(elem) {
                out.push(elem);
            }
        }
        out
    }

    pub unsafe fn first_of_class(class_name: &str) -> Option<*mut c_void> {
        all_of_class(class_name).into_iter().next()
    }

    /// True when Umamusume's play-pane `Gallop.DialogManager.get_IsShowDialog()` is active
    /// (stays true until the modal's close animation & camera blur fade have actually finished).
    pub unsafe fn is_show_dialog() -> bool {
        let k_dm = il2cpp::class("Gallop.DialogManager");
        if k_dm.is_null() {
            return false;
        }
        let m = il2cpp::method(k_dm, "get_IsShowDialog", 0);
        if m.is_null() {
            return false;
        }
        let (ret, exc) = il2cpp::runtime_invoke_exc(m, std::ptr::null_mut(), &mut []);
        exc.is_null() && unbox_i64(ret).unwrap_or(0) != 0
    }

    /// True while the Grand Masters Goddess Wisdom activation Flash overlay is playing.
    pub unsafe fn has_venus_flash_playing() -> bool {
        first_of_class("Gallop.PartsSingleModeScenarioVenusSpiritTreeFlashPlayer").is_some()
            || first_of_class("Gallop.PartsSingleModeScenarioVenusGetSpiritFlashPlayer").is_some()
    }

    /// Transform of `Gallop.DialogManager.GetForeFrontDialog()` (the topmost active `DialogCommon`),
    /// if any play-pane dialog is currently forefront.
    pub unsafe fn forefront_dialog_transform() -> Option<*mut c_void> {
        let k_dm = il2cpp::class("Gallop.DialogManager");
        if k_dm.is_null() {
            return None;
        }
        let m = il2cpp::method(k_dm, "GetForeFrontDialog", 0);
        if m.is_null() {
            return None;
        }
        let (ret, exc) = il2cpp::runtime_invoke_exc(m, std::ptr::null_mut(), &mut []);
        if !exc.is_null() || !plausible(ret as *mut c_void) {
            return None;
        }
        component_transform(ret as *mut c_void)
    }

    pub unsafe fn check_danger_screens() -> Option<String> {
        check_danger_screens_scoped(false, false)
    }

    pub unsafe fn check_danger_screens_scoped(
        allow_skill_screen: bool,
        allow_retire_dialog: bool,
    ) -> Option<String> {
        let k_dm = il2cpp::class("Gallop.DialogManager");
        if !k_dm.is_null() {
            let m_err = il2cpp::method(k_dm, "get_IsShowErrorDialog", 0);
            if !m_err.is_null() {
                let (ret, exc) = il2cpp::runtime_invoke_exc(m_err, std::ptr::null_mut(), &mut []);
                if exc.is_null() && unbox_i64(ret).unwrap_or(0) != 0 {
                    return Some("Game error dialog open".into());
                }
            }
        }
        for cls in [
            "Gallop.DialogSingleModeRouteContinue",
            "Gallop.DialogSingleModeScenarioVenusScenarioRaceContinue",
            "Gallop.DialogSingleModeScenarioFreeRaceContinue",
            "Gallop.DialogSingleModeScenarioTeamRaceContinue",
        ] {
            if first_of_class(cls).is_some() {
                return Some("Alarm Clock / Continue dialog — decide manually".into());
            }
        }
        if !allow_skill_screen && first_of_class("Gallop.SingleModeSkillLearningViewController").is_some() {
            return Some("Skill Learning screen open".into());
        }
        if !allow_retire_dialog
            && (first_of_class("Gallop.DialogSingleModeDeleteConfirm").is_some()
                || first_of_class("Gallop.DialogDecideRetire").is_some())
        {
            return Some("Retire confirmation dialog open".into());
        }
        None
    }

    pub unsafe fn component_transform(comp: *mut c_void) -> Option<*mut c_void> {
        if !plausible(comp) {
            return None;
        }
        let tf = invoke0(comp, il2cpp::object_class(comp as il2cpp::Object), "get_transform");
        plausible(tf).then_some(tf)
    }

    /// True if `child_comp` sits on `ancestor_tf` or up to `max_depth` levels underneath it.
    pub unsafe fn is_same_or_descendant_depth(
        child_comp: *mut c_void,
        ancestor_tf: *mut c_void,
        max_depth: usize,
    ) -> bool {
        let Some(mut tf) = component_transform(child_comp) else {
            return false;
        };
        for _ in 0..max_depth {
            if tf == ancestor_tf {
                return true;
            }
            if !plausible(tf) {
                return false;
            }
            tf = invoke0(tf, il2cpp::object_class(tf as il2cpp::Object), "get_parent");
        }
        false
    }

    /// True if `child_comp` sits on `ancestor_tf` or up to 8 levels underneath it.
    pub unsafe fn is_same_or_descendant(child_comp: *mut c_void, ancestor_tf: *mut c_void) -> bool {
        is_same_or_descendant_depth(child_comp, ancestor_tf, 8)
    }

    /// Walk up from a dialog content MonoBehaviour to its enclosing `DialogCommon(Clone)` Transform.
    pub unsafe fn dialog_common_root(comp: *mut c_void) -> Option<*mut c_void> {
        let mut tf = component_transform(comp)?;
        for _ in 0..14 {
            if !plausible(tf) {
                return None;
            }
            let k = il2cpp::object_class(tf as il2cpp::Object);
            let name = plain_string(invoke0(tf, k, "get_name"));
            if name.starts_with("DialogCommon") {
                return Some(tf);
            }
            tf = invoke0(tf, k, "get_parent");
        }
        None
    }

    /// Collect all `TextCommon.get_text()` strings that are descendants of `parent_comp`.
    pub unsafe fn descendant_texts(parent_comp: *mut c_void, all_texts: &[*mut c_void]) -> String {
        let Some(parent_tf) = component_transform(parent_comp) else {
            return String::new();
        };
        let mut parts = Vec::new();
        for &tc in all_texts {
            if is_same_or_descendant(tc, parent_tf) {
                let k = il2cpp::object_class(tc as il2cpp::Object);
                let s = plain_string(invoke0(tc, k, "get_text"));
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed.to_string());
                }
            }
        }
        parts.join(" ")
    }

    pub unsafe fn race_list_item_program_id(item: *mut c_void) -> Option<i64> {
        let k = il2cpp::object_class(item as il2cpp::Object);
        let prog = invoke0(item, k, "get_Program");
        if !plausible(prog) {
            return None;
        }
        let pk = il2cpp::object_class(prog as il2cpp::Object);
        for getter in ["get_Id", "get_ProgramId", "get_id"] {
            let val = invoke0(prog, pk, getter);
            if let Some(id) = unbox_i64(val) {
                if id > 0 {
                    return Some(id);
                }
            }
        }
        for field in ["Id", "id", "_id", "ProgramId"] {
            if let Some(off) = il2cpp::field_offset(pk, field) {
                let id = *((prog as usize + off) as *const i32) as i64;
                if id > 0 {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Scroll the active `SingleModeRaceEntryView` race list `ScrollRect` to normalized vertical
    /// position `norm_pos` (`1.0` = top, `0.0` = bottom).
    pub unsafe fn scroll_race_entry_list(norm_pos: f32) -> bool {
        let mut target: Option<*mut c_void> = None;
        let mut fallback: Option<*mut c_void> = None;
        for cls in ["UnityEngine.UI.ScrollRect", "Gallop.ScrollRectEx"] {
            for sr in all_of_class(cls) {
                let path = object_path(sr);
                if path.is_empty()
                    || is_right_sidebar_path(&path)
                    || !path.contains("SingleModeRaceEntryView")
                {
                    continue;
                }
                if path.contains("BottomList") || path.contains("ScrollView") {
                    target = Some(sr);
                    break;
                }
                if fallback.is_none() {
                    fallback = Some(sr);
                }
            }
            if target.is_some() {
                break;
            }
        }
        let Some(sr) = target.or(fallback) else {
            return false;
        };
        let m = method_on_instance(sr, "set_verticalNormalizedPosition", 1);
        if m.is_null() {
            return false;
        }
        let mut pos = norm_pos.clamp(0.0, 1.0);
        let mut args = [&mut pos as *mut f32 as *mut c_void];
        let (_, exc) = il2cpp::runtime_invoke_exc(m, sr as il2cpp::Object, &mut args);
        exc.is_null()
    }

    pub unsafe fn sibling_index(component: *mut c_void) -> Option<i32> {
        sibling_index_up(component, 0)
    }

    pub unsafe fn sibling_index_up(component: *mut c_void, levels: usize) -> Option<i32> {
        let mut tf = component_transform(component)?;
        for _ in 0..levels {
            tf = invoke0(tf, il2cpp::object_class(tf as il2cpp::Object), "get_parent");
            if !plausible(tf) {
                return None;
            }
        }
        let k = il2cpp::object_class(tf as il2cpp::Object);
        let m = il2cpp::method(k, "GetSiblingIndex", 0);
        if m.is_null() {
            return None;
        }
        let (r, exc) = il2cpp::runtime_invoke_exc(m, tf as il2cpp::Object, &mut []);
        if !exc.is_null() || r.is_null() {
            return None;
        }
        Some(*((r as usize + 0x10) as *const i32))
    }

    pub unsafe fn object_path(component: *mut c_void) -> String {
        let Some(mut tf) = component_transform(component) else {
            return String::new();
        };
        let mut parts = Vec::new();
        for _ in 0..12 {
            if !plausible(tf) {
                break;
            }
            let k = il2cpp::object_class(tf as il2cpp::Object);
            parts.push(plain_string(invoke0(tf, k, "get_name")));
            tf = invoke0(tf, k, "get_parent");
        }
        parts.reverse();
        parts.join("/")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sweepy::format_decision;
    use serde_json::json;

    #[test]
    fn manual_pause_gate_catches_alarm_clock_and_manual_screens() {
        assert!(manual_pause_reason(&AdviceAction::ManualPause {
            reason: "BUY SKILLS (3)".into()
        })
        .is_some());
        assert!(manual_pause_reason(&AdviceAction::RacePrediction {
            predicted_rank: 4,
            clock_limit: 1,
            alarm_clock: true,
        })
        .is_some());
        assert!(manual_pause_reason(&AdviceAction::RacePrediction {
            predicted_rank: 1,
            clock_limit: 1,
            alarm_clock: false,
        })
        .is_none());
        assert!(manual_pause_reason(&AdviceAction::Training {
            facility_idx: 0,
            command_id: 101,
            is_summer: false,
        })
        .is_none());
        assert!(manual_pause_reason(&AdviceAction::Wisdom).is_none());
    }

    #[test]
    fn right_sidebar_paths_are_excluded() {
        assert!(is_right_sidebar_path(
            "UIManager/SteamUIManager(Clone)/RightUIRoot/GameCanvas/DialogCanvas/MenuRoot/JukeBoxRoot/LikeButton"
        ));
        assert!(is_right_sidebar_path(
            "RightDialogBaseRoot/RightDialogCanvas/DialogCommonSteam(Clone)/Footer/Buttons/ButtonCenter"
        ));
        assert!(!is_right_sidebar_path(
            "Gallop.GameSystem/SystemManagerRoot/SystemSingleton/UIManager/GameCanvas/MainCanvas/SingleModeMainView(Clone)/ContentsRoot/Bottom/SingleModeMainViewStablesPanel/Top/TrainingButton"
        ));
        assert!(!is_right_sidebar_path(
            "Gallop.GameSystem/SystemManagerRoot/SystemSingleton/UIManager/GameCanvas/MainCanvas/StoryView(Clone)/ContentsRoot/Choice/StoryViewChoiceButton01"
        ));
    }

    #[test]
    fn format_decision_emits_typed_actions_for_gm_flows() {
        let state = json!({
            "chara_info": { "turn": 24, "scenario_id": 5 },
            "venus_data_set": {
                "venus_spirit_active_effect_info_array": [{ "chara_id": 9040 }]
            },
            "unchecked_event_array": [{
                "event_id": 1001,
                "story_id": 501001510,
                "event_contents_info": {
                    "choice_array": [{ "select_index": 1 }, { "select_index": 2 }]
                }
            }]
        });

        let train = format_decision(
            &json!({"op": "rpc_step", "params": {"endpoint": "/single_mode/exec_command", "payload": {"command_id": 101}}}),
            &state,
            false,
        );
        assert_eq!(
            train.action,
            AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            }
        );

        let wisdom = format_decision(
            &json!({"op": "rpc_step", "params": {"endpoint": "/single_mode_venus/spirit_use", "payload": {}}}),
            &state,
            false,
        );
        assert_eq!(wisdom.action, AdviceAction::Wisdom);

        let outing = format_decision(
            &json!({"op": "rpc_step", "params": {"endpoint": "/single_mode/exec_command", "payload": {"command_id": 390, "select_id": 2002}}}),
            &state,
            false,
        );
        assert_eq!(
            outing.action,
            AdviceAction::Outing {
                is_pal: true,
                select_id: 2002,
                is_summer: false,
            }
        );

        let choice = format_decision(
            &json!({"op": "rpc_step", "params": {"endpoint": "/single_mode/check_event", "payload": {"choice_number": 2}}}),
            &state,
            false,
        );
        assert_eq!(
            choice.action,
            AdviceAction::EventChoice {
                slot: 2,
                choice_count: 2,
            }
        );

        let vrace = format_decision(
            &json!({"op": "venus_race_macro", "params": {"phase": "entry", "running_style": 1}}),
            &state,
            true,
        );
        assert_eq!(
            vrace.action,
            AdviceAction::VenusRace {
                phase: "entry".into(),
                running_style: 1,
            }
        );

        let finish = format_decision(&json!({"op": "terminal_finish", "params": {}}), &state, false);
        assert!(manual_pause_reason(&finish.action).is_some());
    }

    #[test]
    fn race_continue_handover_catches_gm_losses_and_failed_goals() {
        let gm_action = AdviceAction::VenusRace {
            phase: "start".into(),
            running_style: 3,
        };
        // Grand Masters Growth/WBC/SWBC/Final P2 with retries left -> MUST pause & hand over!
        assert!(race_continue_pause_reason(true, true, 2, 3, &gm_action, true).is_some());
        // Even if AdviceAction already switched to RaceEnd/RacePrediction, `in_venus_race` still catches P2!
        assert!(race_continue_pause_reason(
            true,
            true,
            2,
            3,
            &AdviceAction::RaceEnd { result_rank: 2 },
            true
        )
        .is_some());
        // Won 1st place -> never pause
        assert!(race_continue_pause_reason(true, true, 1, 3, &gm_action, true).is_none());
        // Retries exhausted (`continues == 0`) -> don't pause (avoids Carat purchase prompt)
        assert!(race_continue_pause_reason(true, true, 2, 0, &gm_action, true).is_none());
        // Normal career goal (Top 3): P2 passes goal -> don't pause; P4 fails goal -> MUST pause!
        let top3_goal = AdviceAction::Race {
            phase: "start".into(),
            program_id: 1001,
            race_name: "Arima Kinen".into(),
            running_style: 3,
            mandatory: true,
            clock_limit: 3,
        };
        assert!(race_continue_pause_reason(true, true, 2, 3, &top3_goal, false).is_none());
        assert!(race_continue_pause_reason(true, true, 4, 3, &top3_goal, false).is_some());
    }

    #[test]
    fn autoplay_defaults_off_and_toggles_cleanly() {
        set_enabled(false, "test reset");
        assert!(!is_enabled());
        set_enabled(true, "test on");
        assert!(is_enabled());
        set_enabled(false, "test pause");
        assert!(!is_enabled());
        assert!(status().contains("test pause"));
    }

    #[test]
    fn auto_loop_finish_filter_and_high_roll_guard_are_safe() {
        // Safe finish buttons allowed
        assert!(is_safe_finish_button_path("NextButton", "GameCanvas/SingleModeResultView/NextButton"));
        assert!(is_safe_finish_button_path("CompleteButton", "GameCanvas/SingleModeConfirmCompleteView/CompleteButton"));
        assert!(is_safe_finish_button_path("ButtonRight", "DialogCanvas/DialogCommon/ButtonRight"));
        // Dangerous Carat / Reroll / Transfer / Continue / Left / Cancel buttons MUST be rejected!
        assert!(!is_safe_finish_button_path("RerollButton", "GameCanvas/FactorResult/RerollButton"));
        assert!(!is_safe_finish_button_path("ButtonRight", "DialogCanvas/DialogChangeFactor/ButtonRight"));
        assert!(!is_safe_finish_button_path("ButtonRight", "DialogCanvas/DialogRecoverTp/ButtonRight"));
        assert!(!is_safe_finish_button_path("ButtonRight", "DialogCanvas/DialogPurchaseJewel/ButtonRight"));
        assert!(!is_safe_finish_button_path("ContinueButton", "GameCanvas/RaceResult/ContinueButton"));
        assert!(!is_safe_finish_button_path("ButtonLeft", "DialogCanvas/DialogCommon/ButtonLeft"));
        assert!(!is_safe_finish_button_path("TransferButton", "GameCanvas/VeteranBox/TransferButton"));

        // High-Roll Ace Pause Guard checks
        let cfg = crate::sweepy::SweepyConfig::default();
        let high_roll = json!({
            "chara_info": {
                "speed": 1440, "stamina": 1200, "power": 1120, "guts": 880, "wiz": 1120,
                "skill_point": 2600, "chara_effect_id_array": []
            },
            "venus_data_set": {
                "venus_chara_info_array": [
                    {"chara_id": 9040, "venus_level": 5},
                    {"chara_id": 9041, "venus_level": 3},
                    {"chara_id": 9042, "venus_level": 3}
                ]
            }
        });
        assert!(crate::sweepy::is_high_roll_ace_guard(&high_roll, &cfg).is_some());

        // Same high stats WITHOUT FCM 3/3/3 (Blue Lv2) -> NOT a keeper CM ace, safe to auto-loop!
        let no_fcm = json!({
            "chara_info": {
                "speed": 1440, "stamina": 1200, "power": 1120, "guts": 880, "wiz": 1120,
                "skill_point": 2600, "chara_effect_id_array": []
            },
            "venus_data_set": {
                "venus_chara_info_array": [
                    {"chara_id": 9040, "venus_level": 5},
                    {"chara_id": 9041, "venus_level": 2},
                    {"chara_id": 9042, "venus_level": 3}
                ]
            }
        });
        assert!(crate::sweepy::is_high_roll_ace_guard(&no_fcm, &cfg).is_none());

        // Mediocre UG8 run with FCM 3/3/3 -> safe to auto-loop!
        let mediocre = json!({
            "chara_info": {
                "speed": 1280, "stamina": 1200, "power": 1080, "guts": 820, "wiz": 1010,
                "skill_point": 2360, "chara_effect_id_array": []
            },
            "venus_data_set": {
                "venus_chara_info_array": [
                    {"chara_id": 9040, "venus_level": 5},
                    {"chara_id": 9041, "venus_level": 3},
                    {"chara_id": 9042, "venus_level": 3}
                ]
            }
        });
        assert!(crate::sweepy::is_high_roll_ace_guard(&mediocre, &cfg).is_none());

        // Ramonu Velocity-skill classification checks (icon_id 20011/20012/20013/20016 only!)
        assert!(crate::skill_advisor::is_velocity_skill(200332)); // Corner Adept ○ (20011)
        assert!(crate::skill_advisor::is_velocity_skill(200512)); // Homestretch Haste (20011)
        assert!(crate::skill_advisor::is_velocity_skill(110671)); // Rain Cloud Bolt Satono unique (20013)
        assert!(!crate::skill_advisor::is_velocity_skill(200012)); // Right-Handed ○ green (10011)
        assert!(!crate::skill_advisor::is_velocity_skill(200352)); // Corner Recovery ○ recovery (20021)
        assert!(!crate::skill_advisor::is_velocity_skill(200333)); // Corner Adept × purple debuff (20014)
    }

    #[test]
    fn normalize_race_name_handles_apostrophes_and_whitespace() {
        assert_eq!(
            normalize_race_name("JBC Ladies\u{2019} Classic"),
            normalize_race_name("JBC Ladies' Classic")
        );
        assert_eq!(
            normalize_race_name("  JBC\t Ladies\u{2018}   Classic  "),
            "jbc ladies' classic"
        );
        assert_eq!(normalize_race_name("  Keisei   Hai "), "keisei hai");
        assert_eq!(normalize_race_name("   "), "");
    }

    #[test]
    fn voluntary_race_matcher_handles_rotating_jbc_venues_and_priority() {
        let cat = crate::sweepy::catalog::catalog();

        // JBC Classic scheduled as 1026 (Oi) must match every rotating-venue program_id via catalog name!
        for &alt_pid in &[1112_i64, 1115, 1118, 1132] {
            let items = [Some(1001), Some(alt_pid), Some(1002)];
            let hit = match_race_list_item(1026, "JBC Classic", &items, |_| String::new(), cat)
                .unwrap_or_else(|| panic!("expected JBC Classic alias match for pid={alt_pid}"));
            assert_eq!(hit.0, 1);
            assert_eq!(hit.1, alt_pid);
            assert_eq!(hit.3, RaceMatchKind::CatalogNameAlias);
        }

        // Empty race_name with advised program_id=1026 resolves "JBC Classic" from catalog and still matches 1112!
        let items = [Some(1112)];
        let hit = match_race_list_item(1026, "", &items, |_| String::new(), cat)
            .expect("empty race_name should resolve from catalog and match rotating venue 1112");
        assert_eq!(hit.0, 0);
        assert_eq!(hit.1, 1112);
        assert_eq!(hit.3, RaceMatchKind::CatalogNameAlias);

        // Exact program_id match takes strict priority over an earlier alias row!
        let both = [Some(1112), Some(1026)];
        let exact = match_race_list_item(1026, "JBC Classic", &both, |_| String::new(), cat)
            .expect("exact program_id should match");
        assert_eq!(exact.0, 1);
        assert_eq!(exact.1, 1026);
        assert_eq!(exact.3, RaceMatchKind::ExactProgramId);

        // JBC Sprint (1025 -> 1111/1114/1117/1133) and JBC Ladies' Classic (1024 -> 1110/1113/1116/1134)
        for &alt_pid in &[1111_i64, 1114, 1117, 1133] {
            let hit = match_race_list_item(1025, "JBC Sprint", &[Some(alt_pid)], |_| String::new(), cat)
                .unwrap_or_else(|| panic!("expected JBC Sprint alias match for pid={alt_pid}"));
            assert_eq!(hit.1, alt_pid);
            assert_eq!(hit.3, RaceMatchKind::CatalogNameAlias);
        }
        for &alt_pid in &[1110_i64, 1113, 1116, 1134] {
            let hit = match_race_list_item(
                1024,
                "JBC Ladies\u{2019} Classic",
                &[Some(alt_pid)],
                |_| String::new(),
                cat,
            )
            .unwrap_or_else(|| panic!("expected JBC Ladies' Classic alias match for pid={alt_pid}"));
            assert_eq!(hit.1, alt_pid);
            assert_eq!(hit.3, RaceMatchKind::CatalogNameAlias);
        }

        // Priority 3: descendant text fallback when program_id is absent/unmatched
        let texts = ["Some Other Race", "Keisei Hai 2000m"];
        let fallback = match_race_list_item(
            999_999,
            "Keisei Hai",
            &[None, None],
            |i| texts[i].to_string(),
            cat,
        )
        .expect("descendant text fallback should match");
        assert_eq!(fallback.0, 1);
        assert_eq!(fallback.3, RaceMatchKind::DescendantText);

        // Missing from currently visible slice -> returns None so autoplay steps through ScrollRect
        let not_visible = match_race_list_item(
            1050,
            "Keisei Hai",
            &[Some(1001), Some(1002)],
            |_| String::new(),
            cat,
        );
        assert!(not_visible.is_none());
    }
}
