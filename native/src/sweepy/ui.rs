//! Trackside-styled ImGui UI for the native Sweepy Advisor:
//!  - `draw_menu_panel(ui, w)`: lives inside Insert -> Gameplay -> Sweepy Advisor
//!  - `draw_hud_window(ui)`: floating in-game overlay HUD (stays visible outside Insert menu!)

use std::sync::{Mutex, OnceLock};

use hudhook::imgui::{Condition, MouseButton, StyleColor, StyleVar, Ui};

use crate::overlay::{
    accent, btn, btn_primary, chip_choice, dpi, ellipsize, help_icon, opt_chip, opt_semibold,
    panel_style, pill_toggle, status_dot, text_wrapped_colored, toggle_row, zk, BAD, BLUE, BTN_BG,
    BTN_HI, DIM, GOLD, GOOD, PINK, TEXT, WARN,
};
use crate::sweepy::autoplay;
use crate::sweepy::catalog::catalog;
use crate::sweepy::gemini;
use crate::sweepy::{
    check_brain, get_config, get_ui_snapshot, is_hud_open, reask_now, request_free_key,
    reset_session, update_config, AdviceAction, AdviceSnap, CandidateSnap, SweepyConfig,
    UiSnapshot, PARENT_FILTER_FULL_MASKS, PARENT_FILTER_ROW_WIDTHS,
};

// ── Responsive Portrait / Landscape Layout Geometry (pure, unit-tested) ─────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HudLayoutMode {
    Auto,
    Portrait,
    Landscape,
}

impl HudLayoutMode {
    pub(crate) fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "portrait" => Self::Portrait,
            "landscape" => Self::Landscape,
            _ => Self::Auto,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Portrait => "portrait",
            Self::Landscape => "landscape",
        }
    }

    pub(crate) fn to_index(self) -> usize {
        match self {
            Self::Auto => 0,
            Self::Portrait => 1,
            Self::Landscape => 2,
        }
    }

    pub(crate) fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Portrait,
            2 => Self::Landscape,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PortraitDock {
    Top,
    Mid,
    Bottom,
}

impl PortraitDock {
    pub(crate) fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "top" => Self::Top,
            "bottom" => Self::Bottom,
            _ => Self::Mid,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Mid => "mid",
            Self::Bottom => "bottom",
        }
    }

    pub(crate) fn short_label(self) -> &'static str {
        match self {
            Self::Top => "Top",
            Self::Mid => "Mid",
            Self::Bottom => "Bot",
        }
    }

    pub(crate) fn next(self) -> Self {
        match self {
            Self::Top => Self::Mid,
            Self::Mid => Self::Bottom,
            Self::Bottom => Self::Top,
        }
    }

    pub(crate) fn to_index(self) -> usize {
        match self {
            Self::Top => 0,
            Self::Mid => 1,
            Self::Bottom => 2,
        }
    }

    pub(crate) fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Top,
            2 => Self::Bottom,
            _ => Self::Mid,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PortraitHudRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// Returns true when the Sweepy HUD should render in Portrait layout.
/// In `Auto` mode, portrait is active whenever `disp_h > disp_w * 1.05`
/// (e.g. 9:16 `550x978` / `1080x1920` or 3:4 `720x960`).
pub(crate) fn is_portrait_viewport(disp_w: f32, disp_h: f32, mode: HudLayoutMode) -> bool {
    match mode {
        HudLayoutMode::Portrait => true,
        HudLayoutMode::Landscape => false,
        HudLayoutMode::Auto => disp_w > 0.0 && disp_h > disp_w * 1.05,
    }
}

/// Width-aware scale factor for Portrait HUD elements so 540px and 1080px portrait
/// windows both keep crisp, compact chrome without ballooning vertically.
pub(crate) fn portrait_hud_scale(disp_w: f32) -> f32 {
    (disp_w / 540.0).clamp(0.85, 1.45)
}

/// Clamps any HUD `[x, y]` strictly inside `[4, disp_w - w - 4]` × `[4, disp_h - h - 4]`.
pub(crate) fn clamp_hud_pos(pos: [f32; 2], size: [f32; 2], disp_w: f32, disp_h: f32) -> [f32; 2] {
    let margin = 4.0_f32;
    let max_x = (disp_w - size[0] - margin).max(margin);
    let max_y = (disp_h - size[1] - margin).max(margin);
    [pos[0].clamp(margin, max_x), pos[1].clamp(margin, max_y)]
}

/// Computes the non-obstructing Portrait HUD bounding rect for collapsed (slim 1-line pill)
/// or expanded (scrollable compact drawer) state.
///
/// Safe Umamusume Portrait dock bands (collapsed height `32..44px`, strictly `<= 52px`):
///  - `Top`:    very top bezel (`y = 4px`, ~0.4%..4.5% H)
///  - `Mid`:    upper-mid dead-space band (`y = 0.295*H`, ~29.5%..34.0% H) — below GM Goddess
///              pyramid/shards (`11%..28%`) and above center event choices (`38%..64%`)
///  - `Bottom`: very bottom edge (`y = H - h - 4px`, ~95.5%..99.6% H) — below home/training (`68%..90%`)
pub(crate) fn compute_portrait_hud_rect(
    disp_w: f32,
    disp_h: f32,
    expanded: bool,
    dock: PortraitDock,
) -> PortraitHudRect {
    let dw = disp_w.max(260.0);
    let dh = disp_h.max(240.0);
    let scale = portrait_hud_scale(dw);

    let max_avail_w = (dw - 16.0).max(260.0).min((dw - 8.0).max(160.0));
    let w = max_avail_w.min(760.0);

    let h = if expanded {
        (dh * 0.40)
            .clamp(260.0, 420.0)
            .min((dh - 16.0).max(160.0))
    } else {
        (34.0 * scale).clamp(32.0, 44.0)
    };

    let raw_x = (dw - w) * 0.5;
    let raw_y = if expanded {
        match dock {
            PortraitDock::Top => 4.0,
            PortraitDock::Mid => dh * 0.25,
            PortraitDock::Bottom => dh - h - 4.0,
        }
    } else {
        match dock {
            PortraitDock::Top => 4.0,
            PortraitDock::Mid => dh * 0.295,
            PortraitDock::Bottom => dh - h - 4.0,
        }
    };

    let [x, y] = clamp_hud_pos([raw_x, raw_y], [w, h], dw, dh);
    PortraitHudRect { x, y, w, h }
}

/// Concise 1-line action label for the collapsed Portrait pill.
pub(crate) fn short_portrait_headline(advice: &AdviceSnap) -> String {
    match &advice.action {
        AdviceAction::Training {
            facility_idx,
            is_summer,
            ..
        } => {
            let stat = ["SPD", "STA", "POW", "GUT", "WIT"]
                .get(*facility_idx)
                .copied()
                .unwrap_or("TRN");
            if *is_summer {
                format!("SUM {stat}")
            } else {
                format!("TRAIN {stat}")
            }
        }
        AdviceAction::Rest { is_summer } => {
            if *is_summer {
                "SUM REST".into()
            } else {
                "REST".into()
            }
        }
        AdviceAction::Infirmary => "INFIRMARY".into(),
        AdviceAction::Outing {
            is_pal, is_summer, ..
        } => {
            if *is_summer {
                "SUM OUT".into()
            } else if *is_pal {
                "PAL OUT".into()
            } else {
                "OUTING".into()
            }
        }
        AdviceAction::EventChoice { slot, .. } => format!("EVENT #{slot}"),
        AdviceAction::ContinueEvent => "EVENT ->".into(),
        AdviceAction::Wisdom => "WISDOM".into(),
        AdviceAction::Race { race_name, .. } => {
            if race_name.is_empty() {
                "RACE".into()
            } else {
                let short: String = race_name.chars().take(12).collect();
                format!("RACE {short}")
            }
        }
        AdviceAction::VenusRace { .. } => "GM RACE".into(),
        AdviceAction::RacePrediction {
            predicted_rank,
            alarm_clock,
            ..
        } => {
            if *alarm_clock {
                format!("P{predicted_rank} CLOCK!")
            } else {
                format!("RACE P{predicted_rank}")
            }
        }
        AdviceAction::RaceEnd { result_rank } => format!("FINISH P{result_rank}"),
        AdviceAction::ChangeRunningStyle { .. } => "STYLE".into(),
        AdviceAction::LiveConcert => "CONCERT".into(),
        AdviceAction::LiveSquare { .. } => "LESSON".into(),
        AdviceAction::Searching => "SEARCHING...".into(),
        AdviceAction::ManualPause { .. } => "PAUSED".into(),
        AdviceAction::None => {
            let hl = advice.headline.trim();
            if hl.starts_with("WAITING") {
                "WAITING".into()
            } else if hl.starts_with("SWEEPY THINKING") {
                "THINKING...".into()
            } else if hl.len() <= 16 {
                hl.to_string()
            } else {
                hl.chars().take(15).collect::<String>() + "…"
            }
        }
    }
}

// ── Run Pace / Roll Tier Palette & Pure Formatting Helpers ───────────────────

const PACE_HIGH: [f32; 4] = [0.24, 0.88, 0.56, 1.0]; // Emerald green (HIGH-ROLL)
const PACE_ON: [f32; 4] = [0.44, 0.78, 0.98, 1.0]; // Sky blue (ON PACE)
const PACE_LOW: [f32; 4] = [0.96, 0.72, 0.24, 1.0]; // Amber (LOW-ROLL)
const PACE_GLUE: [f32; 4] = [0.98, 0.34, 0.38, 1.0]; // Vivid red (GLUE / DOOR!)
const PACE_EARLY: [f32; 4] = [0.70, 0.76, 0.80, 1.0]; // Cool neutral (Early / V(s) fallback)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PaceTier {
    HighRoll,
    OnPace,
    LowRoll,
    Glue,
    Early,
    Parent,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PaceGaugeInfo {
    pub tier: PaceTier,
    pub pct: Option<i64>,
    pub is_door_alert: bool,
    pub door_reason: Option<String>,
    pub v_val: Option<f32>,
    pub dv_text: Option<String>,
    pub bond_text: Option<String>,
    pub badge_text: String,
    pub drawer_tier_text: String,
    pub color: [f32; 4],
}

fn parse_pace_detail_meta(detail: &str) -> (Option<f32>, Option<String>, Option<String>) {
    let v_val = detail
        .strip_prefix("V ")
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|tok| tok.parse::<f32>().ok())
        .filter(|v| v.is_finite());

    let dv_text = detail
        .find('(')
        .and_then(|s| detail[s + 1..].find(')').map(|e| &detail[s + 1..s + 1 + e]))
        .and_then(|inner| inner.split_whitespace().next())
        .filter(|tok| tok.starts_with('+') || tok.starts_with('-'))
        .map(str::to_string);

    let bond_text = detail
        .split('·')
        .map(str::trim)
        .find(|seg| seg.starts_with("Bond "))
        .map(str::to_string);

    (v_val, dv_text, bond_text)
}

fn compact_parent_badge(headline: &str) -> String {
    let mut parts = headline.split('·').map(str::trim);
    let _prefix = parts.next();
    let g1_part = parts.next().map(|s| s.replace(" G1", "G1"));
    let stat_part = parts.next().and_then(|s| s.split_whitespace().next());
    match (g1_part, stat_part) {
        (Some(g1), Some(st)) if !g1.is_empty() && !st.is_empty() => format!("PAR {g1} · {st}"),
        (Some(g1), _) if !g1.is_empty() => format!("PAR {g1}"),
        _ => "PARENT".into(),
    }
}

/// Parses structured live Percentile, Roll Tier (`HIGH-ROLL`, `ON PACE`, `LOW-ROLL`, `GLUE`, `PARENT`),
/// `V(s)`, `Δ vs avg`, `Bond`, and Door Alert details from `UiSnapshot`.
pub(crate) fn parse_pace_gauge(snap: &UiSnapshot) -> Option<PaceGaugeInfo> {
    if let Some(cp) = &snap.telemetry.pace_checkpoint {
        let (v_cp, dv_text, bond_text) = parse_pace_detail_meta(&cp.detail);
        let v_val = v_cp
            .or(snap.decision_meta.projected_value)
            .filter(|v| v.is_finite());

        if cp.verdict == "parent" {
            let v_from_detail = cp
                .detail
                .split('·')
                .map(str::trim)
                .find_map(|seg| seg.strip_prefix("V "))
                .and_then(|tok| tok.split_whitespace().next())
                .and_then(|tok| tok.parse::<f32>().ok())
                .filter(|v| v.is_finite());
            return Some(PaceGaugeInfo {
                tier: PaceTier::Parent,
                pct: None,
                is_door_alert: false,
                door_reason: None,
                v_val: v_val.or(v_from_detail),
                dv_text: None,
                bond_text,
                badge_text: compact_parent_badge(&cp.headline),
                drawer_tier_text: cp.headline.clone(),
                color: PACE_ON,
            });
        }
        let is_nn_pace = cp.detail.starts_with("V ") && (1..=99).contains(&cp.effective_gap);
        let is_door_alert = cp.verdict == "restart";
        let door_reason = if is_door_alert {
            let trimmed = cp
                .headline
                .strip_prefix("DOOR?")
                .unwrap_or(&cp.headline)
                .trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        } else {
            None
        };

        if is_nn_pace {
            let pct = cp.effective_gap.clamp(1, 99);
            let (tier, badge_text, drawer_tier_text, color) = match cp.verdict.as_str() {
                "early" => {
                    let b = v_val
                        .map(|v| format!("V {v:.1}"))
                        .unwrap_or_else(|| format!("T{}", cp.checkpoint_turn));
                    (
                        PaceTier::Early,
                        b,
                        format!("EARLY T{}", cp.checkpoint_turn),
                        PACE_EARLY,
                    )
                }
                "restart" => {
                    if pct <= 12 {
                        (
                            PaceTier::Glue,
                            format!("Bot {pct}% GLUE!"),
                            format!("BOT {pct}% GLUE!"),
                            PACE_GLUE,
                        )
                    } else {
                        let d_lbl = door_reason
                            .as_deref()
                            .map(|r| format!("DOOR! {r}"))
                            .unwrap_or_else(|| "DOOR! GLUE".into());
                        (PaceTier::Glue, "DOOR!".into(), d_lbl, PACE_GLUE)
                    }
                }
                "ahead" => {
                    let top = (100 - pct).max(1);
                    (
                        PaceTier::HighRoll,
                        format!("Top {top}% HIGH"),
                        format!("TOP {top}% HIGH-ROLL"),
                        PACE_HIGH,
                    )
                }
                "behind" => {
                    if pct <= 10 {
                        (
                            PaceTier::Glue,
                            format!("Bot {pct}% GLUE!"),
                            format!("BOT {pct}% GLUE!"),
                            PACE_GLUE,
                        )
                    } else {
                        (
                            PaceTier::LowRoll,
                            format!("Bot {pct}% LOW"),
                            format!("BOT {pct}% LOW-ROLL"),
                            PACE_LOW,
                        )
                    }
                }
                _ => {
                    if pct >= 80 {
                        let top = (100 - pct).max(1);
                        (
                            PaceTier::HighRoll,
                            format!("Top {top}% HIGH"),
                            format!("TOP {top}% HIGH-ROLL"),
                            PACE_HIGH,
                        )
                    } else if pct <= 10 {
                        (
                            PaceTier::Glue,
                            format!("Bot {pct}% GLUE!"),
                            format!("BOT {pct}% GLUE!"),
                            PACE_GLUE,
                        )
                    } else if pct <= 25 {
                        (
                            PaceTier::LowRoll,
                            format!("Bot {pct}% LOW"),
                            format!("BOT {pct}% LOW-ROLL"),
                            PACE_LOW,
                        )
                    } else {
                        (
                            PaceTier::OnPace,
                            format!("{pct}% PACE"),
                            format!("{pct}% ON PACE"),
                            PACE_ON,
                        )
                    }
                }
            };

            return Some(PaceGaugeInfo {
                tier,
                pct: Some(pct),
                is_door_alert,
                door_reason,
                v_val,
                dv_text,
                bond_text,
                badge_text,
                drawer_tier_text,
                color,
            });
        }

        // Static stat-pace fallback (non-GM or before NN weights loaded)
        let (tier, badge_text, drawer_tier_text, color, pct) = match cp.verdict.as_str() {
            "restart" => (
                PaceTier::Glue,
                "DOOR!".into(),
                "DOOR! RESTART".into(),
                PACE_GLUE,
                Some(8),
            ),
            "ahead" => (
                PaceTier::HighRoll,
                "HIGH PACE".into(),
                "HIGH-ROLL PACE".into(),
                PACE_HIGH,
                Some(85),
            ),
            "behind" => (
                PaceTier::LowRoll,
                "LOW PACE".into(),
                "LOW-ROLL PACE".into(),
                PACE_LOW,
                Some(22),
            ),
            "early" => {
                let b = v_val
                    .map(|v| format!("V {v:.1}"))
                    .unwrap_or_else(|| "EARLY".into());
                (PaceTier::Early, b, "EARLY PACE".into(), PACE_EARLY, None)
            }
            _ => (
                PaceTier::OnPace,
                "ON PACE".into(),
                "ON PACE".into(),
                PACE_ON,
                Some(55),
            ),
        };
        return Some(PaceGaugeInfo {
            tier,
            pct,
            is_door_alert,
            door_reason,
            v_val,
            dv_text,
            bond_text,
            badge_text,
            drawer_tier_text,
            color,
        });
    }

    if let Some(v) = snap.decision_meta.projected_value.filter(|v| v.is_finite()) {
        return Some(PaceGaugeInfo {
            tier: PaceTier::Early,
            pct: None,
            is_door_alert: false,
            door_reason: None,
            v_val: Some(v),
            dv_text: None,
            bond_text: None,
            badge_text: format!("V {v:.1}"),
            drawer_tier_text: "CRITIC V(s)".into(),
            color: PACE_EARLY,
        });
    }

    None
}

/// Pure compact pace badge formatter for the Portrait HUD pill:
/// - `Top 2% HIGH` (emerald green)
/// - `52nd PACE` (sky blue)
/// - `Bot 18% LOW` (amber)
/// - `Bot 4% GLUE!` / `DOOR!` (vivid red)
/// - Falls back gracefully to `V 31.4` before pace checkpoint or when percentile is unavailable.
pub(crate) fn format_compact_pace_badge(snap: &UiSnapshot) -> Option<(String, [f32; 4])> {
    parse_pace_gauge(snap).map(|pg| (pg.badge_text, pg.color))
}

fn short_candidate_label(key: &str) -> String {
    match key {
        "train_speed" => "Train SPD".into(),
        "train_stamina" => "Train STA".into(),
        "train_power" => "Train POW".into(),
        "train_guts" => "Train GUT".into(),
        "train_wit" => "Train WIT".into(),
        "rest" => "Rest".into(),
        "outing_pal" => "Pal Out".into(),
        "outing_solo" | "outing" => "Outing".into(),
        "infirmary" => "Infirmary".into(),
        "race" => "Race".into(),
        "wisdom" => "Wisdom".into(),
        other => other.replace('_', " "),
    }
}

fn short_candidate_metric(cand: &CandidateSnap) -> String {
    let s = cand.summary.trim();
    if s.starts_with("MCTS ") {
        format!("tail {:.2}", cand.ev)
    } else if s.starts_with("P=") {
        format!("{:.1}%", cand.ev)
    } else {
        format!("EV {:+.1}", cand.ev)
    }
}

/// Portrait-safe toggle row: behaves 100% identically to `toggle_row` at landscape widths (`>= 440px`),
/// and ellipsizes long labels with a hover tooltip at narrow/portrait widths so text never collides
/// with the right-aligned pill toggle.
fn sweepy_toggle_row(ui: &Ui, id: &str, label: &str, on: bool, row_w: f32) -> bool {
    if row_w >= 440.0 {
        return toggle_row(ui, id, label, on, row_w);
    }
    let k = zk(ui);
    let toggle_w = 44.0 * k;
    let max_lbl_w = (row_w - toggle_w - 10.0 * k).max(80.0);
    let shown = ellipsize(ui, label, max_lbl_w);
    let truncated = shown != label;
    ui.text(&shown);
    if truncated && ui.is_item_hovered() {
        ui.tooltip(|| {
            ui.dummy([260.0_f32.min(row_w.max(200.0)), 0.0]);
            ui.text_wrapped(label);
        });
    }
    ui.same_line_with_pos((row_w - toggle_w).max(88.0));
    let cp = ui.cursor_screen_pos();
    ui.set_cursor_screen_pos([cp[0], cp[1] - 2.0 * k]);
    pill_toggle(ui, id, on)
}

/// Wrapping chip selector: identical to `chip_choice` when all chips fit within `max_w`,
/// and wraps neatly onto subsequent lines in narrow/portrait panels without horizontal clipping.
fn sweepy_chip_choice(ui: &Ui, id: &str, labels: &[&str], sel: usize, max_w: f32) -> Option<usize> {
    if max_w >= 440.0 {
        return chip_choice(ui, id, labels, sel);
    }
    let (h, pad, gap) = (24.0_f32, 8.0_f32, 4.0_f32);
    let mut clicked = None;
    let start = ui.cursor_screen_pos();
    let right_edge = start[0] + max_w.max(140.0);
    let mut x = start[0];
    let mut y = start[1];
    let hairline = [1.0, 1.0, 1.0, 0.08];
    let hairline_hi = [1.0, 1.0, 1.0, 0.16];

    for (i, l) in labels.iter().enumerate() {
        let ts = ui.calc_text_size(l);
        let w = (ts[0] + pad * 2.0).min(max_w.max(80.0));
        if x > start[0] && x + w > right_edge {
            x = start[0];
            y += h + gap;
        }
        let p = [x, y];
        ui.set_cursor_screen_pos(p);
        if ui.invisible_button(&format!("{id}{i}"), [w, h]) {
            clicked = Some(i);
        }
        x += w + gap;
        let hov = ui.is_item_hovered();
        let on = i == sel;
        let dl = ui.get_window_draw_list();
        let plate = if on {
            accent()
        } else if hov {
            BTN_HI
        } else {
            BTN_BG
        };
        dl.add_rect(p, [p[0] + w, p[1] + h], plate)
            .filled(true)
            .rounding(6.0)
            .build();
        if !on {
            dl.add_rect(
                p,
                [p[0] + w, p[1] + h],
                if hov { hairline_hi } else { hairline },
            )
            .rounding(6.0)
            .thickness(1.0)
            .build();
        }
        let ink = if on { crate::theme::on_accent() } else { TEXT };
        dl.add_text([p[0] + pad, p[1] + (h - ts[1]) * 0.5], ink, *l);
    }
    ui.set_cursor_screen_pos([start[0], y + h + 4.0]);
    clicked
}

#[derive(Default)]
struct MenuUiState {
    key_buf: String,
    key_initialized: bool,
    gem_key_buf: String,
    gem_key_initialized: bool,
    gem_model_buf: String,
    gem_model_initialized: bool,
    gem_notes_buf: String,
    gem_notes_initialized: bool,
    show_blueprint: bool,
    skill_search: String,
    event_search: String,
    event_tab: usize, // 0=Deck, 1=Locked, 2=All
    selected_event_key: String,
    show_filters: bool,
    show_skills_events: bool,
    show_race_picker: bool,
    race_search: String,
    race_year_tab: usize,    // 0=All, 1=Selected, 2=Junior, 3=Classic, 4=Senior
    race_grade_tab: usize,   // 0=G1, 1=G1-G2, 2=All
    race_surface_tab: usize, // 0=Any, 1=Turf, 2=Dirt
    show_logs: bool,
    // Portrait floating HUD runtime state (starts ultra-slim collapsed)
    portrait_expanded: bool,
    portrait_force_rect: bool,
    portrait_custom_pos: Option<[f32; 2]>,
    portrait_pos_loaded: bool,
    portrait_last_viewport: [f32; 2],
    portrait_was_active: bool,
}

fn ui_state() -> &'static Mutex<MenuUiState> {
    static ST: OnceLock<Mutex<MenuUiState>> = OnceLock::new();
    ST.get_or_init(|| Mutex::new(MenuUiState::default()))
}

fn category_color(cat: &str) -> [f32; 4] {
    match cat {
        "training" => [0.22, 0.85, 0.48, 1.0],
        "rest" => [0.28, 0.64, 0.96, 1.0],
        "outing" => [0.96, 0.66, 0.18, 1.0],
        "infirmary" | "error" => [0.94, 0.34, 0.34, 1.0],
        "race" => [1.0, 0.44, 0.44, 1.0],
        "event" => [0.76, 0.48, 0.96, 1.0],
        "lesson" => [0.16, 0.84, 0.84, 1.0],
        "concert" => [0.98, 0.52, 0.72, 1.0],
        "wisdom" => [0.98, 0.82, 0.24, 1.0],
        "skills" => [0.46, 0.74, 1.0, 1.0],
        "evolve" => [0.66, 0.62, 0.98, 1.0],
        "minigame" => [0.94, 0.54, 0.22, 1.0],
        "finish" => [0.38, 0.94, 0.78, 1.0],
        "searching" => WARN,
        _ => DIM,
    }
}

fn mood_info(mood: i64) -> (&'static str, [f32; 4]) {
    match mood {
        1 => ("Awful", BAD),
        2 => ("Bad", [0.98, 0.69, 0.62, 1.0]),
        3 => ("Normal", WARN),
        4 => ("Good", [0.51, 0.92, 0.92, 1.0]),
        5 => ("Great", GOOD),
        _ => ("?", DIM),
    }
}

pub(crate) fn summer_countdown(turn: i64) -> String {
    if turn <= 0 {
        "?".into()
    } else if turn < 37 {
        format!("{}t", 37 - turn)
    } else if turn <= 40 {
        "ACTIVE!".into()
    } else if turn < 61 {
        format!("{}t", 61 - turn)
    } else if turn <= 64 {
        "ACTIVE!".into()
    } else {
        "Done".into()
    }
}

// ── Insert Menu Panel (Gameplay -> Sweepy Advisor) ───────────────────────────

pub(crate) fn draw_menu_panel(ui: &Ui, w: f32) {
    let cfg = get_config();
    let snap = get_ui_snapshot();
    let cat = catalog();
    let narrow = w < 440.0;
    let [disp_w, disp_h] = ui.io().display_size;
    let slider_w = |wide_sub: f32| {
        if narrow {
            (w * 0.50).clamp(96.0, (w - 110.0).max(96.0))
        } else {
            (w - wide_sub).max(110.0)
        }
    };

    ui.dummy([0.0, 4.0]);
    let dot_col = match snap.brain_status.as_str() {
        "ready" => GOOD,
        "error" | "no_key" => BAD,
        _ => WARN,
    };
    status_dot(ui, dot_col, &snap.brain_detail);
    ui.same_line();
    help_icon(
        ui,
        "Queries the Sweepy Brain server directly from Trackside's native response hook (no Frida, no Python). Supports Grand Live & Grand Masters (Scoremaxxer & Parent Farmer).",
    );
    ui.dummy([0.0, 6.0]);

    if sweepy_toggle_row(ui, "##sw_en", "Enable Sweepy Advisor", cfg.enabled, w) {
        let nxt = !cfg.enabled;
        update_config(|c| c.enabled = nxt, false, nxt);
    }
    if sweepy_toggle_row(ui, "##sw_hud", "Show floating Sweepy HUD", cfg.show_hud, w) {
        let nxt = !cfg.show_hud;
        update_config(|c| c.show_hud = nxt, false, false);
    }
    {
        let all_hidden = crate::overlay::is_all_ingame_ui_hidden();
        if sweepy_toggle_row(
            ui,
            "##sw_hide_all_ui",
            "Hide all in-game UI (Sweepy + Race summary)",
            all_hidden,
            w,
        ) {
            crate::overlay::set_all_ingame_ui_hidden(!all_hidden);
        }
    }
    if sweepy_toggle_row(
        ui,
        "##sw_auto_pop",
        "Auto-open Pop-Out window on launch",
        cfg.auto_open_popout,
        w,
    ) {
        let nxt = !cfg.auto_open_popout;
        update_config(|c| c.auto_open_popout = nxt, false, false);
    }
    // Standalone Desktop Pop-Out Window (outside game window bounds)
    {
        if btn_primary(ui, "##sw_popout_menu", "Pop Out Desktop Window") {
            crate::sweepy::web_ui::open_popout_window();
        }
        let port = crate::sweepy::web_ui::current_port();
        if port > 0 {
            let url = format!("http://127.0.0.1:{port}/");
            if !narrow {
                ui.same_line();
            }
            ui.text_colored(DIM, &url);
        }
        ui.dummy([0.0, 2.0]);
    }
    // HUD Layout preference (Auto / Portrait / Landscape) + Portrait Dock (Top / Mid / Bottom)
    {
        let lmode = HudLayoutMode::from_str(&cfg.hud_layout_mode);
        let eff_portrait = is_portrait_viewport(disp_w, disp_h, lmode);
        let layout_hint = match lmode {
            HudLayoutMode::Auto => {
                if eff_portrait {
                    "HUD Layout (Auto -> Portrait):"
                } else {
                    "HUD Layout (Auto -> Landscape):"
                }
            }
            HudLayoutMode::Portrait => "HUD Layout (Forced Portrait):",
            HudLayoutMode::Landscape => "HUD Layout (Forced Landscape):",
        };
        ui.text_colored(DIM, layout_hint);
        if let Some(pick) = sweepy_chip_choice(
            ui,
            "##sw_hud_layout",
            &["Auto", "Portrait", "Landscape"],
            lmode.to_index(),
            w,
        ) {
            let nxt = HudLayoutMode::from_index(pick);
            update_config(|c| c.hud_layout_mode = nxt.as_str().into(), false, false);
            if let Ok(mut st) = ui_state().lock() {
                st.portrait_force_rect = true;
            }
        }
        if eff_portrait || lmode == HudLayoutMode::Portrait {
            let dock = PortraitDock::from_str(&cfg.portrait_dock);
            ui.text_colored(DIM, "Portrait Dock Band (non-obstructing):");
            if let Some(pick) = sweepy_chip_choice(
                ui,
                "##sw_port_dock",
                &["Top", "Mid (Safe)", "Bottom"],
                dock.to_index(),
                w,
            ) {
                let nxt = PortraitDock::from_index(pick);
                update_config(|c| c.portrait_dock = nxt.as_str().into(), false, false);
                if let Ok(mut st) = ui_state().lock() {
                    st.portrait_custom_pos = None;
                    st.portrait_force_rect = true;
                }
            }
        }
    }
    if sweepy_toggle_row(ui, "##sw_auto", "Auto-ask on every turn/event", cfg.auto_ask, w) {
        let nxt = !cfg.auto_ask;
        update_config(|c| c.auto_ask = nxt, false, false);
    }
    if sweepy_toggle_row(ui, "##sw_clocks", "Burn Alarm Clocks (aim for 1st)", cfg.burn_clocks, w) {
        let nxt = !cfg.burn_clocks;
        update_config(|c| c.burn_clocks = nxt, false, false);
    }
    if sweepy_toggle_row(ui, "##sw_skills", "Advise mid-career skill buys", cfg.advise_skills, w) {
        let nxt = !cfg.advise_skills;
        update_config(|c| c.advise_skills = nxt, false, false);
        reask_now();
    }

    ui.dummy([0.0, 6.0]);
    ui.separator();
    ui.dummy([0.0, 4.0]);
    {
        let _f = opt_semibold(ui, false);
        if narrow {
            text_wrapped_colored(ui, GOLD, "Career Autoplay (Native IL2CPP · F8 Toggle)");
        } else {
            ui.text_colored(GOLD, "Career Autoplay (Native IL2CPP · F8 Toggle)");
        }
    }
    let ap_on = autoplay::is_enabled();
    if sweepy_toggle_row(
        ui,
        "##sw_ap_en",
        "Autoplay active (starts OFF on launch, F8)",
        ap_on,
        w,
    ) {
        autoplay::set_enabled(!ap_on, "menu toggle");
    }
    if sweepy_toggle_row(
        ui,
        "##sw_ap_dry",
        "Dry-run mode (log clicks without clicking)",
        cfg.autoplay_dry_run,
        w,
    ) {
        let nxt = !cfg.autoplay_dry_run;
        update_config(|c| c.autoplay_dry_run = nxt, false, false);
    }
    if sweepy_toggle_row(
        ui,
        "##sw_ap_inspo",
        "Pause after First Inspiration (buy Ramonu skills)",
        cfg.pause_after_first_inspo,
        w,
    ) {
        let nxt = !cfg.pause_after_first_inspo;
        update_config(|c| c.pause_after_first_inspo = nxt, false, false);
    }
    if sweepy_toggle_row(
        ui,
        "##sw_ap_pace",
        "Auto-pause Autoplay on NN Door / Brick Alert (T21-24 / T36 / T48 / T60)",
        cfg.pause_on_restart_pace,
        w,
    ) {
        let nxt = !cfg.pause_on_restart_pace;
        update_config(|c| c.pause_on_restart_pace = nxt, false, false);
    }

    // Collapsible Auto-Buy Skills & Full Same-Parent Auto-Loop controls (all opt-in, safe defaults)
    ui.dummy([0.0, 2.0]);
    if ui.collapsing_header(
        "Auto-Buy Skills & Auto-Loop (Same Parents)###sw_autoloop_hdr",
        hudhook::imgui::TreeNodeFlags::empty(),
    ) {
        if sweepy_toggle_row(
            ui,
            "##sw_autobuy_hint3",
            "Only auto-buy skills with Hint Lv3+ (>=30% off)",
            cfg.auto_buy_min_hint_lvl3,
            w,
        ) {
            let nxt = !cfg.auto_buy_min_hint_lvl3;
            update_config(|c| c.auto_buy_min_hint_lvl3 = nxt, false, false);
        }
        if sweepy_toggle_row(
            ui,
            "##sw_ramonu_auto",
            "Auto-buy cheap Velocity skills after First Inspo (Ramonu unique)",
            cfg.auto_buy_ramonu_skills,
            w,
        ) {
            let nxt = !cfg.auto_buy_ramonu_skills;
            update_config(|c| c.auto_buy_ramonu_skills = nxt, false, false);
        }
        if cfg.auto_buy_ramonu_skills {
            let mut cnt = cfg.ramonu_skill_count as i32;
            ui.set_next_item_width(slider_w(165.0));
            if ui.slider_config("Total Velocity (max 5)##sw_ram_cnt", 1, 5).build(&mut cnt) {
                let v = cnt.clamp(1, 5) as u32;
                update_config(|c| c.ramonu_skill_count = v, false, false);
            }
            let mut msp = cfg.ramonu_max_sp;
            ui.set_next_item_width(slider_w(165.0));
            if ui.slider_config("Max SP cap##sw_ram_sp", 200, 1800).build(&mut msp) {
                let v = msp.clamp(200, 1800);
                update_config(|c| c.ramonu_max_sp = v, false, false);
            }
            let d_idx = match cfg.ramonu_distance_filter.as_str() {
                "long" => 0,
                "medium" => 1,
                "mile" => 2,
                "sprint" => 3,
                _ => 4,
            };
            ui.text_colored(DIM, "Ramonu Skill Filter:");
            if let Some(pick) = sweepy_chip_choice(
                ui,
                "##sw_ram_dist",
                &["Long", "Med", "Mile", "Sprint", "Any"],
                d_idx,
                w,
            ) {
                let nxt = match pick {
                    0 => "long",
                    1 => "medium",
                    2 => "mile",
                    3 => "sprint",
                    _ => "",
                };
                update_config(|c| c.ramonu_distance_filter = nxt.into(), false, false);
            }
        }

        ui.dummy([0.0, 4.0]);
        if sweepy_toggle_row(
            ui,
            "##sw_autoloop_en",
            "Auto-loop careers (Finish -> AGY Reflect -> Same-Parent Restart)",
            cfg.auto_loop_careers,
            w,
        ) {
            let nxt = !cfg.auto_loop_careers;
            update_config(|c| c.auto_loop_careers = nxt, false, false);
        }
        if cfg.auto_loop_careers {
            let done_runs = autoplay::auto_loop_runs_completed();
            let cap_lbl = if cfg.auto_loop_max_runs == 0 {
                "∞".to_string()
            } else {
                cfg.auto_loop_max_runs.to_string()
            };
            ui.text_colored(GOLD, format!("Session runs looped: {done_runs} / {cap_lbl}"));
            ui.same_line();
            if btn(ui, "##sw_loop_rst", "Reset") {
                autoplay::reset_auto_loop_runs();
            }
            let mut max_r = cfg.auto_loop_max_runs as i32;
            ui.set_next_item_width(slider_w(165.0));
            if ui.slider_config("Max runs (0=inf)##sw_loop_max", 0, 20).build(&mut max_r) {
                let v = max_r.clamp(0, 20) as u32;
                update_config(|c| c.auto_loop_max_runs = v, false, false);
            }
            let t_idx = match cfg.terminal_skill_mode.as_str() {
                "skip" => 0,
                "parent_targets" => 2,
                _ => 1,
            };
            ui.text_colored(DIM, "End-of-Run Skills:");
            if let Some(pick) = sweepy_chip_choice(
                ui,
                "##sw_term_sk",
                &["Skip", "Optimal Rating", "Parent Targets"],
                t_idx,
                w,
            ) {
                let nxt = match pick {
                    0 => "skip",
                    2 => "parent_targets",
                    _ => "optimal",
                };
                update_config(|c| c.terminal_skill_mode = nxt.into(), false, false);
            }
            if sweepy_toggle_row(
                ui,
                "##sw_brick_retire",
                "Auto-retire & restart on NN Door / Brick alert",
                cfg.auto_retire_on_brick,
                w,
            ) {
                let nxt = !cfg.auto_retire_on_brick;
                update_config(|c| c.auto_retire_on_brick = nxt, false, false);
            }
            if narrow {
                text_wrapped_colored(ui, DIM, "High-Roll Ace Pause Guard (pauses before skills/sparks):");
            } else {
                ui.text_colored(DIM, "High-Roll Ace Pause Guard (pauses before skills/sparks):");
            }
            let mut hr_sum = cfg.high_roll_pause_sum;
            ui.set_next_item_width(slider_w(165.0));
            if ui.slider_config("Pause Sum >= (FCM)##sw_hr_sum", 0, 6200).build(&mut hr_sum) {
                let v = hr_sum.clamp(0, 6200);
                update_config(|c| c.high_roll_pause_sum = v, false, false);
            }
            let mut hr_sp = cfg.high_roll_pause_sp;
            ui.set_next_item_width(slider_w(165.0));
            if ui.slider_config("Pause SP >= (FCM)##sw_hr_sp", 0, 4000).build(&mut hr_sp) {
                let v = hr_sp.clamp(0, 4000);
                update_config(|c| c.high_roll_pause_sp = v, false, false);
            }
            if sweepy_toggle_row(
                ui,
                "##sw_hr_fl",
                "Pause on Fast Learner",
                cfg.high_roll_pause_fast_learner,
                w,
            ) {
                let nxt = !cfg.high_roll_pause_fast_learner;
                update_config(|c| c.high_roll_pause_fast_learner = nxt, false, false);
            }
            text_wrapped_colored(
                ui,
                DIM,
                "Safety: never spends Carats. Auto-pauses on TP empty, 5/day friend borrow limit, High-Roll Ace, Veteran box full, Error dialog, or F8.",
            );
        }
    }
    let mut delay_ms = cfg.autoplay_delay_ms as i32;
    ui.set_next_item_width(slider_w(140.0));
    if ui.slider_config("Action delay (ms)##sw_ap_delay", 250, 3000).build(&mut delay_ms) {
        let d = delay_ms.clamp(250, 3000) as u64;
        update_config(|c| c.autoplay_delay_ms = d, false, false);
    }
    let ap_st = autoplay::status();
    if !ap_st.is_empty() {
        let st_col = if ap_on {
            if cfg.autoplay_dry_run { WARN } else { GOOD }
        } else if ap_st.starts_with("Paused:") {
            WARN
        } else {
            DIM
        };
        text_wrapped_colored(ui, st_col, &format!("Autoplay: {ap_st}"));
    }
    ui.dummy([0.0, 4.0]);
    ui.separator();

    ui.dummy([0.0, 6.0]);

    // Brain Engine selector: Trained NN (0.15ms offline RL) vs Local EV Heuristic vs Sweepy RL (Server)
    let eng_idx = match cfg.brain_engine.as_str() {
        "nn_ev" => 0,
        "local_ev" => 1,
        _ => 2,
    };
    ui.text_colored(DIM, "Brain Engine:");
    if let Some(pick) = sweepy_chip_choice(
        ui,
        "##sw_engine",
        &["Trained NN (0.15ms)", "Local EV", "Sweepy Server"],
        eng_idx,
        w,
    ) {
        let nxt = match pick {
            0 => "nn_ev",
            1 => "local_ev",
            _ => "sweepy_rl",
        };
        update_config(|c| c.brain_engine = nxt.into(), false, false);
        reask_now();
    }
    if cfg.brain_engine == "nn_ev" {
        let prof_idx = match cfg.nn_model_profile.as_str() {
            "generalist" => 1,
            "satono_cm24" => 2,
            _ => 0,
        };
        ui.text_colored(DIM, "Trained NN Weights:");
        if let Some(pick) = sweepy_chip_choice(
            ui,
            "##sw_nn_prof",
            &["Auto (106702->Satono)", "Generalist", "Satono CM24"],
            prof_idx,
            w,
        ) {
            let nxt = match pick {
                1 => "generalist",
                2 => "satono_cm24",
                _ => "auto",
            };
            update_config(|c| c.nn_model_profile = nxt.into(), false, false);
            reask_now();
        }
        if !narrow {
            ui.same_line();
        }
        if btn(ui, "##sw_nn_reload", "Reload .bin") {
            crate::sweepy::nn_ev::reload_models();
            reask_now();
        }
        let wt_st = crate::sweepy::weights_updater::status_snapshot();
        ui.same_line();
        let upd_lbl = if wt_st.busy { "Updating..." } else { "Update .bin" };
        if btn(ui, "##sw_nn_update", upd_lbl) && !wt_st.busy {
            crate::sweepy::weights_updater::check_async(true);
        }
        if sweepy_toggle_row(
            ui,
            "##sw_nn_autodl",
            "Auto-download latest NN weights",
            cfg.auto_download_weights,
            w,
        ) {
            let nxt = !cfg.auto_download_weights;
            update_config(|c| c.auto_download_weights = nxt, false, false);
            if nxt {
                crate::sweepy::weights_updater::check_async(false);
            }
        }
        if !wt_st.message.is_empty() {
            let col = if !wt_st.error.is_empty() {
                BAD
            } else if wt_st.busy {
                GOLD
            } else {
                DIM
            };
            text_wrapped_colored(ui, col, &wt_st.message);
        }
    }
    ui.dummy([0.0, 4.0]);

    // Mode selector: Scoremaxxer / Parent Farmer
    let mode_idx = if cfg.mode == "parent_farmer" { 1 } else { 0 };
    if let Some(pick) = sweepy_chip_choice(
        ui,
        "##sw_mode",
        &["Scoremaxxer", "Parent Farmer (GM)"],
        mode_idx,
        w,
    ) {
        let nxt = if pick == 1 { "parent_farmer" } else { "scoremaxxer" };
        update_config(|c| c.mode = nxt.into(), true, false);
    }
    if cfg.mode != "parent_farmer" {
        if sweepy_toggle_row(
            ui,
            "##sw_force_sched",
            &format!(
                "Force race schedule in Scoremaxxer ({} races)",
                cfg.parent_config.race_schedule.len()
            ),
            cfg.force_schedule_in_scoremaxxer,
            w,
        ) {
            let nxt = !cfg.force_schedule_in_scoremaxxer;
            update_config(|c| c.force_schedule_in_scoremaxxer = nxt, false, false);
            reask_now();
        }
    }

    ui.dummy([0.0, 6.0]);
    if btn_primary(ui, "##sw_reask", "Re-ask Now") {
        reask_now();
    }
    ui.same_line();
    if btn(ui, "##sw_reset", "Reset Session") {
        reset_session();
    }
    if !narrow {
        ui.same_line();
    }
    if btn(ui, "##sw_check", "Check") {
        check_brain();
    }

    ui.dummy([0.0, 8.0]);

    // API Key row (only needed for Sweepy RL Server engine)
    let Ok(mut st) = ui_state().lock() else { return };
    if cfg.brain_engine == "nn_ev" {
        let (ok, msg) = crate::sweepy::nn_ev::status_summary(
            &cfg.nn_model_profile,
            snap.telemetry.card_id,
            cfg.mode == "parent_farmer",
        );
        if narrow {
            text_wrapped_colored(ui, if ok { GOOD } else { WARN }, &msg);
        } else {
            status_dot(ui, if ok { GOOD } else { WARN }, &msg);
        }
    } else if cfg.brain_engine == "local_ev" {
        if narrow {
            text_wrapped_colored(ui, GOOD, "Local EV Heuristic active (0ms, no API key needed)");
        } else {
            status_dot(
                ui,
                GOOD,
                "Local EV Heuristic active (0ms, no Sweepy server/API key needed)",
            );
        }
    } else {
        if !st.key_initialized || (st.key_buf.is_empty() && !cfg.api_key.is_empty()) {
            st.key_buf = cfg.api_key.clone();
            st.key_initialized = true;
        }
        ui.text_colored(DIM, "Sweepy API Key:");
        let input_w = if narrow {
            (w - 12.0).max(120.0)
        } else {
            (w - 175.0).max(120.0)
        };
        ui.set_next_item_width(input_w);
        ui.input_text("##sw_key", &mut st.key_buf)
            .password(true)
            .hint("Paste key or click Free Key")
            .build();
        if !narrow {
            ui.same_line();
        }
        if btn(ui, "##sw_save_key", "Save") {
            let k = st.key_buf.trim().to_string();
            update_config(|c| c.api_key = k, false, true);
        }
        ui.same_line();
        if btn(ui, "##sw_free_key", "Free Key") {
            st.key_buf.clear();
            st.key_initialized = false;
            request_free_key();
        }
    }

    // ── Strategy Coach (Hybrid RL Baseline + Goal-Conditioned Decision Model) ──
    {
        let sc = &cfg.strategy_coach;
        ui.dummy([0.0, 8.0]);
        ui.separator();
        ui.dummy([0.0, 4.0]);
        {
            let _f = opt_semibold(ui, false);
            if narrow {
                text_wrapped_colored(ui, BLUE, "Strategy Coach (Hybrid RL + Goal Model)");
            } else {
                ui.text_colored(BLUE, "Strategy Coach (Hybrid RL + Goal-Conditioned Model)");
            }
        }
        if !narrow {
            ui.same_line();
            help_icon(
                ui,
                "Uses Sweepy RL as the fast baseline prior and overrides on high-leverage turns to hit your Career Ace Blueprint (target stats, 3/5/3+ Goddess levels, and Red end-of-year anchors). Falls back safely to Sweepy on any API error.",
            );
        }

        let rt = gemini::get_runtime_status();
        let rt_col = match rt.state.as_str() {
            "ready" => GOOD,
            "working" => WARN,
            "exhausted" | "error" => BAD,
            _ => DIM,
        };
        let rt_summary = if sc.enabled {
            format!("{} (overrides: {}, agrees: {})", rt.detail, rt.overrides, rt.agrees)
        } else {
            "Disabled (Sweepy RL only)".into()
        };
        if narrow {
            text_wrapped_colored(ui, rt_col, &rt_summary);
        } else {
            status_dot(ui, rt_col, &rt_summary);
        }

        if sweepy_toggle_row(
            ui,
            "##sw_coach_en",
            "Enable Strategy Coach (RL prior + goal override)",
            sc.enabled,
            w,
        ) {
            let nxt = !sc.enabled;
            gemini::clear_llm_pause();
            update_config(|c| c.strategy_coach.enabled = nxt, false, false);
            reask_now();
        }

        if sc.enabled {
            let b_idx = match sc.backend.as_str() {
                "agy" => 1,
                "rules" => 2,
                _ => 0,
            };
            if let Some(pick) = sweepy_chip_choice(
                ui,
                "##sw_coach_backend",
                &["Gemini API", "AGY CLI", "Rules Only"],
                b_idx,
                w,
            ) {
                let (nxt_b, def_m) = match pick {
                    1 => ("agy", gemini::DEFAULT_AGY_MODEL),
                    2 => ("rules", sc.model.as_str()),
                    _ => ("gemini", gemini::DEFAULT_GEMINI_MODEL),
                };
                let def_m = def_m.to_string();
                st.gem_model_buf = def_m.clone();
                st.gem_model_initialized = true;
                gemini::clear_llm_pause();
                gemini::reset_session();
                update_config(
                    |c| {
                        c.strategy_coach.backend = nxt_b.into();
                        if nxt_b != "rules" {
                            c.strategy_coach.model = def_m;
                        }
                    },
                    false,
                    false,
                );
                reask_now();
            }

            if sc.backend != "rules" {
                let g_idx = if sc.gate_mode == "always" { 1 } else { 0 };
                if let Some(pick) = sweepy_chip_choice(
                    ui,
                    "##sw_coach_gate",
                    &["Smart Gate (High-Leverage)", "Every Home Turn"],
                    g_idx,
                    w,
                ) {
                    let nxt_g = if pick == 1 { "always" } else { "smart" };
                    update_config(|c| c.strategy_coach.gate_mode = nxt_g.into(), false, false);
                    reask_now();
                }

                let pace_idx = match sc.pacing_mode.as_str() {
                    "post_summer1" => 1,
                    "full_run" => 2,
                    _ => 0,
                };
                let pace_hint = match sc.pacing_mode.as_str() {
                    "post_summer1" => "Pacing: Fast RL T1-T40 · Full Goal Coach T41+",
                    "full_run" => "Pacing: Goal Coach active from T1 (Full Run)",
                    _ => "Pacing: T1-24 Fast RL · T25-40 Goddess/Sum1 · T41+ Full",
                };
                if narrow {
                    text_wrapped_colored(ui, DIM, pace_hint);
                } else {
                    ui.text_colored(DIM, pace_hint);
                }
                if let Some(pick) = sweepy_chip_choice(
                    ui,
                    "##sw_coach_pace",
                    &["3-Phase (Best)", "T41+ Only", "T1 Full"],
                    pace_idx,
                    w,
                ) {
                    let nxt_p = match pick {
                        1 => "post_summer1",
                        2 => "full_run",
                        _ => "three_phase",
                    };
                    update_config(|c| c.strategy_coach.pacing_mode = nxt_p.into(), false, false);
                    reask_now();
                }
            }

            if sweepy_toggle_row(
                ui,
                "##sw_coach_t1",
                "Tier-1 GM Guardrails (Red T48/T72/T78, NY SP, Extra +5E)",
                sc.tier1_rules,
                w,
            ) {
                let nxt = !sc.tier1_rules;
                update_config(|c| c.strategy_coach.tier1_rules = nxt, false, false);
                reask_now();
            }

            if sc.backend != "rules" {
                if !st.gem_model_initialized {
                    st.gem_model_buf = sc.model.clone();
                    st.gem_model_initialized = true;
                }
                let presets: &[&str] = if sc.backend == "agy" {
                    &["gemini-4-hydrogen-low", "gemini-4-carbon-low"]
                } else {
                    &["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"]
                };
                ui.text_colored(DIM, "Model:");
                let mut line_used = 0.0_f32;
                for (mi, &mp) in presets.iter().enumerate() {
                    let active = sc.model == mp;
                    let lbl = if active { format!("* {mp}##swcm_{mi}") } else { format!("{mp}##swcm_{mi}") };
                    let btn_w = ui.calc_text_size(mp)[0] + 24.0;
                    if mi > 0 && (!narrow || line_used + btn_w <= w) {
                        ui.same_line();
                        line_used += btn_w + 6.0;
                    } else {
                        line_used = btn_w;
                    }
                    if ui.small_button(&lbl) {
                        st.gem_model_buf = mp.to_string();
                        gemini::clear_llm_pause();
                        gemini::reset_session();
                        let m_str = mp.to_string();
                        update_config(|c| c.strategy_coach.model = m_str, false, false);
                        reask_now();
                    }
                }
                let mw = (w - 88.0).max(120.0);
                ui.set_next_item_width(mw);
                ui.input_text("##sw_gem_model", &mut st.gem_model_buf)
                    .hint("Custom model name")
                    .build();
                ui.same_line();
                if btn(ui, "##sw_save_gm", "Set") {
                    let m = st.gem_model_buf.trim().to_string();
                    gemini::clear_llm_pause();
                    gemini::reset_session();
                    update_config(|c| c.strategy_coach.model = m, false, false);
                    reask_now();
                }

                if sc.backend == "gemini" {
                    if !st.gem_key_initialized {
                        st.gem_key_buf = sc.api_key.clone();
                        st.gem_key_initialized = true;
                    }
                    let env_ok = gemini::has_env_gemini_key();
                    let key_lbl = if !sc.api_key.is_empty() {
                        "Gemini API Key (using custom saved key):"
                    } else if env_ok {
                        "Gemini API Key (using GEMINI_API_KEY env var):"
                    } else {
                        "Gemini API Key (set GEMINI_API_KEY env or paste below):"
                    };
                    if narrow {
                        text_wrapped_colored(ui, if env_ok || !sc.api_key.is_empty() { GOOD } else { WARN }, key_lbl);
                    } else {
                        ui.text_colored(if env_ok || !sc.api_key.is_empty() { GOOD } else { WARN }, key_lbl);
                    }
                    let gkey_w = if narrow {
                        (w - 12.0).max(120.0)
                    } else {
                        (w - 138.0).max(120.0)
                    };
                    ui.set_next_item_width(gkey_w);
                    ui.input_text("##sw_gem_key", &mut st.gem_key_buf)
                        .password(true)
                        .hint("Blank = use GEMINI_API_KEY env")
                        .build();
                    if !narrow {
                        ui.same_line();
                    }
                    if btn(ui, "##sw_save_gkey", "Save") {
                        let k = st.gem_key_buf.trim().to_string();
                        gemini::clear_llm_pause();
                        update_config(|c| c.strategy_coach.api_key = k, false, false);
                        reask_now();
                    }
                    ui.same_line();
                    if btn(ui, "##sw_retry_g", "Retry") {
                        gemini::clear_llm_pause();
                        reask_now();
                    }
                } else {
                    let agy_ok = gemini::find_agy_binary().is_some();
                    let agy_msg = if agy_ok {
                        "AGY CLI detected (persistent local stream-json session)"
                    } else {
                        "AGY CLI not found in PATH or %LOCALAPPDATA%\\agy\\bin"
                    };
                    if narrow {
                        text_wrapped_colored(ui, if agy_ok { GOOD } else { BAD }, agy_msg);
                    } else {
                        ui.text_colored(if agy_ok { GOOD } else { BAD }, agy_msg);
                    }
                }
            }

            // Prompt-first Career Goal Box + Quick Presets + Optional Sliders
            ui.dummy([0.0, 4.0]);
            let bp = &sc.blueprint;
            if !st.gem_notes_initialized {
                st.gem_notes_buf = if !bp.goal_prompt.is_empty() {
                    bp.goal_prompt.clone()
                } else {
                    bp.custom_notes.clone()
                };
                st.gem_notes_initialized = true;
            }
            if narrow {
                text_wrapped_colored(ui, GOLD, "Career Goal Prompt (stats, goddesses, strategy):");
            } else {
                ui.text_colored(GOLD, "Career Goal Prompt (stats, goddesses, strategy):");
            }
            let prompt_dirty = st.gem_notes_buf.trim() != bp.goal_prompt.trim();
            if prompt_dirty {
                if !narrow {
                    ui.same_line();
                }
                ui.text_colored(WARN, "* Unsaved — click Apply!");
            }
            ui.input_text_multiline(
                "##sw_bp_prompt",
                &mut st.gem_notes_buf,
                [(w - 12.0).max(160.0), 58.0 * dpi(ui)],
            )
            .build();
            if btn_primary(ui, "##sw_apply_prompt", "Apply Goal Prompt") {
                let raw = st.gem_notes_buf.clone();
                update_config(
                    |c| gemini::apply_goal_prompt(&mut c.strategy_coach.blueprint, &raw),
                    false,
                    false,
                );
                reask_now();
            }
            if !narrow {
                ui.same_line();
            }
            let bp_lbl = gemini::BLUEPRINT_PRESETS
                .iter()
                .find(|p| p.slug == bp.preset_slug)
                .map(|p| p.label)
                .unwrap_or("Quick Presets...");
            ui.set_next_item_width(if narrow {
                (w - 12.0).max(140.0)
            } else {
                (w - 155.0).max(120.0)
            });
            if let Some(_tok) = ui.begin_combo("##sw_bp_preset", bp_lbl) {
                for p in gemini::BLUEPRINT_PRESETS {
                    let sel = p.slug == bp.preset_slug;
                    if ui.selectable_config(p.label).selected(sel).build() {
                        let next_bp = gemini::blueprint_preset(p.slug);
                        st.gem_notes_buf = next_bp.goal_prompt.clone();
                        st.gem_notes_initialized = true;
                        update_config(|c| c.strategy_coach.blueprint = next_bp, false, false);
                        reask_now();
                    }
                }
            }

            let auto_goals = cat.career_goals_for_card(snap.telemetry.card_id);
            let goals_tag = if !auto_goals.is_empty() {
                format!(" · Auto career goals: {}", auto_goals.len())
            } else {
                String::new()
            };
            text_wrapped_colored(
                ui,
                DIM,
                &format!(
                    "Parsed -> {}/{}/{}/{}/{} · Goddesses {}/{}/{} · {}{goals_tag}",
                    bp.target_stats[0],
                    bp.target_stats[1],
                    bp.target_stats[2],
                    bp.target_stats[3],
                    bp.target_stats[4],
                    bp.target_goddess_levels[0],
                    bp.target_goddess_levels[1],
                    bp.target_goddess_levels[2],
                    bp.target_distance,
                ),
            );

            // Cross-Run Learning Memory viewer (persistent across runs via trackside-sweepy-memory.json)
            if let Some(tmem) = crate::sweepy::memory::get_trainee_memory(snap.telemetry.card_id) {
                let bug_cnt = tmem.nn_bug_flags.len();
                let hdr = if bug_cnt > 0 {
                    format!(
                        "Cross-Run Memory ({} run(s) · {} lesson(s) · {} NN bug(s))##sw_xmem",
                        tmem.recent_runs.len(),
                        tmem.learned_lessons.len(),
                        bug_cnt
                    )
                } else {
                    format!(
                        "Cross-Run Memory ({} run(s) · {} lesson(s))##sw_xmem",
                        tmem.recent_runs.len(),
                        tmem.learned_lessons.len()
                    )
                };
                if ui.collapsing_header(&hdr, hudhook::imgui::TreeNodeFlags::empty()) {
                    for l in &tmem.learned_lessons {
                        text_wrapped_colored(ui, TEXT, &format!("• {l}"));
                    }
                    if !tmem.nn_bug_flags.is_empty() {
                        ui.dummy([0.0, 3.0]);
                        text_wrapped_colored(ui, WARN, &format!("Suspected NN / Sim Bugs ({bug_cnt}):"));
                        for b in &tmem.nn_bug_flags {
                            text_wrapped_colored(ui, WARN, &format!("! {b}"));
                        }
                    }
                    if let Some(last) = tmem.recent_runs.last() {
                        text_wrapped_colored(
                            ui,
                            DIM,
                            &format!(
                                "Last Run #{}: T{} {}/{}/{}/{}/{} · SP {} · R{}/B{}/Y{} · {} override(s)",
                                last.run_id,
                                last.end_turn,
                                last.final_stats[0],
                                last.final_stats[1],
                                last.final_stats[2],
                                last.final_stats[3],
                                last.final_stats[4],
                                last.sp,
                                last.goddess_levels[0],
                                last.goddess_levels[1],
                                last.goddess_levels[2],
                                last.coach_overrides,
                            ),
                        );
                    }
                    if !tmem.nn_bug_flags.is_empty() {
                        if btn(ui, "##sw_clear_bugs", "Clear Bug Flags") {
                            crate::sweepy::memory::clear_nn_bug_flags(snap.telemetry.card_id);
                        }
                        ui.same_line();
                    }
                    if btn(ui, "##sw_clear_mem", "Clear Trainee Memory") {
                        crate::sweepy::memory::clear_trainee_memory(snap.telemetry.card_id);
                    }
                }
            }
            if btn(
                ui,
                "##sw_tog_bp",
                if st.show_blueprint { "Hide Advanced Sliders" } else { "Advanced Sliders" },
            ) {
                st.show_blueprint = !st.show_blueprint;
            }

            if st.show_blueprint {
                ui.dummy([0.0, 4.0]);
                let stat_names = ["Target SPD", "Target STA", "Target POW", "Target GUT", "Target WIT"];
                for i in 0..5 {
                    let mut val = bp.target_stats[i] as i32;
                    ui.set_next_item_width(slider_w(110.0));
                    if ui.slider_config(&format!("{}##sw_bp_st_{i}", stat_names[i]), 300, 1800).build(&mut val) {
                        let rounded = ((val + 25) / 50 * 50) as i64;
                        update_config(
                            |c| {
                                c.strategy_coach.blueprint.target_stats[i] = rounded;
                                c.strategy_coach.blueprint.preset_slug = "custom".into();
                            },
                            false,
                            false,
                        );
                        reask_now();
                    }
                }
                let g_names = ["Goddess Red", "Goddess Blue", "Goddess Yellow"];
                for i in 0..3 {
                    let mut val = bp.target_goddess_levels[i] as i32;
                    ui.set_next_item_width(slider_w(130.0));
                    if ui.slider_config(&format!("{}##sw_bp_g_{i}", g_names[i]), 0, 6).build(&mut val) {
                        let v64 = val as i64;
                        update_config(
                            |c| {
                                c.strategy_coach.blueprint.target_goddess_levels[i] = v64;
                                c.strategy_coach.blueprint.preset_slug = "custom".into();
                            },
                            false,
                            false,
                        );
                        reask_now();
                    }
                }
                if sweepy_toggle_row(
                    ui,
                    "##sw_bp_red_anch",
                    "Prefer Red End-of-Year Anchors (T48 / T72 / T78)",
                    bp.prefer_red_anchors,
                    w,
                ) {
                    let nxt = !bp.prefer_red_anchors;
                    update_config(|c| c.strategy_coach.blueprint.prefer_red_anchors = nxt, false, false);
                    reask_now();
                }
            }
        }
    }

    // Race Schedule Preset + Custom Override Picker (shown in Parent Farmer mode OR when Force Schedule is on in Scoremaxxer)
    if cfg.mode == "parent_farmer" || cfg.force_schedule_in_scoremaxxer {
        ui.dummy([0.0, 8.0]);
        ui.separator();
        ui.dummy([0.0, 4.0]);
        ui.text_colored(
            GOLD,
            if cfg.mode == "parent_farmer" {
                "Parent Farmer Settings (Grand Masters)"
            } else {
                "Forced Race Schedule (Scoremaxxer)"
            },
        );

        // Race Schedule Preset combo (built-in + external trackside-sweepy-presets.json + custom presets)
        let cur_slug = cfg.parent_config.schedule_preset.as_str();
        let eff_presets = crate::sweepy::effective_schedule_presets();
        let base_builtin = eff_presets.iter().find(|p| p.slug == cur_slug);
        let base_custom = cfg.parent_config.custom_presets.get(cur_slug);
        let base_sched = base_builtin
            .map(|p| &p.schedule)
            .or_else(|| base_custom.map(|p| &p.schedule));
        let cur_label: String = base_builtin
            .map(|p| p.label.clone())
            .or_else(|| base_custom.map(|p| format!("{} (custom)", p.label)))
            .unwrap_or_else(|| {
                if cfg.parent_config.race_schedule.is_empty() {
                    "No Schedule (Free Train)".into()
                } else {
                    "Custom Schedule".into()
                }
            });

        // Compute live override diff vs base preset
        let mut added = 0usize;
        let mut removed = 0usize;
        let mut swapped = 0usize;
        for (tk, &pid) in &cfg.parent_config.race_schedule {
            match base_sched.and_then(|bs| bs.get(tk)) {
                None => added += 1,
                Some(&bpid) if bpid != pid => swapped += 1,
                _ => {}
            }
        }
        if let Some(bs) = base_sched {
            for tk in bs.keys() {
                if !cfg.parent_config.race_schedule.contains_key(tk) {
                    removed += 1;
                }
            }
        }
        let has_overrides = added + removed + swapped > 0;
        let diff_summary = if has_overrides {
            let mut parts = Vec::new();
            if added > 0 {
                parts.push(format!("+{added}"));
            }
            if removed > 0 {
                parts.push(format!("-{removed}"));
            }
            if swapped > 0 {
                parts.push(format!("~{swapped}"));
            }
            format!(" · {} custom", parts.join(" / "))
        } else {
            String::new()
        };

        ui.text_colored(
            if has_overrides { GOLD } else { DIM },
            &format!(
                "Schedule: {} ({} races{})",
                cur_label,
                cfg.parent_config.race_schedule.len(),
                diff_summary
            ),
        );
        ui.set_next_item_width((w - 12.0).max(180.0));
        if let Some(_tok) = ui.begin_combo("##sw_parent_preset", &cur_label) {
            for p in &eff_presets {
                let selected = p.slug == cur_slug;
                if ui.selectable_config(&p.label).selected(selected).build() {
                    let slug = p.slug.clone();
                    let sched = p.schedule.clone();
                    update_config(
                        |c| {
                            c.parent_config.schedule_preset = slug;
                            c.parent_config.race_schedule = sched;
                        },
                        cfg.mode == "parent_farmer",
                        false,
                    );
                    if cfg.mode != "parent_farmer" {
                        reask_now();
                    }
                }
            }
            for (slug, cp) in &cfg.parent_config.custom_presets {
                let selected = slug == cur_slug;
                let lbl = format!("{} (custom)##swcp_{slug}", cp.label);
                if ui.selectable_config(&lbl).selected(selected).build() {
                    let s = slug.clone();
                    let sched = cp.schedule.clone();
                    update_config(
                        |c| {
                            c.parent_config.schedule_preset = s;
                            c.parent_config.race_schedule = sched;
                        },
                        cfg.mode == "parent_farmer",
                        false,
                    );
                    if cfg.mode != "parent_farmer" {
                        reask_now();
                    }
                }
            }
        }

        // Custom Race Picker controls
        ui.dummy([0.0, 2.0]);
        let pick_lbl = if st.show_race_picker {
            format!("Hide Race Picker ({})", cfg.parent_config.race_schedule.len())
        } else {
            format!("Select Races ({})", cfg.parent_config.race_schedule.len())
        };
        if btn(ui, "##sw_tog_races", &pick_lbl) {
            st.show_race_picker = !st.show_race_picker;
        }
        if has_overrides {
            if let Some(bs) = base_sched {
                ui.same_line();
                if btn(ui, "##sw_race_reset", "Reset to Preset") {
                    let sched = bs.clone();
                    update_config(
                        |c| c.parent_config.race_schedule = sched,
                        cfg.mode == "parent_farmer",
                        false,
                    );
                    if cfg.mode != "parent_farmer" {
                        reask_now();
                    }
                }
            }
        }
        if !cfg.parent_config.race_schedule.is_empty() {
            ui.same_line();
            if btn(ui, "##sw_race_clear", "Clear All") {
                update_config(
                    |c| {
                        c.parent_config.race_schedule.clear();
                        c.parent_config.schedule_preset = "none".into();
                    },
                    cfg.mode == "parent_farmer",
                    false,
                );
                if cfg.mode != "parent_farmer" {
                    reask_now();
                }
            }
        }

        if st.show_race_picker && !cat.schedule_turns.is_empty() {
            ui.dummy([0.0, 4.0]);
            if let Some(pick) = sweepy_chip_choice(
                ui,
                "##sw_rc_yr",
                &["All", "Selected", "Junior", "Classic", "Senior"],
                st.race_year_tab,
                w,
            ) {
                st.race_year_tab = pick;
            }
            if let Some(pick) = sweepy_chip_choice(
                ui,
                "##sw_rc_gr",
                &["G1", "G1-G2", "All Grades"],
                st.race_grade_tab,
                w,
            ) {
                st.race_grade_tab = pick;
            }
            if !narrow {
                ui.same_line();
            }
            if let Some(pick) = sweepy_chip_choice(
                ui,
                "##sw_rc_sf",
                &["Any", "Turf", "Dirt"],
                st.race_surface_tab,
                w,
            ) {
                st.race_surface_tab = pick;
            }
            ui.set_next_item_width((w - 12.0).max(160.0));
            ui.input_text("##sw_rc_q", &mut st.race_search)
                .hint("Search race, turn (T31), track, 2000m...")
                .build();

            let rq = st.race_search.trim().to_ascii_lowercase();
            let goal_by_turn: std::collections::HashMap<i64, i64> = cat
                .career_goals_for_card(snap.telemetry.card_id)
                .iter()
                .filter(|g| g.kind == 1 && g.cond_id > 0)
                .map(|g| (g.turn, g.cond_id))
                .collect();

            let list_w = (w - 8.0).max(200.0);
            let list_h = 280.0 * dpi(ui);
            let mut pending_toggle: Option<(String, Option<i64>)> = None;

            ui.child_window("##sw_race_list")
                .size([list_w, list_h])
                .border(true)
                .build(|| {
                    let mut shown_turns = 0usize;
                    for sturn in &cat.schedule_turns {
                        let t_key = sturn.turn.to_string();
                        let cur_pid = cfg.parent_config.race_schedule.get(&t_key).copied();
                        let preset_pid = base_sched.and_then(|bs| bs.get(&t_key)).copied();
                        let goal_pid = goal_by_turn.get(&sturn.turn).copied();

                        // Year / Selected tab filter
                        let yr_ok = match st.race_year_tab {
                            1 => cur_pid.is_some() || preset_pid.is_some(),
                            2 => sturn.year == 1,
                            3 => sturn.year == 2,
                            4 => sturn.year == 3,
                            _ => true,
                        };
                        if !yr_ok {
                            continue;
                        }

                        // Filter races inside this turn
                        let mut matching: Vec<&crate::sweepy::catalog::ScheduleRace> = Vec::new();
                        for r in &sturn.races {
                            let is_sel = cur_pid == Some(r.program_id);
                            let in_pre = preset_pid == Some(r.program_id);
                            let is_pinned_row = is_sel || in_pre;

                            if !rq.is_empty() {
                                let dist_lbl = match r.dist_cat {
                                    0 => "sprint",
                                    1 => "mile",
                                    2 => "medium med",
                                    3 => "long",
                                    _ => "",
                                };
                                let grd_lbl = if r.ground == 2 { "dirt" } else { "turf" };
                                let hay = format!(
                                    "t{} {} {} {} {}m {} {} {}",
                                    sturn.turn,
                                    sturn.label,
                                    r.name,
                                    r.grade_label,
                                    r.distance,
                                    dist_lbl,
                                    grd_lbl,
                                    r.track
                                )
                                .to_ascii_lowercase();
                                if !hay.contains(&rq) {
                                    continue;
                                }
                            } else {
                                // When not searching, always keep currently selected or preset-skipped races visible
                                if !is_pinned_row {
                                    let grade_ok = match st.race_grade_tab {
                                        0 => r.grade <= 100,
                                        1 => r.grade <= 200,
                                        _ => true,
                                    };
                                    if !grade_ok {
                                        continue;
                                    }
                                    let surf_ok = match st.race_surface_tab {
                                        1 => r.ground == 1,
                                        2 => r.ground == 2,
                                        _ => true,
                                    };
                                    if !surf_ok {
                                        continue;
                                    }
                                }
                            }
                            matching.push(r);
                        }

                        if matching.is_empty() {
                            continue;
                        }
                        shown_turns += 1;

                        let hdr_col = if cur_pid.is_some() {
                            GOOD
                        } else if preset_pid.is_some() {
                            WARN
                        } else {
                            DIM
                        };
                        let hdr_txt = if goal_pid.is_some() {
                            format!("T{} · {}  [Career Goal]", sturn.turn, sturn.label)
                        } else {
                            format!("T{} · {}", sturn.turn, sturn.label)
                        };
                        ui.text_colored(hdr_col, &hdr_txt);

                        for r in matching {
                            let is_sel = cur_pid == Some(r.program_id);
                            let in_pre = preset_pid == Some(r.program_id);
                            let is_goal = goal_pid == Some(r.program_id);
                            let (prefix, col) = match (is_sel, in_pre) {
                                (true, true) => ("[x] ", GOOD),
                                (true, false) => ("[+] ", GOLD),
                                (false, true) => ("[-] ", WARN),
                                (false, false) => (
                                    "[ ] ",
                                    if r.grade <= 100 { TEXT } else { DIM },
                                ),
                            };
                            let surf = if r.ground == 2 { "Dirt" } else { "Turf" };
                            let dcat = match r.dist_cat {
                                0 => "Spr",
                                1 => "Mile",
                                2 => "Med",
                                3 => "Long",
                                _ => "",
                            };
                            let mut meta = format!("{} · {} {}m {}", r.grade_label, surf, r.distance, dcat);
                            if !r.track.is_empty() {
                                meta.push_str(&format!(" · {}", r.track));
                            }
                            if r.filly_only {
                                meta.push_str(" · Filly");
                            }
                            if is_goal {
                                meta.push_str(" · GOAL");
                            }
                            let row_lbl = format!(
                                "  {prefix}{} ({meta})##swrc_{}_{}",
                                r.name, sturn.turn, r.program_id
                            );
                            let _tc = ui.push_style_color(StyleColor::Text, col);
                            if ui.selectable_config(&row_lbl).selected(is_sel).build() {
                                if is_sel {
                                    pending_toggle = Some((t_key.clone(), None));
                                } else {
                                    pending_toggle = Some((t_key.clone(), Some(r.program_id)));
                                }
                            }
                        }
                    }
                    if shown_turns == 0 {
                        ui.text_colored(DIM, "No races match current filters.");
                    }
                });

            static RACE_PICK_ERR: OnceLock<Mutex<String>> = OnceLock::new();
            let err_slot = RACE_PICK_ERR.get_or_init(|| Mutex::new(String::new()));
            if let Some((tk, maybe_pid)) = pending_toggle {
                if let Some(pid) = maybe_pid {
                    let turn_num = tk.parse::<i64>().unwrap_or(0);
                    let raw_st = crate::sweepy::latest_state_for_guard();
                    let ctx = crate::sweepy::ScheduleValidationCtx::from_live(
                        &snap,
                        raw_st.as_ref(),
                        &cfg,
                    );
                    match crate::sweepy::validate_schedule_pick(
                        turn_num,
                        pid,
                        &cfg.parent_config.race_schedule,
                        &ctx,
                    ) {
                        Ok(_) => {
                            if let Ok(mut e) = err_slot.lock() {
                                e.clear();
                            }
                            update_config(
                                |c| {
                                    c.parent_config.race_schedule.insert(tk, pid);
                                    c.parent_config.schedule_preset = "custom".into();
                                },
                                cfg.mode == "parent_farmer",
                                false,
                            );
                            if cfg.mode != "parent_farmer" {
                                reask_now();
                            }
                        }
                        Err(reason) => {
                            if let Ok(mut e) = err_slot.lock() {
                                *e = reason;
                            }
                        }
                    }
                } else {
                    if let Ok(mut e) = err_slot.lock() {
                        e.clear();
                    }
                    update_config(
                        |c| {
                            c.parent_config.race_schedule.remove(&tk);
                            if c.parent_config.race_schedule.is_empty() {
                                c.parent_config.schedule_preset = "none".into();
                            } else {
                                c.parent_config.schedule_preset = "custom".into();
                            }
                        },
                        cfg.mode == "parent_farmer",
                        false,
                    );
                    if cfg.mode != "parent_farmer" {
                        reask_now();
                    }
                }
            }
            if let Ok(e) = err_slot.lock() {
                if !e.is_empty() {
                    text_wrapped_colored(ui, BAD, &format!("Blocked: {e}"));
                }
            }
            if narrow {
                text_wrapped_colored(ui, DIM, "Legend: [x] Preset · [+] Custom · [-] Skipped (1 race/turn)");
            } else {
                ui.text_colored(DIM, "Legend: [x] Preset · [+] Custom add/swap · [-] Preset skipped (1 race/turn)");
            }
        }
    }

    // Parent Farmer Spark/Skill/Event Configuration (when Parent Farmer mode active)
    if cfg.mode == "parent_farmer" {
        ui.dummy([0.0, 4.0]);
        let f_label = if cfg.parent_config.filter_preset == "all" {
            "Spark Filters (All)"
        } else {
            "Spark Filters (Custom)"
        };
        if btn(ui, "##sw_tog_filters", f_label) {
            st.show_filters = !st.show_filters;
        }
        ui.same_line();
        let se_label = format!(
            "Skills ({}) & Locks ({})",
            cfg.parent_config.target_skills.len(),
            cfg.parent_config.event_locks.len()
        );
        if btn(ui, "##sw_tog_se", &se_label) {
            st.show_skills_events = !st.show_skills_events;
        }

        // Collapsible Spark Filters
        if st.show_filters && !cat.filter_rows.is_empty() {
            ui.dummy([0.0, 4.0]);
            if btn(ui, "##sw_flt_all", "Select All Filters") {
                update_config(
                    |c| {
                        c.parent_config.filter_masks = PARENT_FILTER_FULL_MASKS.to_vec();
                        c.parent_config.filter_preset = "all".into();
                    },
                    true,
                    false,
                );
            }
            for (r_idx, row) in cat.filter_rows.iter().enumerate() {
                let cur_mask = cfg
                    .parent_config
                    .filter_masks
                    .get(r_idx)
                    .copied()
                    .unwrap_or_else(|| PARENT_FILTER_FULL_MASKS.get(r_idx).copied().unwrap_or(1));
                ui.text_colored(GOLD, &format!("{}:", row.label));
                let cols = if narrow { 3 } else { 5 };
                for (o_idx, opt) in row.options.iter().enumerate() {
                    if o_idx % cols != 0 {
                        ui.same_line();
                    }
                    let mut checked = (cur_mask & (1u32 << opt.bit)) != 0;
                    let cb_id = format!("{}##swf_{}_{}", opt.label, r_idx, opt.bit);
                    if ui.checkbox(&cb_id, &mut checked) {
                        let mut new_masks = cfg.parent_config.filter_masks.clone();
                        while new_masks.len() < PARENT_FILTER_ROW_WIDTHS.len() {
                            new_masks.push(PARENT_FILTER_FULL_MASKS[new_masks.len()]);
                        }
                        let mut m = new_masks[r_idx];
                        if checked {
                            m |= 1u32 << opt.bit;
                        } else {
                            m &= !(1u32 << opt.bit);
                        }
                        if m == 0 {
                            m = PARENT_FILTER_FULL_MASKS[r_idx];
                        }
                        new_masks[r_idx] = m;
                        let is_all = new_masks == PARENT_FILTER_FULL_MASKS;
                        update_config(
                            |c| {
                                c.parent_config.filter_masks = new_masks;
                                c.parent_config.filter_preset = if is_all { "all".into() } else { "custom".into() };
                            },
                            true,
                            false,
                        );
                    }
                }
            }
        }

        // Collapsible Target Skills & Event Locks
        if st.show_skills_events {
            ui.dummy([0.0, 6.0]);
            let deck_skills = cat.deck_skill_ids(snap.telemetry.card_id, &snap.telemetry.support_card_ids);
            let deck_events = cat.collect_deck_events(snap.telemetry.card_id, &snap.telemetry.support_card_ids);

            ui.text_colored(GOLD, "Target Skills (priority order):");
            ui.text_colored(DIM, "Add style velocity:");
            let mut row_x = if narrow { 0.0_f32 } else { ui.calc_text_size("Add style velocity:")[0] + 10.0 };
            for (bi, (lbl, id, list)) in [
                ("Front", "fr", crate::sweepy::FRONT_RUNNER_VELOCITY_TARGET_SKILLS),
                ("Pace", "pc", crate::sweepy::PACE_CHASER_VELOCITY_TARGET_SKILLS),
                ("Late", "ls", crate::sweepy::LATE_SURGER_VELOCITY_TARGET_SKILLS),
                ("End", "ec", crate::sweepy::END_CLOSER_VELOCITY_TARGET_SKILLS),
            ]
            .iter()
            .enumerate()
            {
                let bw = ui.calc_text_size(&format!("+{lbl}"))[0] + 16.0;
                if (!narrow || bi > 0) && row_x + bw <= w {
                    ui.same_line();
                    row_x += bw + 6.0;
                } else {
                    row_x = bw + 6.0;
                }
                if ui.small_button(&format!("+{lbl}##ts_add_{id}_vel")) {
                    update_config(
                        |c| {
                            for &sid in *list {
                                if !c.parent_config.target_skills.contains(&sid) {
                                    c.parent_config.target_skills.push(sid);
                                }
                            }
                        },
                        true,
                        false,
                    );
                }
            }
            if !cfg.parent_config.target_skills.is_empty() {
                let cw_btn = ui.calc_text_size("Clear")[0] + 16.0;
                if row_x + cw_btn <= w {
                    ui.same_line();
                }
                if ui.small_button("Clear##ts_clear_all") {
                    update_config(|c| c.parent_config.target_skills.clear(), true, false);
                }
            }
            let ts_buy_lbl = if cfg.auto_buy_min_hint_lvl3 {
                "Auto-buy Target Skills after each Inspiration (T31 / T55, Hint Lv3+)"
            } else {
                "Auto-buy Target Skills after each Inspiration (T31 / T55)"
            };
            if sweepy_toggle_row(
                ui,
                "##sw_buy_targets",
                ts_buy_lbl,
                cfg.parent_config.auto_buy_target_skills,
                w,
            ) {
                let nxt = !cfg.parent_config.auto_buy_target_skills;
                update_config(|c| c.parent_config.auto_buy_target_skills = nxt, false, false);
            }
            if !cfg.parent_config.target_skills.is_empty() {
                for (idx, &sid) in cfg.parent_config.target_skills.iter().enumerate() {
                    ui.text_colored(GOOD, &format!("{}. {}", idx + 1, cat.skill_name(sid)));
                    ui.same_line();
                    if idx > 0 && ui.small_button(&format!("^##ts_u_{sid}")) {
                        let mut nxt = cfg.parent_config.target_skills.clone();
                        nxt.swap(idx - 1, idx);
                        update_config(|c| c.parent_config.target_skills = nxt, true, false);
                    }
                    ui.same_line();
                    if idx + 1 < cfg.parent_config.target_skills.len() && ui.small_button(&format!("v##ts_d_{sid}")) {
                        let mut nxt = cfg.parent_config.target_skills.clone();
                        nxt.swap(idx, idx + 1);
                        update_config(|c| c.parent_config.target_skills = nxt, true, false);
                    }
                    ui.same_line();
                    if ui.small_button(&format!("x##ts_x_{sid}")) {
                        let mut nxt = cfg.parent_config.target_skills.clone();
                        nxt.retain(|&x| x != sid);
                        update_config(|c| c.parent_config.target_skills = nxt, true, false);
                    }
                }
            } else {
                ui.text_colored(DIM, "  None selected");
            }

            ui.set_next_item_width((w - 12.0).max(160.0));
            ui.input_text("##sw_sk_q", &mut st.skill_search)
                .hint("Search skill to add...")
                .build();
            let q = st.skill_search.trim().to_ascii_lowercase();
            let mut shown = 0usize;
            for pass in 0..2 {
                // Pass 0 = deck skills first, Pass 1 = remaining
                for sk in &cat.parent_skills {
                    let in_deck = deck_skills.contains(&sk.sid);
                    if (pass == 0) != in_deck {
                        continue;
                    }
                    if cfg.parent_config.target_skills.contains(&sk.sid) {
                        continue;
                    }
                    if !q.is_empty() && !sk.name.to_ascii_lowercase().contains(&q) {
                        continue;
                    }
                    if q.is_empty() && !in_deck && shown >= 8 {
                        break;
                    }
                    let tag = if in_deck { "[Deck] " } else { "" };
                    if ui.small_button(&format!("+ {tag}{}##add_sk_{}", sk.name, sk.sid)) {
                        let mut nxt = cfg.parent_config.target_skills.clone();
                        nxt.push(sk.sid);
                        update_config(|c| c.parent_config.target_skills = nxt, true, false);
                    }
                    shown += 1;
                    if shown >= 12 {
                        break;
                    }
                }
                if shown >= 12 {
                    break;
                }
            }

            ui.dummy([0.0, 6.0]);
            ui.text_colored(BLUE, "Event Choice Locks:");
            if let Some(pick) = sweepy_chip_choice(ui, "##sw_ev_tab", &["Deck", "Locked", "All"], st.event_tab, w) {
                st.event_tab = pick;
            }
            ui.set_next_item_width((w - 12.0).max(160.0));
            ui.input_text("##sw_ev_q", &mut st.event_search)
                .hint("Filter events...")
                .build();

            let eq = st.event_search.trim().to_ascii_lowercase();
            let mut rows: Vec<(String, String, String, Vec<String>)> = Vec::new();
            if st.event_tab == 0 {
                for r in &deck_events {
                    rows.push((r.key.clone(), r.title.clone(), r.owner_label.clone(), r.choices.clone()));
                }
            } else if st.event_tab == 1 {
                for k in cfg.parent_config.event_locks.keys() {
                    if let Some(ev) = cat.lookup_event_by_key(k) {
                        rows.push((
                            k.clone(),
                            ev.title.clone(),
                            cat.owner_label(k, ev),
                            ev.choices.iter().map(|c| c.summary.clone()).collect(),
                        ));
                    }
                }
            } else {
                for (k, ev) in &cat.parent_overrides {
                    rows.push((
                        k.clone(),
                        ev.title.clone(),
                        cat.owner_label(k, ev),
                        ev.choices.iter().map(|c| c.summary.clone()).collect(),
                    ));
                }
                for (k, ev) in &cat.parent_events {
                    if cat.override_sids.contains(k) {
                        continue;
                    }
                    rows.push((
                        k.clone(),
                        ev.title.clone(),
                        cat.owner_label(k, ev),
                        ev.choices.iter().map(|c| c.summary.clone()).collect(),
                    ));
                }
            }

            let mut ev_shown = 0usize;
            for (k, title, owner, choices) in rows {
                if !eq.is_empty() {
                    let hay = format!("{title} {owner} {}", choices.join(" ")).to_ascii_lowercase();
                    if !hay.contains(&eq) {
                        continue;
                    }
                }
                let pinned = cfg.parent_config.event_locks.get(&k).copied();
                let pin_tag = pinned.map(|c| format!("[#{}] ", c + 1)).unwrap_or_default();
                let is_sel = st.selected_event_key == k;
                if ui
                    .selectable_config(&format!("{pin_tag}{title} — {owner}##swev_{k}"))
                    .selected(is_sel)
                    .build()
                {
                    st.selected_event_key = if is_sel { String::new() } else { k.clone() };
                }
                if st.selected_event_key == k {
                    ui.indent();
                    if ui.small_button(&format!(
                        "{}Auto##pin_auto_{k}",
                        if pinned.is_none() { "* " } else { "" }
                    )) {
                        let key_rm = k.clone();
                        update_config(
                            |c| {
                                c.parent_config.event_locks.remove(&key_rm);
                            },
                            true,
                            false,
                        );
                    }
                    for (ci, summary) in choices.iter().enumerate() {
                        let is_p = pinned == Some(ci as i32);
                        let star = if is_p { "* " } else { "" };
                        let short_s: String = summary.chars().take(65).collect();
                        if ui.small_button(&format!("{star}#{}: {short_s}##pin_{k}_{ci}", ci + 1)) {
                            let key_ins = k.clone();
                            update_config(
                                |c| {
                                    c.parent_config.event_locks.insert(key_ins, ci as i32);
                                },
                                true,
                                false,
                            );
                        }
                    }
                    ui.unindent();
                }
                ev_shown += 1;
                if ev_shown >= 15 {
                    break;
                }
            }
            if ev_shown == 0 {
                ui.text_colored(DIM, "  No matching events (open a career for Deck tab)");
            }
        }
    }

    // Recent log tail
    if !snap.logs.is_empty() {
        ui.dummy([0.0, 6.0]);
        if btn(
            ui,
            "##sw_tog_logs",
            if st.show_logs { "Hide recent log" } else { "Show recent log" },
        ) {
            st.show_logs = !st.show_logs;
        }
        if st.show_logs {
            for line in snap.logs.iter().rev().take(8).rev() {
                text_wrapped_colored(ui, DIM, line);
            }
        }
    }
}

// ── Floating In-Game Sweepy HUD Window (visible outside Insert menu!) ────────

pub(crate) fn draw_hud_window(ui: &Ui) {
    if crate::overlay::is_all_ingame_ui_hidden() || !is_hud_open() {
        return;
    }
    let cfg = get_config();
    let snap = get_ui_snapshot();
    let [dw, dh] = ui.io().display_size;
    let layout_mode = HudLayoutMode::from_str(&cfg.hud_layout_mode);
    if is_portrait_viewport(dw, dh, layout_mode) {
        draw_portrait_hud_window(ui, &cfg, &snap);
        return;
    }
    if let Ok(mut st) = ui_state().lock() {
        st.portrait_was_active = false;
    }
    let d = dpi(ui);
    let (def_w, def_h) = (440.0 * d, 275.0 * d);
    let (px, py, sw, sh) = crate::settings::win_rect("sweepy_hud")
        .map(|r| (r[0], r[1], r[2], r[3]))
        .unwrap_or(((dw - def_w - 18.0).max(14.0), 18.0, def_w, def_h));

    let _style = panel_style(ui);
    let _rounding = ui.push_style_var(StyleVar::WindowRounding(12.0));
    let _pad = ui.push_style_var(StyleVar::WindowPadding([12.0 * d, 10.0 * d]));
    let hero_col = category_color(&snap.advice.category);
    let _border = ui.push_style_color(StyleColor::Border, [hero_col[0], hero_col[1], hero_col[2], 0.65]);

    ui.window("Trackside · Sweepy Advisor##sweepy_hud")
        .position([px, py], Condition::FirstUseEver)
        .size([sw, sh], Condition::FirstUseEver)
        .title_bar(false)
        .resizable(true)
        .build(|| {
            let pos = ui.window_pos();
            let sz = ui.window_size();
            crate::settings::set_win_rect("sweepy_hud", [pos[0], pos[1], sz[0], sz[1]]);

            // Header bar: title + status + quick hide button
            {
                let _f = opt_semibold(ui, false);
                ui.text_colored(accent(), "SWEEPY ADVISOR");
            }
            ui.same_line();
            let dot_col = match snap.brain_status.as_str() {
                "ready" => GOOD,
                "error" | "no_key" => BAD,
                _ => WARN,
            };
            status_dot(ui, dot_col, &snap.brain_detail);
            let pop_w = ui.calc_text_size("Pop Out")[0] + 14.0 * d;
            let right_x = ui.window_size()[0] - (pop_w + 34.0 * d);
            ui.same_line_with_pos(right_x.max(120.0));
            {
                let _c = ui.push_style_color(StyleColor::Button, [0.14, 0.30, 0.44, 1.0]);
                if ui.small_button("Pop Out##sw_hud_pop") {
                    crate::sweepy::web_ui::open_popout_window();
                }
                if ui.is_item_hovered() {
                    ui.tooltip(|| ui.text("Open Sweepy in a standalone movable desktop window"));
                }
            }
            ui.same_line();
            if ui.small_button("x##sw_hud_close") {
                crate::overlay::set_all_ingame_ui_hidden(true);
            }
            if ui.is_item_hovered() {
                ui.tooltip(|| ui.text("Hide all in-game UI including Race summary (persists; restore in Pop-Out or Insert -> Sweepy)"));
            }

            ui.separator();
            ui.dummy([0.0, 2.0]);

            // Hero Advice Banner (colored accent bar on left)
            {
                let p0 = ui.cursor_screen_pos();
                let dl = ui.get_window_draw_list();
                dl.add_rect(
                    [p0[0], p0[1]],
                    [p0[0] + 5.0 * d, p0[1] + 44.0 * d],
                    hero_col,
                )
                .filled(true)
                .rounding(2.5)
                .build();
                ui.set_cursor_pos([ui.cursor_pos()[0] + 12.0 * d, ui.cursor_pos()[1]]);
                {
                    let _f = opt_semibold(ui, true);
                    text_wrapped_colored(ui, hero_col, &snap.advice.headline);
                }
                if !snap.advice.subline.is_empty() {
                    ui.set_cursor_pos([ui.cursor_pos()[0] + 12.0 * d, ui.cursor_pos()[1]]);
                    text_wrapped_colored(ui, TEXT, &snap.advice.subline);
                }
                for extra in snap.advice.extra_lines.iter().take(6) {
                    ui.set_cursor_pos([ui.cursor_pos()[0] + 12.0 * d, ui.cursor_pos()[1]]);
                    ui.text_colored(BLUE, &format!("• {extra}"));
                }
            }

            // Telemetry + Facility Strip (when a career is loaded)
            let t = &snap.telemetry;
            if t.active {
                ui.dummy([0.0, 4.0]);
                ui.separator();
                ui.dummy([0.0, 2.0]);

                let (mood_lbl, mood_col) = mood_info(t.mood);
                let e_col = if t.vital >= 55 {
                    GOOD
                } else if t.vital >= 35 {
                    WARN
                } else {
                    BAD
                };
                ui.text_colored(TEXT, &format!("{} [{}]", t.chara_name, t.scenario_label));
                ui.text_colored(e_col, &format!("HP {}/{}", t.vital, t.max_vital));
                ui.same_line();
                ui.text_colored(
                    DIM,
                    &format!("| T{} | Sum:{} | SP:{} | ", t.turn, summer_countdown(t.turn), t.sp),
                );
                ui.same_line_with_spacing(0.0, 0.0);
                ui.text_colored(mood_col, mood_lbl);

                if t.scenario_id == 5 {
                    let act_s = if t.gm_active_goddess.is_empty() {
                        String::new()
                    } else {
                        format!(" · Active: {}", t.gm_active_goddess)
                    };
                    ui.text_colored(
                        GOLD,
                        &format!(
                            "Goddesses R:{} B:{} Y:{} · Frags {}/15{act_s}",
                            t.gm_levels[0], t.gm_levels[1], t.gm_levels[2], t.gm_fragments
                        ),
                    );
                } else if t.scenario_id == 3 {
                    ui.text_colored(
                        PINK,
                        &format!(
                            "Da:{} Pa:{} Vo:{} Vi:{} Me:{} · Songs:{}",
                            t.live_perf[0], t.live_perf[1], t.live_perf[2], t.live_perf[3], t.live_perf[4],
                            t.live_mastered
                        ),
                    );
                }

                if cfg.strategy_coach.enabled {
                    let bp = &cfg.strategy_coach.blueprint;
                    let rt = gemini::get_runtime_status();
                    let c_col = match rt.state.as_str() {
                        "exhausted" | "error" => BAD,
                        "working" => WARN,
                        _ => BLUE,
                    };
                    ui.text_colored(
                        c_col,
                        &format!(
                            "Coach [{}]: {}/{}/{}/{}/{} · G {}/{}/{} · {}",
                            cfg.strategy_coach.backend.to_uppercase(),
                            bp.target_stats[0],
                            bp.target_stats[1],
                            bp.target_stats[2],
                            bp.target_stats[3],
                            bp.target_stats[4],
                            bp.target_goddess_levels[0],
                            bp.target_goddess_levels[1],
                            bp.target_goddess_levels[2],
                            rt.detail,
                        ),
                    );
                }

                // Live NN V(s) Run Quality & Door Gauge
                if let Some(cp) = &t.pace_checkpoint {
                    let (p_col, prefix) = match cp.verdict.as_str() {
                        "restart" => (BAD, "!! "),
                        "behind" => (WARN, ""),
                        "early" => (DIM, ""),
                        "parent" => (PACE_ON, ""),
                        _ => (GOOD, ""),
                    };
                    if cp.verdict == "restart" {
                        let _f = opt_semibold(ui, false);
                        text_wrapped_colored(ui, p_col, &format!("{prefix}{} — {}", cp.headline, cp.detail));
                    } else {
                        text_wrapped_colored(ui, p_col, &format!("{prefix}{} · {}", cp.headline, cp.detail));
                    }
                }

                // Compact 5-facility gains strip
                ui.dummy([0.0, 3.0]);
                let labels = ["SPD", "STA", "POW", "GUT", "WIT"];
                for idx in 0..5 {
                    let is_pick = snap.advice.highlight_facility == Some(idx);
                    let f = &t.facilities[idx];
                    let (cur, _cap) = t.stats[idx];
                    let fail_s = if f.fail > 0 { format!(" {}%", f.fail) } else { String::new() };
                    let chip_txt = format!("{} {} ({:+}{})", labels[idx], cur, f.stat, fail_s);
                    let (plate, ink, brd) = if is_pick {
                        ([0.10, 0.28, 0.16, 1.0], GOOD, Some(GOOD))
                    } else {
                        ([0.12, 0.14, 0.16, 1.0], DIM, None)
                    };
                    if idx > 0 && idx != 3 {
                        ui.same_line();
                    }
                    opt_chip(ui, &chip_txt, plate, ink, brd);
                }
            }

            // Active multi-choice event panel
            if let Some(ev) = &snap.event_view {
                ui.dummy([0.0, 4.0]);
                ui.separator();
                ui.text_colored(PINK, &format!("Event: {}", ev.title));
                for ch in &ev.choices {
                    let is_pick = snap.advice.highlight_choice_slot == Some(ch.slot);
                    let col = if is_pick { GOOD } else { TEXT };
                    let prefix = if is_pick { "★ " } else { "  " };
                    text_wrapped_colored(ui, col, &format!("{prefix}Choice {}: {}", ch.slot, ch.summary));
                }
            }

            // Bottom quick action bar
            ui.dummy([0.0, 4.0]);
            ui.separator();
            ui.dummy([0.0, 2.0]);
            let ap_on = autoplay::is_enabled();
            let ap_lbl = if ap_on {
                if cfg.autoplay_dry_run {
                    "AUTO: DRY [F8]##sw_q_ap"
                } else {
                    "AUTO: ON [F8]##sw_q_ap"
                }
            } else {
                "AUTO: OFF [F8]##sw_q_ap"
            };
            {
                let btn_col = if ap_on {
                    if cfg.autoplay_dry_run {
                        [0.45, 0.34, 0.08, 1.0]
                    } else {
                        [0.10, 0.44, 0.22, 1.0]
                    }
                } else {
                    [0.20, 0.22, 0.26, 1.0]
                };
                let _c = ui.push_style_color(StyleColor::Button, btn_col);
                if ui.small_button(ap_lbl) {
                    autoplay::toggle("HUD button");
                }
            }
            ui.same_line();
            if ui.small_button("Re-ask##sw_q_reask") {
                reask_now();
            }
            ui.same_line();
            if ui.small_button("Reset##sw_q_reset") {
                reset_session();
            }
            ui.same_line();
            let mode_lbl = if cfg.mode == "parent_farmer" {
                "Parent##sw_q_mode"
            } else {
                "Score##sw_q_mode"
            };
            if ui.small_button(mode_lbl) {
                let nxt = if cfg.mode == "parent_farmer" { "scoremaxxer" } else { "parent_farmer" };
                update_config(|c| c.mode = nxt.into(), true, false);
            }
            if cfg.mode != "parent_farmer" {
                ui.same_line();
                let sc_lbl = if cfg.force_schedule_in_scoremaxxer {
                    format!("Sched:{}##sw_q_sc", cfg.parent_config.race_schedule.len())
                } else {
                    "Sched:OFF##sw_q_sc".into()
                };
                let sc_col = if cfg.force_schedule_in_scoremaxxer {
                    [0.10, 0.36, 0.24, 1.0]
                } else {
                    [0.20, 0.22, 0.26, 1.0]
                };
                let _c = ui.push_style_color(StyleColor::Button, sc_col);
                if ui.small_button(&sc_lbl) {
                    let nxt = !cfg.force_schedule_in_scoremaxxer;
                    update_config(|c| c.force_schedule_in_scoremaxxer = nxt, false, false);
                    reask_now();
                }
            }
            ui.same_line();
            {
                let coach_on = cfg.strategy_coach.enabled;
                let c_lbl = if coach_on {
                    format!("Coach:{}##sw_q_coach", cfg.strategy_coach.backend.to_uppercase())
                } else {
                    "Coach:OFF##sw_q_coach".into()
                };
                let c_col = if coach_on {
                    [0.24, 0.22, 0.52, 1.0]
                } else {
                    [0.20, 0.22, 0.26, 1.0]
                };
                let _c = ui.push_style_color(StyleColor::Button, c_col);
                if ui.small_button(&c_lbl) {
                    let nxt = !coach_on;
                    gemini::clear_llm_pause();
                    update_config(|c| c.strategy_coach.enabled = nxt, false, false);
                    reask_now();
                }
            }
            ui.same_line();
            let sk_lbl = if cfg.advise_skills { "Skills: ON##sw_q_sk" } else { "Skills: OFF##sw_q_sk" };
            if ui.small_button(sk_lbl) {
                let nxt = !cfg.advise_skills;
                update_config(|c| c.advise_skills = nxt, false, false);
                reask_now();
            }
            ui.same_line();
            let ck_lbl = if cfg.burn_clocks { "Clocks: ON##sw_q_ck" } else { "Clocks: OFF##sw_q_ck" };
            if ui.small_button(ck_lbl) {
                let nxt = !cfg.burn_clocks;
                update_config(|c| c.burn_clocks = nxt, false, false);
            }
            let ap_st = autoplay::status();
            if ap_on || ap_st.starts_with("Paused:") {
                let st_col = if ap_on {
                    if cfg.autoplay_dry_run { WARN } else { GOOD }
                } else {
                    WARN
                };
                text_wrapped_colored(ui, st_col, &format!("Auto: {ap_st}"));
            }
        });
}

// ── Portrait Mode Floating Sweepy HUD (non-obstructing slim pill + drawer) ───

fn draw_portrait_hud_window(ui: &Ui, cfg: &SweepyConfig, snap: &UiSnapshot) {
    let [dw, dh] = ui.io().display_size;
    let dock = PortraitDock::from_str(&cfg.portrait_dock);
    let scale = portrait_hud_scale(dw);

    let (expanded, pos, size, force_rect) = {
        let Ok(mut st) = ui_state().lock() else { return };
        let viewport_changed = (st.portrait_last_viewport[0] - dw).abs() > 2.0
            || (st.portrait_last_viewport[1] - dh).abs() > 2.0;
        if viewport_changed || !st.portrait_was_active {
            st.portrait_last_viewport = [dw, dh];
            st.portrait_was_active = true;
            st.portrait_force_rect = true;
        }
        if !st.portrait_pos_loaded {
            st.portrait_pos_loaded = true;
            if let Some(saved) = crate::settings::win_rect("sweepy_hud_portrait") {
                st.portrait_custom_pos = Some([saved[0], saved[1]]);
            }
        }

        let rect = compute_portrait_hud_rect(dw, dh, st.portrait_expanded, dock);
        let raw_pos = if let Some(cp) = st.portrait_custom_pos {
            // Keep custom X/Y when dragged, clamped strictly inside viewport bounds
            clamp_hud_pos(cp, [rect.w, rect.h], dw, dh)
        } else {
            [rect.x, rect.y]
        };
        if let Some(cp) = st.portrait_custom_pos {
            if (cp[0] - raw_pos[0]).abs() > 1.0 || (cp[1] - raw_pos[1]).abs() > 1.0 {
                st.portrait_custom_pos = Some(raw_pos);
                st.portrait_force_rect = true;
            }
        }
        let force = st.portrait_force_rect;
        st.portrait_force_rect = false;
        (st.portrait_expanded, raw_pos, [rect.w, rect.h], force)
    };

    let hero_col = category_color(&snap.advice.category);
    let pace_border = parse_pace_gauge(snap)
        .filter(|pg| pg.tier == PaceTier::Glue)
        .map(|pg| pg.color)
        .unwrap_or(hero_col);
    let _style = panel_style(ui);
    let bg_alpha = if expanded { 0.94 } else { 0.88 };
    let _bg = ui.push_style_color(StyleColor::WindowBg, [0.052, 0.060, 0.065, bg_alpha]);
    let _border = ui.push_style_color(
        StyleColor::Border,
        [
            pace_border[0],
            pace_border[1],
            pace_border[2],
            if expanded { 0.68 } else { 0.56 },
        ],
    );
    let _rounding = ui.push_style_var(StyleVar::WindowRounding(if expanded { 10.0 } else { 9.0 }));
    let pad_x = if expanded { 10.0 * scale } else { 8.0 * scale };
    let pad_y = if expanded { 7.0 * scale } else { 4.0 * scale };
    let _pad = ui.push_style_var(StyleVar::WindowPadding([pad_x, pad_y]));
    let _min_sz = ui.push_style_var(StyleVar::WindowMinSize([240.0, 28.0]));
    let _sb_bg = ui.push_style_color(StyleColor::ScrollbarBg, [0.0, 0.0, 0.0, 0.0]);
    let _sb_g = ui.push_style_color(StyleColor::ScrollbarGrab, crate::theme::accent_a(0.35));

    let cond = if force_rect {
        Condition::Always
    } else {
        Condition::FirstUseEver
    };

    ui.window("Trackside · Sweepy Portrait##sweepy_hud_portrait")
        .position(pos, cond)
        .size(size, cond)
        .title_bar(false)
        .resizable(expanded)
        .scroll_bar(expanded)
        .scrollable(expanded)
        .build(|| {
            // Keep font compact and readable across 540px..1080px portrait viewports
            let font_s = (dw / 560.0).clamp(0.88, 1.22);
            ui.set_window_font_scale(font_s);

            let cur_pos = ui.window_pos();
            let cur_sz = ui.window_size();
            let mouse_down = ui.is_mouse_down(MouseButton::Left);
            if !mouse_down {
                let clamped = clamp_hud_pos(cur_pos, cur_sz, dw, dh);
                let out_of_bounds =
                    (cur_pos[0] - clamped[0]).abs() > 1.0 || (cur_pos[1] - clamped[1]).abs() > 1.0;
                if out_of_bounds {
                    if let Ok(mut st) = ui_state().lock() {
                        st.portrait_custom_pos = Some(clamped);
                        st.portrait_force_rect = true;
                    }
                    crate::settings::set_win_rect(
                        "sweepy_hud_portrait",
                        [clamped[0], clamped[1], cur_sz[0], cur_sz[1]],
                    );
                } else {
                    let moved = (cur_pos[0] - pos[0]).abs() > 2.0 || (cur_pos[1] - pos[1]).abs() > 2.0;
                    if moved {
                        if let Ok(mut st) = ui_state().lock() {
                            st.portrait_custom_pos = Some(clamped);
                        }
                        crate::settings::set_win_rect(
                            "sweepy_hud_portrait",
                            [clamped[0], clamped[1], cur_sz[0], cur_sz[1]],
                        );
                    }
                }
            }

            if !expanded {
                draw_portrait_collapsed_pill(ui, cfg, snap, hero_col, cur_pos, cur_sz, scale);
            } else {
                draw_portrait_expanded_drawer(ui, cfg, snap, dock, hero_col, cur_sz, scale);
            }
        });
}

/// Shared hover tooltip for the live Run Pace / Roll Tier / Critic V(s) badge & gauge.
fn draw_pace_tooltip(
    ui: &Ui,
    pg: &PaceGaugeInfo,
    cp: Option<&gemini::PaceCheckpoint>,
    max_w: f32,
) {
    ui.tooltip(|| {
        ui.dummy([280.0_f32.min(max_w.max(200.0)), 0.0]);
        {
            let _f = opt_semibold(ui, false);
            text_wrapped_colored(ui, pg.color, &pg.drawer_tier_text);
        }
        if let Some(v) = pg.v_val {
            let v_line = if let Some(ref dv) = pg.dv_text {
                format!("V(s): {v:.2} ({dv} vs avg)")
            } else {
                format!("V(s): {v:.2}")
            };
            ui.text_colored(TEXT, &v_line);
        }
        if let Some(pct) = pg.pct {
            let pct_line = if pct >= 50 {
                format!("Run: {pct}% (Top {}%)", (100 - pct).max(1))
            } else {
                format!("Run: {pct}% (Bottom {pct}%)")
            };
            ui.text_colored(pg.color, &pct_line);
        }
        if let Some(ref bond) = pg.bond_text {
            ui.text_colored(DIM, bond);
        }
        if let Some(ref reason) = pg.door_reason {
            text_wrapped_colored(ui, PACE_GLUE, &format!("Door Alert: {reason}"));
        }
        if let Some(cp) = cp {
            if !cp.detail.is_empty() && !cp.detail.starts_with("V ") {
                text_wrapped_colored(ui, DIM, &cp.detail);
            }
        }
    });
}

/// Ultra-minimal 1-line translucent Portrait pill (`32..44px` tall, strictly `<= 52px`):
/// `[dot] T{turn} · {SHORT_ACTION} · [{Top 2% HIGH / Bot 8% GLUE!}]   [Auto] [Pop] [+]`
#[allow(clippy::too_many_arguments)]
fn draw_portrait_collapsed_pill(
    ui: &Ui,
    cfg: &SweepyConfig,
    snap: &UiSnapshot,
    hero_col: [f32; 4],
    win_pos: [f32; 2],
    win_sz: [f32; 2],
    scale: f32,
) {
    // Left vertical category-colored accent stripe
    {
        let dl = ui.get_window_draw_list();
        dl.add_rect(
            [win_pos[0] + 2.0, win_pos[1] + 4.0],
            [win_pos[0] + 5.0, win_pos[1] + (win_sz[1] - 4.0).max(12.0)],
            hero_col,
        )
        .filled(true)
        .rounding(1.5)
        .build();
    }

    let ap_on = autoplay::is_enabled();
    let ap_btn_txt = if ap_on && cfg.autoplay_dry_run {
        "DRY"
    } else {
        "Auto"
    };
    let pop_txt = "Pop";
    let exp_txt = "+";

    let fp_x = 6.0 * scale;
    let gap = 4.0 * scale;
    let ap_w = ui.calc_text_size(ap_btn_txt)[0] + fp_x * 2.0;
    let pop_w = ui.calc_text_size(pop_txt)[0] + fp_x * 2.0;
    let exp_w = ui.calc_text_size(exp_txt)[0] + fp_x * 2.0 + 2.0;
    let right_pad = 7.0 * scale;
    let controls_total_w = ap_w + pop_w + exp_w + gap * 2.0 + right_pad;

    let lh = ui.text_line_height();
    let center_y = ((win_sz[1] - lh) * 0.5).max(3.0);
    let btn_h = (lh + 5.0).min((win_sz[1] - 6.0).max(18.0));
    let btn_y = ((win_sz[1] - btn_h) * 0.5).max(2.0);

    // Brain status dot
    let dot_col = match snap.brain_status.as_str() {
        "ready" => GOOD,
        "error" | "no_key" => BAD,
        _ => WARN,
    };
    let dot_x = win_pos[0] + 12.5 * scale;
    let dot_cy = win_pos[1] + win_sz[1] * 0.5;
    {
        ui.get_window_draw_list()
            .add_circle([dot_x, dot_cy], 3.4 * scale.min(1.15), dot_col)
            .filled(true)
            .build();
    }

    // Left text region strictly bounded before right-side action cluster
    let text_start_x = 19.0 * scale;
    let text_max_x = (win_sz[0] - controls_total_w - 6.0 * scale).max(text_start_x + 48.0);
    let mut cur_x = text_start_x;
    let sep_txt = " · ";
    let sep_w = ui.calc_text_size(sep_txt)[0];
    let sep_col = [0.48, 0.53, 0.55, 0.85];

    // 1) Turn badge (if career active)
    let t = &snap.telemetry;
    if t.active && t.turn > 0 {
        let turn_s = format!("T{}", t.turn);
        let tw = ui.calc_text_size(&turn_s)[0];
        if cur_x + tw + sep_w < text_max_x {
            ui.set_cursor_pos([cur_x, center_y]);
            ui.text_colored(DIM, &turn_s);
            cur_x += tw;
            ui.set_cursor_pos([cur_x, center_y]);
            ui.text_colored(sep_col, sep_txt);
            cur_x += sep_w;
        }
    }

    // 2) Live Percentile / Roll Tier / V(s) pill badge (measure upfront so it never clips)
    let pace_badge = format_compact_pace_badge(snap);
    let pace_gauge = parse_pace_gauge(snap);
    let badge_pad_x = 6.0 * scale;
    let badge_h = (lh + 4.0).min((win_sz[1] - 6.0).max(16.0));
    let badge_y = ((win_sz[1] - badge_h) * 0.5).max(2.0);
    let badge_w = pace_badge
        .as_ref()
        .map(|(txt, _)| {
            let _f = opt_semibold(ui, false);
            ui.calc_text_size(txt)[0] + badge_pad_x * 2.0
        })
        .unwrap_or(0.0);
    let badge_reserve = if pace_badge.is_some() {
        sep_w + badge_w + 4.0 * scale
    } else {
        0.0
    };

    // 3) Concise action headline (ellipsized cleanly to remaining width)
    let short_hl = short_portrait_headline(&snap.advice);
    let hl_avail = (text_max_x - cur_x - badge_reserve).max(46.0);
    let shown_hl = ellipsize(ui, &short_hl, hl_avail);
    ui.set_cursor_pos([cur_x, center_y]);
    let shown_hl_w = {
        let _f = opt_semibold(ui, false);
        ui.text_colored(hero_col, &shown_hl);
        ui.calc_text_size(&shown_hl)[0]
    };
    let hl_hovered = ui.is_item_hovered();
    cur_x += shown_hl_w;

    // 4) Render colored live Pace / Roll Tier pill chip
    let mut badge_hovered = false;
    if let Some((ref badge_txt, badge_col)) = pace_badge {
        if cur_x + sep_w + badge_w <= text_max_x + 2.0 {
            ui.set_cursor_pos([cur_x, center_y]);
            ui.text_colored(sep_col, sep_txt);
            cur_x += sep_w;

            let is_glue = pace_gauge
                .as_ref()
                .map(|pg| pg.tier == PaceTier::Glue)
                .unwrap_or(false);
            let p0 = [win_pos[0] + cur_x, win_pos[1] + badge_y];
            let p1 = [p0[0] + badge_w, p0[1] + badge_h];
            let fill = [
                badge_col[0],
                badge_col[1],
                badge_col[2],
                if is_glue { 0.22 } else { 0.14 },
            ];
            let brd = [
                badge_col[0],
                badge_col[1],
                badge_col[2],
                if is_glue { 0.82 } else { 0.52 },
            ];
            {
                let _f = opt_semibold(ui, false);
                let ts = ui.calc_text_size(badge_txt);
                let dl = ui.get_window_draw_list();
                dl.add_rect(p0, p1, fill)
                    .filled(true)
                    .rounding(badge_h * 0.45)
                    .build();
                dl.add_rect(p0, p1, brd)
                    .rounding(badge_h * 0.45)
                    .thickness(1.0)
                    .build();
                dl.add_text(
                    [p0[0] + badge_pad_x, p0[1] + (badge_h - ts[1]) * 0.5],
                    badge_col,
                    badge_txt,
                );
            }
            // Non-blocking hover hitbox (keeps entire pill draggable!)
            ui.set_cursor_pos([cur_x, badge_y]);
            ui.dummy([badge_w, badge_h]);
            badge_hovered = ui.is_item_hovered();
        }
    }

    // Dedicated tooltips: pace badge shows full V(s)/delta/pct/bond/door breakdown;
    // action headline shows full advice summary + autoplay status.
    if badge_hovered {
        if let Some(ref pg) = pace_gauge {
            draw_pace_tooltip(ui, pg, t.pace_checkpoint.as_ref(), win_sz[0] - 20.0);
        }
    } else if hl_hovered {
        ui.tooltip(|| {
            ui.dummy([280.0_f32.min((win_sz[0] - 24.0).max(200.0)), 0.0]);
            text_wrapped_colored(ui, hero_col, &snap.advice.headline);
            if !snap.advice.subline.is_empty() {
                text_wrapped_colored(ui, TEXT, &snap.advice.subline);
            }
            if let Some(ref pg) = pace_gauge {
                let v_s = pg
                    .v_val
                    .map(|v| format!(" · V {v:.2}"))
                    .unwrap_or_default();
                text_wrapped_colored(ui, pg.color, &format!("{}{v_s}", pg.drawer_tier_text));
            }
            let ap_st = autoplay::status();
            if !ap_st.is_empty() {
                text_wrapped_colored(ui, DIM, &format!("Autoplay: {ap_st}"));
            }
            ui.text_colored(DIM, "Drag pill to move · [+] expand");
        });
    }

    // Right-aligned minimal controls: [Auto] [Pop] [+]
    let _fp = ui.push_style_var(StyleVar::FramePadding([fp_x, 2.0]));
    let _fr = ui.push_style_var(StyleVar::FrameRounding(5.0));
    let mut rx = (win_sz[0] - controls_total_w).max(text_start_x + 44.0);

    // 1-click F8 Autoplay toggle
    {
        let (btn_col, txt_col) = if ap_on {
            if cfg.autoplay_dry_run {
                ([0.48, 0.36, 0.08, 1.0], TEXT)
            } else {
                ([0.10, 0.50, 0.26, 1.0], TEXT)
            }
        } else {
            ([0.17, 0.20, 0.24, 1.0], DIM)
        };
        let _c = ui.push_style_color(StyleColor::Button, btn_col);
        let _tc = ui.push_style_color(StyleColor::Text, txt_col);
        ui.set_cursor_pos([rx, btn_y]);
        if ui.button_with_size(&format!("{ap_btn_txt}##sw_p_ap"), [ap_w, btn_h]) {
            autoplay::toggle("Portrait HUD pill");
        }
        if ui.is_item_hovered() {
            ui.tooltip(|| {
                let state = if ap_on {
                    if cfg.autoplay_dry_run { "DRY-RUN" } else { "ON" }
                } else {
                    "OFF"
                };
                ui.text(&format!("Autoplay: {state} [F8]"));
            });
        }
    }
    rx += ap_w + gap;

    // 1-click Pop Out into standalone desktop window
    {
        let _c = ui.push_style_color(StyleColor::Button, [0.14, 0.29, 0.42, 1.0]);
        ui.set_cursor_pos([rx, btn_y]);
        if ui.button_with_size(&format!("{pop_txt}##sw_p_pop"), [pop_w, btn_h]) {
            crate::sweepy::web_ui::open_popout_window();
        }
        if ui.is_item_hovered() {
            ui.tooltip(|| ui.text("Pop Out standalone desktop window"));
        }
    }
    rx += pop_w + gap;

    // 1-click Expand into Portrait Drawer
    {
        let _c = ui.push_style_color(StyleColor::Button, crate::theme::accent_a(0.32));
        ui.set_cursor_pos([rx, btn_y]);
        if ui.button_with_size(&format!("{exp_txt}##sw_p_exp"), [exp_w, btn_h]) {
            if let Ok(mut st) = ui_state().lock() {
                st.portrait_expanded = true;
                st.portrait_force_rect = true;
            }
        }
        if ui.is_item_hovered() {
            ui.tooltip(|| ui.text("Expand Sweepy Portrait Drawer"));
        }
    }
}

/// Minimal compact Portrait drawer (`260..420px` default height, zero redundant lines):
/// Header -> Hero Advice -> 1-Line Pace / Roll Gauge Bar -> Vitals & GM -> 5-Stat Row ->
/// Top-3 Candidates -> Active Event -> Essential Quick Toggles.
fn draw_portrait_expanded_drawer(
    ui: &Ui,
    cfg: &SweepyConfig,
    snap: &UiSnapshot,
    dock: PortraitDock,
    hero_col: [f32; 4],
    win_sz: [f32; 2],
    scale: f32,
) {
    let avail_w = ui.content_region_avail()[0].max(200.0);
    let t = &snap.telemetry;

    // 1) Minimal Header Bar: [dot] SWEEPY · T{turn} {Chara}             [-] [x]
    {
        let _f = opt_semibold(ui, false);
        ui.text_colored(accent(), "SWEEPY");
    }
    ui.same_line();
    let dot_col = match snap.brain_status.as_str() {
        "ready" => GOOD,
        "error" | "no_key" => BAD,
        _ => WARN,
    };
    let hdr_meta_raw = if t.active && t.turn > 0 {
        if t.chara_name.is_empty() {
            format!("T{}", t.turn)
        } else {
            format!("T{} · {}", t.turn, t.chara_name)
        }
    } else {
        snap.brain_detail.clone()
    };
    let hdr_right_w = 56.0 * scale;
    let hdr_meta = ellipsize(ui, &hdr_meta_raw, (avail_w - hdr_right_w - 72.0 * scale).max(48.0));
    status_dot(ui, dot_col, &hdr_meta);

    let min_w = 22.0 * scale;
    let close_w = 22.0 * scale;
    let hdr_gap = 4.0 * scale;
    let hdr_btn_h = ui.text_line_height() + 4.0;
    let hdr_rx = (win_sz[0] - (min_w + close_w + hdr_gap + 10.0 * scale)).max(130.0);
    ui.same_line_with_pos(hdr_rx);
    {
        let _fp = ui.push_style_var(StyleVar::FramePadding([4.0, 1.0]));
        let _fr = ui.push_style_var(StyleVar::FrameRounding(4.0));
        {
            let _c = ui.push_style_color(StyleColor::Button, crate::theme::accent_a(0.32));
            if ui.button_with_size("-##sw_pe_min", [min_w, hdr_btn_h]) {
                if let Ok(mut st) = ui_state().lock() {
                    st.portrait_expanded = false;
                    st.portrait_force_rect = true;
                }
            }
            if ui.is_item_hovered() {
                ui.tooltip(|| ui.text("Collapse to slim Portrait pill"));
            }
        }
        ui.same_line_with_spacing(0.0, hdr_gap);
        if ui.button_with_size("x##sw_pe_close", [close_w, hdr_btn_h]) {
            crate::overlay::set_all_ingame_ui_hidden(true);
        }
        if ui.is_item_hovered() {
            ui.tooltip(|| ui.text("Hide all in-game UI including Race summary (persists; restore in Pop-Out or Insert -> Sweepy)"));
        }
    }

    ui.separator();
    ui.dummy([0.0, 2.0]);

    // 2) Hero Advice Banner (dynamic-height left accent bar + wrapped headline/subline)
    {
        let p0 = ui.cursor_screen_pos();
        let indent = 9.0 * scale;
        let base_x = ui.cursor_pos()[0];
        ui.set_cursor_pos([base_x + indent, ui.cursor_pos()[1]]);
        {
            let _f = opt_semibold(ui, true);
            text_wrapped_colored(ui, hero_col, &snap.advice.headline);
        }
        if !snap.advice.subline.is_empty() {
            ui.set_cursor_pos([base_x + indent, ui.cursor_pos()[1]]);
            text_wrapped_colored(ui, TEXT, &snap.advice.subline);
        }
        for extra in snap.advice.extra_lines.iter().take(3) {
            ui.set_cursor_pos([base_x + indent, ui.cursor_pos()[1]]);
            text_wrapped_colored(ui, BLUE, &format!("• {extra}"));
        }
        let y1 = ui.cursor_screen_pos()[1];
        ui.get_window_draw_list()
            .add_rect(
                [p0[0], p0[1]],
                [p0[0] + 3.5, (y1 - 3.0).max(p0[1] + 18.0)],
                hero_col,
            )
            .filled(true)
            .rounding(2.0)
            .build();
    }

    // 3) 1-Line Pace / Roll Gauge Bar (right under Hero Advice: Tier + V(s) + Bond + 0..100% bar)
    if let Some(pg) = parse_pace_gauge(snap) {
        ui.dummy([0.0, 3.0]);
        let card_p = ui.cursor_screen_pos();
        let card_w = avail_w;
        let pad_x = 8.0 * scale;
        let pad_y = 5.0 * scale;
        let lh = ui.text_line_height();
        let bar_h = 4.0 * scale.min(1.2);
        let has_bar = pg.pct.is_some();
        let card_h = pad_y * 2.0 + lh + if has_bar { 4.0 * scale + bar_h } else { 0.0 };

        ui.dummy([card_w, card_h]);
        let gauge_hovered = ui.is_item_hovered();

        // Build right-aligned V(s) + Bond readout
        let v_part = match (pg.v_val, pg.dv_text.as_deref()) {
            (Some(v), Some(dv)) => format!("V {v:.2} ({dv})"),
            (Some(v), None) => format!("V {v:.2}"),
            _ => String::new(),
        };
        let bond_part = pg
            .bond_text
            .as_deref()
            .map(|b| {
                if v_part.is_empty() {
                    b.to_string()
                } else {
                    format!(" · {b}")
                }
            })
            .unwrap_or_default();
        let v_w = if v_part.is_empty() {
            0.0
        } else {
            ui.calc_text_size(&v_part)[0]
        };
        let b_w = if bond_part.is_empty() {
            0.0
        } else {
            ui.calc_text_size(&bond_part)[0]
        };
        let metrics_w = v_w + b_w;

        let tier_avail = (card_w - pad_x * 2.0 - metrics_w - 14.0).max(64.0);
        let shown_tier = {
            let _f = opt_semibold(ui, false);
            ellipsize(ui, &pg.drawer_tier_text, tier_avail)
        };

        {
            let dl = ui.get_window_draw_list();
            let card_bg = [
                0.075 + pg.color[0] * 0.05,
                0.085 + pg.color[1] * 0.05,
                0.092 + pg.color[2] * 0.05,
                0.94,
            ];
            let card_brd = [
                pg.color[0],
                pg.color[1],
                pg.color[2],
                if pg.tier == PaceTier::Glue { 0.65 } else { 0.34 },
            ];
            dl.add_rect(card_p, [card_p[0] + card_w, card_p[1] + card_h], card_bg)
                .filled(true)
                .rounding(6.0)
                .build();
            dl.add_rect(card_p, [card_p[0] + card_w, card_p[1] + card_h], card_brd)
                .rounding(6.0)
                .thickness(1.0)
                .build();
            // Left roll-tier accent strip
            dl.add_rect(
                [card_p[0] + 1.0, card_p[1] + 3.0],
                [card_p[0] + 4.0, card_p[1] + card_h - 3.0],
                pg.color,
            )
            .filled(true)
            .rounding(1.5)
            .build();

            let text_y = card_p[1] + pad_y;
            let text_x = card_p[0] + pad_x + 3.0;
            {
                let _f = opt_semibold(ui, false);
                dl.add_text([text_x, text_y], pg.color, &shown_tier);
            }
            if metrics_w > 0.0 {
                let mx = card_p[0] + card_w - pad_x - metrics_w;
                if !v_part.is_empty() {
                    dl.add_text([mx, text_y], TEXT, &v_part);
                }
                if !bond_part.is_empty() {
                    dl.add_text([mx + v_w, text_y], DIM, &bond_part);
                }
            }

            // Slim 0..100% colored percentile progress bar with 25% / 50% / 80% ticks
            if let Some(pct) = pg.pct {
                let bar_x0 = text_x;
                let bar_x1 = card_p[0] + card_w - pad_x;
                let bar_w = (bar_x1 - bar_x0).max(20.0);
                let bar_y0 = text_y + lh + 4.0 * scale;
                let bar_y1 = bar_y0 + bar_h;
                dl.add_rect([bar_x0, bar_y0], [bar_x1, bar_y1], [1.0, 1.0, 1.0, 0.09])
                    .filled(true)
                    .rounding(bar_h * 0.5)
                    .build();
                let fill_w = ((pct as f32) / 100.0).clamp(0.03, 1.0) * bar_w;
                dl.add_rect([bar_x0, bar_y0], [bar_x0 + fill_w, bar_y1], pg.color)
                    .filled(true)
                    .rounding(bar_h * 0.5)
                    .build();
                for tick in [0.25_f32, 0.50, 0.80] {
                    let tx = bar_x0 + bar_w * tick;
                    dl.add_rect(
                        [tx, bar_y0 - 0.5],
                        [tx + 1.0, bar_y1 + 0.5],
                        [1.0, 1.0, 1.0, 0.22],
                    )
                    .filled(true)
                    .build();
                }
            }
        }

        if gauge_hovered {
            draw_pace_tooltip(ui, &pg, t.pace_checkpoint.as_ref(), avail_w);
        }
    }

    // 4) Compact Vitals + GM / Live Summary + 5-Stat Single Row (when career is active)
    if t.active {
        ui.dummy([0.0, 3.0]);
        let (mood_lbl, mood_col) = mood_info(t.mood);
        let e_col = if t.vital >= 55 {
            GOOD
        } else if t.vital >= 35 {
            WARN
        } else {
            BAD
        };
        let vitals_start_x = ui.cursor_pos()[0];
        let hp_txt = format!("HP {}/{}", t.vital, t.max_vital);
        let sp_sum_txt = format!("· SP {} · Sum {}", t.sp, summer_countdown(t.turn));
        let vitals_w = ui.calc_text_size(&hp_txt)[0]
            + 6.0
            + ui.calc_text_size(mood_lbl)[0]
            + 6.0
            + ui.calc_text_size(&sp_sum_txt)[0];

        ui.text_colored(e_col, &hp_txt);
        ui.same_line_with_spacing(0.0, 6.0);
        ui.text_colored(mood_col, mood_lbl);
        ui.same_line_with_spacing(0.0, 6.0);
        ui.text_colored(DIM, &sp_sum_txt);

        if t.scenario_id == 5 {
            let act_s = if t.gm_active_goddess.is_empty() {
                String::new()
            } else {
                format!(" · {}", t.gm_active_goddess)
            };
            let gm_txt = format!(
                "R:{} B:{} Y:{} · {}/15{act_s}",
                t.gm_levels[0], t.gm_levels[1], t.gm_levels[2], t.gm_fragments
            );
            let gm_w = ui.calc_text_size(&gm_txt)[0];
            if vitals_w + 14.0 * scale + gm_w <= avail_w {
                ui.same_line_with_pos((vitals_start_x + avail_w - gm_w).max(vitals_start_x + vitals_w + 10.0));
                ui.text_colored(GOLD, &gm_txt);
            } else {
                text_wrapped_colored(ui, GOLD, &format!("GM {gm_txt}"));
            }
        } else if t.scenario_id == 3 {
            text_wrapped_colored(
                ui,
                PINK,
                &format!(
                    "Da:{} Pa:{} Vo:{} Vi:{} Me:{} · Songs:{}",
                    t.live_perf[0],
                    t.live_perf[1],
                    t.live_perf[2],
                    t.live_perf[3],
                    t.live_perf[4],
                    t.live_mastered
                ),
            );
        }

        // Compact 5-Stat Single Row (SPD / STA / POW / GUT / WIT)
        // Full bar width = actual stat cap; colored inner zone + vertical tick = baseline target to strive for!
        ui.dummy([0.0, 2.0]);
        let labels = ["SPD", "STA", "POW", "GUT", "WIT"];
        let stat_cols: [[f32; 4]; 5] = [
            [0.22, 0.74, 0.97, 0.95], // SPD sky
            [0.98, 0.44, 0.52, 0.95], // STA rose
            [0.98, 0.57, 0.24, 0.95], // POW orange
            [0.96, 0.45, 0.71, 0.95], // GUT pink
            [0.20, 0.83, 0.60, 0.95], // WIT emerald
        ];
        let targets = cfg.strategy_coach.blueprint.target_stats;
        let tile_gap = 4.0 * scale;
        let tile_w = (avail_w - tile_gap * 4.0).max(160.0) / 5.0;
        let lh = ui.text_line_height();
        let bar_h = (4.0 * scale).clamp(3.5, 5.0);
        let tile_h = (lh * 2.0 + bar_h + 10.0 * scale).max(34.0);
        let row_p = ui.cursor_screen_pos();
        let mouse_p = ui.io().mouse_pos;
        ui.dummy([avail_w, tile_h]);
        let row_hovered = ui.is_item_hovered();
        let mut hovered_stat: Option<usize> = None;
        {
            let dl = ui.get_window_draw_list();
            for idx in 0..5 {
                let is_pick = snap.advice.highlight_facility == Some(idx);
                let f = &t.facilities[idx];
                let (cur, raw_cap) = t.stats[idx];
                let cap = raw_cap.max(cur).max(1200) as f32;
                let tgt = (targets[idx].max(1) as f32).min(cap);
                let cur_frac = (cur as f32 / cap).clamp(0.0, 1.0);
                let tgt_frac = (tgt / cap).clamp(0.0, 1.0);
                let met = (cur as f32) >= tgt;
                let at_cap = (cur as f32) >= cap;

                let tx0 = row_p[0] + idx as f32 * (tile_w + tile_gap);
                let ty0 = row_p[1];
                let tx1 = tx0 + tile_w;
                let ty1 = ty0 + tile_h;
                if row_hovered
                    && mouse_p[0] >= tx0
                    && mouse_p[0] <= tx1
                    && mouse_p[1] >= ty0
                    && mouse_p[1] <= ty1
                {
                    hovered_stat = Some(idx);
                }

                let (plate, brd, brd_t) = if is_pick {
                    ([0.09, 0.26, 0.16, 0.94], PACE_HIGH, 1.2)
                } else if at_cap {
                    ([0.11, 0.11, 0.12, 0.90], [0.96, 0.62, 0.04, 0.45], 1.0)
                } else if met {
                    ([0.09, 0.12, 0.12, 0.90], [0.13, 0.77, 0.37, 0.36], 1.0)
                } else {
                    ([0.09, 0.11, 0.13, 0.88], [1.0, 1.0, 1.0, 0.08], 1.0)
                };
                dl.add_rect([tx0, ty0], [tx1, ty1], plate)
                    .filled(true)
                    .rounding(5.0)
                    .build();
                dl.add_rect([tx0, ty0], [tx1, ty1], brd)
                    .rounding(5.0)
                    .thickness(brd_t)
                    .build();

                let pad = 4.0 * scale;
                let lbl_col = if is_pick { PACE_HIGH } else { stat_cols[idx] };
                let val_col = if at_cap {
                    GOLD
                } else if met || is_pick {
                    PACE_HIGH
                } else {
                    TEXT
                };
                let cur_s = cur.to_string();
                let cur_w = ui.calc_text_size(&cur_s)[0];
                dl.add_text([tx0 + pad, ty0 + 2.5], lbl_col, labels[idx]);
                dl.add_text([tx1 - pad - cur_w, ty0 + 2.5], val_col, &cur_s);

                let gain_s = format!("{:+}", f.stat);
                let gain_col = if f.stat > 0 { GOOD } else { DIM };
                dl.add_text([tx0 + pad, ty0 + 2.5 + lh], gain_col, &gain_s);
                if f.fail > 0 {
                    let fail_s = format!("{}%", f.fail);
                    let fail_w = ui.calc_text_size(&fail_s)[0];
                    let fail_col = if f.fail <= 20 { WARN } else { BAD };
                    dl.add_text([tx1 - pad - fail_w, ty0 + 2.5 + lh], fail_col, &fail_s);
                }

                // Cap-scaled progress bar with amber "strive-for" baseline zone + vertical baseline marker!
                let bx0 = tx0 + pad;
                let bx1 = tx1 - pad;
                let bw = (bx1 - bx0).max(8.0);
                let by1 = ty1 - 3.0;
                let by0 = by1 - bar_h;
                dl.add_rect([bx0, by0], [bx1, by1], [1.0, 1.0, 1.0, 0.09])
                    .filled(true)
                    .rounding(2.0)
                    .build();
                if !met {
                    // Amber baseline zone (0..target/cap) showing target region to fulfill
                    dl.add_rect([bx0, by0], [bx0 + bw * tgt_frac, by1], [0.98, 0.80, 0.08, 0.30])
                        .filled(true)
                        .rounding(2.0)
                        .build();
                    if cur_frac > 0.0 {
                        dl.add_rect([bx0, by0], [bx0 + bw * cur_frac, by1], stat_cols[idx])
                            .filled(true)
                            .rounding(2.0)
                            .build();
                    }
                } else {
                    // Baseline fulfilled (emerald 0..target/cap) + gold bonus overflow (target/cap..cur/cap)
                    dl.add_rect([bx0, by0], [bx0 + bw * tgt_frac, by1], PACE_HIGH)
                        .filled(true)
                        .rounding(2.0)
                        .build();
                    if cur_frac > tgt_frac {
                        dl.add_rect(
                            [bx0 + bw * tgt_frac, by0],
                            [bx0 + bw * cur_frac, by1],
                            GOLD,
                        )
                        .filled(true)
                        .rounding(1.5)
                        .build();
                    }
                }
                // Crisp vertical baseline marker tick at target/cap
                let tick_x = (bx0 + bw * tgt_frac).clamp(bx0 + 1.0, bx1 - 1.5);
                let tick_col = if met {
                    [0.29, 0.87, 0.50, 0.95]
                } else {
                    [0.98, 0.80, 0.08, 0.95]
                };
                dl.add_rect([tick_x - 0.75, by0 - 0.5], [tick_x + 0.75, by1 + 0.5], tick_col)
                    .filled(true)
                    .build();
            }
        }
        if let Some(idx) = hovered_stat {
            let (cur, raw_cap) = t.stats[idx];
            let cap = raw_cap.max(cur).max(1200);
            let tgt = targets[idx].max(1).min(cap);
            let status = if cur >= cap {
                "CAPPED!".to_string()
            } else if cur >= tgt {
                format!("Baseline met (+{} over)", cur - tgt)
            } else {
                format!("{} to baseline", tgt - cur)
            };
            ui.tooltip_text(format!(
                "{}: {} / {} cap · Baseline: {} ({})",
                labels[idx], cur, cap, tgt, status
            ));
        }
    }

    // 5) Top-3 Candidates (compact 1-line-per-action readout with hover summary)
    if !snap.decision_meta.candidates.is_empty() {
        ui.dummy([0.0, 3.0]);
        ui.separator();
        ui.dummy([0.0, 2.0]);
        let start_x = ui.cursor_pos()[0];
        ui.text_colored(DIM, "TOP 3");
        if !snap.decision_meta.engine_tag.is_empty() {
            let tag = ellipsize(ui, &snap.decision_meta.engine_tag, (avail_w - 56.0).max(60.0));
            let tag_w = ui.calc_text_size(&tag)[0];
            ui.same_line_with_pos((start_x + avail_w - tag_w).max(start_x + 44.0));
            ui.text_colored(DIM, &tag);
        }
        for (rank, cand) in snap.decision_meta.candidates.iter().take(3).enumerate() {
            let col = match rank {
                0 => PACE_HIGH,
                1 => TEXT,
                _ => DIM,
            };
            let metric = short_candidate_metric(cand);
            let metric_w = ui.calc_text_size(&metric)[0];
            let lbl_raw = format!("{}. {}", rank + 1, short_candidate_label(&cand.key));
            let lbl = ellipsize(ui, &lbl_raw, (avail_w - metric_w - 12.0).max(60.0));
            {
                let _f = if rank == 0 {
                    opt_semibold(ui, false)
                } else {
                    None
                };
                ui.text_colored(col, &lbl);
            }
            let row_hov = ui.is_item_hovered();
            ui.same_line_with_pos((start_x + avail_w - metric_w).max(start_x + 70.0));
            ui.text_colored(col, &metric);
            if (row_hov || ui.is_item_hovered()) && !cand.summary.is_empty() {
                ui.tooltip(|| {
                    ui.dummy([280.0_f32.min(avail_w.max(200.0)), 0.0]);
                    text_wrapped_colored(ui, col, &format!("{} — {}", lbl_raw, cand.summary));
                });
            }
        }
    }

    // 6) Active Multi-Choice Event Panel (only when an event is open)
    if let Some(ev) = &snap.event_view {
        ui.dummy([0.0, 3.0]);
        ui.separator();
        text_wrapped_colored(ui, PINK, &format!("Event: {}", ev.title));
        for ch in &ev.choices {
            let is_pick = snap.advice.highlight_choice_slot == Some(ch.slot);
            let col = if is_pick { GOOD } else { TEXT };
            let prefix = if is_pick { "★ " } else { "  " };
            text_wrapped_colored(ui, col, &format!("{prefix}#{}: {}", ch.slot, ch.summary));
        }
    }

    // 7) Essential Quick Toggles (single clean row: Auto F8 · Re-ask · Pop Out · Dock · Hide HUD)
    ui.dummy([0.0, 3.0]);
    ui.separator();
    ui.dummy([0.0, 2.0]);
    let ap_on = autoplay::is_enabled();
    let _fr = ui.push_style_var(StyleVar::FrameRounding(5.0));
    {
        let ap_lbl = if ap_on {
            if cfg.autoplay_dry_run {
                "Auto DRY F8##sw_pq_ap"
            } else {
                "Auto ON F8##sw_pq_ap"
            }
        } else {
            "Auto F8##sw_pq_ap"
        };
        let btn_col = if ap_on {
            if cfg.autoplay_dry_run {
                [0.46, 0.34, 0.08, 1.0]
            } else {
                [0.10, 0.48, 0.24, 1.0]
            }
        } else {
            [0.19, 0.22, 0.26, 1.0]
        };
        let _c = ui.push_style_color(StyleColor::Button, btn_col);
        if ui.small_button(ap_lbl) {
            autoplay::toggle("Portrait drawer button");
        }
    }
    ui.same_line();
    if ui.small_button("Re-ask##sw_pq_reask") {
        reask_now();
    }
    ui.same_line();
    {
        let _c = ui.push_style_color(StyleColor::Button, [0.14, 0.29, 0.42, 1.0]);
        if ui.small_button("Pop Out##sw_pq_pop") {
            crate::sweepy::web_ui::open_popout_window();
        }
    }
    ui.same_line();
    if ui.small_button(&format!("Dock: {}##sw_pq_dock", dock.short_label())) {
        let nxt = dock.next();
        update_config(|c| c.portrait_dock = nxt.as_str().into(), false, false);
        if let Ok(mut st) = ui_state().lock() {
            st.portrait_custom_pos = None;
            st.portrait_force_rect = true;
        }
    }
    if ui.is_item_hovered() {
        ui.tooltip(|| ui.text("Cycle Portrait Dock: Top / Mid / Bottom"));
    }
    if avail_w >= 340.0 {
        ui.same_line();
    }
    if ui.small_button("Hide UI##sw_pq_hide") {
        crate::overlay::set_all_ingame_ui_hidden(true);
    }
    if ui.is_item_hovered() {
        ui.tooltip(|| {
            ui.text("Hide all in-game UI including Race summary (persists; restore in Pop-Out or Insert -> Sweepy)")
        });
    }

    let ap_st = autoplay::status();
    if ap_on || ap_st.starts_with("Paused:") {
        let st_col = if ap_on {
            if cfg.autoplay_dry_run { WARN } else { GOOD }
        } else {
            WARN
        };
        text_wrapped_colored(ui, st_col, &format!("Auto: {ap_st}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overlaps(a_top: f32, a_bot: f32, b_top: f32, b_bot: f32) -> bool {
        a_top < b_bot && a_bot > b_top
    }

    #[test]
    fn portrait_auto_detection_viewports() {
        // Portrait viewports (9:16 and 3:4)
        assert!(is_portrait_viewport(550.0, 978.0, HudLayoutMode::Auto));
        assert!(is_portrait_viewport(540.0, 960.0, HudLayoutMode::Auto));
        assert!(is_portrait_viewport(1080.0, 1920.0, HudLayoutMode::Auto));
        assert!(is_portrait_viewport(720.0, 960.0, HudLayoutMode::Auto));

        // Landscape & square viewports
        assert!(!is_portrait_viewport(1920.0, 1080.0, HudLayoutMode::Auto));
        assert!(!is_portrait_viewport(1280.0, 720.0, HudLayoutMode::Auto));
        assert!(!is_portrait_viewport(1000.0, 1000.0, HudLayoutMode::Auto));

        // Explicit user overrides
        assert!(is_portrait_viewport(1920.0, 1080.0, HudLayoutMode::Portrait));
        assert!(!is_portrait_viewport(550.0, 978.0, HudLayoutMode::Landscape));
    }

    #[test]
    fn collapsed_portrait_pill_is_slim_in_bounds_and_non_obstructing() {
        let viewports = [
            (540.0_f32, 960.0_f32),
            (550.0_f32, 978.0_f32),
            (720.0_f32, 960.0_f32),
            (1080.0_f32, 1920.0_f32),
        ];
        let docks = [PortraitDock::Top, PortraitDock::Mid, PortraitDock::Bottom];

        for (dw, dh) in viewports {
            let gm_pyramid_zone = (dh * 0.11, dh * 0.28);
            let event_zone = (dh * 0.38, dh * 0.64);
            let home_btn_zone = (dh * 0.68, dh * 0.90);

            for dock in docks {
                let r = compute_portrait_hud_rect(dw, dh, false, dock);
                assert!(
                    r.h <= 52.0 && r.h >= 32.0 && r.h <= 44.0,
                    "collapsed pill height {} out of ultra-slim [32,44] (<=52) for {dw}x{dh} {:?}",
                    r.h,
                    dock
                );
                assert!(
                    r.x >= 4.0 && r.x + r.w <= dw - 4.0 + 0.01,
                    "collapsed pill horizontal overflow {:?} on {dw}x{dh}",
                    r
                );
                assert!(
                    r.y >= 4.0 && r.y + r.h <= dh - 4.0 + 0.01,
                    "collapsed pill vertical overflow {:?} on {dw}x{dh}",
                    r
                );
                assert!(
                    !overlaps(r.y, r.y + r.h, gm_pyramid_zone.0, gm_pyramid_zone.1),
                    "collapsed pill {:?} overlaps GM pyramid {:?} on {dw}x{dh} {:?}",
                    r,
                    gm_pyramid_zone,
                    dock
                );
                assert!(
                    !overlaps(r.y, r.y + r.h, event_zone.0, event_zone.1),
                    "collapsed pill {:?} overlaps center event choices {:?} on {dw}x{dh} {:?}",
                    r,
                    event_zone,
                    dock
                );
                assert!(
                    !overlaps(r.y, r.y + r.h, home_btn_zone.0, home_btn_zone.1),
                    "collapsed pill {:?} overlaps home/training buttons {:?} on {dw}x{dh} {:?}",
                    r,
                    home_btn_zone,
                    dock
                );
            }
        }
    }

    #[test]
    fn expanded_portrait_drawer_fits_540px_with_zero_overflow() {
        for (dw, dh) in [(540.0_f32, 960.0_f32), (550.0, 978.0), (720.0, 960.0), (1080.0, 1920.0)] {
            for dock in [PortraitDock::Top, PortraitDock::Mid, PortraitDock::Bottom] {
                let r = compute_portrait_hud_rect(dw, dh, true, dock);
                assert!(
                    r.w <= dw - 16.0 + 0.01 && r.w >= 260.0,
                    "expanded width {} invalid for {dw}x{dh}",
                    r.w
                );
                assert!(
                    r.h >= 260.0 && r.h <= 420.0,
                    "expanded height {} out of compact [260,420] for {dw}x{dh}",
                    r.h
                );
                assert!(
                    r.x >= 4.0 && r.x + r.w <= dw - 4.0 + 0.01,
                    "expanded horizontal overflow {:?} on {dw}x{dh}",
                    r
                );
                assert!(
                    r.y >= 4.0 && r.y + r.h <= dh - 4.0 + 0.01,
                    "expanded vertical overflow {:?} on {dw}x{dh}",
                    r
                );
            }
        }
    }

    #[test]
    fn clamp_hud_pos_recovers_offscreen_landscape_coords() {
        let clamped = clamp_hud_pos([1460.0, 920.0], [524.0, 34.0], 540.0, 960.0);
        assert_eq!(clamped, [12.0, 920.0]);
        let clamped2 = clamp_hud_pos([-100.0, 1200.0], [524.0, 34.0], 540.0, 960.0);
        assert_eq!(clamped2, [4.0, 922.0]);
    }

    fn snap_with_pace(
        cp: Option<gemini::PaceCheckpoint>,
        projected_value: Option<f32>,
    ) -> UiSnapshot {
        let mut snap = UiSnapshot::default();
        snap.telemetry.active = true;
        snap.telemetry.turn = cp.as_ref().map(|c| c.checkpoint_turn).unwrap_or(8);
        snap.telemetry.pace_checkpoint = cp;
        snap.decision_meta.projected_value = projected_value;
        snap
    }

    #[test]
    fn format_compact_pace_badge_covers_all_roll_tiers_and_fallbacks() {
        let adv = AdviceSnap {
            action: AdviceAction::Training {
                facility_idx: 0,
                command_id: 101,
                is_summer: false,
            },
            ..Default::default()
        };
        assert_eq!(short_portrait_headline(&adv), "TRAIN SPD");

        // 1) HIGH-ROLL (Top 2% HIGH, emerald green)
        let snap_high = snap_with_pace(
            Some(gemini::PaceCheckpoint {
                checkpoint_turn: 36,
                label: "T36".into(),
                verdict: "ahead".into(),
                headline: "Run: Top 2% HIGH-ROLL".into(),
                detail: "V 31.85 (+1.92) · Bond 5/5".into(),
                effective_gap: 98,
            }),
            Some(31.85),
        );
        let (lbl_h, col_h) = format_compact_pace_badge(&snap_high).expect("high-roll badge");
        assert_eq!(lbl_h, "Top 2% HIGH");
        assert_eq!(col_h, PACE_HIGH);
        let pg_h = parse_pace_gauge(&snap_high).unwrap();
        assert_eq!(pg_h.tier, PaceTier::HighRoll);
        assert_eq!(pg_h.drawer_tier_text, "TOP 2% HIGH-ROLL");
        assert_eq!(pg_h.v_val, Some(31.85));
        assert_eq!(pg_h.dv_text.as_deref(), Some("+1.92"));
        assert_eq!(pg_h.bond_text.as_deref(), Some("Bond 5/5"));

        // 2) ON PACE (52% PACE, sky blue)
        let snap_pace = snap_with_pace(
            Some(gemini::PaceCheckpoint {
                checkpoint_turn: 28,
                label: "T28".into(),
                verdict: "on_track".into(),
                headline: "Run: 52%".into(),
                detail: "V 29.60 (+0.04) · Bond 4/5".into(),
                effective_gap: 52,
            }),
            Some(29.60),
        );
        let (lbl_p, col_p) = format_compact_pace_badge(&snap_pace).expect("on-pace badge");
        assert_eq!(lbl_p, "52% PACE");
        assert_eq!(col_p, PACE_ON);

        // 3) LOW-ROLL (Bot 18% LOW, amber)
        let snap_low = snap_with_pace(
            Some(gemini::PaceCheckpoint {
                checkpoint_turn: 30,
                label: "T30".into(),
                verdict: "behind".into(),
                headline: "Run: 18th pct (Below Pace)".into(),
                detail: "V 28.60 (-0.98) · Bond 3/5".into(),
                effective_gap: 18,
            }),
            Some(28.60),
        );
        let (lbl_l, col_l) = format_compact_pace_badge(&snap_low).expect("low-roll badge");
        assert_eq!(lbl_l, "Bot 18% LOW");
        assert_eq!(col_l, PACE_LOW);

        // 4) GLUE / Bottom percentile DOOR alert (Bot 4% GLUE!, vivid red)
        let snap_glue = snap_with_pace(
            Some(gemini::PaceCheckpoint {
                checkpoint_turn: 42,
                label: "T42".into(),
                verdict: "restart".into(),
                headline: "DOOR? Bottom 4%".into(),
                detail: "V 26.80 (-2.80 vs p50 29.6)".into(),
                effective_gap: 4,
            }),
            Some(26.80),
        );
        let (lbl_g, col_g) = format_compact_pace_badge(&snap_glue).expect("glue badge");
        assert_eq!(lbl_g, "Bot 4% GLUE!");
        assert_eq!(col_g, PACE_GLUE);
        let pg_g = parse_pace_gauge(&snap_glue).unwrap();
        assert!(pg_g.is_door_alert);
        assert_eq!(pg_g.dv_text.as_deref(), Some("-2.80"));
        assert_eq!(pg_g.door_reason.as_deref(), Some("Bottom 4%"));

        // 5) Structural Junior DOOR alert (DOOR!, vivid red)
        let snap_door = snap_with_pace(
            Some(gemini::PaceCheckpoint {
                checkpoint_turn: 22,
                label: "T22".into(),
                verdict: "restart".into(),
                headline: "DOOR? Ancestors un-unlocked T22".into(),
                detail: "V 29.40 (-0.17) · 44th pct".into(),
                effective_gap: 44,
            }),
            Some(29.40),
        );
        let (lbl_d, col_d) = format_compact_pace_badge(&snap_door).expect("door badge");
        assert_eq!(lbl_d, "DOOR!");
        assert_eq!(col_d, PACE_GLUE);
        let pg_d = parse_pace_gauge(&snap_door).unwrap();
        assert_eq!(pg_d.door_reason.as_deref(), Some("Ancestors un-unlocked T22"));

        // 6) Early turn fallback -> V(s)
        let snap_early = snap_with_pace(
            Some(gemini::PaceCheckpoint {
                checkpoint_turn: 6,
                label: "T6".into(),
                verdict: "early".into(),
                headline: "Run: Early (T6)".into(),
                detail: "V 29.74 (+0.21) · Bond 0/5".into(),
                effective_gap: 65,
            }),
            Some(29.74),
        );
        let (lbl_e, col_e) = format_compact_pace_badge(&snap_early).expect("early fallback");
        assert_eq!(lbl_e, "V 29.7");
        assert_eq!(col_e, PACE_EARLY);

        // 7) Pre-checkpoint / no PaceCheckpoint fallback -> projected_value V(s)
        let snap_v_only = snap_with_pace(None, Some(31.42));
        let (lbl_v, col_v) = format_compact_pace_badge(&snap_v_only).expect("V(s) fallback");
        assert_eq!(lbl_v, "V 31.4");
        assert_eq!(col_v, PACE_EARLY);

        // 8) Parent-Farmer status checkpoint -> calm PARENT badge, no DOOR alert, no Ace % bar
        let snap_parent = snap_with_pace(
            Some(gemini::PaceCheckpoint {
                checkpoint_turn: 48,
                label: "T48".into(),
                verdict: "parent".into(),
                headline: "PARENT · 8 G1 · 3/5 600+".into(),
                detail: "SP 1420 · V 32.34".into(),
                effective_gap: 0,
            }),
            Some(32.34),
        );
        let (lbl_par, col_par) = format_compact_pace_badge(&snap_parent).expect("parent badge");
        assert_eq!(lbl_par, "PAR 8G1 · 3/5");
        assert_eq!(col_par, PACE_ON);
        let pg_par = parse_pace_gauge(&snap_parent).unwrap();
        assert_eq!(pg_par.tier, PaceTier::Parent);
        assert!(!pg_par.is_door_alert);
        assert!(pg_par.door_reason.is_none());
        assert!(pg_par.pct.is_none());
        assert_eq!(pg_par.drawer_tier_text, "PARENT · 8 G1 · 3/5 600+");
        assert_eq!(pg_par.v_val, Some(32.34));
        assert!(pg_par.dv_text.is_none());

        // 9) Empty snapshot -> None
        assert!(format_compact_pace_badge(&UiSnapshot::default()).is_none());
    }

    #[test]
    fn sweepy_config_serde_defaults_portrait_fields() {
        let cfg: SweepyConfig = serde_json::from_str("{}").expect("legacy config json should parse");
        assert_eq!(cfg.hud_layout_mode, "auto");
        assert_eq!(cfg.portrait_dock, "mid");
    }
}
