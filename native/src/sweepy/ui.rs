//! Trackside-styled ImGui UI for the native Sweepy Advisor:
//!  - `draw_menu_panel(ui, w)`: lives inside Insert -> Gameplay -> Sweepy Advisor
//!  - `draw_hud_window(ui)`: floating in-game overlay HUD (stays visible outside Insert menu!)

use std::sync::{Mutex, OnceLock};

use hudhook::imgui::{Condition, StyleColor, StyleVar, Ui};

use crate::overlay::{
    accent, btn, btn_primary, chip_choice, dpi, help_icon, opt_chip, opt_semibold, panel_style,
    status_dot, text_wrapped_colored, toggle_row, BAD, BLUE, DIM, GOLD, GOOD, PINK, TEXT, WARN,
};
use crate::sweepy::autoplay;
use crate::sweepy::catalog::catalog;
use crate::sweepy::gemini;
use crate::sweepy::{
    check_brain, get_config, get_ui_snapshot, is_hud_open, reask_now, request_free_key,
    reset_session, update_config, PARENT_FILTER_FULL_MASKS, PARENT_FILTER_ROW_WIDTHS,
};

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

fn summer_countdown(turn: i64) -> String {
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

    if toggle_row(ui, "##sw_en", "Enable Sweepy Advisor", cfg.enabled, w) {
        let nxt = !cfg.enabled;
        update_config(|c| c.enabled = nxt, false, nxt);
    }
    if toggle_row(ui, "##sw_hud", "Show floating Sweepy HUD", cfg.show_hud, w) {
        let nxt = !cfg.show_hud;
        update_config(|c| c.show_hud = nxt, false, false);
    }
    if toggle_row(ui, "##sw_auto", "Auto-ask on every turn/event", cfg.auto_ask, w) {
        let nxt = !cfg.auto_ask;
        update_config(|c| c.auto_ask = nxt, false, false);
    }
    if toggle_row(ui, "##sw_clocks", "Burn Alarm Clocks (aim for 1st)", cfg.burn_clocks, w) {
        let nxt = !cfg.burn_clocks;
        update_config(|c| c.burn_clocks = nxt, false, false);
    }
    if toggle_row(ui, "##sw_skills", "Advise mid-career skill buys", cfg.advise_skills, w) {
        let nxt = !cfg.advise_skills;
        update_config(|c| c.advise_skills = nxt, false, false);
        reask_now();
    }

    ui.dummy([0.0, 6.0]);
    ui.separator();
    ui.dummy([0.0, 4.0]);
    {
        let _f = opt_semibold(ui, false);
        ui.text_colored(GOLD, "Career Autoplay (Native IL2CPP · F8 Toggle)");
    }
    let ap_on = autoplay::is_enabled();
    if toggle_row(
        ui,
        "##sw_ap_en",
        "Autoplay active (starts OFF on launch, F8)",
        ap_on,
        w,
    ) {
        autoplay::set_enabled(!ap_on, "menu toggle");
    }
    if toggle_row(
        ui,
        "##sw_ap_dry",
        "Dry-run mode (log clicks without clicking)",
        cfg.autoplay_dry_run,
        w,
    ) {
        let nxt = !cfg.autoplay_dry_run;
        update_config(|c| c.autoplay_dry_run = nxt, false, false);
    }
    if toggle_row(
        ui,
        "##sw_ap_inspo",
        "Pause after First Inspiration (buy Ramonu skills)",
        cfg.pause_after_first_inspo,
        w,
    ) {
        let nxt = !cfg.pause_after_first_inspo;
        update_config(|c| c.pause_after_first_inspo = nxt, false, false);
    }
    if toggle_row(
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
        if toggle_row(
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
            ui.set_next_item_width((w - 165.0).max(110.0));
            if ui.slider_config("Total Velocity (max 5)##sw_ram_cnt", 1, 5).build(&mut cnt) {
                let v = cnt.clamp(1, 5) as u32;
                update_config(|c| c.ramonu_skill_count = v, false, false);
            }
            let mut msp = cfg.ramonu_max_sp;
            ui.set_next_item_width((w - 165.0).max(110.0));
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
            if let Some(pick) = chip_choice(
                ui,
                "##sw_ram_dist",
                &["Long", "Med", "Mile", "Sprint", "Any"],
                d_idx,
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
        if toggle_row(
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
            ui.set_next_item_width((w - 165.0).max(110.0));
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
            if let Some(pick) = chip_choice(
                ui,
                "##sw_term_sk",
                &["Skip", "Optimal Rating", "Parent Targets"],
                t_idx,
            ) {
                let nxt = match pick {
                    0 => "skip",
                    2 => "parent_targets",
                    _ => "optimal",
                };
                update_config(|c| c.terminal_skill_mode = nxt.into(), false, false);
            }
            if toggle_row(
                ui,
                "##sw_brick_retire",
                "Auto-retire & restart on NN Door / Brick alert",
                cfg.auto_retire_on_brick,
                w,
            ) {
                let nxt = !cfg.auto_retire_on_brick;
                update_config(|c| c.auto_retire_on_brick = nxt, false, false);
            }
            ui.text_colored(DIM, "High-Roll Ace Pause Guard (pauses before skills/sparks):");
            let mut hr_sum = cfg.high_roll_pause_sum;
            ui.set_next_item_width((w - 165.0).max(110.0));
            if ui.slider_config("Pause Sum >= (FCM)##sw_hr_sum", 0, 6200).build(&mut hr_sum) {
                let v = hr_sum.clamp(0, 6200);
                update_config(|c| c.high_roll_pause_sum = v, false, false);
            }
            let mut hr_sp = cfg.high_roll_pause_sp;
            ui.set_next_item_width((w - 165.0).max(110.0));
            if ui.slider_config("Pause SP >= (FCM)##sw_hr_sp", 0, 4000).build(&mut hr_sp) {
                let v = hr_sp.clamp(0, 4000);
                update_config(|c| c.high_roll_pause_sp = v, false, false);
            }
            if toggle_row(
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
    ui.set_next_item_width((w - 140.0).max(120.0));
    if ui.slider_config("Action delay (ms)##sw_ap_delay", 250, 2500).build(&mut delay_ms) {
        let d = delay_ms.clamp(250, 2500) as u64;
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
    if let Some(pick) = chip_choice(
        ui,
        "##sw_engine",
        &["Trained NN (0.15ms)", "Local EV", "Sweepy Server"],
        eng_idx,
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
        if let Some(pick) = chip_choice(
            ui,
            "##sw_nn_prof",
            &["Auto (106702->Satono)", "Generalist", "Satono CM24"],
            prof_idx,
        ) {
            let nxt = match pick {
                1 => "generalist",
                2 => "satono_cm24",
                _ => "auto",
            };
            update_config(|c| c.nn_model_profile = nxt.into(), false, false);
            reask_now();
        }
        ui.same_line();
        if btn(ui, "##sw_nn_reload", "Reload .bin") {
            crate::sweepy::nn_ev::reload_models();
            reask_now();
        }
    }
    ui.dummy([0.0, 4.0]);

    // Mode selector: Scoremaxxer / Parent Farmer
    let mode_idx = if cfg.mode == "parent_farmer" { 1 } else { 0 };
    if let Some(pick) = chip_choice(ui, "##sw_mode", &["Scoremaxxer", "Parent Farmer (GM)"], mode_idx) {
        let nxt = if pick == 1 { "parent_farmer" } else { "scoremaxxer" };
        update_config(|c| c.mode = nxt.into(), true, false);
    }
    if cfg.mode != "parent_farmer" {
        if toggle_row(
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
    ui.same_line();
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
        status_dot(ui, if ok { GOOD } else { WARN }, &msg);
    } else if cfg.brain_engine == "local_ev" {
        status_dot(
            ui,
            GOOD,
            "Local EV Heuristic active (0ms, no Sweepy server/API key needed)",
        );
    } else {
        if !st.key_initialized || (st.key_buf.is_empty() && !cfg.api_key.is_empty()) {
            st.key_buf = cfg.api_key.clone();
            st.key_initialized = true;
        }
        ui.text_colored(DIM, "Sweepy API Key:");
        let input_w = (w - 175.0).max(120.0);
        ui.set_next_item_width(input_w);
        ui.input_text("##sw_key", &mut st.key_buf)
            .password(true)
            .hint("Paste key or click Free Key")
            .build();
        ui.same_line();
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
            ui.text_colored(BLUE, "Strategy Coach (Hybrid RL + Goal-Conditioned Model)");
        }
        ui.same_line();
        help_icon(
            ui,
            "Uses Sweepy RL as the fast baseline prior and overrides on high-leverage turns to hit your Career Ace Blueprint (target stats, 3/5/3+ Goddess levels, and Red end-of-year anchors). Falls back safely to Sweepy on any API error.",
        );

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
        status_dot(ui, rt_col, &rt_summary);

        if toggle_row(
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
            if let Some(pick) = chip_choice(
                ui,
                "##sw_coach_backend",
                &["Gemini API", "AGY CLI", "Rules Only"],
                b_idx,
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
                if let Some(pick) = chip_choice(
                    ui,
                    "##sw_coach_gate",
                    &["Smart Gate (High-Leverage)", "Every Home Turn"],
                    g_idx,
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
                ui.text_colored(DIM, pace_hint);
                if let Some(pick) = chip_choice(
                    ui,
                    "##sw_coach_pace",
                    &["3-Phase (Best)", "T41+ Only", "T1 Full"],
                    pace_idx,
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

            if toggle_row(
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
                for (mi, &mp) in presets.iter().enumerate() {
                    if mi > 0 {
                        ui.same_line();
                    }
                    let active = sc.model == mp;
                    let lbl = if active { format!("* {mp}##swcm_{mi}") } else { format!("{mp}##swcm_{mi}") };
                    if ui.small_button(&lbl) {
                        st.gem_model_buf = mp.to_string();
                        gemini::clear_llm_pause();
                        gemini::reset_session();
                        let m_str = mp.to_string();
                        update_config(|c| c.strategy_coach.model = m_str, false, false);
                    }
                }
                let mw = (w - 88.0).max(140.0);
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
                    ui.text_colored(if env_ok || !sc.api_key.is_empty() { GOOD } else { WARN }, key_lbl);
                    ui.set_next_item_width((w - 138.0).max(120.0));
                    ui.input_text("##sw_gem_key", &mut st.gem_key_buf)
                        .password(true)
                        .hint("Blank = use GEMINI_API_KEY env")
                        .build();
                    ui.same_line();
                    if btn(ui, "##sw_save_gkey", "Save") {
                        let k = st.gem_key_buf.trim().to_string();
                        gemini::clear_llm_pause();
                        update_config(|c| c.strategy_coach.api_key = k, false, false);
                    }
                    ui.same_line();
                    if btn(ui, "##sw_retry_g", "Retry") {
                        gemini::clear_llm_pause();
                        reask_now();
                    }
                } else {
                    let agy_ok = gemini::find_agy_binary().is_some();
                    ui.text_colored(
                        if agy_ok { GOOD } else { BAD },
                        if agy_ok {
                            "AGY CLI detected (persistent local stream-json session)"
                        } else {
                            "AGY CLI not found in PATH or %LOCALAPPDATA%\\agy\\bin"
                        },
                    );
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
            ui.text_colored(GOLD, "Career Goal Prompt (stats, goddesses, strategy):");
            let prompt_dirty = st.gem_notes_buf.trim() != bp.goal_prompt.trim();
            if prompt_dirty {
                ui.same_line();
                ui.text_colored(WARN, "* Unsaved — click Apply!");
            }
            ui.input_text_multiline(
                "##sw_bp_prompt",
                &mut st.gem_notes_buf,
                [(w - 12.0).max(200.0), 58.0 * dpi(ui)],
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
            ui.same_line();
            let bp_lbl = gemini::BLUEPRINT_PRESETS
                .iter()
                .find(|p| p.slug == bp.preset_slug)
                .map(|p| p.label)
                .unwrap_or("Quick Presets...");
            ui.set_next_item_width((w - 155.0).max(120.0));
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
                    ui.set_next_item_width((w - 110.0).max(140.0));
                    if ui.slider_config(&format!("{}##sw_bp_st_{i}", stat_names[i]), 400, 1600).build(&mut val) {
                        let rounded = ((val + 25) / 50 * 50) as i64;
                        update_config(
                            |c| {
                                c.strategy_coach.blueprint.target_stats[i] = rounded;
                                c.strategy_coach.blueprint.preset_slug = "custom".into();
                            },
                            false,
                            false,
                        );
                    }
                }
                let g_names = ["Goddess Red", "Goddess Blue", "Goddess Yellow"];
                for i in 0..3 {
                    let mut val = bp.target_goddess_levels[i] as i32;
                    ui.set_next_item_width((w - 130.0).max(120.0));
                    if ui.slider_config(&format!("{}##sw_bp_g_{i}", g_names[i]), 1, 5).build(&mut val) {
                        let v64 = val as i64;
                        update_config(
                            |c| {
                                c.strategy_coach.blueprint.target_goddess_levels[i] = v64;
                                c.strategy_coach.blueprint.preset_slug = "custom".into();
                            },
                            false,
                            false,
                        );
                    }
                }
                if toggle_row(
                    ui,
                    "##sw_bp_red_anch",
                    "Prefer Red End-of-Year Anchors (T48 / T72 / T78)",
                    bp.prefer_red_anchors,
                    w,
                ) {
                    let nxt = !bp.prefer_red_anchors;
                    update_config(|c| c.strategy_coach.blueprint.prefer_red_anchors = nxt, false, false);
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

        // Race Schedule Preset combo (defines the base race set)
        let cur_slug = cfg.parent_config.schedule_preset.as_str();
        let base_preset = cat.schedule_presets.iter().find(|p| p.slug == cur_slug);
        let base_sched = base_preset.map(|p| &p.schedule);
        let cur_label = base_preset
            .map(|p| p.label.as_str())
            .unwrap_or(if cfg.parent_config.race_schedule.is_empty() {
                "No Schedule (Free Train)"
            } else {
                "Custom Schedule"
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
        if let Some(_tok) = ui.begin_combo("##sw_parent_preset", cur_label) {
            for p in &cat.schedule_presets {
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
            if let Some(bp) = base_preset {
                ui.same_line();
                if btn(ui, "##sw_race_reset", "Reset to Preset") {
                    let sched = bp.schedule.clone();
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
                    |c| c.parent_config.race_schedule.clear(),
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
            if let Some(pick) = chip_choice(
                ui,
                "##sw_rc_yr",
                &["All", "Selected", "Junior", "Classic", "Senior"],
                st.race_year_tab,
            ) {
                st.race_year_tab = pick;
            }
            if let Some(pick) = chip_choice(
                ui,
                "##sw_rc_gr",
                &["G1", "G1-G2", "All Grades"],
                st.race_grade_tab,
            ) {
                st.race_grade_tab = pick;
            }
            ui.same_line();
            if let Some(pick) = chip_choice(
                ui,
                "##sw_rc_sf",
                &["Any", "Turf", "Dirt"],
                st.race_surface_tab,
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

            if let Some((tk, maybe_pid)) = pending_toggle {
                update_config(
                    |c| {
                        if let Some(pid) = maybe_pid {
                            c.parent_config.race_schedule.insert(tk, pid);
                        } else {
                            c.parent_config.race_schedule.remove(&tk);
                        }
                    },
                    cfg.mode == "parent_farmer",
                    false,
                );
                if cfg.mode != "parent_farmer" {
                    reask_now();
                }
            }
            ui.text_colored(DIM, "Legend: [x] Preset · [+] Custom add/swap · [-] Preset skipped (1 race/turn)");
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
                for (o_idx, opt) in row.options.iter().enumerate() {
                    if o_idx % 5 != 0 {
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
            if let Some(pick) = chip_choice(ui, "##sw_ev_tab", &["Deck", "Locked", "All"], st.event_tab) {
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
    if !is_hud_open() {
        return;
    }
    let cfg = get_config();
    let snap = get_ui_snapshot();
    let d = dpi(ui);
    let (def_w, def_h) = (440.0 * d, 275.0 * d);
    let [dw, _dh] = ui.io().display_size;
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
            let close_x = ui.window_size()[0] - 28.0 * d;
            ui.same_line_with_pos(close_x.max(120.0));
            if ui.small_button("x##sw_hud_close") {
                update_config(|c| c.show_hud = false, false, false);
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
