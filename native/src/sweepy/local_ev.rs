//! Local EV Heuristic Engine (`0 ms`, zero external Sweepy RL server calls).
//!
//! Replaces `mayano.top/sweepy` with a fast, Blueprint-aware local EV calculator that outputs
//! the exact same decision JSON schema (`{"op": ..., "params": ...}`) consumed by
//! `sweepy::format_decision`, `gemini::maybe_review_decision` (AGY Coach), and `autoplay`.
//!
//! Five-term EV model for Home turns:
//!   1. Blueprint-weighted stat + SP gain (cap headroom taper + lagging target multiplier)
//!   2. Turn-decaying partner bond snowball + Ancestors unlock/Passion bonus
//!   3. Piecewise concave energy continuation curve (fail-rate cliff + pre-Summer prep)
//!   4. Exact fail-rate risk penalty `(1 - p) * success_ev - p * fail_penalty`
//!   5. Grand Masters fragment / 2x shard / Slot 1 & 5 alignment / Goddess burst timing

#![allow(dead_code)]

use std::collections::BTreeMap;

use serde_json::{json, Value as J};

use crate::sweepy::catalog::catalog;
use crate::sweepy::gemini::{
    self, available_voluntary_races, consecutive_races_before, current_stats_arr,
    detect_ancestors_state, extract_bad_conditions, extract_facility_table, goddess_milestone_info,
    is_summer_turn, mandatory_goal_race_on_turn, max_stats_arr, next_red_anchor, parse_gm_pyramid,
    GmPyramid, ShardInfo,
};
use crate::sweepy::{find_command_row, j_i64, SweepyConfig};

#[derive(Debug, Clone)]
pub struct EvCandidate {
    pub key: String,
    pub ev: f64,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct LocalDecision {
    pub decision: J,
    pub candidates: Vec<EvCandidate>,
    pub close_call: bool,
    pub engine_tag: String,
    pub projected_value: Option<f32>,
}

/// Concave energy continuation utility `U(e)` calibrated to Umamusume's fail-rate cliff (~50% EN).
pub fn energy_utility(energy: i64, max_vital: i64) -> f64 {
    let e = energy.clamp(0, max_vital.max(100)) as f64;
    let mut u = 0.0;
    // 0..=35: danger zone (steep fail rates)
    let seg1 = e.min(35.0);
    u += seg1 * 2.15;
    if e <= 35.0 {
        return u;
    }
    // 35..=55: fail-rate cliff
    let seg2 = (e - 35.0).min(20.0);
    u += seg2 * 1.60;
    if e <= 55.0 {
        return u;
    }
    // 55..=75: healthy zone
    let seg3 = (e - 55.0).min(20.0);
    u += seg3 * 1.05;
    if e <= 75.0 {
        return u;
    }
    // 75..=90: high energy (diminishing returns)
    let seg4 = (e - 75.0).min(15.0);
    u += seg4 * 0.60;
    if e <= 90.0 {
        return u;
    }
    // 90..=max: near full (overflow waste)
    u + (e - 90.0) * 0.20
}

fn energy_delta_ev(vital: i64, max_vital: i64, delta: i64, turn: i64, red_ready: bool) -> f64 {
    if delta == 0 {
        return 0.0;
    }
    let raw = energy_utility(vital + delta, max_vital) - energy_utility(vital, max_vital);
    let mult = if turn >= 76 {
        // Final 3 turns: spend energy freely
        0.25
    } else if matches!(turn, 35 | 36 | 59 | 60) && !red_ready {
        // Pre-Summer prep: entering Summer Lv5 healthy is huge
        1.45
    } else if is_summer_turn(turn) {
        // Inside Summer: still value energy so we don't brick T38-T40 / T62-T64
        1.15
    } else {
        1.0
    };
    raw * mult
}

fn stat_weight(idx: usize, cur: i64, target: i64, cap: i64, turn: i64) -> f64 {
    let rem_cap = (cap - cur).max(0);
    if rem_cap <= 0 {
        return 0.05;
    }
    let def = (target - cur).max(0);
    let mut w = if def >= 550 {
        1.32
    } else if def >= 300 {
        1.20
    } else if def >= 120 {
        1.10
    } else if def > 0 {
        1.00
    } else {
        // Already hit blueprint target — taper sharply so we steer toward lagging stats!
        0.52
    };
    // Mild Speed priority when Speed isn't near target yet (Long S / CM aces always need max Speed)
    if idx == 0 && def >= 150 && turn >= 25 {
        w += 0.08;
    }
    if rem_cap <= 80 {
        w *= 0.55;
    }
    w
}

fn shard_ev(
    sh: Option<&ShardInfo>,
    pyr: Option<&GmPyramid>,
    turn: i64,
    target_levels: [i64; 3],
    prefer_red_anchors: bool,
) -> f64 {
    let (Some(sh), Some(p)) = (sh, pyr) else {
        return 0.0;
    };
    if p.bottom_count >= 8 || p.active_goddess.is_some() {
        return 0.0;
    }
    let mut v = if sh.double { 27.0 } else { 10.0 };
    let next_slot = p.bottom_count + 1;
    let is_anchor_slot = next_slot == 1 || next_slot == 5;
    let (_, lagging) = goddess_milestone_info(turn, p.levels);
    let c_idx = match sh.color.as_str() {
        "Red" => 0,
        "Blue" => 1,
        "Yellow" => 2,
        _ => 0,
    };

    let (_, turns_to_anchor) = next_red_anchor(turn);
    let in_red_window = prefer_red_anchors
        && ((43..=47).contains(&turn)
            || (65..=71).contains(&turn)
            || (73..=77).contains(&turn)
            || turns_to_anchor <= 5);

    if in_red_window && sh.color == "Red" && !p.red_locked {
        v += if is_anchor_slot { 28.0 } else { 11.0 };
    } else if lagging.contains(&sh.color.as_str()) {
        v += if is_anchor_slot { 18.0 } else { 7.0 };
    } else if p.levels[c_idx] < target_levels[c_idx] {
        v += if is_anchor_slot { 13.0 } else { 5.0 };
    } else if p.levels[c_idx] >= target_levels[c_idx] + 1 {
        // Already overshot target level (e.g. Yellow Lv4/3) — avoid locking Slot 1/5 to it
        if is_anchor_slot {
            v -= 10.0;
        }
    }
    v
}

/// Choose best running style from `chara_info` aptitudes (1=Front, 2=Pace, 3=Late, 4=End).
/// Prefers Front > Pace > Late > End on ties for highest career winrate consistency.
pub fn best_running_style(state: &J) -> i64 {
    let Some(c) = state.get("chara_info") else {
        return 1;
    };
    let styles = [
        (1i64, j_i64(c.get("proper_running_style_nige"))),
        (2i64, j_i64(c.get("proper_running_style_senko"))),
        (3i64, j_i64(c.get("proper_running_style_sashi"))),
        (4i64, j_i64(c.get("proper_running_style_oikomi"))),
    ];
    let mut best_id = 1i64;
    let mut best_apt = -1i64;
    for (sid, apt) in styles {
        if apt > best_apt {
            best_apt = apt;
            best_id = sid;
        }
    }
    if best_apt > 0 {
        best_id
    } else {
        let cur = j_i64(c.get("running_style"));
        if (1..=4).contains(&cur) { cur } else { 1 }
    }
}

/// Score a multi-choice event locally from `sweepy_parent_events.json` (plus GM Goddess event rules).
fn score_event_choice(state: &J, turn: i64, scen_id: i64, cfg: &SweepyConfig) -> Option<J> {
    let ev0 = state
        .get("unchecked_event_array")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())?;
    let eid = j_i64(ev0.get("event_id"));
    let sid = j_i64(ev0.get("story_id"));
    let choices = ev0
        .get("event_contents_info")
        .and_then(|c| c.get("choice_array"))
        .and_then(|a| a.as_array());
    let choice_count = choices.map(|a| a.len()).unwrap_or(0);

    if choice_count <= 1 {
        return Some(json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode/check_event",
                "payload": { "event_id": eid, "choice_number": 0 }
            }
        }));
    }

    let chara = state.get("chara_info");
    let vital = j_i64(chara.and_then(|c| c.get("vital")));
    let max_vital = j_i64(chara.and_then(|c| c.get("max_vital"))).max(100);
    let mood = j_i64(chara.and_then(|c| c.get("motivation")));
    let card_id = j_i64(chara.and_then(|c| c.get("card_id")));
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

    // Special case: Grand Masters "A Change of Pace with the Goddesses" (830137003)
    // Choice #1 = +1 Red (+SP), Choice #2 = +1 Blue (+Spd), Choice #3 = +1 Yellow (+Sta)
    if scen_id == 5 && sid == 830137003 && choice_count >= 3 {
        if let Some(pyr) = parse_gm_pyramid(state) {
            if pyr.bottom_count < 8 && pyr.active_goddess.is_none() {
                let bp = &cfg.strategy_coach.blueprint;
                let cols = ["Red", "Blue", "Yellow"];
                let mut best_slot = 1i64;
                let mut best_score = f64::NEG_INFINITY;
                for (i, col) in cols.iter().enumerate() {
                    let sh = ShardInfo {
                        color: (*col).to_string(),
                        stat: String::new(),
                        double: false,
                    };
                    let sc = shard_ev(
                        Some(&sh),
                        Some(&pyr),
                        turn,
                        bp.target_goddess_levels,
                        bp.prefer_red_anchors,
                    );
                    if sc > best_score {
                        best_score = sc;
                        best_slot = (i + 1) as i64;
                    }
                }
                return Some(json!({
                    "op": "rpc_step",
                    "params": {
                        "endpoint": "/single_mode/check_event",
                        "payload": { "event_id": eid, "choice_number": best_slot }
                    }
                }));
            }
        }
    }

    // Special case: Sasami Anshinzawa ("Just an Acupuncturist, No Worries! ☆", event 7020 / 501xxx720)
    // True probability-weighted EV across all 5 options so we NEVER blindly take the ~30% Choice #1 gamble!
    let is_acupuncturist = choice_count >= 5
        && (eid == 7020
            || ((501_000_000..502_000_000).contains(&sid) && sid % 1000 == 720));
    if is_acupuncturist {
        let cur = current_stats_arr(state);
        let caps = max_stats_arr(state);
        let targets = cfg.strategy_coach.blueprint.target_stats;
        let bond_phase = ((50 - turn).max(0) as f64) / 49.0;
        let has_bad = !extract_bad_conditions(state).is_empty();
        let has_charming = chara
            .and_then(|c| c.get("chara_effect_id_array"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().any(|x| j_i64(Some(x)) == 8))
            .unwrap_or(false);
        let unbonded_sups = chara
            .and_then(|c| c.get("evaluation_info_array"))
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter(|r| {
                        let tid = j_i64(r.get("target_id")).max(j_i64(r.get("training_partner_id")));
                        let ev = j_i64(r.get("evaluation"));
                        (1..=5).contains(&tid) && ev < 80
                    })
                    .count()
            })
            .unwrap_or(if turn <= 24 { 4 } else { 0 });

        let all_stat_val = |delta: i64| -> f64 {
            let mut sum = 0.0;
            for i in 0..5 {
                let w = stat_weight(i, cur[i], targets[i], caps[i], turn);
                sum += (delta as f64) * w;
            }
            sum
        };
        let mood_gain = |delta: i64| -> f64 {
            if delta > 0 {
                ((5 - mood).max(0).min(delta) as f64) * 38.0
            } else {
                (delta as f64) * 45.0
            }
        };

        // #1 Strength Chakra (~30%): +20 all stats | Fail (~70%): -15 all stats, -2 mood, Night Owl
        let ev1 = 0.30 * all_stat_val(20)
            + 0.70 * (all_stat_val(-15) + mood_gain(-2) - 55.0);
        // #2 Winning Chakra (~50%): Corner Recovery + Straightaway Recovery | Fail (~50%): -20 EN, -2 mood
        let mut rec_val = 24.0;
        for sk in [200352i64, 200342i64] {
            if cfg.parent_config.target_skills.contains(&sk) {
                rec_val += 68.0;
            }
        }
        let ev2 = 0.50 * rec_val
            + 0.50 * (energy_delta_ev(vital, max_vital, -20, turn, false) + mood_gain(-2));
        // #3 Health Chakra (~70%): Max EN +12, EN +40, Heal debuffs | Fail (~30%): -20 EN, -2 mood, Practice Poor
        let max_en_val = ((78 - turn).max(0) as f64) * 0.35;
        let heal_val = if has_bad { 65.0 } else { 0.0 };
        let ev3 = 0.70 * (max_en_val + energy_delta_ev(vital, max_vital + 12, 40, turn, false) + heal_val)
            + 0.30 * (energy_delta_ev(vital, max_vital, -20, turn, false) + mood_gain(-2) - 65.0);
        // #4 Charm Chakra (~85%): Charming ○, EN +20, Mood +1 | Fail (~15%): -10 EN, -1 mood, Practice Poor
        let charm_val = if !has_charming && unbonded_sups >= 2 && turn <= 30 {
            (unbonded_sups as f64) * 14.0 * bond_phase
        } else {
            0.0
        };
        let ev4 = 0.85 * (charm_val + energy_delta_ev(vital, max_vital, 20, turn, false) + mood_gain(1))
            + 0.15 * (energy_delta_ev(vital, max_vital, -10, turn, false) + mood_gain(-1) - 65.0);
        // #5 Decline (100% safe): EN +10 (small certainty preference on ties)
        let ev5 = energy_delta_ev(vital, max_vital, 10, turn, false) + 3.0;

        let scores = [(1i64, ev1), (2, ev2), (3, ev3), (4, ev4), (5, ev5)];
        let best_slot = scores
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(s, _)| s)
            .unwrap_or(5);
        return Some(json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode/check_event",
                "payload": { "event_id": eid, "choice_number": best_slot }
            }
        }));
    }

    // Score using embedded catalog choice descriptions (`s`) and skill IDs (`sk`)
    let mut best_slot = 1i64;
    let mut best_score = f64::NEG_INFINITY;
    let _ = card_id;
    if let Some(meta) = catalog().lookup_event_for_story(sid, &sup_ids) {
        let cur = current_stats_arr(state);
        let caps = max_stats_arr(state);
        let targets = cfg.strategy_coach.blueprint.target_stats;
        let bond_phase = ((50 - turn).max(0) as f64) / 49.0;

        for (idx, ch) in meta.choices.iter().take(choice_count).enumerate() {
            let mut sc = 0.0f64;
            // Target skill match
            for &sk_id in &ch.skill_ids {
                if cfg.parent_config.target_skills.contains(&sk_id) {
                    sc += 80.0;
                } else {
                    sc += 12.0;
                }
            }
            let sum_low = ch.summary.to_ascii_lowercase();
            if sum_low.contains("ends chain") {
                // Usually keep chains alive unless energy is desperate
                sc -= 18.0;
            }
            let is_rng_choice = sum_low.contains("rng:") || sum_low.contains("rng (");
            // Parse compact summary tokens like "EN +15, SPD +10 · Bond +5, Mood +1, SP +20 · Debuff risk"
            let mut token_ev = 0.0f64;
            let mut debuff_pen = 0.0f64;
            // If summary has an explicit "| fail" split, only score the primary branch here and penalize risk
            let primary_part = ch.summary.split('|').next().unwrap_or(&ch.summary);
            for raw_tok in primary_part.split([',', '·']) {
                let mut t = raw_tok.trim();
                let mut tl = t.to_ascii_lowercase();
                if let Some(rest) = tl.strip_prefix("rng:") {
                    let offset = t.len().saturating_sub(rest.len());
                    t = t[offset..].trim();
                    tl = t.to_ascii_lowercase();
                } else if tl.starts_with("rng (") {
                    if let Some(pos) = t.find("):") {
                        t = t[pos + 2..].trim();
                        tl = t.to_ascii_lowercase();
                    }
                }
                let num = extract_signed_number(t);
                if tl.contains("debuff risk") {
                    debuff_pen -= 35.0;
                } else if tl.contains("full en") {
                    let gain = (max_vital - vital).max(0);
                    token_ev += energy_delta_ev(vital, max_vital, gain, turn, false);
                } else if tl.starts_with("en ") || tl.starts_with("energy ") {
                    if let Some(n) = num {
                        token_ev += energy_delta_ev(vital, max_vital, n, turn, false);
                    }
                } else if tl.starts_with("mood ") {
                    if let Some(n) = num {
                        if n > 0 {
                            let need = (5 - mood).max(0).min(n);
                            token_ev += (need as f64) * 38.0;
                        } else {
                            token_ev += (n as f64) * 45.0;
                        }
                    }
                } else if tl.starts_with("bond ") {
                    if let Some(n) = num {
                        token_ev += (n as f64) * (1.2 + 2.4 * bond_phase);
                    }
                } else if tl.starts_with("sp ") || tl.starts_with("skill pt") {
                    if let Some(n) = num {
                        token_ev += (n as f64) * 0.95;
                    }
                } else if tl.starts_with("spd ") || tl.starts_with("speed ") {
                    if let Some(n) = num {
                        token_ev += (n as f64) * stat_weight(0, cur[0], targets[0], caps[0], turn);
                    }
                } else if tl.starts_with("sta ") || tl.starts_with("stamina ") {
                    if let Some(n) = num {
                        token_ev += (n as f64) * stat_weight(1, cur[1], targets[1], caps[1], turn);
                    }
                } else if tl.starts_with("pow ") || tl.starts_with("power ") {
                    if let Some(n) = num {
                        token_ev += (n as f64) * stat_weight(2, cur[2], targets[2], caps[2], turn);
                    }
                } else if tl.starts_with("gut ") || tl.starts_with("guts ") {
                    if let Some(n) = num {
                        token_ev += (n as f64) * stat_weight(3, cur[3], targets[3], caps[3], turn);
                    }
                } else if tl.starts_with("wit ") || tl.starts_with("wiz ") {
                    if let Some(n) = num {
                        token_ev += (n as f64) * stat_weight(4, cur[4], targets[4], caps[4], turn);
                    }
                } else if tl.contains("all stats") || tl.starts_with("all +") || tl.starts_with("all -") {
                    if let Some(n) = num {
                        for i in 0..5 {
                            token_ev += (n as f64) * stat_weight(i, cur[i], targets[i], caps[i], turn);
                        }
                    }
                } else if tl.contains("practice poor")
                    || tl.contains("night owl")
                    || tl.contains("slow metabolism")
                    || tl.contains("slacker")
                    || tl.contains("migraine")
                {
                    debuff_pen -= 55.0;
                } else if tl.contains("charming") || tl.contains("fast learner") || tl.contains("practice perfect") {
                    token_ev += 45.0;
                }
            }
            if is_rng_choice && token_ev > 0.0 {
                token_ev *= 0.70;
            }
            sc += token_ev + debuff_pen;
            if sc > best_score {
                best_score = sc;
                best_slot = (idx + 1) as i64;
            }
        }
    }

    Some(json!({
        "op": "rpc_step",
        "params": {
            "endpoint": "/single_mode/check_event",
            "payload": { "event_id": eid, "choice_number": best_slot }
        }
    }))
}

fn extract_signed_number(s: &str) -> Option<i64> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'+' || c == b'-' || c.is_ascii_digit() {
            let start = i;
            if c == b'+' || c == b'-' {
                i += 1;
            }
            let dstart = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > dstart {
                if let Ok(v) = s[start..i].parse::<i64>() {
                    return Some(v);
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

/// Pick the best Pal Outing `select_id` for Progenitors & Guides (`0` lets autoplay auto-pick
/// incomplete Goddesses 1-3 first, then Progenitors & Guides 4-5 cleanly!).
fn pal_outing_select_id(_state: &J) -> i64 {
    0
}

/// Main entry point: compute an instant (`0 ms`) local decision for ANY career state!
pub fn decide(state: &J, scen_id: i64, turn: i64, cfg: &SweepyConfig) -> LocalDecision {
    let chara = state.get("chara_info");
    let playing_state = j_i64(chara.and_then(|c| c.get("playing_state")));
    let run_style = best_running_style(state);

    // 1) Career complete / Factor select / Minigame
    if state
        .get("single_mode_finish_common")
        .map(|v| v.is_object())
        .unwrap_or(false)
        || turn > 78
    {
        return LocalDecision {
            decision: json!({"op": "terminal_finish", "params": {}}),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }
    if state
        .get("single_mode_factor_select_common")
        .map(|v| v.is_object())
        .unwrap_or(false)
    {
        return LocalDecision {
            decision: json!({"op": "rpc_step", "params": {"endpoint": "/single_mode/factor_select", "payload": {}}}),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }
    if playing_state == 6 {
        return LocalDecision {
            decision: json!({"op": "rpc_step", "params": {"endpoint": "/single_mode/minigame_end", "payload": {}}}),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }

    // 2) Active Event (`unchecked_event_array`)
    if let Some(ev_dec) = score_event_choice(state, turn, scen_id, cfg) {
        return LocalDecision {
            decision: ev_dec,
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }

    // 3) Grand Masters Venus Scenario Race states (Growth Race T24 / WBC T48 / SWBC T72 / GM Final T78)
    let vds = state.get("venus_data_set").and_then(|v| v.as_object());
    if vds
        .and_then(|v| v.get("race_reward_info"))
        .map(|v| v.is_object())
        .unwrap_or(false)
    {
        return LocalDecision {
            decision: json!({"op": "venus_race_macro", "params": {"phase": "end", "running_style": run_style}}),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }
    if vds
        .and_then(|v| v.get("race_start_info"))
        .map(|v| v.is_object())
        .unwrap_or(false)
    {
        return LocalDecision {
            decision: json!({"op": "venus_race_macro", "params": {"phase": "start", "running_style": run_style}}),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }

    // 4) Normal Race states (Result / Paddock)
    if state
        .get("race_reward_info")
        .map(|v| v.is_object())
        .unwrap_or(false)
        || playing_state == 3
    {
        return LocalDecision {
            decision: json!({"op": "race_resume_macro", "params": {"phase": "end", "running_style": run_style}}),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }
    if let Some(rsi) = state.get("race_start_info").and_then(|v| v.as_object()) {
        let pid = j_i64(rsi.get("program_id"));
        return LocalDecision {
            decision: json!({
                "op": "race_resume_macro",
                "params": { "phase": "start", "program_id": pid, "running_style": run_style }
            }),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }
    if matches!(playing_state, 2 | 4) {
        let pid = j_i64(chara.and_then(|c| c.get("race_program_id")));
        return LocalDecision {
            decision: json!({
                "op": "race_resume_macro",
                "params": { "phase": "start", "program_id": pid, "running_style": run_style }
            }),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }

    let pyr = if scen_id == 5 {
        parse_gm_pyramid(state)
    } else {
        None
    };
    let empty_shards = BTreeMap::new();
    let shards = pyr.as_ref().map(|p| &p.command_shards).unwrap_or(&empty_shards);
    let facs = extract_facility_table(state, shards);

    // 5) GM Scenario Race Top screen (when not on Home `playing_state == 1` and no facility board)
    if scen_id == 5 && playing_state != 1 && playing_state != 0 && facs.is_empty() {
        return LocalDecision {
            decision: json!({"op": "venus_race_macro", "params": {"phase": "entry", "running_style": run_style}}),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }

    // 6) Mandatory Career Goal Race turn (all training facilities disabled on Home!)
    let is_mand_race_board = !facs.is_empty() && facs.iter().all(|f| !f.enabled);
    if is_mand_race_board {
        // On T48/T72/T78 with a ready RED burst, pop Red BEFORE entering the mandatory race!
        let bp = &cfg.strategy_coach.blueprint;
        let red_ready = pyr
            .as_ref()
            .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
            .unwrap_or(false);
        if scen_id == 5 && bp.prefer_red_anchors && red_ready && matches!(turn, 48 | 72 | 78) {
            return LocalDecision {
                decision: json!({"op": "rpc_step", "params": {"endpoint": "/single_mode_venus/spirit_use", "payload": {}}}),
                candidates: vec![EvCandidate {
                    key: "wisdom".into(),
                    ev: 999.0,
                    summary: format!("Pop RED burst before T{turn} mandatory race"),
                }],
                close_call: false,
                engine_tag: "local_ev_heuristic".into(),
                projected_value: None,
            };
        }
        let (pid, target_rank) = mandatory_goal_race_on_turn(state, turn)
            .map(|(p, _, r)| (p, r))
            .unwrap_or((j_i64(chara.and_then(|c| c.get("race_program_id"))), 18));
        return LocalDecision {
            decision: json!({
                "op": "race_macro",
                "params": {
                    "phase": "entry",
                    "program_id": pid,
                    "mandatory": true,
                    "target_rank": target_rank,
                    "running_style": run_style,
                }
            }),
            candidates: Vec::new(),
            close_call: false,
            engine_tag: "local_ev_heuristic".into(),
            projected_value: None,
        };
    }

    // 7) Parent Farmer mode: honor user's scheduled race if it passes fatigue/aptitude/rainbow guards
    if cfg.mode == "parent_farmer" && scen_id == 5 {
        if let Ok(Some(sched_pid)) = crate::sweepy::scheduled_race_for_turn(state, turn, cfg) {
            let has_monster_rainbow = facs.iter().any(|f| f.enabled && f.total_stat >= 65 && f.fail_pct <= 15);
            if !has_monster_rainbow {
                let bp = &cfg.strategy_coach.blueprint;
                let red_ready = pyr
                    .as_ref()
                    .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
                    .unwrap_or(false);
                if bp.prefer_red_anchors && red_ready && matches!(turn, 48 | 72 | 78) {
                    return LocalDecision {
                        decision: json!({"op": "rpc_step", "params": {"endpoint": "/single_mode_venus/spirit_use", "payload": {}}}),
                        candidates: vec![EvCandidate {
                            key: "wisdom".into(),
                            ev: 999.0,
                            summary: format!("Pop RED burst before T{turn} scheduled race"),
                        }],
                        close_call: false,
                        engine_tag: "local_ev_heuristic".into(),
                        projected_value: None,
                    };
                }
                return LocalDecision {
                    decision: json!({
                        "op": "race_macro",
                        "params": {
                            "phase": "entry",
                            "program_id": sched_pid,
                            "mandatory": false,
                            "target_rank": 1,
                            "running_style": run_style,
                        }
                    }),
                    candidates: Vec::new(),
                    close_call: false,
                    engine_tag: "local_ev_heuristic".into(),
                    projected_value: None,
                };
            }
        }
    }

    // 8) Home Turn: Score EVERY legal action using our 5-term EV model!
    decide_home(state, scen_id, turn, pyr.as_ref(), &facs, run_style, cfg)
}

fn decide_home(
    state: &J,
    scen_id: i64,
    turn: i64,
    pyr: Option<&GmPyramid>,
    facs: &[gemini::FacilityRow],
    run_style: i64,
    cfg: &SweepyConfig,
) -> LocalDecision {
    let chara = state.get("chara_info");
    let vital = j_i64(chara.and_then(|c| c.get("vital")));
    let max_vital = j_i64(chara.and_then(|c| c.get("max_vital"))).max(100);
    let mood = j_i64(chara.and_then(|c| c.get("motivation")));
    let cur = current_stats_arr(state);
    let caps = max_stats_arr(state);
    let bp = &cfg.strategy_coach.blueprint;
    let anc = detect_ancestors_state(state);
    let bad_conds = extract_bad_conditions(state);
    let is_sum = is_summer_turn(turn);
    let red_ready = pyr
        .map(|p| p.ready_burst.as_deref() == Some("Red") && p.active_goddess.is_none())
        .unwrap_or(false);
    let bond_phase = ((50 - turn).max(0) as f64) / 49.0;

    // Track facility levels if available in chara_info.training_level_info_array
    let mut fac_levels = [1i64; 5];
    if let Some(arr) = chara
        .and_then(|c| c.get("training_level_info_array"))
        .and_then(|v| v.as_array())
    {
        for row in arr {
            let cid = j_i64(row.get("command_id"));
            let lv = j_i64(row.get("level")).max(1);
            let idx = match cid {
                101 | 601 => Some(0),
                105 | 602 => Some(1),
                102 | 603 => Some(2),
                103 | 604 => Some(3),
                106 | 605 => Some(4),
                _ => None,
            };
            if let Some(i) = idx {
                fac_levels[i] = lv;
            }
        }
    }

    let mut scored: Vec<(EvCandidate, J)> = Vec::new();

    // 8a) Five training facilities
    let mut best_safe_train_stats = 0i64;
    let mut best_safe_train_partners = 0usize;
    for f in facs {
        if !f.enabled {
            continue;
        }
        if f.fail_pct <= 15 {
            best_safe_train_stats = best_safe_train_stats.max(f.total_stat);
            best_safe_train_partners = best_safe_train_partners.max(f.partners);
        }

        // Term 1: Blueprint-weighted stat + SP gain
        let mut stat_ev = 0.0f64;
        for i in 0..5 {
            if f.gains[i] > 0 {
                let eff = f.gains[i].min((caps[i] - cur[i]).max(0));
                stat_ev += (eff as f64) * stat_weight(i, cur[i], bp.target_stats[i], caps[i], turn);
            }
        }
        let sp_ev = (f.sp as f64) * 0.95;

        // Term 2: Bond snowball + Ancestors unlock/Passion
        let mut bond_ev = 0.0f64;
        let mut unbonded = 0usize;
        for &b in &f.partner_bonds {
            if b < 80 {
                unbonded += 1;
                bond_ev += 6.0 + 18.0 * bond_phase;
                if b >= 65 {
                    bond_ev += 6.0; // About to unlock rainbow!
                }
            }
        }
        if f.has_ancestors {
            if !anc.outing_unlocked {
                bond_ev += 26.0;
            } else if !anc.passion_active {
                bond_ev += 17.0;
            } else {
                bond_ev += 5.0;
            }
        }

        // Facility leveling compounding bonus (early/mid career on needed facilities)
        let fac_lv_ev = if !is_sum && turn <= 52 && fac_levels[f.facility_idx] < 5 {
            let def = (bp.target_stats[f.facility_idx] - cur[f.facility_idx]).max(0);
            if def >= 250 {
                4.5 * ((55 - turn).max(0) as f64 / 54.0)
            } else {
                1.5
            }
        } else {
            0.0
        };

        // Term 3: Energy continuation curve
        let en_ev = energy_delta_ev(vital, max_vital, f.energy, turn, red_ready);

        // Term 5: GM fragment / 2x / Slot 1 & 5 EV
        let sh_ev = shard_ev(
            f.shard.as_ref(),
            pyr,
            turn,
            bp.target_goddess_levels,
            bp.prefer_red_anchors,
        );

        // Active Blue Goddess bonus (buffs hints + SP + guarantees Ancestors proc -> favor multi-partner trainings)
        let blue_bonus = if pyr.and_then(|p| p.active_goddess.as_deref()) == Some("Blue") {
            (f.partners as f64) * 7.0
        } else {
            0.0
        };

        // Term 4: Exact fail-rate risk penalty
        let success_ev = stat_ev + sp_ev + bond_ev + fac_lv_ev + en_ev + sh_ev + blue_bonus;
        let p_fail = (f.fail_pct.clamp(0, 100) as f64) / 100.0;
        let fail_penalty = if f.fail_pct >= 20 { 165.0 } else { 115.0 };
        let mut total_ev = (1.0 - p_fail) * success_ev - p_fail * fail_penalty;

        // Low-value Wit penalty at low/mid energy (prefer clean Rest over empty Wit unless good shard/Ancestors)
        let has_2x = f.shard.as_ref().map(|s| s.double).unwrap_or(false);
        if f.facility_idx == 4
            && vital <= 52
            && (f.total_stat + f.sp) <= 26
            && f.partners <= 1
            && !f.has_ancestors
            && !has_2x
        {
            total_ev -= 16.0;
        }

        let key = match f.facility_idx {
            0 => "train_speed",
            1 => "train_stamina",
            2 => "train_power",
            3 => "train_guts",
            _ => "train_wit",
        };
        let summary = format!(
            "{} +{}st +{}sp {:+}e {}%f ({}p, {}<80b{})",
            f.facility.to_uppercase(),
            f.total_stat,
            f.sp,
            f.energy,
            f.fail_pct,
            f.partners,
            unbonded,
            if f.has_ancestors { ",Anc" } else { "" }
        );
        let dec = json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode/exec_command",
                "payload": { "command_id": f.command_id }
            }
        });
        scored.push((
            EvCandidate {
                key: key.into(),
                ev: total_ev,
                summary,
            },
            dec,
        ));
    }

    // 8b) Rest (`701` normal, `304` Summer Rest / Outing)
    let rest_cid = if is_sum { 304 } else { 701 };
    let rest_sh = pyr.and_then(|p| {
        p.command_shards
            .get(&rest_cid)
            .or_else(|| if is_sum { p.command_shards.get(&901) } else { None })
    });
    let mut rest_ev = energy_delta_ev(vital, max_vital, 50, turn, red_ready)
        + shard_ev(
            rest_sh,
            pyr,
            turn,
            bp.target_goddess_levels,
            bp.prefer_red_anchors,
        );
    // Avoid resting at high energy
    if vital >= max_vital - 22 {
        rest_ev -= 45.0;
    } else if vital <= 45 && !is_sum {
        rest_ev += 6.0;
    }
    scored.push((
        EvCandidate {
            key: "rest".into(),
            ev: rest_ev,
            summary: format!("Rest (+50 EN from {vital}/{max_vital})"),
        },
        json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode/exec_command",
                "payload": { "command_id": rest_cid }
            }
        }),
    ));

    // 8c) Pal Outing (`390`) & Solo Outing (`301`) — outside Summer
    if !is_sum {
        let out_sh = pyr.and_then(|p| {
            p.command_shards
                .get(&390)
                .or_else(|| p.command_shards.get(&301))
        });
        let out_sh_ev = shard_ev(
            out_sh,
            pyr,
            turn,
            bp.target_goddess_levels,
            bp.prefer_red_anchors,
        );
        let out_has_2x = out_sh.map(|s| s.double).unwrap_or(false);

        let pal_dates = anc.dates_remaining.unwrap_or(0);
        if anc.outing_unlocked && pal_dates > 0 {
            let mood_ev = if mood <= 3 {
                72.0
            } else if mood == 4 {
                38.0
            } else {
                0.0
            };
            let mut pal_ev = energy_delta_ev(vital, max_vital, 42, turn, red_ready)
                + mood_ev
                + 22.0 // stats + SP + passion/bond bonus
                + out_sh_ev;
            // Save Final Ancestors Date (#5 — Pure Passion) for post-Senior-Summer (T65+)
            if pal_dates == 1 && turn <= 64 {
                pal_ev -= 95.0;
            }
            // High-energy Pal Outing waste guard (unless needed/2x shard or mood <= 3)
            if vital >= max_vital - 25 && mood >= 4 && !out_has_2x && out_sh_ev < 22.0 {
                pal_ev -= 65.0;
            }
            let sel_id = pal_outing_select_id(state);
            scored.push((
                EvCandidate {
                    key: "outing_pal".into(),
                    ev: pal_ev,
                    summary: format!("Pal Outing (+42 EN, M:{mood}, D:{pal_dates})"),
                },
                json!({
                    "op": "rpc_step",
                    "params": {
                        "endpoint": "/single_mode/exec_command",
                        "payload": { "command_id": 390, "select_id": sel_id }
                    }
                }),
            ));
        }

        // Solo outing (useful for Mood <= 3 when no Pal dates remain)
        let solo_mood_ev = if mood <= 2 {
            88.0
        } else if mood == 3 {
            54.0
        } else if mood == 4 {
            16.0
        } else {
            -25.0
        };
        let solo_ev = solo_mood_ev + out_sh_ev - 6.0;
        scored.push((
            EvCandidate {
                key: "outing_solo".into(),
                ev: solo_ev,
                summary: format!("Solo Outing (M:{mood})"),
            },
            json!({
                "op": "rpc_step",
                "params": {
                    "endpoint": "/single_mode/exec_command",
                    "payload": { "command_id": 301 }
                }
            }),
        ));

        // 8d) Infirmary (`801`) when bad conditions active
        let inf_enabled = find_command_row(state, 801)
            .and_then(|r| r.get("is_enable"))
            .and_then(|v| v.as_i64())
            .map(|v| v != 0)
            .unwrap_or(false);
        if inf_enabled && !bad_conds.is_empty() {
            let inf_sh = pyr.and_then(|p| p.command_shards.get(&801));
            let inf_ev = 148.0
                + energy_delta_ev(vital, max_vital, 20, turn, red_ready)
                + shard_ev(
                    inf_sh,
                    pyr,
                    turn,
                    bp.target_goddess_levels,
                    bp.prefer_red_anchors,
                );
            scored.push((
                EvCandidate {
                    key: "infirmary".into(),
                    ev: inf_ev,
                    summary: format!("Infirmary (cure {})", bad_conds.join(",")),
                },
                json!({
                    "op": "rpc_step",
                    "params": {
                        "endpoint": "/single_mode/exec_command",
                        "payload": { "command_id": 801 }
                    }
                }),
            ));
        }

        // 8e) Voluntary Graded Race (`G1 / G2 / G3` matching aptitudes, < 2 consecutive races)
        //     + Mandatory Career Fan/Placement Goal Guard (never fail a G1 fan gate or fan goal!)
        let consec = consecutive_races_before(state, turn);
        let goal_urg = crate::sweepy::gemini::evaluate_goal_race_urgency(state, turn);
        let force_goal_race = goal_urg
            .as_ref()
            .map(|u| {
                if u.must_race_now {
                    true
                } else if u.prefer_race_now {
                    let thr = if u.recommended_race.grade == "G1" { 58 } else { 48 };
                    best_safe_train_stats < thr
                } else {
                    false
                }
            })
            .unwrap_or(false);
        let races = available_voluntary_races(state, turn);
        let chosen_vol = if force_goal_race {
            goal_urg.as_ref().map(|u| u.recommended_race.clone())
        } else if consec < 2 {
            races.first().cloned()
        } else {
            None
        };
        if let Some(top_r) = chosen_vol {
            let base_r = match top_r.grade.as_str() {
                "G1" => 68.0,
                "G2" => 52.0,
                "G3" => 38.0,
                _ => 24.0,
            };
            let race_sh = pyr.and_then(|p| p.command_shards.get(&401));
            let mut race_ev = base_r
                + energy_delta_ev(vital, max_vital, -15, turn, red_ready)
                + shard_ev(
                    race_sh,
                    pyr,
                    turn,
                    bp.target_goddess_levels,
                    bp.prefer_red_anchors,
                );
            // Don't race right before Summer if it drops energy below 75 without a Red burst
            if matches!(turn, 36 | 60) && vital - 15 < 75 && !red_ready && !force_goal_race {
                race_ev -= 45.0;
            }
            // Bonus if holding ready Red near T48/T72 so we gain SP + fans safely
            if red_ready && next_red_anchor(turn).1 <= 5 {
                race_ev += 16.0;
            }
            let mut race_summary = format!("{} {} ({}m {})", top_r.grade, top_r.name, top_r.distance, top_r.ground);
            if let Some(ref u) = goal_urg {
                if u.must_race_now {
                    race_ev = 960.0;
                    race_summary = format!(
                        "{} {} [FAN GUARD: {} by T{}, {} backup left]",
                        top_r.grade, top_r.name, u.goal_label, u.deadline_turn, u.eligible_future_turns
                    );
                } else if force_goal_race {
                    race_ev = race_ev.max(320.0);
                    race_summary = format!(
                        "{} {} [GOAL RACE: {} by T{}, +{}f]",
                        top_r.grade, top_r.name, u.goal_label, u.deadline_turn, top_r.first_place_fans
                    );
                }
            }
            scored.push((
                EvCandidate {
                    key: "race".into(),
                    ev: race_ev,
                    summary: race_summary,
                },
                json!({
                    "op": "race_macro",
                    "params": {
                        "phase": "entry",
                        "program_id": top_r.program_id,
                        "mandatory": false,
                        "target_rank": if force_goal_race { 1 } else { 18 },
                        "running_style": run_style,
                    }
                }),
            ));
        }
    }

    // 8f) Goddess Wisdom Activation (`spirit_use`) when a burst is ready (8/8)
    let goal_urg_block_wis = !is_sum
        && crate::sweepy::gemini::evaluate_goal_race_urgency(state, turn)
            .map(|u| {
                u.must_race_now
                    || (u.prefer_race_now
                        && best_safe_train_stats < if u.recommended_race.grade == "G1" { 58 } else { 48 })
            })
            .unwrap_or(false);
    let sched_race_will_run = goal_urg_block_wis
        || (cfg.force_schedule_in_scoremaxxer
            && cfg.mode != "parent_farmer"
            && best_safe_train_stats < 65
            && crate::sweepy::scheduled_race_for_turn(state, turn, cfg)
                .ok()
                .flatten()
                .is_some());

    if scen_id == 5 {
        if let Some(p) = pyr {
            if p.active_goddess.is_none() {
                if let Some(ref ready) = p.ready_burst {
                    let (_, turns_to_anchor) = next_red_anchor(turn);
                    let wis_ev = match ready.as_str() {
                        "Red" => {
                            if bp.prefer_red_anchors && matches!(turn, 48 | 72 | 78) {
                                999.0
                            } else if bp.prefer_red_anchors && matches!(turns_to_anchor, 1..=5) {
                                -500.0 // Hold for T48/T72/T78 anchor!
                            } else if vital <= 65 {
                                155.0 + energy_delta_ev(vital, max_vital, 50, turn, false)
                            } else if best_safe_train_stats >= 36 || (is_sum && best_safe_train_stats >= 30) {
                                145.0
                            } else {
                                95.0
                            }
                        }
                        "Blue" => {
                            if sched_race_will_run {
                                -500.0 // Never waste training-only Blue burst on a [SCHED] race turn!
                            } else if !bad_conds.is_empty() || mood <= 3 {
                                // Blue cures Practice Poor/bad conditions + boosts Mood + training!
                                235.0
                            } else if best_safe_train_stats < 32 && best_safe_train_partners < 2 {
                                35.0 // Don't waste Blue on a forced Rest / all-high-fail board (even in Summer!)
                            } else if best_safe_train_stats >= 36
                                || best_safe_train_partners >= 2
                                || (is_sum && best_safe_train_stats >= 32)
                            {
                                165.0
                            } else {
                                125.0
                            }
                        }
                        _ => {
                            // Yellow: great training bonus — never waste on a [SCHED] race or forced Rest turn
                            if sched_race_will_run {
                                -500.0
                            } else if best_safe_train_stats < 32 {
                                35.0 // Require at least one safe (<=15% fail) >=32-stat training, even in Summer!
                            } else {
                                155.0
                            }
                        }
                    };
                    scored.push((
                        EvCandidate {
                            key: "wisdom".into(),
                            ev: wis_ev,
                            summary: format!("Activate {ready} Goddess Wisdom"),
                        },
                        json!({
                            "op": "rpc_step",
                            "params": {
                                "endpoint": "/single_mode_venus/spirit_use",
                                "payload": {}
                            }
                        }),
                    ));
                }
            }
        }
    }

    scored.sort_by(|a, b| b.0.ev.partial_cmp(&a.0.ev).unwrap_or(std::cmp::Ordering::Equal));

    let close_call = if scored.len() >= 2 {
        let gap = scored[0].0.ev - scored[1].0.ev;
        gap <= 14.0
    } else {
        false
    };

    let candidates: Vec<EvCandidate> = scored.iter().take(5).map(|(c, _)| c.clone()).collect();
    let best_dec = scored
        .into_iter()
        .next()
        .map(|(_, d)| d)
        .unwrap_or_else(|| {
            json!({
                "op": "rpc_step",
                "params": {
                    "endpoint": "/single_mode/exec_command",
                    "payload": { "command_id": rest_cid }
                }
            })
        });

    LocalDecision {
        decision: best_dec,
        candidates,
        close_call,
        engine_tag: "local_ev_heuristic".into(),
        projected_value: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn mk_home_state(turn: i64, vital: i64, mood: i64, cmds: J) -> J {
        json!({
            "chara_info": {
                "turn": turn,
                "scenario_id": 5,
                "playing_state": 1,
                "vital": vital,
                "max_vital": 104,
                "motivation": mood,
                "speed": 600,
                "stamina": 450,
                "power": 500,
                "guts": 350,
                "wiz": 420,
                "max_speed": 1500,
                "max_stamina": 1400,
                "max_power": 1500,
                "max_guts": 1300,
                "max_wiz": 1300,
                "proper_running_style_nige": 7,
                "proper_running_style_senko": 6,
                "proper_running_style_sashi": 4,
                "proper_running_style_oikomi": 2,
                "support_card_array": [{"position": 6, "support_card_id": 30137}],
                "evaluation_info_array": [
                    {"target_id": 1, "evaluation": 50},
                    {"target_id": 2, "evaluation": 60},
                    {"target_id": 6, "evaluation": 80, "is_outing": 1, "story_step": 2}
                ],
                "chara_effect_id_array": []
            },
            "home_info": {
                "command_info_array": cmds
            },
            "venus_data_set": {
                "venus_chara_info_array": [
                    {"chara_id": 9040, "venus_level": 1},
                    {"chara_id": 9041, "venus_level": 1},
                    {"chara_id": 9042, "venus_level": 1}
                ],
                "spirit_info_array": []
            }
        })
    }

    #[test]
    fn local_ev_picks_monster_speed_rainbow_and_rests_when_exhausted() {
        let cfg = SweepyConfig::default();
        // Healthy energy + monster 0% fail Speed rainbow -> MUST pick train_speed (101)
        let st_ok = mk_home_state(
            30,
            78,
            5,
            json!([
                {"command_id": 101, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1, 2],
                 "params_inc_dec_info_array": [{"target_type": 1, "value": 52}, {"target_type": 3, "value": 16}, {"target_type": 30, "value": 20}, {"target_type": 10, "value": -21}]},
                {"command_id": 106, "is_enable": 1, "failure_rate": 0, "training_partner_array": [],
                 "params_inc_dec_info_array": [{"target_type": 5, "value": 14}, {"target_type": 30, "value": 5}, {"target_type": 10, "value": 5}]}
            ]),
        );
        let d_ok = decide(&st_ok, 5, 30, &cfg);
        assert_eq!(d_ok.decision["params"]["payload"]["command_id"], json!(101));

        // Exhausted energy (15/104) with 3 Ancestors Pal dates left -> picks Pal Outing (390) over Rest/45% fail!
        let mut st_low = mk_home_state(
            30,
            15,
            5,
            json!([
                {"command_id": 101, "is_enable": 1, "failure_rate": 45, "training_partner_array": [1],
                 "params_inc_dec_info_array": [{"target_type": 1, "value": 25}, {"target_type": 30, "value": 8}, {"target_type": 10, "value": -21}]},
                {"command_id": 106, "is_enable": 1, "failure_rate": 0, "training_partner_array": [],
                 "params_inc_dec_info_array": [{"target_type": 5, "value": 14}, {"target_type": 30, "value": 5}, {"target_type": 10, "value": 5}]}
            ]),
        );
        let d_pal = decide(&st_low, 5, 30, &cfg);
        assert_eq!(d_pal.decision["params"]["payload"]["command_id"], json!(390));

        // Exhausted energy (15/104) with only Final Date #5 left on T30 -> MUST save Date #5 and pick Rest (701)!
        st_low["chara_info"]["evaluation_info_array"][2]["story_step"] = json!(4);
        let d_rest = decide(&st_low, 5, 30, &cfg);
        assert_eq!(d_rest.decision["params"]["payload"]["command_id"], json!(701));
    }

    #[test]
    fn local_ev_holds_red_before_t48_and_pops_blue_on_practice_poor() {
        let cfg = SweepyConfig::default();
        // Ready Red on T46 (2 turns before T48 WBC) -> MUST HOLD Red (pick Speed, NOT spirit_use!)
        let mut st_red = mk_home_state(
            46,
            65,
            5,
            json!([
                {"command_id": 101, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1],
                 "params_inc_dec_info_array": [{"target_type": 1, "value": 30}, {"target_type": 30, "value": 10}, {"target_type": 10, "value": -20}]}
            ]),
        );
        st_red["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 1},
            {"spirit_num": 5, "spirit_id": 1},
            {"spirit_num": 15, "spirit_id": 9040}
        ]);
        let d_red = decide(&st_red, 5, 46, &cfg);
        assert_ne!(
            d_red.decision["params"]["endpoint"].as_str(),
            Some("/single_mode_venus/spirit_use")
        );

        // Ready Blue on T43 with Practice Poor (effect 6) & mood 3 -> MUST POP Blue immediately!
        let mut st_blue = mk_home_state(
            43,
            50,
            3,
            json!([
                {"command_id": 101, "is_enable": 1, "failure_rate": 12, "training_partner_array": [1],
                 "params_inc_dec_info_array": [{"target_type": 1, "value": 24}, {"target_type": 30, "value": 8}, {"target_type": 10, "value": -20}]}
            ]),
        );
        st_blue["chara_info"]["chara_effect_id_array"] = json!([6]);
        st_blue["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 9},
            {"spirit_num": 5, "spirit_id": 9},
            {"spirit_num": 15, "spirit_id": 9041}
        ]);
        let d_blue = decide(&st_blue, 5, 43, &cfg);
        assert_eq!(
            d_blue.decision["params"]["endpoint"].as_str(),
            Some("/single_mode_venus/spirit_use")
        );
    }

    #[test]
    fn local_ev_handles_gm_venus_race_and_events_cleanly() {
        let cfg = SweepyConfig::default();
        let st_gm = json!({
            "chara_info": {"turn": 48, "scenario_id": 5, "playing_state": 10, "proper_running_style_senko": 7},
            "venus_data_set": {}
        });
        let d_gm = decide(&st_gm, 5, 48, &cfg);
        assert_eq!(d_gm.decision["op"], json!("venus_race_macro"));
        assert_eq!(d_gm.decision["params"]["phase"], json!("entry"));
        assert_eq!(d_gm.decision["params"]["running_style"], json!(2));
    }

    #[test]
    fn run14_regression_summer_rest_304_no_yellow_waste_and_sched_guards() {
        let mut cfg = SweepyConfig::default();
        cfg.force_schedule_in_scoremaxxer = true;

        // 1) T64 Summer at 35 EN with every facility >= 31% fail & Yellow ready:
        // MUST emit Summer Rest (command_id = 304, NOT 901) and MUST NOT waste Yellow Wisdom!
        let mut st_t64 = mk_home_state(
            64,
            35,
            5,
            json!([
                {"command_id": 601, "is_enable": 1, "failure_rate": 32, "training_partner_array": [1],
                 "params_inc_dec_info_array": [{"target_type": 1, "value": 28}, {"target_type": 30, "value": 8}, {"target_type": 10, "value": -24}]},
                {"command_id": 605, "is_enable": 1, "failure_rate": 0, "training_partner_array": [],
                 "params_inc_dec_info_array": [{"target_type": 5, "value": 12}, {"target_type": 30, "value": 4}, {"target_type": 10, "value": 5}]}
            ]),
        );
        st_t64["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 17},
            {"spirit_num": 5, "spirit_id": 17},
            {"spirit_num": 15, "spirit_id": 9042}
        ]);
        let d_t64 = decide(&st_t64, 5, 64, &cfg);
        assert_eq!(d_t64.decision["params"]["payload"]["command_id"], json!(304));
        let formatted = crate::sweepy::format_decision(&d_t64.decision, &st_t64, false);
        assert!(matches!(formatted.action, crate::sweepy::AdviceAction::Rest { is_summer: true }));

        // 2) Forced [SCHED] race turn with Blue ready -> MUST NOT waste Blue Wisdom!
        cfg.parent_config.race_schedule.insert("37".into(), 1026);
        let mut st_sched = mk_home_state(
            37,
            70,
            5,
            json!([
                {"command_id": 601, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1, 2],
                 "params_inc_dec_info_array": [{"target_type": 1, "value": 38}, {"target_type": 30, "value": 10}, {"target_type": 10, "value": -20}]}
            ]),
        );
        st_sched["chara_info"]["proper_ground_turf"] = json!(7);
        st_sched["chara_info"]["proper_ground_dirt"] = json!(7);
        st_sched["chara_info"]["proper_distance_middle"] = json!(7);
        st_sched["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 9},
            {"spirit_num": 5, "spirit_id": 9},
            {"spirit_num": 15, "spirit_id": 9041}
        ]);
        let d_sched = decide(&st_sched, 5, 37, &cfg);
        assert_ne!(
            d_sched.decision["params"]["endpoint"].as_str(),
            Some("/single_mode_venus/spirit_use")
        );
        // Even if Sweepy RL picked Wisdom (Blue) on a [SCHED] turn, schedule override MUST replace it with Race!
        let base_wis = crate::sweepy::AdviceSnap {
            category: "wisdom".into(),
            headline: "ACTIVATE GODOLPHIN BARB (BLUE)".into(),
            action: crate::sweepy::AdviceAction::Wisdom,
            ..Default::default()
        };
        let ov = crate::sweepy::apply_scoremaxxer_schedule_override(base_wis, &st_sched, 37, &cfg);
        assert!(matches!(ov.action, crate::sweepy::AdviceAction::Race { program_id: 1026, .. }));

        // 3) Fatigue Death-Spiral Guard: 2 consecutive races + 35 EN -> MUST skip 3rd consecutive [SCHED] race!
        st_sched["chara_info"]["vital"] = json!(35);
        st_sched["race_history"] = json!([{"turn": 35}, {"turn": 36}]);
        assert!(crate::sweepy::scheduled_race_for_turn(&st_sched, 37, &cfg).is_err());

        // 4) Aptitude Guard: C-aptitude Long (5) on Long race (3200m / pid=4 Tenno Sho Spring) -> MUST skip!
        cfg.parent_config.race_schedule.insert("56".into(), 4);
        let mut st_long = mk_home_state(56, 80, 5, json!([]));
        st_long["chara_info"]["proper_ground_turf"] = json!(7);
        st_long["chara_info"]["proper_distance_long"] = json!(5); // C aptitude!
        assert!(crate::sweepy::scheduled_race_for_turn(&st_long, 56, &cfg).is_err());
    }

    #[test]
    fn acupuncturist_never_gambles_choice1_and_adapts_charm_vs_safe() {
        let cfg = SweepyConfig::default();
        // Verify universal catalog lookup resolves 501067720 (Satono Diamond Acupuncturist) with all 5 summaries
        let meta = catalog()
            .lookup_event_for_story(501067720, &[])
            .expect("universal Acupuncturist event must resolve");
        assert_eq!(meta.choices.len(), 5);
        assert!(meta.choices[0].summary.contains("30%"));
        assert!(meta.choices[4].summary.contains("100% safe"));

        let mk_acu = |turn: i64, vital: i64, mood: i64, evals: J, effects: J| {
            json!({
                "chara_info": {
                    "turn": turn,
                    "scenario_id": 5,
                    "vital": vital,
                    "max_vital": 100,
                    "motivation": mood,
                    "speed": 400, "stamina": 350, "power": 350, "guts": 250, "wiz": 300,
                    "max_speed": 1500, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                    "support_card_array": [],
                    "evaluation_info_array": evals,
                    "chara_effect_id_array": effects
                },
                "unchecked_event_array": [{
                    "event_id": 7020,
                    "story_id": 501067720,
                    "event_contents_info": {
                        "choice_array": [
                            {"select_index": 1}, {"select_index": 2}, {"select_index": 3},
                            {"select_index": 4}, {"select_index": 5}
                        ]
                    }
                }]
            })
        };

        // 1) Early game (T18, 4 unbonded supports, no Charming) -> Choice #4 (Charm Chakra ~85%)
        let st_early = mk_acu(
            18,
            60,
            4,
            json!([
                {"target_id": 1, "evaluation": 35},
                {"target_id": 2, "evaluation": 40},
                {"target_id": 3, "evaluation": 45},
                {"target_id": 4, "evaluation": 50},
                {"target_id": 5, "evaluation": 85}
            ]),
            json!([]),
        );
        let d_early = decide(&st_early, 5, 18, &cfg);
        assert_eq!(d_early.decision["params"]["payload"]["choice_number"], json!(4));

        // 2) Already bonded (or late game T40, mood 5, healthy EN) -> Choice #5 (100% safe +10 EN), NEVER #1!
        let st_late = mk_acu(
            40,
            65,
            5,
            json!([
                {"target_id": 1, "evaluation": 95},
                {"target_id": 2, "evaluation": 90},
                {"target_id": 3, "evaluation": 85},
                {"target_id": 4, "evaluation": 85},
                {"target_id": 5, "evaluation": 90}
            ]),
            json!([]),
        );
        let d_late = decide(&st_late, 5, 40, &cfg);
        assert_eq!(d_late.decision["params"]["payload"]["choice_number"], json!(5));

        // 3) Early game but already has Charming ○ (effect 8) & mood 5 -> Choice #5 (100% safe +10 EN)
        let st_has_charm = mk_acu(
            18,
            65,
            5,
            json!([
                {"target_id": 1, "evaluation": 35},
                {"target_id": 2, "evaluation": 40},
                {"target_id": 3, "evaluation": 45},
                {"target_id": 4, "evaluation": 50}
            ]),
            json!([8]),
        );
        let d_has_charm = decide(&st_has_charm, 5, 18, &cfg);
        assert_eq!(d_has_charm.decision["params"]["payload"]["choice_number"], json!(5));

        // 4) Cafeteria RNG debuff risk event (501067516: Choice 1 safe EN+10,SP+5 vs Choice 2 RNG EN+30,SP+10 · Debuff risk)
        // At 75/100 EN, safe Choice #1 MUST beat the Slow Metabolism gamble!
        let st_cafe = json!({
            "chara_info": {
                "turn": 30, "scenario_id": 5, "vital": 75, "max_vital": 100, "motivation": 5,
                "speed": 600, "stamina": 500, "power": 500, "guts": 400, "wiz": 450,
                "max_speed": 1500, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                "support_card_array": [], "evaluation_info_array": [], "chara_effect_id_array": []
            },
            "unchecked_event_array": [{
                "event_id": 7000,
                "story_id": 501067516,
                "event_contents_info": {
                    "choice_array": [{"select_index": 1}, {"select_index": 2}]
                }
            }]
        });
        let d_cafe = decide(&st_cafe, 5, 30, &cfg);
        assert_eq!(d_cafe.decision["params"]["payload"]["choice_number"], json!(1));
    }
}
