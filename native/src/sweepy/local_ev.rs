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
    self, consecutive_races_before, current_stats_arr,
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

/// Goddess-burst preference priority for a shard color (`Red`, `Blue`, `Yellow`).
fn goddess_color_priority(
    color: &str,
    p: &GmPyramid,
    turn: i64,
    target_levels: [i64; 3],
    prefer_red_anchors: bool,
) -> f64 {
    let (_, lagging) = goddess_milestone_info(turn, p.levels);
    let c_idx = match color {
        "Red" => 0,
        "Blue" => 1,
        "Yellow" => 2,
        _ => 0,
    };
    let (_, turns_to_anchor) = next_red_anchor(turn);
    let in_red_window = prefer_red_anchors
        && ((43..=47).contains(&turn)
            || (67..=71).contains(&turn)
            || (73..=77).contains(&turn)
            || turns_to_anchor <= 5);

    if in_red_window && color == "Red" && !p.red_locked {
        28.0
    } else if lagging.contains(&color) {
        18.0
    } else if p.levels[c_idx] < target_levels[c_idx] {
        13.0
    } else if p.levels[c_idx] >= target_levels[c_idx] + 1 {
        // Already overshot target level (e.g. Yellow Lv4/3) — avoid locking Slot 1/5 to it
        -10.0
    } else {
        0.0
    }
}

/// Real GM `+3` vs `+2` mixed-color crystal parity bonus (`mechanics.rs:349-389`, `env.rs:1309-1323`):
/// - Pair right-child slots (1-indexed 2, 4, 6, 8; `bottom_count` odd): avoiding left sibling color
///   yields a `+3` mixed-color pair crystal instead of `+2`.
/// - Quad setup slots (1-indexed 3, 7; `bottom_count == 2 || 6`): avoiding Slot 1 / Slot 5 anchor
///   color yields a `+3` mixed-color quad crystal instead of `+2`.
fn mixed_crystal_parity_bonus(color: &str, p: &GmPyramid) -> f64 {
    let n = p.bottom_count;
    if n >= 8 || p.active_goddess.is_some() {
        return 0.0;
    }
    if n % 2 == 1 {
        if let Some((prev_col, _)) = p.bottom_slots.get(&(n as i64)) {
            if prev_col != color {
                return if n <= 3 { 8.0 } else { 5.0 };
            }
        }
    } else if n == 2 || n == 6 {
        if let Some((anc_col, _)) = p.bottom_slots.get(&((n - 1) as i64)) {
            if anc_col != color {
                return if n == 2 { 6.5 } else { 4.5 };
            }
        }
    }
    0.0
}

/// Exact win probability for Slot 1 vs Slot 5 given current count difference `diff = c1 - c5`
/// and `future_slots` remaining after this pick (`0..=2`), with exact 50/50 coin flip on ties
/// (`mechanics.rs:481`).
fn exact_s1_win_prob(diff: i64, future_slots: i64) -> f64 {
    if future_slots <= 0 {
        if diff > 0 {
            1.0
        } else if diff < 0 {
            0.0
        } else {
            0.5
        }
    } else {
        (exact_s1_win_prob(diff + 1, future_slots - 1)
            + exact_s1_win_prob(diff, future_slots - 1)
            + exact_s1_win_prob(diff - 1, future_slots - 1))
            / 3.0
    }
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
    let apex_locked = p.bottom_count >= 5 && p.slot1.is_some() && p.slot1 == p.slot5;
    let prio = goddess_color_priority(&sh.color, p, turn, target_levels, prefer_red_anchors);

    if is_anchor_slot {
        v += prio;
    } else if !apex_locked {
        v += prio.max(0.0) * 0.20 + mixed_crystal_parity_bonus(&sh.color, p);
    } else {
        // Apex color is 100% locked (Slot 1 == Slot 5): prioritize +3 mixed-color crystal parity!
        v += mixed_crystal_parity_bonus(&sh.color, p) + prio.max(0.0) * 0.01;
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

    // Align event/goddess blueprint targets with active mode (never let stale Parent-Farm
    // targets `[1100, 650, ...]` or `[5, 3, 3]` poison Scoremaxxer Ace event & shard choices!)
    let mode_parent = cfg.mode == "parent_farmer";
    // Honor explicit user-pinned Event Locks in Parent Farmer mode (`event_locks` stores 0-based
    // choice indices; `/single_mode/check_event` expects 1-based `choice_number`).
    if mode_parent && !cfg.parent_config.event_locks.is_empty() && sid > 0 {
        let locked_idx = (card_id > 0)
            .then(|| cfg.parent_config.event_locks.get(&format!("{sid}:{card_id}")).copied())
            .flatten()
            .or_else(|| {
                sup_ids.iter().find_map(|&sup| {
                    cfg.parent_config
                        .event_locks
                        .get(&format!("{sid}:{sup}"))
                        .copied()
                })
            })
            .or_else(|| cfg.parent_config.event_locks.get(&sid.to_string()).copied());
        if let Some(idx) = locked_idx {
            if idx >= 0 && (idx as usize) < choice_count {
                return Some(json!({
                    "op": "rpc_step",
                    "params": {
                        "endpoint": "/single_mode/check_event",
                        "payload": { "event_id": eid, "choice_number": (idx + 1) as i64 }
                    }
                }));
            }
        }
    }
    let profile_key = crate::sweepy::nn_ev::resolve_profile_key(
        &cfg.nn_model_profile,
        card_id,
        mode_parent,
    );
    let (eff_target_stats, eff_target_goddess, eff_prefer_red, _) =
        crate::sweepy::nn_ev::effective_nn_goals(profile_key, mode_parent, cfg);

    // Special case: Grand Masters "A Change of Pace with the Goddesses" (830137003)
    // Choice #1 = +1 Red (+SP), Choice #2 = +1 Blue (+Spd), Choice #3 = +1 Yellow (+Sta)
    if scen_id == 5 && sid == 830137003 && choice_count >= 3 {
        if let Some(pyr) = parse_gm_pyramid(state) {
            if pyr.bottom_count < 8 && pyr.active_goddess.is_none() {
                let cols = ["Red", "Blue", "Yellow"];
                let mut best_slot = 1i64;
                let mut best_score = f64::NEG_INFINITY;
                // On slots 6-8 (`bottom_count >= 5`), if Slot 1 != Slot 5, ONLY Slot 1 and Slot 5
                // can win the apex.
                let locked_pair = if pyr.bottom_count >= 5 {
                    match (&pyr.slot1, &pyr.slot5) {
                        (Some(s1), Some(s5)) if s1 != s5 => Some((s1.as_str(), s5.as_str())),
                        _ => None,
                    }
                } else {
                    None
                };
                for (i, col) in cols.iter().enumerate() {
                    let sc = if let Some((s1, s5)) = locked_pair {
                        let parity = mixed_crystal_parity_bonus(col, &pyr);
                        if *col != s1 && *col != s5 {
                            // 3rd color cannot win the apex on slots 6-8 (and since s1 != s5,
                            // at least one of {s1, s5} also earns the +3 crystal parity bonus!).
                            -40.0 + parity
                        } else {
                            let rem = (8 - pyr.bottom_count) as i64; // slots remaining including this one
                            let c1 = match s1 { "Red" => pyr.counts[0], "Blue" => pyr.counts[1], _ => pyr.counts[2] } as i64;
                            let c5 = match s5 { "Red" => pyr.counts[0], "Blue" => pyr.counts[1], _ => pyr.counts[2] } as i64;
                            let c1_next = c1 + i64::from(*col == s1);
                            let c5_next = c5 + i64::from(*col == s5);
                            // Exact 50/50 coin-flip tiebreak (`mechanics.rs:481`) — never assume left wins ties!
                            let p_s1 = exact_s1_win_prob(c1_next - c5_next, rem - 1);
                            let v1 = goddess_color_priority(
                                s1,
                                &pyr,
                                turn,
                                eff_target_goddess,
                                eff_prefer_red,
                            );
                            let v5 = goddess_color_priority(
                                s5,
                                &pyr,
                                turn,
                                eff_target_goddess,
                                eff_prefer_red,
                            );
                            let e_apex = 2.0 * (p_s1 * v1 + (1.0 - p_s1) * v5);
                            // Slight preference for unambiguous majority over a 50/50 tie when the
                            // race is still contested and preferences are otherwise equal.
                            let race_still_open = c1 <= c5 + rem && c5 <= c1 + rem;
                            let maj_bonus = if race_still_open
                                && ((*col == s1 && c1_next > c5_next)
                                    || (*col == s5 && c5_next > c1_next))
                            {
                                1.5
                            } else {
                                0.0
                            };
                            10.0 + e_apex + maj_bonus + parity
                        }
                    } else {
                        let sh = ShardInfo {
                            color: (*col).to_string(),
                            stat: String::new(),
                            double: false,
                        };
                        shard_ev(
                            Some(&sh),
                            Some(&pyr),
                            turn,
                            eff_target_goddess,
                            eff_prefer_red,
                        )
                    };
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
        let targets = eff_target_stats;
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
            if mode_parent && cfg.parent_config.target_skills.contains(&sk) {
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
        let targets = eff_target_stats;
        let eval_arr = chara
            .and_then(|c| c.get("evaluation_info_array"))
            .and_then(|v| v.as_array());
        let unbonded_ratio = match eval_arr {
            Some(a) if !a.is_empty() => {
                let unb = a
                    .iter()
                    .filter(|r| {
                        let tid = j_i64(r.get("target_id")).max(j_i64(r.get("training_partner_id")));
                        let ev = j_i64(r.get("evaluation"));
                        (1..=6).contains(&tid) && ev < 80
                    })
                    .count();
                (unb as f64 / 6.0).clamp(0.0, 1.0)
            }
            _ => if turn <= 30 { 0.5 } else { 0.0 },
        };
        let bond_phase = (((36 - turn).max(0) as f64) / 35.0) * unbonded_ratio;
        let red_ready = scen_id == 5
            && parse_gm_pyramid(state)
                .and_then(|p| p.ready_burst)
                .as_deref()
                == Some("Red");
        let en_mult = if red_ready && vital >= 45 {
            // Imminent Red Wisdom (+50 EN) will top off energy -> prefer stat gain over tiny EN!
            0.35
        } else if vital * 100 >= max_vital * 75 {
            // Already healthy (>=75% HP) -> let Stat +5 beat small EN +5 on Extra Training
            0.65
        } else if vital * 100 >= max_vital * 65 {
            // Comfortable HP (65–74%): avoid over-hoarding tiny EN gains over stats/bonds,
            // especially in early career while supports are still building bonds.
            if bond_phase >= 0.20 { 0.58 } else { 0.85 }
        } else {
            1.30
        };

        let has_bad_cond = !extract_bad_conditions(state).is_empty();
        for (idx, ch) in meta.choices.iter().take(choice_count).enumerate() {
            let mut sc = 0.0f64;
            // Target skill match: only hunt `parent_config.target_skills` in Parent Farmer mode so
            // Parent target skills never pollute Ace (`scoremaxxer`) event choices.
            // Unrequested hints are a tiny tie-breaker (+0.5) so Stat Gain & Energy Gain always win.
            for &sk_id in &ch.skill_ids {
                if mode_parent && cfg.parent_config.target_skills.contains(&sk_id) {
                    sc += 80.0;
                } else {
                    sc += 0.5;
                }
            }
            let sum_low = ch.summary.to_ascii_lowercase();
            if sum_low.contains("ends chain") || sum_low.contains("end chain") {
                // Usually keep chains alive unless energy is desperate
                sc -= 18.0;
            }
            let is_rng_choice = sum_low.contains("rng:") || sum_low.contains("rng (");
            // Parse compact summary tokens like "EN +15, SPD +10 · Bond +5, Mood +1, SP +20 · Debuff risk"
            let mut token_ev = 0.0f64;
            let mut debuff_pen = 0.0f64;
            // Score the primary branch and separately penalize any `| Fail: ...` debuff/mood tail
            let mut pipe_parts = ch.summary.split('|');
            let primary_part = pipe_parts.next().unwrap_or(&ch.summary);
            let fail_tail: String = pipe_parts.collect::<Vec<_>>().join(" ").to_ascii_lowercase();
            if !fail_tail.is_empty() {
                if fail_tail.contains("practice poor")
                    || fail_tail.contains("night owl")
                    || fail_tail.contains("slow metabolism")
                    || fail_tail.contains("slacker")
                    || fail_tail.contains("migraine")
                    || fail_tail.contains("skin outbreak")
                    || fail_tail.contains("debuff")
                {
                    debuff_pen -= 28.0;
                }
                if fail_tail.contains("mood -2") {
                    debuff_pen -= 12.0;
                } else if fail_tail.contains("mood -1") {
                    debuff_pen -= 6.0;
                }
            }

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
                if tl.contains("debuff risk") {
                    debuff_pen -= 35.0;
                } else if tl.contains("full en") {
                    let gain = (max_vital - vital).max(0);
                    token_ev += en_mult * energy_delta_ev(vital, max_vital, gain, turn, red_ready);
                } else if let Some(rest) = tl.strip_prefix("maxen ").or_else(|| tl.strip_prefix("max en ")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * (((78 - turn).max(0) as f64) * 0.03 + 0.45);
                    }
                } else if let Some(rest) = tl.strip_prefix("en ").or_else(|| tl.strip_prefix("energy ")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += en_mult * energy_delta_ev(vital, max_vital, n.round() as i64, turn, red_ready);
                    }
                } else if let Some(rest) = tl.strip_prefix("mood ") {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        if n > 0.0 {
                            let need = ((5 - mood).max(0) as f64).min(n);
                            token_ev += need * 38.0;
                        } else {
                            token_ev += n * 45.0;
                        }
                    }
                } else if let Some(rest) = tl.strip_prefix("bond ") {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * (0.5 + 2.4 * bond_phase);
                    }
                } else if let Some(rest) = tl.strip_prefix("sp ").or_else(|| tl.strip_prefix("skill pt")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * 0.72;
                    }
                } else if let Some(rest) = tl.strip_prefix("spd ").or_else(|| tl.strip_prefix("speed ")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * stat_weight(0, cur[0], targets[0], caps[0], turn);
                    }
                } else if let Some(rest) = tl.strip_prefix("sta ").or_else(|| tl.strip_prefix("stamina ")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * stat_weight(1, cur[1], targets[1], caps[1], turn);
                    }
                } else if let Some(rest) = tl.strip_prefix("pow ").or_else(|| tl.strip_prefix("power ")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * stat_weight(2, cur[2], targets[2], caps[2], turn);
                    }
                } else if let Some(rest) = tl.strip_prefix("gut ").or_else(|| tl.strip_prefix("guts ")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * stat_weight(3, cur[3], targets[3], caps[3], turn);
                    }
                } else if let Some(rest) = tl.strip_prefix("wit ").or_else(|| tl.strip_prefix("wiz ")) {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        token_ev += n * stat_weight(4, cur[4], targets[4], caps[4], turn);
                    }
                } else if let Some(rest) = tl.strip_prefix("stat ") {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        let avg_w: f64 = (0..5)
                            .map(|i| stat_weight(i, cur[i], targets[i], caps[i], turn))
                            .sum::<f64>()
                            / 5.0;
                        token_ev += n * avg_w;
                    }
                } else if let Some(rest) = tl
                    .strip_prefix("all stats")
                    .or_else(|| tl.strip_prefix("all "))
                {
                    if let Some(n) = extract_leading_signed_avg(rest) {
                        for i in 0..5 {
                            token_ev += n * stat_weight(i, cur[i], targets[i], caps[i], turn);
                        }
                    }
                } else if tl == "heal" || tl.starts_with("heal ") || tl.contains("cure debuff") {
                    if has_bad_cond {
                        token_ev += 65.0;
                    }
                } else if tl.contains("hot topic") {
                    token_ev += 15.0 * bond_phase.max(0.15);
                } else if tl.contains("practice poor")
                    || tl.contains("night owl")
                    || tl.contains("slow metabolism")
                    || tl.contains("slacker")
                    || tl.contains("migraine")
                {
                    debuff_pen -= 55.0;
                } else if tl.contains("practice perfect") {
                    let rem_frac = ((78 - turn).max(1) as f64 / 78.0).clamp(0.0, 1.0);
                    token_ev += 45.0 * rem_frac;
                } else if tl.contains("charming") || tl.contains("fast learner") {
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

/// Parse a leading signed number or slash-separated range (`"+10"`, `"-5"`, `"+5/+10"`, `"+10/30"`).
/// Strictly requires the trimmed remainder to begin with `'+'` or `'-'` (ignoring optional `'~'`),
/// preventing false hits on skill names like `"Stamina to Spare +2"` or `"Speed Eater +3"`.
fn extract_leading_signed_avg(rest: &str) -> Option<f64> {
    let s = rest.trim_start().trim_start_matches('~').trim_start();
    let bytes = s.as_bytes();
    if bytes.is_empty() || (bytes[0] != b'+' && bytes[0] != b'-') {
        return None;
    }
    let mut i = 0usize;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    let mut last_sign = 1.0f64;
    loop {
        if i >= bytes.len() {
            break;
        }
        let mut sign = last_sign;
        if bytes[i] == b'+' {
            sign = 1.0;
            i += 1;
        } else if bytes[i] == b'-' {
            sign = -1.0;
            i += 1;
        } else if count == 0 {
            return None;
        }
        let dstart = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == dstart {
            break;
        }
        let mag = s[dstart..i].parse::<f64>().ok()?;
        sum += sign * mag;
        count += 1;
        last_sign = sign;
        if i < bytes.len() && bytes[i] == b'/' {
            i += 1;
        } else {
            break;
        }
    }
    if count > 0 {
        Some(sum / count as f64)
    } else {
        None
    }
}

/// Pick the best Pal Outing `select_id` for Progenitors & Guides:
/// - `9041` (Godolphin Barb Date #2) when a bad condition is active (100% cures debuffs!)
/// - `0` otherwise so autoplay picks incomplete Goddesses 1-3 first, then Progenitors & Guides 4-5.
fn pal_outing_select_id(state: &J) -> i64 {
    if !extract_bad_conditions(state).is_empty() {
        9041
    } else {
        0
    }
}

/// Main entry point: compute an instant (`0 ms`) local decision for ANY career state!
pub fn decide(state: &J, scen_id: i64, turn: i64, cfg: &SweepyConfig) -> LocalDecision {
    let chara = state.get("chara_info");
    let playing_state = j_i64(chara.and_then(|c| c.get("playing_state")));
    let run_style = best_running_style(state);

    // 1) Career complete / T78 Confirm complete (`playing_state == 5` with no active event) / Factor select / Minigame
    let has_unchecked_event = state
        .get("unchecked_event_array")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if state
        .get("single_mode_finish_common")
        .map(|v| v.is_object())
        .unwrap_or(false)
        || (playing_state == 5 && turn >= 78 && !has_unchecked_event)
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

    // 7) Parent Farmer mode: ALWAYS honor user's scheduled race (never skip for a training rainbow!)
    if cfg.mode == "parent_farmer" && scen_id == 5 {
        if let Ok(Some(sched_pid)) = crate::sweepy::scheduled_race_for_turn(state, turn, cfg) {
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
            // Only normal facility IDs (101/105/102/103/106); never overwrite with Summer 601..605!
            let idx = match cid {
                101 => Some(0),
                105 => Some(1),
                102 => Some(2),
                103 => Some(3),
                106 => Some(4),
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
        let races = gemini::available_voluntary_races_for_mode(state, turn, cfg.mode == "parent_farmer");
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
                            } else if !bad_conds.is_empty() {
                                // Blue cures Practice Poor / all bad conditions + boosts training!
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

        // 4) Aptitude Guard: C-aptitude Long (5) on Long race (3200m / pid=4 Tenno Sho Spring) -> MUST skip in Scoremaxxer!
        cfg.parent_config.race_schedule.insert("56".into(), 4);
        let mut st_long = mk_home_state(56, 80, 5, json!([]));
        st_long["chara_info"]["proper_ground_turf"] = json!(7);
        st_long["chara_info"]["proper_distance_long"] = json!(5); // C aptitude!
        assert!(crate::sweepy::scheduled_race_for_turn(&st_long, 56, &cfg).is_err());

        // 5) Parent Farmer allows Dirt D (4) and Turf/Dist C (5), while still blocking Dirt E (3)!
        cfg.mode = "parent_farmer".into();
        assert_eq!(crate::sweepy::scheduled_race_for_turn(&st_long, 56, &cfg).unwrap(), Some(4));

        // February Stakes (pid=1, T52, Dirt 1600m) with Dirt D (4) + Mile A (7) -> ALLOWED; Dirt E (3) -> BLOCKED!
        cfg.parent_config.race_schedule.insert("52".into(), 1);
        let mut st_dirt = mk_home_state(52, 80, 5, json!([]));
        st_dirt["chara_info"]["proper_ground_turf"] = json!(7);
        st_dirt["chara_info"]["proper_ground_dirt"] = json!(4); // Dirt D
        st_dirt["chara_info"]["proper_distance_mile"] = json!(7);
        st_dirt["chara_info"]["fans"] = json!(50000);
        assert_eq!(crate::sweepy::scheduled_race_for_turn(&st_dirt, 52, &cfg).unwrap(), Some(1));
        assert!(
            gemini::available_voluntary_races_for_mode(&st_dirt, 52, true)
                .iter()
                .any(|r| r.ground.eq_ignore_ascii_case("Dirt")),
            "Auto voluntary races must include Dirt G1s at Dirt D (4)"
        );
        st_dirt["chara_info"]["proper_ground_dirt"] = json!(3); // Dirt E -> blocked
        assert!(crate::sweepy::scheduled_race_for_turn(&st_dirt, 52, &cfg).is_err());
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

    #[test]
    fn event_choices_prioritize_stats_and_energy_unless_skill_requested() {
        let mk_ev = |turn: i64, vital: i64, mood: i64, sid: i64, n_choices: usize| {
            let choices: Vec<J> = (1..=n_choices).map(|i| json!({"select_index": i})).collect();
            json!({
                "chara_info": {
                    "turn": turn, "scenario_id": 5, "vital": vital, "max_vital": 104, "motivation": mood,
                    "speed": 600, "stamina": 500, "power": 500, "guts": 350, "wiz": 400,
                    "max_speed": 1600, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                    "support_card_array": [
                        {"support_card_id": 30028}, {"support_card_id": 30078}, {"support_card_id": 30016},
                        {"support_card_id": 30134}, {"support_card_id": 30137}, {"support_card_id": 30127}
                    ],
                    "evaluation_info_array": [], "chara_effect_id_array": []
                },
                "unchecked_event_array": [{
                    "event_id": 20000,
                    "story_id": sid,
                    "event_contents_info": { "choice_array": choices }
                }]
            })
        };

        let mut cfg = SweepyConfig::default();
        cfg.parent_config.target_skills.clear();

        // 1) Ancestors 809041002: Choice #1 (Sprint Corners ○ +1, Bond +5) vs Choice #2 (EN +10, SPD +10)
        // Must pick Choice #2 (stats + energy) even at high energy!
        let d1 = decide(&mk_ev(18, 85, 5, 809041002, 2), 5, 18, &cfg);
        assert_eq!(d1.decision["params"]["payload"]["choice_number"], json!(2));

        // 2) Ramonu 830134001: Choice #1 (Mood +1, EN +15, SPD +5) vs Choice #2 (2 dead hints + SP +30 + Bond +5)
        let d2 = decide(&mk_ev(27, 60, 5, 830134001, 3), 5, 27, &cfg);
        assert_eq!(d2.decision["params"]["payload"]["choice_number"], json!(1));

        // 3) New Year's Shrine Visit 501067102: #1 EN +30, #2 All +5, #3 SP +35
        // At 51 EN -> pick #1 (EN +30); at 98 EN -> pick #2 (All +5 stats), never #3 (SP +35)!
        let d3_low = decide(&mk_ev(49, 51, 5, 501067102, 3), 5, 49, &cfg);
        assert_eq!(d3_low.decision["params"]["payload"]["choice_number"], json!(1));
        let d3_hi = decide(&mk_ev(49, 98, 5, 501067102, 3), 5, 49, &cfg);
        assert_eq!(d3_hi.decision["params"]["payload"]["choice_number"], json!(2));

        // 4) Modernizing Traditions 501067801: #1 POW +20 vs #2 Spring Runner ○ +2 (skill 200172)
        // Default -> #1 (POW +20); in scoremaxxer mode parent_config.target_skills MUST NOT leak;
        // in parent_farmer mode requesting 200172 -> #2!
        let d4_default = decide(&mk_ev(9, 70, 5, 501067801, 2), 5, 9, &cfg);
        assert_eq!(d4_default.decision["params"]["payload"]["choice_number"], json!(1));
        cfg.parent_config.target_skills.push(200172);
        let d4_ace_isolated = decide(&mk_ev(9, 70, 5, 501067801, 2), 5, 9, &cfg);
        assert_eq!(
            d4_ace_isolated.decision["params"]["payload"]["choice_number"],
            json!(1),
            "scoremaxxer mode must ignore parent_config.target_skills"
        );
        cfg.mode = "parent_farmer".into();
        let d4_hunt = decide(&mk_ev(9, 70, 5, 501067801, 2), 5, 9, &cfg);
        assert_eq!(d4_hunt.decision["params"]["payload"]["choice_number"], json!(2));
        cfg.mode = "scoremaxxer".into();

        // 5) Run #102 lessons: Extra Training (501067715) takes #1 Stat +5 at >=75% HP (79/104)
        //    and takes #2 EN +5 when low HP (45/104); catalog resolves 400005430 & 501067101!
        cfg.parent_config.target_skills.clear();
        let d5_hi = decide(&mk_ev(70, 79, 5, 501067715, 2), 5, 70, &cfg);
        assert_eq!(d5_hi.decision["params"]["payload"]["choice_number"], json!(1));
        let d5_lo = decide(&mk_ev(40, 45, 5, 501067715, 2), 5, 40, &cfg);
        assert_eq!(d5_lo.decision["params"]["payload"]["choice_number"], json!(2));

        // New Year's Resolutions (501067101): #2 EN +20 when low HP (55), #1 STA +15 when high HP (95)
        let d6_lo = decide(&mk_ev(25, 55, 5, 501067101, 3), 5, 25, &cfg);
        assert_eq!(d6_lo.decision["params"]["payload"]["choice_number"], json!(2));
        let d6_hi = decide(&mk_ev(25, 95, 5, 501067101, 3), 5, 25, &cfg);
        assert_eq!(d6_hi.decision["params"]["payload"]["choice_number"], json!(1));

        // 400005430 ("Those Who Ran Before" short replay ID) aliases cleanly to 400005105!
        assert!(catalog().lookup_event_for_story(400_005_430, &[]).is_some());
        assert_ne!(catalog().story_name(400_005_430), "Event #400005430");
        // Universal events 709, 710, 713, 714 resolve cleanly for any trainee
        for sfx in [709i64, 710, 713, 714] {
            assert!(
                catalog().lookup_event_for_story(501_067_000 + sfx, &[]).is_some(),
                "Universal event suffix {sfx} must resolve"
            );
        }
    }

    #[test]
    fn event_parser_handles_ranges_rejects_skill_names_and_handles_change_of_pace_and_pal_cure() {
        // 1) Strict leading sign rejects skill names like "Stamina to Spare +2" / "Speed Eater +3"
        assert_eq!(extract_leading_signed_avg("to Spare +2"), None);
        assert_eq!(extract_leading_signed_avg("Eater +3"), None);
        assert_eq!(extract_leading_signed_avg("Star +1"), None);
        assert_eq!(extract_leading_signed_avg("+10"), Some(10.0));
        assert_eq!(extract_leading_signed_avg("-5"), Some(-5.0));
        assert_eq!(extract_leading_signed_avg("+5/+10"), Some(7.5));
        assert_eq!(extract_leading_signed_avg("+10/+30"), Some(20.0));
        assert_eq!(extract_leading_signed_avg("~+15"), Some(15.0));

        // 2) `pal_outing_select_id` emits 9041 (Godolphin Barb debuff cure) iff bad condition active
        let st_sick = json!({"chara_info": {"chara_effect_id_array": [1]}});
        let st_ok = json!({"chara_info": {"chara_effect_id_array": [8]}});
        assert_eq!(pal_outing_select_id(&st_sick), 9041);
        assert_eq!(pal_outing_select_id(&st_ok), 0);

        // 3) 830137003 ("A Change of Pace") on slot 6 with Slot1=Red & Slot5=Blue MUST NEVER pick Yellow
        let st_cop = json!({
            "chara_info": {
                "turn": 30, "scenario_id": 5, "vital": 70, "max_vital": 100, "motivation": 5,
                "speed": 500, "stamina": 400, "power": 400, "guts": 300, "wiz": 350,
                "max_speed": 1500, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                "support_card_array": [], "evaluation_info_array": [], "chara_effect_id_array": []
            },
            "venus_data_set": {
                "venus_chara_info_array": [
                    {"chara_id": 9040, "venus_level": 2},
                    {"chara_id": 9041, "venus_level": 2},
                    {"chara_id": 9042, "venus_level": 0}
                ],
                "venus_spirit_active_effect_info_array": [],
                "spirit_info_array": [
                    {"spirit_num": 1, "spirit_id": 1},  // Red
                    {"spirit_num": 2, "spirit_id": 10}, // Blue
                    {"spirit_num": 3, "spirit_id": 1},  // Red
                    {"spirit_num": 4, "spirit_id": 10}, // Blue
                    {"spirit_num": 5, "spirit_id": 10}  // Blue (slot5 != slot1!)
                ]
            },
            "unchecked_event_array": [{
                "event_id": 9001,
                "story_id": 830137003,
                "event_contents_info": {
                    "choice_array": [{"select_index": 1}, {"select_index": 2}, {"select_index": 3}]
                }
            }]
        });
        let cfg = SweepyConfig::default();
        let d_cop = decide(&st_cop, 5, 30, &cfg);
        let picked = d_cop.decision["params"]["payload"]["choice_number"].as_i64().unwrap_or(0);
        assert!(
            picked == 1 || picked == 2,
            "Slot 6 with Slot1=Red & Slot5=Blue must pick Red (1) or Blue (2), never Yellow (3); got {picked}"
        );
    }

    #[test]
    fn gm_pyramid_50_50_tiebreak_and_mixed_color_crystal_parity() {
        // 1) Exact 50/50 coin-flip symmetry on ties (`mechanics.rs:481`)
        assert!((exact_s1_win_prob(0, 0) - 0.5).abs() < 1e-9);
        assert!((exact_s1_win_prob(0, 1) - 0.5).abs() < 1e-9);
        assert!((exact_s1_win_prob(0, 2) - 0.5).abs() < 1e-9);
        assert!((exact_s1_win_prob(1, 0) - 1.0).abs() < 1e-9);
        assert!((exact_s1_win_prob(-1, 0) - 0.0).abs() < 1e-9);

        let mk_cop = |turn: i64, lvls: [i64; 3], spirits: J| {
            json!({
                "chara_info": {
                    "turn": turn, "scenario_id": 5, "vital": 70, "max_vital": 100, "motivation": 5,
                    "speed": 500, "stamina": 400, "power": 400, "guts": 300, "wiz": 350,
                    "max_speed": 1500, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                    "support_card_array": [], "evaluation_info_array": [], "chara_effect_id_array": []
                },
                "venus_data_set": {
                    "venus_chara_info_array": [
                        {"chara_id": 9040, "venus_level": lvls[0]},
                        {"chara_id": 9041, "venus_level": lvls[1]},
                        {"chara_id": 9042, "venus_level": lvls[2]}
                    ],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": spirits
                },
                "unchecked_event_array": [{
                    "event_id": 9001,
                    "story_id": 830137003,
                    "event_contents_info": {
                        "choice_array": [{"select_index": 1}, {"select_index": 2}, {"select_index": 3}]
                    }
                }]
            })
        };

        let mut cfg = SweepyConfig::default();
        cfg.strategy_coach.blueprint.target_goddess_levels = [4, 4, 3];
        cfg.strategy_coach.blueprint.prefer_red_anchors = false;

        // 2) Slot 8 tiebreak (`bottom_count == 7`, rem == 1):
        //    Slot1=Red (c1=3), Slot5=Blue (c5=2), Slot7=Yellow.
        //    Red is already at target (Lv4) while Blue is lagging (Lv1).
        //    Picking Blue (2) ties 3-3 for a real 50/50 coin flip -> MUST pick Blue (2),
        //    never falsely penalized as dead under bogus "left wins ties"!
        let st_tie = mk_cop(
            30,
            [4, 1, 2],
            json!([
                {"spirit_num": 1, "spirit_id": 1},  // Red
                {"spirit_num": 2, "spirit_id": 10}, // Blue
                {"spirit_num": 3, "spirit_id": 1},  // Red
                {"spirit_num": 4, "spirit_id": 17}, // Yellow
                {"spirit_num": 5, "spirit_id": 10}, // Blue
                {"spirit_num": 6, "spirit_id": 1},  // Red
                {"spirit_num": 7, "spirit_id": 17}  // Yellow
            ]),
        );
        let d_tie = decide(&st_tie, 5, 30, &cfg);
        assert_eq!(
            d_tie.decision["params"]["payload"]["choice_number"],
            json!(2),
            "Slot 8 trailing 2-3 for lagging Blue must pick Blue (2) for 50/50 tiebreak"
        );

        // 3) +3 mixed-color pair crystal parity on Slot 2 (`bottom_count == 1`, Slot1=Red):
        //    Even in Red window (T45), picking Blue/Yellow (!= Red) earns a +3 pair crystal instead of +2!
        cfg.strategy_coach.blueprint.prefer_red_anchors = true;
        let st_slot2 = mk_cop(
            45,
            [1, 1, 1],
            json!([{"spirit_num": 1, "spirit_id": 1}]),
        );
        let d_slot2 = decide(&st_slot2, 5, 45, &cfg);
        let p2 = d_slot2.decision["params"]["payload"]["choice_number"].as_i64().unwrap_or(0);
        assert!(
            p2 == 2 || p2 == 3,
            "Slot 2 after Slot1=Red must avoid Red for +3 mixed-color pair crystal; got {p2}"
        );

        // 4) +3 mixed-color quad crystal parity on Slot 3 (`bottom_count == 2`, Slot1=Red, Slot2=Blue):
        //    Must avoid Slot1 (Red) to set up a +3 left quad crystal!
        let st_slot3 = mk_cop(
            45,
            [1, 1, 1],
            json!([
                {"spirit_num": 1, "spirit_id": 1},
                {"spirit_num": 2, "spirit_id": 10}
            ]),
        );
        let d_slot3 = decide(&st_slot3, 5, 45, &cfg);
        let p3 = d_slot3.decision["params"]["payload"]["choice_number"].as_i64().unwrap_or(0);
        assert!(
            p3 == 2 || p3 == 3,
            "Slot 3 with Slot1=Red must avoid Red for +3 mixed-color quad crystal; got {p3}"
        );

        // 5) Locked apex on Slot 6 (`Slot1 == Slot5 == Red`):
        //    Apex is 100% locked to Red, so Slot 6 must avoid Red to earn +3 pair crystal!
        let st_locked = mk_cop(
            45,
            [1, 3, 3],
            json!([
                {"spirit_num": 1, "spirit_id": 1},
                {"spirit_num": 2, "spirit_id": 10},
                {"spirit_num": 3, "spirit_id": 10},
                {"spirit_num": 4, "spirit_id": 17},
                {"spirit_num": 5, "spirit_id": 1}
            ]),
        );
        let d_locked = decide(&st_locked, 5, 45, &cfg);
        let p6 = d_locked.decision["params"]["payload"]["choice_number"].as_i64().unwrap_or(0);
        assert!(
            p6 == 2 || p6 == 3,
            "Slot 6 with locked Slot1=Slot5=Red must avoid Red for +3 pair crystal; got {p6}"
        );
    }

    #[test]
    fn t49_shrine_sp_weight_and_practice_perfect_decay_and_early_extra_training() {
        let mut cfg = SweepyConfig::default();

        // 1) SP weight (0.72) on T49 New Year's Shrine Visit (501067102):
        //    Verify +35 SP (25.2) beats +20 EN (20.28) and +30 EN (24.44) at 67/104 HP,
        //    while at low HP (35/104) +20 EN (41.6) & +30 EN (55.25) still decisively win!
        let sp35 = 35.0 * 0.72;
        let en20_hi = 1.30 * energy_delta_ev(67, 104, 20, 49, false);
        let en20_lo = 1.30 * energy_delta_ev(35, 104, 20, 49, false);
        assert!(sp35 > en20_hi, "+35 SP ({sp35}) must beat +20 EN ({en20_hi}) at 67/104 HP");
        assert!(en20_lo > sp35, "+20 EN ({en20_lo}) must beat +35 SP ({sp35}) at 35/104 HP");

        let mk_shrine = |vital: i64, stats: [i64; 5]| {
            json!({
                "chara_info": {
                    "turn": 49, "scenario_id": 5, "vital": vital, "max_vital": 104, "motivation": 5,
                    "speed": stats[0], "stamina": stats[1], "power": stats[2], "guts": stats[3], "wiz": stats[4],
                    "max_speed": 1500, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                    "support_card_array": [], "evaluation_info_array": [], "chara_effect_id_array": []
                },
                "unchecked_event_array": [{
                    "event_id": 20102,
                    "story_id": 501067102,
                    "event_contents_info": {
                        "choice_array": [{"select_index": 1}, {"select_index": 2}, {"select_index": 3}]
                    }
                }]
            })
        };
        // Parent / near-target stats on T49 at 67/104 HP -> Choice #3 (+35 SP) beats #1 (+30 EN) and #2 (All +5)
        let mut p_cfg = SweepyConfig::default();
        p_cfg.mode = "parent_farmer".into();
        let d_sp = decide(&mk_shrine(67, [1150, 800, 1150, 650, 950]), 5, 49, &p_cfg);
        assert_eq!(
            d_sp.decision["params"]["payload"]["choice_number"],
            json!(3),
            "T49 Shrine at 67/104 HP with near-target stats must pick #3 (+35 SP) over EN"
        );
        // Same state at low HP (35/104) -> Choice #1 (EN) must win decisively!
        let d_en = decide(&mk_shrine(35, [1150, 800, 1150, 650, 950]), 5, 49, &p_cfg);
        assert_eq!(
            d_en.decision["params"]["payload"]["choice_number"],
            json!(1),
            "T49 Shrine at 35/104 HP must pick #1 (EN) over +35 SP"
        );

        // 2) Practice Perfect turn-decay: 501067524 ("Follow Those You Admire":
        //    #1 Deep Breaths +1 · GUT +15, #2 EN +10, WIT +10, #3 POW +10, Practice Perfect ○)
        let mk_pp = |turn: i64, vital: i64, stats: [i64; 5]| {
            json!({
                "chara_info": {
                    "turn": turn, "scenario_id": 5, "vital": vital, "max_vital": 104, "motivation": 5,
                    "speed": stats[0], "stamina": stats[1], "power": stats[2], "guts": stats[3], "wiz": stats[4],
                    "max_speed": 1500, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                    "support_card_array": [], "evaluation_info_array": [], "chara_effect_id_array": []
                },
                "unchecked_event_array": [{
                    "event_id": 20524,
                    "story_id": 501067524,
                    "event_contents_info": {
                        "choice_array": [{"select_index": 1}, {"select_index": 2}, {"select_index": 3}]
                    }
                }]
            })
        };
        // T15 (early Y1): Practice Perfect (~36.3 EV) + POW +10 beats EN +10, WIT +10 -> #3
        let d_pp_early = decide(&mk_pp(15, 70, [350, 300, 300, 200, 250]), 5, 15, &cfg);
        assert_eq!(
            d_pp_early.decision["params"]["payload"]["choice_number"],
            json!(3),
            "T15 Practice Perfect should win early career"
        );
        // T69 (9 turns left): Practice Perfect (~5.2 EV) must NOT beat +10 EN + 10 WIT -> #2
        let d_pp_late = decide(&mk_pp(69, 65, [1200, 800, 1050, 550, 900]), 5, 69, &cfg);
        assert_eq!(
            d_pp_late.decision["params"]["payload"]["choice_number"],
            json!(2),
            "T69 Practice Perfect (9 turns left) must lose to #2 (+10 EN, +10 WIT)"
        );

        // 3) Early Y1 Extra Training (501067715) with comfortable HP (70/104 = 67.3%) and unbonded supports
        //    must pick #1 (EN -5, Stat +5) instead of hoarding +5 EN!
        let st_extra_y1 = json!({
            "chara_info": {
                "turn": 12, "scenario_id": 5, "vital": 70, "max_vital": 104, "motivation": 5,
                "speed": 300, "stamina": 250, "power": 250, "guts": 180, "wiz": 220,
                "max_speed": 1500, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                "support_card_array": [],
                "evaluation_info_array": [
                    {"target_id": 1, "evaluation": 35},
                    {"target_id": 2, "evaluation": 40},
                    {"target_id": 3, "evaluation": 45},
                    {"target_id": 4, "evaluation": 50},
                    {"target_id": 5, "evaluation": 55}
                ],
                "chara_effect_id_array": []
            },
            "unchecked_event_array": [{
                "event_id": 20715,
                "story_id": 501067715,
                "event_contents_info": {
                    "choice_array": [{"select_index": 1}, {"select_index": 2}]
                }
            }]
        });
        cfg.mode = "scoremaxxer".into();
        let d_extra_y1 = decide(&st_extra_y1, 5, 12, &cfg);
        assert_eq!(
            d_extra_y1.decision["params"]["payload"]["choice_number"],
            json!(1),
            "Early Y1 Extra Training at 70/104 HP with unbonded supports must pick #1 (Stat +5)"
        );
    }

    #[test]
    fn parent_event_locks_override_local_event_scorer() {
        let mut cfg = SweepyConfig::default();
        cfg.mode = "parent_farmer".into();
        // Ines Fujin "One Too Many Toughness Bars!" (501031524): lock 0-based index 2 -> Option #3 (Dodging Danger)
        cfg.parent_config.event_locks.insert("501031524".into(), 2);
        let st = json!({
            "chara_info": {
                "card_id": 103102,
                "turn": 20,
                "vital": 40,
                "max_vital": 100,
                "motivation": 4,
                "speed": 300, "stamina": 250, "power": 250, "guts": 200, "wiz": 200,
                "max_speed": 1400, "max_stamina": 1200, "max_power": 1200, "max_guts": 1200, "max_wiz": 1200,
                "support_card_array": [],
                "evaluation_info_array": [],
                "chara_effect_id_array": []
            },
            "unchecked_event_array": [{
                "event_id": 20524,
                "story_id": 501031524,
                "event_contents_info": {
                    "choice_array": [{"select_index": 1}, {"select_index": 2}, {"select_index": 3}]
                }
            }]
        });
        let dec = decide(&st, 5, 20, &cfg);
        assert_eq!(
            dec.decision["params"]["payload"]["choice_number"],
            json!(3),
            "Pinned event_lock 501031524 -> idx 2 must pick Option #3 (Dodging Danger)"
        );
    }
}
