//! Live Grand Masters `UmaAi`-style Root Monte Carlo Search (`gm_sim::search` + `gm_sim::nn_eval`).
//!
//! Reconstructs an exact `gm_sim::env::GmEnv` snapshot directly from Trackside's live decrypted
//! game JSON packet (stats, caps, facility levels, support deck specialties & bonds, pyramid slots
//! & 14-node slate bonuses, exact live board previews/rainbows/hints/shards, and passive Goddess
//! execution multipliers), then runs parallel PUCT Monte Carlo rollouts using cached `GmevNet`
//! weights with zero hardcoded turn rules.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use gm_sim::env::{halved_over_1200, GmEnv};
use gm_sim::mechanics::{
    CareerPreset, Color, FacilityBoard, Pyramid, Shard, SupportCard, DARLEY_ENERGY_RED,
    GODDESS_TR_EFF, MAX_TURNS, SATONO_106702_DECK,
};
use gm_sim::nn_eval::GmevNet;
use gm_sim::search::{SearchOutput, SearchParams, UmaSearch};
use serde_json::Value as J;

use crate::sweepy::gemini::{self, is_summer_turn};
use crate::sweepy::nn_ev::{
    self, candidate_weight_paths, card_hint_value, count_g1_wins, extract_growth_rates_pct,
    j_i64_opt, support_card_specialty,
};
use crate::sweepy::{j_i64, SweepyConfig};

const ANCESTORS_SUPPORT_CARD_ID: i64 = 30137;

// ── Cached `GmevNet` Loader (auto-reloads when `(path, mtime)` changes) ──────

struct CachedNetEntry {
    path: PathBuf,
    mtime: Option<SystemTime>,
    net: Arc<GmevNet>,
}

fn net_cache() -> &'static Mutex<HashMap<String, CachedNetEntry>> {
    static CACHE: OnceLock<Mutex<HashMap<String, CachedNetEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn reload_nets() {
    if let Ok(mut map) = net_cache().lock() {
        map.clear();
    }
}

pub fn load_cached_net(key: &str) -> Option<Arc<GmevNet>> {
    for path in candidate_weight_paths(key) {
        if !path.is_file() {
            continue;
        }
        let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
        if let Ok(map) = net_cache().lock() {
            if let Some(entry) = map.get(key) {
                if entry.path == path && entry.mtime == mtime {
                    return Some(Arc::clone(&entry.net));
                }
            }
        }
        match GmevNet::load(&path) {
            Ok(net) => {
                crate::tools::log(&format!(
                    "[sweepy-mcts] Loaded '{key}' from {} (GMEV v{}, H={}, B={}, dist={})",
                    path.display(),
                    net.version,
                    net.hidden_dim,
                    net.num_blocks,
                    net.distributional_value
                ));
                let arc = Arc::new(net);
                if let Ok(mut map) = net_cache().lock() {
                    map.insert(
                        key.to_string(),
                        CachedNetEntry {
                            path,
                            mtime,
                            net: Arc::clone(&arc),
                        },
                    );
                }
                return Some(arc);
            }
            Err(e) => {
                crate::tools::log(&format!(
                    "[sweepy-mcts] Failed loading '{}': {e}",
                    path.display()
                ));
            }
        }
    }
    None
}

pub fn resolve_cached_net(profile_key: &str) -> Option<Arc<GmevNet>> {
    if let Some(net) = load_cached_net(profile_key) {
        return Some(net);
    }
    let fallback = if profile_key == "satono_cm24" {
        "generalist"
    } else {
        "satono_cm24"
    };
    load_cached_net(fallback)
}

// ── Live Packet Helpers ──────────────────────────────────────────────────────

fn command_info_array<'a>(state: &'a J) -> Option<&'a Vec<J>> {
    state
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
        })
        .or_else(|| state.get("command_info_array").and_then(|v| v.as_array()))
}

fn spirit_id_to_color(sid: i64) -> Color {
    match sid {
        9040 | 1..=8 => Color::Red,
        9041 | 9..=16 => Color::Blue,
        9042 | 17..=24 => Color::Yellow,
        _ => Color::None,
    }
}

fn spirit_id_to_stat_type(sid: i64) -> Option<u8> {
    if (1..=24).contains(&sid) {
        let s = ((sid - 1) % 8) as u8;
        if s < 6 {
            return Some(s);
        }
    }
    None
}

fn satono_card_template(sc_id: i64) -> Option<SupportCard> {
    match sc_id {
        30028 => Some(SATONO_106702_DECK[0]), // Kitasan Black (SPD)
        30078 => Some(SATONO_106702_DECK[1]), // Matikanefukukitaru (SPD)
        30016 => Some(SATONO_106702_DECK[2]), // Super Creek (STA)
        30127 => Some(SATONO_106702_DECK[3]), // Special Week (STA)
        30134 => Some(SATONO_106702_DECK[4]), // Mejiro Ramonu (WIT)
        _ => None,
    }
}

/// Invert Umamusume's >1200 preview stat-gain halving so adding slate flat bonuses + multiplying
/// by `(1 + sum(GODDESS_TR_EFF))` and re-applying `halved_over_1200` never double-halves >1200 gains.
#[inline]
fn unhalve_preview_gain(cur: i32, preview_gain: i32) -> i32 {
    if preview_gain <= 0 {
        return 0;
    }
    if cur >= 1200 {
        preview_gain * 2
    } else if cur + preview_gain > 1200 {
        let below = 1200 - cur;
        let above_halved = preview_gain - below;
        below + above_halved * 2
    } else {
        preview_gain
    }
}

fn parse_live_pyramid_and_shards(state: &J) -> (Pyramid, BTreeMap<i64, Shard>) {
    let mut pyr = Pyramid::default();
    let mut cmd_shards: BTreeMap<i64, Shard> = BTreeMap::new();

    let Some(venus) = state.get("venus_data_set").and_then(|v| v.as_object()) else {
        return (pyr, cmd_shards);
    };

    if let Some(arr) = venus.get("venus_chara_info_array").and_then(|v| v.as_array()) {
        for row in arr {
            let gid = j_i64(row.get("chara_id"));
            let lvl = j_i64(row.get("venus_level")).clamp(0, 5) as i32;
            match gid {
                9040 => pyr.goddess_levels[0] = lvl,
                9041 => pyr.goddess_levels[1] = lvl,
                9042 => pyr.goddess_levels[2] = lvl,
                _ => {}
            }
        }
    }

    let mut active_goddess = Color::None;
    if let Some(arr) = venus
        .get("venus_spirit_active_effect_info_array")
        .and_then(|v| v.as_array())
    {
        for eff in arr {
            let gid = j_i64(eff.get("chara_id").or_else(|| eff.get("spirit_id")));
            let c = spirit_id_to_color(gid);
            if c != Color::None {
                active_goddess = c;
                break;
            }
        }
    }

    let mut raw_slots: BTreeMap<i64, (Color, u8)> = BTreeMap::new();
    let mut apex_color = Color::None;
    if let Some(arr) = venus.get("spirit_info_array").and_then(|v| v.as_array()) {
        for sp in arr {
            let snum = j_i64(sp.get("spirit_num"));
            let sid = j_i64(sp.get("spirit_id"));
            let col = spirit_id_to_color(sid);
            if col != Color::None {
                if (1..=8).contains(&snum) {
                    let st = spirit_id_to_stat_type(sid).unwrap_or(5);
                    raw_slots.insert(snum, (col, st));
                } else if snum == 15 {
                    apex_color = col;
                }
            }
        }
    }

    let mut raw_pyr = Pyramid {
        goddess_levels: pyr.goddess_levels,
        ..Pyramid::default()
    };
    let mut counts = [0usize; 3];
    for (&snum, &(col, st)) in &raw_slots {
        let idx = (snum - 1) as usize;
        if idx < 8 {
            raw_pyr.slots[idx] = col;
            raw_pyr.slot_types[idx] = st;
        }
        if let Some(ci) = col.idx() {
            counts[ci] += 1;
        }
    }
    raw_pyr.bottom_count = raw_slots.len().min(8) as u8;
    let raw_frag_bonus = raw_pyr.current_frag_bonuses();

    if active_goddess != Color::None {
        // Match `gm_sim::Pyramid::pop_burst()`: active burst preserves 14-node bonuses in
        // `popped_frag_bonus` and clears the live bottom slate to 0/8.
        pyr.active_goddess = active_goddess;
        pyr.ready_burst = Color::None;
        pyr.bottom_count = 0;
        pyr.slots = [Color::None; 8];
        pyr.slot_types = [5; 8];
        pyr.popped_frag_bonus = raw_frag_bonus;
    } else if apex_color != Color::None || raw_pyr.bottom_count >= 8 {
        pyr.active_goddess = Color::None;
        pyr.slots = raw_pyr.slots;
        pyr.slot_types = raw_pyr.slot_types;
        pyr.bottom_count = raw_pyr.bottom_count;
        pyr.ready_burst = if apex_color != Color::None {
            apex_color
        } else {
            let s1 = raw_pyr.slots[0];
            let s5 = raw_pyr.slots[4];
            if s1 == s5 {
                s1
            } else {
                let c1 = s1.idx().map(|i| counts[i]).unwrap_or(0);
                let c5 = s5.idx().map(|i| counts[i]).unwrap_or(0);
                if c1 >= c5 { s1 } else { s5 }
            }
        };
        pyr.popped_frag_bonus = [0; 6];
    } else {
        pyr.active_goddess = Color::None;
        pyr.ready_burst = Color::None;
        pyr.slots = raw_pyr.slots;
        pyr.slot_types = raw_pyr.slot_types;
        pyr.bottom_count = raw_pyr.bottom_count;
        pyr.popped_frag_bonus = [0; 6];
    }

    for val in venus.values() {
        let Some(arr) = val.as_array() else { continue };
        for row in arr {
            let Some(obj) = row.as_object() else { continue };
            let (Some(cid_v), Some(sid_v)) = (obj.get("command_id"), obj.get("spirit_id")) else {
                continue;
            };
            let cid = j_i64(Some(cid_v));
            let sid = j_i64(Some(sid_v));
            let col = spirit_id_to_color(sid);
            if col != Color::None {
                let is_double = j_i64(obj.get("is_boost")) > 0
                    || j_i64(obj.get("boost_flag")) > 0
                    || j_i64(obj.get("spirit_num")) >= 2;
                cmd_shards.insert(
                    cid,
                    Shard {
                        color: col as u8,
                        stat_type: spirit_id_to_stat_type(sid).unwrap_or(5),
                        is_double,
                    },
                );
            }
        }
    }

    (pyr, cmd_shards)
}

// ── Live `GmEnv` Reconstruction ──────────────────────────────────────────────

/// Reconstruct an exact `gm_sim::env::GmEnv` from a live Trackside Grand Masters JSON packet.
///
/// Every observable career state field, support card bond/specialty, pyramid slot & 14-node
/// fragment bonus, and current-turn facility board preview/actual-gain/shard is populated
/// directly from the live packet so root search rollouts start from the exact in-game state.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_live_gm_env(
    state: &J,
    turn: i64,
    target_stats: [i64; 5],
    target_goddess: [i64; 3],
    prefer_red_anchors: bool,
    mode_parent_farmer: bool,
    is_scheduled_race: bool,
    seed: u64,
) -> GmEnv {
    let chara = state.get("chara_info");
    let card_id = j_i64(chara.and_then(|c| c.get("card_id")));
    let preset = if card_id == 106702 && !mode_parent_farmer {
        CareerPreset::SatonoDiamondCm24
    } else {
        CareerPreset::Generalist
    };

    let mut env = GmEnv::new_with_preset(seed, mode_parent_farmer, preset);
    env.preset = preset;
    env.mode_parent = mode_parent_farmer;

    // 1. Core career state
    let turn_i64 = if turn > 0 {
        turn
    } else {
        j_i64(chara.and_then(|c| c.get("turn"))).max(1)
    };
    let is_summer = is_summer_turn(turn_i64);
    env.turn = (turn_i64 as i32).clamp(1, MAX_TURNS);
    env.vital = j_i64(chara.and_then(|c| c.get("vital"))).max(0) as i32;
    env.max_vital = j_i64(chara.and_then(|c| c.get("max_vital"))).max(100) as i32;
    env.mood = j_i64_opt(chara.and_then(|c| c.get("motivation")))
        .unwrap_or(3)
        .clamp(1, 5) as i32;
    env.skill_points = j_i64(chara.and_then(|c| c.get("skill_point"))).max(0) as i32;
    env.fans = j_i64(chara.and_then(|c| c.get("fans"))).max(1) as i32;
    env.consecutive_races = gemini::consecutive_races_before(state, turn_i64) as i32;
    env.g1_wins = count_g1_wins(state) as i32;
    env.fan_gate_failed = false;

    // 2. Bad conditions (exact `chara_effect_id_array` IDs matching `gemini::extract_bad_conditions`)
    env.practice_poor = false;
    env.skin_outbreak = false;
    env.night_owl = false;
    env.other_bad_cond = false;
    if let Some(arr) = chara
        .and_then(|c| c.get("chara_effect_id_array"))
        .and_then(|v| v.as_array())
    {
        for x in arr {
            match j_i64(Some(x)) {
                1 => env.night_owl = true,
                3 => env.skin_outbreak = true,
                6 => env.practice_poor = true,
                2 | 4 | 5 | 12 => env.other_bad_cond = true,
                _ => {}
            }
        }
    }

    // 3. Support cards & live bond evaluations
    let mut eval_by_partner: BTreeMap<i64, i64> = BTreeMap::new();
    let mut card_id_by_partner: BTreeMap<i64, i64> = BTreeMap::new();
    let mut deck_partner_ids: BTreeSet<i64> = BTreeSet::new();
    let mut anc_pos: Option<i64> = None;

    if let Some(arr) = chara
        .and_then(|c| c.get("support_card_array"))
        .and_then(|v| v.as_array())
    {
        for (idx, row) in arr.iter().enumerate() {
            let pos = j_i64(row.get("position"));
            let eff_pos = if pos > 0 { pos } else { (idx + 1) as i64 };
            let sc_id = j_i64(row.get("support_card_id"));
            if sc_id == ANCESTORS_SUPPORT_CARD_ID {
                anc_pos = Some(eff_pos);
            }
            if (1..=6).contains(&eff_pos) {
                deck_partner_ids.insert(eff_pos);
                if sc_id > 0 {
                    card_id_by_partner.insert(eff_pos, sc_id);
                }
            }
        }
    }
    if let Some(arr) = chara
        .and_then(|c| c.get("evaluation_info_array"))
        .and_then(|v| v.as_array())
    {
        for row in arr {
            let pid = j_i64(row.get("target_id")).max(j_i64(row.get("training_partner_id")));
            if pid > 0 {
                eval_by_partner.insert(pid, j_i64(row.get("evaluation")));
                if (1..=6).contains(&pid) {
                    deck_partner_ids.insert(pid);
                }
            }
        }
    }

    // 4. Ancestors (30137 Progenitors & Guides)
    let anc = gemini::detect_ancestors_state(state);
    if anc_pos.is_none() {
        anc_pos = anc.partner_pos;
    }
    env.anc_bond = anc_pos
        .and_then(|p| eval_by_partner.get(&p).copied())
        .unwrap_or(20)
        .clamp(0, 100) as i32;
    env.anc_unlocked = anc.outing_unlocked;
    env.anc_passion_turns = if anc.passion_active { 2 } else { 0 };
    env.anc_dates_remaining = anc.dates_remaining.unwrap_or(0).clamp(0, 5) as i32;

    // 5. Stats, caps, facility levels & points, growth rates
    let cur_stats = gemini::current_stats_arr(state);
    let caps = gemini::max_stats_arr(state);
    for i in 0..5 {
        env.stats[i] = cur_stats[i] as i32;
        env.caps[i] = caps[i].max(cur_stats[i]) as i32;
    }

    let mut fac_levels = [1i32; 5];
    if let Some(arr) = chara
        .and_then(|c| c.get("training_level_info_array"))
        .and_then(|v| v.as_array())
    {
        for row in arr {
            let cid = j_i64(row.get("command_id"));
            let lv = (j_i64(row.get("level")).clamp(1, 5)) as i32;
            // Only normal facility IDs (101/105/102/103/106); ignore Summer 601..605!
            match cid {
                101 => fac_levels[0] = lv,
                105 => fac_levels[1] = lv,
                102 => fac_levels[2] = lv,
                103 => fac_levels[3] = lv,
                106 => fac_levels[4] = lv,
                _ => {}
            }
        }
    }
    for f in 0..5 {
        env.fac_level[f] = fac_levels[f].clamp(1, 5);
        env.fac_points[f] = (env.fac_level[f] - 1).max(0) * 12 + 4;
    }

    let growth_pct = extract_growth_rates_pct(chara);
    for i in 0..5 {
        env.growth_rates[i] = growth_pct[i].round() as i32;
    }

    // 6. Goal conditioning
    for i in 0..5 {
        env.target_stats[i] = target_stats[i] as i32;
    }
    for g in 0..3 {
        env.target_goddess[g] = target_goddess[g] as i32;
    }
    env.prefer_red_anchors = prefer_red_anchors;

    // 7. Deck[0..5]: start from preset deck, overwrite each non-Ancestors stat card's
    //    specialty (via `support_card_specialty`), hint value, and exact live bond in slot order!
    if preset == CareerPreset::SatonoDiamondCm24 {
        env.deck = SATONO_106702_DECK;
    }
    let mut non_anc_pids: Vec<i64> = deck_partner_ids
        .iter()
        .copied()
        .filter(|&pid| anc_pos != Some(pid))
        .collect();
    // Ensure minimal fixtures without full `support_card_array` still map partner IDs 1..=6 -> 0..5
    for pid in 1..=6i64 {
        if non_anc_pids.len() >= 5 {
            break;
        }
        if anc_pos != Some(pid) && !non_anc_pids.contains(&pid) {
            non_anc_pids.push(pid);
        }
    }
    non_anc_pids.sort_unstable();
    non_anc_pids.truncate(5);

    let mut partner_to_deck_idx: BTreeMap<i64, usize> = BTreeMap::new();
    for (idx, &pid) in non_anc_pids.iter().enumerate() {
        partner_to_deck_idx.insert(pid, idx);
        let sc_id = card_id_by_partner.get(&pid).copied().unwrap_or(0);
        if let Some(tpl) = satono_card_template(sc_id) {
            env.deck[idx] = tpl;
        } else if sc_id > 0 {
            if let Some(spec) = support_card_specialty(sc_id) {
                env.deck[idx].specialty = spec;
            }
            env.deck[idx].hint_value = card_hint_value(sc_id);
        }
        if let Some(&bond) = eval_by_partner.get(&pid) {
            env.deck[idx].bond = bond.clamp(0, 100) as i32;
        } else if !eval_by_partner.is_empty() && deck_partner_ids.contains(&pid) {
            env.deck[idx].bond = 0;
        }
    }

    // 8. Grand Masters Pyramid & per-command shards
    let (pyramid, cmd_shards) = parse_live_pyramid_and_shards(state);
    env.pyramid = pyramid;

    // 9. Exact current-turn `board[0..5]` & non-training shards
    let yellow_active = env.pyramid.active_goddess == Color::Yellow;
    let red_lv = env.pyramid.goddess_levels[0].clamp(0, 5) as usize;
    let blue_lv = env.pyramid.goddess_levels[1].clamp(0, 5) as usize;
    let yellow_lv = env.pyramid.goddess_levels[2].clamp(0, 5) as usize;
    let goddess_tr_eff_mult = 1.0
        + GODDESS_TR_EFF[red_lv]
        + GODDESS_TR_EFF[blue_lv]
        + GODDESS_TR_EFF[yellow_lv];
    let darley_en_red = DARLEY_ENERGY_RED[red_lv];
    let frag_mult = if env.pyramid.active_goddess == Color::Blue {
        2.0f32
    } else {
        1.0f32
    };
    let cat = crate::sweepy::catalog::catalog();

    env.board = [FacilityBoard::default(); 5];
    let mut fac_present = [false; 5];
    let mut any_fac_row = false;
    let mut all_fac_disabled = true;

    if let Some(cmd_arr) = command_info_array(state) {
        for cmd in cmd_arr {
            let cid = j_i64(cmd.get("command_id"));
            let (f, is_sum_cmd) = match cid {
                101 => (0usize, false),
                105 => (1, false),
                102 => (2, false),
                103 => (3, false),
                106 => (4, false),
                601 => (0, true),
                602 => (1, true),
                603 => (2, true),
                604 => (3, true),
                605 => (4, true),
                _ => continue,
            };
            if fac_present[f] && is_sum_cmd != is_summer {
                continue;
            }
            fac_present[f] = true;
            any_fac_row = true;

            let enabled = cmd
                .get("is_enable")
                .and_then(|v| j_i64_opt(Some(v)))
                .map(|v| v != 0)
                .unwrap_or(true);
            if enabled {
                all_fac_disabled = false;
            }

            let mut gains = [0i32; 5];
            let mut sp_gain = 0i32;
            let mut energy_delta = 0i32;
            if let Some(arr) = cmd.get("params_inc_dec_info_array").and_then(|v| v.as_array()) {
                for item in arr {
                    let t = j_i64(item.get("target_type"));
                    let v = j_i64(item.get("value")) as i32;
                    match t {
                        1..=5 => gains[(t - 1) as usize] += v,
                        30 => sp_gain += v,
                        10 => energy_delta += v,
                        _ => {}
                    }
                }
            }

            let support_partners: Vec<i64> = cmd
                .get("training_partner_array")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .map(|x| j_i64(Some(x)))
                        .filter(|&p| (1..=6).contains(&p))
                        .collect()
                })
                .unwrap_or_default();

            let mut partner_mask = 0u8;
            let mut unbonded = 0u8;
            let mut known_non_anc_rainbows = 0u8;
            let mut unknown_bonded_non_anc = 0u8;
            let mut has_ancestors = false;

            for &pid in &support_partners {
                if anc_pos == Some(pid) {
                    has_ancestors = true;
                    if !env.anc_unlocked {
                        unbonded += 1;
                    }
                } else {
                    if let Some(&deck_idx) = partner_to_deck_idx.get(&pid) {
                        partner_mask |= 1u8 << deck_idx;
                    }
                    let b = eval_by_partner.get(&pid).copied().unwrap_or(0);
                    if b < 80 {
                        unbonded += 1;
                    }
                    if yellow_active {
                        known_non_anc_rainbows += 1;
                    } else if b >= 80 {
                        let sc_id = card_id_by_partner.get(&pid).copied().unwrap_or(0);
                        if sc_id > 0 {
                            if let Some(spec) = support_card_specialty(sc_id) {
                                if spec == f {
                                    known_non_anc_rainbows += 1;
                                }
                            } else if !cat.parent_supports.contains_key(&sc_id) {
                                unknown_bonded_non_anc += 1;
                            }
                        } else {
                            unknown_bonded_non_anc += 1;
                        }
                    }
                }
            }

            let anc_rainbow = u8::from(has_ancestors && (yellow_active || env.anc_passion_turns > 0));
            let fallback_unknown_rainbows = if !yellow_active
                && unknown_bonded_non_anc > 0
                && env.stats[f] < 1200
            {
                let primary_gain = gains[f];
                let thresh = if f == 4 { 15 } else { 22 };
                if primary_gain >= thresh {
                    let est_total = (primary_gain / thresh) as u8;
                    est_total
                        .saturating_sub(known_non_anc_rainbows + anc_rainbow)
                        .min(unknown_bonded_non_anc)
                } else {
                    0
                }
            } else {
                0
            };
            let rainbow_count = known_non_anc_rainbows + fallback_unknown_rainbows + anc_rainbow;

            let mut hint_mask = 0u8;
            if let Some(arr) = cmd.get("tips_event_partner_array").and_then(|v| v.as_array()) {
                for x in arr {
                    let pid = j_i64(Some(x));
                    if (1..=6).contains(&pid) && anc_pos != Some(pid) {
                        if let Some(&deck_idx) = partner_to_deck_idx.get(&pid) {
                            hint_mask |= 1u8 << deck_idx;
                        }
                    }
                }
            }

            // Compute exact `actual_gains`, `actual_sp_gain`, `actual_energy_delta` matching
            // `gm_sim::env::GmEnv::recompute_board_numbers` (env.rs:608-655).
            let mut actual_gains = [0i32; 5];
            for s in 0..5 {
                if gains[s] > 0 {
                    let raw_preview = unhalve_preview_gain(env.stats[s], gains[s]);
                    let frag_flat = env.pyramid.stat_fragment_bonus(s) as f32 * frag_mult;
                    let actual_raw = (((raw_preview as f32) + frag_flat) * goddess_tr_eff_mult)
                        .floor() as i32;
                    actual_gains[s] =
                        halved_over_1200(env.stats[s], actual_raw.clamp(0, 150), env.caps[s]);
                }
            }

            let sp_frag = env.pyramid.sp_fragment_bonus() as f32 * frag_mult;
            let actual_sp_gain = if sp_gain > 0 {
                (((sp_gain as f32) + sp_frag) * goddess_tr_eff_mult)
                    .floor()
                    .clamp(1.0, 100.0) as i32
            } else {
                0
            };

            let actual_energy_delta = if f == 4 || energy_delta >= 0 {
                energy_delta
            } else {
                let actual_cost = ((-energy_delta) as f32) * (1.0 - darley_en_red);
                -(actual_cost.floor() as i32).max(1)
            };

            env.board[f] = FacilityBoard {
                gains,
                sp_gain,
                actual_gains,
                actual_sp_gain,
                energy_delta,
                actual_energy_delta,
                fail_pct: j_i64(cmd.get("failure_rate")).clamp(0, 99) as i32,
                partners_count: support_partners.len() as u8,
                unbonded_partners: unbonded,
                has_ancestors,
                rainbow_count,
                partner_mask,
                hint_mask,
                shard: cmd_shards.get(&cid).copied().unwrap_or_default(),
            };
        }
    }

    env.rest_shard = if is_summer {
        cmd_shards
            .get(&304)
            .or_else(|| cmd_shards.get(&901))
            .copied()
            .unwrap_or_default()
    } else {
        cmd_shards.get(&701).copied().unwrap_or_default()
    };
    env.outing_shard = if is_summer {
        Shard::default()
    } else {
        cmd_shards
            .get(&390)
            .or_else(|| cmd_shards.get(&301))
            .or_else(|| cmd_shards.get(&302))
            .or_else(|| cmd_shards.get(&303))
            .copied()
            .unwrap_or_default()
    };
    env.race_shard = cmd_shards.get(&401).copied().unwrap_or_default();
    env.wit_double_roll = env.board[4].shard.is_double;

    // 10. Mandatory race schedule & fan gates:
    //     Keep exact Satono schedule when `card_id == 106702`, or Generalist's schedule otherwise,
    //     and ALWAYS overwrite `mandatory_races[turn]` & `scheduled_races[turn]` from the live board!
    let is_mandatory_race = (any_fac_row && all_fac_disabled)
        || (!any_fac_row && j_i64(chara.and_then(|c| c.get("race_program_id"))) > 0);
    if card_id == 106702 {
        env.mandatory_races = [false; 79];
        for &t in &[12usize, 31, 34, 44, 48, 54, 56, 67, 68, 72, 78] {
            env.mandatory_races[t] = true;
        }
        env.fan_gates = [0i32; 79];
        env.fan_gates[31] = 4_500;
        env.fan_gates[34] = 6_000;
        env.fan_gates[44] = 7_500;
        env.fan_gates[48] = 25_000;
        env.fan_gates[54] = 20_000;
        env.fan_gates[56] = 20_000;
        env.fan_gates[68] = 20_000;
        env.fan_gates[72] = 25_000;
    } else {
        env.mandatory_races[12] = true;
        env.mandatory_races[78] = true;
    }
    env.mandatory_races[env.turn as usize] = is_mandatory_race;
    env.scheduled_races[env.turn as usize] = is_scheduled_race;

    env
}

// ── Live Root Monte Carlo Search Entry Point ─────────────────────────────────

#[inline]
fn deterministic_state_seed(env: &GmEnv, card_id: i64) -> u64 {
    let mut h: u64 = 0x517C_C1B7_2722_0A95;
    let mix = |acc: &mut u64, v: u64| {
        *acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(v ^ (*acc >> 31));
    };
    mix(&mut h, card_id as u64);
    mix(&mut h, env.turn as u64);
    mix(&mut h, env.vital as u64);
    mix(&mut h, env.mood as u64);
    mix(&mut h, env.skill_points as u64);
    mix(&mut h, env.fans as u64);
    for &s in &env.stats {
        mix(&mut h, s as u64);
    }
    for &g in &env.pyramid.goddess_levels {
        mix(&mut h, g as u64);
    }
    mix(&mut h, env.pyramid.bottom_count as u64);
    mix(&mut h, env.pyramid.ready_burst as u64);
    mix(&mut h, env.pyramid.active_goddess as u64);
    for fb in &env.board {
        mix(&mut h, fb.partner_mask as u64);
        mix(&mut h, fb.gains[0] as u64);
        mix(&mut h, fb.shard.color as u64);
    }
    h
}

/// Run `UmaAi`-style Root Monte Carlo Search on a live Grand Masters state packet.
/// Returns `None` only if no `GMEV` weights file can be loaded from disk.
#[allow(clippy::too_many_arguments)]
pub fn run_live_search(
    state: &J,
    turn: i64,
    target_stats: [i64; 5],
    target_goddess: [i64; 3],
    prefer_red_anchors: bool,
    mode_parent_farmer: bool,
    is_scheduled_race: bool,
    cfg: &SweepyConfig,
) -> Option<SearchOutput> {
    let chara = state.get("chara_info");
    let card_id = j_i64(chara.and_then(|c| c.get("card_id")));
    let want_key = nn_ev::resolve_profile_key(&cfg.nn_model_profile, card_id, mode_parent_farmer);
    let net = resolve_cached_net(want_key)?;

    let init_seed = (card_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (turn.max(1) as u64);
    let live_env = reconstruct_live_gm_env(
        state,
        turn,
        target_stats,
        target_goddess,
        prefer_red_anchors,
        mode_parent_farmer,
        is_scheduled_race,
        init_seed,
    );
    let search_seed = deterministic_state_seed(&live_env, card_id);

    let rollouts = cfg.search_rollouts.max(32);
    let params = SearchParams {
        search_group_size: 32,
        search_single_max: (rollouts / 2).max(64),
        search_total_max: rollouts,
        cpuct: 1.0,
        max_depth: cfg.search_depth.max(1),
        max_radical_factor: if mode_parent_farmer {
            0.0
        } else {
            cfg.radical_factor.max(0.0)
        },
        num_threads: cfg.search_threads.max(1),
        rollout_temp: 0.0,
    };

    Some(UmaSearch::run_search(&live_env, &net, &params, search_seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gm_sim::mechanics::{ACT_RACE, ACT_WISDOM, OBS_DIM};
    use gm_sim::obs::write_obs;
    use serde_json::json;

    #[test]
    fn test_reconstruct_live_gm_env_obs_parity() {
        // Rich realistic Classic/Senior Satono Diamond live packet:
        // - >1200 Speed (1340), mixed facility levels + Summer 601..605 trap
        // - Full 6-card deck (5 stat cards + 30137 Progenitors with Passion active)
        // - 3 bottom shards (Red SPD, Blue STA, Red POW) -> 14-node bonuses & odd slot parity
        // - Visible `!` hints, rainbows, per-command shards (including 2x), Practice Poor
        let st = json!({
            "chara_info": {
                "card_id": 106702,
                "turn": 58,
                "scenario_id": 5,
                "playing_state": 1,
                "vital": 64,
                "max_vital": 104,
                "motivation": 4,
                "fans": 135_000,
                "skill_point": 1120,
                "speed": 1340,
                "stamina": 980,
                "power": 940,
                "guts": 680,
                "wiz": 890,
                "max_speed": 1500,
                "max_stamina": 1400,
                "max_power": 1550,
                "max_guts": 1320,
                "max_wiz": 1300,
                "support_card_array": [
                    {"position": 1, "support_card_id": 30028}, // Kitasan SPD
                    {"position": 2, "support_card_id": 30078}, // Fukukitaru SPD
                    {"position": 3, "support_card_id": 30016}, // Super Creek STA
                    {"position": 4, "support_card_id": 30127}, // Special Week STA
                    {"position": 5, "support_card_id": 30134}, // Ramonu WIT
                    {"position": 6, "support_card_id": 30137}  // Progenitors Group
                ],
                "evaluation_info_array": [
                    {"target_id": 1, "evaluation": 100},
                    {"target_id": 2, "evaluation": 90},
                    {"target_id": 3, "evaluation": 85},
                    {"target_id": 4, "evaluation": 75},
                    {"target_id": 5, "evaluation": 95},
                    {"target_id": 6, "evaluation": 80, "is_outing": 1, "story_step": 3}
                ],
                "training_level_info_array": [
                    {"command_id": 101, "level": 4},
                    {"command_id": 105, "level": 3},
                    {"command_id": 102, "level": 2},
                    {"command_id": 103, "level": 1},
                    {"command_id": 106, "level": 5},
                    {"command_id": 601, "level": 5},
                    {"command_id": 602, "level": 5},
                    {"command_id": 603, "level": 5},
                    {"command_id": 604, "level": 5},
                    {"command_id": 605, "level": 5}
                ],
                "chara_effect_id_array": [6, 102] // Practice Poor + Ancestors Passion
            },
            "home_info": {
                "command_info_array": [
                    {
                        "command_id": 101, "is_enable": 1, "failure_rate": 2,
                        "training_partner_array": [1, 2, 6],
                        "tips_event_partner_array": [1],
                        "params_inc_dec_info_array": [
                            {"target_type": 1, "value": 24},
                            {"target_type": 3, "value": 16},
                            {"target_type": 30, "value": 12},
                            {"target_type": 10, "value": -23}
                        ]
                    },
                    {
                        "command_id": 105, "is_enable": 1, "failure_rate": 2,
                        "training_partner_array": [3, 4],
                        "tips_event_partner_array": [],
                        "params_inc_dec_info_array": [
                            {"target_type": 2, "value": 34},
                            {"target_type": 4, "value": 14},
                            {"target_type": 30, "value": 10},
                            {"target_type": 10, "value": -22}
                        ]
                    },
                    {
                        "command_id": 102, "is_enable": 1, "failure_rate": 2,
                        "training_partner_array": [],
                        "tips_event_partner_array": [],
                        "params_inc_dec_info_array": [
                            {"target_type": 2, "value": 4},
                            {"target_type": 3, "value": 10},
                            {"target_type": 30, "value": 5},
                            {"target_type": 10, "value": -21}
                        ]
                    },
                    {
                        "command_id": 103, "is_enable": 1, "failure_rate": 2,
                        "training_partner_array": [],
                        "tips_event_partner_array": [],
                        "params_inc_dec_info_array": [
                            {"target_type": 1, "value": 1},
                            {"target_type": 3, "value": 3},
                            {"target_type": 4, "value": 9},
                            {"target_type": 30, "value": 5},
                            {"target_type": 10, "value": -20}
                        ]
                    },
                    {
                        "command_id": 106, "is_enable": 1, "failure_rate": 0,
                        "training_partner_array": [5],
                        "tips_event_partner_array": [5],
                        "params_inc_dec_info_array": [
                            {"target_type": 1, "value": 4},
                            {"target_type": 5, "value": 28},
                            {"target_type": 30, "value": 11},
                            {"target_type": 10, "value": 10}
                        ]
                    },
                    {"command_id": 701, "is_enable": 1},
                    {"command_id": 301, "is_enable": 1},
                    {"command_id": 390, "is_enable": 1},
                    {"command_id": 801, "is_enable": 1},
                    {"command_id": 401, "is_enable": 1}
                ]
            },
            "venus_data_set": {
                "venus_chara_info_array": [
                    {"chara_id": 9040, "venus_level": 2},
                    {"chara_id": 9041, "venus_level": 3},
                    {"chara_id": 9042, "venus_level": 2}
                ],
                "venus_spirit_active_effect_info_array": [],
                "spirit_info_array": [
                    {"spirit_num": 1, "spirit_id": 1},  // Red SPD
                    {"spirit_num": 2, "spirit_id": 10}, // Blue STA
                    {"spirit_num": 3, "spirit_id": 3}   // Red POW
                ],
                "venus_spirit_command_info_array": [
                    {"command_id": 101, "spirit_id": 1, "is_boost": 1},  // Red SPD 2x
                    {"command_id": 105, "spirit_id": 10, "is_boost": 1}, // Blue STA 2x
                    {"command_id": 102, "spirit_id": 19, "is_boost": 0}, // Yellow POW
                    {"command_id": 103, "spirit_id": 4, "is_boost": 0},  // Red GUT
                    {"command_id": 106, "spirit_id": 13, "is_boost": 1}, // Blue WIT 2x
                    {"command_id": 701, "spirit_id": 22, "is_boost": 0}, // Yellow SP
                    {"command_id": 390, "spirit_id": 6, "is_boost": 0},  // Red SP
                    {"command_id": 401, "spirit_id": 11, "is_boost": 0}  // Blue POW
                ]
            },
            "race_history": [
                {"turn": 31, "program_id": 1071, "result_rank": 1},
                {"turn": 34, "program_id": 1072, "result_rank": 1},
                {"turn": 48, "program_id": 2802, "result_rank": 1}
            ]
        });

        let target_stats = [1500, 1200, 1200, 900, 1180];
        let target_goddess = [5, 4, 3];
        let env = reconstruct_live_gm_env(
            &st,
            58,
            target_stats,
            target_goddess,
            true,
            false,
            false,
            12345,
        );

        let sim_mask = env.action_mask();
        let mut sim_obs = [0.0f32; OBS_DIM];
        write_obs(&env, &sim_mask, &mut sim_obs);

        let best_vol_grade = env.best_vol_race_grade();
        let (live_obs, live_mask) = nn_ev::extract_obs_and_mask(
            &st,
            58,
            target_stats,
            target_goddess,
            true,
            false,
            false,
            best_vol_grade,
        );

        // Verify action mask parity across all 11 actions
        for a in 0..11 {
            assert_eq!(
                sim_mask[a] == 1,
                live_mask[a],
                "Action mask mismatch at action {a}: sim={} vs live={}",
                sim_mask[a],
                live_mask[a]
            );
        }

        // Verify ALL 240 observation features match within 1e-5!
        for i in 0..OBS_DIM {
            assert!(
                (sim_obs[i] - live_obs[i]).abs() < 1e-5,
                "Obs mismatch at index {i}: sim={} vs live={}",
                sim_obs[i],
                live_obs[i]
            );
        }

        // Verify actual post-click execution gains properly unhalve >1200 preview & apply slate + Goddess TrEff!
        // SPD preview = 24 at cur=1340 -> raw_preview=48; slate SPD = +1 (slot1) + +3 (pair0 Red+Blue) = +4;
        // Goddess levels [2,3,2] -> 1 + 0.08 + 0.11 + 0.08 = 1.27 -> floor((48 + 4) * 1.27) = 66 -> halved >1200 = 33!
        assert_eq!(env.board[0].gains[0], 24);
        assert_eq!(env.board[0].actual_gains[0], 33);
        // Passive Darley Red Lv2 (15% EnRed): preview -23 -> actual -floor(23 * 0.85) = -19!
        assert_eq!(env.board[0].energy_delta, -23);
        assert_eq!(env.board[0].actual_energy_delta, -19);
    }

    #[test]
    fn test_live_mcts_t72_red_ready_pops_wisdom_without_hardcoding() {
        let mut cfg = SweepyConfig::default();
        cfg.search_enabled = true;
        cfg.search_rollouts = 512;
        cfg.search_depth = 14;
        cfg.search_threads = 8;
        cfg.radical_factor = 2.5;

        // Live-format T72 packet: 106702 NY Satono Diamond, Senior Late Dec Arima Kinen mandatory race,
        // 0p disabled training board, ready Red Wisdom burst (8/8 bottom shards + apex 9040)!
        let mut chara = json!({
            "card_id": 106702,
            "turn": 72,
            "scenario_id": 5,
            "playing_state": 1,
            "vital": 48,
            "max_vital": 104,
            "motivation": 4,
            "fans": 220_000,
            "skill_point": 1820,
            "speed": 1360,
            "stamina": 1120,
            "power": 1080,
            "guts": 820,
            "wiz": 1040,
            "max_speed": 1500,
            "max_stamina": 1400,
            "max_power": 1550,
            "max_guts": 1320,
            "max_wiz": 1300
        });
        chara["proper_ground_turf"] = json!(7);
        chara["proper_ground_dirt"] = json!(1);
        chara["proper_distance_short"] = json!(1);
        chara["proper_distance_mile"] = json!(5);
        chara["proper_distance_middle"] = json!(7);
        chara["proper_distance_long"] = json!(7);
        chara["proper_running_style_nige"] = json!(2);
        chara["proper_running_style_senko"] = json!(7);
        chara["proper_running_style_sashi"] = json!(7);
        chara["proper_running_style_oikomi"] = json!(4);
        chara["race_program_id"] = json!(1118);
        chara["support_card_array"] = json!([
            {"position": 1, "support_card_id": 30028},
            {"position": 2, "support_card_id": 30078},
            {"position": 3, "support_card_id": 30016},
            {"position": 4, "support_card_id": 30127},
            {"position": 5, "support_card_id": 30134},
            {"position": 6, "support_card_id": 30137}
        ]);
        chara["evaluation_info_array"] = json!([
            {"target_id": 1, "evaluation": 100},
            {"target_id": 2, "evaluation": 100},
            {"target_id": 3, "evaluation": 100},
            {"target_id": 4, "evaluation": 100},
            {"target_id": 5, "evaluation": 100},
            {"target_id": 6, "evaluation": 100, "is_outing": 1, "story_step": 5}
        ]);
        chara["training_level_info_array"] = json!([
            {"command_id": 101, "level": 5},
            {"command_id": 105, "level": 4},
            {"command_id": 102, "level": 3},
            {"command_id": 103, "level": 2},
            {"command_id": 106, "level": 5}
        ]);
        chara["chara_effect_id_array"] = json!([]);

        let home = json!({
            "command_info_array": [
                {"command_id": 101, "is_enable": 0, "failure_rate": 0, "training_partner_array": [], "params_inc_dec_info_array": []},
                {"command_id": 105, "is_enable": 0, "failure_rate": 0, "training_partner_array": [], "params_inc_dec_info_array": []},
                {"command_id": 102, "is_enable": 0, "failure_rate": 0, "training_partner_array": [], "params_inc_dec_info_array": []},
                {"command_id": 103, "is_enable": 0, "failure_rate": 0, "training_partner_array": [], "params_inc_dec_info_array": []},
                {"command_id": 106, "is_enable": 0, "failure_rate": 0, "training_partner_array": [], "params_inc_dec_info_array": []},
                {"command_id": 401, "is_enable": 1}
            ]
        });
        let venus = json!({
            "venus_chara_info_array": [
                {"chara_id": 9040, "venus_level": 2},
                {"chara_id": 9041, "venus_level": 3},
                {"chara_id": 9042, "venus_level": 3}
            ],
            "venus_spirit_active_effect_info_array": [],
            "spirit_info_array": [
                {"spirit_num": 1, "spirit_id": 1},
                {"spirit_num": 2, "spirit_id": 10},
                {"spirit_num": 3, "spirit_id": 1},
                {"spirit_num": 4, "spirit_id": 19},
                {"spirit_num": 5, "spirit_id": 1},
                {"spirit_num": 6, "spirit_id": 13},
                {"spirit_num": 7, "spirit_id": 2},
                {"spirit_num": 8, "spirit_id": 6},
                {"spirit_num": 15, "spirit_id": 9040}
            ]
        });
        let history = json!([
            {"turn": 31, "program_id": 1071, "result_rank": 1},
            {"turn": 34, "program_id": 1072, "result_rank": 1},
            {"turn": 44, "program_id": 1084, "result_rank": 1},
            {"turn": 48, "program_id": 1089, "result_rank": 1},
            {"turn": 54, "program_id": 1098, "result_rank": 1},
            {"turn": 56, "program_id": 1100, "result_rank": 1},
            {"turn": 68, "program_id": 1112, "result_rank": 1}
        ]);
        let st = json!({
            "chara_info": chara,
            "home_info": home,
            "venus_data_set": venus,
            "race_history": history
        });

        let out = run_live_search(
            &st,
            72,
            [1500, 1200, 1200, 900, 1180],
            [5, 4, 3],
            true,
            false,
            false,
            &cfg,
        )
        .expect("GMEV weights must load for live MCTS T72 test");

        let w = out.action_stats[ACT_WISDOM as usize];
        let r = out.action_stats[ACT_RACE as usize];
        println!(
            "[LIVE MCTS T72 rdy=Red] best={} | WISDOM tail={:.3} ({:.3}±{:.3}, n={}) vs RACE tail={:.3} ({:.3}±{:.3}, n={}) | {}r {:.2}ms",
            out.best_action,
            w.tail_value,
            w.score_mean,
            w.score_stdev,
            w.n,
            r.tail_value,
            r.score_mean,
            r.score_stdev,
            r.n,
            out.total_rollouts,
            out.elapsed_ms
        );

        assert!(w.legal && r.legal);
        assert_eq!(
            out.best_action, ACT_WISDOM,
            "Live MCTS on T72 rdy=Red MUST choose ACT_WISDOM (10) purely from rollouts! (wis={:.3} vs race={:.3})",
            w.tail_value, r.tail_value
        );
        assert!(w.tail_value > r.tail_value);

        // Also verify full `nn_ev::decide` integration returns `/single_mode_venus/spirit_use`!
        let dec = nn_ev::decide(&st, 5, 72, &cfg);
        assert_eq!(dec.decision["op"], "rpc_step");
        assert_eq!(dec.decision["params"]["endpoint"], "/single_mode_venus/spirit_use");
        assert!(dec.engine_tag.starts_with("nn_ev_mcts_"));
        assert!(dec.projected_value.is_some());
    }
}
