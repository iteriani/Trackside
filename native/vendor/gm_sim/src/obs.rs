use crate::env::GmEnv;
use crate::mechanics::*;

/// Encode `GmEnv` into the exact `OBS_DIM = 240` f32 feature vector (v15 exact shard stacking,
/// left-child slot parity, color majority counts, and active `!` hint icons).
#[inline]
pub fn write_obs(env: &GmEnv, mask: &[u8; NUM_ACTIONS], out: &mut [f32]) {
    debug_assert_eq!(out.len(), OBS_DIM);

    // A. Career & Condition Scalars (0..16)
    let turn = env.turn.clamp(1, MAX_TURNS);
    out[0] = turn as f32 / 78.0;
    out[1] = (78 - turn).max(0) as f32 / 78.0;
    out[2] = if env.is_summer() { 1.0 } else { 0.0 };
    out[3] = turns_to_summer(turn);
    out[4] = env.vital as f32 / env.max_vital.max(100) as f32;
    out[5] = env.max_vital as f32 / 120.0;
    out[6] = (env.mood.clamp(1, 5) - 1) as f32 / 4.0;
    out[7] = (env.skill_points as f32 / 2500.0).min(1.5);
    out[8] = (env.consecutive_races as f32 / 4.0).min(1.5);
    out[9] = if env.has_bad_cond() { 1.0 } else { 0.0 };
    out[10] = if env.practice_poor { 1.0 } else { 0.0 };
    out[11] = if env.anc_unlocked { 1.0 } else { 0.0 };
    out[12] = if env.anc_passion_turns > 0 { 1.0 } else { 0.0 };
    out[13] = env.anc_dates_remaining as f32 / 5.0;
    out[14] = if env.is_mandatory_race() { 1.0 } else { 0.0 };
    out[15] = if env.is_scheduled_race() || env.needs_fan_race_now() {
        1.0
    } else {
        0.0
    };

    // B. Stats, Headroom, Deficits, Facility Levels, Growth Rates (16..41)
    for i in 0..5 {
        out[16 + i] = env.stats[i] as f32 / 1600.0;
        out[21 + i] = (env.caps[i] - env.stats[i]).max(0) as f32 / 1600.0;
        out[26 + i] = (env.target_stats[i] - env.stats[i]).clamp(-400, 1600) as f32 / 1600.0;
        out[31 + i] = (env.eff_fac_level(i).clamp(1, 5) - 1) as f32 / 4.0;
        out[36 + i] = env.growth_rates[i] as f32 / 30.0;
    }

    // C. Goal Conditioning & Mode (41..52)
    for i in 0..5 {
        out[41 + i] = env.target_stats[i] as f32 / 1600.0;
    }
    for g in 0..3 {
        out[46 + g] = env.target_goddess[g] as f32 / 5.0;
    }
    out[49] = if env.prefer_red_anchors { 1.0 } else { 0.0 };
    out[50] = if env.mode_parent { 1.0 } else { 0.0 };
    out[51] = (env.g1_wins as f32 / 20.0).min(1.5);

    // D. Grand Masters Pyramid & Goddesses (52..72)
    for g in 0..3 {
        out[52 + g] = env.pyramid.goddess_levels[g] as f32 / 5.0;
        out[55 + g] = (env.target_goddess[g] - env.pyramid.goddess_levels[g]).max(0) as f32 / 5.0;
    }
    out[58] = env.pyramid.bottom_count as f32 / 8.0;
    write_color_onehot(env.pyramid.active_goddess, &mut out[59..62]);
    write_color_onehot(env.pyramid.ready_burst, &mut out[62..65]);
    write_color_onehot(env.pyramid.slot1_color(), &mut out[65..68]);
    write_color_onehot(env.pyramid.slot5_color(), &mut out[68..71]);
    out[71] = turns_to_red_anchor(turn);

    // E. Live Board — 5 Training Facilities x 16 features = 80 (72..152)
    // Match live Umamusume API: whenever the pyramid is full (`ready_burst != None`) or a burst
    // is currently active (`active_goddess != None`), the server sends NO shards on commands
    // (0/8 next turn, no collectible shards). Zeroing shards here prevents OOD early-Red pops
    // at T68-T71 / T77!
    let hide_shards = env.pyramid.ready_burst != Color::None
        || env.pyramid.active_goddess != Color::None;
    for f in 0..5 {
        let base = 72 + f * 16;
        let fb = &env.board[f];
        for s in 0..5 {
            out[base + s] = fb.gains[s] as f32 / 100.0;
        }
        out[base + 5] = fb.sp_gain as f32 / 40.0;
        out[base + 6] = fb.energy_delta as f32 / 30.0;
        out[base + 7] = fb.fail_pct as f32 / 100.0;
        out[base + 8] = fb.partners_count as f32 / 5.0;
        out[base + 9] = fb.unbonded_partners as f32 / 5.0;
        out[base + 10] = if fb.has_ancestors { 1.0 } else { 0.0 };
        out[base + 11] = fb.rainbow_count as f32 / 3.0;
        write_shard_4(if hide_shards { Shard::default() } else { fb.shard }, &mut out[base + 12..base + 16]);
    }

    // F. Non-Training Shards & Deck/Race Summary (152..168)
    write_shard_4(if hide_shards { Shard::default() } else { env.rest_shard }, &mut out[152..156]);
    write_shard_4(if hide_shards { Shard::default() } else { env.outing_shard }, &mut out[156..160]);
    write_shard_4(if hide_shards { Shard::default() } else { env.race_shard }, &mut out[160..164]);

    let mut bond_sum = 0i32;
    let mut bonded_ge80 = 0i32;
    for card in &env.deck {
        bond_sum += card.bond;
        if card.bond >= 80 {
            bonded_ge80 += 1;
        }
    }
    out[164] = (bond_sum as f32 / 5.0) / 100.0;
    out[165] = bonded_ge80 as f32 / 5.0;
    out[166] = env.best_vol_race_grade();
    out[167] = if mask[ACT_RACE as usize] == 1 { 1.0 } else { 0.0 };

    // G. v14 Exact 14-Node Slate Cumulative Bonuses (168..174)
    // Uses `stat_fragment_bonus(0..5)` and `sp_fragment_bonus()` so active-burst turns see exact
    // preserved `popped_frag_bonus` (1.0x), matching live `spirit_info_array`!
    for s in 0..5 {
        out[168 + s] = env.pyramid.stat_fragment_bonus(s) as f32 / 20.0;
    }
    out[173] = env.pyramid.sp_fragment_bonus() as f32 / 20.0;

    // H. v14 Visible Per-Command Shard Stat-Icon 6-Way One-Hots (174..222)
    // 5 training facilities (174..204) + Rest (204..210) + Outing (210..216) + Race (216..222).
    // Zeroed when `hide_shards` is true (ready burst or active burst) or shard.color == 0 (T1-T2).
    for f in 0..5 {
        let sh = if hide_shards { Shard::default() } else { env.board[f].shard };
        write_shard_stat_6(sh, &mut out[174 + f * 6..174 + (f + 1) * 6]);
    }
    write_shard_stat_6(
        if hide_shards { Shard::default() } else { env.rest_shard },
        &mut out[204..210],
    );
    write_shard_stat_6(
        if hide_shards { Shard::default() } else { env.outing_shard },
        &mut out[210..216],
    );
    write_shard_stat_6(
        if hide_shards { Shard::default() } else { env.race_shard },
        &mut out[216..222],
    );

    // I. v15 Exact Left-Child Slot Parity, Quad Anchor, Slate Color Counts & Left Sibling (222..230)
    let bot_n = env.pyramid.bottom_count as usize;
    out[222] = if !hide_shards && bot_n % 2 == 0 { 1.0 } else { 0.0 };
    out[223] = if !hide_shards && (bot_n == 0 || bot_n == 4) { 1.0 } else { 0.0 };
    let mut color_cnts = [0u8; 3];
    for i in 0..bot_n.min(8) {
        if let Some(ci) = env.pyramid.slots[i].idx() {
            color_cnts[ci] += 1;
        }
    }
    for c in 0..3 {
        out[224 + c] = color_cnts[c] as f32 / 8.0;
    }
    let prev_sibling = if !hide_shards && bot_n % 2 == 1 && bot_n <= 7 {
        env.pyramid.slots[bot_n - 1]
    } else {
        Color::None
    };
    write_color_onehot(prev_sibling, &mut out[227..230]);

    // J. v15 Active `!` Hint Icons & Card-Specific Hint Quality per Facility (230..240)
    let blue_active = env.pyramid.active_goddess == Color::Blue;
    for f in 0..5 {
        let fb = &env.board[f];
        let mut h_sum = 0.0f32;
        let mut h_cnt = 0u32;
        if blue_active {
            for idx in 0..5 {
                if (fb.partner_mask & (1u8 << idx)) != 0 {
                    h_sum += env.deck[idx].hint_value;
                    h_cnt += 1;
                }
            }
            if fb.has_ancestors {
                h_sum += 0.75;
                h_cnt += 1;
            }
        } else if fb.hint_mask != 0 {
            for idx in 0..5 {
                if (fb.hint_mask & (1u8 << idx)) != 0 {
                    h_sum += env.deck[idx].hint_value;
                    h_cnt += 1;
                }
            }
        }
        out[230 + f * 2] = if h_cnt > 0 { 1.0 } else { 0.0 };
        out[230 + f * 2 + 1] = if h_cnt > 0 { (h_sum / h_cnt as f32).clamp(0.0, 1.0) } else { 0.0 };
    }
}

#[inline]
fn write_shard_stat_6(s: Shard, slice: &mut [f32]) {
    for v in slice.iter_mut() {
        *v = 0.0;
    }
    if s.color != 0 {
        slice[(s.stat_type as usize).min(5)] = 1.0;
    }
}

#[inline]
fn write_color_onehot(c: Color, slice: &mut [f32]) {
    slice[0] = if c == Color::Red { 1.0 } else { 0.0 };
    slice[1] = if c == Color::Blue { 1.0 } else { 0.0 };
    slice[2] = if c == Color::Yellow { 1.0 } else { 0.0 };
}

#[inline]
fn write_shard_4(s: Shard, slice: &mut [f32]) {
    slice[0] = if s.color == 1 { 1.0 } else { 0.0 };
    slice[1] = if s.color == 2 { 1.0 } else { 0.0 };
    slice[2] = if s.color == 3 { 1.0 } else { 0.0 };
    slice[3] = if s.is_double { 1.0 } else { 0.0 };
}
