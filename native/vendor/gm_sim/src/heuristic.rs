use crate::env::GmEnv;
use crate::mechanics::*;

/// Smart rule-based Grand Masters v3 baseline policy aligned with verified official mechanics:
/// - Red (Darley): +50 HP, Mood -> Great (5), Lv6 facilities, +35% Race Bonus on T48/T72/T78
/// - Blue (Godolphin): +20 SP / +5 Bond / Hint per card on facility + 2x fragment bonuses (avoid 0p!)
/// - Yellow (Byerley): forces Rainbow on EVERY card present + 2x shards (pop on stacked 2-4p boards!)
/// - Pyramid: exact Left-Color-Wins (Slot 1 & Slot 5 are the ONLY two contenders!)
pub fn select_heuristic_action(env: &GmEnv, mask: &[u8; NUM_ACTIONS]) -> u8 {
    // 1. Goddess Wisdom (0-turn free action)
    if mask[ACT_WISDOM as usize] == 1 {
        let burst = env.pyramid.ready_burst;
        let t = env.turn;
        let on_anchor = t == 48 || t == 72 || t == 78;
        let near_anchor =
            (46..=47).contains(&t) || (70..=71).contains(&t) || (76..=77).contains(&t);
        let max_partners = env.board.iter().map(|b| b.partners_count).max().unwrap_or(0);

        let should_pop = match burst {
            Color::Red => {
                if on_anchor {
                    true
                } else if env.prefer_red_anchors && near_anchor {
                    // Hold Red 1-2 turns for T48 WBC / T72 SWBC / T78 GM Final!
                    false
                } else {
                    env.vital <= env.max_vital - 35
                        || env.mood < 5
                        || !env.prefer_red_anchors
                        || t < 43
                        || (49..=67).contains(&t)
                }
            }
            Color::Blue => {
                // Blue scales linearly per support card present -> pop when a facility has >= 2 cards
                // (or >= 1 if low turns left / good energy)!
                !env.is_mandatory_race()
                    && env.vital >= 22
                    && (max_partners >= 2 || (max_partners >= 1 && t >= 70))
            }
            Color::Yellow => {
                // Yellow forces Friendship Training for EVERY card on the facility -> pop on stacked >=2p boards!
                if env.is_mandatory_race() {
                    t == 78
                } else {
                    (env.vital >= 26 || env.is_summer())
                        && (max_partners >= 2 || (max_partners >= 1 && (env.is_summer() || t >= 73)))
                }
            }
            Color::None => false,
        };

        if should_pop {
            return ACT_WISDOM;
        }
    }

    // 2. Mandatory race turn
    if env.is_mandatory_race() {
        return ACT_RACE;
    }

    // 2b. Mandatory Fan-Gate Survival Check (never fail Satsuki Sho 4,500 / Derby 6,000 / etc.!)
    if mask[ACT_RACE as usize] == 1 {
        if let Some((turns_left, _deficit, backups)) = env.next_unmet_fan_gate() {
            let grade = env.best_vol_race_grade();
            let must_race = backups == 0 || turns_left <= 3;
            let g1_clear = grade >= 0.99 && turns_left <= 10;
            if must_race || g1_clear || backups <= 1 {
                return ACT_RACE;
            }
        }
    }

    // 3. Infirmary for serious bad conditions (or Summer Rest in Summer auto-cures!)
    if env.is_summer()
        && mask[ACT_REST as usize] == 1
        && env.has_bad_cond()
        && (env.night_owl || env.skin_outbreak || env.vital < 70)
    {
        return ACT_REST;
    }
    if mask[ACT_INFIRMARY as usize] == 1 {
        if env.night_owl
            || env.skin_outbreak
            || env.other_bad_cond
            || (env.practice_poor && env.turn < 68)
        {
            return ACT_INFIRMARY;
        }
    }

    let desired_color = choose_desired_shard_color(env);

    // 4. Parent Farmer G1 Race priority (strictly avoiding 3rd+ optional consecutive race fatigue!)
    if env.mode_parent && mask[ACT_RACE as usize] == 1 {
        let grade = env.best_vol_race_grade();
        let is_g1 = grade >= 0.99;
        let is_sched = env.is_scheduled_race();
        if (is_g1 || is_sched)
            && env.consecutive_races < 2
            && env.vital >= 18
            && env.mood >= 2
            && env.g1_wins < 18
        {
            let best_rb = env.board.iter().map(|b| b.rainbow_count).max().unwrap_or(0);
            let burst_active = env.pyramid.active_goddess != Color::None;
            if best_rb < 2 && !burst_active {
                return ACT_RACE;
            }
        }
    }

    // 5. Pre-Summer Energy Prep (T36 / T60)
    if (env.turn == 36 || env.turn == 60) && env.vital < 65 {
        if mask[ACT_OUTING_PAL as usize] == 1 && env.vital >= 32 {
            return ACT_OUTING_PAL;
        }
        if mask[ACT_REST as usize] == 1 {
            return ACT_REST;
        }
    }

    // 6. Score all legal actions
    let mut best_act = ACT_REST;
    let mut best_score = -1e9f32;

    for f in 0..5 {
        if mask[f] == 0 {
            continue;
        }
        let s = score_training(env, f, desired_color);
        if s > best_score {
            best_score = s;
            best_act = f as u8;
        }
    }

    // Evaluate Rest (5)
    if mask[ACT_REST as usize] == 1 {
        let mut rest_score = if env.is_summer() {
            let en_need = (env.max_vital - env.vital).max(0) as f32;
            let mood_val = if env.mood < 5 { 18.0 } else { 0.0 };
            let cure_val = if env.has_bad_cond() { 35.0 } else { 0.0 };
            en_need * 0.95 + mood_val + cure_val - 22.0
        } else {
            let en_need = (env.max_vital - env.vital).max(0) as f32;
            let urgency = if env.vital < 32 {
                28.0
            } else if env.vital < 46 {
                12.0
            } else {
                -26.0
            };
            en_need * 0.75 + urgency - 18.0
        };
        rest_score += score_shard(env, env.rest_shard, desired_color);
        if rest_score > best_score {
            best_score = rest_score;
            best_act = ACT_REST;
        }
    }

    // Evaluate Pal Outing (6) — exact 30137 dates (+32..52 HP, +1 Mood, Date #2 cures all bad conds!)
    if mask[ACT_OUTING_PAL as usize] == 1 {
        let en_gain = (env.max_vital - env.vital).clamp(0, 48) as f32;
        let mood_gain = if env.mood < 5 {
            (5 - env.mood) as f32 * 15.0
        } else {
            2.0
        };
        let pure_passion_bonus = if env.anc_dates_remaining == 1 { 26.0 } else { 0.0 };
        let date_pace_bonus = if env.turn > 55 && env.anc_dates_remaining > 0 {
            10.0
        } else {
            0.0
        };
        let mut pal_score =
            16.0 + en_gain * 0.92 + mood_gain + pure_passion_bonus + date_pace_bonus;
        pal_score += score_shard(env, env.outing_shard, desired_color);
        if env.vital > 75 && env.mood >= 5 && env.anc_dates_remaining > 1 {
            pal_score -= 18.0;
        }
        if pal_score > best_score {
            best_score = pal_score;
            best_act = ACT_OUTING_PAL;
        }
    }

    // Evaluate Solo Outing (7)
    if mask[ACT_OUTING_SOLO as usize] == 1 {
        let mood_val = match env.mood {
            1 => 42.0,
            2 => 26.0,
            3 => 8.0,
            4 => -6.0,
            _ => -32.0,
        };
        let mut solo_score = mood_val + score_shard(env, env.outing_shard, desired_color);
        if env.vital < 28 {
            solo_score -= 18.0;
        }
        if solo_score > best_score {
            best_score = solo_score;
            best_act = ACT_OUTING_SOLO;
        }
    }

    // Optional Parent Farm G1 Race
    if mask[ACT_RACE as usize] == 1
        && env.mode_parent
        && env.consecutive_races < 2
        && env.vital >= 20
    {
        let grade = env.best_vol_race_grade();
        if grade >= 0.99 {
            let race_score = 44.0 + score_shard(env, env.race_shard, desired_color);
            if race_score > best_score {
                best_act = ACT_RACE;
            }
        }
    }

    best_act
}

#[inline]
fn choose_desired_shard_color(env: &GmEnv) -> Color {
    let t = env.turn;
    let approaching_anchor = env.prefer_red_anchors
        && ((39..=47).contains(&t) || (63..=71).contains(&t) || (73..=77).contains(&t));
    if approaching_anchor {
        return Color::Red;
    }

    // Exact Left-Color-Wins awareness:
    // If Slot 1 == Slot 5 (already locked!), any color works; if Slot 1 != Slot 5 (count >= 5),
    // reinforce whichever of {Slot 1, Slot 5} has larger target goddess deficit!
    if env.pyramid.bottom_count >= 5 {
        let s1 = env.pyramid.slot1_color();
        let s5 = env.pyramid.slot5_color();
        if s1 != s5 && s1 != Color::None && s5 != Color::None {
            let d1 = s1.idx().map(|i| env.target_goddess[i] - env.pyramid.goddess_levels[i]).unwrap_or(0);
            let d5 = s5.idx().map(|i| env.target_goddess[i] - env.pyramid.goddess_levels[i]).unwrap_or(0);
            return if d1 >= d5 { s1 } else { s5 };
        }
    } else if env.pyramid.bottom_count == 4 {
        // Slot 5 is NEXT -> matching Slot 1 locks the Goddess 100%!
        let s1 = env.pyramid.slot1_color();
        if s1 != Color::None {
            return s1;
        }
    }

    // Otherwise target whichever Goddess has the largest deficit to target_goddess
    let mut best_g = 0usize;
    let mut best_def = -10;
    for g in 0..3 {
        let def = env.target_goddess[g] - env.pyramid.goddess_levels[g];
        if def > best_def {
            best_def = def;
            best_g = g;
        }
    }
    Color::from_idx(best_g)
}

#[inline]
fn score_shard(env: &GmEnv, shard: Shard, desired: Color) -> f32 {
    if env.turn < 3 || env.pyramid.bottom_count >= 8 || env.pyramid.ready_burst != Color::None {
        return 0.0;
    }
    let mut val = 0.0f32;
    if shard.is_double {
        val += 12.0;
    }
    // Slot 1 (count==0) and Slot 5 (count==4) are the exact deterministic Left-Color-Wins anchors!
    let is_anchor_slot = env.pyramid.bottom_count == 0 || env.pyramid.bottom_count == 4;
    if shard.as_color() == desired {
        val += if is_anchor_slot { 16.0 } else { 5.0 };
    }
    val
}

#[inline]
fn score_training(env: &GmEnv, f: usize, desired: Color) -> f32 {
    let fb = &env.board[f];
    let fail = fb.fail_pct as f32 / 100.0;

    let mut stat_val = 0.0f32;
    for s in 0..5 {
        let g = fb.gains[s];
        if g <= 0 {
            continue;
        }
        let cur = env.stats[s];
        let headroom = (env.caps[s] - cur).max(0);
        let eff_g = g.min(headroom) as f32;
        if eff_g <= 0.0 {
            continue;
        }

        let weight = if !env.mode_parent {
            let tgt = env.target_stats[s].max(1) as f32;
            let frac = cur as f32 / tgt;
            if frac < 0.55 {
                1.55
            } else if frac < 0.85 {
                1.25
            } else if frac < 1.0 {
                0.95
            } else {
                0.30
            }
        } else {
            let is_primary = s == 0 || s == 2 || env.target_stats[s] >= 1000;
            if cur < 600 {
                1.60
            } else if cur < 1100 && is_primary {
                1.35
            } else if cur < 1100 {
                0.85
            } else {
                0.28
            }
        };
        stat_val += eff_g * weight;
    }

    // P0-2: Blue Wisdom scales LINEARLY per support card present (+20 SP, +5 Bond, +6..10 stat per card!)
    // Zero cards (0p) = ZERO bonus!
    let blue_post_bonus = if env.pyramid.active_goddess == Color::Blue {
        fb.partners_count as f32 * 18.0
    } else {
        0.0
    };

    let sp_weight = if env.mode_parent { 0.42 } else { 0.34 };
    let sp_val = fb.sp_gain as f32 * sp_weight;

    let bond_val = if env.turn < 28 {
        fb.unbonded_partners as f32 * 13.0
    } else if env.turn < 48 {
        fb.unbonded_partners as f32 * 5.0
    } else {
        0.0
    };
    let anc_val = if fb.has_ancestors {
        let extra_shard = if env.anc_passion_turns > 0 && env.turn >= 3 {
            11.0
        } else {
            0.0
        };
        if !env.anc_unlocked {
            20.0 + extra_shard
        } else if env.anc_passion_turns == 0 {
            9.5 + extra_shard
        } else {
            5.0 + extra_shard
        }
    } else {
        0.0
    };

    let en_val = fb.energy_delta as f32 * if env.vital < 55 { 0.72 } else { 0.38 };
    let shard_val = score_shard(env, fb.shard, desired);

    let success_val = stat_val + blue_post_bonus + sp_val + bond_val + anc_val + en_val + shard_val;

    let fail_penalty = if fb.fail_pct == 0 {
        0.0
    } else if f == 4 {
        fail * 35.0
    } else {
        fail * 105.0 + if fb.fail_pct >= 20 { 24.0 } else { 0.0 }
    };

    success_val * (1.0 - fail) - fail_penalty
}
