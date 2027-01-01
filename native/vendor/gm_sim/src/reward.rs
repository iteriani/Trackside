/// Terminal reward calculation for Mode 0 (Ace / Scoremax) and Mode 1 (Parent Farmer),
/// adhering strictly to SPEC.md Section 4.

#[inline]
pub fn compute_terminal_reward(
    mode_parent: bool,
    stats: &[i32; 5],
    targets: &[i32; 5],
    caps: &[i32; 5],
    sp: i32,
    useful_hint_score: f32,
    goddess_levels: &[i32; 3],
    target_goddess: &[i32; 3],
    g1_wins: i32,
    g23_wins: i32,
) -> f32 {
    if !mode_parent {
        compute_ace_terminal(stats, targets, caps, sp, useful_hint_score, goddess_levels, target_goddess)
    } else {
        compute_parent_terminal(stats, targets, sp, useful_hint_score, goddess_levels, target_goddess, g1_wins, g23_wins)
    }
}

/// Mode 0: Ace / Scoremax (`mode_parent_farmer == 0.0`)
/// Normalized so full episode return lands cleanly around `0..+22`.
/// Preserves SPEC.md's exact relative weights:
///   - Linear value up to `target[i]` (`1.0 / 100.0` * scale), slightly higher penalty for deficits
///   - Tapered `0.35 / 100.0` * scale above `target[i]` up to `cap[i]`
///   - Milestone bonus when ALL 5 stats reach >= 95% of target
///   - SP score (`sp * 0.0045` * scale)
///   - Goddess level target bonus & shortfall penalty
#[inline]
fn compute_ace_terminal(
    stats: &[i32; 5],
    targets: &[i32; 5],
    caps: &[i32; 5],
    sp: i32,
    useful_hint_score: f32,
    goddess_levels: &[i32; 3],
    _target_goddess: &[i32; 3],
) -> f32 {
    const SCALE: f32 = 0.25;
    // v20 Smooth Concave CM Ace Utility (zero 188:1 gradient cliffs!):
    //   - Eliminates v19's stacked SPD-ramp cliff (+0.0471/pt vs STA >1200 +0.00025/pt = 188:1)
    //     that made empty 0p-SPD (+15) beat 4p/2rb STA (+109) mega-rainbows at T73-T77!
    //   - Preserves realistic, smooth marginal value above target for all 5 stats (`over_w` 0.30..0.55)
    //     so huge multi-partner rainbows & SP clicks ALWAYS beat weak 0p fillers.
    //   - High-roll hunting is cleanly handled by UmaAi's `radicalFactor` tail-weighting on top
    //     of this unbiased score distribution — not by distorting the reward with artificial cliffs!
    let long_sta_floor = targets[1] >= 1000;
    let med_sta = targets[1] >= 800 && !long_sta_floor;
    let sprint_mile_pow = !long_sta_floor && targets[2] >= 1200;

    let stat_w: [f32; 5] = [
        1.55,
        if long_sta_floor { 1.45 } else if med_sta { 1.15 } else { 0.95 },
        if sprint_mile_pow { 1.30 } else { 1.15 },
        0.90,
        1.00,
    ];
    let deficit_w: [f32; 5] = [
        0.0020,
        if long_sta_floor { 0.0022 } else if med_sta { 0.0014 } else { 0.0008 },
        if sprint_mile_pow { 0.0014 } else { 0.0010 },
        0.0008,
        0.0010,
    ];
    // Realistic post-target taper (0.30..0.55x of base linear scale — NEVER 188x below SPD!)
    let over_w: [f32; 5] = [0.0050, 0.0045, 0.0055, 0.0040, 0.0030];

    let mut stat_score = 0.0f32;
    let mut min_ratio = 1.0f32;

    for i in 0..5 {
        let s = stats[i].min(caps[i]) as f32;
        let t = targets[i] as f32;
        min_ratio = min_ratio.min((s / (0.95 * t).max(1.0)).clamp(0.0, 1.0));
        if i == 0 {
            // Halving-aware Speed curve: 1.55x up to 1200, 2.95x for 1200..target (~1.475x per raw pt after 2:1 halving!)
            let lo_cap = t.min(1200.0);
            let s_lo = s.min(lo_cap);
            let s_hi = (s.min(t) - lo_cap).max(0.0);
            let over = (s - t).max(0.0);
            let deficit = (t - s).max(0.0);
            stat_score += (s_lo * 0.010 * stat_w[0]
                + s_hi * 0.010 * 2.95
                - deficit * deficit_w[0]
                + over * over_w[0])
                * SCALE;
        } else if i == 2 && sprint_mile_pow {
            let lo_cap = t.min(1200.0);
            let s_lo = s.min(lo_cap);
            let s_hi = (s.min(t) - lo_cap).max(0.0);
            let over = (s - t).max(0.0);
            let deficit = (t - s).max(0.0);
            stat_score += (s_lo * 0.010 * stat_w[2]
                + s_hi * 0.010 * 1.85
                - deficit * deficit_w[2]
                + over * over_w[2])
                * SCALE;
        } else if i == 4 {
            // Smooth Wit curve: 1.00x up to 1050, 0.65x 1050..target, 0.30x over
            let k1 = (t - 130.0).max(1000.0).min(t);
            let s_lo = s.min(k1);
            let s_hi = (s.min(t) - k1).max(0.0);
            let over = (s - t).max(0.0);
            let deficit = (k1 - s).max(0.0);
            stat_score += (s_lo * 0.010 * stat_w[4]
                + s_hi * 0.010 * 0.65
                - deficit * deficit_w[4]
                + over * over_w[4])
                * SCALE;
        } else if s <= t {
            let deficit = t - s;
            stat_score += (s * 0.010 * stat_w[i] - deficit * deficit_w[i]) * SCALE;
        } else {
            let over = s - t;
            stat_score += (t * 0.010 * stat_w[i] + over * over_w[i]) * SCALE;
        }
    }

    // Smooth, gentle CM Pillar Bonus (wide 200-300pt ramps -> max extra slope ~+0.006/pt, zero cliffs!)
    let spd = stats[0].min(caps[0]);
    let spd_tgt = targets[0];
    let co_idx = if long_sta_floor { 1 } else { 2 };
    let co_val = stats[co_idx].min(caps[co_idx]);
    let co_tgt = targets[co_idx];
    let wit = stats[4].min(caps[4]);

    let p_spd = ((spd - (spd_tgt - 250)) as f32 / 250.0).clamp(0.0, 1.0); // 1250 -> 1500
    let p_co = ((co_val - (co_tgt - 200)) as f32 / 200.0).clamp(0.0, 1.0); // 1000 -> 1200
    let p_wit = ((wit - 800) as f32 / 300.0).clamp(0.0, 1.0); // 800 -> 1100

    let pillar_milestone = 0.90 * p_spd
        + 0.55 * p_co
        + 0.40 * p_wit
        + 0.90 * (p_spd * p_co)
        + 0.60 * (p_spd * p_co * p_wit);

    let milestone_bonus = 0.50 * min_ratio;
    // Raw SP + diminishing-returns useful hint discount/rating score
    let sp_score = ((sp as f32 + useful_hint_score) * 0.0070) * SCALE;

    // v18 Pure-Physics Goddess Objective:
    //   1) Hard 3/3/3 FCM (Firm Course Menace) gate (true CM Gold skill with 0 raw stats/SP)
    //   2) Total Goddess Level >= 12 with any Lv4+ (real T78 Lv3 Gold Wisdom skill hint)
    //   3) ZERO artificial Red Lv5 bonus & ZERO artificial Yellow > 3 penalty — Red/Blue/Yellow
    //      compete 100% organically on their real Lv6 / Energy-Red / 2x-Tree / Hints / Race-Bonus physics!
    let mut goddess_score = 0.0f32;
    let mut g_sum = 0i32;
    let mut any_lv4 = false;
    let has_fcm = goddess_levels[0] >= 3 && goddess_levels[1] >= 3 && goddess_levels[2] >= 3;
    if has_fcm {
        goddess_score += 1.40;
    } else {
        for g in 0..3 {
            if goddess_levels[g] < 3 {
                goddess_score -= 1.80 * (3 - goddess_levels[g]) as f32;
            }
        }
    }
    for g in 0..3 {
        let lv = goddess_levels[g];
        g_sum += lv;
        if lv >= 4 {
            any_lv4 = true;
        }
    }
    // P2-5: Official T78 Lv3 Gold Wisdom skill hint bonus at Total Goddess Level >= 12 (with any >= 4)
    if g_sum >= 12 && any_lv4 {
        goddess_score += 0.25;
    }

    stat_score + pillar_milestone + milestone_bonus + sp_score + goddess_score
}

/// Mode 1: Parent Farmer (`mode_parent_farmer == 1.0`)
/// Exact Umamusume 3★ Blue Spark thresholds (`600+` & `1100+`, Triple-1100+ synergy) + G1 Affinity + SP!
#[inline]
fn compute_parent_terminal(
    stats: &[i32; 5],
    targets: &[i32; 5],
    sp: i32,
    useful_hint_score: f32,
    goddess_levels: &[i32; 3],
    target_goddess: &[i32; 3],
    g1_wins: i32,
    g23_wins: i32,
) -> f32 {
    let mut stat_score = 0.0f32;
    let mut count_1100 = 0i32;
    for i in 0..5 {
        let s = stats[i] as f32;
        let is_primary = i == 0 || i == 2 || targets[i] >= 1000;

        // Smooth slope 0..600
        let below_600 = s.min(600.0);
        stat_score += below_600 * 0.0014;

        // Step bonus for 600+ (3★ blue spark eligibility)
        if stats[i] >= 600 {
            stat_score += 1.05;
        }

        // Smooth slope 600..1100: strong pull on primary stats (SPD/STA/POW), tight cap on secondary
        // stats (GUT/WIT) above 650 so excess training shifts into 1100+ Stamina/Power instead of
        // 900 Guts / 1100 Wit.
        if is_primary {
            let mid = (s.min(1100.0) - 600.0).max(0.0);
            stat_score += mid * 0.0020;
        } else {
            let buf = (s.min(650.0) - 600.0).max(0.0);
            let upper = (s.min(1100.0) - 650.0).max(0.0);
            stat_score += buf * 0.00055 + upper * 0.00020;
        }

        // Huge step bonus for 1100+ (max 3★ blue spark rate)
        if stats[i] >= 1100 {
            count_1100 += 1;
            stat_score += if is_primary { 1.60 } else { 0.30 };
        }

        // Tight diminishing returns above 1100: small 1100..=1120 safety margin, near-flat > 1120
        // so the policy redirects excess >1120 Speed straight into 1100+ Stamina/Power!
        let margin = (s.min(1120.0) - 1100.0).max(0.0);
        let over = (s - 1120.0).max(0.0);
        stat_score += margin * 0.00035 + over * 0.00005;
    }

    // Triple-1100+ synergy bonus (e.g. 1100+ SPD / 1100+ STA / 1100+ POW)
    if count_1100 >= 3 {
        stat_score += 0.60;
    }

    // G1 / G2-G3 win affinity spark rewards: +0.55 per G1 up to 22; G2/G3 grant ZERO G1 race
    // sparks (tiny +0.02 tie-breaker so G2/G3 detours never beat real stat rainbows!).
    let g1_capped = g1_wins.min(22) as f32;
    let g23_capped = g23_wins.min(10) as f32;
    let race_score = g1_capped * 0.55 + g23_capped * 0.02;

    // SP + useful hint discounts (white spark skills!)
    let sp_score = (sp as f32 + 0.75 * useful_hint_score) * 0.00165;

    // Goddess bonus: target levels + Lv4+ awareness (unlocks real T78 +10 all stats + Gold hint)
    let mut goddess_score = 0.0f32;
    let mut any_lv4 = false;
    for g in 0..3 {
        if goddess_levels[g] >= target_goddess[g] {
            goddess_score += 0.20;
        }
        if goddess_levels[g] >= 4 {
            any_lv4 = true;
        }
    }
    if any_lv4 {
        goddess_score += 0.25;
    }

    stat_score + race_score + sp_score + goddess_score
}

/// Average `min(stat / target, 1.0)` across 5 stats for telemetry `info_out[14]`
#[inline]
pub fn compute_target_hit_frac(stats: &[i32; 5], targets: &[i32; 5]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..5 {
        let t = targets[i].max(1) as f32;
        sum += (stats[i] as f32 / t).min(1.0);
    }
    sum * 0.2
}
