use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::mechanics::*;
use crate::reward::{compute_target_hit_frac, compute_terminal_reward};

#[derive(Clone)]
pub struct GmEnv {
    pub rng: Xoshiro256PlusPlus,
    /// Optional base seed for phase-seeded per-turn Common Random Numbers (CRN) during MCTS rollouts.
    /// `None` by default so standard PPO training / normal episodes keep exact sequential RNG behavior.
    pub crn_seed: Option<u64>,
    pub preset: CareerPreset,
    pub mode_parent: bool,

    // Core career state
    pub turn: i32, // 1..=78
    pub vital: i32,
    pub max_vital: i32,
    pub mood: i32, // 1=Awful .. 5=Great
    pub skill_points: i32,
    pub fans: i32,
    pub consecutive_races: i32,

    // Bad / positive training conditions
    pub practice_poor: bool,
    pub practice_perfect: bool, // chara_effect_id == 10 (-2% fail rate)
    pub skin_outbreak: bool,
    pub night_owl: bool,
    pub other_bad_cond: bool,

    // 30137 Progenitors & Guides (Group card) state
    pub anc_bond: i32,
    pub anc_unlocked: bool,
    pub anc_passion_turns: i32,
    pub anc_dates_remaining: i32,

    // Stats, caps, facility levels, growth rates
    pub stats: [i32; 5],
    pub caps: [i32; 5],
    pub fac_level: [i32; 5],
    pub fac_points: [i32; 5],     // v18: Exact GM point-based leveling (12 pts/lvl: +2 train, +1 frag, +1/5 frags, +8 GM race!)
    pub fac_frag_total: [i32; 5], // v18: Cumulative fragments acquired per stat attribute (for +1 pt per 5 frags)
    pub growth_rates: [i32; 5],

    // Goal conditioning
    pub target_stats: [i32; 5],
    pub target_goddess: [i32; 3],
    pub prefer_red_anchors: bool,

    // Support deck (5 Stat cards; 6th is 30137 Progenitors Group card)
    pub deck: [SupportCard; 5],

    // Schedules (1..=78)
    pub mandatory_races: [bool; 79],
    pub scheduled_races: [bool; 79],
    /// When true (user configured an explicit non-empty Parent Race Schedule), do NOT inject
    /// unscheduled voluntary G1 races on top of their schedule (except mandatory / fan emergencies).
    pub strict_schedule: bool,
    pub fan_gates: [i32; 79],
    pub fan_gate_failed: bool,

    // Grand Masters Pyramid & Goddesses
    pub pyramid: Pyramid,

    // Live turn board
    pub board: [FacilityBoard; 5],
    pub rest_shard: Shard,
    pub outing_shard: Shard,
    pub race_shard: Shard,
    pub wit_double_roll: bool, // 50% coin flip for Wit rainbow 2x shard on this turn
    /// Live MCTS root overrides (always `false`/`None` in standard RL/selfplay; cleared when `turn` advances).
    pub live_root_board: bool,
    pub live_vol_race_grade: Option<f32>,
    /// Live Ramonu (30134) unique TrEff override from actual bought Velocity skills (`min(5, skills) * 0.04`);
    /// `None` uses standard RL assumption (`0.20` for `turn >= 32`).
    pub ramonu_tr_eff_override: Option<f32>,

    // Episode telemetry
    pub g1_wins: i32,
    pub g23_wins: i32,
    pub red_anchors_hit: i32,
    pub train_fails: i32,
    pub bad_cond_turns: i32,
    pub hints_collected: i32,
    pub useful_hint_score: f32,
    pub ramonu_sp_spent: i32,
    pub ep_return: f32,
}

impl GmEnv {
    pub fn new(seed: u64, mode_parent: bool) -> Self {
        Self::new_with_preset(seed, mode_parent, CareerPreset::Generalist)
    }

    pub fn new_with_preset(seed: u64, mode_parent: bool, preset: CareerPreset) -> Self {
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut env = Self {
            rng,
            crn_seed: None,
            preset,
            mode_parent,
            turn: 1,
            vital: 100,
            max_vital: 100,
            mood: 3,
            skill_points: 120,
            fans: 1,
            consecutive_races: 0,
            practice_poor: false,
            practice_perfect: false,
            skin_outbreak: false,
            night_owl: false,
            other_bad_cond: false,
            anc_bond: 20,
            anc_unlocked: false,
            anc_passion_turns: 0,
            anc_dates_remaining: 5,
            stats: [100; 5],
            caps: GM_BASE_CAPS,
            fac_level: [1; 5],
            fac_points: [0; 5],
            fac_frag_total: [0; 5],
            growth_rates: SATONO_106702_GROWTH,
            target_stats: [1480, 1200, 1200, 900, 1180],
            target_goddess: [5, 4, 3],
            prefer_red_anchors: true,
            deck: SATONO_106702_DECK,
            mandatory_races: [false; 79],
            scheduled_races: [false; 79],
            strict_schedule: false,
            fan_gates: [0; 79],
            fan_gate_failed: false,
            pyramid: Pyramid::default(),
            board: [FacilityBoard::default(); 5],
            rest_shard: Shard::default(),
            outing_shard: Shard::default(),
            race_shard: Shard::default(),
            wit_double_roll: false,
            live_root_board: false,
            live_vol_race_grade: None,
            ramonu_tr_eff_override: None,
            g1_wins: 0,
            g23_wins: 0,
            red_anchors_hit: 0,
            train_fails: 0,
            bad_cond_turns: 0,
            hints_collected: 0,
            useful_hint_score: 0.0,
            ramonu_sp_spent: 0,
            ep_return: 0.0,
        };
        env.reset_with_preset(mode_parent, preset);
        env
    }

    pub fn reset(&mut self, mode_parent: bool) {
        let p = self.preset;
        self.reset_with_preset(mode_parent, p);
    }

    /// Convenience helper for 106702 NY Satono Diamond CM24 Long S specialist careers.
    pub fn reset_satono_diamond(&mut self) {
        self.reset_with_preset(false, CareerPreset::SatonoDiamondCm24);
    }

    pub fn reset_with_preset(&mut self, mode_parent: bool, preset: CareerPreset) {
        self.preset = preset;
        // In Generalist Ace mode, mix 15% 106702 Satono Diamond CM24 runs so generalist learns it too
        let eff_preset = if preset == CareerPreset::SatonoDiamondCm24 {
            CareerPreset::SatonoDiamondCm24
        } else if !mode_parent && self.rng.gen_bool(0.15) {
            CareerPreset::SatonoDiamondCm24
        } else {
            CareerPreset::Generalist
        };

        self.mode_parent = if preset == CareerPreset::SatonoDiamondCm24 {
            false
        } else {
            mode_parent
        };
        self.turn = 1;
        self.max_vital = 100;
        self.vital = 100;
        self.mood = 3; // Normal
        // v16: Live careers start near 0 SP at T1 (mean 6 across 38 live 106702 runs, NOT 118!).
        self.skill_points = if eff_preset == CareerPreset::SatonoDiamondCm24 {
            self.rng.gen_range(0..=20)
        } else {
            self.rng.gen_range(0..=40)
        };
        self.fans = 1;
        self.consecutive_races = 0;

        self.practice_poor = false;
        self.practice_perfect = false;
        self.skin_outbreak = false;
        self.night_owl = false;
        self.other_bad_cond = false;

        // 30137 Progenitors & Guides Lv50 Init Bond = 20
        self.anc_bond = if eff_preset == CareerPreset::SatonoDiamondCm24 {
            20
        } else {
            self.rng.gen_range(15..=25)
        };
        self.anc_unlocked = false;
        self.anc_passion_turns = 0;
        self.anc_dates_remaining = 5;

        let (targets, caps, target_goddess, prefer_red) =
            sample_goals(&mut self.rng, eff_preset, self.mode_parent);
        self.target_stats = targets;
        self.caps = caps;
        self.target_goddess = target_goddess;
        self.prefer_red_anchors = prefer_red;

        self.growth_rates = sample_growth_rates(&mut self.rng, eff_preset);
        self.deck = sample_deck(&mut self.rng, eff_preset, self.mode_parent, &self.target_stats);

        let (mandatory, scheduled) =
            sample_schedules(&mut self.rng, eff_preset, self.mode_parent);
        self.mandatory_races = mandatory;
        self.scheduled_races = scheduled;
        self.fan_gates = sample_fan_gates(&mut self.rng, eff_preset, &self.mandatory_races);
        self.fan_gate_failed = false;

        // Starting base stats + Turn 1 inheritance sparks
        if eff_preset == CareerPreset::SatonoDiamondCm24 {
            // v16: Exact empirical Turn-1 mean from 38 live 106702 runs (sum=771, Wit=123!)
            const BASE_106702: [i32; 5] = [118, 160, 231, 139, 123];
            for i in 0..5 {
                let jitter = self.rng.gen_range(-10..=12);
                self.stats[i] = (BASE_106702[i] + jitter).max(90);
            }
        } else {
            for i in 0..5 {
                let base = self.rng.gen_range(85..=112);
                let spark = self.rng.gen_range(20..=55);
                self.stats[i] = base + spark;
            }
            let focus1 = if self.target_stats[1] >= 1000 { 1 } else { 2 };
            let focus2 = self.rng.gen_range(0..5);
            self.stats[focus1] += self.rng.gen_range(35..=65);
            self.stats[focus2] += self.rng.gen_range(20..=45);
        }

        self.fac_level = [1; 5];
        self.fac_points = [0; 5];
        self.fac_frag_total = [0; 5];
        self.pyramid = Pyramid::default();
        self.live_root_board = false;
        self.live_vol_race_grade = None;
        self.ramonu_tr_eff_override = None;

        self.g1_wins = 0;
        self.g23_wins = 0;
        self.red_anchors_hit = 0;
        self.train_fails = 0;
        self.bad_cond_turns = 0;
        self.hints_collected = 0;
        self.useful_hint_score = 0.0;
        self.ramonu_sp_spent = 0;
        self.ep_return = 0.0;

        self.generate_board();
    }

    /// Credit diminishing-returns effective SP value for a skill hint proc (models ~50% useful
    /// skill discounts / rating improvements vs ~50% duplicate or off-meta hints, without inflating
    /// raw `obs` `skill_points`).
    #[inline]
    fn add_hint_value(&mut self, base_effective_sp: f32) {
        // v19: softer decay & higher cap (950) so B3-B5 Blue bursts keep rewarding skill discounts!
        let decay = 1.0 / (1.0 + 0.025 * self.hints_collected as f32);
        self.useful_hint_score = (self.useful_hint_score + base_effective_sp * decay).min(950.0);
        self.hints_collected += 1;
    }

    #[inline]
    pub fn has_bad_cond(&self) -> bool {
        self.practice_poor || self.skin_outbreak || self.night_owl || self.other_bad_cond
    }

    #[inline]
    pub fn is_summer(&self) -> bool {
        is_summer_turn(self.turn)
    }

    #[inline]
    pub fn is_mandatory_race(&self) -> bool {
        self.turn >= 1 && self.turn <= MAX_TURNS && self.mandatory_races[self.turn as usize]
    }

    #[inline]
    pub fn is_scheduled_race(&self) -> bool {
        self.turn >= 1 && self.turn <= MAX_TURNS && self.scheduled_races[self.turn as usize]
    }

    #[inline]
    pub fn best_vol_race_grade(&self) -> f32 {
        if let Some(g) = self.live_vol_race_grade {
            return g;
        }
        if self.preset == CareerPreset::SatonoDiamondCm24 {
            satono_vol_race_grade(self.turn)
        } else {
            calendar_best_vol_race_grade(self.turn)
        }
    }

    /// True if an upcoming fan gate (`need_fan_count` or `kind == 3` fan goal) is currently unmet
    /// within the next 10 turns AND an eligible voluntary race is available on `self.turn`!
    #[inline]
    pub fn needs_fan_race_now(&self) -> bool {
        if self.turn < 13 || self.turn >= MAX_TURNS || self.is_summer() || self.is_mandatory_race() {
            return false;
        }
        if self.best_vol_race_grade() <= 0.0 {
            return false;
        }
        let max_t = (self.turn + 10).min(MAX_TURNS) as usize;
        for t in ((self.turn + 1) as usize)..=max_t {
            if self.fan_gates[t] > self.fans {
                return true;
            }
        }
        false
    }

    /// Returns `(turns_left, deficit, backup_race_turns_left)` for the earliest unmet fan gate.
    #[inline]
    pub fn next_unmet_fan_gate(&self) -> Option<(i32, i32, usize)> {
        if self.turn < 13 || self.turn >= MAX_TURNS {
            return None;
        }
        for t in ((self.turn + 1) as usize)..=(MAX_TURNS as usize) {
            if self.fan_gates[t] > self.fans {
                let deadline = t as i32;
                let mut backups = 0usize;
                for ft in (self.turn + 1)..deadline {
                    if is_summer_turn(ft) || self.mandatory_races[ft as usize] {
                        continue;
                    }
                    let gr = if self.preset == CareerPreset::SatonoDiamondCm24 {
                        satono_vol_race_grade(ft)
                    } else {
                        calendar_best_vol_race_grade(ft)
                    };
                    if gr > 0.0 {
                        backups += 1;
                    }
                }
                return Some((deadline - self.turn, self.fan_gates[t] - self.fans, backups));
            }
        }
        None
    }

    /// Observation-normalized effective facility level (1..=5, for obs.rs compatibility)
    #[inline]
    pub fn eff_fac_level(&self, f: usize) -> i32 {
        if self.is_summer() || self.pyramid.active_goddess == Color::Red {
            5
        } else {
            self.fac_level[f].clamp(1, 5)
        }
    }

    /// Exact facility level table index `0..=5` (P1-2):
    /// `0..=4` = Lv1..Lv5 (Lv5 in Summer), `5` = Darley Arabian Red Wisdom ("Lv6" = Lv5 + 1)!
    #[inline]
    pub fn eff_fac_level_idx(&self, f: usize) -> usize {
        if self.pyramid.active_goddess == Color::Red {
            5 // Beyond Lv5 ("Lv6")
        } else if self.is_summer() {
            4 // Lv5
        } else {
            (self.fac_level[f].clamp(1, 5) - 1) as usize
        }
    }

    /// Exact additive Race Bonus from the 5 Stat cards (`30137` Progenitors has 0% Race Bonus — P0-6!)
    #[inline]
    pub fn total_deck_race_bonus(&self) -> f32 {
        let mut sum = 0.0f32;
        for c in &self.deck {
            sum += c.race_bonus;
        }
        sum
    }

    /// Universal helper applying official >1200 stat gain halving rule to ALL stat additions (P1-3).
    #[inline]
    fn add_stat_halved(&mut self, s: usize, raw: i32) {
        let eff = halved_over_1200(self.stats[s], raw, self.caps[s]);
        self.stats[s] = (self.stats[s] + eff).min(self.caps[s]);
    }

    /// v18 Exact Lehan Kofi / GM Point-Based Facility Leveling:
    /// Every 12 points = +1 facility level (Lv1..Lv5).
    /// - Training click: +2 pts | Matching stat fragment: +1 pt (+1 extra every 5 frags) | GM race win: +8 pts all!
    #[inline]
    fn update_fac_levels(&mut self) {
        for f in 0..5 {
            self.fac_level[f] = (1 + self.fac_points[f] / 12).min(5);
        }
    }

    #[inline]
    fn add_shards_and_fac_pts(&mut self, color: Color, frag_type: u8, count: u8) {
        // v20 Fix: Never award phantom facility points when the pyramid is already full (8/8)
        // or a burst is active (0 shards are collected in-game!). Fixes +0.5..0.8 facility level drift.
        if color == Color::None
            || count == 0
            || self.pyramid.bottom_count >= 8
            || self.pyramid.ready_burst != Color::None
            || self.pyramid.active_goddess != Color::None
        {
            return;
        }
        let ft = frag_type as usize;
        if ft < 5 {
            let space = (8 - self.pyramid.bottom_count).min(count);
            for _ in 0..space {
                self.fac_frag_total[ft] += 1;
                self.fac_points[ft] += 1;
                if self.fac_frag_total[ft] % 5 == 0 {
                    self.fac_points[ft] += 1;
                }
            }
            self.update_fac_levels();
        }
        self.pyramid.add_shards_n(color, frag_type, count, &mut self.rng);
    }

    /// Generate fresh support card placements (exact Absence=50 weights, P2-1),
    /// shard colors (starting Turn 3, P1-1), and compute live board preview numbers.
    pub fn generate_board(&mut self) {
        for f in 0..5 {
            self.board[f].partner_mask = 0;
            self.board[f].hint_mask = 0;
            self.board[f].has_ancestors = false;
            self.board[f].partners_count = 0;
            self.board[f].unbonded_partners = 0;
            self.board[f].rainbow_count = 0;
        }

        // v20 Live-Verified Fix (52/52 live mandatory race turns): On mandatory career/GM race turns
        // (T12, T31, T34, T44, T48, T54, T56, T67, T68, T72, T78), the live server sends 0 training
        // partners and 0 hints on all 5 facilities! Matching this eliminates the 100% OOD shift on T48/T72/T78.
        if !self.is_mandatory_race() {
            let blue_lv = self.pyramid.goddess_levels[1].clamp(0, 5) as usize;
            let hint_mult = 1.0 + GODOLPHIN_HINT_BONUS[blue_lv];

            // Exact Support Card Placement: 5*100 facilities + 50 absence + specialty_priority (P2-1)
            // v15: Also pre-roll visible `!` hint icons (`tips_event_partner_array`) BEFORE click!
            for (idx, card) in self.deck.iter().enumerate() {
                let total_w = 550.0 + card.specialty_priority;
                let mut r = self.rng.gen_range(0.0..total_w);
                if r < 50.0 {
                    continue; // Absent
                }
                r -= 50.0;
                let mut chosen = 4usize;
                for f in 0..5 {
                    let w = 100.0 + if f == card.specialty { card.specialty_priority } else { 0.0 };
                    if r < w {
                        chosen = f;
                        break;
                    }
                    r -= w;
                }
                let fb = &mut self.board[chosen];
                fb.partner_mask |= 1u8 << idx;
                fb.partners_count += 1;
                if card.bond < 80 {
                    fb.unbonded_partners += 1;
                }
                // v19: Godolphin Barb (Blue) Hint Rate Up (+20/+25/+30/+33/+35%) visibly increases `!`
                // icons across the board -> +5 extra Bond + skill hints on click!
                let tip_prob = (card.hint_rate * hint_mult + 0.18 * GODOLPHIN_HINT_BONUS[blue_lv])
                    .clamp(0.0, 0.50) as f64;
                if self.rng.gen_bool(tip_prob) {
                    fb.hint_mask |= 1u8 << idx;
                }
            }

            // Place 30137 Progenitors & Guides (Group card): empirical 69.4% uniform across 5 facilities
            if self.rng.gen_bool(0.694) {
                let f = self.rng.gen_range(0..5);
                let fb = &mut self.board[f];
                fb.has_ancestors = true;
                fb.partners_count += 1;
                if !self.anc_unlocked {
                    fb.unbonded_partners += 1;
                }
            }
        }

        // v18 Exact Lehan Kofi Double-Fragment Drop Rates:
        // Target (mandatory) races = 100%, Non-Wit rainbows = 100%, Wit rainbow = 40%,
        // Normal optional races / Rest / Outing = 20%, Non-Passion Ancestor click = 40%!
        self.wit_double_roll = self.rng.gen_bool(0.40);
        for f in 0..5 {
            self.board[f].shard = if self.turn >= 3 {
                Shard {
                    color: self.rng.gen_range(1..=3) as u8,
                    stat_type: self.rng.gen_range(0..6) as u8,
                    is_double: false,
                }
            } else {
                Shard::default()
            };
        }
        self.rest_shard = roll_non_training_shard(&mut self.rng, self.turn, 0.20);
        self.outing_shard = roll_non_training_shard(&mut self.rng, self.turn, 0.20);
        let race_double_prob = if self.is_mandatory_race() { 1.0 } else { 0.20 };
        self.race_shard = roll_non_training_shard(&mut self.rng, self.turn, race_double_prob);

        self.recompute_board_numbers();
    }

    /// Recompute exact training preview stats, SP, energy deltas, fail rates, rainbows, & causal 2x shards.
    /// Implements exact P0-1, P0-2, P0-5, P0-6, P1-1, P1-2, P1-3, P2-2 formulas!
    pub fn recompute_board_numbers(&mut self) {
        let red_lv = self.pyramid.goddess_levels[0].clamp(0, 5) as usize;
        let blue_lv = self.pyramid.goddess_levels[1].clamp(0, 5) as usize;
        let yellow_lv = self.pyramid.goddess_levels[2].clamp(0, 5) as usize;

        // v14 Exact Cygames Grand Masters Training Formula (verified to the integer against 750+ live
        // 106702 packets in `s5.jsonl`, `master.mdb`, and `uma.guide`):
        // 1) `params_inc_dec_info_array` (live packet preview -> `fb.gains`, `fb.sp_gain`, `obs[72..152]`):
        //    ONLY includes `(base + card_stat_bonus) * friendship * mood * card_tr_eff * partner * growth`
        //    (NO slate crystal bonus and NO Goddess Training Effectiveness!).
        // 2) Actual execution (`fb.actual_gains`, `fb.actual_sp_gain` -> applied in `execute_training`):
        //    `floor((raw_preview + 14_node_slate_bonus) * (1 + GODDESS_TR_EFF[R] + GODDESS_TR_EFF[B] + GODDESS_TR_EFF[Y]))`
        //    then >1200 soft-cap halved!
        let yellow_active = self.pyramid.active_goddess == Color::Yellow;
        let goddess_tr_eff_mult = 1.0
            + GODDESS_TR_EFF[red_lv]
            + GODDESS_TR_EFF[blue_lv]
            + GODDESS_TR_EFF[yellow_lv];
        // v16: Darley Red energy reduction is a PERMANENT passive on every training turn (verified live
        // on Run #123 T18-T20: -19e preview -> -17e actual at R1 with act=-!), NOT shown in packet preview!
        let darley_en_red = DARLEY_ENERGY_RED[red_lv];

        let passion_on = self.anc_passion_turns > 0;
        let mood_base = (self.mood - 3) as f32 * 0.10; // exact {-0.20, -0.10, 0.0, +0.10, +0.20}

        for f in 0..5 {
            let lv_idx = self.eff_fac_level_idx(f);
            let base = FAC_BASE_GAINS[f][lv_idx];
            let mask = self.board[f].partner_mask;
            let has_anc = self.board[f].has_ancestors;
            let n_partners = (self.board[f].partners_count + self.board[f].extra_npc_partners) as f32;

            let mut friendship_mult = 1.0f32;
            let mut sum_tr_eff = 0.0f32;
            let mut sum_mood_eff = 0.0f32;
            let mut stat_bonus = [0.0f32; 5];
            let mut sp_bonus = 0.0f32;
            let mut card_en_mult = 1.0f32;
            let mut card_fail_mult = 1.0f32;
            let mut wit_recov_bonus = 0i32;
            let mut rainbow_cnt = 0u8;

            for (idx, card) in self.deck.iter().enumerate() {
                if (mask & (1u8 << idx)) != 0 {
                    let mut tr_eff = card.training_eff;
                    if card.is_ramonu_unique {
                        if let Some(ov) = self.ramonu_tr_eff_override {
                            tr_eff += ov;
                        } else if self.turn >= 32 {
                            // 30134 Mejiro Ramonu: player buys 5 Velocity skills right after First Inspiration (T31->T32)
                            // -> 0% TrEff for turn <= 31, +20% TrEff for turn >= 32!
                            tr_eff += 0.20;
                        }
                    }
                    sum_tr_eff += tr_eff;
                    sum_mood_eff += card.mood_eff;
                    card_en_mult *= 1.0 - card.energy_cost_red;
                    card_fail_mult *= 1.0 - card.failure_prot;

                    // P0-1: Yellow Wisdom forces EVERY Stat card on facility into Friendship Training!
                    let is_rainbow = yellow_active || (card.specialty == f && card.bond >= 80);
                    if is_rainbow {
                        friendship_mult *= 1.0 + card.friendship_bonus;
                        sum_mood_eff += card.rainbow_mood_eff; // 30127 Spec Week: +60% Mood Eff on rainbow!
                        rainbow_cnt += 1;
                        if f == 4 {
                            wit_recov_bonus += card.wit_friendship_recov; // 30134 Ramonu: +5!
                        }
                    }
                    for s in 0..5 {
                        stat_bonus[s] += card.stat_bonus[s];
                    }
                    sp_bonus += card.sp_bonus;
                }
            }

            // P0-6: Exact 30137 Progenitors & Guides (Group card):
            // +10% TrEff, Spd+1/Sta+1/Pow+1, 20% Friend (in Passion or Yellow),
            // Bond 100 unique: x1.10 Friend (32% eff), +15% MoodEff, +1 SP; +2 Wit Recov; 0% EnRed/FailProt!
            if has_anc {
                sum_tr_eff += 0.10;
                stat_bonus[0] += 1.0;
                stat_bonus[1] += 1.0;
                stat_bonus[2] += 1.0;
                let full_bond = self.anc_bond >= 100;
                if full_bond {
                    sum_mood_eff += 0.15;
                    sp_bonus += 1.0;
                }
                if yellow_active || passion_on {
                    friendship_mult *= if full_bond { 1.32 } else { 1.20 };
                    rainbow_cnt += 1;
                    if f == 4 {
                        wit_recov_bonus += 2;
                    }
                }
            }

            // P0-6: Exact Mood formula: 1 + mood_base * (1 + sum_mood_eff)
            let mood_mult = 1.0 + mood_base * (1.0 + sum_mood_eff);
            let tr_eff_mult = 1.0 + sum_tr_eff;
            let partner_mult = 1.0 + 0.05 * n_partners;

            let mut gains = [0i32; 5];
            let mut actual_gains = [0i32; 5];
            for s in 0..5 {
                if base[s] > 0.0 {
                    // v19 Slow Metabolism physics (`other_bad_cond`): zeroes Speed stat gain on Speed training!
                    if self.other_bad_cond && f == 0 && s == 0 {
                        gains[s] = 0;
                        actual_gains[s] = 0;
                        continue;
                    }
                    let growth_mult = 1.0 + self.growth_rates[s] as f32 / 100.0;
                    // 1) Packet preview (`params_inc_dec_info_array`): base + card stat bonus only!
                    let preview_val = (base[s] + stat_bonus[s])
                        * friendship_mult
                        * mood_mult
                        * tr_eff_mult
                        * partner_mult
                        * growth_mult;
                    let raw_preview = (preview_val.floor() as i32).clamp(0, 100);
                    gains[s] = halved_over_1200(self.stats[s], raw_preview, self.caps[s]);

                    // 2) Actual post-click gain: (raw_preview + 14-node slate flat * blue_2x) * (1 + sum(GODDESS_TR_EFF))
                    // v20: Allow mega-rainbows up to 150 pre-halving (instead of truncating at 100 before >1200 halving!)
                    let frag_mult = if self.pyramid.active_goddess == Color::Blue { 2.0 } else { 1.0 };
                    let frag_flat = self.pyramid.stat_fragment_bonus(s) as f32 * frag_mult;
                    let actual_raw = (((raw_preview as f32) + frag_flat) * goddess_tr_eff_mult)
                        .floor() as i32;
                    actual_gains[s] =
                        halved_over_1200(self.stats[s], actual_raw.clamp(0, 150), self.caps[s]);
                }
            }

            // P2-2 / v14 / v18: Exact SP preview (packet) & actual SP (with 2x Blue SP slate + Goddess TrEff)
            let sp_preview_val =
                (5.0 + sp_bonus) * friendship_mult * mood_mult * tr_eff_mult * partner_mult;
            let sp_gain = (sp_preview_val.floor() as i32).clamp(1, 100);
            let sp_frag_mult = if self.pyramid.active_goddess == Color::Blue { 2.0 } else { 1.0 };
            let sp_frag = self.pyramid.sp_fragment_bonus() as f32 * sp_frag_mult;
            let actual_sp_gain = (((sp_gain as f32) + sp_frag) * goddess_tr_eff_mult)
                .floor()
                .clamp(1.0, 100.0) as i32;

            // P0-5 & P0-6 & v16: Preview energy (no Darley passive, matches live packet!) vs
            // actual post-click energy (with permanent passive Darley Red Energy Reduction).
            let base_en = FAC_BASE_ENERGY[f][lv_idx];
            let (energy_delta, actual_energy_delta) = if f == 4 {
                let rec = (base_en + wit_recov_bonus).min(20);
                (rec, rec)
            } else {
                let preview_cost = (-base_en) as f32 * card_en_mult;
                let actual_cost = (-base_en) as f32 * (1.0 - darley_en_red) * card_en_mult;
                (
                    -(preview_cost.floor() as i32).max(1),
                    -(actual_cost.floor() as i32).max(1),
                )
            };

            // P0-6: Exact Failure Protection (Fukukitaru 10%, Progenitors 0%!) + Practice Perfect (-2%)
            let mut fail_pct = calc_fail_pct_v3(
                f,
                self.vital,
                self.max_vital,
                self.practice_poor,
                card_fail_mult,
            );
            if self.practice_perfect && fail_pct > 0 {
                fail_pct = (fail_pct - 2).max(0);
            }

            // P1-1 & P0-1: Causal 2x double shards on Rainbow Training (T3+):
            // Non-Wit rainbow = 100% 2x; Wit rainbow = 50% 2x; non-rainbow = 1x!
            let is_double = if self.turn >= 3 && rainbow_cnt > 0 {
                if f == 4 {
                    self.wit_double_roll
                } else {
                    true
                }
            } else {
                false
            };

            let fb = &mut self.board[f];
            fb.gains = gains;
            fb.sp_gain = sp_gain;
            fb.actual_gains = actual_gains;
            fb.actual_sp_gain = actual_sp_gain;
            fb.energy_delta = energy_delta;
            fb.actual_energy_delta = actual_energy_delta;
            fb.fail_pct = fail_pct;
            fb.rainbow_count = rainbow_cnt;
            fb.shard.is_double = is_double;
        }
    }

    /// Compute the 11-element legal action mask (1=legal, 0=illegal) per SPEC.md Section 2.
    pub fn action_mask(&self) -> [u8; NUM_ACTIONS] {
        let mut mask = [0u8; NUM_ACTIONS];

        if self.pyramid.ready_burst != Color::None && self.pyramid.active_goddess == Color::None {
            mask[ACT_WISDOM as usize] = 1;
        }

        if self.is_mandatory_race() {
            mask[ACT_RACE as usize] = 1;
            return mask;
        }

        for f in 0..5 {
            mask[f] = 1;
        }

        let summer = self.is_summer();
        let sched = self.is_scheduled_race();
        let grade = self.best_vol_race_grade();
        let fan_emergency = self
            .next_unmet_fan_gate()
            .map(|(tl, _, backups)| backups == 0 || tl <= 3)
            .unwrap_or(false);
        // v6+P0: Block 3rd+ consecutive optional races (Skin Outbreak / Mood -1 fatigue trap!)
        // unless it's a last-chance fan-gate survival turn or a scheduled Parent G1.
        let consec_ok =
            self.consecutive_races < 2 || fan_emergency || (self.mode_parent && sched);

        // Active Goddess Wisdom bursts on non-mandatory turns:
        // - Blue (2x crystal) & Yellow (forced rainbows) are training-only bursts (except
        //   last-chance fan-gate survival).
        // - Red (+35% Race Bonus, +50 EN, Mood -> Great, Lv6 Training) boosts BOTH Training AND
        //   G1/Scheduled/Fan-Emergency Races! Still mask out Rest/Outing/Infirmary/Wisdom so Red
        //   is never wasted on non-action turns.
        match self.pyramid.active_goddess {
            Color::Blue | Color::Yellow => {
                if fan_emergency && self.turn >= 13 && !summer && grade > 0.0 {
                    mask[ACT_RACE as usize] = 1;
                }
                return mask;
            }
            Color::Red => {
                let allow_unsched_g1 = !self.strict_schedule && grade >= 0.99;
                if self.turn >= 13
                    && consec_ok
                    && (sched
                        || (!summer
                            && self.turn <= 72
                            && (allow_unsched_g1 || (fan_emergency && grade > 0.0))))
                {
                    mask[ACT_RACE as usize] = 1;
                }
                return mask;
            }
            Color::None => {}
        }

        // v19: Cap `ACT_REST` legality at `< 68%` energy (except Summer with bad cond), stopping
        // wasteful `70-71 HP` Rest clicks over `1-2p` Blue/Ancestors Wit!
        if self.vital * 100 < self.max_vital.max(100) * 68 || (summer && self.has_bad_cond()) {
            mask[ACT_REST as usize] = 1;
        }

        if !summer {
            if self.anc_unlocked && self.anc_dates_remaining > 0 {
                mask[ACT_OUTING_PAL as usize] = 1;
            }
            mask[ACT_OUTING_SOLO as usize] = 1;
            if self.has_bad_cond() {
                mask[ACT_INFIRMARY as usize] = 1;
            }
        }

        if self.turn >= 13 && consec_ok {
            let need_fans = self.needs_fan_race_now() || fan_emergency;
            let vol_ok = if self.mode_parent && !sched && !need_fans {
                // P1: In parent_farmer, never detour to unscheduled G2/G3 once fans are met (G1 only!).
                // When the user set an explicit race schedule (`strict_schedule`), respect it and
                // do not inject unscheduled voluntary G1s on top of their schedule.
                !self.strict_schedule && !summer && self.turn <= 72 && grade >= 0.99
            } else {
                !summer && grade > 0.0
            };
            if sched || vol_ok {
                mask[ACT_RACE as usize] = 1;
            }
        }

        mask
    }

    /// Execute one action. Action 10 (`wisdom`) is a 0-turn free action (does NOT advance `turn`).
    pub fn step(&mut self, raw_action: u8) -> (f32, bool, [f32; INFO_DIM]) {
        let mask = self.action_mask();
        let action = if (raw_action as usize) < NUM_ACTIONS && mask[raw_action as usize] == 1 {
            raw_action
        } else {
            mask.iter()
                .position(|&m| m == 1)
                .unwrap_or(ACT_REST as usize) as u8
        };

        if action == ACT_WISDOM {
            let r = self.execute_wisdom();
            self.ep_return += r;
            return (r, false, [0.0; INFO_DIM]);
        }

        let mut reward = 0.0f32;

        if let Some(base) = self.crn_seed {
            self.rng = seed_phase(base, self.turn, 10 + action as u64);
        }

        match action {
            0..=4 => reward += self.execute_training(action as usize),
            ACT_REST => reward += self.execute_rest(),
            ACT_OUTING_PAL => reward += self.execute_pal_outing(),
            ACT_OUTING_SOLO => reward += self.execute_solo_outing(),
            ACT_INFIRMARY => reward += self.execute_infirmary(),
            ACT_RACE => reward += self.execute_race(),
            _ => {}
        }

        // Automatic post-turn GM Scenario Races on T24 (Growth Race), T48 (WBC), T72 (SWBC)
        if self.turn == 24 || self.turn == 48 || self.turn == 72 {
            if let Some(base) = self.crn_seed {
                self.rng = seed_phase(base, self.turn, 20);
            }
            reward += self.execute_post_turn_gm_race();
        }

        // v14 Pure-Physics Slate Holding: ZERO artificial ready-burst hold penalty!
        // Holding an 8/8 slate already carries natural opportunity cost (0 new shards earned ->
        // slower Goddess levels & FCM 3/3/3), allowing RL to burst fast early for tempo and
        // intentionally hold god-tier stacked slates (e.g. +12..20 SPD/STA/WIT) in Senior Year!

        // Clear active Goddess burst & preserved fragment bonuses at end of turn
        self.pyramid.clear_active_burst();

        // Tick bad conditions (v18 Pure Physics: ZERO artificial per-turn shaping tax;
        // real Night Owl -10 HP/-1 Mood, Skin Outbreak -1 Mood, Practice Poor +2% fail speak for themselves!)
        if self.has_bad_cond() {
            if let Some(base) = self.crn_seed {
                self.rng = seed_phase(base, self.turn, 25);
            }
            self.bad_cond_turns += 1;
            if self.night_owl && self.rng.gen_bool(0.20) {
                self.vital = (self.vital - 10).max(0);
                self.mood = (self.mood - 1).max(1);
            }
            if self.skin_outbreak && self.rng.gen_bool(0.22) {
                self.mood = (self.mood - 1).max(1);
            }
        }

        if self.anc_passion_turns > 0 {
            self.anc_passion_turns -= 1;
        }

        self.turn += 1;
        self.live_root_board = false;
        self.live_vol_race_grade = None;
        if self.turn == 32 {
            // Crossing T31->T32 First Inspiration in a pre-T32 rollout unlocks standard post-T32 Ramonu skills.
            // Never wipes out a live `turn >= 32` Ramonu override (stepping from >=32 never lands on 32).
            self.ramonu_tr_eff_override = None;
        }

        // v4 Real Umamusume Fan-Gate Check: entering a mandatory race / fan-goal turn with
        // fewer fans than `need_fan_count` IMMEDIATELY fails & ends the career!
        if self.turn <= MAX_TURNS {
            let need_fans = self.fan_gates[self.turn as usize];
            if need_fans > 0 && self.fans < need_fans {
                self.fan_gate_failed = true;
                reward -= 18.0;
                self.ep_return += reward;

                let mut info = [0.0f32; INFO_DIM];
                for i in 0..5 {
                    info[i] = self.stats[i] as f32;
                }
                info[5] = self.skill_points as f32;
                info[6] = self.pyramid.goddess_levels[0] as f32;
                info[7] = self.pyramid.goddess_levels[1] as f32;
                info[8] = self.pyramid.goddess_levels[2] as f32;
                info[9] = self.g1_wins as f32;
                info[10] = self.red_anchors_hit as f32;
                info[11] = self.train_fails as f32;
                info[12] = self.bad_cond_turns as f32;
                info[13] = if self.mode_parent { 1.0 } else { 0.0 };
                info[14] = 0.0; // Career failed!
                info[15] = self.ep_return;

                return (reward, true, info);
            }
        }

        if self.turn > MAX_TURNS {
            let total_earned_sp = self.skill_points + self.ramonu_sp_spent;
            let mut term = compute_terminal_reward(
                self.mode_parent,
                &self.stats,
                &self.target_stats,
                &self.caps,
                total_earned_sp,
                self.useful_hint_score,
                &self.pyramid.goddess_levels,
                &self.target_goddess,
                self.g1_wins,
                self.g23_wins,
            );
            // v15c: Progenitors & Guides Date #5 Gold Skill is evaluated ONLY at terminal (turn > MAX_TURNS)!
            // Putting the +1.60/+0.60 completion bonus at terminal instead of inside execute_pal_outing()
            // eliminates gamma=0.995 discounting bias (so Date #5 on T75 has identical discounted value to T35
            // -> ZERO incentive to rush dates in Junior Year, while still finishing all 5 dates ~100%!).
            if self.anc_dates_remaining == 0 {
                term += if self.mode_parent { 0.60 } else { 1.60 };
            } else if !self.mode_parent {
                term -= 0.80 * self.anc_dates_remaining as f32;
            }
            reward += term;
            self.ep_return += reward;

            let mut info = [0.0f32; INFO_DIM];
            for i in 0..5 {
                info[i] = self.stats[i] as f32;
            }
            info[5] = total_earned_sp as f32;
            info[6] = self.pyramid.goddess_levels[0] as f32;
            info[7] = self.pyramid.goddess_levels[1] as f32;
            info[8] = self.pyramid.goddess_levels[2] as f32;
            info[9] = self.g1_wins as f32;
            info[10] = self.red_anchors_hit as f32;
            info[11] = self.train_fails as f32;
            info[12] = self.bad_cond_turns as f32;
            info[13] = if self.mode_parent { 1.0 } else { 0.0 };
            info[14] = compute_target_hit_frac(&self.stats, &self.target_stats);
            info[15] = self.ep_return;

            return (reward, true, info);
        }

        if let Some(base) = self.crn_seed {
            self.rng = seed_phase(base, self.turn, 30);
        }
        self.apply_turn_start_events();
        if let Some(base) = self.crn_seed {
            self.rng = seed_phase(base, self.turn, 40);
        }
        self.generate_board();

        self.ep_return += reward;
        (reward, false, [0.0; INFO_DIM])
    }

    /// Recompute ONLY `actual_gains`, `actual_sp_gain`, and `fail_pct` after popping Blue Wisdom
    /// on a live reconstructed root turn, preserving exact live server preview `gains`/`sp_gain`
    /// (Director/Reporter +5%, Practice Perfect, exact non-Satono cards) so `ACT_WISDOM` vs
    /// non-wisdom root MCTS branches have zero synthetic preview drift.
    fn recompute_live_root_after_blue(&mut self, was_practice_poor: bool) {
        let red_lv = self.pyramid.goddess_levels[0].clamp(0, 5) as usize;
        let blue_lv = self.pyramid.goddess_levels[1].clamp(0, 5) as usize;
        let yellow_lv = self.pyramid.goddess_levels[2].clamp(0, 5) as usize;
        let goddess_tr_eff_mult = 1.0
            + GODDESS_TR_EFF[red_lv]
            + GODDESS_TR_EFF[blue_lv]
            + GODDESS_TR_EFF[yellow_lv];
        let frag_mult = 2.0f32;
        for f in 0..5 {
            let mut fb = self.board[f];
            for s in 0..5 {
                if fb.gains[s] > 0 {
                    let cur = self.stats[s];
                    let raw_preview = if cur >= 1200 {
                        (fb.gains[s] * 2).min(100)
                    } else if cur + fb.gains[s] <= 1200 {
                        fb.gains[s]
                    } else {
                        let below = 1200 - cur;
                        let above = fb.gains[s] - below;
                        (below + above * 2).min(100)
                    };
                    let frag_flat = self.pyramid.stat_fragment_bonus(s) as f32 * frag_mult;
                    let actual_raw = (((raw_preview as f32) + frag_flat) * goddess_tr_eff_mult)
                        .floor() as i32;
                    fb.actual_gains[s] =
                        halved_over_1200(cur, actual_raw.clamp(0, 150), self.caps[s]);
                }
            }
            let sp_frag = self.pyramid.sp_fragment_bonus() as f32 * frag_mult;
            if fb.sp_gain > 0 {
                fb.actual_sp_gain = (((fb.sp_gain as f32) + sp_frag) * goddess_tr_eff_mult)
                    .floor()
                    .clamp(1.0, 100.0) as i32;
            }
            if was_practice_poor && fb.fail_pct > 0 {
                fb.fail_pct = (fb.fail_pct - 2).max(0);
            }
            self.board[f] = fb;
        }
    }

    /// Exact GameTora Goddess Wisdom activation (0-turn free action, v18 Pure Physics = 0.0 shaping!):
    /// - Red (Darley Arabian): +50 Energy, Mood -> Great (5), pushes all 5 facilities to Lv6, +35% Race Bonus!
    /// - Blue (Godolphin Barb): doubles fragment bonuses, triggers +20..25 SP / +5 Bond / Hint per card on training!
    /// - Yellow (Byerley Turk): forces EVERY Stat & Group card on facility into Friendship Training + 2x shards!
    fn execute_wisdom(&mut self) -> f32 {
        let burst = self.pyramid.pop_burst();
        match burst {
            Color::Red => {
                self.vital = (self.vital + 50).min(self.max_vital);
                self.mood = 5;
                self.recompute_board_numbers();
            }
            Color::Blue => {
                // Real Godolphin Barb: cures all negative status conditions on activation!
                let was_pp = self.practice_poor;
                self.practice_poor = false;
                self.skin_outbreak = false;
                self.night_owl = false;
                self.other_bad_cond = false;
                if self.live_root_board {
                    self.recompute_live_root_after_blue(was_pp);
                } else {
                    self.recompute_board_numbers();
                }
            }
            Color::Yellow => {
                if self.live_root_board {
                    let old_board = self.board;
                    self.recompute_board_numbers();
                    // Preserve exact live server preview on any facility where Yellow added ZERO
                    // new rainbows (e.g. empty 0p or already-rainbow/Passion facility), updating
                    // only actual Goddess TrEff & 2x shard so zero synthetic drift biases MCTS!
                    let red_lv = self.pyramid.goddess_levels[0].clamp(0, 5) as usize;
                    let blue_lv = self.pyramid.goddess_levels[1].clamp(0, 5) as usize;
                    let yellow_lv = self.pyramid.goddess_levels[2].clamp(0, 5) as usize;
                    let goddess_tr_eff_mult = 1.0
                        + GODDESS_TR_EFF[red_lv]
                        + GODDESS_TR_EFF[blue_lv]
                        + GODDESS_TR_EFF[yellow_lv];
                    for f in 0..5 {
                        if self.board[f].rainbow_count == old_board[f].rainbow_count {
                            let new_double = self.board[f].shard.is_double;
                            let mut fb = old_board[f];
                            fb.shard.is_double = new_double;
                            for s in 0..5 {
                                if fb.gains[s] > 0 {
                                    let cur = self.stats[s];
                                    let raw_preview = if cur >= 1200 {
                                        (fb.gains[s] * 2).min(100)
                                    } else if cur + fb.gains[s] <= 1200 {
                                        fb.gains[s]
                                    } else {
                                        let below = 1200 - cur;
                                        let above = fb.gains[s] - below;
                                        (below + above * 2).min(100)
                                    };
                                    let frag_flat = self.pyramid.stat_fragment_bonus(s) as f32;
                                    let actual_raw = (((raw_preview as f32) + frag_flat)
                                        * goddess_tr_eff_mult)
                                        .floor() as i32;
                                    fb.actual_gains[s] = halved_over_1200(
                                        cur,
                                        actual_raw.clamp(0, 150),
                                        self.caps[s],
                                    );
                                }
                            }
                            if fb.sp_gain > 0 {
                                let sp_frag = self.pyramid.sp_fragment_bonus() as f32;
                                fb.actual_sp_gain = (((fb.sp_gain as f32) + sp_frag)
                                    * goddess_tr_eff_mult)
                                    .floor()
                                    .clamp(1.0, 100.0) as i32;
                            }
                            self.board[f] = fb;
                        }
                    }
                } else {
                    self.recompute_board_numbers();
                }
            }
            Color::None => {}
        }
        0.0
    }

    fn execute_training(&mut self, f: usize) -> f32 {
        self.consecutive_races = 0;
        let fb = self.board[f];

        // Real Umamusume Slacker / Severe Bad-Condition physics: `other_bad_cond` (Slacker,
        // Slow Metabolism, Migraine) has a ~20% chance to skip training completely (0 stats,
        // 0 SP, 0 shards, 0 bond) so MCTS accurately values curing it at the Infirmary.
        if self.other_bad_cond && self.rng.gen_bool(0.20) {
            return 0.0;
        }

        // Fail check (v13 Pure-Physics Failure: ZERO artificial extra shaping penalties!
        // Real in-game failure consequences — lost turn, lost stats/mood/Practice Poor, lost shard/bond —
        // naturally price 10-25% rainbow gambles by true EV instead of double-counting fear!)
        if fb.fail_pct > 0 && self.rng.gen_range(0..100) < fb.fail_pct {
            self.train_fails += 1;
            if f == 4 {
                // Wit fail: -5 Energy only, no stat/mood/condition penalty
                self.vital = (self.vital - 5).max(0);
                return 0.0;
            }
            if fb.fail_pct < 20 {
                // Low fail (<20%, "Get Well Soon!" safe option): -5 stat, -1 mood, ~20% Practice Poor
                self.stats[f] = (self.stats[f] - 5).max(50);
                self.mood = (self.mood - 1).max(1);
                if self.rng.gen_bool(0.20) {
                    self.practice_poor = true;
                }
                return 0.0;
            } else {
                // High fail (>=20%, "Don't Overdo It!" / heavy fail): -10 to 3 stats, -2 mood, Practice Poor risk
                for k in 0..3 {
                    let s = (f + k) % 5;
                    self.stats[s] = (self.stats[s] - 10).max(50);
                }
                self.mood = (self.mood - 2).max(1);
                self.vital = (self.vital + 10).min(self.max_vital);
                if self.rng.gen_bool(0.35) {
                    self.practice_poor = true;
                }
                return 0.0;
            }
        }

        // Apply exact server execution gains: (preview + 14-node slate) * (1 + sum(GODDESS_TR_EFF)),
        // already >1200 halved!
        for s in 0..5 {
            if fb.actual_gains[s] > 0 {
                self.stats[s] = (self.stats[s] + fb.actual_gains[s]).min(self.caps[s]);
            }
        }
        self.skill_points += fb.actual_sp_gain;
        self.vital = (self.vital + fb.actual_energy_delta).clamp(0, self.max_vital);

        // v18 Exact Lehan Kofi GM Point-Based Facility Leveling (+2 pts per training click outside Summer)
        if !self.is_summer() {
            self.fac_points[f] += 2;
            self.update_fac_levels();
        }

        let blue_active = self.pyramid.active_goddess == Color::Blue;
        let blue_lv = self.pyramid.goddess_levels[1].clamp(0, 5) as usize;
        let blue_after_train_up = GODOLPHIN_GROUP_EVENT_BONUS[blue_lv];

        // P0-2 / v11 / v15 / v18 Exact Lehan Kofi Blue Burst Per-Card Bonuses:
        // SPD: +6Spd/+2Pow/+20SP | STA: +6Sta/+2Gut/+20SP | POW: +6Pow/+2Sta/+20SP |
        // GUT: +6Gut/+1Pow/+1Spd/+20SP | WIT: +6Wit/+25SP (+5 Bond & Hint per card!)
        if blue_active {
            let blue_lv_scale = 1.0 + 0.10 * blue_lv as f32;
            for idx in 0..5 {
                if (fb.partner_mask & (1u8 << idx)) != 0 {
                    let spec = self.deck[idx].specialty;
                    match spec {
                        0 => { self.add_stat_halved(0, 6); self.add_stat_halved(2, 2); self.skill_points += 20; }
                        1 => { self.add_stat_halved(1, 6); self.add_stat_halved(3, 2); self.skill_points += 20; }
                        2 => { self.add_stat_halved(2, 6); self.add_stat_halved(1, 2); self.skill_points += 20; }
                        3 => { self.add_stat_halved(3, 6); self.add_stat_halved(2, 1); self.add_stat_halved(0, 1); self.skill_points += 20; }
                        _ => { self.add_stat_halved(4, 6); self.skill_points += 25; }
                    }
                    self.add_hint_value(34.0 * self.deck[idx].hint_value * blue_lv_scale);
                    self.deck[idx].bond = (self.deck[idx].bond + 5).min(100);
                }
            }
            if fb.has_ancestors {
                self.skill_points += 20;
                self.add_hint_value(26.0 * blue_lv_scale);
                self.anc_bond = (self.anc_bond + 5).min(100);
                self.add_stat_halved(f, 6);
            }
        }

        // v15 Pre-Rolled Visible `!` Hint Resolution (`tips_event_partner_array`):
        // When `!blue_active`, if 1+ cards on this facility showed a `!` icon (`fb.hint_mask != 0`),
        // 1 of those `!` cards is guaranteed to fire (+5 extra Bond, +6 SP, +3 stat, card-weighted hint SP)!
        let mut chosen_hint_idx: Option<usize> = None;
        if !blue_active && fb.hint_mask != 0 {
            let mut cands = [0usize; 5];
            let mut cnt = 0usize;
            for idx in 0..5 {
                if (fb.hint_mask & (1u8 << idx)) != 0 {
                    cands[cnt] = idx;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let picked = cands[self.rng.gen_range(0..cnt)];
                chosen_hint_idx = Some(picked);
                self.skill_points += 6;
                self.add_hint_value(26.0 * self.deck[picked].hint_value);
                let spec = self.deck[picked].specialty;
                self.add_stat_halved(spec, 3);
            }
        }

        // Normal Bond gains (+7 base, +5 extra on the triggered `!` hint card!)
        for idx in 0..5 {
            if (fb.partner_mask & (1u8 << idx)) != 0 {
                let bond_add = 7 + if chosen_hint_idx == Some(idx) { 5 } else { 0 };
                self.deck[idx].bond = (self.deck[idx].bond + bond_add).min(100);
            }
        }

        let shaping = 0.0f32;
        let was_passion_on = self.anc_passion_turns > 0;
        let mut goddess_bonus_shard = false;

        // 30137 Progenitors & Guides bond, RNG unlock, Passion Zone & post-train bonus shard event:
        // - v16 Realistic RNG Unlock: Progenitors & Guides does NOT deterministically unlock on click #3
        //   (bond >= 38 -> 87% by T12 in v15c!). Real unlock fires probabilistically after training
        //   with them (~35-45% by T12, ~90% by T24, realistic tail to T25-28), with ZERO artificial
        //   +0.25 shaping reward — forcing realistic Junior Rest decisions instead of 1p Wit stalling!
        // - With Passion ON: ALWAYS grants +1 bonus shard (and refreshes/continues Passion).
        // - Without Passion: sometimes triggers (~32% * Godolphin passive, 100% under Blue) ->
        //   grants +1 bonus shard AND activates Pure Passion ONLY after initial unlock event (`anc_unlocked`)!
        if fb.has_ancestors {
            self.anc_bond = (self.anc_bond + 7).min(100);
            if !self.anc_unlocked && self.turn >= 4 {
                let base_unlock_p = if self.anc_bond >= 55 {
                    0.40
                } else if self.anc_bond >= 38 {
                    0.24
                } else {
                    0.14
                };
                let unlock_p = (base_unlock_p + 0.50 * blue_after_train_up).min(0.75) as f64;
                if self.rng.gen_bool(unlock_p) {
                    self.anc_unlocked = true;
                }
            }
            // v19 Exact Godolphin Barb (Blue) After-Training Event Chance Up (+20/+25/+30/+33/+35 pts):
            // 40% base -> 60% (B1) / 65% (B2) / 70% (B3) / 73% (B4) / 75% (B5)!
            let trig_prob = (0.40 + blue_after_train_up).min(0.85);
            if was_passion_on || blue_active || self.rng.gen_bool(trig_prob as f64) {
                goddess_bonus_shard = true;
                if self.anc_unlocked {
                    let dur = self.rng.gen_range(2..=3); // Guide: 2-3 turns Passion duration
                    self.anc_passion_turns = self.anc_passion_turns.max(dur);
                }
            }
        }

        // P1-1 / v14 / v18: Collect visible pre-rolled facility shards + exact GM facility fragment pts!
        if self.turn >= 3 {
            let fac_cnt: u8 = if fb.shard.is_double { 2 } else { 1 };
            self.add_shards_and_fac_pts(fb.shard.as_color(), fb.shard.stat_type, fac_cnt);
            if goddess_bonus_shard {
                let ev_color = self.pick_goddess_event_color();
                let bonus_ft = self.rng.gen_range(0..6) as u8;
                self.add_shards_and_fac_pts(ev_color, bonus_ft, 1);
            }
        }

        shaping
    }

    /// v15 "A Change of Pace with the Goddesses" smart 3-choice color picker (Red/Blue/Yellow),
    /// mirroring Trackside's live auto-event color steering:
    /// - On Slot 1 (`0/8`) or Slot 5 (`4/8`): picks highest-priority needed Goddess (Red Anchor / FCM / target).
    /// - On `bottom_count >= 5` when `slot1 != slot5`: picks whichever of `slot1`/`slot5` has higher priority
    ///   to win the majority tiebreak!
    /// - On odd slots (`1, 3, 5, 7`) otherwise: picks a color DIFFERENT from left sibling to score `+3` mixed crystal!
    #[inline]
    pub fn pick_goddess_event_color(&self) -> Color {
        let mut prio = [0.0f32; 3];
        for g in 0..3 {
            let lv = self.pyramid.goddess_levels[g];
            let tgt = self.target_goddess[g];
            prio[g] = (tgt - lv).max(0) as f32 * 2.0;
            if !self.mode_parent && lv < 3 {
                prio[g] += 3.0; // FCM 3/3/3 priority
            }
        }
        // v19 Lehan Kofi & Human Expert: 1st burst should be Blue (Godolphin) when possible
        if self.pyramid.goddess_levels[1] == 0 && self.turn <= 16 {
            prio[1] += 4.0;
        }
        // Red Anchor boost on the specific pyramid targeting T48 / T72 / T78
        if self.prefer_red_anchors
            && ((43..=48).contains(&self.turn) || (67..=78).contains(&self.turn))
        {
            prio[0] += 8.0;
        }
        // Only hold Yellow back past 3 while FCM 3/3/3 is still incomplete
        if self.pyramid.goddess_levels[2] >= 3
            && (self.pyramid.goddess_levels[0] < 3 || self.pyramid.goddess_levels[1] < 3)
        {
            prio[2] -= 2.5;
        }
        let best_of = |allowed: [bool; 3]| -> Color {
            let mut best_g = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for g in 0..3 {
                if allowed[g] && prio[g] > best_s {
                    best_s = prio[g];
                    best_g = g;
                }
            }
            Color::from_idx(best_g)
        };

        let n = self.pyramid.bottom_count as usize;
        if n == 0 || n == 4 {
            return best_of([true, true, true]);
        }
        if n >= 5 {
            let c1 = self.pyramid.slots[0];
            let c5 = self.pyramid.slots[4];
            if c1 != c5 {
                if let (Some(i1), Some(i5)) = (c1.idx(), c5.idx()) {
                    return if prio[i1] >= prio[i5] { c1 } else { c5 };
                }
            }
        }
        // Odd slot (1, 3, 5, 7): avoid left sibling's color to earn +3 mixed-color crystal!
        if n % 2 == 1 && n < 8 {
            if let Some(prev_idx) = self.pyramid.slots[n - 1].idx() {
                let mut allowed = [true; 3];
                allowed[prev_idx] = false;
                return best_of(allowed);
            }
        }
        // Even slot (2 or 6): prefer different color from pair-0/pair-2 anchor for +3 quad crystal!
        if (n == 2 || n == 6) && n < 8 {
            if let Some(anc_idx) = self.pyramid.slots[n - 2].idx() {
                let mut allowed = [true; 3];
                allowed[anc_idx] = false;
                return best_of(allowed);
            }
        }
        best_of([true, true, true])
    }

    fn execute_rest(&mut self) -> f32 {
        self.consecutive_races = 0;
        // P1-4: Exact verified Rest & Summer Rest rules
        if self.is_summer() {
            // Summer Rest: +40 Energy, +1 Mood, AND auto-cures ALL bad conditions!
            self.vital = (self.vital + 40).min(self.max_vital);
            self.mood = (self.mood + 1).min(5);
            self.practice_poor = false;
            self.skin_outbreak = false;
            self.night_owl = false;
            self.other_bad_cond = false;
        } else {
            // Normal Rest: 25% +70 (cures Night Owl), 62.5% +50, 12.5% +30 (20% Night Owl -> 2.5% total)
            let roll = self.rng.gen_range(0..1000);
            if roll < 250 {
                self.vital = (self.vital + 70).min(self.max_vital);
                self.night_owl = false;
            } else if roll < 875 {
                self.vital = (self.vital + 50).min(self.max_vital);
            } else {
                self.vital = (self.vital + 30).min(self.max_vital);
                if self.rng.gen_bool(0.20) {
                    self.night_owl = true;
                }
            }
        }
        if self.turn >= 3 {
            let cnt = if self.rest_shard.is_double { 2 } else { 1 };
            self.add_shards_and_fac_pts(self.rest_shard.as_color(), self.rest_shard.stat_type, cnt);
        }
        0.0
    }

    fn execute_pal_outing(&mut self) -> f32 {
        self.consecutive_races = 0;
        if self.anc_dates_remaining <= 0 {
            return self.execute_solo_outing();
        }
        let date_idx = 6 - self.anc_dates_remaining; // 1..=5
        self.anc_dates_remaining -= 1;

        let reward = 0.0f32;
        // Exact 30137 Progenitors & Guides Lv50 5 dates (scaled by +30% EvRec / +20% EvEff!).
        // All stat gains use add_stat_halved (P1-3). Date #5 grants the mandatory Group Gold Skill!
        match date_idx {
            1 => {
                // Darley: +45 HP, +1 Mood, +24 SP, Bond +5
                self.vital = (self.vital + 45).min(self.max_vital);
                self.mood = (self.mood + 1).min(5);
                self.skill_points += 24;
            }
            2 => {
                // Godolphin: +32 HP, +1 Mood, Spd+12, Wit+12, 100% Heals ALL bad conditions!
                self.vital = (self.vital + 32).min(self.max_vital);
                self.mood = (self.mood + 1).min(5);
                self.add_stat_halved(0, 12);
                self.add_stat_halved(4, 12);
                self.practice_poor = false;
                self.skin_outbreak = false;
                self.night_owl = false;
                self.other_bad_cond = false;
            }
            3 => {
                // Byerley: +32 HP, +1 Mood, Max HP +4, Sta+8, Pow+8, Gut+8
                self.max_vital = (self.max_vital + 4).min(120);
                self.vital = (self.vital + 32).min(self.max_vital);
                self.mood = (self.mood + 1).min(5);
                self.add_stat_halved(1, 8);
                self.add_stat_halved(2, 8);
                self.add_stat_halved(3, 8);
            }
            4 => {
                // From Goddesses to Students: +45 HP, +1 Mood, All +9
                self.vital = (self.vital + 45).min(self.max_vital);
                self.mood = (self.mood + 1).min(5);
                for s in 0..5 {
                    self.add_stat_halved(s, 9);
                }
            }
            _ => {
                // Date #5 Finale: +52 HP, +1 Mood, All +9, +36 SP, Pure Passion (+ Gold Skill credited at terminal!)
                self.vital = (self.vital + 52).min(self.max_vital);
                self.mood = (self.mood + 1).min(5);
                for s in 0..5 {
                    self.add_stat_halved(s, 9);
                }
                self.skill_points += 36;
                self.anc_passion_turns = self.anc_passion_turns.max(4);
            }
        }
        self.anc_bond = (self.anc_bond + 5).min(100);

        if self.rng.gen_bool(0.146) {
            self.anc_passion_turns = self.anc_passion_turns.max(3);
        }

        if self.turn >= 3 {
            let cnt = if self.outing_shard.is_double { 2 } else { 1 };
            self.add_shards_and_fac_pts(
                self.outing_shard.as_color(),
                self.outing_shard.stat_type,
                cnt,
            );
        }
        reward
    }

    fn execute_solo_outing(&mut self) -> f32 {
        self.consecutive_races = 0;
        // v19 Exact Umamusume Solo Outing (Recreation): 100% guaranteed >= +1 Mood (never 0 whiff!),
        // ~65% Walk/Shrine (+1 Mood, +10 EN), ~35% Karaoke/Big Shrine (+2 Mood, +5 EN) + minor stats.
        let roll = self.rng.gen_range(0..100);
        let (mood_up, en_up) = if roll < 65 { (1, 10) } else { (2, 5) };
        self.mood = (self.mood + mood_up).min(5);
        self.vital = (self.vital + en_up).min(self.max_vital);
        self.add_distributed_stats(4);
        if self.turn >= 3 {
            let cnt = if self.outing_shard.is_double { 2 } else { 1 };
            self.add_shards_and_fac_pts(
                self.outing_shard.as_color(),
                self.outing_shard.stat_type,
                cnt,
            );
        }
        0.0
    }

    fn execute_infirmary(&mut self) -> f32 {
        self.consecutive_races = 0;
        // Official Infirmary: +20 Energy, ~80% cure rate
        self.vital = (self.vital + 20).min(self.max_vital);
        if self.rng.gen_bool(0.82) {
            self.practice_poor = false;
            self.skin_outbreak = false;
            self.night_owl = false;
            self.other_bad_cond = false;
        }
        if self.turn >= 3 && self.rng.gen_bool(0.25) {
            let c = Color::from_idx(self.rng.gen_range(0..3));
            let ft = self.rng.gen_range(0..6) as u8;
            self.add_shards_and_fac_pts(c, ft, 1);
        }
        0.0
    }

    fn execute_race(&mut self) -> f32 {
        let mandatory = self.is_mandatory_race();

        // P1-5 & v18 Pure Physics: Mandatory career goal races NEVER trigger consecutive-race fatigue.
        // 3rd+ consecutive optional races incur ONLY real Skin Outbreak / Mood -1 / stat loss (0 shaping!).
        if !mandatory && self.consecutive_races >= 2 {
            if self.consecutive_races == 2 {
                if self.rng.gen_bool(0.50) {
                    self.skin_outbreak = true;
                }
                if self.rng.gen_bool(0.50) {
                    self.mood = (self.mood - 1).max(1);
                }
            } else {
                self.skin_outbreak = true;
                self.mood = (self.mood - 1).max(1);
                for _ in 0..3 {
                    let s = self.rng.gen_range(0..5);
                    self.stats[s] = (self.stats[s] - 10).max(50);
                }
            }
        }
        self.consecutive_races += 1;

        // Official Cygames Grand Masters Race Bonus:
        // Deck Race Bonus applies first with floor, then active Red Wisdom (+35% Race Bonus)
        // stacks MULTIPLICATIVELY with sequential floor: `floor(floor(base * (1 + deck_rb)) * 1.35)`.
        // (0% passive Race Bonus from Darley Lv — P0-5.)
        let red_active = self.pyramid.active_goddess == Color::Red;
        let deck_rb = self.total_deck_race_bonus();

        // Turn 78: Official Grandmasters Finale + `GM: Victory` + Epilogue
        // (`Those Who Ran Before` +10 all-stats already fired at Turn 78 start, matching live T77->T78!)
        if self.turn == MAX_TURNS {
            if red_active {
                self.red_anchors_hit += 1;
            }
            let epilogue_stat = 37;
            let epilogue_sp = 100;
            let race_stat = scale_race_reward(20.0, deck_rb, red_active);
            for s in 0..5 {
                self.add_stat_halved(s, race_stat + epilogue_stat);
            }
            self.skill_points += scale_race_reward(80.0, deck_rb, red_active) + epilogue_sp;
            self.fans += 30_000;
            // T78 Goddess Lv4 / Total>=12 gives a Gold Wisdom skill hint (NOT raw SP) and is
            // already rewarded directly in `reward.rs` (+0.25).
            return 0.0;
        }

        // Standard / Mandatory / Voluntary race (T12..T72)
        let grade = if self.turn == 12 {
            0.33
        } else if mandatory {
            self.best_vol_race_grade().max(0.66)
        } else {
            self.best_vol_race_grade()
        };

        // Mandatory career goal races (Debut, Satsuki, Derby, Kikuka, Arima, Osaka Hai,
        // Tenno Sho Spring/Autumn, Kyoto Daishoten) cost 0 net Energy in live career!
        // Only voluntary/optional races trigger post-race Victory! energy loss (-5..-18 EN).
        let en_cost = if mandatory {
            0
        } else if grade >= 0.60 {
            if self.rng.gen_bool(0.55) { 5 } else { 15 }
        } else {
            18
        };
        self.vital = (self.vital - en_cost).max(0);

        // v17/v18: Never assume career race losses; 100% terminal scoring (zero mid-step shaping!).
        // v21: Exact unscaled Cygames base race rewards + sequential-floor multiplicative Red +35%.
        if self.turn != 12 && grade >= 0.99 {
            self.g1_wins += 1;
            let g1_fans = if self.turn <= 24 {
                7_500 // Hopeful Stakes / Asahi / Hanshin JF
            } else if self.turn <= 44 {
                13_000 // Satsuki / Derby / Kikuka
            } else {
                18_000 // Senior G1s / Arima Kinen
            };
            self.fans += g1_fans;
            // Official G1 win: base +3 to ALL 5 stats (4 No-Red / 5 Red @ 35% deck) & base 45 SP (60 / 81)
            let per_stat = scale_race_reward(3.0, deck_rb, red_active);
            for s in 0..5 {
                self.add_stat_halved(s, per_stat);
            }
            self.skill_points += scale_race_reward(45.0, deck_rb, red_active);
        } else {
            let (base_stat, base_sp, fan_gain) = if self.turn == 12 {
                (13.5f32, 31.0f32, 1_300) // Debut win (18/41 No-Red @ 35% deck, ~1,321 fans live)
            } else if grade >= 0.60 {
                self.g23_wins += 1;
                (12.6f32, 35.0f32, 5_400) // G2 (17/47 No-Red @ 35% deck)
            } else {
                self.g23_wins += 1;
                (15.0f32, 31.5f32, 3_800) // G3 (20/42 No-Red @ 35% deck)
            };
            self.fans += fan_gain;
            let scaled_stats = scale_race_reward(base_stat, deck_rb, red_active);
            self.add_distributed_stats(scaled_stats);
            self.skill_points += scale_race_reward(base_sp, deck_rb, red_active);
        }

        if self.turn >= 3 {
            let cnt = if self.race_shard.is_double { 2 } else { 1 };
            self.add_shards_and_fac_pts(
                self.race_shard.as_color(),
                self.race_shard.stat_type,
                cnt,
            );
        }

        0.0
    }

    /// Official GM Scenario races at end of T24 (GUR), T48 (WBC), T72 (SWBC):
    /// Exact Lehan Kofi GM Base Rewards (`+10/+50`, `+15/+60`, `+20/+70`), `+8` facility pts to ALL 5
    /// facilities on win, and exact sequential-floor multiplicative Red `+35%` Race Bonus on both
    /// base rewards and Goddess milestone stat/SP payouts (ZERO artificial shaping!).
    fn execute_post_turn_gm_race(&mut self) -> f32 {
        let red_active = self.pyramid.active_goddess == Color::Red;

        if (self.turn == 48 || self.turn == 72) && red_active {
            self.red_anchors_hit += 1;
        }

        let deck_rb = self.total_deck_race_bonus();

        // Exact Lehan Kofi GM Race Base Rewards (T24: +10 all/+50 SP, T48: +15/+60, T72: +20/+70)
        let (base_stat_all, base_sp, milestone_lv, y_cnt, bonus_sp, win_fans) = match self.turn {
            24 => (10.0f32, 50.0f32, 1i32, 1usize, 20i32, 1_250),
            48 => (15.0f32, 60.0f32, 2i32, 2usize, 30i32, 6_000),
            _ => (20.0f32, 70.0f32, 3i32, 3usize, 45i32, 12_000), // T72 SWBC
        };

        let gm_stat = scale_race_reward(base_stat_all, deck_rb, red_active);
        for s in 0..5 {
            self.add_stat_halved(s, gm_stat);
        }
        self.skill_points += scale_race_reward(base_sp, deck_rb, red_active);
        self.fans += win_fans;

        // v18 Exact GM Facility Leveling: GM Scenario Race Win = +8 points to ALL 5 facilities!
        for f in 0..5 {
            self.fac_points[f] += 8;
        }
        self.update_fac_levels();

        // Official Goddess Level Milestone Bonuses (P1-6 + v21 exact Race Bonus scaling):
        // Verified to the exact integer across 146 live 106702 careers:
        // - Yellow Lv milestone stats (+10 × y_cnt) scale by BOTH deck RB and Red active (10 -> 13 -> 17)
        // - Red Lv milestone SP (+20/+30/+45) scales by BOTH deck RB and Red active (T48 30->40->54, T72 45->60->81)
        // - Yellow/Blue milestones grant skill hints (NOT raw SP!) -> route through `add_hint_value()`
        if self.pyramid.goddess_levels[2] >= milestone_lv {
            let start = self.rng.gen_range(0..5);
            let y_stat = scale_race_reward(10.0, deck_rb, red_active);
            for k in 0..y_cnt {
                self.add_stat_halved((start + k) % 5, y_stat);
            }
            self.add_hint_value(bonus_sp as f32);
        }
        if self.pyramid.goddess_levels[0] >= milestone_lv {
            self.skill_points += scale_race_reward(bonus_sp as f32, deck_rb, red_active);
        }
        if self.pyramid.goddess_levels[1] >= milestone_lv {
            self.add_hint_value((bonus_sp / 2) as f32);
        }
        0.0
    }

    fn apply_turn_start_events(&mut self) {
        // Classic & Senior April Inspiration (T31->T32, T55->T56; verified across all live JSONL runs!)
        // P1-3: ALL inspiration stat gains apply `add_stat_halved`!
        // P1-7: Blue sparks raise ONLY their matching stat's cap (leaving 106702 Speed cap at 1500!).
        if self.turn == 32 || self.turn == 56 {
            if self.preset == CareerPreset::SatonoDiamondCm24 {
                // Exact 106702 parents: 15★ Power (5x 3★) + 3★ Guts (1x 3★) + 5x GM (Spd+Pow) + 35 G1 race sparks
                // Live empirical per inspiration: ~+95 POW / +19 GUTS (~19/spark per 3★ blue spark).
                // 1) 5x 3★ Power blue sparks
                for _ in 0..5 {
                    let g = if self.rng.gen_bool(0.80) {
                        self.rng.gen_range(14..=28)
                    } else {
                        self.rng.gen_range(6..=14)
                    };
                    self.add_stat_halved(2, g);
                }
                // 2) 1x 3★ Guts blue spark
                for _ in 0..1 {
                    let g = if self.rng.gen_bool(0.80) {
                        self.rng.gen_range(14..=28)
                    } else {
                        self.rng.gen_range(6..=14)
                    };
                    self.add_stat_halved(3, g);
                }
                // 3) Grandmasters scenario sparks (1x 3★ @ 27%, 4x 2★ @ 18%): SPEED + POWER!
                let gm_probs: [f64; 5] = [0.27, 0.18, 0.18, 0.18, 0.18];
                for (idx, &p_gm) in gm_probs.iter().enumerate() {
                    if self.rng.gen_bool(p_gm) {
                        let (lo, hi) = if idx == 0 { (12, 24) } else { (8, 18) };
                        let g_spd = self.rng.gen_range(lo..=hi);
                        let g_pow = self.rng.gen_range(lo..=hi);
                        self.add_stat_halved(0, g_spd);
                        self.add_stat_halved(2, g_pow);
                        self.skill_points += self.rng.gen_range(10..=22);
                    }
                }
                // 4) ~35 G1 race white sparks across 6 ancestors (~6.5% each)
                let mut race_procs = 0i32;
                for _ in 0..35 {
                    if self.rng.gen_bool(0.065) {
                        race_procs += 1;
                    }
                }
                for _ in 0..race_procs.min(8) {
                    let s = self.rng.gen_range(0..5);
                    let g = self.rng.gen_range(5..=14);
                    self.add_stat_halved(s, g);
                    self.skill_points += self.rng.gen_range(8..=20);
                }
                self.skill_points += self.rng.gen_range(20..=40);

                // P1-7: Blue sparks raise ONLY Power (15★) & Guts (3★) caps (Speed cap stays 1500!)
                self.caps[2] = (self.caps[2] + self.rng.gen_range(15..=35)).min(1650);
                self.caps[3] = (self.caps[3] + self.rng.gen_range(3..=8)).min(1650);
            } else {
                let total_insp = self.rng.gen_range(65..=145);
                self.add_target_weighted_stats(total_insp);
                self.skill_points += self.rng.gen_range(25..=60);
                // Raise 2 parent blue-spark stat caps only
                let s1 = self.rng.gen_range(0..5);
                let s2 = self.rng.gen_range(0..5);
                self.caps[s1] = (self.caps[s1] + self.rng.gen_range(10..=24)).min(1650);
                self.caps[s2] = (self.caps[s2] + self.rng.gen_range(8..=18)).min(1650);
            }
            // v16: Exact T32 (post-First-Inspiration) Ramonu 5-skill SP spend (~350-440 SP, live median 398 SP!).
            // Deducted from live `self.skill_points` (obs[7]) and credited back at terminal so Policy &
            // Critic V(s) see exact real post-Inspiration SP (~611 @ T36, ~913 @ T48) without SP-starvation shock!
            if self.turn == 32 && self.deck.iter().any(|c| c.is_ramonu_unique) {
                let spend = self
                    .rng
                    .gen_range(350..=440)
                    .min((self.skill_points - 100).max(0));
                self.skill_points -= spend;
                self.ramonu_sp_spent += spend;
            }
            return;
        }

        // v22: Official `Those Who Ran Before` (+10 all stats) fires at Turn 78 start ONLY when
        // at least one Goddess reached Lv4+ (verified 18/18 in live T77->T78 career logs!).
        if self.turn == MAX_TURNS {
            if self.pyramid.goddess_levels.iter().any(|&lv| lv >= 4) {
                for s in 0..5 {
                    self.add_stat_halved(s, 10);
                }
            }
            return;
        }

        // New Year Events (T25, T49)
        if self.turn == 25 || self.turn == 49 {
            self.vital = (self.vital + 20).min(self.max_vital);
            self.skill_points += 20;
            self.add_distributed_stats(15);
            return;
        }

        // v16: Early Junior career/scenario intro events (T4, T8, T12) matching live T12 SP (~276 vs T1 ~6)
        if self.turn == 4 || self.turn == 8 || self.turn == 12 {
            self.skill_points += if self.turn == 4 { 30 } else { 35 };
        }

        // Late-Junior / Classic Ancestors RNG catchup (preserves realistic tail into T22-T28!)
        if !self.anc_unlocked && (20..=30).contains(&self.turn) && self.anc_bond >= 34 {
            if self.rng.gen_bool(0.14) {
                self.anc_unlocked = true;
            }
        }

        // Periodic support / trainee / Goddess random events
        // v16 empirically recalibrated against 38 unbiased live 106702 careers (`T12 ~1,127`,
        // `T24 ~1,604`, `T36 ~2,386`, `T48 ~3,116`, `T60 ~4,095`, `T72 ~4,741`) so sim no longer
        // inflates T36-T72 stats by +150..+200 or masks low-HP 1p Wit energy leaks!
        let yellow_lv = self.pyramid.goddess_levels[2].clamp(0, 5) as usize;
        let ev_gain_mult = 1.0 + BYERLEY_EVENT_GAIN_BONUS[yellow_lv];

        // 1) Support card & trainee chain events (~46-58% of non-inspiration turns)
        if let Some(base) = self.crn_seed {
            self.rng = seed_phase(base, self.turn, 35);
        }
        let ev_prob = (0.46 + 0.020 * yellow_lv as f64).min(0.60);
        if self.rng.gen_bool(ev_prob) {
            let roll = self.rng.gen_range(0..100);
            // v20 Live Bond Parity: Real support-card random/chain events grant +5 Bond to that support card
            // (~62% of random events are support-card events -> closes the -0.75 card >=80 Y1-2 bond gap!)
            if roll < 88 && self.rng.gen_bool(0.62) {
                let ci = self.rng.gen_range(0..5);
                self.deck[ci].bond = (self.deck[ci].bond + 5).min(100);
            }
            if roll < 56 {
                // Stat + SP support/trainee event (weighted toward deck specialties)
                let s = if self.rng.gen_bool(0.65) {
                    let c = self.deck[self.rng.gen_range(0..5)];
                    c.specialty
                } else {
                    self.rng.gen_range(0..5)
                };
                let raw = (self.rng.gen_range(10..=18) as f32 * ev_gain_mult).floor() as i32;
                self.add_stat_halved(s, raw);
                let s2 = (s + 2) % 5;
                let raw2 = (self.rng.gen_range(3..=6) as f32 * ev_gain_mult).floor() as i32;
                self.add_stat_halved(s2, raw2);
                self.skill_points +=
                    (self.rng.gen_range(8..=14) as f32 * ev_gain_mult).floor() as i32;
            } else if roll < 72 {
                let en = (self.rng.gen_range(8..=16) as f32 * ev_gain_mult).floor() as i32;
                self.vital = (self.vital + en).min(self.max_vital);
                let s = self.rng.gen_range(0..5);
                let raw = (self.rng.gen_range(6..=12) as f32 * ev_gain_mult).floor() as i32;
                self.add_stat_halved(s, raw);
            } else if roll < 88 {
                self.mood = (self.mood + 1).min(5);
                let s = self.rng.gen_range(0..5);
                let raw = (self.rng.gen_range(8..=14) as f32 * ev_gain_mult).floor() as i32;
                self.add_stat_halved(s, raw);
            } else if roll < 94 {
                self.max_vital = (self.max_vital + 4).min(120);
                self.vital = (self.vital + 10).min(self.max_vital);
                self.add_distributed_stats(8);
            } else if !self.is_summer() && self.turn > 10 {
                if self.rng.gen_bool(0.55) {
                    self.mood = (self.mood - 1).max(1);
                } else {
                    self.other_bad_cond = true;
                }
            }
        }
        // Note (v14): Removed legacy synthetic "#2 Grand Masters Knowledge post-turn bonus"
        // (+8..14 stats on 35% of turns) — real 14-node cumulative slate bonuses + permanent
        // Goddess Training Effectiveness (`1 + sum(GODDESS_TR_EFF)`) now supply those exact
        // gains causally inside `execute_training()`!
    }

    #[inline]
    fn add_distributed_stats(&mut self, total: i32) {
        let per = total / 5;
        let rem = total % 5;
        for s in 0..5 {
            let raw = per + if (s as i32) < rem { 1 } else { 0 };
            self.add_stat_halved(s, raw);
        }
    }

    #[inline]
    fn add_target_weighted_stats(&mut self, total: i32) {
        let mut weights = [0.0f32; 5];
        let mut sum_w = 0.0f32;
        for s in 0..5 {
            let deficit = (self.target_stats[s] - self.stats[s]).max(50) as f32;
            weights[s] = deficit;
            sum_w += deficit;
        }
        for s in 0..5 {
            let raw = (total as f32 * (weights[s] / sum_w)).floor() as i32;
            self.add_stat_halved(s, raw);
        }
    }
}

/// Official Cygames Grand Masters Race Bonus scaling:
/// Deck Race Bonus applies first with floor, then active Red Wisdom (+35% Race Bonus)
/// stacks multiplicatively with sequential floor: `floor(floor(base * (1 + deck_rb)) * 1.35)`.
/// Uses `f64` + tiny `1e-9` epsilon so exact rational products like `20 * 1.35 = 27` never underflow.
#[inline]
pub fn scale_race_reward(base: f32, deck_rb: f32, red_active: bool) -> i32 {
    let rb_pct = ((deck_rb as f64) * 100.0).round();
    let after_deck = ((base as f64) * (100.0 + rb_pct) / 100.0 + 1e-9).floor();
    if red_active {
        (after_deck * 135.0 / 100.0 + 1e-9).floor() as i32
    } else {
        after_deck as i32
    }
}

/// Official Umamusume >1200 stat gain halving rule: gains up to 1200 apply 1:1;
/// raw gains past 1200 are halved (integer floor division), capped at `cap`.
#[inline]
pub fn halved_over_1200(cur: i32, raw_gain: i32, cap: i32) -> i32 {
    if raw_gain <= 0 || cur >= cap {
        return 0;
    }
    let eff = if cur >= 1200 {
        raw_gain / 2
    } else if cur + raw_gain > 1200 {
        let below = 1200 - cur;
        let above = raw_gain - below;
        below + (above / 2)
    } else {
        raw_gain
    };
    eff.min((cap - cur).max(0))
}

#[inline]
fn crn_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Phase-seeded per-turn Common Random Numbers (CRN) generator using `splitmix64`.
/// Guarantees identical future turn-start events (T32/T56 Inspiration, support events) and
/// future boards (partner placements, hints, shards) across candidate root actions regardless
/// of how many RNG draws each candidate action consumed on earlier turns.
#[inline]
pub fn seed_phase(seed: u64, turn: i32, phase: u64) -> Xoshiro256PlusPlus {
    let h1 = crn_splitmix64(seed ^ (turn as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let h2 = crn_splitmix64(h1 ^ phase.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    Xoshiro256PlusPlus::seed_from_u64(h2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mechanics::{ACT_INFIRMARY, ACT_OUTING_PAL, ACT_OUTING_SOLO, ACT_RACE, ACT_REST, ACT_WISDOM};

    #[test]
    fn test_active_red_wisdom_allows_g1_and_scheduled_race_while_blue_yellow_mask() {
        // Non-mandatory T48 with ready Red burst & G1 voluntary race (e.g. Arima Kinen)
        let mut env = GmEnv::new_with_preset(42, true, CareerPreset::Generalist);
        env.turn = 48;
        env.mandatory_races = [false; 79];
        env.scheduled_races = [false; 79];
        env.fan_gates = [0; 79];
        env.fans = 120_000;
        env.vital = 40;
        env.consecutive_races = 0;
        env.pyramid.ready_burst = Color::Red;
        env.pyramid.active_goddess = Color::None;
        env.live_vol_race_grade = Some(1.0);
        env.generate_board();

        // Pre-pop: both ACT_WISDOM and ACT_RACE are legal
        let m0 = env.action_mask();
        assert_eq!(m0[ACT_WISDOM as usize], 1);
        assert_eq!(m0[ACT_RACE as usize], 1);

        // 2-ply: Pop Red Wisdom (0-turn) -> active_goddess == Color::Red, ACT_RACE stays legal on G1!
        let mut post_red = env.clone();
        let (_r, done, _) = post_red.step(ACT_WISDOM);
        assert!(!done);
        assert_eq!(post_red.turn, 48);
        assert_eq!(post_red.pyramid.active_goddess, Color::Red);
        let m_red = post_red.action_mask();
        assert_eq!(m_red[ACT_RACE as usize], 1, "Active Red must allow G1 voluntary race!");
        assert!(m_red[0..5].iter().all(|&x| x == 1), "Active Red must allow all 5 trainings");
        assert_eq!(m_red[ACT_REST as usize], 0, "Active Red must mask Rest");
        assert_eq!(m_red[ACT_OUTING_PAL as usize], 0, "Active Red must mask Pal Outing");
        assert_eq!(m_red[ACT_OUTING_SOLO as usize], 0, "Active Red must mask Solo Outing");
        assert_eq!(m_red[ACT_INFIRMARY as usize], 0, "Active Red must mask Infirmary");
        assert_eq!(m_red[ACT_WISDOM as usize], 0, "Active Red must mask Wisdom");

        // Unscheduled G2 under Active Red (fans met) -> masked out (don't waste Red on G2!)
        let mut red_g2 = post_red.clone();
        red_g2.live_vol_race_grade = Some(0.66);
        assert_eq!(red_g2.action_mask()[ACT_RACE as usize], 0);

        // Scheduled race under Active Red -> legal even if G2
        red_g2.scheduled_races[48] = true;
        assert_eq!(red_g2.action_mask()[ACT_RACE as usize], 1);

        // Blue & Yellow bursts remain training-only on non-emergency G1 turns!
        for col in [Color::Blue, Color::Yellow] {
            let mut e_tr = post_red.clone();
            e_tr.pyramid.active_goddess = col;
            e_tr.scheduled_races[48] = true;
            e_tr.live_vol_race_grade = Some(1.0);
            let m_tr = e_tr.action_mask();
            assert_eq!(m_tr[ACT_RACE as usize], 0, "{col:?} must mask non-emergency ACT_RACE");
            assert!(m_tr[0..5].iter().all(|&x| x == 1));
            assert_eq!(m_tr[ACT_REST as usize], 0);

            // Fan emergency still overrides Blue/Yellow mask
            e_tr.fans = 1_000;
            e_tr.fan_gates[49] = 20_000;
            assert_eq!(e_tr.action_mask()[ACT_RACE as usize], 1);
        }
    }

    #[test]
    fn test_parent_farmer_consec_races_and_g23_detour_mask() {
        let mut env = GmEnv::new_with_preset(99, true, CareerPreset::Generalist);
        env.mandatory_races = [false; 79];
        env.scheduled_races = [false; 79];
        env.fan_gates = [0; 79];
        env.fans = 200_000;
        env.vital = 60;
        env.pyramid.active_goddess = Color::None;
        env.pyramid.ready_burst = Color::None;

        // 1) consec >= 2: allowed in mode_parent ONLY when scheduled (or fan emergency)
        env.turn = 57; // G1 turn
        env.consecutive_races = 2;
        env.scheduled_races[57] = false;
        assert_eq!(env.action_mask()[ACT_RACE as usize], 0, "Unscheduled 3rd consecutive race blocked");

        env.scheduled_races[57] = true;
        assert_eq!(
            env.action_mask()[ACT_RACE as usize],
            1,
            "Scheduled 3rd consecutive Parent race must be legal"
        );

        // Same turn in Ace mode (mode_parent = false): still blocked at consec >= 2
        env.mode_parent = false;
        assert_eq!(env.action_mask()[ACT_RACE as usize], 0);
        env.mode_parent = true;

        // 2) Unscheduled G2/G3 detour blocked in mode_parent once fans are met
        env.consecutive_races = 0;
        env.scheduled_races = [false; 79];
        env.turn = 53; // G2 turn (grade = 0.66)
        assert_eq!(env.action_mask()[ACT_RACE as usize], 0, "Unscheduled G2 blocked in parent_farmer");

        env.turn = 49; // G3 turn (grade = 0.33)
        assert_eq!(env.action_mask()[ACT_RACE as usize], 0, "Unscheduled G3 blocked in parent_farmer");

        // Unscheduled G1 remains legal in mode_parent!
        env.turn = 54; // G1 turn (grade = 1.0)
        assert_eq!(env.action_mask()[ACT_RACE as usize], 1, "Unscheduled G1 legal in parent_farmer");

        // Scheduled G2 remains legal in mode_parent!
        env.turn = 53;
        env.scheduled_races[53] = true;
        assert_eq!(env.action_mask()[ACT_RACE as usize], 1, "Scheduled G2 legal in parent_farmer");

        // Fan-deficit G2 remains legal in mode_parent!
        env.scheduled_races[53] = false;
        env.fans = 1_000;
        env.fan_gates[54] = 20_000;
        assert_eq!(env.action_mask()[ACT_RACE as usize], 1, "Fan-deficit G2 legal in parent_farmer");

        // Ace mode (mode_parent = false) still allows G2 when fans are met
        env.fans = 200_000;
        env.mode_parent = false;
        assert_eq!(env.action_mask()[ACT_RACE as usize], 1, "Ace mode still allows voluntary G2");
    }

    #[test]
    fn test_red_team_phantom_sp_and_t78_epilogue_parity() {
        // 1) T48 post-turn GM race: Yellow/Blue milestones route through hint value, NOT raw SP;
        //    Red milestone still grants scaled raw SP.
        let mut base = GmEnv::new_with_preset(42, false, CareerPreset::SatonoDiamondCm24);
        base.turn = 48;
        base.stats = [500; 5];
        base.skill_points = 500;
        base.hints_collected = 0;
        base.useful_hint_score = 0.0;
        base.pyramid.active_goddess = Color::None;

        let mut no_ms = base.clone();
        no_ms.pyramid.goddess_levels = [1, 1, 1]; // below T48 milestone_lv (2)
        no_ms.execute_post_turn_gm_race();

        let mut yb_ms = base.clone();
        yb_ms.pyramid.goddess_levels = [1, 2, 2]; // Blue & Yellow milestones hit, Red below
        yb_ms.execute_post_turn_gm_race();

        assert_eq!(
            yb_ms.skill_points, no_ms.skill_points,
            "Yellow/Blue GM milestones must NOT add phantom raw SP ({} vs {})",
            yb_ms.skill_points, no_ms.skill_points
        );
        assert_eq!(yb_ms.hints_collected, no_ms.hints_collected + 2);
        assert!(yb_ms.useful_hint_score > no_ms.useful_hint_score + 40.0);

        let mut r_ms = base.clone();
        r_ms.pyramid.goddess_levels = [2, 1, 1]; // Red milestone hit
        r_ms.execute_post_turn_gm_race();
        assert_eq!(
            r_ms.skill_points - no_ms.skill_points,
            scale_race_reward(30.0, base.total_deck_race_bonus(), false),
            "Red GM milestone must still grant exact scaled raw SP"
        );

        // 2) T78 epilogue: exact +37 epilogue_stat, +100 epilogue_sp, ZERO phantom +70 SP at g_sum>=12!
        let mut t78_lo = GmEnv::new_with_preset(42, false, CareerPreset::SatonoDiamondCm24);
        t78_lo.turn = MAX_TURNS;
        t78_lo.stats = [500; 5];
        t78_lo.skill_points = 500;
        t78_lo.pyramid.active_goddess = Color::None;
        t78_lo.pyramid.goddess_levels = [3, 3, 3]; // g_sum = 9, no lv4
        t78_lo.execute_race();

        let mut t78_hi = GmEnv::new_with_preset(42, false, CareerPreset::SatonoDiamondCm24);
        t78_hi.turn = MAX_TURNS;
        t78_hi.stats = [500; 5];
        t78_hi.skill_points = 500;
        t78_hi.pyramid.active_goddess = Color::None;
        t78_hi.pyramid.goddess_levels = [5, 4, 3]; // g_sum = 12, any_lv4 = true
        t78_hi.execute_race();

        let exp_stat = scale_race_reward(20.0, t78_lo.total_deck_race_bonus(), false) + 37;
        let exp_sp = scale_race_reward(80.0, t78_lo.total_deck_race_bonus(), false) + 100;
        assert_eq!(t78_lo.stats, [500 + exp_stat; 5], "T78 must apply exact +37 epilogue_stat");
        assert_eq!(t78_lo.skill_points, 500 + exp_sp, "T78 must apply exact +100 epilogue_sp");
        assert_eq!(
            t78_hi.skill_points, t78_lo.skill_points,
            "T78 g_sum>=12 && any_lv4 must NOT add phantom +70 raw SP"
        );
    }

    #[test]
    fn test_red_team_inspiration_t32_t56_ramonu_override_and_satono_15pow_3gut() {
        // 1) T30->T31 does NOT fire Inspiration, does NOT spend Ramonu SP, and does NOT clear override
        let mut env = GmEnv::new_with_preset(77, false, CareerPreset::SatonoDiamondCm24);
        env.turn = 30;
        env.vital = 100;
        env.fans = 50_000;
        env.skill_points = 800;
        env.ramonu_tr_eff_override = Some(0.04);
        env.caps = [1500, 1400, 1564, 1313, 1300];
        env.board[4].fail_pct = 0;
        let pow_cap_t30 = env.caps[2];
        env.step(4); // T30 -> T31
        assert_eq!(env.turn, 31);
        assert_eq!(env.caps[2], pow_cap_t30, "Inspiration must NOT fire at T30->T31");
        assert_eq!(env.ramonu_sp_spent, 0, "Ramonu SP spend must NOT fire at T30->T31");
        assert_eq!(env.ramonu_tr_eff_override, Some(0.04), "Override must remain intact at T31");

        // 2) T31->T32 DOES fire Inspiration, spends Ramonu SP, and clears pre-T32 override!
        env.step(ACT_RACE); // T31 mandatory Satsuki Sho -> T32
        assert_eq!(env.turn, 32);
        assert!(env.caps[2] > pow_cap_t30, "First Inspiration must fire at T31->T32");
        assert!(env.ramonu_sp_spent >= 350, "Ramonu SP spend must fire at T31->T32");
        assert_eq!(env.ramonu_tr_eff_override, None, "Crossing T31->T32 must clear pre-T32 override");

        // 3) Stepping from live turn >= 32 (e.g. T32->T33 or T37->T38) NEVER wipes live Ramonu override!
        env.ramonu_tr_eff_override = Some(0.08);
        env.vital = 100;
        env.board[4].fail_pct = 0;
        env.step(4); // T32 -> T33
        assert_eq!(env.turn, 33);
        assert_eq!(
            env.ramonu_tr_eff_override,
            Some(0.08),
            "Live turn>=32 Ramonu override must NEVER be cleared!"
        );

        // 4) Senior Inspiration fires at T55->T56, NOT T54->T55!
        let mut e54 = GmEnv::new_with_preset(88, false, CareerPreset::SatonoDiamondCm24);
        e54.turn = 54;
        e54.fans = 150_000;
        e54.caps = [1500, 1400, 1564, 1313, 1300];
        let cap54 = e54.caps[2];
        e54.step(ACT_RACE); // T54 mandatory -> T55
        assert_eq!(e54.turn, 55);
        assert_eq!(e54.caps[2], cap54, "Senior Inspiration must NOT fire at T54->T55");
        e54.vital = 100;
        e54.board[4].fail_pct = 0;
        e54.step(4); // T55 -> T56
        assert_eq!(e54.turn, 56);
        assert!(e54.caps[2] > cap54, "Senior Inspiration MUST fire at T55->T56");

        // 5) Monte Carlo check: Satono 15★ POW + 3★ GUT yields ~+95 POW / +19 GUTS blue sparks per inspo!
        let mut sum_pow = 0i64;
        let mut sum_gut = 0i64;
        let trials = 400i64;
        for s in 0..trials {
            let mut e = GmEnv::new_with_preset(1000 + s as u64, false, CareerPreset::SatonoDiamondCm24);
            e.turn = 32;
            e.stats = [400; 5];
            e.apply_turn_start_events();
            sum_pow += (e.stats[2] - 400) as i64;
            sum_gut += (e.stats[3] - 400) as i64;
        }
        let mean_pow = sum_pow as f64 / trials as f64;
        let mean_gut = sum_gut as f64 / trials as f64;
        assert!(
            (85.0..=125.0).contains(&mean_pow),
            "15★ POW + GM sparks should average ~95-110 POW per inspo, got {mean_pow:.1}"
        );
        assert!(
            (15.0..=28.0).contains(&mean_gut),
            "3★ GUT (+ minor G1 white sparks) should average ~19-24 GUT per inspo, got {mean_gut:.1}"
        );
    }

    #[test]
    fn test_red_team_low_fail_practice_poor_and_parent_g23_reward() {
        // 1) <20% non-Wit training fails apply ~20% Practice Poor probability (never 0%!)
        let mut pp_hits = 0usize;
        let mut total_fails = 0usize;
        for s in 0..10_000u64 {
            let mut env = GmEnv::new_with_preset(50_000 + s, false, CareerPreset::SatonoDiamondCm24);
            env.turn = 10;
            env.vital = 40;
            env.practice_poor = false;
            env.board[0].fail_pct = 15;
            env.execute_training(0);
            if env.train_fails > 0 {
                total_fails += 1;
                if env.practice_poor {
                    pp_hits += 1;
                }
            }
        }
        assert!(total_fails > 1200, "Expected ~1500 fails out of 10000 at 15%, got {total_fails}");
        let pp_rate = pp_hits as f64 / total_fails as f64;
        assert!(
            (0.16..=0.24).contains(&pp_rate),
            "<20% fail Practice Poor rate should be ~0.20, got {pp_rate:.3} ({pp_hits}/{total_fails})"
        );

        // Wit fail still gives 0% Practice Poor
        for s in 0..500u64 {
            let mut env = GmEnv::new_with_preset(90_000 + s, false, CareerPreset::SatonoDiamondCm24);
            env.turn = 10;
            env.practice_poor = false;
            env.board[4].fail_pct = 99;
            env.execute_training(4);
            assert!(!env.practice_poor, "Wit fail must never inflict Practice Poor");
        }

        // 2) Parent terminal reward: g23_wins dropped from +0.25 to +0.02 while G1 stays +0.55!
        let stats = [1150, 800, 1150, 650, 900];
        let targets = [1150, 800, 1150, 650, 900];
        let caps = [1500, 1400, 1500, 1300, 1300];
        let g = [4, 4, 4];
        let r0 = compute_terminal_reward(true, &stats, &targets, &caps, 1500, 200.0, &g, &g, 10, 0);
        let r_g23 = compute_terminal_reward(true, &stats, &targets, &caps, 1500, 200.0, &g, &g, 10, 1);
        let r_g1 = compute_terminal_reward(true, &stats, &targets, &caps, 1500, 200.0, &g, &g, 11, 0);
        assert!(
            ((r_g23 - r0) - 0.02).abs() < 1e-5,
            "1 G2/G3 win in parent_farmer must add +0.02, got {}",
            r_g23 - r0
        );
        assert!(
            ((r_g1 - r0) - 0.55).abs() < 1e-5,
            "1 G1 win in parent_farmer must remain +0.55, got {}",
            r_g1 - r0
        );

        // 3) T78 `Those Who Ran Before` (+10 all stats) fires ONLY when max(goddess_levels) >= 4!
        let mut env_lo = GmEnv::new_with_preset(501, true, CareerPreset::Generalist);
        env_lo.turn = MAX_TURNS;
        env_lo.stats = [800; 5];
        env_lo.pyramid.goddess_levels = [3, 3, 2];
        env_lo.apply_turn_start_events();
        assert_eq!(env_lo.stats, [800; 5], "max goddess <= 3 must grant +0 at T78 start");

        let mut env_hi = GmEnv::new_with_preset(501, true, CareerPreset::Generalist);
        env_hi.turn = MAX_TURNS;
        env_hi.stats = [800; 5];
        env_hi.pyramid.goddess_levels = [4, 2, 1];
        env_hi.apply_turn_start_events();
        assert_eq!(env_hi.stats, [810; 5], "max goddess >= 4 must grant +10 all stats at T78 start");

        // 4) Parent reward strongly prefers Triple-1100+ (1120/1110/1120/620/650) over over-trained
        //    1290 Spd / 920 Sta / 1150 Pow / 900 Gut / 660 Wit!
        let t_par = [1100, 1120, 1120, 620, 800];
        let r_triple = compute_terminal_reward(true, &[1120, 1110, 1120, 620, 650], &t_par, &caps, 2200, 200.0, &[4, 3, 2], &[5, 3, 3], 19, 0);
        let r_over = compute_terminal_reward(true, &[1290, 920, 1150, 900, 660], &t_par, &caps, 2200, 200.0, &[4, 3, 2], &[5, 3, 3], 19, 0);
        assert!(
            r_triple > r_over + 2.0,
            "Triple-1100+ ({r_triple:.3}) must decisively beat over-trained 1290 Spd / 920 Sta ({r_over:.3})"
        );
    }
}
