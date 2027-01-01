use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

pub const OBS_DIM: usize = 240;
pub const NUM_ACTIONS: usize = 11;
pub const INFO_DIM: usize = 16;
pub const MAX_TURNS: i32 = 78;

// Action IDs (matching SPEC.md Section 2)
pub const ACT_TRAIN_SPD: u8 = 0;
pub const ACT_TRAIN_STA: u8 = 1;
pub const ACT_TRAIN_POW: u8 = 2;
pub const ACT_TRAIN_GUT: u8 = 3;
pub const ACT_TRAIN_WIT: u8 = 4;
pub const ACT_REST: u8 = 5;
pub const ACT_OUTING_PAL: u8 = 6;
pub const ACT_OUTING_SOLO: u8 = 7;
pub const ACT_INFIRMARY: u8 = 8;
pub const ACT_RACE: u8 = 9;
pub const ACT_WISDOM: u8 = 10;

/// Official Grand Masters base stat caps before Blue Spark cap increases (P1-7)
pub const GM_BASE_CAPS: [i32; 5] = [1500, 1400, 1500, 1300, 1300];

/// Exact 106702 Satono Diamond (New Year) growth rates: +15% Speed, +15% Stamina (P0-4)
pub const SATONO_106702_GROWTH: [i32; 5] = [15, 15, 0, 0, 0];

/// Permanent Goddess Insight Level (Lv0..=5) passives (P0-5, exact uma.guide / umamusu.wiki)
pub const GODDESS_TR_EFF: [f32; 6] = [0.00, 0.05, 0.08, 0.11, 0.13, 0.15];
pub const DARLEY_ENERGY_RED: [f32; 6] = [0.00, 0.10, 0.15, 0.18, 0.20, 0.23];
pub const GODOLPHIN_HINT_BONUS: [f32; 6] = [0.00, 0.20, 0.25, 0.30, 0.33, 0.35];
pub const GODOLPHIN_GROUP_EVENT_BONUS: [f32; 6] = [0.00, 0.20, 0.25, 0.30, 0.33, 0.35];
pub const BYERLEY_EVENT_GAIN_BONUS: [f32; 6] = [0.00, 0.10, 0.15, 0.20, 0.23, 0.25];

/// Official Grand Masters facility base stat gains: [facility][level 0..6] (P1-2)
/// Index 0..=4 = Lv1..Lv5 (Lv5 also used in Summer); Index 5 = Darley Arabian Red Wisdom ("Lv6")!
pub const FAC_BASE_GAINS: [[[f32; 5]; 6]; 5] = [
    // 0: Speed (Spd, Pow)
    [
        [10.0, 0.0, 3.0, 0.0, 0.0],
        [11.0, 0.0, 3.0, 0.0, 0.0],
        [12.0, 0.0, 3.0, 0.0, 0.0],
        [13.0, 0.0, 4.0, 0.0, 0.0],
        [14.0, 0.0, 5.0, 0.0, 0.0],
        [15.0, 0.0, 6.0, 0.0, 0.0], // Red Wisdom (Lv6)
    ],
    // 1: Stamina (Sta, Gut)
    [
        [0.0, 8.0, 0.0, 6.0, 0.0],
        [0.0, 9.0, 0.0, 6.0, 0.0],
        [0.0, 10.0, 0.0, 6.0, 0.0],
        [0.0, 11.0, 0.0, 7.0, 0.0],
        [0.0, 12.0, 0.0, 8.0, 0.0],
        [0.0, 13.0, 0.0, 9.0, 0.0], // Red Wisdom (Lv6)
    ],
    // 2: Power (Sta, Pow)
    [
        [0.0, 4.0, 9.0, 0.0, 0.0],
        [0.0, 4.0, 10.0, 0.0, 0.0],
        [0.0, 4.0, 11.0, 0.0, 0.0],
        [0.0, 5.0, 12.0, 0.0, 0.0],
        [0.0, 6.0, 13.0, 0.0, 0.0],
        [0.0, 7.0, 14.0, 0.0, 0.0], // Red Wisdom (Lv6)
    ],
    // 3: Guts (Spd, Pow, Gut)
    [
        [2.0, 0.0, 3.0, 9.0, 0.0],
        [2.0, 0.0, 3.0, 10.0, 0.0],
        [2.0, 0.0, 3.0, 11.0, 0.0],
        [3.0, 0.0, 4.0, 12.0, 0.0],
        [4.0, 0.0, 5.0, 13.0, 0.0],
        [5.0, 0.0, 6.0, 14.0, 0.0], // Red Wisdom (Lv6)
    ],
    // 4: Wit (Spd, Wit) — empirically verified against 186 live 0-partner previews (Lv1 [2,8] -> Lv5 [5,12])!
    [
        [2.0, 0.0, 0.0, 0.0, 8.0],
        [3.0, 0.0, 0.0, 0.0, 9.0],
        [3.0, 0.0, 0.0, 0.0, 10.0],
        [4.0, 0.0, 0.0, 0.0, 11.0],
        [5.0, 0.0, 0.0, 0.0, 12.0],
        [6.0, 0.0, 0.0, 0.0, 13.0], // Red Wisdom (Lv6)
    ],
];

/// Base energy delta [facility][level 0..6] (Lv5 and Red Lv6 share Lv5 energy cost)
pub const FAC_BASE_ENERGY: [[i32; 6]; 5] = [
    [-19, -20, -21, -23, -25, -25], // SPD
    [-20, -21, -22, -24, -26, -26], // STA
    [-20, -21, -22, -24, -26, -26], // POW
    [-20, -21, -22, -24, -26, -26], // GUT
    [5, 5, 5, 5, 5, 5],             // WIT
];

/// Simulator career preset (0 = Generalist domain-randomized, 1 = 106702 NY Satono Diamond CM24 Long S)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CareerPreset {
    Generalist = 0,
    SatonoDiamondCm24 = 1,
}

impl CareerPreset {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => CareerPreset::SatonoDiamondCm24,
            _ => CareerPreset::Generalist,
        }
    }
}

/// Goddess / Shard color
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Color {
    None = 0,
    Red = 1,    // Darley Arabian
    Blue = 2,   // Godolphin Barb
    Yellow = 3, // Byerley Turk
}

impl Color {
    #[inline]
    pub fn idx(self) -> Option<usize> {
        match self {
            Color::None => None,
            Color::Red => Some(0),
            Color::Blue => Some(1),
            Color::Yellow => Some(2),
        }
    }

    #[inline]
    pub fn from_idx(i: usize) -> Self {
        match i {
            0 => Color::Red,
            1 => Color::Blue,
            2 => Color::Yellow,
            _ => Color::None,
        }
    }
}

/// Shard attached to a turn option (training facility, rest, outing, or race)
#[derive(Copy, Clone, Debug, Default)]
pub struct Shard {
    pub color: u8,     // 0=None (T1-T2), 1=Red, 2=Blue, 3=Yellow
    pub stat_type: u8, // 0=Spd, 1=Sta, 2=Pow, 3=Gut, 4=Wit, 5=SP
    pub is_double: bool,
}

impl Shard {
    #[inline]
    pub fn as_color(self) -> Color {
        match self.color {
            1 => Color::Red,
            2 => Color::Blue,
            3 => Color::Yellow,
            _ => Color::None,
        }
    }
}

/// Exact Support Card struct matching verified Lv50 GameTora/UmamusumeDB parameters (P0-6)
#[derive(Copy, Clone, Debug)]
pub struct SupportCard {
    pub specialty: usize,          // 0..5 (Spd, Sta, Pow, Gut, Wit)
    pub bond: i32,                 // 0..=100; rainbow unlocked at >= 80
    pub friendship_bonus: f32,     // effective multiplicative factor minus 1 (e.g. Creek 1.25*1.10-1 = 0.375)
    pub training_eff: f32,         // static training eff (Ramonu dynamic added by skills)
    pub mood_eff: f32,             // always-on mood eff (e.g. Kitasan 0.30, Fukukitaru 0.45)
    pub rainbow_mood_eff: f32,     // conditional mood eff on rainbow (Special Week 30127 = 0.60!)
    pub specialty_priority: f32,   // added to 100 base weight (total pool = 550 + sp)
    pub stat_bonus: [f32; 5],      // flat pre-multiplier stat bonuses
    pub sp_bonus: f32,             // flat pre-multiplier SP bonus
    pub hint_rate: f32,            // base ! hint icon appearance prob on facility (scaled by Godolphin passive)
    pub hint_value: f32,           // card-specific hint pool quality (0.40..=1.00; e.g. Ramonu=0.95, Fuku=0.45)
    pub race_bonus: f32,           // additive race bonus
    pub energy_cost_red: f32,      // e.g. Fukukitaru 30078 = 0.05
    pub failure_prot: f32,         // e.g. Fukukitaru 30078 = 0.10
    pub wit_friendship_recov: i32, // e.g. Mejiro Ramonu 30134 = 5
    pub is_ramonu_unique: bool,    // +4% TrEff per speed skill (ramps 0% -> 20% over career)
}

/// Exact MLB Lv50 5-card deck for user's 106702 NY Satono Diamond CM24 (+ 30137 Progenitors Group 6th)
pub const SATONO_106702_DECK: [SupportCard; 5] = [
    // 30028 Kitasan Black (SPD): 25% Friend, 15% TrEff (10+5), 30% Mood, Pow+1, SP=100 (80+20), Bond=35, RB=5%
    SupportCard {
        specialty: 0,
        bond: 35,
        friendship_bonus: 0.25,
        training_eff: 0.15,
        mood_eff: 0.30,
        rainbow_mood_eff: 0.0,
        specialty_priority: 100.0,
        stat_bonus: [0.0, 0.0, 1.0, 0.0, 0.0],
        sp_bonus: 0.0,
        hint_rate: 0.11, // Empirical 12.5% with Godolphin Lv2-3
        hint_value: 0.85, // Professor of Curvature / Corner Recovery / Focus / Straightaway
        race_bonus: 0.05,
        energy_cost_red: 0.0,
        failure_prot: 0.0,
        wit_friendship_recov: 0,
        is_ramonu_unique: false,
    },
    // 30078 Matikanefukukitaru (SPD): 20% Friend, 10% TrEff, 45% Mood (30+15), SP=0!, Bond=20, RB=10%, EnRed=5%, FailProt=10%
    SupportCard {
        specialty: 0,
        bond: 20,
        friendship_bonus: 0.20,
        training_eff: 0.10,
        mood_eff: 0.45,
        rainbow_mood_eff: 0.0,
        specialty_priority: 0.0,
        stat_bonus: [0.0, 0.0, 0.0, 0.0, 0.0],
        sp_bonus: 0.0,
        hint_rate: 0.04, // Low hint freq (0% card bonus, empirical ~2-4%)
        hint_value: 0.45, // Stat stick, mixed off-meta hints
        race_bonus: 0.10,
        energy_cost_red: 0.05,
        failure_prot: 0.10,
        wit_friendship_recov: 0,
        is_ramonu_unique: false,
    },
    // 30016 Super Creek (STA): 37.5% Friend (1.25*1.10), 15% TrEff, 0% Mood, Sta+1, SP=55 (35+20), Bond=30, RB=10%
    SupportCard {
        specialty: 1,
        bond: 30,
        friendship_bonus: 0.375,
        training_eff: 0.15,
        mood_eff: 0.0,
        rainbow_mood_eff: 0.0,
        specialty_priority: 55.0,
        stat_bonus: [0.0, 1.0, 0.0, 0.0, 0.0],
        sp_bonus: 0.0,
        hint_rate: 0.06, // Empirical 6.0%
        hint_value: 0.55, // Modest Long/Pace white hints (Swinging Maestro comes from chain event)
        race_bonus: 0.10,
        energy_cost_red: 0.0,
        failure_prot: 0.0,
        wit_friendship_recov: 0,
        is_ramonu_unique: false,
    },
    // 30127 [Outrunning Misfortune] Special Week (STA): 20% Friend, 10% TrEff, +60% Mood ON RAINBOW, Sta+1/Gut+1/SP+1, SP=35, Bond=20, RB=5%
    SupportCard {
        specialty: 1,
        bond: 20,
        friendship_bonus: 0.20,
        training_eff: 0.10,
        mood_eff: 0.0,
        rainbow_mood_eff: 0.60,
        specialty_priority: 35.0,
        stat_bonus: [0.0, 1.0, 0.0, 1.0, 0.0],
        sp_bonus: 1.0,
        hint_rate: 0.11, // Empirical 11.6%
        hint_value: 0.90, // Strong Late Surger / Long velocity hints
        race_bonus: 0.05,
        energy_cost_red: 0.0,
        failure_prot: 0.0,
        wit_friendship_recov: 0,
        is_ramonu_unique: false,
    },
    // 30134 [Radiant] Mejiro Ramonu (WIT): 35% Friend, 0..20% dynamic TrEff, Wit+2/SP+1, SP=50, Bond=20, RB=5%, WitRecov=+5!
    SupportCard {
        specialty: 4,
        bond: 20,
        friendship_bonus: 0.35,
        training_eff: 0.0,
        mood_eff: 0.0,
        rainbow_mood_eff: 0.0,
        specialty_priority: 50.0,
        stat_bonus: [0.0, 0.0, 0.0, 0.0, 2.0],
        sp_bonus: 1.0,
        hint_rate: 0.12, // Empirical 12.0%
        hint_value: 0.95, // Premier velocity hints + feeds Ramonu dynamic TrEff!
        race_bonus: 0.05,
        energy_cost_red: 0.0,
        failure_prot: 0.0,
        wit_friendship_recov: 5,
        is_ramonu_unique: true,
    },
];

/// Live training board entry for 1 of the 5 facilities
#[derive(Copy, Clone, Debug, Default)]
pub struct FacilityBoard {
    pub gains: [i32; 5],        // Exact live packet preview (`params_inc_dec_info_array`, pre-slate & pre-Goddess-TrEff)
    pub sp_gain: i32,           // Exact live packet SP preview
    pub actual_gains: [i32; 5], // Actual post-click gains: `halved((raw_preview + slate_14node) * (1 + sum(GODDESS_TR_EFF)))`
    pub actual_sp_gain: i32,    // Actual post-click SP gain: `(raw_sp_preview + slate_sp) * (1 + sum(GODDESS_TR_EFF))`
    pub energy_delta: i32,        // Exact live packet energy preview (no Darley passive)
    pub actual_energy_delta: i32, // Actual post-click energy delta (with passive Darley Red EnRed!)
    pub fail_pct: i32,          // 0..=99
    pub partners_count: u8,
    pub extra_npc_partners: u8, // Director Akikawa (102) / Reporter Otonashi (103): +5% partner mult each
    pub unbonded_partners: u8,
    pub has_ancestors: bool,
    pub rainbow_count: u8,
    pub partner_mask: u8, // bitmask of normal cards 0..5 present here
    pub hint_mask: u8,    // v15: bitmask of normal cards 0..5 showing an active `!` hint icon before click!
    pub shard: Shard,
}

/// Grand Masters 8-slot knowledge pyramid with exact Left-Color-Wins merge & crystal bonuses (P0-3, P1-2)
#[derive(Copy, Clone, Debug)]
pub struct Pyramid {
    pub slots: [Color; 8],
    pub slot_types: [u8; 8],        // 0..=4 = Spd..Wit, 5 = SP
    pub bottom_count: u8,           // 0..=8
    pub goddess_levels: [i32; 3],   // Red, Blue, Yellow (0..=5)
    pub active_goddess: Color,
    pub ready_burst: Color,
    pub popped_frag_bonus: [i32; 6], // Preserved fragment bonuses for the 1 turn after Wisdom pop (esp. Blue 2x!)
}

impl Default for Pyramid {
    fn default() -> Self {
        Self {
            slots: [Color::None; 8],
            slot_types: [5; 8],
            bottom_count: 0,
            goddess_levels: [0; 3],
            active_goddess: Color::None,
            ready_burst: Color::None,
            popped_frag_bonus: [0; 6],
        }
    }
}

impl Pyramid {
    #[inline]
    pub fn slot1_color(&self) -> Color {
        if self.bottom_count >= 1 {
            self.slots[0]
        } else {
            Color::None
        }
    }

    #[inline]
    pub fn slot5_color(&self) -> Color {
        if self.bottom_count >= 5 {
            self.slots[4]
        } else {
            Color::None
        }
    }

    /// Compute exact Cygames 14-node cumulative Grand Masters slate crystal bonuses `[Spd, Sta, Pow, Gut, Wit, SP]`.
    /// Verified directly against `master.mdb` (`single_mode_venus_spirit_effect` & `single_mode_venus_training_plate`):
    /// - Row 1 (8 bottom fragments, `slots[0..n]`): `+1` each to `slot_types[i]`
    /// - Row 2 (4 pair crystals, `k in 0..4` when `n >= 2*k+2`): inherits LEFT child `(slots[2*k], slot_types[2*k])`,
    ///   adds `+2` if same color (`slots[2*k] == slots[2*k+1]`) or `+3` if different colors!
    /// - Row 3 (2 quad crystals):
    ///   - Left quad (`n >= 4`): inherits LEFT child `(slots[0], slot_types[0])`, adds `+2` if `slots[0] == slots[2]` else `+3`
    ///   - Right quad (`n >= 8`): inherits LEFT child `(slots[4], slot_types[4])`, adds `+2` if `slots[4] == slots[6]` else `+3`
    /// All 14 nodes stack cumulatively (up to `+20` same-color or `+26` mixed-color for an 8x single-stat slate!).
    #[inline]
    pub fn current_frag_bonuses(&self) -> [i32; 6] {
        let mut b = [0i32; 6];
        let n = (self.bottom_count as usize).min(8);
        if n == 0 {
            return b;
        }
        // Row 1: Bottom fragments (+1 each)
        for i in 0..n {
            b[(self.slot_types[i] as usize).min(5)] += 1;
        }
        // Row 2: 4 Pair crystals (+2 same color, +3 mixed color; inherits left child stat & color)
        for k in 0..4 {
            let left = 2 * k;
            let right = left + 1;
            if n >= right + 1 {
                let bonus = if self.slots[left] == self.slots[right] { 2 } else { 3 };
                b[(self.slot_types[left] as usize).min(5)] += bonus;
            }
        }
        // Row 3: Left quad crystal (merges pair 0 [color=slots[0]] and pair 1 [color=slots[2]])
        if n >= 4 {
            let bonus = if self.slots[0] == self.slots[2] { 2 } else { 3 };
            b[(self.slot_types[0] as usize).min(5)] += bonus;
        }
        // Row 3: Right quad crystal (merges pair 2 [color=slots[4]] and pair 3 [color=slots[6]])
        if n >= 8 {
            let bonus = if self.slots[4] == self.slots[6] { 2 } else { 3 };
            b[(self.slot_types[4] as usize).min(5)] += bonus;
        }
        b
    }

    /// Active flat fragment bonus for stat `s` (uses `popped_frag_bonus` during active burst turn!)
    #[inline]
    pub fn stat_fragment_bonus(&self, s: usize) -> i32 {
        if self.active_goddess != Color::None {
            self.popped_frag_bonus[s]
        } else {
            self.current_frag_bonuses()[s]
        }
    }

    #[inline]
    pub fn sp_fragment_bonus(&self) -> i32 {
        if self.active_goddess != Color::None {
            self.popped_frag_bonus[5]
        } else {
            self.current_frag_bonuses()[5]
        }
    }

    /// Add `count` shards (1, 2, or 3 with Ancestors+Passion!) of `color` & `frag_type` (`0..=4` stat, `5` SP).
    /// When pyramid reaches 8, resolve burst using exact Left-Color-Wins rule (P0-3).
    #[inline]
    pub fn add_shards_n(
        &mut self,
        color: Color,
        frag_type: u8,
        count: u8,
        rng: &mut Xoshiro256PlusPlus,
    ) {
        if self.bottom_count >= 8
            || self.ready_burst != Color::None
            || self.active_goddess != Color::None
            || color == Color::None
            || count == 0
        {
            return;
        }
        let ft = frag_type.min(5);
        for _ in 0..count {
            if self.bottom_count < 8 {
                let idx = self.bottom_count as usize;
                self.slots[idx] = color;
                self.slot_types[idx] = ft;
                self.bottom_count += 1;
            }
        }
        if self.bottom_count == 8 {
            let burst = self.resolve_burst_color(rng);
            self.ready_burst = burst;
            // v20 Live-Verified Fix: Goddess level increments on `pop_burst()` (Activate Goddess Wisdom),
            // NOT on collecting the 8th shard (verified on live Run #80 T72/T78: R3->R4 & R4->R5 on pop!).
        }
    }

    /// Convenience wrapper for 1x / 2x shard
    #[inline]
    pub fn add_shard(&mut self, shard: Shard, frag_type: u8, rng: &mut Xoshiro256PlusPlus) {
        self.add_shards_n(
            shard.as_color(),
            frag_type,
            if shard.is_double { 2 } else { 1 },
            rng,
        );
    }

    /// Official Grand Masters Pyramid resolution (P0-3):
    /// - Row 1->2->3 ALWAYS keeps the LEFT color, so Left Merged = slots[0] (Slot 1)
    ///   and Right Merged = slots[4] (Slot 5).
    /// - If slots[0] == slots[4]: 100% guaranteed that color!
    /// - Else: ONLY slots[0] and slots[4] compete by total count across all 8 slots
    ///   (3rd color can NEVER win!). Exact tie = 50/50 coin flip via RNG.
    pub fn resolve_burst_color(&self, rng: &mut Xoshiro256PlusPlus) -> Color {
        let c1 = self.slots[0];
        let c5 = self.slots[4];
        if c1 == c5 {
            return c1;
        }
        let mut cnt1 = 0u8;
        let mut cnt5 = 0u8;
        for &c in &self.slots {
            if c == c1 {
                cnt1 += 1;
            } else if c == c5 {
                cnt5 += 1;
            }
        }
        if cnt1 > cnt5 {
            c1
        } else if cnt5 > cnt1 {
            c5
        } else if rng.gen_bool(0.5) {
            c1
        } else {
            c5
        }
    }

    /// Pop ready burst -> increments Goddess Insight Level (verified live!), activates Goddess
    /// for the current turn, preserves fragment bonuses for the burst turn, and clears bottom row to 0/8.
    #[inline]
    pub fn pop_burst(&mut self) -> Color {
        let burst = self.ready_burst;
        if burst == Color::None {
            return Color::None;
        }
        if let Some(idx) = burst.idx() {
            self.goddess_levels[idx] = (self.goddess_levels[idx] + 1).min(5);
        }
        self.popped_frag_bonus = self.current_frag_bonuses();
        self.active_goddess = burst;
        self.ready_burst = Color::None;
        self.bottom_count = 0;
        self.slots = [Color::None; 8];
        self.slot_types = [5; 8];
        burst
    }

    #[inline]
    pub fn clear_active_burst(&mut self) {
        self.active_goddess = Color::None;
        self.popped_frag_bonus = [0; 6];
    }
}

#[inline]
pub fn is_summer_turn(turn: i32) -> bool {
    (37..=40).contains(&turn) || (61..=64).contains(&turn)
}

#[inline]
pub fn turns_to_summer(turn: i32) -> f32 {
    if is_summer_turn(turn) || turn > 64 {
        0.0
    } else if turn < 37 {
        (37 - turn) as f32 / 24.0
    } else {
        (61 - turn) as f32 / 24.0
    }
}

#[inline]
pub fn turns_to_red_anchor(turn: i32) -> f32 {
    if turn == 48 || turn == 72 || turn == 78 {
        0.0
    } else if turn < 48 {
        (48 - turn) as f32 / 24.0
    } else if turn < 72 {
        (72 - turn) as f32 / 24.0
    } else {
        (78 - turn).max(0) as f32 / 24.0
    }
}

/// Authentic Umamusume Grand Masters graded race calendar (1-indexed turns 1..=78).
/// Returns best voluntary race grade: 1.0=G1, 0.66=G2, 0.33=G3, 0.0=none.
#[inline]
pub fn calendar_best_vol_race_grade(turn: i32) -> f32 {
    if turn < 13 || turn > 72 || is_summer_turn(turn) {
        return 0.0;
    }
    match turn {
        // Junior Year G1s
        23 | 24 => 1.0,
        // Classic Year G1s
        31 | 33 | 34 | 35 | 36 | 42 | 44 | 45 | 46 | 47 | 48 => 1.0,
        // Senior Year G1s
        52 | 54 | 56 | 57 | 59 | 60 | 66 | 68 | 69 | 70 | 71 | 72 => 1.0,
        // G2 turns
        19 | 21 | 22 | 27 | 29 | 30 | 32 | 41 | 43 | 50 | 51 | 53 | 55 | 58 | 65 | 67 => 0.66,
        // G3/OP turns
        _ => 0.33,
    }
}

/// Exact Turf Medium/Long graded voluntary race calendar for `106702` NY Satono Diamond
/// (Turf A, Med A [1801-2400m], Long A [2500m+]; Mile C, Short G).
/// Matches `master.mdb` / `sweepy_parent_races.json`:
///   Junior/Early Classic: T22 G3 Kyoto Jr, T24 G1 Hopeful Stakes, T25 G3 Keisei Hai, T29 G2 Yayoi Sho, T30 NONE!
#[inline]
pub fn satono_vol_race_grade(turn: i32) -> f32 {
    if turn < 13 || turn > 72 || is_summer_turn(turn) {
        return 0.0;
    }
    match turn {
        // Junior / Early Classic Turf Med/Long graded races (exact master.mdb!)
        22 | 25 => 0.33, // G3 Kyoto Junior Stakes / G3 Keisei Hai
        24 => 1.0,       // G1 Hopeful Stakes (+7,000 fans)
        29 => 0.66,      // G2 Yayoi Sho (+5,400 fans)
        13..=21 | 23 | 26..=28 | 30 => 0.0,
        // Classic & Senior Turf Med/Long G1s
        31 | 34 | 36 | 44 | 46 | 47 | 48 | 54 | 56 | 60 | 68 | 70 | 72 => 1.0,
        // Classic & Senior Turf Med/Long G2s
        32 | 33 | 41 | 42 | 43 | 45 | 50 | 51 | 52 | 53 | 57 | 58 | 65 | 66 | 67 | 71 => 0.66,
        // Classic & Senior Turf Med/Long G3s
        35 | 49 | 55 | 59 | 69 => 0.33,
        _ => 0.0,
    }
}

/// Sample authentic `master.mdb` mandatory race fan entry gates & `kind == 3` fan goals per turn.
pub fn sample_fan_gates(
    rng: &mut Xoshiro256PlusPlus,
    preset: CareerPreset,
    mandatory: &[bool; 79],
) -> [i32; 79] {
    let mut gates = [0i32; 79];
    if preset == CareerPreset::SatonoDiamondCm24 {
        // Exact master.mdb `single_mode_program.need_fan_count` for 106702 Satono Diamond:
        gates[31] = 4_500;  // Satsuki Sho
        gates[34] = 6_000;  // Japanese Derby
        gates[44] = 7_500;  // Kikuka Sho
        gates[48] = 25_000; // Arima Kinen (Classic)
        gates[54] = 20_000; // Osaka Hai
        gates[56] = 20_000; // Tenno Sho (Spring)
        gates[68] = 20_000; // Tenno Sho (Autumn)
        gates[72] = 25_000; // Arima Kinen (Senior)
        return gates;
    }

    for t in 13..=72 {
        if !mandatory[t] {
            continue;
        }
        gates[t] = match t {
            23 | 24 => 1_000,
            31 => 4_500,
            33..=36 => 6_000,
            42..=45 => 7_500,
            46..=48 => 15_000,
            54..=71 => 20_000,
            72 => 25_000,
            _ => 0,
        };
    }
    // ~25% of Generalist trainees also have a Classic early `kind == 3` fan goal (e.g. 3k-5k by T26-T28)
    if rng.gen_bool(0.25) {
        let gt = if rng.gen_bool(0.5) { 26 } else { 28 };
        gates[gt] = gates[gt].max(if gt == 26 { 3_500 } else { 5_000 });
    }
    gates
}

/// Exact empirical fail-rate curve (CALIBRATION.md Sec 3) with exact card Failure Protection (P0-6)!
/// `card_fail_mult = product(1.0 - card.failure_prot)` (e.g. Fukukitaru 0.90; Progenitors has 0% FailProt!).
#[inline]
pub fn calc_fail_pct_v3(
    facility: usize,
    vital: i32,
    max_vital: i32,
    practice_poor: bool,
    card_fail_mult: f32,
) -> i32 {
    let ratio = (vital as f32 / max_vital.max(100) as f32).clamp(0.0, 1.0);

    let base: f32 = if facility == 4 {
        const WIT_PTS: [(f32, f32); 9] = [
            (0.000, 82.0),
            (0.025, 76.5),
            (0.075, 56.9),
            (0.125, 41.6),
            (0.175, 27.9),
            (0.225, 17.3),
            (0.275, 6.8),
            (0.325, 0.3),
            (0.350, 0.0),
        ];
        piecewise_interp(ratio, &WIT_PTS)
    } else {
        const PHYS_PTS: [(f32, f32); 13] = [
            (0.000, 99.0),
            (0.025, 98.0),
            (0.075, 98.0),
            (0.125, 87.0),
            (0.175, 69.4),
            (0.225, 56.3),
            (0.275, 42.4),
            (0.325, 31.1),
            (0.375, 21.3),
            (0.425, 12.8),
            (0.475, 5.6),
            (0.525, 0.5),
            (0.550, 0.0),
        ];
        piecewise_interp(ratio, &PHYS_PTS)
    };

    let mut pct = base * card_fail_mult;
    if practice_poor {
        pct += 2.0;
    }
    (pct.round() as i32).clamp(0, 99)
}

#[inline]
fn piecewise_interp(x: f32, pts: &[(f32, f32)]) -> f32 {
    if x <= pts[0].0 {
        return pts[0].1;
    }
    let last = pts[pts.len() - 1];
    if x >= last.0 {
        return last.1;
    }
    for w in pts.windows(2) {
        if x >= w[0].0 && x <= w[1].0 {
            let t = (x - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    0.0
}

/// Realistic trainee growth rate templates (sum = 30%, matching real Umamusume)
const GROWTH_TEMPLATES: [[i32; 5]; 15] = [
    [20, 10, 0, 0, 0],
    [15, 15, 0, 0, 0], // 106702 NY Satono Diamond (+15% Spd, +15% Sta)
    [20, 0, 10, 0, 0],
    [10, 10, 10, 0, 0],
    [10, 0, 20, 0, 0],
    [10, 10, 0, 0, 10],
    [20, 0, 0, 10, 0],
    [20, 0, 0, 0, 10],
    [15, 0, 15, 0, 0],
    [15, 0, 0, 0, 15],
    [0, 20, 10, 0, 0],
    [0, 15, 0, 0, 15], // 106701 Base Satono Diamond
    [0, 10, 20, 0, 0],
    [10, 0, 10, 10, 0],
    [10, 0, 10, 0, 10],
];

/// Realistic 5-card normal support deck archetypes (+ 30137 Progenitors Group 6th card)
const DECK_ARCHETYPES: [[usize; 5]; 9] = [
    [0, 0, 1, 1, 4], // 0: 2 Spd / 2 Sta / 1 Wit (Long/Med Ace & Satono Diamond CM24)
    [0, 0, 1, 2, 4], // 1: 2 Spd / 1 Sta / 1 Pow / 1 Wit (Med Ace)
    [0, 0, 0, 2, 4], // 2: 3 Spd / 1 Pow / 1 Wit (Mile/Sprint Ace)
    [0, 0, 2, 4, 4], // 3: 2 Spd / 1 Pow / 2 Wit (Mile/Parent)
    [0, 0, 1, 4, 4], // 4: 2 Spd / 1 Sta / 2 Wit (Med/Parent)
    [0, 0, 3, 4, 4], // 5: 2 Spd / 1 Gut / 2 Wit (Guts/Mile Ace)
    [0, 0, 0, 4, 4], // 6: 3 Spd / 2 Wit (High Spd/Wit)
    [0, 0, 1, 2, 3], // 7: 2 Spd / 1 Sta / 1 Pow / 1 Gut (Balanced)
    [0, 0, 1, 1, 2], // 8: 2 Spd / 2 Sta / 1 Pow (Triple-1100+ Parent Farmer deck!)
];

/// Sample a domain-randomized support deck aligned with preset, mode & target stats (P0-6)
pub fn sample_deck(
    rng: &mut Xoshiro256PlusPlus,
    preset: CareerPreset,
    mode_parent: bool,
    target_stats: &[i32; 5],
) -> [SupportCard; 5] {
    if preset == CareerPreset::SatonoDiamondCm24 {
        return SATONO_106702_DECK;
    }

    let arch_idx = if mode_parent {
        // Weight 2 Spd / 2 Sta / 1 Pow (#8) & 2 Spd / 2 Sta / 1 Wit (#0) heavily for Triple-1100+ parents
        let choices = [8, 8, 8, 0, 0, 1, 3, 4];
        choices[rng.gen_range(0..choices.len())]
    } else if target_stats[1] >= 1100 {
        let choices = [0, 1, 4];
        choices[rng.gen_range(0..choices.len())]
    } else if target_stats[3] >= 1050 {
        let choices = [5, 7, 1, 3];
        choices[rng.gen_range(0..choices.len())]
    } else {
        rng.gen_range(0..8)
    };
    let specialties = DECK_ARCHETYPES[arch_idx];

    let mut deck = [SATONO_106702_DECK[0]; 5];

    for (i, &spec) in specialties.iter().enumerate() {
        let tier = rng.gen_range(0.0f32..1.0f32);
        let mut stat_bonus = [0.0f32; 5];
        stat_bonus[spec] = 1.0 + if rng.gen_bool(0.45) { 1.0 } else { 0.0 };
        if rng.gen_bool(0.40) {
            let sec = match spec {
                0 => 2,
                1 => 3,
                2 => 1,
                3 => 0,
                _ => 0,
            };
            stat_bonus[sec] = 1.0;
        }
        let mood_eff = if rng.gen_bool(0.60) {
            0.20 + 0.25 * tier
        } else {
            0.0
        };
        let wit_recov = if spec == 4 {
            rng.gen_range(2..=5)
        } else {
            0
        };
        deck[i] = SupportCard {
            specialty: spec,
            bond: rng.gen_range(20..=35),
            friendship_bonus: 0.20 + 0.16 * tier, // 20%..36%
            training_eff: 0.05 + 0.10 * tier,     // 5%..15%
            mood_eff,
            rainbow_mood_eff: if rng.gen_bool(0.15) { 0.40 } else { 0.0 },
            specialty_priority: if rng.gen_bool(0.12) {
                0.0
            } else {
                35.0 + 55.0 * tier
            },
            stat_bonus,
            sp_bonus: if rng.gen_bool(0.50) { 1.0 } else { 0.0 },
            hint_rate: 0.04 + 0.09 * tier,
            hint_value: 0.45 + 0.55 * rng.gen_range(0.0f32..1.0f32),
            race_bonus: 0.05 + 0.05 * if rng.gen_bool(0.5) { 1.0 } else { 0.0 },
            energy_cost_red: if rng.gen_bool(0.15) { 0.05 } else { 0.0 },
            failure_prot: if rng.gen_bool(0.15) { 0.10 } else { 0.0 },
            wit_friendship_recov: wit_recov,
            is_ramonu_unique: false,
        };
    }
    deck
}

pub fn sample_growth_rates(rng: &mut Xoshiro256PlusPlus, preset: CareerPreset) -> [i32; 5] {
    if preset == CareerPreset::SatonoDiamondCm24 {
        SATONO_106702_GROWTH // Exact 106702 NY Satono Diamond: [15, 15, 0, 0, 0] (P0-4)
    } else {
        GROWTH_TEMPLATES[rng.gen_range(0..GROWTH_TEMPLATES.len())]
    }
}

/// Sample randomized goal configuration (target stats, official GM base caps, target goddess, prefer_red_anchors)
pub fn sample_goals(
    rng: &mut Xoshiro256PlusPlus,
    preset: CareerPreset,
    mode_parent: bool,
) -> ([i32; 5], [i32; 5], [i32; 3], bool) {
    if preset == CareerPreset::SatonoDiamondCm24 {
        // Official GM base caps [1500, 1400, 1500, 1300, 1300] (P1-7);
        // 15★ Power + 3★ Guts initial blue sparks raise ONLY Power & Guts caps (live +64 Pow, +13 Gut)!
        let mut caps = GM_BASE_CAPS;
        caps[2] += rng.gen_range(58..=70); // 15★ Power cap boost (mean +64)
        caps[3] += rng.gen_range(10..=16); // 3★ Guts cap boost (mean +13)

        // 106702 CM24 Long S Ace targets
        let base = [1500, 1200, 1200, 900, 1180];
        let mut targets = [0i32; 5];
        for i in 0..5 {
            targets[i] = (base[i] + rng.gen_range(-20..=20)).clamp(800, caps[i]);
        }
        return (targets, caps, [5, 4, 3], true);
    }

    let base_targets: [i32; 5] = if mode_parent {
        const PARENT_PRESETS: [[i32; 5]; 5] = [
            [1120, 1120, 1120, 620, 650], // Triple-1100+ (SPD/STA/POW)
            [1100, 1120, 1120, 620, 800], // Triple-1100+ (live default parent_farmer goals)
            [1120, 1120, 1120, 620, 650], // Triple-1100+ extra weight
            [1150, 1100, 900, 650, 850],  // Stamina-heavy Long parent
            [1150, 800, 1150, 650, 900],  // Speed/Power Mile/Med parent
        ];
        PARENT_PRESETS[rng.gen_range(0..PARENT_PRESETS.len())]
    } else {
        const ACE_PRESETS: [[i32; 5]; 5] = [
            [1480, 1200, 1200, 900, 1180],
            [1480, 950, 1250, 950, 1180],
            [1480, 650, 1300, 1100, 1180],
            [1480, 600, 1300, 900, 1200],
            [1450, 1100, 1200, 1000, 1150],
        ];
        ACE_PRESETS[rng.gen_range(0..ACE_PRESETS.len())]
    };

    // Official GM base caps + 2 matching Blue Spark stat cap boosts
    let mut caps = GM_BASE_CAPS;
    let bs1 = rng.gen_range(0..5);
    let bs2 = rng.gen_range(0..5);
    caps[bs1] = (caps[bs1] + rng.gen_range(25..=50)).min(1650);
    caps[bs2] = (caps[bs2] + rng.gen_range(20..=40)).min(1650);

    let mut targets = [0i32; 5];
    for i in 0..5 {
        let jitter = rng.gen_range(-35..=35);
        targets[i] = (base_targets[i] + jitter).clamp(550, caps[i]);
    }

    let target_goddess = match rng.gen_range(0..10) {
        0..=4 => [5, 3, 3],
        5..=7 => [5, 4, 3],
        _ => [4, 4, 4],
    };

    let prefer_red_anchors = if mode_parent {
        rng.gen_bool(0.70)
    } else {
        rng.gen_bool(0.85)
    };

    (targets, caps, target_goddess, prefer_red_anchors)
}

/// Generate mandatory career goal schedule and Parent Farm `[SCHED]` G1 flags.
pub fn sample_schedules(
    rng: &mut Xoshiro256PlusPlus,
    preset: CareerPreset,
    mode_parent: bool,
) -> ([bool; 79], [bool; 79]) {
    let mut mandatory = [false; 79];
    let mut scheduled = [false; 79];

    mandatory[12] = true;
    mandatory[78] = true;

    if preset == CareerPreset::SatonoDiamondCm24 {
        // Exact all 10 Satono Diamond mandatory career goals:
        // Debut T12, Satsuki Sho T31, Japanese Derby T34, Kikuka Sho T44, Arima Kinen T48,
        // Osaka Hai T54, Tenno Sho Spring T56, Kyoto Daishoten T67, Tenno Sho Autumn T68,
        // Arima Kinen T72, plus GM Final T78
        for &t in &[31usize, 34, 44, 48, 54, 56, 67, 68, 72] {
            mandatory[t] = true;
        }
        return (mandatory, scheduled);
    }

    const ROUTES: [&[usize]; 4] = [
        &[24, 31, 34, 44, 56, 68, 72],
        &[23, 31, 34, 44, 57, 69, 71],
        &[23, 33, 35, 42, 54, 59, 66],
        &[24, 31, 34, 36, 47, 56, 60, 72],
    ];
    let route = ROUTES[rng.gen_range(0..ROUTES.len())];
    for &t in route {
        mandatory[t] = true;
    }

    if mode_parent {
        if rng.gen_bool(0.55) {
            // Dense 18-22 G1 Mile+Dirt/Turf parent schedule WITH real 3-5 consecutive race chains
            // (T44-T48, T51-T52, T67-T72) so PPO learns to hit all scheduled races AND properly
            // account for curing Skin Outbreak (Infirmary / Pal Date #2 / Blue Wisdom)!
            const DENSE_G1_TURNS: [usize; 23] = [
                23, 24, 31, 33, 34, 36, 37, 44, 45, 46, 47, 48, 51, 52, 54, 56, 57, 60, 67, 68,
                69, 70, 72,
            ];
            for &t in &DENSE_G1_TURNS {
                if !mandatory[t] && rng.gen_bool(0.88) {
                    scheduled[t] = true;
                }
            }
        } else {
            let g1_candidates: [usize; 22] = [
                23, 24, 31, 33, 34, 35, 36, 42, 44, 45, 46, 47, 48, 52, 54, 56, 57, 59, 60, 66,
                68, 71,
            ];
            let mut sched_count = 0;
            let max_sched = rng.gen_range(10..=14);
            for &t in &g1_candidates {
                if sched_count >= max_sched || mandatory[t] {
                    continue;
                }
                let prev1 = t >= 2 && (mandatory[t - 1] || scheduled[t - 1]);
                let prev2 = t >= 3 && (mandatory[t - 2] || scheduled[t - 2]);
                let next1 = t + 1 <= 78 && (mandatory[t + 1] || scheduled[t + 1]);
                let next2 = t + 2 <= 78 && (mandatory[t + 2] || scheduled[t + 2]);
                if (prev1 && prev2) || (prev1 && next1) || (next1 && next2) {
                    continue;
                }
                if rng.gen_bool(0.75) {
                    scheduled[t] = true;
                    sched_count += 1;
                }
            }
        }
    }

    (mandatory, scheduled)
}

/// Compute race win probability using official >1200 effective stat halving rule (Section 1B.3).
#[inline]
pub fn calc_race_win_prob(
    stats: &[i32; 5],
    sp: i32,
    mood: i32,
    turn: i32,
    grade: f32,
    is_scenario_race: bool,
) -> f32 {
    let eff = |s: i32| -> f32 {
        if s > 1200 {
            1200.0 + (s - 1200) as f32 * 0.5
        } else {
            s as f32
        }
    };
    let stat_power = 0.34 * eff(stats[0])
        + 0.24 * eff(stats[1])
        + 0.20 * eff(stats[2])
        + 0.10 * eff(stats[3])
        + 0.12 * eff(stats[4]);
    let skill_power = (sp as f32 * 0.08).min(140.0);
    let mood_bonus = (mood - 3) as f32 * 18.0;
    let power = stat_power + skill_power + mood_bonus;

    let base_bench = if turn <= 12 {
        130.0
    } else if turn <= 24 {
        175.0 + (turn - 12) as f32 * 7.5
    } else if turn <= 48 {
        265.0 + (turn - 24) as f32 * 9.5
    } else if turn <= 72 {
        495.0 + (turn - 48) as f32 * 9.5
    } else {
        730.0 + (turn - 72) as f32 * 16.0
    };

    let grade_adj = if is_scenario_race {
        match turn {
            24 => 15.0,
            48 => 35.0,
            72 => 55.0,
            _ => 75.0,
        }
    } else if grade >= 0.99 {
        20.0
    } else if grade >= 0.60 {
        0.0
    } else {
        -25.0
    };

    let diff = power - (base_bench + grade_adj);
    let prob = 1.0 / (1.0 + (-diff / 90.0).exp());
    prob.clamp(0.08, 0.98)
}

/// Non-training shard roll (starts Turn 3; uniform 1/3 color, 1/6 stat icon; empirical 2x rate).
#[inline]
pub fn roll_non_training_shard(rng: &mut Xoshiro256PlusPlus, turn: i32, double_prob: f64) -> Shard {
    if turn < 3 {
        return Shard {
            color: 0,
            stat_type: 0,
            is_double: false,
        };
    }
    Shard {
        color: rng.gen_range(1..=3) as u8,
        stat_type: rng.gen_range(0..6) as u8,
        is_double: rng.gen_bool(double_prob.clamp(0.0, 1.0)),
    }
}
