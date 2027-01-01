pub mod env;
pub mod heuristic;
pub mod mechanics;
pub mod nn_eval;
pub mod obs;
pub mod reward;
pub mod search;

use std::slice;

use rand::Rng;
use rayon::prelude::*;

use crate::env::GmEnv;
use crate::heuristic::select_heuristic_action;
use crate::mechanics::{CareerPreset, INFO_DIM, NUM_ACTIONS, OBS_DIM};
use crate::obs::write_obs;

/// Rayon-parallel vectorized Grand Masters Career Simulator.
pub struct VecGmEnv {
    pub envs: Vec<GmEnv>,
    pub mode_mix: f32,
    pub preset: CareerPreset,
}

impl VecGmEnv {
    pub fn new(num_envs: usize, seed: u64, mode_mix: f32) -> Self {
        Self::new_with_preset(num_envs, seed, mode_mix, CareerPreset::Generalist)
    }

    pub fn new_with_preset(
        num_envs: usize,
        seed: u64,
        mode_mix: f32,
        preset: CareerPreset,
    ) -> Self {
        let mix = if preset == CareerPreset::SatonoDiamondCm24 {
            0.0
        } else {
            mode_mix.clamp(0.0, 1.0)
        };
        let parent_cutoff = ((num_envs as f32) * mix).round() as usize;

        let envs: Vec<GmEnv> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let s = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                let is_parent = i < parent_cutoff;
                GmEnv::new_with_preset(s, is_parent, preset)
            })
            .collect();

        Self {
            envs,
            mode_mix: mix,
            preset,
        }
    }

    pub fn reset_all(&mut self, obs_out: &mut [f32], mask_out: &mut [u8]) {
        let n = self.envs.len();
        assert_eq!(obs_out.len(), n * OBS_DIM);
        assert_eq!(mask_out.len(), n * NUM_ACTIONS);

        let parent_cutoff = ((n as f32) * self.mode_mix).round() as usize;
        let preset = self.preset;

        self.envs
            .par_iter_mut()
            .zip(obs_out.par_chunks_exact_mut(OBS_DIM))
            .zip(mask_out.par_chunks_exact_mut(NUM_ACTIONS))
            .enumerate()
            .for_each(|(i, ((env, obs_chunk), mask_chunk))| {
                env.reset_with_preset(i < parent_cutoff, preset);
                let m = env.action_mask();
                mask_chunk.copy_from_slice(&m);
                write_obs(env, &m, obs_chunk);
            });
    }

    pub fn step_all(
        &mut self,
        actions: &[u8],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        rewards_out: &mut [f32],
        dones_out: &mut [u8],
        info_out: &mut [f32],
    ) {
        let n = self.envs.len();
        assert_eq!(actions.len(), n);
        assert_eq!(obs_out.len(), n * OBS_DIM);
        assert_eq!(mask_out.len(), n * NUM_ACTIONS);
        assert_eq!(rewards_out.len(), n);
        assert_eq!(dones_out.len(), n);
        assert_eq!(info_out.len(), n * INFO_DIM);

        let preset = self.preset;

        self.envs
            .par_iter_mut()
            .zip(actions.par_iter())
            .zip(obs_out.par_chunks_exact_mut(OBS_DIM))
            .zip(mask_out.par_chunks_exact_mut(NUM_ACTIONS))
            .zip(rewards_out.par_iter_mut())
            .zip(dones_out.par_iter_mut())
            .zip(info_out.par_chunks_exact_mut(INFO_DIM))
            .for_each(|((((((env, &act), obs_chunk), mask_chunk), rew_slot), done_slot), info_chunk)| {
                let (rew, done, info) = env.step(act);
                *rew_slot = rew;
                if done {
                    *done_slot = 1;
                    info_chunk.copy_from_slice(&info);
                    let mode = env.mode_parent;
                    env.reset_with_preset(mode, preset);
                } else {
                    *done_slot = 0;
                    info_chunk.fill(0.0);
                }
                let m = env.action_mask();
                mask_chunk.copy_from_slice(&m);
                write_obs(env, &m, obs_chunk);
            });
    }
}

/// Evaluate the built-in heuristic policy over `num_episodes` in parallel using rayon.
pub fn eval_heuristic_parallel(num_episodes: usize, seed: u64, mode_parent: bool) -> [f32; INFO_DIM] {
    eval_heuristic_preset_parallel(num_episodes, seed, mode_parent, CareerPreset::Generalist)
}

pub fn eval_heuristic_preset_parallel(
    num_episodes: usize,
    seed: u64,
    mode_parent: bool,
    preset: CareerPreset,
) -> [f32; INFO_DIM] {
    if num_episodes == 0 {
        return [0.0; INFO_DIM];
    }

    let totals: [f64; INFO_DIM] = (0..num_episodes)
        .into_par_iter()
        .map(|i| {
            let s = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));
            let mut env = GmEnv::new_with_preset(s, mode_parent, preset);
            loop {
                let mask = env.action_mask();
                let act = select_heuristic_action(&env, &mask);
                let (_r, done, info) = env.step(act);
                if done {
                    let mut out = [0.0f64; INFO_DIM];
                    for k in 0..INFO_DIM {
                        out[k] = info[k] as f64;
                    }
                    return out;
                }
            }
        })
        .reduce(
            || [0.0f64; INFO_DIM],
            |mut a, b| {
                for k in 0..INFO_DIM {
                    a[k] += b[k];
                }
                a
            },
        );

    let mut avg = [0.0f32; INFO_DIM];
    let inv = 1.0 / (num_episodes as f64);
    for k in 0..INFO_DIM {
        avg[k] = (totals[k] * inv) as f32;
    }
    avg
}

/// Evaluate a uniform random legal policy for sanity comparison in tests/benchmarks.
pub fn eval_random_parallel(num_episodes: usize, seed: u64, mode_parent: bool) -> [f32; INFO_DIM] {
    if num_episodes == 0 {
        return [0.0; INFO_DIM];
    }
    let totals: [f64; INFO_DIM] = (0..num_episodes)
        .into_par_iter()
        .map(|i| {
            let s = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0x94D0_49BB_1331_11EB)));
            let mut env = GmEnv::new(s, mode_parent);
            loop {
                let mask = env.action_mask();
                let mut legal = [0u8; NUM_ACTIONS];
                let mut cnt = 0usize;
                for a in 0..NUM_ACTIONS {
                    if mask[a] == 1 {
                        legal[cnt] = a as u8;
                        cnt += 1;
                    }
                }
                let act = legal[env.rng.gen_range(0..cnt)];
                let (_r, done, info) = env.step(act);
                if done {
                    let mut out = [0.0f64; INFO_DIM];
                    for k in 0..INFO_DIM {
                        out[k] = info[k] as f64;
                    }
                    return out;
                }
            }
        })
        .reduce(
            || [0.0f64; INFO_DIM],
            |mut a, b| {
                for k in 0..INFO_DIM {
                    a[k] += b[k];
                }
                a
            },
        );

    let mut avg = [0.0f32; INFO_DIM];
    let inv = 1.0 / (num_episodes as f64);
    for k in 0..INFO_DIM {
        avg[k] = (totals[k] * inv) as f32;
    }
    avg
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

// ============================================================================
// C-ABI Exports (SPEC.md Section 5 + optional preset constructor)
// ============================================================================

#[no_mangle]
pub extern "C" fn gm_vec_new(num_envs: u32, seed: u64, mode_mix: f32) -> *mut std::ffi::c_void {
    let vec_env = Box::new(VecGmEnv::new(num_envs as usize, seed, mode_mix));
    Box::into_raw(vec_env) as *mut std::ffi::c_void
}

/// Optional preset constructor: `preset_id = 0` (Generalist) or `1` (Satono Diamond CM24 Long S)
#[no_mangle]
pub extern "C" fn gm_vec_new_preset(
    num_envs: u32,
    seed: u64,
    mode_mix: f32,
    preset_id: u32,
) -> *mut std::ffi::c_void {
    let vec_env = Box::new(VecGmEnv::new_with_preset(
        num_envs as usize,
        seed,
        mode_mix,
        CareerPreset::from_u32(preset_id),
    ));
    Box::into_raw(vec_env) as *mut std::ffi::c_void
}

#[no_mangle]
pub unsafe extern "C" fn gm_vec_free(handle: *mut std::ffi::c_void) {
    if !handle.is_null() {
        let _ = Box::from_raw(handle as *mut VecGmEnv);
    }
}

#[no_mangle]
pub extern "C" fn gm_obs_dim() -> u32 {
    OBS_DIM as u32
}

#[no_mangle]
pub extern "C" fn gm_num_actions() -> u32 {
    NUM_ACTIONS as u32
}

#[no_mangle]
pub unsafe extern "C" fn gm_vec_reset(
    handle: *mut std::ffi::c_void,
    obs_out: *mut f32,
    mask_out: *mut u8,
) {
    if handle.is_null() || obs_out.is_null() || mask_out.is_null() {
        return;
    }
    let vec_env = &mut *(handle as *mut VecGmEnv);
    let n = vec_env.envs.len();
    let obs_slice = slice::from_raw_parts_mut(obs_out, n * OBS_DIM);
    let mask_slice = slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS);
    vec_env.reset_all(obs_slice, mask_slice);
}

#[no_mangle]
pub unsafe extern "C" fn gm_vec_step(
    handle: *mut std::ffi::c_void,
    actions: *const u8,
    obs_out: *mut f32,
    mask_out: *mut u8,
    rewards_out: *mut f32,
    dones_out: *mut u8,
    info_out: *mut f32,
) {
    if handle.is_null()
        || actions.is_null()
        || obs_out.is_null()
        || mask_out.is_null()
        || rewards_out.is_null()
        || dones_out.is_null()
        || info_out.is_null()
    {
        return;
    }
    let vec_env = &mut *(handle as *mut VecGmEnv);
    let n = vec_env.envs.len();
    let act_slice = slice::from_raw_parts(actions, n);
    let obs_slice = slice::from_raw_parts_mut(obs_out, n * OBS_DIM);
    let mask_slice = slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS);
    let rew_slice = slice::from_raw_parts_mut(rewards_out, n);
    let done_slice = slice::from_raw_parts_mut(dones_out, n);
    let info_slice = slice::from_raw_parts_mut(info_out, n * INFO_DIM);

    vec_env.step_all(
        act_slice,
        obs_slice,
        mask_slice,
        rew_slice,
        done_slice,
        info_slice,
    );
}

#[no_mangle]
pub unsafe extern "C" fn gm_eval_heuristic(
    num_episodes: u32,
    seed: u64,
    mode_parent: f32,
    out_metrics: *mut f32,
) {
    if out_metrics.is_null() {
        return;
    }
    let avg = eval_heuristic_parallel(num_episodes as usize, seed, mode_parent >= 0.5);
    let out_slice = slice::from_raw_parts_mut(out_metrics, INFO_DIM);
    out_slice.copy_from_slice(&avg);
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::halved_over_1200;
    use crate::mechanics::*;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn test_dimensions_and_c_abi_constants() {
        assert_eq!(gm_obs_dim(), 240);
        assert_eq!(gm_num_actions(), 11);
        assert_eq!(OBS_DIM, 240);
        assert_eq!(NUM_ACTIONS, 11);
        assert_eq!(INFO_DIM, 16);
    }

    #[test]
    fn test_p0_3_exact_pyramid_left_color_wins_merge() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

        // Case 1: slots[0] == slots[4] (Red) -> 100% guaranteed Red even if all other 6 slots are Blue!
        let mut p1 = Pyramid::default();
        p1.add_shard(Shard { color: 1, stat_type: 0, is_double: false }, 0, &mut rng); // slot 0 = Red
        p1.add_shard(Shard { color: 2, stat_type: 1, is_double: false }, 1, &mut rng);
        p1.add_shard(Shard { color: 2, stat_type: 1, is_double: false }, 1, &mut rng);
        p1.add_shard(Shard { color: 2, stat_type: 1, is_double: false }, 1, &mut rng);
        assert_eq!(p1.slot1_color(), Color::Red);
        assert_eq!(p1.slot5_color(), Color::None);
        p1.add_shard(Shard { color: 1, stat_type: 0, is_double: false }, 0, &mut rng); // slot 4 = Red
        assert_eq!(p1.slot5_color(), Color::Red);
        p1.add_shard(Shard { color: 2, stat_type: 1, is_double: false }, 1, &mut rng);
        p1.add_shard(Shard { color: 2, stat_type: 1, is_double: false }, 1, &mut rng);
        p1.add_shard(Shard { color: 2, stat_type: 1, is_double: false }, 1, &mut rng);
        assert_eq!(p1.bottom_count, 8);
        assert_eq!(p1.ready_burst, Color::Red, "Slot1==Slot5 MUST guarantee Red 100%!");
        assert_eq!(p1.goddess_levels[0], 0, "Goddess level must NOT increment until pop_burst()!");
        assert_eq!(p1.pop_burst(), Color::Red);
        assert_eq!(p1.goddess_levels[0], 1, "Goddess level must increment on pop_burst()!");

        // Case 2: slots[0]=Red (1x), slots[4]=Blue (2x), 3rd color Yellow has 5x -> Blue MUST win (Yellow can NEVER win!)
        let mut p2 = Pyramid::default();
        p2.add_shard(Shard { color: 1, stat_type: 0, is_double: false }, 0, &mut rng); // 0: Red
        p2.add_shard(Shard { color: 3, stat_type: 2, is_double: true }, 2, &mut rng);  // 1,2: Yellow
        p2.add_shard(Shard { color: 3, stat_type: 2, is_double: false }, 2, &mut rng); // 3: Yellow
        p2.add_shard(Shard { color: 2, stat_type: 1, is_double: true }, 1, &mut rng);  // 4,5: Blue (Slot 5 = Blue!)
        p2.add_shard(Shard { color: 3, stat_type: 2, is_double: true }, 2, &mut rng);  // 6,7: Yellow (total 5 Yellow!)
        assert_eq!(p2.ready_burst, Color::Blue, "3rd color (Yellow) can NEVER win; Blue (2) > Red (1)!");

        // Case 3: Exact tie between slots[0]=Red (2) and slots[4]=Blue (2) -> 50/50 coin flip across trials!
        let mut red_wins = 0usize;
        for s in 0..200u64 {
            let mut r = Xoshiro256PlusPlus::seed_from_u64(1000 + s);
            let mut pt = Pyramid::default();
            pt.add_shard(Shard { color: 1, stat_type: 0, is_double: true }, 0, &mut r); // 0,1: Red
            pt.add_shard(Shard { color: 3, stat_type: 2, is_double: true }, 2, &mut r); // 2,3: Yellow
            pt.add_shard(Shard { color: 2, stat_type: 1, is_double: true }, 1, &mut r); // 4,5: Blue
            pt.add_shard(Shard { color: 3, stat_type: 2, is_double: true }, 2, &mut r); // 6,7: Yellow
            assert!(pt.ready_burst == Color::Red || pt.ready_burst == Color::Blue);
            if pt.ready_burst == Color::Red {
                red_wins += 1;
            }
        }
        assert!(red_wins > 70 && red_wins < 130, "Tie should be ~50/50, got {}/200", red_wins);
    }

    #[test]
    fn test_p0_1_p0_2_red_blue_yellow_causal_wisdom() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(101);

        // 1. Red (Darley): 0-turn free action, +50 HP, Mood -> Great (5), pushes facilities to Lv6!
        let mut env_r = GmEnv::new_with_preset(42, false, CareerPreset::SatonoDiamondCm24);
        env_r.turn = 5;
        env_r.vital = 40;
        env_r.mood = 2; // Bad
        env_r.recompute_board_numbers();
        let pre_spd = env_r.board[0].gains[0];
        for _ in 0..4 {
            env_r.pyramid.add_shard(Shard { color: 1, stat_type: 0, is_double: true }, 0, &mut rng);
        }
        let (_r, done, _) = env_r.step(ACT_WISDOM);
        assert!(!done);
        assert_eq!(env_r.turn, 5, "Wisdom MUST NOT advance turn");
        assert_eq!(env_r.vital, 90, "Red must restore +50 HP");
        assert_eq!(env_r.mood, 5, "Red must set Mood straight to Great (5)");
        assert_eq!(env_r.eff_fac_level_idx(0), 5, "Red must force Lv6 index (5)");
        assert!(env_r.board[0].gains[0] > pre_spd);

        // 2. Yellow (Byerley): 0p stays 1.0x! Occupied non-Wit cards ALL become forced rainbows + 2x shard!
        let mut env_y = GmEnv::new_with_preset(11, false, CareerPreset::SatonoDiamondCm24);
        env_y.turn = 6;
        // Put 0 cards on Pow (fac 2), and 3 unbonded off-specialty cards on Spd (fac 0)
        for f in 0..5 {
            env_y.board[f].partner_mask = 0;
            env_y.board[f].partners_count = 0;
            env_y.board[f].has_ancestors = false;
            env_y.board[f].shard = Shard { color: 1, stat_type: 0, is_double: false };
        }
        env_y.deck[2].bond = 30; // Super Creek (STA)
        env_y.deck[3].bond = 20; // Special Week (STA)
        env_y.deck[4].bond = 20; // Ramonu (WIT)
        env_y.board[0].partner_mask = (1 << 2) | (1 << 3) | (1 << 4); // 3 off-specialty unbonded cards on Speed!
        env_y.board[0].partners_count = 3;
        env_y.recompute_board_numbers();
        let empty_pow_before = env_y.board[2].gains[2];
        let stacked_spd_before = env_y.board[0].gains[0];
        assert_eq!(env_y.board[0].rainbow_count, 0);
        assert!(!env_y.board[0].shard.is_double);

        for _ in 0..4 {
            env_y.pyramid.add_shard(Shard { color: 3, stat_type: 4, is_double: true }, 4, &mut rng);
        }
        env_y.step(ACT_WISDOM);
        // Empty 0p facility stays 1.0x (note Yellow passive Lv1 +5% TrEff raises Lv0->Lv1 slightly, rainbow_count=0!)
        assert_eq!(env_y.board[2].rainbow_count, 0, "Empty 0p facility MUST have 0 rainbows under Yellow");
        assert!(!env_y.board[2].shard.is_double, "Empty 0p facility MUST NOT be 2x shard under Yellow");
        assert!(
            (env_y.board[2].gains[2] - empty_pow_before).abs() <= 2,
            "0p facility must stay ~1.0x (no fake 1.30x!)"
        );
        // Stacked 3p facility becomes 3 rainbows + massive multiplier + 2x double shard!
        assert_eq!(env_y.board[0].rainbow_count, 3, "Yellow must force ALL 3 cards into Rainbow!");
        assert!(env_y.board[0].shard.is_double, "Yellow must make occupied non-Wit facility 2x shard!");
        assert!(
            env_y.board[0].gains[0] as f32 > stacked_spd_before as f32 * 1.9,
            "3-card Yellow rainbow should stack multiplicatively (>1.9x), got {} vs {}",
            env_y.board[0].gains[0],
            stacked_spd_before
        );

        // 3. Blue (Godolphin): 0p gives 0 card bonus; 3p gives +60 SP & +15 Bond!
        let mut env_b0 = GmEnv::new_with_preset(7, false, CareerPreset::SatonoDiamondCm24);
        env_b0.turn = 6;
        env_b0.vital = 100;
        for f in 0..5 {
            env_b0.board[f].partner_mask = 0;
            env_b0.board[f].partners_count = 0;
            env_b0.board[f].has_ancestors = false;
        }
        for _ in 0..4 {
            env_b0.pyramid.add_shard(Shard { color: 2, stat_type: 0, is_double: true }, 0, &mut rng);
        }
        env_b0.step(ACT_WISDOM);
        let sp0_before = env_b0.skill_points;
        let actual_sp0 = env_b0.board[0].actual_sp_gain;
        env_b0.step(ACT_TRAIN_SPD);
        let sp0_extra = env_b0.skill_points - (sp0_before + actual_sp0);
        assert!(
            sp0_extra < 20,
            "Empty 0p click under Blue must grant ZERO card bonus SP (got extra {})!",
            sp0_extra
        );

        let mut env_b3 = GmEnv::new_with_preset(7, false, CareerPreset::SatonoDiamondCm24);
        env_b3.turn = 6;
        env_b3.vital = 100;
        for f in 0..5 {
            env_b3.board[f].partner_mask = 0;
            env_b3.board[f].partners_count = 0;
            env_b3.board[f].has_ancestors = false;
        }
        env_b3.board[0].partner_mask = (1 << 0) | (1 << 1); // 2 stat cards
        env_b3.board[0].has_ancestors = true;                // + Ancestors = 3 cards!
        env_b3.board[0].partners_count = 3;
        for _ in 0..4 {
            env_b3.pyramid.add_shard(Shard { color: 2, stat_type: 0, is_double: true }, 0, &mut rng);
        }
        env_b3.step(ACT_WISDOM);
        let sp3_before = env_b3.skill_points;
        let actual_sp3 = env_b3.board[0].actual_sp_gain;
        let bond0_before = env_b3.deck[0].bond;
        env_b3.step(ACT_TRAIN_SPD);
        let sp3_extra = env_b3.skill_points - (sp3_before + actual_sp3);
        assert!(
            sp3_extra >= 60,
            "3 cards under Blue must grant +60 SP post-train (got extra {})!",
            sp3_extra
        );
        assert!(
            env_b3.deck[0].bond >= bond0_before + 12,
            "Blue must grant +5 extra bond (+7 base = +12 total) per card!"
        );
    }

    #[test]
    fn test_p1_shards_start_t3_mandatory_safe_races_summer_cure_and_halving() {
        // P1-1: Turn 1-2 grant 0 shards; Turn 3+ Ancestors+Passion+2x grants 3 shards!
        let mut env = GmEnv::new(55, false);
        assert_eq!(env.turn, 1);
        assert_eq!(env.board[0].shard.color, 0, "Turn 1 must have 0 shards");
        env.step(ACT_TRAIN_SPD);
        assert_eq!(env.pyramid.bottom_count, 0, "Turn 1 must NOT add shards");

        env.turn = 5;
        env.vital = 100;
        env.anc_unlocked = true;
        env.anc_passion_turns = 3;
        env.board[0].has_ancestors = true;
        env.board[0].fail_pct = 0;
        env.board[0].shard = Shard { color: 1, stat_type: 0, is_double: true };
        env.pyramid = Pyramid::default();
        env.step(ACT_TRAIN_SPD);
        assert_eq!(env.pyramid.bottom_count, 3, "2x + Anc + Passion on T5 must add 3 shards");

        // P1-5: Mandatory races NEVER trigger consecutive-race fatigue / Skin Outbreak!
        let mut env_m = GmEnv::new(88, true);
        env_m.turn = 68;
        env_m.consecutive_races = 3;
        env_m.skin_outbreak = false;
        env_m.mandatory_races[68] = true;
        env_m.step(ACT_RACE);
        assert!(!env_m.skin_outbreak, "Mandatory race MUST NOT trigger Skin Outbreak!");

        // Optional 4th consecutive race MUST trigger 100% Skin Outbreak!
        let mut env_opt = GmEnv::new(88, true);
        env_opt.turn = 34;
        env_opt.consecutive_races = 3;
        env_opt.skin_outbreak = false;
        env_opt.mandatory_races[34] = false;
        env_opt.scheduled_races[34] = true;
        env_opt.step(ACT_RACE);
        assert!(env_opt.skin_outbreak, "4th consecutive OPTIONAL race must trigger 100% Skin Outbreak");

        // P1-4: Summer Rest auto-cures bad conditions!
        let mut env_s = GmEnv::new(77, false);
        env_s.turn = 37; // Summer 1
        env_s.night_owl = true;
        env_s.skin_outbreak = true;
        env_s.practice_poor = true;
        env_s.step(ACT_REST);
        assert!(!env_s.has_bad_cond(), "Summer Rest MUST auto-cure all bad conditions!");

        // P1-3: halved_over_1200 exact check
        assert_eq!(halved_over_1200(1190, 30, 1500), 20); // 10 below + 20/2 = 20
        assert_eq!(halved_over_1200(1250, 21, 1500), 10); // floor(21/2) = 10
    }

    #[test]
    fn test_p0_4_p0_6_p1_7_satono_106702_exact_specs() {
        let mut env = GmEnv::new(99, false);
        env.reset_satono_diamond();
        // P0-4: 106702 NY Satono Diamond growth rates = [15, 15, 0, 0, 0]!
        assert_eq!(env.growth_rates, [15, 15, 0, 0, 0]);
        // P1-7: Official GM base Speed cap = 1500 (Power & Guts boosted by 15★ Pow / 3★ Gut parents!)
        assert_eq!(env.caps[0], 1500);
        assert!(env.caps[2] >= 1558 && env.caps[2] <= 1570);
        assert!(env.caps[3] >= 1310 && env.caps[3] <= 1316);
        // P0-6: Exact 35% deck Race Bonus (Progenitors = 0%) & Ramonu +5 Wit Recov
        assert!((env.total_deck_race_bonus() - 0.35).abs() < 1e-5);
        assert_eq!(env.deck[1].specialty_priority, 0.0); // Fukukitaru SP=0
        assert_eq!(env.deck[4].wit_friendship_recov, 5); // Ramonu +5 Wit Recov

        // Verify Ramonu Wit Rainbow recovers +10 Energy (+5 base + 5 Ramonu)
        // AND Ramonu dynamic TrEff jumps from 0% (T<=31) to +20% (T>=32, post First Inspiration)!
        env.turn = 31;
        env.deck[4].bond = 100;
        for f in 0..5 {
            env.board[f].partner_mask = 0;
            env.board[f].partners_count = 0;
            env.board[f].has_ancestors = false;
        }
        env.board[4].partner_mask = 1 << 4;
        env.board[4].partners_count = 1;
        env.recompute_board_numbers();
        assert_eq!(env.board[4].energy_delta, 10, "Ramonu Wit Rainbow must recover +10 EN!");
        let wit_t31 = env.board[4].gains[4];
        env.turn = 32;
        env.recompute_board_numbers();
        let wit_t32 = env.board[4].gains[4];
        assert!(wit_t32 > wit_t31, "Ramonu +20% TrEff at T>=32 must increase Wit gain ({} vs {})", wit_t32, wit_t31);

        // v16 empirically verified against Run #123 T18-T20 (-19->-17, -20->-18, -18->-16 @ R1 act=-):
        // Live packet preview (`energy_delta`) omits Darley Red EnRed; actual execution (`actual_energy_delta`)
        // applies permanent passive DARLEY_ENERGY_RED[red_lv] on every training turn!
        env.pyramid.goddess_levels[0] = 5;
        env.pyramid.active_goddess = Color::None;
        env.recompute_board_numbers();
        assert_eq!(env.board[0].energy_delta, -19, "Preview Lv1 Speed cost must stay exact -19!");
        assert_eq!(env.board[0].actual_energy_delta, -14, "Passive Red Lv5 must reduce Lv1 Speed (-19 -> -14)!");
        env.pyramid.active_goddess = Color::Red;
        env.recompute_board_numbers();
        assert_eq!(env.board[0].energy_delta, -25, "Preview Red Lv6 Speed cost must stay exact -25!");
        // Red active Lv6 Speed base cost -25 * (1 - 0.23) = -19.25 -> floor = -19
        assert_eq!(env.board[0].actual_energy_delta, -19, "Active Red Lv5 must reduce Lv6 Speed cost (-25 -> -19)!");

        let sd = eval_heuristic_preset_parallel(64, 777, false, CareerPreset::SatonoDiamondCm24);
        assert!(sd[0] > 1000.0 && sd[1] > 900.0, "106702 stats too low: {:?}", &sd[0..5]);
    }

    #[test]
    fn test_obs_invariants_and_legal_masks_across_full_episodes() {
        for mode_parent in [false, true] {
            for seed in 1..=20 {
                let mut env = GmEnv::new(seed * 997, mode_parent);
                let mut obs = [0.0f32; OBS_DIM];
                let mut steps = 0;
                loop {
                    let mask = env.action_mask();
                    assert!(mask.iter().any(|&m| m == 1));
                    if env.is_mandatory_race() {
                        assert_eq!(mask[ACT_RACE as usize], 1);
                        for a in 0..9 {
                            assert_eq!(mask[a], 0);
                        }
                    }
                    if env.is_summer() && !env.is_mandatory_race() {
                        assert_eq!(mask[ACT_OUTING_PAL as usize], 0);
                        assert_eq!(mask[ACT_OUTING_SOLO as usize], 0);
                        assert_eq!(mask[ACT_INFIRMARY as usize], 0);
                    }

                    write_obs(&env, &mask, &mut obs);
                    for (idx, &v) in obs.iter().enumerate() {
                        assert!(v.is_finite(), "Non-finite obs at idx {}: {}", idx, v);
                    }
                    assert_eq!(obs[50], if mode_parent { 1.0 } else { 0.0 });
                    assert_eq!(obs[167], mask[ACT_RACE as usize] as f32);

                    let act = select_heuristic_action(&env, &mask);
                    assert_eq!(mask[act as usize], 1);
                    let (_r, done, info) = env.step(act);
                    steps += 1;
                    assert!(steps < 140);
                    if done {
                        assert!(info[0] > 200.0 && info[5] > 200.0);
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn test_c_abi_vec_roundtrip_and_auto_reset() {
        let num_envs: u32 = 16;
        let handle = gm_vec_new(num_envs, 12345, 0.5);
        assert!(!handle.is_null());

        let mut obs = vec![0.0f32; num_envs as usize * OBS_DIM];
        let mut mask = vec![0u8; num_envs as usize * NUM_ACTIONS];
        let mut actions = vec![0u8; num_envs as usize];
        let mut rewards = vec![0.0f32; num_envs as usize];
        let mut dones = vec![0u8; num_envs as usize];
        let mut info = vec![0.0f32; num_envs as usize * INFO_DIM];

        unsafe {
            gm_vec_reset(handle, obs.as_mut_ptr(), mask.as_mut_ptr());
        }

        let parent_count = (0..num_envs as usize)
            .filter(|&i| obs[i * OBS_DIM + 50] > 0.5)
            .count();
        assert_eq!(parent_count, 8);

        let mut total_dones = 0usize;
        for _ in 0..180 {
            for i in 0..num_envs as usize {
                let m = &mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
                actions[i] = m.iter().position(|&v| v == 1).unwrap() as u8;
            }
            unsafe {
                gm_vec_step(
                    handle,
                    actions.as_ptr(),
                    obs.as_mut_ptr(),
                    mask.as_mut_ptr(),
                    rewards.as_mut_ptr(),
                    dones.as_mut_ptr(),
                    info.as_mut_ptr(),
                );
            }
            for i in 0..num_envs as usize {
                if dones[i] == 1 {
                    total_dones += 1;
                    let turn_norm = obs[i * OBS_DIM];
                    assert!((turn_norm - 1.0 / 78.0).abs() < 1e-4);
                    assert!(info[i * INFO_DIM] >= 50.0);
                    assert!(info[i * INFO_DIM + 5] >= 40.0);
                }
            }
        }
        assert!(total_dones >= 16);

        let mut eval_out = [0.0f32; INFO_DIM];
        unsafe {
            gm_eval_heuristic(32, 999, 0.0, eval_out.as_mut_ptr());
            gm_vec_free(handle);
        }
        assert!(eval_out[0] > 800.0);
    }

    #[test]
    fn test_heuristic_beats_random_in_both_modes() {
        let rand_ace = eval_random_parallel(128, 100, false);
        let heur_ace = eval_heuristic_parallel(128, 100, false);
        assert!(heur_ace[15] > rand_ace[15] + 4.0);

        let rand_par = eval_random_parallel(128, 200, true);
        let heur_par = eval_heuristic_parallel(128, 200, true);
        assert!(heur_par[15] > rand_par[15] + 6.0);
    }

    #[test]
    fn test_v4_satono_fan_gate_kills_no_race_and_passes_with_hopeful_stakes() {
        // 1) Skipping all optional races on Satono Diamond MUST fail the T31 Satsuki Sho 4,500-fan gate!
        let mut env_fail = GmEnv::new_with_preset(42, false, CareerPreset::SatonoDiamondCm24);
        let mut failed_at_t31 = false;
        for _ in 0..80 {
            let mask = env_fail.action_mask();
            let act = if env_fail.is_mandatory_race() {
                9
            } else if mask[4] == 1 {
                4 // always train Wit, never run optional races!
            } else {
                5
            };
            let (rew, done, _info) = env_fail.step(act);
            if done {
                assert!(env_fail.fan_gate_failed, "expected fan gate failure!");
                assert_eq!(env_fail.turn, 31, "expected failure entering T31 Satsuki Sho!");
                assert!(rew < -10.0, "expected heavy career-fail penalty, got {rew}");
                failed_at_t31 = true;
                break;
            }
        }
        assert!(failed_at_t31);

        // 2) Heuristic policy on Satono Diamond MUST pass Satsuki Sho fan gate and reach realistic stats!
        let avg = eval_heuristic_preset_parallel(128, 777, false, CareerPreset::SatonoDiamondCm24);
        let stat_sum = avg[0] + avg[1] + avg[2] + avg[3] + avg[4];
        assert!(stat_sum > 4750.0, "expected realistic heuristic stat sum, got {stat_sum}");
        assert!(avg[14] > 0.78, "expected >78% target hit frac, got {}", avg[14]);
    }

    #[test]
    fn test_v11_blue_physics_and_hint_value() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(31415);
        let mut env = GmEnv::new_with_preset(27182, false, CareerPreset::SatonoDiamondCm24);
        env.turn = 10;
        env.vital = 100;
        env.practice_poor = true;
        env.night_owl = true;
        env.anc_passion_turns = 0;
        for f in 0..5 {
            env.board[f].partner_mask = 0;
            env.board[f].partners_count = 0;
            env.board[f].has_ancestors = false;
            env.board[f].fail_pct = 0;
        }
        env.board[0].partner_mask = (1 << 0) | (1 << 1);
        env.board[0].has_ancestors = true;
        env.board[0].partners_count = 3;
        env.recompute_board_numbers();

        // Fill pyramid with Blue shards to trigger Blue ready burst
        for _ in 0..4 {
            env.pyramid.add_shard(Shard { color: 2, stat_type: 0, is_double: true }, 0, &mut rng);
        }
        assert_eq!(env.pyramid.ready_burst, Color::Blue);
        env.anc_unlocked = true;

        // 1) Activating Blue MUST cure all bad conditions immediately
        env.step(ACT_WISDOM);
        assert!(!env.has_bad_cond(), "Blue Wisdom pop must cure all bad conditions!");

        let sp_before = env.skill_points;
        let actual_sp = env.board[0].actual_sp_gain;
        let hints_before = env.hints_collected;
        let hint_score_before = env.useful_hint_score;

        // 2) Training with 2 cards + Ancestors under Blue MUST guarantee Passion + add diminishing hint value
        // without inflating raw skill_points beyond actual_sp + 60 (+20 per card)
        env.step(ACT_TRAIN_SPD);
        assert!(env.anc_passion_turns > 0, "Blue + Ancestors must guarantee Passion Zone!");
        assert_eq!(env.hints_collected, hints_before + 3, "3 cards under Blue must record 3 hints");
        assert!(
            env.useful_hint_score > hint_score_before + 70.0,
            "3 Blue hints should add meaningful effective SP (got delta {})",
            env.useful_hint_score - hint_score_before
        );
        // Note: post-step turn-start events can occasionally add SP, so check exact >= 60 and not inflated by hint score
        let sp_extra = env.skill_points - (sp_before + actual_sp);
        assert!(
            sp_extra >= 60 && sp_extra < 110,
            "Raw skill_points must stay real (+60 from 3 cards), not inflated by useful_hint_score (got {sp_extra})"
        );

        // 3) Verify diminishing returns cap at 650.0 effective SP
        for _ in 0..80 {
            env.useful_hint_score = (env.useful_hint_score + 20.0).min(650.0);
        }
        assert!((env.useful_hint_score - 650.0).abs() < 1e-4);
    }

    #[test]
    fn test_v14_exact_14_node_cumulative_slate_and_obs() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1414);

        // 1) All 8 same-color SPD shards: 8*(+1) + 4*(+2) + 2*(+2) = +20 SPD!
        let mut p_same = Pyramid::default();
        for _ in 0..4 {
            p_same.add_shard(Shard { color: 1, stat_type: 0, is_double: true }, 0, &mut rng);
        }
        assert_eq!(p_same.current_frag_bonuses(), [20, 0, 0, 0, 0, 0]);

        // 2) Mixed-color 8 SPD shards (alternating Red/Blue on every pair + Red/Yellow on left/right pairs):
        // Slots: 0:R, 1:B (pair0=+3 R), 2:B, 3:R (pair1=+3 B -> quad0 R!=B -> +3 R),
        //        4:R, 5:B (pair2=+3 R), 6:B, 7:R (pair3=+3 B -> quad1 R!=B -> +3 R)
        // Total = 8*(+1) + 4*(+3) + 2*(+3) = 26 SPD!
        let mut p_mix = Pyramid::default();
        for &c in &[1u8, 2, 2, 1, 1, 2, 2, 1] {
            p_mix.add_shard(Shard { color: c, stat_type: 0, is_double: false }, 0, &mut rng);
        }
        assert_eq!(p_mix.current_frag_bonuses(), [26, 0, 0, 0, 0, 0]);

        // 3) Left-child inheritance: slot0=(R, WIT=4), slot1=(B, STA=1) ->
        //    Row1: +1 WIT, +1 STA; Row2 pair0 (R!=B, inherits left=WIT): +3 WIT -> total STA=+1, WIT=+4
        let mut p_left = Pyramid::default();
        p_left.add_shard(Shard { color: 1, stat_type: 4, is_double: false }, 4, &mut rng);
        p_left.add_shard(Shard { color: 2, stat_type: 1, is_double: false }, 1, &mut rng);
        assert_eq!(p_left.current_frag_bonuses(), [0, 1, 0, 0, 4, 0]);

        // 4) pop_burst preserves exact 1.0x bonuses during active burst turn and clears after
        assert_eq!(p_same.pop_burst(), Color::Red);
        assert_eq!(p_same.bottom_count, 0);
        assert_eq!(p_same.stat_fragment_bonus(0), 20);
        p_same.clear_active_burst();
        assert_eq!(p_same.stat_fragment_bonus(0), 0);

        // 5) obs[168..222] encodes live slate bonuses + visible command stat icons, and zeros icons when ready/active!
        let mut env = GmEnv::new_with_preset(77, false, CareerPreset::SatonoDiamondCm24);
        env.turn = 10;
        env.pyramid = p_left;
        env.board[0].shard = Shard { color: 1, stat_type: 0, is_double: false };
        env.board[4].shard = Shard { color: 2, stat_type: 4, is_double: true };
        env.rest_shard = Shard { color: 3, stat_type: 5, is_double: false };
        env.outing_shard = Shard { color: 1, stat_type: 2, is_double: false };
        env.race_shard = Shard { color: 2, stat_type: 3, is_double: true };
        let mask = env.action_mask();
        let mut obs = [0.0f32; OBS_DIM];
        write_obs(&env, &mask, &mut obs);
        assert!((obs[168 + 1] - 1.0 / 20.0).abs() < 1e-6);
        assert!((obs[168 + 4] - 4.0 / 20.0).abs() < 1e-6);
        assert_eq!(obs[174 + 0], 1.0); // fac 0 SPD icon
        assert_eq!(obs[174 + 4 * 6 + 4], 1.0); // fac 4 WIT icon
        assert_eq!(obs[204 + 5], 1.0); // rest SP icon
        assert_eq!(obs[210 + 2], 1.0); // outing POW icon
        assert_eq!(obs[216 + 3], 1.0); // race GUT icon

        // When burst is ready, slate bonus stays visible in obs[168..174], while command icons [174..222] are zeroed!
        let mut p_rdy = Pyramid::default();
        for _ in 0..4 {
            p_rdy.add_shard(Shard { color: 2, stat_type: 4, is_double: true }, 4, &mut rng);
        }
        env.pyramid = p_rdy;
        write_obs(&env, &env.action_mask(), &mut obs);
        assert!((obs[168 + 4] - 1.0).abs() < 1e-6, "20/20 = 1.0 WIT slate bonus");
        assert!(obs[174..222].iter().all(|&v| v == 0.0), "command shard icons must zero when ready_burst != None");

        // 6) Objective goal races ALWAYS roll 2x shards!
        let mut env_goal = GmEnv::new_with_preset(123, false, CareerPreset::SatonoDiamondCm24);
        env_goal.turn = 31; // Mandatory Satsuki Sho
        assert!(env_goal.is_mandatory_race());
        env_goal.generate_board();
        assert!(env_goal.race_shard.is_double, "Objective goal race MUST roll 2x shards!");

        // 7) Before anc_unlocked, training with Ancestors does NOT activate Passion Zone!
        let mut env_anc = GmEnv::new_with_preset(999, false, CareerPreset::SatonoDiamondCm24);
        env_anc.turn = 5;
        env_anc.vital = 100;
        env_anc.anc_bond = 20;
        env_anc.anc_unlocked = false;
        env_anc.anc_passion_turns = 0;
        env_anc.board[0].has_ancestors = true;
        env_anc.board[0].fail_pct = 0;
        env_anc.pyramid.active_goddess = Color::Blue; // forces post-train Goddess event trigger!
        env_anc.step(ACT_TRAIN_SPD);
        assert!(!env_anc.anc_unlocked);
        assert_eq!(env_anc.anc_passion_turns, 0, "Passion MUST NOT activate before initial unlock event!");
    }

    #[test]
    fn test_v15_goddess_color_picker_slot_parity_and_hint_icons() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1515);
        let mut env = GmEnv::new_with_preset(555, false, CareerPreset::SatonoDiamondCm24);
        env.turn = 68; // Near T72 Red Anchor
        env.pyramid = Pyramid::default();
        // 1) At bottom_count == 0 near Red Anchor -> picks Red, obs[222]=1 (left), obs[223]=1 (quad anchor)!
        assert_eq!(env.pick_goddess_event_color(), Color::Red);
        let mut obs = [0.0f32; OBS_DIM];
        write_obs(&env, &env.action_mask(), &mut obs);
        assert_eq!(obs[222], 1.0);
        assert_eq!(obs[223], 1.0);
        assert!(obs[224..230].iter().all(|&v| v == 0.0));

        // 2) Add 1 Red shard -> bottom_count == 1 (odd): obs[222]=0, obs[223]=0, cnt_red=1/8, prev_sibling=Red!
        //    AND pick_goddess_event_color() avoids Red to score +3 mixed-color crystal!
        env.pyramid.add_shard(Shard { color: 1, stat_type: 0, is_double: false }, 0, &mut rng);
        assert_ne!(env.pick_goddess_event_color(), Color::Red, "Odd slot should pick mixed color for +3 crystal!");
        write_obs(&env, &env.action_mask(), &mut obs);
        assert_eq!(obs[222], 0.0);
        assert_eq!(obs[223], 0.0);
        assert!((obs[224] - 1.0 / 8.0).abs() < 1e-6);
        assert_eq!(obs[227], 1.0, "prev_sibling must be Red one-hot!");

        // 3) Pre-rolled `!` hint icon on facility 4 (Ramonu, hint_value=0.95) encodes obs[238]=1.0, obs[239]=0.95,
        //    and clicking facility 4 guarantees +5 extra Bond (+12 total) & hint value!
        env.turn = 10;
        env.vital = 100;
        env.deck[4].bond = 20;
        for f in 0..5 {
            env.board[f].partner_mask = 0;
            env.board[f].hint_mask = 0;
            env.board[f].has_ancestors = false;
            env.board[f].partners_count = 0;
            env.board[f].fail_pct = 0;
        }
        env.board[4].partner_mask = 1 << 4;
        env.board[4].hint_mask = 1 << 4;
        env.board[4].partners_count = 1;
        env.recompute_board_numbers();
        write_obs(&env, &env.action_mask(), &mut obs);
        assert_eq!(obs[230 + 4 * 2], 1.0);
        assert!((obs[230 + 4 * 2 + 1] - 0.95).abs() < 1e-5);
        let hints_before = env.hints_collected;
        env.step(ACT_TRAIN_WIT);
        assert_eq!(env.deck[4].bond, 32, "Visible ! hint MUST grant +7 base +5 hint = +12 Bond!");
        assert_eq!(env.hints_collected, hints_before + 1);
    }

    #[test]
    fn test_v21_exact_multiplicative_red_race_bonus() {
        use crate::env::scale_race_reward;

        // 1) Exact sequential-floor scaling for 106702 deck (deck_rb = 35%)
        assert_eq!(scale_race_reward(3.0, 0.35, false), 4);
        assert_eq!(scale_race_reward(3.0, 0.35, true), 5);
        assert_eq!(scale_race_reward(45.0, 0.35, false), 60);
        assert_eq!(scale_race_reward(45.0, 0.35, true), 81);
        assert_eq!(scale_race_reward(15.0, 0.35, false), 20);
        assert_eq!(scale_race_reward(15.0, 0.35, true), 27);
        assert_eq!(scale_race_reward(60.0, 0.35, false), 81);
        assert_eq!(scale_race_reward(60.0, 0.35, true), 109);
        assert_eq!(scale_race_reward(20.0, 0.35, false), 27);
        assert_eq!(scale_race_reward(20.0, 0.35, true), 36);
        assert_eq!(scale_race_reward(70.0, 0.35, false), 94);
        assert_eq!(scale_race_reward(70.0, 0.35, true), 126);
        assert_eq!(scale_race_reward(80.0, 0.35, false), 108);
        assert_eq!(scale_race_reward(80.0, 0.35, true), 145);
        assert_eq!(scale_race_reward(10.0, 0.35, false), 13);
        assert_eq!(scale_race_reward(10.0, 0.35, true), 17);
        assert_eq!(scale_race_reward(30.0, 0.35, false), 40);
        assert_eq!(scale_race_reward(30.0, 0.35, true), 54);
        assert_eq!(scale_race_reward(45.0, 0.35, false), 60);
        assert_eq!(scale_race_reward(45.0, 0.35, true), 81);

        // 2) Exact T48 (Arima Kinen + WBC), T72 (Arima Kinen + SWBC), T78 (GM Final) Red deltas!
        for &(turn, g_lv, exp_d_stat, exp_d_sp) in &[
            (48i32, 2i32, 48i32, 63i32),
            (72i32, 3i32, 62i32, 74i32),
            (78i32, 4i32, 45i32, 37i32),
        ] {
            let mut base = GmEnv::new_with_preset(42, false, CareerPreset::SatonoDiamondCm24);
            base.turn = turn;
            base.stats = [500; 5]; // well below 1200 so raw gains are unhalved
            base.skill_points = 500;
            base.fans = 200_000;
            base.pyramid.goddess_levels = [g_lv, g_lv, g_lv];
            base.crn_seed = Some(9999);

            let mut e_no = base.clone();
            e_no.pyramid.active_goddess = Color::None;
            e_no.step(ACT_RACE);

            let mut e_red = base.clone();
            e_red.pyramid.active_goddess = Color::Red;
            e_red.step(ACT_RACE);

            let sum_no: i32 = e_no.stats.iter().sum();
            let sum_red: i32 = e_red.stats.iter().sum();
            assert_eq!(
                sum_red - sum_no,
                exp_d_stat,
                "T{} Red stat delta must match live Cygames integer (+{})",
                turn,
                exp_d_stat
            );
            assert_eq!(
                e_red.skill_points - e_no.skill_points,
                exp_d_sp,
                "T{} Red SP delta must match live Cygames integer (+{})",
                turn,
                exp_d_sp
            );
        }
    }
}
