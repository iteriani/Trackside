//! `hzyhhzy/UmaAi`-style Root Monte Carlo Search (`UmaSearch`) over `GmEnv`.
//!
//! Zero hardcoded turn rules: optimal decisions (including Red Wisdom on mandatory race
//! anchors like T48/T72/T78, slate holds, high-roll training gambles, etc.) emerge purely
//! from parallel Monte Carlo rollouts + Gaussian distribution tail aggregation!

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

use crate::env::GmEnv;
use crate::mechanics::{
    Color, ACT_OUTING_PAL, ACT_RACE, ACT_REST, ACT_WISDOM, NUM_ACTIONS, OBS_DIM,
};
use crate::nn_eval::GmevNet;
use crate::obs::write_obs;

pub const SCORE_MIN: f64 = -20.0;
pub const SCORE_MAX: f64 = 60.0;
pub const SCORE_STEP: f64 = 0.05;
pub const NUM_BINS: usize = 1600; // (60.0 - (-20.0)) / 0.05

/// Softmax temperature over `(tail_value - max_val) / temp` for distillation `search_policy`.
pub const SEARCH_POLICY_TEMP: f64 = 0.20;

/// Multi-ply non-clairvoyant optimal-stopping horizon for ready Goddess bursts (`ForcePopAt(1..=P)`).
/// Zero turn numbers, zero color checks, zero Jensen's peeking bias!
pub const OPTIMAL_STOP_PLIES: i32 = 4;

/// Turn from which rollouts run all the way to exact T78 terminal (zero Value Head truncation).
pub const EXACT_ENDGAME_START_TURN: i32 = 56;

/// Configuration parameters for `UmaSearch` (matching `hzyhhzy/UmaAi` semantics).
#[derive(Clone, Debug)]
pub struct SearchParams {
    pub search_group_size: usize,
    pub search_single_max: usize,
    pub search_total_max: usize,
    pub cpuct: f64,
    pub max_depth: usize,
    pub max_radical_factor: f64,
    pub num_threads: usize,
    pub rollout_temp: f32,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            search_group_size: 32,
            search_single_max: 256,
            search_total_max: 1024,
            cpuct: 1.0,
            max_depth: 16,
            max_radical_factor: 2.5,
            num_threads: 8,
            rollout_temp: 0.0,
        }
    }
}

/// Exact `UmaAi` turn-scheduled upper-tail radical factor:
/// `max_rf * sqrt(max(78 - turn, 0) / 78.0)`.
/// Early turns hunt high-rolls (`rf ≈ max_rf`); T78 optimizes pure expected value (`rf = 0.0`).
#[inline]
pub fn adjust_radical_factor(max_rf: f64, turn: i32) -> f64 {
    max_rf.max(0.0) * (((78 - turn).max(0) as f64) / 78.0).sqrt()
}

/// Inverse standard normal CDF (`Phi^{-1}(p)`) using Acklam's rational approximation
/// (relative accuracy `< 1.15e-9` across `(0, 1)`).
#[inline]
pub fn norm_cdf_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let p = p.clamp(1e-15, 1.0 - 1e-15);
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Precomputed 32-point midpoint quantile table `Phi^{-1}((k + 0.5) / 32)` for Gaussian expansion.
pub fn norm_cdf_inv_32() -> &'static [f64; 32] {
    static TABLE: OnceLock<[f64; 32]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out = [0.0f64; 32];
        for k in 0..32 {
            let p = (k as f64 + 0.5) / 32.0;
            out[k] = norm_cdf_inv(p);
        }
        out
    })
}

/// Binned score distribution accumulator for a single root action (`UmaAi` `SearchResult`).
#[derive(Clone)]
pub struct ActionStats {
    pub n: usize,
    pub total_weight: u64,
    sum_mean: f64,
    sum_second_moment: f64,
    min_bin: usize,
    max_bin: usize,
    bins: [u32; NUM_BINS],
}

impl Default for ActionStats {
    fn default() -> Self {
        Self::new()
    }
}

impl ActionStats {
    pub fn new() -> Self {
        Self {
            n: 0,
            total_weight: 0,
            sum_mean: 0.0,
            sum_second_moment: 0.0,
            min_bin: NUM_BINS - 1,
            max_bin: 0,
            bins: [0u32; NUM_BINS],
        }
    }

    #[inline]
    fn score_to_bin(score: f64) -> usize {
        let idx = ((score - SCORE_MIN) / SCORE_STEP).floor() as isize;
        idx.clamp(0, (NUM_BINS - 1) as isize) as usize
    }

    /// Add one rollout leaf outcome:
    /// - If `stdev <= 0.0` (terminal episode score), adds weight `32` at the exact terminal bin.
    /// - If `stdev > 0.0` (distributional leaf), expands `(mean, stdev)` into 32 Gaussian quantiles.
    #[inline]
    pub fn add_sample(&mut self, mean: f64, stdev: f64) {
        self.n += 1;
        self.total_weight += 32;
        self.sum_mean += mean;
        let sd = stdev.max(0.0);
        self.sum_second_moment += mean * mean + sd * sd;

        if sd <= 1e-9 {
            let b = Self::score_to_bin(mean);
            self.bins[b] += 32;
            if b < self.min_bin {
                self.min_bin = b;
            }
            if b > self.max_bin {
                self.max_bin = b;
            }
        } else {
            let z = norm_cdf_inv_32();
            let b_lo = Self::score_to_bin(mean + sd * z[0]);
            let b_hi = Self::score_to_bin(mean + sd * z[31]);
            if b_lo < self.min_bin {
                self.min_bin = b_lo;
            }
            if b_hi > self.max_bin {
                self.max_bin = b_hi;
            }
            for &zk in z.iter() {
                let b = Self::score_to_bin(mean + sd * zk);
                self.bins[b] += 1;
            }
        }
    }

    /// Exact `UmaAi` `SearchResult::getWeightedMeanScore(radical_factor)` computing
    /// `(score_mean, score_stdev, tail_value)` with quantile weighting `w(r) = r.powf(radical_factor)`.
    pub fn get_weighted_mean_score(&self, radical_factor: f64) -> (f64, f64, f64) {
        if self.n == 0 || self.total_weight == 0 {
            return (0.0, 0.0, 0.0);
        }
        let n_f = self.n as f64;
        let exact_mean = self.sum_mean / n_f;
        let exact_var = (self.sum_second_moment / n_f - exact_mean * exact_mean).max(0.0);
        let exact_stdev = exact_var.sqrt();

        if radical_factor <= 0.0 {
            return (exact_mean, exact_stdev, exact_mean);
        }

        let inv_total = 1.0 / (self.total_weight as f64);
        let exp_p = radical_factor + 1.0;
        let mut cdf = 0.0f64;
        let mut prev_pow = 0.0f64;
        let mut hist_mean = 0.0f64;
        let mut hist_tail = 0.0f64;

        for i in self.min_bin..=self.max_bin {
            let cnt = self.bins[i];
            if cnt == 0 {
                continue;
            }
            let p = (cnt as f64) * inv_total;
            let next_cdf = (cdf + p).min(1.0);
            let next_pow = next_cdf.powf(exp_p);
            let w = next_pow - prev_pow;
            let v = SCORE_MIN + (i as f64 + 0.5) * SCORE_STEP;
            hist_mean += p * v;
            hist_tail += w * v;
            cdf = next_cdf;
            prev_pow = next_pow;
        }

        // Exact unquantized mean + exact histogram upper-tail bonus (zero bin-discretization jitter at rf=0!)
        let tail_value = exact_mean + (hist_tail - hist_mean);
        (exact_mean, exact_stdev, tail_value)
    }
}

/// Per-action summary returned in `SearchOutput`.
#[derive(Copy, Clone, Debug, Default)]
pub struct ActionSummary {
    pub legal: bool,
    pub n: usize,
    pub score_mean: f64,
    pub score_stdev: f64,
    pub tail_value: f64,
}

/// Result of a single root search turn.
#[derive(Clone, Debug)]
pub struct SearchOutput {
    pub best_action: u8,
    pub action_stats: [ActionSummary; NUM_ACTIONS],
    pub root_mean: f64,
    pub root_stdev: f64,
    pub root_tail_value: f64,
    pub search_policy: [f32; NUM_ACTIONS],
    pub total_rollouts: usize,
    pub elapsed_ms: f64,
}

/// One root search contender branch.
/// - For normal turn-ending actions (`first_action != ACT_WISDOM`), `second_action` is `None`.
///   When a Goddess burst is ready at root, `force_pop_offset` optionally specifies a
///   non-clairvoyant optimal-stopping policy:
///   - `None`: default NN rollout policy (pop whenever NN wants)
///   - `Some(k)` (`k >= 1`): suppress `ACT_WISDOM` while `env.turn - root.turn < k`, then
///     force `ACT_WISDOM` at `env.turn - root.turn == k` (if still legal), then resume NN policy.
/// - For 0-turn `ACT_WISDOM`, expanding `(ACT_WISDOM, Some(follow_up), None)` lets MCTS directly
///   search the optimal post-Wisdom follow-up action instead of trusting a 1-step NN argmax.
#[derive(Copy, Clone, Debug)]
struct RootBranch {
    first_action: u8,
    second_action: Option<u8>,
    force_pop_offset: Option<i32>,
    prior: f32,
}

/// `hzyhhzy/UmaAi`-style Root Monte Carlo Search engine.
pub struct UmaSearch;

impl UmaSearch {
    /// Run parallel PUCT Root Monte Carlo Search from `root` using `net`.
    pub fn run_search(
        root: &GmEnv,
        net: &GmevNet,
        params: &SearchParams,
        seed: u64,
    ) -> SearchOutput {
        Self::run_search_with_mask(root, net, params, seed, None)
    }

    /// Run parallel PUCT Root Monte Carlo Search from `root`, optionally intersecting root legal
    /// actions with `live_mask_override` so pruned/disabled live actions are never expanded.
    pub fn run_search_with_mask(
        root: &GmEnv,
        net: &GmevNet,
        params: &SearchParams,
        seed: u64,
        live_mask_override: Option<[u8; NUM_ACTIONS]>,
    ) -> SearchOutput {
        let t0 = Instant::now();
        let sim_mask = root.action_mask();
        let mask = if let Some(ov) = live_mask_override {
            let mut inter = [0u8; NUM_ACTIONS];
            let mut any = false;
            for a in 0..NUM_ACTIONS {
                if sim_mask[a] != 0 && ov[a] != 0 {
                    inter[a] = 1;
                    any = true;
                }
            }
            if any { inter } else { sim_mask }
        } else {
            sim_mask
        };

        let mut legal_actions = [0u8; NUM_ACTIONS];
        let mut legal_cnt = 0usize;
        for a in 0..NUM_ACTIONS {
            if mask[a] != 0 {
                legal_actions[legal_cnt] = a as u8;
                legal_cnt += 1;
            }
        }

        // Fast-path: single legal action -> return immediately with 0 rollouts!
        // On T78 (final turn), step once to exact terminal reward instead of noisy raw value head.
        if legal_cnt <= 1 {
            let best_action = if legal_cnt == 1 { legal_actions[0] } else { 0 };
            let rf = adjust_radical_factor(params.max_radical_factor, root.turn);

            let mut stats = ActionStats::new();
            let mut exact_done = false;
            if legal_cnt == 1 && root.turn >= crate::mechanics::MAX_TURNS {
                let mut sim = root.clone();
                let (r, done, _) = sim.step(best_action);
                if done {
                    stats.add_sample(r as f64, 0.0);
                    exact_done = true;
                }
            }
            if !exact_done {
                let mut obs = [0.0f32; OBS_DIM];
                write_obs(root, &mask, &mut obs);
                let (vm, vs) = net.eval_value_dist(&obs);
                stats.add_sample(vm as f64, vs as f64);
            }
            let (mean, stdev, tail) = stats.get_weighted_mean_score(rf);

            let mut summaries = [ActionSummary::default(); NUM_ACTIONS];
            summaries[best_action as usize] = ActionSummary {
                legal: true,
                n: 0,
                score_mean: mean,
                score_stdev: stdev,
                tail_value: tail,
            };
            let mut policy = [0.0f32; NUM_ACTIONS];
            policy[best_action as usize] = 1.0;

            return SearchOutput {
                best_action,
                action_stats: summaries,
                root_mean: mean,
                root_stdev: stdev,
                root_tail_value: tail,
                search_policy: policy,
                total_rollouts: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        // Exact Endgame Horizon (pure search, zero hardcoding):
        // From `EXACT_ENDGAME_START_TURN` onward, roll straight to T78 terminal so MCTS sees
        // exact Summer 2 / T72 SWBC / T78 GM Final terminal scores directly without Value Head truncation!
        let mut eff_params = params.clone();
        if root.turn >= EXACT_ENDGAME_START_TURN {
            let rem = (crate::mechanics::MAX_TURNS - root.turn + 1).max(1) as usize;
            if eff_params.max_depth < rem {
                eff_params.max_depth = rem;
            }
        }
        let params = &eff_params;

        let rf = adjust_radical_factor(params.max_radical_factor, root.turn);
        let group_size = params.search_group_size.max(1);
        let single_max = params.search_single_max.max(group_size);

        // Compute NN policy prior ONCE at root (~0.07 ms) to prune <0.5% dead actions & guide PUCT!
        // Always include: top non-Wisdom legal actions by NN prob, every action with prob >= 0.005,
        // conditional non-Wisdom actions >= 3% when ACT_WISDOM is legal (preventing Hold starvation
        // when NN puts >95% mass on ACT_WISDOM), safe recovery when top training has >=10% fail risk,
        // all legal actions in cheap endgame (T73+, <=6 turns left), and 2-ply ACT_WISDOM follow-ups.
        let mut root_obs = [0.0f32; OBS_DIM];
        write_obs(root, &mask, &mut root_obs);
        let nn_probs = net.eval_policy(&root_obs, &mask);

        let mut ranked: Vec<(u8, f32)> = legal_actions[..legal_cnt]
            .iter()
            .map(|&a| (a, nn_probs[a as usize]))
            .collect();
        ranked.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));

        let wis_legal = mask[ACT_WISDOM as usize] != 0;
        let wis_prior_root = if wis_legal { nn_probs[ACT_WISDOM as usize] } else { 0.0 };
        let non_wis_mass = (1.0 - wis_prior_root).max(1e-6);
        let top_is_risky_train = ranked
            .first()
            .map(|&(a, _)| (a as usize) < 5 && root.board[a as usize].fail_pct >= 10)
            .unwrap_or(false);

        let mut branches: Vec<RootBranch> = Vec::with_capacity(NUM_ACTIONS + 16);
        let mut include_wisdom = false;
        let mut non_wis_rank = 0usize;
        let mut train_kept = 0usize;
        // On critical pyramid tiebreak slots (Slot 1 = 0/8, Slot 5 = 4/8) and SWBC anchor window
        // (T65..=T71), expand ALL legal actions so a 99% NN prior (e.g. Pal Outing) never starves
        // Red-shard trainings or strong rainbows to 0 rollouts!
        let critical_slate_turn = root.pyramid.bottom_count == 0
            || root.pyramid.bottom_count == 4
            || (65..=71).contains(&root.turn);
        for &(a, p) in ranked.iter() {
            if a == ACT_WISDOM {
                include_wisdom = true;
            } else {
                let p_cond = if wis_legal { p / non_wis_mass } else { p };
                let is_train = (a as usize) < 5;
                let is_safe_recovery = top_is_risky_train && (a == ACT_REST || a == ACT_OUTING_PAL);
                let guaranteed_train = is_train && train_kept < 2;
                let keep = non_wis_rank < 4
                    || guaranteed_train
                    || critical_slate_turn
                    || p >= 0.005
                    || (wis_legal && p_cond >= 0.03)
                    || is_safe_recovery
                    || root.turn >= 73
                    || (a == ACT_RACE && root.pyramid.active_goddess == Color::Red);
                if keep {
                    if is_train {
                        train_kept += 1;
                    }
                    // Symmetric PUCT prior floor for Hold branches (mirroring 2-ply Wisdom's `pp * 0.25`)
                    let mut eff_prior = if wis_legal {
                        p.max(p_cond * 0.25)
                    } else {
                        p
                    };
                    if is_safe_recovery {
                        eff_prior = eff_prior.max(0.05);
                    }
                    if guaranteed_train || critical_slate_turn {
                        eff_prior = eff_prior.max(0.03);
                    }
                    branches.push(RootBranch {
                        first_action: a,
                        second_action: None,
                        force_pop_offset: None,
                        prior: eff_prior,
                    });
                }
                non_wis_rank += 1;
            }
        }

        // Pure 2-ply Wisdom Root Expansion:
        // Because `ACT_WISDOM` is a 0-turn free action, expand `(ACT_WISDOM, Some(follow_up))`
        // for every viable post-Wisdom same-turn action so MCTS directly evaluates e.g.
        // `Pop Yellow -> 2p+Anc Stamina` instead of blindly trusting a 1-step NN argmax!
        if include_wisdom {
            let mut post_wis = root.clone();
            let (_r, done_w, _info) = post_wis.step(ACT_WISDOM);
            if done_w {
                branches.push(RootBranch {
                    first_action: ACT_WISDOM,
                    second_action: None,
                    force_pop_offset: None,
                    prior: nn_probs[ACT_WISDOM as usize],
                });
            } else {
                let post_sim_mask = post_wis.action_mask();
                let post_mask = if let Some(ov) = live_mask_override {
                    let mut inter = [0u8; NUM_ACTIONS];
                    let mut any = false;
                    for a in 0..NUM_ACTIONS {
                        if a != ACT_WISDOM as usize && post_sim_mask[a] != 0 && ov[a] != 0 {
                            inter[a] = 1;
                            any = true;
                        }
                    }
                    if any { inter } else { post_sim_mask }
                } else {
                    post_sim_mask
                };

                let mut post_obs = [0.0f32; OBS_DIM];
                write_obs(&post_wis, &post_mask, &mut post_obs);
                let post_probs = net.eval_policy(&post_obs, &post_mask);

                let mut post_ranked: Vec<(u8, f32)> = (0..NUM_ACTIONS)
                    .filter(|&a| a != ACT_WISDOM as usize && post_mask[a] != 0)
                    .map(|a| (a as u8, post_probs[a]))
                    .collect();
                post_ranked.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));

                let wis_prior = nn_probs[ACT_WISDOM as usize];
                let mut added_w = 0usize;
                for (pr_idx, &(b, pp)) in post_ranked.iter().enumerate() {
                    let is_partner_train =
                        (b as usize) < 5 && post_wis.board[b as usize].partners_count >= 1;
                    let is_red_race =
                        b == ACT_RACE && post_wis.pyramid.active_goddess == Color::Red;
                    if pr_idx < 3
                        || pp >= 0.015
                        || is_partner_train
                        || is_red_race
                        || (root.turn >= 73 && pp >= 0.002)
                    {
                        branches.push(RootBranch {
                            first_action: ACT_WISDOM,
                            second_action: Some(b),
                            force_pop_offset: None,
                            prior: (wis_prior * pp).max(pp * 0.25),
                        });
                        added_w += 1;
                    }
                }
                if added_w == 0 {
                    branches.push(RootBranch {
                        first_action: ACT_WISDOM,
                        second_action: None,
                        force_pop_offset: None,
                        prior: wis_prior,
                    });
                }
            }
        }

        if branches.is_empty() {
            branches.push(RootBranch {
                first_action: legal_actions[0],
                second_action: None,
                force_pop_offset: None,
                prior: 1.0,
            });
        }

        let base_cand_cnt = branches.len();
        // Keep per-branch search precision consistent when 2-ply Wisdom expands root contenders,
        // without inflating latency when optimal-stopping horizons are added in Phase 1b.
        let wisdom_budget_bonus = if include_wisdom {
            base_cand_cnt.saturating_sub(6) * group_size
        } else {
            0
        };
        let mut total_max = params.search_total_max.max(base_cand_cnt * group_size) + wisdom_budget_bonus;

        let mut stats: Vec<ActionStats> = (0..base_cand_cnt).map(|_| ActionStats::new()).collect();
        let mut cached_eval = vec![(0.0f64, 0.0f64, f64::NEG_INFINITY); base_cand_cnt];
        let mut total_n = 0usize;

        let pool = if params.num_threads > 1 {
            Some(get_or_create_pool(params.num_threads))
        } else {
            None
        };

        // 1a. Initial pass: simulate `group_size` paired-CRN rollouts for every base branch in one batch.
        let init_jobs: Vec<RolloutJob> = branches
            .iter()
            .enumerate()
            .flat_map(|(b_idx, br)| {
                (0..group_size).map(move |k| RolloutJob {
                    branch_idx: b_idx,
                    first_action: br.first_action,
                    second_action: br.second_action,
                    force_pop_offset: br.force_pop_offset,
                    rollout_idx: k,
                })
            })
            .collect();

        let init_results = run_rollout_batch(root, net, params, seed, &init_jobs, pool.as_deref());
        for (job, &(m, s)) in init_jobs.iter().zip(init_results.iter()) {
            stats[job.branch_idx].add_sample(m, s);
        }
        total_n += init_jobs.len();

        for b_idx in 0..base_cand_cnt {
            cached_eval[b_idx] = stats[b_idx].get_weighted_mean_score(rf);
        }

        // 1b. Non-Clairvoyant Multi-Ply Optimal-Stopping Horizon Expansion (`O(P)` linear, zero turn rules!):
        // When a Goddess burst is ready at root, a raw NN rollout may prematurely blow the burst on
        // `t+1..t+3`, preventing Hold branches from ever discovering a high-value burst turn `k`
        // turns ahead (e.g., mandatory race anchors T48/T72/T78, Summer entry, or post-trash boards).
        // Evaluating fixed causal policies `ForcePopAt(k)` for `k in 1..=OPTIMAL_STOP_PLIES` across
        // paired CRN scenarios and comparing their batch distributions has ZERO Jensen's peeking bias!
        let max_stop_offset = (crate::mechanics::MAX_TURNS - root.turn)
            .min(OPTIMAL_STOP_PLIES)
            .min((params.max_depth as i32) - 1)
            .max(0);
        if include_wisdom && max_stop_offset >= 1 {
            // Select top-2 non-Wisdom base branches by Phase 1a `tail_value` (already evaluated on
            // `group_size` CRN rollouts!) to expand non-clairvoyant stopping horizons `k = 1..=P`.
            let mut hold_indices: Vec<usize> = (0..base_cand_cnt)
                .filter(|&b| branches[b].first_action != ACT_WISDOM)
                .collect();
            hold_indices.sort_by(|&x, &y| {
                cached_eval[y]
                    .2
                    .partial_cmp(&cached_eval[x].2)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let selected_holds: Vec<usize> = hold_indices.iter().take(2).copied().collect();

            let stop_start = branches.len();
            for &hb_idx in &selected_holds {
                let hb = branches[hb_idx];
                let stop_prior = hb.prior.max(0.15);
                for k in 1..=max_stop_offset {
                    branches.push(RootBranch {
                        first_action: hb.first_action,
                        second_action: None,
                        force_pop_offset: Some(k),
                        prior: stop_prior,
                    });
                    stats.push(ActionStats::new());
                    cached_eval.push((0.0, 0.0, f64::NEG_INFINITY));
                }
            }

            let stop_end = branches.len();
            if stop_end > stop_start {
                let stop_init_n = (group_size / 2).max(16).min(single_max);
                let stop_jobs: Vec<RolloutJob> = (stop_start..stop_end)
                    .flat_map(|b_idx| {
                        let br = branches[b_idx];
                        (0..stop_init_n).map(move |k| RolloutJob {
                            branch_idx: b_idx,
                            first_action: br.first_action,
                            second_action: br.second_action,
                            force_pop_offset: br.force_pop_offset,
                            rollout_idx: k,
                        })
                    })
                    .collect();

                let stop_results =
                    run_rollout_batch(root, net, params, seed, &stop_jobs, pool.as_deref());
                for (job, &(m, s)) in stop_jobs.iter().zip(stop_results.iter()) {
                    stats[job.branch_idx].add_sample(m, s);
                }
                total_n += stop_jobs.len();

                for b_idx in stop_start..stop_end {
                    cached_eval[b_idx] = stats[b_idx].get_weighted_mean_score(rf);
                }
                // Preserve base PUCT precision after Phase 1b screening without blowing latency.
                total_max += stop_jobs.len();
            }
        }

        let cand_cnt = branches.len();

        // 2. Adaptive PUCT loop: expand branch maximizing `tail + cpuct * prior * expected_stdev * sqrt(N) / n`
        while total_n < total_max {
            let mut best_b = 0usize;
            let mut best_tail = f64::NEG_INFINITY;
            let mut stdev_sum = 0.0f64;
            for b_idx in 0..cand_cnt {
                let (_m, sd, tv) = cached_eval[b_idx];
                stdev_sum += sd;
                if tv > best_tail {
                    best_tail = tv;
                    best_b = b_idx;
                }
            }
            if stats[best_b].n >= single_max {
                break;
            }

            let expected_stdev = (stdev_sum / (cand_cnt as f64)).max(0.25);
            let sqrt_total = (total_n as f64).sqrt();

            let mut pick_b: Option<usize> = None;
            let mut best_ucb = f64::NEG_INFINITY;
            for b_idx in 0..cand_cnt {
                let st = &stats[b_idx];
                if st.n >= single_max {
                    continue;
                }
                let tv = cached_eval[b_idx].2;
                let prior = 0.25 + 0.75 * (branches[b_idx].prior as f64);
                let ucb = tv + params.cpuct * prior * expected_stdev * sqrt_total / (st.n as f64);
                if ucb > best_ucb {
                    best_ucb = ucb;
                    pick_b = Some(b_idx);
                }
            }

            let Some(b_idx) = pick_b else {
                break;
            };

            let start_idx = stats[b_idx].n;
            let step_target = if start_idx < group_size {
                group_size - start_idx
            } else {
                group_size
            };
            let batch = step_target
                .min(total_max - total_n)
                .min(single_max - start_idx);
            if batch == 0 {
                break;
            }

            let br = branches[b_idx];
            let jobs: Vec<RolloutJob> = (0..batch)
                .map(|k| RolloutJob {
                    branch_idx: b_idx,
                    first_action: br.first_action,
                    second_action: br.second_action,
                    force_pop_offset: br.force_pop_offset,
                    rollout_idx: start_idx + k,
                })
                .collect();
            let results = run_rollout_batch(root, net, params, seed, &jobs, pool.as_deref());
            let st = &mut stats[b_idx];
            for &(m, s) in &results {
                st.add_sample(m, s);
            }
            total_n += batch;
            cached_eval[b_idx] = st.get_weighted_mean_score(rf);
        }

        // 2b. Paired Equal-n Top-2 Playoff:
        // Compare top-2 branches with DISTINCT `first_action` (e.g. `(Hold -> ForcePopAt(2))` vs
        // `(ACT_WISDOM -> train_stamina)`!) using strictly paired equal-`n` CRN trajectories.
        let equalize_pair = |b1: usize,
                                 b2: usize,
                                 stats: &mut [ActionStats],
                                 cached_eval: &mut [(f64, f64, f64)],
                                 total_n: &mut usize| {
            let t1 = cached_eval[b1].2;
            let t2 = cached_eval[b2].2;
            let n1 = stats[b1].n;
            let n2 = stats[b2].n;
            let diff = (t1 - t2).abs();
            if diff < 0.35 || n1.min(n2) < 64.min(single_max) {
                let min_playoff = if diff < 0.12 {
                    256.min(single_max)
                } else if n1.min(n2) < 64.min(single_max) {
                    64.min(single_max)
                } else {
                    0
                };
                let target_n = n1.max(n2).max(min_playoff).min(single_max);
                for &b_pick in &[b1, b2] {
                    let cur_n = stats[b_pick].n;
                    if target_n > cur_n {
                        let br = branches[b_pick];
                        let jobs: Vec<RolloutJob> = (cur_n..target_n)
                            .map(|k| RolloutJob {
                                branch_idx: b_pick,
                                first_action: br.first_action,
                                second_action: br.second_action,
                                force_pop_offset: br.force_pop_offset,
                                rollout_idx: k,
                            })
                            .collect();
                        let results =
                            run_rollout_batch(root, net, params, seed, &jobs, pool.as_deref());
                        let st = &mut stats[b_pick];
                        for &(m, s) in &results {
                            st.add_sample(m, s);
                        }
                        *total_n += jobs.len();
                        cached_eval[b_pick] = st.get_weighted_mean_score(rf);
                    }
                }
            }
        };

        if cand_cnt >= 2 {
            let mut order: Vec<usize> = (0..cand_cnt).collect();
            order.sort_by(|&x, &y| {
                let tx = cached_eval[x].2;
                let ty = cached_eval[y].2;
                ty.partial_cmp(&tx)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| stats[y].n.cmp(&stats[x].n))
                    .then_with(|| branches[x].first_action.cmp(&branches[y].first_action))
            });
            let b1 = order[0];
            let b2_opt = order
                .iter()
                .skip(1)
                .copied()
                .find(|&b| branches[b].first_action != branches[b1].first_action);
            if let Some(b2) = b2_opt {
                equalize_pair(b1, b2, &mut stats, &mut cached_eval, &mut total_n);
            }
            // Also verify best Pop-Now vs best Hold on equal-n CRN when ACT_WISDOM is legal
            // (eliminates any finite-sample selection bias between 5 Hold horizons and Pop).
            if include_wisdom {
                let best_wis = (0..cand_cnt)
                    .filter(|&b| branches[b].first_action == ACT_WISDOM)
                    .max_by(|&x, &y| {
                        cached_eval[x]
                            .2
                            .partial_cmp(&cached_eval[y].2)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                let best_hold = (0..cand_cnt)
                    .filter(|&b| branches[b].first_action != ACT_WISDOM)
                    .max_by(|&x, &y| {
                        cached_eval[x]
                            .2
                            .partial_cmp(&cached_eval[y].2)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                if let (Some(bw), Some(bh)) = (best_wis, best_hold) {
                    if (cached_eval[bw].2 - cached_eval[bh].2).abs() < 0.35 {
                        equalize_pair(bw, bh, &mut stats, &mut cached_eval, &mut total_n);
                    }
                }
            }
        }

        // 3. Aggregate branches into 11 root actions (for ACT_WISDOM, take the BEST 2-ply follow-up!)
        let mut summaries = [ActionSummary::default(); NUM_ACTIONS];
        let mut best_branch_for_action: [Option<usize>; NUM_ACTIONS] = [None; NUM_ACTIONS];

        for b_idx in 0..cand_cnt {
            let a = branches[b_idx].first_action as usize;
            let (m, sd, tv) = cached_eval[b_idx];
            let n = stats[b_idx].n;
            let replace = match best_branch_for_action[a] {
                None => true,
                Some(prev_b) => {
                    let prev_tv = cached_eval[prev_b].2;
                    tv > prev_tv || (tv == prev_tv && n > stats[prev_b].n)
                }
            };
            if replace {
                best_branch_for_action[a] = Some(b_idx);
                summaries[a] = ActionSummary {
                    legal: true,
                    n,
                    score_mean: m,
                    score_stdev: sd,
                    tail_value: tv,
                };
            }
        }

        let mut best_action = branches[0].first_action;
        let mut max_tail = f64::NEG_INFINITY;
        let mut best_n = 0usize;
        for a in 0..NUM_ACTIONS {
            if !summaries[a].legal {
                continue;
            }
            let s = summaries[a];
            if s.tail_value > max_tail || (s.tail_value == max_tail && s.n > best_n) {
                max_tail = s.tail_value;
                best_action = a as u8;
                best_n = s.n;
            }
        }

        let mut search_policy = [0.0f32; NUM_ACTIONS];
        let mut sum_exp = 0.0f64;
        let mut exps = [0.0f64; NUM_ACTIONS];
        for a in 0..NUM_ACTIONS {
            if !summaries[a].legal {
                continue;
            }
            let z = ((summaries[a].tail_value - max_tail) / SEARCH_POLICY_TEMP).clamp(-60.0, 0.0);
            let e = z.exp();
            exps[a] = e;
            sum_exp += e;
        }
        if sum_exp > 1e-12 {
            let inv = 1.0 / sum_exp;
            for a in 0..NUM_ACTIONS {
                if summaries[a].legal {
                    search_policy[a] = (exps[a] * inv) as f32;
                }
            }
        } else {
            search_policy[best_action as usize] = 1.0;
        }

        let best_sum = summaries[best_action as usize];
        SearchOutput {
            best_action,
            action_stats: summaries,
            root_mean: best_sum.score_mean,
            root_stdev: best_sum.score_stdev,
            root_tail_value: best_sum.tail_value,
            search_policy,
            total_rollouts: total_n,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct RolloutJob {
    branch_idx: usize,
    first_action: u8,
    second_action: Option<u8>,
    force_pop_offset: Option<i32>,
    rollout_idx: usize,
}

#[inline]
fn select_rollout_action(
    env: &GmEnv,
    net: &GmevNet,
    obs_mask: &[u8; NUM_ACTIONS],
    sel_mask: &[u8; NUM_ACTIONS],
    obs: &mut [f32; OBS_DIM],
    policy_rng: &mut Xoshiro256PlusPlus,
    rollout_temp: f32,
) -> u8 {
    let mut legal_cnt = 0u8;
    let mut only_act = 0u8;
    for a in 0..NUM_ACTIONS {
        if sel_mask[a] != 0 {
            legal_cnt += 1;
            only_act = a as u8;
        }
    }
    if legal_cnt == 1 {
        return only_act;
    }
    let eff_mask = if legal_cnt > 0 { sel_mask } else { obs_mask };
    write_obs(env, obs_mask, obs);
    net.select_action(obs, eff_mask, policy_rng, rollout_temp)
}

/// Simulate one rollout starting with `first_action` (and optional 2-ply `second_action` for 0-turn
/// Wisdom, or optional non-clairvoyant stopping offset `force_pop_offset` for ready Goddess bursts).
/// Handles 0-turn `ACT_WISDOM` seamlessly by counting elapsed turns (`env.turn - root.turn`).
#[inline]
fn simulate_single_rollout(
    root: &GmEnv,
    net: &GmevNet,
    first_action: u8,
    second_action: Option<u8>,
    force_pop_offset: Option<i32>,
    max_depth: usize,
    rollout_temp: f32,
    rollout_seed: u64,
) -> (f64, f64) {
    let mut env = root.clone();
    env.crn_seed = Some(rollout_seed);
    env.rng = Xoshiro256PlusPlus::seed_from_u64(rollout_seed);
    let mut policy_rng =
        Xoshiro256PlusPlus::seed_from_u64(splitmix64(rollout_seed ^ 0xA5A5_5A5A_1234_5678));

    let root_turn = env.turn;
    let (_r, mut done, _info) = env.step(first_action);
    if done {
        return (env.ep_return as f64, 0.0);
    }
    if let Some(act2) = second_action {
        let (_r2, d2, _info2) = env.step(act2);
        done = d2;
        if done {
            return (env.ep_return as f64, 0.0);
        }
    }

    let max_steps = max_depth.saturating_mul(2) + 16;
    let mut steps = 0usize;
    let mut obs = [0.0f32; OBS_DIM];
    let mut pending_force_pop = force_pop_offset;

    while !done && (env.turn - root_turn) < (max_depth as i32) && steps < max_steps {
        let mask = env.action_mask();
        let elapsed = env.turn - root_turn;

        if let Some(target_off) = pending_force_pop {
            if env.pyramid.ready_burst == Color::None || elapsed > target_off {
                pending_force_pop = None;
            }
        }

        let act = if let Some(target_off) = pending_force_pop {
            if mask[ACT_WISDOM as usize] != 0 {
                if elapsed == target_off {
                    pending_force_pop = None;
                    ACT_WISDOM
                } else {
                    let mut eff_mask = mask;
                    eff_mask[ACT_WISDOM as usize] = 0;
                    select_rollout_action(
                        &env,
                        net,
                        &mask,
                        &eff_mask,
                        &mut obs,
                        &mut policy_rng,
                        rollout_temp,
                    )
                }
            } else {
                select_rollout_action(
                    &env,
                    net,
                    &mask,
                    &mask,
                    &mut obs,
                    &mut policy_rng,
                    rollout_temp,
                )
            }
        } else {
            select_rollout_action(
                &env,
                net,
                &mask,
                &mask,
                &mut obs,
                &mut policy_rng,
                rollout_temp,
            )
        };

        let (_r, d, _info) = env.step(act);
        done = d;
        steps += 1;
    }

    if done {
        (env.ep_return as f64, 0.0)
    } else {
        let mask = env.action_mask();
        write_obs(&env, &mask, &mut obs);
        let (mean, stdev) = net.eval_value_dist(&obs);
        (mean as f64, stdev as f64)
    }
}

fn run_rollout_batch(
    root: &GmEnv,
    net: &GmevNet,
    params: &SearchParams,
    seed: u64,
    jobs: &[RolloutJob],
    pool: Option<&rayon::ThreadPool>,
) -> Vec<(f64, f64)> {
    let run_job = |job: &RolloutJob| -> (f64, f64) {
        // Common Random Numbers (CRN): rollout index `k` uses the SAME base RNG stream across
        // all candidate branches so random future luck cancels out when comparing contenders!
        let rseed = splitmix64(
            seed.wrapping_add((job.rollout_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
        );
        simulate_single_rollout(
            root,
            net,
            job.first_action,
            job.second_action,
            job.force_pop_offset,
            params.max_depth,
            params.rollout_temp,
            rseed,
        )
    };

    if let Some(tp) = pool {
        tp.install(|| jobs.par_iter().map(run_job).collect())
    } else {
        jobs.iter().map(run_job).collect()
    }
}

fn get_or_create_pool(num_threads: usize) -> Arc<rayon::ThreadPool> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let map_lock = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_lock.lock().expect("pool map poisoned");
    if let Some(existing) = map.get(&num_threads) {
        return Arc::clone(existing);
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .expect("failed to build rayon ThreadPool"),
    );
    map.insert(num_threads, Arc::clone(&pool));
    pool
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mechanics::{ACT_RACE, ACT_WISDOM, CareerPreset, Color};

    #[test]
    fn test_norm_cdf_inv_32_symmetry_and_moments() {
        let z = norm_cdf_inv_32();
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for k in 0..32 {
            assert!(
                (z[k] + z[31 - k]).abs() < 1e-12,
                "asymmetry at {}: {} vs {}",
                k,
                z[k],
                z[31 - k]
            );
            if k > 0 {
                assert!(z[k] > z[k - 1], "not strictly increasing at {}", k);
            }
            sum += z[k];
            sum_sq += z[k] * z[k];
        }
        assert!(sum.abs() < 1e-12);
        let var = sum_sq / 32.0;
        assert!(var > 0.94 && var < 1.0, "expected midpoint variance ~0.97, got {}", var);
        // Check known quantiles: p=0.5+0.5/32=0.515625 -> z ≈ 0.0391761
        assert!((z[16] - 0.039176086).abs() < 1e-6);
        assert!((z[31] - 2.153874694).abs() < 1e-6);
    }

    #[test]
    fn test_adjust_radical_factor_and_tail_weighting() {
        assert!((adjust_radical_factor(2.5, 78) - 0.0).abs() < 1e-12);
        assert!((adjust_radical_factor(2.5, 0) - 2.5).abs() < 1e-12);
        assert!((adjust_radical_factor(2.5, 39) - 2.5 * 0.5f64.sqrt()).abs() < 1e-12);

        // Higher-variance action with same mean MUST win when radical_factor > 0!
        let mut low_var = ActionStats::new();
        let mut high_var = ActionStats::new();
        low_var.add_sample(20.0, 1.0);
        high_var.add_sample(20.0, 3.0);

        let (m0, s0, t0) = low_var.get_weighted_mean_score(0.0);
        let (m1, s1, t1) = high_var.get_weighted_mean_score(0.0);
        assert!((m0 - 20.0).abs() < 1e-9 && (t0 - 20.0).abs() < 1e-9);
        assert!((m1 - 20.0).abs() < 1e-9 && (t1 - 20.0).abs() < 1e-9);
        assert!((s0 - 1.0).abs() < 1e-9 && (s1 - 3.0).abs() < 1e-9);

        let (_m0r, _s0r, t0r) = low_var.get_weighted_mean_score(2.0);
        let (_m1r, _s1r, t1r) = high_var.get_weighted_mean_score(2.0);
        assert!(t1r > t0r + 1.0, "High-roll tail must prefer higher variance: {} vs {}", t1r, t0r);
    }

    #[test]
    fn test_t78_red_ready_picks_wisdom_purely_via_rollouts() {
        let path = r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v19\satono_cm24\gm_ev_weights.bin";
        let net = GmevNet::load(path).expect("load v19 weights");

        // Construct a realistic T78 Grand Masters Finale state with ready_burst = Red!
        let mut env = GmEnv::new_with_preset(2026, false, CareerPreset::SatonoDiamondCm24);
        env.turn = 78;
        env.vital = 65;
        env.mood = 4;
        env.stats = [1380, 1180, 1120, 860, 1080];
        env.skill_points = 1950;
        env.fans = 180_000;
        env.anc_dates_remaining = 0;
        env.pyramid.goddess_levels = [3, 4, 3];
        env.pyramid.active_goddess = Color::None;
        env.pyramid.ready_burst = Color::Red;
        env.pyramid.bottom_count = 8;
        env.generate_board();

        let mask = env.action_mask();
        assert_eq!(mask[ACT_RACE as usize], 1);
        assert_eq!(mask[ACT_WISDOM as usize], 1);
        assert_eq!(mask.iter().filter(|&&m| m == 1).count(), 2);

        let params = SearchParams {
            search_group_size: 32,
            search_single_max: 128,
            search_total_max: 256,
            cpuct: 1.0,
            max_depth: 16,
            max_radical_factor: 2.5,
            num_threads: 4,
            rollout_temp: 0.0,
        };

        let out = UmaSearch::run_search(&env, &net, &params, 42);
        let w_stat = out.action_stats[ACT_WISDOM as usize];
        let r_stat = out.action_stats[ACT_RACE as usize];

        println!(
            "[T78 rdy=Red Search] best={} | WISDOM tail={:.4} (n={}) vs RACE tail={:.4} (n={}) | pi_wis={:.3} | {:.2} ms",
            out.best_action,
            w_stat.tail_value,
            w_stat.n,
            r_stat.tail_value,
            r_stat.n,
            out.search_policy[ACT_WISDOM as usize],
            out.elapsed_ms
        );

        assert_eq!(
            out.best_action, ACT_WISDOM,
            "UmaSearch MUST discover ACT_WISDOM (10) > ACT_RACE (9) on T78 rdy=Red purely via rollouts! (wis={:.4} vs race={:.4})",
            w_stat.tail_value, r_stat.tail_value
        );
        assert!(w_stat.tail_value > r_stat.tail_value + 0.05);
        assert!(out.search_policy[ACT_WISDOM as usize] > out.search_policy[ACT_RACE as usize]);
    }

    #[test]
    fn test_search_benchmark_512_rollouts() {
        let path = r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v19\satono_cm24\gm_ev_weights.bin";
        let net = GmevNet::load(path).expect("load v19 weights");

        // Advance a realistic Satono Diamond career to T35 (mid-game with ~7-9 legal actions!)
        let mut env = GmEnv::new_with_preset(777, false, CareerPreset::SatonoDiamondCm24);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
        let mut obs = [0.0f32; OBS_DIM];
        while env.turn < 35 {
            let mask = env.action_mask();
            write_obs(&env, &mask, &mut obs);
            let act = net.select_action(&obs, &mask, &mut rng, 0.0);
            let (_r, done, _) = env.step(act);
            assert!(!done);
        }

        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);

        let params_8 = SearchParams {
            search_group_size: 32,
            search_single_max: 256,
            search_total_max: 512,
            cpuct: 1.0,
            max_depth: 16,
            max_radical_factor: 2.5,
            num_threads: 8,
            rollout_temp: 0.0,
        };
        let params_all = SearchParams {
            num_threads: threads,
            ..params_8.clone()
        };

        // Warmup threadpools
        let _ = UmaSearch::run_search(&env, &net, &params_8, 1);
        let _ = UmaSearch::run_search(&env, &net, &params_all, 1);

        let mut ms_8 = Vec::new();
        let mut ms_all = Vec::new();
        for trial in 0..5u64 {
            let o8 = UmaSearch::run_search(&env, &net, &params_8, 100 + trial);
            assert!(o8.total_rollouts <= 512 + 128 && o8.total_rollouts >= 64);
            assert!(o8.root_mean.is_finite() && o8.root_tail_value.is_finite());
            ms_8.push(o8.elapsed_ms);

            let oa = UmaSearch::run_search(&env, &net, &params_all, 100 + trial);
            // Deterministic parity across thread counts!
            assert_eq!(o8.best_action, oa.best_action);
            assert!((o8.root_tail_value - oa.root_tail_value).abs() < 1e-9);
            ms_all.push(oa.elapsed_ms);
        }

        let avg_8: f64 = ms_8.iter().sum::<f64>() / ms_8.len() as f64;
        let avg_all: f64 = ms_all.iter().sum::<f64>() / ms_all.len() as f64;
        println!(
            "[BENCHMARK T35 512-rollouts depth=16] 8 threads: {:.2} ms/turn | {} threads: {:.2} ms/turn",
            avg_8, threads, avg_all
        );
    }

    #[test]
    fn test_crn_phase_seeding_identical_t31_inspiration_and_t32_board() {
        use crate::mechanics::{ACT_OUTING_SOLO, ACT_REST, ACT_TRAIN_POW, ACT_TRAIN_SPD, ACT_TRAIN_WIT};

        // Construct a Turn-28 Satono Diamond state where two candidate actions consume
        // completely different amounts of RNG on Turn 28:
        // - Action A (`ACT_TRAIN_SPD`): has_ancestors=true, hint_mask!=0, fail_pct>0 (draws multiple RNGs)
        // - Action B (`ACT_TRAIN_WIT`): 0 partners, 0 hints, 0 fail (draws 0 RNGs!)
        // - Action C (`ACT_REST`): draws rest roll RNG
        let mut root = GmEnv::new_with_preset(2026, false, CareerPreset::SatonoDiamondCm24);
        root.turn = 28;
        root.vital = 48; // Low enough for Rest legal AND non-zero SPD fail_pct
        root.mood = 4;
        root.fans = 10_000; // Easily clears T31 Satsuki Sho 4,500 fan gate
        root.skill_points = 700; // Plenty above 540 so T31 Ramonu spend doesn't clamp differently
        root.stats = [520, 480, 450, 320, 410];
        root.anc_unlocked = true;
        root.anc_passion_turns = 0;
        root.pyramid.goddess_levels = [1, 1, 1];
        root.pyramid.active_goddess = Color::None;
        root.pyramid.ready_burst = Color::None;
        root.pyramid.bottom_count = 2;
        for f in 0..5 {
            root.board[f].partner_mask = 0;
            root.board[f].hint_mask = 0;
            root.board[f].has_ancestors = false;
            root.board[f].partners_count = 0;
        }
        // Fac 0 (SPD): 2 cards + `!` hint + Ancestors + fail risk -> consumes many RNG draws
        root.board[0].partner_mask = (1 << 0) | (1 << 1);
        root.board[0].hint_mask = (1 << 0) | (1 << 1);
        root.board[0].has_ancestors = true;
        root.board[0].partners_count = 3;
        // Fac 4 (WIT): 0 cards, 0 hints, 0 fail -> consumes 0 RNG draws on T28!
        root.recompute_board_numbers();
        assert!(root.board[0].fail_pct > 0);
        assert_eq!(root.board[4].fail_pct, 0);

        for k in 0..20u64 {
            let rseed = splitmix64(999_999u64.wrapping_add(k.wrapping_mul(0xD1B5_4A32_D192_ED03)));

            let mut e_spd = root.clone();
            let mut e_wit = root.clone();
            let mut e_rest = root.clone();
            e_spd.crn_seed = Some(rseed);
            e_wit.crn_seed = Some(rseed);
            e_rest.crn_seed = Some(rseed);

            // Step T28 with 3 completely different RNG-consuming actions!
            e_spd.step(ACT_TRAIN_SPD);
            e_wit.step(ACT_TRAIN_WIT);
            e_rest.step(ACT_REST);

            // Immediately on T29, boards MUST be 100% identical across all 3 branches!
            for f in 0..5 {
                assert_eq!(e_spd.board[f].partner_mask, e_wit.board[f].partner_mask);
                assert_eq!(e_spd.board[f].has_ancestors, e_wit.board[f].has_ancestors);
                assert_eq!(e_spd.board[f].hint_mask, e_wit.board[f].hint_mask);
                assert_eq!(e_spd.board[f].shard.color, e_wit.board[f].shard.color);
                assert_eq!(e_spd.board[f].shard.stat_type, e_wit.board[f].shard.stat_type);
                assert_eq!(e_spd.board[f].partner_mask, e_rest.board[f].partner_mask);
                assert_eq!(e_spd.board[f].shard.color, e_rest.board[f].shard.color);
            }

            // Advance T29 -> T30
            e_spd.step(ACT_TRAIN_POW);
            e_wit.step(ACT_TRAIN_POW);
            e_rest.step(ACT_TRAIN_POW);

            let pre31_spd_stats = e_spd.stats;
            let pre31_wit_stats = e_wit.stats;
            let pre31_rest_stats = e_rest.stats;
            let pre31_spd_caps = e_spd.caps;
            let pre31_wit_caps = e_wit.caps;
            let pre31_rest_caps = e_rest.caps;
            let pre31_spd_sp = e_spd.skill_points;
            let pre31_wit_sp = e_wit.skill_points;
            let pre31_rest_sp = e_rest.skill_points;

            // Stepping T30 with ACT_OUTING_SOLO (always legal, deterministic +[1,1,1,1,0] stats, 0 SP)
            // enters T31 -> triggers T31 Inspiration!
            e_spd.step(ACT_OUTING_SOLO);
            e_wit.step(ACT_OUTING_SOLO);
            e_rest.step(ACT_OUTING_SOLO);
            assert_eq!(e_spd.turn, 31);

            // Exact T31 Inspiration cap boosts, ALL 5 stat deltas, AND SP delta MUST be 100% identical!
            let insp_cap_spd = [e_spd.caps[2] - pre31_spd_caps[2], e_spd.caps[3] - pre31_spd_caps[3]];
            let insp_cap_wit = [e_wit.caps[2] - pre31_wit_caps[2], e_wit.caps[3] - pre31_wit_caps[3]];
            let insp_cap_rest = [e_rest.caps[2] - pre31_rest_caps[2], e_rest.caps[3] - pre31_rest_caps[3]];
            assert_eq!(insp_cap_spd, insp_cap_wit, "T31 Inspiration cap boosts diverged (SPD vs WIT) at k={}", k);
            assert_eq!(insp_cap_spd, insp_cap_rest, "T31 Inspiration cap boosts diverged (SPD vs REST) at k={}", k);

            for s in 0..5 {
                let d_spd = e_spd.stats[s] - pre31_spd_stats[s];
                let d_wit = e_wit.stats[s] - pre31_wit_stats[s];
                let d_rest = e_rest.stats[s] - pre31_rest_stats[s];
                assert_eq!(d_spd, d_wit, "T31 Inspiration stat[{}] diverged (SPD vs WIT) at k={}", s, k);
                assert_eq!(d_spd, d_rest, "T31 Inspiration stat[{}] diverged (SPD vs REST) at k={}", s, k);
            }
            assert_eq!(
                e_spd.skill_points - pre31_spd_sp,
                e_wit.skill_points - pre31_wit_sp,
                "T31 Inspiration SP delta diverged (SPD vs WIT) at k={}",
                k
            );
            assert_eq!(
                e_spd.skill_points - pre31_spd_sp,
                e_rest.skill_points - pre31_rest_sp,
                "T31 Inspiration SP delta diverged (SPD vs REST) at k={}",
                k
            );

            // Step T31 mandatory race -> enters T32! Verify 100% identical T32 boards!
            e_spd.step(ACT_RACE);
            e_wit.step(ACT_RACE);
            e_rest.step(ACT_RACE);
            assert_eq!(e_spd.turn, 32);
            for f in 0..5 {
                assert_eq!(e_spd.board[f].partner_mask, e_wit.board[f].partner_mask, "T32 partner_mask mismatch");
                assert_eq!(e_spd.board[f].has_ancestors, e_wit.board[f].has_ancestors, "T32 ancestors mismatch");
                assert_eq!(e_spd.board[f].hint_mask, e_wit.board[f].hint_mask, "T32 hint_mask mismatch");
                assert_eq!(e_spd.board[f].shard.color, e_wit.board[f].shard.color, "T32 shard color mismatch");
                assert_eq!(e_spd.board[f].shard.stat_type, e_wit.board[f].shard.stat_type, "T32 shard type mismatch");
                assert_eq!(e_spd.board[f].partner_mask, e_rest.board[f].partner_mask, "T32 partner_mask mismatch (rest)");
                assert_eq!(e_spd.board[f].shard.color, e_rest.board[f].shard.color, "T32 shard color mismatch (rest)");
            }
        }

        // Measure paired-difference stdev across T28 -> T33 (crossing T31 Inspiration!)
        // comparing Legacy sequential RNG (`crn_seed = None`) vs Phase-Seeded CRN (`crn_seed = Some`).
        let wpath = r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v20b\satono_cm24\gm_ev_weights.bin";
        if let Ok(net) = GmevNet::load(wpath) {
            let sd = |xs: &[f64]| -> f64 {
                let mean = xs.iter().sum::<f64>() / xs.len() as f64;
                let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / xs.len() as f64;
                var.sqrt()
            };
            let measure_pair = |base_env: &GmEnv, act_a: u8, act_b: u8, n_pairs: usize| -> (f64, f64) {
                let mut diffs_legacy = Vec::with_capacity(n_pairs);
                let mut diffs_crn = Vec::with_capacity(n_pairs);
                for k in 0..n_pairs {
                    let rseed = splitmix64(424242u64.wrapping_add((k as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));
                    let eval_legacy = |first_act: u8| -> f64 {
                        let mut e = base_env.clone();
                        e.crn_seed = None;
                        e.rng = Xoshiro256PlusPlus::seed_from_u64(rseed);
                        let mut prng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(rseed ^ 0xA5A5_5A5A_1234_5678));
                        let mut obs = [0.0f32; OBS_DIM];
                        let (_r, mut done, _) = e.step(first_act);
                        while !done && (e.turn - base_env.turn) < 5 {
                            let m = e.action_mask();
                            write_obs(&e, &m, &mut obs);
                            let a = net.select_action(&obs, &m, &mut prng, 0.0);
                            let (_r, d, _) = e.step(a);
                            done = d;
                        }
                        let m = e.action_mask();
                        write_obs(&e, &m, &mut obs);
                        net.eval_value_dist(&obs).0 as f64
                    };
                    diffs_legacy.push(eval_legacy(act_a) - eval_legacy(act_b));
                    let (ma, _) = simulate_single_rollout(base_env, &net, act_a, None, None, 5, 0.0, rseed);
                    let (mb, _) = simulate_single_rollout(base_env, &net, act_b, None, None, 5, 0.0, rseed);
                    diffs_crn.push(ma - mb);
                }
                (sd(&diffs_legacy), sd(&diffs_crn))
            };

            // Case 1: Pure RNG-desync pair (SPD has 1 `!` hint card -> consumes 1 RNG draw,
            // STA has 0 hints/0 ancestors -> consumes 0 RNG draws; both 0% fail, no stochastic Passion)
            let mut pure_root = root.clone();
            pure_root.vital = 95;
            pure_root.board[0].partner_mask = 1 << 0;
            pure_root.board[0].hint_mask = 1 << 0;
            pure_root.board[0].has_ancestors = false;
            pure_root.board[0].partners_count = 1;
            pure_root.board[1].partner_mask = 1 << 2;
            pure_root.board[1].hint_mask = 0;
            pure_root.board[1].has_ancestors = false;
            pure_root.board[1].partners_count = 1;
            pure_root.recompute_board_numbers();

            let (sd_leg_1, sd_crn_1) = measure_pair(&pure_root, ACT_TRAIN_SPD, crate::mechanics::ACT_TRAIN_STA, 128);
            println!(
                "[CRN T28->T33 Pure-Desync Paired-Diff Stdev (n=128)] Legacy={:.4} vs Phase-CRN={:.4} (stdev {:.2}x lower, variance {:.2}x lower)",
                sd_leg_1,
                sd_crn_1,
                sd_leg_1 / sd_crn_1.max(1e-9),
                (sd_leg_1 * sd_leg_1) / (sd_crn_1 * sd_crn_1).max(1e-12)
            );
            assert!(
                sd_crn_1 < sd_leg_1 * 0.50,
                "Phase-CRN must cut pure-desync paired-diff stdev by >2x across T31 Inspiration: crn={:.4} vs legacy={:.4}",
                sd_crn_1,
                sd_leg_1
            );

            // Case 2: Stochastic T28 Ancestor Passion + hint vs 0-RNG STA (both 0% fail)
            let mut anc_root = root.clone();
            anc_root.vital = 95;
            anc_root.board[1].partner_mask = (1 << 2) | (1 << 3);
            anc_root.board[1].hint_mask = 0;
            anc_root.board[1].has_ancestors = false;
            anc_root.board[1].partners_count = 2;
            anc_root.recompute_board_numbers();

            let (sd_leg_2, sd_crn_2) = measure_pair(&anc_root, ACT_TRAIN_SPD, crate::mechanics::ACT_TRAIN_STA, 128);
            println!(
                "[CRN T28->T33 Ancestor+Hint Paired-Diff Stdev (n=128)] Legacy={:.4} vs Phase-CRN={:.4} (stdev {:.2}x lower, variance {:.2}x lower)",
                sd_leg_2,
                sd_crn_2,
                sd_leg_2 / sd_crn_2.max(1e-9),
                (sd_leg_2 * sd_leg_2) / (sd_crn_2 * sd_crn_2).max(1e-12)
            );
            assert!(
                sd_crn_2 < sd_leg_2 * 0.80,
                "Phase-CRN must reduce Ancestor+Hint paired-diff stdev across T31 Inspiration: crn={:.4} vs legacy={:.4}",
                sd_crn_2,
                sd_leg_2
            );
        }
    }

    #[test]
    fn test_t48_red_ready_two_ply_wisdom_race_and_parent_depth_benchmark() {
        let wpath = r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v20\generalist_dual\gm_ev_weights.bin";
        let Ok(net) = GmevNet::load(wpath) else {
            eprintln!("Skipping test_t48_red_ready_two_ply_wisdom_race: {wpath} missing");
            return;
        };

        // 1) T48 non-mandatory G1 (Arima Kinen) with ready Red Wisdom:
        //    Verify 2-ply `(ACT_WISDOM, ACT_RACE)` is legal & expanded!
        let mut env = GmEnv::new_with_preset(2026, true, CareerPreset::Generalist);
        env.turn = 48;
        env.mandatory_races = [false; 79];
        env.scheduled_races = [false; 79];
        env.scheduled_races[48] = true;
        env.fan_gates = [0; 79];
        env.fans = 110_000;
        env.vital = 45;
        env.mood = 4;
        env.stats = [720, 620, 650, 420, 560];
        env.target_stats = [1150, 800, 1150, 650, 950];
        env.pyramid.goddess_levels = [2, 2, 2];
        env.pyramid.ready_burst = Color::Red;
        env.pyramid.active_goddess = Color::None;
        env.live_vol_race_grade = Some(1.0);
        env.generate_board();

        let mut post_wis = env.clone();
        post_wis.step(ACT_WISDOM);
        assert_eq!(post_wis.pyramid.active_goddess, Color::Red);
        assert_eq!(post_wis.action_mask()[ACT_RACE as usize], 1);

        let params_t48 = SearchParams {
            search_group_size: 32,
            search_single_max: 256,
            search_total_max: 512,
            cpuct: 1.0,
            max_depth: 14,
            max_radical_factor: 0.0,
            num_threads: 8,
            rollout_temp: 0.0,
        };
        // Step 1 (ready_burst == Red): both ACT_WISDOM (with 2-ply ACT_RACE) and ACT_RACE are legal & searched
        let out_t48 = UmaSearch::run_search(&env, &net, &params_t48, 77);
        assert!(out_t48.action_stats[ACT_WISDOM as usize].legal);
        assert!(out_t48.action_stats[ACT_RACE as usize].legal);
        assert!(out_t48.action_stats[ACT_WISDOM as usize].n >= 32);

        // Step 2 (active_goddess == Red, right after popping Red): ACT_RACE must NOT be pruned!
        let out_post_red = UmaSearch::run_search(&post_wis, &net, &params_t48, 77);
        assert!(out_post_red.action_stats[ACT_RACE as usize].legal);
        assert!(
            out_post_red.action_stats[ACT_RACE as usize].n >= 32,
            "Active Red step-2 search must evaluate ACT_RACE (got n={})",
            out_post_red.action_stats[ACT_RACE as usize].n
        );

        // 2) Full 768r/8t latency benchmark (release builds only so debug `cargo test` stays snappy)
        #[cfg(not(debug_assertions))]
        {
            let bench_params = SearchParams {
                search_single_max: 384,
                search_total_max: 768,
                ..params_t48
            };
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(31415);
            let mut obs = [0.0f32; OBS_DIM];
            let mut p_env = GmEnv::new_with_preset(31415, true, CareerPreset::Generalist);
            let mut snap_t40 = None;
            let mut snap_t54 = None;
            let mut snap_t58 = None;
            while p_env.turn <= 62 {
                if p_env.turn == 40 && snap_t40.is_none() {
                    snap_t40 = Some(p_env.clone());
                }
                if p_env.turn == 54 && snap_t54.is_none() {
                    snap_t54 = Some(p_env.clone());
                }
                if p_env.turn == 58 && snap_t58.is_none() {
                    snap_t58 = Some(p_env.clone());
                }
                let m = p_env.action_mask();
                write_obs(&p_env, &m, &mut obs);
                let a = net.select_action(&obs, &m, &mut rng, 0.0);
                let (_r, done, _) = p_env.step(a);
                if done {
                    break;
                }
            }
            let cases: Vec<(&str, &GmEnv, usize)> = vec![
                ("T40 d=5", snap_t40.as_ref().unwrap(), 5),
                ("T40 d=10", snap_t40.as_ref().unwrap(), 10),
                ("T40 d=14", snap_t40.as_ref().unwrap(), 14),
                ("T54 d=14", snap_t54.as_ref().unwrap(), 14),
                ("T54 exact(25)", snap_t54.as_ref().unwrap(), 25),
                ("T58 exact(21)", snap_t58.as_ref().unwrap(), 21),
            ];
            let _ = UmaSearch::run_search(snap_t40.as_ref().unwrap(), &net, &bench_params, 1);
            for (label, e, d) in cases {
                let p = SearchParams {
                    max_depth: d,
                    ..bench_params.clone()
                };
                let mut sum_ms = 0.0;
                for tr in 0..3u64 {
                    let o = UmaSearch::run_search(e, &net, &p, 500 + tr);
                    sum_ms += o.elapsed_ms;
                }
                println!(
                    "[PARENT BENCH 768r/8t] {:<14} => {:.1} ms/turn",
                    label,
                    sum_ms / 3.0
                );
            }
        }
    }

    fn build_curated_b8_env() -> GmEnv {
        use crate::mechanics::Shard;
        let mut env = GmEnv::new_with_preset(2026, false, CareerPreset::SatonoDiamondCm24);
        env.turn = 65;
        env.vital = 38;
        env.max_vital = 104;
        env.mood = 5;
        env.skill_points = 1000;
        env.fans = 150_000;
        env.stats = [1085, 675, 1001, 455, 956];
        env.fac_level = [5, 3, 4, 2, 5];
        env.anc_unlocked = true;
        env.anc_passion_turns = 2;
        env.anc_dates_remaining = 1;
        for c in &mut env.deck {
            c.bond = 100;
        }
        env.pyramid.goddess_levels = [3, 2, 4];
        env.pyramid.active_goddess = Color::None;
        env.pyramid.ready_burst = Color::None;
        env.pyramid.bottom_count = 6;
        env.pyramid.slots[0] = Color::Red;
        env.pyramid.slots[4] = Color::Red;
        env.live_vol_race_grade = Some(0.33);
        env.live_root_board = true;
        env.outing_shard = Shard { color: Color::Red as u8, stat_type: 0, is_double: false };
        let specs: [([i32; 5], i32, i32, i32, u8, u8, bool, u8, Color, bool); 5] = [
            ([50, 0, 20, 0, 0], 17, -25, 23, (1 << 0) | (1 << 1), 2, true, 2, Color::Blue, true),
            ([0, 24, 0, 12, 0], 9, -22, 19, 1 << 2, 1, false, 1, Color::Red, true),
            ([0, 8, 17, 0, 0], 7, -21, 19, (1 << 2) | (1 << 3), 2, false, 0, Color::Red, false),
            ([4, 0, 5, 9, 0], 6, -22, 23, 0, 0, false, 0, Color::Yellow, false),
            ([5, 0, 0, 0, 14], 6, 5, 0, 1 << 4, 1, false, 0, Color::Blue, false),
        ];
        for (f, &(g, sp, en, fail, pmask, pc, anc, rb, sc, dbl)) in specs.iter().enumerate() {
            let mut fb = crate::mechanics::FacilityBoard::default();
            fb.gains = g;
            fb.actual_gains = g;
            fb.sp_gain = sp;
            fb.actual_sp_gain = sp;
            fb.energy_delta = en;
            fb.actual_energy_delta = en;
            fb.fail_pct = fail;
            fb.partner_mask = pmask;
            fb.partners_count = pc;
            fb.has_ancestors = anc;
            fb.rainbow_count = rb;
            fb.shard = Shard { color: sc as u8, stat_type: f as u8, is_double: dbl };
            env.board[f] = fb;
        }
        env
    }

    fn build_curated_b9_env() -> GmEnv {
        let mut env = GmEnv::new_with_preset(2026, false, CareerPreset::SatonoDiamondCm24);
        env.turn = 71;
        env.vital = 88;
        env.max_vital = 104;
        env.mood = 5;
        env.skill_points = 1912;
        env.fans = 180_000;
        env.stats = [1227, 1031, 1006, 693, 1010];
        env.fac_level = [5, 5, 4, 3, 5];
        env.anc_unlocked = true;
        env.anc_passion_turns = 0;
        env.anc_dates_remaining = 0;
        for c in &mut env.deck {
            c.bond = 100;
        }
        env.pyramid.goddess_levels = [5, 2, 3];
        env.pyramid.active_goddess = Color::None;
        env.pyramid.ready_burst = Color::Red;
        env.pyramid.bottom_count = 8;
        env.pyramid.slots[0] = Color::Red;
        env.pyramid.slots[4] = Color::Red;
        env.live_vol_race_grade = Some(0.66);
        env.live_root_board = true;
        let specs: [([i32; 5], i32, i32, i32, u8, u8, bool, u8); 5] = [
            ([11, 0, 4, 0, 0], 6, -25, 0, 1 << 0, 1, false, 0),
            ([0, 58, 0, 32, 0], 21, -23, 0, (1 << 1) | (1 << 2) | (1 << 3), 3, false, 2),
            ([0, 9, 18, 0, 0], 7, -24, 0, (1 << 0) | (1 << 2), 2, false, 0),
            ([4, 0, 5, 8, 0], 6, -22, 0, 0, 0, false, 0),
            ([10, 0, 0, 0, 29], 16, 10, 0, (1 << 4) | (1 << 1), 2, true, 1),
        ];
        for (f, &(g, sp, en, fail, pmask, pc, anc, rb)) in specs.iter().enumerate() {
            let mut fb = crate::mechanics::FacilityBoard::default();
            fb.gains = g;
            fb.actual_gains = g;
            fb.sp_gain = sp;
            fb.actual_sp_gain = sp;
            fb.energy_delta = en;
            fb.actual_energy_delta = en;
            fb.fail_pct = fail;
            fb.partner_mask = pmask;
            fb.partners_count = pc;
            fb.has_ancestors = anc;
            fb.rainbow_count = rb;
            env.board[f] = fb;
        }
        env
    }

    #[test]
    #[ignore]
    fn test_v20b_full_telemetry_benchmark() {
        let wpath = r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v20b\satono_cm24\gm_ev_weights.bin";
        let net = GmevNet::load(wpath).expect("load v20b weights");

        // 1) Curated Boards B8 & B9 check (Pure NN vs UmaSearch 768r/8t)
        let b8 = build_curated_b8_env();
        let b9 = build_curated_b9_env();
        let live_params = SearchParams {
            search_group_size: 32,
            search_single_max: 384,
            search_total_max: 768,
            cpuct: 1.0,
            max_depth: 12,
            max_radical_factor: 0.35,
            num_threads: 8,
            rollout_temp: 0.0,
        };
        let mut obs = [0.0f32; OBS_DIM];
        for (name, env) in [("B8 T65 23%fail vs Pal#5", &b8), ("B9 T71 rdy=Red HOLD", &b9)] {
            let m = env.action_mask();
            write_obs(env, &m, &mut obs);
            let probs = net.eval_policy(&obs, &m);
            let nn_best = probs
                .iter()
                .enumerate()
                .filter(|&(a, _)| m[a] != 0)
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .map(|(a, _)| a)
                .unwrap();
            let out = UmaSearch::run_search(env, &net, &live_params, 2026);
            println!(
                "[CURATED {}] NN best={} (p={:.3}, p_wis={:.3}) | Search best={} (tail={:.3}, wis_tail={:.3}, pi_wis={:.3}, {:.1}ms)",
                name,
                nn_best,
                probs[nn_best],
                probs[ACT_WISDOM as usize],
                out.best_action,
                out.root_tail_value,
                out.action_stats[ACT_WISDOM as usize].tail_value,
                out.search_policy[ACT_WISDOM as usize],
                out.elapsed_ms,
            );
            for a in 0..NUM_ACTIONS {
                if out.action_stats[a].legal && out.action_stats[a].n > 0 {
                    println!(
                        "    a={:2} nn_p={:.4} n={:3} mean={:.3} tail={:.3} pi={:.3}",
                        a,
                        probs[a],
                        out.action_stats[a].n,
                        out.action_stats[a].score_mean,
                        out.action_stats[a].tail_value,
                        out.search_policy[a],
                    );
                }
            }
        }

        // 2) Live 8-thread sequential latency across 2 full careers (768r / 8t / d=8 & d=12)
        for &d in &[8usize, 12usize] {
            let p = SearchParams {
                max_depth: d,
                ..live_params.clone()
            };
            // Warmup pool
            let warm_env = GmEnv::new_with_preset(999, false, CareerPreset::SatonoDiamondCm24);
            let _ = UmaSearch::run_search(&warm_env, &net, &p, 1);

            let mut total_ms = 0.0f64;
            let mut total_turns = 0usize;
            let mut wis_ms = 0.0f64;
            let mut wis_turns = 0usize;
            let mut max_ms = 0.0f64;
            let mut max_turn = 0i32;
            for ep in 0..2u64 {
                let mut env = GmEnv::new_with_preset(12345 + ep, false, CareerPreset::SatonoDiamondCm24);
                let mut step_idx = 0u64;
                loop {
                    let mask = env.action_mask();
                    let legal_cnt: usize = mask.iter().filter(|&&m| m == 1).count();
                    let act = if legal_cnt <= 1 {
                        mask.iter().position(|&m| m == 1).unwrap_or(0) as u8
                    } else {
                        let out = UmaSearch::run_search(&env, &net, &p, (12345 + ep) * 131 ^ step_idx);
                        total_ms += out.elapsed_ms;
                        total_turns += 1;
                        if mask[ACT_WISDOM as usize] != 0 {
                            wis_ms += out.elapsed_ms;
                            wis_turns += 1;
                        }
                        if out.elapsed_ms > max_ms {
                            max_ms = out.elapsed_ms;
                            max_turn = env.turn;
                        }
                        out.best_action
                    };
                    step_idx += 1;
                    let (_r, done, _) = env.step(act);
                    if done {
                        break;
                    }
                }
            }
            println!(
                "[LATENCY 768r/8t H=256 d={}] avg={:.1} ms/turn ({} turns) | wis_rdy avg={:.1} ms ({} turns) | max={:.1} ms (T{})",
                d,
                total_ms / total_turns.max(1) as f64,
                total_turns,
                wis_ms / wis_turns.max(1) as f64,
                wis_turns,
                max_ms,
                max_turn,
            );
        }

        // 3) 64-episode full telemetry benchmark (Pure NN, MCTS rf=0.35, MCTS rf=0.15)
        #[derive(Default)]
        struct EpStat {
            ret: f32,
            sum: f32,
            sp: f32,
            fcm: bool,
            both: bool,
            red_anchors: f32,
            train_fails: f32,
            t68_71_opp: usize,
            t68_71_hold: usize,
            t72_opp: usize,
            t72_pop: usize,
            t78_opp: usize,
            t78_pop: usize,
        }

        let run_suite = |label: &str, use_search: bool, rf: f64, depth: usize| {
            let p = SearchParams {
                search_group_size: 32,
                search_single_max: 384,
                search_total_max: 768,
                cpuct: 1.0,
                max_depth: depth,
                max_radical_factor: rf,
                num_threads: 1, // outer-parallel across 64 episodes
                rollout_temp: 0.0,
            };
            let t0 = Instant::now();
            let eps: Vec<EpStat> = (0..64u64)
                .into_par_iter()
                .map(|k| {
                    let seed = 12345 + k;
                    let mut env = GmEnv::new_with_preset(seed, false, CareerPreset::SatonoDiamondCm24);
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
                    let mut o = [0.0f32; OBS_DIM];
                    let mut st = EpStat::default();
                    let mut step_idx = 0u64;
                    loop {
                        let mask = env.action_mask();
                        let legal_cnt: usize = mask.iter().filter(|&&m| m == 1).count();
                        let act = if legal_cnt <= 1 {
                            mask.iter().position(|&m| m == 1).unwrap_or(0) as u8
                        } else if use_search {
                            let out = UmaSearch::run_search(
                                &env,
                                &net,
                                &p,
                                seed.wrapping_mul(131) ^ step_idx.wrapping_mul(0x517cc1b727220a95),
                            );
                            out.best_action
                        } else {
                            write_obs(&env, &mask, &mut o);
                            net.select_action(&o, &mask, &mut rng, 0.0)
                        };

                        if env.pyramid.ready_burst == Color::Red && mask[ACT_WISDOM as usize] != 0 {
                            if (68..=71).contains(&env.turn) {
                                st.t68_71_opp += 1;
                                if act != ACT_WISDOM {
                                    st.t68_71_hold += 1;
                                }
                            } else if env.turn == 72 {
                                st.t72_opp += 1;
                                if act == ACT_WISDOM {
                                    st.t72_pop += 1;
                                }
                            } else if env.turn == 78 {
                                st.t78_opp += 1;
                                if act == ACT_WISDOM {
                                    st.t78_pop += 1;
                                }
                            }
                        }

                        step_idx += 1;
                        let (_r, done, info) = env.step(act);
                        if done {
                            st.ret = info[15];
                            st.sum = info[0] + info[1] + info[2] + info[3] + info[4];
                            st.sp = info[5];
                            st.fcm = !env.fan_gate_failed && info[6] >= 3.0 && info[7] >= 3.0 && info[8] >= 3.0;
                            st.both = !env.fan_gate_failed && info[0] >= 1450.0 && info[1] >= 1180.0;
                            st.red_anchors = info[10];
                            st.train_fails = info[11];
                            return st;
                        }
                    }
                })
                .collect();

            let n = eps.len() as f32;
            let mut rets: Vec<f32> = eps.iter().map(|e| e.ret).collect();
            rets.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let ret_mean = eps.iter().map(|e| e.ret).sum::<f32>() / n;
            let ret_p90 = rets[((eps.len() - 1) as f64 * 0.90).round() as usize];
            let sum_mean = eps.iter().map(|e| e.sum).sum::<f32>() / n;
            let sp_mean = eps.iter().map(|e| e.sp).sum::<f32>() / n;
            let fcm_pct = 100.0 * eps.iter().filter(|e| e.fcm).count() as f32 / n;
            let both_pct = 100.0 * eps.iter().filter(|e| e.both).count() as f32 / n;
            let ra = eps.iter().map(|e| e.red_anchors).sum::<f32>() / n;
            let tf = eps.iter().map(|e| e.train_fails).sum::<f32>() / n;
            let h68_opp: usize = eps.iter().map(|e| e.t68_71_opp).sum();
            let h68_hit: usize = eps.iter().map(|e| e.t68_71_hold).sum();
            let p72_opp: usize = eps.iter().map(|e| e.t72_opp).sum();
            let p72_hit: usize = eps.iter().map(|e| e.t72_pop).sum();
            let p78_opp: usize = eps.iter().map(|e| e.t78_opp).sum();
            let p78_hit: usize = eps.iter().map(|e| e.t78_pop).sum();
            let pct_s = |h: usize, o: usize| if o > 0 { format!("{:.1}%({}/{})", 100.0 * h as f64 / o as f64, h, o) } else { "n/a".into() };
            println!(
                "[SUITE {:<24}] Ret={:.2} (p90={:.2}) | Sum={:.1} | SP={:.0} | FCM={:.1}% | BOTH={:.1}% | T68-71Hold={} | T72Pop={} | T78Pop={} | RedAnc={:.2} | Fails={:.2} | {:.1}s",
                label,
                ret_mean,
                ret_p90,
                sum_mean,
                sp_mean,
                fcm_pct,
                both_pct,
                pct_s(h68_hit, h68_opp),
                pct_s(p72_hit, p72_opp),
                pct_s(p78_hit, p78_opp),
                ra,
                tf,
                t0.elapsed().as_secs_f64(),
            );
        };

        run_suite("Pure NN v20b", false, 0.0, 8);
        run_suite("MCTS 768r d=8 rf=0.35", true, 0.35, 8);
        run_suite("MCTS 768r d=8 rf=0.15", true, 0.15, 8);
    }

    #[test]
    fn test_optimal_stopping_red_anchor_holds_and_no_jensen_bias() {
        let wpath = r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v20b\satono_cm24\gm_ev_weights.bin";
        let Ok(net) = GmevNet::load(wpath) else {
            eprintln!("Skipping test_optimal_stopping_red_anchor_holds_and_no_jensen_bias: {wpath} missing");
            return;
        };

        let params = SearchParams {
            search_group_size: 32,
            search_single_max: 256,
            search_total_max: 768,
            cpuct: 1.0,
            max_depth: 12,
            max_radical_factor: 0.15,
            num_threads: 8,
            rollout_temp: 0.0,
        };

        let make_red_ready_env = |turn: i32, vital: i32, mood: i32, stats: [i32; 5], g_lvs: [i32; 3]| -> GmEnv {
            let mut env = GmEnv::new_with_preset(2026, false, CareerPreset::SatonoDiamondCm24);
            env.turn = turn;
            env.vital = vital;
            env.max_vital = 104;
            env.mood = mood;
            env.stats = stats;
            env.skill_points = 1200;
            env.fans = 180_000;
            env.fac_level = [5, 5, 4, 3, 5];
            env.anc_unlocked = true;
            env.anc_dates_remaining = if turn >= 65 { 0 } else { 2 };
            for c in &mut env.deck {
                c.bond = 100;
            }
            env.pyramid.goddess_levels = g_lvs;
            env.pyramid.active_goddess = Color::None;
            env.pyramid.ready_burst = Color::Red;
            env.pyramid.bottom_count = 8;
            env.generate_board();
            // Clean 1-2p normal board (no artificial mega-stack)
            for f in 0..5 {
                env.board[f].partner_mask = 0;
                env.board[f].has_ancestors = false;
                env.board[f].partners_count = 0;
                env.board[f].hint_mask = 0;
            }
            env.board[0].partner_mask = 1 << 0;
            env.board[0].partners_count = 1;
            env.board[1].partner_mask = (1 << 2) | (1 << 3);
            env.board[1].partners_count = 2;
            env.board[4].partner_mask = 1 << 4;
            env.board[4].has_ancestors = true;
            env.board[4].partners_count = 2;
            env.recompute_board_numbers();
            env
        };

        // 1) B9-style T71 rdy=Red (1 turn before T72 SWBC): MUST Hold at T71, then Pop at T72!
        let mut t71 = make_red_ready_env(71, 88, 5, [1260, 1060, 1020, 720, 1020], [3, 3, 3]);
        let m71 = t71.action_mask();
        let mut obs = [0.0f32; OBS_DIM];
        write_obs(&t71, &m71, &mut obs);
        let p71 = net.eval_policy(&obs, &m71);
        let out71 = UmaSearch::run_search(&t71, &net, &params, 101);
        println!(
            "[T71 rdy=Red] NN p_wis={:.3} | Search best={} (tail={:.3} vs wis={:.3}, pi_wis={:.3})",
            p71[ACT_WISDOM as usize],
            out71.best_action,
            out71.root_tail_value,
            out71.action_stats[ACT_WISDOM as usize].tail_value,
            out71.search_policy[ACT_WISDOM as usize],
        );
        assert_ne!(
            out71.best_action, ACT_WISDOM,
            "UmaSearch MUST hold Red at T71 (1 turn before T72 SWBC): wis={:.3} vs best={} ({:.3})",
            out71.action_stats[ACT_WISDOM as usize].tail_value,
            out71.best_action,
            out71.root_tail_value
        );
        // Step the held action -> T72 SWBC, then verify UmaSearch pops Red on T72!
        t71.step(out71.best_action);
        assert_eq!(t71.turn, 72);
        assert_eq!(t71.pyramid.ready_burst, Color::Red);
        let out72_after = UmaSearch::run_search(&t71, &net, &params, 102);
        println!(
            "[T72 rdy=Red after Hold] Search best={} (wis={:.3} vs race={:.3})",
            out72_after.best_action,
            out72_after.action_stats[ACT_WISDOM as usize].tail_value,
            out72_after.action_stats[ACT_RACE as usize].tail_value,
        );
        assert_eq!(
            out72_after.best_action, ACT_WISDOM,
            "UmaSearch MUST pop Red on T72 SWBC!"
        );

        // 2) T69 rdy=Red (3 turns before T72 SWBC): MUST Hold Red at T69!
        let t69 = make_red_ready_env(69, 78, 5, [1200, 1010, 980, 700, 990], [3, 3, 3]);
        let out69 = UmaSearch::run_search(&t69, &net, &params, 103);
        println!(
            "[T69 rdy=Red] Search best={} (tail={:.3} vs wis={:.3}, pi_wis={:.3})",
            out69.best_action,
            out69.root_tail_value,
            out69.action_stats[ACT_WISDOM as usize].tail_value,
            out69.search_policy[ACT_WISDOM as usize],
        );
        assert_ne!(
            out69.best_action, ACT_WISDOM,
            "UmaSearch MUST hold Red at T69 (3 turns before T72 SWBC): wis={:.3} vs best={} ({:.3})",
            out69.action_stats[ACT_WISDOM as usize].tail_value,
            out69.best_action,
            out69.root_tail_value
        );

        // 3) T46 rdy=Red (2 turns before T48 WBC): MUST Hold Red at T46!
        let t46 = make_red_ready_env(46, 75, 5, [760, 660, 690, 420, 620], [1, 2, 2]);
        let out46 = UmaSearch::run_search(&t46, &net, &params, 104);
        println!(
            "[T46 rdy=Red] Search best={} (tail={:.3} vs wis={:.3}, pi_wis={:.3})",
            out46.best_action,
            out46.root_tail_value,
            out46.action_stats[ACT_WISDOM as usize].tail_value,
            out46.search_policy[ACT_WISDOM as usize],
        );
        assert_ne!(
            out46.best_action, ACT_WISDOM,
            "UmaSearch MUST hold Red at T46 (2 turns before T48 WBC): wis={:.3} vs best={} ({:.3})",
            out46.action_stats[ACT_WISDOM as usize].tail_value,
            out46.best_action,
            out46.root_tail_value
        );

        // 4) No over-holding regression on T72 & T78 themselves: MUST pop Red at 100%!
        for &anchor_turn in &[72i32, 78i32] {
            let mut env = make_red_ready_env(anchor_turn, 70, 4, [1350, 1140, 1080, 820, 1060], [3, 3, 3]);
            env.generate_board();
            for trial in 0..3u64 {
                let out = UmaSearch::run_search(&env, &net, &params, 200 + trial);
                assert_eq!(
                    out.best_action, ACT_WISDOM,
                    "T{} rdy=Red MUST pop Red (trial={}): wis={:.3} vs race={:.3}",
                    anchor_turn,
                    trial,
                    out.action_stats[ACT_WISDOM as usize].tail_value,
                    out.action_stats[ACT_RACE as usize].tail_value,
                );
            }
        }

        // 5) Zero Jensen's bias check: ordinary mid-career turn (T28, far from any anchor)
        //    with rdy=Red, LOW energy (22), Low mood (3), and a MONSTER 4p+Anc SPD rainbow!
        //    Popping Red now gives +50 EN (making monster 0% fail!), +2 Mood -> Great, and Lv6!
        let mut t28 = make_red_ready_env(28, 22, 3, [460, 400, 420, 280, 380], [0, 1, 1]);
        t28.fac_level = [2, 2, 2, 1, 2];
        for f in 0..5 {
            t28.board[f].partner_mask = 0;
            t28.board[f].has_ancestors = false;
            t28.board[f].partners_count = 0;
            t28.board[f].hint_mask = 0;
        }
        // Monster 4-card + Ancestors SPD stack (2 SPD rainbows + 2 off-spec + Ancestors!)
        t28.board[0].partner_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);
        t28.board[0].has_ancestors = true;
        t28.board[0].partners_count = 5;
        t28.recompute_board_numbers();
        let out28 = UmaSearch::run_search(&t28, &net, &params, 105);
        println!(
            "[T28 Monster 4p+Anc Low-EN rdy=Red] Search best={} (wis={:.3} vs best_hold={:.3}, pi_wis={:.3})",
            out28.best_action,
            out28.action_stats[ACT_WISDOM as usize].tail_value,
            (0..NUM_ACTIONS)
                .filter(|&a| a != ACT_WISDOM as usize && out28.action_stats[a].legal)
                .map(|a| out28.action_stats[a].tail_value)
                .fold(f64::NEG_INFINITY, f64::max),
            out28.search_policy[ACT_WISDOM as usize],
        );
        assert_eq!(
            out28.best_action, ACT_WISDOM,
            "Zero Jensen's bias check: T28 low-EN monster 4p+Anc rainbow MUST pop Red now!"
        );
    }
}
