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
use crate::mechanics::{ACT_WISDOM, NUM_ACTIONS, OBS_DIM};
use crate::nn_eval::GmevNet;
use crate::obs::write_obs;

pub const SCORE_MIN: f64 = -20.0;
pub const SCORE_MAX: f64 = 60.0;
pub const SCORE_STEP: f64 = 0.05;
pub const NUM_BINS: usize = 1600; // (60.0 - (-20.0)) / 0.05

/// Softmax temperature over `(tail_value - max_val) / temp` for distillation `search_policy`.
pub const SEARCH_POLICY_TEMP: f64 = 0.20;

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
        let t0 = Instant::now();
        let mask = root.action_mask();

        let mut legal_actions = [0u8; NUM_ACTIONS];
        let mut legal_cnt = 0usize;
        for a in 0..NUM_ACTIONS {
            if mask[a] != 0 {
                legal_actions[legal_cnt] = a as u8;
                legal_cnt += 1;
            }
        }

        // Fast-path: single legal action -> return immediately with 0 rollouts!
        if legal_cnt <= 1 {
            let best_action = if legal_cnt == 1 { legal_actions[0] } else { 0 };
            let mut obs = [0.0f32; OBS_DIM];
            write_obs(root, &mask, &mut obs);
            let (vm, vs) = net.eval_value_dist(&obs);
            let rf = adjust_radical_factor(params.max_radical_factor, root.turn);

            let mut stats = ActionStats::new();
            stats.add_sample(vm as f64, vs as f64);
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
        // From Turn 62 onward (<=17 turns remaining), roll straight to T78 terminal so MCTS sees
        // exact T72 SWBC + T78 GM Final terminal scores directly without Value Head truncation error!
        let mut eff_params = params.clone();
        if root.turn >= 62 {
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
        // Always include: top-2 legal actions by NN prob, every action with prob >= 0.005, and ACT_WISDOM if legal.
        let mut root_obs = [0.0f32; OBS_DIM];
        write_obs(root, &mask, &mut root_obs);
        let nn_probs = net.eval_policy(&root_obs, &mask);

        let mut ranked: Vec<(u8, f32)> = legal_actions[..legal_cnt]
            .iter()
            .map(|&a| (a, nn_probs[a as usize]))
            .collect();
        ranked.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut cand_actions = [0u8; NUM_ACTIONS];
        let mut cand_cnt = 0usize;
        for (rank_idx, &(a, p)) in ranked.iter().enumerate() {
            if rank_idx < 2 || p >= 0.005 || a == ACT_WISDOM {
                cand_actions[cand_cnt] = a;
                cand_cnt += 1;
            }
        }
        if cand_cnt == 0 {
            cand_actions[0] = legal_actions[0];
            cand_cnt = 1;
        }
        let total_max = params.search_total_max.max(cand_cnt * group_size);

        let mut stats: Vec<ActionStats> = (0..NUM_ACTIONS).map(|_| ActionStats::new()).collect();
        let mut cached_eval = [(0.0f64, 0.0f64, f64::NEG_INFINITY); NUM_ACTIONS];
        let mut total_n = 0usize;

        let pool = if params.num_threads > 1 {
            Some(get_or_create_pool(params.num_threads))
        } else {
            None
        };

        // 1. Initial pass: simulate `group_size` paired-CRN rollouts for every contender in one batch.
        let init_jobs: Vec<(u8, usize)> = cand_actions[..cand_cnt]
            .iter()
            .flat_map(|&a| (0..group_size).map(move |k| (a, k)))
            .collect();

        let init_results = run_rollout_batch(root, net, params, seed, &init_jobs, pool.as_deref());
        for (&(a, _), &(m, s)) in init_jobs.iter().zip(init_results.iter()) {
            stats[a as usize].add_sample(m, s);
        }
        total_n += init_jobs.len();

        for &a in &cand_actions[..cand_cnt] {
            cached_eval[a as usize] = stats[a as usize].get_weighted_mean_score(rf);
        }

        // 2. Adaptive PUCT loop: expand contender maximizing `tail + cpuct * prior * expected_stdev * sqrt(N) / n`
        while total_n < total_max {
            let mut best_a = cand_actions[0];
            let mut best_tail = f64::NEG_INFINITY;
            let mut stdev_sum = 0.0f64;
            for &a in &cand_actions[..cand_cnt] {
                let (_m, sd, tv) = cached_eval[a as usize];
                stdev_sum += sd;
                if tv > best_tail {
                    best_tail = tv;
                    best_a = a;
                }
            }
            if stats[best_a as usize].n >= single_max {
                break;
            }

            let expected_stdev = (stdev_sum / (cand_cnt as f64)).max(0.25);
            let sqrt_total = (total_n as f64).sqrt();

            let mut pick_a: Option<u8> = None;
            let mut best_ucb = f64::NEG_INFINITY;
            for &a in &cand_actions[..cand_cnt] {
                let st = &stats[a as usize];
                if st.n >= single_max {
                    continue;
                }
                let tv = cached_eval[a as usize].2;
                let prior = 0.25 + 0.75 * (nn_probs[a as usize] as f64);
                let ucb = tv + params.cpuct * prior * expected_stdev * sqrt_total / (st.n as f64);
                if ucb > best_ucb {
                    best_ucb = ucb;
                    pick_a = Some(a);
                }
            }

            let Some(a) = pick_a else {
                break;
            };

            let start_idx = stats[a as usize].n;
            let batch = group_size
                .min(total_max - total_n)
                .min(single_max - start_idx);
            if batch == 0 {
                break;
            }

            let jobs: Vec<(u8, usize)> = (0..batch).map(|k| (a, start_idx + k)).collect();
            let results = run_rollout_batch(root, net, params, seed, &jobs, pool.as_deref());
            let st = &mut stats[a as usize];
            for &(m, s) in &results {
                st.add_sample(m, s);
            }
            total_n += batch;
            cached_eval[a as usize] = st.get_weighted_mean_score(rf);
        }

        // 2b. Paired Equal-n Top-2 Playoff:
        // Rank visited contenders by `tail_value` (ties broken by higher `n`).
        // If the top-2 contenders are close (`|tail1 - tail2| < 0.25`) AND have unequal sample
        // counts (`n1 != n2`), top up the lower-`n` contender using the exact same `k = n_low..target_n`
        // CRN seeds so the final top-2 comparison runs on strictly paired equal-`n` trajectories!
        if cand_cnt >= 2 {
            let mut order: Vec<u8> = cand_actions[..cand_cnt].to_vec();
            order.sort_by(|&x, &y| {
                let tx = cached_eval[x as usize].2;
                let ty = cached_eval[y as usize].2;
                ty.partial_cmp(&tx)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| stats[y as usize].n.cmp(&stats[x as usize].n))
                    .then_with(|| x.cmp(&y))
            });
            let a1 = order[0];
            let a2 = order[1];
            let t1 = cached_eval[a1 as usize].2;
            let t2 = cached_eval[a2 as usize].2;
            let n1 = stats[a1 as usize].n;
            let n2 = stats[a2 as usize].n;
            if (t1 - t2).abs() < 0.25 && n1 != n2 {
                let (a_low, n_low, n_high) = if n1 < n2 {
                    (a1, n1, n2)
                } else {
                    (a2, n2, n1)
                };
                let target_n = n_high.min(single_max);
                if target_n > n_low {
                    let jobs: Vec<(u8, usize)> = (n_low..target_n).map(|k| (a_low, k)).collect();
                    let results = run_rollout_batch(root, net, params, seed, &jobs, pool.as_deref());
                    let st = &mut stats[a_low as usize];
                    for &(m, s) in &results {
                        st.add_sample(m, s);
                    }
                    total_n += jobs.len();
                    cached_eval[a_low as usize] = st.get_weighted_mean_score(rf);
                }
            }
        }

        // 3. Finalize summaries, best action, and clean softmax distillation policy
        let mut summaries = [ActionSummary::default(); NUM_ACTIONS];
        let mut best_action = cand_actions[0];
        let mut max_tail = f64::NEG_INFINITY;
        let mut best_n = 0usize;

        for &a in &cand_actions[..cand_cnt] {
            let idx = a as usize;
            let (m, sd, tv) = cached_eval[idx];
            let n = stats[idx].n;
            summaries[idx] = ActionSummary {
                legal: true,
                n,
                score_mean: m,
                score_stdev: sd,
                tail_value: tv,
            };
            if tv > max_tail || (tv == max_tail && n > best_n) {
                max_tail = tv;
                best_action = a;
                best_n = n;
            }
        }

        let mut search_policy = [0.0f32; NUM_ACTIONS];
        let mut sum_exp = 0.0f64;
        let mut exps = [0.0f64; NUM_ACTIONS];
        for &a in &cand_actions[..cand_cnt] {
            let idx = a as usize;
            let z = ((cached_eval[idx].2 - max_tail) / SEARCH_POLICY_TEMP).clamp(-60.0, 0.0);
            let e = z.exp();
            exps[idx] = e;
            sum_exp += e;
        }
        if sum_exp > 1e-12 {
            let inv = 1.0 / sum_exp;
            for &a in &cand_actions[..cand_cnt] {
                search_policy[a as usize] = (exps[a as usize] * inv) as f32;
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

/// Simulate one rollout starting with `first_action` from `root`.
/// Handles 0-turn `ACT_WISDOM` seamlessly by counting elapsed turns (`env.turn - root.turn`).
#[inline]
fn simulate_single_rollout(
    root: &GmEnv,
    net: &GmevNet,
    first_action: u8,
    max_depth: usize,
    rollout_temp: f32,
    rollout_seed: u64,
) -> (f64, f64) {
    let mut env = root.clone();
    env.crn_seed = Some(rollout_seed);
    env.rng = Xoshiro256PlusPlus::seed_from_u64(rollout_seed);
    let mut policy_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(rollout_seed ^ 0xA5A5_5A5A_1234_5678));

    let root_turn = env.turn;
    let (_r, mut done, _info) = env.step(first_action);
    if done {
        return (env.ep_return as f64, 0.0);
    }

    let max_steps = max_depth.saturating_mul(2) + 16;
    let mut steps = 0usize;
    let mut obs = [0.0f32; OBS_DIM];

    while !done && (env.turn - root_turn) < (max_depth as i32) && steps < max_steps {
        let mask = env.action_mask();
        // Fast-path: if only 1 legal action exists, skip NN evaluation completely!
        let mut legal_cnt = 0u8;
        let mut only_act = 0u8;
        for a in 0..NUM_ACTIONS {
            if mask[a] != 0 {
                legal_cnt += 1;
                only_act = a as u8;
            }
        }
        let act = if legal_cnt == 1 {
            only_act
        } else {
            write_obs(&env, &mask, &mut obs);
            net.select_action(&obs, &mask, &mut policy_rng, rollout_temp)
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
    jobs: &[(u8, usize)],
    pool: Option<&rayon::ThreadPool>,
) -> Vec<(f64, f64)> {
    let run_job = |&(action, rollout_idx): &(u8, usize)| -> (f64, f64) {
        // Common Random Numbers (CRN): rollout index `k` uses the SAME base RNG stream across
        // all candidate actions so random future luck cancels out when comparing contenders!
        let rseed = splitmix64(
            seed.wrapping_add((rollout_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
        );
        simulate_single_rollout(
            root,
            net,
            action,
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
                    let (ma, _) = simulate_single_rollout(base_env, &net, act_a, 5, 0.0, rseed);
                    let (mb, _) = simulate_single_rollout(base_env, &net, act_b, 5, 0.0, rseed);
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
}
