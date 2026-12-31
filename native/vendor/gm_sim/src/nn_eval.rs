//! Pure-Rust loader & fast SIMD-accelerated inference for `GMEV` v1 and v2 weight binaries.
//!
//! Matches `gm_rl/train/export_weights.py` and `gm_rl/train/model.py` bit-for-bit (`< 1e-5`):
//! - Header: 28 bytes little-endian `<4s6I`:
//!   `magic = b"GMEV"`, `version` (`1` = shared trunk, `2` = separate Actor & Critic trunks),
//!   `obs_dim`, `num_actions`, `hidden_dim`, `num_blocks`, `flags` (bit 0 = distributional value head).
//! - Normalization: `clamp((obs - obs_mean) / max(obs_std, 1e-5), -10.0, 10.0)`.
//! - Pre-LayerNorm (`eps = 1e-5`) Residual MLP blocks with SiLU activation.
//! - Distributional value head: `(v_mean, clamp(softplus(raw_std) + 0.10, 0.10, 12.0))`.

use std::fs;
use std::path::Path;

use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::mechanics::{NUM_ACTIONS, OBS_DIM};

pub const GMEV_MAGIC: &[u8; 4] = b"GMEV";
pub const GMEV_HEADER_SIZE: usize = 28;
pub const GMEV_FLAG_DIST_VALUE: u32 = 1;

pub const LAYER_NORM_EPS: f32 = 1e-5;
pub const OBS_STD_MIN: f32 = 1e-5;
pub const OBS_CLIP: f32 = 10.0;
pub const VAL_STD_MIN: f32 = 0.10;
pub const VAL_STD_MAX: f32 = 12.0;
pub const V1_DEFAULT_STDEV: f32 = 1.5;

const STACK_HIDDEN_CAP: usize = 1024;

#[derive(Clone, Debug)]
struct ResBlockWeights {
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    fc1_w: Vec<f32>, // [H, H] row-major
    fc1_b: Vec<f32>, // [H]
    fc2_w: Vec<f32>, // [H, H] row-major
    fc2_b: Vec<f32>, // [H]
}

#[derive(Clone, Debug)]
struct TrunkWeights {
    in_w: Vec<f32>,    // [H, obs_dim] row-major
    in_b: Vec<f32>,    // [H]
    in_ln_w: Vec<f32>, // [H]
    in_ln_b: Vec<f32>, // [H]
    blocks: Vec<ResBlockWeights>,
    out_ln_w: Vec<f32>, // [H]
    out_ln_b: Vec<f32>, // [H]
}

/// Pure-Rust `GMEV` v1 / v2 Actor-Critic neural network evaluator.
/// Thread-safe (`Send + Sync`) and allocation-free during inference for `hidden_dim <= 1024`.
#[derive(Clone, Debug)]
pub struct GmevNet {
    pub version: u32,
    pub obs_dim: usize,
    pub num_actions: usize,
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub flags: u32,
    pub distributional_value: bool,

    obs_mean: Vec<f32>,
    obs_std: Vec<f32>,

    actor: TrunkWeights,
    pi_w: Vec<f32>, // [num_actions, H]
    pi_b: Vec<f32>, // [num_actions]

    critic: Option<TrunkWeights>, // Some(_) for GMEV v2, None for GMEV v1
    v_w: Vec<f32>,                // [v_out, H]
    v_b: Vec<f32>,                // [v_out]

    use_avx2_fma: bool,
}

impl GmevNet {
    /// Load a `GMEV` v1 or v2 binary weights file from disk.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let raw = fs::read(p).map_err(|e| format!("Failed to read {}: {}", p.display(), e))?;
        Self::from_bytes(&raw)
    }

    /// Parse and validate a `GMEV` v1 or v2 binary buffer.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < GMEV_HEADER_SIZE {
            return Err(format!(
                "Buffer too small ({} bytes) for 28-byte GMEV header",
                raw.len()
            ));
        }

        if &raw[0..4] != GMEV_MAGIC {
            return Err(format!("Invalid GMEV magic: {:?}", &raw[0..4]));
        }

        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };

        let version = read_u32(4);
        let obs_dim = read_u32(8) as usize;
        let num_actions = read_u32(12) as usize;
        let hidden_dim = read_u32(16) as usize;
        let num_blocks = read_u32(20) as usize;
        let flags = read_u32(24);

        if version != 1 && version != 2 {
            return Err(format!(
                "Unsupported GMEV version {} (expected 1 or 2)",
                version
            ));
        }
        if obs_dim != OBS_DIM {
            return Err(format!(
                "OBS_DIM mismatch: file has {}, simulator expects {}",
                obs_dim, OBS_DIM
            ));
        }
        if num_actions != NUM_ACTIONS {
            return Err(format!(
                "NUM_ACTIONS mismatch: file has {}, simulator expects {}",
                num_actions, NUM_ACTIONS
            ));
        }
        if hidden_dim == 0 {
            return Err("Invalid hidden_dim = 0".to_string());
        }

        let distributional_value = (flags & GMEV_FLAG_DIST_VALUE) != 0;
        let v_out = if distributional_value { 2usize } else { 1usize };

        let trunk_floats = |od: usize, h: usize, nb: usize| -> usize {
            (h * od + 3 * h) + nb * (2 * h * h + 4 * h) + 2 * h
        };
        let mut exp_floats = 2 * obs_dim
            + trunk_floats(obs_dim, hidden_dim, num_blocks)
            + num_actions * hidden_dim
            + num_actions;
        if version == 2 {
            exp_floats += trunk_floats(obs_dim, hidden_dim, num_blocks);
        }
        exp_floats += v_out * hidden_dim + v_out;

        let exp_bytes = GMEV_HEADER_SIZE + exp_floats * 4;
        if raw.len() != exp_bytes {
            return Err(format!(
                "GMEV byte size mismatch: got {}, expected {} (v{}, H={}, blocks={}, flags={})",
                raw.len(),
                exp_bytes,
                version,
                hidden_dim,
                num_blocks,
                flags
            ));
        }

        let payload = &raw[GMEV_HEADER_SIZE..];
        let mut floats = Vec::with_capacity(exp_floats);
        for chunk in payload.chunks_exact(4) {
            floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let mut offset = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let slice = floats[offset..offset + n].to_vec();
            offset += n;
            slice
        };

        let obs_mean = take(obs_dim);
        let mut obs_std = take(obs_dim);
        for s in &mut obs_std {
            if *s < OBS_STD_MIN {
                *s = OBS_STD_MIN;
            }
        }

        let take_trunk = |take_fn: &mut dyn FnMut(usize) -> Vec<f32>| -> TrunkWeights {
            let h = hidden_dim;
            let in_w = take_fn(h * obs_dim);
            let in_b = take_fn(h);
            let in_ln_w = take_fn(h);
            let in_ln_b = take_fn(h);
            let mut blocks = Vec::with_capacity(num_blocks);
            for _ in 0..num_blocks {
                let ln_w = take_fn(h);
                let ln_b = take_fn(h);
                let fc1_w = take_fn(h * h);
                let fc1_b = take_fn(h);
                let fc2_w = take_fn(h * h);
                let fc2_b = take_fn(h);
                blocks.push(ResBlockWeights {
                    ln_w,
                    ln_b,
                    fc1_w,
                    fc1_b,
                    fc2_w,
                    fc2_b,
                });
            }
            let out_ln_w = take_fn(h);
            let out_ln_b = take_fn(h);
            TrunkWeights {
                in_w,
                in_b,
                in_ln_w,
                in_ln_b,
                blocks,
                out_ln_w,
                out_ln_b,
            }
        };

        let actor = take_trunk(&mut take);
        let pi_w = take(num_actions * hidden_dim);
        let pi_b = take(num_actions);
        let critic = if version == 2 {
            Some(take_trunk(&mut take))
        } else {
            None
        };
        let v_w = take(v_out * hidden_dim);
        let v_b = take(v_out);

        debug_assert_eq!(offset, exp_floats);

        let use_avx2_fma = detect_avx2_fma();

        Ok(Self {
            version,
            obs_dim,
            num_actions,
            hidden_dim,
            num_blocks,
            flags,
            distributional_value,
            obs_mean,
            obs_std,
            actor,
            pi_w,
            pi_b,
            critic,
            v_w,
            v_b,
            use_avx2_fma,
        })
    }

    #[inline]
    fn normalize_obs(&self, obs: &[f32; OBS_DIM]) -> [f32; OBS_DIM] {
        let mut x_norm = [0.0f32; OBS_DIM];
        for i in 0..OBS_DIM {
            let v = (obs[i] - self.obs_mean[i]) / self.obs_std[i];
            x_norm[i] = v.clamp(-OBS_CLIP, OBS_CLIP);
        }
        x_norm
    }

    fn run_trunk_into(
        &self,
        x_norm: &[f32; OBS_DIM],
        trunk: &TrunkWeights,
        out: &mut [f32],
        buf_a: &mut [f32],
        buf_b: &mut [f32],
    ) {
        let h = self.hidden_dim;
        // in_proj -> in_ln -> silu (stored in `out`)
        self.linear(x_norm, &trunk.in_w, &trunk.in_b, &mut buf_a[..h]);
        layer_norm(&buf_a[..h], &trunk.in_ln_w, &trunk.in_ln_b, &mut out[..h]);
        silu_inplace(&mut out[..h]);

        // Residual blocks: x = x + fc2(SiLU(fc1(ln(x))))
        for blk in &trunk.blocks {
            layer_norm(&out[..h], &blk.ln_w, &blk.ln_b, &mut buf_a[..h]);
            self.linear(&buf_a[..h], &blk.fc1_w, &blk.fc1_b, &mut buf_b[..h]);
            silu_inplace(&mut buf_b[..h]);
            self.linear_add(&buf_b[..h], &blk.fc2_w, &blk.fc2_b, &mut out[..h]);
        }

        // out_ln -> `buf_a`, then copy into `out`
        layer_norm(&out[..h], &trunk.out_ln_w, &trunk.out_ln_b, &mut buf_a[..h]);
        out[..h].copy_from_slice(&buf_a[..h]);
    }

    #[inline]
    fn linear(&self, x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
        let out_dim = b.len();
        let in_dim = x.len();
        debug_assert_eq!(out.len(), out_dim);
        debug_assert_eq!(w.len(), out_dim * in_dim);

        #[cfg(target_arch = "x86_64")]
        if self.use_avx2_fma {
            unsafe {
                matvec_avx2_fma(x, w, b, out, false);
            }
            return;
        }
        matvec_scalar(x, w, b, out, false);
    }

    #[inline]
    fn linear_add(&self, x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
        let out_dim = b.len();
        let in_dim = x.len();
        debug_assert_eq!(out.len(), out_dim);
        debug_assert_eq!(w.len(), out_dim * in_dim);

        #[cfg(target_arch = "x86_64")]
        if self.use_avx2_fma {
            unsafe {
                matvec_avx2_fma(x, w, b, out, true);
            }
            return;
        }
        matvec_scalar(x, w, b, out, true);
    }

    #[inline]
    fn eval_pi_from_hidden(&self, h_pi: &[f32]) -> [f32; NUM_ACTIONS] {
        let mut logits = [0.0f32; NUM_ACTIONS];
        self.linear(h_pi, &self.pi_w, &self.pi_b, &mut logits);
        logits
    }

    #[inline]
    fn eval_value_from_hidden(&self, h_v: &[f32]) -> (f32, f32) {
        if self.distributional_value {
            let mut v_raw = [0.0f32; 2];
            self.linear(h_v, &self.v_w, &self.v_b, &mut v_raw);
            let mean = v_raw[0];
            let stdev = (softplus_f32(v_raw[1]) + VAL_STD_MIN).clamp(VAL_STD_MIN, VAL_STD_MAX);
            (mean, stdev)
        } else {
            let mut v_raw = [0.0f32; 1];
            self.linear(h_v, &self.v_w, &self.v_b, &mut v_raw);
            (v_raw[0], V1_DEFAULT_STDEV)
        }
    }

    /// Evaluate raw unmasked policy logits using ONLY the Actor trunk.
    pub fn eval_policy_logits(&self, obs: &[f32; OBS_DIM]) -> [f32; NUM_ACTIONS] {
        let x_norm = self.normalize_obs(obs);
        let h = self.hidden_dim;
        if h <= STACK_HIDDEN_CAP {
            let mut out = [0.0f32; STACK_HIDDEN_CAP];
            let mut buf_a = [0.0f32; STACK_HIDDEN_CAP];
            let mut buf_b = [0.0f32; STACK_HIDDEN_CAP];
            self.run_trunk_into(
                &x_norm,
                &self.actor,
                &mut out[..h],
                &mut buf_a[..h],
                &mut buf_b[..h],
            );
            self.eval_pi_from_hidden(&out[..h])
        } else {
            let mut out = vec![0.0f32; h];
            let mut buf_a = vec![0.0f32; h];
            let mut buf_b = vec![0.0f32; h];
            self.run_trunk_into(&x_norm, &self.actor, &mut out, &mut buf_a, &mut buf_b);
            self.eval_pi_from_hidden(&out)
        }
    }

    /// Masked action probabilities using ONLY the Actor trunk (fast path for rollouts!).
    pub fn eval_policy(&self, obs: &[f32; OBS_DIM], mask: &[u8; NUM_ACTIONS]) -> [f32; NUM_ACTIONS] {
        let logits = self.eval_policy_logits(obs);
        masked_softmax(&logits, mask, 1.0)
    }

    /// Select a legal action using ONLY the Actor trunk.
    /// - When `temperature <= 0.0`, returns deterministic argmax over legal actions.
    /// - Otherwise samples from `softmax(logits / temperature)` over legal actions.
    pub fn select_action(
        &self,
        obs: &[f32; OBS_DIM],
        mask: &[u8; NUM_ACTIONS],
        rng: &mut Xoshiro256PlusPlus,
        temperature: f32,
    ) -> u8 {
        let logits = self.eval_policy_logits(obs);
        let any_legal = mask.iter().any(|&m| m != 0);

        if temperature <= 0.0 {
            let mut best_a = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for a in 0..NUM_ACTIONS {
                if !any_legal || mask[a] != 0 {
                    if logits[a] > best_v {
                        best_v = logits[a];
                        best_a = a;
                    }
                }
            }
            return best_a as u8;
        }

        let probs = masked_softmax(&logits, mask, temperature);
        let r: f32 = rng.gen();
        let mut cdf = 0.0f32;
        let mut last_legal = 0u8;
        for a in 0..NUM_ACTIONS {
            if !any_legal || mask[a] != 0 {
                last_legal = a as u8;
                cdf += probs[a];
                if r < cdf {
                    return a as u8;
                }
            }
        }
        last_legal
    }

    /// Evaluate value distribution `(score_mean, score_stdev)` using Critic trunk (or shared trunk for v1).
    /// For v1 models without distributional head, returns `(v, 1.5)`.
    pub fn eval_value_dist(&self, obs: &[f32; OBS_DIM]) -> (f32, f32) {
        let x_norm = self.normalize_obs(obs);
        let trunk = self.critic.as_ref().unwrap_or(&self.actor);
        let h = self.hidden_dim;
        if h <= STACK_HIDDEN_CAP {
            let mut out = [0.0f32; STACK_HIDDEN_CAP];
            let mut buf_a = [0.0f32; STACK_HIDDEN_CAP];
            let mut buf_b = [0.0f32; STACK_HIDDEN_CAP];
            self.run_trunk_into(
                &x_norm,
                trunk,
                &mut out[..h],
                &mut buf_a[..h],
                &mut buf_b[..h],
            );
            self.eval_value_from_hidden(&out[..h])
        } else {
            let mut out = vec![0.0f32; h];
            let mut buf_a = vec![0.0f32; h];
            let mut buf_b = vec![0.0f32; h];
            self.run_trunk_into(&x_norm, trunk, &mut out, &mut buf_a, &mut buf_b);
            self.eval_value_from_hidden(&out)
        }
    }

    /// Evaluate raw unmasked logits + `(score_mean, score_stdev)`.
    pub fn eval_raw_full(&self, obs: &[f32; OBS_DIM]) -> ([f32; NUM_ACTIONS], f32, f32) {
        let x_norm = self.normalize_obs(obs);
        let h = self.hidden_dim;
        if h <= STACK_HIDDEN_CAP {
            let mut out = [0.0f32; STACK_HIDDEN_CAP];
            let mut buf_a = [0.0f32; STACK_HIDDEN_CAP];
            let mut buf_b = [0.0f32; STACK_HIDDEN_CAP];
            self.run_trunk_into(
                &x_norm,
                &self.actor,
                &mut out[..h],
                &mut buf_a[..h],
                &mut buf_b[..h],
            );
            let logits = self.eval_pi_from_hidden(&out[..h]);
            let (mean, stdev) = if let Some(ref critic) = self.critic {
                self.run_trunk_into(
                    &x_norm,
                    critic,
                    &mut out[..h],
                    &mut buf_a[..h],
                    &mut buf_b[..h],
                );
                self.eval_value_from_hidden(&out[..h])
            } else {
                self.eval_value_from_hidden(&out[..h])
            };
            (logits, mean, stdev)
        } else {
            let mut out = vec![0.0f32; h];
            let mut buf_a = vec![0.0f32; h];
            let mut buf_b = vec![0.0f32; h];
            self.run_trunk_into(&x_norm, &self.actor, &mut out, &mut buf_a, &mut buf_b);
            let logits = self.eval_pi_from_hidden(&out);
            let (mean, stdev) = if let Some(ref critic) = self.critic {
                self.run_trunk_into(&x_norm, critic, &mut out, &mut buf_a, &mut buf_b);
                self.eval_value_from_hidden(&out)
            } else {
                self.eval_value_from_hidden(&out)
            };
            (logits, mean, stdev)
        }
    }

    /// Evaluate masked policy probabilities + `(score_mean, score_stdev)`.
    pub fn eval_full(
        &self,
        obs: &[f32; OBS_DIM],
        mask: &[u8; NUM_ACTIONS],
    ) -> ([f32; NUM_ACTIONS], f32, f32) {
        let (logits, mean, stdev) = self.eval_raw_full(obs);
        (masked_softmax(&logits, mask, 1.0), mean, stdev)
    }
}

#[inline]
pub fn masked_softmax(
    logits: &[f32; NUM_ACTIONS],
    mask: &[u8; NUM_ACTIONS],
    temperature: f32,
) -> [f32; NUM_ACTIONS] {
    let any_legal = mask.iter().any(|&m| m != 0);
    let inv_t = if temperature > 0.0 { 1.0 / temperature } else { 1.0 };

    let mut max_l = f32::NEG_INFINITY;
    for a in 0..NUM_ACTIONS {
        if !any_legal || mask[a] != 0 {
            let v = logits[a] * inv_t;
            if v > max_l {
                max_l = v;
            }
        }
    }

    let mut probs = [0.0f32; NUM_ACTIONS];
    let mut sum = 0.0f32;
    for a in 0..NUM_ACTIONS {
        if !any_legal || mask[a] != 0 {
            let e = ((logits[a] * inv_t) - max_l).clamp(-80.0, 0.0).exp();
            probs[a] = e;
            sum += e;
        }
    }

    if sum > 1e-12 {
        let inv_s = 1.0 / sum;
        for p in &mut probs {
            *p *= inv_s;
        }
    } else {
        let mut cnt = 0usize;
        for a in 0..NUM_ACTIONS {
            if !any_legal || mask[a] != 0 {
                cnt += 1;
            }
        }
        let u = 1.0 / (cnt.max(1) as f32);
        for a in 0..NUM_ACTIONS {
            if !any_legal || mask[a] != 0 {
                probs[a] = u;
            }
        }
    }
    probs
}

#[inline]
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len();
    let inv_n = 1.0f32 / (n as f32);
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum * inv_n;

    let mut var_sum = 0.0f32;
    for &v in x {
        let d = v - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0f32 / (var_sum * inv_n + LAYER_NORM_EPS).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

#[inline]
fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let neg = (-*v).clamp(-80.0, 80.0);
        *v = *v / (1.0f32 + neg.exp());
    }
}

#[inline]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.clamp(-80.0, 20.0).exp().ln_1p()
    }
}

#[inline]
fn detect_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn matvec_scalar(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], accumulate: bool) {
    let in_dim = x.len();
    let out_dim = b.len();
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut j = 0usize;
        while j + 4 <= in_dim {
            s0 += row[j] * x[j];
            s1 += row[j + 1] * x[j + 1];
            s2 += row[j + 2] * x[j + 2];
            s3 += row[j + 3] * x[j + 3];
            j += 4;
        }
        let mut acc = (s0 + s1) + (s2 + s3);
        while j < in_dim {
            acc += row[j] * x[j];
            j += 1;
        }
        let val = acc + b[r];
        if accumulate {
            out[r] += val;
        } else {
            out[r] = val;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_avx2_fma(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], accumulate: bool) {
    use std::arch::x86_64::*;

    let in_dim = x.len();
    let out_dim = b.len();
    let xp = x.as_ptr();
    let wp = w.as_ptr();

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    let mut r = 0usize;
    // Process 4 output rows simultaneously, reusing each loaded x vector 4x!
    while r + 4 <= out_dim {
        let r0 = wp.add(r * in_dim);
        let r1 = wp.add((r + 1) * in_dim);
        let r2 = wp.add((r + 2) * in_dim);
        let r3 = wp.add((r + 3) * in_dim);

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut j = 0usize;
        while j + 8 <= in_dim {
            let xv = _mm256_loadu_ps(xp.add(j));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(j)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(j)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(j)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(j)), xv, a3);
            j += 8;
        }

        let mut s0 = hsum256(a0);
        let mut s1 = hsum256(a1);
        let mut s2 = hsum256(a2);
        let mut s3 = hsum256(a3);

        while j < in_dim {
            let xv = *xp.add(j);
            s0 += *r0.add(j) * xv;
            s1 += *r1.add(j) * xv;
            s2 += *r2.add(j) * xv;
            s3 += *r3.add(j) * xv;
            j += 1;
        }

        if accumulate {
            *out.get_unchecked_mut(r) += s0 + *b.get_unchecked(r);
            *out.get_unchecked_mut(r + 1) += s1 + *b.get_unchecked(r + 1);
            *out.get_unchecked_mut(r + 2) += s2 + *b.get_unchecked(r + 2);
            *out.get_unchecked_mut(r + 3) += s3 + *b.get_unchecked(r + 3);
        } else {
            *out.get_unchecked_mut(r) = s0 + *b.get_unchecked(r);
            *out.get_unchecked_mut(r + 1) = s1 + *b.get_unchecked(r + 1);
            *out.get_unchecked_mut(r + 2) = s2 + *b.get_unchecked(r + 2);
            *out.get_unchecked_mut(r + 3) = s3 + *b.get_unchecked(r + 3);
        }
        r += 4;
    }

    while r < out_dim {
        let rr = wp.add(r * in_dim);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 16 <= in_dim {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rr.add(j)),
                _mm256_loadu_ps(xp.add(j)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rr.add(j + 8)),
                _mm256_loadu_ps(xp.add(j + 8)),
                acc1,
            );
            j += 16;
        }
        while j + 8 <= in_dim {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rr.add(j)),
                _mm256_loadu_ps(xp.add(j)),
                acc0,
            );
            j += 8;
        }
        let mut s = hsum256(_mm256_add_ps(acc0, acc1));
        while j < in_dim {
            s += *rr.add(j) * *xp.add(j);
            j += 1;
        }
        if accumulate {
            *out.get_unchecked_mut(r) += s + *b.get_unchecked(r);
        } else {
            *out.get_unchecked_mut(r) = s + *b.get_unchecked(r);
        }
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::GmEnv;
    use crate::mechanics::CareerPreset;
    use crate::obs::write_obs;
    use rand::SeedableRng;

    fn build_synthetic_gmev(version: u32, hidden_dim: usize, num_blocks: usize, flags: u32) -> Vec<u8> {
        let mut raw = Vec::new();
        raw.extend_from_slice(GMEV_MAGIC);
        raw.extend_from_slice(&version.to_le_bytes());
        raw.extend_from_slice(&(OBS_DIM as u32).to_le_bytes());
        raw.extend_from_slice(&(NUM_ACTIONS as u32).to_le_bytes());
        raw.extend_from_slice(&(hidden_dim as u32).to_le_bytes());
        raw.extend_from_slice(&(num_blocks as u32).to_le_bytes());
        raw.extend_from_slice(&flags.to_le_bytes());

        let mut push_f = |v: f32| raw.extend_from_slice(&v.to_le_bytes());
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(123456);

        // obs_mean, obs_std
        for _ in 0..OBS_DIM {
            push_f(rng.gen_range(-0.5..0.5));
        }
        for _ in 0..OBS_DIM {
            push_f(rng.gen_range(0.2..2.0));
        }

        let push_trunk = |buf: &mut Vec<u8>, r: &mut Xoshiro256PlusPlus| {
            let h = hidden_dim;
            let scale = 1.0 / (OBS_DIM as f32).sqrt();
            for _ in 0..(h * OBS_DIM) {
                buf.extend_from_slice(&(r.gen_range(-scale..scale)).to_le_bytes());
            }
            for _ in 0..h {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
            for _ in 0..h {
                buf.extend_from_slice(&1.0f32.to_le_bytes());
            }
            for _ in 0..h {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
            let hscale = 1.0 / (h as f32).sqrt();
            for _ in 0..num_blocks {
                for _ in 0..h {
                    buf.extend_from_slice(&1.0f32.to_le_bytes());
                }
                for _ in 0..h {
                    buf.extend_from_slice(&0.0f32.to_le_bytes());
                }
                for _ in 0..(h * h) {
                    buf.extend_from_slice(&(r.gen_range(-hscale..hscale)).to_le_bytes());
                }
                for _ in 0..h {
                    buf.extend_from_slice(&0.0f32.to_le_bytes());
                }
                for _ in 0..(h * h) {
                    buf.extend_from_slice(&(r.gen_range(-hscale..hscale)).to_le_bytes());
                }
                for _ in 0..h {
                    buf.extend_from_slice(&0.0f32.to_le_bytes());
                }
            }
            for _ in 0..h {
                buf.extend_from_slice(&1.0f32.to_le_bytes());
            }
            for _ in 0..h {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
        };

        push_trunk(&mut raw, &mut rng);
        // pi_w, pi_b
        for _ in 0..(NUM_ACTIONS * hidden_dim) {
            raw.extend_from_slice(&rng.gen_range(-0.1f32..0.1f32).to_le_bytes());
        }
        for _ in 0..NUM_ACTIONS {
            raw.extend_from_slice(&rng.gen_range(-0.2f32..0.2f32).to_le_bytes());
        }
        if version == 2 {
            push_trunk(&mut raw, &mut rng);
        }
        let v_out = if (flags & GMEV_FLAG_DIST_VALUE) != 0 { 2 } else { 1 };
        for _ in 0..(v_out * hidden_dim) {
            raw.extend_from_slice(&rng.gen_range(-0.1f32..0.1f32).to_le_bytes());
        }
        for i in 0..v_out {
            let b = if i == 1 { 1.85f32 } else { 15.0f32 };
            raw.extend_from_slice(&b.to_le_bytes());
        }
        raw
    }

    #[test]
    fn test_gmev_v2_distributional_and_simd_parity() {
        let raw = build_synthetic_gmev(2, 128, 2, GMEV_FLAG_DIST_VALUE);
        let mut net_simd = GmevNet::from_bytes(&raw).expect("parse v2");
        assert_eq!(net_simd.version, 2);
        assert!(net_simd.distributional_value);
        assert!(net_simd.critic.is_some());

        let mut net_scalar = net_simd.clone();
        net_scalar.use_avx2_fma = false;

        let env = GmEnv::new_with_preset(7, false, CareerPreset::SatonoDiamondCm24);
        let mask = env.action_mask();
        let mut obs = [0.0f32; OBS_DIM];
        write_obs(&env, &mask, &mut obs);

        let (l_simd, m_simd, s_simd) = net_simd.eval_raw_full(&obs);
        let (l_scal, m_scal, s_scal) = net_scalar.eval_raw_full(&obs);

        for a in 0..NUM_ACTIONS {
            assert!(
                (l_simd[a] - l_scal[a]).abs() < 1e-5,
                "SIMD vs scalar logit diff at {}: {} vs {}",
                a,
                l_simd[a],
                l_scal[a]
            );
        }
        assert!((m_simd - m_scal).abs() < 1e-5);
        assert!((s_simd - s_scal).abs() < 1e-5);
        assert!((VAL_STD_MIN..=VAL_STD_MAX).contains(&s_simd));

        // Verify eval_policy & eval_value_dist match eval_full
        let probs = net_simd.eval_policy(&obs, &mask);
        let (vm, vs) = net_simd.eval_value_dist(&obs);
        let (probs_f, vm_f, vs_f) = net_simd.eval_full(&obs, &mask);
        for a in 0..NUM_ACTIONS {
            assert!((probs[a] - probs_f[a]).abs() < 1e-6);
            if mask[a] == 0 {
                assert_eq!(probs[a], 0.0);
            }
        }
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((vm - vm_f).abs() < 1e-6);
        assert!((vs - vs_f).abs() < 1e-6);

        // Make sure net_simd works when forced to non-AVX2 as well
        net_simd.use_avx2_fma = false;
        let (vm2, vs2) = net_simd.eval_value_dist(&obs);
        assert!((vm2 - vm_f).abs() < 1e-5);
        assert!((vs2 - vs_f).abs() < 1e-5);
    }

    #[test]
    fn test_load_v19_satono_cm24_weights_and_infer() {
        let path = r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v19\satono_cm24\gm_ev_weights.bin";
        let net = GmevNet::load(path).expect("Failed to load v19 satono_cm24 gm_ev_weights.bin");
        assert_eq!(net.version, 1);
        assert_eq!(net.obs_dim, OBS_DIM);
        assert_eq!(net.num_actions, NUM_ACTIONS);
        assert!(!net.distributional_value);

        let env = GmEnv::new_with_preset(42, false, CareerPreset::SatonoDiamondCm24);
        let mask = env.action_mask();
        let mut obs = [0.0f32; OBS_DIM];
        write_obs(&env, &mask, &mut obs);

        let (probs, v_mean, v_std) = net.eval_full(&obs, &mask);
        let sum_p: f32 = probs.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-5, "probs sum = {}", sum_p);
        for a in 0..NUM_ACTIONS {
            assert!(probs[a].is_finite() && probs[a] >= 0.0);
            if mask[a] == 0 {
                assert_eq!(probs[a], 0.0);
            }
        }
        assert!(v_mean.is_finite(), "non-finite v_mean: {}", v_mean);
        assert_eq!(v_std, V1_DEFAULT_STDEV);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
        let act_greedy = net.select_action(&obs, &mask, &mut rng, 0.0);
        assert_eq!(mask[act_greedy as usize], 1);
        let act_sample = net.select_action(&obs, &mask, &mut rng, 0.8);
        assert_eq!(mask[act_sample as usize], 1);

        // Bit-for-bit (< 1e-5) parity check against export_weights.py forward_gmev_numpy_full
        // on deterministic probe obs[i] = sin(i * 0.1)
        let mut probe = [0.0f32; OBS_DIM];
        for i in 0..OBS_DIM {
            probe[i] = ((i as f32) * 0.1).sin();
        }
        let (r_logits, r_val, r_std) = net.eval_raw_full(&probe);
        let ref_logits: [f32; NUM_ACTIONS] = [
            2.3533506, -5.6554656, -10.0729036, -3.9392524, -0.1282379, -3.1085875,
            -1.8191751, -8.1524954, 0.3007659, 10.3502502, 4.4062319,
        ];
        let ref_val: f32 = 28.4202843;
        let mut max_logit_diff = 0.0f32;
        for a in 0..NUM_ACTIONS {
            let d = (r_logits[a] - ref_logits[a]).abs();
            if d > max_logit_diff {
                max_logit_diff = d;
            }
            assert!(
                d < 1e-5,
                "Rust vs NumPy logit mismatch at {}: rust={} ref={} diff={:.3e}",
                a,
                r_logits[a],
                ref_logits[a],
                d
            );
        }
        let val_diff = (r_val - ref_val).abs();
        assert!(
            val_diff < 1e-5,
            "Rust vs NumPy value mismatch: rust={} ref={} diff={:.3e}",
            r_val,
            ref_val,
            val_diff
        );
        assert_eq!(r_std, V1_DEFAULT_STDEV);
        println!(
            "[GMEV Rust vs NumPy Parity] max_logit_diff={:.3e} val_diff={:.3e} (< 1e-5 PASS)",
            max_logit_diff, val_diff
        );
    }
}
