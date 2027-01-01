//! Trained Grand Masters RL Neural EV Engine (`GMEV` v1/v2, ~0.15 ms pure-Rust inference).
//!
//! Loads exported `GMEV` v1 (shared trunk, scalar value) and `GMEV` v2 (`UmaAi`-compatible
//! separate Actor & Critic trunks + distributional `(v_mean, v_std)` value head) binary
//! weights (`trackside-gm-generalist.bin` / `trackside-gm-satono.bin`), extracts the exact
//! 240-float observation vector (v15 exact 14-node slate crystal bonuses, command shard stat
//! icons, left-child slot parity / color counts, and live `!` hint icons) and 11-action legal
//! mask from live state with ranked action probabilities & projected terminal value `V(s)`
//! for both instant Autoplay execution and rich AGY Coach context.

#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use serde_json::{json, Value as J};

use crate::sweepy::gemini::{
    self, is_summer_turn, mandatory_goal_race_on_turn,
};
use crate::sweepy::local_ev::{self, best_running_style, EvCandidate, LocalDecision};
use crate::sweepy::{config_path, find_command_row, j_i64, scheduled_race_for_turn, SweepyConfig};

pub const GMEV_MAGIC: &[u8; 4] = b"GMEV";
pub const GMEV_VERSION: u32 = 1;
pub const GMEV_VERSION_V2: u32 = 2;
pub const GMEV_FLAG_DIST_VALUE: u32 = 1;
pub const GMEV_HEADER_BYTES: usize = 28;
pub const OBS_DIM: usize = 240;
pub const NUM_ACTIONS: usize = 11;
pub const LAYER_NORM_EPS: f32 = 1e-5;
pub const OBS_STD_MIN: f32 = 1e-5;
pub const OBS_CLIP: f32 = 10.0;
pub const VAL_STD_MIN: f32 = 0.10;
pub const VAL_STD_MAX: f32 = 12.0;
pub const DEFAULT_V1_V_STD: f32 = 1.5;

const STACK_HIDDEN_MAX: usize = 512;
const ANCESTORS_SUPPORT_CARD_ID: i64 = 30137;
const ANCESTORS_PASSION_EFFECT_ID: i64 = 102;
const RED_ANCHOR_TURNS: [i64; 3] = [48, 72, 78];

pub const ACTION_NAMES: [&str; NUM_ACTIONS] = [
    "train_speed",
    "train_stamina",
    "train_power",
    "train_guts",
    "train_wit",
    "rest",
    "outing_pal",
    "outing_solo",
    "infirmary",
    "race",
    "wisdom",
];

// ── Pure-Rust GMEV v1 / v2 Model ─────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankedAction {
    pub action: usize,
    pub name: &'static str,
    pub prob: f32,
    pub logit: f32,
}

#[derive(Debug, Clone)]
pub struct GmevOutput {
    pub logits: [f32; NUM_ACTIONS],
    pub probs: [f32; NUM_ACTIONS],
    pub value: f32,
    pub v_std: f32,
    pub best_action: usize,
    pub top_k: Vec<RankedAction>,
}

/// Alias for `GmevOutput` exposing `(value, v_std)` for search / caller ergonomics.
pub type NnEvalResult = GmevOutput;

#[derive(Debug, Clone)]
struct ResBlock {
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct TrunkWeights {
    in_w: Vec<f32>,
    in_b: Vec<f32>,
    in_ln_w: Vec<f32>,
    in_ln_b: Vec<f32>,
    blocks: Vec<ResBlock>,
    out_ln_w: Vec<f32>,
    out_ln_b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GmevModel {
    pub version: u32,
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub flags: u32,
    obs_mean: [f32; OBS_DIM],
    obs_std: [f32; OBS_DIM],
    actor: TrunkWeights,
    pi_w: Vec<f32>,
    pi_b: [f32; NUM_ACTIONS],
    critic: Option<TrunkWeights>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.data.len() {
            return Err(format!("GMEV truncated at offset {}", self.pos));
        }
        let val = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(val)
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count.checked_mul(4).ok_or_else(|| "GMEV size overflow".to_string())?;
        if self.pos + byte_len > self.data.len() {
            return Err(format!("GMEV truncated reading {count} floats at {}", self.pos));
        }
        let slice = &self.data[self.pos..self.pos + byte_len];
        let mut out = Vec::with_capacity(count);
        for chunk in slice.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(format!("GMEV non-finite float ({v})"));
            }
            out.push(v);
        }
        self.pos += byte_len;
        Ok(out)
    }

    fn read_f32_array<const N: usize>(&mut self) -> Result<[f32; N], String> {
        let v = self.read_f32_vec(N)?;
        let mut arr = [0.0f32; N];
        arr.copy_from_slice(&v);
        Ok(arr)
    }
}

fn read_trunk(
    r: &mut ByteReader<'_>,
    hidden_dim: usize,
    num_blocks: usize,
) -> Result<TrunkWeights, String> {
    let in_w = r.read_f32_vec(hidden_dim * OBS_DIM)?;
    let in_b = r.read_f32_vec(hidden_dim)?;
    let in_ln_w = r.read_f32_vec(hidden_dim)?;
    let in_ln_b = r.read_f32_vec(hidden_dim)?;

    let mut blocks = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        blocks.push(ResBlock {
            ln_w: r.read_f32_vec(hidden_dim)?,
            ln_b: r.read_f32_vec(hidden_dim)?,
            fc1_w: r.read_f32_vec(hidden_dim * hidden_dim)?,
            fc1_b: r.read_f32_vec(hidden_dim)?,
            fc2_w: r.read_f32_vec(hidden_dim * hidden_dim)?,
            fc2_b: r.read_f32_vec(hidden_dim)?,
        });
    }

    let out_ln_w = r.read_f32_vec(hidden_dim)?;
    let out_ln_b = r.read_f32_vec(hidden_dim)?;
    Ok(TrunkWeights {
        in_w,
        in_b,
        in_ln_w,
        in_ln_b,
        blocks,
        out_ln_w,
        out_ln_b,
    })
}

fn run_trunk(
    tr: &TrunkWeights,
    x_norm: &[f32; OBS_DIM],
    x: &mut [f32],
    t1: &mut [f32],
    t2: &mut [f32],
) {
    let h = x.len();
    linear_forward(&tr.in_w, &tr.in_b, x_norm, t1);
    layer_norm(t1, &tr.in_ln_w, &tr.in_ln_b, x);
    silu_inplace(x);

    for blk in &tr.blocks {
        layer_norm(x, &blk.ln_w, &blk.ln_b, t1);
        linear_forward(&blk.fc1_w, &blk.fc1_b, t1, t2);
        silu_inplace(t2);
        linear_forward(&blk.fc2_w, &blk.fc2_b, t2, t1);
        for i in 0..h {
            x[i] += t1[i];
        }
    }

    layer_norm(x, &tr.out_ln_w, &tr.out_ln_b, t1);
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.clamp(-80.0, 20.0).exp().ln_1p()
    }
}

impl GmevModel {
    #[inline]
    pub fn distributional_value(&self) -> bool {
        (self.flags & GMEV_FLAG_DIST_VALUE) != 0
    }

    fn trunk_float_count(hidden_dim: usize, num_blocks: usize) -> Result<usize, String> {
        let h = hidden_dim;
        let in_floats = h
            .checked_mul(OBS_DIM)
            .and_then(|v| v.checked_add(3usize.checked_mul(h)?))
            .ok_or("overflow")?;
        let blk_each = h
            .checked_mul(h)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(4usize.checked_mul(h)?))
            .ok_or("overflow")?;
        let blocks_floats = blk_each.checked_mul(num_blocks).ok_or("overflow")?;
        let out_ln_floats = 2usize.checked_mul(h).ok_or("overflow")?;
        in_floats
            .checked_add(blocks_floats)
            .and_then(|v| v.checked_add(out_ln_floats))
            .ok_or_else(|| "overflow".to_string())
    }

    pub fn expected_byte_len(
        hidden_dim: usize,
        num_blocks: usize,
        version: u32,
        flags: u32,
    ) -> Result<usize, String> {
        let h = hidden_dim;
        let obs_floats = 2usize.checked_mul(OBS_DIM).ok_or("overflow")?;
        let trunk_floats = Self::trunk_float_count(h, num_blocks)?;
        let pi_floats = NUM_ACTIONS
            .checked_mul(h)
            .and_then(|v| v.checked_add(NUM_ACTIONS))
            .ok_or("overflow")?;
        let critic_floats = if version == GMEV_VERSION_V2 { trunk_floats } else { 0 };
        let v_out: usize = if (flags & GMEV_FLAG_DIST_VALUE) != 0 { 2 } else { 1 };
        let v_floats = v_out
            .checked_mul(h)
            .and_then(|v| v.checked_add(v_out))
            .ok_or("overflow")?;
        let total_floats = obs_floats
            .checked_add(trunk_floats)
            .and_then(|v| v.checked_add(pi_floats))
            .and_then(|v| v.checked_add(critic_floats))
            .and_then(|v| v.checked_add(v_floats))
            .ok_or("overflow")?;
        total_floats
            .checked_mul(4)
            .and_then(|v| v.checked_add(GMEV_HEADER_BYTES))
            .ok_or_else(|| "overflow".to_string())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < GMEV_HEADER_BYTES {
            return Err(format!("GMEV too short: {} bytes", bytes.len()));
        }
        if &bytes[0..4] != GMEV_MAGIC {
            return Err("GMEV invalid magic".into());
        }
        let mut r = ByteReader::new(bytes);
        r.pos = 4;
        let version = r.read_u32()?;
        if version != GMEV_VERSION && version != GMEV_VERSION_V2 {
            return Err(format!("GMEV unsupported version {version} (expected 1 or 2)"));
        }
        let obs_dim = r.read_u32()? as usize;
        if obs_dim != OBS_DIM {
            return Err(format!("GMEV obs_dim {obs_dim} != {OBS_DIM}"));
        }
        let num_actions = r.read_u32()? as usize;
        if num_actions != NUM_ACTIONS {
            return Err(format!("GMEV num_actions {num_actions} != {NUM_ACTIONS}"));
        }
        let hidden_dim = r.read_u32()? as usize;
        if hidden_dim == 0 || hidden_dim > 4096 {
            return Err(format!("GMEV invalid hidden_dim {hidden_dim}"));
        }
        let num_blocks = r.read_u32()? as usize;
        if num_blocks > 32 {
            return Err(format!("GMEV invalid num_blocks {num_blocks}"));
        }
        let flags = r.read_u32()?;
        if (flags & !GMEV_FLAG_DIST_VALUE) != 0 {
            return Err(format!("GMEV unsupported flags {flags}"));
        }
        let expected = Self::expected_byte_len(hidden_dim, num_blocks, version, flags)?;
        if bytes.len() != expected {
            return Err(format!("GMEV byte len {} != expected {expected}", bytes.len()));
        }

        let obs_mean = r.read_f32_array::<OBS_DIM>()?;
        let mut obs_std = r.read_f32_array::<OBS_DIM>()?;
        for s in &mut obs_std {
            if *s < OBS_STD_MIN {
                *s = OBS_STD_MIN;
            }
        }
        let actor = read_trunk(&mut r, hidden_dim, num_blocks)?;
        let pi_w = r.read_f32_vec(NUM_ACTIONS * hidden_dim)?;
        let pi_b = r.read_f32_array::<NUM_ACTIONS>()?;
        let critic = if version == GMEV_VERSION_V2 {
            Some(read_trunk(&mut r, hidden_dim, num_blocks)?)
        } else {
            None
        };
        let v_out = if (flags & GMEV_FLAG_DIST_VALUE) != 0 { 2 } else { 1 };
        let v_w = r.read_f32_vec(v_out * hidden_dim)?;
        let v_b = r.read_f32_vec(v_out)?;

        Ok(Self {
            version,
            hidden_dim,
            num_blocks,
            flags,
            obs_mean,
            obs_std,
            actor,
            pi_w,
            pi_b,
            critic,
            v_w,
            v_b,
        })
    }

    pub fn load_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    #[inline]
    fn eval_value_head(&self, h_v: &[f32]) -> (f32, f32) {
        let h = self.hidden_dim;
        let v_mean = dot_product(&self.v_w[..h], h_v) + self.v_b[0];
        let v_std = if self.distributional_value() {
            let raw_std = dot_product(&self.v_w[h..2 * h], h_v) + self.v_b[1];
            (softplus(raw_std) + VAL_STD_MIN).clamp(VAL_STD_MIN, VAL_STD_MAX)
        } else {
            DEFAULT_V1_V_STD
        };
        (v_mean, v_std)
    }

    pub fn forward(&self, obs: &[f32; OBS_DIM], mask: &[bool; NUM_ACTIONS]) -> GmevOutput {
        let mut x_norm = [0.0f32; OBS_DIM];
        for i in 0..OBS_DIM {
            let v = (obs[i] - self.obs_mean[i]) / self.obs_std[i];
            x_norm[i] = v.clamp(-OBS_CLIP, OBS_CLIP);
        }
        let h = self.hidden_dim;
        if h <= STACK_HIDDEN_MAX {
            let mut x_buf = [0.0f32; STACK_HIDDEN_MAX];
            let mut t1_buf = [0.0f32; STACK_HIDDEN_MAX];
            let mut t2_buf = [0.0f32; STACK_HIDDEN_MAX];
            self.forward_with_scratch(&x_norm, mask, &mut x_buf[..h], &mut t1_buf[..h], &mut t2_buf[..h])
        } else {
            let mut x_buf = vec![0.0f32; h];
            let mut t1_buf = vec![0.0f32; h];
            let mut t2_buf = vec![0.0f32; h];
            self.forward_with_scratch(&x_norm, mask, &mut x_buf, &mut t1_buf, &mut t2_buf)
        }
    }

    fn forward_with_scratch(
        &self,
        x_norm: &[f32; OBS_DIM],
        mask: &[bool; NUM_ACTIONS],
        x: &mut [f32],
        t1: &mut [f32],
        t2: &mut [f32],
    ) -> GmevOutput {
        run_trunk(&self.actor, x_norm, x, t1, t2);
        let mut logits = [0.0f32; NUM_ACTIONS];
        linear_forward(&self.pi_w, &self.pi_b, t1, &mut logits);

        if let Some(ref critic) = self.critic {
            run_trunk(critic, x_norm, x, t1, t2);
        }
        let (value, v_std) = self.eval_value_head(t1);
        let (probs, best_action, top_k) = masked_softmax_and_rank(&logits, mask);
        GmevOutput {
            logits,
            probs,
            value,
            v_std,
            best_action,
            top_k,
        }
    }
}

#[inline(always)]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let ra = ca.remainder();
    let rb = cb.remainder();
    let mut acc = [0.0f32; 8];
    for (va, vb) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += va[k] * vb[k];
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn linear_forward(w: &[f32], bias: &[f32], inp: &[f32], out: &mut [f32]) {
    let in_dim = inp.len();
    let out_dim = out.len();
    let x_chunks = inp.chunks_exact(8);
    let x_rem = x_chunks.remainder();
    let rem_start = x_chunks.len() * 8;

    let mut r = 0usize;
    while r + 4 <= out_dim {
        let base = r * in_dim;
        let row0 = &w[base..base + in_dim];
        let row1 = &w[base + in_dim..base + 2 * in_dim];
        let row2 = &w[base + 2 * in_dim..base + 3 * in_dim];
        let row3 = &w[base + 3 * in_dim..base + 4 * in_dim];

        let mut a0 = [0.0f32; 8];
        let mut a1 = [0.0f32; 8];
        let mut a2 = [0.0f32; 8];
        let mut a3 = [0.0f32; 8];

        for ((((xv, v0), v1), v2), v3) in inp[..rem_start]
            .chunks_exact(8)
            .zip(row0[..rem_start].chunks_exact(8))
            .zip(row1[..rem_start].chunks_exact(8))
            .zip(row2[..rem_start].chunks_exact(8))
            .zip(row3[..rem_start].chunks_exact(8))
        {
            for k in 0..8 {
                let x = xv[k];
                a0[k] += v0[k] * x;
                a1[k] += v1[k] * x;
                a2[k] += v2[k] * x;
                a3[k] += v3[k] * x;
            }
        }
        let red = |a: [f32; 8]| ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        let mut s0 = red(a0);
        let mut s1 = red(a1);
        let mut s2 = red(a2);
        let mut s3 = red(a3);
        for (i, &x) in x_rem.iter().enumerate() {
            let idx = rem_start + i;
            s0 += row0[idx] * x;
            s1 += row1[idx] * x;
            s2 += row2[idx] * x;
            s3 += row3[idx] * x;
        }
        out[r] = s0 + bias[r];
        out[r + 1] = s1 + bias[r + 1];
        out[r + 2] = s2 + bias[r + 2];
        out[r + 3] = s3 + bias[r + 3];
        r += 4;
    }
    while r < out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        out[r] = dot_product(row, inp) + bias[r];
        r += 1;
    }
}

#[inline]
fn layer_norm(inp: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
    let inv_n = 1.0f32 / (inp.len() as f32);
    let mut sum = 0.0f32;
    for &v in inp {
        sum += v;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f32;
    for &v in inp {
        let d = v - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0f32 / (var_sum * inv_n + LAYER_NORM_EPS).sqrt();
    for i in 0..inp.len() {
        out[i] = (inp[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

#[inline]
fn silu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        let x = *v;
        *v = x / (1.0f32 + (-x).exp());
    }
}

fn masked_softmax_and_rank(
    logits: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
) -> ([f32; NUM_ACTIONS], usize, Vec<RankedAction>) {
    let any_legal = mask.iter().any(|&m| m);
    let eff_mask = if any_legal { *mask } else { [true; NUM_ACTIONS] };

    let mut max_logit = f32::NEG_INFINITY;
    for a in 0..NUM_ACTIONS {
        if eff_mask[a] && logits[a] > max_logit {
            max_logit = logits[a];
        }
    }
    let mut probs = [0.0f32; NUM_ACTIONS];
    let mut exp_sum = 0.0f32;
    for a in 0..NUM_ACTIONS {
        if eff_mask[a] {
            let e = (logits[a] - max_logit).exp();
            probs[a] = e;
            exp_sum += e;
        }
    }
    if exp_sum > 0.0 && exp_sum.is_finite() {
        let inv = 1.0f32 / exp_sum;
        for a in 0..NUM_ACTIONS {
            if eff_mask[a] {
                probs[a] *= inv;
            }
        }
    } else {
        let cnt = eff_mask.iter().filter(|&&m| m).count().max(1) as f32;
        for a in 0..NUM_ACTIONS {
            if eff_mask[a] {
                probs[a] = 1.0 / cnt;
            }
        }
    }

    let mut top_k = Vec::with_capacity(NUM_ACTIONS);
    for a in 0..NUM_ACTIONS {
        if eff_mask[a] {
            top_k.push(RankedAction {
                action: a,
                name: ACTION_NAMES[a],
                prob: probs[a],
                logit: logits[a],
            });
        }
    }
    top_k.sort_by(|a, b| {
        b.prob
            .partial_cmp(&a.prob)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.logit.partial_cmp(&a.logit).unwrap_or(Ordering::Equal))
            .then_with(|| a.action.cmp(&b.action))
    });
    let best = top_k.first().map(|r| r.action).unwrap_or(0);
    (probs, best, top_k)
}

// ── Dynamic Weight Loader & Cache ────────────────────────────────────────────

struct CachedModelEntry {
    path: PathBuf,
    mtime: Option<SystemTime>,
    model: Arc<GmevModel>,
}

fn model_cache() -> &'static Mutex<HashMap<String, CachedModelEntry>> {
    static CACHE: OnceLock<Mutex<HashMap<String, CachedModelEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn candidate_weight_paths(key: &str) -> Vec<PathBuf> {
    let base_dir = config_path().parent().map(|p| p.to_path_buf()).unwrap_or_default();
    match key {
        "satono_cm24" => vec![
            base_dir.join("trackside-gm-satono.bin"),
            PathBuf::from(r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v20\satono_cm24\gm_ev_weights.bin"),
            PathBuf::from(r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v19\satono_cm24\gm_ev_weights.bin"),
        ],
        _ => vec![
            base_dir.join("trackside-gm-generalist.bin"),
            PathBuf::from(r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v20\generalist\gm_ev_weights.bin"),
            PathBuf::from(r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v19\generalist\gm_ev_weights.bin"),
        ],
    }
}

pub fn reload_models() {
    if let Ok(mut map) = model_cache().lock() {
        map.clear();
    }
    crate::sweepy::gm_search::reload_nets();
}

fn load_cached_model(key: &str) -> Option<Arc<GmevModel>> {
    for path in candidate_weight_paths(key) {
        if !path.is_file() {
            continue;
        }
        let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
        if let Ok(map) = model_cache().lock() {
            if let Some(entry) = map.get(key) {
                if entry.path == path && entry.mtime == mtime {
                    return Some(Arc::clone(&entry.model));
                }
            }
        }
        match GmevModel::load_file(&path) {
            Ok(m) => {
                crate::tools::log(&format!(
                    "[sweepy-nn] Loaded '{key}' from {} (GMEV v{}, H={}, B={}, dist={})",
                    path.display(),
                    m.version,
                    m.hidden_dim,
                    m.num_blocks,
                    m.distributional_value()
                ));
                let arc = Arc::new(m);
                if let Ok(mut map) = model_cache().lock() {
                    map.insert(
                        key.to_string(),
                        CachedModelEntry {
                            path,
                            mtime,
                            model: Arc::clone(&arc),
                        },
                    );
                }
                return Some(arc);
            }
            Err(e) => {
                crate::tools::log(&format!(
                    "[sweepy-nn] Failed loading '{}': {e}",
                    path.display()
                ));
            }
        }
    }
    None
}

pub fn resolve_profile_key(profile: &str, card_id: i64, mode_parent: bool) -> &'static str {
    match profile {
        "satono_cm24" => "satono_cm24",
        "generalist" => "generalist",
        _ => {
            if !mode_parent && matches!(card_id, 106701 | 106702) {
                "satono_cm24"
            } else {
                "generalist"
            }
        }
    }
}

pub fn status_summary(profile: &str, card_id: i64, mode_parent: bool) -> (bool, String) {
    let want = resolve_profile_key(profile, card_id, mode_parent);
    if let Some(m) = load_cached_model(want) {
        let lbl = if want == "satono_cm24" {
            "Satono CM24 Specialist"
        } else {
            "Generalist (Ace+Parent)"
        };
        return (
            true,
            format!(
                "Trained NN active: {lbl} (v{}, H={}, {}B, ~0.15ms)",
                m.version, m.hidden_dim, m.num_blocks
            ),
        );
    }
    let fallback = if want == "satono_cm24" { "generalist" } else { "satono_cm24" };
    if let Some(m) = load_cached_model(fallback) {
        return (
            true,
            format!(
                "Trained NN active (fallback: {fallback}, v{}, H={}, {}B)",
                m.version, m.hidden_dim, m.num_blocks
            ),
        );
    }
    (
        false,
        "Trained NN weights missing (place trackside-gm-generalist.bin next to DLL; falling back to Local EV)".into(),
    )
}

// ── Live Feature Extractor (`OBS_DIM = 168`, `NUM_ACTIONS = 11`) ─────────────

pub(crate) fn j_i64_opt(v: Option<&J>) -> Option<i64> {
    v.and_then(|x| {
        x.as_i64()
            .or_else(|| x.as_u64().map(|u| u as i64))
            .or_else(|| x.as_f64().map(|f| f as i64))
            .or_else(|| x.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
    })
}

fn j_f32_opt(v: Option<&J>) -> Option<f32> {
    v.and_then(|x| {
        x.as_f64()
            .map(|f| f as f32)
            .or_else(|| x.as_i64().map(|i| i as f32))
            .or_else(|| x.as_u64().map(|u| u as f32))
            .or_else(|| x.as_str().and_then(|s| s.trim().parse::<f32>().ok()))
    })
}

fn turns_until_summer(turn: i64) -> i64 {
    if turn < 37 {
        37 - turn
    } else if turn <= 40 {
        0
    } else if turn < 61 {
        61 - turn
    } else {
        0
    }
}

fn turns_until_red_anchor(turn: i64) -> i64 {
    for anchor in RED_ANCHOR_TURNS {
        if turn <= anchor {
            return anchor - turn;
        }
    }
    0
}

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

#[derive(Debug, Clone, Copy, Default)]
struct Shard {
    color_idx: usize,
    stat_idx: Option<usize>, // 0=Spd, 1=Sta, 2=Pow, 3=Gut, 4=Wit, 5=SP
    double: bool,
}

#[derive(Debug, Default)]
struct GmPyramidObs {
    levels: [i64; 3],
    active_goddess: Option<usize>,
    ready_burst: Option<usize>,
    bottom_count: usize,
    slot1: Option<usize>,
    slot5: Option<usize>,
    color_counts: [usize; 3],        // v15: exact [R, B, Y] counts on current slate (0 when active_goddess)
    prev_sibling_color: Option<usize>, // v15: color of slots[bottom_count - 1] on odd slots (1, 3, 5, 7)
    slate_bonuses: [i32; 6],         // Exact 14-node cumulative bonuses [Spd, Sta, Pow, Gut, Wit, SP]
    command_shards: BTreeMap<i64, Shard>,
}

fn spirit_id_to_color_idx(sid: i64) -> Option<usize> {
    match sid {
        9040 | 1..=8 => Some(0),
        9041 | 9..=16 => Some(1),
        9042 | 17..=24 => Some(2),
        _ => None,
    }
}

/// Map live Grand Masters `spirit_id` (`1..=6` Red, `9..=14` Blue, `17..=22` Yellow)
/// to stat icon index `0..=5` (`0=Spd, 1=Sta, 2=Pow, 3=Gut, 4=Wit, 5=SP`).
fn spirit_id_to_stat_idx(sid: i64) -> Option<usize> {
    if (1..=24).contains(&sid) {
        let s = ((sid - 1) % 8) as usize;
        if s < 6 {
            return Some(s);
        }
    }
    None
}

/// Exact Cygames 14-node cumulative Grand Masters slate crystal bonus calculator
/// mirroring `gm_sim::Pyramid::current_frag_bonuses()` bit-for-bit.
fn compute_14_node_slate_bonuses(bottom_slots: &BTreeMap<i64, (usize, usize)>) -> [i32; 6] {
    let mut b = [0i32; 6];
    if bottom_slots.is_empty() {
        return b;
    }
    // Row 1: Bottom fragments (+1 each)
    for &(_, st) in bottom_slots.values() {
        b[st.min(5)] += 1;
    }
    // Row 2: 4 Pair crystals (+2 same color, +3 mixed color; inherits left child)
    for k in 0..4i64 {
        let s_l = 2 * k + 1;
        let s_r = s_l + 1;
        if let (Some(&(c_l, st_l)), Some(&(c_r, _))) =
            (bottom_slots.get(&s_l), bottom_slots.get(&s_r))
        {
            b[st_l.min(5)] += if c_l == c_r { 2 } else { 3 };
        }
    }
    // Row 3: Left quad crystal (merges pair 0 [slot 1] and pair 1 [slot 3])
    if bottom_slots.contains_key(&2) && bottom_slots.contains_key(&4) {
        if let (Some(&(c1, st1)), Some(&(c3, _))) = (bottom_slots.get(&1), bottom_slots.get(&3)) {
            b[st1.min(5)] += if c1 == c3 { 2 } else { 3 };
        }
    }
    // Row 3: Right quad crystal (merges pair 2 [slot 5] and pair 3 [slot 7])
    if bottom_slots.contains_key(&6) && bottom_slots.contains_key(&8) {
        if let (Some(&(c5, st5)), Some(&(c7, _))) = (bottom_slots.get(&5), bottom_slots.get(&7)) {
            b[st5.min(5)] += if c5 == c7 { 2 } else { 3 };
        }
    }
    b
}

fn parse_gm_pyramid_obs(state: &J) -> GmPyramidObs {
    let mut pyr = GmPyramidObs::default();
    let Some(venus) = state.get("venus_data_set").and_then(|v| v.as_object()) else {
        return pyr;
    };
    if let Some(arr) = venus.get("venus_chara_info_array").and_then(|v| v.as_array()) {
        for row in arr {
            let gid = j_i64(row.get("chara_id"));
            let lvl = j_i64(row.get("venus_level"));
            match gid {
                9040 => pyr.levels[0] = lvl,
                9041 => pyr.levels[1] = lvl,
                9042 => pyr.levels[2] = lvl,
                _ => {}
            }
        }
    }
    if let Some(arr) = venus
        .get("venus_spirit_active_effect_info_array")
        .and_then(|v| v.as_array())
    {
        for eff in arr {
            let gid = j_i64(eff.get("chara_id").or_else(|| eff.get("spirit_id")));
            if let Some(ci) = spirit_id_to_color_idx(gid) {
                pyr.active_goddess = Some(ci);
                break;
            }
        }
    }
    let mut bottom_slots: BTreeMap<i64, usize> = BTreeMap::new();
    let mut bottom_slot_meta: BTreeMap<i64, (usize, usize)> = BTreeMap::new();
    let mut apex_color: Option<usize> = None;
    if let Some(arr) = venus.get("spirit_info_array").and_then(|v| v.as_array()) {
        for sp in arr {
            let snum = j_i64(sp.get("spirit_num"));
            let sid = j_i64(sp.get("spirit_id"));
            if let Some(ci) = spirit_id_to_color_idx(sid) {
                if (1..=8).contains(&snum) {
                    bottom_slots.insert(snum, ci);
                    if let Some(st) = spirit_id_to_stat_idx(sid) {
                        bottom_slot_meta.insert(snum, (ci, st));
                    }
                } else if snum == 15 {
                    apex_color = Some(ci);
                }
            }
        }
    }
    // Compute exact 14-node cumulative slate bonuses BEFORE clearing bottom_count on active_goddess!
    // Matches `gm_sim::Pyramid::stat_fragment_bonus()`: active burst turns preserve the popped
    // slate's 1.0x bonuses (which the live API keeps in `spirit_info_array` until the turn resolves).
    pyr.slate_bonuses = compute_14_node_slate_bonuses(&bottom_slot_meta);
    pyr.bottom_count = bottom_slots.len();
    let mut counts = [0usize; 3];
    for &ci in bottom_slots.values() {
        counts[ci] += 1;
    }
    pyr.slot1 = bottom_slots.get(&1).copied();
    pyr.slot5 = bottom_slots.get(&5).copied();
    pyr.color_counts = counts;
    if pyr.active_goddess.is_some() {
        // Match `gm_sim::Pyramid::pop_burst()`: once a Goddess burst is active on the current
        // turn, the sim has already cleared the bottom pyramid to 0/8 (slots = None). Live API
        // responses keep the 8 old fragments in `spirit_info_array` until the turn resolves, so
        // leaving bottom_count = 8 sends an out-of-distribution (active != None, 8/8) state!
        pyr.bottom_count = 0;
        pyr.slot1 = None;
        pyr.slot5 = None;
        pyr.ready_burst = None;
        pyr.color_counts = [0; 3];
        pyr.prev_sibling_color = None;
    } else if apex_color.is_some() || pyr.bottom_count >= 8 {
        if let Some(ac) = apex_color {
            pyr.ready_burst = Some(ac);
        } else if let (Some(s1), Some(s5)) = (pyr.slot1, pyr.slot5) {
            pyr.ready_burst = Some(if s1 == s5 || counts[s1] >= counts[s5] { s1 } else { s5 });
        }
        pyr.prev_sibling_color = None;
    } else if pyr.bottom_count % 2 == 1 && pyr.bottom_count <= 7 {
        pyr.prev_sibling_color = bottom_slots.get(&(pyr.bottom_count as i64)).copied();
    }
    for val in venus.values() {
        let Some(arr) = val.as_array() else { continue };
        for row in arr {
            let Some(obj) = row.as_object() else { continue };
            let (Some(cid_v), Some(sid_v)) = (obj.get("command_id"), obj.get("spirit_id")) else {
                continue;
            };
            let raw_cid = j_i64(Some(cid_v));
            let ctype = j_i64(obj.get("command_type"));
            let cid = if raw_cid > 0 {
                raw_cid
            } else {
                match ctype {
                    7 => 701,
                    3 => 301,
                    4 => 401,
                    8 => 801,
                    _ => raw_cid,
                }
            };
            let sid = j_i64(Some(sid_v));
            if let Some(ci) = spirit_id_to_color_idx(sid) {
                let is_double = j_i64(obj.get("is_boost")) > 0
                    || j_i64(obj.get("boost_flag")) > 0
                    || j_i64(obj.get("spirit_num")) >= 2;
                pyr.command_shards.insert(
                    cid,
                    Shard {
                        color_idx: ci,
                        stat_idx: spirit_id_to_stat_idx(sid),
                        double: is_double,
                    },
                );
            }
        }
    }
    pyr
}

fn known_trainee_growth_pct(card_id: i64) -> Option<[f32; 5]> {
    match card_id {
        106702 => Some([15.0, 15.0, 0.0, 0.0, 0.0]), // NY Satono Diamond (+15% Spd / +15% Sta)
        106701 => Some([0.0, 15.0, 0.0, 0.0, 15.0]), // Base Satono Diamond (+15% Sta / +15% Wit)
        100401 => Some([10.0, 0.0, 0.0, 0.0, 20.0]), // Maruzensky (+10% Spd / +20% Wit)
        100402 => Some([15.0, 0.0, 0.0, 0.0, 15.0]), // Summer Maruzensky (+15% Spd / +15% Wit)
        105001 => Some([10.0, 0.0, 0.0, 20.0, 0.0]), // Narita Taishin (+10% Spd / +20% Gut)
        100602 => Some([15.0, 15.0, 0.0, 0.0, 0.0]), // Xmas Oguri Cap (+15% Spd / +15% Sta)
        _ => None,
    }
}

pub(crate) fn extract_growth_rates_pct(chara: Option<&J>) -> [f32; 5] {
    let Some(c) = chara else {
        return [6.0; 5];
    };
    for key in ["growth_rate", "growth_rate_array", "growth_rates"] {
        if let Some(val) = c.get(key) {
            if let Some(arr) = val.as_array() {
                if arr.len() >= 5 {
                    let mut out = [0.0f32; 5];
                    for i in 0..5 {
                        out[i] = j_f32_opt(arr.get(i)).unwrap_or(0.0).clamp(0.0, 30.0);
                    }
                    return out;
                }
            }
        }
    }
    let cid = j_i64(c.get("card_id"));
    if let Some(g) = known_trainee_growth_pct(cid) {
        return g;
    }
    [6.0; 5]
}

fn is_g1_program_id(pid: i64) -> bool {
    // Exclude scenario / GM post-turn races (`pid >= 2000`, e.g. Growth / WBC / SWBC / GM Final)
    // matching `gm_sim::env::execute_post_turn_gm_race`, which does not increment `g1_wins`.
    if pid >= 2000 {
        return false;
    }
    matches!(
        pid,
        1..=5
            | 73..=81
            | 162..=168
            | 623..=625
            | 1022..=1027
            | 1071..=1073
            | 1076
            | 1079..=1089
            | 1095
            | 1097..=1101
            | 1104
            | 1106..=1118
            | 1132..=1134
            | 1139..=1141
    )
}

pub(crate) fn count_g1_wins(state: &J) -> usize {
    let Some(arr) = state.get("race_history").and_then(|v| v.as_array()) else {
        return 0;
    };
    arr.iter()
        .filter(|row| {
            if j_i64(row.get("result_rank")) != 1 {
                return false;
            }
            let pid = j_i64(row.get("program_id"));
            if pid >= 2000 {
                return false;
            }
            let explicit_g1 = match row.get("grade") {
                Some(J::String(s)) => s.eq_ignore_ascii_case("G1"),
                Some(v) => j_i64(Some(v)) == 100,
                None => false,
            };
            explicit_g1 || is_g1_program_id(pid)
        })
        .count()
}

pub(crate) fn count_g23_wins(state: &J) -> usize {
    let Some(arr) = state.get("race_history").and_then(|v| v.as_array()) else {
        return 0;
    };
    let cat = crate::sweepy::catalog::catalog();
    arr.iter()
        .filter(|row| {
            if j_i64(row.get("result_rank")) != 1 {
                return false;
            }
            let pid = j_i64(row.get("program_id"));
            if pid >= 2000 || is_g1_program_id(pid) {
                return false;
            }
            match row.get("grade") {
                Some(J::String(s)) => s.eq_ignore_ascii_case("G2") || s.eq_ignore_ascii_case("G3"),
                Some(v) => matches!(j_i64(Some(v)), 200 | 300),
                None => {
                    let g = cat.race_info(pid).grade;
                    g == "G2" || g == "G3"
                }
            }
        })
        .count()
}

fn write_shard(obs: &mut [f32; OBS_DIM], offset: usize, shard: Option<Shard>) {
    if let Some(sh) = shard {
        if sh.color_idx < 3 {
            obs[offset + sh.color_idx] = 1.0;
        }
        if sh.double {
            obs[offset + 3] = 1.0;
        }
    }
}

fn write_shard_stat(obs: &mut [f32; OBS_DIM], offset: usize, shard: Option<Shard>) {
    if let Some(sh) = shard {
        if let Some(st) = sh.stat_idx {
            if st < 6 {
                obs[offset + st] = 1.0;
            }
        }
    }
}

/// Exact support card facility specialty lookup (`0=SPD, 1=STA, 2=POW, 3=GUT, 4=WIT`).
/// Uses the embedded `catalog()` (`sweepy_parent_events.json`, all 284 Global R/SR/SSR cards)
/// first, with an explicit fallback for core meta SSRs. Returns `None` for Pal/Group cards
/// (including `30137` Progenitors & Guides) or unknown card IDs.
pub fn support_card_specialty(support_card_id: i64) -> Option<usize> {
    if support_card_id <= 0 || support_card_id == ANCESTORS_SUPPORT_CARD_ID {
        return None;
    }
    if let Some(spec) = crate::sweepy::catalog::catalog().support_card_specialty(support_card_id) {
        return Some(spec);
    }
    match support_card_id {
        // SPD (0)
        30028 | 30078 | 30107 | 30002 | 30008 | 30026 | 30034 | 30086 | 30101 => Some(0),
        // STA (1)
        30016 | 30127 | 30009 | 30024 | 30029 | 30068 => Some(1),
        // POW (2)
        30011 | 30019 | 30022 | 30067 | 30133 | 30138 => Some(2),
        // GUT (3)
        30130 | 30081 | 30089 | 30105 | 30124 => Some(3),
        // WIT (4)
        30134 | 30010 | 30054 | 30073 | 30093 | 30113 => Some(4),
        _ => None,
    }
}

pub(crate) fn card_hint_value(card_id: i64) -> f32 {
    match card_id {
        30134 => 0.95, // [Radiant] Mejiro Ramonu (WIT)
        30127 => 0.90, // [Outrunning Misfortune] Special Week (STA)
        30028 => 0.85, // Kitasan Black (SPD)
        30016 => 0.55, // Super Creek (STA)
        30078 => 0.45, // Matikanefukukitaru (SPD)
        30137 => 0.75, // Progenitors & Guides (Group)
        _ => 0.72,     // Generalist / other SSR support cards
    }
}

#[derive(Default)]
struct FacObs {
    present: bool,
    enabled: bool,
    gains: [i64; 5],
    sp: i64,
    energy: i64,
    fail_pct: i64,
    partners_count: usize,
    unbonded_partners: usize,
    has_ancestors: bool,
    rainbow_count: usize,
    has_hint: bool,
    hint_quality: f32,
    shard: Option<Shard>,
}

#[allow(clippy::too_many_arguments)]
/// Estimate SP already spent on mid-run skill purchases (`chara_info.skill_array`, excluding
/// innate uniques `<200_000`; inherited uniques `900_000+` are purchased for ~120-140 SP).
/// Returns `(total_spent_sp, extra_unmodeled_sp)` where:
/// - `total_spent_sp` is total SP already converted into skills (live median ~100 SP/skill).
/// - `extra_unmodeled_sp` is any spend BEYOND `gm_sim`'s simulated T31 Ramonu spend (~395 SP),
///   so adding `extra_unmodeled_sp` back into `obs[7]` keeps `v20b` Critic/Policy & PACE
///   100% in-distribution when the user buys skills mid-run (e.g. T55 before Tenno Sho Spring)!
pub(crate) fn estimate_midrun_spent_sp(chara: Option<&J>, turn: i64) -> (i32, i32) {
    let Some(c) = chara else {
        return (0, 0);
    };
    let purchased_cnt = c
        .get("skill_array")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|row| j_i64(row.get("skill_id")) >= 200_000)
                .count() as i32
        })
        .unwrap_or(0);
    let total_spent_sp = purchased_cnt * 100;
    if total_spent_sp <= 0 {
        return (0, 0);
    }
    let has_ramonu = c
        .get("support_card_array")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().any(|r| j_i64(r.get("support_card_id")) == 30134))
        .unwrap_or(false);
    let expected_sim_ramonu = if turn >= 31 && has_ramonu { 395 } else { 0 };
    let extra_unmodeled = (total_spent_sp - expected_sim_ramonu).max(0);
    (total_spent_sp, extra_unmodeled)
}

pub fn extract_obs_and_mask(
    state: &J,
    turn: i64,
    target_stats: [i64; 5],
    target_goddess: [i64; 3],
    prefer_red_anchors: bool,
    mode_parent_farmer: bool,
    is_scheduled_race: bool,
    best_vol_race_grade: f32,
) -> ([f32; OBS_DIM], [bool; NUM_ACTIONS]) {
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];

    let chara = state.get("chara_info");
    let turn = if turn > 0 {
        turn
    } else {
        j_i64(chara.and_then(|c| c.get("turn"))).max(1)
    };
    let is_summer = is_summer_turn(turn);

    let mut eval_by_partner: BTreeMap<i64, i64> = BTreeMap::new();
    let mut card_id_by_partner: BTreeMap<i64, i64> = BTreeMap::new();
    let mut deck_partner_ids: BTreeSet<i64> = BTreeSet::new();
    let mut anc_pos: Option<i64> = None;

    if let Some(arr) = chara.and_then(|c| c.get("support_card_array")).and_then(|v| v.as_array()) {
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
    if let Some(arr) = chara.and_then(|c| c.get("evaluation_info_array")).and_then(|v| v.as_array()) {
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

    let anc = gemini::detect_ancestors_state(state);
    let pyr = parse_gm_pyramid_obs(state);
    let bad_list = gemini::extract_bad_conditions(state);
    let has_bad_cond = !bad_list.is_empty();
    let has_practice_poor = bad_list.iter().any(|&s| s == "Practice Poor");
    let consec_races = gemini::consecutive_races_before(state, turn);
    let g1_wins = count_g1_wins(state);
    let cur_stats = gemini::current_stats_arr(state);
    let yellow_active = pyr.active_goddess == Some(2);
    let cat = crate::sweepy::catalog::catalog();

    let mut facs: [FacObs; 5] = Default::default();
    let mut any_fac_row = false;
    let mut all_fac_disabled = true;

    if let Some(cmd_arr) = command_info_array(state) {
        for cmd in cmd_arr {
            let cid = j_i64(cmd.get("command_id"));
            let (fac_idx, is_sum_cmd) = match cid {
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
            if facs[fac_idx].present && is_sum_cmd != is_summer {
                continue;
            }
            any_fac_row = true;
            let enabled = cmd
                .get("is_enable")
                .and_then(|v| j_i64_opt(Some(v)))
                .map(|v| v != 0)
                .unwrap_or(true);
            if enabled {
                all_fac_disabled = false;
            }
            let mut gains = [0i64; 5];
            let mut sp = 0i64;
            let mut energy = 0i64;
            if let Some(arr) = cmd.get("params_inc_dec_info_array").and_then(|v| v.as_array()) {
                for item in arr {
                    let t = j_i64(item.get("target_type"));
                    let v = j_i64(item.get("value"));
                    match t {
                        1..=5 => gains[(t - 1) as usize] += v,
                        30 => sp += v,
                        10 => energy += v,
                        _ => {}
                    }
                }
            }
            let partners_vec: Vec<i64> = cmd
                .get("training_partner_array")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(|x| j_i64(Some(x))).filter(|&p| p > 0).collect())
                .unwrap_or_default();
            // Match `gm_sim`: `partners_count` / `unbonded_partners` ONLY count deck support
            // cards (`1..=6`), NOT Director (`102`) or Reporter (`103`), so an empty facility
            // with only Reporter doesn't look like a support-card training.
            let support_partners: Vec<i64> = partners_vec
                .iter()
                .copied()
                .filter(|&p| (1..=6).contains(&p))
                .collect();
            let mut unbonded = 0usize;
            let mut known_non_anc_rainbows = 0usize;
            let mut unknown_bonded_non_anc = 0usize;
            for &pid in &support_partners {
                let is_anc = anc_pos == Some(pid);
                if is_anc {
                    // Match `gm_sim` (`env.rs:470-472`): Ancestors counts toward
                    // `unbonded_partners` ONLY when `!anc.outing_unlocked` (not `bond < 80`)!
                    if !anc.outing_unlocked {
                        unbonded += 1;
                    }
                } else {
                    let b = eval_by_partner.get(&pid).copied().unwrap_or(0);
                    if b < 80 {
                        unbonded += 1;
                    }
                    // Match `gm_sim` (`env.rs:556-565`): non-Ancestors partner is a rainbow iff
                    // `yellow_active || (spec == Some(fac_idx) && bond >= 80)`.
                    if yellow_active {
                        known_non_anc_rainbows += 1;
                    } else if b >= 80 {
                        let sc_id = card_id_by_partner.get(&pid).copied().unwrap_or(0);
                        if sc_id > 0 {
                            if let Some(spec) = support_card_specialty(sc_id) {
                                if spec == fac_idx {
                                    known_non_anc_rainbows += 1;
                                }
                            } else if !cat.parent_supports.contains_key(&sc_id) {
                                // Truly unknown card ID (not in catalog as stat or PAL card)
                                unknown_bonded_non_anc += 1;
                            }
                        } else {
                            // Card ID missing from `support_card_array` (e.g. minimal fixture)
                            unknown_bonded_non_anc += 1;
                        }
                    }
                }
            }
            let has_ancestors = anc_pos.map(|ap| support_partners.contains(&ap)).unwrap_or(false);
            // Match `gm_sim` (`env.rs:586-589`): Ancestors (`30137`) adds +1 rainbow whenever
            // `yellow_active || anc.passion_active`! Never `.min(3)` cap!
            let anc_rainbow = usize::from(has_ancestors && (yellow_active || anc.passion_active));
            let fallback_unknown_rainbows = if !yellow_active
                && unknown_bonded_non_anc > 0
                && cur_stats[fac_idx] < 1200
            {
                let primary_gain = gains[fac_idx];
                let thresh = if fac_idx == 4 { 15 } else { 22 };
                if primary_gain >= thresh {
                    let est_total = (primary_gain / thresh) as usize;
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

            // v15: Active `!` hint icons (`tips_event_partner_array`) & card-specific hint quality.
            // Under active Blue Wisdom (`Some(1)`), ALL deck partners on the facility fire hints!
            let (has_hint, hint_quality) = if pyr.active_goddess == Some(1) {
                if support_partners.is_empty() {
                    (false, 0.0)
                } else {
                    let sum: f32 = support_partners
                        .iter()
                        .map(|pid| card_hint_value(card_id_by_partner.get(pid).copied().unwrap_or(0)))
                        .sum();
                    (true, (sum / support_partners.len() as f32).clamp(0.0, 1.0))
                }
            } else {
                let tip_partners: Vec<i64> = cmd
                    .get("tips_event_partner_array")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .map(|x| j_i64(Some(x)))
                            .filter(|&p| (1..=6).contains(&p))
                            .collect()
                    })
                    .unwrap_or_default();
                if tip_partners.is_empty() {
                    (false, 0.0)
                } else {
                    let sum: f32 = tip_partners
                        .iter()
                        .map(|pid| card_hint_value(card_id_by_partner.get(pid).copied().unwrap_or(0)))
                        .sum();
                    (true, (sum / tip_partners.len() as f32).clamp(0.0, 1.0))
                }
            };

            facs[fac_idx] = FacObs {
                present: true,
                enabled,
                gains,
                sp,
                energy,
                fail_pct: j_i64(cmd.get("failure_rate")),
                partners_count: support_partners.len(),
                unbonded_partners: unbonded,
                has_ancestors,
                rainbow_count,
                has_hint,
                hint_quality,
                shard: pyr.command_shards.get(&cid).copied(),
            };
        }
    }

    let is_mandatory_race = (any_fac_row && all_fac_disabled)
        || (!any_fac_row && j_i64(chara.and_then(|c| c.get("race_program_id"))) > 0);

    let vital = j_i64(chara.and_then(|c| c.get("vital"))).max(0);
    let max_vital = j_i64(chara.and_then(|c| c.get("max_vital"))).max(100);
    let mood = j_i64_opt(chara.and_then(|c| c.get("motivation"))).unwrap_or(3);
    let (_, extra_unmodeled_sp) = estimate_midrun_spent_sp(chara, turn);
    let skill_points = j_i64(chara.and_then(|c| c.get("skill_point"))).max(0) + extra_unmodeled_sp as i64;

    obs[0] = turn as f32 / 78.0;
    obs[1] = (78 - turn).max(0) as f32 / 78.0;
    obs[2] = if is_summer { 1.0 } else { 0.0 };
    obs[3] = turns_until_summer(turn) as f32 / 24.0;
    obs[4] = vital as f32 / max_vital as f32;
    obs[5] = max_vital as f32 / 120.0;
    obs[6] = (mood.clamp(1, 5) - 1) as f32 / 4.0;
    obs[7] = (skill_points as f32 / 2500.0).min(1.5);
    obs[8] = (consec_races as f32 / 4.0).min(1.5);
    obs[9] = if has_bad_cond { 1.0 } else { 0.0 };
    obs[10] = if has_practice_poor { 1.0 } else { 0.0 };
    obs[11] = if anc.outing_unlocked { 1.0 } else { 0.0 };
    obs[12] = if anc.passion_active { 1.0 } else { 0.0 };
    obs[13] = anc.dates_remaining.unwrap_or(0) as f32 / 5.0;
    obs[14] = if is_mandatory_race { 1.0 } else { 0.0 };
    obs[15] = if is_scheduled_race { 1.0 } else { 0.0 };

    let caps = gemini::max_stats_arr(state);
    let mut fac_levels = if is_summer || pyr.active_goddess == Some(0) {
        // Match gm_sim::eff_fac_level: Summer Camp and Active Red Wisdom push all facilities to Lv5+
        [5i64; 5]
    } else {
        [1i64; 5]
    };
    if !is_summer && pyr.active_goddess != Some(0) {
        if let Some(arr) = chara.and_then(|c| c.get("training_level_info_array")).and_then(|v| v.as_array()) {
            for row in arr {
                let cid = j_i64(row.get("command_id"));
                let lv = j_i64(row.get("level")).max(1);
                // Only read normal facility IDs (101/105/102/103/106); live API ALWAYS appends
                // Summer IDs 601..=605 at level=5, which previously overwrote all levels to Lv5!
                let idx = match cid {
                    101 => Some(0),
                    105 => Some(1),
                    102 => Some(2),
                    103 => Some(3),
                    106 => Some(4),
                    _ => None,
                };
                if let Some(i) = idx {
                    fac_levels[i] = lv;
                }
            }
        }
    }
    let growth_pct = extract_growth_rates_pct(chara);

    for i in 0..5 {
        obs[16 + i] = cur_stats[i] as f32 / 1600.0;
        obs[21 + i] = (caps[i] - cur_stats[i]).max(0) as f32 / 1600.0;
        obs[26 + i] = (target_stats[i] - cur_stats[i]).clamp(-400, 1600) as f32 / 1600.0;
        obs[31 + i] = (fac_levels[i].clamp(1, 5) - 1) as f32 / 4.0;
        obs[36 + i] = growth_pct[i] / 30.0;
        obs[41 + i] = target_stats[i] as f32 / 1600.0;
    }
    for g in 0..3 {
        obs[46 + g] = target_goddess[g] as f32 / 5.0;
        obs[52 + g] = pyr.levels[g] as f32 / 5.0;
        obs[55 + g] = (target_goddess[g] - pyr.levels[g]).max(0) as f32 / 5.0;
    }
    obs[49] = if prefer_red_anchors { 1.0 } else { 0.0 };
    obs[50] = if mode_parent_farmer { 1.0 } else { 0.0 };
    obs[51] = (g1_wins as f32 / 20.0).min(1.5);

    obs[58] = pyr.bottom_count as f32 / 8.0;
    if let Some(ag) = pyr.active_goddess {
        obs[59 + ag] = 1.0;
    }
    if let Some(rb) = pyr.ready_burst {
        obs[62 + rb] = 1.0;
    }
    if let Some(s1) = pyr.slot1 {
        obs[65 + s1] = 1.0;
    }
    if let Some(s5) = pyr.slot5 {
        obs[68 + s5] = 1.0;
    }
    obs[71] = turns_until_red_anchor(turn) as f32 / 24.0;

    let hide_shards = pyr.ready_burst.is_some() || pyr.active_goddess.is_some();

    for f in 0..5 {
        let base = 72 + f * 16;
        let fd = &facs[f];
        if fd.present {
            for i in 0..5 {
                obs[base + i] = fd.gains[i] as f32 / 100.0;
            }
            obs[base + 5] = fd.sp as f32 / 40.0;
            obs[base + 6] = fd.energy as f32 / 30.0;
            obs[base + 7] = fd.fail_pct as f32 / 100.0;
            obs[base + 8] = fd.partners_count as f32 / 5.0;
            obs[base + 9] = fd.unbonded_partners as f32 / 5.0;
            obs[base + 10] = if fd.has_ancestors { 1.0 } else { 0.0 };
            obs[base + 11] = fd.rainbow_count as f32 / 3.0;
            write_shard(&mut obs, base + 12, if hide_shards { None } else { fd.shard });
        }
    }

    let rest_shard = if is_summer {
        pyr.command_shards
            .get(&304)
            .or_else(|| pyr.command_shards.get(&901))
            .or_else(|| pyr.command_shards.get(&301))
            .or_else(|| pyr.command_shards.get(&701))
            .copied()
    } else {
        pyr.command_shards.get(&701).copied()
    };
    write_shard(&mut obs, 152, if hide_shards { None } else { rest_shard });

    let outing_shard = if is_summer {
        None
    } else {
        pyr.command_shards
            .get(&390)
            .or_else(|| pyr.command_shards.get(&301))
            .or_else(|| pyr.command_shards.get(&302))
            .or_else(|| pyr.command_shards.get(&303))
            .copied()
    };
    write_shard(&mut obs, 156, if hide_shards { None } else { outing_shard });
    let race_shard = pyr.command_shards.get(&401).copied();
    write_shard(&mut obs, 160, if hide_shards { None } else { race_shard });

    // Match gm_sim obs[164..165]: average bond & >=80 fraction over the 5 Stat cards (exclude Ancestors Group card)
    let stat_deck_ids: Vec<i64> = deck_partner_ids
        .iter()
        .copied()
        .filter(|&pid| anc_pos != Some(pid))
        .collect();
    if !stat_deck_ids.is_empty() {
        let mut bond_sum = 0i64;
        let mut ge80 = 0usize;
        for pid in &stat_deck_ids {
            let b = eval_by_partner.get(pid).copied().unwrap_or(0);
            bond_sum += b;
            if b >= 80 {
                ge80 += 1;
            }
        }
        let n = stat_deck_ids.len() as f32;
        obs[164] = (bond_sum as f32 / n) / 100.0;
        obs[165] = ge80 as f32 / n;
    }

    let clamped_grade = best_vol_race_grade.clamp(0.0, 1.0);
    obs[166] = clamped_grade;

    let cmd_enabled = |cid: i64| -> bool {
        find_command_row(state, cid)
            .and_then(|r| r.get("is_enable"))
            .and_then(|v| j_i64_opt(Some(v)))
            .map(|v| v != 0)
            .unwrap_or(true)
    };

    if is_mandatory_race {
        mask[9] = true;
    } else {
        for f in 0..5 {
            mask[f] = facs[f].present && facs[f].enabled;
        }
        // Active Goddess Wisdom on non-mandatory turns:
        // - Blue (1, 2x crystal) & Yellow (2, forced rainbows) are training-only bursts (except
        //   last-chance `must_race_now` fan-gate survival via `force_goal_race` below).
        // - Red (0, +35% Race Bonus, +50 EN, Mood -> Great, Lv6 Training) boosts BOTH Training AND
        //   G1/Scheduled/Fan-Emergency Races, while masking out Rest/Outing/Infirmary/Wisdom!
        let any_train_enabled = (0..5).any(|f| mask[f]);
        let training_only_burst =
            matches!(pyr.active_goddess, Some(1) | Some(2)) && any_train_enabled;
        let red_burst = pyr.active_goddess == Some(0) && any_train_enabled;
        let race_ok = turn >= 13
            && cmd_enabled(401)
            && (consec_races < 2 || (mode_parent_farmer && is_scheduled_race));
        if red_burst {
            mask[9] = race_ok
                && (is_scheduled_race || (!is_summer && turn <= 72 && clamped_grade >= 0.99));
        } else if !training_only_burst {
            // Mirror gm_sim_v19: never allow Rest at >= 68% energy (except Summer with bad cond)
            let rest_ok = vital * 100 < max_vital * 68 || (is_summer && has_bad_cond);
            mask[5] = rest_ok && cmd_enabled(if is_summer { 304 } else { 701 });
            if !is_summer {
                mask[6] = anc.outing_unlocked && anc.dates_remaining.unwrap_or(0) > 0 && cmd_enabled(390);
                mask[7] = cmd_enabled(301);
                mask[8] = has_bad_cond && cmd_enabled(801);
            }
            mask[9] = if !race_ok {
                false
            } else if is_scheduled_race {
                true
            } else if mode_parent_farmer {
                // P1: In parent_farmer, never detour to unscheduled G2/G3 once fans are met (G1 only!).
                !is_summer && turn <= 72 && clamped_grade >= 0.99
            } else {
                !is_summer && turn <= 72 && clamped_grade > 0.0
            };
        }
    }
    mask[10] = pyr.ready_burst.is_some() && pyr.active_goddess.is_none();
    obs[167] = if mask[9] { 1.0 } else { 0.0 };

    // G. v14 Exact 14-Node Slate Cumulative Bonuses (168..174)
    for s in 0..6 {
        obs[168 + s] = pyr.slate_bonuses[s] as f32 / 20.0;
    }

    // H. v14 Visible Per-Command Shard Stat-Icon 6-Way One-Hots (174..222)
    for f in 0..5 {
        let sh = if hide_shards || !facs[f].present { None } else { facs[f].shard };
        write_shard_stat(&mut obs, 174 + f * 6, sh);
    }
    write_shard_stat(&mut obs, 204, if hide_shards { None } else { rest_shard });
    write_shard_stat(&mut obs, 210, if hide_shards { None } else { outing_shard });
    write_shard_stat(&mut obs, 216, if hide_shards { None } else { race_shard });

    // I. v15 Exact Left-Child Slot Parity, Quad Anchor, Slate Color Counts & Left Sibling (222..230)
    obs[222] = if !hide_shards && pyr.bottom_count % 2 == 0 { 1.0 } else { 0.0 };
    obs[223] = if !hide_shards && (pyr.bottom_count == 0 || pyr.bottom_count == 4) { 1.0 } else { 0.0 };
    for c in 0..3 {
        obs[224 + c] = pyr.color_counts[c] as f32 / 8.0;
    }
    if let Some(ps) = pyr.prev_sibling_color {
        if ps < 3 && !hide_shards {
            obs[227 + ps] = 1.0;
        }
    }

    // J. v15 Active `!` Hint Icons & Card-Specific Hint Quality per Facility (230..240)
    for f in 0..5 {
        if facs[f].present && facs[f].has_hint {
            obs[230 + f * 2] = 1.0;
            obs[230 + f * 2 + 1] = facs[f].hint_quality;
        }
    }

    (obs, mask)
}

// ── Main Decision Entry Point (`0.15 ms` Trained NN + Safe Fallback) ─────────

fn action_to_decision_json(
    action: usize,
    state: &J,
    turn: i64,
    is_summer: bool,
    is_mandatory: bool,
    sched_pid: Option<i64>,
    top_vol_pid: Option<i64>,
    run_style: i64,
) -> Option<J> {
    match action {
        0..=4 => {
            let cid = match (action, is_summer) {
                (0, false) => 101,
                (1, false) => 105,
                (2, false) => 102,
                (3, false) => 103,
                (4, false) => 106,
                (0, true) => 601,
                (1, true) => 602,
                (2, true) => 603,
                (3, true) => 604,
                _ => 605,
            };
            Some(json!({
                "op": "rpc_step",
                "params": {
                    "endpoint": "/single_mode/exec_command",
                    "payload": { "command_id": cid }
                }
            }))
        }
        5 => Some(json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode/exec_command",
                "payload": { "command_id": if is_summer { 304 } else { 701 } }
            }
        })),
        6 => {
            let sel_id = if !gemini::extract_bad_conditions(state).is_empty() {
                9041 // Godolphin Barb Date #2 cures all bad conditions!
            } else {
                0
            };
            Some(json!({
                "op": "rpc_step",
                "params": {
                    "endpoint": "/single_mode/exec_command",
                    "payload": { "command_id": 390, "select_id": sel_id }
                }
            }))
        }
        7 => Some(json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode/exec_command",
                "payload": { "command_id": 301 }
            }
        })),
        8 => Some(json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode/exec_command",
                "payload": { "command_id": 801 }
            }
        })),
        9 => {
            if is_mandatory {
                let (pid, target_rank) = mandatory_goal_race_on_turn(state, turn)
                    .map(|(p, _, r)| (p, r))
                    .unwrap_or((j_i64(state.get("chara_info").and_then(|c| c.get("race_program_id"))), 18));
                Some(json!({
                    "op": "race_macro",
                    "params": {
                        "phase": "entry",
                        "program_id": pid,
                        "mandatory": true,
                        "target_rank": target_rank,
                        "running_style": run_style,
                    }
                }))
            } else if let Some(pid) = sched_pid.or(top_vol_pid) {
                Some(json!({
                    "op": "race_macro",
                    "params": {
                        "phase": "entry",
                        "program_id": pid,
                        "mandatory": false,
                        "target_rank": if sched_pid.is_some() { 1 } else { 18 },
                        "running_style": run_style,
                    }
                }))
            } else {
                None
            }
        }
        10 => Some(json!({
            "op": "rpc_step",
            "params": {
                "endpoint": "/single_mode_venus/spirit_use",
                "payload": {}
            }
        })),
        _ => None,
    }
}

/// Evaluate any career state using the trained `GMEV` v1 Neural Network on Grand Masters
/// Home turns, falling back seamlessly to `local_ev::decide` for events, race macros,
/// finish screens, non-GM scenarios, or missing `.bin` weights.
/// Align blueprint goal inputs to each model's trained distribution so zero-variance specialist
/// constants (e.g. `satono_cm24` trained with constant `target_goddess = [5, 4, 3]`, `std = 0.01`)
/// never suffer a -10 sigma normalization shock when the user's blueprint says `[5, 3, 3]`.
pub(crate) fn effective_nn_goals(
    used_key: &str,
    mode_parent: bool,
    cfg: &SweepyConfig,
) -> ([i64; 5], [i64; 3], bool, bool) {
    let bp = &cfg.strategy_coach.blueprint;
    let stale_parent_bp_in_ace = !mode_parent && bp.target_stats[0] < 1350;
    if used_key == "satono_cm24" {
        let t = if stale_parent_bp_in_ace {
            [1500, 1200, 1200, 900, 1180]
        } else {
            [
                bp.target_stats[0].clamp(1480, 1500),
                bp.target_stats[1].clamp(1180, 1220),
                bp.target_stats[2].clamp(1180, 1220),
                bp.target_stats[3].clamp(880, 920),
                bp.target_stats[4].clamp(1160, 1200),
            ]
        };
        (t, [5, 4, 3], true, false)
    } else if stale_parent_bp_in_ace {
        ([1500, 1100, 1200, 900, 1150], [4, 4, 4], true, false)
    } else if mode_parent && bp.target_stats.iter().any(|&t| t >= 1350) {
        // Parent Farmer: promote Stamina (1120) and Power (1120) alongside Speed (1100) as
        // primary >=1000 targets so the goal-conditioned Generalist NN, MCTS (`compute_parent_terminal`),
        // and event scoring actively push 1100+ STA & 1100+ POW (also securing Kikuka Sho & Tenno Sho Spring).
        ([1100, 1120, 1120, 620, 800], bp.target_goddess_levels, bp.prefer_red_anchors, true)
    } else if mode_parent && bp.target_stats[1] < 1000 && bp.preset_slug == "parent_farm" {
        let mut t = bp.target_stats;
        t[1] = 1120;
        t[2] = t[2].max(1120);
        (t, bp.target_goddess_levels, bp.prefer_red_anchors, true)
    } else {
        (bp.target_stats, bp.target_goddess_levels, bp.prefer_red_anchors, mode_parent)
    }
}

/// Pure Ailment Hygiene helper: decides whether an active bad condition in `chara_effect_id_array`
/// should override the proposed Home action to `ACT_INFIRMARY` (8).
///
/// Design (zero hardcoded turn rules — pure board & condition logic):
/// - Never overrides if Infirmary is illegal (`!mask[8]`), on a mandatory/scheduled/fan-forced
///   race turn, if MCTS/NN already picked Infirmary (`8`), or if **Blue Wisdom (`Godolphin Barb`)**
///   is ready to pop (which cures ALL ailments for 0 turns!).
/// - **Tier 1 (Severe: Slacker=2, Slow Metabolism=4, Migraine=5, Night Owl=1):**
///   Cure ASAP unless staring at a monster safe training (`best_safe_train_stats >= 65`) or
///   MCTS already chose Pal Outing Date #2 (which heals 100%).
/// - **Tier 2 (Moderate: Skin Outbreak=3, Under the Weather=12, Practice Poor=6):**
///   Cure on dead turns (`best_safe_train_stats < 42`, or `< 52` if Skin Outbreak already dropped
///   Mood to `<= 2`), OR instead of `Rest` (5) / `Solo Outing` (7) when `vital >= 25` (Infirmary
///   gives `+20` HP while wiping the ailment so we don't rot at Mood 1-2 for 20 turns).
///   Exception: `Practice Poor` (6) only adds +2% training fail rate and has zero effect on T78
///   racing, so never cure `Practice Poor` in Finals (`turn >= 73`) or over `Pal Outing` (`6`) at
///   low Mood (`<= 3`). `Skin Outbreak` IS still cured in Finals!
pub(crate) fn should_infirmary_override_for_ailment(
    state: &J,
    turn: i64,
    chosen_action: usize,
    mask: &[bool; NUM_ACTIONS],
    best_safe_train_stats: i64,
    blue_ready: bool,
    is_mandatory: bool,
    has_sched_race: bool,
    force_goal_race: bool,
) -> Option<&'static str> {
    if !mask[8]
        || chosen_action == 8
        || blue_ready
        || is_mandatory
        || has_sched_race
        || force_goal_race
    {
        return None;
    }
    let chara = state.get("chara_info")?;
    let arr = chara.get("chara_effect_id_array")?.as_array()?;
    let mut severe: Option<&'static str> = None;
    let mut skin_outbreak = false;
    let mut moderate: Option<&'static str> = None;
    for x in arr {
        match j_i64(Some(x)) {
            2 => severe = Some("Slacker"),
            4 => severe = severe.or(Some("Slow Metabolism")),
            5 => severe = severe.or(Some("Migraine")),
            1 => severe = severe.or(Some("Night Owl")),
            3 => {
                skin_outbreak = true;
                moderate = Some("Skin Outbreak");
            }
            12 => moderate = moderate.or(Some("Under the Weather")),
            6 => {
                // Practice Poor has 0 race impact on T78 Finale -> never waste Finals turns curing it
                if turn < 73 {
                    moderate = moderate.or(Some("Practice Poor"));
                }
            }
            _ => {}
        }
    }
    if let Some(name) = severe {
        if best_safe_train_stats < 65 {
            return Some(name);
        }
        return None;
    }
    if let Some(name) = moderate {
        let mood = j_i64(chara.get("motivation"));
        let vital = j_i64(chara.get("vital"));
        if name == "Practice Poor" && chosen_action == 6 && mood <= 3 {
            return None;
        }
        let dead_thr = if skin_outbreak && mood <= 2 { 52 } else { 42 };
        let is_dead_board = best_safe_train_stats < dead_thr;
        let replacing_rest_or_solo = matches!(chosen_action, 5 | 7) && vital >= 25;
        if is_dead_board || replacing_rest_or_solo {
            return Some(name);
        }
    }
    None
}

pub fn decide(state: &J, scen_id: i64, turn: i64, cfg: &SweepyConfig) -> LocalDecision {
    // Non-GM or non-Home interactive screens (events, race start/end, finish, minigame) -> local_ev
    let chara = state.get("chara_info");
    let playing_state = j_i64(chara.and_then(|c| c.get("playing_state")));
    let is_event = state
        .get("unchecked_event_array")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let in_race_or_finish = state.get("single_mode_finish_common").map(|v| v.is_object()).unwrap_or(false)
        || state.get("single_mode_factor_select_common").map(|v| v.is_object()).unwrap_or(false)
        || state.get("race_start_info").map(|v| v.is_object()).unwrap_or(false)
        || state.get("race_reward_info").map(|v| v.is_object()).unwrap_or(false)
        || state
            .get("venus_data_set")
            .and_then(|v| v.get("race_start_info").or_else(|| v.get("race_reward_info")))
            .map(|v| v.is_object())
            .unwrap_or(false)
        || matches!(playing_state, 2 | 3 | 4 | 6 | 10)
        || (playing_state == 5 && turn >= 78)
        || turn > 78;

    if scen_id != 5 || is_event || in_race_or_finish {
        return local_ev::decide(state, scen_id, turn, cfg);
    }

    let card_id = j_i64(chara.and_then(|c| c.get("card_id")));
    let mode_parent = cfg.mode == "parent_farmer";
    let want_key = resolve_profile_key(&cfg.nn_model_profile, card_id, mode_parent);
    let (model, used_key) = if let Some(m) = load_cached_model(want_key) {
        (m, want_key)
    } else {
        let fb = if want_key == "satono_cm24" { "generalist" } else { "satono_cm24" };
        if let Some(m) = load_cached_model(fb) {
            (m, fb)
        } else {
            return local_ev::decide(state, scen_id, turn, cfg);
        }
    };

    let (eff_targets, eff_goddess, eff_red_anchors, eff_mode_parent) =
        effective_nn_goals(used_key, mode_parent, cfg);
    let sched_pid = scheduled_race_for_turn(state, turn, cfg).ok().flatten();
    let vol_races = gemini::available_voluntary_races_for_mode(state, turn, mode_parent);
    let top_vol_pid = vol_races.first().map(|r| r.program_id);
    let best_vol_grade = vol_races
        .first()
        .map(|r| match r.grade.as_str() {
            "G1" => 1.0f32,
            "G2" => 0.66f32,
            "G3" => 0.33f32,
            _ => 0.0f32,
        })
        .unwrap_or(0.0);

    // Evaluate upcoming career fan / grade-placement goal urgency before building obs so
    // obs[15] matches `gm_sim` (`is_scheduled_race || needs_fan_race_now`)!
    let goal_urg = gemini::evaluate_goal_race_urgency(state, turn);
    let urgent_goal_race = goal_urg
        .as_ref()
        .map(|u| {
            u.must_race_now
                || u.prefer_race_now
                || (u.fan_deficit > 0 && u.turns_left <= 10 && best_vol_grade > 0.0)
        })
        .unwrap_or(false);
    let (obs, mut mask) = extract_obs_and_mask(
        state,
        turn,
        eff_targets,
        eff_goddess,
        eff_red_anchors,
        eff_mode_parent,
        sched_pid.is_some() || urgent_goal_race,
        best_vol_grade,
    );

    // Guard 1: Mandatory Career Fan / Grade-Placement Goal Guard (never fail a G1 fan gate
    // such as Satsuki Sho 4,500 fans, Derby 6,000, Kikuka Sho 7,500, or kind==3 fan goals!).
    let is_mandatory = obs[14] > 0.5;
    let goal_urg = if !is_mandatory { goal_urg } else { None };
    let best_safe_train_stats: i64 = (0..5)
        .filter(|&f| mask[f] && obs[72 + f * 16 + 7] <= 0.155)
        .map(|f| {
            (0..5)
                .map(|i| (obs[72 + f * 16 + i] * 100.0).round() as i64)
                .sum::<i64>()
        })
        .max()
        .unwrap_or(0);
    let force_goal_race = goal_urg
        .as_ref()
        .map(|u| {
            if u.must_race_now {
                true
            } else if u.prefer_race_now {
                let thr = if u.recommended_race.grade == "G1" {
                    58
                } else if u.recommended_race.grade == "Maiden" {
                    38
                } else {
                    48
                };
                best_safe_train_stats < thr
            } else {
                false
            }
        })
        .unwrap_or(false);

    if force_goal_race {
        mask[9] = true;
    } else if eff_mode_parent
        && !cfg.parent_config.race_schedule.is_empty()
        && !is_mandatory
        && sched_pid.is_none()
        && !urgent_goal_race
    {
        // Strict Parent Schedule Adherence: when the user set an explicit non-empty Parent Race
        // Schedule, never inject unscheduled voluntary G1 detours on top of their schedule.
        mask[9] = false;
    }

    // Guard 2: if a voluntary [SCHED] or Fan-Guard race is pending (not a T72+ mandatory race where
    // popping ready Blue resets the 8/8 slate for a T78 Red burst!) and a non-Red burst is ready,
    // mask out Wisdom so the NN never wastes a training-only Blue/Yellow burst on an optional race!
    if !is_mandatory && (sched_pid.is_some() || force_goal_race) && mask[10] && obs[62] < 0.5 {
        mask[10] = false;
    }

    // If board has zero legal home actions (e.g. unexpected screen), fall back cleanly
    if !mask.iter().any(|&m| m) {
        return local_ev::decide(state, scen_id, turn, cfg);
    }

    let out = model.forward(&obs, &mask);
    let is_summer = is_summer_turn(turn);
    let run_style = best_running_style(state);

    let tag_lbl = if used_key == "satono_cm24" {
        "Satono-CM24"
    } else {
        "Generalist"
    };

    // If the Fan/Goal-Gate Guard triggered, force entering the recommended race right now
    // (while still surfacing NN's top-k and V(s) for full transparency in the HUD/AGY!).
    if force_goal_race {
        if let Some(ref urg) = goal_urg {
            let r = &urg.recommended_race;
            let guard_dec = json!({
                "op": "race_macro",
                "params": {
                    "phase": "entry",
                    "program_id": r.program_id,
                    "mandatory": false,
                    "target_rank": 1,
                    "running_style": run_style,
                }
            });
            let mut candidates: Vec<EvCandidate> = vec![EvCandidate {
                key: "race".into(),
                ev: if urg.must_race_now { 100.0 } else { 95.0 },
                summary: format!(
                    "{} {} (+{}f) | {} [{} by T{}, {} backup left] | V(s)={:+.2} [{tag_lbl}]",
                    r.grade,
                    r.name,
                    r.first_place_fans,
                    if urg.must_race_now { "MUST FAN-GUARD" } else { "FAN-GUARD" },
                    urg.goal_label,
                    urg.deadline_turn,
                    urg.eligible_future_turns,
                    out.value
                ),
            }];
            for ra in out.top_k.iter().take(4) {
                if ra.action == 9 {
                    continue;
                }
                candidates.push(EvCandidate {
                    key: ra.name.into(),
                    ev: (ra.prob * 100.0) as f64,
                    summary: format!(
                        "P={:.1}% (logit {:+.2}) | V(s)={:+.2} [{tag_lbl}]",
                        ra.prob * 100.0,
                        ra.logit,
                        out.value
                    ),
                });
            }
            return LocalDecision {
                decision: guard_dec,
                candidates,
                close_call: false,
                engine_tag: format!("nn_ev_{used_key}_fan_guard"),
                projected_value: Some(out.value),
            };
        }
    }

    // Pure-Rust UmaAi Root Monte Carlo Search (`gm_sim::search` + `gm_sim::nn_eval`):
    // Zero hardcoded turn rules — picks optimal actions purely via parallel rollouts!
    if scen_id == 5 && cfg.search_enabled && !force_goal_race {
        let mut live_mask_u8 = [0u8; NUM_ACTIONS];
        for a in 0..NUM_ACTIONS {
            if mask[a] {
                live_mask_u8[a] = 1;
            }
        }
        if let Some(search_out) = crate::sweepy::gm_search::run_live_search_with_context(
            state,
            turn,
            eff_targets,
            eff_goddess,
            eff_red_anchors,
            eff_mode_parent,
            sched_pid.is_some() || urgent_goal_race,
            Some(best_vol_grade),
            Some(live_mask_u8),
            cfg,
        ) {
            let rf = gm_sim::search::adjust_radical_factor(
                if eff_mode_parent { 0.0 } else { cfg.radical_factor.max(0.0) },
                turn.clamp(1, 78) as i32,
            );
            let mut ranked: Vec<(usize, gm_sim::search::ActionSummary)> = (0..NUM_ACTIONS)
                .filter(|&a| mask[a] && search_out.action_stats[a].legal)
                .map(|a| (a, search_out.action_stats[a]))
                .collect();
            ranked.sort_by(|(a1, s1), (a2, s2)| {
                s2.tail_value
                    .partial_cmp(&s1.tail_value)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| {
                        s2.score_mean
                            .partial_cmp(&s1.score_mean)
                            .unwrap_or(Ordering::Equal)
                    })
                    .then_with(|| a1.cmp(a2))
            });

            // Prefer `search_out.best_action` when legal on live `mask`, else highest-tail legal action
            let chosen = {
                let ba = search_out.best_action as usize;
                let direct = if ba < NUM_ACTIONS && mask[ba] {
                    action_to_decision_json(
                        ba,
                        state,
                        turn,
                        is_summer,
                        is_mandatory,
                        sched_pid,
                        top_vol_pid,
                        run_style,
                    )
                    .map(|dec| (ba, dec))
                } else {
                    None
                };
                direct.or_else(|| {
                    ranked.iter().find_map(|&(a, _)| {
                        action_to_decision_json(
                            a,
                            state,
                            turn,
                            is_summer,
                            is_mandatory,
                            sched_pid,
                            top_vol_pid,
                            run_style,
                        )
                        .map(|dec| (a, dec))
                    })
                })
            };

            if let Some((mut chosen_action, mut decision)) = chosen {
                if let Some(ailment) = should_infirmary_override_for_ailment(
                    state,
                    turn,
                    chosen_action,
                    &mask,
                    best_safe_train_stats,
                    obs[63] > 0.5,
                    is_mandatory,
                    sched_pid.is_some(),
                    force_goal_race,
                ) {
                    if let Some(inf_dec) = action_to_decision_json(
                        8,
                        state,
                        turn,
                        is_summer,
                        is_mandatory,
                        sched_pid,
                        top_vol_pid,
                        run_style,
                    ) {
                        crate::tools::log(&format!(
                            "[sweepy] T{turn} AILMENT GUARD ({ailment}, best_safe=+{best_safe_train_stats}) -> infirmary (over {})",
                            ACTION_NAMES[chosen_action]
                        ));
                        chosen_action = 8;
                        decision = inf_dec;
                    }
                }
                let close_call = if ranked.len() >= 2 {
                    (ranked[0].1.tail_value - ranked[1].1.tail_value) <= 0.35
                } else {
                    false
                };
                let candidates: Vec<EvCandidate> = ranked
                    .iter()
                    .take(5)
                    .map(|&(a, st)| EvCandidate {
                        key: ACTION_NAMES[a].into(),
                        ev: st.tail_value,
                        summary: format!(
                            "MCTS {}r {:.0}ms | tail={:.2} ({:.2}±{:.2}, n={}) | rf={:.2} [{tag_lbl}]",
                            search_out.total_rollouts,
                            search_out.elapsed_ms,
                            st.tail_value,
                            st.score_mean,
                            st.score_stdev,
                            st.n,
                            rf
                        ),
                    })
                    .collect();

                let best_st = search_out.action_stats[chosen_action];
                let runner_up = ranked
                    .iter()
                    .find(|&&(a, _)| a != chosen_action)
                    .map(|&(a2, s2)| format!(" | #2 {}={:.2}", ACTION_NAMES[a2], s2.tail_value))
                    .unwrap_or_default();
                crate::tools::log(&format!(
                    "[sweepy] T{turn} MCTS {}r {:.1}ms | best={} tail={:.2} ({:.2}±{:.2}, n={}){} | rf={:.2} [{tag_lbl}]",
                    search_out.total_rollouts,
                    search_out.elapsed_ms,
                    ACTION_NAMES[chosen_action],
                    best_st.tail_value,
                    best_st.score_mean,
                    best_st.score_stdev,
                    best_st.n,
                    runner_up,
                    rf
                ));

                let proj_v = if search_out.root_mean.is_finite() {
                    search_out.root_mean as f32
                } else {
                    out.value
                };
                return LocalDecision {
                    decision,
                    candidates,
                    close_call,
                    engine_tag: format!("nn_ev_mcts_{used_key}"),
                    projected_value: Some(proj_v),
                };
            }
        }
    }

    let chosen_dec = out.top_k.iter().find_map(|ra| {
        action_to_decision_json(
            ra.action,
            state,
            turn,
            is_summer,
            is_mandatory,
            sched_pid,
            top_vol_pid,
            run_style,
        )
    });

    let Some(decision) = chosen_dec else {
        return local_ev::decide(state, scen_id, turn, cfg);
    };

    let close_call = if out.top_k.len() >= 2 {
        (out.top_k[0].prob - out.top_k[1].prob) <= 0.25
    } else {
        false
    };

    let candidates: Vec<EvCandidate> = out
        .top_k
        .iter()
        .take(5)
        .map(|ra| EvCandidate {
            key: ra.name.into(),
            ev: (ra.prob * 100.0) as f64,
            summary: format!(
                "P={:.1}% (logit {:+.2}) | V(s)={:+.2} [{tag_lbl}]",
                ra.prob * 100.0,
                ra.logit,
                out.value
            ),
        })
        .collect();

    LocalDecision {
        decision,
        candidates,
        close_call,
        engine_tag: format!("nn_ev_{used_key}"),
        projected_value: Some(out.value),
    }
}

// ── Live NN Critic V(s) Percentile & Structural "Door" Run-Quality Predictor ─

/// Calibrated `v20b` / `v20` (`GMEV v2`, `gamma = 1.0`) Critic `V(s)` percentile knots
/// `(turn, [p10, p25, p50, p75, p90])` measured over 1,024 deterministic careers each on `gm_sim.dll`.
const V_KNOTS_SATONO_ACE: [(i64, [f32; 5]); 14] = [
    (1, [29.56, 29.61, 29.66, 29.73, 29.78]),
    (6, [29.20, 29.35, 29.53, 29.72, 29.88]),
    (12, [28.96, 29.21, 29.51, 29.77, 30.02]),
    (18, [28.78, 29.16, 29.52, 29.94, 30.31]),
    (21, [28.68, 29.08, 29.57, 30.01, 30.40]),
    (24, [28.56, 29.00, 29.56, 30.04, 30.46]),
    (30, [28.38, 28.95, 29.56, 30.12, 30.62]),
    (36, [28.30, 28.93, 29.59, 30.20, 30.78]),
    (42, [28.17, 28.89, 29.63, 30.33, 30.97]),
    (48, [28.07, 28.83, 29.59, 30.35, 31.01]),
    (54, [27.91, 28.76, 29.55, 30.38, 31.09]),
    (60, [27.87, 28.81, 29.67, 30.62, 31.35]),
    (66, [27.89, 28.90, 29.81, 30.78, 31.53]),
    (72, [27.84, 28.89, 29.84, 30.71, 31.55]),
];

const V_KNOTS_GENERALIST_ACE: [(i64, [f32; 5]); 14] = [
    (1, [28.70, 28.89, 29.19, 29.63, 29.86]),
    (6, [28.42, 28.75, 29.10, 29.54, 29.86]),
    (12, [28.35, 28.68, 29.13, 29.56, 29.93]),
    (18, [28.20, 28.64, 29.15, 29.62, 30.06]),
    (21, [28.16, 28.64, 29.19, 29.69, 30.16]),
    (24, [28.04, 28.51, 29.07, 29.60, 30.02]),
    (30, [27.98, 28.47, 29.12, 29.74, 30.19]),
    (36, [27.76, 28.42, 29.09, 29.76, 30.33]),
    (42, [27.79, 28.53, 29.29, 30.00, 30.54]),
    (48, [27.62, 28.42, 29.16, 29.93, 30.51]),
    (54, [27.33, 28.23, 29.11, 29.93, 30.57]),
    (60, [27.30, 28.29, 29.21, 30.10, 30.78]),
    (66, [27.11, 28.34, 29.38, 30.30, 31.00]),
    (72, [26.81, 28.22, 29.40, 30.35, 31.03]),
];

#[allow(dead_code)]
const V_KNOTS_GENERALIST_PAR: [(i64, [f32; 5]); 14] = [
    (1, [35.66, 35.81, 36.00, 36.32, 36.64]),
    (6, [35.50, 35.69, 35.94, 36.25, 36.59]),
    (12, [35.46, 35.69, 35.97, 36.28, 36.62]),
    (18, [35.35, 35.62, 35.96, 36.31, 36.68]),
    (21, [35.31, 35.66, 35.99, 36.32, 36.68]),
    (24, [35.27, 35.62, 35.99, 36.35, 36.73]),
    (30, [35.08, 35.43, 35.86, 36.22, 36.61]),
    (36, [35.12, 35.53, 35.99, 36.42, 36.85]),
    (42, [35.06, 35.52, 35.99, 36.45, 36.89]),
    (48, [35.10, 35.56, 36.07, 36.59, 37.07]),
    (54, [34.84, 35.33, 35.86, 36.43, 36.86]),
    (60, [35.13, 35.61, 36.21, 36.78, 37.25]),
    (66, [34.69, 35.19, 35.80, 36.39, 36.89]),
    (72, [35.06, 35.54, 36.22, 36.80, 37.34]),
];

#[cfg(test)]
fn ordinal_pct(n: i64) -> String {
    let mod100 = n % 100;
    let suf = if (11..=13).contains(&mod100) {
        "th"
    } else {
        match n % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        }
    };
    format!("{n}{suf}")
}

fn interpolate_v_quantiles(knots: &[(i64, [f32; 5])], turn: i64) -> [f32; 5] {
    if turn <= knots[0].0 {
        return knots[0].1;
    }
    let last = knots[knots.len() - 1];
    if turn >= last.0 {
        return last.1;
    }
    for w in knots.windows(2) {
        let (t0, q0) = w[0];
        let (t1, q1) = w[1];
        if turn >= t0 && turn <= t1 {
            let alpha = (turn - t0) as f32 / (t1 - t0).max(1) as f32;
            let mut out = [0.0f32; 5];
            for i in 0..5 {
                out[i] = q0[i] + alpha * (q1[i] - q0[i]);
            }
            return out;
        }
    }
    last.1
}

/// Convert live Critic `V(s)` against calibrated `[p10, p25, p50, p75, p90]` into a smooth `1..=99` percentile.
pub fn estimate_v_percentile(v: f32, q: [f32; 5]) -> i64 {
    let [p10, p25, p50, p75, p90] = q;
    let pct = if v <= p10 {
        let step = (p25 - p10).max(0.05);
        10.0 - ((p10 - v) / step) * 10.0
    } else if v <= p25 {
        10.0 + ((v - p10) / (p25 - p10).max(0.05)) * 15.0
    } else if v <= p50 {
        25.0 + ((v - p25) / (p50 - p25).max(0.05)) * 25.0
    } else if v <= p75 {
        50.0 + ((v - p50) / (p75 - p50).max(0.05)) * 25.0
    } else if v <= p90 {
        75.0 + ((v - p75) / (p90 - p75).max(0.05)) * 15.0
    } else {
        let step = (p90 - p75).max(0.05);
        90.0 + ((v - p90) / step) * 9.0
    };
    (pct.round() as i64).clamp(1, 99)
}

/// Build a clean Parent-Farming run status checkpoint (G1 win count, 600+/1100+ spark stat
/// thresholds, SP, and optional informational Critic `V(s)`). Never emits Ace-mode `DOOR?` /
/// `Bottom X%` alerts because Parent runs intentionally trade training turns for G1 sparks/SP.
pub fn evaluate_parent_run_pace(
    state: &J,
    turn: i64,
    v_opt: Option<f32>,
) -> Option<gemini::PaceCheckpoint> {
    if turn < 1 {
        return None;
    }
    let chara = state.get("chara_info")?;
    let stats = [
        j_i64(chara.get("speed")),
        j_i64(chara.get("stamina")),
        j_i64(chara.get("power")),
        j_i64(chara.get("guts")),
        j_i64(chara.get("wiz")),
    ];
    let g1_wins = count_g1_wins(state);
    let ge600 = stats.iter().filter(|&&s| s >= 600).count();
    let ge1100 = stats.iter().filter(|&&s| s >= 1100).count();
    let sp = j_i64(chara.get("skill_point"));
    let headline = if ge1100 > 0 {
        format!("PARENT · {g1_wins} G1 · {ge600}/5 600+ ({ge1100} 1100+)")
    } else {
        format!("PARENT · {g1_wins} G1 · {ge600}/5 600+")
    };
    let detail = match v_opt.filter(|v| v.is_finite()) {
        Some(v) => format!("SP {sp} · V {v:.2}"),
        None => format!("SP {sp}"),
    };
    Some(gemini::PaceCheckpoint {
        checkpoint_turn: turn,
        label: format!("T{turn}"),
        verdict: "parent".into(),
        headline,
        detail,
        effective_gap: 0,
    })
}

/// Evaluate live Grand Masters run quality on ANY turn `1..=78` using the Trained RL NN's
/// Critic `V(s)` percentile curve + GucciRat's verified Junior structural brick ("Door") rules!
/// In `parent_farmer` mode, returns a clean `PARENT` status (G1 count & 600+ stats) with no
/// Ace-pace percentile or `DOOR?` alerts.
/// Falls back to `None` when non-GM or when `.bin` weights are not loaded (caller falls back to static pace).
pub fn evaluate_nn_run_pace(
    state: &J,
    scen_id: i64,
    turn: i64,
    cfg: &SweepyConfig,
) -> Option<gemini::PaceCheckpoint> {
    if scen_id != 5 || turn < 1 || turn > 78 {
        return None;
    }
    // Never evaluate Critic V(s) mid-event (e.g. "Training Level Up", "The Right Path", "New Year's")
    // before event rewards & the clean turn board have resolved — avoids false Bottom-1% PACE alerts!
    let is_event = state
        .get("unchecked_event_array")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if is_event {
        return None;
    }
    let chara = state.get("chara_info")?;
    let card_id = j_i64(chara.get("card_id"));
    let mode_parent = cfg.mode == "parent_farmer";
    let want_key = resolve_profile_key(&cfg.nn_model_profile, card_id, mode_parent);
    let model_and_key = if let Some(m) = load_cached_model(want_key) {
        Some((m, want_key))
    } else {
        let fb = if want_key == "satono_cm24" { "generalist" } else { "satono_cm24" };
        load_cached_model(fb).map(|m| (m, fb))
    };

    if mode_parent {
        let Some((model, used_key)) = model_and_key else {
            let has_cmds = state
                .get("home_info")
                .and_then(|h| h.get("command_info_array"))
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false);
            if !has_cmds {
                return None;
            }
            return evaluate_parent_run_pace(state, turn, None);
        };
        let (eff_targets, eff_goddess, eff_red_anchors, eff_mode_parent) =
            effective_nn_goals(used_key, true, cfg);
        let sched_pid = scheduled_race_for_turn(state, turn, cfg).ok().flatten();
        let vol_races = gemini::available_voluntary_races_for_mode(state, turn, true);
        let best_vol_grade = vol_races
            .first()
            .map(|r| match r.grade.as_str() {
                "G1" => 1.0f32,
                "G2" => 0.66f32,
                "G3" => 0.33f32,
                _ => 0.0f32,
            })
            .unwrap_or(0.0);
        let goal_urg = gemini::evaluate_goal_race_urgency(state, turn);
        let urgent_goal_race = goal_urg
            .as_ref()
            .map(|u| u.must_race_now || u.prefer_race_now)
            .unwrap_or(false);
        let (obs, mask) = extract_obs_and_mask(
            state,
            turn,
            eff_targets,
            eff_goddess,
            eff_red_anchors,
            eff_mode_parent,
            sched_pid.is_some() || urgent_goal_race,
            best_vol_grade,
        );
        let has_live_board = (0..5).any(|f| mask[f]) || obs[14] > 0.5;
        if !has_live_board {
            return None;
        }
        let v = model.forward(&obs, &mask).value;
        return evaluate_parent_run_pace(state, turn, Some(v));
    }

    let (model, used_key) = model_and_key?;

    let (eff_targets, eff_goddess, eff_red_anchors, eff_mode_parent) =
        effective_nn_goals(used_key, mode_parent, cfg);
    let sched_pid = scheduled_race_for_turn(state, turn, cfg).ok().flatten();
    let vol_races = gemini::available_voluntary_races_for_mode(state, turn, mode_parent);
    let best_vol_grade = vol_races
        .first()
        .map(|r| match r.grade.as_str() {
            "G1" => 1.0f32,
            "G2" => 0.66f32,
            "G3" => 0.33f32,
            _ => 0.0f32,
        })
        .unwrap_or(0.0);
    let goal_urg = gemini::evaluate_goal_race_urgency(state, turn);
    let urgent_goal_race = goal_urg
        .as_ref()
        .map(|u| u.must_race_now || u.prefer_race_now)
        .unwrap_or(false);
    let (obs, mask) = extract_obs_and_mask(
        state,
        turn,
        eff_targets,
        eff_goddess,
        eff_red_anchors,
        eff_mode_parent,
        sched_pid.is_some() || urgent_goal_race,
        best_vol_grade,
    );
    // Only evaluate Critic V(s) on live Home / mandatory-race boards (skip empty `(+0)` event/transition
    // packets so V(s) never flickers to a false low percentile mid-event!).
    let has_live_board = (0..5).any(|f| mask[f]) || obs[14] > 0.5;
    if !has_live_board {
        return None;
    }

    let out = model.forward(&obs, &mask);
    let v = out.value;

    let knots = if used_key == "satono_cm24" {
        &V_KNOTS_SATONO_ACE
    } else {
        &V_KNOTS_GENERALIST_ACE
    };
    let q = interpolate_v_quantiles(knots, turn);
    let pct = estimate_v_percentile(v, q);
    let p50 = q[2];
    let dv = v - p50;

    // Inspect structural Junior indicators (Ancestors unlock, bonded support cards, total Goddess bursts)
    let anc = gemini::detect_ancestors_state(state);
    let has_anc_in_deck = anc.partner_pos.is_some();
    let pyr = parse_gm_pyramid_obs(state);
    let total_bursts = pyr.levels[0] + pyr.levels[1] + pyr.levels[2];
    let mut non_anc_cards = 0usize;
    let mut bonded_ge80 = 0usize;
    if let Some(arr) = chara.get("evaluation_info_array").and_then(|v| v.as_array()) {
        for row in arr {
            let pid = j_i64(row.get("target_id")).max(j_i64(row.get("training_partner_id")));
            if (1..=6).contains(&pid) && anc.partner_pos != Some(pid) {
                non_anc_cards += 1;
                if j_i64(row.get("evaluation")) >= 80 {
                    bonded_ge80 += 1;
                }
            }
        }
    }

    // 1) Junior Structural Brick ("Door") Checks (GucciRat VOD rules, Ace mode only):
    //    - Ancestors still un-unlocked past T20 (T21..=25)
    //    - Poor bonds (<=1 card >=80) AND <2 bursts by T23..=25
    let mut brick_reason: Option<String> = None;
    if !mode_parent && (21..=25).contains(&turn) {
        if has_anc_in_deck && !anc.outing_unlocked {
            brick_reason = Some(format!("Ancestors un-unlocked T{turn}"));
        } else if turn >= 23 && non_anc_cards >= 4 && bonded_ge80 <= 1 && total_bursts < 2 {
            brick_reason = Some(format!("Bond {bonded_ge80}/{non_anc_cards} & {total_bursts} bursts"));
        }
    }

    // Compact 1-line readout (no duplicate Goddess counts, no noisy Pre-Debut warnings, clean % formatting)
    let (verdict, headline, detail) = if let Some(ref br) = brick_reason {
        (
            "restart",
            format!("DOOR? {br}"),
            format!("V {v:.2} ({dv:+.2}) · {pct}%"),
        )
    } else if turn < 15 {
        (
            "early",
            format!("Run: Early (T{turn})"),
            format!("V {v:.2} ({dv:+.2}) · Bond {bonded_ge80}/{non_anc_cards}"),
        )
    } else if turn >= 69 {
        let tier = if pct >= 80 {
            ("ahead", format!("Run: Top {}% HIGH-ROLL", (100 - pct).max(1)))
        } else if pct >= 35 {
            ("on_track", format!("Run: {pct}%"))
        } else {
            ("behind", format!("Run: {pct}% (Low-Roll)"))
        };
        (tier.0, tier.1, format!("V {v:.2} ({dv:+.2})"))
    } else if (36..=68).contains(&turn) && pct <= 12 {
        (
            "restart",
            format!("DOOR? Bottom {pct}%"),
            format!("V {v:.2} ({dv:+.2} vs p50 {p50:.1})"),
        )
    } else if pct >= 80 {
        (
            "ahead",
            format!("Run: Top {}% HIGH-ROLL", (100 - pct).max(1)),
            format!("V {v:.2} ({dv:+.2}) · Bond {bonded_ge80}/{non_anc_cards}"),
        )
    } else if pct <= 25 {
        (
            "behind",
            format!("Run: {pct}% (Below Pace)"),
            format!("V {v:.2} ({dv:+.2}) · Bond {bonded_ge80}/{non_anc_cards}"),
        )
    } else {
        (
            "on_track",
            format!("Run: {pct}%"),
            format!("V {v:.2} ({dv:+.2}) · Bond {bonded_ge80}/{non_anc_cards}"),
        )
    };

    Some(gemini::PaceCheckpoint {
        checkpoint_turn: turn,
        label: format!("T{turn}"),
        verdict: verdict.into(),
        headline,
        detail,
        effective_gap: pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_real_exported_gmev_weights_if_present_and_runs_inference() {
        let candidates = [
            PathBuf::from(r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v20\satono_cm24\gm_ev_weights.bin"),
            PathBuf::from(r"C:\Users\fortr\umamusume-sweepy\gm_rl\checkpoints_v19\satono_cm24\gm_ev_weights.bin"),
        ];
        let Some(p) = candidates.into_iter().find(|p| p.is_file()) else {
            return;
        };
        let m = GmevModel::load_file(&p).expect("load satono_cm24 GMEV");
        assert!(m.version == 1 || m.version == 2);
        assert!(m.hidden_dim >= 256);
        assert!(m.num_blocks >= 2);
        let obs = [0.5f32; OBS_DIM];
        let mask = [true, true, true, true, true, true, false, true, false, false, false];
        let out = m.forward(&obs, &mask);
        assert!(out.value.is_finite());
        assert!(out.v_std.is_finite() && out.v_std >= VAL_STD_MIN && out.v_std <= VAL_STD_MAX);
        assert!(mask[out.best_action]);
        let p_sum: f32 = out.probs.iter().sum();
        assert!((p_sum - 1.0).abs() < 1e-4);
    }

    fn build_synthetic_gmev(
        version: u32,
        hidden_dim: usize,
        num_blocks: usize,
        flags: u32,
        pi_bias: [f32; NUM_ACTIONS],
        v_bias: &[f32],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GMEV_MAGIC);
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&(OBS_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(NUM_ACTIONS as u32).to_le_bytes());
        buf.extend_from_slice(&(hidden_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(num_blocks as u32).to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());

        let push_f32s = |b: &mut Vec<u8>, n: usize, val: f32| {
            for _ in 0..n {
                b.extend_from_slice(&val.to_le_bytes());
            }
        };
        let push_trunk = |b: &mut Vec<u8>, scale: f32| {
            push_f32s(b, hidden_dim * OBS_DIM, scale); // in_w
            push_f32s(b, hidden_dim, 0.0);             // in_b
            push_f32s(b, hidden_dim, 1.0);             // in_ln_w
            push_f32s(b, hidden_dim, 0.0);             // in_ln_b
            for _ in 0..num_blocks {
                push_f32s(b, hidden_dim, 1.0);                 // ln_w
                push_f32s(b, hidden_dim, 0.0);                 // ln_b
                push_f32s(b, hidden_dim * hidden_dim, 0.01);   // fc1_w
                push_f32s(b, hidden_dim, 0.0);                 // fc1_b
                push_f32s(b, hidden_dim * hidden_dim, 0.01);   // fc2_w
                push_f32s(b, hidden_dim, 0.0);                 // fc2_b
            }
            push_f32s(b, hidden_dim, 1.0); // out_ln_w
            push_f32s(b, hidden_dim, 0.0); // out_ln_b
        };

        push_f32s(&mut buf, OBS_DIM, 0.0); // obs_mean
        push_f32s(&mut buf, OBS_DIM, 1.0); // obs_std
        push_trunk(&mut buf, 0.02);        // actor trunk
        push_f32s(&mut buf, NUM_ACTIONS * hidden_dim, 0.0); // pi_w = 0 -> logits == pi_bias
        for &b in &pi_bias {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        if version == 2 {
            push_trunk(&mut buf, -0.03); // distinct critic trunk
        }
        let v_out = if (flags & GMEV_FLAG_DIST_VALUE) != 0 { 2 } else { 1 };
        assert_eq!(v_bias.len(), v_out);
        push_f32s(&mut buf, v_out * hidden_dim, 0.0); // v_w = 0 -> v_raw == v_bias
        for &b in v_bias {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        buf
    }

    #[test]
    fn loads_and_runs_both_synthetic_gmev_v1_and_v2_distributional_models() {
        let mut pi_bias = [0.0f32; NUM_ACTIONS];
        pi_bias[4] = 3.5; // prefer train_wit (action 4)
        let obs = [0.25f32; OBS_DIM];
        let mask = [true, true, true, true, true, true, false, false, false, false, false];

        // 1) Synthetic GMEV v1 (shared trunk, scalar value)
        let bytes_v1 = build_synthetic_gmev(1, 16, 2, 0, pi_bias, &[27.25]);
        assert_eq!(
            bytes_v1.len(),
            GmevModel::expected_byte_len(16, 2, 1, 0).unwrap()
        );
        let m1 = GmevModel::from_bytes(&bytes_v1).expect("load synthetic GMEV v1");
        assert_eq!(m1.version, 1);
        assert!(!m1.distributional_value());
        assert!(m1.critic.is_none());
        let out1: NnEvalResult = m1.forward(&obs, &mask);
        assert_eq!(out1.best_action, 4);
        assert!((out1.value - 27.25).abs() < 1e-5);
        assert!((out1.v_std - DEFAULT_V1_V_STD).abs() < 1e-5);

        // 2) Synthetic GMEV v2 (separate Actor & Critic trunks + distributional value head)
        let raw_std = 1.85f32;
        let expected_std = (softplus(raw_std) + VAL_STD_MIN).clamp(VAL_STD_MIN, VAL_STD_MAX);
        let bytes_v2 = build_synthetic_gmev(2, 16, 2, GMEV_FLAG_DIST_VALUE, pi_bias, &[31.5, raw_std]);
        assert_eq!(
            bytes_v2.len(),
            GmevModel::expected_byte_len(16, 2, 2, GMEV_FLAG_DIST_VALUE).unwrap()
        );
        let m2 = GmevModel::from_bytes(&bytes_v2).expect("load synthetic GMEV v2");
        assert_eq!(m2.version, 2);
        assert!(m2.distributional_value());
        assert!(m2.critic.is_some());
        let out2 = m2.forward(&obs, &mask);
        assert_eq!(out2.best_action, 4);
        assert!((out2.value - 31.5).abs() < 1e-5);
        assert!((out2.v_std - expected_std).abs() < 1e-5);

        // Verify clamping on extreme negative/positive raw_std
        let bytes_lo = build_synthetic_gmev(2, 8, 1, GMEV_FLAG_DIST_VALUE, pi_bias, &[10.0, -50.0]);
        let out_lo = GmevModel::from_bytes(&bytes_lo).unwrap().forward(&obs, &mask);
        assert!((out_lo.v_std - VAL_STD_MIN).abs() < 1e-6);

        let bytes_hi = build_synthetic_gmev(2, 8, 1, GMEV_FLAG_DIST_VALUE, pi_bias, &[10.0, 50.0]);
        let out_hi = GmevModel::from_bytes(&bytes_hi).unwrap().forward(&obs, &mask);
        assert!((out_hi.v_std - VAL_STD_MAX).abs() < 1e-6);

        // Unknown flags must be rejected cleanly
        let mut bad_flags = bytes_v2.clone();
        bad_flags[24..28].copy_from_slice(&2u32.to_le_bytes());
        assert!(GmevModel::from_bytes(&bad_flags).is_err());
    }

    #[test]
    fn parity_fixes_rainbow_over_1200_ancestors_unbonded_and_gm_race_consec() {
        // 1) Stat > 1200 halved gains: Kitasan (30028 SPD, bond=95) + Fukukitaru (30078 SPD, bond=85)
        //    on SPD (fac 0) with cur_speed=1350 and halved primary gain=+16 (< 22!) + Ancestors (30137)
        //    with Passion active (effect_id=102), bond=55, is_outing=1 (unlocked!).
        //    Also Super Creek (30016 STA, bond=90) off-specialty on POW (fac 2) with gain=+28!
        let mut st = mk_satono_state(62, 120_000, 14);
        st["chara_info"]["speed"] = json!(1350);
        st["chara_info"]["chara_effect_id_array"] = json!([102]); // Ancestors Passion active!
        st["chara_info"]["support_card_array"] = json!([
            {"position": 1, "support_card_id": 30028}, // Kitasan SPD
            {"position": 2, "support_card_id": 30078}, // Fukukitaru SPD
            {"position": 3, "support_card_id": 30016}, // Super Creek STA
            {"position": 4, "support_card_id": 30127}, // Special Week STA
            {"position": 5, "support_card_id": 30134}, // Mejiro Ramonu WIT
            {"position": 6, "support_card_id": 30137}  // Progenitors Group
        ]);
        st["chara_info"]["evaluation_info_array"] = json!([
            {"target_id": 1, "evaluation": 95},
            {"target_id": 2, "evaluation": 85},
            {"target_id": 3, "evaluation": 90},
            {"target_id": 4, "evaluation": 75},
            {"target_id": 5, "evaluation": 85},
            {"target_id": 6, "evaluation": 55, "is_outing": 1, "story_step": 1}
        ]);
        st["home_info"]["command_info_array"] = json!([
            {"command_id": 101, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1, 2, 6],
             "params_inc_dec_info_array": [{"target_type": 1, "value": 16}, {"target_type": 10, "value": -20}]},
            {"command_id": 102, "is_enable": 1, "failure_rate": 0, "training_partner_array": [3],
             "params_inc_dec_info_array": [{"target_type": 3, "value": 28}, {"target_type": 10, "value": -20}]},
            {"command_id": 105, "is_enable": 1, "failure_rate": 0, "training_partner_array": [4],
             "params_inc_dec_info_array": [{"target_type": 2, "value": 25}, {"target_type": 10, "value": -20}]},
            {"command_id": 401, "is_enable": 1}
        ]);
        let (obs, _) = extract_obs_and_mask(&st, 62, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        // SPD (fac 0): Kitasan (rainbow) + Fukukitaru (rainbow) + Ancestors Passion (+1 rainbow) = 3 rainbows!
        assert!((obs[72 + 11] - 3.0 / 3.0).abs() < 1e-5, "Expected 3 rainbows on SPD >1200, got {}", obs[72 + 11] * 3.0);
        // Ancestors has bond=55 (<80) BUT outing_unlocked=true -> unbonded_partners on SPD MUST be 0!
        assert_eq!(obs[72 + 9], 0.0, "Unlocked Ancestors with bond<80 must NOT count as unbonded!");
        // POW (fac 2): Super Creek (STA card, bond=90) off-specialty -> 0 rainbows even with +28 gain!
        assert_eq!(obs[72 + 2 * 16 + 11], 0.0, "Off-specialty bonded STA card on POW must have 0 rainbows!");
        // STA (fac 1): Special Week (STA card, bond=75 < 80) -> 0 rainbows, 1 unbonded!
        assert_eq!(obs[72 + 16 + 11], 0.0, "Unbonded STA card on STA must have 0 rainbows!");
        assert!((obs[72 + 16 + 9] - 1.0 / 5.0).abs() < 1e-5);

        // 2) Active Yellow Wisdom with 3 non-Ancestors + Ancestors on SPD -> 4 rainbows (NO .min(3) cap!)
        //    AND locked Ancestors (is_outing=0, bond=85) counts as unbonded!
        st["chara_info"]["chara_effect_id_array"] = json!([]);
        st["chara_info"]["evaluation_info_array"] = json!([
            {"target_id": 1, "evaluation": 60},
            {"target_id": 3, "evaluation": 60},
            {"target_id": 5, "evaluation": 60},
            {"target_id": 6, "evaluation": 85, "is_outing": 0, "story_step": 0}
        ]);
        st["venus_data_set"]["venus_spirit_active_effect_info_array"] = json!([{"chara_id": 9042}]);
        st["home_info"]["command_info_array"] = json!([
            {"command_id": 101, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1, 3, 5, 6],
             "params_inc_dec_info_array": [{"target_type": 1, "value": 40}, {"target_type": 10, "value": -20}]}
        ]);
        let (obs_y4, _) = extract_obs_and_mask(&st, 62, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        assert!((obs_y4[72 + 11] - 4.0 / 3.0).abs() < 1e-5, "Yellow + 3 cards + Ancestors must be uncapped 4/3, got {}", obs_y4[72 + 11]);
        assert!((obs_y4[72 + 9] - 4.0 / 5.0).abs() < 1e-5, "Locked Ancestors (bond=85, is_outing=0) must count as unbonded!");

        // 3) consecutive_races_before excludes GM scenario races (pid >= 2000) on T24/T48/T72!
        let mut st_gm = mk_satono_state(25, 8000, 20);
        st_gm["race_history"] = json!([
            {"turn": 23, "program_id": 625, "result_rank": 1},
            {"turn": 24, "program_id": 2801, "result_rank": 1}
        ]);
        assert_eq!(gemini::consecutive_races_before(&st_gm, 25), 0);
        let (obs_t25, mask_t25) = extract_obs_and_mask(&st_gm, 25, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.66);
        assert_eq!(obs_t25[8], 0.0);
        assert!(mask_t25[9], "T24 GM Growth Race (pid=2801) must NOT block voluntary races on T25!");

        // 4) SweepyConfig serde defaults include UmaAi search knobs
        let cfg_empty: SweepyConfig = serde_json::from_str("{}").expect("deserialize empty SweepyConfig");
        assert!(cfg_empty.search_enabled);
        assert_eq!(cfg_empty.search_rollouts, 768);
        assert_eq!(cfg_empty.search_depth, 5);
        assert_eq!(cfg_empty.search_threads, 8);
        assert!((cfg_empty.radical_factor - 0.35).abs() < 1e-9);
    }

    #[test]
    fn resolve_profile_auto_picks_satono_for_106702_ace_and_generalist_for_parent() {
        assert_eq!(resolve_profile_key("auto", 106702, false), "satono_cm24");
        assert_eq!(resolve_profile_key("auto", 106702, true), "generalist");
        assert_eq!(resolve_profile_key("auto", 100401, false), "generalist");
        assert_eq!(resolve_profile_key("generalist", 106702, false), "generalist");
        assert_eq!(resolve_profile_key("satono_cm24", 100401, false), "satono_cm24");
    }

    fn mk_satono_state(turn: i64, fans: i64, wit_gain: i64) -> J {
        json!({
            "chara_info": {
                "card_id": 106702,
                "turn": turn,
                "scenario_id": 5,
                "playing_state": 1,
                "vital": 72,
                "max_vital": 100,
                "motivation": 5,
                "fans": fans,
                "skill_point": 686,
                "speed": 420,
                "stamina": 320,
                "power": 480,
                "guts": 210,
                "wiz": 350,
                "max_speed": 1500,
                "max_stamina": 1400,
                "max_power": 1400,
                "max_guts": 1300,
                "max_wiz": 1300,
                "proper_ground_turf": 7,
                "proper_ground_dirt": 1,
                "proper_distance_short": 1,
                "proper_distance_mile": 5,
                "proper_distance_middle": 7,
                "proper_distance_long": 7,
                "proper_running_style_nige": 2,
                "proper_running_style_senko": 7,
                "proper_running_style_sashi": 7,
                "proper_running_style_oikomi": 4,
                "support_card_array": [{"position": 6, "support_card_id": 30137}],
                "evaluation_info_array": [{"target_id": 6, "evaluation": 80, "is_outing": 1, "story_step": 1}],
                "chara_effect_id_array": []
            },
            "home_info": {
                "command_info_array": [
                    {"command_id": 101, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1],
                     "params_inc_dec_info_array": [{"target_type": 1, "value": 24}, {"target_type": 10, "value": -20}]},
                    {"command_id": 105, "is_enable": 1, "failure_rate": 0, "training_partner_array": [2],
                     "params_inc_dec_info_array": [{"target_type": 2, "value": 20}, {"target_type": 10, "value": -20}]},
                    {"command_id": 102, "is_enable": 1, "failure_rate": 0, "training_partner_array": [],
                     "params_inc_dec_info_array": [{"target_type": 3, "value": 18}, {"target_type": 10, "value": -20}]},
                    {"command_id": 103, "is_enable": 1, "failure_rate": 0, "training_partner_array": [],
                     "params_inc_dec_info_array": [{"target_type": 4, "value": 17}, {"target_type": 10, "value": -20}]},
                    {"command_id": 106, "is_enable": 1, "failure_rate": 0, "training_partner_array": [3, 4],
                     "params_inc_dec_info_array": [{"target_type": 5, "value": wit_gain}, {"target_type": 10, "value": 5}]},
                    {"command_id": 701, "is_enable": 1},
                    {"command_id": 301, "is_enable": 1},
                    {"command_id": 390, "is_enable": 1},
                    {"command_id": 401, "is_enable": 1}
                ]
            },
            "venus_data_set": {
                "venus_spirit_active_effect_info_array": [],
                "spirit_info_array": []
            },
            "race_history": []
        })
    }

    #[test]
    fn satono_fan_guard_prevents_satsuki_sho_failure() {
        let cfg = SweepyConfig::default();

        // T24 with 1,321 fans (Satsuki Sho at T31 needs 4,500): normal board (+46 Wit) -> takes G1 Hopeful Stakes (625)!
        let st_t24 = mk_satono_state(24, 1321, 46);
        let urg24 = gemini::evaluate_goal_race_urgency(&st_t24, 24).expect("T24 fan urgency");
        assert_eq!(urg24.deadline_turn, 31);
        assert_eq!(urg24.target_fans, 4500);
        assert_eq!(urg24.recommended_race.program_id, 625);
        assert!(urg24.prefer_race_now);
        let dec24 = local_ev::decide(&st_t24, 5, 24, &cfg);
        assert_eq!(dec24.decision["op"], "race_macro");
        assert_eq!(dec24.decision["params"]["program_id"], 625);

        // T24 with a monster +65 Wit training: still has backup turns -> allows monster training!
        let st_t24_big = mk_satono_state(24, 1321, 65);
        let dec24_big = local_ev::decide(&st_t24_big, 5, 24, &cfg);
        assert_ne!(dec24_big.decision["op"], "race_macro");

        // T29 with 2,558 fans (0 backup turns left before T31 Satsuki Sho!): HARD FORCES G2 Yayoi Sho (169) even over +70 Wit!
        let st_t29 = mk_satono_state(29, 2558, 70);
        let urg29 = gemini::evaluate_goal_race_urgency(&st_t29, 29).expect("T29 must-race urgency");
        assert!(urg29.must_race_now);
        assert_eq!(urg29.eligible_future_turns, 0);
        assert_eq!(urg29.recommended_race.program_id, 169);
        let dec29 = local_ev::decide(&st_t29, 5, 29, &cfg);
        assert_eq!(dec29.decision["op"], "race_macro");
        assert_eq!(dec29.decision["params"]["program_id"], 169);
        let dec29_nn = decide(&st_t29, 5, 29, &cfg);
        assert_eq!(dec29_nn.decision["op"], "race_macro");
        assert_eq!(dec29_nn.decision["params"]["program_id"], 169);

        // T29 once fans >= 4,500 (e.g. 8,321 after winning Hopeful Stakes): NO urgency!
        let st_t29_ok = mk_satono_state(29, 8321, 46);
        assert!(gemini::evaluate_goal_race_urgency(&st_t29_ok, 29).is_none());

        // Filter check: at T29 with only 1,000 fans (< 1,750 needed for Yayoi Sho), Yayoi Sho is NOT listed as eligible!
        let st_t29_poor = mk_satono_state(29, 1000, 20);
        let races_poor = gemini::available_voluntary_races(&st_t29_poor, 29);
        assert!(!races_poor.iter().any(|r| r.program_id == 169));

        // Lost Junior Make Debut (T12 rank 2): graded races are locked until a Maiden Race win!
        // Winning T24 GM Growth Race (pid=2801 >= 2000) must NOT clear Maiden status!
        let mut st_maiden = mk_satono_state(25, 1389, 25);
        st_maiden["race_history"] = json!([
            {"turn": 12, "program_id": 1067, "result_rank": 2},
            {"turn": 24, "program_id": 2801, "result_rank": 1}
        ]);
        assert!(gemini::needs_maiden_win(&st_maiden, 25));
        let m_races = gemini::available_voluntary_races(&st_maiden, 25);
        assert_eq!(m_races.len(), 1);
        assert_eq!(m_races[0].grade, "Maiden");
        let m_urg = gemini::evaluate_goal_race_urgency(&st_maiden, 25).expect("Maiden urgency");
        assert!(m_urg.must_race_now);
        assert_eq!(m_urg.recommended_race.grade, "Maiden");

        // Once a Maiden Race (pid=223 < 2000) is won, Maiden clears and graded races unlock!
        st_maiden["race_history"] = json!([
            {"turn": 12, "program_id": 1067, "result_rank": 2},
            {"turn": 24, "program_id": 2801, "result_rank": 1},
            {"turn": 25, "program_id": 223, "result_rank": 1}
        ]);
        assert!(!gemini::needs_maiden_win(&st_maiden, 27));
        let post_m = gemini::available_voluntary_races(&st_maiden, 27);
        assert!(!post_m.iter().any(|r| r.grade == "Maiden"));
    }

    #[test]
    fn nn_v_percentile_and_junior_door_alert_work_cleanly() {
        let q = interpolate_v_quantiles(&V_KNOTS_SATONO_ACE, 48);
        assert_eq!(estimate_v_percentile(q[0], q), 10);
        assert_eq!(estimate_v_percentile(q[2], q), 50);
        assert_eq!(estimate_v_percentile(q[4], q), 90);
        assert!(estimate_v_percentile(q[0] - 0.8, q) <= 5);
        assert!(estimate_v_percentile(q[4] + 0.8, q) >= 95);

        assert_eq!(ordinal_pct(1), "1st");
        assert_eq!(ordinal_pct(2), "2nd");
        assert_eq!(ordinal_pct(3), "3rd");
        assert_eq!(ordinal_pct(11), "11th");
        assert_eq!(ordinal_pct(21), "21st");

        // If v5 Satono weights exist on disk, verify live evaluate_nn_run_pace detects T22 Ancestors un-unlocked Door!
        let mut st = mk_satono_state(22, 1321, 20);
        st["chara_info"]["evaluation_info_array"] = json!([
            {"target_id": 6, "evaluation": 25, "is_outing": 0, "story_step": 0}
        ]);
        let cfg = SweepyConfig::default();
        if let Some(cp) = evaluate_nn_run_pace(&st, 5, 22, &cfg) {
            assert_eq!(cp.verdict, "restart");
            assert!(cp.headline.contains("DOOR?"));
            assert!(cp.headline.contains("Ancestors"));
        }

        // Empty non-Home event frame (no command_info_array) must return None so UI preserves last valid V(s)!
        let mut st_ev = mk_satono_state(22, 1321, 20);
        st_ev["home_info"]["command_info_array"] = json!([]);
        assert!(evaluate_nn_run_pace(&st_ev, 5, 22, &cfg).is_none());

        // v6 Mask check #1: Active Blue (9041) or Yellow (9042) Wisdom masks out Rest/Outing/Infirmary/Race!
        let mut st_blue = mk_satono_state(65, 250_000, 20);
        st_blue["venus_data_set"]["venus_spirit_active_effect_info_array"] = json!([{"chara_id": 9041}]);
        let (_obs_b, mask_b) = extract_obs_and_mask(&st_blue, 65, [1480, 1200, 1200, 900, 1180], [5, 4, 3], true, false, false, 1.0);
        assert!(mask_b[0] && mask_b[1] && mask_b[4]);
        assert!(!mask_b[5] && !mask_b[6] && !mask_b[7] && !mask_b[8] && !mask_b[9]);

        // v6 Mask check #2: 2 consecutive prior races (T67 + T68) masks out voluntary Race on T69!
        let mut st_c2 = mk_satono_state(69, 250_000, 20);
        st_c2["race_history"] = json!([{"turn": 67, "result_rank": 1}, {"turn": 68, "result_rank": 1}]);
        let (_obs_c2, mask_c2) = extract_obs_and_mask(&st_c2, 69, [1480, 1200, 1200, 900, 1180], [5, 4, 3], true, false, false, 1.0);
        assert!(!mask_c2[9], "3rd consecutive voluntary race must be masked out!");

        // Active Yellow burst with stale 8/8 spirit_info_array + Reporter (103) on Wit + 2 unbonded cards on Speed:
        // must clear bottom_count/slot1/slot5 to 0, NOT count Reporter 103 as a support partner,
        // and encode both non-Ancestors cards on Speed as forced Yellow rainbows!
        let mut st_yel = mk_satono_state(16, 1321, 10);
        st_yel["venus_data_set"]["venus_spirit_active_effect_info_array"] = json!([{"chara_id": 9042}]);
        st_yel["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 17}, {"spirit_num": 2, "spirit_id": 17},
            {"spirit_num": 3, "spirit_id": 17}, {"spirit_num": 4, "spirit_id": 17},
            {"spirit_num": 5, "spirit_id": 17}, {"spirit_num": 6, "spirit_id": 17},
            {"spirit_num": 7, "spirit_id": 17}, {"spirit_num": 8, "spirit_id": 17},
            {"spirit_num": 15, "spirit_id": 9042}
        ]);
        st_yel["home_info"]["command_info_array"] = json!([
            {"command_id": 101, "is_enable": 1, "failure_rate": 1, "training_partner_array": [1, 4],
             "params_inc_dec_info_array": [{"target_type": 1, "value": 32}, {"target_type": 3, "value": 11}, {"target_type": 30, "value": 16}, {"target_type": 10, "value": -19}]},
            {"command_id": 106, "is_enable": 1, "failure_rate": 0, "training_partner_array": [103],
             "params_inc_dec_info_array": [{"target_type": 1, "value": 2}, {"target_type": 5, "value": 10}, {"target_type": 30, "value": 6}, {"target_type": 10, "value": 5}]},
            {"command_id": 401, "is_enable": 1}
        ]);
        let (obs_y, mask_y) = extract_obs_and_mask(&st_yel, 16, [1500, 1200, 1200, 900, 1200], [5, 3, 3], true, false, false, 0.33);
        assert_eq!(obs_y[58], 0.0, "Active burst must clear stale 8/8 bottom_count to 0!");
        assert_eq!(obs_y[61], 1.0, "Active Yellow one-hot must be set");
        assert!(obs_y[65..71].iter().all(|&v| v == 0.0), "Active burst must clear stale slot1/slot5!");
        assert!((obs_y[72 + 11] - 2.0 / 3.0).abs() < 1e-5, "Active Yellow must force 2 rainbows on Speed!");
        assert_eq!(obs_y[72 + 4 * 16 + 8], 0.0, "Reporter 103 must NOT be counted as a support partner on Wit!");
        assert!(!mask_y[9], "Active Yellow must mask voluntary races");

        // Active Red burst on non-mandatory voluntary race turn must ALSO clear 8/8 and mask voluntary Race!
        let mut st_red = st_yel.clone();
        st_red["venus_data_set"]["venus_spirit_active_effect_info_array"] = json!([{"chara_id": 9040}]);
        let (obs_r, mask_r) = extract_obs_and_mask(&st_red, 22, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.33);
        assert_eq!(obs_r[58], 0.0);
        assert_eq!(obs_r[59], 1.0);
        assert!(!mask_r[9], "Active Red Lv6 burst must mask non-emergency voluntary race!");
        // Active Red Lv6 pushes all effective facility levels to Lv5 (obs[31..36] == 1.0)
        assert!(obs_r[31..36].iter().all(|&v| (v - 1.0).abs() < 1e-5));

        // Regression test: live API appends Summer IDs 601..605 at level=5 in training_level_info_array
        // on EVERY turn. Non-Summer turns must NOT let 601..605 overwrite normal facility levels 101..106!
        let mut st_lv = mk_satono_state(10, 100, 10);
        st_lv["chara_info"]["training_level_info_array"] = json!([
            {"command_id": 101, "level": 2},
            {"command_id": 105, "level": 1},
            {"command_id": 102, "level": 1},
            {"command_id": 103, "level": 1},
            {"command_id": 106, "level": 3},
            {"command_id": 601, "level": 5},
            {"command_id": 602, "level": 5},
            {"command_id": 603, "level": 5},
            {"command_id": 604, "level": 5},
            {"command_id": 605, "level": 5}
        ]);
        let (obs_lv, _) = extract_obs_and_mask(&st_lv, 10, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        assert!((obs_lv[31] - 0.25).abs() < 1e-5, "SPD Lv2 should be 0.25, got {}", obs_lv[31]);
        assert!((obs_lv[32] - 0.00).abs() < 1e-5, "STA Lv1 should be 0.00, got {}", obs_lv[32]);
        assert!((obs_lv[35] - 0.50).abs() < 1e-5, "WIT Lv3 should be 0.50, got {}", obs_lv[35]);
        // Summer turn (T37) DOES use Lv5 across all 5 facilities
        let (obs_sum, _) = extract_obs_and_mask(&st_lv, 37, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        assert!(obs_sum[31..36].iter().all(|&v| (v - 1.0).abs() < 1e-5));

        // Regression test: satono_cm24 specialist normalizes [5, 3, 3] -> [5, 4, 3] to prevent
        // -10 sigma OOD shock on zero-variance obs[47] that previously inflated V(s) to Top 1%!
        let mut cfg_g = SweepyConfig::default();
        cfg_g.strategy_coach.blueprint.target_goddess_levels = [5, 3, 3];
        let (_, eff_g, _, _) = effective_nn_goals("satono_cm24", false, &cfg_g);
        assert_eq!(eff_g, [5, 4, 3]);
        let (_, eff_gen_g, _, _) = effective_nn_goals("generalist", false, &cfg_g);
        assert_eq!(eff_gen_g, [5, 3, 3]);

        // Parent Farmer mode promotes Stamina (1120) & Power (1120) to primary >=1000 targets
        // so both Generalist NN & MCTS push 1100+ STA/POW and win Kikuka Sho / Tenno Sho Spring.
        let mut cfg_p = SweepyConfig::default();
        cfg_p.strategy_coach.blueprint.target_stats = [1500, 1200, 1200, 900, 1180];
        let (eff_p_t, _, _, eff_p_mode) = effective_nn_goals("generalist", true, &cfg_p);
        assert!(eff_p_mode);
        assert_eq!(eff_p_t, [1100, 1120, 1120, 620, 800]);
    }

    #[test]
    fn v14_extracts_14_node_slate_bonuses_and_command_shard_stat_icons() {
        // 1) Mixed-color left-child inheritance: slot1 = Red WIT (5), slot2 = Blue STA (10)
        //    -> STA = +1, WIT = +1 + +3 = +4; visible command shard stat icons populated!
        let mut st = mk_satono_state(20, 1321, 20);
        st["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 5},
            {"spirit_num": 2, "spirit_id": 10}
        ]);
        st["venus_data_set"]["venus_spirit_command_info_array"] = json!([
            {"command_id": 101, "spirit_id": 1, "is_boost": 0},   // SPD fac: Red SPD
            {"command_id": 106, "spirit_id": 13, "is_boost": 1},  // WIT fac: Blue WIT 2x
            {"command_id": 701, "spirit_id": 22, "is_boost": 0},  // Rest: Yellow SP
            {"command_id": 390, "spirit_id": 3, "is_boost": 0},   // Outing: Red POW
            {"command_id": 401, "spirit_id": 12, "is_boost": 1}   // Race: Blue GUT 2x
        ]);
        let (obs, _) = extract_obs_and_mask(&st, 20, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        assert!((obs[168 + 1] - 1.0 / 20.0).abs() < 1e-6);
        assert!((obs[168 + 4] - 4.0 / 20.0).abs() < 1e-6);
        assert_eq!(obs[174 + 0], 1.0);          // SPD fac -> SPD icon
        assert_eq!(obs[174 + 4 * 6 + 4], 1.0);  // WIT fac -> WIT icon
        assert_eq!(obs[204 + 5], 1.0);          // Rest -> SP icon
        assert_eq!(obs[210 + 2], 1.0);          // Outing -> POW icon
        assert_eq!(obs[216 + 3], 1.0);          // Race -> GUT icon

        // 2) Active Yellow burst with 8 same-color Yellow SPD shards (spirit_id=17):
        //    preserves exact +20 SPD (20/20 = 1.0) in obs[168] while zeroing command icons [174..222]!
        st["venus_data_set"]["venus_spirit_active_effect_info_array"] = json!([{"chara_id": 9042}]);
        st["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 17}, {"spirit_num": 2, "spirit_id": 17},
            {"spirit_num": 3, "spirit_id": 17}, {"spirit_num": 4, "spirit_id": 17},
            {"spirit_num": 5, "spirit_id": 17}, {"spirit_num": 6, "spirit_id": 17},
            {"spirit_num": 7, "spirit_id": 17}, {"spirit_num": 8, "spirit_id": 17},
            {"spirit_num": 15, "spirit_id": 9042}
        ]);
        let (obs_act, _) = extract_obs_and_mask(&st, 20, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        assert_eq!(obs_act[58], 0.0);
        assert!((obs_act[168] - 1.0).abs() < 1e-6, "Active burst must preserve +20/20 SPD slate bonus!");
        assert!(obs_act[174..222].iter().all(|&v| v == 0.0), "Command shard icons must zero during active burst!");
    }

    #[test]
    fn v15_extracts_slot_parity_color_counts_and_live_hint_icons() {
        let mut st = mk_satono_state(18, 1321, 20);
        st["chara_info"]["support_card_array"] = json!([
            {"position": 1, "support_card_id": 30028}, // Kitasan (0.85)
            {"position": 2, "support_card_id": 30078}, // Fukukitaru (0.45)
            {"position": 5, "support_card_id": 30134}, // Ramonu (0.95)
            {"position": 6, "support_card_id": 30137}  // Progenitors (0.75)
        ]);
        // 3 shards on slate: Red(1), Blue(10), Red(3) -> odd count (3), prev_sibling = Red, counts=[2,1,0]
        st["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 1},
            {"spirit_num": 2, "spirit_id": 10},
            {"spirit_num": 3, "spirit_id": 3}
        ]);
        st["home_info"]["command_info_array"] = json!([
            {"command_id": 101, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1, 2], "tips_event_partner_array": [1],
             "params_inc_dec_info_array": [{"target_type": 1, "value": 24}, {"target_type": 10, "value": -20}]},
            {"command_id": 106, "is_enable": 1, "failure_rate": 0, "training_partner_array": [5], "tips_event_partner_array": [5],
             "params_inc_dec_info_array": [{"target_type": 5, "value": 20}, {"target_type": 10, "value": 5}]},
            {"command_id": 401, "is_enable": 1}
        ]);
        let (obs, _) = extract_obs_and_mask(&st, 18, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        assert_eq!(obs[222], 0.0, "bottom_count=3 (odd) is NOT left slot");
        assert_eq!(obs[223], 0.0, "bottom_count=3 is NOT quad anchor");
        assert!((obs[224] - 2.0 / 8.0).abs() < 1e-6, "2 Red shards on slate");
        assert!((obs[225] - 1.0 / 8.0).abs() < 1e-6, "1 Blue shard on slate");
        assert_eq!(obs[226], 0.0, "0 Yellow shards on slate");
        assert_eq!(obs[227], 1.0, "prev_sibling (slot 3) is Red");
        // `!` hint icons: fac 0 -> Kitasan (0.85), fac 4 -> Ramonu (0.95)
        assert_eq!(obs[230], 1.0);
        assert!((obs[231] - 0.85).abs() < 1e-5);
        assert_eq!(obs[230 + 4 * 2], 1.0);
        assert!((obs[230 + 4 * 2 + 1] - 0.95).abs() < 1e-5);

        // At bottom_count == 4 -> even (left slot) AND quad anchor (Slot 5)!
        st["venus_data_set"]["spirit_info_array"] = json!([
            {"spirit_num": 1, "spirit_id": 1}, {"spirit_num": 2, "spirit_id": 10},
            {"spirit_num": 3, "spirit_id": 3}, {"spirit_num": 4, "spirit_id": 18}
        ]);
        let (obs4, _) = extract_obs_and_mask(&st, 18, [1500, 1200, 1200, 900, 1200], [5, 4, 3], true, false, false, 0.0);
        assert_eq!(obs4[222], 1.0);
        assert_eq!(obs4[223], 1.0);
        assert!(obs4[227..230].iter().all(|&v| v == 0.0), "Even slot has no unpaired left sibling");
    }

    #[test]
    fn run97_stale_parent_blueprint_guard_and_playing_state_5_finish() {
        let mut cfg = SweepyConfig::default();
        cfg.mode = "scoremaxxer".into();
        cfg.strategy_coach.blueprint.target_stats = [1100, 650, 1100, 450, 650];
        cfg.strategy_coach.blueprint.target_goddess_levels = [5, 3, 3];

        // Stale Parent-Farm blueprint in Scoremaxxer must snap to full Ace defaults, NOT [1480, 1180, ...]
        let (ts_sat, tg_sat, red_sat, parent_sat) = effective_nn_goals("satono_cm24", false, &cfg);
        assert_eq!(ts_sat, [1500, 1200, 1200, 900, 1180]);
        assert_eq!(tg_sat, [5, 4, 3]);
        assert!(red_sat);
        assert!(!parent_sat);

        let (ts_gen, tg_gen, _, _) = effective_nn_goals("generalist", false, &cfg);
        assert_eq!(ts_gen, [1500, 1100, 1200, 900, 1150]);
        assert_eq!(tg_gen, [4, 4, 4]);

        // Mid-career event (`playing_state == 5` on T4 with `unchecked_event_array`) must NEVER emit `terminal_finish`!
        let st_ev_ps5 = json!({
            "chara_info": {
                "turn": 4,
                "scenario_id": 5,
                "card_id": 106702,
                "playing_state": 5,
                "vital": 77, "max_vital": 100, "motivation": 3,
                "speed": 156, "stamina": 173, "power": 255, "guts": 147, "wiz": 137
            },
            "unchecked_event_array": [{
                "event_id": 21074,
                "story_id": 830137003,
                "event_contents_info": {
                    "choice_array": [{"select_index": 1}, {"select_index": 2}, {"select_index": 3}]
                }
            }]
        });
        let dec_ev = decide(&st_ev_ps5, 5, 4, &cfg);
        assert_eq!(dec_ev.decision["op"], "rpc_step", "Mid-career playing_state=5 event must pick a choice, NOT terminal_finish!");
        assert_eq!(dec_ev.decision["params"]["endpoint"], "/single_mode/check_event");

        // T78 post-epilogue ConfirmComplete (`playing_state == 5`, no events) must emit `terminal_finish`, NOT `ENTER RACE`!
        let st_done = json!({
            "chara_info": {
                "turn": 78,
                "scenario_id": 5,
                "card_id": 106702,
                "playing_state": 5,
                "speed": 1403, "stamina": 1172, "power": 1032, "guts": 756, "wiz": 1026
            }
        });
        let dec = decide(&st_done, 5, 78, &cfg);
        assert_eq!(dec.decision["op"], "terminal_finish");
    }

    #[test]
    fn parent_farmer_pace_never_emits_door_or_bottom_pct_alert() {
        let mut st = mk_satono_state(48, 120_000, 15);
        // Simulate a G1-heavy parent farming run at T48 with modest raw stats & 8 G1 wins
        st["chara_info"]["speed"] = json!(720);
        st["chara_info"]["stamina"] = json!(615);
        st["chara_info"]["power"] = json!(640);
        st["chara_info"]["guts"] = json!(410);
        st["chara_info"]["wiz"] = json!(520);
        st["chara_info"]["skill_point"] = json!(1420);
        st["race_history"] = json!([
            {"turn": 24, "program_id": 1071, "result_rank": 1},
            {"turn": 31, "program_id": 1079, "result_rank": 1},
            {"turn": 34, "program_id": 1081, "result_rank": 1},
            {"turn": 44, "program_id": 1084, "result_rank": 1},
            {"turn": 46, "program_id": 1087, "result_rank": 1},
            {"turn": 47, "program_id": 1088, "result_rank": 1}
        ]);

        // Direct parent helper formats G1 count, 600+ stat count, SP, and optional V(s) cleanly
        let direct = evaluate_parent_run_pace(&st, 48, Some(32.34)).expect("parent pace");
        assert_eq!(direct.verdict, "parent");
        assert_eq!(direct.effective_gap, 0);
        assert_eq!(direct.headline, "PARENT · 6 G1 · 3/5 600+");
        assert_eq!(direct.detail, "SP 1420 · V 32.34");
        assert!(!direct.headline.contains("DOOR"));
        assert!(!direct.headline.contains("Bottom"));

        // Live evaluate_nn_run_pace in parent_farmer mode must NEVER return "restart" or "DOOR?"
        let mut cfg = SweepyConfig::default();
        cfg.mode = "parent_farmer".into();
        let cp = evaluate_nn_run_pace(&st, 5, 48, &cfg).expect("parent live pace");
        assert_eq!(cp.verdict, "parent");
        assert!(cp.headline.starts_with("PARENT · 6 G1 · 3/5 600+"));
        assert!(!cp.headline.contains("DOOR"));
        assert!(!cp.headline.contains("Bottom"));
        assert!(!cp.detail.contains("vs p50"));

        // Empty non-Home event frame still returns None in parent_farmer mode
        let mut st_empty = st.clone();
        st_empty["home_info"]["command_info_array"] = json!([]);
        assert!(evaluate_nn_run_pace(&st_empty, 5, 48, &cfg).is_none());
    }

    #[test]
    fn active_red_wisdom_allows_g1_and_scheduled_race_and_parent_farmer_blocks_g23_detours() {
        // Non-mandatory T48 with ready Red burst -> live mask allows both Wisdom (10) and Race (9)
        let mut st = mk_satono_state(48, 120_000, 15);
        st["chara_info"]["vital"] = json!(45);
        st["home_info"]["command_info_array"] = json!([
            {"command_id": 101, "is_enable": 1, "failure_rate": 0, "training_partner_array": [1],
             "params_inc_dec_info_array": [{"target_type": 1, "value": 24}, {"target_type": 10, "value": -20}]},
            {"command_id": 105, "is_enable": 1, "failure_rate": 0, "training_partner_array": [],
             "params_inc_dec_info_array": [{"target_type": 2, "value": 16}, {"target_type": 10, "value": -19}]},
            {"command_id": 106, "is_enable": 1, "failure_rate": 0, "training_partner_array": [],
             "params_inc_dec_info_array": [{"target_type": 5, "value": 14}, {"target_type": 10, "value": 5}]},
            {"command_id": 701, "is_enable": 1},
            {"command_id": 390, "is_enable": 1},
            {"command_id": 301, "is_enable": 1},
            {"command_id": 401, "is_enable": 1}
        ]);

        // 1) Active Red (9040) on G1 voluntary race (grade=1.0): ACT_RACE legal, Rest/Outing/Infirmary/Wisdom masked!
        let mut st_red = st.clone();
        st_red["venus_data_set"]["venus_spirit_active_effect_info_array"] = json!([{"chara_id": 9040}]);
        let (_obs_r_g1, mask_r_g1) = extract_obs_and_mask(
            &st_red,
            48,
            [1150, 800, 1150, 650, 950],
            [4, 4, 4],
            true,
            true,
            false,
            1.0,
        );
        assert!(mask_r_g1[0] && mask_r_g1[1] && mask_r_g1[4], "Active Red must keep trainings legal");
        assert!(mask_r_g1[9], "Active Red must allow G1 voluntary race (+35% Race Bonus!)");
        assert!(!mask_r_g1[5] && !mask_r_g1[6] && !mask_r_g1[7] && !mask_r_g1[8] && !mask_r_g1[10]);

        // Active Red on scheduled race (even G2) -> legal; unscheduled G2 -> masked out!
        let (_, mask_r_sched) = extract_obs_and_mask(
            &st_red,
            48,
            [1150, 800, 1150, 650, 950],
            [4, 4, 4],
            true,
            true,
            true,
            0.66,
        );
        assert!(mask_r_sched[9], "Active Red must allow scheduled race");
        let (_, mask_r_g2) = extract_obs_and_mask(
            &st_red,
            48,
            [1150, 800, 1150, 650, 950],
            [4, 4, 4],
            true,
            true,
            false,
            0.66,
        );
        assert!(!mask_r_g2[9], "Active Red must mask unscheduled G2 race");

        // 2) Active Blue (9041) & Yellow (9042) still mask ACT_RACE even on G1/scheduled turns!
        for gid in [9041, 9042] {
            let mut st_by = st.clone();
            st_by["venus_data_set"]["venus_spirit_active_effect_info_array"] = json!([{"chara_id": gid}]);
            let (_, mask_by) = extract_obs_and_mask(
                &st_by,
                48,
                [1150, 800, 1150, 650, 950],
                [4, 4, 4],
                true,
                true,
                true,
                1.0,
            );
            assert!(!mask_by[9], "Active Blue/Yellow ({gid}) must mask ACT_RACE");
            assert!(!mask_by[5] && !mask_by[6] && !mask_by[7] && !mask_by[8]);
        }

        // 3) P1: Unscheduled G2/G3 masked out in parent_farmer when fans met, while G1 & scheduled remain legal
        let (_, mask_pf_g2) = extract_obs_and_mask(
            &st,
            53,
            [1150, 800, 1150, 650, 950],
            [4, 4, 4],
            true,
            true,
            false,
            0.66,
        );
        assert!(!mask_pf_g2[9], "parent_farmer must mask unscheduled G2 detour");

        let (_, mask_pf_g3) = extract_obs_and_mask(
            &st,
            49,
            [1150, 800, 1150, 650, 950],
            [4, 4, 4],
            true,
            true,
            false,
            0.33,
        );
        assert!(!mask_pf_g3[9], "parent_farmer must mask unscheduled G3 detour");

        let (_, mask_pf_g1) = extract_obs_and_mask(
            &st,
            54,
            [1150, 800, 1150, 650, 950],
            [4, 4, 4],
            true,
            true,
            false,
            1.0,
        );
        assert!(mask_pf_g1[9], "parent_farmer must allow unscheduled G1");

        let (_, mask_pf_sched_g2) = extract_obs_and_mask(
            &st,
            53,
            [1150, 800, 1150, 650, 950],
            [4, 4, 4],
            true,
            true,
            true,
            0.66,
        );
        assert!(mask_pf_sched_g2[9], "parent_farmer must allow scheduled/fan-urgent G2");

        // Ace mode still allows voluntary G2 when fans met
        let (_, mask_ace_g2) = extract_obs_and_mask(
            &st,
            53,
            [1500, 1200, 1200, 900, 1180],
            [5, 4, 3],
            true,
            false,
            false,
            0.66,
        );
        assert!(mask_ace_g2[9], "Ace mode still allows voluntary G2");
    }

    #[test]
    fn ailment_hygiene_cures_slacker_asap_and_skin_outbreak_on_dead_turns() {
        let mut mask = [true; NUM_ACTIONS];
        mask[10] = false;
        let mk = |effects: &[i64], mood: i64, vital: i64| {
            json!({
                "chara_info": {
                    "chara_effect_id_array": effects,
                    "motivation": mood,
                    "vital": vital
                }
            })
        };

        // 1) Slacker (2): cure ASAP on normal +48 board, skip ONLY on monster +70 rainbow or free Blue ready
        let st_slacker = mk(&[2], 5, 80);
        assert_eq!(
            should_infirmary_override_for_ailment(&st_slacker, 40, 0, &mask, 48, false, false, false, false),
            Some("Slacker")
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_slacker, 40, 0, &mask, 48, true, false, false, false),
            None
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_slacker, 40, 0, &mask, 70, false, false, false, false),
            None
        );

        // 2) Skin Outbreak (3): keep strong +50 rainbow at Mood 4, cure on dead +32 board,
        //    AND cure on +48 board once Mood already fell to 2, OR when replacing Rest at vital>=25,
        //    AND STILL cure Skin Outbreak in Finals (turn >= 73)!
        let st_skin_m4 = mk(&[3], 4, 60);
        assert_eq!(
            should_infirmary_override_for_ailment(&st_skin_m4, 40, 1, &mask, 50, false, false, false, false),
            None
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_skin_m4, 40, 1, &mask, 32, false, false, false, false),
            Some("Skin Outbreak")
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_skin_m4, 40, 5, &mask, 55, false, false, false, false),
            Some("Skin Outbreak")
        );
        let st_skin_m2 = mk(&[3], 2, 60);
        assert_eq!(
            should_infirmary_override_for_ailment(&st_skin_m2, 40, 1, &mask, 48, false, false, false, false),
            Some("Skin Outbreak")
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_skin_m2, 74, 1, &mask, 40, false, false, false, false),
            Some("Skin Outbreak")
        );

        // 3) Practice Poor (6): cure on dead board mid-career, NEVER cure in Finals (turn >= 73),
        //    and NEVER override Pal Outing (6) at Mood <= 3!
        let st_pp_m2 = mk(&[6], 2, 60);
        assert_eq!(
            should_infirmary_override_for_ailment(&st_pp_m2, 40, 1, &mask, 30, false, false, false, false),
            Some("Practice Poor")
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_pp_m2, 40, 6, &mask, 30, false, false, false, false),
            None
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_pp_m2, 76, 6, &mask, 20, false, false, false, false),
            None
        );
        assert_eq!(
            should_infirmary_override_for_ailment(&st_pp_m2, 76, 1, &mask, 20, false, false, false, false),
            None
        );

        // 4) Never override on scheduled/mandatory race or when Infirmary is illegal (Summer)
        assert_eq!(
            should_infirmary_override_for_ailment(&st_slacker, 40, 9, &mask, 20, false, false, true, false),
            None
        );
        let mut summer_mask = mask;
        summer_mask[8] = false;
        assert_eq!(
            should_infirmary_override_for_ailment(&st_slacker, 40, 0, &summer_mask, 20, false, false, false, false),
            None
        );

        // 5) Support card specialty check for Nice Nature POW (30138) & Satono Diamond STA (30029)
        assert_eq!(support_card_specialty(30138), Some(2));
        assert_eq!(support_card_specialty(30029), Some(1));
    }
}
