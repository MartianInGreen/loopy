use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{PleHasher, Qwen4Config, Sampler, SuffixDrafter, SuffixDrafterConfig};
use loopy_gguf::GgufFile;
use loopy_cuda::{
    CudaBuffer, CudaBufferView, CudaDevice, CudaEvent, CudaGraphExec, CudaKernels, CudaStream,
    DeviceStepState, GraphCapture, PinnedHostBuffer, MAX_ATTN_SPLITS, MAX_VERIFY_TOKENS,
    MOE_PREFILL_MAX_PAIRS, QWEN4_MOE_PLAN_BYTES,
};

use crate::cuda::gemma4::{EngineConfig, ForwardWindowOutput, PrefillOutput, SamplingMode};
use crate::cuda::qwen4_weights::{
    Qwen4AttentionWeights, Qwen4GdnBetaAlpha, Qwen4GdnQkvGate, Qwen4GdnWeights, Qwen4HcDownProj,
    Qwen4HcWeights, Qwen4MatrixWeight, Qwen4MoeWeights, Qwen4PleWeights, Qwen4QsaWeights,
    Qwen4Weights,
};
use crate::error::{EngineError, Result};
use crate::speculative::{GenerateConfig, GenerationOutput, SpecMode, SpecStats, StopReason};

const QWEN4_DENSE_ATTN_SPLITS: u32 = 16;
const QWEN4_DECODE_BUCKETS: usize = 5;
const QWEN4_AUTO_MTP_WINDOW: usize = 3;
const QWEN4_AUTO_MTP_MIN_MEAN_LEN: f64 = 1.55;
const QWEN4_AUTO_DEFAULT_OFF_MS_PER_TOK: f64 = 4.8;
const QWEN4_AUTO_MTP_SLOWDOWN_RATIO: f64 = 1.05;
const QWEN4_AUTO_SUFFIX_REPEAT_LEN: usize = 6;
const QWEN4_AUTO_SUFFIX_MIN_EMA: f32 = 0.55;
const QWEN4_AUTO_SUFFIX_COOLDOWN: usize = 32;
/// Auto v2 cost model, in units of one 1-token decode step, calibrated on RTX 5090 after
/// K=1 verify ping-pong, KV-only blk.40 refresh, and zero-I2F draft head (draft_vocab=49152).
/// `LOOPY_QWEN4_AUTO2_COSTS="a,b,c"` overrides these defaults.
const QWEN4_AUTO2_VERIFY2_COST: f64 = 1.30;
const QWEN4_AUTO2_VERIFY_STEP_COST: f64 = 0.28;
const QWEN4_AUTO2_DRAFT_COST: f64 = 0.06;
/// MTP steps before auto v2 may turn MTP off for the rest of the generation.
const QWEN4_AUTO2_MIN_MTP_STEPS: usize = 16;
/// Auto v2 cross check: a suffix proposal whose first token disagrees with an MTP draft of at
/// least this probability is dropped and the MTP draft is verified instead.
const QWEN4_AUTO2_XCHECK_P: f32 = 0.5;

/// `(verify2, verify_step, draft)` costs. `LOOPY_QWEN4_AUTO2_COSTS="a,b,c"` overrides the
/// built-in constants (for calibration runs on other hardware).
fn auto2_costs() -> (f64, f64, f64) {
    static V: std::sync::OnceLock<(f64, f64, f64)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let dflt = (QWEN4_AUTO2_VERIFY2_COST, QWEN4_AUTO2_VERIFY_STEP_COST, QWEN4_AUTO2_DRAFT_COST);
        let Ok(s) = std::env::var("LOOPY_QWEN4_AUTO2_COSTS") else {
            return dflt;
        };
        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() == 3 { (v[0], v[1], v[2]) } else { dflt }
    })
}

/// Expected cost (decode-step units) of verifying `n_win` tokens plus `n_draft` MTP draft steps.
fn auto2_step_cost(n_win: usize, n_draft: usize) -> f64 {
    let (verify2, verify_step, draft) = auto2_costs();
    let verify = if n_win <= 1 {
        1.0
    } else {
        verify2 + verify_step * (n_win - 2) as f64
    };
    verify + draft * n_draft as f64
}

/// Scores every suffix-drafter proposal against the tokens actually generated, verified or not,
/// so auto and suffix mode know the suffix hit rate without paying for failed verifies.
/// `r()` estimates the chance that a proposal continues correctly for one more token.
struct SuffixOracle {
    pending: std::collections::VecDeque<(usize, Vec<u32>)>,
    hits: f64,
    trials: f64,
}

impl SuffixOracle {
    fn new() -> Self {
        Self { pending: std::collections::VecDeque::new(), hits: 1.0, trials: 2.0 }
    }

    /// Queues `cand`, proposed to continue `generated[at..]`.
    fn push(&mut self, at: usize, cand: &[u32]) {
        if !cand.is_empty() && self.pending.len() < 32 {
            self.pending.push_back((at, cand.to_vec()));
        }
    }

    fn score(&mut self, generated: &[u32]) {
        while let Some((at, cand)) = self.pending.front() {
            let avail = generated.len().saturating_sub(*at);
            let a = cand.iter().zip(&generated[(*at).min(generated.len())..]).take_while(|(x, y)| x == y).count();
            let miss = a < cand.len() && a < avail;
            if !miss && avail < cand.len() {
                break;
            }
            self.hits = 0.95 * self.hits + a as f64;
            self.trials = 0.95 * self.trials + a as f64 + f64::from(u8::from(miss));
            self.pending.pop_front();
        }
    }

    fn r(&self) -> f64 {
        (self.hits / self.trials.max(1e-9)).clamp(0.0, 1.0)
    }

    /// Expected accepted tokens for an `n`-token proposal: sum of r^i, i = 1..=n.
    fn expected(&self, n: usize) -> f64 {
        let r = self.r();
        let (mut e, mut pr) = (0.0, 1.0);
        for _ in 0..n {
            pr *= r;
            e += pr;
        }
        e
    }
}

/// Verify windows write the GDN replay inputs (qkv, g, beta) straight into the replay slots
/// instead of copying them there after each layer (90 fewer memcpy nodes per verify graph).
/// `LOOPY_QWEN4_REPLAY_DIRECT=0` restores the copies.
fn replay_direct_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_REPLAY_DIRECT").map_or(true, |v| v != "0"))
}

/// `LOOPY_QWEN4_SUFFIX_GATE=0` makes suffix mode verify every proposal, paying or not.
fn suffix_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_SUFFIX_GATE").map_or(true, |v| v != "0"))
}

/// `LOOPY_QWEN4_AUTO_XCHECK=0` turns off the auto v2 MTP cross check of suffix proposals.
fn auto_xcheck_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_AUTO_XCHECK").map_or(true, |v| v != "0"))
}

/// `LOOPY_QWEN4_AUTO_V2=0` restores the old auto heuristic (window average, suffix cooldown).
fn auto_v2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_AUTO_V2").map_or(true, |v| v != "0"))
}

/// `LOOPY_QWEN4_AUTO2_DISABLE_MEAN=0`: auto v2 turns MTP off on the EMA alone (as before).
fn auto2_disable_mean_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_AUTO2_DISABLE_MEAN").map_or(true, |v| v != "0"))
}

/// `LOOPY_QWEN4_FUSED_SPEC=0` runs MTP draft and verify with a host sync between them.
fn fused_spec_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_FUSED_SPEC").map_or(true, |v| v != "0"))
}

/// `LOOPY_QWEN4_DRAFT_MIN_P` (default 0 = off): adaptive draft length threshold, see
/// `draft_mtp_adaptive`.
fn draft_min_p() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_f32("LOOPY_QWEN4_DRAFT_MIN_P", 0.0))
}

/// LOOPY_QWEN4_MTP_KV_REFRESH=0 disables KV-only blk.40 refresh + fused refresh-draft graph.
fn mtp_kv_refresh_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_MTP_KV_REFRESH").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

/// LOOPY_QWEN4_K1_PINGPONG=0 disables zero-copy K=1 GDN + PLE ping-pong verify graphs.
fn k1_pingpong_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_K1_PINGPONG").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

/// LOOPY_QWEN4_L2_PERSIST=0 disables pinning the active GDN SSM arena in L2 during decode.
fn l2_persist_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_L2_PERSIST").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

/// LOOPY_QWEN4_FUSE_POSTNORM=0 restores separate post_combine and grouped RMSNorm launches.
fn qwen4_fuse_postnorm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_FUSE_POSTNORM").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

/// LOOPY_QWEN4_FUSE_HCUP=0 restores separate silu_split, hc up GEMV and gate collapse launches.
pub(crate) fn qwen4_fuse_hcup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_FUSE_HCUP").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

/// LOOPY_QWEN4_FUSE_ROUTER=0 restores separate router GEMV and softmax top-k launches.
pub(crate) fn qwen4_fuse_router_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_FUSE_ROUTER").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

/// LOOPY_QWEN4_FUSE_GDN_BA=0 restores the separate GDN beta/decay launch in 1-token decode.
fn qwen4_fuse_gdn_ba_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_FUSE_GDN_BA").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

fn qwen4_fuse_gdn_conv_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_FUSE_GDN_CONV").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

pub(crate) fn qwen4_fuse_gdn_norm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_FUSE_GDN_NORM").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

pub(crate) fn qwen4_merge_qkv_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_MERGE_QKV").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

pub(crate) fn qwen4_hcup_ntok_max() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_HCUP_NTOK_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4u32)
    })
}

pub(crate) fn qwen4_router_ntok_max() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_ROUTER_NTOK_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4u32)
    })
}

fn mtp_batch2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_MTP_BATCH2")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

fn ple_fork_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_PLE_FORK").map_or(true, |v| v.trim() != "0"))
}

/// Prompts up to this many tokens prefill in windows of `MAX_VERIFY_TOKENS` through the same
/// kernels as decode and spec verify (f32 activations when LOOPY_QWEN4_PX is on) instead of
/// the fp16/int8 MMQ prefill GEMMs. `LOOPY_QWEN4_EXACT_PREFILL=<n>` sets the limit; 0 turns
/// it off.
pub(crate) fn exact_prefill_max_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_EXACT_PREFILL")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(QWEN4_EXACT_PREFILL_DEFAULT)
    })
}

const QWEN4_EXACT_PREFILL_DEFAULT: usize = 64;

fn decode_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LOOPY_QWEN4_DECODE_TIMING").is_some())
}

/// Debug aid: prints mean draft / verify / commit ms per speculative step every 64 steps.
fn spec_timing_record(draft_ms: f64, verify_ms: f64, commit_ms: f64, window: usize, kept: usize) {
    use std::sync::Mutex;
    static ACC: Mutex<(u64, f64, f64, f64, usize, usize)> = Mutex::new((0, 0.0, 0.0, 0.0, 0, 0));
    let mut a = ACC.lock().unwrap();
    a.0 += 1;
    a.1 += draft_ms;
    a.2 += verify_ms;
    a.3 += commit_ms;
    a.4 += window;
    a.5 += kept;
    if a.0 == 64 {
        let n = a.0 as f64;
        eprintln!(
            "[spec-timing] steps={} draft={:.2}ms verify={:.2}ms commit={:.2}ms window={:.2} kept={:.2}",
            a.0, a.1 / n, a.2 / n, a.3 / n, a.4 as f64 / n, a.5 as f64 / n
        );
        *a = (0, 0.0, 0.0, 0.0, 0, 0);
    }
}

/// Debug aid: prints mean PLE-gather / GPU / wall time per 1-token decode step every 128 steps.
fn decode_timing_record(ple_us: f64, gpu_us: f64, wall_us: f64) {
    use std::sync::Mutex;
    static ACC: Mutex<(u64, f64, f64, f64, f64)> = Mutex::new((0, 0.0, 0.0, 0.0, 0.0));
    let mut a = ACC.lock().unwrap();
    a.0 += 1;
    a.1 += ple_us;
    a.2 += gpu_us;
    a.3 += wall_us;
    a.4 = a.4.max(ple_us);
    if a.0 == 128 {
        let n = a.0 as f64;
        eprintln!(
            "[decode-timing] n={} ple={:.1}us (max {:.0}) gpu={:.1}us wall={:.1}us",
            a.0, a.1 / n, a.4, a.2 / n, a.3 / n
        );
        *a = (0, 0.0, 0.0, 0.0, 0.0);
    }
}

/// Gathers `n_tok` PLE rows from mmap'd `per_layer_token_embd.weight`, parallelizing across
/// CPU cores for multi-token prefill (`n_tok > 16`) while keeping 1..=16 token decode/verify
/// single-threaded with zero thread-spawn overhead.
pub(crate) fn gather_ple_rows_parallel(
    hasher: &PleHasher,
    gguf: &GgufFile,
    token_history: &[u32],
    start_pos: usize,
    n_tok: usize,
    out: &mut [f32],
) -> Result<()> {
    if n_tok <= 16 {
        hasher.gather_ple_rows_f32(gguf, token_history, start_pos, n_tok, out)?;
        return Ok(());
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min(n_tok.div_ceil(16));
    if n_threads <= 1 {
        hasher.gather_ple_rows_f32(gguf, token_history, start_pos, n_tok, out)?;
        return Ok(());
    }
    let ple_dim = hasher.output_dim();
    let chunk_toks = n_tok.div_ceil(n_threads);
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n_threads);
        for (idx, chunk_out) in out.chunks_mut(chunk_toks * ple_dim).enumerate() {
            let tok_off = idx * chunk_toks;
            let this_toks = chunk_out.len() / ple_dim;
            handles.push(s.spawn(move || {
                hasher.gather_ple_rows_f32(
                    gguf,
                    token_history,
                    start_pos + tok_off,
                    this_toks,
                    chunk_out,
                )
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(EngineError::InvalidArgument(
                        "parallel PLE gather worker panicked".into(),
                    ))
                }
            }
        }
        Ok(())
    })
}

struct GdnDeviceState {
    conv_state: Arc<CudaBuffer>,
    ssm_state: CudaBufferView,
    conv_bytes: usize,
    ssm_bytes: usize,
}

impl GdnDeviceState {
    fn alloc_in_arena(
        device: &CudaDevice,
        cfg: &Qwen4Config,
        ssm_arena: &Arc<CudaBuffer>,
        ssm_offset: usize,
    ) -> Result<Self> {
        let conv_bytes = cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4;
        let ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        Ok(Self {
            conv_state: device.alloc_zeroed(conv_bytes.max(16), Some("qwen4_gdn_conv"))?,
            ssm_state: ssm_arena.view(ssm_offset, ssm_bytes.max(16))?,
            conv_bytes,
            ssm_bytes,
        })
    }

    fn reset(&self, stream: &CudaStream) -> Result<()> {
        self.conv_state.zero_async(stream)?;
        self.ssm_state.zero_async(stream)?;
        Ok(())
    }
}

struct QsaDeviceCache {
    k_buf: Arc<CudaBuffer>,
    v_buf: Arc<CudaBuffer>,
    k_raw_buf: Option<Arc<CudaBuffer>>,
    k_pool_buf: Option<Arc<CudaBuffer>>,
    n_kv_heads: usize,
    head_dim: usize,
    value_dim: usize,
    indexer_head_dim: usize,
    compress_ratio: usize,
    capacity: usize,
}

impl QsaDeviceCache {
    fn alloc(device: &CudaDevice, cfg: &Qwen4Config, compress_ratio: usize, cap: usize) -> Result<Self> {
        let align = compress_ratio.max(1);
        let cap = cap.max(64).div_ceil(align) * align;
        let k_bytes = cap * cfg.n_kv_heads * cfg.head_dim * 2;
        let v_bytes = cap * cfg.n_kv_heads * cfg.value_dim * 2;
        let k_buf = device.alloc_zeroed(k_bytes.max(16), Some("qwen4_qsa_k"))?;
        let v_buf = device.alloc_zeroed(v_bytes.max(16), Some("qwen4_qsa_v"))?;
        let (k_raw_buf, k_pool_buf) = if compress_ratio > 0 {
            let max_blocks = (cap / compress_ratio).max(1);
            let raw_bytes = cap * cfg.indexer_head_dim * 4;
            let pool_bytes = max_blocks * cfg.indexer_head_dim * 4;
            (
                Some(device.alloc_zeroed(raw_bytes.max(16), Some("qwen4_idx_kraw"))?),
                Some(device.alloc_zeroed(pool_bytes.max(16), Some("qwen4_idx_kpool"))?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            k_buf,
            v_buf,
            k_raw_buf,
            k_pool_buf,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            value_dim: cfg.value_dim,
            indexer_head_dim: cfg.indexer_head_dim,
            compress_ratio,
            capacity: cap,
        })
    }

    fn max_blocks(&self) -> usize {
        if self.compress_ratio > 0 {
            (self.capacity / self.compress_ratio).max(1)
        } else {
            1
        }
    }

    fn grow(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        new_cap: usize,
        valid_len: usize,
    ) -> Result<()> {
        let align = self.compress_ratio.max(1);
        let next_cap = new_cap.max(self.capacity * 2).div_ceil(align) * align;
        let k_bytes = next_cap * self.n_kv_heads * self.head_dim * 2;
        let v_bytes = next_cap * self.n_kv_heads * self.value_dim * 2;
        let next_k = device.alloc_zeroed(k_bytes.max(16), Some("qwen4_qsa_k"))?;
        let next_v = device.alloc_zeroed(v_bytes.max(16), Some("qwen4_qsa_v"))?;
        let copy_len = valid_len.min(self.capacity);
        if copy_len > 0 {
            next_k.copy_d2d_async(
                0,
                self.k_buf.dev_ptr(),
                copy_len * self.n_kv_heads * self.head_dim * 2,
                stream,
            )?;
            next_v.copy_d2d_async(
                0,
                self.v_buf.dev_ptr(),
                copy_len * self.n_kv_heads * self.value_dim * 2,
                stream,
            )?;
        }
        self.k_buf = next_k;
        self.v_buf = next_v;

        if self.compress_ratio > 0 {
            let max_blocks = (next_cap / self.compress_ratio).max(1);
            let next_raw = device.alloc_zeroed(
                (next_cap * self.indexer_head_dim * 4).max(16),
                Some("qwen4_idx_kraw"),
            )?;
            let next_pool = device.alloc_zeroed(
                (max_blocks * self.indexer_head_dim * 4).max(16),
                Some("qwen4_idx_kpool"),
            )?;
            if copy_len > 0 {
                if let Some(old_raw) = &self.k_raw_buf {
                    next_raw.copy_d2d_async(
                        0,
                        old_raw.dev_ptr(),
                        copy_len * self.indexer_head_dim * 4,
                        stream,
                    )?;
                }
                let copy_blocks = copy_len / self.compress_ratio;
                if copy_blocks > 0 {
                    if let Some(old_pool) = &self.k_pool_buf {
                        next_pool.copy_d2d_async(
                            0,
                            old_pool.dev_ptr(),
                            copy_blocks * self.indexer_head_dim * 4,
                            stream,
                        )?;
                    }
                }
            }
            self.k_raw_buf = Some(next_raw);
            self.k_pool_buf = Some(next_pool);
        }

        self.capacity = next_cap;
        Ok(())
    }
}

struct GdnReplaySlot {
    conv_snap: Arc<CudaBuffer>,
    ssm_snap: CudaBufferView,
    qkv_saved: Arc<CudaBuffer>,
    g_saved: Arc<CudaBuffer>,
    beta_saved: Arc<CudaBuffer>,
    qkv_stride: usize,
}

struct PleReplaySlot {
    conv_snap: Arc<CudaBuffer>,
    normed_saved: Arc<CudaBuffer>,
    conv_bytes: usize,
}

struct Qwen4ReplayBuffers {
    ple_slots: Vec<Option<PleReplaySlot>>,
    gdn_slots: Vec<Option<GdnReplaySlot>>,
    ssm_arena_b: Arc<CudaBuffer>,
    /// `{dst, src, bytes}` descriptors for one batched snapshot copy (state -> slot) and one
    /// batched restore (slot -> state); see `qwen4_multi_copy`.
    multi_copy: Option<ReplayMultiCopy>,
}

struct ReplayMultiCopy {
    snap: Arc<CudaBuffer>,
    restore: Arc<CudaBuffer>,
    n: u32,
    max_bytes: u64,
}

/// One kernel launch for the replay snapshot/restore copies instead of ~60 memcpy nodes.
/// `LOOPY_QWEN4_REPLAY_MULTICOPY=0` restores the per-buffer copies.
fn replay_multicopy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_QWEN4_REPLAY_MULTICOPY").map_or(true, |v| v != "0"))
}

impl Qwen4ReplayBuffers {
    fn alloc(device: &CudaDevice, weights: &Qwen4Weights) -> Result<Self> {
        let cfg = weights.config();
        let max_verify = MAX_VERIFY_TOKENS;
        let hc_dim = cfg.hc_dim();
        let ple_conv_bytes = cfg.ple_conv_history() * hc_dim * 4;
        let gdn_conv_bytes = cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4;
        let gdn_ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let conv_ch = cfg.ssm_conv_channels();
        let val_dim = cfg.ssm_value_dim();
        let h_v = cfg.ssm_time_step_rank;
        let n_gdn = weights
            .trunk_layers
            .iter()
            .filter(|lw| matches!(&lw.attn, Qwen4AttentionWeights::Gdn(_)))
            .count();
        let ssm_stride = (gdn_ssm_bytes.max(16) + 255) & !255;
        let ssm_arena_b = device.alloc_uninit(
            (n_gdn * ssm_stride).max(256),
            Some("qwen4_gdn_ssm_arena_b"),
        )?;

        let mut ple_slots = Vec::with_capacity(cfg.n_trunk_layers);
        let mut gdn_slots = Vec::with_capacity(cfg.n_trunk_layers);
        let mut gdn_idx = 0usize;

        for lw in &weights.trunk_layers {
            if lw.ple.is_some() {
                ple_slots.push(Some(PleReplaySlot {
                    conv_snap: device
                        .alloc_uninit(ple_conv_bytes.max(16), Some("qwen4_ple_snap"))?,
                    normed_saved: device
                        .alloc_uninit((max_verify * hc_dim * 4).max(16), Some("qwen4_ple_normed_s"))?,
                    conv_bytes: ple_conv_bytes,
                }));
            } else {
                ple_slots.push(None);
            }

            if let Qwen4AttentionWeights::Gdn(gdn) = &lw.attn {
                let qkv_stride = match &gdn.qkv_gate {
                    Qwen4GdnQkvGate::Merged(_) => conv_ch + val_dim,
                    Qwen4GdnQkvGate::Split { .. } => conv_ch,
                };
                let ssm_snap = ssm_arena_b.view(gdn_idx * ssm_stride, gdn_ssm_bytes.max(16))?;
                gdn_idx += 1;
                gdn_slots.push(Some(GdnReplaySlot {
                    conv_snap: device
                        .alloc_uninit(gdn_conv_bytes.max(16), Some("qwen4_gdn_conv_snap"))?,
                    ssm_snap,
                    qkv_saved: device.alloc_uninit(
                        (max_verify * qkv_stride * 4).max(16),
                        Some("qwen4_gdn_qkv_s"),
                    )?,
                    g_saved: device
                        .alloc_uninit((max_verify * h_v * 4).max(16), Some("qwen4_gdn_g_s"))?,
                    beta_saved: device
                        .alloc_uninit((max_verify * h_v * 4).max(16), Some("qwen4_gdn_b_s"))?,
                    qkv_stride,
                }));
            } else {
                gdn_slots.push(None);
            }
        }

        Ok(Self {
            ple_slots,
            gdn_slots,
            ssm_arena_b,
            multi_copy: None,
        })
    }
}

struct Qwen4Scratch {
    max_tok: usize,
    tok_ids: Arc<CudaBuffer>,
    embd: Arc<CudaBuffer>,
    res_hc: Arc<CudaBuffer>,
    hc_xn: Arc<CudaBuffer>,
    hc_lo_inject: Arc<CudaBuffer>,
    hc_lo: Arc<CudaBuffer>,
    hc_inject: Arc<CudaBuffer>,
    hc_gate: Arc<CudaBuffer>,
    cur: Arc<CudaBuffer>,
    block_out: Arc<CudaBuffer>,
    ple_emb: Option<Arc<CudaBuffer>>,
    ple_key: Option<Arc<CudaBuffer>>,
    ple_val: Option<Arc<CudaBuffer>>,
    ple_gated: Option<Arc<CudaBuffer>>,
    ple_normed: Option<Arc<CudaBuffer>>,
    gdn_qkvz: Arc<CudaBuffer>,
    gdn_ba: Arc<CudaBuffer>,
    gdn_beta: Arc<CudaBuffer>,
    gdn_g: Arc<CudaBuffer>,
    gdn_q: Arc<CudaBuffer>,
    gdn_k: Arc<CudaBuffer>,
    gdn_v: Arc<CudaBuffer>,
    gdn_out: Arc<CudaBuffer>,
    gdn_done: Arc<CudaBuffer>,
    qsa_qkv: Arc<CudaBuffer>,
    qsa_q_full: Arc<CudaBuffer>,
    qsa_q: Arc<CudaBuffer>,
    qsa_gate: Arc<CudaBuffer>,
    qsa_k: Arc<CudaBuffer>,
    qsa_v: Arc<CudaBuffer>,
    qsa_attn_out: Arc<CudaBuffer>,
    qsa_idx_q: Arc<CudaBuffer>,
    qsa_idx_k: Arc<CudaBuffer>,
    idx_done: Arc<CudaBuffer>,
    qsa_block_scores: Option<Arc<CudaBuffer>>,
    qsa_block_scores_cap: usize,
    qsa_top_blocks: Option<Arc<CudaBuffer>>,
    qsa_top_blocks_cap: usize,
    attn_partial_o: Arc<CudaBuffer>,
    attn_partial_ml: Arc<CudaBuffer>,
    router_logits: Arc<CudaBuffer>,
    /// Completion counter of the fused 1-token router kernel (one u32, zeroed at allocation;
    /// every launch leaves it at 0 again, so graph replays need no reset).
    router_done: Arc<CudaBuffer>,
    topk_experts: Arc<CudaBuffer>,
    topk_weights: Arc<CudaBuffer>,
    moe_plan: Arc<CudaBuffer>,
    moe_slot_inter: Arc<CudaBuffer>,
    moe_slot_out: Arc<CudaBuffer>,
    shexp_inter: Arc<CudaBuffer>,
    argmax_partial_vals: Arc<CudaBuffer>,
    argmax_partial_idxs: Arc<CudaBuffer>,
    out_tokens: Arc<CudaBuffer>,
    step_state: Arc<CudaBuffer>,
    logits: Option<Arc<CudaBuffer>>,
    logits_cap_tok: usize,
    mtp_eh_concat: Option<Arc<CudaBuffer>>,
    mtp_h_saved: Option<Arc<CudaBuffer>>,
    mtp_h_draft: Option<Arc<CudaBuffer>>,
    mtp_tok_ids: Option<Arc<CudaBuffer>>,
    host_state: PinnedHostBuffer,
    host_out_tokens: PinnedHostBuffer,
    host_tok_ids: PinnedHostBuffer,
    host_mtp_tok_ids: Option<PinnedHostBuffer>,
    host_ple: Option<PinnedHostBuffer>,
    ev_start: CudaEvent,
    ev_end: CudaEvent,
}

impl Qwen4Scratch {
    fn alloc(device: &CudaDevice, cfg: &Qwen4Config, max_tok: usize) -> Result<Self> {
        let max_tok = max_tok.max(MAX_VERIFY_TOKENS);
        let d = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_low_rank;
        let conv_ch = cfg.ssm_conv_channels();
        let val_dim = cfg.ssm_value_dim();
        let key_dim = cfg.ssm_key_dim();
        let h_v = cfg.ssm_time_step_rank;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let idx_k_dim = cfg.indexer_head_dim;
        let top_k = cfg.n_experts_used;
        let moe_pairs = (max_tok * top_k).min(MOE_PREFILL_MAX_PAIRS);
        let am_toks = MAX_VERIFY_TOKENS;

        let (ple_emb, ple_key, ple_val, ple_gated, ple_normed, host_ple) = if cfg.has_ple() {
            let ple_dim = cfg.ple_dim();
            (
                Some(device.alloc_uninit((max_tok * ple_dim * 4).max(16), Some("q4_ple_emb"))?),
                Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4_ple_key"))?),
                Some(device.alloc_uninit((max_tok * d * 4).max(16), Some("q4_ple_val"))?),
                Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4_ple_gated"))?),
                Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4_ple_normed"))?),
                Some(PinnedHostBuffer::alloc((max_tok * ple_dim * 4).max(64))?),
            )
        } else {
            (None, None, None, None, None, None)
        };

        let (mtp_eh_concat, mtp_h_saved, mtp_h_draft, mtp_tok_ids, host_mtp_tok_ids) =
            if cfg.has_mtp() {
                (
                    Some(device.alloc_uninit(
                        (max_tok * hc * 2 * d * 4).max(16),
                        Some("q4_mtp_eh"),
                    )?),
                    Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4_mtp_hsav"))?),
                    Some(device.alloc_zeroed((hc_dim * 4).max(16), Some("q4_mtp_hdraft"))?),
                    Some(device.alloc_uninit((max_tok * 4).max(16), Some("q4_mtp_toks"))?),
                    Some(PinnedHostBuffer::alloc((max_tok * 4).max(64))?),
                )
            } else {
                (None, None, None, None, None)
            };

        Ok(Self {
            max_tok,
            tok_ids: device.alloc_uninit((max_tok * 4).max(16), Some("q4_tok_ids"))?,
            embd: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4_embd"))?,
            res_hc: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4_res_hc"))?,
            hc_xn: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4_hc_xn"))?,
            hc_lo_inject: device
                .alloc_uninit((max_tok * (hc_lr + hc) * 4).max(16), Some("q4_hc_li"))?,
            hc_lo: device.alloc_uninit((max_tok * hc_lr * 4).max(16), Some("q4_hc_lo"))?,
            hc_inject: device.alloc_uninit((max_tok * hc * 4).max(16), Some("q4_hc_inj"))?,
            hc_gate: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4_hc_gate"))?,
            cur: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4_cur"))?,
            block_out: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4_blk_out"))?,
            ple_emb,
            ple_key,
            ple_val,
            ple_gated,
            ple_normed,
            gdn_qkvz: device
                .alloc_uninit((max_tok * (conv_ch + val_dim) * 4).max(16), Some("q4_gdn_qkvz"))?,
            gdn_ba: device.alloc_uninit((max_tok * 2 * h_v * 4).max(16), Some("q4_gdn_ba"))?,
            gdn_beta: device.alloc_uninit((max_tok * h_v * 4).max(16), Some("q4_gdn_beta"))?,
            gdn_g: device.alloc_uninit((max_tok * h_v * 4).max(16), Some("q4_gdn_g"))?,
            gdn_q: device.alloc_uninit((max_tok * key_dim * 4).max(16), Some("q4_gdn_q"))?,
            gdn_k: device.alloc_uninit((max_tok * key_dim * 4).max(16), Some("q4_gdn_k"))?,
            gdn_v: device.alloc_uninit((max_tok * val_dim * 4).max(16), Some("q4_gdn_v"))?,
            gdn_out: device.alloc_uninit((max_tok * val_dim * 4).max(16), Some("q4_gdn_out"))?,
            gdn_done: device.alloc_zeroed((h_v * 4).max(16), Some("q4_gdn_done"))?,
            qsa_qkv: device.alloc_uninit(
                (max_tok * (2 * q_dim + 2 * kv_dim) * 4).max(16),
                Some("q4_qsa_qkv"),
            )?,
            qsa_q_full: device
                .alloc_uninit((max_tok * 2 * q_dim * 4).max(16), Some("q4_qsa_qf"))?,
            qsa_q: device.alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4_qsa_q"))?,
            qsa_gate: device.alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4_qsa_gate"))?,
            qsa_k: device.alloc_uninit((max_tok * kv_dim * 4).max(16), Some("q4_qsa_k"))?,
            qsa_v: device.alloc_uninit((max_tok * kv_dim * 4).max(16), Some("q4_qsa_v"))?,
            qsa_attn_out: device
                .alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4_qsa_out"))?,
            qsa_idx_q: device
                .alloc_uninit((max_tok * idx_q_dim * 4).max(16), Some("q4_idx_q"))?,
            qsa_idx_k: device
                .alloc_uninit((max_tok * idx_k_dim * 4).max(16), Some("q4_idx_k"))?,
            idx_done: device.alloc_zeroed(16, Some("q4_idx_done"))?,
            qsa_block_scores: None,
            qsa_block_scores_cap: 0,
            qsa_top_blocks: None,
            qsa_top_blocks_cap: 0,
            attn_partial_o: device.alloc_zeroed(
                (MAX_VERIFY_TOKENS * MAX_ATTN_SPLITS * cfg.n_heads * cfg.value_dim * 4).max(16),
                Some("q4_part_o"),
            )?,
            attn_partial_ml: device.alloc_zeroed(
                (MAX_VERIFY_TOKENS * MAX_ATTN_SPLITS * cfg.n_heads * 2 * 4).max(16),
                Some("q4_part_ml"),
            )?,
            router_logits: device
                .alloc_uninit((max_tok * cfg.n_experts * 4).max(16), Some("q4_router"))?,
            router_done: device.alloc_zeroed(16, Some("q4_router_done"))?,
            topk_experts: device
                .alloc_uninit((max_tok * top_k * 4).max(16), Some("q4_topk_e"))?,
            topk_weights: device
                .alloc_uninit((max_tok * top_k * 4).max(16), Some("q4_topk_w"))?,
            moe_plan: device.alloc_zeroed(QWEN4_MOE_PLAN_BYTES, Some("q4_moe_plan"))?,
            moe_slot_inter: device.alloc_uninit(
                // Prefill uses moe_pairs slots; the fused 1..16-token decode path uses
                // (top_k + 1) slots plus one shared-expert gate scalar per token.
                (moe_pairs * cfg.expert_ff)
                    .max(max_tok.min(16) * ((top_k + 1) * cfg.expert_ff + 1))
                    .max(4)
                    * 4,
                Some("q4_moe_inter"),
            )?,
            moe_slot_out: device
                .alloc_uninit((moe_pairs * d * 4).max(16), Some("q4_moe_out"))?,
            shexp_inter: device
                .alloc_uninit((max_tok * cfg.shared_expert_ff * 4).max(16), Some("q4_sh_inter"))?,
            argmax_partial_vals: device
                .alloc_zeroed((am_toks * 2048 * 4).max(16), Some("q4_am_vals"))?,
            argmax_partial_idxs: device
                .alloc_zeroed((am_toks * 2048 * 4).max(16), Some("q4_am_idxs"))?,
            out_tokens: device.alloc_zeroed((am_toks * 4).max(16), Some("q4_out_toks"))?,
            step_state: device.alloc_zeroed(
                std::mem::size_of::<DeviceStepState>(),
                Some("q4_step_state"),
            )?,
            logits: None,
            logits_cap_tok: 0,
            mtp_eh_concat,
            mtp_h_saved,
            mtp_h_draft,
            mtp_tok_ids,
            host_state: PinnedHostBuffer::alloc(std::mem::size_of::<DeviceStepState>())?,
            host_out_tokens: PinnedHostBuffer::alloc(am_toks * 4)?,
            host_tok_ids: PinnedHostBuffer::alloc(max_tok * 4)?,
            host_mtp_tok_ids,
            host_ple,
            ev_start: CudaEvent::new()?,
            ev_end: CudaEvent::new()?,
        })
    }

    fn ensure_logits(&mut self, device: &CudaDevice, vocab_size: usize, n_tok: usize) -> Result<u64> {
        if self.logits.is_none() || self.logits_cap_tok < n_tok {
            let cap = n_tok.max(1);
            self.logits = Some(device.alloc_uninit(cap * vocab_size * 4, Some("q4_logits"))?);
            self.logits_cap_tok = cap;
        }
        Ok(self.logits.as_ref().unwrap().dev_ptr())
    }

    fn ensure_indexer_scratch(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        n_tok: usize,
        max_blocks: usize,
        n_top_pool: usize,
    ) -> Result<(u64, u64, bool)> {
        let mut reallocated = false;
        let need_scores = n_tok * max_blocks;
        if self.qsa_block_scores.is_none() || self.qsa_block_scores_cap < need_scores {
            if self.qsa_block_scores.is_some() {
                stream.synchronize()?;
            }
            let cap = need_scores.max(4096);
            self.qsa_block_scores =
                Some(device.alloc_uninit(cap * 4, Some("q4_idx_scores"))?);
            self.qsa_block_scores_cap = cap;
            reallocated = true;
        }
        let need_top = n_tok * n_top_pool.max(1);
        if self.qsa_top_blocks.is_none() || self.qsa_top_blocks_cap < need_top {
            if self.qsa_top_blocks.is_some() {
                stream.synchronize()?;
            }
            let cap = need_top.max(1024);
            self.qsa_top_blocks = Some(device.alloc_uninit(cap * 4, Some("q4_idx_top"))?);
            self.qsa_top_blocks_cap = cap;
            reallocated = true;
        }
        Ok((
            self.qsa_block_scores.as_ref().unwrap().dev_ptr(),
            self.qsa_top_blocks.as_ref().unwrap().dev_ptr(),
            reallocated,
        ))
    }
}

/// Most extra (above-`n_base`) token ids the draft head scans.
const QWEN4_DRAFT_EXTRA_CAP: usize = 8192;
/// Default number of leading vocabulary rows the MTP draft head scans (plus up to
/// `QWEN4_DRAFT_EXTRA_CAP` prompt/history tokens above `n_base`).
const QWEN4_DRAFT_VOCAB_DEFAULT: usize = 49152;

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(default)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default)
}

fn spec_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LOOPY_QWEN4_SPEC_TRACE").is_some())
}

/// Draft-only MTP LM head (`qwen4_spec.cu`). It scans vocabulary rows `0..n_base` plus the
/// prompt/history tokens above `n_base`, and reports each draft token's probability.
/// Verify recomputes every position exactly, so the shortlist never changes the output.
/// `LOOPY_QWEN4_DRAFT_VOCAB=0` restores the full-vocabulary decode argmax head.
struct Qwen4DraftHead {
    n_base: u32,
    partial_sums: Arc<CudaBuffer>,
    probs: Arc<CudaBuffer>,
    extra_ids: Arc<CudaBuffer>,
    n_extra: Arc<CudaBuffer>,
    host_extra_ids: PinnedHostBuffer,
    host_n_extra: PinnedHostBuffer,
    host_probs: PinnedHostBuffer,
    /// Verify-window state staged while the draft chain still owns `host_state`.
    host_verify_state: PinnedHostBuffer,
    /// `[cur_tok, d_1..d_k]` read back after a fused draft + verify step.
    host_window: PinnedHostBuffer,
    extra_list: Vec<u32>,
    extra_seen: Vec<u64>,
    uploaded: usize,
}

impl Qwen4DraftHead {
    fn alloc(device: &CudaDevice, vocab: usize) -> Result<Option<Self>> {
        let n_base = env_usize("LOOPY_QWEN4_DRAFT_VOCAB", QWEN4_DRAFT_VOCAB_DEFAULT).min(vocab);
        if n_base == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            n_base: n_base as u32,
            partial_sums: device.alloc_zeroed(2048 * 4, Some("q4_dh_sums"))?,
            probs: device.alloc_zeroed(64 * 4, Some("q4_dh_probs"))?,
            extra_ids: device.alloc_zeroed(QWEN4_DRAFT_EXTRA_CAP * 4, Some("q4_dh_extra"))?,
            n_extra: device.alloc_zeroed(16, Some("q4_dh_nextra"))?,
            host_extra_ids: PinnedHostBuffer::alloc(QWEN4_DRAFT_EXTRA_CAP * 4)?,
            host_n_extra: PinnedHostBuffer::alloc(16)?,
            host_probs: PinnedHostBuffer::alloc(64 * 4)?,
            host_verify_state: PinnedHostBuffer::alloc(std::mem::size_of::<DeviceStepState>())?,
            host_window: PinnedHostBuffer::alloc(64 * 4)?,
            extra_list: Vec::new(),
            extra_seen: vec![0u64; vocab.div_ceil(64)],
            uploaded: 0,
        }))
    }

    fn clear(&mut self) {
        for &t in &self.extra_list {
            self.extra_seen[t as usize >> 6] &= !(1u64 << (t & 63));
        }
        self.extra_list.clear();
        self.uploaded = usize::MAX;
    }

    fn note(&mut self, toks: &[u32]) {
        for &t in toks {
            if t < self.n_base || self.extra_list.len() >= QWEN4_DRAFT_EXTRA_CAP {
                continue;
            }
            let (w, b) = (t as usize >> 6, 1u64 << (t & 63));
            if w < self.extra_seen.len() && self.extra_seen[w] & b == 0 {
                self.extra_seen[w] |= b;
                self.extra_list.push(t);
            }
        }
    }

    /// Uploads the extra-id list asynchronously from pinned host memory when it changes.
    fn sync(&mut self, stream: &CudaStream) -> Result<()> {
        if self.uploaded == self.extra_list.len() {
            return Ok(());
        }
        let n = self.extra_list.len();
        if n > 0 {
            self.host_extra_ids.write_pod(&self.extra_list)?;
            self.extra_ids
                .upload_from_pinned_async(stream, &self.host_extra_ids, n * 4)?;
        }
        self.host_n_extra.write_pod(&[n as u32, 0, 0, 0])?;
        self.n_extra
            .upload_from_pinned_async(stream, &self.host_n_extra, 16)?;
        self.uploaded = n;
        Ok(())
    }
}

/// High-performance CUDA inference engine for Qwen4-35B-A3B (`qwen4exp`).
pub struct CudaQwen4Engine {
    weights: Arc<Qwen4Weights>,
    device: CudaDevice,
    stream: CudaStream,
    ple_stream: CudaStream,
    ple_fork_event: CudaEvent,
    ple_join_event: CudaEvent,
    kernels: CudaKernels,
    config: EngineConfig,
    ple_hasher: Option<PleHasher>,
    token_history: Vec<u32>,
    seq_len: usize,
    mtp_kv_len: usize,
    ple_states: Vec<Option<Arc<CudaBuffer>>>,
    gdn_states: Vec<Option<GdnDeviceState>>,
    ssm_arena_a: Arc<CudaBuffer>,
    l2_persist_limit: u64,
    l2_persist_active: (u64, u64),
    qsa_caches: Vec<Option<QsaDeviceCache>>,
    mtp_qsa_cache: Option<QsaDeviceCache>,
    scratch: Qwen4Scratch,
    replay: Option<Qwen4ReplayBuffers>,
    decode_graphs: [Option<CudaGraphExec>; QWEN4_DECODE_BUCKETS],
    mtp_draft_graphs: [Option<CudaGraphExec>; QWEN4_DECODE_BUCKETS],
    mtp_refresh_draft_graphs: [Option<CudaGraphExec>; QWEN4_DECODE_BUCKETS],
    verify_graphs: HashMap<(usize, bool), CudaGraphExec>,
    verify_k1_graphs: [[Option<CudaGraphExec>; 2]; 2],
    pending_mtp_refresh: Option<u32>,
    k1_state_parity: usize,
    last_verify_was_k1_pp: bool,
    warmed_up: bool,
    /// Device copy of `token_history` (u32 per position) for the GPU PLE gather.
    /// `Some` only when the weights pinned the PLE table (`Qwen4Weights::ple_gpu`).
    ple_hist: Option<Arc<CudaBuffer>>,
    /// Pinned token ring + events for the pipelined greedy decode loop (lazy).
    pipe: Option<(PinnedHostBuffer, Vec<CudaEvent>)>,
    /// Shortlist + probability draft head for the MTP chain (`None` = decode argmax head).
    draft_head: Option<Qwen4DraftHead>,
    /// Debug taps (`LOOPY_QWEN4_DEBUG_TAPS=1`): last token's `res_hc` after every attention and
    /// FFN block (2 per layer) plus the collapsed pre-LM-head hidden state, same layout as
    /// `CpuQwen4State::taps`. Captured into graphs too, so set the env before engine creation.
    /// Taps turn LOOPY_QWEN4_FUSE_POSTNORM off so `res_hc` is complete after every block (the
    /// fused kernel computes the same values).
    debug_taps: Option<Arc<CudaBuffer>>,
}

impl CudaQwen4Engine {
    pub fn new(weights: Arc<Qwen4Weights>, config: EngineConfig) -> Result<Self> {
        let device = weights.device().clone();
        let stream = CudaStream::new()?;
        let ple_stream = CudaStream::new()?;
        let ple_fork_event = CudaEvent::new()?;
        let ple_join_event = CudaEvent::new()?;
        let kernels = CudaKernels::new();
        let cfg = weights.config();

        let ple_hasher = if cfg.has_ple() {
            Some(PleHasher::from_config(cfg)?)
        } else {
            None
        };

        let init_cap = config.initial_full_kv_capacity.max(256);
        let max_moe_tok = (MOE_PREFILL_MAX_PAIRS / cfg.n_experts_used.max(1)).max(1);
        let max_scratch_tok = config.default_chunk_size.min(max_moe_tok).max(MAX_VERIFY_TOKENS);

        let ple_conv_bytes = cfg.ple_conv_history() * cfg.hc_dim() * 4;
        let gdn_ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let n_gdn = cfg
            .layers
            .iter()
            .take(cfg.n_trunk_layers)
            .filter(|l| l.is_recurrent)
            .count();
        let ssm_stride = (gdn_ssm_bytes.max(16) + 255) & !255;
        let ssm_arena_a = device.alloc_zeroed(
            (n_gdn * ssm_stride).max(256),
            Some("qwen4_gdn_ssm_arena_a"),
        )?;
        let mut ple_states = Vec::with_capacity(cfg.n_trunk_layers);
        let mut gdn_states = Vec::with_capacity(cfg.n_trunk_layers);
        let mut qsa_caches = Vec::with_capacity(cfg.n_trunk_layers);
        let mut gdn_idx = 0usize;

        for lcfg in cfg.layers.iter().take(cfg.n_trunk_layers) {
            if lcfg.has_ple {
                ple_states.push(Some(
                    device.alloc_zeroed(ple_conv_bytes.max(16), Some("qwen4_ple_conv"))?,
                ));
            } else {
                ple_states.push(None);
            }
            if lcfg.is_recurrent {
                gdn_states.push(Some(GdnDeviceState::alloc_in_arena(
                    &device,
                    cfg,
                    &ssm_arena_a,
                    gdn_idx * ssm_stride,
                )?));
                gdn_idx += 1;
                qsa_caches.push(None);
            } else {
                gdn_states.push(None);
                qsa_caches.push(Some(QsaDeviceCache::alloc(
                    &device,
                    cfg,
                    lcfg.compress_ratio,
                    init_cap,
                )?));
            }
        }

        let mtp_qsa_cache = if weights.has_mtp() {
            let mcfg = &cfg.layers[cfg.n_trunk_layers];
            Some(QsaDeviceCache::alloc(
                &device,
                cfg,
                mcfg.compress_ratio,
                init_cap,
            )?)
        } else {
            None
        };

        let scratch = Qwen4Scratch::alloc(&device, cfg, max_scratch_tok)?;
        let debug_taps = if std::env::var("LOOPY_QWEN4_DEBUG_TAPS").is_ok_and(|v| v == "1") {
            let n = (2 * cfg.n_trunk_layers) * cfg.hc_dim() + cfg.hidden_size;
            Some(device.alloc_zeroed(n * 4, Some("qwen4_debug_taps"))?)
        } else {
            None
        };
        let ple_hist = if cfg.has_ple() && weights.ple_gpu().is_some() {
            Some(device.alloc_zeroed(init_cap.max(4096) * 4, Some("qwen4_ple_hist"))?)
        } else {
            None
        };

        let draft_head = if weights.has_mtp() && matches!(weights.lm_head(), Qwen4MatrixWeight::Q8_0(_)) {
            Qwen4DraftHead::alloc(&device, cfg.vocab_size)?
        } else {
            None
        };

        let l2_persist_limit = if l2_persist_enabled() && n_gdn > 0 {
            device.set_l2_persist_limit(64 * 1024 * 1024).unwrap_or(0)
        } else {
            0
        };
        if l2_persist_limit > 0 && std::env::var_os("LOOPY_VERBOSE").is_some() {
            eprintln!(
                "[loopy] GDN SSM arena: {:.2} MiB ({n_gdn} layers), L2 persist limit: {:.2} MiB",
                ssm_arena_a.len() as f64 / (1024.0 * 1024.0),
                l2_persist_limit as f64 / (1024.0 * 1024.0),
            );
        }

        Ok(Self {
            weights,
            device,
            stream,
            ple_stream,
            ple_fork_event,
            ple_join_event,
            kernels,
            config,
            ple_hasher,
            token_history: Vec::with_capacity(init_cap),
            seq_len: 0,
            mtp_kv_len: 0,
            ple_states,
            gdn_states,
            ssm_arena_a,
            l2_persist_limit,
            l2_persist_active: (0, 0),
            qsa_caches,
            mtp_qsa_cache,
            scratch,
            replay: None,
            decode_graphs: [None, None, None, None, None],
            mtp_draft_graphs: [None, None, None, None, None],
            mtp_refresh_draft_graphs: [None, None, None, None, None],
            verify_graphs: HashMap::new(),
            verify_k1_graphs: [[None, None], [None, None]],
            pending_mtp_refresh: None,
            k1_state_parity: 0,
            last_verify_was_k1_pp: false,
            warmed_up: false,
            ple_hist,
            pipe: None,
            draft_head,
            debug_taps,
        })
    }

    /// Reads the debug taps written by the last trunk forward (see `debug_taps`).
    pub fn read_debug_taps(&self) -> Result<Option<Vec<Vec<f32>>>> {
        let Some(buf) = &self.debug_taps else {
            return Ok(None);
        };
        self.stream.synchronize()?;
        let cfg = self.weights.config();
        let hc_dim = cfg.hc_dim();
        let n_layers = cfg.n_trunk_layers;
        let all = buf.read_f32(&self.stream, 2 * n_layers * hc_dim + cfg.hidden_size)?;
        let mut out: Vec<Vec<f32>> = all[..2 * n_layers * hc_dim]
            .chunks(hc_dim)
            .map(|c| c.to_vec())
            .collect();
        out.push(all[2 * n_layers * hc_dim..].to_vec());
        Ok(Some(out))
    }

    fn encode_debug_tap(&self, slot: usize, src: u64, n_tok: u32, width: usize) -> Result<()> {
        if let Some(buf) = &self.debug_taps {
            let hc_dim = self.weights.config().hc_dim();
            buf.copy_d2d_async(
                slot * hc_dim * 4,
                src + ((n_tok as usize - 1) * width * 4) as u64,
                width * 4,
                &self.stream,
            )?;
        }
        Ok(())
    }

    pub fn weights(&self) -> &Arc<Qwen4Weights> {
        &self.weights
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn has_mtp(&self) -> bool {
        self.weights.has_mtp()
    }

    pub fn warmup(&mut self) -> Result<()> {
        if !self.warmed_up {
            self.kernels.qwen4_quant_warmup(&self.stream)?;
            self.kernels.prefill_warmup(&self.stream)?;
            self.stream.synchronize()?;
            self.warmed_up = true;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        for ple in self.ple_states.iter().flatten() {
            ple.zero_async(&self.stream)?;
        }
        for gdn in self.gdn_states.iter().flatten() {
            gdn.reset(&self.stream)?;
        }
        self.stream.synchronize()?;
        self.token_history.clear();
        self.seq_len = 0;
        self.mtp_kv_len = 0;
        self.pending_mtp_refresh = None;
        self.k1_state_parity = 0;
        self.last_verify_was_k1_pp = false;
        Ok(())
    }

    fn invalidate_graphs(&mut self) {
        self.decode_graphs = [None, None, None, None, None];
        self.mtp_draft_graphs = [None, None, None, None, None];
        self.mtp_refresh_draft_graphs = [None, None, None, None, None];
        self.verify_graphs.clear();
        self.verify_k1_graphs = [[None, None], [None, None]];
    }

    fn set_l2_persist_window(&mut self, base_ptr: u64, num_bytes: u64) -> Result<()> {
        if !l2_persist_enabled() || self.l2_persist_limit == 0 {
            return Ok(());
        }
        let win_bytes = num_bytes.min(self.l2_persist_limit);
        if self.l2_persist_active == (base_ptr, win_bytes) {
            return Ok(());
        }
        self.stream
            .set_l2_persist(base_ptr, win_bytes, if win_bytes > 0 { 1.0 } else { 0.0 })?;
        self.l2_persist_active = (base_ptr, win_bytes);
        Ok(())
    }

    fn ensure_kv_capacity(&mut self, needed: usize) -> Result<()> {
        let mut grew = false;
        let cur_len = self.seq_len;
        for cache in self.qsa_caches.iter_mut().flatten() {
            if cache.capacity < needed {
                cache.grow(&self.device, &self.stream, needed, cur_len)?;
                grew = true;
            }
        }
        if let Some(mtp_cache) = self.mtp_qsa_cache.as_mut() {
            if mtp_cache.capacity < needed {
                mtp_cache.grow(&self.device, &self.stream, needed, self.mtp_kv_len)?;
                grew = true;
            }
        }
        if let Some(hist) = self.ple_hist.as_ref() {
            if hist.len() < needed * 4 {
                self.stream.synchronize()?;
                let cap = needed.next_power_of_two().max(4096);
                let new_hist = self.device.alloc_zeroed(cap * 4, Some("qwen4_ple_hist"))?;
                new_hist.copy_d2d_async(0, hist.dev_ptr(), hist.len(), &self.stream)?;
                self.stream.synchronize()?;
                self.ple_hist = Some(new_hist);
                grew = true;
            }
        }
        if grew {
            self.stream.synchronize()?;
            self.invalidate_graphs();
        }
        Ok(())
    }

    fn ensure_scratch_tokens(&mut self, needed: usize) -> Result<()> {
        if self.scratch.max_tok < needed {
            let max_moe_tok =
                (MOE_PREFILL_MAX_PAIRS / self.weights.config().n_experts_used.max(1)).max(1);
            let target = needed.min(max_moe_tok);
            if target < needed {
                return Err(EngineError::InvalidArgument(format!(
                    "chunk size {needed} exceeds MOE_PREFILL_MAX_PAIRS limit ({max_moe_tok})"
                )));
            }
            self.stream.synchronize()?;
            self.scratch = Qwen4Scratch::alloc(&self.device, self.weights.config(), target)?;
            self.invalidate_graphs();
        }
        Ok(())
    }

    fn ensure_replay_buffers(&mut self) -> Result<()> {
        if self.replay.is_none() {
            let mut replay = Qwen4ReplayBuffers::alloc(&self.device, &self.weights)?;
            if replay_multicopy_enabled() {
                // (state, snapshot, bytes) for every recurrent buffer verify can roll back.
                let mut pairs: Vec<(u64, u64, u64)> = Vec::new();
                for (il, slot) in replay.ple_slots.iter().enumerate() {
                    if let (Some(slot), Some(st)) = (slot, &self.ple_states[il]) {
                        pairs.push((st.dev_ptr(), slot.conv_snap.dev_ptr(), slot.conv_bytes as u64));
                    }
                }
                for (il, slot) in replay.gdn_slots.iter().enumerate() {
                    if let (Some(slot), Some(st)) = (slot, &self.gdn_states[il]) {
                        pairs.push((st.conv_state.dev_ptr(), slot.conv_snap.dev_ptr(), st.conv_bytes as u64));
                        pairs.push((st.ssm_state.dev_ptr(), slot.ssm_snap.dev_ptr(), st.ssm_bytes as u64));
                    }
                }
                if !pairs.is_empty() && pairs.iter().all(|&(a, b, n)| (a | b | n) % 16 == 0) {
                    let snap: Vec<u64> = pairs.iter().flat_map(|&(st, sn, n)| [sn, st, n]).collect();
                    let restore: Vec<u64> = pairs.iter().flat_map(|&(st, sn, n)| [st, sn, n]).collect();
                    let to_bytes = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
                    let snap_buf = self.device.alloc_uninit(snap.len() * 8, Some("q4_replay_snap_desc"))?;
                    snap_buf.upload_sync(&self.stream, &to_bytes(&snap))?;
                    let restore_buf = self.device.alloc_uninit(restore.len() * 8, Some("q4_replay_rest_desc"))?;
                    restore_buf.upload_sync(&self.stream, &to_bytes(&restore))?;
                    replay.multi_copy = Some(ReplayMultiCopy {
                        snap: snap_buf,
                        restore: restore_buf,
                        n: pairs.len() as u32,
                        max_bytes: pairs.iter().map(|p| p.2).max().unwrap_or(0),
                    });
                }
            }
            self.replay = Some(replay);
        }
        Ok(())
    }

    #[inline]
    fn qsa_bucket_for_pos(&self, pos: usize) -> usize {
        let cfg = self.weights.config();
        let kpool = cfg
            .layers
            .iter()
            .find(|l| !l.is_recurrent)
            .map(|l| l.compress_ratio)
            .unwrap_or(0);
        if kpool > 0 && (pos + 1) / kpool > cfg.indexer_top_k / kpool {
            4
        } else if pos < 64 {
            0
        } else if pos < 256 {
            1
        } else if pos < 1024 {
            2
        } else {
            3
        }
    }

    /// Dense QSA attention uses one split count at every position. Decode and MTP verify
    /// windows then run the same split-K arithmetic per token, so spec decoding reproduces
    /// Off output exactly. Empty splits at short positions cost a few microseconds.
    #[inline]
    fn n_splits_for_bucket(_bucket: usize) -> u32 {
        QWEN4_DENSE_ATTN_SPLITS
    }

    /// True when PLE rows are gathered on the GPU from the pinned table, so the decode
    /// graph needs no host work per token.
    fn ple_on_gpu(&self) -> bool {
        self.ple_hist.is_some()
    }

    /// True when GPU PLE gather can fork onto `ple_stream` ahead of layer 0 and join
    /// before the first PLE consumer layer (layer 1+).
    fn can_fork_ple_branch(&self) -> bool {
        ple_fork_enabled()
            && self.ple_on_gpu()
            && self.weights.trunk_layers.first().is_some_and(|l| l.ple.is_none())
            && self.weights.trunk_layers.iter().skip(1).any(|l| l.ple.is_some())
    }

    /// Enqueues the GPU PLE gather on `self.stream`. `state_ptr != 0` is graph decode mode
    /// (1 token, position and token read from `DeviceStepState`); otherwise
    /// `hist[start_pos..start_pos + n_tok]` must already hold the tokens.
    fn encode_ple_gather_gpu(&self, start_pos: u32, n_tok: u32, state_ptr: u64) -> Result<()> {
        self.encode_ple_gather_gpu_on_stream(&self.stream, start_pos, n_tok, state_ptr)
    }

    fn encode_ple_gather_gpu_on_stream(
        &self,
        stream: &CudaStream,
        start_pos: u32,
        n_tok: u32,
        state_ptr: u64,
    ) -> Result<()> {
        let (Some(pg), Some(hist), Some(hasher)) =
            (self.weights.ple_gpu(), self.ple_hist.as_ref(), self.ple_hasher.as_ref())
        else {
            return Ok(());
        };
        let out = self
            .scratch
            .ple_emb
            .as_ref()
            .ok_or_else(|| EngineError::InvalidArgument("missing device PLE buffer".into()))?;
        self.kernels.qwen4_ple_gather(
            stream,
            pg.table_dev,
            pg.ggml_type,
            pg.row_bytes,
            pg.n_rows,
            hasher.head_dim() as u32,
            hasher.n_heads() as u32,
            hasher.heads_per_ngram as u32,
            hasher.ngram_size as u32,
            hasher.eos_token_id,
            pg.params.dev_ptr(),
            hist.dev_ptr(),
            state_ptr,
            start_pos,
            n_tok,
            pg.scale,
            out.dev_ptr(),
        )?;
        Ok(())
    }

    fn encode_ple_gather_gpu_window_on_stream(
        &self,
        stream: &CudaStream,
        tok_ids_ptr: u64,
        n_tok: u32,
        state_ptr: u64,
    ) -> Result<()> {
        let (Some(pg), Some(hist), Some(hasher)) =
            (self.weights.ple_gpu(), self.ple_hist.as_ref(), self.ple_hasher.as_ref())
        else {
            return Ok(());
        };
        let out = self
            .scratch
            .ple_emb
            .as_ref()
            .ok_or_else(|| EngineError::InvalidArgument("missing device PLE buffer".into()))?;
        self.kernels.qwen4_ple_gather_window(
            stream,
            pg.table_dev,
            pg.ggml_type,
            pg.row_bytes,
            pg.n_rows,
            hasher.head_dim() as u32,
            hasher.n_heads() as u32,
            hasher.heads_per_ngram as u32,
            hasher.ngram_size as u32,
            hasher.eos_token_id,
            pg.params.dev_ptr(),
            hist.dev_ptr(),
            state_ptr,
            0,
            n_tok,
            pg.scale,
            out.dev_ptr(),
            tok_ids_ptr,
        )?;
        Ok(())
    }

    fn sync_k1_parity_to_zero(&mut self) -> Result<()> {
        if self.k1_state_parity == 0 {
            return Ok(());
        }
        if let Some(replay) = &self.replay {
            if let Some(mc) = replay.multi_copy.as_ref() {
                self.kernels.qwen4_multi_copy(&self.stream, mc.restore.dev_ptr(), mc.n, mc.max_bytes)?;
            } else {
                for (il, slot) in replay.ple_slots.iter().enumerate() {
                    if let (Some(slot), Some(ple_state)) = (slot, &self.ple_states[il]) {
                        ple_state.copy_d2d_async(
                            0,
                            slot.conv_snap.dev_ptr(),
                            slot.conv_bytes,
                            &self.stream,
                        )?;
                    }
                }
                for (il, slot) in replay.gdn_slots.iter().enumerate() {
                    if let (Some(slot), Some(gdn_state)) = (slot, &self.gdn_states[il]) {
                        gdn_state.conv_state.copy_d2d_async(
                            0,
                            slot.conv_snap.dev_ptr(),
                            gdn_state.conv_bytes,
                            &self.stream,
                        )?;
                        gdn_state.ssm_state.copy_d2d_async(
                            0,
                            slot.ssm_snap.dev_ptr(),
                            gdn_state.ssm_bytes,
                            &self.stream,
                        )?;
                    }
                }
            }
        }
        self.k1_state_parity = 0;
        Ok(())
    }

    /// Fills `ple_emb` for `token_history[start_pos..start_pos + n_tok]`. On the GPU path the
    /// caller must have uploaded the same tokens to `scratch.tok_ids` first.
    fn upload_ple_for_range(&mut self, start_pos: usize, n_tok: usize) -> Result<()> {
        if self.ple_hasher.is_none() {
            return Ok(());
        }
        if let Some(hist) = self.ple_hist.as_ref() {
            hist.copy_d2d_async(start_pos * 4, self.scratch.tok_ids.dev_ptr(), n_tok * 4, &self.stream)?;
            self.encode_ple_gather_gpu(start_pos as u32, n_tok as u32, 0)?;
            if std::env::var_os("LOOPY_QWEN4_PLE_CHECK").is_some() {
                // Debug: compare the GPU gather against the CPU reference bit for bit.
                let hasher = self.ple_hasher.as_ref().unwrap();
                let n = n_tok * hasher.output_dim();
                let mut cpu = vec![0f32; n];
                gather_ple_rows_parallel(
                    hasher,
                    self.weights.gguf(),
                    &self.token_history,
                    start_pos,
                    n_tok,
                    &mut cpu,
                )?;
                let gpu = self.scratch.ple_emb.as_ref().unwrap().read_f32(&self.stream, n)?;
                let mismatches = cpu.iter().zip(&gpu).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                eprintln!("[ple-check] pos={start_pos} n_tok={n_tok} mismatches={mismatches}/{n}");
            }
            return Ok(());
        }
        let Some(hasher) = &self.ple_hasher else {
            return Ok(());
        };
        let ple_dim = hasher.output_dim();
        let host_buf = self
            .scratch
            .host_ple
            .as_mut()
            .ok_or_else(|| EngineError::InvalidArgument("missing pinned PLE host buffer".into()))?;
        let dev_buf = self
            .scratch
            .ple_emb
            .as_ref()
            .ok_or_else(|| EngineError::InvalidArgument("missing device PLE buffer".into()))?;
        let elem_count = n_tok * ple_dim;
        let host_slice = unsafe {
            std::slice::from_raw_parts_mut(host_buf.raw_mut_ptr() as *mut f32, elem_count)
        };
        gather_ple_rows_parallel(
            hasher,
            self.weights.gguf(),
            &self.token_history,
            start_pos,
            n_tok,
            host_slice,
        )?;
        dev_buf.upload_from_pinned_async(&self.stream, host_buf, elem_count * 4)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Low-level kernel encoders (pure stream ops, CUDA-Graph-safe for n_tok=1)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_embed_lookup(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        tok_ids: u64,
        n_tok: u32,
        state_ptr: u64,
        imm_tok_id: u32,
        indirect: bool,
        out_embd: u64,
    ) -> Result<()> {
        let cfg = weights.config();
        let vocab = cfg.vocab_size as u32;
        let d = cfg.hidden_size as u32;
        match &weights.token_embd {
            Qwen4MatrixWeight::Q8_0(p) => kernels.embed_lookup_q8_0(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                vocab,
                d,
                tok_ids,
                n_tok,
                state_ptr,
                imm_tok_id,
                indirect,
                out_embd,
            )?,
            Qwen4MatrixWeight::Q6_K(p) => kernels.embed_q6k(
                stream,
                p.as_view(),
                tok_ids,
                n_tok,
                state_ptr,
                imm_tok_id,
                indirect,
                1.0,
                out_embd,
            )?,
            _ => {
                let (qt, view) = weights.token_embd_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw token_embd fallback".into())
                })?;
                kernels.embed_raw(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    vocab,
                    d,
                    tok_ids,
                    n_tok,
                    state_ptr,
                    indirect,
                    1.0,
                    out_embd,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre_mix(
        hc_w: &Qwen4HcWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &Qwen4Scratch,
        res_hc_ptr: u64,
        n_tok: u32,
        want_inject: bool,
        fuse_post: bool,
    ) -> Result<()> {
        Self::encode_hc_pre_mix_at(
            hc_w,
            cfg,
            kernels,
            stream,
            scratch,
            res_hc_ptr,
            scratch.hc_inject.dev_ptr(),
            scratch.hc_inject.dev_ptr(),
            n_tok,
            want_inject,
            fuse_post,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre_mix_at(
        hc_w: &Qwen4HcWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &Qwen4Scratch,
        res_hc_ptr: u64,
        in_inject_ptr: u64,
        out_inject_ptr: u64,
        n_tok: u32,
        want_inject: bool,
        fuse_post: bool,
    ) -> Result<()> {
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let hc_lr = cfg.hc_low_rank as u32;
        let eps = cfg.rms_norm_eps;

        if fuse_post {
            // Pending post_combine of the previous block (block_out, in_inject_ptr) fused with
            // this norm; bit-identical to qwen4_hc_post_combine followed by qwen4_grouped_rmsnorm.
            kernels.qwen4_hc_post_combine_rmsnorm(
                stream,
                res_hc_ptr,
                scratch.block_out.dev_ptr(),
                in_inject_ptr,
                hc_w.norm.dev_ptr(),
                n_tok,
                hc,
                d,
                eps,
                scratch.hc_xn.dev_ptr(),
            )?;
        } else {
            kernels.qwen4_grouped_rmsnorm(
                stream,
                res_hc_ptr,
                hc_w.norm.dev_ptr(),
                n_tok,
                hc,
                d,
                eps,
                scratch.hc_xn.dev_ptr(),
            )?;
        }

        let try_fused_hcup = |lo_stride: u32, inj_ptr: u64| -> Result<bool> {
            if !qwen4_fuse_hcup_enabled() {
                return Ok(false);
            }
            match &hc_w.up {
                Qwen4MatrixWeight::Q8_0(up) => {
                    if up.n_rows != (hc * d) as usize || up.n_cols != hc_lr as usize {
                        return Ok(false);
                    }
                    if n_tok == 1 {
                        Ok(kernels.qwen4_hc_up_collapse_q8_0(
                            stream,
                            up.qs.dev_ptr(),
                            up.scales.dev_ptr(),
                            hc,
                            d,
                            hc_lr,
                            scratch.hc_lo_inject.dev_ptr(),
                            inj_ptr,
                            scratch.hc_xn.dev_ptr(),
                            scratch.cur.dev_ptr(),
                        )?)
                    } else if n_tok <= qwen4_hcup_ntok_max() {
                        Ok(kernels.qwen4_hc_up_collapse_q8_0_ntok(
                            stream,
                            up.qs.dev_ptr(),
                            up.scales.dev_ptr(),
                            hc,
                            d,
                            hc_lr,
                            lo_stride,
                            scratch.hc_lo_inject.dev_ptr(),
                            n_tok,
                            inj_ptr,
                            scratch.hc_xn.dev_ptr(),
                            scratch.cur.dev_ptr(),
                        )?)
                    } else {
                        Ok(false)
                    }
                }
                Qwen4MatrixWeight::Q4_0(up) => {
                    if up.n_rows != (hc * d) as usize || up.n_cols != hc_lr as usize {
                        return Ok(false);
                    }
                    if n_tok == 1 {
                        Ok(kernels.qwen4_hc_up_collapse_q4_0(
                            stream,
                            up.qs.dev_ptr(),
                            up.scales.dev_ptr(),
                            hc,
                            d,
                            hc_lr,
                            scratch.hc_lo_inject.dev_ptr(),
                            inj_ptr,
                            scratch.hc_xn.dev_ptr(),
                            scratch.cur.dev_ptr(),
                        )?)
                    } else if n_tok <= qwen4_hcup_ntok_max() {
                        Ok(kernels.qwen4_hc_up_collapse_q4_0_ntok(
                            stream,
                            up.qs.dev_ptr(),
                            up.scales.dev_ptr(),
                            hc,
                            d,
                            hc_lr,
                            lo_stride,
                            scratch.hc_lo_inject.dev_ptr(),
                            n_tok,
                            inj_ptr,
                            scratch.hc_xn.dev_ptr(),
                            scratch.cur.dev_ptr(),
                        )?)
                    } else {
                        Ok(false)
                    }
                }
                Qwen4MatrixWeight::BF16 {
                    view,
                    n_rows,
                    n_cols,
                    ..
                } => {
                    if *n_rows != (hc * d) as usize || *n_cols != hc_lr as usize {
                        return Ok(false);
                    }
                    if n_tok == 1 {
                        Ok(kernels.qwen4_hc_up_collapse_bf16(
                            stream,
                            view.dev_ptr(),
                            hc,
                            d,
                            hc_lr,
                            scratch.hc_lo_inject.dev_ptr(),
                            inj_ptr,
                            scratch.hc_xn.dev_ptr(),
                            scratch.cur.dev_ptr(),
                        )?)
                    } else if n_tok <= qwen4_hcup_ntok_max() {
                        Ok(kernels.qwen4_hc_up_collapse_bf16_ntok(
                            stream,
                            view.dev_ptr(),
                            hc,
                            d,
                            hc_lr,
                            lo_stride,
                            scratch.hc_lo_inject.dev_ptr(),
                            n_tok,
                            inj_ptr,
                            scratch.hc_xn.dev_ptr(),
                            scratch.cur.dev_ptr(),
                        )?)
                    } else {
                        Ok(false)
                    }
                }
                _ => Ok(false),
            }
        };

        match &hc_w.down_proj {
            Qwen4HcDownProj::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.hc_xn.dev_ptr(),
                    n_tok,
                    scratch.hc_lo_inject.dev_ptr(),
                )?;
                let inj_ptr = if want_inject { out_inject_ptr } else { 0 };
                if try_fused_hcup(hc_lr + hc, inj_ptr)? {
                    return Ok(());
                }
                kernels.qwen4_hc_silu_scale_split(
                    stream,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    hc,
                    hc_lr,
                    scratch.hc_lo.dev_ptr(),
                    inj_ptr,
                )?;
            }
            Qwen4HcDownProj::Split { down, inject } => {
                down.encode_gemm(
                    kernels,
                    stream,
                    scratch.hc_xn.dev_ptr(),
                    n_tok,
                    scratch.hc_lo_inject.dev_ptr(),
                )?;
                if (!want_inject || inject.is_none()) && try_fused_hcup(hc_lr, 0)? {
                    return Ok(());
                }
                kernels.qwen4_hc_silu_scale_split(
                    stream,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    hc,
                    hc_lr,
                    scratch.hc_lo.dev_ptr(),
                    0,
                )?;
                if want_inject {
                    if let Some(inj_w) = inject {
                        inj_w.encode_gemm(
                            kernels,
                            stream,
                            scratch.hc_xn.dev_ptr(),
                            n_tok,
                            scratch.hc_lo_inject.dev_ptr(),
                        )?;
                        kernels.qwen4_hc_silu_scale_split(
                            stream,
                            scratch.hc_lo_inject.dev_ptr(),
                            n_tok,
                            hc,
                            0,
                            0,
                            out_inject_ptr,
                        )?;
                    }
                }
            }
        }

        hc_w.up.encode_gemm(
            kernels,
            stream,
            scratch.hc_lo.dev_ptr(),
            n_tok,
            scratch.hc_gate.dev_ptr(),
        )?;
        kernels.qwen4_hc_gate_collapse(
            stream,
            scratch.hc_xn.dev_ptr(),
            scratch.hc_gate.dev_ptr(),
            n_tok,
            hc,
            d,
            scratch.cur.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple_fusion(
        ple_w: &Qwen4PleWeights,
        ple_live: u64,
        ple_mid: u64,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &Qwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let hc_dim = cfg.hc_dim() as u32;
        let eps = cfg.rms_norm_eps;
        let ple_emb = scratch.ple_emb.as_ref().unwrap().dev_ptr();
        let ple_key = scratch.ple_key.as_ref().unwrap().dev_ptr();
        let ple_val = scratch.ple_val.as_ref().unwrap().dev_ptr();
        let ple_gated = scratch.ple_gated.as_ref().unwrap().dev_ptr();
        let ple_normed = scratch.ple_normed.as_ref().unwrap().dev_ptr();

        ple_w.ple_key.encode_gemm(kernels, stream, ple_emb, n_tok, ple_key)?;
        ple_w.ple_value.encode_gemm(kernels, stream, ple_emb, n_tok, ple_val)?;
        kernels.qwen4_ple_gate_norm(
            stream,
            ple_key,
            ple_val,
            scratch.res_hc.dev_ptr(),
            ple_w.norm_key.dev_ptr(),
            ple_w.norm_query.dev_ptr(),
            ple_w.norm_conv.dev_ptr(),
            n_tok,
            hc,
            d,
            eps,
            ple_gated,
            ple_normed,
        )?;
        if ple_mid != 0 {
            kernels.qwen4_ple_dilated_conv1d_add_pp(
                stream,
                ple_normed,
                ple_gated,
                ple_w.conv1d_f16.dev_ptr(),
                ple_live,
                n_tok,
                hc_dim,
                cfg.ple_conv_kernel as u32,
                cfg.ple_conv_dilation() as u32,
                0,
                0,
                scratch.res_hc.dev_ptr(),
                ple_mid,
            )?;
        } else {
            kernels.qwen4_ple_dilated_conv1d_add(
                stream,
                ple_normed,
                ple_gated,
                ple_w.conv1d_f16.dev_ptr(),
                ple_live,
                n_tok,
                hc_dim,
                cfg.ple_conv_kernel as u32,
                cfg.ple_conv_dilation() as u32,
                0,
                0,
                scratch.res_hc.dev_ptr(),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_layer(
        gdn_w: &Qwen4GdnWeights,
        conv_live: u64,
        conv_mid: u64,
        ssm_live: u64,
        ssm_mid: u64,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &Qwen4Scratch,
        n_tok: u32,
        replay_slot: Option<&GdnReplaySlot>,
    ) -> Result<()> {
        let conv_ch = cfg.ssm_conv_channels() as u32;
        let val_dim = cfg.ssm_value_dim() as u32;
        let h_k = cfg.ssm_group_count as u32;
        let h_v = cfg.ssm_time_step_rank as u32;
        let hd = cfg.ssm_state_size as u32;
        let d_conv = cfg.ssm_conv_kernel as u32;
        let eps = cfg.rms_norm_eps;

        // With a replay slot, the qkv projection, beta and g land directly in the slot.
        let direct = replay_slot.filter(|_| replay_direct_enabled());
        let qkv_buf = direct.map_or(scratch.gdn_qkvz.dev_ptr(), |s| s.qkv_saved.dev_ptr());
        let (beta_buf, g_buf) = direct.map_or(
            (scratch.gdn_beta.dev_ptr(), scratch.gdn_g.dev_ptr()),
            |s| (s.beta_saved.dev_ptr(), s.g_saved.dev_ptr()),
        );
        let (qkv_ptr, qkv_stride, z_ptr, z_stride, z_offset) = match &gdn_w.qkv_gate {
            Qwen4GdnQkvGate::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    qkv_buf,
                )?;
                let stride = conv_ch + val_dim;
                (qkv_buf, stride, qkv_buf, stride, conv_ch)
            }
            Qwen4GdnQkvGate::Split { qkv, gate } => {
                let qkv_p = qkv_buf;
                let z_p = scratch.gdn_qkvz.dev_ptr() + ((n_tok as usize) * (conv_ch as usize) * 4) as u64;
                qkv.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, qkv_p)?;
                gate.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, z_p)?;
                (qkv_p, conv_ch, z_p, val_dim, 0)
            }
        };

        // 1-token decode without replay: the F32 beta/alpha GEMV runs inside the conv kernel.
        let fuse_conv_ba: Option<(u64, u32, u32)> = match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(Qwen4MatrixWeight::F32 {
                view,
                n_rows,
                n_cols,
                ..
            }) if ((n_tok == 1 && replay_slot.is_none()) || (2..=8).contains(&n_tok))
                && hd == 128
                && qwen4_fuse_gdn_ba_enabled()
                && qwen4_fuse_gdn_conv_enabled() =>
            {
                Some((view.dev_ptr(), *n_rows as u32, *n_cols as u32))
            }
            _ => None,
        };
        let mut conv_done = false;
        if let Some((ba_w, ba_rows, ba_cols)) = fuse_conv_ba {
            if n_tok == 1 {
                conv_done = kernels.qwen4_gdn_conv1d_ba_1tok(
                    stream,
                    qkv_ptr,
                    gdn_w.conv1d.dev_ptr(),
                    conv_live,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    scratch.gdn_ba.dev_ptr(),
                )?;
            } else if conv_mid != 0 {
                conv_done = kernels.qwen4_gdn_conv1d_ba_ntok_pp(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    beta_buf,
                    g_buf,
                    conv_mid,
                )?;
            } else {
                conv_done = kernels.qwen4_gdn_conv1d_ba_ntok(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    beta_buf,
                    g_buf,
                )?;
            }
        }

        let (ba_ptr, alpha_ptr) = match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(_) if conv_done => (scratch.gdn_ba.dev_ptr(), 0u64),
            Qwen4GdnBetaAlpha::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.gdn_ba.dev_ptr(),
                )?;
                (scratch.gdn_ba.dev_ptr(), 0u64)
            }
            Qwen4GdnBetaAlpha::Split { beta, alpha } => {
                let b_p = scratch.gdn_ba.dev_ptr();
                let a_p = b_p + ((n_tok as usize) * (h_v as usize) * 4) as u64;
                beta.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, b_p)?;
                alpha.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, a_p)?;
                (b_p, a_p)
            }
        };

        // 1-token decode without replay: beta/decay are computed inside the recurrence kernel.
        let fuse_ba = n_tok == 1
            && replay_slot.is_none()
            && alpha_ptr == 0
            && hd == 128
            && qwen4_fuse_gdn_ba_enabled();
        let ba_done_in_conv = conv_done && n_tok > 1;
        if !fuse_ba && !ba_done_in_conv {
            kernels.qwen4_gdn_beta_decay(
                stream,
                ba_ptr,
                alpha_ptr,
                gdn_w.dt_bias.dev_ptr(),
                gdn_w.ssm_a.dev_ptr(),
                n_tok,
                h_v,
                beta_buf,
                g_buf,
            )?;
        }

        if let Some(slot) = replay_slot.filter(|_| direct.is_none()) {
            slot.qkv_saved.copy_d2d_async(
                0,
                qkv_ptr,
                (n_tok as usize) * (qkv_stride as usize) * 4,
                stream,
            )?;
            slot.g_saved.copy_d2d_async(
                0,
                scratch.gdn_g.dev_ptr(),
                (n_tok as usize) * (h_v as usize) * 4,
                stream,
            )?;
            slot.beta_saved.copy_d2d_async(
                0,
                scratch.gdn_beta.dev_ptr(),
                (n_tok as usize) * (h_v as usize) * 4,
                stream,
            )?;
        }

        if !conv_done {
            if conv_mid != 0 {
                kernels.qwen4_gdn_conv1d_silu_l2norm_pp(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    0,
                    0,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    conv_mid,
                )?;
            } else {
                kernels.qwen4_gdn_conv1d_silu_l2norm(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    0,
                    0,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                )?;
            }
        }

        let fuse_gdn_norm = qwen4_fuse_gdn_norm_enabled() && hd <= 256;
        if fuse_gdn_norm {
            if fuse_ba {
                kernels.qwen4_gdn_recurrence_1tok_ba_gated(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_ptr,
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    ssm_live,
                    h_k,
                    h_v,
                    hd,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                    scratch.gdn_done.dev_ptr(),
                )?;
            } else if ssm_mid != 0 {
                kernels.qwen4_gdn_recurrence_gated_pp(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    g_buf,
                    beta_buf,
                    ssm_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    0,
                    0,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                    scratch.gdn_done.dev_ptr(),
                    ssm_mid,
                )?;
            } else {
                kernels.qwen4_gdn_recurrence_gated(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    g_buf,
                    beta_buf,
                    ssm_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    0,
                    0,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                    scratch.gdn_done.dev_ptr(),
                )?;
            }
        } else {
            if fuse_ba {
                kernels.qwen4_gdn_recurrence_1tok_ba(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_ptr,
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    ssm_live,
                    h_k,
                    h_v,
                    hd,
                    scratch.gdn_out.dev_ptr(),
                )?;
            } else if ssm_mid != 0 {
                kernels.qwen4_gdn_recurrence_gated_pp(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    g_buf,
                    beta_buf,
                    ssm_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    0,
                    0,
                    scratch.gdn_out.dev_ptr(),
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    0,
                    ssm_mid,
                )?;
            } else {
                kernels.qwen4_gdn_recurrence(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    g_buf,
                    beta_buf,
                    ssm_live,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    0,
                    0,
                    scratch.gdn_out.dev_ptr(),
                )?;
            }

            kernels.qwen4_gdn_sigmoid_gated_rmsnorm(
                stream,
                scratch.gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                n_tok,
                h_v,
                hd,
                eps,
                scratch.gdn_out.dev_ptr(),
            )?;
        }

        gdn_w.ssm_out.encode_gemm(
            kernels,
            stream,
            scratch.gdn_out.dev_ptr(),
            n_tok,
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_indexer_kproj_update_pool(
        kernels: &CudaKernels,
        stream: &CudaStream,
        k_proj: &Qwen4MatrixWeight,
        x_ptr: u64,
        k_norm_ptr: u64,
        k_raw_cache_ptr: u64,
        k_pool_cache_ptr: u64,
        idx_k_scratch: u64,
        idx_done_ptr: u64,
        n_tok: u32,
        head_dim: u32,
        kpool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        start_pos: u32,
        state_ptr: u64,
        indirect_mode: i32,
    ) -> Result<()> {
        if let Qwen4MatrixWeight::BF16 { view, n_rows, n_cols, .. } = k_proj {
            if *n_rows == head_dim as usize
                && kernels.qwen4_qsa_indexer_kproj_update_pool_bf16(
                    stream,
                    view.dev_ptr(),
                    *n_cols as u32,
                    x_ptr,
                    k_norm_ptr,
                    k_raw_cache_ptr,
                    k_pool_cache_ptr,
                    n_tok,
                    head_dim,
                    kpool,
                    rope_dim,
                    rope_theta,
                    eps,
                    start_pos,
                    state_ptr,
                    indirect_mode,
                    idx_done_ptr,
                )?
            {
                return Ok(());
            }
        }
        k_proj.encode_gemm(kernels, stream, x_ptr, n_tok, idx_k_scratch)?;
        kernels.qwen4_qsa_indexer_update_pool_mode(
            stream,
            idx_k_scratch,
            k_norm_ptr,
            k_raw_cache_ptr,
            k_pool_cache_ptr,
            n_tok,
            head_dim,
            kpool,
            rope_dim,
            rope_theta,
            eps,
            start_pos,
            state_ptr,
            indirect_mode,
            0,
            0,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_layer(
        qsa_w: &Qwen4QsaWeights,
        qsa_cache: &QsaDeviceCache,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &Qwen4Scratch,
        n_tok: u32,
        start_pos: u32,
        indirect_pos: bool,
        _dense_splits: u32,
        use_sparse_kernel: bool,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
    ) -> Result<()> {
        let n_heads = cfg.n_heads as u32;
        let n_kv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let vd = cfg.value_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let rope_theta = cfg.rope_theta;
        let eps = cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let state_ptr = if indirect_pos {
            scratch.step_state.dev_ptr()
        } else {
            0
        };

        if qwen4_merge_qkv_enabled() && hd == vd && n_tok <= 16 {
            if let Some(qkv_w) = &qsa_w.attn_qkv {
                let q_dim = n_heads * hd;
                let kv_dim = n_kv * hd;
                let qkv_ptr = scratch.qsa_qkv.dev_ptr();
                qkv_w.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, qkv_ptr)?;
                kernels.qwen4_qsa_qknorm_rope_kvwrite_packed(
                    stream,
                    qkv_ptr,
                    qkv_ptr + (2 * q_dim as u64) * 4,
                    qkv_ptr + ((2 * q_dim + kv_dim) as u64) * 4,
                    qsa_w.attn_q_norm.dev_ptr(),
                    qsa_w.attn_k_norm.dev_ptr(),
                    qsa_cache.k_buf.dev_ptr(),
                    qsa_cache.v_buf.dev_ptr(),
                    n_tok,
                    n_heads,
                    n_kv,
                    hd,
                    rope_dim,
                    rope_theta,
                    eps,
                    start_pos,
                    state_ptr,
                    indirect_pos,
                    0,
                    0,
                    0,
                    scratch.qsa_q.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                    2 * q_dim + 2 * kv_dim,
                )?;
            } else {
                qsa_w.attn_q.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_q_full.dev_ptr(),
                )?;
                qsa_w.attn_k.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_k.dev_ptr(),
                )?;
                qsa_w.attn_v.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_v.dev_ptr(),
                )?;

                kernels.qwen4_qsa_qknorm_rope_kvwrite(
                    stream,
                    scratch.qsa_q_full.dev_ptr(),
                    scratch.qsa_k.dev_ptr(),
                    scratch.qsa_v.dev_ptr(),
                    qsa_w.attn_q_norm.dev_ptr(),
                    qsa_w.attn_k_norm.dev_ptr(),
                    qsa_cache.k_buf.dev_ptr(),
                    qsa_cache.v_buf.dev_ptr(),
                    n_tok,
                    n_heads,
                    n_kv,
                    hd,
                    rope_dim,
                    rope_theta,
                    eps,
                    start_pos,
                    state_ptr,
                    indirect_pos,
                    0,
                    0,
                    0,
                    scratch.qsa_q.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                )?;
            }
        } else {
            qsa_w.attn_q.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_q_full.dev_ptr(),
            )?;
            qsa_w.attn_k.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_k.dev_ptr(),
            )?;
            qsa_w.attn_v.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_v.dev_ptr(),
            )?;

            kernels.qwen4_qsa_qknorm_rope_kvwrite(
                stream,
                scratch.qsa_q_full.dev_ptr(),
                scratch.qsa_k.dev_ptr(),
                scratch.qsa_v.dev_ptr(),
                qsa_w.attn_q_norm.dev_ptr(),
                qsa_w.attn_k_norm.dev_ptr(),
                qsa_cache.k_buf.dev_ptr(),
                qsa_cache.v_buf.dev_ptr(),
                n_tok,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                start_pos,
                state_ptr,
                indirect_pos,
                0,
                0,
                0,
                scratch.qsa_q.dev_ptr(),
                scratch.qsa_gate.dev_ptr(),
            )?;
        }

        if let Some(idx_w) = &qsa_w.indexer {
            if let (Some(k_raw_cache), Some(k_pool_cache)) =
                (&qsa_cache.k_raw_buf, &qsa_cache.k_pool_buf)
            {
                Self::encode_indexer_kproj_update_pool(
                    kernels,
                    stream,
                    &idx_w.k_proj,
                    scratch.cur.dev_ptr(),
                    idx_w.k_norm.dev_ptr(),
                    k_raw_cache.dev_ptr(),
                    k_pool_cache.dev_ptr(),
                    scratch.qsa_idx_k.dev_ptr(),
                    scratch.idx_done.dev_ptr(),
                    n_tok,
                    cfg.indexer_head_dim as u32,
                    qsa_cache.compress_ratio as u32,
                    rope_dim,
                    rope_theta,
                    eps,
                    start_pos,
                    state_ptr,
                    i32::from(indirect_pos),
                )?;

                if use_sparse_kernel {
                    idx_w.q_proj.encode_gemm(
                        kernels,
                        stream,
                        scratch.cur.dev_ptr(),
                        n_tok,
                        scratch.qsa_idx_q.dev_ptr(),
                    )?;
                    kernels.qwen4_qsa_indexer_topk_and_attn_gated(
                        stream,
                        scratch.qsa_idx_q.dev_ptr(),
                        idx_w.q_norm.dev_ptr(),
                        k_pool_cache.dev_ptr(),
                        scratch.qsa_q.dev_ptr(),
                        qsa_cache.k_buf.dev_ptr(),
                        qsa_cache.v_buf.dev_ptr(),
                        n_tok,
                        n_heads,
                        n_kv,
                        hd,
                        cfg.indexer_n_heads as u32,
                        cfg.indexer_head_dim as u32,
                        qsa_cache.compress_ratio as u32,
                        cfg.indexer_top_k as u32,
                        rope_dim,
                        rope_theta,
                        eps,
                        attn_scale,
                        start_pos,
                        state_ptr,
                        indirect_pos,
                        0,
                        0,
                        0,
                        0,
                        0,
                        max_blocks,
                        block_scores_ptr,
                        top_blocks_ptr,
                        scratch.qsa_attn_out.dev_ptr(),
                        scratch.qsa_gate.dev_ptr(),
                    )?;
                }
            }
        }

        let mut gate_applied = use_sparse_kernel;
        if !use_sparse_kernel {
            if n_tok == 1 {
                kernels.flash_decoding_splitk_indirect_mode_gated(
                    stream,
                    scratch.qsa_q.dev_ptr(),
                    qsa_cache.k_buf.dev_ptr(),
                    qsa_cache.v_buf.dev_ptr(),
                    n_heads,
                    n_kv,
                    hd,
                    vd,
                    attn_scale,
                    0.0,
                    0,
                    0,
                    QWEN4_DENSE_ATTN_SPLITS,
                    1,
                    start_pos,
                    state_ptr,
                    if indirect_pos { 1 } else { 0 },
                    0,
                    0,
                    0,
                    0,
                    scratch.attn_partial_o.dev_ptr(),
                    scratch.attn_partial_ml.dev_ptr(),
                    scratch.qsa_attn_out.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                )?;
                gate_applied = true;
            } else if (n_tok as usize) <= MAX_VERIFY_TOKENS {
                // Verify windows: same kernel, thread count and splits as 1-token decode.
                kernels.flash_decoding_splitk_indirect_mode_wide_gated(
                    stream,
                    scratch.qsa_q.dev_ptr(),
                    qsa_cache.k_buf.dev_ptr(),
                    qsa_cache.v_buf.dev_ptr(),
                    n_heads,
                    n_kv,
                    hd,
                    vd,
                    attn_scale,
                    0.0,
                    0,
                    0,
                    QWEN4_DENSE_ATTN_SPLITS,
                    n_tok,
                    start_pos,
                    state_ptr,
                    if indirect_pos { 1 } else { 0 },
                    0,
                    0,
                    0,
                    0,
                    scratch.attn_partial_o.dev_ptr(),
                    scratch.attn_partial_ml.dev_ptr(),
                    scratch.qsa_attn_out.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                )?;
                gate_applied = true;
            } else {
                kernels.flash_attention_prefill(
                    stream,
                    scratch.qsa_q.dev_ptr(),
                    qsa_cache.k_buf.dev_ptr(),
                    qsa_cache.v_buf.dev_ptr(),
                    n_tok,
                    start_pos,
                    state_ptr,
                    indirect_pos,
                    n_heads,
                    n_kv,
                    hd,
                    vd,
                    attn_scale,
                    0.0,
                    0,
                    0,
                    0,
                    0,
                    scratch.qsa_attn_out.dev_ptr(),
                )?;
            }
        }

        if !gate_applied {
            kernels.qwen4_qsa_sigmoid_gate(
                stream,
                scratch.qsa_attn_out.dev_ptr(),
                scratch.qsa_gate.dev_ptr(),
                n_tok * n_heads * vd,
            )?;
        }

        qsa_w.attn_output.encode_gemm(
            kernels,
            stream,
            scratch.qsa_attn_out.dev_ptr(),
            n_tok,
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    fn encode_moe(
        moe_w: &Qwen4MoeWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &Qwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let d = cfg.hidden_size as u32;
        let n_exp = cfg.n_experts as u32;
        let top_k = cfg.n_experts_used as u32;
        let moe_ff = cfg.expert_ff as u32;
        let sh_ff = cfg.shared_expert_ff as u32;

        let mut routed = false;
        if qwen4_fuse_router_enabled() {
            if let Qwen4MatrixWeight::F32 {
                view,
                n_rows,
                n_cols,
                ..
            } = &moe_w.router
            {
                if *n_rows == n_exp as usize && *n_cols == d as usize {
                    if n_tok == 1 {
                        routed = kernels.qwen4_router_gemv_topk_f32(
                            stream,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            scratch.cur.dev_ptr(),
                            scratch.router_logits.dev_ptr(),
                            top_k,
                            scratch.topk_experts.dev_ptr(),
                            scratch.topk_weights.dev_ptr(),
                            scratch.router_done.dev_ptr(),
                        )?;
                    } else if (2..=qwen4_router_ntok_max()).contains(&n_tok) {
                        routed = kernels.qwen4_router_gemv_topk_f32_ntok(
                            stream,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            scratch.cur.dev_ptr(),
                            n_tok,
                            scratch.router_logits.dev_ptr(),
                            top_k,
                            scratch.topk_experts.dev_ptr(),
                            scratch.topk_weights.dev_ptr(),
                            scratch.router_done.dev_ptr(),
                        )?;
                    }
                }
            }
        }
        if !routed {
            moe_w.router.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.router_logits.dev_ptr(),
            )?;
            kernels.qwen4_router_softmax_topk(
                stream,
                scratch.router_logits.dev_ptr(),
                n_tok,
                n_exp,
                top_k,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
            )?;
        }

        let (g_qt, g_p0, g_p1) = moe_w.shexp_gate.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shared expert gate requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_gate.qtype()
            ))
        })?;
        let (u_qt, u_p0, u_p1) = moe_w.shexp_up.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shared expert up requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_up.qtype()
            ))
        })?;
        let (d_qt, d_p0, d_p1) = moe_w.shexp_down.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shared expert down requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_down.qtype()
            ))
        })?;
        if g_qt != u_qt || g_qt != d_qt {
            return Err(EngineError::Unsupported(format!(
                "Qwen4 shared expert mixed qtypes ({g_qt:?}/{u_qt:?}/{d_qt:?}) unsupported"
            )));
        }

        let fused = kernels.qwen4_moe_shexp_fused(
            stream,
            scratch.topk_experts.dev_ptr(),
            scratch.topk_weights.dev_ptr(),
            n_tok,
            top_k,
            n_exp,
            d,
            moe_ff,
            scratch.cur.dev_ptr(),
            moe_w.gate_exps.as_moe_view()?,
            moe_w.up_exps.as_moe_view()?,
            moe_w.down_exps.as_moe_view()?,
            moe_w.shexp_gate_inp.dev_ptr(),
            g_qt,
            (g_p0, g_p1),
            (u_p0, u_p1),
            (d_p0, d_p1),
            sh_ff,
            scratch.moe_slot_inter.dev_ptr(),
            scratch.block_out.dev_ptr(),
        )?;
        if fused {
            return Ok(());
        }

        let g_view = moe_w.gate_exps.as_moe_view()?;
        let u_view = moe_w.up_exps.as_moe_view()?;
        let d_view = moe_w.down_exps.as_moe_view()?;
        kernels.qwen4_moe_routed_forward(
            stream,
            scratch.topk_experts.dev_ptr(),
            scratch.topk_weights.dev_ptr(),
            n_tok,
            top_k,
            n_exp,
            d,
            moe_ff,
            scratch.cur.dev_ptr(),
            g_view,
            u_view,
            d_view,
            scratch.moe_plan.dev_ptr(),
            scratch.moe_slot_inter.dev_ptr(),
            scratch.moe_slot_out.dev_ptr(),
            scratch.block_out.dev_ptr(),
        )?;

        kernels.qwen4_shexp_swiglu_add(
            stream,
            scratch.cur.dev_ptr(),
            moe_w.shexp_gate_inp.dev_ptr(),
            g_qt,
            g_p0,
            g_p1,
            u_p0,
            u_p1,
            d_p0,
            d_p1,
            d,
            sh_ff,
            n_tok,
            scratch.shexp_inter.dev_ptr(),
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_argmax(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &Qwen4Scratch,
        cur_ptr: u64,
        n_tok: u32,
        update_state: bool,
    ) -> Result<()> {
        let state_ptr = if update_state {
            scratch.step_state.dev_ptr()
        } else {
            0
        };
        match weights.lm_head() {
            Qwen4MatrixWeight::Q6_K(p) => kernels.lm_head_q6k_argmax(
                stream,
                p.as_view(),
                cur_ptr,
                n_tok,
                scratch.argmax_partial_vals.dev_ptr(),
                scratch.argmax_partial_idxs.dev_ptr(),
                scratch.out_tokens.dev_ptr(),
                state_ptr,
                update_state,
            )?,
            Qwen4MatrixWeight::Q8_0(p) => kernels.lm_head_q8_0_argmax(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                cur_ptr,
                n_tok,
                scratch.argmax_partial_vals.dev_ptr(),
                scratch.argmax_partial_idxs.dev_ptr(),
                scratch.out_tokens.dev_ptr(),
                state_ptr,
                update_state,
            )?,
            _ => {
                let (qt, view) = weights.output_weight_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw lm_head fallback".into())
                })?;
                let cfg = weights.config();
                kernels.lm_head_raw_argmax(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    cfg.vocab_size as u32,
                    cfg.hidden_size as u32,
                    cur_ptr,
                    n_tok,
                    scratch.argmax_partial_vals.dev_ptr(),
                    scratch.argmax_partial_idxs.dev_ptr(),
                    scratch.out_tokens.dev_ptr(),
                    state_ptr,
                    update_state,
                )?;
            }
        }
        Ok(())
    }

    fn encode_lm_head_logits(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        cur_ptr: u64,
        n_tok: u32,
        logits_ptr: u64,
    ) -> Result<()> {
        match weights.lm_head() {
            Qwen4MatrixWeight::Q6_K(p) => {
                kernels.lm_head_q6k_logits(stream, p.as_view(), cur_ptr, n_tok, 0.0, logits_ptr)?
            }
            Qwen4MatrixWeight::Q8_0(p) => kernels.lm_head_q8_0_logits(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                cur_ptr,
                n_tok,
                logits_ptr,
            )?,
            _ => {
                let (qt, view) = weights.output_weight_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw lm_head fallback".into())
                })?;
                let cfg = weights.config();
                kernels.lm_head_raw_logits(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    cfg.vocab_size as u32,
                    cfg.hidden_size as u32,
                    cur_ptr,
                    n_tok,
                    0.0,
                    logits_ptr,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_layers(
        &self,
        n_tok: u32,
        start_pos: u32,
        indirect_pos: bool,
        dense_splits: u32,
        use_sparse_kernel: bool,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        save_replay: bool,
        k1_pp_parity: Option<usize>,
        join_ple_event: bool,
    ) -> Result<()> {
        let cfg = self.weights.config();
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;

        let embed_indirect = indirect_pos && n_tok == 1;
        Self::encode_embed_lookup(
            &self.weights,
            &self.kernels,
            &self.stream,
            if embed_indirect {
                0
            } else {
                self.scratch.tok_ids.dev_ptr()
            },
            n_tok,
            if embed_indirect {
                self.scratch.step_state.dev_ptr()
            } else {
                0
            },
            0,
            embed_indirect,
            self.scratch.embd.dev_ptr(),
        )?;

        self.kernels.qwen4_hc_init(
            &self.stream,
            self.scratch.embd.dev_ptr(),
            n_tok,
            hc,
            d,
            self.scratch.res_hc.dev_ptr(),
        )?;

        let fuse_post = qwen4_fuse_postnorm_enabled() && self.debug_taps.is_none();
        // A post_combine waiting to be fused into the next grouped RMSNorm.
        let mut pending_post = false;
        let mut ple_joined = !join_ple_event;
        for (il, lw) in self.weights.trunk_layers.iter().enumerate() {
            if let Some(ple_w) = &lw.ple {
                if !ple_joined {
                    self.stream.wait_event(&self.ple_join_event)?;
                    ple_joined = true;
                }
                if pending_post {
                    self.kernels.qwen4_hc_post_combine(
                        &self.stream,
                        self.scratch.res_hc.dev_ptr(),
                        self.scratch.block_out.dev_ptr(),
                        self.scratch.hc_inject.dev_ptr(),
                        n_tok,
                        hc,
                        d,
                    )?;
                    pending_post = false;
                }
                let primary = self.ple_states[il].as_ref().unwrap().dev_ptr();
                let (ple_live, ple_mid) = if let Some(parity) = k1_pp_parity {
                    let snap = self
                        .replay
                        .as_ref()
                        .unwrap()
                        .ple_slots[il]
                        .as_ref()
                        .unwrap()
                        .conv_snap
                        .dev_ptr();
                    if parity == 0 {
                        (primary, snap)
                    } else {
                        (snap, primary)
                    }
                } else {
                    (primary, 0)
                };
                Self::encode_ple_fusion(
                    ple_w,
                    ple_live,
                    ple_mid,
                    cfg,
                    &self.kernels,
                    &self.stream,
                    &self.scratch,
                    n_tok,
                )?;
                if save_replay {
                    if let Some(replay) = &self.replay {
                        if let Some(slot) = &replay.ple_slots[il] {
                            let ple_normed = self.scratch.ple_normed.as_ref().unwrap();
                            slot.normed_saved.copy_d2d_async(
                                0,
                                ple_normed.dev_ptr(),
                                (n_tok as usize) * cfg.hc_dim() * 4,
                                &self.stream,
                            )?;
                        }
                    }
                }
            }

            Self::encode_hc_pre_mix(
                &lw.hc_attn,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.res_hc.dev_ptr(),
                n_tok,
                true,
                pending_post,
            )?;
            pending_post = false;

            match &lw.attn {
                Qwen4AttentionWeights::Gdn(gdn_w) => {
                    let gdn_state = self.gdn_states[il].as_ref().unwrap();
                    let (conv_live, conv_mid, ssm_live, ssm_mid) = if let Some(parity) = k1_pp_parity {
                        let slot = self.replay.as_ref().unwrap().gdn_slots[il].as_ref().unwrap();
                        if parity == 0 {
                            (
                                gdn_state.conv_state.dev_ptr(),
                                slot.conv_snap.dev_ptr(),
                                gdn_state.ssm_state.dev_ptr(),
                                slot.ssm_snap.dev_ptr(),
                            )
                        } else {
                            (
                                slot.conv_snap.dev_ptr(),
                                gdn_state.conv_state.dev_ptr(),
                                slot.ssm_snap.dev_ptr(),
                                gdn_state.ssm_state.dev_ptr(),
                            )
                        }
                    } else {
                        (gdn_state.conv_state.dev_ptr(), 0, gdn_state.ssm_state.dev_ptr(), 0)
                    };
                    let replay_slot = if save_replay {
                        self.replay
                            .as_ref()
                            .and_then(|r| r.gdn_slots[il].as_ref())
                    } else {
                        None
                    };
                    Self::encode_gdn_layer(
                        gdn_w,
                        conv_live,
                        conv_mid,
                        ssm_live,
                        ssm_mid,
                        cfg,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        n_tok,
                        replay_slot,
                    )?;
                }
                Qwen4AttentionWeights::Qsa(qsa_w) => {
                    let qsa_cache = self.qsa_caches[il].as_ref().unwrap();
                    Self::encode_qsa_layer(
                        qsa_w,
                        qsa_cache,
                        cfg,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        n_tok,
                        start_pos,
                        indirect_pos,
                        dense_splits,
                        use_sparse_kernel,
                        max_blocks,
                        block_scores_ptr,
                        top_blocks_ptr,
                    )?;
                }
            }

            if fuse_post {
                pending_post = true;
            } else {
                self.kernels.qwen4_hc_post_combine(
                    &self.stream,
                    self.scratch.res_hc.dev_ptr(),
                    self.scratch.block_out.dev_ptr(),
                    self.scratch.hc_inject.dev_ptr(),
                    n_tok,
                    hc,
                    d,
                )?;
                self.encode_debug_tap(2 * il, self.scratch.res_hc.dev_ptr(), n_tok, cfg.hc_dim())?;
            }

            Self::encode_hc_pre_mix(
                &lw.hc_ffn,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.res_hc.dev_ptr(),
                n_tok,
                true,
                pending_post,
            )?;
            pending_post = false;

            Self::encode_moe(
                &lw.moe,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                n_tok,
            )?;

            if fuse_post {
                pending_post = true;
            } else {
                self.kernels.qwen4_hc_post_combine(
                    &self.stream,
                    self.scratch.res_hc.dev_ptr(),
                    self.scratch.block_out.dev_ptr(),
                    self.scratch.hc_inject.dev_ptr(),
                    n_tok,
                    hc,
                    d,
                )?;
                self.encode_debug_tap(2 * il + 1, self.scratch.res_hc.dev_ptr(), n_tok, cfg.hc_dim())?;
            }
        }

        // Final HC collapse (no inject); `scratch.res_hc` still holds `h_nextn`.
        Self::encode_hc_pre_mix(
            &self.weights.output_hc,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.scratch.res_hc.dev_ptr(),
            n_tok,
            false,
            pending_post,
        )?;
        self.encode_debug_tap(
            2 * cfg.n_trunk_layers,
            self.scratch.cur.dev_ptr(),
            n_tok,
            cfg.hidden_size,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_layer(
        &self,
        n_tok: u32,
        start_pos: u32,
        indirect_pos: bool,
        dense_splits: u32,
        use_sparse_kernel: bool,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        h_in_ptr: u64,
        tok_ids_ptr: u64,
        run_head_argmax: bool,
        update_state: bool,
        copy_res_to_draft: bool,
    ) -> Result<()> {
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("model has no built-in MTP layer".into()))?;
        let mtp_cache = self
            .mtp_qsa_cache
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP QSA cache".into()))?;
        let cfg = self.weights.config();
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let eh_concat = self.scratch.mtp_eh_concat.as_ref().unwrap().dev_ptr();

        Self::encode_embed_lookup(
            &self.weights,
            &self.kernels,
            &self.stream,
            if indirect_pos { 0 } else { tok_ids_ptr },
            n_tok,
            if indirect_pos {
                self.scratch.step_state.dev_ptr()
            } else {
                0
            },
            0,
            indirect_pos,
            self.scratch.embd.dev_ptr(),
        )?;

        self.kernels.qwen4_mtp_eh_concat(
            &self.stream,
            self.scratch.embd.dev_ptr(),
            h_in_ptr,
            mtp.enorm.dev_ptr(),
            mtp.hnorm.dev_ptr(),
            n_tok,
            hc,
            d,
            cfg.rms_norm_eps,
            eh_concat,
        )?;

        mtp.eh_proj.encode_gemm(
            &self.kernels,
            &self.stream,
            eh_concat,
            n_tok * hc,
            self.scratch.res_hc.dev_ptr(),
        )?;

        Self::encode_hc_pre_mix(
            &mtp.layer.hc_attn,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.scratch.res_hc.dev_ptr(),
            n_tok,
            true,
            false,
        )?;

        match &mtp.layer.attn {
            Qwen4AttentionWeights::Qsa(qsa_w) => {
                Self::encode_qsa_layer(
                    qsa_w,
                    mtp_cache,
                    cfg,
                    &self.kernels,
                    &self.stream,
                    &self.scratch,
                    n_tok,
                    start_pos,
                    indirect_pos,
                    dense_splits,
                    use_sparse_kernel,
                    max_blocks,
                    block_scores_ptr,
                    top_blocks_ptr,
                )?;
            }
            Qwen4AttentionWeights::Gdn(_) => {
                return Err(EngineError::Unsupported(
                    "Qwen4 MTP layer must be QSA attention".into(),
                ));
            }
        }

        let fuse_post = qwen4_fuse_postnorm_enabled();
        if !fuse_post {
            self.kernels.qwen4_hc_post_combine(
                &self.stream,
                self.scratch.res_hc.dev_ptr(),
                self.scratch.block_out.dev_ptr(),
                self.scratch.hc_inject.dev_ptr(),
                n_tok,
                hc,
                d,
            )?;
        }

        Self::encode_hc_pre_mix(
            &mtp.layer.hc_ffn,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.scratch.res_hc.dev_ptr(),
            n_tok,
            true,
            fuse_post,
        )?;

        Self::encode_moe(
            &mtp.layer.moe,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            n_tok,
        )?;

        self.kernels.qwen4_hc_post_combine(
            &self.stream,
            self.scratch.res_hc.dev_ptr(),
            self.scratch.block_out.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            n_tok,
            hc,
            d,
        )?;

        if copy_res_to_draft {
            let h_draft = self.scratch.mtp_h_draft.as_ref().unwrap();
            h_draft.copy_d2d_async(
                0,
                self.scratch.res_hc.dev_ptr(),
                cfg.hc_dim() * 4,
                &self.stream,
            )?;
        }

        if run_head_argmax {
            Self::encode_hc_pre_mix(
                &mtp.hc_head,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.res_hc.dev_ptr(),
                n_tok,
                false,
                false,
            )?;
            if let (Some(dh), Qwen4MatrixWeight::Q8_0(p), 1) =
                (self.draft_head.as_ref(), self.weights.lm_head(), n_tok)
            {
                self.kernels.qwen4_draft_head_q8_0(
                    &self.stream,
                    p.qs.dev_ptr(),
                    p.scales.dev_ptr(),
                    dh.n_base,
                    p.n_cols as u32,
                    self.scratch.cur.dev_ptr(),
                    if dh.n_base < p.n_rows as u32 { dh.extra_ids.dev_ptr() } else { 0 },
                    dh.n_extra.dev_ptr(),
                    self.scratch.argmax_partial_vals.dev_ptr(),
                    self.scratch.argmax_partial_idxs.dev_ptr(),
                    dh.partial_sums.dev_ptr(),
                    self.scratch.out_tokens.dev_ptr(),
                    if update_state { self.scratch.step_state.dev_ptr() } else { 0 },
                    dh.probs.dev_ptr(),
                    if update_state { self.scratch.tok_ids.dev_ptr() } else { 0 },
                )?;
                return Ok(());
            }
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                n_tok,
                update_state,
            )?;
        }

        Ok(())
    }

    fn encode_mtp_kv_refresh(
        &self,
        n_tok: u32,
        start_pos: u32,
        indirect_mode: i32,
        h_in_ptr: u64,
        tok_ids_ptr: u64,
    ) -> Result<()> {
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("model has no built-in MTP layer".into()))?;
        let mtp_cache = self
            .mtp_qsa_cache
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP QSA cache".into()))?;
        let cfg = self.weights.config();
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let eh_concat = self.scratch.mtp_eh_concat.as_ref().unwrap().dev_ptr();

        Self::encode_embed_lookup(
            &self.weights,
            &self.kernels,
            &self.stream,
            tok_ids_ptr,
            n_tok,
            0,
            0,
            false,
            self.scratch.embd.dev_ptr(),
        )?;

        self.kernels.qwen4_mtp_eh_concat(
            &self.stream,
            self.scratch.embd.dev_ptr(),
            h_in_ptr,
            mtp.enorm.dev_ptr(),
            mtp.hnorm.dev_ptr(),
            n_tok,
            hc,
            d,
            cfg.rms_norm_eps,
            eh_concat,
        )?;

        mtp.eh_proj.encode_gemm(
            &self.kernels,
            &self.stream,
            eh_concat,
            n_tok * hc,
            self.scratch.res_hc.dev_ptr(),
        )?;

        Self::encode_hc_pre_mix(
            &mtp.layer.hc_attn,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.scratch.res_hc.dev_ptr(),
            n_tok,
            true,
            false,
        )?;

        let Qwen4AttentionWeights::Qsa(qsa_w) = &mtp.layer.attn else {
            return Err(EngineError::Unsupported(
                "Qwen4 MTP layer must be QSA attention".into(),
            ));
        };
        let n_heads = cfg.n_heads as u32;
        let n_kv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let rope_theta = cfg.rope_theta;
        let eps = cfg.rms_norm_eps;
        let state_ptr = if indirect_mode != 0 {
            self.scratch.step_state.dev_ptr()
        } else {
            0
        };

        qsa_w.attn_k.encode_gemm(
            &self.kernels,
            &self.stream,
            self.scratch.cur.dev_ptr(),
            n_tok,
            self.scratch.qsa_k.dev_ptr(),
        )?;
        qsa_w.attn_v.encode_gemm(
            &self.kernels,
            &self.stream,
            self.scratch.cur.dev_ptr(),
            n_tok,
            self.scratch.qsa_v.dev_ptr(),
        )?;
        self.kernels.qwen4_qsa_qknorm_rope_kvwrite_mode(
            &self.stream,
            0,
            self.scratch.qsa_k.dev_ptr(),
            self.scratch.qsa_v.dev_ptr(),
            0,
            qsa_w.attn_k_norm.dev_ptr(),
            mtp_cache.k_buf.dev_ptr(),
            mtp_cache.v_buf.dev_ptr(),
            n_tok,
            n_heads,
            n_kv,
            hd,
            rope_dim,
            rope_theta,
            eps,
            start_pos,
            state_ptr,
            indirect_mode,
            0,
            0,
            0,
            0,
            0,
        )?;

        if let Some(idx_w) = &qsa_w.indexer {
            if let (Some(k_raw_cache), Some(k_pool_cache)) =
                (&mtp_cache.k_raw_buf, &mtp_cache.k_pool_buf)
            {
                Self::encode_indexer_kproj_update_pool(
                    &self.kernels,
                    &self.stream,
                    &idx_w.k_proj,
                    self.scratch.cur.dev_ptr(),
                    idx_w.k_norm.dev_ptr(),
                    k_raw_cache.dev_ptr(),
                    k_pool_cache.dev_ptr(),
                    self.scratch.qsa_idx_k.dev_ptr(),
                    self.scratch.idx_done.dev_ptr(),
                    n_tok,
                    cfg.indexer_head_dim as u32,
                    mtp_cache.compress_ratio as u32,
                    rope_dim,
                    rope_theta,
                    eps,
                    start_pos,
                    state_ptr,
                    indirect_mode,
                )?;
            }
        }
        Ok(())
    }

    fn flush_pending_mtp_refresh(&mut self) -> Result<()> {
        let Some(tok) = self.pending_mtp_refresh.take() else {
            return Ok(());
        };
        if !self.weights.has_mtp() {
            return Ok(());
        }
        let cfg = self.weights.config().clone();
        let refresh_pos = self.seq_len.saturating_sub(2);
        let mtp_toks_dev_ptr = {
            let host_mtp = self.scratch.host_mtp_tok_ids.as_mut().unwrap();
            host_mtp.write_pod(&[tok])?;
            let mtp_toks_dev = self.scratch.mtp_tok_ids.as_ref().unwrap();
            mtp_toks_dev.upload_from_pinned_async(&self.stream, host_mtp, 4)?;
            mtp_toks_dev.dev_ptr()
        };
        let h_saved_ptr = self.scratch.mtp_h_saved.as_ref().unwrap().dev_ptr();
        self.encode_mtp_kv_refresh(1, refresh_pos as u32, 0, h_saved_ptr, mtp_toks_dev_ptr)?;
        let h_draft = self.scratch.mtp_h_draft.as_ref().unwrap();
        let src_off = (cfg.hc_dim() * 4) as u64;
        h_draft.copy_d2d_async(0, h_saved_ptr + src_off, cfg.hc_dim() * 4, &self.stream)?;
        Ok(())
    }

    fn ensure_decode_graph(&mut self, bucket: usize) -> Result<()> {
        if self.decode_graphs[bucket].is_some() {
            return Ok(());
        }
        self.warmup()?;
        let use_sparse = bucket == 4;
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let cfg = self.weights.config();
            let mb = self
                .qsa_caches
                .iter()
                .flatten()
                .map(QsaDeviceCache::max_blocks)
                .max()
                .unwrap_or(1);
            let kpool = self
                .qsa_caches
                .iter()
                .flatten()
                .map(|c| c.compress_ratio)
                .find(|&r| r > 0)
                .unwrap_or(4);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                1,
                mb,
                n_top,
            )?;
            if reallocated {
                self.invalidate_graphs();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };
        let dense_splits = Self::n_splits_for_bucket(bucket);

        // With the GPU PLE gather the graph is self-contained: it gathers PLE rows for
        // `state.cur_tok`, and the argmax advances `state` so graphs can be queued back to back.
        self.set_l2_persist_window(self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)?;
        let gpu_ple = self.ple_on_gpu();
        let fork_ple = self.can_fork_ple_branch();
        GraphCapture::begin(&self.stream)?;
        let res = (|| -> Result<()> {
            if fork_ple {
                self.ple_fork_event.record(&self.stream)?;
                self.ple_stream.wait_event(&self.ple_fork_event)?;
                self.encode_ple_gather_gpu_on_stream(
                    &self.ple_stream,
                    0,
                    1,
                    self.scratch.step_state.dev_ptr(),
                )?;
                self.ple_join_event.record(&self.ple_stream)?;
            } else if gpu_ple {
                self.encode_ple_gather_gpu(0, 1, self.scratch.step_state.dev_ptr())?;
            }
            self.encode_trunk_layers(
                1,
                0,
                true,
                dense_splits,
                use_sparse,
                max_blocks,
                scores_ptr,
                top_ptr,
                false,
                None,
                fork_ple,
            )?;
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                1,
                gpu_ple,
            )?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                let exec = GraphCapture::end_instantiate(&self.stream)?;
                self.decode_graphs[bucket] = Some(exec);
                Ok(())
            }
            Err(e) => {
                if fork_ple {
                    let _ = self.stream.wait_event(&self.ple_join_event);
                }
                let _ = GraphCapture::end_instantiate(&self.stream);
                Err(e)
            }
        }
    }

    fn ensure_mtp_draft_graph(&mut self, bucket: usize) -> Result<()> {
        if self.mtp_draft_graphs[bucket].is_some() {
            return Ok(());
        }
        self.warmup()?;
        let use_sparse = bucket == 4;
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let cfg = self.weights.config();
            let mtp_cache = self
                .mtp_qsa_cache
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("missing MTP cache".into()))?;
            let mb = mtp_cache.max_blocks();
            let kpool = mtp_cache.compress_ratio.max(1);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                1,
                mb,
                n_top,
            )?;
            if reallocated {
                self.invalidate_graphs();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };
        let dense_splits = Self::n_splits_for_bucket(bucket);
        let h_draft_ptr = self
            .scratch
            .mtp_h_draft
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP draft hidden buffer".into()))?
            .dev_ptr();

        GraphCapture::begin(&self.stream)?;
        let res = self.encode_mtp_layer(
            1,
            0,
            true,
            dense_splits,
            use_sparse,
            max_blocks,
            scores_ptr,
            top_ptr,
            h_draft_ptr,
            0,
            true,
            true,
            true,
        );
        match res {
            Ok(()) => {
                let exec = GraphCapture::end_instantiate(&self.stream)?;
                self.mtp_draft_graphs[bucket] = Some(exec);
                Ok(())
            }
            Err(e) => {
                let _ = GraphCapture::end_instantiate(&self.stream);
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_refresh_and_draft_2tok(
        &self,
        use_sparse_kernel: bool,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        h_saved_ptr: u64,
        mtp_toks_dev_ptr: u64,
    ) -> Result<()> {
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("model has no built-in MTP layer".into()))?;
        let mtp_cache = self
            .mtp_qsa_cache
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP QSA cache".into()))?;
        let cfg = self.weights.config();
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let n_heads = cfg.n_heads as u32;
        let n_kv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let vd = cfg.value_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let rope_theta = cfg.rope_theta;
        let eps = cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let state_ptr = self.scratch.step_state.dev_ptr();
        let eh_concat = self.scratch.mtp_eh_concat.as_ref().unwrap().dev_ptr();

        // Batch token 0 (refresh_tok at cur_pos - 1) and token 1 (cur_tok at cur_pos)
        // from embed lookup through KV write and indexer K-pool update.
        Self::encode_embed_lookup(
            &self.weights,
            &self.kernels,
            &self.stream,
            mtp_toks_dev_ptr,
            2,
            0,
            0,
            false,
            self.scratch.embd.dev_ptr(),
        )?;

        self.kernels.qwen4_mtp_eh_concat(
            &self.stream,
            self.scratch.embd.dev_ptr(),
            h_saved_ptr,
            mtp.enorm.dev_ptr(),
            mtp.hnorm.dev_ptr(),
            2,
            hc,
            d,
            eps,
            eh_concat,
        )?;

        mtp.eh_proj.encode_gemm(
            &self.kernels,
            &self.stream,
            eh_concat,
            2 * hc,
            self.scratch.res_hc.dev_ptr(),
        )?;

        Self::encode_hc_pre_mix(
            &mtp.layer.hc_attn,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.scratch.res_hc.dev_ptr(),
            2,
            true,
            false,
        )?;

        let Qwen4AttentionWeights::Qsa(qsa_w) = &mtp.layer.attn else {
            return Err(EngineError::Unsupported(
                "Qwen4 MTP layer must be QSA attention".into(),
            ));
        };
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let (q_cur_ptr, gate_cur_ptr) = if qwen4_merge_qkv_enabled() && hd == vd {
            if let Some(qkv_w) = &qsa_w.attn_qkv {
                let qkv_ptr = self.scratch.qsa_qkv.dev_ptr();
                qkv_w.encode_gemm(&self.kernels, &self.stream, self.scratch.cur.dev_ptr(), 2, qkv_ptr)?;
                self.kernels.qwen4_qsa_qknorm_rope_kvwrite_packed_mode(
                    &self.stream,
                    qkv_ptr,
                    qkv_ptr + (2 * q_dim as u64) * 4,
                    qkv_ptr + ((2 * q_dim + kv_dim) as u64) * 4,
                    qsa_w.attn_q_norm.dev_ptr(),
                    qsa_w.attn_k_norm.dev_ptr(),
                    mtp_cache.k_buf.dev_ptr(),
                    mtp_cache.v_buf.dev_ptr(),
                    2,
                    n_heads,
                    n_kv,
                    hd,
                    rope_dim,
                    rope_theta,
                    eps,
                    0,
                    state_ptr,
                    3,
                    0,
                    0,
                    0,
                    self.scratch.qsa_q.dev_ptr(),
                    self.scratch.qsa_gate.dev_ptr(),
                    2 * q_dim + 2 * kv_dim,
                )?;
                (
                    self.scratch.qsa_q.dev_ptr() + (q_dim as u64) * 4,
                    self.scratch.qsa_gate.dev_ptr() + (q_dim as u64) * 4,
                )
            } else {
                qsa_w.attn_k.encode_gemm(
                    &self.kernels,
                    &self.stream,
                    self.scratch.cur.dev_ptr(),
                    2,
                    self.scratch.qsa_k.dev_ptr(),
                )?;
                qsa_w.attn_v.encode_gemm(
                    &self.kernels,
                    &self.stream,
                    self.scratch.cur.dev_ptr(),
                    2,
                    self.scratch.qsa_v.dev_ptr(),
                )?;
                self.kernels.qwen4_qsa_qknorm_rope_kvwrite_mode(
                    &self.stream,
                    0,
                    self.scratch.qsa_k.dev_ptr(),
                    self.scratch.qsa_v.dev_ptr(),
                    0,
                    qsa_w.attn_k_norm.dev_ptr(),
                    mtp_cache.k_buf.dev_ptr(),
                    mtp_cache.v_buf.dev_ptr(),
                    2,
                    n_heads,
                    n_kv,
                    hd,
                    rope_dim,
                    rope_theta,
                    eps,
                    0,
                    state_ptr,
                    3,
                    0,
                    0,
                    0,
                    0,
                    0,
                )?;
                qsa_w.attn_q.encode_gemm(
                    &self.kernels,
                    &self.stream,
                    self.scratch.cur.dev_ptr() + (d as u64) * 4,
                    1,
                    self.scratch.qsa_q_full.dev_ptr(),
                )?;
                self.kernels.qwen4_qsa_qknorm_rope_kvwrite_mode(
                    &self.stream,
                    self.scratch.qsa_q_full.dev_ptr(),
                    0,
                    0,
                    qsa_w.attn_q_norm.dev_ptr(),
                    0,
                    mtp_cache.k_buf.dev_ptr(),
                    mtp_cache.v_buf.dev_ptr(),
                    1,
                    n_heads,
                    n_kv,
                    hd,
                    rope_dim,
                    rope_theta,
                    eps,
                    0,
                    state_ptr,
                    1,
                    0,
                    0,
                    0,
                    self.scratch.qsa_q.dev_ptr(),
                    self.scratch.qsa_gate.dev_ptr(),
                )?;
                (self.scratch.qsa_q.dev_ptr(), self.scratch.qsa_gate.dev_ptr())
            }
        } else {
            qsa_w.attn_k.encode_gemm(
                &self.kernels,
                &self.stream,
                self.scratch.cur.dev_ptr(),
                2,
                self.scratch.qsa_k.dev_ptr(),
            )?;
            qsa_w.attn_v.encode_gemm(
                &self.kernels,
                &self.stream,
                self.scratch.cur.dev_ptr(),
                2,
                self.scratch.qsa_v.dev_ptr(),
            )?;
            self.kernels.qwen4_qsa_qknorm_rope_kvwrite_mode(
                &self.stream,
                0,
                self.scratch.qsa_k.dev_ptr(),
                self.scratch.qsa_v.dev_ptr(),
                0,
                qsa_w.attn_k_norm.dev_ptr(),
                mtp_cache.k_buf.dev_ptr(),
                mtp_cache.v_buf.dev_ptr(),
                2,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                0,
                state_ptr,
                3,
                0,
                0,
                0,
                0,
                0,
            )?;
            qsa_w.attn_q.encode_gemm(
                &self.kernels,
                &self.stream,
                self.scratch.cur.dev_ptr() + (d as u64) * 4,
                1,
                self.scratch.qsa_q_full.dev_ptr(),
            )?;
            self.kernels.qwen4_qsa_qknorm_rope_kvwrite_mode(
                &self.stream,
                self.scratch.qsa_q_full.dev_ptr(),
                0,
                0,
                qsa_w.attn_q_norm.dev_ptr(),
                0,
                mtp_cache.k_buf.dev_ptr(),
                mtp_cache.v_buf.dev_ptr(),
                1,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                0,
                state_ptr,
                1,
                0,
                0,
                0,
                self.scratch.qsa_q.dev_ptr(),
                self.scratch.qsa_gate.dev_ptr(),
            )?;
            (self.scratch.qsa_q.dev_ptr(), self.scratch.qsa_gate.dev_ptr())
        };

        if let Some(idx_w) = &qsa_w.indexer {
            if let (Some(k_raw_cache), Some(k_pool_cache)) =
                (&mtp_cache.k_raw_buf, &mtp_cache.k_pool_buf)
            {
                Self::encode_indexer_kproj_update_pool(
                    &self.kernels,
                    &self.stream,
                    &idx_w.k_proj,
                    self.scratch.cur.dev_ptr(),
                    idx_w.k_norm.dev_ptr(),
                    k_raw_cache.dev_ptr(),
                    k_pool_cache.dev_ptr(),
                    self.scratch.qsa_idx_k.dev_ptr(),
                    self.scratch.idx_done.dev_ptr(),
                    2,
                    cfg.indexer_head_dim as u32,
                    mtp_cache.compress_ratio as u32,
                    rope_dim,
                    rope_theta,
                    eps,
                    0,
                    state_ptr,
                    3,
                )?;
                if use_sparse_kernel {
                    idx_w.q_proj.encode_gemm(
                        &self.kernels,
                        &self.stream,
                        self.scratch.cur.dev_ptr() + (d as u64) * 4,
                        1,
                        self.scratch.qsa_idx_q.dev_ptr(),
                    )?;
                    self.kernels.qwen4_qsa_indexer_topk_and_attn_gated(
                        &self.stream,
                        self.scratch.qsa_idx_q.dev_ptr(),
                        idx_w.q_norm.dev_ptr(),
                        k_pool_cache.dev_ptr(),
                        q_cur_ptr,
                        mtp_cache.k_buf.dev_ptr(),
                        mtp_cache.v_buf.dev_ptr(),
                        1,
                        n_heads,
                        n_kv,
                        hd,
                        cfg.indexer_n_heads as u32,
                        cfg.indexer_head_dim as u32,
                        mtp_cache.compress_ratio as u32,
                        cfg.indexer_top_k as u32,
                        rope_dim,
                        rope_theta,
                        eps,
                        attn_scale,
                        0,
                        state_ptr,
                        true,
                        0,
                        0,
                        0,
                        0,
                        0,
                        max_blocks,
                        block_scores_ptr,
                        top_blocks_ptr,
                        self.scratch.qsa_attn_out.dev_ptr(),
                        gate_cur_ptr,
                    )?;
                }
            }
        }

        if !use_sparse_kernel {
            self.kernels.flash_decoding_splitk_indirect_mode_gated(
                &self.stream,
                q_cur_ptr,
                mtp_cache.k_buf.dev_ptr(),
                mtp_cache.v_buf.dev_ptr(),
                n_heads,
                n_kv,
                hd,
                vd,
                attn_scale,
                0.0,
                0,
                0,
                QWEN4_DENSE_ATTN_SPLITS,
                1,
                0,
                state_ptr,
                1,
                0,
                0,
                0,
                0,
                self.scratch.attn_partial_o.dev_ptr(),
                self.scratch.attn_partial_ml.dev_ptr(),
                self.scratch.qsa_attn_out.dev_ptr(),
                gate_cur_ptr,
            )?;
        }

        qsa_w.attn_output.encode_gemm(
            &self.kernels,
            &self.stream,
            self.scratch.qsa_attn_out.dev_ptr(),
            1,
            self.scratch.block_out.dev_ptr(),
        )?;

        let res_hc_cur = self.scratch.res_hc.dev_ptr() + (cfg.hc_dim() as u64) * 4;
        let inj_cur = self.scratch.hc_inject.dev_ptr() + (hc as u64) * 4;
        let fuse_post = qwen4_fuse_postnorm_enabled();
        if !fuse_post {
            self.kernels.qwen4_hc_post_combine(
                &self.stream,
                res_hc_cur,
                self.scratch.block_out.dev_ptr(),
                inj_cur,
                1,
                hc,
                d,
            )?;
        }

        Self::encode_hc_pre_mix_at(
            &mtp.layer.hc_ffn,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            res_hc_cur,
            inj_cur,
            self.scratch.hc_inject.dev_ptr(),
            1,
            true,
            fuse_post,
        )?;

        Self::encode_moe(
            &mtp.layer.moe,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            1,
        )?;

        self.kernels.qwen4_hc_post_combine(
            &self.stream,
            res_hc_cur,
            self.scratch.block_out.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            1,
            hc,
            d,
        )?;

        let h_draft = self.scratch.mtp_h_draft.as_ref().unwrap();
        h_draft.copy_d2d_async(0, res_hc_cur, cfg.hc_dim() * 4, &self.stream)?;

        Self::encode_hc_pre_mix_at(
            &mtp.hc_head,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            res_hc_cur,
            self.scratch.hc_inject.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            1,
            false,
            false,
        )?;

        if let (Some(dh), Qwen4MatrixWeight::Q8_0(p)) =
            (self.draft_head.as_ref(), self.weights.lm_head())
        {
            self.kernels.qwen4_draft_head_q8_0(
                &self.stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                dh.n_base,
                p.n_cols as u32,
                self.scratch.cur.dev_ptr(),
                if dh.n_base < p.n_rows as u32 { dh.extra_ids.dev_ptr() } else { 0 },
                dh.n_extra.dev_ptr(),
                self.scratch.argmax_partial_vals.dev_ptr(),
                self.scratch.argmax_partial_idxs.dev_ptr(),
                dh.partial_sums.dev_ptr(),
                self.scratch.out_tokens.dev_ptr(),
                self.scratch.step_state.dev_ptr(),
                dh.probs.dev_ptr(),
                self.scratch.tok_ids.dev_ptr(),
            )?;
            return Ok(());
        }
        Self::encode_lm_head_argmax(
            &self.weights,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.scratch.cur.dev_ptr(),
            1,
            true,
        )?;
        Ok(())
    }

    fn ensure_mtp_refresh_draft_graph(&mut self, bucket: usize) -> Result<()> {
        if self.mtp_refresh_draft_graphs[bucket].is_some() {
            return Ok(());
        }
        self.warmup()?;
        let cfg = self.weights.config().clone();
        let use_sparse = bucket == 4;
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let mtp_cache = self
                .mtp_qsa_cache
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("missing MTP cache".into()))?;
            let mb = mtp_cache.max_blocks();
            let kpool = mtp_cache.compress_ratio.max(1);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                1,
                mb,
                n_top,
            )?;
            if reallocated {
                self.invalidate_graphs();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };
        let dense_splits = Self::n_splits_for_bucket(bucket);
        let h_saved_ptr = self
            .scratch
            .mtp_h_saved
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP saved hidden buffer".into()))?
            .dev_ptr();
        let mtp_toks_dev_ptr = self
            .scratch
            .mtp_tok_ids
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP token buffer".into()))?
            .dev_ptr();
        let h_cur_ptr = h_saved_ptr + (cfg.hc_dim() * 4) as u64;
        let batch2 = mtp_batch2_enabled() && self.scratch.max_tok >= 2;

        GraphCapture::begin(&self.stream)?;
        let res = (|| -> Result<()> {
            if batch2 {
                self.encode_mtp_refresh_and_draft_2tok(
                    use_sparse,
                    max_blocks,
                    scores_ptr,
                    top_ptr,
                    h_saved_ptr,
                    mtp_toks_dev_ptr,
                )?;
            } else {
                self.encode_mtp_kv_refresh(1, 0, 3, h_saved_ptr, mtp_toks_dev_ptr)?;
                self.encode_mtp_layer(
                    1,
                    0,
                    true,
                    dense_splits,
                    use_sparse,
                    max_blocks,
                    scores_ptr,
                    top_ptr,
                    h_cur_ptr,
                    0,
                    true,
                    true,
                    true,
                )?;
            }
            Ok(())
        })();
        match res {
            Ok(()) => {
                let exec = GraphCapture::end_instantiate(&self.stream)?;
                self.mtp_refresh_draft_graphs[bucket] = Some(exec);
                Ok(())
            }
            Err(e) => {
                let _ = GraphCapture::end_instantiate(&self.stream);
                Err(e)
            }
        }
    }

    fn encode_snapshot_replay_states(&self) -> Result<()> {
        if let Some(mc) = self.replay.as_ref().and_then(|r| r.multi_copy.as_ref()) {
            return Ok(self.kernels.qwen4_multi_copy(&self.stream, mc.snap.dev_ptr(), mc.n, mc.max_bytes)?);
        }
        if let Some(replay) = &self.replay {
            for (il, slot) in replay.ple_slots.iter().enumerate() {
                if let (Some(slot), Some(ple_state)) = (slot, &self.ple_states[il]) {
                    slot.conv_snap
                        .copy_d2d_async(0, ple_state.dev_ptr(), slot.conv_bytes, &self.stream)?;
                }
            }
            for (il, slot) in replay.gdn_slots.iter().enumerate() {
                if let (Some(slot), Some(gdn_state)) = (slot, &self.gdn_states[il]) {
                    slot.conv_snap.copy_d2d_async(
                        0,
                        gdn_state.conv_state.dev_ptr(),
                        gdn_state.conv_bytes,
                        &self.stream,
                    )?;
                    slot.ssm_snap.copy_d2d_async(
                        0,
                        gdn_state.ssm_state.dev_ptr(),
                        gdn_state.ssm_bytes,
                        &self.stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn ensure_verify_graph(&mut self, n_tok: usize, use_sparse: bool) -> Result<()> {
        let key = (n_tok, use_sparse);
        if self.verify_graphs.contains_key(&key) {
            return Ok(());
        }
        self.warmup()?;
        self.ensure_replay_buffers()?;
        let cfg = self.weights.config().clone();
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let mb = self
                .qsa_caches
                .iter()
                .flatten()
                .map(QsaDeviceCache::max_blocks)
                .max()
                .unwrap_or(1);
            let kpool = self
                .qsa_caches
                .iter()
                .flatten()
                .map(|c| c.compress_ratio)
                .find(|&r| r > 0)
                .unwrap_or(4);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                n_tok,
                mb,
                n_top,
            )?;
            if reallocated {
                self.invalidate_graphs();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };

        self.set_l2_persist_window(self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)?;
        let fork_ple = self.can_fork_ple_branch();
        GraphCapture::begin(&self.stream)?;
        let res = (|| -> Result<()> {
            self.encode_snapshot_replay_states()?;
            if fork_ple {
                self.ple_fork_event.record(&self.stream)?;
                self.ple_stream.wait_event(&self.ple_fork_event)?;
                self.encode_ple_gather_gpu_window_on_stream(
                    &self.ple_stream,
                    self.scratch.tok_ids.dev_ptr(),
                    n_tok as u32,
                    self.scratch.step_state.dev_ptr(),
                )?;
                self.ple_join_event.record(&self.ple_stream)?;
            } else if self.ple_on_gpu() {
                self.encode_ple_gather_gpu_window_on_stream(
                    &self.stream,
                    self.scratch.tok_ids.dev_ptr(),
                    n_tok as u32,
                    self.scratch.step_state.dev_ptr(),
                )?;
            }
            self.encode_trunk_layers(
                n_tok as u32,
                0,
                true,
                1,
                use_sparse,
                max_blocks,
                scores_ptr,
                top_ptr,
                true,
                None,
                fork_ple,
            )?;
            if self.weights.has_mtp() {
                if let Some(h_saved) = &self.scratch.mtp_h_saved {
                    h_saved.copy_d2d_async(
                        0,
                        self.scratch.res_hc.dev_ptr(),
                        n_tok * cfg.hc_dim() * 4,
                        &self.stream,
                    )?;
                }
            }
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                n_tok as u32,
                false,
            )?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                let exec = GraphCapture::end_instantiate(&self.stream)?;
                self.verify_graphs.insert(key, exec);
                Ok(())
            }
            Err(e) => {
                if fork_ple {
                    let _ = self.stream.wait_event(&self.ple_join_event);
                }
                let _ = GraphCapture::end_instantiate(&self.stream);
                Err(e)
            }
        }
    }

    fn ensure_verify_k1_graph(&mut self, parity: usize, use_sparse: bool) -> Result<()> {
        let sparse_idx = usize::from(use_sparse);
        if self.verify_k1_graphs[parity][sparse_idx].is_some() {
            return Ok(());
        }
        self.warmup()?;
        self.ensure_replay_buffers()?;
        let cfg = self.weights.config().clone();
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let mb = self
                .qsa_caches
                .iter()
                .flatten()
                .map(QsaDeviceCache::max_blocks)
                .max()
                .unwrap_or(1);
            let kpool = self
                .qsa_caches
                .iter()
                .flatten()
                .map(|c| c.compress_ratio)
                .find(|&r| r > 0)
                .unwrap_or(4);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                2,
                mb,
                n_top,
            )?;
            if reallocated {
                self.invalidate_graphs();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };

        let (arena_ptr, arena_len) = if parity == 1 {
            let b = &self.replay.as_ref().unwrap().ssm_arena_b;
            (b.dev_ptr(), b.len() as u64)
        } else {
            (self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)
        };
        self.set_l2_persist_window(arena_ptr, arena_len)?;

        let fork_ple = self.can_fork_ple_branch();
        GraphCapture::begin(&self.stream)?;
        let res = (|| -> Result<()> {
            if fork_ple {
                self.ple_fork_event.record(&self.stream)?;
                self.ple_stream.wait_event(&self.ple_fork_event)?;
                self.encode_ple_gather_gpu_window_on_stream(
                    &self.ple_stream,
                    self.scratch.tok_ids.dev_ptr(),
                    2,
                    self.scratch.step_state.dev_ptr(),
                )?;
                self.ple_join_event.record(&self.ple_stream)?;
            } else if self.ple_on_gpu() {
                self.encode_ple_gather_gpu_window_on_stream(
                    &self.stream,
                    self.scratch.tok_ids.dev_ptr(),
                    2,
                    self.scratch.step_state.dev_ptr(),
                )?;
            }
            self.encode_trunk_layers(
                2,
                0,
                true,
                1,
                use_sparse,
                max_blocks,
                scores_ptr,
                top_ptr,
                false,
                Some(parity),
                fork_ple,
            )?;
            if self.weights.has_mtp() {
                if let Some(h_saved) = &self.scratch.mtp_h_saved {
                    h_saved.copy_d2d_async(
                        0,
                        self.scratch.res_hc.dev_ptr(),
                        2 * cfg.hc_dim() * 4,
                        &self.stream,
                    )?;
                }
            }
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                2,
                false,
            )?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                let exec = GraphCapture::end_instantiate(&self.stream)?;
                self.verify_k1_graphs[parity][sparse_idx] = Some(exec);
                Ok(())
            }
            Err(e) => {
                if fork_ple {
                    let _ = self.stream.wait_event(&self.ple_join_event);
                }
                let _ = GraphCapture::end_instantiate(&self.stream);
                Err(e)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Public Prefill / Forward / MTP / Generation API
    // -----------------------------------------------------------------------

    pub fn prefill(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<PrefillOutput> {
        self.prefill_with_mtp(tokens, sampling, false)
    }

    pub fn prefill_with_mtp(
        &mut self,
        tokens: &[u32],
        sampling: SamplingMode,
        populate_mtp: bool,
    ) -> Result<PrefillOutput> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prefill requires >= 1 token".into()));
        }
        self.warmup()?;
        self.reset()?;
        self.set_l2_persist_window(0, 0)?;
        self.ensure_kv_capacity(tokens.len() + 64)?;

        let wall_start = Instant::now();
        let cfg = self.weights.config().clone();
        let max_moe_tok = (MOE_PREFILL_MAX_PAIRS / cfg.n_experts_used.max(1)).max(1);
        let mut chunk_cap = self.config.default_chunk_size.min(max_moe_tok).max(1);
        if tokens.len() <= exact_prefill_max_tokens() {
            chunk_cap = chunk_cap.min(MAX_VERIFY_TOKENS);
        }
        self.ensure_scratch_tokens(tokens.len().min(chunk_cap))?;

        let do_mtp = populate_mtp && self.weights.has_mtp();
        let kpool = cfg
            .layers
            .iter()
            .find(|l| !l.is_recurrent)
            .map(|l| l.compress_ratio)
            .unwrap_or(0);
        let dense_limit = if kpool > 0 {
            cfg.indexer_top_k + kpool - 1
        } else {
            usize::MAX
        };

        let mut total_gpu_ms = 0.0f64;
        let mut first_token = 0u32;
        let mut last_logits = None;

        // Pre-populate token_history so PleHasher has exact prompt history across chunks.
        self.token_history.extend_from_slice(tokens);
        if let Some(dh) = self.draft_head.as_mut() {
            dh.clear();
            if do_mtp {
                dh.note(tokens);
            }
        }

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(chunk_cap);
            let chunk = &tokens[offset..offset + chunk_len];
            let is_last_chunk = offset + chunk_len == tokens.len();
            let end_pos = offset + chunk_len - 1;
            let use_sparse = kpool > 0 && (end_pos + 1) > dense_limit;

            let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
                let mb = self
                    .qsa_caches
                    .iter()
                    .flatten()
                    .map(QsaDeviceCache::max_blocks)
                    .max()
                    .unwrap_or(1);
                let n_top = (cfg.indexer_top_k / kpool).max(1);
                let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                    &self.device,
                    &self.stream,
                    chunk_len,
                    mb,
                    n_top,
                )?;
                if reallocated {
                    self.invalidate_graphs();
                }
                (mb as u32, sp, tp)
            } else {
                (0, 0, 0)
            };

            self.scratch.host_tok_ids.write_pod(chunk)?;
            self.scratch.tok_ids.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_tok_ids,
                chunk_len * 4,
            )?;
            self.upload_ple_for_range(offset, chunk_len)?;

            self.scratch.ev_start.record(&self.stream)?;

            self.encode_trunk_layers(
                chunk_len as u32,
                offset as u32,
                false,
                Self::n_splits_for_bucket(self.qsa_bucket_for_pos(end_pos)),
                use_sparse,
                max_blocks,
                scores_ptr,
                top_ptr,
                false,
                None,
                false,
            )?;

            // Save trunk `res_hc` for MTP prefill and draft step 0 before MTP runs.
            if do_mtp {
                let n_pairs = if is_last_chunk {
                    chunk_len.saturating_sub(1)
                } else {
                    chunk_len
                };
                if is_last_chunk {
                    let h_draft = self.scratch.mtp_h_draft.as_ref().unwrap();
                    let last_off = (chunk_len - 1) * cfg.hc_dim() * 4;
                    h_draft.copy_d2d_async(
                        0,
                        self.scratch.res_hc.dev_ptr() + last_off as u64,
                        cfg.hc_dim() * 4,
                        &self.stream,
                    )?;
                }
                if n_pairs > 0 {
                    let h_saved = self.scratch.mtp_h_saved.as_ref().unwrap();
                    h_saved.copy_d2d_async(
                        0,
                        self.scratch.res_hc.dev_ptr(),
                        n_pairs * cfg.hc_dim() * 4,
                        &self.stream,
                    )?;
                }
            }

            if is_last_chunk {
                let last_cur_ptr =
                    self.scratch.cur.dev_ptr() + ((chunk_len - 1) * cfg.hidden_size * 4) as u64;
                match sampling {
                    SamplingMode::Greedy => {
                        Self::encode_lm_head_argmax(
                            &self.weights,
                            &self.kernels,
                            &self.stream,
                            &self.scratch,
                            last_cur_ptr,
                            1,
                            false,
                        )?;
                        self.scratch.out_tokens.download_to_pinned_async(
                            &self.stream,
                            &mut self.scratch.host_out_tokens,
                            4,
                        )?;
                    }
                    SamplingMode::Logits => {
                        let logits_ptr =
                            self.scratch.ensure_logits(&self.device, cfg.vocab_size, 1)?;
                        Self::encode_lm_head_logits(
                            &self.weights,
                            &self.kernels,
                            &self.stream,
                            last_cur_ptr,
                            1,
                            logits_ptr,
                        )?;
                    }
                }
            }

            self.scratch.ev_end.record(&self.stream)?;
            self.stream.synchronize()?;
            total_gpu_ms += CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;

            if is_last_chunk {
                match sampling {
                    SamplingMode::Greedy => {
                        first_token = self.scratch.host_out_tokens.read_pod::<u32>()?;
                    }
                    SamplingMode::Logits => {
                        let v = self
                            .scratch
                            .logits
                            .as_ref()
                            .unwrap()
                            .read_f32(&self.stream, cfg.vocab_size)?;
                        first_token = loopy_core::greedy_argmax(&v);
                        last_logits = Some(v);
                    }
                }
            }

            // Now run MTP KV prefill on `h_saved[0..n_pairs]` safely after chunk sync so `host_tok_ids`
            // can be freely reused without any DMA hazard!
            if do_mtp {
                let n_pairs = if is_last_chunk {
                    chunk_len.saturating_sub(1)
                } else {
                    chunk_len
                };
                if n_pairs > 0 {
                    let next_toks = &tokens[offset + 1..offset + 1 + n_pairs];
                    let mtp_toks_dev = self.scratch.mtp_tok_ids.as_ref().unwrap();
                    self.scratch.host_tok_ids.write_pod(next_toks)?;
                    mtp_toks_dev.upload_from_pinned_async(
                        &self.stream,
                        &self.scratch.host_tok_ids,
                        n_pairs * 4,
                    )?;
                    let mtp_end_pos = offset + n_pairs - 1;
                    let mtp_sparse = kpool > 0 && (mtp_end_pos + 1) > dense_limit;
                    let (mtp_mb, mtp_sp, mtp_tp) = if mtp_sparse {
                        let mb = self.mtp_qsa_cache.as_ref().unwrap().max_blocks();
                        let n_top = (cfg.indexer_top_k / kpool).max(1);
                        let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                            &self.device,
                            &self.stream,
                            n_pairs,
                            mb,
                            n_top,
                        )?;
                        if reallocated {
                            self.invalidate_graphs();
                        }
                        (mb as u32, sp, tp)
                    } else {
                        (0, 0, 0)
                    };
                    let h_saved_ptr = self.scratch.mtp_h_saved.as_ref().unwrap().dev_ptr();
                    let mtp_tok_ptr = self.scratch.mtp_tok_ids.as_ref().unwrap().dev_ptr();
                    self.scratch.ev_start.record(&self.stream)?;
                    if mtp_kv_refresh_enabled() {
                        self.encode_mtp_kv_refresh(
                            n_pairs as u32,
                            offset as u32,
                            0,
                            h_saved_ptr,
                            mtp_tok_ptr,
                        )?;
                    } else {
                        self.encode_mtp_layer(
                            n_pairs as u32,
                            offset as u32,
                            false,
                            Self::n_splits_for_bucket(self.qsa_bucket_for_pos(mtp_end_pos)),
                            mtp_sparse,
                            mtp_mb,
                            mtp_sp,
                            mtp_tp,
                            h_saved_ptr,
                            mtp_tok_ptr,
                            false,
                            false,
                            false,
                        )?;
                    }
                    self.scratch.ev_end.record(&self.stream)?;
                    self.stream.synchronize()?;
                    total_gpu_ms +=
                        CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
                    self.mtp_kv_len = offset + n_pairs;
                }
            }

            offset += chunk_len;
        }

        self.seq_len = tokens.len();
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = if total_gpu_ms > 0.0 {
            (tokens.len() as f64) * (self.weights.active_bytes_per_token() as f64)
                / (total_gpu_ms * 1e6)
        } else {
            0.0
        };

        Ok(PrefillOutput {
            next_token_id: first_token,
            logits: last_logits,
            prompt_tokens: tokens.len(),
            gpu_ms: total_gpu_ms,
            wall_ms,
            eff_gb_s,
        })
    }

    pub fn forward_window(
        &mut self,
        tokens: &[u32],
        sampling: SamplingMode,
    ) -> Result<ForwardWindowOutput> {
        self.forward_window_impl(tokens, sampling, false)
    }

    /// Runs a multi-token verification pass while snapshotting GDN + PLE recurrent states
    /// and saving per-layer verify inputs so `commit_verify_replay` can roll back to any
    /// accepted prefix with 100% bit-exact FP32 equivalence to `SpecMode::Off`.
    pub fn forward_verify_with_replay(
        &mut self,
        tokens: &[u32],
        sampling: SamplingMode,
    ) -> Result<ForwardWindowOutput> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_TOKENS {
            return Err(EngineError::InvalidArgument(format!(
                "verify window len {} must be in 1..={MAX_VERIFY_TOKENS}",
                tokens.len()
            )));
        }
        self.ensure_replay_buffers()?;
        self.forward_window_impl(tokens, sampling, true)
    }

    fn forward_window_impl(
        &mut self,
        tokens: &[u32],
        sampling: SamplingMode,
        save_replay: bool,
    ) -> Result<ForwardWindowOutput> {
        let wall_start = Instant::now();
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Err(EngineError::InvalidArgument(
                "forward_window requires >= 1 token".into(),
            ));
        }
        if sampling == SamplingMode::Greedy && n_tok > MAX_VERIFY_TOKENS {
            return Err(EngineError::InvalidArgument(format!(
                "forward_window greedy n_tok={n_tok} exceeds MAX_VERIFY_TOKENS={MAX_VERIFY_TOKENS}"
            )));
        }
        self.warmup()?;
        self.flush_pending_mtp_refresh()?;
        let use_k1_pp =
            save_replay && sampling == SamplingMode::Greedy && n_tok == 2 && k1_pingpong_enabled();
        if !use_k1_pp {
            self.sync_k1_parity_to_zero()?;
        }
        let start_pos = self.seq_len;
        let end_pos = start_pos + n_tok - 1;
        self.ensure_kv_capacity(start_pos + n_tok + 64)?;
        self.ensure_scratch_tokens(n_tok)?;

        let cfg = self.weights.config().clone();
        self.token_history.extend_from_slice(tokens);

        // Fast CUDA Graph path for single-token greedy decode (not in replay mode).
        if n_tok == 1 && sampling == SamplingMode::Greedy && !save_replay {
            let bucket = self.qsa_bucket_for_pos(start_pos);
            self.ensure_decode_graph(bucket)?;

            let st = DeviceStepState {
                cur_tok: tokens[0],
                cur_pos: start_pos as u32,
                out_tok: 0,
                chain_len: 0,
                chain_tokens: [0u32; 64],
            };
            self.scratch.host_state.write_pod(&[st])?;
            self.scratch.step_state.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_state,
                std::mem::size_of::<DeviceStepState>(),
            )?;
            let t_ple = Instant::now();
            if !self.ple_on_gpu() {
                self.upload_ple_for_range(start_pos, 1)?;
            }
            let ple_us = t_ple.elapsed().as_secs_f64() * 1e6;

            self.set_l2_persist_window(self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)?;
            self.scratch.ev_start.record(&self.stream)?;
            self.decode_graphs[bucket]
                .as_ref()
                .unwrap()
                .launch(&self.stream)?;
            self.scratch.out_tokens.download_to_pinned_async(
                &self.stream,
                &mut self.scratch.host_out_tokens,
                4,
            )?;
            self.scratch.ev_end.record(&self.stream)?;
            self.stream.synchronize()?;

            let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
            let next_tok = self.scratch.host_out_tokens.read_pod::<u32>()?;
            self.seq_len = start_pos + 1;
            if decode_timing_enabled() {
                let wall_us = wall_start.elapsed().as_secs_f64() * 1e6;
                decode_timing_record(ple_us, gpu_ms as f64 * 1000.0, wall_us);
            }
            return Ok(ForwardWindowOutput {
                token_ids: vec![next_tok],
                logits: None,
                gpu_ms,
                wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let kpool = cfg
            .layers
            .iter()
            .find(|l| !l.is_recurrent)
            .map(|l| l.compress_ratio)
            .unwrap_or(0);
        let use_sparse = kpool > 0 && (end_pos + 1) / kpool > cfg.indexer_top_k / kpool;

        // Fast CUDA Graph path for speculative greedy verify (`n_tok = 2..=8`, captures
        // all 60 replay snapshots + 40 trunk layers + MTP h_saved + LM head in 1 graph launch!).
        if save_replay && sampling == SamplingMode::Greedy && (2..=8).contains(&n_tok) {
            let parity = self.k1_state_parity;
            if use_k1_pp {
                self.ensure_verify_k1_graph(parity, use_sparse)?;
            } else {
                self.ensure_verify_graph(n_tok, use_sparse)?;
            }

            let st = DeviceStepState {
                cur_tok: tokens[0],
                cur_pos: start_pos as u32,
                out_tok: 0,
                chain_len: 0,
                chain_tokens: [0u32; 64],
            };
            self.scratch.host_state.write_pod(&[st])?;
            self.scratch.step_state.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_state,
                std::mem::size_of::<DeviceStepState>(),
            )?;
            self.scratch.host_tok_ids.write_pod(tokens)?;
            self.scratch.tok_ids.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_tok_ids,
                n_tok * 4,
            )?;
            if !self.ple_on_gpu() || std::env::var_os("LOOPY_QWEN4_PLE_CHECK").is_some() {
                self.upload_ple_for_range(start_pos, n_tok)?;
            }

            let (arena_ptr, arena_len) = if use_k1_pp && parity == 1 {
                let b = &self.replay.as_ref().unwrap().ssm_arena_b;
                (b.dev_ptr(), b.len() as u64)
            } else {
                (self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)
            };
            self.set_l2_persist_window(arena_ptr, arena_len)?;
            self.scratch.ev_start.record(&self.stream)?;
            if use_k1_pp {
                self.verify_k1_graphs[parity][usize::from(use_sparse)]
                    .as_ref()
                    .unwrap()
                    .launch(&self.stream)?;
                self.last_verify_was_k1_pp = true;
            } else {
                self.verify_graphs
                    .get(&(n_tok, use_sparse))
                    .unwrap()
                    .launch(&self.stream)?;
                self.last_verify_was_k1_pp = false;
            }
            self.scratch.out_tokens.download_to_pinned_async(
                &self.stream,
                &mut self.scratch.host_out_tokens,
                n_tok * 4,
            )?;
            self.scratch.ev_end.record(&self.stream)?;
            self.stream.synchronize()?;

            let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
            let out_tokens = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_tok)?;
            self.seq_len = start_pos + n_tok;
            return Ok(ForwardWindowOutput {
                token_ids: out_tokens,
                logits: None,
                gpu_ms,
                wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
            });
        }

        self.sync_k1_parity_to_zero()?;
        self.last_verify_was_k1_pp = false;
        if save_replay {
            self.encode_snapshot_replay_states()?;
        }

        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let mb = self
                .qsa_caches
                .iter()
                .flatten()
                .map(QsaDeviceCache::max_blocks)
                .max()
                .unwrap_or(1);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                n_tok,
                mb,
                n_top,
            )?;
            if reallocated {
                self.invalidate_graphs();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };

        self.scratch.host_tok_ids.write_pod(tokens)?;
        self.scratch.tok_ids.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_tok_ids,
            n_tok * 4,
        )?;
        self.upload_ple_for_range(start_pos, n_tok)?;

        if save_replay || n_tok <= 2 {
            self.set_l2_persist_window(self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)?;
        } else {
            self.set_l2_persist_window(0, 0)?;
        }
        self.scratch.ev_start.record(&self.stream)?;
        self.encode_trunk_layers(
            n_tok as u32,
            start_pos as u32,
            false,
            Self::n_splits_for_bucket(self.qsa_bucket_for_pos(end_pos)),
            use_sparse,
            max_blocks,
            scores_ptr,
            top_ptr,
            save_replay,
            None,
            false,
        )?;

        if save_replay && self.weights.has_mtp() {
            if let Some(h_saved) = &self.scratch.mtp_h_saved {
                h_saved.copy_d2d_async(
                    0,
                    self.scratch.res_hc.dev_ptr(),
                    n_tok * cfg.hc_dim() * 4,
                    &self.stream,
                )?;
            }
        }

        let out_tokens;
        let mut out_logits = None;
        match sampling {
            SamplingMode::Greedy => {
                Self::encode_lm_head_argmax(
                    &self.weights,
                    &self.kernels,
                    &self.stream,
                    &self.scratch,
                    self.scratch.cur.dev_ptr(),
                    n_tok as u32,
                    false,
                )?;
                self.scratch.out_tokens.download_to_pinned_async(
                    &self.stream,
                    &mut self.scratch.host_out_tokens,
                    n_tok * 4,
                )?;
                self.scratch.ev_end.record(&self.stream)?;
                self.stream.synchronize()?;
                out_tokens = self
                    .scratch
                    .host_out_tokens
                    .read_pod_vec::<u32>(n_tok)?;
            }
            SamplingMode::Logits => {
                let logits_ptr = self
                    .scratch
                    .ensure_logits(&self.device, cfg.vocab_size, n_tok)?;
                Self::encode_lm_head_logits(
                    &self.weights,
                    &self.kernels,
                    &self.stream,
                    self.scratch.cur.dev_ptr(),
                    n_tok as u32,
                    logits_ptr,
                )?;
                self.scratch.ev_end.record(&self.stream)?;
                self.stream.synchronize()?;
                let v = self
                    .scratch
                    .logits
                    .as_ref()
                    .unwrap()
                    .read_f32(&self.stream, n_tok * cfg.vocab_size)?;
                let mut toks = Vec::with_capacity(n_tok);
                for t in 0..n_tok {
                    toks.push(loopy_core::greedy_argmax(
                        &v[t * cfg.vocab_size..(t + 1) * cfg.vocab_size],
                    ));
                }
                out_tokens = toks;
                out_logits = Some(v);
            }
        }

        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        self.seq_len = start_pos + n_tok;

        Ok(ForwardWindowOutput {
            token_ids: out_tokens,
            logits: out_logits,
            gpu_ms,
            wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Commits `n_keep` tokens (`1..=n_verify`) out of the previous `forward_verify_with_replay`
    /// call. When `n_keep < n_verify`, restores the pre-verify GDN + PLE snapshots and replays
    /// state-only conv1d + recurrence on `0..n_keep` (zero weight reads, 100% bit-exact with Off).
    /// When `refresh_mtp` is true, also updates `blk.40` MTP KV cache on the `accepted` tokens
    /// and stages `mtp_h_draft = mtp_h_saved[n_keep - 1]` for the next draft chain.
    pub fn commit_verify_replay(
        &mut self,
        verify_start_pos: usize,
        n_verify: usize,
        n_keep: usize,
        accepted_tokens: &[u32],
        refresh_mtp: bool,
    ) -> Result<()> {
        if n_keep == 0 || n_keep > n_verify {
            return Err(EngineError::InvalidArgument(format!(
                "commit_verify_replay: invalid n_keep={n_keep} for n_verify={n_verify}"
            )));
        }
        let cfg = self.weights.config().clone();
        let accepted = n_keep - 1;
        let was_k1_pp = self.last_verify_was_k1_pp;
        self.last_verify_was_k1_pp = false;

        if was_k1_pp {
            debug_assert_eq!(n_verify, 2);
            if n_keep < n_verify {
                self.k1_state_parity ^= 1;
                self.seq_len = verify_start_pos + n_keep;
                self.token_history.truncate(self.seq_len);
            }
        } else if n_keep < n_verify {
            if let Some(replay) = &self.replay {
                let hc_dim = cfg.hc_dim() as u32;
                let h_k = cfg.ssm_group_count as u32;
                let h_v = cfg.ssm_time_step_rank as u32;
                let hd = cfg.ssm_state_size as u32;
                let d_conv = cfg.ssm_conv_kernel as u32;
                let eps = cfg.rms_norm_eps;
                let batched = replay.multi_copy.as_ref();
                if let Some(mc) = batched {
                    self.kernels.qwen4_multi_copy(&self.stream, mc.restore.dev_ptr(), mc.n, mc.max_bytes)?;
                }

                for (il, lw) in self.weights.trunk_layers.iter().enumerate() {
                    if let (Some(ple_w), Some(ple_state), Some(slot)) =
                        (&lw.ple, &self.ple_states[il], &replay.ple_slots[il])
                    {
                        if batched.is_none() {
                            ple_state.copy_d2d_async(
                                0,
                                slot.conv_snap.dev_ptr(),
                                slot.conv_bytes,
                                &self.stream,
                            )?;
                        }
                        // State-only replay (`res_hc = 0`, `gated = 0`).
                        self.kernels.qwen4_ple_dilated_conv1d_add(
                            &self.stream,
                            slot.normed_saved.dev_ptr(),
                            0,
                            ple_w.conv1d_f16.dev_ptr(),
                            ple_state.dev_ptr(),
                            n_keep as u32,
                            hc_dim,
                            cfg.ple_conv_kernel as u32,
                            cfg.ple_conv_dilation() as u32,
                            0,
                            0,
                            0,
                        )?;
                    }
                    if let (
                        Qwen4AttentionWeights::Gdn(gdn_w),
                        Some(gdn_state),
                        Some(slot),
                    ) = (&lw.attn, &self.gdn_states[il], &replay.gdn_slots[il])
                    {
                        if batched.is_none() {
                            gdn_state.conv_state.copy_d2d_async(
                                0,
                                slot.conv_snap.dev_ptr(),
                                gdn_state.conv_bytes,
                                &self.stream,
                            )?;
                            gdn_state.ssm_state.copy_d2d_async(
                                0,
                                slot.ssm_snap.dev_ptr(),
                                gdn_state.ssm_bytes,
                                &self.stream,
                            )?;
                        }
                        self.kernels.qwen4_gdn_conv1d_silu_l2norm(
                            &self.stream,
                            slot.qkv_saved.dev_ptr(),
                            slot.qkv_stride as u32,
                            gdn_w.conv1d.dev_ptr(),
                            gdn_state.conv_state.dev_ptr(),
                            n_keep as u32,
                            h_k,
                            h_v,
                            hd,
                            hd,
                            d_conv,
                            eps,
                            0,
                            0,
                            0,
                            self.scratch.gdn_k.dev_ptr(),
                            self.scratch.gdn_v.dev_ptr(),
                        )?;
                        // State-only recurrence replay (`out = 0`).
                        self.kernels.qwen4_gdn_recurrence(
                            &self.stream,
                            self.scratch.gdn_q.dev_ptr(),
                            self.scratch.gdn_k.dev_ptr(),
                            self.scratch.gdn_v.dev_ptr(),
                            slot.g_saved.dev_ptr(),
                            slot.beta_saved.dev_ptr(),
                            gdn_state.ssm_state.dev_ptr(),
                            n_keep as u32,
                            h_k,
                            h_v,
                            hd,
                            hd,
                            0,
                            0,
                            0,
                        )?;
                    }
                }
            }
            self.seq_len = verify_start_pos + n_keep;
            self.token_history.truncate(self.seq_len);
        }

        if refresh_mtp && self.weights.has_mtp() {
            if accepted == 1
                && self.can_fuse_draft_verify()
                && mtp_kv_refresh_enabled()
                && self.seq_len >= 2
            {
                self.pending_mtp_refresh = Some(accepted_tokens[0]);
                self.mtp_kv_len = self.seq_len.saturating_sub(1);
            } else {
                self.pending_mtp_refresh = None;
                let h_saved_ptr = self.scratch.mtp_h_saved.as_ref().unwrap().dev_ptr();
                if accepted > 0 {
                    debug_assert_eq!(accepted_tokens.len(), accepted);
                    let host_mtp = self.scratch.host_mtp_tok_ids.as_mut().unwrap();
                    host_mtp.write_pod(accepted_tokens)?;
                    let mtp_toks_dev_ptr = {
                        let mtp_toks_dev = self.scratch.mtp_tok_ids.as_ref().unwrap();
                        mtp_toks_dev.upload_from_pinned_async(
                            &self.stream,
                            host_mtp,
                            accepted * 4,
                        )?;
                        mtp_toks_dev.dev_ptr()
                    };
                    if mtp_kv_refresh_enabled() {
                        self.encode_mtp_kv_refresh(
                            accepted as u32,
                            verify_start_pos as u32,
                            0,
                            h_saved_ptr,
                            mtp_toks_dev_ptr,
                        )?;
                    } else {
                        let mtp_end_pos = verify_start_pos + accepted - 1;
                        let kpool = self
                            .mtp_qsa_cache
                            .as_ref()
                            .map(|c| c.compress_ratio)
                            .unwrap_or(0);
                        let mtp_sparse =
                            kpool > 0 && (mtp_end_pos + 1) / kpool > cfg.indexer_top_k / kpool;
                        let (mtp_mb, mtp_sp, mtp_tp) = if mtp_sparse {
                            let mb = self.mtp_qsa_cache.as_ref().unwrap().max_blocks();
                            let n_top = (cfg.indexer_top_k / kpool).max(1);
                            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                                &self.device,
                                &self.stream,
                                accepted,
                                mb,
                                n_top,
                            )?;
                            if reallocated {
                                self.invalidate_graphs();
                            }
                            (mb as u32, sp, tp)
                        } else {
                            (0, 0, 0)
                        };
                        self.encode_mtp_layer(
                            accepted as u32,
                            verify_start_pos as u32,
                            false,
                            Self::n_splits_for_bucket(self.qsa_bucket_for_pos(mtp_end_pos)),
                            mtp_sparse,
                            mtp_mb,
                            mtp_sp,
                            mtp_tp,
                            h_saved_ptr,
                            mtp_toks_dev_ptr,
                            false,
                            false,
                            false,
                        )?;
                    }
                }
                // Stage trunk `h_nextn` for the new `cur_tok` (`mtp_h_saved[n_keep - 1]`).
                let h_draft = self.scratch.mtp_h_draft.as_ref().unwrap();
                let src_off = ((n_keep - 1) * cfg.hc_dim() * 4) as u64;
                h_draft.copy_d2d_async(0, h_saved_ptr + src_off, cfg.hc_dim() * 4, &self.stream)?;
                self.mtp_kv_len = self.seq_len.saturating_sub(1);
            }
        } else {
            self.pending_mtp_refresh = None;
        }

        // All replay/refresh work runs on `self.stream` using dedicated `host_mtp_tok_ids`,
        // so the next `draft_mtp_greedy` or `forward_window` chains with zero CPU-GPU sync bubble.
        Ok(())
    }

    /// Drafts `draft_len` greedy tokens using built-in MTP layer `blk.40` via chained CUDA Graphs
    /// (zero host sync between draft steps!).
    pub fn draft_mtp_greedy(&mut self, cur_tok: u32, draft_len: usize) -> Result<Vec<u32>> {
        Ok(self.draft_mtp_adaptive(cur_tok, draft_len, 0.0)?.0)
    }

    /// Notes generated tokens for the draft-head shortlist (ids above its base range).
    pub fn note_generated_tokens(&mut self, toks: &[u32]) {
        if let Some(dh) = self.draft_head.as_mut() {
            dh.note(toks);
        }
    }

    /// Drafts up to `k_max` greedy MTP tokens. With `min_p > 0` and the probability draft
    /// head, drafting stops after the first token whose draft probability is below `min_p`
    /// (one host sync per extra step). Returns the tokens and their draft probabilities
    /// (empty probabilities without the draft head).
    pub fn draft_mtp_adaptive(
        &mut self,
        cur_tok: u32,
        k_max: usize,
        min_p: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if !self.weights.has_mtp() || k_max == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        self.flush_pending_mtp_refresh()?;
        let k = k_max.min(MAX_VERIFY_TOKENS.saturating_sub(1));
        let start_mtp_pos = self.seq_len.saturating_sub(1);
        self.ensure_kv_capacity(start_mtp_pos + k + 32)?;

        // Ensure higher buckets (including sparse bucket 4) first so any indexer scratch
        // allocation + graph invalidation happens before lower dense buckets are captured.
        for step in (0..k).rev() {
            let bucket = self.qsa_bucket_for_pos(start_mtp_pos + step);
            self.ensure_mtp_draft_graph(bucket)?;
        }
        if let Some(dh) = self.draft_head.as_mut() {
            dh.sync(&self.stream)?;
        }

        let st = DeviceStepState {
            cur_tok,
            cur_pos: start_mtp_pos as u32,
            out_tok: 0,
            chain_len: 0,
            chain_tokens: [0u32; 64],
        };
        self.scratch.host_state.write_pod(&[st])?;
        self.scratch.step_state.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_state,
            std::mem::size_of::<DeviceStepState>(),
        )?;

        // Adaptive length: keep drafting while the product of draft probabilities (an estimate
        // of the chance the whole chain is accepted) stays >= `min_p`; a drafted token that
        // drops the product below `min_p` is not verified. The first token is always kept.
        let adaptive = min_p > 0.0 && k > 1 && self.draft_head.is_some();
        let mut launched = 0usize;
        let mut keep;
        loop {
            let n_launch = if adaptive { 1 } else { k };
            for _ in 0..n_launch {
                let bucket = self.qsa_bucket_for_pos(start_mtp_pos + launched);
                self.mtp_draft_graphs[bucket]
                    .as_ref()
                    .unwrap()
                    .launch(&self.stream)?;
                launched += 1;
            }
            if let Some(dh) = self.draft_head.as_mut() {
                dh.probs.download_to_pinned_async(&self.stream, &mut dh.host_probs, launched * 4)?;
            }
            if !adaptive {
                keep = launched;
                break;
            }
            self.stream.synchronize()?;
            let probs = self.draft_head.as_ref().unwrap().host_probs.read_pod_vec::<f32>(launched)?;
            let cum: f32 = probs.iter().product();
            if launched > 1 && cum < min_p {
                keep = launched - 1;
                break;
            }
            keep = launched;
            if launched >= k || cum < min_p {
                break;
            }
        }
        self.scratch.step_state.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_state,
            std::mem::size_of::<DeviceStepState>(),
        )?;
        self.stream.synchronize()?;

        let out_state = self.scratch.host_state.read_pod::<DeviceStepState>()?;
        let probs = match self.draft_head.as_ref() {
            Some(dh) => dh.host_probs.read_pod_vec::<f32>(keep)?,
            None => Vec::new(),
        };
        self.mtp_kv_len = start_mtp_pos + 1;
        Ok((out_state.chain_tokens[..keep].to_vec(), probs))
    }

    /// True when `mtp_draft_verify_fused` can run: probability draft head present and PLE rows
    /// gathered on the GPU (or no PLE), so the verify window never needs host tokens.
    pub fn can_fuse_draft_verify(&self) -> bool {
        self.draft_head.is_some()
            && (self.ple_hasher.is_none() || self.ple_on_gpu())
            && fused_spec_enabled()
    }

    /// One MTP speculative step with a single host sync. The draft head writes each draft
    /// token into `scratch.tok_ids[1..]`, so the verify graph for `[cur_tok, d_1..d_k]` is
    /// queued right behind the draft graphs. Returns `(drafts, draft_probs, verify_tokens)`.
    /// The verify pass is the same graph `forward_verify_with_replay` launches, so outputs and
    /// replay state match the two-sync path exactly.
    pub fn mtp_draft_verify_fused(
        &mut self,
        cur_tok: u32,
        k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<u32>)> {
        let n_tok = k + 1;
        if !self.can_fuse_draft_verify() || k == 0 || n_tok > 8 {
            return Err(EngineError::InvalidArgument(format!(
                "fused draft+verify unsupported for k={k}"
            )));
        }
        self.warmup()?;
        let start_pos = self.seq_len;
        let start_mtp_pos = start_pos.saturating_sub(1);
        let end_pos = start_pos + n_tok - 1;
        let use_k1_pp = k == 1 && k1_pingpong_enabled();
        if !use_k1_pp {
            self.sync_k1_parity_to_zero()?;
        }
        let use_refresh_graph = k == 1
            && self.pending_mtp_refresh.is_some()
            && start_mtp_pos >= 1
            && mtp_kv_refresh_enabled();
        if !use_refresh_graph && self.pending_mtp_refresh.is_some() {
            self.flush_pending_mtp_refresh()?;
        }
        let parity = self.k1_state_parity;
        self.ensure_kv_capacity(start_pos + n_tok + 64)?;
        self.ensure_scratch_tokens(n_tok)?;
        self.ensure_replay_buffers()?;
        let cfg = self.weights.config().clone();
        let kpool = cfg
            .layers
            .iter()
            .find(|l| !l.is_recurrent)
            .map(|l| l.compress_ratio)
            .unwrap_or(0);
        let use_sparse = kpool > 0 && (end_pos + 1) / kpool > cfg.indexer_top_k / kpool;
        let sparse_idx = usize::from(use_sparse);
        // Verify capture can grow the indexer scratch and drop every graph, so capture it first
        // and re-check after the draft graphs.
        for _ in 0..3 {
            if use_k1_pp {
                self.ensure_verify_k1_graph(parity, use_sparse)?;
            } else {
                self.ensure_verify_graph(n_tok, use_sparse)?;
            }
            if use_refresh_graph {
                let bucket = self.qsa_bucket_for_pos(start_mtp_pos);
                self.ensure_mtp_refresh_draft_graph(bucket)?;
            } else {
                for step in (0..k).rev() {
                    let bucket = self.qsa_bucket_for_pos(start_mtp_pos + step);
                    self.ensure_mtp_draft_graph(bucket)?;
                }
            }
            let has_verify = if use_k1_pp {
                self.verify_k1_graphs[parity][sparse_idx].is_some()
            } else {
                self.verify_graphs.contains_key(&(n_tok, use_sparse))
            };
            let has_draft = if use_refresh_graph {
                self.mtp_refresh_draft_graphs[self.qsa_bucket_for_pos(start_mtp_pos)].is_some()
            } else {
                (0..k).all(|step| {
                    self.mtp_draft_graphs[self.qsa_bucket_for_pos(start_mtp_pos + step)].is_some()
                })
            };
            if has_verify && has_draft {
                break;
            }
        }
        let has_verify = if use_k1_pp {
            self.verify_k1_graphs[parity][sparse_idx].is_some()
        } else {
            self.verify_graphs.contains_key(&(n_tok, use_sparse))
        };
        let has_draft = if use_refresh_graph {
            self.mtp_refresh_draft_graphs[self.qsa_bucket_for_pos(start_mtp_pos)].is_some()
        } else {
            (0..k).all(|step| {
                self.mtp_draft_graphs[self.qsa_bucket_for_pos(start_mtp_pos + step)].is_some()
            })
        };
        let captured = has_verify && has_draft;
        if !captured {
            // Captures kept invalidating each other (indexer scratch growth). Run the same step
            // as draft, sync, verify: the same graphs run, so the tokens are identical.
            let (drafts, probs) = self.draft_mtp_adaptive(cur_tok, k, 0.0)?;
            let mut window = Vec::with_capacity(1 + drafts.len());
            window.push(cur_tok);
            window.extend_from_slice(&drafts);
            let verify = self.forward_verify_with_replay(&window, SamplingMode::Greedy)?;
            return Ok((drafts, probs, verify.token_ids));
        }
        if let Some(dh) = self.draft_head.as_mut() {
            dh.sync(&self.stream)?;
        }

        if use_refresh_graph {
            if let Some(refresh_tok) = self.pending_mtp_refresh.take() {
                let host_mtp = self.scratch.host_mtp_tok_ids.as_mut().unwrap();
                let mtp_toks_dev = self.scratch.mtp_tok_ids.as_ref().unwrap();
                if mtp_batch2_enabled() && self.scratch.max_tok >= 2 {
                    host_mtp.write_pod(&[refresh_tok, cur_tok])?;
                    mtp_toks_dev.upload_from_pinned_async(&self.stream, host_mtp, 8)?;
                } else {
                    host_mtp.write_pod(&[refresh_tok])?;
                    mtp_toks_dev.upload_from_pinned_async(&self.stream, host_mtp, 4)?;
                }
            }
        }

        let draft_st = DeviceStepState {
            cur_tok,
            cur_pos: start_mtp_pos as u32,
            out_tok: 0,
            chain_len: 0,
            chain_tokens: [0u32; 64],
        };
        self.scratch.host_state.write_pod(&[draft_st])?;
        self.scratch.step_state.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_state,
            std::mem::size_of::<DeviceStepState>(),
        )?;
        self.scratch.host_tok_ids.write_pod(&[cur_tok])?;
        self.scratch
            .tok_ids
            .upload_from_pinned_async(&self.stream, &self.scratch.host_tok_ids, 4)?;
        if use_refresh_graph {
            let bucket = self.qsa_bucket_for_pos(start_mtp_pos);
            self.mtp_refresh_draft_graphs[bucket]
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("MTP refresh draft graph missing".into()))?
                .launch(&self.stream)?;
        } else {
            for step in 0..k {
                let bucket = self.qsa_bucket_for_pos(start_mtp_pos + step);
                // Checked above; nothing in between drops graphs.
                self.mtp_draft_graphs[bucket]
                    .as_ref()
                    .ok_or_else(|| EngineError::Unsupported("MTP draft graph missing".into()))?
                    .launch(&self.stream)?;
            }
        }
        self.mtp_kv_len = start_mtp_pos + 1;

        let verify_st = DeviceStepState {
            cur_tok,
            cur_pos: start_pos as u32,
            out_tok: 0,
            chain_len: 0,
            chain_tokens: [0u32; 64],
        };
        {
            let dh = self.draft_head.as_mut().unwrap();
            dh.host_verify_state.write_pod(&[verify_st])?;
            self.scratch.step_state.upload_from_pinned_async(
                &self.stream,
                &dh.host_verify_state,
                std::mem::size_of::<DeviceStepState>(),
            )?;
        }
        if !self.ple_on_gpu() {
            self.upload_ple_for_range(start_pos, n_tok)?;
        }
        let (arena_ptr, arena_len) = if use_k1_pp && parity == 1 {
            let b = &self.replay.as_ref().unwrap().ssm_arena_b;
            (b.dev_ptr(), b.len() as u64)
        } else {
            (self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)
        };
        self.set_l2_persist_window(arena_ptr, arena_len)?;
        if use_k1_pp {
            self.verify_k1_graphs[parity][sparse_idx]
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("verify k1 graph missing".into()))?
                .launch(&self.stream)?;
            self.last_verify_was_k1_pp = true;
        } else {
            self.verify_graphs
                .get(&(n_tok, use_sparse))
                .ok_or_else(|| EngineError::Unsupported("verify graph missing".into()))?
                .launch(&self.stream)?;
            self.last_verify_was_k1_pp = false;
        }
        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_tok * 4,
        )?;
        {
            let dh = self.draft_head.as_mut().unwrap();
            self.scratch
                .tok_ids
                .download_to_pinned_async(&self.stream, &mut dh.host_window, n_tok * 4)?;
            dh.probs.download_to_pinned_async(&self.stream, &mut dh.host_probs, k * 4)?;
        }
        self.stream.synchronize()?;

        let dh = self.draft_head.as_ref().unwrap();
        let window = dh.host_window.read_pod_vec::<u32>(n_tok)?;
        let probs = dh.host_probs.read_pod_vec::<f32>(k)?;
        let verify_tokens = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_tok)?;
        self.token_history.extend_from_slice(&window);
        self.seq_len = start_pos + n_tok;
        Ok((window[1..].to_vec(), probs, verify_tokens))
    }

    /// Writes the MTP cache entry at `seq_len - 1` for `cur_tok` with one draft-graph step and
    /// no host sync, for steps whose draft tokens come from elsewhere (suffix). The token the
    /// step drafts is discarded; the following verify upload overwrites `tok_ids`.
    fn mtp_advance_async(&mut self, cur_tok: u32, n_verify: usize) -> Result<()> {
        self.flush_pending_mtp_refresh()?;
        if self.draft_head.is_none() || !(2..=8).contains(&n_verify) {
            let _ = self.draft_mtp_greedy(cur_tok, 1)?;
            return Ok(());
        }
        let pos = self.seq_len.saturating_sub(1);
        self.ensure_kv_capacity(self.seq_len + n_verify + 64)?;
        // Capture the verify graph the caller is about to launch before queueing the draft
        // step, so no capture happens behind pending work.
        let cfg = self.weights.config();
        let kpool = cfg.layers.iter().find(|l| !l.is_recurrent).map(|l| l.compress_ratio).unwrap_or(0);
        let end_pos = self.seq_len + n_verify - 1;
        let use_sparse = kpool > 0 && (end_pos + 1) / kpool > cfg.indexer_top_k / kpool;
        self.ensure_scratch_tokens(n_verify)?;
        self.ensure_verify_graph(n_verify, use_sparse)?;
        let bucket = self.qsa_bucket_for_pos(pos);
        self.ensure_mtp_draft_graph(bucket)?;
        if !self.verify_graphs.contains_key(&(n_verify, use_sparse)) {
            self.ensure_verify_graph(n_verify, use_sparse)?;
            self.ensure_mtp_draft_graph(bucket)?;
        }
        let st = DeviceStepState {
            cur_tok,
            cur_pos: pos as u32,
            out_tok: 0,
            chain_len: 0,
            chain_tokens: [0u32; 64],
        };
        let dh = self.draft_head.as_mut().unwrap();
        dh.sync(&self.stream)?;
        // `host_verify_state`, not `scratch.host_state`: the verify that follows rewrites
        // `scratch.host_state` before this upload has necessarily run.
        dh.host_verify_state.write_pod(&[st])?;
        self.scratch.step_state.upload_from_pinned_async(
            &self.stream,
            &dh.host_verify_state,
            std::mem::size_of::<DeviceStepState>(),
        )?;
        self.mtp_draft_graphs[bucket].as_ref().unwrap().launch(&self.stream)?;
        self.mtp_kv_len = pos + 1;
        Ok(())
    }

    /// Direct single-step MTP logits + `h_nextn` helper for CPU-vs-CUDA parity testing.
    pub fn forward_mtp_step_logits(
        &mut self,
        token_id: u32,
        pos: usize,
        h_prev: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = self.weights.config().clone();
        if h_prev.len() != cfg.hc_dim() {
            return Err(EngineError::InvalidArgument(format!(
                "h_prev len {} != hc_dim {}",
                h_prev.len(),
                cfg.hc_dim()
            )));
        }
        self.warmup()?;
        self.flush_pending_mtp_refresh()?;
        self.ensure_kv_capacity(pos + 16)?;

        let h_draft_ptr = {
            let h_draft = self
                .scratch
                .mtp_h_draft
                .as_ref()
                .ok_or_else(|| EngineError::Unsupported("model has no built-in MTP layer".into()))?;
            let h_bytes = unsafe {
                std::slice::from_raw_parts(h_prev.as_ptr() as *const u8, h_prev.len() * 4)
            };
            h_draft.upload_sync(&self.stream, h_bytes)?;
            h_draft.dev_ptr()
        };

        let tok_arr = [token_id];
        self.scratch.host_tok_ids.write_pod(&tok_arr)?;
        let mtp_tok_ptr = {
            let mtp_toks = self.scratch.mtp_tok_ids.as_ref().unwrap();
            mtp_toks.upload_from_pinned_async(&self.stream, &self.scratch.host_tok_ids, 4)?;
            mtp_toks.dev_ptr()
        };

        let kpool = self
            .mtp_qsa_cache
            .as_ref()
            .map(|c| c.compress_ratio)
            .unwrap_or(0);
        let use_sparse = kpool > 0 && (pos + 1) / kpool > cfg.indexer_top_k / kpool;
        let (mb, sp, tp) = if use_sparse {
            let mb = self.mtp_qsa_cache.as_ref().unwrap().max_blocks();
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                1,
                mb,
                n_top,
            )?;
            if reallocated {
                self.invalidate_graphs();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };

        self.encode_mtp_layer(
            1,
            pos as u32,
            false,
            Self::n_splits_for_bucket(self.qsa_bucket_for_pos(pos)),
            use_sparse,
            mb,
            sp,
            tp,
            h_draft_ptr,
            mtp_tok_ptr,
            false,
            false,
            false,
        )?;

        let mtp = self.weights.mtp.as_ref().unwrap();
        Self::encode_hc_pre_mix(
            &mtp.hc_head,
            &cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.scratch.res_hc.dev_ptr(),
            1,
            false,
            false,
        )?;
        let logits_ptr = self.scratch.ensure_logits(&self.device, cfg.vocab_size, 1)?;
        Self::encode_lm_head_logits(
            &self.weights,
            &self.kernels,
            &self.stream,
            self.scratch.cur.dev_ptr(),
            1,
            logits_ptr,
        )?;
        self.stream.synchronize()?;

        let logits = self
            .scratch
            .logits
            .as_ref()
            .unwrap()
            .read_f32(&self.stream, cfg.vocab_size)?;
        let h_out = self.scratch.res_hc.read_f32(&self.stream, cfg.hc_dim())?;

        self.mtp_kv_len = pos + 1;
        Ok((logits, h_out))
    }

    /// Greedy 1-token decode with up to `depth` CUDA graphs in flight. Needs the GPU PLE
    /// gather, which makes each decode graph self-contained: it reads its token and position
    /// from `DeviceStepState` and the argmax advances that state for the next graph. The host
    /// only copies each output token into a pinned ring and waits on per-slot events.
    ///
    /// `emit` returns false to stop. Up to `depth - 1` queued steps may run past the stop;
    /// their KV and recurrent-state writes are discarded by the `prefill` reset that starts
    /// every generation, and `seq_len` / `token_history` only count consumed steps.
    fn decode_greedy_pipelined<F: FnMut(u32) -> bool>(
        &mut self,
        first_tok: u32,
        max_new: usize,
        mut emit: F,
    ) -> Result<()> {
        const SLOTS: usize = 8;
        if max_new == 0 {
            return Ok(());
        }
        let depth = std::env::var("LOOPY_QWEN4_PIPE_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, SLOTS);
        self.warmup()?;
        self.flush_pending_mtp_refresh()?;
        self.sync_k1_parity_to_zero()?;
        let p0 = self.seq_len;
        self.ensure_kv_capacity(p0 + max_new + 64)?;
        self.ensure_scratch_tokens(1)?;

        // Capture every graph this run needs up front. The sparse bucket can reallocate
        // indexer scratch (which drops all graphs), so it goes first.
        let mut buckets: Vec<usize> = (p0..p0 + max_new).map(|p| self.qsa_bucket_for_pos(p)).collect();
        buckets.sort_unstable_by(|a, b| b.cmp(a));
        buckets.dedup();
        for &b in &buckets {
            self.ensure_decode_graph(b)?;
        }
        if buckets.iter().any(|&b| self.decode_graphs[b].is_none()) {
            return Err(EngineError::InvalidArgument("decode graph capture failed".into()));
        }

        if self.pipe.is_none() {
            let ring = PinnedHostBuffer::alloc(SLOTS * 4)?;
            let events = (0..SLOTS).map(|_| CudaEvent::new()).collect::<std::result::Result<Vec<_>, _>>()?;
            self.pipe = Some((ring, events));
        }

        let st = DeviceStepState {
            cur_tok: first_tok,
            cur_pos: p0 as u32,
            out_tok: 0,
            chain_len: 0,
            chain_tokens: [0u32; 64],
        };
        self.scratch.host_state.write_pod(&[st])?;
        self.scratch.step_state.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_state,
            std::mem::size_of::<DeviceStepState>(),
        )?;

        let out_tok_ptr = self.scratch.out_tokens.dev_ptr();
        self.set_l2_persist_window(self.ssm_arena_a.dev_ptr(), self.ssm_arena_a.len() as u64)?;
        let mut launched = 0usize;
        let mut consumed = 0usize;
        let mut input_tok = first_tok;
        let mut stopped = false;
        let result = (|| -> Result<()> {
            loop {
                while !stopped && launched < max_new && launched - consumed < depth {
                    let bucket = self.qsa_bucket_for_pos(p0 + launched);
                    self.decode_graphs[bucket].as_ref().unwrap().launch(&self.stream)?;
                    let slot = launched % SLOTS;
                    let (ring, events) = self.pipe.as_mut().unwrap();
                    loopy_cuda::ffi::check_cuda(unsafe {
                        loopy_cuda::ffi::loopy_cuda_memcpy_d2h(
                            (ring.raw_mut_ptr() as *mut u8).add(slot * 4) as *mut std::ffi::c_void,
                            out_tok_ptr,
                            4,
                            self.stream.raw(),
                        )
                    })?;
                    events[slot].record(&self.stream)?;
                    launched += 1;
                }
                if consumed == launched {
                    return Ok(());
                }
                let slot = consumed % SLOTS;
                let tok = {
                    let (ring, events) = self.pipe.as_ref().unwrap();
                    events[slot].synchronize()?;
                    unsafe { *(ring.raw_ptr() as *const u32).add(slot) }
                };
                self.token_history.push(input_tok);
                consumed += 1;
                input_tok = tok;
                if !emit(tok) {
                    stopped = true;
                }
            }
        })();
        self.stream.synchronize()?;
        self.seq_len = p0 + consumed;
        result
    }

    /// Full end-to-end generation supporting `SpecMode::{Off, Suffix, Mtp, Auto}` with 100%
    /// greedy parity against `SpecMode::Off`.
    pub fn generate_with_callback<F>(
        &mut self,
        prompt_tokens: &[u32],
        cfg: &GenerateConfig,
        mut on_tokens: F,
    ) -> Result<GenerationOutput>
    where
        F: FnMut(&[u32]) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        let greedy = cfg.sampling.is_greedy();
        let use_mtp_prefill = greedy
            && self.weights.has_mtp()
            && matches!(cfg.spec_mode, SpecMode::Mtp { .. } | SpecMode::Auto);

        let t0 = Instant::now();
        let prefill_out = self.prefill_with_mtp(
            prompt_tokens,
            if greedy {
                SamplingMode::Greedy
            } else {
                SamplingMode::Logits
            },
            use_mtp_prefill,
        )?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = prefill_ms;
        let prefill_gpu_ms = prefill_out.gpu_ms;

        let mut sampler = Sampler::new(cfg.sampling.clone());
        let mut generated: Vec<u32> = Vec::with_capacity(cfg.max_tokens);
        let mut spec_stats = SpecStats::default();
        let mut stop_reason = StopReason::Length;

        if cfg.max_tokens == 0 {
            return Ok(GenerationOutput {
                token_ids: generated,
                prompt_tokens: prompt_tokens.len(),
                reused_prefix_tokens: 0,
                ttft_ms,
                prefill_ms,
                prefill_gpu_ms,
                prefill_eff_gb_s: 0.0,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                prefill_tok_s: if prefill_ms > 0.0 {
                    (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
                } else {
                    0.0
                },
                decode_eff_gb_s: 0.0,
                spec_stats,
                stop_reason,
            });
        }

        let first_tok = if greedy {
            prefill_out.next_token_id
        } else {
            let logits = prefill_out.logits.as_ref().ok_or_else(|| {
                EngineError::InvalidArgument("missing logits for non-greedy sampling".into())
            })?;
            sampler.sample(logits)
        };

        let is_stop = |tok: u32| -> Option<StopReason> {
            if cfg.eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if cfg.stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };

        if let Some(reason) = is_stop(first_tok) {
            stop_reason = reason;
            return Ok(GenerationOutput {
                token_ids: generated,
                prompt_tokens: prompt_tokens.len(),
                reused_prefix_tokens: 0,
                ttft_ms,
                prefill_ms,
                prefill_gpu_ms,
                prefill_eff_gb_s: 0.0,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                prefill_tok_s: if prefill_ms > 0.0 {
                    (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
                } else {
                    0.0
                },
                decode_eff_gb_s: 0.0,
                spec_stats,
                stop_reason,
            });
        }

        generated.push(first_tok);
        if !on_tokens(&[first_tok]) {
            stop_reason = StopReason::Stop;
        }

        let mut suffix_drafter = if greedy
            && matches!(cfg.spec_mode, SpecMode::Suffix | SpecMode::Auto)
        {
            let mut sd = SuffixDrafter::new(SuffixDrafterConfig::default());
            sd.push_slice(prompt_tokens);
            sd.push_token(first_tok);
            Some(sd)
        } else {
            None
        };

        let mut auto_mtp_tok_hist: [u8; QWEN4_AUTO_MTP_WINDOW] = [0; QWEN4_AUTO_MTP_WINDOW];
        let mut auto_mtp_ms_hist: [f64; QWEN4_AUTO_MTP_WINDOW] = [0.0; QWEN4_AUTO_MTP_WINDOW];
        let mut auto_mtp_hist_len = 0usize;
        let mut auto_mtp_cursor = 0usize;
        let mut auto_mtp_disabled = false;
        let mut auto_off_ms_per_tok = QWEN4_AUTO_DEFAULT_OFF_MS_PER_TOK;
        let mut auto_suffix_cooldown = 0usize;
        let auto_v2 = auto_v2_enabled();
        let suffix_gate = suffix_gate_enabled();
        let mut sfx_oracle = SuffixOracle::new();
        let mut auto2_mtp_ema = 0.85f64;
        let mut auto2_mtp_steps = 0usize;
        let mut auto2_mtp_accepted = 0usize;

        let draft_min_p = draft_min_p();
        let mut draft_probs: Vec<f32> = Vec::new();
        if use_mtp_prefill {
            self.note_generated_tokens(&[first_tok]);
        }

        let decode_start = Instant::now();
        let mut cur_tok = first_tok;

        if greedy
            && matches!(cfg.spec_mode, SpecMode::Off)
            && self.ple_on_gpu()
            && std::env::var("LOOPY_QWEN4_PIPE").map_or(true, |v| v != "0")
            && stop_reason == StopReason::Length
            && generated.len() < cfg.max_tokens
        {
            let max_new = cfg.max_tokens - generated.len();
            self.decode_greedy_pipelined(cur_tok, max_new, |tok| {
                if let Some(reason) = is_stop(tok) {
                    stop_reason = reason;
                    return false;
                }
                generated.push(tok);
                if !on_tokens(&[tok]) {
                    stop_reason = StopReason::Stop;
                    return false;
                }
                true
            })?;
            cur_tok = *generated.last().unwrap_or(&first_tok);
        }

        while generated.len() < cfg.max_tokens && stop_reason == StopReason::Length {
            let remaining = cfg.max_tokens - generated.len();
            if !greedy || remaining == 1 || matches!(cfg.spec_mode, SpecMode::Off) {
                let out = self.forward_window(
                    &[cur_tok],
                    if greedy {
                        SamplingMode::Greedy
                    } else {
                        SamplingMode::Logits
                    },
                )?;
                let next_tok = if greedy {
                    out.token_ids[0]
                } else {
                    let logits = out.logits.as_ref().unwrap();
                    sampler.sample(logits)
                };
                if let Some(reason) = is_stop(next_tok) {
                    stop_reason = reason;
                    break;
                }
                if use_mtp_prefill {
                    self.note_generated_tokens(&[next_tok]);
                }
                generated.push(next_tok);
                if let Some(sd) = suffix_drafter.as_mut() {
                    sd.push_token(next_tok);
                }
                if !on_tokens(&[next_tok]) {
                    stop_reason = StopReason::Stop;
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            // Decide draft source for this step.
            let step_t0 = Instant::now();
            sfx_oracle.score(&generated);
            let max_draft = remaining.saturating_sub(1).min(MAX_VERIFY_TOKENS - 1);
            let mut draft_tokens: Vec<u32> = Vec::new();
            let mut used_suffix = false;
            let mut used_mtp = false;
            let mut fused_verify: Option<Vec<u32>> = None;
            let mut mtp_advanced = false;

            match cfg.spec_mode {
                SpecMode::Suffix => {
                    if let Some(sd) = suffix_drafter.as_mut() {
                        let mut buf = vec![0u32; max_draft];
                        let n = sd.propose(&mut buf);
                        buf.truncate(n);
                        // Gate: verify the proposal only when its expected tokens per unit of
                        // time beat a plain decode step.
                        let take = !buf.is_empty()
                            && (!suffix_gate
                                || (1.0 + sfx_oracle.expected(buf.len()))
                                    / auto2_step_cost(buf.len() + 1, 0)
                                    > 1.0);
                        sfx_oracle.push(generated.len(), &buf);
                        if take {
                            draft_tokens = buf;
                            used_suffix = true;
                        }
                    }
                }
                SpecMode::Mtp { draft_len } => {
                    let k = draft_len.min(max_draft);
                    if k > 0 && self.weights.has_mtp() {
                        if (k == 1 || draft_min_p <= 0.0) && k < 8 && self.can_fuse_draft_verify() {
                            let (d, p, v) = self.mtp_draft_verify_fused(cur_tok, k)?;
                            (draft_tokens, draft_probs, fused_verify) = (d, p, Some(v));
                        } else {
                            (draft_tokens, draft_probs) =
                                self.draft_mtp_adaptive(cur_tok, k, draft_min_p)?;
                        }
                        used_mtp = !draft_tokens.is_empty();
                    }
                }
                SpecMode::Auto if auto_v2 => {
                    // Pick the draft source with the best expected tokens per unit of time:
                    // plain decode = 1 token per decode step, MTP = (1 + EMA accepted) per
                    // (2-token verify + draft), suffix = (1 + sum r^i) per (n+1 verify + MTP
                    // advance) where r is the `SuffixOracle` estimate, which scores every
                    // proposal against the generated text whether it was verified or not.
                    let k_mtp = cfg.auto_mtp_draft_len.clamp(1, 6).min(max_draft);
                    let mtp_on = self.weights.has_mtp() && !auto_mtp_disabled && k_mtp > 0;
                    let mtp_rate = if mtp_on {
                        (1.0 + auto2_mtp_ema) / auto2_step_cost(k_mtp + 1, k_mtp)
                    } else {
                        1.0
                    };
                    let best_rate = mtp_rate.max(1.0);
                    if auto_suffix_cooldown > 0 {
                        auto_suffix_cooldown -= 1;
                    } else if let Some(sd) = suffix_drafter.as_mut() {
                        let mut cand = vec![0u32; max_draft.min(8)];
                        let n = sd.propose(&mut cand);
                        cand.truncate(n);
                        sfx_oracle.push(generated.len(), &cand);
                        if !cand.is_empty() {
                            let exp_acc = sfx_oracle.expected(cand.len());
                            let sfx_rate =
                                (1.0 + exp_acc) / auto2_step_cost(cand.len() + 1, usize::from(mtp_on));
                            if sfx_rate > best_rate {
                                draft_tokens = cand;
                                used_suffix = true;
                            }
                        }
                    }
                    if used_suffix && mtp_on && auto_xcheck_enabled() && self.draft_head.is_some() {
                        // Cross check: draft one MTP token first (this also writes the MTP cache
                        // entry the suffix step needs). A confident MTP draft that disagrees
                        // with the proposal's first token means the proposal is likely wrong,
                        // so verify the MTP draft instead.
                        let (d, p) = self.draft_mtp_adaptive(cur_tok, 1, 0.0)?;
                        mtp_advanced = true;
                        if let (Some(&d0), Some(&p0)) = (d.first(), p.first()) {
                            if d0 != draft_tokens[0] && p0 >= QWEN4_AUTO2_XCHECK_P {
                                (draft_tokens, draft_probs) = (d, p);
                                used_suffix = false;
                                used_mtp = true;
                            }
                        }
                    }
                    if !used_suffix && !used_mtp && mtp_on {
                        // Turning MTP off is for good, so besides the EMA it needs the mean
                        // over every MTP step so far to lose to plain decode. With the EMA alone
                        // a short run of rejections can switch it off on text where MTP still
                        // wins (story_gen with LOOPY_QWEN4_AUTO2_COSTS=1.38,0.24,0.10: auto 302
                        // vs mtp 321 tok/s).
                        let mean_rate = if auto2_mtp_steps > 0 && auto2_disable_mean_enabled() {
                            (1.0 + auto2_mtp_accepted as f64 / auto2_mtp_steps as f64)
                                / auto2_step_cost(k_mtp + 1, k_mtp)
                        } else {
                            mtp_rate
                        };
                        if mtp_rate < 1.0
                            && mean_rate < 1.0
                            && auto2_mtp_steps >= QWEN4_AUTO2_MIN_MTP_STEPS
                        {
                            // MTP loses to plain decode on this text: stop drafting and stop
                            // maintaining the MTP cache for the rest of the generation.
                            auto_mtp_disabled = true;
                        } else if k_mtp < 8 && (k_mtp == 1 || draft_min_p <= 0.0) && self.can_fuse_draft_verify() {
                            let (d, p, v) = self.mtp_draft_verify_fused(cur_tok, k_mtp)?;
                            (draft_tokens, draft_probs, fused_verify) = (d, p, Some(v));
                            used_mtp = !draft_tokens.is_empty();
                        } else {
                            (draft_tokens, draft_probs) =
                                self.draft_mtp_adaptive(cur_tok, k_mtp, draft_min_p)?;
                            used_mtp = !draft_tokens.is_empty();
                        }
                    }
                }
                SpecMode::Auto => {
                    if auto_suffix_cooldown > 0 {
                        auto_suffix_cooldown -= 1;
                    } else if let Some(sd) = suffix_drafter.as_mut() {
                        let mut cand = vec![0u32; max_draft.min(8)];
                        let n = sd.propose(&mut cand);
                        cand.truncate(n);
                        if cand.len() >= QWEN4_AUTO_SUFFIX_REPEAT_LEN
                            || (!cand.is_empty() && sd.ema_acceptance() >= QWEN4_AUTO_SUFFIX_MIN_EMA)
                        {
                            draft_tokens = cand;
                            used_suffix = true;
                        }
                    }

                    if !used_suffix && self.weights.has_mtp() && !auto_mtp_disabled {
                        let k = cfg.auto_mtp_draft_len.clamp(1, 6).min(max_draft);
                        if k > 0 {
                            if (k == 1 || draft_min_p <= 0.0) && k < 8 && self.can_fuse_draft_verify() {
                                let (d, p, v) = self.mtp_draft_verify_fused(cur_tok, k)?;
                                (draft_tokens, draft_probs, fused_verify) = (d, p, Some(v));
                            } else {
                                (draft_tokens, draft_probs) =
                                    self.draft_mtp_adaptive(cur_tok, k, draft_min_p)?;
                            }
                            used_mtp = !draft_tokens.is_empty();
                        }
                    }
                }
                SpecMode::Off => unreachable!(),
            }

            if draft_tokens.is_empty() {
                let out = self.forward_window(&[cur_tok], SamplingMode::Greedy)?;
                if matches!(cfg.spec_mode, SpecMode::Auto) && out.wall_ms > 0.0 {
                    auto_off_ms_per_tok = 0.7 * auto_off_ms_per_tok + 0.3 * out.wall_ms;
                }
                let next_tok = out.token_ids[0];
                if let Some(reason) = is_stop(next_tok) {
                    stop_reason = reason;
                    break;
                }
                if use_mtp_prefill {
                    self.note_generated_tokens(&[next_tok]);
                }
                generated.push(next_tok);
                if let Some(sd) = suffix_drafter.as_mut() {
                    sd.push_token(next_tok);
                }
                if !on_tokens(&[next_tok]) {
                    stop_reason = StopReason::Stop;
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            // If Suffix drafted inside Auto while MTP is still active, advance `blk.40` on `cur_tok`
            // at exact `self.seq_len - 1` BEFORE verify so `mtp_qsa_cache` remains contiguous!
            if used_suffix && use_mtp_prefill && !auto_mtp_disabled && !mtp_advanced {
                if auto_v2 {
                    self.mtp_advance_async(cur_tok, draft_tokens.len() + 1)?;
                } else {
                    let _ = self.draft_mtp_greedy(cur_tok, 1)?;
                }
            }

            // Build verify window `[cur_tok, d_0, ..., d_{k-1}]`.
            let mut verify_window = Vec::with_capacity(1 + draft_tokens.len());
            verify_window.push(cur_tok);
            verify_window.extend_from_slice(&draft_tokens);

            let t_verify = Instant::now();
            let (verify_start, verify_tokens) = match fused_verify.take() {
                // The fused step already ran verify and advanced `seq_len` by the window.
                Some(v) => (self.seq_len - verify_window.len(), v),
                None => {
                    let vs = self.seq_len;
                    (vs, self.forward_verify_with_replay(&verify_window, SamplingMode::Greedy)?.token_ids)
                }
            };
            let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
            let mut accepted = 0usize;
            for (i, &d_tok) in draft_tokens.iter().enumerate() {
                if verify_tokens[i] == d_tok {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let bonus_tok = verify_tokens[accepted];
            let n_keep = accepted + 1;
            if spec_trace_enabled() {
                eprintln!(
                    "[spec-trace] src={} k={} acc={} p={:?}",
                    if used_mtp { "mtp" } else { "sfx" },
                    draft_tokens.len(),
                    accepted,
                    if used_mtp { &draft_probs[..] } else { &[][..] }
                );
            }

            // Update speculative stats.
            spec_stats.verify_steps += 1;
            spec_stats.drafted += draft_tokens.len();
            spec_stats.accepted += accepted;
            if used_suffix {
                spec_stats.suffix_steps += 1;
                if let Some(sd) = suffix_drafter.as_mut() {
                    sd.record_outcome(draft_tokens.len(), accepted);
                    // Auto v2 scores every proposal through `sfx_oracle` instead of cooling down.
                    if accepted == 0 && !auto_v2 {
                        auto_suffix_cooldown = QWEN4_AUTO_SUFFIX_COOLDOWN;
                    }
                }
            }
            if used_mtp {
                spec_stats.mtp_steps += 1;
                auto2_mtp_steps += 1;
                auto2_mtp_accepted += accepted;
                auto2_mtp_ema = 0.9 * auto2_mtp_ema + 0.1 * accepted as f64;
                if matches!(cfg.spec_mode, SpecMode::Auto) && !auto_v2 {
                    let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    auto_mtp_tok_hist[auto_mtp_cursor] = n_keep as u8;
                    auto_mtp_ms_hist[auto_mtp_cursor] = step_ms;
                    auto_mtp_cursor = (auto_mtp_cursor + 1) % QWEN4_AUTO_MTP_WINDOW;
                    auto_mtp_hist_len = (auto_mtp_hist_len + 1).min(QWEN4_AUTO_MTP_WINDOW);
                    if auto_mtp_hist_len == QWEN4_AUTO_MTP_WINDOW {
                        let sum_toks: usize =
                            auto_mtp_tok_hist.iter().map(|&v| v as usize).sum();
                        let sum_ms: f64 = auto_mtp_ms_hist.iter().sum();
                        let mean_len = (sum_toks as f64) / (QWEN4_AUTO_MTP_WINDOW as f64);
                        let mtp_ms_per_tok = if sum_toks > 0 {
                            sum_ms / (sum_toks as f64)
                        } else {
                            f64::INFINITY
                        };
                        if mean_len < QWEN4_AUTO_MTP_MIN_MEAN_LEN
                            || mtp_ms_per_tok
                                > auto_off_ms_per_tok * QWEN4_AUTO_MTP_SLOWDOWN_RATIO
                        {
                            auto_mtp_disabled = true;
                        }
                    }
                }
            }

            // Collect accepted + bonus tokens up to stop or max_tokens.
            let mut step_emitted = Vec::with_capacity(n_keep);
            let mut hit_stop = false;
            for &tok in &draft_tokens[..accepted] {
                if let Some(reason) = is_stop(tok) {
                    stop_reason = reason;
                    hit_stop = true;
                    break;
                }
                step_emitted.push(tok);
                if generated.len() + step_emitted.len() >= cfg.max_tokens {
                    break;
                }
            }
            if !hit_stop && generated.len() + step_emitted.len() < cfg.max_tokens {
                if let Some(reason) = is_stop(bonus_tok) {
                    stop_reason = reason;
                    hit_stop = true;
                } else {
                    step_emitted.push(bonus_tok);
                }
            }

            let refresh_mtp = use_mtp_prefill
                && !auto_mtp_disabled
                && !hit_stop
                && generated.len() + step_emitted.len() < cfg.max_tokens;

            let t_commit = Instant::now();
            self.commit_verify_replay(
                verify_start,
                verify_window.len(),
                n_keep,
                &draft_tokens[..accepted],
                refresh_mtp,
            )?;
            if decode_timing_enabled() {
                let commit_ms = t_commit.elapsed().as_secs_f64() * 1000.0;
                let total_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                spec_timing_record(
                    total_ms - verify_ms - commit_ms,
                    verify_ms,
                    commit_ms,
                    verify_window.len(),
                    n_keep,
                );
            }

            if !step_emitted.is_empty() {
                if use_mtp_prefill {
                    self.note_generated_tokens(&step_emitted);
                }
                generated.extend_from_slice(&step_emitted);
                if let Some(sd) = suffix_drafter.as_mut() {
                    sd.push_slice(&step_emitted);
                }
                if !on_tokens(&step_emitted) {
                    stop_reason = StopReason::Stop;
                    break;
                }
                cur_tok = *step_emitted.last().unwrap();
            }
            if hit_stop {
                break;
            }
        }

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        self.set_l2_persist_window(0, 0)?;
        let decode_toks = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 {
            (decode_toks as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let prefill_tok_s = if prefill_ms > 0.0 {
            (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let active_bytes = self.weights.active_bytes_per_token() as f64;
        let decode_eff_gb_s = decode_tok_s * active_bytes / 1e9;
        let prefill_eff_gb_s = if prefill_gpu_ms > 0.0 {
            (prompt_tokens.len() as f64) * active_bytes / (prefill_gpu_ms * 1e6)
        } else {
            0.0
        };

        Ok(GenerationOutput {
            token_ids: generated,
            prompt_tokens: prompt_tokens.len(),
            reused_prefix_tokens: 0,
            ttft_ms,
            prefill_ms,
            prefill_gpu_ms,
            prefill_eff_gb_s,
            decode_ms,
            decode_tok_s,
            prefill_tok_s,
            decode_eff_gb_s,
            spec_stats,
            stop_reason,
        })
    }
}

impl Drop for CudaQwen4Engine {
    fn drop(&mut self) {
        if self.l2_persist_limit > 0 {
            let _ = self.stream.set_l2_persist(0, 0, 0.0);
            let _ = self.device.set_l2_persist_limit(0);
        }
    }
}
