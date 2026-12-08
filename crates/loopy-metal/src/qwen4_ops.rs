//! Qwen4 non-weight kernels: hyper-connection math, PLE fusion, Gated DeltaNet, QSA attention
//! and indexer, RoPE, norms, MoE routing from logits, MTP prep. Owner: agent OPS.
//! Contract: `docs/qwen4_metal_port.md`. Shaders: `shaders/qwen4_ops.metal`
//! (`ShaderSuite::Qwen4Ops`).
//!
//! Every wrapper only encodes into the given `CommandBatch`: no commit, no wait, no allocation and
//! no readback. Multi-dispatch wrappers (`qsa_attn`, `indexer_select`) put a buffer barrier
//! between their own dispatches. Callers put barriers between dependent wrappers.
//!
//! Buffer views that kernels read with float4 / half4 loads (GDN state, K/V cache, `qsa_q`,
//! `res_hc`, `k_pool`, `gdn_out`) must start at 16-byte aligned offsets.

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputePipelineState;

use loopy_core::{PleHasher, Qwen4Config};
use loopy_gguf::{dequantize_row, GgmlType, GgufFile};

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

/// GDN head dim (`ssm_state_size`), fixed by the kernel.
pub const Q4O_GDN_HEAD_DIM: usize = 128;
/// Threads per GDN threadgroup (16 simdgroups x 8 state rows).
pub const Q4O_GDN_THREADS: u32 = 512;
/// QSA head dim, fixed by the kernels.
pub const Q4O_QSA_HEAD_DIM: usize = 256;
/// Indexer head dim, fixed by the kernels.
pub const Q4O_IDX_HEAD_DIM: usize = 128;
/// Keys per attention split for decode and verify. Verify windows must use the same value as
/// decode so that both give the same bits.
pub const Q4O_ATTN_SPLIT_KEYS: u32 = 128;
/// Split size that puts every key of a token into one split (prefill: no partials, no merge).
pub const Q4O_ATTN_SPLIT_ALL: u32 = 1 << 30;
/// u32 header words before the block ids in each `sel` row.
pub const Q4O_SEL_HEADER: usize = 4;
/// PLE fusion history slots (`(kern - 1) * dil`).
pub const Q4O_PLE_HIST: usize = 9;

/// `sel` row length (u32 words) for `top_blocks` selected blocks.
pub const fn q4o_sel_stride(top_blocks: usize) -> usize {
    Q4O_SEL_HEADER + top_blocks
}

/// Floats needed by the attention partial buffer for a call.
pub const fn q4o_attn_partial_floats(n_tok: usize, max_splits: usize, n_heads: usize) -> usize {
    n_tok * max_splits * n_heads * (Q4O_QSA_HEAD_DIM + 2)
}

/// Number of attention splits for the longest token of a call.
pub fn q4o_attn_max_splits(start_pos: u32, n_tok: u32, split_keys: u32) -> u32 {
    (start_pos + n_tok).div_ceil(split_keys)
}

// ---------------------------------------------------------------------------
// Params structs (mirrored field for field in qwen4_ops.metal)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oCopyParams {
    pub n: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oArgmaxMergeParams {
    pub n1: u32,
    pub n2: u32,
    pub want_conf: u32,
    pub _pad: u32,
}

/// `mode`: 0 RMSNorm `(x * inv_rms) * w`, 1 L2 norm `x / sqrt(sum(x^2) + eps)`.
/// Weight row for output row `r` is `r % w_rows` (`w_rows = 0`: no weight), which makes grouped
/// RMSNorm of `res_hc [T][4][2048]` a call with `n_rows = 4T`, `w_rows = 4`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oNormParams {
    pub dim: u32,
    pub n_rows: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub w_rows: u32,
    pub mode: u32,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oHcScaleSiluParams {
    pub n_tok: u32,
    pub n_cols: u32,
    pub n_lo: u32,
    pub in_stride: u32,
    pub li_stride: u32,
    pub lo_stride: u32,
    pub scale: f32,
    pub write_lo: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oHcCollapseParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_streams: u32,
    pub xn_stride: u32,
    pub gate_stride: u32,
    pub cur_stride: u32,
    pub inv_hc: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oHcCombineParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_streams: u32,
    pub res_stride: u32,
    pub y_stride: u32,
    pub li_stride: u32,
    pub inject_off: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oEmbedParams {
    pub n_tok: u32,
    pub d: u32,
    pub row_bytes: u32,
    pub out_stride: u32,
    pub n_streams: u32,
    pub vocab: u32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oMtpPrepParams {
    pub n_tok: u32,
    pub d: u32,
    pub row_bytes: u32,
    pub h_stride: u32,
    pub out_stride: u32,
    pub n_streams: u32,
    pub vocab: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oPleParams {
    pub n_tok: u32,
    pub key_stride: u32,
    pub val_stride: u32,
    pub res_stride: u32,
    pub normed_stride: u32,
    pub replay: u32,
    pub eps: f32,
    pub inv_sqrt_d: f32,
    pub gate_eps: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oGdnParams {
    pub n_tok: u32,
    pub qkvz_stride: u32,
    pub ba_stride: u32,
    pub out_stride: u32,
    pub n_k_heads: u32,
    pub n_v_heads: u32,
    pub replay: u32,
    pub eps: f32,
    pub scale: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oQsaPrepParams {
    pub n_tok: u32,
    pub start_pos: u32,
    pub cap: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub rope_half: u32,
    pub qg_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub idx_k_stride: u32,
    pub has_indexer: u32,
    pub kpool: u32,
    pub eps: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oAttnParams {
    pub n_tok: u32,
    pub start_pos: u32,
    pub cap: u32,
    pub split_keys: u32,
    pub max_splits: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub qg_stride: u32,
    pub out_stride: u32,
    pub use_sel: u32,
    pub sparse_min_len: u32,
    pub sel_stride: u32,
    pub kpool: u32,
    pub scale: f32,
    /// `q4o_qsa_attn` only: skip tokens that do not use the selection.
    pub only_sparse: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oIndexerParams {
    pub n_tok: u32,
    pub start_pos: u32,
    pub n_heads: u32,
    pub rope_half: u32,
    pub idx_q_stride: u32,
    pub score_stride: u32,
    pub sel_stride: u32,
    pub sparse_min_len: u32,
    pub top_blocks: u32,
    pub kpool: u32,
    pub eps: f32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4oRouterParams {
    pub n_tok: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub logit_stride: u32,
    pub out_stride: u32,
    pub renorm_eps: f32,
    pub _pad: [u32; 2],
}

// ---------------------------------------------------------------------------
// Buffer bundles
// ---------------------------------------------------------------------------

/// Inputs and outputs of `ple_fusion`. Conv states are f32 `[9][8192]`, oldest slot first.
pub struct PleFusionBufs<'a> {
    /// `[T][8192]` raw `ple_key` projection.
    pub ple_key: &'a BufferView,
    /// `[T][2048]` raw `ple_value` projection.
    pub ple_val: &'a BufferView,
    /// `[T][4][2048]`, updated in place (not touched in replay).
    pub res_hc: &'a BufferView,
    pub norm_key: &'a BufferView,
    pub norm_query: &'a BufferView,
    pub norm_conv: &'a BufferView,
    /// BF16 `[8192][4]` (`w[c * 4 + k]`).
    pub conv1d_bf16: &'a BufferView,
    pub conv_in: &'a BufferView,
    pub conv_out: &'a BufferView,
    /// `[T][8192]`: written in normal mode, read in replay mode.
    pub normed_save: &'a BufferView,
}

/// Inputs and outputs of `gdn` for one layer.
pub struct GdnBufs<'a> {
    /// `[T][12288]`: q 0..2048, k ..4096, v ..8192, z ..12288.
    pub qkvz: &'a BufferView,
    /// `[T][64]`: beta_raw 0..32, alpha_raw 32..64.
    pub ba: &'a BufferView,
    /// f32 `[8192][4]` (`w[c * 4 + k]`).
    pub conv_w: &'a BufferView,
    pub dt_bias: &'a BufferView,
    pub ssm_a: &'a BufferView,
    pub ssm_norm: &'a BufferView,
    /// f32 `[3][8192]`, oldest first.
    pub conv_in: &'a BufferView,
    pub conv_out: &'a BufferView,
    /// f32 `[32][128][128]`, `M[h][j][i] = S_h[i][j]`.
    pub ssm_in: &'a BufferView,
    pub ssm_out: &'a BufferView,
    /// `[T][4096]`; not written in replay mode.
    pub gdn_out: &'a BufferView,
}

/// Inputs and outputs of `qsa_prep` for one QSA layer.
pub struct QsaPrepBufs<'a> {
    /// `[T][8192]`, per head `[q(256) | gate(256)]`.
    pub qsa_qg: &'a BufferView,
    /// `[T][512]` raw K projection.
    pub qsa_k: &'a BufferView,
    /// `[T][512]` raw V projection.
    pub qsa_v: &'a BufferView,
    /// `[T][128]` raw `indexer.k_proj` output (ignored without an indexer).
    pub idx_k: &'a BufferView,
    pub q_norm: &'a BufferView,
    pub k_norm: &'a BufferView,
    pub idx_k_norm: &'a BufferView,
    /// f32 `[32]`, `1 / theta^(2i / 64)` computed on the CPU.
    pub inv_freq: &'a BufferView,
    /// f16 `[n_kv][cap][256]`.
    pub k_cache: &'a BufferView,
    pub v_cache: &'a BufferView,
    /// f32 `[cap][128]`.
    pub k_raw: &'a BufferView,
    /// f32 `[cap / 4][128]`.
    pub k_pool: &'a BufferView,
    /// `[T][16][256]` output: normed and roped q.
    pub qsa_q: &'a BufferView,
}

/// Inputs and outputs of `qsa_attn`.
pub struct QsaAttnBufs<'a> {
    pub qsa_q: &'a BufferView,
    /// Gate source: `qsa_qg` (`[T][8192]`, gate at `h*512 + 256`).
    pub qsa_qg: &'a BufferView,
    pub k_cache: &'a BufferView,
    pub v_cache: &'a BufferView,
    /// `[T][sel_stride]` u32 from `indexer_select`, read only for sparse tokens.
    pub sel: &'a BufferView,
    /// Split partials, `q4o_attn_partial_floats(T, max_splits, n_heads)` floats.
    pub part: &'a BufferView,
    /// `[T][4096]` output.
    pub attn_out: &'a BufferView,
}

/// Inputs and outputs of `indexer_select`.
pub struct IndexerBufs<'a> {
    /// `[T][512]` raw `indexer.q_proj` output.
    pub idx_q: &'a BufferView,
    pub q_norm: &'a BufferView,
    pub inv_freq: &'a BufferView,
    pub k_pool: &'a BufferView,
    /// f32 scratch `[T][score_stride]`, `score_stride >= (start_pos + T) / kpool`.
    pub scores: &'a BufferView,
    /// u32 `[T][sel_stride]`.
    pub sel: &'a BufferView,
}

/// Shape parameters of a QSA layer (from `Qwen4Config`).
#[derive(Clone, Copy, Debug)]
pub struct QsaShape {
    pub n_heads: u32,
    pub n_kv: u32,
    pub rope_half: u32,
    pub kpool: u32,
    pub idx_heads: u32,
    pub top_blocks: u32,
    pub cap: u32,
    pub eps: f32,
}

impl QsaShape {
    /// Shapes from the config. `cap` is the KV capacity in positions (a multiple of `kpool`).
    pub fn from_config(cfg: &Qwen4Config, cap: u32) -> Self {
        let kpool = cfg.layers.iter().map(|l| l.compress_ratio).max().unwrap_or(4).max(1) as u32;
        Self {
            n_heads: cfg.n_heads as u32,
            n_kv: cfg.n_kv_heads as u32,
            rope_half: (cfg.rope_dim / 2) as u32,
            kpool,
            idx_heads: cfg.indexer_n_heads as u32,
            top_blocks: (cfg.indexer_top_k as u32) / kpool,
            cap,
            eps: cfg.rms_norm_eps,
        }
    }

    /// Smallest causal length that uses the indexer selection (`top_k + kpool`, 2052).
    pub fn sparse_min_len(&self) -> u32 {
        self.top_blocks * self.kpool + self.kpool
    }

    pub fn sel_stride(&self) -> usize {
        q4o_sel_stride(self.top_blocks as usize)
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

pub struct Qwen4OpsKernels {
    cache: Arc<PipelineCache>,
    /// Decode attention with one key per lane for the scores (`q4o_qsa_attn_lpk`); false uses
    /// `q4o_qsa_attn` (`LOOPY_Q4O_ATTN_LPK=0`).
    pub attn_lpk: bool,
    /// Keys per load step of `q4o_qsa_attn` (`LOOPY_Q4O_ATTN_U`: 4 by default, or 1; both give
    /// the same bits).
    pub attn_unroll: u32,
}

fn check_len(op: &str, what: &str, view: &BufferView, bytes: usize) -> Result<(), MetalError> {
    if view.len < bytes {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {what} view has {} bytes, needs {bytes}",
            view.len
        )));
    }
    Ok(())
}

fn check_align16(op: &str, what: &str, view: &BufferView) -> Result<(), MetalError> {
    if !view.offset.is_multiple_of(16) {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {what} view offset {} is not 16-byte aligned",
            view.offset
        )));
    }
    Ok(())
}

fn invalid(msg: String) -> MetalError {
    MetalError::InvalidParams(msg)
}

impl Qwen4OpsKernels {
    pub fn new(cache: Arc<PipelineCache>) -> Self {
        let attn_unroll = std::env::var("LOOPY_Q4O_ATTN_U").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4);
        let attn_lpk = std::env::var("LOOPY_Q4O_ATTN_LPK").map_or(true, |v| v.trim() != "0");
        Self { cache, attn_lpk, attn_unroll }
    }

    pub fn cache(&self) -> &Arc<PipelineCache> {
        &self.cache
    }

    fn pso(&self, name: &'static str) -> Result<Pso, MetalError> {
        self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::Qwen4Ops, name))
    }

    fn pso_threads(&self, name: &'static str, threads: u32) -> Result<Pso, MetalError> {
        let pso = self.pso(name)?;
        let max = pso.maxTotalThreadsPerThreadgroup() as u32;
        if max < threads {
            return Err(invalid(format!(
                "{name}: pipeline allows {max} threads per threadgroup, kernel needs {threads}"
            )));
        }
        Ok(pso)
    }

    /// Compile every pipeline of this suite (load-time warm-up).
    pub fn precompile(&self) -> Result<(), MetalError> {
        for name in [
            "q4o_copy_f32",
            "q4o_argmax_merge",
            "q4o_norm_rows",
            "q4o_hc_scale_silu",
            "q4o_hc_collapse",
            "q4o_hc_combine",
            "q4o_embed",
            "q4o_mtp_prep",
            "q4o_router_topk",
            "q4o_qsa_prep",
            "q4o_qsa_attn",
            "q4o_qsa_attn_u4",
            "q4o_qsa_attn_lpk",
            "q4o_qsa_attn_merge",
            "q4o_qsa_attn_prefill",
            "q4o_indexer_score",
        ] {
            self.pso_threads(name, 256)?;
        }
        self.pso_threads("q4o_ple_fusion", 1024)?;
        self.pso_threads("q4o_gdn", Q4O_GDN_THREADS)?;
        self.pso_threads("q4o_indexer_select", 1024)?;
        Ok(())
    }

    /// `dst[0..n] = src[0..n]` (f32).
    pub fn copy_f32(
        &self,
        cmd: &CommandBatch<'_>,
        src: &BufferView,
        dst: &BufferView,
        n: u32,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        check_len("copy_f32", "src", src, n as usize * 4)?;
        check_len("copy_f32", "dst", dst, n as usize * 4)?;
        let pso = self.pso("q4o_copy_f32")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src);
        cmd.set_view(1, dst);
        cmd.set_bytes(2, &Q4oCopyParams { n, _pad: [0; 3] });
        cmd.dispatch_threadgroups([n.div_ceil(256), 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Argmax of one token over `n1` lm-head partials with vocabulary rows followed by `n2`
    /// partials whose rows index `ids` (see `Qwen4QuantKernels::lm_head_argmax_partials`).
    /// With `conf` (4 floats), also writes the confidence of the pick from the partials: the best
    /// logit, the best logit of any other partial and `sum(exp(v - best))` over the partials.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_merge(
        &self,
        cmd: &CommandBatch<'_>,
        part: &BufferView,
        n1: u32,
        n2: u32,
        ids: &BufferView,
        out_tok: &BufferView,
        conf: Option<&BufferView>,
    ) -> Result<(), MetalError> {
        check_len("argmax_merge", "part", part, (n1 + n2) as usize * 8)?;
        check_len("argmax_merge", "out_tok", out_tok, 4)?;
        if let Some(c) = conf {
            check_len("argmax_merge", "conf", c, 16)?;
        }
        let pso = self.pso("q4o_argmax_merge")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, part);
        cmd.set_view(1, ids);
        cmd.set_view(2, out_tok);
        cmd.set_bytes(3, &Q4oArgmaxMergeParams { n1, n2, want_conf: conf.is_some() as u32, _pad: 0 });
        cmd.set_view(4, conf.unwrap_or(out_tok));
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// RMSNorm, grouped RMSNorm or L2 norm over `n_rows` rows (see `Q4oNormParams`).
    pub fn norm_rows(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        w: Option<&BufferView>,
        out: &BufferView,
        p: Q4oNormParams,
    ) -> Result<(), MetalError> {
        if p.n_rows == 0 {
            return Ok(());
        }
        let need = |stride: u32| ((p.n_rows - 1) * stride + p.dim) as usize * 4;
        check_len("norm_rows", "x", x, need(p.x_stride))?;
        check_len("norm_rows", "out", out, need(p.out_stride))?;
        if p.w_rows > 0 {
            let w = w.ok_or_else(|| invalid("norm_rows: w_rows > 0 needs a weight".into()))?;
            check_len("norm_rows", "w", w, (p.w_rows * p.dim) as usize * 4)?;
        }
        let pso = self.pso("q4o_norm_rows")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, w.unwrap_or(x));
        cmd.set_view(2, out);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_rows, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// `li = scale * raw` for `n_cols` columns, `lo = SiLU(li)` for the first `n_lo`.
    /// `li` may alias `raw`.
    pub fn hc_scale_silu(
        &self,
        cmd: &CommandBatch<'_>,
        raw: &BufferView,
        li: &BufferView,
        lo: Option<&BufferView>,
        mut p: Q4oHcScaleSiluParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        p.write_lo = lo.is_some() as u32;
        let pso = self.pso("q4o_hc_scale_silu")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, raw);
        cmd.set_view(1, li);
        cmd.set_view(2, lo.unwrap_or(li));
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_cols.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// `cur[t][j] = inv_hc * sum_s xn[t][s][j] * sigmoid(gate[t][s][j])`.
    pub fn hc_collapse(
        &self,
        cmd: &CommandBatch<'_>,
        xn: &BufferView,
        gate: &BufferView,
        cur: &BufferView,
        p: Q4oHcCollapseParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("q4o_hc_collapse")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, xn);
        cmd.set_view(1, gate);
        cmd.set_view(2, cur);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.d.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// `res[t][s][j] += 2 * sigmoid(li[t][inject_off + s]) * y[t][j]`.
    pub fn hc_combine(
        &self,
        cmd: &CommandBatch<'_>,
        res_hc: &BufferView,
        y: &BufferView,
        hc_li: &BufferView,
        p: Q4oHcCombineParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("q4o_hc_combine")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, res_hc);
        cmd.set_view(1, y);
        cmd.set_view(2, hc_li);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.d.div_ceil(256), p.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// Q4_0 embedding rows of `tok_ids[0..T]` into all streams of `res_hc[T][n_streams][d]`.
    /// `token_embd` starts at the tensor's first byte.
    #[allow(clippy::too_many_arguments)]
    pub fn embed(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: &BufferView,
        tok_ids: &BufferView,
        res_hc: &BufferView,
        n_tok: u32,
        d: u32,
        n_streams: u32,
        vocab: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if !d.is_multiple_of(32) {
            return Err(invalid(format!("embed: d={d} must be a multiple of 32")));
        }
        let row_bytes = d / 32 * 18;
        check_len("embed", "token_embd", token_embd, vocab as usize * row_bytes as usize)?;
        check_len("embed", "tok_ids", tok_ids, n_tok as usize * 4)?;
        check_len("embed", "res_hc", res_hc, (n_tok * n_streams * d) as usize * 4)?;
        check_align16("embed", "res_hc", res_hc)?;
        let p = Q4oEmbedParams {
            n_tok,
            d,
            row_bytes,
            out_stride: n_streams * d,
            n_streams,
            vocab,
            _pad: [0; 2],
        };
        let pso = self.pso("q4o_embed")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, token_embd);
        cmd.set_view(1, tok_ids);
        cmd.set_view(2, res_hc);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// MTP input: `eh_in[t][s] = [RMSNorm(embd(tok[t]), enorm) ; RMSNorm(h[t][s], hnorm[s])]`,
    /// a `[T][n_streams][2d]` buffer. `token_embd` is Q4_0.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_prep(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: &BufferView,
        tok_ids: &BufferView,
        enorm: &BufferView,
        hnorm: &BufferView,
        h_nextn: &BufferView,
        eh_in: &BufferView,
        n_tok: u32,
        d: u32,
        n_streams: u32,
        vocab: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if d > 4096 || !d.is_multiple_of(32) {
            return Err(invalid(format!("mtp_prep: d={d} must be <= 4096 and a multiple of 32")));
        }
        check_len("mtp_prep", "eh_in", eh_in, (n_tok * n_streams * 2 * d) as usize * 4)?;
        check_len("mtp_prep", "h_nextn", h_nextn, (n_tok * n_streams * d) as usize * 4)?;
        let p = Q4oMtpPrepParams {
            n_tok,
            d,
            row_bytes: d / 32 * 18,
            h_stride: n_streams * d,
            out_stride: n_streams * 2 * d,
            n_streams,
            vocab,
            eps,
        };
        let pso = self.pso("q4o_mtp_prep")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, token_embd);
        cmd.set_view(1, tok_ids);
        cmd.set_view(2, enorm);
        cmd.set_view(3, hnorm);
        cmd.set_view(4, h_nextn);
        cmd.set_view(5, eh_in);
        cmd.set_bytes(6, &p);
        cmd.dispatch_threadgroups([1 + n_streams, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// PLE fusion (layer 1) for `n_tok` tokens in order. Shapes are fixed: d = 2048, 4 streams,
    /// conv kernel 4, dilation 3, 9 history slots. Reads `conv_in`, writes `conv_out`.
    /// `replay`: rebuild the conv state from `normed_save` only.
    pub fn ple_fusion(
        &self,
        cmd: &CommandBatch<'_>,
        b: &PleFusionBufs<'_>,
        n_tok: u32,
        eps: f32,
        replay: bool,
    ) -> Result<(), MetalError> {
        const D: u32 = 2048;
        const HCD: u32 = 8192;
        let t = n_tok as usize;
        check_len("ple_fusion", "conv_in", b.conv_in, Q4O_PLE_HIST * HCD as usize * 4)?;
        check_len("ple_fusion", "conv_out", b.conv_out, Q4O_PLE_HIST * HCD as usize * 4)?;
        check_len("ple_fusion", "normed_save", b.normed_save, t * HCD as usize * 4)?;
        check_len("ple_fusion", "conv1d_bf16", b.conv1d_bf16, HCD as usize * 4 * 2)?;
        if !replay {
            check_len("ple_fusion", "ple_key", b.ple_key, t * HCD as usize * 4)?;
            check_len("ple_fusion", "ple_val", b.ple_val, t * D as usize * 4)?;
            check_len("ple_fusion", "res_hc", b.res_hc, t * HCD as usize * 4)?;
        }
        let p = Q4oPleParams {
            n_tok,
            key_stride: HCD,
            val_stride: D,
            res_stride: HCD,
            normed_stride: HCD,
            replay: replay as u32,
            eps,
            inv_sqrt_d: 1.0f32 / (D as f32).sqrt(),
            gate_eps: 1e-6,
            _pad: [0; 3],
        };
        let pso = self.pso_threads("q4o_ple_fusion", 1024)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.ple_key);
        cmd.set_view(1, b.ple_val);
        cmd.set_view(2, b.res_hc);
        cmd.set_view(3, b.norm_key);
        cmd.set_view(4, b.norm_query);
        cmd.set_view(5, b.norm_conv);
        cmd.set_view(6, b.conv1d_bf16);
        cmd.set_view(7, b.conv_in);
        cmd.set_view(8, b.conv_out);
        cmd.set_view(9, b.normed_save);
        cmd.set_bytes(10, &p);
        cmd.dispatch_threadgroups([4, 1, 1], [1024, 1, 1]);
        Ok(())
    }

    /// Fused Gated DeltaNet for one layer and `n_tok` tokens in order (decode, verify, replay
    /// and prefill). Reads `conv_in` / `ssm_in`, writes `conv_out` / `ssm_out`.
    /// `replay`: states only, `gdn_out` untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn(
        &self,
        cmd: &CommandBatch<'_>,
        b: &GdnBufs<'_>,
        n_tok: u32,
        n_k_heads: u32,
        n_v_heads: u32,
        eps: f32,
        replay: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let hd = Q4O_GDN_HEAD_DIM as u32;
        let key_dim = n_k_heads * hd;
        let value_dim = n_v_heads * hd;
        let conv_ch = 2 * key_dim + value_dim;
        let qkvz_stride = conv_ch + value_dim;
        let t = n_tok as usize;
        if n_v_heads % n_k_heads != 0 {
            return Err(invalid(format!("gdn: n_v_heads={n_v_heads} % n_k_heads={n_k_heads} != 0")));
        }
        check_len("gdn", "qkvz", b.qkvz, t * qkvz_stride as usize * 4)?;
        check_len("gdn", "ba", b.ba, t * 2 * n_v_heads as usize * 4)?;
        check_len("gdn", "conv_in", b.conv_in, 3 * conv_ch as usize * 4)?;
        check_len("gdn", "conv_out", b.conv_out, 3 * conv_ch as usize * 4)?;
        let state_bytes = (n_v_heads * hd * hd) as usize * 4;
        check_len("gdn", "ssm_in", b.ssm_in, state_bytes)?;
        check_len("gdn", "ssm_out", b.ssm_out, state_bytes)?;
        for (what, v) in [("ssm_in", b.ssm_in), ("ssm_out", b.ssm_out), ("qkvz", b.qkvz)] {
            check_align16("gdn", what, v)?;
        }
        if !replay {
            check_len("gdn", "gdn_out", b.gdn_out, t * value_dim as usize * 4)?;
            check_align16("gdn", "gdn_out", b.gdn_out)?;
        }
        let p = Q4oGdnParams {
            n_tok,
            qkvz_stride,
            ba_stride: 2 * n_v_heads,
            out_stride: value_dim,
            n_k_heads,
            n_v_heads,
            replay: replay as u32,
            eps,
            scale: 1.0f32 / (hd as f32).sqrt(),
            _pad: [0; 3],
        };
        let pso = self.pso_threads("q4o_gdn", Q4O_GDN_THREADS)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.qkvz);
        cmd.set_view(1, b.ba);
        cmd.set_view(2, b.conv_w);
        cmd.set_view(3, b.dt_bias);
        cmd.set_view(4, b.ssm_a);
        cmd.set_view(5, b.ssm_norm);
        cmd.set_view(6, b.conv_in);
        cmd.set_view(7, b.conv_out);
        cmd.set_view(8, b.ssm_in);
        cmd.set_view(9, b.ssm_out);
        cmd.set_view(10, b.gdn_out);
        cmd.set_bytes(11, &p);
        cmd.dispatch_threadgroups([n_v_heads, 1, 1], [Q4O_GDN_THREADS, 1, 1]);
        Ok(())
    }

    /// QSA prep for `n_tok` tokens at positions `start_pos..`: normed and roped q into `qsa_q`,
    /// f16 K/V appended, `k_raw` stored and `k_pool` written for every completed block.
    pub fn qsa_prep(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaPrepBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        has_indexer: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let hd = Q4O_QSA_HEAD_DIM as u32;
        if start_pos + n_tok > shape.cap {
            return Err(invalid(format!(
                "qsa_prep: positions {start_pos}..{} exceed cap {}",
                start_pos + n_tok,
                shape.cap
            )));
        }
        let kv_bytes = (shape.n_kv * shape.cap * hd) as usize * 2;
        check_len("qsa_prep", "k_cache", b.k_cache, kv_bytes)?;
        check_len("qsa_prep", "v_cache", b.v_cache, kv_bytes)?;
        check_len("qsa_prep", "qsa_q", b.qsa_q, (n_tok * shape.n_heads * hd) as usize * 4)?;
        if has_indexer {
            check_len("qsa_prep", "k_raw", b.k_raw, shape.cap as usize * Q4O_IDX_HEAD_DIM * 4)?;
            check_len(
                "qsa_prep",
                "k_pool",
                b.k_pool,
                (shape.cap / shape.kpool) as usize * Q4O_IDX_HEAD_DIM * 4,
            )?;
        }
        let p = Q4oQsaPrepParams {
            n_tok,
            start_pos,
            cap: shape.cap,
            n_heads: shape.n_heads,
            n_kv: shape.n_kv,
            rope_half: shape.rope_half,
            qg_stride: shape.n_heads * 2 * hd,
            k_stride: shape.n_kv * hd,
            v_stride: shape.n_kv * hd,
            idx_k_stride: Q4O_IDX_HEAD_DIM as u32,
            has_indexer: has_indexer as u32,
            kpool: shape.kpool,
            eps: shape.eps,
            _pad: [0; 3],
        };
        let pso = self.pso("q4o_qsa_prep")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.qsa_qg);
        cmd.set_view(1, b.qsa_k);
        cmd.set_view(2, b.qsa_v);
        cmd.set_view(3, b.idx_k);
        cmd.set_view(4, b.q_norm);
        cmd.set_view(5, b.k_norm);
        cmd.set_view(6, b.idx_k_norm);
        cmd.set_view(7, b.inv_freq);
        cmd.set_view(8, b.k_cache);
        cmd.set_view(9, b.v_cache);
        cmd.set_view(10, b.k_raw);
        cmd.set_view(11, b.k_pool);
        cmd.set_view(12, b.qsa_q);
        cmd.set_bytes(13, &p);
        let n_tg = shape.n_heads + shape.n_kv + has_indexer as u32;
        cmd.dispatch_threadgroups([n_tg, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// QSA attention for `n_tok` query tokens at `start_pos..`, then `* sigmoid(gate)` into
    /// `attn_out`. Encodes the split pass and, when some token has more than one split, a
    /// barrier and the merge pass. Decode and verify use `Q4O_ATTN_SPLIT_KEYS`; prefill may
    /// use `Q4O_ATTN_SPLIT_ALL` (one split per token, no partials).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attn(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaAttnBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        use_sel: bool,
        split_keys: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if split_keys == 0 || !split_keys.is_multiple_of(32) {
            return Err(invalid(format!("qsa_attn: split_keys={split_keys} must be a multiple of 32")));
        }
        if shape.n_heads / shape.n_kv != 8 {
            return Err(invalid("qsa_attn: kernel assumes 8 query heads per kv head".into()));
        }
        let hd = Q4O_QSA_HEAD_DIM as u32;
        let max_splits = q4o_attn_max_splits(start_pos, n_tok, split_keys);
        if max_splits > 1 {
            check_len(
                "qsa_attn",
                "part",
                b.part,
                q4o_attn_partial_floats(n_tok as usize, max_splits as usize, shape.n_heads as usize) * 4,
            )?;
        }
        check_len("qsa_attn", "attn_out", b.attn_out, (n_tok * shape.n_heads * hd) as usize * 4)?;
        if use_sel {
            check_len("qsa_attn", "sel", b.sel, n_tok as usize * shape.sel_stride() * 4)?;
        }
        for (what, v) in [("qsa_q", b.qsa_q), ("k_cache", b.k_cache), ("v_cache", b.v_cache)] {
            check_align16("qsa_attn", what, v)?;
        }
        let p = Q4oAttnParams {
            n_tok,
            start_pos,
            cap: shape.cap,
            split_keys,
            max_splits,
            n_heads: shape.n_heads,
            n_kv: shape.n_kv,
            qg_stride: shape.n_heads * 2 * hd,
            out_stride: shape.n_heads * hd,
            use_sel: use_sel as u32,
            sparse_min_len: shape.sparse_min_len(),
            sel_stride: shape.sel_stride() as u32,
            kpool: shape.kpool,
            scale: 1.0f32 / (hd as f32).sqrt(),
            only_sparse: 0,
            _pad: 0,
        };
        let pso = self.pso(match (self.attn_lpk, self.attn_unroll) {
            (true, _) => "q4o_qsa_attn_lpk",
            (false, 4) => "q4o_qsa_attn_u4",
            _ => "q4o_qsa_attn",
        })?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.qsa_q);
        cmd.set_view(1, b.qsa_qg);
        cmd.set_view(2, b.k_cache);
        cmd.set_view(3, b.v_cache);
        cmd.set_view(4, b.sel);
        cmd.set_view(5, b.part);
        cmd.set_view(6, b.attn_out);
        cmd.set_bytes(7, &p);
        cmd.dispatch_threadgroups([max_splits, shape.n_kv, n_tok], [256, 1, 1]);
        if max_splits > 1 {
            cmd.memory_barrier_buffers();
            let pso = self.pso("q4o_qsa_attn_merge")?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, b.qsa_qg);
            cmd.set_view(1, b.sel);
            cmd.set_view(2, b.part);
            cmd.set_view(3, b.attn_out);
            cmd.set_bytes(4, &p);
            cmd.dispatch_threadgroups([shape.n_heads, n_tok, 1], [256, 1, 1]);
        }
        Ok(())
    }

    /// Causal prefill attention for `n_tok` query tokens at `start_pos..`. Dense tokens go through
    /// the tiled kernel (4 query tokens share each K/V row load); when `use_sel`, tokens with
    /// `L >= sparse_min_len` then run the per-token kernel over their selection in one split.
    /// Prefill results are not bitwise equal to the split decode form, so verify windows must use
    /// `qsa_attn` with `Q4O_ATTN_SPLIT_KEYS`. `part` is unused.
    pub fn qsa_attn_prefill(
        &self,
        cmd: &CommandBatch<'_>,
        b: &QsaAttnBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
        use_sel: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if shape.n_heads / shape.n_kv != 8 {
            return Err(invalid("qsa_attn_prefill: kernel assumes 8 query heads per kv head".into()));
        }
        let hd = Q4O_QSA_HEAD_DIM as u32;
        check_len("qsa_attn_prefill", "attn_out", b.attn_out, (n_tok * shape.n_heads * hd) as usize * 4)?;
        for (what, v) in [("qsa_q", b.qsa_q), ("k_cache", b.k_cache), ("v_cache", b.v_cache)] {
            check_align16("qsa_attn_prefill", what, v)?;
        }
        let any_sparse = use_sel && start_pos + n_tok >= shape.sparse_min_len();
        if any_sparse {
            check_len("qsa_attn_prefill", "sel", b.sel, n_tok as usize * shape.sel_stride() * 4)?;
        }
        let mut p = Q4oAttnParams {
            n_tok,
            start_pos,
            cap: shape.cap,
            split_keys: Q4O_ATTN_SPLIT_ALL,
            max_splits: 1,
            n_heads: shape.n_heads,
            n_kv: shape.n_kv,
            qg_stride: shape.n_heads * 2 * hd,
            out_stride: shape.n_heads * hd,
            use_sel: use_sel as u32,
            sparse_min_len: shape.sparse_min_len(),
            sel_stride: shape.sel_stride() as u32,
            kpool: shape.kpool,
            scale: 1.0f32 / (hd as f32).sqrt(),
            only_sparse: 0,
            _pad: 0,
        };
        let has_dense = !use_sel || start_pos + 1 < shape.sparse_min_len();
        if has_dense {
            let pso = self.pso("q4o_qsa_attn_prefill")?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, b.qsa_q);
            cmd.set_view(1, b.qsa_qg);
            cmd.set_view(2, b.k_cache);
            cmd.set_view(3, b.v_cache);
            cmd.set_view(4, b.attn_out);
            cmd.set_bytes(5, &p);
            cmd.dispatch_threadgroups([n_tok.div_ceil(4), shape.n_kv, 1], [256, 1, 1]);
        }
        if any_sparse {
            p.only_sparse = 1;
            let pso = self.pso("q4o_qsa_attn")?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, b.qsa_q);
            cmd.set_view(1, b.qsa_qg);
            cmd.set_view(2, b.k_cache);
            cmd.set_view(3, b.v_cache);
            cmd.set_view(4, b.sel);
            cmd.set_view(5, b.part);
            cmd.set_view(6, b.attn_out);
            cmd.set_bytes(7, &p);
            cmd.dispatch_threadgroups([1, shape.n_kv, n_tok], [256, 1, 1]);
        }
        Ok(())
    }

    /// Lightning indexer for `n_tok` query tokens at `start_pos..`: scores, barrier, top-k
    /// selection into `sel`. Tokens with `L < sparse_min_len` are skipped by the kernels.
    /// Returns `false` (and encodes nothing) when no token of the call reaches the sparse range;
    /// pass the return value as `use_sel` to `qsa_attn`.
    pub fn indexer_select(
        &self,
        cmd: &CommandBatch<'_>,
        b: &IndexerBufs<'_>,
        shape: &QsaShape,
        start_pos: u32,
        n_tok: u32,
    ) -> Result<bool, MetalError> {
        if n_tok == 0 || start_pos + n_tok < shape.sparse_min_len() {
            return Ok(false);
        }
        if shape.idx_heads > 4 {
            return Err(invalid(format!("indexer_select: {} heads > 4", shape.idx_heads)));
        }
        let max_blocks = (start_pos + n_tok) / shape.kpool;
        let score_stride = max_blocks.next_multiple_of(4);
        check_len("indexer_select", "scores", b.scores, (n_tok * score_stride) as usize * 4)?;
        check_len("indexer_select", "sel", b.sel, n_tok as usize * shape.sel_stride() * 4)?;
        check_len("indexer_select", "k_pool", b.k_pool, max_blocks as usize * Q4O_IDX_HEAD_DIM * 4)?;
        check_align16("indexer_select", "k_pool", b.k_pool)?;
        check_align16("indexer_select", "idx_q", b.idx_q)?;
        let p = Q4oIndexerParams {
            n_tok,
            start_pos,
            n_heads: shape.idx_heads,
            rope_half: shape.rope_half,
            idx_q_stride: shape.idx_heads * Q4O_IDX_HEAD_DIM as u32,
            score_stride,
            sel_stride: shape.sel_stride() as u32,
            sparse_min_len: shape.sparse_min_len(),
            top_blocks: shape.top_blocks,
            kpool: shape.kpool,
            eps: shape.eps,
            scale: 1.0f32 / (Q4O_IDX_HEAD_DIM as f32).sqrt(),
        };
        let pso = self.pso("q4o_indexer_score")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.idx_q);
        cmd.set_view(1, b.q_norm);
        cmd.set_view(2, b.inv_freq);
        cmd.set_view(3, b.k_pool);
        cmd.set_view(4, b.scores);
        cmd.set_bytes(5, &p);
        cmd.dispatch_threadgroups([max_blocks.div_ceil(256), n_tok, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();
        let pso = self.pso_threads("q4o_indexer_select", 1024)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, b.scores);
        cmd.set_view(1, b.sel);
        cmd.set_bytes(2, &p);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [1024, 1, 1]);
        Ok(true)
    }

    /// Softmax over `n_exp` router logits per token, top-k by probability (ties to the lower
    /// id), weights `p / max(sum_topk p, renorm_eps)` in rank order.
    pub fn router_topk(
        &self,
        cmd: &CommandBatch<'_>,
        logits: &BufferView,
        topk_ids: &BufferView,
        topk_w: &BufferView,
        p: Q4oRouterParams,
    ) -> Result<(), MetalError> {
        if p.n_tok == 0 {
            return Ok(());
        }
        if p.n_exp > 256 || p.top_k > 32 || p.top_k > p.n_exp {
            return Err(invalid(format!("router_topk: n_exp={} top_k={}", p.n_exp, p.top_k)));
        }
        let pso = self.pso("q4o_router_topk")?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, logits);
        cmd.set_view(1, topk_ids);
        cmd.set_view(2, topk_w);
        cmd.set_bytes(3, &p);
        cmd.dispatch_threadgroups([p.n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }
}

/// RoPE inverse frequencies for the QSA and indexer RoPE, computed exactly as
/// `rope_neox_inplace` does: `1 / theta^(2i / rope_dim)`.
pub fn qwen4_rope_inv_freq(rope_dim: usize, theta: f32) -> Vec<f32> {
    let half = rope_dim / 2;
    (0..half)
        .map(|i| 1.0f32 / theta.powf(2.0 * (i as f32) / (rope_dim as f32)))
        .collect()
}

// ---------------------------------------------------------------------------
// Host-side PLE gather
// ---------------------------------------------------------------------------

/// CPU gather of the per-layer token embedding (PLE) rows: hashes each position's n-grams and
/// dequantizes the 16 selected 128-wide rows of `per_layer_token_embd.weight` straight from the
/// GGUF mmap into a `[T][2048]` f32 destination (head h at `h * 128`). The table never goes to
/// the GPU. Same rows and values as `PleHasher::gather_ple_rows_f32`.
/// Gathers of at least this many tokens use several threads.
const PLE_PAR_MIN_TOK: usize = 8;
const PLE_MAX_THREADS: usize = 8;

pub struct Qwen4PleGather {
    gguf: Arc<GgufFile>,
    hasher: PleHasher,
    ty: GgmlType,
    /// Byte offset of the table inside `gguf_data_slice()`.
    table_offset: usize,
    row_bytes: usize,
    n_rows: u64,
    scale: Option<f32>,
}

impl Qwen4PleGather {
    pub fn new(gguf: Arc<GgufFile>, config: &Qwen4Config) -> Result<Self, MetalError> {
        let hasher = PleHasher::from_config(config).map_err(|e| invalid(format!("PLE: {e}")))?;
        let table = gguf
            .require_tensor("per_layer_token_embd.weight")
            .map_err(|e| invalid(format!("PLE: {e}")))?;
        if table.dims[0] as usize != hasher.head_dim() {
            return Err(invalid(format!(
                "PLE table ne0 {} != head_dim {}",
                table.dims[0],
                hasher.head_dim()
            )));
        }
        let ty = table.ggml_type;
        let row_bytes = ty
            .row_byte_size(hasher.head_dim() as u64)
            .map_err(|e| invalid(format!("PLE: {e}")))?;
        let table_offset = table.byte_offset as usize;
        let n_rows = table.dims[1];
        let scale = match gguf.tensor("per_layer_token_embd.scale") {
            Some(info) => {
                let mut s = [0.0f32; 1];
                dequantize_row(info.ggml_type, gguf.tensor_data(info), &mut s)
                    .map_err(|e| invalid(format!("PLE scale: {e}")))?;
                Some(s[0])
            }
            None => None,
        };
        // Gathers hit random rows, so readahead around a fault only pulls in pages nobody reads
        // and pushes weight pages out of the page cache.
        let n_bytes = n_rows as usize * row_bytes;
        let data = gguf.gguf_data_slice();
        if table_offset + n_bytes <= data.len() {
            // Safety: the range is inside the GGUF mapping, which `gguf` keeps alive.
            unsafe { crate::mmap_advise(data.as_ptr().add(table_offset), n_bytes, crate::MmapAdvice::Random) };
        }
        Ok(Self {
            gguf,
            hasher,
            ty,
            table_offset,
            row_bytes,
            n_rows,
            scale,
        })
    }

    /// Floats per token (`n_heads * head_dim`, 2048).
    pub fn output_dim(&self) -> usize {
        self.hasher.output_dim()
    }

    pub fn hasher(&self) -> &PleHasher {
        &self.hasher
    }

    /// Gathers rows for positions `start_pos..start_pos + n_tok` of `token_history` into `out`
    /// (`n_tok * output_dim()` floats).
    pub fn gather(
        &self,
        token_history: &[u32],
        start_pos: usize,
        n_tok: usize,
        out: &mut [f32],
    ) -> Result<(), MetalError> {
        let dim = self.output_dim();
        if out.len() < n_tok * dim {
            return Err(invalid(format!("PLE gather: out has {} floats, needs {}", out.len(), n_tok * dim)));
        }
        if start_pos + n_tok > token_history.len() {
            return Err(invalid(format!(
                "PLE gather: positions {start_pos}..{} past history len {}",
                start_pos + n_tok,
                token_history.len()
            )));
        }
        let n_heads = self.hasher.n_heads();
        let mut rows = vec![0u64; n_tok * n_heads];
        for (t, tok_rows) in rows.chunks_mut(n_heads).enumerate() {
            self.hasher
                .hash_position(token_history, start_pos + t, tok_rows)
                .map_err(|e| invalid(format!("PLE hash: {e}")))?;
            if let Some(&row) = tok_rows.iter().find(|&&r| r >= self.n_rows) {
                return Err(invalid(format!("PLE row {row} >= table rows {}", self.n_rows)));
            }
        }
        // The rows are random 4 KiB pages of a 10.7 GiB table that mostly sits on the SSD, so a
        // cold gather is page-fault bound. Several threads keep several reads in flight; every
        // token is still computed by exactly one thread, so the values do not change.
        let out = &mut out[..n_tok * dim];
        let threads = if n_tok >= PLE_PAR_MIN_TOK {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(PLE_MAX_THREADS).min(n_tok)
        } else {
            1
        };
        if threads <= 1 {
            return self.gather_rows(&rows, out);
        }
        let per = n_tok.div_ceil(threads);
        std::thread::scope(|sc| {
            let jobs: Vec<_> = out
                .chunks_mut(per * dim)
                .zip(rows.chunks(per * n_heads))
                .map(|(o, r)| sc.spawn(move || self.gather_rows(r, o)))
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap_or_else(|_| Err(invalid("PLE gather thread panicked".into()))))
        })
    }

    /// Dequantizes the hashed `rows` (`n_heads` per token) into `out` (`output_dim()` per token).
    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), MetalError> {
        let data = self.gguf.gguf_data_slice();
        let hd = self.hasher.head_dim();
        let n_heads = self.hasher.n_heads();
        for (tok_rows, tok_out) in rows.chunks(n_heads).zip(out.chunks_mut(self.output_dim())) {
            for (h, &row) in tok_rows.iter().enumerate() {
                let off = self.table_offset + row as usize * self.row_bytes;
                dequantize_row(self.ty, &data[off..off + self.row_bytes], &mut tok_out[h * hd..(h + 1) * hd])
                    .map_err(|e| invalid(format!("PLE dequant: {e}")))?;
            }
            if let Some(s) = self.scale {
                for v in tok_out.iter_mut() {
                    *v *= s;
                }
            }
        }
        Ok(())
    }

    /// `gather` straight into a shared-storage buffer view (`ple_emb`). The caller must make sure
    /// no GPU work reads the view while this runs (the decode plan signals a shared event after).
    pub fn gather_into(
        &self,
        token_history: &[u32],
        start_pos: usize,
        n_tok: usize,
        dst: &BufferView,
    ) -> Result<(), MetalError> {
        let n = n_tok * self.output_dim();
        check_len("PLE gather_into", "dst", dst, n * 4)?;
        if !dst.buffer.is_shared() || !dst.offset.is_multiple_of(4) {
            return Err(invalid("PLE gather_into: dst must be shared and 4-byte aligned".into()));
        }
        // Safety: the view is in bounds (checked) and shared; the caller guarantees no GPU access.
        let out = unsafe {
            std::slice::from_raw_parts_mut(dst.buffer.contents_ptr().add(dst.offset).cast::<f32>(), n)
        };
        self.gather(token_history, start_pos, n_tok, out)
    }
}
