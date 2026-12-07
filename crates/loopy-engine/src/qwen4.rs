//! Qwen4-35B-A3B (`qwen4exp`) inference engine on Metal.
//!
//! Mirrors the public API of the CUDA `CudaQwen4Engine` so that `loopy run` and `loopy bench`
//! drive both. Kernels come from `loopy_metal::qwen4_quant` (weights) and
//! `loopy_metal::qwen4_ops` (everything else); the plan is `docs/qwen4_metal_port.md`.
//!
//! - Decode encodes a whole token into command buffers with routing on the GPU and no mid-token
//!   readback. Only the argmax token comes back to the CPU, which needs it to hash the next
//!   token's PLE rows. The greedy loop is pipelined: token N+1's embedding and layer 0 are
//!   committed (reading token N's argmax straight from GPU memory) before the CPU has seen
//!   token N; the rest of token N+1 is committed once the CPU has gathered its PLE rows.
//! - Windows of 2..=16 tokens run the decode kernels with `T = n` (bitwise equal per token).
//! - Prefill runs chunks of up to `LOOPY_QWEN4_PREFILL_CHUNK` (default 512) tokens through the
//!   simdgroup GEMMs, grouped MoE GEMMs, batched GDN and tiled causal attention.
//! - GDN conv/SSM states and the PLE conv state live in A/B arenas: every kernel reads arena
//!   `parity` and writes `1 - parity`; the engine flips `parity` after each committed step.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{Qwen4Config, Sampler};
use loopy_metal::qwen4_ops::{
    q4o_attn_partial_floats, qwen4_rope_inv_freq, GdnBufs, IndexerBufs, PleFusionBufs, QsaAttnBufs,
    QsaPrepBufs, QsaShape, Qwen4OpsKernels, Qwen4PleGather, Q4oRouterParams, Q4O_ATTN_SPLIT_KEYS,
    Q4O_PLE_HIST,
};
use loopy_metal::qwen4_quant::{
    Q4Epilogue, Q4HcShape, Q4Mat, Qwen4QuantKernels, Q4Q_MOE_SLOTS, Q4Q_PLAN_WORDS,
};
use loopy_metal::{BufferView, CommandBatch, MetalBuffer, MetalDevice, QuantType, ResidencySet, StageStats};

use crate::error::{EngineError, Result};
use crate::qwen4_weights::{
    Qwen4AttnWeights, Qwen4GdnWeights, Qwen4HcWeights, Qwen4LayerWeights, Qwen4MoeLayerWeights,
    Qwen4QsaWeights, Qwen4Tensor, Qwen4Weights,
};
use crate::{
    EngineConfig, ForwardWindowOutput, GenerateConfig, GenerationOutput, PrefillOutput,
    SamplingMode, SpecStats, StopReason,
};

/// Largest window that runs the decode/verify kernels (`T = n`).
pub const QWEN4_METAL_MAX_WINDOW: usize = 16;
const DEFAULT_PREFILL_CHUNK: usize = 512;
const MOE_RENORM_EPS: f32 = 6.103_515_6e-5; // 2^-14

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// How the trunk kernels of one encode pass are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// `T <= 16`: decode/verify kernels (token t bitwise equal to a 1-token call).
    Seq,
    /// `T > 16`: prefill GEMMs.
    Prefill,
}

fn shared(dev: &MetalDevice, bytes: usize, label: &str) -> Result<Arc<MetalBuffer>> {
    Ok(dev.alloc_shared_zeroed(bytes.max(16).next_multiple_of(16), Some(label))?)
}

/// Activation scratch for windows of up to `cap_tok` tokens.
struct Scratch {
    cap_tok: usize,
    res_hc: BufferView,
    hc_li: BufferView,
    inv: BufferView,
    cur: BufferView,
    qkvz: BufferView,
    ba: BufferView,
    gdn_out: BufferView,
    qg: BufferView,
    k: BufferView,
    v: BufferView,
    idx_q: BufferView,
    idx_k: BufferView,
    qsa_q: BufferView,
    attn_out: BufferView,
    attn_part: BufferView,
    scores: BufferView,
    sel: BufferView,
    router_logits: BufferView,
    topk_ids: BufferView,
    topk_w: BufferView,
    moe_inter: BufferView,
    sh_gate: BufferView,
    ys: BufferView,
    plan: BufferView,
    pf_plan: BufferView,
    ple_emb: BufferView,
    ple_key: BufferView,
    ple_val: BufferView,
    ple_normed: BufferView,
    tok_ids: BufferView,
    out_tok: BufferView,
    lm_scratch: BufferView,
    logits: BufferView,
    taps: Option<BufferView>,
}

impl Scratch {
    fn alloc(dev: &MetalDevice, cfg: &Qwen4Config, cap_tok: usize, kv_cap: usize, shape: &QsaShape) -> Result<Self> {
        let c = cap_tok;
        let d = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hcd = cfg.hc_dim();
        let f = |n: usize, label: &str| -> Result<BufferView> { Ok(shared(dev, n * 4, label)?.full_view()) };
        let li_stride = cfg.hc_low_rank + hc;
        let qkvz_w = cfg.ssm_conv_channels() + cfg.ssm_value_dim();
        let n_head_q = cfg.n_heads * cfg.head_dim;
        let max_splits = kv_cap.div_ceil(Q4O_ATTN_SPLIT_KEYS as usize);
        let score_stride = (kv_cap / shape.kpool.max(1) as usize).next_multiple_of(4);
        let slots = Q4Q_MOE_SLOTS as usize;
        let top_k = cfg.n_experts_used;
        let pf_words = Qwen4QuantKernels::moe_prefill_plan_words(c as u32, top_k as u32);
        let lm_bytes = Qwen4QuantKernels::lm_head_scratch_bytes(QWEN4_METAL_MAX_WINDOW as u32, cfg.vocab_size as u32);
        let taps = if env_flag("LOOPY_QWEN4_DEBUG_TAPS") {
            Some(f(2 * cfg.n_trunk_layers * hcd + d, "q4_taps")?)
        } else {
            None
        };
        Ok(Self {
            cap_tok: c,
            res_hc: f(c * hcd, "q4_res_hc")?,
            hc_li: f(c * li_stride, "q4_hc_li")?,
            inv: f(c * hc, "q4_inv")?,
            cur: f(c * d, "q4_cur")?,
            qkvz: f(c * qkvz_w, "q4_qkvz")?,
            ba: f(c * 2 * cfg.ssm_time_step_rank, "q4_ba")?,
            gdn_out: f(c * cfg.ssm_value_dim(), "q4_gdn_out")?,
            qg: f(c * 2 * n_head_q, "q4_qg")?,
            k: f(c * cfg.n_kv_heads * cfg.head_dim, "q4_k")?,
            v: f(c * cfg.n_kv_heads * cfg.value_dim, "q4_v")?,
            idx_q: f(c * cfg.indexer_n_heads * cfg.indexer_head_dim, "q4_idx_q")?,
            idx_k: f(c * cfg.indexer_head_dim, "q4_idx_k")?,
            qsa_q: f(c * n_head_q, "q4_qsa_q")?,
            attn_out: f(c * cfg.n_heads * cfg.value_dim, "q4_attn_out")?,
            attn_part: f(
                q4o_attn_partial_floats(QWEN4_METAL_MAX_WINDOW, max_splits, cfg.n_heads),
                "q4_attn_part",
            )?,
            scores: f(c * score_stride, "q4_scores")?,
            sel: f(c * shape.sel_stride(), "q4_sel")?,
            router_logits: f(c * cfg.n_experts, "q4_router_logits")?,
            topk_ids: f(c * top_k, "q4_topk_ids")?,
            topk_w: f(c * top_k, "q4_topk_w")?,
            moe_inter: f(c * slots * cfg.expert_ff, "q4_moe_inter")?,
            sh_gate: f(c.next_multiple_of(4), "q4_sh_gate")?,
            ys: f(c * slots * d, "q4_ys")?,
            plan: f(Q4Q_PLAN_WORDS, "q4_plan")?,
            pf_plan: f(pf_words, "q4_pf_plan")?,
            ple_emb: f(c * cfg.ple_dim().max(1), "q4_ple_emb")?,
            ple_key: f(c * hcd, "q4_ple_key")?,
            ple_val: f(c * d, "q4_ple_val")?,
            ple_normed: f(c * hcd, "q4_ple_normed")?,
            tok_ids: f(c, "q4_tok_ids")?,
            out_tok: f(QWEN4_METAL_MAX_WINDOW, "q4_out_tok")?,
            lm_scratch: shared(dev, lm_bytes, "q4_lm_scratch")?.full_view(),
            logits: f(QWEN4_METAL_MAX_WINDOW * cfg.vocab_size, "q4_logits")?,
            taps,
        })
    }
}

struct GdnState {
    conv: [BufferView; 2],
    ssm: [BufferView; 2],
}

struct QsaCache {
    k: BufferView,
    v: BufferView,
    k_raw: BufferView,
    k_pool: BufferView,
}

/// Rows of an f32 `[T][width]` buffer: `rows(view, t0, n, width)`.
fn rows(v: &BufferView, t0: usize, n: usize, width: usize) -> BufferView {
    v.slice(t0 * width * 4, n * width * 4)
}

pub struct MetalQwen4Engine {
    weights: Arc<Qwen4Weights>,
    device: MetalDevice,
    config: EngineConfig,
    q: Qwen4QuantKernels,
    o: Qwen4OpsKernels,
    ple: Option<Qwen4PleGather>,
    hc_shape: Q4HcShape,
    qsa_shape: QsaShape,
    inv_freq: BufferView,
    gdn: Vec<Option<GdnState>>,
    qsa: Vec<Option<QsaCache>>,
    ple_conv: Option<[BufferView; 2]>,
    /// First trunk layer with PLE fusion (part B of a pipelined decode token starts here).
    ple_layer: usize,
    parity: usize,
    s: Scratch,
    kv_cap: usize,
    token_history: Vec<u32>,
    seq_len: usize,
    warmed_up: bool,
    dispatches: Cell<u32>,
    last_token_dispatches: u32,
    profiling: bool,
    profile: BTreeMap<String, StageStats>,
    /// Debug: ops that use the decode kernels inside prefill (`LOOPY_QWEN4_PF_SEQ=hc,proj,...`).
    pf_seq: Vec<String>,
    /// Timing experiment: kernel classes left out of decode (`LOOPY_QWEN4_SKIP=hc,moe,...`).
    /// The output is garbage; only the time per token means something.
    skip: Vec<String>,
    decode_gpu_ms: f64,
}

impl MetalQwen4Engine {
    pub fn new(weights: Arc<Qwen4Weights>, config: EngineConfig) -> Result<Self> {
        let device = weights.device().clone();
        let cfg = weights.config().clone();
        if cfg.hc_count != 4 {
            return Err(EngineError::Unsupported(format!("hc_count {} (kernels need 4)", cfg.hc_count)));
        }
        let q = Qwen4QuantKernels::new(weights.pipelines().clone());
        let o = Qwen4OpsKernels::new(weights.pipelines().clone());
        let kv_cap = config.initial_full_kv_capacity.max(256).next_multiple_of(128);
        let hc_shape = Q4HcShape::qwen4(cfg.hidden_size as u32, cfg.hc_count as u32, cfg.hc_low_rank as u32, cfg.rms_norm_eps);
        let qsa_shape = QsaShape::from_config(&cfg, kv_cap as u32);
        let chunk = env_usize("LOOPY_QWEN4_PREFILL_CHUNK", DEFAULT_PREFILL_CHUNK).max(QWEN4_METAL_MAX_WINDOW);
        let s = Scratch::alloc(&device, &cfg, chunk, kv_cap, &qsa_shape)?;
        let inv_freq = device
            .alloc_shared_init(&qwen4_rope_inv_freq(cfg.rope_dim, cfg.rope_theta), Some("q4_inv_freq"))?
            .full_view();

        let conv_ch = cfg.ssm_conv_channels();
        let conv_bytes = cfg.ssm_conv_history() * conv_ch * 4;
        let ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let mut gdn = Vec::with_capacity(cfg.n_trunk_layers);
        let mut qsa = Vec::with_capacity(cfg.n_trunk_layers);
        let mut ple_layer = cfg.n_trunk_layers;
        let hd = cfg.head_dim;
        let idx_hd = cfg.indexer_head_dim;
        for (il, l) in cfg.layers.iter().take(cfg.n_trunk_layers).enumerate() {
            if l.has_ple && ple_layer == cfg.n_trunk_layers {
                ple_layer = il;
            }
            if l.is_recurrent {
                let mk = |b: usize, n: &str| -> Result<BufferView> { Ok(shared(&device, b, n)?.full_view()) };
                gdn.push(Some(GdnState {
                    conv: [mk(conv_bytes, "q4_conv_a")?, mk(conv_bytes, "q4_conv_b")?],
                    ssm: [mk(ssm_bytes, "q4_ssm_a")?, mk(ssm_bytes, "q4_ssm_b")?],
                }));
                qsa.push(None);
            } else {
                gdn.push(None);
                let kv_bytes = cfg.n_kv_heads * kv_cap * hd * 2;
                qsa.push(Some(QsaCache {
                    k: shared(&device, kv_bytes, "q4_k_cache")?.full_view(),
                    v: shared(&device, kv_bytes, "q4_v_cache")?.full_view(),
                    k_raw: shared(&device, kv_cap * idx_hd * 4, "q4_k_raw")?.full_view(),
                    k_pool: shared(&device, (kv_cap / 4) * idx_hd * 4, "q4_k_pool")?.full_view(),
                }));
            }
        }
        let (ple, ple_conv) = if cfg.has_ple() {
            if cfg.ple_conv_history() != Q4O_PLE_HIST || cfg.ple_layers.len() != 1 {
                return Err(EngineError::Unsupported(format!(
                    "PLE history {} on {} layers (kernels need {} on 1 layer)",
                    cfg.ple_conv_history(),
                    cfg.ple_layers.len(),
                    Q4O_PLE_HIST
                )));
            }
            let b = Q4O_PLE_HIST * cfg.hc_dim() * 4;
            (
                Some(Qwen4PleGather::new(weights.gguf().clone(), &cfg)?),
                Some([shared(&device, b, "q4_ple_conv_a")?.full_view(), shared(&device, b, "q4_ple_conv_b")?.full_view()]),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            weights,
            device,
            config,
            q,
            o,
            ple,
            hc_shape,
            qsa_shape,
            inv_freq,
            gdn,
            qsa,
            ple_conv,
            ple_layer,
            parity: 0,
            s,
            kv_cap,
            token_history: Vec::with_capacity(kv_cap),
            seq_len: 0,
            warmed_up: false,
            dispatches: Cell::new(0),
            last_token_dispatches: 0,
            profiling: env_flag("LOOPY_QWEN4_PROFILE"),
            profile: BTreeMap::new(),
            pf_seq: std::env::var("LOOPY_QWEN4_PF_SEQ")
                .unwrap_or_default()
                .split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect(),
            skip: std::env::var("LOOPY_QWEN4_SKIP")
                .unwrap_or_default()
                .split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect(),
            decode_gpu_ms: 0.0,
        })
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

    /// Built-in MTP drafting is not wired on Metal yet, so the engine reports no MTP head and the
    /// CLI resolves speculative modes to plain decode.
    pub fn has_mtp(&self) -> bool {
        false
    }

    /// Dispatches encoded for the last single decode token.
    pub fn dispatches_per_token(&self) -> u32 {
        self.last_token_dispatches
    }

    pub fn warmup(&mut self) -> Result<()> {
        if !self.warmed_up {
            self.q.warm_up()?;
            self.o.precompile()?;
            self.warmed_up = true;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        // Only the input arena of the next step needs zeros; clear both to keep it simple.
        for g in self.gdn.iter().flatten() {
            for v in g.conv.iter().chain(g.ssm.iter()) {
                v.buffer.zero();
            }
        }
        if let Some(p) = &self.ple_conv {
            p[0].buffer.zero();
            p[1].buffer.zero();
        }
        self.parity = 0;
        self.token_history.clear();
        self.seq_len = 0;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Encoding helpers
    // -----------------------------------------------------------------------

    fn begin(&self, label: &str) -> Result<CommandBatch<'_>> {
        begin_cb(&self.device, self.weights.residency_set(), self.profiling, label)
    }

    /// Ends one dependent step: a buffer barrier, or a timed stage boundary when profiling.
    fn step(&self, cmd: &mut CommandBatch<'_>, n_disp: u32, stage: &str) -> Result<()> {
        self.dispatches.set(self.dispatches.get() + n_disp);
        if self.profiling {
            cmd.end_stage(stage)?;
        } else {
            cmd.memory_barrier_buffers();
        }
        Ok(())
    }

    fn skip(&self, class: &str) -> bool {
        !self.skip.is_empty() && self.skip.iter().any(|x| x == class)
    }

    /// Debug override: `op` runs the decode kernels even in prefill mode.
    fn op_mode(&self, mode: Mode, op: &str) -> Mode {
        if mode == Mode::Prefill && self.pf_seq.iter().any(|x| x == op || x == "all") {
            Mode::Seq
        } else {
            mode
        }
    }

    fn mat(t: &Qwen4Tensor, out: &BufferView, out_stride: usize) -> Q4Mat {
        Q4Mat { w: t.view.clone(), ty: t.ty, rows: t.rows(), cols: t.cols(), out: out.clone(), out_stride: out_stride as u32 }
    }

    fn cfg(&self) -> &Qwen4Config {
        self.weights.config()
    }

    fn tap(&self, cmd: &mut CommandBatch<'_>, slot: usize, src: &BufferView, width: usize) -> Result<()> {
        if let Some(t) = &self.s.taps {
            let hcd = self.cfg().hc_dim();
            self.o.copy_f32(cmd, src, &t.slice(slot * hcd * 4, width * 4), width as u32)?;
            self.step(cmd, 1, "tap")?;
        }
        Ok(())
    }

    /// HC pre-mix: `hc_li` (low-rank + inject) and `cur` from `res_hc`.
    fn enc_hc_pre(&self, cmd: &mut CommandBatch<'_>, hc: &Qwen4HcWeights, t0: usize, n: usize, mode: Mode, stage: &str) -> Result<()> {
        if self.skip("hc") {
            return Ok(());
        }
        let s = &self.s;
        let hcd = self.cfg().hc_dim();
        let li = self.hc_shape.hc_li_stride as usize;
        let d = self.cfg().hidden_size;
        let res = rows(&s.res_hc, t0, n, hcd);
        let hc_li = rows(&s.hc_li, t0, n, li);
        let cur = rows(&s.cur, t0, n, d);
        let nt = n as u32;
        match self.op_mode(mode, "hc") {
            Mode::Seq => {
                self.q.hc_down(cmd, &res, &hc.norm, &hc.down.q4w(), &hc_li, hc.down.rows(), &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
                self.q.hc_up_collapse(cmd, &res, &hc.norm, &hc_li, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
            }
            Mode::Prefill => {
                let inv = rows(&s.inv, t0, n, 4);
                self.q.hc_rms(cmd, &res, &inv, &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
                self.q.hc_down_prefill(cmd, &res, &hc.norm, &inv, &hc.down.q4w(), &hc_li, hc.down.rows(), &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
                self.q.hc_up_collapse_prefill(cmd, &res, &hc.norm, &inv, &hc_li, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
            }
        }
        Ok(())
    }

    /// GEMV (`Seq`) or GEMM (`Prefill`) of several matrices sharing the input `x`.
    fn enc_proj(&self, cmd: &CommandBatch<'_>, mats: &[Q4Mat], x: &BufferView, x_stride: usize, n: u32, mode: Mode) -> Result<u32> {
        match self.op_mode(mode, "proj") {
            Mode::Seq => {
                // gemv_multi takes at most 4 matrices of at most 2 types.
                let mut groups: Vec<Vec<Q4Mat>> = Vec::new();
                for m in mats {
                    let fits = groups.last().is_some_and(|g| {
                        let mut tys: Vec<QuantType> = g.iter().map(|x| x.ty).collect();
                        tys.push(m.ty);
                        tys.sort_by_key(|t| *t as u32);
                        tys.dedup();
                        g.len() < 4 && tys.len() <= 2
                    });
                    if fits {
                        groups.last_mut().unwrap().push(m.clone());
                    } else {
                        groups.push(vec![m.clone()]);
                    }
                }
                for g in &groups {
                    self.q.gemv_multi(cmd, g, x, x_stride as u32, n, &Q4Epilogue::None)?;
                }
                Ok(groups.len() as u32)
            }
            Mode::Prefill => {
                for m in mats {
                    self.q.gemm_prefill(cmd, m, x, x_stride as u32, n, &Q4Epilogue::None)?;
                }
                Ok(mats.len() as u32)
            }
        }
    }

    /// `res_hc += 2 sigmoid(inject) * (W @ x)` (output projection with the HC epilogue).
    fn enc_out_combine(&self, cmd: &CommandBatch<'_>, w: &Qwen4Tensor, x: &BufferView, x_stride: usize, t0: usize, n: usize, mode: Mode) -> Result<()> {
        let s = &self.s;
        let hcd = self.cfg().hc_dim();
        let li = self.hc_shape.hc_li_stride as usize;
        let res = rows(&s.res_hc, t0, n, hcd);
        let epi = Q4Epilogue::HcCombine { hc_li: rows(&s.hc_li, t0, n, li), shape: self.hc_shape };
        let m = Self::mat(w, &res, hcd);
        match self.op_mode(mode, "proj") {
            Mode::Seq => self.q.gemv_multi(cmd, std::slice::from_ref(&m), x, x_stride as u32, n as u32, &epi)?,
            Mode::Prefill => self.q.gemm_prefill(cmd, &m, x, x_stride as u32, n as u32, &epi)?,
        }
        Ok(())
    }

    fn enc_gdn(&self, cmd: &mut CommandBatch<'_>, il: usize, gw: &Qwen4GdnWeights, t0: usize, n: usize, mode: Mode) -> Result<()> {
        let cfg = self.cfg();
        let s = &self.s;
        let d = cfg.hidden_size;
        let qkvz_w = cfg.ssm_conv_channels() + cfg.ssm_value_dim();
        let ba_w = 2 * cfg.ssm_time_step_rank;
        let vd = cfg.ssm_value_dim();
        let qkvz = rows(&s.qkvz, t0, n, qkvz_w);
        let ba = rows(&s.ba, t0, n, ba_w);
        let out = rows(&s.gdn_out, t0, n, vd);
        let cur = rows(&s.cur, t0, n, d);
        if !self.skip("proj") {
            let nd = self.enc_proj(cmd, &[Self::mat(&gw.qkvz, &qkvz, qkvz_w), Self::mat(&gw.ba, &ba, ba_w)], &cur, d, n as u32, mode)?;
            self.step(cmd, nd, "gdn_proj")?;
        }
        let st = self.gdn[il].as_ref().ok_or_else(|| EngineError::InvalidConfig(format!("layer {il}: no GDN state")))?;
        let p = self.parity;
        if !self.skip("gdn") {
        self.o.gdn(
            cmd,
            &GdnBufs {
                qkvz: &qkvz,
                ba: &ba,
                conv_w: &gw.conv1d,
                dt_bias: &gw.dt_bias,
                ssm_a: &gw.ssm_a,
                ssm_norm: &gw.ssm_norm,
                conv_in: &st.conv[p],
                conv_out: &st.conv[1 - p],
                ssm_in: &st.ssm[p],
                ssm_out: &st.ssm[1 - p],
                gdn_out: &out,
            },
            n as u32,
            cfg.ssm_group_count as u32,
            cfg.ssm_time_step_rank as u32,
            cfg.rms_norm_eps,
            false,
        )?;
        self.step(cmd, 1, "gdn")?;
        }
        if !self.skip("out") {
            self.enc_out_combine(cmd, &gw.ssm_out, &out, vd, t0, n, mode)?;
            self.step(cmd, 1, "gdn_out")?;
        }
        Ok(())
    }

    fn enc_qsa(&self, cmd: &mut CommandBatch<'_>, il: usize, qw: &Qwen4QsaWeights, t0: usize, n: usize, start_pos: usize, mode: Mode) -> Result<()> {
        let cfg = self.cfg();
        let s = &self.s;
        let d = cfg.hidden_size;
        let shape = &self.qsa_shape;
        let hd = cfg.head_dim;
        let qg_w = 2 * cfg.n_heads * hd;
        let kv_w = cfg.n_kv_heads * hd;
        let idx_hd = cfg.indexer_head_dim;
        let idx_q_w = cfg.indexer_n_heads * idx_hd;
        let cur = rows(&s.cur, t0, n, d);
        let qg = rows(&s.qg, t0, n, qg_w);
        let k = rows(&s.k, t0, n, kv_w);
        let v = rows(&s.v, t0, n, cfg.n_kv_heads * cfg.value_dim);
        let idx_k = rows(&s.idx_k, t0, n, idx_hd);
        let idx_q = rows(&s.idx_q, t0, n, idx_q_w);
        let qsa_q = rows(&s.qsa_q, t0, n, cfg.n_heads * hd);
        let attn_out = rows(&s.attn_out, t0, n, cfg.n_heads * cfg.value_dim);
        let pos = start_pos as u32;
        let nt = n as u32;
        let sparse = qw.indexer.is_some() && pos + nt >= shape.sparse_min_len();

        let mut mats = vec![
            Self::mat(&qw.q, &qg, qg_w),
            Self::mat(&qw.k, &k, kv_w),
            Self::mat(&qw.v, &v, cfg.n_kv_heads * cfg.value_dim),
        ];
        if let Some(ix) = &qw.indexer {
            mats.push(Self::mat(&ix.k_proj, &idx_k, idx_hd));
            if sparse {
                mats.push(Self::mat(&ix.q_proj, &idx_q, idx_q_w));
            }
        }
        if !self.skip("proj") {
            let nd = self.enc_proj(cmd, &mats, &cur, d, nt, mode)?;
            self.step(cmd, nd, "qsa_proj")?;
        }

        let c = self.qsa[il].as_ref().ok_or_else(|| EngineError::InvalidConfig(format!("layer {il}: no QSA cache")))?;
        let skip_attn = self.skip("attn");
        let (idx_k_norm, idx_q_norm) = match &qw.indexer {
            Some(ix) => (&ix.k_norm, &ix.q_norm),
            None => (&qw.k_norm, &qw.q_norm),
        };
        if !skip_attn {
        self.o.qsa_prep(
            cmd,
            &QsaPrepBufs {
                qsa_qg: &qg,
                qsa_k: &k,
                qsa_v: &v,
                idx_k: &idx_k,
                q_norm: &qw.q_norm,
                k_norm: &qw.k_norm,
                idx_k_norm,
                inv_freq: &self.inv_freq,
                k_cache: &c.k,
                v_cache: &c.v,
                k_raw: &c.k_raw,
                k_pool: &c.k_pool,
                qsa_q: &qsa_q,
            },
            shape,
            pos,
            nt,
            qw.indexer.is_some(),
        )?;
        self.step(cmd, 1, "qsa_prep")?;
        }
        let sel = rows(&s.sel, t0, n, shape.sel_stride());
        let use_sel = if sparse && !skip_attn {
            let score_stride = ((start_pos + n) / shape.kpool as usize).next_multiple_of(4);
            let scores = s.scores.slice(0, n * score_stride * 4);
            let used = self.o.indexer_select(
                cmd,
                &IndexerBufs { idx_q: &idx_q, q_norm: idx_q_norm, inv_freq: &self.inv_freq, k_pool: &c.k_pool, scores: &scores, sel: &sel },
                shape,
                pos,
                nt,
            )?;
            if used {
                self.step(cmd, 2, "indexer")?;
            }
            used
        } else {
            false
        };
        let bufs = QsaAttnBufs {
            qsa_q: &qsa_q,
            qsa_qg: &qg,
            k_cache: &c.k,
            v_cache: &c.v,
            sel: &sel,
            part: &s.attn_part,
            attn_out: &attn_out,
        };
        match mode {
            _ if skip_attn => {}
            Mode::Prefill if self.op_mode(mode, "attn") == Mode::Seq => {
                self.o.qsa_attn(cmd, &bufs, shape, pos, nt, use_sel, loopy_metal::qwen4_ops::Q4O_ATTN_SPLIT_ALL)?;
                self.step(cmd, 1, "qsa_attn")?;
            }
            Mode::Seq => {
                self.o.qsa_attn(cmd, &bufs, shape, pos, nt, use_sel, Q4O_ATTN_SPLIT_KEYS)?;
                let splits = (start_pos + n).div_ceil(Q4O_ATTN_SPLIT_KEYS as usize);
                self.step(cmd, if splits > 1 { 2 } else { 1 }, "qsa_attn")?;
            }
            Mode::Prefill => {
                self.o.qsa_attn_prefill(cmd, &bufs, shape, pos, nt, use_sel)?;
                self.step(cmd, 1 + use_sel as u32, "qsa_attn")?;
            }
        }
        if !self.skip("out") {
            self.enc_out_combine(cmd, &qw.o, &attn_out, cfg.n_heads * cfg.value_dim, t0, n, mode)?;
            self.step(cmd, 1, "qsa_out")?;
        }
        Ok(())
    }

    fn enc_moe(&self, cmd: &mut CommandBatch<'_>, mw: &Qwen4MoeLayerWeights, t0: usize, n: usize, mode: Mode) -> Result<()> {
        let cfg = self.cfg();
        let s = &self.s;
        let d = cfg.hidden_size;
        let n_exp = cfg.n_experts;
        let top_k = cfg.n_experts_used;
        let slots = Q4Q_MOE_SLOTS as usize;
        let cur = rows(&s.cur, t0, n, d);
        let logits = rows(&s.router_logits, t0, n, n_exp);
        let ids = rows(&s.topk_ids, t0, n, top_k);
        let tw = rows(&s.topk_w, t0, n, top_k);
        let inter = rows(&s.moe_inter, t0, n, slots * cfg.expert_ff);
        let sh_gate = s.sh_gate.slice(t0 * 4, n.next_multiple_of(4) * 4);
        let ys = rows(&s.ys, t0, n, slots * d);
        let res = rows(&s.res_hc, t0, n, cfg.hc_dim());
        let hc_li = rows(&s.hc_li, t0, n, self.hc_shape.hc_li_stride as usize);
        let nt = n as u32;
        let m = &mw.moe;
        match self.op_mode(mode, "moe") {
            Mode::Seq => {
                if !self.skip("router") {
                    self.q.router_topk(cmd, &mw.router, &cur, d as u32, d as u32, n_exp as u32, top_k as u32, &logits, &ids, &tw, nt)?;
                    self.step(cmd, 2, "router")?;
                }
                if self.skip("moe") {
                    return Ok(());
                }
                if n == 1 || n > QWEN4_METAL_MAX_WINDOW {
                    self.q.moe_gate_up(cmd, m, &cur, d as u32, &ids, &inter, &sh_gate, nt)?;
                    self.step(cmd, 1, "moe_gate_up")?;
                    self.q.moe_down_combine(cmd, m, &inter, &ids, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                    self.step(cmd, 1, "moe_down")?;
                } else {
                    self.q.moe_plan(cmd, &ids, &s.plan, top_k as u32, nt)?;
                    self.step(cmd, 1, "moe_plan")?;
                    self.q.moe_gate_up_grouped(cmd, m, &cur, d as u32, &s.plan, &inter, &sh_gate, nt)?;
                    self.step(cmd, 1, "moe_gate_up")?;
                    self.q.moe_down_grouped(cmd, m, &inter, &s.plan, &ys, nt)?;
                    self.step(cmd, 1, "moe_down")?;
                    self.q.moe_combine(cmd, m, &ys, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                    self.step(cmd, 1, "moe_combine")?;
                }
            }
            Mode::Prefill => {
                let rm = Q4Mat { w: mw.router.clone(), ty: QuantType::F32, rows: n_exp as u32, cols: d as u32, out: logits.clone(), out_stride: n_exp as u32 };
                self.q.gemm_prefill(cmd, &rm, &cur, d as u32, nt, &Q4Epilogue::None)?;
                self.step(cmd, 1, "router")?;
                self.o.router_topk(
                    cmd,
                    &logits,
                    &ids,
                    &tw,
                    Q4oRouterParams {
                        n_tok: nt,
                        n_exp: n_exp as u32,
                        top_k: top_k as u32,
                        logit_stride: n_exp as u32,
                        out_stride: top_k as u32,
                        renorm_eps: MOE_RENORM_EPS,
                        _pad: [0; 2],
                    },
                )?;
                self.step(cmd, 1, "router")?;
                self.q.moe_prefill_plan(cmd, &ids, &s.pf_plan, top_k as u32, nt)?;
                self.step(cmd, 1, "moe_plan")?;
                self.q.moe_prefill_gate_up(cmd, m, &cur, d as u32, &s.pf_plan, &inter, &sh_gate, nt)?;
                self.step(cmd, 1, "moe_gate_up")?;
                self.q.moe_prefill_down(cmd, m, &inter, &s.pf_plan, &ys, nt)?;
                self.step(cmd, 1, "moe_down")?;
                self.q.moe_combine(cmd, m, &ys, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                self.step(cmd, 1, "moe_combine")?;
            }
        }
        Ok(())
    }

    fn enc_ple(&self, cmd: &mut CommandBatch<'_>, lw: &Qwen4LayerWeights, t0: usize, n: usize, mode: Mode) -> Result<()> {
        let Some(pw) = &lw.ple else { return Ok(()) };
        let cfg = self.cfg();
        let s = &self.s;
        let hcd = cfg.hc_dim();
        let d = cfg.hidden_size;
        let pd = cfg.ple_dim();
        let key = rows(&s.ple_key, t0, n, hcd);
        let val = rows(&s.ple_val, t0, n, d);
        let emb = rows(&s.ple_emb, t0, n, pd);
        let nd = self.enc_proj(cmd, &[Self::mat(&pw.key, &key, hcd), Self::mat(&pw.value, &val, d)], &emb, pd, n as u32, mode)?;
        self.step(cmd, nd, "ple_proj")?;
        let conv = self.ple_conv.as_ref().ok_or_else(|| EngineError::InvalidConfig("no PLE conv state".into()))?;
        let p = self.parity;
        self.o.ple_fusion(
            cmd,
            &PleFusionBufs {
                ple_key: &key,
                ple_val: &val,
                res_hc: &rows(&s.res_hc, t0, n, hcd),
                norm_key: &pw.norm_key,
                norm_query: &pw.norm_query,
                norm_conv: &pw.norm_conv,
                conv1d_bf16: &pw.conv1d,
                conv_in: &conv[p],
                conv_out: &conv[1 - p],
                normed_save: &rows(&s.ple_normed, t0, n, hcd),
            },
            n as u32,
            cfg.rms_norm_eps,
            false,
        )?;
        self.step(cmd, 1, "ple_fusion")?;
        Ok(())
    }

    /// Trunk layers `layers` for window rows `0..n` at positions `start_pos..`.
    fn enc_layers(&self, cmd: &mut CommandBatch<'_>, layers: std::ops::Range<usize>, n: usize, start_pos: usize, mode: Mode) -> Result<()> {
        let hcd = self.cfg().hc_dim();
        for il in layers {
            let lw = &self.weights.layers[il];
            self.enc_ple(cmd, lw, 0, n, mode)?;
            self.enc_hc_pre(cmd, &lw.hc_attn, 0, n, mode, "hc_attn")?;
            match &lw.attn {
                Qwen4AttnWeights::Gdn(gw) => self.enc_gdn(cmd, il, gw, 0, n, mode)?,
                Qwen4AttnWeights::Qsa(qw) => self.enc_qsa(cmd, il, qw, 0, n, start_pos, mode)?,
            }
            self.tap(cmd, 2 * il, &rows(&self.s.res_hc, n - 1, 1, hcd), hcd)?;
            self.enc_hc_pre(cmd, &lw.hc_ffn, 0, n, mode, "hc_ffn")?;
            self.enc_moe(cmd, &lw.moe, 0, n, mode)?;
            self.tap(cmd, 2 * il + 1, &rows(&self.s.res_hc, n - 1, 1, hcd), hcd)?;
        }
        Ok(())
    }

    /// Embedding of `n` tokens read from `tok_src` (u32 GPU buffer) into `res_hc`.
    fn enc_embed(&self, cmd: &mut CommandBatch<'_>, tok_src: &BufferView, n: usize) -> Result<()> {
        let cfg = self.cfg();
        self.o.embed(
            cmd,
            &self.weights.token_embd.view,
            tok_src,
            &rows(&self.s.res_hc, 0, n, cfg.hc_dim()),
            n as u32,
            cfg.hidden_size as u32,
            cfg.hc_count as u32,
            cfg.vocab_size as u32,
        )?;
        self.step(cmd, 1, "embed")
    }

    /// Output head over window rows `t0..t0+n`: HC collapse, then argmax into `out_tok[0..n]`
    /// (greedy) or full logits into `logits[0..n]`.
    fn enc_head(&self, cmd: &mut CommandBatch<'_>, t0: usize, n: usize, sampling: SamplingMode) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let hc = &self.weights.output_hc;
        self.enc_hc_pre(cmd, hc, t0, n, Mode::Seq, "hc_head")?;
        let cur = rows(&self.s.cur, t0, n, d);
        self.tap(cmd, 2 * cfg.n_trunk_layers, &rows(&self.s.cur, t0 + n - 1, 1, d), d)?;
        let w = self.weights.output.q4w();
        match sampling {
            SamplingMode::Greedy if self.skip("lm") => {}
            SamplingMode::Greedy => {
                self.q.lm_head_argmax(
                    cmd,
                    &w,
                    d as u32,
                    &cur,
                    d as u32,
                    &self.s.lm_scratch,
                    &self.s.out_tok,
                    n as u32,
                    cfg.vocab_size as u32,
                )?;
                self.step(cmd, 2, "lm_head")?;
            }
            SamplingMode::Logits => {
                self.q.lm_head_logits(cmd, &w, d as u32, cfg.vocab_size as u32, &cur, d as u32, &self.s.logits, n as u32)?;
                self.step(cmd, 1, "lm_head")?;
            }
        }
        Ok(())
    }

    fn add_profile(&mut self, rep: loopy_metal::ProfileReport) {
        for (k, v) in rep.stages {
            let e = self.profile.entry(k).or_default();
            e.gpu_ms += v.gpu_ms;
            e.wall_ms += v.wall_ms;
            e.calls += v.calls;
        }
    }

    /// Per-stage GPU time table collected with `LOOPY_QWEN4_PROFILE=1` (one command buffer per
    /// stage, so absolute times include a commit round trip per stage).
    pub fn profile_table(&self) -> String {
        let total: f64 = self.profile.values().map(|s| s.gpu_ms).sum();
        let mut v: Vec<_> = self.profile.iter().collect();
        v.sort_by(|a, b| b.1.gpu_ms.total_cmp(&a.1.gpu_ms));
        let mut out = format!("{:<14} {:>10} {:>8} {:>10}\n", "stage", "gpu_ms", "share", "calls");
        for (k, s) in v {
            out.push_str(&format!(
                "{:<14} {:>10.2} {:>7.1}% {:>10}\n",
                k,
                s.gpu_ms,
                100.0 * s.gpu_ms / total.max(1e-9),
                s.calls
            ));
        }
        out
    }

    pub fn reset_profile(&mut self) {
        self.profile.clear();
    }

    // -----------------------------------------------------------------------
    // CPU-side token bookkeeping
    // -----------------------------------------------------------------------

    fn check_tokens(&self, tokens: &[u32]) -> Result<()> {
        let vocab = self.cfg().vocab_size;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(EngineError::InvalidArgument(format!("token {t} >= vocab {vocab}")));
        }
        if self.seq_len + tokens.len() > self.kv_cap {
            return Err(EngineError::InvalidArgument(format!(
                "context {} exceeds the KV capacity {}",
                self.seq_len + tokens.len(),
                self.kv_cap
            )));
        }
        Ok(())
    }

    /// Appends `tokens` to the history and gathers their PLE rows into `ple_emb[0..n]`.
    /// The caller guarantees that no in-flight GPU work reads `ple_emb`.
    fn push_tokens_and_gather(&mut self, tokens: &[u32]) -> Result<()> {
        let start = self.token_history.len();
        self.token_history.extend_from_slice(tokens);
        if let Some(g) = &self.ple {
            g.gather_into(&self.token_history, start, tokens.len(), &self.s.ple_emb)?;
        }
        Ok(())
    }

    fn write_tok_ids(&self, tokens: &[u32]) {
        self.s.tok_ids.buffer.write_slice(self.s.tok_ids.offset, tokens);
    }

    fn read_out_tok(&self, n: usize) -> Vec<u32> {
        let p = unsafe { self.s.out_tok.buffer.contents_ptr().add(self.s.out_tok.offset).cast::<u32>() };
        (0..n).map(|i| unsafe { p.add(i).read_volatile() }).collect()
    }

    fn read_logits(&self, row: usize) -> Vec<f32> {
        let v = self.cfg().vocab_size;
        let p = unsafe { self.s.logits.buffer.contents_ptr().add(self.s.logits.offset).cast::<f32>() };
        unsafe { std::slice::from_raw_parts(p.add(row * v), v).to_vec() }
    }

    /// Debug taps of the last forward (`LOOPY_QWEN4_DEBUG_TAPS=1`): `res_hc` after every
    /// attention and FFN block of the last token, then the collapsed pre-LM-head state. Same
    /// layout as `CpuQwen4State::taps`.
    pub fn read_debug_taps(&self) -> Option<Vec<Vec<f32>>> {
        let t = self.s.taps.as_ref()?;
        let cfg = self.cfg();
        let hcd = cfg.hc_dim();
        let n = 2 * cfg.n_trunk_layers;
        let all: Vec<f32> = unsafe {
            std::slice::from_raw_parts(t.buffer.contents_ptr().add(t.offset).cast::<f32>(), n * hcd + cfg.hidden_size).to_vec()
        };
        let mut out: Vec<Vec<f32>> = all[..n * hcd].chunks(hcd).map(|c| c.to_vec()).collect();
        out.push(all[n * hcd..].to_vec());
        Some(out)
    }

    // -----------------------------------------------------------------------
    // Forward passes
    // -----------------------------------------------------------------------

    /// One synchronous window of `1..=16` tokens (decode kernels with `T = n`).
    fn run_window(&mut self, tokens: &[u32], sampling: SamplingMode, head_rows: usize) -> Result<(f64, f64)> {
        let n = tokens.len();
        if n == 0 || n > QWEN4_METAL_MAX_WINDOW {
            return Err(EngineError::InvalidArgument(format!("window of {n} tokens (1..=16)")));
        }
        self.check_tokens(tokens)?;
        let wall = Instant::now();
        self.push_tokens_and_gather(tokens)?;
        self.write_tok_ids(tokens);
        let start = self.seq_len;
        self.dispatches.set(0);
        let mut cmd = self.begin("qwen4_window")?;
        let tok_ids = self.s.tok_ids.slice(0, n * 4);
        self.enc_embed(&mut cmd, &tok_ids, n)?;
        self.enc_layers(&mut cmd, 0..self.cfg().n_trunk_layers, n, start, Mode::Seq)?;
        self.enc_head(&mut cmd, n - head_rows, head_rows, sampling)?;
        let (timing, rep) = cmd.commit_and_wait()?;
        if n == 1 {
            self.last_token_dispatches = self.dispatches.get();
        }
        self.add_profile(rep);
        self.parity ^= 1;
        self.seq_len += n;
        Ok((timing.gpu_ms, wall.elapsed().as_secs_f64() * 1000.0))
    }

    /// Runs `tokens` (1..=16) as one window and returns the next token for every position.
    pub fn forward_window(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<ForwardWindowOutput> {
        let n = tokens.len();
        let (gpu_ms, wall_ms) = self.run_window(tokens, sampling, n)?;
        Ok(match sampling {
            SamplingMode::Greedy => ForwardWindowOutput { token_ids: self.read_out_tok(n), logits: None, gpu_ms, wall_ms },
            SamplingMode::Logits => {
                let mut ids = Vec::with_capacity(n);
                for r in 0..n {
                    let l = self.read_logits(r);
                    ids.push(argmax(&l));
                }
                ForwardWindowOutput { token_ids: ids, logits: Some(self.read_logits(n - 1)), gpu_ms, wall_ms }
            }
        })
    }

    /// Debug: resets, runs the first `n_layers` trunk layers over `tokens` as one prefill chunk
    /// and returns `res_hc` for every token (`[T][hc_dim]`), plus `cur` (`[T][d]`) when
    /// `want_cur` (the last block's FFN input).
    pub fn debug_trunk_res_hc(&mut self, tokens: &[u32], n_layers: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        self.warmup()?;
        self.reset()?;
        self.check_tokens(tokens)?;
        let n = tokens.len();
        if n > self.s.cap_tok {
            return Err(EngineError::InvalidArgument("debug_trunk_res_hc: more tokens than the chunk".into()));
        }
        self.push_tokens_and_gather(tokens)?;
        self.write_tok_ids(tokens);
        let mode = if n <= QWEN4_METAL_MAX_WINDOW { Mode::Seq } else { Mode::Prefill };
        let mut cmd = self.begin("qwen4_debug")?;
        let tok_ids = self.s.tok_ids.slice(0, n * 4);
        self.enc_embed(&mut cmd, &tok_ids, n)?;
        self.enc_layers(&mut cmd, 0..n_layers, n, 0, mode)?;
        cmd.commit_and_wait()?;
        self.parity ^= 1;
        self.seq_len += n;
        let cfg = self.cfg();
        let read = |v: &BufferView, len: usize| -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(v.buffer.contents_ptr().add(v.offset).cast::<f32>(), len).to_vec() }
        };
        Ok((read(&self.s.res_hc, n * cfg.hc_dim()), read(&self.s.cur, n * cfg.hidden_size)))
    }

    pub fn prefill(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<PrefillOutput> {
        self.prefill_with_mtp(tokens, sampling, false)
    }

    /// Resets the state and prefills `tokens`. `populate_mtp` is accepted for API parity and
    /// ignored (no MTP on Metal yet).
    pub fn prefill_with_mtp(&mut self, tokens: &[u32], sampling: SamplingMode, _populate_mtp: bool) -> Result<PrefillOutput> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prefill requires >= 1 token".into()));
        }
        self.warmup()?;
        self.reset()?;
        self.check_tokens(tokens)?;
        let wall = Instant::now();
        let mut gpu_ms = 0.0;
        let chunk = self.s.cap_tok;
        let n_chunks = tokens.len().div_ceil(chunk);
        for (ci, ch) in tokens.chunks(chunk).enumerate() {
            let last = ci + 1 == n_chunks;
            let n = ch.len();
            if n <= QWEN4_METAL_MAX_WINDOW {
                let (g, _) = self.run_window(ch, sampling, 1)?;
                gpu_ms += g;
                continue;
            }
            self.push_tokens_and_gather(ch)?;
            self.write_tok_ids(ch);
            let start = self.seq_len;
            let mut cmd = self.begin("qwen4_prefill")?;
            let tok_ids = self.s.tok_ids.slice(0, n * 4);
            self.enc_embed(&mut cmd, &tok_ids, n)?;
            self.enc_layers(&mut cmd, 0..self.cfg().n_trunk_layers, n, start, Mode::Prefill)?;
            if last {
                self.enc_head(&mut cmd, n - 1, 1, sampling)?;
            }
            let (timing, rep) = cmd.commit_and_wait()?;
            self.add_profile(rep);
            gpu_ms += timing.gpu_ms;
            self.parity ^= 1;
            self.seq_len += n;
        }
        let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
        let (next_token_id, logits) = match sampling {
            SamplingMode::Greedy => (self.read_out_tok(1)[0], None),
            SamplingMode::Logits => {
                let l = self.read_logits(0);
                (argmax(&l), Some(l))
            }
        };
        let eff_gb_s = if gpu_ms > 0.0 {
            self.weights.gpu_bytes() as f64 * n_chunks as f64 / (gpu_ms * 1e6)
        } else {
            0.0
        };
        Ok(PrefillOutput { next_token_id, logits, prompt_tokens: tokens.len(), gpu_ms, wall_ms, eff_gb_s })
    }

    /// Greedy decode of up to `max_new` tokens after `first_tok`, pipelined across tokens (see
    /// the module docs). `on_token` returns false to stop. Returns the GPU time spent.
    fn decode_greedy_pipelined<F>(&mut self, first_tok: u32, max_new: usize, mut on_token: F) -> Result<()>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new == 0 {
            return Ok(());
        }
        let n_layers = self.cfg().n_trunk_layers;
        let split = self.ple_layer.min(n_layers);
        // `out_tok[0]` carries the token to embed. Seed it with the first token.
        self.s.out_tok.buffer.write_slice(self.s.out_tok.offset, &[first_tok]);
        self.check_tokens(&[first_tok])?;
        self.push_tokens_and_gather(&[first_tok])?;
        let out_tok = self.s.out_tok.slice(0, 4);
        let dev = self.device.clone();
        let wts = self.weights.clone();
        let rs = wts.residency_set();
        let prof = self.profiling;

        // Token 0: both parts, committed at once.
        self.dispatches.set(0);
        let mut a = begin_cb(&dev, rs, prof, "qwen4_decode_a")?;
        self.enc_embed(&mut a, &out_tok, 1)?;
        self.enc_layers(&mut a, 0..split, 1, self.seq_len, Mode::Seq)?;
        let pa = a.commit_async()?;
        let mut b = begin_cb(&dev, rs, prof, "qwen4_decode_b")?;
        self.enc_layers(&mut b, split..n_layers, 1, self.seq_len, Mode::Seq)?;
        self.enc_head(&mut b, 0, 1, SamplingMode::Greedy)?;
        self.last_token_dispatches = self.dispatches.get();
        let mut pending_b = b.commit_async()?;
        let mut pending_a = Some(pa);
        let mut produced = 0usize;
        loop {
            // State bookkeeping for the token in flight: it reads `parity`, writes `1 - parity`.
            let pos_next = self.seq_len + 1;
            let more = produced + 1 < max_new && pos_next < self.kv_cap;
            // Encode the next token while the GPU runs the current one.
            let mut next_a = None;
            let mut next_b = None;
            if more {
                self.parity ^= 1;
                let mut a = begin_cb(&dev, rs, prof, "qwen4_decode_a")?;
                self.enc_embed(&mut a, &out_tok, 1)?;
                self.enc_layers(&mut a, 0..split, 1, pos_next, Mode::Seq)?;
                next_a = Some(a.commit_async()?);
                let mut b = begin_cb(&dev, rs, prof, "qwen4_decode_b")?;
                self.enc_layers(&mut b, split..n_layers, 1, pos_next, Mode::Seq)?;
                self.enc_head(&mut b, 0, 1, SamplingMode::Greedy)?;
                next_b = Some(b);
                self.parity ^= 1;
            }
            if let Some(pa) = pending_a.take() {
                let (t, rep) = pa.wait()?;
                self.decode_gpu_ms += t.gpu_ms;
                self.add_profile(rep);
            }
            let (t, rep) = pending_b.wait()?;
            self.decode_gpu_ms += t.gpu_ms;
            self.add_profile(rep);
            self.parity ^= 1;
            self.seq_len += 1;
            produced += 1;
            let tok = self.read_out_tok(1)[0];
            let keep = on_token(tok);
            let (Some(na), Some(nb)) = (next_a, next_b) else { break };
            if !keep {
                // Drop the uncommitted part B; part A only wrote arena `1 - parity` of the
                // layers before the PLE layer, which the next step overwrites anyway.
                drop(nb);
                let _ = na.wait();
                break;
            }
            self.check_tokens(&[tok])?;
            self.push_tokens_and_gather(&[tok])?;
            pending_a = Some(na);
            pending_b = nb.commit_async()?;
        }
        Ok(())
    }

    pub fn generate_with_callback<F>(&mut self, prompt_tokens: &[u32], cfg: &GenerateConfig, mut on_tokens: F) -> Result<GenerationOutput>
    where
        F: FnMut(&[u32]) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        let greedy = cfg.sampling.is_greedy();
        let mode = if greedy { SamplingMode::Greedy } else { SamplingMode::Logits };
        let t0 = Instant::now();
        let pf = self.prefill(prompt_tokens, mode)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_gpu_ms = pf.gpu_ms;
        if self.profiling {
            eprintln!("[qwen4-profile] prefill\n{}", self.profile_table());
            self.reset_profile();
        }
        let mut sampler = Sampler::new(cfg.sampling.clone());
        let mut generated: Vec<u32> = Vec::with_capacity(cfg.max_tokens);
        let mut stop_reason = StopReason::Length;
        let is_stop = |tok: u32| -> Option<StopReason> {
            if cfg.eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if cfg.stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };

        let decode_start = Instant::now();
        self.decode_gpu_ms = 0.0;
        if cfg.max_tokens > 0 {
            let first = if greedy { pf.next_token_id } else { sampler.sample(pf.logits.as_deref().unwrap_or(&[])) };
            if let Some(r) = is_stop(first) {
                stop_reason = r;
            } else {
                generated.push(first);
                if !on_tokens(&[first]) {
                    stop_reason = StopReason::Stop;
                }
            }
        }
        let pipelined = std::env::var("LOOPY_QWEN4_PIPE").map_or(true, |v| v != "0");
        if greedy && pipelined && stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
            let max_new = cfg.max_tokens - generated.len();
            let first = *generated.last().unwrap();
            self.decode_greedy_pipelined(first, max_new, |tok| {
                if let Some(r) = is_stop(tok) {
                    stop_reason = r;
                    return false;
                }
                generated.push(tok);
                if !on_tokens(&[tok]) {
                    stop_reason = StopReason::Stop;
                    return false;
                }
                generated.len() < cfg.max_tokens
            })?;
        }
        while stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
            let cur = *generated.last().unwrap();
            let out = self.forward_window(&[cur], mode)?;
            let tok = if greedy { out.token_ids[0] } else { sampler.sample(out.logits.as_deref().unwrap_or(&[])) };
            if let Some(r) = is_stop(tok) {
                stop_reason = r;
                break;
            }
            generated.push(tok);
            if !on_tokens(&[tok]) {
                stop_reason = StopReason::Stop;
            }
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_toks = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 { decode_toks as f64 / (decode_ms / 1000.0) } else { 0.0 };
        let prefill_tok_s = if prefill_ms > 0.0 { prompt_tokens.len() as f64 / (prefill_ms / 1000.0) } else { 0.0 };
        let active = self.weights.active_bytes_per_token() as f64;
        if self.profiling {
            eprintln!("[qwen4-profile] decode ({} tokens)\n{}", generated.len().saturating_sub(1), self.profile_table());
        }
        if std::env::var_os("LOOPY_VERBOSE").is_some() {
            eprintln!(
                "[loopy] qwen4 metal: {} dispatches per decode token at seq_len {}; decode GPU {:.3} ms/token, wall {:.3} ms/token",
                self.last_token_dispatches,
                self.seq_len,
                self.decode_gpu_ms / decode_toks.max(1) as f64,
                decode_ms / decode_toks.max(1) as f64
            );
        }
        Ok(GenerationOutput {
            token_ids: generated,
            prompt_tokens: prompt_tokens.len(),
            reused_prefix_tokens: 0,
            ttft_ms: prefill_ms,
            prefill_ms,
            prefill_gpu_ms,
            prefill_eff_gb_s: 0.0,
            decode_ms,
            decode_tok_s,
            prefill_tok_s,
            decode_eff_gb_s: decode_tok_s * active / 1e9,
            spec_stats: SpecStats::default(),
            stop_reason,
        })
    }

    // -----------------------------------------------------------------------
    // Speculative API (not wired on Metal yet)
    // -----------------------------------------------------------------------

    pub fn draft_mtp_greedy(&mut self, _cur_tok: u32, _draft_len: usize) -> Result<Vec<u32>> {
        Err(EngineError::Unsupported("Qwen4 MTP drafting is not implemented on Metal yet".into()))
    }

    pub fn forward_verify_with_replay(&mut self, _tokens: &[u32], _sampling: SamplingMode) -> Result<ForwardWindowOutput> {
        Err(EngineError::Unsupported("Qwen4 verify with replay is not implemented on Metal yet".into()))
    }

    pub fn commit_verify_replay(&mut self, _start: usize, _n: usize, _n_keep: usize, _toks: &[u32], _mtp: bool) -> Result<()> {
        Err(EngineError::Unsupported("Qwen4 verify with replay is not implemented on Metal yet".into()))
    }
}

fn begin_cb<'a>(dev: &'a MetalDevice, rs: Option<&'a ResidencySet>, profiling: bool, label: &str) -> Result<CommandBatch<'a>> {
    Ok(if profiling {
        CommandBatch::begin_profiled(dev, rs, Some(label))?
    } else {
        CommandBatch::begin_concurrent(dev, rs, Some(label))?
    })
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}
