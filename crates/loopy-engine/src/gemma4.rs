use std::collections::BTreeMap;
use std::sync::Arc;

use loopy_core::{GemmaConfig, GemmaVariant};
use loopy_metal::{
    AttnParams, BatchedAttnParams, BatchedQkNormRopeParams, BufferView, CommandBatch,
    LoopyKernels, MetalBuffer, MetalDevice, MoePlan, MoePrefillPlan, PipelineCache, PipelineKey,
    QkNormRopeParams, QuantType, ResidencySet, ShaderSuite, LM_ARGMAX_ROWS_PER_TG,
    MOE_MAX_EXPERTS, MOE_MAX_VERIFY_TOKENS, MOE_PLAN_MAX_TOKENS, MOE_PREFILL_MAX_PAIRS,
};

use crate::error::{EngineError, Result};
use crate::kv_cache::{BatchedKvCache, KvCache, DEFAULT_SWA_SLACK};
use crate::profiler::EngineProfile;
use crate::weights::{ModelWeights, MoeGateUpWeight, QuantWeight};

const MAX_ATTN_SPLITS: usize = 32;
const MAX_CHAIN_HISTORY: usize = 32;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SamplingMode {
    /// Two-stage GPU argmax skipping tanh softcap and 1 MB logits CPU transfer.
    Greedy,
    /// Full LM-head logits (with softcap if configured) + GPU argmax.
    Logits,
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub fp16_acc: bool,
    pub profile: bool,
    pub precompile_shaders: bool,
    pub initial_full_kv_capacity: usize,
    pub swa_slack: usize,
    pub max_batch_tokens: usize,
    pub default_chunk_size: usize,
    /// Keep attention K/V rows in a host store instead of GPU memory (single-stream Qwen4 only).
    pub kv_offload: Option<crate::kv_offload::KvOffloadTarget>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let profile = EngineProfile::from_env().enabled;
        Self {
            fp16_acc: false,
            profile,
            precompile_shaders: true,
            initial_full_kv_capacity: 8192,
            swa_slack: DEFAULT_SWA_SLACK,
            max_batch_tokens: 512,
            default_chunk_size: 256,
            kv_offload: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ForwardWindowOutput {
    pub token_ids: Vec<u32>,
    pub logits: Option<Vec<f32>>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[derive(Clone, Debug)]
pub struct PrefillOutput {
    pub next_token_id: u32,
    pub logits: Option<Vec<f32>>,
    pub prompt_tokens: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub eff_gb_s: f64,
}

pub(crate) enum AttentionKvMode<'a> {
    Single {
        kv: &'a KvCache,
        start_pos: usize,
        indirect_pos: bool,
    },
    SingleSlot {
        kv: &'a BatchedKvCache,
        slot: usize,
        start_pos: usize,
    },
    Batched {
        kv: &'a BatchedKvCache,
        swa_slot_base: &'a MetalBuffer,
        full_slot_base: &'a MetalBuffer,
        seq_pos: &'a MetalBuffer,
        active_positions: &'a [usize],
    },
}

pub(crate) enum KvTargetMut<'a> {
    Single(&'a mut KvCache),
    Slot {
        kv: &'a mut BatchedKvCache,
        slot: usize,
    },
}

impl KvTargetMut<'_> {
    fn ensure_capacity(&mut self, needed: usize) -> Result<()> {
        match self {
            Self::Single(kv) => kv.ensure_capacity(needed),
            Self::Slot { kv, .. } => kv.ensure_slot_capacity(needed),
        }
    }

    fn set_len(&mut self, new_len: usize) {
        match self {
            Self::Single(kv) => kv.set_len(new_len),
            Self::Slot { kv, slot } => kv.set_slot_len(*slot, new_len),
        }
    }

    fn as_attention_mode(&self, start_pos: usize, indirect_pos: bool) -> AttentionKvMode<'_> {
        match self {
            Self::Single(kv) => AttentionKvMode::Single {
                kv,
                start_pos,
                indirect_pos,
            },
            Self::Slot { kv, slot } => AttentionKvMode::SingleSlot {
                kv,
                slot: *slot,
                start_pos,
            },
        }
    }
}

pub(crate) struct ScratchBuffers {
    pub(crate) token_ids: Arc<MetalBuffer>,
    pub(crate) inp_l: Arc<MetalBuffer>,
    pub(crate) norm: Arc<MetalBuffer>,
    pub(crate) q: Arc<MetalBuffer>,
    pub(crate) k: Arc<MetalBuffer>,
    pub(crate) v: Arc<MetalBuffer>,
    pub(crate) attn_res: Arc<MetalBuffer>,
    pub(crate) tmp_o: Arc<MetalBuffer>,
    pub(crate) attn_out: Arc<MetalBuffer>,
    pub(crate) mlp_inter: Arc<MetalBuffer>,
    pub(crate) tmp_mlp: Arc<MetalBuffer>,
    pub(crate) h_mlp: Arc<MetalBuffer>,
    pub(crate) x_moe: Arc<MetalBuffer>,
    pub(crate) moe_plan: Option<Arc<MetalBuffer>>,
    pub(crate) moe_prefill_plan: Option<Arc<MetalBuffer>>,
    pub(crate) moe_topk_experts: Option<Arc<MetalBuffer>>,
    pub(crate) moe_topk_weights: Option<Arc<MetalBuffer>>,
    pub(crate) moe_inter: Option<Arc<MetalBuffer>>,
    pub(crate) moe_partial: Option<Arc<MetalBuffer>>,
    pub(crate) partial_o: Arc<MetalBuffer>,
    pub(crate) partial_ml: Arc<MetalBuffer>,
    pub(crate) h_final: Arc<MetalBuffer>,
    pub(crate) h_nextn: Arc<MetalBuffer>,
    pub(crate) argmax_partial_vals: Arc<MetalBuffer>,
    pub(crate) argmax_partial_idxs: Arc<MetalBuffer>,
    pub(crate) out_tokens: Arc<MetalBuffer>,
    pub(crate) step_pos_buf: Arc<MetalBuffer>,
    pub(crate) next_tok_buf: Arc<MetalBuffer>,
    pub(crate) chain_history: Arc<MetalBuffer>,
    pub(crate) logits: Option<Arc<MetalBuffer>>,
    pub(crate) residency: ResidencySet,
    pub(crate) max_decode_batch: usize,
}

impl ScratchBuffers {
    pub(crate) fn new(
        device: &MetalDevice,
        config: &GemmaConfig,
        max_batch: usize,
        max_decode_batch: usize,
    ) -> Result<Self> {
        let d = config.hidden_size;
        let ff = config.feed_forward_length;
        let n_heads = config.n_heads;
        let max_hd = config.head_dim_swa.max(config.head_dim_full);
        let max_q_dim = n_heads * max_hd;
        let max_kv_dim = config
            .layers
            .iter()
            .map(|l| l.n_kv_heads * l.head_dim)
            .max()
            .unwrap_or(max_hd);
        let vocab = config.vocab_size;
        let max_verify = max_decode_batch
            .max(MOE_MAX_VERIFY_TOKENS)
            .min(max_batch.max(max_decode_batch).max(1));

        let token_ids = device.alloc_shared_zeroed(max_batch * 4, Some("sc_tok_ids"))?;
        let inp_l = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_inp_l"))?;
        let norm = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_norm"))?;
        let q = device.alloc_shared_zeroed(max_batch * max_q_dim * 4, Some("sc_q"))?;
        let k = device.alloc_shared_zeroed(max_batch * max_kv_dim * 4, Some("sc_k"))?;
        let v = device.alloc_shared_zeroed(max_batch * max_kv_dim * 4, Some("sc_v"))?;
        let attn_res = device.alloc_shared_zeroed(max_batch * max_q_dim * 4, Some("sc_attn_res"))?;
        let tmp_o = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_tmp_o"))?;
        let attn_out = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_attn_out"))?;
        let mlp_inter = device.alloc_shared_zeroed(max_batch * ff * 4, Some("sc_mlp_inter"))?;
        let tmp_mlp = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_tmp_mlp"))?;
        let h_mlp = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_h_mlp"))?;
        let x_moe = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_x_moe"))?;

        let (
            moe_plan,
            moe_prefill_plan,
            moe_topk_experts,
            moe_topk_weights,
            moe_inter,
            moe_partial,
        ) = if config.is_moe() {
            let top_k = config.n_experts_used;
            let moe_ff = config.expert_feed_forward_length;
            let max_pairs = (max_batch * top_k).min(MOE_PREFILL_MAX_PAIRS);
            (
                Some(device.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), Some("sc_moe_plan"))?),
                Some(device.alloc_shared_zeroed(
                    std::mem::size_of::<MoePrefillPlan>(),
                    Some("sc_moe_pplan"),
                )?),
                Some(device.alloc_shared_zeroed(max_pairs * 4, Some("sc_moe_topke"))?),
                Some(device.alloc_shared_zeroed(max_pairs * 4, Some("sc_moe_topkw"))?),
                Some(device.alloc_shared_zeroed(max_pairs * moe_ff * 4, Some("sc_moe_inter"))?),
                Some(device.alloc_shared_zeroed(max_pairs * d * 4, Some("sc_moe_partial"))?),
            )
        } else {
            (None, None, None, None, None, None)
        };

        let partial_o = device.alloc_shared_zeroed(
            max_verify * n_heads * MAX_ATTN_SPLITS * max_hd * 4,
            Some("sc_part_o"),
        )?;
        let partial_ml = device.alloc_shared_zeroed(
            max_verify * n_heads * MAX_ATTN_SPLITS * 2 * 4,
            Some("sc_part_ml"),
        )?;
        let h_final = device.alloc_shared_zeroed(max_verify * d * 4, Some("sc_h_final"))?;
        let h_nextn = device.alloc_shared_zeroed(d * 4, Some("sc_h_nextn"))?;

        let n_groups = (vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
        let max_argmax_groups = n_groups.max(vocab.div_ceil(1024));
        let argmax_partial_vals =
            device.alloc_shared_zeroed(max_verify * max_argmax_groups * 4, Some("sc_am_vals"))?;
        let argmax_partial_idxs =
            device.alloc_shared_zeroed(max_verify * max_argmax_groups * 4, Some("sc_am_idxs"))?;
        let out_tokens = device.alloc_shared_zeroed(max_verify * 4, Some("sc_out_toks"))?;
        let step_pos_buf = device.alloc_shared_zeroed(4, Some("sc_step_pos"))?;
        let next_tok_buf = device.alloc_shared_zeroed(4, Some("sc_next_tok"))?;
        let chain_history = device.alloc_shared_zeroed(MAX_CHAIN_HISTORY * 4, Some("sc_chain_hist"))?;

        let residency = device.new_residency_set(36, Some("loopy_scratch_residency"))?;
        residency.add_buffers([
            &*token_ids,
            &*inp_l,
            &*norm,
            &*q,
            &*k,
            &*v,
            &*attn_res,
            &*tmp_o,
            &*attn_out,
            &*mlp_inter,
            &*tmp_mlp,
            &*h_mlp,
            &*x_moe,
            &*partial_o,
            &*partial_ml,
            &*h_final,
            &*h_nextn,
            &*argmax_partial_vals,
            &*argmax_partial_idxs,
            &*out_tokens,
            &*step_pos_buf,
            &*next_tok_buf,
            &*chain_history,
        ]);
        for opt in [
            &moe_plan,
            &moe_prefill_plan,
            &moe_topk_experts,
            &moe_topk_weights,
            &moe_inter,
            &moe_partial,
        ]
        .into_iter()
        .flatten()
        {
            residency.add_buffer(opt);
        }
        residency.commit_and_pin();
        device.attach_residency_set(&residency);

        Ok(Self {
            token_ids,
            inp_l,
            norm,
            q,
            k,
            v,
            attn_res,
            tmp_o,
            attn_out,
            mlp_inter,
            tmp_mlp,
            h_mlp,
            x_moe,
            moe_plan,
            moe_prefill_plan,
            moe_topk_experts,
            moe_topk_weights,
            moe_inter,
            moe_partial,
            partial_o,
            partial_ml,
            h_final,
            h_nextn,
            argmax_partial_vals,
            argmax_partial_idxs,
            out_tokens,
            step_pos_buf,
            next_tok_buf,
            chain_history,
            logits: None,
            residency,
            max_decode_batch: max_verify,
        })
    }

    pub(crate) fn ensure_logits(
        &mut self,
        device: &MetalDevice,
        vocab_size: usize,
        n_tok: usize,
    ) -> Result<&Arc<MetalBuffer>> {
        let needed = n_tok * vocab_size * 4;
        let recreate = self
            .logits
            .as_ref()
            .is_none_or(|b| b.len() < needed);
        if recreate {
            let alloc_tok = n_tok.max(self.max_decode_batch);
            let buf = device.alloc_shared_zeroed(alloc_tok * vocab_size * 4, Some("sc_logits"))?;
            self.residency.add_buffer(&buf);
            self.residency.commit_and_pin();
            self.logits = Some(buf);
        }
        Ok(self.logits.as_ref().unwrap())
    }
}

pub struct Gemma4Engine {
    device: MetalDevice,
    cache: Arc<PipelineCache>,
    kernels: LoopyKernels,
    weights: ModelWeights,
    kv: KvCache,
    scratch: ScratchBuffers,
    config: EngineConfig,
    profile: EngineProfile,
    cached_tokens: Vec<u32>,
}

impl Drop for Gemma4Engine {
    fn drop(&mut self) {
        self.scratch.residency.end_residency();
        self.device.detach_residency_set(&self.scratch.residency);
    }
}

impl Gemma4Engine {
    pub fn from_weights(weights: ModelWeights, config: EngineConfig) -> Result<Self> {
        let gcfg = weights.config();
        if gcfg.variant == GemmaVariant::Gemma4EdgePle && weights.ple_global.is_some() {
            return Err(EngineError::Unsupported(
                "Gemma4EdgePle per-layer embedding execution is not yet implemented in Gemma4Engine"
                    .into(),
            ));
        }
        if gcfg.is_moe() && gcfg.n_experts > MOE_MAX_EXPERTS {
            return Err(EngineError::InvalidConfig(format!(
                "n_experts={} exceeds Metal limit {MOE_MAX_EXPERTS}",
                gcfg.n_experts
            )));
        }
        let max_hd = gcfg.head_dim_swa.max(gcfg.head_dim_full);
        if max_hd < 32 || !max_hd.is_multiple_of(32) || max_hd > 512 {
            return Err(EngineError::InvalidConfig(format!(
                "unsupported head_dim={max_hd} (expected multiple of 32 in 32..=512)"
            )));
        }

        let device = weights.device().clone();
        let cache = Arc::new(PipelineCache::new(device.clone()));
        if config.precompile_shaders {
            cache.precompile_all()?;
            warm_model_pipelines(&cache, &weights, config.fp16_acc)?;
        }
        let kernels = LoopyKernels::new(Arc::clone(&cache), config.fp16_acc);

        let top_k = gcfg.n_experts_used.max(1);
        let max_moe_batch = if gcfg.is_moe() {
            MOE_PREFILL_MAX_PAIRS / top_k
        } else {
            config.max_batch_tokens
        };
        let max_batch = config
            .max_batch_tokens
            .clamp(MOE_MAX_VERIFY_TOKENS, 512)
            .min(max_moe_batch.max(MOE_MAX_VERIFY_TOKENS));
        let swa_slack = config.swa_slack.max(max_batch);

        let kv = KvCache::new(device.clone(), gcfg, config.initial_full_kv_capacity, swa_slack)?;
        let scratch = ScratchBuffers::new(&device, gcfg, max_batch, MOE_MAX_VERIFY_TOKENS)?;
        let profile = EngineProfile::new(config.profile);

        Ok(Self {
            device,
            cache,
            kernels,
            weights,
            kv,
            scratch,
            config: EngineConfig {
                max_batch_tokens: max_batch,
                swa_slack,
                ..config
            },
            profile,
            cached_tokens: Vec::new(),
        })
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn pipeline_cache(&self) -> &Arc<PipelineCache> {
        &self.cache
    }

    pub fn kernels(&self) -> &LoopyKernels {
        &self.kernels
    }

    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    pub fn model_config(&self) -> &GemmaConfig {
        self.weights.config()
    }

    pub fn engine_config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn kv_cache(&self) -> &KvCache {
        &self.kv
    }

    pub fn kv_cache_mut(&mut self) -> &mut KvCache {
        &mut self.kv
    }

    pub fn kv_len(&self) -> usize {
        self.kv.len()
    }

    pub fn cached_tokens(&self) -> &[u32] {
        &self.cached_tokens
    }

    pub fn push_committed_token(&mut self, token: u32) {
        self.cached_tokens.push(token);
    }

    pub fn set_cached_tokens(&mut self, tokens: Vec<u32>) {
        self.cached_tokens = tokens;
    }

    pub fn reset(&mut self) {
        self.kv.clear();
        self.cached_tokens.clear();
    }

    pub fn truncate_to(&mut self, pos: usize) {
        self.kv.truncate_to(pos);
        if pos < self.cached_tokens.len() {
            self.cached_tokens.truncate(pos);
        }
    }

    pub fn profile(&self) -> &EngineProfile {
        &self.profile
    }

    pub fn profile_mut(&mut self) -> &mut EngineProfile {
        &mut self.profile
    }

    pub fn clear_profile(&mut self) {
        self.profile.clear();
    }

    pub fn set_profiling(&mut self, enabled: bool) {
        self.config.profile = enabled;
        self.profile.enabled = enabled;
    }

    pub fn draft_mtp(
        &mut self,
        assistant: &mut crate::assistant::Gemma4Assistant,
        cur_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>> {
        let h_view = self.scratch.h_nextn.full_view();
        assistant.draft_k(
            &self.weights,
            &self.kv,
            &h_view,
            cur_tok,
            start_pos,
            k,
            Some(&mut self.profile),
        )
    }

    pub fn draft_mtp_with_conf(
        &mut self,
        assistant: &mut crate::assistant::Gemma4Assistant,
        cur_tok: u32,
        start_pos: usize,
        max_k: usize,
        draft_conf: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let h_view = self.scratch.h_nextn.full_view();
        assistant.draft_k_with_conf(
            &self.weights,
            &self.kv,
            &h_view,
            cur_tok,
            start_pos,
            max_k,
            draft_conf,
            Some(&mut self.profile),
        )
    }

    pub fn supports_indirect_decode(&self) -> bool {
        !self.profile.enabled
            && !self
                .weights
                .config()
                .layers
                .iter()
                .any(|l| l.kv_source_layer.is_some())
    }

    /// Runs `n_steps` sequential greedy decode steps pipelined asynchronously on the GPU
    /// via `commit_async()` and GPU-indirect token/position state, avoiding mid-chain host stalls.
    pub fn forward_chain_greedy(
        &mut self,
        first_tok: u32,
        start_pos: usize,
        n_steps: usize,
    ) -> Result<ForwardWindowOutput> {
        if n_steps == 0 || n_steps > MAX_CHAIN_HISTORY {
            return Err(EngineError::InvalidArgument(format!(
                "forward_chain_greedy requires 1..={MAX_CHAIN_HISTORY} steps, got {n_steps}"
            )));
        }
        if !self.supports_indirect_decode() {
            return Err(EngineError::InvalidArgument(
                "forward_chain_greedy requires non-shared-KV layers and disabled per-stage profiling"
                    .to_string(),
            ));
        }

        self.kv.ensure_capacity(start_pos + n_steps)?;
        self.scratch.next_tok_buf.write_slice(0, &[first_tok]);
        self.scratch.step_pos_buf.write_slice(0, &[start_pos as u32]);

        let gcfg = self.weights.config();
        let d = gcfg.hidden_size;
        let eps = gcfg.rms_norm_eps;
        let vocab = gcfg.vocab_size;
        let h_final_view = self.scratch.h_final.view(0, d * 4);
        let inp_view = self.scratch.inp_l.view(0, d * 4);
        let lm_w = self.weights.lm_head();

        let mut pendings = Vec::with_capacity(n_steps);
        let mut stage_bytes = BTreeMap::new();
        let mut total_bytes = 0u64;
        let wall_t0 = std::time::Instant::now();

        for _step in 0..n_steps {
            let mut cmd = CommandBatch::begin_concurrent(
                &self.device,
                Some(self.weights.residency_set()),
                Some("loopy_chain_step"),
            )?;

            let fused_final_norm = encode_embed_and_layers(
                &self.kernels,
                &self.weights,
                &self.scratch,
                AttentionKvMode::Single {
                    kv: &self.kv,
                    start_pos: start_pos + _step,
                    indirect_pos: true,
                },
                &mut cmd,
                1,
                false,
                Some(&h_final_view),
                &mut stage_bytes,
                &mut total_bytes,
            )?;

            if !fused_final_norm {
                self.kernels.rmsnorm_simple(
                    &cmd,
                    &inp_view,
                    Some(&self.weights.output_norm),
                    &h_final_view,
                    d as u32,
                    1,
                    eps,
                )?;
                cmd.memory_barrier_buffers();
            }

            total_bytes = total_bytes.saturating_add(lm_w.byte_size as u64);
            if let Some(pk6) = self.weights.packed_lm_head_view() {
                self.kernels.lm_head_argmax_packed_q6_k_append(
                    &cmd,
                    pk6,
                    &h_final_view,
                    &self.scratch.argmax_partial_vals,
                    &self.scratch.argmax_partial_idxs,
                    &self.scratch.chain_history,
                    &self.scratch.next_tok_buf,
                    &self.scratch.step_pos_buf,
                    1,
                    start_pos as u32,
                    true,
                )?;
            } else {
                self.kernels.lm_head_argmax_append(
                    &cmd,
                    lm_w.qtype,
                    &lm_w.view,
                    &h_final_view,
                    &self.scratch.argmax_partial_vals,
                    &self.scratch.argmax_partial_idxs,
                    &self.scratch.chain_history,
                    &self.scratch.next_tok_buf,
                    &self.scratch.step_pos_buf,
                    vocab as u32,
                    d as u32,
                    1,
                    start_pos as u32,
                    true,
                )?;
            }

            pendings.push(cmd.commit_async()?);
        }

        let mut gpu_ms = 0.0f64;
        for pending in pendings {
            let (timing, _) = pending.wait()?;
            gpu_ms += timing.gpu_ms;
        }
        let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;

        self.kv.set_len(start_pos + n_steps);
        self.select_h_nextn_from_window(0)?;
        self.profile
            .record_async_steps(gpu_ms, wall_ms, total_bytes, n_steps);

        let token_ids = self.scratch.chain_history.read_vec::<u32>(n_steps);
        Ok(ForwardWindowOutput {
            token_ids,
            logits: None,
            gpu_ms,
            wall_ms,
        })
    }

    pub fn h_nextn_view(&self) -> BufferView {
        self.scratch.h_nextn.full_view()
    }

    pub fn h_final_view(&self) -> BufferView {
        self.scratch.h_final.full_view()
    }

    pub fn read_h_nextn(&self) -> Vec<f32> {
        let d = self.weights.config().hidden_size;
        self.scratch.h_nextn.read_vec::<f32>(d)
    }

    /// Selects `h_final[token_idx]` from the most recent `forward_window` output into `h_nextn`.
    /// Both buffers are `StorageModeShared` and GPU is idle after `commit_and_wait`, so this is
    /// an instant unified-memory copy with zero command-buffer overhead.
    pub fn select_h_nextn_from_window(&self, token_idx: usize) -> Result<()> {
        copy_h_nextn_from_window(&self.weights, &self.scratch, token_idx)
    }

    /// Single-Command-Buffer Decode & Verify Step (`1 <= tokens.len() <= 8`).
    /// Encodes all transformer layers + `output_norm` + LM head + GPU argmax into ONE
    /// `MTLCommandBuffer` with ZERO mid-step CPU synchronization (unless profiling stage splits
    /// are explicitly enabled).
    pub fn forward_window(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        sampling_mode: SamplingMode,
    ) -> Result<ForwardWindowOutput> {
        if start_pos > self.kv.len() {
            return Err(EngineError::InvalidArgument(format!(
                "start_pos={start_pos} exceeds kv_len={}",
                self.kv.len()
            )));
        }
        if start_pos < self.kv.len() {
            self.kv.truncate_to(start_pos);
        }
        run_forward_window(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Single(&mut self.kv),
            tokens,
            start_pos,
            sampling_mode,
        )
    }

    /// Chunked Batched Prefill using `prefill.metal` tiled GEMM + grouped MoE prefill +
    /// FlashAttention prefill (chunk 256-512).
    pub fn prefill(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.prefill_at(tokens, self.kv.len(), chunk_size, sampling_mode)
    }

    /// Prefills `tokens` starting at `start_pos` (truncating KV if `start_pos < kv_len`).
    pub fn prefill_at(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        if start_pos > self.kv.len() {
            return Err(EngineError::InvalidArgument(format!(
                "prefill start_pos={start_pos} exceeds kv_len={}",
                self.kv.len()
            )));
        }
        if start_pos < self.kv.len() {
            self.kv.truncate_to(start_pos);
        }
        run_prefill(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Single(&mut self.kv),
            self.config.max_batch_tokens,
            tokens,
            start_pos,
            chunk_size,
            sampling_mode,
        )
    }

    /// Prefix-cached prefill for multi-turn chat and HTTP API servers.
    /// Reuses existing KV entries matching the longest common prefix of `full_prompt`
    /// and returns `(PrefillOutput, reused_prefix_tokens)`.
    pub fn prefill_with_prefix_cache(
        &mut self,
        full_prompt: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<(PrefillOutput, usize)> {
        if full_prompt.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        let max_match = self.cached_tokens.len().min(self.kv.len()).min(full_prompt.len());
        let mut lcp = 0usize;
        while lcp < max_match && self.cached_tokens[lcp] == full_prompt[lcp] {
            lcp += 1;
        }
        // Always evaluate at least the final token so next_token_id / logits / h_nextn are fresh.
        if lcp == full_prompt.len() && lcp > 0 {
            lcp -= 1;
        }
        // If SWA ring slots wrapped, entries before (kv_len - swa_slack) may have been overwritten;
        // rolling back further than swa_slack would leave stale wrapped entries inside [lcp - W .. lcp).
        if self.kv.swa_capacity() > 0
            && self.kv.len() > self.kv.swa_capacity()
            && lcp < self.kv.len().saturating_sub(self.config.swa_slack)
        {
            lcp = 0;
        }
        self.truncate_to(lcp);
        let out = self.prefill_at(&full_prompt[lcp..], lcp, chunk_size, sampling_mode)?;
        self.cached_tokens = full_prompt.to_vec();
        Ok((out, lcp))
    }

    pub fn estimate_step_bytes(&self, n_tok: usize, start_pos: usize, include_lm_head: bool) -> u64 {
        estimate_model_step_bytes(&self.weights, n_tok, start_pos, include_lm_head)
    }
}

pub(crate) fn copy_h_nextn_from_window(
    weights: &ModelWeights,
    scratch: &ScratchBuffers,
    token_idx: usize,
) -> Result<()> {
    let d = weights.config().hidden_size;
    let needed_bytes = (token_idx + 1) * d * 4;
    if needed_bytes > scratch.h_final.len() {
        return Err(EngineError::InvalidArgument(format!(
            "h_final index {token_idx} out of bounds"
        )));
    }
    unsafe {
        let src = scratch.h_final.contents_ptr().add(token_idx * d * 4);
        let dst = scratch.h_nextn.contents_ptr();
        std::ptr::copy_nonoverlapping(src, dst, d * 4);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_greedy(
    _device: &MetalDevice,
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    cmd: &CommandBatch<'_>,
    h_final_view: &BufferView,
    n_tok: usize,
) -> Result<u64> {
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let vocab = gcfg.vocab_size;
    let lm_w = weights.lm_head();
    if n_tok <= 16 {
        if let Some(pk6) = weights.packed_lm_head_view() {
            kernels.lm_head_argmax_packed_q6_k(
                cmd,
                pk6,
                h_final_view,
                &scratch.argmax_partial_vals,
                &scratch.argmax_partial_idxs,
                &scratch.out_tokens,
                n_tok as u32,
            )?;
            return Ok(lm_w.byte_size as u64);
        }
    }
    if n_tok <= MOE_MAX_VERIFY_TOKENS {
        kernels.lm_head_argmax(
            cmd,
            lm_w.qtype,
            &lm_w.view,
            h_final_view,
            &scratch.argmax_partial_vals,
            &scratch.argmax_partial_idxs,
            &scratch.out_tokens,
            vocab as u32,
            d as u32,
            n_tok as u32,
        )?;
    } else {
        for chunk_start in (0..n_tok).step_by(MOE_MAX_VERIFY_TOKENS) {
            if chunk_start > 0 {
                cmd.memory_barrier_buffers();
            }
            let chunk_len = (n_tok - chunk_start).min(MOE_MAX_VERIFY_TOKENS);
            let h_slice = h_final_view.slice(chunk_start * d * 4, chunk_len * d * 4);
            let out_slice = scratch.out_tokens.view(chunk_start * 4, chunk_len * 4);
            kernels.lm_head_argmax_view(
                cmd,
                lm_w.qtype,
                &lm_w.view,
                &h_slice,
                &scratch.argmax_partial_vals,
                &scratch.argmax_partial_idxs,
                &out_slice,
                vocab as u32,
                d as u32,
                chunk_len as u32,
            )?;
        }
    }
    Ok(lm_w.byte_size as u64)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_forward_window(
    device: &MetalDevice,
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    profile: &mut EngineProfile,
    kv_target: &mut KvTargetMut<'_>,
    tokens: &[u32],
    start_pos: usize,
    sampling_mode: SamplingMode,
) -> Result<ForwardWindowOutput> {
    let n_tok = tokens.len();
    if n_tok == 0 || n_tok > MOE_MAX_VERIFY_TOKENS {
        return Err(EngineError::InvalidArgument(format!(
            "forward_window requires 1..={MOE_MAX_VERIFY_TOKENS} tokens, got {n_tok}"
        )));
    }
    let vocab = weights.config().vocab_size;
    for &tok in tokens {
        if (tok as usize) >= vocab {
            return Err(EngineError::InvalidArgument(format!(
                "token id {tok} out of vocab range ({vocab})"
            )));
        }
    }

    kv_target.ensure_capacity(start_pos + n_tok)?;
    scratch.token_ids.write_slice(0, tokens);
    if sampling_mode == SamplingMode::Logits {
        scratch.ensure_logits(device, vocab, n_tok)?;
    }

    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let eps = gcfg.rms_norm_eps;
    let profiling = profile.enabled;
    let mut stage_bytes = BTreeMap::new();
    let mut total_bytes = 0u64;

    let mut cmd = if profiling {
        CommandBatch::begin_profiled(
            device,
            Some(weights.residency_set()),
            Some("loopy_forward_window"),
        )?
    } else {
        CommandBatch::begin_concurrent(
            device,
            Some(weights.residency_set()),
            Some("loopy_forward_window"),
        )?
    };

    let h_final_view = scratch.h_final.view(0, n_tok * d * 4);
    let fuse_final = (!profiling).then_some(&h_final_view);
    let fused_final_norm = {
        let kv_mode = kv_target.as_attention_mode(start_pos, false);
        encode_embed_and_layers(
            kernels,
            weights,
            scratch,
            kv_mode,
            &mut cmd,
            n_tok,
            profiling,
            fuse_final,
            &mut stage_bytes,
            &mut total_bytes,
        )?
    };

    let inp_view = scratch.inp_l.view(0, n_tok * d * 4);
    if !fused_final_norm {
        kernels.rmsnorm_simple(
            &cmd,
            &inp_view,
            Some(&weights.output_norm),
            &h_final_view,
            d as u32,
            n_tok as u32,
            eps,
        )?;
        cmd.memory_barrier_buffers();
    }

    let lm_w = weights.lm_head();
    let lm_bytes = lm_w.byte_size as u64;
    add_stage_bytes(&mut stage_bytes, &mut total_bytes, "LM Head", lm_bytes, profiling);

    match sampling_mode {
        SamplingMode::Greedy => {
            encode_lm_head_greedy(device, kernels, weights, scratch, &cmd, &h_final_view, n_tok)?;
        }
        SamplingMode::Logits => {
            let softcap = gcfg.final_logit_softcap.unwrap_or(0.0);
            let logits_buf = scratch.logits.as_ref().expect("logits buffer allocated");
            kernels.lm_head_logits(
                &cmd,
                lm_w.qtype,
                softcap > 0.0,
                &lm_w.view,
                &h_final_view,
                logits_buf,
                vocab as u32,
                d as u32,
                n_tok as u32,
                softcap,
            )?;
            cmd.memory_barrier_buffers();
            kernels.logits_argmax(
                &cmd,
                logits_buf,
                &scratch.argmax_partial_vals,
                &scratch.argmax_partial_idxs,
                &scratch.out_tokens,
                vocab as u32,
                n_tok as u32,
            )?;
        }
    }
    if profiling {
        cmd.end_stage("LM Head")?;
    }

    let (timing, report) = cmd.commit_and_wait()?;
    kv_target.set_len(start_pos + n_tok);

    copy_h_nextn_from_window(weights, scratch, n_tok - 1)?;
    profile.record_batch(timing, &report, &stage_bytes, total_bytes, n_tok);

    let token_ids = scratch.out_tokens.read_vec::<u32>(n_tok);
    let logits = if sampling_mode == SamplingMode::Logits {
        Some(
            scratch
                .logits
                .as_ref()
                .unwrap()
                .read_vec::<f32>(n_tok * vocab),
        )
    } else {
        None
    };

    let (gpu_ms, wall_ms) = if profiling && !report.stages.is_empty() {
        (
            report.stages.values().map(|s| s.gpu_ms).sum(),
            report.stages.values().map(|s| s.wall_ms).sum(),
        )
    } else {
        (timing.gpu_ms, timing.wall_ms)
    };

    Ok(ForwardWindowOutput {
        token_ids,
        logits,
        gpu_ms,
        wall_ms,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_prefill(
    device: &MetalDevice,
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    profile: &mut EngineProfile,
    kv_target: &mut KvTargetMut<'_>,
    max_batch_tokens: usize,
    tokens: &[u32],
    start_pos: usize,
    chunk_size: usize,
    sampling_mode: SamplingMode,
) -> Result<PrefillOutput> {
    if tokens.is_empty() {
        return Err(EngineError::InvalidArgument("prefill tokens cannot be empty".into()));
    }
    let vocab = weights.config().vocab_size;
    for &tok in tokens {
        if (tok as usize) >= vocab {
            return Err(EngineError::InvalidArgument(format!(
                "token id {tok} out of vocab range ({vocab})"
            )));
        }
    }

    let eff_chunk = chunk_size.clamp(1, max_batch_tokens);
    kv_target.ensure_capacity(start_pos + tokens.len())?;

    let mut total_gpu_ms = 0.0f64;
    let mut total_wall_ms = 0.0f64;
    let mut total_bytes_all = 0u64;
    let mut next_token_id = 0u32;
    let mut last_logits = None;

    let chunks: Vec<&[u32]> = tokens.chunks(eff_chunk).collect();
    let mut cur_pos = start_pos;

    for (ci, chunk) in chunks.iter().enumerate() {
        let is_last = ci + 1 == chunks.len();
        let n_tok = chunk.len();

        if is_last && n_tok <= MOE_MAX_VERIFY_TOKENS {
            let out = run_forward_window(
                device,
                kernels,
                weights,
                scratch,
                profile,
                kv_target,
                chunk,
                cur_pos,
                sampling_mode,
            )?;
            total_gpu_ms += out.gpu_ms;
            total_wall_ms += out.wall_ms;
            total_bytes_all += estimate_model_step_bytes(weights, n_tok, cur_pos, true);
            next_token_id = *out.token_ids.last().unwrap();
            last_logits = out.logits.map(|mut l| {
                let tail_start = (n_tok - 1) * vocab;
                l.split_off(tail_start)
            });
            cur_pos += n_tok;
            continue;
        }

        scratch.token_ids.write_slice(0, chunk);
        if is_last && sampling_mode == SamplingMode::Logits {
            scratch.ensure_logits(device, vocab, 1)?;
        }

        let gcfg = weights.config();
        let d = gcfg.hidden_size;
        let eps = gcfg.rms_norm_eps;
        let profiling = profile.enabled;
        let mut stage_bytes = BTreeMap::new();
        let mut chunk_bytes = 0u64;

        let mut cmd = if profiling {
            CommandBatch::begin_profiled(
                device,
                Some(weights.residency_set()),
                Some("loopy_prefill_chunk"),
            )?
        } else {
            CommandBatch::begin_concurrent(
                device,
                Some(weights.residency_set()),
                Some("loopy_prefill_chunk"),
            )?
        };

        {
            let kv_mode = kv_target.as_attention_mode(cur_pos, false);
            let _ = encode_embed_and_layers(
                kernels,
                weights,
                scratch,
                kv_mode,
                &mut cmd,
                n_tok,
                profiling,
                None,
                &mut stage_bytes,
                &mut chunk_bytes,
            )?;
        }

        if is_last {
            let last_inp_view = scratch.inp_l.view((n_tok - 1) * d * 4, d * 4);
            let h_nextn_view = scratch.h_nextn.full_view();
            kernels.rmsnorm_simple(
                &cmd,
                &last_inp_view,
                Some(&weights.output_norm),
                &h_nextn_view,
                d as u32,
                1,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            let lm_w = weights.lm_head();
            add_stage_bytes(
                &mut stage_bytes,
                &mut chunk_bytes,
                "LM Head",
                lm_w.byte_size as u64,
                profiling,
            );
            match sampling_mode {
                SamplingMode::Greedy => {
                    encode_lm_head_greedy(device, kernels, weights, scratch, &cmd, &h_nextn_view, 1)?;
                }
                SamplingMode::Logits => {
                    let softcap = gcfg.final_logit_softcap.unwrap_or(0.0);
                    let logits_buf = scratch.logits.as_ref().unwrap();
                    kernels.lm_head_logits(
                        &cmd,
                        lm_w.qtype,
                        softcap > 0.0,
                        &lm_w.view,
                        &h_nextn_view,
                        logits_buf,
                        vocab as u32,
                        d as u32,
                        1,
                        softcap,
                    )?;
                    cmd.memory_barrier_buffers();
                    kernels.logits_argmax(
                        &cmd,
                        logits_buf,
                        &scratch.argmax_partial_vals,
                        &scratch.argmax_partial_idxs,
                        &scratch.out_tokens,
                        vocab as u32,
                        1,
                    )?;
                }
            }
            if profiling {
                cmd.end_stage("LM Head")?;
            }
        }

        let (timing, report) = cmd.commit_and_wait()?;
        kv_target.set_len(cur_pos + n_tok);
        profile.record_batch(timing, &report, &stage_bytes, chunk_bytes, n_tok);

        let (c_gpu, c_wall) = if profiling && !report.stages.is_empty() {
            (
                report.stages.values().map(|s| s.gpu_ms).sum::<f64>(),
                report.stages.values().map(|s| s.wall_ms).sum::<f64>(),
            )
        } else {
            (timing.gpu_ms, timing.wall_ms)
        };
        total_gpu_ms += c_gpu;
        total_wall_ms += c_wall;
        total_bytes_all += chunk_bytes;

        if is_last {
            next_token_id = scratch.out_tokens.read_vec::<u32>(1)[0];
            if sampling_mode == SamplingMode::Logits {
                last_logits = Some(scratch.logits.as_ref().unwrap().read_vec::<f32>(vocab));
            }
        }
        cur_pos += n_tok;
    }

    let eff_gb_s = if total_gpu_ms > 0.0 {
        (total_bytes_all as f64) / (total_gpu_ms * 1e-3) / 1e9
    } else {
        0.0
    };

    Ok(PrefillOutput {
        next_token_id,
        logits: last_logits,
        prompt_tokens: tokens.len(),
        gpu_ms: total_gpu_ms,
        wall_ms: total_wall_ms,
        eff_gb_s,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_embed_and_layers(
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &ScratchBuffers,
    kv_mode: AttentionKvMode<'_>,
    cmd: &mut CommandBatch<'_>,
    n_tok: usize,
    profiling: bool,
    fuse_final_output_norm: Option<&BufferView>,
    stage_bytes: &mut BTreeMap<String, u64>,
    total_bytes: &mut u64,
) -> Result<bool> {
    let indirect_pos = matches!(kv_mode, AttentionKvMode::Single { indirect_pos: true, .. });
    if indirect_pos && n_tok != 1 {
        return Err(EngineError::InvalidArgument(
            "indirect_pos encode requires n_tok == 1".to_string(),
        ));
    }
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let ff = gcfg.feed_forward_length;
    let eps = gcfg.rms_norm_eps;
    let n_tok_u32 = n_tok as u32;
    let d_u32 = d as u32;
    let ff_u32 = ff as u32;

    let inp_view = scratch.inp_l.view(0, n_tok * d * 4);
    let norm_view = scratch.norm.view(0, n_tok * d * 4);
    let tmp_o_view = scratch.tmp_o.view(0, n_tok * d * 4);
    let attn_out_view = scratch.attn_out.view(0, n_tok * d * 4);
    let mlp_inter_view = scratch.mlp_inter.view(0, n_tok * ff * 4);
    let tmp_mlp_view = scratch.tmp_mlp.view(0, n_tok * d * 4);
    let h_mlp_view = scratch.h_mlp.view(0, n_tok * d * 4);
    let x_moe_view = scratch.x_moe.view(0, n_tok * d * 4);

    let embed_scale = (d as f32).sqrt();
    if indirect_pos {
        kernels.embed_lookup_indirect(
            cmd,
            weights.token_embd.qtype,
            &weights.token_embd.view,
            &scratch.next_tok_buf,
            &scratch.step_pos_buf,
            &inp_view,
            d_u32,
            0,
            false,
            embed_scale,
        )?;
    } else {
        kernels.embed_lookup_scale(
            cmd,
            weights.token_embd.qtype,
            &weights.token_embd.view,
            &scratch.token_ids,
            &inp_view,
            d_u32,
            n_tok_u32,
            embed_scale,
        )?;
    }
    cmd.memory_barrier_buffers();
    let emb_row_bytes = weights.token_embd.qtype.row_bytes(d) as u64;
    add_stage_bytes(
        stage_bytes,
        total_bytes,
        "Embed",
        (n_tok as u64) * (emb_row_bytes + (d as u64) * 4),
        profiling,
    );
    if profiling {
        cmd.end_stage("Embed")?;
    }

    let mut next_norm_ready = false;
    let mut fused_final_norm = false;

    for layer_idx in 0..gcfg.n_layers {
        let lcfg = &gcfg.layers[layer_idx];
        let lw = &weights.layers[layer_idx];
        let hd = lcfg.head_dim;
        let vd = lcfg.value_dim;
        let q_dim = lcfg.n_heads * hd;
        let k_dim = lcfg.n_kv_heads * hd;
        let v_dim = lcfg.n_kv_heads * vd;

        let q_view = scratch.q.view(0, n_tok * q_dim * 4);
        let k_view = scratch.k.view(0, n_tok * k_dim * 4);
        let v_view = scratch.v.view(0, n_tok * v_dim * 4);
        let attn_res_view = scratch.attn_res.view(0, n_tok * q_dim * 4);

        if !next_norm_ready {
            kernels.rmsnorm_simple(
                cmd,
                &inp_view,
                Some(&lw.attn_norm),
                &norm_view,
                d_u32,
                n_tok_u32,
                eps,
            )?;
            cmd.memory_barrier_buffers();
        }
        next_norm_ready = false;

        let rope_freqs_opt = if lcfg.uses_rope_freqs {
            weights.rope_freqs.as_ref()
        } else {
            None
        };
        let has_rf = u32::from(rope_freqs_opt.is_some());

        let mut qkv_bytes = lw.attn_q.byte_size as u64;
        if lcfg.kv_source_layer.is_some() {
            encode_linear(
                kernels,
                cmd,
                &lw.attn_q,
                &norm_view,
                &q_view,
                q_dim as u32,
                d_u32,
                n_tok_u32,
            )?;
            cmd.memory_barrier_buffers();
            for t in 0..n_tok {
                let pos_t = match kv_mode {
                    AttentionKvMode::Single { start_pos, .. } => start_pos + t,
                    AttentionKvMode::SingleSlot { start_pos, .. } => start_pos + t,
                    AttentionKvMode::Batched { active_positions, .. } => active_positions[t],
                };
                let q_slice = q_view.slice(t * q_dim * 4, q_dim * 4);
                kernels.assistant_q_norm_rope(
                    cmd,
                    lcfg.is_swa,
                    &q_slice,
                    &lw.attn_q_norm,
                    rope_freqs_opt,
                    loopy_metal::AssistantQNormRopeParams {
                        n_q_heads: lcfg.n_heads as u32,
                        head_dim: hd as u32,
                        pos: pos_t as u32,
                        rope_n_dims: lcfg.rope_dim as u32,
                        has_rope_freqs: has_rf,
                        rope_theta: lcfg.rope_theta,
                        eps,
                        _pad: 0,
                    },
                )?;
            }
            cmd.memory_barrier_buffers();
        } else {
            let wk = lw.attn_k.as_ref().expect("attn_k present");
            qkv_bytes += wk.byte_size as u64;
            if let Some(wv) = &lw.attn_v {
                qkv_bytes += wv.byte_size as u64;
            }
            let packed_v_ok = lcfg.k_eq_v
                || lw
                    .attn_v
                    .as_ref()
                    .is_some_and(|wv| wv.packed_q4.is_some());
            let same_qtype = lw.attn_q.qtype == wk.qtype
                && lw.attn_v.as_ref().is_none_or(|wv| wv.qtype == lw.attn_q.qtype);

            if let (Some(pq), Some(pk)) = (&lw.attn_q.packed_q4, &wk.packed_q4) {
                if packed_v_ok {
                    kernels.quant_packed_qkv_q4_0(
                        cmd,
                        lcfg.k_eq_v,
                        &norm_view,
                        pq.as_view(),
                        pk.as_view(),
                        lw.attn_v
                            .as_ref()
                            .and_then(|w| w.packed_q4.as_ref().map(|p| p.as_view())),
                        &q_view,
                        &k_view,
                        &v_view,
                        n_tok_u32,
                    )?;
                } else {
                    encode_linear(kernels, cmd, &lw.attn_q, &norm_view, &q_view, q_dim as u32, d_u32, n_tok_u32)?;
                    encode_linear(kernels, cmd, wk, &norm_view, &k_view, k_dim as u32, d_u32, n_tok_u32)?;
                    if !lcfg.k_eq_v {
                        let wv = lw.attn_v.as_ref().expect("attn_v present when !k_eq_v");
                        encode_linear(kernels, cmd, wv, &norm_view, &v_view, v_dim as u32, d_u32, n_tok_u32)?;
                    }
                }
            } else if same_qtype && lw.attn_q.packed_q4.is_none() && wk.packed_q4.is_none() {
                kernels.qkv_proj_from_norm(
                    cmd,
                    lw.attn_q.qtype,
                    lcfg.k_eq_v,
                    &norm_view,
                    &lw.attn_q.view,
                    &wk.view,
                    lw.attn_v.as_ref().map(|w| &w.view),
                    &q_view,
                    &k_view,
                    &v_view,
                    d_u32,
                    q_dim as u32,
                    k_dim as u32,
                    v_dim as u32,
                    n_tok_u32,
                    eps,
                )?;
            } else {
                encode_linear(
                    kernels,
                    cmd,
                    &lw.attn_q,
                    &norm_view,
                    &q_view,
                    q_dim as u32,
                    d_u32,
                    n_tok_u32,
                )?;
                encode_linear(
                    kernels,
                    cmd,
                    wk,
                    &norm_view,
                    &k_view,
                    k_dim as u32,
                    d_u32,
                    n_tok_u32,
                )?;
                if !lcfg.k_eq_v {
                    let wv = lw.attn_v.as_ref().expect("attn_v present when !k_eq_v");
                    encode_linear(
                        kernels,
                        cmd,
                        wv,
                        &norm_view,
                        &v_view,
                        v_dim as u32,
                        d_u32,
                        n_tok_u32,
                    )?;
                }
            }
            cmd.memory_barrier_buffers();

            let kn_view = lw.attn_k_norm.as_ref().expect("attn_k_norm present");
            match kv_mode {
                AttentionKvMode::Single {
                    kv,
                    start_pos,
                    indirect_pos,
                } => {
                    let qkn_params = QkNormRopeParams {
                        n_tok: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        start_pos: start_pos as u32,
                        kv_capacity: kv.layer_capacity(layer_idx) as u32,
                        rope_n_dims: lcfg.rope_dim as u32,
                        has_rope_freqs: has_rf,
                        rope_theta: lcfg.rope_theta,
                        eps,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    if indirect_pos {
                        kernels.qk_v_norm_rope_kv_write_indirect_pos(
                            cmd,
                            lcfg.is_swa,
                            lcfg.k_eq_v,
                            &q_view,
                            &k_view,
                            &v_view,
                            &lw.attn_q_norm,
                            kn_view,
                            rope_freqs_opt,
                            kv.k_view(layer_idx),
                            kv.v_view(layer_idx),
                            &scratch.step_pos_buf,
                            qkn_params,
                        )?;
                    } else {
                        kernels.qk_v_norm_rope_kv_write(
                            cmd,
                            lcfg.is_swa,
                            lcfg.k_eq_v,
                            &q_view,
                            &k_view,
                            &v_view,
                            &lw.attn_q_norm,
                            kn_view,
                            rope_freqs_opt,
                            kv.k_view(layer_idx),
                            kv.v_view(layer_idx),
                            qkn_params,
                        )?;
                    }
                }
                AttentionKvMode::SingleSlot {
                    kv,
                    slot,
                    start_pos,
                } => {
                    let qkn_params = QkNormRopeParams {
                        n_tok: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        start_pos: start_pos as u32,
                        kv_capacity: kv.layer_slot_capacity(layer_idx) as u32,
                        rope_n_dims: lcfg.rope_dim as u32,
                        has_rope_freqs: has_rf,
                        rope_theta: lcfg.rope_theta,
                        eps,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    kernels.qk_v_norm_rope_kv_write(
                        cmd,
                        lcfg.is_swa,
                        lcfg.k_eq_v,
                        &q_view,
                        &k_view,
                        &v_view,
                        &lw.attn_q_norm,
                        kn_view,
                        rope_freqs_opt,
                        kv.slot_k_view(layer_idx, slot),
                        kv.slot_v_view(layer_idx, slot),
                        qkn_params,
                    )?;
                }
                AttentionKvMode::Batched {
                    kv,
                    swa_slot_base,
                    full_slot_base,
                    seq_pos,
                    ..
                } => {
                    let slot_base = if lcfg.is_swa {
                        swa_slot_base
                    } else {
                        full_slot_base
                    };
                    kernels.qk_v_norm_rope_kv_write_batched(
                        cmd,
                        lcfg.is_swa,
                        lcfg.k_eq_v,
                        &q_view,
                        &k_view,
                        &v_view,
                        &lw.attn_q_norm,
                        kn_view,
                        rope_freqs_opt,
                        kv.k_view(layer_idx),
                        kv.v_view(layer_idx),
                        slot_base,
                        seq_pos,
                        BatchedQkNormRopeParams {
                            batch_size: n_tok_u32,
                            n_q_heads: lcfg.n_heads as u32,
                            n_kv_heads: lcfg.n_kv_heads as u32,
                            head_dim: hd as u32,
                            kv_capacity: kv.layer_slot_capacity(layer_idx) as u32,
                            rope_n_dims: lcfg.rope_dim as u32,
                            has_rope_freqs: has_rf,
                            rope_theta: lcfg.rope_theta,
                            eps,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                    )?;
                }
            }
            cmd.memory_barrier_buffers();
        }
        add_stage_bytes(stage_bytes, total_bytes, "QKV", qkv_bytes, profiling);
        if profiling {
            cmd.end_stage("QKV")?;
        }

        // 2. Attention
        let (kv_src, max_k_pos, attn_seq_count) = match kv_mode {
            AttentionKvMode::Single { kv, start_pos, .. } => {
                (kv.resolve_layer(layer_idx), start_pos + n_tok - 1, 1usize)
            }
            AttentionKvMode::SingleSlot { kv, start_pos, .. } => {
                (kv.resolve_layer(layer_idx), start_pos + n_tok - 1, 1usize)
            }
            AttentionKvMode::Batched {
                kv,
                active_positions,
                ..
            } => (
                kv.resolve_layer(layer_idx),
                active_positions.iter().copied().max().unwrap_or(0),
                active_positions.len().max(1),
            ),
        };
        let k_len = if lcfg.is_swa && gcfg.sliding_window > 0 {
            (max_k_pos + 1).min(gcfg.sliding_window)
        } else {
            max_k_pos + 1
        };

        match kv_mode {
            AttentionKvMode::Single {
                kv,
                start_pos,
                indirect_pos,
            } => {
                let (_, attn_grid_heads) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, hd);
                let n_splits = if n_tok <= MOE_MAX_VERIFY_TOKENS {
                    choose_attn_splits(attn_grid_heads, n_tok, k_len, MAX_ATTN_SPLITS)
                } else {
                    1
                };
                let attn_params = AttnParams {
                    n_tok: n_tok_u32,
                    n_q_heads: lcfg.n_heads as u32,
                    n_kv_heads: lcfg.n_kv_heads as u32,
                    head_dim: hd as u32,
                    start_pos: start_pos as u32,
                    kv_capacity: kv.layer_capacity(kv_src) as u32,
                    window_size: gcfg.sliding_window as u32,
                    n_splits: n_splits as u32,
                    scale: gcfg.attn_scale,
                    kv_valid_len: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                if indirect_pos {
                    kernels.attn_decode_indirect_pos(
                        cmd,
                        lcfg.is_swa,
                        &q_view,
                        kv.k_view(kv_src),
                        kv.v_view(kv_src),
                        &attn_res_view,
                        &scratch.partial_o,
                        &scratch.partial_ml,
                        &scratch.step_pos_buf,
                        attn_params,
                    )?;
                } else {
                    kernels.attention_forward(
                        cmd,
                        lcfg.is_swa,
                        &q_view,
                        kv.k_view(kv_src),
                        kv.v_view(kv_src),
                        &attn_res_view,
                        &scratch.partial_o,
                        &scratch.partial_ml,
                        attn_params,
                    )?;
                }
            }
            AttentionKvMode::SingleSlot {
                kv,
                slot,
                start_pos,
            } => {
                let (_, attn_grid_heads) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, hd);
                let n_splits = if n_tok <= MOE_MAX_VERIFY_TOKENS {
                    choose_attn_splits(attn_grid_heads, n_tok, k_len, MAX_ATTN_SPLITS)
                } else {
                    1
                };
                kernels.attention_forward(
                    cmd,
                    lcfg.is_swa,
                    &q_view,
                    kv.slot_k_view(kv_src, slot),
                    kv.slot_v_view(kv_src, slot),
                    &attn_res_view,
                    &scratch.partial_o,
                    &scratch.partial_ml,
                    AttnParams {
                        n_tok: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        start_pos: start_pos as u32,
                        kv_capacity: kv.layer_slot_capacity(kv_src) as u32,
                        window_size: gcfg.sliding_window as u32,
                        n_splits: n_splits as u32,
                        scale: gcfg.attn_scale,
                        kv_valid_len: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                )?;
            }
            AttentionKvMode::Batched {
                kv,
                swa_slot_base,
                full_slot_base,
                seq_pos,
                active_positions,
            } => {
                let gqa_ratio = lcfg.n_heads / lcfg.n_kv_heads.max(1);
                let batch_grid_heads = if hd > 256
                    && hd <= 512
                    && hd.is_multiple_of(32)
                    && gqa_ratio.is_multiple_of(4)
                    && lcfg.n_heads.is_multiple_of(4)
                {
                    lcfg.n_heads / 4
                } else {
                    lcfg.n_kv_heads
                };
                let n_splits = choose_attn_splits(
                    batch_grid_heads,
                    active_positions.len(),
                    k_len,
                    MAX_ATTN_SPLITS,
                );
                let src_is_swa = gcfg.layers[kv_src].is_swa;
                let slot_base_src = if src_is_swa {
                    swa_slot_base
                } else {
                    full_slot_base
                };
                kernels.attn_decode_batched(
                    cmd,
                    lcfg.is_swa,
                    &q_view,
                    kv.k_view(kv_src),
                    kv.v_view(kv_src),
                    &attn_res_view,
                    &scratch.partial_o,
                    &scratch.partial_ml,
                    slot_base_src,
                    seq_pos,
                    BatchedAttnParams {
                        batch_size: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        kv_capacity: kv.layer_slot_capacity(kv_src) as u32,
                        window_size: gcfg.sliding_window as u32,
                        n_splits: n_splits as u32,
                        scale: gcfg.attn_scale,
                    },
                )?;
            }
        }
        cmd.memory_barrier_buffers();
        let attn_bytes = (attn_seq_count * k_len * lcfg.n_kv_heads * hd * 2 * 2) as u64;
        add_stage_bytes(stage_bytes, total_bytes, "Attention", attn_bytes, profiling);
        if profiling {
            cmd.end_stage("Attention")?;
        }

        if !(lw.ffn_gate.qtype == lw.ffn_up.qtype && (n_tok <= 2 || d.is_multiple_of(32))) {
            return Err(EngineError::Unsupported(format!(
                "mixed dense MLP quant types ({:?} vs {:?}) or unaligned hidden_size={d} for n_tok={n_tok}",
                lw.ffn_gate.qtype, lw.ffn_up.qtype
            )));
        }

        if !profiling && lw.moe.is_some() {
            let moe = lw.moe.as_ref().expect("moe checked");
            let pfn1 = lw.post_ffw_norm_1.as_ref().expect("post_ffw_norm_1 checked");

            encode_linear(
                kernels,
                cmd,
                &lw.attn_output,
                &attn_res_view,
                &tmp_o_view,
                d_u32,
                q_dim as u32,
                n_tok_u32,
            )?;
            cmd.memory_barrier_buffers();

            kernels.post_attn_prep_all(
                cmd,
                &tmp_o_view,
                &lw.post_attention_norm,
                &inp_view,
                &lw.ffn_norm,
                &moe.pre_ffw_norm_2,
                &moe.gate_inp_scale,
                &attn_out_view,
                &norm_view,
                &x_moe_view,
                None,
                d_u32,
                n_tok_u32,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            let n_exp = gcfg.n_experts;
            let top_k = gcfg.n_experts_used;
            let moe_ff = gcfg.expert_feed_forward_length;
            let (gu_qtype, sep_gu, w_g_or_gu, w_u_sep) = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => (w.qtype, false, &w.view, None),
                MoeGateUpWeight::Split { gate, up } => {
                    (gate.qtype, true, &gate.view, Some(&up.view))
                }
            };
            let moe_inter_buf = scratch.moe_inter.as_ref().expect("moe_inter");
            let moe_partial_buf = scratch.moe_partial.as_ref().expect("moe_partial");
            let use_split_router = d <= 8192 && n_exp <= MOE_MAX_EXPERTS;
            let use_grouped_moe = (moe.packed_moe.is_some() && n_tok <= MOE_PLAN_MAX_TOKENS)
                || n_tok <= MOE_MAX_VERIFY_TOKENS;

            if use_grouped_moe {
                let plan_buf = scratch.moe_plan.as_ref().expect("moe_plan");
                if use_split_router {
                    encode_dense_mlp_gate_up(
                        kernels,
                        cmd,
                        &lw.ffn_gate,
                        &lw.ffn_up,
                        &norm_view,
                        &mlp_inter_view,
                        d_u32,
                        ff_u32,
                        n_tok_u32,
                    )?;
                    kernels.moe_router_logits(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &moe.gate_inp_weight.view,
                        None,
                        None,
                        d_u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        moe_ff as u32,
                        eps,
                    )?;
                    cmd.memory_barrier_buffers();

                    encode_linear(
                        kernels,
                        cmd,
                        &lw.ffn_down,
                        &mlp_inter_view,
                        &tmp_mlp_view,
                        d_u32,
                        ff_u32,
                        n_tok_u32,
                    )?;
                    if moe.packed_moe.is_some() {
                        kernels.moe_build_plan_from_logits_packed(
                            cmd,
                            None,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    } else {
                        kernels.moe_build_plan_from_logits(
                            cmd,
                            None,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    }
                    cmd.memory_barrier_buffers();
                } else {
                    encode_dense_mlp_gate_up(
                        kernels,
                        cmd,
                        &lw.ffn_gate,
                        &lw.ffn_up,
                        &norm_view,
                        &mlp_inter_view,
                        d_u32,
                        ff_u32,
                        n_tok_u32,
                    )?;
                    if moe.packed_moe.is_some() {
                        kernels.moe_router_and_plan_packed(
                            cmd,
                            moe.gate_inp_weight.qtype,
                            &attn_out_view,
                            &moe.gate_inp_weight.view,
                            &moe.gate_inp_scale,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    } else {
                        kernels.moe_router_and_plan(
                            cmd,
                            moe.gate_inp_weight.qtype,
                            &attn_out_view,
                            &moe.gate_inp_weight.view,
                            &moe.gate_inp_scale,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    }
                    cmd.memory_barrier_buffers();
                    encode_linear(
                        kernels,
                        cmd,
                        &lw.ffn_down,
                        &mlp_inter_view,
                        &tmp_mlp_view,
                        d_u32,
                        ff_u32,
                        n_tok_u32,
                    )?;
                }

                if let Some(pm) = &moe.packed_moe {
                    kernels.moe_gu_grouped_packed(
                        cmd,
                        &x_moe_view,
                        pm.as_view(),
                        plan_buf,
                        moe_inter_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();

                    let inter_view = moe_inter_buf.full_view();
                    kernels.moe_down_grouped_packed(
                        cmd,
                        &inter_view,
                        pm.as_view(),
                        plan_buf,
                        moe_partial_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();
                } else {
                    kernels.moe_gu_grouped(
                        cmd,
                        gu_qtype,
                        sep_gu,
                        &x_moe_view,
                        w_g_or_gu,
                        w_u_sep,
                        plan_buf,
                        moe_inter_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();

                    kernels.moe_down_grouped(
                        cmd,
                        moe.down_exps.qtype,
                        moe_inter_buf,
                        &moe.down_exps.view,
                        plan_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();
                }
            } else {
                let topk_e_buf = scratch.moe_topk_experts.as_ref().expect("moe_topk_experts");
                let topk_w_buf = scratch.moe_topk_weights.as_ref().expect("moe_topk_weights");
                let pplan_buf = scratch.moe_prefill_plan.as_ref().expect("moe_prefill_plan");

                encode_dense_mlp_gate_up(
                    kernels,
                    cmd,
                    &lw.ffn_gate,
                    &lw.ffn_up,
                    &norm_view,
                    &mlp_inter_view,
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                )?;
                cmd.memory_barrier_buffers();
                encode_linear(
                    kernels,
                    cmd,
                    &lw.ffn_down,
                    &mlp_inter_view,
                    &tmp_mlp_view,
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                )?;
                if let Some(pm) = &moe.packed_moe {
                    kernels.moe_prefill_forward_packed(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        pm.as_view(),
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        n_tok_u32,
                        top_k as u32,
                        eps,
                    )?;
                } else {
                    kernels.moe_prefill_forward(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        gu_qtype,
                        moe.down_exps.qtype,
                        sep_gu,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        w_g_or_gu,
                        w_u_sep,
                        &moe.down_exps.view,
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        eps,
                    )?;
                }
                cmd.memory_barrier_buffers();
            }

            let (next_attn_norm, next_norm_out) = if layer_idx + 1 < gcfg.n_layers {
                next_norm_ready = true;
                (
                    Some(&weights.layers[layer_idx + 1].attn_norm),
                    Some(&norm_view),
                )
            } else if let Some(final_view) = fuse_final_output_norm {
                fused_final_norm = true;
                (Some(&weights.output_norm), Some(final_view))
            } else {
                (None, None)
            };
            kernels.moe_sum_norm_combine_scale_fused(
                cmd,
                moe_partial_buf,
                &moe.post_ffw_norm_2,
                &tmp_mlp_view,
                pfn1,
                &lw.post_ffw_norm,
                &attn_out_view,
                &inp_view,
                next_attn_norm,
                next_norm_out,
                d_u32,
                top_k as u32,
                n_tok_u32,
                eps,
                lw.layer_output_scale,
            )?;
            cmd.memory_barrier_buffers();
            continue;
        }

        // 3. O-projection + post_attention_norm + residual (profiled or dense-layer path)
        if lw.attn_output.packed_q4.is_some() {
            encode_linear(
                kernels,
                cmd,
                &lw.attn_output,
                &attn_res_view,
                &tmp_o_view,
                d_u32,
                q_dim as u32,
                n_tok_u32,
            )?;
            cmd.memory_barrier_buffers();
            kernels.rmsnorm_add_res_scale(
                cmd,
                &tmp_o_view,
                &lw.post_attention_norm,
                &inp_view,
                &attn_out_view,
                d_u32,
                n_tok_u32,
                eps,
                1.0,
            )?;
        } else {
            kernels.attn_out_postnorm_res(
                cmd,
                lw.attn_output.qtype,
                &lw.attn_output.view,
                &attn_res_view,
                &tmp_o_view,
                &lw.post_attention_norm,
                &inp_view,
                &attn_out_view,
                d_u32,
                q_dim as u32,
                n_tok_u32,
                eps,
            )?;
        }
        cmd.memory_barrier_buffers();
        add_stage_bytes(
            stage_bytes,
            total_bytes,
            "O-proj",
            lw.attn_output.byte_size as u64,
            profiling,
        );
        if profiling {
            cmd.end_stage("O-proj")?;
        }

        // 4. Shared MLP
        kernels.rmsnorm_simple(
            cmd,
            &attn_out_view,
            Some(&lw.ffn_norm),
            &norm_view,
            d_u32,
            n_tok_u32,
            eps,
        )?;
        cmd.memory_barrier_buffers();

        encode_dense_mlp_gate_up(
            kernels,
            cmd,
            &lw.ffn_gate,
            &lw.ffn_up,
            &norm_view,
            &mlp_inter_view,
            d_u32,
            ff_u32,
            n_tok_u32,
        )?;
        cmd.memory_barrier_buffers();

        let shared_mlp_bytes = (lw.ffn_gate.byte_size + lw.ffn_up.byte_size + lw.ffn_down.byte_size) as u64;
        add_stage_bytes(stage_bytes, total_bytes, "Shared MLP", shared_mlp_bytes, profiling);

        if let Some(moe) = &lw.moe {
            let pfn1 = lw.post_ffw_norm_1.as_ref().expect("post_ffw_norm_1 checked");
            if lw.ffn_down.packed_q4.is_some() {
                encode_linear(
                    kernels,
                    cmd,
                    &lw.ffn_down,
                    &mlp_inter_view,
                    &tmp_mlp_view,
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                )?;
                cmd.memory_barrier_buffers();
                kernels.rmsnorm_simple(
                    cmd,
                    &tmp_mlp_view,
                    Some(pfn1),
                    &h_mlp_view,
                    d_u32,
                    n_tok_u32,
                    eps,
                )?;
            } else {
                kernels.dense_mlp_down_norm(
                    cmd,
                    lw.ffn_down.qtype,
                    &lw.ffn_down.view,
                    &mlp_inter_view,
                    &tmp_mlp_view,
                    pfn1,
                    &h_mlp_view,
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                    eps,
                )?;
            }
            if profiling {
                cmd.end_stage("Shared MLP")?;
            }

            let n_exp = gcfg.n_experts;
            let top_k = gcfg.n_experts_used;
            let moe_ff = gcfg.expert_feed_forward_length;

            let (gu_qtype, sep_gu, w_g_or_gu, w_u_sep) = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => (w.qtype, false, &w.view, None),
                MoeGateUpWeight::Split { gate, up } => {
                    (gate.qtype, true, &gate.view, Some(&up.view))
                }
            };

            let gu_total_bytes = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => w.byte_size,
                MoeGateUpWeight::Split { gate, up } => gate.byte_size + up.byte_size,
            };
            let est_active = (n_tok * top_k).min(n_exp);
            let gu_active_bytes = (gu_total_bytes / n_exp * est_active) as u64;
            let down_active_bytes = (moe.down_exps.byte_size / n_exp * est_active) as u64;

            let moe_inter_buf = scratch.moe_inter.as_ref().expect("moe_inter");
            let moe_partial_buf = scratch.moe_partial.as_ref().expect("moe_partial");

            let use_grouped_moe = (moe.packed_moe.is_some() && n_tok <= MOE_PLAN_MAX_TOKENS)
                || n_tok <= MOE_MAX_VERIFY_TOKENS;
            if use_grouped_moe {
                let plan_buf = scratch.moe_plan.as_ref().expect("moe_plan");
                if moe.packed_moe.is_some() {
                    kernels.moe_router_and_plan_packed(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        plan_buf,
                        d_u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        moe_ff as u32,
                        eps,
                    )?;
                } else {
                    kernels.moe_router_and_plan(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        plan_buf,
                        d_u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        moe_ff as u32,
                        eps,
                    )?;
                }
                kernels.rmsnorm_simple(
                    cmd,
                    &attn_out_view,
                    Some(&moe.pre_ffw_norm_2),
                    &x_moe_view,
                    d_u32,
                    n_tok_u32,
                    eps,
                )?;
                add_stage_bytes(
                    stage_bytes,
                    total_bytes,
                    "Router+Plan",
                    moe.gate_inp_weight.byte_size as u64,
                    profiling,
                );
                if profiling {
                    cmd.end_stage("Router+Plan")?;
                }

                if let Some(pm) = &moe.packed_moe {
                    kernels.moe_gu_grouped_packed(
                        cmd,
                        &x_moe_view,
                        pm.as_view(),
                        plan_buf,
                        moe_inter_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    add_stage_bytes(stage_bytes, total_bytes, "MoE GateUp", gu_active_bytes, profiling);
                    if profiling {
                        cmd.end_stage("MoE GateUp")?;
                    }

                    let inter_view = moe_inter_buf.full_view();
                    kernels.moe_down_grouped_packed(
                        cmd,
                        &inter_view,
                        pm.as_view(),
                        plan_buf,
                        moe_partial_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                } else {
                    kernels.moe_gu_grouped(
                        cmd,
                        gu_qtype,
                        sep_gu,
                        &x_moe_view,
                        w_g_or_gu,
                        w_u_sep,
                        plan_buf,
                        moe_inter_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    add_stage_bytes(stage_bytes, total_bytes, "MoE GateUp", gu_active_bytes, profiling);
                    if profiling {
                        cmd.end_stage("MoE GateUp")?;
                    }

                    kernels.moe_down_grouped(
                        cmd,
                        moe.down_exps.qtype,
                        moe_inter_buf,
                        &moe.down_exps.view,
                        plan_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                }
                kernels.moe_sum_norm_combine_scale(
                    cmd,
                    moe_partial_buf,
                    &moe.post_ffw_norm_2,
                    &h_mlp_view,
                    &lw.post_ffw_norm,
                    &attn_out_view,
                    &inp_view,
                    d_u32,
                    top_k as u32,
                    n_tok_u32,
                    eps,
                    lw.layer_output_scale,
                )?;
                add_stage_bytes(stage_bytes, total_bytes, "MoE Down", down_active_bytes, profiling);
                if profiling {
                    cmd.end_stage("MoE Down")?;
                }
            } else {
                let topk_e_buf = scratch.moe_topk_experts.as_ref().expect("moe_topk_experts");
                let topk_w_buf = scratch.moe_topk_weights.as_ref().expect("moe_topk_weights");
                let pplan_buf = scratch.moe_prefill_plan.as_ref().expect("moe_prefill_plan");

                kernels.rmsnorm_simple(
                    cmd,
                    &attn_out_view,
                    Some(&moe.pre_ffw_norm_2),
                    &x_moe_view,
                    d_u32,
                    n_tok_u32,
                    eps,
                )?;
                if let Some(pm) = &moe.packed_moe {
                    kernels.moe_prefill_forward_packed(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        pm.as_view(),
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        n_tok_u32,
                        top_k as u32,
                        eps,
                    )?;
                } else {
                    kernels.moe_prefill_forward(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        gu_qtype,
                        moe.down_exps.qtype,
                        sep_gu,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        w_g_or_gu,
                        w_u_sep,
                        &moe.down_exps.view,
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        eps,
                    )?;
                }
                add_stage_bytes(
                    stage_bytes,
                    total_bytes,
                    "MoE GateUp",
                    moe.gate_inp_weight.byte_size as u64 + gu_active_bytes,
                    profiling,
                );
                if profiling {
                    cmd.end_stage("MoE GateUp")?;
                }

                kernels.moe_sum_norm_combine_scale(
                    cmd,
                    moe_partial_buf,
                    &moe.post_ffw_norm_2,
                    &h_mlp_view,
                    &lw.post_ffw_norm,
                    &attn_out_view,
                    &inp_view,
                    d_u32,
                    top_k as u32,
                    n_tok_u32,
                    eps,
                    lw.layer_output_scale,
                )?;
                add_stage_bytes(stage_bytes, total_bytes, "MoE Down", down_active_bytes, profiling);
                if profiling {
                    cmd.end_stage("MoE Down")?;
                }
            }
        } else {
            encode_linear(
                kernels,
                cmd,
                &lw.ffn_down,
                &mlp_inter_view,
                &tmp_mlp_view,
                d_u32,
                ff_u32,
                n_tok_u32,
            )?;
            cmd.memory_barrier_buffers();
            kernels.rmsnorm_add_res_scale(
                cmd,
                &tmp_mlp_view,
                &lw.post_ffw_norm,
                &attn_out_view,
                &inp_view,
                d_u32,
                n_tok_u32,
                eps,
                lw.layer_output_scale,
            )?;
            cmd.memory_barrier_buffers();
            if profiling {
                cmd.end_stage("Shared MLP")?;
            }
        }
    }
    Ok(fused_final_norm)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_linear(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    w: &QuantWeight,
    x: &BufferView,
    y: &BufferView,
    n_rows: u32,
    n_cols: u32,
    n_tok: u32,
) -> Result<()> {
    if let Some(p4) = &w.packed_q4 {
        kernels.linear_packed_q4_0(cmd, p4.as_view(), x, y, n_tok)?;
    } else {
        kernels.linear_forward(cmd, w.qtype, &w.view, x, y, n_rows, n_cols, n_tok)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_dense_mlp_gate_up(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    gate: &QuantWeight,
    up: &QuantWeight,
    x_norm: &BufferView,
    inter_out: &BufferView,
    d_u32: u32,
    ff_u32: u32,
    n_tok_u32: u32,
) -> Result<()> {
    if let (Some(pg), Some(pu)) = (&gate.packed_q4, &up.packed_q4) {
        kernels.dense_mlp_gate_up_packed_q4_0(
            cmd,
            x_norm,
            pg.as_view(),
            pu.as_view(),
            inter_out,
            n_tok_u32,
        )?;
    } else {
        kernels.dense_mlp_gate_up_from_norm(
            cmd,
            gate.qtype,
            x_norm,
            &gate.view,
            &up.view,
            inter_out,
            d_u32,
            ff_u32,
            n_tok_u32,
        )?;
    }
    Ok(())
}

pub(crate) fn estimate_model_step_bytes(
    weights: &ModelWeights,
    n_tok: usize,
    start_pos: usize,
    include_lm_head: bool,
) -> u64 {
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let emb_rb = weights.token_embd.qtype.row_bytes(d) as u64;
    let mut total = (n_tok as u64) * emb_rb;
    let max_k_pos = start_pos + n_tok.saturating_sub(1);

    for (i, lw) in weights.layers.iter().enumerate() {
        let lcfg = &gcfg.layers[i];
        total += lw.attn_q.byte_size as u64;
        if let Some(wk) = &lw.attn_k {
            total += wk.byte_size as u64;
        }
        if let Some(wv) = &lw.attn_v {
            total += wv.byte_size as u64;
        }
        let k_len = if lcfg.is_swa && gcfg.sliding_window > 0 {
            (max_k_pos + 1).min(gcfg.sliding_window)
        } else {
            max_k_pos + 1
        };
        total += (k_len * lcfg.n_kv_heads * lcfg.head_dim * 4) as u64;
        total += lw.attn_output.byte_size as u64;
        total += (lw.ffn_gate.byte_size + lw.ffn_up.byte_size + lw.ffn_down.byte_size) as u64;
        if let Some(moe) = &lw.moe {
            total += moe.gate_inp_weight.byte_size as u64;
            let n_exp = gcfg.n_experts.max(1);
            let est_active = (n_tok * gcfg.n_experts_used).min(n_exp);
            let gu_bytes = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => w.byte_size,
                MoeGateUpWeight::Split { gate, up } => gate.byte_size + up.byte_size,
            };
            total += (gu_bytes / n_exp * est_active) as u64;
            total += (moe.down_exps.byte_size / n_exp * est_active) as u64;
        }
    }
    if include_lm_head {
        total += weights.lm_head().byte_size as u64;
    }
    total
}

#[inline]
pub(crate) fn add_stage_bytes(
    stage_bytes: &mut BTreeMap<String, u64>,
    total_bytes: &mut u64,
    stage: &str,
    bytes: u64,
    track_stages: bool,
) {
    *total_bytes = total_bytes.saturating_add(bytes);
    if track_stages {
        *stage_bytes.entry(stage.to_string()).or_insert(0) += bytes;
    }
}

#[inline]
pub(crate) fn attn_decode_gqa4_512_fn(
    is_swa: bool,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Option<&'static str> {
    let gqa_ratio = n_heads / n_kv_heads.max(1);
    let use_gqa2 = gqa_ratio == 2
        && (32..=256).contains(&head_dim)
        && head_dim.is_multiple_of(32);
    if !use_gqa2
        && !is_swa
        && head_dim > 256
        && head_dim <= 512
        && head_dim.is_multiple_of(32)
        && gqa_ratio.is_multiple_of(4)
        && n_heads.is_multiple_of(4)
    {
        Some("attn_decode_split_gqa4_512")
    } else {
        None
    }
}

#[inline]
pub(crate) fn attn_decode_kernel_info(
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> (&'static str, usize) {
    let gqa_ratio = n_heads / n_kv_heads.max(1);
    let aligned_hd = (32..=512).contains(&head_dim) && head_dim.is_multiple_of(32);
    if gqa_ratio == 2 && head_dim <= 256 && aligned_hd {
        ("attn_decode_split_gqa2", n_kv_heads)
    } else if gqa_ratio >= 2 && gqa_ratio.is_multiple_of(2) && aligned_hd {
        ("attn_decode_split_gqa2_512", n_heads / 2)
    } else if aligned_hd {
        ("attn_decode_split_1q", n_heads)
    } else {
        ("attn_decode_split", n_kv_heads)
    }
}

#[inline]
pub(crate) fn choose_attn_splits(
    grid_heads: usize,
    n_tok: usize,
    k_len: usize,
    max_splits: usize,
) -> usize {
    if k_len <= 64 {
        return 1;
    }
    let base_groups = (grid_heads * n_tok).max(1);
    let target_tg = if k_len >= 512 { 64usize } else { 32usize };
    let wanted = target_tg.div_ceil(base_groups);
    let max_by_k = (k_len / 64).max(1);
    wanted.min(max_by_k).min(max_splits).max(1)
}

pub(crate) fn warm_model_pipelines(
    cache: &PipelineCache,
    weights: &ModelWeights,
    fp16_acc: bool,
) -> Result<()> {
    use std::collections::HashSet;
    let gcfg = weights.config();

    let any_shared_kv = gcfg.layers.iter().any(|l| l.kv_source_layer.is_some());
    if !any_shared_kv {
        cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::GemvFused,
            "embed_lookup_indirect",
            weights.token_embd.qtype,
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::LmHead,
            "lm_head_argmax_stage2_append",
        ))?;
    }

    let base_keys = [
        PipelineKey::with_quant(
            ShaderSuite::GemvFused,
            "embed_lookup_scale",
            weights.token_embd.qtype,
        ),
        PipelineKey::simple(ShaderSuite::GemvFused, "rmsnorm_simple"),
        PipelineKey::simple(ShaderSuite::GemvFused, "rmsnorm_add_residual"),
        PipelineKey::simple(ShaderSuite::Assistant, "rmsnorm_add_res_scale"),
        PipelineKey::simple(ShaderSuite::Attention, "attn_decode_reduce"),
        PipelineKey::simple(ShaderSuite::LmHead, "lm_head_argmax_stage2"),
        PipelineKey::simple(ShaderSuite::LmHead, "logits_argmax_stage1"),
        PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_argmax_stage1",
            quant_type: weights.lm_head().qtype,
            n_tok: 1,
            fp16_acc,
            ..Default::default()
        },
        PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_logits",
            quant_type: weights.lm_head().qtype,
            use_softcap: gcfg.final_logit_softcap.is_some(),
            fp16_acc,
            ..Default::default()
        },
    ];
    for k in base_keys {
        cache.get_pipeline(k)?;
    }
    let has_packed_lm = weights.packed_lm_head_view().is_some();
    if has_packed_lm {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_argmax_packed_q6_k_stage1",
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::LmHead,
                fn_name: "lm_head_argmax_packed_q6_k_stage1_ntok",
                n_tok,
                ..Default::default()
            })?;
        }
    }
    for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_argmax_stage1_ntok",
            quant_type: weights.lm_head().qtype,
            n_tok,
            fp16_acc,
            ..Default::default()
        })?;
    }

    #[derive(Hash, PartialEq, Eq)]
    struct AttnWarmKey {
        is_swa: bool,
        k_eq_v: bool,
        shared_kv: bool,
        split_fn: &'static str,
        gqa4_fn: Option<&'static str>,
        prefill_mma_fn: Option<&'static str>,
    }

    let mut linear_qtypes: HashSet<(QuantType, usize)> = HashSet::new();
    let mut mlp_qtypes: HashSet<QuantType> = HashSet::new();
    let mut attn_configs: HashSet<AttnWarmKey> = HashSet::new();
    let mut qkv_pairs: HashSet<(QuantType, bool)> = HashSet::new();
    let mut packed_qkv_keqv: HashSet<bool> = HashSet::new();
    let mut has_packed_linear = false;
    let mut has_packed_mlp = false;
    let mut moe_keys: HashSet<(QuantType, QuantType, QuantType, bool)> = HashSet::new();
    let mut packed_moe_routers: HashSet<QuantType> = HashSet::new();

    for (i, lw) in weights.layers.iter().enumerate() {
        let lcfg = &gcfg.layers[i];
        let q_dim = lcfg.n_heads * lcfg.head_dim;
        if lw.attn_q.packed_q4.is_some() {
            has_packed_linear = true;
        } else {
            linear_qtypes.insert((lw.attn_q.qtype, gcfg.hidden_size));
        }
        if lw.attn_output.packed_q4.is_some() {
            has_packed_linear = true;
        } else {
            linear_qtypes.insert((lw.attn_output.qtype, q_dim));
        }
        if lw.ffn_down.packed_q4.is_some() {
            has_packed_linear = true;
        } else {
            linear_qtypes.insert((lw.ffn_down.qtype, gcfg.feed_forward_length));
        }
        if lw.ffn_gate.packed_q4.is_some() && lw.ffn_up.packed_q4.is_some() {
            has_packed_mlp = true;
        } else {
            mlp_qtypes.insert(lw.ffn_gate.qtype);
        }
        let (split_fn, _) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, lcfg.head_dim);
        let gqa4_fn = attn_decode_gqa4_512_fn(
            lcfg.is_swa,
            lcfg.n_heads,
            lcfg.n_kv_heads,
            lcfg.head_dim,
        );
        let gqa_ratio = lcfg.n_heads / lcfg.n_kv_heads.max(1);
        let prefill_mma_fn = if gqa_ratio > 0 && 16usize.is_multiple_of(gqa_ratio) {
            if lcfg.head_dim == 256 {
                Some("attn_prefill_flash_mma_256")
            } else if lcfg.head_dim == 512 {
                Some("attn_prefill_flash_mma_512")
            } else {
                None
            }
        } else {
            None
        };
        attn_configs.insert(AttnWarmKey {
            is_swa: lcfg.is_swa,
            k_eq_v: lcfg.k_eq_v,
            shared_kv: lcfg.kv_source_layer.is_some(),
            split_fn,
            gqa4_fn,
            prefill_mma_fn,
        });

        if let Some(wk) = &lw.attn_k {
            if wk.packed_q4.is_some() {
                has_packed_linear = true;
            } else {
                linear_qtypes.insert((wk.qtype, gcfg.hidden_size));
            }
            if let Some(wv) = &lw.attn_v {
                if wv.packed_q4.is_some() {
                    has_packed_linear = true;
                } else {
                    linear_qtypes.insert((wv.qtype, gcfg.hidden_size));
                }
            }
            let packed_v_ok = lcfg.k_eq_v
                || lw
                    .attn_v
                    .as_ref()
                    .is_some_and(|wv| wv.packed_q4.is_some());
            if lw.attn_q.packed_q4.is_some() && wk.packed_q4.is_some() && packed_v_ok {
                packed_qkv_keqv.insert(lcfg.k_eq_v);
            } else {
                let same_qtype = lw.attn_q.qtype == wk.qtype
                    && lw.attn_v.as_ref().is_none_or(|wv| wv.qtype == lw.attn_q.qtype);
                if same_qtype {
                    qkv_pairs.insert((lw.attn_q.qtype, lcfg.k_eq_v));
                }
            }
        }
        if let Some(moe) = &lw.moe {
            if moe.packed_moe.is_some() {
                packed_moe_routers.insert(moe.gate_inp_weight.qtype);
            } else {
                let (gu_qtype, sep_gu) = match &moe.gate_up {
                    MoeGateUpWeight::Fused(w) => (w.qtype, false),
                    MoeGateUpWeight::Split { gate, .. } => (gate.qtype, true),
                };
                moe_keys.insert((
                    moe.gate_inp_weight.qtype,
                    gu_qtype,
                    moe.down_exps.qtype,
                    sep_gu,
                ));
            }
        }
    }

    for (qt, n_cols) in linear_qtypes {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Quant,
            fn_name: "quant_gemv",
            quant_type: qt,
            n_tok: 1,
            fp16_acc,
            ..Default::default()
        })?;
        let supports_fsx = matches!(
            qt,
            QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q3K
                | QuantType::Q6K
                | QuantType::Q4K
        ) && n_cols >= 32
            && n_cols.is_multiple_of(32);
        let fsx_fn = if matches!(qt, QuantType::Q6K | QuantType::Q4K | QuantType::Q3K) {
            "quant_gemv_1r_ntok_fsx"
        } else {
            "quant_gemv_ntok_fsx"
        };
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            let fn_name = if supports_fsx {
                fsx_fn
            } else {
                "quant_gemv_2r_ntok"
            };
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Quant,
                fn_name,
                quant_type: qt,
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
        if n_cols >= 32 && n_cols.is_multiple_of(32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "prefill_gemm",
                quant_type: qt,
                fp16_acc,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "prefill_gemm_64x64",
                quant_type: qt,
                fp16_acc,
                ..Default::default()
            })?;
        } else {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Quant,
                fn_name: "quant_gemv",
                quant_type: qt,
                n_tok: 2,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }

    if has_packed_linear {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_gemv_q4_0",
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gemv_4r_k4_q4_0",
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gemv_ntok_hsx_q4_0",
                n_tok,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_mma_q4_0",
            n_tok: 8,
            ..Default::default()
        })?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::QuantPacked,
            "prefill_packed_gemm_q4_0_64x64",
        ))?;
    }

    for qt in mlp_qtypes {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "dense_mlp_gate_up_from_norm",
            quant_type: qt,
            fp16_acc,
            ..Default::default()
        })?;
        let use_fsx = matches!(
            qt,
            QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q3K
                | QuantType::Q6K
                | QuantType::Q4K
        ) && gcfg.hidden_size >= 32
            && gcfg.hidden_size.is_multiple_of(32);
        let ntok_fn = if use_fsx {
            "dense_mlp_gate_up_ntok_fsx"
        } else {
            "dense_mlp_gate_up_ntok"
        };
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: ntok_fn,
                quant_type: qt,
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Prefill,
            fn_name: "prefill_gemm_gu_gelu_mul",
            quant_type: qt,
            fp16_acc,
            ..Default::default()
        })?;
        if gcfg.hidden_size.is_multiple_of(32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "prefill_gemm_gu_gelu_mul_64x64",
                quant_type: qt,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }

    if has_packed_mlp {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_gu_q4_0",
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gu_4r_k8_q4_0",
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gu_ntok_hsx_q4_0",
                n_tok,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_gu_mma_q4_0",
            n_tok: 8,
            ..Default::default()
        })?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::QuantPacked,
            "prefill_packed_gu_gelu_mul_q4_0_64x64",
        ))?;
    }

    for k_eq_v in packed_qkv_keqv {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_qkv_q4_0",
            k_eq_v,
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_qkv_ntok_hsx_q4_0",
                k_eq_v,
                n_tok,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_qkv_mma_q4_0",
            k_eq_v,
            n_tok: 8,
            ..Default::default()
        })?;
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "prefill_packed_qkv_q4_0",
            k_eq_v,
            n_tok: 1,
            ..Default::default()
        })?;
    }

    for (qt, k_eq_v) in qkv_pairs {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "qkv_proj_fused",
            quant_type: qt,
            k_eq_v,
            fp16_acc,
            ..Default::default()
        })?;
        let use_fsx = matches!(
            qt,
            QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q3K
                | QuantType::Q6K
                | QuantType::Q4K
        ) && gcfg.hidden_size >= 32
            && gcfg.hidden_size.is_multiple_of(32);
        let ntok_fn = if use_fsx {
            "qkv_proj_fused_ntok_fsx"
        } else {
            "qkv_proj_fused_ntok"
        };
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: ntok_fn,
                quant_type: qt,
                k_eq_v,
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }

    for cfg_k in attn_configs {
        let is_swa = cfg_k.is_swa;
        let k_eq_v = cfg_k.k_eq_v;
        let shared_kv = cfg_k.shared_kv;
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Attention,
            fn_name: cfg_k.split_fn,
            is_swa,
            ..Default::default()
        })?;
        if let Some(g4_fn) = cfg_k.gqa4_fn {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Attention,
                fn_name: g4_fn,
                is_swa,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Attention,
            fn_name: "attn_prefill_flash",
            is_swa,
            ..Default::default()
        })?;
        if let Some(mma_fn) = cfg_k.prefill_mma_fn {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Attention,
                fn_name: mma_fn,
                is_swa,
                ..Default::default()
            })?;
        }
        if shared_kv {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Assistant,
                fn_name: "assistant_q_norm_rope",
                is_swa,
                ..Default::default()
            })?;
        } else {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: "qk_v_norm_rope_kv_write",
                is_swa,
                k_eq_v,
                ..Default::default()
            })?;
            if !any_shared_kv {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::GemvFused,
                    fn_name: "qk_v_norm_rope_kv_write",
                    is_swa,
                    k_eq_v,
                    indirect_pos: true,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Attention,
                    fn_name: cfg_k.split_fn,
                    is_swa,
                    indirect_pos: true,
                    ..Default::default()
                })?;
                if let Some(g4_fn) = cfg_k.gqa4_fn {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Attention,
                        fn_name: g4_fn,
                        is_swa,
                        indirect_pos: true,
                        ..Default::default()
                    })?;
                }
            }
        }
    }

    if !moe_keys.is_empty() || !packed_moe_routers.is_empty() {
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GemvFused,
            "post_attn_prep_all",
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_sum_norm_combine_scale",
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_sum_norm_combine_scale_fused",
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Prefill,
            "moe_prefill_build_tiles",
        ))?;
        let use_split_router = gcfg.hidden_size <= 8192 && gcfg.n_experts <= MOE_MAX_EXPERTS;
        let use_gemm_router = gcfg.hidden_size >= 32 && gcfg.hidden_size.is_multiple_of(32);
        if use_split_router {
            cache.get_pipeline(PipelineKey::simple(ShaderSuite::Moe, "moe_router_prep"))?;
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Moe,
                "moe_build_plan_from_logits",
            ))?;
        }
        if use_gemm_router {
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_router_prep",
            ))?;
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_router_topk",
            ))?;
        }
        for router_qt in packed_moe_routers {
            if use_split_router {
                for n_tok in 1..=(MOE_MAX_VERIFY_TOKENS as u32) {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Moe,
                        fn_name: "moe_router_logits",
                        quant_type: router_qt,
                        n_tok,
                        fp16_acc,
                        ..Default::default()
                    })?;
                }
            } else {
                cache.get_pipeline(PipelineKey::with_quant(
                    ShaderSuite::Moe,
                    "moe_router_and_plan",
                    router_qt,
                ))?;
            }
            if use_gemm_router {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm_64x64",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
            }
            cache.get_pipeline(PipelineKey::with_quant(
                ShaderSuite::Prefill,
                "moe_prefill_router",
                router_qt,
            ))?;
            for n_tok in [1u32, 4u32, 8u32] {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_gu_grouped_packed",
                    n_tok,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_down_grouped_packed",
                    n_tok,
                    ..Default::default()
                })?;
            }
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_gu_packed",
            ))?;
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_down_packed",
            ))?;
        }
        for (router_qt, gu_qt, down_qt, sep_gu) in moe_keys {
            if use_split_router {
                for n_tok in 1..=(MOE_MAX_VERIFY_TOKENS as u32) {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Moe,
                        fn_name: "moe_router_logits",
                        quant_type: router_qt,
                        n_tok,
                        fp16_acc,
                        ..Default::default()
                    })?;
                }
            } else {
                cache.get_pipeline(PipelineKey::with_quant(
                    ShaderSuite::Moe,
                    "moe_router_and_plan",
                    router_qt,
                ))?;
            }
            if use_gemm_router {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm_64x64",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
            }
            for n_tok in [1u32, 4u32, 8u32] {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_gu_grouped",
                    quant_type: gu_qt,
                    separate_gu: sep_gu,
                    n_tok,
                    fp16_acc,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_down_grouped",
                    quant_type: down_qt,
                    n_tok,
                    fp16_acc,
                    ..Default::default()
                })?;
            }
            cache.get_pipeline(PipelineKey::with_quant(
                ShaderSuite::Prefill,
                "moe_prefill_router",
                router_qt,
            ))?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "moe_prefill_gu",
                quant_type: gu_qt,
                separate_gu: sep_gu,
                fp16_acc,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "moe_prefill_down",
                quant_type: down_qt,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }
    Ok(())
}

pub(crate) fn warm_batched_pipelines(
    cache: &PipelineCache,
    weights: &ModelWeights,
    max_batch: usize,
    fp16_acc: bool,
) -> Result<()> {
    use std::collections::HashSet;
    let gcfg = weights.config();
    if max_batch > MOE_MAX_VERIFY_TOKENS {
        let max_plan_tok = max_batch.min(MOE_PLAN_MAX_TOKENS);
        if weights.packed_lm_head_view().is_some() {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::LmHead,
                fn_name: "lm_head_argmax_packed_q6_k_stage1_mma",
                n_tok: 16,
                ..Default::default()
            })?;
        }
        if weights.layers.iter().any(|l| l.attn_q.packed_q4.is_some()) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_mma_q4_0",
                n_tok: 16,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gu_mma_q4_0",
                n_tok: 16,
                ..Default::default()
            })?;
            for k_eq_v in [false, true] {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::QuantPacked,
                    fn_name: "quant_packed_qkv_mma_q4_0",
                    k_eq_v,
                    n_tok: 16,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::QuantPacked,
                    fn_name: "quant_packed_qkv_mma64_q4_0",
                    k_eq_v,
                    n_tok: 16,
                    ..Default::default()
                })?;
            }
        }
        if let Some(moe) = weights
            .layers
            .iter()
            .find_map(|l| l.moe.as_ref().filter(|m| m.packed_moe.is_some()))
        {
            let router_qt = moe.gate_inp_weight.qtype;
            if gcfg.hidden_size <= 8192 && gcfg.n_experts <= MOE_MAX_EXPERTS {
                for n_tok in ((MOE_MAX_VERIFY_TOKENS + 1) as u32)..=(max_plan_tok as u32) {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Moe,
                        fn_name: "moe_router_logits",
                        quant_type: router_qt,
                        n_tok,
                        fp16_acc,
                        ..Default::default()
                    })?;
                }
            }
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Moe,
                fn_name: "moe_gu_grouped_packed",
                n_tok: 16,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Moe,
                fn_name: "moe_down_grouped_packed",
                n_tok: 16,
                ..Default::default()
            })?;
        }
    }
    let mut seen_write = HashSet::new();
    let mut seen_attn = HashSet::new();
    for lcfg in &gcfg.layers {
        if lcfg.kv_source_layer.is_none() && seen_write.insert((lcfg.is_swa, lcfg.k_eq_v)) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: "qk_v_norm_rope_kv_write_batched",
                is_swa: lcfg.is_swa,
                k_eq_v: lcfg.k_eq_v,
                ..Default::default()
            })?;
        }
        let hd = lcfg.head_dim;
        let gqa_ratio = lcfg.n_heads / lcfg.n_kv_heads.max(1);
        let use_gqa2 = gqa_ratio == 2 && (32..=256).contains(&hd) && hd.is_multiple_of(32);
        let use_gqa4_512 = !use_gqa2
            && hd > 256
            && hd <= 512
            && hd.is_multiple_of(32)
            && gqa_ratio.is_multiple_of(4)
            && lcfg.n_heads.is_multiple_of(4);
        let fn_name = if use_gqa2 {
            "attn_decode_batched_gqa2"
        } else if use_gqa4_512 {
            "attn_decode_batched_gqa4_512"
        } else {
            "attn_decode_batched_generic"
        };
        if seen_attn.insert((lcfg.is_swa, fn_name)) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Attention,
                fn_name,
                is_swa: lcfg.is_swa,
                ..Default::default()
            })?;
        }
    }
    Ok(())
}
