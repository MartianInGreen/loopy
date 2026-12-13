use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use clap::{Args, ValueEnum};
use loopy_core::{detect_architecture, ModelArch, SamplingParams, DEFAULT_SHORTLIST_SIZE};
#[cfg(not(target_os = "macos"))]
use loopy_engine::CudaQwen4Engine as Qwen4EngineImpl;
#[cfg(target_os = "macos")]
use loopy_engine::MetalQwen4Engine as Qwen4EngineImpl;
#[cfg(target_os = "macos")]
use loopy_engine::{DSparkWeights, Inkling2Weights, MetalDSparkDrafter, MetalInkling2Engine};
#[cfg(not(target_os = "macos"))]
use loopy_engine::{
    dspark_policy_from_env_with, generate_dspark, warmup_dspark, CudaDSparkDrafter,
    CudaInkling2Engine, DSparkCudaOptions, DSparkRunStats, GenerationOutput, Inkling2RepackMode,
    Inkling2Weights,
};
use loopy_engine::Qwen4Weights;
use loopy_engine::{
    AssistantWeights, Device, EngineConfig, Gemma4Assistant, Gemma4Engine, GenerateConfig,
    LoadOptions, ModelWeights, SpecMode, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX,
    MAX_ASSISTANT_DRAFT_LEN,
};
use loopy_gguf::{
    format_gemma4_chat, format_inkling2_chat, format_qwen4_chat_with_options, ChatFormatOptions,
    ChatMessage, GgufFile, Tokenizer,
};

use crate::SpecArg;

/// Load-time quantization repack policy for architectures that support it (Inkling 2 Mini).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RepackArg {
    Off,
    AttnCoda,
    All,
}

/// Shared v2 runtime options across `run`, `serve`, and `bench`.
#[derive(Debug, Clone, Args)]
pub struct RuntimeOpts {
    /// Disable automatic .loopy-pack aligned weight caching and read raw GGUF directly.
    #[arg(long)]
    pub no_pack: bool,

    /// MTP draft confidence cutoff for early variable-length stop (0.0 disables cutoff).
    #[arg(long, default_value_t = DEFAULT_MTP_DRAFT_CONF)]
    pub draft_conf: f32,

    /// Dynamic shortlist vocabulary size for fast MTP drafting (defaults to 16384 on Qwen4/Gemma4/Metal, 0 on CUDA DSpark; 0 disables).
    #[arg(long)]
    pub draft_shortlist: Option<usize>,

    /// Opt-in load-time weight repack (`off`, `attn-coda`, or `all`); falls back to `LOOPY_INKLING2_REPACK`.
    #[arg(long, value_enum)]
    pub repack: Option<RepackArg>,
}

impl RuntimeOpts {
    pub fn draft_shortlist_or(&self, default: usize) -> usize {
        self.draft_shortlist.unwrap_or(default)
    }
}

impl Default for RuntimeOpts {
    fn default() -> Self {
        Self {
            no_pack: false,
            draft_conf: DEFAULT_MTP_DRAFT_CONF,
            draft_shortlist: None,
            repack: None,
        }
    }
}

/// Loaded Metal weights and tokenizer before engine initialization.
pub struct LoadedWeights {
    pub weights: ModelWeights,
    pub tokenizer: Tokenizer,
    pub load_ms: f64,
}

/// Opens `ModelWeights` (using `.loopy-pack` unless `no_pack` is set) and its `Tokenizer`.
pub fn open_weights(model_path: &Path, no_pack: bool) -> anyhow::Result<LoadedWeights> {
    let t0 = Instant::now();
    let device = Device::system_default()?;
    let weights = ModelWeights::open_with_options(
        device,
        model_path,
        LoadOptions {
            no_pack,
            custom_pack_path: None,
        },
    )?;
    let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(LoadedWeights {
        weights,
        tokenizer,
        load_ms,
    })
}

/// Loaded Metal inference runtime shared across `run`, `serve`, and `bench`.
pub struct LoadedRuntime {
    pub engine: Gemma4Engine,
    pub assistant: Option<Gemma4Assistant>,
    pub tokenizer: Tokenizer,
    pub model_load_ms: f64,
    pub runtime_opts: RuntimeOpts,
}

impl LoadedRuntime {
    pub fn load(
        model_path: &Path,
        assistant_path: Option<&Path>,
        fp16_acc: bool,
        profile: bool,
        opts: &RuntimeOpts,
    ) -> anyhow::Result<Self> {
        let t0 = Instant::now();
        let lw = open_weights(model_path, opts.no_pack)?;
        let device = lw.weights.device().clone();
        let engine_cfg = EngineConfig {
            fp16_acc,
            profile,
            ..EngineConfig::default()
        };
        let engine = Gemma4Engine::from_weights(lw.weights, engine_cfg)?;
        let assistant = match assistant_path {
            Some(path) => {
                let aw = AssistantWeights::open(device, path)?;
                let cache = Arc::clone(engine.pipeline_cache());
                let mut asst = Gemma4Assistant::from_weights(
                    aw,
                    engine.model_config(),
                    cache,
                    fp16_acc,
                )?;
                let shortlist = opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE);
                if shortlist > 0 {
                    let _ = asst.ensure_shortlist(engine.weights().gguf(), shortlist);
                }
                Some(asst)
            }
            None => None,
        };
        let model_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            engine,
            assistant,
            tokenizer: lw.tokenizer,
            model_load_ms,
            runtime_opts: opts.clone(),
        })
    }
    /// Builds a `GenerateConfig` populated with this runtime's tokenizer stop IDs and draft options.
    pub fn generate_config(
        &self,
        max_tokens: usize,
        sampling: SamplingParams,
        spec_mode: SpecMode,
        auto_mtp_draft_len: usize,
        prefix_cache: bool,
    ) -> GenerateConfig {
        GenerateConfig {
            max_tokens,
            sampling,
            spec_mode,
            auto_mtp_draft_len,
            draft_conf: self.runtime_opts.draft_conf,
            draft_shortlist: self.runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
            chunk_size: self.engine.engine_config().default_chunk_size,
            stop_token_ids: self.tokenizer.eog_token_ids().to_vec(),
            eos_token_id: Some(self.tokenizer.eos_token_id()),
            prefix_cache,
        }
    }
}

/// Detects model architecture family from GGUF `general.architecture`.
pub fn detect_model_arch(model_path: &Path) -> anyhow::Result<ModelArch> {
    let gguf = GgufFile::open(model_path)?;
    Ok(detect_architecture(&gguf)?)
}

/// Formats chat messages according to the detected model architecture.
pub fn format_chat_for_arch(
    arch: ModelArch,
    messages: &[ChatMessage],
    opts: ChatFormatOptions,
) -> String {
    match arch {
        ModelArch::Gemma4 => format_gemma4_chat(messages, opts),
        ModelArch::Qwen4 => format_qwen4_chat_with_options(messages, opts),
        ModelArch::Inkling2 => format_inkling2_chat(messages, opts),
    }
}

/// Loaded runtime for Qwen4-35B-A3B (`qwen4exp`): the CUDA engine (including built-in MTP if
/// present) or, on macOS, the Metal engine.
pub struct LoadedQwen4Runtime {
    pub engine: Qwen4EngineImpl,
    pub tokenizer: Tokenizer,
    pub model_load_ms: f64,
    pub runtime_opts: RuntimeOpts,
}

impl LoadedQwen4Runtime {
    pub fn load(model_path: &Path, fp16_acc: bool, profile: bool, opts: &RuntimeOpts) -> anyhow::Result<Self> {
        let t0 = Instant::now();
        let device = Device::system_default()?;
        let weights = Arc::new(Qwen4Weights::load_from_gguf(device, model_path)?);
        let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
        let engine_cfg = EngineConfig {
            fp16_acc,
            profile,
            ..EngineConfig::default()
        };
        let engine = Qwen4EngineImpl::new(weights, engine_cfg)?;
        let model_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            engine,
            tokenizer,
            model_load_ms,
            runtime_opts: opts.clone(),
        })
    }

    pub fn generate_config(
        &self,
        max_tokens: usize,
        sampling: SamplingParams,
        spec_mode: SpecMode,
        auto_mtp_draft_len: usize,
        prefix_cache: bool,
    ) -> GenerateConfig {
        GenerateConfig {
            max_tokens,
            sampling,
            spec_mode,
            auto_mtp_draft_len,
            draft_conf: self.runtime_opts.draft_conf,
            draft_shortlist: self.runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
            chunk_size: self.engine.config().default_chunk_size,
            stop_token_ids: self.tokenizer.eog_token_ids().to_vec(),
            eos_token_id: Some(self.tokenizer.eos_token_id()),
            prefix_cache,
        }
    }
}

/// Loaded Metal runtime for Inkling 2 (`inkling2`, `inkling2_loop`).
#[cfg(target_os = "macos")]
pub struct LoadedInkling2Runtime {
    pub engine: MetalInkling2Engine,
    pub tokenizer: Tokenizer,
    pub model_load_ms: f64,
    pub runtime_opts: RuntimeOpts,
}

#[cfg(target_os = "macos")]
impl LoadedInkling2Runtime {
    pub fn load(
        model_path: &Path,
        assistant_path: Option<&Path>,
        fp16_acc: bool,
        profile: bool,
        opts: &RuntimeOpts,
    ) -> anyhow::Result<Self> {
        let t0 = Instant::now();
        let device = Device::system_default()?;
        let weights = if opts.no_pack {
            let gguf = Arc::new(GgufFile::open(model_path)?);
            Arc::new(Inkling2Weights::load_from_gguf_with_pack(device, gguf, None)?)
        } else {
            Arc::new(Inkling2Weights::load_from_gguf(device, model_path)?)
        };
        let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
        let engine_cfg = EngineConfig {
            fp16_acc,
            profile,
            ..EngineConfig::default()
        };
        let mut engine = MetalInkling2Engine::new(weights.clone(), engine_cfg)?;
        if let Some(apath) = assistant_path {
            let dspark_weights = Arc::new(DSparkWeights::load_from_gguf(
                weights.device().clone(),
                apath,
                &weights,
            )?);
            let drafter = MetalDSparkDrafter::new(
                dspark_weights,
                engine.config().initial_full_kv_capacity,
                engine.config().default_chunk_size.max(512),
            )?;
            engine.attach_dspark(drafter)?;
        }
        let model_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            engine,
            tokenizer,
            model_load_ms,
            runtime_opts: opts.clone(),
        })
    }

    pub fn generate_config(
        &self,
        max_tokens: usize,
        sampling: SamplingParams,
        spec_mode: SpecMode,
        draft_len: usize,
        prefix_cache: bool,
    ) -> GenerateConfig {
        GenerateConfig {
            max_tokens,
            sampling,
            spec_mode,
            auto_mtp_draft_len: draft_len,
            draft_conf: self.runtime_opts.draft_conf,
            draft_shortlist: self.runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
            chunk_size: self.engine.config().default_chunk_size,
            stop_token_ids: self.tokenizer.eog_token_ids().to_vec(),
            eos_token_id: Some(self.tokenizer.eos_token_id()),
            prefix_cache,
        }
    }
}

/// Loaded CUDA runtime for Inkling 2 (`inkling2`, `inkling2_loop`).
#[cfg(not(target_os = "macos"))]
pub struct LoadedInkling2Runtime {
    pub engine: CudaInkling2Engine,
    /// DSpark drafter from `--assistant`. `--spec mtp` and `--spec auto` use it.
    pub dspark: Option<CudaDSparkDrafter>,
    /// Draft timings and accept histogram of the last DSpark generation.
    pub last_dspark: Option<DSparkRunStats>,
    pub tokenizer: Tokenizer,
    pub model_load_ms: f64,
    pub runtime_opts: RuntimeOpts,
}

#[cfg(not(target_os = "macos"))]
pub fn resolve_inkling2_repack(opts: &RuntimeOpts) -> Inkling2RepackMode {
    match opts.repack {
        Some(RepackArg::Off) => Inkling2RepackMode::Off,
        Some(RepackArg::AttnCoda) => Inkling2RepackMode::AttnCoda,
        Some(RepackArg::All) => Inkling2RepackMode::All,
        None => Inkling2RepackMode::from_env(),
    }
}

#[cfg(not(target_os = "macos"))]
impl LoadedInkling2Runtime {
    pub fn load(
        model_path: &Path,
        drafter_path: Option<&Path>,
        fp16_acc: bool,
        profile: bool,
        opts: &RuntimeOpts,
    ) -> anyhow::Result<Self> {
        let t0 = Instant::now();
        let device = Device::system_default()?;
        let repack_mode = resolve_inkling2_repack(opts);
        let weights = Arc::new(Inkling2Weights::load_from_gguf_with_repack(
            device,
            model_path,
            repack_mode,
        )?);
        let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
        let engine_cfg = EngineConfig {
            fp16_acc,
            profile,
            ..EngineConfig::default()
        };
        let mut engine = CudaInkling2Engine::new(weights, engine_cfg)?;
        // One dummy step so the first request does not pay for graph capture.
        engine.warmup()?;
        let dspark = match drafter_path {
            Some(path) => {
                let gguf = Arc::new(GgufFile::open(path)?);
                let dopts = DSparkCudaOptions::for_engine(&engine, opts.draft_shortlist_or(0));
                let mut drafter = CudaDSparkDrafter::load(&engine, gguf, &dopts)?;
                warmup_dspark(&mut engine, &mut drafter)?;
                eprintln!(
                    "[spec] DSpark drafter {} ({:.0} MiB on device, shortlist {} rows, context {})",
                    path.display(),
                    drafter.vram_bytes() as f64 / (1u64 << 20) as f64,
                    drafter.n_short(),
                    drafter.max_context()
                );
                Some(drafter)
            }
            None => None,
        };
        let model_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            engine,
            dspark,
            last_dspark: None,
            tokenizer,
            model_load_ms,
            runtime_opts: opts.clone(),
        })
    }

    pub fn generate_config(
        &self,
        max_tokens: usize,
        sampling: SamplingParams,
        spec_mode: SpecMode,
        auto_mtp_draft_len: usize,
        prefix_cache: bool,
    ) -> GenerateConfig {
        GenerateConfig {
            max_tokens,
            sampling,
            spec_mode,
            auto_mtp_draft_len,
            draft_conf: self.runtime_opts.draft_conf,
            draft_shortlist: self.runtime_opts.draft_shortlist_or(0),
            chunk_size: self.engine.config().default_chunk_size,
            stop_token_ids: self.tokenizer.eog_token_ids().to_vec(),
            eos_token_id: Some(self.tokenizer.eos_token_id()),
            prefix_cache,
        }
    }

    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        cfg: &GenerateConfig,
        on_tokens: F,
    ) -> anyhow::Result<GenerationOutput>
    where
        F: FnMut(&[u32]) -> bool,
    {
        inkling2_generate(
            &mut self.engine,
            &mut self.dspark,
            &mut self.last_dspark,
            prompt_tokens,
            cfg,
            on_tokens,
        )
    }
}

/// Generates with the CUDA Inkling 2 engine, or with DSpark drafts when `cfg.spec_mode` is `Mtp`
/// and a drafter is loaded.
#[cfg(not(target_os = "macos"))]
pub fn inkling2_generate<F>(
    engine: &mut CudaInkling2Engine,
    dspark: &mut Option<CudaDSparkDrafter>,
    last_dspark: &mut Option<DSparkRunStats>,
    prompt_tokens: &[u32],
    cfg: &GenerateConfig,
    on_tokens: F,
) -> anyhow::Result<GenerationOutput>
where
    F: FnMut(&[u32]) -> bool,
{
    *last_dspark = None;
    match (cfg.spec_mode, dspark.as_mut()) {
        (SpecMode::Mtp { draft_len }, Some(drafter)) => {
            let mut policy = dspark_policy_from_env_with(drafter.config(), Some(draft_len));
            let mut stats = DSparkRunStats::default();
            let out = generate_dspark(engine, drafter, prompt_tokens, cfg, &mut policy, &mut stats, on_tokens)?;
            *last_dspark = Some(stats);
            Ok(out)
        }
        (SpecMode::Mtp { .. }, None) => {
            anyhow::bail!("--spec mtp on Inkling 2 needs the DSpark drafter: pass --assistant <dspark.gguf>")
        }
        _ => Ok(engine.generate_with_callback(prompt_tokens, cfg, on_tokens)?),
    }
}

/// Default built-in MTP draft length for Qwen4-35B-A3B. The `blk.40` head is trained one step
/// ahead: its first draft is accepted ~90% of the time, a chained second one ~45%, so on an
/// RTX 5090 one draft token per verify beats K=2..7 on every bench prompt.
pub const DEFAULT_QWEN4_MTP_DRAFT_LEN: usize = 1;

/// Converts CLI `--spec` and `--draft-len` into engine `SpecMode` plus effective draft length,
/// using architecture-appropriate default MTP draft depth (`1` for Qwen4, `6` for Gemma 4).
/// Error message while Inkling 2 Metal inference engine is not yet wired up.
#[cfg(target_os = "macos")]
pub const INKLING2_METAL_WIP_MSG: &str =
    "Inkling 2 Metal engine not yet implemented; use loopy inspect or loopy reference on macOS";

/// Maximum DSpark draft slots per block: the drafter's block of 8 holds 7 drafts.
pub const MAX_INKLING2_DSPARK_DRAFT_LEN: usize = 7;

/// Default DSpark draft cap for Inkling 2 on Metal, tuned for MoE verification cost.
pub const DEFAULT_INKLING2_DSPARK_DRAFT_LEN: usize = 3;

pub fn resolve_spec_mode_for_arch(
    arch: ModelArch,
    spec: SpecArg,
    draft_len: Option<usize>,
    has_assistant: bool,
) -> anyhow::Result<(SpecMode, usize)> {
    if arch == ModelArch::Inkling2 {
        return resolve_inkling2_spec_mode(spec, draft_len, has_assistant);
    }
    let default_mtp_k = match arch {
        ModelArch::Qwen4 => DEFAULT_QWEN4_MTP_DRAFT_LEN,
        ModelArch::Inkling2 => 0,
        ModelArch::Gemma4 => DEFAULT_MTP_K_MAX,
    };
    match spec {
        SpecArg::Off => Ok((SpecMode::Off, 0)),
        SpecArg::Suffix => Ok((SpecMode::Suffix, draft_len.unwrap_or(4))),
        SpecArg::Mtp => {
            if !has_assistant {
                anyhow::bail!(
                    "--spec mtp requires --assistant <mtp.gguf> or a model with built-in MTP layers"
                );
            }
            let k = draft_len
                .unwrap_or(default_mtp_k)
                .clamp(1, MAX_ASSISTANT_DRAFT_LEN);
            Ok((SpecMode::Mtp { draft_len: k }, k))
        }
        SpecArg::Auto => {
            let k = draft_len
                .unwrap_or(default_mtp_k)
                .clamp(1, MAX_ASSISTANT_DRAFT_LEN);
            Ok((SpecMode::Auto, k))
        }
    }
}

/// Converts CLI `--spec` and `--draft-len` into engine `SpecMode` plus effective draft length.
pub fn resolve_spec_mode(
    spec: SpecArg,
    draft_len: Option<usize>,
    has_assistant: bool,
) -> anyhow::Result<(SpecMode, usize)> {
    resolve_spec_mode_for_arch(ModelArch::Gemma4, spec, draft_len, has_assistant)
}

fn resolve_inkling2_spec_mode(
    spec: SpecArg,
    draft_len: Option<usize>,
    has_drafter: bool,
) -> anyhow::Result<(SpecMode, usize)> {
    let dspark = || {
        let env_k = std::env::var("LOOPY_DSPARK_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let k = draft_len
            .or(env_k)
            .unwrap_or(DEFAULT_INKLING2_DSPARK_DRAFT_LEN)
            .clamp(1, MAX_INKLING2_DSPARK_DRAFT_LEN);
        (SpecMode::Mtp { draft_len: k }, k)
    };
    match spec {
        SpecArg::Off => Ok((SpecMode::Off, 0)),
        SpecArg::Auto if has_drafter => Ok(dspark()),
        SpecArg::Auto => {
            eprintln!("[spec] Inkling 2 has no MTP head: --spec auto runs plain decode (pass --assistant <dspark.gguf> for DSpark drafts or --spec suffix for suffix drafts)");
            Ok((SpecMode::Off, 0))
        }
        SpecArg::Suffix => Ok((SpecMode::Suffix, draft_len.unwrap_or(4))),
        SpecArg::Mtp if has_drafter => Ok(dspark()),
        SpecArg::Mtp => anyhow::bail!(
            "Inkling 2 has no MTP head: pass --assistant <dspark.gguf> for DSpark drafts, or use --spec off or --spec suffix"
        ),
    }
}

/// Guards against SWA ring wrap-around when rolling back a prefix cache longer than `sliding_window + swa_slack`.
pub fn prepare_prefix_cache_safe(engine: &mut Gemma4Engine, prompt_tokens: &[u32]) {
    let kv_len = engine.kv_len();
    let swa_window = engine.model_config().sliding_window;
    let swa_slack = engine.engine_config().swa_slack;
    if swa_window == 0 || kv_len <= swa_window + swa_slack {
        return;
    }
    let cached = engine.cached_tokens();
    let max_match = cached.len().min(kv_len).min(prompt_tokens.len());
    let mut lcp = 0usize;
    while lcp < max_match && cached[lcp] == prompt_tokens[lcp] {
        lcp += 1;
    }
    if lcp == prompt_tokens.len() && lcp > 0 {
        lcp -= 1;
    }
    if kv_len.saturating_sub(lcp) > swa_slack {
        engine.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_spec_mode_validates_assistant() {
        assert_eq!(
            resolve_spec_mode(SpecArg::Off, None, false).unwrap(),
            (SpecMode::Off, 0)
        );
        assert_eq!(
            resolve_spec_mode(SpecArg::Suffix, Some(5), false).unwrap(),
            (SpecMode::Suffix, 5)
        );
        assert!(resolve_spec_mode(SpecArg::Mtp, None, false).is_err());
        assert_eq!(
            resolve_spec_mode(SpecArg::Mtp, Some(4), true).unwrap(),
            (SpecMode::Mtp { draft_len: 4 }, 4)
        );
        assert_eq!(
            resolve_spec_mode(SpecArg::Mtp, None, true).unwrap(),
            (
                SpecMode::Mtp {
                    draft_len: DEFAULT_MTP_K_MAX
                },
                DEFAULT_MTP_K_MAX
            )
        );
        assert_eq!(
            resolve_spec_mode(SpecArg::Auto, None, true).unwrap(),
            (SpecMode::Auto, DEFAULT_MTP_K_MAX)
        );
        assert_eq!(
            resolve_spec_mode_for_arch(ModelArch::Qwen4, SpecArg::Mtp, None, true).unwrap(),
            (
                SpecMode::Mtp {
                    draft_len: DEFAULT_QWEN4_MTP_DRAFT_LEN
                },
                DEFAULT_QWEN4_MTP_DRAFT_LEN
            )
        );
        assert_eq!(
            resolve_spec_mode_for_arch(ModelArch::Qwen4, SpecArg::Auto, None, true).unwrap(),
            (SpecMode::Auto, DEFAULT_QWEN4_MTP_DRAFT_LEN)
        );
    }

    #[test]
    fn resolve_spec_mode_inkling2() {
        let r = |spec| resolve_spec_mode_for_arch(ModelArch::Inkling2, spec, None, false);
        assert_eq!(r(SpecArg::Off).unwrap(), (SpecMode::Off, 0));
        assert_eq!(r(SpecArg::Auto).unwrap(), (SpecMode::Off, 0));
        assert_eq!(r(SpecArg::Suffix).unwrap(), (SpecMode::Suffix, 4));
        let err = r(SpecArg::Mtp).unwrap_err().to_string();
        assert!(err.contains("no MTP head"), "{err}");

        let d = |spec, k| resolve_spec_mode_for_arch(ModelArch::Inkling2, spec, k, true).unwrap();
        assert_eq!(
            d(SpecArg::Mtp, None),
            (
                SpecMode::Mtp {
                    draft_len: DEFAULT_INKLING2_DSPARK_DRAFT_LEN
                },
                DEFAULT_INKLING2_DSPARK_DRAFT_LEN
            )
        );
        assert_eq!(
            d(SpecArg::Auto, None),
            (
                SpecMode::Mtp {
                    draft_len: DEFAULT_INKLING2_DSPARK_DRAFT_LEN
                },
                DEFAULT_INKLING2_DSPARK_DRAFT_LEN
            )
        );
        assert_eq!(d(SpecArg::Mtp, Some(4)), (SpecMode::Mtp { draft_len: 4 }, 4));
        assert_eq!(
            d(SpecArg::Mtp, Some(30)),
            (
                SpecMode::Mtp {
                    draft_len: MAX_INKLING2_DSPARK_DRAFT_LEN
                },
                MAX_INKLING2_DSPARK_DRAFT_LEN
            )
        );
        assert_eq!(d(SpecArg::Off, None), (SpecMode::Off, 0));
    }
}
