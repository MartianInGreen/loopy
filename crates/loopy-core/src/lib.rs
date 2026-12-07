pub mod config;
pub mod cpu_ref;
pub mod error;
pub mod kv_cache;
pub mod ops;
pub mod qwen4_config;
pub mod qwen4_cpu_ref;
pub mod sampling;
pub mod shortlist;
pub mod suffix;

pub use config::{
    GemmaConfig, GemmaFamily, GemmaVariant, LayerAttentionConfig, ParamStats, SamplingDefaults,
};
pub use cpu_ref::{AssistantStepOutput, CpuGemma4Assistant, CpuGemma4Model, ForwardOutput};
pub use error::{CoreError, Result};
pub use kv_cache::CpuKvCache;
pub use ops::{
    dot_f32_f64acc, gelu_tanh, matvec_quant, ref_f64_accum, ref_threads, rms_norm,
    rope_neox_inplace, set_ref_compute, softmax_inplace,
};
pub use qwen4_config::{
    detect_architecture, ModelArch, PleHasher, Qwen4Config, Qwen4LayerConfig,
};
pub use qwen4_cpu_ref::{
    CpuQwen4Model, CpuQwen4Snapshot, CpuQwen4State, GdnLayerState, QsaLayerCache,
};
pub use sampling::{greedy_argmax, Sampler, SamplingParams};
pub use shortlist::{DraftShortlist, DEFAULT_SHORTLIST_SIZE};
pub use suffix::{SuffixDrafter, SuffixDrafterConfig};
