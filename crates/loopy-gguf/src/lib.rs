pub mod chat_template;
pub mod error;
pub mod gguf;
pub mod iq_grids;
pub mod pack;
pub mod quant;
#[cfg(any(test, feature = "test-utils"))]
pub mod synthetic;
pub mod tokenizer;
mod unicode_tables;

pub use chat_template::{
    format_gemma4_chat, format_qwen4_chat, format_qwen4_chat_with_options, strip_qwen4_thinking,
    strip_thinking, ChatFormatOptions, ChatMessage, ChatRole,
};
pub use error::{GgufError, Result};
pub use gguf::{GgufArray, GgufFile, GgufValue, TensorInfo, GGUF_DEFAULT_ALIGNMENT};
pub use pack::{
    pack_qwen4_hc_down_stream, pack_qwen4_hc_up_col_major, pack_qwen4_moe_down_expert,
    pack_qwen4_moe_gate_up_expert, qwen4_moe_body_block_bytes,
    qwen4_moe_down_packed_layout_params, qwen4_moe_gu_packed_layout_params,
    qwen4_packed_moe_supported, LoopyPack, PackedEntry, PackedLayout, LOOPY_PACK_MAGIC,
    LOOPY_PACK_PAGE_ALIGN, LOOPY_PACK_TENSOR_ALIGN, LOOPY_PACK_VERSION,
};
pub use quant::{
    dequantize_row, dequantize_row_bf16, dequantize_row_f16, dequantize_row_f32,
    dequantize_row_iq2_s, dequantize_row_iq2_xs, dequantize_row_iq3_xxs, dequantize_row_mxfp4,
    dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_0, dequantize_row_q4_1,
    dequantize_row_q4_k, dequantize_row_q5_0, dequantize_row_q5_k, dequantize_row_q6_k,
    dequantize_row_q8_0, dequantize_tensor_to_f32, dot_row_f32, e8m0_to_fp32_half,
    get_scale_min_k4, quantize_row, quantize_row_bf16, quantize_row_f16, quantize_row_mxfp4,
    quantize_row_q4_0, quantize_row_q4_1, quantize_row_q4_k, quantize_row_q5_0, quantize_row_q6_k,
    quantize_row_q8_0, GgmlType, KVALUES_MXFP4,
};
#[cfg(any(test, feature = "test-utils"))]
pub use synthetic::{
    build_mini_gemma4_assistant_gguf, build_mini_gemma4_moe_gguf, build_mini_qwen4_gguf,
    GgufBuilder, MiniGemma4AssistantSpec, MiniGemma4MoeSpec, MiniQwen4Spec,
};
pub use tokenizer::{
    gpt2_byte_to_char, gpt2_bytes_to_unicode, gpt2_char_to_byte, gpt2_unicode_to_bytes,
    TokenStreamDecoder, Tokenizer, TokenizerKind,
};

#[cfg(test)]
mod tests;
