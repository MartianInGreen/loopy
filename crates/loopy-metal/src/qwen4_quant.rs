//! Qwen4 weight kernels: GEMV/GEMM over raw GGUF blocks (Q4_K, Q5_K, Q6_K, IQ2_XS, IQ2_S,
//! IQ3_XXS, BF16, F32), grouped MoE, router and LM head. Owner: agent QUANT.
//! Contract: `docs/qwen4_metal_port.md`. Shaders: `shaders/qwen4_quant.metal`
//! (`ShaderSuite::Qwen4Quant`).
