//! Qwen4 non-weight kernels: hyper-connection math, PLE fusion, Gated DeltaNet, QSA attention
//! and indexer, RoPE, norms, state snapshot/restore. Owner: agent OPS.
//! Contract: `docs/qwen4_metal_port.md`. Shaders: `shaders/qwen4_ops.metal`
//! (`ShaderSuite::Qwen4Ops`).
