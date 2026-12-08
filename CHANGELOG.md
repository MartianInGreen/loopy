# Changelog

All notable changes to loopy live in this file.

## [0.1.0] - 2026-12-08

### Added

- Qwen4-35B-A3B `Q4_K_M` CUDA backend for NVIDIA GPUs with built-in MTP speculative decoding, PDL weight prefetching, CUDA Graphs, and continuous batching.
- Gemma 4 `26B-A4B`, dense, edge PLE, and Gemma 3 backends on Apple Silicon Metal and CUDA, with 16 KiB aligned `.lpack` caches, SWA ring buffers, and external MTP draft heads.
- Multi-architecture CUDA fatbin compilation via `LOOPY_CUDA_ARCHS` and runtime compute capability detection for pre-Hopper GPUs.
- OpenAI and Anthropic HTTP server at `loopy serve` supporting `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/models`, `/v1/status`, `/metrics`, `/health`, and `/ready`.
- Hybrid Qwen4 server scheduler switching between MTP single-user decode at concurrency 1 and continuous batching with greedy CUDA Graphs or per-slot logit sampling with `presence_penalty`, `frequency_penalty`, and `repetition_penalty`.
- Canonical Qwen4 and Gemma 4 tool calling (`tools`, `tool_choice`, `tool_calls`, `role: tool`) and reasoning separation (`reasoning_effort`, `reasoning_content`, Anthropic `thinking` blocks).
- Single-binary Web UI served at `/` with chat threads, thinking toggle, sampler controls, live speed telemetry, SDK snippets, and server status monitoring.
- CLI subcommands `pull`, `models`, `serve`, `run`, `inspect`, `pack`, `bench`, `compare`, and `reference`.
- Multi-stage CUDA 12.8 `Dockerfile`, `docker-compose.yml`, GitHub Actions CI, and dual MIT / Apache-2.0 licensing.
