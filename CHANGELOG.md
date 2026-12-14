# Changelog

All notable changes to loopy live in this file.

## [Unreleased]

### Added

- Inkling 2 Mini (`inkling2_loop`) on CUDA, with NVFP4 decode and prefill kernels for `sm_120a` and a batched engine for up to 128 concurrent sequences.
- Inkling 2 Mini on Apple Silicon Metal.
- Qwen4-35B-A3B on Apple Silicon Metal, with built-in MTP speculative decoding and batching.
- DSpark drafting for Inkling 2 Mini on CUDA and Metal through `--spec mtp --assistant <dspark.gguf>`.
- `--kv-offload` for single-stream Qwen4 on Metal. It keeps the attention K/V cache out of GPU memory so a long context does not have to fit beside the weights.
- `--repack` for Inkling 2 Mini on CUDA. It converts `Q8_0` matrices to `NVFP4` at load and is off by default.
- Gemma 4 IQ-quant GGUF files on Metal.
- `scripts/inkling2_base_mlx`, which builds a 3-bit MLX model of Inkling 2 Mini Base for a 16 GB Mac and runs it with custom Metal kernels.
- `loopy pull` aliases `inkling2-mini` and `inkling2-mini-dspark`.

### Security

- `loopy serve` has no default `--cors-origin` and sends no CORS headers unless you set the flag. The old default was `*`.
- `loopy serve` prints a warning at startup when it binds a non-loopback address with no API key. It still starts.
- `docker-compose.yml` publishes the port on `127.0.0.1` unless you set `LOOPY_PUBLISH_ADDR`.
- The GGUF parser checks the counts and offsets it reads against the file size before it allocates.
- The GGUF parser stops array nesting at depth 16, so a crafted file cannot overflow the stack.
- The tokenizer finds special tokens in one pass. A 256 KiB request used to take 82 s to tokenize. Token output is unchanged.
- Gemma 4 files fail to load when `expert_used_count` is 0, above `expert_count`, or above the kernel's slot count.
- `loopy pull` pins built-in aliases to immutable Hugging Face commit revisions and verifies SHA-256 digests after download, with `--sha256` for custom URLs and `--no-verify` to opt out.
- `loopy pull` sends `HF_TOKEN` only to `https://huggingface.co` and its subdomains, and passes it to `curl` on stdin.
- Inkling 2 Metal and Qwen4 CUDA engines enforce MoE expert count and top-k bounds against kernel array limits alongside Gemma 4.
- The pack cache fingerprint samples 64 places across the tensor data. Packs are rebuilt once on the next load, and old files in `~/.cache/loopy/packs` can be deleted.
- A streaming client that disconnects frees its slot at once.
- Requests with more than 16 stop sequences, or a stop sequence over 256 bytes, get a 400.
- `scripts/dashboard.py` binds `127.0.0.1` by default, checks `Host` and `Origin`, and hides keys in process lists.
- CI and release workflows pin actions to commit SHAs and grant write permissions per job.

### Fixed

- The CLI builds on Linux again. A Metal-only change had left two calls the CUDA weights type did not have.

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
