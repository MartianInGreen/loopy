# loopy

Self-hosted LLM inference engine in Rust, CUDA, and Apple Silicon Metal. Runs GGUF models with zero-copy mmap weight loading, speculative decoding, continuous batching, OpenAI and Anthropic HTTP APIs, and an embedded Web UI.

## Supported models and benchmark gains

Every GGUF row compares `loopy` against `llama.cpp` on the same file across interleaved rounds, using native speculative decoding where available; the MLX row compares the custom Metal MLX runner against stock `mlx_lm` on the same 3-bit checkpoint. Full tables and parity checks live in [Benchmarks](#benchmarks).

| Model | Quant | Hardware | Single-user decode | Prefill | Concurrent batch |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | `Q4_K_M` | RTX 5090, CUDA | `504.6 tok/s` MTP, `2.51x` vs llama.cpp, `2.47x` vs Ollama | `14,720 tok/s` `pp2048`, `2.12x` | `1,373 tok/s` B=16, `2.72x` |
| Qwen4-35B-A3B | `IQ2_XS` | Mac mini M4 Pro, Metal | `73.8 tok/s` MTP, `1.63x` | `566.6 tok/s` `pp512`, `1.80x` | `118.6 tok/s` B=8, `1.50x`; `120.9 tok/s` B=16 |
| Inkling 2 Mini | `NVFP4` | RTX 5090, CUDA | `246.7 tok/s` DSpark, `1.95x`; `257.3 tok/s` with `--repack all` | `17,590 tok/s` `pp2048`, `2.60x` | `927.6 tok/s` B=16, `2.76x`; `3,223.7 tok/s` B=64; `6,405.8 tok/s` B=128 `synthetic64` |
| Inkling 2 Mini | `UD-IQ3_XXS` | Mac mini M4 Pro, Metal | `39.8 tok/s` DSpark, `2.82x` | `350.3 tok/s` `pp512`, `1.35x` | `75.9 tok/s` B=8; `87.3 tok/s` B=16 |
| Inkling 2 Mini Base | `3-bit` MLX | Mac mini M4 Pro, Metal + MLX | `58.1 tok/s` plain (`2.89x`); `60.2` to `102.8 tok/s` DSpark (`2.99x` to `5.11x`) | `363.6 tok/s` `pp512`, `1.28x` | `136.6 tok/s` B=8 (`6.80x`); `149.1 tok/s` B=16 (`7.42x`) |
| Gemma 4 26B-A4B | `Q4_0` | RTX 5090, CUDA | `368.1 tok/s` `tg128`, `1.17x`; `362.7 tok/s` auto mean | `10,322 tok/s` `pp2048`, `0.66x` | `1,217 tok/s` B=16, `2.05x` |
| Gemma 4 26B-A4B | `Q4_0` / `Q2_K` | Apple M1 Max, Metal | `81.1 tok/s` `tg128`, `1.16x`, `0.55 GB` host RSS | `506.7 tok/s` `pp2048`, `0.65x` | `147.9 tok/s` B=8, `1.58x` |
| Gemma 4 26B-A4B | `UD-IQ3_XXS` | Mac mini M4 Pro, Metal | `82.8 tok/s` MTP, `1.36x`; `64.7 tok/s` `tg128`, `1.16x` | `711.2 tok/s` `pp512`, `1.06x` | n/a |
| Gemma 4 31B | `UD-IQ3_XXS` | Mac mini M4 Pro, Metal | `22.9 tok/s` MTP, `1.22x`; `13.3 tok/s` `tg128`, `1.31x` | `95.0 tok/s` `pp512`, `1.09x` | n/a |

`loopy` also supports Gemma 4 Dense, Gemma 4 Edge E2B and E4B, and Gemma 3.

## Quickstart

Requires Rust stable 1.80+, CUDA Toolkit 12.8+ on Linux NVIDIA hosts, or Xcode Command Line Tools on Apple Silicon.

```sh
cargo build --release -p loopy-cli

# Pull a built-in alias or any hf://owner/repo/file.gguf
./target/release/loopy pull qwen4-35b        # NVIDIA CUDA or Apple Silicon
./target/release/loopy pull inkling2-mini    # NVIDIA CUDA or Apple Silicon
./target/release/loopy pull gemma4-26b       # Apple Silicon or CUDA

# Start the API server and Web UI on http://127.0.0.1:8080
./target/release/loopy serve qwen4-35b
```

Set `LOOPY_MODELS_DIR` for a custom cache path, `HF_TOKEN` for gated Hugging Face repos, and `--api-key` or `LOOPY_API_KEY` whenever exposing `--host 0.0.0.0`. For Qwen4 and Inkling 2 Mini on CUDA, `loopy serve` uses the single-user speculative engine at concurrency 1 and switches to continuous batching via `--parallel N` at concurrency 2+.

![loopy embedded Web UI](docs/web_ui.png)

## Docker

`Dockerfile` builds a multi-arch CUDA 12.8 binary for `LOOPY_CUDA_ARCHS=80,86,89,90,120` onto `nvidia/cuda:12.8.0-runtime-ubuntu24.04`.

```sh
mkdir -p ./models
docker compose run --rm loopy pull qwen4-35b
docker compose up --build
```

Configure `LOOPY_PORT`, `LOOPY_MODEL`, `LOOPY_PARALLEL`, `LOOPY_CTX_SIZE`, `LOOPY_API_KEY`, and `LOOPY_CUDA_ARCHS` via environment variables or `.env`.

## API

`loopy serve` exposes OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`, Anthropic `/v1/messages`, plus `/v1/status`, `/metrics`, `/health`, `/ready`, and the Web UI at `/`. Supports SSE streaming, tool calling, `reasoning_effort` and `thinking` blocks, and sampling penalties. Bearer and `x-api-key` auth guard `/v1/*` and `/metrics` when `--api-key` is set.

```python
# OpenAI SDK
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="qwen4-35b",
    messages=[{"role": "user", "content": "Explain speculative decoding in 3 bullets."}],
)
```

```python
# Anthropic SDK
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="not-needed")
msg = client.messages.create(
    model="qwen4-35b",
    max_tokens=256,
    messages=[{"role": "user", "content": "Explain speculative decoding in 3 bullets."}],
)
```

## Benchmarks

### Qwen4-35B-A3B Q4_K_M on one RTX 5090

![Qwen4-35B-A3B benchmark on one RTX 5090](bench/results/loopy_qwen4_5090_final.png)

Medians across 5 interleaved rounds with `max_tokens=128`. Full per-prompt tables, precision parity, and caveats live in [bench/results/loopy_qwen4_5090_final.md](bench/results/loopy_qwen4_5090_final.md) and [bench/results/ollama_qwen4_5090.json](bench/results/ollama_qwen4_5090.json).

| Metric | loopy | llama.cpp | Ollama 0.40.21 |
| --- | ---: | ---: | ---: |
| Single-user MTP 4-prompt mean | `504.55 tok/s` | `200.64 tok/s` | `204.63 tok/s` |
| `pp2048` prefill | `14,720.06 tok/s` | `6,957.20 tok/s` | `5,449.29 tok/s` |
| `tg128` raw decode | `315.24 tok/s` | `158.70 tok/s` | `198.49 tok/s` |
| `batch8` aggregate decode | `980.87 tok/s` | `518.66 tok/s` | `331.77 tok/s` |
| `batch16` aggregate decode | `1,373.09 tok/s` | `505.05 tok/s` | `401.96 tok/s` |

Single-user speculative modes match `loopy:off` across all `60/60` runs. Batched greedy parity hits `0/40` and `0/80` failures for `loopy`, compared to `11/40` and `12/80` for `llama.cpp` and `40/40` and `79/80` for Ollama.

### Inkling 2 Mini NVFP4 on one RTX 5090

![Inkling 2 Mini NVFP4 benchmark on one RTX 5090](bench/results/loopy_inkling2_5090.png)

The CUDA backend runs `Inkling-2-Mini-NVFP4.gguf` and the `dspark-Inkling-2-Mini-Q8_0.gguf` drafter via `--spec mtp --assistant` on one RTX 5090, using `sm_120a` hardware FP4 MMA prefill kernels with `BK=128` by default and FP8 E4M3 batched KV caches at `max_batch >= 32`. Medians across 5 interleaved rounds with `max_tokens=128` against CUDA `llama.cpp`; `batch32`, `batch64`, and `batch128` `synthetic64` rows are standalone `loopy bench` runs because `llama-server` runs out of memory trying to allocate 7,680 MiB of KV cache at batch 32. Full tables live in [bench/results/comparison_inkling2_5090.md](bench/results/comparison_inkling2_5090.md) and [bench/results/comparison_inkling2_dspark_5090.md](bench/results/comparison_inkling2_dspark_5090.md), with kernel details in [docs/inkling2_mini_spec.md](docs/inkling2_mini_spec.md).

| Metric | loopy | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| Single-user DSpark 4-prompt mean | `246.74 tok/s` | `126.37 tok/s` | `1.95x` |
| Single-user DSpark 4-prompt mean with `--repack all` | `257.33 tok/s` | `126.37 tok/s` | `2.04x` |
| Plain decode 4-prompt mean | `206.74 tok/s` | `126.37 tok/s` | `1.64x` |
| `tg128` raw decode | `211.66 tok/s` | `133.09 tok/s` | `1.59x` |
| `pp128` prefill | `4,813.61 tok/s` | `3,585.19 tok/s` | `1.34x` |
| `pp512` prefill | `11,548.75 tok/s` | `7,654.42 tok/s` | `1.51x` |
| `pp2048` prefill | `17,590.24 tok/s` | `6,757.54 tok/s` | `2.60x` |
| `long_context`, 3,055 tokens TTFT | `187.4 ms` | `621.4 ms` | `3.32x` |
| `batch8` aggregate decode | `488.27 tok/s` | `315.67 tok/s` | `1.55x` |
| `batch16` aggregate decode | `927.60 tok/s` | `335.94 tok/s` | `2.76x` |
| `batch32` aggregate decode, FP8 KV standalone | `1,833.00 tok/s` | OOM | n/a |
| `batch64` aggregate decode, FP8 KV standalone | `3,223.72 tok/s` | OOM | n/a |
| `batch128` aggregate decode, FP8 KV `synthetic64` | `6,405.77 tok/s` | OOM | n/a |

With DSpark, `loopy` decodes `242.42`, `236.23`, `288.88`, and `219.42 tok/s` on `short_qa`, `code_refactor`, `long_context`, and `story_gen`, accepting `2.28` to `3.32` drafts per verify step at a `53.6%` to `81.9%` acceptance rate and matching `loopy:off` across `4/4` precision-reference near-tie checkpoints. Opt-in `--repack all` converts `Q8_0` matrices to `NVFP4` at load, raising plain `tg128` to `242.83 tok/s`, `long_context` DSpark decode to `300.22 tok/s`, and `batch128` `synthetic64` to `6,561.02 tok/s`. Against `live llama:none`, batched `B=8` and `B=16` match `0/40` and `0/80` slots for `loopy` and `4/40` and `3/80` for `llama.cpp`; scored against each engine's own single-stream greedy run, `loopy` matches `30/40` and `20/80` slots compared to `4/40` and `3/80` for `llama.cpp`. Against the `f64` CPU reference in [bench/results/inkling2_f32_reference.json](bench/results/inkling2_f32_reference.json), every `loopy` mode diverges only at near-ties with margin `0.03` to `0.09`, while `llama.cpp` diverges on `story_gen` at margin `0.31` for `none` and `0.48` for `ngram-simple`.

### Gemma 4

- **Apple M1 Max (26B-A4B Q4_0)** in [bench/results/comparison.md](bench/results/comparison.md): `81.07 tok/s` `tg128`, `1.16x`, `84.32 tok/s` `short_qa` decode at `0.55 GB` peak host RSS vs `10.78 GB` for llama.cpp, `147.88 tok/s` `batch8`, `1.58x` with `24/24` parity, and prefill at `0.61x` to `0.70x` of llama.cpp.
- **Mac mini M4 Pro (26B-A4B UD-IQ3_XXS)** in [bench/results/mac/comparison_gemma4_26b_a4b_mac.md](bench/results/mac/comparison_gemma4_26b_a4b_mac.md): `82.8 tok/s` MTP 4-prompt mean (`1.36x`), `64.66 tok/s` `tg128` (`1.16x`), and `711.17 tok/s` `pp512` (`1.06x`) at `1.59 GB` peak RSS vs `12.63 GB` for llama.cpp.
- **Mac mini M4 Pro (31B Dense UD-IQ3_XXS)** in [bench/results/mac/comparison_gemma4_31b_mac.md](bench/results/mac/comparison_gemma4_31b_mac.md): `22.9 tok/s` MTP 4-prompt mean (`1.22x`), `13.33 tok/s` `tg128` (`1.31x`), and `94.99 tok/s` `pp512` (`1.09x`) with `128/128` greedy parity on all 4 prompts.
- **RTX 5090 (26B-A4B Q4_0)** in [bench/results/comparison_5090.md](bench/results/comparison_5090.md): `368.10 tok/s` `tg128`, `1.17x`, `376.55 tok/s` `short_qa` `loopy:auto`, `1,217.04 tok/s` `batch16`, `2.05x` with `32/32` parity, and prefill at `0.50x` to `0.72x` of llama.cpp.

### Qwen4-35B-A3B IQ2_XS on a Mac mini (M4 Pro VM, 16 GB)

![Qwen4-35B-A3B IQ2_XS on a Mac mini](bench/results/mac/loopy_qwen4_mac_final.png)

Same GGUF and built-in MTP head for both engines, 5 interleaved rounds. Tables in [bench/results/mac/comparison_qwen4_mac.md](bench/results/mac/comparison_qwen4_mac.md), design in [docs/qwen4_metal_port.md](docs/qwen4_metal_port.md), ceilings in [bench/mac/THEORY.md](bench/mac/THEORY.md).

| Metric | loopy | llama.cpp |
| --- | ---: | ---: |
| Single-user MTP 4-prompt mean | `73.8 tok/s` | `45.3 tok/s` |
| `pp512` prefill | `566.6 tok/s` | `315.0 tok/s` |
| `tg128` raw decode | `59.4 tok/s` | `43.6 tok/s` |
| `batch8` aggregate decode | `118.6 tok/s` | `79.1 tok/s` |
| `batch16` aggregate decode | `120.9 tok/s` | `3.6 tok/s` (swapping) |

loopy matches its f64 CPU reference on 128/128 tokens for `short_qa`, `code_refactor` and `long_context`.

`--ctx-size` sets the context for `run` and `bench` (default 8192). On this VM the K/V cache fits in GPU memory up to about 59K tokens with MTP and 75K for plain decode. Past that, `--kv-offload [DIR]` keeps the cache in a memory-mapped file and copies in only the key blocks sparse attention selects. The output tokens are the same. Decode in tok/s, plain and with MTP, from [qwen4_kv_offload_mac.json](bench/results/mac/long_ctx/qwen4_kv_offload_mac.json):

| Context | In GPU memory | `--kv-offload` |
| ---: | ---: | ---: |
| 12.5K | `49.4` / `60.4` | `40.8` / `53.2` |
| 25K | `48.1` / `59.7` | `37.0` / `50.0` |
| 52.8K | `47.9` / `61.8` | `35.5` / `47.0` |
| 85.2K | out of memory | `25.8` / `27.8` |
| 153K | out of memory | `10.1` plain |

At 153K the 4.1 GiB store no longer fits in RAM beside the weights, so the SSD sets the pace: prefill drops to 60 tok/s.

### Inkling 2 Mini UD-IQ3_XXS on the same Mac mini

![Inkling 2 Mini on a Mac mini](bench/results/mac/loopy_inkling2_mac_final.png)

Both engines run the same `dspark-Inkling-2-Mini-Q8_0.gguf` drafter with at most 3 draft tokens per step. Tables in [bench/results/mac/comparison_inkling2_mac_dspark.md](bench/results/mac/comparison_inkling2_mac_dspark.md).

| Metric | loopy | llama.cpp |
| --- | ---: | ---: |
| Single-user DSpark 4-prompt mean | `39.8 tok/s` | `14.1 tok/s` |
| Plain decode 4-prompt mean | `33.6 tok/s` | `7.6 tok/s` |
| `pp512` prefill | `350.3 tok/s` | `259.8 tok/s` |
| `tg128` raw decode | `34.5 tok/s` | `9.1 tok/s` |
| `batch8` aggregate decode | `75.9 tok/s` | `2.4 tok/s` (swapping) |
| `batch16` aggregate decode | `87.3 tok/s` | not run |

DSpark output equals plain loopy output on 2560/2560 tokens. Against the f64 CPU reference over all 128 tokens, loopy matches on `short_qa`, `long_context` and `story_gen` and leaves `code_refactor` at token 84, where the reference's top two logits differ by 0.03. llama.cpp leaves the reference on all 4 prompts.

### Inkling 2 Mini Base 3-bit MLX on the same Mac mini

[scripts/inkling2_base_mlx/](scripts/inkling2_base_mlx/README.md) quantizes `thinkingmachines/Inkling-2-Mini-Base` from `19.53 GB` to an `11.83 GB` MLX checkpoint (`3-bit` routed experts with `bfloat16` scales/biases, `6-bit` embedding/head, `8-bit` or optional `6-bit` attention) and pairs it with custom Metal kernels (`fast_kernels.py`), a static-cache `mx.compile` runner (`fast_model.py`), and a native 4-bit MLX DSpark + n-gram suffix drafter (`fast_dspark.py`).

| Metric | Fast MLX (`--attn-bits 6`) | Stock `mlx_lm` | Speedup | Peak wired |
| --- | ---: | ---: | ---: | ---: |
| Plain decode, short | `58.1 tok/s` | `20.1 tok/s` | `2.89x` | `11.89 GiB` |
| Speculative decode, prose (512 ctx) | `60.2 tok/s` | `20.1 tok/s` | `2.99x` | `11.92 GiB` |
| Speculative decode, factual | `66.2 tok/s` | `20.1 tok/s` | `3.29x` | `12.09 GiB` |
| Speculative decode, Python code | `75.8 tok/s` | `20.1 tok/s` | `3.77x` | `12.00 GiB` |
| Speculative decode, RAG copy | `102.8 tok/s` | `20.1 tok/s` | `5.11x` | `11.93 GiB` |
| `pp512` prefill (`step=256`) | `363.6 tok/s` | `285 tok/s` | `1.28x` | `11.66 GiB` |
| `batch8` distinct prompts | `136.6 tok/s` | n/a | `6.80x` | `12.07 GiB` |
| `batch16` distinct prompts | `149.1 tok/s` | n/a | `7.42x` | `12.54 GiB` |

On 8,188 tokens of `eval/neutral` against the original checkpoint (`PPL = 4.9170`), the fast runner scores `KL = 0.04096` (`PPL = 5.0307`, `92.01%` top-1) at 8-bit attention and `KL = 0.04159` (`PPL = 5.0312`, `91.98%` top-1) at 6-bit attention, compared to `KL = 0.04070` (`PPL = 5.0260`, `92.20%` top-1) for stock `mlx_lm`.

## CLI and workspace

Run `loopy <command> --help` for flags.

- `pull` and `models`: download GGUF aliases or `hf://` URIs and inspect cached weights.
- `serve` and `run`: run the OpenAI/Anthropic server with Web UI or interactive terminal chat.
- `inspect` and `pack`: print model metadata and build 16 KiB aligned `.lpack` caches.
- `bench`, `compare`, and `reference`: measure throughput, compare against `llama.cpp`, and verify `f64` reference logits.

Workspace crates: `loopy-gguf`, `loopy-core`, `loopy-metal`, `loopy-cuda`, `loopy-engine`, and `loopy-cli`.

## Tests

```sh
cargo test --workspace -- --test-threads=1
cargo clippy --workspace --all-targets -- -D warnings
node --check crates/loopy-cli/web/markdown.js crates/loopy-cli/web/app.js && node --test scripts/test_web_ui.mjs

# NVIDIA CUDA hosts
python3 scripts/pdl_sass_scan.py target/release/build/loopy-cuda-*/out --arch sm_120 --suspects
cargo test --release -p loopy-engine --test qwen4_cuda_tests -- --test-threads=1
cargo test --release -p loopy-engine --test inkling2_cuda_tests --test inkling2_attn_cuda_tests --test inkling2_prefill_cuda_tests --test inkling2_dspark_cuda_tests --test inkling2_batch_cuda_tests -- --test-threads=1
```

## License

Dual-licensed under [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [SECURITY.md](SECURITY.md).
