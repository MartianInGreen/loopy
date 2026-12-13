# loopy

Self-hosted LLM inference engine in Rust, CUDA, and Apple Silicon Metal. Runs GGUF models with zero-copy mmap weight loading, speculative decoding, continuous batching, OpenAI and Anthropic HTTP APIs, and an embedded Web UI.

![Qwen4-35B-A3B benchmark on one RTX 5090](bench/results/loopy_qwen4_5090_final.png)

## Quickstart

Requires Rust stable 1.80+, CUDA Toolkit 12.8+ on Linux NVIDIA hosts, or Xcode Command Line Tools on Apple Silicon.

```sh
cargo build --release -p loopy-cli

# Pull a built-in alias or any hf://owner/repo/file.gguf
./target/release/loopy pull qwen4-35b        # NVIDIA CUDA
./target/release/loopy pull gemma4-26b       # Apple Silicon or CUDA

# Start the API server and Web UI on http://127.0.0.1:8080
./target/release/loopy serve qwen4-35b
```

Set `LOOPY_MODELS_DIR` for a custom cache path, `HF_TOKEN` for gated Hugging Face repos, and `--api-key` or `LOOPY_API_KEY` whenever exposing `--host 0.0.0.0`. For Qwen4 on CUDA, `loopy serve` uses the MTP single-user engine at concurrency 1 and switches to continuous batching via `--parallel N` at concurrency 2+.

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

Medians across 5 interleaved rounds with `max_tokens=128`. Full per-prompt tables, precision parity, and caveats live in [bench/results/loopy_qwen4_5090_final.md](bench/results/loopy_qwen4_5090_final.md) and [bench/results/ollama_qwen4_5090.json](bench/results/ollama_qwen4_5090.json).

| Metric | loopy | llama.cpp | Ollama 0.40.21 |
| --- | ---: | ---: | ---: |
| Single-user MTP 4-prompt mean | `504.55 tok/s` | `200.64 tok/s` | `204.63 tok/s` |
| `pp2048` prefill | `14,720.06 tok/s` | `6,957.20 tok/s` | `5,449.29 tok/s` |
| `tg128` raw decode | `315.24 tok/s` | `158.70 tok/s` | `198.49 tok/s` |
| `batch8` aggregate decode | `980.87 tok/s` | `518.66 tok/s` | `331.77 tok/s` |
| `batch16` aggregate decode | `1,373.09 tok/s` | `505.05 tok/s` | `401.96 tok/s` |

Single-user speculative modes match `loopy:off` across all `60/60` runs. Batched greedy parity hits `0/40` and `0/80` failures for `loopy`, compared to `11/40` and `12/80` for `llama.cpp` and `40/40` and `79/80` for Ollama.

### Gemma 4 26B-A4B Q4_0

- **Apple M1 Max** in [bench/results/comparison.md](bench/results/comparison.md): `84.32 tok/s` `short_qa` decode at `0.55 GB` peak host RSS vs `10.78 GB` for llama.cpp, and `147.88 tok/s` `batch8` with `24/24` parity.
- **RTX 5090** in [bench/results/comparison_5090.md](bench/results/comparison_5090.md): `368.10 tok/s` `tg128`, `376.55 tok/s` `short_qa` `loopy:auto`, and `1,217.04 tok/s` `batch16` with `32/32` parity.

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
```

## License

Dual-licensed under [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [SECURITY.md](SECURITY.md).
