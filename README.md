# loopy

`loopy` is a self-hosted LLM inference engine written in Rust, CUDA, and Apple Silicon Metal. It runs GGUF models with zero-copy mmap weight loading, speculative decoding, continuous batching, an OpenAI- and Anthropic-compatible HTTP API, and a single-binary Web UI.

- `Qwen4-35B-A3B` `Q4_K_M` on one RTX 5090 reaches `504.55 tok/s` single-user decode with MTP, `14,720.06 tok/s` `pp2048` prefill, and `1,373.09 tok/s` aggregate batch-16 decode with zero parity loss against greedy single-stream execution.
- `Gemma 4 26B-A4B` `Q4_0` on an Apple M1 Max reaches `84.32 tok/s` single-user decode at `0.55 GB` peak host RSS and `147.88 tok/s` aggregate batch-8 decode.

![Qwen4-35B-A3B benchmark on one RTX 5090](bench/results/loopy_qwen4_5090_final.png)

## Quickstart

### Build and download a model

Requirements: Rust stable 1.80 or newer, CUDA Toolkit 12.8+ on Linux NVIDIA hosts, or Xcode Command Line Tools on Apple Silicon macOS.

```sh
cargo build --release -p loopy-cli
```

Download a built-in model alias or any Hugging Face GGUF file into `~/.cache/loopy/models`:

```sh
# NVIDIA CUDA hosts (Qwen4-35B-A3B Q4_K_M)
./target/release/loopy pull qwen4-35b

# Apple Silicon Mac hosts (Gemma 4 26B-A4B Q4_0 + optional MTP head)
./target/release/loopy pull gemma4-26b
./target/release/loopy pull gemma4-26b-mtp

# Or any Hugging Face GGUF URI
./target/release/loopy pull hf://owner/repo/model.gguf
```

Check what is in the cache with `./target/release/loopy models`. Export `LOOPY_MODELS_DIR` to store models in a custom directory, or export `HF_TOKEN` when pulling gated Hugging Face weights.

### Start the self-hosted server and Web UI

```sh
./target/release/loopy serve qwen4-35b --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` in a browser to use the built-in Chat UI, parameter drawer, live tok/s and TTFT badges, API Connect code snippets, and server telemetry view.

![loopy embedded Web UI](docs/web_ui.png)

Pass `--api-key` or set `LOOPY_API_KEY` when exposing `loopy serve` on a network interface:

```sh
LOOPY_API_KEY="replace-with-a-secret" ./target/release/loopy serve qwen4-35b \
  --host 0.0.0.0 \
  --port 8080 \
  --parallel 8 \
  --ctx-size 16384
```

For Qwen4 on CUDA, `loopy serve` switches between the MTP single-user engine at concurrency 1 and continuous batching via `--parallel N` when 2 or more concurrent requests arrive.

## Docker

`Dockerfile` compiles a multi-architecture CUDA `12.8` binary using `LOOPY_CUDA_ARCHS=80,86,89,90,120` across Ampere, Ada, Hopper, and Blackwell GPUs, then packages it onto `nvidia/cuda:12.8.0-runtime-ubuntu24.04` as a non-root user with `/ready` health checks.

```sh
mkdir -p ./models
docker compose up --build
```

Download weights into `./models` beforehand, or run a one-off pull into the volume:

```sh
docker compose run --rm loopy pull qwen4-35b
```

Configure `LOOPY_PORT`, `LOOPY_MODEL`, `LOOPY_PARALLEL`, `LOOPY_CTX_SIZE`, `LOOPY_API_KEY`, and `LOOPY_CUDA_ARCHS` via environment variables or a `.env` file.

## API usage

Every endpoint honors OpenAI Bearer tokens or `x-api-key` headers whenever `--api-key` or `LOOPY_API_KEY` is configured. Public operational endpoints remain readable without credentials so load balancers and health probes work out of the box.

| Route | Auth when locked | Purpose |
| --- | --- | --- |
| `GET /` and `GET /assets/*` | Public | Embedded Web UI and static scripts |
| `GET /health` | Public | Loaded model metadata, backend, and readiness state |
| `GET /ready` | Public | Returns HTTP `200` when serving, `503` during graceful shutdown |
| `GET /v1/status` | Protected | Live active slots, queue depth, token totals, mean TTFT and decode speed |
| `GET /metrics` | Protected | Prometheus metrics exposition |
| `GET /v1/models` and `GET /v1/models/{id}` | Protected | OpenAI model discovery |
| `POST /v1/chat/completions` | Protected | OpenAI Chat Completions with SSE streaming, tool calling, `reasoning_effort`, and penalties |
| `POST /v1/completions` | Protected | Raw OpenAI text completions with streaming and non-streaming modes |
| `POST /v1/messages` | Protected | Anthropic Messages API with `thinking`, `text`, and `tool_use` SSE blocks |

### Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="qwen4-35b",
    messages=[{"role": "user", "content": "What is the weather in Tokyo?"}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current conditions for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ],
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message)
```

### Anthropic SDK

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="not-needed")

msg = client.messages.create(
    model="qwen4-35b",
    max_tokens=256,
    messages=[{"role": "user", "content": "Summarize how speculative decoding works."}],
)
print(msg.content)
```

## Benchmarks

### Qwen4-35B-A3B Q4_K_M on one RTX 5090

Full report: [bench/results/loopy_qwen4_5090_final.md](bench/results/loopy_qwen4_5090_final.md). Numbers are medians across 5 interleaved rounds with `max_tokens=128`.

| Metric | loopy | llama.cpp | Ollama 0.40.21 |
| --- | ---: | ---: | ---: |
| Single-user MTP 4-prompt mean | `504.55 tok/s` | `200.64 tok/s` | `204.63 tok/s` |
| `short_qa` MTP decode | `534.32 tok/s` | `193.36 tok/s` | `195.03 tok/s` |
| `code_refactor` MTP decode | `494.56 tok/s` | `230.44 tok/s` | `232.27 tok/s` |
| `long_context` MTP decode | `549.16 tok/s` | `219.20 tok/s` | `227.96 tok/s` |
| `story_gen` MTP decode | `440.15 tok/s` | `159.57 tok/s` | `163.27 tok/s` |
| `pp128` prefill | `6,824.91 tok/s` | `2,589.58 tok/s` | `1,872.77 tok/s` |
| `pp512` prefill | `11,531.10 tok/s` | `6,348.11 tok/s` | `3,808.56 tok/s` |
| `pp2048` prefill | `14,720.06 tok/s` | `6,957.20 tok/s` | `5,449.29 tok/s` |
| `tg128` raw decode | `315.24 tok/s` | `158.70 tok/s` | `198.49 tok/s` |
| `tg256` raw decode | `316.38 tok/s` | `190.08 tok/s` | `N/A` |
| `batch8` aggregate decode | `980.87 tok/s` | `518.66 tok/s` | `331.77 tok/s` |
| `batch16` aggregate decode | `1,373.09 tok/s` | `505.05 tok/s` | `401.96 tok/s` |

`loopy:auto` averages `504.45 tok/s` across the 4 prompts. `llama.cpp` MTP runs `llama:draft-mtp`, and Ollama numbers come from `Ollama 0.40.21` with `draft_num_predict=3` in [bench/results/ollama_qwen4_5090.json](bench/results/ollama_qwen4_5090.json). Batched greedy parity shows `0/40` and `0/80` slot failures for `loopy`, compared to `11/40` and `12/80` for `llama.cpp` and `40/40` and `79/80` for Ollama.

Correctness and parity in [bench/results/loopy_qwen4_5090_final.md](bench/results/loopy_qwen4_5090_final.md):

- Single-user speculative modes `suffix`, `mtp`, and `auto` match `loopy:off` bit for bit across all 60 runs and all 128 tokens per run.
- Batched continuous serving preserves greedy parity across all 40 batch-8 slots and all 80 batch-16 slots (`FAIL 0/40` and `FAIL 0/80`).
- Decode, verify, MoE, and LM-head kernels keep activations in `f32` against integer weights with one `fmaf` per quant block.
- PDL kernels issue weight loads early and guard every read of previous kernel output with `loopy_ld_act` after `griddepcontrol.wait`. `scripts/pdl_sass_scan.py` checks compiled SASS against that rule.

Known Qwen4 caveats noted in [bench/results/loopy_qwen4_5090_final.md](bench/results/loopy_qwen4_5090_final.md):

- On `code_refactor`, batched prefill picks a different first token from the f64 reference where the reference margin is `0.73`. Setting `LOOPY_QWEN4_DENSE_CUBLAS=1` matches that token at lower prefill speed.
- The KV cache uses `f16` whereas the reference stores `f32`.

Reproduce on an Instabox RTX 5090:

```sh
scripts/instabox_5090.sh up
scripts/instabox_5090.sh sync
scripts/instabox_5090.sh setup-qwen4
scripts/instabox_5090.sh test-qwen4 --real
scripts/instabox_5090.sh bench-qwen4
scripts/instabox_5090.sh pull
python3 scripts/render_qwen4_chart.py
```

### Gemma 4 26B-A4B Q4_0 on Apple M1 Max and RTX 5090

Verified M1 Max and RTX 5090 comparison tables live in [bench/results/comparison.md](bench/results/comparison.md) and [bench/results/comparison_5090.md](bench/results/comparison_5090.md).

- Apple M1 Max results in `bench/results/comparison.md`: `loopy` delivers `81.07 tok/s` on `tg128` vs `69.62 tok/s` for llama.cpp, `84.32 tok/s` on `short_qa` `loopy:off` at `0.55 GB` peak host RSS vs `10.78 GB` for llama.cpp, and `147.88 tok/s` aggregate decode on `loopy:batch8` with `24/24` slot parity vs `93.76 tok/s` and `23/24` mismatches for llama.cpp.
- RTX 5090 results in `bench/results/comparison_5090.md`: `loopy` delivers `368.10 tok/s` on `tg128`, `376.55 tok/s` on `short_qa` `loopy:auto`, `665.18 tok/s` aggregate decode on `loopy:batch8` with `16/16` parity, and `1,217.04 tok/s` aggregate decode on `loopy:batch16` with `32/32` parity.

## CLI reference

- `loopy pull <source>`: downloads `qwen4-35b`, `gemma4-26b`, `gemma4-26b-q2k`, `gemma4-26b-mtp`, `hf://owner/repo/file.gguf`, or direct URLs via resumable `curl` transfers with GGUF header validation. Supports `--dir`, `--filename`, `--force`, and `--dry-run`.
- `loopy models`: lists cached `.gguf` and `.lpack` files plus built-in catalog status. Pass `--json` for machine output.
- `loopy serve <model>`: starts the HTTP API and Web UI. Supports `--host`, `--port`, `--model-alias`, `--ctx-size`, `--max-tokens`, `--parallel` or `--batch`, `--api-key`, `--cors-origin`, `--max-queue`, `--timeout-secs`, `--default-reasoning-effort`, `--no-ui`, `--spec`, `--draft-len`, `--draft-conf`, `--draft-shortlist`, `--fp16-acc`, `--no-pack`, and `--assistant`.
- `loopy run --model <model>`: runs one-shot generation or interactive `--chat` with KV prefix reuse. Supports `--prompt`, `--prompt-file`, piped stdin, `--chat-template`, `--system`, sampling flags, and `--dump-tokens-json`.
- `loopy inspect <model>`: prints model architecture, parameter breakdown, quantization histogram, hardware bandwidth ceiling, and KV memory estimates. Supports `--ctx-len` and `--json`.
- `loopy pack <model>`: prebuilds or inspects a 16 KiB aligned `.loopy-pack` cache under `~/.cache/loopy/packs/`. Supports `--output`, `--force`, `--inspect`, and `--json`.
- `loopy bench --model <model>`: measures synthetic `pp*`/`tg*`, prompt suite, and concurrent batch throughput with greedy parity checks.
- `loopy compare`: captures or displays side-by-side comparison reports against `llama.cpp`.
- `loopy reference`: runs high-precision `f64` reference token and margin dumps on CPU or CUDA via `--device gpu`.

## Architecture and crate layout

- `crates/loopy-gguf`: zero-copy `mmap` GGUF v3 parser, `LoopyPack` 16 KiB aligned `.lpack` builder/reader, GGML dequantizers, BPE and SentencePiece tokenizers with tag preservation, and OpenAI/Anthropic prompt formatters.
- `crates/loopy-core`: model configuration parser, CPU FP32/FP64 reference pass, greedy and penalized `Sampler`, `SuffixDrafter`, and `DraftShortlist`.
- `crates/loopy-metal`: runtime-compiled Metal compute shaders for Apple Silicon quantized GEMV, grouped MoE dispatch, Flash-Decoding, tiled prefill, shortlist LM head, and two-stage argmax.
- `crates/loopy-cuda`: ahead-of-time multi-architecture `nvcc` CUDA kernels built via `LOOPY_CUDA_ARCHS` with runtime Hopper and Blackwell PDL detection in `loopy_pdl_enabled`.
- `crates/loopy-engine`: `Gemma4Engine`, `BatchGemma4Engine`, `CudaQwen4Engine` with built-in MTP speculative decoding, `BatchQwen4Engine` continuous batching via `step_batch` and `step_batch_logits`, and GPU profiler.
- `crates/loopy-cli`: `loopy` binary, `axum` server, hybrid Qwen4 scheduler, model cache manager, embedded Web UI under `crates/loopy-cli/web/`, and benchmark runner.

## Tests

Run the local workspace tests and Web UI checks:

```sh
cargo test --workspace -- --test-threads=1
cargo clippy --workspace --all-targets -- -D warnings
node --check crates/loopy-cli/web/markdown.js crates/loopy-cli/web/app.js
node --test scripts/test_web_ui.mjs
```

On NVIDIA Linux hosts, run CUDA parity tests and the live server integration suite:

```sh
python3 scripts/pdl_sass_scan.py target/release/build/loopy-cuda-*/out --arch sm_120 --suspects
cargo test --release -p loopy-engine --test qwen4_cuda_tests -- --test-threads=1
python3 scripts/test_serve_e2e.py --base-url http://127.0.0.1:18080 --api-key "$LOOPY_API_KEY"
```

## License and contributing

`loopy` is dual-licensed under [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request, [CHANGELOG.md](CHANGELOG.md) for release notes, and [SECURITY.md](SECURITY.md) for deployment guidance and vulnerability reporting.
