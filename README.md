# loopy

`loopy` is a self-hosted LLM inference engine written in Rust, CUDA, and Apple Silicon Metal. It runs GGUF models with zero-copy mmap weight loading, speculative decoding, continuous batching, an OpenAI- and Anthropic-compatible HTTP API, and a single-binary Web UI.

- `Qwen4-35B-A3B` `Q4_K_M` on one RTX 5090 reaches `504.55 tok/s` single-user decode with MTP, `14,720.06 tok/s` `pp2048` prefill, and `1,373.09 tok/s` aggregate batch-16 decode with zero parity loss against greedy single-stream execution.
- `Gemma 4 26B-A4B` `Q4_0` on an Apple M1 Max reaches `84.32 tok/s` single-user decode at `0.55 GB` peak host RSS and `147.88 tok/s` aggregate batch-8 decode.
- `Qwen4-35B-A3B` `IQ2_XS` on a 16 GB Mac mini (M4 Pro VM) reaches `73.8 tok/s` single-user decode with MTP, 1.63x llama.cpp on the same GGUF.
- `Inkling 2 Mini` `UD-IQ3_XXS` on the same Mac mini reaches `37.6 tok/s` with DSpark speculative decoding, 2.7x llama.cpp running the same drafter.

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

### Qwen4-35B-A3B IQ2_XS on an instabox Mac mini (M4 Pro VM)

![Qwen4-35B-A3B IQ2_XS on a Mac mini](bench/results/mac/loopy_qwen4_mac_final.png)

The Metal backend runs `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf` with its built-in MTP head on a macOS VM with 16 GB of RAM. The GPU weights take `11.8 GiB` and are mapped into Metal buffers without a copy. The `10.7 GiB` Q4_0 per-layer embedding table stays in the memory-mapped GGUF, and the CPU gathers its rows for each token while the GPU runs layer 0. The design is in [docs/qwen4_metal_port.md](docs/qwen4_metal_port.md), the speed ceilings in [bench/mac/THEORY.md](bench/mac/THEORY.md), and every experiment, kept or rejected, in [bench/mac/PLAN.md](bench/mac/PLAN.md).

#### Setup

- Box: instabox `macos` template, a macOS 26.6.2 VM on an Apple M4 Pro with 12 vCPUs and 16 GB. The GPU shows up as `Apple Paravirtual device` and reports only `MTLGPUFamilyApple5`. A streaming-read kernel measures about 200 GB/s against the 273 GB/s spec.
- Model: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` at revision `ba0c5c9d`, 24,229,947,680 bytes, sha256 `ba60e8649bc513ef28d8da0b2bd9ed647cfc1dc841cf50ccd442f483f8ea6e54`.
- Wired limit: `sudo sysctl iogpu.wired_limit_mb=14336`. The default gives a 10.9 GiB GPU working set, which holds neither engine's weights. The setting does not survive a reboot.
- llama.cpp: master at `56354d96`, Metal build, with [bench/mac/llama_force_simdgroup.patch](bench/mac/llama_force_simdgroup.patch) applied, run with `GGML_METAL_FORCE_SIMDGROUP=1` and the default mmap load.
- llama.cpp numbers are stored runs from `bench/mac/llama_baseline_mac.sh` and `bench/mac/llama_batch_mac.sh`, taken on the same box the same day with nothing else running. loopy numbers come from `bench/mac/jobs/qwen4_compare.sh` on the committed tree: 5 interleaved rounds, medians, greedy, `128` tokens per prompt.

Full tables are in [comparison_qwen4_mac.md](bench/results/mac/comparison_qwen4_mac.md), raw data in [comparison_qwen4_mac.json](bench/results/mac/comparison_qwen4_mac.json). Earlier runs are kept: [comparison_qwen4_mac_v1.md](bench/results/mac/comparison_qwen4_mac_v1.md) is the first working port, [comparison_qwen4_mac_v2.md](bench/results/mac/comparison_qwen4_mac_v2.md) is the tree before the second decode round, and [comparison_qwen4_mac_v3.md](bench/results/mac/comparison_qwen4_mac_v3.md) the tree before the third.

| Metric | llama.cpp | loopy | vs llama.cpp | 3x llama.cpp | ceiling on this GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp128` prefill tok/s | 268.8 | 502.2 | 1.87x | 806 | |
| `pp512` prefill tok/s | 315.0 | 566.6 | 1.80x | 945 | about 650 to 700 |
| `pp2048` prefill tok/s | 474.3 | 554.9 | 1.17x | 1423 | about 665 |
| `tg128` decode tok/s, no speculation | 43.6 | 59.4 | 1.36x | 131 | 88.7 |
| decode tok/s, no speculation, mean of 4 prompts | 43.7 | 58.3 | 1.33x | 131 | 88.7 |
| decode tok/s with MTP, mean of 4 prompts | 45.3 | 73.8 | 1.63x | 136 | about 87 with today's kernels, about 130 at full bandwidth |
| `long_context` (3029 tokens) TTFT ms | 6861 | 6315 | 1.09x | | |
| `short_qa` (36 tokens) TTFT ms | 528 | 151 | 3.50x | | |
| batch-8 aggregate decode tok/s | 79.1 | 118.6 | 1.50x | 237 | |
| batch-8 end-to-end generation tok/s | 37.7 | 63.7 | 1.69x | | |
| batch-8 mean TTFT ms | 14868 | 4927 | 3.0x | | |
| batch-16 aggregate decode tok/s | 3.6 | 120.9 | 34x | | |
| batch-16 wall time s | 604.9 | 28.4 | 21.3x | | |

llama.cpp's MTP row is its built-in `draft-mtp` with 3 draft tokens, and loopy's is `mtp`. With MTP, loopy decodes `79.9`, `73.3`, `74.6` and `67.4 tok/s` on `short_qa`, `code_refactor`, `long_context` and `story_gen`, accepting `1.90`, `1.77`, `1.92` and `1.69` tokens per verified step. llama.cpp decodes `46.5`, `51.3`, `48.1` and `35.5`. Without speculation loopy decodes `59.3`, `58.8`, `55.9` and `59.1 tok/s` against `43.4` to `44.3` for llama.cpp. The MTP draft head scans a 32768-row shortlist of the output head plus the rows of every token already in the context, and the verify window is queued behind the draft while the CPU encodes the rest. When the draft's own softmax over the head's partial maxima gives it less than 0.3, the step skips the verify and runs a plain 1-token window, which is cheaper than a 2-token window that would probably reject the draft. A wrong or skipped draft only costs time, because the target model still decides every token.

The third decode round took the MTP mean from `67.3` to `71.6 tok/s` and `tg128` from `55.3` to `57.3`. Three changes did it. HC runs split by stream, in one dispatch for windows up to 7 rows. The router's top-k runs inside the MoE gate/up kernel, and decode attention gives each lane one key. And the confidence gate above. Switching each one off in the merged build costs 2.5%, 2.3% and 1.3% of MTP decode. Batch-8 and batch-16 gained 3 to 6% along the way, and prefill did not move.

A fourth round packed the GPU weights into a new layout at load time and split prefill differently (commit `1e3c3cd`). That took the MTP mean to `73.8 tok/s`, `tg128` to `59.4`, `pp512` to `567` and batch-16 to `120.9`. Batch-8 mean TTFT rose from `2427` to `4927 ms` in the same run. The cause is not known yet. The third-round tables are in git history at `32c15ec`.

The 3x target is not met on any throughput metric. The ceilings come from [THEORY.md](bench/mac/THEORY.md):

- Plain decode reads 2.255 GB of weights per token, which caps it at 88.7 tok/s at the measured 200 GB/s. `tg128` runs at 134 GB/s. Small HC and MoE kernels reach only 50 to 100 GB/s, and a token takes about 417 dispatches at 4 to 5 us each.
- MTP with one draft token could reach about 130 tok/s, but only with kernels near the bandwidth limit. A 2-token verify window takes 23.5 ms of GPU time, 1.32x a 17.8 ms decode token, where the bytes alone would allow 1.12x. With every barrier removed (a timing-only knob that gives wrong results) the window still takes 19.2 ms, which caps MTP near 87 tok/s with today's kernels. That bound was 18.5 ms before the third round. The HC kernel now waits inside its own dispatch for windows up to 7 rows, and the knob cannot remove that wait. The weight kernels are bound by instruction issue and per-dispatch latency, not bytes. Every threadgroup shape, dequant layout and unrolling change tried in three rounds was slower, and two encoders do not overlap on the paravirtual GPU. Drafting 2 or 3 tokens loses 10 to 28%, because the second draft is accepted only 20 to 35% of the time, and gating the extra drafts on confidence does not recover it.
- Prefill at 3x `pp512` needs 5.26 TFLOPS on the GEMMs alone, the most a threadgroup-fed `simdgroup_float8x8` GEMM measures on this GPU, with nothing left for dequantization, attention or GDN. 3x `pp2048` needs 7.9 TFLOPS, above the 6.2 TFLOPS register-only peak.
- A batch-8 step takes 66 ms of GPU time at about 0.7 TFLOPS in the per-lane f32 GEMV kernels. MMA tiles would be faster but would change the summation order, and then slots would stop matching single-stream output.

#### Accuracy

`loopy reference --device cpu` is the same f64 reference as in the RTX 5090 section. It ran on the box against the same GGUF and wrote [qwen4_iq2xs_f64_reference.json](bench/results/mac/qwen4_iq2xs_f64_reference.json). `bench/mac/jobs/qwen4_teacher_forced.sh` reran it with each engine's greedy tokens fed back in and wrote [qwen4_iq2xs_f64_teacher_forced.json](bench/results/mac/qwen4_iq2xs_f64_teacher_forced.json). The reference regenerated the same 512 tokens as the stored run. The teacher-forced run was repeated on the tree after the third decode round with the same result.

| Prompt | loopy first divergence | llama.cpp first divergence | loopy teacher-forced agreement | llama.cpp teacher-forced agreement |
| --- | --- | --- | ---: | ---: |
| `short_qa` | step 92 (margin 0.10) | step 92 (margin 0.10) | 127/128 | 126/128 |
| `code_refactor` | none, 128/128 | step 103 (margin 0.38) | 128/128 | 127/128 |
| `long_context` | none, 128/128 | step 113 (margin 0.95) | 128/128 | 127/128 |
| `story_gen` | step 107 (margin 0.005) | step 11 (margin 0.09) | 126/128 | 114/128 |

loopy agrees with the reference on 509 of 512 teacher-forced steps and llama.cpp on 494. Two of loopy's three misses are near-ties: on `short_qa` both engines pick the same rank-2 token at step 92, and on `story_gen` the reference prefers its token by 0.005 logits. The third is step 120 of `story_gen`, 13 tokens after the near-tie, with a gap of 0.95. llama.cpp misses 14 steps on `story_gen`, five of them by more than 0.5 logits.

What the accuracy work guarantees:

- Decode, MTP verify and batch steps keep f32 activations against exact integer weights and accumulate in f32. No weight is requantized.
- `mtp` and `auto` emit exactly the tokens `off` emits on every prompt. The 2 to 16 token verify kernels repeat the 1-token decode arithmetic bit for bit, which the `qwen4_quant_test` and `qwen4_ops_test` kernel suites check.
- Every batch-8 and batch-16 slot in all 5 rounds matches loopy's single-stream output, 40 of 40 and 80 of 80 slots. That rules out MMA tiles for batch decode, since they would change the summation order.
- Prefill uses `simdgroup_float8x8` MMA tiles with f32 inputs. A prefill change that moved a near-tie had to keep teacher-forced agreement from dropping; one that cost 2 steps was rejected even though it was 10% faster at 40 tokens.

#### Fairness notes

- Stock llama.cpp sees `MTLGPUFamilyApple5` on the paravirtual GPU and turns off simdgroup reductions and matrices, so most ops fall back to the CPU: 28.8 tok/s at pp128 and 3.95 tok/s at tg32. The 7-line patch opts back in when `GGML_METAL_FORCE_SIMDGROUP=1` is set. Without it loopy would win by more than 10x, and the comparison would mean nothing.
- llama.cpp batch runs give each slot 4096 tokens of context. At 8192 per slot, batch 8 swapped down to 40.4 tok/s and batch 16 timed out. Even at 4096, batch 16 swaps 5.2 GB and crawls at 3.6 tok/s, so the batch-16 ratio measures memory pressure, not kernels.
- The batch bench sends each of its 4 prompts to 2 slots at batch 8 and to 4 slots at batch 16. With `LOOPY_QWEN4_BATCH_SHARE` on by default, loopy prefills an identical prompt once and copies the slot state. That is where most of its batch TTFT and end-to-end lead comes from. With sharing off, loopy's batch-8 end-to-end generation is 37.9 tok/s against llama.cpp's 37.7, and batch-16 is 40.7. Aggregate decode does not depend on it.
- The 16 GB box cannot keep the GPU weights and the 10.7 GiB PLE table in RAM at once, so pages evict each other. With `LOOPY_BENCH_WARM=1`, loopy runs every timed case once untimed first, and llama-bench does its own warmup run. Before the synthetic decode cases got that warm pass, `tg128` measured 49.6 to 50.4 tok/s in rounds that followed the prompt suite against 55.4 now. `pp2048` still dipped to 455.5 and 487.9 tok/s in two of the 5 rounds. Its median is 547.8.
- The llama.cpp `pp128` median is 268.8 tok/s. Its mean, 301.1, is pulled up by one 421 tok/s sample of 5.
- loopy's synthetic `tg128` decodes greedy tokens from a seed, so it reads new PLE rows for each token. llama-bench's `tg128` decodes the same token over and over.

Reproduce on the instabox Mac VM. Every job that touches the GPU takes the box-wide lock in `bench/mac/gpu_lock.sh`. instabox caps `exec` at 600 s, so the long jobs run detached. Start each one after the previous one has written its exit line to `~/logs`. Two model loads on 16 GB evict each other's pages and spoil both timings.

```sh
export LOOPY_REMOTE_REPO=loopy
scripts/instabox_mac.sh up
scripts/instabox_mac.sh sync
scripts/instabox_mac.sh setup    # rustup, llama.cpp 56354d96 with the patch, the GGUF
scripts/instabox_mac.sh exec 'sudo sysctl iogpu.wired_limit_mb=14336'
scripts/instabox_mac.sh build
scripts/instabox_mac.sh exec 'cd ~/loopy && nohup bash bench/mac/llama_baseline_mac.sh > ~/logs/llama.log 2>&1 &'
scripts/instabox_mac.sh exec 'cd ~/loopy && nohup bash bench/mac/llama_batch_mac.sh > ~/logs/llama_batch.log 2>&1 &'
scripts/instabox_mac.sh exec 'cd ~/loopy && nohup bash bench/mac/qwen4_f64_reference.sh > ~/logs/ref.log 2>&1 &'
scripts/instabox_mac.sh exec 'source ~/.cargo/env; cd ~/loopy && cargo test -p loopy-metal --release --test qwen4_quant_test --test qwen4_ops_test --no-run'
scripts/instabox_mac.sh exec 'cd ~/loopy && bash bench/mac/jobs/eng_kernel_tests.sh'
scripts/instabox_mac.sh exec 'cd ~/loopy && nohup bash bench/mac/jobs/qwen4_compare.sh 5 > ~/logs/compare.log 2>&1 &'
scripts/instabox_mac.sh exec 'cd ~/loopy && nohup bash bench/mac/jobs/qwen4_teacher_forced.sh > ~/logs/tf.log 2>&1 &'
scripts/instabox_mac.sh pull bench/results/mac/comparison_qwen4_mac.md bench/results/mac/comparison_qwen4_mac.json \
  bench/results/mac/qwen4_iq2xs_f64_teacher_forced.json
```

`llama_baseline_mac.sh` also runs batch 8 and 16 at 8192 tokens per slot, which swap; the comparison reads the 4096-per-slot files that `llama_batch_mac.sh` writes. The f64 reference takes about 30 to 45 minutes on the CPU, most of it the 3029-token `long_context` prefill. The comparison takes about 20 minutes, and the teacher-forced run about 30.

### Inkling 2 Mini UD-IQ3_XXS on the same Mac mini

![Inkling 2 Mini on a Mac mini](bench/results/mac/loopy_inkling2_mac_final.png)

The Metal backend also runs `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11,663,310,784 bytes, from `unsloth/Inkling-2-Mini-GGUF`) on the same VM, with the 504 MB `dspark-Inkling-2-Mini-Q8_0.gguf` drafter for speculative decoding (`--assistant`). Inkling 2 Mini has 26B parameters with 4.9B active per token. The model is described in [docs/inkling2_mini_spec.md](docs/inkling2_mini_spec.md). llama.cpp is the same patched `56354d96` build as above.

loopy numbers come from `bench/mac/jobs/inkling2_compare.sh`: 5 interleaved rounds, medians, greedy, 128 tokens per prompt. Tables are in [comparison_inkling2_mac_dspark.md](bench/results/mac/comparison_inkling2_mac_dspark.md) and [comparison_inkling2_mac_dspark_batch16.md](bench/results/mac/comparison_inkling2_mac_dspark_batch16.md). llama.cpp prefill and batch-8 are stored runs from `bench/mac/llama_inkling2_baseline_mac.sh`. llama.cpp decode, plain and with `--spec-type draft-dspark`, comes from 3 runs of `bench/run_llama_baseline.py --dspark` on the same prompts ([llama_inkling2_mac_dspark_r1.json](bench/results/mac/llama_inkling2_mac_dspark_r1.json) to `_r3`), medians per prompt. Both engines draft at most 3 tokens per step.

| Metric | llama.cpp | loopy | vs llama.cpp |
| --- | ---: | ---: | ---: |
| decode tok/s with DSpark, mean of 4 prompts | 14.1 | 37.6 | 2.7x |
| decode tok/s, no speculation, mean of 4 prompts | 7.6 | 31.9 | 4.2x |
| `tg128` decode tok/s | 9.1 | 33.7 | 3.7x |
| `pp512` prefill tok/s | 259.8 | 350.3 | 1.35x |
| `pp2048` prefill tok/s | 229.2 | 335.4 | 1.46x |
| batch-8 aggregate decode tok/s | 2.4 | 70.3 | 29.8x |
| batch-16 aggregate decode tok/s | not run | 80.8 | |

With DSpark loopy decodes `37.5`, `35.7`, `41.0` and `36.4 tok/s` on `short_qa`, `code_refactor`, `long_context` and `story_gen`, against `33.4`, `31.2`, `29.7` and `33.3` without it. llama.cpp decodes `15.5`, `12.6`, `13.6` and `14.7` with DSpark. DSpark gains loopy 18% and llama.cpp 85%. llama.cpp's plain decode is slow on this VM, so a verify window costs it little more than one token. loopy's plain decode already reads about 108 GB/s, so each extra verified token costs it more.

- `tg128` runs at about 108 GB/s of the 200 GB/s this GPU streams.
- llama.cpp holds 12.4 to 14.0 GB resident in single-stream runs and 13.9 GB at batch 8, where it swaps. The batch-8 ratio measures memory pressure, not kernels. loopy batch 16 peaks at 3.1 GB RSS with no swap growth.

Accuracy:

- DSpark tokens equal plain loopy tokens on every prompt in all 5 rounds, 2560 of 2560. A draft only decides how many tokens one verify window checks.
- Batch-8 and batch-16 slots match single-stream, 40 of 40 and 80 of 80.
- An f64 CPU reference ([inkling2_f64_reference.json](bench/results/mac/inkling2_f64_reference.json), from `bench/mac/inkling2_f64_reference.sh`) covers all 128 greedy tokens of each prompt. loopy matches it on `short_qa`, `long_context` and `story_gen`, plain and with DSpark. On `code_refactor` it leaves the reference at token 84, where the reference's top two logits differ by 0.03.
- llama.cpp leaves the reference on every prompt: at token 80 of `short_qa`, 63 of `code_refactor`, 110 of `long_context` and 25 of `story_gen`. The reference's top-two margins at those steps are 0.00, 0.15, 0.12 and 0.02, so each is a near-tie that fp16 rounding can flip.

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
