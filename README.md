# loopy

`loopy` is a Rust and Metal inference engine for Gemma models on Apple Silicon. It runs Gemma 4 26B A4B MoE, its 4-layer MTP assistant model, and Q2_K quants from GGUF files or automatic 16 KiB page-aligned `.loopy-pack` caches with zero-copy unified memory mappings, grouped Metal MoE kernels, speculative decoding, and continuous batching. A CUDA backend runs Qwen4-35B-A3B on an NVIDIA RTX 5090; see [Qwen4-35B-A3B on NVIDIA RTX 5090](#qwen4-35b-a3b-on-nvidia-rtx-5090). The Metal backend runs its IQ2_XS quant on a 16 GB Mac VM; see [Qwen4-35B-A3B IQ2_XS on an instabox Mac mini (M4 Pro VM)](#qwen4-35b-a3b-iq2_xs-on-an-instabox-mac-mini-m4-pro-vm).

## Memory bandwidth and batch physics

Gemma 4 26B A4B holds `25.233B` total parameters and activates `3.823B` parameters per token, moving `2.22 GiB` of active Q4_0 weights on each single-stream decode step. An Apple M1 Max has `400 GB/s` of unified memory bandwidth, which sets the theoretical single-stream decode ceiling reported by `loopy inspect` at `168.1 tok/s`.

Single-stream decode stalls on weight bandwidth. Concurrent batching changes the balance by reading shared dense attention weights, shared MLP weights, and the LM head once per batch step across active slots, while active MoE experts fan out across the slots. At batch `8` and batch `16`, aggregate decode throughput reaches `147.88` and `150.72 tok/s`, up from `81.07 tok/s` single-stream.

## Benchmarks on Apple M1 Max

Single-stream Q4_0, concurrent batch-8, and Turbo Q2_K numbers come from 3 interleaved rounds of `python3 bench/compare.py --v2 --rounds 3 --skip-build --loopy-bin ./target/release/loopy` on a MacBook Pro with Apple M1 Max, 32 GB unified memory, 32 GPU cores, and `400 GB/s` memory bandwidth. Every run uses greedy decoding, temperature `0.0`, `128` generated tokens per prompt, and native speculative defaults of `K_max=6` for `loopy:mtp` and `loopy:auto`, `suffix=4` for `loopy:suffix`, and `3` for `llama.cpp`. Solo batch-16 numbers come from 3 rounds of `loopy bench --batch 16` against `bench/prompts.json`. Full tables and raw round metrics live in [comparison.md](bench/results/comparison.md), [comparison.json](bench/results/comparison.json), and [loopy_batch16.json](bench/results/loopy_batch16.json).

### Synthetic Q4_0 throughput

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 644.54 | 449.47 | 0.70x | 198.59 | 284.78 | 3.8 |
| `pp512` | 901.60 | 551.41 | 0.61x | 567.88 | 928.53 | 1.7 |
| `pp2048` | 781.15 | 506.74 | 0.65x | 2621.78 | 4041.49 | 1.3 |
| `tg128` | 69.62 | 81.07 | 1.16x | 1838.67 | 1578.95 | 206.5 |
| `tg256` | 68.90 | 80.37 | 1.17x | 3715.71 | 3185.15 | 205.6 |

`loopy:off` runs `1.16x` faster than `llama.cpp` on `tg128` and `1.17x` faster on `tg256`, sustaining over `205 GB/s` of effective weight bandwidth. Prompt prefill currently runs at `0.61x` to `0.70x` of `llama.cpp` across `pp128`, `pp512`, and `pp2048`.

### End-to-end Q4_0 prompt suite

| Prompt | Engine and mode | Prompt toks | TTFT ms | Prefill tok/s | Decode tok/s | Mean accept | Accept rate | Peak RSS GB | Greedy parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short_qa` | `llama:none` | 40 | 155.3 | 263.4 | 68.05 | 1.00 | 0.0% | 10.78 | PASS 128/128 |
| `short_qa` | `loopy:off` | 40 | 227.5 | 175.9 | 84.32 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `short_qa` | `llama:ngram-simple` | 40 | 154.5 | 266.4 | 67.23 | 1.00 | 0.0% | 10.50 | PASS 128/128 |
| `short_qa` | `loopy:suffix` | 40 | 229.6 | 174.3 | 72.93 | 1.13 | 24.2% | 0.57 | PASS 128/128 |
| `short_qa` | `llama:draft-mtp` | 40 | 154.7 | 263.2 | 64.08 | 2.61 | 55.2% | 10.88 | PASS 128/128 |
| `short_qa` | `loopy:mtp` | 40 | 230.0 | 174.0 | 77.73 | 2.70 | 47.1% | 1.28 | PASS 128/128 |
| `short_qa` | `loopy:auto` | 40 | 234.7 | 170.5 | 84.09 | 2.59 | 54.5% | 1.57 | PASS 128/128 |
| `code_refactor` | `llama:none` | 638 | 843.7 | 764.0 | 66.84 | 1.00 | 0.0% | 10.99 | PASS 128/128 |
| `code_refactor` | `loopy:off` | 638 | 1359.0 | 469.5 | 79.73 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `code_refactor` | `llama:ngram-simple` | 638 | 843.9 | 763.0 | 71.74 | 1.19 | 44.4% | 10.76 | PASS 128/128 |
| `code_refactor` | `loopy:suffix` | 638 | 1351.0 | 472.3 | 74.72 | 1.41 | 43.5% | 0.57 | PASS 128/128 |
| `code_refactor` | `llama:draft-mtp` | 638 | 846.3 | 760.2 | 60.56 | 2.61 | 55.2% | 11.10 | PASS 128/128 |
| `code_refactor` | `loopy:mtp` | 638 | 1347.4 | 473.6 | 67.12 | 2.49 | 45.8% | 1.28 | PASS 128/128 |
| `code_refactor` | `loopy:auto` | 638 | 1343.3 | 475.0 | 79.17 | 1.76 | 61.8% | 1.58 | PASS 128/128 |
| `long_context` | `llama:none` | 2049 | 2761.5 | 749.1 | 62.73 | 1.00 | 0.0% | 11.60 | PASS 128/128 |
| `long_context` | `loopy:off` | 2049 | 4502.8 | 455.1 | 75.75 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `long_context` | `llama:ngram-simple` | 2049 | 2729.8 | 758.3 | 56.53 | 1.02 | 3.4% | 11.37 | PASS 128/128 |
| `long_context` | `loopy:suffix` | 2049 | 4475.2 | 457.9 | 55.78 | 1.26 | 20.0% | 0.57 | FAIL 125/128 @6 1868!=6531 |
| `long_context` | `llama:draft-mtp` | 2049 | 2761.2 | 748.1 | 65.71 | 2.91 | 65.6% | 11.70 | PASS 128/128 |
| `long_context` | `loopy:mtp` | 2049 | 4482.4 | 457.2 | 72.73 | 3.43 | 58.8% | 1.28 | FAIL 125/128 @6 1868!=6531 |
| `long_context` | `loopy:auto` | 2049 | 4410.0 | 464.7 | 75.21 | 1.81 | 66.3% | 1.58 | FAIL 125/128 @6 1868!=6531 |
| `story_gen` | `llama:none` | 51 | 181.7 | 330.4 | 67.24 | 1.00 | 0.0% | 11.85 | PASS 128/128 |
| `story_gen` | `loopy:off` | 51 | 213.2 | 239.4 | 83.80 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `story_gen` | `llama:ngram-simple` | 51 | 181.0 | 332.5 | 66.53 | 1.00 | 0.0% | 11.62 | PASS 128/128 |
| `story_gen` | `loopy:suffix` | 51 | 209.8 | 243.2 | 73.35 | 1.01 | 4.2% | 0.57 | PASS 128/128 |
| `story_gen` | `llama:draft-mtp` | 51 | 185.1 | 331.5 | 41.78 | 1.71 | 24.3% | 11.96 | PASS 128/128 |
| `story_gen` | `loopy:mtp` | 51 | 210.0 | 243.0 | 66.16 | 1.69 | 40.0% | 1.28 | PASS 128/128 |
| `story_gen` | `loopy:auto` | 51 | 205.1 | 248.8 | 77.69 | 1.27 | 47.4% | 1.58 | PASS 128/128 |

`loopy:off` beats `llama:none` on every prompt, scoring `75.75` to `84.32 tok/s` versus `62.73` to `68.05 tok/s`, and passes `128/128` greedy token parity on all four prompts. `loopy:mtp` also beats `llama:draft-mtp` on all four prompts, and `loopy:auto` paces MTP drafting with an acceptance gate and dynamic `16384`-token vocabulary shortlist to hold `75.21` to `84.09 tok/s`. Under `loopy:suffix`, `loopy:mtp`, and `loopy:auto`, `short_qa`, `code_refactor`, and `story_gen` match `128/128`, whereas `long_context` flips at token index `6` from a `0.011` logit near-tie and matches `125/128`.

`loopy` keeps Peak RSS between `0.55` and `1.58 GB` versus `10.50` to `11.96 GB` for `llama-server`, because `loopy` maps 16 KiB page-aligned `.loopy-pack` weights into Metal via `newBufferWithBytesNoCopy` and `MTLResidencySet` instead of copying them into anonymous process memory.

### Concurrent batch-8 and solo batch-16

| Engine | Slots | Total wall ms | Aggregate decode tok/s | E2E gen tok/s | Aggregate total tok/s | Per-stream decode tok/s | Mean TTFT ms | Eff GB/s | Peak RSS GB | Slot parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 13878.6 | 93.76 | 73.78 | 474.11 | 11.72 | 5000.1 | N/A | 14.64 | FAIL 23/24 |
| `loopy:batch8` | 8 | 19432.1 | 147.88 | 52.70 | 338.62 | 18.48 | 6675.9 | 21.0 | 1.32 | PASS 24/24 |
| `loopy:batch16` solo | 16 | 39296.8 | 150.72 | 52.12 | 334.89 | 9.42 | 13395.0 | - | 6.08 | PASS 48/48 |

At 8 concurrent slots, `loopy:batch8` generates `147.88 tok/s` aggregate decode versus `93.76 tok/s` for `llama-server -np 8`, a `1.58x` decode speedup at `1.32 GB` versus `14.64 GB` Peak RSS, and passes greedy parity on `24/24` slots versus `23/24` for `llama:np8`. `llama:np8` finishes in less total wall time, `13878.6 ms` versus `19432.1 ms`, because its batched prompt prefill is faster. In 3 solo batch-16 rounds totaling `11112` prompt tokens and `2048` generated tokens per round, `loopy:batch16` delivers `150.72 tok/s` aggregate decode, `334.89 tok/s` aggregate total throughput, `6.08 GB` Peak RSS, and `48/48` slot parity at `128/128`.

### Turbo Q2_K synthetic throughput

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 631.95 | 333.72 | 0.53x | 202.55 | 383.56 | 3.6 |
| `pp512` | 853.19 | 440.39 | 0.52x | 600.10 | 1162.60 | 1.6 |
| `pp2048` | 603.38 | 406.49 | 0.67x | 3394.21 | 5038.24 | 1.3 |
| `tg128` | 64.33 | 59.82 | 0.93x | 1989.73 | 2139.79 | 144.9 |
| `tg256` | 63.97 | 58.33 | 0.91x | 4002.09 | 4388.68 | 141.1 |

### Turbo Q2_K end-to-end prompt suite

| Prompt | Engine and mode | Prompt toks | TTFT ms | Prefill tok/s | Decode tok/s | Mean accept | Accept rate | Peak RSS GB | Greedy parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short_qa` | `llama:none` | 40 | 164.6 | 248.1 | 61.71 | 1.00 | 0.0% | 11.67 | PASS 128/128 |
| `short_qa` | `loopy:off` | 40 | 289.1 | 138.4 | 61.59 | 1.00 | 0.0% | 0.80 | FAIL 118/128 @118 562!=609 |
| `short_qa` | `llama:draft-mtp` | 40 | 162.0 | 250.7 | 63.39 | 2.72 | 60.9% | 12.23 | FAIL 118/128 @118 562!=609 |
| `short_qa` | `loopy:mtp` | 40 | 290.8 | 137.6 | 49.45 | 2.76 | 51.9% | 1.57 | FAIL 118/128 @118 562!=609 |
| `short_qa` | `loopy:auto` | 40 | 285.1 | 140.3 | 67.25 | 1.79 | 80.0% | 1.58 | FAIL 118/128 @118 562!=609 |
| `code_refactor` | `llama:none` | 638 | 869.8 | 739.1 | 60.68 | 1.00 | 0.0% | 11.88 | PASS 128/128 |
| `code_refactor` | `loopy:off` | 638 | 1603.9 | 397.8 | 60.02 | 1.00 | 0.0% | 0.80 | PASS 128/128 |
| `code_refactor` | `llama:draft-mtp` | 638 | 873.7 | 737.0 | 65.88 | 3.05 | 71.1% | 12.44 | FAIL 24/128 @23 4144!=12986 |
| `code_refactor` | `loopy:mtp` | 638 | 1602.2 | 398.2 | 52.83 | 3.85 | 61.4% | 1.57 | PASS 128/128 |
| `code_refactor` | `loopy:auto` | 638 | 1594.6 | 400.2 | 57.73 | 1.90 | 62.5% | 1.58 | PASS 128/128 |
| `long_context` | `llama:none` | 2049 | 3789.3 | 544.1 | 58.64 | 1.00 | 0.0% | 12.48 | PASS 128/128 |
| `long_context` | `loopy:off` | 2049 | 5501.6 | 372.5 | 57.68 | 1.00 | 0.0% | 0.80 | PASS 128/128 |
| `long_context` | `llama:draft-mtp` | 2049 | 3717.7 | 554.8 | 73.64 | 3.56 | 87.6% | 13.04 | PASS 128/128 |
| `long_context` | `loopy:mtp` | 2049 | 5457.4 | 375.5 | 59.61 | 5.29 | 80.5% | 1.57 | PASS 128/128 |
| `long_context` | `loopy:auto` | 2049 | 5459.4 | 375.3 | 59.20 | 2.02 | 78.0% | 1.58 | PASS 128/128 |
| `story_gen` | `llama:none` | 51 | 187.7 | 313.5 | 62.06 | 1.00 | 0.0% | 12.73 | PASS 128/128 |
| `story_gen` | `loopy:off` | 51 | 232.8 | 219.1 | 61.39 | 1.00 | 0.0% | 0.80 | PASS 128/128 |
| `story_gen` | `llama:draft-mtp` | 51 | 189.3 | 312.6 | 50.98 | 2.21 | 41.2% | 13.29 | PASS 128/128 |
| `story_gen` | `loopy:mtp` | 51 | 236.0 | 216.1 | 52.95 | 1.90 | 54.1% | 1.57 | PASS 128/128 |
| `story_gen` | `loopy:auto` | 51 | 235.5 | 216.6 | 59.63 | 1.28 | 58.3% | 1.58 | PASS 128/128 |

On `google_gemma-4-26B-A4B-it-Q2_K.gguf`, `loopy` runs without `.loopy-pack` at `0.80` to `1.58 GB` Peak RSS compared to `11.67` to `13.29 GB` for `llama-server`. On `tg128` and `tg256`, `loopy:off` reaches `59.82` and `58.33 tok/s` versus `64.33` and `63.97 tok/s` for `llama.cpp`. On the prompt suite, `loopy` matches `128/128` on `code_refactor`, `long_context`, and `story_gen`, while `short_qa` diverges at step `118` across `loopy:off`, `loopy:mtp`, `loopy:auto`, and `llama:draft-mtp`; `llama:draft-mtp` also diverges on `code_refactor` at step `23`. On `long_context`, `loopy:mtp` averages `5.29` accepted tokens at an `80.5%` acceptance rate, and on `short_qa`, `loopy:auto` reaches `67.25 tok/s` versus `61.71 tok/s` for `llama:none`.

## Qwen4-35B-A3B on NVIDIA RTX 5090

The CUDA backend in `crates/loopy-cuda` runs `Qwen4-35B-A3B-Q4_K_M.gguf` with its built-in MTP head on one RTX 5090 (32 GB). Weights take `21.6 GiB` of VRAM. The Q5_0 per-layer embedding table stays in host RAM, pinned with `cudaHostRegister` so decode gathers rows on the GPU over PCIe. `LOOPY_QWEN4_PLE_GPU=0` switches to a CPU gather.

![Qwen4-35B-A3B on RTX 5090: loopy vs llama.cpp and Ollama](bench/results/loopy_rtx5090_qwen4_35b_simple.png)

All three engines load the same GGUF on the same box. Every number is a median of 5 interleaved rounds, greedy, `128` tokens per prompt.

- llama.cpp is a CUDA build of master at `a105b19` for `sm_120`, measured by `bench/compare.py`.
- Ollama is `0.40.21`, measured by `bench/bench_ollama.py`.

Full tables are in [comparison_qwen4_5090.md](bench/results/comparison_qwen4_5090.md), with raw data in [comparison_qwen4_5090.json](bench/results/comparison_qwen4_5090.json) and [ollama_qwen4_5090.json](bench/results/ollama_qwen4_5090.json).

| Metric | llama.cpp | Ollama | loopy | vs llama.cpp | vs Ollama |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp128` prefill tok/s | 2874 | 1873 | 6512 | 2.27x | 3.48x |
| `pp512` prefill tok/s | 8081 | 3809 | 10900 | 1.35x | 2.86x |
| `pp2048` prefill tok/s | 9686 | 5449 | 14172 | 1.46x | 2.60x |
| `tg128` decode tok/s, no speculation | 158.1 | 198.5 | 302.9 | 1.92x | 1.53x |
| decode tok/s with MTP, mean of 4 prompts | 198.6 | 204.6 | 384.4 | 1.94x | 1.88x |
| `long_context` (3029 tokens) TTFT ms | 400.9 | 573.3 | 246.4 | 1.63x | 2.33x |
| `short_qa` (36 tokens) TTFT ms | 318.4 | 61.5 | 30.8 | 10.3x | 2.00x |
| batch-8 aggregate decode tok/s | 473.8 | 331.8 | 960.6 | 2.03x | 2.90x |
| batch-16 aggregate decode tok/s | 473.7 | 402.0 | 1223.4 | 2.58x | 3.04x |
| batch-16 wall time ms | 5482 | 5599 | 3211 | 1.71x | 1.74x |
| batch-16 mean TTFT ms | 1662 | 1994 | 480 | 3.46x | 4.16x |

With MTP, loopy decodes `396.2`, `398.0`, `391.4` and `352.0 tok/s` on `short_qa`, `code_refactor`, `long_context` and `story_gen`, and `auto` averages `385.2 tok/s`. Without speculation it decodes `302.8`, `298.5`, `276.6` and `302.5 tok/s`, so MTP is faster on every prompt, including `story_gen`, where 56.8% of drafts are accepted.

### Accuracy

The repo has its own high-precision reference, `loopy reference`.

- Each weight row is dequantized exactly to f32, and every dot product accumulates in f64.
- Activations, the KV cache and the GDN state stay in f32.
- It runs one token at a time.

`--device gpu` runs the same arithmetic in separate naive CUDA kernels (`kernels/qwen4_ref_f64.cu`) that share no code with the production kernels. Its logits match the CPU path bit for bit on all four prompts. A full run takes 4.5 minutes instead of 45 to 70 on the CPU. The result is [qwen4_f32_reference.json](bench/results/qwen4_f32_reference.json), and the Ref Parity column in the comparison report scores every engine against it.

| Prompt | loopy first divergence | llama.cpp first divergence | loopy teacher-forced agreement | llama.cpp teacher-forced agreement |
| --- | --- | --- | ---: | ---: |
| `short_qa` | none, 128/128 | step 12 (margin 0.26) | 128/128 | 117/126 |
| `code_refactor` | step 0 (margin 0.73) | step 94 (margin 0.73) | 123/128 | 126/128 |
| `long_context` | step 22 (margin 0.10) | step 5 (margin 0.07) | 126/128 | 126/128 |
| `story_gen` | step 100 (margin 0.51) | step 4 (margin 1.09) | 126/128 | 116/128 |

Teacher-forced agreement feeds the reference each engine's own tokens and counts the steps where both pick the same next token. loopy agrees on 503 of 512 steps and llama.cpp on 485 of 510.

What the accuracy work guarantees:

- Every loopy speculative mode (`suffix`, `mtp`, `auto`) emits exactly the tokens `loopy:off` emits on every prompt. The 2 to 16 token verify kernels repeat the 1-token decode arithmetic bit for bit.
- Batched serving keeps that guarantee. Every batch-8 and batch-16 slot, in all 5 rounds, matches loopy's single-stream output (40/40 and 80/80 slots). llama.cpp's batched slots match its own single-stream output on 7/40 and 14/80.
- Decode, verify, MoE and LM-head kernels keep activations in f32 against exact integer weights, with one `fmaf` per quant block.
- Prefill splits int16 activations into two integer MMAs with exact int32 block sums. Prompts of 64 tokens or fewer go through the decode-exact verify kernels.
- PDL kernels start their weight loads before the previous kernel finishes. Every read of data an earlier kernel wrote goes through `loopy_ld_act` after the wait. `scripts/pdl_sass_scan.py` checks that rule against the compiled SASS.

Known gaps:

- On `code_refactor`, loopy's batched prefill picks a different first token from the reference, where the reference's margin is `0.73`. That is not a near tie. `LOOPY_QWEN4_DENSE_CUBLAS=1` gets this token right, at some cost to prefill speed.
- The KV cache is f16, while the reference keeps it in f32.
- The f32-activation decode arithmetic costs about 1% on MTP verify steps and 0.4 to 0.8% on batch decode, compared with the less exact kernels it replaced.

### Fairness notes

- Ollama runs its bundled `llama-server` with its defaults, including `-b 512 -ub 512`. Those defaults limit its prefill. MTP is supported but off by default. The MTP numbers set the request option `draft_num_predict=3`, which makes Ollama start `llama-server --spec-type draft-mtp`. Ollama keeps a prompt cache that a request can't turn off, so its TTFT comes from round 1 with the model freshly loaded.
- llama.cpp batch runs give every slot the full single-stream context, `8192` tokens per slot. An older run gave `3072` per slot, which cut `long_context` streams short.
- The box has 24 GB of RAM. llama.cpp and Ollama read token embeddings from the memory-mapped GGUF on the host, so a cold page cache swung llama.cpp's `pp2048` from 5221 to 9066 tok/s within one run. The llama.cpp synthetic and prompt numbers and all Ollama numbers come from reruns that warmed the page cache first and held off other jobs. The llama.cpp batch numbers come from the first run, which did not warm the page cache first.
- loopy's numbers come from a `--loopy-only` rerun on the final tree. `bench/merge_compare.py` merged it with the llama.cpp sections of the same comparison.

Reproduce on an instabox RTX 5090:

```sh
scripts/instabox_5090.sh up
scripts/instabox_5090.sh sync
scripts/instabox_5090.sh setup-qwen4
scripts/instabox_5090.sh test-qwen4 --real
scripts/instabox_5090.sh bench-qwen4
scripts/instabox_5090.sh ollama-qwen4
scripts/instabox_5090.sh pull
python3 scripts/render_qwen4_chart.py
```

To rebuild the reference on the GPU, run `loopy reference --device gpu --model <gguf>`. It writes `bench/results/qwen4_f32_reference.json` by default and needs about 22 GiB of free VRAM, so stop other GPU jobs first.

## Qwen4-35B-A3B IQ2_XS on an instabox Mac mini (M4 Pro VM)

The Metal backend runs `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf` with its built-in MTP head on a macOS VM with 16 GB of RAM. The GPU weights take `11.8 GiB` and are mapped into Metal buffers without a copy. The `10.7 GiB` Q4_0 per-layer embedding table stays in the memory-mapped GGUF, and the CPU gathers its rows for each token while the GPU runs layer 0. The design is in [docs/qwen4_metal_port.md](docs/qwen4_metal_port.md), the speed ceilings in [bench/mac/THEORY.md](bench/mac/THEORY.md), and every experiment, kept or rejected, in [bench/mac/PLAN.md](bench/mac/PLAN.md).

### Setup

- Box: instabox `macos` template, a macOS 26.6.2 VM on an Apple M4 Pro with 12 vCPUs and 16 GB. The GPU shows up as `Apple Paravirtual device` and reports only `MTLGPUFamilyApple5`. A streaming-read kernel measures about 200 GB/s against the 273 GB/s spec.
- Model: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` at revision `ba0c5c9d`, 24,229,947,680 bytes, sha256 `ba60e8649bc513ef28d8da0b2bd9ed647cfc1dc841cf50ccd442f483f8ea6e54`.
- Wired limit: `sudo sysctl iogpu.wired_limit_mb=14336`. The default gives a 10.9 GiB GPU working set, which holds neither engine's weights. The setting does not survive a reboot.
- llama.cpp: master at `56354d96`, Metal build, with [bench/mac/llama_force_simdgroup.patch](bench/mac/llama_force_simdgroup.patch) applied, run with `GGML_METAL_FORCE_SIMDGROUP=1` and the default mmap load.
- llama.cpp numbers are stored runs from `bench/mac/llama_baseline_mac.sh` and `bench/mac/llama_batch_mac.sh`, taken on the same box the same day with nothing else running. loopy numbers come from `bench/mac/jobs/qwen4_compare.sh` on the committed tree: 5 interleaved rounds, medians, greedy, `128` tokens per prompt.

Full tables are in [comparison_qwen4_mac.md](bench/results/mac/comparison_qwen4_mac.md), raw data in [comparison_qwen4_mac.json](bench/results/mac/comparison_qwen4_mac.json). Earlier runs are kept: [comparison_qwen4_mac_v1.md](bench/results/mac/comparison_qwen4_mac_v1.md) is the first working port, [comparison_qwen4_mac_v2.md](bench/results/mac/comparison_qwen4_mac_v2.md) is the tree before the second decode round, and [comparison_qwen4_mac_v3.md](bench/results/mac/comparison_qwen4_mac_v3.md) the tree before the third.

| Metric | llama.cpp | loopy | vs llama.cpp | 3x llama.cpp | ceiling on this GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp128` prefill tok/s | 268.8 | 486.7 | 1.81x | 806 | |
| `pp512` prefill tok/s | 315.0 | 558.1 | 1.77x | 945 | about 650 to 700 |
| `pp2048` prefill tok/s | 474.3 | 547.5 | 1.15x | 1423 | about 665 |
| `tg128` decode tok/s, no speculation | 43.6 | 57.3 | 1.31x | 131 | 88.7 |
| decode tok/s, no speculation, mean of 4 prompts | 43.7 | 56.2 | 1.29x | 131 | 88.7 |
| decode tok/s with MTP, mean of 4 prompts | 45.3 | 71.6 | 1.58x | 136 | about 87 with today's kernels, about 130 at full bandwidth |
| `long_context` (3029 tokens) TTFT ms | 6861 | 6298 | 1.09x | | |
| `short_qa` (36 tokens) TTFT ms | 528 | 171 | 3.10x | | |
| batch-8 aggregate decode tok/s | 79.1 | 118.7 | 1.50x | 237 | |
| batch-8 end-to-end generation tok/s | 37.7 | 63.1 | 1.67x | | |
| batch-8 mean TTFT ms | 14868 | 2427 | 6.1x | | |
| batch-16 aggregate decode tok/s | 3.6 | 116.4 | 32x | | |
| batch-16 wall time s | 604.9 | 27.8 | 21.8x | | |

llama.cpp's MTP row is its built-in `draft-mtp` with 3 draft tokens, and loopy's is `mtp`. With MTP, loopy decodes `78.3`, `70.2`, `72.5` and `65.3 tok/s` on `short_qa`, `code_refactor`, `long_context` and `story_gen`, accepting `1.91`, `1.74`, `1.92` and `1.69` tokens per verified step. llama.cpp decodes `46.5`, `51.3`, `48.1` and `35.5`. Without speculation loopy decodes `57.1`, `56.6`, `54.1` and `57.0 tok/s` against `43.4` to `44.3` for llama.cpp. The MTP draft head scans a 32768-row shortlist of the output head plus the rows of every token already in the context, and the verify window is queued behind the draft while the CPU encodes the rest. When the draft's own softmax over the head's partial maxima gives it less than 0.3, the step skips the verify and runs a plain 1-token window, which is cheaper than a 2-token window that would probably reject the draft. A wrong or skipped draft only costs time, because the target model still decides every token.

The third decode round took the MTP mean from `67.3` to `71.6 tok/s` and `tg128` from `55.3` to `57.3`. Three changes did it. HC runs split by stream, in one dispatch for windows up to 7 rows. The router's top-k runs inside the MoE gate/up kernel, and decode attention gives each lane one key. And the confidence gate above. Switching each one off in the merged build costs 2.5%, 2.3% and 1.3% of MTP decode. Batch-8 and batch-16 gained 3 to 6% along the way, and prefill did not move.

The 3x target is not met on any throughput metric. The ceilings come from [THEORY.md](bench/mac/THEORY.md):

- Plain decode reads 2.255 GB of weights per token, which caps it at 88.7 tok/s at the measured 200 GB/s. `tg128` runs at 129 GB/s. Small HC and MoE kernels reach only 50 to 100 GB/s, and a token takes about 417 dispatches at 4 to 5 us each.
- MTP with one draft token could reach about 130 tok/s, but only with kernels near the bandwidth limit. A 2-token verify window takes 23.5 ms of GPU time, 1.32x a 17.8 ms decode token, where the bytes alone would allow 1.12x. With every barrier removed (a timing-only knob that gives wrong results) the window still takes 19.2 ms, which caps MTP near 87 tok/s with today's kernels. That bound was 18.5 ms before the third round. The HC kernel now waits inside its own dispatch for windows up to 7 rows, and the knob cannot remove that wait. The weight kernels are bound by instruction issue and per-dispatch latency, not bytes. Every threadgroup shape, dequant layout and unrolling change tried in three rounds was slower, and two encoders do not overlap on the paravirtual GPU. Drafting 2 or 3 tokens loses 10 to 28%, because the second draft is accepted only 20 to 35% of the time, and gating the extra drafts on confidence does not recover it.
- Prefill at 3x `pp512` needs 5.26 TFLOPS on the GEMMs alone, the most a threadgroup-fed `simdgroup_float8x8` GEMM measures on this GPU, with nothing left for dequantization, attention or GDN. 3x `pp2048` needs 7.9 TFLOPS, above the 6.2 TFLOPS register-only peak.
- A batch-8 step takes 66 ms of GPU time at about 0.7 TFLOPS in the per-lane f32 GEMV kernels. MMA tiles would be faster but would change the summation order, and then slots would stop matching single-stream output.

### Accuracy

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

### Fairness notes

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

## Inkling 2 Mini UD-IQ3_XXS on the same Mac mini

The Metal backend also runs `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11,663,310,784 bytes, from `unsloth/Inkling-2-Mini-GGUF`) on the same VM, with the 504 MB `dspark-Inkling-2-Mini-Q8_0.gguf` drafter for speculative decoding (`--assistant`). Inkling 2 Mini has 26B parameters with 4.9B active per token. The model is described in [docs/inkling2_mini_spec.md](docs/inkling2_mini_spec.md). llama.cpp is the same patched `56354d96` build as above.

loopy numbers come from `bench/mac/jobs/inkling2_compare.sh`: 5 interleaved rounds, medians, greedy, 128 tokens per prompt. Tables are in [comparison_inkling2_mac_dspark.md](bench/results/mac/comparison_inkling2_mac_dspark.md) and [comparison_inkling2_mac_dspark_batch16.md](bench/results/mac/comparison_inkling2_mac_dspark_batch16.md). llama.cpp prefill and batch-8 are stored runs from `bench/mac/llama_inkling2_baseline_mac.sh`. llama.cpp decode, plain and with `--spec-type draft-dspark`, comes from 3 runs of `bench/run_llama_baseline.py --dspark` on the same prompts ([llama_inkling2_mac_dspark_r1.json](bench/results/mac/llama_inkling2_mac_dspark_r1.json) to `_r3`), medians per prompt. Both engines draft at most 3 tokens per step.

| Metric | llama.cpp | loopy | vs llama.cpp |
| --- | ---: | ---: | ---: |
| decode tok/s with DSpark, mean of 4 prompts | 14.1 | 36.8 | 2.6x |
| decode tok/s, no speculation, mean of 4 prompts | 7.6 | 30.0 | 3.9x |
| `tg128` decode tok/s | 9.1 | 31.6 | 3.5x |
| `pp512` prefill tok/s | 259.8 | 350.6 | 1.35x |
| `pp2048` prefill tok/s | 229.2 | 335.7 | 1.46x |
| batch-8 aggregate decode tok/s | 2.4 | 70.3 | 29.7x |
| batch-16 aggregate decode tok/s | not run | 80.6 | |

With DSpark loopy decodes `36.6`, `34.9`, `40.5` and `35.3 tok/s` on `short_qa`, `code_refactor`, `long_context` and `story_gen`, against `31.4`, `29.4`, `28.1` and `31.3` without it. llama.cpp decodes `15.5`, `12.6`, `13.6` and `14.7` with DSpark. DSpark gains loopy 23% and llama.cpp 85%. llama.cpp's plain decode is slow on this VM, so a verify window costs it little more than one token. loopy's plain decode already reads about 100 GB/s, so each extra verified token costs it more.

- `tg128` runs at about 100 GB/s of the 200 GB/s this GPU streams.
- llama.cpp holds 12.4 to 14.0 GB resident in single-stream runs and 13.9 GB at batch 8, where it swaps. The batch-8 ratio measures memory pressure, not kernels. loopy batch 16 peaks at 3.0 GB RSS with no swap growth.

Accuracy:

- DSpark tokens equal plain loopy tokens on every prompt in all 5 rounds, 2560 of 2560. A draft only decides how many tokens one verify window checks.
- Batch-8 and batch-16 slots match single-stream, 40 of 40 and 80 of 80.
- The f64 CPU reference covers only the first 16 tokens of `short_qa`. loopy, llama.cpp and the reference agree on all 16.
- loopy and llama.cpp part ways at token 80 of `short_qa`, 63 of `code_refactor`, 110 of `long_context` and 25 of `story_gen`. Without a longer reference, which engine is closer at those steps is not known.

## Architecture and model support

`GemmaConfig` and `GemmaVariant` in `crates/loopy-core` parse model geometry from GGUF metadata across five variants:

- `Gemma4MoE`: Gemma 4 26B A4B MoE with 30 layers, 25 SWA `w=1024` layers, 5 Full attention `k_eq_v` layers with proportional NEOX RoPE, parallel shared MLP, and 128-expert top-8 MoE.
- `Gemma4Dense`: Dense Gemma 4 models such as Gemma 4 31B Dense.
- `Gemma4EdgePle`: Gemma 4 edge variants such as E2B and E4B with per-layer embeddings and shared KV layers via `shared_kv_layers` and `kv_source_layer`.
- `Gemma3`: Gemma 3 models using `1 / sqrt(head_dim)` attention scaling and a 5:1 SWA pattern.
- `Gemma4Assistant`: 4-layer speculative MTP draft models reading the main model's last SWA and Full KV caches directly, with dynamic shortlist drafting controlled by `--draft-shortlist`.

Execution runs across five crates and the benchmark suite:

- `crates/loopy-gguf`: Zero-copy `mmap` GGUF v3 parser, `LoopyPack` builder and reader for 16 KiB aligned `.lpack` files, GGML dequantization, Gemma 4 BPE and SentencePiece tokenizer, chat template formatter, and synthetic GGUF builders.
- `crates/loopy-core`: Model config parser, CPU FP32 reference forward pass, sampling with `greedy`, `temperature`, `top_k`, `top_p`, and `min_p`, `SuffixDrafter`, and `DraftShortlist`.
- `crates/loopy-metal`: Runtime-compiled `.metal` shaders for quantized and packed GEMV, packed grouped MoE indirect dispatch, Flash-Decoding single and batched attention, tiled prefill GEMM, shortlist LM-head projection, and two-stage argmax.
- `crates/loopy-engine`: Zero-copy Metal weight loader with automatic `.loopy-pack` caching, SWA ring-buffer plus Full-attention FP16 KV cache with `truncate_to` rollback, `Gemma4Engine`, `BatchGemma4Engine` continuous batching, `Gemma4Assistant` with confidence-gated variable drafting, and per-stage GPU profiler.
- `crates/loopy-cli`: `loopy` CLI binary, `axum` HTTP server with continuous batching and prefix caching, pack manager, and benchmark runner.
- `bench/`: Model download script, standardized prompts, `llama.cpp` baseline capture, and v2 interleaved comparison script.

## Build and download models

Build the release binary with Cargo on macOS with Apple Silicon:

```sh
cargo build --release -p loopy-cli
```

Download and verify `gemma-4-26B_q4_0-it.gguf`, `mtp-gemma-4-26B-A4B-it-Q8_0.gguf`, and `google_gemma-4-26B-A4B-it-Q2_K.gguf` into `~/.cache/loopy/models/`, or set `LOOPY_SKIP_Q2=1` to skip the Q2_K download:

```sh
bash bench/download_models.sh
```

## CLI commands

### Inspect a GGUF model

```sh
./target/release/loopy inspect ~/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf
```

`inspect` prints model architecture, layer split, quantization counts, active versus total parameters, M1 Max bandwidth ceiling, and estimated RAM. On `gemma-4-26B_q4_0-it.gguf`, `inspect` reports `25.233B` total parameters, `3.823B` active parameters per token, `2.22 GiB` active weight traffic per token, and a `168.1 tok/s` ceiling at `400 GB/s`. Add `--json` for JSON output or `--ctx-len N` to adjust the KV cache estimate.

### Prebuild or inspect a weight pack

```sh
./target/release/loopy pack ~/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf
```

`pack` prebuilds and validates a 16 KiB aligned `.lpack` cache under `~/.cache/loopy/packs/` using `LoopyQ4_0`, `LoopyMoeQ4_0`, `LoopyQ6_K`, `RouterF16`, and `Raw` tensor layouts. `run`, `serve`, and `bench` load matching `.lpack` caches automatically; pass `--no-pack` on any of them to mmap raw GGUF directly. `pack` supports `--output <path>`, `--force`, `--inspect`, and `--json`.

### Run one-shot generation or multi-turn chat

```sh
./target/release/loopy run \
  --model ~/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf \
  --assistant ~/.cache/loopy/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --prompt "Explain 4-level page tables." \
  --chat-template \
  --spec auto \
  --max-tokens 256
```

Start an interactive multi-turn session that reuses the KV cache across turns with `--chat`:

```sh
./target/release/loopy run \
  --model ~/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf \
  --assistant ~/.cache/loopy/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --chat
```

`run` supports `--prompt-file`, piped stdin, `--system`, `--temp`, `--top-k`, `--top-p`, `--min-p`, `--spec auto|mtp|suffix|off`, `--draft-len`, `--draft-conf` defaulting to `0.65`, `--draft-shortlist` defaulting to `16384`, `--no-pack`, `--profile`, `--fp16-acc`, `--seed`, and `--dump-tokens-json <path>`.

### Benchmark and compare against llama.cpp

Run synthetic prefill/decode cases, the prompt suite, and concurrent batch benchmarks:

```sh
./target/release/loopy bench \
  --model ~/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf \
  --assistant ~/.cache/loopy/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --prompts-json bench/prompts.json \
  --spec auto \
  --batch 8,16 \
  --profile
```

Pass `--json` for machine-readable output, `--skip-synthetic` to run only prompts or batches, `--skip-prompts` to skip single-stream prompts, `--no-pack` to bypass `.loopy-pack`, and `--draft-conf` or `--draft-shortlist` to tune MTP drafting.

Run the full 3-round interleaved v2 comparison across Q4_0 single-stream, batch-8, and Turbo Q2_K, or print cached results:

```sh
python3 bench/compare.py --v2 --rounds 3
./target/release/loopy compare --v2 --rounds 3
./target/release/loopy compare --cached
```

## HTTP server

Start the local `axum` server with continuous batching and KV prefix caching:

```sh
./target/release/loopy serve \
  --model ~/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --parallel 8
```

`--parallel`, aliased as `--batch`, defaults to `8` without `--assistant` to run continuous batching across concurrent requests, and defaults to `1` with `--assistant` to enable speculative decoding. `serve` also accepts `--spec`, `--draft-len`, `--draft-conf`, `--draft-shortlist`, `--no-pack`, `--max-tokens`, and `--fp16-acc`.

Exposed routes:

- `GET /health`: returns server status, loaded model IDs, `max_batch`, and active speculative mode.
- `GET /v1/models`: returns an OpenAI-compatible model list.
- `POST /v1/chat/completions`: accepts OpenAI chat completion payloads with streaming SSE and non-streaming JSON.
- `POST /v1/messages`: accepts Anthropic Messages API payloads with streaming SSE events and non-streaming JSON.

## Tests

Run the serialized workspace unit and integration test suite:

```sh
cargo test --workspace -- --test-threads=1
```

Run the Metal bandwidth microbenchmark, real 26B parity test, and v2 parity suite separately:

```sh
cargo test -p loopy-metal --release -- --ignored bench_bw --nocapture
cargo test -p loopy-engine --release --test engine_tests test_real_gemma4_26b_parity_and_profile -- --ignored --nocapture
cargo test -p loopy-engine --release --test engine_tests test_real_gemma4_26b_v2_suite -- --ignored --nocapture
```
