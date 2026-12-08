# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-08T05:14:30.655702+00:00`
- Model: `~/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf`
- Assistant MTP model: `built-in (nextn_predict_layers)`
- Greedy parity reference: `live llama:none`
- Precision reference: `bench/results/qwen4_f32_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 2833.85 | 6881.00 | 2.43x | 45.17 | 18.60 | 22022.1 |
| `pp512` | 6228.85 | 11425.51 | 1.83x | 82.20 | 44.81 | 36498.5 |
| `pp2048` | 6981.02 | 14209.47 | 2.04x | 293.37 | 144.13 | 45372.1 |
| `tg128` | 159.89 | 315.43 | 1.97x | 800.53 | 405.80 | 999.8 |
| `tg256` | 186.92 | 316.59 | 1.69x | 1369.54 | 808.62 | 1003.5 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 36 | 282.4 | 134.5 | 192.77 | 1.00 | 0.0% | 22.46 | PASS 128/128 | DIFF @12 (m 0.26, gap 0.26) |
| `short_qa` | `loopy:off` | 36 | 27.5 | 1309.8 | 314.84 | 1.00 | 0.0% | 15.03 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `llama:ngram-simple` | 36 | 263.8 | 143.6 | 190.44 | 1.00 | 0.0% | 22.39 | PASS 128/128 | DIFF @12 (m 0.26, gap 0.26) |
| `short_qa` | `loopy:suffix` | 36 | 27.5 | 1310.0 | 316.40 | 2.50 | 30.0% | 15.04 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `llama:draft-mtp` | 36 | 259.2 | 147.2 | 197.84 | 2.25 | 42.5% | 22.89 | FAIL 13/128 @12 (3377!=21397) | DIFF @30 (m 0.21, gap 0.21) near-tie |
| `short_qa` | `loopy:mtp` | 36 | 27.9 | 1289.0 | 535.60 | 2.14 | 77.9% | 15.10 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `loopy:auto` | 36 | 28.0 | 1287.3 | 486.91 | 1.83 | 74.0% | 15.11 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `code_refactor` | `llama:none` | 571 | 139.5 | 4147.0 | 201.66 | 1.00 | 0.0% | 22.46 | PASS 128/128 | DIFF @94 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:off` | 571 | 50.2 | 11380.4 | 309.82 | 1.00 | 0.0% | 15.03 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `llama:ngram-simple` | 571 | 137.7 | 4202.8 | 188.95 | 1.15 | 17.7% | 22.39 | FAIL 96/128 @94 (11!=7025) | MATCH 128/128 |
| `code_refactor` | `loopy:suffix` | 571 | 50.3 | 11358.8 | 301.44 | 1.00 | 0.0% | 15.06 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `llama:draft-mtp` | 571 | 150.3 | 3832.9 | 235.06 | 2.56 | 54.5% | 22.89 | PASS 128/128 | DIFF @94 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:mtp` | 571 | 50.6 | 11284.1 | 495.72 | 1.95 | 67.4% | 15.10 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:auto` | 571 | 50.6 | 11284.3 | 476.75 | 1.72 | 71.6% | 15.11 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `long_context` | `llama:none` | 3029 | 396.6 | 8046.1 | 185.70 | 1.00 | 0.0% | 22.46 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:off` | 3029 | 243.6 | 12435.9 | 290.31 | 1.00 | 0.0% | 15.04 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `llama:ngram-simple` | 3029 | 410.6 | 7703.9 | 188.86 | 1.00 | 0.0% | 22.39 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:suffix` | 3029 | 244.5 | 12387.6 | 292.57 | 2.00 | 50.0% | 15.06 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `llama:draft-mtp` | 3029 | 447.7 | 7128.0 | 215.42 | 2.46 | 50.3% | 22.89 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:mtp` | 3029 | 245.5 | 12339.3 | 550.58 | 2.42 | 97.4% | 15.11 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:auto` | 3029 | 245.2 | 12350.8 | 484.56 | 1.90 | 89.6% | 15.11 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `story_gen` | `llama:none` | 47 | 76.5 | 983.9 | 181.66 | 1.00 | 0.0% | 22.46 | PASS 128/128 | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:off` | 47 | 33.1 | 1420.0 | 313.00 | 1.00 | 0.0% | 15.04 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `llama:ngram-simple` | 47 | 72.0 | 1016.6 | 183.47 | 1.00 | 0.0% | 22.39 | PASS 128/128 | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:suffix` | 47 | 33.1 | 1420.9 | 312.59 | 1.00 | 0.0% | 15.06 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `llama:draft-mtp` | 47 | 83.4 | 891.7 | 160.37 | 1.73 | 24.9% | 22.89 | FAIL 19/128 @19 (4528!=8545) | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:mtp` | 47 | 33.7 | 1395.3 | 440.77 | 1.65 | 55.6% | 15.11 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `loopy:auto` | 47 | 33.7 | 1395.7 | 446.44 | 1.59 | 58.8% | 15.11 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |

## Precision Reference Parity

Reference: `bench/results/qwen4_f32_reference.json`. Method: GpuQwen4Ref (CUDA f64 reference kernels) token by token, repeating CpuQwen4Model's arithmetic: weights dequantized exactly to f32; matvec dot products accumulated in f64 in the CPU order; f32 activations, f32 KV cache, f32 attention softmax, f32 Gated DeltaNet state; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `loopy:off` | `llama:ngram-simple` | `loopy:suffix` | `llama:draft-mtp` | `loopy:mtp` | `loopy:auto` |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| `short_qa` | 0.073 | 6 | DIFF @12 (m 0.26, gap 0.26) | MATCH 128/128 | DIFF @12 (m 0.26, gap 0.26) | MATCH 128/128 | DIFF @30 (m 0.21, gap 0.21) near-tie | MATCH 128/128 | MATCH 128/128 |
| `code_refactor` | 0.443 | 0 | DIFF @94 (m 0.73, gap 0.73) | DIFF @0 (m 0.73, gap 0.73) | MATCH 128/128 | DIFF @0 (m 0.73, gap 0.73) | DIFF @94 (m 0.73, gap 0.73) | DIFF @0 (m 0.73, gap 0.73) | DIFF @0 (m 0.73, gap 0.73) |
| `long_context` | 0.013 | 8 | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `story_gen` | 0.003 | 10 | DIFF @4 (m 1.09, gap 1.09) | DIFF @100 (m 0.51, gap 0.51) | DIFF @4 (m 1.09, gap 1.09) | DIFF @100 (m 0.51, gap 0.51) | DIFF @4 (m 1.09, gap 1.09) | DIFF @100 (m 0.51, gap 0.51) | DIFF @100 (m 0.51, gap 0.51) |

- `llama:none`: 0/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:off`: 1/4 prompts match the reference; 1 of the divergences are near-ties
- `llama:ngram-simple`: 1/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:suffix`: 1/4 prompts match the reference; 1 of the divergences are near-ties
- `llama:draft-mtp`: 0/4 prompts match the reference; 2 of the divergences are near-ties
- `loopy:mtp`: 1/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:auto`: 1/4 prompts match the reference; 1 of the divergences are near-ties

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 3091.5 | 511.89 | 331.24 | 2713.93 | 63.99 | 1187.9 | N/A | 22.35 | FAIL 7/40 |
| `loopy:batch8` | 8 | 1793.6 | 987.05 | 570.91 | 4677.63 | 123.38 | 257.6 | 392.8 | 15.03 | FAIL 10/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 5061.7 | 508.20 | 404.61 | 3315.10 | 31.76 | 1501.8 | N/A | 22.38 | FAIL 8/80 |
| `loopy:batch16` | 16 | 3065.4 | 1296.25 | 668.10 | 5473.95 | 81.02 | 453.1 | 257.7 | 15.03 | FAIL 20/80 |
