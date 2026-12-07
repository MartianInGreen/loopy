# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-07T05:56:34.483816+00:00`
- Model: `/Users/admin/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf`
- Assistant MTP model: `built-in (nextn_predict_layers)`
- Greedy parity reference: `bench/results/mac/llama_qwen4_mac_baseline.json`
- Precision reference: `bench/results/mac/qwen4_iq2xs_f64_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 268.84 | 348.10 | 1.29x | 476.12 | 367.71 | 34.7 |
| `pp512` | 314.97 | 455.73 | 1.45x | 1625.57 | 1123.47 | 11.3 |
| `pp2048` | 474.34 | 506.18 | 1.07x | 4317.55 | 4046.00 | 3.2 |
| `tg128` | 43.56 | 49.41 | 1.13x | 2938.62 | 2590.77 | 111.4 |
| `tg256` | 43.54 | 53.87 | 1.24x | 5879.19 | 4752.32 | 121.5 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 36 | 528.0 | 69.4 | 43.63 | 1.00 | 0.0% | 12.55 | PASS 128/128 | DIFF @92 (m 0.10, gap 0.10) near-tie |
| `short_qa` | `llama:ngram-simple` | 36 | 447.9 | 81.4 | 46.25 | 1.00 | 0.0% | 12.90 | PASS 128/128 | DIFF @92 (m 0.10, gap 0.10) near-tie |
| `short_qa` | `llama:draft-mtp` | 36 | 548.4 | 66.3 | 46.51 | 2.29 | 43.9% | 13.60 | PASS 128/128 | DIFF @92 (m 0.10, gap 0.10) near-tie |
| `short_qa` | `loopy:off` | 36 | 305.4 | 117.9 | 53.90 | 1.00 | 0.0% | 1.43 | FAIL 92/128 @92 (28495!=41776) | MATCH 128/128 |
| `short_qa` | `loopy:mtp` | 36 | 314.9 | 114.3 | 65.19 | 1.87 | 86.8% | 1.43 | FAIL 92/128 @92 (28495!=41776) | MATCH 128/128 |
| `short_qa` | `loopy:auto` | 36 | 314.7 | 114.4 | 65.21 | 1.87 | 86.8% | 1.46 | FAIL 92/128 @92 (28495!=41776) | MATCH 128/128 |
| `code_refactor` | `llama:none` | 571 | 1775.3 | 323.0 | 44.32 | 1.00 | 0.0% | 12.55 | PASS 128/128 | DIFF @103 (m 0.38, gap 0.38) |
| `code_refactor` | `llama:ngram-simple` | 571 | 1330.0 | 432.4 | 36.94 | 1.06 | 7.3% | 12.90 | PASS 128/128 | DIFF @103 (m 0.38, gap 0.38) |
| `code_refactor` | `llama:draft-mtp` | 571 | 1372.7 | 416.3 | 51.32 | 2.51 | 52.4% | 13.71 | PASS 128/128 | DIFF @103 (m 0.38, gap 0.38) |
| `code_refactor` | `loopy:off` | 571 | 1336.8 | 427.1 | 53.07 | 1.00 | 0.0% | 1.43 | FAIL 4/128 @0 (3812!=550) | DIFF @0 (m 0.89, gap 1.26) |
| `code_refactor` | `loopy:mtp` | 571 | 1376.5 | 414.8 | 66.49 | 1.94 | 93.8% | 1.43 | FAIL 4/128 @0 (3812!=550) | DIFF @0 (m 0.89, gap 1.26) |
| `code_refactor` | `loopy:auto` | 571 | 1377.0 | 414.7 | 66.62 | 1.94 | 93.8% | 1.54 | FAIL 4/128 @0 (3812!=550) | DIFF @0 (m 0.89, gap 1.26) |
| `long_context` | `llama:none` | 3029 | 6860.9 | 442.5 | 43.35 | 1.00 | 0.0% | 12.94 | PASS 128/128 | DIFF @113 (m 0.95, gap 1.71) |
| `long_context` | `llama:ngram-simple` | 3029 | 5867.9 | 517.4 | 45.25 | 1.00 | 0.0% | 13.46 | PASS 128/128 | DIFF @113 (m 0.95, gap 1.71) |
| `long_context` | `llama:draft-mtp` | 3029 | 6375.6 | 475.9 | 48.05 | 2.42 | 49.0% | 14.06 | PASS 128/128 | DIFF @113 (m 0.95, gap 1.71) |
| `long_context` | `loopy:off` | 3029 | 6839.0 | 442.9 | 50.42 | 1.00 | 0.0% | 1.83 | FAIL 113/128 @113 (4496!=318) | MATCH 128/128 |
| `long_context` | `loopy:mtp` | 3029 | 7066.8 | 428.6 | 61.14 | 1.88 | 88.1% | 1.98 | FAIL 113/128 @113 (4496!=318) | MATCH 128/128 |
| `long_context` | `loopy:auto` | 3029 | 7022.7 | 431.3 | 61.09 | 1.88 | 88.1% | 2.07 | FAIL 113/128 @113 (4496!=318) | MATCH 128/128 |
| `story_gen` | `llama:none` | 47 | 291.9 | 167.1 | 43.38 | 1.00 | 0.0% | 13.05 | PASS 128/128 | DIFF @11 (m 0.09, gap 0.09) near-tie |
| `story_gen` | `llama:ngram-simple` | 47 | 238.0 | 208.2 | 45.97 | 1.00 | 0.0% | 13.50 | PASS 128/128 | DIFF @11 (m 0.09, gap 0.09) near-tie |
| `story_gen` | `llama:draft-mtp` | 47 | 258.5 | 197.1 | 35.46 | 1.78 | 26.9% | 14.06 | FAIL 119/128 @116 (9770!=46810) | DIFF @11 (m 0.09, gap 0.09) near-tie |
| `story_gen` | `loopy:off` | 47 | 307.5 | 152.9 | 53.56 | 1.00 | 0.0% | 1.87 | FAIL 12/128 @11 (2783!=488) | DIFF @107 (m 0.01, gap 0.01) near-tie |
| `story_gen` | `loopy:mtp` | 47 | 316.1 | 148.7 | 51.52 | 1.48 | 48.2% | 2.03 | FAIL 12/128 @11 (2783!=488) | DIFF @107 (m 0.01, gap 0.01) near-tie |
| `story_gen` | `loopy:auto` | 47 | 332.1 | 141.5 | 53.33 | 1.50 | 50.0% | 2.09 | FAIL 12/128 @11 (2783!=488) | DIFF @107 (m 0.01, gap 0.01) near-tie |

## Precision Reference Parity

Reference: `bench/results/mac/qwen4_iq2xs_f64_reference.json`. Method: CpuQwen4Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 attention softmax, f32 Gated DeltaNet state; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `llama:ngram-simple` | `llama:draft-mtp` | `loopy:off` | `loopy:mtp` | `loopy:auto` |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| `short_qa` | 0.004 | 7 | DIFF @92 (m 0.10, gap 0.10) near-tie | DIFF @92 (m 0.10, gap 0.10) near-tie | DIFF @92 (m 0.10, gap 0.10) near-tie | MATCH 128/128 | MATCH 128/128 | MATCH 128/128 |
| `code_refactor` | 0.075 | 3 | DIFF @103 (m 0.38, gap 0.38) | DIFF @103 (m 0.38, gap 0.38) | DIFF @103 (m 0.38, gap 0.38) | DIFF @0 (m 0.89, gap 1.26) | DIFF @0 (m 0.89, gap 1.26) | DIFF @0 (m 0.89, gap 1.26) |
| `long_context` | 0.036 | 3 | DIFF @113 (m 0.95, gap 1.71) | DIFF @113 (m 0.95, gap 1.71) | DIFF @113 (m 0.95, gap 1.71) | MATCH 128/128 | MATCH 128/128 | MATCH 128/128 |
| `story_gen` | 0.005 | 12 | DIFF @11 (m 0.09, gap 0.09) near-tie | DIFF @11 (m 0.09, gap 0.09) near-tie | DIFF @11 (m 0.09, gap 0.09) near-tie | DIFF @107 (m 0.01, gap 0.01) near-tie | DIFF @107 (m 0.01, gap 0.01) near-tie | DIFF @107 (m 0.01, gap 0.01) near-tie |

- `llama:none`: 0/4 prompts match the reference; 2 of the divergences are near-ties
- `llama:ngram-simple`: 0/4 prompts match the reference; 2 of the divergences are near-ties
- `llama:draft-mtp`: 0/4 prompts match the reference; 2 of the divergences are near-ties
- `loopy:off`: 2/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:mtp`: 2/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:auto`: 2/4 prompts match the reference; 1 of the divergences are near-ties

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

Slot parity compares every slot with the same engine's single-stream greedy output (`loopy:off`, `llama:none`).

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 27144.9 | 79.08 | 37.72 | 309.08 | 9.88 | 14868.3 | N/A | 14.17 | NO_REF |
| `loopy:batch8` | 8 | 27864.0 | 99.05 | 36.75 | 301.11 | 12.38 | 4693.5 | 28.1 | 2.05 | PASS 40/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

Slot parity compares every slot with the same engine's single-stream greedy output (`loopy:off`, `llama:none`).

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 604948.5 | 3.62 | 3.39 | 27.74 | 0.23 | 96528.7 | N/A | 14.29 | NO_REF |
| `loopy:batch16` | 16 | 58526.7 | 103.91 | 34.99 | 286.71 | 6.49 | 9078.5 | 15.8 | 2.40 | PASS 80/80 |
