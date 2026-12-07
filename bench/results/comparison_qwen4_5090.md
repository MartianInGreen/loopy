# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-06T21:38:51.637161+00:00`
- Model: `/data/home/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf`
- Assistant MTP model: `built-in (nextn_predict_layers)`
- Greedy parity reference: `live llama:none`
- Precision reference: `bench/results/qwen4_f32_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 2882.01 | 6602.40 | 2.29x | 44.41 | 19.39 | 21130.7 |
| `pp512` | 7658.60 | 10934.45 | 1.43x | 66.85 | 46.82 | 34926.1 |
| `pp2048` | 8330.44 | 14156.39 | 1.70x | 245.85 | 144.67 | 45199.7 |
| `tg128` | 156.15 | 301.39 | 1.93x | 819.73 | 424.70 | 955.3 |
| `tg256` | 183.93 | 304.29 | 1.65x | 1391.87 | 841.30 | 964.5 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 36 | 310.5 | 121.6 | 174.77 | 1.00 | 0.0% | 12.19 | PASS 128/128 | DIFF @12 (m 0.26, gap 0.26) |
| `short_qa` | `loopy:off` | 36 | 33.3 | 1079.6 | 302.75 | 1.00 | 0.0% | 13.50 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `llama:ngram-simple` | 36 | 314.1 | 120.9 | 172.00 | 1.00 | 0.0% | 15.28 | PASS 128/128 | DIFF @12 (m 0.26, gap 0.26) |
| `short_qa` | `loopy:suffix` | 36 | 29.8 | 1208.8 | 300.85 | 2.50 | 30.0% | 13.29 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `llama:draft-mtp` | 36 | 310.5 | 124.6 | 189.54 | 2.25 | 42.5% | 12.79 | FAIL 13/128 @12 (3377!=21397) | DIFF @30 (m 0.21, gap 0.21) near-tie |
| `short_qa` | `loopy:mtp` | 36 | 30.5 | 1179.0 | 393.24 | 1.80 | 80.0% | 13.84 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `loopy:auto` | 36 | 30.5 | 1181.1 | 383.77 | 1.83 | 74.0% | 13.86 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `code_refactor` | `llama:none` | 571 | 143.5 | 4057.3 | 189.30 | 1.00 | 0.0% | 12.19 | PASS 128/128 | DIFF @94 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:off` | 571 | 53.0 | 10772.7 | 297.03 | 1.00 | 0.0% | 13.50 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `llama:ngram-simple` | 571 | 150.0 | 4084.1 | 170.45 | 1.15 | 17.7% | 15.28 | FAIL 96/128 @94 (11!=7025) | MATCH 128/128 |
| `code_refactor` | `loopy:suffix` | 571 | 52.9 | 10789.4 | 286.82 | 1.00 | 0.0% | 13.30 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `llama:draft-mtp` | 571 | 170.9 | 3470.8 | 231.44 | 2.56 | 54.5% | 12.79 | PASS 128/128 | DIFF @94 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:mtp` | 571 | 57.5 | 9924.6 | 398.30 | 1.79 | 78.9% | 13.84 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:auto` | 571 | 57.1 | 10005.7 | 399.15 | 1.79 | 78.9% | 13.86 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `long_context` | `llama:none` | 3029 | 404.9 | 7962.7 | 179.85 | 1.00 | 0.0% | 12.19 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:off` | 3029 | 250.2 | 12108.2 | 277.39 | 1.00 | 0.0% | 13.50 | FAIL 13/128 @5 (3746!=17775) | DIFF @22 (m 0.10, gap 0.10) near-tie |
| `long_context` | `llama:ngram-simple` | 3029 | 412.9 | 7673.3 | 172.87 | 1.00 | 0.0% | 15.28 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:suffix` | 3029 | 247.2 | 12253.7 | 277.15 | 2.00 | 50.0% | 13.30 | FAIL 13/128 @5 (3746!=17775) | DIFF @22 (m 0.10, gap 0.10) near-tie |
| `long_context` | `llama:draft-mtp` | 3029 | 476.6 | 6752.9 | 212.06 | 2.46 | 50.3% | 12.79 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:mtp` | 3029 | 250.1 | 12108.8 | 387.99 | 1.92 | 92.4% | 13.84 | FAIL 13/128 @5 (3746!=17775) | DIFF @22 (m 0.10, gap 0.10) near-tie |
| `long_context` | `loopy:auto` | 3029 | 251.8 | 12029.3 | 391.83 | 1.92 | 92.4% | 13.86 | FAIL 13/128 @5 (3746!=17775) | DIFF @22 (m 0.10, gap 0.10) near-tie |
| `story_gen` | `llama:none` | 47 | 79.9 | 1021.7 | 179.67 | 1.00 | 0.0% | 12.19 | PASS 128/128 | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:off` | 47 | 35.9 | 1308.5 | 298.61 | 1.00 | 0.0% | 13.50 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `llama:ngram-simple` | 47 | 80.7 | 991.8 | 178.56 | 1.00 | 0.0% | 15.28 | PASS 128/128 | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:suffix` | 47 | 36.0 | 1304.6 | 301.83 | 1.00 | 0.0% | 13.30 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `llama:draft-mtp` | 47 | 90.6 | 841.5 | 160.28 | 1.73 | 24.9% | 12.79 | FAIL 19/128 @19 (4528!=8545) | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:mtp` | 47 | 36.6 | 1284.3 | 350.13 | 1.57 | 56.8% | 13.84 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `loopy:auto` | 47 | 36.8 | 1278.0 | 350.64 | 1.57 | 56.8% | 13.86 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |

## Precision Reference Parity

Reference: `bench/results/qwen4_f32_reference.json`. Method: GpuQwen4Ref (CUDA f64 reference kernels) token by token, repeating CpuQwen4Model's arithmetic: weights dequantized exactly to f32; matvec dot products accumulated in f64 in the CPU order; f32 activations, f32 KV cache, f32 attention softmax, f32 Gated DeltaNet state; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `loopy:off` | `llama:ngram-simple` | `loopy:suffix` | `llama:draft-mtp` | `loopy:mtp` | `loopy:auto` |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| `short_qa` | 0.073 | 6 | DIFF @12 (m 0.26, gap 0.26) | MATCH 128/128 | DIFF @12 (m 0.26, gap 0.26) | MATCH 128/128 | DIFF @30 (m 0.21, gap 0.21) near-tie | MATCH 128/128 | MATCH 128/128 |
| `code_refactor` | 0.443 | 0 | DIFF @94 (m 0.73, gap 0.73) | DIFF @0 (m 0.73, gap 0.73) | MATCH 128/128 | DIFF @0 (m 0.73, gap 0.73) | DIFF @94 (m 0.73, gap 0.73) | DIFF @0 (m 0.73, gap 0.73) | DIFF @0 (m 0.73, gap 0.73) |
| `long_context` | 0.013 | 8 | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @22 (m 0.10, gap 0.10) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @22 (m 0.10, gap 0.10) near-tie | DIFF @5 (m 0.07, gap 0.07) near-tie | DIFF @22 (m 0.10, gap 0.10) near-tie | DIFF @22 (m 0.10, gap 0.10) near-tie |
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
| `llama:np8` | 8 | 3309.5 | 491.24 | 309.41 | 2535.12 | 61.41 | 1327.3 | N/A | 17.77 | FAIL 4/40 |
| `loopy:batch8` | 8 | 1858.0 | 958.86 | 551.14 | 4515.67 | 119.86 | 274.2 | 382.7 | 12.90 | FAIL 0/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 5493.6 | 484.28 | 372.80 | 3054.46 | 30.27 | 1663.8 | N/A | 19.04 | FAIL 7/80 |
| `loopy:batch16` | 16 | 3215.6 | 1249.33 | 636.89 | 5218.24 | 78.08 | 496.0 | 249.7 | 12.86 | FAIL 0/80 |
