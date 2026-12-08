# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-08T14:52:38.550951+00:00`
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
| `pp128` | 2589.58 | 6824.91 | 2.64x | 49.43 | 18.75 | 21852.1 |
| `pp512` | 6348.11 | 11531.10 | 1.82x | 80.65 | 44.40 | 36843.0 |
| `pp2048` | 6957.20 | 14720.06 | 2.12x | 294.37 | 139.13 | 47011.7 |
| `tg128` | 158.70 | 315.24 | 1.99x | 806.55 | 406.04 | 999.3 |
| `tg256` | 190.08 | 316.38 | 1.66x | 1346.80 | 809.15 | 1002.8 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 36 | 249.5 | 152.0 | 178.32 | 1.00 | 0.0% | 22.33 | PASS 128/128 | DIFF @12 (m 0.26, gap 0.26) |
| `short_qa` | `loopy:off` | 36 | 29.6 | 1216.6 | 315.13 | 1.00 | 0.0% | 15.05 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `llama:ngram-simple` | 36 | 249.7 | 153.5 | 175.70 | 1.00 | 0.0% | 22.37 | PASS 128/128 | DIFF @12 (m 0.26, gap 0.26) |
| `short_qa` | `loopy:suffix` | 36 | 29.6 | 1217.2 | 315.06 | 2.50 | 30.0% | 15.06 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `llama:draft-mtp` | 36 | 242.0 | 158.9 | 193.36 | 2.25 | 42.5% | 22.80 | FAIL 13/128 @12 (3377!=21397) | DIFF @30 (m 0.21, gap 0.21) near-tie |
| `short_qa` | `loopy:mtp` | 36 | 29.9 | 1202.5 | 534.32 | 2.14 | 77.9% | 15.12 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `short_qa` | `loopy:auto` | 36 | 30.0 | 1202.0 | 533.82 | 2.14 | 77.9% | 15.12 | FAIL 14/128 @12 (3377!=21397) | MATCH 128/128 |
| `code_refactor` | `llama:none` | 571 | 145.6 | 3993.1 | 191.33 | 1.00 | 0.0% | 22.33 | PASS 128/128 | DIFF @94 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:off` | 571 | 49.7 | 11491.4 | 309.72 | 1.00 | 0.0% | 15.05 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `llama:ngram-simple` | 571 | 139.1 | 4202.2 | 177.11 | 1.15 | 17.7% | 22.37 | FAIL 96/128 @94 (11!=7025) | MATCH 128/128 |
| `code_refactor` | `loopy:suffix` | 571 | 49.7 | 11494.5 | 301.08 | 1.00 | 0.0% | 15.07 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `llama:draft-mtp` | 571 | 154.2 | 3747.0 | 230.44 | 2.56 | 54.5% | 22.80 | PASS 128/128 | DIFF @94 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:mtp` | 571 | 53.2 | 10737.3 | 494.56 | 1.95 | 67.4% | 15.12 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `code_refactor` | `loopy:auto` | 571 | 50.2 | 11373.2 | 494.67 | 1.95 | 67.4% | 15.12 | FAIL 0/128 @0 (1206!=550) | DIFF @0 (m 0.73, gap 0.73) |
| `long_context` | `llama:none` | 3029 | 464.4 | 6805.2 | 184.24 | 1.00 | 0.0% | 22.33 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:off` | 3029 | 238.3 | 12710.5 | 290.07 | 1.00 | 0.0% | 15.05 | FAIL 119/128 @119 (6382!=47) | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `llama:ngram-simple` | 3029 | 446.0 | 7075.2 | 177.65 | 1.00 | 0.0% | 22.37 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:suffix` | 3029 | 239.3 | 12657.6 | 292.32 | 2.00 | 50.0% | 15.08 | FAIL 119/128 @119 (6382!=47) | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `llama:draft-mtp` | 3029 | 500.9 | 6287.1 | 219.20 | 2.46 | 50.3% | 22.80 | PASS 128/128 | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:mtp` | 3029 | 240.0 | 12619.5 | 549.16 | 2.42 | 97.4% | 15.12 | FAIL 119/128 @119 (6382!=47) | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `long_context` | `loopy:auto` | 3029 | 240.0 | 12622.0 | 549.19 | 2.42 | 97.4% | 15.12 | FAIL 119/128 @119 (6382!=47) | DIFF @5 (m 0.07, gap 0.07) near-tie |
| `story_gen` | `llama:none` | 47 | 72.5 | 1054.7 | 179.60 | 1.00 | 0.0% | 22.33 | PASS 128/128 | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:off` | 47 | 36.3 | 1295.3 | 312.70 | 1.00 | 0.0% | 15.05 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `llama:ngram-simple` | 47 | 70.2 | 1067.9 | 172.47 | 1.00 | 0.0% | 22.37 | PASS 128/128 | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:suffix` | 47 | 36.3 | 1295.0 | 312.18 | 1.00 | 0.0% | 15.08 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `llama:draft-mtp` | 47 | 81.7 | 932.8 | 159.57 | 1.73 | 24.9% | 22.80 | FAIL 19/128 @19 (4528!=8545) | DIFF @4 (m 1.09, gap 1.09) |
| `story_gen` | `loopy:mtp` | 47 | 36.8 | 1277.7 | 440.15 | 1.65 | 55.6% | 15.12 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |
| `story_gen` | `loopy:auto` | 47 | 36.8 | 1277.8 | 440.11 | 1.65 | 55.6% | 15.12 | FAIL 5/128 @4 (5365!=1160) | DIFF @100 (m 0.51, gap 0.51) |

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
| `llama:np8` | 8 | 3079.3 | 518.66 | 332.54 | 2724.65 | 64.83 | 1204.7 | N/A | 22.37 | FAIL 11/40 |
| `loopy:batch8` | 8 | 1783.2 | 980.87 | 574.24 | 4704.99 | 122.61 | 258.0 | 389.2 | 15.05 | FAIL 0/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 5142.2 | 505.05 | 398.27 | 3263.18 | 31.57 | 1495.2 | N/A | 22.36 | FAIL 12/80 |
| `loopy:batch16` | 16 | 2950.3 | 1373.09 | 694.16 | 5687.48 | 85.82 | 456.2 | 272.3 | 15.05 | FAIL 0/80 |
