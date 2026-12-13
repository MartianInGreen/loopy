# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-13T09:28:43.698909+00:00`
- Model: `/data/home/.cache/loopy/models/Inkling-2-Mini-NVFP4.gguf`
- Greedy parity reference: `live llama:none`
- Precision reference: `bench/results/inkling2_f32_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 3585.25 | 4036.16 | 1.13x | 35.70 | 31.71 | 16174.4 |
| `pp512` | 7654.56 | 10095.79 | 1.32x | 66.89 | 50.71 | 40457.1 |
| `pp2048` | 6757.49 | 15979.53 | 2.36x | 303.07 | 128.16 | 64034.7 |
| `tg128` | 133.19 | 211.70 | 1.59x | 961.01 | 604.62 | 848.4 |
| `tg256` | 134.15 | 210.72 | 1.57x | 1908.34 | 1214.90 | 844.4 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 84.5 | 499.6 | 127.50 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `loopy:off` | 40 | 33.2 | 1204.1 | 210.68 | 1.00 | 0.0% | 18.11 | FAIL 116/128 @101 (26!=11) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `llama:ngram-simple` | 40 | 87.5 | 497.8 | 120.79 | 1.02 | 6.1% | 18.04 | FAIL 111/128 @111 (11!=149880) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `loopy:suffix` | 40 | 33.8 | 1183.1 | 212.20 | 2.90 | 44.2% | 18.12 | FAIL 116/128 @101 (26!=11) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `llama:none` | 736 | 189.3 | 4090.8 | 124.82 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:off` | 736 | 68.3 | 10781.0 | 205.06 | 1.00 | 0.0% | 18.11 | FAIL 24/128 @23 (149895!=150634) | DIFF @23 (m 0.09, gap 0.09) near-tie |
| `code_refactor` | `llama:ngram-simple` | 736 | 189.8 | 4113.5 | 123.27 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:suffix` | 736 | 68.8 | 10701.3 | 180.23 | 2.00 | 20.9% | 18.12 | FAIL 24/128 @23 (149895!=150634) | DIFF @23 (m 0.09, gap 0.09) near-tie |
| `long_context` | `llama:none` | 3055 | 621.4 | 5221.8 | 123.35 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `long_context` | `loopy:off` | 3055 | 207.9 | 14692.5 | 200.97 | 1.00 | 0.0% | 18.11 | FAIL 41/128 @41 (149920!=152914) | DIFF @41 (m 0.05, gap 0.05) near-tie |
| `long_context` | `llama:ngram-simple` | 3055 | 623.6 | 5237.5 | 106.09 | 1.02 | 2.6% | 18.04 | PASS 128/128 | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `long_context` | `loopy:suffix` | 3055 | 210.2 | 14535.8 | 194.99 | 2.89 | 38.7% | 18.13 | FAIL 41/128 @41 (149920!=152914) | DIFF @41 (m 0.05, gap 0.05) near-tie |
| `story_gen` | `llama:none` | 58 | 107.6 | 1025.9 | 127.58 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @110 (m 0.31, gap 0.31) |
| `story_gen` | `loopy:off` | 58 | 36.8 | 1577.2 | 210.18 | 1.00 | 0.0% | 18.12 | FAIL 11/128 @9 (198714!=152182) | DIFF @9 (m 0.09, gap 0.18) near-tie |
| `story_gen` | `llama:ngram-simple` | 58 | 111.6 | 1009.2 | 118.63 | 1.05 | 6.3% | 18.04 | FAIL 110/128 @108 (162160!=154196) | DIFF @108 (m 0.48, gap 0.48) |
| `story_gen` | `loopy:suffix` | 58 | 36.2 | 1604.1 | 210.56 | 2.47 | 40.3% | 18.14 | FAIL 11/128 @9 (198714!=152182) | DIFF @9 (m 0.09, gap 0.18) near-tie |

## Precision Reference Parity

Reference: `bench/results/inkling2_f32_reference.json`. Method: CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `loopy:off` | `llama:ngram-simple` | `loopy:suffix` |
| --- | ---: | ---: | --- | --- | --- | --- |
| `short_qa` | 0.035 | 8 | DIFF @52 (m 0.03, gap 0.03) near-tie | DIFF @52 (m 0.03, gap 0.03) near-tie | DIFF @52 (m 0.03, gap 0.03) near-tie | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | 0.015 | 8 | DIFF @29 (m 0.03, gap 0.03) near-tie | DIFF @23 (m 0.09, gap 0.09) near-tie | DIFF @29 (m 0.03, gap 0.03) near-tie | DIFF @23 (m 0.09, gap 0.09) near-tie |
| `long_context` | 0.011 | 4 | DIFF @65 (m 0.01, gap 0.01) near-tie | DIFF @41 (m 0.05, gap 0.05) near-tie | DIFF @65 (m 0.01, gap 0.01) near-tie | DIFF @41 (m 0.05, gap 0.05) near-tie |
| `story_gen` | 0.008 | 6 | DIFF @110 (m 0.31, gap 0.31) | DIFF @9 (m 0.09, gap 0.18) near-tie | DIFF @108 (m 0.48, gap 0.48) | DIFF @9 (m 0.09, gap 0.18) near-tie |

- `llama:none`: 0/4 prompts match the reference; 3 of the divergences are near-ties
- `loopy:off`: 0/4 prompts match the reference; 4 of the divergences are near-ties
- `llama:ngram-simple`: 0/4 prompts match the reference; 3 of the divergences are near-ties
- `loopy:suffix`: 0/4 prompts match the reference; 4 of the divergences are near-ties

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 4135.1 | 317.23 | 247.64 | 2128.63 | 39.65 | 1208.3 | N/A | 18.04 | FAIL 5/40 |
| `loopy:batch8` | 8 | 2778.5 | 487.13 | 368.54 | 3167.87 | 60.89 | 371.3 | 244.2 | 18.19 | FAIL 0/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 7180.2 | 333.19 | 285.23 | 2451.75 | 20.82 | 1853.1 | N/A | 18.09 | FAIL 3/80 |
| `loopy:batch16` | 16 | 3598.4 | 919.62 | 569.14 | 4892.14 | 57.48 | 719.3 | 230.5 | 18.28 | FAIL 0/80 |
