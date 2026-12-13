# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-13T22:38:26.052976+00:00`
- Model: `/data/home/.cache/loopy/models/Inkling-2-Mini-NVFP4.gguf`
- Greedy parity reference: `live llama:none`
- Precision reference: `bench/results/inkling2_f32_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 3585.19 | 4813.61 | 1.34x | 35.70 | 26.59 | 19289.9 |
| `pp512` | 7654.42 | 11548.75 | 1.51x | 66.89 | 44.33 | 46279.7 |
| `pp2048` | 6757.54 | 17590.24 | 2.60x | 303.07 | 116.43 | 70489.6 |
| `tg128` | 133.09 | 211.66 | 1.59x | 961.76 | 604.75 | 848.2 |
| `tg256` | 134.14 | 210.71 | 1.57x | 1908.43 | 1214.92 | 844.4 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 85.8 | 496.3 | 128.69 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `loopy:off` | 40 | 25.7 | 1554.7 | 210.71 | 1.00 | 0.0% | 18.12 | FAIL 116/128 @101 (26!=11) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `llama:ngram-simple` | 40 | 84.5 | 493.2 | 119.80 | 1.02 | 6.1% | 18.04 | FAIL 111/128 @111 (11!=149880) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `loopy:suffix` | 40 | 26.2 | 1524.9 | 212.19 | 2.90 | 44.2% | 18.13 | FAIL 116/128 @101 (26!=11) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `llama:none` | 736 | 188.9 | 4104.4 | 125.93 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:off` | 736 | 59.1 | 12455.5 | 205.07 | 1.00 | 0.0% | 18.12 | FAIL 24/128 @23 (149895!=150634) | DIFF @23 (m 0.09, gap 0.09) near-tie |
| `code_refactor` | `llama:ngram-simple` | 736 | 192.7 | 4101.5 | 123.15 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:suffix` | 736 | 59.6 | 12353.2 | 180.19 | 2.00 | 20.9% | 18.13 | FAIL 24/128 @23 (149895!=150634) | DIFF @23 (m 0.09, gap 0.09) near-tie |
| `long_context` | `llama:none` | 3055 | 621.4 | 5255.1 | 123.09 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `long_context` | `loopy:off` | 3055 | 187.4 | 16306.0 | 201.01 | 1.00 | 0.0% | 18.13 | FAIL 41/128 @41 (149920!=152914) | DIFF @41 (m 0.05, gap 0.05) near-tie |
| `long_context` | `llama:ngram-simple` | 3055 | 623.5 | 5227.2 | 106.51 | 1.02 | 2.6% | 18.04 | PASS 128/128 | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `long_context` | `loopy:suffix` | 3055 | 189.4 | 16126.6 | 195.01 | 2.89 | 38.7% | 18.14 | FAIL 41/128 @41 (149920!=152914) | DIFF @41 (m 0.05, gap 0.05) near-tie |
| `story_gen` | `llama:none` | 58 | 105.4 | 1026.3 | 127.78 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @110 (m 0.31, gap 0.31) |
| `story_gen` | `loopy:off` | 58 | 29.1 | 1990.8 | 210.18 | 1.00 | 0.0% | 18.14 | FAIL 11/128 @9 (198714!=152182) | DIFF @9 (m 0.09, gap 0.18) near-tie |
| `story_gen` | `llama:ngram-simple` | 58 | 112.5 | 1009.3 | 118.07 | 1.05 | 6.3% | 18.04 | FAIL 110/128 @108 (162160!=154196) | DIFF @108 (m 0.48, gap 0.48) |
| `story_gen` | `loopy:suffix` | 58 | 28.4 | 2043.5 | 210.53 | 2.47 | 40.3% | 18.15 | FAIL 11/128 @9 (198714!=152182) | DIFF @9 (m 0.09, gap 0.18) near-tie |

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
| `llama:np8` | 8 | 4194.9 | 315.67 | 244.10 | 2098.25 | 39.46 | 1372.2 | N/A | 18.04 | FAIL 4/40 |
| `loopy:batch8` | 8 | 2682.0 | 488.27 | 381.81 | 3281.92 | 61.03 | 321.1 | 244.7 | 18.20 | FAIL 0/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 7163.8 | 335.94 | 285.88 | 2457.37 | 21.00 | 1948.5 | N/A | 18.09 | FAIL 3/80 |
| `loopy:batch16` | 16 | 3392.3 | 927.60 | 603.72 | 5189.38 | 57.98 | 621.2 | 232.5 | 18.29 | FAIL 0/80 |
