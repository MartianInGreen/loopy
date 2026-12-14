# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-14T22:27:22.372402+00:00`
- Model: `/data/home/.cache/loopy/models/Inkling-2-Mini-NVFP4.gguf`
- Greedy parity reference: `live llama:none`
- Precision reference: `bench/results/inkling2_f32_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 2744.46 | 5001.79 | 1.82x | 46.64 | 25.59 | 20044.1 |
| `pp512` | 6715.48 | 12392.23 | 1.85x | 76.24 | 41.32 | 49659.9 |
| `pp2048` | 6492.72 | 20026.03 | 3.08x | 315.43 | 102.27 | 80250.5 |
| `tg128` | 133.15 | 227.67 | 1.71x | 961.31 | 562.21 | 912.3 |
| `tg256` | 134.14 | 226.02 | 1.69x | 1908.51 | 1132.63 | 905.7 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 86.4 | 497.1 | 128.54 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `loopy:off` | 40 | 25.2 | 1589.5 | 225.63 | 1.00 | 0.0% | 18.19 | FAIL 105/128 @103 (220!=180817) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `llama:ngram-simple` | 40 | 86.7 | 497.3 | 120.81 | 1.02 | 6.1% | 18.04 | FAIL 111/128 @111 (11!=149880) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `short_qa` | `loopy:suffix` | 40 | 25.8 | 1553.1 | 229.71 | 2.90 | 44.2% | 18.20 | FAIL 105/128 @103 (220!=180817) | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `llama:none` | 736 | 214.2 | 3590.2 | 124.99 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:off` | 736 | 54.6 | 13490.4 | 218.29 | 1.00 | 0.0% | 18.19 | FAIL 60/128 @59 (25!=154552) | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `llama:ngram-simple` | 736 | 213.9 | 3629.0 | 123.23 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:suffix` | 736 | 54.7 | 13446.6 | 201.65 | 2.38 | 28.0% | 18.21 | FAIL 60/128 @59 (25!=154552) | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `long_context` | `llama:none` | 3055 | 684.3 | 4723.2 | 123.46 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `long_context` | `loopy:off` | 3055 | 167.0 | 18288.5 | 214.14 | 1.00 | 0.0% | 18.20 | FAIL 76/128 @76 (11!=150156) | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `long_context` | `llama:ngram-simple` | 3055 | 689.8 | 4703.0 | 106.67 | 1.02 | 2.6% | 18.04 | PASS 128/128 | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `long_context` | `loopy:suffix` | 3055 | 167.4 | 18247.8 | 196.32 | 2.42 | 30.1% | 18.22 | FAIL 76/128 @76 (11!=150156) | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `story_gen` | `llama:none` | 58 | 111.3 | 1012.5 | 128.36 | 1.00 | 0.0% | 18.04 | PASS 128/128 | DIFF @110 (m 0.31, gap 0.31) |
| `story_gen` | `loopy:off` | 58 | 28.1 | 2062.9 | 224.65 | 1.00 | 0.0% | 18.21 | FAIL 9/128 @9 (198714!=152182) | DIFF @9 (m 0.09, gap 0.18) near-tie |
| `story_gen` | `llama:ngram-simple` | 58 | 112.3 | 1003.8 | 118.42 | 1.05 | 6.3% | 18.04 | FAIL 110/128 @108 (162160!=154196) | DIFF @108 (m 0.48, gap 0.48) |
| `story_gen` | `loopy:suffix` | 58 | 27.5 | 2106.1 | 227.82 | 2.41 | 38.7% | 18.23 | FAIL 9/128 @9 (198714!=152182) | DIFF @9 (m 0.09, gap 0.18) near-tie |

## Precision Reference Parity

Reference: `bench/results/inkling2_f32_reference.json`. Method: CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `loopy:off` | `llama:ngram-simple` | `loopy:suffix` |
| --- | ---: | ---: | --- | --- | --- | --- |
| `short_qa` | 0.035 | 8 | DIFF @52 (m 0.03, gap 0.03) near-tie | DIFF @52 (m 0.03, gap 0.03) near-tie | DIFF @52 (m 0.03, gap 0.03) near-tie | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | 0.015 | 8 | DIFF @29 (m 0.03, gap 0.03) near-tie | DIFF @29 (m 0.03, gap 0.03) near-tie | DIFF @29 (m 0.03, gap 0.03) near-tie | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `long_context` | 0.011 | 4 | DIFF @65 (m 0.01, gap 0.01) near-tie | DIFF @65 (m 0.01, gap 0.01) near-tie | DIFF @65 (m 0.01, gap 0.01) near-tie | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `story_gen` | 0.008 | 6 | DIFF @110 (m 0.31, gap 0.31) | DIFF @9 (m 0.09, gap 0.18) near-tie | DIFF @108 (m 0.48, gap 0.48) | DIFF @9 (m 0.09, gap 0.18) near-tie |

- `llama:none`: 0/4 prompts match the reference; 3 of the divergences are near-ties
- `loopy:off`: 0/4 prompts match the reference; 4 of the divergences are near-ties
- `llama:ngram-simple`: 0/4 prompts match the reference; 3 of the divergences are near-ties
- `loopy:suffix`: 0/4 prompts match the reference; 4 of the divergences are near-ties

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 4346.6 | 308.98 | 235.59 | 2025.04 | 38.62 | 1371.8 | N/A | 18.05 | FAIL 4/40 |
| `loopy:batch8` | 8 | 2541.9 | 508.07 | 402.85 | 3462.74 | 63.51 | 290.4 | 254.7 | 18.27 | FAIL 0/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 7396.9 | 324.38 | 276.87 | 2379.93 | 20.27 | 1827.0 | N/A | 18.09 | FAIL 4/80 |
| `loopy:batch16` | 16 | 2806.1 | 1182.30 | 729.85 | 6273.54 | 73.89 | 562.4 | 296.3 | 18.35 | FAIL 0/80 |
