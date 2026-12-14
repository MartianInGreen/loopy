# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-14T22:28:12.896034+00:00`
- Model: `/data/home/.cache/loopy/models/Inkling-2-Mini-NVFP4.gguf`
- Assistant MTP model: `/data/home/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf`
- Greedy parity reference: `live loopy:off`
- Precision reference: `bench/results/inkling2_f32_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | N/A | 5004.42 | N/A | N/A | 25.58 | 20054.5 |
| `pp512` | N/A | 12403.57 | N/A | N/A | 41.28 | 49705.2 |
| `pp2048` | N/A | 19955.09 | N/A | N/A | 102.63 | 79966.3 |
| `tg128` | N/A | 227.23 | N/A | N/A | 563.29 | 910.6 |
| `tg256` | N/A | 225.52 | N/A | N/A | 1135.14 | 903.7 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `loopy:mtp` | 40 | 25.8 | 1552.0 | 276.82 | 2.88 | 86.1% | 18.82 | NO_REF | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:mtp` | 736 | 57.0 | 12902.8 | 306.24 | 3.19 | 82.3% | 18.82 | NO_REF | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `long_context` | `loopy:mtp` | 3055 | 179.2 | 17051.0 | 316.57 | 3.24 | 90.2% | 18.82 | NO_REF | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `story_gen` | `loopy:mtp` | 58 | 26.1 | 2224.7 | 262.34 | 2.81 | 80.6% | 18.82 | NO_REF | DIFF @9 (m 0.09, gap 0.18) near-tie |

## Precision Reference Parity

Reference: `bench/results/inkling2_f32_reference.json`. Method: CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `loopy:mtp` |
| --- | ---: | ---: | --- |
| `short_qa` | 0.035 | 8 | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | 0.015 | 8 | DIFF @29 (m 0.03, gap 0.03) near-tie |
| `long_context` | 0.011 | 4 | DIFF @65 (m 0.01, gap 0.01) near-tie |
| `story_gen` | 0.008 | 6 | DIFF @9 (m 0.09, gap 0.18) near-tie |

- `loopy:mtp`: 0/4 prompts match the reference; 4 of the divergences are near-ties
