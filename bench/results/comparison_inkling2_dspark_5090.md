# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-13T09:29:33.991728+00:00`
- Model: `/data/home/.cache/loopy/models/Inkling-2-Mini-NVFP4.gguf`
- Assistant MTP model: `/data/home/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf`
- Greedy parity reference: `live loopy:off`
- Precision reference: `bench/results/inkling2_f32_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | N/A | 4036.36 | N/A | N/A | 31.71 | 16175.2 |
| `pp512` | N/A | 10082.67 | N/A | N/A | 50.78 | 40404.6 |
| `pp2048` | N/A | 15935.52 | N/A | N/A | 128.52 | 63858.6 |
| `tg128` | N/A | 211.54 | N/A | N/A | 605.10 | 847.7 |
| `tg256` | N/A | 210.59 | N/A | N/A | 1215.61 | 843.9 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `loopy:mtp` | 40 | 32.1 | 1247.7 | 243.68 | 2.63 | 68.4% | 18.69 | NO_REF | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:mtp` | 736 | 72.8 | 10116.1 | 235.41 | 2.52 | 67.7% | 18.69 | NO_REF | DIFF @23 (m 0.09, gap 0.09) near-tie |
| `long_context` | `loopy:mtp` | 3055 | 233.2 | 13102.4 | 283.36 | 3.32 | 81.9% | 18.69 | NO_REF | DIFF @41 (m 0.05, gap 0.05) near-tie |
| `story_gen` | `loopy:mtp` | 58 | 32.8 | 1766.5 | 216.10 | 2.21 | 55.8% | 18.69 | NO_REF | DIFF @9 (m 0.09, gap 0.18) near-tie |

## Precision Reference Parity

Reference: `bench/results/inkling2_f32_reference.json`. Method: CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `loopy:mtp` |
| --- | ---: | ---: | --- |
| `short_qa` | 0.035 | 8 | DIFF @52 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | 0.015 | 8 | DIFF @23 (m 0.09, gap 0.09) near-tie |
| `long_context` | 0.011 | 4 | DIFF @41 (m 0.05, gap 0.05) near-tie |
| `story_gen` | 0.008 | 6 | DIFF @9 (m 0.09, gap 0.18) near-tie |

- `loopy:mtp`: 0/4 prompts match the reference; 4 of the divergences are near-ties
