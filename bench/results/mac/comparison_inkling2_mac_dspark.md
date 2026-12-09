# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-09T12:22:43.861080+00:00`
- Model: `/Users/admin/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf`
- Assistant MTP model: `/Users/admin/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf`
- Greedy parity reference: `bench/results/mac/llama_inkling2_mac_baseline.json`
- Precision reference: `bench/results/mac/inkling2_f64_reference.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 217.53 | 268.90 | 1.24x | 588.43 | 476.01 | 24.4 |
| `pp512` | 259.80 | 350.33 | 1.35x | 1970.78 | 1461.46 | 7.9 |
| `pp2048` | 229.16 | 335.43 | 1.46x | 8937.07 | 6105.59 | 7.6 |
| `tg128` | 9.11 | 33.69 | 3.70x | 14043.02 | 3799.19 | 108.4 |
| `tg256` | 8.97 | 33.39 | 3.72x | 28543.46 | 7666.16 | 107.4 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 1120.1 | 35.7 | 8.13 | 1.00 | 0.0% | 12.44 | PASS 128/128 | DIFF @80 (m 0.00, gap 0.00) near-tie |
| `short_qa` | `llama:ngram-simple` | 40 | 990.3 | 40.4 | 8.46 | 1.02 | 6.1% | 12.48 | PASS 128/128 | DIFF @80 (m 0.00, gap 0.00) near-tie |
| `short_qa` | `loopy:off` | 40 | 298.1 | 134.2 | 33.44 | 1.00 | 0.0% | 0.88 | FAIL 97/128 @80 (220!=153946) | MATCH 128/128 |
| `short_qa` | `loopy:mtp` | 40 | 299.0 | 133.8 | 37.52 | 1.90 | 69.8% | 1.01 | FAIL 97/128 @80 (220!=153946) | MATCH 128/128 |
| `code_refactor` | `llama:none` | 736 | 3646.4 | 202.1 | 6.84 | 1.00 | 0.0% | 12.87 | PASS 128/128 | DIFF @63 (m 0.15, gap 0.15) near-tie |
| `code_refactor` | `llama:ngram-simple` | 736 | 3619.9 | 203.6 | 7.12 | 1.00 | 0.0% | 12.91 | PASS 128/128 | DIFF @63 (m 0.15, gap 0.15) near-tie |
| `code_refactor` | `loopy:off` | 736 | 2415.7 | 304.7 | 31.21 | 1.00 | 0.0% | 0.88 | FAIL 63/128 @63 (153075!=150411) | DIFF @84 (m 0.03, gap 0.03) near-tie |
| `code_refactor` | `loopy:mtp` | 736 | 2420.3 | 304.1 | 35.68 | 2.00 | 77.8% | 1.01 | FAIL 63/128 @63 (153075!=150411) | DIFF @84 (m 0.03, gap 0.03) near-tie |
| `long_context` | `llama:none` | 3055 | 14966.5 | 204.4 | 5.75 | 1.00 | 0.0% | 13.42 | PASS 128/128 | DIFF @110 (m 0.12, gap 0.12) near-tie |
| `long_context` | `llama:ngram-simple` | 3055 | 15189.8 | 201.4 | 5.63 | 1.02 | 5.0% | 13.65 | PASS 128/128 | DIFF @110 (m 0.12, gap 0.12) near-tie |
| `long_context` | `loopy:off` | 3055 | 10015.6 | 305.0 | 29.71 | 1.00 | 0.0% | 0.88 | FAIL 110/128 @110 (154203!=25) | MATCH 128/128 |
| `long_context` | `loopy:mtp` | 3055 | 10104.3 | 302.3 | 40.98 | 2.86 | 94.3% | 1.01 | FAIL 110/128 @110 (154203!=25) | MATCH 128/128 |
| `story_gen` | `llama:none` | 58 | 836.4 | 79.1 | 8.15 | 1.00 | 0.0% | 13.50 | PASS 128/128 | DIFF @25 (m 0.02, gap 0.02) near-tie |
| `story_gen` | `llama:ngram-simple` | 58 | 675.4 | 91.4 | 8.33 | 1.00 | 0.0% | 13.86 | PASS 128/128 | DIFF @25 (m 0.02, gap 0.02) near-tie |
| `story_gen` | `loopy:off` | 58 | 348.4 | 166.5 | 33.32 | 1.00 | 0.0% | 0.88 | FAIL 26/128 @25 (149923!=150900) | MATCH 128/128 |
| `story_gen` | `loopy:mtp` | 58 | 348.8 | 166.3 | 36.39 | 1.83 | 67.9% | 1.02 | FAIL 26/128 @25 (149923!=150900) | MATCH 128/128 |

## Precision Reference Parity

Reference: `bench/results/mac/inkling2_f64_reference.json`. Method: CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `llama:ngram-simple` | `loopy:off` | `loopy:mtp` |
| --- | ---: | ---: | --- | --- | --- | --- |
| `short_qa` | 0.005 | 8 | DIFF @80 (m 0.00, gap 0.00) near-tie | DIFF @80 (m 0.00, gap 0.00) near-tie | MATCH 128/128 | MATCH 128/128 |
| `code_refactor` | 0.027 | 5 | DIFF @63 (m 0.15, gap 0.15) near-tie | DIFF @63 (m 0.15, gap 0.15) near-tie | DIFF @84 (m 0.03, gap 0.03) near-tie | DIFF @84 (m 0.03, gap 0.03) near-tie |
| `long_context` | 0.046 | 4 | DIFF @110 (m 0.12, gap 0.12) near-tie | DIFF @110 (m 0.12, gap 0.12) near-tie | MATCH 128/128 | MATCH 128/128 |
| `story_gen` | 0.001 | 7 | DIFF @25 (m 0.02, gap 0.02) near-tie | DIFF @25 (m 0.02, gap 0.02) near-tie | MATCH 128/128 | MATCH 128/128 |

- `llama:none`: 0/4 prompts match the reference; 4 of the divergences are near-ties
- `llama:ngram-simple`: 0/4 prompts match the reference; 4 of the divergences are near-ties
- `loopy:off`: 3/4 prompts match the reference; 1 of the divergences are near-ties
- `loopy:mtp`: 3/4 prompts match the reference; 1 of the divergences are near-ties

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

Slot parity compares every slot with the same engine's single-stream greedy output (`loopy:off`, `llama:none`).

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 507563.0 | 2.36 | 2.02 | 17.34 | 0.30 | 87908.8 | N/A | 13.94 | NO_REF |
| `loopy:batch8` | 8 | 27550.3 | 70.33 | 37.17 | 319.49 | 8.79 | 8657.2 | 28.5 | 1.72 | PASS 40/40 |
