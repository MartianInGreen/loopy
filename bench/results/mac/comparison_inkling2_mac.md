# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-08T19:13:12.290053+00:00`
- Model: `/Users/admin/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf`
- Greedy parity reference: `bench/results/mac/llama_inkling2_mac_baseline.json`
- Precision reference: `bench/results/mac/inkling2_cpu_ref_short16.json` (Ref Parity column)
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 217.53 | 261.17 | 1.20x | 588.43 | 490.10 | 23.7 |
| `pp512` | 259.80 | 344.82 | 1.33x | 1970.78 | 1484.82 | 7.8 |
| `pp2048` | 229.16 | 330.61 | 1.44x | 8937.07 | 6194.57 | 7.5 |
| `tg128` | 9.11 | 28.58 | 3.14x | 14043.02 | 4479.23 | 91.9 |
| `tg256` | 8.97 | 28.36 | 3.16x | 28543.46 | 9026.08 | 91.2 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 1120.1 | 35.7 | 8.13 | 1.00 | 0.0% | 12.44 | PASS 128/128 | MATCH 16/16 |
| `short_qa` | `llama:ngram-simple` | 40 | 990.3 | 40.4 | 8.46 | 1.02 | 6.1% | 12.48 | PASS 128/128 | MATCH 16/16 |
| `short_qa` | `loopy:off` | 40 | 322.4 | 124.1 | 28.37 | 1.00 | 0.0% | 0.86 | FAIL 97/128 @80 (220!=153946) | MATCH 16/16 |
| `code_refactor` | `llama:none` | 736 | 3646.4 | 202.1 | 6.84 | 1.00 | 0.0% | 12.87 | PASS 128/128 | NO_REF |
| `code_refactor` | `llama:ngram-simple` | 736 | 3619.9 | 203.6 | 7.12 | 1.00 | 0.0% | 12.91 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:off` | 736 | 2474.1 | 297.5 | 26.78 | 1.00 | 0.0% | 0.86 | FAIL 63/128 @63 (153075!=150411) | NO_REF |
| `long_context` | `llama:none` | 3055 | 14966.5 | 204.4 | 5.75 | 1.00 | 0.0% | 13.42 | PASS 128/128 | NO_REF |
| `long_context` | `llama:ngram-simple` | 3055 | 15189.8 | 201.4 | 5.63 | 1.02 | 5.0% | 13.65 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:off` | 3055 | 10117.0 | 302.0 | 25.64 | 1.00 | 0.0% | 0.86 | FAIL 110/128 @110 (154203!=25) | NO_REF |
| `story_gen` | `llama:none` | 58 | 836.4 | 79.1 | 8.15 | 1.00 | 0.0% | 13.50 | PASS 128/128 | NO_REF |
| `story_gen` | `llama:ngram-simple` | 58 | 675.4 | 91.4 | 8.33 | 1.00 | 0.0% | 13.86 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:off` | 58 | 373.8 | 155.2 | 28.26 | 1.00 | 0.0% | 0.86 | FAIL 26/128 @25 (149923!=150900) | NO_REF |

## Precision Reference Parity

Reference: `bench/results/mac/inkling2_cpu_ref_short16.json`. Method: CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in f64; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id.

`m` is the reference top-1 minus top-2 logit at an engine's first divergence and `gap` is how far below the reference's token the engine's token sits. A divergence with `m < 0.25` is marked near-tie: the reference barely prefers its own token there, so fp16 rounding alone can flip it. Ref near-ties counts such steps along the reference's own 128 tokens.

| Prompt | Ref min margin | Ref near-ties | `llama:none` | `llama:ngram-simple` | `loopy:off` |
| --- | ---: | ---: | --- | --- | --- |
| `short_qa` | 0.738 | 0 | MATCH 16/16 | MATCH 16/16 | MATCH 16/16 |
| `code_refactor` | - | - | NO_REF | NO_REF | NO_REF |
| `long_context` | - | - | NO_REF | NO_REF | NO_REF |
| `story_gen` | - | - | NO_REF | NO_REF | NO_REF |

- `llama:none`: 1/4 prompts match the reference; 0 of the divergences are near-ties
- `llama:ngram-simple`: 1/4 prompts match the reference; 0 of the divergences are near-ties
- `loopy:off`: 1/4 prompts match the reference; 0 of the divergences are near-ties

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

Slot parity compares every slot with the same engine's single-stream greedy output (`loopy:off`, `llama:none`).

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 507563.0 | 2.36 | 2.02 | 17.34 | 0.30 | 87908.8 | N/A | 13.94 | NO_REF |
| `loopy:batch8` | 8 | 30472.5 | 59.29 | 33.60 | 288.85 | 7.41 | 8836.8 | 24.0 | 1.72 | PASS 40/40 |
