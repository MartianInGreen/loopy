# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-14T22:35:19.492462+00:00`
- Model: `/data/workspace/ink/Inkling-2-Mini-Base-NVFP4.gguf`
- Greedy parity reference: `live llama:none`
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 2776.49 | 4419.42 | 1.59x | 46.10 | 28.96 | 26038.2 |
| `pp512` | 5834.24 | 10565.09 | 1.81x | 87.76 | 48.46 | 62246.3 |
| `pp2048` | 5181.36 | 17572.83 | 3.39x | 395.26 | 116.54 | 103533.4 |
| `tg128` | 120.18 | 181.48 | 1.51x | 1065.10 | 705.29 | 1069.2 |
| `tg256` | 121.25 | 180.43 | 1.49x | 2111.35 | 1418.86 | 1063.0 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 25 | 122.4 | 213.1 | 116.00 | 1.00 | 0.0% | 23.34 | PASS 128/128 | NO_REF |
| `short_qa` | `loopy:off` | 25 | 23.9 | 1047.2 | 180.46 | 1.00 | 0.0% | 23.49 | FAIL 28/128 @24 (150814!=198387) | NO_REF |
| `code_refactor` | `llama:none` | 632 | 227.3 | 2958.5 | 114.88 | 1.00 | 0.0% | 23.34 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:off` | 632 | 58.6 | 10784.4 | 176.07 | 1.00 | 0.0% | 23.49 | PASS 128/128 | NO_REF |
| `long_context` | `llama:none` | 2911 | 745.6 | 4134.1 | 113.13 | 1.00 | 0.0% | 23.34 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:off` | 2911 | 187.6 | 15519.4 | 172.57 | 1.00 | 0.0% | 23.49 | FAIL 1/128 @0 (197033!=189909) | NO_REF |
| `story_gen` | `llama:none` | 89 | 111.8 | 1421.8 | 116.56 | 1.00 | 0.0% | 23.34 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:off` | 89 | 33.8 | 2635.7 | 179.17 | 1.00 | 0.0% | 23.50 | FAIL 36/128 @35 (220!=152090) | NO_REF |

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 4836.7 | 276.48 | 211.72 | 1723.91 | 34.56 | 1529.1 | N/A | 23.38 | FAIL 10/40 |
| `loopy:batch8` | 8 | 2960.0 | 429.86 | 345.95 | 2816.90 | 53.73 | 316.4 | 316.7 | 23.56 | FAIL 10/40 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 8108.6 | 305.10 | 252.57 | 2056.57 | 19.07 | 2156.5 | N/A | 23.38 | FAIL 19/80 |
| `loopy:batch16` | 16 | 3218.7 | 1003.89 | 636.29 | 5181.05 | 62.74 | 614.6 | 369.9 | 23.66 | FAIL 20/80 |
