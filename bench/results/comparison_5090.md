# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-05T02:49:56.265238+00:00`
- Model: `/data/home/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf`
- Assistant MTP model: `/data/home/.cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf`
- Interleaved rounds: `2`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 6425.45 | 4652.72 | 0.72x | 19.92 | 27.51 | 2834.4 |
| `pp512` | 15966.42 | 7979.50 | 0.50x | 32.07 | 64.16 | 1215.1 |
| `pp2048` | 15548.19 | 10321.70 | 0.66x | 131.72 | 198.42 | 392.9 |
| `tg128` | 313.79 | 368.10 | 1.17x | 407.92 | 347.74 | 879.1 |
| `tg256` | 315.35 | 360.69 | 1.14x | 811.80 | 709.75 | 861.4 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short_qa` | `llama:none` | 40 | 104.8 | 390.3 | 288.64 | 1.00 | 0.0% | 14.88 | PASS 128/128 |
| `short_qa` | `loopy:off` | 40 | 24.0 | 1681.8 | 363.83 | 1.00 | 0.0% | 15.07 | PASS 128/128 |
| `short_qa` | `llama:ngram-simple` | 40 | 104.8 | 389.7 | 284.04 | 1.00 | 0.0% | 14.88 | PASS 128/128 |
| `short_qa` | `loopy:suffix` | 40 | 23.9 | 1683.0 | 332.69 | 1.13 | 24.2% | 15.07 | PASS 128/128 |
| `short_qa` | `llama:draft-mtp` | 40 | 105.0 | 388.6 | 363.77 | 2.46 | 50.7% | 14.88 | FAIL 45/128 @43 (6648!=236743) |
| `short_qa` | `loopy:mtp` | 40 | 23.8 | 1689.7 | 366.25 | 2.65 | 52.0% | 15.64 | PASS 128/128 |
| `short_qa` | `loopy:auto` | 40 | 23.8 | 1689.7 | 376.55 | 1.87 | 57.8% | 15.64 | PASS 128/128 |
| `code_refactor` | `llama:none` | 638 | 103.6 | 6884.3 | 284.53 | 1.00 | 0.0% | 14.88 | FAIL 23/128 @22 (624!=106475) |
| `code_refactor` | `loopy:off` | 638 | 73.3 | 8715.2 | 333.24 | 1.00 | 0.0% | 15.07 | PASS 128/128 |
| `code_refactor` | `llama:ngram-simple` | 638 | 96.7 | 7240.8 | 277.06 | 1.00 | 0.0% | 14.88 | FAIL 23/128 @22 (624!=106475) |
| `code_refactor` | `loopy:suffix` | 638 | 73.3 | 8717.3 | 341.90 | 1.41 | 43.5% | 15.07 | PASS 128/128 |
| `code_refactor` | `llama:draft-mtp` | 638 | 97.1 | 7256.1 | 309.69 | 2.06 | 36.3% | 14.88 | FAIL 23/128 @22 (624!=106475) |
| `code_refactor` | `loopy:mtp` | 638 | 73.4 | 8698.4 | 326.03 | 2.59 | 47.9% | 15.64 | PASS 128/128 |
| `code_refactor` | `loopy:auto` | 638 | 73.4 | 8702.6 | 358.30 | 1.72 | 58.2% | 15.65 | PASS 128/128 |
| `long_context` | `llama:none` | 2049 | 256.0 | 9331.4 | 273.15 | 1.00 | 0.0% | 14.88 | FAIL 125/128 @6 (1868!=6531) |
| `long_context` | `loopy:off` | 2049 | 213.3 | 9613.1 | 315.34 | 1.00 | 0.0% | 15.10 | PASS 128/128 |
| `long_context` | `llama:ngram-simple` | 2049 | 246.1 | 9663.0 | 260.52 | 1.02 | 3.4% | 14.88 | FAIL 125/128 @6 (1868!=6531) |
| `long_context` | `loopy:suffix` | 2049 | 213.5 | 9607.0 | 280.68 | 1.23 | 26.1% | 15.10 | PASS 128/128 |
| `long_context` | `llama:draft-mtp` | 2049 | 247.4 | 9599.1 | 399.12 | 2.84 | 64.3% | 14.88 | FAIL 125/128 @6 (1868!=6531) |
| `long_context` | `loopy:mtp` | 2049 | 213.3 | 9614.2 | 369.14 | 3.53 | 61.5% | 15.68 | PASS 128/128 |
| `long_context` | `loopy:auto` | 2049 | 213.1 | 9625.6 | 373.91 | 3.10 | 63.7% | 15.68 | PASS 128/128 |
| `story_gen` | `llama:none` | 51 | 67.3 | 2363.0 | 288.74 | 1.00 | 0.0% | 14.88 | FAIL 104/128 @102 (55816!=70116) |
| `story_gen` | `loopy:off` | 51 | 14.8 | 3456.0 | 364.07 | 1.00 | 0.0% | 15.10 | PASS 128/128 |
| `story_gen` | `llama:ngram-simple` | 51 | 64.8 | 2452.8 | 286.05 | 1.00 | 0.0% | 14.88 | FAIL 104/128 @102 (55816!=70116) |
| `story_gen` | `loopy:suffix` | 51 | 14.8 | 3452.8 | 337.80 | 1.01 | 4.2% | 15.10 | PASS 128/128 |
| `story_gen` | `llama:draft-mtp` | 51 | 69.5 | 2333.0 | 275.25 | 1.78 | 26.8% | 14.88 | FAIL 104/128 @102 (55816!=70116) |
| `story_gen` | `loopy:mtp` | 51 | 14.8 | 3448.7 | 302.08 | 1.59 | 39.2% | 15.68 | PASS 128/128 |
| `story_gen` | `loopy:auto` | 51 | 14.8 | 3445.1 | 341.86 | 1.05 | 26.1% | 15.68 | PASS 128/128 |

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 2211.5 | 575.95 | 463.07 | 2975.60 | 71.99 | 587.7 | N/A | 14.88 | FAIL 4/16 |
| `loopy:batch8` | 8 | 2154.7 | 665.18 | 475.23 | 3053.74 | 83.15 | 343.6 | 586.9 | 15.09 | PASS 16/16 |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np16` | 16 | 3926.7 | 593.94 | 521.56 | 3351.44 | 37.12 | 799.0 | N/A | 14.88 | FAIL 7/32 |
| `loopy:batch16` | 16 | 2900.8 | 1217.04 | 706.00 | 4536.63 | 76.07 | 647.3 | 793.5 | 15.09 | PASS 32/32 |
