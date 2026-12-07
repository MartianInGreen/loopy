# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-04T07:36:36.025629+00:00`
- Model: `~/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf`
- Assistant MTP model: `~/.cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf`
- Turbo Q2_K model: `~/.cache/loopy/models/google_gemma-4-26B-A4B-it-Q2_K.gguf`
- Interleaved rounds: `3`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 644.54 | 449.47 | 0.70x | 198.59 | 284.78 | 3.8 |
| `pp512` | 901.60 | 551.41 | 0.61x | 567.88 | 928.53 | 1.7 |
| `pp2048` | 781.15 | 506.74 | 0.65x | 2621.78 | 4041.49 | 1.3 |
| `tg128` | 69.62 | 81.07 | 1.16x | 1838.67 | 1578.95 | 206.5 |
| `tg256` | 68.90 | 80.37 | 1.17x | 3715.71 | 3185.15 | 205.6 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short_qa` | `llama:none` | 40 | 155.3 | 263.4 | 68.05 | 1.00 | 0.0% | 10.78 | PASS 128/128 |
| `short_qa` | `loopy:off` | 40 | 227.5 | 175.9 | 84.32 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `short_qa` | `llama:ngram-simple` | 40 | 154.5 | 266.4 | 67.23 | 1.00 | 0.0% | 10.50 | PASS 128/128 |
| `short_qa` | `loopy:suffix` | 40 | 229.6 | 174.3 | 72.93 | 1.13 | 24.2% | 0.57 | PASS 128/128 |
| `short_qa` | `llama:draft-mtp` | 40 | 154.7 | 263.2 | 64.08 | 2.61 | 55.2% | 10.88 | PASS 128/128 |
| `short_qa` | `loopy:mtp` | 40 | 230.0 | 174.0 | 77.73 | 2.70 | 47.1% | 1.28 | PASS 128/128 |
| `short_qa` | `loopy:auto` | 40 | 234.7 | 170.5 | 84.09 | 2.59 | 54.5% | 1.57 | PASS 128/128 |
| `code_refactor` | `llama:none` | 638 | 843.7 | 764.0 | 66.84 | 1.00 | 0.0% | 10.99 | PASS 128/128 |
| `code_refactor` | `loopy:off` | 638 | 1359.0 | 469.5 | 79.73 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `code_refactor` | `llama:ngram-simple` | 638 | 843.9 | 763.0 | 71.74 | 1.19 | 44.4% | 10.76 | PASS 128/128 |
| `code_refactor` | `loopy:suffix` | 638 | 1351.0 | 472.3 | 74.72 | 1.41 | 43.5% | 0.57 | PASS 128/128 |
| `code_refactor` | `llama:draft-mtp` | 638 | 846.3 | 760.2 | 60.56 | 2.61 | 55.2% | 11.10 | PASS 128/128 |
| `code_refactor` | `loopy:mtp` | 638 | 1347.4 | 473.6 | 67.12 | 2.49 | 45.8% | 1.28 | PASS 128/128 |
| `code_refactor` | `loopy:auto` | 638 | 1343.3 | 475.0 | 79.17 | 1.76 | 61.8% | 1.58 | PASS 128/128 |
| `long_context` | `llama:none` | 2049 | 2761.5 | 749.1 | 62.73 | 1.00 | 0.0% | 11.60 | PASS 128/128 |
| `long_context` | `loopy:off` | 2049 | 4502.8 | 455.1 | 75.75 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `long_context` | `llama:ngram-simple` | 2049 | 2729.8 | 758.3 | 56.53 | 1.02 | 3.4% | 11.37 | PASS 128/128 |
| `long_context` | `loopy:suffix` | 2049 | 4475.2 | 457.9 | 55.78 | 1.26 | 20.0% | 0.57 | FAIL 125/128 @6 (1868!=6531) |
| `long_context` | `llama:draft-mtp` | 2049 | 2761.2 | 748.1 | 65.71 | 2.91 | 65.6% | 11.70 | PASS 128/128 |
| `long_context` | `loopy:mtp` | 2049 | 4482.4 | 457.2 | 72.73 | 3.43 | 58.8% | 1.28 | FAIL 125/128 @6 (1868!=6531) |
| `long_context` | `loopy:auto` | 2049 | 4410.0 | 464.7 | 75.21 | 1.81 | 66.3% | 1.58 | FAIL 125/128 @6 (1868!=6531) |
| `story_gen` | `llama:none` | 51 | 181.7 | 330.4 | 67.24 | 1.00 | 0.0% | 11.85 | PASS 128/128 |
| `story_gen` | `loopy:off` | 51 | 213.2 | 239.4 | 83.80 | 1.00 | 0.0% | 0.55 | PASS 128/128 |
| `story_gen` | `llama:ngram-simple` | 51 | 181.0 | 332.5 | 66.53 | 1.00 | 0.0% | 11.62 | PASS 128/128 |
| `story_gen` | `loopy:suffix` | 51 | 209.8 | 243.2 | 73.35 | 1.01 | 4.2% | 0.57 | PASS 128/128 |
| `story_gen` | `llama:draft-mtp` | 51 | 185.1 | 331.5 | 41.78 | 1.71 | 24.3% | 11.96 | PASS 128/128 |
| `story_gen` | `loopy:mtp` | 51 | 210.0 | 243.0 | 66.16 | 1.69 | 40.0% | 1.28 | PASS 128/128 |
| `story_gen` | `loopy:auto` | 51 | 205.1 | 248.8 | 77.69 | 1.27 | 47.4% | 1.58 | PASS 128/128 |

## Concurrent Batch-8 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama:np8` | 8 | 13878.6 | 93.76 | 73.78 | 474.11 | 11.72 | 5000.1 | N/A | 14.64 | FAIL 23/24 |
| `loopy:batch8` | 8 | 19432.1 | 147.88 | 52.70 | 338.62 | 18.48 | 6675.9 | 21.0 | 1.32 | PASS 24/24 |

## Turbo Q2_K Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 631.95 | 333.72 | 0.53x | 202.55 | 383.56 | 3.6 |
| `pp512` | 853.19 | 440.39 | 0.52x | 600.10 | 1162.60 | 1.6 |
| `pp2048` | 603.38 | 406.49 | 0.67x | 3394.21 | 5038.24 | 1.3 |
| `tg128` | 64.33 | 59.82 | 0.93x | 1989.73 | 2139.79 | 144.9 |
| `tg256` | 63.97 | 58.33 | 0.91x | 4002.09 | 4388.68 | 141.1 |

## Turbo Q2_K End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short_qa` | `llama:none` | 40 | 164.6 | 248.1 | 61.71 | 1.00 | 0.0% | 11.67 | PASS 128/128 |
| `short_qa` | `loopy:off` | 40 | 289.1 | 138.4 | 61.59 | 1.00 | 0.0% | 0.80 | FAIL 118/128 @118 (562!=609) |
| `short_qa` | `llama:draft-mtp` | 40 | 162.0 | 250.7 | 63.39 | 2.72 | 60.9% | 12.23 | FAIL 118/128 @118 (562!=609) |
| `short_qa` | `loopy:mtp` | 40 | 290.8 | 137.6 | 49.45 | 2.76 | 51.9% | 1.57 | FAIL 118/128 @118 (562!=609) |
| `short_qa` | `loopy:auto` | 40 | 285.1 | 140.3 | 67.25 | 1.79 | 80.0% | 1.58 | FAIL 118/128 @118 (562!=609) |
| `code_refactor` | `llama:none` | 638 | 869.8 | 739.1 | 60.68 | 1.00 | 0.0% | 11.88 | PASS 128/128 |
| `code_refactor` | `loopy:off` | 638 | 1603.9 | 397.8 | 60.02 | 1.00 | 0.0% | 0.80 | PASS 128/128 |
| `code_refactor` | `llama:draft-mtp` | 638 | 873.7 | 737.0 | 65.88 | 3.05 | 71.1% | 12.44 | FAIL 24/128 @23 (4144!=12986) |
| `code_refactor` | `loopy:mtp` | 638 | 1602.2 | 398.2 | 52.83 | 3.85 | 61.4% | 1.57 | PASS 128/128 |
| `code_refactor` | `loopy:auto` | 638 | 1594.6 | 400.2 | 57.73 | 1.90 | 62.5% | 1.58 | PASS 128/128 |
| `long_context` | `llama:none` | 2049 | 3789.3 | 544.1 | 58.64 | 1.00 | 0.0% | 12.48 | PASS 128/128 |
| `long_context` | `loopy:off` | 2049 | 5501.6 | 372.5 | 57.68 | 1.00 | 0.0% | 0.80 | PASS 128/128 |
| `long_context` | `llama:draft-mtp` | 2049 | 3717.7 | 554.8 | 73.64 | 3.56 | 87.6% | 13.04 | PASS 128/128 |
| `long_context` | `loopy:mtp` | 2049 | 5457.4 | 375.5 | 59.61 | 5.29 | 80.5% | 1.57 | PASS 128/128 |
| `long_context` | `loopy:auto` | 2049 | 5459.4 | 375.3 | 59.20 | 2.02 | 78.0% | 1.58 | PASS 128/128 |
| `story_gen` | `llama:none` | 51 | 187.7 | 313.5 | 62.06 | 1.00 | 0.0% | 12.73 | PASS 128/128 |
| `story_gen` | `loopy:off` | 51 | 232.8 | 219.1 | 61.39 | 1.00 | 0.0% | 0.80 | PASS 128/128 |
| `story_gen` | `llama:draft-mtp` | 51 | 189.3 | 312.6 | 50.98 | 2.21 | 41.2% | 13.29 | PASS 128/128 |
| `story_gen` | `loopy:mtp` | 51 | 236.0 | 216.1 | 52.95 | 1.90 | 54.1% | 1.57 | PASS 128/128 |
| `story_gen` | `loopy:auto` | 51 | 235.5 | 216.6 | 59.63 | 1.28 | 58.3% | 1.58 | PASS 128/128 |
