# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-11T06:38:46.197560+00:00`
- Model: `/Users/admin/.cache/loopy/models/gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf`
- Assistant MTP model: `/Users/admin/.cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf`
- Greedy parity reference: `bench/results/mac/llama_gemma4_26b_a4b_mac_baseline.json`
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, or 3 for MoE models with IQ-quantized experts; suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 512.43 | 575.27 | 1.12x | 249.79 | 222.50 | 5.5 |
| `pp512` | 673.47 | 711.17 | 1.06x | 760.24 | 719.94 | 1.8 |
| `pp2048` | 634.31 | 666.40 | 1.05x | 3228.71 | 3073.24 | 1.2 |
| `tg128` | 55.89 | 64.66 | 1.16x | 2290.11 | 1979.61 | 172.2 |
| `tg256` | 55.66 | 64.24 | 1.15x | 4599.66 | 3985.32 | 171.9 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 519.4 | 77.2 | 54.47 | 1.00 | 0.0% | 12.05 | PASS 128/128 | NO_REF |
| `short_qa` | `llama:draft-mtp` | 40 | 501.8 | 79.9 | 65.68 | 3.05 | 69.9% | 12.61 | PASS 128/128 | NO_REF |
| `short_qa` | `loopy:off` | 40 | 131.2 | 305.0 | 64.24 | 1.00 | 0.0% | 0.80 | FAIL 87/128 @74 (13217!=1458) | NO_REF |
| `short_qa` | `loopy:mtp` | 40 | 130.8 | 306.2 | 87.22 | 2.65 | 73.8% | 1.59 | FAIL 87/128 @74 (13217!=1458) | NO_REF |
| `code_refactor` | `llama:none` | 638 | 1290.1 | 495.5 | 53.06 | 1.00 | 0.0% | 12.07 | PASS 128/128 | NO_REF |
| `code_refactor` | `llama:draft-mtp` | 638 | 1260.9 | 507.0 | 63.08 | 3.05 | 71.7% | 12.62 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:off` | 638 | 946.9 | 673.8 | 61.14 | 1.00 | 0.0% | 0.81 | FAIL 50/128 @50 (4144!=795) | NO_REF |
| `code_refactor` | `loopy:mtp` | 638 | 947.3 | 673.6 | 87.33 | 2.82 | 78.1% | 1.59 | FAIL 50/128 @50 (4144!=795) | NO_REF |
| `long_context` | `llama:none` | 2049 | 3306.2 | 620.6 | 51.96 | 1.00 | 0.0% | 12.07 | PASS 128/128 | NO_REF |
| `long_context` | `llama:draft-mtp` | 2049 | 3297.3 | 622.3 | 63.23 | 3.20 | 75.9% | 12.63 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:off` | 2049 | 3110.8 | 658.7 | 58.99 | 1.00 | 0.0% | 0.81 | FAIL 20/128 @18 (49263!=13768) | NO_REF |
| `long_context` | `loopy:mtp` | 2049 | 3117.1 | 657.4 | 82.19 | 3.02 | 81.7% | 1.59 | FAIL 20/128 @18 (49263!=13768) | NO_REF |
| `story_gen` | `llama:none` | 51 | 155.0 | 331.2 | 54.39 | 1.00 | 0.0% | 12.07 | PASS 128/128 | NO_REF |
| `story_gen` | `llama:draft-mtp` | 51 | 155.0 | 330.7 | 51.07 | 2.33 | 45.9% | 12.63 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:off` | 51 | 147.9 | 345.0 | 63.98 | 1.00 | 0.0% | 0.81 | FAIL 29/128 @28 (35197!=236743) | NO_REF |
| `story_gen` | `loopy:mtp` | 51 | 145.8 | 349.8 | 74.41 | 1.95 | 61.4% | 1.59 | FAIL 29/128 @28 (35197!=236743) | NO_REF |
