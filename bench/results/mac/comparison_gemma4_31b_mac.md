# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-10T19:49:16.838352+00:00`
- Model: `/Users/admin/.cache/loopy/models/gemma-4-31B-it-UD-IQ3_XXS.gguf`
- Assistant MTP model: `/Users/admin/.cache/loopy/models/MTP/mtp-gemma-4-31B-it-Q8_0.gguf`
- Greedy parity reference: `bench/results/mac/llama_gemma4_31b_mac_baseline.json`
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## Synthetic Throughput (Median Across Interleaved Rounds)

| Case | llama.cpp tok/s | loopy tok/s | Speedup | llama.cpp ms | loopy ms | loopy GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 82.99 | 96.54 | 1.16x | 1542.33 | 1325.94 | 9.0 |
| `pp512` | 87.14 | 94.99 | 1.09x | 5875.87 | 5390.00 | 8.7 |
| `pp2048` | 83.97 | 89.64 | 1.07x | 24388.21 | 22847.60 | 8.4 |
| `tg128` | 10.21 | 13.33 | 1.31x | 12541.03 | 9601.40 | 160.3 |
| `tg256` | 10.16 | 13.38 | 1.32x | 25187.18 | 19139.48 | 160.3 |

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `short_qa` | `llama:none` | 40 | 1106.4 | 36.2 | 10.20 | 1.00 | 0.0% | 13.67 | PASS 128/128 | NO_REF |
| `short_qa` | `llama:draft-mtp` | 40 | 1117.2 | 36.0 | 19.77 | 2.91 | 65.1% | 14.05 | PASS 128/128 | NO_REF |
| `short_qa` | `loopy:off` | 40 | 696.1 | 57.5 | 13.01 | 1.00 | 0.0% | 1.43 | PASS 128/128 | NO_REF |
| `short_qa` | `loopy:mtp` | 40 | 695.0 | 57.6 | 23.66 | 3.53 | 42.7% | 2.24 | PASS 128/128 | NO_REF |
| `code_refactor` | `llama:none` | 638 | 7744.8 | 82.4 | 9.79 | 1.00 | 0.0% | 13.67 | PASS 128/128 | NO_REF |
| `code_refactor` | `llama:draft-mtp` | 638 | 7748.5 | 82.5 | 19.21 | 3.05 | 70.5% | 14.07 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:off` | 638 | 6787.2 | 94.0 | 12.73 | 1.00 | 0.0% | 1.43 | PASS 128/128 | NO_REF |
| `code_refactor` | `loopy:mtp` | 638 | 6786.1 | 94.0 | 23.46 | 3.85 | 48.5% | 2.24 | PASS 128/128 | NO_REF |
| `long_context` | `llama:none` | 2049 | 25199.1 | 81.4 | 9.72 | 1.00 | 0.0% | 13.67 | PASS 128/128 | NO_REF |
| `long_context` | `llama:draft-mtp` | 2049 | 24993.4 | 82.0 | 19.81 | 3.12 | 75.0% | 14.08 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:off` | 2049 | 23002.8 | 89.1 | 12.37 | 1.00 | 0.0% | 1.43 | PASS 128/128 | NO_REF |
| `long_context` | `loopy:mtp` | 2049 | 22930.0 | 89.4 | 25.79 | 4.54 | 63.1% | 2.24 | PASS 128/128 | NO_REF |
| `story_gen` | `llama:none` | 51 | 764.7 | 67.1 | 10.19 | 1.00 | 0.0% | 13.67 | PASS 128/128 | NO_REF |
| `story_gen` | `llama:draft-mtp` | 51 | 760.0 | 67.2 | 16.33 | 2.37 | 47.4% | 14.08 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:off` | 51 | 670.4 | 76.1 | 13.20 | 1.00 | 0.0% | 1.43 | PASS 128/128 | NO_REF |
| `story_gen` | `loopy:mtp` | 51 | 669.2 | 76.2 | 18.67 | 2.76 | 29.5% | 2.24 | PASS 128/128 | NO_REF |
