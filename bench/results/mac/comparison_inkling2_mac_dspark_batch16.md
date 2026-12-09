# loopy vs llama.cpp Benchmark Comparison

- Timestamp (UTC): `2026-12-09T04:52:39.582032+00:00`
- Model: `/Users/admin/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf`
- Greedy parity reference: `live loopy:off`
- Interleaved rounds: `5`
- Max generated tokens per prompt: `128`
- Draft length: `native defaults (loopy K_max=6, suffix=4; llama.cpp 3)`

## End-to-End Prompt Suite (Median Across Interleaved Rounds)

| Prompt | Engine / Spec | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean Accept | Accept Rate | Peak RSS (GB) | Greedy Parity | Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |

## Concurrent Batch-16 Throughput (Median Across Interleaved Rounds)

| Engine | Slots | Total Wall (ms) | Aggregate Decode (tok/s) | E2E Gen (tok/s) | Aggregate Total (tok/s) | Per-Stream Decode (tok/s) | Mean TTFT (ms) | Eff GB/s | Peak RSS (GB) | Slot Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `loopy:batch16` | 16 | 38432.9 | 80.59 | 53.29 | 458.04 | 5.04 | 10846.7 | 16.3 | 2.99 | PASS 80/80 |
