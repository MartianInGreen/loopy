# Qwen4-35B-A3B IQ2_XS on the instabox Mac mini VM: ceilings

## Machine

- instabox `macos` template: macOS 26.6.2 VM (`VirtualMac2,1`) on an Apple M4 Pro, 12 vCPU, 16 GB, 128 GB disk.
- The GPU is the `Apple Paravirtual device`. It reports `MTLGPUFamilyApple5`, `Mac2` and `Common1..3`, and not `Apple7` or `Metal3`. simdgroup reductions, `simdgroup_float8x8` matrices and `bfloat` all compile and run on it anyway.
- `recommendedMaxWorkingSetSize` is 10.9 GiB by default and 14.7 GiB after `sudo sysctl iogpu.wired_limit_mb=14336`. `maxBufferLength` is 8 GiB, so weights need more than one `MTLBuffer`.
- Measured with a float4 streaming-read kernel over a 1 GiB buffer: 186 to 237 GB/s, about 200 GB/s typical. The M4 Pro spec is 273 GB/s.
- Measured with a 4-chain FMA kernel: 4.3 TFLOPS fp32. That is a lower bound, since the kernel is latency-bound.
- A dependent dispatch costs 4 to 5 us in a serial encoder and 0.6 to 1 us in a concurrent encoder without barriers. An empty command buffer round trip costs 36 us.

## Model

`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` at revision `ba0c5c9d`, file `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf`, 24,229,947,680 bytes, sha256 `ba60e8649bc513ef28d8da0b2bd9ed647cfc1dc841cf50ccd442f483f8ea6e54`.

| Part | Size | Types |
| --- | ---: | --- |
| Trunk dense, read on every token | 1.418 GiB | Q6_K, Q5_K (HC), F32 (router, norms), BF16 (indexer) |
| Trunk routed experts, 40 x 256 | 9.297 GiB | IQ2_S 4.00, IQ2_XS 4.34, IQ3_XXS 0.96 GiB |
| Output head (`output`, `output_hc_*`) | 0.392 GiB | Q6_K |
| MTP `blk.40` | 0.453 GiB | Q4_K, of which 0.422 GiB is experts |
| `token_embd` | 0.266 GiB | Q4_0, one row per token |
| `per_layer_token_embd` (PLE) | 10.729 GiB | Q4_0, 16 rows of 128 per token, stays on SSD via mmap |

## Decode ceiling

Bytes read per decoded token = trunk dense + 8/256 of trunk experts + output head = **2.255 GB**.

| Bandwidth | Single-stream decode ceiling |
| --- | ---: |
| 200 GB/s (measured typical) | 88.7 tok/s |
| 236 GB/s (measured best) | 104.6 tok/s |
| 273 GB/s (spec) | 121.0 tok/s |

With built-in MTP, one draft token per cycle: verify reads trunk dense + about 15/256 of experts + output head, and the draft reads MTP dense + 8/256 of MTP experts + the LM head (full, or a 16k-token shortlist).

| Draft LM head | Acceptance | GB per cycle | tok/s at 200 GB/s |
| --- | ---: | ---: | ---: |
| Full | 0.6 | 3.00 | 106.8 |
| Full | 0.8 | 3.00 | 120.1 |
| 16k shortlist | 0.6 | 2.60 | 122.9 |
| 16k shortlist | 0.7 | 2.60 | 130.6 |
| 16k shortlist | 0.8 | 2.60 | 138.2 |

3x the llama.cpp baseline decode (46 tok/s) is 138 tok/s. That needs MTP with a shortlist draft head, high acceptance and near-full bandwidth. Plain decode tops out near 2 to 2.3x.

## Prefill ceiling

FLOPs per token are about 2 x active parameters, roughly 2 x 3.4 B = 6.8 GFLOP, plus attention on 10 QSA layers and the chunked GDN recurrence on 30 layers. At an assumed 50% of a ~8 TFLOPS fp16 simdgroup-matrix peak, the practical ceiling is about 600 tok/s. The peak is not measured yet, so measure it before relying on this.
