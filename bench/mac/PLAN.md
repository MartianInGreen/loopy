# Qwen4-35B-A3B IQ2_XS on the instabox Mac mini: experiment log

Targets from the user: baseline decode and prefill tok/s today, then at least 3x tok/s on the Mac GPU with the same accuracy. Ceilings are in [THEORY.md](THEORY.md).

Box: `loopy-macmini` (instabox `macos`, M4 Pro VM, 16 GB). Helper: `scripts/instabox_mac.sh`. Every GPU job takes the box lock in `bench/mac/gpu_lock.sh`.

System state changed on the box: `sudo sysctl iogpu.wired_limit_mb=14336` (default 0, which gives a 10.9 GiB GPU working set). llama.cpp at `56354d96` carries a 7-line patch that enables simdgroup reductions, simdgroup matrices and bfloat when `GGML_METAL_FORCE_SIMDGROUP=1` is set (`~/logs/llama_force_simdgroup.patch` on the box).

## Log

### 2026-12-07 01:10 UTC: llama.cpp smoke tests

| Config | pp128 tok/s | tg32 tok/s |
| --- | ---: | ---: |
| Stock llama.cpp (Apple5 detected, most ops fall back to CPU/BLAS) | 28.8 | 3.95 |
| `GGML_METAL_FORCE_SIMDGROUP=1`, default wired limit | OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) | |
| Forced simdgroup, wired limit 14336, `-lm mmap` | 429.1 | 46.0 |
| Forced simdgroup, wired limit 14336, `-lm none` | 269.7 | 43.1 |

The baseline is forced simdgroup with mmap load, the fastest config that runs fully on the GPU.

### 2026-12-07 01:25 UTC: CPU dequant for IQ2_XS, IQ2_S, IQ3_XXS, Q5_K

`crates/loopy-gguf` now dequantizes all four types. `tests/ggml_dequant.rs` checks them bit for bit against ggml's own `to_float` output (fixtures from `tools/ggml_dequant_fixtures.c`, built against llama.cpp 56354d96's libggml-base on the box): 16 random blocks, 2 ggml-quantized gaussian rows, and 3 real rows of the model per type. All 4 x 3 fixture sets match exactly, so ggml's Q5_K `d1*q - m1` is not FMA-contracted and the Rust port must not fuse it either.

### 2026-12-07 01:56 UTC: CPU reference runs on the IQ2_XS GGUF

`loopy reference --device cpu` needed no config or tensor-name changes, only the new dequant types. It streams expert rows from the mmap (peak footprint 228 MB, no f32 copies of experts). short_qa, 8 greedy tokens, f64 accum, 8 threads: `[2, 8169, 20094, 13453, 37539, 16923, 89583, 5577]`, identical to llama.cpp's first 8. Step 0 margin is only 0.117 logits. Speed with a llama-server job thrashing swap next to it: 0.70 s per decoded token.

### 2026-12-07 02:10 UTC: full f64 reference started

`bench/mac/qwen4_f64_reference.sh` (detached, 10 threads, nice 5, no GPU) writes `bench/results/mac/qwen4_iq2xs_f64_reference.json` after each prompt. Measured: prefill about 0.55 s/token, decode about 0.68 s/token, so all 4 prompts x 128 tokens (3,683 prompt + 512 decode forwards) take about 45 minutes. Memory: peak footprint 228 MB plus page cache for the weights it touches.

llama.cpp greedy vs this reference so far: short_qa first diverges at step 92 (reference margin 0.097), code_refactor at step 103 (margin 0.381). Both are near-ties, and llama.cpp matches the reference before them.
