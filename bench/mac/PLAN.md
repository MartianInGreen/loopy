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

### 2026-12-07 02:37 UTC: f64 reference done

`bench/results/mac/qwen4_iq2xs_f64_reference.json`, 4 prompts x 128 tokens, wall time 41 minutes (short_qa 1.8 min, code_refactor 6.7, long_context 31.6 of which 30.5 is prefill, story_gen 0.9). Prefill ran at 0.55 to 0.60 s/token next to a swapping llama-server, decode at 0.32 to 0.68 s/token. Max RSS 10.1 GB, all of it mmap page cache; peak footprint 615 MB.

llama.cpp greedy (`llama_qwen4_mac_baseline.json`) vs the reference, first divergence and reference margin there:

| Prompt | First divergence | Reference margin | Reference min margin |
| --- | ---: | ---: | ---: |
| short_qa | 92 | 0.097 | 0.004 |
| code_refactor | 103 | 0.381 | 0.075 |
| long_context | 113 | 0.950 | 0.036 |
| story_gen | 11 | 0.091 | 0.005 |

Three of the four are near-ties. long_context diverges at a 0.95-logit margin, which is more than f32 rounding alone explains. llama.cpp's f16 K/V and its f16 Metal matmuls in prefill are the likely causes. The Metal port should match the reference at least as long as llama.cpp does on every prompt.

### 2026-12-07 02:35 UTC: existing loopy-metal tests on the paravirtual GPU

`cargo test -p loopy-metal --release`: 18 passed, 1 failed, 1 ignored (bench). The failure is `test_mmap_nocopy_and_residency_set`: `newResidencySetWithDescriptor` returns an error on the "Apple Paravirtual device". The Gemma engine calls `new_residency_set` with `?` in `gemma4.rs`, `assistant.rs`, `batch.rs` and `kv_cache.rs`, so it would fail to load on this box. Not fixed (Gemma code). The Qwen4 contract makes residency sets optional. Every compute kernel test passed, including simdgroup matrix prefill, flash attention, MoE and LM-head argmax.

### 2026-12-07 03:35 UTC: Qwen4 OPS kernels (branch qwen4-metal-ops)

`shaders/qwen4_ops.metal` plus `src/qwen4_ops.rs` cover every OPS item in `docs/qwen4_metal_port.md`: RMSNorm/grouped/L2 norm, the HC pieces, PLE fusion and the host PLE gather, GDN (conv, beta/g, L2, recurrence for 1, 2..16 with replay, and prefill), gated RMSNorm, QSA prep (q/k norm, partial RoPE, f16 KV append), split-K decode attention with merge, tiled causal prefill attention, the lightning indexer with top-k select, router top-8, Q4_0 embedding and MTP prep.

`cargo test --release -p loopy-metal --test qwen4_ops_test`: 15 passed, 1 ignored (bench), both with random weights and with `LOOPY_QWEN4_GGUF` pointing at the IQ2_XS model. Each test compares the GPU against a CPU f32 mirror and an f64 reference. The GPU error has to stay within 4x the CPU f32 error. In practice it matches or beats it (GDN about 2-4e-7 relative, attention about 3e-7). The bitwise rules hold. Token t of a T-token call equals the 1-token call for GDN, PLE, QSA prep and attention, dense and sparse. Verify(4), then replay(2), then decode gives the same state as decoding token by token.

Timings, release build, median of repeated runs (`bench_qwen4_ops_real_shapes`):

| Kernel | Shape | Time |
| --- | --- | ---: |
| gdn | T=1 | 22.8 us (196 GB/s) |
| gdn | T=4 | 26.7 us |
| gdn | T=16 | 61.6 us |
| gdn | T=512 | 1.63 ms (3.19 us/token) |
| ple_fusion | T=1 | 14.5 us |
| qsa_prep | T=1 | 5.7 us |
| qsa_attn decode | L=128 / 512 / 2048 / 8000 | 50.4 / 55.9 / 78.1 / 269 us |
| qsa_attn verify | L=2048, T=4 | 186.5 us |
| prefill attention, tiled | T=512 at 1536..2048 | 10.5 ms (20.5 us/token) |
| prefill attention, split-K form | same | 14.3 ms |
| indexer_select | L=8000 | 53.4 us |
| embed | T=1 | 4.1 us |
| router_topk | T=1 | 11.4 us |

Verdict: correct and fast enough to start building the engine. Short-context decode attention is the weak spot. A 50 us floor at L=128 means launch and merge overhead dominate, so that is the first thing to tune once the engine runs end to end. Prefill attention uses scalar f32 math. An MMA version could cut the 10.5 ms, but only if it keeps f32 accumulation.
