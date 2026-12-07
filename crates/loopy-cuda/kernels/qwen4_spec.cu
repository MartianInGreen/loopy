// Speculative-decoding helpers for the Qwen4 MTP draft head.
//
// The draft LM head only proposes tokens. The verify pass recomputes every position with the
// exact decode kernels, so the draft head may use a vocabulary shortlist and its own
// arithmetic without changing the generated text. It reads rows [0, n_base) of the Q8_0
// output matrix (BPE ids are roughly frequency ordered) plus an optional device list of extra
// row ids (prompt and history tokens above n_base), and reports the argmax token together
// with its softmax probability over the rows it scanned. The probability drives the adaptive
// draft length on the host.
#include "common.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

namespace {

constexpr uint32_t kDraftHeadWarps = 8u;
constexpr uint32_t kDraftDp4aWarps = 16u;
constexpr uint32_t kDraftHeadMaxGroups = 2048u;

struct alignas(8) DraftQ8_1Blk {
    int32_t qs[8];
    float d;
    float pad;
};
static_assert(sizeof(DraftQ8_1Blk) == 40, "DraftQ8_1Blk must be 40 bytes");

static int draft_sm_count() {
    static int cached_sm = 0;
    if (cached_sm > 0) return cached_sm;
    int dev = 0;
    int sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sms > 0) {
        cached_sm = sms;
        return sms;
    }
    return 128;
}

static uint32_t draft_wave_mult() {
    static const uint32_t mult = [] {
        const char* e = getenv("LOOPY_QWEN4_DRAFT_WAVE");
        const int v = (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        return static_cast<uint32_t>(v < 1 ? 1 : (v > 12 ? 12 : v));
    }();
    return mult;
}

static bool draft_legacy_enabled() {
    static const bool on = [] {
        const char* e = getenv("LOOPY_QWEN4_DRAFT_LEGACY");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

// Merges (v1, s1) into (v, s), where s is sum(exp(l - v)) over the rows seen so far.
__device__ __forceinline__ void lse_merge(float& v, float& s, float v1, float s1) {
    if (v1 == -INFINITY) return;
    if (v1 > v) {
        s = s * __expf(v - v1) + s1;
        v = v1;
    } else {
        s += s1 * __expf(v1 - v);
    }
}

__device__ __forceinline__ uint2 draft_s8x4_to_h2u2_scaled(uint32_t q, __half2 d2) {
    const uint32_t u = q ^ 0x80808080u;
    const __half2 bias = __floats2half2_rn(1152.0f, 1152.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x64646464u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x64646464u, 0x4342u);
#else
    w0.u32 = (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8) | 0x64006400u;
    w1.u32 = ((u >> 16) & 0x000000FFu) | (((u >> 16) & 0x0000FF00u) << 8) | 0x64006400u;
#endif
    w0.h2 = __hmul2(__hsub2(w0.h2, bias), d2);
    w1.h2 = __hmul2(__hsub2(w1.h2, bias), d2);
    return make_uint2(w0.u32, w1.u32);
}

__device__ __forceinline__ float draft_dot_h2x4_u4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3, uint4 xv
) {
    Half2U32 x0, x1, x2, x3;
    x0.u32 = xv.x;
    x1.u32 = xv.y;
    x2.u32 = xv.z;
    x3.u32 = xv.w;
    const float2 wf0 = __half22float2(w0), xf0 = __half22float2(x0.h2);
    const float2 wf1 = __half22float2(w1), xf1 = __half22float2(x1.h2);
    const float2 wf2 = __half22float2(w2), xf2 = __half22float2(x2.h2);
    const float2 wf3 = __half22float2(w3), xf3 = __half22float2(x3.h2);
    float acc0 = fmaf(wf0.x, xf0.x, wf0.y * xf0.y);
    float acc1 = fmaf(wf1.x, xf1.x, wf1.y * xf1.y);
    acc0 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc0));
    acc1 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc1));
    return acc0 + acc1;
}

__device__ __forceinline__ float draft_dot_q8_x8_h2_u4(uint2 q, __half d_h, uint4 xv) {
    const __half2 d2 = __half2half2(d_h);
    const uint2 a = draft_s8x4_to_h2u2_scaled(q.x, d2);
    const uint2 b = draft_s8x4_to_h2u2_scaled(q.y, d2);
    Half2U32 w0, w1, w2, w3;
    w0.u32 = a.x;
    w1.u32 = a.y;
    w2.u32 = b.x;
    w3.u32 = b.y;
    return draft_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, xv);
}

// CTA-cooperative quantization of n_blocks*32 floats into 8B-aligned linear Q8_1 blocks in SMEM.
// Uses loopy_ld_act so PDL dependencies remain intact. Caller must __syncthreads() after.
__device__ __forceinline__ void draft_quantize_x_to_q8_1_smem(
    const float* __restrict__ x,
    uint32_t n_blocks,
    DraftQ8_1Blk* __restrict__ smem_q8
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t blk_tid = threadIdx.x >> 3;
    const uint32_t blks_per_iter = blockDim.x >> 3;

    for (uint32_t b_base = 0u; b_base < n_blocks; b_base += blks_per_iter) {
        const uint32_t b = b_base + blk_tid;
        const bool valid = (b < n_blocks);
        const float4 v = valid
            ? loopy_ld_act(&x4[static_cast<size_t>(b) * 8u + sub_lane])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        const uint32_t b0 = static_cast<uint32_t>(__float2int_rn(v.x * id)) & 0xFFu;
        const uint32_t b1 = static_cast<uint32_t>(__float2int_rn(v.y * id)) & 0xFFu;
        const uint32_t b2 = static_cast<uint32_t>(__float2int_rn(v.z * id)) & 0xFFu;
        const uint32_t b3 = static_cast<uint32_t>(__float2int_rn(v.w * id)) & 0xFFu;
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

        if (valid) {
            smem_q8[b].qs[sub_lane] = static_cast<int32_t>(packed);
            if (sub_lane == 0u) {
                smem_q8[b].d = d;
            }
        }
    }
}

__device__ __forceinline__ int32_t draft_dp4a_s8x4(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    return dp4a_s8x4_fallback(a, b, c);
#endif
}

template <uint32_t R, uint32_t NPF, bool CALC_LSE>
__global__ void __launch_bounds__(512) qwen4_draft_head_q8_0_dp4a_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_base,
    uint32_t n_cols,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    float* __restrict__ partial_sums
) {
    extern __shared__ DraftQ8_1Blk s_q8[];
    __shared__ float s_v[kDraftDp4aWarps];
    __shared__ float s_s[kDraftDp4aWarps];
    __shared__ uint32_t s_i[kDraftDp4aWarps];

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g0 = blockIdx.x * kDraftDp4aWarps + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const bool pf_ok = (NPF > 0u) && ((g0 * R + (R - 1u)) < n_base);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (pf_ok) {
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const size_t row_blk = static_cast<size_t>(g0 * R + rr) * n_blocks;
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                        pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    draft_quantize_x_to_q8_1_smem(x, n_blocks, s_q8);
    __syncthreads();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t n_row_groups = (n_total + R - 1u) / R;

    float best_v = -INFINITY;
    float sum = 0.0f;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t g = g0; g < n_row_groups; g += gridDim.x * kDraftDp4aWarps) {
        const uint32_t base_idx = g * R;
        uint32_t r_id[R];
        float acc[R];
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t idx = base_idx + rr;
            r_id[rr] = (idx < n_total) ? ((idx < n_base) ? idx : loopy_ld_act(&extra_ids[idx - n_base])) : 0xFFFFFFFFu;
            acc[rr] = 0.0f;
        }
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0 && pf_ok) {
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                        const float xd = s_q8[b].d;
#pragma unroll
                        for (uint32_t rr = 0u; rr < R; ++rr) {
                            const int32_t dp = draft_dp4a_s8x4(
                                static_cast<int32_t>(pq[rr][i].y),
                                static_cast<int32_t>(xq.y),
                                draft_dp4a_s8x4(static_cast<int32_t>(pq[rr][i].x), static_cast<int32_t>(xq.x), 0));
                            acc[rr] = fmaf(__half2float(pd[rr][i]) * xd, static_cast<float>(dp), acc[rr]);
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
#pragma unroll 4
        for (uint32_t b = b0; b < n_blocks; b += 8u) {
            const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
            const float xd = s_q8[b].d;
            const uint32_t idx8 = b * 4u + sub;
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint32_t r = r_id[rr];
                if (r != 0xFFFFFFFFu) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    const uint2 qw = __ldg(&wq[row_blk * 4u + idx8]);
                    const float wd = __half2float(__ldg(&w_scales[row_blk + b]));
                    const int32_t dp = draft_dp4a_s8x4(
                        static_cast<int32_t>(qw.y),
                        static_cast<int32_t>(xq.y),
                        draft_dp4a_s8x4(static_cast<int32_t>(qw.x), static_cast<int32_t>(xq.x), 0));
                    acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t r = r_id[rr];
            const float dot = warp_reduce_sum(acc[rr]);
            if (r != 0xFFFFFFFFu) {
                if (dot > best_v || (dot == best_v && r < best_i)) {
                    if constexpr (CALC_LSE) {
                        sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot) + 1.0f;
                    }
                    best_v = dot;
                    best_i = r;
                } else if constexpr (CALC_LSE) {
                    sum += __expf(dot - best_v);
                }
            }
        }
    }

    if (lane == 0u) {
        s_v[warp] = best_v;
        s_s[warp] = sum;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < kDraftDp4aWarps) ? s_v[lane] : -INFINITY;
        float bs = (lane < kDraftDp4aWarps) ? s_s[lane] : 0.0f;
        uint32_t bi = (lane < kDraftDp4aWarps) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) bi = oi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, ov, os);
            } else if (ov > bv) {
                bv = ov;
            }
        }
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
            if constexpr (CALC_LSE) {
                partial_sums[blockIdx.x] = bs;
            }
        }
    }
}

__global__ void qwen4_draft_head_q8_0_stage1_kernel(
    const uint2* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_base,
    uint32_t n_cols,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    float* __restrict__ partial_sums
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ __half2 sx_h2[];
    __shared__ float s_v[kDraftHeadWarps];
    __shared__ float s_s[kDraftHeadWarps];
    __shared__ uint32_t s_i[kDraftHeadWarps];

    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint2* smem_u2 = reinterpret_cast<uint2*>(sx_h2);
    const uint32_t c4 = n_cols >> 2;
    for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
        const float4 xv4 = loopy_ld_act(&x4[i]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(xv4.x, xv4.y);
        h1.h2 = __floats2half2_rn(xv4.z, xv4.w);
        smem_u2[i] = make_uint2(h0.u32, h1.u32);
    }
    __syncthreads();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t stride = gridDim.x * kDraftHeadWarps;
    const uint4* smem_u4 = reinterpret_cast<const uint4*>(sx_h2);

    float best_v = -INFINITY;
    float sum = 0.0f;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t j = blockIdx.x * kDraftHeadWarps + warp; j < n_total; j += 2u * stride) {
        const uint32_t j1 = j + stride;
        const uint32_t r0 = (j < n_base) ? j : loopy_ld_act(&extra_ids[j - n_base]);
        const size_t row_blk0 = static_cast<size_t>(r0) * n_blocks;
        const uint2* r_qs0 = w_qs + row_blk0 * 4u;
        const __half* r_sc0 = w_scales + row_blk0;
        if (j1 < n_total) {
            const uint32_t r1 = (j1 < n_base) ? j1 : loopy_ld_act(&extra_ids[j1 - n_base]);
            const size_t row_blk1 = static_cast<size_t>(r1) * n_blocks;
            const uint2* r_qs1 = w_qs + row_blk1 * 4u;
            const __half* r_sc1 = w_scales + row_blk1;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint4 xv = smem_u4[idx8];
                acc0 += draft_dot_q8_x8_h2_u4(__ldg(&r_qs0[idx8]), __ldg(&r_sc0[b]), xv);
                acc1 += draft_dot_q8_x8_h2_u4(__ldg(&r_qs1[idx8]), __ldg(&r_sc1[b]), xv);
            }
            const float dot0 = warp_reduce_sum(acc0);
            const float dot1 = warp_reduce_sum(acc1);
            if (dot0 > best_v || (dot0 == best_v && r0 < best_i)) {
                sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot0) + 1.0f;
                best_v = dot0;
                best_i = r0;
            } else {
                sum += __expf(dot0 - best_v);
            }
            if (dot1 > best_v || (dot1 == best_v && r1 < best_i)) {
                sum = sum * __expf(best_v - dot1) + 1.0f;
                best_v = dot1;
                best_i = r1;
            } else {
                sum += __expf(dot1 - best_v);
            }
        } else {
            float acc0 = 0.0f;
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc0 += draft_dot_q8_x8_h2_u4(__ldg(&r_qs0[idx8]), __ldg(&r_sc0[b]), smem_u4[idx8]);
            }
            const float dot0 = warp_reduce_sum(acc0);
            if (dot0 > best_v || (dot0 == best_v && r0 < best_i)) {
                sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot0) + 1.0f;
                best_v = dot0;
                best_i = r0;
            } else {
                sum += __expf(dot0 - best_v);
            }
        }
    }
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_s[warp] = sum;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float v = s_v[0], s = s_s[0];
        uint32_t bi = s_i[0];
        for (uint32_t w = 1; w < kDraftHeadWarps; ++w) {
            const float wv = s_v[w];
            if (wv > v || (wv == v && s_i[w] < bi)) bi = s_i[w];
            lse_merge(v, s, wv, s_s[w]);
        }
        partial_vals[blockIdx.x] = v;
        partial_idxs[blockIdx.x] = bi;
        partial_sums[blockIdx.x] = s;
    }
}

// Reduces stage-1 partials to the draft token and its probability. Updates the chained draft
// state exactly like the decode argmax stage 2 (cur_tok, cur_pos, chain_tokens), stores the
// probability in probs[chain index] and, when tok_window is set, the token in
// tok_window[chain index + 1] so a verify window can be built without a host round trip.
__global__ void qwen4_draft_head_stage2_kernel(
    const float* __restrict__ partial_vals,
    const uint32_t* __restrict__ partial_idxs,
    const float* __restrict__ partial_sums,
    uint32_t n_groups,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    float* __restrict__ probs,
    uint32_t* __restrict__ tok_window
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_v[32];
    __shared__ float s_s[32];
    __shared__ uint32_t s_i[32];
    const bool calc_lse = (partial_sums != nullptr);
    float v = -INFINITY, s = 0.0f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const float gv = loopy_ld_act(&partial_vals[g]);
        const uint32_t gi = loopy_ld_act(&partial_idxs[g]);
        if (gv > v || (gv == v && gi < bi)) bi = gi;
        if (calc_lse) {
            lse_merge(v, s, gv, loopy_ld_act(&partial_sums[g]));
        } else if (gv > v) {
            v = gv;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > v || (ov == v && oi < bi)) bi = oi;
        if (calc_lse) {
            lse_merge(v, s, ov, os);
        } else if (ov > v) {
            v = ov;
        }
    }
    if (lane == 0u) {
        s_v[warp] = v;
        s_s[warp] = s;
        s_i[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
        float fv = s_v[0], fs = s_s[0];
        uint32_t fi = s_i[0];
        for (uint32_t w = 1; w < n_warps; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) fi = s_i[w];
            if (calc_lse) {
                lse_merge(fv, fs, s_v[w], s_s[w]);
            } else if (s_v[w] > fv) {
                fv = s_v[w];
            }
        }
        // When every logit is NaN no comparison succeeds and fi keeps its 0xFFFFFFFF start value.
        // Clamp it to a valid id so the chained draft step and the verify window never read
        // embedding rows out of range; the draft gets probability 0 and verify rejects it.
        const bool none = (fi == 0xFFFFFFFFu);
        if (none) fi = 0u;
        const float p = (calc_lse && !none && fs > 0.0f) ? 1.0f / fs : 0.0f;
        out_tokens[0] = fi;
        if (state != nullptr) {
            const uint32_t c = loopy_ld_act(&state->chain_len);
            const uint32_t pos = loopy_ld_act(&state->cur_pos);
            state->out_tok = fi;
            state->cur_tok = fi;
            state->cur_pos = pos + 1u;
            if (c < 64u) {
                state->chain_tokens[c] = fi;
                state->chain_len = c + 1u;
                if (probs != nullptr) probs[c] = p;
                if (tok_window != nullptr) tok_window[c + 1u] = fi;
            }
        } else if (probs != nullptr) {
            probs[0] = p;
        }
    }
}

}  // namespace

extern "C" int32_t loopy_cuda_qwen4_draft_head_q8_0(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (n_cols % 32u != 0u || n_base == 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    const uint32_t n_blocks = n_cols / 32u;
    const size_t dp4a_smem = static_cast<size_t>(n_blocks) * sizeof(DraftQ8_1Blk);
    uint32_t n_groups = 0u;
    uint64_t ps_ptr = partial_sums;
    if (!draft_legacy_enabled() && dp4a_smem + 2048u <= 48u * 1024u) {
        constexpr uint32_t R = 2u;
        constexpr uint32_t NPF = 2u;
        n_groups = static_cast<uint32_t>(draft_sm_count()) * draft_wave_mult();
        const uint32_t min_groups = (n_base + (R * kDraftDp4aWarps) - 1u) / (R * kDraftDp4aWarps);
        if (n_groups > min_groups) n_groups = min_groups;
        if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
        if (n_groups == 0u) n_groups = 1u;
        const bool calc_lse = (partial_sums != 0u && probs != 0u);
        if (!calc_lse) ps_ptr = 0u;
        auto k1 = calc_lse ? qwen4_draft_head_q8_0_dp4a_stage1_kernel<R, NPF, true>
                           : qwen4_draft_head_q8_0_dp4a_stage1_kernel<R, NPF, false>;
        loopy_launch_pdl(
            k1,
            n_groups, kDraftDp4aWarps * 32u, dp4a_smem, st,
            reinterpret_cast<const uint4*>(static_cast<uintptr_t>(w_qs)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
            n_base, n_cols,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(ps_ptr)));
    } else {
        n_groups = (n_base + 2u * kDraftHeadWarps - 1u) / (2u * kDraftHeadWarps);
        if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
        const size_t smem = static_cast<size_t>(n_cols) * sizeof(__half);
        loopy_launch_pdl(
            qwen4_draft_head_q8_0_stage1_kernel,
            n_groups, kDraftHeadWarps * 32u, smem, st,
            reinterpret_cast<const uint2*>(static_cast<uintptr_t>(w_qs)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
            n_base, n_cols,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_sums)));
    }
    loopy_launch_pdl(
        qwen4_draft_head_stage2_kernel,
        1u, 256u, 0u, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(partial_vals)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ps_ptr)),
        n_groups,
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    return static_cast<int32_t>(cudaGetLastError());
}

// Batched device-to-device copy: one launch for the per-layer replay snapshots (and restores)
// that verify and commit otherwise issue as ~60 separate memcpy nodes. Each descriptor is
// {dst, src, bytes}; all three are multiples of 16 bytes (cudaMalloc'd state buffers).
struct Qwen4CopyDesc {
    uint64_t dst;
    uint64_t src;
    uint64_t bytes;
};

namespace {
constexpr uint32_t kMultiCopyChunk = 64u * 1024u;

__global__ void qwen4_multi_copy_kernel(const Qwen4CopyDesc* __restrict__ descs) {
    const Qwen4CopyDesc d = descs[blockIdx.y];
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * kMultiCopyChunk;
    if (begin >= d.bytes) return;
    const uint64_t end = (begin + kMultiCopyChunk < d.bytes) ? begin + kMultiCopyChunk : d.bytes;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(d.src + begin));
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(static_cast<uintptr_t>(d.dst + begin));
    const uint32_t n16 = static_cast<uint32_t>((end - begin) >> 4);
    for (uint32_t i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = __ldcs(&src[i]);
}
}  // namespace

extern "C" int32_t loopy_cuda_qwen4_multi_copy(
    uint64_t stream, uint64_t descs, uint32_t n_desc, uint64_t max_bytes
) {
    if (n_desc == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint32_t chunks = static_cast<uint32_t>((max_bytes + kMultiCopyChunk - 1u) / kMultiCopyChunk);
    qwen4_multi_copy_kernel<<<dim3(chunks > 0u ? chunks : 1u, n_desc), 256, 0, st>>>(
        reinterpret_cast<const Qwen4CopyDesc*>(static_cast<uintptr_t>(descs)));
    return static_cast<int32_t>(cudaGetLastError());
}
