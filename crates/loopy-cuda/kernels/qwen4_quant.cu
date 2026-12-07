#include <vector>
#include <cstdio>
#include <cmath>
#include "common.cuh"
#include <cublas_v2.h>
#include <stddef.h>
#include <string.h>
#include <mutex>
#include <atomic>
#include <cstdlib>

#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5))
#define QWEN4_HAS_CUBLAS_GROUPED_BATCHED 1
#else
#define QWEN4_HAS_CUBLAS_GROUPED_BATCHED 0
#endif

#define QWEN4_MOE_MAX_EXPERTS 256
#define QWEN4_MOE_MAX_PAIRS   16384
#define QWEN4_SMEM_MAX_FLOATS 11520u
#define QWEN4_SMEM_MAX_HALFS  22528u
// Default LOOPY_QWEN4_PX bitmask (see qwen4_px_flags): all three f32-activation paths on.
#ifndef QWEN4_PX_DEFAULT
#define QWEN4_PX_DEFAULT 7
#endif
#define QWEN4_KTILE_FLOATS    512u
#define QWEN4_KTILE_Q8_BLKS   16u
#define QWEN4_KTILE_QK_BLKS   2u

// GPU-built expert grouping plan for Qwen4-35B-A3B (up to 256 experts x 16384 pairs).
// Fits inside the 200704-byte (196 KiB) plan_buf workspace contracted with engine-cuda.
struct Qwen4MoePlan {
    int32_t n_active_experts;
    int32_t total_pairs;
    int32_t active_expert_ids[QWEN4_MOE_MAX_EXPERTS];
    int32_t expert_offsets[QWEN4_MOE_MAX_EXPERTS + 1];
    int32_t pair_token_idx[QWEN4_MOE_MAX_PAIRS];
    int32_t pair_slot_idx[QWEN4_MOE_MAX_PAIRS];
    float   pair_weights[QWEN4_MOE_MAX_PAIRS];
};
static_assert(sizeof(Qwen4MoePlan) <= 200704u, "Qwen4MoePlan exceeds 200704-byte plan_buf contract");

// ---------------------------------------------------------------------------
// Pre-warmed per-device cuBLAS State for Qwen4 Prefill (n_tok > 16, outside capture)
// ---------------------------------------------------------------------------

namespace {

constexpr int kQwen4MaxDevices = 16;

struct Qwen4MoePlanHeaderHost {
    int32_t n_active_experts;
    int32_t total_pairs;
    int32_t active_expert_ids[QWEN4_MOE_MAX_EXPERTS];
    int32_t expert_offsets[QWEN4_MOE_MAX_EXPERTS + 1];
};

static_assert(
    sizeof(Qwen4MoePlanHeaderHost) == offsetof(Qwen4MoePlan, pair_token_idx),
    "Qwen4MoePlanHeaderHost must match prefix of Qwen4MoePlan"
);

struct Qwen4CublasState {
    cublasHandle_t handle = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    Qwen4MoePlanHeaderHost* h_plan_hdr = nullptr;
    void** h_ptrs = nullptr; // 6 * QWEN4_MOE_MAX_EXPERTS pinned host pointers
};

std::mutex g_qwen4_cublas_mu;
Qwen4CublasState g_qwen4_cublas_states[kQwen4MaxDevices];

inline size_t qwen4_align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline uint32_t qwen4_min_u32(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

inline size_t qwen4_max_sz(size_t a, size_t b) {
    return (a > b) ? a : b;
}

inline bool qwen4_is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) == cudaSuccess) {
        return status != cudaStreamCaptureStatusNone;
    }
    return false;
}

Qwen4CublasState* qwen4_acquire_cublas_locked(size_t need_bytes, bool need_moe_host) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kQwen4MaxDevices) {
        return nullptr;
    }
    Qwen4CublasState& st = g_qwen4_cublas_states[dev];
    if (st.handle == nullptr) {
        if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
            st.handle = nullptr;
            return nullptr;
        }
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
    }
    if (need_bytes > st.scratch_bytes) {
        if (st.scratch != nullptr) {
            cudaFree(st.scratch);
            st.scratch = nullptr;
            st.scratch_bytes = 0;
        }
        const size_t alloc_bytes = qwen4_align256(need_bytes);
        if (cudaMalloc(&st.scratch, alloc_bytes) != cudaSuccess) {
            st.scratch = nullptr;
            st.scratch_bytes = 0;
            return nullptr;
        }
        st.scratch_bytes = alloc_bytes;
    }
    if (need_moe_host) {
        if (st.h_plan_hdr == nullptr) {
            if (cudaMallocHost(
                    reinterpret_cast<void**>(&st.h_plan_hdr),
                    sizeof(Qwen4MoePlanHeaderHost)) != cudaSuccess) {
                st.h_plan_hdr = nullptr;
                return nullptr;
            }
        }
        if (st.h_ptrs == nullptr) {
            const size_t ptr_bytes = 6u * QWEN4_MOE_MAX_EXPERTS * sizeof(void*);
            if (cudaMallocHost(reinterpret_cast<void**>(&st.h_ptrs), ptr_bytes) != cudaSuccess) {
                st.h_ptrs = nullptr;
                return nullptr;
            }
        }
    }
    return &st;
}

void qwen4_run_grouped_gemm_chunk(
    cublasHandle_t handle,
    int chunk_len,
    int out_dim,
    int k_dim,
    const int* m_arr,
    void** d_A_chunk,
    void** d_B_chunk,
    void** d_C_chunk,
    void* const* h_A_chunk,
    void* const* h_B_chunk,
    void* const* h_C_chunk
) {
#if QWEN4_HAS_CUBLAS_GROUPED_BATCHED
    if (chunk_len > 1 && chunk_len <= 8) {
        cublasOperation_t transa[8];
        cublasOperation_t transb[8];
        int m_cu[8];
        int n_cu[8];
        int k_cu[8];
        int lda[8];
        int ldb[8];
        int ldc[8];
        int grp_sz[8];
        float alphas[8];
        float betas[8];
        for (int i = 0; i < chunk_len; ++i) {
            transa[i] = CUBLAS_OP_T;
            transb[i] = CUBLAS_OP_N;
            m_cu[i] = out_dim;
            n_cu[i] = m_arr[i];
            k_cu[i] = k_dim;
            lda[i] = k_dim;
            ldb[i] = k_dim;
            ldc[i] = out_dim;
            grp_sz[i] = 1;
            alphas[i] = 1.0f;
            betas[i] = 0.0f;
        }
        cublasStatus_t gst = cublasGemmGroupedBatchedEx(
            handle,
            transa, transb,
            m_cu, n_cu, k_cu,
            alphas,
            reinterpret_cast<const void* const*>(d_A_chunk), CUDA_R_16F, lda,
            reinterpret_cast<const void* const*>(d_B_chunk), CUDA_R_16F, ldb,
            betas,
            reinterpret_cast<void* const*>(d_C_chunk), CUDA_R_32F, ldc,
            chunk_len, grp_sz,
            CUBLAS_COMPUTE_32F
        );
        if (gst == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
#else
    (void)d_A_chunk;
    (void)d_B_chunk;
    (void)d_C_chunk;
#endif
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int i = 0; i < chunk_len; ++i) {
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            out_dim, m_arr[i], k_dim,
            &alpha,
            h_A_chunk[i], CUDA_R_16F, k_dim,
            h_B_chunk[i], CUDA_R_16F, k_dim,
            &beta,
            h_C_chunk[i], CUDA_R_32F, out_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Core Device Helpers (Tensor Core MMA, Zero-I2F __byte_perm Q8_0 / Q4_K / BF16)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void qwen4_mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ float qwen4_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t qwen4_f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float qwen4_warp_reduce_sum_width(float v, uint32_t width) {
    if (width >= 32u) v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    if (width >= 16u) v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    if (width >= 8u)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    if (width >= 4u)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    if (width >= 2u)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float qwen4_dot_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Bit-exact zero-I2F unpack of 4 signed int8s -> two __half2s scaled by 1/128 ([-1.0, +127/128]).
// Uses FP16 exponent 0x4800 (8.0f, ULP = 1/128): (0x4800 | (s ^ 0x80)) - 9.0f == s / 128.0f exact.
// Prevents FP16 overflow in __hfma2 up to |x| = 32,000!
__device__ __forceinline__ void qwen4_s8x4_to_h2_div128(uint32_t q, __half2& d0, __half2& d1) {
    const uint32_t u = q ^ 0x80808080u;
    const __half2 bias = __floats2half2_rn(9.0f, 9.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x48484848u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x48484848u, 0x4342u);
#else
    w0.u32 = (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8) | 0x48004800u;
    w1.u32 = ((u >> 16) & 0x000000FFu) | (((u >> 16) & 0x0000FF00u) << 8) | 0x48004800u;
#endif
    d0 = __hsub2(w0.h2, bias);
    d1 = __hsub2(w1.h2, bias);
}

// Bit-exact zero-I2F unpack of 2 signed int8s -> __half2 scaled by d2 (for mma.m16n8k16).
__device__ __forceinline__ uint32_t qwen4_s8x2_to_h2_u32_scaled(uint16_t q16, __half2 d2) {
    const uint32_t u = static_cast<uint32_t>(q16) ^ 0x00008080u;
    Half2U32 w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w.u32 = __byte_perm(u, 0x64646464u, 0x4140u);
#else
    w.u32 = (u & 0x00FFu) | ((u & 0xFF00u) << 8) | 0x64006400u;
#endif
    Half2U32 out;
    out.h2 = __hmul2(__hsub2(w.h2, __floats2half2_rn(1152.0f, 1152.0f)), d2);
    return out.u32;
}

// Bit-exact zero-I2F unpack of 4 signed int8s -> uint2 (two __half2s) scaled by d2 (for dequant).
__device__ __forceinline__ uint2 qwen4_s8x4_to_h2u2_scaled(uint32_t q, __half2 d2) {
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

// Exact FP32-FMA dot of 4 __half2 weights against uint4 (8 __half activations), zero I2F!
__device__ __forceinline__ float qwen4_dot_h2x4_u4(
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

// Fast 8-element Q8_0 dot (uint2 = 8 int8s) against uint4 (8 halfs in SMEM), zero I2F.
// Uses identical f16(s * d) weights + FP32 FMA as mma.m16n8k16 & cuBLAS -> 0.000e+00 divergence!
__device__ __forceinline__ float qwen4_dot_q8_x8_h2_u4(uint2 q, __half d_h, uint4 xv) {
    const __half2 d2 = __half2half2(d_h);
    const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
    const uint2 b = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
    Half2U32 w0, w1, w2, w3;
    w0.u32 = a.x;
    w1.u32 = a.y;
    w2.u32 = b.x;
    w3.u32 = b.y;
    return qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, xv);
}

// Bit-exact zero-I2F unpack of 4 unsigned 4-bit nibbles (low nibble of each byte) -> two __half2s div 16.
// Uses FP16 exponent 0x5400 (64.0f, ULP = 1/16): (0x5400 | n) - 64.0f == n / 16.0f exact.
__device__ __forceinline__ void qwen4_u4x4_to_h2_div16(uint32_t u, __half2& d0, __half2& d1) {
    const __half2 bias = __floats2half2_rn(64.0f, 64.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x54545454u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x54545454u, 0x4342u);
#else
    w0.u32 = (u & 0x0000000Fu) | ((u & 0x00000F00u) << 8) | 0x54005400u;
    w1.u32 = ((u >> 16) & 0x0000000Fu) | (((u >> 16) & 0x00000F00u) << 8) | 0x54005400u;
#endif
    d0 = __hsub2(w0.h2, bias);
    d1 = __hsub2(w1.h2, bias);
}

// Zero-I2F dequant of 4 unsigned 4-bit nibbles (low nibble of each byte) -> uint2 of __half2: d * n - m.
__device__ __forceinline__ uint2 qwen4_pack_u4x4_f16(uint32_t word, __half2 d_h2, __half2 neg_m_h2) {
    const __half2 bias = __floats2half2_rn(1024.0f, 1024.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(word, 0x64646464u, 0x4140u);
    w1.u32 = __byte_perm(word, 0x64646464u, 0x4342u);
#else
    w0.u32 = (word & 0x0000000Fu) | ((word & 0x00000F00u) << 8) | 0x64006400u;
    w1.u32 = ((word >> 16) & 0x0000000Fu) | (((word >> 16) & 0x00000F00u) << 8) | 0x64006400u;
#endif
    w0.h2 = __hfma2(d_h2, __hsub2(w0.h2, bias), neg_m_h2);
    w1.h2 = __hfma2(d_h2, __hsub2(w1.h2, bias), neg_m_h2);
    return make_uint2(w0.u32, w1.u32);
}

// Unpack Q4_K scales and mins for 64-element group g in [0..3] from 3 uint32 words.
__device__ __forceinline__ void qwen4_unpack_q4_k_group_scales(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t g,
    __half2 dm_h2,
    float& d1,
    float& min1,
    float& d2,
    float& min2
) {
    const float2 dm = __half22float2(dm_h2);
    uint32_t sc0, m0, sc1, m1;
    if (g < 2u) {
        const uint32_t sh = g * 16u;
        sc0 = (w0 >> sh) & 63u;
        m0  = (w1 >> sh) & 63u;
        sc1 = (w0 >> (sh + 8u)) & 63u;
        m1  = (w1 >> (sh + 8u)) & 63u;
    } else {
        const uint32_t sh = (g - 2u) * 16u;
        sc0 = ((w2 >> sh) & 0x0Fu) | (((w0 >> sh) & 0xC0u) >> 2);
        m0  = ((w2 >> (sh + 4u)) & 0x0Fu) | (((w1 >> sh) & 0xC0u) >> 2);
        sc1 = ((w2 >> (sh + 8u)) & 0x0Fu) | (((w0 >> (sh + 8u)) & 0xC0u) >> 2);
        m1  = ((w2 >> (sh + 12u)) & 0x0Fu) | (((w1 >> (sh + 8u)) & 0xC0u) >> 2);
    }
    d1   = dm.x * static_cast<float>(sc0);
    min1 = dm.y * static_cast<float>(m0);
    d2   = dm.x * static_cast<float>(sc1);
    min2 = dm.y * static_cast<float>(m1);
}

// Unpack one half-warp lane (sub_lane in 0..15) of CudaPackedQ4_K into 8 __half2 weights (div16) + scales.
__device__ __forceinline__ void qwen4_unpack_q4_k_halfwarp_h2(
    const uint4* __restrict__ qs_blk8,
    const uint4* __restrict__ sc_dm_blk,
    uint32_t sub_lane,
    __half2 w[8],
    float& d1_x16,
    float& min1,
    float& d2_x16,
    float& min2
) {
    const uint32_t g = sub_lane >> 2;
    const uint4 scdm = __ldg(sc_dm_blk);
    const uint2 qpair = __ldg(&reinterpret_cast<const uint2*>(qs_blk8)[sub_lane]);
    Half2U32 dm;
    dm.u32 = scdm.w;
    float d1, d2;
    qwen4_unpack_q4_k_group_scales(scdm.x, scdm.y, scdm.z, g, dm.h2, d1, min1, d2, min2);
    d1_x16 = d1 * 16.0f;
    d2_x16 = d2 * 16.0f;
    qwen4_u4x4_to_h2_div16(qpair.x & 0x0F0F0F0Fu, w[0], w[1]);
    qwen4_u4x4_to_h2_div16(qpair.y & 0x0F0F0F0Fu, w[2], w[3]);
    qwen4_u4x4_to_h2_div16((qpair.x >> 4) & 0x0F0F0F0Fu, w[4], w[5]);
    qwen4_u4x4_to_h2_div16((qpair.y >> 4) & 0x0F0F0F0Fu, w[6], w[7]);
}

// Sum 8 __halfs packed in uint4 into FP32.
__device__ __forceinline__ float qwen4_sum_h2x4_u4(uint4 xv) {
    Half2U32 x0, x1, x2, x3;
    x0.u32 = xv.x;
    x1.u32 = xv.y;
    x2.u32 = xv.z;
    x3.u32 = xv.w;
    const __half2 s = __hadd2(__hadd2(x0.h2, x1.h2), __hadd2(x2.h2, x3.h2));
    const float2 sf = __half22float2(s);
    return sf.x + sf.y;
}

// Zero-I2F bank-conflict-free partial dot of pre-unpacked Q4_K half-warp weights against uint4 (8 halfs) SMEM.
// Each 256-elem block is 32 uint4s: group g in 0..3 -> lo = g*8 + c, hi = g*8 + 4 + c.
// Check banks for sub_lane 0..7: g=0 c=0..3 -> 0..3 (banks 0..15), g=1 c=0..3 -> 8..11 -> 8%8=0..3?
// Use flip = g & 1 to pick lo vs hi first -> lanes 0..3 hit 0..3 (banks 0..15), lanes 4..7 hit 12..15 (banks 16..31) -> ZERO BANK CONFLICTS!
__device__ __forceinline__ float qwen4_dot_q4_k_unpacked_h2(
    const __half2 w[8],
    float d1_x16,
    float min1,
    float d2_x16,
    float min2,
    const uint4* __restrict__ x_blk32,
    uint32_t sub_lane
) {
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;
    const uint32_t base = g * 8u + c;
    const uint32_t flip = (g & 1u) << 2; // 0 or 4
    const uint4 va = x_blk32[base + flip];
    const uint4 vb = x_blk32[base + (4u - flip)];
    const uint4 xlo = flip ? vb : va;
    const uint4 xhi = flip ? va : vb;

    const float lo_dot = qwen4_dot_h2x4_u4(w[0], w[1], w[2], w[3], xlo);
    const float lo_sum = qwen4_sum_h2x4_u4(xlo);
    const float hi_dot = qwen4_dot_h2x4_u4(w[4], w[5], w[6], w[7], xhi);
    const float hi_sum = qwen4_sum_h2x4_u4(xhi);

    return fmaf(d1_x16, lo_dot, fmaf(-min1, lo_sum, fmaf(d2_x16, hi_dot, -min2 * hi_sum)));
}

__device__ __forceinline__ float qwen4_dot_q4_k_h2_halfwarp(
    const uint4* __restrict__ qs_blk8,
    const uint4* __restrict__ sc_dm_blk,
    const uint4* __restrict__ x_blk32,
    uint32_t sub_lane
) {
    __half2 w[8];
    float d1_x16, min1, d2_x16, min2;
    qwen4_unpack_q4_k_halfwarp_h2(qs_blk8, sc_dm_blk, sub_lane, w, d1_x16, min1, d2_x16, min2);
    return qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, x_blk32, sub_lane);
}

// Transposed warp all-reduce of N independent sums. Produces bit-identical results to running
// the xor butterfly (offsets 16, 8, 4, 2, 1; own + partner) on each of the N values, but each
// stage hands half of the remaining values to the partner lane, so the shuffle count drops
// from 5 * N to about N. After the call lane `l` holds qwen4_xpose_count<N>() values; value i
// is the reduced sum of original index i + qwen4_xpose_offset<N>(l).
template <uint32_t N>
__device__ __forceinline__ void qwen4_warp_xpose_reduce(float (&v)[N], uint32_t lane) {
#pragma unroll
    for (uint32_t s = 0; s < 5u; ++s) {
        const uint32_t m = 16u >> s;
        const uint32_t c = N >> s;
        if (c >= 2u) {
            const uint32_t h = c >> 1;
            const bool up = (lane & m) != 0u;
#pragma unroll
            for (uint32_t i = 0; i < h; ++i) {
                const float send = up ? v[i] : v[i + h];
                const float keep = up ? v[i + h] : v[i];
                v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, m);
            }
        } else {
            v[0] = v[0] + __shfl_xor_sync(0xFFFFFFFFu, v[0], m);
        }
    }
}

template <uint32_t N>
__host__ __device__ constexpr uint32_t qwen4_xpose_count() {
    return (N >= 32u) ? (N >> 5) : 1u;
}

// Original index offset of the values lane `lane` holds after qwen4_warp_xpose_reduce<N>.
template <uint32_t N>
__device__ __forceinline__ uint32_t qwen4_xpose_offset(uint32_t lane) {
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0; s < 5u; ++s) {
        const uint32_t m = 16u >> s;
        const uint32_t c = N >> s;
        if (c >= 2u && (lane & m) != 0u) off += c >> 1;
    }
    return off;
}

// True for the one lane among duplicates that should write (N < 32 leaves copies).
template <uint32_t N>
__device__ __forceinline__ bool qwen4_xpose_writer(uint32_t lane) {
    uint32_t dup = 0u;
#pragma unroll
    for (uint32_t s = 0; s < 5u; ++s) {
        if ((N >> s) < 2u) dup |= 16u >> s;
    }
    return (lane & dup) == 0u;
}

// Programmatic dependent launch for the bit-exact 2..16-token Q8_0 GEMM and LM head kernels
// (row-blocked and per-tile): windows of up to LOOPY_QWEN4_NTOK_PDL tokens get it (default 4,
// 0 = never). It speeds up MTP verify (2 tokens) by about 2%, but costs batch8 decode 4% and
// batch16 1%, probably because those kernels run long and the dependents that launch early
// hold SM slots while they wait.
// The kernels start with LOOPY_PDL_ENTRY() either way, so the arithmetic does not change.
static bool qwen4_ntok_pdl_enabled(uint32_t n_tok) {
    static const uint32_t max_tok = [] {
        const char* v = getenv("LOOPY_QWEN4_NTOK_PDL");
        return v == nullptr || v[0] == '\0' ? 4u : static_cast<uint32_t>(atoi(v));
    }();
    return n_tok <= max_tok;
}

static bool qwen4_env_on(const char* name, bool dflt) {
    const char* v = getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return v[0] != '0';
}

// Row-blocked exact kernels (LOOPY_QWEN4_EXACT_ROWS, default on). LOOPY_QWEN4_EXACT_ROWS_GEMM=0
// and LOOPY_QWEN4_EXACT_ROWS_LMHEAD=0 turn off only the GEMM or only the LM head part.
static bool qwen4_exact_rows_gemm_enabled() {
    static const bool on = qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS", true)
        && qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS_GEMM", true);
    return on;
}
static bool qwen4_exact_rows_lmhead_enabled() {
    static const bool on = qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS", true)
        && qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS_LMHEAD", true);
    return on;
}
// LOOPY_QWEN4_EXACT_ROWS_T2 (default on): run 2-token windows (MTP K=1 verify) with a T=2 token
// tile instead of T=4, so each lane carries half the accumulators. About +1% MTP decode.
static bool qwen4_exact_rows_t2_enabled() {
    static const bool on = qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS_T2", true);
    return on;
}
// LOOPY_QWEN4_EXACT_ROWS_MIN_TOK (default 2): smallest window the row-blocked GEMM takes;
// smaller windows run the per-tile exact kernels.
static uint32_t qwen4_exact_rows_min_tok() {
    static const uint32_t v = [] {
        const char* e = getenv("LOOPY_QWEN4_EXACT_ROWS_MIN_TOK");
        const int n = e ? atoi(e) : 2;
        return static_cast<uint32_t>(n < 2 ? 2 : (n > 17 ? 17 : n));
    }();
    return v;
}

// Cooperative CTA copy of n_floats into __half2 SMEM (2 bytes/elem, 16B-aligned src).
__device__ __forceinline__ void qwen4_load_f32_to_h2_smem_cta(
    const float* __restrict__ src,
    uint32_t n_floats,
    uint2* __restrict__ dst_h2u2
) {
    const uint32_t n4 = n_floats >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = loopy_ld_act(&s4[i]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(v.x, v.y);
        b.h2 = __floats2half2_rn(v.z, v.w);
        dst_h2u2[i] = make_uint2(a.u32, b.u32);
    }
}

// ---------------------------------------------------------------------------
// LOOPY_QWEN4_PX: f32-activation, exact-weight dot products for the decode kernels.
// The default path stages activations as f16 and, for Q8_0, rounds q * d to f16 before the
// FP32 FMA. PX keeps activations in f32 and multiplies exact integer weights, applying the
// block scale once per 8-element partial. Bitmask: 1 = dense Q8_0 GEMV + its 2..16-token
// verify twin, 2 = 1..16-token routed MoE + fused shared expert, 4 = Q8_0 LM head (decode
// argmax, verify argmax, logits). Each decode kernel and its verify twin use the same per-output
// arithmetic in PX mode, so speculative verify still reproduces Off bit for bit.
// LOOPY_QWEN4_PX=0 restores the f16-staged kernels.
// ---------------------------------------------------------------------------
// Per-thread override (-1 = none). The batched engine turns PX off while it encodes: its
// sequences don't need the decode / verify bit match, and PX cost it 2 to 3 percent there.
static thread_local int g_qwen4_px_override = -1;

extern "C" int loopy_cuda_qwen4_set_px_override(int flags) {
    const int prev = g_qwen4_px_override;
    g_qwen4_px_override = flags;
    return prev;
}

static int qwen4_px_flags() {
    if (g_qwen4_px_override >= 0) return g_qwen4_px_override;
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("LOOPY_QWEN4_PX");
        cached = (v != nullptr && v[0] != '\0') ? atoi(v) : QWEN4_PX_DEFAULT;
    }
    return cached;
}

__device__ __forceinline__ void qwen4_load_f32_smem_cta(
    const float* __restrict__ src,
    uint32_t n_floats,
    float* __restrict__ dst
) {
    const uint32_t n4 = n_floats >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = loopy_ld_act(&s4[i]);
    }
}

// Exact int8 -> f32 for byte `sel & 3` of u = q ^ 0x80808080 (2^23 + b - (2^23 + 128)).
#define QWEN4_PX_S8(u, sel) (__uint_as_float(__byte_perm((u), 0x4B000000u, (sel))) - 8388736.0f)

// Exact f32 values of the 8 int8 weights in q (element order of the Q8_0 block).
__device__ __forceinline__ void qwen4_px_w8(uint2 q, float (&w)[8]) {
    const uint32_t u0 = q.x ^ 0x80808080u;
    const uint32_t u1 = q.y ^ 0x80808080u;
    w[0] = QWEN4_PX_S8(u0, 0x7540u);
    w[1] = QWEN4_PX_S8(u0, 0x7541u);
    w[2] = QWEN4_PX_S8(u0, 0x7542u);
    w[3] = QWEN4_PX_S8(u0, 0x7543u);
    w[4] = QWEN4_PX_S8(u1, 0x7540u);
    w[5] = QWEN4_PX_S8(u1, 0x7541u);
    w[6] = QWEN4_PX_S8(u1, 0x7542u);
    w[7] = QWEN4_PX_S8(u1, 0x7543u);
}

// PX dot of 8 exact weights against 8 f32 activations: two interleaved chains, then a + b.
// Every PX Q8_0 kernel goes through this function (directly or via qwen4_px_dot8), so the
// 1-token kernels and their n_tok twins round identically. __fmul_rn keeps the compiler from
// contracting the first products into the chains.
__device__ __forceinline__ float qwen4_px_dot8_w(const float (&w)[8], float4 x0, float4 x1) {
    float a = __fmul_rn(w[0], x0.x);
    float b = __fmul_rn(w[1], x0.y);
    a = fmaf(w[2], x0.z, a);
    b = fmaf(w[3], x0.w, b);
    a = fmaf(w[4], x1.x, a);
    b = fmaf(w[5], x1.y, b);
    a = fmaf(w[6], x1.z, a);
    b = fmaf(w[7], x1.w, b);
    return __fadd_rn(a, b);
}

// Exact-weight dot of 8 int8 (uint2) against 8 f32 activations. Callers apply the scale.
__device__ __forceinline__ float qwen4_px_dot8(uint2 q, float4 x0, float4 x1) {
    float w[8];
    qwen4_px_w8(q, w);
    return qwen4_px_dot8_w(w, x0, x1);
}

// Stage n_floats (a multiple of 8) of f32 x into SMEM with each 8-float chunk split in halves:
// float4 j (0 or 1) of chunk c goes to dst[j * (n_floats / 8) + c]. Lanes that read consecutive
// chunks then read consecutive float4s (no bank conflicts); the values are unchanged.
__device__ __forceinline__ void qwen4_load_f32_split_smem_cta(
    const float* __restrict__ src,
    uint32_t n_floats,
    float4* __restrict__ dst
) {
    const uint32_t n8 = n_floats >> 3;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (uint32_t i = threadIdx.x; i < 2u * n8; i += blockDim.x) {
        dst[(i & 1u) * n8 + (i >> 1)] = loopy_ld_act(&s4[i]);
    }
}

// Exact 4-bit nibble (bits sh..sh+3 of w) -> f32.
__device__ __forceinline__ float qwen4_px_nib(uint32_t w, uint32_t sh) {
    return __uint_as_float(0x4B000000u | ((w >> sh) & 0xFu)) - 8388608.0f;
}

// f32 twin of qwen4_dot_q4_k_h2_halfwarp (same lane -> element mapping): sub_lane covers the
// 8 low-nibble and 8 high-nibble elements of 64-element group g = sub_lane >> 2.
// x_blk = 256 f32 activations of this super-block.
__device__ __forceinline__ float qwen4_px_dot_q4_k_halfwarp(
    const uint4* __restrict__ qs_blk8,
    const uint4* __restrict__ sc_dm_blk,
    const float* __restrict__ x_blk,
    uint32_t sub_lane
) {
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;
    const uint4 scdm = __ldg(sc_dm_blk);
    const uint2 qp = __ldg(&reinterpret_cast<const uint2*>(qs_blk8)[sub_lane]);
    Half2U32 dm;
    dm.u32 = scdm.w;
    float d1, min1, d2, min2;
    qwen4_unpack_q4_k_group_scales(scdm.x, scdm.y, scdm.z, g, dm.h2, d1, min1, d2, min2);
    const float4* xl = reinterpret_cast<const float4*>(x_blk + g * 64u + c * 8u);
    const float4* xh = reinterpret_cast<const float4*>(x_blk + g * 64u + 32u + c * 8u);
    const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
    float lo = qwen4_px_nib(qp.x, 0u) * l0.x;
    float hi = qwen4_px_nib(qp.x, 4u) * h0.x;
    lo = fmaf(qwen4_px_nib(qp.x, 8u), l0.y, lo);
    hi = fmaf(qwen4_px_nib(qp.x, 12u), h0.y, hi);
    lo = fmaf(qwen4_px_nib(qp.x, 16u), l0.z, lo);
    hi = fmaf(qwen4_px_nib(qp.x, 20u), h0.z, hi);
    lo = fmaf(qwen4_px_nib(qp.x, 24u), l0.w, lo);
    hi = fmaf(qwen4_px_nib(qp.x, 28u), h0.w, hi);
    lo = fmaf(qwen4_px_nib(qp.y, 0u), l1.x, lo);
    hi = fmaf(qwen4_px_nib(qp.y, 4u), h1.x, hi);
    lo = fmaf(qwen4_px_nib(qp.y, 8u), l1.y, lo);
    hi = fmaf(qwen4_px_nib(qp.y, 12u), h1.y, hi);
    lo = fmaf(qwen4_px_nib(qp.y, 16u), l1.z, lo);
    hi = fmaf(qwen4_px_nib(qp.y, 20u), h1.z, hi);
    lo = fmaf(qwen4_px_nib(qp.y, 24u), l1.w, lo);
    hi = fmaf(qwen4_px_nib(qp.y, 28u), h1.w, hi);
    const float lsum = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
    const float hsum = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
    return fmaf(d1, lo, fmaf(-min1, lsum, fmaf(d2, hi, -min2 * hsum)));
}

// Dual gate+up f32 Q4_K dot for one half-warp lane: loads x_blk once and computes lsum/hsum once,
// matching two separate qwen4_px_dot_q4_k_halfwarp calls bit-for-bit.
__device__ __forceinline__ void qwen4_px_dot_q4_k_halfwarp_dual(
    const uint4* __restrict__ g_qs8,
    const uint4* __restrict__ g_sc_dm,
    const uint4* __restrict__ u_qs8,
    const uint4* __restrict__ u_sc_dm,
    const float* __restrict__ x_blk,
    uint32_t sub_lane,
    float& g_out,
    float& u_out
) {
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;
    const uint4 g_scdm = __ldg(g_sc_dm);
    const uint2 gqp = __ldg(&reinterpret_cast<const uint2*>(g_qs8)[sub_lane]);
    const uint4 u_scdm = __ldg(u_sc_dm);
    const uint2 uqp = __ldg(&reinterpret_cast<const uint2*>(u_qs8)[sub_lane]);

    const float4* xl = reinterpret_cast<const float4*>(x_blk + g * 64u + c * 8u);
    const float4* xh = reinterpret_cast<const float4*>(x_blk + g * 64u + 32u + c * 8u);
    const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
    const float lsum = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
    const float hsum = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));

    Half2U32 gdm;
    gdm.u32 = g_scdm.w;
    float gd1, gmin1, gd2, gmin2;
    qwen4_unpack_q4_k_group_scales(g_scdm.x, g_scdm.y, g_scdm.z, g, gdm.h2, gd1, gmin1, gd2, gmin2);
    float glo = qwen4_px_nib(gqp.x, 0u) * l0.x;
    float ghi = qwen4_px_nib(gqp.x, 4u) * h0.x;
    glo = fmaf(qwen4_px_nib(gqp.x, 8u), l0.y, glo);
    ghi = fmaf(qwen4_px_nib(gqp.x, 12u), h0.y, ghi);
    glo = fmaf(qwen4_px_nib(gqp.x, 16u), l0.z, glo);
    ghi = fmaf(qwen4_px_nib(gqp.x, 20u), h0.z, ghi);
    glo = fmaf(qwen4_px_nib(gqp.x, 24u), l0.w, glo);
    ghi = fmaf(qwen4_px_nib(gqp.x, 28u), h0.w, ghi);
    glo = fmaf(qwen4_px_nib(gqp.y, 0u), l1.x, glo);
    ghi = fmaf(qwen4_px_nib(gqp.y, 4u), h1.x, ghi);
    glo = fmaf(qwen4_px_nib(gqp.y, 8u), l1.y, glo);
    ghi = fmaf(qwen4_px_nib(gqp.y, 12u), h1.y, ghi);
    glo = fmaf(qwen4_px_nib(gqp.y, 16u), l1.z, glo);
    ghi = fmaf(qwen4_px_nib(gqp.y, 20u), h1.z, ghi);
    glo = fmaf(qwen4_px_nib(gqp.y, 24u), l1.w, glo);
    ghi = fmaf(qwen4_px_nib(gqp.y, 28u), h1.w, ghi);
    g_out = fmaf(gd1, glo, fmaf(-gmin1, lsum, fmaf(gd2, ghi, -gmin2 * hsum)));

    Half2U32 udm;
    udm.u32 = u_scdm.w;
    float ud1, umin1, ud2, umin2;
    qwen4_unpack_q4_k_group_scales(u_scdm.x, u_scdm.y, u_scdm.z, g, udm.h2, ud1, umin1, ud2, umin2);
    float ulo = qwen4_px_nib(uqp.x, 0u) * l0.x;
    float uhi = qwen4_px_nib(uqp.x, 4u) * h0.x;
    ulo = fmaf(qwen4_px_nib(uqp.x, 8u), l0.y, ulo);
    uhi = fmaf(qwen4_px_nib(uqp.x, 12u), h0.y, uhi);
    ulo = fmaf(qwen4_px_nib(uqp.x, 16u), l0.z, ulo);
    uhi = fmaf(qwen4_px_nib(uqp.x, 20u), h0.z, uhi);
    ulo = fmaf(qwen4_px_nib(uqp.x, 24u), l0.w, ulo);
    uhi = fmaf(qwen4_px_nib(uqp.x, 28u), h0.w, uhi);
    ulo = fmaf(qwen4_px_nib(uqp.y, 0u), l1.x, ulo);
    uhi = fmaf(qwen4_px_nib(uqp.y, 4u), h1.x, uhi);
    ulo = fmaf(qwen4_px_nib(uqp.y, 8u), l1.y, ulo);
    uhi = fmaf(qwen4_px_nib(uqp.y, 12u), h1.y, uhi);
    ulo = fmaf(qwen4_px_nib(uqp.y, 16u), l1.z, ulo);
    uhi = fmaf(qwen4_px_nib(uqp.y, 20u), h1.z, uhi);
    ulo = fmaf(qwen4_px_nib(uqp.y, 24u), l1.w, ulo);
    uhi = fmaf(qwen4_px_nib(uqp.y, 28u), h1.w, uhi);
    u_out = fmaf(ud1, ulo, fmaf(-umin1, lsum, fmaf(ud2, uhi, -umin2 * hsum)));
}

// Cooperative CTA load of tc tokens x tile_f4 float4s starting at k_off4 into FP32 SMEM.
__device__ __forceinline__ void qwen4_load_ktile_f4_cta(
    const float4* __restrict__ x_base4,
    uint32_t stride_f4,
    uint32_t k_off4,
    uint32_t tile_f4,
    uint32_t tc,
    float4* __restrict__ dst_smem4
) {
    const uint32_t total = tc * tile_f4;
    for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const uint32_t ti = idx / tile_f4;
        const uint32_t col = idx - ti * tile_f4;
        dst_smem4[idx] = loopy_ld_act(&x_base4[static_cast<size_t>(ti) * stride_f4 + k_off4 + col]);
    }
}

// Cooperative CTA load of tc tokens x tile_f4 float4s starting at k_off4 into __half2 (uint2) SMEM.
__device__ __forceinline__ void qwen4_load_ktile_h2_cta(
    const float4* __restrict__ x_base4,
    uint32_t stride_f4,
    uint32_t k_off4,
    uint32_t tile_f4,
    uint32_t tc,
    uint2* __restrict__ dst_smem2
) {
    const uint32_t total = tc * tile_f4;
    for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const uint32_t ti = idx / tile_f4;
        const uint32_t col = idx - ti * tile_f4;
        const float4 v = loopy_ld_act(&x_base4[static_cast<size_t>(ti) * stride_f4 + k_off4 + col]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(v.x, v.y);
        b.h2 = __floats2half2_rn(v.z, v.w);
        dst_smem2[idx] = make_uint2(a.u32, b.u32);
    }
}

// ---------------------------------------------------------------------------
// 1. Repack Kernels: Raw GGML Q8_0 & Q4_K -> CudaPacked SOA
// ---------------------------------------------------------------------------

__global__ void qwen4_repack_q8_0_raw_to_cuda_kernel(
    const uint8_t* __restrict__ raw_src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total_blocks = static_cast<size_t>(n_rows) * n_blocks;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const size_t row = idx / n_blocks;
    const size_t b = idx - row * n_blocks;
    const uint8_t* src = raw_src + idx * 34u;

    __half dh;
    uint4 q0, q1;
    memcpy(&dh, src, 2u);
    memcpy(&q0, src + 2u, 16u);
    memcpy(&q1, src + 18u, 16u);

    const size_t dst_blk = (static_cast<size_t>(dst_row_offset) + row) * n_blocks + b;
    dst_scales[dst_blk] = dh;
    dst_qs[dst_blk * 2u] = q0;
    dst_qs[dst_blk * 2u + 1u] = q1;
}

__global__ void qwen4_repack_q4_k_raw_to_cuda_kernel(
    const uint8_t* __restrict__ raw_src,
    uint4* __restrict__ dst_qs,
    uint32_t* __restrict__ dst_scales,
    __half2* __restrict__ dst_dm,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total_blocks = static_cast<size_t>(n_rows) * n_blocks;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const size_t row = idx / n_blocks;
    const size_t b = idx - row * n_blocks;
    const uint8_t* src = raw_src + idx * 144u;

    uint32_t dm_u32, sc0, sc1, sc2;
    memcpy(&dm_u32, src, 4u);
    memcpy(&sc0, src + 4u, 4u);
    memcpy(&sc1, src + 8u, 4u);
    memcpy(&sc2, src + 12u, 4u);

    const size_t dst_blk = (static_cast<size_t>(dst_row_offset) + row) * n_blocks + b;
    (void)dst_dm;
    reinterpret_cast<uint4*>(dst_scales)[dst_blk] = make_uint4(sc0, sc1, sc2, dm_u32);

    uint4* q_dst = dst_qs + dst_blk * 8u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 qv;
        memcpy(&qv, src + 16u + i * 16u, 16u);
        q_dst[i] = qv;
    }
}

// ---------------------------------------------------------------------------
// 2. Fast Zero-I2F Dequantization & Cast Kernels for cuBLAS Prefill (n_tok > 16)
// ---------------------------------------------------------------------------

__global__ void qwen4_cast_f32_to_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count
) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < count) {
        const float4 v = __ldg(&reinterpret_cast<const float4*>(src)[idx4]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<uint2*>(dst)[idx4] = make_uint2(h0.u32, h1.u32);
    } else {
        for (size_t i = base; i < count; ++i) {
            dst[i] = __float2half_rn(__ldg(&src[i]));
        }
    }
}

__global__ void qwen4_cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t count
) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < count) {
        const float4 v = __ldg(&reinterpret_cast<const float4*>(src)[idx4]);
        const uint32_t p0 = static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.x))
                          | (static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.y)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.z))
                          | (static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.w)) << 16);
        reinterpret_cast<uint2*>(dst)[idx4] = make_uint2(p0, p1);
    } else {
        for (size_t i = base; i < count; ++i) {
            dst[i] = qwen4_f32_to_bf16_rne(__ldg(&src[i]));
        }
    }
}

// 1 thread per uint4 (16 int8s -> 16 __halfs = 2 uint4s), ZERO I2F via __byte_perm.
__global__ void qwen4_dequant_q8_0_to_f16_kernel(
    const uint4* __restrict__ qs,
    const __half* __restrict__ scales,
    uint4* __restrict__ dst_u4,
    size_t total_u4
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;
    const size_t blk = idx >> 1;
    const __half2 d2 = __half2half2(__ldg(&scales[blk]));
    const uint4 q = __ldg(&qs[idx]);
    const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
    const uint2 b = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
    const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.z, d2);
    const uint2 e = qwen4_s8x4_to_h2u2_scaled(q.w, d2);
    dst_u4[idx * 2u]      = make_uint4(a.x, a.y, b.x, b.y);
    dst_u4[idx * 2u + 1u] = make_uint4(c.x, c.y, e.x, e.y);
}

// 1 thread per uint32 word (8 nibbles -> 8 __halfs = 1 uint4), ZERO I2F via lop3.
__global__ void qwen4_dequant_q4_0_to_f16_kernel(
    const uint32_t* __restrict__ qs_u32,
    const __half* __restrict__ scales,
    uint4* __restrict__ dst_u4,
    size_t total_words
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;
    const size_t blk = idx >> 2;
    const uint32_t word = __ldg(&qs_u32[idx]);
    const __half2 d2 = __half2half2(__ldg(&scales[blk]));
    Half2U32 h0, h1, h2, h3;
    h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
    h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
    h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
    h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
    dst_u4[idx] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
}

// 16 threads per Q4_K super-block (256 elems -> 32 uint4s), ZERO I2F via __byte_perm + __hfma2.
__global__ void qwen4_dequant_q4_k_to_f16_kernel(
    const uint4* __restrict__ qs,
    const uint32_t* __restrict__ scales,
    const __half2* __restrict__ dm,
    uint4* __restrict__ dst_u4,
    size_t total_blocks
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid >> 4;
    if (blk >= total_blocks) return;
    const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;

    (void)dm;
    const uint4 scdm = __ldg(reinterpret_cast<const uint4*>(scales) + blk);
    const uint2 qpair = __ldg(&reinterpret_cast<const uint2*>(qs + blk * 8u)[sub_lane]);
    Half2U32 dm_u;
    dm_u.u32 = scdm.w;
    float d1, min1, d2, min2;
    qwen4_unpack_q4_k_group_scales(
        scdm.x, scdm.y, scdm.z, g, dm_u.h2, d1, min1, d2, min2
    );
    const __half2 d1_h2 = __floats2half2_rn(d1, d1);
    const __half2 nm1_h2 = __floats2half2_rn(-min1, -min1);
    const __half2 d2_h2 = __floats2half2_rn(d2, d2);
    const __half2 nm2_h2 = __floats2half2_rn(-min2, -min2);

    const uint2 lo0 = qwen4_pack_u4x4_f16(qpair.x & 0x0F0F0F0Fu, d1_h2, nm1_h2);
    const uint2 lo1 = qwen4_pack_u4x4_f16(qpair.y & 0x0F0F0F0Fu, d1_h2, nm1_h2);
    const uint2 hi0 = qwen4_pack_u4x4_f16((qpair.x >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
    const uint2 hi1 = qwen4_pack_u4x4_f16((qpair.y >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);

    const size_t base = blk * 32u + static_cast<size_t>(g) * 8u + c;
    dst_u4[base]      = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
    dst_u4[base + 4u] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
}

// 16 threads per Q6_K super-block (256 elems -> 64 uint2s), ZERO I2F via __byte_perm + __hmul2.
__global__ void qwen4_dequant_q6_k_to_f16_kernel(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ scales,
    const __half* __restrict__ d_arr,
    uint2* __restrict__ dst_u2,
    size_t total_blocks
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid >> 4;
    if (blk >= total_blocks) return;
    const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;

    __half2 w[8];
    float s0, s2, s4, s6;
    unpack_q6_k_halfwarp_h2(
        ql + blk * 128u, qh + blk * 64u, scales + blk * 16u,
        sub_lane, w, s0, s2, s4, s6
    );
    const float d = __half2float(__ldg(&d_arr[blk]));
    const __half2 ds0 = __floats2half2_rn(d * s0, d * s0);
    const __half2 ds2 = __floats2half2_rn(d * s2, d * s2);
    const __half2 ds4 = __floats2half2_rn(d * s4, d * s4);
    const __half2 ds6 = __floats2half2_rn(d * s6, d * s6);

    Half2U32 a, b;
    const size_t base = blk * 64u + static_cast<size_t>(half_idx) * 32u + k;
    a.h2 = __hmul2(w[0], ds0); b.h2 = __hmul2(w[1], ds0); dst_u2[base]       = make_uint2(a.u32, b.u32);
    a.h2 = __hmul2(w[2], ds2); b.h2 = __hmul2(w[3], ds2); dst_u2[base + 8u]  = make_uint2(a.u32, b.u32);
    a.h2 = __hmul2(w[4], ds4); b.h2 = __hmul2(w[5], ds4); dst_u2[base + 16u] = make_uint2(a.u32, b.u32);
    a.h2 = __hmul2(w[6], ds6); b.h2 = __hmul2(w[7], ds6); dst_u2[base + 24u] = make_uint2(a.u32, b.u32);
}

// ---------------------------------------------------------------------------
// 3. Q8_0 Embedding Lookup (NO sqrt(d) scaling) & Q8_0 LM Head (Zero-I2F + Tensor Core)
// ---------------------------------------------------------------------------

__global__ void qwen4_embed_lookup_q8_0_kernel(
    const uint4* __restrict__ embd_qs,
    const __half* __restrict__ embd_scales,
    uint32_t vocab_size,
    uint32_t d,
    const uint32_t* __restrict__ tok_ids,
    const DeviceStepState* __restrict__ state,
    uint32_t imm_tok_id,
    int indirect,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    const uint32_t tok_idx = blockIdx.y;
    const uint32_t tok_id = indirect
        ? loopy_ld_act(&state->cur_tok)
        : ((tok_ids != nullptr) ? loopy_ld_act(&tok_ids[tok_idx]) : imm_tok_id);
    if (tok_id >= vocab_size) return;

    const uint32_t n_blocks = d / 32u;
    const uint32_t blk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blk_idx >> 3;
    const uint32_t sub = blk_idx & 7u;
    if (b >= n_blocks) return;

    const size_t gi = static_cast<size_t>(tok_id) * n_blocks + b;
    const float sc = __half2float(__ldg(&embd_scales[gi]));
    const int32_t* qp = reinterpret_cast<const int32_t*>(embd_qs + gi * 2u);
    const int32_t q = __ldg(&qp[sub]);

    const float4 v = make_float4(
        static_cast<float>(static_cast<int8_t>(q & 0xFF)) * sc,
        static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFF)) * sc,
        static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFF)) * sc,
        static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFF)) * sc
    );
    reinterpret_cast<float4*>(out + static_cast<size_t>(tok_idx) * d)[b * 8u + sub] = v;
}

// 2..16-token Q8_0 LM head argmax for MTP verify. Same lane layout and per-token arithmetic as
// qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel (smem path), but each weight load feeds up to TC
// tokens. Verify logits therefore match decode logits bit for bit, and the head is read once.
// Partial results are [token][group] like the other ntok stage-1 kernels.
template <uint32_t TC>
__global__ void qwen4_lm_head_q8_0_ntok_argmax_dot_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    int px
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[8][TC];
    __shared__ uint32_t smem_widx[8][TC];
    LOOPY_PDL_ENTRY();

    const uint32_t t_base = blockIdx.y * TC;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;

    for (uint32_t t = 0; t < tc; ++t) {
        if (px) {
            qwen4_load_f32_smem_cta(
                x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                qwen4_smem_f32 + static_cast<size_t>(t) * n_cols
            );
        } else {
            qwen4_load_f32_to_h2_smem_cta(
                x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                reinterpret_cast<uint2*>(qwen4_smem_f32) + static_cast<size_t>(t) * (n_cols / 4u)
            );
        }
    }
    __syncthreads();

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_qs);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const uint32_t tok_u4 = n_cols / 8u;

    float best_v[TC];
    uint32_t best_i[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        best_v[t] = -INFINITY;
        best_i[t] = 0xFFFFFFFFu;
    }

    for (uint32_t r = blockIdx.x * n_warps + warp; r < n_rows; r += stride) {
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = w_u2 + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
        if (px) {
            const float4* sm_f4 = reinterpret_cast<const float4*>(qwen4_smem_f32);
            const uint32_t tok_f4 = n_cols / 4u;
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        const float4* xt = sm_f4 + t * tok_f4;
                        acc[t] = fmaf(d, qwen4_px_dot8(q, xt[idx8 * 2u], xt[idx8 * 2u + 1u]), acc[t]);
                    }
                }
            }
        } else {
#pragma unroll 4
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            const uint2 q = __ldg(&r_qs[idx8]);
            const __half d = __ldg(&r_sc[b]);
#pragma unroll
            for (uint32_t t = 0; t < TC; ++t) {
                if (t < tc) acc[t] += qwen4_dot_q8_x8_h2_u4(q, d, sm_u4[t * tok_u4 + idx8]);
            }
        }
        }
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            const float dot = warp_reduce_sum(acc[t]);
            if (dot > best_v[t] || (dot == best_v[t] && r < best_i[t])) {
                best_v[t] = dot;
                best_i[t] = r;
            }
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            smem_wval[warp][t] = best_v[t];
            smem_widx[warp][t] = best_i[t];
        }
    }
    __syncthreads();

    if (warp == 0u) {
        for (uint32_t t = 0; t < tc; ++t) {
            float bv = (lane < n_warps) ? smem_wval[lane][t] : -INFINITY;
            uint32_t bi = (lane < n_warps) ? smem_widx[lane][t] : 0xFFFFFFFFu;
            warp_argmax(bv, bi);
            if (lane == 0u) {
                partial_vals[static_cast<size_t>(t_base + t) * gridDim.x + blockIdx.x] = bv;
                partial_idxs[static_cast<size_t>(t_base + t) * gridDim.x + blockIdx.x] = bi;
            }
        }
    }
}

// Row-blocked 2..16-token Q8_0 LM head argmax (LOOPY_QWEN4_EXACT_ROWS). Per-row dots use the
// arithmetic of qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel (smem path), but one CTA stages
// all T tokens of x, so the head is read once per step instead of once per 4 tokens, and a
// warp owns R rows so each staged x chunk is read once for R rows. Argmax ties pick the
// smaller row, so the visiting order of rows does not change the result.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t NF = qwen4_xpose_count<N>();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_val[16][32][NF];
    __shared__ uint32_t s_idx[16][32][NF];
    LOOPY_PDL_ENTRY();

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t tc = min(T, n_tok);

    for (uint32_t t = 0; t < tc; ++t) {
        qwen4_load_f32_to_h2_smem_cta(
            x + static_cast<size_t>(t) * n_cols, n_cols,
            reinterpret_cast<uint2*>(qwen4_smem_f32) + static_cast<size_t>(t) * (n_cols / 4u));
    }
    __syncthreads();

    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const uint32_t tok_u4 = n_cols / 8u;
    const uint32_t off = qwen4_xpose_offset<N>(lane);

    float best_v[NF];
    uint32_t best_i[NF];
#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        best_v[i] = -INFINITY;
        best_i[i] = 0xFFFFFFFFu;
    }

    const uint32_t n_groups = (n_rows + R - 1u) / R;
    for (uint32_t g = blockIdx.x * n_warps + warp; g < n_groups; g += gridDim.x * n_warps) {
        const uint32_t r0 = g * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
#pragma unroll 2
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            Half2U32 w[R][4];
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                uint2 q = make_uint2(0u, 0u);
                __half d_h = __float2half(0.0f);
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    q = __ldg(&wq[row_blk * 4u + idx8]);
                    d_h = __ldg(&w_scales[row_blk + b]);
                }
                const __half2 d2 = __half2half2(d_h);
                const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
                const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
                w[rr][0].u32 = a.x;
                w[rr][1].u32 = a.y;
                w[rr][2].u32 = c.x;
                w[rr][3].u32 = c.y;
            }
#pragma unroll
            for (uint32_t t = 0; t < T; ++t) {
                if (t < tc) {
                    const uint4 xv = sm_u4[t * tok_u4 + idx8];
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        acc[t * R + rr] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                    }
                }
            }
        }
        qwen4_warp_xpose_reduce<N>(acc, lane);
#pragma unroll
        for (uint32_t i = 0; i < NF; ++i) {
            const uint32_t o = off + i;
            const uint32_t r = r0 + (o % R);
            const float dot = acc[i];
            if (r < n_rows && (dot > best_v[i] || (dot == best_v[i] && r < best_i[i]))) {
                best_v[i] = dot;
                best_i[i] = r;
            }
        }
    }

#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        s_val[warp][lane][i] = best_v[i];
        s_idx[warp][lane][i] = best_i[i];
    }
    __syncthreads();
    // One thread per token scans the (warp, lane, i) slots that hold that token.
    if (threadIdx.x < tc) {
        const uint32_t t = threadIdx.x;
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t w = 0; w < n_warps; ++w) {
            for (uint32_t l = 0; l < 32u; ++l) {
                const uint32_t lo = qwen4_xpose_offset<N>(l);
#pragma unroll
                for (uint32_t i = 0; i < NF; ++i) {
                    if ((lo + i) / R != t) continue;
                    const float v = s_val[w][l][i];
                    const uint32_t ix = s_idx[w][l][i];
                    if (v > bv || (v == bv && ix < bi)) {
                        bv = v;
                        bi = ix;
                    }
                }
            }
        }
        partial_vals[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bv;
        partial_idxs[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bi;
    }
}

// PX twin of qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel (LOOPY_QWEN4_PX bit 4): f32 x of
// all T tokens in dynamic SMEM (each 8-float group split in halves, see
// qwen4_load_f32_split_smem_cta), per-row dots with the arithmetic of the 1-token PX LM head.
template <uint32_t R, uint32_t T, uint32_t NPF = 0u>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    uint32_t t_split
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t NF = qwen4_xpose_count<N>();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_val[16][32][NF];
    __shared__ uint32_t s_idx[16][32][NF];

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t n_cta = gridDim.x / t_split;
    const uint32_t cta = blockIdx.x / t_split;
    const uint32_t n_groups = (n_rows + R - 1u) / R;
    const uint32_t g0 = cta * n_warps + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (g0 < n_groups) {
            const uint32_t r0 = g0 * R;
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
#pragma unroll
                    for (uint32_t i = 0; i < NPF; ++i) {
                        const uint32_t b = blk_lane + i * 8u;
                        if (b < n_blocks) {
                            pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                            pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    // t_split = 2 when the f32 x of all tokens does not fit in SMEM: CTA pair (2c, 2c + 1) then
    // covers tokens [0, T) and [T, n_tok) of the same rows, so the second weight read of a row
    // mostly hits L2. Partials stay indexed [token][cta], with gridDim.x / t_split CTAs per token.
    const uint32_t t0 = (blockIdx.x % t_split) * T;
    const uint32_t tc = min(T, n_tok - t0);
    const uint32_t c4 = n_cols >> 2;
    const uint32_t n8 = n_cols >> 3;
    float4* sx4 = reinterpret_cast<float4*>(qwen4_smem_f32);

    for (uint32_t t = 0; t < tc; ++t) {
        qwen4_load_f32_split_smem_cta(x + static_cast<size_t>(t0 + t) * n_cols, n_cols, sx4 + static_cast<size_t>(t) * c4);
    }
    __syncthreads();

    const uint32_t off = qwen4_xpose_offset<N>(lane);

    float best_v[NF];
    uint32_t best_i[NF];
#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        best_v[i] = -INFINITY;
        best_i[i] = 0xFFFFFFFFu;
    }

    for (uint32_t g = g0; g < n_groups; g += n_cta * n_warps) {
        const uint32_t r0 = g * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0) {
#pragma unroll
                for (uint32_t i = 0; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint32_t idx8 = b * 4u + sub;
                        float w[R][8];
                        float dsc[R];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            const uint32_t r = r0 + rr;
                            if (r < n_rows) {
                                qwen4_px_w8(pq[rr][i], w[rr]);
                                dsc[rr] = __half2float(pd[rr][i]);
                            } else {
#pragma unroll
                                for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                                dsc[rr] = 0.0f;
                            }
                        }
#pragma unroll
                        for (uint32_t t = 0; t < T; ++t) {
                            if (t < tc) {
                                const float4 xf0 = sx4[t * c4 + idx8];
                                const float4 xf1 = sx4[t * c4 + n8 + idx8];
#pragma unroll
                                for (uint32_t rr = 0; rr < R; ++rr) {
                                    acc[t * R + rr] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[t * R + rr]);
                                }
                            }
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
#pragma unroll 2
        for (uint32_t b = b0; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float w[R][8];
            float dsc[R];
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                uint2 q = make_uint2(0u, 0u);
                __half d_h = __float2half(0.0f);
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    q = __ldg(&wq[row_blk * 4u + idx8]);
                    d_h = __ldg(&w_scales[row_blk + b]);
                }
                qwen4_px_w8(q, w[rr]);
                dsc[rr] = __half2float(d_h);
            }
#pragma unroll
            for (uint32_t t = 0; t < T; ++t) {
                if (t < tc) {
                    const float4 xf0 = sx4[t * c4 + idx8];
                    const float4 xf1 = sx4[t * c4 + n8 + idx8];
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        acc[t * R + rr] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[t * R + rr]);
                    }
                }
            }
        }
        qwen4_warp_xpose_reduce<N>(acc, lane);
#pragma unroll
        for (uint32_t i = 0; i < NF; ++i) {
            const uint32_t o = off + i;
            const uint32_t r = r0 + (o % R);
            const float dot = acc[i];
            if (r < n_rows && (dot > best_v[i] || (dot == best_v[i] && r < best_i[i]))) {
                best_v[i] = dot;
                best_i[i] = r;
            }
        }
    }

#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        s_val[warp][lane][i] = best_v[i];
        s_idx[warp][lane][i] = best_i[i];
    }
    __syncthreads();
    if (warp < tc) {
        const uint32_t t = warp;
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        const uint32_t lo = qwen4_xpose_offset<N>(lane);
        for (uint32_t w = 0u; w < n_warps; ++w) {
#pragma unroll
            for (uint32_t i = 0u; i < NF; ++i) {
                if ((lo + i) / R != t) continue;
                const float v = s_val[w][lane][i];
                const uint32_t ix = s_idx[w][lane][i];
                if (v > bv || (v == bv && ix < bi)) {
                    bv = v;
                    bi = ix;
                }
            }
        }
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[static_cast<size_t>(t0 + t) * n_cta + cta] = bv;
            partial_idxs[static_cast<size_t>(t0 + t) * n_cta + cta] = bi;
        }
    }
}

// 1-token PX LM head argmax with 1 wave (n_sm * k, 16 warps/CTA, R=2 rows/warp) and pre-wait weight prefetch.
template <uint32_t R, uint32_t NPF>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[16];
    __shared__ uint32_t smem_widx[16];

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t n_groups = (n_rows + R - 1u) / R;
    const uint32_t g0 = blockIdx.x * n_warps + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (g0 < n_groups) {
            const uint32_t r0 = g0 * R;
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
#pragma unroll
                    for (uint32_t i = 0; i < NPF; ++i) {
                        const uint32_t b = blk_lane + i * 8u;
                        if (b < n_blocks) {
                            pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                            pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    qwen4_load_f32_split_smem_cta(x, n_cols, reinterpret_cast<float4*>(qwen4_smem_f32));
    __syncthreads();

    const float4* sx4 = reinterpret_cast<const float4*>(qwen4_smem_f32);
    const uint32_t n8 = n_cols >> 3;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t g = g0; g < n_groups; g += gridDim.x * n_warps) {
        const uint32_t r0 = g * R;
        float acc[R];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) acc[rr] = 0.0f;
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0) {
#pragma unroll
                for (uint32_t i = 0; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint32_t idx8 = b * 4u + sub;
                        const float4 xf0 = sx4[idx8];
                        const float4 xf1 = sx4[n8 + idx8];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            const uint32_t r = r0 + rr;
                            if (r < n_rows) {
                                acc[rr] = fmaf(__half2float(pd[rr][i]), qwen4_px_dot8(pq[rr][i], xf0, xf1), acc[rr]);
                            }
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
#pragma unroll 4
        for (uint32_t b = b0; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            const float4 xf0 = sx4[idx8];
            const float4 xf1 = sx4[n8 + idx8];
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    acc[rr] = fmaf(__half2float(__ldg(&w_scales[row_blk + b])),
                                   qwen4_px_dot8(__ldg(&wq[row_blk * 4u + idx8]), xf0, xf1), acc[rr]);
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            const float dot = warp_reduce_sum(acc[rr]);
            if (r < n_rows && (dot > best_v || (dot == best_v && r < best_i))) {
                best_v = dot;
                best_i = r;
            }
        }
    }

    if (lane == 0u) {
        smem_wval[warp] = best_v;
        smem_widx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < n_warps) ? smem_wval[lane] : -INFINITY;
        uint32_t bi = (lane < n_warps) ? smem_widx[lane] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
        }
    }
}

// Raises the dynamic SMEM limit of every row-blocked LM head kernel (f16 and PX, all T) to the
// opt-in maximum minus 4 KiB of static SMEM, once. cudaFuncSetAttribute during a stream capture
// invalidates the capture (CUDA error 901 at the end of capture), so launch_qwen4_quant_warmup
// calls this before any graph is captured.
// -1 = not set yet. Atomic plus a mutex around the setup, so engines on several host threads can
// reach this at the same time.
static std::atomic<int> g_qwen4_lmh_rows_smem_limit{-1};
static std::mutex g_qwen4_lmh_rows_mu;

static void qwen4_lm_head_rows_init_attrs() {
    if (g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire) >= 0) return;
    std::lock_guard<std::mutex> lock(g_qwen4_lmh_rows_mu);
    if (g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire) >= 0) return;
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const int limit = optin - 4096;
    if (limit <= 48 * 1024) {
        g_qwen4_lmh_rows_smem_limit.store(48 * 1024, std::memory_order_release);
        return;
    }
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 2u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 4u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 8u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 16u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 2u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 2u, 1u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 4u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 8u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 16u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    g_qwen4_lmh_rows_smem_limit.store(limit, std::memory_order_release);
}

struct Qwen4LmhRowsDevAttrs {
    int n_sm = 128;
    int smem_optin = 0;
    int smem_per_sm = 0;
    int max_threads_per_sm = 1536;
};

// Device attributes for the LM head rows launcher, read once (thread-safe static init).
static const Qwen4LmhRowsDevAttrs& qwen4_lmh_rows_dev_attrs() {
    static const Qwen4LmhRowsDevAttrs a = [] {
        Qwen4LmhRowsDevAttrs r;
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&r.n_sm, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&r.smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&r.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
        cudaDeviceGetAttribute(&r.max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
        if (r.n_sm <= 0) r.n_sm = 128;
        if (r.max_threads_per_sm <= 0) r.max_threads_per_sm = 1536;
        return r;
    }();
    return a;
}

template <uint32_t T>
static void qwen4_launch_lm_head_q8_0_ntok_rows_t(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok,
    float* partial_vals, uint32_t* partial_idxs, uint32_t n_groups, size_t smem_bytes, bool px,
    uint32_t t_split
) {
    constexpr uint32_t R = 2u;
    if (px) {
        constexpr uint32_t NPF = (T <= 2u) ? 1u : 0u;
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<R, T, NPF>,
            n_groups * t_split, 512, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, t_split);
    } else {
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<R, T>,
            n_groups, 512, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs);
    }
}

// Returns true if the row-blocked kernel handled the 2..16-token LM head argmax stage 1.
static bool qwen4_lm_head_q8_0_ntok_rows(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok,
    float* partial_vals, uint32_t* partial_idxs, uint32_t* n_groups_out
) {
    const bool px = (qwen4_px_flags() & 4) != 0;
    if (!qwen4_exact_rows_lmhead_enabled() || n_tok < 2u || n_tok > 16u || (n_cols % 32u) != 0u
        || n_cols > (px ? QWEN4_SMEM_MAX_HALFS / 2u : QWEN4_SMEM_MAX_HALFS)) {
        return false;
    }
    uint32_t T = (n_tok <= 2u && qwen4_exact_rows_t2_enabled())
        ? 2u : ((n_tok <= 4u) ? 4u : ((n_tok <= 8u) ? 8u : 16u));
    size_t smem_bytes = static_cast<size_t>(n_tok) * n_cols * (px ? sizeof(float) : sizeof(__half));
    const Qwen4LmhRowsDevAttrs& da = qwen4_lmh_rows_dev_attrs();
    const int n_sm = da.n_sm;
    const int smem_optin = da.smem_optin;
    const int smem_per_sm = da.smem_per_sm;
    // With PX the f32 x of 9..16 tokens can exceed SMEM; then two CTAs per row group split the
    // tokens 8 + (n_tok - 8) (see t_split in the PX kernel). LOOPY_QWEN4_LMHEAD_PX_SPLIT=0 keeps
    // the old fallback to the dot kernel.
    uint32_t t_split = 1u;
    static const bool px_split = getenv("LOOPY_QWEN4_LMHEAD_PX_SPLIT") == nullptr || getenv("LOOPY_QWEN4_LMHEAD_PX_SPLIT")[0] != '0';
    if (px && px_split && T == 16u && smem_bytes + 4096u > static_cast<size_t>(smem_optin > 0 ? smem_optin : 48 * 1024)) {
        T = 8u;
        t_split = 2u;
        smem_bytes = static_cast<size_t>(8u) * n_cols * sizeof(float);
    }
    // Static smem (per-lane argmax slots) is small; keep 4 KiB of headroom for it. Over 48 KiB
    // the kernel needs the raised limit, which can only be set outside a graph capture.
    if (smem_bytes + 4096u > static_cast<size_t>(smem_optin > 0 ? smem_optin : 48 * 1024)) return false;
    if (smem_bytes > 48u * 1024u) {
        if (g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire) < 0) {
            if (qwen4_is_stream_capturing(stream)) return false;
            qwen4_lm_head_rows_init_attrs();
        }
        if (smem_bytes > static_cast<size_t>(g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire))) return false;
    }
    // One wave of CTAs: x is staged once per CTA, then rows are grid-strided.
    const size_t per_cta = smem_bytes + 4096u;
    uint32_t per_sm = (smem_per_sm > 0) ? static_cast<uint32_t>(static_cast<size_t>(smem_per_sm) / per_cta) : 1u;
    const uint32_t max_cta_per_sm = static_cast<uint32_t>(da.max_threads_per_sm / 512);
    const uint32_t cap_per_sm = max_cta_per_sm < 1u ? 1u : (max_cta_per_sm > 4u ? 4u : max_cta_per_sm);
    per_sm = per_sm < 1u ? 1u : (per_sm > cap_per_sm ? cap_per_sm : per_sm);
    uint32_t n_groups = static_cast<uint32_t>(n_sm) * per_sm;
    if (n_groups > 2048u) n_groups = 2048u;
    n_groups = (n_groups + t_split - 1u) / t_split;  // keep one wave when CTA pairs share rows
    if (T == 2u) {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<2u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split);
    } else if (T == 4u) {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<4u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split);
    } else if (T == 8u) {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<8u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split);
    } else {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<16u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split);
    }
    *n_groups_out = n_groups;
    return true;
}

// 1-token Q8_0 LM head argmax: 4 lanes/block (8 blocks/warp = 256B coalesced LDG.E.64),
// 4 KiB __half2 SMEM (0 bank conflicts!), zero-I2F 0x4800 __byte_perm + 2-term __hfma2 -> FP32!
template <bool PX>
__global__ void qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    constexpr bool px = PX;
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[8];
    __shared__ uint32_t smem_widx[8];

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;  // 0..7 (8 blocks in flight per warp!)
    const uint32_t sub = lane & 3u;       // 0..3 (8 elems = uint2 per lane)
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;

    const bool use_smem = px ? (n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) : (n_cols <= QWEN4_SMEM_MAX_HALFS);
    if (use_smem) {
        if (px) {
            qwen4_load_f32_split_smem_cta(x, n_cols, reinterpret_cast<float4*>(qwen4_smem_f32));
        } else {
            qwen4_load_f32_to_h2_smem_cta(x, n_cols, reinterpret_cast<uint2*>(qwen4_smem_f32));
        }
        __syncthreads();
    }

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_qs);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const float4* gx4 = reinterpret_cast<const float4*>(x);
    const float4* xs4 = use_smem ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
    const uint32_t xm = use_smem ? 1u : 2u;            // SMEM split layout vs interleaved global x
    const uint32_t xo = use_smem ? (n_cols >> 3) : 1u;

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t r = blockIdx.x * n_warps + warp; r < n_rows; r += stride) {
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = w_u2 + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc = 0.0f;
        if (px && use_smem) {
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc = fmaf(__half2float(__ldg(&r_sc[b])),
                           qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
            }
        } else if (px) {
            // x too large for SMEM: read it from global with coherent loads (PDL rule).
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc = fmaf(__half2float(__ldg(&r_sc[b])),
                           qwen4_px_dot8(__ldg(&r_qs[idx8]), loopy_ld_act(&gx4[idx8 * xm]),
                                         loopy_ld_act(&gx4[idx8 * xm + xo])), acc);
            }
        } else if (use_smem) {
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
            }
        } else {
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
                const float4 x0 = loopy_ld_act(&gx4[idx8 * 2u]);
                const float4 x1 = loopy_ld_act(&gx4[idx8 * 2u + 1u]);
                acc = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), x0) + dot_s8x4_f4(static_cast<int32_t>(q.y), x1), acc);
            }
        }
        const float dot = warp_reduce_sum(acc);
        if (dot > best_v || (dot == best_v && r < best_i)) {
            best_v = dot;
            best_i = r;
        }
    }

    if (lane == 0u) {
        smem_wval[warp] = best_v;
        smem_widx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < n_warps) ? smem_wval[lane] : -INFINITY;
        uint32_t bi = (lane < n_warps) ? smem_widx[lane] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
        }
    }
}

// Tensor Core (mma.sync.aligned.m16n8k16) multi-token Q8_0 LM head argmax (n_tok >= 2).
// Each warp computes 16 vocab rows x up to 8 tokens in FP16->FP32 Tensor Cores!
// 100% CUDA-Graph-safe, zero SMEM bank conflicts (padded stride = cols_h2 + 4), reads 540 MB ONCE for Batch-8!
__global__ void qwen4_lm_head_q8_0_ntok_argmax_mma_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[8 * 8];
    __shared__ uint32_t smem_widx[8 * 8];

    const uint32_t cols_h2 = n_cols >> 1;
    const uint32_t sm_stride_h2 = cols_h2 + 4u; // +4 uint32s -> 0 SMEM bank conflicts across gid=0..7!
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;  // 0..7
    const uint32_t tig = lane & 3u;  // 0..3
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t row_stride = gridDim.x * n_warps * 16u;

    const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(w_qs);
    uint32_t* sm_h2 = reinterpret_cast<uint32_t*>(qwen4_smem_f32);

    for (uint32_t t_base = 0u; t_base < n_tok; t_base += 8u) {
        const uint32_t tc = min(8u, n_tok - t_base);
        const uint32_t cols4 = n_cols >> 2;
        const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
        const uint32_t tot4 = tc * cols4;
        for (uint32_t idx = threadIdx.x; idx < tot4; idx += blockDim.x) {
            const uint32_t ti = idx / cols4;
            const uint32_t c4 = idx - ti * cols4;
            const float4 v = __ldg(&x_base4[idx]);
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(v.x, v.y);
            b.h2 = __floats2half2_rn(v.z, v.w);
            sm_h2[ti * sm_stride_h2 + c4 * 2u]      = a.u32;
            sm_h2[ti * sm_stride_h2 + c4 * 2u + 1u] = b.u32;
        }
        // Zero unused token slots in [tc..8) so gid >= tc loads valid zeros.
        if (tc < 8u) {
            const uint32_t rem_h2 = (8u - tc) * sm_stride_h2;
            for (uint32_t idx = threadIdx.x; idx < rem_h2; idx += blockDim.x) {
                sm_h2[tc * sm_stride_h2 + idx] = 0u;
            }
        }
        __syncthreads();

        float bv0 = -INFINITY, bv1 = -INFINITY;
        uint32_t bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;
        const uint32_t* xb_row = sm_h2 + gid * sm_stride_h2;

        for (uint32_t r_base = (blockIdx.x * n_warps + warp) * 16u; r_base < n_rows; r_base += row_stride) {
            const uint32_t r0 = r_base + gid;
            const uint32_t r1 = r0 + 8u;
            const bool v0 = (r0 < n_rows);
            const bool v1 = (r1 < n_rows);
            const size_t blk0 = static_cast<size_t>(v0 ? r0 : 0u) * n_blocks;
            const size_t blk1 = static_cast<size_t>(v1 ? r1 : 0u) * n_blocks;
            const uint16_t* q0_ptr = w_u16 + blk0 * 16u;
            const uint16_t* q1_ptr = w_u16 + blk1 * 16u;
            const __half* s0_ptr = w_scales + blk0;
            const __half* s1_ptr = w_scales + blk1;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint32_t b = 0u; b < n_blocks; ++b) {
                const __half2 d0 = v0 ? __half2half2(__ldg(&s0_ptr[b])) : __floats2half2_rn(0.0f, 0.0f);
                const __half2 d1 = v1 ? __half2half2(__ldg(&s1_ptr[b])) : __floats2half2_rn(0.0f, 0.0f);
                const uint32_t bo = b * 16u;

                const uint32_t a0_lo = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + tig]), d0) : 0u;
                const uint32_t a1_lo = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + tig]), d1) : 0u;
                const uint32_t a2_lo = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + 4u + tig]), d0) : 0u;
                const uint32_t a3_lo = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + 4u + tig]), d1) : 0u;

                qwen4_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3,
                    a0_lo, a1_lo, a2_lo, a3_lo,
                    xb_row[bo + tig], xb_row[bo + 4u + tig],
                    acc0, acc1, acc2, acc3
                );

                const uint32_t a0_hi = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + 8u + tig]), d0) : 0u;
                const uint32_t a1_hi = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + 8u + tig]), d1) : 0u;
                const uint32_t a2_hi = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + 12u + tig]), d0) : 0u;
                const uint32_t a3_hi = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + 12u + tig]), d1) : 0u;

                qwen4_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3,
                    a0_hi, a1_hi, a2_hi, a3_hi,
                    xb_row[bo + 8u + tig], xb_row[bo + 12u + tig],
                    acc0, acc1, acc2, acc3
                );
            }

            // acc0=(r0, tig*2), acc1=(r0, tig*2+1), acc2=(r1, tig*2), acc3=(r1, tig*2+1)
            if (v0) {
                if (acc0 > bv0 || (acc0 == bv0 && r0 < bi0)) { bv0 = acc0; bi0 = r0; }
                if (acc1 > bv1 || (acc1 == bv1 && r0 < bi1)) { bv1 = acc1; bi1 = r0; }
            }
            if (v1) {
                if (acc2 > bv0 || (acc2 == bv0 && r1 < bi0)) { bv0 = acc2; bi0 = r1; }
                if (acc3 > bv1 || (acc3 == bv1 && r1 < bi1)) { bv1 = acc3; bi1 = r1; }
            }
        }

        // Reduce across gid=0..7 (stride 4 in lane index -> keeps tig fixed!).
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
            const uint32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
            const uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if (gid == 0u) {
            const uint32_t t0 = tig * 2u;
            const uint32_t t1 = t0 + 1u;
            if (t0 < tc) { smem_wval[t0 * n_warps + warp] = bv0; smem_widx[t0 * n_warps + warp] = bi0; }
            if (t1 < tc) { smem_wval[t1 * n_warps + warp] = bv1; smem_widx[t1 * n_warps + warp] = bi1; }
        }
        __syncthreads();

        if (warp == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                float best_v = (lane < n_warps) ? smem_wval[ti * n_warps + lane] : -INFINITY;
                uint32_t best_i = (lane < n_warps) ? smem_widx[ti * n_warps + lane] : 0xFFFFFFFFu;
                warp_argmax(best_v, best_i);
                if (lane == 0u) {
                    partial_vals[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_v;
                    partial_idxs[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_i;
                }
            }
        }
        __syncthreads();
    }
}

// Fallback multi-token Q8_0 LM head argmax when 8 * (n_cols/2 + 4) * 4 > 46 KiB.
__global__ void qwen4_lm_head_q8_0_ntok_argmax_fallback_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    __shared__ float smem_wval[8 * 8];
    __shared__ uint32_t smem_widx[8 * 8];

    const uint32_t cols4 = n_cols >> 2;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 3;
    const uint32_t sub = lane & 7u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;
    const int32_t* w_i32 = reinterpret_cast<const int32_t*>(w_qs);

    for (uint32_t t_base = 0u; t_base < n_tok; t_base += 8u) {
        const uint32_t tc = min(8u, n_tok - t_base);
        const float4* gx4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
        float bv[8];
        uint32_t bi[8];
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) { bv[ti] = -INFINITY; bi[ti] = 0xFFFFFFFFu; }

        for (uint32_t r = blockIdx.x * n_warps + warp; r < n_rows; r += stride) {
            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
            const int32_t* r_qs = w_i32 + row_blk * 8u;
            const __half* r_sc = w_scales + row_blk;
            float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t b = blk_lane; b < n_blocks; b += 4u) {
                const uint32_t idx4 = b * 8u + sub;
                const int32_t q = __ldg(&r_qs[idx4]);
                const float d = __half2float(__ldg(&r_sc[b]));
                for (uint32_t ti = 0u; ti < tc; ++ti) {
                    a[ti] = fmaf(d, dot_s8x4_f4(q, __ldg(&gx4[static_cast<size_t>(ti) * cols4 + idx4])), a[ti]);
                }
            }
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                const float d = warp_reduce_sum(a[ti]);
                if (d > bv[ti] || (d == bv[ti] && r < bi[ti])) { bv[ti] = d; bi[ti] = r; }
            }
        }

        if (lane == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                smem_wval[ti * n_warps + warp] = bv[ti];
                smem_widx[ti * n_warps + warp] = bi[ti];
            }
        }
        __syncthreads();
        if (warp == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                float best_v = (lane < n_warps) ? smem_wval[ti * n_warps + lane] : -INFINITY;
                uint32_t best_i = (lane < n_warps) ? smem_widx[ti * n_warps + lane] : 0xFFFFFFFFu;
                warp_argmax(best_v, best_i);
                if (lane == 0u) {
                    partial_vals[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_v;
                    partial_idxs[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_i;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void qwen4_lm_head_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const uint32_t* __restrict__ partial_idxs,
    uint32_t n_groups,
    uint32_t n_tok,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    int update_state
) {
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    __shared__ float smem_val[16];
    __shared__ uint32_t smem_idx[16];

    const float* pvals = partial_vals + static_cast<size_t>(t) * n_groups;
    const uint32_t* pidxs = partial_idxs + static_cast<size_t>(t) * n_groups;

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = threadIdx.x; i < n_groups; i += blockDim.x) {
        const float v = loopy_ld_act(&pvals[i]);
        const uint32_t idx = loopy_ld_act(&pidxs[i]);
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    warp_argmax(bv, bi);
    if (lane == 0u) {
        smem_val[warp] = bv;
        smem_idx[warp] = bi;
    }
    __syncthreads();

    if (warp == 0u) {
        float fbv = (lane < n_warps) ? smem_val[lane] : -INFINITY;
        uint32_t fbi = (lane < n_warps) ? smem_idx[lane] : 0xFFFFFFFFu;
        warp_argmax(fbv, fbi);
        if (lane == 0u) {
            out_tokens[t] = fbi;
            if (update_state && t == 0u && state != nullptr) {
                state->out_tok = fbi;
                state->cur_tok = fbi;
                state->cur_pos = loopy_ld_act(&state->cur_pos) + 1u;
                const uint32_t chain_len = loopy_ld_act(&state->chain_len);
                if (chain_len < 64u) {
                    state->chain_tokens[chain_len] = fbi;
                    state->chain_len = chain_len + 1u;
                }
            }
        }
    }
}

__global__ void qwen4_lm_head_q8_0_logits_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ logits,
    int px
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;

    const uint32_t n_blocks = n_cols / 32u;
    const float* xptr = x + static_cast<size_t>(t) * n_cols;
    const bool use_smem = px ? (n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) : (n_cols <= QWEN4_SMEM_MAX_HALFS);
    if (use_smem) {
        if (px) {
            qwen4_load_f32_smem_cta(xptr, n_cols, qwen4_smem_f32);
        } else {
            qwen4_load_f32_to_h2_smem_cta(xptr, n_cols, reinterpret_cast<uint2*>(qwen4_smem_f32));
        }
        __syncthreads();
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    if (r >= n_rows) return;

    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
    const __half* r_sc = w_scales + row_blk;
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const float4* gx4 = reinterpret_cast<const float4*>(xptr);

    float acc = 0.0f;
    if (px) {
        const float4* xs4 = use_smem ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc = fmaf(__half2float(__ldg(&r_sc[b])),
                       qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * 2u], xs4[idx8 * 2u + 1u]), acc);
        }
    } else if (use_smem) {
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
        }
    } else {
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            const uint2 q = __ldg(&r_qs[idx8]);
            const float d = __half2float(__ldg(&r_sc[b]));
            acc = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), __ldg(&gx4[idx8 * 2u]))
                        + dot_s8x4_f4(static_cast<int32_t>(q.y), __ldg(&gx4[idx8 * 2u + 1u])), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        logits[static_cast<size_t>(t) * n_rows + r] = acc;
    }
}

// ---------------------------------------------------------------------------
// 4. Dense GEMV (Zero-I2F 0x4800) & Tensor Core MMA GEMM (Q8_0, Q4_K, Q6_K, BF16, F32)
// ---------------------------------------------------------------------------

// 1-row/CTA, 256-thread/row, 0-SMEM zero-I2F Q8_0 GEMV for small-n_rows / large-K
// (hc_*_down_inject [260, 8192] x 80 = 181 MB/tok -> 260 CTAs, 64 blocks/iter = 2 KB coalesced!).
// PF: the first QWEN4_GEMV_PF_ITERS iterations' weights are loaded into registers before the
// PDL wait, so a CTA that launches early streams weights while the previous kernel finishes.
// The accumulation order is unchanged, so the result is bit-identical with PF off.
#define QWEN4_GEMV_PF_ITERS 8u
// LOOPY_QWEN4_GEMV_PF: 0 = no pre-wait weight loads, 1 = 8 iterations, 2 = 16 iterations,
// 3 (default) = 8 iterations for rows of <= 64 Q8_0 blocks, else 16, for the LANE_W=32 Q8_0 GEMV
// (other kernels use their fixed prefetch for any non-zero mode).
static int qwen4_gemv_pf_mode() {
    static const int mode = [] {
        const char* e = getenv("LOOPY_QWEN4_GEMV_PF");
        if (e == nullptr || e[0] == '\0') return 3;
        if (e[0] == '0') return 0;
        if (e[0] == '1') return 1;
        if (e[0] == '3') return 3;
        return 2;
    }();
    return mode;
}
static bool qwen4_gemv_pf_enabled() {
    return qwen4_gemv_pf_mode() != 0;
}

// Kernel that launch_q8_0_gemm_packed runs for one token. The fused kernels that reproduce one
// of these routes check it, so a fused launch only ever replaces the route it matches.
enum Qwen4Q8Gemv1Route {
    QWEN4_Q8_GEMV1_SMALL_M,     // qwen4_gemv_q8_0_1tok_small_m_kernel
    QWEN4_Q8_GEMV1_LANE4,       // qwen4_gemv_q8_0_1tok_kernel<4>
    QWEN4_Q8_GEMV1_LANE16,      // qwen4_gemv_q8_0_1tok_kernel<16>
    QWEN4_Q8_GEMV1_LANE32_SMEM, // qwen4_gemv_q8_0_1tok_kernel<32>, x staged in SMEM (f16, or f32 with px)
    QWEN4_Q8_GEMV1_LANE32_GMEM, // qwen4_gemv_q8_0_1tok_kernel<32>, x read from global
};

// px = LOOPY_QWEN4_PX bit 1 is on (f32 x in SMEM halves the K that fits).
static Qwen4Q8Gemv1Route qwen4_q8_0_gemv1_route(uint32_t n_rows, uint32_t n_cols, int px) {
    const uint32_t n_blocks = n_cols / 32u;
    if (n_rows <= 512u && n_blocks >= 32u) return QWEN4_Q8_GEMV1_SMALL_M;
    if (n_blocks < 4u) return QWEN4_Q8_GEMV1_LANE4;
    if (n_blocks < 8u) return QWEN4_Q8_GEMV1_LANE16;
    const uint32_t smem_max = px ? QWEN4_SMEM_MAX_HALFS / 2u : QWEN4_SMEM_MAX_HALFS;
    return (n_cols <= smem_max) ? QWEN4_Q8_GEMV1_LANE32_SMEM : QWEN4_Q8_GEMV1_LANE32_GMEM;
}

// True when launch_f32_gemm runs qwen4_gemv_f32_1tok_small_m_kernel for one token.
static bool qwen4_f32_gemv1_small_m(uint32_t n_rows, uint32_t n_cols) {
    return n_rows > 0u && n_rows <= 512u && n_cols >= 512u && (n_cols & 3u) == 0u;
}

template <bool PF>
__global__ void qwen4_gemv_q8_0_1tok_small_m_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out,
    int px
) {
    __shared__ float s_warp[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;  // 0..63 (64 blocks in flight per CTA!)
    const uint32_t sub = threadIdx.x & 3u;      // 0..3 (8 elems = uint2 per lane)
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
    const __half* r_sc = w_scales + row_blk;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    uint32_t b0 = blk_tid;
    if (PF) {
        constexpr uint32_t NP = 4u;
        uint2 pq[NP];
        __half pd[NP];
#pragma unroll
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t b = blk_tid + i * 64u;
            if (b < n_blocks) {
                pq[i] = __ldg(&r_qs[b * 4u + sub]);
                pd[i] = __ldg(&r_sc[b]);
            }
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t b = blk_tid + i * 64u;
            if (b < n_blocks) {
                const uint32_t idx8 = b * 4u + sub;
                const float4 xf0 = loopy_ld_act(&x4[idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[idx8 * 2u + 1u]);
                if (px) {
                    acc = fmaf(__half2float(pd[i]), qwen4_px_dot8(pq[i], xf0, xf1), acc);
                    continue;
                }
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                acc += qwen4_dot_q8_x8_h2_u4(pq[i], pd[i], make_uint4(h0.u32, h1.u32, h2.u32, h3.u32));
            }
        }
        b0 = blk_tid + NP * 64u;
    } else {
        LOOPY_PDL_ENTRY();
    }
#pragma unroll 4
    for (uint32_t b = b0; b < n_blocks; b += 64u) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 q = __ldg(&r_qs[idx8]);
        const __half d_h = __ldg(&r_sc[b]);
        const float4 xf0 = loopy_ld_act(&x4[idx8 * 2u]);
        const float4 xf1 = loopy_ld_act(&x4[idx8 * 2u + 1u]);
        if (px) {
            acc = fmaf(__half2float(d_h), qwen4_px_dot8(q, xf0, xf1), acc);
            continue;
        }
        Half2U32 h0, h1, h2, h3;
        h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
        h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
        h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
        h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
        acc += qwen4_dot_q8_x8_h2_u4(q, d_h, make_uint4(h0.u32, h1.u32, h2.u32, h3.u32));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        out[r] = total;
    }
}

// Zero-I2F bank-conflict-free Q8_0 1-token GEMV: 4 lanes/block (8 blocks/warp = 256B coalesced!).
// LANE_W=32 for n_blocks >= 8 (8 blocks/iter), LANE_W=16 for n_blocks 4..7, LANE_W=4 for n_blocks 1..3.
// PF: see qwen4_gemv_q8_0_1tok_small_m_kernel (weights for the first iterations load before
// the PDL wait; accumulation order unchanged).
// px (LOOPY_QWEN4_PX bit 1): x stays f32 (in SMEM when n_cols <= QWEN4_SMEM_MAX_HALFS / 2,
// else read from global, same values either way) and each 8-element partial is
// fmaf(d, qwen4_px_dot8(q, x), acc).
template <uint32_t LANE_W, uint32_t NPF, bool PX>
__global__ void qwen4_gemv_q8_0_1tok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    constexpr bool px = PX;
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t n_blocks = n_cols / 32u;
    const bool use_smem = px ? (n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) : (n_cols <= QWEN4_SMEM_MAX_HALFS);

    const uint32_t rows_per_cta = blockDim.x / LANE_W;
    const uint32_t local_row = threadIdx.x / LANE_W;
    const uint32_t group_lane = threadIdx.x & (LANE_W - 1u);
    const uint32_t blk_lane = group_lane >> 2;
    const uint32_t sub = group_lane & 3u;
    const uint32_t blk_step = LANE_W >> 2;
    const uint32_t r0 = blockIdx.x * rows_per_cta + local_row;
    const uint32_t r_stride = gridDim.x * rows_per_cta;

    constexpr bool PF = NPF > 0u;
    constexpr uint32_t NP = PF ? NPF : 1u;
    uint2 pq[NP];
    __half pd[NP];
    if (PF && use_smem && r0 < n_rows) {
        const size_t row_blk0 = static_cast<size_t>(r0) * n_blocks;
        const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
        const __half* r_sc0 = w_scales + row_blk0;
#pragma unroll
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t b = blk_lane + i * blk_step;
            if (b < n_blocks) {
                pq[i] = __ldg(&r_qs0[b * 4u + sub]);
                pd[i] = __ldg(&r_sc0[b]);
            }
        }
    }
    LOOPY_PDL_ENTRY();
    if (use_smem) {
        if (px) {
            qwen4_load_f32_split_smem_cta(x, n_cols, reinterpret_cast<float4*>(qwen4_smem_f32));
        } else {
            qwen4_load_f32_to_h2_smem_cta(x, n_cols, reinterpret_cast<uint2*>(qwen4_smem_f32));
        }
        __syncthreads();
    }

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const float4* gx4 = reinterpret_cast<const float4*>(x);
    for (uint32_t r = r0; r < n_rows; r += r_stride) {
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        const bool pf_row = PF && use_smem && (r == r0);
        float acc = 0.0f;
        if (px) {
            // SMEM holds the split layout (halves of chunk c at c and n8 + c); global x is interleaved.
            const float4* xs4 = use_smem ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
            const uint32_t xm = use_smem ? 1u : 2u;
            const uint32_t xo = use_smem ? (n_cols >> 3) : 1u;
            uint32_t b0 = blk_lane;
            if (pf_row) {
#pragma unroll
                for (uint32_t i = 0; i < NP; ++i) {
                    const uint32_t b = blk_lane + i * blk_step;
                    if (b < n_blocks) {
                        const uint32_t idx8 = b * 4u + sub;
                        acc = fmaf(__half2float(pd[i]), qwen4_px_dot8(pq[i], xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
                    }
                }
                b0 = blk_lane + NP * blk_step;
            }
            if (use_smem) {
#pragma unroll 4
                for (uint32_t b = b0; b < n_blocks; b += blk_step) {
                    const uint32_t idx8 = b * 4u + sub;
                    acc = fmaf(__half2float(__ldg(&r_sc[b])),
                               qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
                }
            } else {
                // x too large for SMEM: coherent global loads (PDL rule, see common.cuh).
#pragma unroll 4
                for (uint32_t b = b0; b < n_blocks; b += blk_step) {
                    const uint32_t idx8 = b * 4u + sub;
                    acc = fmaf(__half2float(__ldg(&r_sc[b])),
                               qwen4_px_dot8(__ldg(&r_qs[idx8]), loopy_ld_act(&gx4[idx8 * xm]),
                                             loopy_ld_act(&gx4[idx8 * xm + xo])), acc);
                }
            }
        } else if (use_smem) {
            uint32_t b0 = blk_lane;
            if (pf_row) {
#pragma unroll
                for (uint32_t i = 0; i < NP; ++i) {
                    const uint32_t b = blk_lane + i * blk_step;
                    if (b < n_blocks) {
                        acc += qwen4_dot_q8_x8_h2_u4(pq[i], pd[i], sm_u4[b * 4u + sub]);
                    }
                }
                b0 = blk_lane + NP * blk_step;
            }
#pragma unroll 4
            for (uint32_t b = b0; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
            }
        } else {
            for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
                acc = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), loopy_ld_act(&gx4[idx8 * 2u]))
                            + dot_s8x4_f4(static_cast<int32_t>(q.y), loopy_ld_act(&gx4[idx8 * 2u + 1u])), acc);
            }
        }
        acc = qwen4_warp_reduce_sum_width(acc, LANE_W);
        if (group_lane == 0u) {
            out[r] = acc;
        }
    }
}

// Fused 1-token HC gate tail: qwen4_hc_silu_scale_split + hc_*_up Q8_0 GEMV + qwen4_hc_gate_collapse.
// CTA handles output columns col = blockIdx.x, blockIdx.x + gridDim.x, ... across all hc streams:
// warp s owns up-proj row s * d + col (blockDim = 32 * hc, grid = min(d, 3 * n_sm) = 510 CTAs ->
// 1 single wave on 170 SMs!). Stages x once and prefetches column blockIdx.x's full 256-col row
// before LOOPY_PDL_ENTRY(). Bit-identical to the three-kernel sequence.
template <bool PF, bool PX>
__global__ void qwen4_hc_up_collapse_q8_0_1tok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    const float* __restrict__ lo_inject, // [hc_lr (+ hc)]
    float* __restrict__ inject_out,      // [hc] or nullptr
    const float* __restrict__ xn,        // [hc, d]
    float* __restrict__ cur_out          // [d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[16];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t n_blocks = hc_lr / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t col0 = blockIdx.x;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);

    constexpr uint32_t NP = 1u;
    uint2 pq;
    __half pd = __float2half(0.0f);
    if (PF && col0 < d && s < hc) {
        const size_t row_blk0 = static_cast<size_t>(s * d + col0) * n_blocks;
        const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
        const __half* r_sc0 = w_scales + row_blk0;
        if (blk_lane < n_blocks) {
            pq = __ldg(&r_qs0[blk_lane * 4u + sub]);
            pd = __ldg(&r_sc0[blk_lane]);
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float4* lo4 = reinterpret_cast<const float4*>(lo_inject);
    for (uint32_t j = threadIdx.x; j < (hc_lr >> 2); j += blockDim.x) {
        const float4 v = loopy_ld_act(&lo4[j]);
        if (PX) {
            s_xf[(j & 1u) * (hc_lr >> 3) + (j >> 1)] = make_float4(
                qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
                qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        } else {
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
            b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
            s_x[j] = make_uint2(a.u32, b.u32);
        }
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < hc) {
        inject_out[threadIdx.x] = loopy_ld_act(&lo_inject[hc_lr + threadIdx.x]) * inv_hc;
    }
    __syncthreads();

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(s_x);
    for (uint32_t col = col0; col < d; col += gridDim.x) {
        const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc = 0.0f;
        uint32_t b0 = blk_lane;
        const bool pf_this = PF && (col == col0);
        if (PX) {
            if (pf_this && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
                acc = fmaf(__half2float(pd), qwen4_px_dot8(pq, s_xf[idx8], s_xf[(hc_lr >> 3) + idx8]), acc);
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc = fmaf(__half2float(__ldg(&r_sc[b])),
                           qwen4_px_dot8(__ldg(&r_qs[idx8]), s_xf[idx8], s_xf[(hc_lr >> 3) + idx8]), acc);
            }
        } else {
            if (pf_this && blk_lane < n_blocks) {
                acc += qwen4_dot_q8_x8_h2_u4(pq, pd, sm_u4[blk_lane * 4u + sub]);
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
            }
        }
        acc = qwen4_warp_reduce_sum_width(acc, 32u);
        if (lane == 0u) s_gate[s] = acc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float a = 0.0f;
            for (uint32_t ss = 0u; ss < hc; ++ss) {
                a = fmaf(loopy_ld_act(&xn[static_cast<size_t>(ss) * d + col]), qwen4_sigmoid_f32(s_gate[ss]), a);
            }
            cur_out[col] = a * inv_hc;
        }
        if (col + gridDim.x < d) __syncthreads();
    }
    (void)NP;
}

// Multi-token (2..16) fused qwen4_hc_silu_scale_split + Q8_0 hc up GEMM + qwen4_hc_gate_collapse.
// One CTA owns 1 column per wave across grid = min(d, 3 * n_sm) = 510 CTAs (128 threads/CTA),
// prefetching column col0's row before LOOPY_PDL_ENTRY() and eliminating Wave-2 tail stalls.
template <uint32_t T, bool PX, bool PF = true>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_q8_0_ntok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject, // [n_tok, lo_stride]
    uint32_t n_tok,
    float* __restrict__ inject_out,      // [n_tok, hc] or nullptr
    const float* __restrict__ xn,        // [n_tok, hc, d]
    float* __restrict__ cur_out          // [n_tok, d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[16][T];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t n_blocks = hc_lr / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t col0 = blockIdx.x;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);

    uint2 pq;
    __half pd = __float2half(0.0f);
    if constexpr (PF) {
        if (col0 < d && s < hc) {
            const size_t row_blk0 = static_cast<size_t>(s * d + col0) * n_blocks;
            const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
            const __half* r_sc0 = w_scales + row_blk0;
            if (blk_lane < n_blocks) {
                pq = __ldg(&r_qs0[blk_lane * 4u + sub]);
                pd = __ldg(&r_sc0[blk_lane]);
            }
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t n8 = hc_lr >> 3;
    const uint32_t total4 = n_tok * n4;
    for (uint32_t idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        if (PX) {
            s_xf[static_cast<size_t>(t) * n4 + (j & 1u) * n8 + (j >> 1)] = make_float4(
                qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
                qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        } else {
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
            b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
            s_x[static_cast<size_t>(t) * n4 + j] = make_uint2(a.u32, b.u32);
        }
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(s_x);
    const uint32_t n16 = n4 >> 1;
    for (uint32_t col = col0; col < d; col += gridDim.x) {
        const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc[T];
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

        uint32_t b0 = blk_lane;
        const bool pf_this = PF && (col == col0);
        if (PX) {
            if (pf_this && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
                float w[8];
                qwen4_px_w8(pq, w);
                const float dsc = __half2float(pd);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_xf[static_cast<size_t>(t) * n4 + idx8];
                        const float4 xf1 = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                        acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                    }
                }
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                float w[8];
                qwen4_px_w8(__ldg(&r_qs[idx8]), w);
                const float dsc = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_xf[static_cast<size_t>(t) * n4 + idx8];
                        const float4 xf1 = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                        acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                    }
                }
            }
        } else {
            if (pf_this && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        acc[t] += qwen4_dot_q8_x8_h2_u4(pq, pd, sm_u4[static_cast<size_t>(t) * n16 + idx8]);
                    }
                }
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const __half d_h = __ldg(&r_sc[b]);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        acc[t] += qwen4_dot_q8_x8_h2_u4(q, d_h, sm_u4[static_cast<size_t>(t) * n16 + idx8]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                const float v = qwen4_warp_reduce_sum_width(acc[t], 32u);
                if (lane == 0u) s_gate[s][t] = v;
            }
        }
        __syncthreads();
        if (threadIdx.x < n_tok) {
            const uint32_t t = threadIdx.x;
            float a = 0.0f;
            for (uint32_t ss = 0u; ss < hc; ++ss) {
                a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * hc + ss) * d + col]),
                         qwen4_sigmoid_f32(s_gate[ss][t]), a);
            }
            cur_out[static_cast<size_t>(t) * d + col] = a * inv_hc;
        }
        if (col + gridDim.x < d) __syncthreads();
    }
}

// Returns -1 when the shape is unsupported (caller runs the unfused path), else the CUDA error code.
extern "C" int loopy_cuda_qwen4_hc_up_collapse_q8_0(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint64_t lo_inject, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (hc == 0u || hc > 16u || (d & 1u) != 0u || hc_lr == 0u || (hc_lr % 32u) != 0u || hc_lr > 4096u) {
        return -1;
    }
    const bool px = (qwen4_px_flags() & 1) != 0;
    if (qwen4_q8_0_gemv1_route(hc * d, hc_lr, px ? 1 : 0) != QWEN4_Q8_GEMV1_LANE32_SMEM) {
        return -1;
    }
    const bool pf = qwen4_gemv_pf_enabled();
    const size_t smem = static_cast<size_t>(hc_lr) * (px ? sizeof(float) : sizeof(__half));
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32(d, n_sm * 3u);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    auto kern = px ? (pf ? qwen4_hc_up_collapse_q8_0_1tok_kernel<true, true> : qwen4_hc_up_collapse_q8_0_1tok_kernel<false, true>)
                   : (pf ? qwen4_hc_up_collapse_q8_0_1tok_kernel<true, false> : qwen4_hc_up_collapse_q8_0_1tok_kernel<false, false>);
    loopy_launch_pdl(kern, grid, 32u * hc, smem, st,
        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr,
        reinterpret_cast<const float*>(lo_inject), reinterpret_cast<float*>(inject_out),
        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_q8_0_ntok(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t lo_stride, uint64_t lo_inject, uint32_t n_tok, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (n_tok < 2u || n_tok > 16u || hc == 0u || hc > 4u || (d & 1u) != 0u
        || hc_lr == 0u || (hc_lr % 32u) != 0u || (lo_stride & 3u) != 0u) {
        return -1;
    }
    const bool px = (qwen4_px_flags() & 1) != 0;
    if (qwen4_q8_0_gemv1_route(hc * d, hc_lr, px ? 1 : 0) != QWEN4_Q8_GEMV1_LANE32_SMEM) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(n_tok) * hc_lr * (px ? sizeof(float) : sizeof(__half));
    if (smem + 2048u > 48u * 1024u) {
        return -1;
    }
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32(d, n_sm * 3u);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<2u, true, true> : qwen4_hc_up_collapse_q8_0_ntok_kernel<2u, false, true>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<4u, true, true> : qwen4_hc_up_collapse_q8_0_ntok_kernel<4u, false, true>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 8u) {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<8u, true, true> : qwen4_hc_up_collapse_q8_0_ntok_kernel<8u, false, true>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<16u, true, false> : qwen4_hc_up_collapse_q8_0_ntok_kernel<16u, false, false>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    }
    return static_cast<int>(cudaGetLastError());
}

// Single-token fused qwen4_hc_silu_scale_split + Q4_0 hc up GEMV + qwen4_hc_gate_collapse.
// Matches gemv_q4_packed_kernel's linear __half2 SMEM + dot_cuda_q4_block_smem_h2 arithmetic bit for bit.
template <bool PF>
__global__ void qwen4_hc_up_collapse_q4_0_1tok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    const float* __restrict__ lo_inject, // [hc_lr (+ hc)]
    float* __restrict__ inject_out,      // [hc] or nullptr
    const float* __restrict__ xn,        // [hc, d]
    float* __restrict__ cur_out          // [d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s = warp >> 1;
    const uint32_t col = blockIdx.x * 2u + (warp & 1u);
    const uint32_t r = s * d + col;
    const uint32_t n_blocks = hc_lr / 32u;
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint4* r_qs = w_qs + row_blk;
    const __half* r_sc = w_scales + row_blk;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    __half2* s_xh2 = reinterpret_cast<__half2*>(qwen4_smem_f32);

    uint4 pq;
    __half pd = __float2half_rn(0.0f);
    if (PF && lane < n_blocks) {
        pq = __ldg(&r_qs[lane]);
        pd = __ldg(&r_sc[lane]);
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float4* lo4 = reinterpret_cast<const float4*>(lo_inject);
    for (uint32_t j = threadIdx.x; j < (hc_lr >> 2); j += blockDim.x) {
        const float4 v = loopy_ld_act(&lo4[j]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
        b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        s_x[j] = make_uint2(a.u32, b.u32);
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < hc) {
        inject_out[threadIdx.x] = loopy_ld_act(&lo_inject[hc_lr + threadIdx.x]) * inv_hc;
    }
    __syncthreads();

    float acc = 0.0f;
    uint32_t b0 = lane;
    if (PF && lane < n_blocks) {
        acc += dot_cuda_q4_block_smem_h2(pq, pd, s_xh2 + lane * 16u);
        b0 = lane + 32u;
    }
    for (uint32_t b = b0; b < n_blocks; b += 32u) {
        acc += dot_cuda_q4_block_smem_h2(__ldg(&r_qs[b]), __ldg(&r_sc[b]), s_xh2 + b * 16u);
    }
    acc = qwen4_warp_reduce_sum_width(acc, 32u);
    if (lane == 0u) s_gate[warp] = acc;
    __syncthreads();
    if (threadIdx.x < 2u) {
        const uint32_t c = blockIdx.x * 2u + threadIdx.x;
        float a = 0.0f;
        for (uint32_t ss = 0u; ss < hc; ++ss) {
            a = fmaf(loopy_ld_act(&xn[static_cast<size_t>(ss) * d + c]), qwen4_sigmoid_f32(s_gate[ss * 2u + threadIdx.x]), a);
        }
        cur_out[c] = a * inv_hc;
    }
}

// Multi-token (2..8) fused qwen4_hc_silu_scale_split + Q4_0 hc up GEMM + qwen4_hc_gate_collapse.
// Pre-unpacks each Q4_0 block once across all n_tok tokens and reproduces 1-token GEMV arithmetic.
template <uint32_t T>
__global__ void __launch_bounds__(256) qwen4_hc_up_collapse_q4_0_ntok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject, // [n_tok, lo_stride]
    uint32_t n_tok,
    float* __restrict__ inject_out,      // [n_tok, hc] or nullptr
    const float* __restrict__ xn,        // [n_tok, hc, d]
    float* __restrict__ cur_out          // [n_tok, d]
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[32][T];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s = warp >> 1;
    const uint32_t col = blockIdx.x * 2u + (warp & 1u);
    const uint32_t r = s * d + col;
    const uint32_t n_blocks = hc_lr / 32u;
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint4* r_qs = w_qs + row_blk;
    const __half* r_sc = w_scales + row_blk;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    __half2* s_xh2 = reinterpret_cast<__half2*>(qwen4_smem_f32);

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t total4 = n_tok * n4;
    for (uint32_t idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
        b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        s_x[static_cast<size_t>(t) * n4 + j] = make_uint2(a.u32, b.u32);
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        const uint4 q = __ldg(&r_qs[b]);
        const float d_w = __half2float(__ldg(&r_sc[b]));
        __half2 wh[16];
        unpack_cuda_q4_to_h2_16(q, wh);
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                acc[t] += dot_cuda_q4_unpacked_h2_h2(
                    wh, d_w, s_xh2 + (static_cast<size_t>(t) * n_blocks + b) * 16u);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if (t < n_tok) {
            const float v = qwen4_warp_reduce_sum_width(acc[t], 32u);
            if (lane == 0u) s_gate[warp][t] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < 2u * n_tok) {
        const uint32_t t = threadIdx.x >> 1;
        const uint32_t lc = threadIdx.x & 1u;
        const uint32_t c = blockIdx.x * 2u + lc;
        float a = 0.0f;
        for (uint32_t ss = 0u; ss < hc; ++ss) {
            a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * hc + ss) * d + c]),
                     qwen4_sigmoid_f32(s_gate[ss * 2u + lc][t]), a);
        }
        cur_out[static_cast<size_t>(t) * d + c] = a * inv_hc;
    }
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_q4_0(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint64_t lo_inject, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (hc == 0u || hc > 16u || (d & 1u) != 0u || hc_lr == 0u || (hc_lr % 32u) != 0u || hc_lr > 4096u) {
        return -1;
    }
    const bool pf = qwen4_gemv_pf_enabled();
    const size_t smem = static_cast<size_t>(hc_lr) * sizeof(__half);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    auto kern = pf ? qwen4_hc_up_collapse_q4_0_1tok_kernel<true> : qwen4_hc_up_collapse_q4_0_1tok_kernel<false>;
    loopy_launch_pdl(kern, d / 2u, 64u * hc, smem, st,
        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr,
        reinterpret_cast<const float*>(lo_inject), reinterpret_cast<float*>(inject_out),
        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_q4_0_ntok(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t lo_stride, uint64_t lo_inject, uint32_t n_tok, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (n_tok < 2u || n_tok > 8u || hc == 0u || hc > 4u || (d & 1u) != 0u
        || hc_lr == 0u || (hc_lr % 32u) != 0u || (lo_stride & 3u) != 0u) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(n_tok) * hc_lr * sizeof(__half);
    if (smem + 2048u > 48u * 1024u) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_q4_0_ntok_kernel<2u>,
            d / 2u, 64u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_q4_0_ntok_kernel<4u>,
            d / 2u, 64u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else {
        loopy_launch_pdl(qwen4_hc_up_collapse_q4_0_ntok_kernel<8u>,
            d / 2u, 64u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    }
    return static_cast<int>(cudaGetLastError());
}

// Fused BF16 HC gate tail (`output_hc` [hc*d, hc_lr], bit-exact with launch_bf16_gemm vec8<8u> +
// hc_silu_scale_split + hc_gate_collapse). 4 cols * hc streams = 32*hc threads/CTA (128 for hc=4),
// grid = min((d + 3) / 4, 3 * n_sm) = 510 CTAs (1 wave).
template <bool PF>
__global__ void qwen4_hc_up_collapse_bf16_1tok_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    const float* __restrict__ lo_inject,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[16][4];
    const uint32_t group = threadIdx.x >> 3;
    const uint32_t s = group >> 2;
    const uint32_t col_g = group & 3u;
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t cols8 = hc_lr >> 3;
    const uint32_t col_base0 = blockIdx.x * 4u;
    const uint32_t col0 = col_base0 + col_g;

    uint4 pw[2];
    if (PF && col0 < d && s < hc) {
        const uint4* w8_0 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col0) * hc_lr);
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t lj = sub_lane + i * 8u;
            if (lj < cols8) pw[i] = __ldg(&w8_0[lj]);
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float4* lo4 = reinterpret_cast<const float4*>(lo_inject);
    float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t j = threadIdx.x; j < (hc_lr >> 2); j += blockDim.x) {
        const float4 v = loopy_ld_act(&lo4[j]);
        sm4[j] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < hc) {
        inject_out[threadIdx.x] = loopy_ld_act(&lo_inject[hc_lr + threadIdx.x]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = col_base0; col_base < d; col_base += gridDim.x * 4u) {
        const uint32_t col = col_base + col_g;
        if (col < d && s < hc) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col) * hc_lr);
            float acc = 0.0f;
            uint32_t lj0 = sub_lane;
            if (PF && col_base == col_base0) {
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    const uint32_t lj = sub_lane + i * 8u;
                    if (lj < cols8) {
                        acc += qwen4_dot_bf16x8_f4(pw[i], sm4[lj * 2u], sm4[lj * 2u + 1u]);
                    }
                }
                lj0 = sub_lane + 16u;
            }
            for (uint32_t lj = lj0; lj < cols8; lj += 8u) {
                acc += qwen4_dot_bf16x8_f4(__ldg(&w8[lj]), sm4[lj * 2u], sm4[lj * 2u + 1u]);
            }
            acc = qwen4_warp_reduce_sum_width(acc, 8u);
            if (sub_lane == 0u) s_gate[s][col_g] = acc;
        }
        __syncthreads();
        if (threadIdx.x < 4u) {
            const uint32_t c = col_base + threadIdx.x;
            if (c < d) {
                float a = 0.0f;
                for (uint32_t ss = 0u; ss < hc; ++ss) {
                    a = fmaf(loopy_ld_act(&xn[static_cast<size_t>(ss) * d + c]), qwen4_sigmoid_f32(s_gate[ss][threadIdx.x]), a);
                }
                cur_out[c] = a * inv_hc;
            }
        }
        if (col_base + gridDim.x * 4u < d) __syncthreads();
    }
}

template <uint32_t T>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_bf16_ntok_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject,
    uint32_t n_tok,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][4][T];
    const uint32_t group = threadIdx.x >> 3;
    const uint32_t s = group >> 2;
    const uint32_t col_g = group & 3u;
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t cols8 = hc_lr >> 3;
    const uint32_t col_base0 = blockIdx.x * 4u;
    const uint32_t col0 = col_base0 + col_g;

    uint4 pw[2];
    if (col0 < d && s < hc) {
        const uint4* w8_0 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col0) * hc_lr);
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t lj = sub_lane + i * 8u;
            if (lj < cols8) pw[i] = __ldg(&w8_0[lj]);
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t total4 = n_tok * n4;
    float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        sm4[static_cast<size_t>(t) * n4 + j] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = col_base0; col_base < d; col_base += gridDim.x * 4u) {
        const uint32_t col = col_base + col_g;
        if (col < d && s < hc) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col) * hc_lr);
            float acc[T];
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;
            uint32_t lj0 = sub_lane;
            if (col_base == col_base0) {
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    const uint32_t lj = sub_lane + i * 8u;
                    if (lj < cols8) {
#pragma unroll
                        for (uint32_t t = 0u; t < T; ++t) {
                            if (t < n_tok) {
                                const size_t xb = static_cast<size_t>(t) * n4 + lj * 2u;
                                acc[t] += qwen4_dot_bf16x8_f4(pw[i], sm4[xb], sm4[xb + 1u]);
                            }
                        }
                    }
                }
                lj0 = sub_lane + 16u;
            }
            for (uint32_t lj = lj0; lj < cols8; lj += 8u) {
                const uint4 wv = __ldg(&w8[lj]);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const size_t xb = static_cast<size_t>(t) * n4 + lj * 2u;
                        acc[t] += qwen4_dot_bf16x8_f4(wv, sm4[xb], sm4[xb + 1u]);
                    }
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float v = qwen4_warp_reduce_sum_width(acc[t], 8u);
                    if (sub_lane == 0u) s_gate[s][col_g][t] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 4u * n_tok) {
            const uint32_t t = threadIdx.x >> 2;
            const uint32_t lc = threadIdx.x & 3u;
            const uint32_t c = col_base + lc;
            if (c < d) {
                float a = 0.0f;
                for (uint32_t ss = 0u; ss < hc; ++ss) {
                    a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * hc + ss) * d + c]),
                             qwen4_sigmoid_f32(s_gate[ss][lc][t]), a);
                }
                cur_out[static_cast<size_t>(t) * d + c] = a * inv_hc;
            }
        }
        if (col_base + gridDim.x * 4u < d) __syncthreads();
    }
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_bf16(
    uint64_t stream, uint64_t w_bf16, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint64_t lo_inject, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (hc == 0u || hc > 16u || (d & 3u) != 0u || hc_lr == 0u || (hc_lr & 7u) != 0u || hc_lr > 256u) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(hc_lr) * sizeof(float);
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32((d + 3u) / 4u, n_sm * 3u);
    const bool pf = qwen4_gemv_pf_enabled();
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    loopy_launch_pdl(pf ? qwen4_hc_up_collapse_bf16_1tok_kernel<true> : qwen4_hc_up_collapse_bf16_1tok_kernel<false>,
        grid, 32u * hc, smem, st,
        reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr,
        reinterpret_cast<const float*>(lo_inject), reinterpret_cast<float*>(inject_out),
        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_bf16_ntok(
    uint64_t stream, uint64_t w_bf16, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t lo_stride, uint64_t lo_inject, uint32_t n_tok, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (n_tok < 2u || n_tok > 16u || hc == 0u || hc > 4u || (d & 3u) != 0u
        || hc_lr == 0u || (hc_lr & 7u) != 0u || hc_lr > 256u || (lo_stride & 3u) != 0u) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(n_tok) * hc_lr * sizeof(float);
    if (smem + 2048u > 48u * 1024u) {
        return -1;
    }
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32((d + 3u) / 4u, n_sm * 3u);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<2u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<4u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 8u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<8u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<16u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    }
    return static_cast<int>(cudaGetLastError());
}
// (LOOPY_QWEN4_EXACT_ROWS) take every shape they support; these per-tile kernels run the rest,
// windows below LOOPY_QWEN4_EXACT_ROWS_MIN_TOK, and everything when the rows kernels are off.
// Each output is computed with exactly the per-thread arithmetic of the 1-token GEMV that
// decode uses (same lane-to-block mapping, same f16 x rounding, same dot helper, same
// reduction tree), so a verify window reproduces Off decode logits bit for bit. Weights are
// read once per TC-token tile; x is staged as f16 in SMEM when it fits, otherwise converted
// inline (both give the same halves).
#define QWEN4_NTOK_EXACT_SMEM_HALFS 24576u

static thread_local int g_qwen4_ntok_exact = 1;

extern "C" int loopy_cuda_qwen4_set_ntok_exact(int on) {
    const int prev = g_qwen4_ntok_exact;
    g_qwen4_ntok_exact = on ? 1 : 0;
    return prev;
}

template <uint32_t TC, bool UNR>
__global__ void qwen4_gemm_q8_0_ntok_exact_small_m_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out,
    int px
) {
    __shared__ float s_red[8][TC];
    LOOPY_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    const uint32_t t_base = blockIdx.y * TC;
    if (r >= n_rows || t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
    const __half* r_sc = w_scales + row_blk;
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(t_base) * c4;

    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    // Unrolling keeps more weight loads in flight; each acc[t] still sums blocks in the same
    // order, so outputs stay bit-identical to the 1-token kernel.
    auto body = [&](uint32_t b) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 q = __ldg(&r_qs[idx8]);
        const __half d_h = __ldg(&r_sc[b]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < tc) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                if (px) {
                    acc[t] = fmaf(__half2float(d_h), qwen4_px_dot8(q, xf0, xf1), acc[t]);
                    continue;
                }
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                acc[t] += qwen4_dot_q8_x8_h2_u4(q, d_h, make_uint4(h0.u32, h1.u32, h2.u32, h3.u32));
            }
        }
    };
    if constexpr (UNR) {
#pragma unroll 4
        for (uint32_t b = blk_tid; b < n_blocks; b += 64u) body(b);
    } else {
        for (uint32_t b = blk_tid; b < n_blocks; b += 64u) body(b);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0u) s_red[warp][t] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        for (uint32_t t = 0; t < tc; ++t) {
            float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) out[static_cast<size_t>(t_base + t) * n_rows + r] = total;
        }
    }
}

template <uint32_t LANE_W, uint32_t TC, bool UNR>
__global__ void qwen4_gemm_q8_0_ntok_exact_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    int stage_x,
    float* __restrict__ out,
    int px
) {
    extern __shared__ float qwen4_smem_f32[];
    LOOPY_PDL_ENTRY();
    const uint32_t t_base = blockIdx.y * TC;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t c4 = n_cols >> 2;
    const bool use_h = (n_cols <= QWEN4_SMEM_MAX_HALFS);
    const float4* gx4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(t_base) * c4;
    if (stage_x) {
        for (uint32_t t = 0; t < tc; ++t) {
            if (px) {
                qwen4_load_f32_smem_cta(
                    x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                    qwen4_smem_f32 + static_cast<size_t>(t) * n_cols);
            } else {
                qwen4_load_f32_to_h2_smem_cta(
                    x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                    reinterpret_cast<uint2*>(qwen4_smem_f32) + static_cast<size_t>(t) * c4);
            }
        }
        __syncthreads();
    }

    const uint32_t rows_per_cta = blockDim.x / LANE_W;
    const uint32_t local_row = threadIdx.x / LANE_W;
    const uint32_t group_lane = threadIdx.x & (LANE_W - 1u);
    const uint32_t blk_lane = group_lane >> 2;
    const uint32_t sub = group_lane & 3u;
    const uint32_t blk_step = LANE_W >> 2;
    const uint32_t r = blockIdx.x * rows_per_cta + local_row;

    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    if (r < n_rows) {
        const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        if (px) {
            const float4* xs4 = stage_x ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
            auto body = [&](uint32_t b) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        const float4* xt = xs4 + static_cast<size_t>(t) * c4;
                        if (stage_x) {
                            acc[t] = fmaf(d, qwen4_px_dot8(q, xt[idx8 * 2u], xt[idx8 * 2u + 1u]), acc[t]);
                        } else {
                            acc[t] = fmaf(d, qwen4_px_dot8(q, loopy_ld_act(&xt[idx8 * 2u]),
                                                           loopy_ld_act(&xt[idx8 * 2u + 1u])), acc[t]);
                        }
                    }
                }
            };
            if constexpr (UNR) {
#pragma unroll 4
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            } else {
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            }
        } else if (use_h) {
            auto body = [&](uint32_t b) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const __half d_h = __ldg(&r_sc[b]);
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        uint4 xv;
                        if (stage_x) {
                            xv = sm_u4[static_cast<size_t>(t) * (n_cols >> 3) + idx8];
                        } else {
                            const float4 xf0 = loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                            const float4 xf1 = loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                            Half2U32 h0, h1, h2, h3;
                            h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                            h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                            h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                            h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                            xv = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
                        }
                        acc[t] += qwen4_dot_q8_x8_h2_u4(q, d_h, xv);
                    }
                }
            };
            if constexpr (UNR) {
#pragma unroll 4
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            } else {
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            }
        } else {
            for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        acc[t] = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u]))
                                    + dot_s8x4_f4(static_cast<int32_t>(q.y), loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u])), acc[t]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        const float v = qwen4_warp_reduce_sum_width(acc[t], LANE_W);
        if (group_lane == 0u && r < n_rows && t < tc) {
            out[static_cast<size_t>(t_base + t) * n_rows + r] = v;
        }
    }
}

// `LOOPY_QWEN4_NTOK_UNROLL=0` selects the non-unrolled verify kernels (A/B control).
static bool qwen4_ntok_unroll_enabled() {
    static const bool on = [] {
        const char* v = getenv("LOOPY_QWEN4_NTOK_UNROLL");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

template <uint32_t TC, bool UNR>
static void qwen4_launch_q8_0_ntok_exact_tc_u(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t t_tiles = (n_tok + TC - 1u) / TC;
    const int px = (qwen4_px_flags() & 1) ? 1 : 0;
    if (n_rows <= 512u && n_blocks >= 32u) {
        dim3 grid(n_rows, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_small_m_kernel<TC, UNR>, grid, 256, 0, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, out, px);
        return;
    }
    const bool use_h = n_cols <= QWEN4_SMEM_MAX_HALFS;
    const int stage = px
        ? ((TC * n_cols <= QWEN4_NTOK_EXACT_SMEM_HALFS / 2u) ? 1 : 0)
        : ((use_h && TC * n_cols <= QWEN4_NTOK_EXACT_SMEM_HALFS) ? 1 : 0);
    const size_t smem = stage ? static_cast<size_t>(TC) * n_cols * (px ? sizeof(float) : sizeof(__half)) : 0u;
    if (n_blocks < 4u) {
        const uint32_t threads = 128u, rpc = threads / 4u;
        dim3 grid((n_rows + rpc - 1u) / rpc, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_kernel<4u, TC, UNR>, grid, threads, smem, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, stage, out, px);
    } else if (n_blocks < 8u) {
        const uint32_t threads = 128u, rpc = threads / 16u;
        dim3 grid((n_rows + rpc - 1u) / rpc, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_kernel<16u, TC, UNR>, grid, threads, smem, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, stage, out, px);
    } else {
        const uint32_t threads = (n_rows <= 4096u) ? 128u : 256u;
        const uint32_t rpc = threads / 32u;
        dim3 grid((n_rows + rpc - 1u) / rpc, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_kernel<32u, TC, UNR>, grid, threads, smem, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, stage, out, px);
    }
}

template <uint32_t TC>
static void qwen4_launch_q8_0_ntok_exact_tc(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    if (TC <= 4u && qwen4_ntok_unroll_enabled()) {
        qwen4_launch_q8_0_ntok_exact_tc_u<TC, true>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        qwen4_launch_q8_0_ntok_exact_tc_u<TC, false>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

// Row-blocked bit-exact Q8_0 GEMM for n_tok = 2..16 (LOOPY_QWEN4_EXACT_ROWS, default on).
// Same per-output arithmetic as qwen4_gemv_q8_0_1tok_kernel<32> (smem path): lane l of the
// row's warp accumulates blocks b = l/4 (mod 8) of sub-chunk l%4 in ascending order with
// qwen4_dot_h2x4_u4 on f16(x), then the 32 lanes are summed by the xor butterfly. A warp now
// owns R rows, so each x chunk is loaded and rounded to f16 once for R rows and every
// weight byte is read once for all T tokens; the transposed reduction keeps the butterfly
// order per output.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(128) qwen4_gemm_q8_0_ntok_exact_rows_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t r0 = warp_g * R;
    if (r0 >= n_rows) return;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

#pragma unroll 2
    for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        Half2U32 w[R][4];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            const __half2 d2 = __half2half2(d_h);
            const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
            const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
            w[rr][0].u32 = a.x;
            w[rr][1].u32 = a.y;
            w[rr][2].u32 = c.x;
            w[rr][3].u32 = c.y;
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                const uint4 xv = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
            const uint32_t o = off + i;
            const uint32_t rr = o / T;
            const uint32_t t = o % T;
            const uint32_t r = r0 + rr;
            if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
        }
    }
}

// Same arithmetic as qwen4_gemm_q8_0_ntok_exact_rows_kernel, but the CTA stages f16(x) for a
// K chunk of all tokens in SMEM once and every warp reads it from there. The chunk is a
// multiple of 8 blocks, so each lane still visits its blocks b = l/4 (mod 8) in ascending order.
// Without staging every warp pulled the whole f32 x through L1/L2 (x is T times wider than a
// weight row), which made x traffic many times the weight traffic.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t KC = 16384u / T;   // chunk columns: T * KC halves = 32 KB
    constexpr uint32_t KC8 = KC / 8u;     // uint4 (8 halves) per token row of the chunk
    __shared__ uint4 s_x[T * KC8];
    LOOPY_PDL_ENTRY();
    {
        // blockIdx.y picks a group of T tokens (grid.y = 1 unless the launcher splits tokens).
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T ? n_tok : T;

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

    for (uint32_t k0 = 0; k0 < n_cols; k0 += KC) {
        const uint32_t kc = (n_cols - k0) < KC ? (n_cols - k0) : KC;
        const uint32_t kc8 = kc >> 3;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < tc * kc8; i += blockDim.x) {
            const uint32_t t = i / kc8;
            const uint32_t c8 = i - t * kc8;
            const size_t g = static_cast<size_t>(t) * c4 + ((k0 >> 2) + c8 * 2u);
            const float4 xf0 = loopy_ld_act(&x4[g]);
            const float4 xf1 = loopy_ld_act(&x4[g + 1u]);
            Half2U32 h0, h1, h2, h3;
            h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
            h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
            h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
            h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
            s_x[t * KC8 + c8] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
        }
        __syncthreads();
        if (r0 < n_rows) {
            const uint32_t nb = kc >> 5;
            const uint32_t b0 = k0 >> 5;
#pragma unroll 2
            for (uint32_t bl = blk_lane; bl < nb; bl += 8u) {
                const uint32_t b = b0 + bl;
                const uint32_t idx8 = b * 4u + sub;
                Half2U32 w[R][4];
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    uint2 q = make_uint2(0u, 0u);
                    __half d_h = __float2half(0.0f);
                    if (r < n_rows) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        q = __ldg(&wq[row_blk * 4u + idx8]);
                        d_h = __ldg(&w_scales[row_blk + b]);
                    }
                    const __half2 d2 = __half2half2(d_h);
                    const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
                    const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
                    w[rr][0].u32 = a.x;
                    w[rr][1].u32 = a.y;
                    w[rr][2].u32 = c.x;
                    w[rr][3].u32 = c.y;
                }
                const uint32_t sx = bl * 4u + sub;
#pragma unroll
                for (uint32_t t = 0; t < T; ++t) {
                    if (t < n_tok) {
                        const uint4 xv = s_x[t * KC8 + sx];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            acc[rr * T + t] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                        }
                    }
                }
            }
        }
    }
    if (r0 >= n_rows) return;

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
            const uint32_t o = off + i;
            const uint32_t rr = o / T;
            const uint32_t t = o % T;
            const uint32_t r = r0 + rr;
            if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
        }
    }
}

// Row-blocked bit-exact twin of qwen4_gemv_q8_0_1tok_small_m_kernel (n_rows <= 512, K >= 1024):
// 256 threads per CTA, thread tid accumulates blocks b = tid/4 (mod 64) of sub-chunk tid%4,
// then block_reduce_sum order (warp butterfly, then warp 0 butterfly over the 8 warp sums with
// zero padding). The CTA owns R rows, so every x chunk is read and rounded once for R rows.
// blockIdx.y picks a group of T tokens, so a wide batch can be split over more CTAs: each CTA
// then streams only T rows of x, which is what limits this kernel (x is K floats per token).
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_small_m_rows_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    __shared__ float s_red[8][N];
    LOOPY_PDL_ENTRY();
    const uint32_t r0 = blockIdx.x * R;
    if (r0 >= n_rows) return;
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

    for (uint32_t b = blk_tid; b < n_blocks; b += 64u) {
        const uint32_t idx8 = b * 4u + sub;
        Half2U32 w[R][4];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            const __half2 d2 = __half2half2(d_h);
            const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
            const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
            w[rr][0].u32 = a.x;
            w[rr][1].u32 = a.y;
            w[rr][2].u32 = c.x;
            w[rr][3].u32 = c.y;
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                const uint4 xv = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) s_red[warp][off + i] = acc[i];
    }
    __syncthreads();
    if (warp == 0u) {
        const uint32_t n_warps = blockDim.x >> 5;
        float v[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) v[i] = (lane < n_warps) ? s_red[lane][i] : 0.0f;
        qwen4_warp_xpose_reduce<N>(v, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T;
                const uint32_t t = o % T;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = v[i];
            }
        }
    }
}

// PX twins of the three row-blocked kernels above (LOOPY_QWEN4_PX bit 1). Same lane-to-block
// map, same token tiles and the same transposed reductions, but each per-lane term is
// fmaf(d, qwen4_px_dot8_w(w, x), acc) on f32 x, exactly as in the 1-token PX GEMVs. The R rows'
// weights are converted to exact floats once per block and reused for all T tokens.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(128) qwen4_gemm_q8_0_ntok_exact_rows_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t r0 = warp_g * R;
    if (r0 >= n_rows) return;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

#pragma unroll 2
    for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        float w[R][8];
        float dsc[R];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            qwen4_px_w8(q, w[rr]);
            dsc[rr] = __half2float(d_h);
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
            const uint32_t o = off + i;
            const uint32_t rr = o / T;
            const uint32_t t = o % T;
            const uint32_t r = r0 + rr;
            if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
        }
    }
}

// PX twin of qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel. The CTA stages f32 x for a K chunk of
// all tokens in SMEM (up to KC_MAX = 12288 / T columns = 48 KB), each 8-float group split
// in halves so the lanes of a warp read consecutive float4s.
template <uint32_t R, uint32_t T, uint32_t KC_MAX = 12288u / T, uint32_t NPF = 0u>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t KC = KC_MAX;
    constexpr uint32_t KC8 = KC / 8u;
    static_assert(KC % 256u == 0u, "chunk must be a multiple of 8 Q8_0 blocks");
    __shared__ float4 s_x[T * KC8 * 2u];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t base_r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t r_stride = gridDim.x * warps * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (base_r0 < n_rows) {
            const uint32_t nb0 = ((n_cols < KC) ? n_cols : KC) >> 5;
#pragma unroll
            for (uint32_t i = 0; i < NPF; ++i) {
                const uint32_t bl = blk_lane + i * 8u;
                if (bl < nb0) {
                    const uint32_t idx8 = bl * 4u + sub;
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        const uint32_t r = base_r0 + rr;
                        if (r < n_rows) {
                            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                            pq[rr][i] = __ldg(&wq[row_blk * 4u + idx8]);
                            pd[rr][i] = __ldg(&w_scales[row_blk + bl]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T ? n_tok : T;

    if (n_cols <= KC) {
        const uint32_t kc8 = n_cols >> 3;
        for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += blockDim.x) {
            const uint32_t t = i / (kc8 * 2u);
            const uint32_t j = i - t * (kc8 * 2u);
            s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j]);
        }
        __syncthreads();

        for (uint32_t r0 = base_r0; r0 < n_rows; r0 += r_stride) {
            float acc[N];
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
            uint32_t bl0 = blk_lane;
            if constexpr (NPF > 0u) {
                if (r0 == base_r0) {
#pragma unroll
                    for (uint32_t i = 0; i < NPF; ++i) {
                        const uint32_t bl = blk_lane + i * 8u;
                        if (bl < n_blocks) {
                            float w[R][8];
                            float dsc[R];
#pragma unroll
                            for (uint32_t rr = 0; rr < R; ++rr) {
                                const uint32_t r = r0 + rr;
                                if (r < n_rows) {
                                    qwen4_px_w8(pq[rr][i], w[rr]);
                                    dsc[rr] = __half2float(pd[rr][i]);
                                } else {
#pragma unroll
                                    for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                                    dsc[rr] = 0.0f;
                                }
                            }
                            const uint32_t sx = bl * 4u + sub;
#pragma unroll
                            for (uint32_t t = 0; t < T; ++t) {
                                if (t < n_tok) {
                                    const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                                    const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                                    for (uint32_t rr = 0; rr < R; ++rr) {
                                        acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                                    }
                                }
                            }
                        }
                    }
                    bl0 = blk_lane + NPF * 8u;
                }
            }
#pragma unroll 2
            for (uint32_t bl = bl0; bl < n_blocks; bl += 8u) {
                const uint32_t idx8 = bl * 4u + sub;
                float w[R][8];
                float dsc[R];
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    uint2 q = make_uint2(0u, 0u);
                    __half d_h = __float2half(0.0f);
                    if (r < n_rows) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        q = __ldg(&wq[row_blk * 4u + idx8]);
                        d_h = __ldg(&w_scales[row_blk + bl]);
                    }
                    qwen4_px_w8(q, w[rr]);
                    dsc[rr] = __half2float(d_h);
                }
                const uint32_t sx = bl * 4u + sub;
#pragma unroll
                for (uint32_t t = 0; t < T; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                        const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                        }
                    }
                }
            }
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
        return;
    }

    const uint32_t cta_base = blockIdx.x * warps * R;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t pass_base = cta_base; pass_base < n_rows; pass_base += r_stride) {
        const uint32_t r0 = pass_base + warp * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

        for (uint32_t k0 = 0; k0 < n_cols; k0 += KC) {
            const uint32_t kc = (n_cols - k0) < KC ? (n_cols - k0) : KC;
            const uint32_t kc8 = kc >> 3;
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += blockDim.x) {
                const uint32_t t = i / (kc8 * 2u);
                const uint32_t j = i - t * (kc8 * 2u);
                s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                    loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (k0 >> 2) + j]);
            }
            __syncthreads();
            if (r0 < n_rows) {
                const uint32_t nb = kc >> 5;
                const uint32_t b0 = k0 >> 5;
                uint32_t bl0 = blk_lane;
                if constexpr (NPF > 0u) {
                    if (pass_base == cta_base && k0 == 0u) {
#pragma unroll
                        for (uint32_t i = 0; i < NPF; ++i) {
                            const uint32_t bl = blk_lane + i * 8u;
                            if (bl < nb) {
                                float w[R][8];
                                float dsc[R];
#pragma unroll
                                for (uint32_t rr = 0; rr < R; ++rr) {
                                    const uint32_t r = r0 + rr;
                                    if (r < n_rows) {
                                        qwen4_px_w8(pq[rr][i], w[rr]);
                                        dsc[rr] = __half2float(pd[rr][i]);
                                    } else {
#pragma unroll
                                        for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                                        dsc[rr] = 0.0f;
                                    }
                                }
                                const uint32_t sx = bl * 4u + sub;
#pragma unroll
                                for (uint32_t t = 0; t < T; ++t) {
                                    if (t < n_tok) {
                                        const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                                        const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                                        for (uint32_t rr = 0; rr < R; ++rr) {
                                            acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                                        }
                                    }
                                }
                            }
                        }
                        bl0 = blk_lane + NPF * 8u;
                    }
                }
#pragma unroll 2
                for (uint32_t bl = bl0; bl < nb; bl += 8u) {
                    const uint32_t b = b0 + bl;
                    const uint32_t idx8 = b * 4u + sub;
                    float w[R][8];
                    float dsc[R];
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        const uint32_t r = r0 + rr;
                        uint2 q = make_uint2(0u, 0u);
                        __half d_h = __float2half(0.0f);
                        if (r < n_rows) {
                            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                            q = __ldg(&wq[row_blk * 4u + idx8]);
                            d_h = __ldg(&w_scales[row_blk + b]);
                        }
                        qwen4_px_w8(q, w[rr]);
                        dsc[rr] = __half2float(d_h);
                    }
                    const uint32_t sx = bl * 4u + sub;
#pragma unroll
                    for (uint32_t t = 0; t < T; ++t) {
                        if (t < n_tok) {
                            const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                            const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                            for (uint32_t rr = 0; rr < R; ++rr) {
                                acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                            }
                        }
                    }
                }
            }
        }
        if (r0 < n_rows) {
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
    }
}

// Row-blocked bit-exact twin of qwen4_gemm_q8_0_1tok_small_m_kernel (n_rows <= 512, K >= 1024).
// Stages nothing in dynamic SMEM; only uses s_red[8][R * T] for warp reduction.
template <uint32_t R, uint32_t T, uint32_t NPF = 0u>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    __shared__ float s_red[8][N];
    const uint32_t r0 = blockIdx.x * R;
    if (r0 >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t t0 = blockIdx.y * T;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
#pragma unroll
                for (uint32_t i = 0; i < NPF; ++i) {
                    const uint32_t b = blk_tid + i * 64u;
                    if (b < n_blocks) {
                        pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                        pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    x += static_cast<size_t>(t0) * n_cols;
    out += static_cast<size_t>(t0) * n_rows;
    n_tok -= t0;
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

    uint32_t b0 = blk_tid;
    if constexpr (NPF > 0u) {
#pragma unroll
        for (uint32_t i = 0; i < NPF; ++i) {
            const uint32_t b = blk_tid + i * 64u;
            if (b < n_blocks) {
                const uint32_t idx8 = b * 4u + sub;
                float w[R][8];
                float dsc[R];
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    if (r < n_rows) {
                        qwen4_px_w8(pq[rr][i], w[rr]);
                        dsc[rr] = __half2float(pd[rr][i]);
                    } else {
#pragma unroll
                        for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                        dsc[rr] = 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t t = 0; t < T; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                        const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                        }
                    }
                }
            }
        }
        b0 = blk_tid + NPF * 64u;
    }

    for (uint32_t b = b0; b < n_blocks; b += 64u) {
        const uint32_t idx8 = b * 4u + sub;
        float w[R][8];
        float dsc[R];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            qwen4_px_w8(q, w[rr]);
            dsc[rr] = __half2float(d_h);
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) s_red[warp][off + i] = acc[i];
    }
    __syncthreads();
    if (warp == 0u) {
        const uint32_t n_warps = blockDim.x >> 5;
        float v[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) v[i] = (lane < n_warps) ? s_red[lane][i] : 0.0f;
        qwen4_warp_xpose_reduce<N>(v, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T;
                const uint32_t t = o % T;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = v[i];
            }
        }
    }
}

template <uint32_t R, uint32_t T>
static void qwen4_launch_rows_smem_px_kc(
    cudaStream_t stream, bool pdl, uint32_t grid_x, uint32_t threads,
    const uint4* w_qs, const __half* w_scales, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok, float* out
) {
    if constexpr (T <= 2u) {
        constexpr uint32_t NPF = (R == 1u) ? 4u : 2u;
        if (n_cols <= 4096u) {
            loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T, 2048u, NPF>,
                grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        } else {
            loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T, 12288u / T, NPF>,
                grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        }
    }
}

template <uint32_t T>
static void qwen4_launch_q8_0_ntok_exact_rows_t(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    const uint32_t n_blocks = n_cols / 32u;
    const bool px = (qwen4_px_flags() & 1) != 0;
    const bool pdl = qwen4_ntok_pdl_enabled(n_tok);
    if (n_rows <= 512u && n_blocks >= 32u) {
        static const bool tsplit = getenv("LOOPY_QWEN4_EXACT_SMALLM_TSPLIT") == nullptr || getenv("LOOPY_QWEN4_EXACT_SMALLM_TSPLIT")[0] != '0';
        static const int smallm_t2_r = [] {
            const char* e = getenv("LOOPY_QWEN4_SMALLM_T2_R");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
        }();
        static const int smallm_t4_r = [] {
            const char* e = getenv("LOOPY_QWEN4_SMALLM_T4_R");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        }();
        if constexpr (T <= 2u) {
            if (px && smallm_t2_r > 0 && smallm_t2_r < 8) {
                if (smallm_t2_r == 1) {
                    constexpr uint32_t R = 1u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 4u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else if (smallm_t2_r == 2) {
                    constexpr uint32_t R = 2u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 4u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else {
                    constexpr uint32_t R = 4u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 2u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
                return;
            }
        }
        if constexpr (T == 4u) {
            if (px && smallm_t4_r > 0 && smallm_t4_r < 8) {
                if (smallm_t4_r <= 2) {
                    constexpr uint32_t R = 2u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 4u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else {
                    constexpr uint32_t R = 4u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 2u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
                return;
            }
        }
        if (tsplit) {
            constexpr uint32_t R = 8u;
            constexpr uint32_t TC = (T < 4u) ? T : 4u;
            const dim3 grid((n_rows + R - 1u) / R, (n_tok + TC - 1u) / TC);
            loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, TC, 0u> : qwen4_gemm_q8_0_ntok_exact_small_m_rows_kernel<R, TC>,
                grid, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            return;
        }
        constexpr uint32_t R = 4u;
        loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 0u> : qwen4_gemm_q8_0_ntok_exact_small_m_rows_kernel<R, T>,
            (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        return;
    }
    static const bool smem_on = getenv("LOOPY_QWEN4_EXACT_ROWS_SMEM") == nullptr || getenv("LOOPY_QWEN4_EXACT_ROWS_SMEM")[0] != '0';
    static const uint32_t smem_w = [] {
        const char* v = getenv("LOOPY_QWEN4_EXACT_ROWS_SMEM_W");
        const int w = v ? atoi(v) : 8;
        return (w == 4 || w == 8) ? static_cast<uint32_t>(w) : 8u;
    }();
    static const int rows_t2_mode = [] {
        const char* v = getenv("LOOPY_QWEN4_ROWS_T2_MODE");
        return (v != nullptr && v[0] != '\0') ? atoi(v) : 2;
    }();
    if (smem_on) {
        if constexpr (T <= 2u) {
            if (px && rows_t2_mode > 0) {
                if (n_rows >= 8192u) {
                    if (rows_t2_mode == 2) {
                        // Mode 2: 1-wave 510-CTA (6 warps for 9216, 8 warps otherwise), R=1, NPF=4
                        constexpr uint32_t R = 1u;
                        const uint32_t threads = (n_rows == 9216u) ? 192u : 256u;
                        const uint32_t rpc = (threads >> 5) * R;
                        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                        const uint32_t grid = qwen4_min_u32((n_rows + rpc - 1u) / rpc, n_sm * 3u);
                        qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, grid, threads, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (rows_t2_mode == 3) {
                        // Mode 3: 4 warps x R=2 (rpc=8 -> 1024/1536 CTAs), tight static SMEM
                        constexpr uint32_t R = 2u;
                        const uint32_t rpc = 4u * R;
                        qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, (n_rows + rpc - 1u) / rpc, 128, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        // Mode 1: 8 warps x R=4 (rpc=32), tight static SMEM (16 KB when K<=2048)
                        constexpr uint32_t R = 4u;
                        const uint32_t rpc = 8u * R;
                        qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, (n_rows + rpc - 1u) / rpc, 256, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                } else {
                    // n_rows <= 4096 (e.g. ssm_out / attn_output 2048x4096)
                    // 4 warps x R=1 (rpc=4 -> 512 CTAs, KC=2048 -> 16 KiB SMEM -> 1 wave <= 1020 slots)
                    constexpr uint32_t R = 1u;
                    const uint32_t rpc = 4u * R;
                    qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, (n_rows + rpc - 1u) / rpc, 128, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
                return;
            }
        }
        static const bool tsplit = getenv("LOOPY_QWEN4_EXACT_ROWS_TSPLIT") == nullptr || getenv("LOOPY_QWEN4_EXACT_ROWS_TSPLIT")[0] != '0';
        static const int t16_r = [] {
            const char* v = getenv("LOOPY_QWEN4_T16_ROWS_R");
            return (v != nullptr && v[0] != '\0') ? atoi(v) : 4;
        }();
        const uint32_t threads = smem_w * 32u;
        if (n_rows >= 8192u) {
            if (tsplit && T > 8u && n_tok > 8u && t16_r > 0) {
                if (t16_r == 4) {
                    constexpr uint32_t R = 4u;
                    const uint32_t rpc = smem_w * R;
                    const dim3 grid((n_rows + rpc - 1u) / rpc, (n_tok + 7u) / 8u);
                    loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 8u> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, 8u>,
                        grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else {
                    constexpr uint32_t R = 2u;
                    const uint32_t rpc = smem_w * R;
                    const dim3 grid((n_rows + rpc - 1u) / rpc, (n_tok + 7u) / 8u);
                    loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 8u> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, 8u>,
                        grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
            } else {
                constexpr uint32_t R = 4u;
                const uint32_t rpc = smem_w * R;
                loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, T>,
                    (n_rows + rpc - 1u) / rpc, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            }
        } else {
            if (tsplit && T > 8u && n_tok > 8u) {
                constexpr uint32_t R = 2u;
                const uint32_t rpc = smem_w * R;
                const dim3 grid((n_rows + rpc - 1u) / rpc, (n_tok + 7u) / 8u);
                loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 8u> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, 8u>,
                    grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            } else {
                constexpr uint32_t R = 2u;
                const uint32_t rpc = smem_w * R;
                loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, T>,
                    (n_rows + rpc - 1u) / rpc, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            }
        }
        return;
    }
    // 4 warps per CTA. Fewer rows per warp on narrow matrices keeps enough warps in flight.
    if (n_rows >= 8192u) {
        constexpr uint32_t R = 4u;
        const uint32_t warps = (n_rows + R - 1u) / R;
        loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_kernel<R, T>,
            (warps + 3u) / 4u, 128, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        constexpr uint32_t R = 2u;
        const uint32_t warps = (n_rows + R - 1u) / R;
        loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_kernel<R, T>,
            (warps + 3u) / 4u, 128, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

// Returns true if the row-blocked exact kernels handle this shape (the shapes whose 1-token
// GEMV is the small-M kernel or the LANE_W=32 kernel: SMEM staged, or with px any K, since
// the PX GEMV reads the same f32 x from SMEM or global memory).
static bool qwen4_launch_q8_0_ntok_exact_rows(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    if (!qwen4_exact_rows_gemm_enabled() || n_tok < qwen4_exact_rows_min_tok() || n_tok > 16u
        || (n_cols % 32u) != 0u) {
        return false;
    }
    const uint32_t n_blocks = n_cols / 32u;
    const bool small_m = n_rows <= 512u && n_blocks >= 32u;
    const bool px = (qwen4_px_flags() & 1) != 0;
    if (!small_m && (n_blocks < 8u || (!px && n_cols > QWEN4_SMEM_MAX_HALFS))) return false;
    if (n_tok <= 2u && qwen4_exact_rows_t2_enabled()) {
        qwen4_launch_q8_0_ntok_exact_rows_t<2u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok <= 4u) {
        qwen4_launch_q8_0_ntok_exact_rows_t<4u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok <= 8u) {
        qwen4_launch_q8_0_ntok_exact_rows_t<8u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        qwen4_launch_q8_0_ntok_exact_rows_t<16u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
    return true;
}

static void qwen4_launch_q8_0_ntok_exact(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    if (qwen4_launch_q8_0_ntok_exact_rows(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out)) {
        return;
    }
    if (n_tok <= 2u) {
        qwen4_launch_q8_0_ntok_exact_tc<2u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok <= 4u) {
        qwen4_launch_q8_0_ntok_exact_tc<4u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        qwen4_launch_q8_0_ntok_exact_tc<8u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

// Q8_0 GEMM for n_tok = 2..16 (decode batches, MTP verify), memory-bound on the weights.
// CTA = 16 rows x 4 warps; each warp streams its own quarter of K straight from global memory
// (no smem staging, no __syncthreads in the loop), dequantizes to f16 in registers and runs
// mma.m16n8k16. A 64-byte span of K is split as 16 bytes per thread; A and B use the same
// in-span permutation of k, which leaves every dot product unchanged.
// Requires n_cols % 64 == 0. NT = number of 8-token tiles (1 or 2).
template <int NT>
__global__ void __launch_bounds__(128) qwen4_gemm_q8_0_ntok_v2_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    __shared__ float red[4][16][NT * 8 + 1];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t ra = row0 + g;
    const uint32_t rb = ra + 8u;
    const bool va = ra < n_rows;
    const bool vb = rb < n_rows;
    const uint32_t nb = n_cols / 32u;
    const uint32_t n_span = n_cols / 64u;
    const uint32_t u4_per_row = n_cols / 16u;
    const uint4* wa = w_qs + static_cast<size_t>(va ? ra : 0u) * u4_per_row;
    const uint4* wb = w_qs + static_cast<size_t>(vb ? rb : 0u) * u4_per_row;
    const __half* sa = w_scales + static_cast<size_t>(va ? ra : 0u) * nb;
    const __half* sb = w_scales + static_cast<size_t>(vb ? rb : 0u) * nb;

    const float4* xt[NT];
    bool vt[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const uint32_t tok = static_cast<uint32_t>(nt) * 8u + g;
        vt[nt] = tok < n_tok;
        xt[nt] = reinterpret_cast<const float4*>(x + static_cast<size_t>(vt[nt] ? tok : 0u) * n_cols);
    }

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

#pragma unroll 2
    for (uint32_t s = warp; s < n_span; s += 4u) {
        const uint4 qa = va ? __ldg(&wa[s * 4u + tig]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 qb = vb ? __ldg(&wb[s * 4u + tig]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t blk = s * 2u + (tig >> 1);
        const __half2 da = __half2half2(va ? __ldg(&sa[blk]) : __float2half_rn(0.0f));
        const __half2 db = __half2half2(vb ? __ldg(&sb[blk]) : __float2half_rn(0.0f));
        const uint32_t qa_w[4] = {qa.x, qa.y, qa.z, qa.w};
        const uint32_t qb_w[4] = {qb.x, qb.y, qb.z, qb.w};

        uint32_t xb[NT][8];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const float4 f = vt[nt] ? __ldg(&xt[nt][(s * 64u + tig * 16u) / 4u + i]) : make_float4(0.f, 0.f, 0.f, 0.f);
                Half2U32 lo, hi;
                lo.h2 = __floats2half2_rn(f.x, f.y);
                hi.h2 = __floats2half2_rn(f.z, f.w);
                xb[nt][2u * i] = lo.u32;
                xb[nt][2u * i + 1u] = hi.u32;
            }
        }

#pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) {
            const uint32_t a0 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qa_w[m] & 0xFFFFu), da);
            const uint32_t a2 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qa_w[m] >> 16), da);
            const uint32_t a1 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qb_w[m] & 0xFFFFu), db);
            const uint32_t a3 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qb_w[m] >> 16), db);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                qwen4_mma_m16n8k16_f32(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3,
                    xb[nt][2u * m], xb[nt][2u * m + 1u],
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                );
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const uint32_t tc = static_cast<uint32_t>(nt) * 8u + tig * 2u;
        red[warp][g][tc] = acc[nt][0];
        red[warp][g][tc + 1u] = acc[nt][1];
        red[warp][g + 8u][tc] = acc[nt][2];
        red[warp][g + 8u][tc + 1u] = acc[nt][3];
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < 16u * NT * 8u; i += blockDim.x) {
        const uint32_t r = i / (NT * 8u);
        const uint32_t t = i - r * (NT * 8u);
        const uint32_t gr = row0 + r;
        if (gr < n_rows && t < n_tok) {
            out[static_cast<size_t>(t) * n_rows + gr] = red[0][r][t] + red[1][r][t] + red[2][r][t] + red[3][r][t];
        }
    }
}

// Hardware Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) Q8_0 GEMM for n_tok = 2..16!
// 100% CUDA-Graph-safe, 4 warps Split-K on 16 rows/CTA (128 threads, 1 uint4 LDG.E.128 per thread!),
// reads weights ONCE across ALL n_tok <= 16 tokens (NT_CNT=1 for n_tok<=8, NT_CNT=2 for n_tok=9..16).
template <int NT_CNT>
__global__ void qwen4_gemm_q8_0_mma_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    __shared__ uint4 smem_w_qs[4][16][2];
    __shared__ __half smem_w_d[4][16];
    __shared__ union {
        uint32_t x[4][NT_CNT * 8][20]; // stride 20 uint32s -> 0 SMEM bank conflicts across gid=0..7!
        float red[4][16][NT_CNT * 8];
    } smem;

    const uint32_t row_base = blockIdx.x * 16u;
    if (row_base >= n_rows) return;

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[NT_CNT][4];
#pragma unroll
    for (int nt = 0; nt < NT_CNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // 128 threads load 4 blocks x 16 rows x 2 uint4s = 128 uint4s (1 LDG.E.128 per thread!).
    const uint32_t w_bk = threadIdx.x >> 5;          // 0..3
    const uint32_t w_rloc = (threadIdx.x >> 1) & 15u; // 0..15
    const uint32_t w_u4i = threadIdx.x & 1u;          // 0..1
    const uint32_t w_grow = row_base + w_rloc;

    const uint32_t total_x_f4 = (NT_CNT * 8u) * 32u; // (8 or 16) tokens x 4 blocks x 8 float4s

    for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 4u) {
        const uint32_t g_blk = b_base + w_bk;
        if (w_grow < n_rows && g_blk < n_blocks) {
            const size_t bi = static_cast<size_t>(w_grow) * n_blocks + g_blk;
            smem_w_qs[w_bk][w_rloc][w_u4i] = __ldg(&w_qs[bi * 2u + w_u4i]);
            if (w_u4i == 0u) {
                smem_w_d[w_bk][w_rloc] = __ldg(&w_scales[bi]);
            }
        } else {
            smem_w_qs[w_bk][w_rloc][w_u4i] = make_uint4(0u, 0u, 0u, 0u);
            if (w_u4i == 0u) {
                smem_w_d[w_bk][w_rloc] = __float2half_rn(0.0f);
            }
        }

        for (uint32_t idx = threadIdx.x; idx < total_x_f4; idx += 128u) {
            const uint32_t t_loc = idx >> 5;          // 0..7 or 0..15
            const uint32_t f4_in_tok = idx & 31u;     // 0..31
            const uint32_t bk = f4_in_tok >> 3;       // 0..3
            const uint32_t h2_pair = f4_in_tok & 7u;  // 0..7
            const uint32_t x_blk = b_base + bk;
            if (t_loc < n_tok && x_blk < n_blocks) {
                const float4 v = __ldg(&x4[static_cast<size_t>(t_loc) * cols4 + x_blk * 8u + h2_pair]);
                Half2U32 u0, u1;
                u0.h2 = __floats2half2_rn(v.x, v.y);
                u1.h2 = __floats2half2_rn(v.z, v.w);
                smem.x[bk][t_loc][h2_pair * 2u]      = u0.u32;
                smem.x[bk][t_loc][h2_pair * 2u + 1u] = u1.u32;
            } else {
                smem.x[bk][t_loc][h2_pair * 2u]      = 0u;
                smem.x[bk][t_loc][h2_pair * 2u + 1u] = 0u;
            }
        }
        __syncthreads();

        if (b_base + warp < n_blocks) {
            const uint16_t* q0 = reinterpret_cast<const uint16_t*>(&smem_w_qs[warp][gid][0]);
            const uint16_t* q1 = reinterpret_cast<const uint16_t*>(&smem_w_qs[warp][gid + 8u][0]);
            const __half2 d0 = __half2half2(smem_w_d[warp][gid]);
            const __half2 d1 = __half2half2(smem_w_d[warp][gid + 8u]);

            const uint32_t a0_lo = qwen4_s8x2_to_h2_u32_scaled(q0[tig], d0);
            const uint32_t a1_lo = qwen4_s8x2_to_h2_u32_scaled(q1[tig], d1);
            const uint32_t a2_lo = qwen4_s8x2_to_h2_u32_scaled(q0[4u + tig], d0);
            const uint32_t a3_lo = qwen4_s8x2_to_h2_u32_scaled(q1[4u + tig], d1);

            const uint32_t a0_hi = qwen4_s8x2_to_h2_u32_scaled(q0[8u + tig], d0);
            const uint32_t a1_hi = qwen4_s8x2_to_h2_u32_scaled(q1[8u + tig], d1);
            const uint32_t a2_hi = qwen4_s8x2_to_h2_u32_scaled(q0[12u + tig], d0);
            const uint32_t a3_hi = qwen4_s8x2_to_h2_u32_scaled(q1[12u + tig], d1);

#pragma unroll
            for (int nt = 0; nt < NT_CNT; ++nt) {
                const uint32_t n_col = static_cast<uint32_t>(nt) * 8u + gid;
                qwen4_mma_m16n8k16_f32(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo,
                    smem.x[warp][n_col][tig], smem.x[warp][n_col][4u + tig],
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                );
                qwen4_mma_m16n8k16_f32(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0_hi, a1_hi, a2_hi, a3_hi,
                    smem.x[warp][n_col][8u + tig], smem.x[warp][n_col][12u + tig],
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                );
            }
        }
        __syncthreads();
    }

    // Reduce 4 Split-K warps via smem.red and write out[t, r].
#pragma unroll
    for (int nt = 0; nt < NT_CNT; ++nt) {
        const uint32_t t0 = static_cast<uint32_t>(nt) * 8u + tig * 2u;
        smem.red[warp][gid][t0]          = acc[nt][0];
        smem.red[warp][gid][t0 + 1u]     = acc[nt][1];
        smem.red[warp][gid + 8u][t0]     = acc[nt][2];
        smem.red[warp][gid + 8u][t0 + 1u]= acc[nt][3];
    }
    __syncthreads();

    const uint32_t total_out = 16u * (NT_CNT * 8u);
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += 128u) {
        const uint32_t r_loc = idx / (NT_CNT * 8u);
        const uint32_t t_loc = idx - r_loc * (NT_CNT * 8u);
        const uint32_t g_row = row_base + r_loc;
        if (g_row < n_rows && t_loc < n_tok) {
            const float sum = smem.red[0][r_loc][t_loc] + smem.red[1][r_loc][t_loc]
                            + smem.red[2][r_loc][t_loc] + smem.red[3][r_loc][t_loc];
            out[static_cast<size_t>(t_loc) * n_rows + g_row] = sum;
        }
    }
}

// Zero-I2F 8-token K-tiled Q4_K GEMM (8 KiB __half2 SMEM -> 10+ CTAs/SM, 0 bank conflicts!).
__global__ void qwen4_gemm_q4_k_ntok_kernel(
    const uint4* __restrict__ w_qs,
    const uint32_t* __restrict__ w_scales,
    const __half2* __restrict__ w_dm,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t n_blocks = n_cols / 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t b_tile = 0u; b_tile < n_blocks; b_tile += QWEN4_KTILE_QK_BLKS) {
        const uint32_t tb = min(QWEN4_KTILE_QK_BLKS, n_blocks - b_tile);
        const uint32_t tf4 = tb * 64u;
        const uint32_t tu4 = tb * 32u;
        qwen4_load_ktile_h2_cta(x_base4, cols4, b_tile * 64u, tf4, tc, sm2);
        __syncthreads();

        if (r < n_rows) {
            (void)w_dm;
            const uint4* sc_dm = reinterpret_cast<const uint4*>(w_scales);
            for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
                const size_t gi = row_blk + b_tile + lb;
                __half2 w[8];
                float d1_x16, min1, d2_x16, min2;
                qwen4_unpack_q4_k_halfwarp_h2(
                    w_qs + gi * 8u, sc_dm + gi, sub_lane, w, d1_x16, min1, d2_x16, min2
                );
                const uint32_t boff = lb * 32u;
                a[0] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + boff, sub_lane);
                if (tc > 1u) a[1] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + tu4 + boff, sub_lane);
                if (tc > 2u) a[2] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 2u * tu4 + boff, sub_lane);
                if (tc > 3u) a[3] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 3u * tu4 + boff, sub_lane);
                if (tc > 4u) a[4] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 4u * tu4 + boff, sub_lane);
                if (tc > 5u) a[5] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 5u * tu4 + boff, sub_lane);
                if (tc > 6u) a[6] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 6u * tu4 + boff, sub_lane);
                if (tc > 7u) a[7] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 7u * tu4 + boff, sub_lane);
            }
        }
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = warp_reduce_sum(a[ti]);
    }
    if (lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// Zero-I2F 8-token K-tiled Q6_K GEMM (8 KiB __half2 SMEM -> 10+ CTAs/SM).
__global__ void qwen4_gemm_q6_k_ntok_kernel(
    CudaPackedQ6KViewD w,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t n_cols = w.n_cols;
    const uint32_t n_rows = w.n_rows;
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t n_blocks = n_cols / 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k_v = sub_lane & 7u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t b_tile = 0u; b_tile < n_blocks; b_tile += QWEN4_KTILE_QK_BLKS) {
        const uint32_t tb = min(QWEN4_KTILE_QK_BLKS, n_blocks - b_tile);
        const uint32_t tf4 = tb * 64u;
        qwen4_load_ktile_h2_cta(x_base4, cols4, b_tile * 64u, tf4, tc, sm2);
        __syncthreads();

        if (r < n_rows) {
            for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
                const size_t gi = row_blk + b_tile + lb;
                __half2 wh[8];
                float s0, s2, s4, s6;
                unpack_q6_k_halfwarp_h2(
                    w.ql + gi * 128u, w.qh + gi * 64u, w.scales + gi * 16u,
                    sub_lane, wh, s0, s2, s4, s6
                );
                const float d = __half2float(__ldg(&w.d[gi]));
                const uint32_t boff = lb * 64u + half_idx * 32u;
                a[0] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + boff, k_v), a[0]);
                if (tc > 1u) a[1] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + tf4 + boff, k_v), a[1]);
                if (tc > 2u) a[2] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 2u * tf4 + boff, k_v), a[2]);
                if (tc > 3u) a[3] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 3u * tf4 + boff, k_v), a[3]);
                if (tc > 4u) a[4] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 4u * tf4 + boff, k_v), a[4]);
                if (tc > 5u) a[5] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 5u * tf4 + boff, k_v), a[5]);
                if (tc > 6u) a[6] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 6u * tf4 + boff, k_v), a[6]);
                if (tc > 7u) a[7] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 7u * tf4 + boff, k_v), a[7]);
            }
        }
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = warp_reduce_sum(a[ti]);
    }
    if (lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// 1-row/CTA, 256-thread/row, 0-SMEM BF16 GEMV for small-n_rows / large-K (output_hc_down [256, 8192]).
template <bool PF>
__global__ void qwen4_gemv_bf16_1tok_small_m_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    __shared__ float s_warp[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t cols8 = n_cols >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    uint32_t j0 = threadIdx.x;
    if (PF) {
        // Weights for the first two strides load before the PDL wait (same accumulation order).
        uint4 pw[2];
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t j = threadIdx.x + i * blockDim.x;
            if (j < cols8) pw[i] = __ldg(&w8[j]);
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t j = threadIdx.x + i * blockDim.x;
            if (j < cols8) acc += qwen4_dot_bf16x8_f4(pw[i], loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
        }
        j0 = threadIdx.x + 2u * blockDim.x;
    } else {
        LOOPY_PDL_ENTRY();
    }
    for (uint32_t j = j0; j < cols8; j += blockDim.x) {
        acc += qwen4_dot_bf16x8_f4(__ldg(&w8[j]), loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        out[r] = total;
    }
}

// 2..16-token twin of qwen4_gemv_bf16_1tok_small_m_kernel: same thread striding, dot helper
// and reduction tree per token, so verify windows match decode bit for bit (indexer q/k
// projections, output_hc_down).
template <uint32_t TC>
__global__ void qwen4_gemm_bf16_ntok_small_m_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_red[8][TC];
    const uint32_t r = blockIdx.x;
    const uint32_t t_base = blockIdx.y * TC;
    if (r >= n_rows || t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t cols8 = n_cols >> 3;
    const uint32_t c4 = n_cols >> 2;
    const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(t_base) * c4;
    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    for (uint32_t j = threadIdx.x; j < cols8; j += blockDim.x) {
        const uint4 wv = __ldg(&w8[j]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < tc) {
                acc[t] += qwen4_dot_bf16x8_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u]),
                                              loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u + 1u]));
            }
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0u) s_red[warp][t] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        for (uint32_t t = 0; t < tc; ++t) {
            float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) out[static_cast<size_t>(t_base + t) * n_rows + r] = total;
        }
    }
}

// 8-token K-tiled exact BF16 GEMM (K_TILE = 512 floats -> 16 KiB SMEM, n_cols % 8 == 0).
template <uint32_t LANE_W>
__global__ void qwen4_gemm_bf16_vec8_ntok_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t cols8 = n_cols >> 3;
    const uint32_t rows_per_cta = blockDim.x / LANE_W;
    const uint32_t local_row = threadIdx.x / LANE_W;
    const uint32_t sub_lane = threadIdx.x & (LANE_W - 1u);
    const uint32_t r = blockIdx.x * rows_per_cta + local_row;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    const uint4* w8 = (r < n_rows)
        ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols)
        : nullptr;

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr uint32_t kTile8 = QWEN4_KTILE_FLOATS / 8u;
    for (uint32_t j_tile = 0u; j_tile < cols8; j_tile += kTile8) {
        const uint32_t tj8 = min(kTile8, cols8 - j_tile);
        const uint32_t tf4 = tj8 * 2u;
        qwen4_load_ktile_f4_cta(x_base4, cols4, j_tile * 2u, tf4, tc, sm4);
        __syncthreads();

        if (r < n_rows) {
            for (uint32_t lj = sub_lane; lj < tj8; lj += LANE_W) {
                const uint4 wv = __ldg(&w8[j_tile + lj]);
                const uint32_t xoff = lj * 2u;
                a[0] += qwen4_dot_bf16x8_f4(wv, sm4[xoff], sm4[xoff + 1u]);
                if (tc > 1u) a[1] += qwen4_dot_bf16x8_f4(wv, sm4[tf4 + xoff], sm4[tf4 + xoff + 1u]);
                if (tc > 2u) a[2] += qwen4_dot_bf16x8_f4(wv, sm4[2u * tf4 + xoff], sm4[2u * tf4 + xoff + 1u]);
                if (tc > 3u) a[3] += qwen4_dot_bf16x8_f4(wv, sm4[3u * tf4 + xoff], sm4[3u * tf4 + xoff + 1u]);
                if (tc > 4u) a[4] += qwen4_dot_bf16x8_f4(wv, sm4[4u * tf4 + xoff], sm4[4u * tf4 + xoff + 1u]);
                if (tc > 5u) a[5] += qwen4_dot_bf16x8_f4(wv, sm4[5u * tf4 + xoff], sm4[5u * tf4 + xoff + 1u]);
                if (tc > 6u) a[6] += qwen4_dot_bf16x8_f4(wv, sm4[6u * tf4 + xoff], sm4[6u * tf4 + xoff + 1u]);
                if (tc > 7u) a[7] += qwen4_dot_bf16x8_f4(wv, sm4[7u * tf4 + xoff], sm4[7u * tf4 + xoff + 1u]);
            }
        }
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = qwen4_warp_reduce_sum_width(a[ti], LANE_W);
    }
    if (sub_lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// General scalar BF16 GEMM (handles tiny dims like output_hc_res [4, 4]).
__global__ void qwen4_gemm_bf16_scalar_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    if (t >= n_tok || r >= n_rows) return;

    const uint16_t* wrow = w_bf16 + static_cast<size_t>(r) * n_cols;
    const float* xrow = x + static_cast<size_t>(t) * n_cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < n_cols; c += 32u) {
        acc = fmaf(qwen4_bf16_to_f32(__ldg(&wrow[c])), __ldg(&xrow[c]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        out[static_cast<size_t>(t) * n_rows + r] = acc;
    }
}

// 1-row/CTA, 256-thread/row, 0-SMEM F32 GEMV for routers & ssm_beta_alpha (103 MB/tok).
template <bool PF>
__global__ void qwen4_gemv_f32_1tok_small_m_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    __shared__ float s_warp[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    uint32_t i0 = threadIdx.x;
    if (PF) {
        // Weights for the first two strides load before the PDL wait (same accumulation order).
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) acc += qwen4_dot_f4(pw[k], loopy_ld_act(&x4[i]));
        }
        i0 = threadIdx.x + 2u * blockDim.x;
    } else {
        LOOPY_PDL_ENTRY();
    }
    for (uint32_t i = i0; i < c4; i += blockDim.x) {
        acc += qwen4_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        out[r] = total;
    }
}

// Fused 1-token MoE router: qwen4_gemv_f32_1tok_small_m_kernel (one CTA per expert row, same
// per-thread arithmetic) followed, in the last CTA to finish, by the softmax + top-k + renorm of
// qwen4_router_softmax_topk_kernel. Softmax uses the same 256-thread striding and reductions. The
// top-k picks each expert's rank (count of experts with a larger probability, ties to the lower
// id), which selects and orders exactly what the iterative arg-max does. The completion counter
// is caller-owned scratch (one per engine, so two engines on different streams never share it)
// and wraps back to 0 after each launch (atomicInc), so CUDA graph replays need no reset.
template <bool PF>
__global__ void qwen4_router_gemv_topk_f32_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ logits,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights,
    unsigned int* __restrict__ done_counter
) {
    __shared__ float s_warp[8];
    __shared__ float smem_p[512];
    __shared__ float smem_rw[8];
    __shared__ uint32_t smem_ri[8];
    __shared__ float smem_sel_w[32];
    __shared__ bool s_last;
    const uint32_t r = blockIdx.x;
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    uint32_t i0 = threadIdx.x;
    if (PF) {
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) acc += qwen4_dot_f4(pw[k], loopy_ld_act(&x4[i]));
        }
        i0 = threadIdx.x + 2u * blockDim.x;
    } else {
        LOOPY_PDL_ENTRY();
    }
    for (uint32_t i = i0; i < c4; i += blockDim.x) {
        acc += qwen4_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        logits[r] = total;
        __threadfence();
        const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
        s_last = (prev == gridDim.x - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t n_experts = n_rows;
    float max_v = -INFINITY;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        max_v = fmaxf(max_v, __ldcg(&logits[e]));
    }
    max_v = block_reduce_max(max_v, s_warp);

    float sum_e = 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        const float ev = expf(__ldcg(&logits[e]) - max_v);
        smem_p[e] = ev;
        sum_e += ev;
    }
    sum_e = block_reduce_sum(sum_e, s_warp);
    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        smem_p[e] *= inv_sum;
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = (blockDim.x + 31u) >> 5;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            const float v = smem_p[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        warp_argmax(bv, bi);
        if (lane == 0u) {
            smem_rw[warp] = bv;
            smem_ri[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < n_warps) ? smem_rw[lane] : -INFINITY;
            uint32_t wi = (lane < n_warps) ? smem_ri[lane] : 0xFFFFFFFFu;
            warp_argmax(wv, wi);
            if (lane == 0u) {
                topk_experts[k] = static_cast<int32_t>(wi);
                smem_sel_w[k] = wv;
                smem_p[wi] = -INFINITY;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w[k];
        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
        const float inv_d = 1.0f / denom;
        for (uint32_t k = 0u; k < top_k; ++k) {
            topk_weights[k] = smem_sel_w[k] * inv_d;
        }
    }
}

// Returns -1 when the shape is unsupported (caller runs the unfused path), else the CUDA error code.
extern "C" int loopy_cuda_qwen4_router_gemv_topk_f32(
    uint64_t stream, uint64_t w_f32, uint32_t n_rows, uint32_t n_cols, uint64_t x, uint64_t logits,
    uint32_t top_k, uint64_t topk_experts, uint64_t topk_weights, uint64_t done_counter
) {
    // The GEMV part reproduces qwen4_gemv_f32_1tok_small_m_kernel, so only take shapes that
    // launch_f32_gemm sends to that kernel for one token.
    if (!qwen4_f32_gemv1_small_m(n_rows, n_cols) || done_counter == 0u
        || top_k == 0u || top_k > 32u || top_k > n_rows) {
        return -1;
    }
    const bool pf = qwen4_gemv_pf_enabled();
    loopy_launch_pdl(pf ? qwen4_router_gemv_topk_f32_kernel<true> : qwen4_router_gemv_topk_f32_kernel<false>,
        n_rows, 256, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
        reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
        reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
    return static_cast<int>(cudaGetLastError());
}

// Multi-token (2..8) fused F32 router GEMM + softmax + top-k + renorm.
// Uses per-token reductions identical to qwen4_gemm_f32_ntok_small_m_kernel so verify matches decode bit-for-bit.
template <uint32_t TC>
__global__ void qwen4_router_gemv_topk_f32_ntok_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ logits,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights,
    unsigned int* __restrict__ done_counter
) {
    __shared__ float s_red[8][TC];
    __shared__ float s_warp[8];
    __shared__ float smem_p[512];
    __shared__ float smem_rw[2][8];
    __shared__ uint32_t smem_ri[2][8];
    __shared__ float smem_sel_w2[2][32];
    __shared__ bool s_last;
    const uint32_t r = blockIdx.x;
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float4 pw[2];
#pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < c4) pw[k] = __ldg(&w4[i]);
    }
    LOOPY_PDL_ENTRY();

    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < c4) {
#pragma unroll
            for (uint32_t t = 0; t < TC; ++t) {
                if (t < n_tok) acc[t] += qwen4_dot_f4(pw[k], loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
            }
        }
    }
    for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
        const float4 wv = __ldg(&w4[i]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < n_tok) acc[t] += qwen4_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0u) s_red[warp][t] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        for (uint32_t t = 0; t < n_tok; ++t) {
            float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) logits[static_cast<size_t>(t) * n_rows + r] = total;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
        s_last = (prev == gridDim.x - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t n_experts = n_rows;
    if (n_tok == 2u && n_experts <= 256u) {
        for (uint32_t t = 0u; t < 2u; ++t) {
            const float* t_logits = logits + static_cast<size_t>(t) * n_experts;
            float max_v = -INFINITY;
            for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
                max_v = fmaxf(max_v, __ldcg(&t_logits[e]));
            }
            max_v = block_reduce_max(max_v, s_warp);

            float sum_e = 0.0f;
            for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
                const float ev = expf(__ldcg(&t_logits[e]) - max_v);
                smem_p[t * 256u + e] = ev;
                sum_e += ev;
            }
            sum_e = block_reduce_sum(sum_e, s_warp);
            const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
                smem_p[t * 256u + e] *= inv_sum;
            }
        }
        __syncthreads();

        const uint32_t tw = warp >> 2;
        const uint32_t hw = warp & 3u;
        const uint32_t htid = threadIdx.x & 127u;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t e = htid; e < n_experts; e += 128u) {
                const float v = smem_p[tw * 256u + e];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            warp_argmax(bv, bi);
            if (lane == 0u) {
                smem_rw[tw][hw] = bv;
                smem_ri[tw][hw] = bi;
            }
            __syncthreads();
            if (hw == 0u) {
                float wv = (lane < 4u) ? smem_rw[tw][lane] : -INFINITY;
                uint32_t wi = (lane < 4u) ? smem_ri[tw][lane] : 0xFFFFFFFFu;
                warp_argmax(wv, wi);
                if (lane == 0u) {
                    topk_experts[static_cast<size_t>(tw) * top_k + k] = static_cast<int32_t>(wi);
                    smem_sel_w2[tw][k] = wv;
                    smem_p[tw * 256u + wi] = -INFINITY;
                }
            }
            __syncthreads();
        }
        if (hw == 0u && lane == 0u) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w2[tw][k];
            const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
            const float inv_d = 1.0f / denom;
            float* t_w = topk_weights + static_cast<size_t>(tw) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) t_w[k] = smem_sel_w2[tw][k] * inv_d;
        }
        return;
    }

    for (uint32_t t = 0u; t < n_tok; ++t) {
        const float* t_logits = logits + static_cast<size_t>(t) * n_experts;
        int32_t* t_exp = topk_experts + static_cast<size_t>(t) * top_k;
        float* t_w = topk_weights + static_cast<size_t>(t) * top_k;

        float max_v = -INFINITY;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            max_v = fmaxf(max_v, __ldcg(&t_logits[e]));
        }
        max_v = block_reduce_max(max_v, s_warp);

        float sum_e = 0.0f;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            const float ev = expf(__ldcg(&t_logits[e]) - max_v);
            smem_p[e] = ev;
            sum_e += ev;
        }
        sum_e = block_reduce_sum(sum_e, s_warp);
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            smem_p[e] *= inv_sum;
        }
        __syncthreads();

        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
                const float v = smem_p[e];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            warp_argmax(bv, bi);
            if (lane == 0u) {
                smem_rw[0][warp] = bv;
                smem_ri[0][warp] = bi;
            }
            __syncthreads();
            if (warp == 0u) {
                float wv = (lane < n_warps) ? smem_rw[0][lane] : -INFINITY;
                uint32_t wi = (lane < n_warps) ? smem_ri[0][lane] : 0xFFFFFFFFu;
                warp_argmax(wv, wi);
                if (lane == 0u) {
                    t_exp[k] = static_cast<int32_t>(wi);
                    smem_sel_w2[0][k] = wv;
                    smem_p[wi] = -INFINITY;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0u) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w2[0][k];
            const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
            const float inv_d = 1.0f / denom;
            for (uint32_t k = 0u; k < top_k; ++k) {
                t_w[k] = smem_sel_w2[0][k] * inv_d;
            }
        }
        if (t + 1u < n_tok) __syncthreads();
    }
}

extern "C" int loopy_cuda_qwen4_router_gemv_topk_f32_ntok(
    uint64_t stream, uint64_t w_f32, uint32_t n_rows, uint32_t n_cols, uint64_t x, uint32_t n_tok,
    uint64_t logits, uint32_t top_k, uint64_t topk_experts, uint64_t topk_weights, uint64_t done_counter
) {
    if (n_tok < 2u || n_tok > 16u || !qwen4_f32_gemv1_small_m(n_rows, n_cols) || done_counter == 0u
        || top_k == 0u || top_k > 32u || top_k > n_rows) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(qwen4_router_gemv_topk_f32_ntok_kernel<2u>, n_rows, 256, 0, st,
            reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x), n_tok,
            reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
            reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_router_gemv_topk_f32_ntok_kernel<4u>, n_rows, 256, 0, st,
            reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x), n_tok,
            reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
            reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
    } else if (n_tok <= 8u) {
        loopy_launch_pdl(qwen4_router_gemv_topk_f32_ntok_kernel<8u>, n_rows, 256, 0, st,
            reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x), n_tok,
            reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
            reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
    } else {
        loopy_launch_pdl(qwen4_router_gemv_topk_f32_ntok_kernel<16u>, n_rows, 256, 0, st,
            reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x), n_tok,
            reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
            reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
    }
    return static_cast<int>(cudaGetLastError());
}

// F32 GEMM for small n_rows (routers, GDN beta/alpha) and 2..16 tokens: one CTA per row and
// token tile. Per token, the arithmetic (thread striding, qwen4_dot_f4, block_reduce_sum tree)
// is exactly qwen4_gemv_f32_1tok_small_m_kernel's, so verify and decode produce bit-identical
// router logits and expert choices.
template <uint32_t TC>
__global__ void qwen4_gemm_f32_ntok_small_m_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_red[8][TC];
    const uint32_t r = blockIdx.x;
    const uint32_t t_base = blockIdx.y * TC;
    if (r >= n_rows || t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
        const float4 wv = __ldg(&w4[i]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < tc) acc[t] += qwen4_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0u) s_red[warp][t] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        for (uint32_t t = 0; t < tc; ++t) {
            float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) out[static_cast<size_t>(t_base + t) * n_rows + r] = total;
        }
    }
}

// 8-token K-tiled F32 GEMM (K_TILE = 512 floats -> 16 KiB SMEM; handles any n_cols).
__global__ void qwen4_gemm_f32_ntok_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if ((n_cols & 3u) == 0u) {
        const uint32_t cols4 = n_cols >> 2;
        const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
        float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
        const float4* w4 = (r < n_rows)
            ? reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols)
            : nullptr;

        constexpr uint32_t kTile4 = QWEN4_KTILE_FLOATS / 4u;
        for (uint32_t k_tile = 0u; k_tile < cols4; k_tile += kTile4) {
            const uint32_t tf4 = min(kTile4, cols4 - k_tile);
            qwen4_load_ktile_f4_cta(x_base4, cols4, k_tile, tf4, tc, sm4);
            __syncthreads();

            if (r < n_rows) {
                for (uint32_t i = lane; i < tf4; i += 32u) {
                    const float4 wv = __ldg(&w4[k_tile + i]);
                    a[0] += qwen4_dot_f4(wv, sm4[i]);
                    if (tc > 1u) a[1] += qwen4_dot_f4(wv, sm4[tf4 + i]);
                    if (tc > 2u) a[2] += qwen4_dot_f4(wv, sm4[2u * tf4 + i]);
                    if (tc > 3u) a[3] += qwen4_dot_f4(wv, sm4[3u * tf4 + i]);
                    if (tc > 4u) a[4] += qwen4_dot_f4(wv, sm4[4u * tf4 + i]);
                    if (tc > 5u) a[5] += qwen4_dot_f4(wv, sm4[5u * tf4 + i]);
                    if (tc > 6u) a[6] += qwen4_dot_f4(wv, sm4[6u * tf4 + i]);
                    if (tc > 7u) a[7] += qwen4_dot_f4(wv, sm4[7u * tf4 + i]);
                }
            }
            __syncthreads();
        }
    } else if (r < n_rows) {
        const float* wrow = w_f32 + static_cast<size_t>(r) * n_cols;
        for (uint32_t i = lane; i < n_cols; i += 32u) {
            const float wv = __ldg(&wrow[i]);
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                a[ti] = fmaf(wv, __ldg(&x[static_cast<size_t>(t_base + ti) * n_cols + i]), a[ti]);
            }
        }
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = warp_reduce_sum(a[ti]);
    }
    if (lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Routed MoE SwiGLU Kernels (256 experts, ZERO-I2F __hfma2 across all 4 qtypes)
// ---------------------------------------------------------------------------

// PX twin of qwen4_moe_dot_row_warp_h2: f32 activations in SMEM, exact integer weights.
__device__ __forceinline__ float qwen4_moe_dot_row_warp_px(
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    size_t row_idx,
    uint32_t cols,
    const float* __restrict__ xs,
    uint32_t lane
) {
    float acc = 0.0f;
    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += qwen4_px_dot_q4_k_halfwarp(
                qs + gi * 8u, sc_dm + gi, xs + b * 256u, sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += dot_q6_k_f32_halfwarp(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                reinterpret_cast<const float4*>(xs + b * 256u), sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint2* r_qs = reinterpret_cast<const uint2*>(p0) + row_blk * 4u;
        const __half* r_sc = reinterpret_cast<const __half*>(p1) + row_blk;
        const float4* xs4 = reinterpret_cast<const float4*>(xs);
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc = fmaf(__half2float(__ldg(&r_sc[b])),
                       qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * 2u], xs4[idx8 * 2u + 1u]), acc);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        for (uint32_t b = lane; b < nb; b += 32u) {
            const size_t gi = row_blk + b;
            acc += dot_cuda_q4_block_smem_f32(__ldg(&qs[gi]), __ldg(&scales[gi]), xs + b * 32u);
        }
    }
    return warp_reduce_sum(acc);
}

// Single-row warp dot for any of {Q4_K, Q6_K, Q8_0, Q4_0} against __half2 SMEM (zero I2F!).
__device__ __forceinline__ float qwen4_moe_dot_row_warp_h2(
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    size_t row_idx,
    uint32_t cols,
    const uint2* __restrict__ x_h2u2,
    uint32_t lane
) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h2u2);
    const __half2* x_h2 = reinterpret_cast<const __half2*>(x_h2u2);
    float acc = 0.0f;
    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += qwen4_dot_q4_k_h2_halfwarp(
                qs + gi * 8u, sc_dm + gi, x_u4 + b * 32u, sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += dot_q6_k_h2_halfwarp(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                x_h2u2 + b * 64u, sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint2* r_qs = reinterpret_cast<const uint2*>(p0) + row_blk * 4u;
        const __half* r_sc = reinterpret_cast<const __half*>(p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), x_u4[idx8]);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        for (uint32_t b = lane; b < nb; b += 32u) {
            const size_t gi = row_blk + b;
            acc += dot_cuda_q4_block_smem_h2(
                __ldg(&qs[gi]), __ldg(&scales[gi]), x_h2 + b * 16u
            );
        }
    }
    return warp_reduce_sum(acc);
}

// Accumulate 1..8 token dots for ONE K-tile [k_off .. k_off + tile_cols) in __half2 SMEM (zero I2F!).
__device__ __forceinline__ void qwen4_moe_accum_row_ktile_warp_h2(
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    size_t row_idx,
    uint32_t total_cols,
    uint32_t k_off,
    uint32_t tile_cols,
    const uint2* __restrict__ sm2, // [tc, tile_cols / 4] uint2 (= tile_cols halfs/tok)
    uint32_t tc,
    uint32_t lane,
    float a[8]
) {
    const uint32_t tf4 = tile_cols >> 2; // uint2 stride per token
    const uint32_t tu4 = tile_cols >> 3; // uint4 stride per token
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(sm2);

    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const uint32_t nb_tot = total_cols / 256u;
        const uint32_t b_off = k_off / 256u;
        const uint32_t tb = tile_cols / 256u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
            const size_t gi = row_blk + lb;
            __half2 w[8];
            float d1_x16, min1, d2_x16, min2;
            qwen4_unpack_q4_k_halfwarp_h2(
                qs + gi * 8u, sc_dm + gi, sub_lane, w, d1_x16, min1, d2_x16, min2
            );
            const uint32_t boff = lb * 32u;
            a[0] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + boff, sub_lane);
            if (tc > 1u) a[1] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + tu4 + boff, sub_lane);
            if (tc > 2u) a[2] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 2u * tu4 + boff, sub_lane);
            if (tc > 3u) a[3] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 3u * tu4 + boff, sub_lane);
            if (tc > 4u) a[4] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 4u * tu4 + boff, sub_lane);
            if (tc > 5u) a[5] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 5u * tu4 + boff, sub_lane);
            if (tc > 6u) a[6] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 6u * tu4 + boff, sub_lane);
            if (tc > 7u) a[7] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 7u * tu4 + boff, sub_lane);
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb_tot = total_cols / 256u;
        const uint32_t b_off = k_off / 256u;
        const uint32_t tb = tile_cols / 256u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        const uint32_t half_idx = sub_lane >> 3;
        const uint32_t k_v = sub_lane & 7u;
        for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
            const size_t gi = row_blk + lb;
            __half2 wh[8];
            float s0, s2, s4, s6;
            unpack_q6_k_halfwarp_h2(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u,
                sub_lane, wh, s0, s2, s4, s6
            );
            const float d = __half2float(__ldg(&d_arr[gi]));
            const uint32_t boff = lb * 64u + half_idx * 32u;
            a[0] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + boff, k_v), a[0]);
            if (tc > 1u) a[1] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + tf4 + boff, k_v), a[1]);
            if (tc > 2u) a[2] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 2u * tf4 + boff, k_v), a[2]);
            if (tc > 3u) a[3] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 3u * tf4 + boff, k_v), a[3]);
            if (tc > 4u) a[4] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 4u * tf4 + boff, k_v), a[4]);
            if (tc > 5u) a[5] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 5u * tf4 + boff, k_v), a[5]);
            if (tc > 6u) a[6] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 6u * tf4 + boff, k_v), a[6]);
            if (tc > 7u) a[7] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 7u * tf4 + boff, k_v), a[7]);
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb_tot = total_cols / 32u;
        const uint32_t b_off = k_off / 32u;
        const uint32_t tb = tile_cols / 32u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint2* r_qs = reinterpret_cast<const uint2*>(p0) + row_blk * 4u;
        const __half* r_sc = reinterpret_cast<const __half*>(p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        for (uint32_t lb = blk_lane; lb < tb; lb += 8u) {
            const uint32_t lidx = lb * 4u + sub;
            const uint2 q = __ldg(&r_qs[lidx]);
            const __half2 d2 = __half2half2(__ldg(&r_sc[lb]));
            const uint2 wa = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
            const uint2 wb = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
            Half2U32 w0, w1, w2, w3;
            w0.u32 = wa.x; w1.u32 = wa.y; w2.u32 = wb.x; w3.u32 = wb.y;
            a[0] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[lidx]);
            if (tc > 1u) a[1] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[tu4 + lidx]);
            if (tc > 2u) a[2] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[2u * tu4 + lidx]);
            if (tc > 3u) a[3] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[3u * tu4 + lidx]);
            if (tc > 4u) a[4] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[4u * tu4 + lidx]);
            if (tc > 5u) a[5] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[5u * tu4 + lidx]);
            if (tc > 6u) a[6] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[6u * tu4 + lidx]);
            if (tc > 7u) a[7] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[7u * tu4 + lidx]);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb_tot = total_cols / 32u;
        const uint32_t b_off = k_off / 32u;
        const uint32_t tb = tile_cols / 32u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        const __half2* sm_h2 = reinterpret_cast<const __half2*>(sm2);
        const uint32_t th2 = tile_cols >> 1;
        for (uint32_t lb = lane; lb < tb; lb += 32u) {
            const size_t gi = row_blk + lb;
            __half2 wh[16];
            unpack_cuda_q4_to_h2_16(__ldg(&qs[gi]), wh);
            const float d = __half2float(__ldg(&scales[gi]));
            const uint32_t boff = lb * 16u;
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                const uint4* x8 = reinterpret_cast<const uint4*>(sm_h2 + ti * th2 + boff);
                float acc_t = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint4 xv = x8[g];
                    Half2U32 h0, h1, h2, h3;
                    h0.u32 = xv.x; h1.u32 = xv.y; h2.u32 = xv.z; h3.u32 = xv.w;
                    const __half2 p0v = __hfma2(wh[g * 4 + 2], h2.h2, __hmul2(wh[g * 4 + 0], h0.h2));
                    const __half2 p1v = __hfma2(wh[g * 4 + 3], h3.h2, __hmul2(wh[g * 4 + 1], h1.h2));
                    const float2 f0 = __half22float2(p0v);
                    const float2 f1 = __half22float2(p1v);
                    acc_t += (f0.x + f0.y) + (f1.x + f1.y);
                }
                a[ti] = fmaf(d, acc_t, a[ti]);
            }
        }
    }
}

// Gate and up Q8_0 row dots of one warp in one loop: each iteration loads both rows' blocks, so the
// shared-expert warp waits on 8 rounds of loads instead of 16. Per lane, each accumulator sums the
// same terms in the same order as two qwen4_moe_dot_row_warp_h2 Q8_0 calls.
__device__ __forceinline__ void qwen4_dot2_q8_row_warp(
    const void* g_p0, const void* g_p1, const void* u_p0, const void* u_p1,
    size_t row_idx, uint32_t cols, const uint2* __restrict__ x_h2u2, uint32_t lane,
    float& g_out, float& u_out
) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h2u2);
    const uint32_t nb = cols / 32u;
    const size_t row_blk = row_idx * nb;
    const uint2* g_qs = reinterpret_cast<const uint2*>(g_p0) + row_blk * 4u;
    const __half* g_sc = reinterpret_cast<const __half*>(g_p1) + row_blk;
    const uint2* u_qs = reinterpret_cast<const uint2*>(u_p0) + row_blk * 4u;
    const __half* u_sc = reinterpret_cast<const __half*>(u_p1) + row_blk;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    float ag = 0.0f;
    float au = 0.0f;
#pragma unroll 4
    for (uint32_t b = blk_lane; b < nb; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 qg = __ldg(&g_qs[idx8]);
        const __half sg = __ldg(&g_sc[b]);
        const uint2 qu = __ldg(&u_qs[idx8]);
        const __half su = __ldg(&u_sc[b]);
        const uint4 xv = x_u4[idx8];
        ag += qwen4_dot_q8_x8_h2_u4(qg, sg, xv);
        au += qwen4_dot_q8_x8_h2_u4(qu, su, xv);
    }
    g_out = warp_reduce_sum(ag);
    u_out = warp_reduce_sum(au);
}

// PX twin of qwen4_dot2_q8_row_warp: per lane each accumulator sums the same terms in the same
// order as two qwen4_moe_dot_row_warp_px Q8_0 calls (f32 x in SMEM).
__device__ __forceinline__ void qwen4_dot2_q8_row_warp_px(
    const void* g_p0, const void* g_p1, const void* u_p0, const void* u_p1,
    size_t row_idx, uint32_t cols, const float* __restrict__ xs, uint32_t lane,
    float& g_out, float& u_out
) {
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    const uint32_t nb = cols / 32u;
    const size_t row_blk = row_idx * nb;
    const uint2* g_qs = reinterpret_cast<const uint2*>(g_p0) + row_blk * 4u;
    const __half* g_sc = reinterpret_cast<const __half*>(g_p1) + row_blk;
    const uint2* u_qs = reinterpret_cast<const uint2*>(u_p0) + row_blk * 4u;
    const __half* u_sc = reinterpret_cast<const __half*>(u_p1) + row_blk;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    float ag = 0.0f;
    float au = 0.0f;
#pragma unroll 4
    for (uint32_t b = blk_lane; b < nb; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 qg = __ldg(&g_qs[idx8]);
        const __half sg = __ldg(&g_sc[b]);
        const uint2 qu = __ldg(&u_qs[idx8]);
        const __half su = __ldg(&u_sc[b]);
        const float4 x0 = xs4[idx8 * 2u];
        const float4 x1 = xs4[idx8 * 2u + 1u];
        ag = fmaf(__half2float(sg), qwen4_px_dot8(qg, x0, x1), ag);
        au = fmaf(__half2float(su), qwen4_px_dot8(qu, x0, x1), au);
    }
    g_out = warp_reduce_sum(ag);
    u_out = warp_reduce_sum(au);
}

static bool qwen4_moe_sh2_enabled() {
    static const bool on = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_SH2");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

// Output rows per CTA of the direct MoE kernels (gate_up: 32 threads per row, down: 64). Each
// CTA stages the whole activation vector in SMEM, so more rows per CTA means less staging per
// row; the per-row arithmetic does not depend on it. LOOPY_QWEN4_MOE_ROWS8: 0 (default) = 4 rows
// always, 1 = 8 rows when n_tok >= 2, 2 = 8 rows always. 8 rows measured slower on MTP and
// batch 8/16 (job intB-g12), so it stays off.
static uint32_t qwen4_moe_direct_rows(uint32_t n_tok) {
    static const int mode = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_ROWS8");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return (mode >= 2 || (mode == 1 && n_tok >= 2u)) ? 8u : 4u;
}

// Direct 1..16-token MoE Gate + Up + SwiGLU kernel (grid.z = n_tok, 4 KiB __half2 SMEM, zero-I2F dual-Q4_K & Q8_0!).
// Eliminates Qwen4MoePlan + empty CTAs + slot_out roundtrip, and keeps n_tok=1..16 bit-identical!
template <bool SH2, bool PX>
__global__ void qwen4_moe_1tok_gate_up_swiglu_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter,
    // Optional fused shared expert (slot index top_k). sh_g_p0 == nullptr disables it.
    int sh_qtype, const void* sh_g_p0, const void* sh_g_p1, const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    constexpr bool px = PX;
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red[8];
    const bool has_sh = (sh_g_p0 != nullptr);
    const uint32_t slots = top_k + (has_sh ? 1u : 0u);
    const uint32_t t = blockIdx.z;
    const uint32_t local_slot = blockIdx.y;
    if (t >= n_tok || local_slot >= slots) return;
    const size_t global_slot = static_cast<size_t>(t) * slots + local_slot;

    if (px) {
        qwen4_load_f32_smem_cta(x + static_cast<size_t>(t) * d, d, qwen4_smem_f32);
    } else {
        qwen4_load_f32_to_h2_smem_cta(
            x + static_cast<size_t>(t) * d, d, reinterpret_cast<uint2*>(qwen4_smem_f32)
        );
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    if (has_sh && local_slot == top_k) {
        if (blockIdx.x == 0u) {
            // Shared-expert scalar gate: sigmoid(gate_inp . x) in FP32.
            const float* xt = x + static_cast<size_t>(t) * d;
            if (sh_gate_inp != nullptr) {
                // Threads 0..127 with stride 128 whatever the CTA width (4 or 8 warps), so the
                // gate has the same bits for every launch shape (warps 4..7 add exact zeros).
                float gdot = 0.0f;
                if (threadIdx.x < 128u) {
                    for (uint32_t i = threadIdx.x; i < d; i += 128u) gdot = fmaf(__ldg(&sh_gate_inp[i]), loopy_ld_act(&xt[i]), gdot);
                }
                gdot = block_reduce_sum(gdot, s_red);
                if (threadIdx.x == 0u) sh_gate_out[t] = qwen4_sigmoid_f32(gdot);
            } else if (threadIdx.x == 0u) {
                sh_gate_out[t] = 1.0f;
            }
        }
        if (r >= moe_ff) return;
        const uint2* sm2s = reinterpret_cast<const uint2*>(qwen4_smem_f32);
        float g_sh, u_sh;
        if (px) {
            if (SH2 && sh_qtype == LOOPY_QTYPE_Q8_0) {
                qwen4_dot2_q8_row_warp_px(sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, r, d, qwen4_smem_f32, lane, g_sh, u_sh);
            } else {
                g_sh = qwen4_moe_dot_row_warp_px(sh_qtype, sh_g_p0, sh_g_p1, nullptr, nullptr, r, d, qwen4_smem_f32, lane);
                u_sh = qwen4_moe_dot_row_warp_px(sh_qtype, sh_u_p0, sh_u_p1, nullptr, nullptr, r, d, qwen4_smem_f32, lane);
            }
        } else if (SH2 && sh_qtype == LOOPY_QTYPE_Q8_0) {
            qwen4_dot2_q8_row_warp(sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, r, d, sm2s, lane, g_sh, u_sh);
        } else {
            g_sh = qwen4_moe_dot_row_warp_h2(sh_qtype, sh_g_p0, sh_g_p1, nullptr, nullptr, r, d, sm2s, lane);
            u_sh = qwen4_moe_dot_row_warp_h2(sh_qtype, sh_u_p0, sh_u_p1, nullptr, nullptr, r, d, sm2s, lane);
        }
        if (lane == 0u) {
            slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_sh) * u_sh;
        }
        return;
    }
    if (r >= moe_ff) return;

    const int32_t exp_id = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + local_slot]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) {
        if (lane == 0u) {
            slot_inter[global_slot * moe_ff + r] = 0.0f;
        }
        return;
    }

    const uint2* sm2 = reinterpret_cast<const uint2*>(qwen4_smem_f32);
    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;

    float g_val = 0.0f;
    float u_val = 0.0f;

    if (px && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        // Gate and up in one loop; each accumulator matches qwen4_moe_dot_row_warp_px Q4_K.
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            float dg = 0.0f, du = 0.0f;
            qwen4_px_dot_q4_k_halfwarp_dual(
                g_qs + gi * 8u, g_sc_dm + gi,
                u_qs + gi * 8u, u_sc_dm + gi,
                qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
            acc_g += dg;
            acc_u += du;
        }
        g_val = warp_reduce_sum(acc_g);
        u_val = warp_reduce_sum(acc_u);
    } else if (px) {
        g_val = qwen4_moe_dot_row_warp_px(
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, qwen4_smem_f32, lane
        );
        u_val = qwen4_moe_dot_row_warp_px(
            up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, qwen4_smem_f32, lane
        );
    } else if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);

        const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        const uint32_t g_idx = sub_lane >> 2;
        const uint32_t c_idx = sub_lane & 3u;
        const uint32_t base_off = g_idx * 8u + c_idx;
        const uint32_t flip = (g_idx & 1u) << 2;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            const uint4* xb = sm_u4 + b * 32u;
            const uint4 va = xb[base_off + flip];
            const uint4 vb = xb[base_off + (4u - flip)];
            const uint4 xlo = flip ? vb : va;
            const uint4 xhi = flip ? va : vb;
            const float lo_sum = qwen4_sum_h2x4_u4(xlo);
            const float hi_sum = qwen4_sum_h2x4_u4(xhi);

            __half2 wg[8];
            float gd1, gmin1, gd2, gmin2;
            qwen4_unpack_q4_k_halfwarp_h2(
                g_qs + gi * 8u, g_sc_dm + gi, sub_lane, wg, gd1, gmin1, gd2, gmin2
            );
            acc_g += fmaf(gd1, qwen4_dot_h2x4_u4(wg[0], wg[1], wg[2], wg[3], xlo),
                     fmaf(-gmin1, lo_sum,
                     fmaf(gd2, qwen4_dot_h2x4_u4(wg[4], wg[5], wg[6], wg[7], xhi), -gmin2 * hi_sum)));

            __half2 wu[8];
            float ud1, umin1, ud2, umin2;
            qwen4_unpack_q4_k_halfwarp_h2(
                u_qs + gi * 8u, u_sc_dm + gi, sub_lane, wu, ud1, umin1, ud2, umin2
            );
            acc_u += fmaf(ud1, qwen4_dot_h2x4_u4(wu[0], wu[1], wu[2], wu[3], xlo),
                     fmaf(-umin1, lo_sum,
                     fmaf(ud2, qwen4_dot_h2x4_u4(wu[4], wu[5], wu[6], wu[7], xhi), -umin2 * hi_sum)));
        }
        g_val = warp_reduce_sum(acc_g);
        u_val = warp_reduce_sum(acc_u);
    } else {
        g_val = qwen4_moe_dot_row_warp_h2(
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, sm2, lane
        );
        u_val = qwen4_moe_dot_row_warp_h2(
            up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, sm2, lane
        );
    }

    if (lane == 0u) {
        slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_val) * u_val;
    }
}

// Gate_up kernel for the PX mode and LOOPY_QWEN4_MOE_SH2 setting.
static auto qwen4_moe_gate_up_kernel_for(int px) {
    const bool sh2 = qwen4_moe_sh2_enabled();
    return px ? (sh2 ? qwen4_moe_1tok_gate_up_swiglu_kernel<true, true> : qwen4_moe_1tok_gate_up_swiglu_kernel<false, true>)
              : (sh2 ? qwen4_moe_1tok_gate_up_swiglu_kernel<true, false> : qwen4_moe_1tok_gate_up_swiglu_kernel<false, false>);
}

// Direct 1..16-token MoE Down + Weighted Reduce across top_k experts (grid.y = n_tok, 8 KiB __half2 SMEM, zero-I2F!).
template <bool PX>
__global__ void qwen4_moe_1tok_down_reduce_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    // Optional fused shared expert down (slot top_k), weighted by sh_gate[t]. nullptr disables it.
    int sh_qtype, const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    constexpr bool px = PX;
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp[16];
    __shared__ float s_w[16];
    __shared__ float s_part[16];

    const bool has_sh = (sh_d_p0 != nullptr);
    const uint32_t slots = top_k + (has_sh ? 1u : 0u);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const int32_t* t_exp = topk_experts + static_cast<size_t>(t) * top_k;
    const float* t_w = topk_weights + static_cast<size_t>(t) * top_k;
    const uint32_t total_inter = slots * moe_ff;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp[threadIdx.x] = loopy_ld_act(&t_exp[threadIdx.x]);
        s_w[threadIdx.x] = loopy_ld_act(&t_w[threadIdx.x]);
    }
    if (px) {
        qwen4_load_f32_smem_cta(
            slot_inter + static_cast<size_t>(t) * total_inter, total_inter, qwen4_smem_f32
        );
    } else {
        qwen4_load_f32_to_h2_smem_cta(
            slot_inter + static_cast<size_t>(t) * total_inter,
            total_inter,
            reinterpret_cast<uint2*>(qwen4_smem_f32)
        );
    }
    __syncthreads();
    const float* inter_f = qwen4_smem_f32;
    const float4* inter_f4 = reinterpret_cast<const float4*>(qwen4_smem_f32);

    const uint2* inter_u2 = reinterpret_cast<const uint2*>(qwen4_smem_f32);
    const uint4* inter_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const __half2* inter_h2 = reinterpret_cast<const __half2*>(qwen4_smem_f32);

    // 64 threads per output row; blockDim.x = 256 (4 rows) or 512 (8 rows), same per-row math.
    const uint32_t rows_per_cta = blockDim.x >> 6;
    const uint32_t row_in_cta = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row_base = blockIdx.x * rows_per_cta;
    const uint32_t r = row_base + row_in_cta;

    float acc = 0.0f;
    if (r < d) {
        if (down_qtype == LOOPY_QTYPE_Q4_K) {
            (void)down_p2;
            const uint32_t nb = moe_ff / 256u;
            const uint32_t total_sb = top_k * nb;
            const uint32_t hw = row_tid >> 4;
            const uint32_t sub_lane = row_tid & 15u;
            const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
            const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);

            for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                const float v = px
                    ? qwen4_px_dot_q4_k_halfwarp(
                        qs + gi * 8u, sc_dm + gi,
                        inter_f + (static_cast<size_t>(slot) * nb + b) * 256u, sub_lane)
                    : qwen4_dot_q4_k_h2_halfwarp(
                        qs + gi * 8u, sc_dm + gi,
                        inter_u4 + (static_cast<size_t>(slot) * nb + b) * 32u, sub_lane);
                acc = fmaf(w_s, v, acc);
            }
        } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
            const uint32_t nb = moe_ff / 256u;
            const uint32_t total_sb = top_k * nb;
            const uint32_t hw = row_tid >> 4;
            const uint32_t sub_lane = row_tid & 15u;
            const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
            const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
            const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
            const __half* d_arr = reinterpret_cast<const __half*>(down_p3);

            for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                const float v = px
                    ? dot_q6_k_f32_halfwarp(
                        ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                        inter_f4 + (static_cast<size_t>(slot) * nb + b) * 64u, sub_lane)
                    : dot_q6_k_h2_halfwarp(
                        ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                        inter_u2 + (static_cast<size_t>(slot) * nb + b) * 64u, sub_lane);
                acc = fmaf(w_s, v, acc);
            }
        } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint32_t total_b = top_k * nb;
            const uint32_t blk_lane = row_tid >> 2;
            const uint32_t sub = row_tid & 3u;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
            const __half* scales = reinterpret_cast<const __half*>(down_p1);

            for (uint32_t flat = blk_lane; flat < total_b; flat += 16u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                const size_t xi = (static_cast<size_t>(slot) * nb + b) * 4u + sub;
                const float v = px
                    ? __half2float(__ldg(&scales[gi])) * qwen4_px_dot8(
                        __ldg(&w_u2[gi * 4u + sub]), inter_f4[xi * 2u], inter_f4[xi * 2u + 1u])
                    : qwen4_dot_q8_x8_h2_u4(
                        __ldg(&w_u2[gi * 4u + sub]), __ldg(&scales[gi]), inter_u4[xi]);
                acc = fmaf(w_s, v, acc);
            }
        } else if (down_qtype == LOOPY_QTYPE_Q4_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint32_t total_b = top_k * nb;
            const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
            const __half* scales = reinterpret_cast<const __half*>(down_p1);

            for (uint32_t flat = row_tid; flat < total_b; flat += 64u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                const float v = px
                    ? dot_cuda_q4_block_smem_f32(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_f + (static_cast<size_t>(slot) * nb + b) * 32u)
                    : dot_cuda_q4_block_smem_h2(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_h2 + (static_cast<size_t>(slot) * nb + b) * 16u);
                acc = fmaf(w_s, v, acc);
            }
        }
    }

    if (has_sh && r < d) {
        const float w_sh = loopy_ld_act(&sh_gate[t]);
        if (sh_qtype == LOOPY_QTYPE_Q8_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint32_t blk_lane = row_tid >> 2;
            const uint32_t sub = row_tid & 3u;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
            for (uint32_t b = blk_lane; b < nb; b += 16u) {
                const size_t gi = static_cast<size_t>(r) * nb + b;
                const size_t xi = (static_cast<size_t>(top_k) * nb + b) * 4u + sub;
                const float v = px
                    ? __half2float(__ldg(&scales[gi])) * qwen4_px_dot8(
                        __ldg(&w_u2[gi * 4u + sub]), inter_f4[xi * 2u], inter_f4[xi * 2u + 1u])
                    : qwen4_dot_q8_x8_h2_u4(
                        __ldg(&w_u2[gi * 4u + sub]), __ldg(&scales[gi]), inter_u4[xi]);
                acc = fmaf(w_sh, v, acc);
            }
        } else if (sh_qtype == LOOPY_QTYPE_Q4_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint4* qs = reinterpret_cast<const uint4*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
            for (uint32_t b = row_tid; b < nb; b += 64u) {
                const size_t gi = static_cast<size_t>(r) * nb + b;
                const float v = px
                    ? dot_cuda_q4_block_smem_f32(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_f + (static_cast<size_t>(top_k) * nb + b) * 32u)
                    : dot_cuda_q4_block_smem_h2(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_h2 + (static_cast<size_t>(top_k) * nb + b) * 16u);
                acc = fmaf(w_sh, v, acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        s_part[warp] = acc;
    }
    __syncthreads();

    if (threadIdx.x < rows_per_cta) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
            moe_out[static_cast<size_t>(t) * d + out_r] =
                s_part[threadIdx.x * 2u] + s_part[threadIdx.x * 2u + 1u];
        }
    }
}

// 2-token (MTP verify) PX MoE Gate+Up+SwiGLU:
// - CTAs 0..row_tiles-1: fused shared-expert (Q8_0) across t=0 and t=1 with split SMEM
//   (zero bank conflicts, reads sh_g/sh_u weights once for both tokens: -89.1 MB DRAM/step).
// - CTAs row_tiles..row_tiles+2*top_k*row_tiles-1: routed slots ordered ((slot*row_tiles+rt)*2 + t)
//   for L2 reuse when adjacent tokens hit shared experts, dual Q4_K dot.
__global__ void __launch_bounds__(128) qwen4_moe_t2_gate_up_swiglu_px_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter,
    const void* sh_g_p0, const void* sh_g_p1, const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    const uint32_t slots = top_k + 1u;
    const uint32_t row_tiles = (moe_ff + 3u) >> 2;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t bid = blockIdx.x;

    if (bid < row_tiles) {
        const uint32_t r = bid * 4u + warp;
        const uint32_t d4 = d >> 2;
        const uint32_t d8 = d >> 3;
        float4* sh_x0 = reinterpret_cast<float4*>(qwen4_smem_f32);
        float4* sh_x1 = sh_x0 + d4;
        const float4* gx0 = reinterpret_cast<const float4*>(x);
        const float4* gx1 = reinterpret_cast<const float4*>(x + d);
        for (uint32_t j = threadIdx.x; j < d4; j += 128u) {
            const uint32_t dst_j = (j & 1u) * d8 + (j >> 1);
            sh_x0[dst_j] = loopy_ld_act(&gx0[j]);
            sh_x1[dst_j] = loopy_ld_act(&gx1[j]);
        }
        if (bid == 0u) {
            if (sh_gate_inp != nullptr) {
                float gdot0 = 0.0f;
                float gdot1 = 0.0f;
                for (uint32_t i = threadIdx.x; i < d; i += 128u) {
                    const float w = __ldg(&sh_gate_inp[i]);
                    gdot0 = fmaf(w, loopy_ld_act(&x[i]), gdot0);
                    gdot1 = fmaf(w, loopy_ld_act(&x[d + i]), gdot1);
                }
                gdot0 = block_reduce_sum(gdot0, s_red0);
                gdot1 = block_reduce_sum(gdot1, s_red1);
                if (threadIdx.x == 0u) {
                    sh_gate_out[0] = qwen4_sigmoid_f32(gdot0);
                    sh_gate_out[1] = qwen4_sigmoid_f32(gdot1);
                }
            } else if (threadIdx.x == 0u) {
                sh_gate_out[0] = 1.0f;
                sh_gate_out[1] = 1.0f;
            }
        }
        __syncthreads();
        if (r >= moe_ff) return;

        const uint32_t nb = d / 32u;
        const size_t row_blk = static_cast<size_t>(r) * nb;
        const uint2* g_qs = reinterpret_cast<const uint2*>(sh_g_p0) + row_blk * 4u;
        const __half* g_sc = reinterpret_cast<const __half*>(sh_g_p1) + row_blk;
        const uint2* u_qs = reinterpret_cast<const uint2*>(sh_u_p0) + row_blk * 4u;
        const __half* u_sc = reinterpret_cast<const __half*>(sh_u_p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
#pragma unroll 4
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float wg[8], wu[8];
            qwen4_px_w8(__ldg(&g_qs[idx8]), wg);
            const float dsg = __half2float(__ldg(&g_sc[b]));
            qwen4_px_w8(__ldg(&u_qs[idx8]), wu);
            const float dsu = __half2float(__ldg(&u_sc[b]));

            const float4 x0a = sh_x0[idx8], x0b = sh_x0[d8 + idx8];
            const float4 x1a = sh_x1[idx8], x1b = sh_x1[d8 + idx8];
            ag0 = fmaf(dsg, qwen4_px_dot8_w(wg, x0a, x0b), ag0);
            au0 = fmaf(dsu, qwen4_px_dot8_w(wu, x0a, x0b), au0);
            ag1 = fmaf(dsg, qwen4_px_dot8_w(wg, x1a, x1b), ag1);
            au1 = fmaf(dsu, qwen4_px_dot8_w(wu, x1a, x1b), au1);
        }
        ag0 = warp_reduce_sum(ag0);
        au0 = warp_reduce_sum(au0);
        ag1 = warp_reduce_sum(ag1);
        au1 = warp_reduce_sum(au1);
        if (lane == 0u) {
            slot_inter[static_cast<size_t>(top_k) * moe_ff + r] = qwen4_silu_f32(ag0) * au0;
            slot_inter[static_cast<size_t>(slots + top_k) * moe_ff + r] = qwen4_silu_f32(ag1) * au1;
        }
        return;
    }

    const uint32_t rem = bid - row_tiles;
    const uint32_t pair = rem >> 1;
    const uint32_t t = rem & 1u;
    const uint32_t local_slot = pair / row_tiles;
    const uint32_t rt = pair - local_slot * row_tiles;
    if (local_slot >= top_k) return;
    const uint32_t r = rt * 4u + warp;

    qwen4_load_f32_smem_cta(x + static_cast<size_t>(t) * d, d, qwen4_smem_f32);
    __syncthreads();
    if (r >= moe_ff) return;

    const size_t global_slot = static_cast<size_t>(t) * slots + local_slot;
    const int32_t exp_id = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + local_slot]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) {
        if (lane == 0u) slot_inter[global_slot * moe_ff + r] = 0.0f;
        return;
    }
    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
    float g_val = 0.0f, u_val = 0.0f;
    if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            float dg = 0.0f, du = 0.0f;
            qwen4_px_dot_q4_k_halfwarp_dual(
                g_qs + gi * 8u, g_sc_dm + gi,
                u_qs + gi * 8u, u_sc_dm + gi,
                qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
            acc_g += dg;
            acc_u += du;
        }
        g_val = warp_reduce_sum(acc_g);
        u_val = warp_reduce_sum(acc_u);
    } else {
        g_val = qwen4_moe_dot_row_warp_px(gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, qwen4_smem_f32, lane);
        u_val = qwen4_moe_dot_row_warp_px(up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, qwen4_smem_f32, lane);
    }
    if (lane == 0u) {
        slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_val) * u_val;
    }
}

__device__ __forceinline__ float qwen4_moe_down_routed_px_acc(
    uint32_t r,
    uint32_t row_tid,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const int32_t s_exp[16],
    const float s_w[16],
    const int32_t* __restrict__ t_exp,
    const float* __restrict__ t_w,
    const float* __restrict__ rt_sm,
    int down_qtype,
    const void* down_p0,
    const void* down_p1,
    const void* down_p2,
    const void* down_p3
) {
    float acc = 0.0f;
    if (down_qtype == LOOPY_QTYPE_Q4_K) {
        (void)down_p2;
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = row_tid >> 4;
        const uint32_t sub_lane = row_tid & 15u;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
        for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, qwen4_px_dot_q4_k_halfwarp(
                qs + gi * 8u, sc_dm + gi,
                rt_sm + (static_cast<size_t>(slot) * nb + b) * 256u, sub_lane), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = row_tid >> 4;
        const uint32_t sub_lane = row_tid & 15u;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
        const __half* d_arr = reinterpret_cast<const __half*>(down_p3);
        const float4* rt_f4 = reinterpret_cast<const float4*>(rt_sm);
        for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, dot_q6_k_f32_halfwarp(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                rt_f4 + (static_cast<size_t>(slot) * nb + b) * 64u, sub_lane), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        const float4* rt_f4 = reinterpret_cast<const float4*>(rt_sm);
        for (uint32_t flat = blk_lane; flat < total_b; flat += 16u) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            const size_t xi = (static_cast<size_t>(slot) * nb + b) * 4u + sub;
            acc = fmaf(w_s, __half2float(__ldg(&scales[gi])) * qwen4_px_dot8(
                __ldg(&w_u2[gi * 4u + sub]), rt_f4[xi * 2u], rt_f4[xi * 2u + 1u]), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        for (uint32_t flat = row_tid; flat < total_b; flat += 64u) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, dot_cuda_q4_block_smem_f32(
                __ldg(&qs[gi]), __ldg(&scales[gi]),
                rt_sm + (static_cast<size_t>(slot) * nb + b) * 32u), acc);
        }
    }
    return acc;
}

// 2-token (MTP verify) 1-wave PX MoE Down+Reduce (512 CTAs x 256 thr, 20 KiB SMEM -> 850 slots -> 1 wave!).
// Stages sh_inter[0..1] once in split SMEM, loops t=0 then t=1 routed experts reusing 16 KiB SMEM,
// and loads Q8_0 sh_d weights ONCE across both tokens (-44.6 MB/step DRAM). Bit-identical!
__global__ void __launch_bounds__(256) qwen4_moe_t2_down_reduce_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp0[16];
    __shared__ int32_t s_exp1[16];
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ float s_sh[2];
    __shared__ float s_part0[8];
    __shared__ float s_part1[8];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    const int32_t* t_exp0 = topk_experts;
    const int32_t* t_exp1 = topk_experts + top_k;
    const float* t_w0 = topk_weights;
    const float* t_w1 = topk_weights + top_k;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp0[threadIdx.x] = loopy_ld_act(&t_exp0[threadIdx.x]);
        s_w0[threadIdx.x] = loopy_ld_act(&t_w0[threadIdx.x]);
        s_exp1[threadIdx.x] = loopy_ld_act(&t_exp1[threadIdx.x]);
        s_w1[threadIdx.x] = loopy_ld_act(&t_w1[threadIdx.x]);
    }
    if (threadIdx.x < 2u) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }

    float4* sh_xf0 = reinterpret_cast<float4*>(qwen4_smem_f32);
    float4* sh_xf1 = sh_xf0 + (moe_ff >> 2);
    float* rt_sm = qwen4_smem_f32 + 2u * moe_ff;
    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    const float4* g_sh0 = reinterpret_cast<const float4*>(slot_inter + static_cast<size_t>(top_k) * moe_ff);
    const float4* g_sh1 = reinterpret_cast<const float4*>(slot_inter + tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
    for (uint32_t j = threadIdx.x; j < m4; j += 256u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
        sh_xf0[dst_j] = loopy_ld_act(&g_sh0[j]);
        sh_xf1[dst_j] = loopy_ld_act(&g_sh1[j]);
    }
    qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm);
    __syncthreads();

    const uint32_t row_base = blockIdx.x * 4u;
    const uint32_t row_in_cta = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = row_base + row_in_cta;

    float acc0 = 0.0f;
    if (r < d) {
        acc0 = qwen4_moe_down_routed_px_acc(
            r, row_tid, top_k, n_experts, d, moe_ff, s_exp0, s_w0, t_exp0, t_w0,
            rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);
    }
    __syncthreads();

    qwen4_load_f32_smem_cta(slot_inter + tok_inter_stride, top_k * moe_ff, rt_sm);
    __syncthreads();

    float acc1 = 0.0f;
    if (r < d) {
        acc1 = qwen4_moe_down_routed_px_acc(
            r, row_tid, top_k, n_experts, d, moe_ff, s_exp1, s_w1, t_exp1, t_w1,
            rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);

        const float w_sh0 = s_sh[0];
        const float w_sh1 = s_sh[1];
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 16u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            float w[8];
            qwen4_px_w8(__ldg(&w_u2[gi * 4u + sub]), w);
            const float dsc = __half2float(__ldg(&scales[gi]));
            const float v0 = dsc * qwen4_px_dot8_w(w, sh_xf0[idx8], sh_xf0[m8 + idx8]);
            const float v1 = dsc * qwen4_px_dot8_w(w, sh_xf1[idx8], sh_xf1[m8 + idx8]);
            acc0 = fmaf(w_sh0, v0, acc0);
            acc1 = fmaf(w_sh1, v1, acc1);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0u) {
        s_part0[warp] = acc0;
        s_part1[warp] = acc1;
    }
    __syncthreads();

    if (threadIdx.x < 4u) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
            moe_out[out_r] = s_part0[threadIdx.x * 2u] + s_part0[threadIdx.x * 2u + 1u];
            moe_out[d + out_r] = s_part1[threadIdx.x * 2u] + s_part1[threadIdx.x * 2u + 1u];
        }
    }
}


// GPU-side plan builder for up to 256 experts x 16384 pairs (100% CUDA-Graph-safe).
__global__ void qwen4_moe_build_plan_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    Qwen4MoePlan* __restrict__ plan
) {
    __shared__ int32_t s_counts[QWEN4_MOE_MAX_EXPERTS];
    __shared__ int32_t s_cursor[QWEN4_MOE_MAX_EXPERTS];

    const uint32_t tid = threadIdx.x;
    const uint32_t total_slots = n_tok * top_k;
    if (tid < QWEN4_MOE_MAX_EXPERTS) {
        s_counts[tid] = 0;
        s_cursor[tid] = 0;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += blockDim.x) {
        const int32_t e = topk_experts[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts && e < QWEN4_MOE_MAX_EXPERTS) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t n_act = 0;
        int32_t off = 0;
        const uint32_t lim = (n_experts < QWEN4_MOE_MAX_EXPERTS) ? n_experts : QWEN4_MOE_MAX_EXPERTS;
        for (uint32_t e = 0; e < lim; ++e) {
            const int32_t cnt = s_counts[e];
            if (cnt > 0) {
                plan->active_expert_ids[n_act] = static_cast<int32_t>(e);
                plan->expert_offsets[n_act] = off;
                s_cursor[e] = off;
                off += cnt;
                n_act += 1;
            }
        }
        plan->expert_offsets[n_act] = off;
        plan->n_active_experts = n_act;
        plan->total_pairs = off;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += blockDim.x) {
        const int32_t e = topk_experts[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts && e < QWEN4_MOE_MAX_EXPERTS) {
            const int32_t pos = atomicAdd(&s_cursor[e], 1);
            if (pos < QWEN4_MOE_MAX_PAIRS) {
                plan->pair_token_idx[pos] = static_cast<int32_t>(idx / top_k);
                plan->pair_slot_idx[pos] = static_cast<int32_t>(idx);
                plan->pair_weights[pos] = topk_weights[idx];
            }
        }
    }
}

// Grouped multi-token MoE Gate + Up + SwiGLU (8-pair K-tiled, 4-8 KiB __half2 SMEM, zero-I2F, CUDA-Graph-safe).
__global__ void qwen4_moe_ntok_gate_up_swiglu_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter
) {
    extern __shared__ float qwen4_smem_f32[];
    const int32_t ae = static_cast<int32_t>(blockIdx.y);
    if (ae >= plan->n_active_experts) return;

    const int32_t exp_id = plan->active_expert_ids[ae];
    const int32_t p_start = plan->expert_offsets[ae];
    const int32_t p_end = plan->expert_offsets[ae + 1];
    if (p_start >= p_end) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
    const uint32_t d4 = d >> 2;
    const float4* x4_all = reinterpret_cast<const float4*>(x);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    for (int32_t p = p_start; p < p_end; p += 8) {
        const uint32_t tc = static_cast<uint32_t>((p_end - p < 8) ? (p_end - p) : 8);
        int32_t toks[8];
        int32_t slots[8];
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            toks[ti] = plan->pair_token_idx[p + static_cast<int32_t>(ti)];
            slots[ti] = plan->pair_slot_idx[p + static_cast<int32_t>(ti)];
        }

        float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t k_off = 0u; k_off < d; k_off += QWEN4_KTILE_FLOATS) {
            const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, d - k_off);
            const uint32_t tf4 = tile_cols >> 2;
            const uint32_t k_off4 = k_off >> 2;
            const uint32_t tot = tc * tf4;
            for (uint32_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
                const uint32_t ti = idx / tf4;
                const uint32_t col = idx - ti * tf4;
                const float4 v = __ldg(&x4_all[static_cast<size_t>(toks[ti]) * d4 + k_off4 + col]);
                Half2U32 a, b;
                a.h2 = __floats2half2_rn(v.x, v.y);
                b.h2 = __floats2half2_rn(v.z, v.w);
                sm2[idx] = make_uint2(a.u32, b.u32);
            }
            __syncthreads();

            if (r < moe_ff) {
                qwen4_moe_accum_row_ktile_warp_h2(
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    exp_row, d, k_off, tile_cols, sm2, tc, lane, g
                );
                qwen4_moe_accum_row_ktile_warp_h2(
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    exp_row, d, k_off, tile_cols, sm2, tc, lane, u
                );
            }
            __syncthreads();
        }

        if (r < moe_ff) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                g[ti] = warp_reduce_sum(g[ti]);
                u[ti] = warp_reduce_sum(u[ti]);
            }
            if (lane == 0u) {
                for (uint32_t ti = 0u; ti < tc; ++ti) {
                    slot_inter[static_cast<size_t>(slots[ti]) * moe_ff + r] = qwen4_silu_f32(g[ti]) * u[ti];
                }
            }
        }
    }
}

// Grouped multi-token MoE Down projection -> slot_out [n_tok * top_k, d] (8 warps/CTA, 4-8 KiB __half2 SMEM, zero-I2F).
__global__ void qwen4_moe_ntok_down_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ slot_out
) {
    extern __shared__ float qwen4_smem_f32[];
    const int32_t ae = static_cast<int32_t>(blockIdx.y);
    if (ae >= plan->n_active_experts) return;

    const int32_t exp_id = plan->active_expert_ids[ae];
    const int32_t p_start = plan->expert_offsets[ae];
    const int32_t p_end = plan->expert_offsets[ae + 1];
    if (p_start >= p_end) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    const size_t exp_row = static_cast<size_t>(exp_id) * d + r;
    const uint32_t ff4 = moe_ff >> 2;
    const float4* inter4_all = reinterpret_cast<const float4*>(slot_inter);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    for (int32_t p = p_start; p < p_end; p += 8) {
        const uint32_t tc = static_cast<uint32_t>((p_end - p < 8) ? (p_end - p) : 8);
        int32_t slots[8];
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            slots[ti] = plan->pair_slot_idx[p + static_cast<int32_t>(ti)];
        }

        float dn[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t k_off = 0u; k_off < moe_ff; k_off += QWEN4_KTILE_FLOATS) {
            const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, moe_ff - k_off);
            const uint32_t tf4 = tile_cols >> 2;
            const uint32_t k_off4 = k_off >> 2;
            const uint32_t tot = tc * tf4;
            for (uint32_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
                const uint32_t ti = idx / tf4;
                const uint32_t col = idx - ti * tf4;
                const float4 v = __ldg(&inter4_all[static_cast<size_t>(slots[ti]) * ff4 + k_off4 + col]);
                Half2U32 a, b;
                a.h2 = __floats2half2_rn(v.x, v.y);
                b.h2 = __floats2half2_rn(v.z, v.w);
                sm2[idx] = make_uint2(a.u32, b.u32);
            }
            __syncthreads();

            if (r < d) {
                qwen4_moe_accum_row_ktile_warp_h2(
                    down_qtype, down_p0, down_p1, down_p2, down_p3,
                    exp_row, moe_ff, k_off, tile_cols, sm2, tc, lane, dn
                );
            }
            __syncthreads();
        }

        if (r < d) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                dn[ti] = warp_reduce_sum(dn[ti]);
            }
            if (lane == 0u) {
                for (uint32_t ti = 0u; ti < tc; ++ti) {
                    slot_out[static_cast<size_t>(slots[ti]) * d + r] = dn[ti];
                }
            }
        }
    }
}

// Deterministic weighted reduction from slot_out [n_tok * top_k, d] -> moe_out [n_tok, d].
__global__ void qwen4_moe_scatter_reduce_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    const float* __restrict__ slot_out,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    float* __restrict__ moe_out
) {
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= d4) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t k = 0; k < top_k; ++k) {
            const size_t slot = static_cast<size_t>(t) * top_k + k;
            const int32_t e = topk_experts[slot];
            if (e < 0 || static_cast<uint32_t>(e) >= n_experts) continue;
            const float w = topk_weights[slot];
            const float4 v = __ldg(&reinterpret_cast<const float4*>(slot_out + slot * d)[idx4]);
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        reinterpret_cast<float4*>(moe_out + static_cast<size_t>(t) * d)[idx4] = acc;
        return;
    }

    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        const size_t slot = static_cast<size_t>(t) * top_k + k;
        const int32_t e = topk_experts[slot];
        if (e < 0 || static_cast<uint32_t>(e) >= n_experts) continue;
        acc = fmaf(topk_weights[slot], __ldg(&slot_out[slot * d + c]), acc);
    }
    moe_out[static_cast<size_t>(t) * d + c] = acc;
}

// --- L2-Resident Fused-Chunk cuBLAS MoE Helpers (Zero-I2F Dequant!) ---

__global__ void qwen4_moe_gather_x_to_f16_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    const float* __restrict__ x,
    uint32_t d,
    __half* __restrict__ x_grp_f16
) {
    const int32_t p = static_cast<int32_t>(blockIdx.y);
    if (p >= plan->total_pairs) return;
    const int32_t tok = plan->pair_token_idx[p];
    const uint32_t d4 = d >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * d);
    uint2* dst2 = reinterpret_cast<uint2*>(x_grp_f16 + static_cast<size_t>(p) * d);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < d4; i += gridDim.x * blockDim.x) {
        const float4 v = __ldg(&src4[i]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        dst2[i] = make_uint2(h0.u32, h1.u32);
    }
}

__global__ void qwen4_moe_dequant_chunk_mat_to_f16_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t c_start,
    uint32_t c_len,
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    uint32_t rows,
    uint32_t cols,
    __half* __restrict__ dst_f16,
    size_t dst_expert_stride_elems,
    size_t dst_expert_offset_elems
) {
    const uint32_t c = blockIdx.y;
    if (c >= c_len) return;
    const size_t exp_id = static_cast<size_t>(plan->active_expert_ids[c_start + c]);
    __half* exp_dst = dst_f16 + static_cast<size_t>(c) * dst_expert_stride_elems + dst_expert_offset_elems;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const size_t blocks_per_mat = static_cast<size_t>(rows) * (cols / 256u);
        const size_t blk = tid >> 4;
        if (blk >= blocks_per_mat) return;
        const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
        const uint32_t g = sub_lane >> 2;
        const uint32_t col_c = sub_lane & 3u;
        const size_t src_blk = exp_id * blocks_per_mat + blk;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4 scdm = __ldg(reinterpret_cast<const uint4*>(p1) + src_blk);
        const uint2 qpair = __ldg(&reinterpret_cast<const uint2*>(qs + src_blk * 8u)[sub_lane]);
        Half2U32 dm_u;
        dm_u.u32 = scdm.w;
        float d1, min1, d2, min2;
        qwen4_unpack_q4_k_group_scales(
            scdm.x, scdm.y, scdm.z, g, dm_u.h2, d1, min1, d2, min2
        );
        const __half2 d1_h2 = __floats2half2_rn(d1, d1);
        const __half2 nm1_h2 = __floats2half2_rn(-min1, -min1);
        const __half2 d2_h2 = __floats2half2_rn(d2, d2);
        const __half2 nm2_h2 = __floats2half2_rn(-min2, -min2);

        const uint2 lo0 = qwen4_pack_u4x4_f16(qpair.x & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 lo1 = qwen4_pack_u4x4_f16(qpair.y & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 hi0 = qwen4_pack_u4x4_f16((qpair.x >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
        const uint2 hi1 = qwen4_pack_u4x4_f16((qpair.y >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);

        uint4* dst_u4 = reinterpret_cast<uint4*>(exp_dst);
        const size_t base = blk * 32u + static_cast<size_t>(g) * 8u + col_c;
        dst_u4[base]      = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
        dst_u4[base + 4u] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const size_t blocks_per_mat = static_cast<size_t>(rows) * (cols / 256u);
        const size_t blk = tid >> 4;
        if (blk >= blocks_per_mat) return;
        const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
        const uint32_t half_idx = sub_lane >> 3;
        const uint32_t k = sub_lane & 7u;
        const size_t src_blk = exp_id * blocks_per_mat + blk;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);

        __half2 w[8];
        float s0, s2, s4, s6;
        unpack_q6_k_halfwarp_h2(
            ql + src_blk * 128u, qh + src_blk * 64u, sc + src_blk * 16u,
            sub_lane, w, s0, s2, s4, s6
        );
        const float d = __half2float(__ldg(&d_arr[src_blk]));
        const __half2 ds0 = __floats2half2_rn(d * s0, d * s0);
        const __half2 ds2 = __floats2half2_rn(d * s2, d * s2);
        const __half2 ds4 = __floats2half2_rn(d * s4, d * s4);
        const __half2 ds6 = __floats2half2_rn(d * s6, d * s6);
        uint2* dst_u2 = reinterpret_cast<uint2*>(exp_dst);
        const size_t base = blk * 64u + static_cast<size_t>(half_idx) * 32u + k;
        Half2U32 a, b;
        a.h2 = __hmul2(w[0], ds0); b.h2 = __hmul2(w[1], ds0); dst_u2[base]       = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(w[2], ds2); b.h2 = __hmul2(w[3], ds2); dst_u2[base + 8u]  = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(w[4], ds4); b.h2 = __hmul2(w[5], ds4); dst_u2[base + 16u] = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(w[6], ds6); b.h2 = __hmul2(w[7], ds6); dst_u2[base + 24u] = make_uint2(a.u32, b.u32);
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const size_t u4_per_mat = static_cast<size_t>(rows) * (cols / 16u);
        if (tid >= u4_per_mat) return;
        const size_t src_u4 = exp_id * u4_per_mat + tid;
        const size_t src_blk = src_u4 >> 1;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        const __half2 d2 = __half2half2(__ldg(&scales[src_blk]));
        const uint4 q = __ldg(&qs[src_u4]);
        const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
        const uint2 b = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
        const uint2 cv = qwen4_s8x4_to_h2u2_scaled(q.z, d2);
        const uint2 e = qwen4_s8x4_to_h2u2_scaled(q.w, d2);
        uint4* dst_u4 = reinterpret_cast<uint4*>(exp_dst);
        dst_u4[tid * 2u]      = make_uint4(a.x, a.y, b.x, b.y);
        dst_u4[tid * 2u + 1u] = make_uint4(cv.x, cv.y, e.x, e.y);
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const size_t words_per_mat = static_cast<size_t>(rows) * (cols / 8u);
        if (tid >= words_per_mat) return;
        const size_t src_word = exp_id * words_per_mat + tid;
        const size_t src_blk = src_word >> 2;
        const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        const uint32_t word = __ldg(&qs_u32[src_word]);
        const __half2 d2 = __half2half2(__ldg(&scales[src_blk]));
        Half2U32 h0, h1, h2, h3;
        h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
        h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
        h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
        h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
        reinterpret_cast<uint4*>(exp_dst)[tid] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
    }
}

__global__ void qwen4_moe_swiglu_f32_to_f16_kernel(
    const float* __restrict__ gu_f32,
    uint32_t n_pairs,
    uint32_t moe_ff,
    __half* __restrict__ inter_f16
) {
    const size_t total = static_cast<size_t>(n_pairs) * moe_ff;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t p = idx / moe_ff;
    const size_t col = idx - p * moe_ff;
    const float* row = gu_f32 + p * (static_cast<size_t>(moe_ff) * 2u);
    const float g = __ldg(&row[col]);
    const float u = __ldg(&row[moe_ff + col]);
    inter_f16[idx] = __float2half_rn(qwen4_silu_f32(g) * u);
}

__global__ void qwen4_moe_scatter_chunk_to_slot_out_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t p_base,
    uint32_t n_chunk_pairs,
    uint32_t d,
    const float* __restrict__ chunk_down_f32,
    float* __restrict__ slot_out
) {
    const uint32_t lp = blockIdx.y;
    if (lp >= n_chunk_pairs) return;
    const int32_t sl = plan->pair_slot_idx[p_base + lp];
    const uint32_t d4 = d >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(chunk_down_f32 + static_cast<size_t>(lp) * d);
    float4* dst4 = reinterpret_cast<float4*>(slot_out + static_cast<size_t>(sl) * d);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < d4; i += gridDim.x * blockDim.x) {
        dst4[i] = __ldg(&src4[i]);
    }
}

// ---------------------------------------------------------------------------
// 6. Fused Shared Expert SwiGLU + Scalar Sigmoid Gate + Accumulate (Zero-I2F, 8-Token Tiled)
// ---------------------------------------------------------------------------

__global__ void qwen4_shexp_gate_up_swiglu_ntok_kernel(
    const float* __restrict__ x,
    int qtype,
    const void* g_p0, const void* g_p1,
    const void* u_p0, const void* u_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* __restrict__ shexp_inter
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const uint32_t d4 = d >> 2;
    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * d);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_off = 0u; k_off < d; k_off += QWEN4_KTILE_FLOATS) {
        const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, d - k_off);
        const uint32_t tf4 = tile_cols >> 2;
        qwen4_load_ktile_h2_cta(x_base4, d4, k_off >> 2, tf4, tc, sm2);
        __syncthreads();

        if (r < shexp_ff) {
            qwen4_moe_accum_row_ktile_warp_h2(
                qtype, g_p0, g_p1, nullptr, nullptr, r, d, k_off, tile_cols, sm2, tc, lane, g
            );
            qwen4_moe_accum_row_ktile_warp_h2(
                qtype, u_p0, u_p1, nullptr, nullptr, r, d, k_off, tile_cols, sm2, tc, lane, u
            );
        }
        __syncthreads();
    }

    if (r < shexp_ff) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            g[ti] = warp_reduce_sum(g[ti]);
            u[ti] = warp_reduce_sum(u[ti]);
        }
        if (lane == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                shexp_inter[static_cast<size_t>(t_base + ti) * shexp_ff + r] = qwen4_silu_f32(g[ti]) * u[ti];
            }
        }
    }
}

__global__ void qwen4_shexp_down_sigmoid_add_ntok_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate_inp_shexp,
    const float* __restrict__ shexp_inter,
    int qtype,
    const void* d_p0, const void* d_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* __restrict__ out_accum
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_warp[8];
    __shared__ float s_gate[8];

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        float sh_gate = 1.0f;
        if (gate_inp_shexp != nullptr) {
            const float* xt = x + static_cast<size_t>(t_base + ti) * d;
            float gdot = 0.0f;
            if ((d & 3u) == 0u) {
                const uint32_t d4 = d >> 2;
                const float4* x4 = reinterpret_cast<const float4*>(xt);
                const float4* w4 = reinterpret_cast<const float4*>(gate_inp_shexp);
                for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                    gdot += qwen4_dot_f4(__ldg(&w4[i]), __ldg(&x4[i]));
                }
            } else {
                for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
                    gdot = fmaf(__ldg(&gate_inp_shexp[i]), __ldg(&xt[i]), gdot);
                }
            }
            gdot = block_reduce_sum(gdot, s_warp);
            sh_gate = qwen4_sigmoid_f32(gdot);
        }
        if (threadIdx.x == 0u) {
            s_gate[ti] = sh_gate;
        }
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    const uint32_t ff4 = shexp_ff >> 2;
    const float4* inter_base4 = reinterpret_cast<const float4*>(shexp_inter + static_cast<size_t>(t_base) * shexp_ff);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_off = 0u; k_off < shexp_ff; k_off += QWEN4_KTILE_FLOATS) {
        const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, shexp_ff - k_off);
        const uint32_t tf4 = tile_cols >> 2;
        const uint32_t k_off4 = k_off >> 2;
        const uint32_t tot = tc * tf4;
        for (uint32_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
            const uint32_t ti = idx / tf4;
            const uint32_t col = idx - ti * tf4;
            const float g = s_gate[ti];
            const float4 v = __ldg(&inter_base4[static_cast<size_t>(ti) * ff4 + k_off4 + col]);
            Half2U32 h0, h1;
            h0.h2 = __floats2half2_rn(v.x * g, v.y * g);
            h1.h2 = __floats2half2_rn(v.z * g, v.w * g);
            sm2[idx] = make_uint2(h0.u32, h1.u32);
        }
        __syncthreads();

        if (r < d) {
            qwen4_moe_accum_row_ktile_warp_h2(
                qtype, d_p0, d_p1, nullptr, nullptr, r, shexp_ff, k_off, tile_cols, sm2, tc, lane, a
            );
        }
        __syncthreads();
    }

    if (r < d) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            a[ti] = warp_reduce_sum(a[ti]);
        }
        if (lane == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                out_accum[static_cast<size_t>(t_base + ti) * d + r] += a[ti];
            }
        }
    }
}

__global__ void qwen4_shexp_prefill_fused_swiglu_kernel(
    const float* __restrict__ gu_f32,
    uint32_t n_tok,
    uint32_t shexp_ff,
    float* __restrict__ inter_f32,
    __half* __restrict__ inter_f16
) {
    const size_t total = static_cast<size_t>(n_tok) * shexp_ff;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t t = idx / shexp_ff;
    const size_t col = idx - t * shexp_ff;
    const float* row = gu_f32 + t * (static_cast<size_t>(shexp_ff) * 2u);
    const float v = qwen4_silu_f32(__ldg(&row[col])) * __ldg(&row[shexp_ff + col]);
    inter_f32[idx] = v;
    inter_f16[idx] = __float2half_rn(v);
}

__global__ void qwen4_shexp_prefill_sigmoid_add_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate_inp_shexp,
    const float* __restrict__ sh_out,
    uint32_t d,
    uint32_t n_tok,
    float* __restrict__ out_accum
) {
    __shared__ float s_warp[8];
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;

    float sh_gate = 1.0f;
    if (gate_inp_shexp != nullptr) {
        const float* xt = x + static_cast<size_t>(t) * d;
        float gdot = 0.0f;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            gdot = fmaf(__ldg(&gate_inp_shexp[i]), __ldg(&xt[i]), gdot);
        }
        gdot = block_reduce_sum(gdot, s_warp);
        sh_gate = qwen4_sigmoid_f32(gdot);
    }

    const size_t off = static_cast<size_t>(t) * d;
    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(sh_out + off);
        float4* dst4 = reinterpret_cast<float4*>(out_accum + off);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 s = __ldg(&src4[i]);
            float4 a = dst4[i];
            a.x = fmaf(sh_gate, s.x, a.x);
            a.y = fmaf(sh_gate, s.y, a.y);
            a.z = fmaf(sh_gate, s.z, a.z);
            a.w = fmaf(sh_gate, s.w, a.w);
            dst4[i] = a;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            out_accum[off + i] = fmaf(sh_gate, __ldg(&sh_out[off + i]), out_accum[off + i]);
        }
    }
}

#include "qwen4_mmq.cuh"
#include "qwen4_mmq_i8.cuh"
#include "qwen4_mmq_x16.cuh"

// ---------------------------------------------------------------------------
// 7. cuBLAS Prefill Dispatch Helpers (L2-Resident Chunked <= 64 MB)
// ---------------------------------------------------------------------------

namespace {

// Debug (LOOPY_QWEN4_DENSE_CHECK=N): for the first N Q8_0 dense prefill GEMMs, run every dense
// path on the same input and print its error against an exact reference (f32 within a block,
// f64 across blocks): rel_rms = ||y - ref|| / ||ref||, plus max |y - ref|.
void qwen4_dense_q8_0_check(
    cudaStream_t stream, const void* p0, const void* p1, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok
) {
    static int remaining = getenv("LOOPY_QWEN4_DENSE_CHECK") ? atoi(getenv("LOOPY_QWEN4_DENSE_CHECK")) : 0;
    if (remaining <= 0 || (n_cols % 64u) != 0u || qwen4_is_stream_capturing(stream)) return;
    --remaining;
    const size_t n_out = static_cast<size_t>(n_tok) * n_rows;
    const size_t M = n_tok, K = n_cols;
    float *ref = nullptr, *y = nullptr;
    __half* xh = nullptr;
    void* scratch = nullptr;
    cudaMalloc(&ref, n_out * sizeof(float));
    cudaMalloc(&y, n_out * sizeof(float));
    cudaMalloc(&xh, M * K * sizeof(__half));
    cudaMalloc(&scratch, qwen4_mmq_x16::scratch_bytes(n_tok, n_cols, n_rows));
    const int8_t* wq = reinterpret_cast<const int8_t*>(p0);
    const __half* wd = reinterpret_cast<const __half*>(p1);
    qwen4_mmq_x16::ref_kernel<<<dim3((n_rows + 127u) / 128u, n_tok), 128, 0, stream>>>(wq, wd, x, n_rows, n_cols, n_tok, ref);
    std::vector<float> r(n_out), a(n_out);
    cudaMemcpyAsync(r.data(), ref, n_out * 4, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    double sr = 0.0;
    for (size_t i = 0; i < n_out; ++i) sr += static_cast<double>(r[i]) * r[i];
    auto report = [&](const char* name) {
        cudaMemcpyAsync(a.data(), y, n_out * 4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        double se = 0.0, md = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const double d = static_cast<double>(a[i]) - r[i];
            se += d * d;
            md = fmax(md, fabs(d));
        }
        fprintf(stderr, "[dense-check] rows=%u K=%u tok=%u %-6s rel_rms=%.3e max|diff|=%.3e\n",
                n_rows, n_cols, n_tok, name, sr > 0 ? sqrt(se / sr) : 0.0, md);
    };
    qwen4_mmq_x16::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, y, 0u, scratch);
    report("x16");
    qwen4_mmq_i8::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, y, 0u, scratch);
    report("i8");
    const size_t xv4 = (M * K + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((xv4 + 255u) / 256u), 256, 0, stream>>>(x, xh, M * K);
    const qwen4_mmq::WDesc wdesc{LOOPY_QTYPE_Q8_0, p0, p1, nullptr, nullptr};
    qwen4_mmq::dense(stream, wdesc, n_rows, n_cols, xh, n_tok, y);
    report("f16mmq");
    cudaFree(ref);
    cudaFree(y);
    cudaFree(xh);
    cudaFree(scratch);
}

bool qwen4_try_dense_cublas_prefill(
    cudaStream_t stream,
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_rows == 0u || n_cols == 0u || n_tok == 0u) return true;

    const size_t M = n_tok;
    const size_t K = n_cols;

    if (qtype == LOOPY_QTYPE_F32) {
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(0u, false);
        if (st == nullptr) return false;
        cublasSetStream(st->handle, stream);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        return cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(n_rows), static_cast<int>(M), static_cast<int>(K),
            &alpha,
            p0, CUDA_R_32F, static_cast<int>(K),
            x,  CUDA_R_32F, static_cast<int>(K),
            &beta,
            out, CUDA_R_32F, static_cast<int>(n_rows),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        ) == CUBLAS_STATUS_SUCCESS;
    }

    if (qtype == LOOPY_QTYPE_BF16) {
        const size_t x_bf16_bytes = qwen4_align256(M * K * sizeof(uint16_t));
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(x_bf16_bytes, false);
        if (st == nullptr) return false;
        uint16_t* x_bf16 = reinterpret_cast<uint16_t*>(st->scratch);
        const size_t x_elems = M * K;
        const size_t x_vec4 = (x_elems + 3u) / 4u;
        qwen4_cast_f32_to_bf16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
            x, x_bf16, x_elems
        );
        cublasSetStream(st->handle, stream);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        return cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(n_rows), static_cast<int>(M), static_cast<int>(K),
            &alpha,
            p0,     CUDA_R_16BF, static_cast<int>(K),
            x_bf16, CUDA_R_16BF, static_cast<int>(K),
            &beta,
            out, CUDA_R_32F, static_cast<int>(n_rows),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ) == CUBLAS_STATUS_SUCCESS;
    }

    if (qtype == LOOPY_QTYPE_Q8_0) qwen4_dense_q8_0_check(stream, p0, p1, n_rows, n_cols, x, n_tok);

    if (qwen4_mmq::enabled(1) && qwen4_mmq_x16::enabled() && qwen4_mmq_x16::supported(qtype, n_cols)
        && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(qwen4_mmq_x16::scratch_bytes(n_tok, n_cols, n_rows), false);
        if (st != nullptr && qwen4_mmq_x16::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, out, 0u, st->scratch)) {
            return true;
        }
    }

    if (qwen4_mmq::enabled(1) && qwen4_mmq_i8::enabled() && qwen4_mmq_i8::supported(qtype, n_cols)
        && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(qwen4_mmq_i8::scratch_bytes(n_tok, n_cols), false);
        if (st != nullptr && qwen4_mmq_i8::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, out, 0u, st->scratch)) {
            static const bool check = getenv("LOOPY_QWEN4_MMQ_I8_CHECK") != nullptr;
            if (check) {
                // Debug: compare against the fp16 dequant MMQ on the same inputs.
                const size_t n_out = static_cast<size_t>(n_tok) * n_rows;
                __half* xh = nullptr;
                float* ref = nullptr;
                cudaMalloc(&xh, M * K * sizeof(__half));
                cudaMalloc(&ref, n_out * sizeof(float));
                const size_t xv4 = (M * K + 3u) / 4u;
                qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((xv4 + 255u) / 256u), 256, 0, stream>>>(x, xh, M * K);
                const qwen4_mmq::WDesc wd{qtype, p0, p1, p2, p3};
                qwen4_mmq::dense(stream, wd, n_rows, n_cols, xh, n_tok, ref);
                std::vector<float> a(n_out), b(n_out);
                cudaMemcpyAsync(a.data(), out, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(b.data(), ref, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                double max_ref = 0.0, max_diff = 0.0, se = 0.0, sr = 0.0;
                for (size_t i = 0; i < n_out; ++i) {
                    max_ref = fmax(max_ref, fabs(b[i]));
                    max_diff = fmax(max_diff, fabs(a[i] - b[i]));
                    se += (a[i] - b[i]) * (a[i] - b[i]);
                    sr += b[i] * b[i];
                }
                fprintf(stderr, "[i8-check] rows=%u K=%u tok=%u max|ref|=%.4g max|diff|=%.4g rel_rms=%.3e\n",
                        n_rows, n_cols, n_tok, max_ref, max_diff, sr > 0 ? sqrt(se / sr) : 0.0);
                cudaFree(xh);
                cudaFree(ref);
            }
            return true;
        }
    }

    constexpr size_t kMaxWBytes = 64u * 1024u * 1024u;
    size_t max_rows_chunk = kMaxWBytes / (K * sizeof(__half));
    if (max_rows_chunk == 0u) max_rows_chunk = 1u;
    const size_t chunk_rows_cap = (static_cast<size_t>(n_rows) < max_rows_chunk)
        ? static_cast<size_t>(n_rows) : max_rows_chunk;

    const size_t x_f16_bytes = qwen4_align256(M * K * sizeof(__half));
    const size_t w_f16_bytes = qwen4_align256(chunk_rows_cap * K * sizeof(__half));
    const size_t need_bytes = x_f16_bytes + w_f16_bytes;

    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(need_bytes, false);
    if (st == nullptr) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_f16 = reinterpret_cast<__half*>(base);
    __half* w_f16 = reinterpret_cast<__half*>(base + x_f16_bytes);

    const size_t x_elems = M * K;
    const size_t x_vec4 = (x_elems + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, x_f16, x_elems
    );

    if (qwen4_mmq::enabled(1)) {
        const qwen4_mmq::WDesc wd{qtype, p0, p1, p2, p3};
        if (qwen4_mmq::dense(stream, wd, n_rows, n_cols, x_f16, n_tok, out)) {
            return true;
        }
    }

    cublasSetStream(st->handle, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (size_t r0 = 0; r0 < static_cast<size_t>(n_rows); r0 += chunk_rows_cap) {
        const size_t rc = (static_cast<size_t>(n_rows) - r0 < chunk_rows_cap)
            ? (static_cast<size_t>(n_rows) - r0) : chunk_rows_cap;

        if (qtype == LOOPY_QTYPE_Q8_0) {
            const size_t nb = K / 32u;
            const size_t total_u4 = rc * nb * 2u;
            qwen4_dequant_q8_0_to_f16_kernel<<<static_cast<uint32_t>((total_u4 + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(p0) + r0 * nb * 2u,
                reinterpret_cast<const __half*>(p1) + r0 * nb,
                reinterpret_cast<uint4*>(w_f16),
                total_u4
            );
        } else if (qtype == LOOPY_QTYPE_Q4_K) {
            const size_t nb = K / 256u;
            const size_t total_blocks = rc * nb;
            const size_t total_threads = total_blocks * 16u;
            qwen4_dequant_q4_k_to_f16_kernel<<<static_cast<uint32_t>((total_threads + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(p0) + r0 * nb * 8u,
                reinterpret_cast<const uint32_t*>(p1) + r0 * nb * 4u,
                reinterpret_cast<const __half2*>(p2) + r0 * nb,
                reinterpret_cast<uint4*>(w_f16),
                total_blocks
            );
        } else if (qtype == LOOPY_QTYPE_Q6_K) {
            const size_t nb = K / 256u;
            const size_t total_blocks = rc * nb;
            const size_t total_threads = total_blocks * 16u;
            qwen4_dequant_q6_k_to_f16_kernel<<<static_cast<uint32_t>((total_threads + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(p0) + r0 * nb * 128u,
                reinterpret_cast<const uint8_t*>(p1) + r0 * nb * 64u,
                reinterpret_cast<const int8_t*>(p2) + r0 * nb * 16u,
                reinterpret_cast<const __half*>(p3) + r0 * nb,
                reinterpret_cast<uint2*>(w_f16),
                total_blocks
            );
        } else if (qtype == LOOPY_QTYPE_Q4_0) {
            const size_t nb = K / 32u;
            const size_t total_words = rc * nb * 4u;
            qwen4_dequant_q4_0_to_f16_kernel<<<static_cast<uint32_t>((total_words + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(p0) + r0 * nb * 4u,
                reinterpret_cast<const __half*>(p1) + r0 * nb,
                reinterpret_cast<uint4*>(w_f16),
                total_words
            );
        } else {
            return false;
        }

        if (cublasGemmEx(
                st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(rc), static_cast<int>(M), static_cast<int>(K),
                &alpha,
                w_f16, CUDA_R_16F, static_cast<int>(K),
                x_f16, CUDA_R_16F, static_cast<int>(K),
                &beta,
                out + r0, CUDA_R_32F, static_cast<int>(n_rows),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    return true;
}

uint32_t qwen4_dequant_mat_grid_x(int qtype, uint32_t rows, uint32_t cols) {
    size_t work = 0;
    if (qtype == LOOPY_QTYPE_Q4_K || qtype == LOOPY_QTYPE_Q6_K) {
        work = static_cast<size_t>(rows) * (cols / 256u) * 16u;
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        work = static_cast<size_t>(rows) * (cols / 16u);
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        work = static_cast<size_t>(rows) * (cols / 8u);
    }
    return static_cast<uint32_t>((work + 255u) / 256u);
}

bool qwen4_try_moe_cublas_prefill(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    Qwen4MoePlan* plan,
    float* slot_out,
    float* moe_out
) {
    if ((d & 3u) != 0u || n_tok * top_k > QWEN4_MOE_MAX_PAIRS) return false;

    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(0u, true);
    if (st == nullptr) return false;

    qwen4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
        topk_experts, topk_weights, n_tok, top_k, n_experts, plan
    );
    if (cudaMemcpyAsync(
            st->h_plan_hdr, plan, sizeof(Qwen4MoePlanHeaderHost),
            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }

    const int32_t n_act = st->h_plan_hdr->n_active_experts;
    const int32_t total_pairs = st->h_plan_hdr->total_pairs;
    if (n_act <= 0 || total_pairs <= 0) {
        cudaMemsetAsync(moe_out, 0, static_cast<size_t>(n_tok) * d * sizeof(float), stream);
        return true;
    }

    if (total_pairs < n_act * 3) {
        return false;
    }

    // 8 experts x 4 MB FP16 = 32 MB -> stays 100% L2-resident inside RTX 5090 96 MB L2 alongside x_grp!
    constexpr uint32_t kChunk = 8u;
    size_t max_chunk_pairs = 0u;
    for (int32_t c_start = 0; c_start < n_act; c_start += static_cast<int32_t>(kChunk)) {
        const int32_t c_end = (c_start + static_cast<int32_t>(kChunk) < n_act)
            ? (c_start + static_cast<int32_t>(kChunk)) : n_act;
        const size_t cp = static_cast<size_t>(
            st->h_plan_hdr->expert_offsets[c_end] - st->h_plan_hdr->expert_offsets[c_start]
        );
        if (cp > max_chunk_pairs) max_chunk_pairs = cp;
    }

    const size_t w_gu_chunk_elems = static_cast<size_t>(kChunk) * 2u * moe_ff * d;
    const size_t w_dn_chunk_elems = static_cast<size_t>(kChunk) * d * moe_ff;
    const size_t w_buf_bytes = qwen4_align256(qwen4_max_sz(w_gu_chunk_elems, w_dn_chunk_elems) * sizeof(__half));
    const size_t x_grp_bytes = qwen4_align256(static_cast<size_t>(total_pairs) * d * sizeof(__half));
    const size_t gu_f32_bytes = qwen4_align256(max_chunk_pairs * 2u * moe_ff * sizeof(float));
    const size_t inter_f16_bytes = qwen4_align256(max_chunk_pairs * moe_ff * sizeof(__half));
    const size_t dn_f32_bytes = qwen4_align256(max_chunk_pairs * d * sizeof(float));
    const size_t ptrs_bytes = qwen4_align256(6u * kChunk * sizeof(void*));
    const size_t act_f32_bytes = qwen4_max_sz(gu_f32_bytes, dn_f32_bytes);
    const size_t need_bytes = x_grp_bytes + w_buf_bytes + act_f32_bytes + inter_f16_bytes + ptrs_bytes;

    st = qwen4_acquire_cublas_locked(need_bytes, true);
    if (st == nullptr) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_grp_f16 = reinterpret_cast<__half*>(base);
    __half* w_buf_f16 = reinterpret_cast<__half*>(base + x_grp_bytes);
    float* act_f32 = reinterpret_cast<float*>(base + x_grp_bytes + w_buf_bytes);
    __half* inter_f16 = reinterpret_cast<__half*>(base + x_grp_bytes + w_buf_bytes + act_f32_bytes);
    void** d_ptrs = reinterpret_cast<void**>(base + x_grp_bytes + w_buf_bytes + act_f32_bytes + inter_f16_bytes);

    {
        const uint32_t gx = (d / 4u + 255u) / 256u;
        qwen4_moe_gather_x_to_f16_kernel<<<dim3(gx, static_cast<uint32_t>(total_pairs)), 256, 0, stream>>>(
            plan, x, d, x_grp_f16
        );
    }

    cublasSetStream(st->handle, stream);
    const uint32_t gx_gate = qwen4_dequant_mat_grid_x(gate_qtype, moe_ff, d);
    const uint32_t gx_up   = qwen4_dequant_mat_grid_x(up_qtype, moe_ff, d);
    const uint32_t gx_down = qwen4_dequant_mat_grid_x(down_qtype, d, moe_ff);
    const size_t gu_exp_stride = static_cast<size_t>(2u) * moe_ff * d;
    const size_t up_exp_offset = static_cast<size_t>(moe_ff) * d;
    const size_t dn_exp_stride = static_cast<size_t>(d) * moe_ff;

    for (int32_t c_start = 0; c_start < n_act; c_start += static_cast<int32_t>(kChunk)) {
        const uint32_t c_len = static_cast<uint32_t>(
            (c_start + static_cast<int32_t>(kChunk) < n_act)
                ? static_cast<int32_t>(kChunk)
                : (n_act - c_start)
        );
        const int32_t p_base = st->h_plan_hdr->expert_offsets[c_start];
        const int32_t p_end = st->h_plan_hdr->expert_offsets[c_start + static_cast<int32_t>(c_len)];
        const uint32_t chunk_pairs = static_cast<uint32_t>(p_end - p_base);
        if (chunk_pairs == 0u) continue;

        int m_arr[8];
        void** h_chunk = st->h_ptrs + static_cast<size_t>(c_start) * 6u;
        void** h_A_gu = h_chunk;
        void** h_B_gu = h_chunk + c_len;
        void** h_C_gu = h_chunk + 2u * c_len;
        void** h_A_dn = h_chunk + 3u * c_len;
        void** h_B_dn = h_chunk + 4u * c_len;
        void** h_C_dn = h_chunk + 5u * c_len;

        for (uint32_t i = 0; i < c_len; ++i) {
            const int32_t p0_i = st->h_plan_hdr->expert_offsets[c_start + static_cast<int32_t>(i)];
            const int32_t p1_i = st->h_plan_hdr->expert_offsets[c_start + static_cast<int32_t>(i) + 1];
            const int32_t lp = p0_i - p_base;
            m_arr[i] = p1_i - p0_i;
            h_A_gu[i] = w_buf_f16 + static_cast<size_t>(i) * gu_exp_stride;
            h_B_gu[i] = x_grp_f16 + static_cast<size_t>(p0_i) * d;
            h_C_gu[i] = act_f32 + static_cast<size_t>(lp) * (2u * moe_ff);
            h_A_dn[i] = w_buf_f16 + static_cast<size_t>(i) * dn_exp_stride;
            h_B_dn[i] = inter_f16 + static_cast<size_t>(lp) * moe_ff;
            h_C_dn[i] = act_f32 + static_cast<size_t>(lp) * d;
        }

        if (c_len > 1u) {
            cudaMemcpyAsync(d_ptrs, h_chunk, 6u * c_len * sizeof(void*), cudaMemcpyHostToDevice, stream);
        }

        qwen4_moe_dequant_chunk_mat_to_f16_kernel<<<dim3(gx_gate, c_len), 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), c_len,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            moe_ff, d, w_buf_f16, gu_exp_stride, 0u
        );
        qwen4_moe_dequant_chunk_mat_to_f16_kernel<<<dim3(gx_up, c_len), 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), c_len,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            moe_ff, d, w_buf_f16, gu_exp_stride, up_exp_offset
        );

        qwen4_run_grouped_gemm_chunk(
            st->handle, static_cast<int>(c_len), static_cast<int>(2u * moe_ff), static_cast<int>(d),
            m_arr,
            d_ptrs, d_ptrs + c_len, d_ptrs + 2u * c_len,
            h_A_gu, h_B_gu, h_C_gu
        );

        {
            const size_t n_inter = static_cast<size_t>(chunk_pairs) * moe_ff;
            qwen4_moe_swiglu_f32_to_f16_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
                act_f32, chunk_pairs, moe_ff, inter_f16
            );
        }

        qwen4_moe_dequant_chunk_mat_to_f16_kernel<<<dim3(gx_down, c_len), 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), c_len,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            d, moe_ff, w_buf_f16, dn_exp_stride, 0u
        );

        qwen4_run_grouped_gemm_chunk(
            st->handle, static_cast<int>(c_len), static_cast<int>(d), static_cast<int>(moe_ff),
            m_arr,
            d_ptrs + 3u * c_len, d_ptrs + 4u * c_len, d_ptrs + 5u * c_len,
            h_A_dn, h_B_dn, h_C_dn
        );

        {
            const uint32_t gx = (d / 4u + 255u) / 256u;
            qwen4_moe_scatter_chunk_to_slot_out_kernel<<<dim3(gx, chunk_pairs), 256, 0, stream>>>(
                plan, static_cast<uint32_t>(p_base), chunk_pairs, d, act_f32, slot_out
            );
        }
    }

    {
        const uint32_t gx = (d / 4u + 255u) / 256u;
        qwen4_moe_scatter_reduce_kernel<<<dim3(gx, n_tok), 256, 0, stream>>>(
            topk_experts, topk_weights, slot_out, n_tok, top_k, n_experts, d, moe_out
        );
    }
    return true;
}

// Fused dequant + tensor-core grouped MoE (no host sync). Falls back to the cuBLAS path on false.
bool qwen4_try_moe_mmq_prefill(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    Qwen4MoePlan* plan,
    float* slot_out,
    float* moe_out
) {
    if (!qwen4_mmq::enabled(2)) return false;
    if ((d & 3u) != 0u || n_tok * top_k > QWEN4_MOE_MAX_PAIRS) return false;
    const qwen4_mmq::WDesc wg{gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3};
    const qwen4_mmq::WDesc wu{up_qtype, up_p0, up_p1, up_p2, up_p3};
    const qwen4_mmq::WDesc wd{down_qtype, down_p0, down_p1, down_p2, down_p3};
    if (!qwen4_mmq::host_qtype_supported(wg.qtype) || !qwen4_mmq::host_qtype_supported(wu.qtype)
        || !qwen4_mmq::host_qtype_supported(wd.qtype)) {
        return false;
    }

    const uint32_t n_pairs = n_tok * top_k;
    const size_t x_f16_bytes = qwen4_align256(static_cast<size_t>(n_tok) * d * sizeof(__half));
    const size_t inter_bytes = qwen4_align256(static_cast<size_t>(n_pairs) * moe_ff * sizeof(__half));

    {
    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(x_f16_bytes + inter_bytes, false);
    if (st == nullptr) return false;
    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_f16 = reinterpret_cast<__half*>(base);
    __half* inter_f16 = reinterpret_cast<__half*>(base + x_f16_bytes);

    qwen4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
        topk_experts, topk_weights, n_tok, top_k, n_experts, plan
    );
    const size_t x_elems = static_cast<size_t>(n_tok) * d;
    const size_t x_vec4 = (x_elems + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, x_f16, x_elems
    );
    if (!qwen4_mmq::moe(stream, plan, n_pairs, n_experts, d, moe_ff, x_f16, wg, wu, wd, inter_f16, slot_out)) {
        return false;
    }
    const uint32_t gx = (d / 4u + 255u) / 256u;
    qwen4_moe_scatter_reduce_kernel<<<dim3(gx, n_tok), 256, 0, stream>>>(
        topk_experts, topk_weights, slot_out, n_tok, top_k, n_experts, d, moe_out
    );
    }

    static const bool check = getenv("LOOPY_QWEN4_MMQ_CHECK") != nullptr;
    if (check) {
        const size_t n = static_cast<size_t>(n_tok) * d;
        std::vector<float> a(n), b(n);
        cudaMemcpyAsync(a.data(), moe_out, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        const bool ok = qwen4_try_moe_cublas_prefill(
            stream, topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff, x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            plan, slot_out, moe_out);
        if (ok) {
            cudaMemcpyAsync(b.data(), moe_out, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            double max_diff = 0.0, max_ref = 0.0;
            size_t arg = 0;
            for (size_t i = 0; i < n; ++i) {
                const double df = fabs(static_cast<double>(a[i]) - b[i]);
                if (df > max_diff) { max_diff = df; arg = i; }
                if (fabs(b[i]) > max_ref) max_ref = fabs(b[i]);
            }
            fprintf(stderr, "[mmq-check] moe n_tok=%u qt=%d/%d/%d max_diff=%.5f at tok %zu col %zu (mmq=%.5f ref=%.5f) max_ref=%.3f\n",
                    n_tok, gate_qtype, up_qtype, down_qtype, max_diff, arg / d, arg % d, a[arg], b[arg], max_ref);
            // Restore the MMQ result so the forward pass stays on the path under test
            // (LOOPY_QWEN4_MMQ_CHECK=ref keeps the cuBLAS result instead).
            static const bool keep_ref = getenv("LOOPY_QWEN4_MMQ_CHECK")[0] == 'r';
            if (!keep_ref) {
                cudaMemcpyAsync(moe_out, a.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream);
            }
            cudaStreamSynchronize(stream);
        }
    }
    return true;
}

bool qwen4_dequant_shexp_mat_to_f16(
    cudaStream_t stream,
    int qtype,
    const void* p0,
    const void* p1,
    uint32_t rows,
    uint32_t cols,
    __half* w_f16
) {
    if (qtype == LOOPY_QTYPE_Q8_0) {
        const size_t total_u4 = static_cast<size_t>(rows) * (cols / 16u);
        qwen4_dequant_q8_0_to_f16_kernel<<<static_cast<uint32_t>((total_u4 + 255u) / 256u), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(p0), reinterpret_cast<const __half*>(p1),
            reinterpret_cast<uint4*>(w_f16), total_u4
        );
        return true;
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const size_t total_words = static_cast<size_t>(rows) * (cols / 8u);
        qwen4_dequant_q4_0_to_f16_kernel<<<static_cast<uint32_t>((total_words + 255u) / 256u), 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(p0), reinterpret_cast<const __half*>(p1),
            reinterpret_cast<uint4*>(w_f16), total_words
        );
        return true;
    }
    return false;
}

bool qwen4_try_shexp_cublas_prefill(
    cudaStream_t stream,
    const float* x,
    const float* gate_inp_shexp,
    int qtype,
    const void* g_p0, const void* g_p1,
    const void* u_p0, const void* u_p1,
    const void* d_p0, const void* d_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* shexp_inter,
    float* out_accum
) {
    const size_t M = n_tok;
    // Q8_0 shared expert: 16-bit activation tensor-core path (same as the dense projections).
    if (qwen4_mmq::enabled(4) && qwen4_mmq_x16::enabled() && qwen4_mmq_x16::supported(qtype, d)
        && qwen4_mmq_x16::supported(qtype, shexp_ff)
        && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (reinterpret_cast<uintptr_t>(shexp_inter) & 15u) == 0u) {
        const size_t gu_bytes = qwen4_align256(M * 2u * shexp_ff * sizeof(float));
        const size_t o_bytes = qwen4_align256(M * d * sizeof(float));
        const size_t tmp_b = qwen4_max_sz(gu_bytes, o_bytes);
        const size_t inter_b = qwen4_align256(M * shexp_ff * sizeof(__half));
        const size_t act_b = qwen4_max_sz(qwen4_mmq_x16::act_bytes(n_tok, d), qwen4_mmq_x16::act_bytes(n_tok, shexp_ff));
        const size_t part_b = qwen4_max_sz(qwen4_mmq_x16::partial_bytes(shexp_ff, d, n_tok),
                                           qwen4_mmq_x16::partial_bytes(d, shexp_ff, n_tok));
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(tmp_b + inter_b + act_b + part_b, false);
        if (st == nullptr) return false;
        uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
        float* tmp = reinterpret_cast<float*>(base);
        __half* inter_h = reinterpret_cast<__half*>(base + tmp_b);
        void* act_s = base + tmp_b + inter_b;
        float* part = part_b > 0u ? reinterpret_cast<float*>(base + tmp_b + inter_b + act_b) : nullptr;
        const qwen4_mmq_x16::Act a = qwen4_mmq_x16::quantize(stream, x, n_tok, d, act_s);
        if (!qwen4_mmq_x16::gemm(stream, g_p0, g_p1, shexp_ff, d, a, n_tok, tmp, 2u * shexp_ff, part)
            || !qwen4_mmq_x16::gemm(stream, u_p0, u_p1, shexp_ff, d, a, n_tok, tmp + shexp_ff, 2u * shexp_ff, part)) {
            return false;
        }
        const size_t n_inter = M * shexp_ff;
        qwen4_shexp_prefill_fused_swiglu_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
            tmp, n_tok, shexp_ff, shexp_inter, inter_h
        );
        const qwen4_mmq_x16::Act a2 = qwen4_mmq_x16::quantize(stream, shexp_inter, n_tok, shexp_ff, act_s);
        if (!qwen4_mmq_x16::gemm(stream, d_p0, d_p1, d, shexp_ff, a2, n_tok, tmp, d, part)) return false;
        qwen4_shexp_prefill_sigmoid_add_kernel<<<n_tok, 256, 0, stream>>>(
            x, gate_inp_shexp, tmp, d, n_tok, out_accum
        );
        return true;
    }
    const size_t x_f16_bytes = qwen4_align256(M * d * sizeof(__half));
    const size_t w_f16_bytes = qwen4_align256(static_cast<size_t>(2u) * shexp_ff * d * sizeof(__half));
    const size_t gu_f32_bytes = qwen4_align256(M * 2u * shexp_ff * sizeof(float));
    const size_t inter_f16_bytes = qwen4_align256(M * shexp_ff * sizeof(__half));
    const size_t out_f32_bytes = qwen4_align256(M * d * sizeof(float));
    const size_t tmp_bytes = qwen4_max_sz(gu_f32_bytes, out_f32_bytes);
    const size_t need_bytes = x_f16_bytes + w_f16_bytes + inter_f16_bytes + tmp_bytes;

    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(need_bytes, false);
    if (st == nullptr) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_f16 = reinterpret_cast<__half*>(base);
    __half* w_f16 = reinterpret_cast<__half*>(base + x_f16_bytes);
    __half* inter_f16 = reinterpret_cast<__half*>(base + x_f16_bytes + w_f16_bytes);
    float* tmp_f32 = reinterpret_cast<float*>(base + x_f16_bytes + w_f16_bytes + inter_f16_bytes);

    const size_t x_elems = M * d;
    const size_t x_vec4 = (x_elems + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, x_f16, x_elems
    );

    if (qwen4_mmq::enabled(4)) {
        const qwen4_mmq::WDesc wg{qtype, g_p0, g_p1, nullptr, nullptr};
        const qwen4_mmq::WDesc wu{qtype, u_p0, u_p1, nullptr, nullptr};
        const qwen4_mmq::WDesc wdn{qtype, d_p0, d_p1, nullptr, nullptr};
        if (qwen4_mmq::dense(stream, wg, shexp_ff, d, x_f16, n_tok, tmp_f32, 2u * shexp_ff)
            && qwen4_mmq::dense(stream, wu, shexp_ff, d, x_f16, n_tok, tmp_f32 + shexp_ff, 2u * shexp_ff)) {
            const size_t n_inter = M * shexp_ff;
            qwen4_shexp_prefill_fused_swiglu_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
                tmp_f32, n_tok, shexp_ff, shexp_inter, inter_f16
            );
            if (qwen4_mmq::dense(stream, wdn, d, shexp_ff, inter_f16, n_tok, tmp_f32, d)) {
                qwen4_shexp_prefill_sigmoid_add_kernel<<<n_tok, 256, 0, stream>>>(
                    x, gate_inp_shexp, tmp_f32, d, n_tok, out_accum
                );
                return true;
            }
            return false;
        }
    }

    cublasSetStream(st->handle, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (!qwen4_dequant_shexp_mat_to_f16(stream, qtype, g_p0, g_p1, shexp_ff, d, w_f16)) return false;
    if (!qwen4_dequant_shexp_mat_to_f16(
            stream, qtype, u_p0, u_p1, shexp_ff, d, w_f16 + static_cast<size_t>(shexp_ff) * d)) {
        return false;
    }
    if (cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(2u * shexp_ff), static_cast<int>(M), static_cast<int>(d),
            &alpha, w_f16, CUDA_R_16F, static_cast<int>(d),
            x_f16, CUDA_R_16F, static_cast<int>(d),
            &beta, tmp_f32, CUDA_R_32F, static_cast<int>(2u * shexp_ff),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    {
        const size_t n_inter = M * shexp_ff;
        qwen4_shexp_prefill_fused_swiglu_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
            tmp_f32, n_tok, shexp_ff, shexp_inter, inter_f16
        );
    }

    if (!qwen4_dequant_shexp_mat_to_f16(stream, qtype, d_p0, d_p1, d, shexp_ff, w_f16)) return false;
    if (cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(d), static_cast<int>(M), static_cast<int>(shexp_ff),
            &alpha, w_f16, CUDA_R_16F, static_cast<int>(shexp_ff),
            inter_f16, CUDA_R_16F, static_cast<int>(shexp_ff),
            &beta, tmp_f32, CUDA_R_32F, static_cast<int>(d),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    qwen4_shexp_prefill_sigmoid_add_kernel<<<n_tok, 256, 0, stream>>>(
        x, gate_inp_shexp, tmp_f32, d, n_tok, out_accum
    );
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// 8. Exported C Launchers (Locked ABI from Swarm Board #179)
// ---------------------------------------------------------------------------

extern "C" {

void launch_repack_q8_0_raw_to_cuda(
    cudaStream_t stream,
    const uint8_t* raw_src,
    uint4* dst_qs,
    __half* dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total = static_cast<size_t>(n_rows) * n_blocks;
    if (total == 0u) return;
    const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
    qwen4_repack_q8_0_raw_to_cuda_kernel<<<grid, 256, 0, stream>>>(
        raw_src, dst_qs, dst_scales, n_rows, n_blocks, dst_row_offset
    );
}

void launch_repack_q4_k_raw_to_cuda(
    cudaStream_t stream,
    const uint8_t* raw_src,
    uint4* dst_qs,
    uint32_t* dst_scales,
    __half2* dst_dm,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total = static_cast<size_t>(n_rows) * n_blocks;
    if (total == 0u) return;
    const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
    qwen4_repack_q4_k_raw_to_cuda_kernel<<<grid, 256, 0, stream>>>(
        raw_src, dst_qs, dst_scales, dst_dm, n_rows, n_blocks, dst_row_offset
    );
}

void launch_qwen4_quant_warmup(cudaStream_t stream) {
    if (qwen4_is_stream_capturing(stream)) return;
    qwen4_lm_head_rows_init_attrs();
    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    constexpr size_t kPreallocBytes = 64u * 1024u * 1024u;
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(kPreallocBytes, true);
    if (st == nullptr || st->handle == nullptr || st->scratch == nullptr) return;
    cublasSetStream(st->handle, stream);
    __half* a = reinterpret_cast<__half*>(st->scratch);
    __half* b = a + 64u * 64u;
    float* c = reinterpret_cast<float*>(b + 64u * 64u);
    cudaMemsetAsync(a, 0, 2u * 64u * 64u * sizeof(__half), stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(
        st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
        64, 64, 64, &alpha,
        a, CUDA_R_16F, 64,
        b, CUDA_R_16F, 64,
        &beta,
        c, CUDA_R_32F, 64,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    // cuBLAS picks a different cutlass SGEMM per shape and CUDA lazy loading pays ~25 ms the
    // first time each one launches. Touch the F32 router (256 x 2048) and GDN beta/alpha
    // (64 x 2048) GEMMs across prefill sizes so the first real prompt doesn't pay it.
    {
        constexpr uint32_t K = 2048u;
        float* w = reinterpret_cast<float*>(st->scratch);
        float* xs = w + 256u * K;
        float* o = xs + 4096u * K;
        cudaMemsetAsync(st->scratch, 0, (256u * K + 4096u * K) * sizeof(float), stream);
        for (uint32_t rows : {64u, 256u}) {
            for (uint32_t m : {17u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
                cublasGemmEx(
                    st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(rows), static_cast<int>(m), static_cast<int>(K), &alpha,
                    w, CUDA_R_32F, static_cast<int>(K),
                    xs, CUDA_R_32F, static_cast<int>(K),
                    &beta,
                    o, CUDA_R_32F, static_cast<int>(rows),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
                );
            }
        }
        // Load both int8 MMQ tile variants (zero Q8_0 weights, 64 rows x 64 cols).
        int8_t* wq = reinterpret_cast<int8_t*>(w);
        const __half* wd = reinterpret_cast<const __half*>(wq + 64u * 64u);
        const int8_t* xq = reinterpret_cast<const int8_t*>(xs);
        const float* xd = xs + 64u * 64u;
        qwen4_mmq_i8::launch<64>(stream, wq, wd, xq, xd, 64u, 64u, 64u, 64u, o);
        qwen4_mmq_i8::launch<32>(stream, wq, wd, xq, xd, 64u, 64u, 32u, 64u, o);
        qwen4_mmq_x16::launch<64, 64, 2, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 64u, 64u, o);
        qwen4_mmq_x16::launch<64, 32, 2, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 32u, 64u, o);
        qwen4_mmq_x16::launch<128, 64, 4, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 64u, 64u, o);
        qwen4_mmq_x16::launch<128, 128, 4, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 64u, 64u, o);
    }
}

void launch_embed_lookup_q8_0(
    cudaStream_t stream,
    const uint4* embd_qs,
    const __half* embd_scales,
    uint32_t vocab_size,
    uint32_t d,
    const uint32_t* tok_ids,
    uint32_t n_tok,
    const DeviceStepState* state,
    uint32_t imm_tok_id,
    int indirect,
    float* out
) {
    if (n_tok == 0u || d == 0u) return;
    const uint32_t n_threads = (d / 32u) * 8u;
    const uint32_t gx = (n_threads + 255u) / 256u;
    loopy_launch_pdl(qwen4_embed_lookup_q8_0_kernel, dim3(gx, n_tok), 256, 0, stream,
        embd_qs, embd_scales, vocab_size, d, tok_ids, state, imm_tok_id, indirect, out
    );
}

void launch_lm_head_q8_0_argmax(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* partial_vals,
    uint32_t* partial_idxs,
    uint32_t* out_tokens,
    DeviceStepState* state,
    int update_state
) {
    if (n_tok == 0u || n_rows == 0u) return;

    const int px = (qwen4_px_flags() & 4) ? 1 : 0;
    if (n_tok == 1u) {
        static const bool lmh1_rows = getenv("LOOPY_QWEN4_LMH1_ROWS") == nullptr || getenv("LOOPY_QWEN4_LMH1_ROWS")[0] != '0';
        static const uint32_t lmh1_mult = [] {
            const char* e = getenv("LOOPY_QWEN4_LMH1_MULT");
            const int v = e ? atoi(e) : 3;
            return static_cast<uint32_t>(v < 1 ? 1 : (v > 12 ? 12 : v));
        }();
        static const int lmh1_npf = [] {
            const char* e = getenv("LOOPY_QWEN4_LMH1_NPF");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
        }();
        if (px && lmh1_rows && (n_cols % 32u) == 0u && n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) {
            constexpr uint32_t R = 2u;
            const Qwen4LmhRowsDevAttrs& da = qwen4_lmh_rows_dev_attrs();
            uint32_t n_groups = static_cast<uint32_t>(da.n_sm) * lmh1_mult;
            if (n_groups > 2048u) n_groups = 2048u;
            const size_t smem_bytes = static_cast<size_t>(n_cols) * sizeof(float);
            auto k1 = (lmh1_npf == 0) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 0u>
                    : (lmh1_npf == 1) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 1u>
                    : (lmh1_npf == 2) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 2u>
                                      : qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 4u>;
            loopy_launch_pdl(k1,
                n_groups, 512, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, partial_vals, partial_idxs
            );
            loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, 1, 256, 0, stream,
                partial_vals, partial_idxs, n_groups, 1u, out_tokens, state, update_state
            );
            return;
        }
        constexpr uint32_t kWarps = 8u;
        uint32_t n_groups = (n_rows + kWarps - 1u) / kWarps;
        if (n_groups > 2048u) n_groups = 2048u;
        const size_t smem_bytes = px
            ? ((n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) ? (static_cast<size_t>(n_cols) * sizeof(float)) : 0u)
            : ((n_cols <= QWEN4_SMEM_MAX_HALFS) ? (static_cast<size_t>(n_cols) * sizeof(__half)) : 0u);
        loopy_launch_pdl(px ? qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel<true> : qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel<false>,
            n_groups, 256, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, partial_vals, partial_idxs
        );
        loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, 1, 256, 0, stream,
            partial_vals, partial_idxs, n_groups, 1u, out_tokens, state, update_state
        );
        return;
    }

    {
        uint32_t n_groups = 0u;
        if (qwen4_lm_head_q8_0_ntok_rows(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok,
                                          partial_vals, partial_idxs, &n_groups)) {
            loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
                partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
            );
            return;
        }
    }
    // Decode-identical dot kernel (one weight pass per 4 tokens). Needs x for 4 tokens in smem.
    static const bool dot_ntok = getenv("LOOPY_QWEN4_LMHEAD_NTOK_DOT") == nullptr || getenv("LOOPY_QWEN4_LMHEAD_NTOK_DOT")[0] != '0';
    const size_t x_elem = px ? sizeof(float) : sizeof(__half);
    if (dot_ntok && n_tok <= 16u && (n_cols % 32u) == 0u && static_cast<size_t>(n_cols) * 4u * x_elem <= 48u * 1024u) {
        constexpr uint32_t kWarps = 8u;
        constexpr uint32_t kTc = 4u;
        uint32_t n_groups = (n_rows + kWarps - 1u) / kWarps;
        if (n_groups > 2048u) n_groups = 2048u;
        const size_t smem_bytes = static_cast<size_t>(kTc) * n_cols * x_elem;
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_lm_head_q8_0_ntok_argmax_dot_stage1_kernel<kTc>, dim3(n_groups, (n_tok + kTc - 1u) / kTc), 256, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, px
        );
        loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
            partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
        );
        return;
    }

    const size_t mma_smem_bytes = static_cast<size_t>(8u) * ((n_cols >> 1) + 4u) * sizeof(uint32_t);
    if (mma_smem_bytes <= 45056u) {
        constexpr uint32_t kWarps = 4u;
        uint32_t n_groups = (n_rows + kWarps * 16u - 1u) / (kWarps * 16u);
        if (n_groups > 2048u) n_groups = 2048u;
        qwen4_lm_head_q8_0_ntok_argmax_mma_stage1_kernel<<<n_groups, kWarps * 32u, mma_smem_bytes, stream>>>(
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs
        );
        loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
            partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
        );
        return;
    }

    constexpr uint32_t kWarps = 8u;
    uint32_t n_groups = (n_rows + kWarps - 1u) / kWarps;
    if (n_groups > 2048u) n_groups = 2048u;
    qwen4_lm_head_q8_0_ntok_argmax_fallback_stage1_kernel<<<n_groups, 256, 0, stream>>>(
        w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs
    );
    loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
        partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
    );
}

void launch_lm_head_q8_0_logits(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* logits
) {
    if (n_tok == 0u || n_rows == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q8_0, w_qs, w_scales, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, logits)) {
            return;
        }
    }
    dim3 grid((n_rows + 7u) / 8u, n_tok);
    const int px = (qwen4_px_flags() & 4) ? 1 : 0;
    const size_t smem_bytes = px
        ? ((n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) ? (static_cast<size_t>(n_cols) * sizeof(float)) : 0u)
        : ((n_cols <= QWEN4_SMEM_MAX_HALFS) ? (static_cast<size_t>(n_cols) * sizeof(__half)) : 0u);
    qwen4_lm_head_q8_0_logits_kernel<<<grid, 256, smem_bytes, stream>>>(
        w_qs, w_scales, n_rows, n_cols, x, n_tok, logits, px
    );
}

void launch_q8_0_gemm_packed(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q8_0, w_qs, w_scales, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }

    const uint32_t n_blocks = n_cols / 32u;
    if (n_tok == 1u) {
        const int px = (qwen4_px_flags() & 1) ? 1 : 0;
        const Qwen4Q8Gemv1Route route = qwen4_q8_0_gemv1_route(n_rows, n_cols, px);
        if (route == QWEN4_Q8_GEMV1_SMALL_M) {
            loopy_launch_pdl(qwen4_gemv_pf_enabled() ? qwen4_gemv_q8_0_1tok_small_m_kernel<true> : qwen4_gemv_q8_0_1tok_small_m_kernel<false>, n_rows, 256, 0, stream,
                w_qs, w_scales, n_rows, n_cols, x, out, px
            );
            return;
        }
        const size_t smem_bytes = px
            ? ((n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) ? (static_cast<size_t>(n_cols) * sizeof(float)) : 0u)
            : ((n_cols <= QWEN4_SMEM_MAX_HALFS) ? (static_cast<size_t>(n_cols) * sizeof(__half)) : 0u);
        // The px choice is a template argument so the f16 path carries no PX branches.
        auto pick = [px](auto k0, auto k1) { return px ? k1 : k0; };
        if (route == QWEN4_Q8_GEMV1_LANE4) {
            constexpr uint32_t kThreads = 128u;
            const uint32_t rows_per_cta = kThreads / 4u;
            auto kern = qwen4_gemv_pf_enabled()
                ? pick(qwen4_gemv_q8_0_1tok_kernel<4u, QWEN4_GEMV_PF_ITERS, false>, qwen4_gemv_q8_0_1tok_kernel<4u, QWEN4_GEMV_PF_ITERS, true>)
                : pick(qwen4_gemv_q8_0_1tok_kernel<4u, 0u, false>, qwen4_gemv_q8_0_1tok_kernel<4u, 0u, true>);
            loopy_launch_pdl(kern, (n_rows + rows_per_cta - 1u) / rows_per_cta, kThreads, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, out
            );
        } else if (route == QWEN4_Q8_GEMV1_LANE16) {
            constexpr uint32_t kThreads = 128u;
            const uint32_t rows_per_cta = kThreads / 16u;
            auto kern = qwen4_gemv_pf_enabled()
                ? pick(qwen4_gemv_q8_0_1tok_kernel<16u, QWEN4_GEMV_PF_ITERS, false>, qwen4_gemv_q8_0_1tok_kernel<16u, QWEN4_GEMV_PF_ITERS, true>)
                : pick(qwen4_gemv_q8_0_1tok_kernel<16u, 0u, false>, qwen4_gemv_q8_0_1tok_kernel<16u, 0u, true>);
            loopy_launch_pdl(kern, (n_rows + rows_per_cta - 1u) / rows_per_cta, kThreads, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, out
            );
        } else {
            const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
            const uint32_t threads = (n_rows <= 4096u) ? 128u : ((n_rows == 9216u) ? 192u : 256u);
            const uint32_t rows_per_cta = threads / 32u;
            uint32_t grid = (n_rows + rows_per_cta - 1u) / rows_per_cta;
            if (smem_bytes > 0u && n_rows > 4096u) {
                grid = qwen4_min_u32(grid, n_sm * 3u);
            }
            const int pfm = qwen4_gemv_pf_mode();
            auto kern = (pfm == 2 || (pfm == 3 && n_blocks > 64u))
                ? pick(qwen4_gemv_q8_0_1tok_kernel<32u, 16u, false>, qwen4_gemv_q8_0_1tok_kernel<32u, 16u, true>)
                : (pfm != 0
                    ? pick(qwen4_gemv_q8_0_1tok_kernel<32u, QWEN4_GEMV_PF_ITERS, false>, qwen4_gemv_q8_0_1tok_kernel<32u, QWEN4_GEMV_PF_ITERS, true>)
                    : pick(qwen4_gemv_q8_0_1tok_kernel<32u, 0u, false>, qwen4_gemv_q8_0_1tok_kernel<32u, 0u, true>));
            loopy_launch_pdl(kern, grid, threads, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, out
            );
        }
        return;
    }

    // 2..16 tokens: bit-exact with the 1-token GEMV by default, so MTP verify matches Off.
    // The batched engine keeps it on too (LOOPY_QWEN4_BATCH_EXACT, default on, so every slot
    // matches single-stream Off); with LOOPY_QWEN4_BATCH_EXACT=0 it turns this off per thread
    // and uses the tensor-core kernel below.
    // LOOPY_QWEN4_NTOK_EXACT=0 turns it off everywhere.
    static const bool exact = getenv("LOOPY_QWEN4_NTOK_EXACT") == nullptr || getenv("LOOPY_QWEN4_NTOK_EXACT")[0] != '0';
    if (exact && g_qwen4_ntok_exact && n_tok <= 16u) {
        qwen4_launch_q8_0_ntok_exact(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        return;
    }

    // n_tok = 2..16 (or >16 during capture): Hardware Tensor Core mma.m16n8k16 (100% CUDA-Graph-safe!).
    const uint32_t grid_rows = (n_rows + 15u) / 16u;
    for (uint32_t t_off = 0u; t_off < n_tok; t_off += 16u) {
        const uint32_t tc = qwen4_min_u32(16u, n_tok - t_off);
        const float* xt = x + static_cast<size_t>(t_off) * n_cols;
        float* ot = out + static_cast<size_t>(t_off) * n_rows;
        static const bool v2 = getenv("LOOPY_QWEN4_NTOK_V2") == nullptr || getenv("LOOPY_QWEN4_NTOK_V2")[0] != '0';
        if (v2 && (n_cols % 64u) == 0u) {
            if (tc <= 8u) {
                qwen4_gemm_q8_0_ntok_v2_kernel<1><<<grid_rows, 128, 0, stream>>>(
                    w_qs, w_scales, n_rows, n_cols, xt, tc, ot
                );
            } else {
                qwen4_gemm_q8_0_ntok_v2_kernel<2><<<grid_rows, 128, 0, stream>>>(
                    w_qs, w_scales, n_rows, n_cols, xt, tc, ot
                );
            }
            static const bool check = getenv("LOOPY_QWEN4_NTOK_CHECK") != nullptr;
            if (check && !qwen4_is_stream_capturing(stream)) {
                // Debug: compare against the previous 2..16-token kernel.
                const size_t n_out = static_cast<size_t>(tc) * n_rows;
                float* ref = nullptr;
                cudaMalloc(&ref, n_out * sizeof(float));
                if (tc <= 8u) {
                    qwen4_gemm_q8_0_mma_kernel<1><<<grid_rows, 128, 0, stream>>>(w_qs, w_scales, n_rows, n_cols, xt, tc, ref);
                } else {
                    qwen4_gemm_q8_0_mma_kernel<2><<<grid_rows, 128, 0, stream>>>(w_qs, w_scales, n_rows, n_cols, xt, tc, ref);
                }
                std::vector<float> a(n_out), b(n_out);
                cudaMemcpyAsync(a.data(), ot, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(b.data(), ref, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                double se = 0.0, sr = 0.0, md = 0.0;
                for (size_t i = 0; i < n_out; ++i) {
                    se += (a[i] - b[i]) * (a[i] - b[i]);
                    sr += b[i] * b[i];
                    md = fmax(md, fabs(a[i] - b[i]));
                }
                fprintf(stderr, "[ntok-check] rows=%u K=%u tok=%u max|diff|=%.3g rel_rms=%.3e\n",
                        n_rows, n_cols, tc, md, sr > 0 ? sqrt(se / sr) : 0.0);
                cudaFree(ref);
            }
            continue;
        }
        if (tc <= 8u) {
            qwen4_gemm_q8_0_mma_kernel<1><<<grid_rows, 128, 0, stream>>>(
                w_qs, w_scales, n_rows, n_cols, xt, tc, ot
            );
        } else {
            qwen4_gemm_q8_0_mma_kernel<2><<<grid_rows, 128, 0, stream>>>(
                w_qs, w_scales, n_rows, n_cols, xt, tc, ot
            );
        }
    }
}

void launch_q4_k_gemm_packed(
    cudaStream_t stream,
    const uint4* w_qs,
    const uint32_t* w_scales,
    const __half2* w_dm,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q4_K, w_qs, w_scales, w_dm, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }
    const uint32_t n_warps = (n_rows <= 4096u) ? 4u : 8u;
    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tb_max = qwen4_min_u32(QWEN4_KTILE_QK_BLKS, n_cols / 256u);
    const size_t smem_bytes = static_cast<size_t>(tc_max) * tb_max * 256u * sizeof(__half);
    qwen4_gemm_q4_k_ntok_kernel<<<dim3((n_rows + n_warps - 1u) / n_warps, n_tiles), n_warps * 32u, smem_bytes, stream>>>(
        w_qs, w_scales, w_dm, n_rows, n_cols, x, n_tok, out
    );
}

void launch_q6_k_gemm_packed(
    cudaStream_t stream,
    CudaPackedQ6KViewD w,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || w.n_rows == 0u || w.n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q6_K, w.ql, w.qh, w.scales, w.d,
                w.n_rows, w.n_cols, x, n_tok, out)) {
            return;
        }
    }
    const uint32_t n_warps = (w.n_rows <= 4096u) ? 4u : 8u;
    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tb_max = qwen4_min_u32(QWEN4_KTILE_QK_BLKS, w.n_cols / 256u);
    const size_t smem_bytes = static_cast<size_t>(tc_max) * tb_max * 256u * sizeof(__half);
    qwen4_gemm_q6_k_ntok_kernel<<<dim3((w.n_rows + n_warps - 1u) / n_warps, n_tiles), n_warps * 32u, smem_bytes, stream>>>(
        w, x, n_tok, out
    );
}

void launch_bf16_gemm(
    cudaStream_t stream,
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_BF16, w_bf16, nullptr, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }
    if ((n_cols & 7u) != 0u) {
        const uint32_t n_warps = (n_rows <= 128u) ? 1u : 4u;
        qwen4_gemm_bf16_scalar_kernel<<<dim3((n_rows + n_warps - 1u) / n_warps, n_tok), n_warps * 32u, 0, stream>>>(
            w_bf16, n_rows, n_cols, x, n_tok, out
        );
        return;
    }
    if (n_tok == 1u && n_rows <= 512u && n_cols >= 512u) {
        loopy_launch_pdl(qwen4_gemv_pf_enabled() ? qwen4_gemv_bf16_1tok_small_m_kernel<true> : qwen4_gemv_bf16_1tok_small_m_kernel<false>, n_rows, 256, 0, stream,
            w_bf16, n_rows, n_cols, x, out
        );
        return;
    }
    if (n_tok <= 16u && n_rows <= 512u && n_cols >= 512u) {
        if (n_tok <= 4u) {
            loopy_launch_pdl(qwen4_gemm_bf16_ntok_small_m_kernel<4u>, dim3(n_rows, 1u), 256, 0, stream,
                w_bf16, n_rows, n_cols, x, n_tok, out);
        } else {
            loopy_launch_pdl(qwen4_gemm_bf16_ntok_small_m_kernel<8u>, dim3(n_rows, (n_tok + 7u) / 8u), 256, 0, stream,
                w_bf16, n_rows, n_cols, x, n_tok, out);
        }
        return;
    }

    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, n_cols);
    const size_t smem_bytes = static_cast<size_t>(tc_max) * tile_cols * sizeof(float);
    if (n_cols <= 256u) {
        constexpr uint32_t kThreads = 128u;
        const uint32_t rows_per_cta = kThreads / 8u;
        loopy_launch_pdl(qwen4_gemm_bf16_vec8_ntok_kernel<8u>, dim3((n_rows + rows_per_cta - 1u) / rows_per_cta, n_tiles), kThreads, smem_bytes, stream,
            w_bf16, n_rows, n_cols, x, n_tok, out
        );
    } else {
        const uint32_t threads = (n_rows <= 512u) ? 128u : 256u;
        const uint32_t rows_per_cta = threads / 32u;
        loopy_launch_pdl(qwen4_gemm_bf16_vec8_ntok_kernel<32u>, dim3((n_rows + rows_per_cta - 1u) / rows_per_cta, n_tiles), threads, smem_bytes, stream,
            w_bf16, n_rows, n_cols, x, n_tok, out
        );
    }
}

void launch_f32_gemm(
    cudaStream_t stream,
    const float* w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_F32, w_f32, nullptr, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }
    if (n_tok == 1u && qwen4_f32_gemv1_small_m(n_rows, n_cols)) {
        loopy_launch_pdl(qwen4_gemv_pf_enabled() ? qwen4_gemv_f32_1tok_small_m_kernel<true> : qwen4_gemv_f32_1tok_small_m_kernel<false>, n_rows, 256, 0, stream,
            w_f32, n_rows, n_cols, x, out
        );
        return;
    }
    if (n_tok <= 16u && n_rows <= 512u && n_cols >= 512u && (n_cols & 3u) == 0u) {
        loopy_launch_pdl(qwen4_gemm_f32_ntok_small_m_kernel<8>, dim3(n_rows, (n_tok + 7u) / 8u), 256, 0, stream,
            w_f32, n_rows, n_cols, x, n_tok, out
        );
        return;
    }
    const uint32_t n_warps = (n_rows <= 128u) ? 1u : ((n_rows <= 512u) ? 2u : 4u);
    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, n_cols);
    const size_t smem_bytes = ((n_cols & 3u) == 0u)
        ? (static_cast<size_t>(tc_max) * tile_cols * sizeof(float))
        : 0u;
    qwen4_gemm_f32_ntok_kernel<<<dim3((n_rows + n_warps - 1u) / n_warps, n_tiles), n_warps * 32u, smem_bytes, stream>>>(
        w_f32, n_rows, n_cols, x, n_tok, out
    );
}

void launch_qwen4_moe_routed_forward(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    void* plan_buf,
    float* slot_inter,
    float* slot_out,
    float* moe_out
) {
    if (n_tok == 0u || top_k == 0u || d == 0u || moe_ff == 0u) return;

    // Direct 1..16-token MoE path: bypasses Qwen4MoePlan, slot_out global roundtrip, and scatter_reduce!
    // Keeps Off (n_tok=1), MTP verify (n_tok=2..8), Suffix and Batch-2..16 bit-identical.
    if (n_tok <= 16u && d <= QWEN4_SMEM_MAX_HALFS && static_cast<size_t>(top_k) * moe_ff <= QWEN4_SMEM_MAX_HALFS) {
        const int px = ((qwen4_px_flags() & 2) && d <= QWEN4_SMEM_MAX_HALFS / 2u
                        && static_cast<size_t>(top_k) * moe_ff <= QWEN4_SMEM_MAX_HALFS / 2u) ? 1 : 0;
        const size_t x_elem = px ? sizeof(float) : sizeof(__half);
        const size_t gu_smem = static_cast<size_t>(d) * x_elem;
        const uint32_t rows = qwen4_moe_direct_rows(n_tok);
        loopy_launch_pdl(qwen4_moe_gate_up_kernel_for(px), dim3((moe_ff + rows - 1u) / rows, top_k, n_tok), rows * 32u, gu_smem, stream,
            topk_experts, n_tok, top_k, n_experts, d, moe_ff, x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            slot_inter,
            0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
        );
        const size_t dn_smem = static_cast<size_t>(top_k) * moe_ff * x_elem;
        loopy_launch_pdl(px ? qwen4_moe_1tok_down_reduce_kernel<true> : qwen4_moe_1tok_down_reduce_kernel<false>, dim3((d + rows - 1u) / rows, n_tok), rows * 64u, dn_smem, stream,
            topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff, slot_inter,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            moe_out,
            0, nullptr, nullptr, nullptr
        );
        return;
    }

    const uint32_t max_chunk_tok = (top_k > 0u) ? (QWEN4_MOE_MAX_PAIRS / top_k) : n_tok;
    const uint32_t chunk_cap = (max_chunk_tok > 0u) ? max_chunk_tok : 1u;
    Qwen4MoePlan* plan = reinterpret_cast<Qwen4MoePlan*>(plan_buf);
    const bool capturing = qwen4_is_stream_capturing(stream);

    for (uint32_t t_off = 0u; t_off < n_tok; t_off += chunk_cap) {
        const uint32_t tc_tok = qwen4_min_u32(chunk_cap, n_tok - t_off);
        const int32_t* t_exp = topk_experts + static_cast<size_t>(t_off) * top_k;
        const float* t_w = topk_weights + static_cast<size_t>(t_off) * top_k;
        const float* t_x = x + static_cast<size_t>(t_off) * d;
        float* t_out = moe_out + static_cast<size_t>(t_off) * d;

        if (tc_tok > 16u && !capturing) {
            if (qwen4_try_moe_mmq_prefill(
                    stream, t_exp, t_w, tc_tok, top_k, n_experts, d, moe_ff, t_x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    down_qtype, down_p0, down_p1, down_p2, down_p3,
                    plan, slot_out, t_out)) {
                continue;
            }
            if (qwen4_try_moe_cublas_prefill(
                    stream, t_exp, t_w, tc_tok, top_k, n_experts, d, moe_ff, t_x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    down_qtype, down_p0, down_p1, down_p2, down_p3,
                    plan, slot_out, t_out)) {
                continue;
            }
        }

        qwen4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
            t_exp, t_w, tc_tok, top_k, n_experts, plan
        );

        // Tight upper bound on active experts: at most min(n_experts, tc_tok * top_k, 256)!
        // Cuts empty CTA launches by 8x on MTP-4 and 4x on Batch-8!
        const uint32_t max_e = qwen4_min_u32(
            n_experts, qwen4_min_u32(tc_tok * top_k, QWEN4_MOE_MAX_EXPERTS)
        );
        const uint32_t max_pairs_per_tile = qwen4_min_u32(8u, tc_tok * top_k);

        const uint32_t gu_tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, d);
        const size_t gu_smem = static_cast<size_t>(max_pairs_per_tile) * gu_tile_cols * sizeof(__half);
        qwen4_moe_ntok_gate_up_swiglu_kernel<<<dim3((moe_ff + 3u) / 4u, max_e), 128, gu_smem, stream>>>(
            plan, d, moe_ff, t_x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            slot_inter
        );

        const uint32_t dn_tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, moe_ff);
        const size_t dn_smem = static_cast<size_t>(max_pairs_per_tile) * dn_tile_cols * sizeof(__half);
        qwen4_moe_ntok_down_kernel<<<dim3((d + 7u) / 8u, max_e), 256, dn_smem, stream>>>(
            plan, d, moe_ff, slot_inter,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            slot_out
        );

        const uint32_t red_gx = ((d & 3u) == 0u) ? ((d / 4u + 255u) / 256u) : ((d + 255u) / 256u);
        qwen4_moe_scatter_reduce_kernel<<<dim3(red_gx, tc_tok), 256, 0, stream>>>(
            t_exp, t_w, slot_out, tc_tok, top_k, n_experts, d, t_out
        );
    }
}

// 1..16-token routed MoE with the shared expert fused in as slot `top_k`.
// Returns 1 if handled, 0 if this shape/qtype needs the separate MoE + shexp calls.
int launch_qwen4_moe_shexp_fused(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    const float* sh_gate_inp,
    int sh_qtype,
    const void* sh_g_p0, const void* sh_g_p1,
    const void* sh_u_p0, const void* sh_u_p1,
    const void* sh_d_p0, const void* sh_d_p1,
    uint32_t shexp_ff,
    float* slot_inter,
    float* moe_out
) {
    static const bool disabled = getenv("LOOPY_QWEN4_NO_SHEXP_FUSE") != nullptr;
    if (disabled) return 0;
    if (n_tok == 0u || n_tok > 16u || top_k == 0u || top_k >= 16u || shexp_ff != moe_ff) return 0;
    if (sh_qtype != LOOPY_QTYPE_Q8_0 && sh_qtype != LOOPY_QTYPE_Q4_0) return 0;
    if (d > QWEN4_SMEM_MAX_HALFS || static_cast<size_t>(top_k + 1u) * moe_ff > QWEN4_SMEM_MAX_HALFS) return 0;
    if ((moe_ff % 32u) != 0u) return 0;
    const uint32_t slots = top_k + 1u;
    // slot_inter layout: [n_tok][slots][moe_ff] followed by n_tok shared-expert gate scalars.
    float* sh_gate_scratch = slot_inter + static_cast<size_t>(n_tok) * slots * moe_ff;
    const int px = ((qwen4_px_flags() & 2) && d <= QWEN4_SMEM_MAX_HALFS / 2u
                    && static_cast<size_t>(slots) * moe_ff <= QWEN4_SMEM_MAX_HALFS / 2u) ? 1 : 0;
    static const bool t2_fuse = getenv("LOOPY_QWEN4_MOE_T2_FUSE") == nullptr
        || getenv("LOOPY_QWEN4_MOE_T2_FUSE")[0] != '0';
    if (t2_fuse && n_tok == 2u && px && sh_qtype == LOOPY_QTYPE_Q8_0
        && d <= 2048u && (d & 7u) == 0u && top_k <= 16u && moe_ff == 512u) {
        const uint32_t row_tiles = (moe_ff + 3u) >> 2;
        const size_t gu_smem = static_cast<size_t>(d) * 2u * sizeof(float);
        loopy_launch_pdl(qwen4_moe_t2_gate_up_swiglu_px_kernel,
            row_tiles + 2u * top_k * row_tiles, 128, gu_smem, stream,
            topk_experts, top_k, n_experts, d, moe_ff, x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
        );
        const size_t dn_smem = static_cast<size_t>(top_k + 2u) * moe_ff * sizeof(float);
        loopy_launch_pdl(qwen4_moe_t2_down_reduce_px_kernel,
            (d + 3u) >> 2, 256, dn_smem, stream,
            topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch
        );
        return 1;
    }
    const size_t x_elem = px ? sizeof(float) : sizeof(__half);
    const size_t gu_smem = static_cast<size_t>(d) * x_elem;
    const uint32_t rows = qwen4_moe_direct_rows(n_tok);
    loopy_launch_pdl(qwen4_moe_gate_up_kernel_for(px), dim3((moe_ff + rows - 1u) / rows, slots, n_tok), rows * 32u, gu_smem, stream,
        topk_experts, n_tok, top_k, n_experts, d, moe_ff, x,
        gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
        up_qtype, up_p0, up_p1, up_p2, up_p3,
        slot_inter,
        sh_qtype, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
    );
    const size_t dn_smem = static_cast<size_t>(slots) * moe_ff * x_elem;
    loopy_launch_pdl(px ? qwen4_moe_1tok_down_reduce_kernel<true> : qwen4_moe_1tok_down_reduce_kernel<false>, dim3((d + rows - 1u) / rows, n_tok), rows * 64u, dn_smem, stream,
        topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff, slot_inter,
        down_qtype, down_p0, down_p1, down_p2, down_p3,
        moe_out,
        sh_qtype, sh_d_p0, sh_d_p1, sh_gate_scratch
    );
    return 1;
}

void launch_qwen4_shexp_swiglu_add(
    cudaStream_t stream,
    const float* x,
    const float* gate_inp_shexp,
    int qtype,
    const void* g_p0, const void* g_p1,
    const void* u_p0, const void* u_p1,
    const void* d_p0, const void* d_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* shexp_inter,
    float* out_accum
) {
    if (n_tok == 0u || d == 0u || shexp_ff == 0u) return;

    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_shexp_cublas_prefill(
                stream, x, gate_inp_shexp, qtype,
                g_p0, g_p1, u_p0, u_p1, d_p0, d_p1,
                d, shexp_ff, n_tok, shexp_inter, out_accum)) {
            return;
        }
    }

    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);

    {
        const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, d);
        const size_t smem_bytes = static_cast<size_t>(tc_max) * tile_cols * sizeof(__half);
        qwen4_shexp_gate_up_swiglu_ntok_kernel<<<dim3((shexp_ff + 3u) / 4u, n_tiles), 128, smem_bytes, stream>>>(
            x, qtype, g_p0, g_p1, u_p0, u_p1, d, shexp_ff, n_tok, shexp_inter
        );
    }

    {
        const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, shexp_ff);
        const size_t smem_bytes = static_cast<size_t>(tc_max) * tile_cols * sizeof(__half);
        qwen4_shexp_down_sigmoid_add_ntok_kernel<<<dim3((d + 3u) / 4u, n_tiles), 128, smem_bytes, stream>>>(
            x, gate_inp_shexp, shexp_inter, qtype, d_p0, d_p1, d, shexp_ff, n_tok, out_accum
        );
    }
}

} // extern "C"
