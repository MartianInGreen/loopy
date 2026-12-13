// DSpark drafter kernels for Inkling 2 Mini. The math follows loopy_core::CpuDSparkDrafter,
// which follows llama.cpp src/models/dflash.cpp and src/models/dspark.cpp.
//
// Rules, the same as inkling2.cu:
//   * Activations stay f32. Q8_0 int8 and BF16 weights convert to f32 without rounding, and the
//     Q8_0 block scale is applied with one fmaf per 8 element weight unit.
//   * Built with --fmad=false. Every fused multiply-add is an explicit fmaf, every other product
//     or sum is __fmul_rn / __fadd_rn.
//   * PDL: every kernel starts with LOOPY_PDL_ENTRY() and loads nothing before it. After it,
//     weights go through ds_ldw (ld.global.nc) and everything an earlier kernel may have written
//     goes through loopy_ld_act.
//   * Positions and tokens come from DsStep on the device, so a captured draft graph stays valid
//     for every step. Context K/V rows are indexed by absolute position, so rolling the drafter
//     back only moves n_ctx.
//
// The drafter only proposes tokens. The target verifies every draft, so the shortlist head and
// the arithmetic here never change the generated text, only the acceptance rate.
//
// Nothing here has run on a GPU yet.
#include "inkling2_dspark_api.h"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <utility>

#define DS_THREADS 256u
#define DS_WARPS (DS_THREADS / 32u)
#define DS_NEG_INF (-3.402823466e+38f)
#define DS_BAD static_cast<int32_t>(cudaErrorInvalidValue)

template <typename T>
__host__ __device__ __forceinline__ T* ds_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

// Weight load. The identifier w_qs marks weight loads for scripts/pdl_sass_scan.py.
template <typename T>
__device__ __forceinline__ T ds_ldw(const T* w_qs) {
    return __ldg(w_qs);
}

__device__ __forceinline__ float ds_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float ds_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// Sum over the CTA: warp tree, then warps in index order. Every thread gets the result.
__device__ __forceinline__ float ds_cta_sum(float part, float* s_w) {
    part = ds_warp_sum(part);
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = part;
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) tot = __fadd_rn(tot, s_w[w]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ds_cta_max(float part, float* s_w) {
    part = ds_warp_max(part);
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = part;
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) tot = fmaxf(tot, s_w[w]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ds_rms_inv(float ss, uint32_t n, float eps) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, static_cast<float>(n)), eps)));
}

__device__ __forceinline__ float ds_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float ds_silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}

// Dot of 8 weights with 8 activations: two interleaved chains, then one add.
__device__ __forceinline__ float ds_dot8(const float* w, float4 x0, float4 x1) {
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

// Exact int8 to f32 for byte `sel & 3` of u = q ^ 0x80808080.
#define DS_S8(u, sel) (__uint_as_float(__byte_perm((u), 0x4B000000u, (sel))) - 8388736.0f)

__device__ __forceinline__ float ds_ue4m3(uint32_t x) {
    const uint32_t c = x & 0x7Fu;
    if (c == 0u || c == 0x7Fu) return 0.0f;
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    const float sub = __fmul_rn(static_cast<float>(m), 1.953125e-3f);
    const float nrm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return e == 0u ? sub : nrm;
}

__device__ __forceinline__ uint32_t ds_ue4m3_up(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) return static_cast<uint32_t>(ceilf(s * 512.0f));
    const uint32_t b = __float_as_uint(s);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127;
    uint32_t m = ((b & 0x7FFFFFu) + 0xFFFFFu) >> 20;
    if (m == 8u) {
        m = 0u;
        ++e;
    }
    const uint32_t c = (static_cast<uint32_t>(e + 7) << 3) | m;
    return c > 0x7Eu ? 0x7Eu : c;
}

__device__ __forceinline__ uint32_t ds_e2m1_code(float v) {
    const float a = fabsf(v);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return (c != 0u && v < 0.0f) ? (c | 8u) : c;
}

__device__ __forceinline__ uint32_t ds_e2m1x2_code(float v0, float v1) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }"
        : "=h"(r)
        : "f"(v0), "f"(v1));
    uint32_t out = static_cast<uint32_t>(r) & 0xFFu;
    out &= 0x77u | (((out & 0x77u) + 0x77u) & 0x88u);
    return out;
#else
    return ds_e2m1_code(v0) | (ds_e2m1_code(v1) << 4);
#endif
}

__device__ __forceinline__ float2 ds_h2_to_f2(uint32_t h) {
    __half2 v;
    memcpy(&v, &h, 4u);
    return __half22float2(v);
}

__device__ __forceinline__ void ds_e2m1x8(uint32_t q, float* w) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t h;
        asm("{\n\t.reg .b8 b;\n\tcvt.u8.u32 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}" : "=r"(h) : "r"(q >> (8u * k)));
        const float2 f = ds_h2_to_f2(h);
        w[2u * k] = f.x;
        w[2u * k + 1u] = f.y;
    }
#else
    const uint32_t lo = q & 0x07070707u;
    const uint32_t hi = (q >> 4) & 0x07070707u;
    const uint32_t ylo = lo | (lo >> 4);
    const uint32_t yhi = hi | (hi >> 4);
    const uint32_t sel_lo = (ylo & 0xFFu) | ((ylo >> 8) & 0xFF00u);
    const uint32_t sel_hi = (yhi & 0xFFu) | ((yhi >> 8) & 0xFF00u);
    const uint32_t m_lo = __byte_perm(0x3E3C3800u, 0x46444240u, sel_lo) | ((q << 4) & 0x80808080u);
    const uint32_t m_hi = __byte_perm(0x3E3C3800u, 0x46444240u, sel_hi) | (q & 0x80808080u);
    const float2 f0 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x4000u) & 0xFF00FF00u);
    const float2 f1 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x5010u) & 0xFF00FF00u);
    const float2 f2 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x6020u) & 0xFF00FF00u);
    const float2 f3 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x7030u) & 0xFF00FF00u);
    w[0] = f0.x;
    w[1] = f0.y;
    w[2] = f1.x;
    w[3] = f1.y;
    w[4] = f2.x;
    w[5] = f2.y;
    w[6] = f3.x;
    w[7] = f3.y;
#endif
}

// Loads weight unit u (elements 8u .. 8u + 7) of a row. d receives the Q8_0 block scale.
__device__ __forceinline__ void ds_unit_load(const DsMat& m, size_t row, uint32_t u, float* w, float& d) {
    if (m.fmt == DS_FMT_Q8_0) {
        const uint8_t* rq = ds_p<const uint8_t>(m.qs) + row * m.n_cols;
        const unsigned short* rs = ds_p<const unsigned short>(m.scales) + row * (m.n_cols / 32u);
        const uint2 q = ds_ldw(reinterpret_cast<const uint2*>(rq) + u);
        d = __half2float(__ushort_as_half(ds_ldw(rs + (u >> 2))));
        const uint32_t u0 = q.x ^ 0x80808080u;
        const uint32_t u1 = q.y ^ 0x80808080u;
        w[0] = DS_S8(u0, 0x7540u);
        w[1] = DS_S8(u0, 0x7541u);
        w[2] = DS_S8(u0, 0x7542u);
        w[3] = DS_S8(u0, 0x7543u);
        w[4] = DS_S8(u1, 0x7540u);
        w[5] = DS_S8(u1, 0x7541u);
        w[6] = DS_S8(u1, 0x7542u);
        w[7] = DS_S8(u1, 0x7543u);
    } else if (m.fmt == DS_FMT_NVFP4) {
        const uint8_t* rq = ds_p<const uint8_t>(m.qs) + row * (m.n_cols / 2u);
        const uint8_t* rs = ds_p<const uint8_t>(m.scales) + row * (m.n_cols / 16u);
        const uint32_t q = ds_ldw(reinterpret_cast<const uint32_t*>(rq) + u);
        d = ds_ue4m3(ds_ldw(rs + (u >> 1)));
        ds_e2m1x8(q, w);
    } else if (m.fmt == DS_FMT_BF16) {
        const uint8_t* rq = ds_p<const uint8_t>(m.qs) + row * m.n_cols * 2u;
        const uint4 q = ds_ldw(reinterpret_cast<const uint4*>(rq) + u);
        w[0] = __uint_as_float(q.x << 16);
        w[1] = __uint_as_float(q.x & 0xFFFF0000u);
        w[2] = __uint_as_float(q.y << 16);
        w[3] = __uint_as_float(q.y & 0xFFFF0000u);
        w[4] = __uint_as_float(q.z << 16);
        w[5] = __uint_as_float(q.z & 0xFFFF0000u);
        w[6] = __uint_as_float(q.w << 16);
        w[7] = __uint_as_float(q.w & 0xFFFF0000u);
        d = 1.0f;
    } else {
        const float4* rq = reinterpret_cast<const float4*>(ds_p<const float>(m.qs) + row * m.n_cols);
        const float4 a = ds_ldw(rq + 2u * u);
        const float4 b = ds_ldw(rq + 2u * u + 1u);
        w[0] = a.x;
        w[1] = a.y;
        w[2] = a.z;
        w[3] = a.w;
        w[4] = b.x;
        w[5] = b.y;
        w[6] = b.z;
        w[7] = b.w;
        d = 1.0f;
    }
}

__device__ __forceinline__ float ds_unit_apply(uint32_t fmt, const float* w, float d, float4 x0, float4 x1, float acc) {
    const float p = ds_dot8(w, x0, x1);
    return (fmt == DS_FMT_Q8_0 || fmt == DS_FMT_NVFP4) ? fmaf(d, p, acc) : __fadd_rn(acc, p);
}

// One weight element as f32 (scaled for Q8_0 and NVFP4). For row gathers and embeddings.
__device__ __forceinline__ float ds_elem(const DsMat& m, size_t row, uint32_t i) {
    if (m.fmt == DS_FMT_Q8_0) {
        const signed char* q = ds_p<const signed char>(m.qs);
        const unsigned short* sc = ds_p<const unsigned short>(m.scales);
        const float d = __half2float(__ushort_as_half(ds_ldw(sc + row * (m.n_cols / 32u) + (i >> 5))));
        return __fmul_rn(d, static_cast<float>(ds_ldw(q + row * m.n_cols + i)));
    }
    if (m.fmt == DS_FMT_NVFP4) {
        const uint8_t* q = ds_p<const uint8_t>(m.qs) + row * (m.n_cols / 2u);
        const uint8_t* sc = ds_p<const uint8_t>(m.scales) + row * (m.n_cols / 16u);
        const uint32_t b = ds_ldw(q + (i >> 1));
        const uint32_t nib = (i & 1u) != 0u ? (b >> 4) : (b & 0xFu);
        const uint32_t cm = nib & 7u;
        const float mag = cm < 4u ? 0.5f * static_cast<float>(cm)
                                  : static_cast<float>(2u << ((cm - 4u) >> 1)) * ((cm & 1u) != 0u ? 1.5f : 1.0f);
        const float v = (nib & 8u) != 0u ? -mag : mag;
        const float d = ds_ue4m3(ds_ldw(sc + (i >> 4)));
        return __fmul_rn(d, v);
    }
    if (m.fmt == DS_FMT_BF16) {
        const unsigned short* q = ds_p<const unsigned short>(m.qs);
        return __uint_as_float(static_cast<uint32_t>(ds_ldw(q + row * m.n_cols + i)) << 16);
    }
    return ds_ldw(ds_p<const float>(m.qs) + row * m.n_cols + i);
}

// Row dot for NT tokens using CTA shared-memory staging for activations. Lane l walks
// chunks of 16 elements (uint4 for Q8_0) or 8-element weight units, reusing s_x across all
// 8 rows of the CTA (and across both gate & up in GLU).
template <uint32_t NT>
__device__ __forceinline__ void ds_row_dot_smem(
    const DsMat& m, size_t row, bool valid_row, const float* x, uint32_t x_stride, uint32_t n_tok,
    const DsMat* m2, float* s_x, uint32_t kchunk, float* acc, float* acc2
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t n_cols = m.n_cols;
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = 0.0f;
        if (m2 != nullptr) acc2[t] = 0.0f;
    }

    auto accum_mat = [&](const DsMat& mat, uint32_t k0, uint32_t kc, float* out_acc) {
        if (!valid_row) return;
        if (mat.fmt == DS_FMT_Q8_0 && (kc & 15u) == 0u && (mat.n_cols & 15u) == 0u && (mat.qs & 15u) == 0u) {
            const uint8_t* rq = ds_p<const uint8_t>(mat.qs) + row * mat.n_cols + k0;
            const unsigned short* rs = ds_p<const unsigned short>(mat.scales) + row * (mat.n_cols / 32u) + (k0 >> 5);
            const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
            const uint32_t n16 = kc >> 4;
            for (uint32_t p = lane; p < n16; p += 32u) {
                const uint4 q = ds_ldw(rq4 + p);
                const float sc = __half2float(__ushort_as_half(ds_ldw(rs + (p >> 1))));
                const uint32_t u0 = q.x ^ 0x80808080u;
                const uint32_t u1 = q.y ^ 0x80808080u;
                const uint32_t u2 = q.z ^ 0x80808080u;
                const uint32_t u3 = q.w ^ 0x80808080u;
                float w0[8], w1[8];
                w0[0] = DS_S8(u0, 0x7540u); w0[1] = DS_S8(u0, 0x7541u);
                w0[2] = DS_S8(u0, 0x7542u); w0[3] = DS_S8(u0, 0x7543u);
                w0[4] = DS_S8(u1, 0x7540u); w0[5] = DS_S8(u1, 0x7541u);
                w0[6] = DS_S8(u1, 0x7542u); w0[7] = DS_S8(u1, 0x7543u);
                w1[0] = DS_S8(u2, 0x7540u); w1[1] = DS_S8(u2, 0x7541u);
                w1[2] = DS_S8(u2, 0x7542u); w1[3] = DS_S8(u2, 0x7543u);
                w1[4] = DS_S8(u3, 0x7540u); w1[5] = DS_S8(u3, 0x7541u);
                w1[6] = DS_S8(u3, 0x7542u); w1[7] = DS_S8(u3, 0x7543u);
                const uint32_t elem = p << 4;
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    if (t < n_tok) {
                        const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * kchunk + elem);
                        const float d0 = ds_dot8(w0, sx4[0], sx4[1]);
                        const float d1 = ds_dot8(w1, sx4[2], sx4[3]);
                        out_acc[t] = fmaf(sc, __fadd_rn(d0, d1), out_acc[t]);
                    }
                }
            }
            return;
        }
        if (mat.fmt == DS_FMT_NVFP4 && (kc & 31u) == 0u && (mat.n_cols & 31u) == 0u && (mat.qs & 15u) == 0u) {
            const uint8_t* rq = ds_p<const uint8_t>(mat.qs) + row * (mat.n_cols >> 1) + (k0 >> 1);
            const uint8_t* rs = ds_p<const uint8_t>(mat.scales) + row * (mat.n_cols >> 4) + (k0 >> 4);
            const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
            const uint16_t* rs16 = reinterpret_cast<const uint16_t*>(rs);
            const uint32_t n32 = kc >> 5;
            for (uint32_t p = lane; p < n32; p += 32u) {
                const uint4 q = ds_ldw(rq4 + p);
                const uint32_t sc = ds_ldw(rs16 + p);
                float w0[8], w1[8], w2[8], w3[8];
                ds_e2m1x8(q.x, w0);
                ds_e2m1x8(q.y, w1);
                ds_e2m1x8(q.z, w2);
                ds_e2m1x8(q.w, w3);
                const float d0 = ds_ue4m3(sc & 0xFFu);
                const float d1 = ds_ue4m3((sc >> 8) & 0xFFu);
                const uint32_t elem = p << 5;
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    if (t < n_tok) {
                        const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * kchunk + elem);
                        const float p0 = __fadd_rn(ds_dot8(w0, sx4[0], sx4[1]), ds_dot8(w1, sx4[2], sx4[3]));
                        out_acc[t] = fmaf(d0, p0, out_acc[t]);
                        const float p1 = __fadd_rn(ds_dot8(w2, sx4[4], sx4[5]), ds_dot8(w3, sx4[6], sx4[7]));
                        out_acc[t] = fmaf(d1, p1, out_acc[t]);
                    }
                }
            }
            return;
        }
        const uint32_t u0 = k0 >> 3;
        const uint32_t nu = kc >> 3;
        float w[8];
        float d;
        for (uint32_t u = lane; u < nu; u += 32u) {
            ds_unit_load(mat, row, u0 + u, w, d);
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                if (t < n_tok) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * kchunk) + 2u * u;
                    out_acc[t] = ds_unit_apply(mat.fmt, w, d, sx4[0], sx4[1], out_acc[t]);
                }
            }
        }
    };

    for (uint32_t k0 = 0u; k0 < n_cols; k0 += kchunk) {
        const uint32_t kc = min(kchunk, n_cols - k0);
        const uint32_t kc4 = kc >> 2;
        for (uint32_t t = 0u; t < NT; ++t) {
            if (t < n_tok) {
                const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride + k0);
                float4* dst4 = reinterpret_cast<float4*>(s_x + static_cast<size_t>(t) * kchunk);
                for (uint32_t i = tid; i < kc4; i += blockDim.x) {
                    dst4[i] = loopy_ld_act(src4 + i);
                }
            }
        }
        __syncthreads();
        accum_mat(m, k0, kc, acc);
        if (m2 != nullptr) accum_mat(*m2, k0, kc, acc2);
        if (k0 + kchunk < n_cols) __syncthreads();
    }
    if (!valid_row) return;
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = ds_warp_sum(acc[t]);
        if (m2 != nullptr) acc2[t] = ds_warp_sum(acc2[t]);
    }
}

// NEOX rotation of one head held in shared memory. Pairs (i, i + rope_dim / 2).
__device__ __forceinline__ void ds_rope_pair(float* h, uint32_t i, uint32_t rope_dim, uint32_t pos, float theta) {
    const uint32_t half = rope_dim / 2u;
    const float inv_freq = __fdiv_rn(1.0f, powf(theta, __fdiv_rn(2.0f * static_cast<float>(i), static_cast<float>(rope_dim))));
    const float ang = __fmul_rn(static_cast<float>(pos), inv_freq);
    float s, c;
    sincosf(ang, &s, &c);
    const float x0 = h[i];
    const float x1 = h[i + half];
    h[i] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
    h[i + half] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
}

// ---------------------------------------------------------------------------
// Block input
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) ds_embed_kernel(DsEmbedArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_WARPS];
    const uint32_t j = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    DsStep* st = ds_p<DsStep>(a.st);
    float* out = ds_p<float>(a.out) + static_cast<size_t>(j) * a.d;
    const float* gamma = ds_p<const float>(a.gamma);
    if (j == 0u) {
        uint32_t tok = loopy_ld_act(&st->anchor);
        if (tok >= a.embd.n_rows) tok = a.embd.n_rows - 1u;
        float part = 0.0f;
        for (uint32_t i = tid; i < a.d; i += blockDim.x) {
            const float v = ds_elem(a.embd, tok, i);
            part = fmaf(v, v, part);
        }
        const float inv = ds_rms_inv(ds_cta_sum(part, s_w), a.d, a.eps);
        for (uint32_t i = tid; i < a.d; i += blockDim.x) {
            float v = __fmul_rn(__fmul_rn(ds_elem(a.embd, tok, i), inv), ds_ldw(gamma + i));
            if (a.emb_scale != 0.0f) v = __fmul_rn(v, a.emb_scale);
            out[i] = v;
        }
        float* state = ds_p<float>(a.state);
        for (uint32_t i = tid; i < a.rank; i += blockDim.x) state[i] = 0.0f;
        if (tid == 0u) st->prev = tok;
    } else {
        const float* mask = ds_p<const float>(a.mask) + static_cast<size_t>(j - 1u) * a.d;
        for (uint32_t i = tid; i < a.d; i += blockDim.x) {
            float v = ds_ldw(mask + i);
            if (a.emb_scale != 0.0f) v = __fmul_rn(v, a.emb_scale);
            out[i] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Residual add and RMS norm
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) ds_norm_kernel(DsNormArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_WARPS];
    const uint32_t t = blockIdx.x;
    const size_t off = static_cast<size_t>(t) * a.d;
    const float* pa = ds_p<const float>(a.a) + off;
    const float* pb = a.b ? ds_p<const float>(a.b) + off : nullptr;
    float* sum_out = a.sum_out ? ds_p<float>(a.sum_out) + off : nullptr;
    float part = 0.0f;
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        float v = loopy_ld_act(pa + i);
        if (pb) v = __fadd_rn(v, loopy_ld_act(pb + i));
        if (sum_out) sum_out[i] = v;
        part = fmaf(v, v, part);
    }
    const float inv = ds_rms_inv(ds_cta_sum(part, s_w), a.d, a.eps);
    const float* gamma = ds_p<const float>(a.gamma);
    float* out = ds_p<float>(a.out) + off;
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        // The same thread wrote sum_out[i] above, so reading it back is ordered.
        float v;
        if (sum_out) {
            v = sum_out[i];
        } else {
            v = loopy_ld_act(pa + i);
            if (pb) v = __fadd_rn(v, loopy_ld_act(pb + i));
        }
        out[i] = __fmul_rn(__fmul_rn(v, inv), ds_ldw(gamma + i));
    }
}

// ---------------------------------------------------------------------------
// Dense GEMV for 1..16 tokens. One row per warp, eight rows per CTA.
// ---------------------------------------------------------------------------

template <uint32_t NT, uint32_t KCHUNK>
__global__ void __launch_bounds__(256) ds_gemv_kernel(DsGemvArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float ds_gemv_smem[NT * KCHUNK];
    uint32_t si = 0u;
    while (si + 1u < a.n_seg && blockIdx.x >= a.seg[si + 1u].cta0) ++si;
    const DsSeg& s = a.seg[si];
    const uint32_t row = (blockIdx.x - s.cta0) * DS_WARPS + (threadIdx.x >> 5);
    const bool valid_row = row < s.w.n_rows;
    const float* x = ds_p<const float>(s.x);
    float acc[NT];
    float acc2[NT];
    ds_row_dot_smem<NT>(
        s.w, row, valid_row, x, a.x_stride, a.n_tok, s.glu ? &s.w2 : nullptr, ds_gemv_smem, KCHUNK, acc, acc2
    );
    if (!valid_row) return;
    const uint32_t lane = threadIdx.x & 31u;
    float b = 0.0f;
    if (s.bias) b = ds_ldw(ds_p<const float>(s.bias) + row);
    float* out = ds_p<float>(s.out);
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        if (t < a.n_tok && lane == t) {
            float y = acc[t];
            if (s.glu) y = __fmul_rn(ds_silu(y), acc2[t]);
            if (s.bias) y = __fadd_rn(y, b);
            out[static_cast<size_t>(t) * s.out_stride + row] = y;
        }
    }
}

// ---------------------------------------------------------------------------
// Block attention (2-pass Split-K online softmax over f16 context KV).
// Split kernel grid: (n_splits * n_kv_heads, len), 256 threads.
// Reduce kernel grid: (n_heads, len), head_dim threads.
// ---------------------------------------------------------------------------

#define DS_ATTN_MAX_SPLITS 64u
#define DS_ATTN_DEFAULT_SPLITS 32u
#define DS_ATTN_MAX_GQA 16u

template <uint32_t GQ = 0u, uint32_t PER = 0u>
__global__ void __launch_bounds__(256) ds_attn_split_kernel(DsAttnArgs a, uint32_t n_splits) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float ds_attn_smem[];
    const uint32_t s_id = blockIdx.x / a.n_kv_heads;
    const uint32_t kvh = blockIdx.x % a.n_kv_heads;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t hd = PER != 0u ? (PER << 5) : a.head_dim;
    const uint32_t per = PER != 0u ? PER : (hd >> 5);
    const uint32_t G = GQ != 0u ? GQ : (a.n_heads / a.n_kv_heads);
    const uint32_t L = a.len;
    const uint32_t q_dim = a.n_heads * hd;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const DsStep* st = ds_p<const DsStep>(a.st);
    const uint32_t n = loopy_ld_act(&st->n_ctx);

    const uint32_t p_lo = (a.window > 0u && n + 1u > a.window) ? n + 1u - a.window : 0u;
    const uint32_t n_c = n - p_lo;
    const uint32_t n_keys = n_c + L;
    const uint32_t per_s = (n_keys + n_splits - 1u) / n_splits;
    const uint32_t k0 = min(n_keys, s_id * per_s);
    const uint32_t k1 = min(n_keys, k0 + per_s);

    float* scratch = ds_p<float>(a.scratch);
    const uint32_t pstride = hd + 2u;
    if (k0 >= k1) {
        if (tid < G) {
            const uint32_t h = kvh * G + tid;
            const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
            scratch[pb + hd] = DS_NEG_INF;
            scratch[pb + hd + 1u] = 0.0f;
        }
        return;
    }

    float* s_q = ds_attn_smem;                 // [G][hd]
    float* s_k = s_q + G * hd;                 // [L][hd]
    float* s_v = s_k + L * hd;                 // [L][hd]

    const float* q_raw = ds_p<const float>(a.q);
    const float* k_raw = ds_p<const float>(a.k);
    const float* v_raw = ds_p<const float>(a.v);
    const float* qn_w = ds_p<const float>(a.q_norm);
    const float* kn_w = ds_p<const float>(a.k_norm);
    for (uint32_t vi = warp; vi < G + L; vi += DS_WARPS) {
        const float* src;
        const float* gw;
        float* dst;
        if (vi < G) {
            src = q_raw + static_cast<size_t>(t) * q_dim + (kvh * G + vi) * hd;
            gw = qn_w;
            dst = s_q + vi * hd;
        } else {
            src = k_raw + static_cast<size_t>(vi - G) * kv_dim + kvh * hd;
            gw = kn_w;
            dst = s_k + (vi - G) * hd;
        }
        float ss = 0.0f;
        for (uint32_t i = lane; i < hd; i += 32u) {
            const float v = loopy_ld_act(src + i);
            ss = fmaf(v, v, ss);
        }
        const float inv = ds_rms_inv(ds_warp_sum(ss), hd, a.eps);
        for (uint32_t i = lane; i < hd; i += 32u) {
            dst[i] = __fmul_rn(__fmul_rn(loopy_ld_act(src + i), inv), ds_ldw(gw + i));
        }
    }
    for (uint32_t e = tid; e < L * hd; e += blockDim.x) {
        const uint32_t j = e / hd;
        const uint32_t i = e % hd;
        s_v[e] = loopy_ld_act(v_raw + static_cast<size_t>(j) * kv_dim + kvh * hd + i);
    }
    __syncthreads();
    const uint32_t half = a.rope_dim / 2u;
    for (uint32_t e = tid; e < (G + L) * half; e += blockDim.x) {
        const uint32_t vi = e / half;
        const uint32_t i = e % half;
        if (vi < G) {
            ds_rope_pair(s_q + vi * hd, i, a.rope_dim, n + t, a.theta);
        } else {
            ds_rope_pair(s_k + (vi - G) * hd, i, a.rope_dim, n + (vi - G), a.theta);
        }
    }
    __syncthreads();

    const __half* ctx_k = ds_p<const __half>(a.ctx_k);
    const __half* ctx_v = ds_p<const __half>(a.ctx_v);
    const bool kv_vec4 = (per == 4u) && (((a.ctx_k | a.ctx_v) & 7u) == 0u) && ((kv_dim & 3u) == 0u);
    const uint32_t c0 = lane * per;

    if constexpr (GQ != 0u && PER != 0u) {
        float m_w[GQ];
        float l_w[GQ];
        float acc[GQ][PER];
        float q_reg[GQ][PER];
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            m_w[g] = DS_NEG_INF;
            l_w[g] = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) {
                acc[g][m] = 0.0f;
                q_reg[g][m] = s_q[g * hd + c0 + m];
            }
        }
        for (uint32_t kk = k0 + warp; kk < k1; kk += DS_WARPS) {
            float key[PER];
            if (kk < n_c) {
                const __half* gkey = ctx_k + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
                if constexpr (PER == 4u) {
                    if (kv_vec4) {
                        const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gkey) + lane);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                        key[0] = f0.x; key[1] = f0.y; key[2] = f1.x; key[3] = f1.y;
                    } else {
#pragma unroll
                        for (uint32_t m = 0u; m < PER; ++m) key[m] = __half2float(loopy_ld_act(gkey + c0 + m));
                    }
                } else {
#pragma unroll
                    for (uint32_t m = 0u; m < PER; ++m) key[m] = __half2float(loopy_ld_act(gkey + c0 + m));
                }
            } else {
                const float* sk = s_k + (kk - n_c) * hd + c0;
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) key[m] = sk[m];
            }

            float wt[GQ];
#pragma unroll
            for (uint32_t g = 0u; g < GQ; ++g) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) dot = fmaf(q_reg[g][m], key[m], dot);
                const float score = __fmul_rn(ds_warp_sum(dot), a.scale);
                if (score > m_w[g]) {
                    const float alpha = expf(__fsub_rn(m_w[g], score));
                    l_w[g] = __fadd_rn(__fmul_rn(l_w[g], alpha), 1.0f);
#pragma unroll
                    for (uint32_t m = 0u; m < PER; ++m) acc[g][m] = __fmul_rn(acc[g][m], alpha);
                    m_w[g] = score;
                    wt[g] = 1.0f;
                } else {
                    const float w = expf(__fsub_rn(score, m_w[g]));
                    l_w[g] = __fadd_rn(l_w[g], w);
                    wt[g] = w;
                }
            }

            float val[PER];
            if (kk < n_c) {
                const __half* gval = ctx_v + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
                if constexpr (PER == 4u) {
                    if (kv_vec4) {
                        const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gval) + lane);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                        val[0] = f0.x; val[1] = f0.y; val[2] = f1.x; val[3] = f1.y;
                    } else {
#pragma unroll
                        for (uint32_t m = 0u; m < PER; ++m) val[m] = __half2float(loopy_ld_act(gval + c0 + m));
                    }
                } else {
#pragma unroll
                    for (uint32_t m = 0u; m < PER; ++m) val[m] = __half2float(loopy_ld_act(gval + c0 + m));
                }
            } else {
                const float* sv = s_v + (kk - n_c) * hd + c0;
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) val[m] = sv[m];
            }
#pragma unroll
            for (uint32_t g = 0u; g < GQ; ++g) {
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) {
                    acc[g][m] = fmaf(wt[g], val[m], acc[g][m]);
                }
            }
        }

        __syncthreads();
        float* s_o = ds_attn_smem;                 // [DS_WARPS][hd]
        float* s_m = s_o + DS_WARPS * hd;          // [DS_WARPS]
        float* s_l = s_m + DS_WARPS;               // [DS_WARPS]
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            if (lane == 0u) {
                s_m[warp] = m_w[g];
                s_l[warp] = l_w[g];
            }
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) {
                s_o[warp * hd + c0 + m] = acc[g][m];
            }
            __syncthreads();
            const uint32_t h = kvh * GQ + g;
            const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
            float m_sp = DS_NEG_INF;
#pragma unroll
            for (uint32_t w = 0u; w < DS_WARPS; ++w) m_sp = fmaxf(m_sp, s_m[w]);
            float alpha[DS_WARPS];
            float l_sp = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < DS_WARPS; ++w) {
                const float aw = (s_l[w] > 0.0f) ? expf(__fsub_rn(s_m[w], m_sp)) : 0.0f;
                alpha[w] = aw;
                l_sp = __fadd_rn(l_sp, __fmul_rn(s_l[w], aw));
            }
            for (uint32_t c = tid; c < hd; c += blockDim.x) {
                float o = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < DS_WARPS; ++w) o = fmaf(alpha[w], s_o[w * hd + c], o);
                scratch[pb + c] = o;
            }
            if (tid == 0u) {
                scratch[pb + hd] = l_sp > 0.0f ? m_sp : DS_NEG_INF;
                scratch[pb + hd + 1u] = l_sp;
            }
            if (g + 1u < GQ) __syncthreads();
        }
        return;
    }

    float m_w[DS_ATTN_MAX_GQA];
    float l_w[DS_ATTN_MAX_GQA];
    float acc[4u * (DS_MAX_HEAD_DIM / 32u)];
    for (uint32_t g = 0u; g < G; ++g) {
        m_w[g] = DS_NEG_INF;
        l_w[g] = 0.0f;
    }
    for (uint32_t e = 0u; e < G * per; ++e) acc[e] = 0.0f;

    float q_reg[4u * (DS_MAX_HEAD_DIM / 32u)];
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t m = 0u; m < per; ++m) {
            q_reg[g * per + m] = s_q[g * hd + c0 + m];
        }
    }

    for (uint32_t kk = k0 + warp; kk < k1; kk += DS_WARPS) {
        float key[4];
        if (kk < n_c) {
            const __half* gkey = ctx_k + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
            if (kv_vec4) {
                const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gkey) + lane);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                key[0] = f0.x; key[1] = f0.y; key[2] = f1.x; key[3] = f1.y;
            } else {
                for (uint32_t m = 0u; m < per; ++m) key[m] = __half2float(loopy_ld_act(gkey + c0 + m));
            }
        } else {
            const float* sk = s_k + (kk - n_c) * hd + c0;
            for (uint32_t m = 0u; m < per; ++m) key[m] = sk[m];
        }

        float wt[DS_ATTN_MAX_GQA];
        for (uint32_t g = 0u; g < G; ++g) {
            float dot = 0.0f;
            for (uint32_t m = 0u; m < per; ++m) dot = fmaf(q_reg[g * per + m], key[m], dot);
            const float score = __fmul_rn(ds_warp_sum(dot), a.scale);
            if (score > m_w[g]) {
                const float alpha = expf(__fsub_rn(m_w[g], score));
                l_w[g] = __fadd_rn(__fmul_rn(l_w[g], alpha), 1.0f);
                for (uint32_t m = 0u; m < per; ++m) acc[g * per + m] = __fmul_rn(acc[g * per + m], alpha);
                m_w[g] = score;
                wt[g] = 1.0f;
            } else {
                const float w = expf(__fsub_rn(score, m_w[g]));
                l_w[g] = __fadd_rn(l_w[g], w);
                wt[g] = w;
            }
        }

        float val[4];
        if (kk < n_c) {
            const __half* gval = ctx_v + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
            if (kv_vec4) {
                const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gval) + lane);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                val[0] = f0.x; val[1] = f0.y; val[2] = f1.x; val[3] = f1.y;
            } else {
                for (uint32_t m = 0u; m < per; ++m) val[m] = __half2float(loopy_ld_act(gval + c0 + m));
            }
        } else {
            const float* sv = s_v + (kk - n_c) * hd + c0;
            for (uint32_t m = 0u; m < per; ++m) val[m] = sv[m];
        }
        for (uint32_t g = 0u; g < G; ++g) {
            for (uint32_t m = 0u; m < per; ++m) {
                acc[g * per + m] = fmaf(wt[g], val[m], acc[g * per + m]);
            }
        }
    }

    __syncthreads();
    float* s_o = ds_attn_smem;                 // [DS_WARPS][hd]
    float* s_m = s_o + DS_WARPS * hd;          // [DS_WARPS]
    float* s_l = s_m + DS_WARPS;               // [DS_WARPS]
    for (uint32_t g = 0u; g < G; ++g) {
        if (lane == 0u) {
            s_m[warp] = m_w[g];
            s_l[warp] = l_w[g];
        }
        for (uint32_t m = 0u; m < per; ++m) {
            s_o[warp * hd + c0 + m] = acc[g * per + m];
        }
        __syncthreads();
        const uint32_t h = kvh * G + g;
        const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
        float m_sp = DS_NEG_INF;
        for (uint32_t w = 0u; w < DS_WARPS; ++w) m_sp = fmaxf(m_sp, s_m[w]);
        float alpha[DS_WARPS];
        float l_sp = 0.0f;
        for (uint32_t w = 0u; w < DS_WARPS; ++w) {
            const float aw = (s_l[w] > 0.0f) ? expf(__fsub_rn(s_m[w], m_sp)) : 0.0f;
            alpha[w] = aw;
            l_sp = __fadd_rn(l_sp, __fmul_rn(s_l[w], aw));
        }
        for (uint32_t c = tid; c < hd; c += blockDim.x) {
            float o = 0.0f;
            for (uint32_t w = 0u; w < DS_WARPS; ++w) o = fmaf(alpha[w], s_o[w * hd + c], o);
            scratch[pb + c] = o;
        }
        if (tid == 0u) {
            scratch[pb + hd] = l_sp > 0.0f ? m_sp : DS_NEG_INF;
            scratch[pb + hd + 1u] = l_sp;
        }
        if (g + 1u < G) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) ds_attn_reduce_kernel(DsAttnArgs a, uint32_t n_splits) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_ATTN_MAX_SPLITS];
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t pstride = hd + 2u;
    const float* scratch = ds_p<const float>(a.scratch);
    const size_t hbase = (static_cast<size_t>(t) * a.n_heads + h) * n_splits * pstride;

    if (tid < 32u) {
        float m_loc = DS_NEG_INF;
        float l_loc = 0.0f;
        for (uint32_t s = tid; s < n_splits; s += 32u) {
            const float ms = scratch[hbase + static_cast<size_t>(s) * pstride + hd];
            const float ls = scratch[hbase + static_cast<size_t>(s) * pstride + hd + 1u];
            if (ls > 0.0f) {
                if (ms > m_loc) {
                    l_loc = __fadd_rn(__fmul_rn(l_loc, expf(__fsub_rn(m_loc, ms))), ls);
                    m_loc = ms;
                } else {
                    l_loc = __fadd_rn(l_loc, __fmul_rn(ls, expf(__fsub_rn(ms, m_loc))));
                }
            }
        }
        const float m_all = ds_warp_max(m_loc);
        const float l_contrib = (l_loc > 0.0f) ? __fmul_rn(l_loc, expf(__fsub_rn(m_loc, m_all))) : 0.0f;
        const float l_all = ds_warp_sum(l_contrib);
        const float inv_l = l_all > 0.0f ? __fdiv_rn(1.0f, l_all) : 0.0f;
        if (tid == 0u) s_w[0] = m_all;
        __syncwarp();
        const float mg = s_w[0];
        __syncwarp();
        for (uint32_t s = tid; s < n_splits; s += 32u) {
            const float ms = scratch[hbase + static_cast<size_t>(s) * pstride + hd];
            const float ls = scratch[hbase + static_cast<size_t>(s) * pstride + hd + 1u];
            s_w[s] = (ls > 0.0f) ? __fmul_rn(expf(__fsub_rn(ms, mg)), inv_l) : 0.0f;
        }
    }
    __syncthreads();

    if (tid >= hd) return;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) acc = fmaf(w, scratch[hbase + static_cast<size_t>(s) * pstride + tid], acc);
    }
    ds_p<float>(a.out)[(static_cast<size_t>(t) * a.n_heads + h) * hd + tid] = acc;
}

// ---------------------------------------------------------------------------
// Context injection
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) ds_ctx_mix_kernel(DsMixArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_WARPS];
    __shared__ float s_mix[DS_MAX_FEATS];
    const uint32_t o = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (threadIdx.x < a.n_feats) s_mix[threadIdx.x] = ds_ldw(ds_p<const float>(a.mix[o]) + threadIdx.x);
    __syncthreads();
    float* out = ds_p<float>(a.out[o]) + static_cast<size_t>(t) * a.d;
    float part = 0.0f;
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t f = 0u; f < a.n_feats; ++f) {
            v = fmaf(s_mix[f], loopy_ld_act(ds_p<const float>(a.feats[f]) + static_cast<size_t>(t) * a.d + i), v);
        }
        out[i] = v;
        part = fmaf(v, v, part);
    }
    const float inv = ds_rms_inv(ds_cta_sum(part, s_w), a.d, a.eps);
    const float* gamma = ds_p<const float>(a.gamma[o]);
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        out[i] = __fmul_rn(__fmul_rn(out[i], inv), ds_ldw(gamma + i));
    }
}

__global__ void __launch_bounds__(128) ds_ctx_store_kernel(DsStoreArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_h[DS_MAX_HEAD_DIM];
    __shared__ float s_w[4];
    const uint32_t l = blockIdx.x / a.n_kv_heads;
    const uint32_t kvh = blockIdx.x % a.n_kv_heads;
    const uint32_t t = blockIdx.y;
    const uint32_t hd = a.head_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const DsStep* st = ds_p<const DsStep>(a.st);
    const uint32_t pos = loopy_ld_act(&st->inj_pos0) + t;
    if (pos >= a.cap) return;

    const float* kr = ds_p<const float>(a.k_raw[l]) + static_cast<size_t>(t) * kv_dim + kvh * hd;
    const float* vr = ds_p<const float>(a.v_raw[l]) + static_cast<size_t>(t) * kv_dim + kvh * hd;
    float part = 0.0f;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = loopy_ld_act(kr + i);
        part = fmaf(v, v, part);
    }
    const float inv = ds_rms_inv(ds_cta_sum(part, s_w), hd, a.eps);
    const float* gw = ds_p<const float>(a.k_norm[l]);
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        s_h[i] = __fmul_rn(__fmul_rn(loopy_ld_act(kr + i), inv), ds_ldw(gw + i));
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < a.rope_dim / 2u; i += blockDim.x) {
        ds_rope_pair(s_h, i, a.rope_dim, pos, a.theta);
    }
    __syncthreads();
    __half* ck = ds_p<__half>(a.ctx_k[l]) + static_cast<size_t>(pos) * kv_dim + kvh * hd;
    __half* cv = ds_p<__half>(a.ctx_v[l]) + static_cast<size_t>(pos) * kv_dim + kvh * hd;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        ck[i] = __float2half_rn(s_h[i]);
        cv[i] = __float2half_rn(loopy_ld_act(vr + i));
    }
    if (blockIdx.x == 0u) {
        const float* fi = ds_p<const float>(a.f_rnn_in) + static_cast<size_t>(t) * a.d;
        float* fo = ds_p<float>(a.f_rnn) + static_cast<size_t>(pos % DS_F_RNN_ROWS) * a.d;
        for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) fo[i] = loopy_ld_act(fi + i);
    }
}

// ---------------------------------------------------------------------------
// Shortlist head
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ds_short_id(const uint32_t* ids, uint32_t n_base, uint32_t r) {
    return r < n_base ? r : loopy_ld_act(ids + (r - n_base));
}

__device__ __forceinline__ uint32_t ds_live_rows(const DsStep* st, uint32_t cap) {
    return min(cap, loopy_ld_act(&st->n_short));
}

template <uint32_t NT, uint32_t KCHUNK>
__global__ void __launch_bounds__(256) ds_base_kernel(DsBaseArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float ds_base_smem[NT * KCHUNK];
    const uint32_t r = blockIdx.x * DS_WARPS + (threadIdx.x >> 5);
    const bool valid_row = r < ds_live_rows(ds_p<const DsStep>(a.st), a.n_short);
    const uint32_t id = valid_row ? ds_short_id(ds_p<const uint32_t>(a.ids), a.n_base, r) : 0u;
    float acc[NT];
    ds_row_dot_smem<NT>(
        a.out_w, id, valid_row, ds_p<const float>(a.x) + a.d, a.d, a.n_tok, nullptr, ds_base_smem, KCHUNK, acc, nullptr
    );
    if (!valid_row) return;
    const uint32_t lane = threadIdx.x & 31u;
    float* base = ds_p<float>(a.base);
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        if (t < a.n_tok && lane == t) base[static_cast<size_t>(t) * a.n_short + r] = acc[t];
    }
}

__global__ void __launch_bounds__(256) ds_joint_kernel(DsJointArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float ds_joint_smem[];
    const uint32_t R = a.rank;
    const uint32_t d = a.d;
    const DsStep* st = ds_p<const DsStep>(a.st);
    const uint32_t prev = loopy_ld_act(&st->prev);
    const uint32_t n = loopy_ld_act(&st->n_ctx);
    const float* state = ds_p<const float>(a.state);
    const float* h = ds_p<const float>(a.h) + static_cast<size_t>(a.slot) * d;
    const float* fr = ds_p<const float>(a.f_rnn) + static_cast<size_t>((n + DS_F_RNN_ROWS - 1u) % DS_F_RNN_ROWS) * d;
    float* x = ds_joint_smem;
    for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) {
        x[i] = loopy_ld_act(state + i);
        x[R + i] = ds_elem(a.w1, prev, i);
    }
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        x[2u * R + i] = loopy_ld_act(h + i);
        x[2u * R + d + i] = loopy_ld_act(fr + i);
    }
    __syncthreads();
    const uint32_t row = blockIdx.x * DS_WARPS + (threadIdx.x >> 5);
    if (row >= a.w.n_rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_units = a.w.n_cols / 8u;
    float acc = 0.0f;
    float w[8];
    float dq;
    for (uint32_t u = lane; u < n_units; u += 32u) {
        ds_unit_load(a.w, row, u, w, dq);
        const float4* xp = reinterpret_cast<const float4*>(x) + 2u * u;
        acc = ds_unit_apply(a.w.fmt, w, dq, xp[0], xp[1], acc);
    }
    acc = ds_warp_sum(acc);
    if (lane == 0u) {
        ds_p<float>(a.out)[row] = __fadd_rn(acc, ds_ldw(ds_p<const float>(a.bias) + row));
    }
}

// Online (max, token, sum) merge. Ties keep the lower token id.
__device__ __forceinline__ void ds_lse_merge(float& m, uint32_t& id, float& s, float m2, uint32_t id2, float s2) {
    if (s2 == 0.0f) return;
    if (s == 0.0f) {
        m = m2;
        id = id2;
        s = s2;
        return;
    }
    if (m2 > m) {
        s = fmaf(s, expf(__fsub_rn(m, m2)), s2);
        m = m2;
        id = id2;
    } else {
        s = fmaf(s2, expf(__fsub_rn(m2, m)), s);
        if (m2 == m && id2 < id) id = id2;
    }
}

template <uint32_t LPR>
__global__ void __launch_bounds__(256) ds_markov_kernel(DsMarkovArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_m[DS_MAX_RANK];
    __shared__ float s_pm[DS_WARPS];
    __shared__ float s_ps[DS_WARPS];
    __shared__ uint32_t s_pi[DS_WARPS];
    const uint32_t R = a.rank;
    const float* j = ds_p<const float>(a.j);
    for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) s_m[i] = tanhf(loopy_ld_act(j + 2u * R + i));
    if (blockIdx.x == 0u) {
        // Nothing in this launch reads the state, and the next joint launch runs after it.
        float* state = ds_p<float>(a.state);
        for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) {
            const float g = ds_sigmoid(loopy_ld_act(j + i));
            const float c = tanhf(loopy_ld_act(j + R + i));
            // cand + gate * (state - cand), rounded like the CPU reference.
            state[i] = __fadd_rn(c, __fmul_rn(g, __fsub_rn(loopy_ld_act(state + i), c)));
        }
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t sub = lane & (LPR - 1u);
    constexpr uint32_t RPG = 32u / LPR;
    const uint32_t wslot = lane / LPR;
    constexpr uint32_t R_CTA = DS_WARPS * RPG;
    const uint32_t row0 = blockIdx.x * DS_MARKOV_RPC;
    const uint32_t row1 = min(row0 + DS_MARKOV_RPC, ds_live_rows(ds_p<const DsStep>(a.st), a.n_short));
    const uint32_t* ids = ds_p<const uint32_t>(a.ids);
    const float* base = ds_p<const float>(a.base) + static_cast<size_t>(a.slot - 1u) * a.n_short;
    const float* b2 = a.b2 ? ds_p<const float>(a.b2) : nullptr;
    float* cols = a.cols ? ds_p<float>(a.cols) + static_cast<size_t>(a.slot - 1u) * a.n_short : nullptr;
    const float inv_cap = a.softcap > 0.0f ? __fdiv_rn(1.0f, a.softcap) : 0.0f;
    const uint32_t n_units = R / 8u;

    float m = DS_NEG_INF;
    float s = 0.0f;
    uint32_t best = 0xFFFFFFFFu;
    for (uint32_t r0_step = row0 + warp * RPG; r0_step < row1; r0_step += R_CTA) {
        const uint32_t r = r0_step + wslot;
        const bool row_ok = r < row1;
        const uint32_t id = row_ok ? ds_short_id(ids, a.n_base, r) : 0u;
        float acc = 0.0f;
        if (row_ok) {
            if (a.w2.fmt == DS_FMT_NVFP4 && (R & 31u) == 0u && (a.w2.qs & 15u) == 0u) {
                const uint8_t* rq = ds_p<const uint8_t>(a.w2.qs) + static_cast<size_t>(id) * (R >> 1);
                const uint16_t* rs = reinterpret_cast<const uint16_t*>(
                    ds_p<const uint8_t>(a.w2.scales) + static_cast<size_t>(id) * (R >> 4)
                );
                const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
                const uint32_t n32 = R >> 5;
                for (uint32_t p = sub; p < n32; p += LPR) {
                    const uint4 q = ds_ldw(rq4 + p);
                    const uint32_t sc = ds_ldw(rs + p);
                    float w0[8], w1[8], w2[8], w3[8];
                    ds_e2m1x8(q.x, w0);
                    ds_e2m1x8(q.y, w1);
                    ds_e2m1x8(q.z, w2);
                    ds_e2m1x8(q.w, w3);
                    const float d0 = ds_ue4m3(sc & 0xFFu);
                    const float d1 = ds_ue4m3((sc >> 8) & 0xFFu);
                    const float4* xp = reinterpret_cast<const float4*>(s_m) + (p << 3);
                    const float p0 = __fadd_rn(ds_dot8(w0, xp[0], xp[1]), ds_dot8(w1, xp[2], xp[3]));
                    acc = fmaf(d0, p0, acc);
                    const float p1 = __fadd_rn(ds_dot8(w2, xp[4], xp[5]), ds_dot8(w3, xp[6], xp[7]));
                    acc = fmaf(d1, p1, acc);
                }
            } else if (a.w2.fmt == DS_FMT_Q8_0 && (R & 15u) == 0u && (a.w2.qs & 15u) == 0u) {
                const uint8_t* rq = ds_p<const uint8_t>(a.w2.qs) + static_cast<size_t>(id) * R;
                const uint16_t* rs = reinterpret_cast<const uint16_t*>(
                    ds_p<const unsigned short>(a.w2.scales) + static_cast<size_t>(id) * (R >> 5)
                );
                const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
                const uint32_t n16 = R >> 4;
                for (uint32_t p = sub; p < n16; p += LPR) {
                    const uint4 q = ds_ldw(rq4 + p);
                    const float sc = __half2float(__ushort_as_half(ds_ldw(rs + (p >> 1))));
                    const uint32_t u0 = q.x ^ 0x80808080u;
                    const uint32_t u1 = q.y ^ 0x80808080u;
                    const uint32_t u2 = q.z ^ 0x80808080u;
                    const uint32_t u3 = q.w ^ 0x80808080u;
                    float w0[8] = {
                        DS_S8(u0, 0x7540u), DS_S8(u0, 0x7541u), DS_S8(u0, 0x7542u), DS_S8(u0, 0x7543u),
                        DS_S8(u1, 0x7540u), DS_S8(u1, 0x7541u), DS_S8(u1, 0x7542u), DS_S8(u1, 0x7543u),
                    };
                    float w1[8] = {
                        DS_S8(u2, 0x7540u), DS_S8(u2, 0x7541u), DS_S8(u2, 0x7542u), DS_S8(u2, 0x7543u),
                        DS_S8(u3, 0x7540u), DS_S8(u3, 0x7541u), DS_S8(u3, 0x7542u), DS_S8(u3, 0x7543u),
                    };
                    const float4* xp = reinterpret_cast<const float4*>(s_m) + (p << 2);
                    acc = fmaf(sc, __fadd_rn(ds_dot8(w0, xp[0], xp[1]), ds_dot8(w1, xp[2], xp[3])), acc);
                }
            } else {
                float w[8];
                float dq;
                for (uint32_t u = sub; u < n_units; u += LPR) {
                    ds_unit_load(a.w2, id, u, w, dq);
                    const float4* xp = reinterpret_cast<const float4*>(s_m) + 2u * u;
                    acc = ds_unit_apply(a.w2.fmt, w, dq, xp[0], xp[1], acc);
                }
            }
        }
#pragma unroll
        for (uint32_t o = LPR >> 1; o > 0u; o >>= 1) {
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
        }
        if (row_ok && sub == 0u) {
            if (b2) acc = __fadd_rn(acc, ds_ldw(b2 + id));
            float col = __fadd_rn(loopy_ld_act(base + r), acc);
            if (a.softcap > 0.0f) col = __fmul_rn(tanhf(__fmul_rn(col, inv_cap)), a.softcap);
            if (cols) cols[r] = col;
            ds_lse_merge(m, best, s, col, id, 1.0f);
        }
    }
    for (uint32_t o = LPR; o < 32u; o <<= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const uint32_t i2 = __shfl_xor_sync(0xffffffffu, best, o);
        const float s2 = __shfl_xor_sync(0xffffffffu, s, o);
        ds_lse_merge(m, best, s, m2, i2, s2);
    }
    if (lane == 0u) {
        s_pm[warp] = m;
        s_pi[warp] = best;
        s_ps[warp] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bm = s_pm[0];
        uint32_t bi = s_pi[0];
        float bs = s_ps[0];
        for (uint32_t w = 1u; w < DS_WARPS; ++w) ds_lse_merge(bm, bi, bs, s_pm[w], s_pi[w], s_ps[w]);
        ds_p<float>(a.part_val)[blockIdx.x] = bm;
        ds_p<uint32_t>(a.part_idx)[blockIdx.x] = bi;
        ds_p<float>(a.part_sum)[blockIdx.x] = bs;
    }
}

__global__ void __launch_bounds__(256) ds_mat_to_nvfp4_kernel(
    DsMat src, uint8_t* dst_qs, uint8_t* dst_scales, uint64_t n_blocks
) {
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= n_blocks) return;
    const uint64_t bpr = src.n_cols / 64u;
    const size_t row = static_cast<size_t>(blk / bpr);
    const uint32_t c0 = static_cast<uint32_t>(blk % bpr) * 64u;
    uint32_t out_w[8];
    uint8_t sc[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t col0 = c0 + s * 16u;
        float w[16];
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float v = ds_elem(src, row, col0 + i);
            w[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        const uint32_t code = ds_ue4m3_up(__fdiv_rn(amax, 6.0f));
        const float inv = code != 0u ? __fdiv_rn(1.0f, ds_ue4m3(code)) : 0.0f;
        sc[s] = static_cast<uint8_t>(code);
        uint32_t qw0 = 0u;
        uint32_t qw1 = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            qw0 |= ds_e2m1x2_code(w[2u * k] * inv, w[2u * k + 1u] * inv) << (8u * k);
            qw1 |= ds_e2m1x2_code(w[8u + 2u * k] * inv, w[8u + 2u * k + 1u] * inv) << (8u * k);
        }
        out_w[2u * s] = qw0;
        out_w[2u * s + 1u] = qw1;
    }
    memcpy(dst_qs + blk * 32u, out_w, 32u);
    memcpy(dst_scales + blk * 4u, sc, 4u);
}

__global__ void __launch_bounds__(256) ds_mat_to_q8_0_kernel(
    DsMat src, uint8_t* dst_qs, uint16_t* dst_scales, uint64_t n_blocks
) {
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= n_blocks) return;
    const uint64_t bpr = src.n_cols / 32u;
    const size_t row = static_cast<size_t>(blk / bpr);
    const uint32_t c0 = static_cast<uint32_t>(blk % bpr) * 32u;
    float w[32];
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = ds_elem(src, row, c0 + i);
        w[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const __half dh = __float2half_rn(__fdiv_rn(amax, 127.0f));
    const float ds = __half2float(dh);
    const float inv = ds > 0.0f ? __fdiv_rn(1.0f, ds) : 0.0f;
    int8_t out_q[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const int qi = __float2int_rn(__fmul_rn(w[i], inv));
        out_q[i] = static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
    }
    memcpy(dst_qs + blk * 32u, out_q, 32u);
    dst_scales[blk] = __half_as_ushort(dh);
}

__global__ void __launch_bounds__(32) ds_argmax_kernel(DsArgmaxArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x;
    const float* pv = ds_p<const float>(a.part_val);
    const uint32_t* pi = ds_p<const uint32_t>(a.part_idx);
    const float* ps = ds_p<const float>(a.part_sum);
    float m = DS_NEG_INF;
    float s = 0.0f;
    uint32_t id = 0xFFFFFFFFu;
    for (uint32_t c = lane; c < a.n_part; c += 32u) {
        ds_lse_merge(m, id, s, loopy_ld_act(pv + c), loopy_ld_act(pi + c), loopy_ld_act(ps + c));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const uint32_t i2 = __shfl_xor_sync(0xffffffffu, id, o);
        const float s2 = __shfl_xor_sync(0xffffffffu, s, o);
        ds_lse_merge(m, id, s, m2, i2, s2);
    }
    if (lane == 0u) {
        DsStep* st = ds_p<DsStep>(a.st);
        st->tok[a.slot - 1u] = id;
        st->conf[a.slot - 1u] = s > 0.0f ? __fdiv_rn(1.0f, s) : 0.0f;
        st->prev = id;
    }
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

template <typename... KArgs, typename... Args>
static int32_t ds_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, uint64_t stream, Args&&... args) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    return static_cast<int32_t>(loopy_launch_pdl(kernel, grid, block, smem, s, std::forward<Args>(args)...));
}

static bool ds_mat_ok(const DsMat& m) {
    if (m.qs == 0u || m.n_rows == 0u || m.n_cols == 0u || m.n_cols % 8u != 0u) return false;
    if (m.fmt == DS_FMT_Q8_0) return m.scales != 0u && m.n_cols % 32u == 0u;
    if (m.fmt == DS_FMT_NVFP4) return m.scales != 0u && m.n_cols % 64u == 0u;
    return m.fmt == DS_FMT_F32 || m.fmt == DS_FMT_BF16;
}

extern "C" int32_t loopy_cuda_ds_embed(uint64_t stream, const DsEmbedArgs* args) {
    const DsEmbedArgs a = *args;
    if (a.len == 0u || a.len > DS_MAX_TOK || a.embd.n_cols != a.d || !ds_mat_ok(a.embd)) return DS_BAD;
    if (a.embd.fmt == DS_FMT_BF16) return DS_BAD;
    return ds_launch(ds_embed_kernel, dim3(a.len), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_norm(uint64_t stream, const DsNormArgs* args) {
    const DsNormArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > DS_MAX_TOK || a.d == 0u) return DS_BAD;
    return ds_launch(ds_norm_kernel, dim3(a.n_tok), dim3(256), 0, stream, a);
}

template <uint32_t NT, uint32_t KCHUNK>
static int32_t ds_gemv_nt(uint64_t stream, const DsGemvArgs& a, uint32_t grid) {
    return ds_launch(ds_gemv_kernel<NT, KCHUNK>, dim3(grid), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_gemv(uint64_t stream, const DsGemvArgs* args) {
    DsGemvArgs a = *args;
    if (a.n_seg == 0u || a.n_seg > DS_MAX_SEGS || a.n_tok == 0u || a.n_tok > DS_MAX_TOK) return DS_BAD;
    if (a.x_stride % 4u != 0u) return DS_BAD;
    uint32_t grid = 0u;
    for (uint32_t i = 0u; i < a.n_seg; ++i) {
        DsSeg& s = a.seg[i];
        if (!ds_mat_ok(s.w) || s.w.n_cols > a.x_stride || s.out == 0u || s.x == 0u) return DS_BAD;
        if (s.glu && (!ds_mat_ok(s.w2) || s.w2.n_rows != s.w.n_rows || s.w2.n_cols != s.w.n_cols)) return DS_BAD;
        if (s.x % 16u != 0u) return DS_BAD;
        s.cta0 = grid;
        s.n_cta = (s.w.n_rows + DS_WARPS - 1u) / DS_WARPS;
        grid += s.n_cta;
    }
    switch (a.n_tok) {
        case 1u: return ds_gemv_nt<1, 512>(stream, a, grid);
        case 2u: return ds_gemv_nt<2, 512>(stream, a, grid);
        case 3u: return ds_gemv_nt<3, 512>(stream, a, grid);
        case 4u: return ds_gemv_nt<4, 512>(stream, a, grid);
        case 5u:
        case 6u:
        case 7u:
        case 8u: return ds_gemv_nt<8, 512>(stream, a, grid);
        default: return ds_gemv_nt<16, 256>(stream, a, grid);
    }
}

extern "C" int32_t loopy_cuda_ds_attn(uint64_t stream, const DsAttnArgs* args) {
    const DsAttnArgs a = *args;
    if (a.len == 0u || a.len > DS_MAX_TOK || a.n_kv_heads == 0u || a.n_heads % a.n_kv_heads != 0u) return DS_BAD;
    if (a.head_dim == 0u || a.head_dim % 32u != 0u || a.head_dim > DS_MAX_HEAD_DIM) return DS_BAD;
    if (a.rope_dim > a.head_dim || a.rope_dim % 2u != 0u) return DS_BAD;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    if (G > DS_ATTN_MAX_GQA || G * (a.head_dim / 32u) > 4u * (DS_MAX_HEAD_DIM / 32u)) return DS_BAD;
    const uint32_t n_splits = (a.scratch_keys > 0u && a.scratch_keys <= DS_ATTN_MAX_SPLITS)
        ? a.scratch_keys
        : DS_ATTN_DEFAULT_SPLITS;
    const size_t smem_p1 = static_cast<size_t>(G + 2u * a.len) * a.head_dim;
    const size_t smem_p2 = static_cast<size_t>(DS_WARPS) * (a.head_dim + 2u);
    const size_t smem = (smem_p1 > smem_p2 ? smem_p1 : smem_p2) * sizeof(float);
    if (smem > 48u * 1024u) return DS_BAD;
    const dim3 grid_split(n_splits * a.n_kv_heads, a.len);
    const uint32_t per = a.head_dim >> 5;
    int32_t err;
    if (per == 4u && G == 1u) {
        err = ds_launch(ds_attn_split_kernel<1u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 2u) {
        err = ds_launch(ds_attn_split_kernel<2u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 3u) {
        err = ds_launch(ds_attn_split_kernel<3u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 4u) {
        err = ds_launch(ds_attn_split_kernel<4u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 6u) {
        err = ds_launch(ds_attn_split_kernel<6u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 8u) {
        err = ds_launch(ds_attn_split_kernel<8u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 1u) {
        err = ds_launch(ds_attn_split_kernel<1u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 2u) {
        err = ds_launch(ds_attn_split_kernel<2u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 3u) {
        err = ds_launch(ds_attn_split_kernel<3u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 4u) {
        err = ds_launch(ds_attn_split_kernel<4u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else {
        err = ds_launch(ds_attn_split_kernel<0u, 0u>, grid_split, dim3(256), smem, stream, a, n_splits);
    }
    if (err != 0) return err;
    return ds_launch(ds_attn_reduce_kernel, dim3(a.n_heads, a.len), dim3(a.head_dim), 0, stream, a, n_splits);
}

extern "C" int32_t loopy_cuda_ds_ctx_mix(uint64_t stream, const DsMixArgs* args) {
    const DsMixArgs a = *args;
    if (a.n_feats == 0u || a.n_feats > DS_MAX_FEATS || a.n_out == 0u || a.n_out > DS_MAX_SEGS) return DS_BAD;
    if (a.n_tok == 0u || a.n_tok > DS_MAX_TOK || a.d == 0u) return DS_BAD;
    return ds_launch(ds_ctx_mix_kernel, dim3(a.n_out, a.n_tok), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_ctx_store(uint64_t stream, const DsStoreArgs* args) {
    const DsStoreArgs a = *args;
    if (a.n_layers == 0u || a.n_layers > DS_MAX_LAYERS || a.n_tok == 0u || a.n_tok > DS_MAX_TOK) return DS_BAD;
    if (a.head_dim == 0u || a.head_dim > DS_MAX_HEAD_DIM || a.rope_dim > a.head_dim || a.rope_dim % 2u != 0u) return DS_BAD;
    return ds_launch(ds_ctx_store_kernel, dim3(a.n_layers * a.n_kv_heads, a.n_tok), dim3(128), 0, stream, a);
}

template <uint32_t NT, uint32_t KCHUNK>
static int32_t ds_base_nt(uint64_t stream, const DsBaseArgs& a) {
    const uint32_t grid = (a.n_short + DS_WARPS - 1u) / DS_WARPS;
    return ds_launch(ds_base_kernel<NT, KCHUNK>, dim3(grid), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_base(uint64_t stream, const DsBaseArgs* args) {
    const DsBaseArgs a = *args;
    if (a.n_tok == 0u || a.n_tok >= DS_MAX_TOK || a.n_short == 0u || a.n_base > a.n_short) return DS_BAD;
    if (!ds_mat_ok(a.out_w) || a.out_w.n_cols != a.d || a.d % 4u != 0u) return DS_BAD;
    if (a.n_base > a.out_w.n_rows || (a.n_short > a.n_base && a.ids == 0u)) return DS_BAD;
    if (a.n_tok <= 1u) return ds_base_nt<1, 1024>(stream, a);
    if (a.n_tok <= 4u) return ds_base_nt<4, 1024>(stream, a);
    if (a.n_tok <= 8u) return ds_base_nt<8, 512>(stream, a);
    return ds_base_nt<16, 256>(stream, a);
}

extern "C" int32_t loopy_cuda_ds_joint(uint64_t stream, const DsJointArgs* args) {
    const DsJointArgs a = *args;
    if (a.slot == 0u || a.slot >= DS_MAX_TOK || a.rank == 0u || a.rank > DS_MAX_RANK) return DS_BAD;
    if (!ds_mat_ok(a.w) || !ds_mat_ok(a.w1) || a.w1.n_cols != a.rank) return DS_BAD;
    if (a.w.n_cols != 2u * a.rank + 2u * a.d || a.w.n_rows != 3u * a.rank || a.bias == 0u) return DS_BAD;
    const size_t smem = static_cast<size_t>(a.w.n_cols) * sizeof(float);
    if (smem > 48u * 1024u) return DS_BAD;
    const uint32_t grid = (a.w.n_rows + DS_WARPS - 1u) / DS_WARPS;
    return ds_launch(ds_joint_kernel, dim3(grid), dim3(256), smem, stream, a);
}

extern "C" int32_t loopy_cuda_ds_markov(uint64_t stream, const DsMarkovArgs* args, uint32_t* out_n_cta) {
    const DsMarkovArgs a = *args;
    if (a.slot == 0u || a.slot >= DS_MAX_TOK || a.rank == 0u || a.rank > DS_MAX_RANK || a.rank % 8u != 0u) return DS_BAD;
    if (!ds_mat_ok(a.w2) || a.w2.n_cols != a.rank || a.n_short == 0u || a.n_base > a.n_short) return DS_BAD;
    if (a.n_short > a.n_base && a.ids == 0u) return DS_BAD;
    const uint32_t grid = (a.n_short + DS_MARKOV_RPC - 1u) / DS_MARKOV_RPC;
    if (out_n_cta) *out_n_cta = grid;
    if ((a.rank % 64u) == 0u) {
        return ds_launch(ds_markov_kernel<8u>, dim3(grid), dim3(256), 0, stream, a);
    }
    return ds_launch(ds_markov_kernel<32u>, dim3(grid), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_argmax(uint64_t stream, const DsArgmaxArgs* args) {
    const DsArgmaxArgs a = *args;
    if (a.slot == 0u || a.slot >= DS_MAX_TOK || a.n_part == 0u) return DS_BAD;
    return ds_launch(ds_argmax_kernel, dim3(1), dim3(32), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_mat_to_nvfp4(
    uint64_t stream, const DsMat* src, uint64_t dst_qs, uint64_t dst_scales
) {
    if (src == nullptr || dst_qs == 0u || dst_scales == 0u) return DS_BAD;
    const DsMat s = *src;
    if (!ds_mat_ok(s) || (s.n_cols % 64u) != 0u) return DS_BAD;
    const uint64_t n_blocks = static_cast<uint64_t>(s.n_rows) * (s.n_cols / 64u);
    if (n_blocks == 0u) return 0;
    const uint64_t grid = (n_blocks + 255u) / 256u;
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ds_mat_to_nvfp4_kernel, dim3(static_cast<uint32_t>(grid)), dim3(256), 0u,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        s, ds_p<uint8_t>(dst_qs), ds_p<uint8_t>(dst_scales), n_blocks
    ));
}

extern "C" int32_t loopy_cuda_ds_mat_to_q8_0(
    uint64_t stream, const DsMat* src, uint64_t dst_qs, uint64_t dst_scales
) {
    if (src == nullptr || dst_qs == 0u || dst_scales == 0u) return DS_BAD;
    const DsMat s = *src;
    if (!ds_mat_ok(s) || (s.n_cols % 32u) != 0u) return DS_BAD;
    const uint64_t n_blocks = static_cast<uint64_t>(s.n_rows) * (s.n_cols / 32u);
    if (n_blocks == 0u) return 0;
    const uint64_t grid = (n_blocks + 255u) / 256u;
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ds_mat_to_q8_0_kernel, dim3(static_cast<uint32_t>(grid)), dim3(256), 0u,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        s, ds_p<uint8_t>(dst_qs), ds_p<uint16_t>(dst_scales), n_blocks
    ));
}
