// Inkling 2 batched decode kernels (up to INK2B_MAX_BATCH concurrent requests).
//
// Supports F16 and FP8 E4M3 KV caches, split-K flash decoding with heterogeneous sequence
// positions per active slot, short-conv history rings, batched embeddings, output RMS norm,
// and soft-capped greedy argmax. Uses __ldcg (loopy_ld_act) for dynamic activations/KV/state
// and __ldg (ink2b_ldw) for immutable weights.
#include "inkling2_batch_api.h"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define INK2B_THREADS 256u
#define INK2B_WARPS (INK2B_THREADS / 32u)
#define INK2B_NEG_INF (__int_as_float(0xff800000))
#define INK2B_BAD static_cast<int32_t>(cudaErrorInvalidValue)

static_assert(sizeof(Ink2BatchState) == 2568, "Ink2BatchState layout");
static_assert(sizeof(Ink2BatchEmbedArgs) == 72, "Ink2BatchEmbedArgs layout");
static_assert(sizeof(Ink2BatchKvQuantArgs) == 80, "Ink2BatchKvQuantArgs layout");
static_assert(sizeof(Ink2BatchAttnArgs) == 264, "Ink2BatchAttnArgs layout");
static_assert(sizeof(Ink2BatchPostArgs) == 80, "Ink2BatchPostArgs layout");
static_assert(sizeof(Ink2BatchNormArgs) == 40, "Ink2BatchNormArgs layout");
static_assert(sizeof(Ink2BatchArgmaxArgs) == 32, "Ink2BatchArgmaxArgs layout");
static_assert(sizeof(Ink2BatchCombinePostArgs) == 96, "Ink2BatchCombinePostArgs layout");
static_assert(sizeof(Ink2BatchArgmaxPartArgs) == 40, "Ink2BatchArgmaxPartArgs layout");

template <typename T>
static __host__ __device__ __forceinline__ T* ink2b_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

template <typename T>
static __device__ __forceinline__ T ink2b_ldw(const T* p) {
    return __ldg(p);
}

static __device__ __forceinline__ float ink2b_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float ink2b_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float ink2b_cta_sum(float v, float* s_w) {
    const uint32_t tid = threadIdx.x;
    v = ink2b_warp_sum(v);
    if ((tid & 31u) == 0u) s_w[tid >> 5] = v;
    __syncthreads();
    if (tid == 0u) {
        float t = s_w[0];
        for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) t = __fadd_rn(t, s_w[w]);
        s_w[0] = t;
    }
    __syncthreads();
    return s_w[0];
}

static __device__ __forceinline__ float ink2b_rms_inv(float ss, uint32_t n, float eps) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, static_cast<float>(n)), eps)));
}

static __device__ __forceinline__ float ink2b_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

static __device__ __forceinline__ float ink2b_ue4m3(uint32_t c) {
    if (c == 0u) return 0.0f;
    const int e = static_cast<int>(c >> 3) - 7;
    const float m = 1.0f + static_cast<float>(c & 7u) * 0.125f;
    return ldexpf(m, e);
}

static __device__ __forceinline__ float ink2b_e2m1(uint32_t nib) {
    const uint32_t cm = nib & 7u;
    const float mag = cm < 4u ? 0.5f * static_cast<float>(cm)
                              : static_cast<float>(2u << ((cm - 4u) >> 1)) * ((cm & 1u) != 0u ? 1.5f : 1.0f);
    return (nib & 8u) != 0u ? -mag : mag;
}

static __device__ __forceinline__ float ink2b_embed_val(const Ink2Mat& embd, uint32_t tok, uint32_t i) {
    const uint32_t n = embd.n_cols;
    if (embd.fmt == INK2_FMT_Q8_0) {
        const unsigned short* sc = ink2b_p<const unsigned short>(embd.scales);
        const signed char* q = ink2b_p<const signed char>(embd.qs);
        const float d = __half2float(__ushort_as_half(ink2b_ldw(sc + static_cast<size_t>(tok) * (n / 32u) + (i >> 5))));
        return __fmul_rn(d, static_cast<float>(ink2b_ldw(q + static_cast<size_t>(tok) * n + i)));
    }
    if (embd.fmt == INK2_FMT_NVFP4) {
        const uint8_t* q = ink2b_p<const uint8_t>(embd.qs) + static_cast<size_t>(tok) * (n / 2u);
        const uint8_t* sc = ink2b_p<const uint8_t>(embd.scales) + static_cast<size_t>(tok) * (n / 16u);
        const uint32_t b = ink2b_ldw(q + (i >> 1));
        const uint32_t nib = (i & 1u) != 0u ? (b >> 4) : (b & 0xFu);
        return __fmul_rn(ink2b_e2m1(nib), ink2b_ue4m3(ink2b_ldw(sc + (i >> 4))));
    }
    if (embd.fmt == INK2_FMT_BF16) {
        return __uint_as_float(
            static_cast<uint32_t>(ink2b_ldw(ink2b_p<const unsigned short>(embd.qs) + static_cast<size_t>(tok) * n + i)) << 16
        );
    }
    return ink2b_ldw(ink2b_p<const float>(embd.qs) + static_cast<size_t>(tok) * n + i);
}

static __device__ __forceinline__ float ink2b_conv_read(
    const float* hist_slot, uint32_t pos0, int tau, uint32_t hist_rows, uint32_t hist_stride, uint32_t ch
) {
    const int64_t p = static_cast<int64_t>(pos0) + tau;
    if (p < 0) return 0.0f;
    const uint32_t r = static_cast<uint32_t>(p) % hist_rows;
    return loopy_ld_act(hist_slot + static_cast<size_t>(r) * hist_stride + ch);
}

static __device__ __forceinline__ uint32_t ink2b_block_size(uint32_t n_keys, uint32_t n_splits) {
    if (n_splits <= 1u) return n_keys > INK2B_MIN_BLOCK ? n_keys : INK2B_MIN_BLOCK;
    const uint32_t per = (n_keys + n_splits - 2u) / (n_splits - 1u);
    const uint32_t b = ((per + INK2B_MIN_BLOCK - 1u) / INK2B_MIN_BLOCK) * INK2B_MIN_BLOCK;
    return b > INK2B_MIN_BLOCK ? b : INK2B_MIN_BLOCK;
}

static __device__ __forceinline__ void ink2b_h8(uint4 r, float* o) {
    const __half* h = reinterpret_cast<const __half*>(&r);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) o[i] = __half2float(h[i]);
}

static __device__ __forceinline__ void ink2b_fp8x8_raw(uint2 r, float* o) {
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const __nv_fp8x2_storage_t lo = static_cast<__nv_fp8x2_storage_t>((r.x >> (16u * i)) & 0xFFFFu);
        const __nv_fp8x2_storage_t hi = static_cast<__nv_fp8x2_storage_t>((r.y >> (16u * i)) & 0xFFFFu);
        const __half2_raw hl = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
        const __half2_raw hh = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
        const float2 fl = __half22float2(*reinterpret_cast<const __half2*>(&hl));
        const float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&hh));
        o[2u * i] = fl.x;
        o[2u * i + 1u] = fl.y;
        o[4u + 2u * i] = fh.x;
        o[4u + 2u * i + 1u] = fh.y;
    }
}

struct Ink2bAttnState {
    float m;
    float l;
    float acc[8];
};

static __device__ __forceinline__ void ink2b_attn_merge(Ink2bAttnState& lo, const Ink2bAttnState& hi) {
    const float m = fmaxf(lo.m, hi.m);
    if (m == INK2B_NEG_INF) return;
    const float fl = lo.m == INK2B_NEG_INF ? 0.0f : expf(__fsub_rn(lo.m, m));
    const float fh = hi.m == INK2B_NEG_INF ? 0.0f : expf(__fsub_rn(hi.m, m));
    lo.l = __fadd_rn(__fmul_rn(lo.l, fl), __fmul_rn(hi.l, fh));
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        lo.acc[i] = __fadd_rn(__fmul_rn(lo.acc[i], fl), __fmul_rn(hi.acc[i], fh));
    }
    lo.m = m;
}

template <uint32_t GQ>
static __device__ __forceinline__ void ink2b_attn_accum_key(
    const float kw[8],
    const float vw[8],
    float k_scale,
    float v_scale,
    bool has_rel,
    bool fast_rel,
    const float* rb,
    const float rb_val[4],
    const float* rf,
    const float rf_reg[GQ],
    const float4 q0_reg[GQ],
    const float4 q1_reg[GQ],
    const float sink_g[GQ],
    Ink2bAttnState stt[GQ],
    uint32_t lpk,
    uint32_t sub,
    uint32_t sub_mask,
    uint32_t rel_dim
) {
#pragma unroll
    for (uint32_t g = 0u; g < GQ; ++g) {
        const float4 q0 = q0_reg[g];
        const float4 q1 = q1_reg[g];
        float dot = fmaf(kw[0], q0.x, fmaf(kw[1], q0.y, fmaf(kw[2], q0.z, fmaf(kw[3], q0.w,
                    fmaf(kw[4], q1.x, fmaf(kw[5], q1.y, fmaf(kw[6], q1.z, __fmul_rn(kw[7], q1.w))))))));
        float bias = 0.0f;
        if (has_rel) {
            if (fast_rel) {
                bias = sub < rel_dim ? __fmul_rn(rb_val[0], rf_reg[g]) : 0.0f;
            } else if (lpk >= 4u) {
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t j = sub + k * lpk;
                    if (j < rel_dim) bias = fmaf(rb_val[k], rf[g * 16u + j], bias);
                }
            } else {
                for (uint32_t j = sub; j < rel_dim; j += lpk) {
                    bias = fmaf(ink2b_ldw(rb + j), rf[g * 16u + j], bias);
                }
            }
        }
        for (uint32_t o = lpk >> 1; o > 0u; o >>= 1) {
            dot = __fadd_rn(dot, __shfl_xor_sync(sub_mask, dot, o));
            bias = __fadd_rn(bias, __shfl_xor_sync(sub_mask, bias, o));
        }
        const float sc_val = __fadd_rn(__fmul_rn(dot, k_scale), __fsub_rn(bias, sink_g[g]));
        const float mn = fmaxf(stt[g].m, sc_val);
        const float fl = stt[g].m == INK2B_NEG_INF ? 0.0f : expf(__fsub_rn(stt[g].m, mn));
        const float p = expf(__fsub_rn(sc_val, mn));
        const float pv = __fmul_rn(p, v_scale);
        stt[g].l = fmaf(stt[g].l, fl, p);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) stt[g].acc[i] = fmaf(pv, vw[i], __fmul_rn(stt[g].acc[i], fl));
        stt[g].m = mn;
    }
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_embed_kernel(const Ink2BatchEmbedArgs a) {
    __shared__ float s_w[INK2B_WARPS];
    const uint32_t b = blockIdx.x;
    if (b >= a.n_active) return;
    const Ink2BatchState* st = ink2b_p<const Ink2BatchState>(a.st);
    const uint32_t tok = loopy_ld_act(&st->tok[b]);
    const uint32_t d = a.embd.n_cols;
    const uint32_t tid = threadIdx.x;
    float* out = ink2b_p<float>(a.out) + static_cast<size_t>(b) * d;
    const float* gn = ink2b_p<const float>(a.gamma);
    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += INK2B_THREADS) {
        const float x = ink2b_embed_val(a.embd, tok, i);
        out[i] = x;
        ss = fmaf(x, x, ss);
    }
    const float inv = ink2b_rms_inv(ink2b_cta_sum(ss, s_w), d, a.eps);
    for (uint32_t i = tid; i < d; i += INK2B_THREADS) {
        out[i] = __fmul_rn(__fmul_rn(out[i], inv), ink2b_ldw(gn + i));
    }
}

__global__ void __launch_bounds__(128) ink2b_kv_f16_to_fp8_kernel(const Ink2BatchKvQuantArgs a) {
    __shared__ float s_w[4];
    const uint32_t hk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (hk >= a.n_kv_heads || t >= a.n_pos) return;
    const uint32_t pos = a.pos0 + t;
    const uint32_t hd = a.head_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t src_row = pos % a.src_cap;
    const size_t dst_row = static_cast<size_t>(a.slot) * a.dst_cap + (pos % a.dst_cap);
    const size_t kv_src_off = static_cast<size_t>(src_row) * kv_dim + hk * hd;
    const size_t kv_dst_off = dst_row * kv_dim + hk * hd;
    const size_t sc_dst_off = dst_row * a.n_kv_heads + hk;
    const uint32_t tid = threadIdx.x;

    for (uint32_t kv = 0u; kv < 2u; ++kv) {
        const __half* src = ink2b_p<const __half>(kv == 0u ? a.k_f16 : a.v_f16) + kv_src_off;
        uint8_t* dst = ink2b_p<uint8_t>(kv == 0u ? a.k_fp8 : a.v_fp8) + kv_dst_off;
        float* sc_dst = ink2b_p<float>(kv == 0u ? a.k_scale : a.v_scale);
        float amax = 0.0f;
        for (uint32_t i = tid; i < hd; i += blockDim.x) {
            amax = fmaxf(amax, fabsf(__half2float(loopy_ld_act(src + i))));
        }
        amax = ink2b_warp_max(amax);
        if ((tid & 31u) == 0u) s_w[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0u) {
            float m = s_w[0];
            for (uint32_t w = 1u; w < 4u; ++w) m = fmaxf(m, s_w[w]);
            const float sc = m > 0.0f ? (m / 448.0f) : 1.0f;
            sc_dst[sc_dst_off] = sc;
            s_w[0] = sc;
        }
        __syncthreads();
        const float inv = __fdiv_rn(1.0f, s_w[0]);
        for (uint32_t i = tid; i < hd; i += blockDim.x) {
            const float v = __half2float(loopy_ld_act(src + i));
            dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(__fmul_rn(v, inv), __NV_SATFINITE, __NV_E4M3));
        }
        if (kv == 0u) __syncthreads();
    }
}

template <uint32_t GQ>
__global__ void __launch_bounds__(INK2B_THREADS) ink2b_attn_split_kernel(const Ink2BatchAttnArgs a) {
    extern __shared__ __align__(16) uint8_t ink2b_dyn_smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t s = blockIdx.x;
    const uint32_t hk = blockIdx.y;
    const uint32_t b = blockIdx.z;
    if (b >= a.n_active || hk >= a.n_kv_heads || s >= a.n_splits) return;

    const Ink2BatchState* st = ink2b_p<const Ink2BatchState>(a.st);
    const uint32_t slot_id = loopy_ld_act(&st->slot[b]);
    const uint32_t pos = loopy_ld_act(&st->pos[b]);
    const uint32_t n_keys = a.window != 0u ? min(pos + 1u, a.window) : (pos + 1u);
    const uint32_t lo = pos + 1u - n_keys;
    const uint32_t B = ink2b_block_size(n_keys, a.n_splits);
    const uint32_t b_first = lo / B;
    const uint32_t b_last = pos / B;
    const uint32_t n_act = b_last - b_first + 1u;
    if (s >= n_act) return;

    const uint32_t hd = a.head_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t rel_dim = a.rel_dim;
    const uint32_t blk = b_first + s;
    const uint32_t k_lo = max(lo, blk * B);
    const uint32_t k_hi = min(pos, blk * B + B - 1u);
    const float tau_s = a.is_full != 0u
        ? __fadd_rn(1.0f, __fmul_rn(a.log_alpha, logf(fmaxf(1.0f, __fmul_rn(static_cast<float>(pos + 1u), a.inv_log_floor)))))
        : 1.0f;

    float* kconv = reinterpret_cast<float*>(ink2b_dyn_smem);
    float* vconv = kconv + hd;
    float* qf = vconv + hd;
    float* rf = qf + GQ * hd;
    float* kwin = rf + GQ * 16u;
    float* vwin = kwin + hd;
    float* ws = vwin + hd;

    const size_t kv_slot_off = static_cast<size_t>(slot_id) * a.kv_cap * kv_dim;
    const size_t sc_slot_off = static_cast<size_t>(slot_id) * a.kv_cap * a.n_kv_heads;
    float* hist_slot = ink2b_p<float>(a.hist) + static_cast<size_t>(slot_id) * a.hist_rows * a.hist_stride;

    if (k_hi >= pos) {
        const float* kraw = ink2b_p<const float>(a.k_raw) + static_cast<size_t>(b) * kv_dim;
        const float* vraw = ink2b_p<const float>(a.v_raw) + static_cast<size_t>(b) * kv_dim;
        const float* kcw = ink2b_p<const float>(a.k_conv_w);
        const float* vcw = ink2b_p<const float>(a.v_conv_w);
        const float* kt = a.k_taps != 0u ? (ink2b_p<const float>(a.k_taps) + static_cast<size_t>(b) * a.n_kv_heads * a.conv_k) : nullptr;
        const float* vt = a.v_taps != 0u ? (ink2b_p<const float>(a.v_taps) + static_cast<size_t>(b) * a.n_kv_heads * a.conv_k) : nullptr;
        for (uint32_t idx = tid; idx < 2u * hd; idx += INK2B_THREADS) {
            const bool is_v = idx >= hd;
            const uint32_t i = is_v ? (idx - hd) : idx;
            const uint32_t c = hk * hd + i;
            const uint32_t hoff = is_v ? a.v_off : a.k_off;
            float xin[INK2_MAX_CONV];
#pragma unroll
            for (uint32_t lag = 0u; lag < INK2_MAX_CONV; ++lag) {
                xin[lag] = 0.0f;
                if (lag < a.conv_k) {
                    xin[lag] = lag == 0u
                        ? loopy_ld_act((is_v ? vraw : kraw) + c)
                        : ink2b_conv_read(hist_slot, pos, -static_cast<int>(lag), a.hist_rows, a.hist_stride, hoff + c);
                }
            }
            float sacc = 0.0f;
            const float* cw = (is_v ? vcw : kcw) + static_cast<size_t>(c) * a.conv_k;
#pragma unroll
            for (int lag = static_cast<int>(INK2_MAX_CONV) - 1; lag >= 0; --lag) {
                if (static_cast<uint32_t>(lag) < a.conv_k) {
                    const uint32_t j = a.conv_k - 1u - static_cast<uint32_t>(lag);
                    sacc = fmaf(ink2b_ldw(cw + j), xin[lag], sacc);
                }
            }
            const float* tr = is_v ? vt : kt;
            if (tr != nullptr) {
                tr += static_cast<size_t>(hk) * a.conv_k;
#pragma unroll
                for (uint32_t lag = 0u; lag < INK2_MAX_CONV; ++lag) {
                    if (lag < a.conv_k) sacc = fmaf(xin[lag], loopy_ld_act(tr + lag), sacc);
                }
            }
            (is_v ? vconv : kconv)[i] = __fmul_rn(__fadd_rn(xin[0], sacc), a.conv_scale);
        }
        __syncthreads();
        if (warp < 2u) {
            const bool do_v = warp == 1u;
            const float* src = do_v ? vconv : kconv;
            float xx[4];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t i = lane + 32u * m;
                xx[m] = i < hd ? src[i] : 0.0f;
                ss = fmaf(xx[m], xx[m], ss);
            }
            ss = ink2b_warp_sum(ss);
            const float kden = do_v ? 0.0f : fmaxf(sqrtf(ss), a.qk_clip);
            const float vinv = do_v ? ink2b_rms_inv(ss, hd, a.eps) : 0.0f;
            float val[4];
            float amax = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t i = lane + 32u * m;
                if (i < hd) {
                    val[m] = do_v ? __fmul_rn(xx[m], vinv) : __fmul_rn(__fdiv_rn(xx[m], kden), a.qk_clip);
                    amax = fmaxf(amax, fabsf(val[m]));
                } else {
                    val[m] = 0.0f;
                }
            }
            const uint32_t row_pos = pos % a.kv_cap;
            const size_t kv_base = kv_slot_off + static_cast<size_t>(row_pos) * kv_dim + hk * hd;
            const float* raw = do_v ? vraw : kraw;
            const uint32_t hoff = do_v ? a.v_off : a.k_off;
            float* hist_w = hist_slot + static_cast<size_t>(pos % a.hist_rows) * a.hist_stride;
            float* win = do_v ? vwin : kwin;
            if (a.fp8_kv != 0u) {
                const float gmax = ink2b_warp_max(amax);
                const float sc = gmax > 0.0f ? (gmax / 448.0f) : 1.0f;
                const float inv_sc = __fdiv_rn(1.0f, sc);
                uint8_t* cache8 = ink2b_p<uint8_t>(do_v ? a.kv_v : a.kv_k) + kv_base;
                if (lane == 0u) {
                    float* scc = ink2b_p<float>(do_v ? a.kv_v_scale : a.kv_k_scale);
                    scc[sc_slot_off + static_cast<size_t>(row_pos) * a.n_kv_heads + hk] = sc;
                }
#pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t i = lane + 32u * m;
                    if (i < hd) {
                        const uint8_t q = static_cast<uint8_t>(
                            __nv_cvt_float_to_fp8(__fmul_rn(val[m], inv_sc), __NV_SATFINITE, __NV_E4M3)
                        );
                        cache8[i] = q;
                        win[i] = __fmul_rn(__half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q), __NV_E4M3)), sc);
                        hist_w[hoff + hk * hd + i] = loopy_ld_act(raw + hk * hd + i);
                    }
                }
            } else {
                __half* cache16 = ink2b_p<__half>(do_v ? a.kv_v : a.kv_k) + kv_base;
#pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t i = lane + 32u * m;
                    if (i < hd) {
                        const __half h = __float2half_rn(val[m]);
                        cache16[i] = h;
                        win[i] = __half2float(h);
                        hist_w[hoff + hk * hd + i] = loopy_ld_act(raw + hk * hd + i);
                    }
                }
            }
        }
    }
    if (warp >= 2u && warp < 2u + GQ) {
        const uint32_t g = warp - 2u;
        const uint32_t h = hk * GQ + g;
        const float* qr = ink2b_p<const float>(a.q_raw) + (static_cast<size_t>(b) * a.n_heads + h) * hd;
        const float* qc = ink2b_p<const float>(a.q_clip) + h * hd;
        float qv[4];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t i = lane + 32u * m;
            qv[m] = i < hd ? __fmul_rn(loopy_ld_act(qr + i), ink2b_ldw(qc + i)) : 0.0f;
            ss = fmaf(qv[m], qv[m], ss);
        }
        ss = ink2b_warp_sum(ss);
        const float qden = fmaxf(sqrtf(ss), a.qk_clip);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t i = lane + 32u * m;
            if (i < hd) qf[g * hd + i] = __fmul_rn(__fmul_rn(__fdiv_rn(qv[m], qden), a.qk_clip), tau_s);
        }
        const float* rr = ink2b_p<const float>(a.r_raw) + (static_cast<size_t>(b) * a.n_heads + h) * rel_dim;
        const float* rc = ink2b_p<const float>(a.rel_clip) + h * rel_dim;
        const float rv = lane < rel_dim ? __fmul_rn(loopy_ld_act(rr + lane), ink2b_ldw(rc + lane)) : 0.0f;
        const float ssr = ink2b_warp_sum(__fmul_rn(rv, rv));
        const float rden = fmaxf(sqrtf(ssr), a.rel_clip_t);
        if (lane < 16u) {
            rf[g * 16u + lane] = lane < rel_dim ? __fmul_rn(__fmul_rn(__fdiv_rn(rv, rden), a.rel_clip_t), tau_s) : 0.0f;
        }
    }
    __syncthreads();

    const uint32_t lpk = hd / 8u;
    const uint32_t sub = lane % lpk;
    const uint32_t sub_mask = (lpk >= 32u) ? 0xffffffffu : (((1u << lpk) - 1u) << (lane - sub));
    const uint32_t n_slot_w = 32u / lpk;
    const uint32_t slot = warp * n_slot_w + lane / lpk;
    const uint32_t n_slots = INK2B_WARPS * n_slot_w;
    Ink2bAttnState stt[GQ];
    float sink_g[GQ];
    const float* sink_row = ink2b_p<const float>(a.sink) + static_cast<size_t>(b) * a.n_heads + hk * GQ;
#pragma unroll
    for (uint32_t g = 0u; g < GQ; ++g) {
        sink_g[g] = loopy_ld_act(sink_row + g);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            stt[g].acc[i] = 0.0f;
        }
        stt[g].m = INK2B_NEG_INF;
        stt[g].l = 0.0f;
    }

    const __half* kv_k16 = ink2b_p<const __half>(a.kv_k) + kv_slot_off;
    const __half* kv_v16 = ink2b_p<const __half>(a.kv_v) + kv_slot_off;
    const uint8_t* kv_k8 = ink2b_p<const uint8_t>(a.kv_k) + kv_slot_off;
    const uint8_t* kv_v8 = ink2b_p<const uint8_t>(a.kv_v) + kv_slot_off;
    const float* kv_ksc = a.fp8_kv != 0u ? (ink2b_p<const float>(a.kv_k_scale) + sc_slot_off) : nullptr;
    const float* kv_vsc = a.fp8_kv != 0u ? (ink2b_p<const float>(a.kv_v_scale) + sc_slot_off) : nullptr;
    const float* rel_bias = ink2b_p<const float>(a.rel_bias);
    const uint32_t leader = lane - sub;
    float4 q0_reg[GQ], q1_reg[GQ];
#pragma unroll
    for (uint32_t g = 0u; g < GQ; ++g) {
        const float4* qfp = reinterpret_cast<const float4*>(qf + g * hd + 8u * sub);
        q0_reg[g] = qfp[0];
        q1_reg[g] = qfp[1];
    }

    const bool fast_rel = rel_dim <= lpk;
    float rf_reg[GQ];
    if (fast_rel) {
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            rf_reg[g] = sub < rel_dim ? rf[g * 16u + sub] : 0.0f;
        }
    }

    const uint32_t blk0 = blk * B;
    const uint32_t lo_r = k_lo - blk0;
    const uint32_t hi_r = k_hi - blk0;
    uint32_t r0 = slot;
    if (r0 < lo_r) {
        r0 += ((lo_r - r0 + n_slots - 1u) / n_slots) * n_slots;
    }
    const uint32_t hi_cached_excl = (k_hi == pos) ? hi_r : (hi_r + 1u);
    const bool has_pos_key = (k_hi == pos) && (hi_r >= r0) && (((hi_r - r0) % n_slots) == 0u);
    const uint32_t step_mod = n_slots % a.kv_cap;
    auto adv_row = [&](uint32_t rp) {
        rp += step_mod;
        return rp >= a.kv_cap ? rp - a.kv_cap : rp;
    };
    auto load_rb = [&](uint32_t kp_val, bool& has_r, const float*& rb_ptr, float out_rb[4]) {
        const uint32_t dist = pos - kp_val;
        has_r = dist < a.extent;
        rb_ptr = has_r ? (rel_bias + static_cast<size_t>(dist) * rel_dim) : nullptr;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) out_rb[k] = 0.0f;
        if (has_r) {
            if (fast_rel) {
                if (sub < rel_dim) out_rb[0] = ink2b_ldw(rb_ptr + sub);
            } else if (lpk >= 4u) {
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t j = sub + k * lpk;
                    if (j < rel_dim) out_rb[k] = ink2b_ldw(rb_ptr + j);
                }
            }
        }
    };

    if (r0 < hi_cached_excl) {
        uint32_t r = r0;
        uint32_t row_pos = (blk0 + r0) % a.kv_cap;
        if (a.fp8_kv != 0u) {
            const size_t kv_off = static_cast<size_t>(row_pos) * kv_dim + hk * hd;
            const size_t sc_off = static_cast<size_t>(row_pos) * a.n_kv_heads + hk;
            uint2 kr8 = loopy_ld_act(reinterpret_cast<const uint2*>(kv_k8 + kv_off) + sub);
            uint2 vr8 = loopy_ld_act(reinterpret_cast<const uint2*>(kv_v8 + kv_off) + sub);
            float ksc = __shfl_sync(sub_mask, sub == 0u ? loopy_ld_act(kv_ksc + sc_off) : 0.0f, leader);
            float vsc = __shfl_sync(sub_mask, sub == 0u ? loopy_ld_act(kv_vsc + sc_off) : 0.0f, leader);
            bool has_rel;
            const float* rb;
            float rb_val[4];
            load_rb(blk0 + r, has_rel, rb, rb_val);
            while (true) {
                const uint32_t r_nxt = r + n_slots;
                const bool has_nxt = r_nxt < hi_cached_excl;
                uint32_t next_row_pos = 0u;
                uint2 nxt_kr8 = {}, nxt_vr8 = {};
                float nxt_ksc_raw = 0.0f, nxt_vsc_raw = 0.0f;
                bool nxt_has_rel = false;
                const float* nxt_rb = nullptr;
                float nxt_rb_val[4];
                if (has_nxt) {
                    next_row_pos = adv_row(row_pos);
                    const size_t n_kv_off = static_cast<size_t>(next_row_pos) * kv_dim + hk * hd;
                    const size_t n_sc_off = static_cast<size_t>(next_row_pos) * a.n_kv_heads + hk;
                    nxt_kr8 = loopy_ld_act(reinterpret_cast<const uint2*>(kv_k8 + n_kv_off) + sub);
                    nxt_vr8 = loopy_ld_act(reinterpret_cast<const uint2*>(kv_v8 + n_kv_off) + sub);
                    if (sub == 0u) {
                        nxt_ksc_raw = loopy_ld_act(kv_ksc + n_sc_off);
                        nxt_vsc_raw = loopy_ld_act(kv_vsc + n_sc_off);
                    }
                    load_rb(blk0 + r_nxt, nxt_has_rel, nxt_rb, nxt_rb_val);
                }
                float kw[8], vw[8];
                ink2b_fp8x8_raw(kr8, kw);
                ink2b_fp8x8_raw(vr8, vw);
                ink2b_attn_accum_key<GQ>(
                    kw, vw, __fmul_rn(ksc, a.kq_scale), vsc,
                    has_rel, fast_rel, rb, rb_val, rf, rf_reg,
                    q0_reg, q1_reg, sink_g, stt, lpk, sub, sub_mask, rel_dim
                );
                if (!has_nxt) break;
                kr8 = nxt_kr8;
                vr8 = nxt_vr8;
                ksc = __shfl_sync(sub_mask, nxt_ksc_raw, leader);
                vsc = __shfl_sync(sub_mask, nxt_vsc_raw, leader);
                has_rel = nxt_has_rel;
                rb = nxt_rb;
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) rb_val[k] = nxt_rb_val[k];
                r = r_nxt;
                row_pos = next_row_pos;
            }
        } else {
            for (; r < hi_cached_excl; r += n_slots) {
                const size_t kv_off = static_cast<size_t>(row_pos) * kv_dim + hk * hd;
                float kw[8], vw[8];
                ink2b_h8(loopy_ld_act(reinterpret_cast<const uint4*>(kv_k16 + kv_off) + sub), kw);
                ink2b_h8(loopy_ld_act(reinterpret_cast<const uint4*>(kv_v16 + kv_off) + sub), vw);
                bool has_rel;
                const float* rb;
                float rb_val[4];
                load_rb(blk0 + r, has_rel, rb, rb_val);
                ink2b_attn_accum_key<GQ>(
                    kw, vw, a.kq_scale, 1.0f,
                    has_rel, fast_rel, rb, rb_val, rf, rf_reg,
                    q0_reg, q1_reg, sink_g, stt, lpk, sub, sub_mask, rel_dim
                );
                row_pos = adv_row(row_pos);
            }
        }
    }

    if (has_pos_key) {
        const float4 k0 = reinterpret_cast<const float4*>(kwin + 8u * sub)[0];
        const float4 k1 = reinterpret_cast<const float4*>(kwin + 8u * sub)[1];
        const float4 v0 = reinterpret_cast<const float4*>(vwin + 8u * sub)[0];
        const float4 v1 = reinterpret_cast<const float4*>(vwin + 8u * sub)[1];
        const float kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float vw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        bool has_rel;
        const float* rb;
        float rb_val[4];
        load_rb(pos, has_rel, rb, rb_val);
        ink2b_attn_accum_key<GQ>(
            kw, vw, a.kq_scale, 1.0f,
            has_rel, fast_rel, rb, rb_val, rf, rf_reg,
            q0_reg, q1_reg, sink_g, stt, lpk, sub, sub_mask, rel_dim
        );
    }

    for (uint32_t o = lpk; o < 32u; o <<= 1) {
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            Ink2bAttnState hi;
            hi.m = __shfl_xor_sync(0xffffffffu, stt[g].m, o);
            hi.l = __shfl_xor_sync(0xffffffffu, stt[g].l, o);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) hi.acc[i] = __shfl_xor_sync(0xffffffffu, stt[g].acc[i], o);
            if ((lane & o) == 0u) ink2b_attn_merge(stt[g], hi);
        }
    }
    const uint32_t ws_stride = hd + 2u;
    if (lane < lpk) {
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            float* rowp = ws + (warp * GQ + g) * ws_stride;
            if (lane == 0u) {
                rowp[0] = stt[g].m;
                rowp[1] = stt[g].l;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) rowp[2u + 8u * lane + i] = stt[g].acc[i];
        }
    }
    __syncthreads();
    if (warp == 0u && lane < lpk) {
        float* part = ink2b_p<float>(a.part);
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            Ink2bAttnState st_tot;
            const float* r0 = ws + g * ws_stride;
            st_tot.m = r0[0];
            st_tot.l = r0[1];
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) st_tot.acc[i] = r0[2u + 8u * lane + i];
            for (uint32_t w = 1u; w < INK2B_WARPS; ++w) {
                const float* rw = ws + (w * GQ + g) * ws_stride;
                Ink2bAttnState hi;
                hi.m = rw[0];
                hi.l = rw[1];
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) hi.acc[i] = rw[2u + 8u * lane + i];
                ink2b_attn_merge(st_tot, hi);
            }
            const uint32_t h = hk * GQ + g;
            const size_t head_idx = static_cast<size_t>(b) * a.n_heads + h;
            if (a.n_splits == 1u) {
                const float mx = fmaxf(st_tot.m, 0.0f);
                const float sc = st_tot.m == INK2B_NEG_INF ? 0.0f : expf(__fsub_rn(st_tot.m, mx));
                const float denom = __fadd_rn(__fmul_rn(st_tot.l, sc), expf(-mx));
                const float scale = __fdiv_rn(sc, denom);
                const float* gr = ink2b_p<const float>(a.gate_raw) + head_idx * a.head_dim + 8u * lane;
                float* out = ink2b_p<float>(a.out) + head_idx * a.head_dim + 8u * lane;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    out[i] = __fmul_rn(__fmul_rn(st_tot.acc[i], scale), ink2b_sigmoid(loopy_ld_act(gr + i)));
                }
            } else {
                float* dst = part + (head_idx * INK2B_MAX_SPLITS + s) * ws_stride;
                if (lane == 0u) {
                    dst[0] = st_tot.m;
                    dst[1] = st_tot.l;
                }
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst[2u + 8u * lane + i] = st_tot.acc[i];
            }
        }
    }
}

__global__ void __launch_bounds__(128) ink2b_attn_reduce_kernel(const Ink2BatchAttnArgs a) {
    const uint32_t hk = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lpk = a.head_dim / 8u;
    if (b >= a.n_active || hk >= a.n_kv_heads || warp >= G || lane >= lpk) return;

    const Ink2BatchState* st = ink2b_p<const Ink2BatchState>(a.st);
    const uint32_t pos = loopy_ld_act(&st->pos[b]);
    const uint32_t n_keys = a.window != 0u ? min(pos + 1u, a.window) : (pos + 1u);
    const uint32_t lo = pos + 1u - n_keys;
    const uint32_t B = ink2b_block_size(n_keys, a.n_splits);
    const uint32_t n_act = (pos / B) - (lo / B) + 1u;

    const uint32_t h = hk * G + warp;
    const uint32_t ws_stride = a.head_dim + 2u;
    const size_t head_idx = static_cast<size_t>(b) * a.n_heads + h;
    const float* part = ink2b_p<const float>(a.part) + head_idx * INK2B_MAX_SPLITS * ws_stride;
    Ink2bAttnState acc_st;
    acc_st.m = loopy_ld_act(part);
    acc_st.l = loopy_ld_act(part + 1);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) acc_st.acc[i] = loopy_ld_act(part + 2u + 8u * lane + i);
    for (uint32_t s = 1u; s < n_act; ++s) {
        const float* ps = part + s * ws_stride;
        Ink2bAttnState hi;
        hi.m = loopy_ld_act(ps);
        hi.l = loopy_ld_act(ps + 1);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) hi.acc[i] = loopy_ld_act(ps + 2u + 8u * lane + i);
        ink2b_attn_merge(acc_st, hi);
    }
    const float mx = fmaxf(acc_st.m, 0.0f);
    const float sc = acc_st.m == INK2B_NEG_INF ? 0.0f : expf(__fsub_rn(acc_st.m, mx));
    const float denom = __fadd_rn(__fmul_rn(acc_st.l, sc), expf(-mx));
    const float scale = __fdiv_rn(sc, denom);
    const float* gr = ink2b_p<const float>(a.gate_raw) + head_idx * a.head_dim + 8u * lane;
    float* out = ink2b_p<float>(a.out) + head_idx * a.head_dim + 8u * lane;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[i] = __fmul_rn(__fmul_rn(acc_st.acc[i], scale), ink2b_sigmoid(loopy_ld_act(gr + i)));
    }
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_post_conv_resid_kernel(const Ink2BatchPostArgs a) {
    const uint32_t c = blockIdx.x * INK2B_THREADS + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= a.n_active || c >= a.d) return;

    const Ink2BatchState* st = ink2b_p<const Ink2BatchState>(a.st);
    const uint32_t slot = loopy_ld_act(&st->slot[b]);
    const uint32_t pos = loopy_ld_act(&st->pos[b]);
    const float y = loopy_ld_act(ink2b_p<const float>(a.y) + static_cast<size_t>(b) * a.d + c);
    float* hist_slot = ink2b_p<float>(a.hist) + static_cast<size_t>(slot) * a.hist_rows * a.hist_stride;
    const float* cw = ink2b_p<const float>(a.conv_w) + static_cast<size_t>(c) * a.conv_k;
    float sacc = 0.0f;
    for (uint32_t j = 0u; j < a.conv_k; ++j) {
        const int tau = static_cast<int>(j) - static_cast<int>(a.conv_k - 1u);
        const float xv = tau >= 0
            ? y
            : ink2b_conv_read(hist_slot, pos, tau, a.hist_rows, a.hist_stride, a.hist_off + c);
        sacc = fmaf(ink2b_ldw(cw + j), xv, sacc);
    }
    float o = __fmul_rn(__fadd_rn(y, sacc), a.conv_scale);
    if (a.resid != 0u) {
        o = __fadd_rn(loopy_ld_act(ink2b_p<const float>(a.resid) + static_cast<size_t>(b) * a.d + c), o);
    }
    ink2b_p<float>(a.out)[static_cast<size_t>(b) * a.d + c] = o;
    hist_slot[static_cast<size_t>(pos % a.hist_rows) * a.hist_stride + a.hist_off + c] = y;
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_post_conv_resid_vec4_kernel(const Ink2BatchPostArgs a) {
    const uint32_t d4 = a.d >> 2;
    const uint32_t c4 = blockIdx.x * INK2B_THREADS + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= a.n_active || c4 >= d4) return;
    const uint32_t c0 = c4 << 2;
    const uint32_t hs4 = a.hist_stride >> 2;
    const uint32_t ho4 = a.hist_off >> 2;

    const Ink2BatchState* st = ink2b_p<const Ink2BatchState>(a.st);
    const uint32_t slot = loopy_ld_act(&st->slot[b]);
    const uint32_t pos = loopy_ld_act(&st->pos[b]);
    const float4 yv = loopy_ld_act(ink2b_p<const float4>(a.y) + static_cast<size_t>(b) * d4 + c4);
    float4* hist_slot4 = ink2b_p<float4>(a.hist) + static_cast<size_t>(slot) * a.hist_rows * hs4;
    const float* conv_w = ink2b_p<const float>(a.conv_w);
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    for (uint32_t j = 0u; j < a.conv_k; ++j) {
        const int tau = static_cast<int>(j) - static_cast<int>(a.conv_k - 1u);
        float4 xv;
        if (tau >= 0) {
            xv = yv;
        } else {
            const int64_t p = static_cast<int64_t>(pos) + tau;
            xv = p >= 0
                ? loopy_ld_act(hist_slot4 + static_cast<size_t>(static_cast<uint32_t>(p) % a.hist_rows) * hs4 + ho4 + c4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        sx = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0) * a.conv_k + j), xv.x, sx);
        sy = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0 + 1u) * a.conv_k + j), xv.y, sy);
        sz = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0 + 2u) * a.conv_k + j), xv.z, sz);
        sw = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0 + 3u) * a.conv_k + j), xv.w, sw);
    }
    const float4 rv = a.resid != 0u
        ? loopy_ld_act(ink2b_p<const float4>(a.resid) + static_cast<size_t>(b) * d4 + c4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ink2b_p<float4>(a.out)[static_cast<size_t>(b) * d4 + c4] = make_float4(
        __fadd_rn(rv.x, __fmul_rn(__fadd_rn(yv.x, sx), a.conv_scale)),
        __fadd_rn(rv.y, __fmul_rn(__fadd_rn(yv.y, sy), a.conv_scale)),
        __fadd_rn(rv.z, __fmul_rn(__fadd_rn(yv.z, sz), a.conv_scale)),
        __fadd_rn(rv.w, __fmul_rn(__fadd_rn(yv.w, sw), a.conv_scale))
    );
    hist_slot4[static_cast<size_t>(pos % a.hist_rows) * hs4 + ho4 + c4] = yv;
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_moe_combine_post_conv_kernel(const Ink2BatchCombinePostArgs a) {
    const uint32_t c = blockIdx.x * INK2B_THREADS + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= a.n_active || c >= a.d) return;
    const uint32_t* sp = ink2b_p<const uint32_t>(a.slot_pos) + static_cast<size_t>(b) * a.topk;
    const float* wp = ink2b_p<const float>(a.weight) + static_cast<size_t>(b) * a.topk;
    const float* yp = ink2b_p<const float>(a.y);
    float y = 0.0f;
    for (uint32_t k = 0u; k < a.topk; ++k) {
        const uint32_t pos_p = loopy_ld_act(&sp[k]);
        y = fmaf(loopy_ld_act(&wp[k]), loopy_ld_act(&yp[static_cast<size_t>(pos_p) * a.d + c]), y);
    }
    const Ink2BatchState* st = ink2b_p<const Ink2BatchState>(a.st);
    const uint32_t slot = loopy_ld_act(&st->slot[b]);
    const uint32_t pos = loopy_ld_act(&st->pos[b]);
    float* hist_slot = ink2b_p<float>(a.hist) + static_cast<size_t>(slot) * a.hist_rows * a.hist_stride;
    const float* cw = ink2b_p<const float>(a.conv_w) + static_cast<size_t>(c) * a.conv_k;
    float sacc = 0.0f;
    for (uint32_t j = 0u; j < a.conv_k; ++j) {
        const int tau = static_cast<int>(j) - static_cast<int>(a.conv_k - 1u);
        const float xv = tau >= 0 ? y : ink2b_conv_read(hist_slot, pos, tau, a.hist_rows, a.hist_stride, a.hist_off + c);
        sacc = fmaf(ink2b_ldw(cw + j), xv, sacc);
    }
    float o = __fmul_rn(__fadd_rn(y, sacc), a.conv_scale);
    if (a.resid != 0u) o = __fadd_rn(loopy_ld_act(ink2b_p<const float>(a.resid) + static_cast<size_t>(b) * a.d + c), o);
    ink2b_p<float>(a.out)[static_cast<size_t>(b) * a.d + c] = o;
    hist_slot[static_cast<size_t>(pos % a.hist_rows) * a.hist_stride + a.hist_off + c] = y;
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_moe_combine_post_conv_vec4_kernel(const Ink2BatchCombinePostArgs a) {
    const uint32_t d4 = a.d >> 2;
    const uint32_t c4 = blockIdx.x * INK2B_THREADS + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= a.n_active || c4 >= d4) return;
    const uint32_t c0 = c4 << 2;
    const uint32_t hs4 = a.hist_stride >> 2;
    const uint32_t ho4 = a.hist_off >> 2;
    const uint32_t* sp = ink2b_p<const uint32_t>(a.slot_pos) + static_cast<size_t>(b) * a.topk;
    const float* wp = ink2b_p<const float>(a.weight) + static_cast<size_t>(b) * a.topk;
    const float4* yp4 = ink2b_p<const float4>(a.y);
    float yx = 0.0f, yy = 0.0f, yz = 0.0f, yw = 0.0f;
    for (uint32_t k = 0u; k < a.topk; ++k) {
        const uint32_t pos_p = loopy_ld_act(&sp[k]);
        const float w = loopy_ld_act(&wp[k]);
        const float4 y4 = loopy_ld_act(&yp4[static_cast<size_t>(pos_p) * d4 + c4]);
        yx = fmaf(w, y4.x, yx);
        yy = fmaf(w, y4.y, yy);
        yz = fmaf(w, y4.z, yz);
        yw = fmaf(w, y4.w, yw);
    }
    const float4 yv = make_float4(yx, yy, yz, yw);
    const Ink2BatchState* st = ink2b_p<const Ink2BatchState>(a.st);
    const uint32_t slot = loopy_ld_act(&st->slot[b]);
    const uint32_t pos = loopy_ld_act(&st->pos[b]);
    float4* hist_slot4 = ink2b_p<float4>(a.hist) + static_cast<size_t>(slot) * a.hist_rows * hs4;
    const float* conv_w = ink2b_p<const float>(a.conv_w);
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    for (uint32_t j = 0u; j < a.conv_k; ++j) {
        const int tau = static_cast<int>(j) - static_cast<int>(a.conv_k - 1u);
        float4 xv;
        if (tau >= 0) {
            xv = yv;
        } else {
            const int64_t p = static_cast<int64_t>(pos) + tau;
            xv = p >= 0
                ? loopy_ld_act(hist_slot4 + static_cast<size_t>(static_cast<uint32_t>(p) % a.hist_rows) * hs4 + ho4 + c4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        sx = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0) * a.conv_k + j), xv.x, sx);
        sy = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0 + 1u) * a.conv_k + j), xv.y, sy);
        sz = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0 + 2u) * a.conv_k + j), xv.z, sz);
        sw = fmaf(ink2b_ldw(conv_w + static_cast<size_t>(c0 + 3u) * a.conv_k + j), xv.w, sw);
    }
    const float4 rv = a.resid != 0u
        ? loopy_ld_act(ink2b_p<const float4>(a.resid) + static_cast<size_t>(b) * d4 + c4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ink2b_p<float4>(a.out)[static_cast<size_t>(b) * d4 + c4] = make_float4(
        __fadd_rn(rv.x, __fmul_rn(__fadd_rn(yv.x, sx), a.conv_scale)),
        __fadd_rn(rv.y, __fmul_rn(__fadd_rn(yv.y, sy), a.conv_scale)),
        __fadd_rn(rv.z, __fmul_rn(__fadd_rn(yv.z, sz), a.conv_scale)),
        __fadd_rn(rv.w, __fmul_rn(__fadd_rn(yv.w, sw), a.conv_scale))
    );
    hist_slot4[static_cast<size_t>(pos % a.hist_rows) * hs4 + ho4 + c4] = yv;
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_output_norm_kernel(const Ink2BatchNormArgs a) {
    __shared__ float s_w[INK2B_WARPS];
    const uint32_t r = blockIdx.x;
    if (r >= a.n_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.d;
    const float* xp = ink2b_p<const float>(a.x) + static_cast<size_t>(r) * d;
    float* out = ink2b_p<float>(a.out) + static_cast<size_t>(r) * d;
    const float* gn = a.gamma != 0u ? ink2b_p<const float>(a.gamma) : nullptr;
    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += INK2B_THREADS) {
        const float v = loopy_ld_act(xp + i);
        ss = fmaf(v, v, ss);
    }
    const float inv = ink2b_rms_inv(ink2b_cta_sum(ss, s_w), d, a.eps);
    for (uint32_t i = tid; i < d; i += INK2B_THREADS) {
        float v = __fmul_rn(loopy_ld_act(xp + i), inv);
        if (gn != nullptr) v = __fmul_rn(v, ink2b_ldw(gn + i));
        out[i] = v;
    }
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_argmax_kernel(const Ink2BatchArgmaxArgs a) {
    __shared__ float s_v[INK2B_WARPS];
    __shared__ uint32_t s_i[INK2B_WARPS];
    const uint32_t r = blockIdx.x;
    if (r >= a.n_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* row = ink2b_p<const float>(a.logits) + static_cast<size_t>(r) * a.vocab;
    const float inv_cap = a.softcap != 0.0f ? __fdiv_rn(1.0f, a.softcap) : 0.0f;

    float bv = INK2B_NEG_INF;
    uint32_t bi = 0u;
    float braw = INK2B_NEG_INF;
    for (uint32_t idx = tid; idx < a.vocab; idx += INK2B_THREADS) {
        const float y = loopy_ld_act(row + idx);
        if (y >= braw) {
            const float cv = a.softcap != 0.0f ? __fmul_rn(tanhf(__fmul_rn(y, inv_cap)), a.softcap) : y;
            if (cv > bv || (cv == bv && idx < bi)) {
                bv = cv;
                bi = idx;
                braw = y;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        s_v[warp] = bv;
        s_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float v = s_v[0];
        uint32_t ix = s_i[0];
        for (uint32_t w = 1u; w < INK2B_WARPS; ++w) {
            const float ov = s_v[w];
            const uint32_t oi = s_i[w];
            if (ov > v || (ov == v && oi < ix)) {
                v = ov;
                ix = oi;
            }
        }
        Ink2BatchState* st = ink2b_p<Ink2BatchState>(a.st);
        st->out_tok[a.b0 + r] = ix;
        st->out_val[a.b0 + r] = v;
    }
}

__global__ void __launch_bounds__(INK2B_THREADS) ink2b_argmax_partials_kernel(const Ink2BatchArgmaxPartArgs a) {
    __shared__ float s_v[INK2B_WARPS];
    __shared__ uint32_t s_i[INK2B_WARPS];
    const uint32_t r = blockIdx.x;
    if (r >= a.n_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* pv = ink2b_p<const float>(a.part_val) + static_cast<size_t>(r) * a.n_part;
    const uint32_t* pi = ink2b_p<const uint32_t>(a.part_idx) + static_cast<size_t>(r) * a.n_part;

    float bv = INK2B_NEG_INF;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t p = tid; p < a.n_part; p += INK2B_THREADS) {
        const float v = loopy_ld_act(pv + p);
        const uint32_t ix = loopy_ld_act(pi + p);
        if (v > bv || (v == bv && ix < bi)) {
            bv = v;
            bi = ix;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        s_v[warp] = bv;
        s_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float v = s_v[0];
        uint32_t ix = s_i[0];
        for (uint32_t w = 1u; w < INK2B_WARPS; ++w) {
            const float ov = s_v[w];
            const uint32_t oi = s_i[w];
            if (ov > v || (ov == v && oi < ix)) {
                v = ov;
                ix = oi;
            }
        }
        Ink2BatchState* st = ink2b_p<Ink2BatchState>(a.st);
        st->out_tok[a.b0 + r] = ix;
        st->out_val[a.b0 + r] = v;
    }
}

static inline cudaStream_t ink2b_stream(uint64_t s) {
    return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s));
}

extern "C" int32_t loopy_cuda_ink2b_embed(uint64_t stream, const Ink2BatchEmbedArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchEmbedArgs a = *args;
    if (a.n_active == 0u || a.n_active > INK2B_MAX_BATCH || a.st == 0u || a.embd.qs == 0u || a.out == 0u) return INK2B_BAD;
    ink2b_embed_kernel<<<dim3(a.n_active), dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2b_kv_f16_to_fp8(uint64_t stream, const Ink2BatchKvQuantArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchKvQuantArgs a = *args;
    if (a.n_pos == 0u || a.n_kv_heads == 0u || a.head_dim == 0u || a.src_cap == 0u || a.dst_cap == 0u) return INK2B_BAD;
    ink2b_kv_f16_to_fp8_kernel<<<dim3(a.n_kv_heads, a.n_pos), dim3(128), 0u, ink2b_stream(stream)>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2b_attn(uint64_t stream, const Ink2BatchAttnArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchAttnArgs a = *args;
    if (a.n_active == 0u || a.n_active > INK2B_MAX_BATCH || a.st == 0u || a.out == 0u || a.part == 0u) return INK2B_BAD;
    if (a.n_kv_heads == 0u || a.n_heads == 0u || (a.n_heads % a.n_kv_heads) != 0u) return INK2B_BAD;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    if (G > INK2_MAX_GQA || a.head_dim == 0u || a.head_dim > 128u || (a.head_dim % 8u) != 0u || a.rel_dim > 16u) return INK2B_BAD;
    const uint32_t lpk = a.head_dim / 8u;
    if (lpk == 0u || lpk > 16u || (lpk & (lpk - 1u)) != 0u) return INK2B_BAD;
    if (a.n_splits == 0u || a.n_splits > INK2B_MAX_SPLITS || a.conv_k == 0u || a.conv_k > INK2_MAX_CONV || a.hist_rows == 0u) return INK2B_BAD;
    if (a.fp8_kv != 0u && (a.kv_k_scale == 0u || a.kv_v_scale == 0u)) return INK2B_BAD;

    const size_t smem = (
        static_cast<size_t>(4u * a.head_dim)
        + static_cast<size_t>(G * a.head_dim)
        + static_cast<size_t>(G * 16u)
        + static_cast<size_t>(INK2B_WARPS * G * (a.head_dim + 2u))
    ) * sizeof(float);
    const dim3 grid_split(a.n_splits, a.n_kv_heads, a.n_active);
    cudaStream_t s = ink2b_stream(stream);
    switch (G) {
        case 1u: ink2b_attn_split_kernel<1u><<<grid_split, dim3(INK2B_THREADS), smem, s>>>(a); break;
        case 2u: ink2b_attn_split_kernel<2u><<<grid_split, dim3(INK2B_THREADS), smem, s>>>(a); break;
        case 3u: ink2b_attn_split_kernel<3u><<<grid_split, dim3(INK2B_THREADS), smem, s>>>(a); break;
        default: ink2b_attn_split_kernel<4u><<<grid_split, dim3(INK2B_THREADS), smem, s>>>(a); break;
    }
    const cudaError_t es = cudaGetLastError();
    if (es != cudaSuccess) return static_cast<int32_t>(es);
    if (a.n_splits == 1u) return 0;
    ink2b_attn_reduce_kernel<<<dim3(a.n_kv_heads, a.n_active), dim3(128), 0u, s>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2b_post_conv_resid(uint64_t stream, const Ink2BatchPostArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchPostArgs a = *args;
    if (a.n_active == 0u || a.n_active > INK2B_MAX_BATCH || a.d == 0u || a.conv_k == 0u || a.conv_k > INK2_MAX_CONV || a.hist_rows == 0u) return INK2B_BAD;
    const bool vec4_ok = (a.d & 3u) == 0u
        && (a.hist_stride & 3u) == 0u
        && (a.hist_off & 3u) == 0u
        && ((a.y | a.hist | a.out | a.resid) & 15u) == 0u;
    if (vec4_ok) {
        const uint32_t d4 = a.d >> 2;
        const dim3 grid((d4 + INK2B_THREADS - 1u) / INK2B_THREADS, a.n_active);
        ink2b_post_conv_resid_vec4_kernel<<<grid, dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
        return static_cast<int32_t>(cudaGetLastError());
    }
    const dim3 grid((a.d + INK2B_THREADS - 1u) / INK2B_THREADS, a.n_active);
    ink2b_post_conv_resid_kernel<<<grid, dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2b_moe_combine_post_conv(uint64_t stream, const Ink2BatchCombinePostArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchCombinePostArgs a = *args;
    if (a.n_active == 0u || a.n_active > INK2B_MAX_BATCH || a.d == 0u || a.topk == 0u || a.conv_k == 0u || a.conv_k > INK2_MAX_CONV || a.hist_rows == 0u) {
        return INK2B_BAD;
    }
    const bool vec4_ok = (a.d & 3u) == 0u
        && (a.hist_stride & 3u) == 0u
        && (a.hist_off & 3u) == 0u
        && ((a.y | a.hist | a.out | a.resid) & 15u) == 0u;
    if (vec4_ok) {
        const uint32_t d4 = a.d >> 2;
        const dim3 grid((d4 + INK2B_THREADS - 1u) / INK2B_THREADS, a.n_active);
        ink2b_moe_combine_post_conv_vec4_kernel<<<grid, dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
        return static_cast<int32_t>(cudaGetLastError());
    }
    const dim3 grid((a.d + INK2B_THREADS - 1u) / INK2B_THREADS, a.n_active);
    ink2b_moe_combine_post_conv_kernel<<<grid, dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2b_output_norm(uint64_t stream, const Ink2BatchNormArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchNormArgs a = *args;
    if (a.n_rows == 0u || a.n_rows > INK2B_MAX_BATCH || a.d == 0u || a.x == 0u || a.out == 0u) return INK2B_BAD;
    ink2b_output_norm_kernel<<<dim3(a.n_rows), dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2b_argmax(uint64_t stream, const Ink2BatchArgmaxArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchArgmaxArgs a = *args;
    if (a.n_rows == 0u || a.b0 + a.n_rows > INK2B_MAX_BATCH || a.vocab == 0u || a.st == 0u || a.logits == 0u) return INK2B_BAD;
    ink2b_argmax_kernel<<<dim3(a.n_rows), dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2b_argmax_partials(uint64_t stream, const Ink2BatchArgmaxPartArgs* args) {
    if (args == nullptr) return INK2B_BAD;
    const Ink2BatchArgmaxPartArgs a = *args;
    if (a.n_rows == 0u || a.b0 + a.n_rows > INK2B_MAX_BATCH || a.n_part == 0u || a.st == 0u || a.part_val == 0u || a.part_idx == 0u) {
        return INK2B_BAD;
    }
    ink2b_argmax_partials_kernel<<<dim3(a.n_rows), dim3(INK2B_THREADS), 0u, ink2b_stream(stream)>>>(a);
    return static_cast<int32_t>(cudaGetLastError());
}
