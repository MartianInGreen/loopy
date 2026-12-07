#include "common.cuh"
#include <stdlib.h>

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B (`qwen4exp`) Architectural CUDA Kernels
// Exact FP32 math matching docs/qwen4_35b_a3b_spec.md §4 line-for-line.
// Supports single-token CUDA-Graph-safe decode (DeviceStepState), multi-token
// prefill/verify, and concurrent batched decode (Batch-8 / Batch-16).
// ---------------------------------------------------------------------------

namespace {

__device__ __forceinline__ float qwen4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Exact partial NeoX / IMRoPE for text-only inputs (n_rot = 64, dims >= rope_dim untouched).
__device__ __forceinline__ void apply_qwen4_partial_imrope(
    float* __restrict__ vec,
    uint32_t pos,
    uint32_t rope_dim,
    float rope_theta,
    uint32_t tid,
    uint32_t stride
) {
    const uint32_t half = rope_dim >> 1;
    const float pos_f = static_cast<float>(pos);
    const float rope_dim_f = static_cast<float>(rope_dim);
    for (uint32_t j = tid; j < half; j += stride) {
        const float inv_freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(j) / rope_dim_f);
        float s, c;
        sincosf(pos_f * inv_freq, &s, &c);
        const float x0 = vec[j];
        const float x1 = vec[j + half];
        vec[j]        = x0 * c - x1 * s;
        vec[j + half] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ uint32_t resolve_qwen4_pos(
    uint32_t tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos
) {
    if (batch_pos != nullptr) {
        return loopy_ld_act(&batch_pos[tok]);
    }
    if (indirect_pos == 3) {
        return loopy_ld_act(&state->cur_pos) - 1u + tok;
    }
    if (indirect_pos == 2) {
        return loopy_ld_act(&state->cur_pos) + imm_start_pos + tok;
    }
    if (indirect_pos) {
        return loopy_ld_act(&state->cur_pos) + tok;
    }
    return imm_start_pos + tok;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. 4-Stream Hyper-Connections (HC)
// ---------------------------------------------------------------------------

__global__ void qwen4_hc_init_kernel(
    const float* __restrict__ embd,    // [n_tok, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* __restrict__ res_hc         // [n_tok, hc, d]
) {
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= d4) return;
        const float4 v = loopy_ld_act(&reinterpret_cast<const float4*>(embd + static_cast<size_t>(t) * d)[i4]);
        for (uint32_t s = 0u; s < hc; ++s) {
            reinterpret_cast<float4*>(res_hc + (static_cast<size_t>(t) * hc + s) * d)[i4] = v;
        }
    } else {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= d) return;
        const float v = loopy_ld_act(&embd[static_cast<size_t>(t) * d + i]);
        for (uint32_t s = 0u; s < hc; ++s) {
            res_hc[(static_cast<size_t>(t) * hc + s) * d + i] = v;
        }
    }
}

template <bool kPdl = true>
__global__ void qwen4_grouped_rmsnorm_kernel(
    const float* __restrict__ x,       // [n_tok, hc, d]
    const float* __restrict__ w,       // [hc, d] (optional)
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ out            // [n_tok, hc, d] (may alias x)
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= n_tok) return;

    const size_t base = (static_cast<size_t>(t) * hc + s) * d;
    const float* xs = x + base;
    float* os = out + base;
    const float* ws = (w != nullptr) ? (w + static_cast<size_t>(s) * d) : nullptr;

    float sq = 0.0f;
    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xs);
        float4* o4 = reinterpret_cast<float4*>(os);
        if (d4 <= blockDim.x * 2u) {
            const uint32_t i0 = threadIdx.x;
            const uint32_t i1 = threadIdx.x + blockDim.x;
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i0 < d4) {
                v0 = loopy_ld_act(&x4[i0]);
                sq = fmaf(v0.x, v0.x, sq);
                sq = fmaf(v0.y, v0.y, sq);
                sq = fmaf(v0.z, v0.z, sq);
                sq = fmaf(v0.w, v0.w, sq);
            }
            if (i1 < d4) {
                v1 = loopy_ld_act(&x4[i1]);
                sq = fmaf(v1.x, v1.x, sq);
                sq = fmaf(v1.y, v1.y, sq);
                sq = fmaf(v1.z, v1.z, sq);
                sq = fmaf(v1.w, v1.w, sq);
            }
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
            if (ws != nullptr) {
                const float4* w4 = reinterpret_cast<const float4*>(ws);
                if (i0 < d4) {
                    const float4 g0 = __ldg(&w4[i0]);
                    o4[i0] = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
                }
                if (i1 < d4) {
                    const float4 g1 = __ldg(&w4[i1]);
                    o4[i1] = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
                }
            } else {
                if (i0 < d4) {
                    o4[i0] = make_float4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
                }
                if (i1 < d4) {
                    o4[i1] = make_float4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
                }
            }
        } else {
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 v = loopy_ld_act(&x4[i]);
                sq = fmaf(v.x, v.x, sq);
                sq = fmaf(v.y, v.y, sq);
                sq = fmaf(v.z, v.z, sq);
                sq = fmaf(v.w, v.w, sq);
            }
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
            if (ws != nullptr) {
                const float4* w4 = reinterpret_cast<const float4*>(ws);
                for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                    const float4 v = loopy_ld_act(&x4[i]);
                    const float4 g = __ldg(&w4[i]);
                    o4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
                }
            } else {
                for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                    const float4 v = loopy_ld_act(&x4[i]);
                    o4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                }
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            const float v = loopy_ld_act(&xs[i]);
            sq = fmaf(v, v, sq);
        }
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            const float v = loopy_ld_act(&xs[i]);
            const float g = (ws != nullptr) ? __ldg(&ws[i]) : 1.0f;
            os[i] = v * inv * g;
        }
    }
}

template <bool kPdl = true>
__global__ void qwen4_hc_silu_scale_split_kernel(
    const float* __restrict__ lo_inject, // [n_tok, in_stride]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t hc_lr,
    float* __restrict__ lo_out,          // [n_tok, hc_lr] (optional if hc_lr == 0)
    float* __restrict__ inject_out       // [n_tok, hc] (nullptr on final head)
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const uint32_t in_stride = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in_stride) return;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float v = loopy_ld_act(&lo_inject[static_cast<size_t>(t) * in_stride + i]) * inv_hc;
    if (i < hc_lr) {
        if (lo_out != nullptr) {
            lo_out[static_cast<size_t>(t) * hc_lr + i] = qwen4_silu(v);
        }
    } else if (inject_out != nullptr) {
        inject_out[static_cast<size_t>(t) * hc + (i - hc_lr)] = v;
    }
}

template <bool kPdl = true>
__global__ void qwen4_hc_gate_collapse_kernel(
    const float* __restrict__ xn,      // [n_tok, hc, d]
    const float* __restrict__ gate,    // [n_tok, hc, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* __restrict__ cur_out        // [n_tok, d]
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= d4) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < hc; ++s) {
            const size_t off = (static_cast<size_t>(t) * hc + s) * d;
            const float4 xv = loopy_ld_act(&reinterpret_cast<const float4*>(xn + off)[i4]);
            const float4 gv = loopy_ld_act(&reinterpret_cast<const float4*>(gate + off)[i4]);
            acc.x = fmaf(xv.x, qwen4_sigmoid(gv.x), acc.x);
            acc.y = fmaf(xv.y, qwen4_sigmoid(gv.y), acc.y);
            acc.z = fmaf(xv.z, qwen4_sigmoid(gv.z), acc.z);
            acc.w = fmaf(xv.w, qwen4_sigmoid(gv.w), acc.w);
        }
        reinterpret_cast<float4*>(cur_out + static_cast<size_t>(t) * d)[i4] = make_float4(
            acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc
        );
    } else {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= d) return;
        float acc = 0.0f;
        for (uint32_t s = 0u; s < hc; ++s) {
            const size_t off = (static_cast<size_t>(t) * hc + s) * d + i;
            acc = fmaf(loopy_ld_act(&xn[off]), qwen4_sigmoid(loopy_ld_act(&gate[off])), acc);
        }
        cur_out[static_cast<size_t>(t) * d + i] = acc * inv_hc;
    }
}

template <bool kPdl = true>
__global__ void qwen4_hc_post_combine_kernel(
    float* __restrict__ res_hc,        // [n_tok, hc, d] in-place
    const float* __restrict__ block_out, // [n_tok, d]
    const float* __restrict__ inject,  // [n_tok, hc]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= d4) return;
        const float4 bv = loopy_ld_act(&reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * d)[i4]);
        for (uint32_t s = 0u; s < hc; ++s) {
            const float w = 2.0f * qwen4_sigmoid(loopy_ld_act(&inject[static_cast<size_t>(t) * hc + s]));
            float4* rp = reinterpret_cast<float4*>(res_hc + (static_cast<size_t>(t) * hc + s) * d);
            float4 rv = loopy_ld_act(&rp[i4]);
            rv.x = fmaf(w, bv.x, rv.x);
            rv.y = fmaf(w, bv.y, rv.y);
            rv.z = fmaf(w, bv.z, rv.z);
            rv.w = fmaf(w, bv.w, rv.w);
            rp[i4] = rv;
        }
    } else {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= d) return;
        const float bv = loopy_ld_act(&block_out[static_cast<size_t>(t) * d + i]);
        for (uint32_t s = 0u; s < hc; ++s) {
            const float w = 2.0f * qwen4_sigmoid(loopy_ld_act(&inject[static_cast<size_t>(t) * hc + s]));
            const size_t off = (static_cast<size_t>(t) * hc + s) * d + i;
            res_hc[off] = fmaf(w, bv, loopy_ld_act(&res_hc[off]));
        }
    }
}


// Fused qwen4_hc_post_combine_kernel + qwen4_grouped_rmsnorm_kernel for one stream per CTA
// (grid = (hc, n_tok), 256 threads, d % 4 == 0, d / 4 <= 4 * blockDim.x). Per element it runs
// the same fmaf as post_combine, then the same sum-of-squares order, block reduction and scaling
// as grouped_rmsnorm, so res_hc and out are bit-identical to the two-kernel sequence.
__global__ void qwen4_hc_post_combine_rmsnorm_kernel(
    float* __restrict__ res_hc,          // [n_tok, hc, d] in-place
    const float* __restrict__ block_out, // [n_tok, d]
    const float* __restrict__ inject,    // [n_tok, hc]
    const float* __restrict__ w,         // [hc, d] (optional)
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ out              // [n_tok, hc, d]
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= n_tok) return;

    const uint32_t d4 = d >> 2;
    const size_t base = (static_cast<size_t>(t) * hc + s) * d;
    float4* r4 = reinterpret_cast<float4*>(res_hc + base);
    const float4* b4 = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * d);
    const float wgt = 2.0f * qwen4_sigmoid(loopy_ld_act(&inject[static_cast<size_t>(t) * hc + s]));

    constexpr uint32_t kMaxV = 4u;
    float4 v[kMaxV];
    float sq = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kMaxV; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < d4) {
            const float4 bv = loopy_ld_act(&b4[i]);
            float4 rv = loopy_ld_act(&r4[i]);
            rv.x = fmaf(wgt, bv.x, rv.x);
            rv.y = fmaf(wgt, bv.y, rv.y);
            rv.z = fmaf(wgt, bv.z, rv.z);
            rv.w = fmaf(wgt, bv.w, rv.w);
            r4[i] = rv;
            v[k] = rv;
            sq = fmaf(rv.x, rv.x, sq);
            sq = fmaf(rv.y, rv.y, sq);
            sq = fmaf(rv.z, rv.z, sq);
            sq = fmaf(rv.w, rv.w, sq);
        }
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
    float4* o4 = reinterpret_cast<float4*>(out + base);
    const float4* w4 = (w != nullptr) ? reinterpret_cast<const float4*>(w + static_cast<size_t>(s) * d) : nullptr;
#pragma unroll
    for (uint32_t k = 0; k < kMaxV; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < d4) {
            const float4 x = v[k];
            if (w4 != nullptr) {
                const float4 g = __ldg(&w4[i]);
                o4[i] = make_float4(x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w);
            } else {
                o4[i] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. PLE Fusion (Layer 1 only, §4.3)
// ---------------------------------------------------------------------------

__global__ void qwen4_ple_gate_norm_kernel(
    const float* __restrict__ key_raw,     // [n_tok, hc, d]
    const float* __restrict__ value,       // [n_tok, d]
    const float* __restrict__ res_hc,      // [n_tok, hc, d]
    const float* __restrict__ norm_key,    // [hc, d]
    const float* __restrict__ norm_query,  // [hc, d]
    const float* __restrict__ norm_conv,   // [hc, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ gated_out,         // [n_tok, hc, d]
    float* __restrict__ normed_out         // [n_tok, hc, d]
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= n_tok) return;

    const size_t stream_off = (static_cast<size_t>(t) * hc + s) * d;
    const size_t w_off = static_cast<size_t>(s) * d;
    const float* k_ptr = key_raw + stream_off;
    const float* q_ptr = res_hc + stream_off;
    const float* v_ptr = value + static_cast<size_t>(t) * d;
    const float* nk_ptr = norm_key + w_off;
    const float* nq_ptr = norm_query + w_off;
    const float* nc_ptr = norm_conv + w_off;
    float* g_out = gated_out + stream_off;
    float* n_out = normed_out + stream_off;

    // Pass 1: RMS norms for key and query.
    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float kv = loopy_ld_act(&k_ptr[i]);
        const float qv = loopy_ld_act(&q_ptr[i]);
        sq_k = fmaf(kv, kv, sq_k);
        sq_q = fmaf(qv, qv, sq_q);
    }
    sq_k = block_reduce_sum(sq_k, smem_warp);
    sq_q = block_reduce_sum(sq_q, smem_warp);
    const float inv_k = rsqrtf((sq_k / static_cast<float>(d)) + eps);
    const float inv_q = rsqrtf((sq_q / static_cast<float>(d)) + eps);

    // Pass 2: scaled dot product between RMS-normed key and query.
    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float kn = loopy_ld_act(&k_ptr[i]) * inv_k * __ldg(&nk_ptr[i]);
        const float qn = loopy_ld_act(&q_ptr[i]) * inv_q * __ldg(&nq_ptr[i]);
        dot = fmaf(kn, qn, dot);
    }
    dot = block_reduce_sum(dot, smem_warp) * rsqrtf(static_cast<float>(d));

    // Exact signed-sqrt sigmoid gate (§4.3 step 3).
    const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    const float gate = qwen4_sigmoid(sgn * sqrtf(fmaxf(fabsf(dot), 1.0e-6f)));

    // Pass 3: gated = value * gate, compute RMS norm for pre-conv norm.
    float sq_g = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float gv = loopy_ld_act(&v_ptr[i]) * gate;
        g_out[i] = gv;
        sq_g = fmaf(gv, gv, sq_g);
    }
    sq_g = block_reduce_sum(sq_g, smem_warp);
    const float inv_g = rsqrtf((sq_g / static_cast<float>(d)) + eps);

    // Pass 4: pre-conv grouped RMSNorm.
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float gv = loopy_ld_act(&v_ptr[i]) * gate;
        n_out[i] = gv * inv_g * __ldg(&nc_ptr[i]);
    }
}

// Dilated causal depthwise conv1d (kern=4, dilation=3 -> hist=9) with F16 weights [channels, kern]
// + SiLU + residual add `res_hc += gated + conv_out`.
// Supports res_hc == nullptr (update ple_conv_state only, e.g., for rs_replay rollback)
// and batch_slots != nullptr (batched 1-token-per-slot state update via batch_slots[b]).
__global__ void qwen4_ple_dilated_conv1d_add_kernel(
    const float* __restrict__ normed,      // [n_tok, channels]
    const float* __restrict__ gated,       // [n_tok, channels] (may be nullptr if res_hc == nullptr)
    const __half* __restrict__ conv_w_f16, // [channels, conv_kernel] (GGML [conv_kernel, channels])
    float* __restrict__ ple_conv_state,    // [hist, channels] (or [max_slots, batch_state_stride])
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* __restrict__ batch_slots, // nullptr for single-stream, else [n_tok] slot ids
    size_t batch_state_stride,
    float* __restrict__ res_hc,            // [n_tok, channels] in-place (nullptr = state-only replay)
    float* __restrict__ ple_conv_state_mid // nullable; snapshot after t=0 for K=1 ping-pong
) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const uint32_t hist = (conv_kernel - 1u) * dilation;
    if (hist > 16u || conv_kernel > 8u) return;

    float w_reg[8];
    if (res_hc != nullptr) {
        const size_t w_base = static_cast<size_t>(c) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) {
            w_reg[k] = __half2float(__ldg(&conv_w_f16[w_base + k]));
        }
    }

    if (batch_slots != nullptr) {
        const uint32_t b = blockIdx.y;
        if (b >= n_tok) return;
        const uint32_t slot = loopy_ld_act(&batch_slots[b]);
        float* st_ptr = ple_conv_state + static_cast<size_t>(slot) * batch_state_stride;
        float buf[16];
        for (uint32_t s = 0u; s < hist; ++s) {
            buf[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * channels + c]);
        }
        const size_t off = static_cast<size_t>(b) * channels + c;
        const float cur = loopy_ld_act(&normed[off]);
        if (res_hc != nullptr) {
            float sum = 0.0f;
            for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
                sum = fmaf(w_reg[k], buf[k * dilation], sum);
            }
            sum = fmaf(w_reg[conv_kernel - 1u], cur, sum);
            const float gv = (gated != nullptr) ? loopy_ld_act(&gated[off]) : 0.0f;
            res_hc[off] = loopy_ld_act(&res_hc[off]) + gv + qwen4_silu(sum);
        }
        for (uint32_t s = 0u; s + 1u < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * channels + c] = buf[s + 1u];
        }
        if (hist > 0u) {
            st_ptr[static_cast<size_t>(hist - 1u) * channels + c] = cur;
        }
    } else {
        float buf[16];
        for (uint32_t s = 0u; s < hist; ++s) {
            buf[s] = loopy_ld_act(&ple_conv_state[static_cast<size_t>(s) * channels + c]);
        }
        for (uint32_t t = 0u; t < n_tok; ++t) {
            const size_t off = static_cast<size_t>(t) * channels + c;
            const float cur = loopy_ld_act(&normed[off]);
            if (res_hc != nullptr) {
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
                    sum = fmaf(w_reg[k], buf[k * dilation], sum);
                }
                sum = fmaf(w_reg[conv_kernel - 1u], cur, sum);
                const float gv = (gated != nullptr) ? loopy_ld_act(&gated[off]) : 0.0f;
                res_hc[off] = loopy_ld_act(&res_hc[off]) + gv + qwen4_silu(sum);
            }
            for (uint32_t s = 0u; s + 1u < hist; ++s) {
                buf[s] = buf[s + 1u];
            }
            if (hist > 0u) {
                buf[hist - 1u] = cur;
            }
            if (t == 0u && ple_conv_state_mid != nullptr) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&ple_conv_state_mid[static_cast<size_t>(s) * channels + c], buf[s]);
                }
            }
        }
        for (uint32_t s = 0u; s < hist; ++s) {
            ple_conv_state[static_cast<size_t>(s) * channels + c] = buf[s];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Gated DeltaNet (30 layers, §4.5)
// ---------------------------------------------------------------------------

__global__ void qwen4_gdn_beta_decay_kernel(
    const float* __restrict__ ba_or_beta, // [n_tok, 2*H_v] if alpha_in==nullptr else [n_tok, H_v]
    const float* __restrict__ alpha_in,   // optional split alpha [n_tok, H_v]
    const float* __restrict__ dt_bias,    // [H_v]
    const float* __restrict__ ssm_a,      // [H_v]
    uint32_t n_tok,
    uint32_t n_v_heads,
    float* __restrict__ beta_out,         // [n_tok, H_v]
    float* __restrict__ g_out             // [n_tok, H_v]
) {
    LOOPY_PDL_ENTRY();
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_v_heads || t >= n_tok) return;

    float beta_raw;
    float alpha_raw;
    if (alpha_in == nullptr) {
        const size_t base = static_cast<size_t>(t) * (2u * n_v_heads);
        beta_raw = loopy_ld_act(&ba_or_beta[base + h]);
        alpha_raw = loopy_ld_act(&ba_or_beta[base + n_v_heads + h]);
    } else {
        const size_t base = static_cast<size_t>(t) * n_v_heads;
        beta_raw = loopy_ld_act(&ba_or_beta[base + h]);
        alpha_raw = loopy_ld_act(&alpha_in[base + h]);
    }

    const size_t out_idx = static_cast<size_t>(t) * n_v_heads + h;
    beta_out[out_idx] = qwen4_sigmoid(beta_raw);
    const float x = alpha_raw + __ldg(&dt_bias[h]);
    g_out[out_idx] = qwen4_softplus(x) * __ldg(&ssm_a[h]);
}

// Fused GDN causal depthwise conv1d + SiLU + Q/K/V split + exact L2 norm on Q and K.
// Each CTA owns one head in [0 .. 2*h_k + h_v - 1].
// Supports head_dim <= 256, qkv_stride (12288 for merged qkvz or 8192 contiguous),
// batch_slots != nullptr (batched 1-token-per-slot via batch_slots[b]), and
// q_out/k_out/v_out == nullptr for state-only replay.
__global__ void qwen4_gdn_conv1d_silu_l2norm_kernel(
    const float* __restrict__ qkv_in,      // [n_tok, qkv_stride]
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,      // [conv_ch, conv_kernel] (GGML [conv_kernel, conv_ch])
    float* __restrict__ conv_state,        // [hist, conv_ch] (or [max_slots, batch_state_stride])
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    const uint32_t* __restrict__ batch_slots, // nullptr for single-stream, else [n_tok] slot ids
    size_t batch_state_stride,
    float* __restrict__ q_out,             // [n_tok, h_k, head_k_dim] (nullable)
    float* __restrict__ k_out,             // [n_tok, h_k, head_k_dim] (nullable)
    float* __restrict__ v_out,             // [n_tok, h_v, head_v_dim] (nullable)
    float* __restrict__ conv_state_mid     // nullable; snapshot after t=0 for K=1 ping-pong
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];

    const uint32_t head_global = blockIdx.x;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) return;

    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;
    if (hist > 7u || conv_kernel > 8u) return;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const bool write_out = is_q ? (q_out != nullptr) : (is_k ? (k_out != nullptr) : (v_out != nullptr));

    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + blockDim.x;
    const bool v0 = (d0 < hdim);
    const bool v1 = (d1 < hdim);

    float w0[8], w1[8];
    if (write_out) {
        if (v0) {
            const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
            for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
        }
        if (v1) {
            const size_t wb = static_cast<size_t>(ch_base + d1) * conv_kernel;
            for (uint32_t k = 0u; k < conv_kernel; ++k) w1[k] = __ldg(&conv_w[wb + k]);
        }
    }

    const bool is_batched = (batch_slots != nullptr);
    const uint32_t t_start = is_batched ? blockIdx.y : 0u;
    const uint32_t t_end = is_batched ? (blockIdx.y + 1u) : n_tok;
    if (t_start >= n_tok) return;

    float* st_ptr = is_batched
        ? (conv_state + static_cast<size_t>(loopy_ld_act(&batch_slots[blockIdx.y])) * batch_state_stride)
        : conv_state;

    float b0[8], b1[8];
    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b0[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
        }
    }
    if (v1) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b1[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d1)]);
        }
    }

    for (uint32_t t = t_start; t < t_end; ++t) {
        const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
        float y0 = 0.0f;
        float y1 = 0.0f;
        if (v0) {
            const float cur = loopy_ld_act(&in_row[d0]);
            if (write_out) {
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
                sum = fmaf(w0[conv_kernel - 1u], cur, sum);
                y0 = qwen4_silu(sum);
            }
            for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
            if (hist > 0u) b0[hist - 1u] = cur;
        }
        if (v1) {
            const float cur = loopy_ld_act(&in_row[d1]);
            if (write_out) {
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w1[k], b1[k], sum);
                sum = fmaf(w1[conv_kernel - 1u], cur, sum);
                y1 = qwen4_silu(sum);
            }
            for (uint32_t s = 0u; s + 1u < hist; ++s) b1[s] = b1[s + 1u];
            if (hist > 0u) b1[hist - 1u] = cur;
        }

        if (write_out) {
            if (is_q || is_k) {
                // Exact L2 norm: x / sqrt(sum(x^2) + eps) (NOT RMSNorm!).
                float sq = 0.0f;
                if (v0) sq = fmaf(y0, y0, sq);
                if (v1) sq = fmaf(y1, y1, sq);
                sq = block_reduce_sum(sq, smem_warp);
                const float inv = rsqrtf(sq + eps);
                float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
                if (v0) dst[d0] = y0 * inv;
                if (v1) dst[d1] = y1 * inv;
            } else {
                float* dst = v_out + (static_cast<size_t>(t) * h_v + h_loc) * head_v_dim;
                if (v0) dst[d0] = y0;
                if (v1) dst[d1] = y1;
            }
        }
        if (t == 0u && !is_batched && conv_state_mid != nullptr) {
            if (v0) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid[static_cast<size_t>(s) * conv_ch + (ch_base + d0)], b0[s]);
                }
            }
            if (v1) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid[static_cast<size_t>(s) * conv_ch + (ch_base + d1)], b1[s]);
                }
            }
        }
    }

    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
        }
    }
    if (v1) {
        for (uint32_t s = 0u; s < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d1)] = b1[s];
        }
    }
}

// Identical to qwen4_dot_f4 in qwen4_quant.cu (F32 small-m GEMV per-thread dot).
__device__ __forceinline__ float qwen4_ba_dot_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// 1-token single-stream GDN conv1d + SiLU + L2 norm fused in parallel with the F32 [beta | alpha]
// projection across grid = n_ba_rows + total_heads (128 CTAs -> 2x SM occupancy on RTX 5090):
// CTAs 0..n_ba_rows-1 compute ba rows (with exact gemv_f32_1tok_small_m_kernel math), while CTAs
// n_ba_rows..n_ba_rows+total_heads-1 prefetch conv_w before PDL and compute conv1d+SiLU+L2 norm.
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_ba_1tok_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ ba_w,   // [n_ba_rows, n_cols] F32
    uint32_t n_ba_rows,
    uint32_t n_cols,
    const float* __restrict__ x,      // [n_cols]
    float* __restrict__ ba_out        // [n_ba_rows]
) {
    __shared__ float smem_warp[8];
    const uint32_t bid = blockIdx.x;
    if (bid < n_ba_rows) {
        const uint32_t c4 = n_cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(ba_w + static_cast<size_t>(bid) * n_cols);
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        LOOPY_PDL_ENTRY();
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) acc += qwen4_ba_dot_f4(pw[k], loopy_ld_act(&x4[i]));
        }
        for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
            acc += qwen4_ba_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
        }
        const float total = block_reduce_sum(acc, smem_warp);
        if (threadIdx.x == 0u) {
            ba_out[bid] = total;
        }
        return;
    }

    const uint32_t head_global = bid - n_ba_rows;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const uint32_t d0 = threadIdx.x;
    const bool v0 = (d0 < hdim);
    float w0[8];
    if (v0) {
        const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
    }
    LOOPY_PDL_ENTRY();

    float y0 = 0.0f;
    if (v0) {
        float b0[8];
        for (uint32_t s = 0u; s < hist; ++s) {
            b0[s] = loopy_ld_act(&conv_state[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
        }
        const float cur = loopy_ld_act(&qkv_in[ch_base + d0]);
        float sum = 0.0f;
        for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
        sum = fmaf(w0[conv_kernel - 1u], cur, sum);
        y0 = qwen4_silu(sum);
        for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
        if (hist > 0u) b0[hist - 1u] = cur;
        for (uint32_t s = 0u; s < hist; ++s) {
            conv_state[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
        }
    }
    if (is_q || is_k) {
        float sq = 0.0f;
        if (v0) sq = fmaf(y0, y0, sq);
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf(sq + eps);
        float* dst = (is_q ? q_out : k_out) + static_cast<size_t>(h_loc) * head_k_dim;
        if (v0) dst[d0] = y0 * inv;
    } else {
        if (v0) v_out[static_cast<size_t>(h_loc) * head_v_dim + d0] = y0;
    }
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_1tok(
    uint64_t stream, uint64_t qkv_in, uint64_t conv_w, uint64_t conv_state,
    uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim, uint32_t conv_kernel, float eps,
    uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x, uint64_t ba_out
) {
    const uint32_t total_heads = 2u * h_k + h_v;
    // The beta/alpha part reproduces qwen4_gemv_f32_1tok_small_m_kernel, which launch_f32_gemm
    // runs for one token only when n_rows <= 512, n_cols >= 512 and n_cols % 4 == 0.
    if (total_heads == 0u || n_ba_rows == 0u || n_ba_rows > 512u
        || head_k_dim > 256u || head_v_dim > 256u
        || conv_kernel == 0u || conv_kernel > 8u || (n_cols & 3u) != 0u || n_cols < 512u) {
        return -1;
    }
    loopy_launch_pdl(qwen4_gdn_conv1d_ba_1tok_kernel, n_ba_rows + total_heads, 256, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const float*>(qkv_in), reinterpret_cast<const float*>(conv_w),
        reinterpret_cast<float*>(conv_state), h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
        reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
        reinterpret_cast<float*>(ba_out));
    return static_cast<int32_t>(cudaGetLastError());
}

// Multi-token (n_tok = 2..8, single-stream) parallel-CTA GDN conv1d + SiLU + L2 norm and
// F32 [beta | alpha] GEMM + beta/decay directly to beta_out and g_out across grid = n_ba_rows + total_heads.
template <uint32_t TC>
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_ba_ntok_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ ba_w,
    uint32_t n_ba_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    float* __restrict__ conv_state_mid
) {
    __shared__ float s_red[8][TC];
    __shared__ float smem_warp[8];
    const uint32_t bid = blockIdx.x;

    if (bid < n_ba_rows) {
        const uint32_t c4 = n_cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(ba_w + static_cast<size_t>(bid) * n_cols);
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        float dt_b = 0.0f, sa = 0.0f;
        if (bid >= h_v) {
            const uint32_t hv = bid - h_v;
            if (hv < h_v) {
                dt_b = __ldg(&dt_bias[hv]);
                sa = __ldg(&ssm_a[hv]);
            }
        }
        LOOPY_PDL_ENTRY();

        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) acc[t] = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) {
#pragma unroll
                for (uint32_t t = 0u; t < TC; ++t) {
                    if (t < n_tok) acc[t] += qwen4_ba_dot_f4(pw[k], loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
                }
            }
        }
        for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
            const float4 wv = __ldg(&w4[i]);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_tok) acc[t] += qwen4_ba_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
            }
        }
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_tok) {
                const float v = warp_reduce_sum(acc[t]);
                if (lane == 0u) s_red[warp][t] = v;
            }
        }
        __syncthreads();
        if (warp == 0u) {
            for (uint32_t t = 0u; t < n_tok; ++t) {
                float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
                total = warp_reduce_sum(total);
                if (lane == 0u) {
                    if (bid < h_v) {
                        beta_out[static_cast<size_t>(t) * h_v + bid] = qwen4_sigmoid(total);
                    } else {
                        const uint32_t hv = bid - h_v;
                        if (hv < h_v) {
                            const float gx = total + dt_b;
                            g_out[static_cast<size_t>(t) * h_v + hv] = qwen4_softplus(gx) * sa;
                        }
                    }
                }
            }
        }
        return;
    }

    const uint32_t head_global = bid - n_ba_rows;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const uint32_t d0 = threadIdx.x;
    const bool v0 = (d0 < hdim);
    float w0[8];
    if (v0) {
        const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
    }
    LOOPY_PDL_ENTRY();

    if (conv_kernel == 4u) {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        if (v0) {
            b0 = loopy_ld_act(&conv_state[static_cast<size_t>(0u) * conv_ch + (ch_base + d0)]);
            b1 = loopy_ld_act(&conv_state[static_cast<size_t>(1u) * conv_ch + (ch_base + d0)]);
            b2 = loopy_ld_act(&conv_state[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)]);
        }
        for (uint32_t t = 0u; t < n_tok; ++t) {
            const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
            float y0 = 0.0f;
            if (v0) {
                const float cur = loopy_ld_act(&in_row[d0]);
                float sum = fmaf(w0[0], b0, 0.0f);
                sum = fmaf(w0[1], b1, sum);
                sum = fmaf(w0[2], b2, sum);
                sum = fmaf(w0[3], cur, sum);
                y0 = qwen4_silu(sum);
                b0 = b1;
                b1 = b2;
                b2 = cur;
            }
            if (is_q || is_k) {
                float sq = v0 ? (y0 * y0) : 0.0f;
                sq = block_reduce_sum(sq, smem_warp);
                const float inv = rsqrtf(sq + eps);
                float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
                if (v0) dst[d0] = y0 * inv;
            } else {
                if (v0) v_out[(static_cast<size_t>(t) * h_v + h_loc) * head_v_dim + d0] = y0;
            }
            if (t == 0u && conv_state_mid != nullptr && v0) {
                __stcs(&conv_state_mid[static_cast<size_t>(0u) * conv_ch + (ch_base + d0)], b0);
                __stcs(&conv_state_mid[static_cast<size_t>(1u) * conv_ch + (ch_base + d0)], b1);
                __stcs(&conv_state_mid[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)], b2);
            }
        }
        if (v0) {
            conv_state[static_cast<size_t>(0u) * conv_ch + (ch_base + d0)] = b0;
            conv_state[static_cast<size_t>(1u) * conv_ch + (ch_base + d0)] = b1;
            conv_state[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)] = b2;
        }
    } else {
        float b0[8];
        if (v0) {
            for (uint32_t s = 0u; s < hist; ++s) {
                b0[s] = loopy_ld_act(&conv_state[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
            }
        }

        for (uint32_t t = 0u; t < n_tok; ++t) {
            const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
            float y0 = 0.0f;
            if (v0) {
                const float cur = loopy_ld_act(&in_row[d0]);
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
                sum = fmaf(w0[conv_kernel - 1u], cur, sum);
                y0 = qwen4_silu(sum);
                for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
                if (hist > 0u) b0[hist - 1u] = cur;
            }
            if (is_q || is_k) {
                float sq = v0 ? (y0 * y0) : 0.0f;
                sq = block_reduce_sum(sq, smem_warp);
                const float inv = rsqrtf(sq + eps);
                float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
                if (v0) dst[d0] = y0 * inv;
            } else {
                if (v0) v_out[(static_cast<size_t>(t) * h_v + h_loc) * head_v_dim + d0] = y0;
            }
            if (t == 0u && conv_state_mid != nullptr && v0) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid[static_cast<size_t>(s) * conv_ch + (ch_base + d0)], b0[s]);
                }
            }
        }

        if (v0) {
            for (uint32_t s = 0u; s < hist; ++s) {
                conv_state[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
            }
        }
    }
}

static int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out, uint64_t conv_state_mid
) {
    const uint32_t total_heads = 2u * h_k + h_v;
    if (n_tok < 2u || n_tok > 8u || total_heads == 0u || n_ba_rows == 0u || n_ba_rows != 2u * h_v
        || n_ba_rows > 512u || head_k_dim > 256u || head_v_dim > 256u
        || conv_kernel == 0u || conv_kernel > 8u || (n_cols & 3u) != 0u || n_cols < 512u) {
        return -1;
    }
    const uint32_t grid = n_ba_rows + total_heads;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_ntok_kernel<2u>, grid, 256, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
            reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<const float*>(ssm_a),
            reinterpret_cast<float*>(beta_out), reinterpret_cast<float*>(g_out),
            reinterpret_cast<float*>(conv_state_mid));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_ntok_kernel<4u>, grid, 256, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
            reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<const float*>(ssm_a),
            reinterpret_cast<float*>(beta_out), reinterpret_cast<float*>(g_out),
            reinterpret_cast<float*>(conv_state_mid));
    } else {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_ntok_kernel<8u>, grid, 256, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
            reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<const float*>(ssm_a),
            reinterpret_cast<float*>(beta_out), reinterpret_cast<float*>(g_out),
            reinterpret_cast<float*>(conv_state_mid));
    }
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out
) {
    return loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, q_out, k_out, v_out, ba_w, n_ba_rows, n_cols, x, dt_bias, ssm_a,
        beta_out, g_out, 0ULL);
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out, uint64_t conv_state_mid
) {
    return loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, q_out, k_out, v_out, ba_w, n_ba_rows, n_cols, x, dt_bias, ssm_a,
        beta_out, g_out, conv_state_mid);
}

// Token-parallel prefill variant (single stream, n_tok > 1): grid (heads, ceil(n_tok / 16)).
// Each output token only needs inputs t-hist..t, so CTAs read history straight from qkv_in
// (or the old conv_state for t < hist). conv_state is rewritten by a separate kernel afterwards.
__global__ void qwen4_gdn_conv1d_silu_l2norm_prefill_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out
) {
    constexpr uint32_t T_PER_CTA = 16u;
    __shared__ float smem_warp[8];

    const uint32_t head_global = blockIdx.x;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) return;
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;
    if (hist > 7u || conv_kernel > 8u) return;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));
    float* dst_base = is_q ? q_out : (is_k ? k_out : v_out);
    if (dst_base == nullptr) return;

    const uint32_t t0 = blockIdx.y * T_PER_CTA;
    if (t0 >= n_tok) return;
    const uint32_t t1 = min(n_tok, t0 + T_PER_CTA);

    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + blockDim.x;
    const bool v0 = (d0 < hdim);
    const bool v1 = (d1 < hdim);
    float w0[8], w1[8];
    if (v0) for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[static_cast<size_t>(ch_base + d0) * conv_kernel + k]);
    if (v1) for (uint32_t k = 0u; k < conv_kernel; ++k) w1[k] = __ldg(&conv_w[static_cast<size_t>(ch_base + d1) * conv_kernel + k]);

    for (uint32_t t = t0; t < t1; ++t) {
        float y0 = 0.0f, y1 = 0.0f;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t k = 0u; k < conv_kernel; ++k) {
            // Tap k reads the input at time t - hist + k.
            const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>(hist) + static_cast<int32_t>(k);
            const float* row = (src_t >= 0)
                ? (qkv_in + static_cast<size_t>(src_t) * qkv_stride)
                : (conv_state + static_cast<size_t>(static_cast<int32_t>(hist) + src_t) * conv_ch);
            if (v0) s0 = fmaf(w0[k], __ldg(&row[ch_base + d0]), s0);
            if (v1) s1 = fmaf(w1[k], __ldg(&row[ch_base + d1]), s1);
        }
        if (v0) y0 = qwen4_silu(s0);
        if (v1) y1 = qwen4_silu(s1);
        if (is_q || is_k) {
            float sq = 0.0f;
            if (v0) sq = fmaf(y0, y0, sq);
            if (v1) sq = fmaf(y1, y1, sq);
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf(sq + eps);
            float* dst = dst_base + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
            if (v0) dst[d0] = y0 * inv;
            if (v1) dst[d1] = y1 * inv;
        } else {
            float* dst = dst_base + (static_cast<size_t>(t) * h_v + h_loc) * head_v_dim;
            if (v0) dst[d0] = y0;
            if (v1) dst[d1] = y1;
        }
    }
}

// conv_state[s] = input at time n_tok - hist + s (falls back to old state when n_tok < hist).
// Runs after the prefill conv kernel, which still reads the old state.
__global__ void qwen4_gdn_conv_state_update_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    float* __restrict__ conv_state,
    uint32_t n_tok,
    uint32_t conv_ch,
    uint32_t hist
) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_ch || hist == 0u || hist > 7u) return;
    float nv[8];
    for (uint32_t s = 0u; s < hist; ++s) {
        const int32_t src_t = static_cast<int32_t>(n_tok) - static_cast<int32_t>(hist) + static_cast<int32_t>(s);
        nv[s] = (src_t >= 0)
            ? qkv_in[static_cast<size_t>(src_t) * qkv_stride + ch]
            : conv_state[static_cast<size_t>(s + n_tok) * conv_ch + ch];
    }
    for (uint32_t s = 0u; s < hist; ++s) {
        conv_state[static_cast<size_t>(s) * conv_ch + ch] = nv[s];
    }
}

// Specialized Blackwell fast GDN recurrence for head_k_dim == 128 (single-token & batched decode).
// State layout: ssm_state[hv, j, i] = S_hv[i, j] (row j has 128 contiguous floats = 32 float4s).
// CRITICAL: hk = hv % h_k (modulo, NOT hv / 2!).
// 4 warps/CTA (1,024 CTAs = 6 CTAs/SM for n_tok=1); supports batch_slots and out == nullptr (rs_replay).
__global__ void qwen4_gdn_recurrence_k128_1tok_kernel(
    const float* __restrict__ q,          // [n_tok, h_k, 128] (nullable if out == nullptr)
    const float* __restrict__ k,          // [n_tok, h_k, 128]
    const float* __restrict__ v,          // [n_tok, h_v, head_v_dim]
    const float* __restrict__ g,          // [n_tok, h_v]
    const float* __restrict__ beta,       // [n_tok, h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128] (or [max_slots, batch_state_stride])
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    const uint32_t* __restrict__ batch_slots, // nullptr for single-stream, else [n_tok] slot ids
    size_t batch_state_stride,
    float* __restrict__ out               // [n_tok, h_v, head_v_dim] (nullable for rs_replay)
) {
    LOOPY_PDL_ENTRY();
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 4u + warp;
    if (hv >= h_v || j >= head_v_dim) return;

    const bool is_batched = (batch_slots != nullptr);
    const uint32_t b = is_batched ? blockIdx.z : 0u;
    if (b >= n_tok) return;

    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    float* st_base = is_batched
        ? (ssm_state + static_cast<size_t>(loopy_ld_act(&batch_slots[b])) * batch_state_stride)
        : ssm_state;
    const size_t row_off = (static_cast<size_t>(hv) * head_v_dim + j) * 32u + lane;
    float4* st4 = reinterpret_cast<float4*>(st_base);
    float4 s_reg = loopy_ld_act(&st4[row_off]);

    const float4* k4_ptr = reinterpret_cast<const float4*>(k + (static_cast<size_t>(b) * h_k + hk) * 128u);
    const float4 kv_in = loopy_ld_act(&k4_ptr[lane]);

    const float decay = expf(loopy_ld_act(&g[static_cast<size_t>(b) * h_v + hv]));
    const float b_val = loopy_ld_act(&beta[static_cast<size_t>(b) * h_v + hv]);
    const float vj = loopy_ld_act(&v[(static_cast<size_t>(b) * h_v + hv) * head_v_dim + j]);

    s_reg.x *= decay;
    s_reg.y *= decay;
    s_reg.z *= decay;
    s_reg.w *= decay;

    float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
    kv_dot = warp_reduce_sum(kv_dot);

    const float delta = (vj - kv_dot) * b_val;
    s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
    s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
    s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
    s_reg.w = fmaf(kv_in.w, delta, s_reg.w);

    st4[row_off] = s_reg;

    if (out != nullptr) {
        const float4* q4_ptr = reinterpret_cast<const float4*>(q + (static_cast<size_t>(b) * h_k + hk) * 128u);
        const float4 qv_in = loopy_ld_act(&q4_ptr[lane]);
        float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
        q_dot = warp_reduce_sum(q_dot);
        if (lane == 0u) {
            out[(static_cast<size_t>(b) * h_v + hv) * head_v_dim + j] = scale * q_dot;
        }
    }
}

// 1-token GDN recurrence (head_k_dim 128, single stream) with qwen4_gdn_beta_decay folded in:
// reads the merged [beta | alpha] projection and computes beta = sigmoid(beta_raw) and
// g = softplus(alpha_raw + dt_bias) * ssm_a exactly as qwen4_gdn_beta_decay_kernel does, then
// runs the qwen4_gdn_recurrence_k128_1tok_kernel math unchanged.
__global__ void qwen4_gdn_recurrence_k128_1tok_ba_kernel(
    const float* __restrict__ q,          // [h_k, 128]
    const float* __restrict__ k,          // [h_k, 128]
    const float* __restrict__ v,          // [h_v, head_v_dim]
    const float* __restrict__ ba,         // [2 * h_v] = [beta_raw | alpha_raw]
    const float* __restrict__ dt_bias,    // [h_v]
    const float* __restrict__ ssm_a,      // [h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128]
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out,              // [h_v, head_v_dim]
    const float* __restrict__ z,          // optional fused gate [1, z_stride]
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,   // optional [head_v_dim]
    float eps,
    unsigned int* __restrict__ gdn_done   // optional zeroed [h_v] atomic counter
) {
    const uint32_t hv = blockIdx.x;
    const float dt_b = (hv < h_v) ? __ldg(&dt_bias[hv]) : 0.0f;
    const float sa = (hv < h_v) ? __ldg(&ssm_a[hv]) : 0.0f;
    LOOPY_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 4u + warp;
    if (hv >= h_v) return;

    if (j < head_v_dim) {
        const uint32_t hk = hv % h_k;
        const float scale = rsqrtf(128.0f);

        const size_t row_off = (static_cast<size_t>(hv) * head_v_dim + j) * 32u + lane;
        float4* st4 = reinterpret_cast<float4*>(ssm_state);
        float4 s_reg = loopy_ld_act(&st4[row_off]);

        const float4* k4_ptr = reinterpret_cast<const float4*>(k + static_cast<size_t>(hk) * 128u);
        const float4 kv_in = loopy_ld_act(&k4_ptr[lane]);

        float b_val = 0.0f;
        float decay = 0.0f;
        if (lane == 0u) {
            const float beta_raw = loopy_ld_act(&ba[hv]);
            const float alpha_raw = loopy_ld_act(&ba[h_v + hv]);
            b_val = qwen4_sigmoid(beta_raw);
            const float g_val = qwen4_softplus(alpha_raw + dt_b) * sa;
            decay = expf(g_val);
        }
        b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
        decay = __shfl_sync(0xFFFFFFFFu, decay, 0);
        const float vj = loopy_ld_act(&v[static_cast<size_t>(hv) * head_v_dim + j]);

        s_reg.x *= decay;
        s_reg.y *= decay;
        s_reg.z *= decay;
        s_reg.w *= decay;

        float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
        kv_dot = warp_reduce_sum(kv_dot);

        const float delta = (vj - kv_dot) * b_val;
        s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
        s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
        s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
        s_reg.w = fmaf(kv_in.w, delta, s_reg.w);

        st4[row_off] = s_reg;

        const float4* q4_ptr = reinterpret_cast<const float4*>(q + static_cast<size_t>(hk) * 128u);
        const float4 qv_in = loopy_ld_act(&q4_ptr[lane]);
        float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
        q_dot = warp_reduce_sum(q_dot);
        if (lane == 0u) {
            out[static_cast<size_t>(hv) * head_v_dim + j] = scale * q_dot;
        }
    }

    if (z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        __shared__ bool s_last;
        __shared__ float smem_warp[8];
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(&gdn_done[hv], gridDim.y - 1u);
            s_last = (prev == gridDim.y - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        float* o_ptr = out + static_cast<size_t>(hv) * head_v_dim;
        const float* z_ptr = z + z_offset + static_cast<size_t>(hv) * head_v_dim;
        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = threadIdx.x + blockDim.x;
        const float v0 = (i0 < head_v_dim) ? __ldcg(&o_ptr[i0]) : 0.0f;
        const float v1 = (i1 < head_v_dim) ? __ldcg(&o_ptr[i1]) : 0.0f;
        float sq = fmaf(v0, v0, v1 * v1);
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
        if (i0 < head_v_dim) {
            o_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
        }
        if (i1 < head_v_dim) {
            o_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
        }
    }
}

extern "C" int32_t loopy_cuda_qwen4_gdn_recurrence_1tok_ba(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t ba, uint64_t dt_bias, uint64_t ssm_a,
    uint64_t ssm_state, uint32_t h_k, uint32_t h_v, uint32_t head_v_dim, uint64_t out
) {
    if (h_k == 0u || h_v == 0u || head_v_dim == 0u) return 0;
    dim3 grid(h_v, (head_v_dim + 3u) / 4u, 1u);
    loopy_launch_pdl(qwen4_gdn_recurrence_k128_1tok_ba_kernel, grid, 128, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k), reinterpret_cast<const float*>(v),
        reinterpret_cast<const float*>(ba), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(ssm_a), reinterpret_cast<float*>(ssm_state),
        h_k, h_v, head_v_dim, reinterpret_cast<float*>(out),
        nullptr, 0u, 0u, nullptr, 0.0f, nullptr);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_gdn_recurrence_1tok_ba_gated(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t ba, uint64_t dt_bias, uint64_t ssm_a,
    uint64_t ssm_state, uint32_t h_k, uint32_t h_v, uint32_t head_v_dim, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done
) {
    if (h_k == 0u || h_v == 0u || head_v_dim == 0u) return 0;
    dim3 grid(h_v, (head_v_dim + 3u) / 4u, 1u);
    loopy_launch_pdl(qwen4_gdn_recurrence_k128_1tok_ba_kernel, grid, 128, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k), reinterpret_cast<const float*>(v),
        reinterpret_cast<const float*>(ba), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(ssm_a), reinterpret_cast<float*>(ssm_state),
        h_k, h_v, head_v_dim, reinterpret_cast<float*>(out),
        reinterpret_cast<const float*>(z), z_stride, z_offset,
        reinterpret_cast<const float*>(ssm_norm), eps, reinterpret_cast<unsigned int*>(gdn_done));
    return static_cast<int32_t>(cudaGetLastError());
}

// Specialized Blackwell fast GDN prefill/verify recurrence for head_k_dim == 128 (n_tok > 1, single-stream).
// 8 warps/CTA (8 rows j share SMEM q/k -> 2x less Q/K global traffic) + SMEM-staged coalesced V reads & O writes.
// Keeps S[i, j] in registers across ALL n_tok tokens (reads/writes 2 MiB state ONCE even for pp2048!).
template <uint32_t T_TILE = 16u>
__global__ void __launch_bounds__(256) qwen4_gdn_recurrence_k128_prefill_kernel(
    const float* __restrict__ q,          // [n_tok, h_k, 128] (nullable if out == nullptr)
    const float* __restrict__ k,          // [n_tok, h_k, 128]
    const float* __restrict__ v,          // [n_tok, h_v, head_v_dim]
    const float* __restrict__ g,          // [n_tok, h_v]
    const float* __restrict__ beta,       // [n_tok, h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128]
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out,              // [n_tok, h_v, head_v_dim] (nullable for rs_replay)
    const float* __restrict__ z,          // optional fused gate [n_tok, z_stride]
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,   // optional [head_v_dim]
    float eps,
    unsigned int* __restrict__ gdn_done,  // optional zeroed [h_v] atomic counter
    float* __restrict__ ssm_state_mid     // nullable; snapshot after t=0 for K=1 ping-pong
) {
    LOOPY_PDL_ENTRY();
    __shared__ float4 smem_q4[T_TILE][32];
    __shared__ float4 smem_k4[T_TILE][32];
    __shared__ float smem_decay[T_TILE];
    __shared__ float smem_beta[T_TILE];
    __shared__ float smem_v[T_TILE][8];
    __shared__ float smem_o[T_TILE][8];

    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j_base = blockIdx.y * 8u;
    const uint32_t j = j_base + warp;
    if (hv >= h_v) return;
    const bool valid_row = (j < head_v_dim);
    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    const size_t row_off = (static_cast<size_t>(hv) * head_v_dim + j) * 32u + lane;
    float4* st4 = reinterpret_cast<float4*>(ssm_state);
    float4 s_reg = valid_row ? loopy_ld_act(&st4[row_off]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t t_base = 0u; t_base < n_tok; t_base += T_TILE) {
        const uint32_t tc = min(T_TILE, n_tok - t_base);
        const uint32_t total_vec = tc * 32u;
        for (uint32_t idx = threadIdx.x; idx < total_vec; idx += 256u) {
            const uint32_t ti = idx >> 5;
            const uint32_t l = idx & 31u;
            const size_t qk_off = (static_cast<size_t>(t_base + ti) * h_k + hk) * 128u;
            if (out != nullptr) {
                smem_q4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(q + qk_off)[l]);
            }
            smem_k4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(k + qk_off)[l]);
        }
        // Coalesced load of V[t_base..t_base+tc, hv, j_base..j_base+7] (up to 128 floats, 128 threads).
        if (threadIdx.x < tc * 8u) {
            const uint32_t ti = threadIdx.x >> 3;
            const uint32_t w = threadIdx.x & 7u;
            const uint32_t jg = j_base + w;
            smem_v[ti][w] = (jg < head_v_dim)
                ? loopy_ld_act(&v[(static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + jg])
                : 0.0f;
        }
        if (threadIdx.x < tc) {
            const size_t gb_off = static_cast<size_t>(t_base + threadIdx.x) * h_v + hv;
            smem_decay[threadIdx.x] = expf(loopy_ld_act(&g[gb_off]));
            smem_beta[threadIdx.x] = loopy_ld_act(&beta[gb_off]);
        }
        __syncthreads();

        if (valid_row) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                const float4 kv_in = smem_k4[ti][lane];
                const float decay = smem_decay[ti];
                const float b_val = smem_beta[ti];
                const float vj = smem_v[ti][warp];

                s_reg.x *= decay;
                s_reg.y *= decay;
                s_reg.z *= decay;
                s_reg.w *= decay;

                float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
                kv_dot = warp_reduce_sum(kv_dot);

                const float delta = (vj - kv_dot) * b_val;
                s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
                s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
                s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
                s_reg.w = fmaf(kv_in.w, delta, s_reg.w);

                if (out != nullptr) {
                    const float4 qv_in = smem_q4[ti][lane];
                    float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
                    q_dot = warp_reduce_sum(q_dot);
                    if (lane == 0u) {
                        smem_o[ti][warp] = scale * q_dot;
                    }
                }
                if (t_base == 0u && ti == 0u && ssm_state_mid != nullptr) {
                    __stcs(&reinterpret_cast<float4*>(ssm_state_mid)[row_off], s_reg);
                }
            }
        }
        __syncthreads();

        // Coalesced store of out[t_base..t_base+tc, hv, j_base..j_base+7].
        if (out != nullptr && threadIdx.x < tc * 8u) {
            const uint32_t ti = threadIdx.x >> 3;
            const uint32_t w = threadIdx.x & 7u;
            const uint32_t jg = j_base + w;
            if (jg < head_v_dim) {
                out[(static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + jg] = smem_o[ti][w];
            }
        }
        if (t_base + T_TILE < n_tok) {
            __syncthreads();
        }
    }

    if (valid_row) {
        st4[row_off] = s_reg;
    }

    if (out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        __shared__ bool s_last;
        __shared__ float smem_warp_norm[8];
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(&gdn_done[hv], gridDim.y - 1u);
            s_last = (prev == gridDim.y - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        for (uint32_t t = 0u; t < n_tok; ++t) {
            float* o_ptr = out + (static_cast<size_t>(t) * h_v + hv) * head_v_dim;
            const float* z_ptr = z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(hv) * head_v_dim;
            const uint32_t i0 = threadIdx.x;
            const uint32_t i1 = threadIdx.x + 128u;
            const float v0 = (threadIdx.x < 128u && i0 < head_v_dim) ? __ldcg(&o_ptr[i0]) : 0.0f;
            const float v1 = (threadIdx.x < 128u && i1 < head_v_dim) ? __ldcg(&o_ptr[i1]) : 0.0f;
            float sq = fmaf(v0, v0, v1 * v1);
            sq = block_reduce_sum(sq, smem_warp_norm);
            const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
            if (threadIdx.x < 128u) {
                if (i0 < head_v_dim) {
                    o_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
                }
                if (i1 < head_v_dim) {
                    o_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
                }
            }
            if (t + 1u < n_tok) __syncthreads();
        }
    }
}

// GDN prefill recurrence v2 for head_k_dim == 128 and n_tok > 16 (prompt chunks only; MTP verify
// windows of 2..16 tokens keep the kernel above, which matches the 1-token decode bit for bit).
// 8 lanes per state row (16 floats each, float4 chunks l8, l8 + 8, l8 + 16, l8 + 24), 4 rows per
// warp, 16 rows per CTA. Dot products reduce over 8 lanes (3 shuffles instead of 5) and one smem
// read of k / q serves 4 rows. q / k / v / g / beta for the next 16-token tile load with cp.async
// while the current tile runs. Same math and the same summation order as the kernel above and
// the 1-token kernel, so all three give the same bits: lane l8 holds chunks l8 + 8m, the 32-lane
// warp_reduce_sum there adds chunk pairs 16 apart first, then 8 apart, then 4, 2 and 1, so here
// the in-lane sum is (m0 + m2) + (m1 + m3) and the shuffles go 4, 2, 1.
namespace gdn_v2 {
constexpr uint32_t T_TILE = 16u;

__device__ __forceinline__ void cp16(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(gmem_src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(gmem_src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}
} // namespace gdn_v2

// ROWS state rows per CTA (ROWS / 4 warps).
template <uint32_t ROWS>
__global__ void __launch_bounds__(ROWS * 8) qwen4_gdn_recurrence_k128_prefill_v2_kernel(
    const float* __restrict__ q,          // [n_tok, h_k, 128] (nullable if out == nullptr)
    const float* __restrict__ k,          // [n_tok, h_k, 128]
    const float* __restrict__ v,          // [n_tok, h_v, head_v_dim]
    const float* __restrict__ g,          // [n_tok, h_v]
    const float* __restrict__ beta,       // [n_tok, h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128]
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out               // [n_tok, h_v, head_v_dim] (nullable)
) {
    using namespace gdn_v2;
    constexpr uint32_t NTH = ROWS * 8u;
    constexpr uint32_t VQ = ROWS / 4u;        // float4 per token of v / out
    static_assert(NTH >= 2u * T_TILE && (T_TILE * 32u) % NTH == 0u, "bad GDN v2 config");
    __shared__ __align__(16) float4 sk[2][T_TILE][32];
    __shared__ __align__(16) float4 sq[2][T_TILE][32];
    __shared__ __align__(16) float sv[2][T_TILE][ROWS];
    __shared__ float sg[2][T_TILE];
    __shared__ float sb[2][T_TILE];
    __shared__ __align__(16) float so[T_TILE][ROWS];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = lane >> 3;           // row within the warp
    const uint32_t l8 = lane & 7u;
    const uint32_t r_loc = warp * 4u + sub;   // row within the CTA
    const uint32_t hv = blockIdx.x;
    const uint32_t hk = hv % h_k;
    const uint32_t j_base = blockIdx.y * ROWS;
    const uint32_t j = j_base + r_loc;
    const float scale = rsqrtf(128.0f);
    const bool has_q = out != nullptr;

    float4* st4 = reinterpret_cast<float4*>(ssm_state) + (static_cast<size_t>(hv) * head_v_dim + j) * 32u;
    float4 s[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) s[m] = st4[l8 + 8u * m];

    auto load_tile = [&](uint32_t buf, uint32_t t_base) {
        // q / k: T_TILE tokens x 32 float4 each.
#pragma unroll
        for (uint32_t it = 0; it < (T_TILE * 32u) / NTH; ++it) {
            const uint32_t idx = tid + it * NTH;
            const uint32_t ti = idx >> 5;
            const uint32_t c = idx & 31u;
            const bool ok = t_base + ti < n_tok;
            const size_t off = (static_cast<size_t>(ok ? t_base + ti : 0u) * h_k + hk) * 128u + c * 4u;
            cp16(&sk[buf][ti][c], k + off, ok);
            if (has_q) cp16(&sq[buf][ti][c], q + off, ok);
        }
        // v: T_TILE tokens x ROWS rows = VQ float4 per token.
        for (uint32_t idx = tid; idx < T_TILE * VQ; idx += NTH) {
            const uint32_t ti = idx / VQ;
            const uint32_t c = idx % VQ;
            const bool ok = t_base + ti < n_tok;
            const size_t off = (static_cast<size_t>(ok ? t_base + ti : 0u) * h_v + hv) * head_v_dim + j_base + c * 4u;
            cp16(&sv[buf][ti][c * 4u], v + off, ok);
        }
        if (tid < 2u * T_TILE) {
            const uint32_t ti = tid % T_TILE;
            const bool ok = t_base + ti < n_tok;
            const size_t off = static_cast<size_t>(ok ? t_base + ti : 0u) * h_v + hv;
            if (tid < T_TILE) cp4(&sg[buf][ti], g + off, ok);
            else cp4(&sb[buf][ti], beta + off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const uint32_t n_tiles = (n_tok + T_TILE - 1u) / T_TILE;
    load_tile(0u, 0u);
    for (uint32_t tile = 0; tile < n_tiles; ++tile) {
        const uint32_t buf = tile & 1u;
        const uint32_t t_base = tile * T_TILE;
        if (tile + 1u < n_tiles) {
            load_tile(buf ^ 1u, t_base + T_TILE);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const uint32_t tc = min(T_TILE, n_tok - t_base);
        for (uint32_t ti = 0; ti < tc; ++ti) {
            float4 kk[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) kk[m] = sk[buf][ti][l8 + 8u * m];
            const float decay = expf(sg[buf][ti]);
            const float b_val = sb[buf][ti];
            const float vj = sv[buf][ti][r_loc];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                s[m].x *= decay;
                s[m].y *= decay;
                s[m].z *= decay;
                s[m].w *= decay;
            }
            float p = (dot4(s[0], kk[0]) + dot4(s[2], kk[2])) + (dot4(s[1], kk[1]) + dot4(s[3], kk[3]));
            p += __shfl_xor_sync(0xffffffffu, p, 4);
            p += __shfl_xor_sync(0xffffffffu, p, 2);
            p += __shfl_xor_sync(0xffffffffu, p, 1);
            const float delta = (vj - p) * b_val;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                s[m].x = fmaf(kk[m].x, delta, s[m].x);
                s[m].y = fmaf(kk[m].y, delta, s[m].y);
                s[m].z = fmaf(kk[m].z, delta, s[m].z);
                s[m].w = fmaf(kk[m].w, delta, s[m].w);
            }
            if (has_q) {
                float4 qq[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) qq[m] = sq[buf][ti][l8 + 8u * m];
                float o = (dot4(s[0], qq[0]) + dot4(s[2], qq[2])) + (dot4(s[1], qq[1]) + dot4(s[3], qq[3]));
                o += __shfl_xor_sync(0xffffffffu, o, 4);
                o += __shfl_xor_sync(0xffffffffu, o, 2);
                o += __shfl_xor_sync(0xffffffffu, o, 1);
                if (l8 == 0u) so[ti][r_loc] = scale * o;
            }
        }
        __syncthreads();
        if (has_q) {
            for (uint32_t idx = tid; idx < T_TILE * VQ; idx += NTH) {
                const uint32_t ti = idx / VQ;
                const uint32_t c = idx % VQ;
                if (ti < tc) {
                    float4* dst = reinterpret_cast<float4*>(out + (static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + j_base) + c;
                    *dst = *reinterpret_cast<const float4*>(&so[ti][c * 4u]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) st4[l8 + 8u * m] = s[m];
}

// Generic GDN recurrence for synthetic/arbitrary head_k_dim <= 256 (exact same semantics).
__global__ void qwen4_gdn_recurrence_generic_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* __restrict__ batch_slots,
    size_t batch_state_stride,
    float* __restrict__ out,
    float* __restrict__ ssm_state_mid
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 4u + warp;
    if (hv >= h_v || j >= head_v_dim) return;
    if (head_k_dim > 256u) return;

    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(static_cast<float>(head_k_dim));
    const bool is_batched = (batch_slots != nullptr);
    const uint32_t t_start = is_batched ? blockIdx.z : 0u;
    const uint32_t t_end = is_batched ? (blockIdx.z + 1u) : n_tok;
    if (t_start >= n_tok) return;

    float* st_base = is_batched
        ? (ssm_state + static_cast<size_t>(batch_slots[blockIdx.z]) * batch_state_stride)
        : ssm_state;
    float* st_row = st_base + (static_cast<size_t>(hv) * head_v_dim + j) * head_k_dim;

    float s_reg[8];
    const uint32_t n_iters = (head_k_dim + 31u) >> 5;
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t i = it * 32u + lane;
        s_reg[it] = (i < head_k_dim) ? st_row[i] : 0.0f;
    }

    for (uint32_t t = t_start; t < t_end; ++t) {
        const float* k_ptr = k + (static_cast<size_t>(t) * h_k + hk) * head_k_dim;
        const float decay = expf(__ldg(&g[static_cast<size_t>(t) * h_v + hv]));
        const float b_val = __ldg(&beta[static_cast<size_t>(t) * h_v + hv]);
        const size_t v_off = (static_cast<size_t>(t) * h_v + hv) * head_v_dim + j;
        const float vj = __ldg(&v[v_off]);

        float kv_dot = 0.0f;
        for (uint32_t it = 0u; it < n_iters; ++it) {
            const uint32_t i = it * 32u + lane;
            s_reg[it] *= decay;
            if (i < head_k_dim) {
                kv_dot = fmaf(s_reg[it], __ldg(&k_ptr[i]), kv_dot);
            }
        }
        kv_dot = warp_reduce_sum(kv_dot);

        const float delta = (vj - kv_dot) * b_val;
        float q_dot = 0.0f;
        const float* q_ptr = (out != nullptr) ? (q + (static_cast<size_t>(t) * h_k + hk) * head_k_dim) : nullptr;
        for (uint32_t it = 0u; it < n_iters; ++it) {
            const uint32_t i = it * 32u + lane;
            if (i < head_k_dim) {
                s_reg[it] = fmaf(__ldg(&k_ptr[i]), delta, s_reg[it]);
                if (q_ptr != nullptr) {
                    q_dot = fmaf(s_reg[it], __ldg(&q_ptr[i]), q_dot);
                }
            }
        }
        if (out != nullptr) {
            q_dot = warp_reduce_sum(q_dot);
            if (lane == 0u) {
                out[v_off] = scale * q_dot;
            }
        }
        if (t == 0u && !is_batched && ssm_state_mid != nullptr) {
            float* st_mid_row = ssm_state_mid + (static_cast<size_t>(hv) * head_v_dim + j) * head_k_dim;
            for (uint32_t it = 0u; it < n_iters; ++it) {
                const uint32_t i = it * 32u + lane;
                if (i < head_k_dim) {
                    st_mid_row[i] = s_reg[it];
                }
            }
        }
    }

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t i = it * 32u + lane;
        if (i < head_k_dim) {
            st_row[i] = s_reg[it];
        }
    }
}

// Register-cached single-pass per-V-head RMSNorm(out, ssm_norm, eps) * sigmoid(z).
template <bool kPdl = true>
__global__ void qwen4_gdn_sigmoid_gated_rmsnorm_kernel(
    const float* __restrict__ out,      // [n_tok, h_v, head_v_dim]
    const float* __restrict__ z,        // [n_tok, z_stride] (offset z_offset)
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm, // [head_v_dim]
    uint32_t n_tok,
    uint32_t h_v,
    uint32_t head_v_dim,
    float eps,
    float* __restrict__ dst             // [n_tok, h_v, head_v_dim] (may alias out)
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ float smem_warp[8];
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= h_v || t >= n_tok) return;

    const size_t base = (static_cast<size_t>(t) * h_v + h) * head_v_dim;
    const float* o_ptr = out + base;
    const float* z_ptr = z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(h) * head_v_dim;
    float* d_ptr = dst + base;

    if (head_v_dim <= 256u) {
        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = threadIdx.x + blockDim.x;
        const float v0 = (i0 < head_v_dim) ? loopy_ld_act(&o_ptr[i0]) : 0.0f;
        const float v1 = (i1 < head_v_dim) ? loopy_ld_act(&o_ptr[i1]) : 0.0f;
        float sq = fmaf(v0, v0, v1 * v1);
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
        if (i0 < head_v_dim) {
            d_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
        }
        if (i1 < head_v_dim) {
            d_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        const float v = loopy_ld_act(&o_ptr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);

    for (uint32_t i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        const float v = loopy_ld_act(&o_ptr[i]) * inv * __ldg(&ssm_norm[i]);
        const float zg = qwen4_sigmoid(loopy_ld_act(&z_ptr[i]));
        d_ptr[i] = v * zg;
    }
}

// ---------------------------------------------------------------------------
// 4. Qwen Sparse Attention (QSA — 10 trunk layers + MTP blk.40, §4.6)
// ---------------------------------------------------------------------------

// De-interleaves q_full [n_tok, n_heads, 2*head_dim] -> q_out + gate_out,
// applies Q/K RMSNorm + partial IMRoPE (n_rot=64), writes FP16 KV cache (NO V-norm!).
__global__ void qwen4_qsa_qknorm_rope_kvwrite_kernel(
    const float* __restrict__ q_full,   // [n_tok, n_heads, 2 * head_dim] (or strided by qkv_stride)
    const float* __restrict__ k,        // [n_tok, n_kv, head_dim]
    const float* __restrict__ v,        // [n_tok, n_kv, head_dim]
    const float* __restrict__ q_norm,   // [head_dim]
    const float* __restrict__ k_norm,   // [head_dim]
    __half* __restrict__ kv_k,
    __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets,
    float* __restrict__ q_out,          // [n_tok, n_heads, head_dim]
    float* __restrict__ gate_out,       // [n_tok, n_heads, head_dim]
    uint32_t qkv_stride = 0u
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_head[512];
    __shared__ float smem_warp[8];

    const uint32_t h_all = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (tok >= n_tok || head_dim > 512u) return;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const size_t q_row_stride = (qkv_stride != 0u) ? static_cast<size_t>(qkv_stride) : static_cast<size_t>(n_heads) * (2u * head_dim);
    const size_t kv_row_stride = (qkv_stride != 0u) ? static_cast<size_t>(qkv_stride) : static_cast<size_t>(n_kv) * head_dim;

    const bool kv_only = (q_full == nullptr);
    if (!kv_only && h_all < n_heads) {
        const float* qg_src = q_full + static_cast<size_t>(tok) * q_row_stride + static_cast<size_t>(h_all) * (2u * head_dim);
        float* q_dst = q_out + (static_cast<size_t>(tok) * n_heads + h_all) * head_dim;
        float* g_dst = gate_out + (static_cast<size_t>(tok) * n_heads + h_all) * head_dim;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float qv = loopy_ld_act(&qg_src[i]);
            smem_head[i] = qv;
            sq = fmaf(qv, qv, sq);
            g_dst[i] = loopy_ld_act(&qg_src[head_dim + i]);
        }
        if (q_norm != nullptr) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv * __ldg(&q_norm[i]);
            }
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_head, pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            q_dst[i] = smem_head[i];
        }
    } else if (k != nullptr && v != nullptr) {
        const uint32_t kvh = kv_only ? h_all : (h_all - n_heads);
        if (kvh >= n_kv) return;

        const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
        const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
        const size_t kv_off = (static_cast<size_t>(pos) * n_kv + kvh) * head_dim;

        // 1. Write raw V directly as FP16 (Qwen4 has NO V-norm!).
        const float* vh = v + static_cast<size_t>(tok) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            kv_v[v_base + kv_off + i] = __float2half_rn(loopy_ld_act(&vh[i]));
        }

        // 2. K RMSNorm + partial IMRoPE -> FP16 kv_k.
        const float* kh = k + static_cast<size_t>(tok) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float kv = loopy_ld_act(&kh[i]);
            smem_head[i] = kv;
            sq = fmaf(kv, kv, sq);
        }
        if (k_norm != nullptr) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv * __ldg(&k_norm[i]);
            }
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_head, pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            kv_k[k_base + kv_off + i] = __float2half_rn(smem_head[i]);
        }
    }
}

__global__ void qwen4_qsa_sigmoid_gate_kernel(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    size_t count
) {
    LOOPY_PDL_ENTRY();
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < count) {
        float4* a4 = reinterpret_cast<float4*>(attn_out);
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        float4 av = loopy_ld_act(&a4[idx4]);
        const float4 gv = loopy_ld_act(&g4[idx4]);
        av.x *= qwen4_sigmoid(gv.x);
        av.y *= qwen4_sigmoid(gv.y);
        av.z *= qwen4_sigmoid(gv.z);
        av.w *= qwen4_sigmoid(gv.w);
        a4[idx4] = av;
    } else {
        for (size_t i = base; i < count; ++i) {
            attn_out[i] = loopy_ld_act(&attn_out[i]) * qwen4_sigmoid(loopy_ld_act(&gate[i]));
        }
    }
}

// Lightning Indexer Step A: cache raw pre-norm indexer K [n_tok, indexer_head_dim].
__global__ void qwen4_qsa_indexer_write_kraw_kernel(
    const float* __restrict__ k_raw_in,    // [n_tok, indexer_head_dim]
    float* __restrict__ k_raw_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kraw_slot_stride
) {
    LOOPY_PDL_ENTRY();
    const uint32_t tok = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tok || i >= head_dim) return;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const size_t base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kraw_slot_stride) : 0u;
    k_raw_cache[base + static_cast<size_t>(pos) * head_dim + i] = loopy_ld_act(&k_raw_in[static_cast<size_t>(tok) * head_dim + i]);
}

// Lightning Indexer Step B: for any token completing a kpool block ((pos+1) % kpool == 0),
// compute mean(k_raw[4b..4b+3]) -> RMSNorm(k_norm) -> IMRoPE(pos = 4b) -> k_pool_cache[b].
__global__ void qwen4_qsa_indexer_build_kpool_kernel(
    const float* __restrict__ k_raw_cache,
    const float* __restrict__ indexer_k_norm, // [head_dim]
    float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kraw_slot_stride,
    size_t kpool_slot_stride
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= n_tok || head_dim > 256u) return;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    if (((pos + 1u) % kpool) != 0u) return;

    const uint32_t b = pos / kpool;
    const uint32_t blk_start_pos = b * kpool;
    const size_t raw_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kraw_slot_stride) : 0u;
    const size_t pool_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kpool_slot_stride) : 0u;
    const float inv_kp = 1.0f / static_cast<float>(kpool);

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t m = 0u; m < kpool; ++m) {
            acc += loopy_ld_act(&k_raw_cache[raw_base + static_cast<size_t>(blk_start_pos + m) * head_dim + i]);
        }
        const float mean_v = acc * inv_kp;
        smem_k[i] = mean_v;
        sq = fmaf(mean_v, mean_v, sq);
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
    }
    __syncthreads();
    apply_qwen4_partial_imrope(smem_k, blk_start_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        k_pool_cache[pool_base + static_cast<size_t>(b) * head_dim + i] = smem_k[i];
    }
}

// Race-free fused Lightning Indexer Step A + Step B for single-token / batched decode (grid = n_tok)
// or single-stream short verify windows (grid = 1, sequential across tok = 0..n_tok-1).
__global__ void qwen4_qsa_indexer_update_pool_fused_kernel(
    const float* __restrict__ k_raw_in,       // [n_tok, indexer_head_dim]
    const float* __restrict__ indexer_k_norm, // [indexer_head_dim]
    float* __restrict__ k_raw_cache,
    float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kraw_slot_stride,
    size_t kpool_slot_stride
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];
    if (head_dim > 256u || kpool == 0u) return;

    const bool sequential = (gridDim.x == 1u && batch_slots == nullptr && n_tok > 1u);
    const uint32_t t_start = sequential ? 0u : blockIdx.x;
    const uint32_t t_end = sequential ? n_tok : (blockIdx.x + 1u);
    if (t_start >= n_tok) return;

    const float inv_kp = 1.0f / static_cast<float>(kpool);
    for (uint32_t tok = t_start; tok < t_end; ++tok) {
        const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
        const size_t raw_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kraw_slot_stride) : 0u;
        const size_t pool_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kpool_slot_stride) : 0u;
        const bool do_pool = (((pos + 1u) % kpool) == 0u);
        const uint32_t b = pos / kpool;
        const uint32_t blk_start_pos = b * kpool;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float cur_v = loopy_ld_act(&k_raw_in[static_cast<size_t>(tok) * head_dim + i]);
            k_raw_cache[raw_base + static_cast<size_t>(pos) * head_dim + i] = cur_v;
            if (do_pool) {
                float acc = 0.0f;
                for (uint32_t m = 0u; m + 1u < kpool; ++m) {
                    acc += loopy_ld_act(&k_raw_cache[raw_base + static_cast<size_t>(blk_start_pos + m) * head_dim + i]);
                }
                acc += cur_v;
                const float mean_v = acc * inv_kp;
                smem_k[i] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
        }
        if (do_pool) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
            }
            __syncthreads();
            apply_qwen4_partial_imrope(smem_k, blk_start_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                k_pool_cache[pool_base + static_cast<size_t>(b) * head_dim + i] = smem_k[i];
            }
        }
        if (sequential && tok + 1u < t_end) {
            __syncthreads();
        }
    }
}

// Fused BF16 indexer.k_proj GEMV/GEMM + k_raw_cache write + conditional mean pool + norm + IMRoPE.
// When no token completes a kpool block ((pos + 1) % kpool == 0), zero atomics or barriers run.
template <uint32_t TC, bool PF>
__global__ void __launch_bounds__(256) qwen4_qsa_indexer_kproj_update_pool_bf16_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_cols,
    const float* __restrict__ x,
    const float* __restrict__ indexer_k_norm,
    float* __restrict__ k_raw_cache,
    float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    unsigned int* __restrict__ done_counter
) {
    __shared__ float s_warp[8];
    __shared__ float s_red[8][TC];
    __shared__ float smem_k[256];
    __shared__ uint32_t s_base_pos;
    __shared__ bool s_last;

    const uint32_t r = blockIdx.x;
    const uint32_t cols8 = n_cols >> 3;
    const uint32_t c4 = n_cols >> 2;
    const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols);
    uint4 pw[2];
    if constexpr (PF) {
        if (r < head_dim) {
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t j = threadIdx.x + i * blockDim.x;
                if (j < cols8) pw[i] = __ldg(&w8[j]);
            }
        }
    }
    LOOPY_PDL_ENTRY();
    if (r >= head_dim || head_dim > 256u || kpool == 0u) return;

    const uint32_t tc = (TC == 1u) ? 1u : min(TC, n_tok);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float k_val[TC];
    if constexpr (TC == 1u) {
        float acc = 0.0f;
        uint32_t j0 = threadIdx.x;
        if constexpr (PF) {
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t j = threadIdx.x + i * blockDim.x;
                if (j < cols8) {
                    acc += qwen4_dot_bf16x8_f4(pw[i], loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
                }
            }
            j0 = threadIdx.x + 2u * blockDim.x;
        }
        for (uint32_t j = j0; j < cols8; j += blockDim.x) {
            acc += qwen4_dot_bf16x8_f4(__ldg(&w8[j]), loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
        }
        k_val[0] = block_reduce_sum(acc, s_warp);
    } else {
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
        uint32_t j0 = threadIdx.x;
        if constexpr (PF) {
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t j = threadIdx.x + i * blockDim.x;
                if (j < cols8) {
#pragma unroll
                    for (uint32_t t = 0; t < TC; ++t) {
                        if (t < tc) {
                            acc[t] += qwen4_dot_bf16x8_f4(
                                pw[i],
                                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u]),
                                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u + 1u]));
                        }
                    }
                }
            }
            j0 = threadIdx.x + 2u * blockDim.x;
        }
        for (uint32_t j = j0; j < cols8; j += blockDim.x) {
            const uint4 wv = __ldg(&w8[j]);
#pragma unroll
            for (uint32_t t = 0; t < TC; ++t) {
                if (t < tc) {
                    acc[t] += qwen4_dot_bf16x8_f4(
                        wv,
                        loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u]),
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
                k_val[t] = warp_reduce_sum(total);
            }
        }
    }

    if (threadIdx.x == 0u) {
        const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, nullptr);
        s_base_pos = base_pos;
        bool need_pool = false;
        for (uint32_t t = 0; t < tc; ++t) {
            const uint32_t pos = base_pos + t;
            k_raw_cache[static_cast<size_t>(pos) * head_dim + r] = k_val[t];
            need_pool |= (((pos + 1u) % kpool) == 0u);
        }
        if (need_pool) {
            __threadfence();
            const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
            s_last = (prev == gridDim.x - 1u);
        } else {
            s_last = false;
        }
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t base_pos = s_base_pos;
    const float inv_kp = 1.0f / static_cast<float>(kpool);
    for (uint32_t tok = 0u; tok < tc; ++tok) {
        const uint32_t pos = base_pos + tok;
        if (((pos + 1u) % kpool) != 0u) continue;
        const uint32_t b = pos / kpool;
        const uint32_t blk_start_pos = b * kpool;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t m = 0u; m < kpool; ++m) {
                acc += __ldcg(&k_raw_cache[static_cast<size_t>(blk_start_pos + m) * head_dim + i]);
            }
            const float mean_v = acc * inv_kp;
            smem_k[i] = mean_v;
            sq = fmaf(mean_v, mean_v, sq);
        }
        sq = block_reduce_sum(sq, s_warp);
        const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_k, blk_start_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            k_pool_cache[static_cast<size_t>(b) * head_dim + i] = smem_k[i];
        }
        if (tok + 1u < tc) __syncthreads();
    }
}

// Lightning Indexer Kernel 1: compute block scores `score[b] = (1/sqrt(head_dim)) * sum_h max(0, dot(q_idx_h, k_pool[b]))`.
__global__ void qwen4_qsa_indexer_score_blocks_kernel(
    const float* __restrict__ q_idx_in,       // [n_tok, indexer_n_heads, indexer_head_dim]
    const float* __restrict__ indexer_q_norm, // [indexer_head_dim]
    const float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kpool_slot_stride,
    uint32_t max_blocks,
    float* __restrict__ block_scores          // [n_tok, max_blocks]
) {
    LOOPY_PDL_ENTRY();
    // Supports indexer_n_heads <= 8, indexer_head_dim <= 256 (max 8 KB SMEM).
    alignas(16) __shared__ float smem_q[8][256];
    __shared__ float smem_warp[8];

    const uint32_t tok = blockIdx.y;
    if (tok >= n_tok || indexer_n_heads > 8u || indexer_head_dim > 256u) return;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    if (n_complete <= n_top_pool) return;

    // 1. Cooperative RMSNorm + IMRoPE of all indexer_n_heads Q heads into SMEM.
    const float* q_tok = q_idx_in + static_cast<size_t>(tok) * indexer_n_heads * indexer_head_dim;
    for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
        const float* qh = q_tok + static_cast<size_t>(h) * indexer_head_dim;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < indexer_head_dim; i += blockDim.x) {
            const float v = loopy_ld_act(&qh[i]);
            smem_q[h][i] = v;
            sq = fmaf(v, v, sq);
        }
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(indexer_head_dim)) + eps);
        for (uint32_t i = threadIdx.x; i < indexer_head_dim; i += blockDim.x) {
            smem_q[h][i] = smem_q[h][i] * inv * __ldg(&indexer_q_norm[i]);
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_q[h], pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
    }

    // 2. Score complete blocks across warps.
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t global_warp = blockIdx.x * n_warps + warp;
    const uint32_t total_warps = gridDim.x * n_warps;
    const size_t pool_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kpool_slot_stride) : 0u;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(indexer_head_dim));
    float* dst_scores = block_scores + static_cast<size_t>(tok) * max_blocks;
    const uint32_t eff_complete = (n_complete < max_blocks) ? n_complete : max_blocks;

    if (indexer_head_dim == 128u) {
        for (uint32_t b = global_warp; b < eff_complete; b += total_warps) {
            const float4* kp4 = reinterpret_cast<const float4*>(
                k_pool_cache + pool_base + static_cast<size_t>(b) * 128u
            );
            const float4 kv = loopy_ld_act(&kp4[lane]);
            float total = 0.0f;
            for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(smem_q[h])[lane];
                float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                dot = warp_reduce_sum(dot);
                total += fmaxf(0.0f, dot);
            }
            if (lane == 0u) {
                dst_scores[b] = total * inv_sqrt_d;
            }
        }
    } else {
        for (uint32_t b = global_warp; b < eff_complete; b += total_warps) {
            const float* kp = k_pool_cache + pool_base + static_cast<size_t>(b) * indexer_head_dim;
            float total = 0.0f;
            for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
                float dot = 0.0f;
                for (uint32_t i = lane; i < indexer_head_dim; i += 32u) {
                    dot = fmaf(smem_q[h][i], loopy_ld_act(&kp[i]), dot);
                }
                dot = warp_reduce_sum(dot);
                total += fmaxf(0.0f, dot);
            }
            if (lane == 0u) {
                dst_scores[b] = total * inv_sqrt_d;
            }
        }
    }
}

// Lightning Indexer Kernel 2: exact, deterministic 8-bit radix top-K over non-negative block scores.
// Caches up to 4096 block keys (16K context) in SMEM -> 1 global read, 4 passes, parallel 256-bin scan!
// Lower block index wins ties; writes selected block indices in ascending order for DRAM locality.
__global__ void qwen4_qsa_indexer_select_topk_kernel(
    const float* __restrict__ block_scores,   // [n_tok, max_blocks]
    uint32_t n_tok,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t max_blocks,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    int32_t* __restrict__ top_blocks          // [n_tok, n_top_pool]
) {
    LOOPY_PDL_ENTRY();
    constexpr uint32_t kSmemKeysCap = 4096u;
    __shared__ uint32_t smem_keys[kSmemKeysCap];
    __shared__ uint32_t smem_hist[256];
    __shared__ uint32_t smem_warp_sum[8];
    __shared__ uint32_t smem_warp_off[8];
    __shared__ uint32_t smem_prefix;
    __shared__ uint32_t smem_rem;
    __shared__ uint32_t smem_gt_total;
    __shared__ uint32_t smem_w_eq[8];
    __shared__ uint32_t smem_w_take[8];
    __shared__ uint32_t smem_off_eq[8];
    __shared__ uint32_t smem_off_take[8];
    __shared__ uint32_t smem_eq_seen;
    __shared__ uint32_t smem_out_seen;

    const uint32_t tok = blockIdx.x;
    if (tok >= n_tok) return;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t raw_complete = (pos + 1u) / kpool;
    const uint32_t n_complete = (raw_complete < max_blocks) ? raw_complete : max_blocks;
    if (n_complete <= n_top_pool) return;

    const float* scores = block_scores + static_cast<size_t>(tok) * max_blocks;
    int32_t* dst = top_blocks + static_cast<size_t>(tok) * n_top_pool;
    const bool use_smem = (n_complete <= kSmemKeysCap);

    if (use_smem) {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            const float s = loopy_ld_act(&scores[b]);
            smem_keys[b] = (s > 0.0f) ? __float_as_uint(s) : 0u;
        }
    }
    if (threadIdx.x == 0u) {
        smem_prefix = 0u;
        smem_rem = n_top_pool;
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    // 4 passes of 8-bit radix selection with parallel 256-thread suffix scan!
    for (int shift = 24; shift >= 0; shift -= 8) {
        smem_hist[threadIdx.x] = 0u;
        __syncthreads();

        // Read both before any thread of this pass can update them (the update below is
        // separated from these reads by barriers, so no warp sees a half-updated state).
        const uint32_t pref = smem_prefix;
        const uint32_t rem = smem_rem;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        if (use_smem) {
            for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
                const uint32_t key = smem_keys[b];
                if ((key & mask) == pref) {
                    atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        } else {
            for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
                const float s = loopy_ld_act(&scores[b]);
                const uint32_t key = (s > 0.0f) ? __float_as_uint(s) : 0u;
                if ((key & mask) == pref) {
                    atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        // Parallel descending suffix scan: tid=0 owns d=255, ..., tid=255 owns d=0.
        const uint32_t d = 255u - threadIdx.x;
        const uint32_t val = smem_hist[d];
        uint32_t w_inc = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= static_cast<uint32_t>(off)) w_inc += other;
        }
        if (lane == 31u) smem_warp_sum[warp] = w_inc;
        __syncthreads();

        if (threadIdx.x == 0u) {
            uint32_t run = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                smem_warp_off[w] = run;
                run += smem_warp_sum[w];
            }
        }
        __syncthreads();

        const uint32_t inc = smem_warp_off[warp] + w_inc;
        const uint32_t exc = inc - val;
        if (exc < rem && inc >= rem) {
            smem_prefix = pref | (d << shift);
            smem_rem = rem - exc;
        }
        __syncthreads();
    }

    // Count strictly greater keys so we know exact eq_need = n_top_pool - gt_total.
    const uint32_t thresh = smem_prefix;
    if (threadIdx.x == 0u) {
        smem_gt_total = 0u;
        smem_eq_seen = 0u;
        smem_out_seen = 0u;
    }
    __syncthreads();

    uint32_t local_gt = 0u;
    if (use_smem) {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            if (smem_keys[b] > thresh) local_gt += 1u;
        }
    } else {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            const float s = loopy_ld_act(&scores[b]);
            const uint32_t key = (s > 0.0f) ? __float_as_uint(s) : 0u;
            if (key > thresh) local_gt += 1u;
        }
    }
    if (local_gt > 0u) atomicAdd(&smem_gt_total, local_gt);
    __syncthreads();

    const uint32_t eq_need = n_top_pool - smem_gt_total;

    // Deterministic ascending-order collection (lower block id wins ties).
    for (uint32_t b_base = 0u; b_base < n_complete; b_base += 256u) {
        const uint32_t b = b_base + threadIdx.x;
        bool is_gt = false;
        bool is_eq = false;
        if (b < n_complete) {
            const uint32_t key = use_smem
                ? smem_keys[b]
                : ((loopy_ld_act(&scores[b]) > 0.0f) ? __float_as_uint(loopy_ld_act(&scores[b])) : 0u);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0u) smem_w_eq[warp] = __popc(m_eq);
        __syncthreads();
        if (threadIdx.x == 0u) {
            uint32_t run = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                smem_off_eq[w] = run;
                run += smem_w_eq[w];
            }
        }
        __syncthreads();

        const uint32_t my_eq_rank = smem_eq_seen + smem_off_eq[warp] + __popc(m_eq & lane_mask);
        const bool take = is_gt || (is_eq && my_eq_rank < eq_need);

        const uint32_t m_take = __ballot_sync(0xFFFFFFFFu, take);
        if (lane == 0u) smem_w_take[warp] = __popc(m_take);
        __syncthreads();
        if (threadIdx.x == 0u) {
            uint32_t run = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                smem_off_take[w] = run;
                run += smem_w_take[w];
            }
        }
        __syncthreads();

        if (take) {
            const uint32_t out_idx = smem_out_seen + smem_off_take[warp] + __popc(m_take & lane_mask);
            if (out_idx < n_top_pool) {
                dst[out_idx] = static_cast<int32_t>(b);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            smem_eq_seen += smem_off_eq[7] + smem_w_eq[7];
            smem_out_seen += smem_off_take[7] + smem_w_take[7];
        }
        __syncthreads();
    }
}

// Static BSS workspace (2 MB) for GQA-grouped Split-K sparse QSA attention (100% CUDA-Graph-safe).
// Supports n_tok == 1 with 32 splits (64 CTAs) and n_tok = 2..8 with 16 splits (64..256 CTAs) for n_heads <= 16, hd == 256.
// Every window size uses 32 splits, the same as 1-token decode, so verify windows reproduce
// decode's attention output bit for bit.
constexpr uint32_t kQsaSparseGqaMaxTok = 16u;
constexpr uint32_t kQsaSparseGqaMaxHeads = 16u;
constexpr uint32_t kQsaSparseGqaSplits = 32u;
constexpr uint32_t kQsaSparseGqaCapSlots = kQsaSparseGqaMaxTok * kQsaSparseGqaMaxHeads * kQsaSparseGqaSplits;

__device__ float g_qsa_sparse_o[kQsaSparseGqaCapSlots * 256u];
__device__ float g_qsa_sparse_ml[kQsaSparseGqaCapSlots * 2u];

// GQA 8:1 Split-K sparse attention (head_dim == 256, 8 Q heads share SMEM K/V tiles -> 8x less HBM/L2 traffic!).
// Grid: dim3(n_kv, n_splits, n_tok), blockDim = 256 (warp w owns Q head kv_h * 8 + w).
__global__ void qwen4_qsa_sparse_attn_gqa8_splitk_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    const int32_t* __restrict__ top_blocks,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t n_splits,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets
) {
    LOOPY_PDL_ENTRY();
    __shared__ uint4 smem_k[8][32];
    __shared__ uint4 smem_v[8][32];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t tok = blockIdx.z;
    if (kv_h >= n_kv || split >= n_splits || tok >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = kv_h * 8u + warp;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t n_tail = L % kpool;
    const uint32_t tail_start = n_complete * kpool;
    const bool use_sparse = (n_complete > n_top_pool);
    const uint32_t n_top_toks = n_top_pool * kpool;
    const uint32_t n_sel = use_sparse ? (n_top_toks + n_tail) : L;

    const uint32_t chunk = (n_sel + n_splits - 1u) / n_splits;
    const uint32_t idx_lo = split * chunk;
    const uint32_t idx_hi = min(n_sel, idx_lo + chunk);

    const size_t ml_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 2u;
    const size_t po_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 256u;

    if (idx_lo >= idx_hi) {
        if (lane == 0u) {
            g_qsa_sparse_ml[ml_off] = -INFINITY;
            g_qsa_sparse_ml[ml_off + 1u] = 0.0f;
        }
        return;
    }

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
    const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(tok) * n_heads + h) * 256u);
    const int32_t* tb_tok = top_blocks + static_cast<size_t>(tok) * n_top_pool;

    const float4 qa = loopy_ld_act(&q4[lane * 2u]);
    const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
    float q_reg[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t idx_base = idx_lo; idx_base < idx_hi; idx_base += 8u) {
        const uint32_t tile_len = min(8u, idx_hi - idx_base);
        if (warp < tile_len) {
            const uint32_t idx = idx_base + warp;
            uint32_t kv_pos;
            if (!use_sparse) {
                kv_pos = idx;
            } else if (idx < n_top_toks) {
                const uint32_t blk_id = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool]));
                kv_pos = blk_id * kpool + (idx % kpool);
            } else {
                kv_pos = tail_start + (idx - n_top_toks);
            }
            const size_t kv_off = (static_cast<size_t>(kv_pos) * n_kv + kv_h) * 256u;
            smem_k[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_k + k_base + kv_off)[lane]);
            smem_v[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_v + v_base + kv_off)[lane]);
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_len; ++ti) {
            const uint4 ku4 = smem_k[ti][lane];
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = smem_v[ti][lane];
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        }
        __syncthreads();
    }

    if (lane == 0u) {
        g_qsa_sparse_ml[ml_off] = m_val;
        g_qsa_sparse_ml[ml_off + 1u] = l_val;
    }
    float4* po4 = reinterpret_cast<float4*>(g_qsa_sparse_o + po_off);
    po4[lane * 2u]      = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
    po4[lane * 2u + 1u] = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
}

__global__ void qwen4_qsa_sparse_attn_gqa8_reduce_kernel(
    uint32_t n_heads,
    uint32_t n_splits,
    float* __restrict__ attn_out,
    const float* __restrict__ gate = nullptr
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_scale[32];
    __shared__ float smem_ls[32];
    __shared__ float smem_inv_l;

    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= n_heads) return;

    const size_t ml_base = (static_cast<size_t>(tok) * n_heads + h) * n_splits * 2u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (n_splits <= 32u) {
        if (warp == 0u) {
            const bool active_s = (lane < n_splits);
            const float ls = active_s ? loopy_ld_act(&g_qsa_sparse_ml[ml_base + lane * 2u + 1u]) : 0.0f;
            const float ms = (active_s && ls > 0.0f) ? loopy_ld_act(&g_qsa_sparse_ml[ml_base + lane * 2u]) : -INFINITY;
            const float m_max = warp_reduce_max(ms);
            if (active_s) {
                smem_ls[lane] = ls;
                smem_scale[lane] = (ls > 0.0f) ? expf(ms - m_max) : 0.0f;
            }
            if (lane == 0u) {
                float l_tot = 0.0f;
                for (uint32_t s = 0u; s < n_splits; ++s) {
                    const float l_s = smem_ls[s];
                    if (l_s > 0.0f) {
                        l_tot += l_s * smem_scale[s];
                    }
                }
                smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            }
        }
    } else if (threadIdx.x == 0u) {
        float m_max = -INFINITY;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            if (loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u + 1u]) > 0.0f) {
                m_max = fmaxf(m_max, loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u]));
            }
        }
        float l_tot = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float ls = loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u + 1u]);
            if (ls > 0.0f) {
                const float w = expf(loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u]) - m_max);
                smem_scale[s] = w;
                l_tot += ls * w;
            } else {
                smem_scale[s] = 0.0f;
            }
        }
        smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    const float inv_l = smem_inv_l;
    const size_t po_base = (static_cast<size_t>(tok) * n_heads + h) * n_splits * 256u;
    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * 256u;
    float* dst = attn_out + head_off;

    for (uint32_t d_i = threadIdx.x; d_i < 256u; d_i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float sc = smem_scale[s];
            if (sc > 0.0f) {
                acc = fmaf(sc, loopy_ld_act(&g_qsa_sparse_o[po_base + static_cast<size_t>(s) * 256u + d_i]), acc);
            }
        }
        float val = acc * inv_l;
        if (gate != nullptr) {
            val *= qwen4_sigmoid(loopy_ld_act(&gate[head_off + d_i]));
        }
        dst[d_i] = val;
    }
}

// GQA 8:1 single-pass sparse attention for long prefill (n_tok > 8, head_dim == 256):
// 8 Q heads share SMEM K/V tiles -> 8x less K/V bandwidth across all 3029 tokens!
__global__ void qwen4_qsa_sparse_attn_gqa8_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    const int32_t* __restrict__ top_blocks,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t kpool,
    uint32_t n_top_pool,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets,
    float* __restrict__ attn_out,
    const float* __restrict__ gate = nullptr
) {
    LOOPY_PDL_ENTRY();
    __shared__ uint4 smem_k[8][32];
    __shared__ uint4 smem_v[8][32];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (kv_h >= n_kv || tok >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = kv_h * 8u + warp;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t n_tail = L % kpool;
    const uint32_t tail_start = n_complete * kpool;
    const bool use_sparse = (n_complete > n_top_pool);
    const uint32_t n_top_toks = n_top_pool * kpool;
    const uint32_t n_sel = use_sparse ? (n_top_toks + n_tail) : L;

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * 256u;
    const float4* q4 = reinterpret_cast<const float4*>(q + head_off);
    const int32_t* tb_tok = top_blocks + static_cast<size_t>(tok) * n_top_pool;

    const float4 qa = loopy_ld_act(&q4[lane * 2u]);
    const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
    float q_reg[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t idx_base = 0u; idx_base < n_sel; idx_base += 8u) {
        const uint32_t tile_len = min(8u, n_sel - idx_base);
        if (warp < tile_len) {
            const uint32_t idx = idx_base + warp;
            uint32_t kv_pos;
            if (!use_sparse) {
                kv_pos = idx;
            } else if (idx < n_top_toks) {
                const uint32_t blk_id = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool]));
                kv_pos = blk_id * kpool + (idx % kpool);
            } else {
                kv_pos = tail_start + (idx - n_top_toks);
            }
            const size_t kv_off = (static_cast<size_t>(kv_pos) * n_kv + kv_h) * 256u;
            smem_k[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_k + k_base + kv_off)[lane]);
            smem_v[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_v + v_base + kv_off)[lane]);
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_len; ++ti) {
            const uint4 ku4 = smem_k[ti][lane];
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = smem_v[ti][lane];
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        }
        __syncthreads();
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float4* dst4 = reinterpret_cast<float4*>(attn_out + head_off);
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f, g3 = 1.0f;
    float g4 = 1.0f, g5 = 1.0f, g6 = 1.0f, g7 = 1.0f;
    if (gate != nullptr) {
        const float4* gate4 = reinterpret_cast<const float4*>(gate + head_off);
        const float4 ga = loopy_ld_act(&gate4[lane * 2u]);
        const float4 gb = loopy_ld_act(&gate4[lane * 2u + 1u]);
        g0 = qwen4_sigmoid(ga.x); g1 = qwen4_sigmoid(ga.y); g2 = qwen4_sigmoid(ga.z); g3 = qwen4_sigmoid(ga.w);
        g4 = qwen4_sigmoid(gb.x); g5 = qwen4_sigmoid(gb.y); g6 = qwen4_sigmoid(gb.z); g7 = qwen4_sigmoid(gb.w);
    }
    dst4[lane * 2u]      = make_float4(o_reg[0] * inv_l * g0, o_reg[1] * inv_l * g1, o_reg[2] * inv_l * g2, o_reg[3] * inv_l * g3);
    dst4[lane * 2u + 1u] = make_float4(o_reg[4] * inv_l * g4, o_reg[5] * inv_l * g5, o_reg[6] * inv_l * g6, o_reg[7] * inv_l * g7);
}

// Generic fallback sparse GQA FlashAttention (synthetic / non-GQA-8:1 / non-256 head_dim).
__global__ void qwen4_qsa_sparse_attn_kernel(
    const float* __restrict__ q,          // [n_tok, n_heads, head_dim]
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    const int32_t* __restrict__ top_blocks, // [n_tok, n_top_pool]
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets,
    float* __restrict__ attn_out,         // [n_tok, n_heads, head_dim]
    const float* __restrict__ gate = nullptr
) {
    LOOPY_PDL_ENTRY();
    // 8 warps/CTA = 256 threads; supports head_dim <= 256 (8 floats/lane -> 8*32=256).
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];

    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= n_heads || tok >= n_tok || head_dim > 256u) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_h = h / (n_heads / n_kv);
    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t n_tail = L % kpool;
    const uint32_t tail_start = n_complete * kpool;
    const bool use_sparse = (n_complete > n_top_pool);
    const uint32_t n_top_toks = n_top_pool * kpool;
    const uint32_t n_sel = use_sparse ? (n_top_toks + n_tail) : L;

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * head_dim;
    const float* qh = q + head_off;
    const int32_t* tb_tok = top_blocks + static_cast<size_t>(tok) * n_top_pool;

    // Load Q into registers (for head_dim==256: 8 contiguous elems/lane matching uint4 K/V loads!).
    float q_reg[8];
    float o_reg[8];
    const bool vec8 = (head_dim == 256u);
    const uint32_t n_it = (head_dim + 31u) >> 5;
    if (vec8) {
        const float4* q4 = reinterpret_cast<const float4*>(qh);
        const float4 qa = loopy_ld_act(&q4[lane * 2u]);
        const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
        q_reg[0] = qa.x; q_reg[1] = qa.y; q_reg[2] = qa.z; q_reg[3] = qa.w;
        q_reg[4] = qb.x; q_reg[5] = qb.y; q_reg[6] = qb.z; q_reg[7] = qb.w;
        for (uint32_t it = 0u; it < 8u; ++it) o_reg[it] = 0.0f;
    } else {
        for (uint32_t it = 0u; it < n_it; ++it) {
            const uint32_t d_i = it * 32u + lane;
            q_reg[it] = (d_i < head_dim) ? loopy_ld_act(&qh[d_i]) : 0.0f;
            o_reg[it] = 0.0f;
        }
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t idx = warp; idx < n_sel; idx += 8u) {
        uint32_t kv_pos;
        if (!use_sparse) {
            kv_pos = idx;
        } else if (idx < n_top_toks) {
            const uint32_t blk_id = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool]));
            kv_pos = blk_id * kpool + (idx % kpool);
        } else {
            kv_pos = tail_start + (idx - n_top_toks);
        }

        const size_t kv_off = (static_cast<size_t>(kv_pos) * n_kv + kv_h) * head_dim;
        const __half* kp = kv_k + k_base + kv_off;
        const __half* vp = kv_v + v_base + kv_off;

        if (vec8) {
            const uint4 ku4 = loopy_ld_act(&reinterpret_cast<const uint4*>(kp)[lane]);
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = loopy_ld_act(&reinterpret_cast<const uint4*>(vp)[lane]);
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        } else {
            float dot = 0.0f;
            for (uint32_t it = 0u; it < n_it; ++it) {
                const uint32_t d_i = it * 32u + lane;
                if (d_i < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(loopy_ld_act(&kp[d_i])), dot);
                }
            }
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            for (uint32_t it = 0u; it < n_it; ++it) {
                const uint32_t d_i = it * 32u + lane;
                if (d_i < head_dim) {
                    o_reg[it] = fmaf(beta, __half2float(loopy_ld_act(&vp[d_i])), o_reg[it] * alpha);
                }
            }
        }
    }

    if (lane == 0u) {
        smem_m[warp] = m_val;
        smem_l[warp] = l_val;
    }
    if (vec8) {
        const uint32_t base_d = lane * 8u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            smem_o[warp][base_d + k] = o_reg[k];
        }
    } else {
        for (uint32_t it = 0u; it < n_it; ++it) {
            const uint32_t d_i = it * 32u + lane;
            if (d_i < head_dim) {
                smem_o[warp][d_i] = o_reg[it];
            }
        }
    }
    __syncthreads();

    // Exact cross-warp combine into attn_out.
    float* dst = attn_out + head_off;
    for (uint32_t d_i = threadIdx.x; d_i < head_dim; d_i += blockDim.x) {
        float g_m = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem_l[w] > 0.0f) g_m = fmaxf(g_m, smem_m[w]);
        }
        float g_l = 0.0f;
        float g_o = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem_l[w] > 0.0f) {
                const float scale = expf(smem_m[w] - g_m);
                g_l += smem_l[w] * scale;
                g_o = fmaf(smem_o[w][d_i], scale, g_o);
            }
        }
        float val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        if (gate != nullptr) {
            val *= qwen4_sigmoid(loopy_ld_act(&gate[head_off + d_i]));
        }
        dst[d_i] = val;
    }
}

// ---------------------------------------------------------------------------
// 5. Qwen4 MoE Router & Built-in MTP Prep (§4.7, §4.9)
// ---------------------------------------------------------------------------

// Exact F32 softmax -> top-K (lower-id tie-break) -> renorm by max(sum, 2^-14).
__global__ void qwen4_router_softmax_topk_kernel(
    const float* __restrict__ logits,     // [n_tok, n_experts]
    uint32_t n_tok,
    uint32_t n_experts,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,   // [n_tok, top_k]
    float* __restrict__ topk_weights      // [n_tok, top_k]
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_p[1024];
    __shared__ float smem_warp[8];
    __shared__ float smem_best_v[8];
    __shared__ uint32_t smem_best_i[8];
    __shared__ float smem_sel_w[32];

    const uint32_t t = blockIdx.x;
    if (t >= n_tok || n_experts > 1024u || top_k > 32u) return;

    const float* row = logits + static_cast<size_t>(t) * n_experts;

    // 1. Softmax over n_experts.
    float max_v = -INFINITY;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        max_v = fmaxf(max_v, loopy_ld_act(&row[e]));
    }
    max_v = block_reduce_max(max_v, smem_warp);

    float sum_e = 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        const float ev = expf(loopy_ld_act(&row[e]) - max_v);
        smem_p[e] = ev;
        sum_e += ev;
    }
    sum_e = block_reduce_sum(sum_e, smem_warp);
    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        smem_p[e] *= inv_sum;
    }
    __syncthreads();

    // 2. Top-K selection with exact lower-id tie-break.
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    int32_t* dst_e = topk_experts + static_cast<size_t>(t) * top_k;
    float* dst_w = topk_weights + static_cast<size_t>(t) * top_k;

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
            smem_best_v[warp] = bv;
            smem_best_i[warp] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float gv = -INFINITY;
            uint32_t gi = 0xFFFFFFFFu;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float v = smem_best_v[w];
                const uint32_t idx = smem_best_i[w];
                if (v > gv || (v == gv && idx < gi)) {
                    gv = v;
                    gi = idx;
                }
            }
            dst_e[k] = static_cast<int32_t>(gi);
            smem_sel_w[k] = gv;
            smem_p[gi] = -INFINITY;
        }
        __syncthreads();
    }

    // 3. Renormalize by max(sum, 2^-14).
    if (threadIdx.x == 0u) {
        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w[k];
        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
        const float inv_d = 1.0f / denom;
        for (uint32_t k = 0u; k < top_k; ++k) {
            dst_w[k] = smem_sel_w[k] * inv_d;
        }
    }
}

// Built-in MTP prep (§4.9): RMSNorm(embd, enorm) + GroupedRMSNorm(h_nextn, hnorm) -> [e_norm ; h_norm_s].
__global__ void qwen4_mtp_eh_concat_kernel(
    const float* __restrict__ embd,      // [n_tok, d]
    const float* __restrict__ h_nextn,   // [n_tok, hc, d]
    const float* __restrict__ enorm_w,   // [d]
    const float* __restrict__ hnorm_w,   // [hc, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ out_concat       // [n_tok * hc, 2 * d]
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= n_tok) return;

    const float* e_ptr = embd + static_cast<size_t>(t) * d;
    const float* h_ptr = h_nextn + (static_cast<size_t>(t) * hc + s) * d;
    const float* hw_ptr = hnorm_w + static_cast<size_t>(s) * d;
    float* dst = out_concat + (static_cast<size_t>(t) * hc + s) * (2u * d);

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float ev = loopy_ld_act(&e_ptr[i]);
        const float hv = loopy_ld_act(&h_ptr[i]);
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    sq_e = block_reduce_sum(sq_e, smem_warp);
    sq_h = block_reduce_sum(sq_h, smem_warp);
    const float inv_e = rsqrtf((sq_e / static_cast<float>(d)) + eps);
    const float inv_h = rsqrtf((sq_h / static_cast<float>(d)) + eps);

    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        dst[i]     = loopy_ld_act(&e_ptr[i]) * inv_e * loopy_ld_act(&enorm_w[i]);
        dst[d + i] = loopy_ld_act(&h_ptr[i]) * inv_h * loopy_ld_act(&hw_ptr[i]);
    }
}

// ---------------------------------------------------------------------------
// Extern C launchers
// ---------------------------------------------------------------------------

extern "C" {

void launch_qwen4_hc_init(
    cudaStream_t stream,
    const float* embd,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* res_hc
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    const uint32_t n_units = ((d & 3u) == 0u) ? (d >> 2) : d;
    dim3 grid((n_units + 255u) / 256u, n_tok);
    loopy_launch_pdl(qwen4_hc_init_kernel, grid, 256, 0, stream, embd, n_tok, hc, d, res_hc);
}

void launch_qwen4_grouped_rmsnorm(
    cudaStream_t stream,
    const float* x,
    const float* w,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    dim3 grid(hc, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_grouped_rmsnorm_kernel<true>,
        qwen4_grouped_rmsnorm_kernel<false>, grid, 256, 0, stream, x, w, n_tok, hc, d, eps, out);
}

void launch_qwen4_hc_silu_scale_split(
    cudaStream_t stream,
    const float* lo_inject,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t hc_lr,
    float* lo_out,
    float* inject_out
) {
    if (n_tok == 0u || hc == 0u) return;
    const uint32_t in_stride = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    if (in_stride == 0u) return;
    dim3 grid((in_stride + 255u) / 256u, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_hc_silu_scale_split_kernel<true>,
        qwen4_hc_silu_scale_split_kernel<false>, grid, 256, 0, stream,
        lo_inject, n_tok, hc, hc_lr, lo_out, inject_out
    );
}

void launch_qwen4_hc_gate_collapse(
    cudaStream_t stream,
    const float* xn,
    const float* gate,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* cur_out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    const uint32_t n_units = ((d & 3u) == 0u) ? (d >> 2) : d;
    dim3 grid((n_units + 255u) / 256u, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_hc_gate_collapse_kernel<true>,
        qwen4_hc_gate_collapse_kernel<false>, grid, 256, 0, stream, xn, gate, n_tok, hc, d, cur_out);
}

void launch_qwen4_hc_post_combine(
    cudaStream_t stream,
    float* res_hc,
    const float* block_out,
    const float* inject,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    const uint32_t n_units = ((d & 3u) == 0u) ? (d >> 2) : d;
    dim3 grid((n_units + 255u) / 256u, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_hc_post_combine_kernel<true>,
        qwen4_hc_post_combine_kernel<false>, grid, 256, 0, stream, res_hc, block_out, inject, n_tok, hc, d);
}

void launch_qwen4_hc_post_combine_rmsnorm(
    cudaStream_t stream,
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* w,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    if ((d & 3u) != 0u || (d >> 2) > 4u * 256u || loopy_prefill_split_postnorm(n_tok)) {
        launch_qwen4_hc_post_combine(stream, res_hc, block_out, inject, n_tok, hc, d);
        launch_qwen4_grouped_rmsnorm(stream, res_hc, w, n_tok, hc, d, eps, out);
        return;
    }
    dim3 grid(hc, n_tok);
    loopy_launch_pdl(qwen4_hc_post_combine_rmsnorm_kernel, grid, 256, 0, stream,
        res_hc, block_out, inject, w, n_tok, hc, d, eps, out);
}

void launch_qwen4_ple_gate_norm(
    cudaStream_t stream,
    const float* key_raw,
    const float* value,
    const float* res_hc,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* gated_out,
    float* normed_out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    dim3 grid(hc, n_tok);
    loopy_launch_pdl(qwen4_ple_gate_norm_kernel, grid, 256, 0, stream,
        key_raw, value, res_hc, norm_key, norm_query, norm_conv,
        n_tok, hc, d, eps, gated_out, normed_out
    );
}

void launch_qwen4_ple_dilated_conv1d_add_pp(
    cudaStream_t stream,
    const float* normed,
    const float* gated,
    const __half* conv_w_f16,
    float* ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* res_hc,
    float* ple_conv_state_mid
) {
    if (n_tok == 0u || channels == 0u || conv_kernel == 0u) return;
    dim3 grid((channels + 255u) / 256u, (batch_slots != nullptr) ? n_tok : 1u);
    loopy_launch_pdl(qwen4_ple_dilated_conv1d_add_kernel, grid, 256, 0, stream,
        normed, gated, conv_w_f16, ple_conv_state,
        n_tok, channels, conv_kernel, dilation,
        batch_slots, static_cast<size_t>(batch_state_stride), res_hc, ple_conv_state_mid
    );
}

void launch_qwen4_ple_dilated_conv1d_add(
    cudaStream_t stream,
    const float* normed,
    const float* gated,
    const __half* conv_w_f16,
    float* ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* res_hc
) {
    launch_qwen4_ple_dilated_conv1d_add_pp(
        stream, normed, gated, conv_w_f16, ple_conv_state,
        n_tok, channels, conv_kernel, dilation, batch_slots, batch_state_stride, res_hc, nullptr
    );
}

void launch_qwen4_gdn_beta_decay(
    cudaStream_t stream,
    const float* ba_or_beta,
    const float* alpha_in,
    const float* dt_bias,
    const float* ssm_a,
    uint32_t n_tok,
    uint32_t n_v_heads,
    float* beta_out,
    float* g_out
) {
    if (n_tok == 0u || n_v_heads == 0u) return;
    dim3 grid((n_v_heads + 63u) / 64u, n_tok);
    loopy_launch_pdl(qwen4_gdn_beta_decay_kernel, grid, 64, 0, stream,
        ba_or_beta, alpha_in, dt_bias, ssm_a, n_tok, n_v_heads, beta_out, g_out
    );
}

void launch_qwen4_gdn_conv1d_silu_l2norm_pp(
    cudaStream_t stream,
    const float* qkv_in,
    uint32_t qkv_stride,
    const float* conv_w,
    float* conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* q_out,
    float* k_out,
    float* v_out,
    float* conv_state_mid
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return;
    if (conv_state_mid == nullptr && batch_slots == nullptr && n_tok >= 8u && conv_kernel >= 1u && conv_kernel <= 8u
        && head_k_dim <= 256u && head_v_dim <= 256u) {
        const uint32_t conv_ch = 2u * h_k * head_k_dim + h_v * head_v_dim;
        dim3 pgrid(2u * h_k + h_v, (n_tok + 15u) / 16u);
        qwen4_gdn_conv1d_silu_l2norm_prefill_kernel<<<pgrid, 128, 0, stream>>>(
            qkv_in, qkv_stride, conv_w, conv_state,
            n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            q_out, k_out, v_out
        );
        qwen4_gdn_conv_state_update_kernel<<<(conv_ch + 255u) / 256u, 256, 0, stream>>>(
            qkv_in, qkv_stride, conv_state, n_tok, conv_ch, conv_kernel - 1u
        );
        return;
    }
    dim3 grid(2u * h_k + h_v, (batch_slots != nullptr) ? n_tok : 1u);
    loopy_launch_pdl(qwen4_gdn_conv1d_silu_l2norm_kernel, grid, 128, 0, stream,
        qkv_in, qkv_stride, conv_w, conv_state,
        n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        batch_slots, static_cast<size_t>(batch_state_stride),
        q_out, k_out, v_out, conv_state_mid
    );
}

void launch_qwen4_gdn_conv1d_silu_l2norm(
    cudaStream_t stream,
    const float* qkv_in,
    uint32_t qkv_stride,
    const float* conv_w,
    float* conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* q_out,
    float* k_out,
    float* v_out
) {
    launch_qwen4_gdn_conv1d_silu_l2norm_pp(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, batch_slots, batch_state_stride, q_out, k_out, v_out, nullptr
    );
}

void launch_qwen4_gdn_recurrence_pp_internal(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    float* ssm_state_mid
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return;
    if (head_k_dim == 128u) {
        if ((batch_slots != nullptr || n_tok == 1u) && ssm_state_mid == nullptr) {
            dim3 grid(h_v, (head_v_dim + 3u) / 4u, (batch_slots != nullptr) ? n_tok : 1u);
            loopy_launch_pdl(qwen4_gdn_recurrence_k128_1tok_kernel, grid, 128, 0, stream,
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v, head_v_dim,
                batch_slots, static_cast<size_t>(batch_state_stride), out
            );
        } else {
            // LOOPY_QWEN4_GDN_PREFILL_V2=0 keeps prompt chunks on the kernel below.
            static const bool v2 = getenv("LOOPY_QWEN4_GDN_PREFILL_V2") == nullptr
                || getenv("LOOPY_QWEN4_GDN_PREFILL_V2")[0] != '0';
            const bool aligned = ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
                                   | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
            if (ssm_state_mid == nullptr && v2 && n_tok > 16u && aligned && (head_v_dim % 16u) == 0u) {
                // 16 rows per CTA measured best (8: pp2048 -8%, 32: -4%).
                dim3 grid(h_v, head_v_dim / 16u, 1u);
                qwen4_gdn_recurrence_k128_prefill_v2_kernel<16><<<grid, 128, 0, stream>>>(
                    q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_v_dim, out
                );
                return;
            }
            dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
            auto kern = (n_tok <= 2u)
                ? qwen4_gdn_recurrence_k128_prefill_kernel<2u>
                : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_prefill_kernel<4u>
                                 : qwen4_gdn_recurrence_k128_prefill_kernel<16u>);
            loopy_launch_pdl(kern, grid, 256, 0, stream,
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v, head_v_dim, out,
                nullptr, 0u, 0u, nullptr, 0.0f, nullptr, ssm_state_mid
            );
        }
    } else {
        dim3 grid(h_v, (head_v_dim + 3u) / 4u, (batch_slots != nullptr) ? n_tok : 1u);
        qwen4_gdn_recurrence_generic_kernel<<<grid, 128, 0, stream>>>(
            q, k, v, g, beta, ssm_state,
            n_tok, h_k, h_v, head_k_dim, head_v_dim,
            batch_slots, static_cast<size_t>(batch_state_stride), out, ssm_state_mid
        );
    }
}

void launch_qwen4_gdn_recurrence(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out
) {
    launch_qwen4_gdn_recurrence_pp_internal(
        stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        batch_slots, batch_state_stride, out, nullptr
    );
}

void launch_qwen4_gdn_sigmoid_gated_rmsnorm(
    cudaStream_t stream,
    const float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    uint32_t n_tok,
    uint32_t h_v,
    uint32_t head_v_dim,
    float eps,
    float* dst
) {
    if (n_tok == 0u || h_v == 0u || head_v_dim == 0u) return;
    dim3 grid(h_v, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_gdn_sigmoid_gated_rmsnorm_kernel<true>,
        qwen4_gdn_sigmoid_gated_rmsnorm_kernel<false>, grid, 128, 0, stream,
        out, z, z_stride, z_offset, ssm_norm, n_tok, h_v, head_v_dim, eps, dst
    );
}

void launch_qwen4_gdn_recurrence_gated_pp(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    float eps,
    unsigned int* gdn_done,
    float* ssm_state_mid
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return;
    if (head_k_dim == 128u && batch_slots == nullptr && n_tok >= 2u && n_tok <= 16u
        && out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
        auto kern = (n_tok <= 2u)
            ? qwen4_gdn_recurrence_k128_prefill_kernel<2u>
            : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_prefill_kernel<4u>
                             : qwen4_gdn_recurrence_k128_prefill_kernel<16u>);
        loopy_launch_pdl(kern, grid, 256, 0, stream,
            q, k, v, g, beta, ssm_state,
            n_tok, h_k, h_v, head_v_dim, out,
            z, z_stride, z_offset, ssm_norm, eps, gdn_done, ssm_state_mid
        );
        return;
    }
    launch_qwen4_gdn_recurrence_pp_internal(stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        batch_slots, batch_state_stride, out, ssm_state_mid);
    if (out != nullptr && z != nullptr && ssm_norm != nullptr) {
        launch_qwen4_gdn_sigmoid_gated_rmsnorm(stream, out, z, z_stride, z_offset, ssm_norm,
            n_tok, h_v, head_v_dim, eps, out);
    }
}

void launch_qwen4_gdn_recurrence_gated(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    float eps,
    unsigned int* gdn_done
) {
    launch_qwen4_gdn_recurrence_gated_pp(
        stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        batch_slots, batch_state_stride, out, z, z_stride, z_offset, ssm_norm, eps, gdn_done, nullptr
    );
}

void launch_qwen4_qsa_qknorm_rope_kvwrite_packed(
    cudaStream_t stream,
    const float* q_full,
    const float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    __half* kv_k,
    __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* q_out,
    float* gate_out,
    uint32_t qkv_stride
) {
    const bool has_q = (q_full != nullptr);
    const bool has_kv = (k != nullptr && v != nullptr);
    if (n_tok == 0u || (!has_q && !has_kv) || (has_q && n_heads == 0u) || (has_kv && n_kv == 0u)) return;
    dim3 grid((has_q ? n_heads : 0u) + (has_kv ? n_kv : 0u), n_tok);
    loopy_launch_pdl(qwen4_qsa_qknorm_rope_kvwrite_kernel, grid, 256, 0, stream,
        q_full, k, v, q_norm, k_norm, kv_k, kv_v,
        n_tok, n_heads, n_kv, head_dim, rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
        q_out, gate_out, qkv_stride
    );
}

void launch_qwen4_qsa_qknorm_rope_kvwrite(
    cudaStream_t stream,
    const float* q_full,
    const float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    __half* kv_k,
    __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* q_out,
    float* gate_out
) {
    launch_qwen4_qsa_qknorm_rope_kvwrite_packed(stream, q_full, k, v, q_norm, k_norm, kv_k, kv_v,
        n_tok, n_heads, n_kv, head_dim, rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
        q_out, gate_out, 0u);
}

void launch_qwen4_qsa_sigmoid_gate(
    cudaStream_t stream,
    float* attn_out,
    const float* gate,
    uint32_t count
) {
    if (count == 0u) return;
    const uint32_t vec4 = (count + 3u) / 4u;
    loopy_launch_pdl(qwen4_qsa_sigmoid_gate_kernel, (vec4 + 255u) / 256u, 256, 0, stream,
        attn_out, gate, static_cast<size_t>(count)
    );
}

void launch_qwen4_qsa_indexer_update_pool(
    cudaStream_t stream,
    const float* k_raw_in,
    const float* indexer_k_norm,
    float* k_raw_cache,
    float* k_pool_cache,
    uint32_t n_tok,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint32_t* batch_slots,
    uint64_t kraw_slot_stride,
    uint64_t kpool_slot_stride
) {
    if (n_tok == 0u || indexer_head_dim == 0u || kpool == 0u) return;
    if (indexer_head_dim <= 256u && (n_tok == 1u || batch_slots != nullptr || n_tok <= 8u)) {
        const uint32_t grid_x = (n_tok == 1u || batch_slots != nullptr) ? n_tok : 1u;
        loopy_launch_pdl(qwen4_qsa_indexer_update_pool_fused_kernel, grid_x, 128, 0, stream,
            k_raw_in, indexer_k_norm, k_raw_cache, k_pool_cache,
            n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, state, indirect_pos, batch_pos,
            batch_slots, static_cast<size_t>(kraw_slot_stride), static_cast<size_t>(kpool_slot_stride)
        );
        return;
    }
    dim3 g_write((indexer_head_dim + 127u) / 128u, n_tok);
    loopy_launch_pdl(qwen4_qsa_indexer_write_kraw_kernel, g_write, 128, 0, stream,
        k_raw_in, k_raw_cache, n_tok, indexer_head_dim,
        imm_start_pos, state, indirect_pos, batch_pos,
        batch_slots, static_cast<size_t>(kraw_slot_stride)
    );
    loopy_launch_pdl(qwen4_qsa_indexer_build_kpool_kernel, n_tok, 128, 0, stream,
        k_raw_cache, indexer_k_norm, k_pool_cache,
        n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos,
        batch_slots, static_cast<size_t>(kraw_slot_stride), static_cast<size_t>(kpool_slot_stride)
    );
}

extern "C" int32_t loopy_cuda_qwen4_qsa_indexer_kproj_update_pool_bf16(
    uint64_t stream, uint64_t w_bf16, uint32_t n_cols, uint64_t x, uint64_t indexer_k_norm,
    uint64_t k_raw_cache, uint64_t k_pool_cache, uint32_t n_tok, uint32_t indexer_head_dim,
    uint32_t kpool, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos, uint64_t done_counter
) {
    if (done_counter == 0u || n_tok == 0u || n_tok > 8u || indexer_head_dim == 0u
        || indexer_head_dim > 256u || kpool == 0u || (n_cols & 7u) != 0u || n_cols < 512u) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok == 1u) {
        loopy_launch_pdl(qwen4_qsa_indexer_kproj_update_pool_bf16_kernel<1u, true>, indexer_head_dim, 256, 0, st,
            reinterpret_cast<const uint16_t*>(w_bf16), n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(indexer_k_norm), reinterpret_cast<float*>(k_raw_cache),
            reinterpret_cast<float*>(k_pool_cache), n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, reinterpret_cast<const DeviceStepState*>(state), indirect_pos,
            reinterpret_cast<unsigned int*>(done_counter));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_qsa_indexer_kproj_update_pool_bf16_kernel<4u, true>, indexer_head_dim, 256, 0, st,
            reinterpret_cast<const uint16_t*>(w_bf16), n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(indexer_k_norm), reinterpret_cast<float*>(k_raw_cache),
            reinterpret_cast<float*>(k_pool_cache), n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, reinterpret_cast<const DeviceStepState*>(state), indirect_pos,
            reinterpret_cast<unsigned int*>(done_counter));
    } else {
        loopy_launch_pdl(qwen4_qsa_indexer_kproj_update_pool_bf16_kernel<8u, false>, indexer_head_dim, 256, 0, st,
            reinterpret_cast<const uint16_t*>(w_bf16), n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(indexer_k_norm), reinterpret_cast<float*>(k_raw_cache),
            reinterpret_cast<float*>(k_pool_cache), n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, reinterpret_cast<const DeviceStepState*>(state), indirect_pos,
            reinterpret_cast<unsigned int*>(done_counter));
    }
    return static_cast<int32_t>(cudaGetLastError());
}

void launch_qwen4_qsa_indexer_topk_and_attn_gated(
    cudaStream_t stream,
    const float* q_idx_in,
    const float* indexer_q_norm,
    const float* k_pool_cache,
    const float* q_attn,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t indexer_top_k,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    const uint32_t* batch_slots,
    uint64_t kpool_slot_stride,
    uint32_t max_blocks,
    float* block_scores_scratch,
    int32_t* top_blocks_scratch,
    float* attn_out,
    const float* gate
) {
    if (n_tok == 0u || n_heads == 0u || kpool == 0u) return;
    const uint32_t n_top_pool = indexer_top_k / kpool;

    // 1. Score all complete pooled blocks (no-op on GPU if n_complete <= n_top_pool).
    // For n_tok >= 32, 1 CTA/token avoids redundant Q norm+RoPE while already saturating 170 SMs.
    uint32_t score_ctas = 1u;
    if (n_tok < 32u) {
        score_ctas = (max_blocks + 63u) / 64u;
        if (score_ctas < 1u) score_ctas = 1u;
        if (score_ctas > 64u) score_ctas = 64u;
    }
    dim3 g_score(score_ctas, n_tok);
    loopy_launch_pdl(qwen4_qsa_indexer_score_blocks_kernel, g_score, 256, 0, stream,
        q_idx_in, indexer_q_norm, k_pool_cache,
        n_tok, indexer_n_heads, indexer_head_dim, kpool, n_top_pool,
        rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos,
        batch_slots, static_cast<size_t>(kpool_slot_stride),
        max_blocks, block_scores_scratch
    );

    // 2. Select exact deterministic top n_top_pool blocks.
    loopy_launch_pdl(qwen4_qsa_indexer_select_topk_kernel, n_tok, 256, 0, stream,
        block_scores_scratch, n_tok, kpool, n_top_pool, max_blocks,
        imm_start_pos, state, indirect_pos, batch_pos, top_blocks_scratch
    );

    // 3. Sparse GQA FlashAttention over selected blocks + tail (or dense 0..pos if L <= top_k + kpool - 1).
    const bool gqa8_hd256 = (head_dim == 256u) && (n_kv > 0u) && (n_heads == n_kv * 8u);
    if (gqa8_hd256 && n_tok <= kQsaSparseGqaMaxTok && n_heads <= kQsaSparseGqaMaxHeads) {
        const uint32_t n_splits = kQsaSparseGqaSplits;
        dim3 g_split(n_kv, n_splits, n_tok);
        loopy_launch_pdl(qwen4_qsa_sparse_attn_gqa8_splitk_kernel, g_split, 256, 0, stream,
            q_attn, kv_k, kv_v, top_blocks_scratch,
            n_tok, n_heads, n_kv, kpool, n_top_pool, n_splits, attn_scale,
            imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets
        );
        dim3 g_red(n_heads, n_tok);
        loopy_launch_pdl(qwen4_qsa_sparse_attn_gqa8_reduce_kernel, g_red, 128, 0, stream,
            n_heads, n_splits, attn_out, gate
        );
    } else if (gqa8_hd256) {
        dim3 g_attn(n_kv, n_tok);
        loopy_launch_pdl(qwen4_qsa_sparse_attn_gqa8_kernel, g_attn, 256, 0, stream,
            q_attn, kv_k, kv_v, top_blocks_scratch,
            n_tok, n_heads, n_kv, kpool, n_top_pool, attn_scale,
            imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
            attn_out, gate
        );
    } else {
        dim3 g_attn(n_heads, n_tok);
        loopy_launch_pdl(qwen4_qsa_sparse_attn_kernel, g_attn, 256, 0, stream,
            q_attn, kv_k, kv_v, top_blocks_scratch,
            n_tok, n_heads, n_kv, head_dim, kpool, n_top_pool, attn_scale,
            imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
            attn_out, gate
        );
    }
}

void launch_qwen4_qsa_indexer_topk_and_attn(
    cudaStream_t stream,
    const float* q_idx_in,
    const float* indexer_q_norm,
    const float* k_pool_cache,
    const float* q_attn,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t indexer_top_k,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    const uint32_t* batch_slots,
    uint64_t kpool_slot_stride,
    uint32_t max_blocks,
    float* block_scores_scratch,
    int32_t* top_blocks_scratch,
    float* attn_out
) {
    launch_qwen4_qsa_indexer_topk_and_attn_gated(stream, q_idx_in, indexer_q_norm, k_pool_cache,
        q_attn, kv_k, kv_v, n_tok, n_heads, n_kv, head_dim,
        indexer_n_heads, indexer_head_dim, kpool, indexer_top_k,
        rope_dim, rope_theta, eps, attn_scale, imm_start_pos, state, indirect_pos,
        batch_pos, batch_k_offsets, batch_v_offsets, batch_slots, kpool_slot_stride,
        max_blocks, block_scores_scratch, top_blocks_scratch, attn_out, nullptr);
}

void launch_qwen4_router_softmax_topk(
    cudaStream_t stream,
    const float* logits,
    uint32_t n_tok,
    uint32_t n_experts,
    uint32_t top_k,
    int32_t* topk_experts,
    float* topk_weights
) {
    if (n_tok == 0u || n_experts == 0u || top_k == 0u) return;
    loopy_launch_pdl(qwen4_router_softmax_topk_kernel, n_tok, 256, 0, stream,
        logits, n_tok, n_experts, top_k, topk_experts, topk_weights
    );
}

void launch_qwen4_mtp_eh_concat(
    cudaStream_t stream,
    const float* embd,
    const float* h_nextn,
    const float* enorm_w,
    const float* hnorm_w,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* out_concat
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    dim3 grid(hc, n_tok);
    loopy_launch_pdl(qwen4_mtp_eh_concat_kernel, grid, 256, 0, stream,
        embd, h_nextn, enorm_w, hnorm_w, n_tok, hc, d, eps, out_concat
    );
}

} // extern "C"

// ---------------------------------------------------------------------------
// GPU PLE gather: hashes token n-grams and dequantizes rows of the host-resident
// per_layer_token_embd table, read zero-copy from pinned (cudaHostRegister'd) memory.
//
// params (u64): [ngram_size multipliers][n_heads offsets][n_heads vocab sizes]
// state != nullptr: CUDA-Graph decode mode. n_tok must be 1, the token comes from
// state->cur_tok at state->cur_pos, and the kernel records it into hist[cur_pos].
// state == nullptr: hist[start_pos .. start_pos + n_tok) was uploaded by the host.
// ggml_type: 0 F32, 1 F16, 6 Q5_0, 8 Q8_0.
// ---------------------------------------------------------------------------
__global__ void qwen4_ple_gather_kernel(
    const uint8_t* __restrict__ table,
    int ggml_type,
    uint64_t row_bytes,
    uint64_t n_rows,
    uint32_t head_dim,
    uint32_t n_heads,
    uint32_t heads_per_ngram,
    uint32_t ngram_size,
    uint32_t eos,
    const uint64_t* __restrict__ params,
    uint32_t* hist,
    const DeviceStepState* __restrict__ state,
    uint32_t start_pos,
    uint32_t n_tok,
    float scale,
    float* __restrict__ out,
    const uint32_t* __restrict__ tok_ids
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ __align__(16) uint8_t s_ple_row[];
    __shared__ uint64_t s_rowidx;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= n_tok) return;

    const uint32_t pos = (state != nullptr) ? (loopy_ld_act(&state->cur_pos) + t) : (start_pos + t);
    if (threadIdx.x == 0u) {
        const uint32_t cur = (tok_ids != nullptr)
            ? loopy_ld_act(&tok_ids[t])
            : ((state != nullptr) ? loopy_ld_act(&state->cur_tok) : loopy_ld_act(&hist[pos]));
        if ((state != nullptr || tok_ids != nullptr) && h == 0u) hist[pos] = cur;
        const uint64_t* mult = params;
        const uint64_t* offs = params + ngram_size;
        const uint64_t* vocab = offs + n_heads;
        const uint32_t order = h / heads_per_ngram + 1u;
        uint64_t mixed = static_cast<uint64_t>(cur) * mult[0];
        bool cut = false;
        for (uint32_t s = 1u; s <= order; ++s) {
            uint32_t ctx;
            if (cut || pos < s) {
                cut = true;
                ctx = eos;
            } else {
                const uint32_t prev = (tok_ids != nullptr && t >= s)
                    ? loopy_ld_act(&tok_ids[t - s])
                    : loopy_ld_act(&hist[pos - s]);
                if (prev == eos) {
                    cut = true;
                    ctx = eos;
                } else {
                    ctx = prev;
                }
            }
            mixed ^= static_cast<uint64_t>(ctx) * mult[s];
        }
        s_rowidx = (mixed % vocab[h]) + offs[h];
    }
    __syncthreads();

    float* dst = out + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    const uint64_t row = s_rowidx;
    if (row >= n_rows) {
        for (uint32_t e = threadIdx.x; e < head_dim; e += blockDim.x) dst[e] = 0.0f;
        return;
    }

    // Stage the row bytes in SMEM with the widest aligned loads (each one is a PCIe read).
    const uint8_t* src = table + row * row_bytes;
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u && (row_bytes & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(s_ple_row);
        for (uint32_t i = threadIdx.x; i < row_bytes / 16u; i += blockDim.x) d4[i] = s4[i];
    } else if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u && (row_bytes & 3u) == 0u) {
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(s_ple_row);
        for (uint32_t i = threadIdx.x; i < row_bytes / 4u; i += blockDim.x) d4[i] = s4[i];
    } else if ((reinterpret_cast<uintptr_t>(src) & 1u) == 0u && (row_bytes & 1u) == 0u) {
        const uint16_t* s2 = reinterpret_cast<const uint16_t*>(src);
        uint16_t* d2 = reinterpret_cast<uint16_t*>(s_ple_row);
        for (uint32_t i = threadIdx.x; i < row_bytes / 2u; i += blockDim.x) d2[i] = s2[i];
    } else {
        for (uint32_t i = threadIdx.x; i < row_bytes; i += blockDim.x) s_ple_row[i] = src[i];
    }
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < head_dim; e += blockDim.x) {
        float v = 0.0f;
        if (ggml_type == 6) {  // Q5_0: half d, u8 qh[4], u8 qs[16]
            const uint8_t* blk = s_ple_row + (e >> 5) * 22u;
            const uint32_t j = e & 31u;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            const uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8)
                | (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
            int32_t q;
            if (j < 16u) {
                q = static_cast<int32_t>((blk[6 + j] & 0x0Fu) | (((qh >> j) & 1u) << 4));
            } else {
                const uint32_t jj = j - 16u;
                q = static_cast<int32_t>((blk[6 + jj] >> 4) | (((qh >> (jj + 16u)) & 1u) << 4));
            }
            v = static_cast<float>(q - 16) * d;
        } else if (ggml_type == 8) {  // Q8_0: half d, i8 qs[32]
            const uint8_t* blk = s_ple_row + (e >> 5) * 34u;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            v = static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[e & 31u]) * d;
        } else if (ggml_type == 1) {
            v = __half2float(reinterpret_cast<const __half*>(s_ple_row)[e]);
        } else {
            v = reinterpret_cast<const float*>(s_ple_row)[e];
        }
        dst[e] = v * scale;
    }
}

static void launch_qwen4_ple_gather_impl(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, const DeviceStepState* state,
    uint32_t start_pos, uint32_t n_tok, float scale, float* out, const uint32_t* tok_ids
) {
    if (n_tok == 0u || n_heads == 0u) return;
    const size_t smem = (static_cast<size_t>(row_bytes) + 15u) & ~static_cast<size_t>(15u);
    loopy_launch_pdl(qwen4_ple_gather_kernel, dim3(n_heads, n_tok), 128, smem, stream,
        table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, state, start_pos, n_tok, scale, out, tok_ids
    );
}

extern "C" void launch_qwen4_ple_gather(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, const DeviceStepState* state,
    uint32_t start_pos, uint32_t n_tok, float scale, float* out
) {
    launch_qwen4_ple_gather_impl(
        stream, table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, state, start_pos, n_tok, scale, out, nullptr
    );
}

extern "C" void launch_qwen4_ple_gather_window(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, const DeviceStepState* state,
    uint32_t start_pos, uint32_t n_tok, float scale, float* out, const uint32_t* tok_ids
) {
    launch_qwen4_ple_gather_impl(
        stream, table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, state, start_pos, n_tok, scale, out, tok_ids
    );
}
