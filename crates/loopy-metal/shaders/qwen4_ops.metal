// Qwen4 non-weight kernels (owner: agent OPS). Compiled as COMMON + this file, without fast math.
// Contract: docs/qwen4_metal_port.md. Math: crates/loopy-core/src/qwen4_cpu_ref.rs.
//
// Rules every kernel here follows:
// - f32 activations and f32 accumulation. Element-wise formulas keep the operation order of the
//   CPU reference (`acc = 0; acc += w * x; ...`), and products are never fused into FMAs.
// - Reductions use a fixed tree that depends only on the row being reduced, never on the number
//   of tokens in the call, so token t of a T-token call is bitwise equal to the 1-token call.
// - Tokens of one call run in order inside a threadgroup wherever state carries across tokens.

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

inline float q4o_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float q4o_silu(float x) { return x * q4o_sigmoid(x); }

// log(1 + x) accurate for small x (Goldberg). Metal has no log1p.
inline float q4o_log1p(float x) {
    float u = 1.0f + x;
    if (u == 1.0f) {
        return x;
    }
    return log(u) * (x / (u - 1.0f));
}

inline float q4o_softplus(float x) { return x > 20.0f ? x : q4o_log1p(exp(x)); }

// Sum over the threadgroup: simd_sum per simdgroup, then the simdgroup totals in index order.
// Every thread gets the total. `scratch` needs n_sg floats.
inline float q4o_tg_sum(float v, uint sgid, uint lane, uint n_sg, threadgroup float* scratch) {
    v = simd_sum(v);
    if (lane == 0u) {
        scratch[sgid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = scratch[0];
    for (uint i = 1u; i < n_sg; ++i) {
        total += scratch[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float2 q4o_tg_sum2(float2 v, uint sgid, uint lane, uint n_sg, threadgroup float2* scratch) {
    v = simd_sum(v);
    if (lane == 0u) {
        scratch[sgid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 total = scratch[0];
    for (uint i = 1u; i < n_sg; ++i) {
        total += scratch[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Exclusive prefix sum over the threadgroup (n_sg <= 32). `scratch` needs 32 uints.
inline uint q4o_tg_excl_scan(uint v, uint sgid, uint lane, uint n_sg, threadgroup uint* scratch,
                             thread uint& total) {
    uint incl = simd_prefix_inclusive_sum(v);
    if (lane == 31u) {
        scratch[sgid] = incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint xi = 0u;
    if (sgid == 0u) {
        uint x = lane < n_sg ? scratch[lane] : 0u;
        xi = simd_prefix_inclusive_sum(x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < n_sg) {
        scratch[lane] = xi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = sgid > 0u ? scratch[sgid - 1u] : 0u;
    total = scratch[n_sg - 1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + incl - v;
}

// Sequential 4-term dot product, no FMA: ((a.x*b.x + a.y*b.y) + a.z*b.z) + a.w*b.w.
inline float q4o_dot4(float4 a, float4 b) {
    float r = a.x * b.x;
    r += a.y * b.y;
    r += a.z * b.z;
    r += a.w * b.w;
    return r;
}

// Q4_0 block (ggml block_q4_0, 18 bytes): half d, uchar qs[16]. Element j < 16 is
// ((qs[j] & 15) - 8) * d, element j + 16 is ((qs[j] >> 4) - 8) * d, exactly as ggml.
// Writes elements [sub*4, sub*4+4) to lo and [16+sub*4, 16+sub*4+4) to hi.
inline void q4o_q4_0_dequant8(device const uchar* blk, uint sub, thread float4& lo, thread float4& hi) {
    float d = float(*(device const half*)blk);
    device const uchar* qs = blk + 2u + sub * 4u;
    uchar b0 = qs[0], b1 = qs[1], b2 = qs[2], b3 = qs[3];
    lo = float4(float(int(b0 & 15u) - 8), float(int(b1 & 15u) - 8), float(int(b2 & 15u) - 8),
                float(int(b3 & 15u) - 8)) * d;
    hi = float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8), float(int(b2 >> 4) - 8),
                float(int(b3 >> 4) - 8)) * d;
}

// NeoX partial RoPE on a row staged in threadgroup memory. Thread i < half rotates the pair
// (x[i], x[i + half]) at `pos`, exactly as rope_neox_inplace: angle = pos * inv_freq[i],
// x0' = x0*cos - x1*sin, x1' = x0*sin + x1*cos. Returns the two outputs for the caller to store.
inline float2 q4o_rope_pair(float x0, float x1, uint pos, float inv_freq) {
    float angle = float(pos) * inv_freq;
    float c;
    float s = precise::sincos(angle, c);
    float a = x0 * c;
    a -= x1 * s;
    float b = x0 * s;
    b += x1 * c;
    return float2(a, b);
}

// ---------------------------------------------------------------------------
// Copy
// ---------------------------------------------------------------------------

struct Q4oCopyParams {
    uint n;  // floats
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void q4o_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Q4oCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        dst[gid] = src[gid];
    }
}

// ---------------------------------------------------------------------------
// Argmax over two sets of lm-head stage-1 partials `(f32 bits, row)`: `n1` pairs whose rows are
// vocabulary ids, then `n2` pairs whose rows index `ids` (rows copied out of the vocabulary).
// Ties go to the lower id. One threadgroup of 256 threads, one token.
// ---------------------------------------------------------------------------

struct Q4oArgmaxMergeParams {
    uint n1;
    uint n2;
    uint want_conf; // 1: also write the confidence of the pick to `conf`
    uint _pad1;
};

inline bool q4o_better(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

// With `want_conf`, `conf[0..3]` gets the confidence of the pick, from the partials alone: the
// best logit, the best logit of any other partial, and sum(exp(v - best)) over the partials (a
// softmax over the partial maxima, so 1 / conf[2] bounds the top-1 probability from above).
kernel void q4o_argmax_merge(
    device const uint* part [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant Q4oArgmaxMergeParams& p [[buffer(3)]],
    device float* conf [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float bvs[256];
    threadgroup uint bis[256];
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n1 + p.n2; i += 256u) {
        float v = as_type<float>(part[2u * i]);
        uint id = part[2u * i + 1u];
        if (i >= p.n1) id = ids[id];
        if (q4o_better(v, id, bv, bi)) { bv = v; bi = id; }
    }
    bvs[tid] = bv;
    bis[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float v = bvs[tid + s];
            uint id = bis[tid + s];
            if (q4o_better(v, id, bvs[tid], bis[tid])) { bvs[tid] = v; bis[tid] = id; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_tok[0] = bis[0] == 0xFFFFFFFFu ? 0u : bis[0];
    if (p.want_conf == 0u) return;
    float best = bvs[0];
    uint best_id = bis[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sv = -INFINITY;
    float se = 0.0f;
    for (uint i = tid; i < p.n1 + p.n2; i += 256u) {
        float v = as_type<float>(part[2u * i]);
        uint id = part[2u * i + 1u];
        if (i >= p.n1) id = ids[id];
        se += exp(v - best);
        if (id != best_id) sv = max(sv, v);
    }
    threadgroup float ses[256];
    bvs[tid] = sv;
    ses[tid] = se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            bvs[tid] = max(bvs[tid], bvs[tid + s]);
            ses[tid] += ses[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        conf[0] = best;
        conf[1] = bvs[0];
        conf[2] = ses[0];
        conf[3] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Norms: RMSNorm (optionally grouped: weight row = row % w_rows) and L2 norm.
// RMS: out = (x * (1 / sqrt(sum(x^2) / dim + eps))) * w. L2: out = x * (1 / sqrt(sum(x^2) + eps)).
// One threadgroup of 256 threads per row.
// ---------------------------------------------------------------------------

struct Q4oNormParams {
    uint dim;
    uint n_rows;
    uint x_stride;
    uint out_stride;
    uint w_rows;   // 0: no weight
    uint mode;     // 0 RMS, 1 L2
    float eps;
    uint _pad;
};

kernel void q4o_norm_rows(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4oNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    if (row >= p.n_rows) {
        return;
    }
    device const float* xr = x + row * p.x_stride;
    device float* orow = out + row * p.out_stride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = q4o_tg_sum(ss, sgid, lane, 8u, scratch);
    float inv = p.mode == 1u ? 1.0f / sqrt(ss + p.eps) : 1.0f / sqrt(ss / float(p.dim) + p.eps);
    device const float* wr = p.w_rows > 0u ? w + (row % p.w_rows) * p.dim : w;
    for (uint i = tid; i < p.dim; i += 256u) {
        float y = xr[i] * inv;
        if (p.w_rows > 0u) {
            y = y * wr[i];
        }
        orow[i] = y;
    }
}

// ---------------------------------------------------------------------------
// Hyper-connection pieces (for paths where a plain GEMM produced the projections).
// ---------------------------------------------------------------------------

struct Q4oHcScaleSiluParams {
    uint n_tok;
    uint n_cols;     // columns scaled into li (260, or 256 for the heads)
    uint n_lo;       // first n_lo columns also go through SiLU into lo (256)
    uint in_stride;
    uint li_stride;
    uint lo_stride;
    float scale;     // 1 / hc
    uint write_lo;
};

// li[t][r] = scale * raw[t][r]; lo[t][r] = SiLU(li[t][r]) for r < n_lo. li may alias raw.
kernel void q4o_hc_scale_silu(
    device const float* raw [[buffer(0)]],
    device float* li [[buffer(1)]],
    device float* lo [[buffer(2)]],
    constant Q4oHcScaleSiluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint r = gid.x, t = gid.y;
    if (r >= p.n_cols || t >= p.n_tok) {
        return;
    }
    float v = p.scale * raw[t * p.in_stride + r];
    li[t * p.li_stride + r] = v;
    if (p.write_lo != 0u && r < p.n_lo) {
        lo[t * p.lo_stride + r] = q4o_silu(v);
    }
}

struct Q4oHcCollapseParams {
    uint n_tok;
    uint d;           // 2048
    uint n_streams;   // 4
    uint xn_stride;   // floats per token of xn (8192)
    uint gate_stride; // floats per token of gate (8192)
    uint cur_stride;  // floats per token of cur (2048)
    float inv_hc;     // 0.25
    uint _pad;
};

// cur[t][j] = inv_hc * sum_s xn[t][s*d + j] * sigmoid(gate[t][s*d + j]), streams in order.
kernel void q4o_hc_collapse(
    device const float* xn [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* cur [[buffer(2)]],
    constant Q4oHcCollapseParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.n_tok) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0u; s < p.n_streams; ++s) {
        float g = gate[t * p.gate_stride + s * p.d + j];
        sum += xn[t * p.xn_stride + s * p.d + j] * q4o_sigmoid(g);
    }
    cur[t * p.cur_stride + j] = p.inv_hc * sum;
}

struct Q4oHcCombineParams {
    uint n_tok;
    uint d;
    uint n_streams;
    uint res_stride;   // 8192
    uint y_stride;     // 2048
    uint li_stride;    // 260
    uint inject_off;   // 256
    uint _pad;
};

// res[t][s][j] += (2 * sigmoid(li[t][inject_off + s])) * y[t][j].
kernel void q4o_hc_combine(
    device float* res [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* li [[buffer(2)]],
    constant Q4oHcCombineParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.n_tok) {
        return;
    }
    float yv = y[t * p.y_stride + j];
    for (uint s = 0u; s < p.n_streams; ++s) {
        float w = 2.0f * q4o_sigmoid(li[t * p.li_stride + p.inject_off + s]);
        device float* r = res + t * p.res_stride + s * p.d + j;
        *r = *r + w * yv;
    }
}

// ---------------------------------------------------------------------------
// Embedding: Q4_0 token_embd row of tok_ids[t], written to all streams of res_hc[t]. No scaling.
// Grid (n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oEmbedParams {
    uint n_tok;
    uint d;           // 2048
    uint row_bytes;   // Q4_0 bytes per row (d / 32 * 18)
    uint out_stride;  // floats per token of res_hc (n_streams * d)
    uint n_streams;
    uint vocab;
    uint _pad0;
    uint _pad1;
};

kernel void q4o_embed(
    device const uchar* table [[buffer(0)]],
    device const uint* tok_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4oEmbedParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (t >= p.n_tok) {
        return;
    }
    uint tok = min(tok_ids[t], p.vocab - 1u);
    device const uchar* row = table + ulong(tok) * ulong(p.row_bytes);
    uint n_units = p.d / 8u;
    for (uint e = tid; e < n_units; e += 256u) {
        uint blk = e >> 2, sub = e & 3u;
        float4 lo, hi;
        q4o_q4_0_dequant8(row + blk * 18u, sub, lo, hi);
        uint i0 = blk * 32u + sub * 4u;
        for (uint s = 0u; s < p.n_streams; ++s) {
            device float* o = out + t * p.out_stride + s * p.d;
            *(device float4*)(o + i0) = lo;
            *(device float4*)(o + i0 + 16u) = hi;
        }
    }
}

// ---------------------------------------------------------------------------
// MTP prep: eh_in[t][s] = [RMSNorm(embd(tok[t]), enorm) ; RMSNorm(h[t][s], hnorm[s])]
// as [T][n_streams][2d]. Grid (1 + n_streams, n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oMtpPrepParams {
    uint n_tok;
    uint d;           // 2048
    uint row_bytes;   // Q4_0 bytes per token_embd row
    uint h_stride;    // floats per token of h_nextn (8192)
    uint out_stride;  // floats per token of eh_in (n_streams * 2d)
    uint n_streams;
    uint vocab;
    float eps;
};

kernel void q4o_mtp_prep(
    device const uchar* table [[buffer(0)]],
    device const uint* tok_ids [[buffer(1)]],
    device const float* enorm [[buffer(2)]],
    device const float* hnorm [[buffer(3)]],
    device const float* h [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Q4oMtpPrepParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    threadgroup float row_s[4096];
    uint t = tg.y;
    if (t >= p.n_tok) {
        return;
    }
    uint d = p.d;
    if (tg.x == 0u) {
        uint tok = min(tok_ids[t], p.vocab - 1u);
        device const uchar* row = p.row_bytes > 0u ? table + ulong(tok) * ulong(p.row_bytes) : table;
        float ss = 0.0f;
        for (uint e = tid; e < d / 8u; e += 256u) {
            uint blk = e >> 2, sub = e & 3u;
            float4 lo, hi;
            q4o_q4_0_dequant8(row + blk * 18u, sub, lo, hi);
            uint i0 = blk * 32u + sub * 4u;
            for (uint k = 0u; k < 4u; ++k) {
                row_s[i0 + k] = lo[k];
                row_s[i0 + 16u + k] = hi[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < d; i += 256u) {
            float v = row_s[i];
            ss += v * v;
        }
        ss = q4o_tg_sum(ss, sgid, lane, 8u, scratch);
        float inv = 1.0f / sqrt(ss / float(d) + p.eps);
        for (uint i = tid; i < d; i += 256u) {
            float y = (row_s[i] * inv) * enorm[i];
            for (uint s = 0u; s < p.n_streams; ++s) {
                out[t * p.out_stride + s * 2u * d + i] = y;
            }
        }
    } else {
        uint s = tg.x - 1u;
        device const float* hr = h + t * p.h_stride + s * d;
        float ss = 0.0f;
        for (uint i = tid; i < d; i += 256u) {
            float v = hr[i];
            ss += v * v;
        }
        ss = q4o_tg_sum(ss, sgid, lane, 8u, scratch);
        float inv = 1.0f / sqrt(ss / float(d) + p.eps);
        for (uint i = tid; i < d; i += 256u) {
            out[t * p.out_stride + s * 2u * d + d + i] = (hr[i] * inv) * hnorm[s * d + i];
        }
    }
}

// ---------------------------------------------------------------------------
// PLE fusion (layer 1), after the ple_key / ple_value projections. CPU: run_ple_fusion.
// Grid (4 streams), 1024 threads; thread i owns channels s*2048 + i and s*2048 + 1024 + i.
// Everything in a stream (norms, gate, conv) depends only on that stream, so one threadgroup
// per stream runs the tokens in order and keeps the 9-slot conv history in registers.
// Reads conv_in, writes conv_out (never its input). replay: rebuild the conv state from the
// saved normed rows without touching res_hc.
// ---------------------------------------------------------------------------

#define Q4O_PLE_D 2048u
#define Q4O_PLE_HCD 8192u
#define Q4O_PLE_HIST 9u
#define Q4O_PLE_KERN 4u
#define Q4O_PLE_DIL 3u

struct Q4oPleParams {
    uint n_tok;
    uint key_stride;   // 8192
    uint val_stride;   // 2048
    uint res_stride;   // 8192
    uint normed_stride;// 8192
    uint replay;
    float eps;
    float inv_sqrt_d;  // 1 / sqrt(2048) as f32
    float gate_eps;    // 1e-6
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void q4o_ple_fusion(
    device const float* key [[buffer(0)]],
    device const float* val [[buffer(1)]],
    device float* res [[buffer(2)]],
    device const float* norm_key [[buffer(3)]],
    device const float* norm_query [[buffer(4)]],
    device const float* norm_conv [[buffer(5)]],
    device const ushort* conv_w [[buffer(6)]],
    device const float* conv_in [[buffer(7)]],
    device float* conv_out [[buffer(8)]],
    device float* normed_save [[buffer(9)]],
    constant Q4oPleParams& p [[buffer(10)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[32];
    threadgroup float2 scratch2[32];
    const uint i0 = tid, i1 = tid + 1024u;
    const uint c0 = s * Q4O_PLE_D + i0, c1 = s * Q4O_PLE_D + i1;

    float h0[Q4O_PLE_HIST], h1[Q4O_PLE_HIST];
    for (uint k = 0u; k < Q4O_PLE_HIST; ++k) {
        h0[k] = conv_in[k * Q4O_PLE_HCD + c0];
        h1[k] = conv_in[k * Q4O_PLE_HCD + c1];
    }
    float w0[Q4O_PLE_KERN], w1[Q4O_PLE_KERN];
    for (uint k = 0u; k < Q4O_PLE_KERN; ++k) {
        w0[k] = bf16_to_float(conv_w[c0 * Q4O_PLE_KERN + k]);
        w1[k] = bf16_to_float(conv_w[c1 * Q4O_PLE_KERN + k]);
    }
    const float nk0 = norm_key[c0], nk1 = norm_key[c1];
    const float nq0 = norm_query[c0], nq1 = norm_query[c1];
    const float nc0 = norm_conv[c0], nc1 = norm_conv[c1];

    for (uint t = 0u; t < p.n_tok; ++t) {
        float nv0, nv1;
        if (p.replay != 0u) {
            nv0 = normed_save[t * p.normed_stride + c0];
            nv1 = normed_save[t * p.normed_stride + c1];
        } else {
            device float* rr = res + t * p.res_stride;
            float k0 = key[t * p.key_stride + c0], k1 = key[t * p.key_stride + c1];
            float r0 = rr[c0], r1 = rr[c1];
            float2 ss = float2(k0 * k0 + k1 * k1, r0 * r0 + r1 * r1);
            ss = q4o_tg_sum2(ss, sgid, lane, 32u, scratch2);
            float inv_k = 1.0f / sqrt(ss.x / float(Q4O_PLE_D) + p.eps);
            float inv_q = 1.0f / sqrt(ss.y / float(Q4O_PLE_D) + p.eps);
            float kn0 = (k0 * inv_k) * nk0, kn1 = (k1 * inv_k) * nk1;
            float qn0 = (r0 * inv_q) * nq0, qn1 = (r1 * inv_q) * nq1;
            float dot = kn0 * qn0;
            dot += kn1 * qn1;
            dot = q4o_tg_sum(dot, sgid, lane, 32u, scratch);
            dot = dot * p.inv_sqrt_d;
            float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
            float gate = q4o_sigmoid(sgn * sqrt(max(fabs(dot), p.gate_eps)));
            float g0 = val[t * p.val_stride + i0] * gate;
            float g1 = val[t * p.val_stride + i1] * gate;
            float ssg = g0 * g0 + g1 * g1;
            ssg = q4o_tg_sum(ssg, sgid, lane, 32u, scratch);
            float inv_g = 1.0f / sqrt(ssg / float(Q4O_PLE_D) + p.eps);
            nv0 = (g0 * inv_g) * nc0;
            nv1 = (g1 * inv_g) * nc1;
            normed_save[t * p.normed_stride + c0] = nv0;
            normed_save[t * p.normed_stride + c1] = nv1;
            // Taps k*dil = 0, 3, 6 read history slots, tap 9 reads the current token.
            float a0 = 0.0f, a1 = 0.0f;
            a0 += w0[0] * h0[0];
            a0 += w0[1] * h0[3];
            a0 += w0[2] * h0[6];
            a0 += w0[3] * nv0;
            a1 += w1[0] * h1[0];
            a1 += w1[1] * h1[3];
            a1 += w1[2] * h1[6];
            a1 += w1[3] * nv1;
            rr[c0] = (r0 + g0) + q4o_silu(a0);
            rr[c1] = (r1 + g1) + q4o_silu(a1);
        }
        for (uint k = 0u; k + 1u < Q4O_PLE_HIST; ++k) {
            h0[k] = h0[k + 1u];
            h1[k] = h1[k + 1u];
        }
        h0[Q4O_PLE_HIST - 1u] = nv0;
        h1[Q4O_PLE_HIST - 1u] = nv1;
    }
    for (uint k = 0u; k < Q4O_PLE_HIST; ++k) {
        conv_out[k * Q4O_PLE_HCD + c0] = h0[k];
        conv_out[k * Q4O_PLE_HCD + c1] = h1[k];
    }
}

// ---------------------------------------------------------------------------
// Gated DeltaNet (30 layers), after the qkvz / ba projections. CPU: run_gdn.
// Grid (32 v-heads), 512 threads = 16 simdgroups x 8 state rows. Lane l of a simdgroup holds
// S[j][4l .. 4l+4] of each of its rows j (state layout M[h][j][i] = S_h[i][j]).
// Tokens are processed in chunks of up to 8: conv + SiLU, L2 norms, beta and decay for the whole
// chunk in parallel, then the recurrence token by token, then the gated RMSNorm for the chunk.
// Per-token arithmetic does not depend on the chunking, so any n_tok gives the same bits per token.
// Reads conv_in / ssm_in, writes conv_out / ssm_out. replay: states only.
// ---------------------------------------------------------------------------

#define Q4O_GDN_HD 128u
#define Q4O_GDN_CHUNK 8u
#define Q4O_GDN_THREADS 512u
#define Q4O_GDN_ROWS 8u          // rows per simdgroup = 128 / 16
#define Q4O_GDN_CONV_HIST 3u

struct Q4oGdnParams {
    uint n_tok;
    uint qkvz_stride;  // 12288
    uint ba_stride;    // 64
    uint out_stride;   // 4096
    uint n_k_heads;    // 16
    uint n_v_heads;    // 32
    uint replay;
    float eps;
    float scale;       // 1 / sqrt(128)
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void q4o_gdn(
    device const float* qkvz [[buffer(0)]],
    device const float* ba [[buffer(1)]],
    device const float* conv_w [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device const float* ssm_norm [[buffer(5)]],
    device const float* conv_in [[buffer(6)]],
    device float* conv_out [[buffer(7)]],
    device const float* ssm_in [[buffer(8)]],
    device float* ssm_out [[buffer(9)]],
    device float* gdn_out [[buffer(10)]],
    constant Q4oGdnParams& p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float k_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float v_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float o_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float beta_s[Q4O_GDN_CHUNK];
    threadgroup float decay_s[Q4O_GDN_CHUNK];

    const uint hk = h % p.n_k_heads;
    const uint key_dim = p.n_k_heads * Q4O_GDN_HD;       // 2048
    const uint value_dim = p.n_v_heads * Q4O_GDN_HD;     // 4096
    const uint conv_ch = 2u * key_dim + value_dim;       // 8192
    const uint n_ch = 3u * Q4O_GDN_HD;                   // channels this head reads

    // State rows of this simdgroup into registers.
    device const float* s_in = ssm_in + h * Q4O_GDN_HD * Q4O_GDN_HD;
    float4 S[Q4O_GDN_ROWS];
    for (uint r = 0u; r < Q4O_GDN_ROWS; ++r) {
        uint j = sgid * Q4O_GDN_ROWS + r;
        S[r] = *(device const float4*)(s_in + j * Q4O_GDN_HD + lane * 4u);
    }

    const bool write_out = p.replay == 0u;

    for (uint c0 = 0u; c0 < p.n_tok; c0 += Q4O_GDN_CHUNK) {
        const uint n = min(Q4O_GDN_CHUNK, p.n_tok - c0);

        // Phase 1: causal conv (kernel 4) + SiLU for q, k (head hk) and v (head h).
        for (uint idx = tid; idx < n * n_ch; idx += Q4O_GDN_THREADS) {
            uint tl = idx / n_ch, cc = idx % n_ch;
            uint ch;
            threadgroup float* dst;
            if (cc < Q4O_GDN_HD) {
                ch = hk * Q4O_GDN_HD + cc;
                dst = q_s + tl * Q4O_GDN_HD + cc;
            } else if (cc < 2u * Q4O_GDN_HD) {
                ch = key_dim + hk * Q4O_GDN_HD + (cc - Q4O_GDN_HD);
                dst = k_s + tl * Q4O_GDN_HD + (cc - Q4O_GDN_HD);
            } else {
                ch = 2u * key_dim + h * Q4O_GDN_HD + (cc - 2u * Q4O_GDN_HD);
                dst = v_s + tl * Q4O_GDN_HD + (cc - 2u * Q4O_GDN_HD);
            }
            int t = int(c0 + tl);
            float acc = 0.0f;
            for (int k = 0; k < 4; ++k) {
                int tau = t - 3 + k;
                float x = tau >= 0 ? qkvz[uint(tau) * p.qkvz_stride + ch]
                                   : conv_in[uint(3 + tau) * conv_ch + ch];
                acc += conv_w[ch * 4u + uint(k)] * x;
            }
            *dst = q4o_silu(acc);
        }
        if (tid < n) {
            uint t = c0 + tid;
            float b_raw = ba[t * p.ba_stride + h];
            float a_raw = ba[t * p.ba_stride + p.n_v_heads + h];
            beta_s[tid] = q4o_sigmoid(b_raw);
            float g = q4o_softplus(a_raw + dt_bias[h]) * ssm_a[h];
            decay_s[tid] = exp(g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1b: L2 norm of q and k, one simdgroup per (token, q|k).
        if (sgid < 2u * n) {
            uint tl = sgid >> 1;
            threadgroup float* vec = ((sgid & 1u) == 0u ? q_s : k_s) + tl * Q4O_GDN_HD;
            float4 v4 = *(threadgroup float4*)(vec + lane * 4u);
            float ss = v4.x * v4.x;
            ss += v4.y * v4.y;
            ss += v4.z * v4.z;
            ss += v4.w * v4.w;
            ss = simd_sum(ss);
            float inv = 1.0f / sqrt(ss + p.eps);
            *(threadgroup float4*)(vec + lane * 4u) = v4 * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: recurrence, token by token.
        for (uint tl = 0u; tl < n; ++tl) {
            const float decay = decay_s[tl];
            const float beta = beta_s[tl];
            const float4 k4 = *(threadgroup const float4*)(k_s + tl * Q4O_GDN_HD + lane * 4u);
            const float4 q4 = *(threadgroup const float4*)(q_s + tl * Q4O_GDN_HD + lane * 4u);
            for (uint r = 0u; r < Q4O_GDN_ROWS; ++r) {
                uint j = sgid * Q4O_GDN_ROWS + r;
                float4 sd = S[r] * decay;
                float kv = simd_sum(q4o_dot4(sd, k4));
                float delta = (v_s[tl * Q4O_GDN_HD + j] - kv) * beta;
                float4 su = sd + k4 * delta;
                S[r] = su;
                if (write_out) {
                    float o = simd_sum(q4o_dot4(su, q4));
                    if (lane == 0u) {
                        o_s[tl * Q4O_GDN_HD + j] = p.scale * o;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: RMSNorm(out, ssm_norm) * sigmoid(z), one simdgroup per token.
        if (write_out && sgid < n) {
            uint tl = sgid;
            uint t = c0 + tl;
            float4 o4 = *(threadgroup const float4*)(o_s + tl * Q4O_GDN_HD + lane * 4u);
            float ss = o4.x * o4.x;
            ss += o4.y * o4.y;
            ss += o4.z * o4.z;
            ss += o4.w * o4.w;
            ss = simd_sum(ss);
            float inv = 1.0f / sqrt(ss / float(Q4O_GDN_HD) + p.eps);
            float4 w4 = *(device const float4*)(ssm_norm + lane * 4u);
            float4 z4 = *(device const float4*)(qkvz + t * p.qkvz_stride + conv_ch + h * Q4O_GDN_HD + lane * 4u);
            float4 y = (o4 * inv) * w4;
            float4 res4 = float4(y.x * q4o_sigmoid(z4.x), y.y * q4o_sigmoid(z4.y),
                                 y.z * q4o_sigmoid(z4.z), y.w * q4o_sigmoid(z4.w));
            *(device float4*)(gdn_out + t * p.out_stride + h * Q4O_GDN_HD + lane * 4u) = res4;
        }
        // The next chunk's phase 1 writes q_s/k_s/v_s (read only up to phase 2, already behind the
        // barrier above); phase 3 reads o_s, which the next chunk writes only after two barriers.
    }

    device float* s_out = ssm_out + h * Q4O_GDN_HD * Q4O_GDN_HD;
    for (uint r = 0u; r < Q4O_GDN_ROWS; ++r) {
        uint j = sgid * Q4O_GDN_ROWS + r;
        *(device float4*)(s_out + j * Q4O_GDN_HD + lane * 4u) = S[r];
    }

    // Conv state: the last 3 inputs, oldest first. q/k channels belong to heads h < n_k_heads.
    if (tid < n_ch) {
        uint cc = tid;
        bool own = cc >= 2u * Q4O_GDN_HD || h < p.n_k_heads;
        if (own) {
            uint ch;
            if (cc < Q4O_GDN_HD) {
                ch = hk * Q4O_GDN_HD + cc;
            } else if (cc < 2u * Q4O_GDN_HD) {
                ch = key_dim + hk * Q4O_GDN_HD + (cc - Q4O_GDN_HD);
            } else {
                ch = 2u * key_dim + h * Q4O_GDN_HD + (cc - 2u * Q4O_GDN_HD);
            }
            for (uint k = 0u; k < Q4O_GDN_CONV_HIST; ++k) {
                int tau = int(p.n_tok) - 3 + int(k);
                float x = tau >= 0 ? qkvz[uint(tau) * p.qkvz_stride + ch]
                                   : conv_in[uint(3 + tau) * conv_ch + ch];
                conv_out[k * conv_ch + ch] = x;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// QSA prep: split [q|gate], RMSNorm q and k, RoPE at start_pos + t, f16 K/V append, k_raw store
// and k_pool for completed 4-token blocks. Grid (n_heads + n_kv + 1, n_tok), 256 threads.
// ---------------------------------------------------------------------------

#define Q4O_QSA_HD 256u
#define Q4O_IDX_HD 128u

struct Q4oQsaPrepParams {
    uint n_tok;
    uint start_pos;
    uint cap;
    uint n_heads;       // 16
    uint n_kv;          // 2
    uint rope_half;     // 32
    uint qg_stride;     // 8192
    uint k_stride;      // 512
    uint v_stride;      // 512
    uint idx_k_stride;  // 128
    uint has_indexer;
    uint kpool;         // 4
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void q4o_qsa_prep(
    device const float* qg [[buffer(0)]],
    device const float* kin [[buffer(1)]],
    device const float* vin [[buffer(2)]],
    device const float* idx_k [[buffer(3)]],
    device const float* q_norm [[buffer(4)]],
    device const float* k_norm [[buffer(5)]],
    device const float* idx_k_norm [[buffer(6)]],
    device const float* inv_freq [[buffer(7)]],
    device half* k_cache [[buffer(8)]],
    device half* v_cache [[buffer(9)]],
    device float* k_raw [[buffer(10)]],
    device float* k_pool [[buffer(11)]],
    device float* q_out [[buffer(12)]],
    constant Q4oQsaPrepParams& p [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    threadgroup float row_s[Q4O_QSA_HD];
    const uint t = tg.y;
    const uint which = tg.x;
    if (t >= p.n_tok) {
        return;
    }
    const uint pos = p.start_pos + t;

    if (which < p.n_heads + p.n_kv) {
        const bool is_q = which < p.n_heads;
        float x = is_q ? qg[t * p.qg_stride + which * 2u * Q4O_QSA_HD + tid]
                       : kin[t * p.k_stride + (which - p.n_heads) * Q4O_QSA_HD + tid];
        float ss = q4o_tg_sum(x * x, sgid, lane, 8u, scratch);
        float inv = 1.0f / sqrt(ss / float(Q4O_QSA_HD) + p.eps);
        float y = (x * inv) * (is_q ? q_norm[tid] : k_norm[tid]);
        row_s[tid] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_n = p.rope_half;
        if (tid < 2u * half_n) {
            uint i = tid < half_n ? tid : tid - half_n;
            float2 r = q4o_rope_pair(row_s[i], row_s[i + half_n], pos, inv_freq[i]);
            y = tid < half_n ? r.x : r.y;
        }
        if (is_q) {
            q_out[(t * p.n_heads + which) * Q4O_QSA_HD + tid] = y;
        } else {
            uint g = which - p.n_heads;
            ulong off = (ulong(g) * ulong(p.cap) + ulong(pos)) * Q4O_QSA_HD + tid;
            k_cache[off] = half(y);
            v_cache[off] = half(vin[t * p.v_stride + g * Q4O_QSA_HD + tid]);
        }
        return;
    }

    // Indexer keys.
    if (p.has_indexer == 0u) {
        return;
    }
    if (tid < Q4O_IDX_HD) {
        k_raw[ulong(pos) * Q4O_IDX_HD + tid] = idx_k[t * p.idx_k_stride + tid];
    }
    if ((pos + 1u) % p.kpool != 0u) {
        return;
    }
    const uint b = pos / p.kpool;
    const uint first = b * p.kpool;
    float mean = 0.0f;
    if (tid < Q4O_IDX_HD) {
        for (uint m = 0u; m < p.kpool; ++m) {
            uint q = first + m;
            float r = q >= p.start_pos ? idx_k[(q - p.start_pos) * p.idx_k_stride + tid]
                                       : k_raw[ulong(q) * Q4O_IDX_HD + tid];
            mean += r;
        }
        mean = mean * (1.0f / float(p.kpool));
    }
    float ss = q4o_tg_sum(tid < Q4O_IDX_HD ? mean * mean : 0.0f, sgid, lane, 8u, scratch);
    float inv = 1.0f / sqrt(ss / float(Q4O_IDX_HD) + p.eps);
    float y = 0.0f;
    if (tid < Q4O_IDX_HD) {
        y = (mean * inv) * idx_k_norm[tid];
        row_s[tid] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_n = p.rope_half;
    if (tid < 2u * half_n) {
        uint i = tid < half_n ? tid : tid - half_n;
        float2 r = q4o_rope_pair(row_s[i], row_s[i + half_n], first, inv_freq[i]);
        y = tid < half_n ? r.x : r.y;
    }
    if (tid < Q4O_IDX_HD) {
        k_pool[ulong(b) * Q4O_IDX_HD + tid] = y;
    }
}

// ---------------------------------------------------------------------------
// QSA attention. Token t attends to positions 0..=start_pos+t (dense) or, when use_sel and
// L = start_pos+t+1 >= sparse_min_len, to the indexer selection sel[t]. Keys are split into
// fixed ranges of split_keys (a multiple of 32) that depend only on L, so a verify token matches
// the decode of the same position bit for bit. Grid (max_splits, n_kv, n_tok), 256 threads: the
// 8 simdgroups are the 8 query heads of kv head g; lane l holds dims [8l, 8l+8).
// A token with a single split writes attn_out = (acc / l) * sigmoid(gate) directly; otherwise it
// writes (acc, m, l) partials for q4o_qsa_attn_merge.
//
// sel layout per token (sel_stride u32): [0] n_blocks, [1] tail_start, [2] tail_len, [3] unused,
// [4 .. 4 + n_blocks) selected block ids, ascending.
// ---------------------------------------------------------------------------

struct Q4oAttnParams {
    uint n_tok;
    uint start_pos;
    uint cap;
    uint split_keys;
    uint max_splits;
    uint n_heads;       // 16
    uint n_kv;          // 2
    uint qg_stride;     // 8192
    uint out_stride;    // 4096
    uint use_sel;
    uint sparse_min_len;// 2052
    uint sel_stride;
    uint kpool;         // 4
    float scale;        // 1/16
    uint only_sparse;   // q4o_qsa_attn: skip dense tokens (the tiled prefill kernel did them)
    uint _pad1;
};

inline uint q4o_attn_n_keys(constant Q4oAttnParams& p, device const uint* sel, uint t, thread bool& sparse) {
    uint L = p.start_pos + t + 1u;
    sparse = p.use_sel != 0u && L >= p.sparse_min_len;
    if (sparse) {
        device const uint* st = sel + t * p.sel_stride;
        return st[0] * p.kpool + st[2];
    }
    return L;
}

inline uint q4o_attn_key_pos(constant Q4oAttnParams& p, device const uint* st, bool sparse, uint vk) {
    if (!sparse) {
        return vk;
    }
    uint nb = st[0] * p.kpool;
    if (vk < nb) {
        return st[4u + vk / p.kpool] * p.kpool + vk % p.kpool;
    }
    return st[1] + (vk - nb);
}

// U keys per step: the K and V rows of U keys are loaded before any of them is used, so U
// loads are in flight instead of one. Every key's arithmetic and the key order are those of
// U = 1, so the result has the same bits for every U.
template <uint U>
inline void q4o_qsa_attn_body(
    device const float* q, device const float* qg, device const half* k_cache,
    device const half* v_cache, device const uint* sel, device float* part, device float* out,
    constant Q4oAttnParams& p, uint3 tg, uint sgid, uint lane)
{
    const uint split = tg.x, g = tg.y, t = tg.z;
    if (t >= p.n_tok) {
        return;
    }
    bool sparse;
    const uint n_keys = q4o_attn_n_keys(p, sel, t, sparse);
    const uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (split >= n_splits || (p.only_sparse != 0u && !sparse)) {
        return;
    }
    device const uint* st = sel + t * p.sel_stride;
    const uint group = p.n_heads / p.n_kv;
    const uint h = g * group + sgid;
    if (sgid >= group) {
        return;
    }

    float qv[8];
    {
        device const float* qr = q + (t * p.n_heads + h) * Q4O_QSA_HD + lane * 8u;
        float4 a = *(device const float4*)qr;
        float4 b = *(device const float4*)(qr + 4);
        qv[0] = a.x; qv[1] = a.y; qv[2] = a.z; qv[3] = a.w;
        qv[4] = b.x; qv[5] = b.y; qv[6] = b.z; qv[7] = b.w;
    }
    float acc[8];
    for (uint e = 0u; e < 8u; ++e) {
        acc[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    device const half* kbase = k_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;
    device const half* vbase = v_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;

    const uint k_begin = split * p.split_keys;
    const uint k_end = min(k_begin + p.split_keys, n_keys);
    for (uint kb = k_begin; kb < k_end; kb += 32u) {
        const uint nk = min(32u, k_end - kb);
        float my_s = -INFINITY;
        uint my_pos = 0u;
        for (uint k0u = 0u; k0u < nk; k0u += U) {
            half4 ka[U], kb2[U];
            uint pu[U];
            for (uint u = 0u; u < U; ++u) {
                uint kk = min(k0u + u, nk - 1u);
                pu[u] = q4o_attn_key_pos(p, st, sparse, kb + kk);
                device const half4* kr = (device const half4*)(kbase + ulong(pu[u]) * Q4O_QSA_HD);
                ka[u] = kr[0];
                kb2[u] = kr[1];
            }
            for (uint u = 0u; u < U; ++u) {
                uint kk = k0u + u;
                if (kk >= nk) {
                    break;
                }
                float4 k0 = float4(ka[u]);
                float4 k1 = float4(kb2[u]);
                float part_s = qv[0] * k0.x;
                part_s += qv[1] * k0.y;
                part_s += qv[2] * k0.z;
                part_s += qv[3] * k0.w;
                part_s += qv[4] * k1.x;
                part_s += qv[5] * k1.y;
                part_s += qv[6] * k1.z;
                part_s += qv[7] * k1.w;
                float s = simd_sum(part_s) * p.scale;
                if (lane == kk) {
                    my_s = s;
                    my_pos = pu[u];
                }
            }
        }
        float m_tile = simd_max(my_s);
        float m_new = max(m, m_tile);
        float pk = lane < nk ? exp(my_s - m_new) : 0.0f;
        float corr = exp(m - m_new);
        l = l * corr + simd_sum(pk);
        for (uint e = 0u; e < 8u; ++e) {
            acc[e] = acc[e] * corr;
        }
        for (uint k0u = 0u; k0u < nk; k0u += U) {
            half4 va[U], vb2[U];
            float wu[U];
            for (uint u = 0u; u < U; ++u) {
                uint kk = min(k0u + u, nk - 1u);
                wu[u] = simd_shuffle(pk, ushort(kk));
                uint pos = simd_shuffle(my_pos, ushort(kk));
                device const half4* vr = (device const half4*)(vbase + ulong(pos) * Q4O_QSA_HD);
                va[u] = vr[0];
                vb2[u] = vr[1];
            }
            for (uint u = 0u; u < U; ++u) {
            if (k0u + u >= nk) {
                break;
            }
            float w = wu[u];
            float4 v0 = float4(va[u]);
            float4 v1 = float4(vb2[u]);
            acc[0] += w * v0.x;
            acc[1] += w * v0.y;
            acc[2] += w * v0.z;
            acc[3] += w * v0.w;
            acc[4] += w * v1.x;
            acc[5] += w * v1.y;
            acc[6] += w * v1.z;
            acc[7] += w * v1.w;
            }
        }
        m = m_new;
    }

    if (n_splits == 1u) {
        device const float* gr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + lane * 8u;
        device float* orow = out + t * p.out_stride + h * Q4O_QSA_HD + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            orow[e] = (acc[e] / l) * q4o_sigmoid(gr[e]);
        }
        return;
    }
    const ulong pidx = (ulong(t) * p.max_splits + split) * p.n_heads + h;
    device float* pa = part + pidx * Q4O_QSA_HD + lane * 8u;
    for (uint e = 0u; e < 8u; ++e) {
        pa[e] = acc[e];
    }
    if (lane == 0u) {
        device float* pml = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD + pidx * 2u;
        pml[0] = m;
        pml[1] = l;
    }
}

#define Q4O_ATTN_KERNEL(NAME, U)                                                                   \
    kernel void NAME(                                                                              \
        device const float* q [[buffer(0)]], device const float* qg [[buffer(1)]],                 \
        device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],        \
        device const uint* sel [[buffer(4)]], device float* part [[buffer(5)]],                    \
        device float* out [[buffer(6)]], constant Q4oAttnParams& p [[buffer(7)]],                  \
        uint3 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],   \
        uint lane [[thread_index_in_simdgroup]])                                                   \
    {                                                                                              \
        q4o_qsa_attn_body<U>(q, qg, k_cache, v_cache, sel, part, out, p, tg, sgid, lane);          \
    }
Q4O_ATTN_KERNEL(q4o_qsa_attn, 1u)
Q4O_ATTN_KERNEL(q4o_qsa_attn_u4, 4u)

// Decode attention with one key per lane for the scores: lane j of a simdgroup (query head h)
// takes the full 256-dim dot of key kb + j against q (held in threadgroup memory), so a chunk of
// 32 keys needs no cross-lane reduction per key. The value pass keeps 8 dims per lane, reads each
// key's weight and position from threadgroup memory and loads the values of 8 keys before using
// any of them; the sums still run in key order. Same grid, splits and outputs as q4o_qsa_attn;
// the score sums run in another order, so the bits differ from it. Each token's result depends
// only on its own keys and split, so token t of an n-token window matches a 1-token call.
kernel void q4o_qsa_attn_lpk(
    device const float* q [[buffer(0)]],
    device const float* qg [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device const uint* sel [[buffer(4)]],
    device float* part [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Q4oAttnParams& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 q_s[8][64];
    threadgroup float w_s[8][32];
    threadgroup uint pos_s[8][32];
    const uint split = tg.x, g = tg.y, t = tg.z;
    if (t >= p.n_tok) {
        return;
    }
    bool sparse;
    const uint n_keys = q4o_attn_n_keys(p, sel, t, sparse);
    const uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (split >= n_splits || (p.only_sparse != 0u && !sparse)) {
        return;
    }
    device const uint* st = sel + t * p.sel_stride;
    const uint group = p.n_heads / p.n_kv;
    const uint h = g * group + sgid;
    if (sgid >= group) {
        return;
    }
    {
        device const float4* qr = (device const float4*)(q + (t * p.n_heads + h) * Q4O_QSA_HD);
        q_s[sgid][lane] = qr[lane];
        q_s[sgid][lane + 32u] = qr[lane + 32u];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float acc[8];
    for (uint e = 0u; e < 8u; ++e) {
        acc[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    device const half* kbase = k_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD;
    device const half* vbase = v_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;
    const uint k_begin = split * p.split_keys;
    const uint k_end = min(k_begin + p.split_keys, n_keys);
    for (uint kb = k_begin; kb < k_end; kb += 32u) {
        const uint nk = min(32u, k_end - kb);
        const bool valid = lane < nk;
        uint pos = q4o_attn_key_pos(p, st, sparse, kb + min(lane, nk - 1u));
        device const half4* kr = (device const half4*)(kbase + ulong(pos) * Q4O_QSA_HD);
        float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint i = 0u; i < 64u; i += 4u) {
            a0 = fma(float4(kr[i]), q_s[sgid][i], a0);
            a1 = fma(float4(kr[i + 1u]), q_s[sgid][i + 1u], a1);
            a2 = fma(float4(kr[i + 2u]), q_s[sgid][i + 2u], a2);
            a3 = fma(float4(kr[i + 3u]), q_s[sgid][i + 3u], a3);
        }
        float4 a = (a0 + a1) + (a2 + a3);
        float s = valid ? ((a.x + a.y) + (a.z + a.w)) * p.scale : -INFINITY;
        float m_tile = simd_max(s);
        float m_new = max(m, m_tile);
        float pk = valid ? exp(s - m_new) : 0.0f;
        float corr = exp(m - m_new);
        l = l * corr + simd_sum(pk);
        for (uint e = 0u; e < 8u; ++e) {
            acc[e] = acc[e] * corr;
        }
        w_s[sgid][lane] = pk;
        pos_s[sgid][lane] = pos;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u; k0 < nk; k0 += 8u) {
            half4 vh[8][2];
            for (uint u = 0u; u < 8u; ++u) {
                uint kk = min(k0 + u, nk - 1u);
                device const half4* vr = (device const half4*)(vbase + ulong(pos_s[sgid][kk]) * Q4O_QSA_HD);
                vh[u][0] = vr[0];
                vh[u][1] = vr[1];
            }
            for (uint u = 0u; u < 8u; ++u) {
                if (k0 + u < nk) {
                    float w = w_s[sgid][k0 + u];
                    float4 v0 = float4(vh[u][0]);
                    float4 v1 = float4(vh[u][1]);
                    acc[0] += w * v0.x;
                    acc[1] += w * v0.y;
                    acc[2] += w * v0.z;
                    acc[3] += w * v0.w;
                    acc[4] += w * v1.x;
                    acc[5] += w * v1.y;
                    acc[6] += w * v1.z;
                    acc[7] += w * v1.w;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        m = m_new;
    }

    if (n_splits == 1u) {
        device const float* gr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + lane * 8u;
        device float* orow = out + t * p.out_stride + h * Q4O_QSA_HD + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            orow[e] = (acc[e] / l) * q4o_sigmoid(gr[e]);
        }
        return;
    }
    const ulong pidx = (ulong(t) * p.max_splits + split) * p.n_heads + h;
    device float* pa = part + pidx * Q4O_QSA_HD + lane * 8u;
    for (uint e = 0u; e < 8u; ++e) {
        pa[e] = acc[e];
    }
    if (lane == 0u) {
        device float* pml = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD + pidx * 2u;
        pml[0] = m;
        pml[1] = l;
    }
}

// Dense causal prefill attention, 4 query tokens per threadgroup: each K/V row is loaded once
// for the 4 tokens. Tokens that use the indexer selection (L >= sparse_min_len when use_sel) are
// skipped here and done by q4o_qsa_attn with only_sparse. One split per token, so the result can
// differ in the last bits from the split decode form; prefill is never compared bitwise with it.
// Grid (ceil(n_tok / 4), n_kv), 256 threads (8 simdgroups = the 8 query heads of kv head g).
#define Q4O_PF_QT 4u

kernel void q4o_qsa_attn_prefill(
    device const float* q [[buffer(0)]],
    device const float* qg [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q4oAttnParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.y;
    const uint t0 = tg.x * Q4O_PF_QT;
    if (t0 >= p.n_tok) {
        return;
    }
    const uint group = p.n_heads / p.n_kv;
    if (sgid >= group) {
        return;
    }
    const uint h = g * group + sgid;
    const uint nt = min(Q4O_PF_QT, p.n_tok - t0);
    bool active[Q4O_PF_QT];
    uint pos_t[Q4O_PF_QT];
    uint key_end = 0u;
    float qv[Q4O_PF_QT][8];
    float acc[Q4O_PF_QT][8];
    float m[Q4O_PF_QT], l[Q4O_PF_QT];
    for (uint i = 0u; i < Q4O_PF_QT; ++i) {
        uint t = t0 + i;
        pos_t[i] = p.start_pos + t;
        uint L = pos_t[i] + 1u;
        active[i] = i < nt && !(p.use_sel != 0u && L >= p.sparse_min_len);
        if (active[i]) {
            key_end = max(key_end, L);
        }
        m[i] = -INFINITY;
        l[i] = 0.0f;
        for (uint e = 0u; e < 8u; ++e) {
            acc[i][e] = 0.0f;
            qv[i][e] = 0.0f;
        }
        if (active[i]) {
            device const float* qr = q + (t * p.n_heads + h) * Q4O_QSA_HD + lane * 8u;
            for (uint e = 0u; e < 8u; ++e) {
                qv[i][e] = qr[e];
            }
        }
    }
    if (key_end == 0u) {
        return;
    }
    device const half* kbase = k_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;
    device const half* vbase = v_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;

    for (uint kb = 0u; kb < key_end; kb += 32u) {
        const uint nk = min(32u, key_end - kb);
        float my_s[Q4O_PF_QT];
        for (uint i = 0u; i < Q4O_PF_QT; ++i) {
            my_s[i] = -INFINITY;
        }
        for (uint kk = 0u; kk < nk; ++kk) {
            const uint pos = kb + kk;
            device const half4* kr = (device const half4*)(kbase + ulong(pos) * Q4O_QSA_HD);
            float4 k0 = float4(kr[0]);
            float4 k1 = float4(kr[1]);
            for (uint i = 0u; i < Q4O_PF_QT; ++i) {
                float ps = qv[i][0] * k0.x;
                ps += qv[i][1] * k0.y;
                ps += qv[i][2] * k0.z;
                ps += qv[i][3] * k0.w;
                ps += qv[i][4] * k1.x;
                ps += qv[i][5] * k1.y;
                ps += qv[i][6] * k1.z;
                ps += qv[i][7] * k1.w;
                float s = simd_sum(ps) * p.scale;
                if (lane == kk && active[i] && pos <= pos_t[i]) {
                    my_s[i] = s;
                }
            }
        }
        float pk[Q4O_PF_QT];
        for (uint i = 0u; i < Q4O_PF_QT; ++i) {
            float m_new = max(m[i], simd_max(my_s[i]));
            pk[i] = (lane < nk && my_s[i] != -INFINITY) ? exp(my_s[i] - m_new) : 0.0f;
            float corr = m_new == -INFINITY ? 1.0f : exp(m[i] - m_new);
            l[i] = l[i] * corr + simd_sum(pk[i]);
            for (uint e = 0u; e < 8u; ++e) {
                acc[i][e] = acc[i][e] * corr;
            }
            m[i] = m_new;
        }
        for (uint kk = 0u; kk < nk; ++kk) {
            device const half4* vr = (device const half4*)(vbase + ulong(kb + kk) * Q4O_QSA_HD);
            float4 v0 = float4(vr[0]);
            float4 v1 = float4(vr[1]);
            for (uint i = 0u; i < Q4O_PF_QT; ++i) {
                float w = simd_shuffle(pk[i], ushort(kk));
                acc[i][0] += w * v0.x;
                acc[i][1] += w * v0.y;
                acc[i][2] += w * v0.z;
                acc[i][3] += w * v0.w;
                acc[i][4] += w * v1.x;
                acc[i][5] += w * v1.y;
                acc[i][6] += w * v1.z;
                acc[i][7] += w * v1.w;
            }
        }
    }
    for (uint i = 0u; i < Q4O_PF_QT; ++i) {
        if (!active[i]) {
            continue;
        }
        uint t = t0 + i;
        device const float* gr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + lane * 8u;
        device float* orow = out + t * p.out_stride + h * Q4O_QSA_HD + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            orow[e] = (acc[i][e] / l[i]) * q4o_sigmoid(gr[e]);
        }
    }
}

// Merge split partials in split order. Grid (n_heads, n_tok), 256 threads (one per dim).
kernel void q4o_qsa_attn_merge(
    device const float* qg [[buffer(0)]],
    device const uint* sel [[buffer(1)]],
    device const float* part [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Q4oAttnParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x, t = tg.y;
    if (t >= p.n_tok || h >= p.n_heads) {
        return;
    }
    bool sparse;
    const uint n_keys = q4o_attn_n_keys(p, sel, t, sparse);
    const uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (n_splits <= 1u) {
        return;
    }
    device const float* pml = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD;
    const ulong base = ulong(t) * p.max_splits * p.n_heads + h;
    float M = -INFINITY;
    for (uint s = 0u; s < n_splits; ++s) {
        M = max(M, pml[(base + s * p.n_heads) * 2u]);
    }
    float acc = 0.0f, l = 0.0f;
    for (uint s = 0u; s < n_splits; ++s) {
        ulong idx = base + s * p.n_heads;
        float w = exp(pml[idx * 2u] - M);
        float a = part[idx * Q4O_QSA_HD + tid] * w;
        float lw = pml[idx * 2u + 1u] * w;
        if (s == 0u) {
            acc = a;
            l = lw;
        } else {
            acc += a;
            l += lw;
        }
    }
    float gate = qg[t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + tid];
    out[t * p.out_stride + h * Q4O_QSA_HD + tid] = (acc / l) * q4o_sigmoid(gate);
}

// ---------------------------------------------------------------------------
// Lightning indexer. Active for token t only when L = start_pos + t + 1 >= sparse_min_len.
// Scores: score[b] = scale * sum_h max(0, q_h . k_pool[b]) for b < L / kpool, with q_h the
// RMSNorm'd and roped indexer query. Grid (ceil(max_blocks / 256), n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oIndexerParams {
    uint n_tok;
    uint start_pos;
    uint n_heads;       // 4
    uint rope_half;     // 32
    uint idx_q_stride;  // 512
    uint score_stride;  // floats per token
    uint sel_stride;    // u32 per token
    uint sparse_min_len;// 2052
    uint top_blocks;    // 512
    uint kpool;         // 4
    float eps;
    float scale;        // 1 / sqrt(128)
};

kernel void q4o_indexer_score(
    device const float* idx_q [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const float* k_pool [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant Q4oIndexerParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q_s[4 * Q4O_IDX_HD];
    const uint t = tg.y;
    if (t >= p.n_tok) {
        return;
    }
    const uint pos = p.start_pos + t;
    const uint L = pos + 1u;
    if (L < p.sparse_min_len) {
        return;
    }
    const uint n_blocks = L / p.kpool;
    if (tg.x * 256u >= n_blocks) {
        return;
    }
    if (sgid < p.n_heads) {
        float4 x = *(device const float4*)(idx_q + t * p.idx_q_stride + sgid * Q4O_IDX_HD + lane * 4u);
        float ss = x.x * x.x;
        ss += x.y * x.y;
        ss += x.z * x.z;
        ss += x.w * x.w;
        ss = simd_sum(ss);
        float inv = 1.0f / sqrt(ss / float(Q4O_IDX_HD) + p.eps);
        float4 w = *(device const float4*)(q_norm + lane * 4u);
        *(threadgroup float4*)(q_s + sgid * Q4O_IDX_HD + lane * 4u) = (x * inv) * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 rot = float2(0.0f);
    const uint hr = tid / p.rope_half, ir = tid % p.rope_half;
    const bool do_rope = hr < p.n_heads;
    if (do_rope) {
        threadgroup float* qh = q_s + hr * Q4O_IDX_HD;
        rot = q4o_rope_pair(qh[ir], qh[ir + p.rope_half], pos, inv_freq[ir]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (do_rope) {
        threadgroup float* qh = q_s + hr * Q4O_IDX_HD;
        qh[ir] = rot.x;
        qh[ir + p.rope_half] = rot.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tg.x * 256u + tid;
    if (b >= n_blocks) {
        return;
    }
    device const float4* kp = (device const float4*)(k_pool + ulong(b) * Q4O_IDX_HD);
    float sum_relu = 0.0f;
    for (uint hh = 0u; hh < p.n_heads; ++hh) {
        threadgroup const float4* qh = (threadgroup const float4*)(q_s + hh * Q4O_IDX_HD);
        float dot = 0.0f;
        for (uint i = 0u; i < Q4O_IDX_HD / 4u; ++i) {
            float4 kv = kp[i];
            float4 qv = qh[i];
            dot += qv.x * kv.x;
            dot += qv.y * kv.y;
            dot += qv.z * kv.z;
            dot += qv.w * kv.w;
        }
        if (dot > 0.0f) {
            sum_relu += dot;
        }
    }
    scores[ulong(t) * p.score_stride + b] = sum_relu * p.scale;
}

// Top-k blocks per token: radix select (4 passes of 8 bits over the f32 bits; scores are >= 0
// so the bits order like the values), then an ordered compaction that keeps every block above
// the threshold and the lowest-id blocks equal to it. Grid (n_tok), 1024 threads.
kernel void q4o_indexer_select(
    device const float* scores [[buffer(0)]],
    device uint* sel [[buffer(1)]],
    constant Q4oIndexerParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint n_threads [[threads_per_threadgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_state[2];
    threadgroup uint scan_scratch[32];
    if (t >= p.n_tok) {
        return;
    }
    const uint L = p.start_pos + t + 1u;
    if (L < p.sparse_min_len) {
        return;
    }
    const uint n = L / p.kpool;
    const uint n_sg = n_threads / 32u;
    device const uint* su = (device const uint*)(scores + ulong(t) * p.score_stride);
    device uint* st = sel + ulong(t) * p.sel_stride;
    const uint top = min(p.top_blocks, n);

    uint prefix = 0u, mask = 0u, krem = top;
    for (int pass = 3; pass >= 0; --pass) {
        const uint shift = uint(pass) * 8u;
        for (uint i = tid; i < 256u; i += n_threads) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < n; b += n_threads) {
            uint u = su[b];
            if ((u & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint above = 0u, dsel = 0u;
            for (int dg = 255; dg >= 0; --dg) {
                uint c = atomic_load_explicit(&hist[dg], memory_order_relaxed);
                if (above + c >= krem) {
                    dsel = uint(dg);
                    break;
                }
                above += c;
            }
            shared_state[0] = prefix | (dsel << shift);
            shared_state[1] = krem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = shared_state[0];
        krem = shared_state[1];
        mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint eq_base = 0u, out_base = 0u;
    for (uint c0 = 0u; c0 < n; c0 += n_threads) {
        const uint b = c0 + tid;
        const uint u = b < n ? su[b] : 0u;
        const bool gt = b < n && u > prefix;
        const bool eq = b < n && u == prefix;
        uint eq_total;
        uint eq_rank = q4o_tg_excl_scan(eq ? 1u : 0u, sgid, lane, n_sg, scan_scratch, eq_total);
        const bool take = gt || (eq && eq_base + eq_rank < krem);
        uint take_total;
        uint out_rank = q4o_tg_excl_scan(take ? 1u : 0u, sgid, lane, n_sg, scan_scratch, take_total);
        if (take) {
            st[4u + out_base + out_rank] = b;
        }
        eq_base += eq_total;
        out_base += take_total;
    }
    if (tid == 0u) {
        st[0] = out_base;
        st[1] = n * p.kpool;
        st[2] = L - n * p.kpool;
        st[3] = 0u;
    }
}

// ---------------------------------------------------------------------------
// MoE router from precomputed logits: softmax, top-k by probability (ties to the lower id),
// w = p / max(sum of the top-k p in rank order, renorm_eps). Grid (n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oRouterParams {
    uint n_tok;
    uint n_exp;          // <= 256
    uint top_k;          // 8
    uint logit_stride;
    uint out_stride;     // ids / weights per token
    float renorm_eps;    // 2^-14
    uint _pad0;
    uint _pad1;
};

kernel void q4o_router_topk(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant Q4oRouterParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    threadgroup float best_v[8];
    threadgroup uint best_i[8];
    threadgroup uint win_i[1];
    threadgroup float top_p[32];
    threadgroup uint top_id[32];
    if (t >= p.n_tok) {
        return;
    }
    const bool valid = tid < p.n_exp;
    const float x = valid ? logits[t * p.logit_stride + tid] : -INFINITY;
    float mx = simd_max(x);
    if (lane == 0u) {
        scratch[sgid] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = scratch[0];
    for (uint i = 1u; i < 8u; ++i) {
        mx = max(mx, scratch[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = valid ? exp(x - mx) : 0.0f;
    float sum = q4o_tg_sum(e, sgid, lane, 8u, scratch);
    float pr = valid ? e * (1.0f / sum) : -1.0f;

    bool taken = !valid;
    for (uint k = 0u; k < p.top_k; ++k) {
        float v = taken ? -1.0f : pr;
        float sv = simd_max(v);
        uint si = simd_min(v == sv ? tid : 0xFFFFFFFFu);
        if (lane == 0u) {
            best_v[sgid] = sv;
            best_i[sgid] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = best_v[0];
            uint bi = best_i[0];
            for (uint i = 1u; i < 8u; ++i) {
                if (best_v[i] > bv || (best_v[i] == bv && best_i[i] < bi)) {
                    bv = best_v[i];
                    bi = best_i[i];
                }
            }
            win_i[0] = bi;
            top_p[k] = bv;
            top_id[k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win_i[0]) {
            taken = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float s = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            s += top_p[k];
        }
        float denom = max(s, p.renorm_eps);
        for (uint k = 0u; k < p.top_k; ++k) {
            ids[t * p.out_stride + k] = top_id[k];
            weights[t * p.out_stride + k] = top_p[k] / denom;
        }
    }
}
