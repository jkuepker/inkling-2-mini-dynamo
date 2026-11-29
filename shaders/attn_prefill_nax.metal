// shaders/attn_prefill_nax.metal
// Inkling-2-Mini Chunked Prefill: Prologue, Deferred KV Write, SWA Staging,
// NAX FlashAttention (NSG=6 BQ=32, NSG=12 BQ=64) with rel_mode=1 on-the-fly rank-16 rel-pos,
// Paged Full KV zero-copy reads, WHT-128 KV support, and opt-in --int8-qk NAX w/ sink_eff!
// Compiled with -std=metal4.0 -ffast-math by CMake -> MUST use `precise::*` on math & explicit
// masks before exp2 to guarantee zero -ffast-math NaNs or precision regressions.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

namespace ap_util {

constant constexpr float LOG2E = 1.4426950408889634f;
constant constexpr float INV_SQRT_128 = 0.08838834764831845f;

struct AttnPrefillParams {
    uint  T;
    uint  H;
    uint  Hk;
    uint  Dh;
    uint  d_rel;
    uint  E_rel;
    uint  window;
    uint  ring_cap;
    uint  page_tokens;
    uint  conv_rr;
    uint  pos0;
    uint  flags;      // bit0: is_full_visit, bit1: int8_qk, bit2: rel_on_the_fly, bit3: kv_is_ring,
                      // bit4: stage_kv (k_stage/v_stage active), bit5: prep_k_pass1, bit6: has_hot_slab
    uint  kv_dtype;   // 0=BF16, 1=Q8_B32, 2=WHT_KQ8B16_VQ8B32, 3=WHT_KQ8B16_VQ4B32
    uint  n_kv_stage;
    uint  kbase;
    uint  lo_vis;
    uint  num_kt;
    uint  tau_floor;
    float qk_clip;
    float rel_clip;
    float eps;
    float src_eps;
    float scale;
    float cscale;
    float tau_alpha;
    uint  nq_stride;
    uint  pkv_stride;
    uint  n_red_splits;
};

inline float bf2f(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline ushort f2bf_u(float x) {
    return as_type<ushort>(bfloat(x));
}

inline float4 ld_bf4(device const ushort* ptr) {
    const uint2 packed = *(device const uint2*)ptr;
    return float4(as_type<bfloat4>(packed));
}

inline void st_bf4(device ushort* ptr, float4 v) {
    *(device uint2*)ptr = as_type<uint2>(bfloat4(v));
}

inline float4 wht128_sg(float4 v, uint lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    for (uint off = 1u; off <= 16u; off <<= 1u) {
        const float p0 = simd_shuffle_xor(v[0], ushort(off));
        const float p1 = simd_shuffle_xor(v[1], ushort(off));
        const float p2 = simd_shuffle_xor(v[2], ushort(off));
        const float p3 = simd_shuffle_xor(v[3], ushort(off));
        if ((lane & off) != 0u) {
            v[0] = p0 - v[0];
            v[1] = p1 - v[1];
            v[2] = p2 - v[2];
            v[3] = p3 - v[3];
        } else {
            v[0] = v[0] + p0;
            v[1] = v[1] + p1;
            v[2] = v[2] + p2;
            v[3] = v[3] + p3;
        }
    }
    return v * INV_SQRT_128;
}

inline bool kv_uses_wht(uint kv_dtype) {
    return kv_dtype == 2u || kv_dtype == 3u;
}

inline ulong kv_row_index(uint pos, uint kvh, constant AttnPrefillParams& p,
                          device const int* page_table) {
    if ((p.flags & 8u) == 0u) {
        const uint pg  = uint(page_table[(p.page_tokens == 256u) ? (pos >> 8u) : (pos / p.page_tokens)]);
        const uint tok = (p.page_tokens == 256u) ? (pos & 255u) : (pos % p.page_tokens);
        return (ulong(pg) * p.Hk + kvh) * p.page_tokens + tok;
    }
    return ulong(kvh) * p.ring_cap + (pos % p.ring_cap);
}

inline ulong hot_row_offset(uint slot, uint is_v, uint kvh, uint Hk, uint Dh) {
    return ((ulong(slot) * 2u + is_v) * Hk + kvh) * Dh;
}

inline void quant_store_q8(float4 v, uint block_sz, ulong row_idx, uint Dh, uint lane,
                           device char* q_out, device half* s_out) {
    float amax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
    amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
    if (block_sz == 32u) {
        amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
    }
    const half hs = half(amax / 127.0f);
    const float fs = float(hs);
    const float inv = (fs > 0.0f) ? precise::divide(1.0f, fs) : 0.0f;
    char4 q4;
    q4[0] = char(clamp(rint(v[0] * inv), -127.0f, 127.0f));
    q4[1] = char(clamp(rint(v[1] * inv), -127.0f, 127.0f));
    q4[2] = char(clamp(rint(v[2] * inv), -127.0f, 127.0f));
    q4[3] = char(clamp(rint(v[3] * inv), -127.0f, 127.0f));
    *(device char4*)(q_out + row_idx * Dh + lane * 4u) = q4;
    const uint lpb = block_sz >> 2u;
    if ((lane & (lpb - 1u)) == 0u) {
        const uint b = (lane * 4u) / block_sz;
        const uint nb = Dh / block_sz;
        s_out[row_idx * nb + b] = hs;
    }
}

inline void quant_store_v_q4(float4 v, ulong row_idx, uint Dh, uint lane,
                             device uchar* q_out, device half* s_out) {
    float amax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
    amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
    const half hs = half(amax / 7.0f);
    const float fs = float(hs);
    const float inv = (fs > 0.0f) ? precise::divide(1.0f, fs) : 0.0f;
    const int n0 = int(clamp(rint(v[0] * inv), -8.0f, 7.0f)) + 8;
    const int n1 = int(clamp(rint(v[1] * inv), -8.0f, 7.0f)) + 8;
    const int n2 = int(clamp(rint(v[2] * inv), -8.0f, 7.0f)) + 8;
    const int n3 = int(clamp(rint(v[3] * inv), -8.0f, 7.0f)) + 8;
    uchar2 packed;
    packed[0] = uchar((n0 & 15) | ((n1 & 15) << 4));
    packed[1] = uchar((n2 & 15) | ((n3 & 15) << 4));
    *(device uchar2*)(q_out + row_idx * (Dh >> 1u) + lane * 2u) = packed;
    if ((lane & 7u) == 0u) {
        s_out[row_idx * (Dh >> 5u) + (lane >> 3u)] = hs;
    }
}

// Load unrotated BF16-domain (K, V) at history/chunk position `pos` (4 elems/lane).
// Automatically decodes Q8/Q4 and applies self-inverse WHT-128 on quantized WHT K rows!
inline void load_kv_unrotated_row(uint pos, uint kvh, uint lane, uint hot_ref_N,
                                  constant AttnPrefillParams& p,
                                  device const ushort* kv_cache_k,
                                  device const ushort* kv_cache_v,
                                  device const half*   kv_scales_k,
                                  device const half*   kv_scales_v,
                                  device const ushort* kv_hot_bf16,
                                  device const int*    page_table,
                                  device const ushort* k_proc,
                                  device const ushort* v_proc,
                                  thread float4& out_k,
                                  thread float4& out_v) {
    const uint d4 = lane * 4u;
    if (pos >= p.pos0) {
        const uint T_pad = (p.T + 31u) & ~31u;
        const ulong off = (ulong(kvh) * T_pad + (pos - p.pos0)) * p.Dh + d4;
        out_k = ld_bf4(k_proc + off);
        out_v = ld_bf4(v_proc + off);
        return;
    }
    if (p.kv_dtype == 0u) {
        const ulong row = kv_row_index(pos, kvh, p, page_table);
        out_k = ld_bf4(kv_cache_k + row * p.Dh + d4);
        out_v = ld_bf4(kv_cache_v + row * p.Dh + d4);
        return;
    }
    if ((p.flags & 64u) != 0u && (pos < 4u || pos + 48u >= hot_ref_N)) {
        const uint slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        out_k = ld_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4);
        out_v = ld_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, p.Dh) + d4);
        return;
    }
    const ulong row = kv_row_index(pos, kvh, p, page_table);
    const uint k_bsz = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb = p.Dh / k_bsz;
    const float sk = float(kv_scales_k[row * k_nb + d4 / k_bsz]);
    const char4 kq = *(device const char4*)((device const char*)kv_cache_k + row * p.Dh + d4);
    float4 kf = float4(kq) * sk;
    if (kv_uses_wht(p.kv_dtype)) {
        kf = wht128_sg(kf, lane); // self-inverse orthogonal H_128 recovers unrotated BF16 domain!
    }
    out_k = kf;

    const uint v_nb = p.Dh >> 5u;
    const float sv = float(kv_scales_v[row * v_nb + (d4 >> 5u)]);
    if (p.kv_dtype == 3u) {
        const uchar2 vp = *(device const uchar2*)((device const uchar*)kv_cache_v + row * (p.Dh >> 1u) + lane * 2u);
        out_v[0] = float(int(vp[0] & 15u) - 8) * sv;
        out_v[1] = float(int(vp[0] >> 4u)  - 8) * sv;
        out_v[2] = float(int(vp[1] & 15u) - 8) * sv;
        out_v[3] = float(int(vp[1] >> 4u)  - 8) * sv;
    } else {
        const char4 vq = *(device const char4*)((device const char*)kv_cache_v + row * p.Dh + d4);
        out_v = float4(vq) * sv;
    }
}

// K-ONLY unrotated BF16-domain loader for `ink_prefill_int8_prep_k` (skips all dead `kv_cache_v` / `v_proc` DRAM reads -> 2x less memory traffic!).
inline float4 load_k_only_row(uint pos, uint kvh, uint lane, uint hot_ref_N,
                              constant AttnPrefillParams& p,
                              device const ushort* kv_cache_k,
                              device const half*   kv_scales_k,
                              device const ushort* kv_hot_bf16,
                              device const int*    page_table,
                              device const ushort* k_proc) {
    const uint d4 = lane * 4u;
    if (pos >= p.pos0) {
        const uint T_pad = (p.T + 31u) & ~31u;
        return ld_bf4(k_proc + (ulong(kvh) * T_pad + (pos - p.pos0)) * p.Dh + d4);
    }
    if (p.kv_dtype == 0u) {
        const ulong row = kv_row_index(pos, kvh, p, page_table);
        return ld_bf4(kv_cache_k + row * p.Dh + d4);
    }
    if ((p.flags & 64u) != 0u && (pos < 4u || pos + 48u >= hot_ref_N)) {
        const uint slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        return ld_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4);
    }
    const ulong row = kv_row_index(pos, kvh, p, page_table);
    const uint k_bsz = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb = p.Dh / k_bsz;
    const float sk = float(kv_scales_k[row * k_nb + d4 / k_bsz]);
    const char4 kq = *(device const char4*)((device const char*)kv_cache_k + row * p.Dh + d4);
    float4 kf = float4(kq) * sk;
    if (kv_uses_wht(p.kv_dtype)) {
        kf = wht128_sg(kf, lane);
    }
    return kf;
}

} // namespace ap_util

// 1. Prefill Prologue (`T > 16`):
// Read-only `conv_ring_k/v` (NO ring write!), static/dyn K/V conv, K L2 clip, V unit RMS,
// Q/R scale + L2 clip + log-pos tau, writes head-major zero-padded `q_proc [H, T_pad, 128]`,
// `r_proc [H, T_pad, 16]`, `k_proc [Hk, T_pad, 128]`, `v_proc [Hk, T_pad, 128]`, and optional `rel_buf [T, H, E_rel]`.
// Grid: (H, ceil(T_pad / 8), 1), TG: 256 threads (8 simdgroups = 8x fewer TGs, 0 B SRAM = 100% occupancy).
kernel void ink_prefill_prologue(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* k_raw        [[buffer(2)]],
    device const ushort* v_raw        [[buffer(3)]],
    device const ushort* k_taps       [[buffer(4)]],
    device const ushort* v_taps       [[buffer(5)]],
    device const ushort* q_l2_scale   [[buffer(6)]],
    device const ushort* rel_l2_scale [[buffer(7)]],
    device const ushort* rel_proj_t   [[buffer(8)]],
    device const ushort* k_sconv_w    [[buffer(9)]],
    device const ushort* v_sconv_w    [[buffer(10)]],
    device const ushort* conv_ring_k  [[buffer(11)]],
    device const ushort* conv_ring_v  [[buffer(12)]],
    device ushort*       out_q        [[buffer(13)]],
    device ushort*       out_r        [[buffer(14)]],
    device ushort*       out_k        [[buffer(15)]],
    device ushort*       out_v        [[buffer(16)]],
    device ushort*       out_rel      [[buffer(17)]],
    constant ap_util::AttnPrefillParams& p [[buffer(18)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ap_util;
    const uint h = tg.x;
    const uint t = tg.y * 8u + sg;
    const uint T_pad = (p.T + 31u) & ~31u;
    if (h >= p.H || t >= T_pad) return;

    const uint d4 = lane * 4u;
    if (t >= p.T) {
        if (h < p.Hk) {
            const ulong out_kv_off = (ulong(h) * T_pad + t) * p.Dh + d4;
            st_bf4(out_k + out_kv_off, float4(0.0f));
            st_bf4(out_v + out_kv_off, float4(0.0f));
        }
        st_bf4(out_q + (ulong(h) * T_pad + t) * p.Dh + d4, float4(0.0f));
        if (lane < p.d_rel) {
            out_r[(ulong(h) * T_pad + t) * p.d_rel + lane] = 0u;
        }
        return;
    }

    const uint pos = p.pos0 + t;
    const bool is_full = (p.flags & 1u) != 0u;

    if (h < p.Hk) {
        const uint kvh = h;
        const uint kv_c = p.Hk * p.Dh;
        const uint kvh_off = kvh * p.Dh + d4;
        float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = (ulong(t) * p.Hk + kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) {
                dt_k[l] = bf2f(k_taps[toff + l]);
                dt_v[l] = bf2f(v_taps[toff + l]);
            }
        }
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pos) - int(l);
            float4 xk = float4(0.0f), xv = float4(0.0f);
            if (src_p >= 0) {
                if (uint(src_p) < p.pos0) {
                    const uint rp = uint(src_p) % p.conv_rr;
                    xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                    xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                } else {
                    const uint tr = uint(src_p) - p.pos0;
                    xk = ld_bf4(k_raw + ulong(tr) * p.pkv_stride + kvh_off);
                    xv = ld_bf4(v_raw + ulong(tr) * p.pkv_stride + kvh_off);
                }
            }
            if (l == 0u) {
                k_sum += xk;
                v_sum += xv;
            }
            k_sum = fma(ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]), xk, k_sum);
            v_sum = fma(ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]), xv, v_sum);
        }
        const float4 kc = float4(bfloat4(k_sum * p.cscale));
        const float4 vc = float4(bfloat4(v_sum * p.cscale));
        const float4 k_fin = float4(bfloat4(kc * min(precise::divide(p.qk_clip, precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f)));
        const float4 v_fin = float4(bfloat4(vc * precise::rsqrt(simd_sum(dot(vc, vc)) * precise::divide(1.0f, float(p.Dh)) + p.eps)));

        const ulong out_kv_off = (ulong(kvh) * T_pad + t) * p.Dh + d4;
        st_bf4(out_k + out_kv_off, k_fin);
        st_bf4(out_v + out_kv_off, v_fin);
    }

    const float4 qs4 = ld_bf4(q_raw + ulong(t) * p.nq_stride + h * p.Dh + d4) * ld_bf4(q_l2_scale + h * p.Dh + d4);
    float4 q_fin = float4(bfloat4(qs4 * min(precise::divide(p.qk_clip, precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f)));

    float r_el = 0.0f;
    if (lane < p.d_rel) {
        const uint r_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
        r_el = bf2f(r_raw[ulong(t) * r_stride + h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
    }
    float r_fin = float(bfloat(r_el * min(precise::divide(p.rel_clip, precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f)));

    if (is_full && p.tau_floor > 0u) {
        const float ratio = float(pos + 1u) / float(p.tau_floor);
        if (ratio > 1.0f) {
            const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
            q_fin = float4(bfloat4(q_fin * tau));
            r_fin = float(bfloat(r_fin * tau));
        }
    }

    st_bf4(out_q + (ulong(h) * T_pad + t) * p.Dh + d4, q_fin);
    if (lane < p.d_rel) {
        out_r[(ulong(h) * T_pad + t) * p.d_rel + lane] = f2bf_u(r_fin);
    }

    if ((p.flags & 4u) == 0u) {
        float rv[16];
        for (uint j = 0u; j < 16u; ++j) rv[j] = simd_shuffle(r_fin, ushort(j));
        device ushort* rel_dst = out_rel + (ulong(t) * p.H + h) * p.E_rel;
        for (uint d = lane; d < p.E_rel; d += 32u) {
            device const ushort* rp = rel_proj_t + ulong(d) * p.d_rel;
            float acc = 0.0f;
            for (uint j = 0u; j < p.d_rel; ++j) acc = fma(rv[j], bf2f(rp[j]), acc);
            rel_dst[d] = f2bf_u(acc);
        }
    }
}

// 2. Stage contiguous BF16 KV `[Hk, n_kv_stage, 128]` for SWA ring (and optional BF16 stage)
// starting at `kbase` (`lo_vis & ~31u`).
// Grid: (ceil(n_kv_stage / 4), Hk, 1), TG: 128 threads (4 simdgroups, 1 key/sg).
kernel void ink_prefill_kv_stage(
    device const ushort* kv_cache_k  [[buffer(0)]],
    device const ushort* kv_cache_v  [[buffer(1)]],
    device const half*   kv_scales_k [[buffer(2)]],
    device const half*   kv_scales_v [[buffer(3)]],
    device const ushort* kv_hot_bf16 [[buffer(4)]],
    device const int*    page_table  [[buffer(5)]],
    device const ushort* k_proc      [[buffer(6)]],
    device const ushort* v_proc      [[buffer(7)]],
    device ushort*       k_stage     [[buffer(8)]],
    device ushort*       v_stage     [[buffer(9)]],
    constant ap_util::AttnPrefillParams& p [[buffer(10)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ap_util;
    const uint s = tg.x * 4u + sg;
    const uint kvh = tg.y;
    if (s >= p.n_kv_stage || kvh >= p.Hk) return;

    const uint key_pos = p.kbase + s;
    const uint d4 = lane * 4u;
    const ulong dst_off = (ulong(kvh) * p.n_kv_stage + s) * p.Dh + d4;
    if (key_pos < p.lo_vis || key_pos >= p.pos0 + p.T) {
        st_bf4(k_stage + dst_off, float4(0.0f));
        st_bf4(v_stage + dst_off, float4(0.0f));
        return;
    }
    float4 k4, v4;
    load_kv_unrotated_row(key_pos, kvh, lane, p.pos0, p,
                          kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                          kv_hot_bf16, page_table, k_proc, v_proc, k4, v4);
    st_bf4(k_stage + dst_off, k4);
    st_bf4(v_stage + dst_off, v4);
    (void)tid2;
}

// 3. Deferred KV Cache + Conv Ring + Hot Slab Write (safe for T > 16!).
// Grid: (ceil(T / 4), Hk, 1), TG: 128 threads (4 simdgroups, 1 token/sg).
kernel void ink_prefill_kv_write(
    device const ushort* k_proc      [[buffer(0)]],
    device const ushort* v_proc      [[buffer(1)]],
    device const ushort* k_raw       [[buffer(2)]],
    device const ushort* v_raw       [[buffer(3)]],
    device ushort*       kv_cache_k  [[buffer(4)]],
    device ushort*       kv_cache_v  [[buffer(5)]],
    device half*         kv_scales_k [[buffer(6)]],
    device half*         kv_scales_v [[buffer(7)]],
    device ushort*       kv_hot_bf16 [[buffer(8)]],
    device const int*    page_table  [[buffer(9)]],
    device ushort*       conv_ring_k [[buffer(10)]],
    device ushort*       conv_ring_v [[buffer(11)]],
    constant ap_util::AttnPrefillParams& p [[buffer(12)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ap_util;
    const uint t = tg.x * 4u + sg;
    const uint kvh = tg.y;
    if (t >= p.T || kvh >= p.Hk) return;

    const uint pos = p.pos0 + t;
    const uint d4 = lane * 4u;
    const uint T_pad = (p.T + 31u) & ~31u;
    const ulong src_off = (ulong(kvh) * T_pad + t) * p.Dh + d4;
    const float4 k4 = ld_bf4(k_proc + src_off);
    const float4 v4 = ld_bf4(v_proc + src_off);

    const bool is_ring = (p.flags & 8u) != 0u;
    const uint kv_start = (is_ring && p.T > p.ring_cap) ? (p.T - p.ring_cap) : 0u;
    if (t >= kv_start) {
        const ulong row = kv_row_index(pos, kvh, p, page_table);
        if (p.kv_dtype == 0u) {
            st_bf4(kv_cache_k + row * p.Dh + d4, k4);
            st_bf4(kv_cache_v + row * p.Dh + d4, v4);
        } else {
            if (kv_uses_wht(p.kv_dtype)) {
                quant_store_q8(wht128_sg(k4, lane), 16u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
            } else {
                quant_store_q8(k4, 32u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
            }
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(v4, row, p.Dh, lane, (device uchar*)kv_cache_v, kv_scales_v);
            } else {
                quant_store_q8(v4, 32u, row, p.Dh, lane, (device char*)kv_cache_v, kv_scales_v);
            }
        }
    }

    const uint hot_N = p.pos0 + p.T;
    if ((p.flags & 64u) != 0u && p.kv_dtype != 0u && (pos < 4u || pos + 64u >= hot_N)) {
        const uint slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        st_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4, k4);
        st_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, p.Dh) + d4, v4);
    }

    const uint ring_start = (p.T > p.conv_rr) ? (p.T - p.conv_rr) : 0u;
    if (t >= ring_start) {
        const uint rp = pos % p.conv_rr;
        const uint kv_c = p.Hk * p.Dh;
        const uint kvh_off = kvh * p.Dh + d4;
        st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, ld_bf4(k_raw + ulong(t) * p.pkv_stride + kvh_off));
        st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, ld_bf4(v_raw + ulong(t) * p.pkv_stride + kvh_off));
    }
    (void)tid2;
}

// 4. Turbocharged NAX FlashAttention Prefill (`NSG = 6`, `192` threads/TG, `BQ = 32`, `BK = 32`)
// - Preloads `q_ct` (`[16, 128]` bfloat) and `r_ct` (`[16, 16]` bfloat) ONCE into NAX cooperative registers
// - Keeps `o0..o3` (`4 x [16, 32]` float) in native NAX cooperative registers across the entire `kt` loop
// - Collaborative 192-thread `uint4` load into bank-conflict-free `k_tg[32][136]` + `v_tg[32][136]` (`17.4 KB`)
// - NAX Toeplitz `rel_bias` (`matmul2d(16,32,16)` + `matmul2d(16,16,16)` with clamped `d0 <= E_rel - 48`)
// - Hardware `reduce_rows` all-32-lane online log2 softmax (ZERO `scores_sg` TG SRAM!) + single `p_ct.load(sP)`
// - Optional Z-axis Split-K (`grid.z > 1`) for small-T long-context prefix-cached suffix prefill!
template <uint NSG, bool DUAL_KV, uint WCOLS = 48u>
inline void ink_attn_prefill_nax_fast(
    device const ushort* q_proc,
    device const ushort* r_proc,
    device const ushort* rel_proj_t,
    device const ushort* rel_buf,
    device const ushort* sink,
    device const ushort* gate,
    device const ushort* k_stage,
    device const ushort* v_stage,
    device const ushort* kv_cache_k,
    device const ushort* kv_cache_v,
    device const half*   kv_scales_k,
    device const half*   kv_scales_v,
    device const ushort* kv_hot_bf16,
    device const int*    page_table,
    device const ushort* k_proc,
    device const ushort* v_proc,
    device ushort*       out_gated,
    device float2*       split_ml,
    device float*        split_acc,
    constant ap_util::AttnPrefillParams& p,
    threadgroup bfloat   (*k_tg)[136],
    threadgroup bfloat   (*v_tg)[136],
    threadgroup bfloat   (*work_sg)[16][WCOLS],
    threadgroup float    (*row_m)[16],
    threadgroup float    (*row_l)[16],
    threadgroup float    (*row_fac)[16],
    uint3 tg,
    uint3 grid,
    uint  tid,
    uint  sg,
    uint  lane) {
    using namespace ap_util;
    constexpr uint D = 128u, BK = 32u, PQ = NSG / 3u, BQ = PQ * 16u;
    const uint T = p.T, H = p.H, Hk = p.Hk, E = p.E_rel;
    const uint T_pad = (T + 31u) & ~31u;
    const uint kbase = p.kbase, pos0 = p.pos0, window = p.window;
    const uint G = H / Hk;
    const uint qb = grid.x - 1u - tg.x;
    const uint kvh = tg.y;
    const uint sp = tg.z;
    const uint n_sp = grid.z;
    if (qb * BQ >= T || kvh >= Hk || sp >= n_sp) return;

    const uint hg = sg / PQ, pqs = sg % PQ;
    const uint head = kvh * G + hg;
    const uint qbase = qb * BQ + pqs * 16u;
    const bool sg_live = (hg < G) && (sg < NSG) && (qbase < T);
    const uint row_base = pos0 + qbase;
    const uint kv_end = pos0 + T;
    const uint kv_len = kv_end - kbase;
    const bool is_full = (p.flags & 1u) != 0u;
    const bool rel_otf = (p.flags & 4u) != 0u;
    const bool nax_rel = rel_otf && (E >= 48u) && (p.d_rel == 16u);
    const bool staged  = (p.flags & 16u) != 0u;
    const float c = p.scale * LOG2E;

    const uint first_row = pos0 + qb * BQ;
    const uint last_row = pos0 + min(T, (qb + 1u) * BQ) - 1u;
    const uint klo = (window > 0u && !is_full && first_row + 1u > window)
                       ? (first_row + 1u - window) : 0u;
    const uint kt0_all = (max(klo, kbase) - kbase) / BK;
    const uint kt1_all = (last_row + 1u - kbase + BK - 1u) / BK;
    const uint n_kt_qb = (kt1_all > kt0_all) ? (kt1_all - kt0_all) : 0u;
    const uint per_sp  = (n_kt_qb + n_sp - 1u) / n_sp;
    const uint kt0     = min(kt1_all, kt0_all + sp * per_sp);
    const uint kt1     = min(kt1_all, kt0 + per_sp);

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto rel32_desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply);
    constexpr auto rel16_desc = matmul2d_descriptor(16, 16, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    matmul2d<rel32_desc, execution_simdgroup> rel32_op;
    matmul2d<rel16_desc, execution_simdgroup> rel16_op;

    const uint safe_head = min(head, H - 1u);
    const uint safe_sg   = min(sg, NSG - 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(
        (device bfloat*)(q_proc + ulong(safe_head) * T_pad * D), dextents<int, 2>(int(D), int(T_pad)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tR(
        (device bfloat*)(r_proc + ulong(safe_head) * T_pad * 16u), dextents<int, 2>(16, int(T_pad)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tRel(
        (device bfloat*)rel_proj_t, dextents<int, 2>(16, int(E)));

    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tK_tg(&k_tg[0][0], dextents<int, 2>(136, 32));
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tV_tg(&v_tg[0][0], dextents<int, 2>(136, 32));
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tP_sg(&work_sg[safe_sg][0][0], dextents<int, 2>(int(WCOLS), 16));

    auto q_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto r_ct32 = rel32_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto r_ct16 = rel16_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (sg_live) {
        auto sQ = tQ.template slice<128, 16>(0, int(qbase));
        q_ct.load(sQ);
        if (nax_rel) {
            auto sR = tR.template slice<16, 16>(0, int(qbase));
            r_ct32.load(sR);
            r_ct16.load(sR);
        }
    }

    auto sK_tg = tK_tg.template slice<128, 32>(0, 0);
    auto p_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sV0 = tV_tg.template slice<32, 32>(0, 0);
    auto sV1 = tV_tg.template slice<32, 32>(32, 0);
    auto sV2 = tV_tg.template slice<32, 32>(64, 0);
    auto sV3 = tV_tg.template slice<32, 32>(96, 0);
    auto o0 = pv_op.template get_destination_cooperative_tensor<decltype(p_ct), decltype(sV0), float>();
    auto o1 = o0, o2 = o0, o3 = o0;
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
    }

    // Hoist cooperative_tensor coordinate lookups out of the 512-tile inner loop
    auto s_proto = qk_op.template get_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), float>();
    auto mx_proto = qk_op.template get_row_reduction_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), float>();
    uchar s_tk[16], s_lr[16], o_lr[16], o_dc[16];
    uchar rb0_tk[16], rb0_lr[16], rb1_tk[8], rb1_lr[8];
    uchar mx_lr[4];
    #pragma unroll
    for (uint16_t i = 0; i < s_proto.get_capacity(); ++i) {
        const auto idx = s_proto.get_multidimensional_index(i);
        s_tk[i] = uchar(idx[0]);
        s_lr[i] = uchar(idx[1]);
    }
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        const auto idx = o0.get_multidimensional_index(i);
        o_dc[i] = uchar(idx[0]);
        o_lr[i] = uchar(idx[1]);
    }
    #pragma unroll
    for (uint16_t i = 0; i < mx_proto.get_capacity(); ++i) {
        mx_lr[i] = uchar(mx_proto.get_multidimensional_index(i)[0]);
    }
    if (nax_rel) {
        auto sR0_p = tRel.template slice<16, 32>(0, 0);
        auto sR1_p = tRel.template slice<16, 16>(0, 0);
        auto rb0_p = rel32_op.template get_destination_cooperative_tensor<decltype(r_ct32), decltype(sR0_p), float>();
        auto rb1_p = rel16_op.template get_destination_cooperative_tensor<decltype(r_ct16), decltype(sR1_p), float>();
        #pragma unroll
        for (uint16_t i = 0; i < rb0_p.get_capacity(); ++i) {
            const auto idx = rb0_p.get_multidimensional_index(i);
            rb0_tk[i] = uchar(idx[0]);
            rb0_lr[i] = uchar(idx[1]);
        }
        #pragma unroll
        for (uint16_t i = 0; i < rb1_p.get_capacity(); ++i) {
            const auto idx = rb1_p.get_multidimensional_index(i);
            rb1_tk[i] = uchar(idx[0]);
            rb1_lr[i] = uchar(idx[1]);
        }
    }

    const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : H;
    if (sg_live && lane < 16u) {
        const uint ri = qbase + lane;
        if (n_sp == 1u) {
            row_m[sg][lane] = (ri < T) ? (bf2f(sink[ulong(ri) * sink_stride + head]) * LOG2E) : 0.0f;
            row_l[sg][lane] = 1.0f;
        } else {
            row_m[sg][lane] = -1e30f;
            row_l[sg][lane] = 0.0f;
        }
        row_fac[sg][lane] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto softmax_from_scores = [&](thread decltype(s_proto)& s_ct, uint kpos0, uint n_valid, bool full_tile) -> bool {
        const bool maybe_has_rel = (E > 0u) && (row_base + 15u >= kpos0) && (row_base < kpos0 + 31u + E);
        const bool full_vis_tile = full_tile && (qbase + 15u < T) && (kpos0 + 31u <= row_base) &&
                                   (is_full || window == 0u || (row_base + 15u < kpos0 + window));
        if (full_vis_tile && !maybe_has_rel) {
            #pragma unroll
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) s_ct[i] *= c;
            }
        } else if (maybe_has_rel && nax_rel) {
            const uint d_raw = (row_base > kpos0 + 31u) ? (row_base - (kpos0 + 31u)) : 0u;
            const uint d0 = min(d_raw, E - 48u);
            auto sRel0 = tRel.template slice<16, 32>(0, int(d0));
            auto sRel1 = tRel.template slice<16, 16>(0, int(d0 + 32u));
            auto rb0 = rel32_op.template get_destination_cooperative_tensor<decltype(r_ct32), decltype(sRel0), float>();
            auto rb1 = rel16_op.template get_destination_cooperative_tensor<decltype(r_ct16), decltype(sRel1), float>();
            rel32_op.run(r_ct32, sRel0, rb0);
            rel16_op.run(r_ct16, sRel1, rb1);
            if constexpr (WCOLS >= 48u) {
                #pragma unroll
                for (uint16_t i = 0; i < rb0.get_capacity(); ++i) {
                    if (rb0.is_valid_element(i)) work_sg[sg][rb0_lr[i]][rb0_tk[i]] = bfloat(rb0[i]);
                }
                #pragma unroll
                for (uint16_t i = 0; i < rb1.get_capacity(); ++i) {
                    if (rb1.is_valid_element(i)) work_sg[sg][rb1_lr[i]][32u + uint(rb1_tk[i])] = bfloat(rb1[i]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                    if (s_ct.is_valid_element(i)) {
                        const uint tk = s_tk[i], lr = s_lr[i];
                        const uint ri = qbase + lr, row = pos0 + ri, kpos = kpos0 + tk, dist = row - kpos;
                        const bool vis = full_vis_tile || ((ri < T) && (tk < n_valid) && (kpos <= row) &&
                                                           (is_full || window == 0u || dist < window));
                        if (!vis) {
                            s_ct[i] = -1e30f;
                        } else {
                            float sc = s_ct[i] * c;
                            if (dist < E) sc += float(work_sg[sg][lr][dist - d0]) * LOG2E;
                            s_ct[i] = sc;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                #pragma unroll
                for (uint16_t i = 0; i < rb0.get_capacity(); ++i) {
                    if (rb0.is_valid_element(i)) work_sg[sg][rb0_lr[i]][rb0_tk[i]] = bfloat(rb0[i]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                    if (s_ct.is_valid_element(i)) {
                        const uint tk = s_tk[i], lr = s_lr[i];
                        const uint ri = qbase + lr, row = pos0 + ri, kpos = kpos0 + tk, dist = row - kpos;
                        const bool vis = full_vis_tile || ((ri < T) && (tk < n_valid) && (kpos <= row) &&
                                                           (is_full || window == 0u || dist < window));
                        if (!vis) {
                            s_ct[i] = -1e30f;
                        } else {
                            float sc = s_ct[i] * c;
                            if (dist < E && (dist - d0) < 32u) {
                                sc += float(work_sg[sg][lr][dist - d0]) * LOG2E;
                            }
                            s_ct[i] = sc;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint16_t i = 0; i < rb1.get_capacity(); ++i) {
                    if (rb1.is_valid_element(i)) work_sg[sg][rb1_lr[i]][rb1_tk[i]] = bfloat(rb1[i]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                    if (s_ct.is_valid_element(i)) {
                        const uint tk = s_tk[i], lr = s_lr[i];
                        const uint dist = (row_base + lr) - (kpos0 + tk);
                        if (s_ct[i] > -1e29f && dist < E && (dist - d0) >= 32u) {
                            s_ct[i] += float(work_sg[sg][lr][(dist - d0) - 32u]) * LOG2E;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) {
                    const uint tk = s_tk[i], lr = s_lr[i];
                    const uint ri = qbase + lr, row = pos0 + ri, kpos = kpos0 + tk, dist = row - kpos;
                    const bool vis = full_vis_tile || ((ri < T) && (tk < n_valid) && (kpos <= row) &&
                                                       (is_full || window == 0u || dist < window));
                    float sc = -1e30f;
                    if (vis) {
                        sc = s_ct[i] * c;
                        if (maybe_has_rel && dist < E) {
                            if (rel_otf) {
                                device const ushort* rp = r_proc + (ulong(head) * T_pad + ri) * p.d_rel;
                                device const ushort* rpj = rel_proj_t + ulong(dist) * p.d_rel;
                                float rb = 0.0f;
                                for (uint j = 0u; j < p.d_rel; ++j) rb = fma(bf2f(rp[j]), bf2f(rpj[j]), rb);
                                sc += float(bfloat(rb)) * LOG2E;
                            } else {
                                sc += bf2f(rel_buf[(ulong(ri) * H + head) * E + dist]) * LOG2E;
                            }
                        }
                    }
                    s_ct[i] = sc;
                }
            }
        }

        auto mx_ct = qk_op.template get_row_reduction_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), float>();
        reduce_rows(s_ct, mx_ct, reduction_operation::max, -1e30f);
        bool my_rescaled = false;
        #pragma unroll
        for (uint16_t i = 0; i < mx_ct.get_capacity(); ++i) {
            if (mx_ct.is_valid_element(i)) {
                const uint lr = mx_lr[i];
                const float mx = mx_ct[i];
                if (qbase + lr < T && mx > -1e29f) {
                    const float mo = row_m[sg][lr];
                    if (mx > mo) {
                        row_fac[sg][lr] = (mo > -1e29f) ? exp2(mo - mx) : 0.0f;
                        row_m[sg][lr] = mx;
                        my_rescaled = true;
                    } else {
                        row_fac[sg][lr] = 1.0f;
                    }
                } else {
                    row_fac[sg][lr] = 1.0f;
                }
            }
        }
        const bool rescaled = simd_any(my_rescaled);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
            if (s_ct.is_valid_element(i)) {
                const uint tk = s_tk[i], lr = s_lr[i];
                const float sc = s_ct[i];
                const float mn = row_m[sg][lr];
                const bfloat bp = (sc > -1e29f) ? bfloat(exp2(sc - mn)) : bfloat(0.0f);
                work_sg[sg][lr][tk] = bp;
                s_ct[i] = float(bp);
            }
        }
        auto ls_ct = qk_op.template get_row_reduction_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), float>();
        reduce_rows(s_ct, ls_ct, reduction_operation::sum, 0.0f);
        #pragma unroll
        for (uint16_t i = 0; i < ls_ct.get_capacity(); ++i) {
            if (ls_ct.is_valid_element(i)) {
                const uint lr = mx_lr[i];
                row_l[sg][lr] = rescaled ? fma(row_l[sg][lr], row_fac[sg][lr], ls_ct[i])
                                         : (row_l[sg][lr] + ls_ct[i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sP = tP_sg.template slice<32, 16>(0, 0);
        p_ct.load(sP);
        return rescaled;
    };

    auto resolve_contig_kv = [&](uint kt_idx, thread device const uint4*& ks, thread device const uint4*& vs) -> bool {
        const uint key_i  = kt_idx * BK;
        const uint kpos_i = kbase + key_i;
        const uint nv_i   = min(BK, kv_len - key_i);
        if (staged) {
            const ulong off = (ulong(kvh) * p.n_kv_stage + key_i) * D;
            ks = (device const uint4*)(k_stage + off);
            vs = (device const uint4*)(v_stage + off);
            return true;
        }
        if (kpos_i >= pos0 && (kpos_i - pos0) + BK <= T_pad) {
            const ulong off = (ulong(kvh) * T_pad + (kpos_i - pos0)) * D;
            ks = (device const uint4*)(k_proc + off);
            vs = (device const uint4*)(v_proc + off);
            return true;
        }
        if (p.kv_dtype == 0u && nv_i == BK && kpos_i + BK <= pos0) {
            if ((p.flags & 8u) == 0u) {
                const uint tok0 = (p.page_tokens == 256u) ? (kpos_i & 255u) : (kpos_i % p.page_tokens);
                if (tok0 + BK <= p.page_tokens) {
                    const uint pg = uint(page_table[(p.page_tokens == 256u) ? (kpos_i >> 8u) : (kpos_i / p.page_tokens)]);
                    const ulong off = ((ulong(pg) * Hk + kvh) * p.page_tokens + tok0) * D;
                    ks = (device const uint4*)(kv_cache_k + off);
                    vs = (device const uint4*)(kv_cache_v + off);
                    return true;
                }
            } else if (p.ring_cap > 0u) {
                const uint r0 = kpos_i % p.ring_cap;
                if (r0 + BK <= p.ring_cap) {
                    const ulong off = (ulong(kvh) * p.ring_cap + r0) * D;
                    ks = (device const uint4*)(kv_cache_k + off);
                    vs = (device const uint4*)(kv_cache_v + off);
                    return true;
                }
            }
        }
        return false;
    };

    if (DUAL_KV) {
        // Software-pipelined register prefetch for `NSG == 6` (`27.1 KB` TG SRAM):
        // Overlaps DRAM `uint4` loads of tile `kt + 1` with NAX `qk_op + softmax + pv_op` of tile `kt`!
        if (kt0 < kt1) {
            device const uint4* ks0 = nullptr;
            device const uint4* vs0 = nullptr;
            if (resolve_contig_kv(kt0, ks0, vs0)) {
                for (uint u = tid; u < 512u; u += NSG * 32u) {
                    const uint r = u >> 4u, c4 = (u & 15u) * 8u;
                    *(threadgroup uint4*)(&k_tg[r][c4]) = ks0[u];
                    *(threadgroup uint4*)(&v_tg[r][c4]) = vs0[u];
                }
            } else {
                const uint key0 = kt0 * BK, kpos0 = kbase + key0, n_valid = min(BK, kv_len - key0);
                for (uint tk = sg; tk < BK; tk += NSG) {
                    float4 k4 = float4(0.0f), v4 = float4(0.0f);
                    if (tk < n_valid) {
                        load_kv_unrotated_row(kpos0 + tk, kvh, lane, pos0, p,
                                              kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                              kv_hot_bf16, page_table, k_proc, v_proc, k4, v4);
                    }
                    *(threadgroup uint2*)(&k_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(k4));
                    *(threadgroup uint2*)(&v_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(v4));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint kt = kt0; kt < kt1; ++kt) {
            const uint key0 = kt * BK;
            const uint kpos0 = kbase + key0;
            const uint n_valid = min(BK, kv_len - key0);
            const bool full_tile = (n_valid == BK);

            device const uint4* ks_n = nullptr;
            device const uint4* vs_n = nullptr;
            const bool pf_ok = (kt + 1u < kt1) && resolve_contig_kv(kt + 1u, ks_n, vs_n);
            uint4 pk0 = uint4(0u), pk1 = uint4(0u), pk2 = uint4(0u);
            uint4 pv0 = uint4(0u), pv1 = uint4(0u), pv2 = uint4(0u);
            if (pf_ok) {
                pk0 = ks_n[tid];
                pv0 = vs_n[tid];
                if constexpr (NSG == 6u) {
                    pk1 = ks_n[tid + 192u];
                    pv1 = vs_n[tid + 192u];
                    if (tid < 128u) {
                        pk2 = ks_n[tid + 384u];
                        pv2 = vs_n[tid + 384u];
                    }
                } else if (tid < 128u) {
                    pk1 = ks_n[tid + 384u];
                    pv1 = vs_n[tid + 384u];
                }
            }

            if (sg_live) {
                auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), float>();
                qk_op.run(q_ct, sK_tg, s_ct);
                const bool any_rescaled = softmax_from_scores(s_ct, kpos0, n_valid, full_tile);
                if (any_rescaled) {
                    #pragma unroll
                    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                        if (o0.is_valid_element(i)) {
                            const float fac = row_fac[sg][o_lr[i]];
                            o0[i] *= fac; o1[i] *= fac; o2[i] *= fac; o3[i] *= fac;
                        }
                    }
                }
                pv_op.run(p_ct, sV0, o0);
                pv_op.run(p_ct, sV1, o1);
                pv_op.run(p_ct, sV2, o2);
                pv_op.run(p_ct, sV3, o3);
            }

            if (kt + 1u < kt1) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (pf_ok) {
                    *(threadgroup uint4*)(&k_tg[tid >> 4u][(tid & 15u) * 8u]) = pk0;
                    *(threadgroup uint4*)(&v_tg[tid >> 4u][(tid & 15u) * 8u]) = pv0;
                    if constexpr (NSG == 6u) {
                        const uint u1 = tid + 192u;
                        *(threadgroup uint4*)(&k_tg[u1 >> 4u][(u1 & 15u) * 8u]) = pk1;
                        *(threadgroup uint4*)(&v_tg[u1 >> 4u][(u1 & 15u) * 8u]) = pv1;
                        if (tid < 128u) {
                            const uint u2 = tid + 384u;
                            *(threadgroup uint4*)(&k_tg[u2 >> 4u][(u2 & 15u) * 8u]) = pk2;
                            *(threadgroup uint4*)(&v_tg[u2 >> 4u][(u2 & 15u) * 8u]) = pv2;
                        }
                    } else if (tid < 128u) {
                        const uint u1 = tid + 384u;
                        *(threadgroup uint4*)(&k_tg[u1 >> 4u][(u1 & 15u) * 8u]) = pk1;
                        *(threadgroup uint4*)(&v_tg[u1 >> 4u][(u1 & 15u) * 8u]) = pv1;
                    }
                } else if (resolve_contig_kv(kt + 1u, ks_n, vs_n)) {
                    for (uint u = tid; u < 512u; u += NSG * 32u) {
                        const uint r = u >> 4u, c4 = (u & 15u) * 8u;
                        *(threadgroup uint4*)(&k_tg[r][c4]) = ks_n[u];
                        *(threadgroup uint4*)(&v_tg[r][c4]) = vs_n[u];
                    }
                } else {
                    const uint key_n = (kt + 1u) * BK, kpos_n = kbase + key_n, nv_n = min(BK, kv_len - key_n);
                    for (uint tk = sg; tk < BK; tk += NSG) {
                        float4 k4 = float4(0.0f), v4 = float4(0.0f);
                        if (tk < nv_n) {
                            load_kv_unrotated_row(kpos_n + tk, kvh, lane, pos0, p,
                                                  kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                                  kv_hot_bf16, page_table, k_proc, v_proc, k4, v4);
                        }
                        *(threadgroup uint2*)(&k_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(k4));
                        *(threadgroup uint2*)(&v_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(v4));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Aliased `k_tg == v_tg == work_sg` path (`NSG == 12`, `20.25 KB <= 32 KB`, `BQ = 64` = `0.5x` KV DRAM reads)
        for (uint kt = kt0; kt < kt1; ++kt) {
            const uint key0 = kt * BK;
            const uint kpos0 = kbase + key0;
            const uint n_valid = min(BK, kv_len - key0);
            const bool full_tile = (n_valid == BK);
            device const uint4* ks = nullptr;
            device const uint4* vs = nullptr;
            const bool contig_ok = resolve_contig_kv(kt, ks, vs);

            if (contig_ok) {
                for (uint u = tid; u < 512u; u += NSG * 32u) {
                    *(threadgroup uint4*)(&k_tg[u >> 4u][(u & 15u) * 8u]) = ks[u];
                }
            } else {
                for (uint tk = sg; tk < BK; tk += NSG) {
                    float4 k4 = float4(0.0f), v4_unused = float4(0.0f);
                    if (tk < n_valid) {
                        load_kv_unrotated_row(kpos0 + tk, kvh, lane, pos0, p,
                                              kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                              kv_hot_bf16, page_table, k_proc, v_proc, k4, v4_unused);
                    }
                    *(threadgroup uint2*)(&k_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(k4));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), float>();
            if (sg_live) qk_op.run(q_ct, sK_tg, s_ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool any_rescaled = false;
            if (sg_live) any_rescaled = softmax_from_scores(s_ct, kpos0, n_valid, full_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (contig_ok) {
                for (uint u = tid; u < 512u; u += NSG * 32u) {
                    *(threadgroup uint4*)(&v_tg[u >> 4u][(u & 15u) * 8u]) = vs[u];
                }
            } else {
                for (uint tk = sg; tk < BK; tk += NSG) {
                    float4 k4_unused = float4(0.0f), v4 = float4(0.0f);
                    if (tk < n_valid) {
                        load_kv_unrotated_row(kpos0 + tk, kvh, lane, pos0, p,
                                              kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                              kv_hot_bf16, page_table, k_proc, v_proc, k4_unused, v4);
                    }
                    *(threadgroup uint2*)(&v_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(v4));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_live) {
                if (any_rescaled) {
                    #pragma unroll
                    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                        if (o0.is_valid_element(i)) {
                            const float fac = row_fac[sg][o_lr[i]];
                            o0[i] *= fac; o1[i] *= fac; o2[i] *= fac; o3[i] *= fac;
                        }
                    }
                }
                pv_op.run(p_ct, sV0, o0);
                pv_op.run(p_ct, sV1, o1);
                pv_op.run(p_ct, sV2, o2);
                pv_op.run(p_ct, sV3, o3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_live) {
        if (n_sp == 1u) {
            auto write_o = [&](thread decltype(o0)& o_ct, uint d_base) {
                #pragma unroll
                for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
                    if (o_ct.is_valid_element(i)) {
                        const uint lr = o_lr[i];
                        const uint ri = qbase + lr;
                        const uint d  = d_base + o_dc[i];
                        if (ri < T && d < D) {
                            const float l_val = row_l[sg][lr];
                            const float l_inv = (l_val > 0.0f) ? precise::divide(1.0f, l_val) : 0.0f;
                            const float gz = bf2f(gate[ulong(ri) * p.nq_stride + head * D + d]);
                            const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gz));
                            out_gated[(ulong(ri) * H + head) * D + d] = f2bf_u(o_ct[i] * l_inv * sig);
                        }
                    }
                }
            };
            write_o(o0, 0u);
            write_o(o1, 32u);
            write_o(o2, 64u);
            write_o(o3, 96u);
        } else {
            if (lane < 16u) {
                const uint ri = qbase + lane;
                if (ri < T) {
                    split_ml[(ulong(ri) * H + head) * n_sp + sp] = float2(row_m[sg][lane], row_l[sg][lane]);
                }
            }
            auto write_sp = [&](thread decltype(o0)& o_ct, uint d_base) {
                #pragma unroll
                for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
                    if (o_ct.is_valid_element(i)) {
                        const auto idx = o_ct.get_multidimensional_index(i);
                        const uint ri = qbase + uint(idx[1]);
                        const uint d  = d_base + uint(idx[0]);
                        if (ri < T && d < D) {
                            split_acc[((ulong(ri) * H + head) * n_sp + sp) * D + d] = o_ct[i];
                        }
                    }
                }
            };
            write_sp(o0, 0u);
            write_sp(o1, 32u);
            write_sp(o2, 64u);
            write_sp(o3, 96u);
        }
    }
}

kernel void ink_attn_prefill_nax_s6(
    device const ushort* q_proc      [[buffer(0)]],
    device const ushort* r_proc      [[buffer(1)]],
    device const ushort* rel_proj_t  [[buffer(2)]],
    device const ushort* rel_buf     [[buffer(3)]],
    device const ushort* sink        [[buffer(4)]],
    device const ushort* gate        [[buffer(5)]],
    device const ushort* k_stage     [[buffer(6)]],
    device const ushort* v_stage     [[buffer(7)]],
    device const ushort* kv_cache_k  [[buffer(8)]],
    device const ushort* kv_cache_v  [[buffer(9)]],
    device const half*   kv_scales_k [[buffer(10)]],
    device const half*   kv_scales_v [[buffer(11)]],
    device const ushort* kv_hot_bf16 [[buffer(12)]],
    device const int*    page_table  [[buffer(13)]],
    device const ushort* k_proc      [[buffer(14)]],
    device const ushort* v_proc      [[buffer(15)]],
    device ushort*       out_gated   [[buffer(16)]],
    device float2*       split_ml    [[buffer(17)]],
    device float*        split_acc   [[buffer(18)]],
    constant ap_util::AttnPrefillParams& p [[buffer(19)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    // 8,704 B k_tg + 8,704 B v_tg + 9,216 B work_sg [6][16][48] + 1,152 B row_m/l/fac = 27,776 B <= 32 KB!
    // Single-stage [16][48] Toeplitz rel + register-pipelined DUAL_KV prefetch (zero GPR spill, 2 fewer barriers/tile on SWA!).
    threadgroup uint4 k_u4[544];   // 32 * 136 * 2 = 8,704 B (16B-aligned rows)
    threadgroup uint4 v_u4[544];   // 32 * 136 * 2 = 8,704 B (16B-aligned rows)
    threadgroup uint4 w_u4[576];   // 6 * 16 * 48 * 2 = 9,216 B
    threadgroup float row_m[6][16];
    threadgroup float row_l[6][16];
    threadgroup float row_fac[6][16];
    ink_attn_prefill_nax_fast<6u, true, 48u>(q_proc, r_proc, rel_proj_t, rel_buf, sink, gate,
                                             k_stage, v_stage, kv_cache_k, kv_cache_v,
                                             kv_scales_k, kv_scales_v, kv_hot_bf16, page_table,
                                             k_proc, v_proc, out_gated, split_ml, split_acc, p,
                                             (threadgroup bfloat (*)[136])k_u4,
                                             (threadgroup bfloat (*)[136])v_u4,
                                             (threadgroup bfloat (*)[16][48])w_u4,
                                             row_m, row_l, row_fac, tg, grid, tid, sg, lane);
}

kernel void ink_attn_prefill_nax_s12(
    device const ushort* q_proc      [[buffer(0)]],
    device const ushort* r_proc      [[buffer(1)]],
    device const ushort* rel_proj_t  [[buffer(2)]],
    device const ushort* rel_buf     [[buffer(3)]],
    device const ushort* sink        [[buffer(4)]],
    device const ushort* gate        [[buffer(5)]],
    device const ushort* k_stage     [[buffer(6)]],
    device const ushort* v_stage     [[buffer(7)]],
    device const ushort* kv_cache_k  [[buffer(8)]],
    device const ushort* kv_cache_v  [[buffer(9)]],
    device const half*   kv_scales_k [[buffer(10)]],
    device const half*   kv_scales_v [[buffer(11)]],
    device const ushort* kv_hot_bf16 [[buffer(12)]],
    device const int*    page_table  [[buffer(13)]],
    device const ushort* k_proc      [[buffer(14)]],
    device const ushort* v_proc      [[buffer(15)]],
    device ushort*       out_gated   [[buffer(16)]],
    device float2*       split_ml    [[buffer(17)]],
    device float*        split_acc   [[buffer(18)]],
    constant ap_util::AttnPrefillParams& p [[buffer(19)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    // 8,704 B k_u4 + 8,704 B v_u4 + 12,288 B w_u4 + 2,304 B row_m/l/fac = 32,000 B <= 32,768 B!
    threadgroup uint4 k_u4[544]; // 32 * 136 * 2 = 8,704 B
    threadgroup uint4 v_u4[544]; // 32 * 136 * 2 = 8,704 B
    threadgroup uint4 w_u4[768]; // 12 * 16 * 32 * 2 = 12,288 B
    threadgroup float row_m[12][16];
    threadgroup float row_l[12][16];
    threadgroup float row_fac[12][16];
    ink_attn_prefill_nax_fast<12u, true, 32u>(q_proc, r_proc, rel_proj_t, rel_buf, sink, gate,
                                              k_stage, v_stage, kv_cache_k, kv_cache_v,
                                              kv_scales_k, kv_scales_v, kv_hot_bf16, page_table,
                                              k_proc, v_proc, out_gated, split_ml, split_acc, p,
                                              (threadgroup bfloat (*)[136])k_u4,
                                              (threadgroup bfloat (*)[136])v_u4,
                                              (threadgroup bfloat (*)[16][32])w_u4,
                                              row_m, row_l, row_fac, tg, grid, tid, sg, lane);
}

// Split-K combine + sink + sigmoid(gate) for small-T long-context prefill (`n_sp = p.n_red_splits > 1`).
// Grid: (H, T, 1), TG: 32 threads (1 simdgroup, 4 elems/lane).
kernel void ink_prefill_splitk_comb(
    device const float2* split_ml  [[buffer(0)]],
    device const float*  split_acc [[buffer(1)]],
    device const ushort* sink      [[buffer(2)]],
    device const ushort* gate      [[buffer(3)]],
    device ushort*       out_gated [[buffer(4)]],
    constant ap_util::AttnPrefillParams& p [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ap_util;
    const uint h = tg.x, t = tg.y;
    if (h >= p.H || t >= p.T) return;
    const uint n_sp = p.n_red_splits;
    const uint d4 = lane * 4u;
    const ulong base = (ulong(t) * p.H + h) * n_sp;

    const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
    float m_tot = bf2f(sink[ulong(t) * sink_stride + h]) * LOG2E;
    float l_tot = 1.0f;
    float4 a_tot = float4(0.0f);

    for (uint sp = 0u; sp < n_sp; ++sp) {
        const float2 ml = split_ml[base + sp];
        if (ml.y <= 0.0f) continue;
        const float4 as4 = *(device const float4*)(split_acc + (base + sp) * p.Dh + d4);
        const float mn = max(m_tot, ml.x);
        const float fa = precise::exp2(m_tot - mn);
        const float fb = precise::exp2(ml.x - mn);
        l_tot = fma(l_tot, fa, ml.y * fb);
        a_tot = fma(a_tot, float4(fa), as4 * fb);
        m_tot = mn;
    }

    const float inv_l = (l_tot > 0.0f) ? precise::divide(1.0f, l_tot) : 0.0f;
    const float4 g4 = ld_bf4(gate + ulong(t) * p.nq_stride + h * p.Dh + d4);
    const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
    st_bf4(out_gated + (ulong(t) * p.H + h) * p.Dh + d4, (a_tot * inv_l) * sig);
}

// 5. `--int8-qk` Step 1: Two-phase K smoothing (`mu_K`) & per-[32,128]-tile INT8 quant!
// `pass=0` ((flags & 32)==0): Grid (Hk, n_red_splits, 1), TG 128 threads -> partial sum `part_mu [Hk, n_red_splits, 128]`.
// `pass=1` ((flags & 32)!=0): Grid (Hk, num_kt, 1), TG 128 threads -> finalize `mu_K [Hk, 128]`, smooth & quant `k_i8 [Hk, num_kt*32, 128]`, `s_k [Hk, num_kt]`.
kernel void ink_prefill_int8_prep_k(
    device const ushort* k_stage     [[buffer(0)]],
    device const ushort* kv_cache_k  [[buffer(1)]],
    device const ushort* kv_cache_v  [[buffer(2)]],
    device const half*   kv_scales_k [[buffer(3)]],
    device const half*   kv_scales_v [[buffer(4)]],
    device const ushort* kv_hot_bf16 [[buffer(5)]],
    device const int*    page_table  [[buffer(6)]],
    device const ushort* k_proc      [[buffer(7)]],
    device const ushort* v_proc      [[buffer(8)]],
    device float*        part_mu     [[buffer(9)]],
    device float*        mu_k        [[buffer(10)]],
    device int8_t*       k_i8        [[buffer(11)]],
    device float*        s_k         [[buffer(12)]],
    constant ap_util::AttnPrefillParams& p [[buffer(13)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ap_util;
    const uint kvh = tg.x;
    if (kvh >= p.Hk) return;

    (void)kv_cache_v; (void)kv_scales_v; (void)v_proc;
    const uint total_keys = p.pos0 + p.T - p.lo_vis;
    const uint staged = (p.flags & 16u) != 0u;
    const uint d4 = lane * 4u;

    if ((p.flags & 32u) == 0u) {
        const uint sp = tg.y;
        const uint n_sp = p.n_red_splits;
        if (sp >= n_sp) return;
        const uint per = (total_keys + n_sp - 1u) / n_sp;
        const uint k0 = p.lo_vis + sp * per;
        const uint k1 = min(p.pos0 + p.T, k0 + per);
        float4 acc = float4(0.0f);
        for (uint kp = k0 + sg; kp < k1; kp += 4u) {
            const float4 k4 = staged
                ? ld_bf4(k_stage + (ulong(kvh) * p.n_kv_stage + (kp - p.kbase)) * p.Dh + d4)
                : load_k_only_row(kp, kvh, lane, p.pos0, p, kv_cache_k, kv_scales_k, kv_hot_bf16, page_table, k_proc);
            acc += k4;
        }
        threadgroup float red_tg[4][128];
        *(threadgroup float4*)(&red_tg[sg][d4]) = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float4 tot = *(threadgroup float4*)(&red_tg[0][d4]) +
                               *(threadgroup float4*)(&red_tg[1][d4]) +
                               *(threadgroup float4*)(&red_tg[2][d4]) +
                               *(threadgroup float4*)(&red_tg[3][d4]);
            *(device float4*)(part_mu + (ulong(kvh) * n_sp + sp) * p.Dh + d4) = tot;
        }
        return;
    }

    const uint kt = tg.y;
    if (kt >= p.num_kt) return;

    // Reduce <= 32 partial sums to get mu_K[kvh, d]
    float4 mu4 = float4(0.0f);
    for (uint sp = 0u; sp < p.n_red_splits; ++sp) {
        mu4 += *(device const float4*)(part_mu + (ulong(kvh) * p.n_red_splits + sp) * p.Dh + d4);
    }
    const float inv_n = (total_keys > 0u) ? precise::divide(1.0f, float(total_keys)) : 0.0f;
    mu4 *= inv_n;
    if (kt == 0u && sg == 0u) {
        *(device float4*)(mu_k + ulong(kvh) * p.Dh + d4) = mu4;
    }

    // Zero `kt_tg` TG SRAM (32 registers `diff_r[8]` -> 8 TGs/core = 32/32 warps!) + K-only coalesced page reads!
    const uint kpos0  = p.kbase + kt * 32u;
    const uint kv_end = p.pos0 + p.T;
    float4 diff_r[8];
    float amax_local = 0.0f;
    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint r = sg + 4u * step;
        const uint kpos = kpos0 + r;
        float4 diff = float4(0.0f);
        if (kpos >= p.lo_vis && kpos < kv_end) {
            const float4 k4 = staged
                ? ld_bf4(k_stage + (ulong(kvh) * p.n_kv_stage + (kpos - p.kbase)) * p.Dh + d4)
                : load_k_only_row(kpos, kvh, lane, p.pos0, p, kv_cache_k, kv_scales_k, kv_hot_bf16, page_table, k_proc);
            diff = k4 - mu4;
            amax_local = max(amax_local, max(max(fabs(diff[0]), fabs(diff[1])), max(fabs(diff[2]), fabs(diff[3]))));
        }
        diff_r[step] = diff;
    }
    amax_local = simd_max(amax_local);
    threadgroup float sg_amax[4];
    if (lane == 0u) sg_amax[sg] = amax_local;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tile_amax = max(max(sg_amax[0], sg_amax[1]), max(sg_amax[2], sg_amax[3]));
    const float sk = max(tile_amax / 127.0f, 1e-6f);
    const float inv_sk = precise::divide(1.0f, sk);
    if (tid2.x == 0u) s_k[ulong(kvh) * p.num_kt + kt] = sk;

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint r = sg + 4u * step;
        const float4 df = diff_r[step];
        char4 q4;
        q4[0] = char(clamp(rint(df[0] * inv_sk), -127.0f, 127.0f));
        q4[1] = char(clamp(rint(df[1] * inv_sk), -127.0f, 127.0f));
        q4[2] = char(clamp(rint(df[2] * inv_sk), -127.0f, 127.0f));
        q4[3] = char(clamp(rint(df[3] * inv_sk), -127.0f, 127.0f));
        const ulong dst_row = ulong(kvh) * (p.num_kt * 32u) + kt * 32u + r;
        *(device char4*)(k_i8 + dst_row * p.Dh + d4) = q4;
    }
}

// 6. `--int8-qk` Step 2: Q INT8 quantization per [32, 128] tile + MANDATORY sink_eff compensation!
// `sink_eff[t, h] = sink[t, h] - (q[t, h] . mu_K[h/3]) / sqrt(128)`.
// Grid: (ceil(T / 32), H, 1), TG: 128 threads (4 simdgroups, zero `qt_tg` SRAM -> 8 TGs/core = 32/32 warps!).
kernel void ink_prefill_int8_prep_q(
    device const ushort* q_proc   [[buffer(0)]],
    device const ushort* sink     [[buffer(1)]],
    device const float*  mu_k     [[buffer(2)]],
    device int8_t*       q_i8     [[buffer(3)]],
    device float*        s_q      [[buffer(4)]],
    device float*        sink_eff [[buffer(5)]],
    constant ap_util::AttnPrefillParams& p [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ap_util;
    const uint qt = tg.x;
    const uint h  = tg.y;
    const uint num_qt = (p.T + 31u) / 32u;
    if (qt >= num_qt || h >= p.H) return;

    const uint G = p.H / p.Hk;
    const uint kvh = h / G;
    const uint d4 = lane * 4u;
    const float4 mu4 = *(device const float4*)(mu_k + ulong(kvh) * p.Dh + d4);
    const uint T_pad = num_qt * 32u;

    float4 q_r[8];
    float amax_local = 0.0f;

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint r = sg + 4u * step;
        const uint t = qt * 32u + r;
        float4 q4 = float4(0.0f);
        if (t < p.T) {
            q4 = ld_bf4(q_proc + (ulong(h) * T_pad + t) * p.Dh + d4);
            amax_local = max(amax_local, max(max(fabs(q4[0]), fabs(q4[1])), max(fabs(q4[2]), fabs(q4[3]))));
            const float qdot_mu = simd_sum(dot(q4, mu4));
            if (lane == 0u) {
                const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
                const float raw_sink = bf2f(sink[ulong(t) * sink_stride + h]);
                sink_eff[ulong(t) * p.H + h] = raw_sink - qdot_mu * p.scale;
            }
        }
        q_r[step] = q4;
    }

    amax_local = simd_max(amax_local);
    threadgroup float sg_amax[4];
    if (lane == 0u) sg_amax[sg] = amax_local;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tile_amax = max(max(sg_amax[0], sg_amax[1]), max(sg_amax[2], sg_amax[3]));
    const float sq = max(tile_amax / 127.0f, 1e-6f);
    const float inv_sq = precise::divide(1.0f, sq);
    if (tid2.x == 0u) s_q[ulong(h) * num_qt + qt] = sq;

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint r = sg + 4u * step;
        const float4 qf = q_r[step];
        char4 c4;
        c4[0] = char(clamp(rint(qf[0] * inv_sq), -127.0f, 127.0f));
        c4[1] = char(clamp(rint(qf[1] * inv_sq), -127.0f, 127.0f));
        c4[2] = char(clamp(rint(qf[2] * inv_sq), -127.0f, 127.0f));
        c4[3] = char(clamp(rint(qf[3] * inv_sq), -127.0f, 127.0f));
        const ulong dst_row = ulong(h) * T_pad + qt * 32u + r;
        *(device char4*)(q_i8 + dst_row * p.Dh + d4) = c4;
    }
}

// 7. `--int8-qk` Step 3: Pipelined BQ=64 NAX `int8_t x int8_t -> int32_t` Q*K^T + NAX Toeplitz rel_bias +
// in-register NAX `reduce_rows` softmax (ZERO `scores_sg` SRAM!) + register-prefetched `k_i8`/`v_tg` + BF16 P*V!
// Grid: (ceil(T / 64), Hk, 1), TG: 384 threads (`NSG = 12`, BQ = 64 -> 0.5x `k_i8` & `V` DRAM reads, 27.4 KB <= 32 KB SRAM!).
kernel void ink_attn_prefill_int8_nax(
    device const int8_t* q_i8        [[buffer(0)]],
    device const float*  s_q         [[buffer(1)]],
    device const int8_t* k_i8        [[buffer(2)]],
    device const float*  s_k         [[buffer(3)]],
    device const float*  sink_eff    [[buffer(4)]],
    device const ushort* r_proc      [[buffer(5)]],
    device const ushort* rel_proj_t  [[buffer(6)]],
    device const ushort* rel_buf     [[buffer(7)]],
    device const ushort* gate        [[buffer(8)]],
    device const ushort* v_stage     [[buffer(9)]],
    device const ushort* kv_cache_k  [[buffer(10)]],
    device const ushort* kv_cache_v  [[buffer(11)]],
    device const half*   kv_scales_k [[buffer(12)]],
    device const half*   kv_scales_v [[buffer(13)]],
    device const ushort* kv_hot_bf16 [[buffer(14)]],
    device const int*    page_table  [[buffer(15)]],
    device const ushort* k_proc      [[buffer(16)]],
    device const ushort* v_proc      [[buffer(17)]],
    device ushort*       out_gated   [[buffer(18)]],
    constant ap_util::AttnPrefillParams& p [[buffer(19)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ap_util;
    constexpr uint NSG = 12u, D = 128u, BK = 32u, PQ = 4u, BQ = 64u;
    const uint T = p.T, H = p.H, Hk = p.Hk, E = p.E_rel;
    const uint kbase = p.kbase, pos0 = p.pos0, window = p.window;
    const uint G = H / Hk; // 3
    const uint qb = grid.x - 1u - tg.x;
    const uint num_qt = (T + 31u) / 32u;
    const uint T_pad = num_qt * 32u;
    const uint kvh = tg.y;
    if (qb * BQ >= T || kvh >= Hk) return;

    const uint hg = sg / PQ, pqs = sg % PQ;
    const uint head = kvh * G + hg;
    const uint qbase = qb * BQ + pqs * 16u;
    const bool sg_live = (hg < G) && (sg < NSG) && (qbase < T);
    const uint row_base = pos0 + qbase;
    const uint kv_len = pos0 + T - kbase;

    const uint first_row = pos0 + qb * BQ;
    const uint last_row = pos0 + min(T, (qb + 1u) * BQ) - 1u;
    const bool is_full = (p.flags & 1u) != 0u;
    const uint klo = (window > 0u && !is_full && first_row + 1u > window)
                       ? (first_row + 1u - window) : 0u;
    const uint kt0 = (max(klo, kbase) - kbase) / BK;
    const uint kt1 = (last_row + 1u - kbase + BK - 1u) / BK;

    const uint qt_idx = min(qb * 2u + (pqs >> 1u), num_qt - 1u);
    const uint safe_head = min(head, H - 1u);
    const uint safe_sg   = min(sg, NSG - 1u);
    const float sq_val = sg_live ? s_q[ulong(safe_head) * num_qt + qt_idx] : 0.0f;
    const bool rel_otf = (p.flags & 4u) != 0u;
    const bool nax_rel = rel_otf && (E >= 48u) && (p.d_rel == 16u);
    const bool staged  = (p.flags & 16u) != 0u;

    // 4,096 B `k_u4` + 8,704 B `v_u4` + 18,432 B `work_sg[12][16][48]` + 768 B `red16_sg[12][16]` = 32,000 B <= 32,768 B!
    // Single-stage `[16][48]` Toeplitz rel_bias (2 barriers instead of 4!) + register `my_m/my_l/my_fac` via `simd_shuffle`!
    threadgroup uint4  k_u4[256];  // 32 * 128 B = 4,096 B
    threadgroup uint4  v_u4[544];  // 32 * 136 * 2 B = 8,704 B
    threadgroup uint4  w_u4[1152]; // 12 * 16 * 48 * 2 B = 18,432 B
    threadgroup float  red16_sg[12][16]; // 768 B (disjoint from work_sg!)
    threadgroup int8_t (*k_tg)[128]       = (threadgroup int8_t (*)[128])k_u4;
    threadgroup bfloat (*v_tg)[136]       = (threadgroup bfloat (*)[136])v_u4;
    threadgroup bfloat (*work_sg)[16][48] = (threadgroup bfloat (*)[16][48])w_u4;

    tensor<device int8_t, dextents<int, 2>, tensor_inline> tQ_i8(
        (device int8_t*)(q_i8 + ulong(safe_head) * T_pad * D), dextents<int, 2>(int(D), int(T_pad)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tR(
        (device bfloat*)(r_proc + ulong(safe_head) * T_pad * 16u), dextents<int, 2>(16, int(T_pad)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tRel(
        (device bfloat*)rel_proj_t, dextents<int, 2>(16, int(E)));

    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tK_tg(&k_tg[0][0], dextents<int, 2>(128, 32));
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tV_tg(&v_tg[0][0], dextents<int, 2>(136, 32));
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tP_sg(&work_sg[safe_sg][0][0], dextents<int, 2>(48, 16));

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto rel32_desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply);
    constexpr auto rel16_desc = matmul2d_descriptor(16, 16, 16, false, true, false,
                                                    matmul2d_descriptor::mode::multiply);
    // Float score prototype matching `qk_desc` layout for in-register hardware `reduce_rows`!
    constexpr auto qk_f_desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                   matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    matmul2d<rel32_desc, execution_simdgroup> rel32_op;
    matmul2d<rel16_desc, execution_simdgroup> rel16_op;
    matmul2d<qk_f_desc, execution_simdgroup> qk_f_op;

    auto q_ct = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto r_ct32 = rel32_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto r_ct16 = rel16_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (sg_live) {
        auto sQ = tQ_i8.template slice<128, 16>(0, int(qbase));
        q_ct.load(sQ);
        if (nax_rel) {
            auto sR = tR.template slice<16, 16>(0, int(qbase));
            r_ct32.load(sR);
            r_ct16.load(sR);
        }
    }

    auto sK_tg = tK_tg.template slice<128, 32>(0, 0);
    auto p_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sV0 = tV_tg.template slice<32, 32>(0, 0);
    auto sV1 = tV_tg.template slice<32, 32>(32, 0);
    auto sV2 = tV_tg.template slice<32, 32>(64, 0);
    auto sV3 = tV_tg.template slice<32, 32>(96, 0);
    auto o0 = pv_op.template get_destination_cooperative_tensor<decltype(p_ct), decltype(sV0), float>();
    auto o1 = o0, o2 = o0, o3 = o0;
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
    }

    auto s_i32_proto = qk_op.template get_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), int32_t>();
    auto sR0_p = tRel.template slice<16, 32>(0, 0);
    auto s_f_proto = qk_f_op.template get_destination_cooperative_tensor<decltype(r_ct32), decltype(sR0_p), float>();
    auto mx_proto  = qk_f_op.template get_row_reduction_destination_cooperative_tensor<decltype(r_ct32), decltype(sR0_p), float>();
    uchar s_tk[16], s_lr[16], o_lr[16], o_dc[16], rb0_tk[16], rb0_lr[16], rb1_tk[8], rb1_lr[8], mx_lr[4];
    #pragma unroll
    for (uint16_t i = 0; i < s_i32_proto.get_capacity(); ++i) {
        const auto idx = s_i32_proto.get_multidimensional_index(i);
        s_tk[i] = uchar(idx[0]);
        s_lr[i] = uchar(idx[1]);
    }
    #pragma unroll
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        const auto idx = o0.get_multidimensional_index(i);
        o_dc[i] = uchar(idx[0]);
        o_lr[i] = uchar(idx[1]);
    }
    #pragma unroll
    for (uint16_t i = 0; i < mx_proto.get_capacity(); ++i) {
        mx_lr[i] = uchar(mx_proto.get_multidimensional_index(i)[0]);
    }
    if (nax_rel) {
        auto sR1_p = tRel.template slice<16, 16>(0, 0);
        auto rb1_p = rel16_op.template get_destination_cooperative_tensor<decltype(r_ct16), decltype(sR1_p), float>();
        #pragma unroll
        for (uint16_t i = 0; i < s_f_proto.get_capacity(); ++i) {
            const auto idx = s_f_proto.get_multidimensional_index(i);
            rb0_tk[i] = uchar(idx[0]);
            rb0_lr[i] = uchar(idx[1]);
        }
        #pragma unroll
        for (uint16_t i = 0; i < rb1_p.get_capacity(); ++i) {
            const auto idx = rb1_p.get_multidimensional_index(i);
            rb1_tk[i] = uchar(idx[0]);
            rb1_lr[i] = uchar(idx[1]);
        }
    }

    float my_m = 0.0f;
    float my_l = 1.0f;
    if (lane < 16u && sg_live) {
        const uint ri = qbase + lane;
        my_m = (ri < T) ? sink_eff[ulong(ri) * H + head] * LOG2E : 0.0f;
    }

    device const uint4* k_i8_base = (device const uint4*)(k_i8 + ulong(kvh) * p.num_kt * BK * D);
    auto resolve_contig_v = [&](uint kt_idx, thread device const uint4*& vs) -> bool {
        const uint key_i  = kt_idx * BK;
        const uint kpos_i = kbase + key_i;
        const uint nv_i   = min(BK, kv_len - key_i);
        if (staged) {
            vs = (device const uint4*)(v_stage + (ulong(kvh) * p.n_kv_stage + key_i) * D);
            return true;
        }
        if (kpos_i >= pos0 && (kpos_i - pos0) + BK <= T_pad) {
            vs = (device const uint4*)(v_proc + (ulong(kvh) * T_pad + (kpos_i - pos0)) * D);
            return true;
        }
        if (p.kv_dtype == 0u && nv_i == BK && kpos_i + BK <= pos0) {
            if ((p.flags & 8u) == 0u) {
                const uint tok0 = (p.page_tokens == 256u) ? (kpos_i & 255u) : (kpos_i % p.page_tokens);
                if (tok0 + BK <= p.page_tokens) {
                    const uint pg = uint(page_table[(p.page_tokens == 256u) ? (kpos_i >> 8u) : (kpos_i / p.page_tokens)]);
                    vs = (device const uint4*)(kv_cache_v + ((ulong(pg) * Hk + kvh) * p.page_tokens + tok0) * D);
                    return true;
                }
            } else if (p.ring_cap > 0u) {
                const uint r0 = kpos_i % p.ring_cap;
                if (r0 + BK <= p.ring_cap) {
                    vs = (device const uint4*)(kv_cache_v + (ulong(kvh) * p.ring_cap + r0) * D);
                    return true;
                }
            }
        }
        return false;
    };

    if (kt0 < kt1) {
        if (tid < 256u) k_u4[tid] = k_i8_base[ulong(kt0) * 256ul + tid];
        device const uint4* vs0 = nullptr;
        if (resolve_contig_v(kt0, vs0)) {
            v_u4[(tid >> 4u) * 17u + (tid & 15u)] = vs0[tid];
            if (tid < 128u) {
                const uint u1 = tid + 384u;
                v_u4[(u1 >> 4u) * 17u + (u1 & 15u)] = vs0[u1];
            }
        } else {
            const uint key0 = kt0 * BK, kpos0 = kbase + key0, n_valid = min(BK, kv_len - key0);
            for (uint tk = sg; tk < BK; tk += NSG) {
                float4 k4_u = float4(0.0f), v4 = float4(0.0f);
                if (tk < n_valid) {
                    load_kv_unrotated_row(kpos0 + tk, kvh, lane, pos0, p,
                                          kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                          kv_hot_bf16, page_table, k_proc, v_proc, k4_u, v4);
                }
                *(threadgroup uint2*)(&v_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(v4));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint kt = kt0; kt < kt1; ++kt) {
        const uint key0 = kt * BK;
        const uint kpos0 = kbase + key0;
        const uint n_valid = min(BK, kv_len - key0);
        const bool full_tile = (n_valid == BK);
        const float sk_val = s_k[ulong(kvh) * p.num_kt + kt];
        const float qk_mul = sq_val * sk_val * p.scale * LOG2E;

        // Prefetch tile `kt + 1` (`k_i8` + `v`) into registers BEFORE launching NAX ops!
        const bool has_next = (kt + 1u < kt1);
        device const uint4* vs_n = nullptr;
        const bool pf_v_ok = has_next && resolve_contig_v(kt + 1u, vs_n);
        uint4 pk0 = uint4(0u), pv0 = uint4(0u), pv1 = uint4(0u);
        if (has_next && tid < 256u) pk0 = k_i8_base[ulong(kt + 1u) * 256ul + tid];
        if (pf_v_ok) {
            pv0 = vs_n[tid];
            if (tid < 128u) pv1 = vs_n[tid + 384u];
        }

        if (sg_live) {
            auto s_i32 = qk_op.template get_destination_cooperative_tensor<decltype(q_ct), decltype(sK_tg), int32_t>();
            qk_op.run(q_ct, sK_tg, s_i32);

            auto s_ct = qk_f_op.template get_destination_cooperative_tensor<decltype(r_ct32), decltype(sR0_p), float>();
            const bool maybe_has_rel = (E > 0u) && (row_base + 15u >= kpos0) && (row_base < kpos0 + 31u + E);
            const bool full_vis_tile = full_tile && (qbase + 15u < T) && (kpos0 + 31u <= row_base) &&
                                       (is_full || window == 0u || (row_base + 15u < kpos0 + window));
            if (full_vis_tile && !maybe_has_rel) {
                #pragma unroll
                for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                    if (s_ct.is_valid_element(i)) s_ct[i] = float(s_i32[i]) * qk_mul;
                }
            } else if (maybe_has_rel && nax_rel) {
                const uint d_raw = (row_base > kpos0 + 31u) ? (row_base - (kpos0 + 31u)) : 0u;
                const uint d0 = min(d_raw, E - 48u);
                auto sRel0 = tRel.template slice<16, 32>(0, int(d0));
                auto sRel1 = tRel.template slice<16, 16>(0, int(d0 + 32u));
                auto rb0 = rel32_op.template get_destination_cooperative_tensor<decltype(r_ct32), decltype(sRel0), float>();
                auto rb1 = rel16_op.template get_destination_cooperative_tensor<decltype(r_ct16), decltype(sRel1), float>();
                rel32_op.run(r_ct32, sRel0, rb0);
                rel16_op.run(r_ct16, sRel1, rb1);
                #pragma unroll
                for (uint16_t i = 0; i < rb0.get_capacity(); ++i) {
                    if (rb0.is_valid_element(i)) work_sg[sg][rb0_lr[i]][rb0_tk[i]] = bfloat(rb0[i]);
                }
                #pragma unroll
                for (uint16_t i = 0; i < rb1.get_capacity(); ++i) {
                    if (rb1.is_valid_element(i)) work_sg[sg][rb1_lr[i]][32u + uint(rb1_tk[i])] = bfloat(rb1[i]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                    if (s_ct.is_valid_element(i)) {
                        const uint tk = s_tk[i], lr = s_lr[i];
                        const uint ri = qbase + lr, row = pos0 + ri, kpos = kpos0 + tk, dist = row - kpos;
                        const bool vis = full_vis_tile || ((ri < T) && (tk < n_valid) && (kpos <= row) &&
                                                           (is_full || window == 0u || dist < window));
                        if (!vis) {
                            s_ct[i] = -1e30f;
                        } else {
                            float sc = float(s_i32[i]) * qk_mul;
                            if (dist < E) sc += float(work_sg[sg][lr][dist - d0]) * LOG2E;
                            s_ct[i] = sc;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                #pragma unroll
                for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                    if (s_ct.is_valid_element(i)) {
                        const uint tk = s_tk[i], lr = s_lr[i];
                        const uint ri = qbase + lr, row = pos0 + ri, kpos = kpos0 + tk, dist = row - kpos;
                        const bool vis = full_vis_tile || ((ri < T) && (tk < n_valid) && (kpos <= row) &&
                                                           (is_full || window == 0u || dist < window));
                        float sc = -1e30f;
                        if (vis) {
                            sc = float(s_i32[i]) * qk_mul;
                            if (maybe_has_rel && dist < E) {
                                if (rel_otf) {
                                    device const ushort* rp = r_proc + (ulong(head) * T_pad + ri) * p.d_rel;
                                    device const ushort* rpj = rel_proj_t + ulong(dist) * p.d_rel;
                                    float rb = 0.0f;
                                    for (uint j = 0u; j < p.d_rel; ++j) rb = fma(bf2f(rp[j]), bf2f(rpj[j]), rb);
                                    sc += float(bfloat(rb)) * LOG2E;
                                } else {
                                    sc += bf2f(rel_buf[(ulong(ri) * H + head) * E + dist]) * LOG2E;
                                }
                            }
                        }
                        s_ct[i] = sc;
                    }
                }
            }

            threadgroup float* red16 = &red16_sg[sg][0];
            auto mx_ct = qk_f_op.template get_row_reduction_destination_cooperative_tensor<decltype(r_ct32), decltype(sR0_p), float>();
            reduce_rows(s_ct, mx_ct, reduction_operation::max, -1e30f);
            #pragma unroll
            for (uint16_t i = 0; i < mx_ct.get_capacity(); ++i) {
                if (mx_ct.is_valid_element(i)) red16[mx_lr[i]] = mx_ct[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float my_fac = 1.0f;
            bool my_rescaled = false;
            if (lane < 16u) {
                const float mx = red16[lane];
                if (qbase + lane < T && mx > -1e29f && mx > my_m) {
                    my_fac = exp2(my_m - mx);
                    my_m = mx;
                    my_rescaled = true;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const bool rescaled = simd_any(my_rescaled);

            #pragma unroll
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) {
                    const uint tk = s_tk[i], lr = s_lr[i];
                    const float sc = s_ct[i];
                    const float mn = simd_shuffle(my_m, ushort(lr));
                    const bfloat bp = (sc > -1e29f) ? bfloat(exp2(sc - mn)) : bfloat(0.0f);
                    work_sg[sg][lr][tk] = bp;
                    s_ct[i] = float(bp);
                }
            }
            auto ls_ct = qk_f_op.template get_row_reduction_destination_cooperative_tensor<decltype(r_ct32), decltype(sR0_p), float>();
            reduce_rows(s_ct, ls_ct, reduction_operation::sum, 0.0f);
            #pragma unroll
            for (uint16_t i = 0; i < ls_ct.get_capacity(); ++i) {
                if (ls_ct.is_valid_element(i)) red16[mx_lr[i]] = ls_ct[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 16u) {
                const float ls = red16[lane];
                my_l = rescaled ? fma(my_l, my_fac, ls) : (my_l + ls);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sP = tP_sg.template slice<32, 16>(0, 0);
            p_ct.load(sP);

            if (rescaled) {
                #pragma unroll
                for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                    if (o0.is_valid_element(i)) {
                        const float fac = simd_shuffle(my_fac, ushort(o_lr[i]));
                        o0[i] *= fac; o1[i] *= fac; o2[i] *= fac; o3[i] *= fac;
                    }
                }
            }
            pv_op.run(p_ct, sV0, o0);
            pv_op.run(p_ct, sV1, o1);
            pv_op.run(p_ct, sV2, o2);
            pv_op.run(p_ct, sV3, o3);
        }

        if (has_next) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 256u) k_u4[tid] = pk0;
            if (pf_v_ok) {
                v_u4[(tid >> 4u) * 17u + (tid & 15u)] = pv0;
                if (tid < 128u) {
                    const uint u1 = tid + 384u;
                    v_u4[(u1 >> 4u) * 17u + (u1 & 15u)] = pv1;
                }
            } else {
                const uint key_n = (kt + 1u) * BK, kpos_n = kbase + key_n, nv_n = min(BK, kv_len - key_n);
                for (uint tk = sg; tk < BK; tk += NSG) {
                    float4 k4_u = float4(0.0f), v4 = float4(0.0f);
                    if (tk < nv_n) {
                        load_kv_unrotated_row(kpos_n + tk, kvh, lane, pos0, p,
                                              kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                              kv_hot_bf16, page_table, k_proc, v_proc, k4_u, v4);
                    }
                    *(threadgroup uint2*)(&v_tg[tk][lane * 4u]) = as_type<uint2>(bfloat4(v4));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_live) {
        auto write_o = [&](thread decltype(o0)& o_ct, uint d_base) {
            #pragma unroll
            for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
                if (o_ct.is_valid_element(i)) {
                    const uint lr = o_lr[i];
                    const uint ri = qbase + lr;
                    const uint d  = d_base + o_dc[i];
                    if (ri < T && d < D) {
                        const float l_inv = precise::divide(1.0f, simd_shuffle(my_l, ushort(lr)));
                        const float gz = bf2f(gate[ulong(ri) * p.nq_stride + head * D + d]);
                        const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gz));
                        out_gated[(ulong(ri) * H + head) * D + d] = f2bf_u(o_ct[i] * l_inv * sig);
                    }
                }
            }
        };
        write_o(o0, 0u);
        write_o(o1, 32u);
        write_o(o2, 64u);
        write_o(o3, 96u);
    }
}
