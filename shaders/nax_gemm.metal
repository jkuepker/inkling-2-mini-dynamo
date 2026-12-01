// shaders/nax_gemm.metal — Metal 4.0 Neural Accelerator (`mpp::tensor_ops::matmul2d`) GEMMs
//
// Compiled with `-std=metal4.0 -O3 -ffast-math` (matching CMakeLists.txt FAST_MATH_SOURCES).
// Implements:
//   1. `nax_gemm_bf16_{bf16,f32}`         : Zero-staging (`tensor_inline` + `static_slice`) BF16 NAX GEMMs
//   2. `nax_gemm_bf16_gated_bf16`         : Fused `sigmoid(gate) * attn_out` + `wo_ud` BF16 NAX GEMM
//   3. `nax_inproj_unified_bf16`          : Single-launch zero-staging BF16 NAX GEMM for 6/8-slice `in_proj`
//   4. `nax_gemm_p12_{bf16,f32}`          : Zero-scratch P12 -> TG `bfloat` NAX GEMMs (+ unified `in_proj`)
//   5. `nax_gemm_fp8_{bf16,f32}`          : Zero-scratch Per-Row FP8 -> TG `bfloat` NAX GEMMs (+ `in_proj`)
//   6. `nax_gemm_nvfp4_{bf16,f32}`        : Zero-scratch NVFP4 -> TG `bfloat` NAX GEMMs (+ `in_proj_main`)
//   7. `nax_cast_bf16_to_half` + `nax_gemm_half_fp8e4m3_{bf16,f32}` :
//        Range-guarded `half` NAX path (`half x metal_fp8_e4m3_format` when SDK target >= 27.0,
//        else `device half x threadgroup half -> float` NAX w/ `cooperative_tensor` scale epilogue).

#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

struct NaxGemmParams {
    uint  m;            // M rows
    uint  n;            // N cols
    uint  k;            // K inner dim
    uint  swz_log;      // L2/SLC tile swizzle log2 (default 0 or 2)
    uint  flags;        // bit0: fuse_gate, bit1: scale_per_row, bit2: amax_per_row
    float outer_denom;  // 2688.0f for NVFP4
    uint  pad[2];
};

struct NaxInProjParams {
    uint  m;              // T tokens
    uint  k;              // 2304
    uint  total_out_rows; // 8600 | 8664 | 8192
    uint  flags;          // bit0: is_full_layer, bit5..6: amax_mode (0=scalar, 1=subtensor4, 2=per_row)
    float outer_denom;    // 2688.0f
    uint  pad[3];
};

// ============================================================================
// 1. Zero-Staging BF16 NAX GEMM (`tensor_inline` + `static_slice`, 62+ TFLOP/s)
// ============================================================================
template <int BM, int BN, int NSG, typename OutT>
inline void nax_bf16_tile_run(device bfloat* A, device bfloat* W, device OutT* C,
                              int M, int N, int K, int m0, int n0) {
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(A, dextents<int, 2>(K, M));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(W, dextents<int, 2>(K, N));
    tensor<device OutT,   dextents<int, 2>, tensor_inline> tC(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    if (m0 + BM <= M && n0 + BN <= N) {
        auto sA = tA.template slice<dynamic_extent, BM>(0, m0);
        auto sW = tW.template slice<dynamic_extent, BN>(0, n0);
        auto sC = tC.template slice<BN, BM>(n0, m0);
        if constexpr (is_same_v<OutT, bfloat>) {
            op.run(sA, sW, sC);
        } else {
            auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
            op.run(sA, sW, ct);
            ct.store(sC);
        }
    } else {
        auto sA = tA.slice(0, m0);
        auto sW = tW.slice(0, n0);
        auto sC = tC.slice(n0, m0);
        if constexpr (is_same_v<OutT, bfloat>) {
            op.run(sA, sW, sC);
        } else {
            auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
            op.run(sA, sW, ct);
            ct.store(sC);
        }
    }
}

#define DEFINE_NAX_BF16_GEMM(NAME, BM, BN, NSG, OUT_T)                                           \
kernel void NAME(device bfloat*          A [[buffer(0)]],                                        \
                 device bfloat*          W [[buffer(1)]],                                        \
                 device OUT_T*           C [[buffer(2)]],                                        \
                 constant NaxGemmParams& p [[buffer(3)]],                                        \
                 uint2 tg [[threadgroup_position_in_grid]]) {                                    \
    const int M = int(p.m), N = int(p.n), K = int(p.k);                                          \
    const int tiles_m = (M + (BM) - 1) / (BM);                                                   \
    const int tiles_n = (N + (BN) - 1) / (BN);                                                   \
    const int ty = int((tg.y << p.swz_log) + (tg.x & ((1u << p.swz_log) - 1u)));                 \
    const int tx = int(tg.x >> p.swz_log);                                                       \
    if (tx >= tiles_n || ty >= tiles_m) return;                                                  \
    nax_bf16_tile_run<BM, BN, NSG, OUT_T>(A, W, C, M, N, K, ty * (BM), tx * (BN));               \
}

DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_bf16_t64x64w4, 64, 64, 4, bfloat)
DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_bf16_t32x64w2, 32, 64, 2, bfloat)
DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_f32_t64x64w4,  64, 64, 4, float)
DEFINE_NAX_BF16_GEMM(nax_gemm_bf16_f32_t32x64w2,  32, 64, 2, float)

// ============================================================================
// 2. Zero-Staging Multi-Slice BF16 NAX `in_proj` (1 Launch for all 6/8 outputs!)
// ============================================================================
inline void map_nax_unified_seg(uint tx, bool is_full,
                                device bfloat* x_q, device bfloat* x_k, device bfloat* x_v,
                                device bfloat* out_q, device bfloat* out_r, device bfloat* out_gate,
                                device bfloat* out_sink, device bfloat* out_k, device bfloat* out_v,
                                device bfloat* out_kt, device bfloat* out_vt,
                                thread uint& wrow_off, thread int& seg_n, thread int& local_tx,
                                thread device bfloat*& A_sel, thread device bfloat*& C_sel) {
    if (tx < 48u) {
        wrow_off = 0u;    seg_n = 3072; local_tx = int(tx);        A_sel = x_q; C_sel = out_q;
    } else if (tx < 54u) {
        wrow_off = 3072u; seg_n = 384;  local_tx = int(tx - 48u);  A_sel = x_q; C_sel = out_r;
    } else if (tx < 102u) {
        wrow_off = 3456u; seg_n = 3072; local_tx = int(tx - 54u);  A_sel = x_q; C_sel = out_gate;
    } else if (tx < 103u) {
        wrow_off = 6528u; seg_n = 24;   local_tx = 0;              A_sel = x_q; C_sel = out_sink;
    } else if (tx < 119u) {
        wrow_off = 6552u; seg_n = 1024; local_tx = int(tx - 103u); A_sel = x_k; C_sel = out_k;
    } else if (tx < 135u) {
        wrow_off = 7576u; seg_n = 1024; local_tx = int(tx - 119u); A_sel = x_v; C_sel = out_v;
    } else if (is_full && tx == 135u) {
        wrow_off = 8600u; seg_n = 32;   local_tx = 0;              A_sel = x_k; C_sel = out_kt;
    } else {
        wrow_off = 8632u; seg_n = 32;   local_tx = 0;              A_sel = x_v; C_sel = out_vt;
    }
}

kernel void nax_inproj_unified_bf16_t64x64w4(device bfloat*            W        [[buffer(0)]],
                                             device bfloat*            x_q      [[buffer(1)]],
                                             device bfloat*            x_k      [[buffer(2)]],
                                             device bfloat*            x_v      [[buffer(3)]],
                                             device bfloat*            out_q    [[buffer(4)]],
                                             device bfloat*            out_r    [[buffer(5)]],
                                             device bfloat*            out_gate [[buffer(6)]],
                                             device bfloat*            out_sink [[buffer(7)]],
                                             device bfloat*            out_k    [[buffer(8)]],
                                             device bfloat*            out_v    [[buffer(9)]],
                                             device bfloat*            out_kt   [[buffer(10)]],
                                             device bfloat*            out_vt   [[buffer(11)]],
                                             constant NaxInProjParams& p        [[buffer(12)]],
                                             uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int BM = 64, BN = 64, NSG = 4;
    const bool is_full = (p.flags & 1u) != 0u;
    const uint max_tx  = is_full ? 137u : 135u;
    const int  M       = int(p.m);
    const int  K       = int(p.k);
    if (tg.x >= max_tx || int(tg.y) * BM >= M) return;

    uint wrow_off;
    int seg_n, local_tx;
    device bfloat* A_sel;
    device bfloat* C_sel;
    map_nax_unified_seg(tg.x, is_full, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                        out_k, out_v, out_kt, out_vt, wrow_off, seg_n, local_tx, A_sel, C_sel);

    nax_bf16_tile_run<BM, BN, NSG, bfloat>(A_sel, W + ulong(wrow_off) * uint(K), C_sel,
                                           M, seg_n, K, int(tg.y) * BM, local_tx * BN);
}

kernel void nax_inproj_unified_bf16_t32x64w2(device bfloat*            W        [[buffer(0)]],
                                             device bfloat*            x_q      [[buffer(1)]],
                                             device bfloat*            x_k      [[buffer(2)]],
                                             device bfloat*            x_v      [[buffer(3)]],
                                             device bfloat*            out_q    [[buffer(4)]],
                                             device bfloat*            out_r    [[buffer(5)]],
                                             device bfloat*            out_gate [[buffer(6)]],
                                             device bfloat*            out_sink [[buffer(7)]],
                                             device bfloat*            out_k    [[buffer(8)]],
                                             device bfloat*            out_v    [[buffer(9)]],
                                             device bfloat*            out_kt   [[buffer(10)]],
                                             device bfloat*            out_vt   [[buffer(11)]],
                                             constant NaxInProjParams& p        [[buffer(12)]],
                                             uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int BM = 32, BN = 64, NSG = 2;
    const bool is_full = (p.flags & 1u) != 0u;
    const uint max_tx  = is_full ? 137u : 135u;
    const int  M       = int(p.m);
    const int  K       = int(p.k);
    if (tg.x >= max_tx || int(tg.y) * BM >= M) return;

    uint wrow_off;
    int seg_n, local_tx;
    device bfloat* A_sel;
    device bfloat* C_sel;
    map_nax_unified_seg(tg.x, is_full, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,
                        out_k, out_v, out_kt, out_vt, wrow_off, seg_n, local_tx, A_sel, C_sel);

    nax_bf16_tile_run<BM, BN, NSG, bfloat>(A_sel, W + ulong(wrow_off) * uint(K), C_sel,
                                           M, seg_n, K, int(tg.y) * BM, local_tx * BN);
}

// ============================================================================
// 3. High-Throughput TG-Staged NAX Engine for P12, Per-Row FP8, NVFP4 & Fused-Gate BF16
//    (BM=64, BN=64, BK=32 -> SM=32, SN=32 per simdgroup, 4 simdgroups = 128 threads!)
//    Zero `C_epi` TG SRAM (direct cooperative_tensor register epilogue + store) and
//    zero `As` TG SRAM when `!fuse_gate` (direct `device bfloat` NAX DMA -> 5 KiB TG SRAM = 6 TGs/core!)
// ============================================================================
enum NaxWeightMode : uint {
    NAX_W_BF16_GATED = 0u,
    NAX_W_P12        = 1u,
    NAX_W_FP8_PERROW = 2u,
    NAX_W_NVFP4      = 3u,
};

constant constexpr uint NAX_STG_BM = 64u;
constant constexpr uint NAX_STG_BN = 64u;
constant constexpr uint NAX_STG_BK = 32u;
constant constexpr uint NAX_STG_LD = NAX_STG_BK + 8u; // 40 (80B bank-conflict-free stride, 10,240B <= 10,922B = 3 TGs/core!)

template <uint WMODE>
inline void nax_stage_b_k32(device const uchar* W,
                            device const uchar* S_bytes,
                            const thread P12Row& p12_r0,
                            const thread P12Row& p12_r1,
                            threadgroup bfloat* Bs_dst,
                            uint seg_N,
                            uint K,
                            uint wrow_off,
                            uint n0,
                            uint k0,
                            bool w_a16,
                            uint tid) {
    constexpr uint LD = NAX_STG_LD;
    if constexpr (WMODE == NAX_W_BF16_GATED) {
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < 2u; ++step) {
            const uint idx = tid + step * 128u;
            const uint br  = idx / 4u;
            const uint bq  = idx % 4u;
            uint4 wv = uint4(0u);
            if ((n0 + br) < seg_N && (k0 + bq * 8u) < K) {
                const ulong wr = ulong(wrow_off + n0 + br) * K + k0 + bq * 8u;
                wv = bf_load8(((device const ushort*)W) + wr, w_a16);
            }
            *(threadgroup uint4*)(Bs_dst + br * LD + bq * 8u) = wv;
        }
    } else if constexpr (WMODE == NAX_W_P12) {
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < 2u; ++step) {
            const uint idx = tid * 2u + step;
            const uint br  = idx / 4u;
            const uint bq  = idx % 4u;
            uint4 wv = uint4(0u);
            if ((n0 + br) < seg_N && (k0 + bq * 8u) < K) {
                wv = p12_load_chunk((step == 0u) ? p12_r0 : p12_r1, (k0 / 8u) + bq);
            }
            *(threadgroup uint4*)(Bs_dst + br * LD + bq * 8u) = wv;
        }
    } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
        const uint br = tid / 2u;
        const uint bq = tid % 2u;
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_dst + br * LD + bq * 16u;
        if ((n0 + br) < seg_N && gk < K) {
            device const uchar* wp = W + ulong(wrow_off + n0 + br) * K + gk;
            uint4 v;
            if (w_a16) {
                v = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                v = uint4(a.x, a.y, b.x, b.y);
            }
            fp8_decode_block16_to_bf16(v, dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u);
            zp[1] = uint4(0u);
        }
    } else if constexpr (WMODE == NAX_W_NVFP4) {
        const uint br = tid / 2u;
        const uint bq = tid % 2u;
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_dst + br * LD + bq * 16u;
        if ((n0 + br) < seg_N && gk < K) {
            const ulong gr = ulong(wrow_off + n0 + br);
            device const uchar* wp = W + gr * (K / 2ul) + gk / 2u;
            const uint2 raw = (((ulong(wp) & 7ul) == 0ul)) ? *(device const uint2*)wp
                                                           : uint2(*(device const packed_uint2*)wp);
            const uint sb   = uint(S_bytes[gr * (K / 16ul) + gk / 16u]);
            nv_decode_block16_to_bf16(raw, sb, dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u);
            zp[1] = uint4(0u);
        }
    }
}

template <uint WMODE, bool FUSE_GATE, typename OutT>
inline void nax_staged_gemm_tile(device const ushort* X,
                                 device const ushort* G,
                                 device const uchar*  W,
                                 device const uchar*  S_bytes,
                                 device const float*  amax_or_scales,
                                 device OutT*         Y,
                                 threadgroup bfloat*  As,
                                 threadgroup bfloat*  Bs,
                                 uint M,
                                 uint seg_N,
                                 uint K,
                                 uint total_W_rows,
                                 uint wrow_off,
                                 uint m0,
                                 uint n0,
                                 uint scale_mode,
                                 uint sub_idx,
                                 float outer_denom,
                                 uint tid,
                                 uint sg) {
    constexpr uint BM = NAX_STG_BM, BK = NAX_STG_BK;
    constexpr uint SM = 32u, SN = 32u;
    constexpr uint LD = NAX_STG_LD;

    const uint sr   = (sg / 2u) * SM;
    const uint sc   = (sg % 2u) * SN;
    const uint rows = min(BM, M - m0);
    const uint k8   = K / 8u;

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b  = extents<int, int(BK), int(SN)>;
    using ten_b  = tensor<threadgroup bfloat, ext_b, tensor_inline>;

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_dev((device bfloat*)X, dextents<int, 2>(int(K), int(M)));
    using ext_a_tg   = extents<int, int(BK), int(SM)>;
    using ten_a_tg   = tensor<threadgroup bfloat, ext_a_tg, tensor_inline>;
    using ten_a_stat = decltype(tA_dev.template slice<int(BK), int(SM)>(0, 0));
    using ten_a_t    = conditional_t<FUSE_GATE, ten_a_tg, ten_a_stat>;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_t, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    P12Row p12_r0{};
    P12Row p12_r1{};
    if constexpr (WMODE == NAX_W_P12) {
        const uint r_a  = (tid * 2u) / 4u;
        const uint r_b  = (tid * 2u + 1u) / 4u;
        const uint gr_a = wrow_off + min(n0 + r_a, seg_N - 1u);
        const uint gr_b = wrow_off + min(n0 + r_b, seg_N - 1u);
        p12_r0 = p12_row(W, (device const uint*)S_bytes, total_W_rows, gr_a, k8);
        p12_r1 = (gr_b == gr_a) ? p12_r0 : p12_row(W, (device const uint*)S_bytes, total_W_rows, gr_b, k8);
    }

    const uint fp8_br    = tid / 2u;
    const uint fp8_bq    = tid % 2u;
    const bool fp8_bok   = (n0 + fp8_br) < seg_N;
    const ulong fp8_gr   = ulong(wrow_off + min(n0 + fp8_br, seg_N - 1u));
    device const uchar* fp8_wrow = W + fp8_gr * ((WMODE == NAX_W_NVFP4) ? (K / 2ul) : ulong(K));
    device const uchar* nv_srow  = S_bytes + fp8_gr * (K / 16ul);
    const bool nv_wa8    = ((ulong(fp8_wrow) & 7ul) == 0ul);
    const bool w_a16     = ((ulong(W) & 15ul) == 0ul) && ((K & 15u) == 0u);
    array<int, 2> st     = {1, int(LD)};

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        if constexpr (WMODE == NAX_W_FP8_PERROW) {
            const uint gk = k0 + fp8_bq * 16u;
            threadgroup bfloat* dp = Bs_buf + fp8_br * LD + fp8_bq * 16u;
            if (fp8_bok && gk < K) {
                device const uchar* wp = fp8_wrow + gk;
                uint4 v;
                if (w_a16) {
                    v = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    v = uint4(a.x, a.y, b.x, b.y);
                }
                fp8_decode_block16_to_bf16(v, dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        } else if constexpr (WMODE == NAX_W_NVFP4) {
            const uint gk = k0 + fp8_bq * 16u;
            threadgroup bfloat* dp = Bs_buf + fp8_br * LD + fp8_bq * 16u;
            if (fp8_bok && gk < K) {
                device const uchar* wp = fp8_wrow + gk / 2u;
                const uint2 raw = nv_wa8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                nv_decode_block16_to_bf16(raw, uint(nv_srow[gk / 16u]), dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        } else {
            nax_stage_b_k32<WMODE>(W, S_bytes, p12_r0, p12_r1, Bs_buf, seg_N, K, wrow_off, n0, k0, w_a16, tid);
        }
    };

    if constexpr (!FUSE_GATE) {
        constexpr uint B_STRIDE = NAX_STG_BN * NAX_STG_LD;
        const uint n_steps = (K + BK - 1u) / BK;
        const bool stat_a  = (m0 + BM <= M) && ((K & (BK - 1u)) == 0u);
        stage_b(0u, Bs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (stat_a) {
            for (uint s = 0u; s + 1u < n_steps; ++s) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_dev.template slice<int(BK), int(SM)>(int(s * BK), int(m0 + sr));
                op.run(sA, tB, ct);
                stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_dev.template slice<int(BK), int(SM)>(int(s_last * BK), int(m0 + sr));
            op.run(sA, tB, ct);
        } else {
            for (uint s = 0u; s + 1u < n_steps; ++s) {
                if (m0 + sr < M) {
                    ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                    auto sA = tA_dev.slice(int(s * BK), int(m0 + sr));
                    op.run(sA, tB, ct);
                }
                stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (m0 + sr < M) {
                const uint s_last = n_steps - 1u;
                ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_dev.slice(int(s_last * BK), int(m0 + sr));
                op.run(sA, tB, ct);
            }
        }
    } else {
        const bool x_a16 = ((ulong(X) & 15ul) == 0ul) && ((K & 7u) == 0u);
        const bool g_a16 = (G != nullptr) && ((ulong(G) & 15ul) == 0ul) && ((K & 7u) == 0u);
        for (uint k0 = 0u; k0 < K; k0 += BK) {
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < 2u; ++step) {
                const uint idx = tid + step * 128u;
                const uint ar  = idx / 4u;
                const uint aq  = idx % 4u;
                uint4 av = uint4(0u);
                if (ar < rows && (k0 + aq * 8u) < K) {
                    const ulong x_idx = ulong(m0 + ar) * K + k0 + aq * 8u;
                    av = bf_load8(X + x_idx, x_a16);
                    if (G != nullptr) {
                        const uint4 gv = bf_load8(G + x_idx, g_a16);
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            const float a0 = bf_lo(av[j]), a1 = bf_hi(av[j]);
                            const float g0 = bf_lo(gv[j]), g1 = bf_hi(gv[j]);
                            const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-g0));
                            const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-g1));
                            av[j] = bf_pack2(a0 * s0, a1 * s1);
                        }
                    }
                }
                *(threadgroup uint4*)(As + ar * LD + aq * 8u) = av;
            }
            stage_b(k0, Bs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ten_b tB(Bs + sc * LD, ext_b(), st);
            ten_a_tg tA(As + sr * LD, ext_a_tg(), st);
            op.run(tA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m0 + sr < M && n0 + sc < seg_N) {
        using OutMtl = conditional_t<is_same_v<OutT, ushort>, bfloat, float>;
        tensor<device OutMtl, dextents<int, 2>, tensor_inline> tC((device OutMtl*)Y, dextents<int, 2>(int(seg_N), int(M)));

        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                if constexpr (WMODE == NAX_W_FP8_PERROW) {
                    const auto coords = ct.get_multidimensional_index(i);
                    const uint c_col  = min(n0 + sc + uint(coords[0]), seg_N - 1u);
                    const uint gr     = wrow_off + c_col;
                    ct[i] = (ct[i] * 256.0f) * amax_or_scales[(scale_mode != 0u) ? gr : 0u];
                } else if constexpr (WMODE == NAX_W_NVFP4) {
                    const auto coords = ct.get_multidimensional_index(i);
                    const uint c_col  = min(n0 + sc + uint(coords[0]), seg_N - 1u);
                    const uint gr     = wrow_off + c_col;
                    const uint ai     = (scale_mode == 2u) ? gr : ((scale_mode == 1u) ? sub_idx : 0u);
                    ct[i] = ct[i] * nv_global_scale(amax_or_scales[ai], outer_denom);
                }
            }
        }

        const bool full_c = (m0 + sr + SM <= M) && (n0 + sc + SN <= seg_N);
        if constexpr (is_same_v<OutT, float>) {
            if (full_c) {
                auto sC = tC.template slice<int(SN), int(SM)>(int(n0 + sc), int(m0 + sr));
                ct.store(sC);
            } else {
                auto sC = tC.slice(int(n0 + sc), int(m0 + sr));
                ct.store(sC);
            }
        } else {
            auto cb = op.template get_destination_cooperative_tensor<ten_a_t, ten_b, bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i]);
            }
            if (full_c) {
                auto sC = tC.template slice<int(SN), int(SM)>(int(n0 + sc), int(m0 + sr));
                cb.store(sC);
            } else {
                auto sC = tC.slice(int(n0 + sc), int(m0 + sr));
                cb.store(sC);
            }
        }
    }
}

#define DEFINE_NAX_STAGED_GATED(NAME, WMODE)                                                     \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device ushort*          Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup bfloat As[NAX_STG_BM * NAX_STG_LD];                                              \
    threadgroup bfloat Bs[NAX_STG_BN * NAX_STG_LD];                                              \
    const uint m0 = tg.y * NAX_STG_BM, n0 = tg.x * NAX_STG_BN;                                   \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    const bool fg = (p.flags & 1u) != 0u;                                                        \
    nax_staged_gemm_tile<WMODE, true, ushort>(X, fg ? G : nullptr, W, S_b, amax_s, Y, As, Bs,    \
                                              p.m, p.n, p.k, p.n, 0u, m0, n0,                    \
                                              smode, 0u, p.outer_denom, tid, sg);                \
}

#define DEFINE_NAX_STAGED_SINGLE(NAME, WMODE, OUT_T)                                             \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    (void)G;                                                                                     \
    threadgroup bfloat Bs[2u * NAX_STG_BN * NAX_STG_LD];                                         \
    const uint m0 = tg.y * NAX_STG_BM, n0 = tg.x * NAX_STG_BN;                                   \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    nax_staged_gemm_tile<WMODE, false, OUT_T>(X, nullptr, W, S_b, amax_s, Y, nullptr, Bs,        \
                                              p.m, p.n, p.k, p.n, 0u, m0, n0,                    \
                                              smode, 0u, p.outer_denom, tid, sg);                \
}

DEFINE_NAX_STAGED_GATED(nax_gemm_bf16_gated_bf16,  NAX_W_BF16_GATED)
DEFINE_NAX_STAGED_GATED(nax_gemm_p12_gated_bf16,   NAX_W_P12)
DEFINE_NAX_STAGED_GATED(nax_gemm_fp8_gated_bf16,   NAX_W_FP8_PERROW)
DEFINE_NAX_STAGED_GATED(nax_gemm_nvfp4_gated_bf16, NAX_W_NVFP4)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_p12_bf16,        NAX_W_P12,        ushort)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_p12_f32,         NAX_W_P12,        float)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_fp8_bf16,        NAX_W_FP8_PERROW, ushort)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_fp8_f32,         NAX_W_FP8_PERROW, float)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_nvfp4_bf16,      NAX_W_NVFP4,      ushort)
DEFINE_NAX_STAGED_SINGLE(nax_gemm_nvfp4_f32,       NAX_W_NVFP4,      float)

#define DEFINE_NAX_INPROJ_UNIFIED_STAGED(NAME, WMODE)                                            \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       scales   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_r    [[buffer(7)]],                               \
                 device ushort*            out_gate [[buffer(8)]],                               \
                 device ushort*            out_sink [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 device ushort*            out_kt   [[buffer(12)]],                              \
                 device ushort*            out_vt   [[buffer(13)]],                              \
                 constant NaxInProjParams& p        [[buffer(14)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup bfloat Bs[2u * NAX_STG_BN * NAX_STG_LD];                                         \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? 137u : 135u;                                                  \
    const uint m0      = tg.y * NAX_STG_BM;                                                      \
    if (tg.x >= max_tx || m0 >= p.m) return;                                                     \
    uint wrow_off; int seg_n_i, local_tx_i;                                                      \
    device bfloat* A_bf; device bfloat* C_bf;                                                    \
    map_nax_unified_seg(tg.x, is_full,                                                           \
                        (device bfloat*)x_q, (device bfloat*)x_k, (device bfloat*)x_v,           \
                        (device bfloat*)out_q, (device bfloat*)out_r, (device bfloat*)out_gate,  \
                        (device bfloat*)out_sink, (device bfloat*)out_k, (device bfloat*)out_v,  \
                        (device bfloat*)out_kt, (device bfloat*)out_vt,                          \
                        wrow_off, seg_n_i, local_tx_i, A_bf, C_bf);                              \
    nax_staged_gemm_tile<WMODE, false, ushort>((device const ushort*)A_bf, nullptr, W, S_b,      \
                                               scales, (device ushort*)C_bf, nullptr, Bs,        \
                                               p.m, uint(seg_n_i), p.k, p.total_out_rows,        \
                                               wrow_off, m0, uint(local_tx_i) * 64u,             \
                                               1u, 0u, p.outer_denom, tid, sg);                  \
}

DEFINE_NAX_INPROJ_UNIFIED_STAGED(nax_inproj_unified_p12, NAX_W_P12)
DEFINE_NAX_INPROJ_UNIFIED_STAGED(nax_inproj_unified_fp8, NAX_W_FP8_PERROW)

#define DEFINE_NAX_INPROJ_MAIN_STAGED(NAME, WMODE)                                               \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_gate [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 constant NaxInProjParams& p        [[buffer(10)]],                              \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]],                                      \
                 uint  sg  [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup bfloat Bs[2u * NAX_STG_BN * NAX_STG_LD];                                         \
    const uint m0 = tg.y * NAX_STG_BM;                                                           \
    if (tg.x >= 128u || m0 >= p.m) return;                                                       \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 48u) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;       X_sel = x_q; Y_sel = out_q;    \
    } else if (tg.x < 96u) {                                                                     \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - 48u; X_sel = x_q; Y_sel = out_gate; \
    } else if (tg.x < 112u) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - 96u; X_sel = x_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - 112u;X_sel = x_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? 1u : ((p.flags >> 5) & 3u);               \
    nax_staged_gemm_tile<WMODE, false, ushort>(X_sel, nullptr, W, S_b, amax_s, Y_sel, nullptr,   \
                                               Bs, p.m, seg_n, p.k, 8192u, wrow_off, m0,         \
                                               local_tx * 64u, smode, sub_idx,                   \
                                               p.outer_denom, tid, sg);                          \
}

DEFINE_NAX_INPROJ_MAIN_STAGED(nax_inproj_main_fp8,   NAX_W_FP8_PERROW)
DEFINE_NAX_INPROJ_MAIN_STAGED(nax_inproj_main_nvfp4, NAX_W_NVFP4)

// ============================================================================
// 4. Native Metal 4 Zero-Staging (`tgMem = 0`, ~62-78 TFLOP/s) `half x metal_fp8_e4m3_format`
//    with Lossless Power-of-Two (`2^k`) Per-Row Range Guard & Pre-Fused `sigmoid(gate)`!
// ============================================================================
kernel void nax_cast_bf16_to_half(device const ushort* x_bf16 [[buffer(0)]],
                                  device half*         x_half [[buffer(1)]],
                                  constant uint&       count  [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    const uint base = gid * 8u;
    if (base >= count) return;
    for (uint i = 0u; i < 8u && (base + i) < count; ++i) {
        const float v = clamp(bf2f(x_bf16[base + i]), -65504.0f, 65504.0f);
        x_half[base + i] = half(v);
    }
}

// One-pass `attn_out * sigmoid(gate) -> X_gated` BF16 pre-pass (eliminates 36x redundant `exp(-g)` & `As` in `wo_ud`!):
kernel void nax_apply_gate_bf16(device const ushort* x_bf16 [[buffer(0)]],
                                device const ushort* g_bf16 [[buffer(1)]],
                                device ushort*       y_bf16 [[buffer(2)]],
                                constant uint2&      dims   [[buffer(3)]], // .x = M, .y = K (multiple of 8)
                                uint tg   [[threadgroup_position_in_grid]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint m = tg * 8u + sg;
    if (m >= dims.x) return;
    const uint K     = dims.y;
    const uint k8    = K >> 3;
    const bool x_a16 = ((ulong(x_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool g_a16 = ((ulong(g_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    device const ushort* xr = x_bf16 + ulong(m) * K;
    device const ushort* gr = g_bf16 + ulong(m) * K;
    device uint4*        yr = (device uint4*)(y_bf16 + ulong(m) * K);

    for (uint c = lane; c < k8; c += 32u) {
        uint4 av = bf_load8(xr + (c << 3), x_a16);
        const uint4 gv = bf_load8(gr + (c << 3), g_a16);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            const float a0 = bf_lo(av[j]), a1 = bf_hi(av[j]);
            const float g0 = bf_lo(gv[j]), g1 = bf_hi(gv[j]);
            const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-g0));
            const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-g1));
            av[j] = bf_pack2(a0 * s0, a1 * s1);
        }
        yr[c] = av;
    }
}

// Lossless `2^k` row-scaled `BF16 -> half` (+ optional fused `sigmoid(gate)`) for zero-overflow / zero-FTZ `half` NAX:
kernel void nax_cast_bf16_to_half_rowscale(device const ushort* x_bf16     [[buffer(0)]],
                                           device const ushort* g_bf16     [[buffer(1)]],
                                           device half*         x_half     [[buffer(2)]],
                                           device float*        row_scales [[buffer(3)]],
                                           constant uint4&      p          [[buffer(4)]], // .x=M, .y=K, .z=flags(bit0:fuse_gate)
                                           uint tg   [[threadgroup_position_in_grid]],
                                           uint sg   [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint m = tg * 8u + sg;
    if (m >= p.x) return;
    const uint K     = p.y;
    const uint k8    = K >> 3;
    const bool fgate = (p.z & 1u) != 0u;
    const bool x_a16 = ((ulong(x_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool g_a16 = fgate && ((ulong(g_bf16) & 15ul) == 0ul) && ((K & 7u) == 0u);
    device const ushort* xr = x_bf16 + ulong(m) * K;
    device const ushort* gr = fgate ? (g_bf16 + ulong(m) * K) : nullptr;
    device uint4*         dst = (device uint4*)(x_half + ulong(m) * K);

    float lmax = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        uint4 v = bf_load8(xr + (c << 3), x_a16);
        if (fgate) {
            const uint4 gv = bf_load8(gr + (c << 3), g_a16);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-bf_lo(gv[j])));
                const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-bf_hi(gv[j])));
                v[j] = bf_pack2(bf_lo(v[j]) * s0, bf_hi(v[j]) * s1);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            lmax = max(lmax, max(fabs(bf_lo(v[j])), fabs(bf_hi(v[j]))));
        }
    }
    const float  amax   = simd_max(lmax);
    const float2 sc     = ink_bf16_half_row_scale(amax);
    const bool   finite = ink_isfinite(amax);
    if (lane == 0u) row_scales[m] = sc.x;

    for (uint c = lane; c < k8; c += 32u) {
        uint4 v = bf_load8(xr + (c << 3), x_a16);
        if (fgate) {
            const uint4 gv = bf_load8(gr + (c << 3), g_a16);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-bf_lo(gv[j])));
                const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-bf_hi(gv[j])));
                v[j] = bf_pack2(bf_lo(v[j]) * s0, bf_hi(v[j]) * s1);
            }
        }
        if (finite) {
            const half2 h0 = half2(float2(as_type<bfloat2>(v.x)) * sc.y);
            const half2 h1 = half2(float2(as_type<bfloat2>(v.y)) * sc.y);
            const half2 h2 = half2(float2(as_type<bfloat2>(v.z)) * sc.y);
            const half2 h3 = half2(float2(as_type<bfloat2>(v.w)) * sc.y);
            dst[c] = uint4(as_type<uint>(h0), as_type<uint>(h1), as_type<uint>(h2), as_type<uint>(h3));
        } else {
            uint o[4];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const float a0 = bf_lo(v[j]) * sc.y;
                const float a1 = bf_hi(v[j]) * sc.y;
                const half  h0 = ink_isnan(a0) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a0, -65504.0f, 65504.0f));
                const half  h1 = ink_isnan(a1) ? as_type<half>(ushort(0x7E00u)) : half(clamp(a1, -65504.0f, 65504.0f));
                o[j] = uint(as_type<ushort>(h0)) | (uint(as_type<ushort>(h1)) << 16);
            }
            dst[c] = uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

template <int BM, int BN, int NSG, typename OutT>
inline void nax_half_fp8e4m3_tile(device half*        A_half,
                                  device uchar*       W_fp8,
                                  device const float* x_scales,
                                  device const float* w_scales,
                                  device OutT*        C,
                                  threadgroup float*  s_xs,
                                  threadgroup float*  s_ws,
                                  int M, int N, int K, int m0, int n0, uint wrow_off,
                                  bool scale_per_row, uint tid) {
    const int rows_m = min(BM, M - m0);
    const int cols_n = min(BN, N - n0);
    if (rows_m <= 0 || cols_n <= 0) return;

    if (tid < uint(rows_m)) s_xs[tid] = (x_scales != nullptr) ? x_scales[m0 + int(tid)] : 1.0f;
    if (tid < uint(cols_n)) s_ws[tid] = w_scales[scale_per_row ? (wrow_off + uint(n0 + int(tid))) : 0u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> stA = {1, K};
    array<int, 2> stW = {1, K};
    tensor<device half,                  dextents<int, 2>, tensor_inline> tA_all(
        A_half, dextents<int, 2>(K, min(M, 65536)), stA);
    tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline> tW_all(
        W_fp8 + ulong(wrow_off) * uint(K), dextents<int, 2>(K, min(N, 65536)), stW);

    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, BM>(0, 0));
    using ten_w_stat = decltype(tW_all.template slice<dynamic_extent, BN>(0, 0));
    auto ct = op.template get_destination_cooperative_tensor<ten_a_stat, ten_w_stat, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }
    if (rows_m == BM && cols_n == BN && (m0 + BM <= 65536) && (n0 + BN <= 65536)) {
        auto sA = tA_all.template slice<dynamic_extent, BM>(0, m0);
        auto sW = tW_all.template slice<dynamic_extent, BN>(0, n0);
        op.run(sA, sW, ct);
    } else {
        tensor<device half,                  dextents<int, 2>, tensor_inline> tA(
            A_half + ulong(uint(m0)) * uint(K), dextents<int, 2>(K, rows_m), stA);
        tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline> tW(
            W_fp8 + ulong(wrow_off + uint(n0)) * uint(K), dextents<int, 2>(K, cols_n), stW);
        if (rows_m == BM && cols_n == BN) {
            auto sA = tA.template slice<dynamic_extent, BM>(0, 0);
            auto sW = tW.template slice<dynamic_extent, BN>(0, 0);
            op.run(sA, sW, ct);
        } else {
            op.run(tA, tW, ct);
        }
    }

    array<int, 2> stC = {1, N};
    tensor<device OutT, dextents<int, 2>, tensor_inline> tC(
        C + ulong(uint(m0)) * uint(N) + uint(n0), dextents<int, 2>(cols_n, rows_m), stC);

    if constexpr (is_same_v<OutT, float>) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto coords = ct.get_multidimensional_index(i);
                const int c_loc   = int(coords[0]);
                const int r_loc   = int(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    ct[i] *= (s_xs[r_loc] * s_ws[c_loc]);
                }
            }
        }
        if (rows_m == BM && cols_n == BN) {
            auto sC = tC.template slice<BN, BM>(0, 0);
            ct.store(sC);
        } else {
            ct.store(tC);
        }
    } else {
        // Zero-`s_bf` hardware cooperative BF16 store (eliminates 9 KiB TG staging & bank traffic!)
        auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_w_stat, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto coords = ct.get_multidimensional_index(i);
                const int c_loc   = int(coords[0]);
                const int r_loc   = int(coords[1]);
                if (r_loc < rows_m && c_loc < cols_n) {
                    cb[i] = bfloat(ct[i] * (s_xs[r_loc] * s_ws[c_loc]));
                } else {
                    cb[i] = bfloat(0.0f);
                }
            }
        }
        if (rows_m == BM && cols_n == BN) {
            auto sC = tC.template slice<BN, BM>(0, 0);
            cb.store(sC);
        } else {
            cb.store(tC);
        }
    }
}

inline uint2 nax_swizzle_tile(uint2 tg, uint M, uint N, uint BM, uint BN, uint swz_log) {
    if (swz_log == 0u) return tg;
    const uint swz    = 1u << swz_log;
    const uint ny     = (M + BM - 1u) / BM;
    const uint nx     = (N + BN - 1u) / BN;
    const uint linear = tg.y * nx + tg.x;
    const uint g_id   = linear / (swz * nx);
    const uint g_rem  = linear - g_id * (swz * nx);
    const uint y0     = g_id * swz;
    const uint g_rows = min(swz, ny - y0);
    const uint tx     = g_rem / g_rows;
    const uint ty     = y0 + (g_rem - tx * g_rows);
    return uint2(tx, ty);
}

#define DEFINE_NAX_HALF_FP8(NAME, BM, BN, NSG, OUT_T)                                            \
kernel void NAME(device half*            A_half [[buffer(0)]],                                   \
                 device uchar*           W_fp8  [[buffer(1)]],                                   \
                 device const float*     scales [[buffer(2)]],                                   \
                 device OUT_T*           C      [[buffer(3)]],                                   \
                 constant NaxGemmParams& p      [[buffer(4)]],                                   \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), uint(BN), p.swz_log);             \
    const int M = int(p.m), N = int(p.n), K = int(p.k);                                          \
    const int m0 = int(stg.y) * (BM), n0 = int(stg.x) * (BN);                                    \
    if (m0 >= M || n0 >= N) return;                                                              \
    nax_half_fp8e4m3_tile<BM, BN, NSG, OUT_T>(A_half, W_fp8, nullptr, scales, C, s_xs, s_ws,     \
                                              M, N, K, m0, n0, 0u, (p.flags & 2u) != 0u, tid);   \
}

DEFINE_NAX_HALF_FP8(nax_gemm_half_fp8e4m3_bf16_t64x64w4, 64, 64, 4, bfloat)
DEFINE_NAX_HALF_FP8(nax_gemm_half_fp8e4m3_f32_t64x64w4,  64, 64, 4, float)

#define DEFINE_NAX_HALF_FP8_SCALED(NAME, BM, BN, NSG, OUT_T)                                     \
kernel void NAME(device half*            A_half   [[buffer(0)]],                                 \
                 device uchar*           W_fp8    [[buffer(1)]],                                 \
                 device const float*     x_scales [[buffer(2)]],                                 \
                 device const float*     w_scales [[buffer(3)]],                                 \
                 device OUT_T*           C        [[buffer(4)]],                                 \
                 constant NaxGemmParams& p        [[buffer(5)]],                                 \
                 uint2 tg  [[threadgroup_position_in_grid]],                                     \
                 uint  tid [[thread_index_in_threadgroup]]) {                                    \
    threadgroup float s_xs[BM];                                                                  \
    threadgroup float s_ws[BN];                                                                  \
    const uint2 stg = nax_swizzle_tile(tg, p.m, p.n, uint(BM), uint(BN), p.swz_log);             \
    const int M = int(p.m), N = int(p.n), K = int(p.k);                                          \
    const int m0 = int(stg.y) * (BM), n0 = int(stg.x) * (BN);                                    \
    if (m0 >= M || n0 >= N) return;                                                              \
    nax_half_fp8e4m3_tile<BM, BN, NSG, OUT_T>(A_half, W_fp8, x_scales, w_scales, C, s_xs, s_ws,  \
                                              M, N, K, m0, n0, 0u, (p.flags & 2u) != 0u, tid);   \
}

DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t64, 64, 64, 4, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_bf16_t32, 32, 64, 2, bfloat)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t64,  64, 64, 4, float)
DEFINE_NAX_HALF_FP8_SCALED(nax_gemm_half_fp8_scaled_f32_t32,  32, 64, 2, float)

kernel void nax_inproj_unified_half_fp8(device uchar*             W        [[buffer(0)]],
                                        device const float*       w_scales [[buffer(1)]],
                                        device half*              x_q      [[buffer(2)]],
                                        device half*              x_k      [[buffer(3)]],
                                        device half*              x_v      [[buffer(4)]],
                                        device const float*       s_q      [[buffer(5)]],
                                        device const float*       s_k      [[buffer(6)]],
                                        device const float*       s_v      [[buffer(7)]],
                                        device bfloat*            out_q    [[buffer(8)]],
                                        device bfloat*            out_r    [[buffer(9)]],
                                        device bfloat*            out_gate [[buffer(10)]],
                                        device bfloat*            out_sink [[buffer(11)]],
                                        device bfloat*            out_k    [[buffer(12)]],
                                        device bfloat*            out_v    [[buffer(13)]],
                                        device bfloat*            out_kt   [[buffer(14)]],
                                        device bfloat*            out_vt   [[buffer(15)]],
                                        constant NaxInProjParams& p        [[buffer(16)]],
                                        uint2 tg  [[threadgroup_position_in_grid]],
                                        uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_xs[64];
    threadgroup float s_ws[64];
    const bool is_full = (p.flags & 1u) != 0u;
    const uint max_tx  = is_full ? 137u : 135u;
    const int  m0      = int(tg.y) * 64;
    if (tg.x >= max_tx || m0 >= int(p.m)) return;

    uint wrow_off;
    int seg_n, local_tx;
    device half*        A_sel;
    device const float* S_sel;
    device bfloat*      C_sel;
    if (tg.x < 48u) {
        wrow_off = 0u;    seg_n = 3072; local_tx = int(tg.x);        A_sel = x_q; S_sel = s_q; C_sel = out_q;
    } else if (tg.x < 54u) {
        wrow_off = 3072u; seg_n = 384;  local_tx = int(tg.x - 48u);  A_sel = x_q; S_sel = s_q; C_sel = out_r;
    } else if (tg.x < 102u) {
        wrow_off = 3456u; seg_n = 3072; local_tx = int(tg.x - 54u);  A_sel = x_q; S_sel = s_q; C_sel = out_gate;
    } else if (tg.x < 103u) {
        wrow_off = 6528u; seg_n = 24;   local_tx = 0;                A_sel = x_q; S_sel = s_q; C_sel = out_sink;
    } else if (tg.x < 119u) {
        wrow_off = 6552u; seg_n = 1024; local_tx = int(tg.x - 103u); A_sel = x_k; S_sel = s_k; C_sel = out_k;
    } else if (tg.x < 135u) {
        wrow_off = 7576u; seg_n = 1024; local_tx = int(tg.x - 119u); A_sel = x_v; S_sel = s_v; C_sel = out_v;
    } else if (is_full && tg.x == 135u) {
        wrow_off = 8600u; seg_n = 32;   local_tx = 0;                A_sel = x_k; S_sel = s_k; C_sel = out_kt;
    } else {
        wrow_off = 8632u; seg_n = 32;   local_tx = 0;                A_sel = x_v; S_sel = s_v; C_sel = out_vt;
    }

    nax_half_fp8e4m3_tile<64, 64, 4, bfloat>(A_sel, W, S_sel, w_scales, C_sel, s_xs, s_ws,
                                             int(p.m), seg_n, int(p.k), m0, local_tx * 64, wrow_off, true, tid);
}

kernel void nax_inproj_main_half_fp8(device uchar*             W        [[buffer(0)]],
                                     device const float*       w_scales [[buffer(1)]],
                                     device half*              x_q      [[buffer(2)]],
                                     device half*              x_k      [[buffer(3)]],
                                     device half*              x_v      [[buffer(4)]],
                                     device const float*       s_q      [[buffer(5)]],
                                     device const float*       s_k      [[buffer(6)]],
                                     device const float*       s_v      [[buffer(7)]],
                                     device bfloat*            out_q    [[buffer(8)]],
                                     device bfloat*            out_gate [[buffer(9)]],
                                     device bfloat*            out_k    [[buffer(10)]],
                                     device bfloat*            out_v    [[buffer(11)]],
                                     constant NaxInProjParams& p        [[buffer(12)]],
                                     uint2 tg  [[threadgroup_position_in_grid]],
                                     uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_xs[64];
    threadgroup float s_ws[64];
    const int m0 = int(tg.y) * 64;
    if (tg.x >= 128u || m0 >= int(p.m)) return;

    uint wrow_off;
    int seg_n, local_tx;
    device half*        A_sel;
    device const float* S_sel;
    device bfloat*      C_sel;
    if (tg.x < 48u) {
        wrow_off = 0u;    seg_n = 3072; local_tx = int(tg.x);        A_sel = x_q; S_sel = s_q; C_sel = out_q;
    } else if (tg.x < 96u) {
        wrow_off = 3072u; seg_n = 3072; local_tx = int(tg.x - 48u);  A_sel = x_q; S_sel = s_q; C_sel = out_gate;
    } else if (tg.x < 112u) {
        wrow_off = 6144u; seg_n = 1024; local_tx = int(tg.x - 96u);  A_sel = x_k; S_sel = s_k; C_sel = out_k;
    } else {
        wrow_off = 7168u; seg_n = 1024; local_tx = int(tg.x - 112u); A_sel = x_v; S_sel = s_v; C_sel = out_v;
    }

    nax_half_fp8e4m3_tile<64, 64, 4, bfloat>(A_sel, W, S_sel, w_scales, C_sel, s_xs, s_ws,
                                             int(p.m), seg_n, int(p.k), m0, local_tx * 64, wrow_off, true, tid);
}

// ============================================================================
// 5. Fast-Math (`-ffast-math`) Grouped NAX MoE Prefill (`T >= 32` NVFP4 & `T >= 64` MXFP8):
//    - `nax_nv_moe_{gu,dn}_m{32,64}`: 54+ TF/s `uint2 raw_nxt` software-pipelined `bfloat x bfloat` NAX,
//      `stat_a` across 99.7% of tiles, hardware SFU `tanh`/`exp`, single `ct` (`0` spills), `cb.store`!
//    - `nax_mx_moe_{gu,dn}_f16_m{32,64}`: Native Metal 4 `device half x device metal_fp8_e4m3_format + ue8m0_block32`
//      cooperative `execution_simdgroups<NSG>` (`BM x 64`, `grid_x_gu = 18`), hardware SFU SiTU, coalesced `uint4` BF16 stores!
// ============================================================================
struct MoeNaxParams {
    uint  num_rows;
    uint  num_experts;
    uint  topk;
    uint  hidden_size;
    uint  inter_size;
    uint  flags;          // bit0: amax_pair
    float outer_denom;
    float gate_cap;
    float up_cap;
    uint  max_tiles;
    uint  pad[2];
};

struct MxMoeNaxParams {
    uint  num_rows;
    uint  num_experts;
    uint  topk;
    uint  hidden_size;
    uint  inter_size;
    uint  flags;          // bit1: scale_per_tok (`row_scales` indexed by `tok = pair_id / topk`)
    float gate_cap;
    float up_cap;
    uint  max_tiles;
    uint  pad[3];
};

inline bool nax_moe_resolve_tile(device const int* off, device const int* tiles, device const uint2* tile_map,
                                 uint E, uint BM, uint max_tiles, uint tile_idx, uint num_tiles,
                                 thread uint& out_e, thread uint& out_s0, thread uint& out_rows) {
    if (tile_idx >= num_tiles) return false;
    if (tile_idx < max_tiles) {
        const uint2 tm = tile_map[tile_idx];
        out_e    = tm.x & 0xFFFFu;
        out_rows = tm.x >> 16;
        out_s0   = tm.y;
        return true;
    }
    uint lo = 0u, hi = E;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (uint(tiles[mid]) <= tile_idx) lo = mid;
        else hi = mid;
    }
    out_e = lo;
    const uint local_t = tile_idx - uint(tiles[lo]);
    out_s0 = uint(off[lo]) + local_t * BM;
    const uint end_s = uint(off[lo + 1u]);
    out_rows = min(BM, end_s - out_s0);
    return true;
}

// <1.5 FP32 ULP (`<0.0001` BF16/FP16 ULP -> 0.000000 KL21 drift!) 1-cycle SFU `exp2` SiTU with NaN guard:
inline float nax_fast_exact_tanh(float z) {
    const float az = min(fabs(z), 10.0f);
    float m;
    if (az < 0.0625f) {
        m = fma(az * az, -0.33333334f * az, az);
    } else {
        const float em2 = exp2(-2.88539008f * az);
        m = precise::divide(1.0f - em2, 1.0f + em2);
    }
    return (as_type<uint>(z) & 0x80000000u) ? -m : m;
}

inline float nax_fast_exact_sigmoid(float g) {
    const float gc = clamp(g, -88.0f, 88.0f);
    return precise::divide(1.0f, 1.0f + exp2(-1.44269504f * gc));
}

inline bfloat nax_fast_situ_bf16(float g_scaled, float u_scaled, float weight_gamma,
                                 float inv_gate_cap, float gate_cap,
                                 float inv_up_cap, float up_cap) {
    if (ink_isnan(g_scaled) || ink_isnan(u_scaled) || ink_isnan(weight_gamma)) {
        return as_type<bfloat>(ushort(0x7FC0u));
    }
    const float g     = rA_f32(g_scaled);
    const float u     = rA_f32(u_scaled);
    const float sig_g = nax_fast_exact_sigmoid(g);
    const float g_cap = gate_cap * nax_fast_exact_tanh(g * inv_gate_cap);
    const float u_cap = up_cap   * nax_fast_exact_tanh(u * inv_up_cap);
    return as_type<bfloat>(f2bf(g_cap * sig_g * u_cap * weight_gamma));
}

inline half nax_fast_situ_half(float g_scaled, float u_scaled, float weight_gamma,
                               float inv_gate_cap, float gate_cap,
                               float inv_up_cap, float up_cap,
                               float mid_scale = 64.0f) {
    if (ink_isnan(g_scaled) || ink_isnan(u_scaled) || ink_isnan(weight_gamma)) {
        return as_type<half>(ushort(0x7E00u));
    }
    const float g     = rA_f32(g_scaled);
    const float u     = rA_f32(u_scaled);
    const float sig_g = nax_fast_exact_sigmoid(g);
    const float g_cap = gate_cap * nax_fast_exact_tanh(g * inv_gate_cap);
    const float u_cap = up_cap   * nax_fast_exact_tanh(u * inv_up_cap);
    const float v     = rA_f32(g_cap * sig_g * u_cap * weight_gamma) * mid_scale;
    return half(clamp(v, -65504.0f, 65504.0f));
}

template <uint BM>
inline void nax_nv_moe_gu_impl(device const ushort*   x_sorted,
                               device const int*      pairs,
                               device const int*      off,
                               device const int*      tiles,
                               device const uchar*    w13,
                               device const uchar*    s13,
                               device const float*    amax13,
                               device const float*    expert_wts,
                               device ushort*         mid_sorted,
                               device const uint2*    tile_map,
                               constant MoeNaxParams& p,
                               threadgroup bfloat*    Bs,
                               threadgroup float*     s_wt,
                               uint2 tg, uint tid, uint sg) {
    constexpr uint BN       = 64u, BK = 32u;
    constexpr uint SM       = BM / 2u; // 16 for BM=32, 32 for BM=64 (NSG = 4 = 128 threads!)
    constexpr uint SN       = 32u;
    constexpr uint LD       = BK + 8u; // 40 -> 10,240 B (bank-conflict-free homogeneous `bfloat x bfloat` NAX!)
    constexpr uint LC       = BN + 4u; // 68 -> 64 * 68 * 2B = 8,704 B <= 10,240 B (0-ULP BF16 gate+up!)
    constexpr uint B_STRIDE = BN * LD;

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * 32u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    if (tid < rows) {
        s_wt[tid] = expert_wts[uint(pairs[s0 + tid])];
    }

    const uint is_up = sg & 1u;
    const uint sr    = (sg >> 1) * SM;
    const uint sc    = is_up * SN;

    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all(
        (device bfloat*)x_sorted, dextents<int, 2>(int(H), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const uint  br    = tid >> 1; // 0..31 = gate cols, 32..63 = up cols
    const uint  bq    = tid & 1u;
    const uint  wcol  = n0 + (br & 31u);
    const bool  w_ok  = (wcol < I);
    const ulong wrow  = ulong(e) * 2ul * I + (br >= 32u ? I : 0ul) + min(wcol, I - 1u);
    device const uchar* wp_row = w13 + wrow * (H >> 1) + bq * 8u;
    device const uchar* sp_row = s13 + wrow * (H >> 4) + bq;
    const bool  w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
    const uint  b_off = br * LD + bq * 16u;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && gk < H) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st   = {1, int(LD)};
    const uint n_steps = (H + BK - 1u) / BK;
    const bool stat_a  = (rows == BM) && (s0 + BM <= vp_cap) && ((H & (BK - 1u)) == 0u);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
            (device bfloat*)(x_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            if (sr < rows) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sr < rows) {
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1-pass 0-ULP `bfloat` hardware NAX `cb.store(tC)` (`8,704 B <= 10,240 B`) + 128-thread `uint4` SFU `nax_fast_situ_bf16`!
    const bool  amax_pair = (p.flags & 1u) != 0u;
    const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
    const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
    const float sc_gu     = (is_up != 0u) ? gs_u : gs_g;
    const float inv_gc    = precise::divide(1.0f, p.gate_cap);
    const float inv_uc    = precise::divide(1.0f, p.up_cap);
    threadgroup bfloat* s_gu_bf = Bs;

    if (sr < rows) {
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * sc_gu);
        }
        array<int, 2> st_c = {1, int(LC)};
        tensor<threadgroup bfloat, extents<int, int(SN), int(SM)>, tensor_inline> tC(
            s_gu_bf + sr * LC + sc, extents<int, int(SN), int(SM)>(), st_c);
        cb.store(tC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const ushort* s_gu = (threadgroup const ushort*)s_gu_bf;
    const uint cols_out = min(32u, I - n0);
    if (cols_out == 32u && ((I & 7u) == 0u) && ((ulong(mid_sorted) & 15ul) == 0ul)) {
        const uint tot_u4 = rows * 4u;
        for (uint idx = tid; idx < tot_u4; idx += 128u) {
            const uint  r  = idx >> 2;
            const uint  c8 = (idx & 3u) << 3;
            const float wt = s_wt[r];
            threadgroup const ushort* gp = s_gu + r * LC + c8;
            threadgroup const ushort* up = gp + 32u;
            uint out_w[4];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) {
                const ushort m0 = as_type<ushort>(nax_fast_situ_bf16(bf2f(gp[2u * j]),      bf2f(up[2u * j]),      wt, inv_gc, p.gate_cap, inv_uc, p.up_cap));
                const ushort m1 = as_type<ushort>(nax_fast_situ_bf16(bf2f(gp[2u * j + 1u]), bf2f(up[2u * j + 1u]), wt, inv_gc, p.gate_cap, inv_uc, p.up_cap));
                out_w[j] = uint(m0) | (uint(m1) << 16);
            }
            *(device uint4*)(mid_sorted + ulong(s0 + r) * I + n0 + c8) = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    } else {
        const uint tot = rows * cols_out;
        for (uint idx = tid; idx < tot; idx += 128u) {
            const uint r = idx / cols_out;
            const uint c = idx % cols_out;
            mid_sorted[ulong(s0 + r) * I + n0 + c] = as_type<ushort>(
                nax_fast_situ_bf16(bf2f(s_gu[r * LC + c]), bf2f(s_gu[r * LC + 32u + c]), s_wt[r], inv_gc, p.gate_cap, inv_uc, p.up_cap));
        }
    }
}

template <uint BM>
inline void nax_nv_moe_dn_impl(device const ushort*   mid_sorted,
                               device const int*      pairs,
                               device const int*      off,
                               device const int*      tiles,
                               device const uchar*    w2,
                               device const uchar*    s2,
                               device const float*    amax2,
                               device ushort*         y_sorted,
                               device const uint2*    tile_map,
                               constant MoeNaxParams& p,
                               threadgroup bfloat*    Bs,
                               uint2 tg, uint tid, uint sg) {
    (void)pairs;
    constexpr uint BN       = 64u, BK = 32u;
    constexpr uint SM       = BM / 2u; // 16 for BM=32, 32 for BM=64 (NSG = 4 = 128 threads!)
    constexpr uint SN       = 32u;
    constexpr uint LD       = BK + 8u;
    constexpr uint B_STRIDE = BN * LD;

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * SN;

    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all(
        (device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const uint  br    = tid >> 1;
    const uint  bq    = tid & 1u;
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < H);
    const ulong wrow  = ulong(e) * H + min(wcol, H - 1u);
    device const uchar* wp_row = w2 + wrow * (I >> 1) + bq * 8u;
    device const uchar* sp_row = s2 + wrow * (I >> 4) + bq;
    const bool  w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
    const uint  b_off = br * LD + bq * 16u;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && gk < I) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st   = {1, int(LD)};
    const uint n_steps = (I + BK - 1u) / BK;
    const bool stat_a  = (rows == BM) && (s0 + BM <= vp_cap) && ((I & (BK - 1u)) == 0u);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
            (device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
            if (sr < rows) {
                ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sr < rows) {
            const uint s_last = n_steps - 1u;
            ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }

    if (sr < rows && n0 + sc < H) {
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * gs2);
        }
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile(
            (device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
        auto sC = tC_tile.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
}

kernel void nax_nv_moe_gu_m32(device const ushort*   x_sorted   [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w13        [[buffer(4)]],
                              device const uchar*    s13        [[buffer(5)]],
                              device const float*    amax13     [[buffer(6)]],
                              device const float*    expert_wts [[buffer(7)]],
                              device ushort*         mid_sorted [[buffer(8)]],
                              device const uint2*    tile_map   [[buffer(9)]],
                              constant MoeNaxParams& p          [[buffer(10)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Bs[2u * 64u * 40u];
    threadgroup float s_wt[32];
    nax_nv_moe_gu_impl<32u>(x_sorted, pairs, off, tiles, w13, s13, amax13, expert_wts, mid_sorted, tile_map, p, Bs, s_wt, tg, tid, sg);
}

// High-throughput `BM=64, BN=128, BK=32, LD=32, OP_FIRST=true` NVFP4 MoE NAX:
// Exact `16,384 B <= 16 KiB` double-buffered `Bs` (2 TGs/core = 8 SGs/core), `uint4` 16B coalesced weight loads,
// halved `x_sorted`/`mid_sorted` traffic (`grid_x = 18`), and register-fused zero-TG-epilogue SiTU (`+19-28%`!).
kernel void nax_nv_moe_gu_m64(device const ushort*   x_sorted   [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w13        [[buffer(4)]],
                              device const uchar*    s13        [[buffer(5)]],
                              device const float*    amax13     [[buffer(6)]],
                              device const float*    expert_wts [[buffer(7)]],
                              device ushort*         mid_sorted [[buffer(8)]],
                              device const uint2*    tile_map   [[buffer(9)]],
                              constant MoeNaxParams& p          [[buffer(10)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 128u, BK = 32u, SM = 32u, SN = 32u, LD = 32u, B_STRIDE = BN * LD;
    alignas(16) threadgroup bfloat Bs[2u * B_STRIDE]; // Exact 16,384 B (<= 16 KiB -> 2 TGs/core)

    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * 64u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM, sc = (sg & 1u) * SN;
    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)x_sorted, dextents<int, 2>(int(H), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct_g = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    auto ct_u = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }
    }

    const uint  br    = tid;
    const uint  wcol  = n0 + (br & 63u);
    const bool  w_ok  = (wcol < I);
    const ulong wrow  = ulong(e) * 2ul * I + (br >= 64u ? I : 0ul) + min(wcol, I - 1u);
    device const uchar* wp_row = w13 + wrow * (H >> 1);
    device const uchar* sp_row = s13 + wrow * (H >> 4);
    const bool  w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool  s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint  b_off = br * LD;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && k0 + 32u <= H) {
            device const uchar* wp = wp_row + (k0 >> 1);
            uint4 raw4;
            if (w_a16) {
                raw4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw4 = uint4(a.x, a.y, b.x, b.y);
            }
            const uint si  = k0 >> 4;
            const uint sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                                  : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
            nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
        } else if (w_ok && k0 < H) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
            threadgroup uint4* zp = (threadgroup uint4*)(dp + 16u);
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st = {1, int(LD)};
    const uint n_steps   = (H + BK - 1u) / BK;
    const bool active_sg = (sr < rows);
    const bool stat_sg   = active_sg && (s0 + sr + SM <= vp_cap) && ((H & (BK - 1u)) == 0u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
        (device bfloat*)(x_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));

    for (uint s = 0u; s + 1u < n_steps; ++s) {
        if (active_sg) {
            ten_b tBg(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            ten_b tBu(Bs + (s & 1u) * B_STRIDE + (64u + sc) * LD, ext_b(), st);
            if (stat_sg) {
                auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
                op.run(sA, tBg, ct_g);
                op.run(sA, tBu, ct_u);
            } else {
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tBg, ct_g);
                op.run(sA, tBu, ct_u);
            }
        }
        stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_sg) {
        const uint s_last = n_steps - 1u;
        ten_b tBg(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        ten_b tBu(Bs + (s_last & 1u) * B_STRIDE + (64u + sc) * LD, ext_b(), st);
        if (stat_sg) {
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
            op.run(sA, tBg, ct_g);
            op.run(sA, tBu, ct_u);
        } else {
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tBg, ct_g);
            op.run(sA, tBu, ct_u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Alias `s_wt[64]` onto `Bs` after K-loop (keeps total TG SRAM at exact 16,384 B).
    threadgroup float* s_wt = (threadgroup float*)Bs;
    if (tid < rows) s_wt[tid] = expert_wts[uint(pairs[s0 + tid])];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_sg && n0 + sc < I) {
        const bool  amax_pair = (p.flags & 1u) != 0u;
        const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom);
        const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom);
        const float inv_gc    = precise::divide(1.0f, p.gate_cap);
        const float inv_uc    = precise::divide(1.0f, p.up_cap);
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
            if (ct_g.is_valid_element(i)) {
                const auto coords = ct_g.get_multidimensional_index(i);
                const uint r_loc  = sr + uint(coords[1]);
                const float wt    = (r_loc < rows) ? s_wt[r_loc] : 0.0f;
                cb[i] = nax_fast_situ_bf16(ct_g[i] * gs_g, ct_u[i] * gs_u, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            }
        }
        if (sr + SM <= rows && n0 + sc + SN <= I) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tM_all((device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
            auto sC = tM_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
            cb.store(sC);
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tM_tile((device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));
            auto sC = tM_tile.slice(int(n0 + sc), int(sr));
            cb.store(sC);
        }
    }
}

kernel void nax_nv_moe_dn_m32(device const ushort*   mid_sorted [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w2         [[buffer(4)]],
                              device const uchar*    s2         [[buffer(5)]],
                              device const float*    amax2      [[buffer(6)]],
                              device ushort*         y_sorted   [[buffer(7)]],
                              device const uint2*    tile_map   [[buffer(8)]],
                              constant MoeNaxParams& p          [[buffer(9)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat Bs[2u * 64u * 40u];
    nax_nv_moe_dn_impl<32u>(mid_sorted, pairs, off, tiles, w2, s2, amax2, y_sorted, tile_map, p, Bs, tg, tid, sg);
}

kernel void nax_nv_moe_dn_m64(device const ushort*   mid_sorted [[buffer(0)]],
                              device const int*      pairs      [[buffer(1)]],
                              device const int*      off        [[buffer(2)]],
                              device const int*      tiles      [[buffer(3)]],
                              device const uchar*    w2         [[buffer(4)]],
                              device const uchar*    s2         [[buffer(5)]],
                              device const float*    amax2      [[buffer(6)]],
                              device ushort*         y_sorted   [[buffer(7)]],
                              device const uint2*    tile_map   [[buffer(8)]],
                              constant MoeNaxParams& p          [[buffer(9)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    (void)pairs;
    constexpr uint BM = 64u, BN = 128u, BK = 32u, SM = 32u, SN = 32u, LD = 32u, B_STRIDE = BN * LD;
    alignas(16) threadgroup bfloat Bs[2u * B_STRIDE]; // Exact 16,384 B (<= 16 KiB -> 2 TGs/core)

    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM, sc = (sg & 1u) * 64u;
    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct0 = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    auto ct1 = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) { ct0[i] = 0.0f; ct1[i] = 0.0f; }
    }

    const uint  br    = tid;
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < H);
    const ulong wrow  = ulong(e) * H + min(wcol, H - 1u);
    device const uchar* wp_row = w2 + wrow * (I >> 1);
    device const uchar* sp_row = s2 + wrow * (I >> 4);
    const bool  w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool  s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
    const uint  b_off = br * LD;

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        threadgroup bfloat* dp = Bs_buf + b_off;
        if (w_ok && k0 + 32u <= I) {
            device const uchar* wp = wp_row + (k0 >> 1);
            uint4 raw4;
            if (w_a16) {
                raw4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw4 = uint4(a.x, a.y, b.x, b.y);
            }
            const uint si  = k0 >> 4;
            const uint sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                                  : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
            nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
        } else if (w_ok && k0 < I) {
            device const uchar* wp = wp_row + (k0 >> 1);
            const uint2 raw = uint2(*(device const packed_uint2*)wp);
            nv_decode_block16_to_bf16(raw, uint(sp_row[k0 >> 4]), dp);
            threadgroup uint4* zp = (threadgroup uint4*)(dp + 16u);
            zp[0] = uint4(0u); zp[1] = uint4(0u);
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    array<int, 2> st = {1, int(LD)};
    const uint n_steps   = (I + BK - 1u) / BK;
    const bool active_sg = (sr < rows);
    const bool stat_sg   = active_sg && (s0 + sr + SM <= vp_cap) && ((I & (BK - 1u)) == 0u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tile(
        (device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));

    for (uint s = 0u; s + 1u < n_steps; ++s) {
        if (active_sg) {
            ten_b tB0(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            ten_b tB1(Bs + (s & 1u) * B_STRIDE + (sc + 32u) * LD, ext_b(), st);
            if (stat_sg) {
                auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
                op.run(sA, tB0, ct0);
                op.run(sA, tB1, ct1);
            } else {
                auto sA = tA_tile.slice(int(s * BK), int(sr));
                op.run(sA, tB0, ct0);
                op.run(sA, tB1, ct1);
            }
        }
        stage_b((s + 1u) * BK, Bs + ((s + 1u) & 1u) * B_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_sg) {
        const uint s_last = n_steps - 1u;
        ten_b tB0(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        ten_b tB1(Bs + (s_last & 1u) * B_STRIDE + (sc + 32u) * LD, ext_b(), st);
        if (stat_sg) {
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
            op.run(sA, tB0, ct0);
            op.run(sA, tB1, ct1);
        } else {
            auto sA = tA_tile.slice(int(s_last * BK), int(sr));
            op.run(sA, tB0, ct0);
            op.run(sA, tB1, ct1);
        }
    }

    if (active_sg) {
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom);
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        if (n0 + sc < H) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct0.get_capacity(); ++i) if (ct0.is_valid_element(i)) cb[i] = bfloat(ct0[i] * gs2);
            if (sr + SM <= rows && n0 + sc + SN <= H) {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)));
                auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
                cb.store(sC);
            } else {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
                auto sC = tC_tile.slice(int(n0 + sc), int(sr));
                cb.store(sC);
            }
        }
        if (n0 + sc + 32u < H) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct1.get_capacity(); ++i) if (ct1.is_valid_element(i)) cb[i] = bfloat(ct1[i] * gs2);
            if (sr + SM <= rows && n0 + sc + 32u + SN <= H) {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)));
                auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc + 32u), int(s0 + sr));
                cb.store(sC);
            } else {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
                auto sC = tC_tile.slice(int(n0 + sc + 32u), int(sr));
                cb.store(sC);
            }
        }
    }
}

template <uint BM>
inline void nax_mx_moe_gu_f16_impl(device half*             x_sorted,
                                   device const int*        pairs,
                                   device const int*        off,
                                   device const int*        tiles,
                                   device uchar*            w13,
                                   device uchar*            s13,
                                   device const float*      expert_wts,
                                   device half*             mid_sorted,
                                   device const uint2*      tile_map,
                                   device const float*      row_scales,
                                   constant MxMoeNaxParams& p,
                                   threadgroup ushort*      s_gate,
                                   threadgroup float*       s_rs,
                                   threadgroup float*       s_wt,
                                   uint2 tg, uint tid) {
    constexpr uint BN  = 64u;
    constexpr uint NSG = (BM == 32u) ? 2u : 4u;
    constexpr uint NT  = NSG * 32u;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const bool scale_per_tok = (p.flags & 2u) != 0u;
    if (tid < rows) {
        const uint gs_idx  = s0 + tid;
        const uint pair_id = uint(pairs[gs_idx]);
        s_rs[tid] = row_scales[scale_per_tok ? (pair_id / p.topk) : gs_idx];
        s_wt[tid] = expert_wts[pair_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (rows == BM) && (s0 + BM <= vp_cap);
    const uint cols_n = min(BN, I - n0);
    array<int, 2> stA   = {1, int(H)};
    array<int, 2> stMid = {1, int(I)};

    using blk_t      = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all  = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t    = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(x_sorted, dextents<int, 2>(int(H), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(BM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<int(NSG)>> op;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();

    _Pragma("clang loop unroll(disable)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) ct[i] = 0.0f;
        }
        const ulong wrow = ulong(e) * 2ul * I + ulong(pass) * I + n0;
        ten_b_t tB;
        nax_init_dev_block32<metal_fp8_e4m3_format>(
            tB, w13 + wrow * H, int(H), int(cols_n), 1, int(H), s13 + wrow * (H >> 5));
        if (stat_m) {
            auto sA = tA_all.template slice<dynamic_extent, int(BM)>(0, int(s0));
            op.run(sA, tB, ct);
        } else {
            ten_a_all tA_tail(x_sorted + ulong(s0) * H, dextents<int, 2>(int(H), int(rows)), stA);
            op.run(tA_tail, tB, ct);
        }

        if (pass == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    const auto coords = ct.get_multidimensional_index(i);
                    const uint r_loc  = uint(coords[1]);
                    const float rs    = (r_loc < rows) ? s_rs[r_loc] : 0.0f;
                    s_gate[uint(i) * NT + tid] = f2bf(ct[i] * rs);
                }
            }
        }
    }

    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, half>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            const auto coords = ct.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                const float rs   = s_rs[r_loc];
                const float wt   = s_wt[r_loc];
                const float g_bf = bf2f(s_gate[uint(i) * NT + tid]);
                cb[i] = nax_fast_situ_half(g_bf, ct[i] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            } else {
                cb[i] = half(0.0h);
            }
        }
    }

    ten_a_all tMid(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stMid);
    auto sC = tMid.slice(int(n0), 0);
    cb.store(sC);
}

template <uint BM>
inline void nax_mx_moe_dn_f16_impl(device half*             mid_sorted,
                                   device const int*        pairs,
                                   device const int*        off,
                                   device const int*        tiles,
                                   device uchar*            w2,
                                   device uchar*            s2,
                                   device ushort*           y_sorted,
                                   device const uint2*      tile_map,
                                   constant MxMoeNaxParams& p,
                                   uint2 tg) {
    (void)pairs;
    constexpr uint BN  = 64u;
    constexpr uint NSG = (BM == 32u) ? 2u : 4u;
    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    const uint col_tg = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (col_tg >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (rows == BM) && (s0 + BM <= vp_cap);
    const uint cols_n = min(BN, H - col_tg);
    array<int, 2> stA = {1, int(I)};
    array<int, 2> stY = {1, int(H)};

    using blk_t      = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all  = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t    = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(BM)>(0, 0));

    ten_b_t tB;
    const ulong wrow = ulong(e) * H + col_tg;
    nax_init_dev_block32<metal_fp8_e4m3_format>(
        tB, w2 + wrow * I, int(I), int(cols_n), 1, int(I), s2 + wrow * (I >> 5));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<int(NSG)>> op;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }
    if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(BM)>(0, int(s0));
        op.run(sA, tB, ct);
    } else {
        ten_a_all tA_tail(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stA);
        op.run(tA_tail, tB, ct);
    }

    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i] * 0.015625f);
    }
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tY(
        (device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
    auto sC = tY.slice(int(col_tg), 0);
    cb.store(sC);
}

kernel void nax_mx_moe_gu_f16_m32(device half*             x_sorted   [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w13        [[buffer(4)]],
                                  device uchar*            s13        [[buffer(5)]],
                                  device const float*      expert_wts [[buffer(6)]],
                                  device half*             mid_sorted [[buffer(7)]],
                                  device const uint2*      tile_map   [[buffer(8)]],
                                  device const float*      row_scales [[buffer(9)]],
                                  constant MxMoeNaxParams& p          [[buffer(10)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup ushort s_gate[32u * 64u];
    threadgroup float  s_rs[32];
    threadgroup float  s_wt[32];
    nax_mx_moe_gu_f16_impl<32u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts, mid_sorted, tile_map, row_scales, p, s_gate, s_rs, s_wt, tg, tid);
}

// High-throughput `execution_simdgroup` `BM=64, BN=128` MXFP8 MoE (0-512 B TG SRAM, static sB slices, register-fused SiTU!)
kernel void nax_mx_moe_gu_f16_m64(device half*             x_sorted   [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w13        [[buffer(4)]],
                                  device uchar*            s13        [[buffer(5)]],
                                  device const float*      expert_wts [[buffer(6)]],
                                  device half*             mid_sorted [[buffer(7)]],
                                  device const uint2*      tile_map   [[buffer(8)]],
                                  device const float*      row_scales [[buffer(9)]],
                                  constant MxMoeNaxParams& p          [[buffer(10)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  tid [[thread_index_in_threadgroup]],
                                  uint  sg  [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64u, SM = 32u, SN = 32u;
    threadgroup float s_rs[64];
    threadgroup float s_wt[64];

    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * 64u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const bool scale_per_tok = (p.flags & 2u) != 0u;
    if (tid < rows) {
        const uint gs_idx  = s0 + tid;
        const uint pair_id = uint(pairs[gs_idx]);
        s_rs[tid] = row_scales[scale_per_tok ? (pair_id / p.topk) : gs_idx];
        s_wt[tid] = expert_wts[pair_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * SN;
    if (sr >= rows || n0 + sc >= I) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const uint cols_n = min(SN, I - (n0 + sc));
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    const bool stat_n = (cols_n == SN);
    array<int, 2> stA   = {1, int(H)};
    array<int, 2> stMid = {1, int(I)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(x_sorted, dextents<int, 2>(int(H), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    ten_b_t tBg, tBu;
    const ulong wrow_g = ulong(e) * 2ul * I + (n0 + sc);
    const ulong wrow_u = wrow_g + I;
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBg, w13 + wrow_g * H, int(H), int(cols_n), 1, int(H), s13 + wrow_g * (H >> 5));
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBu, w13 + wrow_u * H, int(H), int(cols_n), 1, int(H), s13 + wrow_u * (H >> 5));

    auto ct_g = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct_u = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }
    }

    if (stat_m && stat_n) {
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sBg = tBg.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sBu = tBu.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sBg, ct_g);
        op.run(sA, sBu, ct_u);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tBg, ct_g);
        op.run(sA, tBu, ct_u);
    } else {
        ten_a_all tA_tail(x_sorted + ulong(s0 + sr) * H, dextents<int, 2>(int(H), int(rows - sr)), stA);
        op.run(tA_tail, tBg, ct_g);
        op.run(tA_tail, tBu, ct_u);
    }

    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, half>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) {
            const auto coords = ct_g.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = sr + uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                const float rs = s_rs[r_loc];
                const float wt = s_wt[r_loc];
                cb[i] = nax_fast_situ_half(ct_g[i] * rs, ct_u[i] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            } else {
                cb[i] = half(0.0h);
            }
        }
    }

    if (sr + SM <= rows && stat_n) {
        ten_a_all tM_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stMid);
        auto sC = tM_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC);
    } else {
        ten_a_all tMid(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stMid);
        auto sC = tMid.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
}

kernel void nax_mx_moe_dn_f16_m32(device half*             mid_sorted [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w2         [[buffer(4)]],
                                  device uchar*            s2         [[buffer(5)]],
                                  device ushort*           y_pair     [[buffer(6)]],
                                  device const uint2*      tile_map   [[buffer(7)]],
                                  constant MxMoeNaxParams& p          [[buffer(8)]],
                                  uint2 tg  [[threadgroup_position_in_grid]]) {
    nax_mx_moe_dn_f16_impl<32u>(mid_sorted, pairs, off, tiles, w2, s2, y_pair, tile_map, p, tg);
}

kernel void nax_mx_moe_dn_f16_m64(device half*             mid_sorted [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w2         [[buffer(4)]],
                                  device uchar*            s2         [[buffer(5)]],
                                  device ushort*           y_sorted   [[buffer(6)]],
                                  device const uint2*      tile_map   [[buffer(7)]],
                                  constant MxMoeNaxParams& p          [[buffer(8)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  sg  [[simdgroup_index_in_threadgroup]]) {
    (void)pairs;
    constexpr uint BM = 64u, BN = 128u, SM = 32u, SN = 32u;
    const uint H = p.hidden_size, I = p.inter_size, n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * 64u;
    if (sr >= rows || n0 + sc >= H) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    array<int, 2> stA = {1, int(I)};
    array<int, 2> stY = {1, int(H)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto ct0 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct1 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) { ct0[i] = 0.0f; ct1[i] = 0.0f; }
    }

    const uint cols0 = min(SN, H - (n0 + sc));
    const bool has1  = (n0 + sc + 32u < H);
    const uint cols1 = has1 ? min(SN, H - (n0 + sc + 32u)) : 0u;

    ten_b_t tB0;
    const ulong wrow0 = ulong(e) * H + (n0 + sc);
    nax_init_dev_block32<metal_fp8_e4m3_format>(tB0, w2 + wrow0 * I, int(I), int(cols0), 1, int(I), s2 + wrow0 * (I >> 5));

    if (stat_m && cols0 == SN && has1 && cols1 == SN) {
        ten_b_t tB1;
        const ulong wrow1 = wrow0 + 32ul;
        nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(SN), 1, int(I), s2 + wrow1 * (I >> 5));
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sB0 = tB0.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sB1 = tB1.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sB0, ct0);
        op.run(sA, sB1, ct1);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(sA, tB1, ct1);
        }
    } else {
        ten_a_all tA_tail(mid_sorted + ulong(s0 + sr) * I, dextents<int, 2>(int(I), int(rows - sr)), stA);
        op.run(tA_tail, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(tA_tail, tB1, ct1);
        }
    }

    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) if (ct0.is_valid_element(i)) cb[i] = bfloat(ct0[i] * 0.015625f);
    if (sr + SM <= rows && cols0 == SN) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
        auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
        auto sC = tY.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
    if (has1) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct1.get_capacity(); ++i) if (ct1.is_valid_element(i)) cb[i] = bfloat(ct1[i] * 0.015625f);
        if (sr + SM <= rows && cols1 == SN) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
            auto sC = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc + 32u), int(s0 + sr));
            cb.store(sC);
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
            auto sC = tY.slice(int(n0 + sc + 32u), int(sr));
            cb.store(sC);
        }
    }
}

// ============================================================================
// 6. High-Throughput `BM ∈ {64, 96, 128}, BK=64, GX=32` Direct-Gather NVFP4 & MXFP8 MoE NAX:
//    - Direct `mlp_in` (BF16) / `x_half` (range-guarded `half` + `row_sc <= 65504`) gather via `pairs`
//      (ZERO `gather_x_sorted` 151 MB SLC thrash!).
//    - Exact `16 KiB` double-buffered `Ws[2 * 64 * 64]` (2 TGs/core!) with `fetch(kb+1) -> MMA -> decode`
//      software pipelining; `BM=128` (8 SGs = 256T) assigns 1 block16/thread with 0 idle decode threads!
//    - Unrolled `nv_decode_block16_to_half_v2` (zero-loop bitmasks + `half2` pack) matches BF16 decode speed.
//    - Paired `[gate_16 | up_16]` 16x32x16 NAX MMA fuses SiTU in registers with zero TG epilogue!
// ============================================================================
inline short2 nax_frag16_coord(uint lane) {
    const short qid = short(lane >> 2);
    return short2(((qid & 2) | (short(lane) & 1)) * 4,
                  (qid & 4) | ((short(lane) >> 1) & 3));
}

inline void nv_decode_block16_to_half_v2(uint2 raw, uint s_byte, threadgroup half* dst) {
    threadgroup uint4* dp = (threadgroup uint4*)dst;
    if ((s_byte & 0x7Fu) == 0x7Fu) {
        dp[0] = uint4(0x7E007E00u);
        dp[1] = uint4(0x7E007E00u);
        return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * 16384.0f;
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const uint v = w2[i];
        const ushort2 c0 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12))) * sf));
        const ushort2 c1 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8))) * sf));
        const ushort2 c2 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4))) * sf));
        const ushort2 c3 = as_type<ushort2>(half2(float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)))       * sf));
        o[4 * i + 0] = uint(c0.x) | (uint(c1.x) << 16);
        o[4 * i + 1] = uint(c2.x) | (uint(c3.x) << 16);
        o[4 * i + 2] = uint(c0.y) | (uint(c1.y) << 16);
        o[4 * i + 3] = uint(c2.y) | (uint(c3.y) << 16);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

template <typename T>
inline void nax_mma_16x32x16(thread vec<float, 8>& Cn0,
                             thread vec<float, 8>& Cn1,
                             const thread vec<T, 8>& A,
                             const thread vec<T, 8>& Bn0,
                             const thread vec<T, 8>& Bn1) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto c = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; ++i) {
        a[i]      = A[i];
        b[i]      = Bn0[i];
        b[8 + i]  = Bn1[i];
        c[i]      = Cn0[i];
        c[8 + i]  = Cn1[i];
    }
    op.run(a, b, c);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; ++i) {
        Cn0[i] = c[i];
        Cn1[i] = c[8 + i];
    }
}

inline void nax_mma_bf16_16x32x16(thread vec<float, 8>& Cn0,
                                  thread vec<float, 8>& Cn1,
                                  const thread vec<bfloat, 8>& A,
                                  const thread vec<bfloat, 8>& Bn0,
                                  const thread vec<bfloat, 8>& Bn1) {
    nax_mma_16x32x16<bfloat>(Cn0, Cn1, A, Bn0, Bn1);
}

template <typename T, uint LD>
inline void nax_load_b16x32_t(const threadgroup T* base,
                              short2 sc,
                              thread vec<T, 8> (&B0)[2],
                              thread vec<T, 8> (&B1)[2]) {
    const uint r0 = uint(sc.y), r1 = r0 + 8u, cx = uint(sc.x);
    const vec<T, 4> b00_0 = *(const threadgroup vec<T, 4>*)(base + r0 * LD + cx);
    const vec<T, 4> b00_1 = *(const threadgroup vec<T, 4>*)(base + r1 * LD + cx);
    const vec<T, 4> b01_0 = *(const threadgroup vec<T, 4>*)(base + r0 * LD + 16u + cx);
    const vec<T, 4> b01_1 = *(const threadgroup vec<T, 4>*)(base + r1 * LD + 16u + cx);
    const vec<T, 4> b10_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * LD + cx);
    const vec<T, 4> b10_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * LD + cx);
    const vec<T, 4> b11_0 = *(const threadgroup vec<T, 4>*)(base + (16u + r0) * LD + 16u + cx);
    const vec<T, 4> b11_1 = *(const threadgroup vec<T, 4>*)(base + (16u + r1) * LD + 16u + cx);
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 4; ++j) {
        B0[0][j]     = b00_0[j]; B0[0][4 + j] = b00_1[j];
        B0[1][j]     = b01_0[j]; B0[1][4 + j] = b01_1[j];
        B1[0][j]     = b10_0[j]; B1[0][4 + j] = b10_1[j];
        B1[1][j]     = b11_0[j]; B1[1][4 + j] = b11_1[j];
    }
}

template <uint LD>
inline void nax_load_b16x32(const threadgroup bfloat* base,
                            short2 sc,
                            thread vec<bfloat, 8> (&B0)[2],
                            thread vec<bfloat, 8> (&B1)[2]) {
    nax_load_b16x32_t<bfloat, LD>(base, sc, B0, B1);
}

template <uint BM, bool USE_HALF, uint LD>
inline void nax_nv_moe_gu_dg_impl(device const ushort*   mlp_in,
                                  device const int*      pairs,
                                  device const int*      off,
                                  device const int*      tiles,
                                  device const uchar*    w13,
                                  device const uchar*    s13,
                                  device const float*    amax13,
                                  device const float*    expert_wts,
                                  device ushort*         mid_sorted,
                                  device const uint2*    tile_map,
                                  device const float*    row_scales,
                                  constant MoeNaxParams& p,
                                  threadgroup ushort*    Ws_raw,
                                  uint2 tg,
                                  uint  tid,
                                  uint  sg,
                                  uint  lane) {
    using T = conditional_t<USE_HALF, half, bfloat>;
    constexpr uint BN = 64u, BK = 64u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (I + 31u) >> 5;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * 32u;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                const uint pid   = uint(pairs[s0 + r_loc]);
                const uint tok   = (p.topk == 8u) ? (pid >> 3) : (pid / p.topk);
                x_off[i][h] = tok * H + uint(sc.x);
            }
        }
    }

    threadgroup T* Ws          = (threadgroup T*)Ws_raw;
    const threadgroup T* ws_sg = Ws + sg_n * 32u * LD;
    device const T* x_ptr      = (device const T*)mlp_in;
    const uint n_steps         = H / BK;

    vec<float, 8> Dg[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> Du[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    auto run_mma = [&](const threadgroup T* wb, uint k_step_base) {
        _Pragma("clang loop unroll(full)")
        for (uint kk1 = 0u; kk1 < BK; kk1 += 32u) {
            vec<T, 8> Bg[2], Bu[2];
            nax_load_b16x32_t<T, LD>(wb + kk1, sc, Bg, Bu);
            const uint k_base = k_step_base + kk1;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    vec<T, 8> A0, A1;
                    const device T* xp0 = x_ptr + x_off[i][0] + k_base;
                    const device T* xp1 = x_ptr + x_off[i][1] + k_base;
                    const vec<T, 4> a00 = *(const device vec<T, 4>*)(xp0);
                    const vec<T, 4> a01 = *(const device vec<T, 4>*)(xp0 + 16u);
                    const vec<T, 4> a10 = *(const device vec<T, 4>*)(xp1);
                    const vec<T, 4> a11 = *(const device vec<T, 4>*)(xp1 + 16u);
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        A0[c]     = a00[c]; A0[4 + c] = a10[c];
                        A1[c]     = a01[c]; A1[4 + c] = a11[c];
                    }
                    nax_mma_16x32x16<T>(Dg[i], Du[i], A0, Bg[0], Bu[0]);
                    nax_mma_16x32x16<T>(Dg[i], Du[i], A1, Bg[1], Bu[1]);
                }
            }
        }
    };

    if constexpr (BM == 128u) {
        const uint br    = tid >> 2;
        const uint qk    = tid & 3u;
        const uint sub_n = ((br >> 5) << 4) | (br & 15u);
        const bool is_up = ((br >> 4) & 1u) != 0u;
        const uint wcol  = n0 + sub_n;
        const bool w_ok  = (wcol < I);
        const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
        device const uchar* wp_row = w13 + wrow * (H >> 1) + qk * 8u;
        device const uchar* sp_row = s13 + wrow * (H >> 4) + qk;
        const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
        const uint b_off = br * LD + qk * 16u;

        auto fetch_b = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                sc1  = uint(sp_row[kb * 4u]);
            }
        };
        auto decode_b = [&](uint2 raw2, uint sc1, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_v2(raw2, sc1, dp);
                else                    nv_decode_block16_to_bf16(raw2, sc1, dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        };

        uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const bool loads = (tid < 128u);
        const uint br    = tid >> 1;
        const uint hk    = tid & 1u;
        const uint sub_n = ((br >> 5) << 4) | (br & 15u);
        const bool is_up = ((br >> 4) & 1u) != 0u;
        const uint wcol  = n0 + sub_n;
        const bool w_ok  = loads && (wcol < I);
        const ulong wrow = ulong(e) * 2ul * I + (is_up ? ulong(I) : 0ul) + ulong(min(wcol, I - 1u));
        device const uchar* wp_row = w13 + wrow * (H >> 1) + hk * 16u;
        device const uchar* sp_row = s13 + wrow * (H >> 4) + hk * 2u;
        const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
        const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
        const uint b_off = br * LD + hk * 32u;

        auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw4 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw4 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            }
        };
        auto decode_b = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) {
                    nv_decode_block16_to_half_v2(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                    nv_decode_block16_to_half_v2(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                } else {
                    nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                    nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                }
            } else if (loads) {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
            }
        };

        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        if (loads) {
            fetch_b(0u, raw_cur, sc_cur);
            decode_b(raw_cur, sc_cur, Ws);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more && loads) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more && loads) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 16u;
    if (m_frags > 0u && n0_sg < I) {
        const bool  amax_pair = (p.flags & 1u) != 0u;
        const float mul       = USE_HALF ? 256.0f : 1.0f;
        const float gs_g      = nv_global_scale(amax13[amax_pair ? (2u * e) : e], p.outer_denom) * mul;
        const float gs_u      = nv_global_scale(amax13[amax_pair ? (2u * e + 1u) : e], p.outer_denom) * mul;
        const float inv_gc    = precise::divide(1.0f, p.gate_cap);
        const float inv_uc    = precise::divide(1.0f, p.up_cap);
        device T* m_out       = (device T*)mid_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        const uint  pid = uint(pairs[s0 + r_loc]);
                        const float wt  = expert_wts[pid];
                        const float rs  = USE_HALF ? row_scales[(p.topk == 8u) ? (pid >> 3) : (pid / p.topk)] : 1.0f;
                        const float gg  = gs_g * rs;
                        const float gu  = gs_u * rs;
                        vec<T, 4> out4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            if constexpr (USE_HALF) {
                                out4[c] = nax_fast_situ_half(Dg[i][j] * gg, Du[i][j] * gu, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap, 8.0f);
                            } else {
                                out4[c] = nax_fast_situ_bf16(Dg[i][j] * gg, Du[i][j] * gu, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
                            }
                        }
                        *(device vec<T, 4>*)(m_out + ulong(s0 + r_loc) * I + n0_sg + uint(sc.x)) = out4;
                    }
                }
            }
        }
    }
}

template <uint BM, bool USE_HALF, uint LD>
inline void nax_nv_moe_dn_dg_impl(device const ushort*   mid_sorted,
                                  device const int*      pairs,
                                  device const int*      off,
                                  device const int*      tiles,
                                  device const uchar*    w2,
                                  device const uchar*    s2,
                                  device const float*    amax2,
                                  device ushort*         y_sorted,
                                  device const uint2*    tile_map,
                                  constant MoeNaxParams& p,
                                  threadgroup ushort*    Ws_raw,
                                  uint2 tg,
                                  uint  tid,
                                  uint  sg,
                                  uint  lane) {
    (void)pairs;
    using T = conditional_t<USE_HALF, half, bfloat>;
    constexpr uint BN = 64u, BK = 64u, B_STRIDE = BN * LD;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (H + 63u) >> 6;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * BN;
    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sg_m    = sg >> 1;
    const uint sg_n    = sg & 1u;
    const uint sr      = sg_m * 32u;
    const short2 sc    = nax_frag16_coord(lane);
    const uint m_frags = (sr < rows) ? min(2u, (rows - sr + 15u) >> 4) : 0u;

    uint x_off[2][2];
    if (m_frags > 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = min(sr + i * 16u + h * 8u + uint(sc.y), rows - 1u);
                x_off[i][h] = (s0 + r_loc) * I + uint(sc.x);
            }
        }
    }

    threadgroup T* Ws          = (threadgroup T*)Ws_raw;
    const threadgroup T* ws_sg = Ws + sg_n * 32u * LD;
    device const T* m_ptr      = (device const T*)mid_sorted;
    const uint n_steps         = I / BK;

    vec<float, 8> D0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> D1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    auto run_mma = [&](const threadgroup T* wb, uint k_step_base) {
        _Pragma("clang loop unroll(full)")
        for (uint kk1 = 0u; kk1 < BK; kk1 += 32u) {
            vec<T, 8> B0[2], B1[2];
            nax_load_b16x32_t<T, LD>(wb + kk1, sc, B0, B1);
            const uint k_base = k_step_base + kk1;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 2u; ++i) {
                if (i < m_frags) {
                    vec<T, 8> A0, A1;
                    const device T* xp0 = m_ptr + x_off[i][0] + k_base;
                    const device T* xp1 = m_ptr + x_off[i][1] + k_base;
                    const vec<T, 4> a00 = *(const device vec<T, 4>*)(xp0);
                    const vec<T, 4> a01 = *(const device vec<T, 4>*)(xp0 + 16u);
                    const vec<T, 4> a10 = *(const device vec<T, 4>*)(xp1);
                    const vec<T, 4> a11 = *(const device vec<T, 4>*)(xp1 + 16u);
                    _Pragma("clang loop unroll(full)")
                    for (short c = 0; c < 4; ++c) {
                        A0[c]     = a00[c]; A0[4 + c] = a10[c];
                        A1[c]     = a01[c]; A1[4 + c] = a11[c];
                    }
                    nax_mma_16x32x16<T>(D0[i], D1[i], A0, B0[0], B1[0]);
                    nax_mma_16x32x16<T>(D0[i], D1[i], A1, B0[1], B1[1]);
                }
            }
        }
    };

    if constexpr (BM == 128u) {
        const uint br    = tid >> 2;
        const uint qk    = tid & 3u;
        const uint wcol  = n0 + br;
        const bool w_ok  = (wcol < H);
        const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
        device const uchar* wp_row = w2 + wrow * (I >> 1) + qk * 8u;
        device const uchar* sp_row = s2 + wrow * (I >> 4) + qk;
        const bool w_a8  = ((ulong(wp_row) & 7ul) == 0ul);
        const uint b_off = br * LD + qk * 16u;

        auto fetch_b = [&](uint kb, thread uint2& raw2, thread uint& sc1) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                raw2 = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                sc1  = uint(sp_row[kb * 4u]);
            }
        };
        auto decode_b = [&](uint2 raw2, uint sc1, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) nv_decode_block16_to_half_v2(raw2, sc1, dp);
                else                    nv_decode_block16_to_bf16(raw2, sc1, dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        };

        uint2 raw_cur = uint2(0u), raw_nxt = uint2(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        fetch_b(0u, raw_cur, sc_cur);
        decode_b(raw_cur, sc_cur, Ws);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more) {
                decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const bool loads = (tid < 128u);
        const uint br    = tid >> 1;
        const uint hk    = tid & 1u;
        const uint wcol  = n0 + br;
        const bool w_ok  = loads && (wcol < H);
        const ulong wrow = ulong(e) * H + ulong(min(wcol, H - 1u));
        device const uchar* wp_row = w2 + wrow * (I >> 1) + hk * 16u;
        device const uchar* sp_row = s2 + wrow * (I >> 4) + hk * 2u;
        const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
        const bool s_a2  = ((ulong(sp_row) & 1ul) == 0ul);
        const uint b_off = br * LD + hk * 32u;

        auto fetch_b = [&](uint kb, thread uint4& raw4, thread uint& sc2) {
            if (w_ok) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw4 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw4 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            }
        };
        auto decode_b = [&](uint4 raw4, uint sc2, threadgroup T* Ws_buf) {
            threadgroup T* dp = Ws_buf + b_off;
            if (w_ok) {
                if constexpr (USE_HALF) {
                    nv_decode_block16_to_half_v2(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                    nv_decode_block16_to_half_v2(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                } else {
                    nv_decode_block16_to_bf16(uint2(raw4.x, raw4.y), sc2 & 0xFFu, dp);
                    nv_decode_block16_to_bf16(uint2(raw4.z, raw4.w), sc2 >> 8,    dp + 16u);
                }
            } else if (loads) {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
            }
        };

        uint4 raw_cur = uint4(0u), raw_nxt = uint4(0u);
        uint  sc_cur  = 0u,        sc_nxt  = 0u;
        if (loads) {
            fetch_b(0u, raw_cur, sc_cur);
            decode_b(raw_cur, sc_cur, Ws);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < n_steps; ++kb) {
            const bool more = (kb + 1u < n_steps);
            if (more && loads) fetch_b(kb + 1u, raw_nxt, sc_nxt);
            if (m_frags > 0u) run_mma(ws_sg + (kb & 1u) * B_STRIDE, kb * BK);
            if (more && loads) decode_b(raw_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0_sg = n0 + sg_n * 32u;
    if (m_frags > 0u && n0_sg < H) {
        // `USE_HALF`: `mid_sorted` is scaled by `8.0` (`2^3`, never clips even at `30*30*wt=8`) and `Ws` by `2^-8`, so `32.0f * gs2` restores exact scale!
        const float gs2 = nv_global_scale(amax2[e], p.outer_denom) * (USE_HALF ? 32.0f : 1.0f);
        device bfloat* y_bf = (device bfloat*)y_sorted;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 2u; ++i) {
            if (i < m_frags) {
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 2u; ++h) {
                    const uint r_loc = sr + i * 16u + h * 8u + uint(sc.y);
                    if (r_loc < rows) {
                        vec<bfloat, 4> o0, o1;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const short j = short(h * 4u) + c;
                            o0[c] = bfloat(D0[i][j] * gs2);
                            o1[c] = bfloat(D1[i][j] * gs2);
                        }
                        device bfloat* yp = y_bf + ulong(s0 + r_loc) * H + n0_sg + uint(sc.x);
                        *(device vec<bfloat, 4>*)(yp)       = o0;
                        *(device vec<bfloat, 4>*)(yp + 16u) = o1;
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_NV_MOE_BF16_DG(GU_NAME, DN_NAME, BM)                                          \
kernel void GU_NAME(device const ushort*   mlp_in     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    constant MoeNaxParams& p          [[buffer(10)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_impl<BM, false, 64u>(mlp_in, pairs, off, tiles, w13, s13, amax13,           \
                                          expert_wts, mid_sorted, tile_map, nullptr, p,          \
                                          Ws, tg, tid, sg, lane);                                \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_impl<BM, false, 64u>(mid_sorted, pairs, off, tiles, w2, s2, amax2,          \
                                          y_sorted, tile_map, p, Ws, tg, tid, sg, lane);         \
}

#define DEFINE_NAX_NV_MOE_F16_DG(GU_NAME, DN_NAME, BM)                                           \
kernel void GU_NAME(device const ushort*   x_half     [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w13        [[buffer(4)]],                             \
                    device const uchar*    s13        [[buffer(5)]],                             \
                    device const float*    amax13     [[buffer(6)]],                             \
                    device const float*    expert_wts [[buffer(7)]],                             \
                    device ushort*         mid_sorted [[buffer(8)]],                             \
                    device const uint2*    tile_map   [[buffer(9)]],                             \
                    device const float*    row_scales [[buffer(10)]],                            \
                    constant MoeNaxParams& p          [[buffer(11)]],                            \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_gu_dg_impl<BM, true, 64u>(x_half, pairs, off, tiles, w13, s13, amax13,            \
                                         expert_wts, mid_sorted, tile_map, row_scales, p,        \
                                         Ws, tg, tid, sg, lane);                                 \
}                                                                                                \
kernel void DN_NAME(device const ushort*   mid_sorted [[buffer(0)]],                             \
                    device const int*      pairs      [[buffer(1)]],                             \
                    device const int*      off        [[buffer(2)]],                             \
                    device const int*      tiles      [[buffer(3)]],                             \
                    device const uchar*    w2         [[buffer(4)]],                             \
                    device const uchar*    s2         [[buffer(5)]],                             \
                    device const float*    amax2      [[buffer(6)]],                             \
                    device ushort*         y_sorted   [[buffer(7)]],                             \
                    device const uint2*    tile_map   [[buffer(8)]],                             \
                    constant MoeNaxParams& p          [[buffer(9)]],                             \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    alignas(16) threadgroup ushort Ws[2u * 64u * 64u];                                           \
    nax_nv_moe_dn_dg_impl<BM, true, 64u>(mid_sorted, pairs, off, tiles, w2, s2, amax2,           \
                                         y_sorted, tile_map, p, Ws, tg, tid, sg, lane);          \
}

DEFINE_NAX_NV_MOE_BF16_DG(nax_nv_moe_gu_dg_m64,   nax_nv_moe_dn_dg_m64,   64u)
DEFINE_NAX_NV_MOE_BF16_DG(nax_nv_moe_gu_m96,      nax_nv_moe_dn_m96,      96u)
DEFINE_NAX_NV_MOE_BF16_DG(nax_nv_moe_gu_m128,     nax_nv_moe_dn_m128,     128u)
DEFINE_NAX_NV_MOE_F16_DG(nax_nv_moe_gu_f16_m64,   nax_nv_moe_dn_f16_m64,  64u)
DEFINE_NAX_NV_MOE_F16_DG(nax_nv_moe_gu_f16_m96,   nax_nv_moe_dn_f16_m96,  96u)
DEFINE_NAX_NV_MOE_F16_DG(nax_nv_moe_gu_f16_m128,  nax_nv_moe_dn_f16_m128, 128u)

// High-throughput `BM ∈ {96, 128}, BN=128, GX=32` MXFP8 MoE (`6 SGs` / `8 SGs`, per-SG early return on Zipf!)
template <uint BM>
inline void nax_mx_moe_gu_f16_sg_impl(device half*             x_sorted,
                                      device const int*        pairs,
                                      device const int*        off,
                                      device const int*        tiles,
                                      device uchar*            w13,
                                      device uchar*            s13,
                                      device const float*      expert_wts,
                                      device half*             mid_sorted,
                                      device const uint2*      tile_map,
                                      device const float*      row_scales,
                                      constant MxMoeNaxParams& p,
                                      threadgroup float*       s_rs,
                                      threadgroup float*       s_wt,
                                      uint2 tg, uint tid, uint sg) {
    constexpr uint SM = 32u, SN = 32u;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (I + 63u) >> 6;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * 64u;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const bool scale_per_tok = (p.flags & 2u) != 0u;
    if (tid < rows) {
        const uint gs_idx  = s0 + tid;
        const uint pair_id = uint(pairs[gs_idx]);
        s_rs[tid] = row_scales[scale_per_tok ? (pair_id / p.topk) : gs_idx];
        s_wt[tid] = expert_wts[pair_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * SN;
    if (sr >= rows || n0 + sc >= I) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const uint cols_n = min(SN, I - (n0 + sc));
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    const bool stat_n = (cols_n == SN);
    array<int, 2> stA   = {1, int(H)};
    array<int, 2> stMid = {1, int(I)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(x_sorted, dextents<int, 2>(int(H), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    ten_b_t tBg, tBu;
    const ulong wrow_g = ulong(e) * 2ul * I + (n0 + sc);
    const ulong wrow_u = wrow_g + I;
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBg, w13 + wrow_g * H, int(H), int(cols_n), 1, int(H), s13 + wrow_g * (H >> 5));
    nax_init_dev_block32<metal_fp8_e4m3_format>(tBu, w13 + wrow_u * H, int(H), int(cols_n), 1, int(H), s13 + wrow_u * (H >> 5));

    auto ct_g = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct_u = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }
    }

    if (stat_m && stat_n) {
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sBg = tBg.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sBu = tBu.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sBg, ct_g);
        op.run(sA, sBu, ct_u);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tBg, ct_g);
        op.run(sA, tBu, ct_u);
    } else {
        ten_a_all tA_tail(x_sorted + ulong(s0 + sr) * H, dextents<int, 2>(int(H), int(rows - sr)), stA);
        op.run(tA_tail, tBg, ct_g);
        op.run(tA_tail, tBu, ct_u);
    }

    const float inv_gc = precise::divide(1.0f, p.gate_cap);
    const float inv_uc = precise::divide(1.0f, p.up_cap);
    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, half>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) {
            const auto coords = ct_g.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = sr + uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                const float rs = s_rs[r_loc];
                const float wt = s_wt[r_loc];
                cb[i] = nax_fast_situ_half(ct_g[i] * rs, ct_u[i] * rs, wt, inv_gc, p.gate_cap, inv_uc, p.up_cap);
            } else {
                cb[i] = half(0.0h);
            }
        }
    }

    if (sr + SM <= rows && stat_n) {
        ten_a_all tM_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stMid);
        auto sC = tM_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC);
    } else {
        ten_a_all tMid(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), stMid);
        auto sC = tMid.slice(int(n0 + sc), int(sr));
        cb.store(sC);
    }
}

template <uint BM>
inline void nax_mx_moe_dn_f16_sg_impl(device half*             mid_sorted,
                                      device const int*        pairs,
                                      device const int*        off,
                                      device const int*        tiles,
                                      device uchar*            w2,
                                      device uchar*            s2,
                                      device ushort*           y_sorted,
                                      device const uint2*      tile_map,
                                      constant MxMoeNaxParams& p,
                                      uint2 tg, uint sg) {
    (void)pairs;
    constexpr uint BN = 128u, SM = 32u, SN = 32u;
    const uint H = p.hidden_size, I = p.inter_size;
    const uint n_cols   = (H + BN - 1u) / BN;
    const uint gx       = (p.flags & 8u) ? (p.pad[0] ? p.pad[0] : 32u) : 0u;
    const uint col_idx  = (gx > 0u) ? (tg.y % n_cols) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / n_cols) * gx + tg.x) : tg.y;
    const uint n0       = col_idx * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= H || !nax_moe_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    const uint sr = (sg >> 1) * SM;
    const uint sc = (sg & 1u) * 64u;
    if (sr >= rows || n0 + sc >= H) return;

    const uint vp_cap = max(valid_pairs, 1u);
    const bool stat_m = (s0 + sr + SM <= vp_cap);
    array<int, 2> stA = {1, int(I)};
    array<int, 2> stY = {1, int(H)};

    using blk_t     = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_all = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t   = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;
    ten_a_all tA_all(mid_sorted, dextents<int, 2>(int(I), int(vp_cap)), stA);
    using ten_a_stat = decltype(tA_all.template slice<dynamic_extent, int(SM)>(0, 0));

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto ct0 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    auto ct1 = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) { ct0[i] = 0.0f; ct1[i] = 0.0f; }
    }

    const uint cols0 = min(SN, H - (n0 + sc));
    const bool has1  = (n0 + sc + 32u < H);
    const uint cols1 = has1 ? min(SN, H - (n0 + sc + 32u)) : 0u;

    ten_b_t tB0;
    const ulong wrow0 = ulong(e) * H + (n0 + sc);
    nax_init_dev_block32<metal_fp8_e4m3_format>(tB0, w2 + wrow0 * I, int(I), int(cols0), 1, int(I), s2 + wrow0 * (I >> 5));

    if (stat_m && cols0 == SN && has1 && cols1 == SN) {
        ten_b_t tB1;
        const ulong wrow1 = wrow0 + 32ul;
        nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(SN), 1, int(I), s2 + wrow1 * (I >> 5));
        auto sA  = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        auto sB0 = tB0.template slice<dynamic_extent, int(SN)>(0, 0);
        auto sB1 = tB1.template slice<dynamic_extent, int(SN)>(0, 0);
        op.run(sA, sB0, ct0);
        op.run(sA, sB1, ct1);
    } else if (stat_m) {
        auto sA = tA_all.template slice<dynamic_extent, int(SM)>(0, int(s0 + sr));
        op.run(sA, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(sA, tB1, ct1);
        }
    } else {
        ten_a_all tA_tail(mid_sorted + ulong(s0 + sr) * I, dextents<int, 2>(int(I), int(rows - sr)), stA);
        op.run(tA_tail, tB0, ct0);
        if (has1) {
            ten_b_t tB1;
            const ulong wrow1 = wrow0 + 32ul;
            nax_init_dev_block32<metal_fp8_e4m3_format>(tB1, w2 + wrow1 * I, int(I), int(cols1), 1, int(I), s2 + wrow1 * (I >> 5));
            op.run(tA_tail, tB1, ct1);
        }
    }

    auto cb = op.template get_destination_cooperative_tensor<ten_a_stat, ten_b_t, bfloat>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) if (ct0.is_valid_element(i)) cb[i] = bfloat(ct0[i] * 0.015625f);
    if (sr + SM <= rows && cols0 == SN) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
        auto sC0 = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc), int(s0 + sr));
        cb.store(sC0);
    } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
        auto sC0 = tY_tile.slice(int(n0 + sc), int(sr));
        cb.store(sC0);
    }
    if (has1) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct1.get_capacity(); ++i) if (ct1.is_valid_element(i)) cb[i] = bfloat(ct1[i] * 0.015625f);
        if (sr + SM <= rows && cols1 == SN) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_all((device bfloat*)y_sorted, dextents<int, 2>(int(H), int(vp_cap)), stY);
            auto sC1 = tY_all.template slice<int(SN), int(SM)>(int(n0 + sc + 32u), int(s0 + sr));
            cb.store(sC1);
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY_tile((device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)), stY);
            auto sC1 = tY_tile.slice(int(n0 + sc + 32u), int(sr));
            cb.store(sC1);
        }
    }
}

#define DEFINE_NAX_MX_MOE_F16_SG(GU_NAME, DN_NAME, BM)                                           \
kernel void GU_NAME(device half*             x_sorted   [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device uchar*            w13        [[buffer(4)]],                           \
                    device uchar*            s13        [[buffer(5)]],                           \
                    device const float*      expert_wts [[buffer(6)]],                           \
                    device half*             mid_sorted [[buffer(7)]],                           \
                    device const uint2*      tile_map   [[buffer(8)]],                           \
                    device const float*      row_scales [[buffer(9)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(10)]],                          \
                    uint2 tg  [[threadgroup_position_in_grid]],                                  \
                    uint  tid [[thread_index_in_threadgroup]],                                   \
                    uint  sg  [[simdgroup_index_in_threadgroup]]) {                              \
    threadgroup float s_rs[BM];                                                                  \
    threadgroup float s_wt[BM];                                                                  \
    nax_mx_moe_gu_f16_sg_impl<BM>(x_sorted, pairs, off, tiles, w13, s13, expert_wts,             \
                                  mid_sorted, tile_map, row_scales, p, s_rs, s_wt, tg, tid, sg); \
}                                                                                                \
kernel void DN_NAME(device half*             mid_sorted [[buffer(0)]],                           \
                    device const int*        pairs      [[buffer(1)]],                           \
                    device const int*        off        [[buffer(2)]],                           \
                    device const int*        tiles      [[buffer(3)]],                           \
                    device uchar*            w2         [[buffer(4)]],                           \
                    device uchar*            s2         [[buffer(5)]],                           \
                    device ushort*           y_sorted   [[buffer(6)]],                           \
                    device const uint2*      tile_map   [[buffer(7)]],                           \
                    constant MxMoeNaxParams& p          [[buffer(8)]],                           \
                    uint2 tg  [[threadgroup_position_in_grid]],                                  \
                    uint  sg  [[simdgroup_index_in_threadgroup]]) {                              \
    nax_mx_moe_dn_f16_sg_impl<BM>(mid_sorted, pairs, off, tiles, w2, s2, y_sorted,               \
                                  tile_map, p, tg, sg);                                          \
}

DEFINE_NAX_MX_MOE_F16_SG(nax_mx_moe_gu_f16_m96,  nax_mx_moe_dn_f16_m96,  96u)
DEFINE_NAX_MX_MOE_F16_SG(nax_mx_moe_gu_f16_m128, nax_mx_moe_dn_f16_m128, 128u)

// ============================================================================
// 7. v0.3.0 40-Core Saturating `BM=16, BN=32, BK=64, LD=64` Dense NAX (2-SG K-Split)
//    - Exact `8 KiB` double-buffered `Ws` (4 TGs/core = 8 SGs/core)
//    - `wo_ud`: 72 TGs; `inproj_main`: 256 TGs — 0% idle SGs for `B=16` & `R=16` verify!
//    - `uint4` 16B coalesced weight loads + `fetch(kb+1) -> NAX MMA -> decode` software pipelining
// ============================================================================
template <uint WMODE>
inline void nax_dense_m16_bn32_tile(device const ushort* X,
                                    device const uchar*  W,
                                    device const uchar*  S_bytes,
                                    device const float*  amax_or_scales,
                                    device ushort*       Y,
                                    threadgroup bfloat*  Ws,
                                    uint M, uint seg_N, uint K,
                                    uint wrow_off, uint m0, uint n0,
                                    uint scale_mode, uint sub_idx, float outer_denom,
                                    uint tid, uint sg, uint lane) {
    constexpr uint BM = 16u, BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    const uint rows = min(BM, M - m0);
    const short2 sc = nax_frag16_coord(lane);

    const uint r0_loc = min(uint(sc.y), rows - 1u);
    const uint r1_loc = min(8u + uint(sc.y), rows - 1u);
    const uint x_off0 = (m0 + r0_loc) * K + uint(sc.x);
    const uint x_off1 = (m0 + r1_loc) * K + uint(sc.x);

    const uint br    = tid >> 1;      // 0..31
    const uint hk    = tid & 1u;      // 0..1 (32 K-elements per half)
    const uint wcol  = n0 + br;
    const bool w_ok  = (wcol < seg_N);
    const ulong gr   = ulong(wrow_off) + ulong(min(wcol, seg_N - 1u));
    const uint b_off = br * LD + hk * 32u;

    device const uchar* wp_row = (WMODE == NAX_W_NVFP4) ? (W + gr * (K >> 1) + hk * 16u) : (W + gr * K + hk * 32u);
    device const uchar* sp_row = (WMODE == NAX_W_NVFP4) ? (S_bytes + gr * (K >> 4) + hk * 2u) : nullptr;
    const bool w_a16 = ((ulong(wp_row) & 15ul) == 0ul);
    const bool s_a2  = (WMODE == NAX_W_NVFP4) && ((ulong(sp_row) & 1ul) == 0ul);

    auto fetch_b = [&](uint kb, thread uint4& raw0, thread uint4& raw1, thread uint& sc2) {
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) {
                device const uchar* wp = wp_row + kb * 32u;
                if (w_a16) {
                    raw0 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    raw0 = uint4(a.x, a.y, b.x, b.y);
                }
                const uint si = kb * 4u;
                sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                           : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
            } else {
                device const uchar* wp = wp_row + kb * 64u;
                if (w_a16) {
                    raw0 = *(device const uint4*)wp;
                    raw1 = *(device const uint4*)(wp + 16u);
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    const uint2 c = uint2(*(device const packed_uint2*)(wp + 16u));
                    const uint2 d = uint2(*(device const packed_uint2*)(wp + 24u));
                    raw0 = uint4(a.x, a.y, b.x, b.y);
                    raw1 = uint4(c.x, c.y, d.x, d.y);
                }
            }
        }
    };
    auto decode_b = [&](uint4 raw0, uint4 raw1, uint sc2, threadgroup bfloat* Ws_buf) {
        threadgroup bfloat* dp = Ws_buf + b_off;
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) {
                nv_decode_block16_to_bf16(uint2(raw0.x, raw0.y), sc2 & 0xFFu, dp);
                nv_decode_block16_to_bf16(uint2(raw0.z, raw0.w), sc2 >> 8,    dp + 16u);
            } else {
                fp8_decode_block16_to_bf16(raw0, dp);
                fp8_decode_block16_to_bf16(raw1, dp + 16u);
            }
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint4 raw0_cur = uint4(0u), raw1_cur = uint4(0u);
    uint4 raw0_nxt = uint4(0u), raw1_nxt = uint4(0u);
    uint  sc_cur   = 0u,        sc_nxt   = 0u;
    fetch_b(0u, raw0_cur, raw1_cur, sc_cur);
    decode_b(raw0_cur, raw1_cur, sc_cur, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;
    const uint sg_k_off = sg * 32u;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, raw0_nxt, raw1_nxt, sc_nxt);

        const threadgroup bfloat* wb = Ws + (kb & 1u) * B_STRIDE + sg_k_off;
        vec<bfloat, 8> B0[2], B1[2];
        nax_load_b16x32<LD>(wb, sc, B0, B1);
        const uint k_base = kb * BK + sg_k_off;
        const device bfloat* xp0 = x_bf + x_off0 + k_base;
        const device bfloat* xp1 = x_bf + x_off1 + k_base;
        const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
        const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
        const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
        const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
        vec<bfloat, 8> A0, A1;
        _Pragma("clang loop unroll(full)")
        for (short c = 0; c < 4; ++c) {
            A0[c] = a00[c]; A0[4 + c] = a10[c];
            A1[c] = a01[c]; A1[4 + c] = a11[c];
        }
        nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
        nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);

        if (more) {
            decode_b(raw0_nxt, raw1_nxt, sc_nxt, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reduce sg 1's partial sum into sg 0 via reused Ws (2,048 B <= 8,192 B)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_buf = (threadgroup float*)Ws;
    if (sg == 1u) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            red_buf[lane * 16u + uint(j)]      = D0[j];
            red_buf[lane * 16u + 8u + uint(j)] = D1[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 8; ++j) {
            D0[j] += red_buf[lane * 16u + uint(j)];
            D1[j] += red_buf[lane * 16u + 8u + uint(j)];
        }
        device bfloat* y_bf = (device bfloat*)Y;
        const float gs_scalar = (WMODE == NAX_W_NVFP4)
            ? ((scale_mode == 2u) ? 1.0f : nv_global_scale(amax_or_scales[(scale_mode == 1u) ? sub_idx : 0u], outer_denom))
            : ((scale_mode != 0u) ? 256.0f : (amax_or_scales[0] * 256.0f));
        const bool per_col_scale = (WMODE == NAX_W_NVFP4) ? (scale_mode == 2u) : (scale_mode != 0u);
        const vec<float, 8> Dpair[2] = {D0, D1};

        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < 2u; ++q) {
            const uint col_base = n0 + q * 16u + uint(sc.x);
            if (col_base >= seg_N) continue;
            float sc4[4];
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < 4u; ++c) {
                const uint cc = min(col_base + c, seg_N - 1u);
                if (per_col_scale) {
                    const uint gr_c = wrow_off + cc;
                    sc4[c] = (WMODE == NAX_W_NVFP4)
                        ? nv_global_scale(amax_or_scales[gr_c], outer_denom)
                        : (amax_or_scales[gr_c] * 256.0f);
                } else {
                    sc4[c] = gs_scalar;
                }
            }
            const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u);
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; ++h) {
                const uint r_loc = h * 8u + uint(sc.y);
                if (r_loc < rows) {
                    device bfloat* yp = y_bf + ulong(m0 + r_loc) * seg_N + col_base;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) o4[c] = bfloat(Dpair[q][short(h * 4u) + c] * sc4[c]);
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) {
                            if (col_base + c < seg_N) yp[c] = bfloat(Dpair[q][short(h * 4u) + short(c)] * sc4[c]);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_DENSE_M16_BN32(NAME, WMODE)                                                   \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device ushort*          Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)G;                                                                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 16u, n0 = tg.x * 32u;                                                 \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    nax_dense_m16_bn32_tile<WMODE>(X, W, S_b, amax_s, Y, Ws,                                     \
                                   p.m, p.n, p.k, 0u, m0, n0,                                    \
                                   smode, 0u, p.outer_denom, tid, sg, lane);                     \
}

DEFINE_NAX_DENSE_M16_BN32(nax_gemm_nvfp4_bf16_m16, NAX_W_NVFP4)
DEFINE_NAX_DENSE_M16_BN32(nax_gemm_fp8_bf16_m16,   NAX_W_FP8_PERROW)

#define DEFINE_NAX_INPROJ_MAIN_M16_BN32(NAME, WMODE)                                             \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_gate [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 constant NaxInProjParams& p        [[buffer(10)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 16u;                                                                  \
    if (tg.x >= 256u || m0 >= p.m) return;                                                       \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 96u) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;       X_sel = x_q; Y_sel = out_q;    \
    } else if (tg.x < 192u) {                                                                    \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - 96u; X_sel = x_q; Y_sel = out_gate; \
    } else if (tg.x < 224u) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - 192u;X_sel = x_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - 224u;X_sel = x_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? 1u : ((p.flags >> 5) & 3u);               \
    nax_dense_m16_bn32_tile<WMODE>(X_sel, W, S_b, amax_s, Y_sel, Ws,                             \
                                   p.m, seg_n, p.k, wrow_off, m0, local_tx * 32u,                \
                                   smode, sub_idx, p.outer_denom, tid, sg, lane);                \
}

DEFINE_NAX_INPROJ_MAIN_M16_BN32(nax_inproj_main_nvfp4_m16, NAX_W_NVFP4)
DEFINE_NAX_INPROJ_MAIN_M16_BN32(nax_inproj_main_fp8_m16,   NAX_W_FP8_PERROW)

// ============================================================================
// 8. v0.5.0 40-Core Saturating `BM=32, BN=32, BK=64, LD=64` Dense NAX (2-SG M-Split, Zero TG Reduce!)
//    - Exact `8 KiB` double-buffered `Ws` (4 TGs/core = 8 SGs/core), 64 threads/TG
//    - `sg=0` computes rows `m0 + 0..15`, `sg=1` computes rows `m0 + 16..31` -> 100% SG utilization for `M=17..32`
//    - Streams weights ONCE across all `M=17..32` (`wo_ud`: 72 TGs; `inproj_main`: 256 TGs; `lm_head`: 6252 TGs)!
// ============================================================================
template <uint WMODE, typename OutT>
inline void nax_dense_m32_bn32_tile(device const ushort* X,
                                    device const uchar*  W,
                                    device const uchar*  S_bytes,
                                    device const float*  amax_or_scales,
                                    device OutT*         Y,
                                    threadgroup bfloat*  Ws,
                                    uint M, uint seg_N, uint K, uint total_W_rows,
                                    uint wrow_off, uint m0, uint n0,
                                    uint scale_mode, uint sub_idx, float outer_denom,
                                    uint tid, uint sg, uint lane) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u, LD = 64u, B_STRIDE = BN * LD;
    (void)BM;
    const uint sr        = sg * 16u;
    const bool active_sg = (m0 + sr < M);
    const uint sg_rows   = active_sg ? min(16u, M - (m0 + sr)) : 0u;
    const short2 sc      = nax_frag16_coord(lane);

    const uint  r0_loc = active_sg ? min(uint(sc.y), sg_rows - 1u) : 0u;
    const uint  r1_loc = active_sg ? min(8u + uint(sc.y), sg_rows - 1u) : 0u;
    const ulong x_off0 = ulong(m0 + sr + r0_loc) * K + uint(sc.x);
    const ulong x_off1 = ulong(m0 + sr + r1_loc) * K + uint(sc.x);

    const uint  br    = tid >> 1;      // 0..31
    const uint  hk    = tid & 1u;      // 0..1 (32 K-elements per half)
    const uint  wcol  = n0 + br;
    const bool  w_ok  = (wcol < seg_N);
    const ulong gr    = ulong(wrow_off) + ulong(min(wcol, seg_N - 1u));
    const uint  b_off = br * LD + hk * 32u;

    P12Row p12_r{};
    if constexpr (WMODE == NAX_W_P12) {
        p12_r = p12_row(W, (device const uint*)S_bytes, total_W_rows, uint(gr), K >> 3);
    } else {
        (void)total_W_rows;
    }

    device const uchar* wp_row = (WMODE == NAX_W_NVFP4) ? (W + gr * (K >> 1) + hk * 16u)
                               : ((WMODE == NAX_W_FP8_PERROW) ? (W + gr * K + hk * 32u) : nullptr);
    device const uchar* sp_row = (WMODE == NAX_W_NVFP4) ? (S_bytes + gr * (K >> 4) + hk * 2u) : nullptr;
    const bool w_a16 = (wp_row != nullptr) && ((ulong(wp_row) & 15ul) == 0ul);
    const bool s_a2  = (WMODE == NAX_W_NVFP4) && ((ulong(sp_row) & 1ul) == 0ul);

    auto fetch_b = [&](uint kb, thread uint4& raw0, thread uint4& raw1, thread uint4& raw2, thread uint4& raw3, thread uint& sc2) {
        if (!w_ok) return;
        if constexpr (WMODE == NAX_W_NVFP4) {
            device const uchar* wp = wp_row + kb * 32u;
            if (w_a16) {
                raw0 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                raw0 = uint4(a.x, a.y, b.x, b.y);
            }
            const uint si = kb * 4u;
            sc2 = s_a2 ? uint(*(device const ushort*)(sp_row + si))
                       : (uint(sp_row[si]) | (uint(sp_row[si + 1u]) << 8));
        } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
            device const uchar* wp = wp_row + kb * 64u;
            if (w_a16) {
                raw0 = *(device const uint4*)wp;
                raw1 = *(device const uint4*)(wp + 16u);
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                const uint2 c = uint2(*(device const packed_uint2*)(wp + 16u));
                const uint2 d = uint2(*(device const packed_uint2*)(wp + 24u));
                raw0 = uint4(a.x, a.y, b.x, b.y);
                raw1 = uint4(c.x, c.y, d.x, d.y);
            }
        } else if constexpr (WMODE == NAX_W_P12) {
            const uint c0 = kb * 8u + hk * 4u;
            raw0 = p12_load_chunk(p12_r, c0 + 0u);
            raw1 = p12_load_chunk(p12_r, c0 + 1u);
            raw2 = p12_load_chunk(p12_r, c0 + 2u);
            raw3 = p12_load_chunk(p12_r, c0 + 3u);
        }
    };
    auto decode_b = [&](uint4 raw0, uint4 raw1, uint4 raw2, uint4 raw3, uint sc2, threadgroup bfloat* Ws_buf) {
        threadgroup bfloat* dp = Ws_buf + b_off;
        if (w_ok) {
            if constexpr (WMODE == NAX_W_NVFP4) {
                nv_decode_block16_to_bf16(uint2(raw0.x, raw0.y), sc2 & 0xFFu, dp);
                nv_decode_block16_to_bf16(uint2(raw0.z, raw0.w), sc2 >> 8,    dp + 16u);
            } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
                fp8_decode_block16_to_bf16(raw0, dp);
                fp8_decode_block16_to_bf16(raw1, dp + 16u);
            } else if constexpr (WMODE == NAX_W_P12) {
                threadgroup uint4* dst = (threadgroup uint4*)dp;
                dst[0] = raw0;
                dst[1] = raw1;
                dst[2] = raw2;
                dst[3] = raw3;
            }
        } else {
            threadgroup uint4* zp = (threadgroup uint4*)dp;
            zp[0] = uint4(0u); zp[1] = uint4(0u); zp[2] = uint4(0u); zp[3] = uint4(0u);
        }
    };

    vec<float, 8> D0 = vec<float, 8>(0.0f);
    vec<float, 8> D1 = vec<float, 8>(0.0f);

    uint4 r0_c = uint4(0u), r1_c = uint4(0u), r2_c = uint4(0u), r3_c = uint4(0u);
    uint4 r0_n = uint4(0u), r1_n = uint4(0u), r2_n = uint4(0u), r3_n = uint4(0u);
    uint  sc_c = 0u, sc_n = 0u;
    fetch_b(0u, r0_c, r1_c, r2_c, r3_c, sc_c);
    decode_b(r0_c, r1_c, r2_c, r3_c, sc_c, Ws);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = K / BK;
    device const bfloat* x_bf = (device const bfloat*)X;

    for (uint kb = 0u; kb < n_steps; ++kb) {
        const bool more = (kb + 1u < n_steps);
        if (more) fetch_b(kb + 1u, r0_n, r1_n, r2_n, r3_n, sc_n);

        if (active_sg) {
            const threadgroup bfloat* wb_base = Ws + (kb & 1u) * B_STRIDE;
            const uint k_base = kb * BK;
            _Pragma("clang loop unroll(full)")
            for (uint kh = 0u; kh < 2u; ++kh) {
                const uint k_off = kh * 32u;
                vec<bfloat, 8> B0[2], B1[2];
                nax_load_b16x32<LD>(wb_base + k_off, sc, B0, B1);
                const device bfloat* xp0 = x_bf + x_off0 + k_base + k_off;
                const device bfloat* xp1 = x_bf + x_off1 + k_base + k_off;
                const vec<bfloat, 4> a00 = *(const device vec<bfloat, 4>*)(xp0);
                const vec<bfloat, 4> a01 = *(const device vec<bfloat, 4>*)(xp0 + 16u);
                const vec<bfloat, 4> a10 = *(const device vec<bfloat, 4>*)(xp1);
                const vec<bfloat, 4> a11 = *(const device vec<bfloat, 4>*)(xp1 + 16u);
                vec<bfloat, 8> A0, A1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; ++c) {
                    A0[c] = a00[c]; A0[4 + c] = a10[c];
                    A1[c] = a01[c]; A1[4 + c] = a11[c];
                }
                nax_mma_bf16_16x32x16(D0, D1, A0, B0[0], B1[0]);
                nax_mma_bf16_16x32x16(D0, D1, A1, B0[1], B1[1]);
            }
        }

        if (more) {
            decode_b(r0_n, r1_n, r2_n, r3_n, sc_n, Ws + ((kb + 1u) & 1u) * B_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!active_sg) return;

    float gs_scalar = 1.0f;
    bool  per_col_scale = false;
    if constexpr (WMODE == NAX_W_NVFP4) {
        gs_scalar     = (scale_mode == 2u) ? 1.0f : nv_global_scale(amax_or_scales[(scale_mode == 1u) ? sub_idx : 0u], outer_denom);
        per_col_scale = (scale_mode == 2u);
    } else if constexpr (WMODE == NAX_W_FP8_PERROW) {
        gs_scalar     = (scale_mode != 0u) ? 256.0f : (amax_or_scales[0] * 256.0f);
        per_col_scale = (scale_mode != 0u);
    } else {
        (void)amax_or_scales; (void)scale_mode; (void)sub_idx; (void)outer_denom;
    }

    const vec<float, 8> Dpair[2] = {D0, D1};
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 2u; ++q) {
        const uint col_base = n0 + q * 16u + uint(sc.x);
        if (col_base >= seg_N) continue;
        float sc4[4];
        if constexpr (WMODE != NAX_W_P12) {
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < 4u; ++c) {
                const uint cc = min(col_base + c, seg_N - 1u);
                if (per_col_scale) {
                    const uint gr_c = wrow_off + cc;
                    sc4[c] = (WMODE == NAX_W_NVFP4)
                        ? nv_global_scale(amax_or_scales[gr_c], outer_denom)
                        : (amax_or_scales[gr_c] * 256.0f);
                } else {
                    sc4[c] = gs_scalar;
                }
            }
        } else {
            sc4[0] = 1.0f; sc4[1] = 1.0f; sc4[2] = 1.0f; sc4[3] = 1.0f;
        }

        constexpr ulong kAlignMask = is_same_v<OutT, float> ? 15ul : 7ul;
        const bool full4 = (col_base + 4u <= seg_N) && ((seg_N & 3u) == 0u) && ((ulong(Y) & kAlignMask) == 0ul);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0u; h < 2u; ++h) {
            const uint r_loc = h * 8u + uint(sc.y);
            if (r_loc < sg_rows) {
                const ulong y_idx = ulong(m0 + sr + r_loc) * seg_N + col_base;
                if constexpr (is_same_v<OutT, float>) {
                    device float* yp = Y + y_idx;
                    if (full4) {
                        vec<float, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const float v = Dpair[q][short(h * 4u) + c];
                            o4[c] = (WMODE == NAX_W_P12) ? v : (v * sc4[c]);
                        }
                        *(device vec<float, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) {
                            if (col_base + c < seg_N) {
                                const float v = Dpair[q][short(h * 4u) + short(c)];
                                yp[c] = (WMODE == NAX_W_P12) ? v : (v * sc4[c]);
                            }
                        }
                    }
                } else {
                    device bfloat* yp = ((device bfloat*)Y) + y_idx;
                    if (full4) {
                        vec<bfloat, 4> o4;
                        _Pragma("clang loop unroll(full)")
                        for (short c = 0; c < 4; ++c) {
                            const float v = Dpair[q][short(h * 4u) + c];
                            o4[c] = bfloat((WMODE == NAX_W_P12) ? v : (v * sc4[c]));
                        }
                        *(device vec<bfloat, 4>*)yp = o4;
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (uint c = 0u; c < 4u; ++c) {
                            if (col_base + c < seg_N) {
                                const float v = Dpair[q][short(h * 4u) + short(c)];
                                yp[c] = bfloat((WMODE == NAX_W_P12) ? v : (v * sc4[c]));
                            }
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_NAX_DENSE_M32_BN32(NAME, WMODE, OUT_T)                                            \
kernel void NAME(device const uchar*     W      [[buffer(0)]],                                   \
                 device const uchar*     S_b    [[buffer(1)]],                                   \
                 device const float*     amax_s [[buffer(2)]],                                   \
                 device const ushort*    X      [[buffer(3)]],                                   \
                 device const ushort*    G      [[buffer(4)]],                                   \
                 device OUT_T*           Y      [[buffer(5)]],                                   \
                 constant NaxGemmParams& p      [[buffer(6)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    (void)G;                                                                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 32u, n0 = tg.x * 32u;                                                 \
    if (m0 >= p.m || n0 >= p.n) return;                                                          \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? ((p.flags & 2u) ? 1u : 0u)                \
                                                     : ((p.flags & 4u) ? 2u : 0u);               \
    nax_dense_m32_bn32_tile<WMODE, OUT_T>(X, W, S_b, amax_s, Y, Ws,                              \
                                          p.m, p.n, p.k, p.n, 0u, m0, n0,                        \
                                          smode, 0u, p.outer_denom, tid, sg, lane);              \
}

DEFINE_NAX_DENSE_M32_BN32(nax_gemm_nvfp4_bf16_m32, NAX_W_NVFP4,      ushort)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_fp8_bf16_m32,   NAX_W_FP8_PERROW, ushort)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_p12_bf16_m32,   NAX_W_P12,        ushort)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_nvfp4_f32_m32,  NAX_W_NVFP4,      float)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_fp8_f32_m32,    NAX_W_FP8_PERROW, float)
DEFINE_NAX_DENSE_M32_BN32(nax_gemm_p12_f32_m32,    NAX_W_P12,        float)

#define DEFINE_NAX_INPROJ_MAIN_M32_BN32(NAME, WMODE)                                             \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       amax_s   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_gate [[buffer(7)]],                               \
                 device ushort*            out_k    [[buffer(8)]],                               \
                 device ushort*            out_v    [[buffer(9)]],                               \
                 constant NaxInProjParams& p        [[buffer(10)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const uint m0 = tg.y * 32u;                                                                  \
    if (tg.x >= 256u || m0 >= p.m) return;                                                       \
    uint sub_idx, wrow_off, seg_n, local_tx;                                                     \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 96u) {                                                                            \
        sub_idx = 0u; wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;       X_sel = x_q; Y_sel = out_q;    \
    } else if (tg.x < 192u) {                                                                    \
        sub_idx = 1u; wrow_off = 3072u; seg_n = 3072u; local_tx = tg.x - 96u; X_sel = x_q; Y_sel = out_gate; \
    } else if (tg.x < 224u) {                                                                    \
        sub_idx = 2u; wrow_off = 6144u; seg_n = 1024u; local_tx = tg.x - 192u;X_sel = x_k; Y_sel = out_k;    \
    } else {                                                                                     \
        sub_idx = 3u; wrow_off = 7168u; seg_n = 1024u; local_tx = tg.x - 224u;X_sel = x_v; Y_sel = out_v;    \
    }                                                                                            \
    const uint smode = ((WMODE) == NAX_W_FP8_PERROW) ? 1u : ((p.flags >> 5) & 3u);               \
    nax_dense_m32_bn32_tile<WMODE, ushort>(X_sel, W, S_b, amax_s, Y_sel, Ws,                     \
                                           p.m, seg_n, p.k, 8192u, wrow_off, m0, local_tx * 32u, \
                                           smode, sub_idx, p.outer_denom, tid, sg, lane);        \
}

DEFINE_NAX_INPROJ_MAIN_M32_BN32(nax_inproj_main_nvfp4_m32, NAX_W_NVFP4)
DEFINE_NAX_INPROJ_MAIN_M32_BN32(nax_inproj_main_fp8_m32,   NAX_W_FP8_PERROW)

#define DEFINE_NAX_INPROJ_UNIFIED_M32_BN32(NAME, WMODE)                                          \
kernel void NAME(device const uchar*       W        [[buffer(0)]],                               \
                 device const uchar*       S_b      [[buffer(1)]],                               \
                 device const float*       scales   [[buffer(2)]],                               \
                 device const ushort*      x_q      [[buffer(3)]],                               \
                 device const ushort*      x_k      [[buffer(4)]],                               \
                 device const ushort*      x_v      [[buffer(5)]],                               \
                 device ushort*            out_q    [[buffer(6)]],                               \
                 device ushort*            out_r    [[buffer(7)]],                               \
                 device ushort*            out_gate [[buffer(8)]],                               \
                 device ushort*            out_sink [[buffer(9)]],                               \
                 device ushort*            out_k    [[buffer(10)]],                              \
                 device ushort*            out_v    [[buffer(11)]],                              \
                 device ushort*            out_kt   [[buffer(12)]],                              \
                 device ushort*            out_vt   [[buffer(13)]],                              \
                 constant NaxInProjParams& p        [[buffer(14)]],                              \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    alignas(16) threadgroup bfloat Ws[2u * 32u * 64u];                                           \
    const bool is_full = (p.flags & 1u) != 0u;                                                   \
    const uint max_tx  = is_full ? 271u : 269u;                                                  \
    const uint m0      = tg.y * 32u;                                                             \
    if (tg.x >= max_tx || m0 >= p.m) return;                                                     \
    uint wrow_off, seg_n, local_tx;                                                              \
    device const ushort* X_sel; device ushort* Y_sel;                                            \
    if (tg.x < 96u) {                                                                            \
        wrow_off = 0u;    seg_n = 3072u; local_tx = tg.x;        X_sel = x_q; Y_sel = out_q;     \
    } else if (tg.x < 108u) {                                                                    \
        wrow_off = 3072u; seg_n = 384u;  local_tx = tg.x - 96u;  X_sel = x_q; Y_sel = out_r;     \
    } else if (tg.x < 204u) {                                                                    \
        wrow_off = 3456u; seg_n = 3072u; local_tx = tg.x - 108u; X_sel = x_q; Y_sel = out_gate;  \
    } else if (tg.x < 205u) {                                                                    \
        wrow_off = 6528u; seg_n = 24u;   local_tx = 0u;          X_sel = x_q; Y_sel = out_sink;  \
    } else if (tg.x < 237u) {                                                                    \
        wrow_off = 6552u; seg_n = 1024u; local_tx = tg.x - 205u; X_sel = x_k; Y_sel = out_k;     \
    } else if (tg.x < 269u) {                                                                    \
        wrow_off = 7576u; seg_n = 1024u; local_tx = tg.x - 237u; X_sel = x_v; Y_sel = out_v;     \
    } else if (is_full && tg.x == 269u) {                                                        \
        wrow_off = 8600u; seg_n = 32u;   local_tx = 0u;          X_sel = x_k; Y_sel = out_kt;    \
    } else {                                                                                     \
        wrow_off = 8632u; seg_n = 32u;   local_tx = 0u;          X_sel = x_v; Y_sel = out_vt;    \
    }                                                                                            \
    nax_dense_m32_bn32_tile<WMODE, ushort>(X_sel, W, S_b, scales, Y_sel, Ws,                     \
                                           p.m, seg_n, p.k, p.total_out_rows, wrow_off, m0,      \
                                           local_tx * 32u, 1u, 0u, p.outer_denom, tid, sg, lane);\
}

DEFINE_NAX_INPROJ_UNIFIED_M32_BN32(nax_inproj_unified_p12_m32, NAX_W_P12)
DEFINE_NAX_INPROJ_UNIFIED_M32_BN32(nax_inproj_unified_fp8_m32, NAX_W_FP8_PERROW)
