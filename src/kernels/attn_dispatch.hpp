#pragma once

// src/kernels/attn_dispatch.hpp — Internal Worker 3 Dispatcher & Shared Kernel ABI
//
// Exposes `dynamo::AttnDispatcher` for composition inside Worker 4's concrete `KernelRegistry`
// while letting `src/kernels/attn_dispatch.mm` build cleanly standalone in this worktree.

#include "dynamo/kernels.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"

#include <cstdint>
#include <vector>

namespace dynamo {

namespace attn_abi {

// Exact 16-byte-aligned POD parameter blocks shared with shaders/*.metal.

struct alignas(16) ShortConvParams {
    uint32_t T;
    uint32_t C;
    uint32_t Hk;
    uint32_t K;
    uint32_t Rr;
    uint32_t pos0;
    uint32_t flags;     // bit0: write ring in-kernel, bit1: dyn conv, bit2: res first, bit3: res non-first, bit4: has_tree_conv
    float    cscale;    // 5^-0.5 static, 9^-0.5 dynamic
    uint32_t num_blocks;
    uint32_t row_offset;
    uint32_t pad[2];
    uint32_t tree_parent[4];
};
static_assert(sizeof(ShortConvParams) == 64);

struct alignas(16) AttnResParams {
    uint32_t T;
    uint32_t D;
    uint32_t N_blocks;
    uint32_t Q;
    uint32_t S;
    uint32_t Sd;
    uint32_t G;
    uint32_t flags;     // bit0: has_addend, bit1: has_norm, bit2: is_block_first, bit3: is_layer0,
                        // bit4: export_tap, bit5: write_pair, bit6: write_x_qkv, bit7: looped_pass,
                        // bit8: norm_Broadcast0, bit9: is_final_visit
    uint32_t q_down;    // QuantKind for ctrl_down
    uint32_t q_gain;    // QuantKind for ctrl_gain
    uint32_t q_forget;  // QuantKind for ctrl_forget
    uint32_t row_offset;
    uint32_t n_rows_chunk;
    uint32_t stream_idx;
    float    eps;
    float    src_eps;
};
static_assert(sizeof(AttnResParams) == 64);

struct alignas(16) VisitInProjParams {
    uint32_t T;
    uint32_t D;
    uint32_t N_blocks;
    uint32_t S;
    uint32_t flags;     // bit0: is_layer0, bit1: export_tap, bit2: is_full_layer, bit3: split_sensitive,
                        // bit4: write_x_qkv, bit5: group_sums, bit6: amax_4seg
    uint32_t n_q;
    uint32_t n_r;
    uint32_t n_gate;
    uint32_t n_sink;
    uint32_t n_k;
    uint32_t n_v;
    uint32_t n_kt;
    uint32_t n_vt;
    uint32_t quant_main; // QuantKind
    uint32_t quant_r;
    uint32_t quant_sink;
    uint32_t quant_taps;
    uint32_t g_main;
    uint32_t g_r;
    uint32_t g_sink;
    uint32_t g_taps;
    uint32_t gtot;
    float    outer_denom;
    float    eps;
    float    src_eps;
    uint32_t pad[3];
};
static_assert(sizeof(VisitInProjParams) == 112);

struct alignas(16) RouterNormParams {
    uint32_t T;
    uint32_t D;
    uint32_t E;
    uint32_t K_top;
    uint32_t N_blocks;
    uint32_t Rr;
    uint32_t pos0;
    uint32_t n_wo_tgs;
    uint32_t flags;     // bit0: fuse_gate, bit1: is_block_first, bit2: looped_pass, bit3: open_verify,
                        // bit4: write_ring_in_kernel, bit5: write_wo_raw, bit6: is_router_only
    uint32_t wo_quant;
    uint32_t ctrl_down_quant;
    uint32_t ctrl_gain_quant;
    uint32_t ctrl_forget_quant;
    uint32_t grid_y_w13;
    uint32_t grid_y_w2;
    uint32_t row_offset;
    float    route_scale;
    float    cscale;
    float    eps;
    float    src_eps;
    float    wo_outer_denom;
    uint32_t pad[3];
    uint32_t tree_parent[4];
};
static_assert(sizeof(RouterNormParams) == 112);

struct alignas(16) AttnDecodeParams {
    uint32_t R;
    uint32_t H;
    uint32_t Hk;
    uint32_t Dh;
    uint32_t d_rel;
    uint32_t E_rel;
    uint32_t window;
    uint32_t ring_cap;
    uint32_t page_tokens;
    uint32_t conv_rr;
    uint32_t pos0;
    uint32_t flags;     // bit0: is_full_visit, bit1: open_verify, bit2: exact_rows, bit3: has_tree_mask,
                        // bit4: kv_is_ring, bit5: conv_ring_stride_6656
    uint32_t kv_dtype;  // KVDtype
    uint32_t nq_stride;
    uint32_t pkv_stride;
    uint32_t num_splits;
    uint32_t max_vis;
    uint32_t tau_floor;
    float    qk_clip;
    float    rel_clip;
    float    eps;
    float    src_eps;
    float    scale;
    float    cscale;
    float    tau_alpha;
    uint32_t split_keys;
    uint32_t pad[2];
    uint32_t ancestor_mask[16];
    uint32_t pos_lane[16];
    uint32_t tree_parent[4];
};
static_assert(sizeof(AttnDecodeParams) == 256);

struct alignas(16) AttnPrefillParams {
    uint32_t T;
    uint32_t H;
    uint32_t Hk;
    uint32_t Dh;
    uint32_t d_rel;
    uint32_t E_rel;
    uint32_t window;
    uint32_t ring_cap;
    uint32_t page_tokens;
    uint32_t conv_rr;
    uint32_t pos0;
    uint32_t flags;     // bit0: is_full_visit, bit1: int8_qk, bit2: rel_on_the_fly, bit3: kv_is_ring,
                        // bit4: stage_kv
    uint32_t kv_dtype;  // KVDtype
    uint32_t n_kv_stage;
    uint32_t kbase;
    uint32_t lo_vis;
    uint32_t num_kt;
    uint32_t tau_floor;
    float    qk_clip;
    float    rel_clip;
    float    eps;
    float    src_eps;
    float    scale;
    float    cscale;
    float    tau_alpha;
    uint32_t nq_stride;
    uint32_t pkv_stride;
    uint32_t n_red_splits;
};
static_assert(sizeof(AttnPrefillParams) == 112);

struct alignas(16) ConvNextParams {
    ShortConvParams cp;
    AttnResParams   ap;
};
static_assert(sizeof(ConvNextParams) == 128);

static constexpr uint32_t kMaxTreeCompactBatch = 64u;

struct alignas(16) TreeCompactVisitGpu {
    uint64_t kv_cache_k;
    uint64_t kv_cache_v;
    uint64_t kv_scales_k;
    uint64_t kv_scales_v;
    uint64_t kv_hot_bf16;
    uint64_t page_table;
    uint64_t conv_ring_k;
    uint64_t conv_ring_v;
    uint64_t conv_ring_attn;
    uint64_t conv_ring_mlp;
    uint32_t flags;        // bit0: is_full_visit, bit1: has_hot_bf16, bit2: has_kv,
                           // bit3: has_conv_k, bit4: has_conv_v, bit5: has_conv_attn, bit6: has_conv_mlp
    uint32_t conv_rr_kv;
    uint32_t conv_rr_attn;
    uint32_t conv_rr_mlp;
};
static_assert(sizeof(TreeCompactVisitGpu) == 96);

struct alignas(16) TreeCompactParams {
    uint32_t num_visits;
    uint32_t pos0;
    uint32_t ring_cap;
    uint32_t page_tokens;
    uint32_t kv_dtype;
    uint32_t i0;
    uint32_t win_len;
    uint32_t pad0;
    uint32_t win_lanes[16];
    TreeCompactVisitGpu visits[kMaxTreeCompactBatch];
};
static_assert(sizeof(TreeCompactParams) == 96 + 96 * kMaxTreeCompactBatch);

// Shared union table layout locked across Workers 2, 3, and 4 (#41-#44).
struct alignas(16) UnionTableHeader {
    uint32_t u_count;
    uint32_t num_rows;
    uint32_t pad[2];
};
static_assert(sizeof(UnionTableHeader) == 16);

struct alignas(4) UnionEntry {
    uint32_t expert_id;
    uint32_t row_mask;
    uint8_t  slot_for_row[16];
};
static_assert(sizeof(UnionEntry) == 24);

} // namespace attn_abi

struct TreeCompactVisit {
    BufferView kv_cache_k, kv_cache_v;
    BufferView kv_scales_k, kv_scales_v;
    BufferView kv_hot_bf16, page_table;
    BufferView conv_ring_k, conv_ring_v;
    BufferView conv_ring_attn, conv_ring_mlp;
    uint32_t   visit_idx     = 0;
    bool       is_full_visit = false;
};

struct TreeCommitCompactDispatch {
    const TreeCompactVisit* visits        = nullptr; // 48 visits (or >=1 in tests)
    uint32_t                num_visits    = 0;
    uint32_t                pos0          = 0;
    uint32_t                ring_capacity = kSlidingWindow + kRingMargin; // 1040
    uint32_t                page_tokens   = kDefaultGlobalPageTokens;    // 256
    KVDtype                 kv_dtype      = KVDtype::BF16;
    uint32_t                win_lanes[16] = {}; // strictly increasing, win_lanes[0] == 0
    uint32_t                win_len       = 0;  // L in [1..R]
    uint32_t                num_cand_rows = 0;  // R
};

class AttnDispatcher {
public:
    Status init(MetalDevice& device);

    // Phase 10 zero-frozen-edit tree topology & winning-path compaction ABI (R=2..16):
    void set_tree_topology(const int8_t parent[16],
                           const uint32_t pos_lane[16],
                           const uint32_t ancestor_mask[16],
                           uint32_t R);
    void clear_tree_topology();
    void encode_tree_commit_compact(MetalCommandStream& s, const TreeCommitCompactDispatch& p);

    void encode_visit_prep_inproj(MetalCommandStream& s, const VisitPrepInProjDispatch& p);
    void encode_attn_decode_fused(MetalCommandStream& s, const AttnDecodeFusedDispatch& p);
    void encode_attn_prefill_nax(MetalCommandStream& s, const AttnPrefillNaxDispatch& p);
    void encode_wo_postnorm_route(MetalCommandStream& s, const WoPostNormRouteDispatch& p);
    void encode_loop_msg_pre(MetalCommandStream& s, const LoopMsgPreDispatch& p);
    void encode_mix_route_fused(MetalCommandStream& s, const MixRouteFusedDispatch& p);
    void encode_conv_next_mix_fused(MetalCommandStream& s, const ConvNextMixFusedDispatch& p);

    // Exposes pre-allocated dummy/scratch views for testing and diagnostics.
    BufferView dummy_view() const noexcept { return dummy_buf_.view(); }

    // v0.6.0 optimization toggle (default true; allows exact within-process paired ABBA tests vs v0.5.0).
    void set_v060_opt_enabled(bool en) noexcept { v060_opt_ = en; }
    bool v060_opt_enabled() const noexcept { return v060_opt_; }

    // v0.7.0 prefill optimization toggles (default enabled; allows exact within-process paired ABBA vs v0.6.0).
    void set_v070_prefill_opt_enabled(bool en) noexcept { v070_prefill_opt_ = en; }
    bool v070_prefill_opt_enabled() const noexcept { return v070_prefill_opt_; }
    void set_v070_swa_mode(int m) noexcept { v070_swa_mode_ = m; }
    void set_v070_int8_mode(int m) noexcept { v070_int8_mode_ = m; }

private:
    BufferView safe_view(const BufferView& v) const noexcept {
        return v.valid() ? v : dummy_buf_.view();
    }
    BufferView scratch_slice(uint64_t offset, uint64_t size) const noexcept {
        return scratch_buf_.view().slice(offset, size);
    }
    void ensure_scratch(uint64_t need_bytes);
    uint32_t next_ring_slot() noexcept { return (ring_cursor_++) & 63u; }
    uint32_t next_ring_slot(MetalCommandStream& s) {
        if (ring_unbarriered_ >= 64u) {
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            ring_unbarriered_ = 0;
            scratch_aliased_ = false;
        }
        ++ring_unbarriered_;
        return (ring_cursor_++) & 63u;
    }
    uint64_t alloc_ws_base(MetalCommandStream& s, uint64_t need_bytes, uint32_t slot);
    BufferView alloc_split_kv_ring(MetalCommandStream& s, uint64_t need_bytes);
    BufferView ctr_slot_view(uint32_t slot, uint64_t sub_off, uint64_t size) const noexcept {
        return attn_ctr_buf_.view(uint64_t(slot) * 4096ull + sub_off, size);
    }
    BufferView route_logits_slot_view(uint32_t slot) const noexcept {
        return route_logits_buf_.view(uint64_t(slot) * (16ull * 128ull * sizeof(float)),
                                      16ull * 128ull * sizeof(float));
    }

    MetalDevice* device_ = nullptr;
    uint32_t     ring_cursor_ = 0;
    uint32_t     ring_unbarriered_ = 0;
    bool         scratch_aliased_ = false;
    uint32_t     split_kv_cursor_ = 0;
    uint32_t     split_kv_unbarriered_ = 0;
    uint32_t     split_kv_num_slots_ = 0;
    uint64_t     split_kv_slot_bytes_ = 0;
    MetalBuffer  dummy_buf_;
    MetalBuffer  ctr_buf_;
    MetalBuffer  attn_ctr_buf_;     // [64 slots, 4096 B] self-resetting atomic counters
    MetalBuffer  route_logits_buf_; // [64 slots, 16, 128] f32 router logits for ink_route_par
    MetalBuffer  split_kv_buf_;     // Lazy multi-slot ring for 32K-64K split_ml/split_acc (zero scratch_buf_ aliasing!)
    static uint64_t loop_par_need(uint32_t S, uint32_t R);
    static uint64_t loop_nax_need(uint32_t S, uint32_t T);
    bool loop_par_ok(uint32_t S, uint32_t R, const QuantWeightView* down, const QuantWeightView* gain,
                     const QuantWeightView* forget) const;
    bool loop_nax_ok(uint32_t S, uint32_t T, bool exact_rows, const QuantWeightView* down,
                     const QuantWeightView* gain, const QuantWeightView* forget) const;
    void encode_loop_gf_only(MetalCommandStream& s, uint64_t& off, uint32_t slot, uint32_t S, uint32_t Sd, uint32_t R,
                             const BufferView& dest_f32, const BufferView& msgs, const BufferView& h_buf,
                             const QuantWeightView* gain, const QuantWeightView* forget,
                             const BufferView* norm_w, const BufferView* out_x,
                             bool skip_norm_tail = false,
                             BufferView* out_y_view = nullptr,
                             BufferView* out_ss_view = nullptr);
    void encode_loop_blend_par(MetalCommandStream& s, uint64_t& off, uint32_t slot, uint32_t S, uint32_t Sd, uint32_t R,
                               const BufferView& dest_f32, const BufferView& msgs,
                               const QuantWeightView* down, const QuantWeightView* gain,
                               const QuantWeightView* forget, const BufferView* norm_w, const BufferView* out_x);
    void encode_loop_blend_nax(MetalCommandStream& s, uint64_t& off, uint32_t S, uint32_t Sd, uint32_t T,
                               const BufferView& dest_f32, const BufferView& msgs,
                               const QuantWeightView* down, const QuantWeightView* gain,
                               const QuantWeightView* forget, const BufferView* norm_w, const BufferView* out_x,
                               bool pair_already_built = false, const BufferView& pre_pair_buf = BufferView{});
    void encode_loop_blend_nax_direct(MetalCommandStream& s, uint64_t& off, uint32_t S, uint32_t Sd, uint32_t T,
                                      const BufferView& dest_f32, const BufferView& msgs, const BufferView& wd_buf,
                                      const QuantWeightView* down, const QuantWeightView* gain,
                                      const QuantWeightView* forget, const BufferView* norm_w,
                                      const BufferView* out_x,
                                      bool route_after = false,
                                      const attn_abi::RouterNormParams* rp_rt_base = nullptr,
                                      const BufferView& router_w = BufferView{},
                                      const BufferView& router_bias = BufferView{},
                                      const BufferView& out_ids = BufferView{},
                                      const BufferView& out_wts = BufferView{});
    void encode_route_par(MetalCommandStream& s, uint32_t slot, const attn_abi::RouterNormParams& rp, uint32_t rows,
                          const BufferView& mlp_in, const BufferView& router_w, const BufferView& router_bias,
                          const BufferView& ids, const BufferView& wts, const BufferView& union_table,
                          const BufferView& indirect_grid, bool build_union);
    MetalBuffer  scratch_buf_;
    std::vector<MetalBuffer> retired_scratch_;
    std::vector<MetalBuffer> retired_split_kv_;

    // short_conv.metal
    MetalPipeline pso_sconv_static_;
    MetalPipeline pso_sconv_dyn_;
    MetalPipeline pso_sconv_ring_write_;
    MetalPipeline pso_sconv_ring_write_vec_;

    // attnres_blend.metal
    MetalPipeline pso_attnres_mix_;
    MetalPipeline pso_visit_prep_norm_;
    MetalPipeline pso_loop_msg_pre_;
    MetalPipeline pso_loop_msg_pre_vec_;
    MetalPipeline pso_loop_blend_pair_;
    MetalPipeline pso_loop_blend_down_;
    MetalPipeline pso_loop_blend_gate_norm_;
    MetalPipeline pso_loop_blend_gf_nax_;
    MetalPipeline pso_loop_blend_yn_;
    MetalPipeline pso_loop_prep_down_fused_;
    MetalPipeline pso_loop_prep_all_m1_;
    MetalPipeline pso_loop_attnres_pair_;
    MetalPipeline pso_loop_attnres_pair_vec_;
    MetalPipeline pso_loop_down_par_;
    MetalPipeline pso_loop_gf_par_;
    MetalPipeline pso_loop_gf_par_l2_;
    MetalPipeline pso_loop_norm_from_y_ss_;
    MetalPipeline pso_loop_down_nax_;
    MetalPipeline pso_loop_down_nax_bm16_;
    MetalPipeline pso_loop_down_nax_direct_;
    MetalPipeline pso_loop_down_nax_direct_bm16_;
    MetalPipeline pso_loop_gf_y_nax_;
    MetalPipeline pso_loop_gf_y_nax_bm16_;
    MetalPipeline pso_loop_gf_y_nax_v3_;
    MetalPipeline pso_loop_norm_y_;
    MetalPipeline pso_loop_norm_y_vec_;
    MetalPipeline pso_visit_prep_inproj_fused_;
    MetalPipeline pso_visit_prep_inproj_split_fused_;
    MetalPipeline pso_visit_inproj_m1_[4];
    MetalPipeline pso_visit_inproj_split_m1_[4];
    MetalPipeline pso_in_proj_simt_;
    MetalPipeline pso_in_proj_split_simt_;
    MetalPipeline pso_in_proj_m1_[4];
    MetalPipeline pso_in_proj_m4_[4];
    MetalPipeline pso_in_proj_m8_[4];
    MetalPipeline pso_in_proj_split_m1_[4];
    MetalPipeline pso_in_proj_split_m4_[4];
    MetalPipeline pso_in_proj_split_m8_[4];
    MetalPipeline pso_cast_bf16_to_half_guarded_;
    MetalPipeline pso_in_proj_nax_;
    MetalPipeline pso_in_proj_nax_bm16_;
    MetalPipeline pso_in_proj_split_nax_;
    MetalPipeline pso_in_proj_split_nax_half_;
    MetalPipeline pso_in_proj_split_nax_half_bm16_;
    MetalPipeline pso_conv_next_mix_fused_;
    MetalPipeline pso_conv_next_mix_vec_;

    // router_norm.metal
    MetalPipeline pso_wo_postnorm_route_fused_;
    MetalPipeline pso_wo_postnorm_m1_[4];
    MetalPipeline pso_wo_postnorm_m1_gated_;
    MetalPipeline pso_wo_postnorm_m4_[4];
    MetalPipeline pso_wo_postnorm_m8_[4];
    MetalPipeline pso_wo_route_base_m1_[4];
    MetalPipeline pso_wo_route_base_m4_[4];
    MetalPipeline pso_wo_route_base_m8_[4];
    MetalPipeline pso_wo_loop_down_m1_[4];
    MetalPipeline pso_wo_loop_down_m4_[4];
    MetalPipeline pso_wo_loop_down_m8_[4];
    MetalPipeline pso_wo_loop_all_m1_[4];
    MetalPipeline pso_loop_gf_norm_route_;
    MetalPipeline pso_mlp_norm_route_m1_;
    MetalPipeline pso_norm_route_from_y_m1_;
    MetalPipeline pso_norm_route_from_h_m1_;
    MetalPipeline pso_mlp_loop_norm_route_m1_;
    MetalPipeline pso_mlp_attnres_norm_par_;
    MetalPipeline pso_wo_sconv_;
    MetalPipeline pso_wo_cast_half_guarded_;
    MetalPipeline pso_wo_nax_half_bm64_;
    MetalPipeline pso_wo_nax_half_bm16_;
    MetalPipeline pso_mix_route_part_;
    MetalPipeline pso_mix_route_part_vec_;
    MetalPipeline pso_route_f32_;
    MetalPipeline pso_route_union_from_ids_;
    MetalPipeline pso_route_nax_logits_;
    MetalPipeline pso_route_nax_logits_bm16_;
    MetalPipeline pso_route_topk_from_logits_;
    MetalPipeline pso_route_nax_topk_fused_;
    MetalPipeline pso_route_par_;

    // attn_decode.metal
    MetalPipeline pso_decode_prologue_;
    MetalPipeline pso_decode_exact_s1_;
    MetalPipeline pso_decode_exact_comb_;
    MetalPipeline pso_decode_gqa_splitk_;
    MetalPipeline pso_decode_gqa_nax_;
    MetalPipeline pso_decode_r1_fused_;
    MetalPipeline pso_decode_chunked_;
    MetalPipeline pso_decode_chunked_tree_;
    MetalPipeline pso_decode_chunked_4x32_;
    MetalPipeline pso_decode_m1_h24_;
    MetalPipeline pso_decode_m1_4x32_;
    MetalPipeline pso_decode_chunked_quant_;
    MetalPipeline pso_decode_chunked_quant_tree_;
    MetalPipeline pso_decode_m1_quant_;
    MetalPipeline pso_decode_mr2_quant_;
    MetalPipeline pso_decode_mr2g_quant_;
    MetalPipeline pso_decode_mr2_;
    MetalPipeline pso_decode_mr_;
    MetalPipeline pso_decode_mr_tree_;
    MetalPipeline pso_decode_mr8_;
    MetalPipeline pso_decode_mr8_tree_;
    MetalPipeline pso_decode_mr_nax_;
    MetalPipeline pso_decode_mr4_quant_;
    MetalPipeline pso_decode_mr4_quant_tree_;
    MetalPipeline pso_decode_mr8_quant_;
    MetalPipeline pso_decode_mr8_quant_tree_;
    MetalPipeline pso_tree_commit_compact_;

    bool     tree_active_       = false;
    uint32_t tree_R_            = 0;
    uint32_t tree_parent_pk_[4] = {};
    uint32_t tree_pos_lane_[16] = {};
    uint32_t tree_anc_mask_[16] = {};

    // attn_prefill_nax.metal
    MetalPipeline pso_prefill_prologue_;
    MetalPipeline pso_prefill_prologue_v2_;
    MetalPipeline pso_prefill_kv_stage_;
    MetalPipeline pso_prefill_kv_write_;
    MetalPipeline pso_prefill_nax_s6_;
    MetalPipeline pso_prefill_nax_s12_;
    MetalPipeline pso_prefill_nax_s6_direct_;
    MetalPipeline pso_prefill_nax_s12_direct_;
    MetalPipeline pso_prefill_splitk_comb_;
    MetalPipeline pso_prefill_int8_prep_k_;
    MetalPipeline pso_prefill_int8_prep_q_;
    MetalPipeline pso_prefill_int8_nax_;
    MetalPipeline pso_prefill_int8_nax_direct_;
    MetalPipeline pso_prefill_int8_nax_s6_direct_;
    MetalPipeline pso_prefill_prologue_swa_fp16_;
    MetalPipeline pso_prefill_prologue_swa_bf16_;
    MetalPipeline pso_prefill_swa_fp16_s6_;
    MetalPipeline pso_prefill_full_fp16_s6_;
    MetalPipeline pso_prefill_swa_fp16_f32_s6_;
    MetalPipeline pso_prefill_swa_bf16_s6_;
    MetalPipeline pso_prefill_int8_nax_hist_;
    MetalPipeline pso_prefill_int8_nax_local_;
    MetalPipeline pso_prefill_int8_nax_s6_v2_;

    bool v060_opt_ = true;
    bool v070_prefill_opt_ = true;
    int  v070_swa_mode_ = 0;   // 0=bf16+f16o (default: 1.65-1.75x, 1.2e-3 FP32-GT!), 1=fp16, 2=bf16+f32o
    int  v070_int8_mode_ = 0;  // 0=auto (2-stage pos0>=4096 else 1-stage v2), 1=1-stage v2, 2=2-stage
};

} // namespace dynamo
