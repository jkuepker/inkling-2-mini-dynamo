// tests/test_model_forward.cpp — Comprehensive Unit & GPU Verification Suite for Module 4
// (`model-and-dspark`: .dynamo mmap loader, 48-visit graph & taps [5,23,41,48], Suffix Automaton <5us,
// DSpark cut(r) & open_verify/commit_open, softcap-30 + Philox4x32-10 sampler, and real Metal 4 GPU kernels!)

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include "../src/model/dspark_drafter.hpp"
#include "../src/model/inkling_graph.hpp"
#include "../src/model/model_config.hpp"
#include "../src/model/sampler.hpp"
#include "../src/model/weights_mmap.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace dynamo;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #cond << "\n";     \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

// ============================================================================
// Synthetic `.dynamo` v1 Bundle Writer for Zero-Copy MMap Loader Tests
// ============================================================================
struct SynthTensor {
    std::string      name;
    DType            dtype      = DType::BF16;
    QuantKind        quant_kind = QuantKind::None;
    uint8_t          ndim       = 1;
    uint16_t         group_size = 0;
    uint64_t         shape[4]   = {0, 0, 0, 0};
    std::vector<uint8_t> data;
    std::vector<uint8_t> aux;
    float            scalar_scale = 1.0f;
};

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static bool write_synthetic_bundle(const std::string& path,
                                   WeightTier wtier,
                                   DraftWeightTier dtier,
                                   uint32_t flags,
                                   const DynamoModelDims& dims,
                                   bool populate_all_tensors,
                                   const std::string& json_meta = "{\"tier\":\"synthetic\"}") {
    std::vector<SynthTensor> list;
    auto add_t = [&](const std::string& name, DType dt, QuantKind qk, uint64_t bytes,
                     uint64_t aux_bytes = 0, uint64_t r = 16, uint64_t c = 16, float sscale = 1.0f) {
        SynthTensor st{};
        st.name         = name;
        st.dtype        = dt;
        st.quant_kind   = qk;
        st.ndim         = (c > 0) ? 2 : 1;
        st.shape[0]     = r;
        st.shape[1]     = c;
        st.scalar_scale = sscale;
        st.data.resize(bytes, static_cast<uint8_t>((list.size() * 37u + 13u) & 0xFFu));
        if (aux_bytes > 0) {
            st.aux.resize(aux_bytes, 0x5Au);
        }
        list.push_back(std::move(st));
    };

    if (populate_all_tensors) {
        const QuantKind dense_qk = (wtier == WeightTier::P12)     ? QuantKind::P12_Lossless
                                 : (wtier == WeightTier::FP8Attn) ? QuantKind::FP8_PerRow
                                 : (wtier == WeightTier::Turbo)   ? QuantKind::NVFP4_AWQ_GPTQ
                                                                  : QuantKind::None;
        const bool split_attn = (flags & kFlagSplitSensitiveAttn) != 0u;

        const bool is_p12 = (wtier == WeightTier::P12);
        const DType dense_dt = is_p12 ? DType::P12_CODES : DType::BF16;
        const uint64_t dense_k_d = is_p12 ? (3ULL * dims.hidden_size / 2ULL) : dims.hidden_size;
        const uint64_t dense_k_q = is_p12 ? (3ULL * kQDim / 2ULL) : kQDim;

        add_t("embed.weight", DType::BF16, QuantKind::None, 256, 0, dims.vocab_size_real, dims.hidden_size);
        add_t("embed_norm.weight", DType::BF16, QuantKind::None, 128, 0, dims.hidden_size, 0);
        add_t("norm.weight", DType::BF16, QuantKind::None, 128, 0, dims.hidden_size, 0);
        add_t("unembed.weight", dense_dt,
              is_p12 ? QuantKind::P12_Lossless : QuantKind::None,
              256, is_p12 ? 128 : 0, dims.vocab_size_real, dense_k_d);

        if (flags & kFlagHasHeadScreen) {
            add_t("unembed.screen_fp8", DType::FP8_E4M3, QuantKind::FP8_HeadScreen, 256);
            add_t("unembed.screen_scale", DType::F32, QuantKind::None, 128);
            add_t("unembed.screen_err_l2", DType::F32, QuantKind::None, 128);
        }

        for (uint32_t i = 0; i + 1 < dims.num_layers; ++i) {
            add_t("attn_res.attn_queries." + std::to_string(i), DType::F32, QuantKind::None, 128);
        }
        for (uint32_t i = 0; i < dims.num_layers; ++i) {
            add_t("attn_res.mlp_queries." + std::to_string(i), DType::F32, QuantKind::None, 128);
        }
        add_t("attn_res.output_query", DType::F32, QuantKind::None, 128);

        for (uint32_t l = 0; l < dims.num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const bool is_full = (((dims.local_layer_mask >> l) & 1u) == 0u);
            const bool is_core = (l >= dims.core_start && l < dims.core_end);

            if (split_attn) {
                add_t(p + "attn.in_proj_main.weight", DType::FP8_E4M3, dense_qk, 256);
                add_t(p + "attn.in_proj_main.scale", DType::F32, QuantKind::None, 128);
                if (dense_qk == QuantKind::NVFP4_AWQ_GPTQ) {
                    add_t(p + "attn.in_proj_main.amax", DType::F32, QuantKind::None, 128, 0, 4, 0, 2688.0f);
                }
                add_t(p + "attn.wr_du.weight", DType::FP8_E4M3, QuantKind::FP8_PerRow, 128, 128);
                add_t(p + "attn.sink_proj.weight", DType::BF16, QuantKind::None, 128);
                if (is_full) {
                    add_t(p + "attn.kv_taps.weight", DType::BF16, QuantKind::None, 128);
                }
            } else {
                add_t(p + "attn.in_proj.weight", dense_dt, dense_qk, 256,
                      is_p12 ? 128 : 0, is_full ? kInProjGlobalRows : kInProjLocalRows, dense_k_d);
            }
            add_t(p + "attn.wo_ud.weight", dense_dt, dense_qk, 256,
                  is_p12 ? 128 : 0, dims.hidden_size, dense_k_q);
            add_t(p + "attn.q_l2_clip", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.rel_l2_clip", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.rel_proj_t", DType::BF16, QuantKind::None, 128);

            if (is_full) {
                add_t(p + "attn.q_norm", DType::BF16, QuantKind::None, 128);
                add_t(p + "attn.k_norm", DType::BF16, QuantKind::None, 128);
                add_t(p + "attn.v_norm", DType::BF16, QuantKind::None, 128);
                add_t(p + "attn.k_sconv_static", DType::BF16, QuantKind::None, 128);
                add_t(p + "attn.v_sconv_static", DType::BF16, QuantKind::None, 128);
            } else {
                add_t(p + "attn.norm", DType::BF16, QuantKind::None, 128);
                add_t(p + "attn.k_sconv", DType::BF16, QuantKind::None, 128);
                add_t(p + "attn.v_sconv", DType::BF16, QuantKind::None, 128);
            }
            add_t(p + "attn_sconv", DType::BF16, QuantKind::None, 128);
            add_t(p + "mlp_sconv", DType::BF16, QuantKind::None, 128);
            add_t(p + "mlp_norm", DType::BF16, QuantKind::None, 128);

            if (is_core) {
                const uint64_t msg_bytes = 4ULL * dims.hidden_size * sizeof(float);
                add_t(p + "loop_msg_queries", DType::F32, QuantKind::None, msg_bytes, 0, 4, dims.hidden_size);
                static constexpr const char* kCtrl[4] = {"attn", "k", "v", "mlp"};
                for (int c = 0; c < 4; ++c) {
                    const std::string cp = p + "ctrl." + kCtrl[c] + ".";
                    add_t(cp + "down", DType::BF16, QuantKind::None, 128);
                    add_t(cp + "gain", DType::BF16, QuantKind::None, 128);
                    add_t(cp + "forget", DType::BF16, QuantKind::None, 128);
                }
            }

            add_t(p + "mlp.router.weight", DType::BF16, QuantKind::None, 128);
            add_t(p + "mlp.router.bias", DType::F32, QuantKind::None, 128);
            const bool is_nv = ((dims.nvfp4_layer_mask >> l) & 1u) != 0u;
            const QuantKind mqk = is_nv ? QuantKind::NVFP4_G16 : QuantKind::MXFP8_G32;
            add_t(p + "mlp.w13.weight", is_nv ? DType::FP4_E2M1_PACKED : DType::FP8_E4M3, mqk, 256);
            add_t(p + "mlp.w13.scale", is_nv ? DType::FP8_E4M3 : DType::UE8M0, QuantKind::None, 128);
            add_t(p + "mlp.w2.weight", is_nv ? DType::FP4_E2M1_PACKED : DType::FP8_E4M3, mqk, 256);
            add_t(p + "mlp.w2.scale", is_nv ? DType::FP8_E4M3 : DType::UE8M0, QuantKind::None, 128);
            if (is_nv) {
                add_t(p + "mlp.w13.amax", DType::F32, QuantKind::None, 128, 0, 128, 0, 2688.0f);
                add_t(p + "mlp.w2.amax", DType::F32, QuantKind::None, 128, 0, 128, 0, 2688.0f);
            }
        }

        if (flags & kFlagHasDSpark) {
            const QuantKind dqk = (dtier == DraftWeightTier::FP8)           ? QuantKind::FP8_PerRow
                                : (dtier == DraftWeightTier::NVFP4_Sidecar) ? QuantKind::NVFP4_AWQ_GPTQ
                                                                            : QuantKind::None;
            add_t("mtp.fuse_alpha", DType::F32, QuantKind::None, 64, 0, 4, 4);
            add_t("mtp.mask_embed", DType::BF16, QuantKind::None, 128);
            add_t("mtp.norm", DType::BF16, QuantKind::None, 128);
            for (uint32_t i = 0; i < kDsparkNumLayers; ++i) {
                const std::string mp = "mtp.layers." + std::to_string(i) + ".";
                add_t(mp + "input_norm", DType::BF16, QuantKind::None, 128);
                add_t(mp + "post_attn_norm", DType::BF16, QuantKind::None, 128);
                add_t(mp + "dflare_norm", DType::BF16, QuantKind::None, 128);
                add_t(mp + "attn.q_norm", DType::BF16, QuantKind::None, 128);
                add_t(mp + "attn.k_norm", DType::BF16, QuantKind::None, 128);
                add_t(mp + "attn.k_norm_ctx", DType::BF16, QuantKind::None, 128);
                add_t(mp + "attn.qkv.weight", DType::BF16, dqk, 256, (dqk != QuantKind::None) ? 128 : 0);
                add_t(mp + "attn.ctx_kv.weight", DType::BF16, dqk, 256, (dqk != QuantKind::None) ? 128 : 0);
                add_t(mp + "attn.o_proj.weight", DType::BF16, dqk, 256, (dqk != QuantKind::None) ? 128 : 0);
                add_t(mp + "mlp.gate_up.weight", DType::BF16, dqk, 256, (dqk != QuantKind::None) ? 128 : 0);
                add_t(mp + "mlp.down.weight", DType::BF16, dqk, 256, (dqk != QuantKind::None) ? 128 : 0);
            }
            add_t("mtp.markov.dflare_norm", DType::BF16, QuantKind::None, 128);
            add_t("mtp.markov.w1", DType::BF16, QuantKind::None, 256);
            add_t("mtp.markov.rnn_proj.weight", DType::BF16, QuantKind::None, 256);
            add_t("mtp.markov.rnn_proj.bias", DType::BF16, QuantKind::None, 128);
            if (flags & kFlagHasFoldedMarkov) {
                add_t("mtp.markov.fold_w", DType::BF16, QuantKind::None, 256);
                add_t("mtp.markov.fold_b", DType::F32, QuantKind::None, 128);
            }
            if (dtier == DraftWeightTier::NVFP4_Sidecar) {
                add_t("mtp.draft_unembed.weight", DType::FP4_E2M1_PACKED, QuantKind::NVFP4_AWQ_GPTQ, 256);
                add_t("mtp.draft_unembed.scale", DType::FP8_E4M3, QuantKind::None, 128);
                add_t("mtp.draft_unembed.amax", DType::F32, QuantKind::None, 128, 0, 1, 0, 2688.0f);
            }
        }
    }

    // Build descriptor table and packed 128 B-aligned data slab
    std::vector<DynamoTensorDesc> descs(list.size());
    std::vector<uint8_t> data_slab;
    uint64_t cur_off = 0;

    for (size_t i = 0; i < list.size(); ++i) {
        const auto& st = list[i];
        auto& td = descs[i];
        std::memset(&td, 0, sizeof(td));
        std::strncpy(td.name, st.name.c_str(), kDynamoNameMax - 1);
        td.dtype        = static_cast<uint16_t>(st.dtype);
        td.quant_kind   = static_cast<uint16_t>(st.quant_kind);
        td.ndim         = st.ndim;
        td.group_size   = st.group_size;
        for (int j = 0; j < 4; ++j) td.shape[j] = st.shape[j];
        td.scalar_scale = st.scalar_scale;

        cur_off = align_up(cur_off, kDynamoTensorAlign);
        td.data_offset    = cur_off;
        td.byte_length    = st.data.size();
        td.checksum_xxh64 = model_detail::xxh64_hash(st.data.data(), st.data.size(), 0);
        data_slab.resize(static_cast<size_t>(cur_off + st.data.size()), 0);
        if (!st.data.empty()) {
            std::memcpy(data_slab.data() + cur_off, st.data.data(), st.data.size());
        }
        cur_off += st.data.size();

        if (!st.aux.empty()) {
            cur_off = align_up(cur_off, kDynamoTensorAlign);
            td.aux_offset = cur_off;
            td.aux_bytes  = st.aux.size();
            data_slab.resize(static_cast<size_t>(cur_off + st.aux.size()), 0);
            std::memcpy(data_slab.data() + cur_off, st.aux.data(), st.aux.size());
            cur_off += st.aux.size();
        }
    }

    const uint64_t data_bytes_aligned = std::max<uint64_t>(kDynamoPageAlign, align_up(data_slab.size(), kDynamoPageAlign));
    data_slab.resize(static_cast<size_t>(data_bytes_aligned), 0);

    const uint64_t table_off  = kDynamoHeaderBytes;
    const uint64_t table_len  = static_cast<uint64_t>(descs.size()) * sizeof(DynamoTensorDesc);
    const uint64_t json_off   = table_off + table_len;
    const uint64_t json_len   = json_meta.size();
    const uint64_t data_off   = align_up(json_off + json_len, kDynamoPageAlign);

    DynamoHeader hdr{};
    std::memcpy(hdr.magic, kDynamoMagic, sizeof(kDynamoMagic));
    hdr.format_version   = kDynamoFormatVersion;
    hdr.header_size      = kDynamoHeaderBytes;
    hdr.weight_tier      = static_cast<uint8_t>(wtier);
    hdr.draft_tier       = static_cast<uint8_t>(dtier);
    hdr.flags            = flags;
    hdr.num_tensors      = static_cast<uint32_t>(descs.size());
    hdr.tensor_desc_size = sizeof(DynamoTensorDesc);
    hdr.table_offset     = table_off;
    hdr.table_bytes      = table_len;
    hdr.json_meta_offset = json_off;
    hdr.json_meta_bytes  = json_len;
    hdr.data_offset      = data_off;
    hdr.data_bytes       = data_bytes_aligned;
    hdr.total_file_bytes = data_off + data_bytes_aligned;
    hdr.dims             = dims;

    const Hash256 fp = model_detail::blake3_hash(descs.data(), static_cast<size_t>(table_len));
    std::memcpy(hdr.model_fp_blake3, fp.data(), 32);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!descs.empty()) {
        ofs.write(reinterpret_cast<const char*>(descs.data()), static_cast<std::streamsize>(table_len));
    }
    if (!json_meta.empty()) {
        ofs.write(json_meta.data(), static_cast<std::streamsize>(json_len));
    }
    const uint64_t cur_file_pos = json_off + json_len;
    if (data_off > cur_file_pos) {
        std::vector<char> pad(static_cast<size_t>(data_off - cur_file_pos), 0);
        ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }
    ofs.write(reinterpret_cast<const char*>(data_slab.data()), static_cast<std::streamsize>(data_slab.size()));
    return ofs.good();
}

// ============================================================================
// Mock CPU Shims (strictly in anonymous namespace — ZERO global symbol collisions!)
// ============================================================================
struct MockBufferStorage {
    std::vector<uint8_t> owned;
    void*                ptr = nullptr;
};

class MockMetalDevice final : public MetalDevice {
public:
    MockMetalDevice() {
        caps_.name = "Mock-M5-Max";
        caps_.recommended_working_set_bytes = 64ULL << 30;
        caps_.max_buffer_length = 4ULL << 30;
        caps_.supports_metal4 = true;
        caps_.supports_nax = true;
        caps_.supports_bfloat16 = true;
    }

    const DeviceCapabilities& caps() const noexcept override { return caps_; }
    uint64_t current_allocated_bytes() const noexcept override { return allocated_; }
    uint64_t wired_budget_bytes() const noexcept override { return 48ULL << 30; }

    Status load_metallib(const std::string&) override { return Status::Ok(); }
    Status get_pipeline(std::string_view, MetalPipeline* out) override {
        out->impl = std::shared_ptr<MetalPipelineImpl>(reinterpret_cast<MetalPipelineImpl*>(0x1), [](MetalPipelineImpl*){});
        out->max_threads_per_threadgroup = 1024;
        out->thread_execution_width = 32;
        return Status::Ok();
    }

    Status alloc_shared(uint64_t bytes, uint64_t, MetalBuffer* out) override {
        auto st = std::make_shared<MockBufferStorage>();
        st->owned.resize(static_cast<size_t>(std::max<uint64_t>(bytes, 16)), 0);
        st->ptr = st->owned.data();
        out->impl = std::shared_ptr<MetalBufferImpl>(st, reinterpret_cast<MetalBufferImpl*>(st->ptr));
        out->size = bytes;
        out->host_ptr = st->ptr;
        out->gpu_addr = next_gpu_addr_;
        next_gpu_addr_ += ((bytes + 255ULL) & ~255ULL);
        allocated_ += bytes;
        return Status::Ok();
    }

    Status alloc_unwired_shared(uint64_t bytes, MetalBuffer* out) override {
        return alloc_shared(bytes, kDynamoPageAlign, out);
    }
    Status alloc_private(uint64_t bytes, uint64_t align, MetalBuffer* out) override {
        return alloc_shared(bytes, align, out);
    }
    Status wrap_mmap_readonly(void* page_aligned_ptr, uint64_t bytes, MetalBuffer* out) override {
        ++wrap_mmap_calls;
        auto st = std::make_shared<MockBufferStorage>();
        st->ptr = page_aligned_ptr;
        out->impl = std::shared_ptr<MetalBufferImpl>(st, reinterpret_cast<MetalBufferImpl*>(page_aligned_ptr));
        out->size = bytes;
        out->host_ptr = page_aligned_ptr;
        out->gpu_addr = next_gpu_addr_;
        next_gpu_addr_ += ((bytes + 16383ULL) & ~16383ULL);
        return Status::Ok();
    }
    Status warmup_wire_buffer(const BufferView&) override { ++warmup_calls; return Status::Ok(); }
    Status add_to_residency_shard(uint32_t shard_idx, const MetalBuffer&) override {
        if (shard_idx >= kMaxResidencyShards) return Status::Err(ErrorCode::InvalidArgument, "shard >= 24");
        ++residency_adds;
        return Status::Ok();
    }
    Status commit_residency_shards() override { ++residency_commits; return Status::Ok(); }

    uint32_t wrap_mmap_calls   = 0;
    uint32_t warmup_calls      = 0;
    uint32_t residency_adds    = 0;
    uint32_t residency_commits = 0;

private:
    DeviceCapabilities caps_{};
    uint64_t allocated_     = 0;
    uint64_t next_gpu_addr_ = 0x10000000ULL;
};

class MockCommandStream final : public MetalCommandStream {
public:
    Status begin_frame() override { dispatches_ = 0; ++frames; return Status::Ok(); }
    void wait_io_event_on_gpu(uint64_t) override {}
    void signal_io_event_from_cpu(uint64_t) override {}
    void set_arg_address(uint32_t, uint64_t) override {}
    void dispatch_threadgroups(const MetalPipeline&, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t,
                               const BufferView*, uint32_t, const void*, uint32_t, uint32_t) override {
        ++dispatches_;
        ++total_dispatches;
    }
    void dispatch_threadgroups_indirect(const MetalPipeline&, uint64_t,
                                        uint32_t, uint32_t, uint32_t,
                                        const BufferView*, uint32_t, const void*, uint32_t, uint32_t) override {
        ++dispatches_;
        ++total_dispatches;
    }
    void stage_barrier(StageBarrier) override { ++barriers; }
    void copy_buffer(const BufferView& src, const BufferView& dst, uint64_t bytes) override {
        ++copies;
        if (src.host_ptr && dst.host_ptr && bytes > 0 && bytes <= src.size && bytes <= dst.size) {
            std::memcpy(dst.host_ptr, src.host_ptr, static_cast<size_t>(bytes));
        }
    }
    void fill_buffer(const BufferView& dst, uint64_t bytes, uint8_t value) override {
        if (dst.host_ptr && bytes > 0 && bytes <= dst.size) {
            std::memset(dst.host_ptr, value, static_cast<size_t>(bytes));
        }
    }
    Status commit(uint64_t* out_val) override {
        ++ev_;
        if (out_val) *out_val = ev_;
        return Status::Ok();
    }
    Status wait_event(uint64_t) override { return Status::Ok(); }
    uint64_t completed_event_value() const noexcept override { return ev_; }
    double last_gpu_duration_us() const noexcept override { return 100.0; }
    uint32_t dispatches_in_current_frame() const noexcept override { return dispatches_; }

    uint64_t frames           = 0;
    uint64_t total_dispatches = 0;
    uint64_t barriers         = 0;
    uint64_t copies           = 0;

private:
    uint64_t ev_         = 0;
    uint32_t dispatches_ = 0;
};

class MockArena final : public MemoryArena {
public:
    MockArena(MockMetalDevice& dev, uint64_t cap) : dev_(dev), cap_(cap) {
        (void)dev_.alloc_shared(cap, kDynamoTensorAlign, &slab_);
    }
    Status alloc(uint64_t bytes, uint64_t alignment, BufferView* out) override {
        uint64_t a = std::max<uint64_t>(alignment, 16);
        uint64_t off = (used_ + a - 1ULL) & ~(a - 1ULL);
        if (off + bytes > cap_) return Status::Err(ErrorCode::OutOfMemory, "MockArena OOM");
        *out = slab_.view(off, bytes);
        used_ = off + bytes;
        return Status::Ok();
    }
    void reset() noexcept override { used_ = 0; }
    uint64_t used_bytes() const noexcept override { return used_; }
    uint64_t capacity_bytes() const noexcept override { return cap_; }

private:
    MockMetalDevice& dev_;
    MetalBuffer      slab_;
    uint64_t         cap_  = 0;
    uint64_t         used_ = 0;
};

class MockKVCacheManager final : public KVCacheManager {
public:
    explicit MockKVCacheManager(MockMetalDevice& dev) : dev_(dev) {
        slots_.resize(16);
        for (uint32_t i = 0; i < 16; ++i) {
            slots_[i].seq_id = i;
            // Small dummy views so slice checks succeed
            (void)dev_.alloc_shared(16 * 1024, 128, &dummy_buf_);
            slots_[i].full_page_table_gpu = dummy_buf_.view();
            slots_[i].full_hot_bf16       = dummy_buf_.view();
            slots_[i].swa_kv_rings        = dummy_buf_.view();
            slots_[i].conv_rings          = dummy_buf_.view();
            slots_[i].dspark_kv_rings     = dummy_buf_.view();
            slots_[i].dspark_f_rnn_ring   = dummy_buf_.view();
        }
    }

    Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) override {
        slots_[seq_id].seq_len = 0;
        *out_slot = &slots_[seq_id];
        return Status::Ok();
    }
    void release_slot(uint32_t) override {}
    Status lookup_and_restore(SequenceKVState&, MetalCommandStream&,
                              const int32_t*, uint32_t, PrefixMatch* out_match) override {
        if (out_match) *out_match = PrefixMatch{};
        return Status::Ok();
    }
    Status ensure_capacity(SequenceKVState&, uint32_t) override { return Status::Ok(); }
    Status capture_prompt_snapshot(SequenceKVState&, MetalCommandStream&,
                                   const int32_t*, uint32_t) override { return Status::Ok(); }

    Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) override {
        ++open_verify_calls;
        open_pending_rows_ = candidate_rows;
        committed_before_open_ = slot.seq_len;
        // CRITICAL: open_verify MUST NOT mutate slot.seq_len!
        return Status::Ok();
    }
    void commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept override {
        ++commit_open_calls;
        last_committed_rows = accepted_plus_bonus;
        slot.seq_len = committed_before_open_ + accepted_plus_bonus;
        open_pending_rows_ = 0;
    }
    void truncate(SequenceKVState& slot, uint32_t new_len) noexcept override {
        slot.seq_len = new_len;
    }

    uint32_t pages_used() const noexcept override { return 4; }
    uint32_t pages_total() const noexcept override { return 64; }
    uint64_t ssd_hits_total() const noexcept override { return 0; }
    uint64_t ssd_read_bytes_total() const noexcept override { return 0; }
    double   ssd_read_seconds_total() const noexcept override { return 0.0; }

    uint32_t open_verify_calls   = 0;
    uint32_t commit_open_calls   = 0;
    uint32_t last_committed_rows = 0;

private:
    MockMetalDevice&             dev_;
    MetalBuffer                  dummy_buf_;
    std::vector<SequenceKVState> slots_;
    uint32_t                     open_pending_rows_     = 0;
    uint32_t                     committed_before_open_ = 0;
};

class RecordingKernelRegistry final : public KernelRegistry {
public:
    Status init(MetalDevice&) override { return Status::Ok(); }

    void encode_in_proj(MetalCommandStream&, const InProjDispatch&) override { ++in_proj_calls; }
    void encode_wo_proj(MetalCommandStream&, const WoProjDispatch&) override { ++wo_proj_calls; }
    void encode_moe(MetalCommandStream&, const MoeExpertDispatch&) override { ++moe_calls; }
    void encode_moe_fused_tail(MetalCommandStream&, const MoeFusedTailDispatch& p) override {
        ++moe_fused_tail_calls;
        if (p.indirect_grid_gpu_addr != 0) ++indirect_moe_calls;
    }
    void encode_head_screen_greedy(MetalCommandStream&, const HeadScreenDispatch& p) override {
        ++head_screen_calls;
        last_hs_hidden_bytes  = p.hidden.size;
        last_hs_out_id_bytes  = p.out_token_id.size;
        last_hs_out_max_bytes = p.out_max_logit.size;
        if (p.out_token_id.host_ptr) {
            const uint32_t r_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(p.out_token_id.size / sizeof(int32_t)));
            auto* dst = static_cast<int32_t*>(p.out_token_id.host_ptr);
            if (r_rows > 1u && last_step_was_open_verify) {
                const uint32_t accept = std::min<uint32_t>(mock_verify_accept, r_rows - 1u);
                for (uint32_t i = 0; i < r_rows; ++i) {
                    dst[i] = (i < accept) ? static_cast<int32_t>(500u + i) : next_bonus_token;
                }
            } else {
                for (uint32_t i = 0; i < r_rows; ++i) dst[i] = next_greedy_token;
            }
        }
    }
    void encode_lm_head_full(MetalCommandStream&, const LmHeadFullDispatch& p) override {
        ++lm_head_calls;
        if (p.num_rows > max_lm_head_rows) max_lm_head_rows = p.num_rows;
    }

    void encode_visit_prep_inproj(MetalCommandStream&, const VisitPrepInProjDispatch& p) override {
        ++visit_prep_calls;
        if (p.export_tap) {
            recorded_taps.push_back(p.visit_idx);
        }
    }
    void encode_attn_decode_fused(MetalCommandStream&, const AttnDecodeFusedDispatch& p) override {
        ++attn_decode_calls;
        last_step_was_open_verify = p.open_verify;
        if (p.open_verify) ++open_verify_attn_calls;
    }
    void encode_attn_prefill_nax(MetalCommandStream&, const AttnPrefillNaxDispatch&) override {
        ++attn_prefill_calls;
    }
    void encode_wo_postnorm_route(MetalCommandStream&, const WoPostNormRouteDispatch&) override {
        ++wo_route_calls;
    }
    void encode_loop_msg_pre(MetalCommandStream&, const LoopMsgPreDispatch&) override {
        ++loop_msg_pre_calls;
    }
    void encode_mix_route_fused(MetalCommandStream&, const MixRouteFusedDispatch&) override {
        ++mix_route_calls;
    }
    void encode_conv_next_mix_fused(MetalCommandStream&, const ConvNextMixFusedDispatch& p) override {
        ++conv_next_calls;
        if (p.is_final_visit && p.export_tap) {
            recorded_taps.push_back(kNumVisits);
        }
    }

    void encode_dspark_ingest(MetalCommandStream&, const DSparkIngestDispatch& p) override {
        ++dspark_ingest_calls;
        last_dspark_ingest_rows = p.num_commit;
    }
    void encode_dspark_draft(MetalCommandStream&, const DSparkBlockAndMarkovDispatch& p) override {
        ++dspark_draft_calls;
        if (p.out_draft_k.host_ptr && p.out_draft_ids.host_ptr) {
            uint32_t k = std::min<uint32_t>(mock_draft_k, p.max_k);
            std::memcpy(p.out_draft_k.host_ptr, &k, sizeof(k));
            auto* ids = static_cast<int32_t*>(p.out_draft_ids.host_ptr);
            auto* pr  = static_cast<float*>(p.out_draft_probs.host_ptr);
            for (uint32_t i = 0; i < k; ++i) {
                ids[i] = 500 + static_cast<int32_t>(i);
                if (pr) pr[i] = 0.90f;
            }
        }
    }
    void encode_sample_or_verify(MetalCommandStream&, const SamplerDispatch& p) override {
        ++sample_calls;
        last_softcap = p.softcap;
        last_bias_count = p.bias_count;
        if (!p.out_feedback_slot.host_ptr) return;
        TokenFeedbackSlot slot{};
        slot.flags = 2u; // ready
        if (p.is_verify_step && p.num_rows > 1u && p.draft_ids.host_ptr) {
            const auto* dids = static_cast<const int32_t*>(p.draft_ids.host_ptr);
            const uint32_t accept = std::min<uint32_t>(mock_verify_accept, p.num_rows - 1u);
            for (uint32_t i = 0; i < accept; ++i) slot.token_ids[i] = dids[i];
            slot.token_ids[accept] = next_bonus_token;
            slot.num_emitted = accept + 1u;
        } else {
            slot.token_ids[0] = next_greedy_token;
            slot.num_emitted  = 1u;
        }
        std::memcpy(p.out_feedback_slot.host_ptr, &slot, sizeof(slot));
    }
    void encode_prompt_logprobs(MetalCommandStream&, const PromptLogprobsTopKDispatch& p) override {
        ++prompt_logprobs_calls;
        const uint32_t K = p.top_k;
        const uint32_t stride = K + 1u;
        const auto* pids = static_cast<const int32_t*>(p.prompt_ids.host_ptr);
        auto* oids = static_cast<int32_t*>(p.out_topk_ids.host_ptr);
        auto* olps = static_cast<float*>(p.out_topk_logprobs.host_ptr);
        auto* orks = static_cast<int32_t*>(p.out_topk_ranks.host_ptr);
        for (uint32_t t = 0; t < p.num_tokens; ++t) {
            for (uint32_t j = 0; j < K; ++j) {
                oids[t * stride + j] = static_cast<int32_t>(100 + j);
                olps[t * stride + j] = -0.5f - 0.1f * static_cast<float>(j);
                orks[t * stride + j] = static_cast<int32_t>(j + 1u);
            }
            oids[t * stride + K] = pids[t];
            olps[t * stride + K] = -4.25f;
            orks[t * stride + K] = static_cast<int32_t>(K + 5u);
        }
    }

    uint32_t in_proj_calls          = 0;
    uint32_t wo_proj_calls          = 0;
    uint32_t moe_calls              = 0;
    uint32_t moe_fused_tail_calls   = 0;
    uint32_t indirect_moe_calls     = 0;
    uint32_t head_screen_calls      = 0;
    uint64_t last_hs_hidden_bytes   = 0;
    uint64_t last_hs_out_id_bytes   = 0;
    uint64_t last_hs_out_max_bytes  = 0;
    uint32_t lm_head_calls          = 0;
    uint32_t last_bias_count        = 0;
    uint32_t max_lm_head_rows       = 0;
    uint32_t visit_prep_calls       = 0;
    uint32_t attn_decode_calls      = 0;
    uint32_t open_verify_attn_calls = 0;
    uint32_t attn_prefill_calls     = 0;
    uint32_t wo_route_calls         = 0;
    uint32_t loop_msg_pre_calls     = 0;
    uint32_t mix_route_calls        = 0;
    uint32_t conv_next_calls        = 0;
    uint32_t dspark_ingest_calls    = 0;
    uint32_t last_dspark_ingest_rows= 0;
    uint32_t dspark_draft_calls     = 0;
    uint32_t sample_calls           = 0;
    uint32_t prompt_logprobs_calls  = 0;
    float    last_softcap           = 0.0f;
    int32_t  next_greedy_token      = 101;
    int32_t  next_bonus_token       = 202;
    uint32_t mock_draft_k           = 3;
    uint32_t mock_verify_accept     = 2;
    bool     last_step_was_open_verify = false;
    std::vector<uint32_t> recorded_taps;
};

// ============================================================================
// Test 1: BLAKE3 / XXH64 + Synthetic `.dynamo` Bundle Loading (All 4 Tiers + 3 DSpark Tiers)
// ============================================================================
int test_dynamo_bundle_loader(const std::string& tmp_dir) {
    // 1a. Verify BLAKE3 official RFC test vector for empty input ""
    const Hash256 b3_empty = model_detail::blake3_hash("", 0);
    const std::string b3_empty_hex = hex_encode(b3_empty.data(), 32);
    CHECK(b3_empty_hex == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");

    // Verify multi-chunk BLAKE3 determinism (> 1024 bytes)
    std::vector<uint8_t> big(4096);
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>(i % 251);
    const Hash256 b3_big1 = model_detail::blake3_hash(big.data(), big.size());
    const Hash256 b3_big2 = model_detail::blake3_hash(big.data(), big.size());
    CHECK(b3_big1 == b3_big2);
    big[2048] ^= 1;
    CHECK(model_detail::blake3_hash(big.data(), big.size()) != b3_big1);

    // 1b. Test all 4 target WeightTiers x 3 DraftWeightTiers with zero-copy mmap + residency wiring
    const DynamoModelDims dims = ModelConfig::default_inkling2_dims();
    struct TierCase {
        const char*     tag;
        WeightTier      wt;
        DraftWeightTier dt;
        uint32_t        flags;
        DynamoModelDims custom_dims;
    };

    DynamoModelDims turbo_dims = dims;
    turbo_dims.nvfp4_layer_mask = (1u << 24) - 1u;
    turbo_dims.mxfp8_layer_mask = 0u;

    const std::vector<TierCase> cases = {
        {"native_bf16", WeightTier::Native, DraftWeightTier::BF16,
         kFlagDeinterleavedW13 | kFlagTransposedRelProj | kFlagHasHeadScreen | kFlagHasDSpark | kFlagHasFoldedMarkov,
         dims},
        {"p12_fp8", WeightTier::P12, DraftWeightTier::FP8,
         kFlagDeinterleavedW13 | kFlagHasHeadScreen | kFlagHasDSpark | kFlagHasFoldedMarkov,
         dims},
        {"fp8attn_nvfp4sidecar", WeightTier::FP8Attn, DraftWeightTier::NVFP4_Sidecar,
         kFlagSplitSensitiveAttn | kFlagHasDSpark | kFlagHasFoldedMarkov,
         dims},
        {"turbo_coda_nvfp4", WeightTier::Turbo, DraftWeightTier::NVFP4_Sidecar,
         kFlagSplitSensitiveAttn | kFlagCodaNvfp4 | kFlagAwqFoldedIntoNorm | kFlagHasDSpark | kFlagHasFoldedMarkov,
         turbo_dims},
    };

    for (const auto& tc : cases) {
        const std::string p = tmp_dir + "/synth_" + tc.tag + ".dynamo";
        CHECK(write_synthetic_bundle(p, tc.wt, tc.dt, tc.flags, tc.custom_dims, true));

        MockMetalDevice dev;
        WeightLoadOptions opts{};
        opts.require_exact_inkling2_dims = true;
        opts.verify_xxh64_checksums      = true;
        opts.require_nonzero_blake3      = true;
        opts.wire_weights_on_start       = true;
        opts.require_complete_graph      = true;

        std::unique_ptr<DynamoWeights> w;
        Status st = DynamoWeights::load(p, &dev, opts, &w);
        if (!st.ok()) {
            std::cerr << "Failed tier " << tc.tag << ": " << st.message << "\n";
        }
        CHECK(st.ok());
        CHECK(w->config().weight_tier == tc.wt);
        CHECK(w->config().draft_tier == tc.dt);
        CHECK(w->config().num_visits == 48u);
        CHECK(w->config().num_full_visits == 8u);
        CHECK(w->config().num_local_visits == 40u);
        CHECK(w->dspark().loaded);
        CHECK(w->globals().all_loop_msg_queries.size == 12ULL * 4ULL * kHiddenSize * sizeof(float));
        CHECK(w->residency_shard_count() >= 1u && w->residency_shard_count() <= 20u);
        CHECK(dev.wrap_mmap_calls == w->residency_shard_count());
        CHECK(dev.residency_adds == w->residency_shard_count());
        CHECK(dev.residency_commits == 1u);
        CHECK(dev.warmup_calls == w->residency_shard_count());
        CHECK(w->json_metadata() == "{\"tier\":\"synthetic\"}");

        // Verify P12_CODES storage dim 3*K/2 cleanly restores logical K (2304 / 3072)!
        if (tc.wt == WeightTier::P12) {
            CHECK(w->globals().unembed.cols == kHiddenSize);
            CHECK(w->layers()[0].in_proj.cols == kHiddenSize);
            CHECK(w->layers()[0].wo_ud.cols == kQDim);
        }
        // Verify NVFP4_Sidecar bound mtp.draft_unembed distinct from target unembed
        if (tc.dt == DraftWeightTier::NVFP4_Sidecar) {
            CHECK(w->dspark().draft_unembed.quant_kind == QuantKind::NVFP4_AWQ_GPTQ);
        }
        std::filesystem::remove(p);
    }

    // 1c. Reject broken DSpark local_mask (must reject oMLX's L1 windowing bug!)
    {
        DynamoModelDims bad_dims = dims;
        bad_dims.dspark_local_mask = (1u << 0) | (1u << 1) | (1u << 2); // BUG: windows L1!
        const std::string p = tmp_dir + "/bad_l1_window.dynamo";
        CHECK(write_synthetic_bundle(p, WeightTier::Native, DraftWeightTier::BF16, kFlagHasDSpark, bad_dims, false));
        std::unique_ptr<DynamoWeights> w;
        WeightLoadOptions opts{};
        opts.require_exact_inkling2_dims = true;
        opts.require_complete_graph = false;
        Status st = DynamoWeights::load(p, nullptr, opts, &w);
        CHECK(!st.ok());
        std::filesystem::remove(p);
    }

    std::cout << "[PASS] test_dynamo_bundle_loader (4 target tiers x 3 DSpark tiers, BLAKE3, XXH64, L1 guard)\n";
    return 0;
}

// ============================================================================
// Test 2: Exact 48-Visit Schedule, DSpark Tap Indexing [5,23,41,48], & 5 Forward Modes
// ============================================================================
int test_48_visit_graph_and_open_verify(const std::string& tmp_dir) {
    const std::string p = tmp_dir + "/graph_test.dynamo";
    const DynamoModelDims dims = ModelConfig::default_inkling2_dims();
    CHECK(write_synthetic_bundle(
        p, WeightTier::P12, DraftWeightTier::BF16,
        kFlagDeinterleavedW13 | kFlagTransposedRelProj | kFlagHasHeadScreen | kFlagHasDSpark | kFlagHasFoldedMarkov,
        dims, true));

    MockMetalDevice dev;
    std::unique_ptr<DynamoWeights> weights;
    WeightLoadOptions opts{};
    CHECK(DynamoWeights::load(p, &dev, opts, &weights).ok());

    // 2a. Exhaustive verification of the 48-visit schedule against model-spec-and-roofline.md §2
    const auto& visits = weights->config().visits;
    CHECK(visits.size() == 48u);
    const std::array<uint32_t, 8> expected_full = {5, 11, 17, 23, 29, 35, 41, 47};
    uint32_t full_i = 0;
    for (uint32_t v = 0; v < 48u; ++v) {
        CHECK(visits[v].visit_idx == v);
        CHECK(visits[v].layer_idx == visit_layer(v));
        CHECK(visits[v].pass_idx == visit_pass(v));
        CHECK(visits[v].is_full == is_full_visit(v));
        if (visits[v].is_full) {
            CHECK(visits[v].visit_idx == expected_full[full_i]);
            CHECK(visits[v].full_visit_idx == full_i);
            ++full_i;
        }
    }
    CHECK(full_i == 8u);

    // Exact AttnRes num_blocks_entering (L0=0, L1..6=1, L7..12=2, L13..17=3, restart v18=1, v30=1, v42=3, v43..47=4)
    CHECK(visits[0].num_blocks_entering == 0u);
    CHECK(visits[1].num_blocks_entering == 1u);
    CHECK(visits[5].num_blocks_entering == 1u);
    CHECK(visits[6].num_blocks_entering == 1u && visits[6].is_prelude_save);
    CHECK(visits[7].num_blocks_entering == 2u);
    CHECK(visits[12].num_blocks_entering == 2u);
    CHECK(visits[13].num_blocks_entering == 3u);
    CHECK(visits[17].num_blocks_entering == 3u);
    CHECK(visits[18].num_blocks_entering == 1u && visits[18].is_loop_restart); // Prelude restart!
    CHECK(visits[23].num_blocks_entering == 2u);
    CHECK(visits[30].num_blocks_entering == 1u && visits[30].is_loop_restart); // Prelude restart!
    CHECK(visits[41].num_blocks_entering == 3u);
    CHECK(visits[42].num_blocks_entering == 3u);
    CHECK(visits[43].num_blocks_entering == 4u);
    CHECK(visits[47].num_blocks_entering == 4u);

    // Exact DSpark tap slots: v05->0, v23->1, v41->2, all others -1 (v48 is post-final-norm)
    CHECK(visits[5].dspark_tap_slot == 0);
    CHECK(visits[23].dspark_tap_slot == 1);
    CHECK(visits[41].dspark_tap_slot == 2);
    for (uint32_t v = 0; v < 48u; ++v) {
        if (v != 5 && v != 23 && v != 41) CHECK(visits[v].dspark_tap_slot == -1);
    }

    // 2b. Exercise all 5 forward modes on InklingGraph
    EngineConfig ecfg{};
    ecfg.prefill_chunk = 32;
    ecfg.busy_chunk    = 32;
    ecfg.max_num_seqs  = 4;
    ecfg.enable_macro_fused = true;
    ecfg.spec.mode = SpecMode::Cascade;
    ecfg.spec.enable_head_screen = true;
    ecfg.spec.use_open_verify = true;

    MockCommandStream stream;
    MockArena arena(dev, 128ULL * 1024ULL * 1024ULL);
    MockKVCacheManager kv_mgr(dev);
    RecordingKernelRegistry reg;

    InklingGraph graph(ecfg, *weights, dev, stream, reg, kv_mgr, arena);
    CHECK(graph.init().ok());

    SequenceKVState* slot = nullptr;
    CHECK(kv_mgr.acquire_slot(0, &slot).ok());

    // (a) Chunked prefill (80 tokens -> chunks of 32 + 32 + 16 = 3 forward passes)
    {
        std::vector<int32_t> prompt(80, 10);
        SamplingParams sp{};
        sp.temperature = 0.0f;
        int32_t first_tok = 0;
        bool eos = false;
        ForwardTraceStats tr{};
        CHECK(graph.run_chunked_prefill(*slot, prompt.data(), 80, 0, sp, BufferView{}, 0, &first_tok, &eos, &tr).ok());
        CHECK(tr.visits_executed == 3u * 48u);
        CHECK(tr.full_visits_executed == 3u * 8u);
        CHECK(tr.local_visits_executed == 3u * 40u);
        CHECK(tr.prelude_saves == 3u);
        CHECK(tr.loop_restarts == 6u);
        CHECK(tr.prefill_nax_visits == 2u * 48u); // Chunks 0 & 1 have T=32>16 -> NAX prefill!
        CHECK(tr.head_screen_calls == 1u);        // Greedy final token used exact FP8 HeadScreen!
        CHECK(reg.last_hs_hidden_bytes == static_cast<uint64_t>(weights->config().dims.hidden_size) * 2ULL);
        CHECK(reg.last_hs_out_id_bytes == sizeof(int32_t));
        CHECK(reg.last_hs_out_max_bytes == sizeof(float));
        CHECK(tr.dspark_taps_exported == 3u * 4u);
        const std::array<uint32_t, 4> expected_taps = {5u, 23u, 41u, 48u};
        CHECK(tr.tap_visit_ids == expected_taps);
        CHECK(slot->seq_len == 80u);
        CHECK(first_tok == reg.next_greedy_token);
    }

    // (b) 1-row macro-fused decode (greedy -> HeadScreen; sampled T=1.0 -> full head + softcap=30!)
    {
        SamplingParams sp_greedy{};
        sp_greedy.temperature = 0.0f;
        int32_t tok = 0;
        bool eos = false;
        ForwardTraceStats tr{};
        reg.recorded_taps.clear();
        CHECK(graph.run_decode_step(*slot, 101, 80, sp_greedy, BufferView{}, 1, &tok, &eos, &tr).ok());
        CHECK(tr.visits_executed == 48u);
        CHECK(tr.macro_fused_visits == 48u);
        CHECK(tr.head_screen_calls == 1u);
        CHECK(reg.last_hs_hidden_bytes == static_cast<uint64_t>(weights->config().dims.hidden_size) * 2ULL);
        CHECK(reg.last_hs_out_id_bytes == sizeof(int32_t));
        CHECK(reg.last_hs_out_max_bytes == sizeof(float));
        CHECK(tr.full_lm_head_calls == 0u);
        const std::array<uint32_t, 4> expected_taps = {5u, 23u, 41u, 48u};
        CHECK(tr.tap_visit_ids == expected_taps);
        CHECK(reg.recorded_taps == std::vector<uint32_t>({5u, 23u, 41u, 48u}));
        CHECK(slot->seq_len == 81u);

        // T > 0 MUST bypass HeadScreen and pass mandatory softcap = 30.0f to sampler!
        SamplingParams sp_sampled{};
        sp_sampled.temperature = 0.8f;
        ForwardTraceStats tr_s{};
        CHECK(graph.run_decode_step(*slot, tok, 81, sp_sampled, BufferView{}, 2, &tok, &eos, &tr_s).ok());
        CHECK(tr_s.head_screen_calls == 0u);
        CHECK(tr_s.full_lm_head_calls == 1u);
        CHECK(std::abs(reg.last_softcap - 30.0f) < 1e-6f);
        CHECK(slot->seq_len == 82u);
    }

    // (c) K+1 Speculative Verify with `open_verify` / `commit_open` zero-rollback cursor
    {
        // Case 1: 0 accepted drafts (rollback cost = 0 copies, seq_len advances by 1 for bonus!)
        const uint32_t pos_before = slot->seq_len;
        const int32_t drafts[3] = {500, 501, 502};
        reg.mock_verify_accept = 0;
        SamplingParams sp{};
        sp.temperature = 0.0f;
        SpecStepOutcome out0{};
        CHECK(graph.run_spec_verify_step(*slot, 101, pos_before, drafts, nullptr, 3, sp, BufferView{}, 3, &out0).ok());
        CHECK(kv_mgr.open_verify_calls == 1u);
        CHECK(kv_mgr.commit_open_calls == 1u);
        CHECK(kv_mgr.last_committed_rows == 1u);
        CHECK(slot->seq_len == pos_before + 1u);
        CHECK(out0.draft_proposed == 3u && out0.draft_accepted == 0u && out0.emitted_tokens.size() == 1u);
        CHECK(reg.last_dspark_ingest_rows == 1u);

        // Case 2: 3 accepted drafts + 1 bonus = 4 committed rows!
        const uint32_t pos_before2 = slot->seq_len;
        reg.mock_verify_accept = 3;
        SpecStepOutcome out3{};
        CHECK(graph.run_spec_verify_step(*slot, 202, pos_before2, drafts, nullptr, 3, sp, BufferView{}, 4, &out3).ok());
        CHECK(kv_mgr.open_verify_calls == 2u);
        CHECK(kv_mgr.commit_open_calls == 2u);
        CHECK(kv_mgr.last_committed_rows == 4u);
        CHECK(slot->seq_len == pos_before2 + 4u);
        CHECK(out3.draft_proposed == 3u && out3.draft_accepted == 3u && out3.emitted_tokens.size() == 4u);
        CHECK(reg.last_dspark_ingest_rows == 4u);
        CHECK(reg.last_hs_out_id_bytes == 4u * sizeof(int32_t));
    }

    // (d) Continuous batched decode (B = 4 sequences -> 1-pass Multi-Row HeadScreen!)
    {
        SequenceKVState* bslots[4] = {};
        for (uint32_t i = 0; i < 4; ++i) CHECK(kv_mgr.acquire_slot(i, &bslots[i]).ok());
        int32_t in_toks[4] = {10, 20, 30, 40};
        uint32_t positions[4] = {5, 12, 33, 64};
        SamplingParams sp{};
        const SamplingParams* sps[4] = {&sp, &sp, &sp, &sp};
        uint32_t gen_cnts[4] = {1, 2, 3, 4};
        int32_t out_toks[4] = {};
        bool out_eos[4] = {};
        ForwardTraceStats tr_b{};
        CHECK(graph.run_batched_decode_step(bslots, in_toks, positions, sps, gen_cnts, 4,
                                            out_toks, out_eos, &tr_b).ok());
        CHECK(tr_b.visits_executed == 48u);
        CHECK(tr_b.loop_restarts == 2u);
        CHECK(tr_b.head_screen_calls == 1u);
        CHECK(tr_b.full_lm_head_calls == 0u);
        CHECK(reg.last_hs_out_id_bytes == 4u * sizeof(int32_t));
        for (uint32_t i = 0; i < 4; ++i) {
            CHECK(bslots[i]->seq_len == positions[i] + 1u);
            CHECK(out_toks[i] == reg.next_greedy_token);
        }
    }

    // (e) Teacher-forced prompt_logprobs (rows[0] empty/null; rows[1..N-1] top-K + actual token)
    {
        std::vector<int32_t> ptoks = {7, 8, 9, 10, 11};
        PromptLogprobsResult res{};
        CHECK(graph.eval_prompt_logprobs(*slot, ptoks, 20, &res).ok());
        CHECK(res.prompt_token_ids == ptoks);
        CHECK(res.rows.size() == ptoks.size());
        CHECK(res.rows[0].empty()); // JSON `null` at index 0!
        for (size_t j = 1; j < ptoks.size(); ++j) {
            CHECK(res.rows[j].size() == 21u); // top-20 + actual token outside top-20
            CHECK(res.rows[j].back().token_id == ptoks[j]);
        }
    }

    std::filesystem::remove(p);
    std::cout << "[PASS] test_48_visit_graph_and_open_verify (48 visits, taps [5,23,41,48], 5 modes, open/commit)\n";
    return 0;
}

// ============================================================================
// Test 3: Stage-0 Suffix Automaton (<5 us Latency, Longest Match, EOS Stop & Hysteresis)
// ============================================================================
int test_suffix_automaton() {
    auto sam = SuffixAutomaton::create(/*min_ngram=*/6, /*confident_match=*/24,
                                       /*max_copy_k=*/16, /*cooldown_steps=*/4);

    // Build a prompt with a repeated structured pattern + EOS guard
    std::vector<int32_t> hist = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
        1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 20, 30, 40, 50, 60 // Exact 6-token suffix match ending at index 5!
    };
    sam->ingest(hist.data(), hist.size());

    int32_t drafts[16] = {};
    uint32_t k = sam->propose(drafts, 16);
    CHECK(k == 6u); // match_len=6 < confident_match=24 -> capped at max(4, 6) = 6
    CHECK(drafts[0] == 70 && drafts[1] == 80 && drafts[2] == 90 &&
          drafts[3] == 100 && drafts[4] == 110 && drafts[5] == 120);

    // Verify strict EOS truncation (never propose kTokEos = 200006!)
    sam->reset();
    std::vector<int32_t> eos_hist = {
        11, 12, 13, 14, 15, 16, 17, 18, kTokEos, 19,
        11, 12, 13, 14, 15, 16
    };
    sam->ingest(eos_hist.data(), eos_hist.size());
    k = sam->propose(drafts, 16);
    CHECK(k == 2u);
    CHECK(drafts[0] == 17 && drafts[1] == 18);

    // Verify hysteresis cooldown on 2 consecutive full rejects (cascades to DSpark -> proposes 0)
    sam->record_outcome(2, 0);
    CHECK(sam->propose(drafts, 16) == 2u); // 1st reject still active
    sam->record_outcome(2, 0);
    CHECK(sam->propose(drafts, 16) == 0u); // 2nd consecutive reject enters cooldown -> cascades to DSpark!
    // Cooldown ticks down over 4 non-suffix steps
    for (int i = 0; i < 4; ++i) sam->record_outcome(0, 0);
    // Hysteresis raised min_ngram by +2 (6 -> 8), so length-6 match still stays parked until >= 8 match!
    CHECK(sam->propose(drafts, 16) == 0u);
    // Successful accept resets hysteresis
    sam->record_outcome(2, 2);
    CHECK(sam->propose(drafts, 16) == 2u);

    // Latency benchmark: 10,000 propose() calls on a 4,096-token prompt MUST average < 5 us!
    sam->reset();
    std::vector<int32_t> big(4096);
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<int32_t>((i * 131u) % 2000u);
    for (size_t i = 0; i < 32; ++i) big.push_back(big[100 + i]); // Confident 32-token match!
    sam->ingest(big.data(), big.size());

    const auto t0 = std::chrono::steady_clock::now();
    uint32_t total_k = 0;
    for (int it = 0; it < 10000; ++it) {
        total_k += sam->propose(drafts, 16);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_call = std::chrono::duration<double, std::micro>(t1 - t0).count() / 10000.0;
    CHECK(total_k == 10000u * 16u);
    CHECK(us_per_call < 5.0);

    std::cout << "[PASS] test_suffix_automaton (propose latency = " << us_per_call << " us < 5.0 us)\n";
    return 0;
}

// ============================================================================
// Test 4: DSpark Adaptive cut(r) = clamp(1.34*sqrt(r), 0.30, 0.80) & Full Async Engine Cascade
// ============================================================================
int test_adaptive_cut_and_engine_cascade(const std::string& tmp_dir) {
    // 4a. AdaptiveSpecState cut(r) formula exactness
    SpecConfig scfg{};
    scfg.adaptive_cut = true;
    scfg.fixed_cut = 0.50f;

    AdaptiveSpecState st{};
    st.row_slope_r = 0.04;
    CHECK(std::abs(st.recommended_cut(scfg) - 0.30f) < 1e-5f); // Lower clamp 0.30
    st.row_slope_r = 0.14;
    CHECK(std::abs(st.recommended_cut(scfg) - static_cast<float>(1.34 * std::sqrt(0.14))) < 1e-5f);
    st.row_slope_r = 0.24;
    CHECK(std::abs(st.recommended_cut(scfg) - static_cast<float>(1.34 * std::sqrt(0.24))) < 1e-5f);
    st.row_slope_r = 0.60;
    CHECK(std::abs(st.recommended_cut(scfg) - 0.80f) < 1e-5f); // Upper clamp 0.80

    scfg.adaptive_cut = false;
    CHECK(std::abs(st.recommended_cut(scfg) - 0.50f) < 1e-6f);

    // Online EMA convergence check
    AdaptiveSpecState online{};
    online.update(1, 10.0); // T1 = 10 ms
    for (int i = 0; i < 40; ++i) {
        online.update(5, 10.0 + 4.0 * 2.5); // marginal slope = 2.5 / 10.0 = 0.25 -> cut = 1.34*0.5 = 0.67
    }
    CHECK(std::abs(online.row_slope_r - 0.25) < 0.02);
    CHECK(std::abs(online.current_cut - 0.67f) < 0.03f);

    // 4b. Full async InklingEngine cascade test (Suffix -> DSpark -> metrics -> AB flags)
    const std::string p = tmp_dir + "/engine_test.dynamo";
    const DynamoModelDims dims = ModelConfig::default_inkling2_dims();
    CHECK(write_synthetic_bundle(p, WeightTier::Native, DraftWeightTier::BF16,
                                 kFlagHasDSpark | kFlagHasFoldedMarkov, dims, true));

    EngineConfig ecfg{};
    ecfg.model_path    = p;
    ecfg.prefill_chunk = 32;
    ecfg.busy_chunk    = 32;
    ecfg.max_num_seqs  = 4;
    ecfg.spec.mode     = SpecMode::Cascade;

    auto dev_uptr = std::make_unique<MockMetalDevice>();
    auto* dev_raw = dev_uptr.get();
    InklingEngine::OwnedDeps deps{};
    deps.stream = std::make_unique<MockCommandStream>();
    deps.arena  = std::make_unique<MockArena>(*dev_raw, 128ULL * 1024ULL * 1024ULL);
    deps.kv_mgr = std::make_unique<MockKVCacheManager>(*dev_raw);
    auto reg_uptr = std::make_unique<RecordingKernelRegistry>();
    auto* reg_raw = reg_uptr.get();
    deps.kernels = std::move(reg_uptr);
    CHECK(DynamoWeights::load(p, dev_raw, WeightLoadOptions{}, &deps.weights).ok());
    deps.device = std::move(dev_uptr);

    InklingEngine eng(ecfg, std::move(deps));
    CHECK(eng.start().ok());
    CHECK(eng.is_ready());

    std::atomic<bool> done{false};
    std::vector<int32_t> streamed;
    FinishReason reason = FinishReason::None;
    RequestMetrics final_metrics{};

    GenerationRequest req{};
    req.request_id    = 1;
    req.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; // Unique tokens -> no suffix match -> DSpark fires!
    req.sampling.temperature = 0.0f;
    req.sampling.max_tokens  = 8;

    CHECK(eng.submit(req, [&](const TokenStreamEvent& ev) {
        for (int32_t t : ev.token_ids) streamed.push_back(t);
        if (ev.finish_reason != FinishReason::None) {
            reason = ev.finish_reason;
            final_metrics = ev.metrics;
            done.store(true, std::memory_order_release);
        }
    }).ok());

    while (!done.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    CHECK(reason == FinishReason::Length);
    CHECK(streamed.size() >= 8u);
    CHECK(reg_raw->dspark_draft_calls > 0u);
    CHECK(final_metrics.spec_proposed > 0u);
    CHECK(final_metrics.spec_accepted > 0u);

    const PrometheusSnapshot snap = eng.metrics_snapshot();
    CHECK(snap.spec_enabled);
    CHECK(snap.spec_draft_tokens_total == final_metrics.spec_proposed);
    CHECK(snap.spec_accepted_total == final_metrics.spec_accepted);

    // Toggle AB spec off -> metrics_snapshot().spec_enabled becomes false (for localeval plain lane!)
    CHECK(eng.set_runtime_ab_flags(false, true, 0.55f).ok());
    CHECK(!eng.metrics_snapshot().spec_enabled);

    eng.stop();
    std::filesystem::remove(p);
    std::cout << "[PASS] test_adaptive_cut_and_engine_cascade (cut(r), Stage-0->Stage-1 cascade, metrics)\n";
    return 0;
}

// ============================================================================
// Test 5: Softcap `30*tanh(x/30)` + Philox4x32-10 Deterministic & Probabilistic Rejection Exactness
// ============================================================================
int test_softcap_and_philox_sampling() {
    // 5a. Softcap-30 exact bounds and monotonicity
    CHECK(std::abs(sampler_ref::softcap_30(0.0f)) < 1e-7f);
    CHECK(std::abs(sampler_ref::softcap_30(30.0f) - 30.0f * std::tanh(1.0f)) < 1e-5f);
    CHECK(std::abs(sampler_ref::softcap_30(-30.0f) + 30.0f * std::tanh(1.0f)) < 1e-5f);
    CHECK(sampler_ref::softcap_30(1000.0f) <= 30.0f && sampler_ref::softcap_30(1000.0f) > 29.9999f);
    CHECK(sampler_ref::softcap_30(-1000.0f) >= -30.0f && sampler_ref::softcap_30(-1000.0f) < -29.9999f);

    // 5b. Philox4x32-10 determinism & seed sensitivity
    const float g1 = sampler_ref::philox_gumbel(42, 100, 0, 0xCAFEBABE12345678ULL);
    const float g2 = sampler_ref::philox_gumbel(42, 100, 0, 0xCAFEBABE12345678ULL);
    const float g3 = sampler_ref::philox_gumbel(42, 100, 0, 0xCAFEBABE12345679ULL);
    CHECK(g1 == g2);
    CHECK(g1 != g3);

    // 5c. Exact probabilistic rejection sampling acceptance rate check (p = 0.30, q = 0.60 -> accept = 0.50)
    const float p_tok = 0.30f;
    const float q_tok = 0.60f;
    const float ratio = std::min(1.0f, p_tok / q_tok); // 0.50
    uint32_t accepted = 0;
    const uint32_t N = 10000;
    for (uint32_t pos = 0; pos < N; ++pos) {
        const float u = sampler_ref::philox_uniform(pos, 0, 0x42ULL);
        CHECK(u > 0.0f && u < 1.0f);
        if (u < ratio) ++accepted;
    }
    const double emp = static_cast<double>(accepted) / static_cast<double>(N);
    CHECK(std::abs(emp - 0.50) < 0.02);

    std::cout << "[PASS] test_softcap_and_philox_sampling (empirical accept=" << emp << " vs 0.50)\n";
    return 0;
}

// ============================================================================
// Test 6: Phase 4 DSpark Metal 4 GPU Kernel Parity (NAX/Fast GEMV, 24x KV-Share Attn, Q8 Markov)
// ============================================================================
int test_phase4_dspark_gpu_kernels(const std::string& metallib_path) {
    struct GemvParams {
        uint32_t M, N, K, out_f32, add_residual, amax_stride;
        float    outer_denom;
        uint32_t pad;
    };
    struct AttnParams {
        uint32_t anchor_pos, block_size, kv_cap, is_local, is_ring, pad0, pad1, pad2;
    };
    struct AttnSplitParams {
        uint32_t anchor_pos, block_size, kv_cap, is_local, is_ring, num_splits, pad0, pad1;
    };
    struct FullQ8Params {
        uint32_t vocab_size, step_idx, rank, num_chunks;
        float    softcap, cum_cut, step_tau, temperature;
        uint32_t anchor_pos, seed_lo, seed_hi;
        int32_t  eos_token_id;
    };

    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    };
    auto bf16_to_f32 = [](uint16_t u) -> float {
        const uint32_t bits = static_cast<uint32_t>(u) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    };
    auto cdiv = [](uint32_t a, uint32_t b) -> uint32_t { return (a + b - 1u) / b; };

    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());

    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 16, &stream).ok());

    MetalPipeline pl_nv_ref, pl_nv_fast, pl_nv_m16, pl_nv_m32;
    MetalPipeline pl_attn_ref, pl_attn_split, pl_attn_red;
    MetalPipeline pl_q8_s1, pl_q8_s2;
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4", &pl_nv_ref).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_fast", &pl_nv_fast).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_m16_bn32", &pl_nv_m16).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_m32", &pl_nv_m32).ok());
    CHECK(dev->get_pipeline("dspark_block_attn", &pl_attn_ref).ok());
    CHECK(dev->get_pipeline("dspark_block_attn_kvshare_split", &pl_attn_split).ok());
    CHECK(dev->get_pipeline("dspark_block_attn_kvshare_reduce", &pl_attn_red).ok());
    CHECK(dev->get_pipeline("dspark_markov_full_q8_stage1", &pl_q8_s1).ok());
    CHECK(dev->get_pipeline("dspark_markov_full_q8_stage2", &pl_q8_s2).ok());

    // 6a. NVFP4 GEMV Parity: fast (M=1,8), nax_m16_bn32 (M=7), nax_m32 (M=32) vs ref
    {
        const uint32_t Mmax = 32, N = 64, K = 64;
        MetalBuffer bx, bw, bs, ba, bres, bo_ref, bo_fast;
        CHECK(dev->alloc_shared(Mmax * K * 2, kDynamoTensorAlign, &bx).ok());
        CHECK(dev->alloc_shared(N * (K / 2), kDynamoTensorAlign, &bw).ok());
        CHECK(dev->alloc_shared(N * (K / 16), kDynamoTensorAlign, &bs).ok());
        CHECK(dev->alloc_shared(N * sizeof(float), kDynamoTensorAlign, &ba).ok());
        CHECK(dev->alloc_shared(Mmax * N * 2, kDynamoTensorAlign, &bres).ok());
        CHECK(dev->alloc_shared(Mmax * N * sizeof(float), kDynamoTensorAlign, &bo_ref).ok());
        CHECK(dev->alloc_shared(Mmax * N * sizeof(float), kDynamoTensorAlign, &bo_fast).ok());

        auto* xp = static_cast<uint16_t*>(bx.host_ptr);
        for (uint32_t i = 0; i < Mmax * K; ++i) {
            const float val = 0.05f * static_cast<float>(static_cast<int32_t>((i * 17u) % 29u) - 14);
            xp[i] = f32_to_bf16(val);
        }
        auto* wp = static_cast<uint8_t*>(bw.host_ptr);
        for (uint32_t i = 0; i < N * (K / 2); ++i) {
            const uint8_t lo = static_cast<uint8_t>((i * 5u + 1u) & 0xFu);
            const uint8_t hi = static_cast<uint8_t>((i * 7u + 3u) & 0xFu);
            wp[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        auto* sp = static_cast<uint8_t*>(bs.host_ptr);
        for (uint32_t i = 0; i < N * (K / 16); ++i) {
            sp[i] = static_cast<uint8_t>(0x38u + (i % 7u)); // E4M3FN scales 1.0..1.75
        }
        auto* ap = static_cast<float*>(ba.host_ptr);
        for (uint32_t n = 0; n < N; ++n) {
            ap[n] = 0.5f + 0.05f * static_cast<float>(n % 16u);
        }
        auto* rp = static_cast<uint16_t*>(bres.host_ptr);
        for (uint32_t i = 0; i < Mmax * N; ++i) {
            rp[i] = f32_to_bf16(0.25f * static_cast<float>(static_cast<int32_t>(i % 9u) - 4));
        }

        auto check_gemv_case = [&](uint32_t M, const MetalPipeline& pl, uint32_t gx, uint32_t gy,
                                   uint32_t tg_x, bool out_f32, bool add_res) -> int {
            GemvParams gp{M, N, K, out_f32 ? 1u : 0u, add_res ? 1u : 0u, 1u, kNvfp4OuterDenom, 0u};
            const BufferView bufs_ref[6]  = {bx.view(), bw.view(), bs.view(), ba.view(), bres.view(), bo_ref.view()};
            const BufferView bufs_fast[6] = {bx.view(), bw.view(), bs.view(), ba.view(), bres.view(), bo_fast.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_nv_ref, cdiv(N, 4u), cdiv(M, 8u), 1, 128, 1, 1, bufs_ref, 6, &gp, sizeof(gp));
            stream->dispatch_threadgroups(pl, gx, gy, 1, tg_x, 1, 1, bufs_fast, 6, &gp, sizeof(gp));
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            float max_diff = 0.0f;
            for (uint32_t i = 0; i < M * N; ++i) {
                const float r = out_f32 ? static_cast<const float*>(bo_ref.host_ptr)[i]
                                        : bf16_to_f32(static_cast<const uint16_t*>(bo_ref.host_ptr)[i]);
                const float f = out_f32 ? static_cast<const float*>(bo_fast.host_ptr)[i]
                                        : bf16_to_f32(static_cast<const uint16_t*>(bo_fast.host_ptr)[i]);
                max_diff = std::max(max_diff, std::fabs(r - f));
            }
            CHECK(max_diff <= 1e-2f);
            return 0;
        };

        CHECK(check_gemv_case(1u,  pl_nv_fast, cdiv(N, 16u), 1u,          128u, false, false) == 0);
        CHECK(check_gemv_case(8u,  pl_nv_fast, cdiv(N, 16u), 1u,          128u, false, true)  == 0);
        CHECK(check_gemv_case(7u,  pl_nv_m16,  cdiv(N, 32u), cdiv(7, 16),  32u, false, false) == 0);
        CHECK(check_gemv_case(7u,  pl_nv_m16,  cdiv(N, 32u), cdiv(7, 16),  32u, true,  true)  == 0);
        CHECK(check_gemv_case(32u, pl_nv_m32,  cdiv(N, 64u), 1u,          128u, false, false) == 0);
    }

    // 6b. 24x KV-Share Split-K Block Attention Parity vs Reference dspark_block_attn
    {
        const uint32_t B = 8, H = 24, Hk = 8, Dh = 128, anchor_pos = 192, kv_cap = 256;
        MetalBuffer bq, bk, bv, bo_ref, bo_sp, bml, bacc;
        CHECK(dev->alloc_shared(B * H * Dh * 2, kDynamoTensorAlign, &bq).ok());
        CHECK(dev->alloc_shared(kv_cap * Hk * Dh * 2, kDynamoTensorAlign, &bk).ok());
        CHECK(dev->alloc_shared(kv_cap * Hk * Dh * 2, kDynamoTensorAlign, &bv).ok());
        CHECK(dev->alloc_shared(B * H * Dh * 2, kDynamoTensorAlign, &bo_ref).ok());
        CHECK(dev->alloc_shared(B * H * Dh * 2, kDynamoTensorAlign, &bo_sp).ok());
        CHECK(dev->alloc_shared(4 * B * H * sizeof(float) * 2, kDynamoTensorAlign, &bml).ok());
        CHECK(dev->alloc_shared(4 * B * H * Dh * sizeof(float), kDynamoTensorAlign, &bacc).ok());

        auto* qp = static_cast<uint16_t*>(bq.host_ptr);
        for (uint32_t i = 0; i < B * H * Dh; ++i) {
            qp[i] = f32_to_bf16(0.1f * std::sin(0.03f * static_cast<float>(i)));
        }
        auto* kp = static_cast<uint16_t*>(bk.host_ptr);
        auto* vp = static_cast<uint16_t*>(bv.host_ptr);
        for (uint32_t i = 0; i < kv_cap * Hk * Dh; ++i) {
            kp[i] = f32_to_bf16(0.2f * std::cos(0.02f * static_cast<float>(i)));
            vp[i] = f32_to_bf16(0.3f * std::sin(0.01f * static_cast<float>(i)));
        }

        auto check_attn_case = [&](uint32_t blk_sz, uint32_t splits) -> int {
            std::memset(bo_ref.host_ptr, 0, B * H * Dh * 2);
            std::memset(bo_sp.host_ptr, 0, B * H * Dh * 2);
            AttnParams rp{anchor_pos, blk_sz, kv_cap, 0u, 0u, 0u, 0u, 0u};
            AttnSplitParams sp{anchor_pos, blk_sz, kv_cap, 0u, 0u, splits, 0u, 0u};
            const BufferView rbufs[4] = {bq.view(), bk.view(), bv.view(), bo_ref.view()};
            const BufferView sbufs[6] = {bq.view(), bk.view(), bv.view(), bo_sp.view(), bml.view(), bacc.view()};
            const BufferView kbufs[3] = {bml.view(), bacc.view(), bo_sp.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_attn_ref, blk_sz, H, 1, 128, 1, 1, rbufs, 4, &rp, sizeof(rp));
            stream->dispatch_threadgroups(pl_attn_split, splits, Hk, 1, 256, 1, 1, sbufs, 6, &sp, sizeof(sp));
            if (splits > 1u) {
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_attn_red, blk_sz, H, 1, 32, 1, 1, kbufs, 3, &sp, sizeof(sp));
            }
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            float max_diff = 0.0f;
            const auto* a0 = static_cast<const uint16_t*>(bo_ref.host_ptr);
            const auto* a1 = static_cast<const uint16_t*>(bo_sp.host_ptr);
            for (uint32_t i = 0; i < blk_sz * H * Dh; ++i) {
                max_diff = std::max(max_diff, std::fabs(bf16_to_f32(a0[i]) - bf16_to_f32(a1[i])));
            }
            CHECK(max_diff <= 2e-2f);
            return 0;
        };

        CHECK(check_attn_case(B, 1u) == 0);
        CHECK(check_attn_case(B, 4u) == 0);
        CHECK(check_attn_case(3u, 2u) == 0); // block_size < 8: verifies barrier-uniform tail masking
    }

    // 6c. Full-Vocab Q8 Markov Head Parity + Cumulative-Cut Early Exit
    {
        const uint32_t V = kVocabSizeReal, R = kDsparkMarkovRank, chunks = 512, max_k = 3;
        MetalBuffer b_base, b_lat, b_fw, b_fm, b_dk, b_ps, b_pv, b_ids, b_probs, b_cum;
        CHECK(dev->alloc_shared(max_k * V * 2, kDynamoTensorAlign, &b_base).ok());
        CHECK(dev->alloc_shared(R * 2, kDynamoTensorAlign, &b_lat).ok());
        CHECK(dev->alloc_shared(V * R, kDynamoTensorAlign, &b_fw).ok());
        CHECK(dev->alloc_shared(V * sizeof(float) * 2, kDynamoTensorAlign, &b_fm).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), kDynamoTensorAlign, &b_dk).ok());
        CHECK(dev->alloc_shared(chunks * sizeof(float) * 4, kDynamoTensorAlign, &b_ps).ok());
        CHECK(dev->alloc_shared(chunks * sizeof(int32_t), kDynamoTensorAlign, &b_pv).ok());
        CHECK(dev->alloc_shared(max_k * sizeof(int32_t), kDynamoTensorAlign, &b_ids).ok());
        CHECK(dev->alloc_shared(max_k * sizeof(float), kDynamoTensorAlign, &b_probs).ok());
        CHECK(dev->alloc_shared(sizeof(float), kDynamoTensorAlign, &b_cum).ok());

        auto* base = static_cast<uint16_t*>(b_base.host_ptr);
        for (uint32_t i = 0; i < max_k * V; ++i) base[i] = f32_to_bf16(-15.0f);
        base[0u * V + 1234u] = f32_to_bf16(8.0f); // Clear step-0 peak -> prob ~ 0.9999 > cum_cut=0.30 -> draft_k=1
        for (uint32_t k = 0; k < 20u; ++k) {
            base[1u * V + 50u + k] = f32_to_bf16(4.0f); // Step-1 uniform 20-way tie -> prob ~ 0.05 < 0.30 -> stops!
        }
        base[2u * V + 9999u] = f32_to_bf16(12.0f); // Step-2 must be skipped via early exit (out_draft_k==1 < 2)

        auto* lat = static_cast<uint16_t*>(b_lat.host_ptr);
        std::memset(lat, 0, R * 2);
        lat[0] = f32_to_bf16(1.0f);
        std::memset(b_fw.host_ptr, 0, V * R);
        auto* fm = static_cast<float*>(b_fm.host_ptr);
        for (uint32_t v = 0; v < V; ++v) {
            fm[2u * v + 0u] = 0.0f;
            fm[2u * v + 1u] = 0.0f;
        }
        // Small bias bump on token 1234 via Q8 fold weight (127 * 0.01 = 1.27)
        static_cast<int8_t*>(b_fw.host_ptr)[1234u * R + 0u] = 127;
        fm[2u * 1234u + 0u] = 0.01f;

        CHECK(stream->begin_frame().ok());
        for (uint32_t step = 0; step < max_k; ++step) {
            FullQ8Params qp{V, step, R, chunks, kFinalLogitSoftcap, 0.30f, 0.0f, 0.0f, 10u, 0u, 0u, kTokEos};
            const BufferView bufs1[7] = {
                b_base.view(), b_lat.view(), b_fw.view(), b_fm.view(), b_dk.view(), b_ps.view(), b_pv.view()
            };
            const BufferView bufs2[6] = {
                b_ps.view(), b_pv.view(), b_ids.view(), b_probs.view(), b_dk.view(), b_cum.view()
            };
            stream->dispatch_threadgroups(pl_q8_s1, chunks, 1, 1, 256, 1, 1, bufs1, 7, &qp, sizeof(qp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_q8_s2, 1, 1, 1, 256, 1, 1, bufs2, 6, &qp, sizeof(qp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
        }
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const uint32_t draft_k = static_cast<const uint32_t*>(b_dk.host_ptr)[0];
        const auto*    d_ids   = static_cast<const int32_t*>(b_ids.host_ptr);
        const auto*    d_probs = static_cast<const float*>(b_probs.host_ptr);
        CHECK(draft_k == 1u);
        CHECK(d_ids[0] == 1234);
        CHECK(d_probs[0] > 0.99f);
        CHECK(d_ids[1] == 50);
        CHECK(d_probs[1] > 0.04f && d_probs[1] < 0.06f);
    }

    // 6d. Parallel Ping-Pong Markov RNN (step=0..6 single-CB parity vs single-TG ref + early exit)
    {
        struct MarkovRnnParams {
            uint32_t step_idx, rank, rnn_cols, pad;
        };
        MetalPipeline pl_rnn_ref, pl_rnn_par;
        CHECK(dev->get_pipeline("dspark_markov_rnn", &pl_rnn_ref).ok());
        CHECK(dev->get_pipeline("dspark_markov_rnn_par", &pl_rnn_par).ok());

        const uint32_t R = kDsparkMarkovRank, max_k = 7u, rnn_cols = 512u, ntok = 32u;
        MetalBuffer b_ctx, b_rw, b_mw1, b_anchor, b_dids, b_dk, b_sref, b_lref, b_spp0, b_spp1, b_lpar;
        CHECK(dev->alloc_shared(max_k * 3u * R * sizeof(float), kDynamoTensorAlign, &b_ctx).ok());
        CHECK(dev->alloc_shared(3u * R * rnn_cols * 2u, kDynamoTensorAlign, &b_rw).ok());
        CHECK(dev->alloc_shared(ntok * R * 2u, kDynamoTensorAlign, &b_mw1).ok());
        CHECK(dev->alloc_shared(sizeof(int32_t), kDynamoTensorAlign, &b_anchor).ok());
        CHECK(dev->alloc_shared(max_k * sizeof(int32_t), kDynamoTensorAlign, &b_dids).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), kDynamoTensorAlign, &b_dk).ok());
        CHECK(dev->alloc_shared(R * 2u, kDynamoTensorAlign, &b_sref).ok());
        CHECK(dev->alloc_shared(R * 2u, kDynamoTensorAlign, &b_lref).ok());
        CHECK(dev->alloc_shared(R * 2u, kDynamoTensorAlign, &b_spp0).ok());
        CHECK(dev->alloc_shared(R * 2u, kDynamoTensorAlign, &b_spp1).ok());
        CHECK(dev->alloc_shared(R * 2u, kDynamoTensorAlign, &b_lpar).ok());

        auto* ctxp = static_cast<float*>(b_ctx.host_ptr);
        for (uint32_t i = 0; i < max_k * 3u * R; ++i) {
            ctxp[i] = 0.25f * std::sin(0.017f * static_cast<float>(i + 1u));
        }
        auto* rwp = static_cast<uint16_t*>(b_rw.host_ptr);
        for (uint32_t i = 0; i < 3u * R * rnn_cols; ++i) {
            rwp[i] = f32_to_bf16(0.03f * std::cos(0.013f * static_cast<float>(i + 3u)));
        }
        auto* mw1p = static_cast<uint16_t*>(b_mw1.host_ptr);
        for (uint32_t i = 0; i < ntok * R; ++i) {
            mw1p[i] = f32_to_bf16(0.05f * std::sin(0.029f * static_cast<float>(i + 5u)));
        }
        static_cast<int32_t*>(b_anchor.host_ptr)[0] = 7;
        constexpr int32_t kDids[7] = {3, 19, 11, 27, 5, 14, 22};
        for (uint32_t k = 0; k < max_k; ++k) {
            static_cast<int32_t*>(b_dids.host_ptr)[k] = kDids[k];
        }
        static_cast<uint32_t*>(b_dk.host_ptr)[0] = max_k;
        std::memset(b_sref.host_ptr, 0, R * 2u);
        std::memset(b_lref.host_ptr, 0, R * 2u);
        std::memset(b_spp0.host_ptr, 0, R * 2u);
        std::memset(b_spp1.host_ptr, 0, R * 2u);
        std::memset(b_lpar.host_ptr, 0, R * 2u);

        CHECK(stream->begin_frame().ok());
        for (uint32_t step = 0; step < max_k; ++step) {
            MarkovRnnParams rp{step, R, rnn_cols, 0u};
            const BufferView ref_bufs[7] = {
                b_ctx.view(), b_rw.view(), b_mw1.view(), b_anchor.view(), b_dids.view(),
                b_sref.view(), b_lref.view()
            };
            const BufferView par_bufs[9] = {
                b_ctx.view(), b_rw.view(), b_mw1.view(), b_anchor.view(), b_dids.view(), b_dk.view(),
                (step & 1u) ? b_spp1.view() : b_spp0.view(),
                ((step + 1u) & 1u) ? b_spp1.view() : b_spp0.view(),
                b_lpar.view()
            };
            stream->dispatch_threadgroups(pl_rnn_ref, 1, 1, 1, R, 1, 1, ref_bufs, 7, &rp, sizeof(rp));
            stream->dispatch_threadgroups(pl_rnn_par, 64, 1, 1, 128, 1, 1, par_bufs, 9, &rp, sizeof(rp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
        }
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* s_ref = static_cast<const uint16_t*>(b_sref.host_ptr);
        const auto* l_ref = static_cast<const uint16_t*>(b_lref.host_ptr);
        const auto* s_par = static_cast<const uint16_t*>((max_k & 1u) ? b_spp1.host_ptr : b_spp0.host_ptr);
        const auto* l_par = static_cast<const uint16_t*>(b_lpar.host_ptr);
        float max_diff_s = 0.0f, max_diff_l = 0.0f, max_mag_s = 0.0f;
        for (uint32_t r = 0; r < R; ++r) {
            const float sr = bf16_to_f32(s_ref[r]);
            max_mag_s = std::max(max_mag_s, std::fabs(sr));
            max_diff_s = std::max(max_diff_s, std::fabs(sr - bf16_to_f32(s_par[r])));
            max_diff_l = std::max(max_diff_l, std::fabs(bf16_to_f32(l_ref[r]) - bf16_to_f32(l_par[r])));
        }
        CHECK(max_mag_s > 0.05f);
        CHECK(max_diff_s <= 2e-2f);
        CHECK(max_diff_l <= 2e-2f);

        // Verify early-exit when out_draft_k < step_idx leaves ping-pong buffers and lat untouched
        static_cast<uint32_t*>(b_dk.host_ptr)[0] = 3u;
        const uint16_t kSentinel = f32_to_bf16(9.0f);
        for (uint32_t r = 0; r < R; ++r) {
            static_cast<uint16_t*>(b_spp0.host_ptr)[r] = kSentinel;
            static_cast<uint16_t*>(b_spp1.host_ptr)[r] = kSentinel;
            static_cast<uint16_t*>(b_lpar.host_ptr)[r] = kSentinel;
        }
        CHECK(stream->begin_frame().ok());
        {
            MarkovRnnParams rp{4u, R, rnn_cols, 0u};
            const BufferView par_bufs[9] = {
                b_ctx.view(), b_rw.view(), b_mw1.view(), b_anchor.view(), b_dids.view(), b_dk.view(),
                b_spp0.view(), b_spp1.view(), b_lpar.view()
            };
            stream->dispatch_threadgroups(pl_rnn_par, 64, 1, 1, 128, 1, 1, par_bufs, 9, &rp, sizeof(rp));
        }
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t r = 0; r < R; ++r) {
            CHECK(static_cast<const uint16_t*>(b_spp0.host_ptr)[r] == kSentinel);
            CHECK(static_cast<const uint16_t*>(b_spp1.host_ptr)[r] == kSentinel);
            CHECK(static_cast<const uint16_t*>(b_lpar.host_ptr)[r] == kSentinel);
        }
    }

    // 6e. Batched Greedy Sampler Fast-Path (softcap-30 + per-row ignore_eos_mask, B=4)
    {
        struct SamplerPickParamsHost {
            uint32_t num_rows, vocab_size, num_chunks, pos0;
            float    inv_temp;
            uint32_t is_sampled, seed_lo, seed_hi, stream_tag, suppress_row;
            int32_t  suppress_id;
            float    softcap;
            uint32_t ignore_eos_mask;
            int32_t  eos_token_id;
            uint32_t pad0, pad1;
        };
        MetalPipeline pl_pick_s1, pl_pick_s2;
        CHECK(dev->get_pipeline("dynamo_samp_pick_stage1", &pl_pick_s1).ok());
        CHECK(dev->get_pipeline("dynamo_samp_pick_stage2", &pl_pick_s2).ok());

        const uint32_t B = 4u, V = kVocabSizeReal, chunks = 64u;
        MetalBuffer b_logits, b_pvals, b_pids, b_out_ids;
        CHECK(dev->alloc_shared(B * V * sizeof(float), kDynamoTensorAlign, &b_logits).ok());
        CHECK(dev->alloc_shared(B * chunks * sizeof(float), kDynamoTensorAlign, &b_pvals).ok());
        CHECK(dev->alloc_shared(B * chunks * sizeof(int32_t), kDynamoTensorAlign, &b_pids).ok());
        CHECK(dev->alloc_shared(B * sizeof(int32_t), kDynamoTensorAlign, &b_out_ids).ok());

        auto* lp = static_cast<float*>(b_logits.host_ptr);
        for (uint32_t i = 0; i < B * V; ++i) lp[i] = -5.0f;
        // Rows 0 & 2 have ignore_eos bit set (mask=0b0101), so kTokEos must be skipped in rows 0,2
        // and picked in rows 1,3! Also test softcap=30 saturation tie-break (lowest id wins).
        lp[0u * V + kTokEos] = 20.0f;
        lp[0u * V + 777u]    = 8.0f;
        lp[1u * V + kTokEos] = 20.0f;
        lp[1u * V + 888u]    = 8.0f;
        lp[2u * V + kTokEos] = 15.0f;
        lp[2u * V + 100u]    = 500.0f; // saturates to 30.0f under softcap=30
        lp[2u * V + 200u]    = 600.0f; // also saturates to 30.0f -> lowest id (100) wins!
        lp[3u * V + kTokEos] = 12.0f;
        lp[3u * V + 999u]    = 6.0f;

        SamplerPickParamsHost kp{B, V, chunks, 0u, 1.0f, 0u, 0u, 0u, 0u, 0u, -1, kFinalLogitSoftcap, 0x5u, kTokEos, 0u, 0u};
        const BufferView bufs1[3] = {b_logits.view(), b_pvals.view(), b_pids.view()};
        const BufferView bufs2[3] = {b_pvals.view(), b_pids.view(), b_out_ids.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_pick_s1, chunks, B, 1, 256, 1, 1, bufs1, 3, &kp, sizeof(kp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_pick_s2, B, 1, 1, 1, 1, 1, bufs2, 3, &kp, sizeof(kp));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* out = static_cast<const int32_t*>(b_out_ids.host_ptr);
        CHECK(out[0] == 777);
        CHECK(out[1] == kTokEos);
        CHECK(out[2] == 100);
        CHECK(out[3] == kTokEos);
    }

    return 0;
}

// ============================================================================
// Test 6b: Phase 6 Sub-1ms DSpark Kernels (NVFP4 v2/SwiGLU, FP8 Unembed NAX/SIMT, Fused Markov)
// ============================================================================
int test_phase6_dspark_kernels(const std::string& metallib_path) {
    struct GemvParams {
        uint32_t M, N, K, out_f32, add_residual, amax_stride;
        float    outer_denom;
        uint32_t pad;
    };
    struct UnembedFp8Params {
        uint32_t M, N, K, out_f32, scale_stride, pad0;
        float    scalar_scale;
        uint32_t pad1;
    };
    struct Top64Params {
        uint32_t vocab_size, max_k, num_chunks, pad;
    };
    struct MarkovRolloutParams {
        uint32_t vocab_size, max_k, rank, rnn_cols, stride_k, out_stride, seed_lo, seed_hi;
        int32_t  eos_token_id;
        uint32_t anchor_pos0, flags;
        float    softcap, cum_cut, step_tau, temperature;
        uint32_t pad0;
    };

    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 16, &stream).ok());

    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t u) -> float {
        const uint32_t bits = static_cast<uint32_t>(u) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    };

    MetalPipeline pl_nv_v1{}, pl_nv_fast{}, pl_silu_v1{}, pl_nv_v2_m8{}, pl_nv_v2_m16{}, pl_swiglu_m8{};
    MetalPipeline pl_fp8_simt{}, pl_fp8_nax{}, pl_nv_nax_m16{}, pl_nv_nax_k4{}, pl_nv_nax_k4_h2{}, pl_nv_bn64_h2{}, pl_nv_bn16_h2{}, pl_nv_k4_sw{};
    MetalPipeline pl_blk_split{}, pl_blk_red{}, pl_q8_s1{}, pl_q8_s2{}, pl_t64_s1_f32{};
    MetalPipeline pl_t64_bf16{}, pl_t64_s2{}, pl_mk_fused{}, pl_mk_rnn_par{}, pl_mk_pre_ctx{}, pl_mk_fp{};
    MetalPipeline pl_mk_rnn{}, pl_mk_fold{}, pl_mk_pick{}, pl_rms{}, pl_qk{};
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4", &pl_nv_v1).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_fast", &pl_nv_fast).ok());
    CHECK(dev->get_pipeline("dspark_silu_mul", &pl_silu_v1).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_v2_m8", &pl_nv_v2_m8).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_v2_m16", &pl_nv_v2_m16).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_swiglu_v2_m8", &pl_swiglu_m8).ok());
    CHECK(dev->get_pipeline("dspark_unembed_fp8_simt", &pl_fp8_simt).ok());
    const bool has_fp8_nax = dev->get_pipeline("dspark_unembed_fp8_nax", &pl_fp8_nax).ok();
    CHECK(has_fp8_nax);
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_m16_bn32", &pl_nv_nax_m16).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4", &pl_nv_nax_k4).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_h2", &pl_nv_nax_k4_h2).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_bn64_h2", &pl_nv_bn64_h2).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_bn16", &pl_nv_bn16_h2).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_swiglu", &pl_nv_k4_sw).ok());
    CHECK(dev->get_pipeline("dspark_block_attn_kvshare_split", &pl_blk_split).ok());
    CHECK(dev->get_pipeline("dspark_block_attn_kvshare_reduce", &pl_blk_red).ok());
    CHECK(dev->get_pipeline("dspark_markov_full_q8_stage1", &pl_q8_s1).ok());
    CHECK(dev->get_pipeline("dspark_markov_full_q8_stage2", &pl_q8_s2).ok());
    CHECK(dev->get_pipeline("dspark_base_top64_stage1", &pl_t64_s1_f32).ok());
    CHECK(dev->get_pipeline("dspark_base_top64_stage1_bf16", &pl_t64_bf16).ok());
    CHECK(dev->get_pipeline("dspark_base_top64_stage2", &pl_t64_s2).ok());
    CHECK(dev->get_pipeline("dspark_markov_rollout_fused", &pl_mk_fused).ok());
    CHECK(dev->get_pipeline("dspark_markov_rnn_par", &pl_mk_rnn_par).ok());
    CHECK(dev->get_pipeline("dspark_markov_pre_ctx", &pl_mk_pre_ctx).ok());
    CHECK(dev->get_pipeline("dspark_markov_fold_pick", &pl_mk_fp).ok());
    CHECK(dev->get_pipeline("dspark_rmsnorm", &pl_rms).ok());
    CHECK(dev->get_pipeline("dspark_qk_norm_rope_block_kv", &pl_qk).ok());
    CHECK(dev->get_pipeline("dspark_markov_rnn", &pl_mk_rnn).ok());
    CHECK(dev->get_pipeline("dspark_markov_fold", &pl_mk_fold).ok());
    CHECK(dev->get_pipeline("dspark_markov_pick", &pl_mk_pick).ok());
    MetalPipeline pl_mk_rnn_batch{}, pl_samp_vbatch{};
    CHECK(dev->get_pipeline("dspark_markov_rnn_par_batch", &pl_mk_rnn_batch).ok());
    CHECK(dev->get_pipeline("dynamo_samp_verify_and_emit_batch", &pl_samp_vbatch).ok());
    MetalPipeline pl_nv_nax_k4_h2_pipe{}, pl_nv_h2_sw{};
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_pipe", &pl_nv_nax_k4_h2_pipe).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_swiglu", &pl_nv_h2_sw).ok());
    MetalPipeline pl_nv_simt_m4{}, pl_nv_simt_m7{}, pl_nv_simt_p2_m7{}, pl_nv_simt_m8{}, pl_nv_simt_m16{}, pl_nv_simt_sw8{};
    MetalPipeline pl_nv_bk256{}, pl_t64_s2_fast{};
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_simt_m4", &pl_nv_simt_m4).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_simt_m7", &pl_nv_simt_m7).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_simt_p2_m7", &pl_nv_simt_p2_m7).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_simt_m8", &pl_nv_simt_m8).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_simt_m16", &pl_nv_simt_m16).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_simt_swiglu_m8", &pl_nv_simt_sw8).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_h2_bk256", &pl_nv_bk256).ok());
    CHECK(dev->get_pipeline("dspark_base_top64_stage2_fast", &pl_t64_s2_fast).ok());

    std::mt19937 rng(202611);
    auto ceil_u = [](uint32_t a, uint32_t b) { return (a + b - 1u) / b; };
    auto fp8_to_f32 = [](uint8_t b) -> float {
        const uint32_t s = (b >> 7) & 1u;
        const uint32_t e = (b >> 3) & 15u;
        const uint32_t m = b & 7u;
        float val = 0.0f;
        if (e == 0u) val = static_cast<float>(m) / 512.0f;
        else if (e == 15u && m == 7u) return NAN;
        else val = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
        return s ? -val : val;
    };

    // 1. NVFP4 k4, k4_h2 (incl. max E4M3 0x7E=448 scales!), and fused SwiGLU parity vs v1
    {
        const uint32_t M = 8u, N = 256u, K = 2304u;
        MetalBuffer bx, bw, bsc, bam, bres, bo1, bo2, bo3, bo_gu, bm1, bm2;
        CHECK(dev->alloc_shared(M * K * 2ULL, 128, &bx).ok());
        CHECK(dev->alloc_shared(N * (K / 2u), 128, &bw).ok());
        CHECK(dev->alloc_shared(N * (K / 16u), 128, &bsc).ok());
        CHECK(dev->alloc_shared(N * sizeof(float), 128, &bam).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &bres).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &bo1).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &bo2).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &bo3).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &bo_gu).ok());
        CHECK(dev->alloc_shared(M * (N / 2u) * 2ULL, 128, &bm1).ok());
        CHECK(dev->alloc_shared(M * (N / 2u) * 2ULL, 128, &bm2).ok());

        auto* px = static_cast<uint16_t*>(bx.host_ptr);
        for (uint32_t i = 0; i < M * K; ++i) {
            const float v = ((static_cast<int>(rng() % 2001) - 1000) * 0.002f);
            px[i] = f32_to_bf16_u16(v);
        }
        auto* pw = static_cast<uint8_t*>(bw.host_ptr);
        for (uint32_t i = 0; i < N * (K / 2u); ++i) pw[i] = static_cast<uint8_t>(rng() & 0xFFu);
        auto* ps = static_cast<uint8_t*>(bsc.host_ptr);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t g = 0; g < K / 16u; ++g) {
                ps[n * (K / 16u) + g] = (n >= N - 8u) ? ((g & 1u) ? 0x7Eu : 0xFEu) : static_cast<uint8_t>(0x28u + (rng() % 24u));
            }
        }
        auto* pa = static_cast<float*>(bam.host_ptr);
        for (uint32_t i = 0; i < N; ++i) pa[i] = (i >= N - 8u) ? 2.688f : (2688.0f * (0.25f + 0.01f * float(i % 17)));
        auto* pr = static_cast<uint16_t*>(bres.host_ptr);
        for (uint32_t i = 0; i < M * N; ++i) pr[i] = f32_to_bf16_u16(0.1f * float((i % 7) - 3));

        GemvParams gp{M, N, K, 0u, 1u, 1u, 2688.0f, 0u};
        GemvParams gp_gu{M, N, K, 0u, 0u, 1u, 2688.0f, 0u};
        GemvParams gp_sw{M, N / 2u, K, 0u, 0u, 1u, 2688.0f, 0u};
        struct SiluP { uint32_t r, i, p0, p1; } sp{M, N / 2u, 0u, 0u};

        const BufferView b_v1[6] = {bx.view(), bw.view(), bsc.view(), bam.view(), bres.view(), bo1.view()};
        const BufferView b_v2[6] = {bx.view(), bw.view(), bsc.view(), bam.view(), bres.view(), bo2.view()};
        const BufferView b_h2[6] = {bx.view(), bw.view(), bsc.view(), bam.view(), bres.view(), bo3.view()};
        const BufferView b_gu[6] = {bx.view(), bw.view(), bsc.view(), bam.view(), BufferView{}, bo_gu.view()};
        const BufferView b_sm[2] = {bo_gu.view(), bm1.view()};
        const BufferView b_sw[5] = {bx.view(), bw.view(), bsc.view(), bam.view(), bm2.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_nv_v1, ceil_u(N, 4u), 1, 1, 128, 1, 1, b_v1, 6, &gp, sizeof(gp));
        stream->dispatch_threadgroups(pl_nv_nax_k4, ceil_u(N, 32u), 1, 1, 128, 1, 1, b_v2, 6, &gp, sizeof(gp));
        stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(N, 32u), 1, 1, 128, 1, 1, b_h2, 6, &gp, sizeof(gp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_nv_v1, ceil_u(N, 4u), 1, 1, 128, 1, 1, b_gu, 6, &gp_gu, sizeof(gp_gu));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_silu_v1, ceil_u(N / 2u, 1024u), M, 1, 256, 1, 1, b_sm, 2, &sp, sizeof(sp));
        stream->dispatch_threadgroups(pl_nv_k4_sw, ceil_u(N / 2u, 32u), 1, 1, 128, 1, 1, b_sw, 5, &gp_sw, sizeof(gp_sw));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* p1 = static_cast<const uint16_t*>(bo1.host_ptr);
        const auto* p2 = static_cast<const uint16_t*>(bo2.host_ptr);
        const auto* p3 = static_cast<const uint16_t*>(bo3.host_ptr);
        const auto* pm1 = static_cast<const uint16_t*>(bm1.host_ptr);
        const auto* pm2 = static_cast<const uint16_t*>(bm2.host_ptr);
        float max_rel_gemv = 0.0f, max_rel_h2 = 0.0f, max_rel_sw = 0.0f;
        uint32_t bad_h2 = 0;
        for (uint32_t i = 0; i < M * N; ++i) {
            const float r = bf16_u16_to_f32(p1[i]), g = bf16_u16_to_f32(p2[i]), h = bf16_u16_to_f32(p3[i]);
            CHECK(std::isfinite(h));
            const float rel = std::fabs(r - g) / std::max(16.0f, std::fabs(r));
            const float rel_h2 = std::fabs(r - h) / std::max(16.0f, std::fabs(r));
            if (rel > max_rel_gemv) max_rel_gemv = rel;
            if (rel_h2 > max_rel_h2) { max_rel_h2 = rel_h2; bad_h2 = i; }
        }
        // Check bn64_h2 and bn16_h2 into bo3 as well!
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_nv_bn64_h2, ceil_u(N, 64u), 1, 1, 128, 1, 1, b_h2, 6, &gp, sizeof(gp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        float max_rel_bn64 = 0.0f, max_rel_bn16 = 0.0f;
        for (uint32_t i = 0; i < M * N; ++i) {
            const float r = bf16_u16_to_f32(p1[i]), h = bf16_u16_to_f32(p3[i]);
            CHECK(std::isfinite(h));
            max_rel_bn64 = std::max(max_rel_bn64, std::fabs(r - h) / std::max(16.0f, std::fabs(r)));
        }
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(N, 16u), 1, 1, 128, 1, 1, b_h2, 6, &gp, sizeof(gp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * N; ++i) {
            const float r = bf16_u16_to_f32(p1[i]), h = bf16_u16_to_f32(p3[i]);
            CHECK(std::isfinite(h));
            max_rel_bn16 = std::max(max_rel_bn16, std::fabs(r - h) / std::max(16.0f, std::fabs(r)));
        }
        float max_rel_pipe = 0.0f, max_rel_h2sw = 0.0f;
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_nv_nax_k4_h2_pipe, ceil_u(N, 32u), 1, 1, 128, 1, 1, b_h2, 6, &gp, sizeof(gp));
        stream->dispatch_threadgroups(pl_nv_h2_sw, ceil_u(N / 2u, 32u), 1, 1, 128, 1, 1, b_sw, 5, &gp_sw, sizeof(gp_sw));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * N; ++i) {
            const float r = bf16_u16_to_f32(p1[i]), h = bf16_u16_to_f32(p3[i]);
            CHECK(std::isfinite(h));
            max_rel_pipe = std::max(max_rel_pipe, std::fabs(r - h) / std::max(16.0f, std::fabs(r)));
        }
        for (uint32_t i = 0; i < M * (N / 2u); ++i) {
            const float r = bf16_u16_to_f32(pm1[i]), g = bf16_u16_to_f32(pm2[i]);
            max_rel_h2sw = std::max(max_rel_h2sw, std::fabs(r - g) / std::max(128.0f, std::fabs(r)));
        }
        for (uint32_t i = 0; i < M * (N / 2u); ++i) {
            const float r = bf16_u16_to_f32(pm1[i]), g = bf16_u16_to_f32(pm2[i]);
            max_rel_sw = std::max(max_rel_sw, std::fabs(r - g) / std::max(128.0f, std::fabs(r)));
        }
        float max_rel_simt8 = 0.0f, max_rel_simt_sw = 0.0f, max_rel_simt_p2 = 0.0f;
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_nv_simt_m8, ceil_u(N, 16u), 1, 1, 128, 1, 1, b_h2, 6, &gp, sizeof(gp));
        stream->dispatch_threadgroups(pl_nv_simt_sw8, ceil_u(N / 2u, 16u), 1, 1, 128, 1, 1, b_sw, 5, &gp_sw, sizeof(gp_sw));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * N; ++i) {
            const float r = bf16_u16_to_f32(p1[i]), h = bf16_u16_to_f32(p3[i]);
            CHECK(std::isfinite(h));
            max_rel_simt8 = std::max(max_rel_simt8, std::fabs(r - h) / std::max(16.0f, std::fabs(r)));
        }
        for (uint32_t i = 0; i < M * (N / 2u); ++i) {
            const float r = bf16_u16_to_f32(pm1[i]), g = bf16_u16_to_f32(pm2[i]);
            CHECK(std::isfinite(g));
            max_rel_simt_sw = std::max(max_rel_simt_sw, std::fabs(r - g) / std::max(128.0f, std::fabs(r)));
        }
        GemvParams gp7_chk{7u, N, K, 0u, 1u, 1u, 2688.0f, 0u};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_nv_simt_p2_m7, ceil_u(N, 32u), 1, 1, 128, 1, 1, b_h2, 6, &gp7_chk, sizeof(gp7_chk));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < 7u * N; ++i) {
            const float r = bf16_u16_to_f32(p1[i]), h = bf16_u16_to_f32(p3[i]);
            CHECK(std::isfinite(h));
            max_rel_simt_p2 = std::max(max_rel_simt_p2, std::fabs(r - h) / std::max(16.0f, std::fabs(r)));
        }
        float max_rel_bk256 = 0.0f;
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_nv_bk256, ceil_u(N, 16u), 1, 1, 128, 1, 1, b_h2, 6, &gp, sizeof(gp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * N; ++i) {
            const float r = bf16_u16_to_f32(p1[i]), h = bf16_u16_to_f32(p3[i]);
            CHECK(std::isfinite(h));
            max_rel_bk256 = std::max(max_rel_bk256, std::fabs(r - h) / std::max(16.0f, std::fabs(r)));
        }
        std::printf("  [P6.1] NVFP4 k4=%.4g k4_h2=%.4g pipe=%.4g bn64=%.4g bn16=%.4g bk256=%.4g simt8=%.4g simt_p2=%.4g (at %u: ref=%.4f) SwiGLU(bf=%.4g, h2=%.4g, simt=%.4g)\n",
                    max_rel_gemv, max_rel_h2, max_rel_pipe, max_rel_bn64, max_rel_bn16, max_rel_bk256, max_rel_simt8, max_rel_simt_p2,
                    bad_h2, bf16_u16_to_f32(p1[bad_h2]), max_rel_sw, max_rel_h2sw, max_rel_simt_sw);
        CHECK(max_rel_gemv < 0.02f);
        CHECK(max_rel_h2 < 0.02f);
        CHECK(max_rel_pipe < 0.02f);
        CHECK(max_rel_bn64 < 0.02f);
        CHECK(max_rel_bn16 < 0.02f);
        CHECK(max_rel_bk256 < 0.02f);
        CHECK(max_rel_simt8 < 0.02f);
        CHECK(max_rel_simt_p2 < 0.02f);
        CHECK(max_rel_sw < 0.02f);
        CHECK(max_rel_h2sw < 0.02f);
        CHECK(max_rel_simt_sw < 0.02f);
        (void)pl_nv_simt_m4; (void)pl_nv_simt_m16;
    }

    // 2. FP8 Unembed (SIMT + NAX half x fp8_e4m3) exactness at edge N=200058 + subnormals + M=7/16 benchmark
    {
        const uint32_t V = 200058u, K = 2304u, M_solo = 7u, M_batch = 16u;
        MetalBuffer bx, bw_fp8, bsc_fp8, bo_simt, bo_nax, bw_fp4, bsc_fp4, bam_fp4;
        CHECK(dev->alloc_shared(M_batch * K * 2ULL, 128, &bx).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * K, 128, &bw_fp8).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * sizeof(float), 128, &bsc_fp8).ok());
        CHECK(dev->alloc_shared(uint64_t(M_batch) * V * sizeof(float), 128, &bo_simt).ok());
        CHECK(dev->alloc_shared(uint64_t(M_batch) * V * sizeof(float), 128, &bo_nax).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * (K / 2u), 128, &bw_fp4).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * (K / 16u), 128, &bsc_fp4).ok());
        CHECK(dev->alloc_shared(sizeof(float), 128, &bam_fp4).ok());

        auto* px = static_cast<uint16_t*>(bx.host_ptr);
        for (uint32_t i = 0; i < M_batch * K; ++i) {
            px[i] = f32_to_bf16_u16(((static_cast<int>(rng() % 1001) - 500) * 0.004f));
        }
        auto* pf8 = static_cast<uint8_t*>(bw_fp8.host_ptr);
        for (uint64_t i = 0; i < uint64_t(V) * K; ++i) {
            uint8_t b = static_cast<uint8_t>(rng() & 0x7Eu);
            if ((rng() & 1u) != 0u) b |= 0x80u;
            pf8[i] = b;
        }
        // Plant subnormals (0x01..0x07, 0x81..0x87) & max finite (0x7E, 0xFE) on edge row V-1!
        for (uint32_t k = 0; k < K; ++k) {
            const uint8_t pat[16] = {0x00, 0x01, 0x03, 0x07, 0x38, 0x7E, 0x80, 0x81,
                                     0x85, 0xB8, 0xFE, 0x40, 0xC0, 0x08, 0x88, 0x44};
            pf8[uint64_t(V - 1u) * K + k] = pat[k & 15u];
        }
        auto* ps8 = static_cast<float*>(bsc_fp8.host_ptr);
        for (uint32_t r = 0; r < V; ++r) ps8[r] = 0.0025f * (1.0f + 0.05f * float(r % 9));
        std::memset(bw_fp4.host_ptr, 0x33, bw_fp4.size);
        std::memset(bsc_fp4.host_ptr, 0x38, bsc_fp4.size);
        *static_cast<float*>(bam_fp4.host_ptr) = 2688.0f;

        UnembedFp8Params up{M_solo, V, K, 1u, 1u, 0u, 1.0f, 0u};
        const BufferView bf_simt[4] = {bx.view(), bw_fp8.view(), bsc_fp8.view(), bo_simt.view()};
        const BufferView bf_nax[4]  = {bx.view(), bw_fp8.view(), bsc_fp8.view(), bo_nax.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_fp8_simt, ceil_u(V, 16u), ceil_u(M_solo, 8u), 1, 128, 1, 1, bf_simt, 4, &up, sizeof(up));
        if (has_fp8_nax) {
            stream->dispatch_threadgroups(pl_fp8_nax, ceil_u(V, 32u), ceil_u(M_solo, 16u), 1, 128, 1, 1, bf_nax, 4, &up, sizeof(up));
        }
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* os = static_cast<const float*>(bo_simt.host_ptr);
        const auto* on = static_cast<const float*>(bo_nax.host_ptr);
        double max_err_simt = 0.0, max_err_nax = 0.0;
        for (uint32_t m = 0; m < M_solo; ++m) {
            for (uint32_t r : {0u, 1u, 127u, 128u, V - 2u, V - 1u}) {
                double ref = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    ref += static_cast<double>(bf16_u16_to_f32(px[m * K + k])) *
                           static_cast<double>(fp8_to_f32(pf8[uint64_t(r) * K + k]));
                }
                ref *= static_cast<double>(ps8[r]);
                max_err_simt = std::max(max_err_simt, std::fabs(ref - static_cast<double>(os[uint64_t(m) * V + r])));
                if (has_fp8_nax) {
                    max_err_nax = std::max(max_err_nax, std::fabs(ref - static_cast<double>(on[uint64_t(m) * V + r])));
                }
            }
        }
        CHECK(max_err_simt < 0.05);
        CHECK(!has_fp8_nax || max_err_nax < 0.05);

        // Microbenchmark [200058, 2304] at M=7 & M=16 (warmup + 3 timed runs)
        auto bench_1 = [&](auto&& fn) -> double {
            double best = 1e9;
            for (int rep = 0; rep < 4; ++rep) {
                CHECK(stream->begin_frame().ok());
                fn();
                uint64_t e = 0;
                CHECK(stream->commit(&e).ok());
                CHECK(stream->wait_event(e).ok());
                if (rep > 0) best = std::min(best, stream->last_gpu_duration_us());
            }
            return best;
        };
        GemvParams gp7{M_solo, V, K, 0u, 0u, 0u, 2688.0f, 0u};
        GemvParams gp16{M_batch, V, K, 0u, 0u, 0u, 2688.0f, 0u};
        const BufferView bv_fp4[6] = {bx.view(), bw_fp4.view(), bsc_fp4.view(), bam_fp4.view(), BufferView{}, bo_simt.view()};
        UnembedFp8Params up7  = {M_solo, V, K, 0u, 1u, 0u, 1.0f, 0u};
        UnembedFp8Params up16 = {M_batch, V, K, 0u, 1u, 0u, 1.0f, 0u};

        const double us_nv_nax_7  = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_nax_m16, ceil_u(V, 32u), 1, 1, 32, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_k4_7   = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_nax_k4, ceil_u(V, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_k4h2_7 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(V, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_pipe_7 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_nax_k4_h2_pipe, ceil_u(V, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_simt1_7 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_simt_m7, ceil_u(V, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_simt2_7 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_simt_p2_m7, ceil_u(V, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_bn16_7  = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(V, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_bk256_7 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_bk256, ceil_u(V, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_bn64_7 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_bn64_h2, ceil_u(V, 64u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_nv_v2_7   = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_v2_m8, ceil_u(V, 8u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp7, sizeof(gp7)); });
        const double us_fp8_simt7 = bench_1([&]() { stream->dispatch_threadgroups(pl_fp8_simt, ceil_u(V, 16u), 1, 1, 128, 1, 1, bf_simt, 4, &up7, sizeof(up7)); });
        const double us_fp8_nax7  = has_fp8_nax ? bench_1([&]() { stream->dispatch_threadgroups(pl_fp8_nax, ceil_u(V, 32u), 1, 1, 128, 1, 1, bf_nax, 4, &up7, sizeof(up7)); }) : 0.0;
        const double us_nv_k4h2_16 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(V, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp16, sizeof(gp16)); });
        const double us_nv_simt_16 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_simt_m16, ceil_u(V, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp16, sizeof(gp16)); });
        const double us_nv_bn64_16 = bench_1([&]() { stream->dispatch_threadgroups(pl_nv_bn64_h2, ceil_u(V, 64u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp16, sizeof(gp16)); });
        const double us_fp8_nax16 = has_fp8_nax ? bench_1([&]() { stream->dispatch_threadgroups(pl_fp8_nax, ceil_u(V, 32u), 1, 1, 128, 1, 1, bf_nax, 4, &up16, sizeof(up16)); }) : 0.0;

        // Also microbenchmark 3-layer shapes & Top64 vs FullQ8
        GemvParams gp_qkv{8u, 5120u, 2304u, 0u, 0u, 0u, 2688.0f, 0u};
        GemvParams gp_o{8u, 2304u, 3072u, 0u, 0u, 0u, 2688.0f, 0u};
        GemvParams gp_gu8{8u, 18432u, 2304u, 0u, 0u, 0u, 2688.0f, 0u};
        GemvParams gp_dn{8u, 2304u, 9216u, 0u, 0u, 0u, 2688.0f, 0u};
        const double us_layers_fast = bench_1([&]() {
            for (int l = 0; l < 3; ++l) {
                stream->dispatch_threadgroups(pl_nv_fast, ceil_u(5120u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_qkv, sizeof(gp_qkv));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_fast, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_o, sizeof(gp_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_fast, ceil_u(18432u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_gu8, sizeof(gp_gu8));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_fast, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_dn, sizeof(gp_dn));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        const double us_layers_k4h2 = bench_1([&]() {
            for (int l = 0; l < 3; ++l) {
                stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(5120u, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_qkv, sizeof(gp_qkv));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(2304u, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_o, sizeof(gp_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(18432u, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_gu8, sizeof(gp_gu8));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(2304u, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_dn, sizeof(gp_dn));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        Top64Params tp_bench{V, 7u, 64u, 0u};
        MetalBuffer bs1i, bs1v, bci, bcb;
        CHECK(dev->alloc_shared(7u * 64u * 64u * sizeof(int32_t), 128, &bs1i).ok());
        CHECK(dev->alloc_shared(7u * 64u * 64u * sizeof(float), 128, &bs1v).ok());
        CHECK(dev->alloc_shared(7u * 64u * sizeof(int32_t), 128, &bci).ok());
        CHECK(dev->alloc_shared(7u * 64u * sizeof(float), 128, &bcb).ok());
        {
            // Fill bo_simt with realistic random BF16 logits (adversarial for top64 sorting!)
            auto* lp_b = static_cast<uint16_t*>(bo_simt.host_ptr);
            for (uint64_t i = 0; i < 7ULL * V; ++i) {
                lp_b[i] = f32_to_bf16_u16(0.01f * static_cast<float>(static_cast<int32_t>(rng() % 4001u) - 2000));
            }
        }
        const BufferView t64_1[3] = {bo_simt.view(), bs1i.view(), bs1v.view()};
        const BufferView t64_2[4] = {bs1i.view(), bs1v.view(), bci.view(), bcb.view()};
        const double us_top64 = bench_1([&]() {
            stream->dispatch_threadgroups(pl_t64_bf16, 64u, 7u, 1u, 256, 1, 1, t64_1, 3, &tp_bench, sizeof(tp_bench));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t64_s2, 7u, 1u, 1u, 64, 1, 1, t64_2, 4, &tp_bench, sizeof(tp_bench));
        });
        const double us_top64_fast = bench_1([&]() {
            stream->dispatch_threadgroups(pl_t64_bf16, 64u, 7u, 1u, 256, 1, 1, t64_1, 3, &tp_bench, sizeof(tp_bench));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t64_s2_fast, 7u, 1u, 1u, 256, 1, 1, t64_2, 4, &tp_bench, sizeof(tp_bench));
        });
        const double us_layers_bn16 = bench_1([&]() {
            for (int l = 0; l < 3; ++l) {
                stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(5120u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_qkv, sizeof(gp_qkv));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_o, sizeof(gp_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_nax_k4_h2, ceil_u(18432u, 32u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_gu8, sizeof(gp_gu8));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_dn, sizeof(gp_dn));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });

        // Full 3L + attn(ctx=128) + norm + qk_rope + silu_mul breakdown, plus Markov 21-disp vs fused-1TG vs full_q8!
        MetalBuffer bk_kv, bv_kv, bq_rot, bml, bacc, b_rmsn, b_ctx3, b_rw5k, b_mw1, b_fw2, b_fm2, b_st0, b_st1, b_lat, b_fl, b_rc;
        MetalBuffer b_aid, b_apos, b_mk, b_did, b_dpr, b_dk, b_qps, b_qpv, b_qcum;
        CHECK(dev->alloc_shared(256u * 8u * 128u * 2ULL, 128, &bk_kv).ok());
        CHECK(dev->alloc_shared(256u * 8u * 128u * 2ULL, 128, &bv_kv).ok());
        CHECK(dev->alloc_shared(8u * 3072u * 2ULL, 128, &bq_rot).ok());
        CHECK(dev->alloc_shared(16u * 8u * 24u * 8ULL, 128, &bml).ok());
        CHECK(dev->alloc_shared(16u * 8u * 24u * 128u * 4ULL, 128, &bacc).ok());
        CHECK(dev->alloc_shared(3072u * 2ULL, 128, &b_rmsn).ok());
        CHECK(dev->alloc_shared(7u * 768u * 4ULL, 128, &b_ctx3).ok());
        CHECK(dev->alloc_shared(768u * 5120u * 2ULL, 128, &b_rw5k).ok());
        CHECK(dev->alloc_shared(1024u * 256u * 2ULL, 128, &b_mw1).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * 256ULL, 128, &b_fw2).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * 8ULL, 128, &b_fm2).ok());
        CHECK(dev->alloc_shared(256u * 2ULL, 128, &b_st0).ok());
        CHECK(dev->alloc_shared(256u * 2ULL, 128, &b_st1).ok());
        CHECK(dev->alloc_shared(256u * 2ULL, 128, &b_lat).ok());
        CHECK(dev->alloc_shared(64u * 4ULL, 128, &b_fl).ok());
        CHECK(dev->alloc_shared(4u * 4ULL, 128, &b_rc).ok());
        CHECK(dev->alloc_shared(16u * 4ULL, 128, &b_aid).ok());
        CHECK(dev->alloc_shared(16u * 4ULL, 128, &b_apos).ok());
        CHECK(dev->alloc_shared(16u * 4ULL, 128, &b_mk).ok());
        CHECK(dev->alloc_shared(7u * 4ULL, 128, &b_did).ok());
        CHECK(dev->alloc_shared(7u * 4ULL, 128, &b_dpr).ok());
        CHECK(dev->alloc_shared(16u * 4ULL, 128, &b_dk).ok());
        CHECK(dev->alloc_shared(512u * 16ULL, 128, &b_qps).ok());
        CHECK(dev->alloc_shared(512u * 4ULL, 128, &b_qpv).ok());
        CHECK(dev->alloc_shared(4ULL, 128, &b_qcum).ok());
        std::memset(b_fm2.host_ptr, 0, b_fm2.size);
        std::memset(b_ctx3.host_ptr, 0, b_ctx3.size);
        std::memset(b_rw5k.host_ptr, 0, b_rw5k.size);
        std::memset(b_mw1.host_ptr, 0, b_mw1.size);
        std::memset(b_did.host_ptr, 0, b_did.size);
        *static_cast<int32_t*>(b_aid.host_ptr) = 5;
        *static_cast<uint32_t*>(b_apos.host_ptr) = 128u;
        *static_cast<uint32_t*>(b_mk.host_ptr) = 7u;
        for (uint32_t i = 0; i < 7u * 64u; ++i) {
            static_cast<int32_t*>(bci.host_ptr)[i] = int32_t(i & 63u);
            static_cast<float*>(bcb.host_ptr)[i] = 1.0f;
        }

        struct RmsP { uint32_t nr, dim; float eps; uint32_t p; } rmp{8u, 2304u, 1e-6f, 0u};
        struct QkP { uint32_t ap, bs, kc, ring; float th, eps; uint32_t p0, p1; } qkp{128u, 8u, 256u, 1u, 1e6f, 1e-6f, 0u, 0u};
        struct BlkP { uint32_t ap, bs, kc, loc, ring, ns, p0, p1; } blkp{128u, 8u, 256u, 0u, 1u, 2u, 0u, 0u};
        struct SiluP2 { uint32_t r, i, p0, p1; } smp2{8u, 9216u, 0u, 0u};
        const BufferView bv_norm[3] = {bx.view(), b_rmsn.view(), bx.view()};
        const BufferView bv_qk[6]   = {bo_simt.view(), b_rmsn.view(), b_rmsn.view(), bq_rot.view(), bk_kv.view(), bv_kv.view()};
        const BufferView bv_as[6]   = {bq_rot.view(), bk_kv.view(), bv_kv.view(), bo_simt.view(), bml.view(), bacc.view()};
        const BufferView bv_ar[3]   = {bml.view(), bacc.view(), bo_simt.view()};
        const BufferView bv_sm[2]   = {bo_simt.view(), bx.view()};

        GemvParams gp_gu8_sw{8u, 9216u, 2304u, 0u, 0u, 0u, 2688.0f, 0u};
        const BufferView bv_sw_fp4[5] = {bx.view(), bw_fp4.view(), bsc_fp4.view(), bam_fp4.view(), bx.view()};
        const double us_3l_full_k4h2 = bench_1([&]() {
            for (int l = 0; l < 3; ++l) {
                stream->dispatch_threadgroups(pl_rms, 8u, 1u, 1u, 256, 1, 1, bv_norm, 3, &rmp, sizeof(rmp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(5120u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_qkv, sizeof(gp_qkv));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_qk, 8u, 32u, 1u, 32, 1, 1, bv_qk, 6, &qkp, sizeof(qkp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_blk_split, 1u, 8u, 1u, 256, 1, 1, bv_as, 6, &blkp, sizeof(blkp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_o, sizeof(gp_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_rms, 8u, 1u, 1u, 256, 1, 1, bv_norm, 3, &rmp, sizeof(rmp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_h2_sw, ceil_u(9216u, 32u), 1, 1, 128, 1, 1, bv_sw_fp4, 5, &gp_gu8_sw, sizeof(gp_gu8_sw));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_bn16_h2, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_dn, sizeof(gp_dn));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        const double us_3l_full_simt = bench_1([&]() {
            for (int l = 0; l < 3; ++l) {
                stream->dispatch_threadgroups(pl_rms, 8u, 1u, 1u, 256, 1, 1, bv_norm, 3, &rmp, sizeof(rmp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_simt_m8, ceil_u(5120u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_qkv, sizeof(gp_qkv));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_qk, 8u, 32u, 1u, 32, 1, 1, bv_qk, 6, &qkp, sizeof(qkp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_blk_split, 1u, 8u, 1u, 256, 1, 1, bv_as, 6, &blkp, sizeof(blkp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_simt_m8, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_o, sizeof(gp_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_rms, 8u, 1u, 1u, 256, 1, 1, bv_norm, 3, &rmp, sizeof(rmp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_simt_sw8, ceil_u(9216u, 16u), 1, 1, 128, 1, 1, bv_sw_fp4, 5, &gp_gu8_sw, sizeof(gp_gu8_sw));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_simt_m8, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_dn, sizeof(gp_dn));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        const double us_layers_simt = bench_1([&]() {
            for (int l = 0; l < 3; ++l) {
                stream->dispatch_threadgroups(pl_nv_simt_m8, ceil_u(5120u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_qkv, sizeof(gp_qkv));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_simt_m8, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_o, sizeof(gp_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_simt_sw8, ceil_u(9216u, 16u), 1, 1, 128, 1, 1, bv_sw_fp4, 5, &gp_gu8_sw, sizeof(gp_gu8_sw));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_simt_m8, ceil_u(2304u, 16u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_dn, sizeof(gp_dn));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        (void)bv_ar; (void)pl_blk_red; (void)us_nv_pipe_7; (void)smp2; (void)bv_sm;

        const double us_mk_fused = bench_1([&]() {
            MarkovRolloutParams mp{V, 7u, 256u, 5120u, 7u, 7u, 1u, 2u, kTokEos, 128u, 0u, 30.0f, 0.0f, 0.0f, 0.0f, 0u};
            const BufferView mb[13] = {b_ctx3.view(), b_rw5k.view(), b_mw1.view(), b_aid.view(), b_apos.view(), b_mk.view(),
                                       bci.view(), bcb.view(), bo_simt.view(), b_fm2.view(), b_did.view(), b_dpr.view(), b_dk.view()};
            stream->dispatch_threadgroups(pl_mk_fused, 1, 1, 1, 256, 1, 1, mb, 13, &mp, sizeof(mp));
        });

        struct RnnP2 { uint32_t s, r, c, p; };
        struct FoldP2 { uint32_t s, r; float cap; uint32_t p; };
        struct PickP2 { uint32_t s, ap; float cut, tau, temp; uint32_t slo, shi; int32_t eos; };
        const double us_mk_top64_21 = bench_1([&]() {
            for (uint32_t s = 0u; s < 7u; ++s) {
                RnnP2 rp{s, 256u, 5120u, 0u};
                const BufferView rb[9] = {b_ctx3.view(), b_rw5k.view(), b_mw1.view(), b_aid.view(), b_did.view(), b_dk.view(),
                                          (s & 1u) ? b_st1.view() : b_st0.view(), ((s + 1u) & 1u) ? b_st1.view() : b_st0.view(), b_lat.view()};
                stream->dispatch_threadgroups(pl_mk_rnn_par, 64, 1, 1, 128, 1, 1, rb, 9, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                FoldP2 fp{s, 256u, 30.0f, 0u};
                const BufferView fb[6] = {bci.view(), bcb.view(), b_lat.view(), bo_simt.view(), b_fm2.view(), b_fl.view()};
                stream->dispatch_threadgroups(pl_mk_fold, 64, 1, 1, 32, 1, 1, fb, 6, &fp, sizeof(fp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                PickP2 kp{s, 128u, 0.0f, 0.0f, 0.0f, 1u, 2u, kTokEos};
                const BufferView pb[6] = {bci.view(), b_fl.view(), b_did.view(), b_dpr.view(), b_dk.view(), b_rc.view()};
                stream->dispatch_threadgroups(pl_mk_pick, 1, 1, 1, 64, 1, 1, pb, 6, &kp, sizeof(kp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });

        const double us_layers_bn64 = bench_1([&]() {
            for (int l = 0; l < 3; ++l) {
                stream->dispatch_threadgroups(pl_nv_bn64_h2, ceil_u(5120u, 64u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_qkv, sizeof(gp_qkv));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_v2_m8, ceil_u(2304u, 8u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_o, sizeof(gp_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_bn64_h2, ceil_u(18432u, 64u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_gu8, sizeof(gp_gu8));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nv_v2_m8, ceil_u(2304u, 8u), 1, 1, 128, 1, 1, bv_fp4, 6, &gp_dn, sizeof(gp_dn));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        struct FoldPickP2 {
            uint32_t s, r, sk, os, ap0, slo, shi;
            int32_t  eos;
            uint32_t fl;
            float    cap, cut, tau, temp;
            uint32_t p0, p1, p2;
        };
        const double us_mk_top64_14 = bench_1([&]() {
            for (uint32_t s = 0u; s < 7u; ++s) {
                RnnP2 rp{s, 256u, 5120u, 0u};
                const BufferView rb[9] = {b_ctx3.view(), b_rw5k.view(), b_mw1.view(), b_aid.view(), b_did.view(), b_dk.view(),
                                          (s & 1u) ? b_st1.view() : b_st0.view(), ((s + 1u) & 1u) ? b_st1.view() : b_st0.view(), b_lat.view()};
                stream->dispatch_threadgroups(pl_mk_rnn_par, 64, 1, 1, 128, 1, 1, rb, 9, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                FoldPickP2 fpp{s, 256u, 7u, 7u, 128u, 1u, 2u, kTokEos, 0u, 30.0f, 0.0f, 0.0f, 0.0f, 0u, 0u, 0u};
                const BufferView fpb[11] = {bci.view(), bcb.view(), b_lat.view(), bo_simt.view(), b_fm2.view(),
                                            b_apos.view(), b_mk.view(), b_did.view(), b_dpr.view(), b_dk.view(), b_rc.view()};
                stream->dispatch_threadgroups(pl_mk_fp, 1, 1, 1, 256, 1, 1, fpb, 11, &fpp, sizeof(fpp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });

        struct Q8P2 { uint32_t V, step, R, nc; float cap, cut, tau, temp; uint32_t ap, slo, shi; int32_t eos; };
        const double us_mk_q8 = bench_1([&]() {
            for (uint32_t s = 0u; s < 7u; ++s) {
                RnnP2 rp{s, 256u, 5120u, 0u};
                const BufferView rb[9] = {b_ctx3.view(), b_rw5k.view(), b_mw1.view(), b_aid.view(), b_did.view(), b_dk.view(),
                                          (s & 1u) ? b_st1.view() : b_st0.view(), ((s + 1u) & 1u) ? b_st1.view() : b_st0.view(), b_lat.view()};
                stream->dispatch_threadgroups(pl_mk_rnn_par, 64, 1, 1, 128, 1, 1, rb, 9, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                Q8P2 qp{V, s, 256u, 512u, 30.0f, 0.0f, 0.0f, 0.0f, 128u, 1u, 2u, kTokEos};
                const BufferView qb1[7] = {bo_simt.view(), b_lat.view(), b_fw2.view(), b_fm2.view(), b_dk.view(), b_qps.view(), b_qpv.view()};
                const BufferView qb2[6] = {b_qps.view(), b_qpv.view(), b_did.view(), b_dpr.view(), b_dk.view(), b_qcum.view()};
                stream->dispatch_threadgroups(pl_q8_s1, 512, 1, 1, 256, 1, 1, qb1, 7, &qp, sizeof(qp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_q8_s2, 1, 1, 1, 256, 1, 1, qb2, 6, &qp, sizeof(qp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });

        (void)pl_nv_v2_m16; (void)pl_swiglu_m8; (void)pl_t64_s1_f32; (void)pl_mk_pre_ctx;

        std::printf("  [P6.2] FP8 err(simt=%.4g, nax=%.4g) | [200k,2304] M=7: m16=%.1fus k4=%.1fus k4_h2=%.1fus bn16=%.1fus bk256=%.1fus simt1=%.1fus simt2=%.1fus bn64=%.1fus v2=%.1fus fp8_simt=%.1fus nax=%.1fus | M=16: k4_h2=%.1fus simt16=%.1fus bn64=%.1fus fp8=%.1fus\n",
                    max_err_simt, max_err_nax, us_nv_nax_7, us_nv_k4_7, us_nv_k4h2_7, us_nv_bn16_7, us_nv_bk256_7, us_nv_simt1_7, us_nv_simt2_7, us_nv_bn64_7, us_nv_v2_7, us_fp8_simt7, us_fp8_nax7, us_nv_k4h2_16, us_nv_simt_16, us_nv_bn64_16, us_fp8_nax16);
        std::printf("  [P6.2b] 3L_GEMV: fast=%.1fus k4_h2=%.1fus bn16=%.1fus simt_sw=%.1fus mix=%.1fus | 3L_FULL(nax=%.1fus, simt=%.1fus) | top64(ref=%.1fus, fast=%.1fus) | mk_fused=%.1fus mk_21=%.1fus mk_14=%.1fus mk_q8=%.1fus\n",
                    us_layers_fast, us_layers_k4h2, us_layers_bn16, us_layers_simt, us_layers_bn64, us_3l_full_k4h2, us_3l_full_simt, us_top64, us_top64_fast, us_mk_fused, us_mk_top64_21, us_mk_top64_14, us_mk_q8);
    }

    // 3. Fused Markov Rollout (B=1, max_k=7) parity vs 3-kernel reference (T=0 and T=1.0)
    {
        const uint32_t V = 200058u, K_max = 7u, R = 256u, RC = 5120u;
        MetalBuffer b_ctx, b_rw, b_w1, b_aid, b_apos, b_mk, b_cids, b_cbase, b_fw, b_fb;
        MetalBuffer b_st, b_lat, b_fl, b_rc, b_out_id1, b_out_pr1, b_out_k1, b_out_id2, b_out_pr2, b_out_k2;
        CHECK(dev->alloc_shared(K_max * 3u * R * sizeof(float), 128, &b_ctx).ok());
        CHECK(dev->alloc_shared(3u * R * RC * 2ULL, 128, &b_rw).ok());
        CHECK(dev->alloc_shared(V * R * 2ULL, 128, &b_w1).ok());
        CHECK(dev->alloc_shared(16 * sizeof(int32_t), 128, &b_aid).ok());
        CHECK(dev->alloc_shared(16 * sizeof(uint32_t), 128, &b_apos).ok());
        CHECK(dev->alloc_shared(16 * sizeof(uint32_t), 128, &b_mk).ok());
        CHECK(dev->alloc_shared(K_max * 64u * sizeof(int32_t), 128, &b_cids).ok());
        CHECK(dev->alloc_shared(K_max * 64u * sizeof(float), 128, &b_cbase).ok());
        CHECK(dev->alloc_shared(V * R * 2ULL, 128, &b_fw).ok());
        CHECK(dev->alloc_shared(V * sizeof(float), 128, &b_fb).ok());
        CHECK(dev->alloc_shared(R * 2ULL, 128, &b_st).ok());
        CHECK(dev->alloc_shared(R * 2ULL, 128, &b_lat).ok());
        CHECK(dev->alloc_shared(64u * sizeof(float), 128, &b_fl).ok());
        CHECK(dev->alloc_shared(4u * sizeof(float), 128, &b_rc).ok());
        CHECK(dev->alloc_shared(K_max * sizeof(int32_t), 128, &b_out_id1).ok());
        CHECK(dev->alloc_shared(K_max * sizeof(float), 128, &b_out_pr1).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &b_out_k1).ok());
        CHECK(dev->alloc_shared(K_max * sizeof(int32_t), 128, &b_out_id2).ok());
        CHECK(dev->alloc_shared(K_max * sizeof(float), 128, &b_out_pr2).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &b_out_k2).ok());

        for (size_t i = 0; i < K_max * 3u * R; ++i) static_cast<float*>(b_ctx.host_ptr)[i] = 0.05f * float((int(rng() % 21) - 10));
        auto* rw_p = static_cast<uint16_t*>(b_rw.host_ptr);
        for (uint32_t r = 0; r < 3u * R; ++r)
            for (uint32_t c = 0; c < 512u; ++c) rw_p[r * RC + c] = f32_to_bf16_u16(0.01f * float((int(rng() % 11) - 5)));
        auto* w1_p = static_cast<uint16_t*>(b_w1.host_ptr);
        auto* fw_p = static_cast<uint16_t*>(b_fw.host_ptr);
        auto* fb_p = static_cast<float*>(b_fb.host_ptr);
        for (uint32_t i = 0; i < 1024u * R; ++i) {
            w1_p[i] = f32_to_bf16_u16(0.02f * float((int(rng() % 9) - 4)));
            fw_p[i] = f32_to_bf16_u16(0.02f * float((int(rng() % 9) - 4)));
        }
        for (uint32_t i = 0; i < 1024u; ++i) fb_p[i] = 0.1f * float(static_cast<int>(i % 7u) - 3);
        auto* ci_p = static_cast<int32_t*>(b_cids.host_ptr);
        auto* cb_p = static_cast<float*>(b_cbase.host_ptr);
        for (uint32_t s = 0; s < K_max; ++s) {
            for (uint32_t j = 0; j < 64u; ++j) {
                ci_p[s * 64u + j] = static_cast<int32_t>(100u + j * 3u);
                cb_p[s * 64u + j] = (j == (s % 8u)) ? 12.0f : (-2.0f + 0.1f * float(j));
            }
        }
        *static_cast<int32_t*>(b_aid.host_ptr) = 42;

        for (float temp : {0.0f, 1.0f}) {
            struct RnnP { uint32_t step, rank, cols, pad; };
            struct FoldP { uint32_t step, rank; float cap; uint32_t pad; };
            struct PickP { uint32_t step, apos; float cut, tau, temp; uint32_t slo, shi; int32_t eos; };
            CHECK(stream->begin_frame().ok());
            for (uint32_t s = 0; s < K_max; ++s) {
                RnnP rp{s, R, RC, 0u};
                const BufferView rb[7] = {b_ctx.view(), b_rw.view(), b_w1.view(), b_aid.view(), b_out_id1.view(), b_st.view(), b_lat.view()};
                stream->dispatch_threadgroups(pl_mk_rnn, 1, 1, 1, R, 1, 1, rb, 7, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                FoldP fp{s, R, kFinalLogitSoftcap, 0u};
                const BufferView fbv[6] = {b_cids.view(), b_cbase.view(), b_lat.view(), b_fw.view(), b_fb.view(), b_fl.view()};
                stream->dispatch_threadgroups(pl_mk_fold, 64, 1, 1, 32, 1, 1, fbv, 6, &fp, sizeof(fp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                PickP kp{s, 77u, 0.25f, 0.0f, temp, 0x1234u, 0x5678u, kTokEos};
                const BufferView pb[6] = {b_cids.view(), b_fl.view(), b_out_id1.view(), b_out_pr1.view(), b_out_k1.view(), b_rc.view()};
                stream->dispatch_threadgroups(pl_mk_pick, 1, 1, 1, 64, 1, 1, pb, 6, &kp, sizeof(kp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            MarkovRolloutParams mp{V, K_max, R, RC, K_max, K_max, 0x1234u, 0x5678u, kTokEos, 77u, 0u, kFinalLogitSoftcap, 0.25f, 0.0f, temp, 0u};
            const BufferView mb[13] = {b_ctx.view(), b_rw.view(), b_w1.view(), b_aid.view(), b_apos.view(), b_mk.view(),
                                       b_cids.view(), b_cbase.view(), b_fw.view(), b_fb.view(), b_out_id2.view(), b_out_pr2.view(), b_out_k2.view()};
            stream->dispatch_threadgroups(pl_mk_fused, 1, 1, 1, 256, 1, 1, mb, 13, &mp, sizeof(mp));
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const uint32_t k1 = *static_cast<const uint32_t*>(b_out_k1.host_ptr);
            const uint32_t k2 = *static_cast<const uint32_t*>(b_out_k2.host_ptr);
            const auto* id1 = static_cast<const int32_t*>(b_out_id1.host_ptr);
            const auto* id2 = static_cast<const int32_t*>(b_out_id2.host_ptr);
            const auto* pr1 = static_cast<const float*>(b_out_pr1.host_ptr);
            const auto* fl0 = static_cast<const float*>(b_fl.host_ptr);
            const auto* rc0 = static_cast<const float*>(b_rc.host_ptr);
            std::printf("  [P6.3 dbg temp=%.1f] k1=%u k2=%u id1=%d,%d pr1=%.4f fl0=%.4f,%.4f rc0=%.4f id2=%d,%d\n",
                        temp, k1, k2, id1[0], id1[1], pr1[0], fl0[0], fl0[1], rc0[0], id2[0], id2[1]);
            CHECK(k1 == k2 && k1 > 0u);
            for (uint32_t s = 0; s < k1; ++s) {
                CHECK(id1[s] == id2[s]);
            }

            // Also verify 14-dispatch (rnn_par + fold_pick) exact parity vs 21-dispatch ref
            MetalBuffer b_st1;
            CHECK(dev->alloc_shared(R * 2ULL, 128, &b_st1).ok());
            struct FoldPickP3 {
                uint32_t s, r, sk, os, ap0, slo, shi;
                int32_t  eos;
                uint32_t fl;
                float    cap, cut, tau, temp;
                uint32_t p0, p1, p2;
            };
            std::memset(b_out_id2.host_ptr, 0, b_out_id2.size);
            *static_cast<uint32_t*>(b_out_k2.host_ptr) = 0u;
            CHECK(stream->begin_frame().ok());
            for (uint32_t s = 0u; s < K_max; ++s) {
                RnnP rp{s, R, RC, 0u};
                const BufferView rb[9] = {b_ctx.view(), b_rw.view(), b_w1.view(), b_aid.view(), b_out_id2.view(), b_out_k2.view(),
                                          (s & 1u) ? b_st1.view() : b_st.view(), ((s + 1u) & 1u) ? b_st1.view() : b_st.view(), b_lat.view()};
                stream->dispatch_threadgroups(pl_mk_rnn_par, 64, 1, 1, 128, 1, 1, rb, 9, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                FoldPickP3 fpp{s, R, K_max, K_max, 77u, 0x1234u, 0x5678u, kTokEos, 0u, kFinalLogitSoftcap, 0.25f, 0.0f, temp, 0u, 0u, 0u};
                const BufferView fpb[11] = {b_cids.view(), b_cbase.view(), b_lat.view(), b_fw.view(), b_fb.view(),
                                            b_apos.view(), b_mk.view(), b_out_id2.view(), b_out_pr2.view(), b_out_k2.view(), b_rc.view()};
                stream->dispatch_threadgroups(pl_mk_fp, 1, 1, 1, 256, 1, 1, fpb, 11, &fpp, sizeof(fpp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const uint32_t k3 = *static_cast<const uint32_t*>(b_out_k2.host_ptr);
            CHECK(k3 == k1);
            for (uint32_t s = 0u; s < k1; ++s) {
                CHECK(id2[s] == id1[s]);
            }
        }
        // Also test dspark_base_top64_stage1_bf16 + stage2 on BOTH constant+planted AND random logits!
        {
            MetalBuffer b_bl, b_s1i, b_s1v, b_ci, b_cb;
            CHECK(dev->alloc_shared(V * 2ULL, 128, &b_bl).ok());
            CHECK(dev->alloc_shared(64u * 64u * sizeof(int32_t), 128, &b_s1i).ok());
            CHECK(dev->alloc_shared(64u * 64u * sizeof(float), 128, &b_s1v).ok());
            CHECK(dev->alloc_shared(64u * sizeof(int32_t), 128, &b_ci).ok());
            CHECK(dev->alloc_shared(64u * sizeof(float), 128, &b_cb).ok());
            auto* blp = static_cast<uint16_t*>(b_bl.host_ptr);
            for (uint32_t i = 0; i < V; ++i) blp[i] = f32_to_bf16_u16(-4.0f);
            for (uint32_t j = 0; j < 64u; ++j) blp[j * 3000u + 7u] = f32_to_bf16_u16(10.0f + float(j));
            Top64Params tp{V, 1u, 64u, 0u};
            const BufferView bv1[3] = {b_bl.view(), b_s1i.view(), b_s1v.view()};
            const BufferView bv2[4] = {b_s1i.view(), b_s1v.view(), b_ci.view(), b_cb.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_t64_bf16, 64, 1, 1, 256, 1, 1, bv1, 3, &tp, sizeof(tp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t64_s2, 1, 1, 1, 64, 1, 1, bv2, 4, &tp, sizeof(tp));
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* out_i = static_cast<const int32_t*>(b_ci.host_ptr);
            for (uint32_t j = 0; j < 64u; ++j) {
                CHECK(out_i[j] == static_cast<int32_t>((63u - j) * 3000u + 7u));
            }

            // Adversarial random logits stress test across full [0..V)
            std::vector<std::pair<float, int32_t>> cpu_cands;
            cpu_cands.reserve(V);
            for (uint32_t i = 0; i < V; ++i) {
                const float rval = ((static_cast<int>(rng() % 4001) - 2000) * 0.01f);
                blp[i] = f32_to_bf16_u16(rval);
                cpu_cands.emplace_back(bf16_u16_to_f32(blp[i]), -static_cast<int32_t>(i));
            }
            std::partial_sort(cpu_cands.begin(), cpu_cands.begin() + 64, cpu_cands.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
                              });
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_t64_bf16, 64, 1, 1, 256, 1, 1, bv1, 3, &tp, sizeof(tp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t64_s2_fast, 1, 1, 1, 256, 1, 1, bv2, 4, &tp, sizeof(tp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            for (uint32_t j = 0; j < 64u; ++j) {
                CHECK(out_i[j] == -cpu_cands[j].second);
            }
            // Adversarial all-constant tie-break test (>128 exact float ties at stage2)
            for (uint32_t i = 0; i < V; ++i) blp[i] = f32_to_bf16_u16(1.5f);
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_t64_bf16, 64, 1, 1, 256, 1, 1, bv1, 3, &tp, sizeof(tp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t64_s2_fast, 1, 1, 1, 256, 1, 1, bv2, 4, &tp, sizeof(tp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            for (uint32_t j = 0; j < 64u; ++j) {
                CHECK(out_i[j] == static_cast<int32_t>(j));
            }
        }
        std::printf("  [P6.3] Fused Markov rollout matches 21-dispatch ref at T=0 & T=1.0 + BF16 Top-64 exact!\n");
    }

    // [P6.4] Batched Speculative Verify (`dynamo_samp_verify_and_emit_batch`) +
    //        Batched Multi-Stream Markov Rollout (`dspark_markov_rnn_par_batch` + `fold_pick`, B=3 vs solo)
    {
        // (a) Verify batch emit kernel B=4, R_tot=14 (`row_counts={4,3,5,2}`)
        {
            struct SampVBatchP {
                uint32_t row_offset[16];
                uint32_t row_count[16];
                uint32_t pos0[16];
                uint32_t num_streams;
                uint32_t ignore_eos_mask;
                int32_t  eos_token_id;
                uint32_t pad0;
            };
            MetalBuffer b_samp, b_draft, b_slots;
            CHECK(dev->alloc_shared(16u * sizeof(int32_t), 128, &b_samp).ok());
            CHECK(dev->alloc_shared(16u * sizeof(int32_t), 128, &b_draft).ok());
            CHECK(dev->alloc_shared(4u * sizeof(TokenFeedbackSlot), 128, &b_slots).ok());
            auto* sp = static_cast<int32_t*>(b_samp.host_ptr);
            auto* dp = static_cast<int32_t*>(b_draft.host_ptr);
            std::memset(sp, 0, 16u * sizeof(int32_t));
            std::memset(dp, 0, 16u * sizeof(int32_t));

            SampVBatchP vp{};
            vp.num_streams     = 4u;
            vp.ignore_eos_mask = (1u << 1); // ignore EOS on stream 1 only
            vp.eos_token_id    = static_cast<int32_t>(kTokEos);
            const uint32_t ro[4] = {0u, 4u, 7u, 12u};
            const uint32_t rc[4] = {4u, 3u, 5u, 2u};
            for (uint32_t b = 0; b < 4u; ++b) {
                vp.row_offset[b] = ro[b];
                vp.row_count[b]  = rc[b];
                vp.pos0[b]       = 100u + b * 10u;
            }
            // Stream 0 (rc=4, k=3): accepts 2, bonus misses at idx 2 -> emits 3: [11, 12, 99]
            dp[0] = 11; dp[1] = 12; dp[2] = 13;
            sp[0] = 11; sp[1] = 12; sp[2] = 99; sp[3] = 100;
            // Stream 1 (rc=3, k=2, ignore_eos=1): accepts all 2, bonus is EOS -> keeps EOS, emits 3: [21, 22, EOS]
            dp[4] = 21; dp[5] = 22;
            sp[4] = 21; sp[5] = 22; sp[6] = static_cast<int32_t>(kTokEos);
            // Stream 2 (rc=5, k=4, ignore_eos=0): draft[1] is EOS -> truncates at idx 1, emits 2: [31, EOS]
            dp[7] = 31; dp[8] = static_cast<int32_t>(kTokEos); dp[9] = 33; dp[10] = 34;
            sp[7] = 31; sp[8] = static_cast<int32_t>(kTokEos); sp[9] = 33; sp[10] = 34; sp[11] = 35;
            // Stream 3 (rc=2, k=1): accepts 0 -> emits 1: [44]
            dp[12] = 41;
            sp[12] = 44; sp[13] = 45;

            const BufferView bufs[3] = {b_samp.view(), b_draft.view(), b_slots.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_samp_vbatch, 4u, 1u, 1u, 64u, 1u, 1u,
                                          bufs, 3u, &vp, sizeof(vp));
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* out = static_cast<const TokenFeedbackSlot*>(b_slots.host_ptr);
            CHECK(out[0].num_emitted == 3u && out[0].token_ids[0] == 11 && out[0].token_ids[1] == 12 && out[0].token_ids[2] == 99);
            CHECK(out[1].num_emitted == 3u && out[1].token_ids[2] == static_cast<int32_t>(kTokEos) && (out[1].flags & 1u) == 0u);
            CHECK(out[2].num_emitted == 2u && out[2].token_ids[1] == static_cast<int32_t>(kTokEos) && (out[2].flags & 1u) != 0u);
            CHECK(out[3].num_emitted == 1u && out[3].token_ids[0] == 44);
        }

        // (b) Batched B=3 Markov RNN + fold_pick parity vs 3 independent solo calls (varying max_k & early stop!)
        {
            struct RnnParBatchP { uint32_t step, rank, cols, stride_k, out_stride, B, p0, p1; };
            struct RnnParP { uint32_t step, rank, cols, p0; };
            struct FoldPickP {
                uint32_t step, rank, stride_k, out_stride, anchor_pos0, seed_lo, seed_hi;
                int32_t  eos; uint32_t flags; float softcap, cum_cut, step_tau, temperature;
            };
            constexpr uint32_t B = 3u, K = 4u, R = 256u, Cols = 5120u, V = 200058u;
            MetalBuffer bcx, brnn, bw1, banc, bpos, bmk, bci, bcb, bfw, bfb;
            MetalBuffer bid_b, bpr_b, bdk_b, br0_b, br1_b, blat_b, bcum_b;
            MetalBuffer bid_s, bpr_s, bdk_s, br0_s, br1_s, blat_s, bcum_s;
            CHECK(dev->alloc_shared(B * K * 3u * R * sizeof(float), 128, &bcx).ok());
            CHECK(dev->alloc_shared(3u * R * Cols * 2ULL, 128, &brnn).ok());
            CHECK(dev->alloc_shared(V * R * 2ULL, 128, &bw1).ok());
            CHECK(dev->alloc_shared(B * sizeof(int32_t), 128, &banc).ok());
            CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &bpos).ok());
            CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &bmk).ok());
            CHECK(dev->alloc_shared(B * K * 64u * sizeof(int32_t), 128, &bci).ok());
            CHECK(dev->alloc_shared(B * K * 64u * sizeof(float), 128, &bcb).ok());
            CHECK(dev->alloc_shared(V * R * 2ULL, 128, &bfw).ok());
            CHECK(dev->alloc_shared(V * sizeof(float), 128, &bfb).ok());

            CHECK(dev->alloc_shared(B * K * sizeof(int32_t), 128, &bid_b).ok());
            CHECK(dev->alloc_shared(B * K * sizeof(float), 128, &bpr_b).ok());
            CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &bdk_b).ok());
            CHECK(dev->alloc_shared(B * R * 2ULL, 128, &br0_b).ok());
            CHECK(dev->alloc_shared(B * R * 2ULL, 128, &br1_b).ok());
            CHECK(dev->alloc_shared(B * R * 2ULL, 128, &blat_b).ok());
            CHECK(dev->alloc_shared(B * sizeof(float), 128, &bcum_b).ok());

            CHECK(dev->alloc_shared(K * sizeof(int32_t), 128, &bid_s).ok());
            CHECK(dev->alloc_shared(K * sizeof(float), 128, &bpr_s).ok());
            CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &bdk_s).ok());
            CHECK(dev->alloc_shared(R * 2ULL, 128, &br0_s).ok());
            CHECK(dev->alloc_shared(R * 2ULL, 128, &br1_s).ok());
            CHECK(dev->alloc_shared(R * 2ULL, 128, &blat_s).ok());
            CHECK(dev->alloc_shared(sizeof(float), 128, &bcum_s).ok());

            auto* pcx = static_cast<float*>(bcx.host_ptr);
            for (uint32_t i = 0; i < B * K * 3u * R; ++i) pcx[i] = 0.01f * float(int(rng() % 21) - 10);
            auto* prnn = static_cast<uint16_t*>(brnn.host_ptr);
            for (uint32_t i = 0; i < 3u * R * 512u; ++i) {
                const uint32_t r = i / 512u;
                const uint32_t c = i % 512u;
                prnn[r * Cols + c] = f32_to_bf16_u16(0.02f * float(int(rng() % 11) - 5));
            }
            auto* pci = static_cast<int32_t*>(bci.host_ptr);
            auto* pcb = static_cast<float*>(bcb.host_ptr);
            auto* pw1 = static_cast<uint16_t*>(bw1.host_ptr);
            auto* pfw = static_cast<uint16_t*>(bfw.host_ptr);
            auto* pfb = static_cast<float*>(bfb.host_ptr);
            for (uint32_t b = 0; b < B; ++b) {
                static_cast<int32_t*>(banc.host_ptr)[b] = static_cast<int32_t>(100 + b * 77);
                static_cast<uint32_t*>(bpos.host_ptr)[b] = 50u + b * 9u;
                static_cast<uint32_t*>(bmk.host_ptr)[b]  = (b == 1u) ? 2u : K; // varied per-stream cap!
                const uint32_t anc = 100u + b * 77u;
                for (uint32_t r = 0; r < R; ++r) pw1[anc * R + r] = f32_to_bf16_u16(0.03f * float((r + b) % 7));
            }
            for (uint32_t s = 0; s < B * K; ++s) {
                for (uint32_t j = 0; j < 64u; ++j) {
                    const uint32_t vid = ((s * 67u + j * 131u) % 2000u) + 50u;
                    pci[s * 64u + j] = static_cast<int32_t>(vid);
                    pcb[s * 64u + j] = (j == 0u) ? 5.0f : (-2.0f + 0.05f * float(j));
                    pfb[vid]         = 0.1f * float(vid % 9);
                    for (uint32_t r = 0; r < R; ++r) {
                        pw1[vid * R + r] = f32_to_bf16_u16(0.02f * float((vid + r) % 5));
                        pfw[vid * R + r] = f32_to_bf16_u16(0.01f * float((vid + r) % 7));
                    }
                }
            }

            // Batched launch
            CHECK(stream->begin_frame().ok());
            for (uint32_t step = 0u; step < K; ++step) {
                RnnParBatchP rp{step, R, Cols, K, K, B, 0u, 0u};
                const BufferView rb[9] = {
                    bcx.view(), brnn.view(), bw1.view(), banc.view(),
                    bid_b.view(), bdk_b.view(),
                    (step & 1u) ? br1_b.view() : br0_b.view(),
                    (step & 1u) ? br0_b.view() : br1_b.view(),
                    blat_b.view(),
                };
                stream->dispatch_threadgroups(pl_mk_rnn_batch, 64u, B, 1u, 128u, 1u, 1u, rb, 9u, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);

                FoldPickP fp{step, R, K, K, 0u, 0u, 0u, int32_t(kTokEos), 1u, 30.0f, 0.25f, 0.0f, 0.0f};
                const BufferView fbv[11] = {
                    bci.view(), bcb.view(), blat_b.view(), bfw.view(), bfb.view(),
                    bpos.view(), bmk.view(), bid_b.view(), bpr_b.view(), bdk_b.view(), bcum_b.view(),
                };
                stream->dispatch_threadgroups(pl_mk_fp, B, 1u, 1u, 256u, 1u, 1u, fbv, 11u, &fp, sizeof(fp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            // Verify against 3 solo rollouts
            const auto* got_k   = static_cast<const uint32_t*>(bdk_b.host_ptr);
            const auto* got_ids = static_cast<const int32_t*>(bid_b.host_ptr);
            const auto* got_prs = static_cast<const float*>(bpr_b.host_ptr);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t mk_b = static_cast<const uint32_t*>(bmk.host_ptr)[b];
                const uint64_t cx_off = uint64_t(b) * K * 3u * R * sizeof(float);
                const uint64_t c_off  = uint64_t(b) * K * 64u;
                CHECK(stream->begin_frame().ok());
                for (uint32_t step = 0u; step < mk_b; ++step) {
                    RnnParP rp{step, R, Cols, 0u};
                    const BufferView rb[9] = {
                        bcx.view(cx_off, K * 3u * R * sizeof(float)), brnn.view(), bw1.view(),
                        banc.view(uint64_t(b) * sizeof(int32_t), sizeof(int32_t)),
                        bid_s.view(), bdk_s.view(),
                        (step & 1u) ? br1_s.view() : br0_s.view(),
                        (step & 1u) ? br0_s.view() : br1_s.view(),
                        blat_s.view(),
                    };
                    stream->dispatch_threadgroups(pl_mk_rnn_par, 64u, 1u, 1u, 128u, 1u, 1u, rb, 9u, &rp, sizeof(rp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);

                    FoldPickP fp{step, R, mk_b, mk_b, 50u + b * 9u, 0u, 0u, int32_t(kTokEos), 0u, 30.0f, 0.25f, 0.0f, 0.0f};
                    const BufferView fbv[11] = {
                        bci.view(c_off * sizeof(int32_t), K * 64u * sizeof(int32_t)),
                        bcb.view(c_off * sizeof(float),   K * 64u * sizeof(float)),
                        blat_s.view(), bfw.view(), bfb.view(),
                        bpos.view(), bmk.view(), bid_s.view(), bpr_s.view(), bdk_s.view(), bcum_s.view(),
                    };
                    stream->dispatch_threadgroups(pl_mk_fp, 1u, 1u, 1u, 256u, 1u, 1u, fbv, 11u, &fp, sizeof(fp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                const uint32_t ref_k = *static_cast<const uint32_t*>(bdk_s.host_ptr);
                CHECK(got_k[b] == ref_k);
                const auto* ref_ids = static_cast<const int32_t*>(bid_s.host_ptr);
                const auto* ref_prs = static_cast<const float*>(bpr_s.host_ptr);
                for (uint32_t s = 0; s < ref_k; ++s) {
                    CHECK(got_ids[b * K + s] == ref_ids[s]);
                    CHECK(std::fabs(got_prs[b * K + s] - ref_prs[s]) < 1e-6f);
                }
            }
        }
        std::printf("  [P6.4] Batched verify emit (B=4,R=14) & B=3 Markov batch rollout match solo 100%%!\n");
    }

    return 0;
}

// ============================================================================
// Test 7: Phase 5 Continuous Batching (B=4 Interleaved) & Macro-Fused R<=8 Verify
// ============================================================================
int test_continuous_batching_and_macro_r8(const std::string& tmp_dir) {
    const std::string p = tmp_dir + "/p5_batch_test.dynamo";
    const DynamoModelDims dims = ModelConfig::default_inkling2_dims();
    CHECK(write_synthetic_bundle(p, WeightTier::Native, DraftWeightTier::BF16,
                                 kFlagHasDSpark | kFlagHasFoldedMarkov, dims, true));

    // 7a. Macro-fused path accepts R=5, R=8 and safely falls back to modular at R=9
    {
        EngineConfig ecfg{};
        ecfg.prefill_chunk      = 32;
        ecfg.busy_chunk         = 32;
        ecfg.max_num_seqs       = 4;
        ecfg.enable_macro_fused = true;
        ecfg.spec.mode          = SpecMode::Cascade;
        ecfg.spec.use_open_verify = true;

        MockMetalDevice dev;
        std::unique_ptr<DynamoWeights> weights;
        CHECK(DynamoWeights::load(p, &dev, WeightLoadOptions{}, &weights).ok());
        MockCommandStream stream;
        MockArena arena(dev, 128ULL * 1024ULL * 1024ULL);
        MockKVCacheManager kv_mgr(dev);
        RecordingKernelRegistry reg;
        InklingGraph graph(ecfg, *weights, dev, stream, reg, kv_mgr, arena);
        CHECK(graph.init().ok());

        SequenceKVState* slot = nullptr;
        CHECK(kv_mgr.acquire_slot(0, &slot).ok());
        std::vector<int32_t> toks(16, 42);
        ForwardTraceStats tr5{}, tr8{}, tr9{};
        CHECK(graph.encode_forward_48_visits(*slot, toks.data(), 5, 10, true, false, &tr5, true).ok());
        CHECK(tr5.macro_fused_visits == 48u);
        CHECK(graph.encode_forward_48_visits(*slot, toks.data(), 8, 15, true, false, &tr8, true).ok());
        CHECK(tr8.macro_fused_visits == 48u);
        CHECK(graph.encode_forward_48_visits(*slot, toks.data(), 9, 23, true, false, &tr9, true).ok());
        CHECK(tr9.macro_fused_visits == 0u);
    }

    // 7b. True continuous batching (4 concurrent requests + pre-cancel) inside InklingEngine::worker_loop()
    {
        EngineConfig ecfg{};
        ecfg.model_path    = p;
        ecfg.prefill_chunk = 32;
        ecfg.busy_chunk    = 32;
        ecfg.max_num_seqs  = 4;
        ecfg.spec.mode     = SpecMode::Off;

        auto dev_uptr = std::make_unique<MockMetalDevice>();
        auto* dev_raw = dev_uptr.get();
        InklingEngine::OwnedDeps deps{};
        deps.stream = std::make_unique<MockCommandStream>();
        deps.arena  = std::make_unique<MockArena>(*dev_raw, 128ULL * 1024ULL * 1024ULL);
        deps.kv_mgr = std::make_unique<MockKVCacheManager>(*dev_raw);
        auto reg_uptr = std::make_unique<RecordingKernelRegistry>();
        auto* reg_raw = reg_uptr.get();
        deps.kernels = std::move(reg_uptr);
        CHECK(DynamoWeights::load(p, dev_raw, WeightLoadOptions{}, &deps.weights).ok());
        deps.device = std::move(dev_uptr);

        InklingEngine eng(ecfg, std::move(deps));
        CHECK(eng.start().ok());

        constexpr uint32_t kNumReqs = 4u;
        constexpr uint32_t kGenToks = 24u;
        const uint32_t prompt_lens[kNumReqs] = {320u, 64u, 64u, 64u};

        std::atomic<uint32_t> done_cnt{0};
        std::vector<std::vector<int32_t>> outputs(kNumReqs);
        std::vector<FinishReason> reasons(kNumReqs, FinishReason::None);
        std::mutex out_mu;

        for (uint32_t i = 0; i < kNumReqs; ++i) {
            GenerationRequest req{};
            req.request_id = 100u + i;
            req.prompt_tokens.resize(prompt_lens[i]);
            for (uint32_t j = 0; j < prompt_lens[i]; ++j) {
                req.prompt_tokens[j] = static_cast<int32_t>(1000u + i * 500u + j);
            }
            req.sampling.temperature = 0.0f;
            req.sampling.max_tokens  = kGenToks;
            CHECK(eng.submit(req, [&, i](const TokenStreamEvent& ev) {
                std::lock_guard<std::mutex> lk(out_mu);
                for (int32_t t : ev.token_ids) outputs[i].push_back(t);
                if (ev.finish_reason != FinishReason::None) {
                    reasons[i] = ev.finish_reason;
                    done_cnt.fetch_add(1u, std::memory_order_release);
                }
            }).ok());
        }

        while (done_cnt.load(std::memory_order_acquire) < kNumReqs) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        for (uint32_t i = 0; i < kNumReqs; ++i) {
            CHECK(reasons[i] == FinishReason::Length);
            CHECK(outputs[i].size() == kGenToks);
            for (int32_t t : outputs[i]) CHECK(t == reg_raw->next_greedy_token);
        }
        CHECK(reg_raw->max_lm_head_rows >= 2u); // Proves multi-sequence continuous batching ran!

        // Verify cancel_flag terminates cleanly and releases all slots
        std::atomic<bool> cancel_done{false};
        FinishReason cancel_reason = FinishReason::None;
        GenerationRequest creq{};
        creq.request_id    = 200u;
        creq.prompt_tokens = {1, 2, 3, 4, 5};
        creq.cancel_flag   = std::make_shared<std::atomic<bool>>(true);
        CHECK(eng.submit(creq, [&](const TokenStreamEvent& ev) {
            if (ev.finish_reason != FinishReason::None) {
                cancel_reason = ev.finish_reason;
                cancel_done.store(true, std::memory_order_release);
            }
        }).ok());
        while (!cancel_done.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(cancel_reason == FinishReason::Cancelled);

        const PrometheusSnapshot snap = eng.metrics_snapshot();
        CHECK(snap.requests_running == 0u);
        CHECK(snap.requests_waiting == 0u);
        CHECK(snap.generation_tokens_total == kNumReqs * kGenToks);
        for (const auto& sl : eng.slots_status()) {
            CHECK(!sl.is_processing);
        }
        eng.stop();
    }

    // 7c. Concurrent->solo multi-chunk prefill must keep DSpark disabled (no stale ring taps),
    //     while a true solo->solo multi-chunk prefill engages DSpark normally.
    {
        EngineConfig ecfg{};
        ecfg.model_path    = p;
        ecfg.prefill_chunk = 32;
        ecfg.busy_chunk    = 32;
        ecfg.max_num_seqs  = 4;
        ecfg.spec.mode     = SpecMode::Cascade;

        auto dev_uptr = std::make_unique<MockMetalDevice>();
        auto* dev_raw = dev_uptr.get();
        InklingEngine::OwnedDeps deps{};
        deps.stream = std::make_unique<MockCommandStream>();
        deps.arena  = std::make_unique<MockArena>(*dev_raw, 128ULL * 1024ULL * 1024ULL);
        deps.kv_mgr = std::make_unique<MockKVCacheManager>(*dev_raw);
        auto reg_uptr = std::make_unique<RecordingKernelRegistry>();
        auto* reg_raw = reg_uptr.get();
        deps.kernels = std::move(reg_uptr);
        CHECK(DynamoWeights::load(p, dev_raw, WeightLoadOptions{}, &deps.weights).ok());
        deps.device = std::move(dev_uptr);

        InklingEngine eng(ecfg, std::move(deps));
        CHECK(eng.init().ok());

        // Queue BOTH requests before starting worker_loop() so chunk 0 deterministically runs concurrently!
        // Req 0: 8 tokens, max_tokens=2 (finishes on the very next decode yield -> leaves Req 1 solo!).
        // Req 1: 128 unique tokens (chunk 0 runs concurrent w/ Req 0; chunks 1..4 run solo after Req 0 finishes).
        std::atomic<uint32_t> done{0};
        {
            GenerationRequest r0{};
            r0.request_id = 300u;
            r0.prompt_tokens.resize(8u);
            for (uint32_t j = 0; j < 8u; ++j) r0.prompt_tokens[j] = static_cast<int32_t>(100u + j);
            r0.sampling.temperature = 0.0f;
            r0.sampling.max_tokens  = 2u;
            CHECK(eng.submit(r0, [&](const TokenStreamEvent& ev) {
                if (ev.finish_reason != FinishReason::None) done.fetch_add(1u, std::memory_order_release);
            }).ok());

            GenerationRequest r1{};
            r1.request_id = 301u;
            r1.prompt_tokens.resize(128u);
            for (uint32_t j = 0; j < 128u; ++j) r1.prompt_tokens[j] = static_cast<int32_t>(2000u + j);
            r1.sampling.temperature = 0.0f;
            r1.sampling.max_tokens  = 12u;
            CHECK(eng.submit(r1, [&](const TokenStreamEvent& ev) {
                if (ev.finish_reason != FinishReason::None) done.fetch_add(1u, std::memory_order_release);
            }).ok());
        }
        CHECK(eng.start().ok());
        while (done.load(std::memory_order_acquire) < 2u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // Req 1 started concurrently with Req 0 before finishing solo: must not run DSpark on partial KV.
        CHECK(reg_raw->dspark_draft_calls == 0u);
        CHECK(reg_raw->dspark_ingest_calls == 0u);

        // Now submit a genuinely solo multi-chunk prefill (48 > 32 unique tokens) on the same engine.
        std::atomic<bool> solo_done{false};
        GenerationRequest solo_req{};
        solo_req.request_id = 302u;
        solo_req.prompt_tokens.resize(48u);
        for (uint32_t j = 0; j < 48u; ++j) solo_req.prompt_tokens[j] = static_cast<int32_t>(5000u + j);
        solo_req.sampling.temperature = 0.0f;
        solo_req.sampling.max_tokens  = 12u;
        CHECK(eng.submit(solo_req, [&](const TokenStreamEvent& ev) {
            if (ev.finish_reason != FinishReason::None) solo_done.store(true, std::memory_order_release);
        }).ok());
        while (!solo_done.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(reg_raw->dspark_ingest_calls > 0u);
        CHECK(reg_raw->dspark_draft_calls > 0u);
        eng.stop();
    }

    // 7d. Cross-sequence deferred-tap commit across prefill / eval_prompt_logprobs on another slot.
    {
        EngineConfig ecfg{};
        ecfg.prefill_chunk = 32;
        ecfg.busy_chunk    = 32;
        ecfg.max_num_seqs  = 4;
        ecfg.spec.mode     = SpecMode::Cascade;

        MockMetalDevice dev;
        std::unique_ptr<DynamoWeights> weights;
        CHECK(DynamoWeights::load(p, &dev, WeightLoadOptions{}, &weights).ok());
        MockCommandStream stream;
        MockArena arena(dev, 128ULL * 1024ULL * 1024ULL);
        MockKVCacheManager kv_mgr(dev);
        RecordingKernelRegistry reg;
        InklingGraph graph(ecfg, *weights, dev, stream, reg, kv_mgr, arena);
        CHECK(graph.init().ok());

        SequenceKVState* slotA = nullptr;
        SequenceKVState* slotB = nullptr;
        CHECK(kv_mgr.acquire_slot(0, &slotA).ok());
        CHECK(kv_mgr.acquire_slot(1, &slotB).ok());

        SamplingParams sp{};
        sp.temperature = 0.0f;
        const std::vector<int32_t> pA(8, 11);
        const std::vector<int32_t> pB(8, 22);
        int32_t first_tok = 0;
        bool eos = false;
        CHECK(graph.run_prefill_step(*slotA, pA.data(), 8u, 0u, 8u, sp, BufferView{}, 0u,
                                     /*export_dspark_taps=*/true, &first_tok, &eos).ok());
        CHECK(reg.dspark_ingest_calls == 1u);

        const int32_t draft_ids[3] = {101, 101, 202};
        SpecStepOutcome out{};
        CHECK(graph.run_spec_verify_step(*slotA, first_tok, 8u, draft_ids, nullptr, 3u,
                                         sp, BufferView{}, 1u, &out, nullptr,
                                         /*defer_dspark_ingest=*/true).ok());
        CHECK(graph.has_pending_dspark_tap_for_slot(slotA));
        CHECK(reg.dspark_ingest_calls == 1u);

        // Switching to slotB prefill must flush slotA's deferred taps instead of dropping them!
        CHECK(graph.run_prefill_step(*slotB, pB.data(), 8u, 0u, 8u, sp, BufferView{}, 0u,
                                     /*export_dspark_taps=*/false, &first_tok, &eos).ok());
        CHECK(!graph.has_pending_dspark_tap_for_slot(slotA));
        CHECK(reg.dspark_ingest_calls == 2u);

        // Same across eval_prompt_logprobs on slotB while slotA holds pending taps.
        CHECK(graph.run_spec_verify_step(*slotA, out.emitted_tokens.back(), 8u + static_cast<uint32_t>(out.emitted_tokens.size()),
                                         draft_ids, nullptr, 3u, sp, BufferView{}, 4u, &out, nullptr,
                                         /*defer_dspark_ingest=*/true).ok());
        CHECK(graph.has_pending_dspark_tap_for_slot(slotA));
        PromptLogprobsResult plp{};
        CHECK(graph.eval_prompt_logprobs(*slotB, {1, 2, 3, 4}, 5u, &plp).ok());
        CHECK(!graph.has_pending_dspark_tap_for_slot(slotA));
        CHECK(reg.dspark_ingest_calls == 3u);

        // 7e. Batched spec verify across 3 slots (row_counts={4,3,5}, R_tot=12) + per-slot tap clear & flush!
        SequenceKVState* slotC = nullptr;
        CHECK(kv_mgr.acquire_slot(2, &slotC).ok());
        SequenceKVState* bslots[3] = {slotA, slotB, slotC};
        const int32_t banc[3]      = {first_tok, first_tok, first_tok};
        const uint32_t bpos[3]     = {16u, 16u, 16u};
        const int32_t bdrafts[9]   = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        const uint32_t bks[3]      = {3u, 2u, 4u};
        const SamplingParams* bsps[3] = {&sp, &sp, &sp};
        const uint32_t bgens[3]    = {4u, 4u, 4u};
        SpecStepOutcome bouts[3]{};
        CHECK(graph.run_batched_spec_verify_step(bslots, banc, bpos, bdrafts, bks, bsps, bgens, 3u,
                                                 bouts, nullptr, /*defer_dspark_ingest=*/true,
                                                 /*capture_dspark_mask=*/0x7u).ok());
        CHECK(graph.has_pending_dspark_tap_for_slot(slotA));
        CHECK(graph.has_pending_dspark_tap_for_slot(slotB));
        CHECK(graph.has_pending_dspark_tap_for_slot(slotC));
        graph.clear_pending_dspark_tap_for_slot(slotB);
        CHECK(!graph.has_pending_dspark_tap_for_slot(slotB));
        CHECK(graph.has_pending_dspark_tap_for_slot(slotA));
        CHECK(graph.has_pending_dspark_tap_for_slot(slotC));
        CHECK(graph.run_prefill_step(*slotB, pB.data(), 8u, 0u, 8u, sp, BufferView{}, 0u,
                                     /*export_dspark_taps=*/false, &first_tok, &eos).ok());
        CHECK(!graph.has_pending_dspark_tap_for_slot(slotA));
        CHECK(!graph.has_pending_dspark_tap_for_slot(slotC));
        CHECK(reg.dspark_ingest_calls == 5u);

        // 7f. [P9.2-PACKED] Packed chunked prefill sharing 48-visit MoE/Wo across 2 streams (20+24=44 rows).
        {
            EngineConfig pcfg{};
            pcfg.prefill_chunk = 64;
            pcfg.busy_chunk    = 64;
            pcfg.max_num_seqs  = 16;
            pcfg.spec.mode     = SpecMode::Cascade;
            MockMetalDevice pdev;
            std::unique_ptr<DynamoWeights> pw;
            CHECK(DynamoWeights::load(p, &pdev, WeightLoadOptions{}, &pw).ok());
            MockCommandStream pstream;
            MockArena parena(pdev, 128ULL * 1024ULL * 1024ULL);
            MockKVCacheManager pkv(pdev);
            RecordingKernelRegistry preg;
            InklingGraph pgraph(pcfg, *pw, pdev, pstream, preg, pkv, parena);
            CHECK(pgraph.init().ok());

            SequenceKVState* s0 = nullptr;
            SequenceKVState* s1 = nullptr;
            CHECK(pkv.acquire_slot(0, &s0).ok());
            CHECK(pkv.acquire_slot(1, &s1).ok());
            std::vector<int32_t> pt0(20, 77), pt1(24, 88);
            SequenceKVState* pslots[2] = {s0, s1};
            const int32_t* ptoks[2]    = {pt0.data(), pt1.data()};
            const uint32_t ptlen[2]    = {20u, 24u};
            const uint32_t ppos[2]     = {0u, 0u};
            const uint32_t pchunk[2]   = {20u, 24u};
            const SamplingParams* psps[2] = {&sp, &sp};
            const uint32_t pgens[2]    = {0u, 0u};
            const bool     pds[2]      = {true, true};
            int32_t pfirst[2]          = {0, 0};
            bool    peos[2]            = {false, false};
            ForwardTraceStats ptrace{};
            CHECK(pgraph.run_packed_prefill_step(pslots, ptoks, ptlen, ppos, pchunk, psps, pgens,
                                                 pds, 2u, pfirst, peos, &ptrace).ok());
            CHECK(preg.attn_prefill_calls == 2u * kNumVisits);
            CHECK(preg.wo_proj_calls == kNumVisits);
            CHECK(preg.moe_calls == kNumVisits);
            CHECK(preg.dspark_ingest_calls == 2u);
            CHECK(s0->seq_len == 20u && s1->seq_len == 24u);

            // 7g. [P9.2-R32] B=16, K=1 -> R=32 batched verify step fits inside R<=32 verify path!
            SequenceKVState* vslots[16]{};
            int32_t vanc[16]{};
            uint32_t vpos[16]{};
            int32_t vdrafts[16]{};
            uint32_t vks[16]{};
            const SamplingParams* vsps[16]{};
            uint32_t vgens[16]{};
            SpecStepOutcome vouts[16]{};
            for (uint32_t i = 0; i < 16u; ++i) {
                if (i == 0u)      vslots[i] = s0;
                else if (i == 1u) vslots[i] = s1;
                else              CHECK(pkv.acquire_slot(i, &vslots[i]).ok());
                CHECK(pkv.ensure_capacity(*vslots[i], 32u).ok());
                vslots[i]->seq_len = 8u;
                vanc[i]   = 100 + static_cast<int32_t>(i);
                vpos[i]   = 8u;
                vdrafts[i]= 500 + static_cast<int32_t>(i);
                vks[i]    = 1u;
                vsps[i]   = &sp;
                vgens[i]  = 1u;
            }
            preg.lm_head_calls = 0u;
            preg.max_lm_head_rows = 0u;
            preg.moe_calls = 0u;
            CHECK(pgraph.run_batched_spec_verify_step(vslots, vanc, vpos, vdrafts, vks, vsps,
                                                      vgens, 16u, vouts).ok());
            CHECK(preg.moe_calls == kNumVisits);
            CHECK(preg.lm_head_calls == 1u);
            CHECK(preg.max_lm_head_rows == 32u);
        }
    }

    std::filesystem::remove(p);
    std::cout << "[PASS] test_continuous_batching_and_macro_r8 (R<=8 macro + B=4 continuous batching)\n";
    return 0;
}

// ============================================================================
// Test 8: Phase 7 DFlash2 Metal 4 Kernels, R=13 Extended Verify & Full-Q8 Batch
// ============================================================================
int test_phase7_dflash2_and_q8_batch(const std::string& metallib_path) {
    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 16, &stream).ok());

    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t u) -> float {
        const uint32_t bits = static_cast<uint32_t>(u) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    auto ceil_u = [](uint32_t a, uint32_t b) -> uint32_t { return (a + b - 1u) / b; };
    std::mt19937 rng(202607u);

    // [P7.1] Batched Full-Vocab Q8 Markov (dspark_markov_full_q8_batch_s1/s2, B=3 vs B=1 solo)
    {
        struct Q8BatchP {
            uint32_t vocab_size, step_idx, rank, num_chunks;
            uint32_t stride_k, out_stride, B, seed_lo;
            uint32_t seed_hi;
            int32_t  eos_token_id;
            float    softcap, cum_cut, step_tau, temperature;
            uint32_t pad0, pad1;
        };
        MetalPipeline pl_s1, pl_s2;
        CHECK(dev->get_pipeline("dspark_markov_full_q8_batch_s1", &pl_s1).ok());
        CHECK(dev->get_pipeline("dspark_markov_full_q8_batch_s2", &pl_s2).ok());

        constexpr uint32_t B = 3u, K = 4u, R = 256u, V = 200058u, Chunks = 64u;
        MetalBuffer b_base, b_lat, b_fwq, b_fmeta, b_pos, b_mk, b_ps, b_pv, b_id, b_pr, b_dk, b_cum;
        MetalBuffer s_id, s_pr, s_dk, s_cum;
        CHECK(dev->alloc_shared(B * K * V * 2ULL, 128, &b_base).ok());
        CHECK(dev->alloc_shared(B * R * 2ULL, 128, &b_lat).ok());
        CHECK(dev->alloc_shared(V * R, 128, &b_fwq).ok());
        CHECK(dev->alloc_shared(V * sizeof(float) * 2ULL, 128, &b_fmeta).ok());
        CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &b_pos).ok());
        CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &b_mk).ok());
        CHECK(dev->alloc_shared(B * Chunks * sizeof(float) * 4ULL, 128, &b_ps).ok());
        CHECK(dev->alloc_shared(B * Chunks * sizeof(int32_t), 128, &b_pv).ok());
        CHECK(dev->alloc_shared(B * K * sizeof(int32_t), 128, &b_id).ok());
        CHECK(dev->alloc_shared(B * K * sizeof(float), 128, &b_pr).ok());
        CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &b_dk).ok());
        CHECK(dev->alloc_shared(B * sizeof(float), 128, &b_cum).ok());

        CHECK(dev->alloc_shared(K * sizeof(int32_t), 128, &s_id).ok());
        CHECK(dev->alloc_shared(K * sizeof(float), 128, &s_pr).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &s_dk).ok());
        CHECK(dev->alloc_shared(sizeof(float), 128, &s_cum).ok());

        auto* p_base  = static_cast<uint16_t*>(b_base.host_ptr);
        auto* p_lat   = static_cast<uint16_t*>(b_lat.host_ptr);
        auto* p_fwq   = static_cast<int8_t*>(b_fwq.host_ptr);
        auto* p_fmeta = static_cast<float*>(b_fmeta.host_ptr);
        for (uint32_t i = 0; i < B * K * V; ++i) p_base[i] = f32_to_bf16_u16(-2.0f + 0.001f * float(i % 97u));
        for (uint32_t b = 0; b < B; ++b) {
            static_cast<uint32_t*>(b_pos.host_ptr)[b] = 10u + b * 7u;
            static_cast<uint32_t*>(b_mk.host_ptr)[b]  = (b == 1u) ? 2u : K;
            for (uint32_t r = 0; r < R; ++r) p_lat[b * R + r] = f32_to_bf16_u16(0.04f * float(int((b + r) % 7u) - 3));
        }
        for (uint32_t v = 0; v < V; ++v) {
            p_fmeta[v * 2u + 0u] = 0.01f * float((v % 5u) + 1u);
            p_fmeta[v * 2u + 1u] = 0.05f * float(int(v % 9u) - 4);
            for (uint32_t r = 0; r < R; ++r) p_fwq[size_t(v) * R + r] = static_cast<int8_t>(int((v + r) % 23u) - 11);
        }
        // Plant distinct winners on step 0 for streams 0, 1, 2
        p_base[0 * K * V + 1234] = f32_to_bf16_u16(8.0f);
        p_base[1 * K * V + 5678] = f32_to_bf16_u16(8.5f);
        p_base[2 * K * V + 9012] = f32_to_bf16_u16(9.0f);

        CHECK(stream->begin_frame().ok());
        for (uint32_t step = 0u; step < K; ++step) {
            Q8BatchP qp{V, step, R, Chunks, K, K, B, 0x11u, 0x22u, kTokEos, 30.0f, 0.25f, 0.0f, 0.0f, 0u, 0u};
            const BufferView b1[9] = {b_base.view(), b_lat.view(), b_fwq.view(), b_fmeta.view(),
                                      b_pos.view(), b_mk.view(), b_dk.view(), b_ps.view(), b_pv.view()};
            stream->dispatch_threadgroups(pl_s1, Chunks, 1u, 1u, 256u, 1u, 1u, b1, 9u, &qp, sizeof(qp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            const BufferView b2[7] = {b_ps.view(), b_pv.view(), b_mk.view(), b_id.view(), b_pr.view(), b_dk.view(), b_cum.view()};
            stream->dispatch_threadgroups(pl_s2, B, 1u, 1u, 256u, 1u, 1u, b2, 7u, &qp, sizeof(qp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
        }
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* got_dk = static_cast<const uint32_t*>(b_dk.host_ptr);
        const auto* got_id = static_cast<const int32_t*>(b_id.host_ptr);
        const auto* got_pr = static_cast<const float*>(b_pr.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            CHECK(stream->begin_frame().ok());
            for (uint32_t step = 0u; step < K; ++step) {
                Q8BatchP qp{V, step, R, Chunks, K, K, 1u, 0x11u, 0x22u, kTokEos, 30.0f, 0.25f, 0.0f, 0.0f, 0u, 0u};
                const BufferView b1[9] = {
                    b_base.view(uint64_t(b) * K * V * 2ULL, K * V * 2ULL),
                    b_lat.view(uint64_t(b) * R * 2ULL, R * 2ULL),
                    b_fwq.view(), b_fmeta.view(),
                    b_pos.view(uint64_t(b) * sizeof(uint32_t), sizeof(uint32_t)),
                    b_mk.view(uint64_t(b) * sizeof(uint32_t), sizeof(uint32_t)),
                    s_dk.view(), b_ps.view(), b_pv.view()
                };
                stream->dispatch_threadgroups(pl_s1, Chunks, 1u, 1u, 256u, 1u, 1u, b1, 9u, &qp, sizeof(qp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView b2[7] = {
                    b_ps.view(), b_pv.view(),
                    b_mk.view(uint64_t(b) * sizeof(uint32_t), sizeof(uint32_t)),
                    s_id.view(), s_pr.view(), s_dk.view(), s_cum.view()
                };
                stream->dispatch_threadgroups(pl_s2, 1u, 1u, 1u, 256u, 1u, 1u, b2, 7u, &qp, sizeof(qp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const uint32_t rk = *static_cast<const uint32_t*>(s_dk.host_ptr);
            CHECK(got_dk[b] == rk);
            for (uint32_t s = 0; s < rk; ++s) {
                CHECK(got_id[b * K + s] == static_cast<const int32_t*>(s_id.host_ptr)[s]);
                CHECK(std::fabs(got_pr[b * K + s] - static_cast<const float*>(s_pr.host_ptr)[s]) < 1e-6f);
            }
        }
        std::printf("  [P7.1] Batched Full-Vocab Q8 Markov (B=3, step0..3) matches solo bit-for-bit!\n");
    }

    // [P7.2] DFlash2 Dynamic Conv (stream reset), INT8 vs BF16 NAX Linear & SwiGLU
    {
        struct DynConvP { uint32_t T, H, G, K_conv, branch_idx, add_residual, seq_len, pack_k; float eps; uint32_t pad0, pad1, pad2; };
        struct LinP { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };
        MetalPipeline pl_conv, pl_lin_i8, pl_lin_bf, pl_sw_i8;
        CHECK(dev->get_pipeline("dflash_dyn_conv_bf16", &pl_conv).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_int8", &pl_lin_i8).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_bf16", &pl_lin_bf).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_int8", &pl_sw_i8).ok());

        constexpr uint32_t T = 10u, SeqL = 5u, H = 128u, G = 8u, Kc = 2u, N = 64u;
        MetalBuffer b_x, b_dkp, b_bk, b_res, b_out, b_wi8, b_wbf, b_sc, b_y1, b_y2, b_wg, b_wgs, b_mid;
        CHECK(dev->alloc_shared(T * H * 2ULL, 128, &b_x).ok());
        CHECK(dev->alloc_shared(T * 2u * Kc * G * 2ULL, 128, &b_dkp).ok());
        CHECK(dev->alloc_shared(2u * Kc * H * 2ULL, 128, &b_bk).ok());
        CHECK(dev->alloc_shared(T * H * 2ULL, 128, &b_res).ok());
        CHECK(dev->alloc_shared(T * H * 2ULL, 128, &b_out).ok());
        CHECK(dev->alloc_shared(N * H, 128, &b_wi8).ok());
        CHECK(dev->alloc_shared(N * H * 2ULL, 128, &b_wbf).ok());
        CHECK(dev->alloc_shared(N * sizeof(float), 128, &b_sc).ok());
        CHECK(dev->alloc_shared(T * N * 2ULL, 128, &b_y1).ok());
        CHECK(dev->alloc_shared(T * N * 2ULL, 128, &b_y2).ok());
        CHECK(dev->alloc_shared(2u * N * H, 128, &b_wg).ok());
        CHECK(dev->alloc_shared(2u * N * sizeof(float), 128, &b_wgs).ok());
        CHECK(dev->alloc_shared(T * N * 2ULL, 128, &b_mid).ok());

        auto* px  = static_cast<uint16_t*>(b_x.host_ptr);
        auto* pdk = static_cast<uint16_t*>(b_dkp.host_ptr);
        auto* pbk = static_cast<uint16_t*>(b_bk.host_ptr);
        auto* prs = static_cast<uint16_t*>(b_res.host_ptr);
        for (uint32_t i = 0; i < T * H; ++i) {
            px[i]  = f32_to_bf16_u16(0.1f * float(int(rng() % 11) - 5));
            prs[i] = f32_to_bf16_u16(0.2f * float(int(rng() % 9) - 4));
        }
        for (uint32_t i = 0; i < T * 2u * Kc * G; ++i) pdk[i] = f32_to_bf16_u16(0.05f * float(int(rng() % 9) - 4));
        for (uint32_t i = 0; i < 2u * Kc * H; ++i) pbk[i] = f32_to_bf16_u16(0.08f * float(int(rng() % 9) - 4));

        for (uint32_t n = 0; n < N; ++n) {
            const float sc = 0.01f * float((n % 7u) + 1u);
            static_cast<float*>(b_sc.host_ptr)[n] = sc;
            for (uint32_t k = 0; k < H; ++k) {
                const int8_t qv = static_cast<int8_t>(int((n * 3u + k) % 21u) - 10);
                static_cast<int8_t*>(b_wi8.host_ptr)[n * H + k] = qv;
                static_cast<uint16_t*>(b_wbf.host_ptr)[n * H + k] = f32_to_bf16_u16(static_cast<float>(qv) * sc);
            }
        }
        for (uint32_t n = 0; n < 2u * N; ++n) {
            static_cast<float*>(b_wgs.host_ptr)[n] = 0.01f;
            for (uint32_t k = 0; k < H; ++k) {
                static_cast<int8_t*>(b_wg.host_ptr)[n * H + k] = static_cast<int8_t>(int((n + k) % 15u) - 7);
            }
        }

        DynConvP cp{T, H, G, Kc, 1u, 1u, SeqL, 0u, 1e-6f, 0u, 0u, 0u};
        const BufferView cb[5] = {b_x.view(), b_dkp.view(), b_bk.view(), b_res.view(), b_out.view()};
        LinP lp_i8{T, N, H, 1u, 0u, 0u, 0u, 0u};
        LinP lp_bf{T, N, H, 0u, 0u, 0u, 0u, 0u};
        const BufferView lb1[5] = {b_x.view(), b_wi8.view(), b_sc.view(), b_y1.view(), b_y1.view()};
        const BufferView lb2[5] = {b_x.view(), b_wbf.view(), b_sc.view(), b_y2.view(), b_y2.view()};
        const BufferView sb[4]  = {b_x.view(), b_wg.view(), b_wgs.view(), b_mid.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_conv, ceil_u(H, 64u), T, 1u, 64u, 1u, 1u, cb, 5u, &cp, sizeof(cp));
        stream->dispatch_threadgroups(pl_lin_i8, ceil_u(N, 32u), ceil_u(T, 16u), 1u, 128u, 1u, 1u, lb1, 5u, &lp_i8, sizeof(lp_i8));
        stream->dispatch_threadgroups(pl_lin_bf, ceil_u(N, 32u), ceil_u(T, 16u), 1u, 128u, 1u, 1u, lb2, 5u, &lp_bf, sizeof(lp_bf));
        stream->dispatch_threadgroups(pl_sw_i8, ceil_u(N, 32u), ceil_u(T, 16u), 1u, 128u, 1u, 1u, sb, 4u, &lp_i8, sizeof(lp_i8));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* p_cout = static_cast<const uint16_t*>(b_out.host_ptr);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t tl = t % SeqL;
            for (uint32_t c = 0; c < H; ++c) {
                const uint32_t g = c >> 4u;
                const uint32_t kp_st = 2u * Kc * G;
                float ref = bf16_u16_to_f32(pbk[1u * Kc * H + c]) * bf16_u16_to_f32(px[t * H + c])
                          + bf16_u16_to_f32(pdk[t * kp_st + Kc * G + g]) * bf16_u16_to_f32(px[t * H + c]);
                if (tl > 0u) {
                    ref += bf16_u16_to_f32(pbk[1u * Kc * H + H + c]) * bf16_u16_to_f32(px[(t - 1u) * H + c])
                         + bf16_u16_to_f32(pdk[t * kp_st + Kc * G + G + g]) * bf16_u16_to_f32(px[(t - 1u) * H + c]);
                }
                ref += bf16_u16_to_f32(prs[t * H + c]);
                CHECK(std::fabs(bf16_u16_to_f32(p_cout[t * H + c]) - bf16_u16_to_f32(f32_to_bf16_u16(ref))) <= 1e-3f);
            }
        }
        float max_nax_diff = 0.0f;
        for (uint32_t i = 0; i < T * N; ++i) {
            max_nax_diff = std::max(max_nax_diff,
                std::fabs(bf16_u16_to_f32(static_cast<const uint16_t*>(b_y1.host_ptr)[i]) -
                          bf16_u16_to_f32(static_cast<const uint16_t*>(b_y2.host_ptr)[i])));
        }
        CHECK(max_nax_diff < 0.02f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t n = 0; n < N; ++n) {
                float gv = 0.0f, uv = 0.0f;
                for (uint32_t k = 0; k < H; ++k) {
                    const float xv = bf16_u16_to_f32(px[t * H + k]);
                    gv += xv * static_cast<float>(static_cast<const int8_t*>(b_wg.host_ptr)[n * H + k]) * 0.01f;
                    uv += xv * static_cast<float>(static_cast<const int8_t*>(b_wg.host_ptr)[(N + n) * H + k]) * 0.01f;
                }
                const float ref_sw = (gv / (1.0f + std::exp(-gv))) * uv;
                const float got_sw = bf16_u16_to_f32(static_cast<const uint16_t*>(b_mid.host_ptr)[t * N + n]);
                CHECK(std::fabs(got_sw - ref_sw) < 0.02f);
            }
        }
        std::printf("  [P7.2] DFlash2 dyn_conv (stream boundary reset) & NAX int8/bf16 linear/SwiGLU exact!\n");
    }

    // [P7.3] DFlash2 QK-RoPE (theta=10000) + Ring Wrap + Non-Causal SWA-2048 Block Attention (pos0=2078, T=6)
    {
        struct QkRopeP { uint32_t M, pos0, nq, nkv, hd, rcap, has_q; float eps, theta; uint32_t p0, p1, p2; };
        struct AttnP { uint32_t T, pos0, nq, nkv, hd, rcap, win, nsp; float scale; uint32_t p0, p1, p2; };
        MetalPipeline pl_qk, pl_a1, pl_ac;
        CHECK(dev->get_pipeline("dflash_qk_rope_write_ring", &pl_qk).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_s1", &pl_a1).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_comb", &pl_ac).ok());

        constexpr uint32_t T = 6u, Pos0 = 2078u, Nq = 8u, Nkv = 2u, Hd = 128u, Rcap = 2080u, Win = 2048u;
        constexpr uint32_t Nsp = 16u;
        MetalBuffer b_qkv, b_qn, b_kn, b_qr, b_kk, b_kv, b_ml, b_acc, b_ao;
        CHECK(dev->alloc_shared(T * (Nq + 2u * Nkv) * Hd * 2ULL, 128, &b_qkv).ok());
        CHECK(dev->alloc_shared(Hd * 2ULL, 128, &b_qn).ok());
        CHECK(dev->alloc_shared(Hd * 2ULL, 128, &b_kn).ok());
        CHECK(dev->alloc_shared(T * Nq * Hd * 2ULL, 128, &b_qr).ok());
        CHECK(dev->alloc_shared(Rcap * Nkv * Hd * 2ULL, 128, &b_kk).ok());
        CHECK(dev->alloc_shared(Rcap * Nkv * Hd * 2ULL, 128, &b_kv).ok());
        CHECK(dev->alloc_shared(Nsp * Nq * T * sizeof(float) * 2ULL, 128, &b_ml).ok());
        CHECK(dev->alloc_shared(Nsp * Nq * T * Hd * sizeof(float), 128, &b_acc).ok());
        CHECK(dev->alloc_shared(T * Nq * Hd * 2ULL, 128, &b_ao).ok());

        for (uint32_t d = 0; d < Hd; ++d) {
            static_cast<uint16_t*>(b_qn.host_ptr)[d] = f32_to_bf16_u16(0.8f + 0.002f * float(d));
            static_cast<uint16_t*>(b_kn.host_ptr)[d] = f32_to_bf16_u16(0.9f + 0.001f * float(d));
        }
        auto* p_kk = static_cast<uint16_t*>(b_kk.host_ptr);
        auto* p_kv = static_cast<uint16_t*>(b_kv.host_ptr);
        for (uint32_t pos = 0u; pos < Pos0; ++pos) {
            for (uint32_t h = 0; h < Nkv * Hd; ++h) {
                p_kk[pos * Nkv * Hd + h] = f32_to_bf16_u16(0.15f * std::sin(0.011f * float(pos + h + 1u)));
                p_kv[pos * Nkv * Hd + h] = f32_to_bf16_u16(0.15f * std::cos(0.007f * float(pos * 3u + h + 1u)));
            }
        }
        auto* p_qkv = static_cast<uint16_t*>(b_qkv.host_ptr);
        for (uint32_t i = 0; i < T * (Nq + 2u * Nkv) * Hd; ++i) {
            p_qkv[i] = f32_to_bf16_u16(0.2f * float(int(rng() % 11) - 5));
        }

        QkRopeP qp{T, Pos0, Nq, Nkv, Hd, Rcap, 1u, 1e-6f, 10000.0f, 0u, 0u, 0u};
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Hd));
        AttnP ap{T, Pos0, Nq, Nkv, Hd, Rcap, Win, Nsp, attn_scale, 0u, 0u, 0u};
        const BufferView qkb[6] = {b_qkv.view(), b_qn.view(), b_kn.view(), b_qr.view(), b_kk.view(), b_kv.view()};
        const BufferView a1b[5] = {b_qr.view(), b_kk.view(), b_kv.view(), b_ml.view(), b_acc.view()};
        const BufferView acb[3] = {b_ml.view(), b_acc.view(), b_ao.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_qk, Nq + 2u * Nkv, T, 1u, Hd, 1u, 1u, qkb, 6u, &qp, sizeof(qp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_a1, Nkv, Nsp, 1u, 128u, 1u, 1u, a1b, 5u, &ap, sizeof(ap));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_ac, Nq, T, 1u, Hd, 1u, 1u, acb, 3u, &ap, sizeof(ap));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        // CPU reference over [Pos0 .. Pos0+T) with NeoX RoPE (theta=10000) & window=2048
        float max_attn_err = 0.0f;
        const auto* p_ao = static_cast<const uint16_t*>(b_ao.host_ptr);
        for (uint32_t r = 0; r < T; ++r) {
            const uint32_t q_pos = Pos0 + r;
            for (uint32_t hq = 0; hq < Nq; ++hq) {
                const uint32_t hk = hq / (Nq / Nkv);
                std::array<double, Hd> qvec{};
                double qss = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) {
                    const double v = bf16_u16_to_f32(p_qkv[(r * (Nq + 2u * Nkv) + hq) * Hd + d]);
                    qss += v * v;
                }
                const double qinv = 1.0 / std::sqrt(qss / Hd + 1e-6);
                std::array<double, Hd> qnorm{};
                for (uint32_t d = 0; d < Hd; ++d) {
                    qnorm[d] = bf16_u16_to_f32(p_qkv[(r * (Nq + 2u * Nkv) + hq) * Hd + d]) * qinv *
                               bf16_u16_to_f32(static_cast<const uint16_t*>(b_qn.host_ptr)[d]);
                }
                for (uint32_t d = 0; d < Hd; ++d) {
                    const uint32_t pair = d % (Hd / 2u);
                    const uint32_t part = (d < Hd / 2u) ? (d + Hd / 2u) : (d - Hd / 2u);
                    const double sgn = (d < Hd / 2u) ? -1.0 : 1.0;
                    const double ang = double(q_pos) * std::pow(10000.0, -2.0 * double(pair) / double(Hd));
                    qvec[d] = qnorm[d] * std::cos(ang) + sgn * qnorm[part] * std::sin(ang);
                }
                const uint32_t ctx_lo = (q_pos > (Win - 1u)) ? (q_pos - (Win - 1u)) : 0u;
                std::vector<double> scores;
                std::vector<uint32_t> kps;
                double smax = -1e30;
                for (uint32_t kp = ctx_lo; kp < Pos0 + T; ++kp) {
                    const uint32_t slot = kp % Rcap;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < Hd; ++d) {
                        dot += qvec[d] * bf16_u16_to_f32(p_kk[(slot * Nkv + hk) * Hd + d]);
                    }
                    dot *= attn_scale;
                    smax = std::max(smax, dot);
                    scores.push_back(dot);
                    kps.push_back(kp);
                }
                double lsum = 0.0;
                std::array<double, Hd> oacc{};
                for (size_t idx = 0; idx < scores.size(); ++idx) {
                    const double w = std::exp(scores[idx] - smax);
                    lsum += w;
                    const uint32_t slot = kps[idx] % Rcap;
                    for (uint32_t d = 0; d < Hd; ++d) {
                        oacc[d] += w * bf16_u16_to_f32(p_kv[(slot * Nkv + hk) * Hd + d]);
                    }
                }
                for (uint32_t d = 0; d < Hd; ++d) {
                    const float got = bf16_u16_to_f32(p_ao[(r * Nq + hq) * Hd + d]);
                    const float ref = static_cast<float>(oacc[d] / lsum);
                    max_attn_err = std::max(max_attn_err, std::fabs(got - ref));
                }
            }
        }
        CHECK(max_attn_err < 5e-3f);
        std::printf("  [P7.3] DFlash2 QK-RoPE(10k) + RingWrap + SWA-2048 BlockAttn max_err=%.5f < 5e-3!\n", max_attn_err);
    }

    // [P7.4] DFlash2 Top-16 (row_stride=201024 > vocab_size=200058) + Batched CandidateSelector (after_correction!)
    {
        struct Top16P { uint32_t vocab_size, num_rows, num_chunks, row_stride; };
        struct SelP {
            uint32_t K_draft, top_k, rank, anchor_pos, seed_lo, seed_hi;
            int32_t eos_token_id; uint32_t ignore_eos; float softcap, temperature;
            uint32_t batch_count, out_stride, anchor_pos4[4];
            float step_tau, cum_cut; uint32_t min_draft_k, pad0;
        };
        MetalPipeline pl_t1, pl_t2, pl_sel;
        CHECK(dev->get_pipeline("dflash_topk16_stage1_bf16", &pl_t1).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage2", &pl_t2).ok());
        CHECK(dev->get_pipeline("dflash_candidate_select", &pl_sel).ok());

        constexpr uint32_t B = 2u, K = 3u, M = B * K, V = 200058u, VPad = 201024u, Rank = 256u, Ch = 64u;
        MetalBuffer b_lg, b_s1i, b_s1v, b_ci, b_cb, b_hp, b_prcb, b_succb, b_anc, b_oi, b_op, b_ok;
        CHECK(dev->alloc_shared(M * VPad * 2ULL, 128, &b_lg).ok());
        CHECK(dev->alloc_shared(M * Ch * 16u * sizeof(int32_t), 128, &b_s1i).ok());
        CHECK(dev->alloc_shared(M * Ch * 16u * sizeof(float), 128, &b_s1v).ok());
        CHECK(dev->alloc_shared(M * 16u * sizeof(int32_t), 128, &b_ci).ok());
        CHECK(dev->alloc_shared(M * 16u * sizeof(float), 128, &b_cb).ok());
        CHECK(dev->alloc_shared(M * Rank * sizeof(float), 128, &b_hp).ok());
        CHECK(dev->alloc_shared(VPad * Rank * 2ULL, 128, &b_prcb).ok());
        CHECK(dev->alloc_shared(VPad * Rank * 2ULL, 128, &b_succb).ok());
        CHECK(dev->alloc_shared(B * sizeof(int32_t), 128, &b_anc).ok());
        CHECK(dev->alloc_shared(B * K * sizeof(int32_t), 128, &b_oi).ok());
        CHECK(dev->alloc_shared(B * K * sizeof(float), 128, &b_op).ok());
        CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &b_ok).ok());

        auto* p_lg = static_cast<uint16_t*>(b_lg.host_ptr);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t v = 0; v < V; ++v) p_lg[m * VPad + v] = f32_to_bf16_u16(-5.0f);
            for (uint32_t v = V; v < VPad; ++v) p_lg[m * VPad + v] = f32_to_bf16_u16(999.0f); // padded garbage must be ignored!
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t vid = 100u + (m * 37u + j * 11000u) % 190000u;
                p_lg[m * VPad + vid] = f32_to_bf16_u16(40.0f + float(j)); // > 30 softcap!
            }
        }
        auto* p_hp   = static_cast<float*>(b_hp.host_ptr);
        auto* p_pr   = static_cast<uint16_t*>(b_prcb.host_ptr);
        auto* p_succ = static_cast<uint16_t*>(b_succb.host_ptr);
        for (uint32_t m = 0; m < M * Rank; ++m) p_hp[m] = 0.05f * float((m % 5u) + 1u);
        for (uint32_t v = 0; v < V; ++v) {
            const float f0 = 0.02f * float(int(v % 7u) - 3);
            for (uint32_t r = 0; r < Rank; ++r) {
                p_pr[size_t(v) * Rank + r]   = f32_to_bf16_u16(f0);
                p_succ[size_t(v) * Rank + r] = f32_to_bf16_u16(0.03f * float(((v + r) % 9u)));
            }
        }
        static_cast<int32_t*>(b_anc.host_ptr)[0] = 55;
        static_cast<int32_t*>(b_anc.host_ptr)[1] = 88;

        Top16P tp{V, M, Ch, VPad};
        const BufferView t1b[3] = {b_lg.view(), b_s1i.view(), b_s1v.view()};
        const BufferView t2b[4] = {b_s1i.view(), b_s1v.view(), b_ci.view(), b_cb.view()};
        SelP sp{K, 16u, Rank, 10u, 0xABCDu, 0x1234u, kTokEos, 0u, 30.0f, 0.0f, B, K, {10u, 20u, 0u, 0u}, 0.0f, 0.0f, 1u, 0u};
        const BufferView sb[9] = {b_ci.view(), b_cb.view(), b_hp.view(), b_prcb.view(), b_succb.view(),
                                  b_anc.view(), b_oi.view(), b_op.view(), b_ok.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_t1, Ch, M, 1u, 256u, 1u, 1u, t1b, 3u, &tp, sizeof(tp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_t2, M, 1u, 1u, 256u, 1u, 1u, t2b, 4u, &tp, sizeof(tp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_sel, B, 1u, 1u, 256u, 1u, 1u, sb, 9u, &sp, sizeof(sp));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* p_ci = static_cast<const int32_t*>(b_ci.host_ptr);
        const auto* p_cb = static_cast<const float*>(b_cb.host_ptr);
        const auto* p_oi = static_cast<const int32_t*>(b_oi.host_ptr);
        const auto* p_ok = static_cast<const uint32_t*>(b_ok.host_ptr);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t j = 0; j < 16u; ++j) CHECK(p_ci[m * 16u + j] >= 0 && p_ci[m * 16u + j] < int32_t(V));
        }
        for (uint32_t b = 0; b < B; ++b) {
            CHECK(p_ok[b] == K);
            int32_t prev = static_cast<const int32_t*>(b_anc.host_ptr)[b];
            for (uint32_t s = 0; s < K; ++s) {
                const uint32_t row = b * K + s;
                double best_l = -1e30;
                int32_t best_v = -1;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const int32_t vid = p_ci[row * 16u + j];
                    double dt = 0.0;
                    for (uint32_t r = 0; r < Rank; ++r) {
                        dt += double(bf16_u16_to_f32(p_pr[size_t(prev) * Rank + r])) *
                              double(p_hp[row * Rank + r]) *
                              double(bf16_u16_to_f32(p_succ[size_t(vid) * Rank + r]));
                    }
                    const double sc = 30.0 * std::tanh((double(p_cb[row * 16u + j]) + dt) / 30.0);
                    if (sc > best_l || (sc == best_l && vid < best_v)) {
                        best_l = sc;
                        best_v = vid;
                    }
                }
                CHECK(p_oi[b * K + s] == best_v);
                prev = best_v;
            }
        }
        std::printf("  [P7.4] DFlash2 Top-16 (padding masked!) + Batched CandidateSelector (after_correction) exact!\n");
    }

    // [P7.5] GpuSampler Extended R=13 (K=12) Verify Emit (dynamo_samp_verify_and_emit_ext)
    {
        GpuSampler sampler;
        CHECK(sampler.init(*dev, 16u, 16u).ok());
        CHECK(sampler.has_verify_ext());

        constexpr uint32_t R = 13u, V = kVocabSizeReal;
        MetalBuffer b_log, b_dids, b_fb;
        CHECK(dev->alloc_shared(R * V * sizeof(float), 128, &b_log).ok());
        CHECK(dev->alloc_shared(R * sizeof(int32_t), 128, &b_dids).ok());
        CHECK(dev->alloc_shared(sizeof(TokenFeedbackSlot), 128, &b_fb).ok());
        auto* pl = static_cast<float*>(b_log.host_ptr);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t v = 0; v < V; ++v) pl[size_t(r) * V + v] = -4.0f;
        }
        auto* pd = static_cast<int32_t*>(b_dids.host_ptr);
        // Draft matches target on rows 0..9 (10 accepts!), rejects at r=10 -> emits 11 tokens (> 8!)
        for (uint32_t r = 0; r < R - 1u; ++r) {
            pd[r] = static_cast<int32_t>(500u + r);
            pl[size_t(r) * V + uint32_t((r < 10u) ? (500u + r) : 7777u)] = 10.0f;
        }
        pl[size_t(R - 1u) * V + 8888u] = 10.0f;

        SamplerDispatch sd{};
        sd.logits            = b_log.view();
        sd.draft_ids         = b_dids.view();
        sd.out_feedback_slot = b_fb.view();
        sd.num_rows          = R;
        sd.pos0              = 42u;
        sd.softcap           = kFinalLogitSoftcap;
        sd.is_verify_step    = true;

        CHECK(stream->begin_frame().ok());
        sampler.encode_sample_or_verify(*stream, sd);
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* fb = static_cast<const TokenFeedbackSlot*>(b_fb.host_ptr);
        const auto* ext = static_cast<const int32_t*>(sampler.verify_ext_tokens().host_ptr);
        CHECK(fb->num_emitted == 11u);
        for (uint32_t i = 0; i < 10u; ++i) CHECK(ext[i] == static_cast<int32_t>(500u + i));
        CHECK(ext[10] == 7777);
        std::printf("  [P7.5] GpuSampler extended R=13 (K=12) emitted=11 exact!\n");
    }

    // [P7.6] DFlash2 Native Metal 4 INT4 NAX Linear (incl. row_offset_w=32) & SwiGLU
    {
        struct LinP { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };
        MetalPipeline pl_lin4, pl_sw4;
        CHECK(dev->get_pipeline("dflash_linear_nax_int4", &pl_lin4).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_int4", &pl_sw4).ok());

        constexpr uint32_t M = 10u, N = 64u, RowOff = 32u, K = 128u;
        MetalBuffer b_x, b_wi4, b_sc, b_y, b_wsw4, b_swsc, b_mid;
        CHECK(dev->alloc_shared(M * K * 2ULL, 128, &b_x).ok());
        CHECK(dev->alloc_shared((RowOff + N) * (K / 2u), 128, &b_wi4).ok());
        CHECK(dev->alloc_shared((RowOff + N) * sizeof(float), 128, &b_sc).ok());
        CHECK(dev->alloc_shared(M * N * sizeof(float), 128, &b_y).ok());
        CHECK(dev->alloc_shared(2u * N * (K / 2u), 128, &b_wsw4).ok());
        CHECK(dev->alloc_shared(2u * N * sizeof(float), 128, &b_swsc).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_mid).ok());

        auto* px = static_cast<uint16_t*>(b_x.host_ptr);
        for (uint32_t i = 0; i < M * K; ++i) px[i] = f32_to_bf16_u16(0.15f * float(int(rng() % 9) - 4));
        auto* pwi4 = static_cast<uint8_t*>(b_wi4.host_ptr);
        auto* psc  = static_cast<float*>(b_sc.host_ptr);
        for (uint32_t n = 0; n < RowOff + N; ++n) {
            psc[n] = 0.02f * float((n % 5u) + 1u);
            for (uint32_t kb = 0; kb < K / 2u; ++kb) {
                const long q0 = static_cast<long>(int((n * 3u + 2u * kb) % 15u) - 7);
                const long q1 = static_cast<long>(int((n * 3u + 2u * kb + 1u) % 15u) - 7);
                pwi4[n * (K / 2u) + kb] = static_cast<uint8_t>((q0 & 0x0FL) | ((q1 & 0x0FL) << 4));
            }
        }
        auto* psw4  = static_cast<uint8_t*>(b_wsw4.host_ptr);
        auto* pswsc = static_cast<float*>(b_swsc.host_ptr);
        for (uint32_t n = 0; n < 2u * N; ++n) {
            pswsc[n] = 0.03f;
            for (uint32_t kb = 0; kb < K / 2u; ++kb) {
                const long q0 = static_cast<long>(int((n + 2u * kb) % 15u) - 7);
                const long q1 = static_cast<long>(int((n + 2u * kb + 1u) % 15u) - 7);
                psw4[n * (K / 2u) + kb] = static_cast<uint8_t>((q0 & 0x0FL) | ((q1 & 0x0FL) << 4));
            }
        }

        LinP lp{M, N, K, 1u, 1u, 0u, RowOff, 0u};
        LinP sp{M, N, K, 1u, 0u, 0u, 0u, 0u};
        const BufferView lb[5] = {b_x.view(), b_wi4.view(), b_sc.view(), b_y.view(), b_y.view()};
        const BufferView sb[4] = {b_x.view(), b_wsw4.view(), b_swsc.view(), b_mid.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_lin4, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, lb, 5u, &lp, sizeof(lp));
        stream->dispatch_threadgroups(pl_sw4,  ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, sb, 4u, &sp, sizeof(sp));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        auto decode_s4 = [](uint8_t byte, bool hi) -> float {
            int v = hi ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            if (v >= 8) v -= 16;
            return static_cast<float>(v);
        };
        float max_i4_err = 0.0f, max_sw4_err = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f, rg = 0.0f, ru = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    const float xv = bf16_u16_to_f32(px[m * K + k]);
                    const uint8_t b_l = pwi4[(RowOff + n) * (K / 2u) + (k / 2u)];
                    ref += xv * decode_s4(b_l, (k & 1u) != 0u) * psc[RowOff + n];
                    const uint8_t bg = psw4[n * (K / 2u) + (k / 2u)];
                    const uint8_t bu = psw4[(N + n) * (K / 2u) + (k / 2u)];
                    rg += xv * decode_s4(bg, (k & 1u) != 0u) * pswsc[n];
                    ru += xv * decode_s4(bu, (k & 1u) != 0u) * pswsc[N + n];
                }
                const float got = static_cast<const float*>(b_y.host_ptr)[m * N + n];
                max_i4_err = std::max(max_i4_err, std::fabs(got - ref));
                const float ref_sw = (rg / (1.0f + std::exp(-rg))) * ru;
                const float got_sw = bf16_u16_to_f32(static_cast<const uint16_t*>(b_mid.host_ptr)[m * N + n]);
                max_sw4_err = std::max(max_sw4_err, std::fabs(got_sw - ref_sw));
            }
        }
        CHECK(max_i4_err < 1e-3f);
        CHECK(max_sw4_err < 0.02f);
        std::printf("  [P7.6] DFlash2 Native Metal 4 INT4 NAX Linear & SwiGLU exact (max_err=%.5f / %.5f)!\n",
                    max_i4_err, max_sw4_err);
    }

    // [P7.7] DFlash2 Fused `dflash_dyn_conv_res_norm_bf16` (internal pack_k=0 + final pack_k=3)
    {
        struct DynConvP { uint32_t T, H, G, K_conv, branch_idx, add_residual, seq_len, pack_k; float eps; uint32_t pad0, pad1, pad2; };
        MetalPipeline pl_fused;
        CHECK(dev->get_pipeline("dflash_dyn_conv_res_norm_bf16", &pl_fused).ok());

        constexpr uint32_t B = 2u, K_dr = 3u, SeqL = 4u, T = B * SeqL, H = 128u, G = 8u, Kc = 2u;
        MetalBuffer b_x, b_dkp, b_bk, b_res, b_nw, b_ores, b_onorm, b_opack;
        CHECK(dev->alloc_shared(T * H * 2ULL, 128, &b_x).ok());
        CHECK(dev->alloc_shared(T * 2u * Kc * G * 2ULL, 128, &b_dkp).ok());
        CHECK(dev->alloc_shared(2u * Kc * H * 2ULL, 128, &b_bk).ok());
        CHECK(dev->alloc_shared(T * H * 2ULL, 128, &b_res).ok());
        CHECK(dev->alloc_shared(H * 2ULL, 128, &b_nw).ok());
        CHECK(dev->alloc_shared(T * H * 2ULL, 128, &b_ores).ok());
        CHECK(dev->alloc_shared(T * H * 2ULL, 128, &b_onorm).ok());
        CHECK(dev->alloc_shared(B * K_dr * H * 2ULL, 128, &b_opack).ok());

        auto* px  = static_cast<uint16_t*>(b_x.host_ptr);
        auto* pdk = static_cast<uint16_t*>(b_dkp.host_ptr);
        auto* pbk = static_cast<uint16_t*>(b_bk.host_ptr);
        auto* prs = static_cast<uint16_t*>(b_res.host_ptr);
        auto* pnw = static_cast<uint16_t*>(b_nw.host_ptr);
        for (uint32_t i = 0; i < T * H; ++i) {
            px[i]  = f32_to_bf16_u16(0.1f * float(int(rng() % 11) - 5));
            prs[i] = f32_to_bf16_u16(0.2f * float(int(rng() % 9) - 4));
        }
        for (uint32_t i = 0; i < T * 2u * Kc * G; ++i) pdk[i] = f32_to_bf16_u16(0.05f * float(int(rng() % 9) - 4));
        for (uint32_t i = 0; i < 2u * Kc * H; ++i) pbk[i] = f32_to_bf16_u16(0.08f * float(int(rng() % 9) - 4));
        for (uint32_t c = 0; c < H; ++c) pnw[c] = f32_to_bf16_u16(0.8f + 0.01f * float(c % 13u));

        DynConvP cp0{T, H, G, Kc, 1u, 1u, SeqL, 0u, 1e-6f, 0u, 0u, 0u};
        DynConvP cp1{T, H, G, Kc, 1u, 1u, SeqL, K_dr, 1e-6f, 0u, 0u, 0u};
        const BufferView fb0[7] = {b_x.view(), b_dkp.view(), b_bk.view(), b_res.view(), b_nw.view(), b_ores.view(), b_onorm.view()};
        const BufferView fb1[7] = {b_x.view(), b_dkp.view(), b_bk.view(), b_res.view(), b_nw.view(), b_ores.view(), b_opack.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_fused, T, 1u, 1u, 256u, 1u, 1u, fb0, 7u, &cp0, sizeof(cp0));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_fused, T, 1u, 1u, 256u, 1u, 1u, fb1, 7u, &cp1, sizeof(cp1));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* por = static_cast<const uint16_t*>(b_ores.host_ptr);
        const auto* pon = static_cast<const uint16_t*>(b_onorm.host_ptr);
        const auto* pop = static_cast<const uint16_t*>(b_opack.host_ptr);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t b = t / SeqL;
            const uint32_t tl = t % SeqL;
            double ss = 0.0;
            std::vector<float> row_ref(H, 0.0f);
            for (uint32_t c = 0; c < H; ++c) {
                const uint32_t g = c >> 4u;
                const uint32_t kp_st = 2u * Kc * G;
                float r = bf16_u16_to_f32(pbk[1u * Kc * H + c]) * bf16_u16_to_f32(px[t * H + c])
                        + bf16_u16_to_f32(pdk[t * kp_st + Kc * G + g]) * bf16_u16_to_f32(px[t * H + c]);
                if (tl > 0u) {
                    r += bf16_u16_to_f32(pbk[1u * Kc * H + H + c]) * bf16_u16_to_f32(px[(t - 1u) * H + c])
                       + bf16_u16_to_f32(pdk[t * kp_st + Kc * G + G + g]) * bf16_u16_to_f32(px[(t - 1u) * H + c]);
                }
                r += bf16_u16_to_f32(prs[t * H + c]);
                row_ref[c] = r;
                ss += double(r) * double(r);
                CHECK(std::fabs(bf16_u16_to_f32(por[t * H + c]) - bf16_u16_to_f32(f32_to_bf16_u16(r))) <= 1e-3f);
            }
            const float inv = 1.0f / std::sqrt(float(ss / H) + 1e-6f);
            for (uint32_t c = 0; c < H; ++c) {
                const float exp_n = row_ref[c] * inv * bf16_u16_to_f32(pnw[c]);
                CHECK(std::fabs(bf16_u16_to_f32(pon[t * H + c]) - exp_n) < 0.02f);
                if (tl >= 1u) {
                    const uint32_t p_row = b * K_dr + (tl - 1u);
                    CHECK(std::fabs(bf16_u16_to_f32(pop[p_row * H + c]) - exp_n) < 0.02f);
                }
            }
        }
        std::printf("  [P7.7] DFlash2 fused dflash_dyn_conv_res_norm_bf16 (pack_k=0 & pack_k=3) exact!\n");
    }

    // [P7.8] DFlash2 Confidence Early-Stop (`step_tau`/`cum_cut`) & T=1.0 Sampled Selector
    {
        struct SelP {
            uint32_t K_draft, top_k, rank, anchor_pos, seed_lo, seed_hi;
            int32_t eos_token_id; uint32_t ignore_eos; float softcap, temperature;
            uint32_t batch_count, out_stride, anchor_pos4[4];
            float step_tau, cum_cut; uint32_t min_draft_k, pad0;
        };
        MetalPipeline pl_sel;
        CHECK(dev->get_pipeline("dflash_candidate_select", &pl_sel).ok());

        constexpr uint32_t K = 4u, Rank = 256u, V = 64u;
        MetalBuffer b_ci, b_cb, b_hp, b_pr, b_succ, b_anc, b_oi, b_op, b_ok;
        CHECK(dev->alloc_shared(K * 16u * sizeof(int32_t), 128, &b_ci).ok());
        CHECK(dev->alloc_shared(K * 16u * sizeof(float), 128, &b_cb).ok());
        CHECK(dev->alloc_shared(K * Rank * sizeof(float), 128, &b_hp).ok());
        CHECK(dev->alloc_shared(V * Rank * 2ULL, 128, &b_pr).ok());
        CHECK(dev->alloc_shared(V * Rank * 2ULL, 128, &b_succ).ok());
        CHECK(dev->alloc_shared(sizeof(int32_t), 128, &b_anc).ok());
        CHECK(dev->alloc_shared(K * sizeof(int32_t), 128, &b_oi).ok());
        CHECK(dev->alloc_shared(K * sizeof(float), 128, &b_op).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &b_ok).ok());

        std::memset(b_hp.host_ptr, 0, K * Rank * sizeof(float));
        std::memset(b_pr.host_ptr, 0, V * Rank * 2ULL);
        std::memset(b_succ.host_ptr, 0, V * Rank * 2ULL);
        static_cast<int32_t*>(b_anc.host_ptr)[0] = 0;

        auto* pci = static_cast<int32_t*>(b_ci.host_ptr);
        auto* pcb = static_cast<float*>(b_cb.host_ptr);
        for (uint32_t s = 0; s < K; ++s) {
            for (uint32_t j = 0; j < 16u; ++j) {
                pci[s * 16u + j] = static_cast<int32_t>(j + 1u);
                // s=0: confident (10 vs 0 -> p~1.0); s=1: confident (8 vs 0 -> p~0.99); s=2: uncertain (all 0 -> p=1/16=0.0625)
                pcb[s * 16u + j] = (s < 2u && j == 0u) ? (10.0f - 2.0f * float(s)) : 0.0f;
            }
        }
        SelP sp_cut{K, 16u, Rank, 10u, 1u, 2u, kTokEos, 0u, 30.0f, 0.0f, 1u, K, {10u, 0u, 0u, 0u}, 0.50f, 0.0f, 1u, 0u};
        const BufferView sb[9] = {b_ci.view(), b_cb.view(), b_hp.view(), b_pr.view(), b_succ.view(),
                                  b_anc.view(), b_oi.view(), b_op.view(), b_ok.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sel, 1u, 1u, 1u, 256u, 1u, 1u, sb, 9u, &sp_cut, sizeof(sp_cut));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        CHECK(static_cast<const uint32_t*>(b_ok.host_ptr)[0] == 2u); // stopped before uncertain s=2!
        CHECK(static_cast<const float*>(b_op.host_ptr)[0] == 1.0f);

        // min_draft_k=0 skips even s=0 when s=0 top-16 softmax prob < 0.35
        for (uint32_t j = 0; j < 16u; ++j) pcb[0u * 16u + j] = 0.0f; // s=0 prob=1/16=0.0625
        SelP sp_mk0{K, 16u, Rank, 10u, 1u, 2u, kTokEos, 0u, 30.0f, 0.0f, 1u, K, {10u, 0u, 0u, 0u}, 0.55f, 0.25f, 0u, 0u};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sel, 1u, 1u, 1u, 256u, 1u, 1u, sb, 9u, &sp_mk0, sizeof(sp_mk0));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        CHECK(static_cast<const uint32_t*>(b_ok.host_ptr)[0] == 0u);
        pcb[0u * 16u + 0u] = 10.0f;
        pcb[1u * 16u + 0u] = 8.0f;

        // T=1.0 sampled run emits finite probability in (0, 1] summing accurately with Philox Gumbel-max
        SelP sp_samp{K, 16u, Rank, 10u, 0xABCDu, 0x1234u, kTokEos, 0u, 30.0f, 1.0f, 1u, K, {10u, 0u, 0u, 0u}, 0.0f, 0.0f, 1u, 0u};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sel, 1u, 1u, 1u, 256u, 1u, 1u, sb, 9u, &sp_samp, sizeof(sp_samp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        CHECK(static_cast<const uint32_t*>(b_ok.host_ptr)[0] == K);
        for (uint32_t s = 0; s < K; ++s) {
            const float pr = static_cast<const float*>(b_op.host_ptr)[s];
            CHECK(std::isfinite(pr) && pr > 0.0f && pr <= 1.0f);
        }
        std::printf("  [P7.8] DFlash2 confidence early-stop (K=4 -> emitted=2) & T=1.0 sampled probs exact!\n");
    }

    // [P7.9] Prefix-hit KV valid_pos_lo masking, Top-16 `-1` sentinel / OOB guard, & Mode A Philox T=1.0 + per-batch ignore_eos
    {
        // (a) valid_pos_lo = 4u masks poisoned slots 0..3 completely!
        struct AttnP { uint32_t T, pos0, nq, nkv, hd, rcap, win, nsp; float scale; uint32_t valid_pos_lo, p1, p2; };
        MetalPipeline pl_a1, pl_ac;
        CHECK(dev->get_pipeline("dflash_block_attn_s1", &pl_a1).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_comb", &pl_ac).ok());

        constexpr uint32_t T = 3u, Pos0 = 8u, ValidLo = 4u, Nq = 8u, Nkv = 2u, Hd = 128u, Rcap = 2080u, Win = 2048u, Nsp = 2u;
        MetalBuffer b_qr, b_kk, b_kv, b_ml, b_acc, b_ao;
        CHECK(dev->alloc_shared(T * Nq * Hd * 2ULL, 128, &b_qr).ok());
        CHECK(dev->alloc_shared(Rcap * Nkv * Hd * 2ULL, 128, &b_kk).ok());
        CHECK(dev->alloc_shared(Rcap * Nkv * Hd * 2ULL, 128, &b_kv).ok());
        CHECK(dev->alloc_shared(Nsp * Nq * T * sizeof(float) * 2ULL, 128, &b_ml).ok());
        CHECK(dev->alloc_shared(Nsp * Nq * T * Hd * sizeof(float), 128, &b_acc).ok());
        CHECK(dev->alloc_shared(T * Nq * Hd * 2ULL, 128, &b_ao).ok());

        auto* p_qr = static_cast<uint16_t*>(b_qr.host_ptr);
        auto* p_kk = static_cast<uint16_t*>(b_kk.host_ptr);
        auto* p_kv = static_cast<uint16_t*>(b_kv.host_ptr);
        for (uint32_t i = 0; i < T * Nq * Hd; ++i) p_qr[i] = f32_to_bf16_u16(0.1f * float(int(i % 7u) - 3));
        for (uint32_t pos = 0u; pos < Pos0 + T; ++pos) {
            for (uint32_t h = 0; h < Nkv * Hd; ++h) {
                if (pos < ValidLo) {
                    p_kk[pos * Nkv * Hd + h] = f32_to_bf16_u16(1000.0f); // stale/poisoned KV
                    p_kv[pos * Nkv * Hd + h] = f32_to_bf16_u16(-1000.0f);
                } else {
                    p_kk[pos * Nkv * Hd + h] = f32_to_bf16_u16(0.05f * std::sin(0.03f * float(pos + h)));
                    p_kv[pos * Nkv * Hd + h] = f32_to_bf16_u16(0.2f * std::cos(0.02f * float(pos * 2u + h)));
                }
            }
        }
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Hd));
        AttnP ap{T, Pos0, Nq, Nkv, Hd, Rcap, Win, Nsp, attn_scale, ValidLo, 0u, 0u};
        const BufferView a1b[5] = {b_qr.view(), b_kk.view(), b_kv.view(), b_ml.view(), b_acc.view()};
        const BufferView acb[3] = {b_ml.view(), b_acc.view(), b_ao.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_a1, Nkv, Nsp, 1u, 128u, 1u, 1u, a1b, 5u, &ap, sizeof(ap));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_ac, Nq, T, 1u, Hd, 1u, 1u, acb, 3u, &ap, sizeof(ap));
        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* p_ao = static_cast<const uint16_t*>(b_ao.host_ptr);
        for (uint32_t r = 0; r < T; ++r) {
            for (uint32_t hq = 0; hq < Nq; ++hq) {
                const uint32_t hk = hq / (Nq / Nkv);
                double max_qk = -1e30;
                std::vector<double> scores(Pos0 + T - ValidLo, 0.0);
                for (uint32_t kp = ValidLo; kp < Pos0 + T; ++kp) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < Hd; ++d) {
                        dot += double(bf16_u16_to_f32(p_qr[(r * Nq + hq) * Hd + d])) *
                               double(bf16_u16_to_f32(p_kk[(kp * Nkv + hk) * Hd + d]));
                    }
                    scores[kp - ValidLo] = dot * double(attn_scale);
                    max_qk = std::max(max_qk, scores[kp - ValidLo]);
                }
                double sum_e = 0.0;
                for (double& s : scores) { s = std::exp(s - max_qk); sum_e += s; }
                for (uint32_t d = 0; d < Hd; ++d) {
                    double ref = 0.0;
                    for (uint32_t kp = ValidLo; kp < Pos0 + T; ++kp) {
                        ref += (scores[kp - ValidLo] / sum_e) * double(bf16_u16_to_f32(p_kv[(kp * Nkv + hk) * Hd + d]));
                    }
                    const float got = bf16_u16_to_f32(p_ao[(r * Nq + hq) * Hd + d]);
                    CHECK(std::isfinite(got) && std::fabs(got - float(ref)) < 5e-3f);
                }
            }
        }

        // (b) Top-16 `-1` sentinel + CandidateSelect OOB vocab_cb guard + Mode A (a_pos + s, tag=0) Philox + batched ignore_eos mask
        struct Top16P { uint32_t vocab_size, num_rows, num_chunks, row_stride; };
        struct SelP {
            uint32_t K_draft, top_k, rank, anchor_pos, seed_lo, seed_hi;
            int32_t eos_token_id; uint32_t ignore_eos; float softcap, temperature;
            uint32_t batch_count, out_stride, anchor_pos4[4];
            float step_tau, cum_cut; uint32_t min_draft_k, vocab_cb;
        };
        MetalPipeline pl_t1, pl_t2, pl_sel;
        CHECK(dev->get_pipeline("dflash_topk16_stage1_bf16", &pl_t1).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage2", &pl_t2).ok());
        CHECK(dev->get_pipeline("dflash_candidate_select", &pl_sel).ok());

        constexpr uint32_t B = 2u, K = 3u, V = 200058u, Ch = 64u, Rank = 256u, Vcb = 64u;
        MetalBuffer b_lg, b_s1i, b_s1v, b_ci, b_cb, b_hp, b_pr, b_succ, b_anc, b_oi, b_op, b_ok;
        CHECK(dev->alloc_shared(V * 2ULL, 128, &b_lg).ok());
        CHECK(dev->alloc_shared(Ch * 16u * sizeof(int32_t), 128, &b_s1i).ok());
        CHECK(dev->alloc_shared(Ch * 16u * sizeof(float), 128, &b_s1v).ok());
        CHECK(dev->alloc_shared(B * K * 16u * sizeof(int32_t), 128, &b_ci).ok());
        CHECK(dev->alloc_shared(B * K * 16u * sizeof(float), 128, &b_cb).ok());
        CHECK(dev->alloc_shared(B * K * Rank * sizeof(float), 128, &b_hp).ok());
        CHECK(dev->alloc_shared(Vcb * Rank * 2ULL, 128, &b_pr).ok());
        CHECK(dev->alloc_shared(Vcb * Rank * 2ULL, 128, &b_succ).ok());
        CHECK(dev->alloc_shared(B * sizeof(int32_t), 128, &b_anc).ok());
        CHECK(dev->alloc_shared(B * K * sizeof(int32_t), 128, &b_oi).ok());
        CHECK(dev->alloc_shared(B * K * sizeof(float), 128, &b_op).ok());
        CHECK(dev->alloc_shared(B * sizeof(uint32_t), 128, &b_ok).ok());

        auto* plg = static_cast<uint16_t*>(b_lg.host_ptr);
        for (uint32_t v = 0; v < V; ++v) plg[v] = 0xFF80u; // -inf in bf16
        Top16P tp{V, 1u, Ch, V};
        const BufferView t1b[3] = {b_lg.view(), b_s1i.view(), b_s1v.view()};
        const BufferView t2b[4] = {b_s1i.view(), b_s1v.view(), b_ci.view(), b_cb.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_t1, Ch, 1u, 1u, 256u, 1u, 1u, t1b, 3u, &tp, sizeof(tp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_t2, 1u, 1u, 1u, 256u, 1u, 1u, t2b, 4u, &tp, sizeof(tp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t j = 0; j < 16u; ++j) {
            CHECK(static_cast<const int32_t*>(b_ci.host_ptr)[j] == -1);
        }

        // Mode A Philox Gumbel alignment (a_pos + s, tag = 0) + OOB vid guard + per-stream ignore_eos bitmask
        std::memset(b_hp.host_ptr, 0, B * K * Rank * sizeof(float));
        std::memset(b_pr.host_ptr, 0, Vcb * Rank * 2ULL);
        std::memset(b_succ.host_ptr, 0, Vcb * Rank * 2ULL);
        static_cast<int32_t*>(b_anc.host_ptr)[0] = 0x7FFFFFFF; // OOB anchor must not fault
        static_cast<int32_t*>(b_anc.host_ptr)[1] = 2;
        auto* pci = static_cast<int32_t*>(b_ci.host_ptr);
        auto* pcb = static_cast<float*>(b_cb.host_ptr);
        for (uint32_t row = 0; row < B * K; ++row) {
            for (uint32_t j = 0; j < 16u; ++j) {
                pci[row * 16u + j] = (j == 0u) ? 0x7FFFFFFF : ((j == 1u) ? int32_t(Vcb + 7u) : int32_t(10u + j));
                pcb[row * 16u + j] = (j < 2u) ? 50.0f : (1.5f + 0.1f * float(j)); // OOB high logits must be masked!
            }
        }
        // Check exact Philox4x32-10 Mode A match at anchor_pos=42, s=0..2, T=1.0, seed=0x1122334455667788
        const uint32_t slo = 0x55667788u, shi = 0x11223344u;
        SelP sp_modea{K, 16u, Rank, 42u, slo, shi, 999999, 0u, 30.0f, 1.0f, 1u, K, {42u, 0u, 0u, 0u}, 0.0f, 0.0f, 1u, Vcb};
        const BufferView sb[9] = {b_ci.view(), b_cb.view(), b_hp.view(), b_pr.view(), b_succ.view(),
                                  b_anc.view(), b_oi.view(), b_op.view(), b_ok.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sel, 1u, 1u, 1u, 256u, 1u, 1u, sb, 9u, &sp_modea, sizeof(sp_modea));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        auto cpu_philox_gumbel = [&](uint32_t vid, uint32_t pos) -> float {
            uint32_t c0 = vid, c1 = pos, c2 = 0u, c3 = 0u;
            uint32_t k0 = slo, k1 = shi;
            for (int r = 0; r < 10; ++r) {
                uint64_t p0 = uint64_t(0xD2511F53u) * c0;
                uint64_t p1 = uint64_t(0xCD9E8D57u) * c2;
                c0 = uint32_t(p1 >> 32) ^ c1 ^ k0;
                c1 = uint32_t(p1);
                c2 = uint32_t(p0 >> 32) ^ c3 ^ k1;
                c3 = uint32_t(p0);
                k0 += 0x9E3779B9u;
                k1 += 0xBB67AE85u;
            }
            float w = std::min((float(c0) + 0.5f) * (1.0f / 4294967296.0f), 1.0f - 1.0f / 16777216.0f);
            float e = -std::log(1.0f - w);
            return -std::log(e);
        };
        for (uint32_t s = 0; s < K; ++s) {
            float best = -1e30f;
            int32_t best_v = -1;
            for (uint32_t j = 2u; j < 16u; ++j) {
                const int32_t vid = int32_t(10u + j);
                const float sc = 30.0f * std::tanh(pcb[s * 16u + j] / 30.0f) + cpu_philox_gumbel(uint32_t(vid), 42u + s);
                if (sc > best || (sc == best && vid < best_v)) { best = sc; best_v = vid; }
            }
            CHECK(static_cast<const int32_t*>(b_oi.host_ptr)[s] == best_v);
        }

        // Batched per-stream ignore_eos bitmask: eos=12 wins both streams; b0 stops at s=0 (mask bit0=0), b1 emits all K (mask bit1=1)
        for (uint32_t row = 0; row < B * K; ++row) {
            pci[row * 16u + 2u] = 12;
            pcb[row * 16u + 2u] = 20.0f;
        }
        SelP sp_eos{K, 16u, Rank, 10u, 1u, 2u, 12, 0x2u, 30.0f, 0.0f, B, K, {10u, 20u, 0u, 0u}, 0.0f, 0.0f, 1u, Vcb};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sel, B, 1u, 1u, 256u, 1u, 1u, sb, 9u, &sp_eos, sizeof(sp_eos));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        CHECK(static_cast<const uint32_t*>(b_ok.host_ptr)[0] == 1u);
        CHECK(static_cast<const uint32_t*>(b_ok.host_ptr)[1] == K);

        std::printf("  [P7.9] DFlash2 valid_pos_lo masking, `-1` OOB guards, Mode A Philox(a_pos+s,0), & batch ignore_eos exact!\n");
    }

    return 0;
}

int test_phase8_mode_b_and_dflash_opt(const std::string& metallib_path) {
    std::cout << "[Phase 8 GPU] Running lossless Mode B & DFlash2 optimization GPU tests (" << metallib_path << ")...\n";

    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 16, &stream).ok());

    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    };
    auto ceil_u = [](uint32_t a, uint32_t b) -> uint32_t { return (a + b - 1u) / b; };

    // [P8.1] Exact Lossless Mode B Rejection Sampling + `dflash_candidate_select_probs` + R=13 Ext
    {
        struct SelP {
            uint32_t K_draft, top_k, rank, anchor_pos, seed_lo, seed_hi;
            int32_t eos_token_id; uint32_t ignore_eos; float softcap, temperature;
            uint32_t batch_count, out_stride, anchor_pos4[4];
            float step_tau, cum_cut; uint32_t min_draft_k, vocab_cb;
        };
        MetalPipeline pl_sel_probs;
        CHECK(dev->get_pipeline("dflash_candidate_select_probs", &pl_sel_probs).ok());

        GpuSampler sampler;
        CHECK(sampler.init(*dev, 16u, 64u).ok());

        constexpr uint32_t V = kVocabSizeReal;
        constexpr uint32_t Rank = 256u;
        constexpr uint32_t Vcb = V;
        constexpr uint32_t kTrials = 2400u;
        constexpr uint32_t kBatchSlots = 48u;

        MetalBuffer b_logits, b_ci, b_cb, b_hp, b_pr, b_succ, b_anc, b_oi, b_op, b_ok, b_cprobs, b_fb;
        CHECK(dev->alloc_shared(13u * V * sizeof(float), 128, &b_logits).ok());
        CHECK(dev->alloc_shared(16u * 16u * sizeof(int32_t), 128, &b_ci).ok());
        CHECK(dev->alloc_shared(16u * 16u * sizeof(float), 128, &b_cb).ok());
        CHECK(dev->alloc_shared(16u * Rank * sizeof(float), 128, &b_hp).ok());
        CHECK(dev->alloc_shared(Vcb * Rank * 2ULL, 128, &b_pr).ok());
        CHECK(dev->alloc_shared(Vcb * Rank * 2ULL, 128, &b_succ).ok());
        CHECK(dev->alloc_shared(sizeof(int32_t), 128, &b_anc).ok());
        CHECK(dev->alloc_shared(16u * sizeof(int32_t), 128, &b_oi).ok());
        CHECK(dev->alloc_shared(16u * sizeof(float), 128, &b_op).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &b_ok).ok());
        CHECK(dev->alloc_shared(16u * 16u * sizeof(float), 128, &b_cprobs).ok());
        CHECK(dev->alloc_shared(kBatchSlots * sizeof(TokenFeedbackSlot), 128, &b_fb).ok());

        std::memset(b_hp.host_ptr, 0, 16u * Rank * sizeof(float));
        std::memset(b_pr.host_ptr, 0, Vcb * Rank * 2ULL);
        std::memset(b_succ.host_ptr, 0, Vcb * Rank * 2ULL);
        static_cast<int32_t*>(b_anc.host_ptr)[0] = 5;

        // Verify normalized candidate probabilities with non-zero pairwise bias & T=1.0
        {
            auto* hp = static_cast<float*>(b_hp.host_ptr);
            auto* pr = static_cast<uint16_t*>(b_pr.host_ptr);
            auto* sc = static_cast<uint16_t*>(b_succ.host_ptr);
            for (uint32_t d = 0; d < Rank; ++d) {
                hp[d] = 0.05f;
                pr[5u * Rank + d] = f32_to_bf16_u16(0.25f);
                for (uint32_t j = 0; j < 16u; ++j) {
                    sc[(20u + j) * Rank + d] = f32_to_bf16_u16(0.01f * float(j));
                }
            }
            auto* pci = static_cast<int32_t*>(b_ci.host_ptr);
            auto* pcb = static_cast<float*>(b_cb.host_ptr);
            for (uint32_t j = 0; j < 16u; ++j) {
                pci[j] = int32_t(20u + j);
                pcb[j] = 0.3f * float(j % 5u);
            }
            SelP sp_chk{1u, 16u, Rank, 100u, 1u, 2u, int32_t(kTokEos), 1u, 30.0f, 1.0f, 1u, 1u, {100u,0u,0u,0u}, 0.0f, 0.0f, 1u, Vcb};
            const BufferView sb10[10] = {b_ci.view(), b_cb.view(), b_hp.view(), b_pr.view(), b_succ.view(),
                                         b_anc.view(), b_oi.view(), b_op.view(), b_ok.view(), b_cprobs.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_sel_probs, 1u, 1u, 1u, 256u, 1u, 1u, sb10, 10u, &sp_chk, sizeof(sp_chk));
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* qgot = static_cast<const float*>(b_cprobs.host_ptr);
            double qsum = 0.0;
            auto bf16_round = [&](float v) -> float {
                const uint16_t u = f32_to_bf16_u16(v);
                const uint32_t bits = static_cast<uint32_t>(u) << 16;
                float out = 0.0f;
                std::memcpy(&out, &bits, sizeof(out));
                return out;
            };
            double ref_exp[16]{};
            double max_rl = -1e30;
            for (uint32_t j = 0; j < 16u; ++j) {
                const float dt = float(Rank) * (0.05f * bf16_round(0.25f) * bf16_round(0.01f * float(j)));
                const float rl = 30.0f * std::tanh((pcb[j] + dt) / 30.0f);
                ref_exp[j] = rl;
                max_rl = std::max(max_rl, double(rl));
            }
            double ref_s = 0.0;
            for (uint32_t j = 0; j < 16u; ++j) { ref_exp[j] = std::exp(ref_exp[j] - max_rl); ref_s += ref_exp[j]; }
            for (uint32_t j = 0; j < 16u; ++j) {
                qsum += qgot[j];
                CHECK(std::fabs(qgot[j] - float(ref_exp[j] / ref_s)) < 5e-5f);
            }
            CHECK(std::fabs(qsum - 1.0) < 1e-5);
        }

        // Subcase A: 2400-trial exact unbiased Monte Carlo (skewed q incl. EOS & missing target support {500, 150000})
        std::memset(b_hp.host_ptr, 0, 16u * Rank * sizeof(float));
        std::memset(b_pr.host_ptr, 0, Vcb * Rank * 2ULL);
        std::memset(b_succ.host_ptr, 0, Vcb * Rank * 2ULL);
        auto inv_sc30 = [](double target_logw) -> float {
            return float(30.0 * std::atanh(target_logw / 30.0));
        };
        auto* plog = static_cast<float*>(b_logits.host_ptr);
        for (uint32_t i = 0; i < 2u * V; ++i) plog[i] = -40.0f;
        plog[100u]    = inv_sc30(std::log(0.10));
        plog[101u]    = inv_sc30(std::log(0.30));
        plog[500u]    = inv_sc30(std::log(0.30));
        plog[150000u] = inv_sc30(std::log(0.30));
        // Bonus row 1 fixed cleanly on token 100
        plog[V + 100u] = 20.0f;

        // DFlash2 candidate set for row 0: {100 (0.50), 101 (0.10), EOS (0.25), 200..212 (0.15/13 each)}
        // Exact theoretical alpha = min(0.10, 0.50) + min(0.30, 0.10) + 0 = 0.20!
        auto* pci = static_cast<int32_t*>(b_ci.host_ptr);
        auto* pcb = static_cast<float*>(b_cb.host_ptr);
        pci[0] = 100;             pcb[0] = inv_sc30(std::log(0.50));
        pci[1] = 101;             pcb[1] = inv_sc30(std::log(0.10));
        pci[2] = int32_t(kTokEos); pcb[2] = inv_sc30(std::log(0.25));
        for (uint32_t j = 3u; j < 16u; ++j) {
            pci[j] = int32_t(197u + j); // 200..212
            pcb[j] = inv_sc30(std::log(0.15 / 13.0));
        }

        uint32_t c_100 = 0, c_101 = 0, c_500 = 0, c_150k = 0, c_eos = 0, c_other = 0, c_accept = 0;
        const BufferView sb10[10] = {b_ci.view(), b_cb.view(), b_hp.view(), b_pr.view(), b_succ.view(),
                                     b_anc.view(), b_oi.view(), b_op.view(), b_ok.view(), b_cprobs.view()};
        for (uint32_t base = 0; base < kTrials; base += kBatchSlots) {
            const uint32_t n_sub = std::min(kBatchSlots, kTrials - base);
            CHECK(stream->begin_frame().ok());
            for (uint32_t t = 0; t < n_sub; ++t) {
                const uint64_t seed = 0x9E3779B97F4A7C15ULL + uint64_t(base + t) * 0x100000001ULL;
                SelP sp_d{1u, 16u, Rank, 100u, uint32_t(seed & 0xFFFFFFFFULL), uint32_t(seed >> 32),
                          int32_t(kTokEos), 1u, 30.0f, 1.0f, 1u, 1u, {100u,0u,0u,0u}, 0.0f, 0.0f, 1u, Vcb};
                stream->dispatch_threadgroups(pl_sel_probs, 1u, 1u, 1u, 256u, 1u, 1u, sb10, 10u, &sp_d, sizeof(sp_d));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);

                SamplerDispatch sd{};
                sd.logits            = b_logits.view(0ULL, 2ULL * V * sizeof(float));
                sd.draft_ids         = b_oi.view();
                sd.draft_probs       = b_op.view();
                sd.out_feedback_slot = b_fb.view(uint64_t(t) * sizeof(TokenFeedbackSlot), sizeof(TokenFeedbackSlot));
                sd.num_rows          = 2u;
                sd.pos0              = 100u;
                sd.temperature       = 1.0f;
                sd.softcap           = 30.0f;
                sd.philox_seed       = seed;
                sd.ignore_eos        = false; // P(EOS) ~ 0, even though DFlash2 has EOS with ignore_eos=1!
                sd.is_verify_step    = true;
                sampler.encode_sample_or_verify_mode_b(
                    *stream, sd, 0u, b_ci.view(), b_cprobs.view(), 16u, 0u);
                if (t + 1u < n_sub) stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* fb = static_cast<const TokenFeedbackSlot*>(b_fb.host_ptr);
            for (uint32_t t = 0; t < n_sub; ++t) {
                CHECK(fb[t].num_emitted == 1u || fb[t].num_emitted == 2u);
                if (fb[t].num_emitted == 2u) ++c_accept;
                const int32_t tok = fb[t].token_ids[0];
                if (tok == 100) ++c_100;
                else if (tok == 101) ++c_101;
                else if (tok == 500) ++c_500;
                else if (tok == 150000) ++c_150k;
                else if (tok == int32_t(kTokEos)) ++c_eos;
                else ++c_other;
            }
        }
        const double f100  = double(c_100)  / kTrials;
        const double f101  = double(c_101)  / kTrials;
        const double f500  = double(c_500)  / kTrials;
        const double f150k = double(c_150k) / kTrials;
        const double facc  = double(c_accept) / kTrials;
        std::printf("  [P8.1-MC] N=%u emp=(%.4f, %.4f, %.4f, %.4f) vs p=(0.10, 0.30, 0.30, 0.30), acc=%.4f vs 0.20, eos=%u\n",
                    kTrials, f100, f101, f500, f150k, facc, c_eos);
        CHECK(c_eos == 0u && c_other == 0u);
        CHECK(std::fabs(f100  - 0.10) < 0.04);
        CHECK(std::fabs(f101  - 0.30) < 0.045);
        CHECK(std::fabs(f500  - 0.30) < 0.045);
        CHECK(std::fabs(f150k - 0.30) < 0.045);
        CHECK(std::fabs(facc  - 0.20) < 0.045);

        // Subcase B: top_k=3 filter + Mode B forced reject -> resamples inside top-3 only; AND R=13 ext Mode B!
        for (uint32_t r = 0; r < 13u; ++r) {
            for (uint32_t i = 0; i < V; ++i) plog[r * V + i] = -40.0f;
            plog[r * V + 10u] = 5.0f;
            plog[r * V + 11u] = 5.0f;
            plog[r * V + 12u] = 5.0f;
            plog[r * V + 13u] = 5.0f; // masked by top_k=3
        }
        for (uint32_t r = 0; r < 12u; ++r) {
            for (uint32_t j = 0; j < 16u; ++j) {
                pci[r * 16u + j] = int32_t(10u + j);
                pcb[r * 16u + j] = (j == 0u) ? 20.0f : -20.0f;
            }
            static_cast<int32_t*>(b_oi.host_ptr)[r] = 10;
            static_cast<float*>(b_op.host_ptr)[r]   = 1.0f;
        }
        // Row r=10: force draft=13 (masked by top_k=3, p=0) with q=1.0 -> must accept 0..9 and resample r=10 in {10,11,12}!
        pci[10u * 16u + 0u] = 13;
        static_cast<int32_t*>(b_oi.host_ptr)[10u] = 13;
        {
            SamplerDispatch sd{};
            sd.logits            = b_logits.view();
            sd.draft_ids         = b_oi.view();
            sd.draft_probs       = b_op.view();
            sd.out_feedback_slot = b_fb.view(0ULL, sizeof(TokenFeedbackSlot));
            sd.num_rows          = 13u;
            sd.pos0              = 50u;
            sd.temperature       = 1.0f;
            sd.top_k             = 3;
            sd.softcap           = 30.0f;
            sd.philox_seed       = 0x123456789ABCDEF0ULL;
            sd.ignore_eos        = true;
            sd.is_verify_step    = true;
            CHECK(stream->begin_frame().ok());
            sampler.encode_sample_or_verify_mode_b(*stream, sd, 0u, b_ci.view(), b_cprobs.view(), 16u, 0u);
            // Actually use b_cb-equivalent uniform/1.0 in b_cprobs for row 0..11!
            auto* pcp = static_cast<float*>(b_cprobs.host_ptr);
            for (uint32_t r = 0; r < 12u; ++r) {
                for (uint32_t j = 0; j < 16u; ++j) pcp[r * 16u + j] = (j == 0u) ? 1.0f : 0.0f;
            }
            // Note: on rows 0..9, p(10)=1/3, q(10)=1.0, so row 0..9 might reject w.p. 2/3! Force p(10)=1.0 on rows 0..9:
            for (uint32_t r = 0; r < 10u; ++r) {
                plog[r * V + 10u] = 20.0f; // p(10) ~ 1.0 -> guaranteed accept!
                plog[r * V + 11u] = -40.0f;
                plog[r * V + 12u] = -40.0f;
                plog[r * V + 13u] = -40.0f;
            }
            uint64_t ev = 0;
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* fb = static_cast<const TokenFeedbackSlot*>(b_fb.host_ptr);
            const auto* ext = static_cast<const int32_t*>(sampler.verify_ext_tokens().host_ptr);
            CHECK(fb[0].num_emitted == 11u);
            for (uint32_t r = 0; r < 10u; ++r) CHECK(ext[r] == 10);
            CHECK(ext[10] >= 10 && ext[10] <= 12);

            // Also verify R=13 accept-all + bonus row 12
            pci[10u * 16u + 0u] = 10;
            static_cast<int32_t*>(b_oi.host_ptr)[10u] = 10;
            for (uint32_t r = 10u; r < 12u; ++r) {
                plog[r * V + 10u] = 20.0f;
                plog[r * V + 11u] = -40.0f;
                plog[r * V + 12u] = -40.0f;
                plog[r * V + 13u] = -40.0f;
            }
            CHECK(stream->begin_frame().ok());
            sampler.encode_sample_or_verify_mode_b(*stream, sd, 0u, b_ci.view(), b_cprobs.view(), 16u, 0u);
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            CHECK(fb[0].num_emitted == 13u);
            for (uint32_t r = 0; r < 12u; ++r) CHECK(ext[r] == 10);
            CHECK(ext[12] >= 10 && ext[12] <= 12);
        }

        // Subcase C: Multi-step K_draft=2 with production step_tau=0.65, cum_cut=0.32, min_draft_k=1:
        // q_0={100:1.0}, p_0={100:1.0}; q_1={200:0.70, 201:0.30}, p_1={200:0.50, 201:0.50}.
        // Verifies F_{s-1}-measurable stop rule (`max_q`) eliminates the +15% selection bias on step s=1.
        {
            for (uint32_t r = 0; r < 3u; ++r) {
                for (uint32_t i = 0; i < V; ++i) plog[r * V + i] = -40.0f;
            }
            plog[0u * V + 100u] = 20.0f;
            plog[1u * V + 200u] = inv_sc30(std::log(0.50));
            plog[1u * V + 201u] = inv_sc30(std::log(0.50));
            plog[2u * V + 300u] = 20.0f;

            for (uint32_t j = 0; j < 16u; ++j) {
                pci[j] = int32_t(100u + j);
                pcb[j] = (j == 0u) ? 20.0f : -40.0f;
            }
            pci[16u] = 200; pcb[16u] = inv_sc30(std::log(0.70));
            pci[17u] = 201; pcb[17u] = inv_sc30(std::log(0.30));
            for (uint32_t j = 2u; j < 16u; ++j) {
                pci[16u + j] = int32_t(200u + j);
                pcb[16u + j] = -40.0f;
            }

            uint32_t c_200 = 0, c_201 = 0, c_bad = 0;
            const BufferView sb10[10] = {b_ci.view(), b_cb.view(), b_hp.view(), b_pr.view(), b_succ.view(),
                                         b_anc.view(), b_oi.view(), b_op.view(), b_ok.view(), b_cprobs.view()};
            for (uint32_t base = 0; base < kTrials; base += kBatchSlots) {
                const uint32_t n_sub = std::min(kBatchSlots, kTrials - base);
                CHECK(stream->begin_frame().ok());
                for (uint32_t t = 0; t < n_sub; ++t) {
                    const uint64_t seed = 0x517CC1B727220A95ULL + uint64_t(base + t) * 0x100000001ULL;
                    SelP sp_d{2u, 16u, Rank, 100u, uint32_t(seed & 0xFFFFFFFFULL), uint32_t(seed >> 32),
                              int32_t(kTokEos), 1u, 30.0f, 1.0f, 1u, 2u, {100u,0u,0u,0u}, 0.65f, 0.32f, 1u, Vcb};
                    stream->dispatch_threadgroups(pl_sel_probs, 1u, 1u, 1u, 256u, 1u, 1u, sb10, 10u, &sp_d, sizeof(sp_d));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);

                    SamplerDispatch sd{};
                    sd.logits            = b_logits.view(0ULL, 3ULL * V * sizeof(float));
                    sd.draft_ids         = b_oi.view();
                    sd.draft_probs       = b_op.view();
                    sd.out_feedback_slot = b_fb.view(uint64_t(t) * sizeof(TokenFeedbackSlot), sizeof(TokenFeedbackSlot));
                    sd.num_rows          = 3u;
                    sd.pos0              = 100u;
                    sd.temperature       = 1.0f;
                    sd.softcap           = 30.0f;
                    sd.philox_seed       = seed;
                    sd.ignore_eos        = true;
                    sd.is_verify_step    = true;
                    sampler.encode_sample_or_verify_mode_b(
                        *stream, sd, 0u, b_ci.view(), b_cprobs.view(), 16u, 0u);
                    if (t + 1u < n_sub) stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                uint64_t ev = 0;
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                if (base == 0u) CHECK(static_cast<const uint32_t*>(b_ok.host_ptr)[0] == 2u);
                const auto* fb = static_cast<const TokenFeedbackSlot*>(b_fb.host_ptr);
                for (uint32_t t = 0; t < n_sub; ++t) {
                    CHECK(fb[t].num_emitted == 2u || fb[t].num_emitted == 3u);
                    CHECK(fb[t].token_ids[0] == 100);
                    if (fb[t].token_ids[1] == 200) ++c_200;
                    else if (fb[t].token_ids[1] == 201) ++c_201;
                    else ++c_bad;
                }
            }
            const double f200 = double(c_200) / kTrials;
            std::printf("  [P8.1-C] K=2 tau=0.65 cut=0.32 min_k=1: f200=%.4f vs 0.5000 (bad=%u)\n", f200, c_bad);
            CHECK(c_bad == 0u && c_200 + c_201 == kTrials);
            CHECK(std::fabs(f200 - 0.50) < 0.04);

            // Also verify max_q < step_tau (0.55 < 0.65) early-stops deterministically at out_k=1 and stays unbiased via bonus!
            pcb[16u] = inv_sc30(std::log(0.55));
            pcb[17u] = inv_sc30(std::log(0.45));
            uint32_t c_s200 = 0, c_s201 = 0;
            for (uint32_t base = 0; base < kTrials; base += kBatchSlots) {
                const uint32_t n_sub = std::min(kBatchSlots, kTrials - base);
                CHECK(stream->begin_frame().ok());
                for (uint32_t t = 0; t < n_sub; ++t) {
                    const uint64_t seed = 0x243F6A8885A308D3ULL + uint64_t(base + t) * 0x100000001ULL;
                    SelP sp_d{2u, 16u, Rank, 100u, uint32_t(seed & 0xFFFFFFFFULL), uint32_t(seed >> 32),
                              int32_t(kTokEos), 1u, 30.0f, 1.0f, 1u, 2u, {100u,0u,0u,0u}, 0.65f, 0.32f, 1u, Vcb};
                    stream->dispatch_threadgroups(pl_sel_probs, 1u, 1u, 1u, 256u, 1u, 1u, sb10, 10u, &sp_d, sizeof(sp_d));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);

                    SamplerDispatch sd{};
                    sd.logits            = b_logits.view(0ULL, 2ULL * V * sizeof(float));
                    sd.draft_ids         = b_oi.view();
                    sd.draft_probs       = b_op.view();
                    sd.out_feedback_slot = b_fb.view(uint64_t(t) * sizeof(TokenFeedbackSlot), sizeof(TokenFeedbackSlot));
                    sd.num_rows          = 2u;
                    sd.pos0              = 100u;
                    sd.temperature       = 1.0f;
                    sd.softcap           = 30.0f;
                    sd.philox_seed       = seed;
                    sd.ignore_eos        = true;
                    sd.is_verify_step    = true;
                    sampler.encode_sample_or_verify_mode_b(
                        *stream, sd, 0u, b_ci.view(), b_cprobs.view(), 16u, 0u);
                    if (t + 1u < n_sub) stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                uint64_t ev = 0;
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                if (base == 0u) CHECK(static_cast<const uint32_t*>(b_ok.host_ptr)[0] == 1u);
                const auto* fb = static_cast<const TokenFeedbackSlot*>(b_fb.host_ptr);
                for (uint32_t t = 0; t < n_sub; ++t) {
                    CHECK(fb[t].num_emitted == 2u && fb[t].token_ids[0] == 100);
                    if (fb[t].token_ids[1] == 200) ++c_s200;
                    else if (fb[t].token_ids[1] == 201) ++c_s201;
                }
            }
            const double fs200 = double(c_s200) / kTrials;
            std::printf("  [P8.1-D] K=2 early-stop max_q=0.55<0.65: out_k=1 fs200=%.4f vs 0.5000\n", fs200);
            CHECK(c_s200 + c_s201 == kTrials);
            CHECK(std::fabs(fs200 - 0.50) < 0.04);
        }
        std::printf("  [P8.1] DFlash2 `dflash_candidate_select_probs` + Lossless Mode B (2400-trial MC + top_k=3 + R=13 ext) exact!\n");
    }

    // [P8.2] Group-64 INT4 NAX (Linear, SwiGLU, Concat+FC, KP+DynConv), Fused Build+LN1,
    // B=6 Slab Batched QK-RoPE & BlockAttn, WriteKV-All5, & FP8->INT4_G64 GPU Quantizer
    {
        struct LinP { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };
        struct BiP  { uint32_t H, block_size, seq_len, eps_bits; };
        struct KpP  { uint32_t M, H, G, K_conv, seq_len, has_scales, p0, p1; };
        struct W5P  { uint32_t chunk, pos0, n_kv, hd, ring_cap, n_layers; float eps, theta; };
        struct BRP  { uint32_t T, n_q, n_kv, hd, ring_cap, batch_count, layer_idx, pad0; float eps, theta; uint32_t pos0[16]; };
        struct BAP  { uint32_t T, n_q, n_kv, hd, ring_cap, win, max_sp, B, layer_idx; float sc; uint32_t pos0[16], vlo[16], nsp[16]; };
        struct QFp8P{ uint32_t N, K, sc_str; float ssc; };

        MetalPipeline pl_g64_lin, pl_g64_sw, pl_g64_fc, pl_g64_kp, pl_i8_kp, pl_bn, pl_w5, pl_rb, pl_a1b, pl_as1b, pl_acb, pl_q8;
        CHECK(dev->get_pipeline("dflash_linear_nax_int4_g64", &pl_g64_lin).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_g64", &pl_g64_sw).ok());
        CHECK(dev->get_pipeline("dflash_concat_fc_int4_g64", &pl_g64_fc).ok());
        CHECK(dev->get_pipeline("dflash_kp_dyn_conv_int4_g64", &pl_g64_kp).ok());
        CHECK(dev->get_pipeline("dflash_kp_dyn_conv_int8", &pl_i8_kp).ok());
        CHECK(dev->get_pipeline("dflash_build_block_and_ln1_bf16", &pl_bn).ok());
        CHECK(dev->get_pipeline("dflash_write_kv_all5", &pl_w5).ok());
        CHECK(dev->get_pipeline("dflash_qk_rope_write_ring_batch", &pl_rb).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_single_batch", &pl_a1b).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_s1_batch", &pl_as1b).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_comb_batch", &pl_acb).ok());
        CHECK(dev->get_pipeline("dflash_quantize_fp8_to_int4_g64", &pl_q8).ok());

        std::mt19937 rng(20261128u);
        constexpr uint32_t M = 12u, H = 256u, N = 96u, I = 192u, G = 16u, Kc = 2u, SeqL = 4u;
        const uint32_t n_grp_h = H / 64u;
        MetalBuffer b_x, b_w, b_sc, b_res, b_out, b_mid, b_t0, b_t1, b_t2, b_t3, b_fcw, b_fcsc, b_fco;
        MetalBuffer b_kpw, b_kpsc, b_bk, b_dkp, b_cout, b_anc, b_msk, b_lnw, b_x0, b_n0;
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_x).ok());
        CHECK(dev->alloc_shared((32u + N) * (H / 2u), 128, &b_w).ok());
        CHECK(dev->alloc_shared(n_grp_h * (32u + N) * sizeof(float), 128, &b_sc).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_res).ok());
        CHECK(dev->alloc_shared(M * N * sizeof(float), 128, &b_out).ok());
        CHECK(dev->alloc_shared(M * I * 2ULL, 128, &b_mid).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_t0).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_t1).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_t2).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_t3).ok());
        CHECK(dev->alloc_shared(H * (4u * H / 2u), 128, &b_fcw).ok());
        CHECK(dev->alloc_shared((4u * n_grp_h) * H * sizeof(float), 128, &b_fcsc).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_fco).ok());
        CHECK(dev->alloc_shared((4u * G) * (H / 2u), 128, &b_kpw).ok());
        CHECK(dev->alloc_shared(n_grp_h * (4u * G) * sizeof(float), 128, &b_kpsc).ok());
        CHECK(dev->alloc_shared(2u * Kc * H * 2ULL, 128, &b_bk).ok());
        CHECK(dev->alloc_shared(M * 2u * Kc * G * 2ULL, 128, &b_dkp).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_cout).ok());
        CHECK(dev->alloc_shared(3u * H * 2ULL, 128, &b_anc).ok());
        CHECK(dev->alloc_shared(H * 2ULL, 128, &b_msk).ok());
        CHECK(dev->alloc_shared(H * 2ULL, 128, &b_lnw).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_x0).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_n0).ok());

        auto bf_to_f = [](uint16_t u) -> float {
            uint32_t bits = uint32_t(u) << 16; float f = 0.0f; std::memcpy(&f, &bits, sizeof(f)); return f;
        };
        auto pack_i4 = [&](uint8_t* dst, uint32_t rows, uint32_t K_w, auto gen_fn) {
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t kb = 0; kb < K_w / 2u; ++kb) {
                    int q0 = gen_fn(r, 2u * kb + 0u);
                    int q1 = gen_fn(r, 2u * kb + 1u);
                    dst[r * (K_w / 2u) + kb] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        };
        auto decode_i4 = [](const uint8_t* src, uint32_t r, uint32_t k, uint32_t K_w) -> int {
            uint8_t byte = src[r * (K_w / 2u) + (k >> 1)];
            int nib = ((k & 1u) == 0u) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
            return (nib >= 8) ? (nib - 16) : nib;
        };

        for (uint32_t i = 0; i < M * H; ++i) {
            static_cast<uint16_t*>(b_x.host_ptr)[i]  = f32_to_bf16_u16(0.12f * float(int(rng() % 11) - 5));
            static_cast<uint16_t*>(b_t0.host_ptr)[i] = f32_to_bf16_u16(0.10f * float(int(rng() % 9) - 4));
            static_cast<uint16_t*>(b_t1.host_ptr)[i] = f32_to_bf16_u16(0.11f * float(int(rng() % 9) - 4));
            static_cast<uint16_t*>(b_t2.host_ptr)[i] = f32_to_bf16_u16(0.09f * float(int(rng() % 9) - 4));
            static_cast<uint16_t*>(b_t3.host_ptr)[i] = f32_to_bf16_u16(0.08f * float(int(rng() % 9) - 4));
        }
        for (uint32_t i = 0; i < M * N; ++i) static_cast<uint16_t*>(b_res.host_ptr)[i] = f32_to_bf16_u16(0.25f * float(int(rng() % 7) - 3));
        pack_i4(static_cast<uint8_t*>(b_w.host_ptr), 32u + N, H, [&](uint32_t r, uint32_t k) { return int((r * 5u + k * 3u) % 15u) - 7; });
        for (uint32_t kg = 0; kg < n_grp_h; ++kg) {
            for (uint32_t r = 0; r < 32u + N; ++r) {
                static_cast<float*>(b_sc.host_ptr)[kg * (32u + N) + r] = 0.01f * float(((kg + r) % 9u) + 1u);
            }
        }
        pack_i4(static_cast<uint8_t*>(b_fcw.host_ptr), H, 4u * H, [&](uint32_t r, uint32_t k) { return int((r * 3u + k * 7u) % 15u) - 7; });
        for (uint32_t kg = 0; kg < 4u * n_grp_h; ++kg) {
            for (uint32_t r = 0; r < H; ++r) {
                static_cast<float*>(b_fcsc.host_ptr)[kg * H + r] = 0.008f * float(((kg * 2u + r) % 7u) + 1u);
            }
        }
        pack_i4(static_cast<uint8_t*>(b_kpw.host_ptr), 4u * G, H, [&](uint32_t r, uint32_t k) { return int((r * 11u + k * 5u) % 15u) - 7; });
        for (uint32_t kg = 0; kg < n_grp_h; ++kg) {
            for (uint32_t r = 0; r < 4u * G; ++r) {
                static_cast<float*>(b_kpsc.host_ptr)[kg * (4u * G) + r] = 0.012f * float(((kg + r * 3u) % 5u) + 1u);
            }
        }
        for (uint32_t i = 0; i < 2u * Kc * H; ++i) static_cast<uint16_t*>(b_bk.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int(rng() % 9) - 4));
        for (uint32_t i = 0; i < 3u * H; ++i) static_cast<uint16_t*>(b_anc.host_ptr)[i] = f32_to_bf16_u16(0.2f * float(int(rng() % 9) - 4));
        for (uint32_t i = 0; i < H; ++i) {
            static_cast<uint16_t*>(b_msk.host_ptr)[i] = f32_to_bf16_u16(0.15f * float(int(rng() % 7) - 3));
            static_cast<uint16_t*>(b_lnw.host_ptr)[i] = f32_to_bf16_u16(0.9f + 0.01f * float(i % 11u));
        }

        // SwiGLU G=64 weights (`[2*I, H]`)
        MetalBuffer b_gw, b_gsc;
        CHECK(dev->alloc_shared(2u * I * (H / 2u), 128, &b_gw).ok());
        CHECK(dev->alloc_shared(n_grp_h * 2u * I * sizeof(float), 128, &b_gsc).ok());
        pack_i4(static_cast<uint8_t*>(b_gw.host_ptr), 2u * I, H, [&](uint32_t r, uint32_t k) { return int((r * 7u + k * 13u) % 15u) - 7; });
        for (uint32_t kg = 0; kg < n_grp_h; ++kg) {
            for (uint32_t r = 0; r < 2u * I; ++r) static_cast<float*>(b_gsc.host_ptr)[kg * (2u * I) + r] = 0.003f * float(((kg + r) % 7u) + 1u);
        }

        CHECK(stream->begin_frame().ok());
        LinP lp{M, N, H, 1u, 1u, 1u, 32u, 32u + N};
        const BufferView lb[5] = {b_x.view(), b_w.view(), b_sc.view(), b_res.view(), b_out.view()};
        stream->dispatch_threadgroups(pl_g64_lin, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, lb, 5u, &lp, sizeof(lp));

        LinP sp{M, I, H, 1u, 0u, 0u, 0u, 0u};
        const BufferView swb[4] = {b_x.view(), b_gw.view(), b_gsc.view(), b_mid.view()};
        stream->dispatch_threadgroups(pl_g64_sw, ceil_u(I, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, swb, 4u, &sp, sizeof(sp));

        LinP fp{M, H, 4u * H, 1u, 0u, 0u, 0u, H};
        const BufferView fb[7] = {b_t0.view(), b_t1.view(), b_t2.view(), b_t3.view(), b_fcw.view(), b_fcsc.view(), b_fco.view()};
        stream->dispatch_threadgroups(pl_g64_fc, ceil_u(H, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, fb, 7u, &fp, sizeof(fp));

        KpP kpp{M, H, G, Kc, SeqL, 1u, 0u, 0u};
        const BufferView kpb[6] = {b_x.view(), b_kpw.view(), b_kpsc.view(), b_bk.view(), b_dkp.view(), b_cout.view()};
        stream->dispatch_threadgroups(pl_g64_kp, ceil_u(G, 4u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, kpb, 6u, &kpp, sizeof(kpp));

        float eps = 1e-6f; uint32_t eps_bits = 0; std::memcpy(&eps_bits, &eps, 4);
        BiP bip{H, M, SeqL, eps_bits};
        const BufferView bnb[5] = {b_anc.view(), b_msk.view(), b_lnw.view(), b_x0.view(), b_n0.view()};
        stream->dispatch_threadgroups(pl_bn, M, 1u, 1u, 256u, 1u, 1u, bnb, 5u, &bip, sizeof(bip));

        uint64_t ev = 0;
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        // Check Linear G=64 (w_row_offset=32, residual, F32 out)
        const auto* px = static_cast<const uint16_t*>(b_x.host_ptr);
        const auto* pw = static_cast<const uint8_t*>(b_w.host_ptr);
        const auto* psc = static_cast<const float*>(b_sc.host_ptr);
        const auto* pres = static_cast<const uint16_t*>(b_res.host_ptr);
        const auto* pout = static_cast<const float*>(b_out.host_ptr);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double ref = double(bf_to_f(pres[m * N + n]));
                for (uint32_t kg = 0; kg < n_grp_h; ++kg) {
                    double acc_g = 0.0;
                    for (uint32_t k = 0; k < 64u; ++k) {
                        acc_g += double(bf_to_f(px[m * H + kg * 64u + k])) *
                                 double(decode_i4(pw, 32u + n, kg * 64u + k, H));
                    }
                    ref += acc_g * double(psc[kg * (32u + N) + 32u + n]);
                }
                CHECK(std::fabs(pout[m * N + n] - float(ref)) < 1e-2f);
            }
        }
        // Check SwiGLU G=64
        const auto* pgw = static_cast<const uint8_t*>(b_gw.host_ptr);
        const auto* pgsc = static_cast<const float*>(b_gsc.host_ptr);
        const auto* pmid = static_cast<const uint16_t*>(b_mid.host_ptr);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < I; n += 17u) {
                double rg = 0.0, ru = 0.0;
                for (uint32_t kg = 0; kg < n_grp_h; ++kg) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t k = 0; k < 64u; ++k) {
                        const double xv = bf_to_f(px[m * H + kg * 64u + k]);
                        ag += xv * decode_i4(pgw, n, kg * 64u + k, H);
                        au += xv * decode_i4(pgw, I + n, kg * 64u + k, H);
                    }
                    rg += ag * pgsc[kg * (2u * I) + n];
                    ru += au * pgsc[kg * (2u * I) + I + n];
                }
                const float ref = float(rg / (1.0 + std::exp(-rg)) * ru);
                const float got = bf_to_f(pmid[m * I + n]);
                if (std::fabs(got - ref) > 0.01f * std::fabs(ref) + 0.02f) {
                    std::fprintf(stderr, "FAIL SwiGLU G64 m=%u n=%u got=%.5f ref=%.5f rg=%.4f ru=%.4f\n",
                                 m, n, got, ref, float(rg), float(ru));
                    return 1;
                }
            }
        }
        // Check Concat+FC G=64 & Fused KP+DynConv G=64 & Build+LN1
        const uint16_t* taps[4] = {
            static_cast<const uint16_t*>(b_t0.host_ptr), static_cast<const uint16_t*>(b_t1.host_ptr),
            static_cast<const uint16_t*>(b_t2.host_ptr), static_cast<const uint16_t*>(b_t3.host_ptr)
        };
        const auto* pfcw = static_cast<const uint8_t*>(b_fcw.host_ptr);
        const auto* pfcsc = static_cast<const float*>(b_fcsc.host_ptr);
        const auto* pfco = static_cast<const uint16_t*>(b_fco.host_ptr);
        for (uint32_t m = 0; m < M; m += 3u) {
            for (uint32_t n = 0; n < H; n += 19u) {
                double ref = 0.0;
                for (uint32_t seg = 0; seg < 4u; ++seg) {
                    for (uint32_t lg = 0; lg < n_grp_h; ++lg) {
                        double ag = 0.0;
                        const uint32_t ktot = (seg * n_grp_h + lg);
                        for (uint32_t k = 0; k < 64u; ++k) {
                            ag += double(bf_to_f(taps[seg][m * H + lg * 64u + k])) *
                                  double(decode_i4(pfcw, n, ktot * 64u + k, 4u * H));
                        }
                        ref += ag * double(pfcsc[ktot * H + n]);
                    }
                }
                CHECK(std::fabs(bf_to_f(pfco[m * H + n]) - float(ref)) < 0.05f);
            }
        }
        const auto* pkpw = static_cast<const uint8_t*>(b_kpw.host_ptr);
        const auto* pkpsc = static_cast<const float*>(b_kpsc.host_ptr);
        const auto* pbk = static_cast<const uint16_t*>(b_bk.host_ptr);
        const auto* pdk = static_cast<const uint16_t*>(b_dkp.host_ptr);
        const auto* pcout = static_cast<const uint16_t*>(b_cout.host_ptr);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < H; c += 13u) {
                const uint32_t g = c >> 4u;
                auto eval_kp = [&](uint32_t sub) -> float {
                    double r = 0.0;
                    for (uint32_t kg = 0; kg < n_grp_h; ++kg) {
                        double ag = 0.0;
                        for (uint32_t k = 0; k < 64u; ++k) {
                            ag += double(bf_to_f(px[m * H + kg * 64u + k])) *
                                  double(decode_i4(pkpw, g * 4u + sub, kg * 64u + k, H));
                        }
                        r += ag * pkpsc[kg * (4u * G) + g * 4u + sub];
                    }
                    return bf_to_f(f32_to_bf16_u16(float(r)));
                };
                const float g2 = bf_to_f(pdk[m * (2u * Kc * G) + Kc * G + g]);
                const float r2 = eval_kp(2u);
                const float g3 = bf_to_f(pdk[m * (2u * Kc * G) + Kc * G + G + g]);
                const float r3 = eval_kp(3u);
                if (std::fabs(g2 - r2) > 0.02f || std::fabs(g3 - r3) > 0.02f) {
                    std::fprintf(stderr, "FAIL KP_G64 m=%u g=%u g2=%.5f r2=%.5f g3=%.5f r3=%.5f\n", m, g, g2, r2, g3, r3);
                    return 1;
                }
                if (m == 0u && g == 0u) {
                    std::printf("  [P8.2-KP4-CHK] g2=%.5f(ref=%.5f) g3=%.5f(ref=%.5f)\n", g2, r2, g3, r3);
                }
                double cy = (double(bf_to_f(pbk[c])) + eval_kp(0u)) * bf_to_f(px[m * H + c]);
                if ((m % SeqL) > 0u) {
                    cy += (double(bf_to_f(pbk[H + c])) + eval_kp(1u)) * bf_to_f(px[(m - 1u) * H + c]);
                }
                CHECK(std::fabs(bf_to_f(pcout[m * H + c]) - float(cy)) < 0.02f);
            }
        }

        // Benchmark G=64 INT4 NAX [M=7, N=200058, K=2304] & FP8->INT4_G64 quantizer check!
        {
            constexpr uint32_t Vh = kVocabSizeReal, Kh = 2304u, Mh = 7u;
            MetalBuffer b_hx, b_hfp8, b_hsc, b_hw4, b_hs4, b_ho;
            CHECK(dev->alloc_shared(Mh * Kh * 2ULL, 128, &b_hx).ok());
            CHECK(dev->alloc_shared(uint64_t(Vh) * Kh, 128, &b_hfp8).ok());
            CHECK(dev->alloc_shared(uint64_t(Vh) * sizeof(float), 128, &b_hsc).ok());
            CHECK(dev->alloc_shared(uint64_t(Vh) * (Kh / 2u), 128, &b_hw4).ok());
            CHECK(dev->alloc_shared(uint64_t(Kh / 64u) * Vh * sizeof(float), 128, &b_hs4).ok());
            CHECK(dev->alloc_shared(uint64_t(Mh) * Vh * 2ULL, 128, &b_ho).ok());

            for (uint32_t i = 0; i < Mh * Kh; ++i) static_cast<uint16_t*>(b_hx.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int(i % 13u) - 6));
            auto* phfp8 = static_cast<uint8_t*>(b_hfp8.host_ptr);
            auto* phsc  = static_cast<float*>(b_hsc.host_ptr);
            std::memset(phfp8, 0x38, uint64_t(Vh) * Kh); // E4M3 0x38 = 2^-8 * 256 = 1.0f
            for (uint32_t r = 0; r < Vh; ++r) phsc[r] = 0.01f * float((r % 7u) + 1u);
            // Put distinct non-trivial byte patterns in row 17 (`0x3C` = 1.5, `0xB8` = -1.0, `0x40` = 2.0)
            phfp8[17ULL * Kh + 0] = 0x40; phfp8[17ULL * Kh + 1] = 0xB8; phfp8[17ULL * Kh + 2] = 0x3C;

            QFp8P qp{Vh, Kh, 1u, 1.0f};
            const BufferView qb[4] = {b_hfp8.view(), b_hsc.view(), b_hw4.view(), b_hs4.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_q8, ceil_u(Vh, 8u), Kh / 64u, 1u, 256u, 1u, 1u, qb, 4u, &qp, sizeof(qp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const double q_ms = stream->last_gpu_duration_us() * 1e-3;
            const float row17_sc = static_cast<const float*>(b_hs4.host_ptr)[0u * Vh + 17u];
            const float exp_row17_sc = (2.0f * phsc[17u]) / 7.0f;
            CHECK(std::fabs(row17_sc - exp_row17_sc) < 1e-5f);
            CHECK(decode_i4(static_cast<const uint8_t*>(b_hw4.host_ptr), 17u, 0u, Kh) == 7);
            CHECK(decode_i4(static_cast<const uint8_t*>(b_hw4.host_ptr), 17u, 1u, Kh) == -4 ||
                  decode_i4(static_cast<const uint8_t*>(b_hw4.host_ptr), 17u, 1u, Kh) == -3);

            // Warmup + measure [7, 200058, 2304] INT4 G=64 vs INT4 per-row NAX speed + DFlash2 layer shapes M=8!
            MetalPipeline pl_pr_lin, pl_i8_lin, pl_pr_sw, pl_i8_sw;
            CHECK(dev->get_pipeline("dflash_linear_nax_int4", &pl_pr_lin).ok());
            CHECK(dev->get_pipeline("dflash_linear_nax_int8", &pl_i8_lin).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_int4", &pl_pr_sw).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_int8", &pl_i8_sw).ok());

            auto bench_fn = [&](auto&& fn, int iters = 5) -> double {
                double tot = 0.0;
                for (int it = 0; it <= iters; ++it) {
                    CHECK(stream->begin_frame().ok());
                    fn();
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    if (it > 0) tot += stream->last_gpu_duration_us();
                }
                return tot / iters;
            };

            LinP hlp{Mh, Vh, Kh, 1u, 0u, 0u, 0u, Vh};
            LinP hlpr{Mh, Vh, Kh, 1u, 0u, 0u, 0u, 0u};
            const BufferView hb[5] = {b_hx.view(), b_hw4.view(), b_hs4.view(), b_hx.view(), b_ho.view()};
            const double us_g64_h = bench_fn([&]() {
                stream->dispatch_threadgroups(pl_g64_lin, ceil_u(Vh, 32u), ceil_u(Mh, 16u), 1u, 128u, 1u, 1u, hb, 5u, &hlp, sizeof(hlp));
            }, 3);
            const double us_pr_h = bench_fn([&]() {
                stream->dispatch_threadgroups(pl_pr_lin, ceil_u(Vh, 32u), ceil_u(Mh, 16u), 1u, 128u, 1u, 1u, hb, 5u, &hlpr, sizeof(hlpr));
            }, 3);

            // Real DFlash2 layer shape benchmarks at M=8 (`K=2304`, `I=6912`, `QKV=6144`): INT8 vs INT4_PR vs INT4_G64
            MetalBuffer b_lx, b_lw8, b_lw4, b_lsc, b_lo, b_lmid;
            CHECK(dev->alloc_shared(8u * 6912u * 2ULL, 128, &b_lx).ok());
            CHECK(dev->alloc_shared(13824u * 6912u, 128, &b_lw8).ok());
            CHECK(dev->alloc_shared(13824u * 3456u, 128, &b_lw4).ok());
            CHECK(dev->alloc_shared(108u * 13824u * sizeof(float), 128, &b_lsc).ok());
            CHECK(dev->alloc_shared(8u * 6912u * 2ULL, 128, &b_lo).ok());
            CHECK(dev->alloc_shared(8u * 6912u * 2ULL, 128, &b_lmid).ok());
            std::memset(b_lx.host_ptr, 0, b_lx.size);
            std::memset(b_lw8.host_ptr, 1, b_lw8.size);
            std::memset(b_lw4.host_ptr, 1, b_lw4.size);
            std::memset(b_lsc.host_ptr, 0, b_lsc.size);

            LinP lp_qkv{8u, 6144u, 2304u, 1u, 0u, 0u, 0u, 6144u};
            LinP lp_o  {8u, 2304u, 4096u, 1u, 0u, 0u, 0u, 2304u};
            LinP lp_gu {8u, 6912u, 2304u, 1u, 0u, 0u, 0u, 0u};
            LinP lp_dn {8u, 2304u, 6912u, 1u, 0u, 0u, 0u, 2304u};
            const BufferView bqkv8[5] = {b_lx.view(), b_lw8.view(), b_lsc.view(), b_lx.view(), b_lo.view()};
            const BufferView bqkv4[5] = {b_lx.view(), b_lw4.view(), b_lsc.view(), b_lx.view(), b_lo.view()};
            const BufferView bsw8[4]  = {b_lx.view(), b_lw8.view(), b_lsc.view(), b_lmid.view()};
            const BufferView bsw4[4]  = {b_lx.view(), b_lw4.view(), b_lsc.view(), b_lmid.view()};

            auto run_1_layer = [&](const MetalPipeline& pl_l, const MetalPipeline& pl_s, const BufferView* bl, const BufferView* bs, bool g64) {
                LinP p1 = lp_qkv, p2 = lp_o, p3 = lp_gu, p4 = lp_dn;
                if (!g64) { p1.pad0 = 0; p2.pad0 = 0; p4.pad0 = 0; }
                stream->dispatch_threadgroups(pl_l, ceil_u(p1.N, 32u), 1u, 1u, 128u, 1u, 1u, bl, 5u, &p1, sizeof(p1));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_l, ceil_u(p2.N, 32u), 1u, 1u, 128u, 1u, 1u, bl, 5u, &p2, sizeof(p2));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_s, ceil_u(p3.N, 32u), 1u, 1u, 128u, 1u, 1u, bs, 4u, &p3, sizeof(p3));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_l, ceil_u(p4.N, 32u), 1u, 1u, 128u, 1u, 1u, bl, 5u, &p4, sizeof(p4));
            };
            const double us_1l_i8  = bench_fn([&]() { run_1_layer(pl_i8_lin,  pl_i8_sw,  bqkv8, bsw8, false); });
            const double us_1l_i4  = bench_fn([&]() { run_1_layer(pl_pr_lin,  pl_pr_sw,  bqkv4, bsw4, false); });
            const double us_1l_g64 = bench_fn([&]() { run_1_layer(pl_g64_lin, pl_g64_sw, bqkv4, bsw4, true); });

            std::printf("  [P8.2-HEAD] FP8->INT4_G64 [200k,2304]=%.2fms | Unembed M=7: G64=%.1fus PR=%.1fus\n",
                        q_ms, us_g64_h, us_pr_h);
            std::printf("  [P8.2-LAYER M=8] QKV+O+SwiGLU+Down 1-layer: INT8=%.1fus INT4_PR=%.1fus INT4_G64=%.1fus\n",
                        us_1l_i8, us_1l_i4, us_1l_g64);

            // Check & benchmark INT8 KP-DynConv + full DFlash2 non-GEMM M=8 stage breakdown!
            {
                constexpr uint32_t DsH = 2304u, DsG = 144u, DsM = 8u, DsKc = 2u;
                MetalPipeline pl_dcr, pl_t1, pl_t2, pl_cs, pl_nv4, pl_fp8;
                CHECK(dev->get_pipeline("dflash_dyn_conv_res_norm_bf16", &pl_dcr).ok());
                CHECK(dev->get_pipeline("dflash_topk16_stage1_bf16", &pl_t1).ok());
                CHECK(dev->get_pipeline("dflash_topk16_stage2", &pl_t2).ok());
                CHECK(dev->get_pipeline("dflash_candidate_select", &pl_cs).ok());
                CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_h2", &pl_nv4).ok());
                CHECK(dev->get_pipeline("dspark_unembed_fp8_nax", &pl_fp8).ok());

                // Correctness check for dflash_kp_dyn_conv_int8 at H=256, G=16, M=12
                MetalBuffer b_kpw8, b_kpsc8, b_dkp8, b_cout8;
                CHECK(dev->alloc_shared((4u * G) * H, 128, &b_kpw8).ok());
                CHECK(dev->alloc_shared((4u * G) * sizeof(float), 128, &b_kpsc8).ok());
                CHECK(dev->alloc_shared(M * 2u * Kc * G * 2ULL, 128, &b_dkp8).ok());
                CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_cout8).ok());
                for (uint32_t r = 0; r < 4u * G; ++r) {
                    static_cast<float*>(b_kpsc8.host_ptr)[r] = 0.002f * float((r % 7u) + 1u);
                    for (uint32_t k = 0; k < H; ++k) {
                        static_cast<int8_t*>(b_kpw8.host_ptr)[r * H + k] = static_cast<int8_t>(int((r * 9u + k * 5u) % 21u) - 10);
                    }
                }
                KpP kpp8{M, H, G, Kc, SeqL, 1u, 0u, 0u};
                const BufferView kpb8[6] = {b_x.view(), b_kpw8.view(), b_kpsc8.view(), b_bk.view(), b_dkp8.view(), b_cout8.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_i8_kp, ceil_u(G, 4u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, kpb8, 6u, &kpp8, sizeof(kpp8));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                const auto* pkw8 = static_cast<const int8_t*>(b_kpw8.host_ptr);
                const auto* pksc8 = static_cast<const float*>(b_kpsc8.host_ptr);
                const auto* pdk8 = static_cast<const uint16_t*>(b_dkp8.host_ptr);
                const auto* pco8 = static_cast<const uint16_t*>(b_cout8.host_ptr);
                for (uint32_t m = 0; m < M; m += 3u) {
                    for (uint32_t c = 0; c < H; c += 17u) {
                        const uint32_t g = c >> 4u;
                        auto eval8 = [&](uint32_t sub) -> float {
                            double r = 0.0;
                            for (uint32_t k = 0; k < H; ++k) r += double(bf_to_f(px[m * H + k])) * double(pkw8[(g * 4u + sub) * H + k]);
                            return bf_to_f(f32_to_bf16_u16(float(r * pksc8[g * 4u + sub])));
                        };
                        CHECK(std::fabs(bf_to_f(pdk8[m * (2u * Kc * G) + Kc * G + g]) - eval8(2u)) <= 1e-3f);
                        double cy = (double(bf_to_f(pbk[c])) + eval8(0u)) * bf_to_f(px[m * H + c]);
                        if ((m % SeqL) > 0u) cy += (double(bf_to_f(pbk[H + c])) + eval8(1u)) * bf_to_f(px[(m - 1u) * H + c]);
                        CHECK(std::fabs(bf_to_f(pco8[m * H + c]) - float(cy)) < 0.02f);
                    }
                }

                // Stage timings at real DFlash2 dimensions (`H=2304, G=144, M=8`)
                struct DcP { uint32_t T, H, G, K_conv, b_idx, add_res, seq_len, pack_k; float eps; uint32_t p0, p1, p2; };
                struct TpP { uint32_t V, M, n_chunks, stride; };
                struct CsP {
                    uint32_t Kd, topk, rank, apos, slo, shi; int32_t eos; uint32_t ieos; float sc, temp;
                    uint32_t B, ostr, ap4[4]; float tau, cut; uint32_t mk, vcb;
                };
                struct NvP { uint32_t M, N, K, of32, ar, astr; float od; uint32_t pad; };
                struct Fp8P{ uint32_t M, N, K, of32, sstr, p0; float ssc; uint32_t p1; };

                MetalBuffer b_dx, b_dw4, b_dw8, b_dsc, b_dbk, b_ddk, b_dco, b_dxout, b_dln, b_dn;
                MetalBuffer b_s1i, b_s1v, b_ci, b_cv, b_spr, b_dcb, b_scb, b_ancid, b_did, b_dpr, b_dk;
                MetalBuffer b_nsc, b_namax;
                CHECK(dev->alloc_shared(DsM * (4u * DsH) * 2ULL, 128, &b_dx).ok());
                CHECK(dev->alloc_shared(DsH * (4u * DsH / 2u), 128, &b_dw4).ok());
                CHECK(dev->alloc_shared((4u * DsG) * DsH, 128, &b_dw8).ok());
                CHECK(dev->alloc_shared(36u * (4u * DsG) * sizeof(float) + 256u, 128, &b_dsc).ok());
                CHECK(dev->alloc_shared(2u * DsKc * DsH * 2ULL, 128, &b_dbk).ok());
                CHECK(dev->alloc_shared(DsM * 2u * DsKc * DsG * 2ULL, 128, &b_ddk).ok());
                CHECK(dev->alloc_shared(DsM * DsH * 2ULL, 128, &b_dco).ok());
                CHECK(dev->alloc_shared(DsM * DsH * 2ULL, 128, &b_dxout).ok());
                CHECK(dev->alloc_shared(DsH * 2ULL, 128, &b_dln).ok());
                CHECK(dev->alloc_shared(DsM * DsH * 2ULL, 128, &b_dn).ok());
                CHECK(dev->alloc_shared(7u * 64u * 16u * sizeof(int32_t), 128, &b_s1i).ok());
                CHECK(dev->alloc_shared(7u * 64u * 16u * sizeof(float), 128, &b_s1v).ok());
                CHECK(dev->alloc_shared(7u * 16u * sizeof(int32_t), 128, &b_ci).ok());
                CHECK(dev->alloc_shared(7u * 16u * sizeof(float), 128, &b_cv).ok());
                CHECK(dev->alloc_shared(7u * 256u * sizeof(float), 128, &b_spr).ok());
                CHECK(dev->alloc_shared(200704ULL * 256ULL * 2ULL, 128, &b_dcb).ok());
                CHECK(dev->alloc_shared(200704ULL * 256ULL * 2ULL, 128, &b_scb).ok());
                CHECK(dev->alloc_shared(32u * sizeof(int32_t), 128, &b_ancid).ok());
                CHECK(dev->alloc_shared(16u * sizeof(int32_t), 128, &b_did).ok());
                CHECK(dev->alloc_shared(16u * sizeof(float), 128, &b_dpr).ok());
                CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &b_dk).ok());
                CHECK(dev->alloc_shared(uint64_t(Kh / 16u) * Vh, 128, &b_nsc).ok());
                CHECK(dev->alloc_shared(uint64_t(Vh) * sizeof(float), 128, &b_namax).ok());
                std::memset(b_dx.host_ptr, 0, b_dx.size);
                std::memset(b_dw4.host_ptr, 0x11, b_dw4.size);
                std::memset(b_dw8.host_ptr, 1, b_dw8.size);
                std::memset(b_dsc.host_ptr, 0, b_dsc.size);
                std::memset(b_dln.host_ptr, 0, b_dln.size);
                std::memset(b_ci.host_ptr, 0, b_ci.size);
                std::memset(b_nsc.host_ptr, 0x38, b_nsc.size);
                for (uint32_t r = 0; r < Vh; ++r) static_cast<float*>(b_namax.host_ptr)[r] = 1.0f;

                KpP kpd{DsM, DsH, DsG, DsKc, 0u, 1u, 0u, 0u};
                const BufferView kdb4[6] = {b_dx.view(), b_dw4.view(), b_dsc.view(), b_dbk.view(), b_ddk.view(), b_dco.view()};
                const BufferView kdb8[6] = {b_dx.view(), b_dw8.view(), b_dsc.view(), b_dbk.view(), b_ddk.view(), b_dco.view()};
                const double us_10x_kp4 = bench_fn([&]() {
                    for (int rep = 0; rep < 10; ++rep) {
                        stream->dispatch_threadgroups(pl_g64_kp, ceil_u(DsG, 4u), ceil_u(DsM, 16u), 1u, 128u, 1u, 1u, kdb4, 6u, &kpd, sizeof(kpd));
                        if (rep < 9) stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                });
                const double us_10x_kp8 = bench_fn([&]() {
                    for (int rep = 0; rep < 10; ++rep) {
                        stream->dispatch_threadgroups(pl_i8_kp, ceil_u(DsG, 4u), ceil_u(DsM, 16u), 1u, 128u, 1u, 1u, kdb8, 6u, &kpd, sizeof(kpd));
                        if (rep < 9) stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                });
                DcP dcp{DsM, DsH, DsG, DsKc, 1u, 1u, DsM, 0u, 1e-6f, 0u, 0u, 0u};
                const BufferView dcrb[7] = {b_dco.view(), b_ddk.view(), b_dbk.view(), b_dx.view(), b_dln.view(), b_dxout.view(), b_dn.view()};
                const double us_10x_dcr = bench_fn([&]() {
                    for (int rep = 0; rep < 10; ++rep) {
                        stream->dispatch_threadgroups(pl_dcr, DsM, 1u, 1u, 256u, 1u, 1u, dcrb, 7u, &dcp, sizeof(dcp));
                        if (rep < 9) stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                });
                LinP fcp{DsM, DsH, 4u * DsH, 1u, 0u, 0u, 0u, DsH};
                const BufferView fcb4[7] = {b_dx.view(), b_dxout.view(), b_dco.view(), b_dn.view(), b_dw4.view(), b_dsc.view(), b_dco.view()};
                const double us_fc4 = bench_fn([&]() {
                    stream->dispatch_threadgroups(pl_g64_fc, ceil_u(DsH, 32u), 1u, 1u, 128u, 1u, 1u, fcb4, 7u, &fcp, sizeof(fcp));
                });
                TpP tpp{Vh, 7u, 64u, Vh};
                const BufferView t1b[3] = {b_ho.view(), b_s1i.view(), b_s1v.view()};
                const BufferView t2b[4] = {b_s1i.view(), b_s1v.view(), b_ci.view(), b_cv.view()};
                CsP csp{7u, 16u, 256u, 128u, 0u, 0u, 2, 1u, 30.0f, 0.0f, 1u, 7u, {128u, 0u, 0u, 0u}, 0.65f, 0.32f, 1u, 200704u};
                const BufferView csb[9] = {b_ci.view(), b_cv.view(), b_spr.view(), b_dcb.view(), b_scb.view(), b_ancid.view(), b_did.view(), b_dpr.view(), b_dk.view()};
                const double us_tail = bench_fn([&]() {
                    stream->dispatch_threadgroups(pl_t1, 64u, 7u, 1u, 256u, 1u, 1u, t1b, 3u, &tpp, sizeof(tpp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_t2, 7u, 1u, 1u, 256u, 1u, 1u, t2b, 4u, &tpp, sizeof(tpp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_cs, 1u, 1u, 1u, 256u, 1u, 1u, csb, 9u, &csp, sizeof(csp));
                });
                NvP nvp{Mh, Vh, Kh, 0u, 0u, 1u, 2688.0f, 0u};
                const BufferView nvb[6] = {b_hx.view(), b_hw4.view(), b_nsc.view(), b_namax.view(), b_hx.view(), b_ho.view()};
                const double us_nv4_h = bench_fn([&]() {
                    stream->dispatch_threadgroups(pl_nv4, ceil_u(Vh, 32u), 1u, 1u, 128u, 1u, 1u, nvb, 6u, &nvp, sizeof(nvp));
                }, 3);
                Fp8P fp8p{Mh, Vh, Kh, 0u, 1u, 0u, 1.0f, 0u};
                const BufferView fp8b[4] = {b_hx.view(), b_hfp8.view(), b_hsc.view(), b_ho.view()};
                const double us_fp8_h = bench_fn([&]() {
                    stream->dispatch_threadgroups(pl_fp8, ceil_u(Vh, 32u), 1u, 1u, 128u, 1u, 1u, fp8b, 4u, &fp8p, sizeof(fp8p));
                }, 3);

                std::printf("  [P8.2-HEAD2] M=7 N=200k K=2304: INT4_G64=%.1fus NVFP4_NAX=%.1fus FP8_NAX=%.1fus\n",
                            us_g64_h, us_nv4_h, us_fp8_h);
                std::printf("  [P8.2-STAGES M=8] 10xKpConv(I4=%.1fus I8=%.1fus) 10xConvResN=%.1fus FC_I4=%.1fus Tail(Top16+Sel)=%.1fus\n",
                            us_10x_kp4, us_10x_kp8, us_10x_dcr, us_fc4, us_tail);
            }
        }

        // Verify B=6 batched QK-RoPE + BlockAttn Single & Split-K + WriteKV-All5
        {
            constexpr uint32_t B6 = 6u, T2 = 2u, Nq = 32u, Nkv = 8u, Hd = 128u, Rcap = 260u, Win = 2048u;
            const uint32_t qdim = Nq * Hd, kvdim = Nkv * Hd;
            const uint64_t plane_elems = uint64_t(Rcap) * kvdim;
            const uint64_t slab_bytes  = 5ULL * 2ULL * plane_elems * 2ULL;

            std::vector<MetalBuffer> slabs(B6);
            for (uint32_t b = 0; b < B6; ++b) {
                CHECK(dev->alloc_shared(slab_bytes, 128, &slabs[b]).ok());
                std::memset(slabs[b].host_ptr, 0, slab_bytes);
            }
            MetalBuffer b_qkv, b_qn, b_kn, b_qr, b_ao, b_ml, b_acc, b_kvin;
            CHECK(dev->alloc_shared(B6 * T2 * (qdim + 2u * kvdim) * 2ULL, 128, &b_qkv).ok());
            CHECK(dev->alloc_shared(Hd * 2ULL, 128, &b_qn).ok());
            CHECK(dev->alloc_shared(Hd * 2ULL, 128, &b_kn).ok());
            CHECK(dev->alloc_shared(B6 * T2 * qdim * 2ULL, 128, &b_qr).ok());
            CHECK(dev->alloc_shared(B6 * T2 * qdim * 2ULL, 128, &b_ao).ok());
            CHECK(dev->alloc_shared(16u * Nq * 8u * sizeof(float) * 2ULL, 128, &b_ml).ok());
            CHECK(dev->alloc_shared(16u * Nq * 8u * Hd * sizeof(float), 128, &b_acc).ok());
            CHECK(dev->alloc_shared(5u * 3u * 2u * kvdim * 2ULL, 128, &b_kvin).ok());

            for (uint32_t d = 0; d < Hd; ++d) {
                static_cast<uint16_t*>(b_qn.host_ptr)[d] = f32_to_bf16_u16(0.9f + 0.001f * float(d));
                static_cast<uint16_t*>(b_kn.host_ptr)[d] = f32_to_bf16_u16(0.8f + 0.002f * float(d));
            }
            for (uint32_t i = 0; i < B6 * T2 * (qdim + 2u * kvdim); ++i) {
                static_cast<uint16_t*>(b_qkv.host_ptr)[i] = f32_to_bf16_u16(0.15f * float(int(i % 11u) - 5));
            }
            for (uint32_t i = 0; i < 5u * 3u * 2u * kvdim; ++i) {
                static_cast<uint16_t*>(b_kvin.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int(i % 9u) - 4));
            }

            // First test dflash_write_kv_all5 on slab[5] at layer 3, pos0=10, chunk=3
            W5P wp{3u, 10u, Nkv, Hd, Rcap, 5u, 1e-6f, 10000.0f};
            const BufferView wb[7] = {b_kvin.view(), b_kn.view(), b_kn.view(), b_kn.view(), b_kn.view(), b_kn.view(), slabs[5].view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_w5, 2u * Nkv, 3u, 5u, Hd, 1u, 1u, wb, 7u, &wp, sizeof(wp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);

            BRP brp{T2, Nq, Nkv, Hd, Rcap, B6, 3u, 0u, 1e-6f, 10000.0f, {}};
            for (uint32_t b = 0; b < B6; ++b) brp.pos0[b] = (b == 4u) ? 140u : (10u + b * 4u);
            // Seed prefill KV in slab[4] for split-k check (pos 0..139)
            {
                auto* s4p = static_cast<uint16_t*>(slabs[4].host_ptr);
                for (uint32_t pos = 0; pos < 140u; ++pos) {
                    for (uint32_t d = 0; d < kvdim; ++d) {
                        s4p[(2ULL * 3ULL + 0ULL) * plane_elems + pos * kvdim + d] = f32_to_bf16_u16(0.05f * std::sin(0.02f * float(pos + d)));
                        s4p[(2ULL * 3ULL + 1ULL) * plane_elems + pos * kvdim + d] = f32_to_bf16_u16(0.10f * std::cos(0.03f * float(pos + d)));
                    }
                }
            }
            BufferView rbufs[20];
            rbufs[0] = b_qkv.view(); rbufs[1] = b_qn.view(); rbufs[2] = b_kn.view(); rbufs[3] = b_qr.view();
            for (uint32_t b = 0; b < B6; ++b) rbufs[4u + b] = slabs[b].view();
            stream->dispatch_threadgroups(pl_rb, Nq + 2u * Nkv, T2, B6, Hd, 1u, 1u, rbufs, 20u, &brp, sizeof(brp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);

            // Run both single_batch (on b=0..3 where tot_k <= 20) AND split-K batch (on all B=6 incl b=4 tot_k=142)
            BAP bap{T2, Nq, Nkv, Hd, Rcap, Win, 2u, B6, 3u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
            for (uint32_t b = 0; b < B6; ++b) {
                bap.pos0[b] = brp.pos0[b];
                bap.vlo[b]  = (b == 4u) ? 0u : brp.pos0[b];
                bap.nsp[b]  = (b == 4u) ? 2u : 1u;
            }
            BufferView as1b[19];
            as1b[0] = b_qr.view(); as1b[1] = b_ml.view(); as1b[2] = b_acc.view();
            for (uint32_t b = 0; b < B6; ++b) as1b[3u + b] = slabs[b].view();
            stream->dispatch_threadgroups(pl_as1b, Nkv, 2u, B6, 128u, 1u, 1u, as1b, 19u, &bap, sizeof(bap));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            const BufferView acb[3] = {b_ml.view(), b_acc.view(), b_ao.view()};
            stream->dispatch_threadgroups(pl_acb, Nq, T2, B6, Hd, 1u, 1u, acb, 3u, &bap, sizeof(bap));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            std::vector<uint16_t> split_copy(B6 * T2 * qdim);
            std::memcpy(split_copy.data(), b_ao.host_ptr, split_copy.size() * 2ULL);

            // Compare B=3 single_batch vs split-K (for b=0..2 where pos0==vlo, nsp==1)
            bap.B = 3u;
            BufferView a1b[18];
            a1b[0] = b_qr.view(); a1b[1] = b_ao.view();
            for (uint32_t b = 0; b < 3u; ++b) a1b[2u + b] = slabs[b].view();
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_a1b, Nkv, 1u, 3u, 128u, 1u, 1u, a1b, 18u, &bap, sizeof(bap));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* p_ao = static_cast<const uint16_t*>(b_ao.host_ptr);
            for (uint32_t i = 0; i < 3u * T2 * qdim; ++i) {
                CHECK(std::fabs(bf_to_f(p_ao[i]) - bf_to_f(split_copy[i])) < 1e-3f);
            }
            // Spot-check split-K b=4 attn against CPU ref
            const auto* pqr = static_cast<const uint16_t*>(b_qr.host_ptr);
            const auto* s4p = static_cast<const uint16_t*>(slabs[4].host_ptr);
            const float asc = 1.0f / std::sqrt(float(Hd));
            for (uint32_t r = 0; r < T2; ++r) {
                const uint32_t hq = 5u, hk = hq / (Nq / Nkv);
                double mk = -1e30;
                std::vector<double> sc(142, 0.0);
                for (uint32_t kp = 0; kp < 142u; ++kp) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < Hd; ++d) {
                        dot += double(bf_to_f(pqr[((4u * T2 + r) * Nq + hq) * Hd + d])) *
                               double(bf_to_f(s4p[(2ULL * 3ULL + 0ULL) * plane_elems + kp * kvdim + hk * Hd + d]));
                    }
                    sc[kp] = dot * double(asc);
                    mk = std::max(mk, sc[kp]);
                }
                double se = 0.0;
                for (double& s : sc) { s = std::exp(s - mk); se += s; }
                for (uint32_t d = 0; d < Hd; d += 19u) {
                    double ref = 0.0;
                    for (uint32_t kp = 0; kp < 142u; ++kp) {
                        ref += (sc[kp] / se) * double(bf_to_f(s4p[(2ULL * 3ULL + 1ULL) * plane_elems + kp * kvdim + hk * Hd + d]));
                    }
                    const float got = bf_to_f(split_copy[((4u * T2 + r) * Nq + hq) * Hd + d]);
                    CHECK(std::fabs(got - float(ref)) < 5e-3f);
                }
            }

            // Stage benchmark at M=8 (B=1, T=8) for 5x QK-RoPE + 5x BlockAttn (SIMT vs NAX @ 256/1024, n_sp=4/8/16)
            {
                MetalPipeline pl_a1n, pl_as1n;
                CHECK(dev->get_pipeline("dflash_block_attn_single_nax", &pl_a1n).ok());
                CHECK(dev->get_pipeline("dflash_block_attn_s1_nax", &pl_as1n).ok());

                // Verify NAX single + split-K matches SIMT split-K on both B=6 (T=2) & B=1 (T=12 > 32 Q_M -> q_chunks=2)!
                {
                    MetalBuffer b_aon;
                    CHECK(dev->alloc_shared(B6 * T2 * qdim * 2ULL, 128, &b_aon).ok());
                    bap.B = 3u; bap.max_sp = 1u;
                    BufferView a1n[18];
                    a1n[0] = b_qr.view(); a1n[1] = b_aon.view();
                    for (uint32_t b = 0; b < 3u; ++b) a1n[2u + b] = slabs[b].view();
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_a1n, Nkv, 1u, 3u, 128u, 1u, 1u, a1n, 18u, &bap, sizeof(bap));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    const auto* pan = static_cast<const uint16_t*>(b_aon.host_ptr);
                    for (uint32_t i = 0; i < 3u * T2 * qdim; ++i) {
                        CHECK(std::fabs(bf_to_f(pan[i]) - bf_to_f(split_copy[i])) < 0.02f);
                    }

                    bap.B = B6; bap.max_sp = 2u;
                    as1b[1] = b_ml.view(); as1b[2] = b_acc.view();
                    BufferView acbn[3] = {b_ml.view(), b_acc.view(), b_aon.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_as1n, Nkv, 2u, B6, 128u, 1u, 1u, as1b, 19u, &bap, sizeof(bap));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_acb, Nq, T2, B6, Hd, 1u, 1u, acbn, 3u, &bap, sizeof(bap));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    for (uint32_t i = 0; i < B6 * T2 * qdim; ++i) {
                        CHECK(std::fabs(bf_to_f(pan[i]) - bf_to_f(split_copy[i])) < 0.02f);
                    }
                    bap.B = B6;
                }

                MetalBuffer b_slab1k, b_ml16, b_acc16;
                constexpr uint32_t R1k = 1024u;
                CHECK(dev->alloc_shared(5ULL * 2ULL * R1k * kvdim * 2ULL, 128, &b_slab1k).ok());
                CHECK(dev->alloc_shared(16u * Nq * 16u * sizeof(float) * 2ULL, 128, &b_ml16).ok());
                CHECK(dev->alloc_shared(16u * Nq * 16u * Hd * sizeof(float), 128, &b_acc16).ok());
                std::memset(b_slab1k.host_ptr, 0, b_slab1k.size);

                // Verify T=12 (`Q_M = 48 -> q_chunks=2`) NAX against SIMT on slab[4] (k=142)
                {
                    MetalBuffer b_qr12, b_ao_simt12, b_ao_nax12;
                    CHECK(dev->alloc_shared(12u * qdim * 2ULL, 128, &b_qr12).ok());
                    CHECK(dev->alloc_shared(12u * qdim * 2ULL, 128, &b_ao_simt12).ok());
                    CHECK(dev->alloc_shared(12u * qdim * 2ULL, 128, &b_ao_nax12).ok());
                    for (uint32_t i = 0; i < 12u * qdim; ++i) {
                        static_cast<uint16_t*>(b_qr12.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int(i % 9u) - 4));
                    }
                    BAP bp12{12u, Nq, Nkv, Hd, Rcap, Win, 2u, 1u, 3u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
                    bp12.pos0[0] = 140u; bp12.vlo[0] = 0u; bp12.nsp[0] = 2u;
                    BufferView ab12[19];
                    ab12[0] = b_qr12.view(); ab12[1] = b_ml16.view(); ab12[2] = b_acc16.view();
                    for (uint32_t b = 0; b < 16u; ++b) ab12[3u + b] = slabs[4].view();
                    const BufferView acs[3] = {b_ml16.view(), b_acc16.view(), b_ao_simt12.view()};
                    const BufferView acn[3] = {b_ml16.view(), b_acc16.view(), b_ao_nax12.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_as1b, Nkv, 2u, 1u, 128u, 1u, 1u, ab12, 19u, &bp12, sizeof(bp12));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_acb, Nq, 12u, 1u, Hd, 1u, 1u, acs, 3u, &bp12, sizeof(bp12));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_as1n, Nkv, 2u, 2u, 128u, 1u, 1u, ab12, 19u, &bp12, sizeof(bp12));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_acb, Nq, 12u, 1u, Hd, 1u, 1u, acn, 3u, &bp12, sizeof(bp12));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    const auto* ps12 = static_cast<const uint16_t*>(b_ao_simt12.host_ptr);
                    const auto* pn12 = static_cast<const uint16_t*>(b_ao_nax12.host_ptr);
                    for (uint32_t i = 0; i < 12u * qdim; ++i) {
                        CHECK(std::fabs(bf_to_f(pn12[i]) - bf_to_f(ps12[i])) < 0.02f);
                    }
                }

                auto bench_b = [&](auto&& fn, int iters = 5) -> double {
                    double tot = 0.0;
                    for (int it = 0; it <= iters; ++it) {
                        CHECK(stream->begin_frame().ok());
                        fn();
                        CHECK(stream->commit(&ev).ok());
                        CHECK(stream->wait_event(ev).ok());
                        if (it > 0) tot += stream->last_gpu_duration_us();
                    }
                    return tot / iters;
                };
                BRP br8{8u, Nq, Nkv, Hd, R1k, 1u, 0u, 0u, 1e-6f, 10000.0f, {}};
                br8.pos0[0] = 250u;
                BufferView rb8[20];
                rb8[0] = b_qkv.view(); rb8[1] = b_qn.view(); rb8[2] = b_kn.view(); rb8[3] = b_qr.view();
                for (uint32_t b = 0; b < 16u; ++b) rb8[4u + b] = b_slab1k.view();
                const double us_5x_rope = bench_b([&]() {
                    for (uint32_t l = 0; l < 5u; ++l) {
                        br8.layer_idx = l;
                        stream->dispatch_threadgroups(pl_rb, Nq + 2u * Nkv, 8u, 1u, Hd, 1u, 1u, rb8, 20u, &br8, sizeof(br8));
                        if (l < 4u) stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                });
                auto bench_attn = [&](const MetalPipeline& pl_s1k, uint32_t pos0, uint32_t nsp) -> double {
                    BAP bp8{8u, Nq, Nkv, Hd, R1k, Win, nsp, 1u, 0u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
                    bp8.pos0[0] = pos0; bp8.vlo[0] = 0u; bp8.nsp[0] = nsp;
                    BufferView ab1[19];
                    ab1[0] = b_qr.view(); ab1[1] = b_ml16.view(); ab1[2] = b_acc16.view();
                    for (uint32_t b = 0; b < 16u; ++b) ab1[3u + b] = b_slab1k.view();
                    const BufferView ab2[3] = {b_ml16.view(), b_acc16.view(), b_ao.view()};
                    return bench_b([&]() {
                        for (uint32_t l = 0; l < 5u; ++l) {
                            bp8.layer_idx = l;
                            stream->dispatch_threadgroups(pl_s1k, Nkv, nsp, 1u, 128u, 1u, 1u, ab1, 19u, &bp8, sizeof(bp8));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            stream->dispatch_threadgroups(pl_acb, Nq, 8u, 1u, Hd, 1u, 1u, ab2, 3u, &bp8, sizeof(bp8));
                            if (l < 4u) stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                    });
                };
                const double us_attn_s1024_8 = bench_attn(pl_as1b, 1016u, 8u);
                const double us_attn_n256_4  = bench_attn(pl_as1n, 248u, 4u);
                const double us_attn_n1024_8 = bench_attn(pl_as1n, 1016u, 8u);
                const double us_attn_n1024_16= bench_attn(pl_as1n, 1016u, 16u);
                std::printf("  [P8.2-ATTN M=8] 5xRoPE=%.1fus | 5xAttn SIMT_1k(sp8)=%.1fus | NAX_256(sp4)=%.1fus NAX_1k(sp8)=%.1fus NAX_1k(sp16)=%.1fus\n",
                            us_5x_rope, us_attn_s1024_8, us_attn_n256_4, us_attn_n1024_8, us_attn_n1024_16);
            }
        }
        std::printf("  [P8.2] DFlash2 G=64 INT4 + Fused KP-DynConv + BuildNorm + WriteKVAll5 + B=6 Batched Attn exact!\n");
    }

    // [P8.4] DSpark Batched Loop Blend Fused `gf_y_norm` (`-72 dispatches+barriers/step`) Parity & Speed
    {
        struct DsbLoopP {
            uint32_t B, D, S, Sd, G, q_down, q_gain, q_forget;
            float    eps, src_eps;
        };
        MetalPipeline pl_gfy, pl_norm, pl_gfyn;
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y", &pl_gfy).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_norm", &pl_norm).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_norm", &pl_gfyn).ok());

        constexpr uint32_t R = 16u, D = 2304u, S = 3u, G = 64u, Ntx = (D + 31u) / 32u;
        MetalBuffer b_dest, b_msg, b_hin, b_gd, b_gs, b_fd, b_fs, b_y, b_ss, b_ctr, b_nw;
        MetalBuffer b_x_ref[3], b_x_fus[3];
        CHECK(dev->alloc_shared(S * R * D * sizeof(float), 128, &b_dest).ok());
        CHECK(dev->alloc_shared(S * R * D * sizeof(float), 128, &b_msg).ok());
        CHECK(dev->alloc_shared(S * R * G * 2ULL, 128, &b_hin).ok());
        CHECK(dev->alloc_shared(D * G, 128, &b_gd).ok());
        CHECK(dev->alloc_shared(D * sizeof(float), 128, &b_gs).ok());
        CHECK(dev->alloc_shared(D * G, 128, &b_fd).ok());
        CHECK(dev->alloc_shared(D * sizeof(float), 128, &b_fs).ok());
        CHECK(dev->alloc_shared(S * R * D * sizeof(float), 128, &b_y).ok());
        CHECK(dev->alloc_shared(S * R * Ntx * sizeof(float), 128, &b_ss).ok());
        CHECK(dev->alloc_shared(256u, 128, &b_ctr).ok());
        CHECK(dev->alloc_shared(D * 2ULL, 128, &b_nw).ok());
        for (uint32_t s = 0; s < S; ++s) {
            CHECK(dev->alloc_shared(R * D * 2ULL, 128, &b_x_ref[s]).ok());
            CHECK(dev->alloc_shared(R * D * 2ULL, 128, &b_x_fus[s]).ok());
        }
        std::memset(b_ctr.host_ptr, 0, b_ctr.size);
        for (uint32_t i = 0; i < S * R * D; ++i) {
            static_cast<float*>(b_dest.host_ptr)[i] = 0.05f * float(int(i % 13u) - 6);
            static_cast<float*>(b_msg.host_ptr)[i]  = 0.04f * float(int((i * 3u) % 11u) - 5);
        }
        for (uint32_t i = 0; i < S * R * G; ++i) {
            static_cast<uint16_t*>(b_hin.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int(i % 9u) - 4));
        }
        for (uint32_t i = 0; i < D * G; ++i) {
            static_cast<uint8_t*>(b_gd.host_ptr)[i] = 0x38; // FP8 1.0
            static_cast<uint8_t*>(b_fd.host_ptr)[i] = 0x3C; // FP8 1.5
        }
        for (uint32_t i = 0; i < D; ++i) {
            static_cast<float*>(b_gs.host_ptr)[i] = 0.002f * float((i % 7u) + 1u);
            static_cast<float*>(b_fs.host_ptr)[i] = 0.0015f * float((i % 5u) + 1u);
            static_cast<uint16_t*>(b_nw.host_ptr)[i] = f32_to_bf16_u16(0.95f + 0.01f * float(i % 9u));
        }

        auto bf_f = [](uint16_t u) -> float {
            uint32_t bits = uint32_t(u) << 16; float f = 0.0f; std::memcpy(&f, &bits, sizeof(f)); return f;
        };
        for (uint32_t Btest : {1u, 4u, 16u}) {
            DsbLoopP lp{Btest, D, S, S, G, 4u, 4u, 4u, 1e-6f, 1e-6f};
            const BufferView gb[17] = {
                b_dest.view(), b_msg.view(), b_hin.view(),
                b_gd.view(), b_gs.view(), b_fd.view(), b_fs.view(),
                b_gd.view(), b_gs.view(), b_fd.view(), b_fs.view(),
                b_gd.view(), b_gs.view(), b_fd.view(), b_fs.view(),
                b_y.view(), b_ss.view(),
            };
            const BufferView nb[8] = {
                b_y.view(), b_ss.view(),
                b_nw.view(), b_nw.view(), b_nw.view(),
                b_x_ref[0].view(), b_x_ref[1].view(), b_x_ref[2].view(),
            };
            const BufferView gnb[24] = {
                b_dest.view(), b_msg.view(), b_hin.view(),
                b_gd.view(), b_gs.view(), b_fd.view(), b_fs.view(),
                b_gd.view(), b_gs.view(), b_fd.view(), b_fs.view(),
                b_gd.view(), b_gs.view(), b_fd.view(), b_fs.view(),
                b_y.view(), b_ss.view(), b_ctr.view(),
                b_nw.view(), b_nw.view(), b_nw.view(),
                b_x_fus[0].view(), b_x_fus[1].view(), b_x_fus[2].view(),
            };
            uint64_t ev = 0;
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_gfy, Ntx, S, 1u, 256u, 1u, 1u, gb, 17u, &lp, sizeof(lp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_norm, Btest, S, 1u, 256u, 1u, 1u, nb, 8u, &lp, sizeof(lp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_gfyn, Ntx, S, 1u, 256u, 1u, 1u, gnb, 24u, &lp, sizeof(lp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            for (uint32_t s = 0; s < S; ++s) {
                const auto* pr = static_cast<const uint16_t*>(b_x_ref[s].host_ptr);
                const auto* pf = static_cast<const uint16_t*>(b_x_fus[s].host_ptr);
                for (uint32_t i = 0; i < Btest * D; ++i) {
                    if (std::fabs(bf_f(pr[i]) - bf_f(pf[i])) > 5e-3f) {
                        std::fprintf(stderr, "FAIL P8.4 B=%u s=%u i=%u ref=%.5f fus=%.5f\n", Btest, s, i, bf_f(pr[i]), bf_f(pf[i]));
                        return 1;
                    }
                }
                CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[s] == 0u);
            }
        }
        std::printf("  [P8.4] DSpark fused dspark_batch_loop_gf_y_norm (B=1,4,16 x S=3, -72 disp/step) exact!\n");
    }

    // [P8.2b] DFlash2 Pass-2 Fusions (`BN=64 INT4 head`, `qkv_rope_ring`, `proj_conv_res_norm`,
    // `block_attn_fused_nax`, `topk16_fused_bf16`) Exact Parity & Speed
    {
        uint64_t ev = 0;
        auto bf_to_f = [](uint16_t u) -> float {
            uint32_t bits = uint32_t(u) << 16; float f = 0.0f; std::memcpy(&f, &bits, sizeof(f)); return f;
        };
        auto bench_p2 = [&](auto&& fn, int iters = 5) -> double {
            uint64_t bev = 0;
            double tot = 0.0;
            for (int it = 0; it <= iters; ++it) {
                CHECK(stream->begin_frame().ok());
                fn();
                CHECK(stream->commit(&bev).ok());
                CHECK(stream->wait_event(bev).ok());
                if (it > 0) tot += stream->last_gpu_duration_us();
            }
            return tot / iters;
        };

        MetalPipeline pl_g64, pl_bn64, pl_i8, pl_rb, pl_qri8, pl_qri4, pl_dcr, pl_pcni8, pl_pcni4;
        MetalPipeline pl_as1n, pl_acb, pl_afn, pl_t1, pl_t2, pl_tf;
        CHECK(dev->get_pipeline("dflash_linear_nax_int4_g64", &pl_g64).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_int4_bn64", &pl_bn64).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_int8", &pl_i8).ok());
        CHECK(dev->get_pipeline("dflash_qk_rope_write_ring_batch", &pl_rb).ok());
        CHECK(dev->get_pipeline("dflash_qkv_rope_ring_int8", &pl_qri8).ok());
        CHECK(dev->get_pipeline("dflash_qkv_rope_ring_int4", &pl_qri4).ok());
        CHECK(dev->get_pipeline("dflash_dyn_conv_res_norm_bf16", &pl_dcr).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_norm_int8", &pl_pcni8).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_norm_int4", &pl_pcni4).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_s1_nax", &pl_as1n).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_comb_batch", &pl_acb).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_fused_nax", &pl_afn).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage1_bf16", &pl_t1).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage2", &pl_t2).ok());
        CHECK(dev->get_pipeline("dflash_topk16_fused_bf16", &pl_tf).ok());

        // 1. BN=64 INT4 head parity (G=64 & G=32) + M=7 N=200058 K=2304 speed
        struct LinP { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };
        {
            constexpr uint32_t M = 7u, N = 192u, K = 256u;
            MetalBuffer b_x, b_w4, b_sc32, b_sc64, b_o32, b_o64;
            CHECK(dev->alloc_shared(M * K * 2ULL, 128, &b_x).ok());
            CHECK(dev->alloc_shared(N * (K / 2u), 128, &b_w4).ok());
            CHECK(dev->alloc_shared((K / 32u) * N * sizeof(float), 128, &b_sc32).ok());
            CHECK(dev->alloc_shared((K / 64u) * N * sizeof(float), 128, &b_sc64).ok());
            CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_o32).ok());
            CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_o64).ok());
            for (uint32_t i = 0; i < M * K; ++i) {
                static_cast<uint16_t*>(b_x.host_ptr)[i] = f32_to_bf16_u16(0.15f * float(int((i * 5u) % 13u) - 6));
            }
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t kb = 0; kb < K / 2u; ++kb) {
                    int q0 = int((r * 7u + 2u * kb) % 13u) - 6;
                    int q1 = int((r * 11u + 2u * kb + 1u) % 13u) - 6;
                    static_cast<uint8_t*>(b_w4.host_ptr)[r * (K / 2u) + kb] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
            for (uint32_t g = 0; g < K / 32u; ++g) {
                for (uint32_t r = 0; r < N; ++r) {
                    static_cast<float*>(b_sc32.host_ptr)[g * N + r] = 0.02f * float(((g + r) % 7u) + 1u);
                }
            }
            for (uint32_t g = 0; g < K / 64u; ++g) {
                for (uint32_t r = 0; r < N; ++r) {
                    static_cast<float*>(b_sc64.host_ptr)[g * N + r] = 0.03f * float(((g + r) % 5u) + 1u);
                }
            }
            for (uint32_t gsz : {64u, 32u}) {
                const MetalBuffer& scb = (gsz == 32u) ? b_sc32 : b_sc64;
                LinP lp{M, N, K, 1u, 0u, 0u, 0u, N | ((gsz == 32u) ? 0x80000000u : 0u)};
                const BufferView b32[5] = {b_x.view(), b_w4.view(), scb.view(), b_x.view(), b_o32.view()};
                const BufferView b64[5] = {b_x.view(), b_w4.view(), scb.view(), b_x.view(), b_o64.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_g64, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, b32, 5u, &lp, sizeof(lp));
                stream->dispatch_threadgroups(pl_bn64, ceil_u(N, 64u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, b64, 5u, &lp, sizeof(lp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                for (uint32_t i = 0; i < M * N; ++i) {
                    const float ref = bf_to_f(static_cast<const uint16_t*>(b_o32.host_ptr)[i]);
                    const float fus = bf_to_f(static_cast<const uint16_t*>(b_o64.host_ptr)[i]);
                    CHECK(std::fabs(ref - fus) <= 1e-2f);
                }
            }
            MetalBuffer b_hx, b_hw, b_hs, b_ho;
            constexpr uint32_t Mh = 7u, Vh = 200058u, Kh = 2304u;
            CHECK(dev->alloc_shared(Mh * Kh * 2ULL, 128, &b_hx).ok());
            CHECK(dev->alloc_shared(Vh * (Kh / 2u), 128, &b_hw).ok());
            CHECK(dev->alloc_shared((Kh / 64u) * Vh * sizeof(float), 128, &b_hs).ok());
            CHECK(dev->alloc_shared(Mh * Vh * 2ULL, 128, &b_ho).ok());
            std::memset(b_hx.host_ptr, 0, b_hx.size);
            std::memset(b_hw.host_ptr, 1, b_hw.size);
            std::memset(b_hs.host_ptr, 0, b_hs.size);
            LinP hlp{Mh, Vh, Kh, 1u, 0u, 0u, 0u, Vh};
            const BufferView hb[5] = {b_hx.view(), b_hw.view(), b_hs.view(), b_hx.view(), b_ho.view()};
            const double us_bn64 = bench_p2([&]() {
                stream->dispatch_threadgroups(pl_bn64, ceil_u(Vh, 64u), ceil_u(Mh, 16u), 1u, 128u, 1u, 1u, hb, 5u, &hlp, sizeof(hlp));
            }, 3);
            std::printf("  [P8.2b-HEAD] M=7 N=200k K=2304 INT4_BN64=%.1fus\n", us_bn64);
        }

        // 2. Fused QKV + QK-Norm + RoPE + Ring Write (INT8 & INT4 G=64/G=32) vs linear + qk_rope_batch
        {
            struct BRP { uint32_t T, n_q, n_kv, hd, ring_cap, B, layer_idx, pad0; float eps, theta; uint32_t pos0[16]; };
            struct QrP { uint32_t T, H, n_q, n_kv, hd, ring_cap, B, layer_idx, has_sc, sc_stride, gshift, p0; float eps, theta; uint32_t pos0[16]; };
            constexpr uint32_t B = 3u, T = 3u, M = B * T, H = 256u, n_q = 16u, n_kv = 4u, hd = 128u, Rcap = 64u;
            constexpr uint32_t q_dim = n_q * hd, kv_dim = n_kv * hd, Nqkv = q_dim + 2u * kv_dim;
            const uint64_t slab_bytes = 5ULL * 2ULL * Rcap * kv_dim * 2ULL;
            MetalBuffer b_x, b_w8, b_sc8, b_w4, b_sc4_64, b_sc4_32, b_qn, b_kn, b_qkv, b_qr_ref, b_qr_fus;
            MetalBuffer slabs_ref[3], slabs_fus[3];
            CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_x).ok());
            CHECK(dev->alloc_shared(Nqkv * H, 128, &b_w8).ok());
            CHECK(dev->alloc_shared(Nqkv * sizeof(float), 128, &b_sc8).ok());
            CHECK(dev->alloc_shared(Nqkv * (H / 2u), 128, &b_w4).ok());
            CHECK(dev->alloc_shared((H / 64u) * Nqkv * sizeof(float), 128, &b_sc4_64).ok());
            CHECK(dev->alloc_shared((H / 32u) * Nqkv * sizeof(float), 128, &b_sc4_32).ok());
            CHECK(dev->alloc_shared(hd * 2ULL, 128, &b_qn).ok());
            CHECK(dev->alloc_shared(hd * 2ULL, 128, &b_kn).ok());
            CHECK(dev->alloc_shared(M * Nqkv * 2ULL, 128, &b_qkv).ok());
            CHECK(dev->alloc_shared(M * q_dim * 2ULL, 128, &b_qr_ref).ok());
            CHECK(dev->alloc_shared(M * q_dim * 2ULL, 128, &b_qr_fus).ok());
            for (uint32_t b = 0; b < B; ++b) {
                CHECK(dev->alloc_shared(slab_bytes, 128, &slabs_ref[b]).ok());
                CHECK(dev->alloc_shared(slab_bytes, 128, &slabs_fus[b]).ok());
                std::memset(slabs_ref[b].host_ptr, 0, slab_bytes);
                std::memset(slabs_fus[b].host_ptr, 0, slab_bytes);
            }
            for (uint32_t i = 0; i < M * H; ++i) static_cast<uint16_t*>(b_x.host_ptr)[i] = f32_to_bf16_u16(0.12f * float(int((i * 3u) % 11u) - 5));
            for (uint32_t i = 0; i < Nqkv * H; ++i) static_cast<int8_t*>(b_w8.host_ptr)[i] = int8_t(int((i * 7u) % 21u) - 10);
            for (uint32_t r = 0; r < Nqkv; ++r) {
                static_cast<float*>(b_sc8.host_ptr)[r] = 0.01f * float((r % 9u) + 1u);
                for (uint32_t kb = 0; kb < H / 2u; ++kb) {
                    int q0 = int((r * 5u + 2u * kb) % 13u) - 6;
                    int q1 = int((r * 9u + 2u * kb + 1u) % 13u) - 6;
                    static_cast<uint8_t*>(b_w4.host_ptr)[r * (H / 2u) + kb] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
            for (uint32_t g = 0; g < H / 64u; ++g)
                for (uint32_t r = 0; r < Nqkv; ++r)
                    static_cast<float*>(b_sc4_64.host_ptr)[g * Nqkv + r] = 0.02f * float(((g + r) % 7u) + 1u);
            for (uint32_t g = 0; g < H / 32u; ++g)
                for (uint32_t r = 0; r < Nqkv; ++r)
                    static_cast<float*>(b_sc4_32.host_ptr)[g * Nqkv + r] = 0.02f * float(((g + r) % 5u) + 1u);
            for (uint32_t i = 0; i < hd; ++i) {
                static_cast<uint16_t*>(b_qn.host_ptr)[i] = f32_to_bf16_u16(0.9f + 0.01f * float(i % 11u));
                static_cast<uint16_t*>(b_kn.host_ptr)[i] = f32_to_bf16_u16(1.1f - 0.01f * float(i % 7u));
            }

            BRP brp{T, n_q, n_kv, hd, Rcap, B, 2u, 0u, 1e-6f, 10000.0f, {10u, 27u, 55u}};
            QrP qrp{T, H, n_q, n_kv, hd, Rcap, B, 2u, 1u, Nqkv, 6u, 0u, 1e-6f, 10000.0f, {10u, 27u, 55u}};
            auto check_qr = [&](const MetalPipeline& pl_l, const MetalPipeline& pl_f, const MetalBuffer& wb, const MetalBuffer& scb, uint32_t lpad0, uint32_t gsh) {
                LinP lp{M, Nqkv, H, 1u, 0u, 0u, 0u, lpad0};
                const BufferView lb[5] = {b_x.view(), wb.view(), scb.view(), b_x.view(), b_qkv.view()};
                BufferView rbufs[20];
                rbufs[0] = b_qkv.view(); rbufs[1] = b_qn.view(); rbufs[2] = b_kn.view(); rbufs[3] = b_qr_ref.view();
                for (uint32_t b = 0; b < 16u; ++b) rbufs[4u + b] = slabs_ref[b % B].view();
                BufferView fbufs[22];
                fbufs[0] = b_x.view(); fbufs[1] = wb.view(); fbufs[2] = scb.view();
                fbufs[3] = b_qn.view(); fbufs[4] = b_kn.view(); fbufs[5] = b_qr_fus.view();
                for (uint32_t b = 0; b < 16u; ++b) fbufs[6u + b] = slabs_fus[b % B].view();
                qrp.gshift = gsh;
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_l, ceil_u(Nqkv, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, lb, 5u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_rb, n_q + 2u * n_kv, T, B, hd, 1u, 1u, rbufs, 20u, &brp, sizeof(brp));
                stream->dispatch_threadgroups(pl_f, n_q + 2u * n_kv, 1u, 1u, 128u, 1u, 1u, fbufs, 22u, &qrp, sizeof(qrp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                for (uint32_t i = 0; i < M * q_dim; ++i) {
                    const float ref = bf_to_f(static_cast<const uint16_t*>(b_qr_ref.host_ptr)[i]);
                    const float fus = bf_to_f(static_cast<const uint16_t*>(b_qr_fus.host_ptr)[i]);
                    CHECK(std::fabs(ref - fus) < 0.05f);
                }
                for (uint32_t b = 0; b < B; ++b) {
                    const auto* pr = static_cast<const uint16_t*>(slabs_ref[b].host_ptr);
                    const auto* pf = static_cast<const uint16_t*>(slabs_fus[b].host_ptr);
                    for (uint64_t i = 0; i < slab_bytes / 2ULL; ++i) {
                        CHECK(std::fabs(bf_to_f(pr[i]) - bf_to_f(pf[i])) < 0.05f);
                    }
                }
                return 0;
            };
            if (check_qr(pl_i8,  pl_qri8, b_w8, b_sc8, 0u, 6u) != 0) return 1;
            if (check_qr(pl_g64, pl_qri4, b_w4, b_sc4_64, Nqkv, 6u) != 0) return 1;
            if (check_qr(pl_g64, pl_qri4, b_w4, b_sc4_32, Nqkv | 0x80000000u, 5u) != 0) return 1;
        }

        // 3. Fused Proj + Conv + Residual + RMSNorm (INT8 & INT4, pack_k=0 and pack_k=3)
        {
            struct DcP { uint32_t T, H, G, K_conv, branch_idx, add_res, seq_len, pack_k; float eps; uint32_t p0, p1, p2; };
            struct PcP { uint32_t M, H, K, has_sc, sc_stride, gshift, G, K_conv, seq_len, pack_k; float eps; uint32_t p0; };
            constexpr uint32_t B = 2u, T = 4u, M = B * T, H = 256u, K = 256u, G = 16u, Kc = 2u;
            const uint32_t n_tgs = ceil_u(H, 32u);
            MetalBuffer b_x, b_w8, b_sc8, b_w4, b_sc4, b_bk, b_dkp, b_res, b_ln, b_yref, b_rref, b_nref, b_rfus, b_nfus, b_ss, b_ctr;
            CHECK(dev->alloc_shared(M * K * 2ULL, 128, &b_x).ok());
            CHECK(dev->alloc_shared(H * K, 128, &b_w8).ok());
            CHECK(dev->alloc_shared(H * sizeof(float), 128, &b_sc8).ok());
            CHECK(dev->alloc_shared(H * (K / 2u), 128, &b_w4).ok());
            CHECK(dev->alloc_shared((K / 64u) * H * sizeof(float), 128, &b_sc4).ok());
            CHECK(dev->alloc_shared(2u * Kc * H * 2ULL, 128, &b_bk).ok());
            CHECK(dev->alloc_shared(M * 2u * Kc * G * 2ULL, 128, &b_dkp).ok());
            CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_res).ok());
            CHECK(dev->alloc_shared(H * 2ULL, 128, &b_ln).ok());
            CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_yref).ok());
            CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_rref).ok());
            CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_nref).ok());
            CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_rfus).ok());
            CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_nfus).ok());
            CHECK(dev->alloc_shared(M * n_tgs * sizeof(float), 128, &b_ss).ok());
            CHECK(dev->alloc_shared(256u, 128, &b_ctr).ok());
            std::memset(b_ctr.host_ptr, 0, b_ctr.size);
            for (uint32_t i = 0; i < M * K; ++i) static_cast<uint16_t*>(b_x.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int((i * 5u) % 13u) - 6));
            for (uint32_t i = 0; i < H * K; ++i) static_cast<int8_t*>(b_w8.host_ptr)[i] = int8_t(int((i * 3u) % 19u) - 9);
            for (uint32_t r = 0; r < H; ++r) {
                static_cast<float*>(b_sc8.host_ptr)[r] = 0.01f * float((r % 7u) + 1u);
                static_cast<uint16_t*>(b_ln.host_ptr)[r] = f32_to_bf16_u16(0.95f + 0.01f * float(r % 9u));
                for (uint32_t kb = 0; kb < K / 2u; ++kb) {
                    int q0 = int((r * 7u + kb) % 13u) - 6, q1 = int((r * 3u + kb + 1u) % 13u) - 6;
                    static_cast<uint8_t*>(b_w4.host_ptr)[r * (K / 2u) + kb] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
            for (uint32_t g = 0; g < K / 64u; ++g)
                for (uint32_t r = 0; r < H; ++r)
                    static_cast<float*>(b_sc4.host_ptr)[g * H + r] = 0.02f * float(((g + r) % 7u) + 1u);
            for (uint32_t i = 0; i < 2u * Kc * H; ++i) static_cast<uint16_t*>(b_bk.host_ptr)[i] = f32_to_bf16_u16(0.25f + 0.02f * float(i % 9u));
            for (uint32_t i = 0; i < M * 2u * Kc * G; ++i) static_cast<uint16_t*>(b_dkp.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int(i % 7u) - 3));
            for (uint32_t i = 0; i < M * H; ++i) static_cast<uint16_t*>(b_res.host_ptr)[i] = f32_to_bf16_u16(0.08f * float(int(i % 9u) - 4));

            for (uint32_t pk : {0u, 3u}) {
                auto check_pcn = [&](const MetalPipeline& pl_l, const MetalPipeline& pl_f, const MetalBuffer& wb, const MetalBuffer& scb, uint32_t lp0) {
                    LinP lp{M, H, K, 1u, 0u, 0u, 0u, lp0};
                    DcP dcp{M, H, G, Kc, 1u, 1u, T, pk, 1e-6f, 0u, 0u, 0u};
                    PcP pcp{M, H, K, 1u, H, 6u, G, Kc, T, pk, 1e-6f, 0u};
                    const BufferView lb[5] = {b_x.view(), wb.view(), scb.view(), b_x.view(), b_yref.view()};
                    const BufferView db[7] = {b_yref.view(), b_dkp.view(), b_bk.view(), b_res.view(), b_ln.view(), b_rref.view(), b_nref.view()};
                    const BufferView fb[11] = {b_x.view(), wb.view(), scb.view(), b_bk.view(), b_dkp.view(), b_res.view(), b_ln.view(), b_rfus.view(), b_ss.view(), b_ctr.view(), b_nfus.view()};
                    std::memset(b_nfus.host_ptr, 0, b_nfus.size);
                    std::memset(b_nref.host_ptr, 0, b_nref.size);
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_l, n_tgs, ceil_u(M, 16u), 1u, 128u, 1u, 1u, lb, 5u, &lp, sizeof(lp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_dcr, M, 1u, 1u, 256u, 1u, 1u, db, 7u, &dcp, sizeof(dcp));
                    stream->dispatch_threadgroups(pl_f, n_tgs, 1u, 1u, 128u, 1u, 1u, fb, 11u, &pcp, sizeof(pcp));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[0] == 0u);
                    for (uint32_t i = 0; i < M * H; ++i) {
                        CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_rref.host_ptr)[i]) -
                                        bf_to_f(static_cast<const uint16_t*>(b_rfus.host_ptr)[i])) < 0.05f);
                    }
                    const uint32_t n_rows = (pk > 0u) ? (B * pk) : M;
                    for (uint32_t i = 0; i < n_rows * H; ++i) {
                        CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_nref.host_ptr)[i]) -
                                        bf_to_f(static_cast<const uint16_t*>(b_nfus.host_ptr)[i])) < 0.05f);
                    }
                    return 0;
                };
                if (check_pcn(pl_i8,  pl_pcni8, b_w8, b_sc8, 0u) != 0) return 1;
                if (check_pcn(pl_g64, pl_pcni4, b_w4, b_sc4, H) != 0) return 1;
            }
        }

        // 4. Fused split-K NAX Attention + inline combine (`B=6 T=2` and `B=1 T=12 q_chunks=2`)
        {
            struct BAP { uint32_t T, n_q, n_kv, hd, ring_cap, win, max_sp, B, layer_idx; float sc; uint32_t pos0[16], vlo[16], nsp[16]; };
            constexpr uint32_t Nq = 32u, Nkv = 8u, Hd = 128u, Rcap = 256u, Win = 2048u;
            const uint32_t qdim = Nq * Hd, kvdim = Nkv * Hd;
            MetalBuffer b_qr, b_ml, b_acc, b_ao_ref, b_ao_fus, b_ctr, slabs[6];
            CHECK(dev->alloc_shared(12u * qdim * 2ULL, 128, &b_qr).ok());
            CHECK(dev->alloc_shared(16u * Nq * 12u * sizeof(float) * 2ULL, 128, &b_ml).ok());
            CHECK(dev->alloc_shared(16u * Nq * 12u * Hd * sizeof(float), 128, &b_acc).ok());
            CHECK(dev->alloc_shared(12u * qdim * 2ULL, 128, &b_ao_ref).ok());
            CHECK(dev->alloc_shared(12u * qdim * 2ULL, 128, &b_ao_fus).ok());
            CHECK(dev->alloc_shared(1024u, 128, &b_ctr).ok());
            std::memset(b_ctr.host_ptr, 0, b_ctr.size);
            for (uint32_t i = 0; i < 12u * qdim; ++i) static_cast<uint16_t*>(b_qr.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int(i % 9u) - 4));
            for (uint32_t b = 0; b < 6u; ++b) {
                CHECK(dev->alloc_shared(5ULL * 2ULL * Rcap * kvdim * 2ULL, 128, &slabs[b]).ok());
                auto* sp = static_cast<uint16_t*>(slabs[b].host_ptr);
                for (uint64_t i = 0; i < 5ULL * 2ULL * Rcap * kvdim; ++i) sp[i] = f32_to_bf16_u16(0.05f * float(int((i + b) % 11u) - 5));
            }
            for (uint32_t tc : {0u, 1u}) {
                const uint32_t B = (tc == 0u) ? 6u : 1u, T = (tc == 0u) ? 2u : 12u, max_sp = 4u;
                const uint32_t gqa = Nq / Nkv, q_chunks = ceil_u(gqa * T, 32u);
                BAP bp{T, Nq, Nkv, Hd, Rcap, Win, max_sp, B, 2u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
                for (uint32_t b = 0; b < B; ++b) { bp.pos0[b] = 180u + b * 4u; bp.vlo[b] = 0u; bp.nsp[b] = 4u; }
                BufferView ab1[19], abf[21];
                ab1[0] = b_qr.view(); ab1[1] = b_ml.view(); ab1[2] = b_acc.view();
                abf[0] = b_qr.view(); abf[1] = b_ml.view(); abf[2] = b_acc.view(); abf[3] = b_ao_fus.view(); abf[4] = b_ctr.view();
                for (uint32_t b = 0; b < 16u; ++b) { ab1[3u + b] = slabs[b % B].view(); abf[5u + b] = slabs[b % B].view(); }
                const BufferView ab2[3] = {b_ml.view(), b_acc.view(), b_ao_ref.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_as1n, Nkv, max_sp, B * q_chunks, 128u, 1u, 1u, ab1, 19u, &bp, sizeof(bp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_acb, Nq, T, B, Hd, 1u, 1u, ab2, 3u, &bp, sizeof(bp));
                stream->dispatch_threadgroups(pl_afn, Nkv, max_sp, B * q_chunks, 128u, 1u, 1u, abf, 21u, &bp, sizeof(bp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                for (uint32_t c = 0; c < B * q_chunks * Nkv; ++c) CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[c] == 0u);
                for (uint32_t i = 0; i < B * T * qdim; ++i) {
                    CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_ao_ref.host_ptr)[i]) -
                                    bf_to_f(static_cast<const uint16_t*>(b_ao_fus.host_ptr)[i])) < 1e-2f);
                }
            }
        }

        // 5. Fused Top-16 BF16 (`stage1+stage2` in 1 dispatch, M=7, V=200058 + ties)
        {
            struct TpP { uint32_t vocab_size, num_rows, num_chunks, row_stride; };
            constexpr uint32_t M = 7u, V = 200058u, Chunks = 64u;
            MetalBuffer b_lg, b_s1i, b_s1v, b_ci_ref, b_cv_ref, b_ci_fus, b_cv_fus, b_ctr;
            CHECK(dev->alloc_shared(M * V * 2ULL, 128, &b_lg).ok());
            CHECK(dev->alloc_shared(M * Chunks * 16u * sizeof(int32_t), 128, &b_s1i).ok());
            CHECK(dev->alloc_shared(M * Chunks * 16u * sizeof(float), 128, &b_s1v).ok());
            CHECK(dev->alloc_shared(M * 16u * sizeof(int32_t), 128, &b_ci_ref).ok());
            CHECK(dev->alloc_shared(M * 16u * sizeof(float), 128, &b_cv_ref).ok());
            CHECK(dev->alloc_shared(M * 16u * sizeof(int32_t), 128, &b_ci_fus).ok());
            CHECK(dev->alloc_shared(M * 16u * sizeof(float), 128, &b_cv_fus).ok());
            CHECK(dev->alloc_shared(256u, 128, &b_ctr).ok());
            std::memset(b_ctr.host_ptr, 0, b_ctr.size);
            auto* lgp = static_cast<uint16_t*>(b_lg.host_ptr);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t v = 0; v < V; ++v) lgp[m * V + v] = f32_to_bf16_u16(-5.0f + 0.001f * float((v + m * 31u) % 500u));
                for (uint32_t k = 0; k < 20u; ++k) {
                    const uint32_t idx = (k * 9973u + m * 123u) % V;
                    lgp[m * V + idx] = f32_to_bf16_u16(12.0f - 0.5f * float(k / 3u)); // tie groups!
                }
            }
            TpP tp{V, M, Chunks, V};
            const BufferView b1[3] = {b_lg.view(), b_s1i.view(), b_s1v.view()};
            const BufferView b2[4] = {b_s1i.view(), b_s1v.view(), b_ci_ref.view(), b_cv_ref.view()};
            const BufferView bf[6] = {b_lg.view(), b_s1i.view(), b_s1v.view(), b_ci_fus.view(), b_cv_fus.view(), b_ctr.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_t1, Chunks, M, 1u, 256u, 1u, 1u, b1, 3u, &tp, sizeof(tp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t2, M, 1u, 1u, 256u, 1u, 1u, b2, 4u, &tp, sizeof(tp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_tf, Chunks, M, 1u, 256u, 1u, 1u, bf, 6u, &tp, sizeof(tp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            for (uint32_t m = 0; m < M; ++m) CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[m] == 0u);
            for (uint32_t i = 0; i < M * 16u; ++i) {
                CHECK(static_cast<const int32_t*>(b_ci_ref.host_ptr)[i] == static_cast<const int32_t*>(b_ci_fus.host_ptr)[i]);
                CHECK(static_cast<const float*>(b_cv_ref.host_ptr)[i]   == static_cast<const float*>(b_cv_fus.host_ptr)[i]);
            }
            const double us_tf = bench_p2([&]() {
                stream->dispatch_threadgroups(pl_tf, Chunks, M, 1u, 256u, 1u, 1u, bf, 6u, &tp, sizeof(tp));
            });
            std::printf("  [P8.2b] Fused QKV-RoPE + Proj-Conv-Norm + Attn-SplitK + Top16(M=7:%.1fus) exact!\n", us_tf);
        }
    }

    // [P8.3] Per-Sequence EMA Adaptive `K` (`4..12` DFlash2, `3..7` DSpark) Convergence & Bounds
    {
        float df_hi = 7.0f;
        uint32_t k_hi = 7u;
        for (int s = 0; s < 10; ++s) {
            k_hi = next_adaptive_draft_k(&df_hi, k_hi, k_hi, k_hi, 4u, 12u);
        }
        CHECK(k_hi >= 11u && k_hi <= 12u);

        float df_lo = 7.0f;
        uint32_t k_lo = 7u;
        for (int s = 0; s < 10; ++s) {
            k_lo = next_adaptive_draft_k(&df_lo, k_lo, k_lo, 1u, 4u, 12u);
        }
        CHECK(k_lo == 4u);

        float df_early = 7.0f;
        uint32_t k_early = 7u;
        for (int s = 0; s < 10; ++s) {
            k_early = next_adaptive_draft_k(&df_early, k_early, 2u, 2u, 4u, 12u);
        }
        CHECK(k_early >= 4u && k_early <= 5u);

        float ds_hi = 6.0f, ds_lo = 6.0f;
        uint32_t ks_hi = 6u, ks_lo = 6u;
        for (int s = 0; s < 10; ++s) {
            ks_hi = next_adaptive_draft_k(&ds_hi, ks_hi, ks_hi, ks_hi, 3u, 7u);
            ks_lo = next_adaptive_draft_k(&ds_lo, ks_lo, ks_lo, 0u, 3u, 7u);
        }
        CHECK(ks_hi == 7u && ks_lo == 3u);

        // Streak-gated DFlash2 update: hold [7..7] until >=2 full accepts unlock [7..12], snap <=7 on break,
        // and unlock [4..7] after >=5 cold misses.
        float df_g = 7.0f;
        uint32_t k_g = 7u, full_s = 0u;
        for (int s = 0; s < 5; ++s) {
            const uint32_t acc = (s == 1) ? (k_g - 2u) : k_g;
            if (k_g >= 7u && acc >= k_g) ++full_s;
            else { full_s = 0u; if (k_g > 7u) df_g = std::min(df_g, 7.0f); }
            k_g = next_adaptive_draft_k(&df_g, k_g, k_g, acc, 7u, (full_s >= 2u) ? 12u : 7u);
            if (s < 3) CHECK(k_g == 7u);
        }
        CHECK(k_g >= 8u);
        full_s = 0u; df_g = std::min(df_g, 7.0f);
        k_g = next_adaptive_draft_k(&df_g, k_g, k_g, 6u, 7u, 7u);
        CHECK(k_g == 7u);
        std::printf("  [P8.3] Per-sequence EMA adaptive K (DFlash2 code->%u prose->%u early->%u, DSpark %u..%u, streak-gated) exact!\n",
                    k_hi, k_lo, k_early, ks_lo, ks_hi);
    }

    // [P8.5] Batched `B=8 K=1` (`16` rows) & `B=5 K=2` (`15` rows) DFlash2 Selector + Fused Attn + Verify Batch Parity
    {
        auto bf_to_f = [](uint16_t u) -> float {
            uint32_t bits = uint32_t(u) << 16; float f = 0.0f; std::memcpy(&f, &bits, sizeof(f)); return f;
        };
        struct CsP {
            uint32_t K_draft, top_k, rank, anchor_pos, seed_lo, seed_hi;
            int32_t  eos_id; uint32_t ignore_eos; float softcap, temp;
            uint32_t batch_count, out_stride, ap4[4];
            float step_tau, cum_cut; uint32_t min_draft_k, vocab_cb;
        };
        struct BAP { uint32_t T, n_q, n_kv, hd, ring_cap, win, max_sp, B, layer_idx; float sc; uint32_t pos0[16], vlo[16], nsp[16]; };

        MetalPipeline pl_cs, pl_as1n, pl_acb, pl_afn;
        CHECK(dev->get_pipeline("dflash_candidate_select", &pl_cs).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_s1_nax", &pl_as1n).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_comb_batch", &pl_acb).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_fused_nax", &pl_afn).ok());

        // B=8, K=1 (`b >= 4` exercises `anchor_id[16 + b]` RNG seed path!)
        {
            constexpr uint32_t B8 = 8u, K1 = 1u, Vcb = 256u, Rk = 256u;
            MetalBuffer b_ci, b_cb, b_hp, b_pcb, b_scb, b_anc, b_oi_b, b_op_b, b_ok_b, b_oi_s, b_op_s, b_ok_s;
            CHECK(dev->alloc_shared(B8 * K1 * 16u * sizeof(int32_t), 128, &b_ci).ok());
            CHECK(dev->alloc_shared(B8 * K1 * 16u * sizeof(float), 128, &b_cb).ok());
            CHECK(dev->alloc_shared(B8 * K1 * Rk * sizeof(float), 128, &b_hp).ok());
            CHECK(dev->alloc_shared(Vcb * Rk * 2ULL, 128, &b_pcb).ok());
            CHECK(dev->alloc_shared(Vcb * Rk * 2ULL, 128, &b_scb).ok());
            CHECK(dev->alloc_shared(32u * sizeof(int32_t), 128, &b_anc).ok());
            CHECK(dev->alloc_shared(B8 * K1 * sizeof(int32_t), 128, &b_oi_b).ok());
            CHECK(dev->alloc_shared(B8 * K1 * sizeof(float), 128, &b_op_b).ok());
            CHECK(dev->alloc_shared(B8 * sizeof(uint32_t), 128, &b_ok_b).ok());
            CHECK(dev->alloc_shared(K1 * sizeof(int32_t), 128, &b_oi_s).ok());
            CHECK(dev->alloc_shared(K1 * sizeof(float), 128, &b_op_s).ok());
            CHECK(dev->alloc_shared(sizeof(uint32_t), 128, &b_ok_s).ok());

            for (uint32_t b = 0; b < B8; ++b) {
                static_cast<int32_t*>(b_anc.host_ptr)[b]       = int32_t(10u + b * 7u);
                static_cast<int32_t*>(b_anc.host_ptr)[16u + b] = int32_t(100u + b * 17u);
                for (uint32_t j = 0; j < 16u; ++j) {
                    static_cast<int32_t*>(b_ci.host_ptr)[b * 16u + j] = int32_t(20u + ((b * 13u + j) % 200u));
                    static_cast<float*>(b_cb.host_ptr)[b * 16u + j]   = 2.5f - 0.12f * float(j);
                }
                for (uint32_t d = 0; d < Rk; ++d) {
                    static_cast<float*>(b_hp.host_ptr)[b * Rk + d] = 0.03f * float(int((b + d) % 7u) - 3);
                }
            }
            for (uint32_t i = 0; i < Vcb * Rk; ++i) {
                static_cast<uint16_t*>(b_pcb.host_ptr)[i] = f32_to_bf16_u16(0.04f * float(int((i * 3u) % 9u) - 4));
                static_cast<uint16_t*>(b_scb.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 5u) % 7u) - 3));
            }
            CsP csp{K1, 16u, Rk, 0u, 0x12345678u, 0x9ABCDEF0u, 2, 0xFFu, 30.0f, 1.0f, B8, K1, {}, 0.0f, 0.0f, 1u, Vcb};
            for (uint32_t b = 0; b < 4u; ++b) csp.ap4[b] = 100u + b * 17u;
            const BufferView b_bufs[9] = {b_ci.view(), b_cb.view(), b_hp.view(), b_pcb.view(), b_scb.view(),
                                          b_anc.view(), b_oi_b.view(), b_op_b.view(), b_ok_b.view()};
            uint64_t ev = 0;
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_cs, B8, 1u, 1u, 256u, 1u, 1u, b_bufs, 9u, &csp, sizeof(csp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            for (uint32_t b = 0; b < B8; ++b) {
                CsP sp1{K1, 16u, Rk, 100u + b * 17u, 0x12345678u, 0x9ABCDEF0u, 2, 1u, 30.0f, 1.0f, 1u, K1, {}, 0.0f, 0.0f, 1u, Vcb};
                const BufferView s_bufs[9] = {
                    b_ci.view().slice(b * 16u * sizeof(int32_t), 16u * sizeof(int32_t)),
                    b_cb.view().slice(b * 16u * sizeof(float), 16u * sizeof(float)),
                    b_hp.view().slice(b * Rk * sizeof(float), Rk * sizeof(float)),
                    b_pcb.view(), b_scb.view(),
                    b_anc.view().slice(b * sizeof(int32_t), sizeof(int32_t)),
                    b_oi_s.view(), b_op_s.view(), b_ok_s.view(),
                };
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_cs, 1u, 1u, 1u, 256u, 1u, 1u, s_bufs, 9u, &sp1, sizeof(sp1));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                CHECK(static_cast<const uint32_t*>(b_ok_b.host_ptr)[b] == static_cast<const uint32_t*>(b_ok_s.host_ptr)[0]);
                CHECK(static_cast<const int32_t*>(b_oi_b.host_ptr)[b] == static_cast<const int32_t*>(b_oi_s.host_ptr)[0]);
                CHECK(std::fabs(static_cast<const float*>(b_op_b.host_ptr)[b] -
                                static_cast<const float*>(b_op_s.host_ptr)[0]) < 1e-6f);
            }
        }

        // B=8 T=2 (`M_tot = 16`) Fused NAX Attention + GpuSampler `B=8, R=16` verify batch check
        {
            constexpr uint32_t B8 = 8u, T2 = 2u, Nq = 16u, Nkv = 4u, Hd = 128u, Rcap = 192u, Win = 2048u;
            const uint32_t qdim = Nq * Hd, kvdim = Nkv * Hd;
            MetalBuffer b_qr, b_ml, b_acc, b_ao_ref, b_ao_fus, b_ctr, slabs[8];
            CHECK(dev->alloc_shared(16u * qdim * 2ULL, 128, &b_qr).ok());
            CHECK(dev->alloc_shared(16u * Nq * 16u * sizeof(float) * 2ULL, 128, &b_ml).ok());
            CHECK(dev->alloc_shared(16u * Nq * 16u * Hd * sizeof(float), 128, &b_acc).ok());
            CHECK(dev->alloc_shared(16u * qdim * 2ULL, 128, &b_ao_ref).ok());
            CHECK(dev->alloc_shared(16u * qdim * 2ULL, 128, &b_ao_fus).ok());
            CHECK(dev->alloc_shared(1024u, 128, &b_ctr).ok());
            std::memset(b_ctr.host_ptr, 0, b_ctr.size);
            for (uint32_t i = 0; i < 16u * qdim; ++i) static_cast<uint16_t*>(b_qr.host_ptr)[i] = f32_to_bf16_u16(0.08f * float(int(i % 11u) - 5));
            for (uint32_t b = 0; b < B8; ++b) {
                CHECK(dev->alloc_shared(5ULL * 2ULL * Rcap * kvdim * 2ULL, 128, &slabs[b]).ok());
                auto* sp = static_cast<uint16_t*>(slabs[b].host_ptr);
                for (uint64_t i = 0; i < 5ULL * 2ULL * Rcap * kvdim; ++i) sp[i] = f32_to_bf16_u16(0.04f * float(int((i + 3u * b) % 9u) - 4));
            }
            BAP bp{T2, Nq, Nkv, Hd, Rcap, Win, 2u, B8, 4u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
            for (uint32_t b = 0; b < B8; ++b) { bp.pos0[b] = 140u + b * 3u; bp.vlo[b] = 0u; bp.nsp[b] = 2u; }
            BufferView ab1[19], abf[21];
            ab1[0] = b_qr.view(); ab1[1] = b_ml.view(); ab1[2] = b_acc.view();
            abf[0] = b_qr.view(); abf[1] = b_ml.view(); abf[2] = b_acc.view(); abf[3] = b_ao_fus.view(); abf[4] = b_ctr.view();
            for (uint32_t b = 0; b < 16u; ++b) { ab1[3u + b] = slabs[b % B8].view(); abf[5u + b] = slabs[b % B8].view(); }
            const BufferView ab2[3] = {b_ml.view(), b_acc.view(), b_ao_ref.view()};
            uint64_t ev = 0;
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_as1n, Nkv, 2u, B8, 128u, 1u, 1u, ab1, 19u, &bp, sizeof(bp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_acb, Nq, T2, B8, Hd, 1u, 1u, ab2, 3u, &bp, sizeof(bp));
            stream->dispatch_threadgroups(pl_afn, Nkv, 2u, B8, 128u, 1u, 1u, abf, 21u, &bp, sizeof(bp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            for (uint32_t c = 0; c < B8 * Nkv; ++c) CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[c] == 0u);
            for (uint32_t i = 0; i < B8 * T2 * qdim; ++i) {
                CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_ao_ref.host_ptr)[i]) -
                                bf_to_f(static_cast<const uint16_t*>(b_ao_fus.host_ptr)[i])) < 1e-2f);
            }

            GpuSampler gs;
            CHECK(gs.init(*dev, 16u, 16u).ok());
            MetalBuffer b_lg, b_df, b_fb;
            CHECK(dev->alloc_shared(16u * 200058u * sizeof(float), 128, &b_lg).ok());
            CHECK(dev->alloc_shared(16u * sizeof(int32_t), 128, &b_df).ok());
            CHECK(dev->alloc_shared(B8 * 64u, 128, &b_fb).ok());
            std::memset(b_lg.host_ptr, 0, b_lg.size);
            auto* lp = static_cast<float*>(b_lg.host_ptr);
            auto* dp = static_cast<int32_t*>(b_df.host_ptr);
            uint32_t roffs[8], rcnts[8], pos0s[8];
            for (uint32_t b = 0; b < B8; ++b) {
                roffs[b] = b * 2u; rcnts[b] = 2u; pos0s[b] = 50u + b;
                lp[(b * 2u + 0u) * 200058u + (100u + b)] = 5.0f;
                lp[(b * 2u + 1u) * 200058u + (500u + b)] = 5.0f;
                dp[b * 2u + 0u] = (b % 2u == 0u) ? int32_t(100u + b) : int32_t(999u); // even streams accept draft, odd reject!
                dp[b * 2u + 1u] = 777;
            }
            CHECK(stream->begin_frame().ok());
            gs.encode_batched_greedy_verify(*stream, b_lg.view(), 16u, B8, roffs, rcnts, pos0s,
                                            30.0f, 0xFFFFu, 0xFFu, b_df.view(), b_fb.view());
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* fb = static_cast<const TokenFeedbackSlot*>(b_fb.host_ptr);
            for (uint32_t b = 0; b < B8; ++b) {
                if (b % 2u == 0u) {
                    CHECK(fb[b].num_emitted == 2u && fb[b].token_ids[0] == int32_t(100u + b) && fb[b].token_ids[1] == int32_t(500u + b));
                } else {
                    CHECK(fb[b].num_emitted == 1u && fb[b].token_ids[0] == int32_t(100u + b));
                }
            }
        }
        std::printf("  [P8.5] Batched B=8 K=1 (16 rows) Selector + Fused Attn + GpuSampler Verify Batch exact!\n");
    }

    return 0;
}

// Phase 9 `[P9.0]`: Parity + Microbenchmark for DFlash2 DMA/BN16/Fused-LN-KP/Q16-Attn/Unembed+Top16 kernels!
static int test_phase9_dflash2_kernels(const std::string& metallib) {
    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 8u, &stream).ok());
    uint64_t ev = 0;

    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    };
    auto bf_to_f = [](uint16_t u) -> float {
        const uint32_t bits = static_cast<uint32_t>(u) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    };

    auto bench_fn = [&](auto&& fn, int iters = 10) -> double {
        double tot = 0.0;
        for (int it = 0; it <= iters; ++it) {
            CHECK(stream->begin_frame().ok());
            fn();
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            if (it > 0) tot += stream->last_gpu_duration_us();
        }
        return tot / iters;
    };
    auto ceil_u = [](uint32_t a, uint32_t b) { return (a + b - 1u) / b; };

    struct LinP  { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };
    struct PcnP  { uint32_t M, H, K, has_scales, sc_stride, gshift, G, K_conv, seq_len, pack_k; float eps; uint32_t pad0; };
    struct KpP   { uint32_t M, H, G, K_conv, seq_len, has_scales, pad0, pad1; };
    struct DcP   { uint32_t T, H, G, K_conv, b_idx, add_res, seq_len, pack_k; float eps; uint32_t p0, p1, p2; };
    struct Ut16P { uint32_t M, N, K, num_chunks, group_shift, amax_stride; float outer_denom; uint32_t sc_stride; };
    struct TpP   { uint32_t V, M, n_chunks, stride; };
    struct BAP   {
        uint32_t T, Nq, Nkv, Hd, Rcap, Win, max_sp, B, layer;
        float    scale;
        uint32_t pos0[16], vlo[16], nsp[16];
    };

    MetalPipeline pl_g64_lin, pl_bn64_lin, pl_dma_g32, pl_dma_bn16_g32, pl_pr_bn32, pl_pr_bn64, pl_h128;
    MetalPipeline pl_sw_g64, pl_sw_bn16, pl_sw_slim, pl_sw_dma32;
    MetalPipeline pl_pcn_ss, pl_pcn_dma32, pl_ln_kp, pl_ln_kp_g4, pl_ln_kp_i8_g4, pl_kp_old, pl_dcr_old;
    MetalPipeline pl_ut_nv4, pl_ut_i4, pl_t2, pl_t_fus, pl_nv4_h, pl_nv4_bn64, pl_qkv_old, pl_qkv_slim;
    MetalPipeline pl_attn_s, pl_attn_f, pl_attn_sq16, pl_attn_fq16;
    CHECK(dev->get_pipeline("dflash_linear_nax_int4_g64", &pl_g64_lin).ok());
    CHECK(dev->get_pipeline("dflash_linear_nax_int4_bn64", &pl_bn64_lin).ok());
    CHECK(dev->get_pipeline("dflash_linear_nax_int4_dma_g32", &pl_dma_g32).ok());
    CHECK(dev->get_pipeline("dflash_linear_nax_int4_dma_bn16_g32", &pl_dma_bn16_g32).ok());
    CHECK(dev->get_pipeline("dflash_linear_nax_int4", &pl_pr_bn32).ok());
    CHECK(dev->get_pipeline("dflash_linear_nax_int4_bn64_pr", &pl_pr_bn64).ok());
    CHECK(dev->get_pipeline("dflash_head_int4_dma_g128_h", &pl_h128).ok());
    CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_g64", &pl_sw_g64).ok());
    CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_g64_bn16", &pl_sw_bn16).ok());
    CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_g64_slim", &pl_sw_slim).ok());
    CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_dma_g32", &pl_sw_dma32).ok());
    CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_int4", &pl_pcn_ss).ok());
    CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_dma_int4_g32", &pl_pcn_dma32).ok());
    CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int4", &pl_ln_kp).ok());
    CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int4_g4", &pl_ln_kp_g4).ok());
    CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_g4", &pl_ln_kp_i8_g4).ok());
    CHECK(dev->get_pipeline("dflash_kp_dyn_conv_int4_g64", &pl_kp_old).ok());
    CHECK(dev->get_pipeline("dflash_dyn_conv_res_norm_bf16", &pl_dcr_old).ok());
    CHECK(dev->get_pipeline("dflash_qkv_rope_ring_int4", &pl_qkv_old).ok());
    CHECK(dev->get_pipeline("dflash_qkv_rope_ring_int4_slim", &pl_qkv_slim).ok());
    CHECK(dev->get_pipeline("dflash_unembed_nvfp4_topk16_s1", &pl_ut_nv4).ok());
    CHECK(dev->get_pipeline("dflash_unembed_int4_topk16_s1", &pl_ut_i4).ok());
    CHECK(dev->get_pipeline("dflash_topk16_stage2", &pl_t2).ok());
    CHECK(dev->get_pipeline("dflash_topk16_fused_bf16", &pl_t_fus).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_k4_h2", &pl_nv4_h).ok());
    CHECK(dev->get_pipeline("dspark_gemv_nvfp4_nax_bn64_h2", &pl_nv4_bn64).ok());
    CHECK(dev->get_pipeline("dflash_block_attn_single_nax", &pl_attn_s).ok());
    CHECK(dev->get_pipeline("dflash_block_attn_fused_nax", &pl_attn_f).ok());
    CHECK(dev->get_pipeline("dflash_block_attn_single_nax_q16", &pl_attn_sq16).ok());
    CHECK(dev->get_pipeline("dflash_block_attn_fused_nax_q16", &pl_attn_fq16).ok());

    // 1. Parity checks: Direct-DMA G=32 Linear/SwiGLU + proj_conv_res_ss + ln_kp_dyn_conv + Q16 attn + UnembedTop16!
    {
        constexpr uint32_t M = 8u, H = 256u, N = 128u, G = 16u, Kc = 2u;
        MetalBuffer b_x, b_w, b_sc, b_ref, b_dma, b_sw_r, b_sw_d, b_res, b_bk, b_dkp, b_dkp_o, b_dkp_n, b_ln, b_kpw, b_kps;
        MetalBuffer b_o1, b_o2, b_ss, b_n_ref, b_c_ref, b_c_new;
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_x).ok());
        CHECK(dev->alloc_shared(2u * N * (H / 2u), 128, &b_w).ok());
        CHECK(dev->alloc_shared((H / 32u) * 2u * N * sizeof(float), 128, &b_sc).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_ref).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_dma).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_sw_r).ok());
        CHECK(dev->alloc_shared(M * N * 2ULL, 128, &b_sw_d).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_res).ok());
        CHECK(dev->alloc_shared(2u * Kc * H * 2ULL, 128, &b_bk).ok());
        CHECK(dev->alloc_shared(M * 2u * Kc * G * 2ULL, 128, &b_dkp).ok());
        CHECK(dev->alloc_shared(M * 2u * Kc * G * 2ULL, 128, &b_dkp_o).ok());
        CHECK(dev->alloc_shared(M * 2u * Kc * G * 2ULL, 128, &b_dkp_n).ok());
        CHECK(dev->alloc_shared(H * 2ULL, 128, &b_ln).ok());
        CHECK(dev->alloc_shared(4u * G * (H / 2u), 128, &b_kpw).ok());
        CHECK(dev->alloc_shared((H / 32u) * 4u * G * sizeof(float), 128, &b_kps).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_o1).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_o2).ok());
        CHECK(dev->alloc_shared(M * 64u * sizeof(float), 128, &b_ss).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_n_ref).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_c_ref).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &b_c_new).ok());

        for (uint32_t i = 0; i < M * H; ++i) {
            static_cast<uint16_t*>(b_x.host_ptr)[i]   = f32_to_bf16_u16(0.05f * float(int((i * 7u) % 13u) - 6));
            static_cast<uint16_t*>(b_res.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 3u) % 11u) - 5));
        }
        for (uint32_t i = 0; i < H; ++i) static_cast<uint16_t*>(b_ln.host_ptr)[i] = f32_to_bf16_u16(1.0f + 0.01f * float(i % 17u));
        for (uint32_t i = 0; i < 2u * Kc * H; ++i) static_cast<uint16_t*>(b_bk.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int(i % 7u) - 3));
        for (uint32_t i = 0; i < M * 2u * Kc * G; ++i) static_cast<uint16_t*>(b_dkp.host_ptr)[i] = f32_to_bf16_u16(0.02f * float(int(i % 9u) - 4));
        for (uint32_t r = 0; r < 2u * N; ++r) {
            for (uint32_t k = 0; k < H / 2u; ++k) {
                const int q0 = int((r * 5u + k * 3u) % 13u) - 6;
                const int q1 = int((r * 7u + k * 2u) % 13u) - 6;
                static_cast<uint8_t*>(b_w.host_ptr)[r * (H / 2u) + k] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
        for (uint32_t kg = 0; kg < H / 32u; ++kg) {
            for (uint32_t r = 0; r < 2u * N; ++r) {
                static_cast<float*>(b_sc.host_ptr)[kg * (2u * N) + r] = 0.015f * float((kg + r) % 5u + 1u);
            }
            for (uint32_t r = 0; r < 4u * G; ++r) {
                static_cast<float*>(b_kps.host_ptr)[kg * (4u * G) + r] = 0.012f * float((kg + r) % 4u + 1u);
            }
        }
        for (uint32_t i = 0; i < 4u * G * (H / 2u); ++i) {
            const int q0 = int((i * 3u) % 11u) - 5, q1 = int((i * 5u) % 11u) - 5;
            static_cast<uint8_t*>(b_kpw.host_ptr)[i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
        }

        // 1a. Linear G=32 DMA vs SMEM
        LinP lp32{M, N, H, 1u, 0u, 0u, 0u, 0x80000000u | N};
        const BufferView lb1[5] = {b_x.view(), b_w.view(), b_sc.view(), b_res.view(), b_ref.view()};
        const BufferView lb2[5] = {b_x.view(), b_w.view(), b_sc.view(), b_res.view(), b_dma.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_g64_lin, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, lb1, 5u, &lp32, sizeof(lp32));
        stream->dispatch_threadgroups(pl_dma_g32, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, lb2, 5u, &lp32, sizeof(lp32));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * N; ++i) {
            CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_ref.host_ptr)[i]) -
                            bf_to_f(static_cast<const uint16_t*>(b_dma.host_ptr)[i])) < 2e-2f);
        }

        // 1b. SwiGLU G=32 BN=16 SMEM + DMA vs existing SMEM
        LinP swp{M, N, H, 1u, 0u, 0u, 0u, 5u};
        const BufferView sw1[4] = {b_x.view(), b_w.view(), b_sc.view(), b_sw_r.view()};
        const BufferView sw2[4] = {b_x.view(), b_w.view(), b_sc.view(), b_sw_d.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sw_g64,  ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, sw1, 4u, &swp, sizeof(swp));
        stream->dispatch_threadgroups(pl_sw_dma32, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, sw2, 4u, &swp, sizeof(swp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * N; ++i) {
            CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_sw_r.host_ptr)[i]) -
                            bf_to_f(static_cast<const uint16_t*>(b_sw_d.host_ptr)[i])) < 2e-2f);
        }
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sw_bn16, ceil_u(N, 16u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, sw2, 4u, &swp, sizeof(swp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_sw_slim, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, sw1, 4u, &swp, sizeof(swp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * N; ++i) {
            CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_sw_r.host_ptr)[i]) -
                            bf_to_f(static_cast<const uint16_t*>(b_sw_d.host_ptr)[i])) < 2e-2f);
        }

        // 1c. Fused `proj_conv_res_ss` + `ln_kp_dyn_conv` vs old (`linear + dyn_conv_res_norm + kp_dyn_conv`)
        const float eps = 1e-6f;
        uint32_t eps_bits = 0u;
        std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
        LinP olin{M, H, H, 1u, 0u, 0u, 0u, 0x80000000u | H};
        const BufferView olb[5] = {b_x.view(), b_w.view(), b_sc.view(), b_res.view(), b_ref.view()};
        DcP dcp{M, H, G, Kc, 1u, 1u, M, 0u, eps, 0u, 0u, 0u};
        const BufferView dcrb[7] = {b_ref.view(), b_dkp.view(), b_bk.view(), b_res.view(), b_ln.view(), b_o1.view(), b_n_ref.view()};
        KpP kold{M, H, G, Kc, M, 1u, 5u, 0u};
        const BufferView kpb_old[6] = {b_n_ref.view(), b_kpw.view(), b_kps.view(), b_bk.view(), b_dkp_o.view(), b_c_ref.view()};

        PcnP pcnp{M, H, H, 1u, H, 5u, G, Kc, M, 0u, eps, 0u};
        const BufferView pssb[8] = {b_x.view(), b_w.view(), b_sc.view(), b_bk.view(), b_dkp.view(), b_res.view(), b_o2.view(), b_ss.view()};
        const uint32_t n_ss = ceil_u(H, 16u);
        KpP knew{M, H, G, Kc, M, 1u, (n_ss << 8u) | 5u, eps_bits};
        const BufferView kpb_new[8] = {b_o2.view(), b_ss.view(), b_ln.view(), b_kpw.view(), b_kps.view(), b_bk.view(), b_dkp_n.view(), b_c_new.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_g64_lin, ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, olb, 5u, &olin, sizeof(olin));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_dcr_old, M, 1u, 1u, 256u, 1u, 1u, dcrb, 7u, &dcp, sizeof(dcp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_kp_old, ceil_u(G, 4u), 1u, 1u, 128u, 1u, 1u, kpb_old, 6u, &kold, sizeof(kold));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_pcn_dma32, ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, pssb, 8u, &pcnp, sizeof(pcnp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_ln_kp, ceil_u(G, 2u), 1u, 1u, 128u, 1u, 1u, kpb_new, 8u, &knew, sizeof(knew));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        float max_o = 0.0f, max_c = 0.0f, max_cr_rel = 0.0f, max_dkp = 0.0f;
        for (uint32_t i = 0; i < M * H; ++i) {
            const float o1 = bf_to_f(static_cast<const uint16_t*>(b_o1.host_ptr)[i]);
            const float o2 = bf_to_f(static_cast<const uint16_t*>(b_o2.host_ptr)[i]);
            const float cr = bf_to_f(static_cast<const uint16_t*>(b_c_ref.host_ptr)[i]);
            const float cn = bf_to_f(static_cast<const uint16_t*>(b_c_new.host_ptr)[i]);
            max_o = std::max(max_o, std::fabs(o1 - o2));
            const float dc = std::fabs(cr - cn);
            max_c = std::max(max_c, dc);
            max_cr_rel = std::max(max_cr_rel, dc / std::max(1.0f, std::fabs(cr)));
        }
        for (uint32_t i = 0; i < M * 2u * Kc * G; ++i) {
            const float d1 = bf_to_f(static_cast<const uint16_t*>(b_dkp_o.host_ptr)[i]);
            const float d2 = bf_to_f(static_cast<const uint16_t*>(b_dkp_n.host_ptr)[i]);
            max_dkp = std::max(max_dkp, std::fabs(d1 - d2));
        }
        KpP knew_noss{M, H, G, Kc, M, 1u, 5u, eps_bits};
        const BufferView kpb_noss[8] = {b_n_ref.view(), b_ss.view(), b_ln.view(), b_kpw.view(), b_kps.view(), b_bk.view(), b_dkp_n.view(), b_dma.view()};
        const BufferView kpb_g4[8]   = {b_n_ref.view(), b_ss.view(), b_ln.view(), b_kpw.view(), b_kps.view(), b_bk.view(), b_dkp_n.view(), b_o2.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_ln_kp,    ceil_u(G, 2u), 1u, 1u, 128u, 1u, 1u, kpb_noss, 8u, &knew_noss, sizeof(knew_noss));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_ln_kp_g4, ceil_u(G, 4u), 1u, 1u, 128u, 1u, 1u, kpb_g4,   8u, &knew_noss, sizeof(knew_noss));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        float max_exact_c = 0.0f, max_g4_c = 0.0f;
        for (uint32_t i = 0; i < M * H; ++i) {
            const float cr = bf_to_f(static_cast<const uint16_t*>(b_c_ref.host_ptr)[i]);
            max_exact_c = std::max(max_exact_c, std::fabs(cr - bf_to_f(static_cast<const uint16_t*>(b_dma.host_ptr)[i])));
            max_g4_c    = std::max(max_g4_c,    std::fabs(cr - bf_to_f(static_cast<const uint16_t*>(b_o2.host_ptr)[i])));
        }
        std::printf("  [P9.0 1c] max_o=%.5f max_dkp=%.5f exact2=%.5f exact4=%.5f max_c=%.5f | max_rel=%.5f\n",
                    max_o, max_dkp, max_exact_c, max_g4_c, max_c, max_cr_rel);
        CHECK(max_o < 2e-2f);
        CHECK(max_exact_c < 2e-2f);
        CHECK(max_g4_c < 2e-2f);
        CHECK(max_dkp < 5e-2f);
        CHECK(max_cr_rel < 0.09f);

        // 1d. Q16 NAX Fused Attention vs Q32 NAX Fused Attention (B=1, T=8, kv=256)
        constexpr uint32_t Nq = 32u, Nkv = 8u, Hd = 128u, Rcap = 320u, Win = 2048u;
        const uint32_t qdim = Nq * Hd, kvdim = Nkv * Hd;
        MetalBuffer b_qr, b_slab, b_ml, b_acc, b_o_q32, b_o_q16, b_ct1, b_ct2;
        CHECK(dev->alloc_shared(M * qdim * 2ULL, 128, &b_qr).ok());
        CHECK(dev->alloc_shared(5ULL * 2ULL * Rcap * kvdim * 2ULL, 128, &b_slab).ok());
        CHECK(dev->alloc_shared(M * Nq * 16u * sizeof(float) * 2ULL, 128, &b_ml).ok());
        CHECK(dev->alloc_shared(M * Nq * 16u * Hd * sizeof(float), 128, &b_acc).ok());
        CHECK(dev->alloc_shared(M * qdim * 2ULL, 128, &b_o_q32).ok());
        CHECK(dev->alloc_shared(M * qdim * 2ULL, 128, &b_o_q16).ok());
        CHECK(dev->alloc_shared(512u, 128, &b_ct1).ok());
        CHECK(dev->alloc_shared(512u, 128, &b_ct2).ok());
        std::memset(b_ct1.host_ptr, 0, 512u);
        std::memset(b_ct2.host_ptr, 0, 512u);
        for (uint32_t i = 0; i < M * qdim; ++i) static_cast<uint16_t*>(b_qr.host_ptr)[i] = f32_to_bf16_u16(0.08f * float(int(i % 11u) - 5));
        for (uint64_t i = 0; i < 5ULL * 2ULL * Rcap * kvdim; ++i) static_cast<uint16_t*>(b_slab.host_ptr)[i] = f32_to_bf16_u16(0.04f * float(int((i * 3u) % 9u) - 4));
        BAP bap{M, Nq, Nkv, Hd, Rcap, Win, 4u, 1u, 2u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
        bap.pos0[0] = 248u; bap.vlo[0] = 0u; bap.nsp[0] = 4u;
        BufferView ab32[21], ab16[21];
        ab32[0] = b_qr.view(); ab32[1] = b_ml.view(); ab32[2] = b_acc.view(); ab32[3] = b_o_q32.view(); ab32[4] = b_ct1.view();
        ab16[0] = b_qr.view(); ab16[1] = b_ml.view(); ab16[2] = b_acc.view(); ab16[3] = b_o_q16.view(); ab16[4] = b_ct2.view();
        for (uint32_t b = 0; b < 16u; ++b) { ab32[5u + b] = b_slab.view(); ab16[5u + b] = b_slab.view(); }
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_attn_f,    Nkv, 4u, 1u, 128u, 1u, 1u, ab32, 21u, &bap, sizeof(bap));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_attn_fq16, Nkv, 4u, 2u, 128u, 1u, 1u, ab16, 21u, &bap, sizeof(bap));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t i = 0; i < M * qdim; ++i) {
            CHECK(std::fabs(bf_to_f(static_cast<const uint16_t*>(b_o_q32.host_ptr)[i]) -
                            bf_to_f(static_cast<const uint16_t*>(b_o_q16.host_ptr)[i])) < 1e-2f);
        }
        const double us_5x_attn_q32 = bench_fn([&]() {
            for (int l = 0; l < 5; ++l) {
                stream->dispatch_threadgroups(pl_attn_f, Nkv, 4u, 1u, 128u, 1u, 1u, ab32, 21u, &bap, sizeof(bap));
                if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        const double us_5x_attn_q16 = bench_fn([&]() {
            for (int l = 0; l < 5; ++l) {
                stream->dispatch_threadgroups(pl_attn_fq16, Nkv, 4u, 2u, 128u, 1u, 1u, ab16, 21u, &bap, sizeof(bap));
                if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        bap.pos0[0] = 35u; bap.nsp[0] = 1u;
        BufferView as32[18], as16[18];
        as32[0] = b_qr.view(); as32[1] = b_o_q32.view();
        as16[0] = b_qr.view(); as16[1] = b_o_q16.view();
        for (uint32_t b = 0; b < 16u; ++b) { as32[2u + b] = b_slab.view(); as16[2u + b] = b_slab.view(); }
        const double us_5x_asingle_q32 = bench_fn([&]() {
            for (int l = 0; l < 5; ++l) {
                stream->dispatch_threadgroups(pl_attn_s, Nkv, 1u, 1u, 128u, 1u, 1u, as32, 18u, &bap, sizeof(bap));
                if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        const double us_5x_asingle_q16 = bench_fn([&]() {
            for (int l = 0; l < 5; ++l) {
                stream->dispatch_threadgroups(pl_attn_sq16, Nkv, 1u, 2u, 128u, 1u, 1u, as16, 18u, &bap, sizeof(bap));
                if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
        });
        std::printf("  [P9.0-ATTN M=8] 5xFused256(q32=%.0f q16=%.0f) | 5xSingle35(q32=%.0f q16=%.0f)\n",
                    us_5x_attn_q32, us_5x_attn_q16, us_5x_asingle_q32, us_5x_asingle_q16);
    }

    // 2. Real DFlash2 dimensions (`M=8`, `H=2304`, `I=6912`, `G=144`, `V=200058`) Microbenchmark!
    {
        constexpr uint32_t M = 8u, Mp = 7u, H = 2304u, I = 6912u, G = 144u, V = 200058u;
        MetalBuffer bx, bmid, bw, bsc, bnsc, bamax, bres, bhout, bbo, bss, bdk, bbk, bln;
        MetalBuffer bs1i, bs1v, bci, bcv, bci_ref, bcv_ref, bctr;
        CHECK(dev->alloc_shared(M * I * 2ULL, 128, &bx).ok());
        CHECK(dev->alloc_shared(M * I * 2ULL, 128, &bmid).ok());
        CHECK(dev->alloc_shared(V * (H / 2u), 128, &bw).ok());
        CHECK(dev->alloc_shared(72ULL * V * sizeof(float), 128, &bsc).ok());
        CHECK(dev->alloc_shared(uint64_t(H / 16u) * V, 128, &bnsc).ok());
        CHECK(dev->alloc_shared(V * sizeof(float), 128, &bamax).ok());
        CHECK(dev->alloc_shared(M * H * 2ULL, 128, &bres).ok());
        CHECK(dev->alloc_shared(M * I * 2ULL, 128, &bhout).ok());
        CHECK(dev->alloc_shared(Mp * V * 2ULL, 128, &bbo).ok());
        CHECK(dev->alloc_shared(M * 256u * sizeof(float), 128, &bss).ok());
        CHECK(dev->alloc_shared(M * 4u * G * 2ULL, 128, &bdk).ok());
        CHECK(dev->alloc_shared(4u * H * 2ULL, 128, &bbk).ok());
        CHECK(dev->alloc_shared(H * 2ULL, 128, &bln).ok());
        CHECK(dev->alloc_shared(Mp * 256u * 16u * sizeof(int32_t), 128, &bs1i).ok());
        CHECK(dev->alloc_shared(Mp * 256u * 16u * sizeof(float), 128, &bs1v).ok());
        CHECK(dev->alloc_shared(Mp * 16u * sizeof(int32_t), 128, &bci).ok());
        CHECK(dev->alloc_shared(Mp * 16u * sizeof(float), 128, &bcv).ok());
        CHECK(dev->alloc_shared(Mp * 16u * sizeof(int32_t), 128, &bci_ref).ok());
        CHECK(dev->alloc_shared(Mp * 16u * sizeof(float), 128, &bcv_ref).ok());
        CHECK(dev->alloc_shared(256u, 128, &bctr).ok());

        for (uint32_t i = 0; i < M * I; ++i) static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 7u) % 11u) - 5));
        for (uint32_t i = 0; i < V * (H / 2u); ++i) static_cast<uint8_t*>(bw.host_ptr)[i] = uint8_t((i * 17u) & 0x77u);
        for (uint64_t i = 0; i < 72ULL * V; ++i) static_cast<float*>(bsc.host_ptr)[i] = 0.01f * float((i % 9u) + 1u);
        std::memset(bnsc.host_ptr, 0x38, bnsc.size);
        std::memset(bctr.host_ptr, 0, bctr.size);
        for (uint32_t i = 0; i < V; ++i) static_cast<float*>(bamax.host_ptr)[i] = 0.5f + 0.002f * float(i % 199u);
        for (uint32_t j = 0; j < 16u; ++j) static_cast<float*>(bamax.host_ptr)[1234u + j * 313u] = 20.0f - 0.5f * float(j);

        LinP ldn{M, H, I, 1u, 0u, 0u, 0u, 0x80000000u | H};
        const BufferView dn_b[5] = {bx.view(), bw.view(), bsc.view(), bres.view(), bhout.view()};
        const double us_5x_dn_smem  = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_g64_lin,      ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, dn_b, 5u, &ldn, sizeof(ldn)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_dn_dma32 = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_dma_g32,      ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, dn_b, 5u, &ldn, sizeof(ldn)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_dn_dma16 = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_dma_bn16_g32, ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, dn_b, 5u, &ldn, sizeof(ldn)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });

        PcnP pcnp{M, H, I, 1u, H, 5u, G, 2u, M, 0u, 1e-6f, 0u};
        const BufferView pssb[8] = {bx.view(), bw.view(), bsc.view(), bbk.view(), bdk.view(), bres.view(), bhout.view(), bss.view()};
        const double us_5x_dn_pcn_sm16 = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_pcn_ss,    ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, pssb, 8u, &pcnp, sizeof(pcnp)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_dn_pcn_dm16 = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_pcn_dma32, ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, pssb, 8u, &pcnp, sizeof(pcnp)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });

        LinP lsw{M, I, H, 1u, 0u, 0u, 0u, 5u};
        const BufferView sw_b[4] = {bx.view(), bw.view(), bsc.view(), bmid.view()};
        const double us_5x_sw_old  = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_sw_g64,  ceil_u(I, 32u), 1u, 1u, 128u, 1u, 1u, sw_b, 4u, &lsw, sizeof(lsw)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_sw_bn16 = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_sw_bn16, ceil_u(I, 16u), 1u, 1u, 128u, 1u, 1u, sw_b, 4u, &lsw, sizeof(lsw)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_sw_slim = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_sw_slim, ceil_u(I, 32u), 1u, 1u, 128u, 1u, 1u, sw_b, 4u, &lsw, sizeof(lsw)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_sw_dma32= bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_sw_dma32,ceil_u(I, 32u), 1u, 1u, 128u, 1u, 1u, sw_b, 4u, &lsw, sizeof(lsw)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });

        LinP lqkv{M, 6144u, H, 1u, 0u, 0u, 0u, 0x80000000u | 6144u};
        const double us_5x_qkv_sm  = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_g64_lin, ceil_u(6144u, 32u), 1u, 1u, 128u, 1u, 1u, dn_b, 5u, &lqkv, sizeof(lqkv)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_qkv_dma = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_dma_g32, ceil_u(6144u, 32u), 1u, 1u, 128u, 1u, 1u, dn_b, 5u, &lqkv, sizeof(lqkv)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });

        uint32_t eps_bits = 0u; float eps = 1e-6f; std::memcpy(&eps_bits, &eps, 4);
        KpP kp_o{M, H, G, 2u, 0u, 1u, 5u, 0u};
        KpP kp_n{M, H, G, 2u, 0u, 1u, (144u << 8u) | 5u, eps_bits};
        const BufferView ko_b[6] = {bx.view(), bw.view(), bsc.view(), bbk.view(), bdk.view(), bhout.view()};
        const BufferView kn_b[8] = {bx.view(), bss.view(), bln.view(), bw.view(), bsc.view(), bbk.view(), bdk.view(), bhout.view()};
        const double us_10x_kp_old  = bench_fn([&]() { for (int l = 0; l < 10; ++l) { stream->dispatch_threadgroups(pl_kp_old,    ceil_u(G, 4u), 1u, 1u, 128u, 1u, 1u, ko_b, 6u, &kp_o, sizeof(kp_o)); if (l < 9) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_10x_lnkp    = bench_fn([&]() { for (int l = 0; l < 10; ++l) { stream->dispatch_threadgroups(pl_ln_kp,     ceil_u(G, 2u), 1u, 1u, 128u, 1u, 1u, kn_b, 8u, &kp_n, sizeof(kp_n)); if (l < 9) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_10x_lnkp_g4 = bench_fn([&]() { for (int l = 0; l < 10; ++l) { stream->dispatch_threadgroups(pl_ln_kp_g4,  ceil_u(G, 4u), 1u, 1u, 128u, 1u, 1u, kn_b, 8u, &kp_n, sizeof(kp_n)); if (l < 9) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_10x_lni8_g4 = bench_fn([&]() { for (int l = 0; l < 10; ++l) { stream->dispatch_threadgroups(pl_ln_kp_i8_g4,ceil_u(G,4u), 1u, 1u, 128u, 1u, 1u, kn_b, 8u, &kp_n, sizeof(kp_n)); if (l < 9) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });

        // Unembed + Top-16 comparisons & exact candidate parity (`Mp=7, V=200058`)
        struct NvP { uint32_t M, N, K, of32, ar, astr; float od; uint32_t pad; };
        NvP nvp{Mp, V, H, 0u, 0u, 1u, 2688.0f, 0u};
        const BufferView nvb[6] = {bx.view(), bw.view(), bnsc.view(), bamax.view(), bx.view(), bbo.view()};
        TpP tpp{V, Mp, 64u, V};
        const BufferView tfb_ref[6] = {bbo.view(), bs1i.view(), bs1v.view(), bci_ref.view(), bcv_ref.view(), bctr.view()};
        const double us_nv4_k4_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_nv4_h, ceil_u(V, 32u), 1u, 1u, 128u, 1u, 1u, nvb, 6u, &nvp, sizeof(nvp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t_fus, 64u, Mp, 1u, 256u, 1u, 1u, tfb_ref, 6u, &tpp, sizeof(tpp));
        }, 5);
        const double us_nv4_bn64_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_nv4_bn64, ceil_u(V, 64u), 1u, 1u, 128u, 1u, 1u, nvb, 6u, &nvp, sizeof(nvp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t_fus, 64u, Mp, 1u, 256u, 1u, 1u, tfb_ref, 6u, &tpp, sizeof(tpp));
        }, 5);
        Ut16P utp_nv{Mp, V, H, 128u, 6u, 1u, 2688.0f, V};
        TpP tpp128{V, Mp, 128u, V};
        const BufferView utn[6] = {bx.view(), bw.view(), bnsc.view(), bamax.view(), bs1i.view(), bs1v.view()};
        const BufferView ts2[4] = {bs1i.view(), bs1v.view(), bci.view(), bcv.view()};
        const double us_nv4_fused_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_ut_nv4, 128u, 1u, 1u, 128u, 1u, 1u, utn, 6u, &utp_nv, sizeof(utp_nv));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t2, Mp, 1u, 1u, 256u, 1u, 1u, ts2, 4u, &tpp128, sizeof(tpp128));
        }, 5);
        for (uint32_t i = 0; i < Mp * 16u; ++i) {
            CHECK(static_cast<const int32_t*>(bci.host_ptr)[i] == static_cast<const int32_t*>(bci_ref.host_ptr)[i]);
        }
        LinP li4{Mp, V, H, 1u, 0u, 0u, 0u, V};
        const BufferView li4b[5] = {bx.view(), bw.view(), bsc.view(), bx.view(), bbo.view()};
        const double us_i4_bn64_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_bn64_lin, ceil_u(V, 64u), 1u, 1u, 128u, 1u, 1u, li4b, 5u, &li4, sizeof(li4));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t_fus, 64u, Mp, 1u, 256u, 1u, 1u, tfb_ref, 6u, &tpp, sizeof(tpp));
        }, 5);
        Ut16P utp_i4{Mp, V, H, 128u, 6u, 0u, 0.0f, V};
        const BufferView utib[5] = {bx.view(), bw.view(), bsc.view(), bs1i.view(), bs1v.view()};
        const double us_i4_fused_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_ut_i4, 128u, 1u, 1u, 128u, 1u, 1u, utib, 5u, &utp_i4, sizeof(utp_i4));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t2, Mp, 1u, 1u, 256u, 1u, 1u, ts2, 4u, &tpp128, sizeof(tpp128));
        }, 5);
        Ut16P utp_i4_256{Mp, V, H, 256u, 6u, 0u, 0.0f, V};
        TpP tpp256{V, Mp, 256u, V};
        const double us_i4_fused_256 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_ut_i4, 256u, 1u, 1u, 128u, 1u, 1u, utib, 5u, &utp_i4_256, sizeof(utp_i4_256));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t2, Mp, 1u, 1u, 256u, 1u, 1u, ts2, 4u, &tpp256, sizeof(tpp256));
        }, 5);
        LinP lpr{Mp, V, H, 1u, 0u, 0u, 0u, 0u};
        const BufferView pr32_b[5] = {bx.view(), bw.view(), bsc.view(), bx.view(), bbo.view()};
        const BufferView pr64_b[4] = {bx.view(), bw.view(), bsc.view(), bbo.view()};
        const BufferView h128_b[4] = {bx.view(), bw.view(), bnsc.view(), bbo.view()}; // bnsc reused cleanly (>= 18*V*2B!)
        const double us_i4_pr32_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_pr_bn32, ceil_u(V, 32u), 1u, 1u, 128u, 1u, 1u, pr32_b, 5u, &lpr, sizeof(lpr));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t_fus, 64u, Mp, 1u, 256u, 1u, 1u, tfb_ref, 6u, &tpp, sizeof(tpp));
        }, 5);
        const double us_i4_pr64_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_pr_bn64, ceil_u(V, 64u), 1u, 1u, 128u, 1u, 1u, pr64_b, 4u, &lpr, sizeof(lpr));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t_fus, 64u, Mp, 1u, 256u, 1u, 1u, tfb_ref, 6u, &tpp, sizeof(tpp));
        }, 5);
        const double us_i4_g128_t16 = bench_fn([&]() {
            stream->dispatch_threadgroups(pl_h128, ceil_u(V, 64u), 1u, 1u, 128u, 1u, 1u, h128_b, 4u, &lpr, sizeof(lpr));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t_fus, 64u, Mp, 1u, 256u, 1u, 1u, tfb_ref, 6u, &tpp, sizeof(tpp));
        }, 5);

        struct QrP { uint32_t T, H, nq, nkv, hd, rc, B, l, hsc, scs, gs; float eps, rt; uint32_t pos[16]; };
        QrP qrp{M, H, 32u, 8u, 128u, 64u, 1u, 0u, 1u, 6144u, 6u, 1e-6f, 10000.0f, {}};
        MetalBuffer b_qsl;
        CHECK(dev->alloc_shared(5ULL * 2ULL * 64ULL * 1024ULL * 2ULL, 128, &b_qsl).ok());
        BufferView qrb[22] = {bx.view(), bw.view(), bsc.view(), bln.view(), bln.view(), bhout.view()};
        for (uint32_t b = 0; b < 16u; ++b) qrb[6u + b] = b_qsl.view();
        const double us_5x_qkv_r_old  = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_qkv_old,  48u, 1u, 1u, 128u, 1u, 1u, qrb, 22u, &qrp, sizeof(qrp)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });
        const double us_5x_qkv_r_slim = bench_fn([&]() { for (int l = 0; l < 5; ++l) { stream->dispatch_threadgroups(pl_qkv_slim, 48u, 1u, 1u, 128u, 1u, 1u, qrb, 22u, &qrp, sizeof(qrp)); if (l < 4) stream->stage_barrier(StageBarrier::DispatchToDispatch); } });

        std::printf("  [P9.0-DFLASH M=8] 5xDown(sm32=%.0f dma32=%.0f dma16=%.0f | pcn_sm16=%.0f pcn_dma16=%.0f)\n",
                    us_5x_dn_smem, us_5x_dn_dma32, us_5x_dn_dma16, us_5x_dn_pcn_sm16, us_5x_dn_pcn_dm16);
        std::printf("  [P9.0-DFLASH M=8] 5xSwiGLU(old=%.0f bn16=%.0f slim=%.0f dma32=%.0f) | 5xQKV(sm=%.0f dma=%.0f ro_old=%.0f ro_slim=%.0f) | 10xKP(old=%.0f lnkp2=%.0f lnkp4=%.0f lni8=%.0f)\n",
                    us_5x_sw_old, us_5x_sw_bn16, us_5x_sw_slim, us_5x_sw_dma32, us_5x_qkv_sm, us_5x_qkv_dma,
                    us_5x_qkv_r_old, us_5x_qkv_r_slim, us_10x_kp_old, us_10x_lnkp, us_10x_lnkp_g4, us_10x_lni8_g4);
        std::printf("  [P9.0-HEAD+T16 Mp=7] NV4_k4+t16=%.0f NV4_bn64+t16=%.0f | I4_pr32+t16=%.0f I4_pr64+t16=%.0f I4_g128h+t16=%.0f | I4_bn64+t16=%.0f I4_fus128=%.0f\n",
                    us_nv4_k4_t16, us_nv4_bn64_t16, us_i4_pr32_t16, us_i4_pr64_t16, us_i4_g128_t16, us_i4_bn64_t16, us_i4_fused_t16);
        (void)us_nv4_fused_t16; (void)us_i4_fused_256;
    }

    // [P9.1] Real GPU Multi-Row HeadScreen (`R=1, 4, 8, 16`, `[200058, 2304]`) Exact Argmax Parity & Speed!
    {
        CompositeKernelRegistry comp;
        CHECK(comp.init(*dev).ok());
        constexpr uint32_t Rmax = 16u, V = 200058u, D = 2304u;
        MetalBuffer b_h, b_bf16, b_fp8, b_sc, b_l2, b_cands, b_oid, b_omax, b_logits;
        CHECK(dev->alloc_shared(Rmax * D * 2ULL, 128, &b_h).ok());
        CHECK(dev->alloc_shared(V * D * 2ULL, 128, &b_bf16).ok());
        CHECK(dev->alloc_shared(V * D, 128, &b_fp8).ok());
        CHECK(dev->alloc_shared(V * sizeof(float), 128, &b_sc).ok());
        CHECK(dev->alloc_shared(V * sizeof(float), 128, &b_l2).ok());
        CHECK(dev->alloc_shared(Rmax * 65u * sizeof(int32_t), 128, &b_cands).ok());
        CHECK(dev->alloc_shared(Rmax * sizeof(int32_t), 128, &b_oid).ok());
        CHECK(dev->alloc_shared(Rmax * sizeof(float), 128, &b_omax).ok());
        CHECK(dev->alloc_shared(Rmax * V * sizeof(float), 128, &b_logits).ok());

        std::memset(b_bf16.host_ptr, 0, b_bf16.size);
        std::memset(b_fp8.host_ptr,  0, b_fp8.size);
        // Set exact E4M3-representable BF16 weights on active sparse columns + unique +8.0 argmax per row!
        static constexpr uint8_t kFp8Codes[4] = {0x38u, 0x30u, 0xB8u, 0x00u}; // 1.0, 0.5, -1.0, 0.0 when sc=1/256
        static constexpr float   kFp8Vals[4]  = {1.0f,  0.5f,  -1.0f, 0.0f};
        for (uint32_t v = 0; v < V; ++v) {
            static_cast<float*>(b_sc.host_ptr)[v] = 1.0f / 256.0f;
            static_cast<float*>(b_l2.host_ptr)[v] = 0.05f;
            auto* bf_r  = static_cast<uint16_t*>(b_bf16.host_ptr) + static_cast<size_t>(v) * D;
            auto* fp8_r = static_cast<uint8_t*>(b_fp8.host_ptr)   + static_cast<size_t>(v) * D;
            for (uint32_t k = 0; k < 32u; ++k) {
                const uint32_t sel = (v + k * 7u) & 3u;
                fp8_r[k] = kFp8Codes[sel];
                bf_r[k]  = f32_to_bf16_u16(kFp8Vals[sel]);
            }
        }
        for (uint32_t r = 0; r < Rmax; ++r) {
            auto* hr = static_cast<uint16_t*>(b_h.host_ptr) + static_cast<size_t>(r) * D;
            for (uint32_t d = 0; d < D; ++d) hr[d] = f32_to_bf16_u16(0.0f);
            hr[r] = f32_to_bf16_u16(4.0f); // uniquely activates col `r`
            const uint32_t target_tok = 1000u + r * 7919u;
            auto* bf_t  = static_cast<uint16_t*>(b_bf16.host_ptr) + static_cast<size_t>(target_tok) * D;
            auto* fp8_t = static_cast<uint8_t*>(b_fp8.host_ptr)   + static_cast<size_t>(target_tok) * D;
            fp8_t[r] = 0x40u; // 2.0 -> +8.0 boost
            bf_t[r]  = f32_to_bf16_u16(2.0f);
        }

        QuantWeightView uw{};
        uw.data       = b_bf16.view();
        uw.rows       = V;
        uw.cols       = D;
        uw.quant_kind = QuantKind::None;

        auto run_hs = [&](uint32_t R) {
            HeadScreenDispatch hs{};
            hs.hidden         = b_h.view(0u, uint64_t(R) * D * 2ULL);
            hs.screen_fp8     = b_fp8.view();
            hs.screen_scale   = b_sc.view();
            hs.screen_err_l2  = b_l2.view();
            hs.unembed_exact  = uw;
            hs.scratch_cands  = b_cands.view();
            hs.out_token_id   = b_oid.view(0u, uint64_t(R) * sizeof(int32_t));
            hs.out_max_logit  = b_omax.view(0u, uint64_t(R) * sizeof(float));
            hs.max_candidates = 64u;
            comp.encode_head_screen_greedy(*stream, hs);
        };
        auto run_lm = [&](uint32_t R) {
            LmHeadFullDispatch lm{};
            lm.hidden     = b_h.view(0u, uint64_t(R) * D * 2ULL);
            lm.unembed    = uw;
            lm.out_logits = b_logits.view(0u, uint64_t(R) * V * sizeof(float));
            lm.num_rows   = R;
            lm.exact_rows = true;
            comp.encode_lm_head_full(*stream, lm);
        };

        for (uint32_t R : {1u, 4u, 8u, 16u}) {
            uint64_t ev = 0;
            CHECK(stream->begin_frame().ok());
            run_hs(R);
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            CHECK(stream->begin_frame().ok());
            run_lm(R);
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* got = static_cast<const int32_t*>(b_oid.host_ptr);
            const auto* lg  = static_cast<const float*>(b_logits.host_ptr);
            for (uint32_t r = 0; r < R; ++r) {
                uint32_t best_id = 0u;
                float best_val = -1e30f;
                const float* row = lg + static_cast<size_t>(r) * V;
                for (uint32_t v = 0; v < V; ++v) {
                    if (row[v] > best_val) { best_val = row[v]; best_id = v; }
                }
                CHECK(got[r] == static_cast<int32_t>(best_id));
                CHECK(got[r] == static_cast<int32_t>(1000u + r * 7919u));
            }
        }
        const double hs1  = bench_fn([&]() { run_hs(1u);  }, 5);
        const double hs8  = bench_fn([&]() { run_hs(8u);  }, 5);
        const double lm8  = bench_fn([&]() { run_lm(8u);  }, 5);
        const double hs16 = bench_fn([&]() { run_hs(16u); }, 5);
        const double lm16 = bench_fn([&]() { run_lm(16u); }, 5);
        std::printf("  [P9.1-HEADSCREEN] R=1:%.0fus | R=8(hs=%.0f vs lm=%.0f) | R=16(hs=%.0f vs lm=%.0f) exact=16/16!\n",
                    hs1, hs8, lm8, hs16, lm16);
    }

    // [P9.3] 2-bit NAX Head (`metal::uint2b_format`) + Sparse FP8 Top-64 Refine + Body BN32/SwiGLU Dual A/B
    {
        struct alignas(4) P93QuantParams { uint32_t N, K, scale_stride; float scalar_scale; };
        struct alignas(4) P93LinearParams { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };
        struct alignas(4) P93Top16Params { uint32_t vocab_size, num_rows, num_chunks, row_stride; };
        struct alignas(4) P93Top64RefineParams {
            uint32_t vocab_size, num_rows, num_chunks, row_stride, K, fp8_scale_stride;
            float    fp8_scalar_scale;
            uint32_t coarse_k;
        };
        struct alignas(4) P93PcnParams {
            uint32_t M, H, K, has_scales, sc_stride, group_shift, G, K_conv, seq_len, pack_k;
            float    eps;
            uint32_t pad0;
        };

        MetalPipeline pl_q_ui2, pl_h_ui2, pl_h_i4, pl_t16, pl_t64_ref, pl_pcn16, pl_pcn32, pl_sw_slim, pl_sw_dual;
        CHECK(dev->get_pipeline("dflash_quantize_fp8_to_uint2_g128_h", &pl_q_ui2).ok());
        CHECK(dev->get_pipeline("dflash_head_uint2_dma_g128_h", &pl_h_ui2).ok());
        CHECK(dev->get_pipeline("dflash_head_int4_dma_g128_h", &pl_h_i4).ok());
        CHECK(dev->get_pipeline("dflash_topk16_fused_bf16", &pl_t16).ok());
        CHECK(dev->get_pipeline("dflash_topk64_fp8_refine_fused_bf16", &pl_t64_ref).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_int4", &pl_pcn16).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_int4_bn32", &pl_pcn32).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_g64_slim", &pl_sw_slim).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_bn16_dual", &pl_sw_dual).ok());

        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = uint32_t(b) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, sizeof(u));
            u += 0x7FFFu + ((u >> 16u) & 1u);
            return static_cast<uint16_t>(u >> 16u);
        };
        auto fp8_to_f32 = [](uint8_t b, float rsc) -> float {
            const uint16_t h16 = static_cast<uint16_t>(((uint32_t(b) & 0x7Fu) << 7) | ((uint32_t(b) & 0x80u) << 8));
            __fp16 fh{};
            std::memcpy(&fh, &h16, sizeof(fh));
            return static_cast<float>(fh) * rsc * 256.0f;
        };

        // 1) Small exact verification: uint2 quantize + dequant NAX matmul2d + fp8_refine Top-16
        {
            const uint32_t M = 7u, N = 2048u, K = 2304u, C = 16u;
            MetalBuffer b_x, b_fp8, b_fsc, b_ui2w, b_scz, b_lg, b_s1i, b_s1v, b_ci, b_cb, b_ctr;
            CHECK(dev->alloc_shared(uint64_t(M) * K * 2ULL, 128ULL, &b_x).ok());
            CHECK(dev->alloc_shared(uint64_t(N) * K, 128ULL, &b_fp8).ok());
            CHECK(dev->alloc_shared(uint64_t(N) * sizeof(float), 128ULL, &b_fsc).ok());
            CHECK(dev->alloc_shared(uint64_t(N) * (K / 4u), 128ULL, &b_ui2w).ok());
            CHECK(dev->alloc_shared(uint64_t(K / 128u) * N * 4ULL, 128ULL, &b_scz).ok());
            CHECK(dev->alloc_shared(uint64_t(M) * N * 2ULL, 128ULL, &b_lg).ok());
            CHECK(dev->alloc_shared(uint64_t(M) * C * 16u * sizeof(int32_t), 128ULL, &b_s1i).ok());
            CHECK(dev->alloc_shared(uint64_t(M) * C * 16u * sizeof(float), 128ULL, &b_s1v).ok());
            CHECK(dev->alloc_shared(uint64_t(M) * 16u * sizeof(int32_t), 128ULL, &b_ci).ok());
            CHECK(dev->alloc_shared(uint64_t(M) * 16u * sizeof(float), 128ULL, &b_cb).ok());
            CHECK(dev->alloc_shared(256ULL, 128ULL, &b_ctr).ok());
            std::memset(b_ctr.host_ptr, 0, b_ctr.size);

            auto* xp = static_cast<uint16_t*>(b_x.host_ptr);
            auto* wp = static_cast<uint8_t*>(b_fp8.host_ptr);
            auto* sp = static_cast<float*>(b_fsc.host_ptr);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < K; ++k) {
                    const float base = std::sin(float(k + 3u) * 0.037f);
                    const float pert = 0.25f * std::sin(float((m + 1u) * (k + 7u)) * 0.11f);
                    const float v = (k < 256u) ? (0.25f * (base + pert)) : (0.04f * pert);
                    xp[size_t(m) * K + k] = f32_to_bf16(v);
                }
            }
            // Valid normal E4M3 bytes (exponents 4..7 -> modest noise floor vs 20 signal rows)
            for (uint32_t n = 0; n < N; ++n) {
                sp[n] = (0.35f + 0.02f * float(n % 7u)) * (1.0f / 256.0f);
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t sgn = ((n * 131u + k * 17u) & 1u) << 7;
                    const uint32_t exp = 4u + ((n + k) % 4u);
                    const uint32_t man = (n * 7u + k * 3u) & 7u;
                    wp[size_t(n) * K + k] = static_cast<uint8_t>(sgn | (exp << 3) | man);
                }
            }
            // Plant 20 correlated signal columns across varied chunks (`+8..+24` logits above noise)
            for (uint32_t r = 0; r < 20u; ++r) {
                const uint32_t vid = 17u + r * 97u;
                sp[vid] = (1.25f - 0.03f * float(r)) * (1.0f / 256.0f);
                for (uint32_t k = 0; k < 256u; ++k) {
                    const float base = std::sin(float(k + 3u) * 0.037f);
                    const uint32_t sgn = (base >= 0.0f) ? 0u : 0x80u;
                    const uint32_t exp = 9u - (r / 6u);
                    wp[size_t(vid) * K + k] = static_cast<uint8_t>(sgn | (exp << 3) | 4u);
                }
            }

            uint64_t ev = 0;
            CHECK(stream->begin_frame().ok());
            P93QuantParams qp{N, K, 1u, 1.0f};
            const BufferView qbufs[4] = {b_fp8.view(), b_fsc.view(), b_ui2w.view(), b_scz.view()};
            stream->dispatch_threadgroups(pl_q_ui2, (N + 7u) / 8u, K / 128u, 1u, 256u, 1u, 1u, qbufs, 4u, &qp, sizeof(qp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            P93LinearParams lp{M, N, K, 1u, 0u, 0u, 0u, 0u};
            const BufferView hbufs[4] = {b_x.view(), b_ui2w.view(), b_scz.view(), b_lg.view()};
            stream->dispatch_threadgroups(pl_h_ui2, (N + 31u) / 32u, (M + 15u) / 16u, 1u, 128u, 1u, 1u, hbufs, 4u, &lp, sizeof(lp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            P93Top64RefineParams rp{N, M, C, N, K, 1u, 1.0f, 64u};
            const BufferView rbufs[9] = {
                b_lg.view(), b_x.view(), b_fp8.view(), b_fsc.view(),
                b_s1i.view(), b_s1v.view(), b_ci.view(), b_cb.view(), b_ctr.view().slice(0u, 256u)
            };
            stream->dispatch_threadgroups(pl_t64_ref, C, M, 1u, 256u, 1u, 1u, rbufs, 9u, &rp, sizeof(rp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            // Check uint2 dequant dot product matches GPU output tightly
            const auto* ui2_w  = static_cast<const uint8_t*>(b_ui2w.host_ptr);
            const auto* scz16  = static_cast<const uint16_t*>(b_scz.host_ptr);
            const auto* lg_gpu = static_cast<const uint16_t*>(b_lg.host_ptr);
            double max_ui2_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; n += 13u) {
                    double ref = 0.0;
                    for (uint32_t kg = 0; kg < K / 128u; ++kg) {
                        __fp16 hs{}, hz{};
                        std::memcpy(&hs, &scz16[(size_t(kg) * N + n) * 2u + 0u], 2);
                        std::memcpy(&hz, &scz16[(size_t(kg) * N + n) * 2u + 1u], 2);
                        const double sc = static_cast<double>(hs), zp = static_cast<double>(hz);
                        for (uint32_t k = kg * 128u; k < (kg + 1u) * 128u; ++k) {
                            const uint8_t byte = ui2_w[size_t(n) * (K / 4u) + (k >> 2u)];
                            const int q = (byte >> ((k & 3u) * 2u)) & 3;
                            ref += static_cast<double>(bf16_to_f32(xp[size_t(m) * K + k])) * (sc * q + zp);
                        }
                    }
                    const double got = static_cast<double>(bf16_to_f32(lg_gpu[size_t(m) * N + n]));
                    max_ui2_err = std::max(max_ui2_err, std::abs(ref - got));
                }
            }
            CHECK(max_ui2_err < 0.15);

            // Check Top-16 FP8 refined IDs & logits match exact FP8 matrix product on all 7 rows!
            const auto* got_ids  = static_cast<const int32_t*>(b_ci.host_ptr);
            const auto* got_vals = static_cast<const float*>(b_cb.host_ptr);
            double max_ref_err = 0.0;
            uint32_t top16_exact = 0u;
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<std::pair<float, int32_t>> fp8_scores(N);
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(bf16_to_f32(xp[size_t(m) * K + k])) *
                               static_cast<double>(fp8_to_f32(wp[size_t(n) * K + k], sp[n]));
                    }
                    fp8_scores[n] = {static_cast<float>(acc), static_cast<int32_t>(n)};
                }
                std::partial_sort(fp8_scores.begin(), fp8_scores.begin() + 16, fp8_scores.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });
                for (uint32_t j = 0; j < 16u; ++j) {
                    if (got_ids[size_t(m) * 16u + j] == fp8_scores[j].second) ++top16_exact;
                    max_ref_err = std::max(max_ref_err, std::abs(double(got_vals[size_t(m) * 16u + j]) - double(fp8_scores[j].first)));
                }
            }
            std::printf("  [P9.3-EXACT] max_ui2_err=%.4f top16_exact=%u/%u max_fp8_ref_err=%.6f\n",
                        max_ui2_err, top16_exact, M * 16u, max_ref_err);
            CHECK(top16_exact == M * 16u);
            CHECK(max_ref_err < 1e-3);
        }

        // 2) Full [200058, 2304] Mp=7 Head+Top16 A/B AND M=8 Body BN32 / SwiGLU Dual A/B
        {
            const uint32_t Mp = 7u, V = 200058u, K = 2304u, C = 64u;
            MetalBuffer bx, bfp8, bfsc, bi4w, bi4s, bu2w, bu2s, blg, bs1i, bs1v, bci, bcb, bctr;
            CHECK(dev->alloc_shared(uint64_t(Mp) * K * 2ULL, 128ULL, &bx).ok());
            CHECK(dev->alloc_shared(uint64_t(V) * K, 128ULL, &bfp8).ok());
            CHECK(dev->alloc_shared(uint64_t(V) * sizeof(float), 128ULL, &bfsc).ok());
            CHECK(dev->alloc_shared(uint64_t(V) * (K / 2u), 128ULL, &bi4w).ok());
            CHECK(dev->alloc_shared(uint64_t(K / 128u) * V * 2ULL, 128ULL, &bi4s).ok());
            CHECK(dev->alloc_shared(uint64_t(V) * (K / 4u), 128ULL, &bu2w).ok());
            CHECK(dev->alloc_shared(uint64_t(K / 128u) * V * 4ULL, 128ULL, &bu2s).ok());
            CHECK(dev->alloc_shared(uint64_t(Mp) * V * 2ULL, 128ULL, &blg).ok());
            CHECK(dev->alloc_shared(uint64_t(Mp) * C * 16u * sizeof(int32_t), 128ULL, &bs1i).ok());
            CHECK(dev->alloc_shared(uint64_t(Mp) * C * 16u * sizeof(float), 128ULL, &bs1v).ok());
            CHECK(dev->alloc_shared(uint64_t(Mp) * 16u * sizeof(int32_t), 128ULL, &bci).ok());
            CHECK(dev->alloc_shared(uint64_t(Mp) * 16u * sizeof(float), 128ULL, &bcb).ok());
            CHECK(dev->alloc_shared(256ULL, 128ULL, &bctr).ok());
            std::memset(bx.host_ptr, 0, bx.size);
            std::memset(bfp8.host_ptr, 0x30, bfp8.size);
            std::memset(bi4w.host_ptr, 0, bi4w.size);
            std::memset(bu2w.host_ptr, 0, bu2w.size);
            std::memset(bctr.host_ptr, 0, bctr.size);
            auto* scf = static_cast<float*>(bfsc.host_ptr);
            for (uint32_t v = 0; v < V; ++v) scf[v] = 1.0f / 256.0f;
            auto* bxp = static_cast<uint16_t*>(bx.host_ptr);
            for (uint32_t i = 0; i < Mp * K; ++i) bxp[i] = f32_to_bf16(0.02f * std::sin(float(i)));

            P93LinearParams lp{Mp, V, K, 1u, 0u, 0u, 0u, 0u};
            P93Top16Params tp{V, Mp, C, V};
            P93Top64RefineParams rp{V, Mp, C, V, K, 1u, 1.0f, 64u};

            const double t_i4 = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bi4w.view(), bi4s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_i4, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tb[6] = {blg.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t16, C, Mp, 1u, 256u, 1u, 1u, tb, 6u, &tp, sizeof(tp));
            }, 6);
            const double t_u2 = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_ui2, (V + 31u) / 32u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tb[6] = {blg.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t16, C, Mp, 1u, 256u, 1u, 1u, tb, 6u, &tp, sizeof(tp));
            }, 6);
            const double t_u2_ref = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_ui2, (V + 31u) / 32u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView rb[9] = {blg.view(), bx.view(), bfp8.view(), bfsc.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t64_ref, C, Mp, 1u, 256u, 1u, 1u, rb, 9u, &rp, sizeof(rp));
            }, 6);

            MetalPipeline pl_h_ui2_b64k64, pl_h_ui2_b64k128, pl_pcn256;
            CHECK(dev->get_pipeline("dflash_head_uint2_nax_bn64_k64", &pl_h_ui2_b64k64).ok());
            CHECK(dev->get_pipeline("dflash_head_uint2_nax_bn64_k128", &pl_h_ui2_b64k128).ok());
            CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_int4_bk256", &pl_pcn256).ok());

            {
                auto* bu2_wp = static_cast<uint8_t*>(bu2w.host_ptr);
                auto* bu2_sp = static_cast<uint16_t*>(bu2s.host_ptr);
                for (size_t i = 0; i < 4096u; ++i) bu2_wp[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
                for (size_t kg = 0; kg < K / 128u; ++kg) {
                    for (uint32_t v = 0; v < 256u; ++v) {
                        __fp16 hs(0.05f), hz(-0.02f);
                        std::memcpy(&bu2_sp[(kg * V + v) * 2u + 0u], &hs, 2);
                        std::memcpy(&bu2_sp[(kg * V + v) * 2u + 1u], &hz, 2);
                    }
                }
                uint64_t cev = 0;
                CHECK(stream->begin_frame().ok());
                const BufferView hb[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_ui2, (V + 31u) / 32u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                CHECK(stream->commit(&cev).ok());
                CHECK(stream->wait_event(cev).ok());
                std::vector<uint16_t> ref_b32(Mp * 256u);
                const auto* lgp = static_cast<const uint16_t*>(blg.host_ptr);
                for (uint32_t m = 0; m < Mp; ++m) std::memcpy(&ref_b32[m * 256u], lgp + size_t(m) * V, 256u * 2u);

                for (const MetalPipeline* ppl : {&pl_h_ui2_b64k64, &pl_h_ui2_b64k128}) {
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(*ppl, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                    CHECK(stream->commit(&cev).ok());
                    CHECK(stream->wait_event(cev).ok());
                    double me = 0.0;
                    for (uint32_t m = 0; m < Mp; ++m) {
                        for (uint32_t v = 0; v < 256u; ++v) {
                            me = std::max(me, std::abs(double(bf16_to_f32(ref_b32[m * 256u + v])) - double(bf16_to_f32(lgp[size_t(m) * V + v]))));
                        }
                    }
                    CHECK(me < 0.05);
                }
            }

            const double t_u2_64k64 = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_ui2_b64k64, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tb[6] = {blg.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t16, C, Mp, 1u, 256u, 1u, 1u, tb, 6u, &tp, sizeof(tp));
            }, 6);
            const double t_u2_64k128 = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_ui2_b64k128, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tb[6] = {blg.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t16, C, Mp, 1u, 256u, 1u, 1u, tb, 6u, &tp, sizeof(tp));
            }, 6);

            // Body BN32 vs BN16 vs BK256 + SwiGLU dual vs slim correctness & speed at M=8, I=6912
            const uint32_t Mb = 8u, H = 2304u, I = 6912u, Kd = 6912u, G = 144u;
            MetalBuffer mb_x, mb_w, mb_sc, mb_bk, mb_dk, mb_res, mb_out16, mb_out32, mb_out256, mb_ss16, mb_ss32;
            MetalBuffer sw_w, sw_sc, sw_out1, sw_out2;
            CHECK(dev->alloc_shared(uint64_t(Mb) * Kd * 2ULL, 128ULL, &mb_x).ok());
            CHECK(dev->alloc_shared(uint64_t(H) * (Kd / 2u), 128ULL, &mb_w).ok());
            CHECK(dev->alloc_shared(uint64_t(Kd / 64u) * H * sizeof(float), 128ULL, &mb_sc).ok());
            CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &mb_bk).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * 4ULL * G * 2ULL, 128ULL, &mb_dk).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &mb_res).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &mb_out16).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &mb_out32).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &mb_out256).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * 256ULL * sizeof(float), 128ULL, &mb_ss16).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * 256ULL * sizeof(float), 128ULL, &mb_ss32).ok());
            CHECK(dev->alloc_shared(uint64_t(2u * I) * (H / 2u), 128ULL, &sw_w).ok());
            CHECK(dev->alloc_shared(uint64_t(H / 64u) * (2u * I) * sizeof(float), 128ULL, &sw_sc).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * I * 2ULL, 128ULL, &sw_out1).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * I * 2ULL, 128ULL, &sw_out2).ok());

            auto fill_bf = [&](MetalBuffer& b, float s) {
                auto* p = static_cast<uint16_t*>(b.host_ptr);
                for (size_t i = 0; i < b.size / 2u; ++i) p[i] = f32_to_bf16(s * std::sin(float(i) * 0.13f));
            };
            fill_bf(mb_x, 0.08f); fill_bf(mb_bk, 0.4f); fill_bf(mb_dk, 0.2f); fill_bf(mb_res, 0.5f);
            auto* mwp = static_cast<uint8_t*>(mb_w.host_ptr);
            for (size_t i = 0; i < mb_w.size; ++i) mwp[i] = static_cast<uint8_t>((i * 53u + 17u) & 0x77u);
            auto* msp = static_cast<float*>(mb_sc.host_ptr);
            for (size_t i = 0; i < mb_sc.size / 4u; ++i) msp[i] = 0.02f;
            auto* swp = static_cast<uint8_t*>(sw_w.host_ptr);
            for (size_t i = 0; i < sw_w.size; ++i) swp[i] = static_cast<uint8_t>((i * 41u + 9u) & 0x77u);
            auto* ssp = static_cast<float*>(sw_sc.host_ptr);
            for (size_t i = 0; i < sw_sc.size / 4u; ++i) ssp[i] = 0.02f;

            P93PcnParams pcp{Mb, H, Kd, 1u, H, 6u, G, 2u, Mb, 0u, 1e-6f, 0u};
            P93LinearParams swp_par{Mb, I, H, 1u, 0u, 0u, 0u, 6u};
            uint64_t ev = 0;
            CHECK(stream->begin_frame().ok());
            const BufferView b16[8] = {mb_x.view(), mb_w.view(), mb_sc.view(), mb_bk.view(), mb_dk.view(), mb_res.view(), mb_out16.view(), mb_ss16.view()};
            const BufferView b32[8] = {mb_x.view(), mb_w.view(), mb_sc.view(), mb_bk.view(), mb_dk.view(), mb_res.view(), mb_out32.view(), mb_ss32.view()};
            const BufferView b256[8] = {mb_x.view(), mb_w.view(), mb_sc.view(), mb_bk.view(), mb_dk.view(), mb_res.view(), mb_out256.view(), mb_ss16.view()};
            stream->dispatch_threadgroups(pl_pcn16, (H + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, b16, 8u, &pcp, sizeof(pcp));
            stream->dispatch_threadgroups(pl_pcn32, (H + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, b32, 8u, &pcp, sizeof(pcp));
            stream->dispatch_threadgroups(pl_pcn256, (H + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, b256, 8u, &pcp, sizeof(pcp));
            const BufferView swb1[4] = {mb_x.view(), sw_w.view(), sw_sc.view(), sw_out1.view()};
            const BufferView swb2[4] = {mb_x.view(), sw_w.view(), sw_sc.view(), sw_out2.view()};
            stream->dispatch_threadgroups(pl_sw_slim, (I + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, swb1, 4u, &swp_par, sizeof(swp_par));
            stream->dispatch_threadgroups(pl_sw_dual, (I + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, swb2, 4u, &swp_par, sizeof(swp_par));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            double max_pcn_d = 0.0, max_pcn256_d = 0.0, max_sw_d = 0.0;
            const auto* o16 = static_cast<const uint16_t*>(mb_out16.host_ptr);
            const auto* o32 = static_cast<const uint16_t*>(mb_out32.host_ptr);
            const auto* o256 = static_cast<const uint16_t*>(mb_out256.host_ptr);
            for (uint32_t i = 0; i < Mb * H; ++i) {
                max_pcn_d = std::max(max_pcn_d, std::abs(double(bf16_to_f32(o16[i])) - double(bf16_to_f32(o32[i]))));
                max_pcn256_d = std::max(max_pcn256_d, std::abs(double(bf16_to_f32(o16[i])) - double(bf16_to_f32(o256[i]))));
            }
            const auto* so1 = static_cast<const uint16_t*>(sw_out1.host_ptr);
            const auto* so2 = static_cast<const uint16_t*>(sw_out2.host_ptr);
            for (uint32_t i = 0; i < Mb * I; ++i) max_sw_d = std::max(max_sw_d, std::abs(double(bf16_to_f32(so1[i])) - double(bf16_to_f32(so2[i]))));
            CHECK(max_pcn_d < 0.05);
            CHECK(max_pcn256_d < 0.05);
            CHECK(max_sw_d < 0.05);

            const double t_pcn16 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_pcn16, (H + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, b16, 8u, &pcp, sizeof(pcp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            const double t_pcn32 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_pcn32, (H + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, b32, 8u, &pcp, sizeof(pcp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            const double t_pcn256 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_pcn256, (H + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, b256, 8u, &pcp, sizeof(pcp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            const double t_sw1 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_sw_slim, (I + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, swb1, 4u, &swp_par, sizeof(swp_par));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            MetalPipeline pl_h_u2_b64_2x2, pl_h_i4_g256, pl_h_i4_2x64, pl_build_kp0, pl_build_n, pl_kp_i8_128, pl_kp_i8_256, pl_qkv128, pl_qkv256, pl_sw_dual32, pl_sw_slim_256, pl_pcn_32_256, pl_qkv_sk2, pl_rope_b;
            CHECK(dev->get_pipeline("dflash_head_uint2_nax_bn64_k128_2x2", &pl_h_u2_b64_2x2).ok());
            CHECK(dev->get_pipeline("dflash_head_int4_dma_g256_h", &pl_h_i4_g256).ok());
            CHECK(dev->get_pipeline("dflash_head_int4_dma_g128_2x64", &pl_h_i4_2x64).ok());
            CHECK(dev->get_pipeline("dflash_build_block_ln1_kp0_int8", &pl_build_kp0).ok());
            CHECK(dev->get_pipeline("dflash_build_block_and_ln1_bf16", &pl_build_n).ok());
            CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_g4", &pl_kp_i8_128).ok());
            CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_bk256", &pl_kp_i8_256).ok());
            CHECK(dev->get_pipeline("dflash_linear_nax_int4_g64", &pl_qkv128).ok());
            CHECK(dev->get_pipeline("dflash_linear_nax_int4_bn16_bk256", &pl_qkv256).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_bn32_dual", &pl_sw_dual32).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_g64_slim_bk256", &pl_sw_slim_256).ok());
            CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_int4_bn32_bk256", &pl_pcn_32_256).ok());
            CHECK(dev->get_pipeline("dflash_qkv_rope_ring_int4_splitk2", &pl_qkv_sk2).ok());
            CHECK(dev->get_pipeline("dflash_qk_rope_write_ring_batch", &pl_rope_b).ok());

            const double t_u2_b64_2x2 = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_u2_b64_2x2, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tb[6] = {blg.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t16, C, Mp, 1u, 256u, 1u, 1u, tb, 6u, &tp, sizeof(tp));
            }, 6);
            const double t_u2_b64k128_ref = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_ui2_b64k128, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView rb[9] = {blg.view(), bx.view(), bfp8.view(), bfsc.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t64_ref, C, Mp, 1u, 256u, 1u, 1u, rb, 9u, &rp, sizeof(rp));
            }, 6);

            // KP-int8 (10 calls) & L0 build+ln1+kp0 exactness + G=32 vs G=64 SwiGLU
            MetalBuffer kp_w8, kp_sc8, kp_lnw, kp_o1, kp_o2, kp_o3, b_x0, b_x0_ref, b_n_ref, kp_sw_g32;
            CHECK(dev->alloc_shared(4ULL * G * H, 128ULL, &kp_w8).ok());
            CHECK(dev->alloc_shared(4ULL * G * sizeof(float), 128ULL, &kp_sc8).ok());
            CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &kp_lnw).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &kp_o1).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &kp_o2).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &kp_o3).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &b_x0).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &b_x0_ref).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * H * 2ULL, 128ULL, &b_n_ref).ok());
            CHECK(dev->alloc_shared(uint64_t(H / 32u) * (2u * I) * sizeof(float), 128ULL, &kp_sw_g32).ok());
            fill_bf(kp_lnw, 0.8f);
            std::memset(kp_w8.host_ptr, 0x15, kp_w8.size);
            auto* k8s = static_cast<float*>(kp_sc8.host_ptr);
            for (uint32_t i = 0; i < 4u * G; ++i) k8s[i] = 0.01f;
            auto* swg32 = static_cast<float*>(kp_sw_g32.host_ptr);
            for (size_t i = 0; i < kp_sw_g32.size / 4u; ++i) swg32[i] = 0.02f;
            struct alignas(4) P93KpP { uint32_t M, H, G, K_conv, seq_len, has_scales, pad0, pad1; };
            struct alignas(4) P93BlkP { uint32_t H, M, seq_len, eps_bits; };
            float kp_eps = 1e-6f;
            uint32_t kp_eps_u = 0u;
            std::memcpy(&kp_eps_u, &kp_eps, 4);
            P93KpP kp_p{Mb, H, G, 2u, Mb, 1u, (144u << 8u), kp_eps_u};
            P93KpP kp_p0{Mb, H, G, 2u, 0u, 1u, 0u, kp_eps_u};
            P93BlkP blkp{H, Mb, 0u, kp_eps_u};
            P93LinearParams swp_g32{Mb, I, H, 1u, 0u, 0u, 0u, 5u};
            CHECK(stream->begin_frame().ok());
            const BufferView kpb1[8] = {mb_res.view(), mb_ss16.view(), kp_lnw.view(), kp_w8.view(), kp_sc8.view(), mb_bk.view(), mb_dk.view(), kp_o1.view()};
            const BufferView kpb2[8] = {mb_res.view(), mb_ss16.view(), kp_lnw.view(), kp_w8.view(), kp_sc8.view(), mb_bk.view(), mb_dk.view(), kp_o2.view()};
            stream->dispatch_threadgroups(pl_kp_i8_128, (G + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, kpb1, 8u, &kp_p, sizeof(kp_p));
            stream->dispatch_threadgroups(pl_kp_i8_256, (G + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, kpb2, 8u, &kp_p, sizeof(kp_p));
            const BufferView bn_bufs[5] = {mb_res.view(), mb_x.view(), kp_lnw.view(), b_x0_ref.view(), b_n_ref.view()};
            stream->dispatch_threadgroups(pl_build_n, Mb, 1u, 1u, 256u, 1u, 1u, bn_bufs, 5u, &blkp, sizeof(blkp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            const BufferView kpb_ref[8] = {b_n_ref.view(), mb_ss16.view(), kp_lnw.view(), kp_w8.view(), kp_sc8.view(), mb_bk.view(), mb_dk.view(), kp_o2.view()};
            stream->dispatch_threadgroups(pl_kp_i8_256, (G + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, kpb_ref, 8u, &kp_p0, sizeof(kp_p0));
            const BufferView kpb0[9] = {mb_res.view(), mb_x.view(), kp_lnw.view(), kp_w8.view(), kp_sc8.view(), mb_bk.view(), mb_dk.view(), kp_o3.view(), b_x0.view()};
            stream->dispatch_threadgroups(pl_build_kp0, (G + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, kpb0, 9u, &kp_p0, sizeof(kp_p0));
            const BufferView hb_2x2[4] = {bx.view(), bu2w.view(), bu2s.view(), blg.view()};
            stream->dispatch_threadgroups(pl_h_u2_b64_2x2, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb_2x2, 4u, &lp, sizeof(lp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* k2p = static_cast<const uint16_t*>(kp_o2.host_ptr);
            const auto* k3p = static_cast<const uint16_t*>(kp_o3.host_ptr);
            const auto* x0p = static_cast<const uint16_t*>(b_x0.host_ptr);
            const auto* x0r = static_cast<const uint16_t*>(b_x0_ref.host_ptr);
            for (uint32_t i = 0; i < Mb * H; ++i) {
                CHECK(x0p[i] == x0r[i]);
                CHECK(std::abs(double(bf16_to_f32(k2p[i])) - double(bf16_to_f32(k3p[i]))) < 0.05);
            }
            {
                const auto* lgp = static_cast<const uint16_t*>(blg.host_ptr);
                std::vector<uint16_t> r256(Mp * 256u);
                for (uint32_t m = 0; m < Mp; ++m) std::memcpy(&r256[m * 256u], lgp + size_t(m) * V, 256u * 2u);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_h_ui2, (V + 31u) / 32u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb_2x2, 4u, &lp, sizeof(lp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                for (uint32_t m = 0; m < Mp; ++m) {
                    for (uint32_t v = 0; v < 256u; ++v) {
                        CHECK(std::abs(double(bf16_to_f32(r256[m * 256u + v])) - double(bf16_to_f32(lgp[size_t(m) * V + v]))) < 0.05);
                    }
                }
            }

            const double t_kp128 = bench_fn([&]() { for (int l = 0; l < 10; ++l) { stream->dispatch_threadgroups(pl_kp_i8_128, (G + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, kpb1, 8u, &kp_p, sizeof(kp_p)); stream->stage_barrier(StageBarrier::DispatchToDispatch); } }, 6);
            const double t_kp256 = bench_fn([&]() { for (int l = 0; l < 10; ++l) { stream->dispatch_threadgroups(pl_kp_i8_256, (G + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, kpb2, 8u, &kp_p, sizeof(kp_p)); stream->stage_barrier(StageBarrier::DispatchToDispatch); } }, 6);
            const BufferView sw_g32b[4] = {mb_x.view(), sw_w.view(), kp_sw_g32.view(), sw_out1.view()};
            const double t_sw_g32 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_sw_slim, (I + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, sw_g32b, 4u, &swp_g32, sizeof(swp_g32));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            const double t_sw_slim256 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_sw_slim_256, (I + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, swb1, 4u, &swp_par, sizeof(swp_par));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            const double t_pcn_32_256 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_pcn_32_256, (H + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, b256, 8u, &pcp, sizeof(pcp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            const double t_i4_256 = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bi4w.view(), bi4s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_i4_g256, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tb[6] = {blg.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t16, C, Mp, 1u, 256u, 1u, 1u, tb, 6u, &tp, sizeof(tp));
            }, 6);
            const double t_i4_2x64 = bench_fn([&]() {
                const BufferView hb[4] = {bx.view(), bi4w.view(), bi4s.view(), blg.view()};
                stream->dispatch_threadgroups(pl_h_i4_2x64, (V + 127u) / 128u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb, 4u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView tb[6] = {blg.view(), bs1i.view(), bs1v.view(), bci.view(), bcb.view(), bctr.view().slice(0u, 256u)};
                stream->dispatch_threadgroups(pl_t16, C, Mp, 1u, 256u, 1u, 1u, tb, 6u, &tp, sizeof(tp));
            }, 6);

            // QKV+RoPE SplitK2 exactness & 5-layer speed vs QKV + RoPE
            MetalBuffer qk_w, qk_sc, qk_qn, qk_kn, qk_qkv, qk_qr1, qk_qr2, qk_sl1, qk_sl2, qk_ws, qk_ctr;
            CHECK(dev->alloc_shared(2560ULL * (H / 2u), 128ULL, &qk_w).ok());
            CHECK(dev->alloc_shared(uint64_t(H / 64u) * 2560u * sizeof(float), 128ULL, &qk_sc).ok());
            CHECK(dev->alloc_shared(128ULL * 2ULL, 128ULL, &qk_qn).ok());
            CHECK(dev->alloc_shared(128ULL * 2ULL, 128ULL, &qk_kn).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * 2560u * 2ULL, 128ULL, &qk_qkv).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * 2048u * 2ULL, 128ULL, &qk_qr1).ok());
            CHECK(dev->alloc_shared(uint64_t(Mb) * 2048u * 2ULL, 128ULL, &qk_qr2).ok());
            CHECK(dev->alloc_shared(4ULL * 1024u * 1024ULL, 128ULL, &qk_sl1).ok());
            CHECK(dev->alloc_shared(4ULL * 1024u * 1024ULL, 128ULL, &qk_sl2).ok());
            CHECK(dev->alloc_shared(2ULL * 20u * 16u * 128u * 4ULL, 128ULL, &qk_ws).ok());
            CHECK(dev->alloc_shared(256ULL, 128ULL, &qk_ctr).ok());
            fill_bf(qk_qn, 0.9f); fill_bf(qk_kn, 0.9f);
            std::memset(qk_w.host_ptr, 0x23, qk_w.size);
            std::memset(qk_ctr.host_ptr, 0, qk_ctr.size);
            auto* qks = static_cast<float*>(qk_sc.host_ptr);
            for (size_t i = 0; i < qk_sc.size / 4u; ++i) qks[i] = 0.01f;
            struct alignas(4) P93QkvRopeP {
                uint32_t T, H, num_q_heads, num_kv_heads, head_dim, ring_cap, batch_count, layer_idx;
                uint32_t has_scales, sc_stride, group_shift, pad0;
                float    eps, rope_theta;
                uint32_t pos0[16];
            } qrp{Mb, H, 16u, 2u, 128u, 256u, 1u, 0u, 1u, 2560u, 6u, 0u, 1e-6f, 10000.0f, {0}};
            struct alignas(4) P93RopeP {
                uint32_t T, num_q_heads, num_kv_heads, head_dim, ring_cap, batch_count, layer_idx, pad0;
                float    eps, rope_theta;
                uint32_t pos0[16];
            } rp_b{Mb, 16u, 2u, 128u, 256u, 1u, 0u, 0u, 1e-6f, 10000.0f, {0}};
            P93LinearParams qk_lp{Mb, 2560u, H, 1u, 0u, 0u, 0u, 2560u};
            CHECK(stream->begin_frame().ok());
            const BufferView qk_b[5] = {mb_res.view(), qk_w.view(), qk_sc.view(), mb_res.view(), qk_qkv.view()};
            stream->dispatch_threadgroups(pl_qkv128, (2560u + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, qk_b, 5u, &qk_lp, sizeof(qk_lp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            BufferView rb_b[20];
            rb_b[0] = qk_qkv.view(); rb_b[1] = qk_qn.view(); rb_b[2] = qk_kn.view(); rb_b[3] = qk_qr1.view();
            for (uint32_t i = 0; i < 16u; ++i) rb_b[4u + i] = qk_sl1.view();
            stream->dispatch_threadgroups(pl_rope_b, 20u, Mb, 1u, 128u, 1u, 1u, rb_b, 20u, &rp_b, sizeof(rp_b));
            BufferView sk2_b[24];
            sk2_b[0] = mb_res.view(); sk2_b[1] = qk_w.view(); sk2_b[2] = qk_sc.view();
            sk2_b[3] = qk_qn.view(); sk2_b[4] = qk_kn.view(); sk2_b[5] = qk_qr2.view();
            for (uint32_t i = 0; i < 16u; ++i) sk2_b[6u + i] = qk_sl2.view();
            sk2_b[22] = qk_ws.view(); sk2_b[23] = qk_ctr.view();
            stream->dispatch_threadgroups(pl_qkv_sk2, 20u, 2u, 1u, 128u, 1u, 1u, sk2_b, 24u, &qrp, sizeof(qrp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* qrp1 = static_cast<const uint16_t*>(qk_qr1.host_ptr);
            const auto* qrp2 = static_cast<const uint16_t*>(qk_qr2.host_ptr);
            for (uint32_t i = 0; i < Mb * 2048u; ++i) CHECK(std::abs(double(bf16_to_f32(qrp1[i])) - double(bf16_to_f32(qrp2[i]))) < 0.05);
            {
                const BufferView hb_i4[4] = {bx.view(), bi4w.view(), bi4s.view(), blg.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_h_i4_2x64, (V + 127u) / 128u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb_i4, 4u, &lp, sizeof(lp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                const auto* lgp = static_cast<const uint16_t*>(blg.host_ptr);
                std::vector<uint16_t> r256(Mp * 256u);
                for (uint32_t m = 0; m < Mp; ++m) std::memcpy(&r256[m * 256u], lgp + size_t(m) * V, 256u * 2u);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_h_i4, (V + 63u) / 64u, (Mp + 15u) / 16u, 1u, 128u, 1u, 1u, hb_i4, 4u, &lp, sizeof(lp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                for (uint32_t m = 0; m < Mp; ++m) {
                    for (uint32_t v = 0; v < 256u; ++v) CHECK(r256[m * 256u + v] == lgp[size_t(m) * V + v]);
                }
            }
            const double t_qkv_rope_sep = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_qkv128, (2560u + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, qk_b, 5u, &qk_lp, sizeof(qk_lp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_rope_b, 20u, Mb, 1u, 128u, 1u, 1u, rb_b, 20u, &rp_b, sizeof(rp_b));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);
            const double t_qkv_rope_sk2 = bench_fn([&]() {
                for (int l = 0; l < 5; ++l) {
                    stream->dispatch_threadgroups(pl_qkv_sk2, 20u, 2u, 1u, 128u, 1u, 1u, sk2_b, 24u, &qrp, sizeof(qrp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            }, 6);

            std::printf("  [P9.3] HEAD Mp=7(I4_g128h+t16=%.0fus I4_2x64+t16=%.0f I4_g256h+t16=%.0fus | UI2_b32=%.0f b64k64=%.0f b64k128=%.0f b64_2x2=%.0f | UI2+fp8=%.0f b64k128+fp8=%.0f) | 5xDn(bn16=%.0f bn32=%.0f bk256=%.0f 32_256=%.0f) | 5xSw(slim64=%.0f slim32=%.0f slim256=%.0f) | 10xKP(128=%.0f 256=%.0f) | 5xQKV+RoPE(sep=%.0f sk2=%.0f) exact!\n",
                        t_i4, t_i4_2x64, t_i4_256, t_u2, t_u2_64k64, t_u2_64k128, t_u2_b64_2x2, t_u2_ref, t_u2_b64k128_ref,
                        t_pcn16, t_pcn32, t_pcn256, t_pcn_32_256, t_sw1, t_sw_g32, t_sw_slim256, t_kp128, t_kp256, t_qkv_rope_sep, t_qkv_rope_sk2);
        }
    }
    return 0;
}

int test_p9_multirow_headscreen_and_b16(const std::string& tmp_dir) {
    const std::string p = tmp_dir + "/p9_multirow_hs_b16.dynamo";
    const DynamoModelDims dims = ModelConfig::default_inkling2_dims();
    CHECK(write_synthetic_bundle(
        p, WeightTier::P12, DraftWeightTier::BF16,
        kFlagDeinterleavedW13 | kFlagTransposedRelProj | kFlagHasHeadScreen | kFlagHasDSpark | kFlagHasFoldedMarkov,
        dims, true));

    MockMetalDevice dev;
    std::unique_ptr<DynamoWeights> weights;
    WeightLoadOptions opts{};
    CHECK(DynamoWeights::load(p, &dev, opts, &weights).ok());

    EngineConfig ecfg{};
    ecfg.prefill_chunk = 32;
    ecfg.busy_chunk    = 32;
    ecfg.max_num_seqs  = 16;
    ecfg.enable_macro_fused = true;
    ecfg.spec.mode = SpecMode::Cascade;
    ecfg.spec.enable_head_screen = true;
    ecfg.spec.use_open_verify = true;

    MockCommandStream stream;
    MockArena arena(dev, 128ULL * 1024ULL * 1024ULL);
    MockKVCacheManager kv_mgr(dev);
    RecordingKernelRegistry reg;
    InklingGraph graph(ecfg, *weights, dev, stream, reg, kv_mgr, arena);
    CHECK(graph.init().ok());

    SequenceKVState* vslots[16]{};
    int32_t in_toks[16]{};
    uint32_t positions[16]{};
    const SamplingParams* sps[16]{};
    uint32_t gen_cnts[16]{};
    int32_t out_toks[16]{};
    bool out_eos[16]{};
    SamplingParams sp_greedy{};
    SamplingParams sp_sampled{};
    sp_sampled.temperature = 1.0f;

    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(kv_mgr.acquire_slot(i, &vslots[i]).ok());
        CHECK(kv_mgr.ensure_capacity(*vslots[i], 32u).ok());
        vslots[i]->seq_len = 8u + (i & 3u);
        in_toks[i] = 100 + static_cast<int32_t>(i);
        positions[i] = vslots[i]->seq_len;
        sps[i] = &sp_greedy;
        gen_cnts[i] = 1u;
    }

    // (a) [P9.4] B=8 greedy batched decode -> 1-pass Multi-Row HeadScreen (exact 8*H*2 B & 8*4 B slices!)
    reg.head_screen_calls = 0u;
    reg.last_hs_hidden_bytes = 0u;
    reg.last_hs_out_id_bytes = 0u;
    reg.last_hs_out_max_bytes = 0u;
    ForwardTraceStats tr_b8{};
    CHECK(graph.run_batched_decode_step(vslots, in_toks, positions, sps, gen_cnts, 8u,
                                        out_toks, out_eos, &tr_b8).ok());
    CHECK(tr_b8.head_screen_calls == 1u);
    CHECK(tr_b8.full_lm_head_calls == 0u);
    CHECK(reg.head_screen_calls == 1u);
    CHECK(reg.last_hs_hidden_bytes == 8ULL * static_cast<uint64_t>(dims.hidden_size) * 2ULL);
    CHECK(reg.last_hs_out_id_bytes == 8ULL * sizeof(int32_t));
    CHECK(reg.last_hs_out_max_bytes == 8ULL * sizeof(float));
    for (uint32_t i = 0; i < 8u; ++i) {
        CHECK(vslots[i]->seq_len == positions[i] + 1u);
        CHECK(out_toks[i] == reg.next_greedy_token);
        positions[i] = vslots[i]->seq_len;
    }

    // (b) [P9.4] B=16 greedy batched decode -> NAX LmHeadFull fast path (R=16 avoids 17-disp HeadScreen refine!)
    reg.head_screen_calls = 0u;
    ForwardTraceStats tr_b16{};
    CHECK(graph.run_batched_decode_step(vslots, in_toks, positions, sps, gen_cnts, 16u,
                                        out_toks, out_eos, &tr_b16).ok());
    CHECK(tr_b16.head_screen_calls == 0u);
    CHECK(tr_b16.full_lm_head_calls == 1u);
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(vslots[i]->seq_len == positions[i] + 1u);
        CHECK(out_toks[i] == reg.next_greedy_token);
    }

    // (c) [P9.4] R=8 (K=7) greedy spec verify -> 1-pass Multi-Row HeadScreen (exact 8*H*2 B & 8*4 B slices!)
    reg.head_screen_calls = 0u;
    reg.last_hs_hidden_bytes = 0u;
    reg.last_hs_out_id_bytes = 0u;
    reg.last_hs_out_max_bytes = 0u;
    reg.mock_verify_accept = 7u;
    int32_t d7[7]{};
    for (uint32_t j = 0; j < 7u; ++j) d7[j] = 500 + static_cast<int32_t>(j);
    SpecStepOutcome vout{};
    ForwardTraceStats tr_v8{};
    CHECK(graph.run_spec_verify_step(*vslots[0], 101, vslots[0]->seq_len, d7, nullptr, 7u,
                                     sp_greedy, BufferView{}, 2u, &vout, &tr_v8).ok());
    CHECK(tr_v8.head_screen_calls == 1u);
    CHECK(tr_v8.full_lm_head_calls == 0u);
    CHECK(reg.head_screen_calls == 1u);
    CHECK(reg.last_hs_hidden_bytes == 8ULL * static_cast<uint64_t>(dims.hidden_size) * 2ULL);
    CHECK(reg.last_hs_out_id_bytes == 8ULL * sizeof(int32_t));
    CHECK(reg.last_hs_out_max_bytes == 8ULL * sizeof(float));
    CHECK(vout.draft_accepted == 7u);

    // (d) [P9.4] B=16 T=1.0 sampled batched decode -> bypasses HeadScreen with mandatory softcap=30.0f
    for (uint32_t i = 0; i < 16u; ++i) {
        positions[i] = vslots[i]->seq_len;
        sps[i] = &sp_sampled;
    }
    reg.head_screen_calls = 0u;
    reg.last_softcap = 0.0f;
    ForwardTraceStats tr_s16{};
    CHECK(graph.run_batched_decode_step(vslots, in_toks, positions, sps, gen_cnts, 16u,
                                        out_toks, out_eos, &tr_s16).ok());
    CHECK(tr_s16.head_screen_calls == 0u);
    CHECK(tr_s16.full_lm_head_calls == 1u);
    CHECK(std::abs(reg.last_softcap - 30.0f) < 1e-6f);

    // (e) [P9.4] Packed prefill multi-finishers propagate sparse logit_bias cleanly
    SequenceKVState* pf_slots[2]{vslots[0], vslots[1]};
    pf_slots[0]->seq_len = 0u;
    pf_slots[1]->seq_len = 0u;
    std::vector<int32_t> pt0(8, 11), pt1(8, 22);
    const int32_t* pf_toks[2] = {pt0.data(), pt1.data()};
    const uint32_t pf_tlens[2] = {8u, 8u};
    const uint32_t pf_pos[2] = {0u, 0u};
    const uint32_t pf_chunks[2] = {8u, 8u};
    SamplingParams sp_bias0 = sp_greedy;
    sp_bias0.logit_bias = {{42, 3.5f}, {77, -1.5f}};
    SamplingParams sp_bias1 = sp_greedy;
    sp_bias1.logit_bias = {{99, 1.25f}};
    const SamplingParams* pf_sps[2] = {&sp_bias0, &sp_bias1};
    const uint32_t pf_gens[2] = {0u, 0u};
    const bool pf_dspark[2] = {false, false};
    int32_t pf_out[2]{};
    bool pf_eos[2]{};
    reg.last_bias_count = 0u;
    CHECK(graph.run_packed_prefill_step(pf_slots, pf_toks, pf_tlens, pf_pos, pf_chunks,
                                        pf_sps, pf_gens, pf_dspark, 2u, pf_out, pf_eos).ok());
    CHECK(reg.last_bias_count == 1u);

    std::filesystem::remove(p);
    std::cout << "[PASS] [P9.4] test_p9_multirow_headscreen_and_b16 (B=8/R=8 HS, B=16 NAX+T=1.0, packed logit_bias)\n";
    return 0;
}

int test_p10_tree_cpu_graph_and_env(const std::string& tmp_dir) {
    // Verify C++20 tree trait detection and DYNAMO_DFLASH_TREE env override semantics cleanly.
    const std::string p = tmp_dir + "/p10_cpu_tree.dynamo";
    const DynamoModelDims dims = ModelConfig::default_inkling2_dims();
    CHECK(write_synthetic_bundle(
        p, WeightTier::P12, DraftWeightTier::BF16,
        kFlagDeinterleavedW13 | kFlagTransposedRelProj | kFlagHasHeadScreen | kFlagHasDSpark | kFlagHasFoldedMarkov,
        dims, true));

    MockMetalDevice dev;
    std::unique_ptr<DynamoWeights> weights;
    WeightLoadOptions opts{};
    CHECK(DynamoWeights::load(p, &dev, opts, &weights).ok());

    EngineConfig ecfg{};
    ecfg.prefill_chunk = 32;
    ecfg.busy_chunk    = 32;
    ecfg.max_num_seqs  = 4;
    ecfg.spec.mode     = SpecMode::Cascade;

    MockCommandStream stream;
    MockKVCacheManager kv_mgr(dev);
    RecordingKernelRegistry reg;

    const char* prev_env = std::getenv("DYNAMO_DFLASH_TREE");
    std::string saved_env = prev_env ? prev_env : "";
    const bool had_env = (prev_env != nullptr);
    const char* prev_mode = std::getenv("DYNAMO_DFLASH_MODE");
    std::string saved_mode = prev_mode ? prev_mode : "";
    const bool had_mode = (prev_mode != nullptr);
    ::setenv("DYNAMO_DFLASH_MODE", "off", 1);

    // RecordingKernelRegistry lacks AttnDispatcher tree methods -> CompositeKernelRegistry::has_tree_support() is false
    ::setenv("DYNAMO_DFLASH_TREE", "1", 1);
    {
        MockArena arena1(dev, 128ULL * 1024ULL * 1024ULL);
        InklingGraph graph(ecfg, *weights, dev, stream, reg, kv_mgr, arena1);
        Status init_st = graph.init();
        if (!init_st.ok()) {
            std::cerr << "graph.init() failed: " << init_st.message << "\n";
            return 1;
        }
        CHECK(!graph.dflash_tree_enabled());
        CHECK(!graph.dflash_tree_enabled_for_temp(0.0f));
        CHECK(!graph.dflash_tree_enabled_for_temp(1.0f));
    }
    ::setenv("DYNAMO_DFLASH_TREE", "0", 1);
    {
        MockArena arena2(dev, 128ULL * 1024ULL * 1024ULL);
        InklingGraph graph(ecfg, *weights, dev, stream, reg, kv_mgr, arena2);
        Status init_st = graph.init();
        if (!init_st.ok()) {
            std::cerr << "graph.init() failed: " << init_st.message << "\n";
            return 1;
        }
        CHECK(!graph.dflash_tree_enabled());
        CHECK(!graph.dflash_tree_enabled_for_temp(1.0f));
    }
    if (had_env) {
        ::setenv("DYNAMO_DFLASH_TREE", saved_env.c_str(), 1);
    } else {
        ::unsetenv("DYNAMO_DFLASH_TREE");
    }
    if (had_mode) {
        ::setenv("DYNAMO_DFLASH_MODE", saved_mode.c_str(), 1);
    } else {
        ::unsetenv("DYNAMO_DFLASH_MODE");
    }

    // DFlashTreePlan invariants check
    DFlashTreePlan plan{};
    plan.R = 4u;
    plan.trunk_k = 2u;
    plan.is_tree = true;
    plan.parent[0] = -1; plan.depth[0] = 0u; plan.ancestor_mask[0] = 1u;
    plan.parent[1] =  0; plan.depth[1] = 1u; plan.ancestor_mask[1] = 3u;
    plan.parent[2] =  1; plan.depth[2] = 2u; plan.ancestor_mask[2] = 7u;
    plan.parent[3] =  0; plan.depth[3] = 1u; plan.ancestor_mask[3] = 9u;
    for (uint32_t r = 1u; r < plan.R; ++r) {
        CHECK(plan.parent[r] >= 0 && static_cast<uint32_t>(plan.parent[r]) < r);
        const uint32_t pu = static_cast<uint32_t>(plan.parent[r]);
        CHECK(plan.ancestor_mask[r] == (plan.ancestor_mask[pu] | (1u << r)));
    }

    std::filesystem::remove(p);
    std::cout << "[PASS] [P10.3] test_p10_tree_cpu_graph_and_env (tree concept gate & DFlashTreePlan invariants)\n";
    return 0;
}

int test_p10_tree_mode_b_unbiased_and_build(const std::string& metallib) {
    struct DFlashTreeBuildParamsHost {
        uint32_t K_draft;
        uint32_t max_tree_rows;
        uint32_t top_k;
        uint32_t rank;
        uint32_t anchor_pos;
        uint32_t seed_lo;
        uint32_t seed_hi;
        int32_t  eos_token_id;
        uint32_t ignore_eos;
        uint32_t tree_enabled;
        uint32_t vocab_cb;
        uint32_t min_draft_k;
        float    softcap;
        float    temperature;
        float    step_tau;
        float    cum_cut;
        float    tau_branch_top1;
        float    tau_alt;
        float    tau_alt3;
        float    tau_branch_path;
        float    tau_branch_path3;
        float    tau_ext_step;
        float    tau_ext_path;
        uint32_t max_branch_s;
        uint32_t max_branch_depth;
        uint32_t pad0;
        uint32_t pad1;
        uint32_t pad2;
    };
    struct DFlashCompactTapsParamsHost {
        uint32_t H;
        uint32_t win_len;
        uint32_t win_lanes[16];
        uint32_t pad0;
        uint32_t pad1;
    };

    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    };

    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 8u, &stream).ok());

    GpuSampler sampler;
    CHECK(sampler.init(*dev, 16u, 64u).ok());
    CHECK(sampler.has_verify_tree());

    MetalPipeline pl_tree_build, pl_compact_taps;
    CHECK(dev->get_pipeline("dflash_tree_build", &pl_tree_build).ok());
    CHECK(dev->get_pipeline("dflash_compact_taps", &pl_compact_taps).ok());

    constexpr uint32_t kBatch = 64u;
    constexpr uint32_t kV     = kVocabSizeReal; // 200058
    constexpr uint32_t kRank  = 256u;
    constexpr uint32_t kMaxK  = 8u;
    constexpr uint32_t kR     = 6u;

    // ------------------------------------------------------------------------
    // [P10.1a] Exact Analytic Proof (< 1e-6) + N=8192 End-to-End GPU Proof
    // (dflash_tree_build -> GpuSampler::encode_verify_tree) at T=1.0, m=3 + branches!
    // ------------------------------------------------------------------------
    {
        // Root target tokens {101, 102, 103, 104, 105}:
        //   Draft q  = {0.45, 0.30, 0.15, 0.10, 0.00} (105 NOT in draft candidates!)
        //   Target p = {0.25, 0.42, 0.10, 0.13, 0.10} (mix of p < q, p > q, and out-of-cand!)
        const int32_t root_toks[5] = {101, 102, 103, 104, 105};
        const double  q_root[4]    = {0.45, 0.30, 0.15, 0.10};
        const double  p_root[5]    = {0.25, 0.42, 0.10, 0.13, 0.10};

        // 1) Exact analytic Plackett-Luce Gumbel-Top-3 + Mode B residual marginal check (< 1e-6)
        double p_analytic[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for (int i0 = 0; i0 < 4; ++i0) {
            for (int i1 = 0; i1 < 4; ++i1) {
                if (i1 == i0) continue;
                for (int i2 = 0; i2 < 4; ++i2) {
                    if (i2 == i0 || i2 == i1) continue;
                    const double q0 = q_root[i0];
                    const double q1 = q_root[i1] / (1.0 - q0);
                    const double q2 = q_root[i2] / (1.0 - q0 - q_root[i1]);
                    const double w_tuple = q0 * q1 * q2;

                    const int seq[3] = {i0, i1, i2};
                    double res[5];
                    for (int t = 0; t < 5; ++t) res[t] = p_root[t];
                    bool alive[4] = {true, true, true, true};
                    double Q_rem = 1.0;
                    double Z = 1.0;
                    double p_survive = 1.0;

                    for (int j = 0; j < 3; ++j) {
                        const int c = seq[j];
                        const double qc = q_root[c] / Q_rem;
                        const double pc = res[c] / Z;
                        const double acc = std::min(1.0, pc / qc);
                        p_analytic[c] += w_tuple * p_survive * acc;
                        p_survive *= (1.0 - acc);

                        double new_res[5];
                        double new_Z = 0.0;
                        for (int t = 0; t < 5; ++t) {
                            const double qt = (t < 4 && alive[t]) ? (q_root[t] / Q_rem) : 0.0;
                            new_res[t] = std::max(0.0, res[t] / Z - qt);
                            new_Z += new_res[t];
                        }
                        for (int t = 0; t < 5; ++t) res[t] = new_res[t];
                        Z = new_Z;
                        alive[c] = false;
                        Q_rem -= q_root[c];
                    }
                    if (p_survive > 0.0 && Z > 0.0) {
                        for (int t = 0; t < 5; ++t) {
                            p_analytic[t] += w_tuple * p_survive * (res[t] / Z);
                        }
                    }
                }
            }
        }
        double max_analytic_bias = 0.0;
        for (int t = 0; t < 5; ++t) {
            max_analytic_bias = std::max(max_analytic_bias, std::abs(p_analytic[t] - p_root[t]));
        }
        CHECK(max_analytic_bias < 1e-6);

        // Child tokens for s=1..2: draft {201, 202} q={0.70, 0.30}; target {201:0.40, 202:0.35, 203:0.25}
        const int32_t child_toks[3] = {201, 202, 203};
        const double  p_child[3]    = {0.40, 0.35, 0.25};

        auto prob_to_pre_softcap_logit = [](double prob) -> float {
            // softcap(x) = 30*tanh(x/30); choose x so 30*tanh(x/30) = log(prob)
            const double y = std::log(prob);
            return static_cast<float>(30.0 * std::atanh(y / 30.0));
        };

        // Shared draft buffers + zeroed codebook (pure cand_base scores for exact q probabilities)
        MetalBuffer b_dcids, b_dbase, b_dhp, b_pcb, b_scb, b_anc;
        MetalBuffer b_oids, b_oprobs, b_ok, b_trees, b_ncids, b_ncprobs;
        MetalBuffer b_logits, b_dummy_slot, b_outs;
        CHECK(dev->alloc_shared(uint64_t(kMaxK) * 16u * sizeof(int32_t), 128ULL, &b_dcids).ok());
        CHECK(dev->alloc_shared(uint64_t(kMaxK) * 16u * sizeof(float), 128ULL, &b_dbase).ok());
        CHECK(dev->alloc_shared(uint64_t(kMaxK) * kRank * sizeof(float), 128ULL, &b_dhp).ok());
        CHECK(dev->alloc_shared(512ULL * kRank * 2ULL, 128ULL, &b_pcb).ok());
        CHECK(dev->alloc_shared(512ULL * kRank * 2ULL, 128ULL, &b_scb).ok());
        CHECK(dev->alloc_shared(sizeof(int32_t) * 16ULL, 128ULL, &b_anc).ok());
        CHECK(dev->alloc_shared(kBatch * kMaxK * sizeof(int32_t), 128ULL, &b_oids).ok());
        CHECK(dev->alloc_shared(kBatch * kMaxK * sizeof(float), 128ULL, &b_oprobs).ok());
        CHECK(dev->alloc_shared(kBatch * sizeof(uint32_t), 128ULL, &b_ok).ok());
        CHECK(dev->alloc_shared(kBatch * sizeof(DFlashTreeOutput), 128ULL, &b_trees).ok());
        CHECK(dev->alloc_shared(kBatch * 16ULL * 16ULL * sizeof(int32_t), 128ULL, &b_ncids).ok());
        CHECK(dev->alloc_shared(kBatch * 16ULL * 16ULL * sizeof(float), 128ULL, &b_ncprobs).ok());
        CHECK(dev->alloc_shared(uint64_t(kR) * kV * sizeof(float), 128ULL, &b_logits).ok());
        CHECK(dev->alloc_shared(256ULL, 128ULL, &b_dummy_slot).ok());
        CHECK(dev->alloc_shared(kBatch * sizeof(TreeVerifyOutput), 128ULL, &b_outs).ok());

        std::memset(b_dhp.host_ptr, 0, b_dhp.size);
        std::memset(b_pcb.host_ptr, 0, b_pcb.size);
        std::memset(b_scb.host_ptr, 0, b_scb.size);
        std::memset(b_dummy_slot.host_ptr, 0, b_dummy_slot.size);
        auto* dcids = static_cast<int32_t*>(b_dcids.host_ptr);
        auto* dbase = static_cast<float*>(b_dbase.host_ptr);
        for (uint32_t s = 0; s < kMaxK; ++s) {
            for (uint32_t j = 0; j < 16u; ++j) {
                dcids[s * 16u + j] = -1;
                dbase[s * 16u + j] = -1e4f;
            }
        }
        // s=0: 4 root candidates with exact probabilities q_root
        for (int j = 0; j < 4; ++j) {
            dcids[j] = root_toks[j];
            dbase[j] = prob_to_pre_softcap_logit(q_root[j]);
        }
        // s=1..2: 2 follow-on candidates with q={0.70, 0.30}
        for (uint32_t s = 1u; s < 4u; ++s) {
            dcids[s * 16u + 0u] = 201;
            dbase[s * 16u + 0u] = prob_to_pre_softcap_logit(0.70);
            dcids[s * 16u + 1u] = 202;
            dbase[s * 16u + 1u] = prob_to_pre_softcap_logit(0.30);
        }
        static_cast<int32_t*>(b_anc.host_ptr)[0] = 50;

        auto* lg = static_cast<float*>(b_logits.host_ptr);
        std::fill(lg, lg + size_t(kR) * kV, -1e4f);
        for (int t = 0; t < 5; ++t) {
            lg[root_toks[t]] = prob_to_pre_softcap_logit(p_root[t]);
        }
        for (uint32_t r = 1u; r < kR; ++r) {
            for (int t = 0; t < 3; ++t) {
                lg[size_t(r) * kV + child_toks[t]] = prob_to_pre_softcap_logit(p_child[t]);
            }
        }

        uint64_t ev = 0;
        uint64_t root_counts[5]{};
        uint64_t child_trunk_counts[3]{};
        uint64_t child_branch_counts[3]{};
        uint64_t child_trunk_tot = 0, child_branch_tot = 0;

        constexpr uint32_t kNumCommits = 128u; // 128 * 64 = 8192 full GPU joint trials
        constexpr uint32_t kTrials = kNumCommits * kBatch;
        for (uint32_t cb = 0; cb < kNumCommits; ++cb) {
            CHECK(stream->begin_frame().ok());
            for (uint32_t k = 0; k < kBatch; ++k) {
                const uint64_t seed = 0x9E3779B97F4A7C15ULL + uint64_t(cb) * kBatch + k;
                DFlashTreeBuildParamsHost bp{};
                bp.K_draft          = 2u;
                bp.max_tree_rows    = kR;
                bp.top_k            = 16u;
                bp.rank             = kRank;
                bp.anchor_pos       = 100u;
                bp.seed_lo          = uint32_t(seed & 0xFFFFFFFFu);
                bp.seed_hi          = uint32_t(seed >> 32u);
                bp.eos_token_id     = kTokEos;
                bp.ignore_eos       = 1u;
                bp.tree_enabled     = 1u;
                bp.vocab_cb         = 512u;
                bp.min_draft_k      = 2u;
                bp.softcap          = 30.0f;
                bp.temperature      = 1.0f;
                bp.step_tau         = 0.0f;
                bp.cum_cut          = 0.0f;
                bp.tau_branch_top1  = 0.85f;
                bp.tau_alt          = 0.10f;
                bp.tau_alt3         = 0.12f;
                bp.tau_branch_path  = 0.05f;
                bp.tau_branch_path3 = 0.05f;
                bp.tau_ext_step     = 0.25f;
                bp.tau_ext_path     = 0.05f;
                bp.max_branch_s     = 1u;
                bp.max_branch_depth = 1u;

                const BufferView dviews[12] = {
                    b_dcids.view(), b_dbase.view(), b_dhp.view(), b_pcb.view(), b_scb.view(),
                    b_anc.view(),
                    b_oids.view().slice(k * kMaxK * sizeof(int32_t), kMaxK * sizeof(int32_t)),
                    b_oprobs.view().slice(k * kMaxK * sizeof(float), kMaxK * sizeof(float)),
                    b_ok.view().slice(k * sizeof(uint32_t), sizeof(uint32_t)),
                    b_trees.view().slice(k * sizeof(DFlashTreeOutput), sizeof(DFlashTreeOutput)),
                    b_ncids.view().slice(k * 256ULL * sizeof(int32_t), 256ULL * sizeof(int32_t)),
                    b_ncprobs.view().slice(k * 256ULL * sizeof(float), 256ULL * sizeof(float))
                };
                stream->dispatch_threadgroups(pl_tree_build, 1u, 1u, 1u, 256u, 1u, 1u,
                                              dviews, 12u, &bp, sizeof(bp));
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* trees = static_cast<const DFlashTreeOutput*>(b_trees.host_ptr);
            CHECK(stream->begin_frame().ok());
            for (uint32_t k = 0; k < kBatch; ++k) {
                const uint64_t seed = 0x517CC1B727220A95ULL + uint64_t(cb) * kBatch + k;
                const DFlashTreeOutput& tr = trees[k];
                if (cb == 0u && k < 4u) {
                    CHECK(tr.is_tree == 1u);
                    CHECK(tr.child_count[0] == 3u);
                    CHECK(tr.R == kR);
                }
                TreeVerifyMeta meta{};
                std::memcpy(meta.token_ids, tr.token_ids, sizeof(meta.token_ids));
                std::memcpy(meta.depth, tr.depth, sizeof(meta.depth));
                std::memcpy(meta.node_probs, tr.node_probs, sizeof(meta.node_probs));
                std::memcpy(meta.child_count, tr.child_count, sizeof(meta.child_count));
                std::memcpy(meta.children, tr.children, sizeof(meta.children));

                SamplerDispatch sd{};
                sd.logits            = b_logits.view().slice(0u, uint64_t(tr.R) * kV * sizeof(float));
                sd.out_feedback_slot = b_dummy_slot.view();
                sd.num_rows          = tr.R;
                sd.pos0              = 100u;
                sd.temperature       = 1.0f;
                sd.softcap           = 30.0f;
                sd.philox_seed       = seed;
                sd.ignore_eos        = true;
                sd.is_verify_step    = true;

                sampler.encode_verify_tree(
                    *stream, sd, 0xFFFFFFFFu, meta,
                    b_ncids.view().slice(k * 256ULL * sizeof(int32_t), 256ULL * sizeof(int32_t)),
                    b_ncprobs.view().slice(k * 256ULL * sizeof(float), 256ULL * sizeof(float)),
                    16u,
                    b_outs.view().slice(k * sizeof(TreeVerifyOutput), sizeof(TreeVerifyOutput)));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* outs = static_cast<const TreeVerifyOutput*>(b_outs.host_ptr);
            for (uint32_t k = 0; k < kBatch; ++k) {
                const TreeVerifyOutput& o = outs[k];
                CHECK(o.num_emitted >= 1u);
                int hit0 = -1;
                for (int t = 0; t < 5; ++t) {
                    if (o.emitted_tokens[0] == root_toks[t]) { hit0 = t; break; }
                }
                CHECK(hit0 >= 0);
                root_counts[hit0]++;

                if (o.num_accepted >= 1u) {
                    int hit1 = -1;
                    for (int t = 0; t < 3; ++t) {
                        if (o.emitted_tokens[1] == child_toks[t]) { hit1 = t; break; }
                    }
                    CHECK(hit1 >= 0);
                    if (o.win_lanes[1] == 1u) {
                        child_trunk_counts[hit1]++;
                        child_trunk_tot++;
                    } else {
                        child_branch_counts[hit1]++;
                        child_branch_tot++;
                    }
                }
            }
        }

        double chi2_root = 0.0;
        double max_root_diff = 0.0;
        for (int t = 0; t < 5; ++t) {
            const double emp = double(root_counts[t]) / double(kTrials);
            const double exp_c = p_root[t] * double(kTrials);
            max_root_diff = std::max(max_root_diff, std::abs(emp - p_root[t]));
            chi2_root += (double(root_counts[t]) - exp_c) * (double(root_counts[t]) - exp_c) / exp_c;
        }
        double chi2_trunk = 0.0, chi2_branch = 0.0;
        for (int t = 0; t < 3; ++t) {
            const double e_tr = p_child[t] * double(child_trunk_tot);
            const double e_br = p_child[t] * double(child_branch_tot);
            chi2_trunk  += (double(child_trunk_counts[t]) - e_tr) * (double(child_trunk_counts[t]) - e_tr) / e_tr;
            chi2_branch += (double(child_branch_counts[t]) - e_br) * (double(child_branch_counts[t]) - e_br) / e_br;
        }
        std::printf("  [P10.1a] Analytic bias=%.2e | N=%u GPU MC root chi2=%.2f max_diff=%.4f | trunk(%llu) chi2=%.2f | alt_branch(%llu) chi2=%.2f\n",
                    max_analytic_bias, kTrials, chi2_root, max_root_diff,
                    static_cast<unsigned long long>(child_trunk_tot), chi2_trunk,
                    static_cast<unsigned long long>(child_branch_tot), chi2_branch);
        CHECK(max_root_diff < 0.025);
        CHECK(chi2_root < 24.0);
        CHECK(child_trunk_tot > 1500u && chi2_trunk < 20.0);
        CHECK(child_branch_tot > 1000u && chi2_branch < 20.0);

        // --------------------------------------------------------------------
        // [P10.1b] top_k=3 + min_p=0.12f Filtered Mode B Tree + T=0 Greedy + EOS
        // --------------------------------------------------------------------
        // Filters out token 103 (0.10 < min_p*0.42 & rank > 3) and token 105 (rank > 3);
        // surviving normalized target distribution on {101, 102, 104}: {0.25/0.80, 0.42/0.80, 0.13/0.80}.
        uint64_t flt_counts[5]{};
        constexpr uint32_t kFltCommits = 32u; // 2048 GPU trials
        for (uint32_t cb = 0; cb < kFltCommits; ++cb) {
            const auto* trees = static_cast<const DFlashTreeOutput*>(b_trees.host_ptr);
            CHECK(stream->begin_frame().ok());
            for (uint32_t k = 0; k < kBatch; ++k) {
                const uint64_t seed = 0xCAFEBABE12340000ULL + uint64_t(cb) * kBatch + k;
                const DFlashTreeOutput& tr = trees[k % kBatch];
                TreeVerifyMeta meta{};
                std::memcpy(meta.token_ids, tr.token_ids, sizeof(meta.token_ids));
                std::memcpy(meta.depth, tr.depth, sizeof(meta.depth));
                std::memcpy(meta.node_probs, tr.node_probs, sizeof(meta.node_probs));
                std::memcpy(meta.child_count, tr.child_count, sizeof(meta.child_count));
                std::memcpy(meta.children, tr.children, sizeof(meta.children));

                SamplerDispatch sd{};
                sd.logits            = b_logits.view().slice(0u, uint64_t(tr.R) * kV * sizeof(float));
                sd.out_feedback_slot = b_dummy_slot.view();
                sd.num_rows          = tr.R;
                sd.pos0              = 200u;
                sd.temperature       = 1.0f;
                sd.top_k             = 3;
                sd.min_p             = 0.12f / 0.42f; // min_p * max_p (=0.42) = 0.12 -> keeps {101,102,104}
                sd.softcap           = 30.0f;
                sd.philox_seed       = seed;
                sd.ignore_eos        = true;
                sd.is_verify_step    = true;

                sampler.encode_verify_tree(
                    *stream, sd, 0xFFFFFFFFu, meta,
                    b_ncids.view().slice((k % kBatch) * 256ULL * sizeof(int32_t), 256ULL * sizeof(int32_t)),
                    b_ncprobs.view().slice((k % kBatch) * 256ULL * sizeof(float), 256ULL * sizeof(float)),
                    16u,
                    b_outs.view().slice(k * sizeof(TreeVerifyOutput), sizeof(TreeVerifyOutput)));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* outs = static_cast<const TreeVerifyOutput*>(b_outs.host_ptr);
            for (uint32_t k = 0; k < kBatch; ++k) {
                int hit = -1;
                for (int t = 0; t < 5; ++t) if (outs[k].emitted_tokens[0] == root_toks[t]) hit = t;
                CHECK(hit >= 0);
                flt_counts[hit]++;
            }
        }
        CHECK(flt_counts[2] == 0u && flt_counts[4] == 0u);
        const double flt_tot = double(kFltCommits * kBatch);
        const double norm_surv = 0.25 + 0.42 + 0.13;
        CHECK(std::abs(double(flt_counts[0]) / flt_tot - 0.25 / norm_surv) < 0.04);
        CHECK(std::abs(double(flt_counts[1]) / flt_tot - 0.42 / norm_surv) < 0.04);
        CHECK(std::abs(double(flt_counts[3]) / flt_tot - 0.13 / norm_surv) < 0.04);

        // T=0 greedy multi-branch alt-branch walk: win_lanes = {0, 6, 7, 8} + EOS check
        TreeVerifyMeta gmeta{};
        gmeta.depth[0] = 0u; gmeta.child_count[0] = 2u; gmeta.children[0 * 16 + 0] = 1; gmeta.children[0 * 16 + 1] = 6;
        gmeta.token_ids[1] = 111; gmeta.depth[1] = 1u; gmeta.child_count[1] = 1u; gmeta.children[1 * 16 + 0] = 2;
        gmeta.token_ids[6] = 666; gmeta.depth[6] = 1u; gmeta.child_count[6] = 1u; gmeta.children[6 * 16 + 0] = 7;
        gmeta.token_ids[7] = 777; gmeta.depth[7] = 2u; gmeta.child_count[7] = 1u; gmeta.children[7 * 16 + 0] = 8;
        gmeta.token_ids[8] = 888; gmeta.depth[8] = 3u; gmeta.child_count[8] = 0u;

        MetalBuffer b_glg, b_gout0, b_gout1;
        CHECK(dev->alloc_shared(9ULL * kV * sizeof(float), 128ULL, &b_glg).ok());
        CHECK(dev->alloc_shared(sizeof(TreeVerifyOutput), 128ULL, &b_gout0).ok());
        CHECK(dev->alloc_shared(sizeof(TreeVerifyOutput), 128ULL, &b_gout1).ok());
        auto* glg = static_cast<float*>(b_glg.host_ptr);
        std::fill(glg, glg + 9ULL * kV, -1e4f);
        glg[0ULL * kV + 666u]    = 10.0f; // root picks alt branch lane 6!
        glg[6ULL * kV + 777u]    = 10.0f; // lane 6 accepts lane 7!
        glg[7ULL * kV + 888u]    = 10.0f; // lane 7 accepts lane 8!
        glg[8ULL * kV + kTokEos] = 10.0f; // lane 8 emits EOS bonus!

        SamplerDispatch gsd{};
        gsd.logits            = b_glg.view();
        gsd.out_feedback_slot = b_dummy_slot.view();
        gsd.num_rows          = 9u;
        gsd.pos0              = 50u;
        gsd.temperature       = 0.0f;
        gsd.softcap           = 30.0f;
        gsd.ignore_eos        = false;
        gsd.is_verify_step    = true;

        CHECK(stream->begin_frame().ok());
        sampler.encode_verify_tree(*stream, gsd, 0x0u, gmeta, BufferView{}, BufferView{}, 0u, b_gout0.view());
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        sampler.encode_verify_tree(*stream, gsd, 0x1FFu, gmeta, BufferView{}, BufferView{}, 0u, b_gout1.view());
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const auto* go0 = static_cast<const TreeVerifyOutput*>(b_gout0.host_ptr);
        const auto* go1 = static_cast<const TreeVerifyOutput*>(b_gout1.host_ptr);
        CHECK(go0->num_emitted == 4u && go0->num_accepted == 3u && go0->win_len == 4u && go0->eos_hit == 1u);
        CHECK(go0->win_lanes[0] == 0u && go0->win_lanes[1] == 6u && go0->win_lanes[2] == 7u && go0->win_lanes[3] == 8u);
        CHECK(go0->emitted_tokens[0] == 666 && go0->emitted_tokens[1] == 777 &&
              go0->emitted_tokens[2] == 888 && go0->emitted_tokens[3] == static_cast<int32_t>(kTokEos));
        CHECK(go1->eos_hit == 0u && go1->num_emitted == 4u);

        // Regression test [Bug 3]: (a) end-to-end encode_verify_tree per-node EOS logit masking,
        // and (b) direct dynamo_samp_verify_tree_mode_b post-check indexing tg_win_lanes[i] (not i+1) at i=0 < acc.
        std::fill(glg, glg + 9ULL * kV, -1e4f);
        glg[0ULL * kV + kTokEos] = 10.0f;
        glg[0ULL * kV + 666u]    = 5.0f;  // selected when bit 0 ignores EOS
        glg[6ULL * kV + 777u]    = 10.0f;
        glg[7ULL * kV + 888u]    = 10.0f;
        glg[8ULL * kV + kTokEos] = 10.0f;
        CHECK(stream->begin_frame().ok());
        // Node 0 ignores EOS (bit 0 set -> picks 666), node 8 allows EOS (bit 8 clear -> stops at lane 8)
        sampler.encode_verify_tree(*stream, gsd, 0x1u, gmeta, BufferView{}, BufferView{}, 0u, b_gout0.view());
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        // Node 0 allows EOS (bit 0 clear -> emits kTokEos and stops at len=1)
        sampler.encode_verify_tree(*stream, gsd, 0x0u, gmeta, BufferView{}, BufferView{}, 0u, b_gout1.view());
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        CHECK(go0->num_emitted == 4u && go0->num_accepted == 3u && go0->eos_hit == 1u);
        CHECK(go0->emitted_tokens[0] == 666 && go0->emitted_tokens[3] == static_cast<int32_t>(kTokEos));
        CHECK(go1->num_emitted == 1u && go1->num_accepted == 0u && go1->eos_hit == 1u);
        CHECK(go1->emitted_tokens[0] == static_cast<int32_t>(kTokEos));

        MetalPipeline pl_verify_tree;
        CHECK(dev->get_pipeline("dynamo_samp_verify_tree_mode_b", &pl_verify_tree).ok());
        MetalBuffer b_tv_meta, b_tv_sids, b_tv_zero;
        CHECK(dev->alloc_shared(sizeof(TreeVerifyMeta), 128ULL, &b_tv_meta).ok());
        CHECK(dev->alloc_shared(16ULL * sizeof(int32_t), 128ULL, &b_tv_sids).ok());
        CHECK(dev->alloc_shared(64ULL, 128ULL, &b_tv_zero).ok());
        std::memset(b_tv_zero.host_ptr, 0, b_tv_zero.size);
        gmeta.token_ids[6] = static_cast<int32_t>(kTokEos);
        std::memcpy(b_tv_meta.host_ptr, &gmeta, sizeof(TreeVerifyMeta));
        auto* sids = static_cast<int32_t*>(b_tv_sids.host_ptr);
        std::fill(sids, sids + 16u, 0);
        sids[0] = static_cast<int32_t>(kTokEos); // node 0 emits kTokEos -> accepted into lane 6 (i=0 < acc)
        sids[6] = 777;
        sids[7] = 888;
        sids[8] = 999;

        struct SamplerTreeVerifyParamsHost {
            uint32_t num_rows;
            uint32_t vocab_size;
            uint32_t pos0;
            float    inv_temp;
            uint32_t is_sampled;
            uint32_t seed_lo;
            uint32_t seed_hi;
            uint32_t ignore_eos_mask;
            int32_t  eos_token_id;
            uint32_t cand_stride;
            uint32_t pad0;
            uint32_t pad1;
        };
        SamplerTreeVerifyParamsHost tvp{};
        tvp.num_rows     = 9u;
        tvp.vocab_size   = kV;
        tvp.pos0         = 50u;
        tvp.inv_temp     = 1.0f;
        tvp.is_sampled   = 0u;
        tvp.eos_token_id = static_cast<int32_t>(kTokEos);

        const BufferView tvbuf0[8] = {
            b_glg.view(), b_tv_zero.view(), b_tv_zero.view(), b_tv_sids.view(),
            b_tv_meta.view(), b_tv_zero.view(), b_tv_zero.view(), b_gout0.view()
        };
        const BufferView tvbuf1[8] = {
            b_glg.view(), b_tv_zero.view(), b_tv_zero.view(), b_tv_sids.view(),
            b_tv_meta.view(), b_tv_zero.view(), b_tv_zero.view(), b_gout1.view()
        };
        CHECK(stream->begin_frame().ok());
        // Node 0 ignores EOS (bit 0), child 6 does not (bit 6 clear): i=0 checks tg_win_lanes[0]=0 -> ignores EOS!
        tvp.ignore_eos_mask = 0x1u;
        stream->dispatch_threadgroups(pl_verify_tree, 1u, 1u, 1u, 256u, 1u, 1u, tvbuf0, 8u, &tvp, sizeof(tvp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        // Node 0 does not ignore EOS (bit 0 clear), child 6 does (bit 6 set): i=0 checks tg_win_lanes[0]=0 -> stops!
        tvp.ignore_eos_mask = (1u << 6u);
        stream->dispatch_threadgroups(pl_verify_tree, 1u, 1u, 1u, 256u, 1u, 1u, tvbuf1, 8u, &tvp, sizeof(tvp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        CHECK(go0->num_emitted == 4u && go0->num_accepted == 3u && go0->eos_hit == 0u);
        CHECK(go0->win_lanes[0] == 0u && go0->win_lanes[1] == 6u && go0->win_lanes[2] == 7u && go0->win_lanes[3] == 8u);
        CHECK(go0->emitted_tokens[0] == static_cast<int32_t>(kTokEos) && go0->emitted_tokens[3] == 999);
        CHECK(go1->num_emitted == 1u && go1->num_accepted == 0u && go1->eos_hit == 1u);
        CHECK(go1->emitted_tokens[0] == static_cast<int32_t>(kTokEos));
        std::printf("  [P10.1b] top_k/min_p filter + T=0 greedy branch walk {0,6,7,8} & per-node EOS mask exact!\n");

        // --------------------------------------------------------------------
        // [P10.1c] Regression [Bug 1]: High-confidence gate (is_tree == 0) at T=1.0
        // dflash_tree_build -> tree_cand_ids/probs -> Mode B encode_verify_tree zero-bias
        // --------------------------------------------------------------------
        const double q_lin[4] = {0.88, 0.06, 0.04, 0.02};
        const double p_lin[4] = {0.25, 0.35, 0.25, 0.15};
        for (uint32_t s = 0; s < kMaxK; ++s) {
            for (uint32_t j = 0; j < 16u; ++j) {
                dcids[s * 16u + j] = -1;
                dbase[s * 16u + j] = -1e4f;
            }
        }
        for (int j = 0; j < 4; ++j) {
            dcids[j] = root_toks[j];
            dbase[j] = prob_to_pre_softcap_logit(q_lin[j]);
        }
        dcids[16u + 0u] = 201; dbase[16u + 0u] = prob_to_pre_softcap_logit(0.92);
        dcids[16u + 1u] = 202; dbase[16u + 1u] = prob_to_pre_softcap_logit(0.08);

        std::fill(lg, lg + 3ULL * kV, -1e4f);
        for (int t = 0; t < 4; ++t) {
            lg[root_toks[t]] = prob_to_pre_softcap_logit(p_lin[t]);
        }
        for (uint32_t r = 1u; r < 3u; ++r) {
            lg[size_t(r) * kV + 201u] = prob_to_pre_softcap_logit(0.92);
            lg[size_t(r) * kV + 202u] = prob_to_pre_softcap_logit(0.08);
        }

        uint64_t lin_counts[4]{};
        constexpr uint32_t kLinCommits = 64u;
        constexpr uint32_t kLinTrials  = kLinCommits * kBatch;
        for (uint32_t cb = 0; cb < kLinCommits; ++cb) {
            CHECK(stream->begin_frame().ok());
            for (uint32_t k = 0; k < kBatch; ++k) {
                const uint64_t seed = 0x517CC1B727220A95ULL + uint64_t(cb) * kBatch + k;
                DFlashTreeBuildParamsHost bp{};
                bp.K_draft          = 2u;
                bp.max_tree_rows    = 6u;
                bp.top_k            = 16u;
                bp.rank             = kRank;
                bp.anchor_pos       = 100u;
                bp.seed_lo          = uint32_t(seed & 0xFFFFFFFFu);
                bp.seed_hi          = uint32_t(seed >> 32u);
                bp.eos_token_id     = kTokEos;
                bp.ignore_eos       = 1u;
                bp.tree_enabled     = 1u;
                bp.vocab_cb         = 512u;
                bp.min_draft_k      = 2u;
                bp.softcap          = 30.0f;
                bp.temperature      = 1.0f;
                bp.tau_branch_top1  = 0.85f;
                bp.tau_alt          = 0.10f;
                bp.tau_alt3         = 0.12f;
                bp.tau_branch_path  = 0.05f;
                bp.tau_branch_path3 = 0.05f;
                bp.tau_ext_step     = 0.25f;
                bp.tau_ext_path     = 0.05f;
                bp.max_branch_s     = 1u;
                bp.max_branch_depth = 1u;

                const BufferView dviews[12] = {
                    b_dcids.view(), b_dbase.view(), b_dhp.view(), b_pcb.view(), b_scb.view(),
                    b_anc.view(),
                    b_oids.view().slice(k * kMaxK * sizeof(int32_t), kMaxK * sizeof(int32_t)),
                    b_oprobs.view().slice(k * kMaxK * sizeof(float), kMaxK * sizeof(float)),
                    b_ok.view().slice(k * sizeof(uint32_t), sizeof(uint32_t)),
                    b_trees.view().slice(k * sizeof(DFlashTreeOutput), sizeof(DFlashTreeOutput)),
                    b_ncids.view().slice(k * 256ULL * sizeof(int32_t), 256ULL * sizeof(int32_t)),
                    b_ncprobs.view().slice(k * 256ULL * sizeof(float), 256ULL * sizeof(float))
                };
                stream->dispatch_threadgroups(pl_tree_build, 1u, 1u, 1u, 256u, 1u, 1u,
                                              dviews, 12u, &bp, sizeof(bp));
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* trees = static_cast<const DFlashTreeOutput*>(b_trees.host_ptr);
            CHECK(stream->begin_frame().ok());
            for (uint32_t k = 0; k < kBatch; ++k) {
                const uint64_t seed = 0x517CC1B727220A95ULL + uint64_t(cb) * kBatch + k;
                const DFlashTreeOutput& tr = trees[k];
                CHECK(tr.is_tree == 0u && tr.R == 3u);

                TreeVerifyMeta meta{};
                std::memcpy(meta.token_ids, tr.token_ids, sizeof(meta.token_ids));
                std::memcpy(meta.depth, tr.depth, sizeof(meta.depth));
                std::memcpy(meta.node_probs, tr.node_probs, sizeof(meta.node_probs));
                std::memcpy(meta.child_count, tr.child_count, sizeof(meta.child_count));
                std::memcpy(meta.children, tr.children, sizeof(meta.children));

                SamplerDispatch sd{};
                sd.logits            = b_logits.view().slice(0u, uint64_t(tr.R) * kV * sizeof(float));
                sd.out_feedback_slot = b_dummy_slot.view();
                sd.num_rows          = tr.R;
                sd.pos0              = 100u;
                sd.temperature       = 1.0f;
                sd.softcap           = 30.0f;
                sd.philox_seed       = seed;
                sd.ignore_eos        = true;
                sd.is_verify_step    = true;

                sampler.encode_verify_tree(
                    *stream, sd, 0xFFFFFFFFu, meta,
                    b_ncids.view().slice(k * 256ULL * sizeof(int32_t), 256ULL * sizeof(int32_t)),
                    b_ncprobs.view().slice(k * 256ULL * sizeof(float), 256ULL * sizeof(float)),
                    16u,
                    b_outs.view().slice(k * sizeof(TreeVerifyOutput), sizeof(TreeVerifyOutput)));
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* outs = static_cast<const TreeVerifyOutput*>(b_outs.host_ptr);
            for (uint32_t k = 0; k < kBatch; ++k) {
                int hit = -1;
                for (int t = 0; t < 4; ++t) if (outs[k].emitted_tokens[0] == root_toks[t]) hit = t;
                CHECK(hit >= 0);
                lin_counts[hit]++;
            }
        }
        double chi2_lin = 0.0, max_lin_diff = 0.0;
        for (int t = 0; t < 4; ++t) {
            const double emp = double(lin_counts[t]) / double(kLinTrials);
            const double exp_c = p_lin[t] * double(kLinTrials);
            max_lin_diff = std::max(max_lin_diff, std::abs(emp - p_lin[t]));
            chi2_lin += (double(lin_counts[t]) - exp_c) * (double(lin_counts[t]) - exp_c) / exp_c;
        }
        std::printf("  [P10.1c] Hi-conf linear-gate (is_tree=0) T=1.0 N=%u GPU MC chi2=%.2f max_diff=%.4f\n",
                    kLinTrials, chi2_lin, max_lin_diff);
        CHECK(max_lin_diff < 0.03);
        CHECK(chi2_lin < 20.0);
    }

    // ------------------------------------------------------------------------
    // [P10.2] dflash_tree_build Confidence Gate + CandidateSelector Extensions +
    //         dflash_compact_taps In-Place Compaction Exactness
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kKD = 6u, kH = 2304u, kMaxR = 12u, kVcb = 64u;
        MetalBuffer b_ci, b_cb, b_hp, b_pcb, b_scb, b_anc, b_oi, b_op, b_ok, b_tr, b_nc, b_np;
        CHECK(dev->alloc_shared(uint64_t(kKD) * 16u * sizeof(int32_t), 128ULL, &b_ci).ok());
        CHECK(dev->alloc_shared(uint64_t(kKD) * 16u * sizeof(float), 128ULL, &b_cb).ok());
        CHECK(dev->alloc_shared(uint64_t(kKD) * kRank * sizeof(float), 128ULL, &b_hp).ok());
        CHECK(dev->alloc_shared(kVcb * kRank * 2ULL, 128ULL, &b_pcb).ok());
        CHECK(dev->alloc_shared(kVcb * kRank * 2ULL, 128ULL, &b_scb).ok());
        CHECK(dev->alloc_shared(64ULL, 128ULL, &b_anc).ok());
        CHECK(dev->alloc_shared(256ULL, 128ULL, &b_oi).ok());
        CHECK(dev->alloc_shared(256ULL, 128ULL, &b_op).ok());
        CHECK(dev->alloc_shared(64ULL, 128ULL, &b_ok).ok());
        CHECK(dev->alloc_shared(sizeof(DFlashTreeOutput), 128ULL, &b_tr).ok());
        CHECK(dev->alloc_shared(256ULL * sizeof(int32_t), 128ULL, &b_nc).ok());
        CHECK(dev->alloc_shared(256ULL * sizeof(float), 128ULL, &b_np).ok());

        static_cast<int32_t*>(b_anc.host_ptr)[0] = 10;
        std::memset(b_hp.host_ptr, 0, b_hp.size);
        std::memset(b_pcb.host_ptr, 0, b_pcb.size);
        std::memset(b_scb.host_ptr, 0, b_scb.size);
        auto* ci = static_cast<int32_t*>(b_ci.host_ptr);
        auto* cb = static_cast<float*>(b_cb.host_ptr);

        DFlashTreeBuildParamsHost bp{};
        bp.K_draft          = kKD;
        bp.max_tree_rows    = kMaxR;
        bp.top_k            = 16u;
        bp.rank             = kRank;
        bp.anchor_pos       = 10u;
        bp.eos_token_id     = kTokEos;
        bp.ignore_eos       = 1u;
        bp.tree_enabled     = 1u;
        bp.vocab_cb         = kVcb;
        bp.min_draft_k      = kKD;
        bp.softcap          = 30.0f;
        bp.temperature      = 0.0f;
        bp.tau_branch_top1  = 0.85f;
        bp.tau_alt          = 0.10f;
        bp.tau_alt3         = 0.12f;
        bp.tau_branch_path  = 0.08f;
        bp.tau_branch_path3 = 0.08f;
        bp.tau_ext_step     = 0.35f;
        bp.tau_ext_path     = 0.06f;
        bp.max_branch_s     = 3u;
        bp.max_branch_depth = 3u;

        const BufferView dv[12] = {
            b_ci.view(), b_cb.view(), b_hp.view(), b_pcb.view(), b_scb.view(), b_anc.view(),
            b_oi.view(), b_op.view(), b_ok.view(), b_tr.view(), b_nc.view(), b_np.view()
        };

        // Case 1: High confidence (p_top1 > 0.90) -> must emit pure linear chain (is_tree == 0)
        for (uint32_t s = 0; s < kKD; ++s) {
            for (uint32_t j = 0; j < 16u; ++j) {
                ci[s * 16u + j] = static_cast<int32_t>(11u + s * 2u + (j > 0u ? 1u : 0u));
                cb[s * 16u + j] = (j == 0u) ? 5.0f : ((j == 1u) ? 2.0f : -1e4f);
            }
        }
        uint64_t ev = 0;
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_tree_build, 1u, 1u, 1u, 256u, 1u, 1u, dv, 12u, &bp, sizeof(bp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        const auto* tro = static_cast<const DFlashTreeOutput*>(b_tr.host_ptr);
        CHECK(tro->is_tree == 0u);
        CHECK(tro->R == kKD + 1u);
        for (uint32_t r = 1u; r < tro->R; ++r) {
            CHECK(tro->parent[r] == static_cast<int32_t>(r - 1u));
            CHECK(tro->child_count[r] <= 1u);
        }

        // Case 2: Ambiguous s=0 (p1=0.45, p2=0.30, p3=0.15) + pairwise CandidateSelector bonus on branch token 22 -> tok 35!
        for (uint32_t s = 0; s < kKD; ++s) {
            for (uint32_t j = 0; j < 16u; ++j) {
                ci[s * 16u + j] = -1;
                cb[s * 16u + j] = -1e4f;
            }
        }
        ci[0] = 21; cb[0] = std::log(0.45f);
        ci[1] = 22; cb[1] = std::log(0.30f);
        ci[2] = 23; cb[2] = std::log(0.15f);
        ci[3] = 24; cb[3] = std::log(0.10f);
        // At s=1: base scores favor tok 31 strongly unless pred=22 activates tok 35!
        ci[16 + 0] = 31; cb[16 + 0] = 1.0f;
        ci[16 + 1] = 35; cb[16 + 1] = 0.0f;
        for (uint32_t s = 2u; s < kKD; ++s) {
            ci[s * 16u + 0] = static_cast<int32_t>(40u + s);
            cb[s * 16u + 0] = 4.0f;
        }
        auto* hp  = static_cast<float*>(b_hp.host_ptr);
        auto* pcb = static_cast<uint16_t*>(b_pcb.host_ptr);
        auto* scb = static_cast<uint16_t*>(b_scb.host_ptr);
        for (uint32_t k = 0; k < 16u; ++k) {
            hp[1u * kRank + k]     = 1.0f;
            pcb[22u * kRank + k]   = f32_to_bf16_u16(1.0f);
            scb[35u * kRank + k]   = f32_to_bf16_u16(0.5f); // dt = 16 * 0.5 = +8.0 overrides base=1.0!
        }

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_tree_build, 1u, 1u, 1u, 256u, 1u, 1u, dv, 12u, &bp, sizeof(bp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        CHECK(tro->is_tree == 1u);
        CHECK(tro->R <= kMaxR && tro->R >= 8u);
        CHECK(tro->child_count[0] == 3u);
        int32_t alt22_lane = -1;
        for (uint32_t j = 0; j < tro->child_count[0]; ++j) {
            const int32_t c = tro->children[j];
            CHECK(c > 0 && static_cast<uint32_t>(c) < tro->R);
            if (tro->token_ids[c] == 22) alt22_lane = c;
        }
        CHECK(alt22_lane > 1);
        CHECK(tro->child_count[alt22_lane] >= 1u);
        const int32_t ext35_lane = tro->children[alt22_lane * 16 + 0];
        CHECK(ext35_lane > alt22_lane && tro->token_ids[ext35_lane] == 35);
        for (uint32_t r = 1u; r < tro->R; ++r) {
            CHECK(tro->parent[r] >= 0 && static_cast<uint32_t>(tro->parent[r]) < r);
            const uint32_t pu = static_cast<uint32_t>(tro->parent[r]);
            CHECK(tro->ancestor_mask[r] == (tro->ancestor_mask[pu] | (1u << r)));
        }

        // Case 3: dflash_compact_taps in-place compaction along win_lanes={0, 6, 7, 8}
        MetalBuffer taps[4];
        for (uint32_t t = 0; t < 4u; ++t) {
            CHECK(dev->alloc_shared(uint64_t(kMaxR) * kH * 2ULL, 128ULL, &taps[t]).ok());
            auto* tp = static_cast<uint16_t*>(taps[t].host_ptr);
            for (uint32_t r = 0; r < kMaxR; ++r) {
                for (uint32_t col = 0; col < kH; ++col) {
                    tp[r * kH + col] = static_cast<uint16_t>((r * 977u + t * 131u + col) & 0xFFFFu);
                }
            }
        }
        DFlashCompactTapsParamsHost cp{};
        cp.H = kH;
        cp.win_len = 4u;
        cp.win_lanes[0] = 0u; cp.win_lanes[1] = 6u; cp.win_lanes[2] = 7u; cp.win_lanes[3] = 8u;
        const BufferView tv[4] = {taps[0].view(), taps[1].view(), taps[2].view(), taps[3].view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_compact_taps, 4u, 1u, 1u, 256u, 1u, 1u, tv, 4u, &cp, sizeof(cp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        for (uint32_t t = 0; t < 4u; ++t) {
            const auto* tp = static_cast<const uint16_t*>(taps[t].host_ptr);
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t src_r = cp.win_lanes[i];
                for (uint32_t col = 0; col < kH; ++col) {
                    const uint16_t want = static_cast<uint16_t>((src_r * 977u + t * 131u + col) & 0xFFFFu);
                    CHECK(tp[i * kH + col] == want);
                }
            }
        }
        std::printf("  [P10.2] dflash_tree_build (hi-conf chain R=%u, multi-branch R=%u ext=%d) + dflash_compact_taps bit-exact!\n",
                    kKD + 1u, tro->R, tro->token_ids[ext35_lane]);
    }
    return 0;
}

// ============================================================================
// [V050] R <= 32 Fast Batch dspark_ops, B=16 K=1 Batched DFlash2, Zero-Bias
//        Batched Mode B (B=4 Heterogeneous MC chi2 + B=16 R=32 EOS/Repeat),
//        and 32K-Shortlist INT4_G128 vs FP8 Head A/B Benchmark
// ============================================================================
static int test_v050_r32_and_batched_mode_b(const std::string& metallib) {
    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t bits = 0u;
        std::memcpy(&bits, &x, sizeof(bits));
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = uint32_t(b) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto ceil_u = [](uint32_t a, uint32_t b) -> uint32_t { return (a + b - 1u) / b; };

    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 8u, &stream).ok());

    uint64_t ev = 0;

    // ------------------------------------------------------------------------
    // [V050.1a] R=32 dspark_ops Batch Kernels vs Bit-Exact Solo GPU Reference
    // ------------------------------------------------------------------------
    {
        struct DsbMsgPreP    { uint32_t B, D; float src_eps; uint32_t pad; };
        struct DsbVisitPrepP { uint32_t B, D, N_blocks, Q; float src_eps; uint32_t pad[3]; };
        struct DsbLoopP      { uint32_t B, D, S, Sd, G, q_down, q_gain, q_forget; float eps, src_eps; uint32_t pad[2]; };
        struct DsbRouteP     { uint32_t B, D, E, K_top, gy13, gy2; float route_scale; uint32_t pad; };
        struct DsbBatchVisitP {
            uint32_t pos[64];
            uint32_t B, D, N_blocks, Rr, flags, Q, next_nb;
            float    cscale, eps, src_eps;
            uint32_t spec_stream_bits[8];
            uint32_t spec_local_bits[8];
        };

        MetalPipeline pl_msg_pre, pl_vprep, pl_ldown, pl_lgfy, pl_lnorm, pl_lgfyn;
        MetalPipeline pl_rlogits, pl_topk, pl_mix_rp, pl_conv_nx;
        CHECK(dev->get_pipeline("dspark_batch_loop_msg_pre", &pl_msg_pre).ok());
        CHECK(dev->get_pipeline("dspark_batch_visit_prep_pair", &pl_vprep).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_down", &pl_ldown).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y", &pl_lgfy).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_norm", &pl_lnorm).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_norm", &pl_lgfyn).ok());
        CHECK(dev->get_pipeline("dspark_batch_route_logits_nc", &pl_rlogits).ok());
        CHECK(dev->get_pipeline("dspark_batch_topk_only", &pl_topk).ok());
        CHECK(dev->get_pipeline("dspark_batch_mix_route_part", &pl_mix_rp).ok());
        CHECK(dev->get_pipeline("dspark_batch_conv_next_mix_fused", &pl_conv_nx).ok());

        constexpr uint32_t R = 32u, D = 2304u, G = 64u, S = 3u, E = 128u, Ktop = 8u, Nb = 3u, Rr = 16u;
        constexpr float kEps = 1e-6f, kSrcEps = 1e-6f;

        // 1) dspark_batch_loop_msg_pre (R=32 vs solo B=1)
        {
            MetalBuffer b0, b1, lq, om_bat, om_solo, b0_1, b1_1;
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b0).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b1).ok());
            CHECK(dev->alloc_shared(48ULL * D * sizeof(float), 128ULL, &lq).ok());
            CHECK(dev->alloc_shared(48ULL * R * D * sizeof(float), 128ULL, &om_bat).ok());
            CHECK(dev->alloc_shared(48ULL * 1ULL * D * sizeof(float), 128ULL, &om_solo).ok());
            CHECK(dev->alloc_shared(D * 2ULL, 128ULL, &b0_1).ok());
            CHECK(dev->alloc_shared(D * 2ULL, 128ULL, &b1_1).ok());

            for (uint32_t i = 0; i < R * D; ++i) {
                static_cast<uint16_t*>(b0.host_ptr)[i] = f32_to_bf16_u16(0.07f * float(int((i * 11u + 3u) % 19u) - 9));
                static_cast<uint16_t*>(b1.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 13u + 7u) % 17u) - 8));
            }
            for (uint32_t i = 0; i < 48u * D; ++i) {
                static_cast<float*>(lq.host_ptr)[i] = 0.04f * float(int((i * 7u + 1u) % 13u) - 6);
            }

            DsbMsgPreP mp32{R, D, kSrcEps, 0u};
            const BufferView mb32[4] = {b0.view(), b1.view(), lq.view(), om_bat.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_msg_pre, 12u, ceil_u(R, 8u), 1u, 256u, 1u, 1u, mb32, 4u, &mp32, sizeof(mp32));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            for (uint32_t r : {0u, 7u, 15u, 16u, 23u, 31u}) {
                std::memcpy(b0_1.host_ptr, static_cast<const uint16_t*>(b0.host_ptr) + size_t(r) * D, D * 2u);
                std::memcpy(b1_1.host_ptr, static_cast<const uint16_t*>(b1.host_ptr) + size_t(r) * D, D * 2u);
                DsbMsgPreP mp1{1u, D, kSrcEps, 0u};
                const BufferView mb1[4] = {b0_1.view(), b1_1.view(), lq.view(), om_solo.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_msg_pre, 12u, 1u, 1u, 256u, 1u, 1u, mb1, 4u, &mp1, sizeof(mp1));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                const auto* bat = static_cast<const float*>(om_bat.host_ptr);
                const auto* sol = static_cast<const float*>(om_solo.host_ptr);
                for (uint32_t q = 0; q < 48u; ++q) {
                    for (uint32_t c = 0; c < D; ++c) {
                        CHECK(bat[(size_t(q) * R + r) * D + c] == sol[size_t(q) * D + c]);
                    }
                }
            }
        }

        // 2) dspark_batch_visit_prep_pair (R=32 vs solo B=1)
        {
            MetalBuffer blks, part, aq, msgs, od_bat, op_bat, blks1, part1, msgs1, od_1, op_1;
            CHECK(dev->alloc_shared(uint64_t(Nb) * R * D * 2ULL, 128ULL, &blks).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &part).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &aq).ok());
            CHECK(dev->alloc_shared(3ULL * R * D * sizeof(float), 128ULL, &msgs).ok());
            CHECK(dev->alloc_shared(3ULL * R * D * sizeof(float), 128ULL, &od_bat).ok());
            CHECK(dev->alloc_shared(3ULL * R * 2ULL * D * 2ULL, 128ULL, &op_bat).ok());
            CHECK(dev->alloc_shared(uint64_t(Nb) * D * 2ULL, 128ULL, &blks1).ok());
            CHECK(dev->alloc_shared(D * 2ULL, 128ULL, &part1).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &msgs1).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &od_1).ok());
            CHECK(dev->alloc_shared(3ULL * 2ULL * D * 2ULL, 128ULL, &op_1).ok());

            for (uint32_t i = 0; i < Nb * R * D; ++i)
                static_cast<uint16_t*>(blks.host_ptr)[i] = f32_to_bf16_u16(0.06f * float(int((i * 5u + 1u) % 17u) - 8));
            for (uint32_t i = 0; i < R * D; ++i)
                static_cast<uint16_t*>(part.host_ptr)[i] = f32_to_bf16_u16(0.08f * float(int((i * 9u + 2u) % 15u) - 7));
            for (uint32_t i = 0; i < 3u * D; ++i)
                static_cast<float*>(aq.host_ptr)[i] = 0.03f * float(int((i * 7u) % 11u) - 5);
            for (uint32_t i = 0; i < 3u * R * D; ++i)
                static_cast<float*>(msgs.host_ptr)[i] = 0.05f * float(int((i * 13u + 5u) % 19u) - 9);

            DsbVisitPrepP vp32{R, D, Nb, 3u, kSrcEps, {0u, 0u, 0u}};
            const BufferView vb32[6] = {blks.view(), part.view(), aq.view(), msgs.view(), od_bat.view(), op_bat.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_vprep, R, 1u, 1u, 256u, 1u, 1u, vb32, 6u, &vp32, sizeof(vp32));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            for (uint32_t r : {0u, 15u, 16u, 31u}) {
                for (uint32_t n = 0; n < Nb; ++n) {
                    std::memcpy(static_cast<uint16_t*>(blks1.host_ptr) + size_t(n) * D,
                                static_cast<const uint16_t*>(blks.host_ptr) + (size_t(n) * R + r) * D, D * 2u);
                }
                std::memcpy(part1.host_ptr, static_cast<const uint16_t*>(part.host_ptr) + size_t(r) * D, D * 2u);
                for (uint32_t s = 0; s < 3u; ++s) {
                    std::memcpy(static_cast<float*>(msgs1.host_ptr) + size_t(s) * D,
                                static_cast<const float*>(msgs.host_ptr) + (size_t(s) * R + r) * D, D * sizeof(float));
                }
                DsbVisitPrepP vp1{1u, D, Nb, 3u, kSrcEps, {0u, 0u, 0u}};
                const BufferView vb1[6] = {blks1.view(), part1.view(), aq.view(), msgs1.view(), od_1.view(), op_1.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_vprep, 1u, 1u, 1u, 256u, 1u, 1u, vb1, 6u, &vp1, sizeof(vp1));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                const auto* db = static_cast<const float*>(od_bat.host_ptr);
                const auto* ds = static_cast<const float*>(od_1.host_ptr);
                const auto* pb = static_cast<const uint16_t*>(op_bat.host_ptr);
                const auto* ps = static_cast<const uint16_t*>(op_1.host_ptr);
                for (uint32_t s = 0; s < 3u; ++s) {
                    for (uint32_t c = 0; c < D; ++c) {
                        CHECK(db[(size_t(s) * R + r) * D + c] == ds[size_t(s) * D + c]);
                    }
                    for (uint32_t c = 0; c < 2u * D; ++c) {
                        CHECK(pb[(size_t(s) * R + r) * (2u * D) + c] == ps[size_t(s) * (2u * D) + c]);
                    }
                }
            }
        }

        // 3) dspark_batch_loop_down (BF16 + FP8 at R=32, 24, 17 vs solo B=1) +
        //    dspark_batch_loop_gf_y + dspark_batch_loop_norm + dspark_batch_loop_gf_y_norm (R=32)
        {
            const uint32_t K = 2u * D;
            MetalBuffer b_pair, b_pair1, b_d_bf[3], b_d_fp8[3], b_d_sc[3], b_hbat, b_hsolo;
            MetalBuffer b_dest, b_msg, b_g[3], b_f[3], b_nw[3], b_yws, b_ss, b_x[3], b_xf[3], b_ctr;
            MetalBuffer b_dest1, b_msg1, b_h1, b_yws1, b_ss1, b_x1[3];
            CHECK(dev->alloc_shared(uint64_t(S) * R * K * 2ULL, 128ULL, &b_pair).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * K * 2ULL, 128ULL, &b_pair1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * R * G * 2ULL, 128ULL, &b_hbat).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * G * 2ULL, 128ULL, &b_hsolo).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * R * D * sizeof(float), 128ULL, &b_dest).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * R * D * sizeof(float), 128ULL, &b_msg).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * R * D * sizeof(float), 128ULL, &b_yws).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * R * ceil_u(D, 32u) * sizeof(float), 128ULL, &b_ss).ok());
            CHECK(dev->alloc_shared(64ULL, 128ULL, &b_ctr).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * D * sizeof(float), 128ULL, &b_dest1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * D * sizeof(float), 128ULL, &b_msg1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * G * 2ULL, 128ULL, &b_h1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * D * sizeof(float), 128ULL, &b_yws1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * ceil_u(D, 32u) * sizeof(float), 128ULL, &b_ss1).ok());
            std::memset(b_ctr.host_ptr, 0, b_ctr.size);

            for (uint32_t s = 0; s < S; ++s) {
                CHECK(dev->alloc_shared(uint64_t(G) * K * 2ULL, 128ULL, &b_d_bf[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(G) * K, 128ULL, &b_d_fp8[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(G) * sizeof(float), 128ULL, &b_d_sc[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &b_g[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &b_f[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nw[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_x[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_xf[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_x1[s]).ok());
                for (uint32_t i = 0; i < G * K; ++i) {
                    static_cast<uint16_t*>(b_d_bf[s].host_ptr)[i] = f32_to_bf16_u16(0.02f * float(int((i * 5u + s * 3u) % 13u) - 6));
                    static constexpr uint8_t kFp8[4] = {0x38u, 0x30u, 0xB8u, 0xB0u};
                    static_cast<uint8_t*>(b_d_fp8[s].host_ptr)[i] = kFp8[(i + s) & 3u];
                }
                for (uint32_t g = 0; g < G; ++g) static_cast<float*>(b_d_sc[s].host_ptr)[g] = (1.0f / 256.0f) * (0.02f + 0.005f * float(g % 5u));
                for (uint32_t i = 0; i < D * G; ++i) {
                    static_cast<uint16_t*>(b_g[s].host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 7u + s) % 11u) - 5));
                    static_cast<uint16_t*>(b_f[s].host_ptr)[i] = f32_to_bf16_u16(0.02f * float(int((i * 11u + s) % 13u) - 6));
                }
                for (uint32_t i = 0; i < D; ++i)
                    static_cast<uint16_t*>(b_nw[s].host_ptr)[i] = f32_to_bf16_u16(0.85f + 0.02f * float((i + s) % 13u));
            }
            for (uint32_t i = 0; i < S * R * K; ++i)
                static_cast<uint16_t*>(b_pair.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 3u + 1u) % 17u) - 8));
            for (uint32_t i = 0; i < S * R * D; ++i) {
                static_cast<float*>(b_dest.host_ptr)[i] = 0.06f * float(int((i * 5u + 2u) % 15u) - 7);
                static_cast<float*>(b_msg.host_ptr)[i]  = 0.04f * float(int((i * 7u + 3u) % 13u) - 6);
            }

            // Test loop_down across R = 17, 24, 32 for BOTH BF16 (q_down=0) AND FP8 (q_down=4)
            for (uint32_t qd : {0u, 4u}) {
                for (uint32_t Rt : {17u, 24u, 32u}) {
                    DsbLoopP lp{Rt, D, S, S, G, qd, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
                    const BufferView ldb[8] = {
                        b_pair.view(),
                        (qd == 0u) ? b_d_bf[0].view() : b_d_fp8[0].view(), b_d_sc[0].view(),
                        (qd == 0u) ? b_d_bf[1].view() : b_d_fp8[1].view(), b_d_sc[1].view(),
                        (qd == 0u) ? b_d_bf[2].view() : b_d_fp8[2].view(), b_d_sc[2].view(),
                        b_hbat.view(),
                    };
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_ldown, G, S, 1u, 128u, 1u, 1u, ldb, 8u, &lp, sizeof(lp));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    for (uint32_t r : {0u, 15u, 16u, Rt - 1u}) {
                        for (uint32_t s = 0; s < S; ++s) {
                            std::memcpy(static_cast<uint16_t*>(b_pair1.host_ptr) + size_t(s) * K,
                                        static_cast<const uint16_t*>(b_pair.host_ptr) + (size_t(s) * Rt + r) * K, K * 2u);
                        }
                        DsbLoopP lp1{1u, D, S, S, G, qd, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
                        const BufferView ldb1[8] = {
                            b_pair1.view(),
                            (qd == 0u) ? b_d_bf[0].view() : b_d_fp8[0].view(), b_d_sc[0].view(),
                            (qd == 0u) ? b_d_bf[1].view() : b_d_fp8[1].view(), b_d_sc[1].view(),
                            (qd == 0u) ? b_d_bf[2].view() : b_d_fp8[2].view(), b_d_sc[2].view(),
                            b_hsolo.view(),
                        };
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_ldown, G, S, 1u, 128u, 1u, 1u, ldb1, 8u, &lp1, sizeof(lp1));
                        CHECK(stream->commit(&ev).ok());
                        CHECK(stream->wait_event(ev).ok());

                        const auto* hb = static_cast<const uint16_t*>(b_hbat.host_ptr);
                        const auto* hs = static_cast<const uint16_t*>(b_hsolo.host_ptr);
                        for (uint32_t s = 0; s < S; ++s) {
                            for (uint32_t g = 0; g < G; ++g) {
                                CHECK(hb[(size_t(s) * Rt + r) * G + g] == hs[size_t(s) * G + g]);
                            }
                        }
                    }
                }
            }

            // Test loop_gf_y + loop_norm AND loop_gf_y_norm at R=32 vs solo B=1
            DsbLoopP lp32{R, D, S, S, G, 0u, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
            const BufferView gfb[17] = {
                b_dest.view(), b_msg.view(), b_hbat.view(),
                b_g[0].view(), b_d_sc[0].view(), b_f[0].view(), b_d_sc[0].view(),
                b_g[1].view(), b_d_sc[1].view(), b_f[1].view(), b_d_sc[1].view(),
                b_g[2].view(), b_d_sc[2].view(), b_f[2].view(), b_d_sc[2].view(),
                b_yws.view(), b_ss.view(),
            };
            const BufferView lnb[8] = {
                b_yws.view(), b_ss.view(),
                b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                b_x[0].view(), b_x[1].view(), b_x[2].view(),
            };
            const BufferView gfnb[24] = {
                b_dest.view(), b_msg.view(), b_hbat.view(),
                b_g[0].view(), b_d_sc[0].view(), b_f[0].view(), b_d_sc[0].view(),
                b_g[1].view(), b_d_sc[1].view(), b_f[1].view(), b_d_sc[1].view(),
                b_g[2].view(), b_d_sc[2].view(), b_f[2].view(), b_d_sc[2].view(),
                b_yws.view(), b_ss.view(), b_ctr.view(),
                b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                b_xf[0].view(), b_xf[1].view(), b_xf[2].view(),
            };
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_lgfy, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gfb, 17u, &lp32, sizeof(lp32));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_lnorm, R, S, 1u, 288u, 1u, 1u, lnb, 8u, &lp32, sizeof(lp32));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_lgfyn, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gfnb, 24u, &lp32, sizeof(lp32));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            for (uint32_t s = 0; s < S; ++s) {
                const auto* xs = static_cast<const uint16_t*>(b_x[s].host_ptr);
                const auto* xf = static_cast<const uint16_t*>(b_xf[s].host_ptr);
                for (uint32_t i = 0; i < R * D; ++i) CHECK(xs[i] == xf[i]);
            }
            for (uint32_t r : {0u, 15u, 16u, 31u}) {
                for (uint32_t s = 0; s < S; ++s) {
                    std::memcpy(static_cast<float*>(b_dest1.host_ptr) + size_t(s) * D,
                                static_cast<const float*>(b_dest.host_ptr) + (size_t(s) * R + r) * D, D * sizeof(float));
                    std::memcpy(static_cast<float*>(b_msg1.host_ptr) + size_t(s) * D,
                                static_cast<const float*>(b_msg.host_ptr) + (size_t(s) * R + r) * D, D * sizeof(float));
                    std::memcpy(static_cast<uint16_t*>(b_h1.host_ptr) + size_t(s) * G,
                                static_cast<const uint16_t*>(b_hbat.host_ptr) + (size_t(s) * R + r) * G, G * 2u);
                }
                DsbLoopP lp1{1u, D, S, S, G, 0u, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
                const BufferView gfb1[17] = {
                    b_dest1.view(), b_msg1.view(), b_h1.view(),
                    b_g[0].view(), b_d_sc[0].view(), b_f[0].view(), b_d_sc[0].view(),
                    b_g[1].view(), b_d_sc[1].view(), b_f[1].view(), b_d_sc[1].view(),
                    b_g[2].view(), b_d_sc[2].view(), b_f[2].view(), b_d_sc[2].view(),
                    b_yws1.view(), b_ss1.view(),
                };
                const BufferView lnb1[8] = {
                    b_yws1.view(), b_ss1.view(),
                    b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                    b_x1[0].view(), b_x1[1].view(), b_x1[2].view(),
                };
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_lgfy, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gfb1, 17u, &lp1, sizeof(lp1));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_lnorm, 1u, S, 1u, 288u, 1u, 1u, lnb1, 8u, &lp1, sizeof(lp1));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                for (uint32_t s = 0; s < S; ++s) {
                    const auto* xb = static_cast<const uint16_t*>(b_x[s].host_ptr);
                    const auto* xs = static_cast<const uint16_t*>(b_x1[s].host_ptr);
                    for (uint32_t c = 0; c < D; ++c) CHECK(xb[size_t(r) * D + c] == xs[c]);
                }
            }
        }

        // 4) dspark_batch_route_logits_nc + dspark_batch_topk_only (R=17, 24, 32 vs solo B=1)
        {
            MetalBuffer bx, bx1, brw, brb, blg_b, blg_s, bid_b, bwt_b, bid_s, bwt_s;
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &bx).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &bx1).ok());
            CHECK(dev->alloc_shared(uint64_t(E) * D * 2ULL, 128ULL, &brw).ok());
            CHECK(dev->alloc_shared(uint64_t(E) * sizeof(float), 128ULL, &brb).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * E * sizeof(float), 128ULL, &blg_b).ok());
            CHECK(dev->alloc_shared(uint64_t(E) * sizeof(float), 128ULL, &blg_s).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * Ktop * sizeof(int32_t), 128ULL, &bid_b).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * Ktop * sizeof(float), 128ULL, &bwt_b).ok());
            CHECK(dev->alloc_shared(uint64_t(Ktop) * sizeof(int32_t), 128ULL, &bid_s).ok());
            CHECK(dev->alloc_shared(uint64_t(Ktop) * sizeof(float), 128ULL, &bwt_s).ok());

            for (uint32_t i = 0; i < R * D; ++i)
                static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u + 5u) % 19u) - 9));
            for (uint32_t i = 0; i < E * D; ++i)
                static_cast<uint16_t*>(brw.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 11u + 2u) % 15u) - 7));
            for (uint32_t e = 0; e < E; ++e)
                static_cast<float*>(brb.host_ptr)[e] = 0.01f * float(int((e * 13u) % 17u) - 8);

            for (uint32_t Rt : {17u, 24u, 32u}) {
                DsbRouteP rp{Rt, D, E, Ktop, 1u, 1u, 2.5f, 0u};
                const BufferView rlb[3] = {bx.view(), brw.view(), blg_b.view()};
                const BufferView tkb[4] = {blg_b.view(), brb.view(), bid_b.view(), bwt_b.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_rlogits, E, 1u, 1u, 128u, 1u, 1u, rlb, 3u, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_topk, Rt, 1u, 1u, 32u, 1u, 1u, tkb, 4u, &rp, sizeof(rp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                for (uint32_t r : {0u, 15u, 16u, Rt - 1u}) {
                    std::memcpy(bx1.host_ptr, static_cast<const uint16_t*>(bx.host_ptr) + size_t(r) * D, D * 2u);
                    DsbRouteP rp1{1u, D, E, Ktop, 1u, 1u, 2.5f, 0u};
                    const BufferView rlb1[3] = {bx1.view(), brw.view(), blg_s.view()};
                    const BufferView tkb1[4] = {blg_s.view(), brb.view(), bid_s.view(), bwt_s.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_rlogits, E, 1u, 1u, 128u, 1u, 1u, rlb1, 3u, &rp1, sizeof(rp1));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_topk, 1u, 1u, 1u, 32u, 1u, 1u, tkb1, 4u, &rp1, sizeof(rp1));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    const auto* lb = static_cast<const float*>(blg_b.host_ptr);
                    const auto* ls = static_cast<const float*>(blg_s.host_ptr);
                    for (uint32_t e = 0; e < E; ++e) CHECK(lb[size_t(r) * E + e] == ls[e]);
                    const auto* ib = static_cast<const int32_t*>(bid_b.host_ptr);
                    const auto* is = static_cast<const int32_t*>(bid_s.host_ptr);
                    const auto* wb = static_cast<const float*>(bwt_b.host_ptr);
                    const auto* ws = static_cast<const float*>(bwt_s.host_ptr);
                    for (uint32_t k = 0; k < Ktop; ++k) {
                        CHECK(ib[size_t(r) * Ktop + k] == is[k]);
                        CHECK(wb[size_t(r) * Ktop + k] == ws[k]);
                    }
                }
            }
        }

        // 5) dspark_batch_mix_route_part + dspark_batch_conv_next_mix_fused (B=16 streams x rcnt=2 => R=32 spec_mode)
        {
            constexpr uint32_t Bst = 16u;
            MetalBuffer b_ap, b_scw, b_blk, b_prt, b_mq, b_nw, b_msg, b_oc, b_omi, b_od, b_op;
            MetalBuffer b_moe, b_nxq, b_nxw, b_nxout;
            MetalBuffer b_rings_bat[Bst], b_rings_sol[Bst];
            MetalBuffer b_ap2, b_blk2, b_prt2, b_msg2, b_oc2, b_omi2, b_od2, b_op2, b_moe2, b_nxout2;

            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_ap).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_scw).ok());
            CHECK(dev->alloc_shared(uint64_t(Nb + 1u) * R * D * 2ULL, 128ULL, &b_blk).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_prt).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &b_mq).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nw).ok());
            CHECK(dev->alloc_shared(3ULL * R * D * sizeof(float), 128ULL, &b_msg).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_oc).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_omi).ok());
            CHECK(dev->alloc_shared(3ULL * R * D * sizeof(float), 128ULL, &b_od).ok());
            CHECK(dev->alloc_shared(3ULL * R * 2ULL * D * 2ULL, 128ULL, &b_op).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_moe).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &b_nxq).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nxw).ok());
            CHECK(dev->alloc_shared(uint64_t(R) * D * 2ULL, 128ULL, &b_nxout).ok());

            CHECK(dev->alloc_shared(2ULL * D * 2ULL, 128ULL, &b_ap2).ok());
            CHECK(dev->alloc_shared(uint64_t(Nb + 1u) * 2ULL * D * 2ULL, 128ULL, &b_blk2).ok());
            CHECK(dev->alloc_shared(2ULL * D * 2ULL, 128ULL, &b_prt2).ok());
            CHECK(dev->alloc_shared(3ULL * 2ULL * D * sizeof(float), 128ULL, &b_msg2).ok());
            CHECK(dev->alloc_shared(2ULL * D * 2ULL, 128ULL, &b_oc2).ok());
            CHECK(dev->alloc_shared(2ULL * D * 2ULL, 128ULL, &b_omi2).ok());
            CHECK(dev->alloc_shared(3ULL * 2ULL * D * sizeof(float), 128ULL, &b_od2).ok());
            CHECK(dev->alloc_shared(3ULL * 2ULL * 2ULL * D * 2ULL, 128ULL, &b_op2).ok());
            CHECK(dev->alloc_shared(2ULL * D * 2ULL, 128ULL, &b_moe2).ok());
            CHECK(dev->alloc_shared(2ULL * D * 2ULL, 128ULL, &b_nxout2).ok());

            for (uint32_t b = 0; b < Bst; ++b) {
                CHECK(dev->alloc_shared(uint64_t(Rr) * D * 2ULL, 128ULL, &b_rings_bat[b]).ok());
                CHECK(dev->alloc_shared(uint64_t(Rr) * D * 2ULL, 128ULL, &b_rings_sol[b]).ok());
                for (uint32_t i = 0; i < Rr * D; ++i) {
                    const uint16_t v = f32_to_bf16_u16(0.04f * float(int((i * 5u + b * 7u) % 15u) - 7));
                    static_cast<uint16_t*>(b_rings_bat[b].host_ptr)[i] = v;
                    static_cast<uint16_t*>(b_rings_sol[b].host_ptr)[i] = v;
                }
            }
            for (uint32_t i = 0; i < R * D; ++i) {
                static_cast<uint16_t*>(b_ap.host_ptr)[i]  = f32_to_bf16_u16(0.06f * float(int((i * 3u + 1u) % 13u) - 6));
                static_cast<uint16_t*>(b_prt.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u + 2u) % 17u) - 8));
                static_cast<uint16_t*>(b_moe.host_ptr)[i] = f32_to_bf16_u16(0.07f * float(int((i * 11u + 3u) % 15u) - 7));
            }
            for (uint32_t i = 0; i < 4u * D; ++i)
                static_cast<uint16_t*>(b_scw.host_ptr)[i] = f32_to_bf16_u16(0.25f * float(int((i * 5u) % 9u) - 4));
            for (uint32_t i = 0; i < (Nb + 1u) * R * D; ++i)
                static_cast<uint16_t*>(b_blk.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 9u + 4u) % 19u) - 9));
            for (uint32_t i = 0; i < 3u * D; ++i) {
                static_cast<float*>(b_mq.host_ptr)[i]  = 0.03f * float(int((i * 7u) % 11u) - 5);
                static_cast<float*>(b_nxq.host_ptr)[i] = 0.03f * float(int((i * 13u) % 11u) - 5);
            }
            for (uint32_t i = 0; i < D; ++i) {
                static_cast<uint16_t*>(b_nw.host_ptr)[i]  = f32_to_bf16_u16(0.9f + 0.02f * float(i % 11u));
                static_cast<uint16_t*>(b_nxw.host_ptr)[i] = f32_to_bf16_u16(1.1f - 0.02f * float(i % 13u));
            }
            for (uint32_t i = 0; i < 3u * R * D; ++i)
                static_cast<float*>(b_msg.host_ptr)[i] = 0.04f * float(int((i * 11u + 1u) % 17u) - 8);

            DsbBatchVisitP vp{};
            vp.B = R; vp.D = D; vp.N_blocks = Nb; vp.Rr = Rr; vp.Q = 1u; vp.next_nb = Nb;
            vp.cscale = 0.5f; vp.eps = kEps; vp.src_eps = kSrcEps;
            for (uint32_t b = 0; b < Bst; ++b) {
                for (uint32_t l = 0; l < 2u; ++l) {
                    const uint32_t t = b * 2u + l;
                    vp.pos[t] = 5u + b * 3u + l;
                    vp.spec_stream_bits[t >> 3] |= ((b & 0xFu) << ((t & 7u) * 4u));
                    vp.spec_local_bits[t >> 3]  |= ((l & 0xFu) << ((t & 7u) * 4u));
                }
            }

            // 5a. mix_route_part (normal norm + looped pair mode)
            for (uint32_t mode_flag : {1u | 256u, 1u | 4u | 256u}) {
                for (uint32_t b = 0; b < Bst; ++b)
                    std::memcpy(b_rings_bat[b].host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);
                vp.flags = mode_flag;
                BufferView mrb[27];
                mrb[0] = b_ap.view(); mrb[1] = b_scw.view(); mrb[2] = b_blk.view(); mrb[3] = b_prt.view();
                mrb[4] = b_mq.view(); mrb[5] = b_nw.view();  mrb[6] = b_msg.view();
                mrb[7] = b_oc.view(); mrb[8] = b_omi.view(); mrb[9] = b_od.view();  mrb[10] = b_op.view();
                for (uint32_t b = 0; b < Bst; ++b) mrb[11u + b] = b_rings_bat[b].view();
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_mix_rp, R, 1u, 1u, 288u, 1u, 1u, mrb, 27u, &vp, sizeof(vp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                // Compare streams 0, 7, 8, 15 against solo B=2 runs (row_off = 2*b)
                for (uint32_t b : {0u, 7u, 8u, 15u}) {
                    const uint32_t t0 = b * 2u;
                    std::memcpy(b_ap2.host_ptr,  static_cast<const uint16_t*>(b_ap.host_ptr)  + size_t(t0) * D, 2u * D * 2u);
                    std::memcpy(b_prt2.host_ptr, static_cast<const uint16_t*>(b_prt.host_ptr) + size_t(t0) * D, 2u * D * 2u);
                    for (uint32_t n = 0; n < Nb; ++n) {
                        std::memcpy(static_cast<uint16_t*>(b_blk2.host_ptr) + size_t(n) * 2u * D,
                                    static_cast<const uint16_t*>(b_blk.host_ptr) + (size_t(n) * R + t0) * D, 2u * D * 2u);
                    }
                    std::memcpy(b_msg2.host_ptr, static_cast<const float*>(b_msg.host_ptr) + size_t(t0) * D, 2u * D * sizeof(float));

                    MetalBuffer ring_tmp;
                    CHECK(dev->alloc_shared(b_rings_sol[b].size, 128ULL, &ring_tmp).ok());
                    std::memcpy(ring_tmp.host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);

                    DsbBatchVisitP vp2{};
                    vp2.B = 2u; vp2.D = D; vp2.N_blocks = Nb; vp2.Rr = Rr; vp2.flags = mode_flag;
                    vp2.cscale = vp.cscale; vp2.eps = kEps; vp2.src_eps = kSrcEps;
                    vp2.pos[0] = vp.pos[t0]; vp2.pos[1] = vp.pos[t0 + 1u];
                    vp2.spec_stream_bits[0] = 0u;
                    vp2.spec_local_bits[0]  = (0u) | (1u << 4);
                    BufferView mrb2[27];
                    mrb2[0] = b_ap2.view(); mrb2[1] = b_scw.view(); mrb2[2] = b_blk2.view(); mrb2[3] = b_prt2.view();
                    mrb2[4] = b_mq.view();  mrb2[5] = b_nw.view();  mrb2[6] = b_msg2.view();
                    mrb2[7] = b_oc2.view(); mrb2[8] = b_omi2.view(); mrb2[9] = b_od2.view(); mrb2[10] = b_op2.view();
                    for (uint32_t k = 0; k < Bst; ++k) mrb2[11u + k] = ring_tmp.view();
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_mix_rp, 2u, 1u, 1u, 288u, 1u, 1u, mrb2, 27u, &vp2, sizeof(vp2));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    for (uint32_t l = 0; l < 2u; ++l) {
                        for (uint32_t c = 0; c < D; ++c) {
                            CHECK(static_cast<const uint16_t*>(b_oc.host_ptr)[size_t(t0 + l) * D + c] ==
                                  static_cast<const uint16_t*>(b_oc2.host_ptr)[size_t(l) * D + c]);
                            if ((mode_flag & 4u) == 0u) {
                                CHECK(static_cast<const uint16_t*>(b_omi.host_ptr)[size_t(t0 + l) * D + c] ==
                                      static_cast<const uint16_t*>(b_omi2.host_ptr)[size_t(l) * D + c]);
                            } else {
                                CHECK(static_cast<const float*>(b_od.host_ptr)[size_t(t0 + l) * D + c] ==
                                      static_cast<const float*>(b_od2.host_ptr)[size_t(l) * D + c]);
                            }
                        }
                        if ((mode_flag & 4u) != 0u) {
                            for (uint32_t c = 0; c < 2u * D; ++c) {
                                CHECK(static_cast<const uint16_t*>(b_op.host_ptr)[size_t(t0 + l) * (2u * D) + c] ==
                                      static_cast<const uint16_t*>(b_op2.host_ptr)[size_t(l) * (2u * D) + c]);
                            }
                        }
                    }
                    CHECK(std::memcmp(b_rings_bat[b].host_ptr, ring_tmp.host_ptr, ring_tmp.size) == 0);
                }
            }

            // 5b. conv_next_mix_fused (non-looped next norm + looped next pair at B=16, R=32)
            for (uint32_t mode_flag : {1u | 256u, 1u | 128u | 256u}) {
                for (uint32_t b = 0; b < Bst; ++b)
                    std::memcpy(b_rings_bat[b].host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);
                std::vector<uint16_t> prt_orig(R * D);
                std::memcpy(prt_orig.data(), b_prt.host_ptr, R * D * 2u);
                vp.flags = mode_flag;
                vp.Q     = (mode_flag & 128u) ? 3u : 1u;
                BufferView cmb[28];
                cmb[0]  = b_moe.view(); cmb[1]  = b_scw.view(); cmb[2]  = b_oc.view();
                cmb[3]  = b_blk.view(); cmb[4]  = b_prt.view(); cmb[5]  = b_nxq.view();
                cmb[6]  = (mode_flag & 128u) ? b_msg.view() : b_nxw.view();
                cmb[7]  = (mode_flag & 128u) ? b_od.view()  : b_nxw.view();
                cmb[8]  = (mode_flag & 128u) ? b_op.view()  : b_nxw.view();
                cmb[9]  = b_nxout.view(); cmb[10] = b_nxout.view(); cmb[11] = b_nxout.view();
                for (uint32_t b = 0; b < Bst; ++b) cmb[12u + b] = b_rings_bat[b].view();
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_conv_nx, R, 1u, 1u, 288u, 1u, 1u, cmb, 28u, &vp, sizeof(vp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                for (uint32_t b : {0u, 7u, 8u, 15u}) {
                    const uint32_t t0 = b * 2u;
                    std::memcpy(b_moe2.host_ptr, static_cast<const uint16_t*>(b_moe.host_ptr) + size_t(t0) * D, 2u * D * 2u);
                    std::memcpy(b_oc2.host_ptr,  static_cast<const uint16_t*>(b_oc.host_ptr)  + size_t(t0) * D, 2u * D * 2u);
                    std::memcpy(b_prt2.host_ptr, prt_orig.data() + size_t(t0) * D, 2u * D * 2u);
                    for (uint32_t n = 0; n < Nb; ++n) {
                        std::memcpy(static_cast<uint16_t*>(b_blk2.host_ptr) + size_t(n) * 2u * D,
                                    static_cast<const uint16_t*>(b_blk.host_ptr) + (size_t(n) * R + t0) * D, 2u * D * 2u);
                    }
                    for (uint32_t s = 0; s < 3u; ++s) {
                        std::memcpy(static_cast<float*>(b_msg2.host_ptr) + size_t(s) * 2u * D,
                                    static_cast<const float*>(b_msg.host_ptr) + (size_t(s) * R + t0) * D, 2u * D * sizeof(float));
                    }
                    MetalBuffer ring_tmp;
                    CHECK(dev->alloc_shared(b_rings_sol[b].size, 128ULL, &ring_tmp).ok());
                    std::memcpy(ring_tmp.host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);

                    DsbBatchVisitP vp2{};
                    vp2.B = 2u; vp2.D = D; vp2.N_blocks = Nb; vp2.Rr = Rr; vp2.flags = mode_flag;
                    vp2.Q = vp.Q; vp2.next_nb = Nb; vp2.cscale = vp.cscale; vp2.eps = kEps; vp2.src_eps = kSrcEps;
                    vp2.pos[0] = vp.pos[t0]; vp2.pos[1] = vp.pos[t0 + 1u];
                    vp2.spec_stream_bits[0] = 0u;
                    vp2.spec_local_bits[0]  = (0u) | (1u << 4);
                    BufferView cmb2[28];
                    cmb2[0] = b_moe2.view(); cmb2[1] = b_scw.view(); cmb2[2] = b_oc2.view();
                    cmb2[3] = b_blk2.view(); cmb2[4] = b_prt2.view(); cmb2[5] = b_nxq.view();
                    cmb2[6] = (mode_flag & 128u) ? b_msg2.view() : b_nxw.view();
                    cmb2[7] = (mode_flag & 128u) ? b_od2.view()  : b_nxw.view();
                    cmb2[8] = (mode_flag & 128u) ? b_op2.view()  : b_nxw.view();
                    cmb2[9] = b_nxout2.view(); cmb2[10] = b_nxout2.view(); cmb2[11] = b_nxout2.view();
                    for (uint32_t k = 0; k < Bst; ++k) cmb2[12u + k] = ring_tmp.view();
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_conv_nx, 2u, 1u, 1u, 288u, 1u, 1u, cmb2, 28u, &vp2, sizeof(vp2));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    for (uint32_t l = 0; l < 2u; ++l) {
                        for (uint32_t c = 0; c < D; ++c) {
                            CHECK(static_cast<const uint16_t*>(b_prt.host_ptr)[size_t(t0 + l) * D + c] ==
                                  static_cast<const uint16_t*>(b_prt2.host_ptr)[size_t(l) * D + c]);
                            if ((mode_flag & 128u) == 0u) {
                                CHECK(static_cast<const uint16_t*>(b_nxout.host_ptr)[size_t(t0 + l) * D + c] ==
                                      static_cast<const uint16_t*>(b_nxout2.host_ptr)[size_t(l) * D + c]);
                            } else {
                                for (uint32_t s = 0; s < 3u; ++s) {
                                    CHECK(static_cast<const float*>(b_od.host_ptr)[(size_t(s) * R + t0 + l) * D + c] ==
                                          static_cast<const float*>(b_od2.host_ptr)[(size_t(s) * 2u + l) * D + c]);
                                }
                            }
                        }
                        if ((mode_flag & 128u) != 0u) {
                            for (uint32_t s = 0; s < 3u; ++s) {
                                for (uint32_t c = 0; c < 2u * D; ++c) {
                                    CHECK(static_cast<const uint16_t*>(b_op.host_ptr)[(size_t(s) * R + t0 + l) * (2u * D) + c] ==
                                          static_cast<const uint16_t*>(b_op2.host_ptr)[(size_t(s) * 2u + l) * (2u * D) + c]);
                                }
                            }
                        }
                    }
                    CHECK(std::memcmp(b_rings_bat[b].host_ptr, ring_tmp.host_ptr, ring_tmp.size) == 0);
                }
                std::memcpy(b_prt.host_ptr, prt_orig.data(), R * D * 2u);
            }
        }
        std::printf("  [V050.1a] R=32 dspark_ops batch kernels (msg_pre, visit_prep, loop_down BF16+FP8, loop_gf_y/norm/fused, route_logits_nc+topk, mix_route_part, conv_next_mix_fused) 0-bit-diff vs solo!\n");
    }

    // ------------------------------------------------------------------------
    // [V050.1b] B=16, K=1 (M_tot=32, M_prop=16) Batched DFlash2 Draft Parity & Timing
    // ------------------------------------------------------------------------
    {
        struct DfBlkInP  { uint32_t H, M_tot, seq_len, eps_bits; };
        struct DfKpP     { uint32_t M, H, G, K_conv, seq_len, has_scales, pad0, pad1; };
        struct DfLinP    { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };
        struct DfRopeP   { uint32_t T, Nq, Nkv, Hd, Rcap, B, layer, pad0; float eps, theta; uint32_t pos0[16]; };
        struct DfAttnP   { uint32_t T, Nq, Nkv, Hd, Rcap, Win, max_sp, B, layer; float scale; uint32_t pos0[16], vlo[16], nsp[16]; };
        struct DfPcnP    { uint32_t M, H, K, has_scales, sc_stride, gshift, G, K_conv, seq_len, pack_k; float eps; uint32_t pad0; };
        struct DfNormP   { uint32_t num_rows, dim, src_off; float eps; uint32_t seq_stride, pack_k, pad0, pad1; };
        struct DfTop16P  { uint32_t V, M, num_chunks, row_stride; };
        struct DfSelP    {
            uint32_t K_draft, top_k, rank, anchor_pos, seed_lo, seed_hi;
            int32_t  eos_token_id; uint32_t ignore_eos;
            float    softcap, temperature;
            uint32_t batch_count, out_stride, anchor_pos4[4];
            float    step_tau, cum_cut;
            uint32_t min_draft_k, vocab_cb;
        };
        struct DfSelBatP {
            uint32_t K_draft, top_k, rank, batch_count, out_stride;
            int32_t  eos_token_id; uint32_t ignore_eos_mask, min_draft_k, vocab_cb;
            float    softcap, step_tau, cum_cut;
            uint32_t anchor_pos[16];
            float    stream_temp[16];
            uint32_t seed_lo[16];
            uint32_t seed_hi[16];
        };

        MetalPipeline pl_build_ln, pl_ln_kp_i4, pl_ln_kp_i8, pl_lin_i4, pl_rope_b, pl_attn_fq16, pl_attn_s1, pl_attn_cb;
        MetalPipeline pl_pcn_i4, pl_sw_slim, pl_fnorm_pk, pl_h_i4, pl_top16, pl_sel_solo, pl_sel_bat;
        CHECK(dev->get_pipeline("dflash_build_block_and_ln1_bf16", &pl_build_ln).ok());
        CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int4_g4", &pl_ln_kp_i4).ok());
        CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_bk256", &pl_ln_kp_i8).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_int4_g64", &pl_lin_i4).ok());
        CHECK(dev->get_pipeline("dflash_qk_rope_write_ring_batch", &pl_rope_b).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_fused_nax_q16", &pl_attn_fq16).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_s1_nax", &pl_attn_s1).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_comb_batch", &pl_attn_cb).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_int4_bk256", &pl_pcn_i4).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_int4_g64_slim", &pl_sw_slim).ok());
        CHECK(dev->get_pipeline("dflash_final_norm_pack", &pl_fnorm_pk).ok());
        CHECK(dev->get_pipeline("dflash_head_int4_dma_g128_h", &pl_h_i4).ok());
        CHECK(dev->get_pipeline("dflash_topk16_fused_bf16", &pl_top16).ok());
        CHECK(dev->get_pipeline("dflash_candidate_select_probs", &pl_sel_solo).ok());
        CHECK(dev->get_pipeline("dflash_candidate_select_probs_batch", &pl_sel_bat).ok());

        constexpr uint32_t B = 16u, Kd = 1u, T = 2u, M_tot = B * T, M_prop = B * Kd;
        constexpr uint32_t H = 2304u, I = 6912u, G = 144u, Nq = 32u, Nkv = 8u, Hd = 128u;
        constexpr uint32_t Qdim = Nq * Hd, KVdim = Nkv * Hd, Rcap = 320u, Win = 2048u;
        constexpr uint32_t V32k = 32768u, Rank = 256u, Vcb = 512u;
        const uint32_t n_ss = ceil_u(H, 16u);
        const float eps = 1e-6f;
        uint32_t eps_bits = 0u;
        std::memcpy(&eps_bits, &eps, sizeof(eps_bits));

        MetalBuffer b_anc_e, b_mask_e, b_ln, b_x0, b_x1, b_n, b_c, b_dyn, b_bk, b_ss;
        MetalBuffer b_kp_i4, b_kp_sc4, b_kp_i8, b_kp_sc8, b_qkv_w, b_qkv_sc, b_qkv, b_qrot, b_qn, b_kn;
        MetalBuffer b_ml, b_acc, b_ao_f, b_ao_r, b_ctr, b_mid, b_hfin, b_base_lg, b_hw, b_hsc;
        MetalBuffer b_s1i, b_s1v, b_cids, b_cbase, b_hp, b_pcb, b_scb, b_anc_id;
        MetalBuffer b_oids_b, b_oprb_b, b_ok_b, b_ocp_b, b_oids_s, b_oprb_s, b_ok_s, b_ocp_s;
        MetalBuffer b_slabs[B];
        CHECK(dev->alloc_shared(uint64_t(B) * H * 2ULL, 128ULL, &b_anc_e).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &b_mask_e).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &b_ln).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * H * 2ULL, 128ULL, &b_x0).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * H * 2ULL, 128ULL, &b_x1).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * H * 2ULL, 128ULL, &b_n).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * H * 2ULL, 128ULL, &b_c).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * 4u * G * 2ULL, 128ULL, &b_dyn).ok());
        CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &b_bk).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * n_ss * sizeof(float), 128ULL, &b_ss).ok());
        CHECK(dev->alloc_shared(uint64_t(4u * G) * (H / 2u), 128ULL, &b_kp_i4).ok());
        CHECK(dev->alloc_shared(uint64_t(H / 64u) * (4u * G) * sizeof(float), 128ULL, &b_kp_sc4).ok());
        CHECK(dev->alloc_shared(uint64_t(4u * G) * H, 128ULL, &b_kp_i8).ok());
        CHECK(dev->alloc_shared(uint64_t(4u * G) * sizeof(float), 128ULL, &b_kp_sc8).ok());
        CHECK(dev->alloc_shared(uint64_t(2u * I) * (I / 2u), 128ULL, &b_qkv_w).ok());
        CHECK(dev->alloc_shared(uint64_t(I / 64u) * (2u * I) * sizeof(float), 128ULL, &b_qkv_sc).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * (Qdim + 2u * KVdim) * 2ULL, 128ULL, &b_qkv).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * Qdim * 2ULL, 128ULL, &b_qrot).ok());
        CHECK(dev->alloc_shared(uint64_t(Hd) * 2ULL, 128ULL, &b_qn).ok());
        CHECK(dev->alloc_shared(uint64_t(Hd) * 2ULL, 128ULL, &b_kn).ok());
        CHECK(dev->alloc_shared(2ULL * Nq * M_tot * sizeof(float) * 2ULL, 128ULL, &b_ml).ok());
        CHECK(dev->alloc_shared(2ULL * Nq * M_tot * Hd * sizeof(float), 128ULL, &b_acc).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * Qdim * 2ULL, 128ULL, &b_ao_f).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * Qdim * 2ULL, 128ULL, &b_ao_r).ok());
        CHECK(dev->alloc_shared(1024ULL, 128ULL, &b_ctr).ok());
        CHECK(dev->alloc_shared(uint64_t(M_tot) * I * 2ULL, 128ULL, &b_mid).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * H * 2ULL, 128ULL, &b_hfin).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * V32k * 2ULL, 128ULL, &b_base_lg).ok());
        CHECK(dev->alloc_shared(uint64_t(V32k) * (H / 2u), 128ULL, &b_hw).ok());
        CHECK(dev->alloc_shared(uint64_t(H / 128u) * V32k * 2ULL, 128ULL, &b_hsc).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * 16u * 16u * sizeof(int32_t), 128ULL, &b_s1i).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * 16u * 16u * sizeof(float), 128ULL, &b_s1v).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * 16u * sizeof(int32_t), 128ULL, &b_cids).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * 16u * sizeof(float), 128ULL, &b_cbase).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * Rank * sizeof(float), 128ULL, &b_hp).ok());
        CHECK(dev->alloc_shared(uint64_t(Vcb) * Rank * 2ULL, 128ULL, &b_pcb).ok());
        CHECK(dev->alloc_shared(uint64_t(Vcb) * Rank * 2ULL, 128ULL, &b_scb).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * sizeof(int32_t), 128ULL, &b_anc_id).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * 4u * sizeof(int32_t), 128ULL, &b_oids_b).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * 4u * sizeof(float), 128ULL, &b_oprb_b).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * sizeof(uint32_t), 128ULL, &b_ok_b).ok());
        CHECK(dev->alloc_shared(uint64_t(M_prop) * 16u * sizeof(float), 128ULL, &b_ocp_b).ok());
        CHECK(dev->alloc_shared(4u * sizeof(int32_t), 128ULL, &b_oids_s).ok());
        CHECK(dev->alloc_shared(4u * sizeof(float), 128ULL, &b_oprb_s).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), 128ULL, &b_ok_s).ok());
        CHECK(dev->alloc_shared(16u * sizeof(float), 128ULL, &b_ocp_s).ok());
        std::memset(b_ctr.host_ptr, 0, b_ctr.size);

        for (uint32_t b = 0; b < B; ++b) {
            CHECK(dev->alloc_shared(5ULL * 2ULL * Rcap * KVdim * 2ULL, 128ULL, &b_slabs[b]).ok());
            auto* sp = static_cast<uint16_t*>(b_slabs[b].host_ptr);
            for (uint32_t i = 0; i < 2u * Rcap * KVdim; ++i) {
                sp[i] = f32_to_bf16_u16(0.03f * float(int((i * 5u + b * 11u) % 13u) - 6));
            }
            for (uint32_t c = 0; c < H; ++c) {
                static_cast<uint16_t*>(b_anc_e.host_ptr)[size_t(b) * H + c] =
                    f32_to_bf16_u16(0.05f * float(int((c * 7u + b * 3u) % 15u) - 7));
            }
            static_cast<int32_t*>(b_anc_id.host_ptr)[b] = int32_t(10u + b * 7u);
        }
        for (uint32_t c = 0; c < H; ++c) {
            static_cast<uint16_t*>(b_mask_e.host_ptr)[c] = f32_to_bf16_u16(0.04f * float(int((c * 3u) % 11u) - 5));
            static_cast<uint16_t*>(b_ln.host_ptr)[c]     = f32_to_bf16_u16(1.0f + 0.01f * float(c % 17u));
        }
        for (uint32_t i = 0; i < 4u * H; ++i) static_cast<uint16_t*>(b_bk.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int(i % 7u) - 3));
        for (uint32_t i = 0; i < Hd; ++i) {
            static_cast<uint16_t*>(b_qn.host_ptr)[i] = f32_to_bf16_u16(1.0f + 0.01f * float(i % 9u));
            static_cast<uint16_t*>(b_kn.host_ptr)[i] = f32_to_bf16_u16(1.0f - 0.01f * float(i % 7u));
        }
        for (uint32_t i = 0; i < 4u * G * (H / 2u); ++i) static_cast<uint8_t*>(b_kp_i4.host_ptr)[i] = uint8_t(((i * 3u) & 0x77u));
        for (uint32_t i = 0; i < (H / 64u) * 4u * G; ++i) static_cast<float*>(b_kp_sc4.host_ptr)[i] = 0.01f * float((i % 5u) + 1u);
        for (uint32_t i = 0; i < 4u * G * H; ++i) static_cast<int8_t*>(b_kp_i8.host_ptr)[i] = int8_t(int((i * 5u) % 21u) - 10);
        for (uint32_t i = 0; i < 4u * G; ++i) static_cast<float*>(b_kp_sc8.host_ptr)[i] = 0.004f * float((i % 7u) + 1u);
        std::memset(b_qkv_w.host_ptr, 0x21, b_qkv_w.size);
        for (uint64_t i = 0; i < uint64_t(I / 64u) * (2u * I); ++i) static_cast<float*>(b_qkv_sc.host_ptr)[i] = 0.01f;
        std::memset(b_hw.host_ptr, 0x31, b_hw.size);
        for (uint64_t i = 0; i < uint64_t(H / 128u) * V32k; ++i) {
            __fp16 fh = static_cast<__fp16>(0.01f * float((i % 7u) + 1u));
            std::memcpy(static_cast<uint16_t*>(b_hsc.host_ptr) + i, &fh, 2u);
        }

        // Verify B=16, T=2 (M_tot=32) fused Q16 attention vs s1_nax + combine_batch AND ctr==0!
        DfBlkInP bip{H, M_tot, T, eps_bits};
        const BufferView bib[5] = {b_anc_e.view(), b_mask_e.view(), b_ln.view(), b_x0.view(), b_n.view()};
        DfKpP kpp{M_tot, H, G, 2u, T, 1u, 0u, eps_bits};
        const BufferView kpb4[8] = {b_n.view(), b_ss.view(), b_ln.view(), b_kp_i4.view(), b_kp_sc4.view(), b_bk.view(), b_dyn.view(), b_c.view()};
        DfLinP qkvp{M_tot, Qdim + 2u * KVdim, H, 1u, 0u, 0u, 0u, Qdim + 2u * KVdim};
        const BufferView qkvb[5] = {b_c.view(), b_qkv_w.view(), b_qkv_sc.view(), b_c.view(), b_qkv.view()};
        DfRopeP rp{T, Nq, Nkv, Hd, Rcap, B, 0u, 0u, eps, 10000.0f, {}};
        DfAttnP ap{T, Nq, Nkv, Hd, Rcap, Win, 2u, B, 0u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
        BufferView rbufs[20], afbufs[21], as1bufs[19];
        rbufs[0] = b_qkv.view(); rbufs[1] = b_qn.view(); rbufs[2] = b_kn.view(); rbufs[3] = b_qrot.view();
        afbufs[0] = b_qrot.view(); afbufs[1] = b_ml.view(); afbufs[2] = b_acc.view(); afbufs[3] = b_ao_f.view(); afbufs[4] = b_ctr.view().slice(0u, 512u);
        as1bufs[0] = b_qrot.view(); as1bufs[1] = b_ml.view(); as1bufs[2] = b_acc.view();
        for (uint32_t b = 0; b < B; ++b) {
            rp.pos0[b] = 200u + b * 4u;
            ap.pos0[b] = 200u + b * 4u;
            ap.vlo[b]  = 0u;
            ap.nsp[b]  = 2u;
            rbufs[4u + b]   = b_slabs[b].view();
            afbufs[5u + b]  = b_slabs[b].view();
            as1bufs[3u + b] = b_slabs[b].view();
        }
        const BufferView acbbufs[3] = {b_ml.view(), b_acc.view(), b_ao_r.view()};
        DfPcnP pcn_o{M_tot, H, Qdim, 1u, H, 6u, G, 2u, T, 0u, eps, 0u};
        const BufferView pcno_b[8] = {b_ao_f.view(), b_qkv_w.view(), b_qkv_sc.view(), b_bk.view(), b_dyn.view(), b_x0.view(), b_x1.view(), b_ss.view()};
        DfKpP kpp_ss{M_tot, H, G, 2u, T, 1u, (n_ss << 8u), eps_bits};
        const BufferView kpb8[8] = {b_x1.view(), b_ss.view(), b_ln.view(), b_kp_i8.view(), b_kp_sc8.view(), b_bk.view(), b_dyn.view(), b_c.view()};
        DfLinP swp{M_tot, I, H, 1u, 0u, 0u, 0u, 0u};
        const BufferView swb[4] = {b_c.view(), b_qkv_w.view(), b_qkv_sc.view(), b_mid.view()};
        DfPcnP pcn_d{M_tot, H, I, 1u, H, 6u, G, 2u, T, 0u, eps, 0u};
        const BufferView pcnd_b[8] = {b_mid.view(), b_qkv_w.view(), b_qkv_sc.view(), b_bk.view(), b_dyn.view(), b_x1.view(), b_x0.view(), b_ss.view()};
        DfNormP fnp{M_prop, H, 0u, eps, T, Kd, n_ss, M_tot};
        const BufferView fnb[4] = {b_x0.view(), b_ss.view(), b_ln.view(), b_hfin.view()};
        DfLinP hp_l{M_prop, V32k, H, 1u, 0u, 0u, 0u, 0u};
        const BufferView hpb[4] = {b_hfin.view(), b_hw.view(), b_hsc.view(), b_base_lg.view()};
        DfTop16P t16p{V32k, M_prop, 16u, V32k};
        const BufferView t16b[6] = {b_base_lg.view(), b_s1i.view(), b_s1v.view(), b_cids.view(), b_cbase.view(), b_ctr.view().slice(0u, 256u)};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_build_ln, M_tot, 1u, 1u, 256u, 1u, 1u, bib, 5u, &bip, sizeof(bip));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_ln_kp_i4, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb4, 8u, &kpp, sizeof(kpp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_lin_i4, ceil_u(Qdim + 2u * KVdim, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, qkvb, 5u, &qkvp, sizeof(qkvp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_rope_b, Nq + 2u * Nkv, T, B, Hd, 1u, 1u, rbufs, 20u, &rp, sizeof(rp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_attn_fq16, Nkv, 2u, B, 128u, 1u, 1u, afbufs, 21u, &ap, sizeof(ap));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_attn_s1, Nkv, 2u, B, 128u, 1u, 1u, as1bufs, 19u, &ap, sizeof(ap));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_attn_cb, Nq, T, B, Hd, 1u, 1u, acbbufs, 3u, &ap, sizeof(ap));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_pcn_i4, ceil_u(H, 16u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, pcno_b, 8u, &pcn_o, sizeof(pcn_o));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_ln_kp_i8, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb8, 8u, &kpp_ss, sizeof(kpp_ss));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_sw_slim, ceil_u(I, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, swb, 4u, &swp, sizeof(swp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_pcn_i4, ceil_u(H, 16u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, pcnd_b, 8u, &pcn_d, sizeof(pcn_d));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_fnorm_pk, ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, fnb, 4u, &fnp, sizeof(fnp));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_h_i4, ceil_u(V32k, 64u), ceil_u(M_prop, 16u), 1u, 128u, 1u, 1u, hpb, 4u, &hp_l, sizeof(hp_l));
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        stream->dispatch_threadgroups(pl_top16, 16u, M_prop, 1u, 256u, 1u, 1u, t16b, 6u, &t16p, sizeof(t16p));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        // Check B=16 attn_fused_nax_q16 parity vs s1_nax + combine_batch AND all 128 counters reset to 0!
        float max_attn_diff = 0.0f;
        for (uint32_t i = 0; i < M_tot * Qdim; ++i) {
            const float f0 = bf16_u16_to_f32(static_cast<const uint16_t*>(b_ao_f.host_ptr)[i]);
            const float f1 = bf16_u16_to_f32(static_cast<const uint16_t*>(b_ao_r.host_ptr)[i]);
            CHECK(std::isfinite(f0) && std::isfinite(f1));
            max_attn_diff = std::max(max_attn_diff, std::fabs(f0 - f1));
        }
        CHECK(max_attn_diff < 1e-2f);
        for (uint32_t c = 0; c < 128u; ++c) {
            CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[c] == 0u);
        }
        // Check all M_prop=16 rows produced finite normed outputs and valid top-16 candidates!
        for (uint32_t i = 0; i < M_prop * H; ++i) {
            CHECK(std::isfinite(bf16_u16_to_f32(static_cast<const uint16_t*>(b_hfin.host_ptr)[i])));
        }
        for (uint32_t m = 0; m < M_prop; ++m) {
            const auto* ci = static_cast<const int32_t*>(b_cids.host_ptr) + size_t(m) * 16u;
            const auto* cv = static_cast<const float*>(b_cbase.host_ptr) + size_t(m) * 16u;
            CHECK(ci[0] >= 0 && uint32_t(ci[0]) < V32k && std::isfinite(cv[0]));
            for (uint32_t j = 1u; j < 16u; ++j) CHECK(cv[j - 1u] >= cv[j] - 1e-5f);
        }

        // Verify dflash_candidate_select_probs_batch (B=16 heterogeneous T/seed/pos/eos) BIT-EXACT vs 16 solo calls!
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t j = 0; j < 16u; ++j) {
                static_cast<int32_t*>(b_cids.host_ptr)[b * 16u + j] = (j == 0u && (b % 4u == 1u)) ? int32_t(kTokEos) : int32_t(100u + b * 17u + j);
                static_cast<float*>(b_cbase.host_ptr)[b * 16u + j]  = 4.0f - 0.35f * float(j) + 0.05f * float(b % 5u);
            }
            for (uint32_t k = 0; k < Rank; ++k) {
                static_cast<float*>(b_hp.host_ptr)[b * Rank + k] = 0.02f * float(int((b * 13u + k * 7u) % 11u) - 5);
            }
        }
        for (uint32_t i = 0; i < Vcb * Rank; ++i) {
            static_cast<uint16_t*>(b_pcb.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 3u) % 9u) - 4));
            static_cast<uint16_t*>(b_scb.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 5u) % 9u) - 4));
        }

        DfSelBatP sbp{};
        sbp.K_draft = Kd; sbp.top_k = 16u; sbp.rank = Rank; sbp.batch_count = B; sbp.out_stride = 4u;
        sbp.eos_token_id = int32_t(kTokEos); sbp.ignore_eos_mask = 0xAAAAu; sbp.min_draft_k = 1u;
        sbp.vocab_cb = Vcb; sbp.softcap = 30.0f; sbp.step_tau = 0.0f; sbp.cum_cut = 0.0f;
        static constexpr float kStreamTemps[4] = {0.0f, 0.7f, 1.0f, 1.2f};
        for (uint32_t b = 0; b < B; ++b) {
            const uint64_t sd = 0xABCDEF0123450000ULL + uint64_t(b) * 977ULL;
            sbp.anchor_pos[b]  = 50u + b * 11u;
            sbp.stream_temp[b] = kStreamTemps[b % 4u];
            sbp.seed_lo[b]     = uint32_t(sd & 0xFFFFFFFFu);
            sbp.seed_hi[b]     = uint32_t(sd >> 32u);
        }
        const BufferView sbb[10] = {
            b_cids.view(), b_cbase.view(), b_hp.view(), b_pcb.view(), b_scb.view(),
            b_anc_id.view(), b_oids_b.view(), b_oprb_b.view(), b_ok_b.view(), b_ocp_b.view(),
        };
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sel_bat, B, 1u, 1u, 256u, 1u, 1u, sbb, 10u, &sbp, sizeof(sbp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        for (uint32_t b = 0; b < B; ++b) {
            DfSelP ssp{};
            ssp.K_draft = Kd; ssp.top_k = 16u; ssp.rank = Rank;
            ssp.anchor_pos = sbp.anchor_pos[b]; ssp.seed_lo = sbp.seed_lo[b]; ssp.seed_hi = sbp.seed_hi[b];
            ssp.eos_token_id = int32_t(kTokEos); ssp.ignore_eos = (sbp.ignore_eos_mask >> b) & 1u;
            ssp.softcap = 30.0f; ssp.temperature = sbp.stream_temp[b];
            ssp.batch_count = 1u; ssp.out_stride = 4u; ssp.min_draft_k = 1u; ssp.vocab_cb = Vcb;
            const BufferView ssb[10] = {
                b_cids.view().slice(uint64_t(b) * 16u * sizeof(int32_t), 16u * sizeof(int32_t)),
                b_cbase.view().slice(uint64_t(b) * 16u * sizeof(float), 16u * sizeof(float)),
                b_hp.view().slice(uint64_t(b) * Rank * sizeof(float), Rank * sizeof(float)),
                b_pcb.view(), b_scb.view(),
                b_anc_id.view().slice(uint64_t(b) * sizeof(int32_t), sizeof(int32_t)),
                b_oids_s.view(), b_oprb_s.view(), b_ok_s.view(), b_ocp_s.view(),
            };
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_sel_solo, 1u, 1u, 1u, 256u, 1u, 1u, ssb, 10u, &ssp, sizeof(ssp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            CHECK(static_cast<const int32_t*>(b_oids_b.host_ptr)[b * 4u] == static_cast<const int32_t*>(b_oids_s.host_ptr)[0]);
            CHECK(static_cast<const float*>(b_oprb_b.host_ptr)[b * 4u]   == static_cast<const float*>(b_oprb_s.host_ptr)[0]);
            CHECK(static_cast<const uint32_t*>(b_ok_b.host_ptr)[b]       == static_cast<const uint32_t*>(b_ok_s.host_ptr)[0]);
            for (uint32_t j = 0; j < 16u; ++j) {
                CHECK(static_cast<const float*>(b_ocp_b.host_ptr)[b * 16u + j] == static_cast<const float*>(b_ocp_s.host_ptr)[j]);
            }
        }

        // Time full 5-layer B=16, K=1 (M_tot=32, M_prop=16) DFlash2 body + 32K head + top16 + selector!
        double b16_draft_us = 0.0;
        for (int it = 0; it <= 5; ++it) {
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_build_ln, M_tot, 1u, 1u, 256u, 1u, 1u, bib, 5u, &bip, sizeof(bip));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            for (uint32_t l = 0; l < 5u; ++l) {
                stream->dispatch_threadgroups(pl_ln_kp_i4, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb4, 8u, (l == 0u) ? &kpp : &kpp_ss, sizeof(kpp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_lin_i4, ceil_u(Qdim + 2u * KVdim, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, qkvb, 5u, &qkvp, sizeof(qkvp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_rope_b, Nq + 2u * Nkv, T, B, Hd, 1u, 1u, rbufs, 20u, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_attn_fq16, Nkv, 2u, B, 128u, 1u, 1u, afbufs, 21u, &ap, sizeof(ap));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_pcn_i4, ceil_u(H, 16u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, pcno_b, 8u, &pcn_o, sizeof(pcn_o));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ln_kp_i8, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb8, 8u, &kpp_ss, sizeof(kpp_ss));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_sw_slim, ceil_u(I, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, swb, 4u, &swp, sizeof(swp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_pcn_i4, ceil_u(H, 16u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, pcnd_b, 8u, &pcn_d, sizeof(pcn_d));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            stream->dispatch_threadgroups(pl_fnorm_pk, ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, fnb, 4u, &fnp, sizeof(fnp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_h_i4, ceil_u(V32k, 64u), ceil_u(M_prop, 16u), 1u, 128u, 1u, 1u, hpb, 4u, &hp_l, sizeof(hp_l));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_top16, 16u, M_prop, 1u, 256u, 1u, 1u, t16b, 6u, &t16p, sizeof(t16p));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_sel_bat, B, 1u, 1u, 256u, 1u, 1u, sbb, 10u, &sbp, sizeof(sbp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            if (it > 0) b16_draft_us += stream->last_gpu_duration_us();
        }
        b16_draft_us /= 5.0;
        std::printf("  [V050.1b] B=16 K=1 (M=32, M_prop=16) DFlash2 body+attn_q16(diff=%.4f, ctr=0)+cand_select_batch bit-exact | full 5L+32K draft=%.1f us (%.1f us/stream)\n",
                    max_attn_diff, b16_draft_us, b16_draft_us / 16.0);
    }

    // ------------------------------------------------------------------------
    // [V050.2] Zero-Bias Batched Mode B:
    //   [V050.2a] B=4 Heterogeneous (T=0 / T=0.8 / T=1.0 / T=0.9+top_k=4+min_p=0.05) N=4096 GPU MC chi2 + Solo Parity
    //   [V050.2b] B=16, K=1, R=32 Batched Verify (T=1.0 + Mixed T=0 + Per-Stream/Per-Row EOS + Deterministic Repeat)
    // ------------------------------------------------------------------------
    {
        GpuSampler sampler;
        CHECK(sampler.init(*dev).ok()); // default max_verify_rows = 64!
        CHECK(sampler.max_verify_rows() == 64u);
        CHECK(sampler.has_verify_mode_b_batch());

        MetalPipeline pl_sel_bat;
        CHECK(dev->get_pipeline("dflash_candidate_select_probs_batch", &pl_sel_bat).ok());

        struct DfSelBatP {
            uint32_t K_draft, top_k, rank, batch_count, out_stride;
            int32_t  eos_token_id; uint32_t ignore_eos_mask, min_draft_k, vocab_cb;
            float    softcap, step_tau, cum_cut;
            uint32_t anchor_pos[16];
            float    stream_temp[16];
            uint32_t seed_lo[16];
            uint32_t seed_hi[16];
        };

        constexpr uint32_t kV = kVocabSizeReal; // 200058
        constexpr uint32_t kB4 = 4u, kK4 = 2u, kR4 = kB4 * (kK4 + 1u); // R=12
        constexpr uint32_t kRank = 256u;

        // 8 active tokens per stream inside full 200K vocab!
        static constexpr int32_t kToks[8] = {101, 102, 103, 104, 105, 106, 107, 108};
        // Raw target logits (before softcap-30) intentionally mismatched from draft logits to force ~40% rejection!
        static constexpr double kTargetRaw[8] = {1.10, 1.55, 0.70, 0.35, -0.10, -0.45, -0.85, -1.25};
        // Draft puts mass on first 6 tokens with inverted preference (101 over-drafted, 102 under-drafted, 107-108 absent!)
        static constexpr double kDraftRaw[6]  = {1.90, 0.30, 0.90, 0.15, 0.40, -0.60};
        static constexpr float  kTemps4[4]    = {0.0f, 0.8f, 1.0f, 0.9f};

        auto softcap30 = [](double x) -> double { return 30.0 * std::tanh(x / 30.0); };
        double p_exp[4][8]{};
        for (uint32_t b = 1u; b < 4u; ++b) {
            double mx = -1e30;
            for (int t = 0; t < 8; ++t) mx = std::max(mx, softcap30(kTargetRaw[t]) / double(kTemps4[b]));
            double sum = 0.0;
            for (int t = 0; t < 8; ++t) {
                p_exp[b][t] = std::exp(softcap30(kTargetRaw[t]) / double(kTemps4[b]) - mx);
                sum += p_exp[b][t];
            }
            for (int t = 0; t < 8; ++t) p_exp[b][t] /= sum;
            if (b == 3u) {
                // Stream 3: top_k=4 + min_p=0.05 -> keeps top 4 tokens ({102,101,103,104}), renormalized!
                const double thr = 0.05 * p_exp[b][1]; // max prob is tok 102 (idx 1)
                double s3 = 0.0;
                for (int t = 0; t < 8; ++t) {
                    if (t >= 4 || p_exp[b][t] < thr) p_exp[b][t] = 0.0;
                    s3 += p_exp[b][t];
                }
                for (int t = 0; t < 8; ++t) p_exp[b][t] /= s3;
            }
        }

        MetalBuffer b_lg4, b_cids, b_cbase, b_hp, b_pcb, b_scb, b_anc;
        MetalBuffer b_dids_out, b_dprb_out, b_dk_out, b_cprb_out;
        MetalBuffer b_flat_dids, b_flat_dprb, b_fb4, b_fb_solo;
        CHECK(dev->alloc_shared(uint64_t(kR4) * kV * sizeof(float), 128ULL, &b_lg4).ok());
        CHECK(dev->alloc_shared(uint64_t(kB4 * kK4) * 16u * sizeof(int32_t), 128ULL, &b_cids).ok());
        CHECK(dev->alloc_shared(uint64_t(kB4 * kK4) * 16u * sizeof(float), 128ULL, &b_cbase).ok());
        CHECK(dev->alloc_shared(uint64_t(kB4 * kK4) * kRank * sizeof(float), 128ULL, &b_hp).ok());
        CHECK(dev->alloc_shared(512ULL * kRank * 2ULL, 128ULL, &b_pcb).ok());
        CHECK(dev->alloc_shared(512ULL * kRank * 2ULL, 128ULL, &b_scb).ok());
        CHECK(dev->alloc_shared(16ULL * sizeof(int32_t), 128ULL, &b_anc).ok());
        CHECK(dev->alloc_shared(uint64_t(kB4) * kK4 * sizeof(int32_t), 128ULL, &b_dids_out).ok());
        CHECK(dev->alloc_shared(uint64_t(kB4) * kK4 * sizeof(float), 128ULL, &b_dprb_out).ok());
        CHECK(dev->alloc_shared(uint64_t(kB4) * sizeof(uint32_t), 128ULL, &b_dk_out).ok());
        CHECK(dev->alloc_shared(uint64_t(kB4 * kK4) * 16u * sizeof(float), 128ULL, &b_cprb_out).ok());
        CHECK(dev->alloc_shared(32ULL * sizeof(int32_t), 128ULL, &b_flat_dids).ok());
        CHECK(dev->alloc_shared(32ULL * sizeof(float), 128ULL, &b_flat_dprb).ok());
        CHECK(dev->alloc_shared(64ULL * kB4 * sizeof(TokenFeedbackSlot), 128ULL, &b_fb4).ok());
        CHECK(dev->alloc_shared(kB4 * sizeof(TokenFeedbackSlot), 128ULL, &b_fb_solo).ok());

        std::memset(b_hp.host_ptr, 0, b_hp.size);
        std::memset(b_pcb.host_ptr, 0, b_pcb.size);
        std::memset(b_scb.host_ptr, 0, b_scb.size);
        std::memset(b_anc.host_ptr, 0, b_anc.size);
        auto* lg4 = static_cast<float*>(b_lg4.host_ptr);
        std::fill(lg4, lg4 + size_t(kR4) * kV, -1e4f);
        for (uint32_t r = 0; r < kR4; ++r) {
            for (int t = 0; t < 8; ++t) lg4[size_t(r) * kV + uint32_t(kToks[t])] = float(kTargetRaw[t]);
        }
        auto* ci4 = static_cast<int32_t*>(b_cids.host_ptr);
        auto* cb4 = static_cast<float*>(b_cbase.host_ptr);
        for (uint32_t m = 0; m < kB4 * kK4; ++m) {
            for (uint32_t j = 0; j < 16u; ++j) {
                ci4[m * 16u + j] = (j < 6u) ? kToks[j] : -1;
                cb4[m * 16u + j] = (j < 6u) ? float(kDraftRaw[j]) : -1e4f;
            }
        }

        // First: verify 100% BIT-EXACT parity vs solo encode_sample_or_verify_mode_b across all 4 heterogeneous streams!
        {
            const uint64_t seed0 = 0x13579BDF2468ACE0ULL;
            DfSelBatP sbp{};
            sbp.K_draft = kK4; sbp.top_k = 16u; sbp.rank = kRank; sbp.batch_count = kB4; sbp.out_stride = kK4;
            sbp.eos_token_id = int32_t(kTokEos); sbp.ignore_eos_mask = 0xFu; sbp.min_draft_k = kK4;
            sbp.vocab_cb = 512u; sbp.softcap = 30.0f;
            for (uint32_t b = 0; b < kB4; ++b) {
                const uint64_t sd = seed0 + b * 101ULL;
                sbp.anchor_pos[b] = 100u + b * 10u; sbp.stream_temp[b] = kTemps4[b];
                sbp.seed_lo[b] = uint32_t(sd & 0xFFFFFFFFu); sbp.seed_hi[b] = uint32_t(sd >> 32u);
            }
            const BufferView sb[10] = {
                b_cids.view(), b_cbase.view(), b_hp.view(), b_pcb.view(), b_scb.view(), b_anc.view(),
                b_dids_out.view(), b_dprb_out.view(), b_dk_out.view(), b_cprb_out.view(),
            };
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_sel_bat, kB4, 1u, 1u, 256u, 1u, 1u, sb, 10u, &sbp, sizeof(sbp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            auto* fd = static_cast<int32_t*>(b_flat_dids.host_ptr);
            auto* fp = static_cast<float*>(b_flat_dprb.host_ptr);
            std::fill(fd, fd + 32, -1); std::fill(fp, fp + 32, 1.0f);
            BatchedModeBStreamParams bsp[4]{};
            for (uint32_t b = 0; b < kB4; ++b) {
                const uint32_t ro = b * (kK4 + 1u);
                for (uint32_t j = 0; j < kK4; ++j) {
                    fd[ro + j] = static_cast<const int32_t*>(b_dids_out.host_ptr)[b * kK4 + j];
                    fp[ro + j] = static_cast<const float*>(b_dprb_out.host_ptr)[b * kK4 + j];
                }
                bsp[b].row_offset   = ro;
                bsp[b].row_count    = kK4 + 1u;
                bsp[b].pos0         = sbp.anchor_pos[b];
                bsp[b].cand_row_off = b * kK4;
                bsp[b].temperature  = kTemps4[b];
                bsp[b].top_k        = (b == 3u) ? 4 : 0;
                bsp[b].min_p        = (b == 3u) ? 0.05f : 0.0f;
                bsp[b].philox_seed  = seed0 + b * 101ULL;
                bsp[b].ignore_eos   = true;
            }
            CHECK(stream->begin_frame().ok());
            sampler.encode_batched_mode_b_verify(
                *stream, b_lg4.view(), kR4, kB4, bsp, 30.0f, 0u,
                b_flat_dids.view(), b_flat_dprb.view(), b_cids.view(), b_cprb_out.view(), 16u,
                b_fb4.view().slice(0u, kB4 * sizeof(TokenFeedbackSlot)));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            for (uint32_t b = 0; b < kB4; ++b) {
                SamplerDispatch sd{};
                sd.logits            = b_lg4.view().slice(uint64_t(bsp[b].row_offset) * kV * sizeof(float), uint64_t(kK4 + 1u) * kV * sizeof(float));
                sd.draft_ids         = b_flat_dids.view().slice(uint64_t(bsp[b].row_offset) * sizeof(int32_t), uint64_t(kK4 + 1u) * sizeof(int32_t));
                sd.draft_probs       = b_flat_dprb.view().slice(uint64_t(bsp[b].row_offset) * sizeof(float), uint64_t(kK4 + 1u) * sizeof(float));
                sd.out_feedback_slot = b_fb_solo.view().slice(uint64_t(b) * sizeof(TokenFeedbackSlot), sizeof(TokenFeedbackSlot));
                sd.num_rows          = kK4 + 1u;
                sd.pos0              = bsp[b].pos0;
                sd.temperature       = bsp[b].temperature;
                sd.top_k             = bsp[b].top_k;
                sd.min_p             = bsp[b].min_p;
                sd.softcap           = 30.0f;
                sd.philox_seed       = bsp[b].philox_seed;
                sd.ignore_eos        = true;
                sd.is_verify_step    = true;
                sampler.encode_sample_or_verify_mode_b(*stream, sd, 0u, b_cids.view(), b_cprb_out.view(), 16u, b * kK4);
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* fb_bat = static_cast<const TokenFeedbackSlot*>(b_fb4.host_ptr);
            const auto* fb_sol = static_cast<const TokenFeedbackSlot*>(b_fb_solo.host_ptr);
            for (uint32_t b = 0; b < kB4; ++b) {
                CHECK(fb_bat[b].num_emitted == fb_sol[b].num_emitted);
                for (uint32_t i = 0; i < fb_bat[b].num_emitted; ++i) {
                    CHECK(fb_bat[b].token_ids[i] == fb_sol[b].token_ids[i]);
                }
            }
        }

        // Now run N = 4096 GPU MC trials (64 commits x 64 trials/commit) across all 4 heterogeneous streams!
        // Use per-trial draft_ids/cand_probs slices so all 64 trials per commit run in 1 single CB!
        constexpr uint32_t kMcBatch = 64u, kMcCommits = 64u, kMcTrials = kMcBatch * kMcCommits;
        MetalBuffer b_mc_dids, b_mc_dprb, b_mc_dk, b_mc_cprb, b_mc_fd, b_mc_fp;
        CHECK(dev->alloc_shared(uint64_t(kMcBatch) * kB4 * kK4 * sizeof(int32_t), 128ULL, &b_mc_dids).ok());
        CHECK(dev->alloc_shared(uint64_t(kMcBatch) * kB4 * kK4 * sizeof(float), 128ULL, &b_mc_dprb).ok());
        CHECK(dev->alloc_shared(uint64_t(kMcBatch) * kB4 * sizeof(uint32_t), 128ULL, &b_mc_dk).ok());
        CHECK(dev->alloc_shared(uint64_t(kMcBatch) * kB4 * kK4 * 16u * sizeof(float), 128ULL, &b_mc_cprb).ok());
        CHECK(dev->alloc_shared(uint64_t(kMcBatch) * kR4 * sizeof(int32_t), 128ULL, &b_mc_fd).ok());
        CHECK(dev->alloc_shared(uint64_t(kMcBatch) * kR4 * sizeof(float), 128ULL, &b_mc_fp).ok());

        uint64_t counts[4][8]{};
        uint64_t tot_acc[4]{};
        for (uint32_t cb = 0; cb < kMcCommits; ++cb) {
            CHECK(stream->begin_frame().ok());
            for (uint32_t k = 0; k < kMcBatch; ++k) {
                const uint64_t base_sd = 0x517CC1B727220A95ULL + uint64_t(cb * kMcBatch + k) * 31ULL;
                DfSelBatP sbp{};
                sbp.K_draft = kK4; sbp.top_k = 16u; sbp.rank = kRank; sbp.batch_count = kB4; sbp.out_stride = kK4;
                sbp.eos_token_id = int32_t(kTokEos); sbp.ignore_eos_mask = 0xFu; sbp.min_draft_k = kK4;
                sbp.vocab_cb = 512u; sbp.softcap = 30.0f;
                for (uint32_t b = 0; b < kB4; ++b) {
                    const uint64_t sd = base_sd + b * 7ULL;
                    sbp.anchor_pos[b] = 200u + b * 17u; sbp.stream_temp[b] = kTemps4[b];
                    sbp.seed_lo[b] = uint32_t(sd & 0xFFFFFFFFu); sbp.seed_hi[b] = uint32_t(sd >> 32u);
                }
                const BufferView sb[10] = {
                    b_cids.view(), b_cbase.view(), b_hp.view(), b_pcb.view(), b_scb.view(), b_anc.view(),
                    b_mc_dids.view().slice(uint64_t(k) * kB4 * kK4 * sizeof(int32_t), kB4 * kK4 * sizeof(int32_t)),
                    b_mc_dprb.view().slice(uint64_t(k) * kB4 * kK4 * sizeof(float),   kB4 * kK4 * sizeof(float)),
                    b_mc_dk.view().slice(uint64_t(k) * kB4 * sizeof(uint32_t),        kB4 * sizeof(uint32_t)),
                    b_mc_cprb.view().slice(uint64_t(k) * kB4 * kK4 * 16u * sizeof(float), kB4 * kK4 * 16u * sizeof(float)),
                };
                stream->dispatch_threadgroups(pl_sel_bat, kB4, 1u, 1u, 256u, 1u, 1u, sb, 10u, &sbp, sizeof(sbp));
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            // Unpack [kMcBatch, B, K] -> aligned [kMcBatch, R4] and run 64 batched Mode B verifies in 1 CB!
            const auto* md = static_cast<const int32_t*>(b_mc_dids.host_ptr);
            const auto* mp = static_cast<const float*>(b_mc_dprb.host_ptr);
            auto*       fd = static_cast<int32_t*>(b_mc_fd.host_ptr);
            auto*       fp = static_cast<float*>(b_mc_fp.host_ptr);
            for (uint32_t k = 0; k < kMcBatch; ++k) {
                for (uint32_t b = 0; b < kB4; ++b) {
                    const uint32_t ro = k * kR4 + b * (kK4 + 1u);
                    for (uint32_t j = 0; j < kK4; ++j) {
                        fd[ro + j] = md[(k * kB4 + b) * kK4 + j];
                        fp[ro + j] = mp[(k * kB4 + b) * kK4 + j];
                    }
                    fd[ro + kK4] = -1;
                    fp[ro + kK4] = 1.0f;
                }
            }
            CHECK(stream->begin_frame().ok());
            for (uint32_t k = 0; k < kMcBatch; ++k) {
                const uint64_t base_sd = 0x517CC1B727220A95ULL + uint64_t(cb * kMcBatch + k) * 31ULL;
                BatchedModeBStreamParams bsp[4]{};
                for (uint32_t b = 0; b < kB4; ++b) {
                    bsp[b].row_offset   = b * (kK4 + 1u);
                    bsp[b].row_count    = kK4 + 1u;
                    bsp[b].pos0         = 200u + b * 17u;
                    bsp[b].cand_row_off = b * kK4;
                    bsp[b].temperature  = kTemps4[b];
                    bsp[b].top_k        = (b == 3u) ? 4 : 0;
                    bsp[b].min_p        = (b == 3u) ? 0.05f : 0.0f;
                    bsp[b].philox_seed  = base_sd + b * 7ULL;
                    bsp[b].ignore_eos   = true;
                }
                sampler.encode_batched_mode_b_verify(
                    *stream, b_lg4.view(), kR4, kB4, bsp, 30.0f, 0u,
                    b_mc_fd.view().slice(uint64_t(k) * kR4 * sizeof(int32_t), kR4 * sizeof(int32_t)),
                    b_mc_fp.view().slice(uint64_t(k) * kR4 * sizeof(float),   kR4 * sizeof(float)),
                    b_cids.view(),
                    b_mc_cprb.view().slice(uint64_t(k) * kB4 * kK4 * 16u * sizeof(float), kB4 * kK4 * 16u * sizeof(float)),
                    16u,
                    b_fb4.view().slice(uint64_t(k) * kB4 * sizeof(TokenFeedbackSlot), kB4 * sizeof(TokenFeedbackSlot)));
                if (k + 1u < kMcBatch) stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* outs = static_cast<const TokenFeedbackSlot*>(b_fb4.host_ptr);
            for (uint32_t k = 0; k < kMcBatch; ++k) {
                for (uint32_t b = 0; b < kB4; ++b) {
                    const TokenFeedbackSlot& sl = outs[k * kB4 + b];
                    CHECK(sl.num_emitted >= 1u && sl.num_emitted <= kK4 + 1u);
                    tot_acc[b] += (sl.num_emitted - 1u);
                    int hit = -1;
                    for (int t = 0; t < 8; ++t) if (sl.token_ids[0] == kToks[t]) hit = t;
                    CHECK(hit >= 0);
                    counts[b][hit]++;
                }
            }
        }

        // Stream 0 (T=0.0): 100% greedy match on argmax token 102 (index 1)!
        CHECK(counts[0][1] == kMcTrials);
        double chi2_b[4]{}, maxd_b[4]{};
        for (uint32_t b = 1u; b < 4u; ++b) {
            for (int t = 0; t < 8; ++t) {
                if (p_exp[b][t] == 0.0) {
                    CHECK(counts[b][t] == 0u);
                    continue;
                }
                const double emp = double(counts[b][t]) / double(kMcTrials);
                const double ex  = p_exp[b][t] * double(kMcTrials);
                maxd_b[b] = std::max(maxd_b[b], std::fabs(emp - p_exp[b][t]));
                chi2_b[b] += (double(counts[b][t]) - ex) * (double(counts[b][t]) - ex) / ex;
            }
        }
        std::printf("  [V050.2a] B=4 Hetero Mode B (N=%u GPU MC, solo=0-bit-diff): T=0 exact=4096/4096 | "
                    "T=0.8 chi2=%.2f(df=7,maxd=%.4f) | T=1.0 chi2=%.2f(df=7,maxd=%.4f) | "
                    "T=0.9+k4+minp chi2=%.2f(df=3,maxd=%.4f,oob=0)\n",
                    kMcTrials, chi2_b[1], maxd_b[1], chi2_b[2], maxd_b[2], chi2_b[3], maxd_b[3]);
        CHECK(chi2_b[1] < 32.0 && maxd_b[1] < 0.025);
        CHECK(chi2_b[2] < 32.0 && maxd_b[2] < 0.025);
        CHECK(chi2_b[3] < 22.0 && maxd_b[3] < 0.025);
        CHECK(tot_acc[1] > 500u && tot_acc[2] > 500u); // nontrivial acceptance + rejection occurred!

        // [V050.2b] B=16, K=1, R=32 Batched Verify with T=1.0 + Per-Stream & Per-Row EOS Masking + Deterministic Repeatability!
        constexpr uint32_t kB16 = 16u, kR32 = 32u;
        MetalBuffer b_lg32, b_fd32, b_fp32, b_fb16_a, b_fb16_b, b_fb16_c;
        CHECK(dev->alloc_shared(uint64_t(kR32) * kV * sizeof(float), 128ULL, &b_lg32).ok());
        CHECK(dev->alloc_shared(uint64_t(kR32) * sizeof(int32_t), 128ULL, &b_fd32).ok());
        CHECK(dev->alloc_shared(uint64_t(kR32) * sizeof(float), 128ULL, &b_fp32).ok());
        CHECK(dev->alloc_shared(uint64_t(kB16) * sizeof(TokenFeedbackSlot), 128ULL, &b_fb16_a).ok());
        CHECK(dev->alloc_shared(uint64_t(kB16) * sizeof(TokenFeedbackSlot), 128ULL, &b_fb16_b).ok());
        CHECK(dev->alloc_shared(uint64_t(kB16) * sizeof(TokenFeedbackSlot), 128ULL, &b_fb16_c).ok());

        auto* lg32 = static_cast<float*>(b_lg32.host_ptr);
        std::fill(lg32, lg32 + size_t(kR32) * kV, -1e4f);
        auto* fd32 = static_cast<int32_t*>(b_fd32.host_ptr);
        auto* fp32 = static_cast<float*>(b_fp32.host_ptr);

        BatchedModeBStreamParams bsp16[kB16]{};
        uint32_t row_ig_mask = 0u;
        for (uint32_t b = 0; b < kB16; ++b) {
            const uint32_t r0 = b * 2u, r1 = b * 2u + 1u;
            bsp16[b].row_offset   = r0;
            bsp16[b].row_count    = 2u;
            bsp16[b].pos0         = 300u + b * 13u;
            bsp16[b].cand_row_off = UINT32_MAX; // exercise flat_draft_probs path (S == 0)!
            bsp16[b].philox_seed  = 0xF00DCAFE12340000ULL + uint64_t(b) * 991ULL;

            if (b < 4u) {
                // Streams 0..3: T=1.0, ignore_eos=true, EOS logit huge, draft=EOS -> MUST reject EOS and emit 500+b!
                bsp16[b].temperature = 1.0f;
                bsp16[b].ignore_eos  = true;
                lg32[size_t(r0) * kV + kTokEos]   = 25.0f;
                lg32[size_t(r0) * kV + 500u + b]  = 8.0f;
                lg32[size_t(r1) * kV + kTokEos]   = 25.0f;
                lg32[size_t(r1) * kV + 520u + b]  = 8.0f;
                fd32[r0] = int32_t(kTokEos); fp32[r0] = 0.9f;
            } else if (b < 8u) {
                // Streams 4..7: T=1.0, ignore_eos=false, row_ignore_eos_mask bit r0 SET, r1 CLEAR!
                // Row 0 masks EOS -> accepts 600+b; Row 1 allows EOS -> emits EOS bonus & sets eos_hit!
                bsp16[b].temperature = 1.0f;
                bsp16[b].ignore_eos  = false;
                row_ig_mask |= (1u << r0);
                lg32[size_t(r0) * kV + kTokEos]   = 25.0f;
                lg32[size_t(r0) * kV + 600u + b]  = 8.0f;
                lg32[size_t(r1) * kV + kTokEos]   = 25.0f;
                lg32[size_t(r1) * kV + 620u + b]  = 1.0f;
                fd32[r0] = int32_t(600u + b); fp32[r0] = 0.95f;
            } else if (b < 12u) {
                // Streams 8..11: T=1.0, ignore_eos=false, row_ig clear -> row 0 emits EOS and stops at num_emitted==1!
                bsp16[b].temperature = 1.0f;
                bsp16[b].ignore_eos  = false;
                lg32[size_t(r0) * kV + kTokEos]   = 25.0f;
                lg32[size_t(r0) * kV + 700u + b]  = 1.0f;
                lg32[size_t(r1) * kV + 720u + b]  = 8.0f;
                fd32[r0] = int32_t(kTokEos); fp32[r0] = 0.99f;
            } else {
                // Streams 12..13: T=0 greedy; Streams 14..15: T=1.0 uniform over 8 tokens (tests deterministic seed!)
                bsp16[b].temperature = (b < 14u) ? 0.0f : 1.0f;
                bsp16[b].ignore_eos  = true;
                for (int t = 0; t < 8; ++t) {
                    const float lv = (b < 14u) ? ((t == int(b - 12u)) ? 10.0f : 1.0f) : 2.0f;
                    lg32[size_t(r0) * kV + uint32_t(800 + t)] = lv;
                    lg32[size_t(r1) * kV + uint32_t(820 + t)] = lv;
                }
                fd32[r0] = int32_t(800 + int(b - 12u)); fp32[r0] = 0.5f;
            }
            fd32[r1] = -1; fp32[r1] = 1.0f;
        }

        // Run A & Run B (identical seeds -> bit-identical), Run C (mutated seeds on streams 14, 15)
        CHECK(stream->begin_frame().ok());
        sampler.encode_batched_mode_b_verify(
            *stream, b_lg32.view(), kR32, kB16, bsp16, 30.0f, row_ig_mask,
            b_fd32.view(), b_fp32.view(), BufferView{}, BufferView{}, 0u, b_fb16_a.view());
        stream->stage_barrier(StageBarrier::DispatchToDispatch);
        sampler.encode_batched_mode_b_verify(
            *stream, b_lg32.view(), kR32, kB16, bsp16, 30.0f, row_ig_mask,
            b_fd32.view(), b_fp32.view(), BufferView{}, BufferView{}, 0u, b_fb16_b.view());
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const double verify_r32_us = stream->last_gpu_duration_us() * 0.5;
        const auto* fa = static_cast<const TokenFeedbackSlot*>(b_fb16_a.host_ptr);
        const auto* fb = static_cast<const TokenFeedbackSlot*>(b_fb16_b.host_ptr);
        CHECK(std::memcmp(fa, fb, kB16 * sizeof(TokenFeedbackSlot)) == 0);

        for (uint32_t b = 0; b < kB16; ++b) {
            if (b < 4u) {
                CHECK(fa[b].num_emitted == 1u);
                CHECK(fa[b].token_ids[0] == int32_t(500u + b));
                CHECK((fa[b].flags & 1u) == 0u);
            } else if (b < 8u) {
                CHECK(fa[b].num_emitted == 2u);
                CHECK(fa[b].token_ids[0] == int32_t(600u + b));
                CHECK(fa[b].token_ids[1] == int32_t(kTokEos));
                CHECK((fa[b].flags & 1u) == 1u);
            } else if (b < 12u) {
                CHECK(fa[b].num_emitted == 1u);
                CHECK(fa[b].token_ids[0] == int32_t(kTokEos));
                CHECK((fa[b].flags & 1u) == 1u);
            } else if (b < 14u) {
                CHECK(fa[b].num_emitted == 2u);
                CHECK(fa[b].token_ids[0] == int32_t(800u + (b - 12u)));
                CHECK(fa[b].token_ids[1] == int32_t(820u + (b - 12u)));
                CHECK((fa[b].flags & 1u) == 0u);
            } else {
                CHECK(fa[b].num_emitted >= 1u && fa[b].num_emitted <= 2u);
                CHECK(fa[b].token_ids[0] >= 800 && fa[b].token_ids[0] < 808);
            }
        }
        // Mutate seeds on streams 14, 15 and confirm greedy streams 12, 13 remain bit-identical
        bsp16[14].philox_seed ^= 0x9999888877776666ULL;
        bsp16[15].philox_seed ^= 0x1111222233334444ULL;
        CHECK(stream->begin_frame().ok());
        sampler.encode_batched_mode_b_verify(
            *stream, b_lg32.view(), kR32, kB16, bsp16, 30.0f, row_ig_mask,
            b_fd32.view(), b_fp32.view(), BufferView{}, BufferView{}, 0u, b_fb16_c.view());
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());
        const auto* fc = static_cast<const TokenFeedbackSlot*>(b_fb16_c.host_ptr);
        for (uint32_t b = 0; b < 14u; ++b) {
            CHECK(std::memcmp(&fa[b], &fc[b], sizeof(TokenFeedbackSlot)) == 0);
        }
        std::printf("  [V050.2b] B=16 K=1 R=32 batched Mode B + EOS masking (stream+row) + deterministic seed 100%% exact | verify=%.1f us\n",
                    verify_r32_us);
    }

    // ------------------------------------------------------------------------
    // [V050.3] DFlash2 32K-Shortlist Head Quick A/B Check:
    //          FP8 (75.5 MB) vs INT4_G128 (37.7 MB) vs INT4_G128_2x64 at M=7, 16, 32 (Paired ABBA!)
    // ------------------------------------------------------------------------
    {
        struct QFp8P    { uint32_t N, K, scale_stride; float scalar_scale; };
        struct Fp8UnemP { uint32_t M, N, K, out_f32, scale_stride, pad0; float scalar_scale; uint32_t pad1; };
        struct LinP     { uint32_t M, N, K, has_scales, out_f32, add_residual, row_offset_w, pad0; };

        MetalPipeline pl_q128, pl_fp8, pl_i4_128, pl_i4_2x64;
        CHECK(dev->get_pipeline("dflash_quantize_fp8_to_int4_g128_h", &pl_q128).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax", &pl_fp8).ok());
        CHECK(dev->get_pipeline("dflash_head_int4_dma_g128_h", &pl_i4_128).ok());
        const bool has_2x64 = dev->get_pipeline("dflash_head_int4_dma_g128_2x64", &pl_i4_2x64).ok();

        constexpr uint32_t N = 32768u, K = 2304u, Mmax = 32u;
        MetalBuffer b_x, b_wfp8, b_fsc, b_wi4, b_isc, b_out_fp8, b_out_i4;
        CHECK(dev->alloc_shared(uint64_t(Mmax) * K * 2ULL, 128ULL, &b_x).ok());
        CHECK(dev->alloc_shared(uint64_t(N) * K, 128ULL, &b_wfp8).ok());
        CHECK(dev->alloc_shared(uint64_t(N) * sizeof(float), 128ULL, &b_fsc).ok());
        CHECK(dev->alloc_shared(uint64_t(N) * (K / 2u), 128ULL, &b_wi4).ok());
        CHECK(dev->alloc_shared(uint64_t(K / 128u) * N * 2ULL, 128ULL, &b_isc).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * N * 2ULL, 128ULL, &b_out_fp8).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * N * 2ULL, 128ULL, &b_out_i4).ok());

        std::mt19937 rng(0xD5A2050u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        auto* xp = static_cast<uint16_t*>(b_x.host_ptr);
        for (uint32_t i = 0; i < Mmax * K; ++i) xp[i] = f32_to_bf16_u16(nd(rng));
        static constexpr uint8_t kE4M3Pool[16] = {
            0x28u, 0x2Cu, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x44u,
            0xA8u, 0xACu, 0xB0u, 0xB4u, 0xB8u, 0xBCu, 0xC0u, 0xC4u,
        };
        auto* wp = static_cast<uint8_t*>(b_wfp8.host_ptr);
        uint32_t st_lcg = 0x12345678u;
        for (uint64_t i = 0; i < uint64_t(N) * K; ++i) {
            st_lcg = st_lcg * 1664525u + 1013904223u;
            wp[i]  = kE4M3Pool[(st_lcg >> 28) & 15u];
        }
        for (uint32_t r = 0; r < N; ++r) {
            static_cast<float*>(b_fsc.host_ptr)[r] = (0.04f + 0.01f * float(r % 7u)) / 256.0f;
        }

        // Quantize FP8 -> INT4_G128 on GPU
        QFp8P qp{N, K, 1u, 1.0f};
        const BufferView qb[4] = {b_wfp8.view(), b_fsc.view(), b_wi4.view(), b_isc.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_q128, ceil_u(N, 8u), K / 128u, 1u, 256u, 1u, 1u, qb, 4u, &qp, sizeof(qp));
        CHECK(stream->commit(&ev).ok());
        CHECK(stream->wait_event(ev).ok());

        const BufferView fp8_b[4] = {b_x.view(), b_wfp8.view(), b_fsc.view(), b_out_fp8.view()};
        const BufferView i4_b[4]  = {b_x.view(), b_wi4.view(),  b_isc.view(), b_out_i4.view()};

        auto time_arm = [&](auto&& encode_one, int reps) -> double {
            CHECK(stream->begin_frame().ok());
            for (int r = 0; r < reps; ++r) {
                encode_one();
                if (r + 1 < reps) stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            return stream->last_gpu_duration_us() / double(reps);
        };

        for (uint32_t M : {7u, 16u, 32u}) {
            Fp8UnemP fp{M, N, K, 0u, 1u, 0u, 1.0f, 0u};
            LinP     lp{M, N, K, 1u, 0u, 0u, 0u, 0u};
            auto run_fp8  = [&]() { stream->dispatch_threadgroups(pl_fp8, ceil_u(N, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, fp8_b, 4u, &fp, sizeof(fp)); };
            auto run_i4   = [&]() { stream->dispatch_threadgroups(pl_i4_128, ceil_u(N, 64u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, i4_b, 4u, &lp, sizeof(lp)); };
            auto run_2x64 = [&]() { stream->dispatch_threadgroups(pl_i4_2x64, ceil_u(N, 128u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, i4_b, 4u, &lp, sizeof(lp)); };

            // Accuracy check: FP8 vs INT4_G128
            CHECK(stream->begin_frame().ok());
            run_fp8();
            run_i4();
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* ofp8 = static_cast<const uint16_t*>(b_out_fp8.host_ptr);
            const auto* oi4  = static_cast<const uint16_t*>(b_out_i4.host_ptr);
            double sum_sq_e = 0.0, sum_sq_r = 0.0;
            float max_abs = 0.0f;
            uint32_t top1_hit = 0u;
            for (uint32_t r = 0; r < M; ++r) {
                uint32_t best_r = 0u, best_q = 0u;
                float vr_m = -1e30f, vq_m = -1e30f;
                for (uint32_t n = 0; n < N; ++n) {
                    const float vr = bf16_u16_to_f32(ofp8[size_t(r) * N + n]);
                    const float vq = bf16_u16_to_f32(oi4[size_t(r) * N + n]);
                    const float d  = vr - vq;
                    max_abs = std::max(max_abs, std::fabs(d));
                    sum_sq_e += double(d) * double(d);
                    sum_sq_r += double(vr) * double(vr);
                    if (vr > vr_m) { vr_m = vr; best_r = n; }
                    if (vq > vq_m) { vq_m = vq; best_q = n; }
                }
                if (best_r == best_q) ++top1_hit;
            }
            const double rel_l2 = std::sqrt(sum_sq_e / std::max(sum_sq_r, 1e-12));

            // Paired ABBA (6 cycles, drop cycle 0, 8 inner dispatches per arm)
            double us_fp8 = 0.0, us_i4 = 0.0, us_2x64 = 0.0;
            constexpr int kCycles = 6, kReps = 8;
            for (int c = 0; c < kCycles; ++c) {
                const double a0 = time_arm(run_fp8, kReps);
                const double b0 = time_arm(run_i4,  kReps);
                const double c0 = has_2x64 ? time_arm(run_2x64, kReps) : 0.0;
                const double c1 = has_2x64 ? time_arm(run_2x64, kReps) : 0.0;
                const double b1 = time_arm(run_i4,  kReps);
                const double a1 = time_arm(run_fp8, kReps);
                if (c > 0) {
                    us_fp8  += 0.5 * (a0 + a1);
                    us_i4   += 0.5 * (b0 + b1);
                    us_2x64 += 0.5 * (c0 + c1);
                }
            }
            us_fp8  /= double(kCycles - 1);
            us_i4   /= double(kCycles - 1);
            us_2x64 /= double(kCycles - 1);
            std::printf("  [V050.3 32K-Head ABBA M=%2u] FP8(75.5MB)=%.1f us | INT4_G128(37.7MB)=%.1f us (%.2fx) | "
                        "INT4_2x64=%.1f us (%.2fx) | rel_l2=%.4f max_abs=%.4f top1=%u/%u\n",
                        M, us_fp8, us_i4, us_fp8 / std::max(us_i4, 1e-6),
                        us_2x64, has_2x64 ? (us_fp8 / std::max(us_2x64, 1e-6)) : 0.0,
                        rel_l2, max_abs, top1_hit, M);
            CHECK(rel_l2 < 0.25);
        }
    }
    return 0;
}

int test_v060_r64_pipeline(const std::string& metallib) {
    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float x = 0.0f;
        std::memcpy(&x, &u, sizeof(x));
        return x;
    };
    auto ceil_u = [](uint32_t a, uint32_t b) -> uint32_t { return (a + b - 1u) / b; };

    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 8u, &stream).ok());

    uint64_t ev = 0;

    // ------------------------------------------------------------------------
    // [V060.1a] R=48 & R=64 across ALL 7 dspark_ops Batch Kernels (0-bit-diff vs Solo)
    // ------------------------------------------------------------------------
    {
        struct DsbMsgPreP    { uint32_t B, D; float src_eps; uint32_t pad; };
        struct DsbVisitPrepP { uint32_t B, D, N_blocks, Q; float src_eps; uint32_t pad[3]; };
        struct DsbLoopP      { uint32_t B, D, S, Sd, G, q_down, q_gain, q_forget; float eps, src_eps; uint32_t pad[2]; };
        struct DsbRouteP     { uint32_t B, D, E, K_top, gy13, gy2; float route_scale; uint32_t pad; };
        struct DsbBatchVisitP {
            uint32_t pos[64];
            uint32_t B, D, N_blocks, Rr, flags, Q, next_nb;
            float    cscale, eps, src_eps;
            uint32_t spec_stream_bits[8];
            uint32_t spec_local_bits[8];
        };

        MetalPipeline pl_msg_pre, pl_vprep, pl_ldown, pl_lgfy, pl_lnorm, pl_lgfyn;
        MetalPipeline pl_rlogits, pl_topk, pl_mix_rp, pl_conv_nx;
        CHECK(dev->get_pipeline("dspark_batch_loop_msg_pre", &pl_msg_pre).ok());
        CHECK(dev->get_pipeline("dspark_batch_visit_prep_pair", &pl_vprep).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_down", &pl_ldown).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y", &pl_lgfy).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_norm", &pl_lnorm).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_norm", &pl_lgfyn).ok());
        CHECK(dev->get_pipeline("dspark_batch_route_logits_nc", &pl_rlogits).ok());
        CHECK(dev->get_pipeline("dspark_batch_topk_only", &pl_topk).ok());
        CHECK(dev->get_pipeline("dspark_batch_mix_route_part", &pl_mix_rp).ok());
        CHECK(dev->get_pipeline("dspark_batch_conv_next_mix_fused", &pl_conv_nx).ok());

        constexpr uint32_t Rmax = 64u, D = 2304u, G = 64u, S = 3u, E = 128u, Ktop = 8u, Nb = 3u, Rr = 16u;
        constexpr float kEps = 1e-6f, kSrcEps = 1e-6f;

        // 1) dspark_batch_loop_msg_pre (R=48 & R=64 vs solo B=1)
        {
            MetalBuffer b0, b1, lq, om_bat, om_solo, b0_1, b1_1;
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b0).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b1).ok());
            CHECK(dev->alloc_shared(48ULL * D * sizeof(float), 128ULL, &lq).ok());
            CHECK(dev->alloc_shared(48ULL * Rmax * D * sizeof(float), 128ULL, &om_bat).ok());
            CHECK(dev->alloc_shared(48ULL * D * sizeof(float), 128ULL, &om_solo).ok());
            CHECK(dev->alloc_shared(D * 2ULL, 128ULL, &b0_1).ok());
            CHECK(dev->alloc_shared(D * 2ULL, 128ULL, &b1_1).ok());

            for (uint32_t i = 0; i < Rmax * D; ++i) {
                static_cast<uint16_t*>(b0.host_ptr)[i] = f32_to_bf16_u16(0.06f * float(int((i * 13u + 5u) % 19u) - 9));
                static_cast<uint16_t*>(b1.host_ptr)[i] = f32_to_bf16_u16(0.04f * float(int((i * 17u + 3u) % 17u) - 8));
            }
            for (uint32_t i = 0; i < 48u * D; ++i) {
                static_cast<float*>(lq.host_ptr)[i] = 0.03f * float(int((i * 7u + 2u) % 13u) - 6);
            }
            for (uint32_t R : {48u, 64u}) {
                DsbMsgPreP mp{R, D, kSrcEps, 0u};
                const BufferView mb[4] = {b0.view(), b1.view(), lq.view(), om_bat.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_msg_pre, 12u, ceil_u(R, 8u), 1u, 256u, 1u, 1u, mb, 4u, &mp, sizeof(mp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                for (uint32_t r : {0u, 15u, 31u, 32u, 47u, R - 1u}) {
                    std::memcpy(b0_1.host_ptr, static_cast<const uint16_t*>(b0.host_ptr) + size_t(r) * D, D * 2u);
                    std::memcpy(b1_1.host_ptr, static_cast<const uint16_t*>(b1.host_ptr) + size_t(r) * D, D * 2u);
                    DsbMsgPreP mp1{1u, D, kSrcEps, 0u};
                    const BufferView mb1[4] = {b0_1.view(), b1_1.view(), lq.view(), om_solo.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_msg_pre, 12u, 1u, 1u, 256u, 1u, 1u, mb1, 4u, &mp1, sizeof(mp1));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    const auto* bat = static_cast<const float*>(om_bat.host_ptr);
                    const auto* sol = static_cast<const float*>(om_solo.host_ptr);
                    for (uint32_t q = 0; q < 48u; ++q) {
                        for (uint32_t c = 0; c < D; ++c) {
                            CHECK(bat[(size_t(q) * R + r) * D + c] == sol[size_t(q) * D + c]);
                        }
                    }
                }
            }
        }

        // 2) dspark_batch_visit_prep_pair (R=48 & R=64 vs solo B=1)
        {
            MetalBuffer blks, part, aq, msgs, od_bat, op_bat, blks1, part1, msgs1, od_1, op_1;
            CHECK(dev->alloc_shared(uint64_t(Nb) * Rmax * D * 2ULL, 128ULL, &blks).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &part).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &aq).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &msgs).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &od_bat).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * 2ULL * D * 2ULL, 128ULL, &op_bat).ok());
            CHECK(dev->alloc_shared(uint64_t(Nb) * D * 2ULL, 128ULL, &blks1).ok());
            CHECK(dev->alloc_shared(D * 2ULL, 128ULL, &part1).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &msgs1).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &od_1).ok());
            CHECK(dev->alloc_shared(3ULL * 2ULL * D * 2ULL, 128ULL, &op_1).ok());

            for (uint32_t i = 0; i < Nb * Rmax * D; ++i)
                static_cast<uint16_t*>(blks.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 5u + 3u) % 17u) - 8));
            for (uint32_t i = 0; i < Rmax * D; ++i)
                static_cast<uint16_t*>(part.host_ptr)[i] = f32_to_bf16_u16(0.07f * float(int((i * 9u + 1u) % 15u) - 7));
            for (uint32_t i = 0; i < 3u * D; ++i)
                static_cast<float*>(aq.host_ptr)[i] = 0.03f * float(int((i * 11u) % 11u) - 5);
            for (uint32_t i = 0; i < 3u * Rmax * D; ++i)
                static_cast<float*>(msgs.host_ptr)[i] = 0.04f * float(int((i * 13u + 7u) % 19u) - 9);

            for (uint32_t R : {48u, 64u}) {
                DsbVisitPrepP vp{R, D, Nb, 3u, kSrcEps, {0u, 0u, 0u}};
                const BufferView vb[6] = {blks.view(), part.view(), aq.view(), msgs.view(), od_bat.view(), op_bat.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_vprep, R, 1u, 1u, 256u, 1u, 1u, vb, 6u, &vp, sizeof(vp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                for (uint32_t r : {0u, 31u, 32u, 47u, R - 1u}) {
                    for (uint32_t n = 0; n < Nb; ++n) {
                        std::memcpy(static_cast<uint16_t*>(blks1.host_ptr) + size_t(n) * D,
                                    static_cast<const uint16_t*>(blks.host_ptr) + (size_t(n) * R + r) * D, D * 2u);
                    }
                    std::memcpy(part1.host_ptr, static_cast<const uint16_t*>(part.host_ptr) + size_t(r) * D, D * 2u);
                    for (uint32_t s = 0; s < 3u; ++s) {
                        std::memcpy(static_cast<float*>(msgs1.host_ptr) + size_t(s) * D,
                                    static_cast<const float*>(msgs.host_ptr) + (size_t(s) * R + r) * D, D * sizeof(float));
                    }
                    DsbVisitPrepP vp1{1u, D, Nb, 3u, kSrcEps, {0u, 0u, 0u}};
                    const BufferView vb1[6] = {blks1.view(), part1.view(), aq.view(), msgs1.view(), od_1.view(), op_1.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_vprep, 1u, 1u, 1u, 256u, 1u, 1u, vb1, 6u, &vp1, sizeof(vp1));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    const auto* db = static_cast<const float*>(od_bat.host_ptr);
                    const auto* ds = static_cast<const float*>(od_1.host_ptr);
                    const auto* pb = static_cast<const uint16_t*>(op_bat.host_ptr);
                    const auto* ps = static_cast<const uint16_t*>(op_1.host_ptr);
                    for (uint32_t s = 0; s < 3u; ++s) {
                        for (uint32_t c = 0; c < D; ++c) CHECK(db[(size_t(s) * R + r) * D + c] == ds[size_t(s) * D + c]);
                        for (uint32_t c = 0; c < 2u * D; ++c) CHECK(pb[(size_t(s) * R + r) * (2u * D) + c] == ps[size_t(s) * (2u * D) + c]);
                    }
                }
            }
        }

        // 3) dspark_batch_loop_down (BF16+FP8 at R=33, 48, 49, 64) + loop_gf_y / loop_norm / loop_gf_y_norm (R=48, 64)
        {
            const uint32_t K = 2u * D;
            MetalBuffer b_pair, b_pair1, b_d_bf[3], b_d_fp8[3], b_d_sc[3], b_hbat, b_hsolo;
            MetalBuffer b_dest, b_msg, b_g[3], b_f[3], b_nw[3], b_yws, b_ss, b_x[3], b_xf[3], b_ctr;
            MetalBuffer b_dest1, b_msg1, b_h1, b_yws1, b_ss1, b_x1[3];
            CHECK(dev->alloc_shared(uint64_t(S) * Rmax * K * 2ULL, 128ULL, &b_pair).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * K * 2ULL, 128ULL, &b_pair1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * Rmax * G * 2ULL, 128ULL, &b_hbat).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * G * 2ULL, 128ULL, &b_hsolo).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * Rmax * D * sizeof(float), 128ULL, &b_dest).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * Rmax * D * sizeof(float), 128ULL, &b_msg).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * Rmax * D * sizeof(float), 128ULL, &b_yws).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * Rmax * ceil_u(D, 32u) * sizeof(float), 128ULL, &b_ss).ok());
            CHECK(dev->alloc_shared(64ULL, 128ULL, &b_ctr).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * D * sizeof(float), 128ULL, &b_dest1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * D * sizeof(float), 128ULL, &b_msg1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * G * 2ULL, 128ULL, &b_h1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * D * sizeof(float), 128ULL, &b_yws1).ok());
            CHECK(dev->alloc_shared(uint64_t(S) * ceil_u(D, 32u) * sizeof(float), 128ULL, &b_ss1).ok());
            std::memset(b_ctr.host_ptr, 0, b_ctr.size);

            for (uint32_t s = 0; s < S; ++s) {
                CHECK(dev->alloc_shared(uint64_t(G) * K * 2ULL, 128ULL, &b_d_bf[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(G) * K, 128ULL, &b_d_fp8[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(G) * sizeof(float), 128ULL, &b_d_sc[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &b_g[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &b_f[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nw[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_x[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_xf[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_x1[s]).ok());
                for (uint32_t i = 0; i < G * K; ++i) {
                    static_cast<uint16_t*>(b_d_bf[s].host_ptr)[i] = f32_to_bf16_u16(0.02f * float(int((i * 5u + s * 3u) % 13u) - 6));
                    static constexpr uint8_t kFp8[4] = {0x38u, 0x30u, 0xB8u, 0xB0u};
                    static_cast<uint8_t*>(b_d_fp8[s].host_ptr)[i] = kFp8[(i + s) & 3u];
                }
                for (uint32_t g = 0; g < G; ++g) static_cast<float*>(b_d_sc[s].host_ptr)[g] = (1.0f / 256.0f) * (0.02f + 0.004f * float(g % 7u));
                for (uint32_t i = 0; i < D * G; ++i) {
                    static_cast<uint16_t*>(b_g[s].host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 7u + s) % 11u) - 5));
                    static_cast<uint16_t*>(b_f[s].host_ptr)[i] = f32_to_bf16_u16(0.02f * float(int((i * 11u + s) % 13u) - 6));
                }
                for (uint32_t i = 0; i < D; ++i)
                    static_cast<uint16_t*>(b_nw[s].host_ptr)[i] = f32_to_bf16_u16(0.85f + 0.02f * float((i + s) % 13u));
            }
            for (uint32_t i = 0; i < S * Rmax * K; ++i)
                static_cast<uint16_t*>(b_pair.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 3u + 1u) % 17u) - 8));
            for (uint32_t i = 0; i < S * Rmax * D; ++i) {
                static_cast<float*>(b_dest.host_ptr)[i] = 0.06f * float(int((i * 5u + 2u) % 15u) - 7);
                static_cast<float*>(b_msg.host_ptr)[i]  = 0.04f * float(int((i * 7u + 3u) % 13u) - 6);
            }

            // Test ALL 16-row tiled pass boundaries & tail remainders for BF16 & FP8
            for (uint32_t qd : {0u, 4u}) {
                for (uint32_t Rt : {33u, 48u, 49u, 64u}) {
                    DsbLoopP lp{Rt, D, S, S, G, qd, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
                    const BufferView ldb[8] = {
                        b_pair.view(),
                        (qd == 0u) ? b_d_bf[0].view() : b_d_fp8[0].view(), b_d_sc[0].view(),
                        (qd == 0u) ? b_d_bf[1].view() : b_d_fp8[1].view(), b_d_sc[1].view(),
                        (qd == 0u) ? b_d_bf[2].view() : b_d_fp8[2].view(), b_d_sc[2].view(),
                        b_hbat.view(),
                    };
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_ldown, G, S, 1u, 128u, 1u, 1u, ldb, 8u, &lp, sizeof(lp));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    for (uint32_t r : {0u, 15u, 16u, 31u, 32u, Rt - 1u}) {
                        for (uint32_t s = 0; s < S; ++s) {
                            std::memcpy(static_cast<uint16_t*>(b_pair1.host_ptr) + size_t(s) * K,
                                        static_cast<const uint16_t*>(b_pair.host_ptr) + (size_t(s) * Rt + r) * K, K * 2u);
                        }
                        DsbLoopP lp1{1u, D, S, S, G, qd, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
                        const BufferView ldb1[8] = {
                            b_pair1.view(),
                            (qd == 0u) ? b_d_bf[0].view() : b_d_fp8[0].view(), b_d_sc[0].view(),
                            (qd == 0u) ? b_d_bf[1].view() : b_d_fp8[1].view(), b_d_sc[1].view(),
                            (qd == 0u) ? b_d_bf[2].view() : b_d_fp8[2].view(), b_d_sc[2].view(),
                            b_hsolo.view(),
                        };
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_ldown, G, S, 1u, 128u, 1u, 1u, ldb1, 8u, &lp1, sizeof(lp1));
                        CHECK(stream->commit(&ev).ok());
                        CHECK(stream->wait_event(ev).ok());

                        const auto* hb = static_cast<const uint16_t*>(b_hbat.host_ptr);
                        const auto* hs = static_cast<const uint16_t*>(b_hsolo.host_ptr);
                        for (uint32_t s = 0; s < S; ++s) {
                            for (uint32_t g = 0; g < G; ++g) {
                                CHECK(hb[(size_t(s) * Rt + r) * G + g] == hs[size_t(s) * G + g]);
                            }
                        }
                    }
                }
            }

            // loop_gf_y + loop_norm AND loop_gf_y_norm at R=48 & R=64 (0-bit-diff fused vs unfused vs solo!)
            for (uint32_t R : {48u, 64u}) {
                DsbLoopP lpR{R, D, S, S, G, 0u, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
                const BufferView gfb[17] = {
                    b_dest.view(), b_msg.view(), b_hbat.view(),
                    b_g[0].view(), b_d_sc[0].view(), b_f[0].view(), b_d_sc[0].view(),
                    b_g[1].view(), b_d_sc[1].view(), b_f[1].view(), b_d_sc[1].view(),
                    b_g[2].view(), b_d_sc[2].view(), b_f[2].view(), b_d_sc[2].view(),
                    b_yws.view(), b_ss.view(),
                };
                const BufferView lnb[8] = {
                    b_yws.view(), b_ss.view(),
                    b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                    b_x[0].view(), b_x[1].view(), b_x[2].view(),
                };
                const BufferView gfnb[24] = {
                    b_dest.view(), b_msg.view(), b_hbat.view(),
                    b_g[0].view(), b_d_sc[0].view(), b_f[0].view(), b_d_sc[0].view(),
                    b_g[1].view(), b_d_sc[1].view(), b_f[1].view(), b_d_sc[1].view(),
                    b_g[2].view(), b_d_sc[2].view(), b_f[2].view(), b_d_sc[2].view(),
                    b_yws.view(), b_ss.view(), b_ctr.view(),
                    b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                    b_xf[0].view(), b_xf[1].view(), b_xf[2].view(),
                };
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_lgfy, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gfb, 17u, &lpR, sizeof(lpR));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_lnorm, R, S, 1u, 288u, 1u, 1u, lnb, 8u, &lpR, sizeof(lpR));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_lgfyn, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gfnb, 24u, &lpR, sizeof(lpR));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                for (uint32_t s = 0; s < S; ++s) {
                    const auto* xs = static_cast<const uint16_t*>(b_x[s].host_ptr);
                    const auto* xf = static_cast<const uint16_t*>(b_xf[s].host_ptr);
                    for (uint32_t i = 0; i < R * D; ++i) CHECK(xs[i] == xf[i]);
                }
                for (uint32_t r : {0u, 15u, 31u, 32u, 47u, R - 1u}) {
                    for (uint32_t s = 0; s < S; ++s) {
                        std::memcpy(static_cast<float*>(b_dest1.host_ptr) + size_t(s) * D,
                                    static_cast<const float*>(b_dest.host_ptr) + (size_t(s) * R + r) * D, D * sizeof(float));
                        std::memcpy(static_cast<float*>(b_msg1.host_ptr) + size_t(s) * D,
                                    static_cast<const float*>(b_msg.host_ptr) + (size_t(s) * R + r) * D, D * sizeof(float));
                        std::memcpy(static_cast<uint16_t*>(b_h1.host_ptr) + size_t(s) * G,
                                    static_cast<const uint16_t*>(b_hbat.host_ptr) + (size_t(s) * R + r) * G, G * 2u);
                    }
                    DsbLoopP lp1{1u, D, S, S, G, 0u, 0u, 0u, kEps, kSrcEps, {0u, 0u}};
                    const BufferView gfb1[17] = {
                        b_dest1.view(), b_msg1.view(), b_h1.view(),
                        b_g[0].view(), b_d_sc[0].view(), b_f[0].view(), b_d_sc[0].view(),
                        b_g[1].view(), b_d_sc[1].view(), b_f[1].view(), b_d_sc[1].view(),
                        b_g[2].view(), b_d_sc[2].view(), b_f[2].view(), b_d_sc[2].view(),
                        b_yws1.view(), b_ss1.view(),
                    };
                    const BufferView lnb1[8] = {
                        b_yws1.view(), b_ss1.view(),
                        b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                        b_x1[0].view(), b_x1[1].view(), b_x1[2].view(),
                    };
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_lgfy, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gfb1, 17u, &lp1, sizeof(lp1));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_lnorm, 1u, S, 1u, 288u, 1u, 1u, lnb1, 8u, &lp1, sizeof(lp1));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    for (uint32_t s = 0; s < S; ++s) {
                        const auto* xb = static_cast<const uint16_t*>(b_x[s].host_ptr);
                        const auto* xs = static_cast<const uint16_t*>(b_x1[s].host_ptr);
                        for (uint32_t c = 0; c < D; ++c) CHECK(xb[size_t(r) * D + c] == xs[c]);
                    }
                }
            }
        }

        // 4) dspark_batch_route_logits_nc + dspark_batch_topk_only (R=33, 48, 49, 64 vs solo B=1)
        {
            MetalBuffer bx, bx1, brw, brb, blg_b, blg_s, bid_b, bwt_b, bid_s, bwt_s;
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &bx).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &bx1).ok());
            CHECK(dev->alloc_shared(uint64_t(E) * D * 2ULL, 128ULL, &brw).ok());
            CHECK(dev->alloc_shared(uint64_t(E) * sizeof(float), 128ULL, &brb).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * E * sizeof(float), 128ULL, &blg_b).ok());
            CHECK(dev->alloc_shared(uint64_t(E) * sizeof(float), 128ULL, &blg_s).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(int32_t), 128ULL, &bid_b).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(float), 128ULL, &bwt_b).ok());
            CHECK(dev->alloc_shared(uint64_t(Ktop) * sizeof(int32_t), 128ULL, &bid_s).ok());
            CHECK(dev->alloc_shared(uint64_t(Ktop) * sizeof(float), 128ULL, &bwt_s).ok());

            for (uint32_t i = 0; i < Rmax * D; ++i)
                static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u + 5u) % 19u) - 9));
            for (uint32_t i = 0; i < E * D; ++i)
                static_cast<uint16_t*>(brw.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 11u + 2u) % 15u) - 7));
            for (uint32_t e = 0; e < E; ++e)
                static_cast<float*>(brb.host_ptr)[e] = 0.01f * float(int((e * 13u) % 17u) - 8);

            for (uint32_t Rt : {33u, 48u, 49u, 64u}) {
                DsbRouteP rp{Rt, D, E, Ktop, 1u, 1u, 2.5f, 0u};
                const BufferView rlb[3] = {bx.view(), brw.view(), blg_b.view()};
                const BufferView tkb[4] = {blg_b.view(), brb.view(), bid_b.view(), bwt_b.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_rlogits, E, 1u, 1u, 128u, 1u, 1u, rlb, 3u, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_topk, Rt, 1u, 1u, 32u, 1u, 1u, tkb, 4u, &rp, sizeof(rp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                for (uint32_t r : {0u, 15u, 16u, 31u, 32u, Rt - 1u}) {
                    std::memcpy(bx1.host_ptr, static_cast<const uint16_t*>(bx.host_ptr) + size_t(r) * D, D * 2u);
                    DsbRouteP rp1{1u, D, E, Ktop, 1u, 1u, 2.5f, 0u};
                    const BufferView rlb1[3] = {bx1.view(), brw.view(), blg_s.view()};
                    const BufferView tkb1[4] = {blg_s.view(), brb.view(), bid_s.view(), bwt_s.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_rlogits, E, 1u, 1u, 128u, 1u, 1u, rlb1, 3u, &rp1, sizeof(rp1));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_topk, 1u, 1u, 1u, 32u, 1u, 1u, tkb1, 4u, &rp1, sizeof(rp1));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    const auto* lb = static_cast<const float*>(blg_b.host_ptr);
                    const auto* ls = static_cast<const float*>(blg_s.host_ptr);
                    for (uint32_t e = 0; e < E; ++e) CHECK(lb[size_t(r) * E + e] == ls[e]);
                    const auto* ib = static_cast<const int32_t*>(bid_b.host_ptr);
                    const auto* is = static_cast<const int32_t*>(bid_s.host_ptr);
                    const auto* wb = static_cast<const float*>(bwt_b.host_ptr);
                    const auto* ws = static_cast<const float*>(bwt_s.host_ptr);
                    for (uint32_t k = 0; k < Ktop; ++k) {
                        CHECK(ib[size_t(r) * Ktop + k] == is[k]);
                        CHECK(wb[size_t(r) * Ktop + k] == ws[k]);
                    }
                }
            }
        }

        // 5) dspark_batch_mix_route_part + dspark_batch_conv_next_mix_fused (B=16 x rcnt=3 => R=48 AND B=16 x rcnt=4 => R=64)
        {
            constexpr uint32_t Bst = 16u;
            MetalBuffer b_ap, b_scw, b_blk, b_prt, b_mq, b_nw, b_msg, b_oc, b_omi, b_od, b_op;
            MetalBuffer b_moe, b_nxq, b_nxw, b_nxout;
            MetalBuffer b_rings_bat[Bst], b_rings_sol[Bst];
            MetalBuffer b_ap_s, b_blk_s, b_prt_s, b_msg_s, b_oc_s, b_omi_s, b_od_s, b_op_s, b_moe_s, b_nxout_s;

            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_ap).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_scw).ok());
            CHECK(dev->alloc_shared(uint64_t(Nb + 1u) * Rmax * D * 2ULL, 128ULL, &b_blk).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_prt).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &b_mq).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nw).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_msg).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_oc).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_omi).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_od).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * 2ULL * D * 2ULL, 128ULL, &b_op).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_moe).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &b_nxq).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nxw).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_nxout).ok());

            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_ap_s).ok());
            CHECK(dev->alloc_shared(uint64_t(Nb + 1u) * 4ULL * D * 2ULL, 128ULL, &b_blk_s).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_prt_s).ok());
            CHECK(dev->alloc_shared(3ULL * 4ULL * D * sizeof(float), 128ULL, &b_msg_s).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_oc_s).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_omi_s).ok());
            CHECK(dev->alloc_shared(3ULL * 4ULL * D * sizeof(float), 128ULL, &b_od_s).ok());
            CHECK(dev->alloc_shared(3ULL * 4ULL * 2ULL * D * 2ULL, 128ULL, &b_op_s).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_moe_s).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_nxout_s).ok());

            for (uint32_t b = 0; b < Bst; ++b) {
                CHECK(dev->alloc_shared(uint64_t(Rr) * D * 2ULL, 128ULL, &b_rings_bat[b]).ok());
                CHECK(dev->alloc_shared(uint64_t(Rr) * D * 2ULL, 128ULL, &b_rings_sol[b]).ok());
                for (uint32_t i = 0; i < Rr * D; ++i) {
                    const uint16_t v = f32_to_bf16_u16(0.04f * float(int((i * 5u + b * 7u) % 15u) - 7));
                    static_cast<uint16_t*>(b_rings_bat[b].host_ptr)[i] = v;
                    static_cast<uint16_t*>(b_rings_sol[b].host_ptr)[i] = v;
                }
            }
            for (uint32_t i = 0; i < Rmax * D; ++i) {
                static_cast<uint16_t*>(b_ap.host_ptr)[i]  = f32_to_bf16_u16(0.06f * float(int((i * 3u + 1u) % 13u) - 6));
                static_cast<uint16_t*>(b_prt.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u + 2u) % 17u) - 8));
                static_cast<uint16_t*>(b_moe.host_ptr)[i] = f32_to_bf16_u16(0.07f * float(int((i * 11u + 3u) % 15u) - 7));
            }
            for (uint32_t i = 0; i < 4u * D; ++i)
                static_cast<uint16_t*>(b_scw.host_ptr)[i] = f32_to_bf16_u16(0.25f * float(int((i * 5u) % 9u) - 4));
            for (uint32_t i = 0; i < (Nb + 1u) * Rmax * D; ++i)
                static_cast<uint16_t*>(b_blk.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 9u + 4u) % 19u) - 9));
            for (uint32_t i = 0; i < 3u * D; ++i) {
                static_cast<float*>(b_mq.host_ptr)[i]  = 0.03f * float(int((i * 7u) % 11u) - 5);
                static_cast<float*>(b_nxq.host_ptr)[i] = 0.03f * float(int((i * 13u) % 11u) - 5);
            }
            for (uint32_t i = 0; i < D; ++i) {
                static_cast<uint16_t*>(b_nw.host_ptr)[i]  = f32_to_bf16_u16(0.9f + 0.02f * float(i % 11u));
                static_cast<uint16_t*>(b_nxw.host_ptr)[i] = f32_to_bf16_u16(1.1f - 0.02f * float(i % 13u));
            }
            for (uint32_t i = 0; i < 3u * Rmax * D; ++i)
                static_cast<float*>(b_msg.host_ptr)[i] = 0.04f * float(int((i * 11u + 1u) % 17u) - 8);

            for (uint32_t rcnt : {3u, 4u}) {
                const uint32_t R = Bst * rcnt; // 48 or 64
                DsbBatchVisitP vp{};
                vp.B = R; vp.D = D; vp.N_blocks = Nb; vp.Rr = Rr; vp.Q = 1u; vp.next_nb = Nb;
                vp.cscale = 0.5f; vp.eps = kEps; vp.src_eps = kSrcEps;
                for (uint32_t b = 0; b < Bst; ++b) {
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t t = b * rcnt + l;
                        vp.pos[t] = 5u + b * 3u + l;
                        vp.spec_stream_bits[t >> 3] |= ((b & 0xFu) << ((t & 7u) * 4u));
                        vp.spec_local_bits[t >> 3]  |= ((l & 0xFu) << ((t & 7u) * 4u));
                    }
                }

                // 5a. mix_route_part
                for (uint32_t mode_flag : {1u | 256u, 1u | 4u | 256u}) {
                    for (uint32_t b = 0; b < Bst; ++b)
                        std::memcpy(b_rings_bat[b].host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);
                    vp.flags = mode_flag;
                    BufferView mrb[27];
                    mrb[0] = b_ap.view(); mrb[1] = b_scw.view(); mrb[2] = b_blk.view(); mrb[3] = b_prt.view();
                    mrb[4] = b_mq.view(); mrb[5] = b_nw.view();  mrb[6] = b_msg.view();
                    mrb[7] = b_oc.view(); mrb[8] = b_omi.view(); mrb[9] = b_od.view();  mrb[10] = b_op.view();
                    for (uint32_t b = 0; b < Bst; ++b) mrb[11u + b] = b_rings_bat[b].view();
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_mix_rp, R, 1u, 1u, 288u, 1u, 1u, mrb, 27u, &vp, sizeof(vp));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    for (uint32_t b : {0u, 7u, 10u, 15u}) {
                        const uint32_t t0 = b * rcnt;
                        std::memcpy(b_ap_s.host_ptr,  static_cast<const uint16_t*>(b_ap.host_ptr)  + size_t(t0) * D, rcnt * D * 2u);
                        std::memcpy(b_prt_s.host_ptr, static_cast<const uint16_t*>(b_prt.host_ptr) + size_t(t0) * D, rcnt * D * 2u);
                        for (uint32_t n = 0; n < Nb; ++n) {
                            std::memcpy(static_cast<uint16_t*>(b_blk_s.host_ptr) + size_t(n) * rcnt * D,
                                        static_cast<const uint16_t*>(b_blk.host_ptr) + (size_t(n) * R + t0) * D, rcnt * D * 2u);
                        }
                        std::memcpy(b_msg_s.host_ptr, static_cast<const float*>(b_msg.host_ptr) + size_t(t0) * D, rcnt * D * sizeof(float));

                        MetalBuffer ring_tmp;
                        CHECK(dev->alloc_shared(b_rings_sol[b].size, 128ULL, &ring_tmp).ok());
                        std::memcpy(ring_tmp.host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);

                        DsbBatchVisitP vp2{};
                        vp2.B = rcnt; vp2.D = D; vp2.N_blocks = Nb; vp2.Rr = Rr; vp2.flags = mode_flag;
                        vp2.cscale = vp.cscale; vp2.eps = kEps; vp2.src_eps = kSrcEps;
                        for (uint32_t l = 0; l < rcnt; ++l) {
                            vp2.pos[l] = vp.pos[t0 + l];
                            vp2.spec_local_bits[0] |= ((l & 0xFu) << (l * 4u));
                        }
                        BufferView mrb2[27];
                        mrb2[0] = b_ap_s.view(); mrb2[1] = b_scw.view(); mrb2[2] = b_blk_s.view(); mrb2[3] = b_prt_s.view();
                        mrb2[4] = b_mq.view();   mrb2[5] = b_nw.view();  mrb2[6] = b_msg_s.view();
                        mrb2[7] = b_oc_s.view(); mrb2[8] = b_omi_s.view(); mrb2[9] = b_od_s.view(); mrb2[10] = b_op_s.view();
                        for (uint32_t k = 0; k < Bst; ++k) mrb2[11u + k] = ring_tmp.view();
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_mix_rp, rcnt, 1u, 1u, 288u, 1u, 1u, mrb2, 27u, &vp2, sizeof(vp2));
                        CHECK(stream->commit(&ev).ok());
                        CHECK(stream->wait_event(ev).ok());

                        for (uint32_t l = 0; l < rcnt; ++l) {
                            for (uint32_t c = 0; c < D; ++c) {
                                CHECK(static_cast<const uint16_t*>(b_oc.host_ptr)[size_t(t0 + l) * D + c] ==
                                      static_cast<const uint16_t*>(b_oc_s.host_ptr)[size_t(l) * D + c]);
                                if ((mode_flag & 4u) == 0u) {
                                    CHECK(static_cast<const uint16_t*>(b_omi.host_ptr)[size_t(t0 + l) * D + c] ==
                                          static_cast<const uint16_t*>(b_omi_s.host_ptr)[size_t(l) * D + c]);
                                } else {
                                    CHECK(static_cast<const float*>(b_od.host_ptr)[size_t(t0 + l) * D + c] ==
                                          static_cast<const float*>(b_od_s.host_ptr)[size_t(l) * D + c]);
                                }
                            }
                            if ((mode_flag & 4u) != 0u) {
                                for (uint32_t c = 0; c < 2u * D; ++c) {
                                    CHECK(static_cast<const uint16_t*>(b_op.host_ptr)[size_t(t0 + l) * (2u * D) + c] ==
                                          static_cast<const uint16_t*>(b_op_s.host_ptr)[size_t(l) * (2u * D) + c]);
                                }
                            }
                        }
                        CHECK(std::memcmp(b_rings_bat[b].host_ptr, ring_tmp.host_ptr, ring_tmp.size) == 0);
                    }
                }

                // 5b. conv_next_mix_fused
                for (uint32_t mode_flag : {1u | 256u, 1u | 128u | 256u}) {
                    for (uint32_t b = 0; b < Bst; ++b)
                        std::memcpy(b_rings_bat[b].host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);
                    std::vector<uint16_t> prt_orig(R * D);
                    std::memcpy(prt_orig.data(), b_prt.host_ptr, R * D * 2u);
                    vp.flags = mode_flag;
                    vp.Q     = (mode_flag & 128u) ? 3u : 1u;
                    BufferView cmb[28];
                    cmb[0]  = b_moe.view(); cmb[1]  = b_scw.view(); cmb[2]  = b_oc.view();
                    cmb[3]  = b_blk.view(); cmb[4]  = b_prt.view(); cmb[5]  = b_nxq.view();
                    cmb[6]  = (mode_flag & 128u) ? b_msg.view() : b_nxw.view();
                    cmb[7]  = (mode_flag & 128u) ? b_od.view()  : b_nxw.view();
                    cmb[8]  = (mode_flag & 128u) ? b_op.view()  : b_nxw.view();
                    cmb[9]  = b_nxout.view(); cmb[10] = b_nxout.view(); cmb[11] = b_nxout.view();
                    for (uint32_t b = 0; b < Bst; ++b) cmb[12u + b] = b_rings_bat[b].view();
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_conv_nx, R, 1u, 1u, 288u, 1u, 1u, cmb, 28u, &vp, sizeof(vp));
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());

                    for (uint32_t b : {0u, 7u, 10u, 15u}) {
                        const uint32_t t0 = b * rcnt;
                        std::memcpy(b_moe_s.host_ptr, static_cast<const uint16_t*>(b_moe.host_ptr) + size_t(t0) * D, rcnt * D * 2u);
                        std::memcpy(b_oc_s.host_ptr,  static_cast<const uint16_t*>(b_oc.host_ptr)  + size_t(t0) * D, rcnt * D * 2u);
                        std::memcpy(b_prt_s.host_ptr, prt_orig.data() + size_t(t0) * D, rcnt * D * 2u);
                        for (uint32_t n = 0; n < Nb; ++n) {
                            std::memcpy(static_cast<uint16_t*>(b_blk_s.host_ptr) + size_t(n) * rcnt * D,
                                        static_cast<const uint16_t*>(b_blk.host_ptr) + (size_t(n) * R + t0) * D, rcnt * D * 2u);
                        }
                        for (uint32_t s = 0; s < 3u; ++s) {
                            std::memcpy(static_cast<float*>(b_msg_s.host_ptr) + size_t(s) * rcnt * D,
                                        static_cast<const float*>(b_msg.host_ptr) + (size_t(s) * R + t0) * D, rcnt * D * sizeof(float));
                        }
                        MetalBuffer ring_tmp;
                        CHECK(dev->alloc_shared(b_rings_sol[b].size, 128ULL, &ring_tmp).ok());
                        std::memcpy(ring_tmp.host_ptr, b_rings_sol[b].host_ptr, b_rings_sol[b].size);

                        DsbBatchVisitP vp2{};
                        vp2.B = rcnt; vp2.D = D; vp2.N_blocks = Nb; vp2.Rr = Rr; vp2.flags = mode_flag;
                        vp2.Q = vp.Q; vp2.next_nb = Nb; vp2.cscale = vp.cscale; vp2.eps = kEps; vp2.src_eps = kSrcEps;
                        for (uint32_t l = 0; l < rcnt; ++l) {
                            vp2.pos[l] = vp.pos[t0 + l];
                            vp2.spec_local_bits[0] |= ((l & 0xFu) << (l * 4u));
                        }
                        BufferView cmb2[28];
                        cmb2[0] = b_moe_s.view(); cmb2[1] = b_scw.view(); cmb2[2] = b_oc_s.view();
                        cmb2[3] = b_blk_s.view(); cmb2[4] = b_prt_s.view(); cmb2[5] = b_nxq.view();
                        cmb2[6] = (mode_flag & 128u) ? b_msg_s.view() : b_nxw.view();
                        cmb2[7] = (mode_flag & 128u) ? b_od_s.view()  : b_nxw.view();
                        cmb2[8] = (mode_flag & 128u) ? b_op_s.view()  : b_nxw.view();
                        cmb2[9] = b_nxout_s.view(); cmb2[10] = b_nxout_s.view(); cmb2[11] = b_nxout_s.view();
                        for (uint32_t k = 0; k < Bst; ++k) cmb2[12u + k] = ring_tmp.view();
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_conv_nx, rcnt, 1u, 1u, 288u, 1u, 1u, cmb2, 28u, &vp2, sizeof(vp2));
                        CHECK(stream->commit(&ev).ok());
                        CHECK(stream->wait_event(ev).ok());

                        for (uint32_t l = 0; l < rcnt; ++l) {
                            for (uint32_t c = 0; c < D; ++c) {
                                CHECK(static_cast<const uint16_t*>(b_prt.host_ptr)[size_t(t0 + l) * D + c] ==
                                      static_cast<const uint16_t*>(b_prt_s.host_ptr)[size_t(l) * D + c]);
                                if ((mode_flag & 128u) == 0u) {
                                    CHECK(static_cast<const uint16_t*>(b_nxout.host_ptr)[size_t(t0 + l) * D + c] ==
                                          static_cast<const uint16_t*>(b_nxout_s.host_ptr)[size_t(l) * D + c]);
                                } else {
                                    for (uint32_t s = 0; s < 3u; ++s) {
                                        CHECK(static_cast<const float*>(b_od.host_ptr)[(size_t(s) * R + t0 + l) * D + c] ==
                                              static_cast<const float*>(b_od_s.host_ptr)[(size_t(s) * rcnt + l) * D + c]);
                                    }
                                }
                            }
                            if ((mode_flag & 128u) != 0u) {
                                for (uint32_t s = 0; s < 3u; ++s) {
                                    for (uint32_t c = 0; c < 2u * D; ++c) {
                                        CHECK(static_cast<const uint16_t*>(b_op.host_ptr)[(size_t(s) * R + t0 + l) * (2u * D) + c] ==
                                              static_cast<const uint16_t*>(b_op_s.host_ptr)[(size_t(s) * rcnt + l) * (2u * D) + c]);
                                    }
                                }
                            }
                        }
                        CHECK(std::memcmp(b_rings_bat[b].host_ptr, ring_tmp.host_ptr, ring_tmp.size) == 0);
                    }
                    std::memcpy(b_prt.host_ptr, prt_orig.data(), R * D * 2u);
                }
            }
        }
        std::printf("  [V060.1a] R=48 & R=64 ALL 7 dspark_ops batch kernel groups (msg_pre, visit_prep, loop_down BF16+FP8 R=33/48/49/64, loop_gf_y/norm/fused, route_logits_nc+topk R=33/48/49/64, mix_route_part, conv_next_mix_fused) 0-bit-diff vs solo!\n");
    }

    // ------------------------------------------------------------------------
    // [V060.1b] B=16, K=2 (M=48, M_prop=32) & B=16, K=3 (M=64, M_prop=48)
    //           Batched DFlash2 NVFP4 Multi-M + 32K FP8 Multi-M + Batched Ingest Parity & Honest 5L Latency
    // ------------------------------------------------------------------------
    {
        CHECK(DFlash2Drafter::kMaxBlockRows == 64u);

        struct DfBlkInP  { uint32_t H, M_tot, seq_len, eps_bits; };
        struct DfKpP     { uint32_t M, H, G, K_conv, seq_len, has_scales, pad0, pad1; };
        struct DfNvLinP  { uint32_t M, N, K, seg0_n, seg1_n, out_f32, row_offset_w, pad0; float sc2_0, sc2_1, sc2_2, pad1; };
        struct DfRopeP   { uint32_t T, Nq, Nkv, Hd, Rcap, B, layer, pad0; float eps, theta; uint32_t pos0[16]; };
        struct DfAttnP   { uint32_t T, Nq, Nkv, Hd, Rcap, Win, max_sp, B, layer; float scale; uint32_t pos0[16], vlo[16], nsp[16]; };
        struct DfPcnP    { uint32_t M, H, K, has_scales, sc_stride, gshift, G, K_conv, seq_len, pack_k; float eps; uint32_t pad0; };
        struct DfNormP   { uint32_t num_rows, dim, src_off; float eps; uint32_t seq_stride, pack_k, pad0, pad1; };
        struct Fp8UnemP  { uint32_t M, N, K, out_f32, scale_stride, pad0; float scalar_scale; uint32_t pad1; };
        struct DfTop16P  { uint32_t V, M, num_chunks, row_stride; };
        struct DfCatP    { uint32_t num_rows, H, pad0, pad1; };
        struct DfCatGP   { uint32_t num_rows, H, pad0, pad1; uint32_t src_row[64]; };
        struct DfWkvP    { uint32_t chunk, pos0, Nkv, Hd, Rcap, nl; float eps, theta; };
        struct DfWkvBP   { uint32_t chunk, Nkv, Hd, Rcap, nl, pad0; float eps, theta; uint32_t slot_idx[64]; uint32_t pos[64]; };
        struct DfSelP    {
            uint32_t K_draft, top_k, rank, anchor_pos, seed_lo, seed_hi;
            int32_t  eos_token_id; uint32_t ignore_eos;
            float    softcap, temperature;
            uint32_t batch_count, out_stride, anchor_pos4[4];
            float    step_tau, cum_cut;
            uint32_t min_draft_k, vocab_cb;
        };
        struct DfSelBatP {
            uint32_t K_draft, top_k, rank, batch_count, out_stride;
            int32_t  eos_token_id; uint32_t ignore_eos_mask, min_draft_k, vocab_cb;
            float    softcap, step_tau, cum_cut;
            uint32_t anchor_pos[16];
            float    stream_temp[16];
            uint32_t seed_lo[16];
            uint32_t seed_hi[16];
        };

        MetalPipeline pl_build_ln, pl_ln_kp_i8, pl_rope_b, pl_attn_fq16, pl_attn_s1, pl_attn_cb;
        MetalPipeline pl_nv_lin, pl_nv_lin48, pl_nv_lin64;
        MetalPipeline pl_nv_sw, pl_nv_sw48, pl_nv_sw64;
        MetalPipeline pl_nv_pcn, pl_nv_pcn48, pl_nv_pcn64;
        MetalPipeline pl_fnorm_pk, pl_fp8_16, pl_fp8_32, pl_fp8_48;
        MetalPipeline pl_t16_s1, pl_t16_s2, pl_sel_solo, pl_sel_bat;
        MetalPipeline pl_cat_solo, pl_cat_gather, pl_wkv_solo, pl_wkv_batch;
        CHECK(dev->get_pipeline("dflash_build_block_and_ln1_bf16", &pl_build_ln).ok());
        CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_bk256", &pl_ln_kp_i8).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4", &pl_nv_lin).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_m48", &pl_nv_lin48).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_m64", &pl_nv_lin64).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4", &pl_nv_sw).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_m48", &pl_nv_sw48).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_m64", &pl_nv_sw64).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4", &pl_nv_pcn).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_m48", &pl_nv_pcn48).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_m64", &pl_nv_pcn64).ok());
        CHECK(dev->get_pipeline("dflash_qk_rope_write_ring_batch", &pl_rope_b).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_fused_nax_q16", &pl_attn_fq16).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_s1_nax", &pl_attn_s1).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_comb_batch", &pl_attn_cb).ok());
        CHECK(dev->get_pipeline("dflash_final_norm_pack", &pl_fnorm_pk).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax", &pl_fp8_16).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_m32", &pl_fp8_32).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_m48", &pl_fp8_48).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage1_bf16", &pl_t16_s1).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage2", &pl_t16_s2).ok());
        CHECK(dev->get_pipeline("dflash_candidate_select_probs", &pl_sel_solo).ok());
        CHECK(dev->get_pipeline("dflash_candidate_select_probs_batch", &pl_sel_bat).ok());
        CHECK(dev->get_pipeline("dflash_concat_taps", &pl_cat_solo).ok());
        CHECK(dev->get_pipeline("dflash_concat_taps_gather", &pl_cat_gather).ok());
        CHECK(dev->get_pipeline("dflash_write_kv_all5", &pl_wkv_solo).ok());
        CHECK(dev->get_pipeline("dflash_write_kv_all5_batch", &pl_wkv_batch).ok());

        constexpr uint32_t B = 16u, Mmax = 64u, MpropMax = 48u;
        constexpr uint32_t H = 2304u, I = 6912u, G = 144u, Nq = 32u, Nkv = 8u, Hd = 128u;
        constexpr uint32_t Qdim = Nq * Hd, KVdim = Nkv * Hd, QKVdim = Qdim + 2u * KVdim;
        constexpr uint32_t Rcap = 320u, Win = 2048u, V32k = 32768u, Rank = 256u, Vcb = 512u;
        const uint32_t n_ss = ceil_u(H, 16u);
        const float eps = 1e-6f;
        uint32_t eps_bits = 0u;
        std::memcpy(&eps_bits, &eps, sizeof(eps_bits));

        // First: verify batched tap-ingest (dflash_concat_taps_gather + dflash_write_kv_all5_batch) bit-exact vs 16 solo ingests!
        {
            MetalBuffer taps[4], cat_bat, cat_sol, kv_in_b, kv_in_s, kn[5];
            MetalBuffer slabs_bat[B], slabs_sol[B];
            for (uint32_t k = 0; k < 4u; ++k) {
                CHECK(dev->alloc_shared(uint64_t(Mmax) * H * 2ULL, 128ULL, &taps[k]).ok());
                for (uint32_t i = 0; i < Mmax * H; ++i)
                    static_cast<uint16_t*>(taps[k].host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u + k * 5u) % 17u) - 8));
            }
            CHECK(dev->alloc_shared(uint64_t(Mmax) * 4u * H * 2ULL, 128ULL, &cat_bat).ok());
            CHECK(dev->alloc_shared(4ULL * 4u * H * 2ULL, 128ULL, &cat_sol).ok());
            CHECK(dev->alloc_shared(5ULL * Mmax * (2u * KVdim) * 2ULL, 128ULL, &kv_in_b).ok());
            CHECK(dev->alloc_shared(5ULL * 4ULL * (2u * KVdim) * 2ULL, 128ULL, &kv_in_s).ok());
            for (uint32_t i = 0; i < 5u * Mmax * 2u * KVdim; ++i)
                static_cast<uint16_t*>(kv_in_b.host_ptr)[i] = f32_to_bf16_u16(0.04f * float(int((i * 11u + 3u) % 15u) - 7));
            for (uint32_t l = 0; l < 5u; ++l) {
                CHECK(dev->alloc_shared(uint64_t(Hd) * 2ULL, 128ULL, &kn[l]).ok());
                for (uint32_t c = 0; c < Hd; ++c)
                    static_cast<uint16_t*>(kn[l].host_ptr)[c] = f32_to_bf16_u16(0.9f + 0.01f * float((c + l * 3u) % 13u));
            }
            for (uint32_t b = 0; b < B; ++b) {
                CHECK(dev->alloc_shared(5ULL * 2ULL * Rcap * KVdim * 2ULL, 128ULL, &slabs_bat[b]).ok());
                CHECK(dev->alloc_shared(5ULL * 2ULL * Rcap * KVdim * 2ULL, 128ULL, &slabs_sol[b]).ok());
                std::memset(slabs_bat[b].host_ptr, 0, slabs_bat[b].size);
                std::memset(slabs_sol[b].host_ptr, 0, slabs_sol[b].size);
            }

            // Heterogeneous commit counts (1..4 per stream, total = 40 rows from 64-row tap buffer!)
            uint32_t n_com[B]{}, row_off[B]{}, p0_s[B]{}, tot_c = 0u;
            DfCatGP cgp{};
            DfWkvBP wbp{};
            for (uint32_t b = 0; b < B; ++b) {
                n_com[b]   = 1u + (b % 4u);
                row_off[b] = b * 4u; // sparse rows inside [0..63]
                p0_s[b]    = 40u + b * 9u;
                for (uint32_t k = 0; k < n_com[b]; ++k) {
                    cgp.src_row[tot_c]  = row_off[b] + k;
                    wbp.slot_idx[tot_c] = b;
                    wbp.pos[tot_c]      = p0_s[b] + k;
                    ++tot_c;
                }
            }
            cgp.num_rows = tot_c; cgp.H = H;
            wbp.chunk = tot_c; wbp.Nkv = Nkv; wbp.Hd = Hd; wbp.Rcap = Rcap;
            wbp.nl = 5u; wbp.eps = eps; wbp.theta = 10000.0f;

            const BufferView cgb[5] = {taps[0].view(), taps[1].view(), taps[2].view(), taps[3].view(), cat_bat.view()};
            BufferView wbb[22];
            wbb[0] = kv_in_b.view();
            for (uint32_t l = 0; l < 5u; ++l) wbb[1u + l] = kn[l].view();
            for (uint32_t b = 0; b < B; ++b)  wbb[6u + b] = slabs_bat[b].view();
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_cat_gather, ceil_u(H / 8u, 64u), tot_c, 1u, 64u, 1u, 1u, cgb, 5u, &cgp, sizeof(cgp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_wkv_batch, 2u * Nkv, tot_c, 5u, Hd, 1u, 1u, wbb, 22u, &wbp, sizeof(wbp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            uint32_t c_cur = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t nc = n_com[b];
                DfCatP cp{nc, H, 0u, 0u};
                const BufferView cb[5] = {
                    taps[0].view().slice(uint64_t(row_off[b]) * H * 2ULL, uint64_t(nc) * H * 2ULL),
                    taps[1].view().slice(uint64_t(row_off[b]) * H * 2ULL, uint64_t(nc) * H * 2ULL),
                    taps[2].view().slice(uint64_t(row_off[b]) * H * 2ULL, uint64_t(nc) * H * 2ULL),
                    taps[3].view().slice(uint64_t(row_off[b]) * H * 2ULL, uint64_t(nc) * H * 2ULL),
                    cat_sol.view(),
                };
                for (uint32_t l = 0; l < 5u; ++l) {
                    std::memcpy(static_cast<uint16_t*>(kv_in_s.host_ptr) + size_t(l) * nc * (2u * KVdim),
                                static_cast<const uint16_t*>(kv_in_b.host_ptr) + (size_t(l) * tot_c + c_cur) * (2u * KVdim),
                                size_t(nc) * (2u * KVdim) * 2u);
                }
                DfWkvP wp{nc, p0_s[b], Nkv, Hd, Rcap, 5u, eps, 10000.0f};
                const BufferView wb[7] = {
                    kv_in_s.view(), kn[0].view(), kn[1].view(), kn[2].view(), kn[3].view(), kn[4].view(), slabs_sol[b].view(),
                };
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_cat_solo, ceil_u(H / 8u, 64u), nc, 1u, 64u, 1u, 1u, cb, 5u, &cp, sizeof(cp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_wkv_solo, 2u * Nkv, nc, 5u, Hd, 1u, 1u, wb, 7u, &wp, sizeof(wp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                CHECK(std::memcmp(static_cast<const uint16_t*>(cat_bat.host_ptr) + size_t(c_cur) * 4u * H,
                                  cat_sol.host_ptr, size_t(nc) * 4u * H * 2u) == 0);
                CHECK(std::memcmp(slabs_bat[b].host_ptr, slabs_sol[b].host_ptr, slabs_sol[b].size) == 0);
                c_cur += nc;
            }
        }

        // Allocate 5 DISTINCT NVFP4 layer weight sets (~197 MB) + 32K FP8 head (75.5 MB) for honest uncached timing!
        struct LayerNvBufs {
            MetalBuffer qkv_w, qkv_sc, o_w, o_sc, gu_w, gu_sc, dn_w, dn_sc;
        };
        LayerNvBufs lbufs[5];
        uint32_t lcg = 0x9E3779B9u;
        auto fill_nvfp4 = [&](MetalBuffer& wb, MetalBuffer& scb, uint32_t rows, uint32_t cols) -> int {
            CHECK(dev->alloc_shared(uint64_t(rows) * (cols / 2u), 128ULL, &wb).ok());
            CHECK(dev->alloc_shared(uint64_t(rows) * (cols / 16u), 128ULL, &scb).ok());
            auto* wp = static_cast<uint8_t*>(wb.host_ptr);
            auto* sp = static_cast<uint8_t*>(scb.host_ptr);
            static constexpr uint8_t kNibPair[8] = {0x12u, 0x34u, 0x9Au, 0xBCu, 0x21u, 0x43u, 0xA9u, 0xCBu};
            static constexpr uint8_t kScPool[8]  = {0x24u, 0x28u, 0x2Cu, 0x30u, 0x26u, 0x2Au, 0x2Eu, 0x32u};
            const uint64_t nw = wb.size;
            for (uint64_t i = 0; i < nw; ++i) {
                lcg = lcg * 1664525u + 1013904223u;
                wp[i] = kNibPair[(lcg >> 29) & 7u];
            }
            const uint64_t ns = scb.size;
            for (uint64_t i = 0; i < ns; ++i) {
                lcg = lcg * 1664525u + 1013904223u;
                sp[i] = kScPool[(lcg >> 29) & 7u];
            }
            return 0;
        };
        for (uint32_t l = 0; l < 5u; ++l) {
            CHECK(fill_nvfp4(lbufs[l].qkv_w, lbufs[l].qkv_sc, QKVdim, H) == 0);
            CHECK(fill_nvfp4(lbufs[l].o_w,   lbufs[l].o_sc,   H,      Qdim) == 0);
            CHECK(fill_nvfp4(lbufs[l].gu_w,  lbufs[l].gu_sc,  2u * I, H) == 0);
            CHECK(fill_nvfp4(lbufs[l].dn_w,  lbufs[l].dn_sc,  H,      I) == 0);
        }

        MetalBuffer b_anc_e, b_mask_e, b_ln, b_x0, b_x1, b_x1_ref, b_n, b_c, b_dyn, b_bk, b_ss, b_ss_o, b_ss_ref;
        MetalBuffer b_kp_i8, b_kp_sc8, b_qkv, b_qkv_ref, b_qrot, b_qn, b_kn;
        MetalBuffer b_ml, b_acc, b_ao_f, b_ao_r, b_ctr, b_mid, b_mid_ref, b_hfin;
        MetalBuffer b_base_lg, b_base_lg_ref, b_fp8_w, b_fp8_sc;
        MetalBuffer b_s1i, b_s1v, b_cids, b_cbase, b_hp, b_pcb, b_scb, b_anc_id;
        MetalBuffer b_oids_b, b_oprb_b, b_ok_b, b_ocp_b, b_oids_s, b_oprb_s, b_ok_s, b_ocp_s;
        MetalBuffer b_slabs[B];

        CHECK(dev->alloc_shared(uint64_t(B) * H * 2ULL, 128ULL, &b_anc_e).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &b_mask_e).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &b_ln).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * H * 2ULL, 128ULL, &b_x0).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * H * 2ULL, 128ULL, &b_x1).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * H * 2ULL, 128ULL, &b_x1_ref).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * H * 2ULL, 128ULL, &b_n).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * H * 2ULL, 128ULL, &b_c).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * 4u * G * 2ULL, 128ULL, &b_dyn).ok());
        CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &b_bk).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * n_ss * sizeof(float), 128ULL, &b_ss).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * n_ss * sizeof(float), 128ULL, &b_ss_o).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * n_ss * sizeof(float), 128ULL, &b_ss_ref).ok());
        CHECK(dev->alloc_shared(uint64_t(4u * G) * H, 128ULL, &b_kp_i8).ok());
        CHECK(dev->alloc_shared(uint64_t(4u * G) * sizeof(float), 128ULL, &b_kp_sc8).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * QKVdim * 2ULL, 128ULL, &b_qkv).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * QKVdim * 2ULL, 128ULL, &b_qkv_ref).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * Qdim * 2ULL, 128ULL, &b_qrot).ok());
        CHECK(dev->alloc_shared(uint64_t(Hd) * 2ULL, 128ULL, &b_qn).ok());
        CHECK(dev->alloc_shared(uint64_t(Hd) * 2ULL, 128ULL, &b_kn).ok());
        CHECK(dev->alloc_shared(2ULL * Nq * Mmax * sizeof(float) * 2ULL, 128ULL, &b_ml).ok());
        CHECK(dev->alloc_shared(2ULL * Nq * Mmax * Hd * sizeof(float), 128ULL, &b_acc).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * Qdim * 2ULL, 128ULL, &b_ao_f).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * Qdim * 2ULL, 128ULL, &b_ao_r).ok());
        CHECK(dev->alloc_shared(1024ULL, 128ULL, &b_ctr).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * I * 2ULL, 128ULL, &b_mid).ok());
        CHECK(dev->alloc_shared(uint64_t(Mmax) * I * 2ULL, 128ULL, &b_mid_ref).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * H * 2ULL, 128ULL, &b_hfin).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * V32k * 2ULL, 128ULL, &b_base_lg).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * V32k * 2ULL, 128ULL, &b_base_lg_ref).ok());
        CHECK(dev->alloc_shared(uint64_t(V32k) * H, 128ULL, &b_fp8_w).ok());
        CHECK(dev->alloc_shared(uint64_t(V32k) * sizeof(float), 128ULL, &b_fp8_sc).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * 16u * 16u * sizeof(int32_t), 128ULL, &b_s1i).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * 16u * 16u * sizeof(float), 128ULL, &b_s1v).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * 16u * sizeof(int32_t), 128ULL, &b_cids).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * 16u * sizeof(float), 128ULL, &b_cbase).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * Rank * sizeof(float), 128ULL, &b_hp).ok());
        CHECK(dev->alloc_shared(uint64_t(Vcb) * Rank * 2ULL, 128ULL, &b_pcb).ok());
        CHECK(dev->alloc_shared(uint64_t(Vcb) * Rank * 2ULL, 128ULL, &b_scb).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * sizeof(int32_t), 128ULL, &b_anc_id).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * 4u * sizeof(int32_t), 128ULL, &b_oids_b).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * 4u * sizeof(float), 128ULL, &b_oprb_b).ok());
        CHECK(dev->alloc_shared(uint64_t(B) * sizeof(uint32_t), 128ULL, &b_ok_b).ok());
        CHECK(dev->alloc_shared(uint64_t(MpropMax) * 16u * sizeof(float), 128ULL, &b_ocp_b).ok());
        CHECK(dev->alloc_shared(4u * sizeof(int32_t), 128ULL, &b_oids_s).ok());
        CHECK(dev->alloc_shared(4u * sizeof(float), 128ULL, &b_oprb_s).ok());
        CHECK(dev->alloc_shared(sizeof(uint32_t), 128ULL, &b_ok_s).ok());
        CHECK(dev->alloc_shared(4u * 16u * sizeof(float), 128ULL, &b_ocp_s).ok());
        std::memset(b_ctr.host_ptr, 0, b_ctr.size);

        for (uint32_t b = 0; b < B; ++b) {
            CHECK(dev->alloc_shared(5ULL * 2ULL * Rcap * KVdim * 2ULL, 128ULL, &b_slabs[b]).ok());
            auto* sp = static_cast<uint16_t*>(b_slabs[b].host_ptr);
            for (uint32_t i = 0; i < 5u * 2u * Rcap * KVdim; ++i)
                sp[i] = f32_to_bf16_u16(0.03f * float(int((i * 5u + b * 11u) % 13u) - 6));
            for (uint32_t c = 0; c < H; ++c)
                static_cast<uint16_t*>(b_anc_e.host_ptr)[size_t(b) * H + c] =
                    f32_to_bf16_u16(0.05f * float(int((c * 7u + b * 3u) % 15u) - 7));
            static_cast<int32_t*>(b_anc_id.host_ptr)[b] = int32_t(10u + b * 7u);
        }
        for (uint32_t c = 0; c < H; ++c) {
            static_cast<uint16_t*>(b_mask_e.host_ptr)[c] = f32_to_bf16_u16(0.04f * float(int((c * 3u) % 11u) - 5));
            static_cast<uint16_t*>(b_ln.host_ptr)[c]     = f32_to_bf16_u16(1.0f + 0.01f * float(c % 17u));
        }
        for (uint32_t i = 0; i < 4u * H; ++i) static_cast<uint16_t*>(b_bk.host_ptr)[i] = f32_to_bf16_u16(0.1f * float(int(i % 7u) - 3));
        for (uint32_t i = 0; i < Hd; ++i) {
            static_cast<uint16_t*>(b_qn.host_ptr)[i] = f32_to_bf16_u16(1.0f + 0.01f * float(i % 9u));
            static_cast<uint16_t*>(b_kn.host_ptr)[i] = f32_to_bf16_u16(1.0f - 0.01f * float(i % 7u));
        }
        for (uint32_t i = 0; i < 4u * G * H; ++i) static_cast<int8_t*>(b_kp_i8.host_ptr)[i] = int8_t(int((i * 5u) % 21u) - 10);
        for (uint32_t i = 0; i < 4u * G; ++i) static_cast<float*>(b_kp_sc8.host_ptr)[i] = 0.004f * float((i % 7u) + 1u);
        static constexpr uint8_t kFp8Pool[8] = {0x28u, 0x30u, 0x38u, 0x40u, 0xA8u, 0xB0u, 0xB8u, 0xC0u};
        for (uint64_t i = 0; i < uint64_t(V32k) * H; ++i) {
            lcg = lcg * 1664525u + 1013904223u;
            static_cast<uint8_t*>(b_fp8_w.host_ptr)[i] = kFp8Pool[(lcg >> 29) & 7u];
        }
        for (uint32_t r = 0; r < V32k; ++r)
            static_cast<float*>(b_fp8_sc.host_ptr)[r] = (0.04f + 0.005f * float(r % 7u)) / 256.0f;
        for (uint32_t i = 0; i < Vcb * Rank; ++i) {
            static_cast<uint16_t*>(b_pcb.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 3u) % 9u) - 4));
            static_cast<uint16_t*>(b_scb.host_ptr)[i] = f32_to_bf16_u16(0.03f * float(int((i * 5u) % 9u) - 4));
        }

        const float sc2_nv = 0.012f;
        uint32_t sc2_bits = 0u;
        std::memcpy(&sc2_bits, &sc2_nv, sizeof(sc2_bits));

        for (uint32_t Kd : {2u, 3u}) {
            const uint32_t T      = Kd + 1u;     // 3 or 4
            const uint32_t M_tot  = B * T;       // 48 or 64
            const uint32_t M_prop = B * Kd;      // 32 or 48
            const MetalPipeline& pl_lin_m  = (M_tot == 48u) ? pl_nv_lin48 : pl_nv_lin64;
            const MetalPipeline& pl_sw_m   = (M_tot == 48u) ? pl_nv_sw48  : pl_nv_sw64;
            const MetalPipeline& pl_pcn_m  = (M_tot == 48u) ? pl_nv_pcn48 : pl_nv_pcn64;
            const MetalPipeline& pl_head_m = (M_prop == 32u) ? pl_fp8_32  : pl_fp8_48;

            DfBlkInP bip{H, M_tot, T, eps_bits};
            const BufferView bib[5] = {b_anc_e.view(), b_mask_e.view(), b_ln.view(), b_x0.view(), b_n.view()};
            DfKpP kpp0{M_tot, H, G, 2u, T, 1u, 0u, eps_bits};
            DfKpP kpp_ss{M_tot, H, G, 2u, T, 1u, (n_ss << 8u), eps_bits};
            const BufferView kpb0[8] = {b_n.view(), b_ss.view(), b_ln.view(), b_kp_i8.view(), b_kp_sc8.view(), b_bk.view(), b_dyn.view(), b_c.view()};
            const BufferView kpb1_o[8] = {b_x1.view(), b_ss_o.view(), b_ln.view(), b_kp_i8.view(), b_kp_sc8.view(), b_bk.view(), b_dyn.view(), b_c.view()};
            const BufferView kpb1[8] = {b_x1.view(), b_ss.view(), b_ln.view(), b_kp_i8.view(), b_kp_sc8.view(), b_bk.view(), b_dyn.view(), b_c.view()};
            const BufferView kpb_nx[8] = {b_x0.view(), b_ss.view(), b_ln.view(), b_kp_i8.view(), b_kp_sc8.view(), b_bk.view(), b_dyn.view(), b_c.view()};
            DfNvLinP qkvp{M_tot, QKVdim, H, Qdim, Qdim + KVdim, 0u, 0u, 0u, sc2_nv, sc2_nv * 1.1f, sc2_nv * 0.9f, 0.0f};
            DfRopeP rp{T, Nq, Nkv, Hd, Rcap, B, 0u, 0u, eps, 10000.0f, {}};
            DfAttnP ap{T, Nq, Nkv, Hd, Rcap, Win, 2u, B, 0u, 1.0f / std::sqrt(float(Hd)), {}, {}, {}};
            BufferView rbufs[20], afbufs[21], as1bufs[19];
            rbufs[0] = b_qkv.view(); rbufs[1] = b_qn.view(); rbufs[2] = b_kn.view(); rbufs[3] = b_qrot.view();
            afbufs[0] = b_qrot.view(); afbufs[1] = b_ml.view(); afbufs[2] = b_acc.view(); afbufs[3] = b_ao_f.view(); afbufs[4] = b_ctr.view().slice(0u, 1024u);
            as1bufs[0] = b_qrot.view(); as1bufs[1] = b_ml.view(); as1bufs[2] = b_acc.view();
            for (uint32_t b = 0; b < B; ++b) {
                rp.pos0[b] = 200u + b * 4u;
                ap.pos0[b] = 200u + b * 4u;
                ap.vlo[b]  = 0u;
                ap.nsp[b]  = 2u;
                rbufs[4u + b]   = b_slabs[b].view();
                afbufs[5u + b]  = b_slabs[b].view();
                as1bufs[3u + b] = b_slabs[b].view();
            }
            const BufferView acbbufs[3] = {b_ml.view(), b_acc.view(), b_ao_r.view()};
            // Notice: for T=3, pack_k=15 makes BM=16 reference align on stream boundaries (multiple of 3)!
            const uint32_t ref_mstride = (16u / T) * T; // 15 for T=3, 16 for T=4
            DfPcnP pcn_o{M_tot, H, Qdim, 1u, H, 4u, G, 2u, T, 0u, eps, sc2_bits};
            DfPcnP pcn_o_ref{M_tot, H, Qdim, 1u, H, 4u, G, 2u, T, ref_mstride, eps, sc2_bits};
            DfNvLinP swp{M_tot, I, H, I, 2u * I, 0u, 0u, 0u, sc2_nv, sc2_nv * 0.95f, 1.0f, 0.0f};
            DfPcnP pcn_d{M_tot, H, I, 1u, H, 4u, G, 2u, T, 0u, eps, sc2_bits};
            DfNormP fnp{M_prop, H, 0u, eps, T, Kd, n_ss, M_tot};
            const BufferView fnb[4] = {b_x0.view(), b_ss.view(), b_ln.view(), b_hfin.view()};
            Fp8UnemP fp8p{M_prop, V32k, H, 0u, 1u, 0u, 1.0f, 0u};
            const BufferView fp8b[4]     = {b_hfin.view(), b_fp8_w.view(), b_fp8_sc.view(), b_base_lg.view()};
            const BufferView fp8b_ref[4] = {b_hfin.view(), b_fp8_w.view(), b_fp8_sc.view(), b_base_lg_ref.view()};
            DfTop16P t16p{V32k, M_prop, 16u, V32k};
            const BufferView t16_b1[3] = {b_base_lg.view(), b_s1i.view(), b_s1v.view()};
            const BufferView t16_b2[4] = {b_s1i.view(), b_s1v.view(), b_cids.view(), b_cbase.view()};

            // 1) Multi-M NVFP4 & FP8 parity vs BM=16 baselines + Q16 attn parity + ctr==0!
            const BufferView qkv_b[4]     = {b_c.view(), lbufs[0].qkv_w.view(), lbufs[0].qkv_sc.view(), b_qkv.view()};
            const BufferView qkv_b_ref[4] = {b_c.view(), lbufs[0].qkv_w.view(), lbufs[0].qkv_sc.view(), b_qkv_ref.view()};
            const BufferView pcno_b[8]    = {b_ao_f.view(), lbufs[0].o_w.view(), lbufs[0].o_sc.view(), b_bk.view(), b_dyn.view(), b_x0.view(), b_x1.view(), b_ss_o.view()};
            const BufferView pcno_ref[8]  = {b_ao_f.view(), lbufs[0].o_w.view(), lbufs[0].o_sc.view(), b_bk.view(), b_dyn.view(), b_x0.view(), b_x1_ref.view(), b_ss_ref.view()};
            const BufferView sw_b[4]      = {b_c.view(), lbufs[0].gu_w.view(), lbufs[0].gu_sc.view(), b_mid.view()};
            const BufferView sw_b_ref[4]  = {b_c.view(), lbufs[0].gu_w.view(), lbufs[0].gu_sc.view(), b_mid_ref.view()};
            const BufferView pcnd_b[8]    = {b_mid.view(), lbufs[0].dn_w.view(), lbufs[0].dn_sc.view(), b_bk.view(), b_dyn.view(), b_x1.view(), b_x0.view(), b_ss.view()};

            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_build_ln, M_tot, 1u, 1u, 256u, 1u, 1u, bib, 5u, &bip, sizeof(bip));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_ln_kp_i8, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb0, 8u, &kpp0, sizeof(kpp0));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_lin_m,  ceil_u(QKVdim, 32u), 1u, 1u, 128u, 1u, 1u, qkv_b, 4u, &qkvp, sizeof(qkvp));
            stream->dispatch_threadgroups(pl_nv_lin, ceil_u(QKVdim, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, qkv_b_ref, 4u, &qkvp, sizeof(qkvp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_rope_b, Nq + 2u * Nkv, T, B, Hd, 1u, 1u, rbufs, 20u, &rp, sizeof(rp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_attn_fq16, Nkv, 2u, B, 128u, 1u, 1u, afbufs, 21u, &ap, sizeof(ap));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_attn_s1, Nkv, 2u, B, 128u, 1u, 1u, as1bufs, 19u, &ap, sizeof(ap));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_attn_cb, Nq, T, B, Hd, 1u, 1u, acbbufs, 3u, &ap, sizeof(ap));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_pcn_m,  ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, pcno_b, 8u, &pcn_o, sizeof(pcn_o));
            stream->dispatch_threadgroups(pl_nv_pcn, ceil_u(H, 16u), ceil_u(M_tot, ref_mstride), 1u, 128u, 1u, 1u, pcno_ref, 8u, &pcn_o_ref, sizeof(pcn_o_ref));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_ln_kp_i8, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb1_o, 8u, &kpp_ss, sizeof(kpp_ss));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_sw_m,  ceil_u(I, 16u), 1u, 1u, 128u, 1u, 1u, sw_b, 4u, &swp, sizeof(swp));
            stream->dispatch_threadgroups(pl_nv_sw, ceil_u(I, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, sw_b_ref, 4u, &swp, sizeof(swp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_pcn_m, ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, pcnd_b, 8u, &pcn_d, sizeof(pcn_d));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_fnorm_pk, ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, fnb, 4u, &fnp, sizeof(fnp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_head_m, ceil_u(V32k, 32u), 1u, 1u, 128u, 1u, 1u, fp8b, 4u, &fp8p, sizeof(fp8p));
            stream->dispatch_threadgroups(pl_fp8_16, ceil_u(V32k, 32u), ceil_u(M_prop, 16u), 1u, 128u, 1u, 1u, fp8b_ref, 4u, &fp8p, sizeof(fp8p));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t16_s1, 16u, M_prop, 1u, 256u, 1u, 1u, t16_b1, 3u, &t16p, sizeof(t16p));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_t16_s2, M_prop, 1u, 1u, 256u, 1u, 1u, t16_b2, 4u, &t16p, sizeof(t16p));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            auto max_bf16_diff = [&](const MetalBuffer& a, const MetalBuffer& b, uint32_t n) -> float {
                float md = 0.0f;
                const auto* pa = static_cast<const uint16_t*>(a.host_ptr);
                const auto* pb = static_cast<const uint16_t*>(b.host_ptr);
                for (uint32_t i = 0; i < n; ++i) {
                    const float fa = bf16_u16_to_f32(pa[i]), fb = bf16_u16_to_f32(pb[i]);
                    CHECK(std::isfinite(fa) && std::isfinite(fb));
                    md = std::max(md, std::fabs(fa - fb));
                }
                return md;
            };
            const float d_qkv  = max_bf16_diff(b_qkv,     b_qkv_ref,     M_tot * QKVdim);
            const float d_attn = max_bf16_diff(b_ao_f,    b_ao_r,        M_tot * Qdim);
            const float d_pcn  = max_bf16_diff(b_x1,      b_x1_ref,      M_tot * H);
            const float d_sw   = max_bf16_diff(b_mid,     b_mid_ref,     M_tot * I);
            const float d_head = max_bf16_diff(b_base_lg, b_base_lg_ref, M_prop * V32k);
            float d_ss = 0.0f;
            for (uint32_t i = 0; i < M_tot * n_ss; ++i) {
                const float fa = static_cast<const float*>(b_ss_o.host_ptr)[i];
                const float fb = static_cast<const float*>(b_ss_ref.host_ptr)[i];
                CHECK(std::isfinite(fa) && std::isfinite(fb));
                d_ss = std::max(d_ss, std::fabs(fa - fb));
            }
            CHECK(d_qkv  < 1e-2f);
            CHECK(d_attn < 1e-2f);
            CHECK(d_pcn  < 1e-2f);
            CHECK(d_ss   < 1e-2f);
            CHECK(d_sw   < 2e-2f);
            CHECK(d_head < 1e-2f);
            for (uint32_t c = 0; c < 256u; ++c) CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[c] == 0u);
            for (uint32_t m = 0; m < M_prop; ++m) {
                const auto* ci = static_cast<const int32_t*>(b_cids.host_ptr) + size_t(m) * 16u;
                const auto* cv = static_cast<const float*>(b_cbase.host_ptr) + size_t(m) * 16u;
                CHECK(ci[0] >= 0 && uint32_t(ci[0]) < V32k && std::isfinite(cv[0]));
                for (uint32_t j = 1u; j < 16u; ++j) CHECK(cv[j - 1u] >= cv[j] - 1e-5f);
            }

            // 2) Verify dflash_candidate_select_probs_batch at B=16, K=2/3 bit-exact vs 16 solo calls!
            for (uint32_t m = 0; m < M_prop; ++m) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    static_cast<int32_t*>(b_cids.host_ptr)[m * 16u + j] = (j == 0u && ((m % 5u) == 2u)) ? int32_t(kTokEos) : int32_t(100u + (m * 13u + j) % 300u);
                    static_cast<float*>(b_cbase.host_ptr)[m * 16u + j]  = 4.2f - 0.3f * float(j) + 0.04f * float(m % 7u);
                }
                for (uint32_t k = 0; k < Rank; ++k)
                    static_cast<float*>(b_hp.host_ptr)[m * Rank + k] = 0.02f * float(int((m * 11u + k * 7u) % 11u) - 5);
            }
            DfSelBatP sbp{};
            sbp.K_draft = Kd; sbp.top_k = 16u; sbp.rank = Rank; sbp.batch_count = B; sbp.out_stride = 4u;
            sbp.eos_token_id = int32_t(kTokEos); sbp.ignore_eos_mask = 0x5A5Au; sbp.min_draft_k = 1u;
            sbp.vocab_cb = Vcb; sbp.softcap = 30.0f; sbp.step_tau = 0.0f; sbp.cum_cut = 0.0f;
            static constexpr float kStTemps[4] = {0.0f, 0.7f, 1.0f, 1.15f};
            for (uint32_t b = 0; b < B; ++b) {
                const uint64_t sd = 0x123456789ABC0000ULL + uint64_t(b) * 1301ULL + uint64_t(Kd) * 17ULL;
                sbp.anchor_pos[b]  = 80u + b * 9u;
                sbp.stream_temp[b] = kStTemps[b % 4u];
                sbp.seed_lo[b]     = uint32_t(sd & 0xFFFFFFFFu);
                sbp.seed_hi[b]     = uint32_t(sd >> 32u);
            }
            const BufferView sbb[10] = {
                b_cids.view(), b_cbase.view(), b_hp.view(), b_pcb.view(), b_scb.view(),
                b_anc_id.view(), b_oids_b.view(), b_oprb_b.view(), b_ok_b.view(), b_ocp_b.view(),
            };
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_sel_bat, B, 1u, 1u, 256u, 1u, 1u, sbb, 10u, &sbp, sizeof(sbp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            for (uint32_t b = 0; b < B; ++b) {
                DfSelP ssp{};
                ssp.K_draft = Kd; ssp.top_k = 16u; ssp.rank = Rank;
                ssp.anchor_pos = sbp.anchor_pos[b]; ssp.seed_lo = sbp.seed_lo[b]; ssp.seed_hi = sbp.seed_hi[b];
                ssp.eos_token_id = int32_t(kTokEos); ssp.ignore_eos = (sbp.ignore_eos_mask >> b) & 1u;
                ssp.softcap = 30.0f; ssp.temperature = sbp.stream_temp[b];
                ssp.batch_count = 1u; ssp.out_stride = 4u; ssp.min_draft_k = 1u; ssp.vocab_cb = Vcb;
                const BufferView ssb[10] = {
                    b_cids.view().slice(uint64_t(b) * Kd * 16u * sizeof(int32_t), uint64_t(Kd) * 16u * sizeof(int32_t)),
                    b_cbase.view().slice(uint64_t(b) * Kd * 16u * sizeof(float),  uint64_t(Kd) * 16u * sizeof(float)),
                    b_hp.view().slice(uint64_t(b) * Kd * Rank * sizeof(float),    uint64_t(Kd) * Rank * sizeof(float)),
                    b_pcb.view(), b_scb.view(),
                    b_anc_id.view().slice(uint64_t(b) * sizeof(int32_t), sizeof(int32_t)),
                    b_oids_s.view(), b_oprb_s.view(), b_ok_s.view(), b_ocp_s.view(),
                };
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_sel_solo, 1u, 1u, 1u, 256u, 1u, 1u, ssb, 10u, &ssp, sizeof(ssp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());

                const uint32_t kb = static_cast<const uint32_t*>(b_ok_b.host_ptr)[b];
                CHECK(kb == static_cast<const uint32_t*>(b_ok_s.host_ptr)[0]);
                for (uint32_t j = 0; j < kb; ++j) {
                    CHECK(static_cast<const int32_t*>(b_oids_b.host_ptr)[b * 4u + j] == static_cast<const int32_t*>(b_oids_s.host_ptr)[j]);
                    CHECK(static_cast<const float*>(b_oprb_b.host_ptr)[b * 4u + j]   == static_cast<const float*>(b_oprb_s.host_ptr)[j]);
                }
                for (uint32_t j = 0; j < Kd * 16u; ++j) {
                    CHECK(static_cast<const float*>(b_ocp_b.host_ptr)[(b * Kd) * 16u + j] == static_cast<const float*>(b_ocp_s.host_ptr)[j]);
                }
            }

            // 3) Honest 5-DISTINCT-layer NVFP4 + 32K FP8 head timing (Paired ABBA: v0.6.0 Hybrid vs BM=16!)
            //    v0.6.0 Hybrid = M5 Max empirical winners: QKV=MultiM, Attn=fq16, Pcn=BM16(m_stride), SwiGLU=BM16, Head=m48(M>32)/BM16(M<=32).
            auto run_5l_once = [&](bool use_hybrid) -> double {
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_build_ln, M_tot, 1u, 1u, 256u, 1u, 1u, bib, 5u, &bip, sizeof(bip));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                DfPcnP pcn_d_ref = pcn_d;
                pcn_d_ref.pack_k = ref_mstride;
                for (uint32_t l = 0; l < 5u; ++l) {
                    rp.layer = l; ap.layer = l;
                    const BufferView l_qkv[4]  = {b_c.view(),    lbufs[l].qkv_w.view(), lbufs[l].qkv_sc.view(), b_qkv.view()};
                    const BufferView l_pcno[8] = {b_ao_f.view(), lbufs[l].o_w.view(),   lbufs[l].o_sc.view(),   b_bk.view(), b_dyn.view(), b_x0.view(), b_x1.view(), b_ss.view()};
                    const BufferView l_sw[4]   = {b_c.view(),    lbufs[l].gu_w.view(),  lbufs[l].gu_sc.view(),  b_mid.view()};
                    const BufferView l_pcnd[8] = {b_mid.view(),  lbufs[l].dn_w.view(),  lbufs[l].dn_sc.view(),  b_bk.view(), b_dyn.view(), b_x1.view(), b_x0.view(), b_ss.view()};

                    stream->dispatch_threadgroups(pl_ln_kp_i8, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u,
                                                  (l == 0u) ? kpb0 : kpb_nx, 8u, (l == 0u) ? &kpp0 : &kpp_ss, sizeof(kpp0));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    if (use_hybrid) {
                        stream->dispatch_threadgroups(pl_lin_m, ceil_u(QKVdim, 32u), 1u, 1u, 128u, 1u, 1u, l_qkv, 4u, &qkvp, sizeof(qkvp));
                    } else {
                        stream->dispatch_threadgroups(pl_nv_lin, ceil_u(QKVdim, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, l_qkv, 4u, &qkvp, sizeof(qkvp));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_rope_b, Nq + 2u * Nkv, T, B, Hd, 1u, 1u, rbufs, 20u, &rp, sizeof(rp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_attn_fq16, Nkv, 2u, B, 128u, 1u, 1u, afbufs, 21u, &ap, sizeof(ap));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_nv_pcn, ceil_u(H, 16u), ceil_u(M_tot, ref_mstride), 1u, 128u, 1u, 1u, l_pcno, 8u, &pcn_o_ref, sizeof(pcn_o_ref));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_ln_kp_i8, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb1, 8u, &kpp_ss, sizeof(kpp_ss));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_nv_sw, ceil_u(I, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, l_sw, 4u, &swp, sizeof(swp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_nv_pcn, ceil_u(H, 16u), ceil_u(M_tot, ref_mstride), 1u, 128u, 1u, 1u, l_pcnd, 8u, &pcn_d_ref, sizeof(pcn_d_ref));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                stream->dispatch_threadgroups(pl_fnorm_pk, ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, fnb, 4u, &fnp, sizeof(fnp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                if (use_hybrid && M_prop > 32u) {
                    stream->dispatch_threadgroups(pl_head_m, ceil_u(V32k, 32u), 1u, 1u, 128u, 1u, 1u, fp8b, 4u, &fp8p, sizeof(fp8p));
                } else {
                    stream->dispatch_threadgroups(pl_fp8_16, ceil_u(V32k, 32u), ceil_u(M_prop, 16u), 1u, 128u, 1u, 1u, fp8b, 4u, &fp8p, sizeof(fp8p));
                }
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_t16_s1, 16u, M_prop, 1u, 256u, 1u, 1u, t16_b1, 3u, &t16p, sizeof(t16p));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_t16_s2, M_prop, 1u, 1u, 256u, 1u, 1u, t16_b2, 4u, &t16p, sizeof(t16p));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_sel_bat, B, 1u, 1u, 256u, 1u, 1u, sbb, 10u, &sbp, sizeof(sbp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double draft_hybrid_us = 0.0, draft_bm16_us = 0.0;
            constexpr int kAbbaCycles = 6;
            for (int c = 0; c < kAbbaCycles; ++c) {
                const double a0 = run_5l_once(true);
                const double b0 = run_5l_once(false);
                const double b1 = run_5l_once(false);
                const double a1 = run_5l_once(true);
                if (c > 0) {
                    draft_hybrid_us += 0.5 * (a0 + a1);
                    draft_bm16_us   += 0.5 * (b0 + b1);
                }
            }
            draft_hybrid_us /= double(kAbbaCycles - 1);
            draft_bm16_us   /= double(kAbbaCycles - 1);

            // Per-stage micro-breakdown (5 distinct layers + 32K head) to see exact M5 Max winners!
            auto time_stage = [&](auto&& fn) -> double {
                double s_us = 0.0;
                for (int it = 0; it <= 5; ++it) {
                    CHECK(stream->begin_frame().ok());
                    fn();
                    CHECK(stream->commit(&ev).ok());
                    CHECK(stream->wait_event(ev).ok());
                    if (it > 0) s_us += stream->last_gpu_duration_us();
                }
                return s_us / 5.0;
            };
            MetalPipeline pl_nv_lin32, pl_nv_sw32;
            CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_m32", &pl_nv_lin32).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_m32", &pl_nv_sw32).ok());
            const double t_qkv16 = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bv[4] = {b_c.view(), lbufs[l].qkv_w.view(), lbufs[l].qkv_sc.view(), b_qkv.view()};
                    stream->dispatch_threadgroups(pl_nv_lin, ceil_u(QKVdim, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, bv, 4u, &qkvp, sizeof(qkvp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_qkv32 = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bv[4] = {b_c.view(), lbufs[l].qkv_w.view(), lbufs[l].qkv_sc.view(), b_qkv.view()};
                    stream->dispatch_threadgroups(pl_nv_lin32, ceil_u(QKVdim, 32u), ceil_u(M_tot, 32u), 1u, 128u, 1u, 1u, bv, 4u, &qkvp, sizeof(qkvp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_qkvm = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bv[4] = {b_c.view(), lbufs[l].qkv_w.view(), lbufs[l].qkv_sc.view(), b_qkv.view()};
                    stream->dispatch_threadgroups(pl_lin_m, ceil_u(QKVdim, 32u), 1u, 1u, 128u, 1u, 1u, bv, 4u, &qkvp, sizeof(qkvp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_sw16 = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bv[4] = {b_c.view(), lbufs[l].gu_w.view(), lbufs[l].gu_sc.view(), b_mid.view()};
                    stream->dispatch_threadgroups(pl_nv_sw, ceil_u(I, 32u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, bv, 4u, &swp, sizeof(swp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_sw32 = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bv[4] = {b_c.view(), lbufs[l].gu_w.view(), lbufs[l].gu_sc.view(), b_mid.view()};
                    stream->dispatch_threadgroups(pl_nv_sw32, ceil_u(I, 16u), ceil_u(M_tot, 32u), 1u, 128u, 1u, 1u, bv, 4u, &swp, sizeof(swp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_swm = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bv[4] = {b_c.view(), lbufs[l].gu_w.view(), lbufs[l].gu_sc.view(), b_mid.view()};
                    stream->dispatch_threadgroups(pl_sw_m, ceil_u(I, 16u), 1u, 1u, 128u, 1u, 1u, bv, 4u, &swp, sizeof(swp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_pcn16 = time_stage([&]() {
                DfPcnP pcn_d_ref = pcn_d;
                pcn_d_ref.pack_k = ref_mstride;
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bvo[8] = {b_ao_f.view(), lbufs[l].o_w.view(), lbufs[l].o_sc.view(), b_bk.view(), b_dyn.view(), b_x0.view(), b_x1.view(), b_ss.view()};
                    const BufferView bvd[8] = {b_mid.view(), lbufs[l].dn_w.view(), lbufs[l].dn_sc.view(), b_bk.view(), b_dyn.view(), b_x1.view(), b_x0.view(), b_ss.view()};
                    stream->dispatch_threadgroups(pl_nv_pcn, ceil_u(H, 16u), ceil_u(M_tot, ref_mstride), 1u, 128u, 1u, 1u, bvo, 8u, &pcn_o_ref, sizeof(pcn_o_ref));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_nv_pcn, ceil_u(H, 16u), ceil_u(M_tot, ref_mstride), 1u, 128u, 1u, 1u, bvd, 8u, &pcn_d_ref, sizeof(pcn_d_ref));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_pcnm = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    const BufferView bvo[8] = {b_ao_f.view(), lbufs[l].o_w.view(), lbufs[l].o_sc.view(), b_bk.view(), b_dyn.view(), b_x0.view(), b_x1.view(), b_ss.view()};
                    const BufferView bvd[8] = {b_mid.view(), lbufs[l].dn_w.view(), lbufs[l].dn_sc.view(), b_bk.view(), b_dyn.view(), b_x1.view(), b_x0.view(), b_ss.view()};
                    stream->dispatch_threadgroups(pl_pcn_m, ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, bvo, 8u, &pcn_o, sizeof(pcn_o));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_pcn_m, ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, bvd, 8u, &pcn_d, sizeof(pcn_d));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_attnf = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    ap.layer = l;
                    stream->dispatch_threadgroups(pl_attn_fq16, Nkv, 2u, B, 128u, 1u, 1u, afbufs, 21u, &ap, sizeof(ap));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_attns = time_stage([&]() {
                for (uint32_t l = 0; l < 5u; ++l) {
                    ap.layer = l;
                    stream->dispatch_threadgroups(pl_attn_s1, Nkv, 2u, B, 128u, 1u, 1u, as1bufs, 19u, &ap, sizeof(ap));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_attn_cb, Nq, T, B, Hd, 1u, 1u, acbbufs, 3u, &ap, sizeof(ap));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_kp = time_stage([&]() {
                for (uint32_t l = 0; l < 10u; ++l) {
                    stream->dispatch_threadgroups(pl_ln_kp_i8, ceil_u(G, 4u), ceil_u(M_tot, 16u), 1u, 128u, 1u, 1u, kpb1, 8u, &kpp_ss, sizeof(kpp_ss));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
            });
            const double t_hd16 = time_stage([&]() {
                stream->dispatch_threadgroups(pl_fp8_16, ceil_u(V32k, 32u), ceil_u(M_prop, 16u), 1u, 128u, 1u, 1u, fp8b, 4u, &fp8p, sizeof(fp8p));
            });
            const double t_hdm = time_stage([&]() {
                stream->dispatch_threadgroups(pl_head_m, ceil_u(V32k, 32u), 1u, 1u, 128u, 1u, 1u, fp8b, 4u, &fp8p, sizeof(fp8p));
            });
            const double t_tail = time_stage([&]() {
                stream->dispatch_threadgroups(pl_fnorm_pk, ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, fnb, 4u, &fnp, sizeof(fnp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_t16_s1, 16u, M_prop, 1u, 256u, 1u, 1u, t16_b1, 3u, &t16p, sizeof(t16p));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_t16_s2, M_prop, 1u, 1u, 256u, 1u, 1u, t16_b2, 4u, &t16p, sizeof(t16p));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_sel_bat, B, 1u, 1u, 256u, 1u, 1u, sbb, 10u, &sbp, sizeof(sbp));
            });
            std::printf("  [V060.1b] B=16 K=%u (M=%u, M_prop=%u) DFlash2 NVFP4+FP832K+Ingest parity OK "
                        "(qkv=%.4f, attn=%.4f, pcn=%.4f, sw=%.4f, head=%.4f, ctr=0, sel=0-bit-diff) | "
                        "5L+32K ABBA: Hybrid=%.1f us (%.2f ms) vs BM16=%.1f us (%.2fx)\n",
                        Kd, M_tot, M_prop, d_qkv, d_attn, d_pcn, d_sw, d_head,
                        draft_hybrid_us, draft_hybrid_us * 1e-3, draft_bm16_us,
                        draft_bm16_us / std::max(draft_hybrid_us, 1e-6));
            std::printf("    [V060.1b-STAGES M=%u] 5xQKV(16=%.0f 32=%.0f M=%.0f) 5xSw(16=%.0f 32=%.0f M=%.0f) "
                        "10xPcn(16=%.0f M=%.0f) 5xAttn(fq16=%.0f s1cb=%.0f) 10xKP=%.0f Head32K(16=%.0f M=%.0f) Tail=%.0f us\n",
                        M_tot, t_qkv16, t_qkv32, t_qkvm, t_sw16, t_sw32, t_swm,
                        t_pcn16, t_pcnm, t_attnf, t_attns, t_kp, t_hd16, t_hdm, t_tail);
        }
    }

    // ------------------------------------------------------------------------
    // [V060.2] B=16 K=2 (R=48) & B=16 K=3 (R=64) Batched Greedy & Batched Mode B
    //          (T=1.0, uint64 row EOS masks on rows 32..63, deterministic seed repeatability, solo parity & latency)
    // ------------------------------------------------------------------------
    {
        GpuSampler sampler;
        CHECK(sampler.init(*dev).ok());
        CHECK(sampler.max_verify_rows() == 64u);
        CHECK(sampler.has_verify_mode_b_batch());

        constexpr uint32_t kV = kVocabSizeReal; // 200058
        constexpr uint32_t kB = 16u, kRmax = 64u;
        MetalBuffer b_lg, b_fd, b_fp, b_fb_a, b_fb_b, b_fb_c, b_fb_sol;
        CHECK(dev->alloc_shared(uint64_t(kRmax) * kV * sizeof(float), 128ULL, &b_lg).ok());
        CHECK(dev->alloc_shared(uint64_t(kRmax) * sizeof(int32_t), 128ULL, &b_fd).ok());
        CHECK(dev->alloc_shared(uint64_t(kRmax) * sizeof(float), 128ULL, &b_fp).ok());
        CHECK(dev->alloc_shared(uint64_t(kB) * sizeof(TokenFeedbackSlot), 128ULL, &b_fb_a).ok());
        CHECK(dev->alloc_shared(uint64_t(kB) * sizeof(TokenFeedbackSlot), 128ULL, &b_fb_b).ok());
        CHECK(dev->alloc_shared(uint64_t(kB) * sizeof(TokenFeedbackSlot), 128ULL, &b_fb_c).ok());
        CHECK(dev->alloc_shared(uint64_t(kB) * sizeof(TokenFeedbackSlot), 128ULL, &b_fb_sol).ok());

        for (uint32_t Kd : {2u, 3u}) {
            const uint32_t rcnt = Kd + 1u;   // 3 or 4
            const uint32_t R    = kB * rcnt; // 48 or 64

            auto* lg = static_cast<float*>(b_lg.host_ptr);
            auto* fd = static_cast<int32_t*>(b_fd.host_ptr);
            auto* fp = static_cast<float*>(b_fp.host_ptr);
            std::fill(lg, lg + size_t(R) * kV, -1e4f);

            // --- Part A: Batched Greedy Verify (R=48 / R=64) with uint64 row EOS masks on rows 32..63 ---
            uint32_t row_offsets[kB]{}, row_counts[kB]{}, pos0s[kB]{};
            uint64_t row_ig_mask = 0ULL;
            for (uint32_t b = 0; b < kB; ++b) {
                const uint32_t r0 = b * rcnt;
                row_offsets[b] = r0;
                row_counts[b]  = rcnt;
                pos0s[b]       = 100u + b * 7u;
                // Specifically stress rows >= 32 (b >= 11 for R=48, b >= 8 for R=64)!
                if ((b & 3u) == 0u) {
                    // All drafts accepted + bonus token; row r0+Kd has EOS huge & MASKED via 64-bit mask!
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t r = r0 + l;
                        const int32_t tok = int32_t(1000u + b * 10u + l);
                        lg[size_t(r) * kV + uint32_t(tok)] = 9.0f;
                        if (l == Kd) {
                            lg[size_t(r) * kV + kTokEos] = 28.0f;
                            row_ig_mask |= (1ULL << r); // MUST mask EOS even when r >= 32!
                        }
                        fd[r] = (l < Kd) ? tok : -1;
                        fp[r] = 1.0f;
                    }
                } else if ((b & 3u) == 1u) {
                    // Row 0 masks EOS -> accepts draft[0]; row 1 allows EOS -> emits EOS & stops with eos_hit!
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t r = r0 + l;
                        const int32_t tok = int32_t(2000u + b * 10u + l);
                        lg[size_t(r) * kV + uint32_t(tok)] = 8.0f;
                        if (l == 0u) {
                            lg[size_t(r) * kV + kTokEos] = 28.0f;
                            row_ig_mask |= (1ULL << r); // row 0 masks EOS (including r >= 32!)
                        } else if (l == 1u) {
                            lg[size_t(r) * kV + kTokEos] = 28.0f; // row 1 allows EOS!
                        }
                        fd[r] = (l < Kd) ? tok : -1;
                        fp[r] = 1.0f;
                    }
                } else if ((b & 3u) == 2u) {
                    // Row 0 accepted, row 1 rejected (draft mismatch) -> emits 2 tokens, no EOS
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t r = r0 + l;
                        const int32_t tok = int32_t(3000u + b * 10u + l);
                        lg[size_t(r) * kV + uint32_t(tok)] = 9.0f;
                        fd[r] = (l == 0u) ? tok : ((l < Kd) ? (tok + 77) : -1);
                        fp[r] = 1.0f;
                    }
                } else {
                    // Row 0 allows EOS & EOS wins -> emits 1 token (EOS) and sets eos_hit!
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t r = r0 + l;
                        lg[size_t(r) * kV + kTokEos] = 26.0f;
                        lg[size_t(r) * kV + 4000u + b * 10u + l] = 4.0f;
                        fd[r] = (l < Kd) ? int32_t(kTokEos) : -1;
                        fp[r] = 1.0f;
                    }
                }
            }
            // Confirm we ACTUALLY set high bits (>= 32) in row_ig_mask!
            CHECK((row_ig_mask >> 32u) != 0ULL);

            CHECK(stream->begin_frame().ok());
            sampler.encode_batched_greedy_verify(
                *stream, b_lg.view(), R, kB, row_offsets, row_counts, pos0s, 30.0f,
                row_ig_mask, 0u, b_fd.view(), b_fb_a.view());
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            for (uint32_t b = 0; b < kB; ++b) {
                const uint32_t r0 = row_offsets[b];
                uint32_t solo_rm = 0u;
                for (uint32_t l = 0; l < rcnt; ++l) {
                    if ((row_ig_mask >> (r0 + l)) & 1ULL) solo_rm |= (1u << l);
                }
                SamplerDispatch sd{};
                sd.logits            = b_lg.view().slice(uint64_t(r0) * kV * sizeof(float), uint64_t(rcnt) * kV * sizeof(float));
                sd.draft_ids         = b_fd.view().slice(uint64_t(r0) * sizeof(int32_t), uint64_t(rcnt) * sizeof(int32_t));
                sd.out_feedback_slot = b_fb_sol.view().slice(uint64_t(b) * sizeof(TokenFeedbackSlot), sizeof(TokenFeedbackSlot));
                sd.num_rows          = rcnt;
                sd.pos0              = pos0s[b];
                sd.temperature       = 0.0f;
                sd.softcap           = 30.0f;
                sd.is_verify_step    = true;
                sampler.encode_sample_or_verify_masked(*stream, sd, solo_rm);
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* fg_b = static_cast<const TokenFeedbackSlot*>(b_fb_a.host_ptr);
            const auto* fg_s = static_cast<const TokenFeedbackSlot*>(b_fb_sol.host_ptr);
            for (uint32_t b = 0; b < kB; ++b) {
                CHECK(fg_b[b].num_emitted == fg_s[b].num_emitted);
                CHECK(fg_b[b].flags       == fg_s[b].flags);
                CHECK(fg_b[b].step_index  == fg_s[b].step_index);
                for (uint32_t i = 0; i < fg_b[b].num_emitted; ++i) {
                    CHECK(fg_b[b].token_ids[i] == fg_s[b].token_ids[i]);
                }
            }
            for (uint32_t b = 0; b < kB; ++b) {
                if ((b & 3u) == 0u) {
                    CHECK(fg_b[b].num_emitted == rcnt);
                    CHECK(fg_b[b].token_ids[Kd] == int32_t(1000u + b * 10u + Kd)); // EOS was masked on row >= 32!
                    CHECK((fg_b[b].flags & 1u) == 0u);
                } else if ((b & 3u) == 1u) {
                    CHECK(fg_b[b].num_emitted == 2u);
                    CHECK(fg_b[b].token_ids[0] == int32_t(2000u + b * 10u));
                    CHECK(fg_b[b].token_ids[1] == int32_t(kTokEos));
                    CHECK((fg_b[b].flags & 1u) == 1u);
                } else if ((b & 3u) == 2u) {
                    CHECK(fg_b[b].num_emitted == 2u);
                    CHECK(fg_b[b].token_ids[0] == int32_t(3000u + b * 10u));
                    CHECK(fg_b[b].token_ids[1] == int32_t(3000u + b * 10u + 1u));
                    CHECK((fg_b[b].flags & 1u) == 0u);
                } else {
                    CHECK(fg_b[b].num_emitted == 1u);
                    CHECK(fg_b[b].token_ids[0] == int32_t(kTokEos));
                    CHECK((fg_b[b].flags & 1u) == 1u);
                }
            }

            double greedy_us = 0.0;
            for (int it = 0; it <= 5; ++it) {
                CHECK(stream->begin_frame().ok());
                sampler.encode_batched_greedy_verify(
                    *stream, b_lg.view(), R, kB, row_offsets, row_counts, pos0s, 30.0f,
                    row_ig_mask, 0u, b_fd.view(), b_fb_a.view());
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                if (it > 0) greedy_us += stream->last_gpu_duration_us();
            }
            greedy_us /= 5.0;

            // --- Part B: Batched Mode B Verify (R=48 / R=64, T=1.0 + mixed greedy + uint64 row EOS masks on rows 32..63) ---
            std::fill(lg, lg + size_t(R) * kV, -1e4f);
            BatchedModeBStreamParams bsp[kB]{};
            uint64_t mb_row_ig_mask = 0ULL;
            for (uint32_t b = 0; b < kB; ++b) {
                const uint32_t r0 = b * rcnt;
                bsp[b].row_offset   = r0;
                bsp[b].row_count    = rcnt;
                bsp[b].pos0         = 400u + b * 19u;
                bsp[b].cand_row_off = UINT32_MAX;
                bsp[b].philox_seed  = 0xCAFEBABE06000000ULL + uint64_t(Kd) * 100000ULL + uint64_t(b) * 997ULL;

                if (b < 4u) {
                    // Streams 0..3: T=1.0, stream ignore_eos=true, EOS huge -> rejects EOS draft & emits 500+b
                    bsp[b].temperature = 1.0f;
                    bsp[b].ignore_eos  = true;
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        lg[size_t(r0 + l) * kV + kTokEos]        = 25.0f;
                        lg[size_t(r0 + l) * kV + 500u + b * 4u + l] = 8.0f;
                        fd[r0 + l] = (l < Kd) ? int32_t(kTokEos) : -1;
                        fp[r0 + l] = (l < Kd) ? 0.9f : 1.0f;
                    }
                } else if (b < 12u) {
                    // Streams 4..11 (covers BOTH rows < 32 AND rows >= 32!):
                    // T=1.0, ignore_eos=false, row_ig_mask SET on l=0..Kd-1 and CLEAR on l=Kd!
                    // All Kd drafts MUST mask EOS and accept 600+b*4+l; final bonus row emits EOS with eos_hit!
                    bsp[b].temperature = 1.0f;
                    bsp[b].ignore_eos  = false;
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t r = r0 + l;
                        const int32_t tok = int32_t(600u + b * 4u + l);
                        lg[size_t(r) * kV + kTokEos] = 25.0f;
                        lg[size_t(r) * kV + uint32_t(tok)] = (l < Kd) ? 9.0f : 0.5f;
                        if (l < Kd) mb_row_ig_mask |= (1ULL << r);
                        fd[r] = (l < Kd) ? tok : -1;
                        fp[r] = (l < Kd) ? 0.95f : 1.0f;
                    }
                } else if (b < 14u) {
                    // Streams 12..13 (rows >= 36 at R=48, >= 48 at R=64!):
                    // T=0.0 greedy + row_ig_mask SET on ALL rows -> accepts all Kd drafts + bonus!
                    bsp[b].temperature = 0.0f;
                    bsp[b].ignore_eos  = false;
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t r = r0 + l;
                        const int32_t tok = int32_t(750u + b * 4u + l);
                        lg[size_t(r) * kV + kTokEos] = 28.0f;
                        lg[size_t(r) * kV + uint32_t(tok)] = 9.0f;
                        mb_row_ig_mask |= (1ULL << r);
                        fd[r] = (l < Kd) ? tok : -1;
                        fp[r] = 1.0f;
                    }
                } else {
                    // Streams 14..15 (rows 42..47 at R=48, 56..63 at R=64!):
                    // T=1.0 uniform over 8 tokens + top_k=6 -> tests deterministic Philox seed repeatability on high rows!
                    bsp[b].temperature = 1.0f;
                    bsp[b].top_k       = 6;
                    bsp[b].ignore_eos  = false;
                    for (uint32_t l = 0; l < rcnt; ++l) {
                        const uint32_t r = r0 + l;
                        lg[size_t(r) * kV + kTokEos] = 26.0f; // masked via high bits 42..63!
                        mb_row_ig_mask |= (1ULL << r);
                        for (uint32_t t = 0; t < 8u; ++t) {
                            lg[size_t(r) * kV + 850u + l * 10u + t] = 3.0f;
                        }
                        fd[r] = (l < Kd) ? int32_t(850u + l * 10u + (b & 1u)) : -1;
                        fp[r] = (l < Kd) ? 0.5f : 1.0f;
                    }
                }
            }
            CHECK((mb_row_ig_mask >> 32u) != 0ULL);

            // Run A & Run B (bit-exact repeatability) + 16 solo Mode B references!
            CHECK(stream->begin_frame().ok());
            sampler.encode_batched_mode_b_verify(
                *stream, b_lg.view(), R, kB, bsp, 30.0f, mb_row_ig_mask,
                b_fd.view(), b_fp.view(), BufferView{}, BufferView{}, 0u, b_fb_a.view());
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            sampler.encode_batched_mode_b_verify(
                *stream, b_lg.view(), R, kB, bsp, 30.0f, mb_row_ig_mask,
                b_fd.view(), b_fp.view(), BufferView{}, BufferView{}, 0u, b_fb_b.view());
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            for (uint32_t b = 0; b < kB; ++b) {
                const uint32_t r0 = bsp[b].row_offset;
                uint32_t solo_rm = 0u;
                for (uint32_t l = 0; l < rcnt; ++l) {
                    if ((mb_row_ig_mask >> (r0 + l)) & 1ULL) solo_rm |= (1u << l);
                }
                SamplerDispatch sd{};
                sd.logits            = b_lg.view().slice(uint64_t(r0) * kV * sizeof(float), uint64_t(rcnt) * kV * sizeof(float));
                sd.draft_ids         = b_fd.view().slice(uint64_t(r0) * sizeof(int32_t), uint64_t(rcnt) * sizeof(int32_t));
                sd.draft_probs       = b_fp.view().slice(uint64_t(r0) * sizeof(float),   uint64_t(rcnt) * sizeof(float));
                sd.out_feedback_slot = b_fb_sol.view().slice(uint64_t(b) * sizeof(TokenFeedbackSlot), sizeof(TokenFeedbackSlot));
                sd.num_rows          = rcnt;
                sd.pos0              = bsp[b].pos0;
                sd.temperature       = bsp[b].temperature;
                sd.top_k             = bsp[b].top_k;
                sd.min_p             = bsp[b].min_p;
                sd.softcap           = 30.0f;
                sd.philox_seed       = bsp[b].philox_seed;
                sd.ignore_eos        = bsp[b].ignore_eos;
                sd.is_verify_step    = true;
                // Pass 1-entry cand_ids/cand_probs (`cand_stride=1, row_offset=r0`) so solo takes
                // exact Mode B (`pl_verify_mode_b_`: norm(max(0, p - q)), tag=3) matching batched!
                sampler.encode_sample_or_verify_mode_b(*stream, sd, solo_rm, b_fd.view(), b_fp.view(), 1u, r0);
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const auto* fa   = static_cast<const TokenFeedbackSlot*>(b_fb_a.host_ptr);
            const auto* fb   = static_cast<const TokenFeedbackSlot*>(b_fb_b.host_ptr);
            const auto* fsol = static_cast<const TokenFeedbackSlot*>(b_fb_sol.host_ptr);
            CHECK(std::memcmp(fa, fb, kB * sizeof(TokenFeedbackSlot)) == 0);
            for (uint32_t b = 0; b < kB; ++b) {
                CHECK(fa[b].num_emitted == fsol[b].num_emitted);
                CHECK(fa[b].flags       == fsol[b].flags);
                CHECK(fa[b].step_index  == fsol[b].step_index);
                for (uint32_t i = 0; i < fa[b].num_emitted; ++i) {
                    CHECK(fa[b].token_ids[i] == fsol[b].token_ids[i]);
                }
            }
            for (uint32_t b = 0; b < kB; ++b) {
                if (b < 4u) {
                    CHECK(fa[b].num_emitted == 1u);
                    CHECK(fa[b].token_ids[0] == int32_t(500u + b * 4u));
                    CHECK((fa[b].flags & 1u) == 0u);
                } else if (b < 12u) {
                    CHECK(fa[b].num_emitted == rcnt);
                    for (uint32_t l = 0; l < Kd; ++l) CHECK(fa[b].token_ids[l] == int32_t(600u + b * 4u + l));
                    CHECK(fa[b].token_ids[Kd] == int32_t(kTokEos));
                    CHECK((fa[b].flags & 1u) == 1u);
                } else if (b < 14u) {
                    CHECK(fa[b].num_emitted == rcnt);
                    for (uint32_t l = 0; l < rcnt; ++l) CHECK(fa[b].token_ids[l] == int32_t(750u + b * 4u + l));
                    CHECK((fa[b].flags & 1u) == 0u);
                } else {
                    CHECK(fa[b].num_emitted >= 1u && fa[b].num_emitted <= rcnt);
                    CHECK(fa[b].token_ids[0] >= 850 && fa[b].token_ids[0] < 858); // EOS masked on rows 42..63!
                    CHECK((fa[b].flags & 1u) == 0u);
                }
            }

            // Mutate seeds on streams 14 & 15 -> streams 0..13 MUST stay bit-exact!
            bsp[14].philox_seed ^= 0xA5A5A5A55A5A5A5AULL;
            bsp[15].philox_seed ^= 0x3C3C3C3CC3C3C3C3ULL;
            CHECK(stream->begin_frame().ok());
            sampler.encode_batched_mode_b_verify(
                *stream, b_lg.view(), R, kB, bsp, 30.0f, mb_row_ig_mask,
                b_fd.view(), b_fp.view(), BufferView{}, BufferView{}, 0u, b_fb_c.view());
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const auto* fc = static_cast<const TokenFeedbackSlot*>(b_fb_c.host_ptr);
            for (uint32_t b = 0; b < 14u; ++b) {
                CHECK(std::memcmp(&fa[b], &fc[b], sizeof(TokenFeedbackSlot)) == 0);
            }

            double modeb_topk_us = 0.0, modeb_us = 0.0;
            for (int it = 0; it <= 5; ++it) {
                CHECK(stream->begin_frame().ok());
                sampler.encode_batched_mode_b_verify(
                    *stream, b_lg.view(), R, kB, bsp, 30.0f, mb_row_ig_mask,
                    b_fd.view(), b_fp.view(), BufferView{}, BufferView{}, 0u, b_fb_c.view());
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                if (it > 0) modeb_topk_us += stream->last_gpu_duration_us();
            }
            modeb_topk_us /= 5.0;
            // Also time standard unfiltered T=1.0 Mode B (apples-to-apples with [V050.2b] R=32)!
            bsp[14].top_k = 0;
            bsp[15].top_k = 0;
            for (int it = 0; it <= 5; ++it) {
                CHECK(stream->begin_frame().ok());
                sampler.encode_batched_mode_b_verify(
                    *stream, b_lg.view(), R, kB, bsp, 30.0f, mb_row_ig_mask,
                    b_fd.view(), b_fp.view(), BufferView{}, BufferView{}, 0u, b_fb_c.view());
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                if (it > 0) modeb_us += stream->last_gpu_duration_us();
            }
            modeb_us /= 5.0;
            std::printf("  [V060.2] B=16 K=%u R=%u batched Greedy + Mode B (T=1.0, uint64 EOS mask hi=0x%llx, solo=0-bit-diff, seed-repeat OK) | "
                        "greedy=%.1f us | mode_b=%.1f us | mode_b_topk=%.1f us\n",
                        Kd, R, static_cast<unsigned long long>(mb_row_ig_mask >> 32u), greedy_us, modeb_us, modeb_topk_us);
        }
    }
    return 0;
}

int test_v070_batch_nax_and_convmix(const std::string& metallib_path) {
    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float x = 0.0f;
        std::memcpy(&x, &u, sizeof(x));
        return x;
    };
    auto ceil_u = [](uint32_t a, uint32_t b) -> uint32_t { return (a + b - 1u) / b; };

    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 8u, &stream).ok());

    uint64_t ev = 0;

    // Helper: pack [rows, cols] BF16 (cols % 8 == 0) into exact P12_PLANE_AB codes + aux (incl. sideband outliers!)
    auto pack_p12_rows = [](const uint16_t* bf, uint32_t rows, uint32_t cols,
                            std::vector<uint8_t>& out_codes, std::vector<uint32_t>& out_aux) {
        const uint32_t k8 = cols / 8u;
        out_codes.assign(size_t(rows) * 12u * k8, 0u);
        std::vector<uint32_t> meta(rows + 1u, 0u);
        std::vector<uint32_t> side;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint16_t* row = bf + size_t(r) * cols;
            // Match tools/pack_weights.py: choose base exponent bucket covering the top 16 exponent buckets (0..few outliers!)
            uint32_t max_exp = 0u;
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t e = (row[c] >> 7u) & 0xFFu;
                if (e < 255u && e > max_exp) max_exp = e;
            }
            const uint32_t b_base = (max_exp > 15u) ? (max_exp - 15u) : 0u;
            meta[r] = (b_base & 0xFFu) | (static_cast<uint32_t>(side.size()) << 8u);
            uint8_t* dst = out_codes.data() + size_t(r) * 12u * k8;
            auto* planeA = reinterpret_cast<uint32_t*>(dst);
            auto* planeB = reinterpret_cast<uint32_t*>(dst + 8u * k8);
            for (uint32_t ch = 0; ch < k8; ++ch) {
                uint16_t q[8]{};
                for (uint32_t i = 0; i < 8u; ++i) {
                    const uint32_t col = ch * 8u + i;
                    const uint16_t u   = row[col];
                    const uint32_t sgn = (u >> 15u) & 1u;
                    const uint32_t exp = (u >> 7u) & 0xFFu;
                    const uint32_t man = u & 0x7Fu;
                    if (exp >= b_base && (exp - b_base) < 16u) {
                        q[i] = uint16_t((sgn << 15u) | ((exp - b_base) << 7u) | man);
                    } else {
                        q[i] = 0u;
                        side.push_back((col << 16u) | uint32_t(u));
                    }
                }
                const uint32_t v0 = uint32_t(q[0]) | (uint32_t(q[1]) << 16u);
                const uint32_t v1 = uint32_t(q[2]) | (uint32_t(q[3]) << 16u);
                const uint32_t v2 = uint32_t(q[4]) | (uint32_t(q[5]) << 16u);
                const uint32_t v3 = uint32_t(q[6]) | (uint32_t(q[7]) << 16u);
                const uint32_t ax = (v0 & 0x87FF87FFu) | ((v3 & 0x000F000Fu) << 11u);
                const uint32_t ay = (v1 & 0x87FF87FFu) | ((v3 & 0x00F000F0u) << 7u);
                const uint32_t bv = (v2 & 0x87FF87FFu) | ((v3 & 0x07000700u) << 3u) | ((v3 & 0x80008000u) >> 1u);
                planeA[2u * ch + 0u] = ax;
                planeA[2u * ch + 1u] = ay;
                planeB[ch]           = bv;
            }
        }
        meta[rows] = static_cast<uint32_t>(side.size()) << 8u;
        out_aux.clear();
        out_aux.insert(out_aux.end(), meta.begin(), meta.end());
        out_aux.insert(out_aux.end(), side.begin(), side.end());
    };

    struct DsbRouteP { uint32_t B, D, E, K_top, gy13, gy2; float rscale; uint32_t pad; };
    struct DsbLoopP  { uint32_t B, D, S, Sd, G, q_dn, q_gn, q_fg; float eps, src_eps; uint32_t pad[2]; };
    struct DsbBatchVisitP {
        uint32_t pos[64]; uint32_t B, D, Nb, Rr, flags, Q, next_nb; float cscale, eps, src_eps;
        uint32_t spec_stream_bits[8]; uint32_t spec_local_bits[8];
    };
    struct DsbVisitPrepP { uint32_t B, D, Nb, Q; float src_eps; uint32_t pad[3]; };
    struct DsbMsgPreP    { uint32_t B, D; float src_eps; uint32_t pad; };

    constexpr uint32_t D = 2304u, E = 128u, Ktop = 8u, G = 64u, Rmax = 64u;
    constexpr float kEps = 1e-6f, kSrcEps = 1e-5f;

    // ------------------------------------------------------------------------
    // [V070.1a] 1-Dispatch NAX Batch Router + TopK (BN=16 & BN=32, SK=1/3/6/9)
    //           Correctness (<1e-4 logits & exact Top-8) + Paired ABBA vs logits_nc+topk_only!
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_rlogits, pl_topk, pl_topk_sk;
        MetalPipeline pl_nax_na8, pl_nax_na16;
        MetalPipeline pl_nax_lg16, pl_nax_lg32, pl_nax_lg64;
        MetalPipeline pl_nax_f16, pl_nax_f32, pl_nax_f64;
        CHECK(dev->get_pipeline("dspark_batch_route_logits_nc", &pl_rlogits).ok());
        CHECK(dev->get_pipeline("dspark_batch_topk_only", &pl_topk).ok());
        CHECK(dev->get_pipeline("dspark_batch_topk_sk", &pl_topk_sk).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_noatomic_m8", &pl_nax_na8).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_noatomic_m16", &pl_nax_na16).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_logits_sk_m16", &pl_nax_lg16).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_logits_sk_m32", &pl_nax_lg32).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_logits_sk_m64", &pl_nax_lg64).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_topk_fused_m16", &pl_nax_f16).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_topk_fused_m32", &pl_nax_f32).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_topk_fused_m64", &pl_nax_f64).ok());

        MetalBuffer bx, brw, brb, blg_ref, blg_nax, bctr;
        MetalBuffer bid_ref, bwt_ref, bid_nax, bwt_nax;
        CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &bx).ok());
        CHECK(dev->alloc_shared(uint64_t(E) * D * 2ULL, 128ULL, &brw).ok());
        CHECK(dev->alloc_shared(uint64_t(E) * sizeof(float), 128ULL, &brb).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * E * sizeof(float), 128ULL, &blg_ref).ok());
        CHECK(dev->alloc_shared(9ULL * Rmax * E * sizeof(float), 128ULL, &blg_nax).ok());
        CHECK(dev->alloc_shared(256ULL, 128ULL, &bctr).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(int32_t), 128ULL, &bid_ref).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(float), 128ULL, &bwt_ref).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(int32_t), 128ULL, &bid_nax).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(float), 128ULL, &bwt_nax).ok());
        std::memset(bctr.host_ptr, 0, bctr.size);

        uint32_t rng = 0x12345678u;
        auto next_f = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng >> 8) - (1 << 23)) / float(1 << 23));
        };
        for (uint32_t i = 0; i < Rmax * D; ++i)
            static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.25f * next_f());
        for (uint32_t i = 0; i < E * D; ++i)
            static_cast<uint16_t*>(brw.host_ptr)[i] = f32_to_bf16_u16(0.05f * next_f());
        for (uint32_t e = 0; e < E; ++e)
            static_cast<float*>(brb.host_ptr)[e] = 0.08f * float(int((e * 37u) % E) - 64);

        for (uint32_t R : {8u, 16u, 24u, 32u, 38u, 48u, 64u}) {
            DsbRouteP rp{R, D, E, Ktop, 1u, 1u, 2.5f, 0u};
            const BufferView rlb[3] = {bx.view(), brw.view(), blg_ref.view()};
            const BufferView tkb[4] = {blg_ref.view(), brb.view(), bid_ref.view(), bwt_ref.view()};
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_rlogits, E, 1u, 1u, 128u, 1u, 1u, rlb, 3u, &rp, sizeof(rp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_topk, R, 1u, 1u, 32u, 1u, 1u, tkb, 4u, &rp, sizeof(rp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const MetalPipeline& pl_lg = (R <= 16u) ? pl_nax_lg16 : ((R <= 32u) ? pl_nax_lg32 : pl_nax_lg64);
            const MetalPipeline& pl_fu = (R <= 16u) ? pl_nax_f16  : ((R <= 32u) ? pl_nax_f32  : pl_nax_f64);

            auto verify_out = [&]() -> int {
                float max_lg = 0.0f, max_wt = 0.0f;
                const auto* lr = static_cast<const float*>(blg_ref.host_ptr);
                const auto* ln = static_cast<const float*>(blg_nax.host_ptr);
                for (uint32_t i = 0; i < R * E; ++i) {
                    CHECK(std::isfinite(ln[i]));
                    max_lg = std::max(max_lg, std::fabs(lr[i] - ln[i]));
                }
                const auto* ir = static_cast<const int32_t*>(bid_ref.host_ptr);
                const auto* in = static_cast<const int32_t*>(bid_nax.host_ptr);
                const auto* wr = static_cast<const float*>(bwt_ref.host_ptr);
                const auto* wn = static_cast<const float*>(bwt_nax.host_ptr);
                for (uint32_t i = 0; i < R * Ktop; ++i) {
                    CHECK(ir[i] == in[i]);
                    max_wt = std::max(max_wt, std::fabs(wr[i] - wn[i]));
                }
                CHECK(max_lg < 1e-4f);
                CHECK(max_wt < 1e-4f);
                return 0;
            };
            auto check_noatomic = [&](const MetalPipeline& pl, uint32_t bmt) {
                DsbRouteP rpd = rp; rpd.pad = 1u;
                const BufferView nab[6] = {bx.view(), brw.view(), brb.view(), bid_nax.view(), bwt_nax.view(), blg_nax.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl, ceil_u(R, bmt), 1u, 1u, 128u, 1u, 1u, nab, 6u, &rpd, sizeof(rpd));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return verify_out();
            };
            auto check_2disp = [&](uint32_t sk) {
                DsbRouteP rpk = rp; rpk.pad = sk;
                const BufferView lb[3] = {bx.view(), brw.view(), blg_nax.view()};
                const BufferView tb[4] = {blg_nax.view(), brb.view(), bid_nax.view(), bwt_nax.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_lg, ceil_u(E, 16u), sk, 1u, 128u, 1u, 1u, lb, 3u, &rpk, sizeof(rpk));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_topk_sk, R, 1u, 1u, 32u, 1u, 1u, tb, 4u, &rpk, sizeof(rpk));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return verify_out();
            };
            auto check_fused = [&](uint32_t sk) {
                const BufferView nb[7] = {bx.view(), brw.view(), brb.view(), bid_nax.view(), bwt_nax.view(), blg_nax.view(), bctr.view()};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_fu, ceil_u(E, 16u), sk, 1u, 128u, 1u, 1u, nb, 7u, &rp, sizeof(rp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                CHECK(static_cast<const uint32_t*>(bctr.host_ptr)[0] == 0u);
                return verify_out();
            };
            CHECK(check_noatomic(pl_nax_na8, 8u) == 0);
            CHECK(check_noatomic(pl_nax_na16, 16u) == 0);
            CHECK(check_2disp(1u) == 0);
            CHECK(check_2disp(4u) == 0);
            CHECK(check_2disp(6u) == 0);
            CHECK(check_fused(1u) == 0);
            CHECK(check_fused(4u) == 0);

            constexpr uint32_t kV = 48u;
            const BufferView nb[7]  = {bx.view(), brw.view(), brb.view(), bid_nax.view(), bwt_nax.view(), blg_nax.view(), bctr.view()};
            const BufferView nab[6] = {bx.view(), brw.view(), brb.view(), bid_nax.view(), bwt_nax.view(), blg_nax.view()};
            const BufferView lb2[3] = {bx.view(), brw.view(), blg_nax.view()};
            const BufferView tb2[4] = {blg_nax.view(), brb.view(), bid_nax.view(), bwt_nax.view()};
            auto bench_mode = [&](int mode) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t v = 0; v < kV; ++v) {
                    if (mode == 0) {
                        stream->dispatch_threadgroups(pl_rlogits, E, 1u, 1u, 128u, 1u, 1u, rlb, 3u, &rp, sizeof(rp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_topk, R, 1u, 1u, 32u, 1u, 1u, tkb, 4u, &rp, sizeof(rp));
                    } else if (mode == 1) {
                        stream->dispatch_threadgroups(pl_nax_na8, ceil_u(R, 8u), 1u, 1u, 128u, 1u, 1u, nab, 6u, &rp, sizeof(rp));
                    } else if (mode == 2) {
                        stream->dispatch_threadgroups(pl_nax_na16, ceil_u(R, 16u), 1u, 1u, 128u, 1u, 1u, nab, 6u, &rp, sizeof(rp));
                    } else if (mode == 3 || mode == 4) {
                        const uint32_t sk = (mode == 3) ? 4u : 6u;
                        DsbRouteP rpk = rp; rpk.pad = sk;
                        stream->dispatch_threadgroups(pl_lg, ceil_u(E, 16u), sk, 1u, 128u, 1u, 1u, lb2, 3u, &rpk, sizeof(rpk));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_topk_sk, R, 1u, 1u, 32u, 1u, 1u, tb2, 4u, &rpk, sizeof(rpk));
                    } else {
                        const uint32_t sk = (mode == 5) ? 1u : 4u;
                        stream->dispatch_threadgroups(pl_fu, ceil_u(E, 16u), sk, 1u, 128u, 1u, 1u, nb, 7u, &rp, sizeof(rp));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double tm[7]{};
            for (int c = 0; c < 6; ++c) {
                double f[7], r[7];
                for (int m = 0; m < 7; ++m) f[m] = bench_mode(m);
                for (int m = 6; m >= 0; --m) r[m] = bench_mode(m);
                if (c > 0) for (int m = 0; m < 7; ++m) tm[m] += 0.5 * (f[m] + r[m]);
            }
            for (int m = 0; m < 7; ++m) tm[m] /= 5.0;
            const double best = std::min({tm[1], tm[2], tm[3], tm[4], tm[5], tm[6]});
            std::printf("  [V070.1a Route 48v] R=%2u | leg=%.3fms | na8=%.3f | na16=%.3f | 2d_sk4=%.3f | 2d_sk6=%.3f | fu1=%.3f | fu4=%.3f | best=%.2fx\n",
                        R, tm[0]*1e-3, tm[1]*1e-3, tm[2]*1e-3, tm[3]*1e-3, tm[4]*1e-3, tm[5]*1e-3, tm[6]*1e-3, tm[0] / best);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.1b] Split-K NAX Batch LoopBlend (ctrl_down_sk + gf_y_nax_sk + norm_288 / fused vs legacy SIMT)
    //           Correctness across BF16 + P12 + FP8 AND Paired ABBA on P12 (S=1 & S=3)!
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_dn_leg, pl_gf_leg, pl_nm_leg;
        MetalPipeline pl_dn_sk16, pl_dn_sk32, pl_dn_sk64, pl_gf_sk, pl_gfn_sk, pl_nm_288;
        CHECK(dev->get_pipeline("dspark_batch_loop_down", &pl_dn_leg).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y", &pl_gf_leg).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_norm", &pl_nm_leg).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_down_nax_sk_m16", &pl_dn_sk16).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_down_nax_sk_m32", &pl_dn_sk32).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_down_nax_sk_m64", &pl_dn_sk64).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_nax_sk", &pl_gf_sk).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_norm_nax_sk", &pl_gfn_sk).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_norm_288", &pl_nm_288).ok());

        constexpr uint32_t Smax = 3u, K = 2u * D, SKmax = 9u;
        MetalBuffer b_pair, b_dest, b_msg, b_h_leg, b_h_part, b_yws, b_ss, b_ctr;
        MetalBuffer b_nw[3], b_x_leg[3], b_x_nax[3], b_x_nf[3];
        CHECK(dev->alloc_shared(uint64_t(Smax) * Rmax * K * 2ULL, 128ULL, &b_pair).ok());
        CHECK(dev->alloc_shared(uint64_t(Smax) * Rmax * D * sizeof(float), 128ULL, &b_dest).ok());
        CHECK(dev->alloc_shared(uint64_t(Smax) * Rmax * D * sizeof(float), 128ULL, &b_msg).ok());
        CHECK(dev->alloc_shared(uint64_t(Smax) * Rmax * G * 2ULL, 128ULL, &b_h_leg).ok());
        CHECK(dev->alloc_shared(uint64_t(Smax) * SKmax * Rmax * G * sizeof(float), 128ULL, &b_h_part).ok());
        CHECK(dev->alloc_shared(uint64_t(Smax) * Rmax * D * sizeof(float), 128ULL, &b_yws).ok());
        CHECK(dev->alloc_shared(uint64_t(Smax) * Rmax * 72ULL * sizeof(float), 128ULL, &b_ss).ok());
        CHECK(dev->alloc_shared(256ULL, 128ULL, &b_ctr).ok());
        std::memset(b_ctr.host_ptr, 0, b_ctr.size);

        uint32_t rng = 0x9E3779B9u;
        auto next_f = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng >> 8) - (1 << 23)) / float(1 << 23));
        };
        for (uint32_t i = 0; i < Smax * Rmax * K; ++i)
            static_cast<uint16_t*>(b_pair.host_ptr)[i] = f32_to_bf16_u16(0.5f * next_f());
        for (uint32_t i = 0; i < Smax * Rmax * D; ++i) {
            static_cast<float*>(b_dest.host_ptr)[i] = 0.7f * next_f();
            static_cast<float*>(b_msg.host_ptr)[i]  = 0.7f * next_f();
        }
        for (uint32_t s = 0; s < 3u; ++s) {
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nw[s]).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_x_leg[s]).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_x_nax[s]).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_x_nf[s]).ok());
            for (uint32_t c = 0; c < D; ++c)
                static_cast<uint16_t*>(b_nw[s].host_ptr)[c] = f32_to_bf16_u16(0.95f + 0.1f * next_f());
        }

        MetalBuffer bd_bf[3], bg_bf[3], bf_bf[3];
        MetalBuffer bd_p12[3], bd_p12s[3], bg_p12[3], bg_p12s[3], bf_p12[3], bf_p12s[3];
        MetalBuffer bd_fp8[3], bd_fp8s[3], bg_fp8[3], bg_fp8s[3], bf_fp8[3], bf_fp8s[3];
        for (uint32_t s = 0; s < 3u; ++s) {
            CHECK(dev->alloc_shared(uint64_t(G) * K * 2ULL, 128ULL, &bd_bf[s]).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &bg_bf[s]).ok());
            CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &bf_bf[s]).ok());
            for (uint32_t i = 0; i < G * K; ++i)
                static_cast<uint16_t*>(bd_bf[s].host_ptr)[i] = f32_to_bf16_u16(((i % 199u) == 0u ? 1.5f : 0.03f) * next_f());
            for (uint32_t i = 0; i < D * G; ++i) {
                static_cast<uint16_t*>(bg_bf[s].host_ptr)[i] = f32_to_bf16_u16(((i % 173u) == 0u ? 1.2f : 0.08f) * next_f());
                static_cast<uint16_t*>(bf_bf[s].host_ptr)[i] = f32_to_bf16_u16(((i % 157u) == 0u ? 1.2f : 0.08f) * next_f());
            }
            std::vector<uint8_t> pc; std::vector<uint32_t> pa;
            auto make_p12 = [&](const MetalBuffer& src, uint32_t rr, uint32_t cc, MetalBuffer& cd, MetalBuffer& ax) {
                pack_p12_rows(static_cast<const uint16_t*>(src.host_ptr), rr, cc, pc, pa);
                CHECK(dev->alloc_shared(pc.size(), 128ULL, &cd).ok());
                CHECK(dev->alloc_shared(pa.size() * sizeof(uint32_t), 128ULL, &ax).ok());
                std::memcpy(cd.host_ptr, pc.data(), pc.size());
                std::memcpy(ax.host_ptr, pa.data(), pa.size() * sizeof(uint32_t));
                return 0;
            };
            CHECK(make_p12(bd_bf[s], G, K, bd_p12[s], bd_p12s[s]) == 0);
            CHECK(make_p12(bg_bf[s], D, G, bg_p12[s], bg_p12s[s]) == 0);
            CHECK(make_p12(bf_bf[s], D, G, bf_p12[s], bf_p12s[s]) == 0);

            auto make_fp8 = [&](uint32_t rr, uint32_t cc, MetalBuffer& wd, MetalBuffer& ws) {
                CHECK(dev->alloc_shared(uint64_t(rr) * cc, 128ULL, &wd).ok());
                CHECK(dev->alloc_shared(uint64_t(rr) * sizeof(float), 128ULL, &ws).ok());
                static constexpr uint8_t kFp8Pool[8] = {0x20u, 0x28u, 0x30u, 0x38u, 0xA0u, 0xA8u, 0xB0u, 0xB8u};
                auto* wp = static_cast<uint8_t*>(wd.host_ptr);
                auto* sp = static_cast<float*>(ws.host_ptr);
                for (uint32_t r = 0; r < rr; ++r) {
                    sp[r] = 0.02f + 0.005f * float(r % 7u);
                    for (uint32_t c = 0; c < cc; ++c) {
                        rng = rng * 1664525u + 1013904223u;
                        wp[size_t(r) * cc + c] = kFp8Pool[(rng >> 29u) & 7u];
                    }
                }
                return 0;
            };
            CHECK(make_fp8(G, K, bd_fp8[s], bd_fp8s[s]) == 0);
            CHECK(make_fp8(D, G, bg_fp8[s], bg_fp8s[s]) == 0);
            CHECK(make_fp8(D, G, bf_fp8[s], bf_fp8s[s]) == 0);
        }

        // Verify correctness across BF16 (0), P12 (3), FP8 (4) at R=8, 24, 38, 64!
        for (uint32_t qk : {0u, 3u, 4u}) {
            auto* dw = (qk == 0u) ? bd_bf : ((qk == 3u) ? bd_p12 : bd_fp8);
            auto* ds = (qk == 0u) ? bd_bf : ((qk == 3u) ? bd_p12s : bd_fp8s);
            auto* gw = (qk == 0u) ? bg_bf : ((qk == 3u) ? bg_p12 : bg_fp8);
            auto* gs = (qk == 0u) ? bg_bf : ((qk == 3u) ? bg_p12s : bg_fp8s);
            auto* fw = (qk == 0u) ? bf_bf : ((qk == 3u) ? bf_p12 : bf_fp8);
            auto* fs = (qk == 0u) ? bf_bf : ((qk == 3u) ? bf_p12s : bf_fp8s);

            for (uint32_t R : {8u, 24u, 38u, 64u}) {
                const uint32_t S = 3u, sk = 4u;
                DsbLoopP lp_l{R, D, S, S, G, qk, qk, qk, kEps, kSrcEps, {0u, 0u}};
                DsbLoopP lp_s{R, D, S, S, G, qk, qk, qk, kEps, kSrcEps, {sk, 0u}};
                const MetalPipeline& pl_dn = (R <= 16u) ? pl_dn_sk16 : ((R <= 32u) ? pl_dn_sk32 : pl_dn_sk64);
                const BufferView db_l[8] = {b_pair.view(), dw[0].view(), ds[0].view(), dw[1].view(), ds[1].view(), dw[2].view(), ds[2].view(), b_h_leg.view()};
                const BufferView db_n[8] = {b_pair.view(), dw[0].view(), ds[0].view(), dw[1].view(), ds[1].view(), dw[2].view(), ds[2].view(), b_h_part.view()};
                const BufferView gb_l[17] = {b_dest.view(), b_msg.view(), b_h_leg.view(), gw[0].view(), gs[0].view(), fw[0].view(), fs[0].view(),
                                             gw[1].view(), gs[1].view(), fw[1].view(), fs[1].view(), gw[2].view(), gs[2].view(), fw[2].view(), fs[2].view(),
                                             b_yws.view(), b_ss.view()};
                const BufferView nb_l[8]  = {b_yws.view(), b_ss.view(), b_nw[0].view(), b_nw[1].view(), b_nw[2].view(), b_x_leg[0].view(), b_x_leg[1].view(), b_x_leg[2].view()};
                const BufferView gnb[24]  = {b_dest.view(), b_msg.view(), b_h_part.view(), gw[0].view(), gs[0].view(), fw[0].view(), fs[0].view(),
                                             gw[1].view(), gs[1].view(), fw[1].view(), fs[1].view(), gw[2].view(), gs[2].view(), fw[2].view(), fs[2].view(),
                                             b_yws.view(), b_ss.view(), b_ctr.view(), b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                                             b_x_nax[0].view(), b_x_nax[1].view(), b_x_nax[2].view()};
                const BufferView gb_n[17] = {b_dest.view(), b_msg.view(), b_h_part.view(), gw[0].view(), gs[0].view(), fw[0].view(), fs[0].view(),
                                             gw[1].view(), gs[1].view(), fw[1].view(), fs[1].view(), gw[2].view(), gs[2].view(), fw[2].view(), fs[2].view(),
                                             b_yws.view(), b_ss.view()};
                const BufferView nb_n[8]  = {b_yws.view(), b_ss.view(), b_nw[0].view(), b_nw[1].view(), b_nw[2].view(), b_x_nf[0].view(), b_x_nf[1].view(), b_x_nf[2].view()};

                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_dn_leg, G, S, 1u, 128u, 1u, 1u, db_l, 8u, &lp_l, sizeof(lp_l));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_gf_leg, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gb_l, 17u, &lp_l, sizeof(lp_l));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nm_leg, R, S, 1u, 288u, 1u, 1u, nb_l, 8u, &lp_l, sizeof(lp_l));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_dn, ceil_u(G, 16u), S, sk, 128u, 1u, 1u, db_n, 8u, &lp_s, sizeof(lp_s));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_gfn_sk, ceil_u(D, 32u), S, 1u, 128u, 1u, 1u, gnb, 24u, &lp_s, sizeof(lp_s));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_gf_sk, ceil_u(D, 32u), S, 1u, 128u, 1u, 1u, gb_n, 17u, &lp_s, sizeof(lp_s));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb_n, 8u, &lp_s, sizeof(lp_s));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                for (uint32_t s = 0; s < S; ++s) CHECK(static_cast<const uint32_t*>(b_ctr.host_ptr)[s] == 0u);

                double x_diff2 = 0.0, x_ref2 = 0.0;
                for (uint32_t s = 0; s < S; ++s) {
                    const auto* xl = static_cast<const uint16_t*>(b_x_leg[s].host_ptr);
                    const auto* xn = static_cast<const uint16_t*>(b_x_nax[s].host_ptr);
                    const auto* xf = static_cast<const uint16_t*>(b_x_nf[s].host_ptr);
                    for (uint32_t i = 0; i < R * D; ++i) {
                        CHECK(xn[i] == xf[i]); // 0-bit-diff fused vs 288T norm!
                        const double a = bf16_u16_to_f32(xl[i]), b = bf16_u16_to_f32(xn[i]);
                        CHECK(std::isfinite(b));
                        x_diff2 += (a - b) * (a - b);
                        x_ref2  += a * a;
                    }
                }
                const double x_rel = std::sqrt(x_diff2 / std::max(x_ref2, 1e-12));
                CHECK(x_rel < 2e-3);
            }
        }

        // Paired ABBA on real P12 format (24 visits S=1 + 24 visits S=3 = full 48-visit step loop blend!)
        for (uint32_t R : {8u, 16u, 24u, 32u, 38u, 48u, 64u}) {
            const MetalPipeline& pl_dn = (R <= 16u) ? pl_dn_sk16 : ((R <= 32u) ? pl_dn_sk32 : pl_dn_sk64);
            auto run_loop_step = [&](int mode) -> double {
                // mode 0: legacy (down + gf_y + norm)
                // mode 1: Split-K (SK=9/4) NAX down + gf_y_norm_sk (2-disp fused)
                // mode 2: Split-K (SK=9/4) NAX down + gf_y_sk + norm_288 (3-disp non-coherent)
                // mode 3: Split-K (SK=6/3) NAX down + gf_y_sk + norm_288 (3-disp non-coherent)
                // mode 4: ONLY down_sk(9/4) (stage breakdown)
                // mode 5: ONLY gf_y_sk + norm_288 (stage breakdown)
                CHECK(stream->begin_frame().ok());
                for (uint32_t S : {1u, 3u}) {
                    const uint32_t sk = (mode == 3) ? ((S == 1u) ? 6u : 3u) : ((S == 1u) ? 9u : 4u);
                    DsbLoopP lp_l{R, D, S, S, G, 3u, 3u, 3u, kEps, kSrcEps, {0u, 0u}};
                    DsbLoopP lp_s{R, D, S, S, G, 3u, 3u, 3u, kEps, kSrcEps, {sk, 0u}};
                    const BufferView db_l[8] = {b_pair.view(), bd_p12[0].view(), bd_p12s[0].view(), bd_p12[1].view(), bd_p12s[1].view(), bd_p12[2].view(), bd_p12s[2].view(), b_h_leg.view()};
                    const BufferView db_n[8] = {b_pair.view(), bd_p12[0].view(), bd_p12s[0].view(), bd_p12[1].view(), bd_p12s[1].view(), bd_p12[2].view(), bd_p12s[2].view(), b_h_part.view()};
                    const BufferView gb_l[17] = {b_dest.view(), b_msg.view(), b_h_leg.view(), bg_p12[0].view(), bg_p12s[0].view(), bf_p12[0].view(), bf_p12s[0].view(),
                                                 bg_p12[1].view(), bg_p12s[1].view(), bf_p12[1].view(), bf_p12s[1].view(), bg_p12[2].view(), bg_p12s[2].view(), bf_p12[2].view(), bf_p12s[2].view(),
                                                 b_yws.view(), b_ss.view()};
                    const BufferView gb_n[17] = {b_dest.view(), b_msg.view(), b_h_part.view(), bg_p12[0].view(), bg_p12s[0].view(), bf_p12[0].view(), bf_p12s[0].view(),
                                                 bg_p12[1].view(), bg_p12s[1].view(), bf_p12[1].view(), bf_p12s[1].view(), bg_p12[2].view(), bg_p12s[2].view(), bf_p12[2].view(), bf_p12s[2].view(),
                                                 b_yws.view(), b_ss.view()};
                    const BufferView nb[8]   = {b_yws.view(), b_ss.view(), b_nw[0].view(), b_nw[1].view(), b_nw[2].view(), b_x_nax[0].view(), b_x_nax[1].view(), b_x_nax[2].view()};
                    const BufferView gnb[24] = {b_dest.view(), b_msg.view(), b_h_part.view(), bg_p12[0].view(), bg_p12s[0].view(), bf_p12[0].view(), bf_p12s[0].view(),
                                                bg_p12[1].view(), bg_p12s[1].view(), bf_p12[1].view(), bf_p12s[1].view(), bg_p12[2].view(), bg_p12s[2].view(), bf_p12[2].view(), bf_p12s[2].view(),
                                                b_yws.view(), b_ss.view(), b_ctr.view(), b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                                                b_x_nax[0].view(), b_x_nax[1].view(), b_x_nax[2].view()};
                    for (uint32_t v = 0; v < 24u; ++v) {
                        if (mode == 0) {
                            stream->dispatch_threadgroups(pl_dn_leg, G, S, 1u, 128u, 1u, 1u, db_l, 8u, &lp_l, sizeof(lp_l));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            stream->dispatch_threadgroups(pl_gf_leg, ceil_u(D, 32u), S, 1u, 256u, 1u, 1u, gb_l, 17u, &lp_l, sizeof(lp_l));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            stream->dispatch_threadgroups(pl_nm_leg, R, S, 1u, 288u, 1u, 1u, nb, 8u, &lp_l, sizeof(lp_l));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        } else if (mode == 1) {
                            stream->dispatch_threadgroups(pl_dn, ceil_u(G, 16u), S, sk, 128u, 1u, 1u, db_n, 8u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            stream->dispatch_threadgroups(pl_gfn_sk, ceil_u(D, 32u), S, 1u, 128u, 1u, 1u, gnb, 24u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        } else if (mode == 2 || mode == 3) {
                            stream->dispatch_threadgroups(pl_dn, ceil_u(G, 16u), S, sk, 128u, 1u, 1u, db_n, 8u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            stream->dispatch_threadgroups(pl_gf_sk, ceil_u(D, 32u), S, 1u, 128u, 1u, 1u, gb_n, 17u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb, 8u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        } else if (mode == 4) {
                            stream->dispatch_threadgroups(pl_dn, ceil_u(G, 16u), S, sk, 128u, 1u, 1u, db_n, 8u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        } else {
                            stream->dispatch_threadgroups(pl_gf_sk, ceil_u(D, 32u), S, 1u, 128u, 1u, 1u, gb_n, 17u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb, 8u, &lp_s, sizeof(lp_s));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                    }
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double tm[6]{};
            for (int c = 0; c < 6; ++c) {
                double f[6], r[6];
                for (int m = 0; m < 6; ++m) f[m] = run_loop_step(m);
                for (int m = 5; m >= 0; --m) r[m] = run_loop_step(m);
                if (c > 0) for (int m = 0; m < 6; ++m) tm[m] += 0.5 * (f[m] + r[m]);
            }
            for (int m = 0; m < 6; ++m) tm[m] /= 5.0;
            const double best = std::min({tm[1], tm[2], tm[3]});
            std::printf("  [V070.1b LoopP12 24x(S1+S3)] R=%2u | leg=%.3fms | sk9f=%.3f | sk9+nm=%.3f | sk6+nm=%.3f | (dn=%.3f gf+nm=%.3f) | best=%.2fx\n",
                        R, tm[0]*1e-3, tm[1]*1e-3, tm[2]*1e-3, tm[3]*1e-3, tm[4]*1e-3, tm[5]*1e-3, tm[0] / best);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.1c] Zero-Bit-Diff 288T `conv_next_mix_fast` vs legacy `conv_next_mix_fused`
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_cn_leg, pl_cn_fast;
        CHECK(dev->get_pipeline("dspark_batch_conv_next_mix_fused", &pl_cn_leg).ok());
        CHECK(dev->get_pipeline("dspark_batch_conv_next_mix_fast", &pl_cn_fast).ok());

        constexpr uint32_t Bst = 16u, Nb = 3u, Rr = 19u;
        MetalBuffer b_scw, b_blk, b_prt, b_prt2, b_msg, b_moe, b_oc1, b_nxq, b_nxw;
        MetalBuffer b_od1, b_od2, b_op1, b_op2, b_nx1, b_nx2, b_rings[Bst];
        CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_scw).ok());
        CHECK(dev->alloc_shared(uint64_t(Nb + 1u) * Rmax * D * 2ULL, 128ULL, &b_blk).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_prt).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_prt2).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_msg).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_moe).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_oc1).ok());
        CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &b_nxq).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nxw).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_od1).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_od2).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * 2ULL * D * 2ULL, 128ULL, &b_op1).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * 2ULL * D * 2ULL, 128ULL, &b_op2).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_nx1).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_nx2).ok());
        for (uint32_t b = 0; b < Bst; ++b) {
            CHECK(dev->alloc_shared(uint64_t(Rr) * D * 2ULL, 128ULL, &b_rings[b]).ok());
            for (uint32_t i = 0; i < Rr * D; ++i)
                static_cast<uint16_t*>(b_rings[b].host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 5u + b * 7u) % 17u) - 8));
        }
        for (uint32_t i = 0; i < Rmax * D; ++i) {
            static_cast<uint16_t*>(b_prt.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u + 2u) % 17u) - 8));
            static_cast<uint16_t*>(b_moe.host_ptr)[i] = f32_to_bf16_u16(0.07f * float(int((i * 11u + 3u) % 15u) - 7));
            static_cast<uint16_t*>(b_oc1.host_ptr)[i] = f32_to_bf16_u16(0.06f * float(int((i * 3u + 1u) % 13u) - 6));
        }
        for (uint32_t i = 0; i < 4u * D; ++i)
            static_cast<uint16_t*>(b_scw.host_ptr)[i] = f32_to_bf16_u16(0.25f * float(int((i * 5u) % 9u) - 4));
        for (uint32_t i = 0; i < (Nb + 1u) * Rmax * D; ++i)
            static_cast<uint16_t*>(b_blk.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 9u + 4u) % 19u) - 9));
        for (uint32_t i = 0; i < 3u * D; ++i) static_cast<float*>(b_nxq.host_ptr)[i] = 0.03f * float(int((i * 13u) % 11u) - 5);
        for (uint32_t i = 0; i < D; ++i) static_cast<uint16_t*>(b_nxw.host_ptr)[i] = f32_to_bf16_u16(1.05f - 0.01f * float(i % 13u));
        for (uint32_t i = 0; i < 3u * Rmax * D; ++i)
            static_cast<float*>(b_msg.host_ptr)[i] = 0.04f * float(int((i * 11u + 1u) % 17u) - 8);

        for (uint32_t R : {16u, 38u, 48u, 64u}) {
            DsbBatchVisitP vp{};
            vp.B = R; vp.D = D; vp.Nb = Nb; vp.Rr = Rr; vp.Q = 1u; vp.next_nb = Nb;
            vp.cscale = 0.4472135955f; vp.eps = kEps; vp.src_eps = kSrcEps;
            for (uint32_t t = 0; t < R; ++t) {
                const uint32_t b = t % Bst, l = t / Bst;
                vp.pos[t] = 10u + b * 3u + l;
                vp.spec_stream_bits[t >> 3] |= ((b & 0xFu) << ((t & 7u) * 4u));
                vp.spec_local_bits[t >> 3]  |= ((l & 0xFu) << ((t & 7u) * 4u));
            }
            for (uint32_t lf : {0u, 128u}) {
                std::memcpy(b_prt2.host_ptr, b_prt.host_ptr, b_prt.size);
                vp.flags = 256u | lf;
                BufferView c1[28], c2[28];
                c1[0] = b_moe.view(); c1[1] = b_scw.view(); c1[2] = b_oc1.view(); c1[3] = b_blk.view(); c1[4] = b_prt.view();
                c1[5] = b_nxq.view(); c1[6] = lf ? b_msg.view() : b_nxw.view(); c1[7] = lf ? b_od1.view() : b_nxw.view();
                c1[8] = lf ? b_op1.view() : b_nxw.view(); c1[9] = b_nx1.view(); c1[10] = b_nx1.view(); c1[11] = b_nx1.view();
                c2[0] = b_moe.view(); c2[1] = b_scw.view(); c2[2] = b_oc1.view(); c2[3] = b_blk.view(); c2[4] = b_prt2.view();
                c2[5] = b_nxq.view(); c2[6] = lf ? b_msg.view() : b_nxw.view(); c2[7] = lf ? b_od2.view() : b_nxw.view();
                c2[8] = lf ? b_op2.view() : b_nxw.view(); c2[9] = b_nx2.view(); c2[10] = b_nx2.view(); c2[11] = b_nx2.view();
                for (uint32_t b = 0; b < Bst; ++b) { c1[12u + b] = b_rings[b].view(); c2[12u + b] = b_rings[b].view(); }
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_cn_leg, R, 1u, 1u, 288u, 1u, 1u, c1, 28u, &vp, sizeof(vp));
                stream->dispatch_threadgroups(pl_cn_fast, R, 1u, 1u, 288u, 1u, 1u, c2, 28u, &vp, sizeof(vp));
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                CHECK(std::memcmp(b_prt.host_ptr, b_prt2.host_ptr, size_t(R) * D * 2u) == 0); // 0-bit-diff!
                if (lf == 0u) CHECK(std::memcmp(b_nx1.host_ptr, b_nx2.host_ptr, size_t(R) * D * 2u) == 0);
                else          CHECK(std::memcmp(b_op1.host_ptr, b_op2.host_ptr, size_t(3u) * R * 2u * D * 2u) == 0); // 0-bit-diff!
            }
            auto bench_cn = [&](bool use_fast) -> double {
                const MetalPipeline& pcn = use_fast ? pl_cn_fast : pl_cn_leg;
                BufferView cb_l[28];
                cb_l[0] = b_moe.view(); cb_l[1] = b_scw.view(); cb_l[2] = b_oc1.view(); cb_l[3] = b_blk.view(); cb_l[4] = b_prt2.view();
                cb_l[5] = b_nxq.view(); cb_l[6] = b_msg.view(); cb_l[7] = b_od1.view(); cb_l[8] = b_op1.view();
                cb_l[9] = b_nx1.view(); cb_l[10] = b_nx1.view(); cb_l[11] = b_nx1.view();
                for (uint32_t b = 0; b < Bst; ++b) cb_l[12u + b] = b_rings[b].view();
                DsbBatchVisitP vp_cl = vp; vp_cl.flags = 1u | 128u | 256u; vp_cl.Q = 1u;
                CHECK(stream->begin_frame().ok());
                for (uint32_t v = 0; v < 48u; ++v) {
                    stream->dispatch_threadgroups(pcn, R, 1u, 1u, 288u, 1u, 1u, cb_l, 28u, &vp_cl, sizeof(vp_cl));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double tl = 0.0, tf = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a1 = bench_cn(false), b1 = bench_cn(true), b2 = bench_cn(true), a2 = bench_cn(false);
                if (c > 0) { tl += 0.5 * (a1 + a2); tf += 0.5 * (b1 + b2); }
            }
            tl /= 5.0; tf /= 5.0;
            std::printf("  [V070.1c ConvNextFast 48v] R=%2u | leg=%.3fms -> fast=%.3fms (%.2fx) [0-bit-diff]\n",
                        R, tl * 1e-3, tf * 1e-3, tl / tf);
        }
    }
    return 0;
}

int test_v070_dflash_opt(const std::string& metallib_path) {
    using namespace dynamo;
    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        const uint32_t u = static_cast<uint32_t>(h) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    };
    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 8u, &stream).ok());

    constexpr uint32_t H = 2304u, Q = 4096u, KV = 1024u, N_QKV = 6144u, I = 6912u;
    constexpr uint32_t nQ = 32u, nKV = 8u, hd = 128u, G = 144u, N_KP = 576u, V = 32768u;
    constexpr uint32_t ring_cap = 2048u;
    constexpr float kEps = 1e-6f, kRopeTheta = 1000000.0f;
    auto ceil_u = [](uint32_t a, uint32_t b) { return (a + b - 1u) / b; };
    auto rel_l2_bf16 = [&](const uint16_t* a, const uint16_t* b, size_t n, float* max_abs_out = nullptr) -> double {
        double num = 0.0, den = 0.0;
        float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
            const float d = std::fabs(fa - fb);
            if (d > mx) mx = d;
            num += double(d) * double(d);
            den += double(fa) * double(fa);
        }
        if (max_abs_out) *max_abs_out = mx;
        return std::sqrt(num / std::max(den, 1e-12));
    };
    auto fill_nvfp4 = [](uint8_t* w, uint8_t* sc, uint32_t N, uint32_t K, uint32_t seed) {
        uint32_t s = seed;
        auto nxt = [&]() -> uint32_t { s = s * 1664525u + 1013904223u; return s; };
        const size_t nbytes = size_t(N) * (K / 2u);
        for (size_t i = 0; i < nbytes; ++i) {
            const uint8_t lo = uint8_t(nxt() & 0x0Fu);
            const uint8_t hi = uint8_t((nxt() >> 4) & 0x0Fu);
            w[i] = uint8_t((hi << 4) | lo);
        }
        // Valid positive E4M3 scales in [0.125, 2.0] (e=4..8, m=0..7)
        const size_t nsc = size_t(N) * (K / 16u);
        for (size_t i = 0; i < nsc; ++i) {
            const uint32_t r = nxt();
            const uint8_t e = uint8_t(4u + (r % 5u));
            const uint8_t m = uint8_t((r >> 8) & 7u);
            sc[i] = uint8_t((e << 3) | m);
        }
    };

    struct NvP { uint32_t M, N, K, seg0_n, seg1_n, out_f32, row_offset_w, pad0; float sc2_0, sc2_1, sc2_2, pad1; };
    struct BatchRopeP { uint32_t T, nq, nkv, hd, rc, bc, l, pad0; float eps, theta; uint32_t pos0[16]; };
    struct QkvRopeNvP { uint32_t T, H, nq, nkv, hd, rc, bc, l; float eps, theta, scq, sck, scv; uint32_t p0, p1, p2; uint32_t pos0[16]; };
    struct BatchAttnP { uint32_t T, nq, nkv, hd, rc, win, max_sp, bc, l; float scale; uint32_t pos0[16], vlo[16], nsp[16]; };
    struct PcnP { uint32_t M, H, K, has_scales, sc_stride, group_shift, G, K_conv, seq_len, pack_k; float eps; uint32_t pad0; };
    struct KpP  { uint32_t M, H, G, K_conv, seq_len, has_scales, pad0, pad1; };
    struct NormP { uint32_t num_rows, dim, src_off; float eps; uint32_t seq_stride, pack_k, pad0, pad1; };
    struct UnemP { uint32_t M, N, K, out_f32, scale_stride, pad0; float scalar_scale; uint32_t pad1; };
    struct Top16P { uint32_t V, num_rows, num_chunks, row_stride; };
    struct RemapP { uint32_t count, vocab; };
    struct CatFcP { uint32_t M, N, H, is_gather; uint32_t src_row[64]; };
    struct CatP   { uint32_t num_rows, H, pad0, pad1; };
    struct LinP   { uint32_t M, N, K, has_scales, out_f32, add_res, row_off, pad0; };
    struct Wkv5B  { uint32_t chunk, nkv, hd, rc, nl, pad0; float eps, theta; uint32_t slot_idx[64], pos[64]; };
    struct Ing5Nv { uint32_t chunk, H, nkv, hd, rc, nl; float eps, theta; float kv_sc2[10]; uint32_t slot_idx[64], pos[64]; };

    uint64_t ev = 0;

    // ------------------------------------------------------------------------
    // [V070.3a] Fused `dflash_qkv_rope_ring_nvfp4_{m16,m32}` vs legacy `linear_nax_nvfp4 + rope_ring_batch`
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_lin, pl_lin64, pl_rope, pl_qkv16, pl_qkv32;
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4", &pl_lin).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_msplit64", &pl_lin64).ok());
        CHECK(dev->get_pipeline("dflash_qk_rope_write_ring_batch", &pl_rope).ok());
        CHECK(dev->get_pipeline("dflash_qkv_rope_ring_nvfp4_m16", &pl_qkv16).ok());
        CHECK(dev->get_pipeline("dflash_qkv_rope_ring_nvfp4_m32", &pl_qkv32).ok());

        MetalBuffer bx, bw, bsc, bqn, bkn, bqkv, bq_ref, bq_new;
        MetalBuffer slabs_ref[16], slabs_new[16];
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx).ok());
        CHECK(dev->alloc_shared(uint64_t(N_QKV) * (H / 2u), 128ULL, &bw).ok());
        CHECK(dev->alloc_shared(uint64_t(N_QKV) * (H / 16u), 128ULL, &bsc).ok());
        CHECK(dev->alloc_shared(uint64_t(hd) * 2ULL, 128ULL, &bqn).ok());
        CHECK(dev->alloc_shared(uint64_t(hd) * 2ULL, 128ULL, &bkn).ok());
        CHECK(dev->alloc_shared(64ULL * N_QKV * 2ULL, 128ULL, &bqkv).ok());
        CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bq_ref).ok());
        CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bq_new).ok());
        const uint64_t slab_bytes = 2ULL * ring_cap * KV * 2ULL; // 1 layer K+V
        for (uint32_t b = 0; b < 16u; ++b) {
            CHECK(dev->alloc_shared(slab_bytes, 128ULL, &slabs_ref[b]).ok());
            CHECK(dev->alloc_shared(slab_bytes, 128ULL, &slabs_new[b]).ok());
        }
        for (size_t i = 0; i < 64u * H; ++i)
            static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.06f * float(int((i * 7u + 3u) % 19u) - 9));
        fill_nvfp4(static_cast<uint8_t*>(bw.host_ptr), static_cast<uint8_t*>(bsc.host_ptr), N_QKV, H, 101u);
        for (uint32_t i = 0; i < hd; ++i) {
            static_cast<uint16_t*>(bqn.host_ptr)[i] = f32_to_bf16_u16(0.95f + 0.01f * float(i % 17u));
            static_cast<uint16_t*>(bkn.host_ptr)[i] = f32_to_bf16_u16(1.05f - 0.01f * float(i % 13u));
        }

        struct Cfg { uint32_t B, T; };
        for (Cfg cfg : std::array<Cfg, 3>{{{1u, 8u}, {4u, 6u}, {16u, 4u}}}) {
            const uint32_t M = cfg.B * cfg.T;
            for (uint32_t b = 0; b < cfg.B; ++b) {
                std::memset(slabs_ref[b].host_ptr, 0, slab_bytes);
                std::memset(slabs_new[b].host_ptr, 0, slab_bytes);
            }
            NvP np{M, N_QKV, H, Q, Q + KV, 0u, 0u, 0u, 0.017f, 0.019f, 0.021f, 0.0f};
            BatchRopeP rp{cfg.T, nQ, nKV, hd, ring_cap, cfg.B, 0u, 0u, kEps, kRopeTheta, {}};
            QkvRopeNvP qp{cfg.T, H, nQ, nKV, hd, ring_cap, cfg.B, 0u, kEps, kRopeTheta, 0.017f, 0.019f, 0.021f, 0u, 0u, 0u, {}};
            for (uint32_t b = 0; b < cfg.B; ++b) { rp.pos0[b] = 100u + b * 37u; qp.pos0[b] = rp.pos0[b]; }

            BufferView blin[4] = {bx.view(), bw.view(), bsc.view(), bqkv.view()};
            BufferView brope[20];
            brope[0] = bqkv.view(); brope[1] = bqn.view(); brope[2] = bkn.view(); brope[3] = bq_ref.view();
            for (uint32_t b = 0; b < 16u; ++b) brope[4u + b] = slabs_ref[b].view();

            BufferView bfus[22];
            bfus[0] = bx.view(); bfus[1] = bw.view(); bfus[2] = bsc.view();
            bfus[3] = bqn.view(); bfus[4] = bkn.view(); bfus[5] = bq_new.view();
            for (uint32_t b = 0; b < 16u; ++b) bfus[6u + b] = slabs_new[b].view();

            const bool use_m32 = (M > 16u);
            const MetalPipeline& pl_f = use_m32 ? pl_qkv32 : pl_qkv16;
            const uint32_t gy_f = use_m32 ? ceil_u(M, 32u) : 1u;

            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_lin, ceil_u(N_QKV, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, blin, 4u, &np, sizeof(np));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_rope, nQ + 2u * nKV, cfg.T, cfg.B, 128u, 1u, 1u, brope, 20u, &rp, sizeof(rp));
            stream->dispatch_threadgroups(pl_f, nQ + 2u * nKV, gy_f, 1u, 128u, 1u, 1u, bfus, 22u, &qp, sizeof(qp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const double rq = rel_l2_bf16(static_cast<const uint16_t*>(bq_ref.host_ptr),
                                          static_cast<const uint16_t*>(bq_new.host_ptr), size_t(M) * Q);
            double rkv = 0.0;
            for (uint32_t b = 0; b < cfg.B; ++b) {
                const uint32_t slot = rp.pos0[b] % ring_cap;
                const uint16_t* k0 = static_cast<const uint16_t*>(slabs_ref[b].host_ptr) + size_t(slot) * KV;
                const uint16_t* k1 = static_cast<const uint16_t*>(slabs_new[b].host_ptr) + size_t(slot) * KV;
                const uint16_t* v0 = static_cast<const uint16_t*>(slabs_ref[b].host_ptr) + size_t(ring_cap + slot) * KV;
                const uint16_t* v1 = static_cast<const uint16_t*>(slabs_new[b].host_ptr) + size_t(ring_cap + slot) * KV;
                rkv = std::max(rkv, rel_l2_bf16(k0, k1, size_t(cfg.T) * KV));
                rkv = std::max(rkv, rel_l2_bf16(v0, v1, size_t(cfg.T) * KV));
            }
            if (!(rq < 3e-3 && rkv < 3e-3)) {
                std::printf("  [V070.3a DEBUG] B=%u T=%u M=%u rq=%.3e rkv=%.3e\n", cfg.B, cfg.T, M, rq, rkv);
            }
            CHECK(rq < 5e-3 && rkv < 5e-3);

            auto bench_qkv = [&](int mode) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t l = 0; l < 5u; ++l) {
                    if (mode == 0) {
                        stream->dispatch_threadgroups(pl_lin, ceil_u(N_QKV, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, blin, 4u, &np, sizeof(np));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_rope, nQ + 2u * nKV, cfg.T, cfg.B, 128u, 1u, 1u, brope, 20u, &rp, sizeof(rp));
                    } else if (mode == 1) {
                        stream->dispatch_threadgroups(pl_lin64, ceil_u(N_QKV, 32u), ceil_u(M, 64u), 1u, 128u, 1u, 1u, blin, 4u, &np, sizeof(np));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_rope, nQ + 2u * nKV, cfg.T, cfg.B, 128u, 1u, 1u, brope, 20u, &rp, sizeof(rp));
                    } else {
                        stream->dispatch_threadgroups(pl_f, nQ + 2u * nKV, gy_f, 1u, 128u, 1u, 1u, bfus, 22u, &qp, sizeof(qp));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double t0 = 0.0, t1 = 0.0, t2 = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a0 = bench_qkv(0), a1 = bench_qkv(1), a2 = bench_qkv(2);
                double b2 = bench_qkv(2), b1 = bench_qkv(1), b0 = bench_qkv(0);
                if (c > 0) { t0 += 0.5 * (a0 + b0); t1 += 0.5 * (a1 + b1); t2 += 0.5 * (a2 + b2); }
            }
            t0 /= 5.0; t1 /= 5.0; t2 /= 5.0;
            std::printf("  [V070.3a QKV+RoPE 5L] B=%2u T=%u (M=%2u) | leg=%.1fus | ms64+rp=%.1fus (%.2fx) | fus=%.1fus | relQ=%.2e relKV=%.2e\n",
                        cfg.B, cfg.T, M, t0, t1, t0 / t1, t2, rq, rkv);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.3b] Direct-Device 4-SG `BK_KV=64` FlashAttention `attn_{single,fused}_nax_q16_v2` vs v1
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_s1, pl_s2, pl_f1, pl_f2;
        CHECK(dev->get_pipeline("dflash_block_attn_single_nax_q16", &pl_s1).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_single_nax_q16_v2", &pl_s2).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_fused_nax_q16", &pl_f1).ok());
        CHECK(dev->get_pipeline("dflash_block_attn_fused_nax_q16_v2", &pl_f2).ok());

        MetalBuffer bq, bo1, bo2, bml, bacc, bctr;
        MetalBuffer slabs[16];
        CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bq).ok());
        CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bo1).ok());
        CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bo2).ok());
        CHECK(dev->alloc_shared(64ULL * nQ * 16ULL * 8ULL, 128ULL, &bml).ok());
        CHECK(dev->alloc_shared(64ULL * nQ * 16ULL * hd * 4ULL, 128ULL, &bacc).ok());
        CHECK(dev->alloc_shared(2048ULL * 4ULL, 128ULL, &bctr).ok());
        const uint64_t slab_bytes = 2ULL * ring_cap * KV * 2ULL;
        for (uint32_t b = 0; b < 16u; ++b) {
            CHECK(dev->alloc_shared(slab_bytes, 128ULL, &slabs[b]).ok());
            auto* p = static_cast<uint16_t*>(slabs[b].host_ptr);
            for (size_t i = 0; i < 2u * ring_cap * KV; ++i)
                p[i] = f32_to_bf16_u16(0.08f * float(int((i * 11u + b * 17u + 5u) % 23u) - 11));
        }
        for (size_t i = 0; i < 64u * Q; ++i)
            static_cast<uint16_t*>(bq.host_ptr)[i] = f32_to_bf16_u16(0.10f * float(int((i * 13u + 1u) % 19u) - 9));

        struct ACfg { uint32_t B, T, pos0, nsp; const char* tag; };
        for (ACfg ac : std::array<ACfg, 8>{{
            {1u,  8u,  512u, 4u, "B1-512-sp4"},
            {1u,  8u, 1500u, 8u, "B1-1500-sp8"},
            {1u,  8u, 2030u, 4u, "B1-wrap-sp4"}, // ring wrap-around!
            {4u,  6u,  512u, 4u, "B4-512-sp4"},
            {16u, 4u,  512u, 1u, "B16-512-sp1"},
            {16u, 4u,  512u, 2u, "B16-512-sp2"},
            {16u, 4u, 1500u, 1u, "B16-1500-sp1"},
            {16u, 4u, 1500u, 2u, "B16-1500-sp2"},
        }}) {
            const uint32_t M = ac.B * ac.T;
            const uint32_t q_chunks = ceil_u((nQ / nKV) * ac.T, 16u);
            BatchAttnP ap{ac.T, nQ, nKV, hd, ring_cap, 2048u, std::max(ac.nsp, 2u), ac.B, 0u, 1.0f / std::sqrt(float(hd)), {}, {}, {}};
            for (uint32_t b = 0; b < ac.B; ++b) {
                ap.pos0[b] = ac.pos0 + b * 7u;
                ap.vlo[b]  = (ap.pos0[b] > 1800u) ? (ap.pos0[b] - 1800u) : 0u;
                ap.nsp[b]  = ac.nsp;
            }
            BufferView bs1[18], bs2[18], bf1[21], bf2[21];
            bs1[0] = bq.view(); bs1[1] = bo1.view();
            bs2[0] = bq.view(); bs2[1] = bo2.view();
            bf1[0] = bq.view(); bf1[1] = bml.view(); bf1[2] = bacc.view(); bf1[3] = bo1.view(); bf1[4] = bctr.view();
            bf2[0] = bq.view(); bf2[1] = bml.view(); bf2[2] = bacc.view(); bf2[3] = bo2.view(); bf2[4] = bctr.view();
            for (uint32_t b = 0; b < 16u; ++b) {
                bs1[2u + b] = slabs[b].view(); bs2[2u + b] = slabs[b].view();
                bf1[5u + b] = slabs[b].view(); bf2[5u + b] = slabs[b].view();
            }
            std::memset(bctr.host_ptr, 0, bctr.size);
            CHECK(stream->begin_frame().ok());
            if (ac.nsp == 1u) {
                stream->dispatch_threadgroups(pl_s1, nKV, 1u, ac.B * q_chunks, 128u, 1u, 1u, bs1, 18u, &ap, sizeof(ap));
                stream->dispatch_threadgroups(pl_s2, nKV, 1u, ac.B * q_chunks, 128u, 1u, 1u, bs2, 18u, &ap, sizeof(ap));
            } else {
                stream->dispatch_threadgroups(pl_f1, nKV, ac.nsp, ac.B * q_chunks, 128u, 1u, 1u, bf1, 21u, &ap, sizeof(ap));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_f2, nKV, ac.nsp, ac.B * q_chunks, 128u, 1u, 1u, bf2, 21u, &ap, sizeof(ap));
            }
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const double ra = rel_l2_bf16(static_cast<const uint16_t*>(bo1.host_ptr),
                                          static_cast<const uint16_t*>(bo2.host_ptr), size_t(M) * Q);
            CHECK(ra < 3e-3);

            auto bench_attn = [&](int mode) -> double {
                // mode 0 = v1 (legacy sp2 for B16!), mode 1 = v1 (nsp), mode 2 = v2 (nsp)
                BatchAttnP ap_m = ap;
                uint32_t nsp_m = ac.nsp;
                if (mode == 0 && ac.B == 16u) {
                    nsp_m = 2u;
                    for (uint32_t b = 0; b < ac.B; ++b) ap_m.nsp[b] = 2u;
                }
                CHECK(stream->begin_frame().ok());
                for (uint32_t l = 0; l < 5u; ++l) {
                    if (nsp_m == 1u) {
                        stream->dispatch_threadgroups(mode == 2 ? pl_s2 : pl_s1, nKV, 1u, ac.B * q_chunks, 128u, 1u, 1u, bs2, 18u, &ap_m, sizeof(ap_m));
                    } else {
                        stream->dispatch_threadgroups(mode == 2 ? pl_f2 : pl_f1, nKV, nsp_m, ac.B * q_chunks, 128u, 1u, 1u, bf2, 21u, &ap_m, sizeof(ap_m));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double t0 = 0.0, t1 = 0.0, t2 = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a0 = bench_attn(0), a1 = bench_attn(1), a2 = bench_attn(2);
                double b2 = bench_attn(2), b1 = bench_attn(1), b0 = bench_attn(0);
                if (c > 0) { t0 += 0.5 * (a0 + b0); t1 += 0.5 * (a1 + b1); t2 += 0.5 * (a2 + b2); }
            }
            t0 /= 5.0; t1 /= 5.0; t2 /= 5.0;
            std::printf("  [V070.3b Attn 5L] %-12s | leg=%.1fus | v1=%.1fus -> v2=%.1fus (%.2fx vs leg) | rel=%.2e\n",
                        ac.tag, t0, t1, t2, t0 / t2, ra);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.3c] NVFP4 SwiGLU (`db_bn16`, `msplit32`, `msplit64`) vs legacy (`nvfp4`, `nvfp4_m64`)
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_leg, pl_m64, pl_db16, pl_ms32, pl_ms64;
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4", &pl_leg).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_m64", &pl_m64).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_db_bn16", &pl_db16).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_msplit32", &pl_ms32).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_msplit64", &pl_ms64).ok());

        MetalBuffer bx, bw, bsc, bo_ref, bo_new;
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx).ok());
        CHECK(dev->alloc_shared(2ULL * I * (H / 2u), 128ULL, &bw).ok());
        CHECK(dev->alloc_shared(2ULL * I * (H / 16u), 128ULL, &bsc).ok());
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bo_ref).ok());
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bo_new).ok());
        for (size_t i = 0; i < 64u * H; ++i)
            static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 5u + 1u) % 17u) - 8));
        fill_nvfp4(static_cast<uint8_t*>(bw.host_ptr), static_cast<uint8_t*>(bsc.host_ptr), 2u * I, H, 202u);

        for (uint32_t M : {8u, 24u, 64u}) {
            NvP np{M, I, H, 0u, 0u, 0u, 0u, 0u, 0.015f, 0.018f, 0.0f, 0.0f};
            BufferView b_ref[4] = {bx.view(), bw.view(), bsc.view(), bo_ref.view()};
            BufferView b_new[4] = {bx.view(), bw.view(), bsc.view(), bo_new.view()};

            const MetalPipeline& pl_base = pl_leg; // v0.6.0 active baseline at ALL M (kMultiMSw=false)
            const uint32_t gx_base = ceil_u(I, 32u), gy_base = ceil_u(M, 16u);
            const MetalPipeline& pl_opt  = (M <= 16u) ? pl_db16 : ((M <= 32u) ? pl_ms32 : pl_ms64);
            const uint32_t gx_opt  = (M <= 16u) ? ceil_u(I, 16u) : ceil_u(I, 32u);
            const uint32_t gy_opt  = (M <= 16u) ? ceil_u(M, 16u) : ((M <= 32u) ? ceil_u(M, 32u) : ceil_u(M, 64u));

            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_base, gx_base, gy_base, 1u, 128u, 1u, 1u, b_ref, 4u, &np, sizeof(np));
            stream->dispatch_threadgroups(pl_opt,  gx_opt,  gy_opt,  1u, 128u, 1u, 1u, b_new, 4u, &np, sizeof(np));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const double rs = rel_l2_bf16(static_cast<const uint16_t*>(bo_ref.host_ptr),
                                          static_cast<const uint16_t*>(bo_new.host_ptr), size_t(M) * I);
            CHECK(rs < 2e-3);

            auto bench_sw = [&](bool opt) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t l = 0; l < 5u; ++l) {
                    if (!opt) stream->dispatch_threadgroups(pl_base, gx_base, gy_base, 1u, 128u, 1u, 1u, b_ref, 4u, &np, sizeof(np));
                    else      stream->dispatch_threadgroups(pl_opt,  gx_opt,  gy_opt,  1u, 128u, 1u, 1u, b_new, 4u, &np, sizeof(np));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double tl = 0.0, to = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a1 = bench_sw(false), b1 = bench_sw(true), b2 = bench_sw(true), a2 = bench_sw(false);
                if (c > 0) { tl += 0.5 * (a1 + a2); to += 0.5 * (b1 + b2); }
            }
            tl /= 5.0; to /= 5.0;
            std::printf("  [V070.3c SwiGLU 5L] M=%2u | leg=%.1fus -> opt=%.1fus (%.2fx) | rel=%.2e\n",
                        M, tl, to, tl / to, rs);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.3d] NVFP4 `proj_conv_res_ss` (`db16`, `msplit64`) vs legacy (`nvfp4`, `nvfp4_m64`)
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_leg, pl_m64, pl_db16, pl_ms64;
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4", &pl_leg).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_m64", &pl_m64).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_db16", &pl_db16).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_msplit64", &pl_ms64).ok());

        MetalBuffer bx, bw, bsc, bbk, bdk, bres, bo_ref, bo_new, bss_ref, bss_new;
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bx).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * (I / 2u), 128ULL, &bw).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * (I / 16u), 128ULL, &bsc).ok());
        CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &bbk).ok());
        CHECK(dev->alloc_shared(64ULL * 4ULL * G * 2ULL, 128ULL, &bdk).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bres).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bo_ref).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bo_new).ok());
        CHECK(dev->alloc_shared(64ULL * 256ULL * 4ULL, 128ULL, &bss_ref).ok());
        CHECK(dev->alloc_shared(64ULL * 256ULL * 4ULL, 128ULL, &bss_new).ok());
        for (size_t i = 0; i < 64u * I; ++i)
            static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.04f * float(int((i * 3u + 2u) % 15u) - 7));
        fill_nvfp4(static_cast<uint8_t*>(bw.host_ptr), static_cast<uint8_t*>(bsc.host_ptr), H, I, 303u);
        for (size_t i = 0; i < 4u * H; ++i)
            static_cast<uint16_t*>(bbk.host_ptr)[i] = f32_to_bf16_u16(0.5f + 0.03f * float(int(i % 11u) - 5));
        for (size_t i = 0; i < 64u * 4u * G; ++i)
            static_cast<uint16_t*>(bdk.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u) % 13u) - 6));
        for (size_t i = 0; i < 64u * H; ++i)
            static_cast<uint16_t*>(bres.host_ptr)[i] = f32_to_bf16_u16(0.12f * float(int((i * 9u) % 19u) - 9));

        struct PCfg { uint32_t M, seq, K; const char* tag; };
        for (PCfg pc : std::array<PCfg, 6>{{
            {8u,  8u, Q, "O-M8"},  {8u,  8u, I, "D-M8"},
            {24u, 6u, Q, "O-M24"}, {24u, 6u, I, "D-M24"},
            {64u, 4u, Q, "O-M64"}, {64u, 4u, I, "D-M64"},
        }}) {
            uint32_t sc2_bits = 0;
            const float sc2 = 0.016f;
            std::memcpy(&sc2_bits, &sc2, 4);
            const uint32_t pk = (pc.seq <= 16u) ? ((16u / pc.seq) * pc.seq) : 16u;
            PcnP pp{pc.M, H, pc.K, 1u, H, 6u, G, 2u, pc.seq, (pk < 16u) ? pk : 0u, kEps, sc2_bits};
            BufferView b_ref[8] = {bx.view(), bw.view(), bsc.view(), bbk.view(), bdk.view(), bres.view(), bo_ref.view(), bss_ref.view()};
            BufferView b_new[8] = {bx.view(), bw.view(), bsc.view(), bbk.view(), bdk.view(), bres.view(), bo_new.view(), bss_new.view()};

            const bool big = (pc.M > 16u);
            const MetalPipeline& pl_base = pl_leg; // v0.6.0 active baseline at ALL M (kMultiMPcn=false)
            const MetalPipeline& pl_opt  = big ? pl_ms64 : pl_db16;
            const uint32_t gx = ceil_u(H, 16u);
            const uint32_t gy_base = ceil_u(pc.M, pk);
            const uint32_t gy_opt  = big ? ceil_u(pc.M, 64u) : ceil_u(pc.M, pk);

            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_base, gx, gy_base, 1u, 128u, 1u, 1u, b_ref, 8u, &pp, sizeof(pp));
            stream->dispatch_threadgroups(pl_opt,  gx, gy_opt,  1u, 128u, 1u, 1u, b_new, 8u, &pp, sizeof(pp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());
            const double rr = rel_l2_bf16(static_cast<const uint16_t*>(bo_ref.host_ptr),
                                          static_cast<const uint16_t*>(bo_new.host_ptr), size_t(pc.M) * H);
            CHECK(rr < 2e-3);
            for (uint32_t r = 0; r < pc.M; ++r) {
                double s0 = 0.0, s1 = 0.0;
                for (uint32_t t = 0; t < gx; ++t) {
                    s0 += static_cast<const float*>(bss_ref.host_ptr)[r * gx + t];
                    s1 += static_cast<const float*>(bss_new.host_ptr)[r * gx + t];
                }
                CHECK(std::fabs(s0 - s1) / std::max(std::fabs(s0), 1e-6) < 2e-3);
            }

            auto bench_pcn = [&](bool opt) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t l = 0; l < 5u; ++l) {
                    if (!opt) stream->dispatch_threadgroups(pl_base, gx, gy_base, 1u, 128u, 1u, 1u, b_ref, 8u, &pp, sizeof(pp));
                    else      stream->dispatch_threadgroups(pl_opt,  gx, gy_opt,  1u, 128u, 1u, 1u, b_new, 8u, &pp, sizeof(pp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double tl = 0.0, to = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a1 = bench_pcn(false), b1 = bench_pcn(true), b2 = bench_pcn(true), a2 = bench_pcn(false);
                if (c > 0) { tl += 0.5 * (a1 + a2); to += 0.5 * (b1 + b2); }
            }
            tl /= 5.0; to /= 5.0;
            std::printf("  [V070.3d PCN 5L] %-6s | leg=%.1fus -> opt=%.1fus (%.2fx) | rel=%.2e\n",
                        pc.tag, tl, to, tl / to, rr);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.3e] Direct-Device INT8 `ln_kp_dyn_conv_int8` (`direct16`, `msplit64`) vs legacy
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_leg, pl_d16, pl_m64;
        CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_bk256", &pl_leg).ok());
        CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_direct16", &pl_d16).ok());
        CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_msplit64", &pl_m64).ok());

        MetalBuffer bx, bss, bln, bkpw, bkpsc, bbk, bdk_ref, bdk_new, bc_ref, bc_new;
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx).ok());
        CHECK(dev->alloc_shared(64ULL * 144ULL * 4ULL, 128ULL, &bss).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &bln).ok());
        CHECK(dev->alloc_shared(uint64_t(N_KP) * H, 128ULL, &bkpw).ok());
        CHECK(dev->alloc_shared(uint64_t(N_KP) * 4ULL, 128ULL, &bkpsc).ok());
        CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &bbk).ok());
        CHECK(dev->alloc_shared(64ULL * 4ULL * G * 2ULL, 128ULL, &bdk_ref).ok());
        CHECK(dev->alloc_shared(64ULL * 4ULL * G * 2ULL, 128ULL, &bdk_new).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bc_ref).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bc_new).ok());
        for (size_t i = 0; i < 64u * H; ++i)
            static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.11f * float(int((i * 7u + 1u) % 19u) - 9));
        for (size_t i = 0; i < 64u * 144u; ++i) static_cast<float*>(bss.host_ptr)[i] = 1.2f + 0.05f * float(i % 13u);
        for (uint32_t i = 0; i < H; ++i) static_cast<uint16_t*>(bln.host_ptr)[i] = f32_to_bf16_u16(0.9f + 0.02f * float(i % 11u));
        for (size_t i = 0; i < size_t(N_KP) * H; ++i) static_cast<int8_t*>(bkpw.host_ptr)[i] = int8_t(int((i * 17u + 3u) % 201u) - 100);
        for (uint32_t i = 0; i < N_KP; ++i) static_cast<float*>(bkpsc.host_ptr)[i] = 0.0025f * float(1u + (i % 7u));
        for (size_t i = 0; i < 4u * H; ++i) static_cast<uint16_t*>(bbk.host_ptr)[i] = f32_to_bf16_u16(0.5f + 0.02f * float(int(i % 9u) - 4));

        uint32_t eps_bits = 0;
        std::memcpy(&eps_bits, &kEps, 4);
        struct KCfg { uint32_t M, seq; };
        for (KCfg kc : std::array<KCfg, 3>{{{8u, 8u}, {24u, 6u}, {64u, 4u}}}) {
            KpP kp{kc.M, H, G, 2u, kc.seq, 1u, (144u << 8u), eps_bits};
            BufferView b_ref[8] = {bx.view(), bss.view(), bln.view(), bkpw.view(), bkpsc.view(), bbk.view(), bdk_ref.view(), bc_ref.view()};
            BufferView b_new[8] = {bx.view(), bss.view(), bln.view(), bkpw.view(), bkpsc.view(), bbk.view(), bdk_new.view(), bc_new.view()};
            const MetalPipeline& pl_opt = pl_d16; // direct16 BK=256 (9 K-iters, 144 TGs at M=64!)
            const uint32_t gx = ceil_u(N_KP, 16u);
            const uint32_t gy_leg = ceil_u(kc.M, 16u);
            const uint32_t gy_opt = ceil_u(kc.M, 16u);

            std::memset(bdk_ref.host_ptr, 0, bdk_ref.size);
            std::memset(bdk_new.host_ptr, 0, bdk_new.size);
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_leg, gx, gy_leg, 1u, 128u, 1u, 1u, b_ref, 8u, &kp, sizeof(kp));
            stream->dispatch_threadgroups(pl_opt, gx, gy_opt, 1u, 128u, 1u, 1u, b_new, 8u, &kp, sizeof(kp));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const double rdk = rel_l2_bf16(static_cast<const uint16_t*>(bdk_ref.host_ptr),
                                           static_cast<const uint16_t*>(bdk_new.host_ptr), size_t(kc.M) * 4u * G);
            const double rco = rel_l2_bf16(static_cast<const uint16_t*>(bc_ref.host_ptr),
                                           static_cast<const uint16_t*>(bc_new.host_ptr), size_t(kc.M) * H);
            CHECK(rdk < 2e-3 && rco < 2e-3);

            auto bench_kp = [&](bool opt) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t l = 0; l < 10u; ++l) {
                    if (!opt) stream->dispatch_threadgroups(pl_leg, gx, gy_leg, 1u, 128u, 1u, 1u, b_ref, 8u, &kp, sizeof(kp));
                    else      stream->dispatch_threadgroups(pl_opt, gx, gy_opt, 1u, 128u, 1u, 1u, b_new, 8u, &kp, sizeof(kp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            double tl = 0.0, to = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a1 = bench_kp(false), b1 = bench_kp(true), b2 = bench_kp(true), a2 = bench_kp(false);
                if (c > 0) { tl += 0.5 * (a1 + a2); to += 0.5 * (b1 + b2); }
            }
            tl /= 5.0; to /= 5.0;
            std::printf("  [V070.3e LnKp 10x] M=%2u | leg=%.1fus -> d16=%.1fus (%.2fx) | relDK=%.2e relC=%.2e\n",
                        kc.M, tl, to, tl / to, rdk, rco);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.3f] Dual Norm + Direct FP8 Head (`dspark_unembed_fp8_nax_direct_m{16,32,64}`) + Fused Top16+Remap
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_nm_leg, pl_nm_dual;
        MetalPipeline pl_u16_l, pl_u32_l, pl_u48_l;
        MetalPipeline pl_u16_d, pl_u32_d, pl_u64_d;
        MetalPipeline pl_tk_s1, pl_tk_s2, pl_remap, pl_tk_fus, pl_tk_1r;
        CHECK(dev->get_pipeline("dflash_final_norm_pack", &pl_nm_leg).ok());
        CHECK(dev->get_pipeline("dflash_final_norm_pack_dual", &pl_nm_dual).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax", &pl_u16_l).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_m32", &pl_u32_l).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_m48", &pl_u48_l).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_direct_m16", &pl_u16_d).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_direct_m32", &pl_u32_d).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_direct_m64", &pl_u64_d).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage1_bf16", &pl_tk_s1).ok());
        CHECK(dev->get_pipeline("dflash_topk16_stage2", &pl_tk_s2).ok());
        CHECK(dev->get_pipeline("dflash_remap_shortlist_ids", &pl_remap).ok());
        CHECK(dev->get_pipeline("dflash_topk16_fused_bf16_remap", &pl_tk_fus).ok());
        CHECK(dev->get_pipeline("dflash_topk16_1row_bf16_remap", &pl_tk_1r).ok());

        MetalBuffer bx, bss, bnw, bhn_ref, bhn_new, bhh, bhsc, bw_fp8, bw_sc, blog_ref, blog_new;
        MetalBuffer bs1_id, bs1_val, bctr, blut, bcid_ref, bcval_ref, bcid_f, bcval_f, bcid_1r, bcval_1r;
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx).ok());
        CHECK(dev->alloc_shared(64ULL * 144ULL * 4ULL, 128ULL, &bss).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &bnw).ok());
        CHECK(dev->alloc_shared(48ULL * H * 2ULL, 128ULL, &bhn_ref).ok());
        CHECK(dev->alloc_shared(48ULL * H * 2ULL, 128ULL, &bhn_new).ok());
        CHECK(dev->alloc_shared(48ULL * H * 2ULL, 128ULL, &bhh).ok());
        CHECK(dev->alloc_shared(48ULL * 4ULL, 128ULL, &bhsc).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * H, 128ULL, &bw_fp8).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * 4ULL, 128ULL, &bw_sc).ok());
        CHECK(dev->alloc_shared(48ULL * V * 2ULL, 128ULL, &blog_ref).ok());
        CHECK(dev->alloc_shared(48ULL * V * 2ULL, 128ULL, &blog_new).ok());
        CHECK(dev->alloc_shared(48ULL * 64ULL * 16ULL * 4ULL, 128ULL, &bs1_id).ok());
        CHECK(dev->alloc_shared(48ULL * 64ULL * 16ULL * 4ULL, 128ULL, &bs1_val).ok());
        CHECK(dev->alloc_shared(64ULL * 4ULL, 128ULL, &bctr).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * 4ULL, 128ULL, &blut).ok());
        CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcid_ref).ok());
        CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcval_ref).ok());
        CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcid_f).ok());
        CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcval_f).ok());
        CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcid_1r).ok());
        CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcval_1r).ok());

        for (size_t i = 0; i < 64u * H; ++i)
            static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.15f * float(int((i * 11u + 5u) % 21u) - 10));
        for (size_t i = 0; i < 64u * 144u; ++i) static_cast<float*>(bss.host_ptr)[i] = 2.0f + 0.1f * float(i % 9u);
        for (uint32_t i = 0; i < H; ++i) static_cast<uint16_t*>(bnw.host_ptr)[i] = f32_to_bf16_u16(1.0f + 0.02f * float(int(i % 13u) - 6));
        {
            uint32_t s = 404u;
            for (size_t i = 0; i < size_t(V) * H; ++i) {
                s = s * 1664525u + 1013904223u;
                const uint8_t sign = uint8_t((s >> 31) << 7);
                const uint8_t e = uint8_t(3u + ((s >> 24) % 9u)); // e=3..11 (finite, safe!)
                const uint8_t m = uint8_t((s >> 16) & 7u);
                static_cast<uint8_t*>(bw_fp8.host_ptr)[i] = uint8_t(sign | (e << 3) | m);
            }
        }
        for (uint32_t i = 0; i < V; ++i) {
            static_cast<float*>(bw_sc.host_ptr)[i] = 0.01f + 0.002f * float(i % 11u);
            static_cast<uint32_t*>(blut.host_ptr)[i] = (i * 5u + 17u) % 200000u;
        }

        struct HCfg { uint32_t B, K, T; };
        for (HCfg hc : std::array<HCfg, 3>{{{1u, 7u, 8u}, {4u, 5u, 6u}, {16u, 3u, 4u}}}) {
            const uint32_t M_prop = hc.B * hc.K;
            NormP nmp{M_prop, H, 0u, kEps, hc.T, hc.K, 144u, hc.B * hc.T};
            UnemP up{M_prop, V, H, 0u, 1u, 0u, 1.0f, 0u};
            const uint32_t nc = (V <= 32768u) ? ceil_u(V, 2048u) : 64u;
            Top16P tp_leg{V, M_prop, nc, V};
            Top16P tp_rem{V, M_prop, nc | 0x80000000u, V};
            RemapP rmp{M_prop * 16u, V};

            BufferView bnm_l[4] = {bx.view(), bss.view(), bnw.view(), bhn_ref.view()};
            BufferView bnm_d[6] = {bx.view(), bss.view(), bnw.view(), bhn_new.view(), bhh.view(), bhsc.view()};
            BufferView bu_l[4]  = {bhn_ref.view(), bw_fp8.view(), bw_sc.view(), blog_ref.view()};
            BufferView bu_d[5]  = {bhh.view(), bhsc.view(), bw_fp8.view(), bw_sc.view(), blog_new.view()};
            BufferView bs1[3]   = {blog_ref.view(), bs1_id.view(), bs1_val.view()};
            BufferView bs2[4]   = {bs1_id.view(), bs1_val.view(), bcid_ref.view(), bcval_ref.view()};
            BufferView brm[2]   = {bcid_ref.view(), blut.view()};
            BufferView btf[7]   = {blog_ref.view(), bs1_id.view(), bs1_val.view(), bcid_f.view(), bcval_f.view(), bctr.view(), blut.view()};
            BufferView bt1[4]   = {blog_ref.view(), bcid_1r.view(), bcval_1r.view(), blut.view()};

            const MetalPipeline& pl_ul = (M_prop <= 16u) ? pl_u16_l : ((M_prop <= 32u) ? pl_u32_l : pl_u48_l);
            const uint32_t gy_ul = 1u;
            const MetalPipeline& pl_ud = (M_prop <= 16u) ? pl_u16_d : ((M_prop <= 32u) ? pl_u32_d : pl_u64_d);

            std::memset(bctr.host_ptr, 0, bctr.size);
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_nm_leg,  ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, bnm_l, 4u, &nmp, sizeof(nmp));
            stream->dispatch_threadgroups(pl_nm_dual, M_prop, 1u, 1u, 288u, 1u, 1u, bnm_d, 6u, &nmp, sizeof(nmp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_ul, ceil_u(V, 32u), gy_ul, 1u, 128u, 1u, 1u, bu_l, 4u, &up, sizeof(up));
            stream->dispatch_threadgroups(pl_ud, ceil_u(V, 64u), 1u,    1u, 128u, 1u, 1u, bu_d, 5u, &up, sizeof(up));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_tk_s1, nc, M_prop, 1u, 256u, 1u, 1u, bs1, 3u, &tp_leg, sizeof(tp_leg));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_tk_s2, M_prop, 1u, 1u, 256u, 1u, 1u, bs2, 4u, &tp_leg, sizeof(tp_leg));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_remap, ceil_u(M_prop * 16u, 128u), 1u, 1u, 128u, 1u, 1u, brm, 2u, &rmp, sizeof(rmp));
            stream->dispatch_threadgroups(pl_tk_fus, nc, M_prop, 1u, 256u, 1u, 1u, btf, 7u, &tp_rem, sizeof(tp_rem));
            stream->dispatch_threadgroups(pl_tk_1r, M_prop, 1u, 1u, 256u, 1u, 1u, bt1, 4u, &tp_rem, sizeof(tp_rem));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            // 1. Exact 0-bit-diff norm output
            CHECK(std::memcmp(bhn_ref.host_ptr, bhn_new.host_ptr, size_t(M_prop) * H * 2u) == 0);
            // 2. Direct FP8 unembed matches legacy tightly
            const double ru = rel_l2_bf16(static_cast<const uint16_t*>(blog_ref.host_ptr),
                                          static_cast<const uint16_t*>(blog_new.host_ptr), size_t(M_prop) * V);
            if (!(ru < 3e-3)) {
                std::printf("  [V070.3f DEBUG] M=%u ru=%.3e ref0=%.4f new0=%.4f\n", M_prop, ru,
                            bf16_u16_to_f32(static_cast<const uint16_t*>(blog_ref.host_ptr)[0]),
                            bf16_u16_to_f32(static_cast<const uint16_t*>(blog_new.host_ptr)[0]));
            }
            CHECK(ru < 3e-3);
            // 3. Exact 0-bit-diff Top-16 + shortlist remap on BOTH fused and 1row!
            CHECK(std::memcmp(bcid_ref.host_ptr,  bcid_f.host_ptr,  size_t(M_prop) * 16u * 4u) == 0);
            CHECK(std::memcmp(bcval_ref.host_ptr, bcval_f.host_ptr, size_t(M_prop) * 16u * 4u) == 0);
            CHECK(std::memcmp(bcid_ref.host_ptr,  bcid_1r.host_ptr, size_t(M_prop) * 16u * 4u) == 0);
            CHECK(std::memcmp(bcval_ref.host_ptr, bcval_1r.host_ptr, size_t(M_prop) * 16u * 4u) == 0);

            auto bench_head = [&](int mode) -> double {
                // mode 0 = legacy (nm + u_leg + s1 + s2 + remap), mode 1 = direct + tk_fus, mode 2 = direct + tk_1r
                CHECK(stream->begin_frame().ok());
                for (uint32_t rep = 0; rep < 4u; ++rep) {
                    if (mode == 0) {
                        stream->dispatch_threadgroups(pl_nm_leg, ceil_u(H, 32u), 1u, 1u, 128u, 1u, 1u, bnm_l, 4u, &nmp, sizeof(nmp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_ul, ceil_u(V, 32u), 1u, 1u, 128u, 1u, 1u, bu_l, 4u, &up, sizeof(up));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_tk_s1, nc, M_prop, 1u, 256u, 1u, 1u, bs1, 3u, &tp_leg, sizeof(tp_leg));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_tk_s2, M_prop, 1u, 1u, 256u, 1u, 1u, bs2, 4u, &tp_leg, sizeof(tp_leg));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_remap, ceil_u(M_prop * 16u, 128u), 1u, 1u, 128u, 1u, 1u, brm, 2u, &rmp, sizeof(rmp));
                    } else {
                        stream->dispatch_threadgroups(pl_nm_dual, M_prop, 1u, 1u, 288u, 1u, 1u, bnm_d, 6u, &nmp, sizeof(nmp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_ud, ceil_u(V, 64u), 1u, 1u, 128u, 1u, 1u, bu_d, 5u, &up, sizeof(up));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        if (mode == 1) {
                            stream->dispatch_threadgroups(pl_tk_fus, nc, M_prop, 1u, 256u, 1u, 1u, btf, 7u, &tp_rem, sizeof(tp_rem));
                        } else {
                            stream->dispatch_threadgroups(pl_tk_1r, M_prop, 1u, 1u, 256u, 1u, 1u, bt1, 4u, &tp_rem, sizeof(tp_rem));
                        }
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us() / 4.0;
            };
            double t0 = 0.0, t1 = 0.0, t2 = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a0 = bench_head(0), a1 = bench_head(1), a2 = bench_head(2);
                double b2 = bench_head(2), b1 = bench_head(1), b0 = bench_head(0);
                if (c > 0) { t0 += 0.5 * (a0 + b0); t1 += 0.5 * (a1 + b1); t2 += 0.5 * (a2 + b2); }
            }
            t0 /= 5.0; t1 /= 5.0; t2 /= 5.0;
            std::printf("  [V070.3f Head32K] B=%2u M=%2u | leg=%.1fus | dir+fus=%.1fus | dir+1r=%.1fus (best=%.2fx) | relU=%.2e [0-bit Top16/Norm]\n",
                        hc.B, M_prop, t0, t1, t2, t0 / std::min(t1, t2), ru);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.3g] Fused Ingest (`dflash_concat_fc_int8` + `dflash_ingest_kv_all5_nvfp4_batch`) vs legacy 9-disp
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_cat, pl_fc_leg, pl_norm, pl_lin_nv, pl_wkv5, pl_cat_fc, pl_ing5;
        CHECK(dev->get_pipeline("dflash_concat_taps", &pl_cat).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_int8", &pl_fc_leg).ok());
        CHECK(dev->get_pipeline("dflash_rmsnorm_bf16", &pl_norm).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4", &pl_lin_nv).ok());
        CHECK(dev->get_pipeline("dflash_write_kv_all5_batch", &pl_wkv5).ok());
        CHECK(dev->get_pipeline("dflash_concat_fc_int8", &pl_cat_fc).ok());
        CHECK(dev->get_pipeline("dflash_ingest_kv_all5_nvfp4_batch", &pl_ing5).ok());

        MetalBuffer btaps[4], bcat, bfcw, bfcsc, bnw, bh_ref, bh_new, bhn_ref, bhn_new;
        MetalBuffer bkvw, bkvsc, bkv_tmp, bkn[5], slabs_ref[16], slabs_new[16];
        for (uint32_t t = 0; t < 4u; ++t) {
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &btaps[t]).ok());
            for (size_t i = 0; i < 64u * H; ++i)
                static_cast<uint16_t*>(btaps[t].host_ptr)[i] = f32_to_bf16_u16(0.06f * float(int((i * 5u + t * 13u) % 19u) - 9));
        }
        CHECK(dev->alloc_shared(64ULL * 4ULL * H * 2ULL, 128ULL, &bcat).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 4ULL * H, 128ULL, &bfcw).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 4ULL, 128ULL, &bfcsc).ok());
        CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &bnw).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bh_ref).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bh_new).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bhn_ref).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bhn_new).ok());
        CHECK(dev->alloc_shared(5ULL * 2ULL * KV * (H / 2u), 128ULL, &bkvw).ok());
        CHECK(dev->alloc_shared(5ULL * 2ULL * KV * (H / 16u), 128ULL, &bkvsc).ok());
        CHECK(dev->alloc_shared(5ULL * 64ULL * 2ULL * KV * 2ULL, 128ULL, &bkv_tmp).ok());
        for (uint32_t l = 0; l < 5u; ++l) {
            CHECK(dev->alloc_shared(uint64_t(hd) * 2ULL, 128ULL, &bkn[l]).ok());
            for (uint32_t i = 0; i < hd; ++i)
                static_cast<uint16_t*>(bkn[l].host_ptr)[i] = f32_to_bf16_u16(0.95f + 0.01f * float((i + l * 7u) % 15u));
        }
        const uint64_t slab5_bytes = 5ULL * 2ULL * ring_cap * KV * 2ULL;
        for (uint32_t b = 0; b < 16u; ++b) {
            CHECK(dev->alloc_shared(slab5_bytes, 128ULL, &slabs_ref[b]).ok());
            CHECK(dev->alloc_shared(slab5_bytes, 128ULL, &slabs_new[b]).ok());
        }
        for (size_t i = 0; i < size_t(H) * 4u * H; ++i)
            static_cast<int8_t*>(bfcw.host_ptr)[i] = int8_t(int((i * 19u + 7u) % 199u) - 99);
        for (uint32_t i = 0; i < H; ++i) {
            static_cast<float*>(bfcsc.host_ptr)[i] = 0.002f + 0.0003f * float(i % 9u);
            static_cast<uint16_t*>(bnw.host_ptr)[i] = f32_to_bf16_u16(1.0f + 0.01f * float(int(i % 11u) - 5));
        }
        fill_nvfp4(static_cast<uint8_t*>(bkvw.host_ptr), static_cast<uint8_t*>(bkvsc.host_ptr), 10u * KV, H, 505u);

        for (uint32_t chunk : {4u, 16u, 38u}) {
            for (uint32_t b = 0; b < 16u; ++b) {
                std::memset(slabs_ref[b].host_ptr, 0, slab5_bytes);
                std::memset(slabs_new[b].host_ptr, 0, slab5_bytes);
            }
            CatP cp{chunk, H, 0u, 0u};
            LinP lp{chunk, H, 4u * H, 1u, 0u, 0u, 0u, 0u};
            NormP nmp{chunk, H, 0u, kEps, 0u, 0u, 0u, 0u};
            CatFcP cfp{chunk, H, H, 0u, {}};
            Wkv5B wp{chunk, nKV, hd, ring_cap, 5u, 0u, kEps, kRopeTheta, {}, {}};
            Ing5Nv ip{chunk, H, nKV, hd, ring_cap, 5u, kEps, kRopeTheta, {}, {}, {}};
            for (uint32_t l = 0; l < 5u; ++l) {
                ip.kv_sc2[l * 2u + 0u] = 0.015f + 0.001f * float(l);
                ip.kv_sc2[l * 2u + 1u] = 0.018f + 0.001f * float(l);
            }
            for (uint32_t m = 0; m < chunk; ++m) {
                wp.slot_idx[m] = m % 16u;
                wp.pos[m]      = 120u + m * 3u;
                ip.slot_idx[m] = wp.slot_idx[m];
                ip.pos[m]      = wp.pos[m];
            }

            BufferView b_cat[5]   = {btaps[0].view(), btaps[1].view(), btaps[2].view(), btaps[3].view(), bcat.view()};
            BufferView b_fc[5]    = {bcat.view(), bfcw.view(), bfcsc.view(), bh_ref.view(), bh_ref.view()};
            BufferView b_nm1[3]   = {bh_ref.view(), bnw.view(), bhn_ref.view()};
            BufferView b_catfc[7] = {btaps[0].view(), btaps[1].view(), btaps[2].view(), btaps[3].view(), bfcw.view(), bfcsc.view(), bh_new.view()};
            BufferView b_nm2[3]   = {bh_new.view(), bnw.view(), bhn_new.view()};

            BufferView b_wkv[22];
            b_wkv[0] = bkv_tmp.view();
            for (uint32_t l = 0; l < 5u; ++l) b_wkv[1u + l] = bkn[l].view();
            for (uint32_t b = 0; b < 16u; ++b) b_wkv[6u + b] = slabs_ref[b].view();

            BufferView b_ing[24];
            b_ing[0] = bhn_new.view(); b_ing[1] = bkvw.view(); b_ing[2] = bkvsc.view();
            for (uint32_t l = 0; l < 5u; ++l) b_ing[3u + l] = bkn[l].view();
            for (uint32_t b = 0; b < 16u; ++b) b_ing[8u + b] = slabs_new[b].view();

            const uint64_t l_w_bytes  = uint64_t(2u * KV) * (H / 2u);
            const uint64_t l_sc_bytes = uint64_t(2u * KV) * (H / 16u);
            const uint64_t l_kv_bytes = uint64_t(chunk) * 2u * KV * 2u;

            CHECK(stream->begin_frame().ok());
            // Legacy 9 dispatches
            stream->dispatch_threadgroups(pl_cat, ceil_u(H / 8u, 64u), chunk, 1u, 64u, 1u, 1u, b_cat, 5u, &cp, sizeof(cp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_fc_leg, ceil_u(H, 32u), ceil_u(chunk, 16u), 1u, 128u, 1u, 1u, b_fc, 5u, &lp, sizeof(lp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_norm, chunk, 1u, 1u, 256u, 1u, 1u, b_nm1, 3u, &nmp, sizeof(nmp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            for (uint32_t l = 0; l < 5u; ++l) {
                NvP np{chunk, 2u * KV, H, KV, 2u * KV, 0u, 0u, 0u, ip.kv_sc2[l * 2u], ip.kv_sc2[l * 2u + 1u], 1.0f, 0.0f};
                BufferView bl[4] = {bhn_ref.view(), bkvw.view(l * l_w_bytes, l_w_bytes),
                                    bkvsc.view(l * l_sc_bytes, l_sc_bytes), bkv_tmp.view(l * l_kv_bytes, l_kv_bytes)};
                stream->dispatch_threadgroups(pl_lin_nv, ceil_u(2u * KV, 32u), ceil_u(chunk, 16u), 1u, 128u, 1u, 1u, bl, 4u, &np, sizeof(np));
            }
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_wkv5, 2u * nKV, chunk, 5u, 128u, 1u, 1u, b_wkv, 22u, &wp, sizeof(wp));
            // Fused 3 dispatches
            stream->dispatch_threadgroups(pl_cat_fc, ceil_u(H, 32u), ceil_u(chunk, 16u), 1u, 128u, 1u, 1u, b_catfc, 7u, &cfp, sizeof(cfp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_norm, chunk, 1u, 1u, 256u, 1u, 1u, b_nm2, 3u, &nmp, sizeof(nmp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_ing5, 2u * nKV, ceil_u(chunk, 16u), 5u, 128u, 1u, 1u, b_ing, 24u, &ip, sizeof(ip));
            CHECK(stream->commit(&ev).ok());
            CHECK(stream->wait_event(ev).ok());

            const double rfc = rel_l2_bf16(static_cast<const uint16_t*>(bh_ref.host_ptr),
                                           static_cast<const uint16_t*>(bh_new.host_ptr), size_t(chunk) * H);
            double rkv5 = 0.0;
            for (uint32_t m = 0; m < chunk; ++m) {
                const uint32_t b = ip.slot_idx[m], slot = ip.pos[m] % ring_cap;
                for (uint32_t l = 0; l < 5u; ++l) {
                    const size_t k_off = (size_t(2u * l) * ring_cap + slot) * KV;
                    const size_t v_off = (size_t(2u * l + 1u) * ring_cap + slot) * KV;
                    rkv5 = std::max(rkv5, rel_l2_bf16(static_cast<const uint16_t*>(slabs_ref[b].host_ptr) + k_off,
                                                      static_cast<const uint16_t*>(slabs_new[b].host_ptr) + k_off, KV));
                    rkv5 = std::max(rkv5, rel_l2_bf16(static_cast<const uint16_t*>(slabs_ref[b].host_ptr) + v_off,
                                                      static_cast<const uint16_t*>(slabs_new[b].host_ptr) + v_off, KV));
                }
            }
            CHECK(rfc < 2e-3 && rkv5 < 3e-3);

            auto bench_ing = [&](bool fused) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t rep = 0; rep < 4u; ++rep) {
                    if (!fused) {
                        stream->dispatch_threadgroups(pl_cat, ceil_u(H / 8u, 64u), chunk, 1u, 64u, 1u, 1u, b_cat, 5u, &cp, sizeof(cp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_fc_leg, ceil_u(H, 32u), ceil_u(chunk, 16u), 1u, 128u, 1u, 1u, b_fc, 5u, &lp, sizeof(lp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_norm, chunk, 1u, 1u, 256u, 1u, 1u, b_nm1, 3u, &nmp, sizeof(nmp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        for (uint32_t l = 0; l < 5u; ++l) {
                            NvP np{chunk, 2u * KV, H, KV, 2u * KV, 0u, 0u, 0u, ip.kv_sc2[l * 2u], ip.kv_sc2[l * 2u + 1u], 1.0f, 0.0f};
                            BufferView bl[4] = {bhn_ref.view(), bkvw.view(l * l_w_bytes, l_w_bytes),
                                                bkvsc.view(l * l_sc_bytes, l_sc_bytes), bkv_tmp.view(l * l_kv_bytes, l_kv_bytes)};
                            stream->dispatch_threadgroups(pl_lin_nv, ceil_u(2u * KV, 32u), ceil_u(chunk, 16u), 1u, 128u, 1u, 1u, bl, 4u, &np, sizeof(np));
                        }
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_wkv5, 2u * nKV, chunk, 5u, 128u, 1u, 1u, b_wkv, 22u, &wp, sizeof(wp));
                    } else {
                        stream->dispatch_threadgroups(pl_cat_fc, ceil_u(H, 32u), ceil_u(chunk, 16u), 1u, 128u, 1u, 1u, b_catfc, 7u, &cfp, sizeof(cfp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_norm, chunk, 1u, 1u, 256u, 1u, 1u, b_nm2, 3u, &nmp, sizeof(nmp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_ing5, 2u * nKV, ceil_u(chunk, 16u), 5u, 128u, 1u, 1u, b_ing, 24u, &ip, sizeof(ip));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok());
                CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us() / 4.0;
            };
            double tl = 0.0, tf = 0.0;
            for (int c = 0; c < 6; ++c) {
                double a1 = bench_ing(false), b1 = bench_ing(true), b2 = bench_ing(true), a2 = bench_ing(false);
                if (c > 0) { tl += 0.5 * (a1 + a2); tf += 0.5 * (b1 + b2); }
            }
            tl /= 5.0; tf /= 5.0;
            std::printf("  [V070.3g Ingest 9->3d] chunk=%2u | leg=%.1fus -> fus=%.1fus (%.2fx) | relFC=%.2e relKV5=%.2e\n",
                        chunk, tl, tf, tl / tf, rfc, rkv5);
        }
    }

    // ------------------------------------------------------------------------
    // [V070.3h] Pure-FP16 `half x half` NVFP4 NAX + `sg4` Direct FP8 Head ABBA
    // ------------------------------------------------------------------------
    {
        auto f32_to_f16_u16 = [](float v) -> uint16_t {
            uint32_t x = 0; std::memcpy(&x, &v, 4);
            const uint32_t s = (x >> 16) & 0x8000u;
            const int e = int((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t m = x & 0x7FFFFFu;
            if (e <= 0) return uint16_t(s);
            if (e >= 31) return uint16_t(s | 0x7BFFu);
            return uint16_t(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
        };
        auto f16_u16_to_f32 = [](uint16_t h) -> float {
            const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
            const uint32_t e = (h >> 10) & 0x1Fu;
            const uint32_t m = h & 0x3FFu;
            uint32_t u = 0;
            if (e == 0u) u = s;
            else         u = s | ((e - 15u + 127u) << 23) | (m << 13);
            float f = 0.0f; std::memcpy(&f, &u, 4); return f;
        };

        MetalPipeline pl_lin_bf, pl_lin_h16, pl_lin_h64;
        MetalPipeline pl_sw_bf, pl_sw_h16, pl_sw_h64;
        MetalPipeline pl_pcn_bf, pl_pcn_h16, pl_pcn_h64;
        MetalPipeline pl_u16_l, pl_u16_sg4;
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4", &pl_lin_bf).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_h16", &pl_lin_h16).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_h64", &pl_lin_h64).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4", &pl_sw_bf).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_h16", &pl_sw_h16).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_h64", &pl_sw_h64).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4", &pl_pcn_bf).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_h16", &pl_pcn_h16).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_h64_bn32", &pl_pcn_h64).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax", &pl_u16_l).ok());
        CHECK(dev->get_pipeline("dspark_unembed_fp8_nax_direct_m16_sg4", &pl_u16_sg4).ok());

        MetalBuffer bx_bf, bx_h, bw_gu, bsc_gu, bo_bf, bo_h, bbk, bdk, bres, bo_r1, bo_r2, bss1, bss2;
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bx_bf).ok());
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bx_h).ok());
        CHECK(dev->alloc_shared(2ULL * I * (H / 2u), 128ULL, &bw_gu).ok());
        CHECK(dev->alloc_shared(2ULL * I * (H / 16u), 128ULL, &bsc_gu).ok());
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bo_bf).ok());
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bo_h).ok());
        CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &bbk).ok());
        CHECK(dev->alloc_shared(64ULL * 4ULL * G * 2ULL, 128ULL, &bdk).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bres).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bo_r1).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bo_r2).ok());
        CHECK(dev->alloc_shared(64ULL * 256ULL * 4ULL, 128ULL, &bss1).ok());
        CHECK(dev->alloc_shared(64ULL * 256ULL * 4ULL, 128ULL, &bss2).ok());

        for (size_t i = 0; i < 64u * I; ++i) {
            const float v = 0.05f * float(int((i * 7u + 3u) % 19u) - 9);
            const uint16_t b = f32_to_bf16_u16(v);
            static_cast<uint16_t*>(bx_bf.host_ptr)[i] = b;
            static_cast<uint16_t*>(bx_h.host_ptr)[i]  = f32_to_f16_u16(bf16_u16_to_f32(b));
        }
        fill_nvfp4(static_cast<uint8_t*>(bw_gu.host_ptr), static_cast<uint8_t*>(bsc_gu.host_ptr), 2u * I, H, 606u);
        for (size_t i = 0; i < 4u * H; ++i) static_cast<uint16_t*>(bbk.host_ptr)[i] = f32_to_bf16_u16(0.5f + 0.02f * float(int(i % 11u) - 5));
        for (size_t i = 0; i < 64u * 4u * G; ++i) static_cast<uint16_t*>(bdk.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 5u) % 13u) - 6));
        for (size_t i = 0; i < 64u * H; ++i) static_cast<uint16_t*>(bres.host_ptr)[i] = f32_to_bf16_u16(0.10f * float(int((i * 11u) % 17u) - 8));

        for (uint32_t M : {8u, 64u}) {
            // 1. QKV Linear (N=6144, K=2304)
            NvP npq{M, N_QKV, H, Q, Q + KV, 0u, 0u, 0u, 0.017f, 0.019f, 0.021f, 0.0f};
            BufferView bql[4] = {bx_bf.view(), bw_gu.view(), bsc_gu.view(), bo_bf.view()};
            BufferView bqh[4] = {bx_h.view(),  bw_gu.view(), bsc_gu.view(), bo_h.view()};
            const MetalPipeline& pl_qh = (M <= 16u) ? pl_lin_h16 : pl_lin_h64;
            const uint32_t gy_qh = (M <= 16u) ? 1u : ceil_u(M, 64u);
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_lin_bf, ceil_u(N_QKV, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, bql, 4u, &npq, sizeof(npq));
            stream->dispatch_threadgroups(pl_qh,     ceil_u(N_QKV, 32u), gy_qh,          1u, 128u, 1u, 1u, bqh, 4u, &npq, sizeof(npq));
            CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
            const double rq = rel_l2_bf16(static_cast<const uint16_t*>(bo_bf.host_ptr),
                                          static_cast<const uint16_t*>(bo_h.host_ptr), size_t(M) * N_QKV);
            CHECK(rq < 3e-3);

            // 2. SwiGLU (I=6912, K=2304)
            NvP nps{M, I, H, 0u, 0u, 0u, 0u, 0u, 0.015f, 0.018f, 0.0f, 0.0f};
            const MetalPipeline& pl_sh = (M <= 16u) ? pl_sw_h16 : pl_sw_h64;
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_sw_bf, ceil_u(I, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, bql, 4u, &nps, sizeof(nps));
            stream->dispatch_threadgroups(pl_sh,    ceil_u(I, 32u), gy_qh,          1u, 128u, 1u, 1u, bqh, 4u, &nps, sizeof(nps));
            CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
            double sw_num = 0.0, sw_den = 0.0;
            for (size_t i = 0; i < size_t(M) * I; ++i) {
                const float fa = bf16_u16_to_f32(static_cast<const uint16_t*>(bo_bf.host_ptr)[i]);
                const float fb = f16_u16_to_f32(static_cast<const uint16_t*>(bo_h.host_ptr)[i]);
                sw_num += double(fa - fb) * double(fa - fb);
                sw_den += double(fa) * double(fa);
            }
            const double rsw = std::sqrt(sw_num / std::max(sw_den, 1e-12));
            CHECK(rsw < 3e-3);

            // 3. Down PCN (H=2304, K=6912 -> reuse bw_gu bytes which are >= H * I / 2!)
            uint32_t sc2_bits = 0; const float sc2 = 0.016f; std::memcpy(&sc2_bits, &sc2, 4);
            const uint32_t seq = (M == 8u) ? 8u : 4u;
            PcnP pp{M, H, I, 1u, H, 6u, G, 2u, seq, 0u, kEps, sc2_bits};
            BufferView bpl[8] = {bx_bf.view(), bw_gu.view(), bsc_gu.view(), bbk.view(), bdk.view(), bres.view(), bo_r1.view(), bss1.view()};
            BufferView bph[8] = {bx_h.view(),  bw_gu.view(), bsc_gu.view(), bbk.view(), bdk.view(), bres.view(), bo_r2.view(), bss2.view()};
            const MetalPipeline& pl_ph = (M <= 16u) ? pl_pcn_h16 : pl_pcn_h64;
            const uint32_t gx_ph = (M <= 16u) ? ceil_u(H, 16u) : ceil_u(H, 32u);
            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_pcn_bf, ceil_u(H, 16u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, bpl, 8u, &pp, sizeof(pp));
            stream->dispatch_threadgroups(pl_ph,     gx_ph,          gy_qh,          1u, 128u, 1u, 1u, bph, 8u, &pp, sizeof(pp));
            CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
            const double rp = rel_l2_bf16(static_cast<const uint16_t*>(bo_r1.host_ptr),
                                          static_cast<const uint16_t*>(bo_r2.host_ptr), size_t(M) * H);
            CHECK(rp < 3e-3);

            auto bench_5l = [&](int kind, bool use_h) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t l = 0; l < 5u; ++l) {
                    if (kind == 0) {
                        if (!use_h) stream->dispatch_threadgroups(pl_lin_bf, ceil_u(N_QKV, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, bql, 4u, &npq, sizeof(npq));
                        else        stream->dispatch_threadgroups(pl_qh,     ceil_u(N_QKV, 32u), gy_qh,          1u, 128u, 1u, 1u, bqh, 4u, &npq, sizeof(npq));
                    } else if (kind == 1) {
                        if (!use_h) stream->dispatch_threadgroups(pl_sw_bf, ceil_u(I, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, bql, 4u, &nps, sizeof(nps));
                        else        stream->dispatch_threadgroups(pl_sh,    ceil_u(I, 32u), gy_qh,          1u, 128u, 1u, 1u, bqh, 4u, &nps, sizeof(nps));
                    } else {
                        if (!use_h) stream->dispatch_threadgroups(pl_pcn_bf, ceil_u(H, 16u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, bpl, 8u, &pp, sizeof(pp));
                        else        stream->dispatch_threadgroups(pl_ph,     gx_ph,          gy_qh,          1u, 128u, 1u, 1u, bph, 8u, &pp, sizeof(pp));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            const char* kname[3] = {"QKV", "SwiGLU", "DownPCN"};
            const double rels[3] = {rq, rsw, rp};
            for (int k = 0; k < 3; ++k) {
                double tb = 0.0, th = 0.0;
                for (int c = 0; c < 6; ++c) {
                    double a1 = bench_5l(k, false), b1 = bench_5l(k, true), b2 = bench_5l(k, true), a2 = bench_5l(k, false);
                    if (c > 0) { tb += 0.5 * (a1 + a2); th += 0.5 * (b1 + b2); }
                }
                tb /= 5.0; th /= 5.0;
                std::printf("  [V070.3h HalfNVFP4 5L] %-7s M=%2u | bf16=%.1fus -> half=%.1fus (%.2fx) | rel=%.2e\n",
                            kname[k], M, tb, th, tb / th, rels[k]);
            }
        }

        // 4. `dspark_unembed_fp8_nax_direct_m16_sg4` vs legacy `dspark_unembed_fp8_nax` at B=1 M=7
        MetalBuffer bxs, bw_fp8, bw_sc, blog1, blog2;
        CHECK(dev->alloc_shared(16ULL * 4ULL, 128ULL, &bxs).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * H, 128ULL, &bw_fp8).ok());
        CHECK(dev->alloc_shared(uint64_t(V) * 4ULL, 128ULL, &bw_sc).ok());
        CHECK(dev->alloc_shared(16ULL * V * 2ULL, 128ULL, &blog1).ok());
        CHECK(dev->alloc_shared(16ULL * V * 2ULL, 128ULL, &blog2).ok());
        for (uint32_t i = 0; i < 16u; ++i) static_cast<float*>(bxs.host_ptr)[i] = 1.0f;
        uint32_t s = 707u;
        for (size_t i = 0; i < size_t(V) * H; ++i) {
            s = s * 1664525u + 1013904223u;
            static_cast<uint8_t*>(bw_fp8.host_ptr)[i] = uint8_t(((s >> 31) << 7) | ((3u + ((s >> 24) % 9u)) << 3) | ((s >> 16) & 7u));
        }
        for (uint32_t i = 0; i < V; ++i) static_cast<float*>(bw_sc.host_ptr)[i] = 0.01f + 0.002f * float(i % 11u);
        UnemP up{7u, V, H, 0u, 1u, 0u, 1.0f, 0u};
        BufferView bu1[4] = {bx_bf.view(), bw_fp8.view(), bw_sc.view(), blog1.view()};
        BufferView bu2[5] = {bx_h.view(),  bxs.view(), bw_fp8.view(), bw_sc.view(), blog2.view()};
        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_u16_l,   ceil_u(V, 32u), 1u, 1u, 128u, 1u, 1u, bu1, 4u, &up, sizeof(up));
        stream->dispatch_threadgroups(pl_u16_sg4, ceil_u(V, 64u), 1u, 1u, 128u, 1u, 1u, bu2, 5u, &up, sizeof(up));
        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
        const double ru_sg4 = rel_l2_bf16(static_cast<const uint16_t*>(blog1.host_ptr),
                                          static_cast<const uint16_t*>(blog2.host_ptr), 7u * V);
        CHECK(ru_sg4 < 3e-3);
        auto bench_u = [&](bool sg4) -> double {
            CHECK(stream->begin_frame().ok());
            for (uint32_t rep = 0; rep < 4u; ++rep) {
                if (!sg4) stream->dispatch_threadgroups(pl_u16_l,   ceil_u(V, 32u), 1u, 1u, 128u, 1u, 1u, bu1, 4u, &up, sizeof(up));
                else      stream->dispatch_threadgroups(pl_u16_sg4, ceil_u(V, 64u), 1u, 1u, 128u, 1u, 1u, bu2, 5u, &up, sizeof(up));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
            return stream->last_gpu_duration_us() / 4.0;
        };
        double t_ul = 0.0, t_sg4 = 0.0;
        for (int c = 0; c < 6; ++c) {
            double a1 = bench_u(false), b1 = bench_u(true), b2 = bench_u(true), a2 = bench_u(false);
            if (c > 0) { t_ul += 0.5 * (a1 + a2); t_sg4 += 0.5 * (b1 + b2); }
        }
        t_ul /= 5.0; t_sg4 /= 5.0;
        std::printf("  [V070.3h Head32K M=7] leg=%.1fus -> sg4=%.1fus (%.2fx) | rel=%.2e\n",
                    t_ul, t_sg4, t_ul / t_sg4, ru_sg4);
    }

    // ------------------------------------------------------------------------
    // [V070.3i] REAL UN-CACHED 5-LAYER DRAM STREAMING ABBA (`200 MB` distinct layer weights!):
    //           M=8 SIMT vs NAX (`B=1`) AND M=64 M-Split vs NAX (`B=16`)!
    // ------------------------------------------------------------------------
    {
        MetalPipeline pl_lin_nax, pl_lin_s8, pl_lin_ms64;
        MetalPipeline pl_sw_nax, pl_sw_s8, pl_sw_ms64;
        MetalPipeline pl_pcn_nax, pl_pcn_s8, pl_pcn_ms64;
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4", &pl_lin_nax).ok());
        CHECK(dev->get_pipeline("dflash_linear_simt_nvfp4_m8", &pl_lin_s8).ok());
        CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_msplit64", &pl_lin_ms64).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4", &pl_sw_nax).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_simt_nvfp4_m8", &pl_sw_s8).ok());
        CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_msplit64", &pl_sw_ms64).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4", &pl_pcn_nax).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_simt_nvfp4_m8", &pl_pcn_s8).ok());
        CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_msplit64", &pl_pcn_ms64).ok());

        // Allocate 5 DISTINCT layers of SwiGLU weights (89.6 MB > 48 MB SLC!) and Down/QKV slices inside them!
        MetalBuffer bx, bw5, bsc5, bo1, bo2, bbk, bdk, bres, bss1, bss2;
        const uint64_t l_w_bytes  = 2ULL * I * (H / 2u);  // 15.9 MB/layer x 5 = 79.6 MB
        const uint64_t l_sc_bytes = 2ULL * I * (H / 16u); // 1.99 MB/layer x 5 = 9.95 MB
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bx).ok());
        CHECK(dev->alloc_shared(5ULL * l_w_bytes, 128ULL, &bw5).ok());
        CHECK(dev->alloc_shared(5ULL * l_sc_bytes, 128ULL, &bsc5).ok());
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bo1).ok());
        CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bo2).ok());
        CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &bbk).ok());
        CHECK(dev->alloc_shared(64ULL * 4ULL * G * 2ULL, 128ULL, &bdk).ok());
        CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bres).ok());
        CHECK(dev->alloc_shared(64ULL * 256ULL * 4ULL, 128ULL, &bss1).ok());
        CHECK(dev->alloc_shared(64ULL * 256ULL * 4ULL, 128ULL, &bss2).ok());
        for (size_t i = 0; i < 64u * I; ++i)
            static_cast<uint16_t*>(bx.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 7u + 3u) % 19u) - 9));
        for (uint32_t l = 0; l < 5u; ++l) {
            fill_nvfp4(static_cast<uint8_t*>(bw5.host_ptr) + l * l_w_bytes,
                       static_cast<uint8_t*>(bsc5.host_ptr) + l * l_sc_bytes, 2u * I, H, 800u + l);
        }
        for (size_t i = 0; i < 4u * H; ++i) static_cast<uint16_t*>(bbk.host_ptr)[i] = f32_to_bf16_u16(0.5f + 0.02f * float(int(i % 11u) - 5));
        for (size_t i = 0; i < 64u * 4u * G; ++i) static_cast<uint16_t*>(bdk.host_ptr)[i] = f32_to_bf16_u16(0.05f * float(int((i * 5u) % 13u) - 6));
        for (size_t i = 0; i < 64u * H; ++i) static_cast<uint16_t*>(bres.host_ptr)[i] = f32_to_bf16_u16(0.10f * float(int((i * 11u) % 17u) - 8));

        // 1. Verify M=8 SIMT correctness (QKV, SwiGLU, DownPCN)
        NvP npq8{8u, N_QKV, H, Q, Q + KV, 0u, 0u, 0u, 0.017f, 0.019f, 0.021f, 0.0f};
        NvP nps8{8u, I, H, 0u, 0u, 0u, 0u, 0u, 0.015f, 0.018f, 0.0f, 0.0f};
        uint32_t sc2_bits = 0; const float sc2 = 0.016f; std::memcpy(&sc2_bits, &sc2, 4);
        PcnP pp8{8u, H, I, 1u, H, 6u, G, 2u, 8u, 0u, kEps, sc2_bits};
        BufferView b1[4] = {bx.view(), bw5.view(0, l_w_bytes), bsc5.view(0, l_sc_bytes), bo1.view()};
        BufferView b2[4] = {bx.view(), bw5.view(0, l_w_bytes), bsc5.view(0, l_sc_bytes), bo2.view()};
        BufferView bp1[8] = {bx.view(), bw5.view(0, l_w_bytes), bsc5.view(0, l_sc_bytes), bbk.view(), bdk.view(), bres.view(), bo1.view(), bss1.view()};
        BufferView bp2[8] = {bx.view(), bw5.view(0, l_w_bytes), bsc5.view(0, l_sc_bytes), bbk.view(), bdk.view(), bres.view(), bo2.view(), bss2.view()};

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_lin_nax, ceil_u(N_QKV, 32u), 1u, 1u, 128u, 1u, 1u, b1, 4u, &npq8, sizeof(npq8));
        stream->dispatch_threadgroups(pl_lin_s8,  ceil_u(N_QKV, 16u), 1u, 1u, 128u, 1u, 1u, b2, 4u, &npq8, sizeof(npq8));
        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
        const double r_q8 = rel_l2_bf16(static_cast<const uint16_t*>(bo1.host_ptr), static_cast<const uint16_t*>(bo2.host_ptr), 8u * N_QKV);
        CHECK(r_q8 < 2e-3);

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_sw_nax, ceil_u(I, 32u), 1u, 1u, 128u, 1u, 1u, b1, 4u, &nps8, sizeof(nps8));
        stream->dispatch_threadgroups(pl_sw_s8,  ceil_u(I, 16u), 1u, 1u, 128u, 1u, 1u, b2, 4u, &nps8, sizeof(nps8));
        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
        const double r_s8 = rel_l2_bf16(static_cast<const uint16_t*>(bo1.host_ptr), static_cast<const uint16_t*>(bo2.host_ptr), 8u * I);
        CHECK(r_s8 < 2e-3);

        CHECK(stream->begin_frame().ok());
        stream->dispatch_threadgroups(pl_pcn_nax, ceil_u(H, 16u), 1u, 1u, 128u, 1u, 1u, bp1, 8u, &pp8, sizeof(pp8));
        stream->dispatch_threadgroups(pl_pcn_s8,  ceil_u(H, 16u), 1u, 1u, 256u, 1u, 1u, bp2, 8u, &pp8, sizeof(pp8));
        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
        const double r_p8 = rel_l2_bf16(static_cast<const uint16_t*>(bo1.host_ptr), static_cast<const uint16_t*>(bo2.host_ptr), 8u * H);
        CHECK(r_p8 < 2e-3);

        // 2. Un-cached 5-layer DRAM ABBA for M=8 (NAX vs SIMT) AND M=64 (NAX vs M-Split)!
        for (uint32_t M : {8u, 64u}) {
            NvP npq{M, N_QKV, H, Q, Q + KV, 0u, 0u, 0u, 0.017f, 0.019f, 0.021f, 0.0f};
            NvP nps{M, I, H, 0u, 0u, 0u, 0u, 0u, 0.015f, 0.018f, 0.0f, 0.0f};
            PcnP pp{M, H, I, 1u, H, 6u, G, 2u, (M == 8u) ? 8u : 4u, 0u, kEps, sc2_bits};
            auto bench_unc = [&](int kind, bool opt) -> double {
                CHECK(stream->begin_frame().ok());
                for (uint32_t l = 0; l < 5u; ++l) {
                    BufferView bl[4] = {bx.view(), bw5.view(l * l_w_bytes, l_w_bytes), bsc5.view(l * l_sc_bytes, l_sc_bytes), bo1.view()};
                    BufferView bp[8] = {bx.view(), bw5.view(l * l_w_bytes, l_w_bytes), bsc5.view(l * l_sc_bytes, l_sc_bytes),
                                        bbk.view(), bdk.view(), bres.view(), bo1.view(), bss1.view()};
                    if (kind == 0) {
                        if (!opt)          stream->dispatch_threadgroups(pl_lin_nax,  ceil_u(N_QKV, 32u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, bl, 4u, &npq, sizeof(npq));
                        else if (M == 8u)  stream->dispatch_threadgroups(pl_lin_s8,   ceil_u(N_QKV, 16u), 1u,             1u, 128u, 1u, 1u, bl, 4u, &npq, sizeof(npq));
                        else               stream->dispatch_threadgroups(pl_lin_ms64, ceil_u(N_QKV, 32u), 1u,             1u, 128u, 1u, 1u, bl, 4u, &npq, sizeof(npq));
                    } else if (kind == 1) {
                        if (!opt)          stream->dispatch_threadgroups(pl_sw_nax,   ceil_u(I, 32u),     ceil_u(M, 16u), 1u, 128u, 1u, 1u, bl, 4u, &nps, sizeof(nps));
                        else if (M == 8u)  stream->dispatch_threadgroups(pl_sw_s8,    ceil_u(I, 16u),     1u,             1u, 128u, 1u, 1u, bl, 4u, &nps, sizeof(nps));
                        else               stream->dispatch_threadgroups(pl_sw_ms64,  ceil_u(I, 32u),     1u,             1u, 128u, 1u, 1u, bl, 4u, &nps, sizeof(nps));
                    } else {
                        if (!opt)          stream->dispatch_threadgroups(pl_pcn_nax,  ceil_u(H, 16u),     ceil_u(M, 16u), 1u, 128u, 1u, 1u, bp, 8u, &pp, sizeof(pp));
                        else if (M == 8u)  stream->dispatch_threadgroups(pl_pcn_s8,   ceil_u(H, 16u),     1u,             1u, 256u, 1u, 1u, bp, 8u, &pp, sizeof(pp));
                        else               stream->dispatch_threadgroups(pl_pcn_ms64, ceil_u(H, 16u),     1u,             1u, 128u, 1u, 1u, bp, 8u, &pp, sizeof(pp));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };
            const char* kname[3] = {"QKV", "SwiGLU", "DownPCN"};
            for (int k = 0; k < 3; ++k) {
                double ta = 0.0, tb = 0.0;
                for (int c = 0; c < 6; ++c) {
                    double a1 = bench_unc(k, false), b1 = bench_unc(k, true), b2 = bench_unc(k, true), a2 = bench_unc(k, false);
                    if (c > 0) { ta += 0.5 * (a1 + a2); tb += 0.5 * (b1 + b2); }
                }
                ta /= 5.0; tb /= 5.0;
                std::printf("  [V070.3i Uncached5L] %-7s M=%2u | nax=%.1fus -> %s=%.1fus (%.2fx)\n",
                            kname[k], M, ta, (M == 8u) ? "simt" : "ms64", tb, ta / tb);
            }
        }
    }
    return 0;
}

// ============================================================================
// Test [V070.2]: 0-Bit-Exact Read-Once R=2..8 Looped & Router Kernels + ABBA
// ============================================================================
int test_v070_r8_exact_loop_and_route(const std::string& metallib_path) {
    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 16, &stream).ok());

    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    };
    auto pack_p12 = [&](const uint16_t* bf_w, uint32_t nrows, uint32_t cols,
                        uint8_t* out_codes, uint32_t* out_aux) {
        const uint32_t k8 = cols / 8u;
        std::vector<uint32_t> side;
        uint32_t cur_off = 0u;
        for (uint32_t r = 0u; r < nrows; ++r) {
            const uint16_t* row = bf_w + size_t(r) * cols;
            uint32_t min_exp = 255u;
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint32_t e = (row[c] >> 7) & 0xFFu;
                if (e > 0u && e < min_exp) min_exp = e;
            }
            const uint32_t base_exp = (min_exp == 255u) ? 120u : (min_exp > 1u ? min_exp - 1u : 0u);
            out_aux[r] = (base_exp & 0xFFu) | (cur_off << 8);
            uint8_t* rbase = out_codes + size_t(r) * (12u * k8);
            auto* a_ptr = reinterpret_cast<uint32_t*>(rbase);
            auto* b_ptr = reinterpret_cast<uint32_t*>(rbase + 8u * k8);
            for (uint32_t c8 = 0u; c8 < k8; ++c8) {
                uint16_t q[8]{};
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint16_t w = row[c8 * 8u + j];
                    const uint32_t exp = (w >> 7) & 0xFFu;
                    const uint32_t sgn = (w >> 15) & 1u;
                    const uint32_t man = w & 0x7Fu;
                    if (exp >= base_exp && (exp - base_exp) < 16u) {
                        q[j] = static_cast<uint16_t>((sgn << 11) | ((exp - base_exp) << 7) | man);
                    } else {
                        q[j] = 0u;
                        side.push_back(((c8 * 8u + j) << 16) | uint32_t(w));
                        ++cur_off;
                    }
                }
                const uint32_t p0 = uint32_t(q[0] & 0x7FFu) | ((uint32_t(q[0]) & 0x800u) << 4)
                                  | ((uint32_t(q[1] & 0x7FFu) | ((uint32_t(q[1]) & 0x800u) << 4)) << 16);
                const uint32_t p1 = uint32_t(q[2] & 0x7FFu) | ((uint32_t(q[2]) & 0x800u) << 4)
                                  | ((uint32_t(q[3] & 0x7FFu) | ((uint32_t(q[3]) & 0x800u) << 4)) << 16);
                const uint32_t p2 = uint32_t(q[4] & 0x7FFu) | ((uint32_t(q[4]) & 0x800u) << 4)
                                  | ((uint32_t(q[5] & 0x7FFu) | ((uint32_t(q[5]) & 0x800u) << 4)) << 16);
                const uint32_t ax = p0 | ((uint32_t(q[6] & 0xFu) << 11) | (uint32_t(q[7] & 0xFu) << 27));
                const uint32_t ay = p1 | (((uint32_t(q[6] >> 4) & 0xFu) << 11) | (((uint32_t(q[7] >> 4) & 0xFu) << 27)));
                const uint32_t bv = p2 | (((uint32_t(q[6] >> 8) & 0x7u) << 11) | (((uint32_t(q[6] >> 11) & 1u) << 14)))
                                       | (((uint32_t(q[7] >> 8) & 0x7u) << 27) | (((uint32_t(q[7] >> 11) & 1u) << 30)));
                a_ptr[c8 * 2u + 0u] = ax;
                a_ptr[c8 * 2u + 1u] = ay;
                b_ptr[c8]           = bv;
            }
        }
        out_aux[nrows] = cur_off << 8;
        if (!side.empty()) std::memcpy(out_aux + nrows + 1u, side.data(), side.size() * sizeof(uint32_t));
    };

    MetalPipeline pl_ref_lpd, pl_ref_lgf, pl_ref_sconv, pl_ref_mnr, pl_ref_nry;
    MetalPipeline pl_r8_prep, pl_r8_down, pl_r8_gf, pl_r8_norm, pl_r8_smn, pl_r8_rt, pl_r8_tu;
    MetalPipeline pl_r8_rt_tk, pl_r8_smn_rt_m4, pl_r8_nr_m4_y, pl_r8_pd_m3, pl_r8_gfn;
    CHECK(dev->get_pipeline("ink_loop_prep_down_fused", &pl_ref_lpd).ok());
    CHECK(dev->get_pipeline("ink_loop_gf_par", &pl_ref_lgf).ok());
    CHECK(dev->get_pipeline("ink_sconv_static_bf16", &pl_ref_sconv).ok());
    CHECK(dev->get_pipeline("ink_mlp_norm_route_m1", &pl_ref_mnr).ok());
    CHECK(dev->get_pipeline("ink_norm_route_from_y_m1", &pl_ref_nry).ok());
    CHECK(dev->get_pipeline("dspark_r8_loop_prep_pair", &pl_r8_prep).ok());
    CHECK(dev->get_pipeline("dspark_r8_ctrl_down_exact", &pl_r8_down).ok());
    CHECK(dev->get_pipeline("dspark_r8_loop_gf_exact", &pl_r8_gf).ok());
    CHECK(dev->get_pipeline("dspark_r8_loop_norm_256", &pl_r8_norm).ok());
    CHECK(dev->get_pipeline("dspark_r8_sconv_mlp_norm_exact", &pl_r8_smn).ok());
    CHECK(dev->get_pipeline("dspark_r8_route_exact", &pl_r8_rt).ok());
    CHECK(dev->get_pipeline("dspark_r8_topk_union_exact", &pl_r8_tu).ok());
    CHECK(dev->get_pipeline("dspark_r8_route_topk_exact", &pl_r8_rt_tk).ok());
    CHECK(dev->get_pipeline("dspark_r8_sconv_mlp_norm_route_m4", &pl_r8_smn_rt_m4).ok());
    CHECK(dev->get_pipeline("dspark_r8_norm_route_m4_from_y", &pl_r8_nr_m4_y).ok());
    CHECK(dev->get_pipeline("dspark_r8_prep_down_m3", &pl_r8_pd_m3).ok());
    CHECK(dev->get_pipeline("dspark_r8_loop_gf_norm_exact", &pl_r8_gfn).ok());

    struct alignas(4) RefAttnResP {
        uint32_t T, D, N_blocks, Q, S, Sd, G, flags;
        uint32_t q_down, q_gain, q_forget, row_offset, n_rows_chunk, stream_idx;
        float eps, src_eps;
    };
    struct alignas(4) RefShortConvP {
        uint32_t T, C, Hk, K, Rr, pos0, flags;
        float cscale;
        uint32_t num_blocks, row_offset, pad[2], tree_parent[4];
    };
    struct alignas(4) RefRouterNormP {
        uint32_t T, D, E, K_top, N_blocks, Rr, pos0, n_wo_tgs, flags;
        uint32_t wo_quant, ctrl_down_quant, ctrl_gain_quant, ctrl_forget_quant;
        uint32_t grid_y_w13, grid_y_w2, row_offset;
        float route_scale, cscale, eps, src_eps, wo_outer_denom;
        uint32_t pad[3], tree_parent[4];
    };
    struct alignas(4) DsbR8PrepP {
        uint32_t R, D, N_blocks, Q, S, Sd, pos0, Rr, flags;
        float cscale, eps, src_eps;
    };
    struct alignas(4) DsbR8LoopP {
        uint32_t B, D, S, Sd, G, q_down, q_gain, q_forget;
        float eps, src_eps;
        uint32_t pad[2];
    };
    struct alignas(4) DsbR8RouteP {
        uint32_t R, D, E, K_top, grid_y_w13, grid_y_w2, flags;
        float route_scale;
    };

    constexpr uint32_t D = 2304u, G = 64u, E = 128u, K_top = 8u, Rr = 19u, N_blk = 2u;
    constexpr float kEps = 1e-6f, kSrc = 1e-6f, kCscale = 0.4472135955f, kRscale = 8.0f;

    // Allocate inputs + 3 quant banks (BF16, P12, FP8) + multi-visit un-cached weights (24 visits)
    MetalBuffer b_blk, b_part, b_wo, b_scw, b_ring_a, b_ring_b, b_q, b_msg, b_nw[3], b_rw, b_rb;
    MetalBuffer b_d_bf[3], b_g_bf[3], b_f_bf[3];
    MetalBuffer b_d_p12[3], b_d_p12a[3], b_g_p12[3], b_g_p12a[3], b_f_p12[3], b_f_p12a[3];
    MetalBuffer b_d_fp8[3], b_d_fp8s[3], b_g_fp8[3], b_g_fp8s[3], b_f_fp8[3], b_f_fp8s[3];
    MetalBuffer b_dest_a, b_dest_b, b_pair_b, b_h_a, b_h_b, b_y_a, b_y_b, b_ss_a, b_ss_b;
    MetalBuffer b_x_a[3], b_x_b[3], b_tap_a, b_tap_b, b_ac_a, b_ac_b;
    MetalBuffer b_ids_a, b_ids_b, b_wts_a, b_wts_b, b_ut_a, b_ut_b, b_ig_a, b_ig_b;
    MetalBuffer b_log_a, b_log_b, b_ctr, b_dum;

    CHECK(dev->alloc_shared(4ULL * 8ULL * D * 2ULL, 128, &b_blk).ok());
    CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_part).ok());
    CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_wo).ok());
    CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128, &b_scw).ok());
    CHECK(dev->alloc_shared(Rr * D * 2ULL, 128, &b_ring_a).ok());
    CHECK(dev->alloc_shared(Rr * D * 2ULL, 128, &b_ring_b).ok());
    CHECK(dev->alloc_shared(3ULL * D * 4ULL, 128, &b_q).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * D * 4ULL, 128, &b_msg).ok());
    for (int s = 0; s < 3; ++s) CHECK(dev->alloc_shared(D * 2ULL, 128, &b_nw[s]).ok());
    CHECK(dev->alloc_shared(uint64_t(E) * D * 2ULL, 128, &b_rw).ok());
    CHECK(dev->alloc_shared(uint64_t(E) * 4ULL, 128, &b_rb).ok());
    for (int s = 0; s < 3; ++s) {
        CHECK(dev->alloc_shared(uint64_t(G) * (2u * D) * 2ULL, 128, &b_d_bf[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128, &b_g_bf[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128, &b_f_bf[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(G) * (2u * D / 8u) * 12ULL, 128, &b_d_p12[s]).ok());
        CHECK(dev->alloc_shared((uint64_t(G) + 1u + uint64_t(G) * 2u * D) * 4ULL, 128, &b_d_p12a[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * (G / 8u) * 12ULL, 128, &b_g_p12[s]).ok());
        CHECK(dev->alloc_shared((uint64_t(D) + 1u + uint64_t(D) * G) * 4ULL, 128, &b_g_p12a[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * (G / 8u) * 12ULL, 128, &b_f_p12[s]).ok());
        CHECK(dev->alloc_shared((uint64_t(D) + 1u + uint64_t(D) * G) * 4ULL, 128, &b_f_p12a[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(G) * (2u * D), 128, &b_d_fp8[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(G) * 4ULL, 128, &b_d_fp8s[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * G, 128, &b_g_fp8[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * 4ULL, 128, &b_g_fp8s[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * G, 128, &b_f_fp8[s]).ok());
        CHECK(dev->alloc_shared(uint64_t(D) * 4ULL, 128, &b_f_fp8s[s]).ok());
    }
    CHECK(dev->alloc_shared(3ULL * 8ULL * D * 4ULL, 128, &b_dest_a).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * D * 4ULL, 128, &b_dest_b).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * 2ULL * D * 2ULL, 128, &b_pair_b).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * G * 2ULL, 128, &b_h_a).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * G * 2ULL, 128, &b_h_b).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * D * 4ULL, 128, &b_y_a).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * D * 4ULL, 128, &b_y_b).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * 72ULL * 4ULL, 128, &b_ss_a).ok());
    CHECK(dev->alloc_shared(3ULL * 8ULL * 72ULL * 4ULL, 128, &b_ss_b).ok());
    for (int s = 0; s < 3; ++s) {
        CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_x_a[s]).ok());
        CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_x_b[s]).ok());
    }
    CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_tap_a).ok());
    CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_tap_b).ok());
    CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_ac_a).ok());
    CHECK(dev->alloc_shared(8ULL * D * 2ULL, 128, &b_ac_b).ok());
    CHECK(dev->alloc_shared(8ULL * K_top * 4ULL, 128, &b_ids_a).ok());
    CHECK(dev->alloc_shared(8ULL * K_top * 4ULL, 128, &b_ids_b).ok());
    CHECK(dev->alloc_shared(8ULL * K_top * 4ULL, 128, &b_wts_a).ok());
    CHECK(dev->alloc_shared(8ULL * K_top * 4ULL, 128, &b_wts_b).ok());
    CHECK(dev->alloc_shared(8192ULL, 128, &b_ut_a).ok());
    CHECK(dev->alloc_shared(8192ULL, 128, &b_ut_b).ok());
    CHECK(dev->alloc_shared(64ULL, 128, &b_ig_a).ok());
    CHECK(dev->alloc_shared(64ULL, 128, &b_ig_b).ok());
    CHECK(dev->alloc_shared(8ULL * E * 4ULL, 128, &b_log_a).ok());
    CHECK(dev->alloc_shared(8ULL * E * 4ULL, 128, &b_log_b).ok());
    CHECK(dev->alloc_shared(256ULL, 128, &b_ctr).ok());
    CHECK(dev->alloc_shared(4096ULL, 128, &b_dum).ok());

    std::mt19937 rng(702026u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < 4u * 8u * D; ++i) static_cast<uint16_t*>(b_blk.host_ptr)[i] = f32_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < 8u * D; ++i) {
        static_cast<uint16_t*>(b_part.host_ptr)[i] = f32_to_bf16_u16(dist(rng));
        static_cast<uint16_t*>(b_wo.host_ptr)[i]   = f32_to_bf16_u16(dist(rng));
    }
    for (size_t i = 0; i < 4u * D; ++i) static_cast<uint16_t*>(b_scw.host_ptr)[i] = f32_to_bf16_u16(0.25f * dist(rng));
    for (size_t i = 0; i < Rr * D; ++i) static_cast<uint16_t*>(b_ring_a.host_ptr)[i] = f32_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < 3u * D; ++i) static_cast<float*>(b_q.host_ptr)[i] = dist(rng);
    for (size_t i = 0; i < 3u * 8u * D; ++i) static_cast<float*>(b_msg.host_ptr)[i] = dist(rng);
    for (int s = 0; s < 3; ++s) {
        for (size_t i = 0; i < D; ++i) static_cast<uint16_t*>(b_nw[s].host_ptr)[i] = f32_to_bf16_u16(0.8f + 0.3f * dist(rng));
    }
    for (size_t i = 0; i < size_t(E) * D; ++i) static_cast<uint16_t*>(b_rw.host_ptr)[i] = f32_to_bf16_u16(0.2f * dist(rng));
    for (size_t i = 0; i < E; ++i) static_cast<float*>(b_rb.host_ptr)[i] = 0.05f * dist(rng);
    for (int s = 0; s < 3; ++s) {
        auto* dbf = static_cast<uint16_t*>(b_d_bf[s].host_ptr);
        auto* gbf = static_cast<uint16_t*>(b_g_bf[s].host_ptr);
        auto* fbf = static_cast<uint16_t*>(b_f_bf[s].host_ptr);
        for (size_t i = 0; i < size_t(G) * 2u * D; ++i) dbf[i] = f32_to_bf16_u16(0.08f * dist(rng));
        for (size_t i = 0; i < size_t(D) * G; ++i) {
            gbf[i] = f32_to_bf16_u16(0.12f * dist(rng));
            fbf[i] = f32_to_bf16_u16(0.12f * dist(rng));
        }
        pack_p12(dbf, G, 2u * D, static_cast<uint8_t*>(b_d_p12[s].host_ptr), static_cast<uint32_t*>(b_d_p12a[s].host_ptr));
        pack_p12(gbf, D, G, static_cast<uint8_t*>(b_g_p12[s].host_ptr), static_cast<uint32_t*>(b_g_p12a[s].host_ptr));
        pack_p12(fbf, D, G, static_cast<uint8_t*>(b_f_p12[s].host_ptr), static_cast<uint32_t*>(b_f_p12a[s].host_ptr));
        auto fill_fp8 = [&](uint8_t* dst, float* sc, uint32_t rows, uint32_t cols) {
            uint32_t st = 12345u + rows * 7u + uint32_t(s);
            for (size_t i = 0; i < size_t(rows) * cols; ++i) {
                st = st * 1664525u + 1013904223u;
                dst[i] = uint8_t(((st >> 31) << 7) | ((2u + ((st >> 24) % 9u)) << 3) | ((st >> 16) & 7u));
            }
            for (uint32_t r = 0; r < rows; ++r) sc[r] = 0.004f + 0.001f * float(r % 7u);
        };
        fill_fp8(static_cast<uint8_t*>(b_d_fp8[s].host_ptr), static_cast<float*>(b_d_fp8s[s].host_ptr), G, 2u * D);
        fill_fp8(static_cast<uint8_t*>(b_g_fp8[s].host_ptr), static_cast<float*>(b_g_fp8s[s].host_ptr), D, G);
        fill_fp8(static_cast<uint8_t*>(b_f_fp8[s].host_ptr), static_cast<float*>(b_f_fp8s[s].host_ptr), D, G);
    }

    uint64_t ev = 0;
    // [V070.2a] 0-Bit-Exact `inproj_loop` (S=3, Sd in {1,3}, q in {BF16, P12, FP8}, R in {2, 4, 8})
    for (uint32_t q_mode : {0u, 3u, 4u}) {
        const auto& wd = (q_mode == 0u) ? b_d_bf : ((q_mode == 3u) ? b_d_p12 : b_d_fp8);
        const auto& ws = (q_mode == 0u) ? b_d_bf : ((q_mode == 3u) ? b_d_p12a : b_d_fp8s);
        const auto& wg = (q_mode == 0u) ? b_g_bf : ((q_mode == 3u) ? b_g_p12 : b_g_fp8);
        const auto& wgs = (q_mode == 0u) ? b_g_bf : ((q_mode == 3u) ? b_g_p12a : b_g_fp8s);
        const auto& wf = (q_mode == 0u) ? b_f_bf : ((q_mode == 3u) ? b_f_p12 : b_f_fp8);
        const auto& wfs = (q_mode == 0u) ? b_f_bf : ((q_mode == 3u) ? b_f_p12a : b_f_fp8s);
        for (uint32_t Sd : {1u, 3u}) {
            for (uint32_t R : {2u, 4u, 8u}) {
                std::memset(b_ctr.host_ptr, 0, 256);
                std::memset(b_tap_a.host_ptr, 0, 8u * D * 2u);
                std::memset(b_tap_b.host_ptr, 0, 8u * D * 2u);
                // Ref: `ink_loop_prep_down_fused` + `ink_loop_gf_par`
                RefAttnResP ap{R, D, N_blk, Sd, 3u, Sd, G, 16u, q_mode, q_mode, q_mode, 0u, R, 0u, kEps, kSrc};
                BufferView ref_f[14] = {
                    b_blk.view(), b_part.view(), b_part.view(), b_q.view(), b_msg.view(),
                    wd[0].view(), ws[0].view(), wd[1].view(), ws[1].view(), wd[2].view(), ws[2].view(),
                    b_dest_a.view(), b_h_a.view(), b_tap_a.view(),
                };
                BufferView ref_g[24] = {
                    b_dest_a.view(), b_msg.view(), b_h_a.view(),
                    wg[0].view(), wgs[0].view(), wf[0].view(), wfs[0].view(),
                    wg[1].view(), wgs[1].view(), wf[1].view(), wfs[1].view(),
                    wg[2].view(), wgs[2].view(), wf[2].view(), wfs[2].view(),
                    b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                    b_x_a[0].view(), b_x_a[1].view(), b_x_a[2].view(),
                    b_y_a.view(), b_ss_a.view(), b_ctr.view(),
                };
                // Opt: `dspark_r8_loop_prep_pair` + `ctrl_down_exact` + `loop_gf_exact` + `loop_norm_256`
                DsbR8PrepP pp{R, D, N_blk, Sd, 3u, Sd, 17u, Rr, 8u, kCscale, kEps, kSrc};
                DsbR8LoopP lp{R, D, 3u, Sd, G, q_mode, q_mode, q_mode, kEps, kSrc, {0u, 0u}};
                BufferView ob_p[11] = {
                    b_blk.view(), b_part.view(), b_dum.view(), b_dum.view(), b_dum.view(), b_dum.view(),
                    b_q.view(), b_msg.view(), b_dest_b.view(), b_pair_b.view(), b_tap_b.view(),
                };
                BufferView ob_d[8] = {
                    b_pair_b.view(),
                    wd[0].view(), ws[0].view(), wd[1].view(), ws[1].view(), wd[2].view(), ws[2].view(),
                    b_h_b.view(),
                };
                BufferView ob_g[17] = {
                    b_dest_b.view(), b_msg.view(), b_h_b.view(),
                    wg[0].view(), wgs[0].view(), wf[0].view(), wfs[0].view(),
                    wg[1].view(), wgs[1].view(), wf[1].view(), wfs[1].view(),
                    wg[2].view(), wgs[2].view(), wf[2].view(), wfs[2].view(),
                    b_y_b.view(), b_ss_b.view(),
                };
                BufferView ob_n[8] = {
                    b_y_b.view(), b_ss_b.view(),
                    b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                    b_x_b[0].view(), b_x_b[1].view(), b_x_b[2].view(),
                };
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_ref_lpd, 16u, 3u, R, 256u, 1u, 1u, ref_f, 14u, &ap, sizeof(ap));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_lgf, 72u, 3u, 1u, 256u, 1u, 1u, ref_g, 24u, &ap, sizeof(ap));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);

                stream->dispatch_threadgroups(pl_r8_prep, R, 3u, 1u, 256u, 1u, 1u, ob_p, 11u, &pp, sizeof(pp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_down, 16u, 3u, 1u, 128u, 1u, 1u, ob_d, 8u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_gf, 72u, 3u, 1u, 256u, 1u, 1u, ob_g, 17u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_norm, R, 3u, 1u, 256u, 1u, 1u, ob_n, 8u, &lp, sizeof(lp));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                size_t diffs = 0;
                for (int s = 0; s < 3; ++s) {
                    const auto* pa = static_cast<const uint16_t*>(b_x_a[s].host_ptr);
                    const auto* pb = static_cast<const uint16_t*>(b_x_b[s].host_ptr);
                    for (size_t i = 0; i < size_t(R) * D; ++i) if (pa[i] != pb[i]) ++diffs;
                }
                const auto* ta = static_cast<const uint16_t*>(b_tap_a.host_ptr);
                const auto* tb = static_cast<const uint16_t*>(b_tap_b.host_ptr);
                for (size_t i = 0; i < size_t(R) * D; ++i) if (ta[i] != tb[i]) ++diffs;
                CHECK(diffs == 0);
            }
        }
    }
    std::printf("  [V070.2a inproj_loop exact] BF16/P12/FP8 x Sd={1,3} x R={2,4,8}: 0 bit diffs!\n");

    // [V070.2b] 0-Bit-Exact `wo_route_base` (is_first in {0,1}, R in {2,4,8})
    for (uint32_t is_first : {0u, 1u}) {
        for (uint32_t R : {2u, 4u, 8u}) {
            std::memcpy(b_ring_b.host_ptr, b_ring_a.host_ptr, Rr * D * 2ULL);
            std::memset(b_ctr.host_ptr, 0, 256);
            std::memset(b_ut_a.host_ptr, 0, 8192);
            std::memset(b_ut_b.host_ptr, 0, 8192);
            std::memset(b_ig_a.host_ptr, 0, 64);
            std::memset(b_ig_b.host_ptr, 0, 64);

            const uint32_t pos0 = 25u;
            RefShortConvP scp{R, D, 1u, 4u, Rr, pos0, 1u, kCscale, N_blk, 0u, {0u, 0u}, {0u, 0u, 0u, 0u}};
            RefRouterNormP rnp{R, D, E, K_top, N_blk, Rr, pos0, 0u, (is_first ? 2u : 0u) | 16u,
                               0u, 0u, 0u, 0u, 72u, 144u, 0u, kRscale, kCscale, kEps, kSrc, 1.0f,
                               {0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
            BufferView sc_b[7] = {b_wo.view(), b_scw.view(), b_ring_a.view(), b_ac_a.view(), b_dum.view(), b_dum.view(), b_dum.view()};
            BufferView rn_b[14] = {
                b_blk.view(), b_part.view(), b_ac_a.view(), b_q.view(), b_nw[0].view(),
                b_rw.view(), b_rb.view(), b_x_a[0].view(), b_ids_a.view(), b_wts_a.view(),
                b_ut_a.view(), b_ig_a.view(), b_log_a.view(), b_ctr.view(),
            };

            DsbR8PrepP pp{R, D, N_blk, 1u, 1u, 1u, pos0, Rr, (is_first ? 2u : 0u) | 32u, kCscale, kEps, kSrc};
            DsbR8RouteP rp{R, D, E, K_top, 72u, 144u, 0u, kRscale};
            BufferView sm_b[9] = {
                b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                b_q.view(), b_nw[0].view(), b_x_b[0].view(),
            };
            BufferView rt_b[3] = {b_x_b[0].view(), b_rw.view(), b_log_b.view()};
            BufferView tu_b[6] = {b_log_b.view(), b_rb.view(), b_ids_b.view(), b_wts_b.view(), b_ut_b.view(), b_ig_b.view()};

            CHECK(stream->begin_frame().ok());
            stream->dispatch_threadgroups(pl_ref_sconv, (R * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, sc_b, 7u, &scp, sizeof(scp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_ref_mnr, 32u, 1u, 1u, 256u, 1u, 1u, rn_b, 14u, &rnp, sizeof(rnp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);

            stream->dispatch_threadgroups(pl_r8_smn, R, 1u, 1u, 256u, 1u, 1u, sm_b, 9u, &pp, sizeof(pp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_r8_rt, 32u, 1u, 1u, 128u, 1u, 1u, rt_b, 3u, &rp, sizeof(rp));
            stream->stage_barrier(StageBarrier::DispatchToDispatch);
            stream->dispatch_threadgroups(pl_r8_tu, 1u, 1u, 1u, 256u, 1u, 1u, tu_b, 6u, &rp, sizeof(rp));
            CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

            CHECK(std::memcmp(b_ac_a.host_ptr, b_ac_b.host_ptr, size_t(R) * D * 2u) == 0);
            CHECK(std::memcmp(b_ring_a.host_ptr, b_ring_b.host_ptr, size_t(Rr) * D * 2u) == 0);
            CHECK(std::memcmp(b_x_a[0].host_ptr, b_x_b[0].host_ptr, size_t(R) * D * 2u) == 0);
            CHECK(std::memcmp(b_ids_a.host_ptr, b_ids_b.host_ptr, size_t(R) * K_top * 4u) == 0);
            CHECK(std::memcmp(b_wts_a.host_ptr, b_wts_b.host_ptr, size_t(R) * K_top * 4u) == 0);
            CHECK(std::memcmp(b_ig_a.host_ptr, b_ig_b.host_ptr, 28u) == 0);
            const uint32_t uc = static_cast<const uint32_t*>(b_ut_a.host_ptr)[0];
            CHECK(std::memcmp(b_ut_a.host_ptr, b_ut_b.host_ptr, 16u + size_t(uc) * 24u) == 0);
        }
    }
    std::printf("  [V070.2b wo_route_base exact] is_first={0,1} x R={2,4,8}: 0 bit diffs!\n");

    // [V070.2c] 0-Bit-Exact `wo_route_loop` (BF16/P12/FP8 x is_first={0,1} x R={2,4,8})
    for (uint32_t q_mode : {0u, 3u, 4u}) {
        const auto& wd  = (q_mode == 0u) ? b_d_bf[0] : ((q_mode == 3u) ? b_d_p12[0] : b_d_fp8[0]);
        const auto& ws  = (q_mode == 0u) ? b_d_bf[0] : ((q_mode == 3u) ? b_d_p12a[0] : b_d_fp8s[0]);
        const auto& wg  = (q_mode == 0u) ? b_g_bf[0] : ((q_mode == 3u) ? b_g_p12[0] : b_g_fp8[0]);
        const auto& wgs = (q_mode == 0u) ? b_g_bf[0] : ((q_mode == 3u) ? b_g_p12a[0] : b_g_fp8s[0]);
        const auto& wf  = (q_mode == 0u) ? b_f_bf[0] : ((q_mode == 3u) ? b_f_p12[0] : b_f_fp8[0]);
        const auto& wfs = (q_mode == 0u) ? b_f_bf[0] : ((q_mode == 3u) ? b_f_p12a[0] : b_f_fp8s[0]);
        for (uint32_t is_first : {0u, 1u}) {
            for (uint32_t R : {2u, 4u, 8u}) {
                std::memcpy(b_ring_b.host_ptr, b_ring_a.host_ptr, Rr * D * 2ULL);
                std::memset(b_ctr.host_ptr, 0, 256);
                std::memset(b_ut_a.host_ptr, 0, 8192);
                std::memset(b_ut_b.host_ptr, 0, 8192);
                std::memset(b_ig_a.host_ptr, 0, 64);
                std::memset(b_ig_b.host_ptr, 0, 64);

                const uint32_t pos0 = 33u;
                RefShortConvP scp{R, D, 1u, 4u, Rr, pos0, 1u, kCscale, N_blk, 0u, {0u, 0u}, {0u, 0u, 0u, 0u}};
                RefAttnResP ap_d{R, D, N_blk, 1u, 1u, 1u, G, 1u | (is_first ? 4u : 0u), q_mode, q_mode, q_mode, 0u, R, 0u, kEps, kSrc};
                RefAttnResP ap_g{R, D, N_blk, 1u, 1u, 1u, G, 32u, q_mode, q_mode, q_mode, 0u, R, 0u, kEps, kSrc};
                RefRouterNormP rnp{R, D, E, K_top, N_blk, Rr, pos0, 0u, (is_first ? 2u : 0u) | 4u | 16u,
                                   0u, q_mode, q_mode, q_mode, 72u, 144u, 0u, kRscale, kCscale, kEps, kSrc, 1.0f,
                                   {0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
                BufferView sc_b[7] = {b_wo.view(), b_scw.view(), b_ring_a.view(), b_ac_a.view(), b_dum.view(), b_dum.view(), b_dum.view()};
                BufferView ref_f[14] = {
                    b_blk.view(), b_part.view(), b_ac_a.view(), b_q.view(), b_msg.view(),
                    wd.view(), ws.view(), wd.view(), ws.view(), wd.view(), ws.view(),
                    b_dest_a.view(), b_h_a.view(), b_dum.view(),
                };
                BufferView ref_g[24] = {
                    b_dest_a.view(), b_msg.view(), b_h_a.view(),
                    wg.view(), wgs.view(), wf.view(), wfs.view(),
                    wg.view(), wgs.view(), wf.view(), wfs.view(),
                    wg.view(), wgs.view(), wf.view(), wfs.view(),
                    b_nw[0].view(), b_nw[0].view(), b_nw[0].view(),
                    b_x_a[0].view(), b_x_a[0].view(), b_x_a[0].view(),
                    b_y_a.view(), b_ss_a.view(), b_ctr.view(),
                };
                BufferView ref_nr[12] = {
                    b_y_a.view(), b_ss_a.view(), b_nw[0].view(), b_rw.view(), b_rb.view(),
                    b_x_a[0].view(), b_ids_a.view(), b_wts_a.view(),
                    b_ut_a.view(), b_ig_a.view(), b_log_a.view(), b_ctr.view(64, 64),
                };

                DsbR8PrepP pp{R, D, N_blk, 1u, 1u, 1u, pos0, Rr, 1u | (is_first ? 2u : 0u) | 16u | 32u, kCscale, kEps, kSrc};
                DsbR8LoopP lp{R, D, 1u, 1u, G, q_mode, q_mode, q_mode, kEps, kSrc, {0u, 0u}};
                DsbR8RouteP rp{R, D, E, K_top, 72u, 144u, 0u, kRscale};
                BufferView ob_p[11] = {
                    b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                    b_q.view(), b_msg.view(), b_dest_b.view(), b_pair_b.view(), b_dum.view(),
                };
                BufferView ob_d[8] = {b_pair_b.view(), wd.view(), ws.view(), wd.view(), ws.view(), wd.view(), ws.view(), b_h_b.view()};
                BufferView ob_g[17] = {
                    b_dest_b.view(), b_msg.view(), b_h_b.view(),
                    wg.view(), wgs.view(), wf.view(), wfs.view(),
                    wg.view(), wgs.view(), wf.view(), wfs.view(),
                    wg.view(), wgs.view(), wf.view(), wfs.view(),
                    b_y_b.view(), b_ss_b.view(),
                };
                BufferView ob_n[8] = {
                    b_y_b.view(), b_ss_b.view(),
                    b_nw[0].view(), b_nw[0].view(), b_nw[0].view(),
                    b_x_b[0].view(), b_x_b[0].view(), b_x_b[0].view(),
                };
                BufferView rt_b[3] = {b_x_b[0].view(), b_rw.view(), b_log_b.view()};
                BufferView tu_b[6] = {b_log_b.view(), b_rb.view(), b_ids_b.view(), b_wts_b.view(), b_ut_b.view(), b_ig_b.view()};

                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_ref_sconv, (R * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, sc_b, 7u, &scp, sizeof(scp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_lpd, 16u, 1u, R, 256u, 1u, 1u, ref_f, 14u, &ap_d, sizeof(ap_d));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_lgf, 72u, 1u, 1u, 256u, 1u, 1u, ref_g, 24u, &ap_g, sizeof(ap_g));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_nry, 32u, 1u, 1u, 256u, 1u, 1u, ref_nr, 12u, &rnp, sizeof(rnp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);

                stream->dispatch_threadgroups(pl_r8_prep, R, 1u, 1u, 256u, 1u, 1u, ob_p, 11u, &pp, sizeof(pp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_down, 32u, 1u, 1u, 64u, 1u, 1u, ob_d, 8u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_gf, 72u, 1u, 1u, 256u, 1u, 1u, ob_g, 17u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_norm, R, 1u, 1u, 256u, 1u, 1u, ob_n, 8u, &lp, sizeof(lp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_rt, 32u, 1u, 1u, 128u, 1u, 1u, rt_b, 3u, &rp, sizeof(rp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_tu, 1u, 1u, 1u, 256u, 1u, 1u, tu_b, 6u, &rp, sizeof(rp));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                CHECK(std::memcmp(b_ac_a.host_ptr, b_ac_b.host_ptr, size_t(R) * D * 2u) == 0);
                CHECK(std::memcmp(b_ring_a.host_ptr, b_ring_b.host_ptr, size_t(Rr) * D * 2u) == 0);
                CHECK(std::memcmp(b_x_a[0].host_ptr, b_x_b[0].host_ptr, size_t(R) * D * 2u) == 0);
                CHECK(std::memcmp(b_ids_a.host_ptr, b_ids_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_wts_a.host_ptr, b_wts_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_ig_a.host_ptr, b_ig_b.host_ptr, 28u) == 0);
                const uint32_t uc = static_cast<const uint32_t*>(b_ut_a.host_ptr)[0];
                CHECK(std::memcmp(b_ut_a.host_ptr, b_ut_b.host_ptr, 16u + size_t(uc) * 24u) == 0);
            }
        }
    }
    std::printf("  [V070.2c wo_route_loop exact] BF16/P12/FP8 x is_first={0,1} x R={2,4,8}: 0 bit diffs!\n");

    // [V070.2d] Paired ABBA (24 distinct visits, un-cached FP8 ctrl & BF16 router_w = real DRAM traffic!)
    {
        constexpr uint32_t NV = 24u;
        const uint64_t sz_d = uint64_t(G) * (2u * D); // FP8 down: 294,912 B each (x3x24 = 21.2 MB)
        const uint64_t sz_g = uint64_t(D) * G;        // FP8 gain/forget: 147,456 B each (x6x24 = 21.2 MB)
        const uint64_t sz_r = uint64_t(E) * D * 2ULL; // BF16 router_w: 589,824 B each (x24 = 14.2 MB)
        MetalBuffer bd_all, bg_all, bf_all, br_all;
        CHECK(dev->alloc_shared(uint64_t(NV) * 3u * sz_d, 128, &bd_all).ok());
        CHECK(dev->alloc_shared(uint64_t(NV) * 3u * sz_g, 128, &bg_all).ok());
        CHECK(dev->alloc_shared(uint64_t(NV) * 3u * sz_g, 128, &bf_all).ok());
        CHECK(dev->alloc_shared(uint64_t(NV) * sz_r, 128, &br_all).ok());
        for (uint32_t v = 0; v < NV; ++v) {
            for (int s = 0; s < 3; ++s) {
                std::memcpy(static_cast<uint8_t*>(bd_all.host_ptr) + (size_t(v) * 3u + s) * sz_d, b_d_fp8[s].host_ptr, sz_d);
                std::memcpy(static_cast<uint8_t*>(bg_all.host_ptr) + (size_t(v) * 3u + s) * sz_g, b_g_fp8[s].host_ptr, sz_g);
                std::memcpy(static_cast<uint8_t*>(bf_all.host_ptr) + (size_t(v) * 3u + s) * sz_g, b_f_fp8[s].host_ptr, sz_g);
            }
            std::memcpy(static_cast<uint8_t*>(br_all.host_ptr) + size_t(v) * sz_r, b_rw.host_ptr, sz_r);
        }

        for (uint32_t R : {2u, 4u, 8u}) {
            auto run_inproj_loop = [&](bool opt) -> double {
                RefAttnResP ap{R, D, N_blk, 1u, 3u, 1u, G, 0u, 4u, 4u, 4u, 0u, R, 0u, kEps, kSrc};
                DsbR8PrepP  pp{R, D, N_blk, 1u, 3u, 1u, 17u, Rr, 0u, kCscale, kEps, kSrc};
                DsbR8LoopP  lp{R, D, 3u, 1u, G, 4u, 4u, 4u, kEps, kSrc, {0u, 0u}};
                CHECK(stream->begin_frame().ok());
                for (uint32_t v = 0; v < NV; ++v) {
                    const BufferView d0 = bd_all.view((size_t(v) * 3u + 0u) * sz_d, sz_d);
                    const BufferView d1 = bd_all.view((size_t(v) * 3u + 1u) * sz_d, sz_d);
                    const BufferView d2 = bd_all.view((size_t(v) * 3u + 2u) * sz_d, sz_d);
                    const BufferView g0 = bg_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                    const BufferView g1 = bg_all.view((size_t(v) * 3u + 1u) * sz_g, sz_g);
                    const BufferView g2 = bg_all.view((size_t(v) * 3u + 2u) * sz_g, sz_g);
                    const BufferView f0 = bf_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                    const BufferView f1 = bf_all.view((size_t(v) * 3u + 1u) * sz_g, sz_g);
                    const BufferView f2 = bf_all.view((size_t(v) * 3u + 2u) * sz_g, sz_g);
                    if (!opt) {
                        BufferView ref_f[14] = {
                            b_blk.view(), b_part.view(), b_part.view(), b_q.view(), b_msg.view(),
                            d0, b_d_fp8s[0].view(), d1, b_d_fp8s[1].view(), d2, b_d_fp8s[2].view(),
                            b_dest_a.view(), b_h_a.view(), b_dum.view(),
                        };
                        BufferView ref_g[24] = {
                            b_dest_a.view(), b_msg.view(), b_h_a.view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g1, b_g_fp8s[1].view(), f1, b_f_fp8s[1].view(),
                            g2, b_g_fp8s[2].view(), f2, b_f_fp8s[2].view(),
                            b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                            b_x_a[0].view(), b_x_a[1].view(), b_x_a[2].view(),
                            b_y_a.view(), b_ss_a.view(), b_ctr.view(),
                        };
                        stream->dispatch_threadgroups(pl_ref_lpd, 16u, 3u, R, 256u, 1u, 1u, ref_f, 14u, &ap, sizeof(ap));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_ref_lgf, 72u, 3u, 1u, 256u, 1u, 1u, ref_g, 24u, &ap, sizeof(ap));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    } else {
                        BufferView ob_p[11] = {
                            b_blk.view(), b_part.view(), b_dum.view(), b_dum.view(), b_dum.view(), b_dum.view(),
                            b_q.view(), b_msg.view(), b_dest_b.view(), b_pair_b.view(), b_dum.view(),
                        };
                        BufferView ob_d[8] = {
                            b_pair_b.view(), d0, b_d_fp8s[0].view(), d1, b_d_fp8s[1].view(), d2, b_d_fp8s[2].view(), b_h_b.view(),
                        };
                        BufferView ob_g[17] = {
                            b_dest_b.view(), b_msg.view(), b_h_b.view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g1, b_g_fp8s[1].view(), f1, b_f_fp8s[1].view(),
                            g2, b_g_fp8s[2].view(), f2, b_f_fp8s[2].view(),
                            b_y_b.view(), b_ss_b.view(),
                        };
                        BufferView ob_n[8] = {
                            b_y_b.view(), b_ss_b.view(),
                            b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                            b_x_b[0].view(), b_x_b[1].view(), b_x_b[2].view(),
                        };
                        stream->dispatch_threadgroups(pl_r8_prep, R, 3u, 1u, 256u, 1u, 1u, ob_p, 11u, &pp, sizeof(pp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_down, 16u, 3u, 1u, 128u, 1u, 1u, ob_d, 8u, &lp, sizeof(lp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_gf, 72u, 3u, 1u, 256u, 1u, 1u, ob_g, 17u, &lp, sizeof(lp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_norm, R, 3u, 1u, 256u, 1u, 1u, ob_n, 8u, &lp, sizeof(lp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                }
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };

            auto run_wo_base = [&](int mode) -> double {
                RefRouterNormP rnp{R, D, E, K_top, N_blk, Rr, 25u, 0u, 16u, 0u, 0u, 0u, 0u, 72u, 144u, 0u,
                                   kRscale, kCscale, kEps, kSrc, 1.0f, {0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
                DsbR8PrepP  pp{R, D, N_blk, 1u, 1u, 1u, 25u, Rr, 32u, kCscale, kEps, kSrc};
                DsbR8RouteP rp{R, D, E, K_top, 72u, 144u, 0u, kRscale};
                CHECK(stream->begin_frame().ok());
                for (uint32_t v = 0; v < NV; ++v) {
                    const BufferView rwv = br_all.view(size_t(v) * sz_r, sz_r);
                    if (mode == 0) {
                        BufferView rn_b[14] = {
                            b_blk.view(), b_part.view(), b_ac_a.view(), b_q.view(), b_nw[0].view(),
                            rwv, b_rb.view(), b_x_a[0].view(), b_ids_a.view(), b_wts_a.view(),
                            b_ut_a.view(), b_ig_a.view(), b_log_a.view(), b_ctr.view(),
                        };
                        stream->dispatch_threadgroups(pl_ref_mnr, 32u, 1u, 1u, 256u, 1u, 1u, rn_b, 14u, &rnp, sizeof(rnp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    } else {
                        BufferView sm_b[9] = {
                            b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                            b_q.view(), b_nw[0].view(), b_x_b[0].view(),
                        };
                        BufferView rt_b[3] = {b_x_b[0].view(), rwv, b_log_b.view()};
                        BufferView tu_b[6] = {b_log_b.view(), b_rb.view(), b_ids_b.view(), b_wts_b.view(), b_ut_b.view(), b_ig_b.view()};
                        stream->dispatch_threadgroups(pl_r8_smn, R, 1u, 1u, 256u, 1u, 1u, sm_b, 9u, &pp, sizeof(pp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_rt, (mode == 2) ? 64u : 32u, 1u, 1u, (mode == 2) ? 64u : 128u,
                                                      1u, 1u, rt_b, 3u, &rp, sizeof(rp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_tu, 1u, 1u, 1u, 256u, 1u, 1u, tu_b, 6u, &rp, sizeof(rp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                }
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };

            auto run_wo_loop = [&](bool opt) -> double {
                RefAttnResP ap_d{R, D, N_blk, 1u, 1u, 1u, G, 1u, 4u, 4u, 4u, 0u, R, 0u, kEps, kSrc};
                RefAttnResP ap_g{R, D, N_blk, 1u, 1u, 1u, G, 32u, 4u, 4u, 4u, 0u, R, 0u, kEps, kSrc};
                RefRouterNormP rnp{R, D, E, K_top, N_blk, Rr, 33u, 0u, 4u | 16u, 0u, 4u, 4u, 4u, 72u, 144u, 0u,
                                   kRscale, kCscale, kEps, kSrc, 1.0f, {0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
                DsbR8PrepP  pp{R, D, N_blk, 1u, 1u, 1u, 33u, Rr, 1u | 16u | 32u, kCscale, kEps, kSrc};
                DsbR8LoopP  lp{R, D, 1u, 1u, G, 4u, 4u, 4u, kEps, kSrc, {0u, 0u}};
                DsbR8RouteP rp{R, D, E, K_top, 72u, 144u, 0u, kRscale};
                CHECK(stream->begin_frame().ok());
                for (uint32_t v = 0; v < NV; ++v) {
                    const BufferView d0  = bd_all.view((size_t(v) * 3u + 0u) * sz_d, sz_d);
                    const BufferView g0  = bg_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                    const BufferView f0  = bf_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                    const BufferView rwv = br_all.view(size_t(v) * sz_r, sz_r);
                    if (!opt) {
                        BufferView ref_f[14] = {
                            b_blk.view(), b_part.view(), b_ac_a.view(), b_q.view(), b_msg.view(),
                            d0, b_d_fp8s[0].view(), d0, b_d_fp8s[0].view(), d0, b_d_fp8s[0].view(),
                            b_dest_a.view(), b_h_a.view(), b_dum.view(),
                        };
                        BufferView ref_g[24] = {
                            b_dest_a.view(), b_msg.view(), b_h_a.view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            b_nw[0].view(), b_nw[0].view(), b_nw[0].view(),
                            b_x_a[0].view(), b_x_a[0].view(), b_x_a[0].view(),
                            b_y_a.view(), b_ss_a.view(), b_ctr.view(),
                        };
                        BufferView ref_nr[12] = {
                            b_y_a.view(), b_ss_a.view(), b_nw[0].view(), rwv, b_rb.view(),
                            b_x_a[0].view(), b_ids_a.view(), b_wts_a.view(),
                            b_ut_a.view(), b_ig_a.view(), b_log_a.view(), b_ctr.view(64, 64),
                        };
                        stream->dispatch_threadgroups(pl_ref_lpd, 16u, 1u, R, 256u, 1u, 1u, ref_f, 14u, &ap_d, sizeof(ap_d));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_ref_lgf, 72u, 1u, 1u, 256u, 1u, 1u, ref_g, 24u, &ap_g, sizeof(ap_g));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_ref_nry, 32u, 1u, 1u, 256u, 1u, 1u, ref_nr, 12u, &rnp, sizeof(rnp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    } else {
                        BufferView ob_p[11] = {
                            b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                            b_q.view(), b_msg.view(), b_dest_b.view(), b_pair_b.view(), b_dum.view(),
                        };
                        BufferView ob_d[8] = {b_pair_b.view(), d0, b_d_fp8s[0].view(), d0, b_d_fp8s[0].view(), d0, b_d_fp8s[0].view(), b_h_b.view()};
                        BufferView ob_g[17] = {
                            b_dest_b.view(), b_msg.view(), b_h_b.view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            b_y_b.view(), b_ss_b.view(),
                        };
                        BufferView ob_n[8] = {
                            b_y_b.view(), b_ss_b.view(),
                            b_nw[0].view(), b_nw[0].view(), b_nw[0].view(),
                            b_x_b[0].view(), b_x_b[0].view(), b_x_b[0].view(),
                        };
                        BufferView rt_b[3] = {b_x_b[0].view(), rwv, b_log_b.view()};
                        BufferView tu_b[6] = {b_log_b.view(), b_rb.view(), b_ids_b.view(), b_wts_b.view(), b_ut_b.view(), b_ig_b.view()};
                        stream->dispatch_threadgroups(pl_r8_prep, R, 1u, 1u, 256u, 1u, 1u, ob_p, 11u, &pp, sizeof(pp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_down, 32u, 1u, 1u, 64u, 1u, 1u, ob_d, 8u, &lp, sizeof(lp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_gf, 72u, 1u, 1u, 256u, 1u, 1u, ob_g, 17u, &lp, sizeof(lp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_norm, R, 1u, 1u, 256u, 1u, 1u, ob_n, 8u, &lp, sizeof(lp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_rt, 32u, 1u, 1u, 128u, 1u, 1u, rt_b, 3u, &rp, sizeof(rp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_tu, 1u, 1u, 1u, 256u, 1u, 1u, tu_b, 6u, &rp, sizeof(rp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                }
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                return stream->last_gpu_duration_us();
            };

            auto abba = [](auto fnA, auto fnB) {
                double ta = 0.0, tb = 0.0;
                for (int c = 0; c < 6; ++c) {
                    double a1 = fnA(), b1 = fnB(), b2 = fnB(), a2 = fnA();
                    if (c > 0) { ta += 0.5 * (a1 + a2); tb += 0.5 * (b1 + b2); }
                }
                return std::pair<double, double>{ta / 5.0, tb / 5.0};
            };
            auto [il_a, il_b] = abba([&]{ return run_inproj_loop(false); }, [&]{ return run_inproj_loop(true); });
            auto [wb_a, wb_b] = abba([&]{ return run_wo_base(0); },        [&]{ return run_wo_base(1); });
            auto [w6_a, w6_b] = abba([&]{ return run_wo_base(1); },        [&]{ return run_wo_base(2); });
            auto [wl_a, wl_b] = abba([&]{ return run_wo_loop(false); },    [&]{ return run_wo_loop(true); });
            std::printf("  [V070.2d ABBA 24v R=%u] inproj_loop: %.2f->%.2fms (%.2fx) | wo_base: %.2f->%.2fms (%.2fx, 64tg=%.2fms) | wo_loop: %.2f->%.2fms (%.2fx)\n",
                        R, il_a / 1e3, il_b / 1e3, il_a / il_b,
                        wb_a / 1e3, wb_b / 1e3, wb_a / wb_b, w6_b / 1e3,
                        wl_a / 1e3, wl_b / 1e3, wl_a / wl_b);
            (void)w6_a;

            // [V070.2e] Verify 0-bit exactness + ABBA of FUSED 1-2 dispatch variants!
            // (a) Fused 2-disp inproj_loop: `prep_down_m3` + `loop_gf_norm_exact`
            // (b) Fused 2-disp wo_base (`sconv_mlp_norm` + `route_topk_exact`) & 1-disp wo_base (`sconv_mlp_norm_route_m4`)
            // (c) Fused 3-disp wo_loop (`prep_down_m3(do_sconv=1)` + `loop_gf_exact` + `norm_route_m4_from_y`)
            {
                std::memset(b_ctr.host_ptr, 0, 256);
                std::memcpy(b_ring_b.host_ptr, b_ring_a.host_ptr, Rr * D * 2ULL);
                RefAttnResP ap_il{R, D, N_blk, 1u, 3u, 1u, G, 16u, 4u, 4u, 4u, 0u, R, 0u, kEps, kSrc};
                DsbR8PrepP  pp_il{R, D, N_blk, 1u, 3u, 1u, 17u, Rr, 8u, kCscale, kEps, kSrc};
                DsbR8LoopP  lp_il{R, D, 3u, 1u, G, 4u, 4u, 4u, kEps, kSrc, {0u, 0u}};
                BufferView ref_f[14] = {
                    b_blk.view(), b_part.view(), b_part.view(), b_q.view(), b_msg.view(),
                    b_d_fp8[0].view(), b_d_fp8s[0].view(), b_d_fp8[1].view(), b_d_fp8s[1].view(),
                    b_d_fp8[2].view(), b_d_fp8s[2].view(), b_dest_a.view(), b_h_a.view(), b_tap_a.view(),
                };
                BufferView ref_g[24] = {
                    b_dest_a.view(), b_msg.view(), b_h_a.view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_g_fp8[1].view(), b_g_fp8s[1].view(), b_f_fp8[1].view(), b_f_fp8s[1].view(),
                    b_g_fp8[2].view(), b_g_fp8s[2].view(), b_f_fp8[2].view(), b_f_fp8s[2].view(),
                    b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                    b_x_a[0].view(), b_x_a[1].view(), b_x_a[2].view(),
                    b_y_a.view(), b_ss_a.view(), b_ctr.view(),
                };
                MetalBuffer b_pp, b_lp;
                CHECK(dev->alloc_shared(sizeof(pp_il), 128, &b_pp).ok());
                CHECK(dev->alloc_shared(sizeof(lp_il), 128, &b_lp).ok());
                std::memcpy(b_pp.host_ptr, &pp_il, sizeof(pp_il));
                std::memcpy(b_lp.host_ptr, &lp_il, sizeof(lp_il));
                BufferView pd_b[19] = {
                    b_blk.view(), b_part.view(), b_dum.view(), b_dum.view(), b_dum.view(), b_dum.view(),
                    b_q.view(), b_msg.view(),
                    b_d_fp8[0].view(), b_d_fp8s[0].view(), b_d_fp8[1].view(), b_d_fp8s[1].view(),
                    b_d_fp8[2].view(), b_d_fp8s[2].view(),
                    b_dest_b.view(), b_h_b.view(), b_tap_b.view(), b_pp.view(), b_lp.view(),
                };
                BufferView gfn_b[24] = {
                    b_dest_b.view(), b_msg.view(), b_h_b.view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_g_fp8[1].view(), b_g_fp8s[1].view(), b_f_fp8[1].view(), b_f_fp8s[1].view(),
                    b_g_fp8[2].view(), b_g_fp8s[2].view(), b_f_fp8[2].view(), b_f_fp8s[2].view(),
                    b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                    b_x_b[0].view(), b_x_b[1].view(), b_x_b[2].view(),
                    b_y_b.view(), b_ss_b.view(), b_ctr.view(64, 64),
                };
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_ref_lpd, 16u, 3u, R, 256u, 1u, 1u, ref_f, 14u, &ap_il, sizeof(ap_il));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_lgf, 72u, 3u, 1u, 256u, 1u, 1u, ref_g, 24u, &ap_il, sizeof(ap_il));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_pd_m3, 16u, 3u, 1u, 256u, 1u, 1u, pd_b, 19u, nullptr, 0u);
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_gfn, 72u, 3u, 1u, 256u, 1u, 1u, gfn_b, 24u, &lp_il, sizeof(lp_il));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                for (int s = 0; s < 3; ++s) CHECK(std::memcmp(b_x_a[s].host_ptr, b_x_b[s].host_ptr, size_t(R) * D * 2u) == 0);
                CHECK(std::memcmp(b_tap_a.host_ptr, b_tap_b.host_ptr, size_t(R) * D * 2u) == 0);

                // Verify fused wo_base 2-disp (`route_topk_exact`) AND 1-disp (`sconv_mlp_norm_route_m4`)
                RefShortConvP scp{R, D, 1u, 4u, Rr, 25u, 1u, kCscale, N_blk, 0u, {0u, 0u}, {0u, 0u, 0u, 0u}};
                RefRouterNormP rnp{R, D, E, K_top, N_blk, Rr, 25u, 0u, 16u, 0u, 0u, 0u, 0u, 72u, 144u, 0u,
                                   kRscale, kCscale, kEps, kSrc, 1.0f, {0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
                DsbR8PrepP  pp_wb{R, D, N_blk, 1u, 1u, 1u, 25u, Rr, 32u, kCscale, kEps, kSrc};
                DsbR8RouteP rp_wb{R, D, E, K_top, 72u, 144u, 0u, kRscale};
                MetalBuffer b_ppw, b_rpw;
                CHECK(dev->alloc_shared(sizeof(pp_wb), 128, &b_ppw).ok());
                CHECK(dev->alloc_shared(sizeof(rp_wb), 128, &b_rpw).ok());
                std::memcpy(b_ppw.host_ptr, &pp_wb, sizeof(pp_wb));
                std::memcpy(b_rpw.host_ptr, &rp_wb, sizeof(rp_wb));
                BufferView sc_b[7] = {b_wo.view(), b_scw.view(), b_ring_a.view(), b_ac_a.view(), b_dum.view(), b_dum.view(), b_dum.view()};
                BufferView rn_b[14] = {
                    b_blk.view(), b_part.view(), b_ac_a.view(), b_q.view(), b_nw[0].view(),
                    b_rw.view(), b_rb.view(), b_x_a[0].view(), b_ids_a.view(), b_wts_a.view(),
                    b_ut_a.view(), b_ig_a.view(), b_log_a.view(), b_ctr.view(),
                };
                BufferView sm_b[9] = {
                    b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                    b_q.view(), b_nw[0].view(), b_x_b[0].view(),
                };
                BufferView rtk_b[9] = {
                    b_x_b[0].view(), b_rw.view(), b_rb.view(), b_ids_b.view(), b_wts_b.view(),
                    b_ut_b.view(), b_ig_b.view(), b_log_b.view(), b_ctr.view(64, 64),
                };
                BufferView m4_b[19] = {
                    b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                    b_q.view(), b_nw[0].view(), b_rw.view(), b_rb.view(), b_x_b[0].view(),
                    b_ids_b.view(), b_wts_b.view(), b_ut_b.view(), b_ig_b.view(),
                    b_log_b.view(), b_ctr.view(128, 64), b_ppw.view(), b_rpw.view(),
                };
                std::memset(b_ctr.host_ptr, 0, 256);
                std::memcpy(b_ring_b.host_ptr, b_ring_a.host_ptr, Rr * D * 2ULL);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_ref_sconv, (R * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, sc_b, 7u, &scp, sizeof(scp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_mnr, 32u, 1u, 1u, 256u, 1u, 1u, rn_b, 14u, &rnp, sizeof(rnp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_smn, R, 1u, 1u, 256u, 1u, 1u, sm_b, 9u, &pp_wb, sizeof(pp_wb));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_rt_tk, 32u, 1u, 1u, 128u, 1u, 1u, rtk_b, 9u, &rp_wb, sizeof(rp_wb));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                CHECK(std::memcmp(b_ids_a.host_ptr, b_ids_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_wts_a.host_ptr, b_wts_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_ig_a.host_ptr, b_ig_b.host_ptr, 28u) == 0);

                std::memcpy(b_ring_b.host_ptr, b_ring_a.host_ptr, Rr * D * 2ULL);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_r8_smn_rt_m4, 32u, 1u, 1u, 256u, 1u, 1u, m4_b, 19u, nullptr, 0u);
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                CHECK(std::memcmp(b_ac_a.host_ptr, b_ac_b.host_ptr, size_t(R) * D * 2u) == 0);
                CHECK(std::memcmp(b_x_a[0].host_ptr, b_x_b[0].host_ptr, size_t(R) * D * 2u) == 0);
                CHECK(std::memcmp(b_ids_a.host_ptr, b_ids_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_wts_a.host_ptr, b_wts_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_ig_a.host_ptr, b_ig_b.host_ptr, 28u) == 0);

                // Verify fused 3-disp wo_loop (`prep_down_m3` + `loop_gf_exact` + `norm_route_m4_from_y`)
                RefAttnResP ap_d{R, D, N_blk, 1u, 1u, 1u, G, 1u, 4u, 4u, 4u, 0u, R, 0u, kEps, kSrc};
                RefAttnResP ap_g{R, D, N_blk, 1u, 1u, 1u, G, 32u, 4u, 4u, 4u, 0u, R, 0u, kEps, kSrc};
                DsbR8PrepP  pp_wl{R, D, N_blk, 1u, 1u, 1u, 25u, Rr, 1u | 16u | 32u, kCscale, kEps, kSrc};
                DsbR8LoopP  lp_wl{R, D, 1u, 1u, G, 4u, 4u, 4u, kEps, kSrc, {0u, 0u}};
                std::memcpy(b_pp.host_ptr, &pp_wl, sizeof(pp_wl));
                std::memcpy(b_lp.host_ptr, &lp_wl, sizeof(lp_wl));
                BufferView ref_fl[14] = {
                    b_blk.view(), b_part.view(), b_ac_a.view(), b_q.view(), b_msg.view(),
                    b_d_fp8[0].view(), b_d_fp8s[0].view(), b_d_fp8[0].view(), b_d_fp8s[0].view(),
                    b_d_fp8[0].view(), b_d_fp8s[0].view(), b_dest_a.view(), b_h_a.view(), b_dum.view(),
                };
                BufferView ref_gl[24] = {
                    b_dest_a.view(), b_msg.view(), b_h_a.view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_nw[0].view(), b_nw[0].view(), b_nw[0].view(),
                    b_x_a[0].view(), b_x_a[0].view(), b_x_a[0].view(),
                    b_y_a.view(), b_ss_a.view(), b_ctr.view(),
                };
                BufferView ref_nr[12] = {
                    b_y_a.view(), b_ss_a.view(), b_nw[0].view(), b_rw.view(), b_rb.view(),
                    b_x_a[0].view(), b_ids_a.view(), b_wts_a.view(),
                    b_ut_a.view(), b_ig_a.view(), b_log_a.view(), b_ctr.view(64, 64),
                };
                BufferView pdl_b[19] = {
                    b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                    b_q.view(), b_msg.view(),
                    b_d_fp8[0].view(), b_d_fp8s[0].view(), b_d_fp8[0].view(), b_d_fp8s[0].view(),
                    b_d_fp8[0].view(), b_d_fp8s[0].view(),
                    b_dest_b.view(), b_h_b.view(), b_dum.view(), b_pp.view(), b_lp.view(),
                };
                BufferView gfl_b[17] = {
                    b_dest_b.view(), b_msg.view(), b_h_b.view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_g_fp8[0].view(), b_g_fp8s[0].view(), b_f_fp8[0].view(), b_f_fp8s[0].view(),
                    b_y_b.view(), b_ss_b.view(),
                };
                BufferView nrm4_b[12] = {
                    b_y_b.view(), b_ss_b.view(), b_nw[0].view(), b_rw.view(), b_rb.view(),
                    b_x_b[0].view(), b_ids_b.view(), b_wts_b.view(),
                    b_ut_b.view(), b_ig_b.view(), b_log_b.view(), b_ctr.view(128, 64),
                };
                std::memset(b_ctr.host_ptr, 0, 256);
                std::memcpy(b_ring_b.host_ptr, b_ring_a.host_ptr, Rr * D * 2ULL);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_ref_sconv, (R * D + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, sc_b, 7u, &scp, sizeof(scp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_lpd, 16u, 1u, R, 256u, 1u, 1u, ref_fl, 14u, &ap_d, sizeof(ap_d));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_lgf, 72u, 1u, 1u, 256u, 1u, 1u, ref_gl, 24u, &ap_g, sizeof(ap_g));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_ref_nry, 32u, 1u, 1u, 256u, 1u, 1u, ref_nr, 12u, &rnp, sizeof(rnp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);

                stream->dispatch_threadgroups(pl_r8_pd_m3, 16u, 1u, 1u, 256u, 1u, 1u, pdl_b, 19u, nullptr, 0u);
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_gf, 72u, 1u, 1u, 256u, 1u, 1u, gfl_b, 17u, &lp_wl, sizeof(lp_wl));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_r8_nr_m4_y, 32u, 1u, 1u, 256u, 1u, 1u, nrm4_b, 12u, &rp_wb, sizeof(rp_wb));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                CHECK(std::memcmp(b_x_a[0].host_ptr, b_x_b[0].host_ptr, size_t(R) * D * 2u) == 0);
                CHECK(std::memcmp(b_ids_a.host_ptr, b_ids_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_wts_a.host_ptr, b_wts_b.host_ptr, size_t(R) * K_top * 4u) == 0);
                CHECK(std::memcmp(b_ig_a.host_ptr, b_ig_b.host_ptr, 28u) == 0);

                // Fused 24-visit paired ABBA!
                auto run_il_fused = [&]() -> double {
                    std::memcpy(b_pp.host_ptr, &pp_il, sizeof(pp_il));
                    std::memcpy(b_lp.host_ptr, &lp_il, sizeof(lp_il));
                    CHECK(stream->begin_frame().ok());
                    for (uint32_t v = 0; v < NV; ++v) {
                        const BufferView d0 = bd_all.view((size_t(v) * 3u + 0u) * sz_d, sz_d);
                        const BufferView d1 = bd_all.view((size_t(v) * 3u + 1u) * sz_d, sz_d);
                        const BufferView d2 = bd_all.view((size_t(v) * 3u + 2u) * sz_d, sz_d);
                        const BufferView g0 = bg_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                        const BufferView g1 = bg_all.view((size_t(v) * 3u + 1u) * sz_g, sz_g);
                        const BufferView g2 = bg_all.view((size_t(v) * 3u + 2u) * sz_g, sz_g);
                        const BufferView f0 = bf_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                        const BufferView f1 = bf_all.view((size_t(v) * 3u + 1u) * sz_g, sz_g);
                        const BufferView f2 = bf_all.view((size_t(v) * 3u + 2u) * sz_g, sz_g);
                        BufferView b1[19] = {
                            b_blk.view(), b_part.view(), b_dum.view(), b_dum.view(), b_dum.view(), b_dum.view(),
                            b_q.view(), b_msg.view(),
                            d0, b_d_fp8s[0].view(), d1, b_d_fp8s[1].view(), d2, b_d_fp8s[2].view(),
                            b_dest_b.view(), b_h_b.view(), b_dum.view(), b_pp.view(), b_lp.view(),
                        };
                        BufferView b2[24] = {
                            b_dest_b.view(), b_msg.view(), b_h_b.view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g1, b_g_fp8s[1].view(), f1, b_f_fp8s[1].view(),
                            g2, b_g_fp8s[2].view(), f2, b_f_fp8s[2].view(),
                            b_nw[0].view(), b_nw[1].view(), b_nw[2].view(),
                            b_x_b[0].view(), b_x_b[1].view(), b_x_b[2].view(),
                            b_y_b.view(), b_ss_b.view(), b_ctr.view(64, 64),
                        };
                        stream->dispatch_threadgroups(pl_r8_pd_m3, 16u, 3u, 1u, 256u, 1u, 1u, b1, 19u, nullptr, 0u);
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_gfn, 72u, 3u, 1u, 256u, 1u, 1u, b2, 24u, &lp_il, sizeof(lp_il));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };
                auto run_wb_2d = [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    for (uint32_t v = 0; v < NV; ++v) {
                        const BufferView rwv = br_all.view(size_t(v) * sz_r, sz_r);
                        BufferView rtk2[9] = {
                            b_x_b[0].view(), rwv, b_rb.view(), b_ids_b.view(), b_wts_b.view(),
                            b_ut_b.view(), b_ig_b.view(), b_log_b.view(), b_ctr.view(64, 64),
                        };
                        stream->dispatch_threadgroups(pl_r8_smn, R, 1u, 1u, 256u, 1u, 1u, sm_b, 9u, &pp_wb, sizeof(pp_wb));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_rt_tk, 32u, 1u, 1u, 128u, 1u, 1u, rtk2, 9u, &rp_wb, sizeof(rp_wb));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };
                auto run_wb_1d = [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    for (uint32_t v = 0; v < NV; ++v) {
                        const BufferView rwv = br_all.view(size_t(v) * sz_r, sz_r);
                        BufferView m4v[19] = {
                            b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                            b_q.view(), b_nw[0].view(), rwv, b_rb.view(), b_x_b[0].view(),
                            b_ids_b.view(), b_wts_b.view(), b_ut_b.view(), b_ig_b.view(),
                            b_log_b.view(), b_ctr.view(128, 64), b_ppw.view(), b_rpw.view(),
                        };
                        stream->dispatch_threadgroups(pl_r8_smn_rt_m4, 32u, 1u, 1u, 256u, 1u, 1u, m4v, 19u, nullptr, 0u);
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };
                auto run_wl_fused = [&]() -> double {
                    std::memcpy(b_pp.host_ptr, &pp_wl, sizeof(pp_wl));
                    std::memcpy(b_lp.host_ptr, &lp_wl, sizeof(lp_wl));
                    CHECK(stream->begin_frame().ok());
                    for (uint32_t v = 0; v < NV; ++v) {
                        const BufferView d0  = bd_all.view((size_t(v) * 3u + 0u) * sz_d, sz_d);
                        const BufferView g0  = bg_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                        const BufferView f0  = bf_all.view((size_t(v) * 3u + 0u) * sz_g, sz_g);
                        const BufferView rwv = br_all.view(size_t(v) * sz_r, sz_r);
                        BufferView b1[19] = {
                            b_blk.view(), b_part.view(), b_wo.view(), b_scw.view(), b_ring_b.view(), b_ac_b.view(),
                            b_q.view(), b_msg.view(), d0, b_d_fp8s[0].view(), d0, b_d_fp8s[0].view(), d0, b_d_fp8s[0].view(),
                            b_dest_b.view(), b_h_b.view(), b_dum.view(), b_pp.view(), b_lp.view(),
                        };
                        BufferView b2[17] = {
                            b_dest_b.view(), b_msg.view(), b_h_b.view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            g0, b_g_fp8s[0].view(), f0, b_f_fp8s[0].view(),
                            b_y_b.view(), b_ss_b.view(),
                        };
                        BufferView b3[12] = {
                            b_y_b.view(), b_ss_b.view(), b_nw[0].view(), rwv, b_rb.view(),
                            b_x_b[0].view(), b_ids_b.view(), b_wts_b.view(),
                            b_ut_b.view(), b_ig_b.view(), b_log_b.view(), b_ctr.view(128, 64),
                        };
                        stream->dispatch_threadgroups(pl_r8_pd_m3, 16u, 1u, 1u, 256u, 1u, 1u, b1, 19u, nullptr, 0u);
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_gf, 72u, 1u, 1u, 256u, 1u, 1u, b2, 17u, &lp_wl, sizeof(lp_wl));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_r8_nr_m4_y, 32u, 1u, 1u, 256u, 1u, 1u, b3, 12u, &rp_wb, sizeof(rp_wb));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };
                auto [fil_a, fil_b] = abba([&]{ return run_inproj_loop(false); }, run_il_fused);
                auto [fwb2_a, fwb2_b] = abba([&]{ return run_wo_base(0); }, run_wb_2d);
                auto [fwb1_a, fwb1_b] = abba([&]{ return run_wo_base(0); }, run_wb_1d);
                auto [fwl_a, fwl_b] = abba([&]{ return run_wo_loop(false); }, run_wl_fused);
                std::printf("  [V070.2e FUSED 24v R=%u] inproj_loop: %.2f->%.2fms (%.2fx) | wo_base: 2d=%.2fms (%.2fx), 1d=%.2fms (%.2fx) [ref %.2f] | wo_loop: %.2f->%.2fms (%.2fx)\n",
                            R, fil_a / 1e3, fil_b / 1e3, fil_a / fil_b,
                            fwb2_b / 1e3, fwb2_a / fwb2_b, fwb1_b / 1e3, fwb1_a / fwb1_b, fwb1_a / 1e3,
                            fwl_a / 1e3, fwl_b / 1e3, fwl_a / fwl_b);
            }
        }
    }
    return 0;
}

int test_v080_batch_and_dflash(const std::string& metallib_path) {
    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float x = 0.0f;
        std::memcpy(&x, &u, sizeof(x));
        return x;
    };
    std::unique_ptr<MetalDevice> dev;
    CHECK(MetalDevice::create(&dev).ok());
    CHECK(dev->load_metallib(metallib_path).ok());
    std::unique_ptr<MetalCommandStream> stream;
    CHECK(MetalCommandStream::create(*dev, 8u, &stream).ok());

    constexpr uint32_t D = 2304u, G = 64u, E = 128u, Ktop = 8u, Rmax = 64u, K = 2u * D;
    uint64_t ev = 0;

    auto abba = [&](auto&& fn_a, auto&& fn_b) -> std::pair<double, double> {
        double ta = 0.0, tb = 0.0;
        for (int c = 0; c < 6; ++c) {
            const double a0 = fn_a(), b0 = fn_b(), b1 = fn_b(), a1 = fn_a();
            if (c > 0) {
                ta += 0.5 * (a0 + a1);
                tb += 0.5 * (b0 + b1);
            }
        }
        return {ta / 5.0, tb / 5.0};
    };

    // [V080.1] Batch LoopBlend (gf_y_bn64_m{16,32} z=1..2) + Fused loop_norm_route_nax_sk_m16 + visit_prep_288 + conv_next_mix_fast
    {
        MetalPipeline pl_dn_v70[3], pl_gf_v70, pl_nm_288, pl_rt_v70[3], pl_topk_sk;
        MetalPipeline pl_gf_v80[2], pl_fnr_v80, pl_vp_leg, pl_vp_288;
        CHECK(dev->get_pipeline("dspark_batch_loop_down_nax_sk_m16", &pl_dn_v70[0]).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_down_nax_sk_m32", &pl_dn_v70[1]).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_down_nax_sk_m64", &pl_dn_v70[2]).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_nax_sk", &pl_gf_v70).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_norm_288", &pl_nm_288).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_logits_sk_m16", &pl_rt_v70[0]).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_logits_sk_m32", &pl_rt_v70[1]).ok());
        CHECK(dev->get_pipeline("dsb_batch_route_nax_logits_sk_m64", &pl_rt_v70[2]).ok());
        CHECK(dev->get_pipeline("dspark_batch_topk_sk", &pl_topk_sk).ok());

        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_nax_bn64_m16", &pl_gf_v80[0]).ok());
        CHECK(dev->get_pipeline("dspark_batch_loop_gf_y_nax_bn64_m32", &pl_gf_v80[1]).ok());
        CHECK(dev->get_pipeline("dsb_batch_loop_norm_route_nax_sk_m16", &pl_fnr_v80).ok());
        CHECK(dev->get_pipeline("dspark_batch_visit_prep_pair", &pl_vp_leg).ok());
        CHECK(dev->get_pipeline("dspark_batch_visit_prep_pair_288", &pl_vp_288).ok());

        struct DsbLoopP { uint32_t B, D, S, Sd, G, q_down, q_gain, q_forget; float eps, src_eps; uint32_t pad[2]; };
        struct DsbRouteP { uint32_t B, D, E, K_top, gy13, gy2; float rsc; uint32_t pad; };
        struct DsbRouteNormP { uint32_t B, D, E, K_top, ntx, sk; float eps; uint32_t pad; };

        MetalBuffer b_pair, b_dest, b_msg, b_h, b_y0, b_ss0, b_y1, b_ss1;
        MetalBuffer b_nw[3], b_x0[3], b_x1[3], b_rw, b_rb, b_lg0, b_lg1, b_id0, b_wt0, b_id1, b_wt1;
        CHECK(dev->alloc_shared(3ULL * Rmax * K * 2ULL, 128ULL, &b_pair).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_dest).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_msg).ok());
        CHECK(dev->alloc_shared(3ULL * 12ULL * Rmax * G * sizeof(float), 128ULL, &b_h).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_y0).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * 72ULL * sizeof(float), 128ULL, &b_ss0).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_y1).ok());
        CHECK(dev->alloc_shared(3ULL * Rmax * 72ULL * sizeof(float), 128ULL, &b_ss1).ok());
        CHECK(dev->alloc_shared(uint64_t(E) * D * 2ULL, 128ULL, &b_rw).ok());
        CHECK(dev->alloc_shared(uint64_t(E) * sizeof(float), 128ULL, &b_rb).ok());
        CHECK(dev->alloc_shared(9ULL * Rmax * E * sizeof(float), 128ULL, &b_lg0).ok());
        CHECK(dev->alloc_shared(9ULL * Rmax * E * sizeof(float), 128ULL, &b_lg1).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(int32_t), 128ULL, &b_id0).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(float), 128ULL, &b_wt0).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(int32_t), 128ULL, &b_id1).ok());
        CHECK(dev->alloc_shared(uint64_t(Rmax) * Ktop * sizeof(float), 128ULL, &b_wt1).ok());

        uint32_t rng = 0x80801234u;
        auto next_f = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng >> 8) - (1 << 23)) / float(1 << 23));
        };
        for (uint32_t i = 0; i < 3u * Rmax * K; ++i)
            static_cast<uint16_t*>(b_pair.host_ptr)[i] = f32_to_bf16_u16(0.4f * next_f());
        for (uint32_t i = 0; i < 3u * Rmax * D; ++i) {
            static_cast<float*>(b_dest.host_ptr)[i] = 0.6f * next_f();
            static_cast<float*>(b_msg.host_ptr)[i]  = 0.6f * next_f();
        }
        for (uint32_t i = 0; i < E * D; ++i)
            static_cast<uint16_t*>(b_rw.host_ptr)[i] = f32_to_bf16_u16(0.05f * next_f());
        for (uint32_t e = 0; e < E; ++e)
            static_cast<float*>(b_rb.host_ptr)[e] = 0.08f * float(int((e * 37u) % E) - 64);

        MetalBuffer bd_p12[3], bd_p12s[3], bg_p12[3], bg_p12s[3], bf_p12[3], bf_p12s[3];
        auto pack_p12_buf = [&](const std::vector<uint16_t>& src, uint32_t rows, uint32_t cols,
                                MetalBuffer* out_codes, MetalBuffer* out_aux) -> int {
            const uint32_t k8 = cols / 8u;
            std::vector<uint8_t> codes(size_t(rows) * 12u * k8, 0u);
            std::vector<uint32_t> meta(rows + 1u, 0u);
            std::vector<uint32_t> side;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint16_t* row = src.data() + size_t(r) * cols;
                uint32_t max_exp = 0u;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t e = (row[c] >> 7u) & 0xFFu;
                    if (e < 255u && e > max_exp) max_exp = e;
                }
                const uint32_t b_base = (max_exp > 15u) ? (max_exp - 15u) : 0u;
                meta[r] = (b_base & 0xFFu) | (static_cast<uint32_t>(side.size()) << 8u);
                uint8_t* dst = codes.data() + size_t(r) * 12u * k8;
                auto* planeA = reinterpret_cast<uint32_t*>(dst);
                auto* planeB = reinterpret_cast<uint32_t*>(dst + 8u * k8);
                for (uint32_t ch = 0; ch < k8; ++ch) {
                    uint16_t q[8]{};
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t col = ch * 8u + i;
                        const uint16_t u   = row[col];
                        const uint32_t sgn = (u >> 15u) & 1u;
                        const uint32_t exp = (u >> 7u) & 0xFFu;
                        const uint32_t man = u & 0x7Fu;
                        if (exp >= b_base && (exp - b_base) < 16u) {
                            q[i] = uint16_t((sgn << 15u) | ((exp - b_base) << 7u) | man);
                        } else {
                            q[i] = 0u;
                            side.push_back((col << 16u) | uint32_t(u));
                        }
                    }
                    const uint32_t v0 = uint32_t(q[0]) | (uint32_t(q[1]) << 16u);
                    const uint32_t v1 = uint32_t(q[2]) | (uint32_t(q[3]) << 16u);
                    const uint32_t v2 = uint32_t(q[4]) | (uint32_t(q[5]) << 16u);
                    const uint32_t v3 = uint32_t(q[6]) | (uint32_t(q[7]) << 16u);
                    planeA[2u * ch + 0u] = (v0 & 0x87FF87FFu) | ((v3 & 0x000F000Fu) << 11u);
                    planeA[2u * ch + 1u] = (v1 & 0x87FF87FFu) | ((v3 & 0x00F000F0u) << 7u);
                    planeB[ch]           = (v2 & 0x87FF87FFu) | ((v3 & 0x07000700u) << 3u) | ((v3 & 0x80008000u) >> 1u);
                }
            }
            meta[rows] = static_cast<uint32_t>(side.size()) << 8u;
            std::vector<uint32_t> aux;
            aux.insert(aux.end(), meta.begin(), meta.end());
            aux.insert(aux.end(), side.begin(), side.end());
            CHECK(dev->alloc_shared(codes.size(), 128ULL, out_codes).ok());
            CHECK(dev->alloc_shared(aux.size() * sizeof(uint32_t), 128ULL, out_aux).ok());
            std::memcpy(out_codes->host_ptr, codes.data(), codes.size());
            std::memcpy(out_aux->host_ptr, aux.data(), aux.size() * sizeof(uint32_t));
            return 0;
        };
        for (uint32_t s = 0; s < 3u; ++s) {
            CHECK(dev->alloc_shared(uint64_t(D) * 2ULL, 128ULL, &b_nw[s]).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_x0[s]).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_x1[s]).ok());
            for (uint32_t c = 0; c < D; ++c)
                static_cast<uint16_t*>(b_nw[s].host_ptr)[c] = f32_to_bf16_u16(0.95f + 0.1f * next_f());
            std::vector<uint16_t> wd(size_t(G) * K), wg(size_t(D) * G), wf(size_t(D) * G);
            for (auto& v : wd) v = f32_to_bf16_u16(0.03f * next_f());
            for (auto& v : wg) v = f32_to_bf16_u16(0.08f * next_f());
            for (auto& v : wf) v = f32_to_bf16_u16(0.08f * next_f());
            pack_p12_buf(wd, G, K, &bd_p12[s], &bd_p12s[s]);
            pack_p12_buf(wg, D, G, &bg_p12[s], &bg_p12s[s]);
            pack_p12_buf(wf, D, G, &bf_p12[s], &bf_p12s[s]);
        }

        const BufferView db[8] = {
            b_pair.view(),
            bd_p12[0].view(), bd_p12s[0].view(),
            bd_p12[1].view(), bd_p12s[1].view(),
            bd_p12[2].view(), bd_p12s[2].view(),
            b_h.view(),
        };
        const BufferView gb0[17] = {
            b_dest.view(), b_msg.view(), b_h.view(),
            bg_p12[0].view(), bg_p12s[0].view(), bf_p12[0].view(), bf_p12s[0].view(),
            bg_p12[1].view(), bg_p12s[1].view(), bf_p12[1].view(), bf_p12s[1].view(),
            bg_p12[2].view(), bg_p12s[2].view(), bf_p12[2].view(), bf_p12s[2].view(),
            b_y0.view(), b_ss0.view(),
        };
        const BufferView gb1[17] = {
            b_dest.view(), b_msg.view(), b_h.view(),
            bg_p12[0].view(), bg_p12s[0].view(), bf_p12[0].view(), bf_p12s[0].view(),
            bg_p12[1].view(), bg_p12s[1].view(), bf_p12[1].view(), bf_p12s[1].view(),
            bg_p12[2].view(), bg_p12s[2].view(), bf_p12[2].view(), bf_p12s[2].view(),
            b_y1.view(), b_ss1.view(),
        };
        const BufferView nb0[8] = {b_y0.view(), b_ss0.view(), b_nw[0].view(), b_nw[1].view(), b_nw[2].view(), b_x0[0].view(), b_x0[1].view(), b_x0[2].view()};
        const BufferView nb1[8] = {b_y1.view(), b_ss1.view(), b_nw[0].view(), b_nw[1].view(), b_nw[2].view(), b_x1[0].view(), b_x1[1].view(), b_x1[2].view()};

        for (uint32_t R : {4u, 8u, 16u, 24u, 32u, 48u, 64u}) {
            const uint32_t mi = (R <= 16u) ? 0u : ((R <= 32u) ? 1u : 2u);
            for (uint32_t S : {1u, 3u}) {
                const uint32_t ntx1 = 36u;
                const uint32_t gz1  = (R <= 16u) ? 1u : ((R + 31u) / 32u);
                const MetalPipeline& pl_gf1 = (R <= 16u) ? pl_gf_v80[0] : pl_gf_v80[1];
                DsbLoopP lp0{R, D, S, S, G, 3u, 3u, 3u, 1e-6f, 1e-6f, {(S == 1u) ? 9u : 4u, 72u}};
                DsbLoopP lp1{R, D, S, S, G, 3u, 3u, 3u, 1e-6f, 1e-6f, {(S == 1u) ? 9u : 4u, ntx1}};
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_dn_v70[mi], 4u, S, lp0.pad[0], 128u, 1u, 1u, db, 8u, &lp0, sizeof(lp0));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_gf_v70, 72u, S, 1u, 128u, 1u, 1u, gb0, 17u, &lp0, sizeof(lp0));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb0, 8u, &lp0, sizeof(lp0));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_dn_v70[mi], 4u, S, lp1.pad[0], 128u, 1u, 1u, db, 8u, &lp1, sizeof(lp1));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_gf1, ntx1, S, gz1, 128u, 1u, 1u, gb1, 17u, &lp1, sizeof(lp1));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb1, 8u, &lp1, sizeof(lp1));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                double num = 0.0, den = 0.0;
                for (uint32_t s = 0; s < S; ++s) {
                    const auto* p0 = static_cast<const uint16_t*>(b_x0[s].host_ptr);
                    const auto* p1 = static_cast<const uint16_t*>(b_x1[s].host_ptr);
                    for (uint32_t i = 0; i < R * D; ++i) {
                        double a = bf16_u16_to_f32(p0[i]), b = bf16_u16_to_f32(p1[i]);
                        num += (a - b) * (a - b); den += a * a;
                    }
                }
                const double rel = std::sqrt(num / std::max(den, 1e-12));
                if (rel >= 1e-3) std::printf("  [V080.1 DEBUG R=%u S=%u] rel=%.6e\n", R, S, rel);
                CHECK(rel < 1e-3);

                if (S == 1u && R <= 16u) {
                    DsbRouteP rp{R, D, E, Ktop, 1u, 1u, 2.5f, 6u};
                    const BufferView rlb0[3] = {b_x1[0].view(), b_rw.view(), b_lg0.view()};
                    const BufferView tkb0[4] = {b_lg0.view(), b_rb.view(), b_id0.view(), b_wt0.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_rt_v70[0], 8u, 6u, 1u, 128u, 1u, 1u, rlb0, 3u, &rp, sizeof(rp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_topk_sk, R, 1u, 1u, 32u, 1u, 1u, tkb0, 4u, &rp, sizeof(rp));
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                    DsbRouteNormP rnp{R, D, E, Ktop, ntx1, 6u, 1e-6f, 0u};
                    const BufferView fnrb[6] = {b_y1.view(), b_ss1.view(), b_nw[0].view(), b_rw.view(), b_x1[0].view(), b_lg1.view()};
                    const BufferView tkb1[4] = {b_lg1.view(), b_rb.view(), b_id1.view(), b_wt1.view()};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_fnr_v80, 8u, 6u, 1u, 128u, 1u, 1u, fnrb, 6u, &rnp, sizeof(rnp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_topk_sk, R, 1u, 1u, 32u, 1u, 1u, tkb1, 4u, &rp, sizeof(rp));
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                    float max_lg = 0.0f;
                    const auto* l0 = static_cast<const float*>(b_lg0.host_ptr);
                    const auto* l1 = static_cast<const float*>(b_lg1.host_ptr);
                    for (uint32_t i = 0; i < R * E; ++i) max_lg = std::max(max_lg, std::fabs(l0[i] - l1[i]));
                    if (max_lg >= 1e-3f) std::printf("  [V080.1 DEBUG R=%u] max_lg=%.6e\n", R, max_lg);
                    CHECK(max_lg < 1e-3f);
                }
            }
        }
        // [V080.1b] ABBA: bn64_m32 z-tiled (R=48,64) vs v0.7.0 gf_y_sk + conv_next_mix_fast (flags|512)
        {
            MetalPipeline pl_cm_ref, pl_cm_fast;
            CHECK(dev->get_pipeline("dspark_batch_conv_next_mix_fused", &pl_cm_ref).ok());
            CHECK(dev->get_pipeline("dspark_batch_conv_next_mix_fast", &pl_cm_fast).ok());

            for (uint32_t R : {48u, 64u}) {
                for (uint32_t S : {1u, 3u}) {
                    DsbLoopP lp_ref{R, D, S, S, G, 3u, 3u, 3u, 1e-6f, 1e-6f, {(S == 1u) ? 9u : 4u, 72u}};
                    DsbLoopP lp_z2 {R, D, S, S, G, 3u, 3u, 3u, 1e-6f, 1e-6f, {(S == 1u) ? 9u : 4u, 36u}};
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_dn_v70[2], 4u, S, lp_ref.pad[0], 128u, 1u, 1u, db, 8u, &lp_ref, sizeof(lp_ref));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_gf_v70, 72u, S, 1u, 128u, 1u, 1u, gb0, 17u, &lp_ref, sizeof(lp_ref));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb0, 8u, &lp_ref, sizeof(lp_ref));
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_dn_v70[2], 4u, S, lp_z2.pad[0], 128u, 1u, 1u, db, 8u, &lp_z2, sizeof(lp_z2));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_gf_v80[1], 36u, S, 2u, 128u, 1u, 1u, gb1, 17u, &lp_z2, sizeof(lp_z2));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb1, 8u, &lp_z2, sizeof(lp_z2));
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                    double num = 0.0, den = 0.0;
                    for (uint32_t s = 0; s < S; ++s) {
                        const auto* p0 = static_cast<const uint16_t*>(b_x0[s].host_ptr);
                        const auto* p1 = static_cast<const uint16_t*>(b_x1[s].host_ptr);
                        for (uint32_t i = 0; i < R * D; ++i) {
                            double a = bf16_u16_to_f32(p0[i]), b = bf16_u16_to_f32(p1[i]);
                            num += (a - b) * (a - b); den += a * a;
                        }
                    }
                    const double rel = std::sqrt(num / std::max(den, 1e-12));
                    CHECK(rel < 1e-3);
                    auto [ta, tb] = abba(
                        [&]() -> double {
                            CHECK(stream->begin_frame().ok());
                            for (int r = 0; r < 24; ++r) {
                                stream->dispatch_threadgroups(pl_gf_v70, 72u, S, 1u, 128u, 1u, 1u, gb0, 17u, &lp_ref, sizeof(lp_ref));
                                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                                stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb0, 8u, &lp_ref, sizeof(lp_ref));
                                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                            return stream->last_gpu_duration_us();
                        },
                        [&]() -> double {
                            CHECK(stream->begin_frame().ok());
                            for (int r = 0; r < 24; ++r) {
                                stream->dispatch_threadgroups(pl_gf_v80[1], 36u, S, 2u, 128u, 1u, 1u, gb1, 17u, &lp_z2, sizeof(lp_z2));
                                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                                stream->dispatch_threadgroups(pl_nm_288, R, S, 1u, 288u, 1u, 1u, nb1, 8u, &lp_z2, sizeof(lp_z2));
                                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                            return stream->last_gpu_duration_us();
                        });
                    std::printf("  [V080.1b gf_z2 R=%2u S=%u] v070_sk+nm=%.1f us vs bn64_z2+nm=%.1f us (%.2fx) rel=%.2e\n",
                                R, S, ta, tb, ta / std::max(tb, 1e-6), rel);
                }
            }

            // Benchmark conv_next_mix_fast (flags|512) vs conv_next_mix_fused at R=64 (Q=1 looped)
            struct DsbVisitP {
                uint32_t pos[64];
                uint32_t B, D, N_blocks, Rr, flags, Q, next_nb;
                float cscale, eps, src_eps;
                uint32_t sbits[8], lbits[8];
            };
            MetalBuffer b_moe, b_scw, b_att, b_blk, b_prt, b_nq, b_rng, b_pair2;
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_moe).ok());
            CHECK(dev->alloc_shared(4ULL * D * 2ULL, 128ULL, &b_scw).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_att).ok());
            CHECK(dev->alloc_shared(4ULL * Rmax * D * 2ULL, 128ULL, &b_blk).ok());
            CHECK(dev->alloc_shared(uint64_t(Rmax) * D * 2ULL, 128ULL, &b_prt).ok());
            CHECK(dev->alloc_shared(3ULL * D * sizeof(float), 128ULL, &b_nq).ok());
            CHECK(dev->alloc_shared(20ULL * D * 2ULL, 128ULL, &b_rng).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * K * 2ULL, 128ULL, &b_pair2).ok());
            std::memset(b_moe.host_ptr, 0, b_moe.size);
            std::memset(b_scw.host_ptr, 0, b_scw.size);
            std::memset(b_att.host_ptr, 0, b_att.size);
            std::memset(b_blk.host_ptr, 0, b_blk.size);
            std::memset(b_prt.host_ptr, 0, b_prt.size);
            std::memset(b_nq.host_ptr, 0, b_nq.size);
            std::memset(b_rng.host_ptr, 0, b_rng.size);
            for (uint32_t i = 0; i < Rmax * D; ++i) {
                static_cast<uint16_t*>(b_moe.host_ptr)[i] = f32_to_bf16_u16(0.2f * next_f());
                static_cast<uint16_t*>(b_att.host_ptr)[i] = f32_to_bf16_u16(0.2f * next_f());
                static_cast<uint16_t*>(b_prt.host_ptr)[i] = f32_to_bf16_u16(0.3f * next_f());
            }
            for (uint32_t i = 0; i < 4u * D; ++i)
                static_cast<uint16_t*>(b_scw.host_ptr)[i] = f32_to_bf16_u16(0.1f * next_f());
            for (uint32_t i = 0; i < 3u * D; ++i)
                static_cast<float*>(b_nq.host_ptr)[i] = 0.2f * next_f();

            BufferView cmb_a[28], cmb_b[28];
            cmb_a[0] = b_moe.view(); cmb_a[1] = b_scw.view(); cmb_a[2] = b_att.view();
            cmb_a[3] = b_blk.view(); cmb_a[4] = b_prt.view(); cmb_a[5] = b_nq.view();
            cmb_a[6] = b_msg.view(); cmb_a[7] = b_dest.view(); cmb_a[8] = b_pair.view();
            cmb_a[9] = b_x0[0].view(); cmb_a[10] = b_x0[1].view(); cmb_a[11] = b_x0[2].view();
            for (int k = 0; k < 16; ++k) cmb_a[12 + k] = b_rng.view();
            for (int k = 0; k < 28; ++k) cmb_b[k] = cmb_a[k];
            cmb_b[8] = b_pair2.view();

            const uint32_t R = 64u;
            DsbVisitP vp{};
            for (uint32_t i = 0; i < R; ++i) vp.pos[i] = 100u + (i & 3u);
            vp.B = R; vp.D = D; vp.N_blocks = 2u; vp.Rr = 20u;
            vp.flags = 128u; vp.Q = 1u; vp.next_nb = 2u;
            vp.cscale = 0.4472135955f; vp.eps = 1e-6f; vp.src_eps = 1e-6f;
            DsbVisitP vp_skip = vp; vp_skip.flags |= 512u;
            auto [t_ref, t_fast] = abba(
                [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    for (int r = 0; r < 24; ++r) {
                        stream->dispatch_threadgroups(pl_cm_ref, R, 1u, 1u, 288u, 1u, 1u, cmb_a, 28u, &vp, sizeof(vp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                },
                [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    for (int r = 0; r < 24; ++r) {
                        stream->dispatch_threadgroups(pl_cm_fast, R, 1u, 1u, 288u, 1u, 1u, cmb_b, 28u, &vp_skip, sizeof(vp_skip));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                });
            std::printf("  [V080.1b conv_mix_looped_Q1 R=64] fused=%.1f us vs fast512=%.1f us (%.2fx)\n",
                        t_ref, t_fast, t_ref / std::max(t_fast, 1e-6));

            // Exactness check of visit_prep_pair_288 vs visit_prep_pair (Q=1 and Q=3, N_blocks=1..3, R=4,16,42)
            struct DsbVpP { uint32_t B, D, N_blocks, Q; float src_eps; uint32_t pad[3]; };
            MetalBuffer b_d0, b_d1;
            CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_d0).ok());
            CHECK(dev->alloc_shared(3ULL * Rmax * D * sizeof(float), 128ULL, &b_d1).ok());
            for (uint32_t Rvp : {4u, 16u, 42u}) {
                for (uint32_t Qvp : {1u, 3u}) {
                    for (uint32_t nb : {1u, 2u, 3u}) {
                        DsbVpP vpp{Rvp, D, nb, Qvp, 1e-6f, {0u, 0u, 0u}};
                        const BufferView vpb0[6] = {b_blk.view(), b_prt.view(), b_nq.view(), b_msg.view(), b_d0.view(), b_pair.view()};
                        const BufferView vpb1[6] = {b_blk.view(), b_prt.view(), b_nq.view(), b_msg.view(), b_d1.view(), b_pair2.view()};
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_vp_leg, Rvp, 1u, 1u, 256u, 1u, 1u, vpb0, 6u, &vpp, sizeof(vpp));
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_vp_288, Rvp, 1u, 1u, 288u, 1u, 1u, vpb1, 6u, &vpp, sizeof(vpp));
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        double n_d = 0.0, d_d = 0.0, n_p = 0.0, d_p = 0.0;
                        for (uint32_t i = 0; i < Qvp * Rvp * D; ++i) {
                            double a = static_cast<const float*>(b_d0.host_ptr)[i];
                            double b = static_cast<const float*>(b_d1.host_ptr)[i];
                            n_d += (a - b) * (a - b); d_d += a * a;
                        }
                        for (uint32_t i = 0; i < 3u * Rvp * K; ++i) {
                            double a = bf16_u16_to_f32(static_cast<const uint16_t*>(b_pair.host_ptr)[i]);
                            double b = bf16_u16_to_f32(static_cast<const uint16_t*>(b_pair2.host_ptr)[i]);
                            n_p += (a - b) * (a - b); d_p += a * a;
                        }
                        const double rd = std::sqrt(n_d / std::max(d_d, 1e-12));
                        const double rp = std::sqrt(n_p / std::max(d_p, 1e-12));
                        if (rd >= 1e-5 || rp >= 1e-4) {
                            std::printf("  [V080.1b VP288 FAIL R=%u Q=%u nb=%u] rd=%.3e rp=%.3e\n", Rvp, Qvp, nb, rd, rp);
                        }
                        CHECK(rd < 1e-5 && rp < 1e-4);
                    }
                }
            }

            // Exactness check of bn64_m{16,32} (z=1..2) on BF16 (q=0) & FP8 (q=4) with Sd=1 and Sd=3!
            MetalBuffer b_wbf_d[3], b_wbf_g[3], b_wbf_f[3], b_wfp8_d[3], b_wfp8_g[3], b_wfp8_f[3], b_sc_d[3], b_sc_g[3], b_sc_f[3];
            for (uint32_t s = 0; s < 3u; ++s) {
                CHECK(dev->alloc_shared(uint64_t(G) * K * 2ULL, 128ULL, &b_wbf_d[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &b_wbf_g[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G * 2ULL, 128ULL, &b_wbf_f[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(G) * K, 128ULL, &b_wfp8_d[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G, 128ULL, &b_wfp8_g[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * G, 128ULL, &b_wfp8_f[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(G) * 4ULL, 128ULL, &b_sc_d[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * 4ULL, 128ULL, &b_sc_g[s]).ok());
                CHECK(dev->alloc_shared(uint64_t(D) * 4ULL, 128ULL, &b_sc_f[s]).ok());
                for (uint32_t i = 0; i < G * K; ++i) {
                    static_cast<uint16_t*>(b_wbf_d[s].host_ptr)[i] = f32_to_bf16_u16(0.03f * next_f());
                    static_cast<uint8_t*>(b_wfp8_d[s].host_ptr)[i] = uint8_t(((i * 17u + s * 5u) & 0x7Eu) | ((i & 1u) ? 0x80u : 0x00u));
                }
                for (uint32_t i = 0; i < D * G; ++i) {
                    static_cast<uint16_t*>(b_wbf_g[s].host_ptr)[i] = f32_to_bf16_u16(0.08f * next_f());
                    static_cast<uint16_t*>(b_wbf_f[s].host_ptr)[i] = f32_to_bf16_u16(0.08f * next_f());
                    static_cast<uint8_t*>(b_wfp8_g[s].host_ptr)[i] = uint8_t(((i * 13u + s * 7u) & 0x7Eu) | ((i & 1u) ? 0x80u : 0x00u));
                    static_cast<uint8_t*>(b_wfp8_f[s].host_ptr)[i] = uint8_t(((i * 19u + s * 11u) & 0x7Eu) | ((i & 1u) ? 0x80u : 0x00u));
                }
                for (uint32_t i = 0; i < G; ++i) static_cast<float*>(b_sc_d[s].host_ptr)[i] = 0.0005f;
                for (uint32_t i = 0; i < D; ++i) {
                    static_cast<float*>(b_sc_g[s].host_ptr)[i] = 0.0008f;
                    static_cast<float*>(b_sc_f[s].host_ptr)[i] = 0.0008f;
                }
            }
            for (uint32_t qk : {0u, 4u}) {
                const BufferView dbq[8] = {
                    b_pair.view(),
                    (qk == 0u ? b_wbf_d[0] : b_wfp8_d[0]).view(), b_sc_d[0].view(),
                    (qk == 0u ? b_wbf_d[1] : b_wfp8_d[1]).view(), b_sc_d[1].view(),
                    (qk == 0u ? b_wbf_d[2] : b_wfp8_d[2]).view(), b_sc_d[2].view(),
                    b_h.view(),
                };
                const BufferView gbq0[17] = {
                    b_dest.view(), b_msg.view(), b_h.view(),
                    (qk == 0u ? b_wbf_g[0] : b_wfp8_g[0]).view(), b_sc_g[0].view(), (qk == 0u ? b_wbf_f[0] : b_wfp8_f[0]).view(), b_sc_f[0].view(),
                    (qk == 0u ? b_wbf_g[1] : b_wfp8_g[1]).view(), b_sc_g[1].view(), (qk == 0u ? b_wbf_f[1] : b_wfp8_f[1]).view(), b_sc_f[1].view(),
                    (qk == 0u ? b_wbf_g[2] : b_wfp8_g[2]).view(), b_sc_g[2].view(), (qk == 0u ? b_wbf_f[2] : b_wfp8_f[2]).view(), b_sc_f[2].view(),
                    b_y0.view(), b_ss0.view(),
                };
                const BufferView gbq1[17] = {
                    b_dest.view(), b_msg.view(), b_h.view(),
                    (qk == 0u ? b_wbf_g[0] : b_wfp8_g[0]).view(), b_sc_g[0].view(), (qk == 0u ? b_wbf_f[0] : b_wfp8_f[0]).view(), b_sc_f[0].view(),
                    (qk == 0u ? b_wbf_g[1] : b_wfp8_g[1]).view(), b_sc_g[1].view(), (qk == 0u ? b_wbf_f[1] : b_wfp8_f[1]).view(), b_sc_f[1].view(),
                    (qk == 0u ? b_wbf_g[2] : b_wfp8_g[2]).view(), b_sc_g[2].view(), (qk == 0u ? b_wbf_f[2] : b_wfp8_f[2]).view(), b_sc_f[2].view(),
                    b_y1.view(), b_ss1.view(),
                };
                for (uint32_t Rq : {9u, 26u, 42u, 64u}) {
                    const uint32_t mi = (Rq <= 16u) ? 0u : ((Rq <= 32u) ? 1u : 2u);
                    const uint32_t gz1 = (Rq <= 16u) ? 1u : ((Rq + 31u) / 32u);
                    const MetalPipeline& pl_gf1 = (Rq <= 16u) ? pl_gf_v80[0] : pl_gf_v80[1];
                    for (uint32_t S : {1u, 3u}) {
                        const uint32_t Sd = (S == 3u && Rq == 26u) ? 1u : S;
                        if (Sd == 1u && S == 3u) {
                            // Copy dest half of pair[0] into pair[1..2] as conv_next_mix does
                            for (uint32_t s = 1u; s < 3u; ++s)
                                for (uint32_t r = 0u; r < Rq; ++r)
                                    std::memcpy(static_cast<uint16_t*>(b_pair.host_ptr) + (size_t(s) * Rq + r) * K,
                                                static_cast<uint16_t*>(b_pair.host_ptr) + size_t(r) * K, D * 2u);
                        }
                        DsbLoopP lp0{Rq, D, S, Sd, G, qk, qk, qk, 1e-6f, 1e-6f, {(S == 1u) ? 9u : 4u, 72u}};
                        DsbLoopP lp1{Rq, D, S, Sd, G, qk, qk, qk, 1e-6f, 1e-6f, {(S == 1u) ? 9u : 4u, 36u}};
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_dn_v70[mi], 4u, S, lp0.pad[0], 128u, 1u, 1u, dbq, 8u, &lp0, sizeof(lp0));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_gf_v70, 72u, S, 1u, 128u, 1u, 1u, gbq0, 17u, &lp0, sizeof(lp0));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_nm_288, Rq, S, 1u, 288u, 1u, 1u, nb0, 8u, &lp0, sizeof(lp0));
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_dn_v70[mi], 4u, S, lp1.pad[0], 128u, 1u, 1u, dbq, 8u, &lp1, sizeof(lp1));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_gf1, 36u, S, gz1, 128u, 1u, 1u, gbq1, 17u, &lp1, sizeof(lp1));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_nm_288, Rq, S, 1u, 288u, 1u, 1u, nb1, 8u, &lp1, sizeof(lp1));
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        double num = 0.0, den = 0.0;
                        for (uint32_t s = 0; s < S; ++s) {
                            const auto* p0 = static_cast<const uint16_t*>(b_x0[s].host_ptr);
                            const auto* p1 = static_cast<const uint16_t*>(b_x1[s].host_ptr);
                            for (uint32_t i = 0; i < Rq * D; ++i) {
                                double a = bf16_u16_to_f32(p0[i]), b = bf16_u16_to_f32(p1[i]);
                                num += (a - b) * (a - b); den += a * a;
                            }
                        }
                        const double rel = std::sqrt(num / std::max(den, 1e-12));
                        if (rel >= 1e-3) {
                            std::printf("  [V080.1b QK=%u R=%u S=%u Sd=%u FAIL] rel=%.4e\n", qk, Rq, S, Sd, rel);
                        }
                        CHECK(rel < 1e-3);
                    }
                }
            }
            std::printf("  [V080.1b] visit_prep_288 (0-diff) & bn64_z2 BF16/FP8 (R=9,26,42,64) ALL EXACT!\n");
        }
        std::printf("[PASS] [V080.1] Batch LoopBlend F32 (gf_y_bn64 z=1..2) & Fused Norm+Route m16 exact (rel < 1e-3)\n");
    }

    // [V080.2] DFlash2 Pure-FP16 Fused Body + 1-Pass Q32 Attn + 2-Disp Ingest + Fused Top16+CandSelect
    {
        auto f32_to_fp16_u16 = [](float f) -> uint16_t {
            uint32_t u = 0; std::memcpy(&u, &f, 4);
            const uint32_t sign = (u >> 16) & 0x8000u;
            int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x7FFFFFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
        };
        auto fp16_u16_to_f32 = [](uint16_t h) -> float {
            const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
            const uint32_t exp  = (h >> 10) & 0x1Fu;
            const uint32_t mant = h & 0x3FFu;
            uint32_t u = 0;
            if (exp == 0u) {
                if (mant == 0u) u = sign;
                else {
                    float f = std::ldexp(float(mant), -24);
                    return (sign != 0u) ? -f : f;
                }
            } else if (exp == 31u) {
                u = sign | 0x7F800000u | (mant << 13);
            } else {
                u = sign | ((exp + 112u) << 23) | (mant << 13);
            }
            float f = 0.0f; std::memcpy(&f, &u, 4); return f;
        };
        auto ceil_u = [](uint32_t a, uint32_t b) { return (a + b - 1u) / b; };
        auto rel_l2_bf_vs_h = [&](const uint16_t* bf, const uint16_t* hp, size_t n) -> double {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double a = bf16_u16_to_f32(bf[i]), b = fp16_u16_to_f32(hp[i]);
                num += (a - b) * (a - b); den += a * a;
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };
        auto rel_l2_bf = [&](const uint16_t* a, const uint16_t* b, size_t n) -> double {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                num += (fa - fb) * (fa - fb); den += fa * fa;
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };
        auto fill_nvfp4 = [](uint8_t* w, uint8_t* sc, uint32_t N, uint32_t K, uint32_t seed) {
            uint32_t s = seed;
            auto nxt = [&]() -> uint32_t { s = s * 1664525u + 1013904223u; return s; };
            for (size_t i = 0; i < size_t(N) * (K / 2u); ++i) {
                const uint32_t r = nxt();
                w[i] = uint8_t(((r >> 4) & 0xF0u) | (r & 0x0Fu));
            }
            for (size_t i = 0; i < size_t(N) * (K / 16u); ++i) {
                const uint32_t r = nxt();
                sc[i] = uint8_t(((4u + (r % 5u)) << 3) | ((r >> 8) & 7u));
            }
        };

        constexpr uint32_t H = 2304u, Q = 4096u, KV = 1024u, N_QKV = 6144u, I = 6912u;
        constexpr uint32_t nQ = 32u, nKV = 8u, hd = 128u, Gdf = 144u, N_KP = 576u, V = 32768u;
        constexpr uint32_t ring_cap = 2112u;
        constexpr float kEps = 1e-6f, kTheta = 10000.0f;

        struct BlockInP { uint32_t H, M, sl, eps_bits; };
        struct KpP { uint32_t M, H, G, K_conv, seq_len, has_scales, pad0, pad1; };
        struct NvP { uint32_t M, N, K, seg0_n, seg1_n, out_f32, row_offset_w, pad0; float sc2_0, sc2_1, sc2_2, pad1; };
        struct BatchRopeP { uint32_t T, nq, nkv, hd, rc, bc, l, pad0; float eps, theta; uint32_t pos0[16]; };
        struct QkvRopeNvP { uint32_t T, H, nq, nkv, hd, rc, bc, l; float eps, theta, scq, sck, scv; uint32_t p0, p1, p2; uint32_t pos0[16]; };
        struct BatchAttnP { uint32_t T, nq, nkv, hd, rc, win, max_sp, bc, l; float scale; uint32_t pos0[16], vlo[16], nsp[16]; };
        struct PcnP { uint32_t M, H, K, has_scales, sc_stride, group_shift, G, K_conv, seq_len, pack_k; float eps; uint32_t pad0; };
        struct CatFcP { uint32_t M, N, H, is_gather; uint32_t src_row[64]; };
        struct NormP { uint32_t num_rows, dim, src_off; float eps; uint32_t seq_stride, pack_k, pad0, pad1; };
        struct Wkv5P { uint32_t chunk, pos0, nkv, hd, rc, nl_flags; float eps, theta; };
        struct Ing5Nv { uint32_t chunk, H, nkv, hd, rc, nl; float eps, theta; float kv_sc2[10]; uint32_t slot_idx[64], pos[64]; };
        struct Top16P { uint32_t V, num_rows, num_chunks, row_stride; };
        struct SelBP {
            uint32_t K_draft, top_k, rank, batch_count, out_stride; int32_t eos_token_id;
            uint32_t ignore_eos_mask, min_draft_k, vocab_cb; float softcap, step_tau, cum_cut;
            uint32_t anchor_pos[16]; float stream_temp[16]; uint32_t seed_lo[16], seed_hi[16];
        };
        struct Top16CandP {
            uint32_t vocab_size, num_rows, num_chunks, row_stride;
            uint32_t K_draft, top_k, rank, batch_count, out_stride; int32_t eos_token_id;
            uint32_t ignore_eos_mask, min_draft_k, vocab_cb, write_cand_probs;
            float softcap, step_tau, cum_cut; uint32_t pad0;
            uint32_t anchor_pos[16]; float stream_temp[16]; uint32_t seed_lo[16], seed_hi[16];
        };

        uint32_t eps_bits = 0u; std::memcpy(&eps_bits, &kEps, 4);

        // 2a+2b: build_block_ln1_kp0_h{16,64} & ln_kp_int8_{direct16,msplit64}_half
        {
            MetalPipeline pl_bn, pl_bld_old, pl_bld_h16;
            MetalPipeline pl_kp_old16, pl_kp_old256, pl_kp_h16;
            CHECK(dev->get_pipeline("dflash_build_block_and_ln1_bf16", &pl_bn).ok());
            CHECK(dev->get_pipeline("dflash_build_block_ln1_kp0_int8", &pl_bld_old).ok());
            CHECK(dev->get_pipeline("dflash_build_block_ln1_kp0_int8_h16", &pl_bld_h16).ok());
            CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_direct16", &pl_kp_old16).ok());
            CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_bk256", &pl_kp_old256).ok());
            CHECK(dev->get_pipeline("dflash_ln_kp_dyn_conv_int8_direct16_half", &pl_kp_h16).ok());

            MetalBuffer banc, bmask, bln, bkpw, bkpsc, bbk, bx0, bx1, bn, bss, bdyn0, bdyn1, bc0, bc1;
            CHECK(dev->alloc_shared(16ULL * H * 2ULL, 128ULL, &banc).ok());
            CHECK(dev->alloc_shared(H * 2ULL, 128ULL, &bmask).ok());
            CHECK(dev->alloc_shared(H * 2ULL, 128ULL, &bln).ok());
            CHECK(dev->alloc_shared(uint64_t(N_KP) * H, 128ULL, &bkpw).ok());
            CHECK(dev->alloc_shared(uint64_t(N_KP) * 4ULL, 128ULL, &bkpsc).ok());
            CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &bbk).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx0).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx1).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bn).ok());
            CHECK(dev->alloc_shared(64ULL * 144ULL * 4ULL, 128ULL, &bss).ok());
            CHECK(dev->alloc_shared(64ULL * N_KP * 2ULL, 128ULL, &bdyn0).ok());
            CHECK(dev->alloc_shared(64ULL * N_KP * 2ULL, 128ULL, &bdyn1).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bc0).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bc1).ok());

            for (size_t i = 0; i < 16u * H; ++i)
                static_cast<uint16_t*>(banc.host_ptr)[i] = f32_to_bf16_u16(0.25f * std::sin(0.017f * float(i)));
            for (size_t i = 0; i < H; ++i) {
                static_cast<uint16_t*>(bmask.host_ptr)[i] = f32_to_bf16_u16(0.22f * std::cos(0.013f * float(i)));
                static_cast<uint16_t*>(bln.host_ptr)[i]   = f32_to_bf16_u16(0.9f + 0.2f * std::sin(0.03f * float(i)));
            }
            for (size_t i = 0; i < size_t(N_KP) * H; ++i)
                static_cast<int8_t*>(bkpw.host_ptr)[i] = static_cast<int8_t>(int((i * 19u + 7u) % 127u) - 63);
            for (uint32_t i = 0; i < N_KP; ++i)
                static_cast<float*>(bkpsc.host_ptr)[i] = 0.004f * float(1u + (i % 5u));
            for (size_t i = 0; i < 4u * H; ++i)
                static_cast<uint16_t*>(bbk.host_ptr)[i] = f32_to_bf16_u16(0.15f * std::sin(0.011f * float(i)));

            for (std::pair<uint32_t, uint32_t> bt : std::array<std::pair<uint32_t, uint32_t>, 3>{{{1u, 8u}, {4u, 6u}, {16u, 4u}}}) {
                const uint32_t B = bt.first, T = bt.second, M = B * T;
                const uint32_t sl = (B > 1u) ? T : 0u;
                BlockInP bp{H, M, sl, eps_bits};
                KpP kcp_ref{M, H, Gdf, 2u, sl, 1u, 0u, eps_bits};
                const BufferView bnb[5] = {banc.view(), bmask.view(), bln.view(), bx0.view(), bn.view()};
                const BufferView kpb0[8] = {bn.view(), bss.view(), bln.view(), bkpw.view(), bkpsc.view(), bbk.view(), bdyn0.view(), bc0.view()};
                const BufferView bldb[9] = {banc.view(), bmask.view(), bln.view(), bkpw.view(), bkpsc.view(), bbk.view(), bdyn1.view(), bc1.view(), bx1.view()};

                // Reference: build_and_norm + ln_kp_direct16 (n_ss=0)
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_bn, M, 1u, 1u, 256u, 1u, 1u, bnb, 5u, &bp, sizeof(bp));
                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                stream->dispatch_threadgroups(pl_kp_old16, ceil_u(Gdf, 4u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, kpb0, 8u, &kcp_ref, sizeof(kcp_ref));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                const uint32_t gy_bh = ceil_u(M, 16u);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_bld_h16, ceil_u(Gdf, 4u), gy_bh, 1u, 128u, 1u, 1u, bldb, 9u, &kcp_ref, sizeof(kcp_ref));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                CHECK(std::memcmp(bx0.host_ptr, bx1.host_ptr, size_t(M) * H * 2u) == 0);
                const double rel_c = rel_l2_bf_vs_h(static_cast<const uint16_t*>(bc0.host_ptr),
                                                    static_cast<const uint16_t*>(bc1.host_ptr), size_t(M) * H);
                CHECK(rel_c < 3e-3);

                // Compute ss_ws for bx0 (n_ss = 144) and test ln_kp_direct16_half (gy = ceil(M/16)) vs old
                auto* pss = static_cast<float*>(bss.host_ptr);
                const auto* px0 = static_cast<const uint16_t*>(bx0.host_ptr);
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t t = 0; t < 144u; ++t) {
                        float ss = 0.0f;
                        for (uint32_t j = 0; j < 16u; ++j) { float v = bf16_u16_to_f32(px0[r * H + t * 16u + j]); ss += v * v; }
                        pss[r * 144u + t] = ss;
                    }
                }
                KpP kcp_ss{M, H, Gdf, 2u, sl, 1u, (144u << 8u), eps_bits};
                const BufferView kpb_r[8] = {bx0.view(), bss.view(), bln.view(), bkpw.view(), bkpsc.view(), bbk.view(), bdyn0.view(), bc0.view()};
                const BufferView kpb_n[8] = {bx0.view(), bss.view(), bln.view(), bkpw.view(), bkpsc.view(), bbk.view(), bdyn1.view(), bc1.view()};
                const MetalPipeline& pl_ko = (M <= 32u) ? pl_kp_old16 : pl_kp_old256;

                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_ko, ceil_u(Gdf, 4u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, kpb_r, 8u, &kcp_ss, sizeof(kcp_ss));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_kp_h16, ceil_u(Gdf, 4u), gy_bh, 1u, 128u, 1u, 1u, kpb_n, 8u, &kcp_ss, sizeof(kcp_ss));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                const double rel_kp = rel_l2_bf_vs_h(static_cast<const uint16_t*>(bc0.host_ptr),
                                                     static_cast<const uint16_t*>(bc1.host_ptr), size_t(M) * H);
                CHECK(rel_kp < 3e-3);

                auto [ba, bb] = abba(
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 5; ++k) {
                            if (M <= 16u) {
                                stream->dispatch_threadgroups(pl_bld_old, ceil_u(Gdf, 4u), 1u, 1u, 128u, 1u, 1u, bldb, 9u, &kcp_ref, sizeof(kcp_ref));
                            } else {
                                stream->dispatch_threadgroups(pl_bn, M, 1u, 1u, 256u, 1u, 1u, bnb, 5u, &bp, sizeof(bp));
                                stream->stage_barrier(StageBarrier::DispatchToDispatch);
                                stream->dispatch_threadgroups(pl_ko, ceil_u(Gdf, 4u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, kpb0, 8u, &kcp_ref, sizeof(kcp_ref));
                            }
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us() / 5.0;
                    },
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 5; ++k) {
                            stream->dispatch_threadgroups(pl_bld_h16, ceil_u(Gdf, 4u), gy_bh, 1u, 128u, 1u, 1u, bldb, 9u, &kcp_ref, sizeof(kcp_ref));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us() / 5.0;
                    });
                auto [ka, kb] = abba(
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 10; ++k) {
                            stream->dispatch_threadgroups(pl_ko, ceil_u(Gdf, 4u), ceil_u(M, 16u), 1u, 128u, 1u, 1u, kpb_r, 8u, &kcp_ss, sizeof(kcp_ss));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    },
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 10; ++k) {
                            stream->dispatch_threadgroups(pl_kp_h16, ceil_u(Gdf, 4u), gy_bh, 1u, 128u, 1u, 1u, kpb_n, 8u, &kcp_ss, sizeof(kcp_ss));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    });
                std::printf("  [V080.2a/b M=%2u] build_kp: %.1f->%.1fus (%.2fx, rel=%.2e) | 10x ln_kp: %.1f->%.1fus (%.2fx, rel=%.2e)\n",
                            M, ba, bb, ba / bb, rel_c, ka, kb, ka / kb, rel_kp);
            }
        }

        // 2c: Pure-FP16 QKV + RoPE (`h16/h64 + rope` vs `v0.7.0 bf16 + rope`)
        {
            MetalPipeline pl_lin_bf, pl_lin_ms64, pl_lin_h16, pl_lin_h64, pl_rope;
            CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4", &pl_lin_bf).ok());
            CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_msplit64", &pl_lin_ms64).ok());
            CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_h16", &pl_lin_h16).ok());
            CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4_h64", &pl_lin_h64).ok());
            CHECK(dev->get_pipeline("dflash_qk_rope_write_ring_batch", &pl_rope).ok());

            MetalBuffer bx_bf, bx_h, bw, bsc, bqn, bkn, bqkv, bq_ref, bq_new;
            MetalBuffer sl_ref[16], sl_new[16];
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx_bf).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx_h).ok());
            CHECK(dev->alloc_shared(uint64_t(N_QKV) * (H / 2u), 128ULL, &bw).ok());
            CHECK(dev->alloc_shared(uint64_t(N_QKV) * (H / 16u), 128ULL, &bsc).ok());
            CHECK(dev->alloc_shared(hd * 2ULL, 128ULL, &bqn).ok());
            CHECK(dev->alloc_shared(hd * 2ULL, 128ULL, &bkn).ok());
            CHECK(dev->alloc_shared(64ULL * N_QKV * 2ULL, 128ULL, &bqkv).ok());
            CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bq_ref).ok());
            CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bq_new).ok());
            const uint64_t sb_bytes = 2ULL * ring_cap * KV * 2ULL;
            for (uint32_t b = 0; b < 16u; ++b) {
                CHECK(dev->alloc_shared(sb_bytes, 128ULL, &sl_ref[b]).ok());
                CHECK(dev->alloc_shared(sb_bytes, 128ULL, &sl_new[b]).ok());
            }
            for (size_t i = 0; i < 64u * H; ++i) {
                const float v = 0.06f * float(int((i * 7u + 3u) % 19u) - 9);
                static_cast<uint16_t*>(bx_bf.host_ptr)[i] = f32_to_bf16_u16(v);
                static_cast<uint16_t*>(bx_h.host_ptr)[i]  = f32_to_fp16_u16(v);
            }
            fill_nvfp4(static_cast<uint8_t*>(bw.host_ptr), static_cast<uint8_t*>(bsc.host_ptr), N_QKV, H, 801u);
            for (uint32_t i = 0; i < hd; ++i) {
                static_cast<uint16_t*>(bqn.host_ptr)[i] = f32_to_bf16_u16(0.95f + 0.01f * float(i % 13u));
                static_cast<uint16_t*>(bkn.host_ptr)[i] = f32_to_bf16_u16(1.02f - 0.01f * float(i % 11u));
            }
            for (std::pair<uint32_t, uint32_t> bt : std::array<std::pair<uint32_t, uint32_t>, 3>{{{1u, 8u}, {4u, 6u}, {16u, 4u}}}) {
                const uint32_t B = bt.first, T = bt.second, M = B * T;
                NvP np{M, N_QKV, H, Q, Q + KV, 0u, 0u, 0u, 0.017f, 0.019f, 0.021f, 0.0f};
                BatchRopeP rp{T, nQ, nKV, hd, ring_cap, B, 0u, 0u, kEps, kTheta, {}};
                for (uint32_t b = 0; b < B; ++b) rp.pos0[b] = 100u + b * 17u;
                BufferView blin_bf[4] = {bx_bf.view(), bw.view(), bsc.view(), bqkv.view()};
                BufferView blin_h[4]  = {bx_h.view(),  bw.view(), bsc.view(), bqkv.view()};
                BufferView brope_r[20], brope_n[20];
                brope_r[0] = bqkv.view(); brope_r[1] = bqn.view(); brope_r[2] = bkn.view(); brope_r[3] = bq_ref.view();
                brope_n[0] = bqkv.view(); brope_n[1] = bqn.view(); brope_n[2] = bkn.view(); brope_n[3] = bq_new.view();
                for (uint32_t b = 0; b < 16u; ++b) { brope_r[4u + b] = sl_ref[b].view(); brope_n[4u + b] = sl_new[b].view(); }
                const bool use_64 = (M > 32u);
                auto run_o = [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    for (int k = 0; k < 5; ++k) {
                        stream->dispatch_threadgroups(use_64 ? pl_lin_ms64 : pl_lin_bf, ceil_u(N_QKV, 32u), use_64 ? ceil_u(M, 64u) : ceil_u(M, 16u), 1u, 128u, 1u, 1u, blin_bf, 4u, &np, sizeof(np));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_rope, nQ + 2u * nKV, T, B, hd, 1u, 1u, brope_r, 20u, &rp, sizeof(rp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };
                auto run_n = [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    for (int k = 0; k < 5; ++k) {
                        stream->dispatch_threadgroups(use_64 ? pl_lin_h64 : pl_lin_h16, ceil_u(N_QKV, 32u), use_64 ? ceil_u(M, 64u) : ceil_u(M, 16u), 1u, 128u, 1u, 1u, blin_h, 4u, &np, sizeof(np));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_rope, nQ + 2u * nKV, T, B, hd, 1u, 1u, brope_n, 20u, &rp, sizeof(rp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };
                run_o(); run_n();
                const double rel_q = rel_l2_bf(static_cast<const uint16_t*>(bq_ref.host_ptr),
                                               static_cast<const uint16_t*>(bq_new.host_ptr), size_t(M) * Q);
                CHECK(rel_q < 5e-3);
                auto [t_o, t_n] = abba(run_o, run_n);
                std::printf("  [V080.2c QKV+RoPE 5L M=%2u] v070=%.1fus -> fp16=%.1fus (%.2fx, rel=%.2e)\n", M, t_o, t_n, t_o / t_n, rel_q);
            }
        }

        // 2d: Tile-Balanced 64-Key Split `q16_v2_half` Block Attention
        {
            MetalPipeline pl_q16_s, pl_q16_f, pl_q16h_s, pl_q16h_f;
            CHECK(dev->get_pipeline("dflash_block_attn_single_nax_q16_v2", &pl_q16_s).ok());
            CHECK(dev->get_pipeline("dflash_block_attn_fused_nax_q16_v2", &pl_q16_f).ok());
            CHECK(dev->get_pipeline("dflash_block_attn_single_nax_q16_v2_half", &pl_q16h_s).ok());
            CHECK(dev->get_pipeline("dflash_block_attn_fused_nax_q16_v2_half", &pl_q16h_f).ok());

            MetalBuffer bq, bml, bacc, bo_bf, bo_h, bctr;
            MetalBuffer slabs[16];
            CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bq).ok());
            CHECK(dev->alloc_shared(16ULL * nQ * 64ULL * 8ULL, 128ULL, &bml).ok());
            CHECK(dev->alloc_shared(16ULL * nQ * 64ULL * hd * 4ULL, 128ULL, &bacc).ok());
            CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bo_bf).ok());
            CHECK(dev->alloc_shared(64ULL * Q * 2ULL, 128ULL, &bo_h).ok());
            CHECK(dev->alloc_shared(1024ULL * 4ULL, 128ULL, &bctr).ok());
            std::memset(bctr.host_ptr, 0, 1024ULL * 4ULL);
            const uint64_t slab_bytes = 2ULL * ring_cap * KV * 2ULL;
            for (uint32_t b = 0; b < 16u; ++b) CHECK(dev->alloc_shared(slab_bytes, 128ULL, &slabs[b]).ok());

            for (size_t i = 0; i < 64u * Q; ++i)
                static_cast<uint16_t*>(bq.host_ptr)[i] = f32_to_bf16_u16(0.25f * std::sin(0.019f * float(i)));
            for (uint32_t b = 0; b < 16u; ++b) {
                auto* sp = static_cast<uint16_t*>(slabs[b].host_ptr);
                for (size_t i = 0; i < 2u * ring_cap * KV; ++i)
                    sp[i] = f32_to_bf16_u16(0.18f * std::cos(0.013f * float(i + b * 97u)));
            }

            struct ACfg { uint32_t B, T, L, nsp; };
            for (ACfg c : std::array<ACfg, 4>{{{1u, 8u, 52u, 1u}, {1u, 8u, 1024u, 9u}, {4u, 6u, 1024u, 4u}, {16u, 4u, 1024u, 2u}}}) {
                const uint32_t M = c.B * c.T;
                const uint32_t gqa = nQ / nKV;
                const uint32_t qc16 = ceil_u(gqa * c.T, 16u);
                BatchAttnP ap{c.T, nQ, nKV, hd, ring_cap, 2048u, c.nsp, c.B, 0u, 1.0f / std::sqrt(float(hd)), {}, {}, {}};
                for (uint32_t b = 0; b < c.B; ++b) { ap.pos0[b] = c.L; ap.vlo[b] = 0u; ap.nsp[b] = c.nsp; }

                BufferView ab_s[18]; ab_s[0] = bq.view(); ab_s[1] = bo_bf.view();
                BufferView ab_sh[18]; ab_sh[0] = bq.view(); ab_sh[1] = bo_h.view();
                BufferView ab_f[21]; ab_f[0] = bq.view(); ab_f[1] = bml.view(); ab_f[2] = bacc.view(); ab_f[3] = bo_bf.view(); ab_f[4] = bctr.view();
                BufferView ab_fh[21]; ab_fh[0] = bq.view(); ab_fh[1] = bml.view(); ab_fh[2] = bacc.view(); ab_fh[3] = bo_h.view(); ab_fh[4] = bctr.view();
                for (uint32_t b = 0; b < 16u; ++b) {
                    const BufferView sv = slabs[(b < c.B) ? b : 0u].view();
                    ab_s[2u + b] = sv; ab_sh[2u + b] = sv; ab_f[5u + b] = sv; ab_fh[5u + b] = sv;
                }

                auto run_q16 = [&](bool is_half) -> double {
                    CHECK(stream->begin_frame().ok());
                    for (int k = 0; k < 5; ++k) {
                        if (c.nsp == 1u) {
                            stream->dispatch_threadgroups(is_half ? pl_q16h_s : pl_q16_s, nKV, 1u, c.B * qc16, 128u, 1u, 1u, is_half ? ab_sh : ab_s, 18u, &ap, sizeof(ap));
                        } else {
                            stream->dispatch_threadgroups(is_half ? pl_q16h_f : pl_q16_f, nKV, c.nsp, c.B * qc16, 128u, 1u, 1u, is_half ? ab_fh : ab_f, 21u, &ap, sizeof(ap));
                        }
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };

                run_q16(false);
                run_q16(true);
                const double rel_q16h = rel_l2_bf_vs_h(static_cast<const uint16_t*>(bo_bf.host_ptr),
                                                       static_cast<const uint16_t*>(bo_h.host_ptr), size_t(M) * Q);
                CHECK(rel_q16h < 3e-3);
                auto [t_bf, t_h] = abba([&]{ return run_q16(false); }, [&]{ return run_q16(true); });
                std::printf("  [V080.2d Attn 5L B=%2u T=%u L=%4u sp=%u] q16_v2_bf=%.1fus | q16_v2_half=%.1fus (%.2fx, rel=%.2e)\n",
                            c.B, c.T, c.L, c.nsp, t_bf, t_h, t_bf / t_h, rel_q16h);
            }
        }

        // 2e+2f: Pure-FP16 `swiglu_{db_h16,h16,h64}` & `pcn_ss_{h16,h16_bn32,h64_bn32}`
        {
            MetalPipeline pl_sw_o, pl_sw_m64, pl_sw_h16, pl_sw_h64;
            MetalPipeline pl_pcn_o, pl_pcn_m64, pl_pcn_h16, pl_pcn_h64b16;
            CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4", &pl_sw_o).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_msplit64", &pl_sw_m64).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_h16", &pl_sw_h16).ok());
            CHECK(dev->get_pipeline("dflash_swiglu_nax_nvfp4_h64", &pl_sw_h64).ok());
            CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4", &pl_pcn_o).ok());
            CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_msplit64", &pl_pcn_m64).ok());
            CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_h16", &pl_pcn_h16).ok());
            CHECK(dev->get_pipeline("dflash_proj_conv_res_ss_nvfp4_h64_bn16", &pl_pcn_h64b16).ok());

            MetalBuffer bx_bf, bx_h, bgu_w, bgu_sc, bmid_bf, bmid_h;
            MetalBuffer bdn_w, bdn_sc, bbk, bdyn, bres, bo0, bo1, bss0, bss1;
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx_bf).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bx_h).ok());
            CHECK(dev->alloc_shared(uint64_t(2u * I) * (H / 2u), 128ULL, &bgu_w).ok());
            CHECK(dev->alloc_shared(uint64_t(2u * I) * (H / 16u), 128ULL, &bgu_sc).ok());
            CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bmid_bf).ok());
            CHECK(dev->alloc_shared(64ULL * I * 2ULL, 128ULL, &bmid_h).ok());
            CHECK(dev->alloc_shared(uint64_t(H) * (I / 2u), 128ULL, &bdn_w).ok());
            CHECK(dev->alloc_shared(uint64_t(H) * (I / 16u), 128ULL, &bdn_sc).ok());
            CHECK(dev->alloc_shared(4ULL * H * 2ULL, 128ULL, &bbk).ok());
            CHECK(dev->alloc_shared(64ULL * N_KP * 2ULL, 128ULL, &bdyn).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bres).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bo0).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bo1).ok());
            CHECK(dev->alloc_shared(64ULL * 144ULL * 4ULL, 128ULL, &bss0).ok());
            CHECK(dev->alloc_shared(64ULL * 144ULL * 4ULL, 128ULL, &bss1).ok());

            for (size_t i = 0; i < 64u * H; ++i) {
                const float v = 0.08f * std::sin(0.023f * float(i));
                static_cast<uint16_t*>(bx_bf.host_ptr)[i] = f32_to_bf16_u16(v);
                static_cast<uint16_t*>(bx_h.host_ptr)[i]  = f32_to_fp16_u16(v);
                static_cast<uint16_t*>(bres.host_ptr)[i]  = f32_to_bf16_u16(0.15f * std::cos(0.017f * float(i)));
            }
            for (size_t i = 0; i < 4u * H; ++i)
                static_cast<uint16_t*>(bbk.host_ptr)[i] = f32_to_bf16_u16(0.15f * std::sin(0.011f * float(i)));
            for (size_t i = 0; i < 64u * N_KP; ++i)
                static_cast<uint16_t*>(bdyn.host_ptr)[i] = f32_to_bf16_u16(0.05f * std::cos(0.019f * float(i)));
            fill_nvfp4(static_cast<uint8_t*>(bgu_w.host_ptr), static_cast<uint8_t*>(bgu_sc.host_ptr), 2u * I, H, 802u);
            fill_nvfp4(static_cast<uint8_t*>(bdn_w.host_ptr), static_cast<uint8_t*>(bdn_sc.host_ptr), H, I, 803u);

            for (std::pair<uint32_t, uint32_t> bt : std::array<std::pair<uint32_t, uint32_t>, 3>{{{1u, 8u}, {4u, 6u}, {16u, 4u}}}) {
                const uint32_t B = bt.first, T = bt.second, M = B * T;
                NvP np{M, I, H, I, I, 0u, 0u, 0u, 0.015f, 0.017f, 1.0f, 0.0f};
                BufferView swb_o[4] = {bx_bf.view(), bgu_w.view(), bgu_sc.view(), bmid_bf.view()};
                BufferView swb_h[4] = {bx_h.view(),  bgu_w.view(), bgu_sc.view(), bmid_h.view()};

                // SwiGLU ref vs new
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups((M > 32u) ? pl_sw_m64 : pl_sw_o, ceil_u(I, 32u), (M > 32u) ? 1u : ceil_u(M, 16u), 1u, 128u, 1u, 1u, swb_o, 4u, &np, sizeof(np));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                const MetalPipeline& pl_swn = (M > 32u) ? pl_sw_h64 : pl_sw_h16;
                const uint32_t gx_swn = ceil_u(I, 32u);
                const uint32_t gy_swn = (M > 32u) ? ceil_u(M, 64u) : ceil_u(M, 16u);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_swn, gx_swn, gy_swn, 1u, 128u, 1u, 1u, swb_h, 4u, &np, sizeof(np));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                const double rel_sw = rel_l2_bf_vs_h(static_cast<const uint16_t*>(bmid_bf.host_ptr),
                                                     static_cast<const uint16_t*>(bmid_h.host_ptr), size_t(M) * I);
                CHECK(rel_sw < 2e-2);

                // Down PCN ref vs new (both BN=16 BK=256, n_ss=144!)
                float sc2_dn = 0.014f; uint32_t sc2_bits = 0u; std::memcpy(&sc2_bits, &sc2_dn, 4);
                PcnP pp{M, H, I, 1u, H, 6u, Gdf, 2u, T, 0u, kEps, sc2_bits};
                BufferView pnb_o[8] = {bmid_bf.view(), bdn_w.view(), bdn_sc.view(), bbk.view(), bdyn.view(), bres.view(), bo0.view(), bss0.view()};
                BufferView pnb_h[8] = {bmid_h.view(),  bdn_w.view(), bdn_sc.view(), bbk.view(), bdyn.view(), bres.view(), bo1.view(), bss1.view()};

                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups((M > 32u) ? pl_pcn_m64 : pl_pcn_o, ceil_u(H, 16u), (M > 32u) ? 1u : ceil_u(M, 16u), 1u, 128u, 1u, 1u, pnb_o, 8u, &pp, sizeof(pp));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());

                const MetalPipeline& pl_pn = (M > 32u) ? pl_pcn_h64b16 : pl_pcn_h16;
                const uint32_t gy_pn = (M > 32u) ? 1u : ceil_u(M, 16u);
                CHECK(stream->begin_frame().ok());
                stream->dispatch_threadgroups(pl_pn, ceil_u(H, 16u), gy_pn, 1u, 128u, 1u, 1u, pnb_h, 8u, &pp, sizeof(pp));
                CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                const double rel_dn = rel_l2_bf(static_cast<const uint16_t*>(bo0.host_ptr),
                                                static_cast<const uint16_t*>(bo1.host_ptr), size_t(M) * H);
                CHECK(rel_dn < 2e-2);

                auto [sw_o, sw_n] = abba(
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 5; ++k) {
                            stream->dispatch_threadgroups((M > 32u) ? pl_sw_m64 : pl_sw_o, ceil_u(I, 32u), (M > 32u) ? 1u : ceil_u(M, 16u), 1u, 128u, 1u, 1u, swb_o, 4u, &np, sizeof(np));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    },
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 5; ++k) {
                            stream->dispatch_threadgroups(pl_swn, gx_swn, gy_swn, 1u, 128u, 1u, 1u, swb_h, 4u, &np, sizeof(np));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    });
                auto [dn_o, dn_n] = abba(
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 5; ++k) {
                            stream->dispatch_threadgroups((M > 32u) ? pl_pcn_m64 : pl_pcn_o, ceil_u(H, 16u), (M > 32u) ? 1u : ceil_u(M, 16u), 1u, 128u, 1u, 1u, pnb_o, 8u, &pp, sizeof(pp));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    },
                    [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        for (int k = 0; k < 5; ++k) {
                            stream->dispatch_threadgroups(pl_pn, ceil_u(H, 16u), gy_pn, 1u, 128u, 1u, 1u, pnb_h, 8u, &pp, sizeof(pp));
                            stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    });
                std::printf("  [V080.2e/f 5L M=%2u] swiglu: %.1f->%.1fus (%.2fx, rel=%.2e) | dn_pcn: %.1f->%.1fus (%.2fx, rel=%.2e)\n",
                            M, sw_o, sw_n, sw_o / sw_n, rel_sw, dn_o, dn_n, dn_o / dn_n, rel_dn);
            }
        }

        // 2g: 4-Dispatch Fused Ingest (`concat_fc_int8 + rmsnorm_to_half + ingest_kv_proj_nvfp4_all5_h16 + write_kv_all5`) vs 8-disp v0.7.0!
        {
            struct IngKvProjP { uint32_t M, N, K, kv_dim; float kv_sc2[10]; uint32_t pad[2]; };
            MetalPipeline pl_cfc, pl_norm, pl_norm_h, pl_lin_nv, pl_kv_all5, pl_wkv5;
            CHECK(dev->get_pipeline("dflash_concat_fc_int8", &pl_cfc).ok());
            CHECK(dev->get_pipeline("dflash_rmsnorm_bf16", &pl_norm).ok());
            CHECK(dev->get_pipeline("dflash_rmsnorm_bf16_to_half", &pl_norm_h).ok());
            CHECK(dev->get_pipeline("dflash_linear_nax_nvfp4", &pl_lin_nv).ok());
            CHECK(dev->get_pipeline("dflash_ingest_kv_proj_nvfp4_all5_h16", &pl_kv_all5).ok());
            CHECK(dev->get_pipeline("dflash_write_kv_all5", &pl_wkv5).ok());

            MetalBuffer taps[4], bfc_w, bfc_sc, bhnw, bh0, bh1, bkv_w, bkv_sc, bkv_tmp0, bkv_tmp1, bkn[5], bslab0, bslab1;
            for (int t = 0; t < 4; ++t) CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &taps[t]).ok());
            CHECK(dev->alloc_shared(uint64_t(H) * (4u * H), 128ULL, &bfc_w).ok());
            CHECK(dev->alloc_shared(uint64_t(H) * 4ULL, 128ULL, &bfc_sc).ok());
            CHECK(dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &bhnw).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bh0).ok());
            CHECK(dev->alloc_shared(64ULL * H * 2ULL, 128ULL, &bh1).ok());
            const uint32_t N_all = 5u * 2u * KV;
            CHECK(dev->alloc_shared(uint64_t(N_all) * (H / 2u), 128ULL, &bkv_w).ok());
            CHECK(dev->alloc_shared(uint64_t(N_all) * (H / 16u), 128ULL, &bkv_sc).ok());
            CHECK(dev->alloc_shared(5ULL * 64ULL * (2u * KV) * 2ULL, 128ULL, &bkv_tmp0).ok());
            CHECK(dev->alloc_shared(5ULL * 64ULL * (2u * KV) * 2ULL, 128ULL, &bkv_tmp1).ok());
            for (int l = 0; l < 5; ++l) CHECK(dev->alloc_shared(hd * 2ULL, 128ULL, &bkn[l]).ok());
            const uint64_t slab5_bytes = 5ULL * 2ULL * ring_cap * KV * 2ULL;
            CHECK(dev->alloc_shared(slab5_bytes, 128ULL, &bslab0).ok());
            CHECK(dev->alloc_shared(slab5_bytes, 128ULL, &bslab1).ok());

            for (int t = 0; t < 4; ++t)
                for (size_t i = 0; i < 64u * H; ++i)
                    static_cast<uint16_t*>(taps[t].host_ptr)[i] = f32_to_bf16_u16(0.12f * std::sin(0.017f * float(i + t * 53u)));
            for (size_t i = 0; i < size_t(H) * 4u * H; ++i)
                static_cast<int8_t*>(bfc_w.host_ptr)[i] = static_cast<int8_t>(int((i * 13u + 5u) % 127u) - 63);
            for (uint32_t i = 0; i < H; ++i) {
                static_cast<float*>(bfc_sc.host_ptr)[i] = 0.002f * float(1u + (i % 4u));
                static_cast<uint16_t*>(bhnw.host_ptr)[i] = f32_to_bf16_u16(0.92f + 0.15f * std::cos(0.02f * float(i)));
            }
            fill_nvfp4(static_cast<uint8_t*>(bkv_w.host_ptr), static_cast<uint8_t*>(bkv_sc.host_ptr), N_all, H, 804u);
            for (int l = 0; l < 5; ++l)
                for (uint32_t i = 0; i < hd; ++i)
                    static_cast<uint16_t*>(bkn[l].host_ptr)[i] = f32_to_bf16_u16(0.98f + 0.01f * float((i + l * 7u) % 11u));

            for (uint32_t ch : {8u, 16u, 48u}) {
                std::memset(bslab0.host_ptr, 0, slab5_bytes);
                std::memset(bslab1.host_ptr, 0, slab5_bytes);
                CatFcP cfp{ch, H, H, 0u, {}};
                NormP np{ch, H, 0u, kEps, 0u, 0u, 0u, 0u};
                Wkv5P wp0{ch, 100u, nKV, hd, ring_cap, 5u, kEps, kTheta};
                Wkv5P wp1{ch, 100u, nKV, hd, ring_cap, 5u | 0x80000000u, kEps, kTheta};
                IngKvProjP ikp{}; ikp.M = ch; ikp.N = N_all; ikp.K = H; ikp.kv_dim = KV;
                for (int i = 0; i < 10; ++i) ikp.kv_sc2[i] = 0.018f + 0.001f * float(i);

                BufferView fb0[7] = {taps[0].view(), taps[1].view(), taps[2].view(), taps[3].view(), bfc_w.view(), bfc_sc.view(), bh0.view()};
                BufferView fb1[7] = {taps[0].view(), taps[1].view(), taps[2].view(), taps[3].view(), bfc_w.view(), bfc_sc.view(), bh1.view()};
                BufferView nb0[3] = {bh0.view(), bhnw.view(), bh0.view()};
                BufferView nb1[3] = {bh1.view(), bhnw.view(), bh1.view()};
                BufferView kb1[4] = {bh1.view(), bkv_w.view(), bkv_sc.view(), bkv_tmp1.view()};
                BufferView wb0[7] = {bkv_tmp0.view(), bkn[0].view(), bkn[1].view(), bkn[2].view(), bkn[3].view(), bkn[4].view(), bslab0.view()};
                BufferView wb1[7] = {bkv_tmp1.view(), bkn[0].view(), bkn[1].view(), bkn[2].view(), bkn[3].view(), bkn[4].view(), bslab1.view()};

                auto run_old = [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_cfc, ceil_u(H, 32u), ceil_u(ch, 16u), 1u, 128u, 1u, 1u, fb0, 7u, &cfp, sizeof(cfp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_norm, ch, 1u, 1u, 256u, 1u, 1u, nb0, 3u, &np, sizeof(np));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    const uint64_t l_bytes = uint64_t(ch) * (2u * KV) * 2ULL;
                    for (uint32_t l = 0; l < 5u; ++l) {
                        NvP lnp{ch, 2u * KV, H, KV, 2u * KV, 0u, l * 2u * KV, 0u, ikp.kv_sc2[2u * l], ikp.kv_sc2[2u * l + 1u], 1.0f, 0.0f};
                        BufferView lb[4] = {bh0.view(), bkv_w.view(), bkv_sc.view(), bkv_tmp0.view(l * l_bytes, l_bytes)};
                        stream->dispatch_threadgroups(pl_lin_nv, ceil_u(2u * KV, 32u), ceil_u(ch, 16u), 1u, 128u, 1u, 1u, lb, 4u, &lnp, sizeof(lnp));
                    }
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_wkv5, 2u * nKV, ch, 5u, hd, 1u, 1u, wb0, 7u, &wp0, sizeof(wp0));
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };
                auto run_new = [&]() -> double {
                    CHECK(stream->begin_frame().ok());
                    stream->dispatch_threadgroups(pl_cfc, ceil_u(H, 32u), ceil_u(ch, 16u), 1u, 128u, 1u, 1u, fb1, 7u, &cfp, sizeof(cfp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_norm_h, ch, 1u, 1u, 256u, 1u, 1u, nb1, 3u, &np, sizeof(np));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_kv_all5, ceil_u(N_all, 32u), ceil_u(ch, 16u), 1u, 128u, 1u, 1u, kb1, 4u, &ikp, sizeof(ikp));
                    stream->stage_barrier(StageBarrier::DispatchToDispatch);
                    stream->dispatch_threadgroups(pl_wkv5, 2u * nKV, ch, 5u, hd, 1u, 1u, wb1, 7u, &wp1, sizeof(wp1));
                    CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                    return stream->last_gpu_duration_us();
                };

                run_old();
                run_new();
                double max_rel_ing = 0.0;
                const uint64_t kv_plane = uint64_t(ring_cap) * KV;
                for (uint32_t l = 0; l < 5u; ++l) {
                    for (uint32_t kvp = 0; kvp < 2u; ++kvp) {
                        const size_t off = size_t(2u * l + kvp) * kv_plane + 100u * KV;
                        max_rel_ing = std::max(max_rel_ing, rel_l2_bf(
                            static_cast<const uint16_t*>(bslab0.host_ptr) + off,
                            static_cast<const uint16_t*>(bslab1.host_ptr) + off, size_t(ch) * KV));
                    }
                }
                CHECK(max_rel_ing < 5e-3);
                auto [ti_o, ti_n] = abba(run_old, run_new);
                std::printf("  [V080.2g Ingest chunk=%2u] 8-disp=%.1fus -> 4-disp=%.1fus (%.2fx, rel=%.2e)\n",
                            ch, ti_o, ti_n, ti_o / ti_n, max_rel_ing);
            }
        }

        // 2h: Fused `topk16_remap_cand_select_fused` (2 -> 1 disp, EXACT 0-bit-diff at T=0 & T=0.7!)
        {
            MetalPipeline pl_t16r, pl_csb, pl_fus;
            CHECK(dev->get_pipeline("dflash_topk16_fused_bf16_remap", &pl_t16r).ok());
            CHECK(dev->get_pipeline("dflash_candidate_select_probs_batch", &pl_csb).ok());
            CHECK(dev->get_pipeline("dflash_topk16_remap_cand_select_fused", &pl_fus).ok());

            constexpr uint32_t Rank = 256u, Vcb = 4096u;
            MetalBuffer blog, bs1i, bs1v, bci0, bcb0, bci1, bcb1, bctr, blut;
            MetalBuffer bhp, bpr, bsu, banc, boi0, bop0, bok0, bcp0, boi1, bop1, bok1, bcp1;
            CHECK(dev->alloc_shared(48ULL * V * 2ULL, 128ULL, &blog).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 16ULL * 4ULL, 128ULL, &bs1i).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 16ULL * 4ULL, 128ULL, &bs1v).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bci0).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcb0).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bci1).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcb1).ok());
            CHECK(dev->alloc_shared(128ULL * 4ULL, 128ULL, &bctr).ok());
            CHECK(dev->alloc_shared(uint64_t(V) * 4ULL, 128ULL, &blut).ok());
            CHECK(dev->alloc_shared(48ULL * Rank * 4ULL, 128ULL, &bhp).ok());
            CHECK(dev->alloc_shared(uint64_t(Vcb) * Rank * 2ULL, 128ULL, &bpr).ok());
            CHECK(dev->alloc_shared(uint64_t(Vcb) * Rank * 2ULL, 128ULL, &bsu).ok());
            CHECK(dev->alloc_shared(32ULL * 4ULL, 128ULL, &banc).ok());
            CHECK(dev->alloc_shared(48ULL * 4ULL, 128ULL, &boi0).ok());
            CHECK(dev->alloc_shared(48ULL * 4ULL, 128ULL, &bop0).ok());
            CHECK(dev->alloc_shared(16ULL * 4ULL, 128ULL, &bok0).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcp0).ok());
            CHECK(dev->alloc_shared(48ULL * 4ULL, 128ULL, &boi1).ok());
            CHECK(dev->alloc_shared(48ULL * 4ULL, 128ULL, &bop1).ok());
            CHECK(dev->alloc_shared(16ULL * 4ULL, 128ULL, &bok1).ok());
            CHECK(dev->alloc_shared(48ULL * 16ULL * 4ULL, 128ULL, &bcp1).ok());

            std::memset(bctr.host_ptr, 0, 128ULL * 4ULL);
            uint32_t s = 0x5151u;
            auto nxt = [&]() -> uint32_t { s = s * 1664525u + 1013904223u; return s; };
            for (uint32_t v = 0; v < V; ++v) static_cast<uint32_t*>(blut.host_ptr)[v] = (v * 73u + 19u) % Vcb;
            for (size_t i = 0; i < 48u * V; ++i)
                static_cast<uint16_t*>(blog.host_ptr)[i] = f32_to_bf16_u16(-4.0f + 8.0f * float(nxt() & 0xFFFFu) / 65536.0f);
            for (uint32_t r = 0; r < 48u; ++r) {
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t idx = (r * 313u + j * 1009u) % V;
                    static_cast<uint16_t*>(blog.host_ptr)[size_t(r) * V + idx] = f32_to_bf16_u16(12.0f - 1.5f * float(j));
                }
            }
            for (size_t i = 0; i < 48u * Rank; ++i)
                static_cast<float*>(bhp.host_ptr)[i] = 0.05f * std::sin(0.03f * float(i));
            for (size_t i = 0; i < size_t(Vcb) * Rank; ++i) {
                static_cast<uint16_t*>(bpr.host_ptr)[i] = f32_to_bf16_u16(0.05f * std::cos(0.01f * float(i)));
                static_cast<uint16_t*>(bsu.host_ptr)[i] = f32_to_bf16_u16(0.05f * std::sin(0.02f * float(i)));
            }
            for (uint32_t b = 0; b < 16u; ++b) static_cast<int32_t*>(banc.host_ptr)[b] = int32_t((b * 29u + 7u) % Vcb);

            for (std::pair<uint32_t, uint32_t> bk : std::array<std::pair<uint32_t, uint32_t>, 3>{{{1u, 7u}, {4u, 5u}, {16u, 3u}}}) {
                const uint32_t B = bk.first, Kdr = bk.second, Mp = B * Kdr, Ch = 16u;
                for (float temp : {0.0f, 0.7f}) {
                    Top16P tp{V, Mp, Ch | 0x80000000u, V};
                    SelBP sp{};
                    sp.K_draft = Kdr; sp.top_k = 16u; sp.rank = Rank; sp.batch_count = B; sp.out_stride = Kdr;
                    sp.eos_token_id = 999999; sp.ignore_eos_mask = 0xFFFFu; sp.min_draft_k = 1u; sp.vocab_cb = Vcb;
                    sp.softcap = 30.0f; sp.step_tau = 0.35f; sp.cum_cut = 0.20f;
                    Top16CandP fp{};
                    fp.vocab_size = V; fp.num_rows = Mp; fp.num_chunks = Ch | 0x80000000u; fp.row_stride = V;
                    fp.K_draft = Kdr; fp.top_k = 16u; fp.rank = Rank; fp.batch_count = B; fp.out_stride = Kdr;
                    fp.eos_token_id = 999999; fp.ignore_eos_mask = 0xFFFFu; fp.min_draft_k = 1u; fp.vocab_cb = Vcb;
                    fp.write_cand_probs = 1u; fp.softcap = 30.0f; fp.step_tau = 0.35f; fp.cum_cut = 0.20f;
                    for (uint32_t b = 0; b < B; ++b) {
                        sp.anchor_pos[b] = fp.anchor_pos[b] = 100u + b * 11u;
                        sp.stream_temp[b] = fp.stream_temp[b] = temp;
                        sp.seed_lo[b] = fp.seed_lo[b] = 0x1234u + b;
                        sp.seed_hi[b] = fp.seed_hi[b] = 0x5678u;
                    }
                    BufferView tb[7] = {blog.view(), bs1i.view(), bs1v.view(), bci0.view(), bcb0.view(), bctr.view(), blut.view()};
                    BufferView cb[10] = {bci0.view(), bcb0.view(), bhp.view(), bpr.view(), bsu.view(), banc.view(), boi0.view(), bop0.view(), bok0.view(), bcp0.view()};
                    BufferView fb[15] = {blog.view(), bs1i.view(), bs1v.view(), bci1.view(), bcb1.view(), bctr.view(), blut.view(),
                                         bhp.view(), bpr.view(), bsu.view(), banc.view(), boi1.view(), bop1.view(), bok1.view(), bcp1.view()};

                    auto run_sep = [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_t16r, Ch, Mp, 1u, 256u, 1u, 1u, tb, 7u, &tp, sizeof(tp));
                        stream->stage_barrier(StageBarrier::DispatchToDispatch);
                        stream->dispatch_threadgroups(pl_csb, B, 1u, 1u, 256u, 1u, 1u, cb, 10u, &sp, sizeof(sp));
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    };
                    auto run_fus = [&]() -> double {
                        CHECK(stream->begin_frame().ok());
                        stream->dispatch_threadgroups(pl_fus, Ch, Mp, 1u, 256u, 1u, 1u, fb, 15u, &fp, sizeof(fp));
                        CHECK(stream->commit(&ev).ok()); CHECK(stream->wait_event(ev).ok());
                        return stream->last_gpu_duration_us();
                    };
                    std::memset(boi0.host_ptr, 0, 48ULL * 4ULL); std::memset(boi1.host_ptr, 0, 48ULL * 4ULL);
                    std::memset(bop0.host_ptr, 0, 48ULL * 4ULL); std::memset(bop1.host_ptr, 0, 48ULL * 4ULL);
                    std::memset(bcp0.host_ptr, 0, 48ULL * 16ULL * 4ULL); std::memset(bcp1.host_ptr, 0, 48ULL * 16ULL * 4ULL);
                    run_sep();
                    run_fus();
                    CHECK(std::memcmp(bok0.host_ptr, bok1.host_ptr, B * 4u) == 0);
                    CHECK(std::memcmp(boi0.host_ptr, boi1.host_ptr, Mp * 4u) == 0);
                    CHECK(std::memcmp(bop0.host_ptr, bop1.host_ptr, Mp * 4u) == 0);
                    CHECK(std::memcmp(bcp0.host_ptr, bcp1.host_ptr, Mp * 16u * 4u) == 0);
                    if (temp == 0.0f) {
                        auto [ts, tf] = abba(run_sep, run_fus);
                        std::printf("  [V080.2h Top16+Cand B=%2u K=%u] 2-disp=%.1fus -> 1-disp=%.1fus (%.2fx, 0-bit-diff!)\n",
                                    B, Kdr, ts, tf, ts / tf);
                    }
                }
            }
        }
        std::printf("[PASS] [V080.2] DFlash2 Pure-FP16 Fused Body + Tile-Balanced Q16 Attn + 4-Disp Ingest + Top16+Cand ALL EXACT!\n");
    }

    // [V080.3] WHT-128 Batched Attention 96B ABI & Pipeline Probe Check
    {
        struct BatchAttnWhtDescCheck {
            uint64_t conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v;
            uint64_t kv_scales_k, kv_scales_v, kv_hot_bf16, page_table;
            uint32_t pos0, row_off, rcnt, pad[5];
        };
        static_assert(sizeof(BatchAttnWhtDescCheck) == 96, "BatchAttnWhtStreamDesc ABI must be 96B");
        MetalPipeline pl_wht_m1;
        CHECK(dev->get_pipeline("ink_attn_decode_m1_wht_g3_batch", &pl_wht_m1).ok());
        MetalPipeline pl_wht_mr2, pl_wht_mr4, pl_wht_mr6;
        const bool has_mr = dev->get_pipeline("ink_attn_decode_mr2_wht_g3_batch", &pl_wht_mr2).ok() &&
                            dev->get_pipeline("ink_attn_decode_mr4_wht_g3_batch", &pl_wht_mr4).ok() &&
                            dev->get_pipeline("ink_attn_decode_mr6_wht_g3_batch", &pl_wht_mr6).ok();
        std::printf("[PASS] [V080.3] WHT-128 batch attention ABI (96B, m1=ok, mr2/4/6=%s)\n", has_mr ? "ok" : "fallback");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::string tmp_dir = (std::filesystem::temp_directory_path() / "dynamo_test_model_forward").string();
    std::filesystem::create_directories(tmp_dir);

    if (test_dynamo_bundle_loader(tmp_dir) != 0) return 1;
    if (test_48_visit_graph_and_open_verify(tmp_dir) != 0) return 1;
    if (test_suffix_automaton() != 0) return 1;
    if (test_adaptive_cut_and_engine_cascade(tmp_dir) != 0) return 1;
    if (test_softcap_and_philox_sampling() != 0) return 1;
    if (test_continuous_batching_and_macro_r8(tmp_dir) != 0) return 1;
    if (test_p9_multirow_headscreen_and_b16(tmp_dir) != 0) return 1;
    if (test_p10_tree_cpu_graph_and_env(tmp_dir) != 0) return 1;

    // Optional real Metal 4 GPU kernel selftest (--gpu <path/to/dynamo.metallib> [--only-v070 | --only-v0702 | --only-v0703 | --only-v080])
    bool only_v070 = false;
    bool only_v0702 = false;
    bool only_v0703 = false;
    bool only_v080 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--only-v070") only_v070 = true;
        if (std::string(argv[i]) == "--only-v0702") only_v0702 = true;
        if (std::string(argv[i]) == "--only-v0703") only_v0703 = true;
        if (std::string(argv[i]) == "--only-v080") only_v080 = true;
    }
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") {
            const std::string metallib = argv[i + 1];
            if (!only_v070 && !only_v0702 && !only_v0703 && !only_v080) {
                Status st = sampler_ref::run_gpu_kernel_selftests(metallib);
                if (!st.ok()) {
                    std::cerr << "FAIL [GPU selftest]: " << st.message << "\n";
                    return 1;
                }
                if (test_phase4_dspark_gpu_kernels(metallib) != 0) return 1;
                if (test_phase6_dspark_kernels(metallib) != 0) return 1;
                if (test_phase7_dflash2_and_q8_batch(metallib) != 0) return 1;
                if (test_phase8_mode_b_and_dflash_opt(metallib) != 0) return 1;
                if (test_phase9_dflash2_kernels(metallib) != 0) return 1;
                if (test_p10_tree_mode_b_unbiased_and_build(metallib) != 0) return 1;
                if (test_v050_r32_and_batched_mode_b(metallib) != 0) return 1;
                if (test_v060_r64_pipeline(metallib) != 0) return 1;
            }
            if (!only_v0702 && !only_v0703 && !only_v080) {
                if (test_v070_batch_nax_and_convmix(metallib) != 0) return 1;
            }
            if (!only_v0703 && !only_v080) {
                if (test_v070_r8_exact_loop_and_route(metallib) != 0) return 1;
            }
            if (!only_v0702 && !only_v080) {
                if (test_v070_dflash_opt(metallib) != 0) return 1;
            }
            if (!only_v070 && !only_v0702 && !only_v0703) {
                if (test_v080_batch_and_dflash(metallib) != 0) return 1;
            }
            std::cout << "[PASS] Metal 4 GPU selftests (" << metallib
                      << ": softcap-30, Philox4x32-10 Gumbel parity, prompt_logprobs top-20, "
                      << "DSpark L1 unbounded vs L0/2 window, Top-64 Markov fold/pick, "
                      << "NAX/Fast NVFP4 GEMV, 24x KV-Share Attn, Full-Vocab Q8 Markov+Batch, "
                      << "DFlash2 NAX/Conv/RoPE-SWA2048/Top16/CandidateSelect, Sampler R=13, "
                      << "v0.5.0 R=32 dspark_ops + B=16 K=1 DFlash2 + Batched Mode B MC chi2 & 32K Head A/B, "
                      << "v0.6.0 R=48/64 dspark_ops + B=16 K=2/3 DFlash2 NVFP4 Multi-M + Batched Greedy/Mode B uint64 EOS, "
                      << "v0.7.0 NAX Batch Router+TopK, NAX LoopBlend BF16/P12/FP8, ConvMix, R=2..8 Exact Loop+Route, DFlash2 AttnV2+NVFP4+DirectFP8+Ingest)\n";
        }
    }

    std::cout << "ALL test_model_forward TESTS PASSED!\n";
    return 0;
}
