// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// RDNA 4 Wave64 runtime state, fallback guard, kernel selector, buffer/weight manager, and
// dispatch helpers owned by onr::Engine (via std::unique_ptr<W64State>).
// Default OFF (ONR_RR_W64=0, ONR_RR_POST_TURNS=0): zero kernel loads, zero VRAM, zero impact.
#pragma once

#include "opennr_rr/d3d12.hpp"
#include "opennr_rr/engine.hpp"
#include "opennr_rr/gpu_arch.hpp"
#include "opennr_rr/kernels.hpp"
#include "opennr_rr/weights.hpp"
#include "w64_abi.hpp"
#include "w64_layout.hpp"
#include "w64_post_turns.hpp"
#include "w64_weights.hpp"

#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onr::w64 {

// Exact C++ fallback predicate for Wave64 enc0 gather parity.
// Returns true iff fused Wave64 enc0 (rr2_gather64 + rr2_w + rr2_guide) is safe and exact
// for the current frame. Caller still checks that required Wave64 kernels and packed weights
// are ready.
inline bool w64_enc0_supported(const EngineFrame& f,
                               const Guides& g,
                               bool cap_enabled,
                               bool has_pooled_history2,
                               bool has_prm_block,
                               bool has_lut,
                               bool has_d3d_enc0_kernel,
                               bool has_buf_enc0_kernel,
                               bool d3d_direct_ok,
                               bool mv_is_display_res,
                               bool enc0_merge_requested,
                               I2 pad,
                               const char** out_reason = nullptr) {
    auto rej = [&](const char* r) {
        if (out_reason) *out_reason = r;
        return false;
    };
    // 1. Capture/debug hook expects a materialized DRAM attr_ buffer.
    if (cap_enabled) return rej("capture");

    // 2. Geometry: padded network grid must be non-empty multiples of 32 (8x8 windows x 4),
    //    and render size must be large enough for 2x2 dfn_pool and safe reflection.
    if (f.render.x < 8 || f.render.y < 8) return rej("render_too_small");
    if (pad.x < 32 || pad.y < 32 || (pad.x & 31) != 0 || (pad.y & 31) != 0) return rej("invalid_pad");

    // 3. Required parameter block, blue-noise dither LUT, and ds2 (pooled_history2).
    if (!has_prm_block || !has_lut) return rej("missing_prm_or_lut");
    if (!f.reset && !has_pooled_history2) return rej("missing_ds2");

    // 4. Display-resolution raw MV textures without ingest are outside render-grid indexing.
    if (mv_is_display_res) return rej("mv_display_res");

    // 5. Optional wide/aux guides:
    //    - disocclusion and sss support both buffer and bit-63 D3D12 texture views (opt_r32).
    //    - responsivity, color_before_transparency, depth_of_field, specular_motion must be
    //      buffer BDAs (not bit-63 D3D12 texture handles).
    if ((f.responsivity >> 63) != 0ull) return rej("resp_view_unsupported");
    if ((f.color_before_transparency >> 63) != 0ull) return rej("cbt_view_unsupported");
    if ((f.depth_of_field >> 63) != 0ull) return rej("dof_view_unsupported");
    if ((f.specular_motion >> 63) != 0ull) return rej("smv_view_unsupported");

    // 6. Guide source path: D3D_GUIDES vs raw packed buffer guides.
    const bool use_d3d = (g.direct != nullptr) && d3d_direct_ok;
    if (g.direct != nullptr && !use_d3d) return rej("d3d_direct_unavailable");
    auto opt_r32_ok = [use_d3d](uint64_t a) {
        if ((a >> 63) == 0ull) return true;
        return use_d3d && ((static_cast<uint32_t>(a) & 255u) < 16u);
    };
    if (!opt_r32_ok(f.disocclusion) || !opt_r32_ok(f.sss)) return rej("opt_r32_view_oob");
    if (use_d3d) {
        if (!has_d3d_enc0_kernel) return rej("missing_d3d_enc0_kernel");
        // GuideTable views must stay within tex[16] (slots 0..15).
        for (int s = 0; s < 8; ++s) {
            const uint32_t flags = (g.direct->g[s][2] >> 16) & 255u;
            if ((flags & 4u) == 0u && (flags & 8u) != 0u && g.direct->g[s][0] >= 16u)
                return rej("guide_tab_slot_oob");
        }
    } else {
        if (!has_buf_enc0_kernel) return rej("missing_buf_enc0_kernel");
        if (!g.color || !g.albedo || !g.spec || !g.normals || !g.rough || !g.depth || !g.mv)
            return rej("missing_core_guide_bda");
        if (!f.no_hit && !f.specular_motion && !g.hit) return rej("missing_hit_bda");
    }

    // 7. enc0_merge requires even enc0 window shift (always true for stage_shift: 2 or 6)
    //    so every 2x2 block stays strictly inside one 8x8 enc0 window.
    if (enc0_merge_requested && ((pad.x & 1) != 0 || (pad.y & 1) != 0)) return rej("odd_pad_merge");

    if (out_reason) *out_reason = "";
    return true;
}

struct W64NetInputs {
    const EngineFrame& frame;
    const Guides& guides;
    bool fast = false;
    bool lite_active = false;
    bool cap_enabled = false;
    bool reset_net = false;
    bool has_opt_tab = false;
    bool d3d_direct_ok = false;
    bool mv_is_display_res = false;
    bool post_will_be_lite = false;
    bool display_history = false;
    bool deep_on = false;
    int deep_mode = 0;
    DfnEdit edit = DfnEdit::none;
    uint64_t dfn_out_req = 0;
    uint64_t frame_index = 0;
    I2 pad{};
    I2 internal{};
    I2 ds{};
    I2 ds2{};
    float prev_jitter[2] = {};
    float mv_offset[2] = {};
    const float* w2v = nullptr;
    const float* v2c = nullptr;
    const float* prev_w2v = nullptr;
    const float* prev_v2c = nullptr;
    const float* enc0_scalars = nullptr;
    uint64_t gtab_addr = 0;
    uint64_t pm1_addr = 0;
    uint64_t hidden_old_addr = 0;
    uint64_t hidden_cur_addr = 0;
    uint64_t down_old_addr = 0;
    uint64_t ds2_addr = 0;
    uint64_t expo_addr = 0;
    uint64_t prm_addr = 0;
    uint64_t tab_addr = 0;
    uint64_t lut_addr = 0;
    uint64_t pmv2_cur_addr = 0;
    uint64_t ero_addr = 0;
    uint64_t nond_addr = 0;
    uint64_t tile_addr = 0;
    uint64_t mvf_addr = 0;
    uint64_t aniso_addr = 0;
    uint64_t ajab_addr = 0;
    uint64_t dfn_out_addr = 0;
    // Knife 3 RW-image history mode (pdst_/pmv2_/hidden_/down_ backed by OPTIMAL images).
    bool hist_rw_opt = false;
    Image* pmv2_cur_img = nullptr;
    Image* hidden_img = nullptr;
    Image* down_img = nullptr;
    Image* pdst_img = nullptr;
};

struct W64NetResult {
    bool ran = false;
    bool w64_fidelity = false;
    bool tile_late = false;
    bool tile16 = false;
    bool flow = false;
    uint32_t chain_mask = 0u;
    bool dec0_2win = false;
    bool mode5_l45 = false;
    bool mode5_half_active = false;
    const char* enc0_stem = "";
    const char* dec0_1_stem = "";
};

class W64EngineState {
public:
    bool init(Gpu& dev, const std::string& shader_dir, bool is_gfx12, bool allow_d3d_enc0,
              const Weights& w, const W64Config& cfg, std::function<void(const char*)> log_cb) {
        destroy(dev);
        last_error_.clear();
        cfg_ = cfg;
        is_gfx12_ = is_gfx12;
        allow_d3d_enc0_ = allow_d3d_enc0;
        shader_dir_ = shader_dir;
        log_cb_ = std::move(log_cb);

        if (!cfg_.w64 && !cfg_.post_turns) return false;

        // Non-RDNA4 GPUs (e.g. RDNA3/3.5 gfx11) are an explicit non-error Wave32 path.
        if (!is_gfx12_) {
            log_once(kLogNonGfx12,
                     "[openrr w64] Wave64/turns disabled: requires RDNA 4 (gfx12) GPU; using Wave32 path");
            return false;
        }

#if !defined(ONR_W64_SPIN_DIAG_BUILT) || !ONR_W64_SPIN_DIAG_BUILT
        if (cfg_.w64_spin_diag) {
            log_once(kLogSpinDiagUnbuilt,
                     "[openrr w64] warning: ONR_RR_W64_SPIN_DIAG=1 set, but shaders were built without W64_SPIN_DIAG=1 (rebuild with OPENRR_W64_SPIN_DIAG=1 for GPU spin-timeout latching)");
        }
#endif

        if (cfg_.post_turns) {
            load_turns_kernels(dev);
            if (!turns_basic_ready_) {
                if (last_error_.empty()) {
                    last_error_ = "[openrr w64] ONR_RR_POST_TURNS=1 failed: required turns shaders missing in " + shader_dir_;
                }
                log_once(kLogTurnsMissing, "%s", last_error_.c_str());
                std::string saved_err = last_error_;
                destroy(dev);
                last_error_ = std::move(saved_err);
                return false;
            }
            log_once(kLogTurnsInit,
                     "[openrr w64] post_turns ready (f32=%d, fidelity=%d, band=%u, d3d_uav=%d, tl=%d, tl_d3d=%d)",
                     int(cfg_.post_f32), int(cfg_.w64_fidelity), cfg_.post_band, int(turns_d3d_ready_),
                     int(turns_tl_ready_), int(turns_tl_d3d_ready_));
        }

        if (!cfg_.w64) return turns_basic_ready_;

        if (cfg_.w64_flow && !cfg_.w64_flow_barrier) {
            log_once(kLogFlowBarrierForced,
                     "[openrr w64] ONR_RR_W64_FLOW_BARRIER=0 ignored: forcing pre-dec1_0 barrier (0x2ffe) "
                     "for non-coherent Ep0-skip reads and compact Arena");
            cfg_.w64_flow_barrier = true;
        }

        w64_enabled_ = load_w64_kernels(dev);
        if (!w64_enabled_) {
            if (last_error_.empty()) {
                last_error_ = "[openrr w64] ONR_RR_W64=1 failed: required Wave64 shaders missing in " + shader_dir_;
            }
            log_once(kLogW64Missing, "%s", last_error_.c_str());
            std::string saved_err = last_error_;
            destroy(dev);
            last_error_ = std::move(saved_err);
            return false;
        }

        // Pack & upload weights outside any command-list recording (init_w64 runs outside bind()).
        if (!ensure_weights(dev, w)) {
            std::string saved_err = last_error_;
            destroy(dev);
            last_error_ = std::move(saved_err);
            return false;
        }

        // Allocate small fixed param upload buffer (16 * W64StageParam + W64Enc0Param + alignment slack).
        constexpr VkDeviceSize kParamBytes =
            static_cast<VkDeviceSize>(kStageCount) * sizeof(W64StageParam) + sizeof(W64Enc0Param) + 64u;
        try {
            param_buf_ = dev.create(kParamBytes);
        } catch (const std::exception& e) {
            last_error_ = std::string("[openrr w64] param buffer alloc failed: ") + e.what();
            log_once(kLogAllocFail, "%s", last_error_.c_str());
            std::string saved_err = last_error_;
            destroy(dev);
            last_error_ = std::move(saved_err);
            return false;
        }
        if (!param_buf_.addr) {
            last_error_ = "[openrr w64] failed to allocate param buffer";
            log_once(kLogAllocFail, "%s", last_error_.c_str());
            std::string saved_err = last_error_;
            destroy(dev);
            last_error_ = std::move(saved_err);
            return false;
        }

        log_once(kLogW64Init,
                 "[openrr w64] Wave64 ready (w64_fidelity=%d flow=%d flow_barrier=%d fold=%d qk16=0x%x vo=0x%x deep=%s "
                 "mode5=%d far=%u(ready=%d) dec0_2win=%d enc0_merge=%d)",
                 int(cfg_.w64_fidelity), int(flow_ready_), int(cfg_.w64_flow_barrier), int(fold_ready_),
                 unsigned(qk16_mask_ready_), unsigned(vo_mask_ready_),
                 use_c128_x_ ? "x" : "d", int(mode5_l45_ready_),
                 cfg_.w64_far, int(far_ready_),
                 int(cfg_.w64_dec0_2win && dec0_2win_ready_), int(enc0_merge_ready_));
        return true;
    }

    void resize(Gpu& dev, I2 render, I2 output, I2 alloc_render) {
        prepared_ = {};
        invalidate_mode5();
        post_rows_cleared_ = false;
        post_rows_cleared_words_ = 0u;
        post_rows_cleared_frame_ = ~0ull;
        if (render.x <= 0 || render.y <= 0 || output.x <= 0 || output.y <= 0) return;

        // Post row counter buffer (2-stage post_turns).
        // Reserve +64 trailing words (align_up_u32(post_rows, 64) .. +63) for W64SpinTimeoutDiag.
        if (cfg_.post_turns && turns_basic_ready_) {
            const uint32_t internal_h = static_cast<uint32_t>(internal_dim(output.y));
            const uint32_t post_rows = std::max(1u, div_up(internal_h, kPostBlockH));
            const uint32_t counter_words = align_up_u32(post_rows, kFlowAlignWords);
            const uint32_t total_words = counter_words + kFlowAlignWords;
            const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(total_words) * 4u + 64u;
            if (post_rows_buf_.size < need_bytes) {
                try {
                    if (post_rows_buf_.addr) dev.destroy(post_rows_buf_);
                    post_rows_buf_ = dev.create(need_bytes);
                    if (!post_rows_buf_.addr) {
                        throw std::runtime_error("post_rows_buf returned null address");
                    }
                    if (!dev.creates_zeroed_buffers()) dev.fill(post_rows_buf_, 0);
                    post_rows_words_ = counter_words;
                } catch (const std::exception& e) {
                    if (post_rows_buf_.addr) dev.destroy(post_rows_buf_);
                    post_rows_buf_ = {};
                    post_rows_words_ = 0u;
                    last_error_ = std::string("[openrr w64] post_rows_buf alloc failed: ") + e.what();
                    log_once(kLogAllocFail, "%s", last_error_.c_str());
                    throw std::runtime_error(last_error_);
                }
            }
        }

        if (!w64_enabled_ || !weights_ready_) {
            plan_ = {};
            return;
        }

        const uint32_t cap_w = static_cast<uint32_t>(std::max(render.x, alloc_render.x));
        const uint32_t cap_h = static_cast<uint32_t>(std::max(render.y, alloc_render.y));
        const bool want_flow = flow_ready_;
        // Gate enc0.mrg strictly on enc0_merge_ready_ so fallback never wastes 56.25 MiB at 4K Q.
        const bool want_merge = enc0_merge_ready_;

        const uint32_t chain_mask = want_flow ? kChainMaskFullDec1_0 : kChainMaskNone;
        const bool want_mode5 = mode5_l45_ready_ && want_flow;

        const W64LayoutPlan cap_plan = plan_w64_layout_with_mask(
            cap_w, cap_h, static_cast<uint32_t>(output.x), static_cast<uint32_t>(output.y),
            chain_mask, want_merge, false, 3u, want_mode5);
        const W64LayoutPlan cur_plan = plan_w64_layout_with_mask(
            static_cast<uint32_t>(render.x), static_cast<uint32_t>(render.y),
            static_cast<uint32_t>(output.x), static_cast<uint32_t>(output.y),
            chain_mask, want_merge, false, 3u, want_mode5);

        if (!cap_plan.valid || !cur_plan.valid || cap_plan.overflow_u32 || cur_plan.overflow_u32) {
            plan_ = {};
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[openrr w64] layout invalid or exceeds 4 GiB Arena for %dx%d -> %dx%d",
                          render.x, render.y, output.x, output.y);
            last_error_ = msg;
            log_once(kLogOverflow, "%s", last_error_.c_str());
            throw std::runtime_error(last_error_);
        }

        try {
            const VkDeviceSize need_arena = static_cast<VkDeviceSize>(std::max(cap_plan.arena_bytes, cur_plan.arena_bytes)) + 64u;
            if (arena_.size < need_arena) {
                if (arena_.addr) dev.destroy(arena_);
                arena_ = dev.create_unzeroed(need_arena);
                if (!arena_.addr) {
                    throw std::runtime_error("failed to allocate " + std::to_string(need_arena) + " B Arena");
                }
                if (!dev.creates_zeroed_buffers()) dev.fill(arena_, 0);
            }

            const uint32_t need_flow_words = std::max(cap_plan.flow_words_total, 64u);
            const VkDeviceSize need_flow = static_cast<VkDeviceSize>(need_flow_words) * 4u + 64u;
            if (flow_buf_.size < need_flow && want_flow) {
                if (flow_buf_.addr) dev.destroy(flow_buf_);
                flow_buf_ = dev.create(need_flow);
                if (!flow_buf_.addr) {
                    throw std::runtime_error("failed to allocate " + std::to_string(need_flow) + " B Flow buffer");
                }
                if (!dev.creates_zeroed_buffers()) dev.fill(flow_buf_, 0);
            }
        } catch (const std::exception& e) {
            plan_ = {};
            last_error_ = std::string("[openrr w64] resize alloc failed: ") + e.what();
            log_once(kLogAllocFail, "%s", last_error_.c_str());
            throw std::runtime_error(last_error_);
        }

        plan_ = cur_plan;
        log_once(kLogSized,
                 "[openrr w64] sized %dx%d -> %dx%d (pad %dx%d): arena=%.2f MiB flow=%.1f KiB barriers=%u enc0_merge=%d mode5=%d",
                 render.x, render.y, output.x, output.y, cur_plan.pad_w, cur_plan.pad_h,
                 double(cur_plan.arena_bytes) / (1024.0 * 1024.0),
                 double(cur_plan.flow_words_total) * 4.0 / 1024.0,
                 cur_plan.barrier_count(), int(cur_plan.enc0_merge), int(cur_plan.mode5_l45));
    }

    void destroy_w64_only(Gpu& dev) {
        for (auto& b : weight_bufs_) {
            if (b.addr) dev.destroy(b);
        }
        weight_bufs_ = {};
        if (arena_.addr) dev.destroy(arena_);
        if (flow_buf_.addr) dev.destroy(flow_buf_);
        if (param_buf_.addr) dev.destroy(param_buf_);
        for (auto it = kmap_.begin(); it != kmap_.end(); ) {
            if (it->first.rfind("w64_", 0) == 0) {
                dev.destroy(it->second);
                it = kmap_.erase(it);
            } else {
                ++it;
            }
        }
        weights_ready_ = false;
        weights_folded_ = false;
        weights_qk16_mask_ = 0u;
        weights_vo_mask_ = 0u;
        weights_have_merge_ = false;
        w64_enabled_ = false;
        flow_ready_ = false;
        fold_ready_ = false;
        qk16_mask_ready_ = 0u;
        vo_mask_ready_ = 0u;
        mode5_l45_ready_ = false;
        enc0_merge_ready_ = false;
        dec0_2win_ready_ = false;
        far_ready_ = false;
        use_c128_x_ = false;
        plan_ = {};
        packed_weights_ = {};
        prepared_ = {};
        invalidate_mode5();
        flow_epoch_ = 0u;
        flow_epoch_wrapped_ = false;
        flow_epoch_advanced_this_frame_ = false;
    }

    void destroy(Gpu& dev) {
        if (cfg_.w64_spin_diag) {
            (void)poll_spin_diag(dev);
        }
        destroy_spin_diag(dev);
        destroy_w64_only(dev);
        if (post_rows_buf_.addr) dev.destroy(post_rows_buf_);
        for (auto& [name, k] : kmap_) {
            (void)name;
            dev.destroy(k);
        }
        kmap_.clear();
        post_rows_words_ = 0u;
        post_rows_cleared_ = false;
        post_rows_cleared_words_ = 0u;
        post_rows_cleared_frame_ = ~0ull;
        turns_basic_ready_ = false;
        turns_d3d_ready_ = false;
        turns_tl_ready_ = false;
        turns_tl_d3d_ready_ = false;
    }

    bool w64_active() const {
        return w64_enabled_ && weights_ready_ && plan_.valid && arena_.addr != 0 && param_buf_.addr != 0;
    }

    bool w64_initialized() const {
        return w64_enabled_ && weights_ready_ && param_buf_.addr != 0;
    }

    bool w64_fidelity_enabled() const {
        return cfg_.w64_fidelity && w64_initialized();
    }

    bool fidelity_post_ready() const {
        return cfg_.w64_fidelity && has_k("post_turns_fidelity");
    }

    bool mode5_l45_active() const {
        return w64_initialized() && mode5_l45_ready_;
    }

    void invalidate_mode5() {
        mode5_since_ = 0u;
        mode5_prev_w64_ = false;
    }

    uint32_t mode5_since() const { return mode5_since_; }

    bool d3d_enc0_ready() const {
        if (!w64_initialized()) return false;
        const bool flow = flow_ready_ && (!plan_.valid || (plan_.flow_mode && flow_buf_.addr != 0));
        return has_k(enc0_active_stem(/*d3d=*/true, flow));
    }

    bool post_turns_active() const {
        return cfg_.post_turns && turns_basic_ready_ && post_rows_buf_.addr != 0;
    }

    bool has_tl_turns_kernel(bool use_d3d_uav) const {
        if (cfg_.w64_fidelity) {
            return has_k("post_turns_fidelity") &&
                   has_k(use_d3d_uav ? "d3d_downsample_tl_turns" : "downsample_tl_turns");
        }
        return !cfg_.post_f32 && has_k("post_turns") &&
               has_k(use_d3d_uav ? "d3d_downsample_tl_turns" : "downsample_tl_turns");
    }

    // Standalone post_turns_fidelity dispatch (rows_addr=0 skips row-counter signaling) for fallback
    // paths that still carry 16 B/px tile_ (e.g., special TL with TLMV/TLO or non-3:2 ratios).
    bool try_record_post_standalone(Gpu& d, const PostPC& pp) const {
        if (!cfg_.w64_fidelity) return false;
        const Kernel* k_post = find_k("post_turns_fidelity");
        if (!k_post) return false;
        PostTurnsPC ppc{};
        ppc.p = pp;
        ppc.rows_addr = 0u;
        ppc.row_y0 = 0u;
        ppc.post_rows_total = 0u;
        const uint32_t gx = turns_div_up(pp.size.x, kPostBlockW);
        const uint32_t gy = turns_div_up(pp.size.y, kPostBlockH);
        if (gx == 0u || gy == 0u) return false;
        d.dispatch(*k_post, &ppc, sizeof(ppc), gx, gy);
        return true;
    }

    const std::string& last_error() const { return last_error_; }

    const Buffer& arena() const { return arena_; }

    const W64LayoutPlan& plan() const { return plan_; }

    const W64Config& config() const { return cfg_; }
    bool has_prepared() const { return prepared_.valid; }
    uint32_t current_flow_epoch() const { return flow_epoch_; }
    bool flow_epoch_wrapped_pending() const { return flow_epoch_wrapped_; }
    // Advances strictly monotonic non-zero flow epoch (decoupled from Engine::frame_ / align_phase).
    uint32_t advance_flow_epoch() {
        const bool wrapped = (flow_epoch_ == 0xffffffffu);
        flow_epoch_ = w64_next_epoch(flow_epoch_);
        if (wrapped) flow_epoch_wrapped_ = true;
        return flow_epoch_;
    }
#ifdef OPENRR_TEST_HOOKS
    void set_flow_epoch_for_test(uint32_t e) { flow_epoch_ = e; flow_epoch_wrapped_ = false; }
#endif

    struct ResolvedKernels {
        bool valid = false;
        uint32_t missing_stage = 0u;
        bool use_d3d = false;
        bool flow = false;
        bool fold = false;
        bool tile_late = false;
        bool tile16 = false;
        bool export_dfn = false;
        bool enc0_used_merge = false;
        const char* enc0_stem = "";
        const char* dec0_1_stem = "";
        std::array<const Kernel*, kStageCount> ks{};
        std::array<bool, kStageCount> stage_fl{};
        std::array<bool, kStageCount> is_2win{};
        std::array<bool, kStageCount> is_far{};
        std::array<bool, kStageCount> is_qk16{};
        std::array<bool, kStageCount> is_vo{};
    };

    bool resolve_frame_kernels(const W64NetInputs& in, ResolvedKernels& rk) const {
        rk = {};
        if (!can_run_frame(in)) return false;

        const bool use_d3d = (in.guides.direct != nullptr) && in.d3d_direct_ok;
        const bool flow = flow_ready_ && plan_.flow_mode && flow_buf_.addr != 0;
        const bool fold = fold_ready_ && weights_folded_;
        const bool far_c32 = far_ready_ && (cfg_.w64_far != 0u);
        const bool enc0_qk16 = (weights_qk16_mask_ & 1u) != 0u;
        const bool enc0_vo = (weights_vo_mask_ & 1u) != 0u;
        const bool d00_qk16 = (weights_qk16_mask_ & 2u) != 0u;
        const bool d00_vo = (weights_vo_mask_ & 2u) != 0u;
        const bool d01_qk16 = (weights_qk16_mask_ & 4u) != 0u;
        const bool d01_vo = (weights_vo_mask_ & 4u) != 0u;
        const bool can_tile16 = in.post_will_be_lite && !in.cap_enabled &&
                                in.edit == DfnEdit::none && !in.display_history;
        const bool tile_late = (in.edit == DfnEdit::loop) || !can_tile16;
        const bool tile16 = !tile_late && can_tile16;
        const bool export_dfn = (in.dfn_out_req != 0) || tile_late || (in.edit == DfnEdit::loop);

        for (uint32_t s = 0u; s < kStageCount; ++s) {
            rk.stage_fl[s] = flow && (plan_.stages[s].chained_in || plan_.stages[s].chained_out);
        }

        bool enc0_used_merge = false;

        if (cfg_.w64_fidelity) {
            for (uint32_t s = 0u; s < kStageCount; ++s) {
                rk.ks[s] = find_k(w8a16_stem_for(s, use_d3d));
            }
            rk.enc0_stem = w8a16_stem_for(0u, use_d3d);
            rk.dec0_1_stem = w8a16_stem_for(15u, false);
        } else {
            // --- Enc0 ---
            const bool fl0 = rk.stage_fl[0];
            const char* enc0_stem = enc0_stem_for(use_d3d, fl0, far_c32, enc0_qk16, enc0_vo);
            rk.is_far[0] = far_c32;
            rk.is_qk16[0] = enc0_qk16;
            rk.is_vo[0] = enc0_vo;
            rk.ks[0] = find_k(enc0_stem);
            rk.enc0_stem = enc0_stem ? enc0_stem : "";

            // --- Enc1 (rr2_x, C=64) ---
            rk.ks[1] = find_k(rk.stage_fl[1] ? "w64_enc1_fl" : "w64_enc1");

            // --- Enc2 (rr2_x, C=96) ---
            rk.ks[2] = find_k(rk.stage_fl[2] ? "w64_enc2_fl" : "w64_enc2");

            // --- Enc3..Dec3_1 (rr2_d default or Mode 5 _hb) ---
            for (uint32_t s = 3u; s <= 9u; ++s) {
                if (rk.stage_fl[s]) {
                    rk.ks[s] = find_k(deep_fl_stem_for(s, mode5_l45_ready_));
                } else {
                    rk.ks[s] = find_k(deep_non_fl_stem_for(s));
                }
            }

            // --- Dec2_0, Dec2_1 (rr2_x, C=96) ---
            rk.ks[10] = find_k(rk.stage_fl[10] ? "w64_dec2_0_fl" : "w64_dec2_0");
            rk.ks[11] = find_k(rk.stage_fl[11] ? "w64_dec2_1_fl" : "w64_dec2_1");

            // --- Dec1_0, Dec1_1 (rr2_x, C=64) ---
            rk.ks[12] = find_k(rk.stage_fl[12] ? "w64_dec1_0_fl" : "w64_dec1_0");
            rk.ks[13] = find_k(rk.stage_fl[13] ? "w64_dec1_1_fl" : "w64_dec1_1");

            // --- Dec0_0 & Dec0_1 (rr2_w, C=32): non-flow under 0x2ffe (chained_in=0, chained_out=0) ---
            const bool fl14 = rk.stage_fl[14];
            const bool fl15 = rk.stage_fl[15];

            if (cfg_.w64_dec0_2win && dec0_2win_ready_ && !fl14) {
                const char* d00_stem = dec0_2win_stem_for(/*is_d01=*/false, far_c32, d00_qk16, d00_vo);
                rk.ks[14] = find_k(d00_stem);
                rk.is_2win[14] = true;
                rk.is_far[14] = far_c32;
                rk.is_qk16[14] = d00_qk16;
                rk.is_vo[14] = d00_vo;
            } else if (!far_c32 && !d00_qk16 && !d00_vo) {
                rk.ks[14] = find_k(fl14 ? "w64_dec0_0_fl" : "w64_dec0_0");
            } else {
                rk.ks[14] = nullptr;
            }

            const char* dec0_1_stem = nullptr;
            if (cfg_.w64_dec0_2win && dec0_2win_ready_ && !fl15) {
                dec0_1_stem = dec0_2win_stem_for(/*is_d01=*/true, far_c32, d01_qk16, d01_vo);
                rk.is_2win[15] = true;
                rk.is_far[15] = far_c32;
                rk.is_qk16[15] = d01_qk16;
                rk.is_vo[15] = d01_vo;
            } else if (!far_c32 && !d01_qk16 && !d01_vo) {
                dec0_1_stem = fl15 ? "w64_dec0_1_fl" : "w64_dec0_1";
            }
            rk.ks[15] = find_k(dec0_1_stem);
            rk.dec0_1_stem = dec0_1_stem ? dec0_1_stem : "";
        }

        for (uint32_t s = 0u; s < kStageCount; ++s) {
            if (!rk.ks[s]) {
                rk.missing_stage = s;
                log_once(kLogW64Missing,
                         "[openrr w64] stage %u kernel missing", s);
                return false;
            }
        }

        rk.valid = true;
        rk.use_d3d = use_d3d;
        rk.flow = flow;
        rk.fold = fold;
        rk.tile_late = tile_late;
        rk.tile16 = tile16;
        rk.export_dfn = export_dfn;
        rk.enc0_used_merge = enc0_used_merge;
        return true;
    }

    // Poll retired spin-cap diagnostic readbacks (no-op when ONR_RR_W64_SPIN_DIAG=0).
    // Returns true if any retired frame latched a spin timeout (caller should invalidate history).
    bool poll_spin_diag(Gpu& d) {
        if (!cfg_.w64_spin_diag) return false;
        bool any_timeout = false;
        for (auto& slot : spin_diag_ring_) {
            if (!slot.pending) continue;
            if (slot.serial != 0u && !d.recording_retired(slot.serial)) continue;
            SpinDiagReadback snap{};
            if (slot.map) std::memcpy(&snap, slot.map, sizeof(snap));
            slot.pending = false;
            if (snap.flow.claimed != 0u) {
                any_timeout = true;
                const uint32_t wx = snap.flow.win_xy & 0xffffu;
                const uint32_t wy = snap.flow.win_xy >> 16u;
                if (log_cb_) {
                    char msg[320];
                    std::snprintf(msg, sizeof(msg),
                                  "[openrr w64] SPIN TIMEOUT (flow64): frame=%llu epoch=%u stage_tag=%u win=(%u,%u) "
                                  "observed=%u expected=%u flag_idx=%u cap=%u; resetting temporal history",
                                  static_cast<unsigned long long>(slot.frame_index),
                                  snap.flow.epoch, snap.flow.stage_tag, wx, wy,
                                  snap.flow.observed, snap.flow.expected, snap.flow.flag_idx, snap.flow.cap);
                    log_cb_(msg);
                }
            }
            if (snap.rows.claimed != 0u) {
                any_timeout = true;
                const uint32_t wx = snap.rows.win_xy & 0xffffu;
                const uint32_t wy = snap.rows.win_xy >> 16u;
                if (log_cb_) {
                    char msg[320];
                    std::snprintf(msg, sizeof(msg),
                                  "[openrr w64] SPIN TIMEOUT (rows64): frame=%llu epoch=%u stage=%u wg=(%u,%u) "
                                  "observed=%u expected=%u row_idx=%u cap=%u; resetting temporal history",
                                  static_cast<unsigned long long>(slot.frame_index),
                                  snap.rows.epoch, snap.rows.stage_tag, wx, wy,
                                  snap.rows.observed, snap.rows.expected, snap.rows.flag_idx, snap.rows.cap);
                    log_cb_(msg);
                }
            }
        }
        if (any_timeout) {
            invalidate_mode5();
        }
        return any_timeout;
    }

    // Copy spin-cap diagnostic slots to a retired host readback slot at end of frame (no-op when disabled).
    void record_spin_diag_copy(Gpu& d, uint64_t frame_index) {
        const bool do_flow = spin_diag_armed_flow_;
        const bool do_rows = spin_diag_armed_rows_;
        const VkDeviceSize rows_off = spin_diag_rows_off_bytes_;
        spin_diag_armed_flow_ = false;
        spin_diag_armed_rows_ = false;
        spin_diag_rows_off_bytes_ = 0u;
        if (!cfg_.w64_spin_diag || (!do_flow && !do_rows)) return;
        (void)poll_spin_diag(d);
        SpinDiagSlot* slot = nullptr;
        for (uint32_t i = 0u; i < kSpinDiagRing; ++i) {
            const uint32_t idx = (spin_diag_cursor_ + i) % kSpinDiagRing;
            if (!spin_diag_ring_[idx].pending) {
                slot = &spin_diag_ring_[idx];
                spin_diag_cursor_ = (idx + 1u) % kSpinDiagRing;
                break;
            }
        }
        if (!slot) return;  // ring full (all in flight); skip without blocking
        if (!slot->rb.addr && !slot->rb.res && !slot->rb.buf) {
            try {
                slot->rb = d.create_readback(sizeof(SpinDiagReadback), &slot->map);
            } catch (...) {
                slot->rb = {};
                slot->map = nullptr;
                return;
            }
            if (!slot->map) {
                d.destroy_readback(slot->rb);
                return;
            }
        }
        std::memset(slot->map, 0, sizeof(SpinDiagReadback));
        d.barrier();
        if (do_flow && flow_buf_.addr) {
            d.copy_recorded(flow_buf_, static_cast<VkDeviceSize>(kFlowSpinDiagWord) * 4u,
                            slot->rb, 0u, sizeof(W64SpinTimeoutDiag));
        }
        if (do_rows && post_rows_buf_.addr) {
            d.copy_recorded(post_rows_buf_, rows_off,
                            slot->rb, sizeof(W64SpinTimeoutDiag), sizeof(W64SpinTimeoutDiag));
        }
        d.flush_readback_host();
        slot->serial = d.recording_serial();
        slot->frame_index = frame_index;
        slot->pending = true;
    }

    bool can_run_frame(const W64NetInputs& in, const char** out_reason = nullptr) const {
        auto rej = [&](const char* r) {
            if (out_reason) *out_reason = r;
            return false;
        };
        if (!w64_active()) return rej("w64_not_active");
        if (!in.fast) return rej("non_fast_mode");
        if (cfg_.w64_fidelity) {
            if (in.lite_active) return rej("standard_mode_on_fidelity_w64");
        } else {
            if (!in.lite_active) return rej("fidelity_mode");
        }
        if (static_cast<uint32_t>(in.frame.render.x) != plan_.render_w ||
            static_cast<uint32_t>(in.frame.render.y) != plan_.render_h ||
            static_cast<uint32_t>(in.frame.output.x) != plan_.output_w ||
            static_cast<uint32_t>(in.frame.output.y) != plan_.output_h) {
            return rej("plan_size_mismatch");
        }
        const bool flow = flow_ready_ && plan_.flow_mode && flow_buf_.addr != 0;
        const bool has_d3d = has_k(enc0_active_stem(/*d3d=*/true, flow));
        const bool has_buf = has_k(enc0_active_stem(/*d3d=*/false, flow));
        const char* enc0_reason = "";
        const bool ok = w64_enc0_supported(
            in.frame, in.guides, in.cap_enabled,
            in.ds2_addr != 0 || in.hist_rw_opt,
            in.prm_addr != 0,
            in.lut_addr != 0,
            has_d3d,
            has_buf,
            in.d3d_direct_ok,
            in.mv_is_display_res,
            enc0_merge_ready_,
            in.pad,
            &enc0_reason);
        if (!ok) {
            if (out_reason) *out_reason = enc0_reason;
            log_once(kLogEnc0Fallback,
                     "[openrr w64] frame unsupported by Wave64 enc0 (%s)", enc0_reason);
        } else if (out_reason) {
            *out_reason = "";
        }
        return ok;
    }

    // Pre-AE host upload of W64 param_buf_ plus zeroing of post_rows_buf_ (2-stage turns)
    // while D3dDevice::dirty_ == false, eliminating mid-frame staged() UAV barriers.
    void upload_params_and_clears(Gpu& d, const W64NetInputs& in, bool run_w64) {
        prepared_ = {};
        post_rows_cleared_ = false;
        post_rows_cleared_words_ = 0u;
        post_rows_cleared_frame_ = ~0ull;
        spin_diag_armed_flow_ = false;
        spin_diag_armed_rows_ = false;
        spin_diag_rows_off_bytes_ = 0u;
        flow_epoch_advanced_this_frame_ = false;

        if (!run_w64) {
            invalidate_mode5();
        } else {
            ParamUpload up{};
            if (prepare_net(in, prepared_, up)) {
                static_assert(sizeof(ParamUpload) ==
                              static_cast<size_t>(kStageCount) * sizeof(W64StageParam) + sizeof(W64Enc0Param));
                d.update(param_buf_, 0u, sizeof(up), &up);
                prepared_.valid = true;
                prepared_.frame_index = in.frame_index;
                if (flow_epoch_wrapped_ && prepared_.flow && flow_buf_.addr && plan_.flow_flag_words > 0u) {
                    zero_buffer_pre_ae(d, flow_buf_, 0u,
                                       static_cast<VkDeviceSize>(plan_.flow_flag_words) * 4u);
                    flow_epoch_wrapped_ = false;
                } else if (cfg_.w64_spin_diag && prepared_.flow && flow_buf_.addr) {
                    zero_buffer_pre_ae(d, flow_buf_,
                                       static_cast<VkDeviceSize>(kFlowSpinDiagWord) * 4u,
                                       sizeof(W64SpinTimeoutDiag));
                }
                if (cfg_.w64_spin_diag && prepared_.flow && flow_buf_.addr) {
                    spin_diag_armed_flow_ = true;
                }
            }
        }

        if (post_turns_active() && in.post_will_be_lite) {
            const PostTurnsPlan tp = compute_post_turns_plan(in.internal, in.frame.output, cfg_.post_band);
            if (tp.supported && post_rows_buf_.addr && post_rows_words_ >= tp.row_counter_words) {
                zero_buffer_pre_ae(d, post_rows_buf_, 0u, static_cast<VkDeviceSize>(tp.row_counter_bytes));
                if (cfg_.w64_spin_diag) {
                    const uint32_t diag_word = align_up_u32(tp.gy_post, kFlowAlignWords);
                    const VkDeviceSize diag_off = static_cast<VkDeviceSize>(diag_word) * 4u;
                    zero_buffer_pre_ae(d, post_rows_buf_, diag_off, sizeof(W64SpinTimeoutDiag));
                    spin_diag_armed_rows_ = true;
                    spin_diag_rows_off_bytes_ = diag_off;
                }
                post_rows_cleared_ = true;
                post_rows_cleared_words_ = tp.row_counter_words;
                post_rows_cleared_frame_ = in.frame_index;
            }
        }
    }

    W64NetResult record_net(Gpu& d, const W64NetInputs& in) {
        W64NetResult res{};
        PreparedNet p{};
        if (prepared_.valid && prepared_.frame_index == in.frame_index && prepared_.reset_net == in.reset_net) {
            p = prepared_;
            prepared_.valid = false;
        } else {
            prepared_.valid = false;
            ParamUpload up{};
            if (!prepare_net(in, p, up)) {
                throw std::runtime_error("[openrr w64] record_net: prepare_net failed (missing kernel or unsupported frame)");
            }
            static_assert(sizeof(ParamUpload) ==
                          static_cast<size_t>(kStageCount) * sizeof(W64StageParam) + sizeof(W64Enc0Param));
            d.update(param_buf_, 0u, sizeof(up), &up);
            if (flow_epoch_wrapped_ && p.flow && flow_buf_.addr && plan_.flow_flag_words > 0u) {
                d.fill_async(flow_buf_, 0u, static_cast<VkDeviceSize>(plan_.flow_flag_words) * 4u, 0u);
                flow_epoch_wrapped_ = false;
            }
        }

        // Single global barrier after pooled_history2 + d3d_ae (also guarantees visibility of
        // pre-AE param_buf_ upload and row-counter clears before Enc0 / post_turns).
        if (in.hist_rw_opt && in.pdst_img) {
            // Transition Point 2 (pre-Enc0): batch global UAV barrier + pdst_img_ UAV -> SRV into 1 call on D3D12.
            if (auto* dx = dynamic_cast<D3dDevice*>(&d)) {
                Image* imgs[1] = {in.pdst_img};
                const bool fw[1] = {false};
                dx->barrier_and_transition_rw_images(imgs, fw, 1u);
            } else {
                d.barrier();
                d.transition_rw_image(*in.pdst_img, false);
            }
        } else {
            d.barrier();
        }

        for (uint32_t s = 0u; s < kStageCount; ++s) {
            // Barrier before stage s:
            //  - When !flow: barrier before every stage s > 0.
            //  - When flow (0x2ffe): global barrier at epoch boundaries (Dec1_0, Dec0_0, Dec0_1)
            //    so L0/L1/L2 are flushed for non-coherent Ep0-skip reads and enc0's pmv2/ero/nond
            //    are visible before Dec0_1 / post_turns.
            if (s > 0u) {
                const bool need_hist_rw_bar = (s == 15u && in.hist_rw_opt);
                const bool need_bar = (!p.flow) || (!plan_.stages[s].chained_in) || need_hist_rw_bar;
                if (s == 15u && in.hist_rw_opt) {
                    // Transition Point 3 (pre-Dec0_1, after enc0 drained): batch global UAV barrier +
                    // pmv2_cur->SRV, hidden->UAV, down->UAV into ONE ResourceBarrier(4) call on D3D12.
                    Image* imgs[3] = {in.pmv2_cur_img, in.hidden_img, in.down_img};
                    const bool fw[3] = {false, true, true};
                    if (auto* dx = dynamic_cast<D3dDevice*>(&d)) {
                        dx->barrier_and_transition_rw_images(imgs, fw, 3u);
                    } else {
                        d.barrier();
                        for (uint32_t ti = 0u; ti < 3u; ++ti) {
                            if (imgs[ti]) d.transition_rw_image(*imgs[ti], fw[ti]);
                        }
                    }
                } else if (need_bar) {
                    d.barrier();
                }
            }

            uint32_t flags = 0u;
            if (p.stage_fl[s]) flags |= kW64FlagFlow;
            if (p.is_qk16[s] && p.is_vo[s]) flags |= kW64FlagFold;
            if (p.is_qk16[s]) flags |= kW64FlagQk16;
            if (p.is_vo[s]) flags |= kW64FlagVo;
            if (p.is_2win[s]) flags |= kW64Flag2Win;
            if (p.is_far[s]) flags |= kW64FlagFar;
            if (s == 0u) {
                if (p.use_d3d) flags |= kW64FlagD3dGuides;
                if (p.enc0_used_merge) flags |= kW64FlagEnc0Merge;
                if (in.reset_net) flags |= kW64FlagHistReset;
                if (in.frame.disocclusion || in.frame.sss || in.frame.responsivity ||
                    in.frame.color_before_transparency || in.frame.depth_of_field ||
                    in.frame.specular_motion) {
                    flags |= kW64FlagWideGuides;
                }
            }
            if (s == 14u || s == 15u) flags |= kW64FlagSkipPad;
            if (s == 15u) {
                if (p.export_dfn) flags |= kW64FlagExportDfn;
                if (!p.tile_late) flags |= kW64FlagWriteTile16;
                if (p.tile_late) flags |= (kW64FlagWriteAniso | kW64FlagWriteAjab);
                if (in.hist_rw_opt) flags |= kW64FlagHistRw;
            }

            W64DispatchPC pc{};
            pc.param_addr = param_buf_.addr + static_cast<uint64_t>(s) * sizeof(W64StageParam);
            pc.weight_addr = weight_bufs_[s].addr;
            pc.arena_addr = arena_.addr;
            pc.flow_addr = flow_buf_.addr;
            if (s == 0u) {
                pc.extra0_addr = p.enc0_param_addr;
            } else if (s == 15u) {
                pc.extra0_addr = p.tile_late ? 0u : in.tile_addr;
                pc.extra1_addr = p.export_dfn ? in.dfn_out_addr : 0u;
            }
            pc.stage_flags = flags;
            pc.epoch = p.epoch;

            const uint32_t raw_gx = p.grid_x[s];
            const uint32_t gx = p.is_2win[s] ? div_up(raw_gx, 2u) : raw_gx;
            const uint32_t gy = p.grid_y[s];
            d.dispatch(*p.ks[s], &pc, sizeof(pc), gx, gy, 1u);
        }

        // Trailing barrier after Dec0_1 before post / dfn_export.
        d.barrier();

        // Advance Mode 5 warm-up counter only after recording the W64 frame.
        if (plan_.level_h[5] < 2u) {
            invalidate_mode5();
        } else {
            const uint32_t base_since = (p.mode5_reset || !mode5_prev_w64_) ? 0u : mode5_since_;
            mode5_since_ = (base_since < 0xffffffffu) ? (base_since + 1u) : base_since;
            mode5_prev_w64_ = true;
        }

        res.ran = true;
        res.w64_fidelity = cfg_.w64_fidelity;
        res.tile_late = p.tile_late;
        res.tile16 = p.tile16;
        res.flow = p.flow;
        res.chain_mask = p.flow ? plan_.chain_mask : 0u;
        res.dec0_2win = p.is_2win[14] && p.is_2win[15];
        res.mode5_l45 = p.mode5_l45;
        res.mode5_half_active = p.mode5_half_active;
        res.enc0_stem = p.enc0_stem;
        res.dec0_1_stem = p.dec0_1_stem;
        return res;
    }

    // Attempts to record post + downsample (or downsample_tl when TLMV=0, TLO=0, !post_f32)
    // as interleaved 2-stage row-strip turns. Uses kmap_ loaded with subgroup=(is_gfx12_ ? 64u : 0u)
    // so Vulkan/LLPC get exact Wave64 subgroup compilation (kernels.cpp subgroup_of() returns 0 for turns stems).
    bool try_record_post_turns(Gpu& d, const PostPC& pp, const DownsamplePC& ds,
                               bool fast, bool lite_post, bool has_transparency,
                               bool has_display_history, bool has_capture,
                               bool use_d3d_uav, uint64_t frame_index,
                               const DownsampleTlPC* dtl = nullptr,
                               bool has_tlmv = false, bool has_tlo = false,
                               uint64_t tl_zero_addr = 0,
                               uint32_t tl_zero_epoch = 0,
                               uint32_t tl_zero_tiles_x = 0) {
        const PostTurnsPlan tp = compute_post_turns_plan(pp.size, ds.out_size, cfg_.post_band);
        const bool pre_cleared = post_rows_cleared_ &&
                                 post_rows_cleared_frame_ == frame_index &&
                                 tp.supported &&
                                 post_rows_cleared_words_ >= tp.row_counter_words;
        post_rows_cleared_ = false;
        post_rows_cleared_words_ = 0u;
        post_rows_cleared_frame_ = ~0ull;

        if (!cfg_.post_turns || !post_rows_buf_.addr) {
            return false;
        }

        PostTurnsOptions opts{};
        opts.fast = fast;
        opts.lite_post = lite_post;
        opts.has_transparency = has_transparency;
        opts.has_transparency_motion = has_tlmv;
        opts.has_transparency_opacity = has_tlo;
        opts.has_display_history = has_display_history;
        opts.has_capture = has_capture;
        opts.use_d3d_uav = use_d3d_uav;
        opts.use_f32 = cfg_.post_f32;
        opts.use_fidelity = cfg_.w64_fidelity && !lite_post;
        opts.rows_already_cleared = pre_cleared;
        opts.band_post_rows = cfg_.post_band;
        opts.rows_addr = post_rows_buf_.addr;
        opts.rows_buf = &post_rows_buf_;
        opts.rows_off = 0u;
        const bool had_w64_epoch = flow_epoch_advanced_this_frame_;
        flow_epoch_advanced_this_frame_ = false;
        opts.diag_epoch = cfg_.w64_spin_diag
            ? ((had_w64_epoch && flow_epoch_ != 0u) ? flow_epoch_ : advance_flow_epoch())
            : 0u;
        opts.dtl = dtl;
        opts.tl_zero_addr = tl_zero_addr;
        opts.tl_zero_epoch = tl_zero_epoch;
        opts.tl_zero_tiles_x = tl_zero_tiles_x;

        return record_turns_from_kmap(d, pp, ds, opts);
    }

private:
    struct alignas(16) ParamUpload {
        std::array<W64StageParam, kStageCount> stages;
        W64Enc0Param enc0;
    };

    struct PreparedNet {
        bool valid = false;
        uint64_t frame_index = ~0ull;
        bool reset_net = false;
        bool use_d3d = false;
        bool flow = false;
        bool fold = false;
        bool tile_late = false;
        bool tile16 = false;
        bool export_dfn = false;
        bool enc0_used_merge = false;
        bool mode5_l45 = false;
        bool mode5_reset = false;
        bool mode5_half_active = false;
        uint32_t epoch = 0u;
        uint64_t enc0_param_addr = 0u;
        const char* enc0_stem = "";
        const char* dec0_1_stem = "";
        std::array<const Kernel*, kStageCount> ks{};
        std::array<bool, kStageCount> stage_fl{};
        std::array<bool, kStageCount> is_2win{};
        std::array<bool, kStageCount> is_far{};
        std::array<bool, kStageCount> is_qk16{};
        std::array<bool, kStageCount> is_vo{};
        std::array<uint32_t, kStageCount> grid_x{};
        std::array<uint32_t, kStageCount> grid_y{};
    };

    static void zero_buffer_pre_ae(Gpu& d, const Buffer& b, VkDeviceSize off, VkDeviceSize bytes) {
        if (!bytes) return;
        static constexpr uint32_t kZeroWords[1024] = {};
        if (bytes <= sizeof(kZeroWords) && (off & 3u) == 0u && (bytes & 3u) == 0u) {
            d.update(b, off, bytes, kZeroWords);
        } else {
            d.fill_async(b, off, bytes, 0u);
        }
    }

    bool prepare_net(const W64NetInputs& in, PreparedNet& out, ParamUpload& up) {
        out = {};
        ResolvedKernels rk{};
        if (!resolve_frame_kernels(in, rk)) return false;

        if (in.deep_on && in.deep_mode != 0 && !(mode5_l45_ready_ && in.deep_mode == 5)) {
            log_once(kLogDeepBypass,
                     "[openrr w64] bypassing deep_mode=%d reuse (running full-frame Wave64)",
                     in.deep_mode);
        }

        const bool use_d3d = rk.use_d3d;
        const bool flow = rk.flow;
        const bool fold = rk.fold;
        const bool tile_late = rk.tile_late;
        const bool tile16 = rk.tile16;
        const bool export_dfn = rk.export_dfn;
        const bool enc0_used_merge = rk.enc0_used_merge;

        out.ks = rk.ks;
        out.stage_fl = rk.stage_fl;
        out.is_2win = rk.is_2win;
        out.is_far = rk.is_far;
        out.is_qk16 = rk.is_qk16;
        out.is_vo = rk.is_vo;
        out.enc0_stem = rk.enc0_stem;
        out.dec0_1_stem = rk.dec0_1_stem;

        // Strictly monotonic non-zero epoch decoupled from Engine::frame_ so align_phase()
        // resets never reuse an epoch already present in flow_buf_.
        const uint32_t epoch = advance_flow_epoch();
        flow_epoch_advanced_this_frame_ = true;
        const uint32_t shift_b = stage_shift(W64Stage::Dec0_1, static_cast<uint32_t>(in.frame_index));
        const int32_t sh_bx = static_cast<int32_t>(shift_b & 0xffffu);
        const int32_t sh_by = static_cast<int32_t>(shift_b >> 16u);

        const bool mode5_on = mode5_l45_ready_ && plan_.mode5_l45 && flow;
        const bool mode5_reset = in.reset_net || !mode5_prev_w64_ || (plan_.level_h[5] < 2u);
        const uint32_t eff_since = mode5_reset ? 0u : mode5_since_;
        const bool mode5_half = mode5_on && !mode5_reset && (eff_since >= kMode5DeepGuard);
        const W64Mode5RowBounds m5 = mode5_on
            ? w64_mode5_row_bounds(plan_, in.frame_index, mode5_half)
            : W64Mode5RowBounds{};

        // Fill 16 x W64StageParam + W64Enc0Param into a single contiguous staging array.
        W64FillOptions fopts{};
        fopts.epoch_override = epoch;
        fopts.k_scale = packed_weights_.head_k_scale;
        fopts.k_tanh = packed_weights_.head_k_tanh;
        fopts.s_dfn = static_cast<uint32_t>(f32_to_fp16(packed_weights_.s0[static_cast<uint32_t>(W64Stage::Dec0_1)]));
        fopts.dfn_stride = static_cast<uint32_t>(in.pad.x);
        fopts.skip_pad = true;
        fopts.mode5_half_active = m5.active;
        for (uint32_t s = 0u; s < kStageCount; ++s) {
            const uint32_t h0 = f32_to_fp16(packed_weights_.s0[s]);
            const uint32_t h1 = f32_to_fp16(packed_weights_.s1[s]);
            const uint32_t h2 = f32_to_fp16(packed_weights_.s2[s]);
            const uint32_t h3 = f32_to_fp16(packed_weights_.s3[s]);
            fopts.s0_s1[s] = h0 | (h1 << 16u);
            fopts.s2_s3[s] = h2 | (h3 << 16u);
        }

        w64_fill_stage_params(plan_, in.frame_index, up.stages, fopts);

        // If layout was built with enc0_merge=true but this frame fell back to non-merge enc0
        // (e.g. D3D_GUIDES without merge shader), redirect enc1 input to enc0.out (live through dec0_0).
        if (plan_.enc0_merge && !enc0_used_merge) {
            up.stages[1].in_off = up.stages[0].out_off;
            up.stages[1].in_off_hi = up.stages[0].out_off_hi;
        }

        up.stages[15].row_base = 0u;
        up.stages[15].row_count = 0u;
        up.stages[15].dec0_rows_addr = 0u;

        // Match Engine::record_net() exact Dec0_0 live region (covers shifted Dec0_1 taps).
        {
            const int32_t lh = std::max(8 * ((in.frame.render.y + sh_by + 7) / 8) - sh_by, sh_by + 1);
            const int32_t lw = std::max(8 * ((in.frame.render.x + sh_bx + 7) / 8) - sh_bx, sh_bx + 1);
            up.stages[14].live_w = (lw < in.pad.x) ? static_cast<uint32_t>(lw) : 0u;
            up.stages[14].live_h = (lh < in.pad.y) ? static_cast<uint32_t>(lh) : 0u;
        }

        // Dec0_1 auxiliary output BDAs.
        {
            auto& d01 = up.stages[15];
            d01.mvf_addr = in.mvf_addr;
            d01.hidden_addr = in.hidden_cur_addr;
            d01.aniso_addr = tile_late ? in.aniso_addr : 0u;
            d01.ajab_addr = tile_late ? in.ajab_addr : 0u;
        }

        const uint64_t enc0_param_addr = param_buf_.addr + static_cast<uint64_t>(sizeof(up.stages));
        up.stages[0].ext_param_addr = enc0_param_addr;

        // Fill W64Enc0Param.
        auto& ep = up.enc0;
        if (use_d3d) {
            ep.guide_tab_addr = in.gtab_addr;
        } else {
            ep.color_addr = in.guides.color;
            ep.albedo_addr = in.guides.albedo;
            ep.spec_addr = in.guides.spec;
            ep.normals_addr = in.guides.normals;
            ep.rough_addr = in.guides.rough;
            ep.depth_addr = in.guides.depth;
            ep.mv_addr = in.guides.mv;
            ep.hit_addr = in.guides.hit;
        }
        ep.pm1_addr = in.pm1_addr;
        ep.hidden_addr = in.hidden_old_addr;
        ep.ds_addr = in.down_old_addr;
        ep.ds2_addr = in.ds2_addr;
        ep.expo_addr = in.expo_addr;
        ep.prm_addr = in.prm_addr;
        ep.tab_addr = in.tab_addr;
        ep.lut_addr = in.lut_addr;
        ep.pmv2_addr = in.pmv2_cur_addr;
        ep.ero_addr = in.ero_addr;
        ep.nond_addr = in.nond_addr;
        ep.dfn_addr = 0u;  // rr2_guide() writes gOutOff/gHalfOff directly in Arena.
        ep.disocc_addr = in.frame.disocclusion;
        ep.sss_addr = in.frame.sss;
        ep.resp_addr = in.frame.responsivity;
        ep.cbt_addr = in.frame.color_before_transparency;
        ep.dof_addr = in.frame.depth_of_field;
        ep.smv_addr = in.frame.specular_motion;
        ep.aux_attr_addr = 0u;
        ep.subrect_x = 0;
        ep.subrect_y = 0;
        ep.render_w = in.frame.render.x;
        ep.render_h = in.frame.render.y;
        ep.pad_w = in.pad.x;
        ep.pad_h = in.pad.y;
        ep.hist_w = in.internal.x;
        ep.hist_h = in.internal.y;
        ep.ds_w = in.ds.x;
        ep.ds_h = in.ds.y;
        ep.ds2_w = in.ds2.x;
        ep.ds2_h = in.ds2.y;
        ep.hist_off = (in.reset_net ? kW64HistDisabled : 0u) | (in.has_opt_tab ? kW64HistOptTable : 0u);
        ep.frame8 = static_cast<uint32_t>(in.frame_index % 8ull);
        ep.opt_flags = in.frame.no_hit ? 1u : 0u;
        ep.enc0_flags = (in.reset_net ? kW64Enc0HistReset : 0u)
                      | (in.frame.mv_jittered ? kW64Enc0MvJittered : 0u)
                      | (in.frame.disocclusion ? kW64Enc0HasDisocc : 0u)
                      | (in.frame.sss ? kW64Enc0HasSss : 0u)
                      | (in.frame.responsivity ? kW64Enc0HasResp : 0u)
                      | (in.frame.color_before_transparency ? kW64Enc0HasCbt : 0u)
                      | (in.frame.depth_of_field ? kW64Enc0HasDof : 0u)
                      | (in.frame.specular_motion ? kW64Enc0HasSmv : 0u)
                      | ((!in.frame.no_hit && !in.frame.specular_motion && in.guides.hit) ? kW64Enc0HasHit : 0u)
                      | (in.hist_rw_opt ? kW64Enc0HistTex : 0u)
                      | ((in.hist_rw_opt && (in.frame_index & 1ull) != 0ull) ? kW64Enc0HistCur1 : 0u);
        ep.jitter[0] = in.frame.jitter[0];
        ep.jitter[1] = in.frame.jitter[1];
        ep.prev_jitter[0] = in.prev_jitter[0];
        ep.prev_jitter[1] = in.prev_jitter[1];
        ep.mv_scale[0] = in.frame.mv_scale[0];
        ep.mv_scale[1] = in.frame.mv_scale[1];
        ep.mv_offset[0] = in.mv_offset[0];
        ep.mv_offset[1] = in.mv_offset[1];
        ep.exposure_scale = 0.0f;       // read expo_addr[0]
        ep.prev_exposure_scale = 0.0f;  // read expo_addr[1]
        ep.depth_sign = in.frame.depth_sign;
        if (in.w2v) std::memcpy(ep.world_to_view, in.w2v, sizeof(ep.world_to_view));
        if (in.v2c) std::memcpy(ep.view_to_clip, in.v2c, sizeof(ep.view_to_clip));
        if (in.prev_w2v) std::memcpy(ep.prev_world_to_view, in.prev_w2v, sizeof(ep.prev_world_to_view));
        if (in.prev_v2c) std::memcpy(ep.prev_view_to_clip, in.prev_v2c, sizeof(ep.prev_view_to_clip));
        if (in.enc0_scalars) std::memcpy(ep.enc0_scalars, in.enc0_scalars, sizeof(ep.enc0_scalars));

        // Inline hot enc0_block() scalars & reflection matrices into W64Enc0Param so rr2_gather64
        // reads them directly from ep (eliminating prm_addr pointer chasing).
        {
            static constexpr float kIdent[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            static constexpr float kPersp[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, -0.1f, 0};
            static constexpr float kZero4[4] = {};
            const Enc0BlockInput bi{
                in.frame.render, in.internal, in.ds,
                {in.frame.jitter[0], in.frame.jitter[1]},
                {in.prev_jitter[0], in.prev_jitter[1]},
                {in.frame.mv_scale[0], in.frame.mv_scale[1]},
                {in.mv_offset[0], in.mv_offset[1]},
                in.w2v ? in.w2v : kIdent,
                in.v2c ? in.v2c : kPersp,
                in.prev_w2v ? in.prev_w2v : kIdent,
                in.prev_v2c ? in.prev_v2c : kPersp,
                in.enc0_scalars ? in.enc0_scalars : kZero4,
                in.frame.depth_sign,
            };
            const auto blk = enc0_block(bi);
            auto blk_f = [&](uint32_t cb) -> float {
                float v = 0.0f;
                const uint32_t w = blk[(cb - 0x160u) >> 2u];
                std::memcpy(&v, &w, sizeof(v));
                return v;
            };
            ep.cam_pos[0] = blk_f(0x3d8u);
            ep.cam_pos[1] = blk_f(0x3dcu);
            ep.cam_pos[2] = blk_f(0x3e0u);
            ep.depth_proj[0] = blk_f(0x44cu);
            ep.depth_proj[1] = blk_f(0x450u);
            ep.depth_proj[2] = blk_f(0x45cu);
            ep.depth_proj[3] = blk_f(0x460u);
            ep.enc0_scalars[0] = blk_f(0x39cu);
            ep.enc0_scalars[1] = blk_f(0x3a0u);
            ep.enc0_scalars[2] = blk_f(0x3a4u);
            ep.enc0_scalars[3] = blk_f(0x3a8u);
            ep.mv_xform[0] = blk_f(0x320u);
            ep.mv_xform[1] = blk_f(0x324u);
            ep.mv_xform[2] = blk_f(0x328u);
            ep.mv_xform[3] = blk_f(0x32cu);
            ep.scale_ri[0] = blk_f(0x2f8u);
            ep.scale_ri[1] = blk_f(0x2fcu);
            ep.scale_ri[2] = blk_f(0x300u);
            ep.scale_ri[3] = blk_f(0x304u);
            ep.inv_ri[0] = blk_f(0x308u);
            ep.inv_ri[1] = blk_f(0x30cu);
            ep.inv_ri[2] = blk_f(0x310u);
            ep.inv_ri[3] = blk_f(0x314u);
            ep.hid_ds[0] = blk_f(0x318u);
            ep.hid_ds[1] = blk_f(0x31cu);
            ep.hid_ds[2] = blk_f(0x360u);
            ep.hid_ds[3] = blk_f(0x364u);
            ep.opt_g[0] = blk_f(0x3acu);
            ep.opt_g[1] = blk_f(0x3b0u);
            ep.opt_g[2] = blk_f(0x590u);
            ep.opt_g[3] = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) {
                ep.refl_e[i] = blk_f(0x4e4u + 4u * i);
            }
            ep.refl_fm[0]  = blk_f(0x524u);
            ep.refl_fm[1]  = blk_f(0x534u);
            ep.refl_fm[2]  = blk_f(0x544u);
            ep.refl_fm[3]  = blk_f(0x554u);
            ep.refl_fm[4]  = blk_f(0x528u);
            ep.refl_fm[5]  = blk_f(0x538u);
            ep.refl_fm[6]  = blk_f(0x548u);
            ep.refl_fm[7]  = blk_f(0x558u);
            ep.refl_fm[8]  = blk_f(0x530u);
            ep.refl_fm[9]  = blk_f(0x540u);
            ep.refl_fm[10] = blk_f(0x550u);
            ep.refl_fm[11] = blk_f(0x560u);
        }

        out.reset_net = in.reset_net;
        out.use_d3d = use_d3d;
        out.flow = flow;
        out.fold = fold;
        out.tile_late = tile_late;
        out.tile16 = tile16;
        out.export_dfn = export_dfn;
        out.enc0_used_merge = enc0_used_merge;
        out.mode5_l45 = mode5_on;
        out.mode5_reset = mode5_reset;
        out.mode5_half_active = m5.active;
        out.epoch = epoch;
        out.enc0_param_addr = enc0_param_addr;
        for (uint32_t s = 0u; s < kStageCount; ++s) {
            out.grid_x[s] = up.stages[s].grid_x;
            out.grid_y[s] = mode5_on ? (m5.wy_hi[s] - m5.wy_lo[s]) : up.stages[s].grid_y;
        }
        return true;
    }

    enum LogBit : uint32_t {
        kLogTurnsMissing       = 1u << 0,
        kLogTurnsInit          = 1u << 1,
        kLogNonGfx12           = 1u << 2,
        kLogW64Missing         = 1u << 3,
        kLogWeightFail         = 1u << 4,
        kLogAllocFail          = 1u << 5,
        kLogW64Init            = 1u << 6,
        kLogOverflow           = 1u << 7,
        kLogSized              = 1u << 8,
        kLogEnc0Fallback       = 1u << 9,
        kLogDeepBypass         = 1u << 10,
        kLogD3dSpecialFallback = 1u << 11,
        kLogFarFallback        = 1u << 12,
        kLogMergeFallback      = 1u << 14,
        kLogFlowFallback       = 1u << 16,
        kLogFoldFallback       = 1u << 17,
        kLogXFallback          = 1u << 18,
        kLogFlowBarrierForced  = 1u << 19,
        kLogSpinDiagUnbuilt    = 1u << 20,
    };

    void log_once(uint32_t bit, const char* fmt, ...) const {
        if ((logged_mask_ & bit) != 0u) return;
        logged_mask_ |= bit;
        if (!log_cb_) return;
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        log_cb_(buf);
    }

    bool has_k(const char* stem) const {
        return stem && kmap_.count(stem) != 0u;
    }

    const Kernel* find_k(const char* stem) const {
        if (!stem) return nullptr;
        const auto it = kmap_.find(stem);
        return (it != kmap_.end()) ? &it->second : nullptr;
    }

    static const char* enc0_stem_for(bool d3d, bool fl, bool far_c32, bool qk16, bool vo) {
        if (fl) {
            if (!far_c32 && !qk16 && !vo) return d3d ? "w64_enc0_d3d_fl" : "w64_enc0_fl";
            if ( far_c32 &&  qk16 && !vo) return d3d ? "w64_enc0_d3d_fl_far_qk16" : "w64_enc0_fl_far_qk16";
            return nullptr;
        }
        if (!far_c32 && !qk16 && !vo) return d3d ? "w64_enc0_d3d" : "w64_enc0";
        return nullptr;
    }

    static const char* dec0_2win_stem_for(bool is_d01, bool far_c32, bool qk16, bool vo) {
        if (!far_c32 && !qk16 && !vo) return is_d01 ? "w64_dec0_1_2win" : "w64_dec0_0_2win";
        if ( far_c32 &&  qk16 && !vo) return is_d01 ? "w64_dec0_1_2win_far_qk16" : "w64_dec0_0_2win_far_qk16";
        return nullptr;
    }

    static const char* deep_fl_stem_for(uint32_t stage, bool mode5_hb = false) {
        if (mode5_hb) {
            switch (stage) {
                case 3u: return "w64_enc3_fl";
                case 4u: return "w64_enc4_fl_hb";
                case 5u: return "w64_enc5_fl_hb";
                case 6u: return "w64_dec4_0_fl_hb";
                case 7u: return "w64_dec4_1_fl_hb";
                case 8u: return "w64_dec3_0_fl_hb";
                case 9u: return "w64_dec3_1_fl";
                default: return nullptr;
            }
        }
        switch (stage) {
            case 3u: return "w64_enc3_fl";
            case 4u: return "w64_enc4_fl";
            case 5u: return "w64_enc5_fl";
            case 6u: return "w64_dec4_0_fl";
            case 7u: return "w64_dec4_1_fl";
            case 8u: return "w64_dec3_0_fl";
            case 9u: return "w64_dec3_1_fl";
            default: return nullptr;
        }
    }

    static const char* deep_non_fl_stem_for(uint32_t stage) {
        switch (stage) {
            case 3u: return "w64_enc3";
            case 4u: return "w64_enc4";
            case 5u: return "w64_enc5";
            case 6u: return "w64_dec4_0";
            case 7u: return "w64_dec4_1";
            case 8u: return "w64_dec3_0";
            case 9u: return "w64_dec3_1";
            default: return nullptr;
        }
    }

    static const char* w8a16_stem_for(uint32_t stage, bool use_d3d) {
        switch (stage) {
            // 0xfffe: keep enc0 on W8A8 (w64_enc0{,_d3d}_fl) to match RTX 5090 310.9.1.0 recurrent fixed point
            // while running stages 1..15 in W8A16 and post_turns_fidelity with RGBA16F history.
            case 0u:  return use_d3d ? "w64_enc0_d3d_fl" : "w64_enc0_fl";
            case 1u:  return "w64_enc1_fl_w8a16";
            case 2u:  return "w64_enc2_fl_w8a16";
            case 3u:  return "w64_enc3_fl_w8a16";
            case 4u:  return "w64_enc4_fl_w8a16";
            case 5u:  return "w64_enc5_fl_w8a16";
            case 6u:  return "w64_dec4_0_fl_w8a16";
            case 7u:  return "w64_dec4_1_fl_w8a16";
            case 8u:  return "w64_dec3_0_fl_w8a16";
            case 9u:  return "w64_dec3_1_fl_w8a16";
            case 10u: return "w64_dec2_0_fl_w8a16";
            case 11u: return "w64_dec2_1_fl_w8a16";
            case 12u: return "w64_dec1_0_fl_w8a16";
            case 13u: return "w64_dec1_1_fl_w8a16";
            case 14u: return "w64_dec0_0_w8a16";
            case 15u: return "w64_dec0_1_w8a16";
            default:  return nullptr;
        }
    }

    const char* enc0_active_stem(bool d3d, bool fl) const {
        if (cfg_.w64_fidelity) {
            if (!fl) return nullptr;
            return w8a16_stem_for(0u, d3d);
        }
        const bool enc0_qk16 = (weights_qk16_mask_ & 1u) != 0u;
        const bool enc0_vo = (weights_vo_mask_ & 1u) != 0u;
        const bool enc0_far = far_ready_ && (cfg_.w64_far != 0u);
        return enc0_stem_for(d3d, fl, enc0_far, enc0_qk16, enc0_vo);
    }

    // Loads one SPIR-V kernel into kmap_. Missing files record last_error_ and return false
    // so callers can enforce required vs optional policy. Any exception thrown by dev.load()
    // (including strict "required ACO: ..." or pipeline compilation failures) is NEVER swallowed:
    // it is recorded into last_error_, logged, and rethrown fail-closed.
    bool load_one_kmap(Gpu& dev, const char* stem, uint32_t subgroup) {
        if (kmap_.count(stem)) return true;
        const auto p = u8_to_path(shader_dir_) / u8_to_path(std::string(stem) + ".spv");
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) {
            last_error_ = std::string("[openrr w64] missing shader: ") + stem + ".spv in " + shader_dir_;
            return false;
        }
        try {
            kmap_.emplace(stem, dev.load(path_to_u8(p), subgroup));
            return true;
        } catch (const std::exception& e) {
            last_error_ = std::string("[openrr w64] failed to load ") + stem + ".spv: " + e.what();
            if (log_cb_) log_cb_(last_error_.c_str());
            throw;
        }
    }

    void load_turns_kernels(Gpu& dev) {
        const uint32_t sg = is_gfx12_ ? 64u : 0u;
        const char* p_name = cfg_.w64_fidelity
            ? "post_turns_fidelity"
            : (cfg_.post_f32 ? "post_turns_f32" : "post_turns");
        const char* db_name = (cfg_.w64_fidelity || cfg_.post_f32) ? "downsample_turns_f32" : "downsample_turns";
        const char* dd_name = (cfg_.w64_fidelity || cfg_.post_f32) ? "d3d_downsample_turns_f32" : "d3d_downsample_turns";

        const bool p_ok = load_one_kmap(dev, p_name, sg);
        const bool db_ok = load_one_kmap(dev, db_name, sg);
        const bool dd_ok = load_one_kmap(dev, dd_name, sg);
        turns_d3d_ready_ = dd_ok;
        turns_basic_ready_ = p_ok && (db_ok || dd_ok);
        turns_tl_ready_ = false;
        turns_tl_d3d_ready_ = false;
        if (p_ok && (!cfg_.post_f32 || cfg_.w64_fidelity)) {
            const std::string saved_err = last_error_;
            const bool tl_buf_ok = load_one_kmap(dev, "downsample_tl_turns", sg);
            const bool tl_d3d_ok = load_one_kmap(dev, "d3d_downsample_tl_turns", sg);
            (void)load_one_kmap(dev, "downsample_tl_turns_dlaa", sg);
            (void)load_one_kmap(dev, "d3d_downsample_tl_turns_dlaa", sg);
            turns_tl_ready_ = tl_buf_ok || tl_d3d_ok;
            turns_tl_d3d_ready_ = tl_d3d_ok;
            if (turns_basic_ready_) last_error_ = saved_err;
        }
    }

    bool load_w64_kernels(Gpu& dev) {
        use_c128_x_ = false;
        if (cfg_.w64_fidelity) {
            if (!cfg_.w64_flow) {
                last_error_ = "[openrr w64] Wave64 W8A16 Fidelity requires ONR_RR_W64_FLOW=1";
                return false;
            }
            if (!load_one_kmap(dev, w8a16_stem_for(0u, false), 64u)) return false;
            if (allow_d3d_enc0_ && !load_one_kmap(dev, w8a16_stem_for(0u, true), 64u)) return false;
            for (uint32_t s = 1u; s < kStageCount; ++s) {
                if (!load_one_kmap(dev, w8a16_stem_for(s, false), 64u)) return false;
            }
            flow_ready_ = true;
            mode5_l45_ready_ = false;
            qk16_mask_ready_ = 0u;
            vo_mask_ready_ = 0u;
            fold_ready_ = false;
            far_ready_ = false;
            dec0_2win_ready_ = false;
            enc0_merge_ready_ = false;
            return true;
        }
        const uint8_t qk16_mask = static_cast<uint8_t>(cfg_.w64_qk16_mask & 0x7u);
        const uint8_t vo_mask = static_cast<uint8_t>(cfg_.w64_vo_mask & 0x7u);
        const bool any_qk16 = (qk16_mask != 0u);
        const bool any_vo = (vo_mask != 0u);
        const bool far_c32 = (cfg_.w64_far != 0u);

        // Fail-closed config compatibility validation before loading any shader.
        if (cfg_.w64_deep == W64DeepMode::X) {
            last_error_ = "[openrr w64] ONR_RR_W64_DEEP=x retired (dead ablation shaders removed)";
            return false;
        }
        if (cfg_.w64_enc0_merge) {
            last_error_ = "[openrr w64] ONR_RR_W64_ENC0_MERGE=1 retired (dead ablation shaders removed)";
            return false;
        }
        if (any_vo || !cfg_.w64_foldfit_dir.empty()) {
            last_error_ = "[openrr w64] retired FOLD/VO/FOLDFIT ablation requested (only Full and QC-1 far+qk16 are shipped)";
            return false;
        }
        if (cfg_.w64_far >= 2u) {
            last_error_ = "[openrr w64] ONR_RR_W64_FAR=2 retired (only Full and QC-1 far=1+qk16=all are shipped)";
            return false;
        }
        if (cfg_.w64_mode5_l45 && !cfg_.w64_flow) {
            last_error_ = "[openrr w64] ONR_RR_W64_MODE5_L45=1 requires ONR_RR_W64_FLOW=1";
            return false;
        }
        if (far_c32 || any_qk16) {
            if (!cfg_.w64_flow || !cfg_.w64_dec0_2win || !far_c32 || qk16_mask != 0x7u) {
                last_error_ = "[openrr w64] unsupported/unshipped Quality variant (supported: Full or QC-1 far=1+qk16=all+flow=1+dec0_2win=1)";
                return false;
            }
        }

        const bool enc0_qk16 = (qk16_mask & 1u) != 0u;
        const bool d00_qk16 = (qk16_mask & 2u) != 0u;
        const bool d01_qk16 = (qk16_mask & 4u) != 0u;

        // Load ONLY the kernels required by the active cfg_ (Full loads 0 extra pipelines).
        if (cfg_.w64_flow) {
            const char* e0_buf = enc0_stem_for(/*d3d=*/false, /*fl=*/true, far_c32, enc0_qk16, false);
            if (!e0_buf || !load_one_kmap(dev, e0_buf, 64u)) return false;
            if (allow_d3d_enc0_) {
                const char* e0_d3d = enc0_stem_for(/*d3d=*/true, /*fl=*/true, far_c32, enc0_qk16, false);
                if (!e0_d3d || !load_one_kmap(dev, e0_d3d, 64u)) return false;
            }
            if (!load_one_kmap(dev, "w64_enc1_fl", 64u) || !load_one_kmap(dev, "w64_enc2_fl", 64u)) return false;
            for (uint32_t s = 3u; s <= 9u; ++s) {
                const char* stem = deep_fl_stem_for(s, cfg_.w64_mode5_l45);
                if (!stem || !load_one_kmap(dev, stem, 64u)) return false;
            }
            if (!load_one_kmap(dev, "w64_dec2_0_fl", 64u) || !load_one_kmap(dev, "w64_dec2_1_fl", 64u) ||
                !load_one_kmap(dev, "w64_dec1_0_fl", 64u) || !load_one_kmap(dev, "w64_dec1_1_fl", 64u)) {
                return false;
            }

            if (cfg_.w64_dec0_2win) {
                const char* d00 = dec0_2win_stem_for(/*is_d01=*/false, far_c32, d00_qk16, false);
                const char* d01 = dec0_2win_stem_for(/*is_d01=*/true, far_c32, d01_qk16, false);
                if (!d00 || !d01 || !load_one_kmap(dev, d00, 64u) || !load_one_kmap(dev, d01, 64u)) return false;
            } else {
                if (!load_one_kmap(dev, "w64_dec0_0", 64u) || !load_one_kmap(dev, "w64_dec0_1", 64u)) return false;
            }
            flow_ready_ = true;
            mode5_l45_ready_ = cfg_.w64_mode5_l45;
        } else {
            if (!load_one_kmap(dev, "w64_enc0", 64u)) return false;
            if (allow_d3d_enc0_ && !load_one_kmap(dev, "w64_enc0_d3d", 64u)) return false;
            if (!load_one_kmap(dev, "w64_enc1", 64u) || !load_one_kmap(dev, "w64_enc2", 64u)) return false;
            for (uint32_t s = 3u; s <= 9u; ++s) {
                const char* stem = deep_non_fl_stem_for(s);
                if (!stem || !load_one_kmap(dev, stem, 64u)) return false;
            }
            if (!load_one_kmap(dev, "w64_dec2_0", 64u) || !load_one_kmap(dev, "w64_dec2_1", 64u) ||
                !load_one_kmap(dev, "w64_dec1_0", 64u) || !load_one_kmap(dev, "w64_dec1_1", 64u)) {
                return false;
            }
            if (cfg_.w64_dec0_2win) {
                if (!load_one_kmap(dev, "w64_dec0_0_2win", 64u) || !load_one_kmap(dev, "w64_dec0_1_2win", 64u)) return false;
            } else {
                if (!load_one_kmap(dev, "w64_dec0_0", 64u) || !load_one_kmap(dev, "w64_dec0_1", 64u)) return false;
            }
            flow_ready_ = false;
            mode5_l45_ready_ = false;
        }

        qk16_mask_ready_ = qk16_mask;
        vo_mask_ready_ = 0u;
        fold_ready_ = false;
        far_ready_ = far_c32;
        dec0_2win_ready_ = cfg_.w64_dec0_2win;
        enc0_merge_ready_ = false;
        return true;
    }

    bool ensure_weights(Gpu& dev, const Weights& w) {
        if (!cfg_.w64_foldfit_dir.empty() && (qk16_mask_ready_ != 0x7u || vo_mask_ready_ != 0x7u)) {
            last_error_ = "[openrr w64] ONR_RR_W64_FOLDFIT_DIR requires full C=32 QK16+VO fold (qk16_mask=0x7, vo_mask=0x7)";
            log_once(kLogWeightFail, "%s", last_error_.c_str());
            return false;
        }

        W64PackOptions popts{};
        popts.fold_c32 = false;
        popts.qk16_c32_mask = qk16_mask_ready_;
        popts.vo_fold_c32_mask = vo_mask_ready_;
        popts.foldfit_dir = cfg_.w64_foldfit_dir;
        popts.enc0_merge = enc0_merge_ready_;
        popts.xf12 = true;

        std::string err;
        W64PackedWeights packed{};
        if (!pack_w64_weights(w, popts, packed, err)) {
            last_error_ = "[openrr w64] pack_w64_weights failed: " + err;
            log_once(kLogWeightFail, "%s", last_error_.c_str());
            return false;
        }

        try {
            for (uint32_t s = 0u; s < kStageCount; ++s) {
                const auto& bytes = packed.stages[s].bytes;
                Buffer b = dev.create_unzeroed(bytes.size() + 64u);
                if (!b.addr) {
                    last_error_ = "[openrr w64] weight buffer alloc failed for stage " + std::to_string(s);
                    log_once(kLogAllocFail, "%s", last_error_.c_str());
                    for (auto& wb : weight_bufs_) {
                        if (wb.addr) dev.destroy(wb);
                    }
                    weight_bufs_ = {};
                    return false;
                }
                weight_bufs_[s] = b;
                dev.upload(b, bytes.data(), bytes.size());
            }
        } catch (const std::exception& e) {
            last_error_ = std::string("[openrr w64] weight buffer upload failed: ") + e.what();
            log_once(kLogAllocFail, "%s", last_error_.c_str());
            for (auto& wb : weight_bufs_) {
                if (wb.addr) dev.destroy(wb);
            }
            weight_bufs_ = {};
            return false;
        }

        packed_weights_ = std::move(packed);
        weights_qk16_mask_ = qk16_mask_ready_;
        weights_vo_mask_ = vo_mask_ready_;
        weights_folded_ = (weights_qk16_mask_ == 0x7u && weights_vo_mask_ == 0x7u);
        weights_have_merge_ = enc0_merge_ready_;
        weights_ready_ = true;
        return true;
    }

    // 2-stage turns recorder reusing compute_post_turns_plan(), PostTurnsPC,
    // DownsampleTurnsPC / DownsampleTlTurnsPC, and PostTurnsOptions from w64_post_turns.hpp
    // with exact Wave64 subgroup hints from kmap_ (avoiding kernels.cpp's subgroup_of() == 0 default).
    bool record_turns_from_kmap(Gpu& d, const PostPC& pp, const DownsamplePC& ds,
                                const PostTurnsOptions& opts) const {
        const PostTurnsEligibility elig{
            opts.fast, opts.lite_post, opts.has_transparency,
            opts.has_transparency_motion, opts.has_transparency_opacity,
            opts.has_display_history, opts.has_capture, opts.use_d3d_uav, opts.use_f32, opts.use_fidelity,
        };
        if (opts.has_transparency && !opts.dtl) return false;
        if (!post_turns_eligible(elig, pp, ds, opts.dtl)) return false;
        if (opts.rows_addr == 0 || (!opts.rows_already_cleared && !opts.rows_buf)) return false;

        const PostTurnsPlan plan = compute_post_turns_plan(pp.size, ds.out_size, opts.band_post_rows);
        if (!plan.supported) return false;

        const char* p_stem = opts.use_fidelity
            ? "post_turns_fidelity"
            : ((opts.use_f32 && !opts.has_transparency) ? "post_turns_f32" : "post_turns");
        const char* d_stem = nullptr;
        if (opts.has_transparency) {
            const bool want_dlaa = use_dlaa_tl_turns(opts.dtl->lr_size, ds.out_size);
            const char* dlaa_name = opts.use_d3d_uav ? "d3d_downsample_tl_turns_dlaa" : "downsample_tl_turns_dlaa";
            const char* std_name = opts.use_d3d_uav ? "d3d_downsample_tl_turns" : "downsample_tl_turns";
            d_stem = (want_dlaa && find_k(dlaa_name)) ? dlaa_name : std_name;
        } else {
            d_stem = (opts.use_f32 || opts.use_fidelity)
                ? (opts.use_d3d_uav ? "d3d_downsample_turns_f32" : "downsample_turns_f32")
                : (opts.use_d3d_uav ? "d3d_downsample_turns" : "downsample_turns");
        }
        const Kernel* k_post = find_k(p_stem);
        const Kernel* k_down = find_k(d_stem);
        if (!k_post || !k_down) return false;

        if (!opts.rows_already_cleared) {
            d.fill_async(*opts.rows_buf, opts.rows_off, plan.row_counter_bytes, 0u);
            d.barrier();
        }

        PostTurnsPC ppc{};
        ppc.p = pp;
        ppc.rows_addr = opts.rows_addr;
        ppc.post_rows_total = plan.gy_post;

        if (opts.has_transparency) {
            const bool use_zero_flags =
                opts.tl_zero_addr != 0 && opts.tl_zero_epoch != 0u &&
                opts.tl_zero_tiles_x == plan.gx_down &&
                ds.out_origin.x == 0 && ds.out_origin.y == 0 &&
                ds.out_end.x == ds.out_size.x && ds.out_end.y == ds.out_size.y;
            DownsampleTlTurnsPC dtpc = make_downsample_tl_turns_pc(
                *opts.dtl, opts.rows_addr, plan.gx_post, plan.gy_post, opts.diag_epoch,
                use_zero_flags ? opts.tl_zero_addr : 0ull,
                use_zero_flags ? opts.tl_zero_epoch : 0u,
                use_zero_flags ? opts.tl_zero_tiles_x : 0u);
            dtpc.d = ds;
            for (const PostTurnsBand& b : plan.bands) {
                if (b.post_count > 0u) {
                    ppc.row_y0 = b.post_y0;
                    d.dispatch(*k_post, &ppc, sizeof(ppc), plan.gx_post, b.post_count);
                }
                if (b.down_count > 0u) {
                    dtpc.row_y0 = b.down_y0;
                    d.dispatch(*k_down, &dtpc, sizeof(dtpc), plan.gx_down, b.down_count);
                }
            }
            return true;
        }

        DownsampleTurnsPC dpc{};
        dpc.d = ds;
        dpc.rows_addr = opts.rows_addr;
        dpc.wait_blocks = plan.gx_post;
        dpc.post_rows_total = plan.gy_post;
        dpc.diag_epoch = opts.diag_epoch;

        for (const PostTurnsBand& b : plan.bands) {
            if (b.post_count > 0u) {
                ppc.row_y0 = b.post_y0;
                d.dispatch(*k_post, &ppc, sizeof(ppc), plan.gx_post, b.post_count);
            }
            if (b.down_count > 0u) {
                dpc.row_y0 = b.down_y0;
                d.dispatch(*k_down, &dpc, sizeof(dpc), plan.gx_down, b.down_count);
            }
        }
        return true;
    }

    W64Config cfg_{};
    bool is_gfx12_ = false;
    bool allow_d3d_enc0_ = false;
    std::string shader_dir_;
    std::string last_error_;
    std::function<void(const char*)> log_cb_;
    mutable uint32_t logged_mask_ = 0u;

    std::unordered_map<std::string, Kernel> kmap_;
    bool turns_basic_ready_ = false;
    bool turns_d3d_ready_ = false;
    bool turns_tl_ready_ = false;
    bool turns_tl_d3d_ready_ = false;

    bool w64_enabled_ = false;
    bool flow_ready_ = false;
    bool fold_ready_ = false;
    uint8_t qk16_mask_ready_ = 0u;
    uint8_t vo_mask_ready_ = 0u;
    bool mode5_l45_ready_ = false;
    bool enc0_merge_ready_ = false;
    bool dec0_2win_ready_ = false;
    bool far_ready_ = false;
    bool use_c128_x_ = false;

    W64PackedWeights packed_weights_{};
    std::array<Buffer, kStageCount> weight_bufs_{};
    bool weights_ready_ = false;
    bool weights_folded_ = false;
    uint8_t weights_qk16_mask_ = 0u;
    uint8_t weights_vo_mask_ = 0u;
    bool weights_have_merge_ = false;

    static constexpr uint32_t kSpinDiagRing = 8u;
    struct SpinDiagReadback {
        W64SpinTimeoutDiag flow{};
        W64SpinTimeoutDiag rows{};
    };
    static_assert(sizeof(SpinDiagReadback) == 64u, "SpinDiagReadback must be 64 bytes");
    struct SpinDiagSlot {
        Buffer rb{};
        void* map = nullptr;
        uint64_t serial = 0u;
        uint64_t frame_index = 0u;
        bool pending = false;
    };
    void destroy_spin_diag(Gpu& dev) {
        for (auto& slot : spin_diag_ring_) {
            if (slot.rb.addr || slot.rb.res || slot.rb.buf) {
                dev.destroy_readback(slot.rb);
            }
            slot = {};
        }
        spin_diag_cursor_ = 0u;
        spin_diag_armed_flow_ = false;
        spin_diag_armed_rows_ = false;
        spin_diag_rows_off_bytes_ = 0u;
    }

    W64LayoutPlan plan_{};
    PreparedNet prepared_{};
    Buffer arena_{};
    Buffer flow_buf_{};
    Buffer param_buf_{};
    Buffer post_rows_buf_{};
    uint32_t post_rows_words_ = 0u;
    bool post_rows_cleared_ = false;
    uint32_t post_rows_cleared_words_ = 0u;
    uint64_t post_rows_cleared_frame_ = ~0ull;
    std::array<SpinDiagSlot, kSpinDiagRing> spin_diag_ring_{};
    uint32_t spin_diag_cursor_ = 0u;
    bool spin_diag_armed_flow_ = false;
    bool spin_diag_armed_rows_ = false;
    VkDeviceSize spin_diag_rows_off_bytes_ = 0u;
    uint32_t flow_epoch_ = 0u;
    bool flow_epoch_wrapped_ = false;
    bool flow_epoch_advanced_this_frame_ = false;
    static constexpr uint32_t kMode5DeepGuard = 4u;
    uint32_t mode5_since_ = 0u;
    bool mode5_prev_w64_ = false;
};

}  // namespace onr::w64
