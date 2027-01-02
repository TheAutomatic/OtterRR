// SPDX-License-Identifier: MIT
// Push-constant layouts, band-strip planner, and command-list recording helper for
// Wave64 post_turns / downsample_turns (no barrier between post and downsample).
//
// Define ONR_W64_POST_TURNS_STANDALONE before including this header to compile the
// planner and push-constant structs without Vulkan/GPU headers (used by host unit tests).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#ifndef ONR_W64_POST_TURNS_STANDALONE
#include "opennr_rr/d3d12.hpp"
#include "opennr_rr/kernels.hpp"
#endif

namespace onr::w64 {

constexpr uint32_t kPostBlockW = 16;
constexpr uint32_t kPostBlockH = 32;
constexpr uint32_t kDownBlockW = 16;
constexpr uint32_t kDownBlockH = 16;
constexpr uint32_t kMaxTurnsPushBytes = 61 * 4;  // matches onr::kMaxPushBytes (244 B)
constexpr uint32_t kDefaultBandPostRows = 6;

#ifndef ONR_W64_INTERNAL_DIM_DEFINED
#define ONR_W64_INTERNAL_DIM_DEFINED 1
// Exact 3:2 internal dimension for output width/height: ceil_even(out) * 3 / 2.
// Bit-identical to out * 3 / 2 for all even outputs; guarantees render * 3 <= internal * 2 for odd DLAA.
inline constexpr int32_t internal_dim(int32_t out) {
    return (out <= 0) ? 0 : static_cast<int32_t>((((int64_t(out) + 1ll) & ~1ll) * 3ll) / 2ll);
}
inline constexpr uint64_t internal_dim_u64(uint64_t out) {
    return (out == 0ull) ? 0ull : (((out + 1ull) & ~1ull) * 3ull) / 2ull;
}
#endif

#ifdef ONR_W64_POST_TURNS_STANDALONE
struct I2 {
    int32_t x, y;
};
// Mirrors onr::PostPC (gpu/include/opennr_rr/kernels.hpp, scalar layout, 184 B).
struct PostPC {
    uint64_t tile, mvf, hist_in, mv, mv_eroded, mv_nondil, exposure, bicubic;
    uint64_t hist_out, out_rg, out_b, down, fix;
    float gate_scale;
    float scale[2];
    float offset[2];
    float inv_size[2];
    float lr_inv_size[2];
    I2 size, lr_size, origin, end, slice;
    uint32_t reset;
};
// Mirrors onr::DownsamplePC (gpu/include/opennr_rr/kernels.hpp, scalar layout, 80 B).
struct DownsamplePC {
    uint64_t rg, b, dst, exposure;
    I2 in_size, out_size, out_origin, out_end, slice, slice_x;
};
// Mirrors onr::DownsampleTlPC (gpu/include/opennr_rr/kernels.hpp, scalar layout, 224 B).
struct DownsampleTlPC {
    DownsamplePC d;
    uint64_t tl, pmv, hist_in, hist_out;
    I2 lr_size;
    float scale[2], offset[2], offset_out[2], mv_scale[2];
    float weight;
    uint32_t reset;
    uint64_t tlmv = 0;
    I2 tlmv_size{};
    float tlmv_scale[2] = {};
    uint64_t op = 0, op_hist_in = 0, op_hist_out = 0;
    uint32_t op_reset = 0;
    uint32_t tl_view = 0, tl_origin = 0;
};
#else
using ::onr::DownsamplePC;
using ::onr::DownsampleTlPC;
using ::onr::I2;
using ::onr::PostPC;
static_assert(kMaxTurnsPushBytes == ::onr::kMaxPushBytes, "kMaxTurnsPushBytes must match onr::kMaxPushBytes");
#endif

// Field offsets match gpu/shaders/w64/post_turns{,_f32}.comp (scalar layout, 208 B <= 244 B).
struct PostTurnsPC {
    PostPC p;                     //   0..183 (184 B)
    uint64_t rows_addr = 0;       // 184..191 (  8 B): post row counters BDA
    uint32_t row_y0 = 0;          // 192..195 (  4 B): first post block row in band
    uint32_t post_rows_total = 0; // 196..199 (  4 B): total post block rows in frame
    uint32_t turns_flags = 0;     // 200..203 (  4 B): reserved (0)
    uint32_t pad_turns = 0;       // 204..207 (  4 B): 8-byte struct alignment pad (0)
};

// Field offsets match gpu/shaders/w64/{,d3d_}downsample_turns{,_f32}.comp (scalar layout, 104 B <= 244 B).
struct DownsampleTurnsPC {
    DownsamplePC d;              //   0..79  ( 80 B)
    uint64_t rows_addr = 0;      //  80..87  (  8 B): post row counters BDA
    uint32_t row_y0 = 0;         //  88..91  (  4 B): first downsample block row in band
    uint32_t wait_blocks = 0;    //  92..95  (  4 B): post blocks per row (div_up(in_size.x, 16))
    uint32_t post_rows_total = 0; // 96..99  (  4 B): total post block rows (div_up(in_size.y, 32))
    uint32_t diag_epoch = 0;     // 100..103 (  4 B): 0 = diag off, non-zero = spin-timeout diag epoch
};

// Field offsets match gpu/shaders/w64/{,d3d_}downsample_tl_turns.comp (scalar layout, 208 B <= 244 B).
struct DownsampleTlTurnsPC {
    DownsamplePC d{};              //   0..79  ( 80 B)
    uint64_t tl = 0;               //  80..87  (  8 B): transparency layer BDA (rgba16f, render size)
    uint64_t pmv = 0;              //  88..95  (  8 B): PrevMvec2 BDA (rgba16f, render size)
    uint64_t hist_in = 0;          //  96..103 (  8 B): TL history input BDA (rgba16f, output size)
    uint64_t hist_out = 0;         // 104..111 (  8 B): TL history output BDA (rgba16f, output size)
    I2 lr_size{};                  // 112..119 (  8 B): render size
    float scale[2] = {};           // 120..127 (  8 B): render / output
    float offset[2] = {};          // 128..135 (  8 B): jitter, render pixels
    float offset_out[2] = {};      // 136..143 (  8 B): jitter, output pixels
    float mv_scale[2] = {};        // 144..151 (  8 B): output / internal
    float weight = 0.0f;           // 152..155 (  4 B): current-frame TL weight (0.25)
    uint32_t reset = 0;            // 156..159 (  4 B): bit 0 = tl_reset, bit 1 = use_hist_rw, bit 2 = cur parity, bit 3 = use_tl_opt
    uint32_t tl_view = 0;          // 160..163 (  4 B): d3d_downsample_tl_turns tex[tl_view - 1], 0 = BDA tl
    uint32_t tl_origin = 0;        // 164..167 (  4 B): subrect origin x | y << 16
    uint64_t rows_addr = 0;        // 168..175 (  8 B): post row counters BDA
    uint32_t row_y0 = 0;           // 176..179 (  4 B): first downsample block row in band
    uint32_t wait_blocks = 0;      // 180..183 (  4 B): post blocks per row (div_up(in_size.x, 16))
    uint32_t post_rows_total = 0;  // 184..187 (  4 B): total post block rows (div_up(in_size.y, 32))
    uint32_t diag_epoch = 0;       // 188..191 (  4 B): 0 = diag off, non-zero = spin-timeout diag epoch
    uint64_t zero_addr = 0;        // 192..199 (  8 B): per-physical-buffer known_zero tile epoch BDA (0 = off)
    uint32_t zero_epoch = 0;       // 200..203 (  4 B): valid known_zero epoch (0 = disabled)
    uint32_t zero_tiles_x = 0;     // 204..207 (  4 B): tile grid stride = div_up(out_size.x, 16)
};

static_assert(sizeof(PostPC) == 184, "PostPC size mismatch");
static_assert(sizeof(DownsamplePC) == 80, "DownsamplePC size mismatch");
static_assert(sizeof(DownsampleTlPC) == 224, "DownsampleTlPC size mismatch");
static_assert(sizeof(PostTurnsPC) == 208, "PostTurnsPC size mismatch");
static_assert(sizeof(PostTurnsPC) <= kMaxTurnsPushBytes, "PostTurnsPC exceeds kMaxPushBytes (244 B)");
static_assert(offsetof(PostTurnsPC, rows_addr) == 184, "PostTurnsPC::rows_addr offset mismatch");
static_assert(offsetof(PostTurnsPC, row_y0) == 192, "PostTurnsPC::row_y0 offset mismatch");
static_assert(offsetof(PostTurnsPC, post_rows_total) == 196, "PostTurnsPC::post_rows_total offset mismatch");
static_assert(offsetof(PostTurnsPC, turns_flags) == 200, "PostTurnsPC::turns_flags offset mismatch");
static_assert(offsetof(PostTurnsPC, pad_turns) == 204, "PostTurnsPC::pad_turns offset mismatch");

static_assert(sizeof(DownsampleTurnsPC) == 104, "DownsampleTurnsPC size mismatch");
static_assert(sizeof(DownsampleTurnsPC) <= kMaxTurnsPushBytes, "DownsampleTurnsPC exceeds kMaxPushBytes (244 B)");
static_assert(offsetof(DownsampleTurnsPC, rows_addr) == 80, "DownsampleTurnsPC::rows_addr offset mismatch");
static_assert(offsetof(DownsampleTurnsPC, row_y0) == 88, "DownsampleTurnsPC::row_y0 offset mismatch");
static_assert(offsetof(DownsampleTurnsPC, wait_blocks) == 92, "DownsampleTurnsPC::wait_blocks offset mismatch");
static_assert(offsetof(DownsampleTurnsPC, post_rows_total) == 96, "DownsampleTurnsPC::post_rows_total offset mismatch");
static_assert(offsetof(DownsampleTurnsPC, diag_epoch) == 100, "DownsampleTurnsPC::diag_epoch offset mismatch");

static_assert(sizeof(DownsampleTlTurnsPC) == 208, "DownsampleTlTurnsPC size mismatch");
static_assert(sizeof(DownsampleTlTurnsPC) <= kMaxTurnsPushBytes, "DownsampleTlTurnsPC exceeds kMaxPushBytes (244 B)");
static_assert(offsetof(DownsampleTlTurnsPC, d) == 0, "DownsampleTlTurnsPC::d offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, tl) == 80, "DownsampleTlTurnsPC::tl offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, pmv) == 88, "DownsampleTlTurnsPC::pmv offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, hist_in) == 96, "DownsampleTlTurnsPC::hist_in offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, hist_out) == 104, "DownsampleTlTurnsPC::hist_out offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, lr_size) == 112, "DownsampleTlTurnsPC::lr_size offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, scale) == 120, "DownsampleTlTurnsPC::scale offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, offset) == 128, "DownsampleTlTurnsPC::offset offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, offset_out) == 136, "DownsampleTlTurnsPC::offset_out offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, mv_scale) == 144, "DownsampleTlTurnsPC::mv_scale offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, weight) == 152, "DownsampleTlTurnsPC::weight offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, reset) == 156, "DownsampleTlTurnsPC::reset offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, tl_view) == 160, "DownsampleTlTurnsPC::tl_view offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, tl_origin) == 164, "DownsampleTlTurnsPC::tl_origin offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, rows_addr) == 168, "DownsampleTlTurnsPC::rows_addr offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, row_y0) == 176, "DownsampleTlTurnsPC::row_y0 offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, wait_blocks) == 180, "DownsampleTlTurnsPC::wait_blocks offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, post_rows_total) == 184, "DownsampleTlTurnsPC::post_rows_total offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, diag_epoch) == 188, "DownsampleTlTurnsPC::diag_epoch offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, zero_addr) == 192, "DownsampleTlTurnsPC::zero_addr offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, zero_epoch) == 200, "DownsampleTlTurnsPC::zero_epoch offset mismatch");
static_assert(offsetof(DownsampleTlTurnsPC, zero_tiles_x) == 204, "DownsampleTlTurnsPC::zero_tiles_x offset mismatch");

inline DownsampleTlTurnsPC make_downsample_tl_turns_pc(const DownsampleTlPC& src,
                                                       uint64_t rows_addr,
                                                       uint32_t wait_blocks,
                                                       uint32_t post_rows_total,
                                                       uint32_t diag_epoch,
                                                       uint64_t zero_addr = 0,
                                                       uint32_t zero_epoch = 0,
                                                       uint32_t zero_tiles_x = 0) {
    DownsampleTlTurnsPC pc{};
    pc.d = src.d;
    pc.tl = src.tl;
    pc.pmv = src.pmv;
    pc.hist_in = src.hist_in;
    pc.hist_out = src.hist_out;
    pc.lr_size = src.lr_size;
    pc.scale[0] = src.scale[0];
    pc.scale[1] = src.scale[1];
    pc.offset[0] = src.offset[0];
    pc.offset[1] = src.offset[1];
    pc.offset_out[0] = src.offset_out[0];
    pc.offset_out[1] = src.offset_out[1];
    pc.mv_scale[0] = src.mv_scale[0];
    pc.mv_scale[1] = src.mv_scale[1];
    pc.weight = src.weight;
    pc.reset = src.reset;
    pc.tl_view = src.tl_view;
    pc.tl_origin = src.tl_origin;
    pc.rows_addr = rows_addr;
    pc.row_y0 = 0u;
    pc.wait_blocks = wait_blocks;
    pc.post_rows_total = post_rows_total;
    pc.diag_epoch = diag_epoch;
    if (zero_addr != 0 && zero_epoch != 0u && zero_tiles_x != 0u) {
        pc.zero_addr = zero_addr;
        pc.zero_epoch = zero_epoch;
        pc.zero_tiles_x = zero_tiles_x;
    }
    return pc;
}

struct PostTurnsEligibility {
    bool fast = false;
    bool lite_post = false;
    bool has_transparency = false;         // true -> allowed iff !TLMV && !TLO && (!use_f32 || use_fidelity)
    bool has_transparency_motion = false;  // true -> fall back to downsample_tl / d3d_downsample_tl
    bool has_transparency_opacity = false; // true -> fall back to downsample_tl / d3d_downsample_tl
    bool has_display_history = false;      // true -> fall back to post_dlt
    bool has_capture = false;              // true -> fall back so cap_after_post sees post barrier
    bool use_d3d_uav = false;
    bool use_f32 = false;
    bool use_fidelity = false;             // true -> post_turns_fidelity + [d3d_]downsample[_tl]_turns[_f32]
};

// Shared single-source eligibility predicate for post_turns + [d3d_]downsample[_tl]_turns.
inline bool post_turns_eligible(const PostTurnsEligibility& e, const PostPC& pp,
                                const DownsamplePC& ds, const DownsampleTlPC* dtl = nullptr) {
    if (!e.fast || (!e.lite_post && !e.use_fidelity)) return false;
    if (e.has_display_history || e.has_capture) return false;
    if (e.has_transparency) {
        if (e.has_transparency_motion || e.has_transparency_opacity || (e.use_f32 && !e.use_fidelity)) return false;
        if (dtl != nullptr) {
            if (dtl->tlmv != 0 || dtl->op != 0) return false;
            const bool use_tl_opt = (dtl->reset & 8u) != 0u;
            if (!use_tl_opt && (dtl->hist_in == 0 || dtl->hist_out == 0)) return false;
            if (dtl->lr_size.x <= 0 || dtl->lr_size.y <= 0) return false;
            if (dtl->tl == 0 && !(e.use_d3d_uav && dtl->tl_view != 0)) return false;
        }
    }
    if ((pp.reset & 16u) == 0u) return false;  // LT_POST_HW requires hardware history sampler
    if (int64_t(pp.lr_size.x) * 3 > int64_t(pp.size.x) * 2 ||
        int64_t(pp.lr_size.y) * 3 > int64_t(pp.size.y) * 2) {
        return false;  // LT_POST_LDS bound
    }
    if (pp.origin.x != 0 || pp.origin.y != 0 || pp.end.x != pp.size.x || pp.end.y != pp.size.y ||
        pp.slice.x != pp.size.x || pp.slice.y != pp.size.y) {
        return false;
    }
    if (ds.out_origin.x != 0 || ds.out_origin.y != 0 || ds.out_end.x != ds.out_size.x ||
        ds.out_end.y != ds.out_size.y || ds.slice.x != ds.in_size.x || ds.slice_x.x != 0 ||
        ds.slice_x.y != ds.in_size.x || ds.in_size.x != pp.size.x || ds.in_size.y != pp.size.y) {
        return false;
    }
    return true;
}

inline uint32_t turns_div_up(int32_t n, uint32_t d) {
    return n <= 0 ? 0u : (static_cast<uint32_t>(n) + d - 1u) / d;
}

inline uint32_t sanitize_band_post_rows(uint32_t requested) {
    if (requested == 0u) return kDefaultBandPostRows;
    if (requested <= 4u) return 4u;
    if (requested <= 6u) return 6u;
    return 8u;
}

struct PostTurnsBand {
    uint32_t post_y0 = 0;
    uint32_t post_count = 0;
    uint32_t down_y0 = 0;
    uint32_t down_count = 0;
};

struct DownsampleRowWait {
    int32_t r0 = 0;
    int32_t r1 = 0;
    int32_t first_post_row = 0;
    int32_t last_post_row = 0;
};

struct PostTurnsPlan {
    bool supported = false;
    const char* reject_reason = nullptr;
    int32_t internal_w = 0;
    int32_t internal_h = 0;
    int32_t output_w = 0;
    int32_t output_h = 0;
    uint32_t post_block_h = kPostBlockH;
    uint32_t down_block_h = kDownBlockH;
    uint32_t band_post_rows = kDefaultBandPostRows;
    uint32_t gx_post = 0;
    uint32_t gy_post = 0;
    uint32_t gx_down = 0;
    uint32_t gy_down = 0;
    uint32_t row_counter_words = 0;
    uint32_t row_counter_bytes = 0;
    std::vector<PostTurnsBand> bands;
    std::vector<DownsampleRowWait> down_waits;
};

// Plans interleaved row-strip dispatches for post_turns (16x32 blocks) and downsample_turns
// (16x16 blocks). Guards exact 3:2 internal-to-output ratio matching Engine::resize and
// downsample.comp's hardcoded 1.5x filter step.
inline PostTurnsPlan compute_post_turns_plan(I2 internal, I2 output,
                                             uint32_t band_post_rows = kDefaultBandPostRows) {
    PostTurnsPlan plan{};
    plan.internal_w = internal.x;
    plan.internal_h = internal.y;
    plan.output_w = output.x;
    plan.output_h = output.y;
    plan.band_post_rows = sanitize_band_post_rows(band_post_rows);

    if (internal.x <= 0 || internal.y <= 0 || output.x <= 0 || output.y <= 0) {
        plan.reject_reason = "non-positive dimensions";
        return plan;
    }
    // Engine::resize sets internal = {internal_dim(output.x), internal_dim(output.y)}.
    if (internal.x != internal_dim(output.x) || internal.y != internal_dim(output.y)) {
        plan.reject_reason = "internal:output ratio is not 3:2";
        return plan;
    }

    plan.gx_post = turns_div_up(internal.x, kPostBlockW);
    plan.gy_post = turns_div_up(internal.y, kPostBlockH);
    plan.gx_down = turns_div_up(output.x, kDownBlockW);
    plan.gy_down = turns_div_up(output.y, kDownBlockH);
    plan.row_counter_words = plan.gy_post;
    plan.row_counter_bytes = plan.gy_post * 4u;

    plan.down_waits.reserve(plan.gy_down);
    const int32_t max_post_row = static_cast<int32_t>(plan.gy_post) - 1;
    for (uint32_t dy = 0; dy < plan.gy_down; ++dy) {
        const int32_t oy0 = static_cast<int32_t>(dy * kDownBlockH);
        const int32_t y0_raw = static_cast<int32_t>(std::floor((float(oy0) + 0.5f) * 1.5f)) - 2;
        const int32_t y1_raw = static_cast<int32_t>(std::floor((float(oy0 + 15) + 0.5f) * 1.5f)) + 2;
        const int32_t r0 = std::clamp<int32_t>(y0_raw, 0, internal.y - 1);
        const int32_t r1 = std::clamp<int32_t>(y1_raw, 0, internal.y - 1);
        const int32_t p0 = std::clamp<int32_t>(r0 >> 5, 0, max_post_row);
        const int32_t p1 = std::clamp<int32_t>(r1 >> 5, 0, max_post_row);
        plan.down_waits.push_back({r0, r1, p0, p1});
    }

    const uint32_t bpr = plan.band_post_rows;
    const uint32_t num_post_bands = (plan.gy_post + bpr - 1u) / bpr;
    uint32_t post_dispatched = 0u;
    uint32_t down_cursor = 0u;
    plan.bands.reserve(num_post_bands + 1u);

    for (uint32_t b = 0; b < num_post_bands; ++b) {
        PostTurnsBand band{};
        band.post_y0 = b * bpr;
        band.post_count = std::min<uint32_t>(bpr, plan.gy_post - band.post_y0);
        post_dispatched = band.post_y0 + band.post_count;
        if (b > 0u) {
            // Lag downsample by ~1 band (allowing at most 1 post row of the current band,
            // matching d4r's 6-post/8-down overlap) while strictly requiring every waited
            // producer post row to have been dispatched prior to this downsample dispatch.
            const int32_t limit = std::min<int32_t>(static_cast<int32_t>(b * bpr),
                                                    static_cast<int32_t>(post_dispatched) - 1);
            uint32_t d_end = down_cursor;
            while (d_end < plan.gy_down && plan.down_waits[d_end].last_post_row <= limit) {
                ++d_end;
            }
            band.down_y0 = down_cursor;
            band.down_count = d_end - down_cursor;
            down_cursor = d_end;
        }
        plan.bands.push_back(band);
    }
    if (down_cursor < plan.gy_down) {
        PostTurnsBand tail{};
        tail.down_y0 = down_cursor;
        tail.down_count = plan.gy_down - down_cursor;
        plan.bands.push_back(tail);
    }

    plan.supported = true;
    return plan;
}

#ifndef ONR_W64_POST_TURNS_STANDALONE

struct PostTurnsOptions {
    bool fast = false;
    bool lite_post = false;
    bool has_transparency = false;         // true -> allowed iff !TLMV && !TLO && !use_f32 (with dtl != nullptr)
    bool has_transparency_motion = false;  // true -> fall back to downsample_tl / d3d_downsample_tl
    bool has_transparency_opacity = false; // true -> fall back to downsample_tl / d3d_downsample_tl
    bool has_display_history = false;      // true -> fall back to post_dlt
    bool has_capture = false;              // true -> fall back so cap_after_post sees post barrier
    bool use_d3d_uav = false;              // true -> d3d_downsample[_tl]_turns[_f32]
    bool use_f32 = false;                  // true -> *_f32 variants (non-TL only unless use_fidelity)
    bool use_fidelity = false;             // true -> post_turns_fidelity + [d3d_]downsample[_tl]_turns[_f32]
    bool rows_already_cleared = false;     // true if caller already zeroed rows_buf before a barrier
    uint32_t band_post_rows = kDefaultBandPostRows;
    uint64_t rows_addr = 0;                // BDA of post row counters (>= gy_post * 4 bytes)
    const Buffer* rows_buf = nullptr;      // required when !rows_already_cleared
    VkDeviceSize rows_off = 0;             // byte offset into rows_buf (multiple of 4)
    uint32_t diag_epoch = 0;               // 0 = diag off, non-zero = spin-timeout diag epoch
    const DownsampleTlPC* dtl = nullptr;   // required when has_transparency == true
    uint64_t tl_zero_addr = 0;             // per-physical-buffer known_zero tile epoch BDA (0 = disabled)
    uint32_t tl_zero_epoch = 0;            // valid known_zero epoch (0 = disabled)
    uint32_t tl_zero_tiles_x = 0;          // tile grid stride = div_up(out_size.x, 16)
    std::function<void(Gpu&)> before_tail_down = nullptr;
};

// True when render/output scale exceeds 80% on either axis (e.g. DLAA 100%).
// <= 80% guarantees worst-case TL tile extent <= 16 (16x16 LDS kernel, 12 w/SIMD);
// > 80% up to 100% guarantees worst-case TL tile extent <= 19 <= 20 (20x20 LDS DLAA kernel, 10 w/SIMD).
inline bool use_dlaa_tl_turns(I2 lr_size, I2 out_size) {
    return int64_t(lr_size.x) * 5 > int64_t(out_size.x) * 4 ||
           int64_t(lr_size.y) * 5 > int64_t(out_size.y) * 4;
}

// Records interleaved post_turns + [d3d_]downsample[_tl]_turns bands. Returns false (emitting zero GPU
// commands) when any prerequisite is unmet so the caller can fall back cleanly to the
// non-turns post + barrier + downsample path.
inline bool record_post_turns(Gpu& d, const Kernels& K, const PostPC& pp, const DownsamplePC& ds,
                              const PostTurnsOptions& opts) {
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

    const std::string post_name = opts.use_fidelity
        ? "post_turns_fidelity"
        : ((opts.use_f32 && !opts.has_transparency) ? "post_turns_f32" : "post_turns");
    std::string down_name;
    if (opts.has_transparency) {
        const bool want_dlaa = use_dlaa_tl_turns(opts.dtl->lr_size, ds.out_size);
        const char* dlaa_name = opts.use_d3d_uav ? "d3d_downsample_tl_turns_dlaa" : "downsample_tl_turns_dlaa";
        const char* std_name = opts.use_d3d_uav ? "d3d_downsample_tl_turns" : "downsample_tl_turns";
        down_name = (want_dlaa && K.has(dlaa_name)) ? dlaa_name : std_name;
    } else {
        down_name = std::string(opts.use_d3d_uav ? "d3d_downsample_turns" : "downsample_turns") +
                    ((opts.use_f32 || opts.use_fidelity) ? "_f32" : "");
    }
    if (!K.has(post_name) || !K.has(down_name)) return false;

    if (!opts.rows_already_cleared) {
        d.fill_async(*opts.rows_buf, opts.rows_off, plan.row_counter_bytes, 0u);
        d.barrier();
    }

    const Kernel& k_post = K[post_name];
    const Kernel& k_down = K[down_name];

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
        for (size_t i = 0; i < plan.bands.size(); ++i) {
            const PostTurnsBand& b = plan.bands[i];
            if (b.post_count > 0u) {
                ppc.row_y0 = b.post_y0;
                d.dispatch(k_post, &ppc, sizeof ppc, plan.gx_post, b.post_count);
            }
            if (b.down_count > 0u) {
                if (b.post_count == 0u && opts.before_tail_down) {
                    d.barrier();
                    opts.before_tail_down(d);
                }
                dtpc.row_y0 = b.down_y0;
                d.dispatch(k_down, &dtpc, sizeof dtpc, plan.gx_down, b.down_count);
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

    for (size_t i = 0; i < plan.bands.size(); ++i) {
        const PostTurnsBand& b = plan.bands[i];
        if (b.post_count > 0u) {
            ppc.row_y0 = b.post_y0;
            d.dispatch(k_post, &ppc, sizeof ppc, plan.gx_post, b.post_count);
        }
        if (b.down_count > 0u) {
            if (b.post_count == 0u && opts.before_tail_down) {
                d.barrier();
                opts.before_tail_down(d);
            }
            dpc.row_y0 = b.down_y0;
            d.dispatch(k_down, &dpc, sizeof dpc, plan.gx_down, b.down_count);
        }
    }
    return true;
}

#endif  // ONR_W64_POST_TURNS_STANDALONE

}  // namespace onr::w64
