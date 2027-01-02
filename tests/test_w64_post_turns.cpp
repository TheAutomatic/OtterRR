// SPDX-License-Identifier: MIT
// Standalone host unit tests for OtterRR Wave64 post_turns / downsample_turns planning,
// dependency ordering, odd/even output geometry, and push-constant ABI bounds.
#define ONR_W64_POST_TURNS_STANDALONE 1
#include "../gpu/src/w64_post_turns.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using onr::w64::I2;
using onr::w64::PostPC;
using onr::w64::DownsamplePC;
using onr::w64::DownsampleTlPC;
using onr::w64::PostTurnsPC;
using onr::w64::DownsampleTurnsPC;
using onr::w64::DownsampleTlTurnsPC;
using onr::w64::PostTurnsEligibility;
using onr::w64::PostTurnsPlan;
using onr::w64::compute_post_turns_plan;
using onr::w64::make_downsample_tl_turns_pc;
using onr::w64::post_turns_eligible;
using onr::w64::kMaxTurnsPushBytes;

int g_failures = 0;

void fail(const std::string& msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_failures;
}

struct Case {
    const char* name;
    I2 render;
    I2 output;
};

// Mirrors Engine::resize: internal = {internal_dim(output.x), internal_dim(output.y)} = ceil_even(output) * 3 / 2.
I2 internal_of(I2 output) {
    return {onr::w64::internal_dim(output.x), onr::w64::internal_dim(output.y)};
}

void test_case(const Case& tc, uint32_t band_post_rows) {
    const I2 internal = internal_of(tc.output);
    const PostTurnsPlan plan = compute_post_turns_plan(internal, tc.output, band_post_rows);
    if (!plan.supported) {
        fail(std::string(tc.name) + " bpr=" + std::to_string(band_post_rows) +
             " rejected: " + (plan.reject_reason ? plan.reject_reason : "unknown"));
        return;
    }
    if (plan.band_post_rows != band_post_rows) {
        fail(std::string(tc.name) + " band_post_rows mismatch");
        return;
    }
    if (plan.row_counter_words != plan.gy_post || plan.row_counter_bytes != plan.gy_post * 4u) {
        fail(std::string(tc.name) + " row counter sizing mismatch");
        return;
    }

    // Track coverage of every internal pixel row and every output pixel row.
    std::vector<int> post_px_hits(static_cast<size_t>(internal.y), 0);
    std::vector<int> down_px_hits(static_cast<size_t>(tc.output.y), 0);
    std::vector<int> post_row_hits(plan.gy_post, 0);
    std::vector<int> down_row_hits(plan.gy_down, 0);
    std::vector<bool> post_row_dispatched(plan.gy_post, false);
    std::vector<uint32_t> post_row_band(plan.gy_post, UINT32_MAX);

    for (size_t bi = 0; bi < plan.bands.size(); ++bi) {
        const auto& b = plan.bands[bi];
        // 1. Producer post dispatch in this band runs before consumer downsample dispatch.
        for (uint32_t py = b.post_y0; py < b.post_y0 + b.post_count; ++py) {
            if (py >= plan.gy_post) {
                fail(std::string(tc.name) + " post row out of bounds");
                return;
            }
            ++post_row_hits[py];
            post_row_dispatched[py] = true;
            post_row_band[py] = static_cast<uint32_t>(bi);
            const int32_t y_lo = static_cast<int32_t>(py * 32u);
            const int32_t y_hi = std::min<int32_t>(y_lo + 32, internal.y);
            for (int32_t y = y_lo; y < y_hi; ++y) ++post_px_hits[static_cast<size_t>(y)];
        }

        // 2. Verify every downsample block row in this band has its entire 5-tap vertical
        //    filter footprint covered by the post rows it waits on, AND all waited post
        //    rows were dispatched strictly prior to this downsample dispatch.
        for (uint32_t dy = b.down_y0; dy < b.down_y0 + b.down_count; ++dy) {
            if (dy >= plan.gy_down) {
                fail(std::string(tc.name) + " down row out of bounds");
                return;
            }
            ++down_row_hits[dy];
            const auto& w = plan.down_waits[dy];
            const int32_t oy0 = static_cast<int32_t>(dy * 16u);
            const int32_t oy1 = std::min<int32_t>(oy0 + 16, tc.output.y);
            for (int32_t oy = oy0; oy < oy1; ++oy) {
                ++down_px_hits[static_cast<size_t>(oy)];
                const int32_t cy = static_cast<int32_t>(std::floor((float(oy) + 0.5f) * 1.5f));
                for (int32_t k = 0; k < 5; ++k) {
                    const int32_t tap_y = std::clamp<int32_t>(cy + k - 2, 0, internal.y - 1);
                    if (tap_y < w.r0 || tap_y > w.r1) {
                        fail(std::string(tc.name) + " tap_y outside [r0, r1]");
                        return;
                    }
                    const int32_t prod_row = tap_y >> 5;
                    if (prod_row < w.first_post_row || prod_row > w.last_post_row) {
                        fail(std::string(tc.name) + " producer post row outside wait range");
                        return;
                    }
                }
            }
            // Check raw [y0_raw, y1_raw] clamped coverage as well.
            const int32_t y0_raw = static_cast<int32_t>(std::floor((float(oy0) + 0.5f) * 1.5f)) - 2;
            const int32_t y1_raw = static_cast<int32_t>(std::floor((float(oy0 + 15) + 0.5f) * 1.5f)) + 2;
            const int32_t c0 = std::clamp<int32_t>(y0_raw, 0, internal.y - 1);
            const int32_t c1 = std::clamp<int32_t>(y1_raw, 0, internal.y - 1);
            if (c0 != w.r0 || c1 != w.r1) {
                fail(std::string(tc.name) + " [r0, r1] mismatch vs clamped [y0_raw, y1_raw]");
                return;
            }
            // Verify nr <= 27 (fits hrow[29][16]).
            if (w.r1 - w.r0 > 27) {
                fail(std::string(tc.name) + " downsample vertical span exceeds hrow[29][16]");
                return;
            }
            // Verify every waited producer post row is already dispatched (<= current band).
            for (int32_t pr = w.first_post_row; pr <= w.last_post_row; ++pr) {
                if (!post_row_dispatched[static_cast<size_t>(pr)] ||
                    post_row_band[static_cast<size_t>(pr)] > bi) {
                    fail(std::string(tc.name) + " bpr=" + std::to_string(band_post_rows) +
                         " down row " + std::to_string(dy) + " waits on undispatched post row " +
                         std::to_string(pr));
                    return;
                }
            }
        }
    }

    for (uint32_t py = 0; py < plan.gy_post; ++py) {
        if (post_row_hits[py] != 1) fail(std::string(tc.name) + " post block row hit != 1");
    }
    for (uint32_t dy = 0; dy < plan.gy_down; ++dy) {
        if (down_row_hits[dy] != 1) fail(std::string(tc.name) + " down block row hit != 1");
    }
    for (int32_t y = 0; y < internal.y; ++y) {
        if (post_px_hits[static_cast<size_t>(y)] != 1) fail(std::string(tc.name) + " internal px hit != 1");
    }
    for (int32_t oy = 0; oy < tc.output.y; ++oy) {
        if (down_px_hits[static_cast<size_t>(oy)] != 1) fail(std::string(tc.name) + " output px hit != 1");
    }

    // 3. Verify odd/even output geometry invariants:
    //    - internal == ceil_even(output) * 3 / 2 (and == output * 3 / 2 for even outputs)
    //    - render * 3 <= internal * 2 for every render <= output (incl. odd DLAA)
    //    - post_turns LDS tile footprint (ls_n[400]) stays strictly e.x < 16 && e.y < 25 across jitters
    //    - last 2 output cols/rows 5-tap downsample filter footprint stays in-bounds (0 OOB)
    const float jitters[3] = {-0.5f, 0.0f, 0.5f};
    if ((tc.output.x & 1) == 0 && internal.x != (tc.output.x * 3) / 2) {
        fail(std::string(tc.name) + " even output.x must remain 0-ULP identical to out*3/2");
        return;
    }
    if ((tc.output.y & 1) == 0 && internal.y != (tc.output.y * 3) / 2) {
        fail(std::string(tc.name) + " even output.y must remain 0-ULP identical to out*3/2");
        return;
    }
    if (tc.render.x <= tc.output.x && tc.render.y <= tc.output.y) {
        if (int64_t(tc.render.x) * 3 > int64_t(internal.x) * 2 ||
            int64_t(tc.render.y) * 3 > int64_t(internal.y) * 2) {
            fail(std::string(tc.name) + " violated render*3 <= internal*2");
            return;
        }
        const float scale_x = float(tc.render.x) / float(internal.x);
        const float sy_lds = float(tc.render.y) / float(internal.y);
        for (float jit : jitters) {
            for (uint32_t tx = 0; tx < plan.gx_post; ++tx) {
                const int32_t gx0 = static_cast<int32_t>(tx * 16u);
                const float ax = std::fma(float(gx0) + 0.5f, scale_x, jit);
                const float bx = std::fma(float(gx0 + 15) + 0.5f, scale_x, jit);
                const int32_t ex = (static_cast<int32_t>(std::floor(bx - 0.5f)) + 2) -
                                   (static_cast<int32_t>(std::floor(ax - 0.5f)) - 1);
                if (ex < 0 || ex >= 16) {
                    fail(std::string(tc.name) + " post LDS e.x=" + std::to_string(ex) + " out of [0,15]");
                    return;
                }
            }
            for (uint32_t ty = 0; ty < plan.gy_post; ++ty) {
                const int32_t gy0 = static_cast<int32_t>(ty * 32u);
                const float ay = std::fma(sy_lds, float(gy0) + 0.5f, jit);
                const float by = std::fma(sy_lds, float(gy0 + 30) + 0.5f, jit);
                const int32_t ey = (static_cast<int32_t>(std::floor(by - 0.5f)) + 2) -
                                   (static_cast<int32_t>(std::floor(ay - 0.5f)) - 1);
                if (ey < 0 || ey >= 25) {
                    fail(std::string(tc.name) + " post LDS e.y=" + std::to_string(ey) + " out of [0,24]");
                    return;
                }
            }
        }
    }
    // Check last 2 output cols and rows: downsample 5-tap center cx/cy and clamped taps have 0 OOB,
    // and for odd outputs the last pixel's 5 taps sit strictly within [0, internal - 1].
    for (int32_t ox = std::max<int32_t>(0, tc.output.x - 2); ox < tc.output.x; ++ox) {
        const int32_t cx = static_cast<int32_t>(std::floor((float(ox) + 0.5f) * 1.5f));
        if (cx < 0 || cx >= internal.x) {
            fail(std::string(tc.name) + " downsample last-2 col center OOB");
            return;
        }
        if ((tc.output.x & 1) != 0 && ox == tc.output.x - 1 && cx + 2 >= internal.x) {
            fail(std::string(tc.name) + " odd output last-col +2 tap exceeds internal.x");
            return;
        }
    }
    for (int32_t oy = std::max<int32_t>(0, tc.output.y - 2); oy < tc.output.y; ++oy) {
        const int32_t cy = static_cast<int32_t>(std::floor((float(oy) + 0.5f) * 1.5f));
        if (cy < 0 || cy >= internal.y) {
            fail(std::string(tc.name) + " downsample last-2 row center OOB");
            return;
        }
        if ((tc.output.y & 1) != 0 && oy == tc.output.y - 1 && cy + 2 >= internal.y) {
            fail(std::string(tc.name) + " odd output last-row +2 tap exceeds internal.y");
            return;
        }
    }
}

void test_odd_output_matrix() {
    static constexpr I2 kOutputs[] = {
        {1919, 1079},
        {2559, 1439},
        {3839, 2159},
        {1707, 960},
        {101, 101},
        {17, 17},
        {1920, 1080},
        {3840, 2160},
    };
    struct ScaleSpec {
        const char* tag;
        double scale;
    };
    static constexpr ScaleSpec kScales[] = {
        {"DLAA_100", 1.0},
        {"99pct", 0.99},
        {"Quality", 1.0 / 1.5},
        {"Perf", 0.5},
        {"UltraPerf", 1.0 / 3.0},
    };
    const uint32_t band_heights[] = {4u, 6u, 8u};
    for (const I2 out : kOutputs) {
        const I2 in_sz = internal_of(out);
        const int32_t exp_w = (((out.x + 1) & ~1) * 3) / 2;
        const int32_t exp_h = (((out.y + 1) & ~1) * 3) / 2;
        if (in_sz.x != exp_w || in_sz.y != exp_h) {
            fail("internal_dim formula mismatch for " + std::to_string(out.x) + "x" + std::to_string(out.y));
            continue;
        }
        for (const auto& sc : kScales) {
            const int32_t rw = std::max<int32_t>(1, static_cast<int32_t>(std::floor(double(out.x) * sc.scale)));
            const int32_t rh = std::max<int32_t>(1, static_cast<int32_t>(std::floor(double(out.y) * sc.scale)));
            const std::string label = std::to_string(out.x) + "x" + std::to_string(out.y) + "_" + sc.tag;
            const Case tc{label.c_str(), {rw, rh}, out};
            for (uint32_t bpr : band_heights) {
                test_case(tc, bpr);
            }
        }
    }
}

void test_guards_and_sanitization() {
    // Push constant byte size checks (also enforced by static_assert in w64_post_turns.hpp).
    if (sizeof(PostTurnsPC) > kMaxTurnsPushBytes ||
        sizeof(DownsampleTurnsPC) > kMaxTurnsPushBytes ||
        sizeof(DownsampleTlTurnsPC) != 208u ||
        sizeof(DownsampleTlTurnsPC) > kMaxTurnsPushBytes) {
        fail("push constant size exceeds 244 bytes or DownsampleTlTurnsPC != 208 B");
    }
    // Non-3:2 ratios must reject cleanly.
    const auto bad_ratio = compute_post_turns_plan({1920, 1080}, {1920, 1080}, 6);
    if (bad_ratio.supported) fail("1:1 ratio should be rejected");
    const auto bad_zero = compute_post_turns_plan({0, 0}, {1280, 720}, 6);
    if (bad_zero.supported) fail("zero dims should be rejected");
    // Band height clamping/defaulting.
    if (onr::w64::sanitize_band_post_rows(0) != 6) fail("default band_post_rows != 6");
    if (onr::w64::sanitize_band_post_rows(2) != 4) fail("band_post_rows(2) != 4");
    if (onr::w64::sanitize_band_post_rows(5) != 6) fail("band_post_rows(5) != 6");
    if (onr::w64::sanitize_band_post_rows(12) != 8) fail("band_post_rows(12) != 8");
}

void test_tl_turns_abi_and_eligibility() {
    PostPC pp{};
    pp.size = {2880, 1620};
    pp.lr_size = {1280, 720};
    pp.origin = {0, 0};
    pp.end = pp.size;
    pp.slice = pp.size;
    pp.reset = 16u;

    DownsamplePC ds{};
    ds.rg = 0x10000ull;
    ds.b = 0x20000ull;
    ds.dst = 0x30000ull;
    ds.exposure = 0x40000ull;
    ds.in_size = pp.size;
    ds.out_size = {1920, 1080};
    ds.out_origin = {0, 0};
    ds.out_end = ds.out_size;
    ds.slice = ds.in_size;
    ds.slice_x = {0, ds.in_size.x};

    DownsampleTlPC dtl{};
    dtl.d = ds;
    dtl.tl = 0x50000ull;
    dtl.pmv = 0x60000ull;
    dtl.hist_in = 0x70000ull;
    dtl.hist_out = 0x80000ull;
    dtl.lr_size = pp.lr_size;
    dtl.scale[0] = float(pp.lr_size.x) / float(ds.out_size.x);
    dtl.scale[1] = float(pp.lr_size.y) / float(ds.out_size.y);
    dtl.offset[0] = 0.25f;
    dtl.offset[1] = -0.25f;
    dtl.offset_out[0] = 0.375f;
    dtl.offset_out[1] = -0.375f;
    dtl.mv_scale[0] = float(ds.out_size.x) / float(ds.in_size.x);
    dtl.mv_scale[1] = float(ds.out_size.y) / float(ds.in_size.y);
    dtl.weight = 0.25f;
    dtl.reset = 1u | 2u | 4u;
    dtl.tl_view = 5u;
    dtl.tl_origin = 16u | (32u << 16u);

    const DownsampleTlTurnsPC packed =
        make_downsample_tl_turns_pc(dtl, 0x90000ull, 180u, 51u, 42u);
    if (packed.d.rg != ds.rg || packed.d.b != ds.b || packed.d.dst != ds.dst ||
        packed.d.exposure != ds.exposure || packed.tl != dtl.tl || packed.pmv != dtl.pmv ||
        packed.hist_in != dtl.hist_in || packed.hist_out != dtl.hist_out ||
        packed.lr_size.x != dtl.lr_size.x || packed.lr_size.y != dtl.lr_size.y ||
        packed.scale[0] != dtl.scale[0] || packed.scale[1] != dtl.scale[1] ||
        packed.offset[0] != dtl.offset[0] || packed.offset[1] != dtl.offset[1] ||
        packed.offset_out[0] != dtl.offset_out[0] || packed.offset_out[1] != dtl.offset_out[1] ||
        packed.mv_scale[0] != dtl.mv_scale[0] || packed.mv_scale[1] != dtl.mv_scale[1] ||
        packed.weight != dtl.weight || packed.reset != dtl.reset ||
        packed.tl_view != dtl.tl_view || packed.tl_origin != dtl.tl_origin ||
        packed.rows_addr != 0x90000ull || packed.row_y0 != 0u ||
        packed.wait_blocks != 180u || packed.post_rows_total != 51u || packed.diag_epoch != 42u ||
        packed.zero_addr != 0ull || packed.zero_epoch != 0u || packed.zero_tiles_x != 0u) {
        fail("make_downsample_tl_turns_pc field copy mismatch");
    }
    const DownsampleTlTurnsPC packed_kz =
        make_downsample_tl_turns_pc(dtl, 0x90000ull, 180u, 51u, 42u, 0xA0000ull, 7u, 120u);
    if (packed_kz.zero_addr != 0xA0000ull || packed_kz.zero_epoch != 7u || packed_kz.zero_tiles_x != 120u) {
        fail("make_downsample_tl_turns_pc known_zero field copy mismatch");
    }
    const DownsampleTlTurnsPC packed_kz_partial =
        make_downsample_tl_turns_pc(dtl, 0x90000ull, 180u, 51u, 42u, 0xA0000ull, 0u, 120u);
    if (packed_kz_partial.zero_addr != 0ull || packed_kz_partial.zero_epoch != 0u || packed_kz_partial.zero_tiles_x != 0u) {
        fail("make_downsample_tl_turns_pc partial known_zero args must stay disabled");
    }

    PostTurnsEligibility base{};
    base.fast = true;
    base.lite_post = true;

    // Non-TL allowed for both FP16 and FP32 turns.
    if (!post_turns_eligible(base, pp, ds)) fail("non-TL FP16 should be eligible");
    {
        auto e = base;
        e.use_f32 = true;
        if (!post_turns_eligible(e, pp, ds)) fail("non-TL FP32 should be eligible");
    }

    // TL with TLMV=0, TLO=0, !post_f32 allowed (both BDA and D3D direct tl_view).
    {
        auto e = base;
        e.has_transparency = true;
        if (!post_turns_eligible(e, pp, ds, &dtl)) fail("TL (TLMV=0, TLO=0, BDA) should be eligible");

        DownsampleTlPC dtl_view_only = dtl;
        dtl_view_only.tl = 0;
        dtl_view_only.tl_view = 3u;
        if (post_turns_eligible(e, pp, ds, &dtl_view_only)) {
            fail("TL direct view without use_d3d_uav should be rejected");
        }
        e.use_d3d_uav = true;
        if (!post_turns_eligible(e, pp, ds, &dtl_view_only)) {
            fail("TL direct view with use_d3d_uav should be eligible");
        }
    }

    // TL rejections: TLMV != 0, TLO != 0, use_f32 == true, missing hist buffers, or invalid geometry.
    {
        auto e = base;
        e.has_transparency = true;
        e.has_transparency_motion = true;
        if (post_turns_eligible(e, pp, ds, &dtl)) fail("TL with has_transparency_motion should be rejected");
    }
    {
        auto e = base;
        e.has_transparency = true;
        e.has_transparency_opacity = true;
        if (post_turns_eligible(e, pp, ds, &dtl)) fail("TL with has_transparency_opacity should be rejected");
    }
    {
        auto e = base;
        e.has_transparency = true;
        e.use_f32 = true;
        if (post_turns_eligible(e, pp, ds, &dtl)) fail("TL with post_f32 should be rejected");
    }
    {
        auto e = base;
        e.has_transparency = true;
        DownsampleTlPC bad = dtl;
        bad.tlmv = 0x1000ull;
        if (post_turns_eligible(e, pp, ds, &bad)) fail("TL with dtl.tlmv != 0 should be rejected");
        bad = dtl;
        bad.op = 0x2000ull;
        if (post_turns_eligible(e, pp, ds, &bad)) fail("TL with dtl.op != 0 should be rejected");
        bad = dtl;
        bad.hist_in = 0;
        if (post_turns_eligible(e, pp, ds, &bad)) fail("TL with null hist_in should be rejected");
        bad = dtl;
        bad.hist_out = 0;
        if (post_turns_eligible(e, pp, ds, &bad)) fail("TL with null hist_out should be rejected");
    }
    {
        auto e = base;
        e.has_transparency = true;
        e.has_capture = true;
        if (post_turns_eligible(e, pp, ds, &dtl)) fail("TL with capture should be rejected");
        e.has_capture = false;
        e.has_display_history = true;
        if (post_turns_eligible(e, pp, ds, &dtl)) fail("TL with display_history should be rejected");
        e.has_display_history = false;
        PostPC bad_pp = pp;
        bad_pp.reset = 0u;
        if (post_turns_eligible(e, bad_pp, ds, &dtl)) fail("TL without sampler reset bit should be rejected");
    }
}

}  // namespace

int main() {
    const Case cases[] = {
        {"720p_Q", {854, 480}, {1280, 720}},
        {"1080p_Q", {1280, 720}, {1920, 1080}},
        {"1440p_Q", {1707, 960}, {2560, 1440}},
        {"4K_Q", {2560, 1440}, {3840, 2160}},
        {"1440p_DLAA", {2560, 1440}, {2560, 1440}},
        {"1707x960_Q", {1138, 640}, {1707, 960}},
        {"2559x1439_Q", {1706, 959}, {2559, 1439}},
        {"1366x768_Q", {911, 512}, {1366, 768}},
        {"4K_Perf", {1920, 1080}, {3840, 2160}},
    };
    const uint32_t band_heights[] = {4u, 6u, 8u};

    test_guards_and_sanitization();
    test_tl_turns_abi_and_eligibility();
    test_odd_output_matrix();
    for (const auto& tc : cases) {
        for (uint32_t bpr : band_heights) {
            test_case(tc, bpr);
        }
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf(
        "PASS: %zu resolutions x %zu band heights (4/6/8), PostTurnsPC=%zu B, DownsampleTurnsPC=%zu B, DownsampleTlTurnsPC=%zu B (max %u B)\n",
        sizeof(cases) / sizeof(cases[0]), sizeof(band_heights) / sizeof(band_heights[0]),
        sizeof(PostTurnsPC), sizeof(DownsampleTurnsPC), sizeof(DownsampleTlTurnsPC), kMaxTurnsPushBytes);
    return 0;
}
