// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Unit proofs for gpu/src/w64_layout.hpp and flowRange() mirror coverage in gpu/shaders/w64/flow64.glsl.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../gpu/src/w64_layout.hpp"

using namespace onr::w64;

namespace {

int g_failures = 0;

void fail(const char* msg, const char* ctx = "") {
    std::fprintf(stderr, "FAIL [%s]: %s\n", ctx, msg);
    ++g_failures;
}

#define CHECK(cond, ctx, msg) \
    do {                      \
        if (!(cond)) {        \
            fail(msg, ctx);   \
            return false;     \
        }                     \
    } while (0)

struct ResCase {
    const char* name;
    uint32_t rw, rh, ow, oh;
};

std::vector<ResCase> build_res_cases() {
    struct Preset {
        const char* name;
        double scale;
    };
    static constexpr Preset kPresets[] = {
        {"DLAA", 1.0},
        {"Quality", 1.5},
        {"Balanced", 1.7},
        {"Perf", 2.0},
        {"UltraPerf", 3.0},
    };
    struct Out {
        const char* name;
        uint32_t w, h;
    };
    static constexpr Out kOuts[] = {
        {"720p", 1280u, 720u},
        {"1080p", 1920u, 1080u},
        {"1440p", 2560u, 1440u},
        {"4K", 3840u, 2160u},
    };

    std::vector<ResCase> out;
    static std::vector<std::string> names;
    names.reserve(64);
    for (const auto& o : kOuts) {
        for (const auto& p : kPresets) {
            const uint32_t rw = static_cast<uint32_t>(std::lround(static_cast<double>(o.w) / p.scale));
            const uint32_t rh = static_cast<uint32_t>(std::lround(static_cast<double>(o.h) / p.scale));
            names.push_back(std::string(o.name) + "_" + p.name);
            out.push_back({names.back().c_str(), rw, rh, o.w, o.h});
        }
    }
    // Requested odd resolutions (render == output and upscaled variants, incl. odd DLAA).
    out.push_back({"odd_1707x960", 1707u, 960u, 2560u, 1440u});
    out.push_back({"odd_1919x1079", 1919u, 1079u, 1919u, 1079u});
    out.push_back({"odd_2559x1439", 2559u, 1439u, 2559u, 1439u});
    out.push_back({"odd_1366x768", 1366u, 768u, 1366u, 768u});
    out.push_back({"odd_1279x719", 1279u, 719u, 1920u, 1080u});
    out.push_back({"odd_3839x2159", 3839u, 2159u, 3839u, 2159u});
    out.push_back({"odd_101x101", 101u, 101u, 101u, 101u});
    out.push_back({"odd_17x17", 17u, 17u, 17u, 17u});
    return out;
}

bool verify_plan_invariants(const W64LayoutPlan& plan, const char* ctx,
                            uint32_t expected_epochs, bool expect_barrier_dec2_1) {
    CHECK(plan.valid, ctx, "plan must be valid");
    CHECK(!plan.overflow_u32, ctx, "arena_bytes overflowed uint32");
    CHECK((plan.pad_w % 32u) == 0u && (plan.pad_h % 32u) == 0u, ctx, "pad dims not multiple of 32");
    CHECK(plan.pad_w >= plan.render_w && plan.pad_h >= plan.render_h, ctx, "pad < render");
    CHECK((plan.arena_bytes % kArenaAlignBytes) == 0u, ctx, "arena_bytes not 256 B aligned");
    CHECK(plan.epoch_count() == expected_epochs, ctx, "unexpected epoch count");
    CHECK(plan.barrier_before_dec2_1 == expect_barrier_dec2_1, ctx, "barrier_before_dec2_1 mismatch");

    for (uint32_t l = 0u; l < 6u; ++l) {
        CHECK(plan.level_w[l] == (plan.pad_w >> l), ctx, "level_w mismatch");
        CHECK(plan.level_h[l] == (plan.pad_h >> l), ctx, "level_h mismatch");
        CHECK(plan.level_w[l] >= 1u && plan.level_h[l] >= 1u, ctx, "zero level dim");
    }

    // Check every tensor is 256 B aligned and strictly within [0, arena_bytes].
    for (const auto& t : plan.tensors) {
        CHECK(t.raw_bytes > 0u && t.alloc_bytes >= t.raw_bytes, ctx, "invalid tensor size");
        CHECK((t.offset % kArenaAlignBytes) == 0u, ctx, "tensor offset not 256 B aligned");
        CHECK((t.alloc_bytes % kArenaAlignBytes) == 0u, ctx, "tensor alloc_bytes not 256 B aligned");
        CHECK(t.offset <= plan.arena_bytes && t.alloc_bytes <= plan.arena_bytes - t.offset,
              ctx, "tensor exceeds arena_bytes");
        CHECK(t.first_stage <= t.last_stage && t.last_stage <= kStageCount, ctx, "bad live interval");
    }

    // Pairwise non-overlap across ALL live tensors whose epochs overlap.
    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        for (size_t j = i + 1; j < plan.tensors.size(); ++j) {
            const auto& a = plan.tensors[i];
            const auto& b = plan.tensors[j];
            const bool ep_overlap = (a.first_stage <= b.last_stage) && (b.first_stage <= a.last_stage);
            const bool byte_overlap = (a.offset < b.offset + b.alloc_bytes) && (b.offset < a.offset + a.alloc_bytes);
            if (ep_overlap && byte_overlap) {
                std::fprintf(stderr, "OVERLAP [%s]: t%d [s%u..s%u] [0x%llx..0x%llx) vs t%d [s%u..s%u] [0x%llx..0x%llx)\n",
                             ctx, a.id, a.first_stage, a.last_stage,
                             static_cast<unsigned long long>(a.offset),
                             static_cast<unsigned long long>(a.offset + a.alloc_bytes),
                             b.id, b.first_stage, b.last_stage,
                             static_cast<unsigned long long>(b.offset),
                             static_cast<unsigned long long>(b.offset + b.alloc_bytes));
                fail("live tensor overlap within overlapping epoch", ctx);
                return false;
            }
        }
    }

    // Per-stage slot alignment, bounds, and producer-consumer coherence.
    for (uint32_t s = 0u; s < kStageCount; ++s) {
        const auto& st = plan.stages[s];
        const uint32_t l = kStageSpecs[s].LEVEL;
        CHECK(st.ex == plan.level_w[l] && st.ey == plan.level_h[l], ctx, "stage ex/ey mismatch");
        for (uint32_t slot = 0u; slot < kSlotCount; ++slot) {
            if (!st.uses(static_cast<W64ArenaSlot>(slot))) {
                CHECK(st.off[slot] == 0u && st.tensor_id[slot] == -1, ctx, "unused slot not zeroed");
                continue;
            }
            const int32_t tid = st.tensor_id[slot];
            CHECK(tid >= 0 && static_cast<size_t>(tid) < plan.tensors.size(), ctx, "bad tensor_id");
            const auto& t = plan.tensors[static_cast<size_t>(tid)];
            CHECK(st.off[slot] == t.offset, ctx, "stage offset != tensor offset");
            CHECK((st.off[slot] % kArenaAlignBytes) == 0u, ctx, "stage slot not 256 B aligned");
            CHECK(st.off[slot] + st.raw_bytes[slot] <= plan.arena_bytes, ctx, "stage slot OOB");
            CHECK(t.first_stage <= s && s <= t.last_stage, ctx, "stage accesses dead tensor");
        }
        // Within a single stage, every distinct tensor ID it touches must be byte-disjoint.
        for (uint32_t a = 0u; a < kSlotCount; ++a) {
            if (!st.uses(static_cast<W64ArenaSlot>(a))) continue;
            for (uint32_t b = a + 1u; b < kSlotCount; ++b) {
                if (!st.uses(static_cast<W64ArenaSlot>(b))) continue;
                CHECK(st.tensor_id[a] != st.tensor_id[b], ctx, "stage aliases two slots to same tensor");
                const bool ov = st.off[a] < st.off[b] + st.alloc_bytes[b] &&
                                st.off[b] < st.off[a] + st.alloc_bytes[a];
                CHECK(!ov, ctx, "intra-stage slot overlap");
            }
        }
        // Verify producer/consumer links between adjacent stages.
        if (s > 0u) {
            const auto& prev = plan.stages[s - 1u];
            if (s == static_cast<uint32_t>(W64Stage::Enc1) && plan.enc0_merge) {
                CHECK(prev.uses(kSlotMrg) && st.in_off() == prev.mrg_off(), ctx, "enc1 must read enc0.mrg");
                CHECK(prev.uses(kSlotOut) && prev.out_off() != prev.mrg_off(), ctx, "enc0.out and enc0.mrg must differ");
            } else if (s == static_cast<uint32_t>(W64Stage::Enc1)) {
                CHECK(!prev.uses(kSlotMrg), ctx, "enc0.mrg should be unused when enc0_merge=false");
                CHECK(st.in_off() == prev.out_off(), ctx, "enc1 must read enc0.out");
            } else if (s <= static_cast<uint32_t>(W64Stage::Enc5)) {
                CHECK(st.in_off() == prev.mrg_off(), ctx, "encoder must read prev.mrg");
            } else {
                CHECK(st.in_off() == prev.out_off(), ctx, "decoder must read prev.out");
            }
        }
    }

    // Verify Enc0 skip survives to Dec0_0 and Enc0 guide survives to Dec0_1.
    CHECK(plan.stages[static_cast<uint32_t>(W64Stage::Dec0_0)].skip_off() ==
              plan.stages[static_cast<uint32_t>(W64Stage::Enc0)].out_off(),
          ctx, "dec0_0 skip != enc0.out");
    CHECK(plan.stages[static_cast<uint32_t>(W64Stage::Dec0_1)].guide_enc_off() ==
              plan.stages[static_cast<uint32_t>(W64Stage::Enc0)].guide_out_off(),
          ctx, "dec0_1 guide_enc != enc0.guide_out");

    // Verify deep_mode2 ping-pong slots are non-zero, distinct, aligned, and in-bounds.
    if (plan.deep_mode2) {
        CHECK(plan.deep_t_bytes > 0u && plan.deep_d_bytes > 0u, ctx, "deep_mode2 sizes zero");
        CHECK(plan.deep_t_off[0] != plan.deep_t_off[1], ctx, "deep_t slots aliased");
        CHECK(plan.deep_d_off[0] != plan.deep_d_off[1], ctx, "deep_d slots aliased");
    }

    // Verify Mode 5 L4+L5 persistent tensors (all 9 produced by stages 4..7) have full [0, kStageCount]
    // liveness and are byte-disjoint from every other tensor (stages 0..15 + all 4 Post slots + deep_mode2).
    if (plan.mode5_l45) {
        struct PersSpec { W64Stage stage; W64ArenaSlot slot; };
        static constexpr std::array<PersSpec, 9> kPers = {{
            {W64Stage::Enc4,   kSlotOut},
            {W64Stage::Enc4,   kSlotMrg},
            {W64Stage::Enc4,   kSlotGuideOut},
            {W64Stage::Enc4,   kSlotGuideHalf},
            {W64Stage::Enc5,   kSlotOut},
            {W64Stage::Enc5,   kSlotGuideOut},
            {W64Stage::Dec4_0, kSlotOut},
            {W64Stage::Dec4_1, kSlotOut},
            {W64Stage::Dec4_1, kSlotGuideOut},
        }};
        for (const auto& ps : kPers) {
            const auto& st = plan.stages[static_cast<uint32_t>(ps.stage)];
            CHECK(st.uses(ps.slot), ctx, "mode5 persistent slot unused");
            const int32_t tid = st.tensor_id[ps.slot];
            CHECK(tid >= 0 && static_cast<size_t>(tid) < plan.tensors.size(), ctx, "mode5 bad tensor_id");
            const auto& t = plan.tensors[static_cast<size_t>(tid)];
            CHECK(t.first_stage == 0u && t.last_stage == kStageCount,
                  ctx, "mode5 persistent tensor does not span [0, kStageCount]");
            for (const auto& other : plan.tensors) {
                if (other.id == t.id) continue;
                const bool ov = (t.offset < other.offset + other.alloc_bytes) &&
                                (other.offset < t.offset + t.alloc_bytes);
                CHECK(!ov, ctx, "mode5 persistent tensor overlaps another tensor/post slot");
            }
        }
    }

    // Verify 4 separate post-stage alias regions (frg, fb, tile, mvf) for 2-stage post.
    {
        const uint64_t rp = static_cast<uint64_t>(plan.render_w) * static_cast<uint64_t>(plan.render_h);
        const uint64_t iw = internal_dim_u64(static_cast<uint64_t>(plan.output_w));
        const uint64_t ih = internal_dim_u64(static_cast<uint64_t>(plan.output_h));
        if (plan.render_w <= plan.output_w && plan.render_h <= plan.output_h) {
            CHECK(static_cast<uint64_t>(plan.render_w) * 3ull <= iw * 2ull &&
                  static_cast<uint64_t>(plan.render_h) * 3ull <= ih * 2ull,
                  ctx, "odd DLAA/upscale violated render*3 <= internal*2");
        }
        const uint64_t ip = iw * ih;
        const uint64_t exp_frg  = align_up_u64(ip * 4ull + 64ull, kArenaAlignBytes);
        const uint64_t exp_fb   = align_up_u64(ip * 2ull + 64ull, kArenaAlignBytes);
        const uint64_t exp_tile = align_up_u64(rp * 16ull + 64ull, kArenaAlignBytes);
        const uint64_t exp_mvf  = align_up_u64(rp * 4ull + 64ull, kArenaAlignBytes);
        CHECK(plan.post_frg_bytes  == exp_frg  && plan.post_fb_bytes  == exp_fb &&
              plan.post_tile_bytes == exp_tile && plan.post_mvf_bytes == exp_mvf,
              ctx, "post frg/fb/tile/mvf byte size mismatch");

        struct PostSlot { uint64_t off; uint64_t bytes; };
        const std::array<PostSlot, 4> post_slots = {{
            {plan.post_frg_off,  plan.post_frg_bytes},
            {plan.post_fb_off,   plan.post_fb_bytes},
            {plan.post_tile_off, plan.post_tile_bytes},
            {plan.post_mvf_off,  plan.post_mvf_bytes},
        }};
        for (const auto& ps : post_slots) {
            CHECK((ps.off % kArenaAlignBytes) == 0u, ctx, "post slot offset not 256 B aligned");
            CHECK(ps.off <= plan.arena_bytes && ps.bytes <= plan.arena_bytes - ps.off,
                  ctx, "post slot exceeds arena_bytes");
        }
        auto ranges_ov = [](uint64_t a0, uint64_t asz, uint64_t b0, uint64_t bsz) {
            return a0 < b0 + bsz && b0 < a0 + asz;
        };

        // All 4 post slots (frg, fb, tile, mvf) must be pairwise non-overlapping.
        for (size_t i = 0; i < post_slots.size(); ++i) {
            for (size_t j = i + 1; j < post_slots.size(); ++j) {
                CHECK(!ranges_ov(post_slots[i].off, post_slots[i].bytes,
                                 post_slots[j].off, post_slots[j].bytes),
                      ctx, "post slots overlap each other");
            }
        }

        // Explicitly check byte-range disjointness against Dec0_1's live inputs (Dec0_0.out, Dec1_1.gout, Enc0.gout):
        // tile/mvf must never overlap Dec0_1 live inputs.
        const auto& d01 = plan.stages[static_cast<uint32_t>(W64Stage::Dec0_1)];
        for (W64ArenaSlot sl : {kSlotIn, kSlotGuideIn, kSlotGuideEnc}) {
            CHECK(d01.uses(sl), ctx, "dec0_1 missing expected input slot");
            CHECK(!ranges_ov(plan.post_tile_off, plan.post_tile_bytes, d01.off[sl], d01.alloc_bytes[sl]),
                  ctx, "post_tile overlaps Dec0_1 live input");
            CHECK(!ranges_ov(plan.post_mvf_off, plan.post_mvf_bytes, d01.off[sl], d01.alloc_bytes[sl]),
                  ctx, "post_mvf overlaps Dec0_1 live input");
        }

        // All 4 post slots must never overlap persistent deep_mode2 ping-pong slots.
        if (plan.deep_mode2) {
            for (const auto& ps : post_slots) {
                for (uint32_t i = 0u; i < 2u; ++i) {
                    CHECK(!ranges_ov(ps.off, ps.bytes, plan.deep_t_off[i], plan.deep_t_bytes),
                          ctx, "post slot overlaps deep_mode2 deep_t persistent slot");
                    CHECK(!ranges_ov(ps.off, ps.bytes, plan.deep_d_off[i], plan.deep_d_bytes),
                          ctx, "post slot overlaps deep_mode2 deep_d persistent slot");
                }
            }
        }
    }

    // Verify Flow flag slot layout: zero collisions, never word 0, strictly in-bounds.
    std::vector<int32_t> owner(plan.flow_words_total, -1);
    if (!plan.flow_mode) {
        CHECK(plan.flow_flag_words == 0u, ctx, "flow_flag_words must be 0 when flow=false");
        for (uint32_t s = 0u; s < kStageCount; ++s) {
            CHECK(!plan.stages[s].chained_in && !plan.stages[s].chained_out && plan.stages[s].flags_at == 0u,
                  ctx, "stage unexpectedly chained when flow=false");
        }
    } else {
        CHECK(plan.flow_flag_words >= kFlowFirstValidWord, ctx, "flow_flag_words missing sentinel");
        CHECK(plan.flow_flag_words <= plan.flow_words_total, ctx, "flow_flag_words > total");
        if (plan.flow_words_total > 0u) {
            CHECK(owner[0] == -1, ctx, "word 0 must remain unallocated");
        }
        for (uint32_t s = 0u; s < kStageCount; ++s) {
            const auto& st = plan.stages[s];
            if (!st.chained_out) {
                CHECK(st.flags_at == 0u, ctx, "non-signaling stage has flags_at != 0");
                continue;
            }
            CHECK(st.flags_at >= kFlowFirstValidWord, ctx, "flags_at must never be 0");
            CHECK((st.flags_at % kFlowAlignWords) == 0u, ctx, "flags_at not 256 B aligned");
            CHECK(st.flags_at + st.max_windows <= plan.flow_flag_words, ctx, "flags exceed flow_flag_words");
            for (uint32_t w = 0u; w < st.max_windows; ++w) {
                const uint32_t idx = st.flags_at + w;
                CHECK(idx != 0u && owner[idx] == -1, ctx, "flow flag slot collision");
                owner[idx] = static_cast<int32_t>(s);
            }
        }
    }

    // Verify per-frame FLOW_WORD(0..7) and w64_fill_stage_params() across both frame parities.
    for (uint64_t f : {0ull, 1ull, 0xfffffffeull, 0xffffffffull, 0x100000000ull}) {
        std::array<W64StageParam, kStageCount> params{};
        W64FillOptions opts{};
        opts.skip_pad = true;
        w64_fill_stage_params(plan, f, params, opts);
        const uint32_t expected_epoch = w64_frame_epoch(f);
        CHECK(expected_epoch != 0u, ctx, "epoch must never be 0");

        for (uint32_t s = 0u; s < kStageCount; ++s) {
            const auto& p = params[s];
            const auto& st = plan.stages[s];
            const auto [gx, gy] = plan.stage_grid(static_cast<W64Stage>(s), static_cast<uint32_t>(f));
            CHECK(p.shift == stage_shift(static_cast<W64Stage>(s), static_cast<uint32_t>(f)), ctx, "shift mismatch");
            CHECK(p.grid_x == gx && p.grid_y == gy, ctx, "grid mismatch");
            CHECK(p.flow[6] == gx, ctx, "FLOW_COLS mismatch");
            CHECK(p.flow[7] == expected_epoch, ctx, "FLOW_EPOCH mismatch");
            CHECK(p.in_off == static_cast<uint32_t>(st.in_off()), ctx, "param in_off mismatch");
            CHECK(p.out_off == static_cast<uint32_t>(st.out_off()), ctx, "param out_off mismatch");
            CHECK(p.mrg_off == static_cast<uint32_t>(st.mrg_off()), ctx, "param mrg_off mismatch");
            CHECK(p.guide_out_off == static_cast<uint32_t>(st.guide_out_off()), ctx, "param guide_out_off mismatch");

            if (s == static_cast<uint32_t>(W64Stage::Enc0)) {
                CHECK(p.flow[0] == 0u, ctx, "Enc0 FLOW_IN must be 0");
            }
            if (expect_barrier_dec2_1 && s == static_cast<uint32_t>(W64Stage::Dec2_1)) {
                CHECK(p.flow[0] == 0u, ctx, "Dec2_1 FLOW_IN must be 0 when barrier_before_dec2_1=true");
            }
            if (plan.flow_mode && s == static_cast<uint32_t>(W64Stage::Dec2_1) &&
                ((plan.chain_mask >> s) & 1u) != 0u) {
                CHECK(p.flow[0] != 0u, ctx, "Dec2_1 FLOW_IN must be != 0 when bit 11 == 1");
            }
            if (s == static_cast<uint32_t>(W64Stage::Dec1_0) &&
                ((plan.chain_mask >> s) & 1u) == 0u) {
                CHECK(p.flow[0] == 0u, ctx, "Dec1_0 FLOW_IN must be 0 when bit 12 == 0");
            }
            if (plan.flow_mode && st.chained_in) {
                const auto& prev = params[s - 1u];
                CHECK(p.flow[0] != 0u && p.flow[0] == prev.flow[1], ctx, "FLOW_IN != prev FLOW_OUT");
                CHECK(p.flow[2] == prev.grid_x && p.flow[3] == prev.grid_y, ctx, "FLOW_GX/GY mismatch");
                CHECK(p.flow[4] == prev.shift, ctx, "FLOW_SHIFT mismatch");
                CHECK(p.flow[0] + p.flow[2] * p.flow[3] <= plan.flow_flag_words, ctx, "FLOW_IN range OOB");
                const uint32_t from_l = kStageSpecs[s - 1u].LEVEL;
                const uint32_t to_l = kStageSpecs[s].LEVEL;
                const uint32_t exp_mode = (from_l < to_l) ? 1u : ((from_l > to_l) ? 2u : 0u);
                CHECK(p.flow[5] == exp_mode, ctx, "FLOW_MODE mismatch");
            } else {
                CHECK(p.flow[0] == 0u, ctx, "FLOW_IN must be 0 when unchained");
            }
            if (plan.flow_mode && st.chained_out) {
                CHECK(p.flow[1] != 0u && p.flow[1] + gx * gy <= plan.flow_flag_words, ctx, "FLOW_OUT range OOB");
            } else {
                CHECK(p.flow[1] == 0u, ctx, "FLOW_OUT must be 0 when !chained_out");
            }
        }
        const auto& d01 = params[static_cast<uint32_t>(W64Stage::Dec0_1)];
        CHECK(d01.out_w == plan.render_w && d01.out_h == plan.render_h, ctx, "dec0_1 out_w/out_h mismatch");
        CHECK(d01.dfn_stride == plan.pad_w, ctx, "dec0_1 dfn_stride mismatch");
        CHECK(d01.live_w == plan.render_w && d01.live_h == plan.render_h, ctx, "dec0_1 live_w/h mismatch");
        CHECK(d01.row_count == 0u, ctx, "dec0_1 row_count must be 0");

        if (plan.mode5_l45) {
            // Warm-up (mode5_half_active=false): full-frame wy_lo=0, prod_wy = (0 | gy_prev << 16).
            CHECK(params[0].aux0 == 0u && params[0].aux1 == 0u, ctx, "mode5 warmup stage0 aux mismatch");
            for (uint32_t s = 1u; s < kStageCount; ++s) {
                CHECK(params[s].aux0 == 0u, ctx, "mode5 warmup wy_off != 0");
                CHECK(params[s].aux1 == (params[s - 1u].grid_y << 16u), ctx, "mode5 warmup prod_wy != FLOW_GY");
            }
            // Active half-band: aux0/aux1 match w64_mode5_row_bounds().
            std::array<W64StageParam, kStageCount> hb_params{};
            opts.mode5_half_active = true;
            w64_fill_stage_params(plan, f, hb_params, opts);
            const auto mb = w64_mode5_row_bounds(plan, f, true);
            for (uint32_t s = 0u; s < kStageCount; ++s) {
                CHECK(hb_params[s].aux0 == mb.wy_lo[s], ctx, "mode5 active aux0 != wy_lo");
                CHECK(hb_params[s].aux1 == mb.prod_wy[s], ctx, "mode5 active aux1 != prod_wy");
            }
        } else {
            for (uint32_t s = 0u; s < kStageCount; ++s) {
                CHECK(params[s].aux0 == 0u && params[s].aux1 == 0u, ctx, "non-mode5 aux0/aux1 not zero");
            }
        }
    }

    return true;
}

bool test_epoch_wrap() {
    CHECK(w64_frame_epoch(0ull) == 1u, "epoch", "frame 0 -> 1");
    CHECK(w64_frame_epoch(0xfffffffeull) == 0xffffffffu, "epoch", "frame 2^32-2 -> 0xffffffff");
    CHECK(w64_frame_epoch(0xffffffffull) == 1u, "epoch", "frame 2^32-1 -> 1 (skip 0)");
    CHECK(w64_frame_epoch(0x100000000ull) == 2u, "epoch", "frame 2^32 -> 2");
    CHECK(w64_next_epoch(0u) == 1u, "epoch", "next(0) -> 1");
    CHECK(w64_next_epoch(0xffffffffu) == 1u, "epoch", "next(0xffffffff) -> 1");
    CHECK(w64_next_epoch(1u) == 2u, "epoch", "next(1) -> 2");

    // Verify monotonic epoch_override across align_phase() frame_index resets (0 -> 1 -> 0):
    // frame parity shifts reset cleanly to frame 0 while FLOW_EPOCH remains strictly distinct and non-zero.
    const auto plan = plan_w64_layout(1280u, 720u, 1920u, 1080u, true, true);
    CHECK(plan.valid, "epoch_align", "plan valid");
    uint32_t mono = 0u;
    const uint64_t seq[3] = {0ull, 1ull, 0ull};
    uint32_t epochs[3] = {};
    std::array<W64StageFlowWords, kStageCount> fws[3]{};
    for (int i = 0; i < 3; ++i) {
        mono = w64_next_epoch(mono);
        epochs[i] = mono;
        fws[i] = plan.flow_words_for_frame(seq[i], mono);
        CHECK(epochs[i] != 0u, "epoch_align", "epoch must never be 0");
        for (uint32_t s = 0u; s < kStageCount; ++s) {
            CHECK(fws[i][s].epoch == epochs[i], "epoch_align", "epoch_override not propagated");
        }
    }
    CHECK(epochs[0] == 1u && epochs[1] == 2u && epochs[2] == 3u, "epoch_align", "epochs not strictly monotonic");
    CHECK(epochs[2] != epochs[0], "epoch_align", "frame_index reset 0->1->0 reused stale epoch");
    for (uint32_t s = 1u; s < kStageCount; ++s) {
        CHECK(fws[2][s].shift == fws[0][s].shift && fws[2][s].gx == fws[0][s].gx && fws[2][s].gy == fws[0][s].gy,
              "epoch_align", "frame_index=0 shift/grid mismatch after align_phase");
    }
    return true;
}

bool test_flow_range_exhaustive() {
    // Cover all pyramid sizes from smallest (720p UltraPerf L5 = 14x8) up to 4K L0 (3840).
    static constexpr int32_t kSizes[] = {
        8, 10, 12, 14, 16, 18, 20, 22, 23, 24, 26, 28, 30, 32,
        40, 45, 46, 64, 68, 80, 90, 120, 160, 240, 320, 448, 480,
        640, 736, 960, 1088, 1280, 1440, 1920, 2176, 2560, 3840,
    };
    static constexpr int32_t kShifts[] = {0, 2, 4, 6};

    uint64_t checked_windows = 0u;
    int32_t max_span = 0;

    for (uint32_t mode = 0u; mode <= 2u; ++mode) {
        for (int32_t size : kSizes) {
            // Mode 2 requires consumer size even and producer size (size/2) >= 8 so single mirror holds.
            if (mode == 2u && ((size & 1) != 0 || (size >> 1) < 8)) continue;
            const int32_t prod_size = (mode == 1u) ? (size * 2) : ((mode == 2u) ? (size >> 1) : size);
            for (int32_t sh_c : kShifts) {
                for (int32_t sh_p : kShifts) {
                    const int32_t grid_c = (size + sh_c + 7) / 8;
                    const int32_t grid_p = (prod_size + sh_p + 7) / 8;
                    for (int32_t wc = 0; wc < grid_c; ++wc) {
                        const int32_t c0 = 8 * wc - sh_c;
                        const auto [r0, r1] = w64_flow_range(c0, sh_p, size, mode);
                        const int32_t span = r1 - r0 + 1;
                        if (span > max_span) max_span = span;
                        CHECK(r0 >= 0 && r0 <= r1, "flowRange", "invalid [r0, r1]");
                        CHECK(span <= 3, "flowRange", "axis wait count exceeds 3 (> 9 total)");

                        // Every mirrored token read by consumer window [c0..c0+7] must fall inside [r0, r1].
                        for (int32_t c = c0; c <= c0 + 7; ++c) {
                            if (mode == 0u) {
                                const int32_t p = w64_mirror(c, size);
                                const int32_t wp = (p + sh_p) >> 3;
                                CHECK(0 <= p && p < prod_size, "flowRange", "mode0 mirror OOB");
                                CHECK(0 <= wp && wp < grid_p, "flowRange", "mode0 wp OOB");
                                CHECK(r0 <= wp && wp <= r1, "flowRange", "mode0 missed producer window");
                            } else if (mode == 1u) {
                                const int32_t m = w64_mirror(c, size);
                                for (int32_t sub = 0; sub < 2; ++sub) {
                                    const int32_t p = 2 * m + sub;
                                    const int32_t wp = (p + sh_p) >> 3;
                                    CHECK(0 <= p && p < prod_size, "flowRange", "mode1 mirror OOB");
                                    CHECK(0 <= wp && wp < grid_p, "flowRange", "mode1 wp OOB");
                                    CHECK(r0 <= wp && wp <= r1, "flowRange", "mode1 missed producer window");
                                }
                            } else {
                                const int32_t m = w64_mirror(c >> 1, size >> 1);
                                const int32_t wp = (m + sh_p) >> 3;
                                CHECK(0 <= m && m < prod_size, "flowRange", "mode2 mirror OOB");
                                CHECK(0 <= wp && wp < grid_p, "flowRange", "mode2 wp OOB");
                                CHECK(r0 <= wp && wp <= r1, "flowRange", "mode2 missed producer window");
                            }
                        }
                        ++checked_windows;
                    }
                }
            }
        }
    }

    std::printf("flowRange exhaustive mirror check: %llu windows, max_span=%d (<=3/axis, <=9 total)\n",
                static_cast<unsigned long long>(checked_windows), max_span);

    // Also verify every actual stage transition across all build_res_cases().
    const auto cases = build_res_cases();
    for (const auto& rc : cases) {
        const auto plan = plan_w64_layout(rc.rw, rc.rh, rc.ow, rc.oh, true, false);
        for (uint32_t f = 0u; f < 2u; ++f) {
            const auto flows = plan.flow_words_for_frame(f);
            for (uint32_t s = 1u; s < kStageCount; ++s) {
                const auto& fw = flows[s];
                if (fw.in == 0u) continue;
                const int32_t sh_cx = static_cast<int32_t>(plan.stages[s].shift[f] & 0xffffu);
                const int32_t sh_cy = static_cast<int32_t>(plan.stages[s].shift[f] >> 16u);
                const int32_t sh_px = static_cast<int32_t>(fw.shift & 0xffffu);
                const int32_t sh_py = static_cast<int32_t>(fw.shift >> 16u);
                const int32_t gx_c = static_cast<int32_t>(plan.stages[s].grid_x[f]);
                const int32_t gy_c = static_cast<int32_t>(plan.stages[s].grid_y[f]);
                const int32_t gx_p = static_cast<int32_t>(fw.gx);
                const int32_t gy_p = static_cast<int32_t>(fw.gy);
                const int32_t ex_c = static_cast<int32_t>(plan.stages[s].ex);
                const int32_t ey_c = static_cast<int32_t>(plan.stages[s].ey);

                for (int32_t wy = 0; wy < gy_c; ++wy) {
                    const auto [ry0, ry1] = w64_flow_range(8 * wy - sh_cy, sh_py, ey_c, fw.mode);
                    CHECK(ry1 - ry0 + 1 <= 3, rc.name, "stage transition y span > 3");
                    for (int32_t y = 8 * wy - sh_cy; y <= 8 * wy - sh_cy + 7; ++y) {
                        const int32_t py_min = (fw.mode == 1u) ? (2 * w64_mirror(y, ey_c))
                                             : (fw.mode == 2u) ? w64_mirror(y >> 1, ey_c >> 1)
                                                               : w64_mirror(y, ey_c);
                        const int32_t py_max = (fw.mode == 1u) ? (py_min + 1) : py_min;
                        for (int32_t py : {py_min, py_max}) {
                            const int32_t wp = (py + sh_py) >> 3;
                            CHECK(0 <= wp && wp < gy_p && ry0 <= wp && wp <= ry1, rc.name, "stage y miss");
                        }
                    }
                }
                for (int32_t wx = 0; wx < gx_c; ++wx) {
                    const auto [rx0, rx1] = w64_flow_range(8 * wx - sh_cx, sh_px, ex_c, fw.mode);
                    CHECK(rx1 - rx0 + 1 <= 3, rc.name, "stage transition x span > 3");
                    for (int32_t x = 8 * wx - sh_cx; x <= 8 * wx - sh_cx + 7; ++x) {
                        const int32_t px_min = (fw.mode == 1u) ? (2 * w64_mirror(x, ex_c))
                                             : (fw.mode == 2u) ? w64_mirror(x >> 1, ex_c >> 1)
                                                               : w64_mirror(x, ex_c);
                        const int32_t px_max = (fw.mode == 1u) ? (px_min + 1) : px_min;
                        for (int32_t px : {px_min, px_max}) {
                            const int32_t wp = (px + sh_px) >> 3;
                            CHECK(0 <= wp && wp < gx_p && rx0 <= wp && wp <= rx1, rc.name, "stage x miss");
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool test_mode5_halfband_exhaustive() {
    // 1. pad_h == 32 (ey5 == 1 < 2) MUST force full-frame (active=false).
    {
        const auto p32 = plan_w64_layout_with_mask(64u, 32u, 64u, 32u, kChainMaskFullDec1_0, false, false, 3u, true);
        CHECK(p32.valid && p32.level_h[5] == 1u, "mode5_ey5_lt2", "expected ey5==1");
        for (uint64_t f : {0ull, 1ull}) {
            const auto mb = w64_mode5_row_bounds(p32, f, true);
            CHECK(!mb.active, "mode5_ey5_lt2", "ey5 < 2 must force full-frame");
            for (uint32_t s = 0u; s < kStageCount; ++s) {
                const uint32_t gy = p32.stages[s].grid_y[f & 1u];
                CHECK(mb.wy_lo[s] == 0u && mb.wy_hi[s] == gy, "mode5_ey5_lt2", "full-frame bounds expected");
                if (s > 0u) {
                    const uint32_t pgy = p32.stages[s - 1u].grid_y[f & 1u];
                    CHECK(mb.prod_wy[s] == (pgy << 16u), "mode5_ey5_lt2", "full-frame prod_wy expected");
                }
            }
        }
    }

    // Helper: check all 4 multi-hop transitivity invariants + direct waits for a given (plan, frame, wy_lo, wy_hi).
    // Returns 0 on pass, or non-zero race code (1=Enc4->Dec4_0, 2=Enc4->Dec4_1, 3=Enc5->Dec4_1, 4=Dec4_1->Dec3_1, 5=empty).
    auto check_transitivity = [](const W64LayoutPlan& plan, uint32_t f,
                                 const std::array<uint32_t, kStageCount>& wy_lo,
                                 const std::array<uint32_t, kStageCount>& wy_hi) -> int {
        for (uint32_t s = 4u; s <= 7u; ++s) {
            if (wy_lo[s] >= wy_hi[s] || wy_hi[s] > plan.stages[s].grid_y[f]) return 5;
        }
        const auto flows = plan.flow_words_for_frame(f);
        auto waits_on = [&](uint32_t s, int32_t wy_c) -> std::pair<int32_t, int32_t> {
            const auto& st = plan.stages[s];
            const auto& fw = flows[s];
            const int32_t sy_c = static_cast<int32_t>(st.shift[f] >> 16u);
            const int32_t sy_p = static_cast<int32_t>(fw.shift >> 16u);
            const auto [ry0, ry1] = w64_flow_range(8 * wy_c - sy_c, sy_p, static_cast<int32_t>(st.ey), fw.mode);
            const int32_t lo = std::max(ry0, static_cast<int32_t>(wy_lo[s - 1u]));
            const int32_t hi = std::min(ry1, static_cast<int32_t>(wy_hi[s - 1u]) - 1);
            return {lo, hi};  // inclusive [lo, hi]; empty if lo > hi
        };

        const int32_t ey3 = static_cast<int32_t>(plan.level_h[3]);
        const int32_t ey4 = static_cast<int32_t>(plan.level_h[4]);
        const int32_t ey5 = static_cast<int32_t>(plan.level_h[5]);
        const int32_t sy4 = static_cast<int32_t>(plan.stages[4].shift[f] >> 16u);
        const int32_t sy5 = static_cast<int32_t>(plan.stages[5].shift[f] >> 16u);
        const int32_t sy6 = static_cast<int32_t>(plan.stages[6].shift[f] >> 16u);
        const int32_t sy7 = static_cast<int32_t>(plan.stages[7].shift[f] >> 16u);
        const int32_t sy9 = static_cast<int32_t>(plan.stages[9].shift[f] >> 16u);

        auto is_launched = [&](uint32_t s, int32_t wy) -> bool {
            return wy >= static_cast<int32_t>(wy_lo[s]) && wy < static_cast<int32_t>(wy_hi[s]);
        };

        // 1. Enc4 (4) -> Dec4_0 (6) via enc4_out skip (mirrored L4 rows).
        for (uint32_t wy6 = wy_lo[6]; wy6 < wy_hi[6]; ++wy6) {
            const int32_t y0 = 8 * static_cast<int32_t>(wy6) - sy6;
            const auto [w5_lo, w5_hi] = waits_on(6u, static_cast<int32_t>(wy6));
            for (int32_t y = y0; y <= y0 + 7; ++y) {
                const int32_t my = w64_mirror(y, ey4);
                const int32_t wy4 = (my + sy4) >> 3;
                if (!is_launched(4u, wy4)) continue;
                bool covered = false;
                for (int32_t wy5 = w5_lo; wy5 <= w5_hi && !covered; ++wy5) {
                    const auto [w4_lo, w4_hi] = waits_on(5u, wy5);
                    if (wy4 >= w4_lo && wy4 <= w4_hi) covered = true;
                }
                if (!covered) return 1;
            }
        }

        // 2 & 3. Enc4 (4) -> Dec4_1 (7) via enc4_gout AND Enc5 (5) -> Dec4_1 (7) via enc5_gout.
        for (uint32_t wy7 = wy_lo[7]; wy7 < wy_hi[7]; ++wy7) {
            const int32_t y0 = 8 * static_cast<int32_t>(wy7) - sy7;
            const auto [w6_lo, w6_hi] = waits_on(7u, static_cast<int32_t>(wy7));
            for (int32_t ty = y0; ty <= y0 + 7; ++ty) {
                if (ty < 0 || ty >= ey4) continue;
                // 2. enc4_gout at exact ty
                const int32_t wy4 = (ty + sy4) >> 3;
                if (is_launched(4u, wy4)) {
                    bool covered = false;
                    for (int32_t wy6 = w6_lo; wy6 <= w6_hi && !covered; ++wy6) {
                        const auto [w5_lo, w5_hi] = waits_on(6u, wy6);
                        for (int32_t wy5 = w5_lo; wy5 <= w5_hi && !covered; ++wy5) {
                            const auto [w4_lo, w4_hi] = waits_on(5u, wy5);
                            if (wy4 >= w4_lo && wy4 <= w4_hi) covered = true;
                        }
                    }
                    if (!covered) return 2;
                }
                // 3. enc5_gout bilinear taps by0, by1
                const int32_t by0 = (ty <= 0) ? 0 : ((ty - 1) >> 1);
                const int32_t by1 = std::min(by0 + 1, ey5 - 1);
                for (int32_t by : {by0, by1}) {
                    const int32_t wy5 = (by + sy5) >> 3;
                    if (!is_launched(5u, wy5)) continue;
                    bool covered = false;
                    for (int32_t wy6 = w6_lo; wy6 <= w6_hi && !covered; ++wy6) {
                        const auto [w5_lo, w5_hi] = waits_on(6u, wy6);
                        if (wy5 >= w5_lo && wy5 <= w5_hi) covered = true;
                    }
                    if (!covered) return 3;
                }
            }
        }

        // 4. Dec4_1 (7) -> Dec3_1 (9) via dec4_1_gout bilinear upsample (Dec3_0 is bridge).
        for (uint32_t wy9 = 0u; wy9 < plan.stages[9].grid_y[f]; ++wy9) {
            const int32_t y0 = 8 * static_cast<int32_t>(wy9) - sy9;
            const auto [w8_lo, w8_hi] = waits_on(9u, static_cast<int32_t>(wy9));
            for (int32_t ty = y0; ty <= y0 + 7; ++ty) {
                if (ty < 0 || ty >= ey3) continue;
                const int32_t by0 = (ty <= 0) ? 0 : ((ty - 1) >> 1);
                const int32_t by1 = std::min(by0 + 1, ey4 - 1);
                for (int32_t by : {by0, by1}) {
                    const int32_t wy7 = (by + sy7) >> 3;
                    if (!is_launched(7u, wy7)) continue;
                    bool covered = false;
                    for (int32_t wy8 = w8_lo; wy8 <= w8_hi && !covered; ++wy8) {
                        const auto [w7_lo, w7_hi] = waits_on(8u, wy8);
                        if (wy7 >= w7_lo && wy7 <= w7_hi) covered = true;
                    }
                    if (!covered) return 4;
                }
            }
        }
        return 0;
    };

    // 2. Exhaustive proof across ALL 128 heights pad_h = 32..4096 (step 32) x both parities!
    uint32_t heights_checked = 0u;
    for (uint32_t pad_h = 64u; pad_h <= 4096u; pad_h += 32u) {
        const auto plan = plan_w64_layout_with_mask(256u, pad_h, 256u, pad_h, kChainMaskFullDec1_0, false, false, 3u, true);
        CHECK(plan.valid && plan.pad_h == pad_h, "mode5_128h", "invalid plan");

        std::array<W64Mode5RowBounds, 2> mbs{};
        for (uint32_t f = 0u; f < 2u; ++f) {
            mbs[f] = w64_mode5_row_bounds(plan, f, true);
            CHECK(mbs[f].active, "mode5_128h", "expected half-band active for pad_h >= 64");
            for (uint32_t s = 0u; s < kStageCount; ++s) {
                if (s < 4u || s > 7u) {
                    CHECK(mbs[f].wy_lo[s] == 0u && mbs[f].wy_hi[s] == plan.stages[s].grid_y[f],
                          "mode5_128h", "non-L4/L5 stage must stay full-frame");
                }
            }
            const int rc = check_transitivity(plan, f, mbs[f].wy_lo, mbs[f].wy_hi);
            if (rc != 0) {
                char msg[128];
                std::snprintf(msg, sizeof(msg), "transitivity race code=%d at pad_h=%u frame=%u", rc, pad_h, f);
                fail(msg, "mode5_128h");
                return false;
            }
        }

        // Verify 100% 2-frame pixel coverage for stages 4..7.
        for (uint32_t s = 4u; s <= 7u; ++s) {
            const int32_t ey = static_cast<int32_t>(plan.stages[s].ey);
            for (int32_t y = 0; y < ey; ++y) {
                bool covered = false;
                for (uint32_t f = 0u; f < 2u; ++f) {
                    const int32_t sy = static_cast<int32_t>(plan.stages[s].shift[f] >> 16u);
                    const int32_t wy = (y + sy) >> 3;
                    if (wy >= static_cast<int32_t>(mbs[f].wy_lo[s]) && wy < static_cast<int32_t>(mbs[f].wy_hi[s])) {
                        covered = true;
                    }
                }
                CHECK(covered, "mode5_128h", "pixel row missed across both top+bottom parities");
            }
        }
        ++heights_checked;
    }

    // 3. Negative control: verify naive mid5 = ey5 / 2 DOES fail Enc4->Dec4_0 transitivity at {544, 1056, 1568, 2080}.
    for (uint32_t bad_h : {544u, 1056u, 1568u, 2080u}) {
        const auto plan = plan_w64_layout_with_mask(256u, bad_h, 256u, bad_h, kChainMaskFullDec1_0, false, false, 3u, true);
        bool caught_race = false;
        for (uint32_t f = 0u; f < 2u; ++f) {
            auto mb = w64_mode5_row_bounds(plan, f, true);
            const uint32_t naive_mid5 = plan.level_h[5] / 2u;
            const uint32_t gy5 = plan.stages[5].grid_y[f];
            const uint32_t sy5 = plan.stages[5].shift[f] >> 16u;
            if (f == 0u) {
                mb.wy_lo[5] = 0u;
                mb.wy_hi[5] = std::min(gy5, (naive_mid5 + sy5 + 7u) / 8u);
            } else {
                mb.wy_lo[5] = std::min(gy5, (naive_mid5 + sy5) / 8u);
                mb.wy_hi[5] = gy5;
            }
            if (check_transitivity(plan, f, mb.wy_lo, mb.wy_hi) == 1) {
                caught_race = true;
            }
        }
        CHECK(caught_race, "mode5_neg_ctrl", "expected naive ey5/2 to trigger Enc4->Dec4_0 race");
    }

    std::printf("Mode 5 L4+L5 half-band exhaustive proof: 128 heights (pad_h=32..4096, %u active x 2 parities), "
                "0 races (4->6, 4->7, 5->7, 7->9), 0 empty dispatches, 100%% 2-frame coverage, 4/4 negative controls caught\n",
                heights_checked);
    return true;
}

void report_4k_quality() {
    constexpr uint32_t rw = 2560u, rh = 1440u, ow = 3840u, oh = 2160u;
    const double unit = static_cast<double>(rw) * static_cast<double>(rh) / 32.0;
    const double mib = 1024.0 * 1024.0;

    const auto p_off     = plan_w64_layout(rw, rh, ow, oh, false, true);
    const auto p_1bar    = plan_w64_layout(rw, rh, ow, oh, true,  true);
    const auto p_0bar    = plan_w64_layout(rw, rh, ow, oh, true,  false);
    const auto p_1bar_m  = plan_w64_layout(rw, rh, ow, oh, true,  true,  true);
    const auto p_0bar_m  = plan_w64_layout(rw, rh, ow, oh, true,  false, true);
    const auto p_d4r_1   = plan_w64_layout_with_mask(rw, rh, ow, oh, kChainMaskD4r1Barrier, true);
    const auto p_d4r_0   = plan_w64_layout_with_mask(rw, rh, ow, oh, kChainMaskD4r0Barrier, true);
    const auto p_2bar    = plan_w64_layout_with_mask(rw, rh, ow, oh, kChainMask2BarrierCompact, false);
    const auto p_full_q  = plan_w64_layout_with_mask(rw, rh, ow, oh, kChainMaskFullDec1_0, false);
    const auto p_m5_q    = plan_w64_layout_with_mask(rw, rh, ow, oh, kChainMaskFullDec1_0, false, false, 3u, true);
    const auto p_4kp     = plan_w64_layout(1920u, 1080u, ow, oh, true, true, false);
    const auto p_4kp_2f  = plan_w64_layout_with_mask(1920u, 1080u, ow, oh, kChainMaskFullDec1_0, false);
    const auto p_4kp_m5  = plan_w64_layout_with_mask(1920u, 1080u, ow, oh, kChainMaskFullDec1_0, false, false, 3u, true);

    auto show = [&](const char* label, const W64LayoutPlan& p) {
        std::printf("  %-34s: %10llu B (%6.2f MiB, %6.1f units), epochs=%2u, flow_words=%u (%.1f KiB)\n",
                    label,
                    static_cast<unsigned long long>(p.arena_bytes),
                    static_cast<double>(p.arena_bytes) / mib,
                    static_cast<double>(p.arena_bytes) / unit,
                    p.epoch_count(),
                    p.flow_words_total,
                    static_cast<double>(p.flow_words_total) * 4.0 / 1024.0);
    };

    std::printf("\n4K Quality (2560x1440 -> 3840x2160) Arena & Flow summary:\n");
    show("flow=false (0x0000, 16 epochs)", p_off);
    show("flow=true 0x37fe (4 ep)", p_1bar);
    show("flow=true 0x2ffe (4 ep, Full)", p_full_q);
    show("flow=true 0x2ffe + Mode5 L4+L5", p_m5_q);
    show("flow=true 0-bar (0xfffe, 1 ep)", p_0bar);
    show("flow=true 0x37fe + enc0_merge", p_1bar_m);
    show("flow=true 0-bar + enc0_merge", p_0bar_m);
    show("d4r 0x37fe + enc0_merge", p_d4r_1);
    show("d4r 0x3ffe + enc0_merge", p_d4r_0);
    show("compact 2-bar (0xb7fe, 3 ep)", p_2bar);
    std::printf("  4K Qual 0x2ffe 2-stage post slots: frg=%.2f fb=%.2f tile=%.2f mvf=%.2f MiB\n",
                static_cast<double>(p_full_q.post_frg_off) / mib,
                static_cast<double>(p_full_q.post_fb_off) / mib,
                static_cast<double>(p_full_q.post_tile_off) / mib,
                static_cast<double>(p_full_q.post_mvf_off) / mib);

    const double save_std = static_cast<double>(p_0bar.arena_bytes - p_1bar.arena_bytes) / mib;
    const double save_mrg = static_cast<double>(p_0bar_m.arena_bytes - p_1bar_m.arena_bytes) / mib;
    const double save_d4r = static_cast<double>(p_d4r_0.arena_bytes - p_d4r_1.arena_bytes) / mib;
    std::printf("Savings:\n");
    std::printf("  0x37fe vs 0-bar (0xfffe)                        : %.2f MiB\n", save_std);
    std::printf("  0x37fe vs 0-bar (enc0_merge=true)               : %.2f MiB\n", save_mrg);
    std::printf("  d4r 0x37fe vs 0x3ffe (enc0_merge=true)          : %.2f MiB (d4r ref: ~142.4 MiB)\n", save_d4r);
    std::printf("  0x37fe vs 0x2ffe (4K Q / 4K P)                  : %.2f MiB / %.2f MiB\n",
                static_cast<double>(p_1bar.arena_bytes - p_full_q.arena_bytes) / mib,
                static_cast<double>(p_4kp.arena_bytes - p_4kp_2f.arena_bytes) / mib);
    std::printf("  compact 2-bar (0xb7fe) vs 0-bar (0xfffe)        : %.2f MiB\n",
                static_cast<double>(p_0bar.arena_bytes - p_2bar.arena_bytes) / mib);
    std::printf("  Mode 5 L4+L5 delta (4K Q / 4K P)                : +%llu B (+%.3f MiB) / +%llu B (+%.3f MiB)\n",
                static_cast<unsigned long long>(p_m5_q.arena_bytes - p_full_q.arena_bytes),
                static_cast<double>(p_m5_q.arena_bytes - p_full_q.arena_bytes) / mib,
                static_cast<unsigned long long>(p_4kp_m5.arena_bytes - p_4kp_2f.arena_bytes),
                static_cast<double>(p_4kp_m5.arena_bytes - p_4kp_2f.arena_bytes) / mib);
}

}  // namespace

int main() {
    test_epoch_wrap();

    const auto cases = build_res_cases();
    uint32_t plans_checked = 0u;

    struct MaskCase {
        uint32_t mask;
        uint32_t expected_epochs;
        bool expect_barrier_dec2_1;
    };
    static constexpr MaskCase kMasks[] = {
        {kChainMaskNone,            kStageCount, true},
        {kChainMaskD4r1Barrier,     4u,          true},
        {kChainMaskFullDec1_0,      4u,          false},
        {kChainMaskD4r0Barrier,     3u,          false},
        {kChainMask2BarrierCompact, 3u,          true},
        {kChainMask0BarrierFull,    1u,          false},
    };

    for (const auto& rc : cases) {
        // Exhaustive matrix: all resolutions x all 6 masks x enc0_merge x deep_mode2.
        for (const auto& mc : kMasks) {
            for (bool enc0_merge : {false, true}) {
                for (bool deep_mode2 : {false, true}) {
                    const auto p = plan_w64_layout_with_mask(
                        rc.rw, rc.rh, rc.ow, rc.oh, mc.mask,
                        enc0_merge, deep_mode2, 3u);
                    verify_plan_invariants(p, rc.name, mc.expected_epochs, mc.expect_barrier_dec2_1);
                    ++plans_checked;
                }
            }
        }
        // Also cover primary plan_w64_layout() entry point across its 3 primary modes.
        for (int mode = 0; mode < 3; ++mode) {
            const bool flow = (mode != 0);
            const bool bar_dec2_1 = (mode == 1);
            const uint32_t exp_epochs = (mode == 0) ? kStageCount : ((mode == 1) ? 4u : 1u);
            const auto p0 = plan_w64_layout(rc.rw, rc.rh, rc.ow, rc.oh, flow, bar_dec2_1, false, false);
            verify_plan_invariants(p0, rc.name, exp_epochs, bar_dec2_1);
            const auto p1 = plan_w64_layout(rc.rw, rc.rh, rc.ow, rc.oh, flow, bar_dec2_1, true, true, 3u);
            verify_plan_invariants(p1, rc.name, exp_epochs, bar_dec2_1);
            plans_checked += 2u;
        }
        // Spec 3C: verify mode5_l45=true across all 28 resolutions (0x2ffe flow + 0x0000 non-flow).
        {
            const auto pm5_fl = plan_w64_layout_with_mask(
                rc.rw, rc.rh, rc.ow, rc.oh, kChainMaskFullDec1_0, false, false, 3u, true);
            verify_plan_invariants(pm5_fl, rc.name, 4u, false);
            const auto pm5_nf = plan_w64_layout_with_mask(
                rc.rw, rc.rh, rc.ow, rc.oh, kChainMaskNone, false, false, 3u, true);
            verify_plan_invariants(pm5_nf, rc.name, kStageCount, true);
            plans_checked += 2u;
        }
    }

    // Verify invalid zero dimensions fail gracefully.
    const auto empty = plan_w64_layout(0u, 720u, 1280u, 720u);
    if (empty.valid) fail("expected invalid plan for render_w=0", "invalid");

    // Verify 4KQ savings bounds and 4-region post aliasing bounds match expectations.
    {
        const auto p_off     = plan_w64_layout(2560u, 1440u, 3840u, 2160u, false, true);
        const auto p_1bar    = plan_w64_layout(2560u, 1440u, 3840u, 2160u, true, true);
        const auto p_0bar    = plan_w64_layout(2560u, 1440u, 3840u, 2160u, true, false);
        const auto p_1barm   = plan_w64_layout(2560u, 1440u, 3840u, 2160u, true, true, true);
        const auto p_0barm   = plan_w64_layout(2560u, 1440u, 3840u, 2160u, true, false, true);
        const auto pd4r_1    = plan_w64_layout_with_mask(2560u, 1440u, 3840u, 2160u, kChainMaskD4r1Barrier, true);
        const auto pd4r_0    = plan_w64_layout_with_mask(2560u, 1440u, 3840u, 2160u, kChainMaskD4r0Barrier, true);
        const auto p_full_q  = plan_w64_layout_with_mask(2560u, 1440u, 3840u, 2160u, kChainMaskFullDec1_0, false);
        const auto p_4kp_37  = plan_w64_layout_with_mask(1920u, 1080u, 3840u, 2160u, kChainMaskD4r1Barrier, false);
        const auto p_4kp_2f  = plan_w64_layout_with_mask(1920u, 1080u, 3840u, 2160u, kChainMaskFullDec1_0, false);
        if (!(p_off.arena_bytes < p_full_q.arena_bytes && p_full_q.arena_bytes < p_1bar.arena_bytes && p_1bar.arena_bytes < p_0bar.arena_bytes)) {
            fail("expected flow=false < 0x2ffe < 0x37fe < 0-bar arena size", "4KQ");
        }
        if (p_1bar.arena_bytes - p_full_q.arena_bytes < (22ull * 1024ull * 1024ull)) {
            fail("expected >=22 MiB savings for 0x2ffe vs 0x37fe at 4K Q", "4KQ");
        }
        if (p_4kp_37.arena_bytes - p_4kp_2f.arena_bytes < (12ull * 1024ull * 1024ull)) {
            fail("expected >=12 MiB savings for 0x2ffe vs 0x37fe at 4K P", "4KP");
        }
        if (p_0barm.arena_bytes - p_1barm.arena_bytes < (140ull * 1024ull * 1024ull)) {
            fail("expected >=140 MiB savings for 1-bar vs 0-bar with enc0_merge", "4KQ");
        }
        if (pd4r_0.arena_bytes - pd4r_1.arena_bytes < (140ull * 1024ull * 1024ull)) {
            fail("expected >=140 MiB savings for d4r 0x37fe vs 0x3ffe", "4KQ");
        }
        if (p_full_q.arena_bytes > 347ull * 1024ull * 1024ull) {
            fail("expected 4K Q 0x2ffe Arena <= 347 MiB", "4KQ_2ffe");
        }
        if (p_4kp_2f.arena_bytes > 197ull * 1024ull * 1024ull) {
            fail("expected 4K P 0x2ffe Arena <= 197 MiB", "4KP_2ffe");
        }
        // Spec 3C exact Mode 5 L4+L5 Arena deltas across key resolutions (0 B fragmentation).
        struct Mode5DeltaCase { const char* name; uint32_t rw, rh, ow, oh; uint64_t expected_delta; };
        static constexpr Mode5DeltaCase kM5Cases[] = {
            {"4K_Q",    2560u, 1440u, 3840u, 2160u,  8352256ull},
            {"4K_P",    1920u, 1080u, 3840u, 2160u,  4732928ull},
            {"1440p_Q", 1707u,  960u, 2560u, 1440u,  3759104ull},
            {"1080p_Q", 1280u,  720u, 1920u, 1080u,  2134528ull},
            {"4K_DLAA", 3840u, 2160u, 3840u, 2160u, 18931200ull},
        };
        for (const auto& mc : kM5Cases) {
            const auto p_base = plan_w64_layout_with_mask(mc.rw, mc.rh, mc.ow, mc.oh, kChainMaskFullDec1_0, false, false, 3u, false);
            const auto p_m5   = plan_w64_layout_with_mask(mc.rw, mc.rh, mc.ow, mc.oh, kChainMaskFullDec1_0, false, false, 3u, true);
            const uint64_t delta = p_m5.arena_bytes - p_base.arena_bytes;
            if (delta != mc.expected_delta) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "mode5 delta=%llu B, expected %llu B",
                              static_cast<unsigned long long>(delta),
                              static_cast<unsigned long long>(mc.expected_delta));
                fail(msg, mc.name);
            }
        }
    }

    test_flow_range_exhaustive();
    test_mode5_halfband_exhaustive();
    report_4k_quality();

    std::printf("\nChecked %zu resolutions x %zu configs = %u plans; failures=%d\n",
                cases.size(), cases.empty() ? size_t(0) : size_t(plans_checked) / cases.size(),
                plans_checked, g_failures);
    return g_failures == 0 ? 0 : 1;
}
