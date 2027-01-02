// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Header-only Arena and 2D Flow layout planner for OtterRR RDNA 4 Wave64 execution.
// Epoch liveness packing and Flow flag scheduling follow d4r runtime_rr2.inc / runtime_rr2_d3d12.inc
// chainRegions (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "w64_abi.hpp"

namespace onr {
namespace w64 {

inline constexpr uint64_t kArenaAlignBytes = 256ull;
inline constexpr uint32_t kFlowAlignWords = 64u;       // 256 B cache-line separation between flag arrays
inline constexpr uint32_t kFlowFirstValidWord = 64u;   // Reserve word 0 (0 means "no producer/consumer")

// Chain masks (bit s set => no barrier before stage s; stage s waits on stage s-1 via flow64).
// Bit 0 (Enc0) is never set.
inline constexpr uint32_t kChainMaskNone            = 0x0000u;  // Per-stage barrier (flow=false)
inline constexpr uint32_t kChainMask1BarrierDec2_1  = 0xf7feu;  // Single barrier before Dec2_1 (epochs [0..10], [11..15])
inline constexpr uint32_t kChainMask0BarrierFull    = 0xfffeu;  // Zero barriers across all 16 stages ([0..15])
inline constexpr uint32_t kChainMaskD4r1Barrier     = 0x37feu;  // d4r R2ChainMask (barriers before Dec2_1, Dec0_0, Dec0_1)
inline constexpr uint32_t kChainMaskFullDec1_0      = 0x2ffeu;  // Full W64 chain (barriers before Dec1_0, Dec0_0, Dec0_1)
inline constexpr uint32_t kChainMaskD4r0Barrier     = 0x3ffeu;  // d4r Enc1..Dec1_1 chained (barriers before Dec0_0, Dec0_1)
inline constexpr uint32_t kChainMask2BarrierCompact = 0xb7feu;  // Barriers before Dec2_1 and Dec0_0 (compact 1-extra-barrier)

enum W64ArenaSlot : uint32_t {
    kSlotIn        = 0u,
    kSlotSkip      = 1u,
    kSlotOut       = 2u,
    kSlotMrg       = 3u,
    kSlotGuideIn   = 4u,
    kSlotGuideEnc  = 5u,
    kSlotGuideOut  = 6u,
    kSlotGuideHalf = 7u,
    kSlotCount     = 8u,
};

inline constexpr uint32_t slot_bit(W64ArenaSlot s) {
    return 1u << static_cast<uint32_t>(s);
}

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + (a - 1ull)) & ~(a - 1ull);
}

constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

// Monotonic non-zero frame epoch: maps frame_index 0, 1, ... -> 1, 2, ..., 0xffffffff, 1, ...
constexpr uint32_t w64_frame_epoch(uint64_t frame_index) {
    return static_cast<uint32_t>(frame_index % 0xffffffffull) + 1u;
}

// Advances an existing epoch, skipping 0 on wrap.
constexpr uint32_t w64_next_epoch(uint32_t epoch) {
    const uint32_t next = epoch + 1u;
    return next == 0u ? 1u : next;
}

// Mirror coordinate matching rr2_win.glsl rr2_win_mirror() and flow64.glsl flowRange().
constexpr int32_t w64_mirror(int32_t c, int32_t size) {
    if (size <= 1) return 0;
    const int32_t v = (c < 0) ? -c : c;
    const int32_t m = (v < 2 * size - 2 - v) ? v : (2 * size - 2 - v);
    const uint32_t clamped = (static_cast<uint32_t>(m) < static_cast<uint32_t>(size - 1))
        ? static_cast<uint32_t>(m)
        : static_cast<uint32_t>(size - 1);
    return static_cast<int32_t>(clamped);
}

// Exact C++ mirror of flowRange(c0, shift, size) in gpu/shaders/w64/flow64.glsl.
constexpr std::pair<int32_t, int32_t> w64_flow_range(int32_t c0, int32_t shift, int32_t size, uint32_t mode) {
    int32_t a = c0;
    int32_t b = c0 + 7;
    if (mode == 2u) {
        a = c0 >> 1;
        b = (c0 + 7) >> 1;
        size >>= 1;
    }
    int32_t lo = (a > 0) ? a : 0;
    int32_t hi = (b < size - 1) ? b : (size - 1);
    if (a < 0) {
        const int32_t m = (-a < size - 1) ? -a : (size - 1);
        if (m > hi) hi = m;
    }
    if (b > size - 1) {
        const int32_t m = 2 * size - 2 - b;
        const int32_t mc = (m > 0) ? m : 0;
        if (mc < lo) lo = mc;
    }
    if (mode == 1u) {
        lo = 2 * lo;
        hi = 2 * hi + 1;
    }
    return {(lo + shift) >> 3, (hi + shift) >> 3};
}

// Mirrors W64StageParam::flow[8] / flow64.glsl FLOW_WORD(0..7).
struct W64StageFlowWords {
    uint32_t in    = 0u;  // [0] FLOW_IN    first flag index of producer layer (0 = none)
    uint32_t out   = 0u;  // [1] FLOW_OUT   first flag index of this layer (0 = none)
    uint32_t gx    = 0u;  // [2] FLOW_GX    producer window grid columns
    uint32_t gy    = 0u;  // [3] FLOW_GY    producer window grid rows
    uint32_t shift = 0u;  // [4] FLOW_SHIFT producer window shift (x | (y << 16))
    uint32_t mode  = 0u;  // [5] FLOW_MODE  0=same, 1=producer 2x finer, 2=producer 2x coarser
    uint32_t cols  = 0u;  // [6] FLOW_COLS  this layer's window grid columns
    uint32_t epoch = 0u;  // [7] FLOW_EPOCH frame epoch (never 0)

    constexpr std::array<uint32_t, kFlowWords> to_array() const {
        return {in, out, gx, gy, shift, mode, cols, epoch};
    }
};

struct W64TensorRegion {
    int32_t  id          = -1;
    int32_t  producer    = -1;  // W64Stage index, or -1 for persistent deep_mode2 slots
    uint32_t prod_slot   = 0u;  // W64ArenaSlot
    uint32_t level       = 0u;  // pyramid level 0..5
    uint32_t channels    = 0u;  // FP8 channels (0 for rgba16f guide images)
    bool     is_guide    = false;
    uint64_t raw_bytes   = 0u;
    uint64_t alloc_bytes = 0u;  // 256 B aligned
    uint64_t offset      = 0u;  // 256 B aligned Arena byte offset
    uint32_t first_stage = 0u;  // inclusive epoch start
    uint32_t last_stage  = 0u;  // inclusive epoch end
};

struct W64StageLayout {
    uint32_t ex = 0u;
    uint32_t ey = 0u;
    std::array<uint64_t, kSlotCount> off{};          // Arena byte offsets per W64ArenaSlot
    std::array<uint64_t, kSlotCount> raw_bytes{};    // Exact unaligned byte size of each used slot
    std::array<uint64_t, kSlotCount> alloc_bytes{};  // 256 B aligned size of each used slot
    std::array<int32_t, kSlotCount>  tensor_id{};    // Index into W64LayoutPlan::tensors (-1 if unused)
    uint32_t used_mask = 0u;                         // Bitmask of used W64ArenaSlot entries

    uint32_t epoch_begin   = 0u;
    uint32_t epoch_end     = 0u;
    bool     chained_in    = false;                  // Waits on stage-1 via flow64 (no barrier before)
    bool     chained_out   = false;                  // Signals stage+1 via flow64 (no barrier after)
    uint32_t flags_at      = 0u;                     // First uint32 index in Flow buffer (0 if !chained_out)
    uint32_t max_windows   = 0u;                     // Max gx*gy over frame parities 0 and 1
    std::array<uint32_t, 2> shift{};                 // stage_shift(stage, 0/1)
    std::array<uint32_t, 2> grid_x{};                // Window grid width for parity 0/1
    std::array<uint32_t, 2> grid_y{};                // Window grid height for parity 0/1

    uint64_t in_off() const         { return off[kSlotIn]; }
    uint64_t skip_off() const       { return off[kSlotSkip]; }
    uint64_t out_off() const        { return off[kSlotOut]; }
    uint64_t mrg_off() const        { return off[kSlotMrg]; }
    uint64_t guide_in_off() const   { return off[kSlotGuideIn]; }
    uint64_t guide_enc_off() const  { return off[kSlotGuideEnc]; }
    uint64_t guide_out_off() const  { return off[kSlotGuideOut]; }
    uint64_t guide_half_off() const { return off[kSlotGuideHalf]; }
    bool uses(W64ArenaSlot s) const { return (used_mask & slot_bit(s)) != 0u; }
};

struct W64LayoutPlan {
    bool valid = false;
    bool overflow_u32 = false;  // true if arena_bytes > 0xffffffff

    uint32_t render_w = 0u;
    uint32_t render_h = 0u;
    uint32_t output_w = 0u;
    uint32_t output_h = 0u;
    uint32_t pad_w    = 0u;
    uint32_t pad_h    = 0u;

    bool     flow_mode             = false;
    bool     barrier_before_dec2_1 = true;
    bool     enc0_merge            = false;
    bool     deep_mode2            = false;
    bool     mode5_l45             = false;
    uint32_t deep_level            = 3u;
    uint32_t chain_mask            = 0u;

    std::array<uint32_t, 6> level_w{};
    std::array<uint32_t, 6> level_h{};
    std::array<W64StageLayout, kStageCount> stages{};
    std::vector<W64TensorRegion> tensors;

    uint64_t arena_bytes = 0u;       // Total 256 B aligned Arena bytes
    uint32_t flow_flag_words = 0u;   // uint32 words reserved for flow64 flags (incl. sentinel 0..63)
    uint32_t flow_words_total = 0u;  // Total uint32 words to allocate in pc.flow_addr buffer

    // Optional persistent ping-pong slots reserved when deep_mode2 == true (256 B aligned).
    std::array<uint64_t, 2> deep_t_off{};
    std::array<uint64_t, 2> deep_d_off{};
    uint64_t deep_t_bytes = 0u;
    uint64_t deep_d_bytes = 0u;

    // Post-stage alias slots (frg, fb, tile, mvf) reserved inside W64 Arena for 2-stage post
    // whenever output_w > 0 && output_h > 0 (all 256 B aligned, sized with A(n) = align_up_u64(n + 64, 256)).
    uint64_t post_frg_off    = 0u;
    uint64_t post_fb_off     = 0u;
    uint64_t post_tile_off   = 0u;
    uint64_t post_mvf_off    = 0u;
    uint64_t post_frg_bytes  = 0u;
    uint64_t post_fb_bytes   = 0u;
    uint64_t post_tile_bytes = 0u;
    uint64_t post_mvf_bytes  = 0u;

    uint32_t barrier_count() const {
        uint32_t b = 0u;
        for (uint32_t s = 1u; s < kStageCount; ++s) {
            if (!stages[s].chained_in) ++b;
        }
        return b;
    }

    uint32_t epoch_count() const {
        return barrier_count() + 1u;
    }

    std::pair<uint32_t, uint32_t> stage_grid(W64Stage stage, uint32_t frame) const {
        const uint32_t s = static_cast<uint32_t>(stage);
        const uint32_t p = frame & 1u;
        return {stages[s].grid_x[p], stages[s].grid_y[p]};
    }

    // Exact FLOW_WORD(0..7) table for all 16 stages at frame parity `frame`.
    std::array<W64StageFlowWords, kStageCount> flow_words_for_frame(uint64_t frame_index, uint32_t epoch_override = 0u) const {
        const uint32_t f = static_cast<uint32_t>(frame_index & 1ull);
        const uint32_t epoch = (epoch_override != 0u) ? epoch_override : w64_frame_epoch(frame_index);
        std::array<W64StageFlowWords, kStageCount> out{};
        for (uint32_t s = 0u; s < kStageCount; ++s) {
            const auto& st = stages[s];
            auto& fw = out[s];
            fw.epoch = epoch;
            fw.cols = st.grid_x[f];
            if (!flow_mode) {
                continue;
            }
            fw.out = st.chained_out ? st.flags_at : 0u;
            if (st.chained_in && s > 0u) {
                const auto& prev = stages[s - 1u];
                const uint32_t from_l = kStageSpecs[s - 1u].LEVEL;
                const uint32_t to_l   = kStageSpecs[s].LEVEL;
                fw.in    = prev.flags_at;
                fw.gx    = prev.grid_x[f];
                fw.gy    = prev.grid_y[f];
                fw.shift = prev.shift[f];
                fw.mode  = (from_l < to_l) ? 1u : ((from_l > to_l) ? 2u : 0u);
            }
        }
        return out;
    }

    W64StageFlowWords flow_words(W64Stage stage, uint64_t frame_index, uint32_t epoch_override = 0u) const {
        return flow_words_for_frame(frame_index, epoch_override)[static_cast<uint32_t>(stage)];
    }
};

// Optional extra scalars/BDAs forwarded into W64StageParam by w64_fill_stage_params().
struct W64FillOptions {
    uint32_t epoch_override = 0u;   // 0 => derive w64_frame_epoch(frame_index)
    float    k_scale = 8.0f;        // dec0_1 W.head_k_scale
    float    k_tanh  = 1.0f;        // dec0_1 W.head_k_tanh (exp(t))
    uint32_t s_dfn   = 0u;          // dec0_1 fp16 bits in [15:0]
    uint32_t dfn_stride = 0u;       // 0 => use ex (pad_w)
    bool     skip_pad = false;      // Populate live_w / live_h for dec0_0 / dec0_1 padding skip
    bool     mode5_half_active = false;  // Spec 3C: activate L4+L5 half-band wy_lo/prod_wy (false => full-frame warm-up)
    std::array<uint32_t, kStageCount> s0_s1{};
    std::array<uint32_t, kStageCount> s2_s3{};
};

namespace detail {

inline uint64_t w64_fp8_bytes(uint32_t w, uint32_t h, uint32_t channels) {
    return arena_tensor_bytes(w, h, channels);
}

inline uint64_t w64_guide_bytes(uint32_t w, uint32_t h) {
    return static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 8ull;
}

inline bool intervals_overlap(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    return a0 <= b1 && b0 <= a1;
}

inline bool byte_ranges_overlap(uint64_t a_off, uint64_t a_sz, uint64_t b_off, uint64_t b_sz) {
    return a_off < b_off + b_sz && b_off < a_off + a_sz;
}

inline W64LayoutPlan build_layout_plan(uint32_t render_w, uint32_t render_h,
                                       uint32_t output_w, uint32_t output_h,
                                       bool flow_mode, bool barrier_before_dec2_1,
                                       bool enc0_merge,
                                       bool deep_mode2, uint32_t deep_level,
                                       uint32_t chain_mask,
                                       bool mode5_l45 = false) {
    W64LayoutPlan plan{};
    plan.render_w = render_w;
    plan.render_h = render_h;
    plan.output_w = output_w;
    plan.output_h = output_h;
    plan.flow_mode = flow_mode;
    plan.barrier_before_dec2_1 = barrier_before_dec2_1;
    plan.enc0_merge = enc0_merge;
    plan.deep_mode2 = deep_mode2;
    plan.mode5_l45 = mode5_l45;
    plan.deep_level = (deep_level >= 1u && deep_level <= 5u) ? deep_level : 3u;
    plan.chain_mask = flow_mode ? (chain_mask & 0xfffeu) : 0u;

    if (render_w == 0u || render_h == 0u || output_w == 0u || output_h == 0u) {
        return plan;
    }

    plan.pad_w = align_up_u32(render_w, 32u);
    plan.pad_h = align_up_u32(render_h, 32u);
    for (uint32_t l = 0u; l < 6u; ++l) {
        plan.level_w[l] = plan.pad_w >> l;
        plan.level_h[l] = plan.pad_h >> l;
    }

    // Per-stage geometry, shifts, window grids, and chain edges.
    for (uint32_t s = 0u; s < kStageCount; ++s) {
        auto& st = plan.stages[s];
        st.tensor_id.fill(-1);
        const uint32_t l = kStageSpecs[s].LEVEL;
        st.ex = plan.level_w[l];
        st.ey = plan.level_h[l];
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t sh = stage_shift(static_cast<W64Stage>(s), p);
            const uint32_t sx = sh & 0xffffu;
            const uint32_t sy = sh >> 16u;
            st.shift[p] = sh;
            st.grid_x[p] = (st.ex + sx + 7u) / 8u;
            st.grid_y[p] = (st.ey + sy + 7u) / 8u;
            st.max_windows = std::max(st.max_windows, st.grid_x[p] * st.grid_y[p]);
        }
        st.chained_in = (s > 0u) && (((plan.chain_mask >> s) & 1u) != 0u);
    }
    for (uint32_t s = 0u; s + 1u < kStageCount; ++s) {
        plan.stages[s].chained_out = plan.stages[s + 1u].chained_in;
    }

    // Barrier-separated epochs [epoch_begin, epoch_end] matching d4r chainRegions.
    for (uint32_t s = 0u; s < kStageCount; ++s) {
        plan.stages[s].epoch_begin = plan.stages[s].chained_in ? plan.stages[s - 1u].epoch_begin : s;
    }
    for (uint32_t s = kStageCount; s-- > 0u;) {
        plan.stages[s].epoch_end = (s + 1u < kStageCount && plan.stages[s + 1u].chained_in)
            ? plan.stages[s + 1u].epoch_end
            : s;
    }

    // Construct exact producer/consumer tensor graph across all 16 stages.
    plan.tensors.reserve(48);
    auto add_tensor = [&](W64Stage prod, W64ArenaSlot slot, uint32_t level,
                          uint32_t channels, bool is_guide) -> int32_t {
        const uint32_t ps = static_cast<uint32_t>(prod);
        const uint64_t raw = is_guide
            ? w64_guide_bytes(plan.level_w[level], plan.level_h[level])
            : w64_fp8_bytes(plan.level_w[level], plan.level_h[level], channels);
        W64TensorRegion r{};
        r.id = static_cast<int32_t>(plan.tensors.size());
        r.producer = static_cast<int32_t>(ps);
        r.prod_slot = static_cast<uint32_t>(slot);
        r.level = level;
        r.channels = channels;
        r.is_guide = is_guide;
        r.raw_bytes = raw;
        r.alloc_bytes = align_up_u64(raw, kArenaAlignBytes);
        r.first_stage = plan.stages[ps].epoch_begin;
        r.last_stage = plan.stages[ps].epoch_end;
        plan.tensors.push_back(r);

        auto& st = plan.stages[ps];
        st.tensor_id[slot] = r.id;
        st.raw_bytes[slot] = raw;
        st.alloc_bytes[slot] = r.alloc_bytes;
        st.used_mask |= slot_bit(slot);
        return r.id;
    };

    auto bind_read = [&](W64Stage cons, W64ArenaSlot slot, int32_t tid) {
        const uint32_t cs = static_cast<uint32_t>(cons);
        auto& r = plan.tensors[static_cast<size_t>(tid)];
        r.last_stage = std::max(r.last_stage, plan.stages[cs].epoch_end);

        auto& st = plan.stages[cs];
        st.tensor_id[slot] = tid;
        st.raw_bytes[slot] = r.raw_bytes;
        st.alloc_bytes[slot] = r.alloc_bytes;
        st.used_mask |= slot_bit(slot);
    };

    // Enc0
    const int32_t enc0_out   = add_tensor(W64Stage::Enc0, kSlotOut,       0u, 32u, false);
    const int32_t enc0_gout  = add_tensor(W64Stage::Enc0, kSlotGuideOut,  0u,  0u, true);
    const int32_t enc0_ghalf = add_tensor(W64Stage::Enc0, kSlotGuideHalf, 1u,  0u, true);
    const int32_t enc0_mrg   = enc0_merge
        ? add_tensor(W64Stage::Enc0, kSlotMrg, 1u, 64u, false)
        : -1;

    // Enc1
    bind_read(W64Stage::Enc1, kSlotIn, enc0_merge ? enc0_mrg : enc0_out);
    bind_read(W64Stage::Enc1, kSlotGuideIn, enc0_ghalf);
    const int32_t enc1_out   = add_tensor(W64Stage::Enc1, kSlotOut,       1u, 64u, false);
    const int32_t enc1_mrg   = add_tensor(W64Stage::Enc1, kSlotMrg,       2u, 96u, false);
    const int32_t enc1_gout  = add_tensor(W64Stage::Enc1, kSlotGuideOut,  1u,  0u, true);
    const int32_t enc1_ghalf = add_tensor(W64Stage::Enc1, kSlotGuideHalf, 2u,  0u, true);

    // Enc2
    bind_read(W64Stage::Enc2, kSlotIn, enc1_mrg);
    bind_read(W64Stage::Enc2, kSlotGuideIn, enc1_ghalf);
    const int32_t enc2_out   = add_tensor(W64Stage::Enc2, kSlotOut,       2u,  96u, false);
    const int32_t enc2_mrg   = add_tensor(W64Stage::Enc2, kSlotMrg,       3u, 128u, false);
    const int32_t enc2_gout  = add_tensor(W64Stage::Enc2, kSlotGuideOut,  2u,   0u, true);
    const int32_t enc2_ghalf = add_tensor(W64Stage::Enc2, kSlotGuideHalf, 3u,   0u, true);

    // Enc3
    bind_read(W64Stage::Enc3, kSlotIn, enc2_mrg);
    bind_read(W64Stage::Enc3, kSlotGuideIn, enc2_ghalf);
    const int32_t enc3_out   = add_tensor(W64Stage::Enc3, kSlotOut,       3u, 128u, false);
    const int32_t enc3_mrg   = add_tensor(W64Stage::Enc3, kSlotMrg,       4u, 160u, false);
    const int32_t enc3_gout  = add_tensor(W64Stage::Enc3, kSlotGuideOut,  3u,   0u, true);
    const int32_t enc3_ghalf = add_tensor(W64Stage::Enc3, kSlotGuideHalf, 4u,   0u, true);

    // Enc4
    bind_read(W64Stage::Enc4, kSlotIn, enc3_mrg);
    bind_read(W64Stage::Enc4, kSlotGuideIn, enc3_ghalf);
    const int32_t enc4_out   = add_tensor(W64Stage::Enc4, kSlotOut,       4u, 160u, false);
    const int32_t enc4_mrg   = add_tensor(W64Stage::Enc4, kSlotMrg,       5u, 160u, false);
    const int32_t enc4_gout  = add_tensor(W64Stage::Enc4, kSlotGuideOut,  4u,   0u, true);
    const int32_t enc4_ghalf = add_tensor(W64Stage::Enc4, kSlotGuideHalf, 5u,   0u, true);

    // Enc5
    bind_read(W64Stage::Enc5, kSlotIn, enc4_mrg);
    bind_read(W64Stage::Enc5, kSlotGuideIn, enc4_ghalf);
    const int32_t enc5_out  = add_tensor(W64Stage::Enc5, kSlotOut,      5u, 160u, false);
    const int32_t enc5_gout = add_tensor(W64Stage::Enc5, kSlotGuideOut, 5u,   0u, true);

    // Dec4_0 / Dec4_1
    bind_read(W64Stage::Dec4_0, kSlotIn, enc5_out);
    bind_read(W64Stage::Dec4_0, kSlotSkip, enc4_out);
    const int32_t dec4_0_out = add_tensor(W64Stage::Dec4_0, kSlotOut, 4u, 160u, false);

    bind_read(W64Stage::Dec4_1, kSlotIn, dec4_0_out);
    bind_read(W64Stage::Dec4_1, kSlotGuideIn, enc5_gout);
    bind_read(W64Stage::Dec4_1, kSlotGuideEnc, enc4_gout);
    const int32_t dec4_1_out  = add_tensor(W64Stage::Dec4_1, kSlotOut,      4u, 160u, false);
    const int32_t dec4_1_gout = add_tensor(W64Stage::Dec4_1, kSlotGuideOut, 4u,   0u, true);

    // Dec3_0 / Dec3_1
    bind_read(W64Stage::Dec3_0, kSlotIn, dec4_1_out);
    bind_read(W64Stage::Dec3_0, kSlotSkip, enc3_out);
    const int32_t dec3_0_out = add_tensor(W64Stage::Dec3_0, kSlotOut, 3u, 128u, false);

    bind_read(W64Stage::Dec3_1, kSlotIn, dec3_0_out);
    bind_read(W64Stage::Dec3_1, kSlotGuideIn, dec4_1_gout);
    bind_read(W64Stage::Dec3_1, kSlotGuideEnc, enc3_gout);
    const int32_t dec3_1_out  = add_tensor(W64Stage::Dec3_1, kSlotOut,      3u, 128u, false);
    const int32_t dec3_1_gout = add_tensor(W64Stage::Dec3_1, kSlotGuideOut, 3u,   0u, true);

    // Dec2_0 / Dec2_1
    bind_read(W64Stage::Dec2_0, kSlotIn, dec3_1_out);
    bind_read(W64Stage::Dec2_0, kSlotSkip, enc2_out);
    const int32_t dec2_0_out = add_tensor(W64Stage::Dec2_0, kSlotOut, 2u, 96u, false);

    bind_read(W64Stage::Dec2_1, kSlotIn, dec2_0_out);
    bind_read(W64Stage::Dec2_1, kSlotGuideIn, dec3_1_gout);
    bind_read(W64Stage::Dec2_1, kSlotGuideEnc, enc2_gout);
    const int32_t dec2_1_out  = add_tensor(W64Stage::Dec2_1, kSlotOut,      2u, 96u, false);
    const int32_t dec2_1_gout = add_tensor(W64Stage::Dec2_1, kSlotGuideOut, 2u,  0u, true);

    // Dec1_0 / Dec1_1
    bind_read(W64Stage::Dec1_0, kSlotIn, dec2_1_out);
    bind_read(W64Stage::Dec1_0, kSlotSkip, enc1_out);
    const int32_t dec1_0_out = add_tensor(W64Stage::Dec1_0, kSlotOut, 1u, 64u, false);

    bind_read(W64Stage::Dec1_1, kSlotIn, dec1_0_out);
    bind_read(W64Stage::Dec1_1, kSlotGuideIn, dec2_1_gout);
    bind_read(W64Stage::Dec1_1, kSlotGuideEnc, enc1_gout);
    const int32_t dec1_1_out  = add_tensor(W64Stage::Dec1_1, kSlotOut,      1u, 64u, false);
    const int32_t dec1_1_gout = add_tensor(W64Stage::Dec1_1, kSlotGuideOut, 1u,  0u, true);

    // Dec0_0 / Dec0_1
    bind_read(W64Stage::Dec0_0, kSlotIn, dec1_1_out);
    bind_read(W64Stage::Dec0_0, kSlotSkip, enc0_out);
    const int32_t dec0_0_out = add_tensor(W64Stage::Dec0_0, kSlotOut, 0u, 32u, false);

    bind_read(W64Stage::Dec0_1, kSlotIn, dec0_0_out);
    bind_read(W64Stage::Dec0_1, kSlotGuideIn, dec1_1_gout);
    bind_read(W64Stage::Dec0_1, kSlotGuideEnc, enc0_gout);

    // Spec 3C (Isolated Mode 5 Half-Band L4+L5): keep all 9 L4+L5 tensors produced by stages 4..7
    // live across the full frame [0u, kStageCount] inside arena_ so unrefreshed half-band pixels
    // persist across frames and remain byte-disjoint from all stages 0..15 AND all 4 Post slots.
    if (mode5_l45) {
        const std::array<int32_t, 9> kMode5Persistent = {{
            enc4_out, enc4_mrg, enc4_gout, enc4_ghalf,
            enc5_out, enc5_gout,
            dec4_0_out,
            dec4_1_out, dec4_1_gout,
        }};
        for (int32_t tid : kMode5Persistent) {
            auto& r = plan.tensors[static_cast<size_t>(tid)];
            r.first_stage = 0u;
            r.last_stage = kStageCount;
        }
    }

    // Reserve 4 separate post-stage alias regions (frg, fb, tile, mvf) whenever output dims are valid.
    // Exact sizing matches Engine::resize() / w64_compact_layout_for(): A(n) = align_up_u64(n + 64, 256).
    // Lifetimes (2-stage post after Dec0_1 barrier):
    //   tile, mvf live in [d01.epoch_begin, kStageCount] (Dec0_1 writes -> barrier -> post reads);
    //   frg, fb   live in [kStageCount,     kStageCount] (post writes -> downsample reads after Dec0_1).
    int32_t post_frg_tid  = -1;
    int32_t post_fb_tid   = -1;
    int32_t post_tile_tid = -1;
    int32_t post_mvf_tid  = -1;
    if (output_w > 0u && output_h > 0u) {
        const uint64_t rp = static_cast<uint64_t>(render_w) * static_cast<uint64_t>(render_h);
        const uint64_t iw = internal_dim_u64(static_cast<uint64_t>(output_w));
        const uint64_t ih = internal_dim_u64(static_cast<uint64_t>(output_h));
        const uint64_t ip = iw * ih;
        const uint64_t frg_alloc  = align_up_u64(ip * 4ull + 64ull, kArenaAlignBytes);
        const uint64_t fb_alloc   = align_up_u64(ip * 2ull + 64ull, kArenaAlignBytes);
        const uint64_t tile_alloc = align_up_u64(rp * 16ull + 64ull, kArenaAlignBytes);
        const uint64_t mvf_alloc  = align_up_u64(rp * 4ull + 64ull, kArenaAlignBytes);
        plan.post_frg_bytes  = frg_alloc;
        plan.post_fb_bytes   = fb_alloc;
        plan.post_tile_bytes = tile_alloc;
        plan.post_mvf_bytes  = mvf_alloc;
        const auto& d01 = plan.stages[static_cast<uint32_t>(W64Stage::Dec0_1)];
        auto add_post_region = [&](uint64_t alloc_bytes, uint32_t first_s, uint32_t last_s) -> int32_t {
            W64TensorRegion r{};
            r.id          = static_cast<int32_t>(plan.tensors.size());
            r.producer    = -1;
            r.prod_slot   = 0u;
            r.level       = 0u;
            r.channels    = 0u;
            r.is_guide    = false;
            r.raw_bytes   = alloc_bytes;
            r.alloc_bytes = alloc_bytes;
            r.first_stage = first_s;
            r.last_stage  = last_s;
            plan.tensors.push_back(r);
            return r.id;
        };
        post_frg_tid  = add_post_region(frg_alloc,  kStageCount,     kStageCount);
        post_fb_tid   = add_post_region(fb_alloc,   kStageCount,     kStageCount);
        post_tile_tid = add_post_region(tile_alloc, d01.epoch_begin, kStageCount);
        post_mvf_tid  = add_post_region(mvf_alloc,  d01.epoch_begin, kStageCount);
    }

    // Optional persistent ping-pong slots for deep_mode2 (live across the whole frame, post, and across frames).
    std::array<int32_t, 2> deep_t_ids{{-1, -1}};
    std::array<int32_t, 2> deep_d_ids{{-1, -1}};
    if (deep_mode2) {
        static constexpr std::array<uint32_t, 6> kLevelC = {{32u, 64u, 96u, 128u, 160u, 160u}};
        const uint32_t dl = plan.deep_level;
        const uint64_t t_raw = w64_fp8_bytes(plan.level_w[dl], plan.level_h[dl], kLevelC[dl]);
        const uint64_t d_raw = w64_guide_bytes(plan.level_w[dl], plan.level_h[dl]);
        plan.deep_t_bytes = align_up_u64(t_raw, kArenaAlignBytes);
        plan.deep_d_bytes = align_up_u64(d_raw, kArenaAlignBytes);
        for (uint32_t i = 0u; i < 2u; ++i) {
            W64TensorRegion rt{};
            rt.id = static_cast<int32_t>(plan.tensors.size());
            rt.level = dl;
            rt.channels = kLevelC[dl];
            rt.raw_bytes = t_raw;
            rt.alloc_bytes = plan.deep_t_bytes;
            rt.first_stage = 0u;
            rt.last_stage = kStageCount;
            deep_t_ids[i] = rt.id;
            plan.tensors.push_back(rt);

            W64TensorRegion rd{};
            rd.id = static_cast<int32_t>(plan.tensors.size());
            rd.level = dl;
            rd.is_guide = true;
            rd.raw_bytes = d_raw;
            rd.alloc_bytes = plan.deep_d_bytes;
            rd.first_stage = 0u;
            rd.last_stage = kStageCount;
            deep_d_ids[i] = rd.id;
            plan.tensors.push_back(rd);
        }
    }

    // First-fit decreasing interval packing on 256 B boundaries.
    std::vector<size_t> order(plan.tensors.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return plan.tensors[a].alloc_bytes > plan.tensors[b].alloc_bytes;
    });

    std::vector<size_t> placed;
    placed.reserve(order.size());
    std::vector<uint64_t> starts;
    starts.reserve(order.size() + 1u);
    uint64_t total_bytes = 0u;

    for (size_t idx : order) {
        auto& r = plan.tensors[idx];
        auto is_free = [&](uint64_t at) {
            for (size_t p_idx : placed) {
                const auto& o = plan.tensors[p_idx];
                if (intervals_overlap(o.first_stage, o.last_stage, r.first_stage, r.last_stage) &&
                    byte_ranges_overlap(at, r.alloc_bytes, o.offset, o.alloc_bytes)) {
                    return false;
                }
            }
            return true;
        };

        starts.clear();
        starts.push_back(0u);
        for (size_t p_idx : placed) {
            const auto& o = plan.tensors[p_idx];
            starts.push_back(o.offset + o.alloc_bytes);
        }
        std::sort(starts.begin(), starts.end());
        starts.erase(std::unique(starts.begin(), starts.end()), starts.end());

        uint64_t chosen = total_bytes;
        for (uint64_t st : starts) {
            if (is_free(st)) {
                chosen = st;
                break;
            }
        }
        r.offset = chosen;
        total_bytes = std::max(total_bytes, r.offset + r.alloc_bytes);
        placed.push_back(idx);
    }

    plan.arena_bytes = align_up_u64(total_bytes, kArenaAlignBytes);
    plan.overflow_u32 = (plan.arena_bytes > 0xffffffffull);

    for (uint32_t s = 0u; s < kStageCount; ++s) {
        auto& st = plan.stages[s];
        for (uint32_t slot = 0u; slot < kSlotCount; ++slot) {
            const int32_t tid = st.tensor_id[slot];
            st.off[slot] = (tid >= 0) ? plan.tensors[static_cast<size_t>(tid)].offset : 0u;
        }
    }
    if (deep_mode2) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            plan.deep_t_off[i] = plan.tensors[static_cast<size_t>(deep_t_ids[i])].offset;
            plan.deep_d_off[i] = plan.tensors[static_cast<size_t>(deep_d_ids[i])].offset;
        }
    }
    if (post_frg_tid >= 0)  plan.post_frg_off  = plan.tensors[static_cast<size_t>(post_frg_tid)].offset;
    if (post_fb_tid >= 0)   plan.post_fb_off   = plan.tensors[static_cast<size_t>(post_fb_tid)].offset;
    if (post_tile_tid >= 0) plan.post_tile_off = plan.tensors[static_cast<size_t>(post_tile_tid)].offset;
    if (post_mvf_tid >= 0)  plan.post_mvf_off  = plan.tensors[static_cast<size_t>(post_mvf_tid)].offset;

    // Flow flag slot allocation (never index 0; each stage aligned to kFlowAlignWords = 64 words / 256 B).
    uint32_t cur_word = 0u;
    if (flow_mode) {
        cur_word = kFlowFirstValidWord;
        for (uint32_t s = 0u; s < kStageCount; ++s) {
            auto& st = plan.stages[s];
            if (st.chained_out) {
                st.flags_at = cur_word;
                cur_word += align_up_u32(std::max(1u, st.max_windows), kFlowAlignWords);
            }
        }
    }
    plan.flow_flag_words = cur_word;
    plan.flow_words_total = plan.flow_flag_words;

    plan.valid = true;
    return plan;
}

}  // namespace detail

// Primary layout planner entry point:
//   flow_mode = false                          -> kChainMaskNone          (per-stage barriers)
//   flow_mode = true, barrier_before_dec2_1=1  -> kChainMaskD4r1Barrier   (0x37fe: barriers before Dec2_1, Dec0_0, Dec0_1)
//   flow_mode = true, barrier_before_dec2_1=0  -> kChainMask0BarrierFull  (0-barrier full chain)
inline W64LayoutPlan plan_w64_layout(uint32_t render_w, uint32_t render_h,
                                     uint32_t output_w, uint32_t output_h,
                                     bool flow_mode = false,
                                     bool barrier_before_dec2_1 = true,
                                     bool enc0_merge = false,
                                     bool deep_mode2 = false,
                                     uint32_t deep_level = 3u,
                                     bool mode5_l45 = false) {
    const uint32_t mask = !flow_mode
        ? kChainMaskNone
        : (barrier_before_dec2_1 ? kChainMaskD4r1Barrier : kChainMask0BarrierFull);
    return detail::build_layout_plan(render_w, render_h, output_w, output_h,
                                     flow_mode, barrier_before_dec2_1,
                                     enc0_merge,
                                     deep_mode2, deep_level, mask, mode5_l45);
}

// Explicit chain-mask variant (e.g. kChainMaskFullDec1_0 = 0x2ffe, kChainMaskD4r1Barrier = 0x37fe,
// kChainMaskD4r0Barrier = 0x3ffe, or kChainMask2BarrierCompact = 0xb7fe).
inline W64LayoutPlan plan_w64_layout_with_mask(uint32_t render_w, uint32_t render_h,
                                               uint32_t output_w, uint32_t output_h,
                                               uint32_t chain_mask,
                                               bool enc0_merge = false,
                                               bool deep_mode2 = false,
                                               uint32_t deep_level = 3u,
                                               bool mode5_l45 = false) {
    const bool flow_mode = (chain_mask & 0xfffeu) != 0u;
    const bool barrier_dec2_1 = ((chain_mask >> static_cast<uint32_t>(W64Stage::Dec2_1)) & 1u) == 0u;
    return detail::build_layout_plan(render_w, render_h, output_w, output_h,
                                     flow_mode, barrier_dec2_1,
                                     enc0_merge,
                                     deep_mode2, deep_level, chain_mask, mode5_l45);
}

// Exact aligned half-band window row bounds for Spec 3C Mode 5 L4+L5 on 0x2ffe flow64.
// Uses mid4 = ey4 / 2 and mid5 = top ? (mid4 + 1) / 2 : mid4 / 2 (NOT ey5 / 2) to eliminate
// Enc4 -> Dec4_0 transitive data races at pad_h in {544, 1056, 1568, 2080}.
// Forces full-frame (active=false) whenever ey5 < 2 (pad_h < 64) or !half_active.
struct W64Mode5RowBounds {
    bool active = false;
    bool top = true;
    uint32_t mid4 = 0u;
    uint32_t mid5 = 0u;
    std::array<uint32_t, kStageCount> wy_lo{};
    std::array<uint32_t, kStageCount> wy_hi{};
    std::array<uint32_t, kStageCount> prod_wy{};  // wy_lo[s-1] | (wy_hi[s-1] << 16) for s > 0
};

inline W64Mode5RowBounds w64_mode5_row_bounds(const W64LayoutPlan& plan,
                                              uint64_t frame_index,
                                              bool half_active) {
    W64Mode5RowBounds b{};
    const uint32_t f = static_cast<uint32_t>(frame_index & 1ull);
    b.top = (f == 0u);
    if (!plan.valid) return b;

    for (uint32_t s = 0u; s < kStageCount; ++s) {
        b.wy_lo[s] = 0u;
        b.wy_hi[s] = plan.stages[s].grid_y[f];
    }

    if (half_active && plan.level_h[5] >= 2u) {
        b.active = true;
        b.mid4 = plan.level_h[4] / 2u;
        b.mid5 = b.top ? ((b.mid4 + 1u) / 2u) : (b.mid4 / 2u);
        for (uint32_t s = static_cast<uint32_t>(W64Stage::Enc4);
             s <= static_cast<uint32_t>(W64Stage::Dec4_1); ++s) {
            const uint32_t gy = plan.stages[s].grid_y[f];
            const uint32_t sy = plan.stages[s].shift[f] >> 16u;
            const uint32_t mid = (s == static_cast<uint32_t>(W64Stage::Enc5)) ? b.mid5 : b.mid4;
            if (b.top) {
                b.wy_lo[s] = 0u;
                b.wy_hi[s] = std::min(gy, (mid + sy + 7u) / 8u);
            } else {
                b.wy_lo[s] = std::min(gy, (mid + sy) / 8u);
                b.wy_hi[s] = gy;
            }
        }
    }

    b.prod_wy[0] = 0u;
    for (uint32_t s = 1u; s < kStageCount; ++s) {
        b.prod_wy[s] = (b.wy_lo[s - 1u] & 0xffffu) | ((b.wy_hi[s - 1u] & 0xffffu) << 16u);
    }
    return b;
}

// Populate all 16 W64StageParam blocks for frame `frame_index` from a precomputed W64LayoutPlan.
inline void w64_fill_stage_params(const W64LayoutPlan& plan,
                                  uint64_t frame_index,
                                  std::array<W64StageParam, kStageCount>& params,
                                  const W64FillOptions& opts = {}) {
    const uint32_t f = static_cast<uint32_t>(frame_index & 1ull);
    const auto flows = plan.flow_words_for_frame(frame_index, opts.epoch_override);
    const W64Mode5RowBounds m5 = plan.mode5_l45
        ? w64_mode5_row_bounds(plan, frame_index, opts.mode5_half_active)
        : W64Mode5RowBounds{};

    for (uint32_t s = 0u; s < kStageCount; ++s) {
        const auto& st = plan.stages[s];
        auto& p = params[s];
        p = W64StageParam{};

        p.ex = st.ex;
        p.ey = st.ey;

        p.in_off            = static_cast<uint32_t>(st.off[kSlotIn] & 0xffffffffull);
        p.in_off_hi         = static_cast<uint32_t>(st.off[kSlotIn] >> 32u);
        p.skip_off          = static_cast<uint32_t>(st.off[kSlotSkip] & 0xffffffffull);
        p.skip_off_hi       = static_cast<uint32_t>(st.off[kSlotSkip] >> 32u);
        p.out_off           = static_cast<uint32_t>(st.off[kSlotOut] & 0xffffffffull);
        p.out_off_hi        = static_cast<uint32_t>(st.off[kSlotOut] >> 32u);
        p.mrg_off           = static_cast<uint32_t>(st.off[kSlotMrg] & 0xffffffffull);
        p.mrg_off_hi        = static_cast<uint32_t>(st.off[kSlotMrg] >> 32u);
        p.guide_in_off      = static_cast<uint32_t>(st.off[kSlotGuideIn] & 0xffffffffull);
        p.guide_in_off_hi   = static_cast<uint32_t>(st.off[kSlotGuideIn] >> 32u);
        p.guide_enc_off     = static_cast<uint32_t>(st.off[kSlotGuideEnc] & 0xffffffffull);
        p.guide_enc_off_hi  = static_cast<uint32_t>(st.off[kSlotGuideEnc] >> 32u);
        p.guide_out_off     = static_cast<uint32_t>(st.off[kSlotGuideOut] & 0xffffffffull);
        p.guide_out_off_hi  = static_cast<uint32_t>(st.off[kSlotGuideOut] >> 32u);
        p.guide_half_off    = static_cast<uint32_t>(st.off[kSlotGuideHalf] & 0xffffffffull);
        p.guide_half_off_hi = static_cast<uint32_t>(st.off[kSlotGuideHalf] >> 32u);

        p.shift  = st.shift[f];
        p.s0_s1  = opts.s0_s1[s];
        p.s2_s3  = opts.s2_s3[s];
        const auto fa = flows[s].to_array();
        for (uint32_t i = 0u; i < kFlowWords; ++i) p.flow[i] = fa[i];
        p.grid_x = st.grid_x[f];
        p.grid_y = st.grid_y[f];
        if (plan.mode5_l45) {
            p.aux0 = m5.wy_lo[s];
            p.aux1 = m5.prod_wy[s];
        }

        if (s == static_cast<uint32_t>(W64Stage::Dec0_0) && opts.skip_pad) {
            p.live_w = plan.render_w;
            p.live_h = plan.render_h;
        }
        if (s == static_cast<uint32_t>(W64Stage::Dec0_1)) {
            p.out_w = plan.render_w;
            p.out_h = plan.render_h;
            p.k_scale = opts.k_scale;
            p.k_tanh = opts.k_tanh;
            p.s_dfn = opts.s_dfn & 0xffffu;
            p.dfn_stride = (opts.dfn_stride != 0u) ? opts.dfn_stride : st.ex;
            if (opts.skip_pad) {
                p.live_w = plan.render_w;
                p.live_h = plan.render_h;
            }
        }
    }
}

}  // namespace w64
}  // namespace onr
