// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// RDNA 4 Wave64 ABI contract shared between OtterRR C++ runtime/packers and gpu/shaders/w64/*.comp.
// Stage geometry, ParamBlock dword positions, Flow word semantics, and FP8 32-channel Arena plane
// conventions follow d4r (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
#pragma once

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace onr {
namespace w64 {

// Matches onr::kMaxPushBytes (61 * 4) in gpu/include/opennr_rr/d3d12.hpp.
inline constexpr uint32_t kMaxPushBytes = 244u;
inline constexpr uint32_t kDispatchPcMaxBytes = 80u;

// First dword of flow[8] inside W64StageParam (immediately after d4r NGX words 0..25).
inline constexpr uint32_t kFlowArg = 26u;
inline constexpr uint32_t kFlowWords = 8u;
inline constexpr uint32_t kFlowSpinLimit = 1u << 18;
inline constexpr uint32_t kRowsSpinLimit = 1u << 18;
inline constexpr uint32_t kFlowSpinDiagWord = 8u;  // words 8..15 (bytes 32..63) inside kFlowFirstValidWord sentinel

// 32-byte spin-cap timeout diagnostic record latched by flow64.glsl / onr_rows64.glsl under W64_SPIN_DIAG=1.
struct W64SpinTimeoutDiag {
    uint32_t claimed = 0u;    // [0] 0 -> 1 latched via atomicCompSwap on first timeout
    uint32_t epoch = 0u;      // [1] frame epoch / diag_epoch
    uint32_t stage_tag = 0u;  // [2] FLOW_IN (flow64) or stage_id (rows64: 2=downsample_turns)
    uint32_t win_xy = 0u;     // [3] (wg.x & 0xffffu) | (wg.y << 16u)
    uint32_t observed = 0u;   // [4] last observed atomic value before spin cap hit
    uint32_t expected = 0u;   // [5] expected epoch (flow64) or needed_count (rows64)
    uint32_t flag_idx = 0u;   // [6] flag index (FLOW_IN + idx or base + row)
    uint32_t cap = 0u;        // [7] FLOW_SPIN_LIMIT or ROWS64_SPIN_CAP
};
static_assert(sizeof(W64SpinTimeoutDiag) == 32u, "W64SpinTimeoutDiag must be 32 bytes");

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

// Bitfield constants for W64DispatchPC::stage_flags (mirrored as W64_FLAG_* in w64_common.glsl).
enum W64StageFlags : uint32_t {
    kW64FlagNone        = 0u,
    kW64FlagFar         = 1u << 1,   // Enable LT_FAR attention tile skipping
    kW64FlagEnc0Merge   = 1u << 2,   // enc0 also emits enc1 2x2 patch-merge output
    kW64FlagWideGuides  = 1u << 4,   // enc0 reads optional/wide guide channels
    kW64FlagD3dGuides   = 1u << 5,   // enc0 reads D3D12 texture2D views via GuideTab
    kW64FlagFold        = 1u << 6,   // C=32 stage uses folded weights (QK16 + VO)
    kW64FlagFlow        = 1u << 7,   // 2D 3x3 window flow64 sync active
    kW64Flag2Win        = 1u << 9,   // Single Wave64 processes 2 adjacent 8x8 windows (dec0_0/dec0_1)
    kW64FlagHistReset   = 1u << 10,  // First frame / history reset
    kW64FlagExportDfn   = 1u << 11,  // dec0_1 writes dfn_out (extra1_addr)
    kW64FlagWriteTile16 = 1u << 12,  // dec0_1 writes compact 16 B/px tile_ (extra0_addr)
    kW64FlagWriteAniso  = 1u << 13,  // dec0_1 writes aniso buffer (skip if LT_HM + tile_)
    kW64FlagWriteAjab   = 1u << 14,  // dec0_1 writes ajab buffer (skip if tile_ written)
    kW64FlagSkipPad     = 1u << 15,  // Skip decoder windows fully outside live_w x live_h
    kW64FlagHistRw      = 1u << 16,  // Knife 3: dec0_1 writes hidden_img_ via hist_uav[4]
    kW64FlagQk16        = 1u << 17,  // C=32 stage uses rank-16 QK projection (QK16)
    kW64FlagVo          = 1u << 18,  // C=32 stage uses folded V*O projection (VO)
};

// Bitfield constants for W64Enc0Param::enc0_flags.
enum W64Enc0Flags : uint32_t {
    kW64Enc0None            = 0u,
    kW64Enc0DepthInverted   = 1u << 0,
    kW64Enc0HardwareDepth   = 1u << 1,
    kW64Enc0RoughnessPacked = 1u << 2,
    kW64Enc0MvJittered      = 1u << 3,
    kW64Enc0HasDisocc       = 1u << 4,
    kW64Enc0HasSss          = 1u << 5,
    kW64Enc0HasResp         = 1u << 6,
    kW64Enc0HasCbt          = 1u << 7,
    kW64Enc0HasDof          = 1u << 8,
    kW64Enc0HasSmv          = 1u << 9,
    kW64Enc0HasHit          = 1u << 10,
    kW64Enc0HistReset       = 1u << 11,
    kW64Enc0HistTex         = 1u << 12,  // Knife 3: TMU textureLod for pm1/hidden/ds/ds2 + UAV pmv2
    kW64Enc0HistCur1        = 1u << 13,  // Knife 3 (sampled layout): cur parity == 1
};

// Bitfield constants for W64Enc0Param::hist_off (matching enc0_attr.comp).
enum W64Enc0HistBits : uint32_t {
    kW64HistDisabled = 1u << 0,  // First frame after reset
    kW64HistOptTable = 1u << 1,  // Optional guide table follows 1088-byte block in prm_addr
    kW64HistK32Reset = 1u << 2,  // Compact reset attribute layout
};

// Unified push constant block for every gpu/shaders/w64/*.comp kernel (scalar layout, 72 B).
// pd0..pd3 reserve dwords 0..3 at offset 0..15 for D3D12 spill-table root-constant mapping
// (d3d12.cpp root_constants maps push dwords 0..2 to rc[58..60], 3..60 to rc[0..57]).
struct W64DispatchPC {
    uint32_t pd0;          //   0..3   D3D12 spill-table pad
    uint32_t pd1;          //   4..7   D3D12 spill-table pad
    uint32_t pd2;          //   8..11  D3D12 spill-table pad
    uint32_t pd3;          //  12..15  alignment pad so BDA pointers start at offset 16
    uint64_t param_addr;   //  16..23  W64StageParam BDA (readonly)
    uint64_t weight_addr;  //  24..31  packed stage weight blob BDA (readonly)
    uint64_t arena_addr;   //  32..39  activation / guide Arena BDA (coherent, never readonly)
    uint64_t flow_addr;    //  40..47  2D Flow flags / rows64 counter BDA (coherent, never readonly)
    uint64_t extra0_addr;  //  48..55  enc0: W64Enc0Param or GuideTab; dec0_1: tile_ (16 B/px)
    uint64_t extra1_addr;  //  56..63  enc0: optional aux/prev_mv/dfn; dec0_1: dfn_out (rgba16f)
    uint32_t stage_flags;  //  64..67  W64StageFlags bitfield
    uint32_t epoch;        //  68..71  monotonic non-zero frame epoch for flow64
};

static_assert(sizeof(W64DispatchPC) == 72u, "W64DispatchPC must be 72 bytes");
static_assert(sizeof(W64DispatchPC) <= kDispatchPcMaxBytes, "W64DispatchPC must be <= 80 bytes");
static_assert(sizeof(W64DispatchPC) <= kMaxPushBytes, "W64DispatchPC must fit D3D12 root signature");
static_assert(offsetof(W64DispatchPC, pd0) == 0u);
static_assert(offsetof(W64DispatchPC, pd1) == 4u);
static_assert(offsetof(W64DispatchPC, pd2) == 8u);
static_assert(offsetof(W64DispatchPC, pd3) == 12u);
static_assert(offsetof(W64DispatchPC, param_addr) == 16u);
static_assert(offsetof(W64DispatchPC, weight_addr) == 24u);
static_assert(offsetof(W64DispatchPC, arena_addr) == 32u);
static_assert(offsetof(W64DispatchPC, flow_addr) == 40u);
static_assert(offsetof(W64DispatchPC, extra0_addr) == 48u);
static_assert(offsetof(W64DispatchPC, extra1_addr) == 56u);
static_assert(offsetof(W64DispatchPC, stage_flags) == 64u);
static_assert(offsetof(W64DispatchPC, epoch) == 68u);

// GPU BDA per-stage parameter block (scalar layout, 256 B = 64 dwords).
// Dwords 0..25 match d4r's ParamBlock word-for-word (PRM(0)..PRM(25)).
// Dwords 26..33 match d4r/engine/flow64.glsl with FLOW_ARG = 26.
// Dwords 34..63 carry OtterRR dec0_1 tail, rows64 3-stage, padding-skip, and aux BDA fields.
struct alignas(16) W64StageParam {
    // --- d4r / NGX ParamBlock words 0..25 (bytes 0..103) ---
    uint32_t ex;                //  w0  (  0) level width (tokens/pixels)
    uint32_t ey;                //  w1  (  4) level height (tokens/pixels)
    uint32_t in_off;            //  w2  (  8) Arena byte offset of primary input tensor (lo)
    uint32_t in_off_hi;         //  w3  ( 12) reserved hi (0 for <= 4 GiB Arena)
    uint32_t skip_off;          //  w4  ( 16) Arena byte offset of skip tensor (lo)
    uint32_t skip_off_hi;       //  w5  ( 20) reserved hi
    uint32_t rsv6;              //  w6  ( 24) NGX weight pointer slot lo (unused; use weight_addr)
    uint32_t rsv7;              //  w7  ( 28) NGX weight pointer slot hi
    uint32_t out_off;           //  w8  ( 32) Arena byte offset of stage output tensor (lo)
    uint32_t out_off_hi;        //  w9  ( 36) reserved hi
    uint32_t mrg_off;           // w10  ( 40) Arena byte offset of 2x2 merged output (lo)
    uint32_t mrg_off_hi;        // w11  ( 44) reserved hi
    uint32_t guide_in_off;      // w12  ( 48) Arena byte offset of guide input (lo)
    uint32_t guide_in_off_hi;   // w13  ( 52) reserved hi
    uint32_t guide_enc_off;     // w14  ( 56) Arena byte offset of encoder guide (lo)
    uint32_t guide_enc_off_hi;  // w15  ( 60) reserved hi
    uint32_t guide_out_off;     // w16  ( 64) Arena byte offset of guide output (lo)
    uint32_t guide_out_off_hi;  // w17  ( 68) reserved hi
    uint32_t guide_half_off;    // w18  ( 72) Arena byte offset of halved 2x2 guide (lo)
    uint32_t guide_half_off_hi; // w19  ( 76) reserved hi
    uint32_t shift;             // w20  ( 80) window shift: shift_x | (shift_y << 16)
    uint32_t rsv21;             // w21  ( 84) NGX reserved (0)
    uint32_t rsv22;             // w22  ( 88) NGX reserved (0)
    uint32_t s0_s1;             // w23  ( 92) packed fp16: s0 in [15:0], s1 in [31:16]
    uint32_t s2_s3;             // w24  ( 96) packed fp16: s2 in [15:0], s3 in [31:16]
    uint32_t rsv25;             // w25  (100) NGX reserved (0)

    // --- flow64 words 26..33 (bytes 104..135) ---
    uint32_t flow[8];           // w26..w33:
                                //   [0] w26 FLOW_IN    first flag index of producer layer (0 = none)
                                //   [1] w27 FLOW_OUT   first flag index of this layer (0 = none)
                                //   [2] w28 FLOW_GX    producer window grid columns
                                //   [3] w29 FLOW_GY    producer window grid rows
                                //   [4] w30 FLOW_SHIFT producer window shift (x | y << 16)
                                //   [5] w31 FLOW_MODE  0=same, 1=producer 2x finer, 2=producer 2x coarser
                                //   [6] w32 FLOW_COLS  this layer's window grid columns
                                //   [7] w33 FLOW_EPOCH frame epoch (never 0)

    // --- OtterRR stage / dec0_1 tail / rows64 extensions (bytes 136..191) ---
    uint32_t out_w;             // w34  (136) dec0_1: real render width (0 or ex otherwise)
    uint32_t out_h;             // w35  (140) dec0_1: real render height (0 or ey otherwise)
    float    k_scale;           // w36  (144) dec0_1: W.head_k_scale (typically 8.0f)
    float    k_tanh;            // w37  (148) dec0_1: W.head_k_tanh (exp(t))
    uint32_t s_dfn;             // w38  (152) dec0_1: fp16 bits of s_dfn in [15:0]
    uint32_t dfn_stride;        // w39  (156) dec0_1: row stride in px of skip/dfn_out (usually ex)
    uint32_t grid_x;            // w40  (160) this stage's window grid width
    uint32_t grid_y;            // w41  (164) this stage's window grid height
    uint32_t row_base;          // w42  (168) 3-stage dec0_1->post first row-counter dword index
    uint32_t row_count;         // w43  (172) 3-stage dec0_1 window rows signaled (0 = disabled)
    uint32_t live_w;            // w44  (176) dec0_0/dec0_1 padding-skip live width (0 = all)
    uint32_t live_h;            // w45  (180) dec0_0/dec0_1 padding-skip live height (0 = all)
    uint32_t aux0;              // w46  (184) W64_HALFBAND: wy_off (wy_lo[s])
    uint32_t aux1;              // w47  (188) W64_HALFBAND: prod_wy (wy_lo[s-1] | (wy_hi[s-1] << 16))

    // --- Auxiliary 64-bit BDAs (bytes 192..255, naturally 8-byte aligned) ---
    uint64_t mvf_addr;          // w48..49 (192) dec0_1: MvecFactors unorm8x4 out
    uint64_t hidden_addr;       // w50..51 (200) dec0_1: HiddenHistory snorm8x4 out
    uint64_t aniso_addr;        // w52..53 (208) dec0_1: aniso rgba16f out (0 if skipped)
    uint64_t ajab_addr;         // w54..55 (216) dec0_1: ajab unorm8x4 out (0 when tile_ written)
    uint64_t dfn_below_addr;    // w56..57 (224) dec0_1: dec1_1 dfn/below ptr (0 if in Arena)
    uint64_t dfn_skip_addr;     // w58..59 (232) dec0_1: enc0 dfn/skip ptr (0 if in Arena)
    uint64_t dec0_rows_addr;    // w60..61 (240) dec0_1: optional standalone row-counter BDA (0 = use flow_addr)
    uint64_t ext_param_addr;    // w62..63 (248) enc0: W64Enc0Param BDA; others: 0
};

static_assert(sizeof(W64StageParam) == 256u, "W64StageParam must be 256 bytes (64 dwords)");
static_assert(offsetof(W64StageParam, ex) == 0u * 4u);
static_assert(offsetof(W64StageParam, ey) == 1u * 4u);
static_assert(offsetof(W64StageParam, in_off) == 2u * 4u);
static_assert(offsetof(W64StageParam, skip_off) == 4u * 4u);
static_assert(offsetof(W64StageParam, out_off) == 8u * 4u);
static_assert(offsetof(W64StageParam, mrg_off) == 10u * 4u);
static_assert(offsetof(W64StageParam, guide_in_off) == 12u * 4u);
static_assert(offsetof(W64StageParam, guide_enc_off) == 14u * 4u);
static_assert(offsetof(W64StageParam, guide_out_off) == 16u * 4u);
static_assert(offsetof(W64StageParam, guide_half_off) == 18u * 4u);
static_assert(offsetof(W64StageParam, shift) == 20u * 4u);
static_assert(offsetof(W64StageParam, s0_s1) == 23u * 4u);
static_assert(offsetof(W64StageParam, s2_s3) == 24u * 4u);
static_assert(offsetof(W64StageParam, rsv25) == 25u * 4u);
static_assert(offsetof(W64StageParam, flow) == kFlowArg * 4u);
static_assert(offsetof(W64StageParam, out_w) == 34u * 4u);
static_assert(offsetof(W64StageParam, out_h) == 35u * 4u);
static_assert(offsetof(W64StageParam, k_scale) == 36u * 4u);
static_assert(offsetof(W64StageParam, k_tanh) == 37u * 4u);
static_assert(offsetof(W64StageParam, s_dfn) == 38u * 4u);
static_assert(offsetof(W64StageParam, dfn_stride) == 39u * 4u);
static_assert(offsetof(W64StageParam, grid_x) == 40u * 4u);
static_assert(offsetof(W64StageParam, grid_y) == 41u * 4u);
static_assert(offsetof(W64StageParam, row_base) == 42u * 4u);
static_assert(offsetof(W64StageParam, row_count) == 43u * 4u);
static_assert(offsetof(W64StageParam, live_w) == 44u * 4u);
static_assert(offsetof(W64StageParam, live_h) == 45u * 4u);
static_assert(offsetof(W64StageParam, aux0) == 46u * 4u);
static_assert(offsetof(W64StageParam, aux1) == 47u * 4u);
static_assert(offsetof(W64StageParam, mvf_addr) == 48u * 4u);
static_assert(offsetof(W64StageParam, hidden_addr) == 50u * 4u);
static_assert(offsetof(W64StageParam, aniso_addr) == 52u * 4u);
static_assert(offsetof(W64StageParam, ajab_addr) == 54u * 4u);
static_assert(offsetof(W64StageParam, dfn_below_addr) == 56u * 4u);
static_assert(offsetof(W64StageParam, dfn_skip_addr) == 58u * 4u);
static_assert(offsetof(W64StageParam, dec0_rows_addr) == 60u * 4u);
static_assert(offsetof(W64StageParam, ext_param_addr) == 62u * 4u);

// GPU BDA parameter block for fused enc0 gather64 (scalar layout, 832 B = 208 dwords).
// Covers both OtterRR enc0_attr.comp (buffer and D3D_GUIDES paths) and d4r rr2_gather64.glsl scalars.
// Trailing enc0_block() fields (bytes 640..831) are inlined so rr2_gather64 avoids prm_addr pointer chasing.
struct alignas(16) W64Enc0Param {
    // --- Buffer guide BDAs (used when kW64FlagD3dGuides is clear; bytes 0..63) ---
    uint64_t color_addr;          //   0 (w0..1)   rgba16f
    uint64_t albedo_addr;         //   8 (w2..3)   rgba8 unorm
    uint64_t spec_addr;           //  16 (w4..5)   rgba8 unorm
    uint64_t normals_addr;        //  24 (w6..7)   rgba16f
    uint64_t rough_addr;          //  32 (w8..9)   r16f
    uint64_t depth_addr;          //  40 (w10..11) r32f
    uint64_t mv_addr;             //  48 (w12..13) rg16f
    uint64_t hit_addr;            //  56 (w14..15) r16f specular hit distance

    // --- D3D12 texture descriptor table BDA (bytes 64..71) ---
    uint64_t guide_tab_addr;      //  64 (w16..17) onr::GuideTable (0 on Vulkan buffer path)

    // --- History and shared constant tables (bytes 72..135) ---
    uint64_t pm1_addr;            //  72 (w18..19) PrevMvec1 rgba16f (read)
    uint64_t hidden_addr;         //  80 (w20..21) HiddenHistory snorm8x4 (read)
    uint64_t ds_addr;             //  88 (w22..23) DownsampledHistory R10G10B10A2 (read)
    uint64_t ds2_addr;            //  96 (w24..25) DownsampledHistory/2 R10G10B10A2 (read)
    uint64_t expo_addr;           // 104 (w26..27) {exp, exp_prev, 1/exp, log} (read)
    uint64_t prm_addr;            // 112 (w28..29) raw 1088-byte enc0 block + opt_tab (read)
    uint64_t tab_addr;            // 120 (w30..31) 1536-float conversion LUT (read)
    uint64_t lut_addr;            // 128 (w32..33) blue-noise dither LUT uint16[] (read)

    // --- Per-pixel outputs written by gather64 (bytes 136..167) ---
    uint64_t pmv2_addr;           // 136 (w34..35) PrevMvec2 rgba16f (write)
    uint64_t ero_addr;            // 144 (w36..37) PrevMvecEroded rg16f (write)
    uint64_t nond_addr;           // 152 (w38..39) PrevMvecNondilated rg16f (write)
    uint64_t dfn_addr;            // 160 (w40..41) DFN image rgba16f [pad_h][pad_w] (write)

    // --- Optional / wide guides and debug output (bytes 168..223) ---
    uint64_t disocc_addr;         // 168 (w42..43) DLSS.DisocclusionMask r32f (0 = none)
    uint64_t sss_addr;            // 176 (w44..45) SSS / ColorBeforeFog r32f (0 = none)
    uint64_t resp_addr;           // 184 (w46..47) DLSSD.ResponsivityMask r32f (0 = none)
    uint64_t cbt_addr;            // 192 (w48..49) DLSSD.ColorBeforeTransparency rgba16f (0 = none)
    uint64_t dof_addr;            // 200 (w50..51) DLSSD.DepthOfFieldGuide r32f (0 = none)
    uint64_t smv_addr;            // 208 (w52..53) GBuffer.SpecularMvec rg16f (0 = none)
    uint64_t aux_attr_addr;       // 216 (w54..55) optional scratch/debug attr dump (0 = LDS only)

    // --- Geometry and flags (bytes 224..287) ---
    int32_t  subrect_x;           // 224 (w56) render subrect origin X
    int32_t  subrect_y;           // 228 (w57) render subrect origin Y
    int32_t  render_w;            // 232 (w58) render width
    int32_t  render_h;            // 236 (w59) render height
    int32_t  pad_w;               // 240 (w60) padded network width (multiple of 32)
    int32_t  pad_h;               // 244 (w61) padded network height (multiple of 32)
    int32_t  hist_w;              // 248 (w62) InternalHistory width
    int32_t  hist_h;              // 252 (w63) InternalHistory height
    int32_t  ds_w;                // 256 (w64) DownsampledHistory width
    int32_t  ds_h;                // 260 (w65) DownsampledHistory height
    int32_t  ds2_w;               // 264 (w66) DownsampledHistory/2 width
    int32_t  ds2_h;               // 268 (w67) DownsampledHistory/2 height
    uint32_t hist_off;            // 272 (w68) W64Enc0HistBits
    uint32_t frame8;              // 276 (w69) frame_ % 8 for blue-noise dither
    uint32_t opt_flags;           // 280 (w70) OPTF_* (bit 0: OPTF_NO_HIT)
    uint32_t enc0_flags;          // 284 (w71) W64Enc0Flags

    // --- Jitter, motion, exposure, depth & camera matrices (bytes 288..639) ---
    float    jitter[2];           // 288 (w72..73) current frame jitter
    float    prev_jitter[2];      // 296 (w74..75) previous frame jitter
    float    mv_scale[2];         // 304 (w76..77) motion vector scale (to internal px)
    float    mv_offset[2];        // 312 (w78..79) motion vector offset
    float    exposure_scale;      // 320 (w80) current exposure (0 = read expo_addr[0])
    float    prev_exposure_scale; // 324 (w81) previous exposure (0 = read expo_addr[1])
    float    depth_sign;          // 328 (w82) depth projection sign
    float    pad_f0;              // 332 (w83) reserved (0)
    float    cam_pos[3];          // 336 (w84..86) camera origin (NGX cb 632..640)
    float    pad_f1;              // 348 (w87) reserved (0)
    float    depth_proj[4];       // 352 (w88..91) depth projection params (cb 748,752,764,768)
    float    world_to_view[16];   // 368 (w92..107) current world->view 4x4 matrix
    float    view_to_clip[16];    // 432 (w108..123) current view->clip 4x4 matrix
    float    prev_world_to_view[16]; // 496 (w124..139) previous world->view 4x4 matrix
    float    prev_view_to_clip[16];  // 560 (w140..155) previous view->clip 4x4 matrix
    float    enc0_scalars[4];     // 624 (w156..159) W.enc0_scalars (NGX cb 0x39c..0x3a8)

    // --- Inlined enc0_block() hot scalars & reflection matrices (bytes 640..831) ---
    float    mv_xform[4];         // 640 (w160..163) {mv_scale*i/r (0x320,0x324), mv_offset (0x328,0x32c)}
    float    scale_ri[4];         // 656 (w164..167) {rx/ix (0x2f8), ry/iy (0x2fc), ix/rx (0x300), iy/ry (0x304)}
    float    inv_ri[4];           // 672 (w168..171) {1/rx (0x308), 1/ry (0x30c), 1/ix (0x310/0x358), 1/iy (0x314/0x35c)}
    float    hid_ds[4];           // 688 (w172..175) {prev_jitter/r (0x318,0x31c), 1/ds (0x360,0x364)}
    float    opt_g[4];            // 704 (w176..179) {resp_scale (0x3ac), resp_bias (0x3b0), g_mv (0x590), pad}
    float    refl_e[16];          // 720 (w180..195) pixel->world E[0..15] (0x4e4..0x520)
    float    refl_fm[12];         // 784 (w196..207) world->prev_pix Fm cols 0,1,3 ({0,4,8,12}, {1,5,9,13}, {3,7,11,15})
};

static_assert(sizeof(W64Enc0Param) == 832u, "W64Enc0Param must be 832 bytes (208 dwords)");
static_assert(offsetof(W64Enc0Param, color_addr) == 0u);
static_assert(offsetof(W64Enc0Param, guide_tab_addr) == 64u);
static_assert(offsetof(W64Enc0Param, pm1_addr) == 72u);
static_assert(offsetof(W64Enc0Param, expo_addr) == 104u);
static_assert(offsetof(W64Enc0Param, prm_addr) == 112u);
static_assert(offsetof(W64Enc0Param, tab_addr) == 120u);
static_assert(offsetof(W64Enc0Param, lut_addr) == 128u);
static_assert(offsetof(W64Enc0Param, pmv2_addr) == 136u);
static_assert(offsetof(W64Enc0Param, dfn_addr) == 160u);
static_assert(offsetof(W64Enc0Param, disocc_addr) == 168u);
static_assert(offsetof(W64Enc0Param, smv_addr) == 208u);
static_assert(offsetof(W64Enc0Param, aux_attr_addr) == 216u);
static_assert(offsetof(W64Enc0Param, subrect_x) == 224u);
static_assert(offsetof(W64Enc0Param, render_w) == 232u);
static_assert(offsetof(W64Enc0Param, pad_w) == 240u);
static_assert(offsetof(W64Enc0Param, hist_w) == 248u);
static_assert(offsetof(W64Enc0Param, ds_w) == 256u);
static_assert(offsetof(W64Enc0Param, ds2_w) == 264u);
static_assert(offsetof(W64Enc0Param, hist_off) == 272u);
static_assert(offsetof(W64Enc0Param, frame8) == 276u);
static_assert(offsetof(W64Enc0Param, opt_flags) == 280u);
static_assert(offsetof(W64Enc0Param, enc0_flags) == 284u);
static_assert(offsetof(W64Enc0Param, jitter) == 288u);
static_assert(offsetof(W64Enc0Param, mv_scale) == 304u);
static_assert(offsetof(W64Enc0Param, exposure_scale) == 320u);
static_assert(offsetof(W64Enc0Param, cam_pos) == 336u);
static_assert(offsetof(W64Enc0Param, depth_proj) == 352u);
static_assert(offsetof(W64Enc0Param, world_to_view) == 368u);
static_assert(offsetof(W64Enc0Param, view_to_clip) == 432u);
static_assert(offsetof(W64Enc0Param, prev_world_to_view) == 496u);
static_assert(offsetof(W64Enc0Param, prev_view_to_clip) == 560u);
static_assert(offsetof(W64Enc0Param, enc0_scalars) == 624u);
static_assert(offsetof(W64Enc0Param, mv_xform) == 640u);
static_assert(offsetof(W64Enc0Param, scale_ri) == 656u);
static_assert(offsetof(W64Enc0Param, inv_ri) == 672u);
static_assert(offsetof(W64Enc0Param, hid_ds) == 688u);
static_assert(offsetof(W64Enc0Param, opt_g) == 704u);
static_assert(offsetof(W64Enc0Param, refl_e) == 720u);
static_assert(offsetof(W64Enc0Param, refl_fm) == 784u);

// All 16 network stages in DLL / execution order (matches d4r rr2_ref.py ORDER).
enum class W64Stage : uint32_t {
    Enc0 = 0,
    Enc1 = 1,
    Enc2 = 2,
    Enc3 = 3,
    Enc4 = 4,
    Enc5 = 5,
    Dec4_0 = 6,
    Dec4_1 = 7,
    Dec3_0 = 8,
    Dec3_1 = 9,
    Dec2_0 = 10,
    Dec2_1 = 11,
    Dec1_0 = 12,
    Dec1_1 = 13,
    Dec0_0 = 14,
    Dec0_1 = 15,
    Count = 16,
};

inline constexpr uint32_t kStageCount = static_cast<uint32_t>(W64Stage::Count);

// Stage dimensions matching d4r rr2_pack.py / rr2_ref.py stage headers.
// Note: for Enc1 (KIND=1), CL is 0 to match rr2_pack.py's rr2_stage.h (its 2x2 merge reads c_up=32 -> 4*32=128 ch).
struct W64StageSpec {
    const char* name;
    uint16_t C;      // stage channel count
    uint16_t CL;     // decoder expand input channels (KIND=2), 0 otherwise
    uint16_t CM;     // encoder 2x2 merge output channels (KIND=0/1), 0 otherwise
    uint16_t NH;     // attention head count
    uint16_t NB;     // MLP branch count (32 hidden units per branch)
    uint16_t KIND;   // 0=enc2..5, 1=enc1 merge, 2=decN_0 expand, 3=dec1..4_1, 4=enc0, 5=dec0_1
    uint16_t LEVEL;  // pyramid level 0..5
    uint16_t GUIDE;  // 1 if stage writes guide output via rr2_x (enc1..enc5)
};

inline constexpr std::array<W64StageSpec, kStageCount> kStageSpecs = {{
    {"enc0",    32,   0,   0, 2,  4, 4, 0, 0},
    {"enc1",    64,   0,  96, 2,  8, 1, 1, 1},
    {"enc2",    96,   0, 128, 4, 12, 0, 2, 1},
    {"enc3",   128,   0, 160, 4, 16, 0, 3, 1},
    {"enc4",   160,   0, 160, 8, 20, 0, 4, 1},
    {"enc5",   160,   0,   0, 8, 20, 0, 5, 1},
    {"dec4_0", 160, 160,   0, 8, 20, 2, 4, 0},
    {"dec4_1", 160,   0,   0, 8, 20, 3, 4, 0},
    {"dec3_0", 128, 160,   0, 4, 16, 2, 3, 0},
    {"dec3_1", 128,   0,   0, 4, 16, 3, 3, 0},
    {"dec2_0",  96, 128,   0, 4, 12, 2, 2, 0},
    {"dec2_1",  96,   0,   0, 4, 12, 3, 2, 0},
    {"dec1_0",  64,  96,   0, 2,  8, 2, 1, 0},
    {"dec1_1",  64,   0,   0, 2,  8, 3, 1, 0},
    {"dec0_0",  32,  64,   0, 2,  4, 2, 0, 0},
    {"dec0_1",  32,   0,   0, 2,  4, 5, 0, 0},
}};

constexpr const W64StageSpec& stage_spec(W64Stage s) {
    return kStageSpecs[static_cast<uint32_t>(s)];
}

// --- Channel permutation and FP8 32-channel Arena plane addressing helpers ---
// Matches d4r enc1_ref.py inter(n), rr2_w.comp, rr2_x.comp, and rr2_win.glsl.

// Maps k-order slot j (within a multiple-of-32 channel count) to its natural channel index.
constexpr uint32_t inter_slot_to_natural(uint32_t j) {
    return (j & ~31u) | (((j >> 2u) & 7u) << 1u) | (((j >> 1u) & 1u) << 4u) | (j & 1u);
}

// Inverse permutation: maps natural channel index c to its FP8 k-order slot.
constexpr uint32_t natural_to_inter_slot(uint32_t c) {
    return (c & ~31u) | (((c >> 1u) & 7u) << 2u) | (((c >> 4u) & 1u) << 1u) | (c & 1u);
}

// Bytes per 32-channel FP8 Arena plane at level dimensions (ex, ey).
constexpr uint64_t arena_plane_bytes(uint32_t ex, uint32_t ey) {
    return static_cast<uint64_t>(ex) * static_cast<uint64_t>(ey) * 32ull;
}

// Total Arena bytes for a C-channel FP8 tensor (C must be a multiple of 32).
constexpr uint64_t arena_tensor_bytes(uint32_t ex, uint32_t ey, uint32_t channels) {
    return (static_cast<uint64_t>(channels) / 32ull) * arena_plane_bytes(ex, ey);
}

// Byte offset of (x, y) channel slot `slot` inside a base_off FP8 32-channel planar tensor.
constexpr uint64_t arena_fp8_byte_offset(uint64_t base_off, uint32_t ex, uint32_t ey,
                                         uint32_t x, uint32_t y, uint32_t slot) {
    const uint64_t plane = slot >> 5u;
    const uint64_t in_plane = slot & 31u;
    return base_off + plane * arena_plane_bytes(ex, ey)
         + (static_cast<uint64_t>(y) * ex + x) * 32ull + in_plane;
}

// uint32 word offset of tile `m` (0..C/16-1), lane word `cb_div4` (0..3) at win_at word index.
// Matches rr2_x.comp: win_at[wv] + (base_off / 4 + cb / 4) + (m >> 1) * (plane / 4) + 4 * (m & 1).
constexpr uint64_t arena_tile_u32_offset(uint64_t base_off, uint32_t ex, uint32_t ey,
                                         uint32_t x, uint32_t y, uint32_t m, uint32_t cb_div4) {
    const uint64_t plane_w = arena_plane_bytes(ex, ey) >> 2u;
    return (base_off >> 2u) + (static_cast<uint64_t>(y) * ex + x) * 8ull
         + static_cast<uint64_t>(cb_div4) + (m >> 1u) * plane_w + 4ull * (m & 1u);
}

// Byte offset of an rgba16f guide image entry (8 B/px) inside the Arena.
constexpr uint64_t arena_guide_byte_offset(uint64_t base_off, uint32_t ex, uint32_t x, uint32_t y) {
    return base_off + (static_cast<uint64_t>(y) * ex + x) * 8ull;
}

// Pack two window shift coordinates into W64StageParam::shift / flow[4].
constexpr uint32_t pack_shift(uint32_t sx, uint32_t sy) {
    return (sx & 0xffffu) | ((sy & 0xffffu) << 16u);
}

// Window shift schedule matching d4r runtime_rr2.inc r2Shift(stage, frame).
constexpr uint32_t stage_shift(W64Stage stage, uint32_t frame) {
    const uint32_t idx = static_cast<uint32_t>(stage);
    const bool even = (frame & 1u) == 0u;
    if (idx < static_cast<uint32_t>(W64Stage::Enc5)) {
        return even ? 0x00060002u : 0x00020006u;
    }
    const bool first = (stage == W64Stage::Enc5) || (((idx - static_cast<uint32_t>(W64Stage::Enc5)) & 1u) == 1u);
    return (even == first) ? 0x00000004u : 0x00040000u;
}

// --- Runtime environment configuration ---

enum class W64DeepMode : uint8_t {
    Auto = 0,
    D = 1,   // 4xWave64 cooperative rr2_d
    X = 2,   // Single Wave64 rr2_x
};

struct W64Config {
    bool post_turns = true;         // ONR_RR_POST_TURNS (0|1, default 1 on RDNA4)
    bool post_f32 = false;          // ONR_RR_POST_F32 (0|1)
    uint32_t post_band = 6u;        // ONR_RR_POST_BAND (4|6|8, default 6)
    bool w64 = true;                // ONR_RR_W64 (0|1, default 1 on RDNA4)
    bool w64_fidelity = false;      // ONR_RR_W64_FIDELITY (0|1, default 1 on RDNA4 Mode=Fidelity -> W8A16)
    bool w64_flow = true;           // ONR_RR_W64_FLOW (0|1, default 1 on RDNA4)
    bool w64_flow_barrier = true;   // ONR_RR_W64_FLOW_BARRIER (0|1, default 1)
    bool w64_fold = false;          // ONR_RR_W64_FOLD (0|1, true iff qk16_mask==0x7 && vo_mask==0x7)
    uint8_t w64_qk16_mask = 0u;     // ONR_RR_W64_QK16 (3-bit mask: bit0=enc0, bit1=dec0_0, bit2=dec0_1)
    uint8_t w64_vo_mask = 0u;       // ONR_RR_W64_VO (3-bit mask: bit0=enc0, bit1=dec0_0, bit2=dec0_1)
    bool w64_mode5_l45 = false;     // ONR_RR_W64_MODE5_L45 (0|1: isolated Mode 5 half-band L4+L5 on 0x2ffe flow)
    W64DeepMode w64_deep = W64DeepMode::Auto; // ONR_RR_W64_DEEP (auto|d|x)
    uint32_t w64_far = 0u;          // ONR_RR_W64_FAR (0=off, 1=C32 only, 2=all C32/C64/C96)
    bool w64_dec0_2win = true;      // ONR_RR_W64_DEC0_2WIN (0|1, default 1: isolated dec0_0/dec0_1 2WIN)
    bool w64_enc0_merge = false;    // ONR_RR_W64_ENC0_MERGE (0|1)
    std::string w64_foldfit_dir;    // ONR_RR_W64_FOLDFIT_DIR (string path)
    bool w64_spin_diag = false;     // ONR_RR_W64_SPIN_DIAG (0|1)
};

namespace detail {

inline bool parse_env_bool(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::string s;
    for (const char* p = v; *p; ++p) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    if (s == "true" || s == "yes" || s == "on") return true;
    if (s == "false" || s == "no" || s == "off") return false;
    return def;
}

inline uint32_t parse_env_band(const char* name, uint32_t def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return def;
    if (val == 4ul || val == 6ul || val == 8ul) return static_cast<uint32_t>(val);
    return def;
}

inline uint32_t parse_env_far(const char* name, uint32_t def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    if (v[0] == '0' && v[1] == '\0') return 0u;
    if (v[0] == '1' && v[1] == '\0') return 1u;
    if (v[0] == '2' && v[1] == '\0') return 2u;
    std::string s;
    for (const char* p = v; *p; ++p) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    if (s == "false" || s == "no" || s == "off") return 0u;
    if (s == "true" || s == "yes" || s == "on" || s == "c32") return 1u;
    if (s == "all") return 2u;
    return def;
}

inline W64DeepMode parse_env_deep(const char* name, W64DeepMode def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    std::string s;
    for (const char* p = v; *p; ++p) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    if (s == "auto") return W64DeepMode::Auto;
    if (s == "d") return W64DeepMode::D;
    if (s == "x") return W64DeepMode::X;
    return def;
}

inline uint8_t parse_env_c32_mask(const char* name, uint8_t def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    uint8_t mask = 0u;
    bool any_token = false;
    const char* p = v;
    while (*p) {
        while (*p && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',') ++p;
        const char* end = p;
        while (end > start && std::isspace(static_cast<unsigned char>(*(end - 1)))) --end;
        std::string tok;
        tok.reserve(static_cast<size_t>(end - start));
        for (const char* q = start; q < end; ++q) {
            tok.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*q))));
        }
        any_token = true;
        if (tok == "0" || tok == "off" || tok == "false" || tok == "no") {
            // explicit clear contribution (no bits added)
        } else if (tok == "1" || tok == "on" || tok == "all" || tok == "true" || tok == "yes") {
            mask |= 0x7u;
        } else if (tok == "enc0") {
            mask |= 0x1u;
        } else if (tok == "dec0_0") {
            mask |= 0x2u;
        } else if (tok == "dec0_1") {
            mask |= 0x4u;
        } else if (tok == "dec0") {
            mask |= 0x6u;
        } else {
            return def;
        }
    }
    return any_token ? mask : def;
}

inline std::string parse_env_string(const char* name, const std::string& def = {}) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : def;
}

}  // namespace detail

inline bool w64_fidelity_env_enabled() {
    return detail::parse_env_bool("ONR_RR_W64_FIDELITY", true);
}

inline W64Config make_w64_quality_defaults() {
    W64Config c{};
    c.w64_far = 1u;
    c.w64_qk16_mask = 0x7u;
    c.w64_vo_mask = 0u;
    c.w64_dec0_2win = true;
    c.w64_mode5_l45 = false;
    return c;
}

inline W64Config make_w64_fidelity_defaults() {
    W64Config c{};
    c.post_turns = true;
    c.post_f32 = true;
    c.w64 = true;
    c.w64_fidelity = true;
    c.w64_flow = true;
    c.w64_flow_barrier = true;
    c.w64_fold = false;
    c.w64_qk16_mask = 0u;
    c.w64_vo_mask = 0u;
    c.w64_mode5_l45 = false;
    c.w64_far = 0u;
    c.w64_dec0_2win = false;
    c.w64_enc0_merge = false;
    return c;
}

inline W64Config load_w64_config(const W64Config& defaults = W64Config{}) {
    W64Config c = defaults;
    if (c.w64_fold && c.w64_qk16_mask == 0u && c.w64_vo_mask == 0u) {
        c.w64_qk16_mask = 0x7u;
        c.w64_vo_mask = 0x7u;
    }
    c.post_turns       = detail::parse_env_bool("ONR_RR_POST_TURNS", c.post_turns);
    c.post_f32         = detail::parse_env_bool("ONR_RR_POST_F32", c.post_f32);
    c.post_band        = detail::parse_env_band("ONR_RR_POST_BAND", c.post_band);
    c.w64              = detail::parse_env_bool("ONR_RR_W64", c.w64);
    if (defaults.w64_fidelity) {
        c.w64_fidelity = detail::parse_env_bool("ONR_RR_W64_FIDELITY", c.w64_fidelity);
        if (!c.w64 || !c.w64_fidelity) {
            c.w64_fidelity = false;
            c.w64 = false;
            c.post_turns = false;
        }
    } else {
        c.w64_fidelity = false;
    }
    c.w64_flow         = detail::parse_env_bool("ONR_RR_W64_FLOW", c.w64_flow);
    c.w64_flow_barrier = detail::parse_env_bool("ONR_RR_W64_FLOW_BARRIER", c.w64_flow_barrier);
    {
        const bool fold_f = detail::parse_env_bool("ONR_RR_W64_FOLD", false);
        const bool fold_t = detail::parse_env_bool("ONR_RR_W64_FOLD", true);
        if (fold_f == fold_t) {
            c.w64_qk16_mask = fold_t ? 0x7u : 0x0u;
            c.w64_vo_mask = fold_t ? 0x7u : 0x0u;
        }
    }
    c.w64_qk16_mask    = static_cast<uint8_t>(detail::parse_env_c32_mask("ONR_RR_W64_QK16", c.w64_qk16_mask) & 0x7u);
    c.w64_vo_mask      = static_cast<uint8_t>(detail::parse_env_c32_mask("ONR_RR_W64_VO", c.w64_vo_mask) & 0x7u);
    c.w64_fold         = (c.w64_qk16_mask == 0x7u && c.w64_vo_mask == 0x7u);
    c.w64_mode5_l45    = detail::parse_env_bool("ONR_RR_W64_MODE5_L45", c.w64_mode5_l45);
    c.w64_deep         = detail::parse_env_deep("ONR_RR_W64_DEEP", c.w64_deep);
    c.w64_far          = detail::parse_env_far("ONR_RR_W64_FAR", c.w64_far);
    c.w64_dec0_2win    = detail::parse_env_bool("ONR_RR_W64_DEC0_2WIN", c.w64_dec0_2win);
    c.w64_enc0_merge   = detail::parse_env_bool("ONR_RR_W64_ENC0_MERGE", c.w64_enc0_merge);
    c.w64_foldfit_dir  = detail::parse_env_string("ONR_RR_W64_FOLDFIT_DIR", c.w64_foldfit_dir);
    c.w64_spin_diag    = detail::parse_env_bool("ONR_RR_W64_SPIN_DIAG", c.w64_spin_diag);
    if (c.w64_fidelity) {
        c.post_f32 = true;
        c.w64_fold = false;
        c.w64_qk16_mask = 0u;
        c.w64_vo_mask = 0u;
        c.w64_mode5_l45 = false;
        c.w64_far = 0u;
        c.w64_dec0_2win = false;
        c.w64_enc0_merge = false;
    }
    return c;
}

}  // namespace w64
}  // namespace onr
