// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Runtime Wave64 weight packer for OtterRR RDNA 4 kernels (gpu/shaders/w64/*.comp).
// Binary layout, channel permutation, FP16/FP32/E4M3FN encoding, QK16 SVD, and VO folding
// match d4r engine/rr/rr2_pack.py with D4R_RR_WAVE64=1 (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "opennr_rr/weights.hpp"
#include "w64_abi.hpp"

namespace onr {
namespace w64 {

struct W64PackOptions {
    bool fold_c32 = false;          // Legacy alias: maps to qk16_c32_mask=0x7 + vo_fold_c32_mask=0x7.
    uint8_t qk16_c32_mask = 0u;     // Per-stage QK16 bitmask (bit0=Enc0, bit1=Dec0_0, bit2=Dec0_1).
    uint8_t vo_fold_c32_mask = 0u;  // Per-stage VO fold bitmask (bit0=Enc0, bit1=Dec0_0, bit2=Dec0_1).
    std::string foldfit_dir;        // Optional directory of rr2_fold_fit outputs (.bin or .npy).
    bool enc0_merge = false;        // Append W_ENC1_WM / W_ENC1_BM_F tail to enc0 blob for W64_ENC0_MERGE.
    bool xf12 = true;               // Apply XF12 embedding input-row compaction on enc0 (D4R_RR2_XF12=1, lockstep with w64_enc0*).
    bool paired_weights = true;     // Lane-interleave weight tiles for Wave64 8B/16B paired loads (Spec 2B; false = legacy d4r layout).
};

// Raw per-stage tensors in d4r rr2_ref.py / rr2_pack.py layout (k-order rows, natural cols).
// Exposed so unit tests can cross-check pack_w64_raw_stage() byte-for-byte against rr2_pack.py.
struct W64RawStage {
    // kind 1 (enc1)
    std::vector<uint8_t>  w1;    // [128][C] E4M3 codes (rows in inter(128))
    std::vector<uint16_t> b1;    // [C] FP16

    // kind 4 (enc0)
    std::array<std::vector<uint8_t>, 2>  ewd;  // [2][64][32] E4M3 codes (rows in inter(64))
    std::array<std::vector<uint16_t>, 2> ebd;  // [2][32] FP16
    std::array<std::vector<uint8_t>, 2>  ewu;  // [2][32][C] E4M3 codes (rows in inter(32))
    std::vector<uint16_t> ebu;                 // [C] FP16

    // kind 2 (decN_0)
    std::vector<uint8_t>  we;    // [CL][4*C] E4M3 codes (rows in inter(CL))
    std::vector<uint16_t> be;    // [4*C] FP16

    // attention (all stages)
    std::vector<std::vector<uint8_t>>  wqk;    // [NH][C][32] E4M3 codes (rows in inter(C))
    std::vector<std::vector<uint8_t>>  wv;     // [NH][C][32] E4M3 codes (rows in inter(C))
    std::vector<std::vector<uint8_t>>  wo;     // [NH][32][C] E4M3 codes (rows in inter(32))
    std::vector<std::vector<uint16_t>> bias;   // [NH][64][64] FP16 (natural [key][query])
    std::vector<uint16_t> bo;                  // [C] FP16

    // MLP (all stages)
    std::vector<std::vector<uint8_t>>  wd;     // [NB][C][32] E4M3 codes (rows in inter(C))
    std::vector<std::vector<uint16_t>> bd;     // [NB][32] FP16
    std::vector<std::vector<uint8_t>>  wu;     // [NB][32][C] E4M3 codes (rows in inter(32))
    std::vector<uint16_t> bu;                  // [C] FP16

    // merge_out (CM > 0: enc1..enc4)
    std::vector<uint8_t>  wm;    // [4*C][CM] E4M3 codes (rows in inter(4*C))
    std::vector<uint16_t> bm;    // [CM] FP16

    // guide head (kind != 2; zero-filled placeholder for dec0_1 to match rr2_pack.py offsets)
    std::vector<uint8_t>  wh;    // [C][16] E4M3 codes (rows in inter(C))
    std::vector<uint16_t> bh;    // [16] FP16
};

// Optional Phase 3-1 fold-fit data per C=32 stage (matches d4r engine/rr/rr2_fold_fit.py).
// Supported on-disk formats inside foldfit_dir:
//   1) <stage>.bin: magic "ONRFF01\0", u32 version=1, u32 nh, u32 c=32, u32 r=16,
//      f32 qk[nh*32*16], f32 bias[nh*64*64], f32 bo[32] (little-endian).
//   2) Unpacked NumPy .npy (v1.0/v2.0, C-order, <f4 or <f8):
//      <stage>_qk.npy (nh, 32, 16), <stage>_bias.npy (nh, 64, 64), <stage>_bo.npy (32,).
struct W64FoldFitStage {
    std::vector<float> qk;    // [NH * 32 * 16] (rows in inter(32), 16 rank columns)
    std::vector<float> bias;  // [NH * 64 * 64] (natural [key][query])
    std::vector<float> bo;    // [32]
};

struct W64StageBlob {
    std::vector<uint8_t> bytes;
    bool folded = false;          // true if QK16/VO or foldfit applied on this stage
    bool has_qk16 = false;        // true if QK16 (SVD or foldfit) applied on this stage
    bool has_vo_fold = false;     // true if VO folding applied on this stage
    bool has_foldfit = false;     // true if foldfit parameters replaced wqk/bias/bo
    bool has_enc0_merge = false;  // true on enc0 when W_ENC1_WM/W_ENC1_BM_F tail is appended
    bool paired = false;          // true if weight tiles are lane-interleaved (Spec 2B)
};

struct W64PackedWeights {
    std::array<W64StageBlob, kStageCount> stages;

    // Decoded per-stage residual/gate scalars (FP32). Note: RR preset F has no LN/RMSNorm
    // gain vectors; only these scalar multipliers exist. Wave64 FOLD=0 keeps exact E4M3 weights
    // and applies s1/s2 algebraically in FP32 accumulators (g1 = 1/s1, g2 = s1/s2).
    std::array<float, kStageCount> s0{};
    std::array<float, kStageCount> s1{};
    std::array<float, kStageCount> s2{};
    std::array<float, kStageCount> s3{};
    float head_k_scale = 8.0f;
    float head_k_tanh = 0.0f;
};

// Portable IEEE-754 conversions (no x86/Windows intrinsic dependency).
float    fp16_to_f32(uint16_t h);
double   fp16_to_f64(uint16_t h);
uint16_t f64_to_fp16(double x);
uint16_t f32_to_fp16(float x);

// Exact round-to-nearest-even satfinite E4M3FN conversion (clamps to +-448; NEVER emits 0x7f/0xff).
uint8_t f16_to_e4m3_satfinite(uint16_t h);
uint8_t f64_to_e4m3_satfinite(double x);
double  e4m3_to_f64(uint8_t code);

// Exact byte size of a packed stage blob (matches gpu/shaders/w64/stages/rr2_stage_*.h).
uint32_t expected_stage_weight_bytes(W64Stage stage, bool enc0_merge = false);

// Fail-closed loader for optional Phase 3-1 foldfit directory.
// Only inspects C=32 stages (enc0, dec0_0, dec0_1). Returns false with err on missing dir,
// malformed header, wrong shape/dtype, or any NaN/Inf value.
bool load_foldfit_dir(const std::string& dir,
                      std::array<std::optional<W64FoldFitStage>, kStageCount>& out,
                      std::string& err);

// Extract raw tensors for one stage from onr::Weights into d4r k-order/natural-col layout.
bool extract_w64_raw_stage(const onr::Weights& w,
                           W64Stage stage,
                           W64RawStage& out,
                           std::string& err);

// Pack a single raw stage into its Wave64 GPU weight blob.
// When enc0_merge is true on W64Stage::Enc0, enc1_for_merge must be non-null (W64Stage::Enc1).
bool pack_w64_raw_stage(W64Stage stage,
                        const W64RawStage& raw,
                        const W64PackOptions& opts,
                        const W64FoldFitStage* foldfit,
                        const W64RawStage* enc1_for_merge,
                        W64StageBlob& out,
                        std::string& err);

// Pack all 16 stages from onr::Weights into W64PackedWeights.
// Fail-closed: on error returns false, populates err, and leaves out untouched.
bool pack_w64_weights(const onr::Weights& w,
                      const W64PackOptions& opts,
                      W64PackedWeights& out,
                      std::string& err);

}  // namespace w64
}  // namespace onr
