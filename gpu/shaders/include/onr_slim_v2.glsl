// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Shared RDNA4 (gfx1201/gfx1200) FP8 WMMA primitives for v2 Deep 1-Pass stages:
//   - L2-1P (C=96,  3 heads x d_h=32, 4x4 ReLU^2, HID=144, Co=128, Cp=128) — both 2-win/wave & 1-win/wave
//   - L3-1P (C=128, 4 heads x d_h=32, 4x4 ReLU^2, HID=192, Co=160, Cp=160) — 1-win/wave
// Keeps shipping onr_slim.glsl (L1 slim C=64) 100% untouched.

#include "onr_slim.glsl"

// Canonical 256-byte-aligned weight offsets inside unified w_base buffers (must match engine.cpp).
// On gfx11 (SLIM_WEIGHT_BYTES=2), each canonical tensor starts at 2x its file offset.
// --- L2-1P Encoder (133,120 B) ---
#define OFF_L2E_W_QKV      (0u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_B_QKV      (27648u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_RPB        (28416u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_W_PROJ     (29952u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_B_PROJ     (39168u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_W_FC1      (39424u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_B_FC1      (67072u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_W_FC2      (67840u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_B_FC2      (81664u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_W_DFN      (81920u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_B_DFN      (83456u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_W_MRG_OUT  (83712u * SLIM_WEIGHT_BYTES)
#define OFF_L2E_B_MRG_OUT  (132864u * SLIM_WEIGHT_BYTES)

// --- L2-1P Decoder (133,632 B) ---
#define OFF_L2D_W_UP       (0u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_B_UP       (49152u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_W_QKV      (49920u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_B_QKV      (77568u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_RPB        (78336u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_W_PROJ     (79872u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_B_PROJ     (89088u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_W_FC1      (89344u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_B_FC1      (116992u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_W_FC2      (117760u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_B_FC2      (131584u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_W_DFN      (131840u * SLIM_WEIGHT_BYTES)
#define OFF_L2D_B_DFN      (133376u * SLIM_WEIGHT_BYTES)

// --- L3-1P Encoder (228,096 B) ---
#define OFF_L3E_W_QKV      (0u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_B_QKV      (49152u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_RPB        (49920u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_W_PROJ     (51968u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_B_PROJ     (68352u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_W_FC1      (68608u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_B_FC1      (117760u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_W_FC2      (118528u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_B_FC2      (143104u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_W_DFN      (143360u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_B_DFN      (145408u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_W_MRG_OUT  (145664u * SLIM_WEIGHT_BYTES)
#define OFF_L3E_B_MRG_OUT  (227584u * SLIM_WEIGHT_BYTES)

// --- L3-1P Decoder (228,608 B) ---
#define OFF_L3D_W_UP       (0u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_B_UP       (81920u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_W_QKV      (82944u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_B_QKV      (132096u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_RPB        (132864u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_W_PROJ     (134912u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_B_PROJ     (151296u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_W_FC1      (151552u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_B_FC1      (200704u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_W_FC2      (201472u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_B_FC2      (226048u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_W_DFN      (226304u * SLIM_WEIGHT_BYTES)
#define OFF_L3D_B_DFN      (228352u * SLIM_WEIGHT_BYTES)

// Helper: single-window 4x4 ReLU^2 score normalization -> QB8 attention weights (scale 32.0).
#define SLIM_V2_ATTN_SCORE_1W(st_, rpb_h_, asc_) { \
    const float inv_s32_ = 0.1767766952966369; \
    float asq_[8]; \
    [[unroll]] for (int e_ = 0; e_ < 8; ++e_) { \
        float sc_ = fma((st_)[e_], inv_s32_, float((rpb_h_)[e_])); \
        float ap_ = clamp(sc_, 0.0, 16.0); \
        asq_[e_] = ap_ * ap_; \
    } \
    float sh_ = ((asq_[0] + asq_[1]) + (asq_[2] + asq_[3])) + ((asq_[4] + asq_[5]) + (asq_[6] + asq_[7])); \
    float rsum_ = sh_ + subgroupShuffleXor(sh_, 16u); \
    float s32_ = 32.0 / (rsum_ + 1e-3); \
    [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
        vec2 v2_ = clamp(vec2(asq_[e_], asq_[e_ + 1]) * s32_, vec2(0.0), vec2(448.0)); \
        fe4m3vec2 q2_ = slim_qe4_pair32(v2_); \
        (asc_)[e_] = q2_.x; (asc_)[e_ + 1] = q2_.y; \
    } }

// ============================================================================
// L2-1P (C=96, 3 heads x d_h=32, HID=144) — 1-Window-Per-Wave (local_size_x=128)
// ============================================================================
#define SLIM_ATTN_4X4_C96_1W(x0_, x1_, x2_, x3_, x4_, x5_, w_qkv_, b_qkv_, rpb_, w_proj_, b_proj_) { \
    QC8 p0_ = slim_bias_col((b_proj_), 0u),  p1_ = slim_bias_col((b_proj_), 16u); \
    QC8 p2_ = slim_bias_col((b_proj_), 32u), p3_ = slim_bias_col((b_proj_), 48u); \
    QC8 p4_ = slim_bias_col((b_proj_), 64u), p5_ = slim_bias_col((b_proj_), 80u); \
    [[dont_unroll]] for (uint hd_ = 0u; hd_ < 3u; ++hd_) { \
        QB8 q0_, q1_; \
        { \
            QC8 fq0_ = slim_bias_col((b_qkv_), hd_ * 32u), fq1_ = slim_bias_col((b_qkv_), hd_ * 32u + 16u); \
            uint oq_ = hd_ * 32u * 96u; \
            QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 0u,  96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 0u,  96u, ROW); \
            MMA(fq0_, a0_, x0_) MMA(fq1_, a1_, x0_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 16u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 16u, 96u, ROW); \
            MMA(fq0_, a0_, x1_) MMA(fq1_, a1_, x1_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 32u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 32u, 96u, ROW); \
            MMA(fq0_, a0_, x2_) MMA(fq1_, a1_, x2_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 48u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 48u, 96u, ROW); \
            MMA(fq0_, a0_, x3_) MMA(fq1_, a1_, x3_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 64u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 64u, 96u, ROW); \
            MMA(fq0_, a0_, x4_) MMA(fq1_, a1_, x4_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 80u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 80u, 96u, ROW); \
            MMA(fq0_, a0_, x5_) MMA(fq1_, a1_, x5_) \
            SLIM_Q8_TO_B(q0_, fq0_) SLIM_Q8_TO_B(q1_, fq1_) \
        } \
        SLIM_A_ACT k0_, k1_; \
        { \
            QC8 fk0_ = slim_bias_col((b_qkv_), 96u + hd_ * 32u), fk1_ = slim_bias_col((b_qkv_), 96u + hd_ * 32u + 16u); \
            uint ok_ = (96u + hd_ * 32u) * 96u; \
            QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 0u,  96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 0u,  96u, ROW); \
            MMA(fk0_, a0_, x0_) MMA(fk1_, a1_, x0_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 16u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 16u, 96u, ROW); \
            MMA(fk0_, a0_, x1_) MMA(fk1_, a1_, x1_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 32u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 32u, 96u, ROW); \
            MMA(fk0_, a0_, x2_) MMA(fk1_, a1_, x2_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 48u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 48u, 96u, ROW); \
            MMA(fk0_, a0_, x3_) MMA(fk1_, a1_, x3_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 64u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 64u, 96u, ROW); \
            MMA(fk0_, a0_, x4_) MMA(fk1_, a1_, x4_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 80u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 80u, 96u, ROW); \
            MMA(fk0_, a0_, x5_) MMA(fk1_, a1_, x5_) \
            SLIM_Q8_TO_A(k0_, fk0_) SLIM_Q8_TO_A(k1_, fk1_) \
        } \
        QB8 asc_; \
        { \
            QC8 st_ = QC8(0.0); \
            SLIM_MM_BOTH(st_, k0_, q0_) SLIM_MM_BOTH(st_, k1_, q1_) \
            MH rpb_h_; \
            coopMatLoad(rpb_h_, F16Buf(rpb_).v, hd_ * 256u, 16u, COL); \
            SLIM_V2_ATTN_SCORE_1W(st_, rpb_h_, asc_) \
        } \
        SLIM_A_ACT v0_, v1_; \
        { \
            QC8 fv0_ = slim_bias_row((b_qkv_), 192u + hd_ * 32u), fv1_ = slim_bias_row((b_qkv_), 192u + hd_ * 32u + 16u); \
            uint ov_ = (192u + hd_ * 32u) * 96u; \
            SLIM_A_ACT xt_; SLIM_B_WEIGHT b0_, b1_; \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x0_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 0u,  96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 0u,  96u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x1_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 16u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 16u, 96u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x2_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 32u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 32u, 96u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x3_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 48u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 48u, 96u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x4_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 64u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 64u, 96u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x5_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 80u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 80u, 96u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            SLIM_Q8_TO_A(v0_, fv0_) SLIM_Q8_TO_A(v1_, fv1_) \
        } \
        QB8 oq0_, oq1_; \
        { \
            QC8 o0_ = QC8(0.0), o1_ = QC8(0.0); \
            SLIM_MM_BOTH(o0_, v0_, asc_) SLIM_MM_BOTH(o1_, v1_, asc_) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 r0_ = slim_qe4_pair32(vec2(o0_[i_], o0_[i_ + 1]) * (1.0 / 32.0)); \
                fe4m3vec2 r1_ = slim_qe4_pair32(vec2(o1_[i_], o1_[i_ + 1]) * (1.0 / 32.0)); \
                oq0_[i_] = r0_.x; oq0_[i_ + 1] = r0_.y; oq1_[i_] = r1_.x; oq1_[i_ + 1] = r1_.y; \
            } \
        } \
        { \
            QA8 wp0_, wp1_; \
            uint oh_ = hd_ * 32u; \
            coopMatLoad(wp0_, E4View(w_proj_).v, 0u  * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 0u  * 96u + oh_ + 16u, 96u, ROW); \
            MMA(p0_, wp0_, oq0_) MMA(p0_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 16u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 16u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(p1_, wp0_, oq0_) MMA(p1_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 32u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 32u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(p2_, wp0_, oq0_) MMA(p2_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 48u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 48u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(p3_, wp0_, oq0_) MMA(p3_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 64u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 64u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(p4_, wp0_, oq0_) MMA(p4_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 80u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 80u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(p5_, wp0_, oq0_) MMA(p5_, wp1_, oq1_) \
        } \
    } \
    SLIM_RESID_Q8((x0_), (x0_), p0_) SLIM_RESID_Q8((x1_), (x1_), p1_) \
    SLIM_RESID_Q8((x2_), (x2_), p2_) SLIM_RESID_Q8((x3_), (x3_), p3_) \
    SLIM_RESID_Q8((x4_), (x4_), p4_) SLIM_RESID_Q8((x5_), (x5_), p5_) }

#define SLIM_MLP_C96_1W(x0_, x1_, x2_, x3_, x4_, x5_, w_fc1_, b_fc1_, w_fc2_, b_fc2_) { \
    QC8 m0_ = slim_bias_col((b_fc2_), 0u),  m1_ = slim_bias_col((b_fc2_), 16u); \
    QC8 m2_ = slim_bias_col((b_fc2_), 32u), m3_ = slim_bias_col((b_fc2_), 48u); \
    QC8 m4_ = slim_bias_col((b_fc2_), 64u), m5_ = slim_bias_col((b_fc2_), 80u); \
    uint64_t wu_b_ = (w_fc1_); \
    uint64_t wv_b_ = (w_fc1_) + uint64_t(144u * 96u * SLIM_WEIGHT_BYTES); \
    uint64_t bu_b_ = (b_fc1_); \
    uint64_t bv_b_ = (b_fc1_) + uint64_t(144u * 2u); \
    [[dont_unroll]] for (uint j_ = 0u; j_ < 144u; j_ += 16u) { \
        QB8 g_; \
        { \
            QC8 u_ = slim_bias_col(bu_b_, j_); \
            QC8 v_ = slim_bias_col(bv_b_, j_); \
            QA8 wu_, wv_; \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 0u,  96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 0u,  96u, ROW); \
            MMA(u_, wu_, x0_) MMA(v_, wv_, x0_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 16u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 16u, 96u, ROW); \
            MMA(u_, wu_, x1_) MMA(v_, wv_, x1_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 32u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 32u, 96u, ROW); \
            MMA(u_, wu_, x2_) MMA(v_, wv_, x2_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 48u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 48u, 96u, ROW); \
            MMA(u_, wu_, x3_) MMA(v_, wv_, x3_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 64u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 64u, 96u, ROW); \
            MMA(u_, wu_, x4_) MMA(v_, wv_, x4_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 80u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 80u, 96u, ROW); \
            MMA(u_, wu_, x5_) MMA(v_, wv_, x5_) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                vec2 r_ = clamp(vec2(v_[i_], v_[i_ + 1]), vec2(0.0), vec2(16.0)); \
                fe4m3vec2 qg_ = slim_qe4_pair32(vec2(u_[i_], u_[i_ + 1]) * (r_ * r_)); \
                g_[i_] = qg_.x; g_[i_ + 1] = qg_.y; \
            } \
        } \
        { \
            QA8 w0_, w1_, w2_; \
            coopMatLoad(w0_, E4View(w_fc2_).v, 0u  * 144u + j_, 144u, ROW); \
            coopMatLoad(w1_, E4View(w_fc2_).v, 16u * 144u + j_, 144u, ROW); \
            coopMatLoad(w2_, E4View(w_fc2_).v, 32u * 144u + j_, 144u, ROW); \
            MMA(m0_, w0_, g_) MMA(m1_, w1_, g_) MMA(m2_, w2_, g_) \
            coopMatLoad(w0_, E4View(w_fc2_).v, 48u * 144u + j_, 144u, ROW); \
            coopMatLoad(w1_, E4View(w_fc2_).v, 64u * 144u + j_, 144u, ROW); \
            coopMatLoad(w2_, E4View(w_fc2_).v, 80u * 144u + j_, 144u, ROW); \
            MMA(m3_, w0_, g_) MMA(m4_, w1_, g_) MMA(m5_, w2_, g_) \
        } \
    } \
    SLIM_RESID_Q8((x0_), (x0_), m0_) SLIM_RESID_Q8((x1_), (x1_), m1_) \
    SLIM_RESID_Q8((x2_), (x2_), m2_) SLIM_RESID_Q8((x3_), (x3_), m3_) \
    SLIM_RESID_Q8((x4_), (x4_), m4_) SLIM_RESID_Q8((x5_), (x5_), m5_) }

// ============================================================================
// L2-1P (C=96, 3 heads x d_h=32, HID=144) — 2-Window-Per-Wave (local_size_x=64)
// ============================================================================
#define SLIM_ATTN_4X4_C96_2W(xa0_, xa1_, xa2_, xa3_, xa4_, xa5_, xb0_, xb1_, xb2_, xb3_, xb4_, xb5_, w_qkv_, b_qkv_, rpb_, w_proj_, b_proj_) { \
    QC8 pa0_ = slim_bias_col((b_proj_), 0u),  pa1_ = slim_bias_col((b_proj_), 16u); \
    QC8 pa2_ = slim_bias_col((b_proj_), 32u), pa3_ = slim_bias_col((b_proj_), 48u); \
    QC8 pa4_ = slim_bias_col((b_proj_), 64u), pa5_ = slim_bias_col((b_proj_), 80u); \
    QC8 pb0_ = pa0_, pb1_ = pa1_, pb2_ = pa2_, pb3_ = pa3_, pb4_ = pa4_, pb5_ = pa5_; \
    [[dont_unroll]] for (uint hd_ = 0u; hd_ < 3u; ++hd_) { \
        QB8 qa0_, qa1_, qb0_, qb1_; \
        { \
            QC8 fqa0_ = slim_bias_col((b_qkv_), hd_ * 32u), fqa1_ = slim_bias_col((b_qkv_), hd_ * 32u + 16u); \
            QC8 fqb0_ = fqa0_, fqb1_ = fqa1_; \
            uint oq_ = hd_ * 32u * 96u; \
            QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 0u,  96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 0u,  96u, ROW); \
            MMA(fqa0_, a0_, xa0_) MMA(fqb0_, a0_, xb0_) MMA(fqa1_, a1_, xa0_) MMA(fqb1_, a1_, xb0_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 16u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 16u, 96u, ROW); \
            MMA(fqa0_, a0_, xa1_) MMA(fqb0_, a0_, xb1_) MMA(fqa1_, a1_, xa1_) MMA(fqb1_, a1_, xb1_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 32u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 32u, 96u, ROW); \
            MMA(fqa0_, a0_, xa2_) MMA(fqb0_, a0_, xb2_) MMA(fqa1_, a1_, xa2_) MMA(fqb1_, a1_, xb2_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 48u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 48u, 96u, ROW); \
            MMA(fqa0_, a0_, xa3_) MMA(fqb0_, a0_, xb3_) MMA(fqa1_, a1_, xa3_) MMA(fqb1_, a1_, xb3_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 64u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 64u, 96u, ROW); \
            MMA(fqa0_, a0_, xa4_) MMA(fqb0_, a0_, xb4_) MMA(fqa1_, a1_, xa4_) MMA(fqb1_, a1_, xb4_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 80u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 96u + 80u, 96u, ROW); \
            MMA(fqa0_, a0_, xa5_) MMA(fqb0_, a0_, xb5_) MMA(fqa1_, a1_, xa5_) MMA(fqb1_, a1_, xb5_) \
            SLIM_Q8_TO_B(qa0_, fqa0_) SLIM_Q8_TO_B(qa1_, fqa1_) \
            SLIM_Q8_TO_B(qb0_, fqb0_) SLIM_Q8_TO_B(qb1_, fqb1_) \
        } \
        SLIM_A_ACT ka0_, ka1_, kb0_, kb1_; \
        { \
            QC8 fka0_ = slim_bias_col((b_qkv_), 96u + hd_ * 32u), fka1_ = slim_bias_col((b_qkv_), 96u + hd_ * 32u + 16u); \
            QC8 fkb0_ = fka0_, fkb1_ = fka1_; \
            uint ok_ = (96u + hd_ * 32u) * 96u; \
            QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 0u,  96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 0u,  96u, ROW); \
            MMA(fka0_, a0_, xa0_) MMA(fkb0_, a0_, xb0_) MMA(fka1_, a1_, xa0_) MMA(fkb1_, a1_, xb0_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 16u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 16u, 96u, ROW); \
            MMA(fka0_, a0_, xa1_) MMA(fkb0_, a0_, xb1_) MMA(fka1_, a1_, xa1_) MMA(fkb1_, a1_, xb1_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 32u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 32u, 96u, ROW); \
            MMA(fka0_, a0_, xa2_) MMA(fkb0_, a0_, xb2_) MMA(fka1_, a1_, xa2_) MMA(fkb1_, a1_, xb2_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 48u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 48u, 96u, ROW); \
            MMA(fka0_, a0_, xa3_) MMA(fkb0_, a0_, xb3_) MMA(fka1_, a1_, xa3_) MMA(fkb1_, a1_, xb3_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 64u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 64u, 96u, ROW); \
            MMA(fka0_, a0_, xa4_) MMA(fkb0_, a0_, xb4_) MMA(fka1_, a1_, xa4_) MMA(fkb1_, a1_, xb4_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 80u, 96u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 96u + 80u, 96u, ROW); \
            MMA(fka0_, a0_, xa5_) MMA(fkb0_, a0_, xb5_) MMA(fka1_, a1_, xa5_) MMA(fkb1_, a1_, xb5_) \
            SLIM_Q8_TO_A(ka0_, fka0_) SLIM_Q8_TO_A(ka1_, fka1_) \
            SLIM_Q8_TO_A(kb0_, fkb0_) SLIM_Q8_TO_A(kb1_, fkb1_) \
        } \
        QB8 asca_, ascb_; \
        { \
            QC8 sta_ = QC8(0.0), stb_ = QC8(0.0); \
            SLIM_MM_BOTH(sta_, ka0_, qa0_) SLIM_MM_BOTH(stb_, kb0_, qb0_) \
            SLIM_MM_BOTH(sta_, ka1_, qa1_) SLIM_MM_BOTH(stb_, kb1_, qb1_) \
            MH rpb_h_; \
            coopMatLoad(rpb_h_, F16Buf(rpb_).v, hd_ * 256u, 16u, COL); \
            SLIM_V2_ATTN_SCORE_1W(sta_, rpb_h_, asca_) \
            SLIM_V2_ATTN_SCORE_1W(stb_, rpb_h_, ascb_) \
        } \
        SLIM_A_ACT va0_, va1_, vb0_, vb1_; \
        { \
            QC8 fva0_ = slim_bias_row((b_qkv_), 192u + hd_ * 32u), fva1_ = slim_bias_row((b_qkv_), 192u + hd_ * 32u + 16u); \
            QC8 fvb0_ = fva0_, fvb1_ = fva1_; \
            uint ov_ = (192u + hd_ * 32u) * 96u; \
            SLIM_A_ACT xta_, xtb_; SLIM_B_WEIGHT b0_, b1_; \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa0_)[i_]; xtb_[i_] = (xb0_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 0u,  96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 0u,  96u, COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa1_)[i_]; xtb_[i_] = (xb1_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 16u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 16u, 96u, COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa2_)[i_]; xtb_[i_] = (xb2_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 32u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 32u, 96u, COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa3_)[i_]; xtb_[i_] = (xb3_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 48u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 48u, 96u, COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa4_)[i_]; xtb_[i_] = (xb4_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 64u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 64u, 96u, COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa5_)[i_]; xtb_[i_] = (xb5_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 80u, 96u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 96u + 80u, 96u, COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            SLIM_Q8_TO_A(va0_, fva0_) SLIM_Q8_TO_A(va1_, fva1_) \
            SLIM_Q8_TO_A(vb0_, fvb0_) SLIM_Q8_TO_A(vb1_, fvb1_) \
        } \
        QB8 oqa0_, oqa1_, oqb0_, oqb1_; \
        { \
            QC8 oa0_ = QC8(0.0), oa1_ = QC8(0.0), ob0_ = QC8(0.0), ob1_ = QC8(0.0); \
            SLIM_MM_BOTH(oa0_, va0_, asca_) SLIM_MM_BOTH(ob0_, vb0_, ascb_) \
            SLIM_MM_BOTH(oa1_, va1_, asca_) SLIM_MM_BOTH(ob1_, vb1_, ascb_) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 r0_ = slim_qe4_pair32(vec2(oa0_[i_], oa0_[i_ + 1]) * (1.0 / 32.0)); \
                fe4m3vec2 r1_ = slim_qe4_pair32(vec2(oa1_[i_], oa1_[i_ + 1]) * (1.0 / 32.0)); \
                oqa0_[i_] = r0_.x; oqa0_[i_ + 1] = r0_.y; oqa1_[i_] = r1_.x; oqa1_[i_ + 1] = r1_.y; \
                fe4m3vec2 s0_ = slim_qe4_pair32(vec2(ob0_[i_], ob0_[i_ + 1]) * (1.0 / 32.0)); \
                fe4m3vec2 s1_ = slim_qe4_pair32(vec2(ob1_[i_], ob1_[i_ + 1]) * (1.0 / 32.0)); \
                oqb0_[i_] = s0_.x; oqb0_[i_ + 1] = s0_.y; oqb1_[i_] = s1_.x; oqb1_[i_ + 1] = s1_.y; \
            } \
        } \
        { \
            QA8 wp0_, wp1_; \
            uint oh_ = hd_ * 32u; \
            coopMatLoad(wp0_, E4View(w_proj_).v, 0u  * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 0u  * 96u + oh_ + 16u, 96u, ROW); \
            MMA(pa0_, wp0_, oqa0_) MMA(pb0_, wp0_, oqb0_) MMA(pa0_, wp1_, oqa1_) MMA(pb0_, wp1_, oqb1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 16u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 16u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(pa1_, wp0_, oqa0_) MMA(pb1_, wp0_, oqb0_) MMA(pa1_, wp1_, oqa1_) MMA(pb1_, wp1_, oqb1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 32u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 32u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(pa2_, wp0_, oqa0_) MMA(pb2_, wp0_, oqb0_) MMA(pa2_, wp1_, oqa1_) MMA(pb2_, wp1_, oqb1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 48u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 48u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(pa3_, wp0_, oqa0_) MMA(pb3_, wp0_, oqb0_) MMA(pa3_, wp1_, oqa1_) MMA(pb3_, wp1_, oqb1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 64u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 64u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(pa4_, wp0_, oqa0_) MMA(pb4_, wp0_, oqb0_) MMA(pa4_, wp1_, oqa1_) MMA(pb4_, wp1_, oqb1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 80u * 96u + oh_, 96u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 80u * 96u + oh_ + 16u, 96u, ROW); \
            MMA(pa5_, wp0_, oqa0_) MMA(pb5_, wp0_, oqb0_) MMA(pa5_, wp1_, oqa1_) MMA(pb5_, wp1_, oqb1_) \
        } \
    } \
    SLIM_RESID_Q8((xa0_), (xa0_), pa0_) SLIM_RESID_Q8((xa1_), (xa1_), pa1_) \
    SLIM_RESID_Q8((xa2_), (xa2_), pa2_) SLIM_RESID_Q8((xa3_), (xa3_), pa3_) \
    SLIM_RESID_Q8((xa4_), (xa4_), pa4_) SLIM_RESID_Q8((xa5_), (xa5_), pa5_) \
    SLIM_RESID_Q8((xb0_), (xb0_), pb0_) SLIM_RESID_Q8((xb1_), (xb1_), pb1_) \
    SLIM_RESID_Q8((xb2_), (xb2_), pb2_) SLIM_RESID_Q8((xb3_), (xb3_), pb3_) \
    SLIM_RESID_Q8((xb4_), (xb4_), pb4_) SLIM_RESID_Q8((xb5_), (xb5_), pb5_) }

#define SLIM_MLP_C96_2W(xa0_, xa1_, xa2_, xa3_, xa4_, xa5_, xb0_, xb1_, xb2_, xb3_, xb4_, xb5_, w_fc1_, b_fc1_, w_fc2_, b_fc2_) { \
    QC8 ma0_ = slim_bias_col((b_fc2_), 0u),  ma1_ = slim_bias_col((b_fc2_), 16u); \
    QC8 ma2_ = slim_bias_col((b_fc2_), 32u), ma3_ = slim_bias_col((b_fc2_), 48u); \
    QC8 ma4_ = slim_bias_col((b_fc2_), 64u), ma5_ = slim_bias_col((b_fc2_), 80u); \
    QC8 mb0_ = ma0_, mb1_ = ma1_, mb2_ = ma2_, mb3_ = ma3_, mb4_ = ma4_, mb5_ = ma5_; \
    uint64_t wu_b_ = (w_fc1_); \
    uint64_t wv_b_ = (w_fc1_) + uint64_t(144u * 96u * SLIM_WEIGHT_BYTES); \
    uint64_t bu_b_ = (b_fc1_); \
    uint64_t bv_b_ = (b_fc1_) + uint64_t(144u * 2u); \
    [[dont_unroll]] for (uint j_ = 0u; j_ < 144u; j_ += 16u) { \
        QB8 ga_, gb_; \
        { \
            QC8 ua_ = slim_bias_col(bu_b_, j_), ub_ = ua_; \
            QC8 va_ = slim_bias_col(bv_b_, j_), vb_ = va_; \
            QA8 wu_, wv_; \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 0u,  96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 0u,  96u, ROW); \
            MMA(ua_, wu_, xa0_) MMA(ub_, wu_, xb0_) MMA(va_, wv_, xa0_) MMA(vb_, wv_, xb0_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 16u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 16u, 96u, ROW); \
            MMA(ua_, wu_, xa1_) MMA(ub_, wu_, xb1_) MMA(va_, wv_, xa1_) MMA(vb_, wv_, xb1_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 32u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 32u, 96u, ROW); \
            MMA(ua_, wu_, xa2_) MMA(ub_, wu_, xb2_) MMA(va_, wv_, xa2_) MMA(vb_, wv_, xb2_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 48u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 48u, 96u, ROW); \
            MMA(ua_, wu_, xa3_) MMA(ub_, wu_, xb3_) MMA(va_, wv_, xa3_) MMA(vb_, wv_, xb3_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 64u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 64u, 96u, ROW); \
            MMA(ua_, wu_, xa4_) MMA(ub_, wu_, xb4_) MMA(va_, wv_, xa4_) MMA(vb_, wv_, xb4_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 96u + 80u, 96u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 96u + 80u, 96u, ROW); \
            MMA(ua_, wu_, xa5_) MMA(ub_, wu_, xb5_) MMA(va_, wv_, xa5_) MMA(vb_, wv_, xb5_) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                vec2 ra_ = clamp(vec2(va_[i_], va_[i_ + 1]), vec2(0.0), vec2(16.0)); \
                fe4m3vec2 qga_ = slim_qe4_pair32(vec2(ua_[i_], ua_[i_ + 1]) * (ra_ * ra_)); \
                ga_[i_] = qga_.x; ga_[i_ + 1] = qga_.y; \
                vec2 rb_ = clamp(vec2(vb_[i_], vb_[i_ + 1]), vec2(0.0), vec2(16.0)); \
                fe4m3vec2 qgb_ = slim_qe4_pair32(vec2(ub_[i_], ub_[i_ + 1]) * (rb_ * rb_)); \
                gb_[i_] = qgb_.x; gb_[i_ + 1] = qgb_.y; \
            } \
        } \
        { \
            QA8 w0_, w1_; \
            coopMatLoad(w0_, E4View(w_fc2_).v, 0u  * 144u + j_, 144u, ROW); coopMatLoad(w1_, E4View(w_fc2_).v, 16u * 144u + j_, 144u, ROW); \
            MMA(ma0_, w0_, ga_) MMA(mb0_, w0_, gb_) MMA(ma1_, w1_, ga_) MMA(mb1_, w1_, gb_) \
            coopMatLoad(w0_, E4View(w_fc2_).v, 32u * 144u + j_, 144u, ROW); coopMatLoad(w1_, E4View(w_fc2_).v, 48u * 144u + j_, 144u, ROW); \
            MMA(ma2_, w0_, ga_) MMA(mb2_, w0_, gb_) MMA(ma3_, w1_, ga_) MMA(mb3_, w1_, gb_) \
            coopMatLoad(w0_, E4View(w_fc2_).v, 64u * 144u + j_, 144u, ROW); coopMatLoad(w1_, E4View(w_fc2_).v, 80u * 144u + j_, 144u, ROW); \
            MMA(ma4_, w0_, ga_) MMA(mb4_, w0_, gb_) MMA(ma5_, w1_, ga_) MMA(mb5_, w1_, gb_) \
        } \
    } \
    SLIM_RESID_Q8((xa0_), (xa0_), ma0_) SLIM_RESID_Q8((xa1_), (xa1_), ma1_) \
    SLIM_RESID_Q8((xa2_), (xa2_), ma2_) SLIM_RESID_Q8((xa3_), (xa3_), ma3_) \
    SLIM_RESID_Q8((xa4_), (xa4_), ma4_) SLIM_RESID_Q8((xa5_), (xa5_), ma5_) \
    SLIM_RESID_Q8((xb0_), (xb0_), mb0_) SLIM_RESID_Q8((xb1_), (xb1_), mb1_) \
    SLIM_RESID_Q8((xb2_), (xb2_), mb2_) SLIM_RESID_Q8((xb3_), (xb3_), mb3_) \
    SLIM_RESID_Q8((xb4_), (xb4_), mb4_) SLIM_RESID_Q8((xb5_), (xb5_), mb5_) }

// ============================================================================
// L3-1P (C=128, 4 heads x d_h=32, HID=192) — 1-Window-Per-Wave (local_size_x=128)
// ============================================================================
#define SLIM_ATTN_4X4_C128_1W(x0_, x1_, x2_, x3_, x4_, x5_, x6_, x7_, w_qkv_, b_qkv_, rpb_, w_proj_, b_proj_) { \
    QC8 p0_ = slim_bias_col((b_proj_), 0u),  p1_ = slim_bias_col((b_proj_), 16u); \
    QC8 p2_ = slim_bias_col((b_proj_), 32u), p3_ = slim_bias_col((b_proj_), 48u); \
    QC8 p4_ = slim_bias_col((b_proj_), 64u), p5_ = slim_bias_col((b_proj_), 80u); \
    QC8 p6_ = slim_bias_col((b_proj_), 96u), p7_ = slim_bias_col((b_proj_), 112u); \
    [[dont_unroll]] for (uint hd_ = 0u; hd_ < 4u; ++hd_) { \
        QB8 q0_, q1_; \
        { \
            QC8 fq0_ = slim_bias_col((b_qkv_), hd_ * 32u), fq1_ = slim_bias_col((b_qkv_), hd_ * 32u + 16u); \
            uint oq_ = hd_ * 32u * 128u; \
            QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 0u,   128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 0u,   128u, ROW); \
            MMA(fq0_, a0_, x0_) MMA(fq1_, a1_, x0_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 16u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 16u,  128u, ROW); \
            MMA(fq0_, a0_, x1_) MMA(fq1_, a1_, x1_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 32u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 32u,  128u, ROW); \
            MMA(fq0_, a0_, x2_) MMA(fq1_, a1_, x2_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 48u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 48u,  128u, ROW); \
            MMA(fq0_, a0_, x3_) MMA(fq1_, a1_, x3_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 64u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 64u,  128u, ROW); \
            MMA(fq0_, a0_, x4_) MMA(fq1_, a1_, x4_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 80u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 80u,  128u, ROW); \
            MMA(fq0_, a0_, x5_) MMA(fq1_, a1_, x5_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 96u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 96u,  128u, ROW); \
            MMA(fq0_, a0_, x6_) MMA(fq1_, a1_, x6_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + 112u, 128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 128u + 112u, 128u, ROW); \
            MMA(fq0_, a0_, x7_) MMA(fq1_, a1_, x7_) \
            SLIM_Q8_TO_B(q0_, fq0_) SLIM_Q8_TO_B(q1_, fq1_) \
        } \
        SLIM_A_ACT k0_, k1_; \
        { \
            QC8 fk0_ = slim_bias_col((b_qkv_), 128u + hd_ * 32u), fk1_ = slim_bias_col((b_qkv_), 128u + hd_ * 32u + 16u); \
            uint ok_ = (128u + hd_ * 32u) * 128u; \
            QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 0u,   128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 0u,   128u, ROW); \
            MMA(fk0_, a0_, x0_) MMA(fk1_, a1_, x0_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 16u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 16u,  128u, ROW); \
            MMA(fk0_, a0_, x1_) MMA(fk1_, a1_, x1_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 32u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 32u,  128u, ROW); \
            MMA(fk0_, a0_, x2_) MMA(fk1_, a1_, x2_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 48u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 48u,  128u, ROW); \
            MMA(fk0_, a0_, x3_) MMA(fk1_, a1_, x3_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 64u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 64u,  128u, ROW); \
            MMA(fk0_, a0_, x4_) MMA(fk1_, a1_, x4_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 80u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 80u,  128u, ROW); \
            MMA(fk0_, a0_, x5_) MMA(fk1_, a1_, x5_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 96u,  128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 96u,  128u, ROW); \
            MMA(fk0_, a0_, x6_) MMA(fk1_, a1_, x6_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + 112u, 128u, ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 128u + 112u, 128u, ROW); \
            MMA(fk0_, a0_, x7_) MMA(fk1_, a1_, x7_) \
            SLIM_Q8_TO_A(k0_, fk0_) SLIM_Q8_TO_A(k1_, fk1_) \
        } \
        QB8 asc_; \
        { \
            QC8 st_ = QC8(0.0); \
            SLIM_MM_BOTH(st_, k0_, q0_) SLIM_MM_BOTH(st_, k1_, q1_) \
            MH rpb_h_; \
            coopMatLoad(rpb_h_, F16Buf(rpb_).v, hd_ * 256u, 16u, COL); \
            SLIM_V2_ATTN_SCORE_1W(st_, rpb_h_, asc_) \
        } \
        SLIM_A_ACT v0_, v1_; \
        { \
            QC8 fv0_ = slim_bias_row((b_qkv_), 256u + hd_ * 32u), fv1_ = slim_bias_row((b_qkv_), 256u + hd_ * 32u + 16u); \
            uint ov_ = (256u + hd_ * 32u) * 128u; \
            SLIM_A_ACT xt_; SLIM_B_WEIGHT b0_, b1_; \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x0_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 0u,   128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 0u,   128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x1_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 16u,  128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 16u,  128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x2_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 32u,  128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 32u,  128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x3_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 48u,  128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 48u,  128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x4_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 64u,  128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 64u,  128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x5_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 80u,  128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 80u,  128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x6_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 96u,  128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 96u,  128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) xt_[i_] = (x7_)[i_]; \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + 112u, 128u, COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 128u + 112u, 128u, COL); \
            SLIM_MM_LEFT(fv0_, xt_, b0_) SLIM_MM_LEFT(fv1_, xt_, b1_) \
            SLIM_Q8_TO_A(v0_, fv0_) SLIM_Q8_TO_A(v1_, fv1_) \
        } \
        QB8 oq0_, oq1_; \
        { \
            QC8 o0_ = QC8(0.0), o1_ = QC8(0.0); \
            SLIM_MM_BOTH(o0_, v0_, asc_) SLIM_MM_BOTH(o1_, v1_, asc_) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 r0_ = slim_qe4_pair32(vec2(o0_[i_], o0_[i_ + 1]) * (1.0 / 32.0)); \
                fe4m3vec2 r1_ = slim_qe4_pair32(vec2(o1_[i_], o1_[i_ + 1]) * (1.0 / 32.0)); \
                oq0_[i_] = r0_.x; oq0_[i_ + 1] = r0_.y; oq1_[i_] = r1_.x; oq1_[i_ + 1] = r1_.y; \
            } \
        } \
        { \
            QA8 wp0_, wp1_; \
            uint oh_ = hd_ * 32u; \
            coopMatLoad(wp0_, E4View(w_proj_).v, 0u   * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 0u   * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p0_, wp0_, oq0_) MMA(p0_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 16u  * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 16u  * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p1_, wp0_, oq0_) MMA(p1_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 32u  * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 32u  * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p2_, wp0_, oq0_) MMA(p2_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 48u  * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 48u  * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p3_, wp0_, oq0_) MMA(p3_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 64u  * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 64u  * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p4_, wp0_, oq0_) MMA(p4_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 80u  * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 80u  * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p5_, wp0_, oq0_) MMA(p5_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 96u  * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 96u  * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p6_, wp0_, oq0_) MMA(p6_, wp1_, oq1_) \
            coopMatLoad(wp0_, E4View(w_proj_).v, 112u * 128u + oh_, 128u, ROW); coopMatLoad(wp1_, E4View(w_proj_).v, 112u * 128u + oh_ + 16u, 128u, ROW); \
            MMA(p7_, wp0_, oq0_) MMA(p7_, wp1_, oq1_) \
        } \
    } \
    SLIM_RESID_Q8((x0_), (x0_), p0_) SLIM_RESID_Q8((x1_), (x1_), p1_) \
    SLIM_RESID_Q8((x2_), (x2_), p2_) SLIM_RESID_Q8((x3_), (x3_), p3_) \
    SLIM_RESID_Q8((x4_), (x4_), p4_) SLIM_RESID_Q8((x5_), (x5_), p5_) \
    SLIM_RESID_Q8((x6_), (x6_), p6_) SLIM_RESID_Q8((x7_), (x7_), p7_) }

#define SLIM_MLP_C128_1W(x0_, x1_, x2_, x3_, x4_, x5_, x6_, x7_, w_fc1_, b_fc1_, w_fc2_, b_fc2_) { \
    QC8 m0_ = slim_bias_col((b_fc2_), 0u),  m1_ = slim_bias_col((b_fc2_), 16u); \
    QC8 m2_ = slim_bias_col((b_fc2_), 32u), m3_ = slim_bias_col((b_fc2_), 48u); \
    QC8 m4_ = slim_bias_col((b_fc2_), 64u), m5_ = slim_bias_col((b_fc2_), 80u); \
    QC8 m6_ = slim_bias_col((b_fc2_), 96u), m7_ = slim_bias_col((b_fc2_), 112u); \
    uint64_t wu_b_ = (w_fc1_); \
    uint64_t wv_b_ = (w_fc1_) + uint64_t(192u * 128u * SLIM_WEIGHT_BYTES); \
    uint64_t bu_b_ = (b_fc1_); \
    uint64_t bv_b_ = (b_fc1_) + uint64_t(192u * 2u); \
    [[dont_unroll]] for (uint j_ = 0u; j_ < 192u; j_ += 16u) { \
        QB8 g_; \
        { \
            QC8 u_ = slim_bias_col(bu_b_, j_); \
            QC8 v_ = slim_bias_col(bv_b_, j_); \
            QA8 wu_, wv_; \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 0u,   128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 0u,   128u, ROW); \
            MMA(u_, wu_, x0_) MMA(v_, wv_, x0_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 16u,  128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 16u,  128u, ROW); \
            MMA(u_, wu_, x1_) MMA(v_, wv_, x1_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 32u,  128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 32u,  128u, ROW); \
            MMA(u_, wu_, x2_) MMA(v_, wv_, x2_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 48u,  128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 48u,  128u, ROW); \
            MMA(u_, wu_, x3_) MMA(v_, wv_, x3_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 64u,  128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 64u,  128u, ROW); \
            MMA(u_, wu_, x4_) MMA(v_, wv_, x4_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 80u,  128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 80u,  128u, ROW); \
            MMA(u_, wu_, x5_) MMA(v_, wv_, x5_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 96u,  128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 96u,  128u, ROW); \
            MMA(u_, wu_, x6_) MMA(v_, wv_, x6_) \
            coopMatLoad(wu_, E4View(wu_b_).v, j_ * 128u + 112u, 128u, ROW); coopMatLoad(wv_, E4View(wv_b_).v, j_ * 128u + 112u, 128u, ROW); \
            MMA(u_, wu_, x7_) MMA(v_, wv_, x7_) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                vec2 r_ = clamp(vec2(v_[i_], v_[i_ + 1]), vec2(0.0), vec2(16.0)); \
                fe4m3vec2 qg_ = slim_qe4_pair32(vec2(u_[i_], u_[i_ + 1]) * (r_ * r_)); \
                g_[i_] = qg_.x; g_[i_ + 1] = qg_.y; \
            } \
        } \
        { \
            QA8 w0_, w1_, w2_, w3_; \
            coopMatLoad(w0_, E4View(w_fc2_).v, 0u   * 192u + j_, 192u, ROW); \
            coopMatLoad(w1_, E4View(w_fc2_).v, 16u  * 192u + j_, 192u, ROW); \
            coopMatLoad(w2_, E4View(w_fc2_).v, 32u  * 192u + j_, 192u, ROW); \
            coopMatLoad(w3_, E4View(w_fc2_).v, 48u  * 192u + j_, 192u, ROW); \
            MMA(m0_, w0_, g_) MMA(m1_, w1_, g_) MMA(m2_, w2_, g_) MMA(m3_, w3_, g_) \
            coopMatLoad(w0_, E4View(w_fc2_).v, 64u  * 192u + j_, 192u, ROW); \
            coopMatLoad(w1_, E4View(w_fc2_).v, 80u  * 192u + j_, 192u, ROW); \
            coopMatLoad(w2_, E4View(w_fc2_).v, 96u  * 192u + j_, 192u, ROW); \
            coopMatLoad(w3_, E4View(w_fc2_).v, 112u * 192u + j_, 192u, ROW); \
            MMA(m4_, w0_, g_) MMA(m5_, w1_, g_) MMA(m6_, w2_, g_) MMA(m7_, w3_, g_) \
        } \
    } \
    SLIM_RESID_Q8((x0_), (x0_), m0_) SLIM_RESID_Q8((x1_), (x1_), m1_) \
    SLIM_RESID_Q8((x2_), (x2_), m2_) SLIM_RESID_Q8((x3_), (x3_), m3_) \
    SLIM_RESID_Q8((x4_), (x4_), m4_) SLIM_RESID_Q8((x5_), (x5_), m5_) \
    SLIM_RESID_Q8((x6_), (x6_), m6_) SLIM_RESID_Q8((x7_), (x7_), m7_) }
