// SPDX-License-Identifier: MIT
// Shared RDNA4 (gfx1201/gfx1200) FP8 WMMA primitives for L1 slim (C=64).
// All E4M3 tensors use native OpenRR planar-32 OCP E4M3FN layout (LT_E8RAW).
// All linear weights are row-major OCP E4M3FN [N][K]; linear biases FP16 [N];
// RPB is FP16 [2][16][16].

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_shader_subgroup_extended_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#if !ONR_GFX11
#extension GL_EXT_float_e4m3 : require
#endif
#extension GL_EXT_shared_memory_block : require

#if ONR_GFX11
#include "onr_slim_gfx11.glsl"
#else
#define QA8 coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define QB8 coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define SLIM_A_ACT QA8
#define SLIM_B_WEIGHT QB8
#define SLIM_WEIGHT_BYTES 1u
#define SLIM_ROWS(x)
#define SLIM_MM_BOTH MMA
#define SLIM_MM_LEFT MMA
#define QC8 coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MH  coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor

#define MMA(acc, a, b) acc = coopMatMulAdd(a, b, acc);
#endif
#if !ONR_GFX11
#define SLIM_WT16 1
#define SLIM_K(k) ((k) * 16u)
#define SLIM_LD(cols) 16u
#else
#define SLIM_WT16 0
#define SLIM_K(k) (k)
#define SLIM_LD(cols) (cols)
#endif
#define WG_SYNC() controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease)
#define WG_SYNC_BUF() controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared, gl_SemanticsAcquireRelease)

#if !ONR_GFX11
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer E4View { floate4m3_t v[]; };
#endif
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer U32x4View { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer U32x4RO { uvec4 v[]; };

#if SLIM_WT16
#define SLIM_UNPACK8(dst_, u0_, u1_) { \
    u8vec4 c0_ = unpack8(u0_), c1_ = unpack8(u1_); \
    (dst_)[0] = uintBitsToFloate4m3EXT(c0_.x); (dst_)[1] = uintBitsToFloate4m3EXT(c0_.y); \
    (dst_)[2] = uintBitsToFloate4m3EXT(c0_.z); (dst_)[3] = uintBitsToFloate4m3EXT(c0_.w); \
    (dst_)[4] = uintBitsToFloate4m3EXT(c1_.x); (dst_)[5] = uintBitsToFloate4m3EXT(c1_.y); \
    (dst_)[6] = uintBitsToFloate4m3EXT(c1_.z); (dst_)[7] = uintBitsToFloate4m3EXT(c1_.w); }
#define SLIM_LOAD_PAIR(base_addr_, byte_off_, a_, b_) { \
    uvec4 p_ = U32x4RO(uint64_t(base_addr_) + uint64_t(byte_off_) + uint64_t(gl_SubgroupInvocationID * 16u)).v[0]; \
    SLIM_UNPACK8(a_, p_.x, p_.y) SLIM_UNPACK8(b_, p_.z, p_.w) }
#define SLIM_LOAD_PAIR_ROW(base_addr_, r_, k_, cols_, a_, b_) \
    SLIM_LOAD_PAIR((base_addr_), (r_) * (cols_) + (k_) * 16u, (a_), (b_))
#define SLIM_LOAD_PAIR_FC2(base_addr_, r_, j_, rows_, cols_, a_, b_) \
    SLIM_LOAD_PAIR((base_addr_), (j_) * (rows_) + (r_) * 16u, (a_), (b_))
#else
#define SLIM_LOAD_PAIR_ROW(base_addr_, r_, k_, cols_, a_, b_) \
    coopMatLoad((a_), E4View(base_addr_).v, (r_) * (cols_) + (k_), (cols_), ROW); \
    coopMatLoad((b_), E4View(base_addr_).v, (r_) * (cols_) + (k_) + 16u, (cols_), ROW);
#define SLIM_LOAD_PAIR_FC2(base_addr_, r_, j_, rows_, cols_, a_, b_) \
    coopMatLoad((a_), E4View(base_addr_).v, (r_) * (cols_) + (j_), (cols_), ROW); \
    coopMatLoad((b_), E4View(base_addr_).v, ((r_) + 16u) * (cols_) + (j_), (cols_), ROW);
#endif

#if !ONR_GFX11
// Mode-4 hardware-saturating paired fp32 -> OCP e4m3fn converter (v_cvt_pk_fp8_f32).
// Explicit clamp(-448, 448) guarantees +/-Inf saturates to +/-448 instead of NaN.
fe4m3vec2 slim_qe4_pair32(vec2 x) {
    vec2 c = clamp(x, vec2(-448.0), vec2(448.0));
    fe4m3vec2 r;
    saturatedConvertEXT(r, mix(c, vec2(uintBitsToFloat(0x7FC00000u)),
                               equal(abs(c), vec2(uintBitsToFloat(0x7F800000u)))));
    return r;
}

#endif
uint slim_qe4_pack2(fe4m3vec2 a, fe4m3vec2 b) {
    return pack32(u8vec4(floate4m3BitsToUintEXT(a.x), floate4m3BitsToUintEXT(a.y),
                         floate4m3BitsToUintEXT(b.x), floate4m3BitsToUintEXT(b.y)));
}

// Non-repeating mirror reflection (mirror_i) matching onr_block.glsl:504 & probe_h21_arme.py.
int slim_reflect(int i, int n) {
    i = abs(i);
    return min(i, 2 * n - 2 - i);
}

// uvec4 index (16-byte unit) into native planar-32 tensor for pixel p, plane pl (0..C/32-1), half hh (0..1).
uint slim_plane_u4(ivec2 p, uint pl, uint hh, ivec2 sz) {
    return (pl * uint(sz.x * sz.y) + uint(p.y * sz.x + p.x)) * 2u + hh;
}

QC8 slim_bias_col(uint64_t b_addr, uint n0) {
    MH h;
    coopMatLoad(h, F16Buf(b_addr).v, n0, 0u, COL);
    return QC8(h);
}

QC8 slim_bias_row(uint64_t b_addr, uint n0) {
    MH h;
    coopMatLoad(h, F16Buf(b_addr).v, n0, 0u, ROW);
    return QC8(h);
}

// Unpack 16-byte planar-32 half-record (OCP E4M3FN) into two QB8 tiles (ya = tile 2*pl, yb = tile 2*pl+1).
#if !ONR_GFX11
#define SLIM_UNPACK_PLANE(ya, yb, w_) { \
    u16vec2 p0_ = unpack16((w_)[0]), p1_ = unpack16((w_)[1]), \
            p2_ = unpack16((w_)[2]), p3_ = unpack16((w_)[3]); \
    u8vec4 a0_ = unpack8(pack32(u16vec2(p0_.x, p1_.x))), a1_ = unpack8(pack32(u16vec2(p2_.x, p3_.x))); \
    u8vec4 b0_ = unpack8(pack32(u16vec2(p0_.y, p1_.y))), b1_ = unpack8(pack32(u16vec2(p2_.y, p3_.y))); \
    (ya)[0] = uintBitsToFloate4m3EXT(a0_.x); (ya)[1] = uintBitsToFloate4m3EXT(a0_.y); \
    (ya)[2] = uintBitsToFloate4m3EXT(a0_.z); (ya)[3] = uintBitsToFloate4m3EXT(a0_.w); \
    (ya)[4] = uintBitsToFloate4m3EXT(a1_.x); (ya)[5] = uintBitsToFloate4m3EXT(a1_.y); \
    (ya)[6] = uintBitsToFloate4m3EXT(a1_.z); (ya)[7] = uintBitsToFloate4m3EXT(a1_.w); \
    (yb)[0] = uintBitsToFloate4m3EXT(b0_.x); (yb)[1] = uintBitsToFloate4m3EXT(b0_.y); \
    (yb)[2] = uintBitsToFloate4m3EXT(b0_.z); (yb)[3] = uintBitsToFloate4m3EXT(b0_.w); \
    (yb)[4] = uintBitsToFloate4m3EXT(b1_.x); (yb)[5] = uintBitsToFloate4m3EXT(b1_.y); \
    (yb)[6] = uintBitsToFloate4m3EXT(b1_.z); (yb)[7] = uintBitsToFloate4m3EXT(b1_.w); }

#endif
#define SLIM_PACK_PLANE_F32(w_, qa_, qb_) { \
    [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        (w_)[k_] = slim_qe4_pack2(slim_qe4_pair32(vec2((qa_)[2 * k_], (qa_)[2 * k_ + 1])), \
                                  slim_qe4_pair32(vec2((qb_)[2 * k_], (qb_)[2 * k_ + 1]))); } }

#if !ONR_GFX11
#define SLIM_PACK_PLANE_B8(w_, ba_, bb_) { \
    [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        (w_)[k_] = pack32(u8vec4(floate4m3BitsToUintEXT((ba_)[2 * k_]), floate4m3BitsToUintEXT((ba_)[2 * k_ + 1]), \
                                 floate4m3BitsToUintEXT((bb_)[2 * k_]), floate4m3BitsToUintEXT((bb_)[2 * k_ + 1]))); } }

#endif
#define SLIM_Q8_TO_B(qb_, qc_) { \
    [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
        fe4m3vec2 q_ = slim_qe4_pair32(vec2((qc_)[i_], (qc_)[i_ + 1])); \
        (qb_)[i_] = q_.x; (qb_)[i_ + 1] = q_.y; } }

#define SLIM_Q8_TO_A(qa_, qc_) { \
    [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
        fe4m3vec2 q_ = slim_qe4_pair32(vec2((qc_)[i_], (qc_)[i_ + 1])); \
        (qa_)[i_] = q_.x; (qa_)[i_ + 1] = q_.y; } }

// Residual x_out = e4m3(clamp(x_q + 0.5 * branch, -448, 448)) directly from QB8 x_q and QC8 branch.
#define SLIM_RESID_Q8(out_b_, x_b_, br_c_) { \
    [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
        vec2 x2_ = vec2(fe4m3vec2((x_b_)[i_], (x_b_)[i_ + 1])); \
        vec2 y2_ = fma(vec2((br_c_)[i_], (br_c_)[i_ + 1]), vec2(0.5), x2_); \
        fe4m3vec2 q2_ = slim_qe4_pair32(y2_); \
        (out_b_)[i_] = q2_.x; (out_b_)[i_ + 1] = q2_.y; } }

// Native OpenRR sigmoid16 (LT_HM=1: hardware 1/(e+1) -> fp16, matching onr_block_w2.glsl:507-508 & 660).
float16_t slim_sigmoid16_f32(float d) {
    precise float e = exp2(d * uintBitsToFloat(0xbfb8aa3bu));
    return float16_t(1.0 / (e + 1.0));
}

// Native OpenRR bilinear 2x upsample of rgba16f DFN below (onr_block.glsl:619-635, LT_HM=1).
f16vec3 slim_upsample_below_dfn(uint64_t below_addr, ivec2 p, ivec2 lo_size) {
    ivec2 a = max((p - 1) >> 1, ivec2(0));
    ivec2 b = min(a + 1, lo_size - 1);
    f16vec2 f = f16vec2(p.x == 0 ? 0.0hf : ((p.x & 1) != 0 ? 0.25hf : 0.75hf),
                        p.y == 0 ? 0.0hf : ((p.y & 1) != 0 ? 0.25hf : 0.75hf));
    f16vec2 g = f16vec2(1.0hf) - f;
    uint ra = uint(a.y * lo_size.x), rb = uint(b.y * lo_size.x);
    f16vec3 p00 = AT32(F16x4Buf, below_addr, ra + uint(a.x), 8u).v[0].xyz;
    f16vec3 p01 = AT32(F16x4Buf, below_addr, ra + uint(b.x), 8u).v[0].xyz;
    f16vec3 p10 = AT32(F16x4Buf, below_addr, rb + uint(a.x), 8u).v[0].xyz;
    f16vec3 p11 = AT32(F16x4Buf, below_addr, rb + uint(b.x), 8u).v[0].xyz;
    precise f16vec3 m00 = p00 * g.x, m01 = p01 * f.x, m01y = m01 * g.y;
    precise f16vec3 acc = fma(m00, f16vec3(g.y), m01y);
    precise f16vec3 m10 = p10 * g.x;
    acc = fma(m10, f16vec3(f.y), acc);
    precise f16vec3 m11 = p11 * f.x;
    precise f16vec3 o = fma(m11, f16vec3(f.y), acc);
    return o;
}

// Zero-WMMA Decoder weighted-sum fusion:
// t = up_half + sk * s_skip_f16 (FP32); if DEC_LF: t = t + lf_half * 0.5 (FP32); h = e4m3(clamp(t, -448, 448)).
#define SLIM_DEC_FUSE_TILE_NOLF(up_b_, sk_b_, s_skip_f_, out_b_) { \
    [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
        vec2 u2_ = vec2(fe4m3vec2((up_b_)[i_], (up_b_)[i_ + 1])); \
        vec2 s2_ = vec2(fe4m3vec2((sk_b_)[i_], (sk_b_)[i_ + 1])); \
        precise vec2 t2_ = u2_ + s2_ * vec2(s_skip_f_); \
        fe4m3vec2 q2_ = slim_qe4_pair32(t2_); \
        (out_b_)[i_] = q2_.x; (out_b_)[i_ + 1] = q2_.y; \
    } }

// Bilinear 2x upsample from readonly L0/L1-cached planar-16 FP16 lf_ctx using precomputed offsets & weights.
// Caller computes once per pixel:
//   ivec2 a = max((p - 1) >> 1, ivec2(0)), b = min(a + 1, lo_sz - 1);
//   uint r0 = uint(a.y * lo_sz.x), r1 = uint(b.y * lo_sz.x);
//   uint o00 = (r0 + uint(a.x)) * 2u + hh, o01 = (r0 + uint(b.x)) * 2u + hh;
//   uint o10 = (r1 + uint(a.x)) * 2u + hh, o11 = (r1 + uint(b.x)) * 2u + hh;
//   uint pstep = uint(lo_sz.x * lo_sz.y) * 2u;
//   f16vec2 f = ..., g = 1.0hf - f;
// Zero LDS, zero barrier, zero redundant coord math across tiles n=0..3!
#define SLIM_ADD_LF16_RO_PRE_F8(lf_addr_, o00_, o01_, o10_, o11_, pstep_, f_, g_, n_, acc_) { \
    U32x4RO lfv_ = U32x4RO(lf_addr_); \
    uint base_n_ = (n_) * (pstep_); \
    uvec4 w00_ = lfv_.v[base_n_ + (o00_)]; \
    uvec4 w01_ = lfv_.v[base_n_ + (o01_)]; \
    uvec4 w10_ = lfv_.v[base_n_ + (o10_)]; \
    uvec4 w11_ = lfv_.v[base_n_ + (o11_)]; \
    [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        f16vec2 p00_ = unpackFloat2x16(w00_[k_]), p01_ = unpackFloat2x16(w01_[k_]); \
        f16vec2 p10_ = unpackFloat2x16(w10_[k_]), p11_ = unpackFloat2x16(w11_[k_]); \
        precise f16vec2 m_ = fma(p00_ * (g_).x, f16vec2((g_).y), (p01_ * (f_).x) * (g_).y); \
        m_ = fma(p10_ * (g_).x, f16vec2((f_).y), m_); \
        precise f16vec2 lf_ = fma(p11_ * (f_).x, f16vec2((f_).y), m_); \
        precise float a0_ = (acc_)[2 * k_]     + float(lf_.x) * 0.5; \
        precise float a1_ = (acc_)[2 * k_ + 1] + float(lf_.y) * 0.5; \
        (acc_)[2 * k_]     = a0_; \
        (acc_)[2 * k_ + 1] = a1_; \
    } }

#if defined(ONR_GFX11) && ONR_GFX11 && defined(DEC_LF) && DEC_LF
#error "DEC_LF is not supported on ONR_GFX11 (SLIM_DEC_FUSE_TILE_LF_RO_PRE assumes linear row order)"
#endif

#define SLIM_DEC_FUSE_TILE_LF_RO_PRE(up_b_, sk_b_, s_skip_f_, lf_addr_, o00_, o01_, o10_, o11_, pstep_, f_, g_, n_, out_b_) { \
    float acc_[8]; \
    [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
        vec2 u2_ = vec2(fe4m3vec2((up_b_)[i_], (up_b_)[i_ + 1])); \
        vec2 s2_ = vec2(fe4m3vec2((sk_b_)[i_], (sk_b_)[i_ + 1])); \
        precise vec2 t2_ = u2_ + s2_ * vec2(s_skip_f_); \
        acc_[i_] = t2_.x; acc_[i_ + 1] = t2_.y; \
    } \
    SLIM_ADD_LF16_RO_PRE_F8((lf_addr_), (o00_), (o01_), (o10_), (o11_), (pstep_), (f_), (g_), (n_), acc_) \
    [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
        fe4m3vec2 q2_ = slim_qe4_pair32(vec2(acc_[i_], acc_[i_ + 1])); \
        (out_b_)[i_] = q2_.x; (out_b_)[i_ + 1] = q2_.y; \
    } }

#ifdef SLIM_SHQK
#define SLIM_ATTN_4X4_2T_LOAD_K(xa0_, xa1_, xa2_, xa3_, xb0_, xb1_, xb2_, xb3_, w_qkv_, b_qkv_, hd_, qa0_, qa1_, qb0_, qb1_, ka0_, ka1_, kb0_, kb1_) \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { \
        (ka0_)[i_] = (qa0_)[i_]; (ka1_)[i_] = (qa1_)[i_]; \
        (kb0_)[i_] = (qb0_)[i_]; (kb1_)[i_] = (qb1_)[i_]; \
    }
#else
#define SLIM_ATTN_4X4_2T_LOAD_K(xa0_, xa1_, xa2_, xa3_, xb0_, xb1_, xb2_, xb3_, w_qkv_, b_qkv_, hd_, qa0_, qa1_, qb0_, qb1_, ka0_, ka1_, kb0_, kb1_) \
    { \
        QC8 fka0_ = slim_bias_col((b_qkv_), 64u + (hd_) * 32u), fka1_ = slim_bias_col((b_qkv_), 64u + (hd_) * 32u + 16u); \
        QC8 fkb0_ = fka0_, fkb1_ = fka1_; \
        uint ok_ = (64u + (hd_) * 32u) * 64u; \
        QA8 a0_, a1_; \
        coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + SLIM_K(0u),  SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 64u + SLIM_K(0u),  SLIM_LD(64u), ROW); \
        MMA(fka0_, a0_, xa0_) MMA(fkb0_, a0_, xb0_) MMA(fka1_, a1_, xa0_) MMA(fkb1_, a1_, xb0_) \
        coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + SLIM_K(16u), SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 64u + SLIM_K(16u), SLIM_LD(64u), ROW); \
        MMA(fka0_, a0_, xa1_) MMA(fkb0_, a0_, xb1_) MMA(fka1_, a1_, xa1_) MMA(fkb1_, a1_, xb1_) \
        coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + SLIM_K(32u), SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 64u + SLIM_K(32u), SLIM_LD(64u), ROW); \
        MMA(fka0_, a0_, xa2_) MMA(fkb0_, a0_, xb2_) MMA(fka1_, a1_, xa2_) MMA(fkb1_, a1_, xb2_) \
        coopMatLoad(a0_, E4View(w_qkv_).v, ok_ + SLIM_K(48u), SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, ok_ + 16u * 64u + SLIM_K(48u), SLIM_LD(64u), ROW); \
        MMA(fka0_, a0_, xa3_) MMA(fkb0_, a0_, xb3_) MMA(fka1_, a1_, xa3_) MMA(fkb1_, a1_, xb3_) \
        SLIM_Q8_TO_A((ka0_), fka0_) SLIM_Q8_TO_A((ka1_), fka1_) \
        SLIM_Q8_TO_A((kb0_), fkb0_) SLIM_Q8_TO_A((kb1_), fkb1_) \
    }
#endif

// 2-Window-Per-Wave 4x4 ReLU^2 Attention (32 tokens = 2 independent 4x4 windows in 1 Wave32, 0 LDS, 0 barriers).
// Shares every W_qkv / RPB / W_proj weight load across both windows (a & b) -> -50% weight loads, 2x WMMA latency hiding.
#define SLIM_ATTN_4X4_2T(xa0_, xa1_, xa2_, xa3_, xb0_, xb1_, xb2_, xb3_, w_qkv_, b_qkv_, rpb_, w_proj_, b_proj_, xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_) { \
    QC8 pa0_ = slim_bias_col((b_proj_), 0u),  pa1_ = slim_bias_col((b_proj_), 16u); \
    QC8 pa2_ = slim_bias_col((b_proj_), 32u), pa3_ = slim_bias_col((b_proj_), 48u); \
    QC8 pb0_ = pa0_, pb1_ = pa1_, pb2_ = pa2_, pb3_ = pa3_; \
    [[dont_unroll]] for (uint hd_ = 0u; hd_ < 2u; ++hd_) { \
        QB8 qa0_, qa1_, qb0_, qb1_; \
        { \
            QC8 fqa0_ = slim_bias_col((b_qkv_), hd_ * 32u), fqa1_ = slim_bias_col((b_qkv_), hd_ * 32u + 16u); \
            QC8 fqb0_ = fqa0_, fqb1_ = fqa1_; \
            uint oq_ = hd_ * 32u * 64u; \
            QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + SLIM_K(0u),  SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 64u + SLIM_K(0u),  SLIM_LD(64u), ROW); \
            MMA(fqa0_, a0_, xa0_) MMA(fqb0_, a0_, xb0_) MMA(fqa1_, a1_, xa0_) MMA(fqb1_, a1_, xb0_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + SLIM_K(16u), SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 64u + SLIM_K(16u), SLIM_LD(64u), ROW); \
            MMA(fqa0_, a0_, xa1_) MMA(fqb0_, a0_, xb1_) MMA(fqa1_, a1_, xa1_) MMA(fqb1_, a1_, xb1_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + SLIM_K(32u), SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 64u + SLIM_K(32u), SLIM_LD(64u), ROW); \
            MMA(fqa0_, a0_, xa2_) MMA(fqb0_, a0_, xb2_) MMA(fqa1_, a1_, xa2_) MMA(fqb1_, a1_, xb2_) \
            coopMatLoad(a0_, E4View(w_qkv_).v, oq_ + SLIM_K(48u), SLIM_LD(64u), ROW); coopMatLoad(a1_, E4View(w_qkv_).v, oq_ + 16u * 64u + SLIM_K(48u), SLIM_LD(64u), ROW); \
            MMA(fqa0_, a0_, xa3_) MMA(fqb0_, a0_, xb3_) MMA(fqa1_, a1_, xa3_) MMA(fqb1_, a1_, xb3_) \
            SLIM_Q8_TO_B(qa0_, fqa0_) SLIM_Q8_TO_B(qa1_, fqa1_) \
            SLIM_Q8_TO_B(qb0_, fqb0_) SLIM_Q8_TO_B(qb1_, fqb1_) \
        } \
        SLIM_A_ACT ka0_, ka1_, kb0_, kb1_; \
        SLIM_ATTN_4X4_2T_LOAD_K(xa0_, xa1_, xa2_, xa3_, xb0_, xb1_, xb2_, xb3_, w_qkv_, b_qkv_, hd_, qa0_, qa1_, qb0_, qb1_, ka0_, ka1_, kb0_, kb1_) \
        QB8 asca_, ascb_; \
        { \
            QC8 sta_ = QC8(0.0), stb_ = QC8(0.0); \
            SLIM_MM_BOTH(sta_, ka0_, qa0_) SLIM_MM_BOTH(stb_, kb0_, qb0_) \
            SLIM_MM_BOTH(sta_, ka1_, qa1_) SLIM_MM_BOTH(stb_, kb1_, qb1_) \
            MH rpb_h_; \
            coopMatLoad(rpb_h_, F16Buf(rpb_).v, hd_ * 256u, 16u, COL); \
            const float inv_s32_ = 0.1767766952966369; \
            { \
                float asq_[8]; \
                [[unroll]] for (int e_ = 0; e_ < 8; ++e_) { \
                    float sc_ = fma(sta_[e_], inv_s32_, float(rpb_h_[e_])); \
                    float ap_ = clamp(sc_, 0.0, 16.0); \
                    asq_[e_] = ap_ * ap_; \
                } \
                float sh_ = ((asq_[0] + asq_[1]) + (asq_[2] + asq_[3])) + ((asq_[4] + asq_[5]) + (asq_[6] + asq_[7])); \
                float rsum_ = sh_ + subgroupShuffleXor(sh_, 16u); \
                float s32_ = 32.0 / (rsum_ + 1e-3); \
                [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
                    vec2 v2_ = clamp(vec2(asq_[e_], asq_[e_ + 1]) * s32_, vec2(0.0), vec2(448.0)); \
                    fe4m3vec2 q2_ = slim_qe4_pair32(v2_); \
                    asca_[e_] = q2_.x; asca_[e_ + 1] = q2_.y; \
                } \
            } \
            { \
                float asq_[8]; \
                [[unroll]] for (int e_ = 0; e_ < 8; ++e_) { \
                    float sc_ = fma(stb_[e_], inv_s32_, float(rpb_h_[e_])); \
                    float ap_ = clamp(sc_, 0.0, 16.0); \
                    asq_[e_] = ap_ * ap_; \
                } \
                float sh_ = ((asq_[0] + asq_[1]) + (asq_[2] + asq_[3])) + ((asq_[4] + asq_[5]) + (asq_[6] + asq_[7])); \
                float rsum_ = sh_ + subgroupShuffleXor(sh_, 16u); \
                float s32_ = 32.0 / (rsum_ + 1e-3); \
                [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
                    vec2 v2_ = clamp(vec2(asq_[e_], asq_[e_ + 1]) * s32_, vec2(0.0), vec2(448.0)); \
                    fe4m3vec2 q2_ = slim_qe4_pair32(v2_); \
                    ascb_[e_] = q2_.x; ascb_[e_ + 1] = q2_.y; \
                } \
            } \
        } \
        SLIM_A_ACT va0_, va1_, vb0_, vb1_; \
        { \
            QC8 fva0_ = slim_bias_row((b_qkv_), 128u + hd_ * 32u), fva1_ = slim_bias_row((b_qkv_), 128u + hd_ * 32u + 16u); \
            QC8 fvb0_ = fva0_, fvb1_ = fva1_; \
            uint ov_ = (128u + hd_ * 32u) * 64u; \
            SLIM_A_ACT xta_, xtb_; SLIM_B_WEIGHT b0_, b1_; \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa0_)[i_]; xtb_[i_] = (xb0_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + SLIM_K(0u),  SLIM_LD(64u), COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 64u + SLIM_K(0u),  SLIM_LD(64u), COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa1_)[i_]; xtb_[i_] = (xb1_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + SLIM_K(16u), SLIM_LD(64u), COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 64u + SLIM_K(16u), SLIM_LD(64u), COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa2_)[i_]; xtb_[i_] = (xb2_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + SLIM_K(32u), SLIM_LD(64u), COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 64u + SLIM_K(32u), SLIM_LD(64u), COL); \
            SLIM_MM_LEFT(fva0_, xta_, b0_) SLIM_MM_LEFT(fvb0_, xtb_, b0_) SLIM_MM_LEFT(fva1_, xta_, b1_) SLIM_MM_LEFT(fvb1_, xtb_, b1_) \
            [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xta_[i_] = (xa3_)[i_]; xtb_[i_] = (xb3_)[i_]; } \
            coopMatLoad(b0_, E4View(w_qkv_).v, ov_ + SLIM_K(48u), SLIM_LD(64u), COL); coopMatLoad(b1_, E4View(w_qkv_).v, ov_ + 16u * 64u + SLIM_K(48u), SLIM_LD(64u), COL); \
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
            SLIM_LOAD_PAIR_ROW(w_proj_, 0u,  oh_, 64u, wp0_, wp1_) \
            MMA(pa0_, wp0_, oqa0_) MMA(pb0_, wp0_, oqb0_) MMA(pa0_, wp1_, oqa1_) MMA(pb0_, wp1_, oqb1_) \
            SLIM_LOAD_PAIR_ROW(w_proj_, 16u, oh_, 64u, wp0_, wp1_) \
            MMA(pa1_, wp0_, oqa0_) MMA(pb1_, wp0_, oqb0_) MMA(pa1_, wp1_, oqa1_) MMA(pb1_, wp1_, oqb1_) \
            SLIM_LOAD_PAIR_ROW(w_proj_, 32u, oh_, 64u, wp0_, wp1_) \
            MMA(pa2_, wp0_, oqa0_) MMA(pb2_, wp0_, oqb0_) MMA(pa2_, wp1_, oqa1_) MMA(pb2_, wp1_, oqb1_) \
            SLIM_LOAD_PAIR_ROW(w_proj_, 48u, oh_, 64u, wp0_, wp1_) \
            MMA(pa3_, wp0_, oqa0_) MMA(pb3_, wp0_, oqb0_) MMA(pa3_, wp1_, oqa1_) MMA(pb3_, wp1_, oqb1_) \
        } \
    } \
    SLIM_RESID_Q8((xma0_), (xa0_), pa0_) SLIM_RESID_Q8((xma1_), (xa1_), pa1_) \
    SLIM_RESID_Q8((xma2_), (xa2_), pa2_) SLIM_RESID_Q8((xma3_), (xa3_), pa3_) \
    SLIM_RESID_Q8((xmb0_), (xb0_), pb0_) SLIM_RESID_Q8((xmb1_), (xb1_), pb1_) \
    SLIM_RESID_Q8((xmb2_), (xb2_), pb2_) SLIM_RESID_Q8((xmb3_), (xb3_), pb3_) }

// 2-Tile-Per-Wave L1 slim Pointwise 1x1 ReLU^2 Gated-MLP (32 tokens = 2 x 4x4 tiles in 1 Wave32, HID in {96, 128}).
// Both u and v read in-register x_mid (no DW3x3); shares every W_u / W_v / W_fc2 load across tiles a & b.
#define SLIM_1P_MLP_2T_SLICE(wu_b_, wv_b_, bu_b_, bv_b_, w_fc2_, HID_C_, j_, xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, ma0_, ma1_, ma2_, ma3_, mb0_, mb1_, mb2_, mb3_) { \
    QB8 ga_, gb_; \
    { \
        QC8 ua_ = slim_bias_col((bu_b_), (j_)), ub_ = ua_; \
        QC8 va_ = slim_bias_col((bv_b_), (j_)), vb_ = va_; \
        QA8 w0_, w1_; \
        SLIM_LOAD_PAIR_ROW(wu_b_, (j_), 0u,  64u, w0_, w1_) \
        MMA(ua_, w0_, xma0_) MMA(ub_, w0_, xmb0_) MMA(ua_, w1_, xma1_) MMA(ub_, w1_, xmb1_) \
        SLIM_LOAD_PAIR_ROW(wv_b_, (j_), 0u,  64u, w0_, w1_) \
        MMA(va_, w0_, xma0_) MMA(vb_, w0_, xmb0_) MMA(va_, w1_, xma1_) MMA(vb_, w1_, xmb1_) \
        SLIM_LOAD_PAIR_ROW(wu_b_, (j_), 32u, 64u, w0_, w1_) \
        MMA(ua_, w0_, xma2_) MMA(ub_, w0_, xmb2_) MMA(ua_, w1_, xma3_) MMA(ub_, w1_, xmb3_) \
        SLIM_LOAD_PAIR_ROW(wv_b_, (j_), 32u, 64u, w0_, w1_) \
        MMA(va_, w0_, xma2_) MMA(vb_, w0_, xmb2_) MMA(va_, w1_, xma3_) MMA(vb_, w1_, xmb3_) \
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
        QA8 w0_, w1_, w2_, w3_; \
        SLIM_LOAD_PAIR_FC2((w_fc2_), 0u,  (j_), 64u, (HID_C_), w0_, w1_) \
        SLIM_LOAD_PAIR_FC2((w_fc2_), 32u, (j_), 64u, (HID_C_), w2_, w3_) \
        MMA(ma0_, w0_, ga_) MMA(mb0_, w0_, gb_) \
        MMA(ma1_, w1_, ga_) MMA(mb1_, w1_, gb_) \
        MMA(ma2_, w2_, ga_) MMA(mb2_, w2_, gb_) \
        MMA(ma3_, w3_, ga_) MMA(mb3_, w3_, gb_) \
    } }

#define SLIM_1P_MLP_2T_LOOP(HID_C_, xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, w_fc1_, b_fc1_, w_fc2_, ma0_, ma1_, ma2_, ma3_, mb0_, mb1_, mb2_, mb3_) { \
    uint64_t wu_b_ = (w_fc1_); \
    uint64_t wv_b_ = (w_fc1_) + uint64_t((HID_C_) * 64u * SLIM_WEIGHT_BYTES); \
    uint64_t bu_b_ = (b_fc1_); \
    uint64_t bv_b_ = (b_fc1_) + uint64_t((HID_C_) * 2u); \
    [[dont_unroll]] for (uint j_ = 0u; j_ < (HID_C_); j_ += 16u) { \
        SLIM_1P_MLP_2T_SLICE(wu_b_, wv_b_, bu_b_, bv_b_, (w_fc2_), (HID_C_), j_, xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, ma0_, ma1_, ma2_, ma3_, mb0_, mb1_, mb2_, mb3_) \
    } }

#define SLIM_1P_MLP_2T(xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, w_fc1_, b_fc1_, w_fc2_, b_fc2_, hid_, yoa0_, yoa1_, yoa2_, yoa3_, yob0_, yob1_, yob2_, yob3_) { \
    QC8 ma0_ = slim_bias_col((b_fc2_), 0u),  ma1_ = slim_bias_col((b_fc2_), 16u); \
    QC8 ma2_ = slim_bias_col((b_fc2_), 32u), ma3_ = slim_bias_col((b_fc2_), 48u); \
    QC8 mb0_ = ma0_, mb1_ = ma1_, mb2_ = ma2_, mb3_ = ma3_; \
    if ((hid_) == 96u) { \
        SLIM_1P_MLP_2T_LOOP(96u,  xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, w_fc1_, b_fc1_, w_fc2_, ma0_, ma1_, ma2_, ma3_, mb0_, mb1_, mb2_, mb3_) \
    } else { \
        SLIM_1P_MLP_2T_LOOP(128u, xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, w_fc1_, b_fc1_, w_fc2_, ma0_, ma1_, ma2_, ma3_, mb0_, mb1_, mb2_, mb3_) \
    } \
    SLIM_RESID_Q8((yoa0_), (xma0_), ma0_) SLIM_RESID_Q8((yoa1_), (xma1_), ma1_) \
    SLIM_RESID_Q8((yoa2_), (xma2_), ma2_) SLIM_RESID_Q8((yoa3_), (xma3_), ma3_) \
    SLIM_RESID_Q8((yob0_), (xmb0_), mb0_) SLIM_RESID_Q8((yob1_), (xmb1_), mb1_) \
    SLIM_RESID_Q8((yob2_), (xmb2_), mb2_) SLIM_RESID_Q8((yob3_), (xmb3_), mb3_) }

#define SLIM_1P_MLP_2T_FIXED(HID_C_, xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, w_fc1_, b_fc1_, w_fc2_, b_fc2_, yoa0_, yoa1_, yoa2_, yoa3_, yob0_, yob1_, yob2_, yob3_) { \
    QC8 ma0_ = slim_bias_col((b_fc2_), 0u),  ma1_ = slim_bias_col((b_fc2_), 16u); \
    QC8 ma2_ = slim_bias_col((b_fc2_), 32u), ma3_ = slim_bias_col((b_fc2_), 48u); \
    QC8 mb0_ = ma0_, mb1_ = ma1_, mb2_ = ma2_, mb3_ = ma3_; \
    SLIM_1P_MLP_2T_LOOP((HID_C_), xma0_, xma1_, xma2_, xma3_, xmb0_, xmb1_, xmb2_, xmb3_, w_fc1_, b_fc1_, w_fc2_, ma0_, ma1_, ma2_, ma3_, mb0_, mb1_, mb2_, mb3_) \
    SLIM_RESID_Q8((yoa0_), (xma0_), ma0_) SLIM_RESID_Q8((yoa1_), (xma1_), ma1_) \
    SLIM_RESID_Q8((yoa2_), (xma2_), ma2_) SLIM_RESID_Q8((yoa3_), (xma3_), ma3_) \
    SLIM_RESID_Q8((yob0_), (xmb0_), mb0_) SLIM_RESID_Q8((yob1_), (xmb1_), mb1_) \
    SLIM_RESID_Q8((yob2_), (xmb2_), mb2_) SLIM_RESID_Q8((yob3_), (xmb3_), mb3_) }
