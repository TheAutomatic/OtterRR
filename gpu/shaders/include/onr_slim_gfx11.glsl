// SPDX-License-Identifier: MIT
// gfx11 L1: keep activations in native accumulator order until the planar I/O.
// Weight matrices are expanded once on the host; bias and RPB stay binary16.
#define MH coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define QC8 coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define QA8 coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define SLIM_B_WEIGHT coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define SLIM_A_ACT MH
#define QB8 MH
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
#define E4View F16Buf
#define SLIM_WEIGHT_BYTES 2u
#include "onr_frag.glsl"
#define MMA(acc,a,b) { SLIM_B_WEIGHT rhs_; CPB(rhs_,b) acc = coopMatMulAdd(a,rhs_,acc); }
#define SLIM_MM_LEFT(acc,a,b) { QA8 lhs_; CPA(lhs_,a) acc = coopMatMulAdd(lhs_,b,acc); }
#define SLIM_MM_BOTH(acc,a,b) { QA8 lhs_; CPA(lhs_,a) MMA(acc,lhs_,b) }

// Reorder fp32 before lane-divergent output predicates, never inside them.
#define SLIM_ROWS(x) { QC8 src_ = x; \
    [[unroll]] for(int j_=0;j_<4;++j_){ \
        float lo_ = src_[j_], hi_ = src_[4+j_]; \
        float peer_ = subgroupShuffleXor(FRAG_HI ? lo_ : hi_,16u); \
        x[2*j_] = FRAG_HI ? peer_ : lo_; x[2*j_+1] = FRAG_HI ? hi_ : peer_; } }

// The stock gfx11 enc0, enc2, dec2 and dec0 use legacy planar bytes.
float16_t slim_legacy_in(uint b) {
    return uint16BitsToFloat16(uint16_t(((b & 128u)<<8) | (0x2000u + ((b & 127u)<<7))));
}
uint8_t slim_legacy_out(float16_t v) {
    uint b = uint(float16BitsToUint16(v));
    return uint8_t(((b>>8)&128u) | ((clamp((b&32767u)+64u,8192u,24320u)-8192u)>>7));
}
#define fe4m3vec2 f16vec2
#define floate4m3BitsToUintEXT slim_legacy_out
// Clamp intermediate products to OCP E4M3FN dynamic range in native fp16.
// Exact 8-bit conversion still happens at planar memory boundaries (slim_legacy_out).
f16vec2 slim_qe4_pair32(vec2 x) {
    return f16vec2(clamp(x, vec2(-448.0), vec2(448.0)));
}
#define SLIM_UNPACK_PLANE(ya,yb,words_) { float16_t aa_[8], bb_[8]; \
    [[unroll]] for(int j_=0;j_<4;++j_){ u8vec4 v_=unpack8((words_)[j_]); \
        aa_[2*j_]=slim_legacy_in(v_.x); aa_[2*j_+1]=slim_legacy_in(v_.y); \
        bb_[2*j_]=slim_legacy_in(v_.z); bb_[2*j_+1]=slim_legacy_in(v_.w); } \
    PUTH(ya,aa_) PUTH(yb,bb_) }
#define SLIM_PACK_PLANE_B8(w,a,b) { ROWS8(aa_,a) ROWS8(bb_,b) \
    [[unroll]] for(int j_=0;j_<4;++j_){ \
        (w)[j_]=pack32(u8vec4(slim_legacy_out(aa_[2*j_]),slim_legacy_out(aa_[2*j_+1]), \
                              slim_legacy_out(bb_[2*j_]),slim_legacy_out(bb_[2*j_+1]))); } }
