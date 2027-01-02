// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/rr/rr2_x.comp and engine/d3d12/rr2_x.hlsl
// (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Single-Wave64 cooperative-matrix block kernel for C=64, C=96, and C=128 stages
// (KIND 0..3: enc1, enc2, dec2_0, dec2_1, dec1_0, dec1_1, plus C=128 enc3/dec3_0/dec3_1).
// Wrapper .comp files must start with `#version 460`, include `stages/rr2_stage_<name>.h`,
// define optional feature flags, and then `#include "rr2_x.glsl"`.
//
// Compile-time switches:
//   RR2_LEAN (default 1)  : FP32 dual-issue VALU (w64_math.glsl ACT_OPS=3), fused residuals
//   W64_FLOW              : 2D 3x3 window flow64 sync (gl_ScopeQueueFamily Acquire/Release)
//   W64_FAR               : skip far attention key tiles (|qv - kt| >= W64_FAR_DIST, default 3)
//   W64_PREMERGED         : enc1 reads pre-merged 64-ch tokens emitted by w64_enc0_merge
//   GRP                   : MLP slice group size (auto-selected per stage if omitted)

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_float_e4m3 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_GOOGLE_include_directive : require

#include "w64_common.glsl"

#ifndef NE
#define NE 4
#endif

#ifndef RR2_LEAN
#define RR2_LEAN 1
#endif

#if RR2_LEAN
#ifndef ACT_OPS
#if defined(W64_A16) && W64_A16
#define ACT_OPS 4
#else
#define ACT_OPS 3
#endif
#endif
#include "w64_math.glsl"
#else
#ifndef ACT_SCALE
#define ACT_SCALE 1.0
#endif
#endif

#if KIND > 3 || (C != 64 && C != 96 && C != 128)
#error rr2_x.glsl: expected KIND 0..3 and C in {64, 96, 128}
#endif
#if defined(W64_PREMERGED) && KIND != 1
#error rr2_x.glsl: W64_PREMERGED requires KIND == 1 (enc1)
#endif
#if defined(W64_NONCOH_EP0_READ) && W64_NONCOH_EP0_READ
#if KIND == 3 && LEVEL == 2
#error rr2_x.glsl: W64_NONCOH_EP0_READ is forbidden on dec2_1_fl (Ep0 under 0x2ffe pre-dec1_0 barrier)
#elif !(defined(W64_FLOW) && W64_FLOW) || !((KIND == 2 && LEVEL == 1) || (KIND == 3 && LEVEL == 1))
#error rr2_x.glsl: W64_NONCOH_EP0_READ requires Ep1 flow stage (dec1_0_fl or dec1_1_fl)
#endif
#endif

// Cross-epoch Ep0 -> Ep1 non-coherent read views (strictly behind pre-dec1_0 global barrier):
//   dec2_1_fl (KIND=3, LEVEL=2): Ep0 (no prior barrier under 0x2ffe) — all reads stay coherent
//   dec1_0_fl (KIND=2, LEVEL=1): skip_off (enc1.out, Ep0); in_off (dec2_1.out) stays coherent
//   dec1_1_fl (KIND=3, LEVEL=1): gskip_off (enc1.gout, Ep0); in_off (dec1_0.out) & gin_off (dec2_1.gout) stay coherent
#define W64_IN_E4V4   W64ArenaE4V4
#define W64_GIN_U32X2 W64ArenaU32x2
#if defined(W64_NONCOH_EP0_READ) && W64_NONCOH_EP0_READ && KIND == 2 && LEVEL == 1
#define W64_SKIP_U32 W64ArenaU32NC
#else
#define W64_SKIP_U32 W64ArenaU32
#endif
#if defined(W64_NONCOH_EP0_READ) && W64_NONCOH_EP0_READ && KIND == 3 && LEVEL == 1
#define W64_GENC_U32X2 W64ArenaU32x2NC
#else
#define W64_GENC_U32X2 W64ArenaU32x2
#endif

layout(local_size_x = 64) in;

W64_PUSH_CONSTANTS;

#ifdef W64_FLOW
#define FLOW_W int(W64_PRM(W64_P_EX))
#define FLOW_H int(W64_PRM(W64_P_EY))
#include "flow64.glsl"
#endif

const uint MT = uint(C) / 16u;
const uint HEAD = W_WQK1 - W_WQK0;
const uint HEADX = W_WVT1 - W_WVT0;
const uint BRANCH = W_WD1 - W_WD0;

#ifndef GRP
#if defined(W64_A16) && W64_A16 && C == 96
#define GRP 1
#elif C <= 64 || (RR2_LEAN && C <= 96)
#define GRP 4
#elif C == 128
#define GRP 1
#else
#define GRP 2
#endif
#endif

#ifdef W64_FAR
#ifndef W64_FAR_DIST
#define W64_FAR_DIST 3u
#endif
#define W64_FAR_KEPT(q, k) ((q) + uint(W64_FAR_DIST) > (k) && (k) + uint(W64_FAR_DIST) > (q))
#else
#define W64_FAR_KEPT(q, k) true
#endif

#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define A8 coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define B8 coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#if defined(W64_A16) && W64_A16
#define W64_MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define W64_MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#else
#define W64_MA A8
#define W64_MB B8
#endif
#define FOR(i, n) [[unroll]] for (uint i = 0u; i < uint(n); ++i)
#define EL(i) [[unroll]] for (int i = 0; i < 4; ++i)
#define K32(acc, a0, b0, a1, b1) { (acc) = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); }

// Hardware-saturating FP8 conversion uses w64_qe4_pair32() from w64_common.glsl.

uint16_t RR_ZERO16;
uint col, cb;

#include "rr2_win.glsl"

// gfx12 lane's word in a 16x16 weight tile; SGPR64 base + compile-time offset so ACO folds to saddr + imm.
// Spec 2B paired loaders: 8B uvec2 (W64W8V2) / 16B uvec4 (W64W8V4), 0-instruction bitcast unpack.
#define RW (4u * col + (cb >> 2u))
#define LD_A_K2(a0, a1, p64, base, k, mt, kp) { \
    const uvec2 w64p_ = W64W8V2((p64) + uint64_t((base) + 512u * ((mt) * (uint(k) / 32u) + (kp)))).v[RW]; \
    (a0) = tileA(w64p_.x); (a1) = tileA(w64p_.y); \
}
#define LD_A_K4(a0, a1, a2, a3, p64, base, k, mt, kq) { \
    const uvec4 w64p_ = W64W8V4((p64) + uint64_t((base) + 1024u * ((mt) * (uint(k) / 64u) + (kq)))).v[RW]; \
    (a0) = tileA(w64p_.x); (a1) = tileA(w64p_.y); (a2) = tileA(w64p_.z); (a3) = tileA(w64p_.w); \
}
#define LD_A_M2K2(a00, a01, a10, a11, p64, base, mp) { \
    const uvec4 w64p_ = W64W8V4((p64) + uint64_t((base) + 1024u * (mp))).v[RW]; \
    (a00) = tileA(w64p_.x); (a01) = tileA(w64p_.y); (a10) = tileA(w64p_.z); (a11) = tileA(w64p_.w); \
}
#define LD_T_K2(b0, b1, p64, k, nt, kp) { \
    const uvec2 w64p_ = W64W8V2((p64) + uint64_t(W_WVT0 + 512u * ((nt) * (uint(k) / 32u) + (kp)))).v[RW]; \
    (b0) = tileB(w64p_.x); (b1) = tileB(w64p_.y); \
}
#define LD_T_K4(b0, b1, b2, b3, p64, k, nt, kq) { \
    const uvec4 w64p_ = W64W8V4((p64) + uint64_t(W_WVT0 + 1024u * ((nt) * (uint(k) / 64u) + (kq)))).v[RW]; \
    (b0) = tileB(w64p_.x); (b1) = tileB(w64p_.y); (b2) = tileB(w64p_.z); (b3) = tileB(w64p_.w); \
}

float16_t hb(uint b) { return uint16BitsToFloat16(uint16_t(b)); }
uint bh(float16_t h) { return uint(float16BitsToUint16(h)); }
float16_t h16_opaque(float x) { return uint16BitsToFloat16(float16BitsToUint16(float16_t(x)) | RR_ZERO16); }
float16_t sig16(float16_t v)
{
#if RR2_LEAN
    return float16_t(1.0 / (exp2(float(v) * -1.4426950216293335) + 1.0));
#else
    return h16_opaque(1.0 / (exp2(float(v) * -1.4426950216293335) + 1.0));
#endif
}

#if defined(W64_A16) && W64_A16
W64_MA tileA(fe4m3vec4 e) {
    const f16vec2 lo = unpackFloat2x16(packHalf2x16(vec2(e.xy)));
    const f16vec2 hi = unpackFloat2x16(packHalf2x16(vec2(e.zw)));
    W64_MA a;
    a[0] = lo.x; a[1] = lo.y; a[2] = hi.x; a[3] = hi.y;
    return a;
}
W64_MB tileB(fe4m3vec4 e) {
    const f16vec2 lo = unpackFloat2x16(packHalf2x16(vec2(e.xy)));
    const f16vec2 hi = unpackFloat2x16(packHalf2x16(vec2(e.zw)));
    W64_MB b;
    b[0] = lo.x; b[1] = lo.y; b[2] = hi.x; b[3] = hi.y;
    return b;
}
W64_MA tileA(uint w)      { return tileA(uintBitsToFloate4m3EXT(unpack8(w))); }
W64_MB tileB(uint w)      { return tileB(uintBitsToFloate4m3EXT(unpack8(w))); }
W64_MA asA(W64_MB b) { W64_MA a; EL(i) a[i] = b[i]; return a; }
W64_MB asB(W64_MA a) { W64_MB b; EL(i) b[i] = a[i]; return b; }
uvec2 pack4h(W64_MB b) {
    return uvec2(packFloat2x16(f16vec2(b[0], b[1])), packFloat2x16(f16vec2(b[2], b[3])));
}
W64_MB unpack4h_b(uvec2 u) {
    const f16vec2 lo = unpackFloat2x16(u.x);
    const f16vec2 hi = unpackFloat2x16(u.y);
    W64_MB b;
    b[0] = lo.x; b[1] = lo.y; b[2] = hi.x; b[3] = hi.y;
    return b;
}
#else
A8 tileA(fe4m3vec4 v) { A8 a; EL(i) a[i] = v[i]; return a; }
B8 tileB(fe4m3vec4 v) { B8 b; EL(i) b[i] = v[i]; return b; }
A8 tileA(uint w)      { return tileA(uintBitsToFloate4m3EXT(unpack8(w))); }
B8 tileB(uint w)      { return tileB(uintBitsToFloate4m3EXT(unpack8(w))); }
A8 asA(B8 b) { A8 a; EL(i) a[i] = b[i]; return a; }
B8 asB(A8 a) { B8 b; EL(i) b[i] = a[i]; return b; }
#endif

ACC biasBase(uint64_t p64, uint at_bytes)
{
    const vec4 v = W64W32V(p64 + uint64_t(at_bytes)).v[cb >> 2u];
    ACC a;
    EL(i) a[i] = v[i];
    return a;
}

ACC bias(uint at_bytes) { return biasBase(pc.weight_addr, at_bytes); }

fe4m3vec2 q82(vec2 v)
{
    return w64_qe4_pair32(v);
}

B8 q8b(ACC a)
{
    B8 b;
    [[unroll]] for (int i = 0; i < 4; i += 2) {
        const fe4m3vec2 t = q82(vec2(a[i], a[i + 1]));
        b[i] = t.x;
        b[i + 1] = t.y;
    }
    return b;
}

#if !defined(W64_A16) || !W64_A16
A8 q8a(ACC a) { return asA(q8b(a)); }
#endif

B8 act8(ACC h)
{
    B8 b;
    [[unroll]] for (int i = 0; i < 4; i += 2) {
#if RR2_LEAN
        const fe4m3vec2 t = q82(act2(vec2(h[i], h[i + 1])));
#else
        const vec2 x = vec2(h[i], h[i + 1]);
        const vec2 y = clamp(x, vec2(-2.0), vec2(2.0));
        const fe4m3vec2 t = q82(x * fma(y, fma(-abs(y), vec2(0.0810546875), vec2(0.412109375)), vec2(0.5)));
#endif
        b[i] = t.x;
        b[i + 1] = t.y;
    }
    return b;
}

#if defined(W64_A16) && W64_A16
W64_MB qmb(ACC a)
{
    W64_MB b;
    EL(i) b[i] = float16_t(a[i]);
    return b;
}

W64_MA qma(ACC a) { return asA(qmb(a)); }

W64_MB actm(ACC h)
{
    W64_MB b;
    [[unroll]] for (int i = 0; i < 4; i += 2) {
        const vec2 a = act2(vec2(h[i], h[i + 1]));
        b[i] = float16_t(a.x);
        b[i + 1] = float16_t(a.y);
    }
    return b;
}

uint q8u_b(W64_MB b)
{
    const fe4m3vec2 t0 = q82(vec2(float(b[0]), float(b[1])));
    const fe4m3vec2 t1 = q82(vec2(float(b[2]), float(b[3])));
    return pack32(floate4m3BitsToUintEXT(fe4m3vec4(t0.x, t0.y, t1.x, t1.y)));
}
#else
#define qmb q8b
#define qma q8a
#define actm act8
#endif

uint pack4(fe4m3vec4 v) { return pack32(floate4m3BitsToUintEXT(v)); }

f16vec2 e4pair(uint w, uint h)
{
    return f16vec2(uintBitsToFloate4m3EXT(h == 0u ? unpack8(w).xy : unpack8(w).zw));
}

f16vec4 guideAtIn(uint off, int x, int y, int w)
{
    const uint bo = off + uint(y * w + x) * 8u;
    const uvec2 a = W64_GIN_U32X2(pc.arena_addr + uint64_t(bo)).v[0];
    return f16vec4(unpackFloat2x16(a.x), unpackFloat2x16(a.y));
}

#if KIND == 3
f16vec4 guideAtEnc(uint off, int x, int y, int w)
{
    const uint bo = off + uint(y * w + x) * 8u;
    const uvec2 a = W64_GENC_U32X2(pc.arena_addr + uint64_t(bo)).v[0];
    return f16vec4(unpackFloat2x16(a.x), unpackFloat2x16(a.y));
}
#endif

// Single-Wave64 LDS barrier (no-op on RADV/ACO; required by Vulkan memory model).
#define WAVE_SYNC subgroupMemoryBarrierShared();

// Two-pass sub-position expansion (KIND == 2) and two-pass sub-position merge (KIND < 2) need
// only 8 * C uints, keeping C=64/96 total LDS <= 4 KiB and C=128 <= 5 KiB.
#if RR2_LEAN
#define SM_SCORE 640
#else
#define SM_SCORE 512
#endif

#if KIND == 3
#define SM_STAGE 0
#elif defined(W64_A16) && W64_A16
#define SM_STAGE (16 * C)
#else
#define SM_STAGE (8 * C)
#endif

#if SM_STAGE > SM_SCORE
#define SM_WORDS SM_STAGE
#else
#define SM_WORDS SM_SCORE
#endif
#if SM_WORDS > 0
shared uint SM[SM_WORDS];
#endif
#if KIND != 2
shared vec4 HV[64];
#endif

#define SLOT(hi, lo) (((hi) == (lo) + 1u && ((lo) & 1u) == 0u ? 4u : ((hi) - 2u) * 2u + (lo)) * 128u)

void emit_outputs(
    int x0, int y0, int ex, int ey, int hx, int hy,
    uint outOff, uint mrgOff, uint gInOff, uint gEncOff, uint gOutOff, uint gHalfOff,
    float16_t s0,
    uint at[4], bool in_[4], bool whole,
    W64_MB x[4][MT]
#if KIND != 2
    , W64_MA wh[MT]
#endif
)
{
    const uint plane = uint(ex * ey) * 32u;
    const uint lplane = uint(hx * hy) * 32u;
    const uint lane = gl_SubgroupInvocationID;

    FOR(wv, 4) {
        const uint t = w64_inter(16u * wv + col);
        const uint tx2 = t & 7u;
        const uint ty2 = t >> 3u;
        const uint vo = outOff + (at[wv] << 2u) + cb;
        uint w[MT];
#if defined(W64_A16) && W64_A16
        FOR(m, MT) w[m] = q8u_b(x[wv][m]);
#else
        FOR(m, MT) w[m] = pack4(fe4m3vec4(x[wv][m][0], x[wv][m][1], x[wv][m][2], x[wv][m][3]));
#endif
        [[branch]] if (whole) {
            FOR(m, MT) W64ArenaU32(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane) + uint64_t(16u * (m & 1u))).v[0] = w[m];
        } else if (in_[wv]) {
            FOR(m, MT) W64ArenaU32(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane) + uint64_t(16u * (m & 1u))).v[0] = w[m];
        }
#if KIND < 2
        // Pass 0 (wv = 0, 2 -> ty2 & 1 == 0, sub-positions 0 and 1).
        if ((wv & 1u) == 0u) {
            const uint mr = (ty2 >> 1u) < 2u
                ? 2u * (tx2 >> 1u) + (ty2 >> 1u)
                : 8u + 2u * (tx2 >> 1u) + (ty2 >> 1u) - 2u;
#if defined(W64_A16) && W64_A16
            const uint g = mr * uint(C) + (tx2 & 1u) * (uint(C) / 2u) + (cb >> 1u);
            FOR(m, MT) {
                const uvec2 pk = pack4h(x[wv][m]);
                SM[g + 8u * m]      = pk.x;
                SM[g + 8u * m + 1u] = pk.y;
            }
#else
            const uint g = mr * (uint(C) / 2u) + (tx2 & 1u) * (uint(C) / 4u) + cb / 4u;
            FOR(m, MT) SM[g + 4u * m] = w[m];
#endif
        }
#endif
#if KIND != 2
        ACC hv = bias(W_BH_F);
        [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) K32(hv, wh[kt], x[wv][kt], wh[kt + 1u], x[wv][kt + 1u])
        if (lane < 16u) HV[t] = vec4(hv[0], hv[1], hv[2], hv[3]);
#endif
    }

#if KIND < 2
    // 2x2 merge to next level in two sub-position passes (sp = 0,1 then sp = 2,3).
    {
        const uint MM = uint(CM) / 16u;
        ACC a[MM];
        FOR(m, MM) a[m] = bias(W_BM_F + 64u * m);
        WAVE_SYNC
        [[unroll]] for (uint kq = 0u; kq < uint(C) / 32u; ++kq) {
#if defined(W64_A16) && W64_A16
            const uint sm_at = col * uint(C) + (cb >> 1u) + 32u * kq;
            W64_MB g0 = unpack4h_b(uvec2(SM[sm_at + 0u],  SM[sm_at + 1u]));
            W64_MB g1 = unpack4h_b(uvec2(SM[sm_at + 8u],  SM[sm_at + 9u]));
            W64_MB g2 = unpack4h_b(uvec2(SM[sm_at + 16u], SM[sm_at + 17u]));
            W64_MB g3 = unpack4h_b(uvec2(SM[sm_at + 24u], SM[sm_at + 25u]));
#else
            const uint sm_at = col * (uint(C) / 2u) + cb / 4u + 16u * kq;
            B8 g0 = tileB(SM[sm_at]);
            B8 g1 = tileB(SM[sm_at + 4u]);
            B8 g2 = tileB(SM[sm_at + 8u]);
            B8 g3 = tileB(SM[sm_at + 12u]);
#endif
            FOR(m, MM) {
                W64_MA w0, w1, w2, w3;
                LD_A_K4(w0, w1, w2, w3, pc.weight_addr, W_WM, 4 * C, m, kq)
                K32(a[m], w0, g0, w1, g1)
                K32(a[m], w2, g2, w3, g3)
            }
        }
        WAVE_SYNC
        FOR(w2, 2) {
            const uint wv = 2u * w2 + 1u;
            const uint t = w64_inter(16u * wv + col);
            const uint tx2 = t & 7u;
            const uint ty2 = t >> 3u;
            const uint mr = (ty2 >> 1u) < 2u
                ? 2u * (tx2 >> 1u) + (ty2 >> 1u)
                : 8u + 2u * (tx2 >> 1u) + (ty2 >> 1u) - 2u;
#if defined(W64_A16) && W64_A16
            const uint g = mr * uint(C) + (tx2 & 1u) * (uint(C) / 2u) + (cb >> 1u);
            FOR(m, MT) {
                const uvec2 pk = pack4h(x[wv][m]);
                SM[g + 8u * m]      = pk.x;
                SM[g + 8u * m + 1u] = pk.y;
            }
#else
            const uint g = mr * (uint(C) / 2u) + (tx2 & 1u) * (uint(C) / 4u) + cb / 4u;
            FOR(m, MT) SM[g + 4u * m] = pack4(fe4m3vec4(x[wv][m][0], x[wv][m][1], x[wv][m][2], x[wv][m][3]));
#endif
        }
        WAVE_SYNC
        [[unroll]] for (uint kq = 0u; kq < uint(C) / 32u; ++kq) {
#if defined(W64_A16) && W64_A16
            const uint sm_at = col * uint(C) + (cb >> 1u) + 32u * kq;
            W64_MB g0 = unpack4h_b(uvec2(SM[sm_at + 0u],  SM[sm_at + 1u]));
            W64_MB g1 = unpack4h_b(uvec2(SM[sm_at + 8u],  SM[sm_at + 9u]));
            W64_MB g2 = unpack4h_b(uvec2(SM[sm_at + 16u], SM[sm_at + 17u]));
            W64_MB g3 = unpack4h_b(uvec2(SM[sm_at + 24u], SM[sm_at + 25u]));
#else
            const uint sm_at = col * (uint(C) / 2u) + cb / 4u + 16u * kq;
            B8 g0 = tileB(SM[sm_at]);
            B8 g1 = tileB(SM[sm_at + 4u]);
            B8 g2 = tileB(SM[sm_at + 8u]);
            B8 g3 = tileB(SM[sm_at + 12u]);
#endif
            const uint kq_full = uint(C) / 32u + kq;
            FOR(m, MM) {
                W64_MA w0, w1, w2, w3;
                LD_A_K4(w0, w1, w2, w3, pc.weight_addr, W_WM, 4 * C, m, kq_full)
                K32(a[m], w0, g0, w1, g1)
                K32(a[m], w2, g2, w3, g3)
            }
        }
        const uvec2 mxy = col < 8u ? uvec2(col >> 1u, col & 1u) : uvec2((col - 8u) >> 1u, 2u + (col & 1u));
        const int X = x0 / 2 + int(mxy.x);
        const int Y = y0 / 2 + int(mxy.y);
        if (whole || (X >= 0 && Y >= 0 && X < hx && Y < hy)) {
            const uint vo = mrgOff + uint(Y * hx + X) * 32u + cb;
            FOR(m, MM) {
                B8 q = q8b(a[m]);
                W64ArenaU32(pc.arena_addr + uint64_t(vo + (m >> 1u) * lplane) + uint64_t(16u * (m & 1u))).v[0] =
                    pack4(fe4m3vec4(q[0], q[1], q[2], q[3]));
            }
        }
    }
#endif

#if KIND != 2
    // Guide image, one token per lane.
#if KIND == 3
    WAVE_SYNC
#endif
    {
        const int tx = x0 + int(lane & 7u);
        const int ty = y0 + int(lane >> 3u);
        f16vec4 o4 = f16vec4(0.0);
        if (whole || (tx >= 0 && ty >= 0 && tx < ex && ty < ey)) {
            const vec4 h = HV[lane];
            precise f16vec3 gate = f16vec3(sig16(float16_t(h.x)), sig16(float16_t(h.y)), sig16(float16_t(h.z))) * s0;
#if KIND == 3
            const int bx = tx == 0 ? 0 : (tx - 1) >> 1;
            const int by = ty == 0 ? 0 : (ty - 1) >> 1;
            const float16_t wx = tx == 0 ? float16_t(0.0) : ((tx & 1) != 0 ? float16_t(0.25) : float16_t(0.75));
            const float16_t wy = ty == 0 ? float16_t(0.0) : ((ty & 1) != 0 ? float16_t(0.25) : float16_t(0.75));
            const int x1 = min(bx + 1, hx - 1);
            const int y1 = min(by + 1, hy - 1);
            precise float16_t ux = float16_t(1.0) - wx;
            precise float16_t uy = float16_t(1.0) - wy;
            precise f16vec4 p00 = guideAtIn(gInOff, bx, by, hx) * ux;
            precise f16vec4 p10 = guideAtIn(gInOff, x1, by, hx) * wx;
            precise f16vec4 p01 = guideAtIn(gInOff, bx, y1, hx) * ux;
            precise f16vec4 p11 = guideAtIn(gInOff, x1, y1, hx) * wx;
            precise f16vec4 a10 = p10 * uy;
            precise f16vec4 u0p = p00 * f16vec4(uy);
            precise f16vec4 u0 = u0p + a10;
            precise f16vec4 u1p = p01 * f16vec4(wy);
            precise f16vec4 u1 = u1p + u0;
            precise f16vec4 upp = p11 * f16vec4(wy);
            precise f16vec4 up = upp + u1;
            const float16_t al = sig16(float16_t(h.w));
            precise f16vec4 gt = up * f16vec4(gate, float16_t(0.0));
            precise float16_t ia = float16_t(1.0) - al;
            precise f16vec4 pg = gt * al;
            precise f16vec4 mxp = guideAtEnc(gEncOff, tx, ty, ex) * f16vec4(ia);
            precise f16vec4 mx = mxp + pg;
            o4 = min(mx, f16vec4(65504.0));
#else
            precise f16vec4 gg = guideAtIn(gInOff, tx, ty, ex) * f16vec4(gate, float16_t(0.0));
            o4 = min(gg, f16vec4(65504.0));
#endif
            const uint bo = gOutOff + uint(ty * ex + tx) * 8u;
            W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = uvec2(packFloat2x16(o4.xy), packFloat2x16(o4.zw));
        }
#if KIND < 2
        HV[lane] = vec4(o4);
#endif
    }
#endif

#if KIND < 2
    WAVE_SYNC
    if (lane < 16u) {
        const uint mx = lane & 3u;
        const uint my = lane >> 2u;
        const int gx = x0 + 2 * int(mx);
        const int gy = y0 + 2 * int(my);
        if (whole || (gx >= 0 && gy >= 0 && gx < ex && gy < ey)) {
            const uint t00 = 16u * my + 2u * mx;
            f16vec4 q4[4];
            FOR(d, 4) {
                const uint tt = t00 + (d & 1u) + 8u * (d >> 1u);
                precise f16vec4 qv = f16vec4(HV[tt]) * float16_t(0.25);
                q4[d] = qv;
            }
            precise f16vec4 h0 = q4[0] + q4[1];
            precise f16vec4 h1 = q4[2] + q4[3];
            precise f16vec4 hm = h0 + h1;
            const uint bo = gHalfOff + uint((gy / 2) * hx + gx / 2) * 8u;
            W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = uvec2(packFloat2x16(hm.xy), packFloat2x16(hm.zw));
        }
    }
#endif
}

void run_attention_window(
    uint64_t h_base,
    A8 key[4][2], A8 val[2][4], A8 wo0[MT], A8 wo1[MT],
    inout ACC AT[4][MT])
{
#if RR2_LEAN
    vec4 near[3];
#endif
    FOR(wv, 4) {
#if RR2_LEAN
        if (wv > 0u) WAVE_SYNC
        vec4 e[4];
        FOR(kt, 4) {
            if (!W64_FAR_KEPT(wv, kt)) {
                e[kt] = vec4(0.0);
            } else if (kt < wv) {
                FOR(h, 2) {
                    const uint at = SLOT(wv, kt) + (cb + 2u * h) * 8u + (col >> 1u);
                    const f16vec2 a = unpackFloat2x16(SM[at]);
                    const f16vec2 b = unpackFloat2x16(SM[at + 8u]);
                    e[kt][2u * h] = float((col & 1u) == 0u ? a.x : a.y);
                    e[kt][2u * h + 1u] = float((col & 1u) == 0u ? b.x : b.y);
                }
            } else {
                vec4 b;
                if (wv == 0u || (kt == 2u && wv == 1u)) {
                    b = W64W32V(h_base + uint64_t(W_BIAS0_F + (kt * 4u + wv) * 1024u)).v[RW];
                } else {
                    b = near[kt - wv];
                }
                if (wv == 0u && kt < 3u) near[kt] = b;
                ACC s;
                EL(i) s[i] = b[i];
                K32(s, key[kt][0], asB(key[wv][0]), key[kt][1], asB(key[wv][1]))
                EL(i) e[kt][i] = softmaxE(s[i]);
                if (kt > wv) {
                    FOR(h, 2) {
                        SM[SLOT(kt, wv) + col * 8u + (cb >> 1u) + h] =
                            packFloat2x16(f16vec2(e[kt][2u * h], e[kt][2u * h + 1u]));
                    }
                }
            }
        }
        float sum = 0.0;
        FOR(kt, 4) if (W64_FAR_KEPT(wv, kt)) EL(i) sum += e[kt][i];
        sum += subgroupShuffleXor(sum, 32u);
        sum += subgroupShuffleXor(sum, 16u);
        const float r = 1.0 / sum;
        B8 p[4];
        FOR(kt, 4) {
            if (W64_FAR_KEPT(wv, kt)) {
                FOR(h, 2) {
                    const fe4m3vec2 t = q82(vec2(e[kt][2u * h], e[kt][2u * h + 1u]) * r);
                    p[kt][2u * h] = t.x;
                    p[kt][2u * h + 1u] = t.y;
                }
            }
        }
#else
        if (wv == 2u) WAVE_SYNC
        const uint64_t cubic_base = pc.weight_addr + uint64_t(W_CUBIC);
        f16vec2 e[4][2];
        FOR(kt, 4) {
            if (!W64_FAR_KEPT(wv, kt)) {
                e[kt][0] = f16vec2(0.0);
                e[kt][1] = f16vec2(0.0);
            } else if (wv >= 2u && kt < 2u) {
                FOR(h, 2) {
                    const uint at = ((wv - 2u) * 2u + kt) * 128u + (cb + 2u * h) * 8u + (col >> 1u);
                    const uint a = SM[at];
                    const uint b = SM[at + 8u];
                    e[kt][h] = (col & 1u) == 0u
                        ? f16vec2(unpackFloat2x16(a).x, unpackFloat2x16(b).x)
                        : f16vec2(unpackFloat2x16(a).y, unpackFloat2x16(b).y);
                }
            } else {
                const vec4 b = W64W32V(h_base + uint64_t(W_BIAS0_F + (kt * 4u + wv) * 1024u)).v[RW];
                ACC s;
                EL(i) s[i] = b[i];
                K32(s, key[kt][0], asB(key[wv][0]), key[kt][1], asB(key[wv][1]))
                EL(i) e[kt][i >> 1][i & 1] = hb(uint(W64W16U(cubic_base + uint64_t(bh(float16_t(s[i])) * 2u)).v[0]));
                if (wv < 2u && kt >= 2u) {
                    FOR(h, 2) SM[((kt - 2u) * 2u + wv) * 128u + col * 8u + (cb >> 1u) + h] = packFloat2x16(e[kt][h]);
                }
            }
        }
        precise f16vec2 ev = (e[0][0] + e[0][1]) + (e[2][0] + e[2][1]);
        precise f16vec2 od = (e[1][0] + e[1][1]) + (e[3][0] + e[3][1]);
        precise f16vec2 st = ev + od;
        precise f16vec2 half_ = st + unpackFloat2x16(subgroupShuffleXor(packFloat2x16(st), 32u));
        precise f16vec2 all = half_ + unpackFloat2x16(subgroupShuffleXor(packFloat2x16(half_), 16u));
        precise float16_t sum = all.x + all.y;
        const float16_t r = float16_t(1.0 / float(sum));
        B8 p[4];
        FOR(kt, 4) {
            if (W64_FAR_KEPT(wv, kt)) {
                FOR(h, 2) {
                    precise f16vec2 pv = e[kt][h] * f16vec2(r, r);
                    const fe4m3vec2 t = q82(vec2(pv));
                    p[kt][2u * h] = t.x;
                    p[kt][2u * h + 1u] = t.y;
                }
            }
        }
#endif
        B8 o[2];
        FOR(c, 2) {
            ACC a = ACC(0.0);
#ifdef W64_FAR
            FOR(kt, 4) {
                if (W64_FAR_KEPT(wv, kt)) a = coopMatMulAdd(val[c][kt], p[kt], a);
            }
#else
            K32(a, val[c][0], p[0], val[c][1], p[1])
            K32(a, val[c][2], p[2], val[c][3], p[3])
#endif
            o[c] = q8b(a);
        }
        FOR(m, MT) K32(AT[wv][m], wo0[m], o[0], wo1[m], o[1])
    }
}

void main()
{
    const uint lane = gl_SubgroupInvocationID;
    col = lane & 15u;
    cb = ((lane & 16u) >> 1u) | ((lane & 32u) >> 3u);
    RR_ZERO16 = uint16_t(gl_NumWorkGroups.z - 1u);

    const int ex = int(W64_PRM(W64_P_EX));
    const int ey = int(W64_PRM(W64_P_EY));
    const int hx = ex / 2;
    const int hy = ey / 2;
    const uint inOff = W64_PRM(W64_P_IN_OFF);
    const uint skOff = W64_PRM(W64_P_SKIP_OFF);
    const uint outOff = W64_PRM(W64_P_OUT_OFF);
    const uint mrgOff = W64_PRM(W64_P_MRG_OFF);
    const uint shift = W64_PRM(W64_P_SHIFT);
    const uint gInOff = W64_PRM(W64_P_GUIDE_IN_OFF);
    const uint gEncOff = W64_PRM(W64_P_GUIDE_ENC_OFF);
    const uint gOutOff = W64_PRM(W64_P_GUIDE_OUT_OFF);
    const uint gHalfOff = W64_PRM(W64_P_GUIDE_HALF_OFF);
    const uint s01 = W64_PRM(W64_P_S0_S1);
    const uint s23 = W64_PRM(W64_P_S2_S3);
    const float16_t s0 = hb(s01 & 0xffffu);
    const float16_t s1 = hb(s01 >> 16u);
    const float16_t s2 = hb(s23 & 0xffffu);
    const float16_t s3 = hb(s23 >> 16u);

    const uvec2 wg = gl_WorkGroupID.xy;

    const uint plane = uint(ex * ey) * 32u;
    const uint lplane = uint(hx * hy) * 32u;
    const float f1 = float(s1);
    const float f2 = float(s2) / ACT_SCALE;
#if RR2_LEAN
    const float g1 = 1.0 / f1;
    const float g2 = f1 / f2;
#endif

    // Single window per Wave64
    const int x0 = 8 * int(wg.x) - int(shift & 0xffffu);
    const int y0 = 8 * int(wg.y) - int(shift >> 16u);
    win_find(x0, y0, ex, ey);
#ifdef W64_FLOW
    flowWait(x0, y0);
#endif

    // ---------------------------------------------------------------- input, [16-token slice][channel tile]
    W64_MB x[4][MT];
    ACC AT[4][MT];
#if KIND == 0 || KIND == 3 || defined(W64_PREMERGED)
    FOR(wv, 4) {
        const uint vo = inOff + (win_at[wv] << 2u) + cb;
        FOR(m, MT) x[wv][m] = tileB(W64_IN_E4V4(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane) + uint64_t(16u * (m & 1u))).v[0]);
    }
#elif KIND == 1
    // enc1: 2x2 group of enc0 32-channel tokens, then x = W1 . group + b1
    {
        W64_MB g[4][8];
        const uint row_b = uint(2 * ex) * 32u;
        FOR(wv, 4) {
            const int xx = rr2_win_mirror(x0 + int(WIN_LX), ex);
            const int yy = rr2_win_mirror(y0 + int(WIN_LY + WIN_DY(wv)), ey);
            const uint vo = inOff + uint(4 * yy * ex + 2 * xx) * 32u + cb;
            FOR(kt, 8) g[wv][kt] = tileB(W64ArenaE4V4(pc.arena_addr + uint64_t(vo + (kt >> 2u) * row_b) + uint64_t(16u * (kt & 3u))).v[0]);
        }
#if defined(W64_A16) && W64_A16
        FOR(m, MT) {
            ACC a[4];
            const ACC b = bias(W_B1_F + 64u * m);
            FOR(wv, 4) a[wv] = b;
            [[unroll]] for (uint kq = 0u; kq < 2u; ++kq) {
                W64_MA w0, w1, w2, w3;
                LD_A_K4(w0, w1, w2, w3, pc.weight_addr, W_W1, 128, m, kq)
                FOR(wv, 4) {
                    K32(a[wv], w0, g[wv][4u * kq],      w1, g[wv][4u * kq + 1u])
                    K32(a[wv], w2, g[wv][4u * kq + 2u], w3, g[wv][4u * kq + 3u])
                }
            }
            FOR(wv, 4) x[wv][m] = qmb(a[wv]);
        }
#else
        ACC a[4][MT];
        FOR(m, MT) {
            const ACC b = bias(W_B1_F + 64u * m);
            FOR(wv, 4) a[wv][m] = b;
            [[unroll]] for (uint kq = 0u; kq < 2u; ++kq) {
                A8 w0, w1, w2, w3;
                LD_A_K4(w0, w1, w2, w3, pc.weight_addr, W_W1, 128, m, kq)
                FOR(wv, 4) {
                    K32(a[wv][m], w0, g[wv][4u * kq],      w1, g[wv][4u * kq + 1u])
                    K32(a[wv][m], w2, g[wv][4u * kq + 2u], w3, g[wv][4u * kq + 3u])
                }
            }
            FOR(wv, 4) x[wv][m] = q8b(a[wv][m]);
        }
#endif
    }
#else
    // Decoder expand (KIND == 2): 16 low tokens expanded in two sub-position passes (s = 0,1 then s = 2,3)
    // so SM requires only 8 * C (FP8) or 16 * C (W64_A16) uints.
#if !RR2_LEAN
    float16_t xr[4][MT][4];
#endif
    {
        const int X0 = x0 >> 1;
        const int Y0 = y0 >> 1;
        W64_MB lb[CL / 16];
        const uint lvo = inOff + uint(rr2_win_mirror(Y0 + int(col >> 2u), hy) * hx + rr2_win_mirror(X0 + int(col & 3u), hx)) * 32u + cb;
        FOR(kt, CL / 16) lb[kt] = tileB(W64ArenaE4V4(pc.arena_addr + uint64_t(lvo + (kt >> 1u) * lplane) + uint64_t(16u * (kt & 1u))).v[0]);
#if RR2_LEAN
        ACC bo[MT];
        FOR(m, MT) bo[m] = bias(W_BO_F + 64u * m);
#endif
        FOR(sh, 2) {
            if (sh > 0u) WAVE_SYNC
            [[dont_unroll]] for (uint sl = 0u; sl < 2u; ++sl) {
                const uint s = 2u * sh + sl;
                const uint64_t we_base = pc.weight_addr + uint64_t(W_WE + 256u * (MT * s * (uint(CL) / 16u)));
                const uint64_t be_base = pc.weight_addr + uint64_t(W_BE_F + 64u * (MT * s));
                FOR(mm, MT) {
                    ACC a = biasBase(be_base, 64u * mm);
#if (CL % 64) == 0
                    [[unroll]] for (uint kq = 0u; kq < uint(CL) / 64u; ++kq) {
                        W64_MA w0, w1, w2, w3;
                        LD_A_K4(w0, w1, w2, w3, we_base, 0u, CL, mm, kq)
                        K32(a, w0, lb[4u * kq],      w1, lb[4u * kq + 1u])
                        K32(a, w2, lb[4u * kq + 2u], w3, lb[4u * kq + 3u])
                    }
#else
                    [[unroll]] for (uint kp = 0u; kp < uint(CL) / 32u; ++kp) {
                        W64_MA w0, w1;
                        LD_A_K2(w0, w1, we_base, 0u, CL, mm, kp)
                        K32(a, w0, lb[2u * kp], w1, lb[2u * kp + 1u])
                    }
#endif
#if defined(W64_A16) && W64_A16
                    const uint dst_at = col * uint(C) + 8u * (MT * sl + mm) + (cb >> 1u);
                    SM[dst_at]      = packFloat2x16(f16vec2(float16_t(a[0]), float16_t(a[1])));
                    SM[dst_at + 1u] = packFloat2x16(f16vec2(float16_t(a[2]), float16_t(a[3])));
#else
                    B8 q = q8b(a);
                    SM[col * (uint(C) / 2u) + 4u * (MT * sl + mm) + cb / 4u] =
                        pack4(fe4m3vec4(q[0], q[1], q[2], q[3]));
#endif
                }
            }
            WAVE_SYNC
            FOR(w2, 2) {
                const uint wv = 2u * w2 + sh;
                const uint vo = skOff + (win_at[wv] << 2u) + cb;
                // WIN_DY(wv) is {0, 1, 4, 5}, so low_y = (WIN_LY >> 1) + 2 * w2 -> row stride * 4 = w2 * 8.
                const uint lt_idx = WIN_LY * 2u + (WIN_LX >> 1u) + w2 * 8u;
#if defined(W64_A16) && W64_A16
                const uint eb = lt_idx * uint(C) + (WIN_LX & 1u) * (uint(C) / 2u) + (cb >> 1u);
                FOR(m, MT) {
                    const uint sk = W64_SKIP_U32(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane) + uint64_t(16u * (m & 1u))).v[0];
                    const uvec2 e = uvec2(SM[eb + 8u * m], SM[eb + 8u * m + 1u]);
                    FOR(h, 2) {
                        const vec2 ev = vec2(unpackFloat2x16(h == 0u ? e.x : e.y));
                        const vec2 v = fma(vec2(e4pair(sk, h)), vec2(float(s3)), ev);
#if RR2_LEAN
                        AT[wv][m][2u * h] = fma(v.x, g1, bo[m][2u * h]);
                        AT[wv][m][2u * h + 1u] = fma(v.y, g1, bo[m][2u * h + 1u]);
#else
                        xr[wv][m][2u * h] = float16_t(v.x);
                        xr[wv][m][2u * h + 1u] = float16_t(v.y);
#endif
                        x[wv][m][2u * h] = float16_t(v.x);
                        x[wv][m][2u * h + 1u] = float16_t(v.y);
                    }
                }
#else
                const uint eb = lt_idx * (uint(C) / 2u) + (WIN_LX & 1u) * (uint(C) / 4u) + cb / 4u;
                FOR(m, MT) {
                    const uint sk = W64_SKIP_U32(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane) + uint64_t(16u * (m & 1u))).v[0];
                    const uint e = SM[eb + 4u * m];
                    FOR(h, 2) {
#if RR2_LEAN
                        const vec2 v = fma(vec2(e4pair(sk, h)), vec2(float(s3)), vec2(e4pair(e, h)));
                        AT[wv][m][2u * h] = fma(v.x, g1, bo[m][2u * h]);
                        AT[wv][m][2u * h + 1u] = fma(v.y, g1, bo[m][2u * h + 1u]);
#else
                        precise f16vec2 p = e4pair(sk, h) * f16vec2(s3);
                        precise f16vec2 v = e4pair(e, h) + p;
                        xr[wv][m][2u * h] = v.x;
                        xr[wv][m][2u * h + 1u] = v.y;
#endif
                        const fe4m3vec2 t = q82(vec2(v));
                        x[wv][m][2u * h] = t.x;
                        x[wv][m][2u * h + 1u] = t.y;
                    }
                }
#endif
            }
        }
        WAVE_SYNC
    }
#endif

    // ---------------------------------------------------------------- attention
#if !RR2_LEAN
    FOR(m, MT) { const ACC b = bias(W_BO_F + 64u * m); FOR(wv, 4) AT[wv][m] = b; }
#elif KIND != 2
    FOR(m, MT) { const ACC b = bias(W_BO_F + 64u * m); FOR(wv, 4) EL(i) AT[wv][m][i] = fma(float(x[wv][m][i]), g1, b[i]); }
#endif
    [[dont_unroll]] for (uint hd = 0u; hd < NH; ++hd) {
        const uint64_t h_base = pc.weight_addr + uint64_t(HEAD * hd);
        const uint64_t v_base = pc.weight_addr + uint64_t(HEADX * hd);
#if (defined(W64_A16) && W64_A16 && C <= 96) || (RR2_LEAN && C <= 96 && !(KIND == 1 && C == 64 && !defined(W64_PREMERGED)) && !(KIND == 3 && C == 96))
        // Zero-extra-load attention schedule (strict 0-ULP):
        //   1. Compute key[4][2] only (W_WQK0).
        //   2. Scores + softmax -> p_all[4][4] while keeping near[3] (0 extra b128 loads).
        //   3. Per c in {0, 1}: compute vc[4] (W_WVT0) and contract with p_all -> o_all[4][c].
        //   4. Per m in 0..MT-1: load wo0/wo1 once (W_WO0) and accumulate into AT[wv][m].
        W64_MA key[4][2];
        FOR(c, 2) {
            ACC q[4];
            FOR(n, 4) q[n] = ACC(0.0);
#if (C % 64) == 0
            [[unroll]] for (uint kq = 0u; kq < uint(C) / 64u; ++kq) {
                W64_MA k0, k1, k2, k3;
                LD_A_K4(k0, k1, k2, k3, h_base, W_WQK0, C, c, kq)
                FOR(n, 4) {
                    K32(q[n], k0, x[n][4u * kq],      k1, x[n][4u * kq + 1u])
                    K32(q[n], k2, x[n][4u * kq + 2u], k3, x[n][4u * kq + 3u])
                }
            }
#else
            [[unroll]] for (uint kp = 0u; kp < uint(C) / 32u; ++kp) {
                W64_MA k0, k1;
                LD_A_K2(k0, k1, h_base, W_WQK0, C, c, kp)
                FOR(n, 4) K32(q[n], k0, x[n][2u * kp], k1, x[n][2u * kp + 1u])
            }
#endif
            FOR(n, 4) key[n][c] = qma(q[n]);
        }
        W64_MB p_all[4][4];
        {
            vec4 near[3];
            FOR(wv, 4) {
                if (wv > 0u) WAVE_SYNC
                vec4 e[4];
                FOR(kt, 4) {
                    if (!W64_FAR_KEPT(wv, kt)) {
                        e[kt] = vec4(0.0);
                    } else if (kt < wv) {
                        FOR(h, 2) {
                            const uint at = SLOT(wv, kt) + (cb + 2u * h) * 8u + (col >> 1u);
                            const f16vec2 a = unpackFloat2x16(SM[at]);
                            const f16vec2 b = unpackFloat2x16(SM[at + 8u]);
                            e[kt][2u * h] = float((col & 1u) == 0u ? a.x : a.y);
                            e[kt][2u * h + 1u] = float((col & 1u) == 0u ? b.x : b.y);
                        }
                    } else {
                        vec4 b;
                        if (wv == 0u || (kt == 2u && wv == 1u)) {
                            b = W64W32V(h_base + uint64_t(W_BIAS0_F + (kt * 4u + wv) * 1024u)).v[RW];
                        } else {
                            b = near[kt - wv];
                        }
                        if (wv == 0u && kt < 3u) near[kt] = b;
                        ACC s;
                        EL(i) s[i] = b[i];
                        K32(s, key[kt][0], asB(key[wv][0]), key[kt][1], asB(key[wv][1]))
                        EL(i) e[kt][i] = softmaxE(s[i]);
                        if (kt > wv) {
                            FOR(h, 2) {
                                SM[SLOT(kt, wv) + col * 8u + (cb >> 1u) + h] =
                                    packFloat2x16(f16vec2(float16_t(e[kt][2u * h]), float16_t(e[kt][2u * h + 1u])));
                            }
                        }
                    }
                }
                float sum = 0.0;
                FOR(kt, 4) if (W64_FAR_KEPT(wv, kt)) EL(i) sum += e[kt][i];
                sum += subgroupShuffleXor(sum, 32u);
                sum += subgroupShuffleXor(sum, 16u);
                const float r = 1.0 / sum;
                FOR(kt, 4) {
                    if (W64_FAR_KEPT(wv, kt)) {
#if defined(W64_A16) && W64_A16
                        EL(i) p_all[wv][kt][i] = float16_t(e[kt][i] * r);
#else
                        FOR(h, 2) {
                            const fe4m3vec2 t = q82(vec2(e[kt][2u * h], e[kt][2u * h + 1u]) * r);
                            p_all[wv][kt][2u * h] = t.x;
                            p_all[wv][kt][2u * h + 1u] = t.y;
                        }
#endif
                    }
                }
            }
        }
        W64_MB o_all[4][2];
        FOR(c, 2) {
            W64_MA vc[4];
            {
                ACC v[4];
                FOR(n, 4) v[n] = ACC(0.0);
#if (C % 64) == 0
                [[unroll]] for (uint kq = 0u; kq < uint(C) / 64u; ++kq) {
                    W64_MB v0, v1, v2, v3;
                    LD_T_K4(v0, v1, v2, v3, v_base, C, c, kq)
                    FOR(n, 4) {
                        K32(v[n], asA(x[n][4u * kq]),      v0, asA(x[n][4u * kq + 1u]), v1)
                        K32(v[n], asA(x[n][4u * kq + 2u]), v2, asA(x[n][4u * kq + 3u]), v3)
                    }
                }
#else
                [[unroll]] for (uint kp = 0u; kp < uint(C) / 32u; ++kp) {
                    W64_MB v0, v1;
                    LD_T_K2(v0, v1, v_base, C, c, kp)
                    FOR(n, 4) K32(v[n], asA(x[n][2u * kp]), v0, asA(x[n][2u * kp + 1u]), v1)
                }
#endif
                FOR(n, 4) vc[n] = qma(v[n]);
            }
            FOR(wv, 4) {
                ACC a = ACC(0.0);
#ifdef W64_FAR
                FOR(kt, 4) {
                    if (W64_FAR_KEPT(wv, kt)) a = coopMatMulAdd(vc[kt], p_all[wv][kt], a);
                }
#else
                K32(a, vc[0], p_all[wv][0], vc[1], p_all[wv][1])
                K32(a, vc[2], p_all[wv][2], vc[3], p_all[wv][3])
#endif
                o_all[wv][c] = qmb(a);
            }
        }
#if C <= 96
        FOR(mp, MT / 2u) {
            W64_MA w00, w01, w10, w11;
            LD_A_M2K2(w00, w01, w10, w11, h_base, W_WO0, mp)
            FOR(wv, 4) {
                K32(AT[wv][2u * mp],      w00, o_all[wv][0], w01, o_all[wv][1])
                K32(AT[wv][2u * mp + 1u], w10, o_all[wv][0], w11, o_all[wv][1])
            }
        }
#else
        FOR(m, MT) {
            W64_MA w0, w1;
            LD_A_K2(w0, w1, h_base, W_WO0, 32, m, 0u)
            FOR(wv, 4) K32(AT[wv][m], w0, o_all[wv][0], w1, o_all[wv][1])
        }
#endif
#else
        A8 key[4][2], val[2][4];
        FOR(c, 2) {
            ACC q[4], v[4];
            FOR(n, 4) { q[n] = ACC(0.0); v[n] = ACC(0.0); }
#if (C % 64) == 0
            [[unroll]] for (uint kq = 0u; kq < uint(C) / 64u; ++kq) {
                A8 k0, k1, k2, k3;
                B8 v0, v1, v2, v3;
                LD_A_K4(k0, k1, k2, k3, h_base, W_WQK0, C, c, kq)
                LD_T_K4(v0, v1, v2, v3, v_base, C, c, kq)
                FOR(n, 4) {
                    K32(q[n], k0, x[n][4u * kq],      k1, x[n][4u * kq + 1u])
                    K32(q[n], k2, x[n][4u * kq + 2u], k3, x[n][4u * kq + 3u])
                    K32(v[n], asA(x[n][4u * kq]),      v0, asA(x[n][4u * kq + 1u]), v1)
                    K32(v[n], asA(x[n][4u * kq + 2u]), v2, asA(x[n][4u * kq + 3u]), v3)
                }
            }
#else
            [[unroll]] for (uint kp = 0u; kp < uint(C) / 32u; ++kp) {
                A8 k0, k1;
                B8 v0, v1;
                LD_A_K2(k0, k1, h_base, W_WQK0, C, c, kp)
                LD_T_K2(v0, v1, v_base, C, c, kp)
                FOR(n, 4) {
                    K32(q[n], k0, x[n][2u * kp], k1, x[n][2u * kp + 1u])
                    K32(v[n], asA(x[n][2u * kp]), v0, asA(x[n][2u * kp + 1u]), v1)
                }
            }
#endif
            FOR(n, 4) { key[n][c] = q8a(q[n]); val[c][n] = q8a(v[n]); }
        }
        A8 wo0[MT], wo1[MT];
#if C <= 96
        FOR(mp, MT / 2u) LD_A_M2K2(wo0[2u * mp], wo1[2u * mp], wo0[2u * mp + 1u], wo1[2u * mp + 1u], h_base, W_WO0, mp)
#else
        FOR(m, MT) LD_A_K2(wo0[m], wo1[m], h_base, W_WO0, 32, m, 0u)
#endif
        run_attention_window(h_base, key, val, wo0, wo1, AT);
#endif
        WAVE_SYNC
    }

    // ---------------------------------------------------------------- r = x + attention * s1; y = r + MLP(r) * s2
    FOR(wv, 4) FOR(m, MT) {
#if RR2_LEAN
        ACC r;
        EL(i) r[i] = AT[wv][m][i] * f1;
        x[wv][m] = qmb(r);
#else
        EL(i) {
#if KIND == 2
            AT[wv][m][i] = fma(AT[wv][m][i], f1, float(xr[wv][m][i]));
#else
            AT[wv][m][i] = fma(AT[wv][m][i], f1, float(x[wv][m][i]));
#endif
        }
        x[wv][m] = qmb(AT[wv][m]);
#endif
    }
    [[unroll]] for (uint g = 0u; g < 4u; g += GRP) {
        ACC ML[GRP][MT];
#if RR2_LEAN
        FOR(m, MT) {
            const ACC b = bias(W_BU_F + 64u * m);
            FOR(j, GRP) EL(i) ML[j][m][i] = fma(AT[g + j][m][i], g2, ACT_SCALE * b[i]);
        }
#else
        FOR(m, MT) {
            ACC b = bias(W_BU_F + 64u * m);
            EL(i) b[i] *= ACT_SCALE;
            FOR(j, GRP) ML[j][m] = b;
        }
#endif
        [[dont_unroll]] for (uint br = 0u; br < NB; ++br) {
            const uint64_t b_base = pc.weight_addr + uint64_t(BRANCH * br);
            W64_MB h[GRP][2];
            FOR(c, 2) {
                ACC a[GRP];
                const ACC b = biasBase(b_base, W_BD0_F + 64u * c);
                FOR(j, GRP) a[j] = b;
#if (C % 64) == 0
                [[unroll]] for (uint kq = 0u; kq < uint(C) / 64u; ++kq) {
                    W64_MA a0, a1, a2, a3;
                    LD_A_K4(a0, a1, a2, a3, b_base, W_WD0, C, c, kq)
                    FOR(j, GRP) {
                        K32(a[j], a0, x[g + j][4u * kq],      a1, x[g + j][4u * kq + 1u])
                        K32(a[j], a2, x[g + j][4u * kq + 2u], a3, x[g + j][4u * kq + 3u])
                    }
                }
#else
                [[unroll]] for (uint kp = 0u; kp < uint(C) / 32u; ++kp) {
                    W64_MA a0, a1;
                    LD_A_K2(a0, a1, b_base, W_WD0, C, c, kp)
                    FOR(j, GRP) K32(a[j], a0, x[g + j][2u * kp], a1, x[g + j][2u * kp + 1u])
                }
#endif
                FOR(j, GRP) h[j][c] = actm(a[j]);
            }
#if C <= 96
            FOR(mp, MT / 2u) {
                W64_MA a00, a01, a10, a11;
                LD_A_M2K2(a00, a01, a10, a11, b_base, W_WU0, mp)
                FOR(j, GRP) {
                    K32(ML[j][2u * mp],      a00, h[j][0], a01, h[j][1])
                    K32(ML[j][2u * mp + 1u], a10, h[j][0], a11, h[j][1])
                }
            }
#else
            FOR(m, MT) {
                W64_MA a0, a1;
                LD_A_K2(a0, a1, b_base, W_WU0, 32, m, 0u)
                FOR(j, GRP) K32(ML[j][m], a0, h[j][0], a1, h[j][1])
            }
#endif
        }
        FOR(j, GRP) FOR(m, MT) {
#if RR2_LEAN
            EL(i) ML[j][m][i] *= f2;
#else
            EL(i) ML[j][m][i] = fma(ML[j][m][i], f2, AT[g + j][m][i]);
#endif
            x[g + j][m] = qmb(ML[j][m]);
        }
    }

    // ---------------------------------------------------------------- output tokens, 2x2 merge, guide image
#if defined(W64_A16) && W64_A16 && C == 96
    // Re-derive win_at/win_in after attention+MLP so live VGPRs stay <=252 (3 w/SIMD, 0 spills).
    win_find(x0, y0, ex, ey);
#endif
#if KIND != 2
    W64_MA wh[MT];
#if (C % 64) == 0
    [[unroll]] for (uint kq = 0u; kq < uint(C) / 64u; ++kq)
        LD_A_K4(wh[4u * kq], wh[4u * kq + 1u], wh[4u * kq + 2u], wh[4u * kq + 3u], pc.weight_addr, W_WH, C, 0u, kq)
#else
    [[unroll]] for (uint kp = 0u; kp < uint(C) / 32u; ++kp)
        LD_A_K2(wh[2u * kp], wh[2u * kp + 1u], pc.weight_addr, W_WH, C, 0u, kp)
#endif
    emit_outputs(x0, y0, ex, ey, hx, hy, outOff, mrgOff, gInOff, gEncOff, gOutOff, gHalfOff, s0, win_at, win_in, win_whole, x, wh);
#else
    emit_outputs(x0, y0, ex, ey, hx, hy, outOff, mrgOff, gInOff, gEncOff, gOutOff, gHalfOff, s0, win_at, win_in, win_whole, x);
#endif
#ifdef W64_FLOW
    flowSignalWg(wg);
#endif
}
