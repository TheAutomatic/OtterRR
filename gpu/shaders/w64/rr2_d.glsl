// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/d3d12/rr2_d.hlsl, engine/d3d12/rr64.hlsli,
// and engine/d3d12/w64.hlsli (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Preset F 128- and 160-channel stages (enc3-enc5, dec4_0, dec4_1, dec3_0, dec3_1) for RDNA 4
// Wave64 using GL_KHR_cooperative_matrix: one 8x8-token window per workgroup of WAVES (4)
// cooperating 64-lane subgroups sharing intermediates through LDS (SM).
//
// Notes:
// - SM byte sizes (uint = 4 B):
//     C=128 (NH=4, NB=16, RB=8, RC=4, SLOTS=8):   512*8  + 16*128 + 256 = 6400 uint = 25600 B
//     C=160 (NH=8, NB=20, RB=10, RC=5, SLOTS=10): 512*10 + 16*160 + 256 = 7936 uint = 31744 B
//   Both fit <= 31744 B (2 workgroups per CU on gfx1201).
// - Attention scores are computed directly in registers for all 4x4 (kt, wv) pairs using the
//   9 unique distance-invariant position-bias tiles (POS(kt, wv)) with zero score LDS
//   round-trip or barrier inside the head loop.
// - Every BDA weight/arena load and loop-end prefetch is strictly bounds-guarded (unlike D3D12
//   SRV/UAVs, Vulkan BDA does not silently clamp out-of-bounds accesses).
// - Caller includes a stage header (stages/rr2_stage_*.h), optionally defines W64_FLOW,
//   WAVES, RB, RC, HC, or ACT_OPS, then includes this file.

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_float_e4m3 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_GOOGLE_include_directive : require

#include "w64_common.glsl"

W64_PUSH_CONSTANTS;

#ifdef W64_FLOW
#define FLOW_W int(W64_PRM(W64_P_EX))
#define FLOW_H int(W64_PRM(W64_P_EY))
#include "flow64.glsl"
#endif

#ifndef WAVES
#define WAVES 4
#endif
#if defined(W64_A16) && W64_A16
#ifndef RB
#define RB 4                         // MLP branches between two exchanges (4 slots = 16 KiB FP16 LDS)
#endif
#ifndef RC
#define RC 2                         // branches whose hidden values a wave holds at a time
#endif
#ifndef HC
#define HC 4                         // attention heads accumulated per output-projection pass
#endif
#else
#ifndef RB
#define RB (NB / 2)                  // MLP branches between two exchanges
#endif
#ifndef RC
#define RC (RB / 2)                  // branches whose hidden values and weights a wave holds at a time
#endif
#ifndef HC
#define HC 4                         // attention heads accumulated per output-projection step
#endif
#endif

#if (KIND != 0 && KIND != 2 && KIND != 3) || (C != 128 && C != 160) || (2 * RB) % WAVES || WAVES % 2 || NB % RB || RB % RC || (NH % HC) != 0
#error rr2_d.glsl: expected a 128- or 160-channel stage (enc3-enc5, dec4_0, dec4_1, dec3_0, dec3_1)
#endif

layout(local_size_x = 64 * WAVES) in;

const uint P = uint(WAVES);
const uint MT = uint(C) / 16u;
const uint MO = (MT + P - 1u) / P;
const uint HEADS = (uint(NH) + P - 1u) / P;
const uint UNITS = (2u * uint(RB)) / P;

const uint HEAD = W_WQK1 - W_WQK0;
const uint HEADX = W_WVT1 - W_WVT0;
const uint BRANCH = W_WD1 - W_WD0;

// Shared memory: a tile (16 tokens of slice wv, 16 channels) is 64 uint words (1 word per lane).
//   O: attention head outputs, then MLP hidden values (or KIND==2 expanded tokens);
//   X: KIND==2 expanded low tokens, then r, then stage output rows for guide head / 2x2 merge;
//   H: guide head's 4 floats per token, then guide output for 2x2 halving.
#if defined(W64_A16) && W64_A16
// FP16 LDS layout: each tile (16x16 fp16) is 128 uints (2 uints/lane).
//   SLOTS = 4 -> AT_O = 4096 uints (16 KiB); AT_X = 32 * C uints (16 KiB C=128 / 20 KiB C=160);
//   AT_H aliases AT_O (dead after MLP GROUP_SYNC) -> 32,768 B (C=128, 2 WG/CU) / 36,864 B (C=160).
#define SLOTS 4
#define AT_O 0u
#define AT_X (1024u * uint(SLOTS))
#define AT_H AT_O
shared uint SM[1024 * SLOTS + 32 * C];
#else
#if NH > RB
#define SLOTS NH
#else
#define SLOTS RB
#endif
#define AT_O 0u
#define AT_X (512u * uint(SLOTS))
#define AT_H (AT_X + 16u * uint(C))
shared uint SM[512 * SLOTS + 16 * C + 256];
#endif

#define GROUP_SYNC memoryBarrierShared(); barrier();
#define WAVE_SYNC  subgroupMemoryBarrierShared(); subgroupBarrier();

#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define A8  coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define B8  coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#if defined(W64_A16) && W64_A16
#define W64_MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define W64_MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#else
#define W64_MA A8
#define W64_MB B8
#endif
#define FOR(i, n) [[unroll]] for (uint i = 0u; i < uint(n); ++i)
#define EL(i)     [[unroll]] for (int i = 0; i < 4; ++i)
#define ROLLED(i, n) [[dont_unroll]] for (uint i = 0u; i < uint(n); ++i)
#define K32(acc, a0, b0, a1, b1) { (acc) = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); }

// Subgroup-uniform ownership test for channel tile j (always true when MT % P == 0).
#define OWN(j) if (MT % P == 0u || (j) + 1u < MO || P * (j) + pw < MT)
#define TILE(base, m, wv)    SM[lane + ((base) + 64u * (4u * (m) + (wv)))]
#define OWNTILE(base, j, wv) SM[lane + own64 + ((base) + 64u * (4u * P * (j) + (wv)))]

// gfx12 Wave64 16x16 matrix lane mapping: rows cb..cb+3 of column col for ACC and B8;
// columns cb..cb+3 of row col for A8.
uint lane, col, cb;

#include "rr2_win.glsl"

// Paired weight tile loaders (Spec 2B: 8B uvec2 / 16B uvec4): SGPR64 base + compile-time offset folds to saddr + imm.
#define RW (4u * col + (cb >> 2u))
#define LD_A_K2(a0, a1, p64, base, k, mt, kp) { \
    const uvec2 w64p_ = W64W8V2((p64) + uint64_t((base) + 512u * ((mt) * (uint(k) / 32u) + (kp)))).v[RW]; \
    (a0) = tileA(w64p_.x); (a1) = tileA(w64p_.y); \
}
#define LD_A_K4(a0, a1, a2, a3, p64, base, k, mt, kq) { \
    const uvec4 w64p_ = W64W8V4((p64) + uint64_t((base) + 1024u * ((mt) * (uint(k) / 64u) + (kq)))).v[RW]; \
    (a0) = tileA(w64p_.x); (a1) = tileA(w64p_.y); (a2) = tileA(w64p_.z); (a3) = tileA(w64p_.w); \
}
#define LD_T_K2(b0, b1, p64, k, nt, kp) { \
    const uvec2 w64p_ = W64W8V2((p64) + uint64_t(W_WVT0 + 512u * ((nt) * (uint(k) / 32u) + (kp)))).v[RW]; \
    (b0) = tileB(w64p_.x); (b1) = tileB(w64p_.y); \
}
#define LD_T_K4(b0, b1, b2, b3, p64, k, nt, kq) { \
    const uvec4 w64p_ = W64W8V4((p64) + uint64_t(W_WVT0 + 1024u * ((nt) * (uint(k) / 64u) + (kq)))).v[RW]; \
    (b0) = tileB(w64p_.x); (b1) = tileB(w64p_.y); (b2) = tileB(w64p_.z); (b3) = tileB(w64p_.w); \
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
W64_MA tileA(uint w) { return tileA(uintBitsToFloate4m3EXT(unpack8(w))); }
W64_MB tileB(uint w) { return tileB(uintBitsToFloate4m3EXT(unpack8(w))); }
W64_MA asA(W64_MB b) { W64_MA a; EL(i) a[i] = b[i]; return a; }
W64_MB asB(W64_MA a) { W64_MB b; EL(i) b[i] = a[i]; return b; }
W64_MB qmb(ACC a) {
    W64_MB b;
    EL(i) b[i] = float16_t(a[i]);
    return b;
}
W64_MA qma(ACC a) { return asA(qmb(a)); }
uvec2 q16u(ACC a) {
    return uvec2(packFloat2x16(f16vec2(float16_t(a[0]), float16_t(a[1]))),
                 packFloat2x16(f16vec2(float16_t(a[2]), float16_t(a[3]))));
}
uvec2 q16u(vec4 v) {
    return uvec2(packFloat2x16(f16vec2(float16_t(v.x), float16_t(v.y))),
                 packFloat2x16(f16vec2(float16_t(v.z), float16_t(v.w))));
}
W64_MB tileBH(uvec2 u) {
    const f16vec2 lo = unpackFloat2x16(u.x);
    const f16vec2 hi = unpackFloat2x16(u.y);
    W64_MB b;
    b[0] = lo.x; b[1] = lo.y; b[2] = hi.x; b[3] = hi.y;
    return b;
}
vec4 e16(uvec2 u) {
    return vec4(unpackFloat2x16(u.x), unpackFloat2x16(u.y));
}
#else
A8 tileA(fe4m3vec4 v) { A8 a; EL(i) a[i] = v[i]; return a; }
B8 tileB(fe4m3vec4 v) { B8 b; EL(i) b[i] = v[i]; return b; }
A8 tileA(uint w)      { return tileA(uintBitsToFloate4m3EXT(unpack8(w))); }
B8 tileB(uint w)      { return tileB(uintBitsToFloate4m3EXT(unpack8(w))); }
A8 asA(B8 b)          { A8 a; EL(i) a[i] = b[i]; return a; }
B8 asB(A8 a)          { B8 b; EL(i) b[i] = a[i]; return b; }
#endif

ACC biasBase(uint64_t p64, uint at_bytes) {
    const vec4 v = W64W32V(p64 + uint64_t(at_bytes)).v[cb >> 2u];
    ACC a;
    EL(i) a[i] = v[i];
    return a;
}
ACC bias(uint at_bytes) {
    return biasBase(pc.weight_addr, at_bytes);
}

// FP32 -> E4M3FN satfinite via w64_qe4_pair32() from w64_common.glsl.
fe4m3vec2 q82(vec2 v) {
    return w64_qe4_pair32(v);
}
B8 q8b(ACC a) {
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
uint pack4(B8 b) {
    return pack32(floate4m3BitsToUintEXT(fe4m3vec4(b[0], b[1], b[2], b[3])));
}
uint q8u(ACC a) {
    const B8 b = q8b(a);
    return pack4(b);
}
uint q8u(vec4 v) {
    const fe4m3vec2 t0 = q82(v.xy);
    const fe4m3vec2 t1 = q82(v.zw);
    return pack32(floate4m3BitsToUintEXT(fe4m3vec4(t0.x, t0.y, t1.x, t1.y)));
}
vec4 e4(uint w) {
    const fe4m3vec4 v = uintBitsToFloate4m3EXT(unpack8(w));
    return vec4(v.x, v.y, v.z, v.w);
}
vec2 unhalf(uint w) { return unpackHalf2x16(w); }
uvec2 h4(vec4 v) {
    return uvec2(packFloat2x16(f16vec2(v.xy)), packFloat2x16(f16vec2(v.zw)));
}
vec4 guideAt(uint off, int x, int y, int w) {
    const uint bo = off + uint(y * w + x) * 8u;
    const uvec2 a = W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0];
    return vec4(unpackHalf2x16(a.x), unpackHalf2x16(a.y));
}
float sig1(float v) { return 1.0 / (exp2(v * -1.4426950216293335) + 1.0); }
vec3 sig3(vec3 v)   { return 1.0 / (exp2(v * -1.4426950216293335) + 1.0); }

// Reuse shared FP32 activation and cubic softmax; default ACT_OPS=4 matches d4r rr2_d.hlsl.
#ifndef ACT_OPS
#define ACT_OPS 4
#endif
#include "w64_math.glsl"

#if defined(W64_A16) && W64_A16
uvec2 act16u(ACC h) {
    const vec2 a0 = act2(vec2(h[0], h[1]));
    const vec2 a1 = act2(vec2(h[2], h[3]));
    return uvec2(packFloat2x16(f16vec2(float16_t(a0.x), float16_t(a0.y))),
                 packFloat2x16(f16vec2(float16_t(a1.x), float16_t(a1.y))));
}
#endif
uint act8u(ACC h) {
    const fe4m3vec2 t0 = q82(act2(vec2(h[0], h[1])));
    const fe4m3vec2 t1 = q82(act2(vec2(h[2], h[3])));
    return pack32(floate4m3BitsToUintEXT(fe4m3vec4(t0.x, t0.y, t1.x, t1.y)));
}
float columnSum(vec4 v) {
    float s = (v.x + v.y) + (v.z + v.w);
    s += subgroupShuffleXor(s, 32u);
    s += subgroupShuffleXor(s, 16u);
    return s;
}

void main() {
#if defined(W64_HALFBAND) && W64_HALFBAND
    const uvec2 wg = uvec2(gl_WorkGroupID.x, gl_WorkGroupID.y + W64_PRM(W64_P_WY_OFF));
#else
    const uvec2 wg = gl_WorkGroupID.xy;
#endif

    lane = gl_SubgroupInvocationID;
    col = lane & 15u;
    cb = ((lane & 16u) >> 1u) | ((lane & 32u) >> 3u);
    const uint pw = subgroupBroadcastFirst(gl_LocalInvocationIndex >> 6u);
    const uint own64 = 256u * pw;

    const int ex = int(W64_PRM(W64_P_EX));
    const int ey = int(W64_PRM(W64_P_EY));
    const int hx = ex / 2;
    const int hy = ey / 2;
    const uint inOff = W64_PRM(W64_P_IN_OFF);
    const uint skOff = W64_PRM(W64_P_SKIP_OFF);
    const uint outOff = W64_PRM(W64_P_OUT_OFF);
    const uint mrgOff = W64_PRM(W64_P_MRG_OFF);
    const uint gInOff = W64_PRM(W64_P_GUIDE_IN_OFF);
    const uint gEncOff = W64_PRM(W64_P_GUIDE_ENC_OFF);
    const uint gOutOff = W64_PRM(W64_P_GUIDE_OUT_OFF);
    const uint gHalfOff = W64_PRM(W64_P_GUIDE_HALF_OFF);
    const uint shift = W64_PRM(W64_P_SHIFT);
    const vec2 s01 = unhalf(W64_PRM(W64_P_S0_S1));
    const vec2 s23 = unhalf(W64_PRM(W64_P_S2_S3));
    const int x0 = 8 * int(wg.x) - int(shift & 0xffffu);
    const int y0 = 8 * int(wg.y) - int(shift >> 16u);
    const uint plane_b = uint(ex * ey) * 32u;
    const uint lplane_b = uint(hx * hy) * 32u;
    win_find(x0, y0, ex, ey);

    // Distance-invariant position bias: 9 unique (kt, wv) tiles cover all 16 pairs.
    const uint POSK[9] = uint[9](0u, 1u, 2u, 3u, 2u, 0u, 0u, 0u, 1u);
    const uint POSQ[9] = uint[9](0u, 0u, 0u, 0u, 1u, 1u, 2u, 3u, 2u);
#define POS(kt, wv) ((kt) >= (wv) ? ((kt) == 2u && (wv) == 1u ? 4u : (kt) - (wv)) : ((kt) == 1u && (wv) == 2u ? 8u : 4u + (wv) - (kt)))

#if defined(W64_A16) && W64_A16
#ifdef W64_FLOW
    flowWait(x0, y0);
#endif

    const float f1 = s01.y;
    const float f2 = s23.x / ACT_SCALE;
    const float g1 = 1.0 / f1;
    const float g2 = f1 / f2;
    const uint64_t ow_base = pc.weight_addr + uint64_t(512u * pw);
    const uint64_t ob_base = pc.weight_addr + uint64_t(64u * pw);

    // ---------------------------------------------------------------- block input [slice][channel tile] (FP16)
    W64_MB x[4][MT];
#if KIND != 2
    FOR(wv, 4) {
        const uint vo = inOff + (win_at[wv] << 2u) + cb;
        FOR(m, MT) x[wv][m] = tileB(W64ArenaE4V4(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane_b) + uint64_t(16u * (m & 1u))).v[0]);
    }
#else
    // KIND == 2: streamed W_WE expand into FP16 AT_X, then 2-pass wv exchange through AT_O (<= 2560 uints <= AT_X).
#define EXPANDED_H(wv) (AT_X + ((WIN_LY * 2u + (WIN_LX >> 1u)) * (2u * uint(C)) + (WIN_LX & 1u) * (uint(C) / 2u) + (cb >> 1u)) + ((WIN_DY(wv) >> 1u) * 8u * uint(C) + (WIN_DY(wv) & 1u) * uint(C)))
#define SKIP(wv, m)    (W64ArenaU32((pc.arena_addr + uint64_t(skOff + ((m) >> 1u) * plane_b + 16u * ((m) & 1u))) + uint64_t((win_at[wv] << 2u) + cb)).v[0])
    {
        const int X0 = x0 >> 1;
        const int Y0 = y0 >> 1;
        W64_MB lb[CL / 16];
        uint sk[4][MO];
        const uint lvo = inOff + uint(rr2_win_mirror(Y0 + int(col >> 2u), hy) * hx + rr2_win_mirror(X0 + int(col & 3u), hx)) * 32u + cb;
        FOR(kt, CL / 16) lb[kt] = tileB(W64ArenaE4V4(pc.arena_addr + uint64_t(lvo + (kt >> 1u) * lplane_b) + uint64_t(16u * (kt & 1u))).v[0]);
        FOR(wv, 4) FOR(j, MO) OWN(j) sk[wv][j] = SKIP(wv, P * j + pw);
        const uint64_t we_base = pc.weight_addr + uint64_t(16u * uint(CL) * pw);
        FOR(s, 4) {
            FOR(j, MO) OWN(j) {
                ACC a = biasBase(ob_base, W_BE_F + 64u * (MT * s + P * j));
#if (CL % 64) == 0
                FOR(kq, uint(CL) / 64u) {
                    W64_MA w0, w1, w2, w3;
                    LD_A_K4(w0, w1, w2, w3, we_base, W_WE, CL, MT * s + P * j, kq)
                    K32(a, w0, lb[4u * kq],      w1, lb[4u * kq + 1u]);
                    K32(a, w2, lb[4u * kq + 2u], w3, lb[4u * kq + 3u]);
                }
#else
                FOR(kp, uint(CL) / 32u) {
                    W64_MA w0, w1;
                    LD_A_K2(w0, w1, we_base, W_WE, CL, MT * s + P * j, kp)
                    K32(a, w0, lb[2u * kp], w1, lb[2u * kp + 1u]);
                }
#endif
                const uvec2 pk = q16u(a);
                const uint dst = AT_X + col * (2u * uint(C)) + 8u * (MT * s + P * j + pw) + (cb >> 1u);
                SM[dst]      = pk.x;
                SM[dst + 1u] = pk.y;
            }
        }
        GROUP_SYNC
        FOR(wh, 2) {
            FOR(w2, 2) {
                const uint wv = 2u * wh + w2;
                const uint eb = EXPANDED_H(wv);
                FOR(j, MO) OWN(j) {
                    const uint m = P * j + pw;
                    const uvec2 eu = uvec2(SM[eb + 8u * m], SM[eb + 8u * m + 1u]);
                    const uvec2 pk = q16u(fma(e4(sk[wv][j]), vec4(s23.y), e16(eu)));
                    const uint dst = AT_O + 128u * (2u * m + w2) + 2u * lane;
                    SM[dst]      = pk.x;
                    SM[dst + 1u] = pk.y;
                }
            }
            GROUP_SYNC
            FOR(w2, 2) FOR(m, MT) {
                const uint src = AT_O + 128u * (2u * m + w2) + 2u * lane;
                x[2u * wh + w2][m] = tileBH(uvec2(SM[src], SM[src + 1u]));
            }
            GROUP_SYNC
        }
    }
#endif

    // ---------------------------------------------------------------- attention: NH/HC passes of HC=4 heads through 4-slot FP16 AT_O
    ACC AT[4][MO];
    uint64_t hw_base = pc.weight_addr + uint64_t(HEAD * pw);
    uint64_t hv_base = pc.weight_addr + uint64_t(HEADX * pw);
    uint64_t uo_base = ow_base;
    ROLLED(q, uint(NH) / HC) {
        {
            W64_MA key[4][2];
            W64_MA val[2][4];
            FOR(c, 2) {
                ACC qk[4];
                FOR(n, 4) qk[n] = ACC(0.0);
#if (C % 64) == 0
                FOR(kq, uint(C) / 64u) {
                    W64_MA k0, k1, k2, k3;
                    LD_A_K4(k0, k1, k2, k3, hw_base, W_WQK0, C, c, kq)
                    FOR(n, 4) {
                        K32(qk[n], k0, x[n][4u * kq],      k1, x[n][4u * kq + 1u]);
                        K32(qk[n], k2, x[n][4u * kq + 2u], k3, x[n][4u * kq + 3u]);
                    }
                }
#else
                FOR(kp, uint(C) / 32u) {
                    W64_MA k0, k1;
                    LD_A_K2(k0, k1, hw_base, W_WQK0, C, c, kp)
                    FOR(n, 4) K32(qk[n], k0, x[n][2u * kp], k1, x[n][2u * kp + 1u]);
                }
#endif
                FOR(n, 4) key[n][c] = qma(qk[n]);
            }
            FOR(c, 2) {
                ACC vv[4];
                FOR(n, 4) vv[n] = ACC(0.0);
#if (C % 64) == 0
                FOR(kq, uint(C) / 64u) {
                    W64_MB v0, v1, v2, v3;
                    LD_T_K4(v0, v1, v2, v3, hv_base, C, c, kq)
                    FOR(n, 4) {
                        K32(vv[n], asA(x[n][4u * kq]),      v0, asA(x[n][4u * kq + 1u]), v1);
                        K32(vv[n], asA(x[n][4u * kq + 2u]), v2, asA(x[n][4u * kq + 3u]), v3);
                    }
                }
#else
                FOR(kp, uint(C) / 32u) {
                    W64_MB v0, v1;
                    LD_T_K2(v0, v1, hv_base, C, c, kp)
                    FOR(n, 4) K32(vv[n], asA(x[n][2u * kp]), v0, asA(x[n][2u * kp + 1u]), v1);
                }
#endif
                FOR(n, 4) val[c][n] = qma(vv[n]);
            }
            const uint at_h = AT_O + 1024u * pw + 2u * lane;
            FOR(wv, 4) {
                vec4 e[4];
                FOR(kt, 4) {
                    const uint t_pos = POS(kt, wv);
                    const vec4 bv = W64W32V(hw_base + uint64_t(W_BIAS0_F + (4u * POSK[t_pos] + POSQ[t_pos]) * 1024u)).v[RW];
                    ACC s;
                    EL(k) s[k] = bv[k];
                    K32(s, key[kt][0], asB(key[wv][0]), key[kt][1], asB(key[wv][1]));
                    EL(k) e[kt][k] = softmaxE(s[k]);
                }
                const float r = 1.0 / columnSum((e[0] + e[1]) + (e[2] + e[3]));
                W64_MB p[4];
                FOR(kt, 4) {
                    const vec4 ev = e[kt] * r;
                    p[kt][0] = float16_t(ev.x); p[kt][1] = float16_t(ev.y);
                    p[kt][2] = float16_t(ev.z); p[kt][3] = float16_t(ev.w);
                }
                FOR(c, 2) {
                    ACC a = ACC(0.0);
                    K32(a, val[c][0], p[0], val[c][1], p[1]);
                    K32(a, val[c][2], p[2], val[c][3], p[3]);
                    const uvec2 pk = q16u(a);
                    const uint dst = at_h + 128u * (2u * wv + c);
                    SM[dst]      = pk.x;
                    SM[dst + 1u] = pk.y;
                }
            }
        }
        if (q == 0u) {
            FOR(j, MO) OWN(j) {
                const ACC b = biasBase(ob_base, W_BO_F + 64u * P * j);
                const uint m = P * j + pw;
#if KIND == 2
                FOR(wv, 4) {
                    const uint eb = EXPANDED_H(wv);
                    const uvec2 eu = uvec2(SM[eb + 8u * m], SM[eb + 8u * m + 1u]);
                    const vec4 xv = fma(fma(e4(SKIP(wv, m)), vec4(s23.y), e16(eu)), vec4(g1), vec4(b[0], b[1], b[2], b[3]));
                    EL(k) AT[wv][j][k] = xv[k];
                }
#else
                FOR(wv, 4) {
                    const uint vo = (win_at[wv] << 2u) + cb;
                    const uint64_t ab = pc.arena_addr + uint64_t(inOff + (m >> 1u) * plane_b + 16u * (m & 1u));
                    const vec4 xv = fma(e4(W64ArenaU32(ab + uint64_t(vo)).v[0]), vec4(g1), vec4(b[0], b[1], b[2], b[3]));
                    EL(k) AT[wv][j][k] = xv[k];
                }
#endif
            }
        }
        GROUP_SYNC
        FOR(h, HC) {
            W64_MB oh[4][2];
            FOR(wv, 4) FOR(c, 2) {
                const uint src = AT_O + 1024u * h + 128u * (2u * wv + c) + 2u * lane;
                oh[wv][c] = tileBH(uvec2(SM[src], SM[src + 1u]));
            }
            FOR(j, MO) OWN(j) {
                W64_MA w0, w1;
                LD_A_K2(w0, w1, uo_base, W_WO0 + HEAD * h, 32, P * j, 0u)
                FOR(wv, 4) K32(AT[wv][j], w0, oh[wv][0], w1, oh[wv][1]);
            }
        }
        hw_base += uint64_t(HEAD * HC);
        hv_base += uint64_t(HEADX * HC);
        uo_base += uint64_t(HEAD * HC);
        if (uint(NH) / HC > 1u && q + 1u < uint(NH) / HC) GROUP_SYNC
    }
    GROUP_SYNC

    // ---------------------------------------------------------------- r = x + attn*s1; y = r + MLP(r)*s2 (FP16)
    ACC ML[4][MO];
    FOR(j, MO) OWN(j) {
        const ACC b = biasBase(ob_base, W_BU_F + 64u * P * j);
        const uint m = P * j + pw;
        FOR(wv, 4) {
            EL(k) ML[wv][j][k] = fma(AT[wv][j][k], g2, ACT_SCALE * b[k]);
            ACC r;
            EL(k) r[k] = AT[wv][j][k] * f1;
            const uvec2 pk = q16u(r);
            const uint dst = AT_X + 128u * (4u * m + wv) + 2u * lane;
            SM[dst]      = pk.x;
            SM[dst + 1u] = pk.y;
        }
    }
    GROUP_SYNC
    uint64_t bw_base = pc.weight_addr + uint64_t(BRANCH * (pw >> 1u) + 16u * uint(C) * (pw & 1u));
    uint64_t bb_base = pc.weight_addr + uint64_t(BRANCH * (pw >> 1u) + 64u * (pw & 1u));
    uint64_t uw_base = ow_base;
    ROLLED(r, NB / RB) {
        {
            W64_MB y[4][MT];
            FOR(wv, 4) FOR(m, MT) {
                const uint src = AT_X + 128u * (4u * m + wv) + 2u * lane;
                y[wv][m] = tileBH(uvec2(SM[src], SM[src + 1u]));
            }
            uint to = AT_O + 1024u * (pw >> 1u) + 128u * (pw & 1u) + 2u * lane;
            ROLLED(i, UNITS) {
                const ACC bd = biasBase(bb_base, W_BD0_F);
                ACC a[4];
                FOR(wv, 4) a[wv] = bd;
#if (C % 64) == 0
                FOR(kq, uint(C) / 64u) {
                    W64_MA w0, w1, w2, w3;
                    LD_A_K4(w0, w1, w2, w3, bw_base, W_WD0, C, 0u, kq)
                    FOR(wv, 4) {
                        K32(a[wv], w0, y[wv][4u * kq],      w1, y[wv][4u * kq + 1u]);
                        K32(a[wv], w2, y[wv][4u * kq + 2u], w3, y[wv][4u * kq + 3u]);
                    }
                }
#else
                FOR(kp, uint(C) / 32u) {
                    W64_MA w0, w1;
                    LD_A_K2(w0, w1, bw_base, W_WD0, C, 0u, kp)
                    FOR(wv, 4) K32(a[wv], w0, y[wv][2u * kp], w1, y[wv][2u * kp + 1u]);
                }
#endif
                FOR(wv, 4) {
                    const uvec2 pk = act16u(a[wv]);
                    const uint dst = to + 256u * wv;
                    SM[dst]      = pk.x;
                    SM[dst + 1u] = pk.y;
                }
                bw_base += uint64_t(BRANCH * (P / 2u));
                bb_base += uint64_t(BRANCH * (P / 2u));
                to += 1024u * (P / 2u);
            }
        }
        GROUP_SYNC
        uint so = AT_O + 2u * lane;
        ROLLED(q, RB / RC) {
            W64_MB h[RC][4][2];
            FOR(b, RC) FOR(wv, 4) FOR(c, 2) {
                const uint src = so + 1024u * b + 128u * (2u * wv + c);
                h[b][wv][c] = tileBH(uvec2(SM[src], SM[src + 1u]));
            }
            FOR(b, RC) FOR(j, MO) OWN(j) {
                W64_MA w0, w1;
                LD_A_K2(w0, w1, uw_base, W_WU0 + BRANCH * b, 32, P * j, 0u)
                FOR(wv, 4) K32(ML[wv][j], w0, h[b][wv][0], w1, h[b][wv][1]);
            }
            uw_base += uint64_t(BRANCH * RC);
            so += 1024u * RC;
        }
        if (NB / RB > 1 || KIND != 2) GROUP_SYNC
    }

    // ---------------------------------------------------------------- stage output tokens (E4M3 Arena); FP16 merge/guide rows
    uint row[4];
    FOR(wv, 4) {
        const uint t = w64_inter(16u * wv + col);
        const uint tx2 = t & 7u;
        const uint ty2 = t >> 3u;
        const uint vo = (win_at[wv] << 2u) + cb;
        const uint mr = (ty2 >> 1u) < 2u ? 2u * (tx2 >> 1u) + (ty2 >> 1u) : 8u + 2u * (tx2 >> 1u) + (ty2 >> 1u) - 2u;
        row[wv] = AT_X + mr * (2u * uint(C)) + (2u * (ty2 & 1u) + (tx2 & 1u)) * (uint(C) / 2u) + (cb >> 1u);
        FOR(j, MO) OWN(j) {
            const uint m = P * j + pw;
            ACC yv;
            EL(k) yv[k] = ML[wv][j][k] * f2;
            const uint w = q8u(yv);
            const uint64_t ab = pc.arena_addr + uint64_t(outOff + (m >> 1u) * plane_b + 16u * (m & 1u));
            [[branch]] if (win_whole) {
                W64ArenaU32(ab + uint64_t(vo)).v[0] = w;
            } else if (win_in[wv]) {
                W64ArenaU32(ab + uint64_t(vo)).v[0] = w;
            }
#if KIND != 2
            const uvec2 pk = q16u(yv);
            SM[row[wv] + 8u * m]      = pk.x;
            SM[row[wv] + 8u * m + 1u] = pk.y;
#endif
        }
    }

#if KIND != 2
    {
        W64_MA wh[MT];
#if (C % 64) == 0
        FOR(kq, uint(C) / 64u) LD_A_K4(wh[4u * kq], wh[4u * kq + 1u], wh[4u * kq + 2u], wh[4u * kq + 3u], pc.weight_addr, W_WH, C, 0u, kq)
#else
        FOR(kp, uint(C) / 32u) LD_A_K2(wh[2u * kp], wh[2u * kp + 1u], pc.weight_addr, W_WH, C, 0u, kp)
#endif
        const ACC bh = bias(W_BH_F);
        GROUP_SYNC
        FOR(wv, 4) if (wv % P == pw) {
            ACC v = bh;
            W64_MB w[MT];
            FOR(kt, MT) w[kt] = tileBH(uvec2(SM[row[wv] + 8u * kt], SM[row[wv] + 8u * kt + 1u]));
            [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                K32(v, wh[kt], w[kt], wh[kt + 1u], w[kt + 1u]);
            }
            const uint t = w64_inter(16u * wv + col);
            if (lane < 16u) FOR(i, 4) SM[AT_H + 4u * t + i] = floatBitsToUint(v[i]);
        }
        GROUP_SYNC
    }
    // ---------------------------------------------------------------- guide image (wave 0, 1 token/lane)
    [[branch]] if (pw == 0u) {
        const int tx = x0 + int(lane & 7u);
        const int ty = y0 + int(lane >> 3u);
        const bool in_ = win_whole || (tx >= 0 && ty >= 0 && tx < ex && ty < ey);
        vec4 o4 = vec4(0.0);
        if (in_) {
            vec4 h;
            FOR(i, 4) h[i] = uintBitsToFloat(SM[AT_H + 4u * lane + i]);
            const vec4 gate = vec4(sig3(h.xyz) * s01.x, 0.0);
#if KIND == 3
            const int bx = tx <= 0 ? 0 : (tx - 1) >> 1;
            const int by = ty <= 0 ? 0 : (ty - 1) >> 1;
            const float wx = tx <= 0 ? 0.0 : ((tx & 1) != 0 ? 0.25 : 0.75);
            const float wy = ty <= 0 ? 0.0 : ((ty & 1) != 0 ? 0.25 : 0.75);
            const int x1 = min(bx + 1, hx - 1);
            const int y1 = min(by + 1, hy - 1);
            const vec4 up = mix(mix(guideAt(gInOff, bx, by, hx), guideAt(gInOff, x1, by, hx), wx),
                                mix(guideAt(gInOff, bx, y1, hx), guideAt(gInOff, x1, y1, hx), wx), wy);
            const float al = sig1(h.w);
            o4 = min(fma(guideAt(gEncOff, tx, ty, ex), vec4(1.0 - al), up * gate * al), vec4(65504.0));
#else
            o4 = min(guideAt(gInOff, tx, ty, ex) * gate, vec4(65504.0));
#endif
            const uint bo = gOutOff + uint(ty * ex + tx) * 8u;
            W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = h4(o4);
        }
#if CM
        FOR(i, 4) SM[AT_H + 4u * lane + i] = floatBitsToUint(o4[i]);
        WAVE_SYNC
        if (lane < 16u) {
            const uint mx = lane & 3u;
            const uint my = (lane >> 2u) & 3u;
            const uint t00 = AT_H + 4u * (16u * my + 2u * mx);
            const int gx = x0 + 2 * int(mx);
            const int gy = y0 + 2 * int(my);
            if (gx >= 0 && gy >= 0 && gx < ex && gy < ey && gx / 2 < hx && gy / 2 < hy) {
                vec4 g[4];
                FOR(k, 4) FOR(i, 4) g[k][i] = uintBitsToFloat(SM[t00 + 4u * ((k & 1u) + 8u * (k >> 1u)) + i]);
                const uvec2 hm = h4(0.25 * ((g[0] + g[1]) + (g[2] + g[3])));
                const uint bo = gHalfOff + uint((gy / 2) * hx + gx / 2) * 8u;
                W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = hm;
            }
        }
#endif
    }
#endif

#if KIND == 0 && CM
    // ---------------------------------------------------------------- 2x2 merge to next level (FP16 -> E4M3 Arena)
    {
        const uint MM = uint(CM) / 16u;
        const uint MG = (MM + P - 1u) / P;
        ACC a[MG];
        FOR(j, MG) if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) {
            a[j] = biasBase(ob_base, W_BM_F + 64u * P * j);
        }
        const uint at_m = AT_X + col * (2u * uint(C)) + (cb >> 1u);
        uint64_t mw_base = pc.weight_addr + uint64_t(64u * uint(C) * pw);
        ROLLED(kq, C / 16) {
            W64_MB g[4];
            FOR(ks, 4) {
                const uint src = at_m + 32u * kq + 8u * ks;
                g[ks] = tileBH(uvec2(SM[src], SM[src + 1u]));
            }
            FOR(j, MG) if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) {
                W64_MA w0, w1, w2, w3;
                LD_A_K4(w0, w1, w2, w3, mw_base, W_WM, 4 * C, P * j, 0u)
                K32(a[j], w0, g[0], w1, g[1]);
                K32(a[j], w2, g[2], w3, g[3]);
            }
            mw_base += 1024ul;
        }
        const uvec2 mxy = col < 8u ? uvec2(col >> 1u, col & 1u) : uvec2((col - 8u) >> 1u, 2u + (col & 1u));
        const int X = x0 / 2 + int(mxy.x);
        const int Y = y0 / 2 + int(mxy.y);
        const bool m_in = win_whole || (X >= 0 && Y >= 0 && X < hx && Y < hy);
        if (m_in) {
            const uint vo = uint(Y * hx + X) * 32u + cb;
            FOR(j, MG) if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) {
                const uint m = P * j + pw;
                const uint64_t ab = pc.arena_addr + uint64_t(mrgOff + (m >> 1u) * lplane_b + 16u * (m & 1u));
                W64ArenaU32(ab + uint64_t(vo)).v[0] = q8u(a[j]);
            }
        }
    }
#endif

#ifdef W64_FLOW
    flowSignalWg(wg);
#endif
#else
    // Prefetch first head's weights before waiting on producer windows.
    A8 wk[2][MT];
    B8 wv_[2][MT];
    ACC pos[9];
    uint64_t hw_base = pc.weight_addr + uint64_t(HEAD * pw);
    uint64_t hv_base = pc.weight_addr + uint64_t(HEADX * pw);
#if (C % 64) == 0
#define ASK_K { FOR(c, 2) FOR(kq, uint(C) / 64u) LD_A_K4(wk[c][4u * kq], wk[c][4u * kq + 1u], wk[c][4u * kq + 2u], wk[c][4u * kq + 3u], hw_base, W_WQK0, C, c, kq) }
#define ASK_V { FOR(c, 2) FOR(kq, uint(C) / 64u) LD_T_K4(wv_[c][4u * kq], wv_[c][4u * kq + 1u], wv_[c][4u * kq + 2u], wv_[c][4u * kq + 3u], hv_base, C, c, kq) }
#else
#define ASK_K { FOR(c, 2) FOR(kp, uint(C) / 32u) LD_A_K2(wk[c][2u * kp], wk[c][2u * kp + 1u], hw_base, W_WQK0, C, c, kp) }
#define ASK_V { FOR(c, 2) FOR(kp, uint(C) / 32u) LD_T_K2(wv_[c][2u * kp], wv_[c][2u * kp + 1u], hv_base, C, c, kp) }
#endif
#define ASK_POS { FOR(t, 9) { const vec4 bv = W64W32V(hw_base + uint64_t(W_BIAS0_F + (4u * POSK[t] + POSQ[t]) * 1024u)).v[RW]; EL(k) pos[t][k] = bv[k]; } }
    ASK_K
    ASK_V

#ifdef W64_FLOW
    flowWait(x0, y0);
#endif

    // r = x + attention * s1 and y = r + MLP(r) * s2 with x / s1 and r / s2 held in accumulators.
    const float f1 = s01.y;
    const float f2 = s23.x / ACT_SCALE;
    const float g1 = 1.0 / f1;
    const float g2 = f1 / f2;
    const uint64_t ow_base = pc.weight_addr + uint64_t(512u * pw); // wave's tiles in 32-input matrices
    const uint64_t ob_base = pc.weight_addr + uint64_t(64u * pw);  // wave's tiles in biases

    // ---------------------------------------------------------------- block input [slice][channel tile]
    B8 x[4][MT];
#if KIND != 2
    FOR(wv, 4) {
        const uint vo = inOff + (win_at[wv] << 2u) + cb;
        FOR(m, MT) x[wv][m] = tileB(W64ArenaE4V4(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane_b) + uint64_t(16u * (m & 1u))).v[0]);
    }
#else
    // KIND == 2: expand 16 low-res tokens to 4 sub-positions, x = dq(e) + dq(skip) * s3.
    // e stays in AT_X until the head sum starts from it; x goes through AT_O.
#define EXPANDED(wv) (AT_X + ((WIN_LY * 2u + (WIN_LX >> 1u)) * uint(C) + (WIN_LX & 1u) * (uint(C) / 4u) + (cb >> 2u)) + ((WIN_DY(wv) >> 1u) * 4u * uint(C) + (WIN_DY(wv) & 1u) * (uint(C) / 2u)))
#define SKIP(wv, m)  (W64ArenaU32((pc.arena_addr + uint64_t(skOff + ((m) >> 1u) * plane_b + 16u * ((m) & 1u))) + uint64_t((win_at[wv] << 2u) + cb)).v[0])
    {
        const int X0 = x0 >> 1;
        const int Y0 = y0 >> 1;
        B8 lb[CL / 16];
        uint sk[4][MO];
        const uint lvo = inOff + uint(rr2_win_mirror(Y0 + int(col >> 2u), hy) * hx + rr2_win_mirror(X0 + int(col & 3u), hx)) * 32u + cb;
        FOR(kt, CL / 16) lb[kt] = tileB(W64ArenaE4V4(pc.arena_addr + uint64_t(lvo + (kt >> 1u) * lplane_b) + uint64_t(16u * (kt & 1u))).v[0]);
        FOR(wv, 4) FOR(j, MO) OWN(j) sk[wv][j] = SKIP(wv, P * j + pw);
        const uint64_t we_base = pc.weight_addr + uint64_t(16u * uint(CL) * pw);
        FOR(s, 4) {
            A8 w[MO][CL / 16];
            ACC a[MO];
            FOR(j, MO) OWN(j) {
                a[j] = biasBase(ob_base, W_BE_F + 64u * (MT * s + P * j));
#if (CL % 64) == 0
                FOR(kq, uint(CL) / 64u) LD_A_K4(w[j][4u * kq], w[j][4u * kq + 1u], w[j][4u * kq + 2u], w[j][4u * kq + 3u], we_base, W_WE, CL, MT * s + P * j, kq)
#else
                FOR(kp, uint(CL) / 32u) LD_A_K2(w[j][2u * kp], w[j][2u * kp + 1u], we_base, W_WE, CL, MT * s + P * j, kp)
#endif
            }
            FOR(j, MO) OWN(j) {
                [[unroll]] for (uint kt = 0u; kt < uint(CL / 16); kt += 2u) {
                    K32(a[j], w[j][kt], lb[kt], w[j][kt + 1u], lb[kt + 1u]);
                }
                SM[AT_X + col * uint(C) + 4u * (MT * s + P * j + pw) + (cb >> 2u)] = q8u(a[j]);
            }
        }
        GROUP_SYNC
        FOR(wv, 4) {
            const uint eb = EXPANDED(wv);
            FOR(j, MO) OWN(j) {
                OWNTILE(AT_O, j, wv) = q8u(fma(e4(sk[wv][j]), vec4(s23.y), e4(SM[eb + 4u * (P * j + pw)])));
            }
        }
        GROUP_SYNC
        FOR(wv, 4) FOR(m, MT) x[wv][m] = tileB(TILE(AT_O, m, wv));
        GROUP_SYNC
    }
#endif

    // ---------------------------------------------------------------- attention: wave's assigned heads
    uint at = lane + 512u * pw;
    ROLLED(i, HEADS) if (uint(NH) % P == 0u || P * i + pw < uint(NH)) {
        A8 key[4][2];
        A8 val[2][4];
        FOR(c, 2) FOR(n, 4) {
            ACC q = ACC(0.0);
            [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                K32(q, wk[c][kt], x[n][kt], wk[c][kt + 1u], x[n][kt + 1u]);
            }
            key[n][c] = q8a(q);
        }
        ASK_POS
        FOR(c, 2) FOR(n, 4) {
            ACC v = ACC(0.0);
            [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                K32(v, asA(x[n][kt]), wv_[c][kt], asA(x[n][kt + 1u]), wv_[c][kt + 1u]);
            }
            val[c][n] = q8a(v);
        }
        hw_base += uint64_t(HEAD * P);
        if (HEADS > 1u && i + 1u < HEADS) ASK_K
        FOR(wv, 4) {
            vec4 e[4];
            FOR(kt, 4) {
                ACC s = pos[POS(kt, wv)];
                K32(s, key[kt][0], asB(key[wv][0]), key[kt][1], asB(key[wv][1]));
                EL(k) e[kt][k] = softmaxE(s[k]);
            }
            const float r = 1.0 / columnSum((e[0] + e[1]) + (e[2] + e[3]));
            B8 p[4];
            FOR(kt, 4) {
                const vec4 ev = e[kt] * r;
                const fe4m3vec2 t0 = q82(ev.xy);
                const fe4m3vec2 t1 = q82(ev.zw);
                p[kt][0] = t0.x; p[kt][1] = t0.y; p[kt][2] = t1.x; p[kt][3] = t1.y;
            }
            FOR(c, 2) {
                ACC a = ACC(0.0);
                K32(a, val[c][0], p[0], val[c][1], p[1]);
                K32(a, val[c][2], p[2], val[c][3], p[3]);
                SM[at + (AT_O + 64u * (2u * wv + c))] = q8u(a);
            }
        }
        hv_base += uint64_t(HEADX * P);
        at += 512u * P;
        if (HEADS > 1u && i + 1u < HEADS) ASK_V
    }

    // ---------------------------------------------------------------- sum over heads from residual
    ACC AT[4][MO];
    {
        A8 wo[HC][MO][2];
        uint xo[4][MO];
#if KIND == 2
        uint ex_[4][MO];
        FOR(wv, 4) {
            const uint eb = EXPANDED(wv);
            FOR(j, MO) OWN(j) {
                xo[wv][j] = SKIP(wv, P * j + pw);
                ex_[wv][j] = SM[eb + 4u * (P * j + pw)];
            }
        }
#else
        FOR(wv, 4) {
            const uint vo = (win_at[wv] << 2u) + cb;
            FOR(j, MO) OWN(j) {
                const uint m = P * j + pw;
                const uint64_t ab = pc.arena_addr + uint64_t(inOff + (m >> 1u) * plane_b + 16u * (m & 1u));
                xo[wv][j] = W64ArenaU32(ab + uint64_t(vo)).v[0];
            }
        }
#endif
        uint64_t uo_base = ow_base;
        uint so = lane;
#define ASK_O { FOR(h, HC) FOR(j, MO) OWN(j) LD_A_K2(wo[h][j][0], wo[h][j][1], uo_base, W_WO0 + HEAD * h, 32, P * j, 0u) }
        ASK_O
        GROUP_SYNC
        FOR(j, MO) OWN(j) {
            const ACC b = biasBase(ob_base, W_BO_F + 64u * P * j);
#if KIND == 2
            FOR(wv, 4) {
                const vec4 xv = fma(fma(e4(xo[wv][j]), vec4(s23.y), e4(ex_[wv][j])), vec4(g1), vec4(b[0], b[1], b[2], b[3]));
                EL(k) AT[wv][j][k] = xv[k];
            }
#else
            FOR(wv, 4) {
                const vec4 xv = fma(e4(xo[wv][j]), vec4(g1), vec4(b[0], b[1], b[2], b[3]));
                EL(k) AT[wv][j][k] = xv[k];
            }
#endif
        }
        ROLLED(q, uint(NH) / HC) {
            B8 o[HC][4][2];
            FOR(h, HC) FOR(wv, 4) FOR(c, 2) o[h][wv][c] = tileB(SM[so + (AT_O + 512u * h + 64u * (2u * wv + c))]);
            FOR(j, MO) OWN(j) FOR(h, HC) FOR(wv, 4) {
                K32(AT[wv][j], wo[h][j][0], o[h][wv][0], wo[h][j][1], o[h][wv][1]);
            }
            uo_base += uint64_t(HEAD * HC);
            so += 512u * HC;
            if (uint(NH) / HC > 1u && q + 1u < uint(NH) / HC) ASK_O
        }
    }

    // ---------------------------------------------------------------- r = x + attn*s1; y = r + MLP(r)*s2
    ACC ML[4][MO];                   // scaled by ACT_SCALE
    // Wave's hidden tiles: (branch, half) = (pw >> 1, pw & 1), stepping by WAVES / 2 branches.
    A8 wd[MT], wn[MT];
    ACC bd, bn;
    uint64_t bw_base = pc.weight_addr + uint64_t(BRANCH * (pw >> 1u) + 16u * uint(C) * (pw & 1u));
    uint64_t bb_base = pc.weight_addr + uint64_t(BRANCH * (pw >> 1u) + 64u * (pw & 1u));
#if (C % 64) == 0
#define ASK_D(b_dst, w_dst) { \
    b_dst = biasBase(bb_base, W_BD0_F); \
    FOR(kq, uint(C) / 64u) LD_A_K4(w_dst[4u * kq], w_dst[4u * kq + 1u], w_dst[4u * kq + 2u], w_dst[4u * kq + 3u], bw_base, W_WD0, C, 0u, kq) \
    bw_base += uint64_t(BRANCH * (P / 2u)); \
    bb_base += uint64_t(BRANCH * (P / 2u)); \
}
#else
#define ASK_D(b_dst, w_dst) { \
    b_dst = biasBase(bb_base, W_BD0_F); \
    FOR(kp, uint(C) / 32u) LD_A_K2(w_dst[2u * kp], w_dst[2u * kp + 1u], bw_base, W_WD0, C, 0u, kp) \
    bw_base += uint64_t(BRANCH * (P / 2u)); \
    bb_base += uint64_t(BRANCH * (P / 2u)); \
}
#endif
    ASK_D(bd, wd)
    FOR(j, MO) OWN(j) {
        const ACC b = biasBase(ob_base, W_BU_F + 64u * P * j);
        FOR(wv, 4) {
            EL(k) ML[wv][j][k] = fma(AT[wv][j][k], g2, ACT_SCALE * b[k]);
            ACC r;
            EL(k) r[k] = AT[wv][j][k] * f1;
            OWNTILE(AT_X, j, wv) = q8u(r);
        }
    }
    GROUP_SYNC
    uint64_t uw_base = ow_base;
    ROLLED(r, NB / RB) {
        {
            B8 y[4][MT];
            FOR(wv, 4) FOR(m, MT) y[wv][m] = tileB(TILE(AT_X, m, wv));
            uint to = lane + 512u * (pw >> 1u) + 64u * (pw & 1u);
            ROLLED(i, UNITS) {
                if (r + 1u < uint(NB / RB) || i + 1u < UNITS) ASK_D(bn, wn)
                FOR(wv, 4) {
                    ACC a = bd;
                    [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                        K32(a, wd[kt], y[wv][kt], wd[kt + 1u], y[wv][kt + 1u]);
                    }
                    SM[to + (AT_O + 128u * wv)] = act8u(a);
                }
                to += 512u * (P / 2u);
                if (r + 1u < uint(NB / RB) || i + 1u < UNITS) {
                    bd = bn;
                    FOR(kt, MT) wd[kt] = wn[kt];
                }
            }
        }
        A8 wu[RC][MO][2];
#define ASK_U { FOR(b, RC) FOR(j, MO) OWN(j) LD_A_K2(wu[b][j][0], wu[b][j][1], uw_base, W_WU0 + BRANCH * b, 32, P * j, 0u) }
        ASK_U
        uint so = lane;
        GROUP_SYNC
        ROLLED(q, RB / RC) {
            B8 h[RC][4][2];
            FOR(b, RC) FOR(wv, 4) FOR(c, 2) h[b][wv][c] = tileB(SM[so + (AT_O + 512u * b + 64u * (2u * wv + c))]);
            FOR(j, MO) OWN(j) FOR(b, RC) FOR(wv, 4) {
                K32(ML[wv][j], wu[b][j][0], h[b][wv][0], wu[b][j][1], h[b][wv][1]);
            }
            uw_base += uint64_t(BRANCH * RC);
            so += 512u * RC;
            if (RB / RC > 1 && q + 1u < uint(RB / RC)) ASK_U
        }
        // Barrier required before next r overwrites AT_O, and before KIND != 2 overwrites AT_X.
        if (NB / RB > 1 || KIND != 2) GROUP_SYNC
    }

    // ---------------------------------------------------------------- stage output tokens; merge rows
    uint row[4];
    FOR(wv, 4) {
        const uint t = w64_inter(16u * wv + col);
        const uint tx2 = t & 7u;
        const uint ty2 = t >> 3u;
        const uint vo = (win_at[wv] << 2u) + cb;
        const uint mr = (ty2 >> 1u) < 2u ? 2u * (tx2 >> 1u) + (ty2 >> 1u) : 8u + 2u * (tx2 >> 1u) + (ty2 >> 1u) - 2u;
        row[wv] = AT_X + mr * uint(C) + (2u * (ty2 & 1u) + (tx2 & 1u)) * (uint(C) / 4u) + (cb >> 2u);
        FOR(j, MO) OWN(j) {
            const uint m = P * j + pw;
            ACC yv;
            EL(k) yv[k] = ML[wv][j][k] * f2;
            const uint w = q8u(yv);
            const uint64_t ab = pc.arena_addr + uint64_t(outOff + (m >> 1u) * plane_b + 16u * (m & 1u));
            [[branch]] if (win_whole) {
                W64ArenaU32(ab + uint64_t(vo)).v[0] = w;
            } else if (win_in[wv]) {
                W64ArenaU32(ab + uint64_t(vo)).v[0] = w;
            }
#if KIND != 2
            SM[row[wv] + 4u * m] = w;
#endif
        }
    }

#if KIND != 2
    {
        A8 wh[MT];
#if (C % 64) == 0
        FOR(kq, uint(C) / 64u) LD_A_K4(wh[4u * kq], wh[4u * kq + 1u], wh[4u * kq + 2u], wh[4u * kq + 3u], pc.weight_addr, W_WH, C, 0u, kq)
#else
        FOR(kp, uint(C) / 32u) LD_A_K2(wh[2u * kp], wh[2u * kp + 1u], pc.weight_addr, W_WH, C, 0u, kp)
#endif
        const ACC bh = bias(W_BH_F);
        GROUP_SYNC
        FOR(wv, 4) if (wv % P == pw) {
            ACC v = bh;
            B8 w[MT];
            FOR(kt, MT) w[kt] = tileB(SM[row[wv] + 4u * kt]);
            [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                K32(v, wh[kt], w[kt], wh[kt + 1u], w[kt + 1u]);
            }
            const uint t = w64_inter(16u * wv + col);
            if (lane < 16u) FOR(i, 4) SM[AT_H + 4u * t + i] = floatBitsToUint(v[i]);
        }
        GROUP_SYNC
    }
    // ---------------------------------------------------------------- guide image (wave 0, 1 token/lane)
    [[branch]] if (pw == 0u) {
        const int tx = x0 + int(lane & 7u);
        const int ty = y0 + int(lane >> 3u);
        const bool in_ = win_whole || (tx >= 0 && ty >= 0 && tx < ex && ty < ey);
        vec4 o4 = vec4(0.0);
        if (in_) {
            vec4 h;
            FOR(i, 4) h[i] = uintBitsToFloat(SM[AT_H + 4u * lane + i]);
            const vec4 gate = vec4(sig3(h.xyz) * s01.x, 0.0);
#if KIND == 3
            const int bx = tx <= 0 ? 0 : (tx - 1) >> 1;
            const int by = ty <= 0 ? 0 : (ty - 1) >> 1;
            const float wx = tx <= 0 ? 0.0 : ((tx & 1) != 0 ? 0.25 : 0.75);
            const float wy = ty <= 0 ? 0.0 : ((ty & 1) != 0 ? 0.25 : 0.75);
            const int x1 = min(bx + 1, hx - 1);
            const int y1 = min(by + 1, hy - 1);
            const vec4 up = mix(mix(guideAt(gInOff, bx, by, hx), guideAt(gInOff, x1, by, hx), wx),
                                mix(guideAt(gInOff, bx, y1, hx), guideAt(gInOff, x1, y1, hx), wx), wy);
            const float al = sig1(h.w);
            o4 = min(fma(guideAt(gEncOff, tx, ty, ex), vec4(1.0 - al), up * gate * al), vec4(65504.0));
#else
            o4 = min(guideAt(gInOff, tx, ty, ex) * gate, vec4(65504.0));
#endif
            const uint bo = gOutOff + uint(ty * ex + tx) * 8u;
            W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = h4(o4);
        }
#if CM
        FOR(i, 4) SM[AT_H + 4u * lane + i] = floatBitsToUint(o4[i]);
        WAVE_SYNC
        if (lane < 16u) {
            const uint mx = lane & 3u;
            const uint my = (lane >> 2u) & 3u;
            const uint t00 = AT_H + 4u * (16u * my + 2u * mx);
            const int gx = x0 + 2 * int(mx);
            const int gy = y0 + 2 * int(my);
            if (gx >= 0 && gy >= 0 && gx < ex && gy < ey && gx / 2 < hx && gy / 2 < hy) {
                vec4 g[4];
                FOR(k, 4) FOR(i, 4) g[k][i] = uintBitsToFloat(SM[t00 + 4u * ((k & 1u) + 8u * (k >> 1u)) + i]);
                const uvec2 hm = h4(0.25 * ((g[0] + g[1]) + (g[2] + g[3])));
                const uint bo = gHalfOff + uint((gy / 2) * hx + gx / 2) * 8u;
                W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = hm;
            }
        }
#endif
    }
#endif

#if KIND == 0 && CM
    // ---------------------------------------------------------------- 2x2 merge to next level
    {
        const uint MM = uint(CM) / 16u;
        const uint MG = (MM + P - 1u) / P;
        ACC a[MG];
        FOR(j, MG) if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) {
            a[j] = biasBase(ob_base, W_BM_F + 64u * P * j);
        }
        const uint at_m = AT_X + col * uint(C) + (cb >> 2u);
        uint64_t mw_base = pc.weight_addr + uint64_t(64u * uint(C) * pw);
        A8 w[MG][4];
#define ASK_M { FOR(j, MG) if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) LD_A_K4(w[j][0], w[j][1], w[j][2], w[j][3], mw_base, W_WM, 4 * C, P * j, 0u) }
        ASK_M
        ROLLED(kq, C / 16) {
            B8 g[4];
            FOR(ks, 4) g[ks] = tileB(SM[at_m + 16u * kq + 4u * ks]);
            FOR(j, MG) if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) {
                K32(a[j], w[j][0], g[0], w[j][1], g[1]);
                K32(a[j], w[j][2], g[2], w[j][3], g[3]);
            }
            mw_base += 1024ul;
            if (kq + 1u < uint(C / 16)) ASK_M
        }
        const uvec2 mxy = col < 8u ? uvec2(col >> 1u, col & 1u) : uvec2((col - 8u) >> 1u, 2u + (col & 1u));
        const int X = x0 / 2 + int(mxy.x);
        const int Y = y0 / 2 + int(mxy.y);
        const bool m_in = win_whole || (X >= 0 && Y >= 0 && X < hx && Y < hy);
        if (m_in) {
            const uint vo = uint(Y * hx + X) * 32u + cb;
            FOR(j, MG) if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) {
                const uint m = P * j + pw;
                const uint64_t ab = pc.arena_addr + uint64_t(mrgOff + (m >> 1u) * lplane_b + 16u * (m & 1u));
                W64ArenaU32(ab + uint64_t(vo)).v[0] = q8u(a[j]);
            }
        }
    }
#endif

#ifdef W64_FLOW
    flowSignalWg(wg);
#endif
#endif  // W64_A16
}
