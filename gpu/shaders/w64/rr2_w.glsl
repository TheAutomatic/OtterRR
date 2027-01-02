// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/rr/rr2_w.comp and engine/rr/rr2_win.glsl
// (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Single-Wave64 (64 threads/window) C=32 block for OtterRR RDNA 4:
//   KIND == 4 : enc0   (fused rr2_gather64 + embed + block + guide head + optional W64_ENC0_MERGE)
//   KIND == 2 : dec0_0 (2x2 expand + skip + block)
//   KIND == 5 : dec0_1 (block + fused FP32 rr2_tail64 -> LT_TILE16 + optional dfn_out)
//
// Compile-time switches (define before including this file):
//   W64_STAGE_HEADER    - included stage header (e.g. "stages/rr2_stage_enc0.h")
//   W64_FOLD            - 1 enables both W64_QK16 and W64_VO folded C=32 attention
//   W64_QK16            - 1 enables RR2_QK16 (rank-16 QK projection) independently
//   W64_VO              - 1 enables RR2_VO (folded V*O projection) independently
//   W64_FLOW            - 1 enables 2D 3x3 window flow64 synchronization
//   W64_D3D_GUIDES      - 1 enables onr_guides.glsl GuideTab texture2D reads in enc0
//   W64_FAR             - 1 enables LT_FAR attention tile skip (distance W64_FAR_DIST, default 2)
//   W64_2WIN            - 1 (KIND==2||5) processes 2 adjacent horizontal 8x8 windows per Wave64 reusing weights
//   W64_ENC0_MERGE      - 1 (KIND==4) fuses enc1 2x2 stride-2 patch-merge into mrg_off
//   W64_SCORE_FP32      - 1 (default): full FP32 32-bit LDS score transpose (KVS[1280], 5120 B, 6 w/SIMD);
//                         0: packed f16x2 32-bit LDS transpose (KVS[640], 0-ULP vs HAC)
//   W64_DECUP_B32       - 0 (default): KIND==2 paired b64 XOR LDS (2-way); 1: b32 XOR LDS (1-way)
//   RR2_XF12            - optional compact 12-word XF layout (default XF16 matches rr2_stage_enc0.h)
//   RR2_LEAN            - 1 (default): fuse attention/MLP residuals (drops xr/rv/rr2_r16 live ranges)

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_float_e4m3 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_GOOGLE_include_directive : require

#define RR2_WAVE64 1
#ifndef RR2_LEAN
#define RR2_LEAN 1
#endif
#define RR2_TILE 1
#define NE 4
#define LB (((lane & 16u) >> 1u) | ((lane & 32u) >> 3u))

#ifndef W64_SCORE_FP32
#define W64_SCORE_FP32 1
#endif

#ifndef W64_DECUP_B32
#define W64_DECUP_B32 0
#endif

#if defined(W64_FOLD) && W64_FOLD
#ifndef W64_QK16
#define W64_QK16 1
#endif
#ifndef W64_VO
#define W64_VO 1
#endif
#endif

#ifndef RR2_QK16
#if defined(W64_QK16) && W64_QK16
#define RR2_QK16 1
#else
#define RR2_QK16 0
#endif
#endif

#ifndef RR2_VO
#if defined(W64_VO) && W64_VO
#define RR2_VO 1
#else
#define RR2_VO 0
#endif
#endif

#ifndef W64_FAR_DIST
#define W64_FAR_DIST 2u
#endif
#ifndef W64_FAR_DIST1
#define W64_FAR_DIST1 W64_FAR_DIST
#endif

#if defined(W64_FAR) && W64_FAR
#define W64_KEPT(hd, tile, kt) (((tile) + (((hd) == 0u) ? uint(W64_FAR_DIST) : uint(W64_FAR_DIST1)) > (kt)) && ((kt) + (((hd) == 0u) ? uint(W64_FAR_DIST) : uint(W64_FAR_DIST1)) > (tile)))
#else
#define W64_KEPT(hd, tile, kt) true
#endif

layout(local_size_x = 64) in;

#if defined(W64_A16) && W64_A16
#ifndef ACT_OPS
#define ACT_OPS 4
#endif
#endif

#include "w64_common.glsl"
#include "w64_math.glsl"

W64_PUSH_CONSTANTS;

#if defined(W64_FLOW) && W64_FLOW
#include "flow64.glsl"
#endif

#if !(KIND == 2 || KIND == 4 || KIND == 5) || CM != 0 || GUIDE != 0 || C != 32
#error "rr2_w.glsl: requires C=32 stage with KIND 2 (dec0_0), 4 (enc0), or 5 (dec0_1)"
#endif

#if defined(W64_ENC0_MERGE) && W64_ENC0_MERGE && KIND != 4
#error "W64_ENC0_MERGE is only valid for KIND == 4 (enc0)"
#endif

#if defined(W64_2WIN) && W64_2WIN && KIND == 4
#error "W64_2WIN is only valid for KIND == 2 (dec0_0) or KIND == 5 (dec0_1)"
#endif

#define MT (C / 16)

// --- Compact rounding & FP8 helpers (from d4r engine/rr/rr_exact.glsl) ---
int w64_mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
float16_t w64_hb(uint b) { return uint16BitsToFloat16(uint16_t(b)); }
uint w64_code(floate4m3_t v) { return uint(floate4m3BitsToUintEXT(v)); }
uint w64_pack4(floate4m3_t a, floate4m3_t b, floate4m3_t c, floate4m3_t d)
{
    return w64_code(a) | (w64_code(b) << 8u) | (w64_code(c) << 16u) | (w64_code(d) << 24u);
}
f16vec2 w64_e4pair(uint w, uint h)
{
    return f16vec2(uintBitsToFloate4m3EXT(h == 0u ? unpack8(w).xy : unpack8(w).zw));
}

#define W64_Q8(dst, src) \
    [[unroll]] for (int i_ = 0; i_ < NE; i_ += 2) { \
        const fe4m3vec2 t_ = w64_qe4_pair32(vec2((src)[i_], (src)[i_ + 1])); \
        (dst)[i_] = t_.x; (dst)[i_ + 1] = t_.y; \
    }
#define W64_ACT8(dst, h) \
    [[unroll]] for (int i_ = 0; i_ < NE; i_ += 2) { \
        const fe4m3vec2 t_ = w64_qe4_pair32(act2(vec2((h)[i_], (h)[i_ + 1]))); \
        (dst)[i_] = t_.x; (dst)[i_ + 1] = t_.y; \
    }

// --- Cooperative matrix aliases & tile loaders ---
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define A8  coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define B8  coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#if defined(W64_A16) && W64_A16
#define W64_MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define W64_MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define W64_QM(dst, src) \
    [[unroll]] for (int i_ = 0; i_ < NE; ++i_) (dst)[i_] = float16_t((src)[i_]);
#define W64_ACTM(dst, h) \
    [[unroll]] for (int i_ = 0; i_ < NE; i_ += 2) { \
        const vec2 a_ = act2(vec2((h)[i_], (h)[i_ + 1])); \
        (dst)[i_] = float16_t(a_.x); (dst)[i_ + 1] = float16_t(a_.y); \
    }
#else
#define W64_MA A8
#define W64_MB B8
#define W64_QM(dst, src) W64_Q8(dst, src)
#define W64_ACTM(dst, h) W64_ACT8(dst, h)
#endif
#define CMJ gl_CooperativeMatrixLayoutColumnMajor

#define W64_RW (4u * col + (LB >> 2u))
// Paired weight tile loaders (Spec 2B: 8B uvec2 / 16B uvec4; 0-instruction unpack in ACO for A8,
// proved 4-op bit-exact W8->A16 unpack via v_cvt_pk_f32_fp8 + v_cvt_pkrtz_f16_f32 for W64_A16).
#if defined(W64_A16) && W64_A16
#define W64_UNPACK_TILE8(dst, word) { \
    const fe4m3vec4 w64v_ = uintBitsToFloate4m3EXT(unpack8(word)); \
    [[unroll]] for (uint w64i_ = 0u; w64i_ < 4u; ++w64i_) (dst)[w64i_] = w64v_[w64i_]; \
}
#define W64_LD_M2_B8(d0, d1, p64, at) { \
    const uvec2 w64p_ = W64W8V2((p64) + uint64_t(at)).v[W64_RW]; \
    W64_UNPACK_TILE8(d0, w64p_.x) \
    W64_UNPACK_TILE8(d1, w64p_.y) \
}
#define W64_LD_M2K2_B8(d00, d01, d10, d11, p64, at) { \
    const uvec4 w64p_ = W64W8V4((p64) + uint64_t(at)).v[W64_RW]; \
    W64_UNPACK_TILE8(d00, w64p_.x) \
    W64_UNPACK_TILE8(d01, w64p_.y) \
    W64_UNPACK_TILE8(d10, w64p_.z) \
    W64_UNPACK_TILE8(d11, w64p_.w) \
}
#define W64_UNPACK_TILE(dst, word) { \
    const fe4m3vec4 w64e_ = uintBitsToFloate4m3EXT(unpack8(word)); \
    const f16vec2 w64lo_ = unpackFloat2x16(packHalf2x16(vec2(w64e_.xy))); \
    const f16vec2 w64hi_ = unpackFloat2x16(packHalf2x16(vec2(w64e_.zw))); \
    (dst)[0] = w64lo_.x; (dst)[1] = w64lo_.y; \
    (dst)[2] = w64hi_.x; (dst)[3] = w64hi_.y; \
}
#else
#define W64_UNPACK_TILE(dst, word) { \
    const fe4m3vec4 w64v_ = uintBitsToFloate4m3EXT(unpack8(word)); \
    [[unroll]] for (uint w64i_ = 0u; w64i_ < 4u; ++w64i_) (dst)[w64i_] = w64v_[w64i_]; \
}
#endif
#define W64_LD_K2_B(d0, d1, p64, at) { \
    const uvec2 w64p_ = W64W8V2((p64) + uint64_t(at)).v[W64_RW]; \
    W64_UNPACK_TILE(d0, w64p_.x) \
    W64_UNPACK_TILE(d1, w64p_.y) \
}
#define W64_LD_K2(d0, d1, at) W64_LD_K2_B(d0, d1, pc.weight_addr, at)
#define W64_LD_K4_B(d0, d1, d2, d3, p64, at) { \
    const uvec4 w64p_ = W64W8V4((p64) + uint64_t(at)).v[W64_RW]; \
    W64_UNPACK_TILE(d0, w64p_.x) \
    W64_UNPACK_TILE(d1, w64p_.y) \
    W64_UNPACK_TILE(d2, w64p_.z) \
    W64_UNPACK_TILE(d3, w64p_.w) \
}
#define W64_LD_K4(d0, d1, d2, d3, at) W64_LD_K4_B(d0, d1, d2, d3, pc.weight_addr, at)
#define W64_LD_M2_B(d0, d1, p64, at)               W64_LD_K2_B(d0, d1, p64, at)
#define W64_LD_M2K2_B(d00, d01, d10, d11, p64, at) W64_LD_K4_B(d00, d01, d10, d11, p64, at)
#define W64_LDBIAS(dst, p64, kt, wv) { \
    const vec4 bv_ = W64W32V((p64) + uint64_t(W_BIAS0_F + ((kt) * 4u + (wv)) * 1024u)).v[W64_RW]; \
    [[unroll]] for (int i_ = 0; i_ < NE; ++i_) (dst)[i_] = bv_[i_]; \
}
#define W64_K32(acc, a0, b0, a1, b1)  { (acc) = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); }

// --- Wave64 window address mapping (from d4r engine/rr/rr2_win.glsl) ---
#define W64_WIN_LX ((col & 1u) | ((col >> 2u) << 1u))
#define W64_WIN_LY (col & 2u)
#define W64_WIN_DY(wv) (((wv) & 1u) + 4u * ((wv) >> 1u))

void w64_win_find(int x0, int y0, int ex, int ey, uint col, out uint win_at[4], out bool win_in[4])
{
    [[branch]] if (x0 >= 0 && y0 >= 0 && x0 + 8 <= ex && y0 + 8 <= ey) {
        const uint l = (W64_WIN_LY != 0u ? 16u * uint(ex) : 0u) + 8u * W64_WIN_LX;
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            win_at[wv] = l + 8u * uint((y0 + int(W64_WIN_DY(wv))) * ex + x0);
            win_in[wv] = true;
        }
    } else {
        const int tx = x0 + int(W64_WIN_LX);
        const uint mx = 8u * uint(w64_mirror(tx, ex));
        const bool ix = (tx >= 0 && tx < ex);
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            const int ty = y0 + int(W64_WIN_LY + W64_WIN_DY(wv));
            win_at[wv] = uint(w64_mirror(ty, ey) * ex) * 8u + mx;
            win_in[wv] = ix && (ty >= 0 && ty < ey);
        }
    }
}

const uint W64_HEAD   = W_WQK1 - W_WQK0;
const uint W64_BRANCH = W_WD1 - W_WD0;
#if KIND == 4
const uint W64_EBRANCH = W_EWD1 - W_EWD0;
#endif

// Single-wave LDS ordering (no-op on RADV/ACO; required by Vulkan memory model).
#define W64_WAVE_SYNC subgroupMemoryBarrierShared();

// --- Shared memory allocation ---
// KIND==4 aliases packed f16x2 guide-head outputs into XF[512..639] (disjoint from W64_ENC0_MERGE
// XF[0..511]), keeping total LDS at 3072 B (XF12+pk16) or 5120 B (fp32, 6 w/SIMD; avoids 6144 B cliff).
// Two-window dec0 only. Keep the FP32 values and pad each 16-word row.
#if defined(W64_2WIN) && W64_2WIN && !defined(W64_FLOW) && (KIND == 2 || KIND == 5)
#define W64_SCORE_STRIDE 20u
#define W64_SCORE_PLANE 320u
#define W64_SCORE_WORDS 1600
#else
#define W64_SCORE_STRIDE 16u
#define W64_SCORE_PLANE 256u
#define W64_SCORE_WORDS 1280
#endif

#if KIND == 4
#if W64_SCORE_FP32
shared uint XF[1280];        // 5120 B: gather, FP32 KVS scores, then enc0_merge [0..511] + HD [512..639]
#elif defined(RR2_XF12)
shared uint XF[64 * 12];     // 3072 B: gather (XF12), pk16 KVS scores, then enc0_merge [0..511] + HD [512..639]
#else
shared uint XF[64 * 16];     // 4096 B: gather (XF16), pk16 KVS scores, then enc0_merge [0..511] + HD [512..639]
#endif
#define KVS XF
shared float16_t HD[64 * 4]; // Only referenced by unused rr2_guide() in rr2_gather64.glsl (DCE'd)
#elif KIND == 5
#if W64_SCORE_FP32
shared uint SM[W64_SCORE_WORDS];  // FP32 scores, then 768-word rr2_tail64 handoff
#else
shared uint SM[1024];        // 4096 B: pk16 KVS scores, then 768-word rr2_tail64 handoff
#endif
#define KVS SM
#else
#if W64_SCORE_FP32
shared uint KVS[W64_SCORE_WORDS]; // dec0_0 expansion [0..511], then FP32 scores
#else
shared uint KVS[640];        // 2560 B: dec0_0 expansion [0..511], then pk16 KVS scores
#endif
#endif

#if KIND == 4
#include "rr2_gather64.glsl"

// Guide-head tail reading packed f16x2 logits aliased in XF[512..639] (strict 0-ULP vs rr2_guide()).
void w64_guide_from_xf()
{
    const uint l = gl_SubgroupInvocationID;
    const uint ex = W64_PRM(W64_P_EX);
    const uint ey = W64_PRM(W64_P_EY);
    const float scale = float(uint16BitsToFloat16(uint16_t(W64_PRM(W64_P_S0_S1) & 0xffffu)));
    const vec2 s01 = unpackHalf2x16(XF[512u + 2u * l]);
    const float s2 = unpackHalf2x16(XF[512u + 2u * l + 1u]).x;
    const vec3 s = vec3(s01, s2);
    const vec3 g = 1.0 / (exp2(max(s, vec3(-80.0)) * uintBitsToFloat(0xBFB8AA3Bu)) + 1.0);
    const vec3 v = min(g_color * (g * scale), vec3(65504.0));

    const bool inside_pad = (g_pixel.x >= 0 && g_pixel.y >= 0 && g_pixel.x < int(ex) && g_pixel.y < int(ey));
    if (inside_pad) {
        const uint bo = W64_PRM(W64_P_GUIDE_OUT_OFF) + 8u * (ex * uint(g_pixel.y) + uint(g_pixel.x));
        W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = uvec2(
            packFloat2x16(f16vec2(float16_t(v.x), float16_t(v.y))),
            packFloat2x16(f16vec2(float16_t(v.z), 0.0hf)));
    }

    vec3 m = v + subgroupShuffleXor(v, 1u);
    m = (m + subgroupShuffleXor(m, 8u)) * 0.25;
    if ((l & 9u) == 0u && inside_pad) {
        const uint bo = W64_PRM(W64_P_GUIDE_HALF_OFF) + 8u * ((ex >> 1u) * (uint(g_pixel.y) >> 1u) + (uint(g_pixel.x) >> 1u));
        W64ArenaU32x2(pc.arena_addr + uint64_t(bo)).v[0] = uvec2(
            packFloat2x16(f16vec2(float16_t(m.x), float16_t(m.y))),
            packFloat2x16(f16vec2(float16_t(m.z), 0.0hf)));
    }
}
#elif KIND == 5
#include "rr2_tail64.glsl"
#endif

#if KIND == 4
void w64_embed_from_xf(uint lane, uint col, out W64_MB qx[4][MT])
{
#ifdef RR2_XF12
#define XKT 3u
#define XROW_W 12u
#else
#define XKT 4u
#define XROW_W 16u
#endif
    // Keep enc0's embedding MLP on native blue-noise-dithered E4M3 (matching NVIDIA's trained
    // dithered attribute distribution and E4M3-packed embed_w; matches A1.4 EMB8 stability on
    // recurrent DLAA), then quantize the FP32 residual X to W64_MB (FP16 under W64_A16).
    B8 fb[4][XKT];
    ACC X[4][MT];
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        [[unroll]] for (uint kt = 0u; kt < XKT; ++kt)
            coopMatLoad(fb[wv][kt], XF, wv * (16u * XROW_W) + 4u * kt, XROW_W, CMJ);
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
            const vec4 ebu_v = W64W32V(pc.weight_addr + uint64_t(W_EBU_F + 64u * m)).v[LB >> 2u];
            [[unroll]] for (int i = 0; i < NE; ++i)
                X[wv][m][i] = ACT_SCALE * ebu_v[i];
        }
    }
    W64_WAVE_SYNC
    [[unroll]] for (uint br = 0u; br < 2u; ++br) {
        const uint64_t eb_base = pc.weight_addr + uint64_t(W64_EBRANCH * br);
        A8 ewd[2][XKT], ewu0[MT], ewu1[MT];
        [[unroll]] for (uint kt = 0u; kt < XKT; ++kt)
#if defined(W64_A16) && W64_A16
            W64_LD_M2_B8(ewd[0][kt], ewd[1][kt], eb_base, W_EWD0 + 512u * kt)
        W64_LD_M2K2_B8(ewu0[0], ewu1[0], ewu0[1], ewu1[1], eb_base, W_EWU0)
#else
            W64_LD_M2_B(ewd[0][kt], ewd[1][kt], eb_base, W_EWD0 + 512u * kt)
        W64_LD_M2K2_B(ewu0[0], ewu1[0], ewu0[1], ewu1[1], eb_base, W_EWU0)
#endif
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            B8 Hb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                ACC h;
                const vec4 ebd_v = W64W32V(eb_base + uint64_t(W_EBD0_F + 64u * c)).v[LB >> 2u];
                [[unroll]] for (int i = 0; i < NE; ++i)
                    h[i] = ebd_v[i];
#ifdef RR2_XF12
                W64_K32(h, ewd[c][0], fb[wv][0], ewd[c][1], fb[wv][1])
                h = coopMatMulAdd(ewd[c][2], fb[wv][2], h);
#else
                [[unroll]] for (uint kt = 0u; kt < 4u; kt += 2u)
                    W64_K32(h, ewd[c][kt], fb[wv][kt], ewd[c][kt + 1u], fb[wv][kt + 1u])
#endif
                W64_ACT8(Hb[c], h)
            }
            [[unroll]] for (uint m = 0u; m < MT; ++m)
                W64_K32(X[wv][m], ewu0[m], Hb[0], ewu1[m], Hb[1])
        }
    }
#undef XKT
#undef XROW_W
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv)
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
            [[unroll]] for (int i = 0; i < NE; ++i) X[wv][m][i] *= (1.0 / ACT_SCALE);
            W64_QM(qx[wv][m], X[wv][m])
        }
}

#if defined(W64_ENC0_MERGE) && W64_ENC0_MERGE
// Fuse enc1's 2x2 stride-2 patch-merge directly from XF (holding enc0's fresh 32-ch FP8 tokens
// in raster order). Requires even enc0 window shifts so every 2x2 block stays in one 8x8 window.
void w64_enc0_merge_from_xf(uint lane, uint col, int x0, int y0, int ex, int ey, uint mrg_off, bool write_ok)
{
    const int hx = ex >> 1, hy = ey >> 1;
    const uint lplane_b = uint(hx * hy) * 32u;
    const uint px = col & 3u, py = col >> 2u;
    const int ox = (x0 >> 1) + int(px), oy = (y0 >> 1) + int(py);
    const bool in_out = write_ok && (ox >= 0 && oy >= 0 && ox < hx && oy < hy);

    B8 g[8];
    [[unroll]] for (uint kt = 0u; kt < 8u; ++kt) {
        const uint sx = (px << 1u) | ((kt >> 1u) & 1u);
        const uint sy = (py << 1u) | (kt >> 2u);
        const uint word = XF[((sy << 3u) | sx) * 8u + 4u * (kt & 1u) + (LB >> 2u)];
        [[unroll]] for (uint i = 0u; i < 4u; ++i)
            g[kt][i] = uintBitsToFloate4m3EXT(uint8_t(word >> (8u * i)));
    }
    const uint vo = mrg_off + uint(max(oy, 0) * hx + max(ox, 0)) * 32u + LB;
    [[unroll]] for (uint m = 0u; m < 4u; ++m) {
        ACC a;
        const vec4 bm_v = W64W32V(pc.weight_addr + uint64_t(W_ENC1_BM_F + 64u * m)).v[LB >> 2u];
        [[unroll]] for (int i = 0; i < NE; ++i)
            a[i] = bm_v[i];
        [[unroll]] for (uint kq = 0u; kq < 2u; ++kq) {
            A8 w0, w1, w2, w3;
            W64_LD_K4(w0, w1, w2, w3, W_ENC1_WM + 1024u * (m * 2u + kq))
            W64_K32(a, w0, g[4u * kq],      w1, g[4u * kq + 1u])
            W64_K32(a, w2, g[4u * kq + 2u], w3, g[4u * kq + 3u])
        }
        floate4m3_t tb[NE];
        [[unroll]] for (int i = 0; i < NE; i += 2) {
            const fe4m3vec2 q = w64_qe4_pair32(vec2(a[i], a[i + 1]));
            tb[i] = q.x; tb[i + 1] = q.y;
        }
        if (in_out) {
            W64ArenaU32(pc.arena_addr + uint64_t(vo + (m >> 1u) * lplane_b) + uint64_t(16u * (m & 1u))).v[0] =
                w64_pack4(tb[0], tb[1], tb[2], tb[3]);
        }
    }
}
#endif
#endif

// Score-tile helper slot index in KVS (5 slots for upper-triangle tiles; matches d4r SLOT macro).
#if W64_SCORE_FP32
#define W64_SLOT(hi, lo) (((hi) == (lo) + 1u && ((lo) & 1u) == 0u ? 4u : ((hi) - 2u) * 2u + (lo)) * W64_SCORE_PLANE)
#define W64_SCORE_PUT(slot, arr) { \
    const uint sl_ = (slot) + W64_SCORE_STRIDE * LB + col; \
    [[unroll]] for (int i_ = 0; i_ < NE; ++i_) \
        KVS[sl_ + W64_SCORE_STRIDE * uint(i_)] = floatBitsToUint((arr)[i_]); \
}
#define W64_SCORE_GET(slot, arr) { \
    const uint sl_ = (slot) + W64_SCORE_STRIDE * col + LB; \
    [[unroll]] for (int i_ = 0; i_ < NE; ++i_) \
        (arr)[i_] = uintBitsToFloat(KVS[sl_ + uint(i_)]); \
}
#else
#define W64_SLOT(hi, lo) (((hi) == (lo) + 1u && ((lo) & 1u) == 0u ? 4u : ((hi) - 2u) * 2u + (lo)) * 128u)
#define W64_SCORE_PUT(slot, arr) { \
    const uint sl_ = (slot) + col * 8u + (LB >> 1u); \
    KVS[sl_]      = packFloat2x16(f16vec2((arr)[0], (arr)[1])); \
    KVS[sl_ + 1u] = packFloat2x16(f16vec2((arr)[2], (arr)[3])); \
}
#define W64_SCORE_GET(slot, arr) { \
    const uint sl_ = (slot) + LB * 8u + (col >> 1u); \
    [[unroll]] for (int i_ = 0; i_ < NE; ++i_) { \
        const f16vec2 u_ = unpackFloat2x16(KVS[sl_ + 8u * uint(i_)]); \
        (arr)[i_] = float(((col & 1u) == 0u) ? u_.x : u_.y); \
    } \
}
#endif

// Run one attention head on one window's qx/xt -> accumulate into AT.
void w64_attn_head(uint lane, uint col, uint hd, W64_MB qx[4][MT], W64_MA xt[4][MT], inout ACC AT[4][MT])
{
#if RR2_QK16
#define QKC 1u
#else
#define QKC 2u
#endif
    const uint64_t h_base = pc.weight_addr + uint64_t(W64_HEAD * hd);
    const uint64_t v_base = pc.weight_addr + uint64_t((W_WVT1 - W_WVT0) * hd);
    W64_MA keys[4][QKC], values[2][4];
#if !RR2_VO
    W64_MA wo0[MT], wo1[MT];
#endif
    W64_MB allQ[4][QKC];
    [[unroll]] for (uint c = 0u; c < 2u; ++c) {
        W64_MB wvt[MT];
        W64_LD_K2_B(wvt[0], wvt[1], v_base, W_WVT0 + 512u * c)
        ACC v[4];
        [[unroll]] for (uint n = 0u; n < 4u; ++n)
            v[n] = coopMatMulAdd(xt[n][0], wvt[0], ACC(0.0));
        [[unroll]] for (uint n = 0u; n < 4u; ++n)
            v[n] = coopMatMulAdd(xt[n][1], wvt[1], v[n]);
        [[unroll]] for (uint n = 0u; n < 4u; ++n)
            W64_QM(values[c][n], v[n])
    }
    [[unroll]] for (uint c = 0u; c < QKC; ++c) {
        W64_MA wk[MT];
        W64_LD_K2_B(wk[0], wk[1], h_base, W_WQK0 + 512u * c)
        ACC a[4];
        [[unroll]] for (uint n = 0u; n < 4u; ++n)
            a[n] = coopMatMulAdd(wk[0], qx[n][0], ACC(0.0));
        [[unroll]] for (uint n = 0u; n < 4u; ++n)
            a[n] = coopMatMulAdd(wk[1], qx[n][1], a[n]);
        [[unroll]] for (uint n = 0u; n < 4u; ++n) {
            W64_QM(keys[n][c], a[n])
            [[unroll]] for (int i = 0; i < NE; ++i) allQ[n][c][i] = keys[n][c][i];
        }
    }
#if !RR2_VO
    W64_LD_M2K2_B(wo0[0], wo1[0], wo0[1], wo1[1], h_base, W_WO0)
#endif

    W64_WAVE_SYNC
    ACC near_bias[3];
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        if (wv > 0u) { memoryBarrierShared(); W64_WAVE_SYNC }
        W64_MB Pb[4];
        {
            float e[4][NE], sum = 0.0;
            [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
                if (!W64_KEPT(hd, wv, kt)) {
                    [[unroll]] for (int i = 0; i < NE; ++i) e[kt][i] = 0.0;
                    continue;
                }
                if (kt < wv) {
                    W64_SCORE_GET(W64_SLOT(wv, kt), e[kt])
                } else {
                    const bool own = (wv == 0u) || (kt == 2u && wv == 1u);
                    ACC c;
                    if (own) { W64_LDBIAS(c, h_base, kt, wv) }
                    else c = near_bias[kt - wv];
                    if (wv == 0u && kt < 3u) near_bias[kt] = c;
#if RR2_QK16
                    c = coopMatMulAdd(keys[kt][0], allQ[wv][0], c);
#else
                    W64_K32(c, keys[kt][0], allQ[wv][0], keys[kt][1], allQ[wv][1])
#endif
                    [[unroll]] for (int i = 0; i < NE; ++i) e[kt][i] = softmaxE(c[i]);
                    if (kt > wv) {
                        W64_SCORE_PUT(W64_SLOT(kt, wv), e[kt])
                    }
                }
                [[unroll]] for (int i = 0; i < NE; ++i) sum += e[kt][i];
            }
            sum += subgroupShuffleXor(sum, 32u);
            sum += subgroupShuffleXor(sum, 16u);
            const float r = 1.0 / sum;
            [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
#if defined(W64_A16) && W64_A16
                [[unroll]] for (int i = 0; i < NE; ++i) {
                    Pb[kt][i] = float16_t(e[kt][i] * r);
                }
#else
                [[unroll]] for (int i = 0; i < NE; i += 2) {
                    const fe4m3vec2 t_ = w64_qe4_pair32(vec2(e[kt][i], e[kt][i + 1]) * r);
                    Pb[kt][i] = t_.x; Pb[kt][i + 1] = t_.y;
                }
#endif
            }
        }
#if RR2_VO
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
                if (W64_KEPT(hd, wv, kt))
                    AT[wv][c] = coopMatMulAdd(values[c][kt], Pb[kt], AT[wv][c]);
            }
        }
#else
        W64_MB Ob[2];
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            ACC o = ACC(0.0);
            [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
                if (W64_KEPT(hd, wv, kt))
                    o = coopMatMulAdd(values[c][kt], Pb[kt], o);
            }
            W64_QM(Ob[c], o)
        }
        [[unroll]] for (uint m = 0u; m < MT; ++m)
            W64_K32(AT[wv][m], wo0[m], Ob[0], wo1[m], Ob[1])
#endif
    }
#undef QKC
}

// Compute attention over two windows reusing loaded wvt/wqk/wo weight tiles (Phase 2B-7).
#if defined(W64_2WIN) && W64_2WIN
void w64_attn_head_2win(uint lane, uint col, uint hd,
                        B8 qx0[4][MT], A8 xt0[4][MT], inout ACC AT0[4][MT],
                        B8 qx1[4][MT], A8 xt1[4][MT], inout ACC AT1[4][MT])
{
#if RR2_QK16
#define QKC 1u
#else
#define QKC 2u
#endif
    const uint64_t h_base = pc.weight_addr + uint64_t(W64_HEAD * hd);
    const uint64_t v_base = pc.weight_addr + uint64_t((W_WVT1 - W_WVT0) * hd);
    B8 wvt[2][MT];
    A8 wk[QKC][MT];
#if !RR2_VO
    A8 wo0[MT], wo1[MT];
#endif
    [[unroll]] for (uint c = 0u; c < 2u; ++c)
        W64_LD_K2_B(wvt[c][0], wvt[c][1], v_base, W_WVT0 + 512u * c)
    [[unroll]] for (uint c = 0u; c < QKC; ++c)
        W64_LD_K2_B(wk[c][0], wk[c][1], h_base, W_WQK0 + 512u * c)
#if !RR2_VO
    W64_LD_M2K2_B(wo0[0], wo1[0], wo0[1], wo1[1], h_base, W_WO0)
#endif
    [[unroll]] for (uint wi = 0u; wi < 2u; ++wi) {
        A8 keys[4][QKC], values[2][4];
        B8 allQ[4][QKC];
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            ACC v[4];
            [[unroll]] for (uint n = 0u; n < 4u; ++n) {
                if (wi == 0u) v[n] = coopMatMulAdd(xt0[n][0], wvt[c][0], ACC(0.0));
                else          v[n] = coopMatMulAdd(xt1[n][0], wvt[c][0], ACC(0.0));
            }
            [[unroll]] for (uint n = 0u; n < 4u; ++n) {
                if (wi == 0u) v[n] = coopMatMulAdd(xt0[n][1], wvt[c][1], v[n]);
                else          v[n] = coopMatMulAdd(xt1[n][1], wvt[c][1], v[n]);
            }
            [[unroll]] for (uint n = 0u; n < 4u; ++n)
                W64_Q8(values[c][n], v[n])
        }
        [[unroll]] for (uint c = 0u; c < QKC; ++c) {
            ACC a[4];
            [[unroll]] for (uint n = 0u; n < 4u; ++n) {
                if (wi == 0u) a[n] = coopMatMulAdd(wk[c][0], qx0[n][0], ACC(0.0));
                else          a[n] = coopMatMulAdd(wk[c][0], qx1[n][0], ACC(0.0));
            }
            [[unroll]] for (uint n = 0u; n < 4u; ++n) {
                if (wi == 0u) a[n] = coopMatMulAdd(wk[c][1], qx0[n][1], a[n]);
                else          a[n] = coopMatMulAdd(wk[c][1], qx1[n][1], a[n]);
            }
            [[unroll]] for (uint n = 0u; n < 4u; ++n) {
                W64_Q8(keys[n][c], a[n])
                [[unroll]] for (int i = 0; i < NE; ++i) allQ[n][c][i] = keys[n][c][i];
            }
        }
        W64_WAVE_SYNC
        ACC near_bias[3];
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            if (wv > 0u) { memoryBarrierShared(); W64_WAVE_SYNC }
            B8 Pb[4];
            {
                float e[4][NE], sum = 0.0;
                [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
                    if (!W64_KEPT(hd, wv, kt)) {
                        [[unroll]] for (int i = 0; i < NE; ++i) e[kt][i] = 0.0;
                        continue;
                    }
                    if (kt < wv) {
                        W64_SCORE_GET(W64_SLOT(wv, kt), e[kt])
                    } else {
                        const bool own = (wv == 0u) || (kt == 2u && wv == 1u);
                        ACC c;
                        if (own) { W64_LDBIAS(c, h_base, kt, wv) }
                        else c = near_bias[kt - wv];
                        if (wv == 0u && kt < 3u) near_bias[kt] = c;
#if RR2_QK16
                        c = coopMatMulAdd(keys[kt][0], allQ[wv][0], c);
#else
                        W64_K32(c, keys[kt][0], allQ[wv][0], keys[kt][1], allQ[wv][1])
#endif
                        [[unroll]] for (int i = 0; i < NE; ++i) e[kt][i] = softmaxE(c[i]);
                        if (kt > wv) {
                            W64_SCORE_PUT(W64_SLOT(kt, wv), e[kt])
                        }
                    }
                    [[unroll]] for (int i = 0; i < NE; ++i) sum += e[kt][i];
                }
                sum += subgroupShuffleXor(sum, 32u);
                sum += subgroupShuffleXor(sum, 16u);
                const float r = 1.0 / sum;
                [[unroll]] for (uint kt = 0u; kt < 4u; ++kt)
                    [[unroll]] for (int i = 0; i < NE; i += 2) {
                        const fe4m3vec2 t_ = w64_qe4_pair32(vec2(e[kt][i], e[kt][i + 1]) * r);
                        Pb[kt][i] = t_.x; Pb[kt][i + 1] = t_.y;
                    }
            }
#if RR2_VO
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                [[unroll]] for (uint kt = 0u; kt < 4u; ++kt)
                    if (W64_KEPT(hd, wv, kt)) {
                        if (wi == 0u) AT0[wv][c] = coopMatMulAdd(values[c][kt], Pb[kt], AT0[wv][c]);
                        else          AT1[wv][c] = coopMatMulAdd(values[c][kt], Pb[kt], AT1[wv][c]);
                    }
#else
            B8 Ob[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                ACC o = ACC(0.0);
                [[unroll]] for (uint kt = 0u; kt < 4u; ++kt)
                    if (W64_KEPT(hd, wv, kt)) o = coopMatMulAdd(values[c][kt], Pb[kt], o);
                W64_Q8(Ob[c], o)
            }
            [[unroll]] for (uint m = 0u; m < MT; ++m) {
                if (wi == 0u) W64_K32(AT0[wv][m], wo0[m], Ob[0], wo1[m], Ob[1])
                else          W64_K32(AT1[wv][m], wo0[m], Ob[0], wo1[m], Ob[1])
            }
#endif
        }
        memoryBarrierShared(); W64_WAVE_SYNC
    }
#undef QKC
}
#endif

// Padding-skip helper matching onr_block_w1.glsl live_w / live_h rules.
bool w64_window_live(uvec2 win, int ex, int ey, uint shift)
{
    if ((pc.stage_flags & W64_FLAG_SKIP_PAD) == 0u) return true;
    const int sx = int(shift & 0xffffu), sy = int(shift >> 16u);
#if KIND == 5
    const int lw = int(W64_PRM(W64_P_OUT_W) != 0u ? W64_PRM(W64_P_OUT_W) : uint(ex));
    const int lh = int(W64_PRM(W64_P_OUT_H) != 0u ? W64_PRM(W64_P_OUT_H) : uint(ey));
    return (8 * int(win.x) - sx < lw) && (8 * int(win.y) - sy < lh);
#elif KIND == 2
    const uint lw_u = W64_PRM(W64_P_LIVE_W);
    const uint lh_u = W64_PRM(W64_P_LIVE_H);
    const bool ok_x = (lw_u == 0u) || (8 * int(win.x) - sx < int(lw_u));
    const bool ok_y = (lh_u == 0u) || (8 * int(win.y) - sy < int(lh_u));
    return ok_x && ok_y;
#else
    return true;
#endif
}

#if KIND == 2
void w64_load_expand_input(uint lane, uint col, int x0, int y0, int ex, int ey, uint inOff, uint skOff, float16_t s3,
#if RR2_LEAN
                           float g1, out ACC AT[4][MT],
#else
                           out float xr[4][MT][NE],
#endif
                           out W64_MB qx[4][MT], uint win_at[4])
{
    const int hx = ex >> 1, hy = ey >> 1;
    const uint lplane = uint(hx * hy) * 32u;
    const int X0 = x0 >> 1, Y0 = y0 >> 1;
    W64_MB lb[CL / 16];
    const uint lvo = inOff + uint(w64_mirror(Y0 + int(col >> 2u), hy) * hx + w64_mirror(X0 + int(col & 3u), hx)) * 32u + LB;
    [[unroll]] for (uint kt = 0u; kt < CL / 16; ++kt) {
        const uint word = W64ArenaU32(pc.arena_addr + uint64_t(lvo + (kt >> 1u) * lplane) + uint64_t(16u * (kt & 1u))).v[0];
#if defined(W64_A16) && W64_A16
        W64_UNPACK_TILE(lb[kt], word)
#else
        [[unroll]] for (uint i = 0u; i < 4u; ++i)
            lb[kt][i] = uintBitsToFloate4m3EXT(uint8_t(word >> (8u * i)));
#endif
    }
#if defined(W64_A16) && W64_A16
    const uint g_lo = (lane >> 5u) & 1u;
    const uint g_hi = (lane >> 4u) & 1u;
    const uint w_u0 = (g_lo << 6u) | ((col & 8u) << 2u) | (g_hi << 4u) | col;
    [[unroll]] for (uint m = 0u; m < 4u * MT; ++m) {
        const uint64_t be_base = pc.weight_addr + uint64_t(W_BE_F + 64u * m);
        ACC a;
        const vec4 be_v = W64W32V(be_base).v[LB >> 2u];
        [[unroll]] for (int i = 0; i < NE; ++i)
            a[i] = be_v[i];
        [[unroll]] for (uint kq = 0u; kq < uint(CL) / 64u; ++kq) {
            W64_MA w0, w1, w2, w3;
            W64_LD_K4(w0, w1, w2, w3, W_WE + 1024u * (m * (uint(CL) / 64u) + kq))
            W64_K32(a, w0, lb[4u * kq],      w1, lb[4u * kq + 1u])
            W64_K32(a, w2, lb[4u * kq + 2u], w3, lb[4u * kq + 3u])
        }
        const uint s = m / MT, mt = m % MT;
        const uint sh = s >> 1u, sl = s & 1u;
        const uint w2_base = ((sl == 0u) ? w_u0 : (w_u0 ^ 8u)) << 1u;
        const uint k_at = (w2_base + 256u * sh) * 2u + 2u * mt;
        KVS[k_at]      = packFloat2x16(f16vec2(float16_t(a[0]), float16_t(a[1])));
        KVS[k_at + 1u] = packFloat2x16(f16vec2(float16_t(a[2]), float16_t(a[3])));
    }
#else
    uint p[4u * MT];
    [[unroll]] for (uint m = 0u; m < 4u * MT; ++m) {
        const uint64_t be_base = pc.weight_addr + uint64_t(W_BE_F + 64u * m);
        ACC a;
        const vec4 be_v = W64W32V(be_base).v[LB >> 2u];
        [[unroll]] for (int i = 0; i < NE; ++i)
            a[i] = be_v[i];
        [[unroll]] for (uint kq = 0u; kq < uint(CL) / 64u; ++kq) {
            A8 w0, w1, w2, w3;
            W64_LD_K4(w0, w1, w2, w3, W_WE + 1024u * (m * (uint(CL) / 64u) + kq))
            W64_K32(a, w0, lb[4u * kq],      w1, lb[4u * kq + 1u])
            W64_K32(a, w2, lb[4u * kq + 2u], w3, lb[4u * kq + 3u])
        }
        B8 q;
        W64_Q8(q, a)
        p[m] = pack32(floate4m3BitsToUintEXT(fe4m3vec4(q[0], q[1], q[2], q[3])));
    }
    const uint g_lo = (lane >> 5u) & 1u;
    const uint g_hi = (lane >> 4u) & 1u;
    const uint w_u0 = (g_lo << 6u) | ((col & 8u) << 2u) | (g_hi << 4u) | col;
    // Channel-group-major XOR bijection in KVS[0..511] (+0 B LDS, strict 0-ULP), emitted after all
    // expand WMMAs to preserve monotonic W_WE loads, s_clause head-start, and a single WMMA->DS flush:
    //   W64_DECUP_B32=0: paired b64 (mt=0,1), 4x ds_store_b64 / ds_load_b64 (exact 2-way/half)
    //   W64_DECUP_B32=1: scalar b32 fallback, 8x ds_store_b32 / ds_load_b32 (1-way 0-conflict)
    [[unroll]] for (uint sl = 0u; sl < 2u; ++sl) {
#if W64_DECUP_B32
        const uint w1_base = (sl == 0u) ? w_u0 : (w_u0 ^ 8u);
#else
        const uint w2_base = ((sl == 0u) ? w_u0 : (w_u0 ^ 8u)) << 1u;
#endif
        [[unroll]] for (uint sh = 0u; sh < 2u; ++sh) {
            const uint s = 2u * sh + sl;
#if W64_DECUP_B32
            [[unroll]] for (uint mt = 0u; mt < MT; ++mt)
                KVS[w1_base + 256u * sh + 128u * mt] = p[MT * s + mt];
#else
            KVS[w2_base + 256u * sh]      = p[MT * s];
            KVS[w2_base + 256u * sh + 1u] = p[MT * s + 1u];
#endif
        }
    }
#endif
#if RR2_LEAN
    vec4 bo_v[MT];
    [[unroll]] for (uint m = 0u; m < MT; ++m)
        bo_v[m] = W64W32V(pc.weight_addr + uint64_t(W_BO_F + 64u * m)).v[LB >> 2u];
#endif
    W64_WAVE_SYNC
    const uint r_u0 = (g_lo << 6u) | (g_hi << 4u) | ((col & 1u) << 3u) | (((col & 2u) << 1u) | (col >> 2u));
    [[unroll]] for (uint w2 = 0u; w2 < 2u; ++w2) {
#if W64_DECUP_B32 && (!defined(W64_A16) || !W64_A16)
        const uint r1_base = (w2 == 0u) ? r_u0 : (r_u0 ^ 40u);
#else
        const uint r2_base = ((w2 == 0u) ? r_u0 : (r_u0 ^ 40u)) << 1u;
#endif
        [[unroll]] for (uint sh = 0u; sh < 2u; ++sh) {
            const uint wv = 2u * w2 + sh;
            const uint vo = skOff + (win_at[wv] << 2u) + LB;
#if defined(W64_A16) && W64_A16
            const uint r_at = (r2_base + 256u * sh) * 2u;
            const uvec2 e0 = uvec2(KVS[r_at + 0u], KVS[r_at + 1u]);
            const uvec2 e1 = uvec2(KVS[r_at + 2u], KVS[r_at + 3u]);
            [[unroll]] for (uint m = 0u; m < MT; ++m) {
                const uint sk = W64ArenaU32(pc.arena_addr + uint64_t(vo) + uint64_t(16u * m)).v[0];
                const uvec2 e = (m == 0u) ? e0 : e1;
                [[unroll]] for (uint pair = 0u; pair < 2u; ++pair) {
                    const vec2 ev = vec2(unpackFloat2x16(pair == 0u ? e.x : e.y));
                    const vec2 x = fma(vec2(w64_e4pair(sk, pair)), vec2(float(s3)), ev);
#if RR2_LEAN
                    AT[wv][m][2u * pair]      = fma(x.x, g1, bo_v[m][2u * pair]);
                    AT[wv][m][2u * pair + 1u] = fma(x.y, g1, bo_v[m][2u * pair + 1u]);
                    qx[wv][m][2u * pair]      = float16_t(x.x);
                    qx[wv][m][2u * pair + 1u] = float16_t(x.y);
#else
                    xr[wv][m][2u * pair]      = x.x;
                    xr[wv][m][2u * pair + 1u] = x.y;
#endif
                }
            }
#if !RR2_LEAN
            [[unroll]] for (uint m = 0u; m < MT; ++m) W64_QM(qx[wv][m], xr[wv][m])
#endif
#else
#if !W64_DECUP_B32
            const uint e0 = KVS[r2_base + 256u * sh];
            const uint e1 = KVS[r2_base + 256u * sh + 1u];
#endif
            [[unroll]] for (uint m = 0u; m < MT; ++m) {
                const uint sk = W64ArenaU32(pc.arena_addr + uint64_t(vo) + uint64_t(16u * m)).v[0];
#if W64_DECUP_B32
                const uint e = KVS[r1_base + 256u * sh + 128u * m];
#else
                const uint e = (m == 0u) ? e0 : e1;
#endif
                [[unroll]] for (uint pair = 0u; pair < 2u; ++pair) {
                    const vec2 x = fma(vec2(w64_e4pair(sk, pair)), vec2(float(s3)), vec2(w64_e4pair(e, pair)));
#if RR2_LEAN
                    AT[wv][m][2u * pair]      = fma(x.x, g1, bo_v[m][2u * pair]);
                    AT[wv][m][2u * pair + 1u] = fma(x.y, g1, bo_v[m][2u * pair + 1u]);
                    const fe4m3vec2 t_ = w64_qe4_pair32(x);
                    qx[wv][m][2u * pair]      = t_.x;
                    qx[wv][m][2u * pair + 1u] = t_.y;
#else
                    xr[wv][m][2u * pair]      = x.x;
                    xr[wv][m][2u * pair + 1u] = x.y;
#endif
                }
            }
#if !RR2_LEAN
            [[unroll]] for (uint m = 0u; m < MT; ++m) W64_Q8(qx[wv][m], xr[wv][m])
#endif
#endif
        }
    }
    W64_WAVE_SYNC
}
#endif

void w64_write_stage_out(uint lane, uint col, int x0, int y0, int ex, int ey, uint outOff,
                         uint win_at[4], bool win_in[4],
#if !RR2_LEAN
                         float rv[4][MT][NE],
#endif
                         ACC ML[4][MT], float f2, bool write_ok)
{
    const uint plane = uint(ex * ey) * 32u;
#if KIND == 4
    W64_MA wh[MT];
    W64_LD_K2(wh[0], wh[1], W_WH)
    W64_WAVE_SYNC
#endif
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        const uint t = w64_inter(16u * wv + col);
        const uint vo = outOff + (win_at[wv] << 2u) + LB;
#if KIND == 4
        W64_MB Tm[MT];
#endif
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
            floate4m3_t Tb[NE];
            [[unroll]] for (int i = 0; i < NE; i += 2) {
#if RR2_LEAN
                const vec2 y_ = vec2(ML[wv][m][i], ML[wv][m][i + 1]) * f2;
#else
                const vec2 y_ = vec2(fma(ML[wv][m][i], f2, rv[wv][m][i]),
                                     fma(ML[wv][m][i + 1], f2, rv[wv][m][i + 1]));
#endif
#if KIND == 4 && defined(W64_A16) && W64_A16
                Tm[m][i] = float16_t(y_.x);
                Tm[m][i + 1] = float16_t(y_.y);
#endif
                const fe4m3vec2 q = w64_qe4_pair32(y_);
                Tb[i] = q.x; Tb[i + 1] = q.y;
            }
#if KIND == 4 && (!defined(W64_A16) || !W64_A16)
            [[unroll]] for (int i = 0; i < NE; ++i) Tm[m][i] = Tb[i];
#endif
            if (write_ok && win_in[wv]) {
                [[unroll]] for (uint j = 0u; j < NE / 4u; ++j)
                    W64ArenaU32(pc.arena_addr + uint64_t(vo + (m >> 1u) * plane) + uint64_t(16u * (m & 1u))).v[j] =
                        w64_pack4(Tb[4u * j], Tb[4u * j + 1u], Tb[4u * j + 2u], Tb[4u * j + 3u]);
            }
#if KIND == 4 && defined(W64_ENC0_MERGE) && W64_ENC0_MERGE
            XF[t * 8u + 4u * m + (LB >> 2u)] = w64_pack4(Tb[0], Tb[1], Tb[2], Tb[3]);
#endif
        }
#if KIND == 4
        {
            ACC hv;
            const vec4 bh_v = W64W32V(pc.weight_addr + uint64_t(W_BH_F)).v[LB >> 2u];
            [[unroll]] for (int i = 0; i < NE; ++i)
                hv[i] = bh_v[i];
            [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u)
                W64_K32(hv, wh[kt], Tm[kt], wh[kt + 1u], Tm[kt + 1u])
            if (LB == 0u) {
                XF[512u + 2u * t]      = packFloat2x16(f16vec2(float16_t(hv[0]), float16_t(hv[1])));
                XF[512u + 2u * t + 1u] = packFloat2x16(f16vec2(float16_t(hv[2]), float16_t(hv[3])));
            }
        }
#endif
    }
}

void main()
{
    const uint lane = gl_SubgroupInvocationID;
    const uint col = lane & 15u;
    const int ex = int(W64_PRM(W64_P_EX)), ey = int(W64_PRM(W64_P_EY));
    const uint inOff = W64_PRM(W64_P_IN_OFF);
    const uint skOff = W64_PRM(W64_P_SKIP_OFF);
    const uint outOff = W64_PRM(W64_P_OUT_OFF);
    const uint mrgOff = W64_PRM(W64_P_MRG_OFF);
    const uint shift = W64_PRM(W64_P_SHIFT);
    const float16_t s1 = w64_hb(W64_PRM(W64_P_S0_S1) >> 16u);
    const float16_t s2 = w64_hb(W64_PRM(W64_P_S2_S3) & 0xffffu);
    const float16_t s3 = w64_hb(W64_PRM(W64_P_S2_S3) >> 16u);
    const float f1 = float(s1), f2 = float(s2) / ACT_SCALE;
#if RR2_LEAN
    const float g1 = 1.0 / f1, g2 = f1 / f2;
#endif

    const uvec2 wg = gl_WorkGroupID.xy;

#if defined(W64_2WIN) && W64_2WIN
    const uint grid_x_raw = W64_PRM(W64_P_GRID_X);
    const uint grid_x = (grid_x_raw != 0u) ? grid_x_raw : uint((ex + int(shift & 0xffffu) + 7) >> 3);
    const uvec2 win0 = uvec2(2u * wg.x, wg.y);
    const uvec2 win1 = uvec2(2u * wg.x + 1u, wg.y);
    const bool has1 = (win1.x < grid_x);
#if !defined(W64_FLOW) && (KIND == 2 || KIND == 5)
    if (!w64_window_live(win0, ex, ey, shift) &&
        (!has1 || !w64_window_live(win1, ex, ey, shift))) {
        return;
    }
#endif
    const uvec2 win1_s = has1 ? win1 : win0;
    const int x0a = 8 * int(win0.x) - int(shift & 0xffffu), y0 = 8 * int(win0.y) - int(shift >> 16u);
    const int x0b = 8 * int(win1_s.x) - int(shift & 0xffffu);

    uint win_at0[4], win_at1[4];
    bool win_in0[4], win_in1[4];
    w64_win_find(x0a, y0, ex, ey, col, win_at0, win_in0);
    w64_win_find(x0b, y0, ex, ey, col, win_at1, win_in1);

#if defined(W64_FLOW) && W64_FLOW && KIND != 4
    flowWait(x0a, y0);
    if (has1) flowWait(x0b, y0);
#endif

    B8 qx0[4][MT], qx1[4][MT];
    ACC AT0[4][MT], AT1[4][MT];
#if KIND == 4
    rr2_gather(win0);
    const vec3 g_col0 = g_color;
    const ivec2 g_pix0 = g_pixel;
    barrier();
    w64_embed_from_xf(lane, col, qx0);
    barrier();
    rr2_gather(win1_s);
    const vec3 g_col1 = g_color;
    const ivec2 g_pix1 = g_pixel;
    barrier();
    w64_embed_from_xf(lane, col, qx1);
    barrier();
#elif KIND == 5
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        const uint vo0 = inOff + (win_at0[wv] << 2u) + LB;
        const uint vo1 = inOff + (win_at1[wv] << 2u) + LB;
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
            const fe4m3vec4 v0 = W64ArenaE4V4(pc.arena_addr + uint64_t(vo0) + uint64_t(16u * m)).v[0];
            const fe4m3vec4 v1 = W64ArenaE4V4(pc.arena_addr + uint64_t(vo1) + uint64_t(16u * m)).v[0];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                qx0[wv][m][i] = v0[i];
                qx1[wv][m][i] = v1[i];
            }
        }
    }
#else
#if RR2_LEAN
    w64_load_expand_input(lane, col, x0a, y0, ex, ey, inOff, skOff, s3, g1, AT0, qx0, win_at0);
    w64_load_expand_input(lane, col, x0b, y0, ex, ey, inOff, skOff, s3, g1, AT1, qx1, win_at1);
#else
    float xr0[4][MT][NE], xr1[4][MT][NE];
    w64_load_expand_input(lane, col, x0a, y0, ex, ey, inOff, skOff, s3, xr0, qx0, win_at0);
    w64_load_expand_input(lane, col, x0b, y0, ex, ey, inOff, skOff, s3, xr1, qx1, win_at1);
#endif
#endif

    A8 xt0[4][MT], xt1[4][MT];
    [[unroll]] for (uint m = 0u; m < MT; ++m) {
#if !RR2_LEAN || KIND != 2
        const vec4 bo_v = W64W32V(pc.weight_addr + uint64_t(W_BO_F + 64u * m)).v[LB >> 2u];
#endif
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv)
            [[unroll]] for (int i = 0; i < NE; ++i) {
#if RR2_LEAN
#if KIND != 2
                AT0[wv][m][i] = fma(float(qx0[wv][m][i]), g1, bo_v[i]);
                AT1[wv][m][i] = fma(float(qx1[wv][m][i]), g1, bo_v[i]);
#endif
#else
                AT0[wv][m][i] = bo_v[i]; AT1[wv][m][i] = bo_v[i];
#endif
                xt0[wv][m][i] = qx0[wv][m][i]; xt1[wv][m][i] = qx1[wv][m][i];
            }
    }
    [[dont_unroll]] for (uint hd = 0u; hd < NH; ++hd)
        w64_attn_head_2win(lane, col, hd, qx0, xt0, AT0, qx1, xt1, AT1);

#if !RR2_LEAN
    float rv0[4][MT][NE], rv1[4][MT][NE];
#endif
    B8 Nb0[4][MT], Nb1[4][MT];
    ACC ML0[4][MT], ML1[4][MT];
    [[unroll]] for (uint m = 0u; m < MT; ++m) {
        const vec4 bu_v = W64W32V(pc.weight_addr + uint64_t(W_BU_F + 64u * m)).v[LB >> 2u];
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
#if RR2_LEAN
            float r0_[NE], r1_[NE];
            [[unroll]] for (int i = 0; i < NE; ++i) {
                const float bu = ACT_SCALE * bu_v[i];
                ML0[wv][m][i] = fma(AT0[wv][m][i], g2, bu);
                ML1[wv][m][i] = fma(AT1[wv][m][i], g2, bu);
                r0_[i] = AT0[wv][m][i] * f1;
                r1_[i] = AT1[wv][m][i] * f1;
            }
            W64_Q8(Nb0[wv][m], r0_)
            W64_Q8(Nb1[wv][m], r1_)
#else
            [[unroll]] for (int i = 0; i < NE; ++i) {
#if KIND == 4 || KIND == 5
                const float xb0 = float(qx0[wv][m][i]), xb1 = float(qx1[wv][m][i]);
#else
                const float xb0 = xr0[wv][m][i], xb1 = xr1[wv][m][i];
#endif
                rv0[wv][m][i] = fma(AT0[wv][m][i], f1, xb0);
                rv1[wv][m][i] = fma(AT1[wv][m][i], f1, xb1);
                const float bu = ACT_SCALE * bu_v[i];
                ML0[wv][m][i] = bu; ML1[wv][m][i] = bu;
            }
            W64_Q8(Nb0[wv][m], rv0[wv][m])
            W64_Q8(Nb1[wv][m], rv1[wv][m])
#endif
        }
    }
    [[dont_unroll]] for (uint br = 0u; br < NB; ++br) {
        const uint64_t b_base = pc.weight_addr + uint64_t(W64_BRANCH * br);
        A8 wd[2][MT], wu0[MT], wu1[MT];
        W64_LD_M2K2_B(wd[0][0], wd[0][1], wd[1][0], wd[1][1], b_base, W_WD0)
        W64_LD_M2K2_B(wu0[0], wu1[0], wu0[1], wu1[1], b_base, W_WU0)
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            B8 Hb0[2], Hb1[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                ACC h0, h1;
                const vec4 bd_v = W64W32V(b_base + uint64_t(W_BD0_F + 64u * c)).v[LB >> 2u];
                [[unroll]] for (int i = 0; i < NE; ++i) {
                    h0[i] = bd_v[i]; h1[i] = bd_v[i];
                }
                [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                    W64_K32(h0, wd[c][kt], Nb0[wv][kt], wd[c][kt + 1u], Nb0[wv][kt + 1u])
                    W64_K32(h1, wd[c][kt], Nb1[wv][kt], wd[c][kt + 1u], Nb1[wv][kt + 1u])
                }
                W64_ACT8(Hb0[c], h0)
                W64_ACT8(Hb1[c], h1)
            }
            [[unroll]] for (uint m = 0u; m < MT; ++m) {
                W64_K32(ML0[wv][m], wu0[m], Hb0[0], wu1[m], Hb0[1])
                W64_K32(ML1[wv][m], wu0[m], Hb1[0], wu1[m], Hb1[1])
            }
        }
    }
#if KIND == 5
    barrier();
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        const uint t = w64_inter(16u * wv + col);
        [[unroll]] for (uint m = 0u; m < MT; ++m)
            [[unroll]] for (int i = 0; i < NE - 2 * int(m); i += 2) {
#if RR2_LEAN
                SM[12u * t + (w64_inter(16u * m + LB + uint(i)) >> 1u)] =
                    packFloat2x16(f16vec2(float16_t(ML0[wv][m][i] * f2),
                                          float16_t(ML0[wv][m][i + 1] * f2)));
#else
                SM[12u * t + (w64_inter(16u * m + LB + uint(i)) >> 1u)] =
                    packFloat2x16(f16vec2(float16_t(fma(ML0[wv][m][i], f2, rv0[wv][m][i])),
                                          float16_t(fma(ML0[wv][m][i + 1], f2, rv0[wv][m][i + 1]))));
#endif
            }
    }
    barrier();
    rr2_tail(win0);
    barrier();
    if (has1) {
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            const uint t = w64_inter(16u * wv + col);
            [[unroll]] for (uint m = 0u; m < MT; ++m)
                [[unroll]] for (int i = 0; i < NE - 2 * int(m); i += 2) {
#if RR2_LEAN
                    SM[12u * t + (w64_inter(16u * m + LB + uint(i)) >> 1u)] =
                        packFloat2x16(f16vec2(float16_t(ML1[wv][m][i] * f2),
                                              float16_t(ML1[wv][m][i + 1] * f2)));
#else
                    SM[12u * t + (w64_inter(16u * m + LB + uint(i)) >> 1u)] =
                        packFloat2x16(f16vec2(float16_t(fma(ML1[wv][m][i], f2, rv1[wv][m][i])),
                                              float16_t(fma(ML1[wv][m][i + 1], f2, rv1[wv][m][i + 1]))));
#endif
                }
        }
    }
    barrier();
    if (has1) rr2_tail(win1);
#else
#if RR2_LEAN
    w64_write_stage_out(lane, col, x0a, y0, ex, ey, outOff, win_at0, win_in0, ML0, f2, true);
#else
    w64_write_stage_out(lane, col, x0a, y0, ex, ey, outOff, win_at0, win_in0, rv0, ML0, f2, true);
#endif
#if KIND == 4
    barrier();
    g_color = g_col0; g_pixel = g_pix0;
    w64_guide_from_xf();
#if defined(W64_ENC0_MERGE) && W64_ENC0_MERGE
    w64_enc0_merge_from_xf(lane, col, x0a, y0, ex, ey, mrgOff, true);
#endif
    barrier();
#endif
#if RR2_LEAN
    w64_write_stage_out(lane, col, x0b, y0, ex, ey, outOff, win_at1, win_in1, ML1, f2, has1);
#else
    w64_write_stage_out(lane, col, x0b, y0, ex, ey, outOff, win_at1, win_in1, rv1, ML1, f2, has1);
#endif
#if KIND == 4
    barrier();
    if (has1) {
        g_color = g_col1; g_pixel = g_pix1;
        w64_guide_from_xf();
#if defined(W64_ENC0_MERGE) && W64_ENC0_MERGE
        w64_enc0_merge_from_xf(lane, col, x0b, y0, ex, ey, mrgOff, true);
#endif
    }
#endif
#if defined(W64_FLOW) && W64_FLOW && (KIND == 2 || KIND == 4)
    flowSignalWg(win0);
    if (has1) flowSignalWg(win1);
#endif
#endif

#else
    // --- Standard single-window Wave64 path ---
    const int x0 = 8 * int(wg.x) - int(shift & 0xffffu), y0 = 8 * int(wg.y) - int(shift >> 16u);
    if (!w64_window_live(wg, ex, ey, shift)) {
#if defined(W64_FLOW) && W64_FLOW && (KIND == 2 || KIND == 4)
        flowSignalWg(wg);
#endif
        return;
    }

    uint win_at[4];
    bool win_in[4];
    w64_win_find(x0, y0, ex, ey, col, win_at, win_in);

#if defined(W64_FLOW) && W64_FLOW && KIND != 4
    flowWait(x0, y0);
#endif

    W64_MB qx[4][MT];
    ACC AT[4][MT];
#if KIND == 4
    rr2_gather(wg);
    barrier();
    w64_embed_from_xf(lane, col, qx);
#elif KIND == 5
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        const uint vo = inOff + (win_at[wv] << 2u) + LB;
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
#if defined(W64_A16) && W64_A16
            const uint word = W64ArenaU32(pc.arena_addr + uint64_t(vo) + uint64_t(16u * m)).v[0];
            W64_UNPACK_TILE(qx[wv][m], word)
#else
            const fe4m3vec4 v = W64ArenaE4V4(pc.arena_addr + uint64_t(vo) + uint64_t(16u * m)).v[0];
            [[unroll]] for (uint i = 0u; i < 4u; ++i)
                qx[wv][m][i] = v[i];
#endif
        }
    }
#else
#if RR2_LEAN
    w64_load_expand_input(lane, col, x0, y0, ex, ey, inOff, skOff, s3, g1, AT, qx, win_at);
#else
    float xr[4][MT][NE];
    w64_load_expand_input(lane, col, x0, y0, ex, ey, inOff, skOff, s3, xr, qx, win_at);
#endif
#endif

    W64_MA xt[4][MT];
    [[unroll]] for (uint m = 0u; m < MT; ++m) {
#if !RR2_LEAN || KIND != 2
        const vec4 bo_v = W64W32V(pc.weight_addr + uint64_t(W_BO_F + 64u * m)).v[LB >> 2u];
#endif
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv)
            [[unroll]] for (int i = 0; i < NE; ++i) {
#if RR2_LEAN
#if KIND != 2
                AT[wv][m][i] = fma(float(qx[wv][m][i]), g1, bo_v[i]);
#endif
#else
                AT[wv][m][i] = bo_v[i];
#endif
                xt[wv][m][i] = qx[wv][m][i];
            }
    }

#if KIND == 4
    [[dont_unroll]]
#else
    [[unroll]]
#endif
    for (uint hd = 0u; hd < NH; ++hd)
        w64_attn_head(lane, col, hd, qx, xt, AT);

#if !RR2_LEAN
    float rv[4][MT][NE];
#if KIND == 5
    uint rr2_r16[4][MT][NE / 2];
#endif
#endif
    W64_MB Nb[4][MT];
    ACC ML[4][MT];
    [[unroll]] for (uint m = 0u; m < MT; ++m) {
        const vec4 bu_v = W64W32V(pc.weight_addr + uint64_t(W_BU_F + 64u * m)).v[LB >> 2u];
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
#if RR2_LEAN
            float r_[NE];
            [[unroll]] for (int i = 0; i < NE; ++i) {
                ML[wv][m][i] = fma(AT[wv][m][i], g2, ACT_SCALE * bu_v[i]);
                r_[i] = AT[wv][m][i] * f1;
            }
            W64_QM(Nb[wv][m], r_)
#else
            [[unroll]] for (int i = 0; i < NE; ++i) {
#if KIND == 4 || KIND == 5
                const float xb = float(qx[wv][m][i]);
#else
                const float xb = xr[wv][m][i];
#endif
                rv[wv][m][i] = fma(AT[wv][m][i], f1, xb);
                ML[wv][m][i] = ACT_SCALE * bu_v[i];
            }
            W64_QM(Nb[wv][m], rv[wv][m])
#if KIND == 5
            [[unroll]] for (int i = 0; i < NE; i += 2)
                rr2_r16[wv][m][i >> 1] = packFloat2x16(f16vec2(float16_t(rv[wv][m][i]), float16_t(rv[wv][m][i + 1])));
#endif
#endif
        }
    }

#if KIND == 4
    [[dont_unroll]]
#else
    [[unroll]]
#endif
    for (uint br = 0u; br < NB; ++br) {
        const uint64_t b_base = pc.weight_addr + uint64_t(W64_BRANCH * br);
        W64_MA wd[2][MT], wu0[MT], wu1[MT];
        W64_LD_M2K2_B(wd[0][0], wd[0][1], wd[1][0], wd[1][1], b_base, W_WD0)
        W64_LD_M2K2_B(wu0[0], wu1[0], wu0[1], wu1[1], b_base, W_WU0)
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            W64_MB Hb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                ACC h;
                const vec4 bd_v = W64W32V(b_base + uint64_t(W_BD0_F + 64u * c)).v[LB >> 2u];
                [[unroll]] for (int i = 0; i < NE; ++i)
                    h[i] = bd_v[i];
                [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u)
                    W64_K32(h, wd[c][kt], Nb[wv][kt], wd[c][kt + 1u], Nb[wv][kt + 1u])
                W64_ACTM(Hb[c], h)
            }
            [[unroll]] for (uint m = 0u; m < MT; ++m)
                W64_K32(ML[wv][m], wu0[m], Hb[0], wu1[m], Hb[1])
        }
    }

#if KIND == 5
    barrier();
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        const uint t = w64_inter(16u * wv + col);
        [[unroll]] for (uint m = 0u; m < MT; ++m)
            [[unroll]] for (int i = 0; i < NE - 2 * int(m); i += 2) {
#if RR2_LEAN
                SM[12u * t + (w64_inter(16u * m + LB + uint(i)) >> 1u)] =
                    packFloat2x16(f16vec2(float16_t(ML[wv][m][i] * f2),
                                          float16_t(ML[wv][m][i + 1] * f2)));
#else
                const vec2 r_ = vec2(unpackFloat2x16(rr2_r16[wv][m][i >> 1]));
                SM[12u * t + (w64_inter(16u * m + LB + uint(i)) >> 1u)] =
                    packFloat2x16(f16vec2(float16_t(fma(ML[wv][m][i], f2, r_.x)),
                                          float16_t(fma(ML[wv][m][i + 1], f2, r_.y))));
#endif
            }
    }
    barrier();
    rr2_tail(wg);
#else
#if RR2_LEAN
    w64_write_stage_out(lane, col, x0, y0, ex, ey, outOff, win_at, win_in, ML, f2, true);
#else
    w64_write_stage_out(lane, col, x0, y0, ex, ey, outOff, win_at, win_in, rv, ML, f2, true);
#endif
#if KIND == 4
    barrier();
    w64_guide_from_xf();
#if defined(W64_ENC0_MERGE) && W64_ENC0_MERGE
    W64_WAVE_SYNC
    w64_enc0_merge_from_xf(lane, col, x0, y0, ex, ey, mrgOff, true);
#endif
#endif
#if defined(W64_FLOW) && W64_FLOW && (KIND == 2 || KIND == 4)
    flowSignalWg(wg);
#endif
#endif
#endif  // W64_2WIN
}
