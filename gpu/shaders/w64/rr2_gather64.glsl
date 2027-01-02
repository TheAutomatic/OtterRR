// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/rr/rr2_gather64.glsl (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Fused Wave64 feature gather and guide-head tail for enc0 (one pixel per lane in an 8x8 window).
// Reads W64Enc0Param via pc.extra0_addr (fallback: W64_PRM_U64(W64_P_EXT_PARAM_ADDR)).
// Supports both:
//   - Raw packed buffer guides (default)
//   - D3D12 direct texture2D views via onr_guides.glsl (-DW64_D3D_GUIDES=1, set=0 binding=0 tex[16])
// Writes all 43 live features directly into shared uint XF[] (XF16 default matching rr2_stage_enc0.h,
// or compact XF12 when RR2_XF12 is defined), eliminating the 48/64 B/px DRAM attribute buffer.
//
// Includer must include w64_common.glsl, declare W64_PUSH_CONSTANTS, and provide XF[] and HD[].
#ifndef ONR_W64_RR2_GATHER64_GLSL
#define ONR_W64_RR2_GATHER64_GLSL

// Local readonly restrict BDA views so NIR/ACO can treat gather inputs as non-writable /
// non-aliasing across mid-gather pmv2/ero/nond stores (without altering global w64_common.glsl types).
layout(buffer_reference, scalar, buffer_reference_align = 4)  restrict readonly buffer W64RoU32Buf   { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  restrict readonly buffer W64RoU32x2Buf { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  restrict readonly buffer W64RoF32Buf   { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) restrict readonly buffer W64RoF32x4Buf { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  restrict readonly buffer W64RoF16Buf   { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  restrict readonly buffer W64RoF16x2Buf { f16vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  restrict readonly buffer W64RoF16x4Buf { f16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  restrict readonly buffer W64RoU16Buf   { uint16_t v[]; };

#ifdef W64_D3D_GUIDES
// Alias onr_guides.glsl buffer-reference names onto readonly BDA types without modifying onr_guides.glsl.
#define F16x4Buf W64RoF16x4Buf
#define F16x2Buf W64RoF16x2Buf
#define F16Buf   W64RoF16Buf
#define F32Buf   W64RoF32Buf
#define U32Buf   W64RoU32Buf
#include "../include/onr_guides.glsl"
#undef F16x4Buf
#undef F16x2Buf
#undef F16Buf
#undef F32Buf
#undef U32Buf
layout(set = 0, binding = 1) uniform writeonly image2D d3d_uav[3];
layout(set = 0, binding = 2) uniform texture2D hist_tex[6];
layout(set = 0, binding = 3) uniform sampler hist_smp;
#else
layout(set = 0, binding = 0) uniform texture2D hist_tex[8];
layout(set = 0, binding = 1) uniform writeonly image2D hist_uav[8];
layout(set = 0, binding = 2) uniform sampler hist_smp;
#endif

// W64Enc0Param BDA layout matching gpu/src/w64_abi.hpp (832 B, scalar layout).
layout(buffer_reference, scalar, buffer_reference_align = 16) restrict readonly buffer W64Enc0ParamBuf {
    uint64_t color_addr;           //   0
    uint64_t albedo_addr;          //   8
    uint64_t spec_addr;            //  16
    uint64_t normals_addr;         //  24
    uint64_t rough_addr;           //  32
    uint64_t depth_addr;           //  40
    uint64_t mv_addr;              //  48
    uint64_t hit_addr;             //  56
    uint64_t guide_tab_addr;       //  64
    uint64_t pm1_addr;             //  72
    uint64_t hidden_addr;          //  80
    uint64_t ds_addr;              //  88
    uint64_t ds2_addr;             //  96
    uint64_t expo_addr;            // 104
    uint64_t prm_addr;             // 112
    uint64_t tab_addr;             // 120
    uint64_t lut_addr;             // 128
    uint64_t pmv2_addr;            // 136
    uint64_t ero_addr;             // 144
    uint64_t nond_addr;            // 152
    uint64_t dfn_addr;             // 160
    uint64_t disocc_addr;          // 168
    uint64_t sss_addr;             // 176
    uint64_t resp_addr;            // 184
    uint64_t cbt_addr;             // 192
    uint64_t dof_addr;             // 200
    uint64_t smv_addr;             // 208
    uint64_t aux_attr_addr;        // 216
    int subrect_x;                 // 224
    int subrect_y;                 // 228
    int render_w;                  // 232
    int render_h;                  // 236
    int pad_w;                     // 240
    int pad_h;                     // 244
    int hist_w;                    // 248
    int hist_h;                    // 252
    int ds_w;                      // 256
    int ds_h;                      // 260
    int ds2_w;                     // 264
    int ds2_h;                     // 268
    uint hist_off;                 // 272
    uint frame8;                   // 276
    uint opt_flags;                // 280
    uint enc0_flags;               // 284
    vec2 jitter;                   // 288
    vec2 prev_jitter;              // 296
    vec2 mv_scale;                 // 304
    vec2 mv_offset;                // 312
    float exposure_scale;          // 320
    float prev_exposure_scale;     // 324
    float depth_sign;              // 328
    float pad_f0;                  // 332
    vec3 cam_pos;                  // 336
    float pad_f1;                  // 348
    vec4 depth_proj;               // 352
    float world_to_view[16];       // 368
    float view_to_clip[16];        // 432
    float prev_world_to_view[16];  // 496
    float prev_view_to_clip[16];   // 560
    vec4 enc0_scalars;             // 624
    vec4 mv_xform;                 // 640
    vec4 scale_ri;                 // 656
    vec4 inv_ri;                   // 672
    vec4 hid_ds;                   // 688
    vec4 opt_g;                    // 704
    vec4 refl_e[4];                // 720
    vec4 refl_fm[3];               // 784
};

#define W64_G_INF  uintBitsToFloat(0x7f800000u)
const float W64_G_TINY = 1e-20;
#define W64_G_LOG  (uintBitsToFloat(0x3E9A209Bu) * uintBitsToFloat(0x3EB851ECu))  // log10(2) * 0.36

// W64Enc0Flags bits matching gpu/src/w64_abi.hpp.
#define W64_ENC0_HAS_DISOCC (1u << 4)
#define W64_ENC0_HAS_SSS    (1u << 5)
#define W64_ENC0_HAS_RESP   (1u << 6)
#define W64_ENC0_HAS_CBT    (1u << 7)
#define W64_ENC0_HAS_DOF    (1u << 8)
#define W64_ENC0_HAS_SMV    (1u << 9)
#define W64_ENC0_HIST_TEX   (1u << 12)
#define W64_ENC0_HIST_CUR1  (1u << 13)

// Finite + active-render-subrect guard for unnormalized HW TMU textureLod (ovfl 7/7 + DRS safe).
vec2 w64_tmu_coord(vec2 c, ivec2 sz)
{
    const bool fin = (abs(c.x) < W64_G_INF) && (abs(c.y) < W64_G_INF);
    return fin ? clamp(c, vec2(0.5), vec2(sz) - vec2(0.5)) : vec2(0.5);
}

// Double-folded mirror index matching enc0_attr.comp reflect_i (safe for tiny sizes <= 16).
int w64_reflect_i(int i, int n)
{
    const int m = max(2 * n - 2, 0);
    i = abs(i);
    i = abs(min(i, m - i));
    return max(min(i, m - i), 0);
}

ivec2 w64_clampi(ivec2 p, ivec2 sz) { return clamp(p, ivec2(0), sz - ivec2(1)); }

float w64_g_fin(float v) { return abs(v) <= W64_G_INF ? v : 0.0; }
float w64_g_nonan(float v) { return isnan(v) ? 0.0 : v; }

// FP8-direct dither noise added to FP32 exponent/mantissa bits before satfinite e4m3 conversion.
uint g_nz;
vec3 g_color;    // exposed clamped colour kept in registers for rr2_guide()
ivec2 g_pixel;   // unmirrored pixel coordinate in padded network grid

// Safe branchless FP8-direct dither: immune to 0.0/-0.0/denorms/-1e-20; all 44 caller inputs
// are strictly clamped finite (|v| <= 65504 << 3.296e38) so b + g_nz can never hit e == 0xff.
float w64_g_d(float v)
{
    const uint b = floatBitsToUint(v);
    return uintBitsToFloat((b & 0x7f800000u) == 0u ? 0u : (b + g_nz));
}

uint w64_g_pair(float a, float b)
{
    const fe4m3vec2 t = w64_qe4_pair32(vec2(w64_g_d(a), w64_g_d(b)));
    return uint(pack16(floate4m3BitsToUintEXT(t)));
}

uint w64_g_word(float a, float b, float c, float d)
{
    return w64_g_pair(a, b) | (w64_g_pair(c, d) << 16u);
}

vec3 w64_g_enc(vec3 c, float s)
{
    const vec3 m = max(fma(c, vec3(100.0), vec3(1.0)), vec3(uintBitsToFloat(0x38D1B717u)));
    return fma(log2(m), vec3(W64_G_LOG * s), vec3(W64_G_TINY));
}

float w64_g_slog(float c)
{
    const float l = log2(fma(abs(c), 100.0, 1.0)) * W64_G_LOG;
    const float s = (c >= 0.0) ? l : -l;
    return (isnan(s) ? 0.0 : clamp(s, -8.0, 8.0)) + W64_G_TINY;
}

float w64_decode_hist(float v, float rexp)
{
    const float t = clamp(v * 2.45, 9.99999974737875163555e-05, 3.0);
    const float e = exp2((t * 2.7777776718139648438) * 3.3219280242919921875);
    return ((e - 1.0) * 0.0099999997764825820923) * rexp;
}

vec3 w64_g_hist(vec3 s, float expo, float rexp, float k)
{
    const vec3 y = vec3(w64_decode_hist(s.x, rexp),
                        w64_decode_hist(s.y, rexp),
                        w64_decode_hist(s.z, rexp));
    return min(w64_g_enc(expo * y, k), vec3(1024.0));
}

// Edit 2B: when scalar exposure is unchanged across frames (expo_cur == expo_prv > 0),
// enc_log(expo_cur * decode_hist(s, 1/expo_prv)) simplifies analytically to clamp(2.45*s, 1e-4, 3.0) * k,
// eliminating 15 v_exp_f32 + 15 v_log_f32 per Wave64 on steady-exposure frames.
vec3 w64_g_hist_same(vec3 s, float k)
{
    const vec3 t = clamp(s * 2.45, vec3(9.99999974737875163555e-05), vec3(3.0));
    return min(fma(t, vec3(k), vec3(W64_G_TINY)), vec3(1024.0));
}

vec3 w64_g_hist_fast(vec3 s, float expo, float rexp, float k, bool expo_same)
{
    [[branch]] if (expo_same) return w64_g_hist_same(s, k);
    return w64_g_hist(s, expo, rexp, k);
}

float w64_opt_r32(uint64_t a, ivec2 p, int render_w)
{
#ifdef W64_D3D_GUIDES
    if ((a >> 63) != 0ul) {
        const uint o = uint(a >> 8);
        float v = texelFetch(tex[uint(a) & 255u], ivec2(o & 65535u, o >> 16) + p, 0).x;
        v = ((floatBitsToUint(v) & 0x7fffffffu) > 0x7f800000u) ? 0.0 : v;
        return ((a >> 40) & 1ul) != 0ul ? clamp(v, 0.0, 1.0) : v;
    }
#endif
    return W64RoF32Buf(a + uint64_t(uint(p.y * render_w + p.x) * 4u)).v[0];
}

// --- Guide fetch helpers (buffer or D3D_GUIDES, hoisted uvec4 GuideTab reads + 32-bit BDA fallback) ---
#ifdef W64_D3D_GUIDES
vec4 w64_d3d_gtex(uvec4 g, uint flags, ivec2 p)
{
    if ((flags & 4u) != 0u) return vec4(0.0);
    const vec4 c = texelFetch(tex[g.x], ivec2(g.w & 65535u, g.w >> 16u) + p, 0);
    return mix(c, vec4(0.0), greaterThan(floatBitsToUint(c) & uvec4(0x7fffffffu), uvec4(0x7f800000u)));
}

vec3 w64_col_at(GuideTab gt, uvec4 g, ivec2 p, uint pi)
{
    const uint flags = (g.z >> 16u) & 255u;
    if ((flags & 12u) != 0u) return vec3(f16vec3(clamp(w64_d3d_gtex(g, flags, p).xyz, -65504.0, 65504.0)));
    const uvec2 w = W64RoU32x2Buf(gt.buf[GS_COLOR] + uint64_t(pi * 8u)).v[0];
    return vec3(unpackFloat2x16(w.x), unpackFloat2x16(w.y).x);
}

vec3 w64_nrm_at(GuideTab gt, uvec4 g, ivec2 p, uint pi)
{
    const uint flags = (g.z >> 16u) & 255u;
    if ((flags & 12u) != 0u) {
        vec3 c = w64_d3d_gtex(g, flags, p).xyz;
        if ((flags & 1u) != 0u) c = c * 2.0 - 1.0;
        return vec3(f16vec3(clamp(c, -65504.0, 65504.0)));
    }
    const uvec2 w = W64RoU32x2Buf(gt.buf[GS_NORMALS] + uint64_t(pi * 8u)).v[0];
    return vec3(unpackFloat2x16(w.x), unpackFloat2x16(w.y).x);
}

float w64_r16f_at(GuideTab gt, uint s, uvec4 g, ivec2 p, uint pi)
{
    const uint flags = (g.z >> 16u) & 255u;
    if ((flags & 12u) != 0u) return float(float16_t(clamp(w64_d3d_gtex(g, flags, p)[g.z >> 24u], -65504.0, 65504.0)));
    return float(W64RoF16Buf(gt.buf[s] + uint64_t(pi * 2u)).v[0]);
}

vec3 w64_rgba8_at(GuideTab gt, uint s, uvec4 g, ivec2 p, uint pi)
{
    const uint flags = (g.z >> 16u) & 255u;
    if ((flags & 12u) != 0u) return unpackUnorm4x8(packUnorm4x8(w64_d3d_gtex(g, flags, p))).xyz;
    return unpackUnorm4x8(W64RoU32Buf(gt.buf[s] + uint64_t(pi * 4u)).v[0]).xyz;
}
#else
vec3 w64_col_at(W64Enc0ParamBuf ep, uint pi)
{
    const uvec2 w = W64RoU32x2Buf(ep.color_addr + uint64_t(pi * 8u)).v[0];
    return vec3(unpackFloat2x16(w.x), unpackFloat2x16(w.y).x);
}

vec3 w64_nrm_at(W64Enc0ParamBuf ep, uint pi)
{
    const uvec2 w = W64RoU32x2Buf(ep.normals_addr + uint64_t(pi * 8u)).v[0];
    return vec3(unpackFloat2x16(w.x), unpackFloat2x16(w.y).x);
}

float w64_rough_at(W64Enc0ParamBuf ep, uint pi)
{
    return float(W64RoF16Buf(ep.rough_addr + uint64_t(pi * 2u)).v[0]);
}

float w64_hit_at(W64Enc0ParamBuf ep, uint pi)
{
    return float(W64RoF16Buf(ep.hit_addr + uint64_t(pi * 2u)).v[0]);
}

vec3 w64_alb_at(W64Enc0ParamBuf ep, uint pi)
{
    return unpackUnorm4x8(W64RoU32Buf(ep.albedo_addr + uint64_t(pi * 4u)).v[0]).xyz;
}

vec3 w64_spec_at(W64Enc0ParamBuf ep, uint pi)
{
    return unpackUnorm4x8(W64RoU32Buf(ep.spec_addr + uint64_t(pi * 4u)).v[0]).xyz;
}
#endif

// --- Software bilinear history fetchers over BDA buffers (matching enc0_attr.comp ENC_F32) ---
void w64_bl_setup(float u, float v, ivec2 sz, out ivec2 p0, out vec2 f)
{
    const float uw = u * float(sz.x), vh = v * float(sz.y);
    float x = uw - 0.5, y = vh - 0.5;
    if (isnan(uw) || isinf(uw) || isnan(vh) || isinf(vh)) { x = 0.0; y = 0.0; }
    const float x0 = floor(x), y0 = floor(y);
    f = vec2(roundEven((x - x0) * 256.0), roundEven((y - y0) * 256.0)) * (1.0 / 256.0);
    p0 = ivec2(int(x0), int(y0));
}

vec2 w64_tex_pm1_xy(uint64_t addr, ivec2 p, ivec2 sz)
{
    p = w64_clampi(p, sz);
    return vec2(W64RoF16x2Buf(addr + uint64_t(uint(p.y * sz.x + p.x) * 8u)).v[0]);
}

vec2 w64_tex_pm1_zw(uint64_t addr, ivec2 p, ivec2 sz)
{
    p = w64_clampi(p, sz);
    return vec2(W64RoF16x2Buf((addr + 4ul) + uint64_t(uint(p.y * sz.x + p.x) * 8u)).v[0]);
}

vec2 w64_bl_pm1_xy(uint64_t addr, float u, float v, ivec2 sz)
{
    ivec2 p; vec2 f;
    w64_bl_setup(u, v, sz, p, f);
    const vec2 ta = w64_tex_pm1_xy(addr, p, sz);
    const vec2 tb = w64_tex_pm1_xy(addr, p + ivec2(1, 0), sz);
    const vec2 tc = w64_tex_pm1_xy(addr, p + ivec2(0, 1), sz);
    const vec2 td = w64_tex_pm1_xy(addr, p + ivec2(1, 1), sz);
    return mix(mix(ta, tb, f.x), mix(tc, td, f.x), f.y);
}

vec2 w64_bl_pm1_zw(uint64_t addr, float u, float v, ivec2 sz)
{
    ivec2 p; vec2 f;
    w64_bl_setup(u, v, sz, p, f);
    const vec2 ta = w64_tex_pm1_zw(addr, p, sz);
    const vec2 tb = w64_tex_pm1_zw(addr, p + ivec2(1, 0), sz);
    const vec2 tc = w64_tex_pm1_zw(addr, p + ivec2(0, 1), sz);
    const vec2 td = w64_tex_pm1_zw(addr, p + ivec2(1, 1), sz);
    return mix(mix(ta, tb, f.x), mix(tc, td, f.x), f.y);
}

vec4 w64_tex_hid(uint64_t addr, ivec2 p, ivec2 sz)
{
    p = w64_clampi(p, sz);
    const uint w = W64RoU32Buf(addr + uint64_t(uint(p.y * sz.x + p.x) * 4u)).v[0];
    return max(vec4(i8vec4(unpack8(w))) * (1.0 / 127.0), vec4(-1.0));
}

vec4 w64_bl_hid(uint64_t addr, float u, float v, ivec2 sz)
{
    ivec2 p; vec2 f;
    w64_bl_setup(u, v, sz, p, f);
    const vec4 ta = w64_tex_hid(addr, p, sz);
    const vec4 tb = w64_tex_hid(addr, p + ivec2(1, 0), sz);
    const vec4 tc = w64_tex_hid(addr, p + ivec2(0, 1), sz);
    const vec4 td = w64_tex_hid(addr, p + ivec2(1, 1), sz);
    return mix(mix(ta, tb, f.x), mix(tc, td, f.x), f.y);
}

vec3 w64_tex_10(uint64_t addr, ivec2 p, ivec2 sz)
{
    p = w64_clampi(p, sz);
    const uint w = W64RoU32Buf(addr + uint64_t(uint(p.y * sz.x + p.x) * 4u)).v[0];
    return vec3(float(w & 1023u), float((w >> 10u) & 1023u), float((w >> 20u) & 1023u)) * (1.0 / 1023.0);
}

vec3 w64_bl_10(uint64_t addr, ivec2 sz, float u, float v)
{
    ivec2 p; vec2 f;
    w64_bl_setup(u, v, sz, p, f);
    const vec3 ta = w64_tex_10(addr, p, sz);
    const vec3 tb = w64_tex_10(addr, p + ivec2(1, 0), sz);
    const vec3 tc = w64_tex_10(addr, p + ivec2(0, 1), sz);
    const vec3 td = w64_tex_10(addr, p + ivec2(1, 1), sz);
    return mix(mix(ta, tb, f.x), mix(tc, td, f.x), f.y);
}

// Virtual reflection motion vector matching enc0_attr.comp reflection_mv() exactly.
#ifdef W64_D3D_GUIDES
vec2 w64_reflection_mv(W64Enc0ParamBuf ep, GuideTab gt, ivec2 X, uint pi, vec3 n, float d, vec2 hs)
#else
vec2 w64_reflection_mv(W64Enc0ParamBuf ep, ivec2 X, uint pi, vec3 n, float d, vec2 hs)
#endif
{
    const vec4 e0 = ep.refl_e[0], e1 = ep.refl_e[1], e2 = ep.refl_e[2], e3 = ep.refl_e[3];
    const vec4 dp = ep.depth_proj;
    const vec3 cp = ep.cam_pos;
    const float fx = float(X.x) + 0.5, fy = float(X.y) + 0.5;
    float w = fma(fx, e0.w, fy * e1.w);
    float z = fma(d, dp.x, dp.z);
    if (!(dp.w >= 1.0)) {
        z = (1.0 / (d * dp.y)) * z;
    }
    w = fma(z, e2.w, w) + e3.w;
    const float inv_w = 1.0 / w;
    const float py = (fma(z, e2.y, fma(fx, e0.y, fy * e1.y)) + e3.y) * inv_w;
    const float px = (fma(z, e2.x, fma(fx, e0.x, fy * e1.x)) + e3.x) * inv_w;
    const float pz = (fma(z, e2.z, fma(fx, e0.z, fy * e1.z)) + e3.z) * inv_w;

    const float inn = 1.0 / (sqrt(dot(n, n)) + 1e-10);
    float Nx = n.x * inn, Ny = n.y * inn, Nz = n.z * inn;
    const float vx = px - cp.x;
    const float vy = py - cp.y;
    const float vz = pz - cp.z;
    const float inv_v = 1.0 / (sqrt(vx * vx + vy * vy + vz * vz) + 1e-10);
    const float Vx = vx * inv_v, Vy = vy * inv_v, Vz = vz * inv_v;

#ifdef W64_D3D_GUIDES
    const float h = w64_r16f_at(gt, GS_HIT, gt.g[GS_HIT], X, pi);
#else
    const float h = w64_hit_at(ep, pi);
#endif
    const float hm = isnan(h) ? 1e7 : min(h, 1e7);
    const float hd = hm > 0.0 ? hm : 1e7;
    const float t = 2.0 * (Nx * Vx + Ny * Vy + Nz * Vz);
    const float Rx = fma(-Nx, t, Vx), Ry = fma(-Ny, t, Vy), Rz = fma(-Nz, t, Vz);
    const float Hx = hd * Rx, Hy = hd * Ry, Hz = hd * Rz;
    float dn = Nx * Hx + Ny * Hy + Nz * Hz;
    if (dn < 0.0) { Nx = -Nx; Ny = -Ny; Nz = -Nz; dn = -dn; }

    const float k = fma(Nz, Ny, fma(Nz, Nx, -(Ny * Nx)));
    const float idn = 1.0 / (isnan(dn) ? 1e-5 : max(dn, 1e-5));
    float ta = fma(k, -Ny, -Nx), tb = fma(k, -Nx, Nz), tc = fma(k, -Nz, Ny);
    const float r40 = -1.0 / idn;
    const float tl = 1.0 / (sqrt(ta * ta + tb * tb + tc * tc) + 1e-10);
    ta *= tl; tb *= tl; tc *= tl;
    const float s = idn * r40;
    const float u = (Hx * tb + Hy * ta + Hz * tc) * s;
    const float v = (Hz * fma(ta, Nx, -(tb * Ny)) + Hx * fma(tc, Ny, -(ta * Nz)) + Hy * fma(tb, Nz, -(tc * Nx))) * s;
    const float dist = sqrt(fma(r40, r40, fma(u, u, v * v)));
    const float qx = fma(Vx, dist, px), qy = fma(Vy, dist, py), qz = fma(Vz, dist, pz);

    const vec4 fm0 = ep.refl_fm[0], fm1 = ep.refl_fm[1], fm3 = ep.refl_fm[2];
    const float cw = fma(qz, fm3.z, fma(qx, fm3.x, qy * fm3.y)) + fm3.w;
    const float cy = fma(qz, fm0.z, fma(qx, fm0.x, qy * fm0.y)) + fm0.w;
    const float cz = fma(qz, fm1.z, fma(qx, fm1.x, qy * fm1.y)) + fm1.w;
    const bool ok = abs(cw) > 1e-5;
    const float icw = 1.0 / (ok ? cw : 1.0);
    const float sx = (ok ? cy * icw : 0.0) - fx;
    const float sy = (ok ? cz * icw : 0.0) - fy;
    return vec2(clamp(w64_g_nonan(sx), -256.0, 256.0) * hs.x,
                clamp(w64_g_nonan(sy), -256.0, 256.0) * hs.y);
}

bool w64_hist_inside(float px, float py, ivec2 hsz)
{
    return px >= 0.0 && py >= 0.0 && !(px > float(hsz.x)) && !(py > float(hsz.y));
}

void rr2_gather(uvec2 window)
{
    const uint l = gl_SubgroupInvocationID;
    const uint64_t ep_addr = (pc.extra0_addr != 0ul) ? pc.extra0_addr : W64_PRM_U64(W64_P_EXT_PARAM_ADDR);
    W64Enc0ParamBuf ep = W64Enc0ParamBuf(ep_addr);

    const int Wx = int(W64_PRM(W64_P_EX));
    const int Wy = int(W64_PRM(W64_P_EY));
    const ivec2 rsz = ivec2(ep.render_w, ep.render_h);
    const ivec2 hsz = ivec2(ep.hist_w, ep.hist_h);
    const ivec2 dsz = ivec2(ep.ds_w, ep.ds_h);
    const ivec2 d2sz = ivec2(ep.ds2_w, ep.ds2_h);
    const uint shift = W64_PRM(W64_P_SHIFT);

    const int x0 = int(window.x * 8u) - int(shift & 0xffffu);
    const int y0 = int(window.y * 8u) - int(shift >> 16u);
    g_pixel = ivec2(x0, y0) + ivec2(l & 7u, l >> 3u);
    const bool win_interior = (x0 >= 0 && x0 + 7 < min(Wx, rsz.x) &&
                               y0 >= 0 && y0 + 7 < min(Wy, rsz.y));
    ivec2 q, p;
    bool in_pad, side;
    int bx0, by0;
    [[branch]] if (win_interior) {
        q = g_pixel;
        p = g_pixel;
        in_pad = true;
        side = true;
        bx0 = x0;
        by0 = y0;
    } else {
        q = ivec2(w64_reflect_i(g_pixel.x, Wx), w64_reflect_i(g_pixel.y, Wy));
        p = ivec2(w64_reflect_i(q.x, rsz.x), w64_reflect_i(q.y, rsz.y));
        in_pad = (g_pixel.x >= 0 && g_pixel.y >= 0 && g_pixel.x < Wx && g_pixel.y < Wy);
        side = in_pad && (g_pixel.x == p.x && g_pixel.y == p.y);
        // w64_reflect_i is 1-Lipschitz, so the 8 pixels of any window always lie in [bx0, bx0+7] x [by0, by0+7].
        bx0 = w64_reflect_i(w64_reflect_i(x0, Wx), rsz.x);
        by0 = w64_reflect_i(w64_reflect_i(y0, Wy), rsz.y);
        [[unroll]] for (int i = 1; i < 8; ++i) {
            bx0 = min(bx0, w64_reflect_i(w64_reflect_i(x0 + i, Wx), rsz.x));
            by0 = min(by0, w64_reflect_i(w64_reflect_i(y0 + i, Wy), rsz.y));
        }
    }
    const uint pi = uint(p.y * rsz.x + p.x);

    const uint lut_idx = (ep.frame8 << 8u) | uint(((q.y & 15) << 4) | (q.x & 15));
    g_nz = ((uint(W64RoU16Buf(ep.lut_addr + uint64_t(lut_idx * 2u)).v[0]) >> 9u) << 13u) + (0x3000u - 0x80000u);

    const vec4 expo_v = W64RoF32x4Buf(ep.expo_addr).v[0];
    const float expo_cur = (ep.exposure_scale != 0.0) ? ep.exposure_scale : expo_v.x;
    const float expo_prv = (ep.prev_exposure_scale != 0.0) ? ep.prev_exposure_scale : expo_v.y;
    const float explog   = (abs(expo_v.w) < W64_G_INF) ? clamp(expo_v.w, -65504.0, 65504.0) : 0.0;
    const float rexp     = 1.0 / max(expo_prv, 1e-30);
    const bool expo_same = (expo_cur >= 1e-30) && (expo_cur < W64_G_INF) && (expo_cur == expo_prv);
    const uint eflags    = ep.enc0_flags;
    const uint opt_flags = ep.opt_flags;
    const bool reset     = ((ep.hist_off & 1u) != 0u) || ((pc.stage_flags & W64_FLAG_HIST_RESET) != 0u);

    // 10x10 LDS depth halo reusing XF[0..99] (zero extra LDS, 2 image_loads instead of 19).

    const uint u0 = l % 10u, v0 = l / 10u;
    const ivec2 q0 = w64_clampi(ivec2(bx0 - 1 + int(u0), by0 - 1 + int(v0)), rsz);
    const bool has1 = l < 36u;
    const uint idx1 = l + 64u;
    const uint u1 = idx1 % 10u, v1 = idx1 / 10u;
    const ivec2 q1 = w64_clampi(ivec2(bx0 - 1 + int(u1), by0 - 1 + int(v1)), rsz);
#ifdef W64_D3D_GUIDES
    GuideTab gt = GuideTab(ep.guide_tab_addr);
    const bool d_direct = gdirect(gt, GS_DEPTH);
    const uint d_flags = gflags(gt, GS_DEPTH);
    const bool hw_proj = d_direct && ((d_flags & 2u) != 0u);
    const bool mono_pos = ((gt.proj.w * gt.proj.x - gt.proj.y * gt.proj.z) * gt.depth_sign >= 0.0);
    float zd0 = 0.0, zd1 = 0.0;
    if (!d_direct) {
        const uint64_t d_addr = gt.buf[GS_DEPTH];
        zd0 = W64RoF32Buf(d_addr + uint64_t(uint(q0.y * rsz.x + q0.x) * 4u)).v[0];
        if (has1) zd1 = W64RoF32Buf(d_addr + uint64_t(uint(q1.y * rsz.x + q1.x) * 4u)).v[0];
    } else if ((d_flags & 4u) == 0u) {
        const uvec4 gd = gt.g[GS_DEPTH];
        const ivec2 o = ivec2(gd.w & 65535u, gd.w >> 16);
        float zdk0 = texelFetch(tex[gd.x], o + q0, 0).x;
        float zdk1 = 0.0;
        if (has1) zdk1 = texelFetch(tex[gd.x], o + q1, 0).x;
        zd0 = ((floatBitsToUint(zdk0) & 0x7fffffffu) > 0x7f800000u) ? 0.0 : zdk0;
        if (has1) zd1 = ((floatBitsToUint(zdk1) & 0x7fffffffu) > 0x7f800000u) ? 0.0 : zdk1;
    }
    XF[l] = floatBitsToUint(zd0);
    if (has1) XF[idx1] = floatBitsToUint(zd1);
#else
    const uint64_t d_addr = ep.depth_addr;
    float zd0 = W64RoF32Buf(d_addr + uint64_t(uint(q0.y * rsz.x + q0.x) * 4u)).v[0];
    float zd1 = 0.0;
    if (has1) zd1 = W64RoF32Buf(d_addr + uint64_t(uint(q1.y * rsz.x + q1.x) * 4u)).v[0];
    XF[l] = floatBitsToUint(zd0);
    if (has1) XF[idx1] = floatBitsToUint(zd1);
#endif
    W64_WAVE_SYNC

    const uint hx = uint(p.x - bx0), hy = uint(p.y - by0);
    const uint h00 = hy * 10u + hx;
    const float d_center = uintBitsToFloat(XF[h00 + 11u]);
#ifdef W64_D3D_GUIDES
    float dn = hw_proj ? (mono_pos ? d_center : -d_center) : abs(d_center);
#else
    float dn = abs(d_center);
#endif
    float df = dn;
    ivec2 qn = p, qf = p;
    [[unroll]] for (int dy = -1; dy <= 1; ++dy) {
        [[unroll]] for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const ivec2 s_ = w64_clampi(p + ivec2(dx, dy), rsz);
            const float dv = uintBitsToFloat(XF[h00 + uint(dy + 1) * 10u + uint(dx + 1)]);
#ifdef W64_D3D_GUIDES
            const float k_ = hw_proj ? (mono_pos ? dv : -dv) : abs(dv);
#else
            const float k_ = abs(dv);
#endif
            const bool lo = !(k_ >= dn);
            const bool hi = !lo && (k_ > df);
            if (lo) { dn = k_; qn = s_; }
            if (hi) { df = k_; qf = s_; }
        }
    }

    float g_zc = d_center;
#ifdef W64_D3D_GUIDES
    if (hw_proj) {
        const float den = d_center * gt.proj.y - gt.proj.x;
        g_zc = abs(den) > 1e-20 ? (gt.proj.z - d_center * gt.proj.w) / den * gt.depth_sign : 1e30;
    }
#endif

    // Hoist hot ep vectors once so ACO coalesces s_load_b256/b512 across the gather body.
    const vec4 enc0_sc  = ep.enc0_scalars;
    const vec4 mv_xf    = ep.mv_xform;
    const vec4 scale_ri = ep.scale_ri;
    const vec4 inv_ri   = ep.inv_ri;
    const vec4 hid_ds   = ep.hid_ds;
    const vec4 opt_g    = ep.opt_g;

    vec2 mC_raw, mB_raw, mA_raw;
#ifdef W64_D3D_GUIDES
    const uvec4 gm_g = gt.g[GS_MV];
    const uvec4 nrm_g = gt.g[GS_NORMALS];
    const uvec4 rgh_g = gt.g[GS_ROUGH];
    {
        const uint m_flags = (gm_g.z >> 16u) & 255u;
        if ((m_flags & 12u) != 0u) {
            if ((m_flags & 4u) != 0u) {
                mC_raw = vec2(0.0); mB_raw = vec2(0.0); mA_raw = vec2(0.0);
            } else {
                const ivec2 mo = ivec2(gm_g.w & 65535u, gm_g.w >> 16u);
                const vec2 c0 = texelFetch(tex[gm_g.x], mo + p, 0).xy;
                const vec2 c1 = texelFetch(tex[gm_g.x], mo + qf, 0).xy;
                const vec2 c2 = texelFetch(tex[gm_g.x], mo + qn, 0).xy;
                mC_raw = vec2(f16vec2(clamp(mix(c0, vec2(0.0), greaterThan(floatBitsToUint(c0) & uvec2(0x7fffffffu), uvec2(0x7f800000u))), -65504.0, 65504.0)));
                mB_raw = vec2(f16vec2(clamp(mix(c1, vec2(0.0), greaterThan(floatBitsToUint(c1) & uvec2(0x7fffffffu), uvec2(0x7f800000u))), -65504.0, 65504.0)));
                mA_raw = vec2(f16vec2(clamp(mix(c2, vec2(0.0), greaterThan(floatBitsToUint(c2) & uvec2(0x7fffffffu), uvec2(0x7f800000u))), -65504.0, 65504.0)));
            }
        } else {
            const uint64_t m_addr = gt.buf[GS_MV];
            mC_raw = vec2(W64RoF16x2Buf(m_addr + uint64_t(pi * 4u)).v[0]);
            mB_raw = vec2(W64RoF16x2Buf(m_addr + uint64_t(uint(qf.y * rsz.x + qf.x) * 4u)).v[0]);
            mA_raw = vec2(W64RoF16x2Buf(m_addr + uint64_t(uint(qn.y * rsz.x + qn.x) * 4u)).v[0]);
        }
    }
    vec3 nrm = w64_nrm_at(gt, nrm_g, p, pi);
    const float rough = w64_r16f_at(gt, GS_ROUGH, rgh_g, p, pi);
#else
    {
        const uint64_t m_addr = ep.mv_addr;
        mC_raw = vec2(W64RoF16x2Buf(m_addr + uint64_t(pi * 4u)).v[0]);
        mB_raw = vec2(W64RoF16x2Buf(m_addr + uint64_t(uint(qf.y * rsz.x + qf.x) * 4u)).v[0]);
        mA_raw = vec2(W64RoF16x2Buf(m_addr + uint64_t(uint(qn.y * rsz.x + qn.x) * 4u)).v[0]);
    }
    vec3 nrm = w64_nrm_at(ep, pi);
    const float rough = w64_rough_at(ep, pi);
#endif
    const vec2 mC = (mC_raw + mv_xf.zw) * mv_xf.xy;
    const vec2 mB = (mB_raw + mv_xf.zw) * mv_xf.xy;
    const vec2 mA = (mA_raw + mv_xf.zw) * mv_xf.xy;

    // Specular reflection motion vector: SpecularMvec > OPTF_NO_HIT > reflection_mv().
    vec2 mS;
    if ((eflags & W64_ENC0_HAS_SMV) != 0u && ep.smv_addr != 0ul) {
        const vec2 sm = vec2(W64RoF16x2Buf(ep.smv_addr + uint64_t(pi * 4u)).v[0]);
        mS = (sm + mv_xf.zw) * mv_xf.xy;
    } else if ((opt_flags & 1u) != 0u) {
        mS = mC;
    } else {
#ifdef W64_D3D_GUIDES
        mS = w64_reflection_mv(ep, gt, p, pi, nrm, g_zc, scale_ri.zw);
#else
        mS = w64_reflection_mv(ep, p, pi, nrm, g_zc, scale_ri.zw);
#endif
    }

    const bool hist_tex_on = (eflags & W64_ENC0_HIST_TEX) != 0u;
    if (side) {
        const uint64_t pmv2_a = ep.pmv2_addr;
        const uint64_t ero_a  = ep.ero_addr;
        const uint64_t nond_a = ep.nond_addr;
        if (hist_tex_on) {
#ifdef W64_D3D_GUIDES
            imageStore(d3d_uav[1], p, vec4(mA, mS));
#else
            const uint pmv_cur = ((eflags & W64_ENC0_HIST_CUR1) != 0u) ? 1u : 0u;
            imageStore(hist_uav[2u + pmv_cur], p, vec4(mA, mS));
#endif
        } else if (pmv2_a != 0ul) {
            W64F16x4Buf(pmv2_a + uint64_t(pi * 8u)).v[0] = f16vec4(float16_t(mA.x), float16_t(mA.y),
                                                                   float16_t(mS.x), float16_t(mS.y));
        }
        if (ero_a != 0ul) {
            W64F16x2Buf(ero_a + uint64_t(pi * 4u)).v[0] = f16vec2(float16_t(mB.x), float16_t(mB.y));
        }
        if (nond_a != 0ul) {
            W64F16x2Buf(nond_a + uint64_t(pi * 4u)).v[0] = f16vec2(float16_t(mC.x), float16_t(mC.y));
        }
    }

    // Motion consistency against previous frame's PrevMvec1.
    const float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;
    const vec2 j = ep.jitter;
    const vec2 pj = ep.prev_jitter;
    const float bx = (fx - j.x) + pj.x;
    const float by = (fy - j.y) + pj.y;
    const float s8 = scale_ri.x, s9 = scale_ri.y;
    const float ea0 = mA.x * s8, ea1 = mA.y * s9, r0 = mS.x * s8, r1 = mS.y * s9;

    // Issue PrevMvec1 loads ahead of col/al/sp guide fetches so TMU and L2 latencies overlap.
    vec2 pma = vec2(0.0), pmr = vec2(0.0);
    if (!reset) {
        if (hist_tex_on) {
            const vec2 ca = w64_tmu_coord(vec2(ea0 + bx, ea1 + by), rsz);
            const vec2 cr = w64_tmu_coord(vec2(bx + r0, by + r1), rsz);
#ifdef W64_D3D_GUIDES
            pma = textureLod(sampler2D(hist_tex[0], hist_smp), ca, 0.0).xy;
            pmr = textureLod(sampler2D(hist_tex[0], hist_smp), cr, 0.0).zw;
#else
            const uint pm1_slot = 2u + (((eflags & W64_ENC0_HIST_CUR1) != 0u) ? 0u : 1u);
            pma = textureLod(sampler2D(hist_tex[pm1_slot], hist_smp), ca, 0.0).xy;
            pmr = textureLod(sampler2D(hist_tex[pm1_slot], hist_smp), cr, 0.0).zw;
#endif
        } else {
            const float ua = (ea0 + bx) * inv_ri.x;
            const float va = (ea1 + by) * inv_ri.y;
            const float ur = (bx + r0) * inv_ri.x;
            const float vr0 = (by + r1) * inv_ri.y;
            const uint64_t pm1_addr = ep.pm1_addr;
            pma = w64_bl_pm1_xy(pm1_addr, ua, va, rsz);
            pmr = w64_bl_pm1_zw(pm1_addr, ur, vr0, rsz);
        }
    }

    // Exposed colour, albedo, specular (hoist GuideTab entries gt.g[0..2] into one burst).
#ifdef W64_D3D_GUIDES
    const uvec4 col_g = gt.g[GS_COLOR];
    const uvec4 alb_g = gt.g[GS_ALBEDO];
    const uvec4 spc_g = gt.g[GS_SPEC];
    const vec3 raw_col = w64_col_at(gt, col_g, p, pi);
    const vec3 al_raw = w64_rgba8_at(gt, GS_ALBEDO, alb_g, p, pi);
    const vec3 sp_raw = w64_rgba8_at(gt, GS_SPEC, spc_g, p, pi);
#else
    const vec3 raw_col = w64_col_at(ep, pi);
    const vec3 al_raw = w64_alb_at(ep, pi);
    const vec3 sp_raw = w64_spec_at(ep, pi);
#endif

    vec2 mv_err = vec2(W64_G_TINY);
    if (!reset) {
        const float sc = enc0_sc.x, g_mv = opt_g.z;
        const float d0 = clamp(w64_g_nonan(fma(-pma.x, s8, ea0) * g_mv), -1000.0, 1000.0) * sc;
        const float d1 = clamp(w64_g_nonan(fma(-pma.y, s9, ea1) * g_mv), -1000.0, 1000.0) * sc;
        const float d2 = clamp(w64_g_nonan(fma(-pmr.x, s8, r0) * g_mv), -1000.0, 1000.0) * sc;
        const float d3 = clamp(w64_g_nonan(fma(-pmr.y, s9, r1) * g_mv), -1000.0, 1000.0) * sc;
        const float m1 = fma(d0, d0, d1 * d1), m2 = fma(d2, d2, d3 * d3);
        float disocc_v = 0.0;
        if ((eflags & W64_ENC0_HAS_DISOCC) != 0u && ep.disocc_addr != 0ul) {
            disocc_v = w64_opt_r32(ep.disocc_addr, p, rsz.x);
        }
        const float occ = 1.0 + disocc_v;
        const float lm1 = max(occ + ((m1 > 0.0) ? sqrt(m1) : 0.0), W64_G_TINY);
        const float lm2 = max(occ + ((m2 > 0.0) ? sqrt(m2) : 0.0), W64_G_TINY);
        const float klog = 0.69314718246459960938 * enc0_sc.y;
        mv_err = vec2(min(w64_g_nonan(log2(lm1) * klog), 1000.0),
                      min(w64_g_nonan(log2(lm2) * klog), 1000.0)) + vec2(W64_G_TINY);
    }

    const vec3 col_e = expo_cur * raw_col;
    const vec3 col_n = vec3(w64_g_nonan(col_e.x), w64_g_nonan(col_e.y), w64_g_nonan(col_e.z));
    const vec3 col_c = clamp(col_n, vec3(-65504.0), vec3(65504.0));
    g_color = col_c;
    const uint64_t dfn_addr = ep.dfn_addr;
    if (in_pad && dfn_addr != 0ul) {
        const uint gid = uint(g_pixel.y * Wx + g_pixel.x);
        W64F16x4Buf(dfn_addr + uint64_t(gid * 8u)).v[0] = f16vec4(float16_t(col_c.x), float16_t(col_c.y),
                                                                  float16_t(col_c.z), 0.0hf);
    }

    // For c <= -65504.0, fma(c, 100.0, 1.0) <= -6550399.0 < 1e-4, so w64_g_enc(col_c, 1.0)
    // is bit-identical (0-ULP) to w64_g_enc(min(col_n, 65504.0), 1.0).
    const vec3 lc = w64_g_enc(col_c, 1.0);

    // Optional wide guides (all 4 live natively in XF16/XF12 without a 64 B/px DRAM buffer).
    // Guarded by eflags so the hot path skips all 4 s_load_b64 + s_wait_kmcnt when absent.
    float x288 = W64_G_TINY, x320 = W64_G_TINY, x304 = W64_G_TINY;
    float x352 = opt_g.y;
    if ((eflags & (W64_ENC0_HAS_SSS | W64_ENC0_HAS_RESP | W64_ENC0_HAS_CBT | W64_ENC0_HAS_DOF)) != 0u) {
        const uint64_t sss_a  = ep.sss_addr;
        const uint64_t resp_a = ep.resp_addr;
        const uint64_t cbt_a  = ep.cbt_addr;
        const uint64_t dof_a  = ep.dof_addr;
        if (sss_a != 0ul) {
            x288 = w64_g_slog(w64_g_fin(expo_cur * w64_opt_r32(sss_a, p, rsz.x)));
        }
        if (cbt_a != 0ul) {
            const uvec2 w = W64RoU32x2Buf(cbt_a + uint64_t(pi * 8u)).v[0];
            const vec3 cbt = vec3(unpackFloat2x16(w.x), unpackFloat2x16(w.y).x);
            const vec3 col_pos = min(col_n, vec3(65504.0));
            const vec3 d = col_pos - expo_cur * cbt;
            x320 = w64_g_slog(w64_g_fin(fma(d.z, 0.25, fma(d.x, 0.25, d.y * 0.5))));
        }
        if (dof_a != 0ul) {
            x304 = w64_g_slog(w64_g_fin(expo_cur * W64RoF32Buf(dof_a + uint64_t(pi * 4u)).v[0]));
        }
        if (resp_a != 0ul) {
            const float rv = fma(W64RoF32Buf(resp_a + uint64_t(pi * 4u)).v[0],
                                 opt_g.x, opt_g.y);
            x352 = isnan(rv) ? 0.0 : clamp(rv, -8.0, 8.0);
        }
    }
    x352 += W64_G_TINY;

    // Reprojected colour history (dilated, non-dilated, ds2, eroded, specular).
    const float hk = enc0_sc.z;
    const float ox = fx - j.x, oy = fy - j.y;
    const float hs0 = scale_ri.z, hs1 = scale_ri.w;
    const float iu = inv_ri.z, iv = inv_ri.w;

    const vec2 hA = vec2(fma(ox, hs0, mA.x), fma(oy, hs1, mA.y));
    const vec2 hC = vec2(fma(ox, hs0, mC.x), fma(oy, hs1, mC.y));
    const vec2 hB = vec2(fma(ox, hs0, mB.x), fma(oy, hs1, mB.y));
    const vec2 hS = vec2(fma(ox, hs0, mS.x), fma(oy, hs1, mS.y));
    const bool vA = !reset && w64_hist_inside(hA.x, hA.y, hsz);
    const bool vC = !reset && w64_hist_inside(hC.x, hC.y, hsz);
    const bool vB = !reset && w64_hist_inside(hB.x, hB.y, hsz);
    const bool vS = !reset && w64_hist_inside(hS.x, hS.y, hsz);

    // Reprojected colour & recurrent hidden history (HW TMU textureLod when W64_ENC0_HIST_TEX, else BDA).
    vec3 h0, h1, h2, h3, h4;
    vec4 fA, fS;
    const float h_sc = enc0_sc.w;
    if (hist_tex_on) {
        const vec2 ds_sc  = vec2(iu * float(dsz.x), iv * float(dsz.y));
        const vec2 ds2_sc = vec2(iu * float(d2sz.x), iv * float(d2sz.y));
#ifdef W64_D3D_GUIDES
#define W64_HT_DS  2u
#define W64_HT_DS2 3u
#define W64_HT_HID 1u
#else
#define W64_HT_DS  5u
#define W64_HT_DS2 6u
#define W64_HT_HID 4u
#endif
        [[branch]] if (subgroupAll(vA && vC && vB && vS)) {
            const vec2 c_s0 = hA * ds_sc;
            const vec2 c_s1 = hC * ds_sc;
            const vec2 c_s3 = hB * ds_sc;
            const vec2 c_s4 = hS * ds_sc;
            const vec2 c_s2 = hC * ds2_sc;
            const vec2 c_fA = w64_tmu_coord(fma(hA, scale_ri.xy, pj), rsz);
            const vec2 c_fS = w64_tmu_coord(fma(hS, scale_ri.xy, pj), rsz);
            const vec3 s0 = textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), c_s0, 0.0).xyz;
            const vec3 s1 = textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), c_s1, 0.0).xyz;
            const vec3 s3 = textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), c_s3, 0.0).xyz;
            const vec3 s4 = textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), c_s4, 0.0).xyz;
            const vec3 s2 = textureLod(sampler2D(hist_tex[W64_HT_DS2], hist_smp), c_s2, 0.0).xyz;
            const vec4 rA = textureLod(sampler2D(hist_tex[W64_HT_HID], hist_smp), c_fA, 0.0);
            const vec4 rS = textureLod(sampler2D(hist_tex[W64_HT_HID], hist_smp), c_fS, 0.0);
            [[branch]] if (expo_same) {
                h0 = w64_g_hist_same(s0, hk);
                h1 = w64_g_hist_same(s1, hk);
                h3 = w64_g_hist_same(s3, hk);
                h4 = w64_g_hist_same(s4, hk);
                h2 = w64_g_hist_same(s2, hk);
            } else {
                h0 = w64_g_hist(s0, expo_cur, rexp, hk);
                h1 = w64_g_hist(s1, expo_cur, rexp, hk);
                h3 = w64_g_hist(s3, expo_cur, rexp, hk);
                h4 = w64_g_hist(s4, expo_cur, rexp, hk);
                h2 = w64_g_hist(s2, expo_cur, rexp, hk);
            }
            fA = fma(rA, vec4(h_sc), vec4(W64_G_TINY));
            fS = fma(rS, vec4(h_sc), vec4(W64_G_TINY));
        } else {
            const vec3 hc = vec3(min(w64_g_nonan(lc.x * hk), 1024.0),
                                 min(w64_g_nonan(lc.y * hk), 1024.0),
                                 min(w64_g_nonan(lc.z * hk), 1024.0)) + vec3(W64_G_TINY);
            h0 = hc; h1 = hc; h2 = hc; h3 = hc; h4 = hc;
            fA = vec4(W64_G_TINY); fS = vec4(W64_G_TINY);
            if (vA) {
                h0 = w64_g_hist_fast(textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), hA * ds_sc, 0.0).xyz, expo_cur, rexp, hk, expo_same);
                fA = fma(textureLod(sampler2D(hist_tex[W64_HT_HID], hist_smp), w64_tmu_coord(fma(hA, scale_ri.xy, pj), rsz), 0.0), vec4(h_sc), vec4(W64_G_TINY));
            }
            if (vC) {
                h1 = w64_g_hist_fast(textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), hC * ds_sc,  0.0).xyz, expo_cur, rexp, hk, expo_same);
                h2 = w64_g_hist_fast(textureLod(sampler2D(hist_tex[W64_HT_DS2], hist_smp), hC * ds2_sc, 0.0).xyz, expo_cur, rexp, hk, expo_same);
            }
            if (vB) h3 = w64_g_hist_fast(textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), hB * ds_sc, 0.0).xyz, expo_cur, rexp, hk, expo_same);
            if (vS) {
                h4 = w64_g_hist_fast(textureLod(sampler2D(hist_tex[W64_HT_DS],  hist_smp), hS * ds_sc, 0.0).xyz, expo_cur, rexp, hk, expo_same);
                fS = fma(textureLod(sampler2D(hist_tex[W64_HT_HID], hist_smp), w64_tmu_coord(fma(hS, scale_ri.xy, pj), rsz), 0.0), vec4(h_sc), vec4(W64_G_TINY));
            }
        }
#undef W64_HT_DS
#undef W64_HT_DS2
#undef W64_HT_HID
    } else {
        const vec3 hc = vec3(min(w64_g_nonan(lc.x * hk), 1024.0),
                             min(w64_g_nonan(lc.y * hk), 1024.0),
                             min(w64_g_nonan(lc.z * hk), 1024.0)) + vec3(W64_G_TINY);
        h0 = hc; h1 = hc; h2 = hc; h3 = hc; h4 = hc;
        fA = vec4(W64_G_TINY); fS = vec4(W64_G_TINY);
        // Hoist history base BDAs once across vA/vC/vB/vS (collapses 6 s_loads + 6 s_wait_kmcnt into 1 burst).
        const uint64_t hidden_addr = ep.hidden_addr;
        const uint64_t ds_addr     = ep.ds_addr;
        const uint64_t ds2_addr    = ep.ds2_addr;
        if (vA) h0 = w64_g_hist_fast(w64_bl_10(ds_addr, dsz, hA.x * iu, hA.y * iv), expo_cur, rexp, hk, expo_same);
        if (vC) {
            const float uC = hC.x * iu, vC_ = hC.y * iv;
            h1 = w64_g_hist_fast(w64_bl_10(ds_addr, dsz, uC, vC_), expo_cur, rexp, hk, expo_same);
            const float u2 = (uC * float(dsz.x)) * hid_ds.z;
            const float v2 = (vC_ * float(dsz.y)) * hid_ds.w;
            h2 = w64_g_hist_fast(w64_bl_10(ds2_addr, d2sz, u2, v2), expo_cur, rexp, hk, expo_same);
        }
        if (vB) h3 = w64_g_hist_fast(w64_bl_10(ds_addr, dsz, hB.x * iu, hB.y * iv), expo_cur, rexp, hk, expo_same);
        if (vS) h4 = w64_g_hist_fast(w64_bl_10(ds_addr, dsz, hS.x * iu, hS.y * iv), expo_cur, rexp, hk, expo_same);

        // Recurrent hidden state at dilated (fA) and reflection (fS) reprojections.
        const float r0_x = inv_ri.z, r0_y = inv_ri.w;
        const float r1_x = hid_ds.x, r1_y = hid_ds.y;
        if (vA) fA = fma(w64_bl_hid(hidden_addr, fma(hA.x, r0_x, r1_x), fma(hA.y, r0_y, r1_y), rsz), vec4(h_sc), vec4(W64_G_TINY));
        if (vS) fS = fma(w64_bl_hid(hidden_addr, fma(hS.x, r0_x, r1_x), fma(hS.y, r0_y, r1_y), rsz), vec4(h_sc), vec4(W64_G_TINY));
    }

    vec4 nr = vec4(nrm, rough);
    if (((al_raw.y + sp_raw.y) + (al_raw.x + sp_raw.x)) + (al_raw.z + sp_raw.z) == 0.0) nr = vec4(0.0);
    nr = clamp(nr, vec4(-2.0), vec4(2.0)) + vec4(W64_G_TINY);
    const vec3 al = clamp(al_raw, vec3(-0.25), vec3(2.0)) + vec3(W64_G_TINY);
    const vec3 sp = clamp(sp_raw, vec3(-0.25), vec3(2.0)) + vec3(W64_G_TINY);

    // Ensure all LDS reads from the XF[0..99] depth halo finish before writing packed XF[] features.
    W64_WAVE_SYNC

    // Write packed FP8 features into XF[] at k-order token slot w64_uninter(l).
    const uint slot = w64_uninter(l);
#ifdef RR2_XF12
    const uint r = 12u * slot;
    XF[r + 0u]  = w64_g_word(lc.x, lc.y, al.y, al.z);
    XF[r + 1u]  = w64_g_word(lc.z, h0.x, sp.x, sp.y);
    XF[r + 2u]  = w64_g_word(h0.y, h0.z, sp.z, nr.x);
    XF[r + 3u]  = w64_g_word(h1.x, h1.y, nr.y, nr.z);
    XF[r + 4u]  = w64_g_word(h1.z, h2.x, nr.w, mv_err.x);
    XF[r + 5u]  = w64_g_word(h2.y, h2.z, fA.x, fA.y);
    XF[r + 6u]  = w64_g_word(h3.x, h3.y, fA.z, fA.w);
    XF[r + 7u]  = w64_g_word(h3.z, al.x, x320, x288);
    XF[r + 8u]  = w64_g_word(x304, x352, fS.y, fS.z);
    XF[r + 9u]  = w64_g_word(explog + W64_G_TINY, h4.x, fS.w, W64_G_TINY);
    XF[r + 10u] = w64_g_pair(h4.y, h4.z);
    XF[r + 11u] = w64_g_pair(mv_err.y, fS.x);
#else
    const uint r = 16u * slot;
    XF[r + 0u]  = w64_g_word(lc.x, lc.y, al.y, al.z);
    XF[r + 1u]  = w64_g_word(lc.z, h0.x, sp.x, sp.y);
    XF[r + 2u]  = w64_g_word(h0.y, h0.z, sp.z, nr.x);
    XF[r + 3u]  = w64_g_word(h1.x, h1.y, nr.y, nr.z);
    XF[r + 4u]  = w64_g_word(h1.z, h2.x, nr.w, mv_err.x);
    XF[r + 5u]  = w64_g_word(h2.y, h2.z, fA.x, fA.y);
    XF[r + 6u]  = w64_g_word(h3.x, h3.y, fA.z, fA.w);
    XF[r + 7u]  = w64_g_word(h3.z, al.x, x320, x288);
    XF[r + 8u]  = w64_g_pair(x304, x352);
    XF[r + 9u]  = w64_g_pair(explog + W64_G_TINY, h4.x);
    XF[r + 10u] = w64_g_pair(h4.y, h4.z);
    XF[r + 11u] = w64_g_pair(mv_err.y, fS.x);
    XF[r + 12u] = w64_g_pair(fS.y, fS.z);
    XF[r + 13u] = w64_g_pair(fS.w, W64_G_TINY);
    XF[r + 14u] = 0u;
    XF[r + 15u] = 0u;
#endif
}

// Guide-head tail matching onr_block_w1.glsl DFN2: writes gOutOff (full-res) and gHalfOff (2x2 mean).
void rr2_guide()
{
    const uint l = gl_SubgroupInvocationID;
    const uint ex = W64_PRM(W64_P_EX);
    const uint ey = W64_PRM(W64_P_EY);
    const float scale = float(uint16BitsToFloat16(uint16_t(W64_PRM(W64_P_S0_S1) & 0xffffu)));
    const vec3 s = vec3(HD[4u * l], HD[4u * l + 1u], HD[4u * l + 2u]);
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

#endif  // ONR_W64_RR2_GATHER64_GLSL
