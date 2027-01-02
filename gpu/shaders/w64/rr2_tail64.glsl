// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/rr/rr2_tail64.glsl (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Wave64 FP32 dec0_1 output tail writing OtterRR's exact LT_TILE16 (16 B/px) tile_, optional
// dfn_out (rgba16f, stride dfn_stride), MvecFactors (unorm8x4), HiddenHistory (snorm8x4),
// optional aniso (rgba16f), and optional ajab (unorm8x4 when tile_ is absent).
//
// Input contract: rr2_w.glsl (KIND == 5, RR2_TAIL64) stores 12 packed f16vec2 words per token
// (raster order l = ty * 8 + tx) into shared uint SM[1024], holding natural channels 0..23:
//   ch  0..2  : DFN gain logits (g0, g1, g2)
//   ch  3     : DFN blend gate logit (g3)
//   ch  4..6  : AjabGateOgate logits (ajab.xyz)
//   ch  7..9  : Aniso logits (a, b, t)
//   ch 10..13 : MvecFactors logits (softmax of 4)
//   ch 14..17 : HiddenHistory logits (tanh of 4)
// Matches head_px() in gpu/shaders/include/onr_block_w1.glsl and onr_post_main.glsl LT_TILE16.
//
// Includer must include w64_common.glsl, declare W64_PUSH_CONSTANTS, and provide SM[].
#ifndef ONR_W64_RR2_TAIL64_GLSL
#define ONR_W64_RR2_TAIL64_GLSL

layout(set = 0, binding = 1) uniform writeonly image2D hist_uav[8];

#define W64_TC(k) vec2(unpackFloat2x16(SM[12u * l + uint(k)]))

vec3 w64_tsig3(vec3 x) { return 1.0 / (exp2(x * uintBitsToFloat(0xBFB8AA3Bu)) + 1.0); }
vec2 w64_tsig2(vec2 x) { return 1.0 / (exp2(x * uintBitsToFloat(0xBFB8AA3Bu)) + 1.0); }
float w64_tsig1(float x) { return 1.0 / (exp2(x * uintBitsToFloat(0xBFB8AA3Bu)) + 1.0); }

vec4 w64_ttanh4(vec4 x)
{
    const vec4 xc = clamp(x, vec4(-20.0), vec4(20.0));
    return 2.0 / (exp2(xc * (2.0 * uintBitsToFloat(0xBFB8AA3Bu))) + 1.0) - 1.0;
}

float w64_ttanh1(float x)
{
    const float xc = clamp(x, -20.0, 20.0);
    return 2.0 / (exp2(xc * (2.0 * uintBitsToFloat(0xBFB8AA3Bu))) + 1.0) - 1.0;
}

// Match onr_block.glsl LT_HM RNE unorm8/snorm8 encoding.
uint w64_unorm8(float v)
{
    return floatBitsToUint(fma(clamp(v, 0.0, 1.0), 255.0, 12582912.0)) & 255u;
}

uint w64_snorm8(float v)
{
    return floatBitsToUint(fma(clamp(v, -1.0, 1.0), 127.0, 12582912.0)) & 255u;
}

uint w64_snorm8_clamped(float v)
{
    return floatBitsToUint(fma(v, 127.0, 12582912.0)) & 255u;
}

// Match onr_post.glsl post_encode(): 0.36 * log10(1 + 100 * y).
vec3 w64_post_encode(vec3 y)
{
    const vec3 t = max(fma(y, vec3(100.0), vec3(1.0)), vec3(uintBitsToFloat(0x38d1b717u)));
    return (log2(t) * uintBitsToFloat(0x3e9a209bu)) * uintBitsToFloat(0x3eb851ecu);
}

#if defined(W64_FLOW) && W64_FLOW
#define W64_TAIL_IN_F16X4 W64CoherentF16x4Buf
#else
#define W64_TAIL_IN_F16X4 W64F16x4Buf
#endif
#define W64_TAIL_OUT_U32   W64U32Buf
#define W64_TAIL_OUT_U32X4 W64U32x4Buf
#define W64_TAIL_OUT_F16X4 W64F16x4Buf

vec3 w64_tguide(uint64_t base_addr, uint idx)
{
    const f16vec4 g = W64_TAIL_IN_F16X4(base_addr + uint64_t(idx * 8u)).v[0];
    return vec3(g.xyz);
}

void rr2_tail(uvec2 win)
{
    const uint l = gl_SubgroupInvocationID;
    const uint ex = W64_PRM(W64_P_EX);
    const uint ey = W64_PRM(W64_P_EY);
    const uint out_w_raw = W64_PRM(W64_P_OUT_W);
    const uint out_h_raw = W64_PRM(W64_P_OUT_H);
    const uint out_w = (out_w_raw != 0u) ? out_w_raw : ex;
    const uint out_h = (out_h_raw != 0u) ? out_h_raw : ey;
    const uint dfn_stride_raw = W64_PRM(W64_P_DFN_STRIDE);
    const uint dfn_stride = (dfn_stride_raw != 0u) ? dfn_stride_raw : ex;
    const uint shift = W64_PRM(W64_P_SHIFT);

    const ivec2 p = ivec2(win * 8u) - ivec2(shift & 0xffffu, shift >> 16u) + ivec2(l & 7u, l >> 3u);
    if (p.x >= 0 && p.y >= 0 && p.y < int(out_h) && p.x < int(ex)) {
        const vec2 c0 = W64_TC(0u), c1 = W64_TC(1u), c2 = W64_TC(2u), c3 = W64_TC(3u);
        const vec2 c4 = W64_TC(4u), c5 = W64_TC(5u), c6 = W64_TC(6u), c7 = W64_TC(7u), c8 = W64_TC(8u);

        // DFN upsample + skip blend (channels 0..2 = gain logits, channel 3 = g3 blend gate).
        const float s_dfn = float(uint16BitsToFloat16(uint16_t(W64_PRM(W64_P_S_DFN) & 0xffffu)));
        const float g3 = w64_tsig1(c1.y);
        const float omg = 1.0 - g3;
        const vec3 g012 = w64_tsig3(vec3(c0, c1.x));

        uint64_t below_addr = W64_PRM_U64(W64_P_DFN_BELOW_ADDR);
        if (below_addr == 0ul) below_addr = pc.arena_addr + uint64_t(W64_PRM(W64_P_GUIDE_IN_OFF));
        uint64_t skip_addr = W64_PRM_U64(W64_P_DFN_SKIP_ADDR);
        if (skip_addr == 0ul) skip_addr = pc.arena_addr + uint64_t(W64_PRM(W64_P_GUIDE_ENC_OFF));

        // Match onr_block.glsl upsample_below(p) bilinear footprint (0.75/0.25 with edge clamp).
        const ivec2 h = ivec2(ex >> 1u, ey >> 1u);
        const ivec2 i0 = max(p - ivec2(1), ivec2(0)) >> 1;
        const ivec2 i1 = min(i0 + ivec2(1), h - ivec2(1));
        const vec2 f = mix(mix(vec2(0.75), vec2(0.25), equal(p & ivec2(1), ivec2(1))),
                           vec2(0.0), equal(p, ivec2(0)));
        const uint r0 = uint(i0.y * h.x), r1 = uint(i1.y * h.x);
        const vec3 u = mix(mix(w64_tguide(below_addr, r0 + uint(i0.x)),
                               w64_tguide(below_addr, r0 + uint(i1.x)), f.x),
                           mix(w64_tguide(below_addr, r1 + uint(i0.x)),
                               w64_tguide(below_addr, r1 + uint(i1.x)), f.x), f.y);

        const uint di8 = (uint(p.y) * dfn_stride + uint(p.x)) * 8u;
        const vec4 sk = vec4(W64_TAIL_IN_F16X4(skip_addr + uint64_t(di8)).v[0]);
        const vec3 oc = min(fma(sk.xyz, vec3(omg), u * (g012 * s_dfn) * g3), vec3(65504.0));
        const float ow = min(sk.w * omg, 65504.0);

        if ((pc.stage_flags & W64_FLAG_EXPORT_DFN) != 0u && pc.extra1_addr != 0ul) {
            W64_TAIL_OUT_F16X4(pc.extra1_addr + uint64_t(di8)).v[0] = f16vec4(float16_t(oc.x), float16_t(oc.y),
                                                                               float16_t(oc.z), float16_t(ow));
        }

        if (p.x < int(out_w)) {
            const uint pi = uint(p.y) * out_w + uint(p.x);
            const uint pi4 = pi * 4u;
            const bool write_tile = ((pc.stage_flags & W64_FLAG_WRITE_TILE16) != 0u) && (pc.extra0_addr != 0ul);

            // ajab (channels 4..6): packed into tile_.w or written standalone when tile_ is absent.
            const vec3 aj_f = w64_tsig3(vec3(c2, c3.x));
            const uint ajx = w64_unorm8(aj_f.x);
            const uint ajy = w64_unorm8(aj_f.y);
            const uint ajz = w64_unorm8(aj_f.z);
            const uint ajw = ajx | (ajy << 8u) | (ajz << 16u);
            const uint64_t ajab_addr = W64_PRM_U64(W64_P_AJAB_ADDR);
            if (!write_tile && (pc.stage_flags & W64_FLAG_WRITE_AJAB) != 0u && ajab_addr != 0ul) {
                W64_TAIL_OUT_U32(ajab_addr + uint64_t(pi4)).v[0] = ajw;
            }

            // MvecFactors (channels 10..13): softmax -> unorm8x4.
            const float mx = max(max(c5.x, c6.x), max(c5.y, c6.y));
            const vec4 ew = exp2((vec4(c5, c6) - mx) * uintBitsToFloat(0x3FB8AA3Bu));
            const float inv_s = 1.0 / ((ew.x + ew.z) + (ew.y + ew.w));
            const vec4 mvf = ew * inv_s;
            const uint mvf_w = w64_unorm8(mvf.x) | (w64_unorm8(mvf.y) << 8u)
                             | (w64_unorm8(mvf.z) << 16u) | (w64_unorm8(mvf.w) << 24u);
            const uint64_t mvf_addr = W64_PRM_U64(W64_P_MVF_ADDR);
            if (mvf_addr != 0ul) W64_TAIL_OUT_U32(mvf_addr + uint64_t(pi4)).v[0] = mvf_w;

            // HiddenHistory (channels 14..17): tanh -> snorm8x4.
            const vec4 hh = w64_ttanh4(vec4(c7, c8));
            if ((pc.stage_flags & W64_FLAG_HIST_RW) != 0u) {
                imageStore(hist_uav[4], p, hh);
            } else {
                const uint64_t hidden_addr = W64_PRM_U64(W64_P_HIDDEN_ADDR);
                if (hidden_addr != 0ul) {
                    const uint hh_w = w64_snorm8_clamped(hh.x) | (w64_snorm8_clamped(hh.y) << 8u)
                                    | (w64_snorm8_clamped(hh.z) << 16u) | (w64_snorm8_clamped(hh.w) << 24u);
                    W64_TAIL_OUT_U32(hidden_addr + uint64_t(pi4)).v[0] = hh_w;
                }
            }

            // Aniso (channels 7..9): (a^2, b^2, a*b*tanh(k_tanh*t), 0).
            const float k_scale = W64_PRM_F(W64_P_K_SCALE);
            const float k_tanh = W64_PRM_F(W64_P_K_TANH);
            const vec2 ab = k_scale * w64_tsig2(clamp(vec2(c3.y, c4.x), vec2(-20.0), vec2(20.0)));
            const float th = w64_ttanh1(c4.y * k_tanh);
            const float aa = ab.x * ab.x;
            const float bb = ab.y * ab.y;
            const float abt = (ab.x * ab.y) * th;
            const uint64_t aniso_addr = W64_PRM_U64(W64_P_ANISO_ADDR);
            if ((pc.stage_flags & W64_FLAG_WRITE_ANISO) != 0u && aniso_addr != 0ul) {
                W64_TAIL_OUT_F16X4(aniso_addr + uint64_t(pi * 8u)).v[0] = f16vec4(float16_t(aa), float16_t(bb),
                                                                                  float16_t(abt), 0.0hf);
            }

            // Compact LT_TILE16 (16 B/px) consumed directly by post_turns / post_f_lt.
            if (write_tile) {
                const vec3 en = w64_post_encode(oc);
                const float t0 = float(float16_t(aa)) * uintBitsToFloat(0xbf38a8c1u);
                const float t1 = float(float16_t(bb)) * uintBitsToFloat(0xbf38a8c1u);
                const float t2 = float(float16_t(abt)) * uintBitsToFloat(0xbfb8a8c1u);
                const uvec4 pk = uvec4(
                    packFloat2x16(f16vec2(float16_t(en.x), float16_t(en.y))),
                    packFloat2x16(f16vec2(float16_t(en.z), float16_t(t0))),
                    packFloat2x16(f16vec2(float16_t(t1), float16_t(t2))),
                    ajw
                );
                W64_TAIL_OUT_U32X4(pc.extra0_addr + uint64_t(pi * 16u)).v[0] = pk;
            }
        }
    }
}

void rr2_tail()
{
    rr2_tail(gl_WorkGroupID.xy);
}

#undef W64_TC
#endif  // ONR_W64_RR2_TAIL64_GLSL
