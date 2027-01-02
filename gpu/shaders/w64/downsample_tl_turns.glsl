// SPDX-License-Identifier: MIT
// Shared body for rr2_downsample_kernel_static_hdr (3:2, static, HDR, transparency layer
// with TLMV=0 and TLO=0) using row-strip turns synchronization and 128-thread (2xWave64)
// vectorized horizontal 4-output chunks.
//
// Included by:
//   - downsample_tl_turns.comp          (sampled layout, 16x16 TL LDS, <=80% scale)
//   - d3d_downsample_tl_turns.comp      (views layout,   16x16 TL LDS, <=80% scale)
//   - downsample_tl_turns_dlaa.comp     (sampled layout, 20x20 TL LDS, >80% / DLAA)
//   - d3d_downsample_tl_turns_dlaa.comp (views layout,   20x20 TL LDS, >80% / DLAA)
//
// LDS budget:
//   LT_DS_TL_TILE == 16: h_rg[448] (1792 B) + h_b[448] (896 B) + tlt[16][16] (2048 B) + tl_wany[4] (16 B) + tl_prev_ep (4 B)
//                      = 4756 B (allocates 5120 B at 512 B RDNA4 granularity; 12 waves/SIMD LDS cap).
//   LT_DS_TL_TILE == 20: h_rg[448] (1792 B) + h_b[448] (896 B) + tlt[20][20] (3200 B) + tl_wany[4] (16 B) + tl_prev_ep (4 B)
//                      = 5908 B (allocates 6144 B at 512 B RDNA4 granularity; 10 waves/SIMD LDS cap).
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 16, local_size_y = 8) in;

#include "onr_common.glsl"
#include "onr_rows64.glsl"

#ifndef LT_DS_TLLDS
#define LT_DS_TLLDS 1
#endif

#ifndef LT_DS_TL_TILE
#define LT_DS_TL_TILE 16
#endif

#ifdef D3D_TEX
layout(set = 0, binding = 0) uniform texture2D tex[16];
layout(set = 0, binding = 2) uniform texture2D hist_tex[6];
#else
layout(set = 0, binding = 0) uniform texture2D hist_tex[8];
layout(set = 0, binding = 1) uniform writeonly image2D hist_uav[8];
#endif
#ifdef D3D_UAV
// d3d_downsample_tl_turns (D3D12 views path): outs[0] is the rgba16f output texture (slot 16 of set 0),
// outs[2] is the OPTIMAL RGBA16F TL history output (slot 18 of set 0), pc.dst encodes origin x | (y << 16).
layout(set = 0, binding = 1) uniform writeonly image2D outs[3];
#endif

// Field offsets match onr::w64::DownsampleTlTurnsPC (scalar layout, 208 B <= 244 B).
layout(push_constant, scalar) uniform P {
    F16Buf rg;            // 0: slice, 2 halves per pixel, row pitch = slice.x
    F16Buf b;             // 8: slice, 1 half per pixel
    F16Buf dst;           // 16: rgba16f, out_size.x per row (or origin x | y << 16 under D3D_UAV)
    F32Buf exposure;      // 24: [0] = exposure, [1] = previous exposure
    ivec2 in_size;        // 32: internal resolution
    ivec2 out_size;       // 40
    ivec2 out_origin;     // 48: first output pixel of this slice
    ivec2 out_end;        // 56: exclusive
    ivec2 slice;          // 64: row pitch, rows
    ivec2 slice_x;        // 72: slice columns [x0, x1) in internal coordinates
    F16x4Buf tl;          // 80: transparency layer, rgba16f, render size
    F16x4Buf pmv;         // 88: PrevMvec2 of this frame, rgba16f, render size (.xy in internal pixels)
    F16x4Buf hist_in;     // 96: the layer's history, rgba16f, output size
    F16x4Buf hist_out;    // 104
    ivec2 lr_size;        // 112: render size
    vec2 scale;           // 120: render / output
    vec2 offset;          // 128: jitter, render pixels
    vec2 offset_out;      // 136: jitter, output pixels
    vec2 mv_scale;        // 144: output / internal
    float weight;         // 152: current-frame weight of the layer's accumulation (0.25)
    uint reset;           // 156: bit 0 = tl_reset, bit 1 = use_hist_rw, bit 2 = cur parity, bit 3 = use_tl_opt
    uint tl_view;         // 160: d3d_downsample_tl_turns tex[tl_view - 1], 0 = from pc.tl
    uint tl_origin;       // 164: subrect origin x | y << 16
    // DownsampleTlTurnsPC turns tail (168..207, total 208 B <= 244 B)
    uint64_t rows_addr;   // 168: BDA of post row counters
    uint row_y0;          // 176: first downsample workgroup row in this band
    uint wait_blocks;     // 180: post workgroups per row (div_up(in_size.x, 16))
    uint post_rows_total; // 184: total post block rows (div_up(in_size.y, 32))
    uint diag_epoch;      // 188: 0 = diag off, non-zero = spin-timeout diag epoch
    U32Buf zero_flags;    // 192: per-physical-buffer known_zero tile epoch BDA (0 = off)
    uint zero_epoch;      // 200: valid known_zero epoch (0 = disabled)
    uint zero_tiles_x;    // 204: tile grid width (div_up(out_size.x, 16))
} pc;

// Coherent BDA views for unbarriered post_turns -> downsample_tl_turns handoff (out_rg / out_b).
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer CohRg10Buf {
    uvec4 w0;
    uvec4 w1;
    uvec2 w2;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer CohB6Buf {
    uvec4 h0;
    uvec2 h1;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer CohU32Buf { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) coherent buffer CohU16Buf { uint16_t v[]; };

#ifdef LT_DS_NOCLAMP
#define DS_CLAMP(val_, lo_, hi_) (val_)
#else
#define DS_CLAMP(val_, lo_, hi_) clamp((val_), (lo_), (hi_))
#endif

// Non-coherent element access for tl / pmv / hist_in / hist_out (behind earlier frame / Dec0_1 barriers).
#ifdef LT_DS_FAST
#define EL(T, b, i, sz) AT32(T, b, i, sz).v[0]
#else
#define EL(T, b, i, sz) b.v[i]
#endif

f16vec3 taps_even(f16vec3 a, f16vec3 b, f16vec3 c, f16vec3 d, f16vec3 e) {
    precise f16vec3 acc = fma(f16vec3(hbits(0xa94bu)), a, f16vec3(0.0hf));
    acc = fma(f16vec3(hbits(0x2d96u)), b, acc);
    acc = fma(f16vec3(hbits(0x38f6u)), c, acc);
    acc = fma(f16vec3(hbits(0x35f4u)), d, acc);
    acc = fma(f16vec3(hbits(0xa8e7u)), e, acc);
    return acc;
}

f16vec3 taps_odd(f16vec3 a, f16vec3 b, f16vec3 c, f16vec3 d, f16vec3 e) {
    precise f16vec3 acc = fma(f16vec3(hbits(0xa8e7u)), a, f16vec3(0.0hf));
    acc = fma(f16vec3(hbits(0x35f4u)), b, acc);
    acc = fma(f16vec3(hbits(0x38f6u)), c, acc);
    acc = fma(f16vec3(hbits(0x2d96u)), d, acc);
    acc = fma(f16vec3(hbits(0xa94bu)), e, acc);
    return acc;
}

// Round half away from zero (matching downsample_tl.comp / reference PTX).
float round_away(float x) { return trunc(x + sign(x) * 0.5); }

vec4 fetch(F16x4Buf t, ivec2 size, ivec2 p) {
    return vec4(EL(F16x4Buf, t, uint(clamp(p.y, 0, size.y - 1) * size.x + clamp(p.x, 0, size.x - 1)), 8u));
}

// Linear filtering at normalized uv, clamp to edge, 8-bit weights (matching downsample_tl.comp).
vec4 bilinear(F16x4Buf t, ivec2 size, vec2 uv) {
    vec2 x = uv * vec2(size) - 0.5;
    vec2 f0 = floor(x);
    vec2 f = round((x - f0) * 256.0) / 256.0;
    ivec2 i = ivec2(f0);
    vec4 a = mix(fetch(t, size, i), fetch(t, size, i + ivec2(1, 0)), f.x);
    vec4 c = mix(fetch(t, size, i + ivec2(0, 1)), fetch(t, size, i + ivec2(1, 1)), f.x);
    return mix(a, c, f.y);
}

// OPTIMAL 2D RGBA16F TL history accessors (bit 3 of pc.reset):
//   views layout:   hist_tex[5] (b2[5], slot 24) SRV, outs[2]     (b1[2], slot 18) UAV
//   sampled layout: hist_tex[7] (b0[7], slot 7)  SRV, hist_uav[7] (b1[7], slot 7)  UAV
vec4 fetch_tl_hist_opt(ivec2 p) {
    ivec2 cp = clamp(p, ivec2(0), pc.out_size - 1);
#ifdef D3D_TEX
    return texelFetch(hist_tex[5], cp, 0);
#else
    return texelFetch(hist_tex[7], cp, 0);
#endif
}

vec4 bilinear_tl_hist_opt(vec2 uv) {
    vec2 x = uv * vec2(pc.out_size) - 0.5;
    vec2 f0 = floor(x);
    vec2 f = round((x - f0) * 256.0) / 256.0;
    ivec2 i = ivec2(f0);
    vec4 a = mix(fetch_tl_hist_opt(i), fetch_tl_hist_opt(i + ivec2(1, 0)), f.x);
    vec4 c = mix(fetch_tl_hist_opt(i + ivec2(0, 1)), fetch_tl_hist_opt(i + ivec2(1, 1)), f.x);
    return mix(a, c, f.y);
}

void store_tl_hist_opt(ivec2 opix, f16vec4 v) {
#ifdef D3D_UAV
    imageStore(outs[2], opix, vec4(v));
#else
    imageStore(hist_uav[7], opix, vec4(v));
#endif
}

// History motion (TLMV=0 path): PrevMvec2 at render texel n (via hist_tex when hist_rw_opt, else BDA pc.pmv).
vec2 hist_mv(ivec2 n) {
    if ((pc.reset & 2u) != 0u) {
        ivec2 p = clamp(n, ivec2(0), pc.lr_size - 1);
#ifdef D3D_TEX
        return texelFetch(hist_tex[4], p, 0).xy * pc.mv_scale;
#else
        return texelFetch(hist_tex[2u + ((pc.reset >> 2u) & 1u)], p, 0).xy * pc.mv_scale;
#endif
    }
    return fetch(pc.pmv, pc.lr_size, n).xy * pc.mv_scale;
}

// Texel p (clamped inside render size) of the transparency layer: NaN -> 0, clamped to fp16 finite range.
f16vec4 tl_load(ivec2 p) {
#ifdef D3D_TEX
    if (pc.tl_view != 0u) {
        vec4 c = texelFetch(tex[pc.tl_view - 1u], p + ivec2(pc.tl_origin & 65535u, pc.tl_origin >> 16), 0);
        return f16vec4(clamp(mix(c, vec4(0.0), isnan(c)), -65504.0, 65504.0));
    }
#endif
    return EL(F16x4Buf, pc.tl, uint(p.y * pc.lr_size.x + p.x), 8u);
}

// 28 source rows x 16 filtered output columns (planar rg + b, 2688 B LDS).
shared uint h_rg[28 * 16];
shared uint16_t h_b[28 * 16];
shared uint tl_prev_ep;

f16vec3 load_hrow(uint idx) {
    return f16vec3(unpackFloat2x16(h_rg[idx]), uint16BitsToFloat16(h_b[idx]));
}

#if LT_DS_TLLDS
// Transparency layer tile shared across the 16x16 output block.
// Sized for up to 4 subgroups (Wave32 safe, Wave64 uses indices 0..1).
#if LT_DS_TL_TILE == 16
shared f16vec4 tlt[16][16];
#elif LT_DS_TL_TILE == 20
shared f16vec4 tlt[20][20];
#else
#error "Unsupported LT_DS_TL_TILE (expected 16 or 20)"
#endif
shared uint tl_wany[4];
ivec2 tl_org;
bool tl_lds;

ivec2 tl_n(ivec2 o) {
    vec2 fo = vec2(o) + 0.5;
    return ivec2(round_away(fo.x * pc.scale.x - 0.5 + pc.offset.x),
                 round_away(fo.y * pc.scale.y - 0.5 + pc.offset.y));
}
ivec2 tl_i(ivec2 o) {
    return ivec2(floor((vec2(o) + 0.5 + pc.offset_out) / vec2(pc.out_size) * vec2(pc.lr_size) - 0.5));
}
#endif

f16vec4 tl_texel(ivec2 p) {
#if LT_DS_TLLDS
    if (tl_lds) return tlt[p.y - tl_org.y][p.x - tl_org.x];
#endif
    return tl_load(clamp(p, ivec2(0), pc.lr_size - 1));
}

vec4 bilinear_tl(vec2 uv) {
    vec2 x = uv * vec2(pc.lr_size) - 0.5;
    vec2 f0 = floor(x);
    vec2 f = round((x - f0) * 256.0) / 256.0;
    ivec2 i = ivec2(f0);
    vec4 a = mix(vec4(tl_texel(i)), vec4(tl_texel(i + ivec2(1, 0))), f.x);
    vec4 c = mix(vec4(tl_texel(i + ivec2(0, 1))), vec4(tl_texel(i + ivec2(1, 1))), f.x);
    return mix(a, c, f.y);
}

void main() {
    uint wg_y = pc.row_y0 + gl_WorkGroupID.y;
    ivec2 dst0 = pc.out_origin;
    ivec2 dst1 = min(pc.out_end, pc.out_size);
    ivec2 block = dst0 + ivec2(int(gl_WorkGroupID.x) * 16, int(wg_y) * 16);
    ivec2 base = (3 * block) / 2 - 2;
    int r0 = clamp(base.y, 0, pc.in_size.y - 1);
    int r1 = clamp(base.y + 27, 0, pc.in_size.y - 1);
    if (pc.rows_addr != 0ul && pc.wait_blocks > 0u && pc.post_rows_total > 0u) {
        int max_post_row = int(pc.post_rows_total) - 1;
        int first_row = clamp(r0 >> 5, 0, max_post_row);
        int last_row = clamp(r1 >> 5, 0, max_post_row);
#if defined(W64_SPIN_DIAG) && W64_SPIN_DIAG
        uint diag_word_off = (pc.diag_epoch != 0u) ? ((pc.post_rows_total + 63u) & ~63u) : 0u;
        row_wait_range_diag(pc.rows_addr, 0u, first_row, last_row, pc.wait_blocks,
                            diag_word_off, 2u, pc.diag_epoch, uvec2(gl_WorkGroupID.x, wg_y));
#else
        row_wait_range(pc.rows_addr, 0u, first_row, last_row, pc.wait_blocks);
#endif
    }

    int lo = pc.slice_x.x;
    int hi = min(min(pc.slice_x.y, lo + pc.slice.x), pc.in_size.x);
    uint item = gl_LocalInvocationIndex;
    [[branch]] if (item < 112u) {
        int x0 = base.x + 6 * int(item & 3u);
        int ry = clamp(base.y + int(item >> 2u), 0, pc.in_size.y - 1);
        int row_off = ry * pc.slice.x - lo;
        f16vec3 t[10];
        // Vectorized interior path: 10 contiguous texels via 3 rg + 2 b coherent vector loads.
        // Guard base.x + 29 < hi so aligned 24 B blue load stays strictly inside [lo, hi) even unpadded.
        [[branch]] if (base.x >= lo && base.x + 29 < hi && (uint(uint64_t(pc.b)) & 2u) == 0u) {
            uint a = uint(row_off + x0);
            CohRg10Buf rgp = AT32(CohRg10Buf, pc.rg, a, 4u);
            uvec4 w0 = rgp.w0;
            uvec4 w1 = rgp.w1;
            uvec2 w2 = rgp.w2;
            uint w[10] = uint[10](w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y);

            CohB6Buf bp = AT32(CohB6Buf, pc.b, a >> 1u, 4u);
            uvec4 h0 = bp.h0;
            uvec2 h1 = bp.h1;
            uint h[6] = uint[6](h0.x, h0.y, h0.z, h0.w, h1.x, h1.y);
            bool b_odd = (a & 1u) != 0u;
            [[unroll]] for (uint k = 0u; k < 10u; ++k) {
                uint b16 = ((k & 1u) == 0u) ? (b_odd ? (h[k >> 1u] >> 16u) : h[k >> 1u])
                                            : (b_odd ? h[(k + 1u) >> 1u] : (h[k >> 1u] >> 16u));
                t[k] = f16vec3(unpackFloat2x16(w[k]), uint16BitsToFloat16(uint16_t(b16 & 0xffffu)));
            }
        } else {
            [[unroll]] for (int k = 0; k < 10; ++k) {
                int cx = clamp(x0 + k, 0, pc.in_size.x - 1);
#ifndef LT_DS_FAST
                if (cx < lo || cx >= hi) {
                    t[k] = f16vec3(0.0hf);
                    continue;
                }
#endif
                uint a = uint(row_off + cx);
                uint rgu = AT32(CohU32Buf, pc.rg, a, 4u).v[0];
                uint16_t bu = AT32(CohU16Buf, pc.b, a, 2u).v[0];
                t[k] = f16vec3(unpackFloat2x16(rgu), uint16BitsToFloat16(bu));
            }
        }

        // Four horizontal outputs per thread sharing min/max clamps across overlapping taps.
        f16vec3 v[4];
        f16vec3 a1 = min(t[5], t[6]), b1 = max(t[5], t[6]);
        [[branch]] if ((block.x & 1) == 0) {
            f16vec3 a0 = min(t[3], t[4]), a2 = min(a0, a1);
            f16vec3 b0 = max(t[3], t[4]), b2 = max(b0, b1);
            v[0] = DS_CLAMP(taps_even(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
            v[1] = DS_CLAMP(taps_odd (t[2], t[3], t[4], t[5], t[6]), min(t[2], a2), max(t[2], b2));
            v[2] = DS_CLAMP(taps_even(t[3], t[4], t[5], t[6], t[7]), min(t[7], a2), max(t[7], b2));
            v[3] = DS_CLAMP(taps_odd (t[5], t[6], t[7], t[8], t[9]), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
        } else {
            f16vec3 a0 = min(min(t[2], t[3]), t[4]), a2 = min(min(t[7], t[8]), a1);
            f16vec3 b0 = max(max(t[2], t[3]), t[4]), b2 = max(max(t[7], t[8]), b1);
            v[0] = DS_CLAMP(taps_odd (t[1], t[2], t[3], t[4], t[5]), min(min(t[1], t[5]), a0), max(max(t[1], t[5]), b0));
            v[1] = DS_CLAMP(taps_even(t[2], t[3], t[4], t[5], t[6]), min(a0, a1), max(b0, b1));
            v[2] = DS_CLAMP(taps_odd (t[4], t[5], t[6], t[7], t[8]), min(t[4], a2), max(t[4], b2));
            v[3] = DS_CLAMP(taps_even(t[5], t[6], t[7], t[8], t[9]), min(t[9], a2), max(t[9], b2));
        }

        uint at = item * 4u;
        h_rg[at + 0u] = packFloat2x16(v[0].xy);
        h_rg[at + 1u] = packFloat2x16(v[1].xy);
        h_rg[at + 2u] = packFloat2x16(v[2].xy);
        h_rg[at + 3u] = packFloat2x16(v[3].xy);
        h_b[at + 0u] = float16BitsToUint16(v[0].z);
        h_b[at + 1u] = float16BitsToUint16(v[1].z);
        h_b[at + 2u] = float16BitsToUint16(v[2].z);
        h_b[at + 3u] = float16BitsToUint16(v[3].z);
    }

#if LT_DS_TLLDS
    {
        ivec2 g0 = block, g1 = g0 + 15;
        ivec2 tl_lo = min(tl_n(g0) - 1, tl_i(g0));
        ivec2 tl_hi = max(tl_n(g1) + 1, tl_i(g1) + 1);
        ivec2 ext = tl_hi - tl_lo + 1;
        tl_org = tl_lo;
        tl_lds = ext.x <= LT_DS_TL_TILE && ext.y <= LT_DS_TL_TILE;
        uint bits = 0u;
        if (tl_lds) {
#if LT_DS_TL_TILE == 16
            uint tx = item & 15u;
            uint ty0 = item >> 4u;
            if (tx < uint(ext.x)) {
                [[unroll]] for (uint k = 0u; k < 2u; ++k) {
                    uint ty = ty0 + 8u * k;
                    if (ty < uint(ext.y)) {
                        ivec2 q = clamp(tl_org + ivec2(int(tx), int(ty)), ivec2(0), pc.lr_size - 1);
                        f16vec4 tv = tl_load(q);
                        tlt[ty][tx] = tv;
                        u16vec4 tb = float16BitsToUint16(tv);
                        bits |= uint(tb.x | tb.y | tb.z | tb.w);
                    }
                }
            }
#elif LT_DS_TL_TILE == 20
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                uint t = item + 128u * k;
                uint ty = t / 20u;
                uint tx = t - ty * 20u;
                if (tx < uint(ext.x) && ty < uint(ext.y)) {
                    ivec2 q = clamp(tl_org + ivec2(int(tx), int(ty)), ivec2(0), pc.lr_size - 1);
                    f16vec4 tv = tl_load(q);
                    tlt[ty][tx] = tv;
                    u16vec4 tb = float16BitsToUint16(tv);
                    bits |= uint(tb.x | tb.y | tb.z | tb.w);
                }
            }
#else
#error "Unsupported LT_DS_TL_TILE (expected 16 or 20)"
#endif
        }
        bits = subgroupOr(bits);
        if (subgroupElect()) tl_wany[gl_SubgroupID] = bits;
    }
#endif
    // Load previous known_zero epoch once in lane 0 BEFORE barrier() so both waves read a
    // consistent snapshot and lane 0's post-barrier update cannot race with Wave 1.
    if (item == 0u) {
        if (pc.zero_epoch != 0u) {
            uint z_tid = wg_y * pc.zero_tiles_x + gl_WorkGroupID.x;
            tl_prev_ep = EL(U32Buf, pc.zero_flags, z_tid, 4u);
        } else {
            tl_prev_ep = 0u;
        }
    }
    barrier();

    ivec2 lid = ivec2(gl_LocalInvocationID.xy);
    ivec2 pix = block + ivec2(lid.x, 2 * lid.y);
    if (pix.x >= dst1.x || pix.y >= dst1.y) return;

    f16vec3 t[7];
    uint o = uint(3 * lid.y * 16 + lid.x);
    [[unroll]] for (uint k = 0u; k < 7u; ++k) t[k] = load_hrow(o + k * 16u);

    f16vec3 v[2];
    [[branch]] if ((block.y & 1) == 0) {
        f16vec3 lo_m = min(min(t[2], t[3]), t[4]), hi_m = max(max(t[2], t[3]), t[4]);
        v[0] = DS_CLAMP(taps_even(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), lo_m), max(max(t[0], t[1]), hi_m));
        v[1] = DS_CLAMP(taps_odd (t[2], t[3], t[4], t[5], t[6]), min(min(t[5], t[6]), lo_m), max(max(t[5], t[6]), hi_m));
    } else {
        f16vec3 lo_m = min(min(t[2], t[3]), min(t[4], t[5])), hi_m = max(max(t[2], t[3]), max(t[4], t[5]));
        v[0] = DS_CLAMP(taps_odd (t[1], t[2], t[3], t[4], t[5]), min(t[1], lo_m), max(t[1], hi_m));
        v[1] = DS_CLAMP(taps_even(t[2], t[3], t[4], t[5], t[6]), min(t[6], lo_m), max(t[6], hi_m));
    }

    float E = pc.exposure.v[0];
    float inv_e = rcp_rn(E);
#ifdef D3D_UAV
    uint org = uint(uint64_t(pc.dst));
    ivec2 dst_off = ivec2(org & 65535u, org >> 16);
#endif

#if LT_DS_TLLDS
    uint tl_any = 0u;
    for (uint i = 0u; i < gl_NumSubgroups; ++i) tl_any |= tl_wany[i];
    bool tl_zero = tl_lds && (tl_any == 0u) && ((pc.reset & 1u) == 0u);
#else
    bool tl_zero = false;
#endif

    // Workgroup-uniform fast path when every texel in the TL tile is +0.0hf and not resetting:
    // skips 3x3 TL neighborhood, bilinear_tl, hist_mv, and hist_in reads while matching 0-ULP.
    // When this physical hist_out buffer already holds +0.0hf for this tile (tl_prev_ep == zero_epoch),
    // also skips the 8 B/px hist_out zero-fill writes.
    [[branch]] if (tl_zero) {
        bool skip_hist = (pc.zero_epoch != 0u) && (tl_prev_ep == pc.zero_epoch);
        if (pc.zero_epoch != 0u && !skip_hist && item == 0u) {
            uint z_tid = wg_y * pc.zero_tiles_x + gl_WorkGroupID.x;
            EL(U32Buf, pc.zero_flags, z_tid, 4u) = pc.zero_epoch;
        }
        [[unroll]] for (int r = 0; r < 2; ++r) {
            ivec2 opix = pix + ivec2(0, r);
            if (opix.y >= dst1.y) continue;
            if (!skip_hist) {
                if ((pc.reset & 8u) != 0u) {
                    store_tl_hist_opt(opix, f16vec4(0.0hf));
                } else {
                    uint hist_i = uint(opix.y * pc.out_size.x + opix.x);
                    EL(F16x4Buf, pc.hist_out, hist_i, 8u) = f16vec4(0.0hf);
                }
            }
            vec3 vf = vec3(v[r]);
            f16vec4 q = f16vec4(1.0hf);
            [[unroll]] for (int c = 0; c < 3; ++c) {
                float x = vf[c] > fbits(0x38d1b717u) ? min(vf[c], 3.0) : fbits(0x38d1b717u);
                precise float tt = (x * fbits(0x4031c71cu)) * fbits(0x40549a78u);
                precise float ee = exp2(tt);
                precise float yc = (ee - 1.0) * fbits(0x3c23d70au);
                precise float rv = fma(yc, 1.0, 0.0) * inv_e;
                q[c] = half_rz(rv);
            }
#ifdef D3D_UAV
            imageStore(outs[0], opix + dst_off, vec4(q));
#else
            uint dst_i = uint(opix.y * pc.out_size.x + opix.x);
            AT32(F16x4Buf, pc.dst, dst_i, 8u).v[0] = q;
#endif
        }
    } else {
        if (pc.zero_epoch != 0u && item == 0u && tl_prev_ep != 0u) {
            uint z_tid = wg_y * pc.zero_tiles_x + gl_WorkGroupID.x;
            EL(U32Buf, pc.zero_flags, z_tid, 4u) = 0u;
        }
        float exp_ratio = ((pc.reset & 1u) == 0u) ? (E / max(pc.exposure.v[1], fbits(0x3ba3d70au))) : 1.0;
        [[dont_unroll]] for (int r = 0; r < 2; ++r) {
            ivec2 opix = pix + ivec2(0, r);
            if (opix.y >= dst1.y) continue;
            vec3 vf = vec3(v[r]);
            vec3 y;
            [[unroll]] for (int c = 0; c < 3; ++c) {
                float x = vf[c] > fbits(0x38d1b717u) ? min(vf[c], 3.0) : fbits(0x38d1b717u);
                precise float tt = (x * fbits(0x4031c71cu)) * fbits(0x40549a78u);
                precise float ee = exp2(tt);
                y[c] = (ee - 1.0) * fbits(0x3c23d70au);
            }

            vec2 fo = vec2(opix) + 0.5;
            ivec2 n = ivec2(round_away(fo.x * pc.scale.x - 0.5 + pc.offset.x),
                            round_away(fo.y * pc.scale.y - 0.5 + pc.offset.y));
            vec2 al = pc.offset_out + vec2(opix);
            bool aligned = abs(round_away(al.x) - al.x) < 0.5 && abs(round_away(al.y) - al.y) < 0.5;
            float w = aligned ? pc.weight : pc.weight * pc.weight;
            vec4 lo4 = vec4(fbits(0x7f7fffffu)), hi4 = vec4(fbits(0x00800000u));
            uint nz = 1u;
            if ((pc.reset & 1u) == 0u) {
                nz = 0u;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        ivec2 p = n + ivec2(dx, dy);
                        f16vec4 s16 = tl_texel(p);
                        u16vec4 sb = float16BitsToUint16(s16);
                        nz |= uint(sb.x | sb.y | sb.z | sb.w);
                        vec4 s = vec4(s16);
                        s.rgb *= E;
                        lo4 = min(lo4, s);
                        hi4 = max(hi4, s);
                    }
                }
            }
            precise vec4 res = vec4(0.0);
            if (nz != 0u) {
                // A 3x3 of +0 holds the bilinear's 2x2 too: cur = +0, history clamps to [+0, FLT_MIN],
                // and (1 - w) * h is denormal so hist_out is +0 and output is y either way.
                vec4 cur = bilinear_tl((fo + pc.offset_out) / vec2(pc.out_size));
                cur.rgb *= E;
                vec4 h = cur;
                if ((pc.reset & 1u) == 0u) {
                    vec2 mv = hist_mv(n);
                    if ((pc.reset & 8u) != 0u) {
                        h = bilinear_tl_hist_opt((vec2(opix) + mv + 0.5) / vec2(pc.out_size));
                    } else {
                        h = bilinear(pc.hist_in, pc.out_size, (vec2(opix) + mv + 0.5) / vec2(pc.out_size));
                    }
                    h.rgb *= exp_ratio;
                    [[unroll]] for (int c = 0; c < 4; ++c) {
                        h[c] = h[c] <= lo4[c] ? lo4[c] : (h[c] >= hi4[c] ? hi4[c] : h[c]);
                    }
                }
                res = fma(vec4(w), cur, (1.0 - w) * h);
            }
            f16vec4 h_out = f16vec4(clamp(res, -65504.0, 65504.0));
            if ((pc.reset & 8u) != 0u) {
                store_tl_hist_opt(opix, h_out);
            } else {
                uint hist_i = uint(opix.y * pc.out_size.x + opix.x);
                EL(F16x4Buf, pc.hist_out, hist_i, 8u) = h_out;
            }

            f16vec4 q = f16vec4(1.0hf);
            [[unroll]] for (int c = 0; c < 3; ++c) {
                precise float rv = fma(y[c], 1.0 - res.a, res[c]) * inv_e;
                q[c] = half_rz(rv);
            }
#ifdef D3D_UAV
            imageStore(outs[0], opix + dst_off, vec4(q));
#else
            uint dst_i = uint(opix.y * pc.out_size.x + opix.x);
            AT32(F16x4Buf, pc.dst, dst_i, 8u).v[0] = q;
#endif
        }
    }
}
