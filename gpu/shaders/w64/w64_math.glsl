// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/w64_math.glsl (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Wave64 FP32 dual-issue VALU activation and softmax numerator for OtterRR RDNA 4 Wave64 kernels.
// Uses only operations that issue at dual rate on RDNA 4 Wave64 vector units.
#ifndef ONR_W64_MATH_GLSL
#define ONR_W64_MATH_GLSL

// Doubled activation: x + |x| * h(|x|), with h rising from 0 to 1.
// ACT_OPS == 4: original quartic polynomial (0.5 + y * (0.412109375 - 0.0810546875 * |y|)) * 2.
// ACT_OPS == 3: one fewer VALU op: h = 1 - clamp(1 - |x| / 2.35, 0, 1)^2.
// Callers remove ACT_SCALE (2.0) after the MLP's second linear projection.
#ifndef ACT_OPS
#define ACT_OPS 3
#endif
#ifndef ACT_SCALE
#define ACT_SCALE 2.0
#endif

vec2 act2(vec2 x)
{
#if ACT_OPS == 4
    const vec2 m = min(abs(x), vec2(2.0));
    return fma(abs(x), m * fma(-m, vec2(0.162109375), vec2(0.82421875)), x);
#else
    const vec2 t = clamp(fma(-abs(x), vec2(1.0 / 2.35), vec2(1.0)), vec2(0.0), vec2(1.0));
    return fma(abs(x), fma(-t, t, vec2(1.0)), x);
#endif
}

// Cubic softmax numerator matching binary16 bit-shifted exponent approximation in FP32.
float softmaxE(float s)
{
    const float L = 0.55615234375, K = 0.92730712890625;
    const float u = clamp(fma(s, 0.0972222164273262 / 5.656854152679443 / (2.0 * L), 0.5), 0.0, 1.0);
    const float v = fma(fma(fma(u, -8.0 * L * L * L, 12.0 * L * L * L), u, 2.0 * L * K - 6.0 * L * L * L), u, 1.375 - K * L + L * L * L);
    return uintBitsToFloat((floatBitsToUint(v) << 5) + 0x48000000u);
}

#endif  // ONR_W64_MATH_GLSL
