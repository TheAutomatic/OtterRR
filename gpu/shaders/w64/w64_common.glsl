// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Shared BDA types, push-constant layout, and parameter macros
// for OtterRR RDNA 4 Wave64 kernels (gpu/shaders/w64/*.comp).
// Must match gpu/src/w64_abi.hpp byte-for-byte (scalar layout).
// Arena / Flow conventions follow d4r (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
#ifndef ONR_W64_COMMON_GLSL
#define ONR_W64_COMMON_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#if !defined(W64_NO_FP8)
#extension GL_EXT_float_e4m3 : require
#endif

// --- Readonly parameter buffers (SMEM / s_load eligible) ---
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer W64ParamU32   { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer W64ParamF32   { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer W64ParamU64   { uint64_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer W64ParamU32x4 { uvec4 v[]; };

// --- Readonly packed weight buffers ---
#if !defined(W64_NO_FP8)
layout(buffer_reference, scalar, buffer_reference_align = 1)  readonly buffer W64W8   { floate4m3_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer W64W8V  { fe4m3vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer W64W8V2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer W64W8V4 { uvec4 v[]; };
#endif
layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer W64W16  { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer W64W16U { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer W64W32F { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer W64W32V { vec4 v[]; };

// --- Arena buffers: coherent ONLY under W64_FLOW (Mesa ACO does not invalidate L0/L1 on barrier();
//     non-flow dispatches have a full D3D12 UAV barrier between every stage) ---
#if defined(W64_FLOW) && W64_FLOW
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer W64ArenaU32   { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) coherent buffer W64ArenaU32x2 { uvec2 v[]; };
#if !defined(W64_NO_FP8)
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer W64ArenaE4V4  { fe4m3vec4 v[]; };
#endif
#else
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer W64ArenaU32   { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer W64ArenaU32x2 { uvec2 v[]; };
#if !defined(W64_NO_FP8)
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer W64ArenaE4V4  { fe4m3vec4 v[]; };
#endif
#endif

// --- Non-coherent Arena views (strictly for cross-epoch Ep0 -> Ep1 reads behind pre-dec2_1 barrier) ---
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer W64ArenaU32NC   { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer W64ArenaU32x2NC { uvec2 v[]; };
#if !defined(W64_NO_FP8)
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer W64ArenaE4V4NC  { fe4m3vec4 v[]; };
#endif

#if !defined(W64_NO_FP8)
// Hardware-saturating paired fp32 -> OCP E4M3FN converter (matches onr_block_fast.glsl qe4_pair32).
// Must spell Inf->NaN as equal(abs(x), +Inf) so Mesa 26.3 nir_opt_algebraic folds to f2e4m3fn_satfn
// and ACO emits a single v_cvt_pk_fp8_f32 under sticky MODE.FP16_OVFL=1 (zero software clamps).
fe4m3vec2 w64_qe4_pair32(vec2 x) {
    fe4m3vec2 r;
    saturatedConvertEXT(r, mix(x, vec2(uintBitsToFloat(0x7FC00000u)),
                               equal(abs(x), vec2(uintBitsToFloat(0x7F800000u)))));
    return r;
}
#endif

// --- Coherent Flow flags / rows64 counter buffer (NEVER readonly) ---
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer W64FlowBuf { uint v[]; };

// --- General BDA views for tile_, dfn_out, pmv, lut, mvf, hidden, aniso, ajab, guides ---
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer W64U32Buf   { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer W64U32x4Buf { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer W64F32Buf   { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer W64F32x4Buf { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  buffer W64F16Buf   { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer W64F16x2Buf { f16vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  buffer W64F16x4Buf { f16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  buffer W64U16Buf   { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1)  buffer W64U8Buf    { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer W64U8x4Buf  { u8vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  buffer W64U64Buf   { uint64_t v[]; };

// --- Coherent non-readonly BDA views for unbarriered cross-dispatch handoffs ---
// (dec1_1/enc0 -> dec0_1 below/skip under FLOW=1)
layout(buffer_reference, scalar, buffer_reference_align = 4)  coherent buffer W64CoherentU32Buf   { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) coherent buffer W64CoherentU32x4Buf { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8)  coherent buffer W64CoherentF16x4Buf { f16vec4 v[]; };

// --- Stage flags matching onr::w64::W64StageFlags ---
#define W64_FLAG_FAR          (1u << 1)
#define W64_FLAG_ENC0_MERGE   (1u << 2)
#define W64_FLAG_WIDE_GUIDES  (1u << 4)
#define W64_FLAG_D3D_GUIDES   (1u << 5)
#define W64_FLAG_FOLD         (1u << 6)
#define W64_FLAG_FLOW         (1u << 7)
#define W64_FLAG_2WIN         (1u << 9)
#define W64_FLAG_HIST_RESET   (1u << 10)
#define W64_FLAG_EXPORT_DFN   (1u << 11)
#define W64_FLAG_WRITE_TILE16 (1u << 12)
#define W64_FLAG_WRITE_ANISO  (1u << 13)
#define W64_FLAG_WRITE_AJAB   (1u << 14)
#define W64_FLAG_SKIP_PAD     (1u << 15)
#define W64_FLAG_HIST_RW      (1u << 16)
#define W64_FLAG_QK16         (1u << 17)
#define W64_FLAG_VO           (1u << 18)

// --- W64StageParam dword indices matching onr::w64::W64StageParam ---
#define W64_FLOW_ARG          26u
#define W64_P_EX              0u
#define W64_P_EY              1u
#define W64_P_IN_OFF          2u
#define W64_P_SKIP_OFF        4u
#define W64_P_OUT_OFF         8u
#define W64_P_MRG_OFF         10u
#define W64_P_GUIDE_IN_OFF    12u
#define W64_P_GUIDE_ENC_OFF   14u
#define W64_P_GUIDE_OUT_OFF   16u
#define W64_P_GUIDE_HALF_OFF  18u
#define W64_P_SHIFT           20u
#define W64_P_S0_S1           23u
#define W64_P_S2_S3           24u
#define W64_P_OUT_W           34u
#define W64_P_OUT_H           35u
#define W64_P_K_SCALE         36u
#define W64_P_K_TANH          37u
#define W64_P_S_DFN           38u
#define W64_P_DFN_STRIDE      39u
#define W64_P_GRID_X          40u
#define W64_P_GRID_Y          41u
#define W64_P_ROW_BASE        42u
#define W64_P_ROW_COUNT       43u
#define W64_P_LIVE_W          44u
#define W64_P_LIVE_H          45u
#define W64_P_WY_OFF          46u
#define W64_P_PROD_WY         47u
#define W64_P_MVF_ADDR        48u
#define W64_P_HIDDEN_ADDR     50u
#define W64_P_ANISO_ADDR      52u
#define W64_P_AJAB_ADDR       54u
#define W64_P_DFN_BELOW_ADDR  56u
#define W64_P_DFN_SKIP_ADDR   58u
#define W64_P_DEC0_ROWS_ADDR  60u
#define W64_P_EXT_PARAM_ADDR  62u

// --- Standard push constant block matching onr::w64::W64DispatchPC (72 B, scalar layout) ---
#define W64_PUSH_CONSTANTS                                       \
    layout(push_constant, scalar) uniform W64PushConstants {     \
        uint pd0, pd1, pd2, pd3;                                 \
        uint64_t param_addr;                                     \
        uint64_t weight_addr;                                    \
        uint64_t arena_addr;                                     \
        uint64_t flow_addr;                                      \
        uint64_t extra0_addr;                                    \
        uint64_t extra1_addr;                                    \
        uint stage_flags;                                        \
        uint epoch;                                              \
    } pc

// --- Parameter and Flow access macros (dword index `i`) ---
#define W64_PRM(i)       (W64ParamU32(pc.param_addr).v[uint(i)])
#define W64_PRM_F(i)     (W64ParamF32(pc.param_addr).v[uint(i)])
#define W64_PRM_U64(i)   (W64ParamU64(pc.param_addr).v[uint(i) >> 1u])
#define W64_FLOW_WORD(i) W64_PRM(W64_FLOW_ARG + uint(i))

// --- Channel permutation helpers matching onr::w64::inter_slot_to_natural / natural_to_inter_slot ---
uint w64_inter(uint j) {
    return (j & ~31u) | (((j >> 2u) & 7u) << 1u) | (((j >> 1u) & 1u) << 4u) | (j & 1u);
}

uint w64_uninter(uint c) {
    return (c & ~31u) | (((c >> 1u) & 7u) << 2u) | (((c >> 4u) & 1u) << 1u) | (c & 1u);
}

#endif  // ONR_W64_COMMON_GLSL
