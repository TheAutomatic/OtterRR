// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Standalone unit test and cross-verification harness for gpu/src/w64_weights.cpp.

#include "w64_weights.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace onr::w64;

namespace {

void write_bytes(const fs::path& p, const void* data, size_t n) {
    std::ofstream f(p, std::ios::binary);
    assert(f && "failed to open output file");
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    assert(f && "failed to write output file");
}

std::vector<uint8_t> read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    assert(f && "failed to open input file");
    f.seekg(0, std::ios::end);
    const auto sz = f.tellg();
    assert(sz >= 0);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> v(static_cast<size_t>(sz));
    if (sz > 0) f.read(reinterpret_cast<char*>(v.data()), sz);
    assert(f);
    return v;
}

uint32_t read_u32(const uint8_t*& p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    p += 4;
    return v;
}

void read_h16_vec(const uint8_t*& p, onr::H16& dst) {
    const uint32_t n = read_u32(p);
    dst.resize(n);
    if (n > 0) std::memcpy(dst.data(), p, static_cast<size_t>(n) * 2u);
    p += static_cast<size_t>(n) * 2u;
}

void read_stage(const uint8_t*& p, onr::StageWeights& st) {
    st.b.C = static_cast<int>(read_u32(p));
    st.b.X = static_cast<int>(read_u32(p));
    st.Co = static_cast<int>(read_u32(p));
    st.Cp = static_cast<int>(read_u32(p));
    st.b.ls = read_u32(p);
    st.s_dfn = static_cast<uint16_t>(read_u32(p));
    st.s98 = static_cast<uint16_t>(read_u32(p));
    read_h16_vec(p, st.b.in_a);
    read_h16_vec(p, st.b.in_b);
    read_h16_vec(p, st.b.out);
    read_h16_vec(p, st.b.out_b);
    read_h16_vec(p, st.b.fc1);
    read_h16_vec(p, st.b.fc1_b);
    read_h16_vec(p, st.b.fc2);
    read_h16_vec(p, st.b.fc2_b);
    read_h16_vec(p, st.b.bias);
    read_h16_vec(p, st.dfn_w);
    read_h16_vec(p, st.dfn_b);
    read_h16_vec(p, st.mrg_w);
    read_h16_vec(p, st.mrg_b);
    read_h16_vec(p, st.up_w);
    read_h16_vec(p, st.up_b);
}

onr::Weights load_synthetic_weights(const fs::path& p) {
    const auto buf = read_bytes(p);
    const uint8_t* ptr = buf.data();
    const uint8_t* end = ptr + buf.size();
    assert(buf.size() >= 8 && std::memcmp(ptr, "ONRWTS1\0", 8) == 0);
    ptr += 8;

    onr::Weights w{};
    for (int i = 0; i < 6; ++i) read_stage(ptr, w.enc[i]);
    for (int i = 0; i < 5; ++i) read_stage(ptr, w.dec0[i]);
    for (int i = 0; i < 5; ++i) read_stage(ptr, w.dec1[i]);
    read_h16_vec(ptr, w.embed_w);
    read_h16_vec(ptr, w.embed_b);
    read_h16_vec(ptr, w.lut);
    std::memcpy(&w.head_k_scale, ptr, 4); ptr += 4;
    std::memcpy(&w.head_k_tanh, ptr, 4); ptr += 4;
    assert(ptr == end && "unexpected trailing bytes in weights_in.bin");
    return w;
}

uint16_t det_fp8_as_fp16(uint32_t seed) {
    uint32_t x = seed * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    uint8_t c = static_cast<uint8_t>(x & 0xffu);
    if ((c & 0x7fu) == 0x7fu) c = 0x7eu;
    // Keep magnitudes modest so sums stay finite and well-conditioned.
    const uint8_t exp = static_cast<uint8_t>((c >> 3u) & 0x0fu);
    if (exp > 10u) c = static_cast<uint8_t>((c & 0x87u) | (10u << 3u));
    return f64_to_fp16(e4m3_to_f64(c));
}

onr::Weights make_builtin_weights() {
    onr::Weights w{};
    uint32_t seed = 1u;
    auto fill_e4 = [&](onr::H16& v, size_t n) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = det_fp8_as_fp16(seed++);
    };
    auto fill_f16 = [&](onr::H16& v, size_t n) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const double val = (static_cast<int32_t>(seed >> 16) - 32768) / 16384.0;
            v[i] = f64_to_fp16(val);
        }
    };
    auto fill_stage = [&](onr::StageWeights& st, const W64StageSpec& sp) {
        const size_t C = sp.C, CL = sp.CL, CM = sp.CM, NH = sp.NH, NB = sp.NB, X = NH * 32u;
        st.b.C = static_cast<int>(C);
        st.b.X = static_cast<int>(X);
        st.Co = static_cast<int>(CM);
        st.Cp = static_cast<int>(CL);
        st.b.ls = static_cast<uint32_t>(f32_to_fp16(0.5f)) |
                  (static_cast<uint32_t>(f32_to_fp16(0.25f)) << 16u);
        st.s_dfn = f32_to_fp16(1.0f);
        st.s98 = f32_to_fp16(0.75f);
        fill_e4(st.b.in_a, X * C);
        fill_e4(st.b.in_b, X * C);
        fill_e4(st.b.out, C * X);
        fill_f16(st.b.out_b, C);
        fill_e4(st.b.fc1, NB * 32u * C);
        fill_f16(st.b.fc1_b, NB * 32u);
        fill_e4(st.b.fc2, C * NB * 32u);
        fill_f16(st.b.fc2_b, C);
        fill_f16(st.b.bias, NH * 4096u);
        if (sp.KIND == 1u) {
            fill_e4(st.mrg_w, CM * 4u * C + 64u * 128u);
            fill_f16(st.mrg_b, CM + 64u);
        } else if (CM > 0u) {
            fill_e4(st.mrg_w, CM * 4u * C);
            fill_f16(st.mrg_b, CM);
        }
        if (sp.KIND == 2u) {
            fill_e4(st.up_w, 4u * C * CL);
            fill_f16(st.up_b, 4u * C);
        }
        if (sp.KIND != 2u && sp.KIND != 5u) {
            fill_e4(st.dfn_w, 16u * C);
            fill_f16(st.dfn_b, 16u);
        }
    };
    for (uint32_t i = 0; i < 6u; ++i) fill_stage(w.enc[i], kStageSpecs[i]);
    for (uint32_t i = 6u; i < 16u; ++i) {
        const auto& sp = kStageSpecs[i];
        if (sp.KIND == 2u) fill_stage(w.dec0[sp.LEVEL], sp);
        else fill_stage(w.dec1[sp.LEVEL], sp);
    }
    w.embed_w.assign(64u * 64u + 32u * 64u, 0u);
    for (size_t r = 0; r < 64u; ++r) {
        for (size_t k = 0; k < 43u; ++k) w.embed_w[r * 64u + k] = det_fp8_as_fp16(seed++);
    }
    for (size_t i = 0; i < 32u * 64u; ++i) w.embed_w[4096u + i] = det_fp8_as_fp16(seed++);
    fill_f16(w.embed_b, 64u + 32u);
    fill_f16(w.lut, 2048u);
    w.head_k_scale = 8.0f;
    w.head_k_tanh = 2.0f;
    return w;
}

void write_foldfit_bin(const fs::path& p, uint32_t nh, const std::vector<float>& qk,
                       const std::vector<float>& bias, const std::vector<float>& bo) {
    std::vector<uint8_t> buf;
    buf.reserve(24u + (qk.size() + bias.size() + bo.size()) * 4u);
    auto push_bytes = [&](const void* d, size_t n) {
        const auto* b = static_cast<const uint8_t*>(d);
        buf.insert(buf.end(), b, b + n);
    };
    const uint32_t hdr[4] = {1u, nh, 32u, 16u};
    push_bytes("ONRFF01\0", 8u);
    push_bytes(hdr, sizeof(hdr));
    push_bytes(qk.data(), qk.size() * 4u);
    push_bytes(bias.data(), bias.size() * 4u);
    push_bytes(bo.data(), bo.size() * 4u);
    write_bytes(p, buf.data(), buf.size());
}

void write_npy_f32(const fs::path& p, const std::vector<uint32_t>& shape,
                   const std::vector<float>& data) {
    std::string shape_str = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (shape.size() == 1u || i + 1u < shape.size()) shape_str += ", ";
    }
    shape_str += ")";
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': " + shape_str + ", }";
    while ((10u + dict.size() + 1u) % 64u != 0u) dict.push_back(' ');
    dict.push_back('\n');
    std::vector<uint8_t> buf;
    const uint8_t magic[8] = {0x93u, 'N', 'U', 'M', 'P', 'Y', 1u, 0u};
    buf.insert(buf.end(), magic, magic + 8u);
    const uint16_t hlen = static_cast<uint16_t>(dict.size());
    buf.push_back(static_cast<uint8_t>(hlen & 0xffu));
    buf.push_back(static_cast<uint8_t>((hlen >> 8u) & 0xffu));
    buf.insert(buf.end(), dict.begin(), dict.end());
    const auto* raw = reinterpret_cast<const uint8_t*>(data.data());
    buf.insert(buf.end(), raw, raw + data.size() * 4u);
    write_bytes(p, buf.data(), buf.size());
}

void test_numeric_conversions() {
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t u = static_cast<uint16_t>(h);
        const double d = fp16_to_f64(u);
        const uint32_t mag = u & 0x7fffu;
        if (mag <= 0x7c00u) {
            const uint16_t rt = f64_to_fp16(d);
            assert(rt == u && "FP16 round-trip failed");
        } else {
            assert(std::isnan(d));
            assert((f64_to_fp16(d) & 0x7fffu) > 0x7c00u);
        }
        const uint8_t e = f16_to_e4m3_satfinite(u);
        assert(e != 0x7fu && e != 0xffu && "satfinite emitted E4M3 NaN");
        if (u == 0x7c00u) assert(e == 0x7eu);
        if (u == 0xfc00u) assert(e == 0xfeu);
    }
    assert(f16_to_e4m3_satfinite(0x5f00u) == 0x7eu);  // +448
    assert(f16_to_e4m3_satfinite(0xdf00u) == 0xfeu);  // -448
    assert(f16_to_e4m3_satfinite(0x0000u) == 0x00u);  // +0
    assert(f16_to_e4m3_satfinite(0x8000u) == 0x80u);  // -0
    assert(f16_to_e4m3_satfinite(0x7e00u) == 0x00u);  // NaN -> 0
    assert(f16_to_e4m3_satfinite(0xfe00u) == 0x00u);  // -NaN -> 0
    std::cout << "[PASS] numeric conversions (65536 FP16 round-trip + satfinite E4M3)\n";
}

// --- Spec 2B lane-by-lane de-interleave bijection helpers ---

struct StageOffsets {
    uint32_t w_w1 = 0, w_ewd0 = 0, w_ewd1 = 0, w_ewu0 = 0, w_ewu1 = 0;
    uint32_t w_we = 0, w_wqk0 = 0, w_wqk1 = 0, w_wo0 = 0, w_wd0 = 0, w_wd1 = 0;
    uint32_t w_wu0 = 0, w_wm = 0, w_wh = 0, w_wvt0 = 0, w_wvt1 = 0;
    uint32_t w_bo_f = 0;
    uint32_t w_enc1_wm = 0, w_enc1_bm_f = 0, w_b1_f = 0;
};

StageOffsets get_stage_offsets(W64Stage s) {
    StageOffsets o{};
    switch (s) {
#define LOAD_COMMON(O) \
    (O).w_wqk0 = W_WQK0; (O).w_wqk1 = W_WQK1; (O).w_wo0 = W_WO0; \
    (O).w_wd0 = W_WD0; (O).w_wd1 = W_WD1; (O).w_wu0 = W_WU0; \
    (O).w_wvt0 = W_WVT0; (O).w_wvt1 = W_WVT1; (O).w_bo_f = W_BO_F
        case W64Stage::Enc0: {
#include "../gpu/shaders/w64/stages/rr2_stage_enc0.h"
            LOAD_COMMON(o);
            o.w_ewd0 = W_EWD0; o.w_ewd1 = W_EWD1; o.w_ewu0 = W_EWU0; o.w_ewu1 = W_EWU1;
            o.w_wh = W_WH; o.w_enc1_wm = W_ENC1_WM; o.w_enc1_bm_f = W_ENC1_BM_F;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Enc1: {
#include "../gpu/shaders/w64/stages/rr2_stage_enc1.h"
            LOAD_COMMON(o);
            o.w_w1 = W_W1; o.w_b1_f = W_B1_F; o.w_wm = W_WM; o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Enc2: {
#include "../gpu/shaders/w64/stages/rr2_stage_enc2.h"
            LOAD_COMMON(o); o.w_wm = W_WM; o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Enc3: {
#include "../gpu/shaders/w64/stages/rr2_stage_enc3.h"
            LOAD_COMMON(o); o.w_wm = W_WM; o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Enc4: {
#include "../gpu/shaders/w64/stages/rr2_stage_enc4.h"
            LOAD_COMMON(o); o.w_wm = W_WM; o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Enc5: {
#include "../gpu/shaders/w64/stages/rr2_stage_enc5.h"
            LOAD_COMMON(o); o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec4_0: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec4_0.h"
            LOAD_COMMON(o); o.w_we = W_WE;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec4_1: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec4_1.h"
            LOAD_COMMON(o); o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec3_0: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec3_0.h"
            LOAD_COMMON(o); o.w_we = W_WE;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec3_1: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec3_1.h"
            LOAD_COMMON(o); o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec2_0: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec2_0.h"
            LOAD_COMMON(o); o.w_we = W_WE;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec2_1: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec2_1.h"
            LOAD_COMMON(o); o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec1_0: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec1_0.h"
            LOAD_COMMON(o); o.w_we = W_WE;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec1_1: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec1_1.h"
            LOAD_COMMON(o); o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec0_0: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec0_0.h"
            LOAD_COMMON(o); o.w_we = W_WE;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        case W64Stage::Dec0_1: {
#include "../gpu/shaders/w64/stages/rr2_stage_dec0_1.h"
            LOAD_COMMON(o); o.w_wh = W_WH;
#include "../gpu/shaders/w64/stages/rr2_stage_undef.h"
            break;
        }
        default:
            assert(false && "invalid W64Stage");
            break;
#undef LOAD_COMMON
    }
    return o;
}

void assert_no_e4m3_nan(const uint8_t* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        assert(data[i] != 0x7fu && data[i] != 0xffu && "E4M3 NaN detected in packed weights");
    }
}

void deinterleave_a_k2(const uint8_t* src, uint8_t* dst, uint32_t K, uint32_t N) {
    assert(K % 32u == 0u && N % 16u == 0u);
    assert_no_e4m3_nan(src, static_cast<size_t>(K) * N);
    const uint32_t kt_n = K / 16u, kp_n = K / 32u, mt_n = N / 16u;
    for (uint32_t mt = 0; mt < mt_n; ++mt) {
        for (uint32_t kp = 0; kp < kp_n; ++kp) {
            const uint8_t* blk = src + static_cast<size_t>(mt * kp_n + kp) * 512u;
            uint8_t* t0 = dst + static_cast<size_t>(mt * kt_n + 2u * kp + 0u) * 256u;
            uint8_t* t1 = dst + static_cast<size_t>(mt * kt_n + 2u * kp + 1u) * 256u;
            for (uint32_t rw = 0; rw < 64u; ++rw) {
                std::memcpy(t0 + 4u * rw, blk + 8u * rw + 0u, 4u);
                std::memcpy(t1 + 4u * rw, blk + 8u * rw + 4u, 4u);
            }
        }
    }
}

void deinterleave_a_k4(const uint8_t* src, uint8_t* dst, uint32_t K, uint32_t N) {
    assert(K % 64u == 0u && N % 16u == 0u);
    assert_no_e4m3_nan(src, static_cast<size_t>(K) * N);
    const uint32_t kt_n = K / 16u, kq_n = K / 64u, mt_n = N / 16u;
    for (uint32_t mt = 0; mt < mt_n; ++mt) {
        for (uint32_t kq = 0; kq < kq_n; ++kq) {
            const uint8_t* blk = src + static_cast<size_t>(mt * kq_n + kq) * 1024u;
            for (uint32_t s = 0; s < 4u; ++s) {
                uint8_t* ts = dst + static_cast<size_t>(mt * kt_n + 4u * kq + s) * 256u;
                for (uint32_t rw = 0; rw < 64u; ++rw) {
                    std::memcpy(ts + 4u * rw, blk + 16u * rw + 4u * s, 4u);
                }
            }
        }
    }
}

void deinterleave_a_m2k2(const uint8_t* src, uint8_t* dst, uint32_t K, uint32_t N) {
    assert(K == 32u && N % 32u == 0u);
    assert_no_e4m3_nan(src, static_cast<size_t>(K) * N);
    const uint32_t mp_n = N / 32u;
    for (uint32_t mp = 0; mp < mp_n; ++mp) {
        const uint8_t* blk = src + static_cast<size_t>(mp) * 1024u;
        uint8_t* t00 = dst + static_cast<size_t>((2u * mp + 0u) * 2u + 0u) * 256u;
        uint8_t* t01 = dst + static_cast<size_t>((2u * mp + 0u) * 2u + 1u) * 256u;
        uint8_t* t10 = dst + static_cast<size_t>((2u * mp + 1u) * 2u + 0u) * 256u;
        uint8_t* t11 = dst + static_cast<size_t>((2u * mp + 1u) * 2u + 1u) * 256u;
        for (uint32_t rw = 0; rw < 64u; ++rw) {
            std::memcpy(t00 + 4u * rw, blk + 16u * rw +  0u, 4u);
            std::memcpy(t01 + 4u * rw, blk + 16u * rw +  4u, 4u);
            std::memcpy(t10 + 4u * rw, blk + 16u * rw +  8u, 4u);
            std::memcpy(t11 + 4u * rw, blk + 16u * rw + 12u, 4u);
        }
    }
}

void deinterleave_a_m2(const uint8_t* src, uint8_t* dst, uint32_t K, uint32_t N) {
    assert(K % 16u == 0u && N == 32u);
    assert_no_e4m3_nan(src, static_cast<size_t>(K) * N);
    const uint32_t kt_n = K / 16u;
    for (uint32_t kt = 0; kt < kt_n; ++kt) {
        const uint8_t* blk = src + static_cast<size_t>(kt) * 512u;
        uint8_t* t0 = dst + static_cast<size_t>(0u * kt_n + kt) * 256u;
        uint8_t* t1 = dst + static_cast<size_t>(1u * kt_n + kt) * 256u;
        for (uint32_t rw = 0; rw < 64u; ++rw) {
            std::memcpy(t0 + 4u * rw, blk + 8u * rw + 0u, 4u);
            std::memcpy(t1 + 4u * rw, blk + 8u * rw + 4u, 4u);
        }
    }
}

void deinterleave_t_k2(const uint8_t* src, uint8_t* dst, uint32_t K, uint32_t N) {
    assert(K % 32u == 0u && N == 32u);
    assert_no_e4m3_nan(src, static_cast<size_t>(K) * N);
    const uint32_t kp_n = K / 32u;
    for (uint32_t nt = 0; nt < 2u; ++nt) {
        for (uint32_t kp = 0; kp < kp_n; ++kp) {
            const uint8_t* blk = src + static_cast<size_t>(nt * kp_n + kp) * 512u;
            uint8_t* t0 = dst + static_cast<size_t>((2u * kp + 0u) * 2u + nt) * 256u;
            uint8_t* t1 = dst + static_cast<size_t>((2u * kp + 1u) * 2u + nt) * 256u;
            for (uint32_t rw = 0; rw < 64u; ++rw) {
                std::memcpy(t0 + 4u * rw, blk + 8u * rw + 0u, 4u);
                std::memcpy(t1 + 4u * rw, blk + 8u * rw + 4u, 4u);
            }
        }
    }
}

void deinterleave_t_k4(const uint8_t* src, uint8_t* dst, uint32_t K, uint32_t N) {
    assert(K % 64u == 0u && N == 32u);
    assert_no_e4m3_nan(src, static_cast<size_t>(K) * N);
    const uint32_t kq_n = K / 64u;
    for (uint32_t nt = 0; nt < 2u; ++nt) {
        for (uint32_t kq = 0; kq < kq_n; ++kq) {
            const uint8_t* blk = src + static_cast<size_t>(nt * kq_n + kq) * 1024u;
            for (uint32_t s = 0; s < 4u; ++s) {
                uint8_t* ts = dst + static_cast<size_t>((4u * kq + s) * 2u + nt) * 256u;
                for (uint32_t rw = 0; rw < 64u; ++rw) {
                    std::memcpy(ts + 4u * rw, blk + 16u * rw + 4u * s, 4u);
                }
            }
        }
    }
}

// Reconstruct legacy unpacked stage blob from a Spec 2B paired blob using the exact #177 per-stage table.
std::vector<uint8_t> deinterleave_stage_blob(W64Stage s, const std::vector<uint8_t>& paired, bool enc0_merge) {
    const auto& sp = stage_spec(s);
    const auto o = get_stage_offsets(s);
    const uint32_t C = sp.C, CL = sp.CL, CM = sp.CM, NH = sp.NH, NB = sp.NB;
    const uint32_t head_stride = o.w_wqk1 - o.w_wqk0;
    const uint32_t headx_stride = o.w_wvt1 - o.w_wvt0;
    const uint32_t branch_stride = o.w_wd1 - o.w_wd0;

    std::vector<uint8_t> out = paired;

    if (sp.KIND == 1u) {
        deinterleave_a_k4(paired.data() + o.w_w1, out.data() + o.w_w1, 128u, C);
    }
    if (sp.KIND == 4u) {
        const uint32_t eb_stride = o.w_ewd1 - o.w_ewd0;
        for (uint32_t b = 0; b < 2u; ++b) {
            const uint32_t ewd_off = o.w_ewd0 + b * eb_stride;
            const uint32_t ewu_off = o.w_ewu0 + b * eb_stride;
            deinterleave_a_m2(paired.data() + ewd_off, out.data() + ewd_off, 64u, 32u);
            deinterleave_a_m2k2(paired.data() + ewu_off, out.data() + ewu_off, 32u, C);
        }
    }
    if (sp.KIND == 2u) {
        if (CL % 64u == 0u) deinterleave_a_k4(paired.data() + o.w_we, out.data() + o.w_we, CL, 4u * C);
        else                deinterleave_a_k2(paired.data() + o.w_we, out.data() + o.w_we, CL, 4u * C);
    }
    for (uint32_t h = 0; h < NH; ++h) {
        const uint32_t wqk_off = o.w_wqk0 + h * head_stride;
        const uint32_t wo_off  = o.w_wo0 + h * head_stride;
        const uint32_t wvt_off = o.w_wvt0 + h * headx_stride;
        if (C % 64u == 0u) deinterleave_a_k4(paired.data() + wqk_off, out.data() + wqk_off, C, 32u);
        else               deinterleave_a_k2(paired.data() + wqk_off, out.data() + wqk_off, C, 32u);
        if (C <= 96u)      deinterleave_a_m2k2(paired.data() + wo_off, out.data() + wo_off, 32u, C);
        else               deinterleave_a_k2(paired.data() + wo_off, out.data() + wo_off, 32u, C);
        if (C % 64u == 0u) deinterleave_t_k4(paired.data() + wvt_off, out.data() + wvt_off, C, 32u);
        else               deinterleave_t_k2(paired.data() + wvt_off, out.data() + wvt_off, C, 32u);
    }
    for (uint32_t b = 0; b < NB; ++b) {
        const uint32_t wd_off = o.w_wd0 + b * branch_stride;
        const uint32_t wu_off = o.w_wu0 + b * branch_stride;
        if (C == 32u)           deinterleave_a_m2k2(paired.data() + wd_off, out.data() + wd_off, C, 32u);
        else if (C % 64u == 0u) deinterleave_a_k4(paired.data() + wd_off, out.data() + wd_off, C, 32u);
        else                    deinterleave_a_k2(paired.data() + wd_off, out.data() + wd_off, C, 32u);
        if (C <= 96u)           deinterleave_a_m2k2(paired.data() + wu_off, out.data() + wu_off, 32u, C);
        else                    deinterleave_a_k2(paired.data() + wu_off, out.data() + wu_off, 32u, C);
    }
    if (CM != 0u) {
        deinterleave_a_k4(paired.data() + o.w_wm, out.data() + o.w_wm, 4u * C, CM);
    }
    if (sp.KIND != 2u) {
        if (C % 64u == 0u) deinterleave_a_k4(paired.data() + o.w_wh, out.data() + o.w_wh, C, 16u);
        else               deinterleave_a_k2(paired.data() + o.w_wh, out.data() + o.w_wh, C, 16u);
    }
    if (s == W64Stage::Enc0 && enc0_merge) {
        deinterleave_a_k4(paired.data() + o.w_enc1_wm, out.data() + o.w_enc1_wm, 128u, 64u);
    }
    return out;
}

void verify_paired_bijection(const W64PackedWeights& paired, const W64PackedWeights& legacy, bool enc0_merge) {
    for (uint32_t i = 0; i < kStageCount; ++i) {
        const auto s = static_cast<W64Stage>(i);
        const bool merged = enc0_merge && (s == W64Stage::Enc0);
        assert(paired.stages[i].paired);
        assert(!legacy.stages[i].paired);
        assert(paired.stages[i].bytes.size() == legacy.stages[i].bytes.size());
        assert(paired.stages[i].bytes.size() == expected_stage_weight_bytes(s, merged));
        assert(paired.stages[i].bytes != legacy.stages[i].bytes);
        const auto deint = deinterleave_stage_blob(s, paired.stages[i].bytes, merged);
        assert(deint == legacy.stages[i].bytes && "Spec 2B de-interleave bijection mismatch");
    }
}

void check_qk16_zero_half_stage(const W64PackedWeights& packed, W64Stage s) {
    const auto o = get_stage_offsets(s);
    const auto& bytes = packed.stages[static_cast<size_t>(s)].bytes;
    const uint32_t head_stride = o.w_wqk1 - o.w_wqk0;
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint32_t base = o.w_wqk0 + h * head_stride;
        // Both legacy and Spec 2B k2 place mt=0 (cols 0..15) in [0..511] and mt=1 (cols 16..31) in [512..1023].
        for (uint32_t off = 512u; off < 1024u; ++off) {
            assert(bytes[base + off] == 0u && "QK16 upper 16 columns must be zero");
        }
        assert_no_e4m3_nan(bytes.data() + base, 1024u);
    }
}

void test_pack_and_foldfit() {
    onr::Weights w = make_builtin_weights();
    std::string err;

    W64PackedWeights p0{}, p1{}, pm{}, px{}, px16{};
    assert(pack_w64_weights(w, W64PackOptions{}, p0, err) && "fold=0 failed");
    W64PackOptions o1{}; o1.fold_c32 = true;
    assert(pack_w64_weights(w, o1, p1, err) && "fold=1 failed");
    W64PackOptions om{}; om.enc0_merge = true;
    assert(pack_w64_weights(w, om, pm, err) && "enc0_merge failed");
    W64PackOptions ox{}; ox.xf12 = true;
    assert(pack_w64_weights(w, ox, px, err) && "xf12 failed");
    W64PackOptions ox16{}; ox16.xf12 = false;
    assert(pack_w64_weights(w, ox16, px16, err) && "xf16 failed");
    // Default W64PackOptions enables XF12 in lockstep with w64_enc0*.spv.
    assert(p0.stages[0].bytes == px.stages[0].bytes);
    assert(p0.stages[0].bytes != px16.stages[0].bytes);

    for (uint32_t i = 0; i < kStageCount; ++i) {
        const auto s = static_cast<W64Stage>(i);
        const auto& sp = kStageSpecs[i];
        assert(p0.stages[i].bytes.size() == expected_stage_weight_bytes(s, false));
        assert(p1.stages[i].bytes.size() == expected_stage_weight_bytes(s, false));
        assert(!p0.stages[i].folded);
        if (sp.C == 32u) {
            assert(p1.stages[i].folded);
        } else {
            assert(!p1.stages[i].folded);
            assert(p0.stages[i].bytes == p1.stages[i].bytes);
        }
    }

    // Verify enc0_merge preserves base enc0 blob byte-for-byte and matches enc1 W_W1 / W_B1_F.
    assert(pm.stages[0].has_enc0_merge);
    assert(pm.stages[0].bytes.size() == expected_stage_weight_bytes(W64Stage::Enc0, true));
    assert(std::memcmp(pm.stages[0].bytes.data(), p0.stages[0].bytes.data(),
                       p0.stages[0].bytes.size()) == 0);
    {
        const auto enc0_o = get_stage_offsets(W64Stage::Enc0);
        const auto enc1_o = get_stage_offsets(W64Stage::Enc1);
        assert(std::memcmp(pm.stages[0].bytes.data() + enc0_o.w_enc1_wm,
                           p0.stages[1].bytes.data() + enc1_o.w_w1, 128u * 64u) == 0);
        assert(std::memcmp(pm.stages[0].bytes.data() + enc0_o.w_enc1_bm_f,
                           p0.stages[1].bytes.data() + enc1_o.w_b1_f, 4u * 64u) == 0);
    }
    // Verify enc0_merge leaves all other stages identical to default.
    for (uint32_t i = 1; i < kStageCount; ++i) {
        assert(pm.stages[i].bytes == p0.stages[i].bytes);
    }

    // Verify default paired_weights=true vs legacy paired_weights=false bijection across all 16 stages
    // and all mode combinations (FOLD=0/1, XF12=0/1, enc0_merge=0/1).
    W64PackOptions l0{}; l0.paired_weights = false;
    W64PackOptions l1{}; l1.fold_c32 = true; l1.paired_weights = false;
    W64PackOptions lm{}; lm.enc0_merge = true; lm.paired_weights = false;
    W64PackOptions lx16{}; lx16.xf12 = false; lx16.paired_weights = false;
    W64PackOptions o1_xf16{}; o1_xf16.fold_c32 = true; o1_xf16.xf12 = false;
    W64PackOptions l1_xf16{}; l1_xf16.fold_c32 = true; l1_xf16.xf12 = false; l1_xf16.paired_weights = false;
    W64PackOptions om_xf16{}; om_xf16.enc0_merge = true; om_xf16.xf12 = false;
    W64PackOptions lm_xf16{}; lm_xf16.enc0_merge = true; lm_xf16.xf12 = false; lm_xf16.paired_weights = false;

    W64PackedWeights pl0{}, pl1{}, plm{}, plx16{}, p1_xf16{}, pl1_xf16{}, pm_xf16{}, plm_xf16{};
    assert(pack_w64_weights(w, l0, pl0, err));
    assert(pack_w64_weights(w, l1, pl1, err));
    assert(pack_w64_weights(w, lm, plm, err));
    assert(pack_w64_weights(w, lx16, plx16, err));
    assert(pack_w64_weights(w, o1_xf16, p1_xf16, err));
    assert(pack_w64_weights(w, l1_xf16, pl1_xf16, err));
    assert(pack_w64_weights(w, om_xf16, pm_xf16, err));
    assert(pack_w64_weights(w, lm_xf16, plm_xf16, err));

    verify_paired_bijection(p0, pl0, false);
    verify_paired_bijection(p1, pl1, false);
    verify_paired_bijection(pm, plm, true);
    verify_paired_bijection(px16, plx16, false);
    verify_paired_bijection(p1_xf16, pl1_xf16, false);
    verify_paired_bijection(pm_xf16, plm_xf16, true);

    // Verify legacy enc0_merge W_ENC1_WM == enc1 W_W1 too.
    {
        const auto enc0_o = get_stage_offsets(W64Stage::Enc0);
        const auto enc1_o = get_stage_offsets(W64Stage::Enc1);
        assert(std::memcmp(plm.stages[0].bytes.data() + enc0_o.w_enc1_wm,
                           pl0.stages[1].bytes.data() + enc1_o.w_w1, 128u * 64u) == 0);
        // Under XF12=1, enc0 W_EWD block kt=3 ([1536..2047]) holds zeroed rows 48..63 and must be all zero.
        for (uint32_t b = 0; b < 2u; ++b) {
            const uint32_t ewd_off = (b == 0u) ? enc0_o.w_ewd0 : enc0_o.w_ewd1;
            for (uint32_t off = 1536u; off < 2048u; ++off) {
                assert(p0.stages[0].bytes[ewd_off + off] == 0u && "XF12 W_EWD kt=3 block must be zero");
            }
        }
    }

    // Verify QK16 rank-16 zeroed columns on C=32 stages (enc0, dec0_0, dec0_1) for BOTH paired and legacy.
    for (W64Stage cs : {W64Stage::Enc0, W64Stage::Dec0_0, W64Stage::Dec0_1}) {
        check_qk16_zero_half_stage(p1, cs);
        check_qk16_zero_half_stage(pl1, cs);
    }

    // XF12 fail-closed check when a dead slot is non-zero (still accepted under explicit xf12=false).
    {
        onr::Weights bad = w;
        bad.embed_w[0u * 64u + 48u] = f32_to_fp16(1.0f);  // natural 48 -> inter slot 34
        W64PackedWeights tmp{};
        assert(!pack_w64_weights(bad, ox, tmp, err));
        assert(pack_w64_weights(bad, ox16, tmp, err));
    }

    // Foldfit loader tests (.bin, .npy, and fail-closed rejections).
    const fs::path td = fs::temp_directory_path() / "onr_test_foldfit";
    fs::remove_all(td);
    fs::create_directories(td);

    std::vector<float> qk(2u * 32u * 16u, 0.125f);
    std::vector<float> bias(2u * 64u * 64u, 0.25f);
    std::vector<float> bo(32u, -0.5f);
    write_foldfit_bin(td / "enc0.bin", 2u, qk, bias, bo);
    write_npy_f32(td / "dec0_0_qk.npy", {2u, 32u, 16u}, qk);
    write_npy_f32(td / "dec0_0_bias.npy", {2u, 64u, 64u}, bias);
    write_npy_f32(td / "dec0_0_bo.npy", {32u}, bo);

    std::array<std::optional<W64FoldFitStage>, kStageCount> ff{};
    assert(load_foldfit_dir(td.string(), ff, err));
    assert(ff[static_cast<size_t>(W64Stage::Enc0)].has_value());
    assert(ff[static_cast<size_t>(W64Stage::Dec0_0)].has_value());
    assert(!ff[static_cast<size_t>(W64Stage::Dec0_1)].has_value());

    W64PackOptions off_opt{};
    off_opt.foldfit_dir = td.string();
    W64PackedWeights pff{};
    assert(pack_w64_weights(w, off_opt, pff, err));
    assert(pff.stages[static_cast<size_t>(W64Stage::Enc0)].has_foldfit);
    assert(pff.stages[static_cast<size_t>(W64Stage::Dec0_0)].has_foldfit);
    assert(!pff.stages[static_cast<size_t>(W64Stage::Dec0_1)].has_foldfit);

    W64PackOptions off_leg = off_opt;
    off_leg.paired_weights = false;
    W64PackedWeights pff_leg{};
    assert(pack_w64_weights(w, off_leg, pff_leg, err));
    verify_paired_bijection(pff, pff_leg, false);
    check_qk16_zero_half_stage(pff, W64Stage::Enc0);
    check_qk16_zero_half_stage(pff, W64Stage::Dec0_0);
    check_qk16_zero_half_stage(pff_leg, W64Stage::Enc0);
    check_qk16_zero_half_stage(pff_leg, W64Stage::Dec0_0);

    // Fail-closed: missing dir.
    assert(!load_foldfit_dir((td / "nope").string(), ff, err));
    // Fail-closed: NaN in .bin.
    {
        auto bad_bo = bo;
        bad_bo[3] = std::numeric_limits<float>::quiet_NaN();
        write_foldfit_bin(td / "dec0_1.bin", 2u, qk, bias, bad_bo);
        assert(!load_foldfit_dir(td.string(), ff, err));
        fs::remove(td / "dec0_1.bin");
    }
    // Fail-closed: wrong shape in .npy.
    {
        write_npy_f32(td / "dec0_1_qk.npy", {2u, 32u, 15u}, std::vector<float>(2u * 32u * 15u, 0.0f));
        write_npy_f32(td / "dec0_1_bias.npy", {2u, 64u, 64u}, bias);
        write_npy_f32(td / "dec0_1_bo.npy", {32u}, bo);
        assert(!load_foldfit_dir(td.string(), ff, err));
        fs::remove(td / "dec0_1_qk.npy");
        fs::remove(td / "dec0_1_bias.npy");
        fs::remove(td / "dec0_1_bo.npy");
    }
    // Fail-closed: incomplete .npy triplet.
    {
        write_npy_f32(td / "dec0_1_bo.npy", {32u}, bo);
        assert(!load_foldfit_dir(td.string(), ff, err));
        fs::remove(td / "dec0_1_bo.npy");
    }
    // Fail-closed: overflowing .npy shape dimensions must return false instead of throwing.
    for (const char* bad_dim : {"99999999999999999999999999", "4294967296"}) {
        std::string dict = std::string("{'descr': '<f4', 'fortran_order': False, 'shape': (") +
                           bad_dim + ", 32, 16), }";
        while ((10u + dict.size() + 1u) % 64u != 0u) dict.push_back(' ');
        dict.push_back('\n');
        std::vector<uint8_t> raw = {0x93u, 'N', 'U', 'M', 'P', 'Y', 1u, 0u};
        const uint16_t hlen = static_cast<uint16_t>(dict.size());
        raw.push_back(static_cast<uint8_t>(hlen & 0xffu));
        raw.push_back(static_cast<uint8_t>((hlen >> 8u) & 0xffu));
        raw.insert(raw.end(), dict.begin(), dict.end());
        write_bytes(td / "dec0_1_qk.npy", raw.data(), raw.size());
        write_npy_f32(td / "dec0_1_bias.npy", {2u, 64u, 64u}, bias);
        write_npy_f32(td / "dec0_1_bo.npy", {32u}, bo);
        assert(!load_foldfit_dir(td.string(), ff, err));
        fs::remove(td / "dec0_1_qk.npy");
        fs::remove(td / "dec0_1_bias.npy");
        fs::remove(td / "dec0_1_bo.npy");
    }
    // Fail-closed: foldfit bias/bo values that overflow FP16 (>= 65520.0) must be rejected.
    for (float bad_val : {65520.0f, -65520.0f}) {
        auto bad_bias = bias;
        bad_bias[7] = bad_val;
        write_foldfit_bin(td / "dec0_1.bin", 2u, qk, bad_bias, bo);
        W64PackedWeights tmp{};
        assert(!pack_w64_weights(w, off_opt, tmp, err));
        fs::remove(td / "dec0_1.bin");

        auto bad_bo = bo;
        bad_bo[5] = bad_val;
        write_foldfit_bin(td / "dec0_1.bin", 2u, qk, bias, bad_bo);
        assert(!pack_w64_weights(w, off_opt, tmp, err));
        fs::remove(td / "dec0_1.bin");
    }
    // Max finite FP16 value (65504.0f) in foldfit bias/bo remains accepted.
    {
        auto max_bias = bias;
        auto max_bo = bo;
        max_bias[0] = 65504.0f;
        max_bo[0] = -65504.0f;
        write_foldfit_bin(td / "dec0_1.bin", 2u, qk, max_bias, max_bo);
        W64PackedWeights tmp{};
        assert(pack_w64_weights(w, off_opt, tmp, err));
        fs::remove(td / "dec0_1.bin");
    }

    fs::remove_all(td);
    std::cout << "[PASS] pack_w64_weights, enc0_merge, xf12, QK16 zero-half, and foldfit loader\n";
}

void test_decoupled_qk16_vo_and_per_stage_masks() {
    const onr::Weights w = make_builtin_weights();
    std::string err;

    // 1. All 4 (QK16, VO) combos with paired_weights=true and legacy paired_weights=false.
    W64PackOptions o_full{};
    W64PackOptions o_vo{};   o_vo.vo_fold_c32_mask = 0x7u;
    W64PackOptions o_qk16{}; o_qk16.qk16_c32_mask = 0x7u;
    W64PackOptions o_both{}; o_both.qk16_c32_mask = 0x7u; o_both.vo_fold_c32_mask = 0x7u;
    W64PackOptions o_leg_fold{}; o_leg_fold.fold_c32 = true;

    W64PackedWeights p_full{}, p_vo{}, p_qk16{}, p_both{}, p_leg_fold{};
    assert(pack_w64_weights(w, o_full, p_full, err));
    assert(pack_w64_weights(w, o_vo, p_vo, err));
    assert(pack_w64_weights(w, o_qk16, p_qk16, err));
    assert(pack_w64_weights(w, o_both, p_both, err));
    assert(pack_w64_weights(w, o_leg_fold, p_leg_fold, err));

    // +0 B exact size parity across all 16 stages, and legacy fold_c32 == (qk16=0x7, vo=0x7).
    for (uint32_t i = 0; i < kStageCount; ++i) {
        const auto s = static_cast<W64Stage>(i);
        const uint32_t exp_sz = expected_stage_weight_bytes(s, false);
        assert(p_full.stages[i].bytes.size() == exp_sz);
        assert(p_vo.stages[i].bytes.size() == exp_sz);
        assert(p_qk16.stages[i].bytes.size() == exp_sz);
        assert(p_both.stages[i].bytes.size() == exp_sz);
        assert(p_both.stages[i].bytes == p_leg_fold.stages[i].bytes);

        if (kStageSpecs[i].C == 32u) {
            assert(!p_full.stages[i].has_qk16 && !p_full.stages[i].has_vo_fold && !p_full.stages[i].folded);
            assert(!p_vo.stages[i].has_qk16 && p_vo.stages[i].has_vo_fold && p_vo.stages[i].folded);
            assert(p_qk16.stages[i].has_qk16 && !p_qk16.stages[i].has_vo_fold && p_qk16.stages[i].folded);
            assert(p_both.stages[i].has_qk16 && p_both.stages[i].has_vo_fold && p_both.stages[i].folded);
            assert(p_vo.stages[i].bytes != p_full.stages[i].bytes);
            assert(p_qk16.stages[i].bytes != p_full.stages[i].bytes);
            assert(p_vo.stages[i].bytes != p_qk16.stages[i].bytes);
            assert(p_both.stages[i].bytes != p_vo.stages[i].bytes);
            assert(p_both.stages[i].bytes != p_qk16.stages[i].bytes);

            // Orthogonality check at exact offsets:
            //   VO-only preserves W_WQK & W_WO byte-for-byte vs Full, and matches Fold on W_WVT.
            //   QK16-only preserves W_WVT & W_WO byte-for-byte vs Full, and matches Fold on W_WQK.
            const auto o = get_stage_offsets(s);
            const uint32_t head_stride = o.w_wqk1 - o.w_wqk0;
            const uint32_t wvt_stride = o.w_wvt1 - o.w_wvt0;
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t wqk_off = o.w_wqk0 + h * head_stride;
                const uint32_t wo_off = o.w_wo0 + h * head_stride;
                const uint32_t wvt_off = o.w_wvt0 + h * wvt_stride;
                assert(std::memcmp(p_vo.stages[i].bytes.data() + wqk_off, p_full.stages[i].bytes.data() + wqk_off, 1024u) == 0);
                assert(std::memcmp(p_vo.stages[i].bytes.data() + wo_off, p_full.stages[i].bytes.data() + wo_off, 1024u) == 0);
                assert(std::memcmp(p_vo.stages[i].bytes.data() + wvt_off, p_both.stages[i].bytes.data() + wvt_off, 1024u) == 0);
                assert(std::memcmp(p_qk16.stages[i].bytes.data() + wqk_off, p_both.stages[i].bytes.data() + wqk_off, 1024u) == 0);
                assert(std::memcmp(p_qk16.stages[i].bytes.data() + wo_off, p_full.stages[i].bytes.data() + wo_off, 1024u) == 0);
                assert(std::memcmp(p_qk16.stages[i].bytes.data() + wvt_off, p_full.stages[i].bytes.data() + wvt_off, 1024u) == 0);
            }
            // d4r/foldfit compatibility: s1 and W_BO_F stay unchanged across all 4 (QK16, VO) combos.
            assert(p_qk16.s1[i] == p_full.s1[i]);
            assert(p_vo.s1[i] == p_full.s1[i]);
            assert(p_both.s1[i] == p_full.s1[i]);
            assert(p_leg_fold.s1[i] == p_full.s1[i]);
            assert(std::memcmp(p_qk16.stages[i].bytes.data() + o.w_bo_f, p_full.stages[i].bytes.data() + o.w_bo_f, 32u * 4u) == 0);
            assert(std::memcmp(p_vo.stages[i].bytes.data() + o.w_bo_f, p_full.stages[i].bytes.data() + o.w_bo_f, 32u * 4u) == 0);
            assert(std::memcmp(p_both.stages[i].bytes.data() + o.w_bo_f, p_full.stages[i].bytes.data() + o.w_bo_f, 32u * 4u) == 0);
            check_qk16_zero_half_stage(p_qk16, s);
            check_qk16_zero_half_stage(p_both, s);
        } else {
            assert(p_vo.s1[i] == p_full.s1[i]);
            assert(p_qk16.s1[i] == p_full.s1[i]);
            assert(p_both.s1[i] == p_full.s1[i]);
            assert(!p_vo.stages[i].has_qk16 && !p_vo.stages[i].has_vo_fold && !p_vo.stages[i].folded);
            assert(!p_qk16.stages[i].has_qk16 && !p_qk16.stages[i].has_vo_fold && !p_qk16.stages[i].folded);
            assert(p_vo.stages[i].bytes == p_full.stages[i].bytes);
            assert(p_qk16.stages[i].bytes == p_full.stages[i].bytes);
            assert(p_both.stages[i].bytes == p_full.stages[i].bytes);
        }
    }

    // 2. Paired vs legacy bijection for VO-only and QK16-only.
    W64PackOptions l_vo = o_vo;     l_vo.paired_weights = false;
    W64PackOptions l_qk16 = o_qk16; l_qk16.paired_weights = false;
    W64PackedWeights pl_vo{}, pl_qk16{};
    assert(pack_w64_weights(w, l_vo, pl_vo, err));
    assert(pack_w64_weights(w, l_qk16, pl_qk16, err));
    verify_paired_bijection(p_vo, pl_vo, false);
    verify_paired_bijection(p_qk16, pl_qk16, false);

    // 3. Per-stage asymmetric masks: QK16 on dec0 only (0x6), VO on enc0 + dec0_1 (0x5).
    W64PackOptions o_asym{};
    o_asym.qk16_c32_mask = 0x6u;   // Dec0_0 | Dec0_1
    o_asym.vo_fold_c32_mask = 0x5u; // Enc0 | Dec0_1
    W64PackedWeights p_asym{};
    assert(pack_w64_weights(w, o_asym, p_asym, err));

    const size_t i_enc0 = static_cast<size_t>(W64Stage::Enc0);
    const size_t i_d00  = static_cast<size_t>(W64Stage::Dec0_0);
    const size_t i_d01  = static_cast<size_t>(W64Stage::Dec0_1);
    assert(!p_asym.stages[i_enc0].has_qk16 && p_asym.stages[i_enc0].has_vo_fold && p_asym.stages[i_enc0].folded);
    assert(p_asym.stages[i_d00].has_qk16 && !p_asym.stages[i_d00].has_vo_fold && p_asym.stages[i_d00].folded);
    assert(p_asym.stages[i_d01].has_qk16 && p_asym.stages[i_d01].has_vo_fold && p_asym.stages[i_d01].folded);
    assert(p_asym.stages[i_enc0].bytes == p_vo.stages[i_enc0].bytes);
    assert(p_asym.stages[i_d00].bytes == p_qk16.stages[i_d00].bytes);
    assert(p_asym.stages[i_d01].bytes == p_both.stages[i_d01].bytes);
    assert(p_asym.s1[i_enc0] == p_full.s1[i_enc0]);
    assert(p_asym.s1[i_d00] == p_full.s1[i_d00]);
    assert(p_asym.s1[i_d01] == p_full.s1[i_d01]);

    std::cout << "[PASS] decoupled QK16/VO (4 combos), per-stage masks, +0 B parity, and paired bijection\n";
}

void dump_for_python_verify(const fs::path& dir) {
    const onr::Weights w = load_synthetic_weights(dir / "weights_in.bin");
    std::string err;

    auto dump_mode = [&](const std::string& tag, const W64PackOptions& opts) {
        W64PackedWeights packed{};
        if (!pack_w64_weights(w, opts, packed, err)) {
            std::cerr << "pack_w64_weights(" << tag << ") failed: " << err << "\n";
            std::exit(1);
        }
        for (uint32_t i = 0; i < kStageCount; ++i) {
            const auto& name = kStageSpecs[i].name;
            write_bytes(dir / ("cpp_" + tag + "_" + name + ".bin"),
                        packed.stages[i].bytes.data(), packed.stages[i].bytes.size());
        }
    };

    // Legacy paired_weights=false dumps for 0-byte diff vs d4r rr2_pack.py.
    W64PackOptions o_fold0{}; o_fold0.xf12 = false; o_fold0.paired_weights = false;
    dump_mode("fold0", o_fold0);
    W64PackOptions o_fold{}; o_fold.fold_c32 = true; o_fold.xf12 = false; o_fold.paired_weights = false;
    dump_mode("fold1", o_fold);
    W64PackOptions o_xf12{}; o_xf12.xf12 = true; o_xf12.paired_weights = false;
    dump_mode("xf12", o_xf12);
    W64PackOptions o_merge{}; o_merge.enc0_merge = true; o_merge.xf12 = false; o_merge.paired_weights = false;
    dump_mode("merge", o_merge);

    // Spec 2B paired_weights=true dumps for de-interleave bijection verification vs d4r rr2_pack.py.
    W64PackOptions p_fold0{}; p_fold0.xf12 = false; p_fold0.paired_weights = true;
    dump_mode("p_fold0", p_fold0);
    W64PackOptions p_fold{}; p_fold.fold_c32 = true; p_fold.xf12 = false; p_fold.paired_weights = true;
    dump_mode("p_fold1", p_fold);
    W64PackOptions p_xf12{}; p_xf12.xf12 = true; p_xf12.paired_weights = true;
    dump_mode("p_xf12", p_xf12);
    W64PackOptions p_merge{}; p_merge.enc0_merge = true; p_merge.xf12 = false; p_merge.paired_weights = true;
    dump_mode("p_merge", p_merge);

    if (fs::exists(dir / "foldfit_bin")) {
        W64PackOptions o_ff{}; o_ff.foldfit_dir = (dir / "foldfit_bin").string(); o_ff.xf12 = false; o_ff.paired_weights = false;
        dump_mode("ffbin", o_ff);
        o_ff.paired_weights = true;
        dump_mode("p_ffbin", o_ff);
    }
    if (fs::exists(dir / "foldfit_npy")) {
        W64PackOptions o_ff{}; o_ff.foldfit_dir = (dir / "foldfit_npy").string(); o_ff.xf12 = false; o_ff.paired_weights = false;
        dump_mode("ffnpy", o_ff);
        o_ff.paired_weights = true;
        dump_mode("p_ffnpy", o_ff);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--dump-dir") {
        dump_for_python_verify(argv[2]);
        return 0;
    }
    if (argc != 1) {
        std::cerr << "usage: test_w64_weights [--dump-dir DIR]\n";
        return 2;
    }
    test_numeric_conversions();
    test_pack_and_foldfit();
    test_decoupled_qk16_vo_and_per_stage_masks();
    std::cout << "ALL C++ W64 WEIGHT TESTS PASSED\n";
    return 0;
}
