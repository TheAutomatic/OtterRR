// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Runtime Wave64 weight packer for OtterRR RDNA 4 kernels (gpu/shaders/w64/*.comp).
// Layout, permutations, LUTs, QK16 SVD, and VO folding match d4r engine/rr/rr2_pack.py
// with D4R_RR_WAVE64=1 (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).

#include "w64_weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace onr {
namespace w64 {

namespace {

constexpr uint32_t align256(uint32_t n) {
    return (n + 255u) & ~255u;
}

void pad_to_256(std::vector<uint8_t>& blob) {
    const size_t rem = blob.size() & 255u;
    if (rem != 0u) blob.resize(blob.size() + (256u - rem), 0u);
}

void append_bytes(std::vector<uint8_t>& blob, const void* data, size_t n) {
    pad_to_256(blob);
    const auto* p = static_cast<const uint8_t*>(data);
    blob.insert(blob.end(), p, p + n);
}

void append_u16(std::vector<uint8_t>& blob, const std::vector<uint16_t>& v) {
    pad_to_256(blob);
    const size_t off = blob.size();
    blob.resize(off + v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t x = v[i];
        blob[off + 2u * i + 0u] = static_cast<uint8_t>(x & 0xffu);
        blob[off + 2u * i + 1u] = static_cast<uint8_t>((x >> 8u) & 0xffu);
    }
}

void append_f32(std::vector<uint8_t>& blob, const std::vector<float>& v) {
    pad_to_256(blob);
    const size_t off = blob.size();
    blob.resize(off + v.size() * 4u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(v[i]);
        blob[off + 4u * i + 0u] = static_cast<uint8_t>(bits & 0xffu);
        blob[off + 4u * i + 1u] = static_cast<uint8_t>((bits >> 8u) & 0xffu);
        blob[off + 4u * i + 2u] = static_cast<uint8_t>((bits >> 16u) & 0xffu);
        blob[off + 4u * i + 3u] = static_cast<uint8_t>((bits >> 24u) & 0xffu);
    }
}

std::vector<float> fp16_vec_to_f32(const std::vector<uint16_t>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = fp16_to_f32(src[i]);
    return dst;
}

// Reorder [64][64] [key_slot][query_slot] FP16 bias into [kt=4][qt=4][q_in=16][k_in=16] FP32 tiles.
std::vector<float> pack_bias_f32(const std::vector<uint16_t>& bias_kq) {
    std::vector<float> out(64u * 64u);
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        for (uint32_t qt = 0; qt < 4u; ++qt) {
            for (uint32_t q_in = 0; q_in < 16u; ++q_in) {
                for (uint32_t k_in = 0; k_in < 16u; ++k_in) {
                    const uint32_t ks = kt * 16u + k_in;
                    const uint32_t qs = qt * 16u + q_in;
                    const uint32_t dst_idx = ((kt * 4u + qt) * 16u + q_in) * 16u + k_in;
                    out[dst_idx] = fp16_to_f32(bias_kq[ks * 64u + qs]);
                }
            }
        }
    }
    return out;
}

// Permute columns of a [K][N] E4M3 matrix by col_perm[0..N-1].
std::vector<uint8_t> permute_cols_u8(const uint8_t* src, uint32_t K, uint32_t N,
                                     const std::vector<uint32_t>& col_perm) {
    std::vector<uint8_t> dst(static_cast<size_t>(K) * N);
    for (uint32_t k = 0; k < K; ++k) {
        const uint8_t* srow = src + static_cast<size_t>(k) * N;
        uint8_t* drow = dst.data() + static_cast<size_t>(k) * N;
        for (uint32_t n = 0; n < N; ++n) drow[n] = srow[col_perm[n]];
    }
    return dst;
}

// Permute a length-N FP16 vector by perm[0..N-1].
std::vector<uint16_t> permute_vec_u16(const uint16_t* src, const std::vector<uint32_t>& perm) {
    std::vector<uint16_t> dst(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) dst[i] = src[perm[i]];
    return dst;
}

// A tiles: W [K][N] -> W^T 16x16 tiles [mt][kt][m_in][k_in].
std::vector<uint8_t> pack_a_tiles(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kt_n = K / 16u;
    const uint32_t mt_n = N / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t mt = 0; mt < mt_n; ++mt) {
        for (uint32_t kt = 0; kt < kt_n; ++kt) {
            uint8_t* tile = out.data() + static_cast<size_t>(mt * kt_n + kt) * 256u;
            for (uint32_t m_in = 0; m_in < 16u; ++m_in) {
                const uint32_t n = mt * 16u + m_in;
                for (uint32_t k_in = 0; k_in < 16u; ++k_in) {
                    const uint32_t k = kt * 16u + k_in;
                    tile[m_in * 16u + k_in] = w[static_cast<size_t>(k) * N + n];
                }
            }
        }
    }
    return out;
}

// B tiles: W [K][N] -> 16x16 tiles [kt][nt][k_in][n_in].
std::vector<uint8_t> pack_b_tiles(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kt_n = K / 16u;
    const uint32_t nt_n = N / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t kt = 0; kt < kt_n; ++kt) {
        for (uint32_t nt = 0; nt < nt_n; ++nt) {
            uint8_t* tile = out.data() + static_cast<size_t>(kt * nt_n + nt) * 256u;
            for (uint32_t k_in = 0; k_in < 16u; ++k_in) {
                const uint32_t k = kt * 16u + k_in;
                for (uint32_t n_in = 0; n_in < 16u; ++n_in) {
                    const uint32_t n = nt * 16u + n_in;
                    tile[k_in * 16u + n_in] = w[static_cast<size_t>(k) * N + n];
                }
            }
        }
    }
    return out;
}

// T tiles (wvt): B tiles with each 16x16 tile transposed: [kt][nt][n_in][k_in].
std::vector<uint8_t> pack_t_tiles(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kt_n = K / 16u;
    const uint32_t nt_n = N / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t kt = 0; kt < kt_n; ++kt) {
        for (uint32_t nt = 0; nt < nt_n; ++nt) {
            uint8_t* tile = out.data() + static_cast<size_t>(kt * nt_n + nt) * 256u;
            for (uint32_t n_in = 0; n_in < 16u; ++n_in) {
                const uint32_t n = nt * 16u + n_in;
                for (uint32_t k_in = 0; k_in < 16u; ++k_in) {
                    const uint32_t k = kt * 16u + k_in;
                    tile[n_in * 16u + k_in] = w[static_cast<size_t>(k) * N + n];
                }
            }
        }
    }
    return out;
}

// --- Spec 2B: Pure lane-interleaved in-place packers (+0 B VRAM, unchanged stage offsets) ---
// Each gfx12 Wave64 lane rw = 4*m_in + g (0..63) owns 4 consecutive E4M3 bytes of tile (mt, kt):
//   w[(kt*16 + 4*g + 0..3) * N + (mt*16 + m_in)].
// Packing 2 tiles -> uvec2[rw] (8B/lane = 512B/block) or 4 tiles -> uvec4[rw] (16B/lane = 1024B/block).
inline void copy_tile_lane_4b(uint8_t* dst, const std::vector<uint8_t>& w, uint32_t N,
                              uint32_t mt, uint32_t kt, uint32_t m_in, uint32_t g) {
    const uint32_t n = mt * 16u + m_in;
    const uint32_t k0 = kt * 16u + 4u * g;
    dst[0] = w[static_cast<size_t>(k0 + 0u) * N + n];
    dst[1] = w[static_cast<size_t>(k0 + 1u) * N + n];
    dst[2] = w[static_cast<size_t>(k0 + 2u) * N + n];
    dst[3] = w[static_cast<size_t>(k0 + 3u) * N + n];
}

// 1. A tiles paired across K by 2 (K % 32 == 0): block (mt, kp) at 512*(mt*(K/32) + kp).
std::vector<uint8_t> pack_a_tiles_k2(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kp_n = K / 32u;
    const uint32_t mt_n = N / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t mt = 0; mt < mt_n; ++mt) {
        for (uint32_t kp = 0; kp < kp_n; ++kp) {
            uint8_t* blk = out.data() + static_cast<size_t>(mt * kp_n + kp) * 512u;
            for (uint32_t m_in = 0; m_in < 16u; ++m_in) {
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t rw = 4u * m_in + g;
                    uint8_t* dst = blk + rw * 8u;
                    copy_tile_lane_4b(dst + 0u, w, N, mt, 2u * kp + 0u, m_in, g);
                    copy_tile_lane_4b(dst + 4u, w, N, mt, 2u * kp + 1u, m_in, g);
                }
            }
        }
    }
    return out;
}

// 2. A tiles paired across K by 4 (K % 64 == 0): block (mt, kq) at 1024*(mt*(K/64) + kq).
std::vector<uint8_t> pack_a_tiles_k4(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kq_n = K / 64u;
    const uint32_t mt_n = N / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t mt = 0; mt < mt_n; ++mt) {
        for (uint32_t kq = 0; kq < kq_n; ++kq) {
            uint8_t* blk = out.data() + static_cast<size_t>(mt * kq_n + kq) * 1024u;
            for (uint32_t m_in = 0; m_in < 16u; ++m_in) {
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t rw = 4u * m_in + g;
                    uint8_t* dst = blk + rw * 16u;
                    copy_tile_lane_4b(dst +  0u, w, N, mt, 4u * kq + 0u, m_in, g);
                    copy_tile_lane_4b(dst +  4u, w, N, mt, 4u * kq + 1u, m_in, g);
                    copy_tile_lane_4b(dst +  8u, w, N, mt, 4u * kq + 2u, m_in, g);
                    copy_tile_lane_4b(dst + 12u, w, N, mt, 4u * kq + 3u, m_in, g);
                }
            }
        }
    }
    return out;
}

// 3. A tiles paired across M by 2 and K by 2 (K == 32, N % 32 == 0): block mp at 1024*mp.
//    uvec4[rw] = {tile(2*mp, 0), tile(2*mp, 1), tile(2*mp+1, 0), tile(2*mp+1, 1)}[rw].
std::vector<uint8_t> pack_a_tiles_m2k2(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t mp_n = N / 32u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t mp = 0; mp < mp_n; ++mp) {
        uint8_t* blk = out.data() + static_cast<size_t>(mp) * 1024u;
        for (uint32_t m_in = 0; m_in < 16u; ++m_in) {
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t rw = 4u * m_in + g;
                uint8_t* dst = blk + rw * 16u;
                copy_tile_lane_4b(dst +  0u, w, N, 2u * mp + 0u, 0u, m_in, g);
                copy_tile_lane_4b(dst +  4u, w, N, 2u * mp + 0u, 1u, m_in, g);
                copy_tile_lane_4b(dst +  8u, w, N, 2u * mp + 1u, 0u, m_in, g);
                copy_tile_lane_4b(dst + 12u, w, N, 2u * mp + 1u, 1u, m_in, g);
            }
        }
    }
    return out;
}

// 4. A tiles paired across M by 2 (K % 16 == 0, N == 32; enc0 W_EWD for XF12/XF16):
//    block kt at 512*kt; uvec2[rw] = {tile(mt=0, kt), tile(mt=1, kt)}[rw].
std::vector<uint8_t> pack_a_tiles_m2(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kt_n = K / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t kt = 0; kt < kt_n; ++kt) {
        uint8_t* blk = out.data() + static_cast<size_t>(kt) * 512u;
        for (uint32_t m_in = 0; m_in < 16u; ++m_in) {
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t rw = 4u * m_in + g;
                uint8_t* dst = blk + rw * 8u;
                copy_tile_lane_4b(dst + 0u, w, N, 0u, kt, m_in, g);
                copy_tile_lane_4b(dst + 4u, w, N, 1u, kt, m_in, g);
            }
        }
    }
    return out;
}

// 5. T tiles (wvt) paired across K by 2, nt-major (K % 32 == 0, N == 32):
//    block (nt, kp) at 512*(nt*(K/32) + kp); uvec2[rw] = {T(2*kp, nt), T(2*kp+1, nt)}[rw].
std::vector<uint8_t> pack_t_tiles_k2(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kp_n = K / 32u;
    const uint32_t nt_n = N / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t nt = 0; nt < nt_n; ++nt) {
        for (uint32_t kp = 0; kp < kp_n; ++kp) {
            uint8_t* blk = out.data() + static_cast<size_t>(nt * kp_n + kp) * 512u;
            for (uint32_t n_in = 0; n_in < 16u; ++n_in) {
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t rw = 4u * n_in + g;
                    uint8_t* dst = blk + rw * 8u;
                    copy_tile_lane_4b(dst + 0u, w, N, nt, 2u * kp + 0u, n_in, g);
                    copy_tile_lane_4b(dst + 4u, w, N, nt, 2u * kp + 1u, n_in, g);
                }
            }
        }
    }
    return out;
}

// 6. T tiles (wvt) paired across K by 4, nt-major (K % 64 == 0, N == 32):
//    block (nt, kq) at 1024*(nt*(K/64) + kq); uvec4[rw] = {T(4*kq + 0..3, nt)}[rw].
std::vector<uint8_t> pack_t_tiles_k4(const std::vector<uint8_t>& w, uint32_t K, uint32_t N) {
    const uint32_t kq_n = K / 64u;
    const uint32_t nt_n = N / 16u;
    std::vector<uint8_t> out(static_cast<size_t>(K) * N);
    for (uint32_t nt = 0; nt < nt_n; ++nt) {
        for (uint32_t kq = 0; kq < kq_n; ++kq) {
            uint8_t* blk = out.data() + static_cast<size_t>(nt * kq_n + kq) * 1024u;
            for (uint32_t n_in = 0; n_in < 16u; ++n_in) {
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t rw = 4u * n_in + g;
                    uint8_t* dst = blk + rw * 16u;
                    copy_tile_lane_4b(dst +  0u, w, N, nt, 4u * kq + 0u, n_in, g);
                    copy_tile_lane_4b(dst +  4u, w, N, nt, 4u * kq + 1u, n_in, g);
                    copy_tile_lane_4b(dst +  8u, w, N, nt, 4u * kq + 2u, n_in, g);
                    copy_tile_lane_4b(dst + 12u, w, N, nt, 4u * kq + 3u, n_in, g);
                }
            }
        }
    }
    return out;
}

std::vector<uint32_t> make_inter(uint32_t n) {
    std::vector<uint32_t> p(n);
    for (uint32_t j = 0; j < n; ++j) p[j] = inter_slot_to_natural(j);
    return p;
}

// --- Deterministic lookup tables matching d4r engine/rr/enc1_pack.py & rr2_pack.py ---

const std::vector<uint16_t>& cubic_lut() {
    static const std::vector<uint16_t> kTable = [] {
        std::vector<uint16_t> t(65536u);
        constexpr double kScale = 0.017181396484375;
        constexpr double kLim   = 0.55615234375;
        constexpr double kLin   = 0.92724609375;
        constexpr double kBias  = 1.375;
        for (uint32_t h = 0; h < 65536u; ++h) {
            const double x = fp16_to_f64(static_cast<uint16_t>(h));
            const uint16_t mh = f64_to_fp16(x * kScale);
            double mf = fp16_to_f64(mh);
            if (std::isnan(mf)) mf = kLim;
            else mf = std::clamp(mf, -kLim, kLim);
            const uint16_t th = f64_to_fp16(mf * (-mf) + kLin);
            const double tf = fp16_to_f64(th);
            const uint16_t uh = f64_to_fp16(mf * tf + kBias);
            t[h] = static_cast<uint16_t>((static_cast<uint32_t>(uh) << 5u) & 0x7fe0u);
        }
        return t;
    }();
    return kTable;
}

// Matches enc1_pack.act_table() (exact byte parity with rr2_pack.py; unused by Wave64 ALU path).
// Note: rrmath.q8 maps FP16 NaN (including -inf * 0 in act(-inf)) to 0x7f; all finite entries
// are exact finite E4M3FN codes. Weight matrix encoders ALWAYS use f16_to_e4m3_satfinite().
const std::vector<uint8_t>& act_lut() {
    static const std::vector<uint8_t> kTable = [] {
        std::vector<uint8_t> t(65536u);
        for (uint32_t h = 0; h < 65536u; ++h) {
            const double xf = fp16_to_f64(static_cast<uint16_t>(h));
            if (std::isnan(xf)) {
                t[h] = 0x7fu;
                continue;
            }
            const double yf = std::clamp(xf, -2.0, 2.0);
            const double ay = std::fabs(yf);
            const double t1 = fp16_to_f64(f64_to_fp16(0.0810546875 * ay));
            const double t2 = fp16_to_f64(f64_to_fp16(0.412109375 - t1));
            const double t3 = fp16_to_f64(f64_to_fp16(yf * t2));
            const double g  = fp16_to_f64(f64_to_fp16(0.5 + t3));
            const uint16_t r = f64_to_fp16(xf * g);
            if ((r & 0x7fffu) > 0x7c00u) t[h] = 0x7fu;
            else t[h] = f16_to_e4m3_satfinite(r);
        }
        return t;
    }();
    return kTable;
}

const std::vector<uint16_t>& tanh_lut() {
    static const std::vector<uint16_t> kTable = [] {
        std::vector<uint16_t> t(65536u);
        for (uint32_t h = 0; h < 65536u; ++h) {
            const double x = fp16_to_f64(static_cast<uint16_t>(h));
            t[h] = std::isnan(x) ? static_cast<uint16_t>(0x7e00u) : f64_to_fp16(std::tanh(x));
        }
        return t;
    }();
    return kTable;
}

// --- Compile-time layout verification against all 16 generated rr2_stage_*.h headers ---

struct StageLayout {
    uint32_t bytes = 0;
    uint32_t w_w1 = 0, w_b1 = 0, w_b1_f = 0;
    uint32_t w_ewd0 = 0, w_ewd1 = 0, w_ebd0_f = 0, w_ewu0 = 0, w_ebu_f = 0;
    uint32_t w_we = 0, w_be = 0, w_be_f = 0;
    uint32_t w_wqk0 = 0, w_wqk1 = 0, w_wv0 = 0, w_wo0 = 0, w_bias0 = 0, w_bias0_f = 0;
    uint32_t w_bo = 0, w_bo_f = 0;
    uint32_t w_wd0 = 0, w_wd1 = 0, w_bd0_f = 0, w_wu0 = 0;
    uint32_t w_bu = 0, w_bu_f = 0;
    uint32_t w_wm = 0, w_bm = 0, w_bm_f = 0;
    uint32_t w_wh = 0, w_bh = 0, w_bh_f = 0;
    uint32_t w_tanh = 0, w_cubic = 0, w_act = 0;
    uint32_t w_wvt0 = 0, w_wvt1 = 0;
};

constexpr StageLayout compute_layout_constexpr(uint32_t c, uint32_t cl, uint32_t cm,
                                               uint32_t nh, uint32_t nb, uint32_t kind) {
    StageLayout L{};
    uint32_t cur = 0u;
    auto push = [&](uint32_t n) -> uint32_t {
        cur = align256(cur);
        const uint32_t off = cur;
        cur += n;
        return off;
    };
    if (kind == 1u) {
        L.w_w1   = push(128u * c);
        L.w_b1   = push(2u * c);
        L.w_b1_f = push(4u * c);
    }
    if (kind == 4u) {
        for (uint32_t b = 0; b < 2u; ++b) {
            const uint32_t wd = push(64u * 32u);
            (void)push(2u * 32u);
            const uint32_t bdf = push(4u * 32u);
            const uint32_t wu = push(32u * c);
            if (b == 0u) { L.w_ewd0 = wd; L.w_ebd0_f = bdf; L.w_ewu0 = wu; }
            else         { L.w_ewd1 = wd; }
        }
        (void)push(2u * c);
        L.w_ebu_f = push(4u * c);
    }
    if (kind == 2u) {
        L.w_we   = push(cl * 4u * c);
        L.w_be   = push(2u * 4u * c);
        L.w_be_f = push(4u * 4u * c);
    }
    for (uint32_t h = 0; h < nh; ++h) {
        const uint32_t qk = push(c * 32u);
        const uint32_t wv = push(c * 32u);
        const uint32_t wo = push(32u * c);
        const uint32_t bi = push(2u * 64u * 64u);
        const uint32_t bf = push(4u * 64u * 64u);
        if (h == 0u) {
            L.w_wqk0 = qk; L.w_wv0 = wv; L.w_wo0 = wo; L.w_bias0 = bi; L.w_bias0_f = bf;
        } else if (h == 1u) {
            L.w_wqk1 = qk;
        }
    }
    L.w_bo   = push(2u * c);
    L.w_bo_f = push(4u * c);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t wd = push(c * 32u);
        (void)push(2u * 32u);
        const uint32_t bdf = push(4u * 32u);
        const uint32_t wu = push(32u * c);
        if (b == 0u) { L.w_wd0 = wd; L.w_bd0_f = bdf; L.w_wu0 = wu; }
        else if (b == 1u) { L.w_wd1 = wd; }
    }
    L.w_bu   = push(2u * c);
    L.w_bu_f = push(4u * c);
    if (cm != 0u) {
        L.w_wm   = push(4u * c * cm);
        L.w_bm   = push(2u * cm);
        L.w_bm_f = push(4u * cm);
    }
    if (kind != 2u) {
        L.w_wh   = push(c * 16u);
        L.w_bh   = push(2u * 16u);
        L.w_bh_f = push(4u * 16u);
    }
    if (kind == 5u) L.w_tanh = push(2u * 65536u);
    L.w_cubic = push(2u * 65536u);
    L.w_act   = push(65536u);
    for (uint32_t h = 0; h < nh; ++h) {
        const uint32_t wvt = push(c * 32u);
        if (h == 0u) L.w_wvt0 = wvt;
        else if (h == 1u) L.w_wvt1 = wvt;
    }
    L.bytes = cur;
    return L;
}

constexpr StageLayout stage_layout(W64Stage s) {
    const auto& sp = stage_spec(s);
    return compute_layout_constexpr(sp.C, sp.CL, sp.CM, sp.NH, sp.NB, sp.KIND);
}

#define CHECK_STAGE_BASE(STG)                                                        \
    static_assert(stage_layout(STG).bytes    == STAGE_WEIGHT_BYTES);                 \
    static_assert(stage_layout(STG).w_wqk0   == W_WQK0);                             \
    static_assert(stage_layout(STG).w_wqk1   == W_WQK1);                             \
    static_assert(stage_layout(STG).w_wv0    == W_WV0);                              \
    static_assert(stage_layout(STG).w_wo0    == W_WO0);                              \
    static_assert(stage_layout(STG).w_bias0  == W_BIAS0);                            \
    static_assert(stage_layout(STG).w_bias0_f == W_BIAS0_F);                         \
    static_assert(stage_layout(STG).w_bo     == W_BO);                               \
    static_assert(stage_layout(STG).w_bo_f   == W_BO_F);                             \
    static_assert(stage_layout(STG).w_wd0    == W_WD0);                              \
    static_assert(stage_layout(STG).w_wd1    == W_WD1);                              \
    static_assert(stage_layout(STG).w_bd0_f  == W_BD0_F);                            \
    static_assert(stage_layout(STG).w_wu0    == W_WU0);                              \
    static_assert(stage_layout(STG).w_bu     == W_BU);                               \
    static_assert(stage_layout(STG).w_bu_f   == W_BU_F);                             \
    static_assert(stage_layout(STG).w_cubic  == W_CUBIC);                            \
    static_assert(stage_layout(STG).w_act    == W_ACT);                              \
    static_assert(stage_layout(STG).w_wvt0   == W_WVT0);                             \
    static_assert(stage_layout(STG).w_wvt1   == W_WVT1)

// Include and static_assert each generated stage header individually.
#include "../shaders/w64/stages/rr2_stage_enc0.h"
CHECK_STAGE_BASE(W64Stage::Enc0);
static_assert(stage_layout(W64Stage::Enc0).w_ewd0   == W_EWD0);
static_assert(stage_layout(W64Stage::Enc0).w_ewd1   == W_EWD1);
static_assert(stage_layout(W64Stage::Enc0).w_ebd0_f == W_EBD0_F);
static_assert(stage_layout(W64Stage::Enc0).w_ewu0   == W_EWU0);
static_assert(stage_layout(W64Stage::Enc0).w_ebu_f  == W_EBU_F);
static_assert(stage_layout(W64Stage::Enc0).w_wh     == W_WH);
static_assert(stage_layout(W64Stage::Enc0).w_bh_f   == W_BH_F);
static constexpr uint32_t kEnc0MergeWmOff  = W_ENC1_WM;
static constexpr uint32_t kEnc0MergeBmFOff = W_ENC1_BM_F;
static constexpr uint32_t kEnc0MergeBytes  = STAGE_WEIGHT_BYTES_MERGE;
static_assert(kEnc0MergeWmOff == align256(STAGE_WEIGHT_BYTES));
static_assert(kEnc0MergeBmFOff == align256(kEnc0MergeWmOff + 128u * 64u));
static_assert(kEnc0MergeBytes == kEnc0MergeBmFOff + 4u * 64u);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_enc1.h"
CHECK_STAGE_BASE(W64Stage::Enc1);
static_assert(stage_layout(W64Stage::Enc1).w_w1   == W_W1);
static_assert(stage_layout(W64Stage::Enc1).w_b1_f == W_B1_F);
static_assert(stage_layout(W64Stage::Enc1).w_wm   == W_WM);
static_assert(stage_layout(W64Stage::Enc1).w_bm_f == W_BM_F);
static_assert(stage_layout(W64Stage::Enc1).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Enc1).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_enc2.h"
CHECK_STAGE_BASE(W64Stage::Enc2);
static_assert(stage_layout(W64Stage::Enc2).w_wm   == W_WM);
static_assert(stage_layout(W64Stage::Enc2).w_bm_f == W_BM_F);
static_assert(stage_layout(W64Stage::Enc2).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Enc2).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_enc3.h"
CHECK_STAGE_BASE(W64Stage::Enc3);
static_assert(stage_layout(W64Stage::Enc3).w_wm   == W_WM);
static_assert(stage_layout(W64Stage::Enc3).w_bm_f == W_BM_F);
static_assert(stage_layout(W64Stage::Enc3).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Enc3).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_enc4.h"
CHECK_STAGE_BASE(W64Stage::Enc4);
static_assert(stage_layout(W64Stage::Enc4).w_wm   == W_WM);
static_assert(stage_layout(W64Stage::Enc4).w_bm_f == W_BM_F);
static_assert(stage_layout(W64Stage::Enc4).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Enc4).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_enc5.h"
CHECK_STAGE_BASE(W64Stage::Enc5);
static_assert(stage_layout(W64Stage::Enc5).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Enc5).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec4_0.h"
CHECK_STAGE_BASE(W64Stage::Dec4_0);
static_assert(stage_layout(W64Stage::Dec4_0).w_we   == W_WE);
static_assert(stage_layout(W64Stage::Dec4_0).w_be_f == W_BE_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec4_1.h"
CHECK_STAGE_BASE(W64Stage::Dec4_1);
static_assert(stage_layout(W64Stage::Dec4_1).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Dec4_1).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec3_0.h"
CHECK_STAGE_BASE(W64Stage::Dec3_0);
static_assert(stage_layout(W64Stage::Dec3_0).w_we   == W_WE);
static_assert(stage_layout(W64Stage::Dec3_0).w_be_f == W_BE_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec3_1.h"
CHECK_STAGE_BASE(W64Stage::Dec3_1);
static_assert(stage_layout(W64Stage::Dec3_1).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Dec3_1).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec2_0.h"
CHECK_STAGE_BASE(W64Stage::Dec2_0);
static_assert(stage_layout(W64Stage::Dec2_0).w_we   == W_WE);
static_assert(stage_layout(W64Stage::Dec2_0).w_be_f == W_BE_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec2_1.h"
CHECK_STAGE_BASE(W64Stage::Dec2_1);
static_assert(stage_layout(W64Stage::Dec2_1).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Dec2_1).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec1_0.h"
CHECK_STAGE_BASE(W64Stage::Dec1_0);
static_assert(stage_layout(W64Stage::Dec1_0).w_we   == W_WE);
static_assert(stage_layout(W64Stage::Dec1_0).w_be_f == W_BE_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec1_1.h"
CHECK_STAGE_BASE(W64Stage::Dec1_1);
static_assert(stage_layout(W64Stage::Dec1_1).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Dec1_1).w_bh_f == W_BH_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec0_0.h"
CHECK_STAGE_BASE(W64Stage::Dec0_0);
static_assert(stage_layout(W64Stage::Dec0_0).w_we   == W_WE);
static_assert(stage_layout(W64Stage::Dec0_0).w_be_f == W_BE_F);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#include "../shaders/w64/stages/rr2_stage_dec0_1.h"
CHECK_STAGE_BASE(W64Stage::Dec0_1);
static_assert(stage_layout(W64Stage::Dec0_1).w_wh   == W_WH);
static_assert(stage_layout(W64Stage::Dec0_1).w_bh_f == W_BH_F);
static_assert(stage_layout(W64Stage::Dec0_1).w_tanh == W_TANH);
#include "../shaders/w64/stages/rr2_stage_undef.h"

#undef CHECK_STAGE_BASE

// --- One-sided FP64 Jacobi SVD for C=32 QK16 rank-16 reduction ---
// Computes top-16 columns of U * S directly from M (32x32) without squaring condition number.
void qk16_svd_top16(const uint8_t* wqk_e4m3, std::vector<uint8_t>& out_k_i32) {
    constexpr uint32_t N = 32u;
    // Column-major storage: cols[j][i] = M(i, j).
    std::array<std::array<double, N>, N> cols{};
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            cols[j][i] = e4m3_to_f64(wqk_e4m3[i * N + j]);
        }
    }

    constexpr uint32_t kMaxSweeps = 64u;
    for (uint32_t sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double max_cos = 0.0;
        for (uint32_t p = 0; p < N; ++p) {
            for (uint32_t q = p + 1u; q < N; ++q) {
                double alpha = 0.0;
                double beta = 0.0;
                double gamma = 0.0;
                for (uint32_t i = 0; i < N; ++i) {
                    const double bp = cols[p][i];
                    const double bq = cols[q][i];
                    alpha += bp * bp;
                    beta  += bq * bq;
                    gamma += bp * bq;
                }
                if (alpha == 0.0 || beta == 0.0) continue;
                const double scale = std::sqrt(alpha) * std::sqrt(beta);
                const double cos_pq = std::fabs(gamma) / scale;
                if (cos_pq > max_cos) max_cos = cos_pq;
                if (cos_pq <= 1e-15) continue;

                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double t = (zeta >= 0.0 ? 1.0 : -1.0) /
                                 (std::fabs(zeta) + std::hypot(1.0, zeta));
                const double cs = 1.0 / std::hypot(1.0, t);
                const double sn = cs * t;

                for (uint32_t i = 0; i < N; ++i) {
                    const double bp = cols[p][i];
                    const double bq = cols[q][i];
                    cols[p][i] = cs * bp - sn * bq;
                    cols[q][i] = sn * bp + cs * bq;
                }
            }
        }
        if (max_cos <= 1e-14) break;
    }

    std::array<double, N> norms{};
    std::array<uint32_t, N> order{};
    for (uint32_t j = 0; j < N; ++j) {
        double s2 = 0.0;
        for (uint32_t i = 0; i < N; ++i) s2 += cols[j][i] * cols[j][i];
        norms[j] = std::sqrt(s2);
        order[j] = j;
    }
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return norms[a] > norms[b];
    });

    // Output is already in I32 column order: slot j (0..15) holds u_j * s_j, slots 16..31 are 0.
    out_k_i32.assign(N * N, 0u);
    for (uint32_t j = 0; j < 16u; ++j) {
        const auto& cvec = cols[order[j]];
        uint32_t max_i = 0u;
        double max_abs = -1.0;
        for (uint32_t i = 0; i < N; ++i) {
            const double av = std::fabs(cvec[i]);
            if (av > max_abs) { max_abs = av; max_i = i; }
        }
        const double sign = (cvec[max_i] < 0.0) ? -1.0 : 1.0;
        for (uint32_t i = 0; i < N; ++i) {
            out_k_i32[i * N + j] = f64_to_e4m3_satfinite(sign * cvec[i]);
        }
    }
}

// --- Minimal fail-closed foldfit readers (.bin and unpacked .npy) ---

uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8u)
         | (static_cast<uint32_t>(p[2]) << 16u)
         | (static_cast<uint32_t>(p[3]) << 24u);
}

uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

bool read_file_bytes(const std::filesystem::path& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open file: " + path.string();
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "cannot determine file size: " + path.string();
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "failed to read file: " + path.string();
        return false;
    }
    return true;
}

bool check_all_finite(const std::vector<float>& v, const std::string& label, std::string& err) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            err = "foldfit " + label + " contains non-finite value at index " + std::to_string(i);
            return false;
        }
    }
    return true;
}

bool load_foldfit_bin(const std::filesystem::path& path, uint32_t nh,
                      W64FoldFitStage& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(path, raw, err)) return false;
    constexpr size_t kHdr = 24u;
    if (raw.size() < kHdr) {
        err = "foldfit bin truncated: " + path.string();
        return false;
    }
    if (std::memcmp(raw.data(), "ONRFF01\0", 8u) != 0) {
        err = "foldfit bin bad magic: " + path.string();
        return false;
    }
    const uint32_t ver = read_le32(raw.data() + 8u);
    const uint32_t file_nh = read_le32(raw.data() + 12u);
    const uint32_t file_c = read_le32(raw.data() + 16u);
    const uint32_t file_r = read_le32(raw.data() + 20u);
    if (ver != 1u || file_nh != nh || file_c != 32u || file_r != 16u) {
        err = "foldfit bin header mismatch in " + path.string();
        return false;
    }
    const size_t n_qk = static_cast<size_t>(nh) * 32u * 16u;
    const size_t n_bias = static_cast<size_t>(nh) * 64u * 64u;
    const size_t n_bo = 32u;
    const size_t expect = kHdr + (n_qk + n_bias + n_bo) * 4u;
    if (raw.size() != expect) {
        err = "foldfit bin size mismatch in " + path.string();
        return false;
    }
    auto load_f32 = [&](size_t byte_off, size_t count, std::vector<float>& dst) {
        dst.resize(count);
        for (size_t i = 0; i < count; ++i) {
            dst[i] = std::bit_cast<float>(read_le32(raw.data() + byte_off + i * 4u));
        }
    };
    W64FoldFitStage tmp;
    load_f32(kHdr, n_qk, tmp.qk);
    load_f32(kHdr + n_qk * 4u, n_bias, tmp.bias);
    load_f32(kHdr + (n_qk + n_bias) * 4u, n_bo, tmp.bo);
    if (!check_all_finite(tmp.qk, path.string() + ":qk", err) ||
        !check_all_finite(tmp.bias, path.string() + ":bias", err) ||
        !check_all_finite(tmp.bo, path.string() + ":bo", err)) {
        return false;
    }
    out = std::move(tmp);
    return true;
}

bool parse_npy_floats(const std::filesystem::path& path,
                      const std::vector<uint32_t>& expect_shape,
                      std::vector<float>& out,
                      std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(path, raw, err)) return false;
    constexpr uint8_t kMagic[6] = {0x93u, 'N', 'U', 'M', 'P', 'Y'};
    if (raw.size() < 10u || std::memcmp(raw.data(), kMagic, 6u) != 0) {
        err = "bad .npy magic: " + path.string();
        return false;
    }
    const uint8_t maj = raw[6];
    const uint8_t min = raw[7];
    size_t hdr_len = 0u;
    size_t hdr_off = 0u;
    if (maj == 1u && min == 0u) {
        hdr_len = read_le16(raw.data() + 8u);
        hdr_off = 10u;
    } else if (maj == 2u && min == 0u) {
        if (raw.size() < 12u) {
            err = "truncated .npy v2 header: " + path.string();
            return false;
        }
        hdr_len = read_le32(raw.data() + 8u);
        hdr_off = 12u;
    } else {
        err = "unsupported .npy version in " + path.string();
        return false;
    }
    if (hdr_off + hdr_len > raw.size()) {
        err = "truncated .npy header body: " + path.string();
        return false;
    }
    const std::string hdr(reinterpret_cast<const char*>(raw.data() + hdr_off), hdr_len);

    // Expect C-order float32 ('<f4') or float64 ('<f8').
    bool is_f64 = false;
    if (hdr.find("'<f4'") != std::string::npos || hdr.find("\"<f4\"") != std::string::npos) {
        is_f64 = false;
    } else if (hdr.find("'<f8'") != std::string::npos || hdr.find("\"<f8\"") != std::string::npos) {
        is_f64 = true;
    } else {
        err = "unsupported .npy dtype (expected <f4 or <f8): " + path.string();
        return false;
    }
    if (hdr.find("fortran_order': False") == std::string::npos &&
        hdr.find("fortran_order\": false") == std::string::npos &&
        hdr.find("fortran_order':False") == std::string::npos) {
        err = "unsupported .npy fortran_order (expected False): " + path.string();
        return false;
    }

    const size_t shape_pos = hdr.find("'shape'");
    const size_t shape_pos2 = (shape_pos == std::string::npos) ? hdr.find("\"shape\"") : shape_pos;
    if (shape_pos2 == std::string::npos) {
        err = "missing .npy shape in " + path.string();
        return false;
    }
    const size_t lp = hdr.find('(', shape_pos2);
    const size_t rp = (lp == std::string::npos) ? std::string::npos : hdr.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) {
        err = "malformed .npy shape in " + path.string();
        return false;
    }
    std::vector<uint32_t> got_shape;
    std::string inner = hdr.substr(lp + 1u, rp - lp - 1u);
    size_t pos = 0u;
    while (pos < inner.size()) {
        while (pos < inner.size() && (inner[pos] == ' ' || inner[pos] == ',' || inner[pos] == '\t')) ++pos;
        if (pos >= inner.size()) break;
        size_t end = pos;
        while (end < inner.size() && inner[end] >= '0' && inner[end] <= '9') ++end;
        if (end == pos) {
            err = "invalid .npy shape token in " + path.string();
            return false;
        }
        unsigned long dim = 0ul;
        try {
            dim = std::stoul(inner.substr(pos, end - pos));
        } catch (const std::exception&) {
            err = "invalid or overflowing .npy shape dimension in " + path.string();
            return false;
        }
        if (dim > static_cast<unsigned long>(std::numeric_limits<uint32_t>::max())) {
            err = "overflowing .npy shape dimension in " + path.string();
            return false;
        }
        got_shape.push_back(static_cast<uint32_t>(dim));
        pos = end;
    }
    if (got_shape != expect_shape) {
        err = "unexpected .npy shape in " + path.string();
        return false;
    }

    size_t count = 1u;
    for (uint32_t d : expect_shape) count *= static_cast<size_t>(d);
    const size_t elem_bytes = is_f64 ? 8u : 4u;
    const size_t data_off = hdr_off + hdr_len;
    if (raw.size() - data_off != count * elem_bytes) {
        err = ".npy payload size mismatch in " + path.string();
        return false;
    }

    std::vector<float> tmp(count);
    for (size_t i = 0; i < count; ++i) {
        if (is_f64) {
            uint64_t bits = 0u;
            for (size_t b = 0; b < 8u; ++b) {
                bits |= static_cast<uint64_t>(raw[data_off + i * 8u + b]) << (8u * b);
            }
            tmp[i] = static_cast<float>(std::bit_cast<double>(bits));
        } else {
            tmp[i] = std::bit_cast<float>(read_le32(raw.data() + data_off + i * 4u));
        }
    }
    if (!check_all_finite(tmp, path.string(), err)) return false;
    out = std::move(tmp);
    return true;
}

bool load_foldfit_npy_triplet(const std::filesystem::path& p_qk,
                              const std::filesystem::path& p_bias,
                              const std::filesystem::path& p_bo,
                              uint32_t nh,
                              W64FoldFitStage& out,
                              std::string& err) {
    W64FoldFitStage tmp;
    if (!parse_npy_floats(p_qk, {nh, 32u, 16u}, tmp.qk, err)) return false;
    if (!parse_npy_floats(p_bias, {nh, 64u, 64u}, tmp.bias, err)) return false;
    if (!parse_npy_floats(p_bo, {32u}, tmp.bo, err)) return false;
    out = std::move(tmp);
    return true;
}

const StageWeights& select_stage_weights(const onr::Weights& w, W64Stage s) {
    const auto& sp = stage_spec(s);
    switch (s) {
        case W64Stage::Enc0:
        case W64Stage::Enc1:
        case W64Stage::Enc2:
        case W64Stage::Enc3:
        case W64Stage::Enc4:
        case W64Stage::Enc5:
            return w.enc[static_cast<size_t>(s)];
        case W64Stage::Dec4_0:
        case W64Stage::Dec3_0:
        case W64Stage::Dec2_0:
        case W64Stage::Dec1_0:
        case W64Stage::Dec0_0:
            return w.dec0[sp.LEVEL];
        case W64Stage::Dec4_1:
        case W64Stage::Dec3_1:
        case W64Stage::Dec2_1:
        case W64Stage::Dec1_1:
        case W64Stage::Dec0_1:
            return w.dec1[sp.LEVEL];
        default:
            return w.enc[0];
    }
}

bool check_size(size_t got, size_t want, const std::string& label, std::string& err) {
    if (got != want) {
        err = label + " size mismatch: got " + std::to_string(got) + ", expected " + std::to_string(want);
        return false;
    }
    return true;
}

}  // namespace

// --- Portable IEEE-754 binary16 <-> float32/float64 and E4M3FN conversions ---

double fp16_to_f64(uint16_t h) {
    const uint32_t s = (h >> 15u) & 1u;
    const uint32_t e = (h >> 10u) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    double v = 0.0;
    if (e == 0u) {
        v = std::ldexp(static_cast<double>(m), -24);
    } else if (e == 31u) {
        v = (m == 0u) ? std::numeric_limits<double>::infinity()
                      : std::numeric_limits<double>::quiet_NaN();
    } else {
        v = std::ldexp(static_cast<double>(1024u + m), static_cast<int>(e) - 25);
    }
    return s ? -v : v;
}

float fp16_to_f32(uint16_t h) {
    return static_cast<float>(fp16_to_f64(h));
}

uint16_t f64_to_fp16(double x) {
    if (std::isnan(x)) return 0x7e00u;
    const uint16_t sign = std::signbit(x) ? 0x8000u : 0x0000u;
    const double ax = std::fabs(x);
    if (ax >= 65520.0 || std::isinf(ax)) return static_cast<uint16_t>(sign | 0x7c00u);
    if (ax == 0.0) return sign;

    const uint64_t bits = std::bit_cast<uint64_t>(ax);
    const int exp64 = static_cast<int>((bits >> 52u) & 0x7ffu);
    const uint64_t frac64 = bits & ((1ull << 52u) - 1ull);
    const int e = exp64 - 1023;

    if (e < -25) return sign;
    if (e < -14) {
        // Subnormal binary16 (round-to-nearest-even).
        const uint64_t sig = (1ull << 52u) | frac64;
        const int shift = (-14 - e) + 42;  // [43, 53]
        const uint64_t rem = sig & ((1ull << shift) - 1ull);
        const uint64_t half = 1ull << (shift - 1);
        uint64_t q = sig >> shift;
        if (rem > half || (rem == half && (q & 1ull))) ++q;
        return static_cast<uint16_t>(sign | q);
    }

    int exp16 = e + 15;
    constexpr int kShift = 42;
    const uint64_t rem = frac64 & ((1ull << kShift) - 1ull);
    constexpr uint64_t kHalf = 1ull << (kShift - 1);
    uint64_t q = frac64 >> kShift;
    if (rem > kHalf || (rem == kHalf && (q & 1ull))) ++q;
    if (q == 1024ull) {
        q = 0ull;
        ++exp16;
    }
    if (exp16 >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp16) << 10u) | static_cast<uint32_t>(q));
}

uint16_t f32_to_fp16(float x) {
    return f64_to_fp16(static_cast<double>(x));
}

uint8_t f16_to_e4m3_satfinite(uint16_t h) {
    const uint32_t mag = h & 0x7fffu;
    const uint32_t sign = (h >> 8u) & 0x80u;
    if (mag > 0x7c00u) return 0x00u;  // satfinite: never emit E4M3 NaN (0x7f / 0xff)
    if (mag > 0x5f00u) return static_cast<uint8_t>(sign | 0x7eu);  // saturate to +-448
    if (mag >= 0x2400u) {
        const uint32_t normal = (mag - 0x2000u + 0x3fu + ((mag >> 7u) & 1u)) >> 7u;
        return static_cast<uint8_t>(sign | normal);
    }
    const uint32_t exponent = mag >> 10u;
    const uint32_t significand = (mag & 0x3ffu) | (exponent != 0u ? 0x400u : 0u);
    const uint32_t clamped_exp = (exponent < 1u) ? 1u : ((exponent > 8u) ? 8u : exponent);
    const uint32_t shift = 16u - clamped_exp;
    const uint32_t subnormal =
        (significand + (1u << (shift - 1u)) - 1u + ((significand >> shift) & 1u)) >> shift;
    return static_cast<uint8_t>(sign | subnormal);
}

uint8_t f64_to_e4m3_satfinite(double x) {
    return f16_to_e4m3_satfinite(f64_to_fp16(x));
}

double e4m3_to_f64(uint8_t code) {
    const uint32_t s = code >> 7u;
    const uint32_t e = (code >> 3u) & 15u;
    const uint32_t m = code & 7u;
    if (e == 15u && m == 7u) return 0.0;
    const double v = (e == 0u) ? (static_cast<double>(m) * (1.0 / 512.0))
                               : std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
    return s ? -v : v;
}

uint32_t expected_stage_weight_bytes(W64Stage stage, bool enc0_merge) {
    if (stage == W64Stage::Enc0 && enc0_merge) return kEnc0MergeBytes;
    return stage_layout(stage).bytes;
}

bool load_foldfit_dir(const std::string& dir,
                      std::array<std::optional<W64FoldFitStage>, kStageCount>& out,
                      std::string& err) {
    if (dir.empty()) {
        out.fill(std::nullopt);
        return true;
    }
    const std::filesystem::path root(dir);
    std::error_code ec;
    if (!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
        err = "foldfit directory does not exist: " + dir;
        return false;
    }

    std::array<std::optional<W64FoldFitStage>, kStageCount> tmp{};
    constexpr std::array<W64Stage, 3> kC32Stages = {
        W64Stage::Enc0, W64Stage::Dec0_0, W64Stage::Dec0_1
    };
    for (W64Stage s : kC32Stages) {
        const auto& sp = stage_spec(s);
        const std::string name(sp.name);
        const auto bin_path = root / (name + ".bin");
        const auto qk_path = root / (name + "_qk.npy");
        const auto bias_path = root / (name + "_bias.npy");
        const auto bo_path = root / (name + "_bo.npy");

        const bool has_bin = std::filesystem::exists(bin_path, ec);
        const bool has_qk = std::filesystem::exists(qk_path, ec);
        const bool has_bias = std::filesystem::exists(bias_path, ec);
        const bool has_bo = std::filesystem::exists(bo_path, ec);

        if (has_bin) {
            W64FoldFitStage st;
            if (!load_foldfit_bin(bin_path, sp.NH, st, err)) return false;
            tmp[static_cast<size_t>(s)] = std::move(st);
        } else if (has_qk || has_bias || has_bo) {
            if (!(has_qk && has_bias && has_bo)) {
                err = "incomplete foldfit .npy triplet for stage " + name + " in " + dir;
                return false;
            }
            W64FoldFitStage st;
            if (!load_foldfit_npy_triplet(qk_path, bias_path, bo_path, sp.NH, st, err)) return false;
            tmp[static_cast<size_t>(s)] = std::move(st);
        }
    }
    out = std::move(tmp);
    return true;
}

bool extract_w64_raw_stage(const onr::Weights& w, W64Stage stage,
                           W64RawStage& out, std::string& err) {
    const auto& sp = stage_spec(stage);
    const std::string name(sp.name);
    const StageWeights& st = select_stage_weights(w, stage);
    const uint32_t C = sp.C;
    const uint32_t CL = sp.CL;
    const uint32_t CM = sp.CM;
    const uint32_t NH = sp.NH;
    const uint32_t NB = sp.NB;
    const uint32_t X = NH * 32u;

    if (st.b.C != static_cast<int>(C) || st.b.X != static_cast<int>(X)) {
        err = name + ": unexpected StageWeights dimensions";
        return false;
    }
    if (!check_size(st.b.in_a.size(), static_cast<size_t>(X) * C, name + ".in_a", err) ||
        !check_size(st.b.in_b.size(), static_cast<size_t>(X) * C, name + ".in_b", err) ||
        !check_size(st.b.out.size(), static_cast<size_t>(C) * X, name + ".out", err) ||
        !check_size(st.b.out_b.size(), C, name + ".out_b", err) ||
        !check_size(st.b.fc1.size(), static_cast<size_t>(NB) * 32u * C, name + ".fc1", err) ||
        !check_size(st.b.fc1_b.size(), static_cast<size_t>(NB) * 32u, name + ".fc1_b", err) ||
        !check_size(st.b.fc2.size(), static_cast<size_t>(C) * NB * 32u, name + ".fc2", err) ||
        !check_size(st.b.fc2_b.size(), C, name + ".fc2_b", err) ||
        !check_size(st.b.bias.size(), static_cast<size_t>(NH) * 4096u, name + ".bias", err)) {
        return false;
    }

    const auto IC = make_inter(C);
    const auto I32 = make_inter(32u);
    W64RawStage raw{};

    // kind 1 (enc1): merge_in (enc0's merge_out) follows merge_out in enc[1].mrg_w / mrg_b.
    if (sp.KIND == 1u) {
        constexpr size_t kMrgOutW = 96u * 4u * 64u;
        constexpr size_t kMrgInW  = 64u * 128u;
        constexpr size_t kMrgOutB = 96u;
        constexpr size_t kMrgInB  = 64u;
        if (!check_size(st.mrg_w.size(), kMrgOutW + kMrgInW, "enc1.mrg_w", err) ||
            !check_size(st.mrg_b.size(), kMrgOutB + kMrgInB, "enc1.mrg_b", err)) {
            return false;
        }
        const auto I128 = make_inter(128u);
        raw.w1.resize(128u * C);
        for (uint32_t j = 0; j < 128u; ++j) {
            const uint32_t ki = I128[j];
            for (uint32_t n = 0; n < C; ++n) {
                raw.w1[j * C + n] = f16_to_e4m3_satfinite(st.mrg_w[kMrgOutW + static_cast<size_t>(n) * 128u + ki]);
            }
        }
        raw.b1.assign(st.mrg_b.begin() + static_cast<std::ptrdiff_t>(kMrgOutB), st.mrg_b.end());
    }

    // kind 4 (enc0): embedding MLP (unquantized FP16 in onr::Weights, quantized here to E4M3FN).
    if (sp.KIND == 4u) {
        if (!check_size(w.embed_w.size(), 64u * 64u + 32u * 64u, "embed_w", err) ||
            !check_size(w.embed_b.size(), 64u + 32u, "embed_b", err)) {
            return false;
        }
        const auto I64 = make_inter(64u);
        for (uint32_t b = 0; b < 2u; ++b) {
            raw.ewd[b].resize(64u * 32u);
            for (uint32_t j = 0; j < 64u; ++j) {
                const uint32_t ki = I64[j];
                for (uint32_t n = 0; n < 32u; ++n) {
                    const size_t src_idx = static_cast<size_t>(b * 32u + n) * 64u + ki;
                    raw.ewd[b][j * 32u + n] = f16_to_e4m3_satfinite(w.embed_w[src_idx]);
                }
            }
            raw.ebd[b].assign(w.embed_b.begin() + static_cast<std::ptrdiff_t>(b * 32u),
                              w.embed_b.begin() + static_cast<std::ptrdiff_t>((b + 1u) * 32u));
            raw.ewu[b].resize(32u * C);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t ki = I32[j];
                for (uint32_t n = 0; n < C; ++n) {
                    const size_t src_idx = 4096u + static_cast<size_t>(n) * 64u + b * 32u + ki;
                    raw.ewu[b][j * C + n] = f16_to_e4m3_satfinite(w.embed_w[src_idx]);
                }
            }
        }
        raw.ebu.assign(w.embed_b.begin() + 64, w.embed_b.end());
    }

    // kind 2 (decN_0): 2x2 expansion Linear(CL, 4*C) + bias.
    if (sp.KIND == 2u) {
        if (!check_size(st.up_w.size(), static_cast<size_t>(4u * C) * CL, name + ".up_w", err) ||
            !check_size(st.up_b.size(), static_cast<size_t>(4u * C), name + ".up_b", err)) {
            return false;
        }
        const auto ICL = make_inter(CL);
        raw.we.resize(static_cast<size_t>(CL) * 4u * C);
        for (uint32_t j = 0; j < CL; ++j) {
            const uint32_t ki = ICL[j];
            for (uint32_t n = 0; n < 4u * C; ++n) {
                raw.we[static_cast<size_t>(j) * (4u * C) + n] =
                    f16_to_e4m3_satfinite(st.up_w[static_cast<size_t>(n) * CL + ki]);
            }
        }
        raw.be = st.up_b;
    }

    // Attention tensors (per head).
    raw.wqk.resize(NH);
    raw.wv.resize(NH);
    raw.wo.resize(NH);
    raw.bias.resize(NH);
    for (uint32_t h = 0; h < NH; ++h) {
        raw.wqk[h].resize(static_cast<size_t>(C) * 32u);
        raw.wv[h].resize(static_cast<size_t>(C) * 32u);
        raw.wo[h].resize(static_cast<size_t>(32u) * C);
        for (uint32_t j = 0; j < C; ++j) {
            const uint32_t ki = IC[j];
            for (uint32_t n = 0; n < 32u; ++n) {
                const size_t idx = static_cast<size_t>(h * 32u + n) * C + ki;
                raw.wqk[h][j * 32u + n] = f16_to_e4m3_satfinite(st.b.in_a[idx]);
                raw.wv[h][j * 32u + n]  = f16_to_e4m3_satfinite(st.b.in_b[idx]);
            }
        }
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t ki = I32[j];
            for (uint32_t n = 0; n < C; ++n) {
                const size_t idx = static_cast<size_t>(n) * X + h * 32u + ki;
                raw.wo[h][j * C + n] = f16_to_e4m3_satfinite(st.b.out[idx]);
            }
        }
        raw.bias[h].assign(st.b.bias.begin() + static_cast<std::ptrdiff_t>(h * 4096u),
                           st.b.bias.begin() + static_cast<std::ptrdiff_t>((h + 1u) * 4096u));
    }
    raw.bo = st.b.out_b;

    // MLP tensors (per branch).
    raw.wd.resize(NB);
    raw.bd.resize(NB);
    raw.wu.resize(NB);
    for (uint32_t b = 0; b < NB; ++b) {
        raw.wd[b].resize(static_cast<size_t>(C) * 32u);
        raw.wu[b].resize(static_cast<size_t>(32u) * C);
        for (uint32_t j = 0; j < C; ++j) {
            const uint32_t ki = IC[j];
            for (uint32_t n = 0; n < 32u; ++n) {
                raw.wd[b][j * 32u + n] =
                    f16_to_e4m3_satfinite(st.b.fc1[static_cast<size_t>(b * 32u + n) * C + ki]);
            }
        }
        raw.bd[b].assign(st.b.fc1_b.begin() + static_cast<std::ptrdiff_t>(b * 32u),
                         st.b.fc1_b.begin() + static_cast<std::ptrdiff_t>((b + 1u) * 32u));
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t ki = I32[j];
            for (uint32_t n = 0; n < C; ++n) {
                raw.wu[b][j * C + n] =
                    f16_to_e4m3_satfinite(st.b.fc2[static_cast<size_t>(n) * (NB * 32u) + b * 32u + ki]);
            }
        }
    }
    raw.bu = st.b.fc2_b;

    // merge_out (CM > 0: enc1..enc4).
    if (CM != 0u) {
        if (st.mrg_w.size() < static_cast<size_t>(CM) * 4u * C || st.mrg_b.size() < CM) {
            err = name + ": mrg_w/mrg_b too small for merge_out";
            return false;
        }
        const auto I4C = make_inter(4u * C);
        raw.wm.resize(static_cast<size_t>(4u * C) * CM);
        for (uint32_t j = 0; j < 4u * C; ++j) {
            const uint32_t ki = I4C[j];
            for (uint32_t n = 0; n < CM; ++n) {
                raw.wm[static_cast<size_t>(j) * CM + n] =
                    f16_to_e4m3_satfinite(st.mrg_w[static_cast<size_t>(n) * (4u * C) + ki]);
            }
        }
        raw.bm.assign(st.mrg_b.begin(), st.mrg_b.begin() + static_cast<std::ptrdiff_t>(CM));
    }

    // Guide head (kind != 2). For dec0_1 (kind == 5), onr::Weights leaves dfn_w/dfn_b empty
    // and the shader never reads W_WH / W_BH / W_BH_F; keep zero-filled slots for offset parity.
    if (sp.KIND != 2u) {
        if (sp.KIND == 5u) {
            raw.wh.assign(static_cast<size_t>(C) * 16u, 0u);
            raw.bh.assign(16u, 0u);
        } else {
            if (!check_size(st.dfn_w.size(), static_cast<size_t>(16u) * C, name + ".dfn_w", err) ||
                !check_size(st.dfn_b.size(), 16u, name + ".dfn_b", err)) {
                return false;
            }
            raw.wh.resize(static_cast<size_t>(C) * 16u);
            for (uint32_t j = 0; j < C; ++j) {
                const uint32_t ki = IC[j];
                for (uint32_t n = 0; n < 16u; ++n) {
                    raw.wh[j * 16u + n] = f16_to_e4m3_satfinite(st.dfn_w[static_cast<size_t>(n) * C + ki]);
                }
            }
            raw.bh = st.dfn_b;
        }
    }

    out = std::move(raw);
    return true;
}

bool pack_w64_raw_stage(W64Stage stage,
                        const W64RawStage& raw,
                        const W64PackOptions& opts,
                        const W64FoldFitStage* foldfit,
                        const W64RawStage* enc1_for_merge,
                        W64StageBlob& out,
                        std::string& err) {
    const auto& sp = stage_spec(stage);
    const std::string name(sp.name);
    const uint32_t C = sp.C;
    const uint32_t CL = sp.CL;
    const uint32_t CM = sp.CM;
    const uint32_t NH = sp.NH;
    const uint32_t NB = sp.NB;
    const bool is_c32 = (C == 32u);
    const uint8_t stage_bit = (stage == W64Stage::Enc0) ? 1u
                            : (stage == W64Stage::Dec0_0) ? 2u
                            : (stage == W64Stage::Dec0_1) ? 4u
                            : 0u;
    const bool eff_qk16 = is_c32 && (((opts.qk16_c32_mask & stage_bit) != 0u) || opts.fold_c32);
    const bool eff_vo   = is_c32 && (((opts.vo_fold_c32_mask & stage_bit) != 0u) || opts.fold_c32);
    const bool use_foldfit = (foldfit != nullptr) && is_c32;
    const bool use_qk16_svd = (!use_foldfit) && eff_qk16;
    const bool use_vo_fold = eff_vo;

    if (raw.wqk.size() != NH || raw.wv.size() != NH || raw.wo.size() != NH || raw.bias.size() != NH ||
        raw.wd.size() != NB || raw.bd.size() != NB || raw.wu.size() != NB) {
        err = name + ": raw head/branch vector count mismatch";
        return false;
    }

    const auto I32 = make_inter(32u);
    const auto I64 = make_inter(64u);
    const auto IC = make_inter(C);

    // Prepare mutable per-head wqk / bias / bo if foldfit or QK16 applies.
    std::vector<std::vector<uint8_t>> wqk_slot(NH);   // [C][32] already column-permuted by I32
    std::vector<std::vector<uint16_t>> bias_src(NH);  // [64][64] natural [key][query]
    std::vector<uint16_t> bo_src;

    if (use_foldfit) {
        if (!check_size(foldfit->qk.size(), static_cast<size_t>(NH) * 32u * 16u, name + ".foldfit.qk", err) ||
            !check_size(foldfit->bias.size(), static_cast<size_t>(NH) * 64u * 64u, name + ".foldfit.bias", err) ||
            !check_size(foldfit->bo.size(), 32u, name + ".foldfit.bo", err)) {
            return false;
        }
        for (uint32_t h = 0; h < NH; ++h) {
            wqk_slot[h].assign(32u * 32u, 0u);
            for (uint32_t i = 0; i < 32u; ++i) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    const float val = foldfit->qk[(static_cast<size_t>(h) * 32u + i) * 16u + j];
                    if (!std::isfinite(val)) {
                        err = name + ": non-finite foldfit qk value";
                        return false;
                    }
                    wqk_slot[h][i * 32u + j] = f64_to_e4m3_satfinite(static_cast<double>(val));
                }
            }
            bias_src[h].resize(4096u);
            for (uint32_t i = 0; i < 4096u; ++i) {
                const float val = foldfit->bias[static_cast<size_t>(h) * 4096u + i];
                if (!std::isfinite(val) || std::fabs(static_cast<double>(val)) >= 65520.0) {
                    err = name + ": foldfit bias value overflows FP16 or is non-finite";
                    return false;
                }
                bias_src[h][i] = f32_to_fp16(val);
            }
        }
        bo_src.resize(32u);
        for (uint32_t i = 0; i < 32u; ++i) {
            const float val = foldfit->bo[i];
            if (!std::isfinite(val) || std::fabs(static_cast<double>(val)) >= 65520.0) {
                err = name + ": foldfit bo value overflows FP16 or is non-finite";
                return false;
            }
            bo_src[i] = f32_to_fp16(val);
        }
    } else {
        for (uint32_t h = 0; h < NH; ++h) {
            if (!check_size(raw.wqk[h].size(), static_cast<size_t>(C) * 32u, name + ".wqk", err) ||
                !check_size(raw.bias[h].size(), 4096u, name + ".bias", err)) {
                return false;
            }
            if (use_qk16_svd) {
                qk16_svd_top16(raw.wqk[h].data(), wqk_slot[h]);
            } else {
                wqk_slot[h] = permute_cols_u8(raw.wqk[h].data(), C, 32u, I32);
            }
            bias_src[h] = raw.bias[h];
        }
        if (!check_size(raw.bo.size(), C, name + ".bo", err)) return false;
        bo_src = raw.bo;
    }

    // Build WV matrices (folded WV @ WO on C=32 when VO fold is enabled).
    std::vector<std::vector<uint8_t>> wv_slot(NH);
    for (uint32_t h = 0; h < NH; ++h) {
        if (!check_size(raw.wv[h].size(), static_cast<size_t>(C) * 32u, name + ".wv", err) ||
            !check_size(raw.wo[h].size(), static_cast<size_t>(32u) * C, name + ".wo", err)) {
            return false;
        }
        if (use_vo_fold) {
            // wv[:, I32] @ wo -> [32][32], then permute columns by IC (== I32).
            std::vector<uint8_t> wvo_nat(32u * 32u);
            for (uint32_t r = 0; r < 32u; ++r) {
                for (uint32_t c = 0; c < 32u; ++c) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        acc += e4m3_to_f64(raw.wv[h][r * 32u + I32[k]]) *
                               e4m3_to_f64(raw.wo[h][k * 32u + c]);
                    }
                    wvo_nat[r * 32u + c] = f64_to_e4m3_satfinite(acc);
                }
            }
            wv_slot[h] = permute_cols_u8(wvo_nat.data(), 32u, 32u, IC);
        } else {
            wv_slot[h] = permute_cols_u8(raw.wv[h].data(), C, 32u, I32);
        }
    }

    // Emit entries in EXACT d4r rr2_pack.py order (each *_f immediately after its H entry).
    std::vector<uint8_t> blob;
    blob.reserve(expected_stage_weight_bytes(stage, opts.enc0_merge && stage == W64Stage::Enc0));

    auto emit_h_and_f = [&](const std::vector<uint16_t>& h) {
        append_u16(blob, h);
        append_f32(blob, fp16_vec_to_f32(h));
    };

    const bool paired = opts.paired_weights;

    if (sp.KIND == 1u) {
        if (!check_size(raw.w1.size(), static_cast<size_t>(128u) * C, name + ".w1", err) ||
            !check_size(raw.b1.size(), C, name + ".b1", err)) {
            return false;
        }
        const auto w1p = permute_cols_u8(raw.w1.data(), 128u, C, IC);
        const auto w1t = paired ? pack_a_tiles_k4(w1p, 128u, C) : pack_a_tiles(w1p, 128u, C);
        append_bytes(blob, w1t.data(), w1t.size());
        emit_h_and_f(permute_vec_u16(raw.b1.data(), IC));
    }

    if (sp.KIND == 4u) {
        std::array<std::vector<uint8_t>, 2> ewd_src = raw.ewd;
        for (uint32_t b = 0; b < 2u; ++b) {
            if (!check_size(ewd_src[b].size(), 64u * 32u, name + ".ewd", err) ||
                !check_size(raw.ebd[b].size(), 32u, name + ".ebd", err) ||
                !check_size(raw.ewu[b].size(), static_cast<size_t>(32u) * C, name + ".ewu", err)) {
                return false;
            }
            if (opts.xf12) {
                // Matches rr2_pack.py D4R_RR2_XF12=1: move slots 48+4t+j into 34+4t+j, zero 48..63.
                std::vector<uint8_t> src = ewd_src[b];
                for (uint32_t t = 0; t < 4u; ++t) {
                    for (uint32_t j = 0; j < 2u; ++j) {
                        const uint32_t dst_row = 34u + 4u * t + j;
                        const uint32_t dead_row = 50u + 4u * t + j;
                        const uint32_t src_row = 48u + 4u * t + j;
                        for (uint32_t col = 0; col < 32u; ++col) {
                            if (e4m3_to_f64(ewd_src[b][dst_row * 32u + col]) != 0.0 ||
                                e4m3_to_f64(ewd_src[b][dead_row * 32u + col]) != 0.0) {
                                err = "XF12: enc0 embedding slot has nonzero weights";
                                return false;
                            }
                            src[dst_row * 32u + col] = ewd_src[b][src_row * 32u + col];
                        }
                    }
                }
                for (uint32_t r = 48u; r < 64u; ++r) {
                    std::memcpy(src.data() + r * 32u, ewd_src[b].data() + 34u * 32u, 32u);
                }
                ewd_src[b] = std::move(src);
            }
        }
        if (!check_size(raw.ebu.size(), C, name + ".ebu", err)) return false;
        for (uint32_t b = 0; b < 2u; ++b) {
            const auto ewdp = permute_cols_u8(ewd_src[b].data(), 64u, 32u, I32);
            const auto ewdt = paired ? pack_a_tiles_m2(ewdp, 64u, 32u) : pack_a_tiles(ewdp, 64u, 32u);
            append_bytes(blob, ewdt.data(), ewdt.size());
            emit_h_and_f(permute_vec_u16(raw.ebd[b].data(), I32));
            const auto ewup = permute_cols_u8(raw.ewu[b].data(), 32u, C, IC);
            const auto ewut = paired ? pack_a_tiles_m2k2(ewup, 32u, C) : pack_a_tiles(ewup, 32u, C);
            append_bytes(blob, ewut.data(), ewut.size());
        }
        emit_h_and_f(permute_vec_u16(raw.ebu.data(), IC));
    }

    if (sp.KIND == 2u) {
        if (!check_size(raw.we.size(), static_cast<size_t>(CL) * 4u * C, name + ".we", err) ||
            !check_size(raw.be.size(), static_cast<size_t>(4u * C), name + ".be", err)) {
            return false;
        }
        std::vector<uint32_t> I4C(4u * C);
        for (uint32_t j = 0; j < 4u * C; ++j) I4C[j] = C * (j / C) + IC[j % C];
        const auto wep = permute_cols_u8(raw.we.data(), CL, 4u * C, I4C);
        const auto wet = !paired ? pack_a_tiles(wep, CL, 4u * C)
                                 : ((CL % 64u == 0u) ? pack_a_tiles_k4(wep, CL, 4u * C)
                                                     : pack_a_tiles_k2(wep, CL, 4u * C));
        append_bytes(blob, wet.data(), wet.size());
        emit_h_and_f(permute_vec_u16(raw.be.data(), I4C));
    }

    for (uint32_t h = 0; h < NH; ++h) {
        const auto wqkt = !paired ? pack_a_tiles(wqk_slot[h], C, 32u)
                                  : ((C % 64u == 0u) ? pack_a_tiles_k4(wqk_slot[h], C, 32u)
                                                     : pack_a_tiles_k2(wqk_slot[h], C, 32u));
        append_bytes(blob, wqkt.data(), wqkt.size());
        // W_WV* is unused by Wave64 kernels; keep legacy B-tile layout for offset parity.
        const auto wvt = pack_b_tiles(wv_slot[h], C, 32u);
        append_bytes(blob, wvt.data(), wvt.size());
        const auto wop = permute_cols_u8(raw.wo[h].data(), 32u, C, IC);
        const auto wot = !paired ? pack_a_tiles(wop, 32u, C)
                                 : ((C <= 96u) ? pack_a_tiles_m2k2(wop, 32u, C)
                                               : pack_a_tiles_k2(wop, 32u, C));
        append_bytes(blob, wot.data(), wot.size());

        std::vector<uint16_t> bias_kq(64u * 64u);
        for (uint32_t ks = 0; ks < 64u; ++ks) {
            for (uint32_t qs = 0; qs < 64u; ++qs) {
                bias_kq[ks * 64u + qs] = bias_src[h][I64[ks] * 64u + I64[qs]];
            }
        }
        append_u16(blob, bias_kq);
        append_f32(blob, pack_bias_f32(bias_kq));
    }

    emit_h_and_f(permute_vec_u16(bo_src.data(), IC));

    for (uint32_t b = 0; b < NB; ++b) {
        if (!check_size(raw.wd[b].size(), static_cast<size_t>(C) * 32u, name + ".wd", err) ||
            !check_size(raw.bd[b].size(), 32u, name + ".bd", err) ||
            !check_size(raw.wu[b].size(), static_cast<size_t>(32u) * C, name + ".wu", err)) {
            return false;
        }
        const auto wdp = permute_cols_u8(raw.wd[b].data(), C, 32u, I32);
        const auto wdt = !paired ? pack_a_tiles(wdp, C, 32u)
                                 : ((C == 32u) ? pack_a_tiles_m2k2(wdp, C, 32u)
                                               : ((C % 64u == 0u) ? pack_a_tiles_k4(wdp, C, 32u)
                                                                  : pack_a_tiles_k2(wdp, C, 32u)));
        append_bytes(blob, wdt.data(), wdt.size());
        emit_h_and_f(permute_vec_u16(raw.bd[b].data(), I32));
        const auto wup = permute_cols_u8(raw.wu[b].data(), 32u, C, IC);
        const auto wut = !paired ? pack_a_tiles(wup, 32u, C)
                                 : ((C <= 96u) ? pack_a_tiles_m2k2(wup, 32u, C)
                                               : pack_a_tiles_k2(wup, 32u, C));
        append_bytes(blob, wut.data(), wut.size());
    }

    if (!check_size(raw.bu.size(), C, name + ".bu", err)) return false;
    emit_h_and_f(permute_vec_u16(raw.bu.data(), IC));

    if (CM != 0u) {
        if (!check_size(raw.wm.size(), static_cast<size_t>(4u * C) * CM, name + ".wm", err) ||
            !check_size(raw.bm.size(), CM, name + ".bm", err)) {
            return false;
        }
        const auto ICM = make_inter(CM);
        const auto wmp = permute_cols_u8(raw.wm.data(), 4u * C, CM, ICM);
        const auto wmt = paired ? pack_a_tiles_k4(wmp, 4u * C, CM) : pack_a_tiles(wmp, 4u * C, CM);
        append_bytes(blob, wmt.data(), wmt.size());
        emit_h_and_f(permute_vec_u16(raw.bm.data(), ICM));
    }

    if (sp.KIND != 2u) {
        if (!check_size(raw.wh.size(), static_cast<size_t>(C) * 16u, name + ".wh", err) ||
            !check_size(raw.bh.size(), 16u, name + ".bh", err)) {
            return false;
        }
        const auto wht = !paired ? pack_a_tiles(raw.wh, C, 16u)
                                 : ((C % 64u == 0u) ? pack_a_tiles_k4(raw.wh, C, 16u)
                                                    : pack_a_tiles_k2(raw.wh, C, 16u));
        append_bytes(blob, wht.data(), wht.size());
        emit_h_and_f(raw.bh);
    }

    if (sp.KIND == 5u) {
        append_u16(blob, tanh_lut());
    }
    append_u16(blob, cubic_lut());
    const auto& act = act_lut();
    append_bytes(blob, act.data(), act.size());

    // D4R_RR_WAVE64=1: transposed 16x16 value tiles appended after act.
    for (uint32_t h = 0; h < NH; ++h) {
        const auto wvtt = !paired ? pack_t_tiles(wv_slot[h], C, 32u)
                                  : ((C % 64u == 0u) ? pack_t_tiles_k4(wv_slot[h], C, 32u)
                                                     : pack_t_tiles_k2(wv_slot[h], C, 32u));
        append_bytes(blob, wvtt.data(), wvtt.size());
    }

    if (blob.size() != stage_layout(stage).bytes) {
        err = name + ": internal packed size mismatch";
        return false;
    }

    bool merged = false;
    if (stage == W64Stage::Enc0 && opts.enc0_merge) {
        if (enc1_for_merge == nullptr) {
            err = "enc0_merge requires enc1 raw weights";
            return false;
        }
        if (!check_size(enc1_for_merge->w1.size(), 128u * 64u, "enc1.w1", err) ||
            !check_size(enc1_for_merge->b1.size(), 64u, "enc1.b1", err)) {
            return false;
        }
        const auto I64_enc1 = make_inter(64u);
        const auto w1p = permute_cols_u8(enc1_for_merge->w1.data(), 128u, 64u, I64_enc1);
        const auto w1t = paired ? pack_a_tiles_k4(w1p, 128u, 64u) : pack_a_tiles(w1p, 128u, 64u);
        const auto b1p = permute_vec_u16(enc1_for_merge->b1.data(), I64_enc1);
        pad_to_256(blob);
        if (blob.size() != kEnc0MergeWmOff) {
            err = "enc0_merge W_ENC1_WM offset mismatch";
            return false;
        }
        blob.insert(blob.end(), w1t.begin(), w1t.end());
        pad_to_256(blob);
        if (blob.size() != kEnc0MergeBmFOff) {
            err = "enc0_merge W_ENC1_BM_F offset mismatch";
            return false;
        }
        append_f32(blob, fp16_vec_to_f32(b1p));
        if (blob.size() != kEnc0MergeBytes) {
            err = "enc0_merge total byte size mismatch";
            return false;
        }
        merged = true;
    }

    out.bytes = std::move(blob);
    out.has_qk16 = use_foldfit || use_qk16_svd;
    out.has_vo_fold = use_vo_fold;
    out.folded = use_foldfit || use_qk16_svd || use_vo_fold;
    out.has_foldfit = use_foldfit;
    out.has_enc0_merge = merged;
    out.paired = paired;
    return true;
}

bool pack_w64_weights(const onr::Weights& w,
                      const W64PackOptions& opts,
                      W64PackedWeights& out,
                      std::string& err) {
    std::array<std::optional<W64FoldFitStage>, kStageCount> foldfit{};
    if (!opts.foldfit_dir.empty()) {
        if (!load_foldfit_dir(opts.foldfit_dir, foldfit, err)) return false;
    }

    std::array<W64RawStage, kStageCount> raw{};
    for (uint32_t i = 0; i < kStageCount; ++i) {
        if (!extract_w64_raw_stage(w, static_cast<W64Stage>(i), raw[i], err)) return false;
    }

    W64PackedWeights tmp{};
    tmp.head_k_scale = w.head_k_scale;
    tmp.head_k_tanh = w.head_k_tanh;

    for (uint32_t i = 0; i < kStageCount; ++i) {
        const auto s = static_cast<W64Stage>(i);
        const StageWeights& st = select_stage_weights(w, s);
        tmp.s0[i] = fp16_to_f32(st.s_dfn);
        tmp.s1[i] = fp16_to_f32(static_cast<uint16_t>(st.b.ls & 0xffffu));
        tmp.s2[i] = fp16_to_f32(static_cast<uint16_t>(st.b.ls >> 16u));
        tmp.s3[i] = fp16_to_f32(st.s98);

        const W64FoldFitStage* ff = foldfit[i].has_value() ? &(*foldfit[i]) : nullptr;
        const W64RawStage* enc1 = (s == W64Stage::Enc0 && opts.enc0_merge)
                                      ? &raw[static_cast<size_t>(W64Stage::Enc1)]
                                      : nullptr;
        if (!pack_w64_raw_stage(s, raw[i], opts, ff, enc1, tmp.stages[i], err)) return false;
    }

    out = std::move(tmp);
    return true;
}

}  // namespace w64
}  // namespace onr
