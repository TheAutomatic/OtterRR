// SPDX-License-Identifier: MIT
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "opennr_rr/engine.hpp"
#include "w64_engine.hpp"
#ifdef OPENRR_DEV_SAFETENSORS
#include "v2_safetensors.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace onr {

namespace {

constexpr uint32_t kBlockBytes = 1088;

uint32_t bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

// 4x4 row-major products and inverse (row vectors: v' = v M)
void mul(const double* a, const double* b, double* r) {
    double t[16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
            t[i * 4 + j] = s;
        }
    memcpy(r, t, sizeof t);
}

bool invert(const double* m, double* r) {
    double a[4][8];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) a[i][j] = j < 4 ? m[i * 4 + j] : (j - 4 == i ? 1.0 : 0.0);
    for (int c = 0; c < 4; ++c) {
        int p = c;
        for (int i = c + 1; i < 4; ++i)
            if (std::fabs(a[i][c]) > std::fabs(a[p][c])) p = i;
        if (std::fabs(a[p][c]) < 1e-30) return false;
        if (p != c)
            for (int j = 0; j < 8; ++j) std::swap(a[p][j], a[c][j]);
        double d = a[c][c];
        for (int j = 0; j < 8; ++j) a[c][j] /= d;
        for (int i = 0; i < 4; ++i)
            if (i != c) {
                double f = a[i][c];
                for (int j = 0; j < 8; ++j) a[i][j] -= f * a[c][j];
            }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = a[i][j + 4];
    return true;
}

void to_d(const float* f, double* d) {
    for (int i = 0; i < 16; ++i) d[i] = f[i];
}

bool zero_matrix(const float* m) {
    for (int i = 0; i < 16; ++i)
        if (m[i] != 0) return false;
    return true;
}

// bicubic phase table of rr2_post (FASE3C section 7): Catmull-Rom least squares with the middle tap's offset
// quantised to 8 bits
std::vector<float> bicubic_table() {
    std::vector<float> t(513 * 4);
    for (int k = 0; k <= 512; ++k) {
        double f = k / 512.0;
        double c0 = f * (-0.5 + f * (1 - f / 2)), c1 = 1 + f * f * (-2.5 + 1.5 * f), c2 = f * (0.5 + f * (2 - 1.5 * f)),
               c3 = f * f * (-0.5 + f / 2);
        // oi = floor(256 c2 / (c1 + c2) + 1/2) in exact rationals: c1 + c2 > 0 and the products are exact in fp64
        int oi = int(std::floor(c2 / (c1 + c2) * 256 + 0.5));
        double r[4];
        if (k == 512) r[0] = 0, r[1] = 1, r[2] = 0, r[3] = 1;
        else if (oi == 0 || oi == 256) r[0] = 0, r[1] = 1, r[2] = 0, r[3] = std::min(oi, 255) / 256.0;
        else {
            double o = oi / 256.0, q = (1 - o) * (1 - o) + o * o, p = c1 * (1 - o) + c2 * o;
            double lam = (c1 + c2 - p / q) / (2 + 1 / q);
            r[0] = c0 + lam, r[1] = (lam + p) / q, r[2] = c3 + lam, r[3] = o;
        }
        for (int i = 0; i < 4; ++i) t[k * 4 + i] = float(r[i]);
    }
    return t;
}

// f32 texel values as the reference reads them: unorm10, snorm8 by byte, unorm8
std::vector<float> value_tables() {
    std::vector<float> t(1536);
    for (int i = 0; i < 1024; ++i) t[i] = float(i) / 1023.0f;
    for (int i = 0; i < 256; ++i) t[1024 + i] = std::max(float(int8_t(uint8_t(i))) / 127.0f, -1.0f);
    for (int i = 0; i < 256; ++i) t[1280 + i] = float(i) / 255.0f;
    return t;
}

I2 half_up(I2 s) { return {(s.x + 1) / 2, (s.y + 1) / 2}; }
I2 shr(I2 s, int l) { return {s.x >> l, s.y >> l}; }
// D3D12 caps each Dispatch dimension at 65,535 thread groups: past that, dispatch ny rows of nx groups.
// Level 0 and 1 kernels reconstruct the linear index (onr_block.glsl WID, enc0_attr.comp).
I2 grid(int nx, int ny) { return int64_t(nx) * ny > 65535 ? I2{nx, ny} : I2{nx * ny, 1}; }
I2 windows(const EncBlockPC& b) { return grid(b.nwx, (b.size.y + b.shift.y + 7) / 8); }

std::atomic<void (*)(const char*)> g_cap_log_cb{nullptr};

void cap_debug_log(const char* msg) {
    if (!msg) return;
    if (auto cb = g_cap_log_cb.load(std::memory_order_acquire)) cb(msg);
#ifdef _WIN32
    OutputDebugStringA(msg);
#else
    std::fputs(msg, stderr);
#endif
}

}  // namespace

std::array<uint32_t, 272> enc0_block(const Enc0BlockInput& in) {
    std::array<uint32_t, 272> b{};
    auto F = [&](uint32_t cb, float v) { b[(cb - 0x160) / 4] = bits(v); };
    auto I = [&](uint32_t cb, int32_t v) { b[(cb - 0x160) / 4] = uint32_t(v); };
    float rx = float(in.render.x), ry = float(in.render.y), ix = float(in.internal.x), iy = float(in.internal.y);
    F(0x2e8, in.prev_jitter[0]), F(0x2ec, in.prev_jitter[1]);
    F(0x2f0, in.jitter[0]), F(0x2f4, in.jitter[1]);
    F(0x2f8, rx / ix), F(0x2fc, ry / iy);
    F(0x300, ix / rx), F(0x304, iy / ry);
    F(0x308, 1.0f / rx), F(0x30c, 1.0f / ry);
    F(0x310, 1.0f / ix), F(0x314, 1.0f / iy);
    F(0x318, in.prev_jitter[0] / rx), F(0x31c, in.prev_jitter[1] / ry);
    F(0x320, in.mv_scale[0] * (ix / rx)), F(0x324, in.mv_scale[1] * (iy / ry));
    F(0x328, in.mv_offset[0]), F(0x32c, in.mv_offset[1]);
    I(0x350, in.ds.x), I(0x354, in.ds.y);
    F(0x358, 1.0f / ix), F(0x35c, 1.0f / iy);
    F(0x360, 1.0f / float(in.ds.x)), F(0x364, 1.0f / float(in.ds.y));
    for (int i = 0; i < 4; ++i) F(0x39c + 4 * i, in.scalars[i]);
    // p588 / p592: the responsivity mask's scale and bias (the captures' values)
    F(0x3ac, 1.0f), F(0x3b0, 0.0f);
    F(0x590, 1.0f);

    double w2v[16], v2c[16], pw2v[16], pv2c[16], iw2v[16], iv2c[16], E[16], Fm[16];
    to_d(in.w2v, w2v), to_d(in.v2c, v2c), to_d(in.prev_w2v, pw2v), to_d(in.prev_v2c, pv2c);
    if (!invert(w2v, iw2v)) memset(iw2v, 0, sizeof iw2v), iw2v[0] = iw2v[5] = iw2v[10] = iw2v[15] = 1;
    if (!invert(v2c, iv2c)) memset(iv2c, 0, sizeof iv2c), iv2c[0] = iv2c[5] = iv2c[10] = iv2c[15] = 1;
    // world positions relative to the current camera: the same reflection vectors, but the shader's fp32 math no longer
    // works on game world coordinates (thousands of units in an open world), where pixel -> world -> previous pixel
    // lost whole pixels with a still camera and reflections crept across the screen (OpenRR 0.1.7)
    if (iw2v[12] != 0 || iw2v[13] != 0 || iw2v[14] != 0) {
        double t[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, iw2v[12], iw2v[13], iw2v[14], 1};
        mul(t, pw2v, pw2v);
        t[12] = -t[12], t[13] = -t[13], t[14] = -t[14];
        mul(iw2v, t, iw2v);
    }
    // camera position (world), the current projection, pixel -> world and world -> previous pixel
    F(0x3d8, float(iw2v[12])), F(0x3dc, float(iw2v[13])), F(0x3e0, float(iw2v[14]));
    // the projection as the depth guide reads it (row 2 takes view z)
    for (int i = 0; i < 16; ++i) F(0x424 + 4 * i, float(v2c[i] * (i / 4 == 2 ? in.depth_sign : 1.0)));
    const double pix2ndc[16] = {2 / double(rx), 0, 0, 0, 0, -2 / double(ry), 0, 0, 0, 0, 1, 0, -1, 1, 0, 1};
    mul(pix2ndc, iv2c, E);
    mul(E, iw2v, E);
    for (int i = 0; i < 16; ++i) F(0x4e4 + 4 * i, float(E[i]));
    const double ndc2pix[16] = {rx / 2.0, 0, 0, 0, 0, -ry / 2.0, 0, 0, 0, 0, 1, 0, rx / 2.0, ry / 2.0, 0, 1};
    mul(pw2v, pv2c, Fm);
    mul(Fm, ndc2pix, Fm);
    for (int i = 0; i < 16; ++i) F(0x524 + 4 * i, float(Fm[i]));
    return b;
}

Buffer Engine::make(size_t bytes) {
    Buffer b = dev_->create_unzeroed(bytes + 64);
    if (!dev_->creates_zeroed_buffers()) dev_->fill(b, 0);
    return b;
}

namespace {
thread_local std::vector<uint8_t>* t_pack_blob = nullptr;
thread_local std::vector<Buffer*>* t_pack_refs = nullptr;

Buffer pack_bytes(Gpu* dev, std::vector<Buffer>& fixed, const void* data, size_t bytes, Buffer* slot = nullptr) {
    if (!bytes) return {};
    if (t_pack_blob && slot) {
        const size_t off = (t_pack_blob->size() + 255) & ~size_t(255);
        t_pack_blob->resize(off + bytes, 0);
        std::memcpy(t_pack_blob->data() + off, data, bytes);
        slot->addr = off;
        slot->size = bytes;
        t_pack_refs->push_back(slot);
        return *slot;
    }
    Buffer b = dev->create_unzeroed(bytes);
    dev->upload(b, data, bytes);
    fixed.push_back(b);
    return b;
}
}  // namespace

Buffer Engine::upload(const H16& v) {
    if (v.empty()) return {};
    return pack_bytes(dev_, fixed_, v.data(), v.size() * 2);
}

// in_a / in_b: the fp16 weights, then the same values as OCP e4m3 codes (they are exact e4m3) for the FP8 Q/V
// products of the fast kernels
std::vector<uint8_t> qv_bytes(const uint16_t* v, size_t n) {
    std::vector<uint8_t> d(n * 3);
    std::memcpy(d.data(), v, n * 2);
    for (size_t i = 0; i < n; ++i) {
        uint32_t h = v[i], e = (h >> 10) & 31, m = h & 1023, c = 0;
        if (e >= 9) {
            if ((m & 127) || e > 23) throw std::runtime_error("Q/V weight is not an e4m3 value");
            c = ((e - 8) << 3) | (m >> 7);
            // OCP e4m3 codes 0x7f/0xff are NaN (largest finite is 448 = 0x7e); FP16 +-480.0
            // (0x5f80/0xdf80) would otherwise land exactly there
            if ((c & 0x7f) == 0x7f) throw std::runtime_error("Q/V weight is not an e4m3 value");
        } else if (e || m) {
            uint32_t k = 1024 + m, sh = 16 - e;   // value k 2^(e - 25) = (k >> sh) 2^-9
            if (!e || (k & ((1u << sh) - 1))) throw std::runtime_error("Q/V weight is not an e4m3 value");
            c = k >> sh;
        }
        d[n * 2 + i] = uint8_t(c | ((h >> 8) & 0x80));
    }
    return d;
}

// LT_WT16: copy the existing E4M3 bytes, keeping the old FP16 and FP8 views intact.
// Each 16x16 tile is row-major. FC2 consumes all output tiles for a K slice together.
static void append_wt16(std::vector<uint8_t>& d, size_t src, size_t rows, size_t cols, bool k_major = false) {
    const size_t dst = d.size();
    if (!rows || !cols || rows % 16 || cols % 16 || src > dst || rows > (dst - src) / cols)
        throw std::runtime_error("Invalid LT_WT16 matrix");
    d.resize(dst + rows * cols);
    for (size_t r = 0; r < rows; r += 16)
        for (size_t k = 0; k < cols; k += 16) {
            const size_t tile = k_major ? k * rows + r * 16 : r * cols + k * 16;
            for (size_t i = 0; i < 16; ++i)
                std::memcpy(d.data() + dst + tile + i * 16, d.data() + src + (r + i) * cols + k, 16);
        }
}

// In-place 16x16 E4M3 weight tiling for Slim/v2 kernels (0 extra VRAM, same byte size).
// Row-major tile order (k_major=false): tile(r, k) = r * cols + k * 16.
// K-major tile order (k_major=true, *.w_fc2): tile(r, k) = k * rows + r * 16.
static void tile_wt16_inplace(uint8_t* data, size_t rows, size_t cols, bool k_major = false, bool pair_16b = false) {
    if (!rows || !cols || (rows % 16u) != 0 || (cols % 16u) != 0)
        throw std::runtime_error("Invalid SLIM_WT16 matrix shape");
    std::vector<uint8_t> tmp(rows * cols);
    for (size_t r = 0; r < rows; r += 16)
        for (size_t k = 0; k < cols; k += 16) {
            const size_t tile = k_major ? k * rows + r * 16 : r * cols + k * 16;
            for (size_t i = 0; i < 16; ++i)
                std::memcpy(tmp.data() + tile + i * 16, data + (r + i) * cols + k, 16);
        }
    if (!pair_16b) {
        std::memcpy(data, tmp.data(), tmp.size());
        return;
    }
    if (((k_major ? rows : cols) % 32u) != 0 || (tmp.size() % 512u) != 0)
        throw std::runtime_error("Invalid SLIM_WT16 paired matrix shape");
    for (size_t off = 0; off < tmp.size(); off += 512u) {
        for (size_t lane = 0; lane < 32u; ++lane) {
            const size_t src = off + 16u * (lane % 16u) + 8u * (lane / 16u);
            uint8_t* dst = data + off + 16u * lane;
            std::memcpy(dst,      tmp.data() + src,        8u);
            std::memcpy(dst + 8u, tmp.data() + src + 256u, 8u);
        }
    }
}

static bool tile_slim_entries_inplace(uint8_t* base,
                                      const std::vector<OnrSlimDirEntry>& entries,
                                      uint64_t sec_off, uint64_t sec_len,
                                      std::string& err_out) {
    for (const auto& e : entries) {
        if (e.offset_rel < sec_off || e.offset_rel >= sec_off + sec_len) continue;
        if (e.dtype != kSlimDtypeE4M3FN) continue;
        const void* nul = std::memchr(e.name, '\0', sizeof(e.name));
        const size_t nlen = nul ? size_t(static_cast<const char*>(nul) - e.name) : sizeof(e.name);
        const std::string_view name(e.name, nlen);
        if (e.byte_size > (sec_off + sec_len) - e.offset_rel) {
            err_out = "SLIM_WT16 tensor exceeds section bounds: " + std::string(name);
            return false;
        }
        size_t rows = 0, cols = 0;
        if (e.rank == 2u) {
            rows = size_t(e.dims[0]);
            cols = size_t(e.dims[1]);
        } else if (e.rank == 3u) {
            rows = size_t(e.dims[0]) * size_t(e.dims[1]);
            cols = size_t(e.dims[2]);
        } else {
            err_out = "SLIM_WT16 unsupported rank for tensor: " + std::string(name);
            return false;
        }
        if (!rows || !cols || (rows % 16u) != 0 || (cols % 16u) != 0 ||
            uint64_t(rows) * uint64_t(cols) != e.byte_size) {
            err_out = "SLIM_WT16 unexpected shape for tensor: " + std::string(name);
            return false;
        }
        auto ends_with = [](std::string_view s, std::string_view suf) {
            return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
        };
        const bool k_major = ends_with(name, ".w_fc2");
        const bool pair_16b = ends_with(name, ".w_fc1") || k_major ||
                              ends_with(name, ".w_proj") ||
                              ends_with(name, ".w_mrg_in") ||
                              ends_with(name, ".w_head_main");
        tile_wt16_inplace(base + (e.offset_rel - sec_off), rows, cols, k_major, pair_16b);
    }
    return true;
}

std::vector<uint16_t> with_tiles(const std::vector<uint16_t>& v, size_t K) {
    size_t n = v.size();
    if (!K || K % 16 || n % (16 * K)) throw std::runtime_error("weight matrix not in 16x16 tiles");
    std::vector<uint16_t> d(n * 2);
    std::copy(v.begin(), v.end(), d.begin());
    for (size_t r = 0; r < n / K; ++r)
        for (size_t k = 0; k < K; ++k) d[n + (r / 16) * 16 * K + (k / 16) * 256 + (r % 16) * 16 + k % 16] = v[r * K + k];
    return d;
}

// S_h = Q_h Q_h^T + bias depends on in_a only through A^T A, so rotating the rows of A_h changes no score. Rows made
// orthogonal (Hestenes) and sorted by falling norm: at C = 32 the 16 strongest hold 98.6-99.8% of the energy, and the fast
// mode's kernels (LT_Q16) use only those
static H16 lr_keys(const H16& a, int C, int X) {
    H16 o(a.size());
    for (int h = 0; h < X / 32; ++h) {
        double m[32][32];
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c) m[r][c] = h2f(a[size_t(h) * 32 * C + r * C + c]);
        for (int sweep = 0; sweep < 40; ++sweep) {
            bool any = false;
            for (int p = 0; p < 32; ++p)
                for (int q = p + 1; q < 32; ++q) {
                    double aa = 0, bb = 0, ab = 0;
                    for (int i = 0; i < 32; ++i) aa += m[p][i] * m[p][i], bb += m[q][i] * m[q][i], ab += m[p][i] * m[q][i];
                    if (ab == 0 || std::fabs(ab) <= 1e-13 * std::sqrt(aa * bb)) continue;
                    any = true;
                    double z = (bb - aa) / (2 * ab), t = (z >= 0 ? 1 : -1) / (std::fabs(z) + std::sqrt(1 + z * z)), co = 1 / std::sqrt(1 + t * t), si = co * t;
                    for (int i = 0; i < 32; ++i) { double x = m[p][i], y = m[q][i]; m[p][i] = co * x - si * y, m[q][i] = si * x + co * y; }
                }
            if (!any) break;
        }
        int ord[32];
        double nrm[32];
        for (int r = 0; r < 32; ++r) {
            ord[r] = r, nrm[r] = 0;
            for (int i = 0; i < 32; ++i) nrm[r] += m[r][i] * m[r][i];
        }
        std::stable_sort(ord, ord + 32, [&](int x, int y) { return nrm[x] > nrm[y]; });
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c) o[size_t(h) * 32 * C + r * C + c] = f2h(float(m[ord[r]][c]));
    }
    return o;
}

// O_h out_h = P (x in_b_h^T) out_h^T: the value path is linear, so at C = 32, where a head has as many dims as channels,
// wout_h in_b_h in in_b's layout makes the out projection unnecessary (LT_VO)
static H16 vo_values(const H16& in_b, const H16& out, int C, int X) {
    H16 m(in_b.size());
    for (int h = 0; h < X / 32; ++h)
        for (int d = 0; d < 32; ++d)
            for (int k = 0; k < C; ++k) {
                double v = 0;
                for (int e = 0; e < 32; ++e) v += double(h2f(out[size_t(d) * X + h * 32 + e])) * h2f(in_b[size_t(h * 32 + e) * C + k]);
                m[size_t(h) * 32 * C + d * C + k] = f2h(float(v));
            }
    return m;
}

// fp16 bits -> OCP e4m3 code, round-to-nearest-even with satfinite semantics: |x| >= 448 (and inf/NaN)
// maps to the largest finite code +-448. The NaN codes 0x7f/0xff are never emitted.
uint8_t e4m3_rne(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, sizeof v);
    const float x = float(v);
    const uint32_t s = uint32_t(x < 0.0f) << 7;
    const float a = std::fabs(x);
    if (std::isnan(a) || a >= 448.0f) return uint8_t(s | 0x7e);
    const float sc = std::ldexp(a, 9);                  // in units of the e4m3 subnormal step 2^-9
    if (sc < 8.0f) {                                    // e4m3 subnormal / zero (ties-to-even at .5)
        const float r = std::nearbyint(sc);
        return uint8_t(s | (r >= 7.5f ? 8u : uint32_t(r)));
    }
    int ex;
    const float m = std::frexp(a, &ex);                // a = m * 2^ex, m in [0.5, 1)
    float r = std::nearbyint(m * 16.0f);               // 4-bit significand, [8, 16)
    int E = ex - 1;
    if (r >= 16.0f) { r -= 8.0f; E += 1; }              // carry into the exponent
    const uint32_t code = (uint32_t(E + 7) << 3) | (uint32_t(r) - 8u);
    return uint8_t(s | (code > 0x7e ? 0x7e : code));
}
Buffer Engine::upload_qv(const H16& v, const H16& lr, bool pack_fp8) {
    if (v.empty()) return {};
    auto d = qv_bytes(v.data(), v.size());
    const size_t base = v.size() * 3;
    d.resize(base + lr.size() * (pack_fp8 ? 3 : 2));   // LT_Q16 reads lr at 3 n bytes; LT_VO8 reads e4m3(lr) at 5 n bytes
    if (!lr.empty()) {
        std::memcpy(d.data() + base, lr.data(), lr.size() * 2);
        if (pack_fp8) {
            const size_t e8 = base + lr.size() * 2;
            for (size_t i = 0; i < lr.size(); ++i) d[e8 + i] = e4m3_rne(lr[i]);
        }
    }
    return pack_bytes(dev_, fixed_, d.data(), d.size());
}

void Engine::upload_stage(const StageWeights& s, StageBufs& b, bool pack_fp8) {
    auto U = [&](Buffer& dst, const H16& v) { if (!v.empty()) pack_bytes(dev_, fixed_, v.data(), v.size() * 2, &dst); else dst = {}; };
    auto UQ = [&](Buffer& dst, const H16& v, const H16& lr) {
        if (v.empty()) { dst = {}; return; }
        auto d = qv_bytes(v.data(), v.size());
        const size_t base = v.size() * 3;
        d.resize(base + lr.size() * (pack_fp8 ? 3 : 2));
        if (!lr.empty()) {
            std::memcpy(d.data() + base, lr.data(), lr.size() * 2);
            if (pack_fp8) {
                const size_t e8 = base + lr.size() * 2;
                for (size_t i = 0; i < lr.size(); ++i) d[e8 + i] = e4m3_rne(lr[i]);
            }
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    UQ(b.in_a, s.b.in_a, s.b.C == 32 ? lr_keys(s.b.in_a, s.b.C, s.b.X) : H16{});
    UQ(b.in_b, s.b.in_b, s.b.C == 32 ? vo_values(s.b.in_b, s.b.out, s.b.C, s.b.X) : H16{});
    // LT_MLP8: fc1/fc2 get an RNE-saturated e4m3 code copy of the ORIGINAL (untiled) matrix appended after
    // the fp16 values + tiles, natural [row][K] order - the fast kernels load it straight as 1-byte A tiles
    // (zero conversions); Legacy reads only the fp16 prefix. The weights sit far inside +-448 and above the
    // e4m3 subnormal floor, so no per-tensor scaling is applied (a power-of-two scale cannot change the
    // relative quantization error of a floating-point format anyway).
    auto UT8 = [&](Buffer& dst, const H16& tiled, const H16& orig, size_t tile_cols, bool k_major = false, bool pair_fc = false) {
        if (orig.empty()) { dst = {}; return; }
        std::vector<uint8_t> d(tiled.size() * 2 + (pack_fp8 ? orig.size() : 0));
        std::memcpy(d.data(), tiled.data(), tiled.size() * 2);
        if (pack_fp8) {
            for (size_t i = 0; i < orig.size(); ++i) d[tiled.size() * 2 + i] = e4m3_rne(orig[i]);
            if (tile_cols) {
                if (orig.size() % tile_cols || tiled.size() != 2 * orig.size())
                    throw std::runtime_error("Unexpected LT_WT16 weight shape");
                append_wt16(d, 4 * orig.size(), orig.size() / tile_cols, tile_cols, k_major);
                // Optional FC view at byte 6*N. WT16 already orders FC1 by hidden row
                // and FC2 by K. Each lane consumes 8 bytes from each adjacent tile.
                if (pair_fc) {
                    const size_t n = orig.size();
                    const size_t rows = n / tile_cols;
                    if (d.size() != 6 * n || ((k_major ? rows : tile_cols) % 32) != 0 || n % 512)
                        throw std::runtime_error("Unexpected paired FC tile size");
                    d.resize(7 * n);
                    for (size_t off = 0; off < n; off += 512)
                        for (size_t lane = 0; lane < 32; ++lane) {
                            const size_t src = 5 * n + off + 16 * (lane % 16) + 8 * (lane / 16);
                            auto* dst_pair = d.data() + 6 * n + off + 16 * lane;
                            std::memcpy(dst_pair, d.data() + src, 8);
                            std::memcpy(dst_pair + 8, d.data() + src + 256, 8);
                        }
                }
            }
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    // WP-D5/D6 + Stage 1: keep [0, 4*C*X) fp16+tiles and [4*C*X, 5*C*X) natural e4m3 byte-identical,
    // and append [5*C*X, 6*C*X) head-major 16x16 tiled e4m3 [hd][n][hl][lr][lk] (256 B/tile)
    // so all 2*(C/16) tiles of head hd are contiguous and tile offsets fit immediate load offsets.
    auto UT8_OUT = [&](Buffer& dst, const H16& tiled, const H16& orig, int C, int X) {
        if (orig.empty()) { dst = {}; return; }
        const size_t n = orig.size();
        if (pack_fp8 && ((C % 16) != 0 || (X % 32) != 0 || n != size_t(C) * size_t(X)))
            throw std::runtime_error("W_out dimensions not aligned to 16x32 head tiles");
        std::vector<uint8_t> d(tiled.size() * 2 + (pack_fp8 ? 2 * n : 0));
        std::memcpy(d.data(), tiled.data(), tiled.size() * 2);
        if (pack_fp8) {
            const size_t nat_off = tiled.size() * 2;
            const size_t til_off = nat_off + n;
            const size_t NT = size_t(C) / 16;
            for (size_t r = 0; r < size_t(C); ++r) {
                const size_t row_tile = r >> 4, lr = r & 15;
                for (size_t k = 0; k < size_t(X); ++k) {
                    const uint8_t code = e4m3_rne(orig[r * size_t(X) + k]);
                    d[nat_off + r * size_t(X) + k] = code;
                    const size_t hd = k >> 5, hl = (k >> 4) & 1, lk = k & 15;
                    const size_t tile_idx = (hd * NT + row_tile) * 2 + hl;
                    d[til_off + tile_idx * 256 + lr * 16 + lk] = code;
                }
            }
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    UT8_OUT(b.out, with_tiles(s.b.out, s.b.X), s.b.out, s.b.C, s.b.X);
    U(b.out_b, s.b.out_b);
    const int C = s.b.C;
    // FC tiles cover all L1 through L3 stages, including the L1 decoder DFN.
    const bool tile_fc = C == 32 || C == 64 || C == 96 || C == 128;
    UT8(b.fc1, with_tiles(s.b.fc1, C), s.b.fc1, tile_fc ? C : 0, false, tile_fc);
    U(b.fc1_b, s.b.fc1_b);
    UT8(b.fc2, with_tiles(s.b.fc2, 4 * C), s.b.fc2, tile_fc ? 4 * C : 0, true, tile_fc);
    U(b.fc2_b, s.b.fc2_b);
    // Head 0 of both W2 decoders stores OCP E4M3FN(256 * P) in the first
    // 4096 bytes of its 8192-byte slot. Keep head 1 and the source immutable.
    if (!pack_fp8 && headfa_4dec_ && (&b == &dec0_[1] || &b == &dec1_[1])) {
        H16 expanded;
        float min_sum = 0.f, max_sum = 0.f;
        expand_gfx11_headfa_prob_table(s.b.bias, expanded, &min_sum, &max_sum);
        diag_log("gfx11 W2 HeadFA decoder %d row sums %.5f..%.5f", int(&b == &dec1_[1]), min_sum, max_sum);
        U(b.bias, expanded);
    } else U(b.bias, s.b.bias);
    U(b.dfn_w, s.dfn_w);
    U(b.dfn_b, s.dfn_b);
    // the enc1 buffer (its input merge after the merge) and up_w at C <= 64: their e4m3 codes after the fp16 values, for the
    // fast mode's LT_MI8 / LT_UP8 products (the regular kernels never read past the fp16)
    auto U8 = [&](Buffer& dst, const H16& v) {
        if (v.empty()) { dst = {}; return; }
        auto d = qv_bytes(v.data(), v.size());
        if (pack_fp8 && &dst == &b.up_w && C <= 128) {
            if (v.size() != size_t(4 * C * s.Cp)) throw std::runtime_error("Unexpected Up weights");
            append_wt16(d, 2 * v.size(), 4 * C, s.Cp);
        } else if (pack_fp8 && &dst == &b.mrg_w && C == 64) {
            // Enc1 stores two matrices in one buffer, output first, then input.
            constexpr size_t out = 96 * 256, in = 64 * 128;
            if (v.size() != out + in) throw std::runtime_error("Unexpected Enc1 merge weights");
            append_wt16(d, 2 * v.size(), 96, 256);
            append_wt16(d, 2 * v.size() + out, 64, 128);
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    // LT_MRG8 (enc2+ output merge): the e4m3 codes of the ORIGINAL (untiled) [Co][4C] follow the
    // fp16 values + tiles (offset tiled.size() * 2 = 16 * Co * C bytes, matching the shader's
    // MRG_W8). Enc2 and Enc3 append the LT_WT16 view after those codes.
    if (s.Co && s.mrg_w.size() == size_t(s.Co) * 4 * C)
        UT8(b.mrg_w, with_tiles(s.mrg_w, 4 * C), s.mrg_w, C == 96 || C == 128 ? 4 * C : 0);
    else if (s.Co) U8(b.mrg_w, s.mrg_w);
    else U(b.mrg_w, s.mrg_w);
    U(b.mrg_b, s.mrg_b);
    // Every stage keeps the exact e4m3 codes of up_w after its fp16 values: Stage 3's native-FP8 products read
    // the tail directly, and with the fp16-only buffer a deep dec_up B-tile read walks past the packed wb blob's
    // end on the units weight layout (test_asi_units tripped a device removal; the bench layout happened not to).
    // The fp16 prefix is byte-identical, so the regular kernels are unaffected either way.
    if (!s.up_w.empty()) U8(b.up_w, s.up_w);
    U(b.up_b, s.up_b);
}

struct PackBlobGuard {
    ~PackBlobGuard() {
        t_pack_blob = nullptr;
        t_pack_refs = nullptr;
    }
};

bool Engine::upload_w32_trunk(const Weights& w, bool pack_fp8) {
    if (!dev_) {
        last_init_error_ = "Engine::upload_w32_trunk: device not initialized";
        return false;
    }
    if (!pack_fp8 && headfa_4dec_) {
        H16 probe_out;
        for (const auto* stage : {&w.dec0[1], &w.dec1[1]}) {
            if (!expand_gfx11_headfa_prob_table(stage->b.bias, probe_out)) {
                last_init_error_ = "Invalid gfx11 W2 HeadFA probability table";
                return false;
            }
        }
    }
    std::vector<uint8_t> blob;
    std::vector<Buffer*> refs;
    blob.reserve(24ull << 20);
    {
        PackBlobGuard guard;
        t_pack_blob = &blob;
        t_pack_refs = &refs;
        for (int s = 0; s < 6; ++s) upload_stage(w.enc[s], enc_[s], pack_fp8);
        for (int l = 0; l < 5; ++l) upload_stage(w.dec0[l], dec0_[l], pack_fp8), upload_stage(w.dec1[l], dec1_[l], pack_fp8);
        // EMB8 (ENC_EMBED, W1 body): the exact e4m3 codes of the embed MLP's [64][64] + [32][64]
        // follow the fp16 values (offset 12,288 B, codes 6,144 B; the weights sit far inside +-448).
        // The fp16 prefix stays byte-identical - the Legacy embed reads only it.
        {
            std::vector<uint8_t> d(w.embed_w.size() * (pack_fp8 ? 3 : 2));
            std::memcpy(d.data(), w.embed_w.data(), w.embed_w.size() * 2);
            if (pack_fp8) {
                if (w.embed_w.size() != 96 * 64) throw std::runtime_error("Unexpected embed weights");
                const size_t e8 = w.embed_w.size() * 2;
                for (size_t i = 0; i < w.embed_w.size(); ++i) d[e8 + i] = e4m3_rne(w.embed_w[i]);
                // P2-5 (K=32 reset): reuse unused fc1 columns 48..63 in the E4M3 tail (+0 B VRAM) to hold
                // [16..24, 34..37, 0, 0, 0] for hist_disabled() without optional guides (Legacy FP16 prefix untouched).
                for (size_t r = 0; r < 64; ++r) {
                    for (size_t j = 0; j < 9; ++j) d[e8 + r * 64 + 48 + j] = d[e8 + r * 64 + 16 + j];
                    for (size_t j = 0; j < 4; ++j) d[e8 + r * 64 + 57 + j] = d[e8 + r * 64 + 34 + j];
                }
                // Tile the two stacked [64][64] and [32][64] matrices after filling the reset columns.
                append_wt16(d, e8, 96, 64);
            }
            pack_bytes(dev_, fixed_, d.data(), d.size(), &embed_w_);
        }
        pack_bytes(dev_, fixed_, w.embed_b.data(), w.embed_b.size() * 2, &embed_b_);
        H16 masks(512);
        for (int i = 0; i < 256; ++i) masks[i] = (i % 16) < 8 ? 0x3c00 : 0, masks[256 + i] = (i % 16) < 8 ? 0 : 0x3c00;
        pack_bytes(dev_, fixed_, masks.data(), masks.size() * 2, &masks_);
    }
    if (!blob.empty()) {
        Buffer wb = dev_->create(blob.size() + 64);
        dev_->upload(wb, blob.data(), blob.size());
        fixed_.push_back(wb);
        for (Buffer* r : refs) r->addr += wb.addr;
    }
    flow_ = dev_->create(10 * 1280 * 4), fixed_.push_back(flow_);
    if (!slim_init_weights(pack_fp8)) return false;
    v2_dec0_half_ = v2_dec0_half_env_enabled();
    v2_dec0_hid_ = v2_dec0_hid_env();
    v2_k32_steady_ = v2_k32_steady_env_enabled();
    v2_k32_sss_ = false;
    v2_l1_qk_ = v2_l1_qk_env_enabled();
    if (!v2_init_weights(w, pack_fp8)) return false;
    w32_trunk_uploaded_ = true;
    init_pack_fp8_ = pack_fp8;
    return true;
}

bool Engine::ensure_w32_trunk(bool pack_fp8) {
    if (w32_trunk_uploaded_) return true;
    if (!dev_ || !w_) {
        last_init_error_ = "Engine::ensure_w32_trunk: engine not initialized";
        return false;
    }
    return upload_w32_trunk(*w_, pack_fp8);
}

bool Engine::init(Gpu& dev, const Kernels& k, const Weights& w_in, bool pack_fp8, bool skip_w32_trunk) {
    dev_ = &dev, k_ = &k;
    last_init_error_.clear();
    v2_st_weights_.reset();
    w32_trunk_uploaded_ = false;
    init_pack_fp8_ = pack_fp8;
    last_frame_diag_ = {};
    for (auto& s : enc_) s = {};
    for (auto& s : dec0_) s = {};
    for (auto& s : dec1_) s = {};
    embed_w_ = embed_b_ = lut_ = masks_ = tab_ = bicubic_ = flow_ = {};
    const Weights* w_ptr = &w_in;
#ifdef OPENRR_DEV_SAFETENSORS
    {
        std::wstring st_path = v2_weights_override_path_;
        if (st_path.empty()) {
#ifdef _WIN32
            if (const wchar_t* ew = _wgetenv(L"ONR_RR_V2_WEIGHTS"); ew && *ew) st_path = ew;
#else
            if (const char* es = std::getenv("ONR_RR_V2_WEIGHTS"); es && *es) st_path = std::filesystem::path(es).wstring();
#endif
        }
        if (!st_path.empty() && is_safetensors_path(st_path)) {
            v2_st_weights_ = std::make_unique<Weights>(w_in);
            V2SafetensorsMeta st_meta{};
            std::string st_err;
            if (!apply_v2_safetensors_native_overlay(st_path, *v2_st_weights_, st_meta, st_err)) {
                last_init_error_ = "[openrr v2] ERROR: safetensors native overlay failed: " + st_err;
                diag_log("%s", last_init_error_.c_str());
                v2_st_weights_.reset();
                return false;
            }
            w_ptr = v2_st_weights_.get();
        }
    }
#endif
    const Weights& w = *w_ptr;
    w_ = w_ptr;
    if (!pack_fp8 && headfa_4dec_) {
        H16 probe_out;
        for (const auto* stage : {&w.dec0[1], &w.dec1[1]}) {
            if (!expand_gfx11_headfa_prob_table(stage->b.bias, probe_out)) {
                last_init_error_ = "Invalid gfx11 W2 HeadFA probability table";
                return false;
            }
        }
    }
    // Shared tables required by BOTH Wave32 and Wave64 (lut_, tab_, bicubic_; ~19.5 KiB total).
    {
        std::vector<uint8_t> shared_blob;
        std::vector<Buffer*> shared_refs;
        shared_blob.reserve(32u << 10);
        {
            PackBlobGuard guard;
            t_pack_blob = &shared_blob;
            t_pack_refs = &shared_refs;
            pack_bytes(dev_, fixed_, w.lut.data(), w.lut.size() * 2, &lut_);
            auto tab = value_tables(), bic = bicubic_table();
            pack_bytes(dev_, fixed_, tab.data(), tab.size() * 4, &tab_);
            pack_bytes(dev_, fixed_, bic.data(), bic.size() * 4, &bicubic_);
        }
        if (!shared_blob.empty()) {
            Buffer sb = dev.create(shared_blob.size() + 64);
            dev.upload(sb, shared_blob.data(), shared_blob.size());
            fixed_.push_back(sb);
            for (Buffer* r : shared_refs) r->addr += sb.addr;
        }
    }
    hist_smp_ = dev.sampler(true, true);
    // the fast mode's deep levels (set_deep): gpu/fastmode.cmake's LT_ENGINE_DEEP, or ONR_RR_DEEP=mode,level,period,guard
    // (measurements; 0 turns it off)
    const char* e = getenv("ONR_RR_DEEP");
    deep_on_ = e != nullptr;
#ifdef ONR_LT_DEEP
    if (!e) e = ONR_LT_DEEP;
#endif
    if (e && *e) {
        int m = 0, l = 4, p = 2, g = 0;
        sscanf(e, "%d,%d,%d,%d", &m, &l, &p, &g);
        if ((m >= 0 && m <= 3 && l >= 3 && l <= 5 && p >= 1) ||
            (m == 5 && l >= 2 && l <= 5 && p >= 1)) set_deep(m, l, p, g);
        deep_pair_ = !getenv("ONR_RR_DEEP_SERIAL");
        if (const char* q = getenv("ONR_RR_DEEP_PART")) deep_part_ = atoi(q), deep_pair_ = false;
    }
    cap_init();
    v2_scales_ = {};
    v2_scales_.s_dfn_enc2 = w.enc[2].s_dfn;
    v2_scales_.s_dfn_dec2 = w.dec1[2].s_dfn;
    v2_scales_.s_skip_dec2 = w.dec0[2].s98;
    v2_scales_.s_dfn_enc3 = w.enc[3].s_dfn;
    v2_scales_.s_dfn_dec3 = w.dec1[3].s_dfn;
    v2_scales_.s_skip_dec3 = w.dec0[3].s98;
    v2_scales_.s_dfn_dec0 = w.dec1[0].s_dfn;
    v2_scales_.s_skip_dec0 = w.dec0[0].s98;
    v2_scales_.head_k_scale = w.head_k_scale;
    v2_scales_.head_k_tanh = w.head_k_tanh;
    // Capture always requires materialized Wave32 attr_/trunk buffers.
    if (cap_.enabled) skip_w32_trunk = false;
    if (!skip_w32_trunk) {
        if (!upload_w32_trunk(w, pack_fp8)) {
            destroy();
            return false;
        }
    }
    return true;
}

struct Engine::CapIo {
    std::mutex mutex;
    std::condition_variable cv;
    std::thread writer;
    std::array<uint32_t, kCapRing> queue{};
    uint32_t q_head = 0;
    uint32_t q_tail = 0;
    uint32_t q_count = 0;
    uint32_t gpu_pending = 0;
    uint32_t io_pending = 0;
    bool stop = false;
    bool discard = false;
    bool recording = false;
    bool io_error = false;
    bool io_error_logged = false;
    uint32_t clip_written_frames = 0;
    std::vector<uint8_t> io_buf;

    ~CapIo() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            to_join = std::move(writer);
        }
        cv.notify_all();
        if (to_join.joinable()) to_join.join();
    }
};

struct Engine::W64State {
    w64::W64EngineState s;
};

Engine::Engine() = default;
Engine::~Engine() = default;

bool Engine::init_w64(Gpu& dev, const std::string& shader_dir, bool is_gfx12, bool allow_d3d_enc0,
                      const w64::W64Config* cfg_override) {
    last_init_error_.clear();
    if (!w_) {
        last_init_error_ = "[openrr w64] init_w64 called before Engine::init";
        return false;
    }
    const w64::W64Config cfg = cfg_override ? *cfg_override : w64::load_w64_config();
    if (!cfg.w64 && !cfg.post_turns) {
        if (w64_) {
            w64_->s.destroy(dev);
            w64_.reset();
        }
        return false;
    }
    if (!w64_) w64_ = std::make_unique<W64State>();
    bool ok = false;
    try {
        ok = w64_->s.init(dev, shader_dir, is_gfx12, allow_d3d_enc0, *w_, cfg,
                          [this](const char* msg) { diag_log("%s", msg); });
        if (ok && render_.x > 0 && output_.x > 0) {
            w64_->s.resize(dev, render_, output_, alloc_render_);
        }
    } catch (const std::exception& e) {
        last_init_error_ = std::string("[openrr w64] init_w64 failed: ") + e.what();
        diag_log("%s", last_init_error_.c_str());
        w64_->s.destroy(dev);
        w64_.reset();
        return false;
    }
    if (!ok) {
        if (!w64_->s.last_error().empty()) {
            last_init_error_ = w64_->s.last_error();
        }
        w64_->s.destroy(dev);
        w64_.reset();
        return false;
    }
    return true;
}

bool Engine::w64_initialized() const {
    return w64_ && w64_->s.w64_initialized();
}

bool Engine::w64_active() const {
    return w64_ && w64_->s.w64_active();
}

bool Engine::w64_fidelity_enabled() const {
    return w64_ && w64_->s.w64_fidelity_enabled();
}

bool Engine::w64_fidelity_post_ready() const {
    return w64_ && w64_->s.fidelity_post_ready();
}

bool Engine::w64_mode_enabled() const {
    if (!w64_ || (!w64_->s.w64_active() && !w64_->s.w64_initialized())) return false;
    return w64_->s.w64_fidelity_enabled() ? !lite_on_ : lite_on_;
}

bool Engine::w64_mode5_l45_active() const {
    return w64_ && w64_->s.mode5_l45_active();
}

bool Engine::post_turns_active() const {
    return w64_ && w64_->s.post_turns_active();
}

bool Engine::direct_guides_ok() const {
    if (!k_ || !fast_) return false;
    if (w64_mode_enabled() && !cap_.enabled) {
        return k_->has("d3d_ae") && w64_->s.d3d_enc0_ready();
    }
    return k_->has("d3d_ae") && k_->has("d3d_enc0_attr_f");
}

bool Engine::direct_wide_guides_ok() const {
    if (w64_mode_enabled() && !cap_.enabled) {
        return direct_guides_ok();
    }
    return direct_guides_ok() && k_->has("d3d_enc0_attr_f_w") && k_->has("enc0_stage_32_64_f_w");
}

bool Engine::wide_attr_ok() const {
    if (!k_ || !fast_) return false;
    if (w64_mode_enabled() && !cap_.enabled) {
        return true;
    }
    return k_->has("enc0_attr_f_w") && k_->has("enc0_stage_32_64_f_w");
}

void Engine::drop_display_history() {
    for (auto& b : dh_)
        if (b.addr) dev_->destroy(b);
    nr_frame_ = ~0ull;
}

void Engine::drop_transparency_history() {
    for (auto& b : tlh_)
        if (b.addr) dev_->destroy(b);
    for (auto& im : tlh_opt_)
        if (im.img) dev_->destroy(im);
    for (auto& b : tlh_zero_)
        if (b.addr) dev_->destroy(b);
    for (auto& b : toh_)
        if (b.addr) dev_->destroy(b);
    tlh_zero_epoch_[0] = tlh_zero_epoch_[1] = 1u;
    tlh_zero_tiles_x_ = 0u;
    tlh_zero_bytes_ = 0;
    tl_last_ = to_last_ = tl_opt_last_ = tl_opt_bound_this_frame_ = false;
}

bool Engine::tl_hist_opt_env_enabled() {
    const char* v = std::getenv("ONR_RR_TL_HIST_OPT");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

bool Engine::ensure_tlh_opt(Gpu& d, I2 out_size) {
    if (out_size.x <= 0 || out_size.y <= 0) return false;
    if (tlh_opt_[0].img && tlh_opt_[1].img &&
        tlh_opt_[0].w == uint32_t(out_size.x) && tlh_opt_[0].h == uint32_t(out_size.y) &&
        tlh_opt_[1].w == uint32_t(out_size.x) && tlh_opt_[1].h == uint32_t(out_size.y)) {
        return true;
    }
    for (auto& im : tlh_opt_)
        if (im.img) d.destroy(im);
    if (!d.supports_rw_image(VK_FORMAT_R16G16B16A16_SFLOAT)) return false;
    tlh_opt_[0] = d.create_rw_image(uint32_t(out_size.x), uint32_t(out_size.y), VK_FORMAT_R16G16B16A16_SFLOAT);
    tlh_opt_[1] = d.create_rw_image(uint32_t(out_size.x), uint32_t(out_size.y), VK_FORMAT_R16G16B16A16_SFLOAT);
    if (!tlh_opt_[0].img || !tlh_opt_[1].img) {
        for (auto& im : tlh_opt_)
            if (im.img) d.destroy(im);
        return false;
    }
    return true;
}

void Engine::bump_tlh_zero_epoch(Gpu& d, int idx) {
    if (++tlh_zero_epoch_[idx] == 0u) {
        tlh_zero_epoch_[idx] = 1u;
        if (tlh_zero_[idx].addr && tlh_zero_bytes_ > 0) {
            d.fill_async(tlh_zero_[idx], 0, tlh_zero_bytes_, 0u);
            d.barrier();
        }
    }
}

void Engine::destroy() {
    if (!dev_) return;
    if (cap_.enabled) cap_destroy();
    drop_display_history();
    drop_transparency_history();
    for (auto& i : hist_img_) dev_->destroy(i);
    for (auto& h : hist_)
        if (h.addr) dev_->destroy(h);
    hist_opt_ = sized_hist_opt_ = false;
    for (auto& i : pmv2_img_) dev_->destroy(i);
    dev_->destroy(hidden_img_);
    dev_->destroy(down_img_);
    dev_->destroy(pdst_img_);
    hist_rw_opt_ = sized_hist_rw_opt_ = hist_rw_used_this_frame_ = false;
    if (hist_smp_) dev_->destroy(hist_smp_), hist_smp_ = VK_NULL_HANDLE;
    for (auto& b : sized_) dev_->destroy(b);
    for (auto& b : fixed_) dev_->destroy(b);
    sized_.clear(), fixed_.clear();
    for (auto& s : enc_) s = {};
    for (auto& s : dec0_) s = {};
    for (auto& s : dec1_) s = {};
    embed_w_ = embed_b_ = lut_ = masks_ = tab_ = bicubic_ = flow_ = {};
    w32_trunk_uploaded_ = false;
    init_pack_fp8_ = true;
    last_frame_diag_ = {};
    slim_wb_ = {};
    slim_w_ = {};
    slim_ = {};
    v2_loaded_ = false;
    v2_profile_tag_.clear();
    v2_l2_wb_ = {};
    v2_l3_wb_ = {};
    v2_l2e_addr_ = v2_l2d_addr_ = 0;
    v2_l3e_addr_ = v2_l3d_addr_ = 0;
    v2_l2_mode_ = 0;
    v2_l2_inplace_ = false;
    v2_l3_mode_ = 0;
    v2_deep_relu_ = false;
    last_b1p_bytes_ = 0;
    v2_dec0_wb_ = {};
    embed_w_k32steady_ = {};
    embed_b_k32steady_ = {};
    v2_dec0_half_ = false;
    v2_dec0_hid_ = 96;
    v2_k32_steady_ = false;
    v2_k32_sss_ = false;
    v2_l1_qk_ = false;
    v2_dec0_layout_active_ = false;
    v2_l2_layout_active_ = false;
    v2_wide_attr_seen_ = false;
    v2_arena_used_ = false;
    v2_arena_deferred_reclaim_ = false;
    v2_scales_ = {};
    sized_dec0_half_ = false;
    sized_v2_l2_ = false;
    sized_k32_attr_ = false;
    sized_wide_attr_ = false;
    planned_edit_ = DfnEdit::none;
    alloc_render_ = alloc_output_ = {};
    flow_k_cached_ = nullptr;
    flow_k_cached_gen_ = 0;
    flow_k_cached_ok_ = false;
    if (w64_) {
        w64_->s.destroy(*dev_);
        w64_.reset();
    }
    hist_transitioned_ = false;
    in_combined_record_ = false;
    sized_w64_compact_ = false;
    sized_w64_frg_aliased_ = false;
    sized_w64_tile_aliased_ = false;
    w64_frame_demoted_ = false;
    w64_demoted_render_ = {};
    w64_demoted_output_ = {};
    w64_demoted_fast_ = false;
    w64_demoted_cap_ = false;
    w64_demoted_edit_ = DfnEdit::none;
    dev_ = nullptr;
}

bool Engine::wants_tl_hist_opt(I2 render, bool img_out, bool has_tl, bool has_tlmv, bool has_tlo, DfnEdit edit) const {
    if (!dev_ || !k_ || !w64_ || !hist_rw_opt_) return false;
    const bool img = img_out && k_->has("d3d_downsample") && k_->has("d3d_downsample_tl");
    const bool lite_now = lite_on_ && lk_ && fast_;
    return has_tl && !has_tlmv && !has_tlo &&
           tl_hist_opt_env_enabled() &&
           edit == DfnEdit::none && !display_history() && !cap_.enabled &&
           fast_ && sampler_ && hist_smp_ && hist_img_[0].img && hist_img_[1].img &&
           w64_->s.post_turns_active() &&
           w64_->s.has_tl_turns_kernel(img) &&
           int64_t(render.x) * 3 <= int64_t(internal_.x) * 2 &&
           int64_t(render.y) * 3 <= int64_t(internal_.y) * 2 &&
           ((lite_now && !w64_->s.config().post_f32) ||
            (!lite_now && w64_fidelity_enabled() && w64_fidelity_post_ready())) &&
           dev_->supports_rw_image(VK_FORMAT_R16G16B16A16_SFLOAT);
}

void Engine::bind_vk_views_hist(Device& vk, bool want_tl) {
    if (!hist_rw_opt_ || !vk.has_views_set()) return;
    if (vk.views_sealed())
        throw std::runtime_error("Engine::bind_vk_views_hist: Vulkan view set already sealed before hist slots populated");
    if (!w64_active()) return;
    const int cur = int(frame_ & 1), old = cur ^ 1;
    if (!pmv2_img_[0].view || !pmv2_img_[1].view || !hidden_img_.view ||
        !down_img_.view || !pdst_img_.view || !hist_smp_) {
        throw std::runtime_error("Engine::bind_vk_views_hist: null history RW image view or sampler");
    }
    vk.set_view(17u, pmv2_img_[cur].view, VK_IMAGE_LAYOUT_GENERAL);
    vk.set_view(19u, pmv2_img_[old].view, VK_IMAGE_LAYOUT_GENERAL);
    vk.set_view(20u, hidden_img_.view,    VK_IMAGE_LAYOUT_GENERAL);
    vk.set_view(21u, down_img_.view,      VK_IMAGE_LAYOUT_GENERAL);
    vk.set_view(22u, pdst_img_.view,      VK_IMAGE_LAYOUT_GENERAL);
    vk.set_view(23u, pmv2_img_[cur].view, VK_IMAGE_LAYOUT_GENERAL);
    if (want_tl && tl_hist_opt_env_enabled() && output_.x > 0 && output_.y > 0) {
        if (ensure_tlh_opt(vk, output_) && tlh_opt_[0].view && tlh_opt_[1].view) {
            vk.set_view(18u, tlh_opt_[cur].view, VK_IMAGE_LAYOUT_GENERAL);
            vk.set_view(24u, tlh_opt_[old].view, VK_IMAGE_LAYOUT_GENERAL);
        }
    }
    vk.set_view_sampler(hist_smp_);
}

std::vector<std::string> Engine::flow_kernel_names() {
    return {"enc_stage_96_128_128_fl", "enc_stage_128_128_160_fl", "enc_stage_160_256_160_fl", "enc_stage_160_256_0_fl", "dec_up_160_256_160_fl",
            "dec_dfn_160_256_fl", "dec_up_128_128_160_fl", "dec_dfn_128_128_fl", "dec_up_96_128_128_fl", "dec_dfn_96_128_fl"};
}

bool Engine::has_flow_kernels() const {
    if (!k_) return false;
    const uint64_t gen = k_->generation();
    if (flow_k_cached_ == k_ && flow_k_cached_gen_ == gen) return flow_k_cached_ok_;
    static const std::vector<std::string> kFlow = flow_kernel_names();
    bool ok = true;
    for (const auto& n : kFlow) {
        if (!k_->has(n)) {
            ok = false;
            break;
        }
    }
    flow_k_cached_ = k_;
    flow_k_cached_gen_ = gen;
    flow_k_cached_ok_ = ok;
    return ok;
}

std::vector<std::string> Engine::kernel_names(const Weights& w, bool fast) {
    std::string f = fast ? "_f" : "";
    auto d = [](const BlockWeights& b) { return std::to_string(b.C) + "_" + std::to_string(b.X); };
    std::vector<std::string> n = {"pooled_history2", "ae", "enc0_attr" + f, "post" + f, "downsample", "downsample_tl", "post_tile",
                                  "dfn_export", "dfn_import", "post_dlt" + f, "enc0_stage_32_64" + f};
    if (!fast) n.insert(n.end(), {"post_fixup", "post_fixup_dlt"});   // the k8 post's fixup pass (_f has none)
    for (int s = 1; s <= 5; ++s) n.push_back("enc_stage_" + d(w.enc[s].b) + "_" + std::to_string(w.enc[s].Co) + f);
    for (int l = 4; l >= 0; --l) {
        n.push_back("dec_up_" + d(w.dec0[l].b) + "_" + std::to_string(w.dec0[l].Cp) + f);
        n.push_back((l ? "dec_dfn_" : "dec_head_") + d(w.dec1[l].b) + f);
    }
    return n;
}

// The fast mode's frame-scoped buffers in one arena, by when each is live (launch order in record_net; every overlap
// below has a barrier between its last read and its first write). Returns the bytes; with base, sets the addresses.
//   R0  enc0 tensor (attr .. dec_up_0), then the head's tile, ajab and mvf (head .. post)
//   R1  enc0 DFN (enc0 .. head)
//   R2  the image (attr .. enc0), then enc1's DFN and the small decoder levels (.. dec_dfn_1), then the head's DFN
//   X   enc0's DFN pool + the attribute records (attr .. enc1)
//       enc1's pooled outputs, enc2..5, dec0_2, dec1_2 from the bottom, enc1's tensor at the top (enc1 .. dec_up_1)
//       dec0_1 from the bottom (dec_up_1 .. dec_dfn_1); dec1_1's tensor in enc1's place, its DFN just below (.. dec_up_0 / head)
//       dec0_0 from the bottom (dec_up_0 .. head); aniso at the top (head .. post_tile)
//   R1 up  the post's colour (post .. downsample)
// The levels on row flags (enc2 .. dec2_1) run without barriers: they never share bytes with each other.
size_t Engine::fast_layout(I2 pad, size_t rp, size_t ip, uint64_t base) {
    return fast_layout_for(pad, rp, ip, base, want_dec0_half_layout(), want_v2_l2_layout(), want_k32_attr_layout());
}

size_t Engine::fast_layout_for(I2 pad, size_t rp, size_t ip, uint64_t base,
                               bool dec0_lay, bool l2_lay, bool k32_lay) {
    auto A = [](size_t n) { return (n + 64 + 255) & ~size_t(255); };
    auto at = [&](size_t off, size_t n) { Buffer b{}; b.addr = base + off, b.size = n; return b; };
    auto px = [&](int l) { I2 z = shr(pad, l); return size_t(z.x) * z.y; };
    const size_t p0 = px(0), p1 = px(1), t24 = A(rp * 24), t16 = A(rp * 16), t8 = A(rp * 8), t4 = A(rp * 4);
    const size_t r0 = dec0_lay ? A(p0 * w_->enc[0].b.C) : std::max(A(p0 * w_->enc[0].b.C), t24 + 2 * t4);
    const size_t r1 = r0, img = A(p0 * 8), r2 = r1 + A(p0 * 8);
    tile_ = at(0, rp * 24), ajab_ = at(t24, rp * 4), mvf_ = at(t24 + t4, rp * 4), aniso_ = {}, fix_ = {};
    enc_l_[0].tensor = at(0, p0 * w_->enc[0].b.C), enc_l_[0].dfn = at(r1, p0 * 8), enc_l_[0].pooled = {};
    img_ = at(r2, p0 * 8), dec1_l_[0].dfn = at(r2, p0 * 8), dec1_l_[0].tensor = {};
    size_t c2 = r2;
    auto R2 = [&](size_t n) { Buffer b = at(c2, n); c2 += A(n); return b; };
    enc_l_[1].dfn = R2(p1 * 8);
    for (int l : {3, 4}) dec0_l_[l].tensor = R2(px(l) * w_->dec0[l].b.C), dec1_l_[l].tensor = R2(px(l) * w_->dec1[l].b.C);
    for (int l : {2, 3, 4}) dec1_l_[l].dfn = R2(px(l) * 8);
    const size_t x = std::max(c2, r2 + img);
    const size_t pool = A(p0 / 4 * 8), t1 = A(p1 * std::max(w_->enc[1].b.C, w_->dec1[1].b.C)), d1 = A(p1 * 8);
    // the middle stack, from the pool up
    size_t b = pool;
    auto B = [&](size_t n) { Buffer r = at(x + b, n); b += A(n); return r; };
    if (slim_.enabled) {
        // L1 slim zero-delta Arena reorder (Delta arena_bytes == 0; R2 untouched):
        // Single-pass DecL1Slim reads dec1_l_[2].tensor AND writes dec1_l_[1].dfn in the SAME dispatch.
        // enc0.dfn_pool [0, pool) is dead after EncL1Slim + barrier, so packing enc2..enc5 + dec0_2 from 0,
        // then enc1.pooled/dfn_pool, then dec1_l_[2].tensor keeps dec1_l_[2].tensor strictly below dec1_l_[1].dfn
        // across 32x32..3840x2160 while keeping enc1.pooled/dfn_pool strictly above enc0.dfn_pool and xn unchanged.
        size_t b1p = 0;
        auto B1p = [&](size_t n) { Buffer r = at(x + b1p, n); b1p += A(n); return r; };
        for (int s = 2; s < 6; ++s) {
            enc_l_[s].tensor = B1p(px(s) * w_->enc[s].b.C), enc_l_[s].dfn = B1p(px(s) * 8);
            enc_l_[s].pooled = B1p(px(s) / 4 * std::max(w_->enc[s].Co, 32)), enc_l_[s].dfn_pool = B1p(px(s) / 4 * 8);
        }
        if (l2_lay) {
            dec0_l_[2].tensor = {};
        } else {
            dec0_l_[2].tensor = B1p(px(2) * w_->dec0[2].b.C);
        }
        enc_l_[1].pooled = B1p(p1 / 4 * std::max(w_->enc[1].Co, 32)), enc_l_[1].dfn_pool = B1p(p1 / 4 * 8);
        if (l2_lay && v2_l2_inplace_) {
            dec1_l_[2].tensor = enc_l_[2].tensor;
        } else {
            dec1_l_[2].tensor = B1p(px(2) * w_->dec1[2].b.C);
        }
        last_b1p_bytes_ = b1p;
        b = b1p + pool;
    } else {
        enc_l_[1].pooled = B(p1 / 4 * std::max(w_->enc[1].Co, 32)), enc_l_[1].dfn_pool = B(p1 / 4 * 8);
        for (int s = 2; s < 6; ++s) {
            enc_l_[s].tensor = B(px(s) * w_->enc[s].b.C), enc_l_[s].dfn = B(px(s) * 8);
            enc_l_[s].pooled = B(px(s) / 4 * std::max(w_->enc[s].Co, 32)), enc_l_[s].dfn_pool = B(px(s) / 4 * 8);
        }
        dec0_l_[2].tensor = l2_lay ? Buffer{} : B(px(2) * w_->dec0[2].b.C);
        dec1_l_[2].tensor = (l2_lay && v2_l2_inplace_) ? enc_l_[2].tensor : B(px(2) * w_->dec1[2].b.C);
    }
    const size_t d00 = A(p0 * w_->dec0[0].b.C), d01 = A(p1 * w_->dec0[1].b.C);
    const size_t attr_stride_px = k32_lay ? 32u : 48u;
    const size_t attr = A(p0 * attr_stride_px);
    const size_t f4 = A(ip * 4), f2 = A(ip * 2), f42 = f4 + f2;
    if (dec0_lay) {
        // Dec0-Half-1P frg@0 layout (Red-Team P0-C1-3 fix):
        //   - Post writes frg_+fb_ at [0, f42) after Dec0 finishes (enc0.tensor/dfn are 100% dead).
        //   - Dec0-Half-1P reads enc0.tensor [0, r0), enc0.dfn [r1, r2), dec1[1].dfn, dec1[1].tensor,
        //     and writes tile16+mvf_ at [off_tm, off_tm + tm) where off_tm = max(x, f42).
        //   - arena_end = max(x + xn_x, off_tm + tm + d1 + t1) guarantees 4K Ultra-Perf NEVER overflows dec1[1]!
        const size_t tm = t16 + t4;
        const size_t off_tm = std::max(x, f42);
        const size_t xn_x = std::max({pool + attr, b + t1, d01 + d1 + t1, t8 + t1});
        const size_t arena_end = std::max(x + xn_x, off_tm + tm + d1 + t1);
        enc_l_[0].dfn_pool = at(x, p0 / 4 * 8);
        attr_ = at(x + pool, p0 * attr_stride_px);
        tile_ = at(off_tm, rp * 16);
        mvf_ = at(off_tm + t16, rp * 4);
        ajab_ = {};
        aniso_ = {};
        dec0_l_[0].tensor = {};
        dec0_l_[1].tensor = at(x, p1 * w_->dec0[1].b.C);
        enc_l_[1].tensor = at(arena_end - t1, p1 * w_->enc[1].b.C);
        dec1_l_[1].tensor = at(arena_end - t1, p1 * w_->dec1[1].b.C);
        dec1_l_[1].dfn = at(arena_end - t1 - d1, p1 * 8);
        frg_ = at(0, ip * 4);
        fb_ = at(f4, ip * 2);
        if (base) {
            if ((arena_.size && arena_end > arena_.size) ||
                off_tm < x || off_tm < f42 ||
                (off_tm + tm > (dec1_l_[1].dfn.addr - base)) ||
                (dec1_l_[1].dfn.addr + d1 > dec1_l_[1].tensor.addr) ||
                (x + pool + attr > arena_end)) {
                throw std::runtime_error("Dec0-Half-1P Arena zero-aliasing invariant violated");
            }
            if (slim_.enabled) {
                const uint64_t enc0_pool_end = enc_l_[0].dfn_pool.addr + A(enc_l_[0].dfn_pool.size);
                const uint64_t enc1_pool_end = enc_l_[1].dfn_pool.addr + A(enc_l_[1].dfn_pool.size);
                const uint64_t dec2_end = dec1_l_[2].tensor.addr + A(dec1_l_[2].tensor.size);
                const uint64_t enc1_dfn_end = enc_l_[1].dfn.addr + A(enc_l_[1].dfn.size);
                const uint64_t dec2_dfn_end = dec1_l_[2].dfn.addr + A(dec1_l_[2].dfn.size);
                const bool l2_in_place_ok = (l2_lay && v2_l2_inplace_ &&
                                             dec1_l_[2].tensor.addr == enc_l_[2].tensor.addr &&
                                             dec2_end <= enc_l_[1].pooled.addr);
                if (enc_l_[1].tensor.addr != dec1_l_[1].tensor.addr ||
                    enc_l_[1].tensor.size != p1 * 64 || dec1_l_[1].tensor.size != p1 * 64 ||
                    enc0_pool_end > enc_l_[1].pooled.addr ||
                    (!l2_in_place_ok && enc1_pool_end > dec1_l_[2].tensor.addr) ||
                    dec2_end > dec1_l_[1].dfn.addr ||
                    enc1_dfn_end > base + x || dec2_dfn_end > base + x) {
                    throw std::runtime_error("Dec0-Half-1P + L1 slim Arena invariant violated");
                }
            }
        }
        return arena_end;
    }
    const size_t xn = std::max({pool + attr, b + t1, d00 + d1 + t1, d01 + d1 + t1, t8 + t1});
    enc_l_[0].dfn_pool = at(x, p0 / 4 * 8), attr_ = at(x + pool, p0 * attr_stride_px);
    enc_l_[1].tensor = at(x + xn - t1, p1 * w_->enc[1].b.C), dec1_l_[1].tensor = at(x + xn - t1, p1 * w_->dec1[1].b.C);
    dec1_l_[1].dfn = at(x + xn - t1 - d1, p1 * 8);
    dec0_l_[0].tensor = at(x, p0 * w_->dec0[0].b.C), dec0_l_[1].tensor = at(x, p1 * w_->dec0[1].b.C);
    aniso_ = at(x + xn - t1, rp * 8);
    if (base && slim_.enabled) {
        const uint64_t enc0_pool_end = enc_l_[0].dfn_pool.addr + A(enc_l_[0].dfn_pool.size);
        const uint64_t enc1_pool_end = enc_l_[1].dfn_pool.addr + A(enc_l_[1].dfn_pool.size);
        const uint64_t dec2_end = dec1_l_[2].tensor.addr + A(dec1_l_[2].tensor.size);
        const uint64_t dec0_0_end = dec0_l_[0].tensor.addr + A(dec0_l_[0].tensor.size);
        const uint64_t enc1_dfn_end = enc_l_[1].dfn.addr + A(enc_l_[1].dfn.size);
        const uint64_t dec2_dfn_end = dec1_l_[2].dfn.addr + A(dec1_l_[2].dfn.size);
        const bool l2_in_place_ok = (l2_lay && v2_l2_inplace_ &&
                                     dec1_l_[2].tensor.addr == enc_l_[2].tensor.addr &&
                                     dec2_end <= enc_l_[1].pooled.addr);
        if (enc_l_[1].tensor.addr != dec1_l_[1].tensor.addr ||
            enc_l_[1].tensor.size != p1 * 64 || dec1_l_[1].tensor.size != p1 * 64 ||
            enc0_pool_end > enc_l_[1].pooled.addr ||
            (!l2_in_place_ok && enc1_pool_end > dec1_l_[2].tensor.addr) ||
            dec2_end > dec1_l_[1].dfn.addr ||
            dec1_l_[1].dfn.addr + d1 > dec1_l_[1].tensor.addr ||
            dec0_0_end > dec1_l_[1].dfn.addr ||
            enc1_dfn_end > base + x || dec2_dfn_end > base + x) {
            throw std::runtime_error("L1 slim Arena zero-aliasing / in-place invariant violated");
        }
    }
    frg_ = at(r1, ip * 4), fb_ = at(r1 + f4, ip * 2);
    return std::max(x + xn, r1 + f42);
}

size_t Engine::w64_compact_layout_for(size_t rp, size_t ip, uint64_t base,
                                      uint64_t w64_arena_addr, uint64_t w64_arena_size,
                                      bool allow_frg_alias,
                                      uint64_t alias_frg_off, uint64_t alias_fb_off,
                                      bool allow_tile_alias,
                                      uint64_t alias_tile_off, uint64_t alias_mvf_off) {
    auto A = [](size_t n) { return (n + 64 + 255) & ~size_t(255); };
    auto at = [&](size_t off, size_t n) { Buffer b{}; b.addr = base + off, b.size = n; return b; };
    const size_t t16 = A(rp * 16), t4 = A(rp * 4);
    const size_t f4 = A(ip * 4), f2 = A(ip * 2);
    ajab_ = {};
    aniso_ = {};
    fix_ = {};
    dec1_l_[0].dfn = {};
    size_t cursor = 0;

    const bool tile_alias_fits = allow_tile_alias && w64_arena_addr != 0 &&
                                 alias_tile_off <= w64_arena_size && t16 <= w64_arena_size - alias_tile_off &&
                                 alias_mvf_off  <= w64_arena_size && t4  <= w64_arena_size - alias_mvf_off &&
                                 (alias_tile_off + t16 <= alias_mvf_off || alias_mvf_off + t4 <= alias_tile_off);
    if (tile_alias_fits) {
        tile_ = {};
        tile_.addr = w64_arena_addr + alias_tile_off;
        tile_.size = rp * 16;
        mvf_ = {};
        mvf_.addr = w64_arena_addr + alias_mvf_off;
        mvf_.size = rp * 4;
    } else {
        tile_ = at(cursor, rp * 16);
        cursor += t16;
        mvf_ = at(cursor, rp * 4);
        cursor += t4;
    }

    const bool frg_alias_fits = allow_frg_alias && w64_arena_addr != 0 &&
                                alias_frg_off <= w64_arena_size && f4 <= w64_arena_size - alias_frg_off &&
                                alias_fb_off  <= w64_arena_size && f2 <= w64_arena_size - alias_fb_off &&
                                (alias_frg_off + f4 <= alias_fb_off || alias_fb_off + f2 <= alias_frg_off);
    if (frg_alias_fits) {
        frg_ = {};
        frg_.addr = w64_arena_addr + alias_frg_off;
        frg_.size = ip * 4;
        fb_ = {};
        fb_.addr = w64_arena_addr + alias_fb_off;
        fb_.size = ip * 2;
    } else {
        frg_ = at(cursor, ip * 4);
        cursor += f4;
        fb_ = at(cursor, ip * 2);
        cursor += f2;
    }
    return cursor;
}

void Engine::resize(I2 render, I2 output, I2 max_render) {
    I2 cap = {std::max({render.x, max_render.x, alloc_render_.x}),
              std::max({render.y, max_render.y, alloc_render_.y})};
    const bool out_changed = output.x != alloc_output_.x || output.y != alloc_output_.y;
    const bool want_opt = want_hist_opt();
    const bool need_hist = out_changed || !history_sized() || sized_hist_opt_ != want_opt;
    if (out_changed) {
        drop_display_history();
        drop_transparency_history();
    }
    const bool render_changed = (render.x != render_.x || render.y != render_.y);
    render_ = render, output_ = output;
    deep_wrote_ = deep_wb_[0] = deep_wb_[1] = ~0ull;
    internal_ = {internal_dim(output.x), internal_dim(output.y)};
    ds_ = half_up(internal_), ds2_ = half_up(ds_);
    pad_ = {(render.x + 31) & ~31, (render.y + 31) & ~31};
    const size_t rp = size_t(render.x) * render.y, ip = size_t(internal_.x) * internal_.y;
    if (need_hist) {
        for (auto& i : hist_img_) dev_->destroy(i);
        for (auto& h : hist_) if (h.addr) dev_->destroy(h);
        hist_opt_ = false;
        if (want_opt) {
            for (int i = 0; i < 2; ++i)
                hist_img_[i] = dev_->create_rw_image(uint32_t(internal_.x), uint32_t(internal_.y), VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
            if (hist_img_[0].img && hist_img_[1].img) {
                for (int i = 0; i < 2; ++i) {
                    dev_->set_texture(uint32_t(i), hist_img_[i], hist_smp_);
                    dev_->set_storage_image(uint32_t(i), hist_img_[i]);
                }
                hist_opt_ = true;
            } else {
                for (auto& i : hist_img_) dev_->destroy(i);
            }
        }
        if (!hist_opt_) {
            const bool use_batch = !dev_->creates_zeroed_buffers();
            if (use_batch) dev_->begin_batch();
            struct BatchScope {
                Gpu* d;
                ~BatchScope() {
                    if (d) {
                        try { d->end_batch(); } catch (...) {}
                    }
                }
            } batch{use_batch ? dev_ : nullptr};
            for (int i = 0; i < 2; ++i) hist_[i] = make(ip * 8);
            batch.d = nullptr;
            if (use_batch) dev_->end_batch();
            for (int i = 0; i < 2; ++i) {
                hist_img_[i] = dev_->alias_image(hist_[i], uint32_t(internal_.x), uint32_t(internal_.y), VK_FORMAT_R16G16B16A16_SFLOAT, 8);
                if (hist_img_[i].img) dev_->set_texture(uint32_t(i), hist_img_[i], hist_smp_);
            }
        }
        sized_hist_opt_ = want_opt;
    }
    if (w64_ && !cap_.enabled) {
        // Fail-closed: let W64 resize overflow / OOM propagate instead of silently dropping to Wave32.
        w64_->s.resize(*dev_, render_, output_, cap);
    }
    if (!is_w64_demoted_for(render, output, planned_edit_)) {
        w64_frame_demoted_ = false;
    }
    const FrameModePlan mode_plan = plan_mode_for(render, output, planned_edit_);
    const bool want_dec0 = mode_plan.want_dec0;
    const bool want_l2 = mode_plan.want_l2;
    const bool want_k32 = mode_plan.want_k32;
    const bool want_hist_rw = mode_plan.want_hist_rw;
    const bool want_w64_compact = mode_plan.want_w64_compact;
    const size_t t16_need = (rp * 16 + 64 + 255) & ~size_t(255);
    const size_t t4_need  = (rp * 4  + 64 + 255) & ~size_t(255);
    const size_t f4_need  = (ip * 4  + 64 + 255) & ~size_t(255);
    const size_t f2_need  = (ip * 2  + 64 + 255) & ~size_t(255);
    const bool w64_frg_reserved = want_w64_compact &&
                                  w64_->s.plan().post_frg_bytes >= f4_need &&
                                  w64_->s.plan().post_fb_bytes  >= f2_need;
    const uint64_t w64_frg_off = w64_frg_reserved ? w64_->s.plan().post_frg_off : 0ull;
    const uint64_t w64_fb_off  = w64_frg_reserved ? w64_->s.plan().post_fb_off  : 0ull;
    const bool want_w64_frg_alias = w64_frg_reserved &&
                                    w64_->s.arena().addr != 0 &&
                                    w64_frg_off <= w64_->s.arena().size &&
                                    f4_need <= w64_->s.arena().size - w64_frg_off &&
                                    w64_fb_off  <= w64_->s.arena().size &&
                                    f2_need <= w64_->s.arena().size - w64_fb_off &&
                                    (w64_frg_off + f4_need <= w64_fb_off || w64_fb_off + f2_need <= w64_frg_off);
    const bool w64_tile_reserved = want_w64_compact &&
                                   w64_->s.plan().post_tile_bytes >= t16_need &&
                                   w64_->s.plan().post_mvf_bytes  >= t4_need;
    const uint64_t w64_tile_off = w64_tile_reserved ? w64_->s.plan().post_tile_off : 0ull;
    const uint64_t w64_mvf_off  = w64_tile_reserved ? w64_->s.plan().post_mvf_off  : 0ull;
    const bool want_w64_tile_alias = w64_tile_reserved &&
                                     w64_->s.arena().addr != 0 &&
                                     w64_tile_off <= w64_->s.arena().size &&
                                     t16_need <= w64_->s.arena().size - w64_tile_off &&
                                     w64_mvf_off  <= w64_->s.arena().size &&
                                     t4_need <= w64_->s.arena().size - w64_mvf_off &&
                                     (w64_tile_off + t16_need <= w64_mvf_off || w64_mvf_off + t4_need <= w64_tile_off);
    const bool layout_mode_changed =
        sized_dec0_half_ != want_dec0 ||
        sized_v2_l2_ != want_l2 ||
        sized_k32_attr_ != want_k32 ||
        sized_wide_attr_ != v2_wide_attr_seen_ ||
        sized_w64_compact_ != want_w64_compact ||
        sized_w64_frg_aliased_ != want_w64_frg_alias ||
        sized_w64_tile_aliased_ != want_w64_tile_alias;
    bool can_relayout_inplace = false;
    if (fast_ && sized_fast_ && !sized_.empty() && !out_changed &&
        cap.x <= alloc_render_.x && cap.y <= alloc_render_.y &&
        !v2_arena_deferred_reclaim_ && layout_mode_changed) {
        const I2 apad_chk = {(cap.x + 31) & ~31, (cap.y + 31) & ~31};
        const size_t arp_chk = size_t(cap.x) * cap.y;
        const size_t need_arena = want_w64_compact
            ? w64_compact_layout_for(want_w64_tile_alias ? rp : arp_chk, ip, 0,
                                     w64_->s.arena().addr, w64_->s.arena().size,
                                     want_w64_frg_alias, w64_frg_off, w64_fb_off,
                                     want_w64_tile_alias, w64_tile_off, w64_mvf_off)
            : fast_layout_for(apad_chk, arp_chk, ip, 0, want_dec0, want_l2, want_k32);
        if (want_w64_compact && need_arena == 0) {
            if (!arena_.addr || arena_.size <= (16ull << 20)) {
                can_relayout_inplace = true;
            }
        } else if (arena_.addr && arena_.size >= need_arena + 64 &&
                   (!want_w64_compact || arena_.size <= need_arena + (16ull << 20))) {
            can_relayout_inplace = true;
        }
    }
    const bool need_alloc = sized_.empty() || out_changed || sized_fast_ != fast_ ||
                            sized_hist_rw_opt_ != want_hist_rw ||
                            (layout_mode_changed && !can_relayout_inplace) ||
                            v2_arena_deferred_reclaim_ ||
                            cap.x > alloc_render_.x || cap.y > alloc_render_.y;
    last_resize_allocated_ = need_alloc || need_hist;
    if (!out_changed && need_alloc) {
        nr_frame_ = ~0ull;
        tl_last_ = to_last_ = tl_opt_last_ = tl_opt_bound_this_frame_ = false;
    }
    if (render_changed || need_alloc || can_relayout_inplace) deep_since_ = 0;
    if (need_alloc) {
        for (auto& b : sized_) dev_->destroy(b);
        sized_.clear();
        for (auto& i : pmv2_img_) dev_->destroy(i);
        dev_->destroy(hidden_img_);
        dev_->destroy(down_img_);
        dev_->destroy(pdst_img_);
        hist_rw_opt_ = false;
        pmv2_[0] = pmv2_[1] = {};
        hidden_[0] = hidden_[1] = {};
        down_[0] = down_[1] = {};
        pdst_ = {};
        alloc_render_ = cap;
        alloc_output_ = output;
        const I2 apad = {(cap.x + 31) & ~31, (cap.y + 31) & ~31};
        const size_t arp = size_t(cap.x) * cap.y;
        // Create OPTIMAL RW-image history surfaces BEFORE begin_batch() so Vulkan create_rw_image()
        // can safely submit its one-shot layout-clear on cmd_.
        if (want_hist_rw) {
            pmv2_img_[0] = dev_->create_rw_image(uint32_t(cap.x), uint32_t(cap.y), VK_FORMAT_R16G16B16A16_SFLOAT);
            pmv2_img_[1] = dev_->create_rw_image(uint32_t(cap.x), uint32_t(cap.y), VK_FORMAT_R16G16B16A16_SFLOAT);
            hidden_img_  = dev_->create_rw_image(uint32_t(cap.x), uint32_t(cap.y), VK_FORMAT_R8G8B8A8_SNORM);
            down_img_    = dev_->create_rw_image(uint32_t(ds_.x),  uint32_t(ds_.y),  VK_FORMAT_A2B10G10R10_UNORM_PACK32);
            pdst_img_    = dev_->create_rw_image(uint32_t(ds2_.x), uint32_t(ds2_.y), VK_FORMAT_A2B10G10R10_UNORM_PACK32);
            if (pmv2_img_[0].img && pmv2_img_[1].img && hidden_img_.img && down_img_.img && pdst_img_.img) {
                // Bind permanent sampled slots [2..6] ONCE in resize() (zero per-frame sampled table rewrites).
                dev_->set_texture(2u, pmv2_img_[0], hist_smp_);
                dev_->set_storage_image(2u, pmv2_img_[0]);
                dev_->set_texture(3u, pmv2_img_[1], hist_smp_);
                dev_->set_storage_image(3u, pmv2_img_[1]);
                dev_->set_texture(4u, hidden_img_, hist_smp_);
                dev_->set_storage_image(4u, hidden_img_);
                dev_->set_texture(5u, down_img_, hist_smp_);
                dev_->set_storage_image(5u, down_img_);
                dev_->set_texture(6u, pdst_img_, hist_smp_);
                dev_->set_storage_image(6u, pdst_img_);
                hist_rw_opt_ = true;
            } else {
                for (auto& im : pmv2_img_) dev_->destroy(im);
                dev_->destroy(hidden_img_);
                dev_->destroy(down_img_);
                dev_->destroy(pdst_img_);
            }
        }
        auto S = [&](size_t n) { Buffer b = make(n); sized_.push_back(b); return b; };
        const bool use_batch = !dev_->creates_zeroed_buffers();
        if (use_batch) dev_->begin_batch();
        struct BatchScope {
            Gpu* d;
            ~BatchScope() {
                if (d) {
                    try { d->end_batch(); } catch (...) {}
                }
            }
        } batch{use_batch ? dev_ : nullptr};
        if (fast_) {
            if (want_w64_compact) {
                const size_t compact_bytes = w64_compact_layout_for(
                    want_w64_tile_alias ? rp : arp, ip, 0,
                    w64_->s.arena().addr, w64_->s.arena().size,
                    want_w64_frg_alias, w64_frg_off, w64_fb_off,
                    want_w64_tile_alias, w64_tile_off, w64_mvf_off);
                arena_ = compact_bytes ? S(compact_bytes) : Buffer{};
            } else {
                arena_ = S(fast_layout_for(apad, arp, ip, 0, want_dec0, want_l2, want_k32));
            }
        } else {
            for (int s = 0; s < 6; ++s) {
                I2 z = shr(apad, s);
                size_t px = size_t(z.x) * z.y;
                int C = w_->enc[s].b.C, Co = w_->enc[s].Co;
                enc_l_[s].tensor = S(px * C), enc_l_[s].dfn = S(px * 8);
                enc_l_[s].pooled = s ? S(px / 4 * std::max(Co, 32)) : Buffer{};
                enc_l_[s].dfn_pool = S(px / 4 * 8);
            }
            for (int l = 0; l < 5; ++l) {
                I2 z = shr(apad, l);
                size_t px = size_t(z.x) * z.y;
                dec0_l_[l].tensor = S(px * w_->dec0[l].b.C);
                dec1_l_[l].tensor = l ? S(px * w_->dec1[l].b.C) : Buffer{};
                dec1_l_[l].dfn = S(px * 8);
            }
            // 48 fp16 attributes per image pixel
            attr_ = S(arp * 96), img_ = S(size_t(apad.x) * apad.y * 8);
        }
        ero_ = S(arp * 4), nond_ = S(arp * 4);
        for (int i = 0; i < 2; ++i) expo_[i] = S(4);
        if (!hist_rw_opt_) {
            for (int i = 0; i < 2; ++i) pmv2_[i] = S(arp * 8);
            // read before this frame's write (enc0_attr; the head and the post write them later): one buffer for both
            hidden_[0] = hidden_[1] = S(arp * 4), down_[0] = down_[1] = S(size_t(ds_.x) * ds_.y * 4);
            pdst_ = S(size_t(ds2_.x) * ds2_.y * 4);
        }
        acc_ = S(16), blk_ = S(16);
        if (!fast_) {
            tile_ = S(arp * 24);
            fix_ = S(post_fix_bytes(internal_)), frg_ = S(ip * 4), fb_ = S(ip * 2);
            ajab_ = S(arp * 4), mvf_ = S(arp * 4), aniso_ = S(arp * 8);
        }
        prm_ = S(kBlockBytes + 64 + sizeof(GuideTable));
        attr_wide_ = {};
        for (int i = 0; i < 2; ++i) deep_t_[i] = deep_d_[i] = {};
        for (int i = 0; i < 6; ++i) p_enc_[i] = {};
        for (int i = 0; i < 5; ++i) p_dec0_[i] = p_dec1_[i] = {};
        batch.d = nullptr;
        if (use_batch) dev_->end_batch();
        sized_fast_ = fast_;
        sized_hist_rw_opt_ = want_hist_rw;
        sized_dec0_half_ = want_dec0;
        sized_v2_l2_ = want_l2;
        sized_k32_attr_ = want_k32;
        sized_wide_attr_ = v2_wide_attr_seen_;
        sized_w64_compact_ = want_w64_compact;
        sized_w64_frg_aliased_ = want_w64_frg_alias;
        sized_w64_tile_aliased_ = want_w64_tile_alias;
        v2_dec0_layout_active_ = fast_ && want_dec0;
        v2_l2_layout_active_ = fast_ && want_l2;
        v2_arena_used_ = false;
        v2_arena_deferred_reclaim_ = false;
    } else if (can_relayout_inplace) {
        sized_dec0_half_ = want_dec0;
        sized_v2_l2_ = want_l2;
        sized_k32_attr_ = want_k32;
        sized_wide_attr_ = v2_wide_attr_seen_;
        sized_w64_compact_ = want_w64_compact;
        sized_w64_frg_aliased_ = want_w64_frg_alias;
        sized_w64_tile_aliased_ = want_w64_tile_alias;
        v2_dec0_layout_active_ = fast_ && want_dec0;
        v2_l2_layout_active_ = fast_ && want_l2;
    }
    if (fast_) {
        if (sized_w64_compact_ && w64_) {
            w64_compact_layout_for(rp, ip, arena_.addr,
                                   w64_->s.arena().addr, w64_->s.arena().size,
                                   sized_w64_frg_aliased_, w64_frg_off, w64_fb_off,
                                   sized_w64_tile_aliased_, w64_tile_off, w64_mvf_off);
        } else {
            fast_layout_for(pad_, rp, ip, arena_.addr, v2_dec0_layout_active_, v2_l2_layout_active_, sized_k32_attr_);
        }
    }
    if (cap_.enabled) {
        cap_.active_slot = -1;
        if ((need_alloc || need_hist) && cap_.io) {
            bool was_recording = false;
            bool wait_timed_out = false;
            {
                std::unique_lock<std::mutex> lock(cap_.io->mutex);
                was_recording = cap_.io->recording;
                if (was_recording) cap_.io->recording = false;
                if (cap_.io->io_pending > 0) {
                    const bool ready = cap_.io->cv.wait_for(
                        lock, std::chrono::milliseconds(cap_.wait_timeout_ms),
                        [&] { return cap_.io->io_pending == 0 || cap_.io->stop; });
                    if (!ready && cap_.io->io_pending > 0 && !cap_.io->stop) {
                        wait_timed_out = true;
                        cap_.io->io_error = true;
                        cap_.io->io_error_logged = true;
                    }
                }
            }
            if (was_recording || wait_timed_out) {
                // Output resolution or backing buffer allocation changed: abort active clip explicitly.
                // Intra-capacity DRS render changes (!need_alloc) keep recording seamlessly per-frame.
                // Note: resize() never frees cap_.ring[*].buf so any IoQueued buffers remain valid.
                char msg[256];
                if (wait_timed_out) {
                    std::snprintf(msg, sizeof msg,
                                  "[openrr capture] clip_%04u aborted on resize: capture writer timed out after %u ms\n",
                                  cap_.clip_id, cap_.wait_timeout_ms);
                } else {
                    std::snprintf(msg, sizeof msg,
                                  "[openrr capture] clip_%04u aborted at frame %u/%u: output/capacity resized (%dx%d -> %dx%d)\n",
                                  cap_.clip_id, cap_.clip_frame, cap_.clip_frames, render.x, render.y, output.x, output.y);
                }
                cap_.active_clip_dir.clear();
                cap_debug_log(msg);
#ifdef _WIN32
                if (cap_.start_frame < 0) {
                    Beep(440, 60);
                    Beep(440, 60);
                }
#endif
            }
            cap_maybe_report_clip();
        }
    }
    hist_transitioned_ = false;
    hist_rw_used_this_frame_ = false;
    fresh_net_ = true;
    if (need_alloc || out_changed || need_hist || frame_ == 0) fresh_post_ = true;
}

EncBlockPC Engine::block_pc(const StageWeights& s, const StageBufs& b, uint64_t x, uint64_t y, I2 size, I2 shift) const {
    return EncBlockPC{x, y, b.in_a.addr, b.in_b.addr, b.out.addr, b.out_b.addr, b.fc1.addr, b.fc1_b.addr, b.fc2.addr, b.fc2_b.addr,
                      b.bias.addr, size, shift, s.b.ls, (size.x + shift.x + 7) / 8, masks_.addr};
}

void Engine::record(const EngineFrame& f, const Guides& g, uint64_t out) {
    struct CombinedScope {
        bool& flag;
        ~CombinedScope() { flag = false; }
    } scope{in_combined_record_};
    in_combined_record_ = true;
    record_net(f, g);
    record_post(f, out);
}

void Engine::record_net(const EngineFrame& f, const Guides& g, uint64_t dfn_out, uint32_t dfn_pitch, DfnEdit edit, bool dfn_half) {
    hist_transitioned_ = false;
    if (f.render.x != render_.x || f.render.y != render_.y || f.output.x != output_.x || f.output.y != output_.y)
        throw std::runtime_error("Engine::record: sizes changed without resize()");
    last_frame_diag_ = {};
    last_frame_diag_.edit = edit;
    Gpu& d = *dev_;
    if (w64_ && w64_->s.poll_spin_diag(d)) {
        fresh_net_ = true;
        fresh_post_ = true;
    }
    const Kernels& K = *k_;
    const Weights& W = *w_;
    bool reset_net = f.reset || fresh_net_;
    const bool reset_post = f.reset || fresh_post_;
    const bool clear_post_state = fresh_post_ || (fresh_net_ && f.reset);
    const int cur = int(frame_ & 1), old = cur ^ 1;
    const bool odd = (frame_ & 1) != 0;
    frame_lite_ = lite_on_ && lk_ && fast_;
    const I2 sh_enc = odd ? I2{6, 2} : I2{2, 6}, sh_a = odd ? I2{0, 4} : I2{4, 0}, sh_b = odd ? I2{4, 0} : I2{0, 4};
    const bool dg = g.direct && direct_guides_ok();

    // Unified pre-frame kernel & Arena eligibility resolution (BEFORE recording any GPU commands):
    // guarantees Arena layout and dispatch NEVER disagree across Lite startup, late optional guides,
    // DfnEdit, display_history, ONRCAP, or odd-resolution/supersampling frames (0 mid-frame throw).
    static_assert(offsetof(Enc0AttrPC, ds) == 80 && offsetof(Enc0AttrPC, ds2) == 88 && offsetof(Enc0AttrPC, ds2_size) == 176,
                  "Enc0AttrPC ds/ds2 offsets must match spirv_enc0_attr_no_ds2");
    const std::string fx = sfx();
    std::string attr_k = dg ? "d3d_enc0_attr_f" : "enc0_attr" + fx;
    std::string stage_k = "enc0_stage_32_64" + fx;
    const bool want_wide = f.depth_of_field || f.responsivity;
    const bool has_opt_attr = want_wide || f.sss || f.color_before_transparency;
    const bool v2_stock_enc2 = v2_active() && v2_stock_enc2_;
    const bool v2_stock_enc3 = v2_active() && v2_stock_enc3_;
    const bool v2_stock_dec0 = v2_active() && v2_stock_dec0_;
    const bool v2_hfa_dec0 = v2_active() && v2_hfa_dec0_;
    const bool v2_hfa_dec1_only = v2_active() && v2_hfa_dec1_only_;
    const bool v2_enc2_relu = v2_active() && v2_enc2_relu_;
    const bool v2_l0_mlp_relu = v2_active() && v2_l0_mlp_relu_;
    const bool wide = want_wide && fast_ && K.has(attr_k + "_w") && K.has(stage_k + "_w");
    if (wide) attr_k += "_w", stage_k += "_w";
    if (v2_l0_mlp_relu && frame_lite_ && lk_ && lk_->has(stage_k + "_relu")) stage_k += "_relu";
    const bool pair_lite = frame_lite_ && lk_ && lk_->has(attr_k) && lk_->has(stage_k);
    const bool pair_e8 = pair_lite && fp8_ok_;
    const std::string attr_k32s_k = v2_k32_sss_
        ? (dg ? "d3d_enc0_attr_f_k32sss" : "enc0_attr_f_k32sss")
        : (dg ? "d3d_enc0_attr_f_k32steady" : "enc0_attr_f_k32steady");
    std::string k32_k = "enc0_stage_32_64_k32" + fx;
    if (v2_l0_mlp_relu && frame_lite_ && lk_ && lk_->has(k32_k + "_relu")) k32_k += "_relu";
    const bool k32_opt_fallback = v2_k32_sss_ ? (want_wide || f.color_before_transparency) : has_opt_attr;
    const bool use_k32_steady = v2_k32_steady_ && pair_e8 && !k32_opt_fallback && !cap_.enabled &&
                                embed_w_k32steady_.addr != 0 && lk_->has(attr_k32s_k) && lk_->has(k32_k);
    // Defer legacy Wave32 enc0_attr lookup until the Wave32 branch so W64 frames never require/dereference it.
    auto resolve_attr_kernel = [&]() -> const Kernel& {
        return use_k32_steady ? (*lk_)[attr_k32s_k] : (pair_lite ? *lk_ : K)[attr_k];
    };

    const bool use_v2_l2_req = want_v2_l2_layout();
    const bool use_v2_l3 = want_v2_l3_active();
    const bool post_will_be_lite = frame_lite_ && fast_ && sampler_ && hist_img_[0].img && hist_img_[1].img &&
                                   int64_t(f.render.x) * 3 <= int64_t(internal_.x) * 2 &&
                                   int64_t(f.render.y) * 3 <= int64_t(internal_.y) * 2 &&
                                   lk_ && lk_->has("post_f");
    const bool w64_fid_frame = !frame_lite_ && w64_fidelity_enabled() && fast_ && !cap_.enabled;
    const bool post_will_be_tile16 = post_will_be_lite ||
                                     (w64_fid_frame && w64_fidelity_post_ready() && sampler_ &&
                                      hist_img_[0].img && hist_img_[1].img &&
                                      int64_t(f.render.x) * 3 <= int64_t(internal_.x) * 2 &&
                                      int64_t(f.render.y) * 3 <= int64_t(internal_.y) * 2);
    const bool can_dec0_half = v2_dec0_half_ && !v2_stock_dec0 && post_will_be_lite && !cap_.enabled &&
                               edit == DfnEdit::none && !display_history() &&
                               lk_->has(v2_dec0_kernel()) && v2_dec0_wb_.addr != 0;

    if (fast_) {
        bool need_relayout = false;
        if (v2_dec0_layout_active_ && !can_dec0_half) {
            v2_dec0_layout_active_ = false;
            sized_dec0_half_ = false;
            planned_edit_ = edit;
            need_relayout = true;
        }
        if (v2_l2_layout_active_ && !use_v2_l2_req) {
            v2_l2_layout_active_ = false;
            sized_v2_l2_ = false;
            need_relayout = true;
        }
        if (pair_e8 && !use_k32_steady && sized_k32_attr_) {
            v2_wide_attr_seen_ = true;
            sized_k32_attr_ = false;
            need_relayout = true;
        }
        if (need_relayout && !sized_w64_compact_) {
            const I2 apad = {(alloc_render_.x + 31) & ~31, (alloc_render_.y + 31) & ~31};
            const size_t arp = size_t(alloc_render_.x) * alloc_render_.y;
            const size_t rp = size_t(f.render.x) * f.render.y;
            const size_t ip = size_t(internal_.x) * internal_.y;
            const size_t need_bytes = fast_layout_for(apad, arp, ip, 0,
                                                      v2_dec0_layout_active_, v2_l2_layout_active_, sized_k32_attr_);
            if (arena_.size < need_bytes) {
                if (!v2_arena_used_) {
                    for (auto it = sized_.begin(); it != sized_.end(); ++it) {
                        if (it->addr == arena_.addr) {
                            dev_->destroy(*it);
                            sized_.erase(it);
                            break;
                        }
                    }
                } else {
                    v2_arena_deferred_reclaim_ = true;
                }
                arena_ = make(need_bytes);
                sized_.push_back(arena_);
            }
            if (!v2_arena_deferred_reclaim_) sized_wide_attr_ = v2_wide_attr_seen_;
            fast_layout_for(pad_, rp, ip, arena_.addr,
                            v2_dec0_layout_active_, v2_l2_layout_active_, sized_k32_attr_);
        }
    }
    const bool use_v2_l2 = v2_l2_layout_active_ && use_v2_l2_req;
    const bool use_v2_dec0 = v2_dec0_layout_active_ && can_dec0_half;

    if (clear_post_state) {
        memcpy(prev_w2v_, f.world_to_view, sizeof prev_w2v_);
        memcpy(prev_v2c_, f.view_to_clip, sizeof prev_v2c_);
        prev_jitter_[0] = prev_jitter_[1] = 0;
        prev_render_ = f.render;
    }
    // without matrices: identity view and a plain perspective, so the reflection vectors stay finite
    const float ident[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const float persp[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, -0.1f, 0};
    const float* w2v = zero_matrix(f.world_to_view) ? ident : f.world_to_view;
    const float* pw2v = zero_matrix(prev_w2v_) ? ident : prev_w2v_;
    const float* v2c = zero_matrix(f.view_to_clip) ? persp : f.view_to_clip;
    const float* pv2c = zero_matrix(prev_v2c_) ? persp : prev_v2c_;
    float pj[2] = {prev_jitter_[0], prev_jitter_[1]};
    if (!clear_post_state && prev_render_.x > 0 && prev_render_.y > 0 &&
        (prev_render_.x != f.render.x || prev_render_.y != f.render.y)) {
        pj[0] *= float(f.render.x) / float(prev_render_.x);
        pj[1] *= float(f.render.y) / float(prev_render_.y);
    }
    float mvo[2] = {0, 0};
    for (int i = 0; i < 2 && f.mv_jittered && !reset_post; ++i)
        if (f.mv_scale[i] != 0.0f) mvo[i] = (f.jitter[i] - pj[i]) / f.mv_scale[i];
    Enc0BlockInput bi{f.render, internal_, ds_, {f.jitter[0], f.jitter[1]}, {pj[0], pj[1]},
                      {f.mv_scale[0], f.mv_scale[1]}, {mvo[0], mvo[1]}, w2v, v2c, pw2v, pv2c, W.enc0_scalars, f.depth_sign};
    auto blk = enc0_block(bi);
    // Pre-check Wave64 eligibility & resolve stage kernels BEFORE arena/hist demotion or GPU uploads.
    const bool w64_want = w64_ && w64_->s.w64_active() && fast_ && !cap_.enabled &&
                          (w64_->s.w64_fidelity_enabled() ? !frame_lite_ : frame_lite_);
    // Construct optional guide table (OPT_*, 64 bytes right after the 1088-byte block) ahead of AE so non-empty
    // tables merge into a single prm_ upload, eliminating the mid-frame transfer + wide barrier pair.
    // Wave64 enc0 natively consumes DOF/RESP without legacy Wave32 _w kernels.
    const uint64_t opt_keep = (!fast_ || wide || w64_want) ? 1ull : 0ull;
    const uint64_t opt_tab[8] = {f.responsivity * opt_keep, f.color_before_transparency, f.depth_of_field * opt_keep,
                                 f.specular_motion, f.no_hit ? 1ull : 0ull};
    const bool has_opt_tab = (opt_tab[0] | opt_tab[1] | opt_tab[2] | opt_tab[3] | opt_tab[4]) != 0;
    static_assert(sizeof(blk) == kBlockBytes);
    static_assert(sizeof(GuideTable) % 4 == 0);
    const uint64_t gtab_addr = prm_.addr + kBlockBytes + sizeof opt_tab;
    const bool w64_d3d_ok = w64_want && dg && (dynamic_cast<D3dDevice*>(&d) == nullptr || static_cast<D3dDevice*>(&d)->views());
    w64::W64NetInputs w64_in{
        f, g,
        fast_, frame_lite_, cap_.enabled, reset_net, has_opt_tab,
        w64_d3d_ok, false /* mv_is_display_res: runtime ingests/scales MVs to render size */,
        post_will_be_tile16,
        display_history(), deep_on_, deep_mode_, edit, dfn_out, frame_,
        pad_, internal_, ds_, ds2_,
        {pj[0], pj[1]}, {mvo[0], mvo[1]},
        w2v, v2c, pw2v, pv2c, W.enc0_scalars,
        gtab_addr, pmv2_[old].addr, hidden_[old].addr, hidden_[cur].addr,
        down_[old].addr, pdst_.addr, blk_.addr, prm_.addr, tab_.addr, lut_.addr,
        pmv2_[cur].addr, ero_.addr, nond_.addr,
        tile_.addr, mvf_.addr, aniso_.addr, ajab_.addr, dec1_l_[0].dfn.addr,
        hist_rw_opt_,
        hist_rw_opt_ ? &pmv2_img_[cur] : nullptr,
        hist_rw_opt_ ? &hidden_img_ : nullptr,
        hist_rw_opt_ ? &down_img_ : nullptr,
        hist_rw_opt_ ? &pdst_img_ : nullptr,
    };
    const char* w64_reject_reason = "";
    bool w64_can_run = w64_want && w64_->s.can_run_frame(w64_in, &w64_reject_reason);
    // Fail-closed: when W64 is active and requested for this frame (explicit non-W64 paths like
    // capture / fidelity / gfx11 have !w64_want), refuse silent fallback to Wave32.
    if (w64_want && !w64_can_run) {
        throw std::runtime_error(std::string("Engine::record_net: Wave64 rejected active frame (") +
                                 (w64_reject_reason && *w64_reject_reason ? w64_reject_reason : "unknown") + ")");
    }
    if (w64_can_run) {
        w64::W64EngineState::ResolvedKernels rk{};
        if (!w64_->s.resolve_frame_kernels(w64_in, rk)) {
            throw std::runtime_error("Engine::record_net: Wave64 stage " +
                                     std::to_string(rk.missing_stage) + " kernel missing");
        }
    }
    auto demote_hist_rw_to_bda = [&] {
        if (!hist_rw_opt_) return;
        const size_t arp = size_t(alloc_render_.x) * alloc_render_.y;
        auto S_lazy = [&](size_t n) {
            Buffer b = dev_->create(n + 64);
            sized_.push_back(b);
            return b;
        };
        for (int i = 0; i < 2; ++i)
            if (!pmv2_[i].addr) pmv2_[i] = S_lazy(arp * 8);
        if (!hidden_[0].addr) hidden_[0] = hidden_[1] = S_lazy(arp * 4);
        if (!down_[0].addr) down_[0] = down_[1] = S_lazy(size_t(ds_.x) * ds_.y * 4);
        if (!pdst_.addr) pdst_ = S_lazy(size_t(ds2_.x) * ds2_.y * 4);
        hist_rw_opt_ = false;
        sized_hist_rw_opt_ = false;
        reset_net = true;
        fresh_net_ = true;
        w64_in.reset_net = true;
        w64_in.pm1_addr = pmv2_[old].addr;
        w64_in.hidden_old_addr = hidden_[old].addr;
        w64_in.hidden_cur_addr = hidden_[cur].addr;
        w64_in.down_old_addr = down_[old].addr;
        w64_in.ds2_addr = pdst_.addr;
        w64_in.pmv2_cur_addr = pmv2_[cur].addr;
        w64_in.hist_rw_opt = false;
        w64_in.pmv2_cur_img = w64_in.hidden_img = w64_in.down_img = w64_in.pdst_img = nullptr;
    };
    if (hist_rw_opt_ && (!w64_can_run || edit != DfnEdit::none || cap_.enabled || display_history() || !fast_ || !sampler_)) {
        if (edit != DfnEdit::none) planned_edit_ = edit;
        demote_hist_rw_to_bda();
        w64_reject_reason = "";
        w64_can_run = w64_want && w64_->s.can_run_frame(w64_in, &w64_reject_reason);
        if (w64_want && !w64_can_run) {
            throw std::runtime_error(std::string("Engine::record_net: Wave64 rejected frame after hist_rw demotion (") +
                                     (w64_reject_reason && *w64_reject_reason ? w64_reject_reason : "unknown") + ")");
        } else if (w64_can_run) {
            w64::W64EngineState::ResolvedKernels rk{};
            if (!w64_->s.resolve_frame_kernels(w64_in, rk)) {
                throw std::runtime_error("Engine::record_net: Wave64 stage " +
                                         std::to_string(rk.missing_stage) + " kernel missing");
            }
        }
    }
    const bool w64_need_full_arena =
        sized_w64_compact_ &&
        (!w64_can_run || dfn_out != 0 || edit != DfnEdit::none || !post_will_be_tile16 ||
         cap_.enabled || display_history());
    if (w64_need_full_arena) {
        if (edit != DfnEdit::none) planned_edit_ = edit;
        const I2 apad = {(alloc_render_.x + 31) & ~31, (alloc_render_.y + 31) & ~31};
        const size_t arp = size_t(alloc_render_.x) * alloc_render_.y;
        const size_t rp = size_t(f.render.x) * f.render.y;
        const size_t ip = size_t(internal_.x) * internal_.y;
        const size_t need_bytes = fast_layout_for(apad, arp, ip, 0,
                                                  v2_dec0_layout_active_, v2_l2_layout_active_, sized_k32_attr_);
        if (arena_.size < need_bytes) {
            if (arena_.addr) {
                if (!v2_arena_used_) {
                    for (auto it = sized_.begin(); it != sized_.end(); ++it) {
                        if (it->addr == arena_.addr) {
                            dev_->destroy(*it);
                            sized_.erase(it);
                            break;
                        }
                    }
                } else {
                    v2_arena_deferred_reclaim_ = true;
                }
            }
            arena_ = dev_->create(need_bytes + 64);
            sized_.push_back(arena_);
        }
        sized_w64_compact_ = false;
        sized_w64_frg_aliased_ = false;
        sized_w64_tile_aliased_ = false;
        if (!v2_arena_deferred_reclaim_) sized_wide_attr_ = v2_wide_attr_seen_;
        fast_layout_for(pad_, rp, ip, arena_.addr,
                        v2_dec0_layout_active_, v2_l2_layout_active_, sized_k32_attr_);
        w64_in.tile_addr = tile_.addr;
        w64_in.mvf_addr = mvf_.addr;
        w64_in.aniso_addr = aniso_.addr;
        w64_in.ajab_addr = ajab_.addr;
        w64_in.dfn_out_addr = dec1_l_[0].dfn.addr;
    }
    {
        auto* dx_batch = dynamic_cast<D3dDevice*>(&d);
        struct StagedBatchScope {
            D3dDevice* dx;
            bool active;
            ~StagedBatchScope() {
                if (dx && active) dx->abort_staged_batch();
            }
            void finish() {
                if (dx && active) {
                    active = false;
                    dx->end_staged_batch();
                }
            }
        } staged_scope{dx_batch, dx_batch != nullptr};
        if (dx_batch) dx_batch->begin_staged_batch();
        if (clear_post_state) {
            // AE clears its own sum and counter only when the last workgroup sees the expected count.
            d.fill(acc_, 0, 16, 0);
            d.fill(expo_[old], 0, 4, 0);
        }
        if (dg) {
            alignas(8) uint8_t prm_data[kBlockBytes + sizeof opt_tab + sizeof(GuideTable)];
            memcpy(prm_data, blk.data(), kBlockBytes);
            if (has_opt_tab) memcpy(prm_data + kBlockBytes, opt_tab, sizeof opt_tab);
            else memset(prm_data + kBlockBytes, 0, sizeof opt_tab);
            memcpy(prm_data + kBlockBytes + sizeof opt_tab, g.direct, sizeof(GuideTable));
            d.update(prm_, 0, sizeof prm_data, prm_data);
        } else if (has_opt_tab) {
            alignas(8) uint8_t prm_data[kBlockBytes + sizeof opt_tab];
            memcpy(prm_data, blk.data(), kBlockBytes);
            memcpy(prm_data + kBlockBytes, opt_tab, sizeof opt_tab);
            d.update(prm_, 0, sizeof prm_data, prm_data);
        } else {
            d.update(prm_, 0, kBlockBytes, blk.data());
        }
        if (w64_ && (w64_can_run || (w64_->s.post_turns_active() && post_will_be_tile16))) {
            w64_->s.upload_params_and_clears(d, w64_in, w64_can_run);
        }
        staged_scope.finish();
    }
    if (w64_can_run && (!w64_ || !w64_->s.has_prepared())) {
        throw std::runtime_error("Engine::record_net: Wave64 prepare_net failed after kernel resolution");
    }
    hist_rw_used_this_frame_ = hist_rw_opt_ && w64_can_run;
    tl_opt_bound_this_frame_ = false;
    if (hist_rw_used_this_frame_) {
        const bool img_out = out_image_ && k_->has("d3d_downsample") && k_->has("d3d_downsample_tl");
        const bool has_tl = f.transparency || (img_out && f.transparency_view);
        const bool want_tl_opt = wants_tl_hist_opt(
            f.render, img_out, has_tl, f.transparency_motion != 0, f.transparency_opacity != 0, edit);
        // Transition Point 1 (pre-pooled_history2 / pre-d3d_ae):
        // Populate views slots 17..25 (b1[1]=pmv2_cur UAV, b1[2]=tlh_cur UAV, b2[0..4]=pm1/hidden/ds/ds2/pmv2_cur SRVs,
        // b2[5]=tlh_old SRV, b3=smp) strictly BEFORE d3d_ae (Vulkan vk.cpp immutability invariant), and batch all initial transitions.
        if (auto* dx = dynamic_cast<D3dDevice*>(&d)) {
            const bool have_tl_opt = want_tl_opt && ensure_tlh_opt(d, f.output);
            if (dx->views()) {
                const Image* srvs[5] = {&pmv2_img_[old], &hidden_img_, &down_img_, &pdst_img_, &pmv2_img_[cur]};
                dx->write_views_hist(srvs, pmv2_img_[cur],
                                     (have_tl_opt && img_out) ? &tlh_opt_[old] : nullptr,
                                     (have_tl_opt && img_out) ? &tlh_opt_[cur] : nullptr);
            }
            if (have_tl_opt && !img_out) {
                dx->set_texture(7u, tlh_opt_[old], hist_smp_);
                dx->set_storage_image(7u, tlh_opt_[cur]);
            }
            Image* imgs[9] = {&down_img_, &pdst_img_, &pmv2_img_[old], &pmv2_img_[cur], &hidden_img_, nullptr, nullptr, nullptr, nullptr};
            bool fw[9]     = {false,      true,       false,           true,            false,        false,   true,    false,   true};
            uint32_t n_tr  = 5u;
            if (hist_opt_ && fast_ && sampler_ && hist_img_[0].img && hist_img_[1].img) {
                imgs[n_tr] = &hist_img_[old]; fw[n_tr++] = false;
                imgs[n_tr] = &hist_img_[cur]; fw[n_tr++] = true;
                hist_transitioned_ = true;
            }
            if (have_tl_opt && (!img_out || dx->views())) {
                imgs[n_tr] = &tlh_opt_[old]; fw[n_tr++] = false;
                imgs[n_tr] = &tlh_opt_[cur]; fw[n_tr++] = true;
                tl_opt_bound_this_frame_ = true;
            }
            dx->transition_rw_images(imgs, fw, n_tr);
        } else if (auto* vk = dynamic_cast<Device*>(&d)) {
            const bool need_views_hist = w64_in.d3d_direct_ok ||
                (out_image_ && k_->has("d3d_downsample_tl") && (f.transparency || f.transparency_view));
            if (need_views_hist) {
                if (!vk->has_views_set())
                    throw std::runtime_error("Engine::record_net: hist_rw_opt active with direct views but no active Vulkan view set");
                if (!vk->views_hist_ready() || (want_tl_opt && img_out && !vk->views_tl_ready() && !vk->views_sealed())) {
                    if (vk->views_sealed())
                        throw std::runtime_error("Engine::record_net: Vulkan view set sealed before hist slots populated");
                    bind_vk_views_hist(*vk, want_tl_opt && img_out);
                }
                if (!vk->views_hist_ready())
                    throw std::runtime_error("Engine::record_net: Vulkan hist view slots incomplete after bind");
            } else if (vk->has_views() && (!vk->views_hist_ready() || (want_tl_opt && img_out && !vk->views_tl_ready()))) {
                bind_vk_views_hist(*vk, want_tl_opt && img_out);
            }
            if (want_tl_opt) {
                if (img_out) {
                    if (vk->views_tl_ready() && tlh_opt_[0].view && tlh_opt_[1].view)
                        tl_opt_bound_this_frame_ = true;
                } else if (ensure_tlh_opt(d, f.output) && tlh_opt_[0].view && tlh_opt_[1].view) {
                    vk->set_texture(7u, tlh_opt_[old], hist_smp_);
                    vk->set_storage_image(7u, tlh_opt_[cur]);
                    tl_opt_bound_this_frame_ = true;
                }
            }
            if (hist_opt_ && fast_ && sampler_ && hist_img_[0].img && hist_img_[1].img) {
                hist_transitioned_ = true;
            }
        }
    }

    // the small levels (enc2 .. dec2_1) on row flags instead of barriers (the _fl kernels), while level 2 has at most
    // 240 window rows (onr_flow.glsl FLOW_ROWS; the shifts add at most one)
    bool flow = !w64_can_run && flow_on_ && fast_ && !use_v2_l2 && !use_v2_l3 && (pad_.y >> 2) / 8 + 1 <= 240;
    if (flow) flow = has_flow_kernels();
    // the deep levels from an earlier frame (set_deep): reuse skips them this frame, late reads the previous frame's
    const int DL = deep_level_;
    bool reuse = false, late = false, half_active = false;
    int dw = 0, dr = 0;
    if (!w64_can_run && frame_lite_ && deep_on_ && deep_mode_) {
        const I2 apad = {(alloc_render_.x + 31) & ~31, (alloc_render_.y + 31) & ~31};
        if (deep_mode_ <= 3) {
            if (!deep_t_[0].addr) {
                const I2 z = shr(apad, DL);
                const size_t px = size_t(z.x) * z.y;
                for (int i = 0; i < (deep_mode_ >= 2 ? 2 : 1); ++i)
                    deep_t_[i] = dev_->create(px * (DL == 5 ? W.enc[5].b.C : W.dec1[DL].b.C) + 64), deep_d_[i] = dev_->create(px * 8 + 64), sized_.push_back(deep_t_[i]), sized_.push_back(deep_d_[i]);
                deep_wrote_ = deep_wb_[0] = deep_wb_[1] = ~0ull;
            }
        } else if (deep_mode_ == 5) {
            if (!p_enc_[DL].tensor.addr) {
                uint64_t m5_bytes = 0;
                auto add_b = [&](size_t bytes) { Buffer b = dev_->create(bytes); sized_.push_back(b); m5_bytes += uint64_t(b.size); return b; };
                for (int s = DL; s <= 5; ++s) {
                    const I2 z = shr(apad, s);
                    const size_t px = size_t(z.x) * z.y;
                    p_enc_[s].tensor = add_b(px * W.enc[s].b.C + 64);
                    p_enc_[s].dfn = add_b(px * 8 + 64);
                    if (s < 5) {
                        p_enc_[s].pooled = add_b((px / 4) * std::max(W.enc[s].Co, 32) + 64);
                        p_enc_[s].dfn_pool = add_b((px / 4) * 8 + 64);
                    }
                }
                for (int l = DL; l <= 4; ++l) {
                    const I2 z = shr(apad, l);
                    const size_t px = size_t(z.x) * z.y;
                    p_dec0_[l].tensor = (l == 3 && use_v2_l3) ? Buffer{} : add_b(px * W.dec0[l].b.C + 64);
                    p_dec1_[l].tensor = add_b(px * W.dec1[l].b.C + 64);
                    p_dec1_[l].dfn = add_b(px * 8 + 64);
                }
                if (use_v2_l2 || use_v2_l3 || v2_deep_relu_) {
                    diag_log("[openrr v2] Mode 5 lazy persistent alloc=%llu B (DL=%d p_dec0_3=%d b1p_bytes=%llu)",
                             (unsigned long long)m5_bytes, DL, (DL <= 3 && !use_v2_l3) ? 1 : 0,
                             (unsigned long long)last_b1p_bytes_);
                }
                deep_wrote_ = ~0ull;
            }
        }
        if (reset_net) deep_since_ = 0;
        const bool can = deep_wrote_ != ~0ull && !reset_net && deep_since_ >= uint64_t(deep_guard_);
        if (deep_mode_ == 1) {
            reuse = can && frame_ - deep_wrote_ < uint64_t(deep_period_);
        } else if (deep_mode_ == 2) {
            late = can && frame_ - deep_wrote_ == 1, dw = cur, dr = late ? old : cur;
        } else if (deep_mode_ == 3) {
            // two frames run, then each of the next two reads the one two frames before it (same window shifts)
            dw = dr = cur;
            reuse = !reset_net && deep_since_ >= uint64_t(deep_guard_) && ((frame_ >> 1) & 1) && deep_wb_[cur] == frame_ - 2;
            if (!reuse) deep_wb_[cur] = frame_;
        } else if (deep_mode_ == 5) {
            // Half-Band alternating top/bottom refresh on levels DL..5 (0-ULP neutral when !half_active)
            half_active = can;
            flow = false;
        }
        ++deep_since_;
        if (!reuse) deep_wrote_ = frame_;
        if (late) flow = false;   // (measurements: the regrouped order has no row flags yet)
    }
    // measurements (ONR_RR_DEEP_PART): only the tensor (1) or only the DFN image (2) read from the earlier frame
    const int drt = deep_part_ == 2 ? dw : dr, drd = deep_part_ == 1 ? dw : dr;
    if (flow && reuse) {
        // a skipped level's row flags read as done: the first decoder kernel that runs waits on the slot before it
        // (three fills that do not overlap: nothing orders them)
        const size_t sl = size_t(DL == 5 ? 3 : DL == 4 ? 5 : 7) * 1280 * 4;
        d.fill_async(flow_, 0, sl, 0);
        d.fill_async(flow_, sl, 1280 * 4, 1);
        d.fill_async(flow_, sl + 1280 * 4, 10 * 1280 * 4 - sl - 1280 * 4, 0);
    } else if (flow) {
        d.fill_async(flow_, 0, 10 * 1280 * 4, 0);
    }

    // launches 0 and 1: DownsampledHistory2 and the exposure (one dispatch; its last block leaves acc_ at +0)
    // Skip pooled_history2 on reset frames (reset_net: enc0 never reads ds2; TP1/TP2 pdst_img_ invariant matches frame 0)
    // or when the selected enc0_attr kernel object was compiled with LT_ATTR_NODS2.
    const bool ds2 = w64_can_run || !resolve_attr_kernel().no_ds2;
    last_ds2_ran_ = !reset_net && ds2;
    if (last_ds2_ran_) {
        const PooledHistory2PC ph_pc{
            hist_rw_used_this_frame_ ? 0ull : down_[old].addr,
            hist_rw_used_this_frame_ ? 0ull : pdst_.addr,
            ds_, ds2_
        };
        (frame_lite_ && lk_ && lk_->has("pooled_history2") ? *lk_ : K).pooled_history2(d, ph_pc);
    }
    AePC ae{dg ? gtab_addr : g.color, acc_.addr, f.render, {0, 0}, {f.render.x - 1, f.render.y - 1}, expo_[cur].addr, expo_[old].addr, blk_.addr,
            float(1.0 / (429496.71875 * double(f.render.x) * double(f.render.y))), reset_post ? 1u : 0u,
            uint32_t(div_up(f.render.x, 16) * div_up(f.render.y, 16))};
    d.dispatch(K[dg ? "d3d_ae" : "ae"], &ae, sizeof ae, div_up(f.render.x, 16), div_up(f.render.y, 16));
    if (w64_can_run) {
        const w64::W64NetResult wres = w64_->s.record_net(d, w64_in);
        if (!wres.ran) {
            throw std::runtime_error("Engine::record_net: Wave64 record_net failed unexpectedly");
        }
        tile_late_ = wres.tile_late;
        tile16_ = wres.tile16;
        last_frame_diag_.w64_ran = true;
        last_frame_diag_.w64_fidelity = wres.w64_fidelity;
        last_frame_diag_.w64_flow = wres.flow;
        last_frame_diag_.chain_mask = wres.chain_mask;
        last_frame_diag_.dec0_2win = wres.dec0_2win;
        last_frame_diag_.hist_opt = hist_opt_;
        last_frame_diag_.hist_rw_opt = hist_rw_used_this_frame_;
        last_frame_diag_.enc0_stem = wres.enc0_stem ? wres.enc0_stem : "";
        last_frame_diag_.dec0_1_stem = wres.dec0_1_stem ? wres.dec0_1_stem : "";
        last_frame_diag_.degrade_reason = "";
        if (dfn_out) {
            DfnExportPC e{dec1_l_[0].dfn.addr, blk_.addr, dfn_out, f.render, pad_.x, dfn_pitch, dfn_half ? 1u : 0u};
            d.dispatch((frame_lite_ && lk_ && lk_->has("dfn_export") ? *lk_ : K)["dfn_export"], &e, sizeof e, div_up(f.render.x, 16), div_up(f.render.y, 16));
        }
        v2_arena_used_ = true;
        return;
    }
    if (w64_) w64_->s.invalidate_mode5();
    if (!w32_trunk_uploaded_) {
        throw std::runtime_error("Engine::record_net: Wave32 path entered without uploaded Wave32 trunk weights");
    }
    if (sized_w64_compact_) {
        throw std::runtime_error("Engine::record_net: Wave32 entry on compact W64 arena");
    }
    if (hist_rw_opt_) {
        throw std::runtime_error("Engine::record_net: Wave32 entry with hist_rw_opt active");
    }
    last_frame_diag_.w64_ran = false;
    last_frame_diag_.w64_flow = flow;
    last_frame_diag_.chain_mask = 0u;
    last_frame_diag_.dec0_2win = false;
    last_frame_diag_.hist_opt = hist_opt_;
    last_frame_diag_.hist_rw_opt = false;
    last_frame_diag_.enc0_stem = use_k32_steady
        ? (dg ? "d3d_enc0_attr_f_k32" : "enc0_attr_f_k32")
        : (dg ? (wide ? "d3d_enc0_attr_f_w" : "d3d_enc0_attr_f")
              : (fast_ ? (wide ? "enc0_attr_f_w" : "enc0_attr_f") : "enc0_attr"));
    last_frame_diag_.dec0_1_stem = use_v2_dec0
        ? v2_dec0_kernel()
        : (frame_lite_ ? "dec_head_32_64_lt" : (fast_ ? "dec_head_32_64_f" : "dec_head_32_64"));
    last_frame_diag_.degrade_reason = cap_.enabled ? "capture" : (!fast_ ? "fidelity" : "");
    d.barrier();

    // rr2_enc0
    const Kernel& attr_kernel = resolve_attr_kernel();
    auto dims = [](const BlockWeights& b) { return std::to_string(b.C) + "_" + std::to_string(b.X); };
    Enc0AttrPC a{g.color, g.albedo, g.spec, g.normals, g.rough, g.depth, g.mv, g.hit, pmv2_[old].addr, hidden_[old].addr,
                 down_[old].addr, pdst_.addr, blk_.addr, prm_.addr, tab_.addr, attr_.addr, pmv2_[cur].addr, ero_.addr, nond_.addr,
                 img_.addr, f.render, ds_, ds2_, reset_net ? 1u : 0u, pad_, internal_, f.disocclusion, f.sss, lut_.addr, uint32_t(frame_ % 8)};
    if (dg) {
        // d3d_enc0_attr_f: dwords 0..3 unused, the guide table in place of spec
        a.color = a.albedo = a.normals = a.rough = a.depth = a.mv = a.hit = 0;
        a.spec = gtab_addr;
    }
    // the optional guide table after the block (enc0_attr.comp, OPT_*), uploaded together with blk above when
    // non-empty; attributes 32 / 33 need the 64-byte record in the fast mode, without its kernels those two guides are left out
    {
        if (has_opt_tab) a.hist_off |= 2u;
        if (wide && !pair_e8) {
            const I2 apad = {(alloc_render_.x + 31) & ~31, (alloc_render_.y + 31) & ~31};
            // Wide attributes must not relocate views inside the lifetime arena.
            if (!attr_wide_.addr) {
                attr_wide_ = dev_->create(size_t(apad.x) * apad.y * 64 + 64);
                sized_.push_back(attr_wide_);
            }
            a.attr = attr_wide_.addr;
        }
    }
    const bool reset_k32 = !use_k32_steady && reset_net && pair_e8 && !wide && lk_->has(k32_k) && !f.sss && !f.color_before_transparency && !f.depth_of_field && !f.responsivity;
    if (reset_k32) a.hist_off |= 4u;
    const uint32_t attr_wg = attr_kernel.local_size_x ? attr_kernel.local_size_x : 64u;
    const I2 attr_g = grid(pad_.x * 8 / int(attr_wg), pad_.y / 8);
    d.dispatch(attr_kernel, &a, sizeof a, uint32_t(attr_g.x), uint32_t(attr_g.y));
    d.barrier();
    if (cap_.enabled) {
        const Buffer& cap_attr_src = (wide && !pair_e8) ? attr_wide_ : attr_;
        const uint32_t cap_attr_stride = pair_e8 ? ((reset_k32 || use_k32_steady) ? 32u : 48u) : (fast_ ? (wide ? 64u : 48u) : 96u);
        const uint32_t cap_attr_bytes = pair_e8 ? uint32_t(size_t(pad_.x) * pad_.y * ((reset_k32 || use_k32_steady) ? 32u : 48u))
                                                : (fast_ ? uint32_t(size_t(pad_.x) * pad_.y * (wide ? 64u : 48u))
                                                         : uint32_t(size_t(f.render.x) * f.render.y * 96u));
        cap_begin_frame(f, reset_post, pair_e8, wide, reset_k32 || use_k32_steady, cap_attr_src, cap_attr_stride, cap_attr_bytes, cur, old);
    }
    {
        const StageWeights& s = W.enc[0];
        const StageBufs& b = enc_[0];
        Enc0StagePC e{};
        e.s = EncStagePC{block_pc(s, b, 0, enc_l_[0].tensor.addr, pad_, sh_enc), b.dfn_w.addr, b.dfn_b.addr,
                         use_k32_steady ? embed_w_k32steady_.addr : embed_w_.addr,
                         (use_k32_steady && embed_b_k32steady_.addr) ? embed_b_k32steady_.addr : embed_b_.addr,
                         img_.addr, enc_l_[0].dfn.addr, enc_l_[0].dfn_pool.addr, 0, s.s_dfn, I2{}};
        e.attr = a.attr, e.lut = lut_.addr, e.frame8 = uint32_t(frame_ % 8), e.img_h = f.render.y, e.img_w = f.render.x;
        const I2 g0 = windows(e.s.b);
        d.dispatch((pair_lite ? *lk_ : K)[(reset_k32 || use_k32_steady) ? k32_k : stage_k], &e, sizeof e, uint32_t(g0.x), uint32_t(g0.y));
        d.barrier();
    }
    // enc1..enc5
    const bool deep = frame_lite_ && deep_on_ && deep_mode_;
    const bool deep_half = deep && (deep_mode_ == 5);
    const bool use_hfa = frame_lite_ && (headfa_4dec_ || v2_hfa_dec0) && lk_;
    const bool use_slim = frame_lite_ && slim_.enabled;
    const char* slim_enc_k = v2_l1_qk_ ? "enc_slim_1p_4w_shqk" : "enc_slim_1p_4w";
    const char* slim_dec_k = v2_l1_qk_ ? "dec_slim_1p_4w_nolf_shqk" : "dec_slim_1p_4w_nolf";
    if (use_slim && (!lk_ || !lk_->has(slim_enc_k) || !lk_->has(slim_dec_k))) {
        throw std::runtime_error("L1 slim slim weights active but slim kernels are not loaded");
    }
    const bool odd_frame = (frame_ & 1u) != 0u;
    auto half_patch = [&](EncBlockPC& b, int* out_rows = nullptr) -> I2 {
        const int nwx_base = b.nwx;
        const int nwy = (b.size.y + b.shift.y + 7) / 8;
        if (!half_active) {
            if (out_rows) *out_rows = nwy;
            return windows(b);
        }
        const bool top = (frame_ & 1) == 0;
        const int mid_y = b.size.y / 2;
        const int wy0 = top ? 0 : std::max(0, (mid_y + b.shift.y) / 8);
        const int wy1 = top ? std::min(nwy, (mid_y + b.shift.y + 7) / 8) : nwy;
        const int rows = std::max(0, wy1 - wy0);
        b.nwx = nwx_base | (wy0 << 16);
        if (out_rows) *out_rows = rows;
        return {nwx_base * rows, 1};
    };
    auto enc_k = [&](int s, bool fl) {
        const StageWeights& sw = W.enc[s];
        const StageBufs& b = enc_[s];
        // When L2-1P runs full-frame at s==2, its outputs reside in transient enc_l_[2] even at DL==2.
        const bool prev_is_v2_l2 = (s == 3 && use_v2_l2 && !v2_stock_enc2);
        const Level& lo = (!prev_is_v2_l2 && deep_half && (s - 1) >= DL) ? p_enc_[s - 1] : enc_l_[s - 1];
        const Level& dst = (deep_half && s >= DL) ? p_enc_[s] : enc_l_[s];
        uint64_t x = s == 1 ? lo.tensor.addr : lo.pooled.addr;
        EncStagePC p{block_pc(sw, b, x, dst.tensor.addr, shr(pad_, s), s == 5 ? sh_a : sh_enc), b.dfn_w.addr, b.dfn_b.addr,
                     b.mrg_w.addr, b.mrg_b.addr, lo.dfn_pool.addr, dst.dfn.addr, dst.dfn_pool.addr, dst.pooled.addr,
                     sw.s_dfn, s == 1 ? pad_ : I2{}};
        if (fl) p.b.mask = flow_.addr;
        if (deep && deep_mode_ <= 3 && DL == 5 && s == 5) p.b.y = deep_t_[dw].addr, p.dfn_out = deep_d_[dw].addr;
        const I2 groups = (deep_half && s >= DL) ? half_patch(p.b) : windows(p.b);
        std::string kn = "enc_stage_" + dims(sw.b) + "_" + std::to_string(sw.Co) + (fl ? "_fl" : fx);
        if (v2_enc2_relu && frame_lite_ && !fl && s == 2 && lk_ && lk_->has(kn + "_relu")) kn += "_relu";
        if (v2_deep_relu_ && frame_lite_ && !fl && s >= 4 && lk_ && lk_->has(kn + "_relu")) kn += "_relu";
        run(d, kn, &p, sizeof p, groups);
    };
    // decN_0 over the tensor bt of the level below, decN_1 over its DFN image bd
    auto up_k = [&](int l, bool fl, uint64_t bt) {
        I2 z = shr(pad_, l);
        const StageWeights& s0 = W.dec0[l];
        const uint64_t enc_t = (deep_half && l >= DL) ? p_enc_[l].tensor.addr : enc_l_[l].tensor.addr;
        const uint64_t dst_t = (deep_half && l >= DL) ? p_dec0_[l].tensor.addr : dec0_l_[l].tensor.addr;
        DecUpPC u{block_pc(s0, dec0_[l], enc_t, dst_t, z, sh_a), bt, dec0_[l].up_w.addr,
                  dec0_[l].up_b.addr, shr(z, 1), s0.s98, 0};
        // dec0_1 reads the rows and columns of its windows below (out_w, out_h); the dec0_0 windows past them are skipped
        // (live_h packs live_h in bits 0..15 and live_w in bits 16..31; 0 in either half means unclipped).
        const int lh = std::max(8 * ((f.render.y + sh_b.y + 7) / 8) - sh_b.y, sh_b.y + 1);
        const int lw = std::max(8 * ((f.render.x + sh_b.x + 7) / 8) - sh_b.x, sh_b.x + 1);
        if (!l) {
            const int clh = (lh < z.y && lh < 65536) ? lh : 0;
            const int clw = (lw < z.x && lw < 65536) ? lw : 0;
            u.live_h = clh | (clw << 16);
        }
        if (fl) u.b.mask = flow_.addr;
        int rows = 0;
        const I2 groups = (deep_half && l >= DL) ? half_patch(u.b, &rows) : windows(u.b);
        if (deep_half && l >= DL && half_active && l >= 1) u.live_h = rows;
        std::string kn = "dec_up_" + dims(s0.b) + "_" + std::to_string(s0.Cp) + (fl ? "_fl" : fx);
        if (use_hfa && !fl && l <= 1 && lk_->has(kn + "_hfa")) kn += "_hfa";
        if (v2_l0_mlp_relu && frame_lite_ && !fl && l == 0 && lk_ && lk_->has(kn + "_relu")) kn += "_relu";
        if (v2_deep_relu_ && frame_lite_ && !fl && l >= 4 && lk_ && lk_->has(kn + "_relu")) kn += "_relu";
        run(d, kn, &u, sizeof u, groups);
    };
    auto dfn_k = [&](int l, bool fl, uint64_t bd) {
        I2 z = shr(pad_, l);
        const StageWeights& s1 = W.dec1[l];
        DecDfnPC p{};
        const uint64_t src_t = (deep_half && l >= DL) ? p_dec0_[l].tensor.addr : dec0_l_[l].tensor.addr;
        const uint64_t dst_t = l ? ((deep_half && l >= DL) ? p_dec1_[l].tensor.addr : dec1_l_[l].tensor.addr) : 0;
        const uint64_t skip_d = (deep_half && l >= DL) ? p_enc_[l].dfn.addr : enc_l_[l].dfn.addr;
        const uint64_t dst_d = (deep_half && l >= DL) ? p_dec1_[l].dfn.addr : dec1_l_[l].dfn.addr;
        p.b = block_pc(s1, dec1_[l], src_t, dst_t, z, sh_b);
        p.dfn_w = dec1_[l].dfn_w.addr, p.dfn_b = dec1_[l].dfn_b.addr;
        p.below = bd, p.skip = skip_d, p.dfn_out = dst_d;
        p.lo_size = shr(z, 1), p.s_dfn = s1.s_dfn, p.out_h = l ? z.y : f.render.y;
        std::string kn = (l ? "dec_dfn_" : "dec_head_") + dims(s1.b) + (fl ? "_fl" : fx);
        const bool use_hfa_dfn = use_hfa || (frame_lite_ && v2_hfa_dec1_only && l == 0 && lk_);
        if (use_hfa_dfn && !fl && l <= 1 && lk_->has(kn + "_hfa")) kn += "_hfa";
        if (v2_l0_mlp_relu && frame_lite_ && !fl && l == 0 && lk_ && lk_->has(kn + "_relu")) kn += "_relu";
        if (v2_deep_relu_ && frame_lite_ && !fl && l >= 4 && lk_ && lk_->has(kn + "_relu")) kn += "_relu";
        if (!l) {
            p.ajab = ajab_.addr, p.mvf = mvf_.addr, p.hidden = hidden_[cur].addr, p.aniso = aniso_.addr;
            p.k_scale = W.head_k_scale, p.k_tanh = W.head_k_tanh, p.out_w = f.render.x;
            // _lt/_lx/_hfa_lt dec_head kernels emit compact 16 B/px tiles (LT_TILE16) paired with post_f_lt/lx.
            // Defer to post_tile (24 B/px) whenever the frame needs 24 B/px (DfnEdit, display_history, ONRCAP,
            // or non-lite post fallback), or on a loop edit.
            const bool head_is_lite = frame_lite_ && lk_ && lk_->has(kn);
            const bool post_will_be_lite = frame_lite_ && fast_ && sampler_ && hist_img_[0].img && hist_img_[1].img &&
                                           f.render.x * 3 <= internal_.x * 2 && f.render.y * 3 <= internal_.y * 2 &&
                                           lk_ && lk_->has("post_f");
            const bool can_tile16 = head_is_lite && post_will_be_lite && !cap_.enabled &&
                                    edit == DfnEdit::none && !display_history();
            tile_late_ = (edit == DfnEdit::loop) || (head_is_lite && !can_tile16);
            tile16_ = !tile_late_ && can_tile16;
            p.tile = tile_late_ ? 0 : tile_.addr;
            // with the tile written, only the export reads the DFN image
            if (fast_ && p.tile && !dfn_out) p.dfn_out = 0;
        }
        if (fl) p.b.mask = flow_.addr;
        if (deep && deep_mode_ <= 3 && l == DL) p.b.y = deep_t_[dw].addr, p.dfn_out = deep_d_[dw].addr;
        const I2 groups = (deep_half && l >= DL) ? half_patch(p.b) : windows(p.b);
        run(d, kn, &p, sizeof p, groups);
    };
    int l_next = 4;
    uint64_t bt = (deep_half && 5 >= DL) ? p_enc_[5].tensor.addr : enc_l_[5].tensor.addr;
    uint64_t bd = (deep_half && 5 >= DL) ? p_enc_[5].dfn.addr : enc_l_[5].dfn.addr;
    if (late && DL == 4 && deep_pair_ && !use_v2_l2 && !use_v2_l3) {
        // the deep levels beside the two decoder levels above them, which read the previous frame's level 4: no kernel of
        // a pair reads what the other writes, so each pair runs without a barrier inside (the deep one launched first)
        for (int s = 1; s <= 3; ++s) {
            if (s == 1 && use_slim) record_slim_enc1(d, odd_frame);
            else enc_k(s, false), d.barrier();
        }
        enc_k(4, false), up_k(3, false, deep_t_[dr].addr), d.barrier();
        enc_k(5, false), dfn_k(3, false, deep_d_[dr].addr), d.barrier();
        up_k(4, false, bt), up_k(2, false, dec1_l_[3].tensor.addr), d.barrier();
        dfn_k(4, false, bd), dfn_k(2, false, dec1_l_[3].dfn.addr), d.barrier();
        bt = dec1_l_[2].tensor.addr, bd = dec1_l_[2].dfn.addr;
        l_next = 1;
    } else if (late && DL == 5 && deep_pair_ && !use_v2_l2 && !use_v2_l3) {
        // enc5 beside dec4_0, which reads the previous frame's enc5 (dec4_1 too)
        for (int s = 1; s <= 4; ++s) {
            if (s == 1 && use_slim) record_slim_enc1(d, odd_frame);
            else enc_k(s, false), d.barrier();
        }
        enc_k(5, false), up_k(4, false, deep_t_[dr].addr), d.barrier();
        dfn_k(4, false, deep_d_[dr].addr), d.barrier();
        bt = dec1_l_[4].tensor.addr, bd = dec1_l_[4].dfn.addr;
        l_next = 3;
        flow = false;
    } else {
        for (int s = 1; s <= 5; ++s) {
            if (reuse && s >= DL) break;
            if (s == 1 && use_slim) {
                record_slim_enc1(d, odd_frame);
                continue;
            }
            if (s == 2 && use_v2_l2 && !v2_stock_enc2) {
                record_v2_enc2(d, odd_frame);
                continue;
            }
            if (s == 3 && use_v2_l3 && !v2_stock_enc3) {
                const bool l3_persist = deep_half && 3 >= DL;
                const Level& l2_src = (!(use_v2_l2 && !v2_stock_enc2) && deep_half && 2 >= DL) ? p_enc_[2] : enc_l_[2];
                record_v2_enc3(d, odd_frame, l2_src, l3_persist, l3_persist && half_active && v2_l3_mode_ == 1);
                continue;
            }
            const bool fl = flow && s >= 2;
            enc_k(s, fl);
            // before a skipped level the decoder no longer waits for this one through the levels between: a barrier
            if (!fl || (reuse && s == DL - 1)) d.barrier();
        }
        if (deep && deep_mode_ <= 3 && DL == 5) bt = deep_t_[drt].addr, bd = deep_d_[drd].addr;
    }
    // dec4..dec0
    for (int l = l_next; l >= 0; --l) {
        if (reuse && l >= DL) {
            if (l == DL) bt = deep_t_[dr].addr, bd = deep_d_[dr].addr;
            continue;
        }
        if (l == 3 && use_v2_l3) {
            const bool l3_persist = deep_half && 3 >= DL;
            const bool deep_save = deep && deep_mode_ <= 3 && DL == 3;
            record_v2_dec3(d, bt, bd, l3_persist, l3_persist && half_active && v2_l3_mode_ == 1,
                           deep_save ? deep_t_[dw].addr : 0ull, deep_save ? deep_d_[dw].addr : 0ull);
            bt = deep_save ? deep_t_[drt].addr : (l3_persist ? p_dec1_[3].tensor.addr : dec1_l_[3].tensor.addr);
            bd = deep_save ? deep_d_[drd].addr : (l3_persist ? p_dec1_[3].dfn.addr : dec1_l_[3].dfn.addr);
            continue;
        }
        if (l == 2 && use_v2_l2) {
            record_v2_dec2(d, bt, bd);
            bt = dec1_l_[2].tensor.addr;
            bd = dec1_l_[2].dfn.addr;
            continue;
        }
        if (l == 1 && use_slim) {
            record_slim_dec1(d, odd_frame, bt, bd);
            bt = dec1_l_[1].tensor.addr;
            bd = dec1_l_[1].dfn.addr;
            continue;
        }
        if (l == 0 && use_v2_dec0) {
            tile_late_ = false;
            tile16_ = true;
            record_v2_dec0_half(d, bt, bd, dfn_out ? dec1_l_[0].dfn.addr : 0ull, cur);
            d.barrier();
            continue;
        }
        const bool fl = flow && l >= 2;
        up_k(l, fl, bt);
        if (!fl) d.barrier();
        dfn_k(l, fl, bd);
        // dec2_1 ends the flow: everything after it reads behind a barrier
        if (!(fl && l >= 3)) d.barrier();
        bt = (deep_half && l >= DL) ? p_dec1_[l].tensor.addr : dec1_l_[l].tensor.addr;
        bd = (deep_half && l >= DL) ? p_dec1_[l].dfn.addr : dec1_l_[l].dfn.addr;
        if (deep && deep_mode_ <= 3 && l == DL) bt = deep_t_[drt].addr, bd = deep_d_[drd].addr;
    }
    if (cap_.enabled) cap_after_head(cur);
    if (dfn_out) {
        DfnExportPC e{dec1_l_[0].dfn.addr, blk_.addr, dfn_out, f.render, pad_.x, dfn_pitch, dfn_half ? 1u : 0u};
        d.dispatch((frame_lite_ && lk_->has("dfn_export") ? *lk_ : K)["dfn_export"], &e, sizeof e, div_up(f.render.x, 16), div_up(f.render.y, 16));
    }
    v2_arena_used_ = true;
}

void Engine::record_post(const EngineFrame& f, uint64_t out, DfnEdit edit, const DfnImport& in) {
    Gpu& d = *dev_;
    if (w64_ && w64_->s.poll_spin_diag(d)) {
        fresh_net_ = true;
        fresh_post_ = true;
    }
    const Kernels& K = *k_;
    const Weights& W = *w_;
    const bool reset_post = f.reset || fresh_post_;
    const int cur = int(frame_ & 1), old = cur ^ 1;
    const bool hist_pre_transitioned = hist_transitioned_;
    hist_transitioned_ = false;
    const bool use_hist_rw = hist_rw_used_this_frame_;
    hist_rw_used_this_frame_ = false;
    if (!in.src) edit = DfnEdit::none;
    // loop: the edit goes into the DFN itself, then the tile is built from it; display: into the tile's three free
    // halves, after the tile (the head's or post_tile's)
    DfnImportPC im{in.src, blk_.addr, dec1_l_[0].dfn.addr, tile_.addr, f.render, pad_.x, in.pitch, in.fmt, edit == DfnEdit::display ? 1u : 0u};
    auto import = [&] {
        d.dispatch((frame_lite_ && lk_ && lk_->has("dfn_import") ? *lk_ : K)["dfn_import"], &im, sizeof im, div_up(f.render.x, 16), div_up(f.render.y, 16));
        d.barrier();
    };
    if (edit == DfnEdit::loop) import();
    const bool post_tile16 = tile16_ && !tile_late_ && edit == DfnEdit::none;
    tile16_ = false;
    if (tile_late_ || edit == DfnEdit::loop) {
        K.post_tile(d, PostTilePC{dec1_l_[0].dfn.addr, ajab_.addr, aniso_.addr, tile_.addr, f.render, pad_.x});
        d.barrier();
        if (cap_.enabled) cap_after_post_tile();
    }
    tile_late_ = false;
    if (edit == DfnEdit::display) import();
    // post and downsample
    PostPC pp{};
    pp.tile = tile_.addr, pp.mvf = mvf_.addr, pp.hist_in = hist_[old].addr, pp.mv = pmv2_[cur].addr, pp.mv_eroded = ero_.addr;
    pp.mv_nondil = nond_.addr, pp.exposure = blk_.addr, pp.bicubic = bicubic_.addr, pp.hist_out = hist_[cur].addr;
    pp.out_rg = frg_.addr, pp.out_b = fb_.addr, pp.down = down_[cur].addr, pp.fix = fix_.addr;
    pp.gate_scale = W.post_gate;
    pp.scale[0] = float(f.render.x) / float(internal_.x), pp.scale[1] = float(f.render.y) / float(internal_.y);
    pp.offset[0] = f.jitter[0], pp.offset[1] = f.jitter[1];
    pp.inv_size[0] = 1.0f / float(internal_.x), pp.inv_size[1] = 1.0f / float(internal_.y);
    pp.lr_inv_size[0] = 1.0f / float(f.render.x), pp.lr_inv_size[1] = 1.0f / float(f.render.y);
    pp.size = internal_, pp.lr_size = f.render, pp.origin = {0, 0}, pp.end = internal_, pp.slice = internal_;
    pp.reset = reset_post ? 1u : 0u;
    if (hist_opt_ && (!fast_ || !sampler_))
        throw std::runtime_error("Engine::record_post: mode changed without resize()");
    // fast post: the history taps on the sampler (the same values as its hand blend)
    if (fast_ && sampler_ && hist_img_[0].img && hist_img_[1].img) {
        pp.reset |= 16u | uint32_t(old) << 5;
        if (hist_opt_) {
            if (!hist_pre_transitioned) {
                for (int i = 0; i < 2; ++i) {
                    d.set_texture(uint32_t(i), hist_img_[i], hist_smp_);
                    d.set_storage_image(uint32_t(i), hist_img_[i]);
                }
                if (auto* dx = dynamic_cast<D3dDevice*>(&d)) {
                    Image* imgs[2] = {&hist_img_[old], &hist_img_[cur]};
                    const bool fw[2] = {false, true};
                    dx->transition_rw_images(imgs, fw, 2u);
                } else {
                    d.transition_rw_image(hist_img_[old], false);
                    d.transition_rw_image(hist_img_[cur], true);
                }
            }
            pp.reset |= 128u;
        }
    }
    if (use_hist_rw) {
        pp.reset |= (uint32_t(old) << 5) | 256u;
    }
    // the mode's post has no hand blend of the history (LT_POST_HW) and keeps its group's tile texels in 16 x 26 of
    // shared memory (LT_POST_LDS: render up to 2/3 of internal, DLAA): without the sampler or above that, the other post
    const bool lite_post = frame_lite_ && (pp.reset & 16u) != 0u && f.render.x * 3 <= internal_.x * 2 && f.render.y * 3 <= internal_.y * 2;
    const bool w64_fid_post = !lite_post && !frame_lite_ && w64_fidelity_enabled() && w64_fidelity_post_ready() &&
                              (pp.reset & 16u) != 0u && f.render.x * 3 <= internal_.x * 2 && f.render.y * 3 <= internal_.y * 2;
    // display: the edit as a log delta over the network's display blend, with a history of its own; a frame without
    // an edit carries that history over
    if (edit == DfnEdit::display && !display_history()) {
        const size_t ip = size_t(internal_.x) * internal_.y * 4 + 64;
        for (auto& b : dh_) b = d.create(ip);   // never read before written: the first frame takes its own delta
        nr_frame_ = ~0ull;
    }
    const DownsamplePC ds{frg_.addr, fb_.addr, out, blk_.addr, internal_, f.output, {0, 0}, f.output, internal_, {0, internal_.x}};
    // out_image_: out is the origin x | y << 16 in the D3D12 output texture, written by the d3d_ variants
    const bool img = out_image_ && k_->has("d3d_downsample") && k_->has("d3d_downsample_tl");
    const bool tl = f.transparency || (img && f.transparency_view);
    const bool use_dlt = display_history() && edit != DfnEdit::loop;
    const bool tl_opt_ready = tl_opt_bound_this_frame_;
    tl_opt_bound_this_frame_ = false;
    last_frame_diag_.sampler = (pp.reset & 16u) != 0u;
    last_frame_diag_.hist_opt = (pp.reset & 128u) != 0u;
    last_frame_diag_.hist_rw_opt = use_hist_rw;
    last_frame_diag_.tl_active = tl;
    last_frame_diag_.tl_view = img && f.transparency_view != 0;
    last_frame_diag_.tl_hist_opt = false;
    last_frame_diag_.edit = edit;
    bool dtl_ready = false;
    DownsampleTlPC dtl{};
    auto tl_known_zero_enabled = []() -> bool {
        const char* v = std::getenv("ONR_RR_TL_KNOWN_ZERO");
        if (!v || !*v) return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    };
    auto prepare_tl_pc = [&](bool use_tl_opt) {
        if (dtl_ready) return;
        const uint32_t tiles_x = uint32_t(div_up(f.output.x, 16));
        const uint32_t tiles_y = uint32_t(div_up(f.output.y, 16));
        const size_t zero_bytes = size_t(tiles_x) * size_t(tiles_y) * sizeof(uint32_t);
        if (use_tl_opt) {
            // Retire BDA tlh_ on BDA -> OPTIMAL switch so only one backing stays resident.
            for (auto& b : tlh_)
                if (b.addr) d.destroy(b);
        } else {
            // Retire OPTIMAL tlh_opt_ on OPTIMAL -> BDA switch only when not bound/transitioned in this command list.
            if (!tl_opt_ready) {
                for (auto& im : tlh_opt_)
                    if (im.img) d.destroy(im);
            }
            if (!tlh_[0].addr)   // never read before written: zero dual allocation with tlh_opt_
                for (auto& b : tlh_) b = d.create(size_t(f.output.x) * f.output.y * 8 + 64);
        }
        if (!tlh_zero_[0].addr && zero_bytes > 0) {
            for (auto& b : tlh_zero_) b = d.create(zero_bytes + 64);
            tlh_zero_tiles_x_ = tiles_x;
            tlh_zero_bytes_ = zero_bytes;
            tlh_zero_epoch_[0] = tlh_zero_epoch_[1] = 1u;
            if (!d.creates_zeroed_buffers()) {
                for (auto& b : tlh_zero_) d.fill_async(b, 0, zero_bytes, 0u);
                d.barrier();
            }
        }
        // the parameters NGX gives the kernel (constant 0.25 weight and output / internal motion scale in its captures)
        dtl = DownsampleTlPC{ds, f.transparency, pmv2_[cur].addr,
                             use_tl_opt ? 0ull : tlh_[old].addr, use_tl_opt ? 0ull : tlh_[cur].addr, f.render};
        const float r[2] = {float(f.render.x), float(f.render.y)}, o[2] = {float(f.output.x), float(f.output.y)};
        const float ir[2] = {float(internal_.x), float(internal_.y)};
        for (int i = 0; i < 2; ++i) {
            dtl.scale[i] = r[i] / o[i], dtl.offset[i] = f.jitter[i], dtl.offset_out[i] = f.jitter[i] * (o[i] / r[i]);
            dtl.mv_scale[i] = o[i] / ir[i];
        }
        const bool tl_reset = reset_post || !tl_last_ || (use_tl_opt != tl_opt_last_);
        if (tl_reset) {
            bump_tlh_zero_epoch(d, 0);
            bump_tlh_zero_epoch(d, 1);
        }
        dtl.weight = 0.25f, dtl.reset = tl_reset ? 1u : 0u;
        if (use_hist_rw) dtl.reset |= 2u | (uint32_t(cur) << 2u);
        if (use_tl_opt) dtl.reset |= 8u;
        if (img) dtl.tl_view = f.transparency_view, dtl.tl_origin = f.transparency_origin;
        if (f.transparency_motion) {
            dtl.tlmv = f.transparency_motion, dtl.tlmv_size = f.transparency_motion_size;
            dtl.tlmv_scale[0] = f.mv_scale[0], dtl.tlmv_scale[1] = f.mv_scale[1];
        }
        if (f.transparency_opacity) {
            if (!toh_[0].addr)
                for (auto& b : toh_) b = d.create(size_t(f.output.x) * f.output.y * 8 + 64);
            dtl.op = f.transparency_opacity, dtl.op_hist_in = toh_[old].addr, dtl.op_hist_out = toh_[cur].addr;
            dtl.op_reset = (tl_reset || !to_last_) ? 1u : 0u;
        }
        dtl_ready = true;
    };
    if (w64_ && w64_->s.post_turns_active()) {
        if (!use_dlt && post_tile16 && ((lite_post && lk_ && lk_->has("post_f")) || w64_fid_post)) pp.reset |= 64u;
        const bool can_try_tl_turns =
            tl && !f.transparency_motion && !f.transparency_opacity &&
            !use_dlt && !cap_.enabled && fast_ &&
            ((lite_post && !w64_->s.config().post_f32) || w64_fid_post) &&
            w64_->s.has_tl_turns_kernel(img);
        const bool use_tl_opt = can_try_tl_turns && tl_opt_ready && tlh_opt_[0].img && tlh_opt_[1].img;
        if (can_try_tl_turns) prepare_tl_pc(use_tl_opt);
        const bool pass_tl_zero =
            can_try_tl_turns && dtl_ready && tl_known_zero_enabled() &&
            tlh_zero_[cur].addr != 0 && tlh_zero_tiles_x_ == uint32_t(div_up(f.output.x, 16)) &&
            ds.out_origin.x == 0 && ds.out_origin.y == 0 &&
            ds.out_end.x == ds.out_size.x && ds.out_end.y == ds.out_size.y;
        if (w64_->s.try_record_post_turns(d, pp, ds, fast_, lite_post, tl, use_dlt, cap_.enabled, img, frame_,
                                          dtl_ready ? &dtl : nullptr,
                                          f.transparency_motion != 0, f.transparency_opacity != 0,
                                          pass_tl_zero ? tlh_zero_[cur].addr : 0ull,
                                          pass_tl_zero ? tlh_zero_epoch_[cur] : 0u,
                                          pass_tl_zero ? tlh_zero_tiles_x_ : 0u)) {
            if (tl && !pass_tl_zero) bump_tlh_zero_epoch(d, cur);
            last_frame_diag_.post_turns = true;
            last_frame_diag_.tl_hist_opt = tl && use_tl_opt;
            w64_->s.record_spin_diag_copy(d, frame_);
            tl_last_ = tl;
            tl_opt_last_ = tl && use_tl_opt;
            to_last_ = tl_last_ && f.transparency_opacity != 0;
            memcpy(prev_w2v_, f.world_to_view, sizeof prev_w2v_);
            memcpy(prev_v2c_, f.view_to_clip, sizeof prev_v2c_);
            prev_jitter_[0] = f.jitter[0], prev_jitter_[1] = f.jitter[1];
            prev_render_ = f.render;
            fresh_net_ = false;
            fresh_post_ = false;
            ++frame_;
            return;
        }
    }
    last_frame_diag_.post_turns = false;
    if (w64_ && w64_->s.post_turns_active() &&
        (!last_frame_diag_.degrade_reason || !last_frame_diag_.degrade_reason[0])) {
        last_frame_diag_.degrade_reason =
            (tl && f.transparency_motion) ? "tl_mvec"
            : (tl && f.transparency_opacity) ? "tl_opacity"
            : (tl && w64_->s.config().post_f32 && !w64_fid_post) ? "tl_post_f32"
            : tl ? "tl"
            : use_dlt ? "display_history"
            : cap_.enabled ? "capture"
            : (edit != DfnEdit::none) ? "edit"
            : (!lite_post && !w64_fid_post) ? "non_lite_post"
            : "post_turns_unsupported";
    }
    if (use_dlt) {
        PostDltPC pn{pp, dh_[old].addr, dh_[cur].addr, dh_alpha_};
        if (nr_frame_ == ~0ull || nr_frame_ + 1 != frame_) pn.p.reset |= 4u;
        if (edit == DfnEdit::none) pn.p.reset |= 8u;
        (lite_post && lk_ && lk_->has("post_dlt_f") ? *lk_ : K).post_dlt(d, pn, fix_, fast_);
        nr_frame_ = frame_;
    } else if (w64_fid_post && post_tile16 && w64_) {
        pp.reset |= 64u;
        if (!w64_->s.try_record_post_standalone(d, pp)) {
            throw std::runtime_error("Engine::record_post: post_turns_fidelity missing for tile16 fallback");
        }
    } else {
        if (post_tile16 && lite_post && lk_ && lk_->has("post_f")) pp.reset |= 64u;
        (lite_post && lk_ && lk_->has("post_f") ? *lk_ : K).post(d, pp, fix_, fast_);
    }
    d.barrier();
    if (cap_.enabled) cap_after_post();
    if (tl && k_->has("downsample_tl")) {
        if (dtl_ready && (dtl.reset & 8u) != 0u) dtl_ready = false;
        prepare_tl_pc(false);
        bump_tlh_zero_epoch(d, cur);
        const std::string tlk = img ? "d3d_downsample_tl" : "downsample_tl";
        d.dispatch((frame_lite_ && lk_ && lk_->has(tlk) ? *lk_ : K)[tlk], &dtl, sizeof dtl, div_up(f.output.x, 16), div_up(f.output.y, 16));
    } else if (img) {
        d.dispatch((frame_lite_ && lk_ && lk_->has("d3d_downsample") ? *lk_ : K)["d3d_downsample"], &ds, sizeof ds, div_up(f.output.x, 16), div_up(f.output.y, 16));
    } else {
        (frame_lite_ && lk_ && lk_->has("downsample") ? *lk_ : K).downsample(d, ds);
    }
    if (w64_) w64_->s.record_spin_diag_copy(d, frame_);
    tl_last_ = tl;
    tl_opt_last_ = false;
    to_last_ = tl_last_ && f.transparency_opacity != 0;

    memcpy(prev_w2v_, f.world_to_view, sizeof prev_w2v_);
    memcpy(prev_v2c_, f.view_to_clip, sizeof prev_v2c_);
    prev_jitter_[0] = f.jitter[0], prev_jitter_[1] = f.jitter[1];
    prev_render_ = f.render;
    fresh_net_ = false;
    fresh_post_ = false;
    ++frame_;
}

namespace {

std::mutex g_cap_cfg_mutex;
CaptureConfig g_cap_cfg{};

std::string cap_trim_quotes(std::string s) {
    const auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s = s.substr(1, s.size() - 2);
        while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    }
    return s;
}

std::string cap_lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

#ifdef _WIN32
std::string cap_wstr_to_u8(const wchar_t* ws) {
    if (!ws || !*ws) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(size_t(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    return out;
}
#endif

std::string cap_env_u8(const char* name, const wchar_t* wname) {
#ifdef _WIN32
    (void)name;
    if (const wchar_t* wv = _wgetenv(wname); wv && *wv) return cap_trim_quotes(cap_wstr_to_u8(wv));
    return {};
#else
    (void)wname;
    if (const char* v = std::getenv(name); v && *v) return cap_trim_quotes(std::string(v));
    return {};
#endif
}

std::string cap_exe_stem_u8() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4] = {};
    const DWORD n = GetModuleFileNameW(nullptr, buf, DWORD(std::size(buf)));
    if (n > 0 && n < std::size(buf)) {
        std::filesystem::path p(buf);
        std::string stem = path_to_u8(p.stem());
        for (char& c : stem) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (uc < 32 || c == '<' || c == '>' || c == ':' || c == '"' || c == '/' || c == '\\' || c == '|' || c == '?' || c == '*')
                c = '_';
        }
        if (!stem.empty()) return stem;
    }
#endif
    return "game";
}

std::filesystem::path cap_clip_dir_path(const std::string& base_dir, uint32_t clip_id) {
    char name[32];
    std::snprintf(name, sizeof name, "clip_%04u", clip_id);
    return u8_to_path(base_dir) / name;
}

uint64_t cap_align256(uint64_t n) { return (n + 255ull) & ~255ull; }

bool cap_has_enough_space(const std::string& base_dir, uint64_t min_free_bytes, uint64_t& avail_out) {
    avail_out = 0;
    if (min_free_bytes == 0) return true;
    std::error_code ec;
    std::filesystem::path probe = u8_to_path(base_dir);
    std::filesystem::create_directories(probe, ec);
    ec.clear();
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        auto parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
        ec.clear();
    }
    if (probe.empty()) return false;
    const auto sp = std::filesystem::space(probe, ec);
    if (ec) return false;
    avail_out = static_cast<uint64_t>(sp.available);
    return avail_out >= min_free_bytes;
}

}  // namespace

void set_capture_config(const CaptureConfig& cfg) {
    std::lock_guard<std::mutex> lock(g_cap_cfg_mutex);
    g_cap_cfg = cfg;
}

CaptureConfig get_capture_config() {
    std::lock_guard<std::mutex> lock(g_cap_cfg_mutex);
    return g_cap_cfg;
}

void set_capture_log_cb(void (*cb)(const char*)) {
    g_cap_log_cb.store(cb, std::memory_order_release);
}

namespace {

bool parse_single_vk_token(const std::string& raw_tok, uint8_t& out_vk, std::string& out_name) {
    const std::string t = cap_lower(raw_tok);
    if (t.empty()) return false;
    if (t.size() == 1) {
        const unsigned char c = static_cast<unsigned char>(t[0]);
        if (c >= 'a' && c <= 'z') {
            out_vk = static_cast<uint8_t>('A' + (c - 'a'));
            out_name.assign(1, static_cast<char>(out_vk));
            return true;
        }
        if (c >= '0' && c <= '9') {
            out_vk = static_cast<uint8_t>(c);
            out_name.assign(1, static_cast<char>(c));
            return true;
        }
    }
    if (t.size() >= 2 && t[0] == 'f') {
        bool all_digits = true;
        for (size_t i = 1; i < t.size(); ++i)
            if (t[i] < '0' || t[i] > '9') all_digits = false;
        if (all_digits) {
            const long fn = std::strtol(t.c_str() + 1, nullptr, 10);
            if (fn >= 1 && fn <= 24) {
                out_vk = static_cast<uint8_t>(0x6F + fn);
                out_name = "F" + std::to_string(fn);
                return true;
            }
        }
    }
    if ((t.rfind("numpad", 0) == 0 && t.size() == 7 && t[6] >= '0' && t[6] <= '9') ||
        (t.rfind("num", 0) == 0 && t.size() == 4 && t[3] >= '0' && t[3] <= '9')) {
        const char d = t.back();
        out_vk = static_cast<uint8_t>(0x60 + (d - '0'));
        out_name = std::string("Numpad") + d;
        return true;
    }
    if (t.size() >= 3 && t[0] == '0' && t[1] == 'x') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(t.c_str() + 2, &end, 16);
        if (end && *end == '\0' && v >= 0x01 && v <= 0xFE) {
            out_vk = static_cast<uint8_t>(v);
            char buf[8];
            std::snprintf(buf, sizeof buf, "0x%02X", unsigned(out_vk));
            out_name = buf;
            return true;
        }
        return false;
    }
    struct KeyEntry { const char* alias; uint8_t vk; const char* canon; };
    static constexpr KeyEntry kTable[] = {
        {"ctrl", 0x11, "Ctrl"}, {"control", 0x11, "Ctrl"},
        {"lctrl", 0xA2, "LCtrl"}, {"lcontrol", 0xA2, "LCtrl"},
        {"rctrl", 0xA3, "RCtrl"}, {"rcontrol", 0xA3, "RCtrl"},
        {"shift", 0x10, "Shift"}, {"lshift", 0xA0, "LShift"}, {"rshift", 0xA1, "RShift"},
        {"alt", 0x12, "Alt"}, {"menu", 0x12, "Alt"},
        {"lalt", 0xA4, "LAlt"}, {"lmenu", 0xA4, "LAlt"},
        {"ralt", 0xA5, "RAlt"}, {"rmenu", 0xA5, "RAlt"},
        {"pause", 0x13, "Pause"},
        {"scrolllock", 0x91, "ScrollLock"}, {"scroll", 0x91, "ScrollLock"}, {"scrlk", 0x91, "ScrollLock"},
        {"printscreen", 0x2C, "PrintScreen"}, {"prtsc", 0x2C, "PrintScreen"}, {"prtscn", 0x2C, "PrintScreen"}, {"snapshot", 0x2C, "PrintScreen"},
        {"insert", 0x2D, "Insert"}, {"ins", 0x2D, "Insert"},
        {"delete", 0x2E, "Delete"}, {"del", 0x2E, "Delete"},
        {"home", 0x24, "Home"}, {"end", 0x23, "End"},
        {"pageup", 0x21, "PageUp"}, {"pgup", 0x21, "PageUp"},
        {"pagedown", 0x22, "PageDown"}, {"pgdn", 0x22, "PageDown"},
        {"up", 0x26, "Up"}, {"down", 0x28, "Down"}, {"left", 0x25, "Left"}, {"right", 0x27, "Right"},
        {"space", 0x20, "Space"}, {"tab", 0x09, "Tab"},
        {"enter", 0x0D, "Enter"}, {"return", 0x0D, "Enter"},
        {"backspace", 0x08, "Backspace"}, {"bksp", 0x08, "Backspace"},
        {"esc", 0x1B, "Esc"}, {"escape", 0x1B, "Esc"},
        {"capslock", 0x14, "CapsLock"}, {"caps", 0x14, "CapsLock"},
        {"numpad*", 0x6A, "Numpad*"}, {"num*", 0x6A, "Numpad*"}, {"multiply", 0x6A, "Numpad*"},
        {"add", 0x6B, "NumpadAdd"}, {"numadd", 0x6B, "NumpadAdd"}, {"numpadadd", 0x6B, "NumpadAdd"},
        {"numpad-", 0x6D, "Numpad-"}, {"num-", 0x6D, "Numpad-"}, {"subtract", 0x6D, "Numpad-"}, {"numsub", 0x6D, "Numpad-"}, {"numpadsub", 0x6D, "Numpad-"},
        {"numpad.", 0x6E, "Numpad."}, {"num.", 0x6E, "Numpad."}, {"decimal", 0x6E, "Numpad."},
        {"numpad/", 0x6F, "Numpad/"}, {"num/", 0x6F, "Numpad/"}, {"divide", 0x6F, "Numpad/"},
        {"`", 0xC0, "Grave"}, {"tilde", 0xC0, "Grave"}, {"grave", 0xC0, "Grave"},
        {"-", 0xBD, "Minus"}, {"minus", 0xBD, "Minus"},
        {"=", 0xBB, "Equals"}, {"equals", 0xBB, "Equals"}, {"plus", 0xBB, "Equals"},
        {"[", 0xDB, "["}, {"lbracket", 0xDB, "["},
        {"]", 0xDD, "]"}, {"rbracket", 0xDD, "]"},
        {"\\", 0xDC, "\\"}, {"backslash", 0xDC, "\\"},
        {";", 0xBA, "Semicolon"}, {"semicolon", 0xBA, "Semicolon"},
        {"'", 0xDE, "'"}, {"quote", 0xDE, "'"},
        {",", 0xBC, ","}, {"comma", 0xBC, ","},
        {".", 0xBE, "."}, {"period", 0xBE, "."},
        {"/", 0xBF, "/"}, {"slash", 0xBF, "/"},
    };
    for (const auto& e : kTable) {
        if (t == e.alias) {
            out_vk = e.vk;
            out_name = e.canon;
            return true;
        }
    }
    return false;
}

}  // namespace

ParsedCaptureHotkey parse_capture_hotkey(const std::string& spec) {
    auto make_default = [](bool fallback) {
        ParsedCaptureHotkey r;
        r.vks = {0x11, 0x10, 0x78};  // VK_CONTROL + VK_SHIFT + VK_F9
        r.canonical = kCaptureDefaultHotkey;
        r.used_fallback = fallback;
        return r;
    };
    const std::string trimmed = cap_trim_quotes(spec);
    if (trimmed.empty()) return make_default(false);

    ParsedCaptureHotkey out;
    size_t pos = 0;
    while (pos <= trimmed.size()) {
        const size_t plus = trimmed.find('+', pos);
        const std::string part = cap_trim_quotes(trimmed.substr(pos, plus == std::string::npos ? std::string::npos : plus - pos));
        uint8_t vk = 0;
        std::string canon;
        if (part.empty() || !parse_single_vk_token(part, vk, canon)) return make_default(true);
        if (std::find(out.vks.begin(), out.vks.end(), vk) == out.vks.end()) {
            if (out.vks.size() >= kCaptureMaxHotkeyKeys) return make_default(true);
            out.vks.push_back(vk);
            if (!out.canonical.empty()) out.canonical += '+';
            out.canonical += canon;
        }
        if (plus == std::string::npos) break;
        pos = plus + 1;
    }
    if (out.vks.empty()) return make_default(true);
    return out;
}

std::string resolve_capture_dir(const std::string& configured_dir) {
    const std::string cleaned = cap_trim_quotes(configured_dir);
    if (!cleaned.empty() && cap_lower(cleaned) != "auto") return cleaned;
    std::string base = cap_env_u8("LOCALAPPDATA", L"LOCALAPPDATA");
    if (base.empty()) base = cap_env_u8("TEMP", L"TEMP");
    if (base.empty()) return {};
    const auto p = u8_to_path(base) / "OpenRR" / "captures" / u8_to_path(cap_exe_stem_u8());
    return path_to_u8(p);
}

uint64_t estimate_capture_clip_bytes(I2 render, I2 pad, I2 internal, uint32_t frames, int ref_mode, bool fast, bool pair_e8, bool wide) {
    if (!frames || render.x <= 0 || render.y <= 0 || pad.x <= 0 || pad.y <= 0 || internal.x <= 0 || internal.y <= 0) return 0;
    const uint64_t p0 = uint64_t(pad.x) * uint64_t(pad.y);
    const uint64_t rp = uint64_t(render.x) * uint64_t(render.y);
    const uint64_t ip = uint64_t(internal.x) * uint64_t(internal.y);
    const uint64_t attr_bytes = pair_e8 ? (p0 * 48ull) : (fast ? (p0 * (wide ? 64ull : 48ull)) : (rp * 96ull));
    const uint64_t per_frame_base = 512ull + attr_bytes + p0 * 8ull + rp * 8ull + rp * 4ull + rp * 4ull + 16ull;
    const uint64_t per_ref_extra = rp * 24ull + rp * 4ull + rp * 4ull + ip * 4ull + ip * 2ull;
    const uint32_t ref_frames = (ref_mode >= 2) ? frames : (ref_mode == 1 ? std::min<uint32_t>(frames, 2u) : 0u);
    const uint64_t hist_in_bytes = (ref_mode >= 1) ? (ip * 8ull) : 0ull;
    return uint64_t(frames) * per_frame_base + uint64_t(ref_frames) * per_ref_extra + hist_in_bytes;
}

bool reserve_exclusive_clip_dir(const std::string& base_dir, uint32_t& next_clip_id, uint32_t& out_clip_id, std::string& out_dir_u8) {
    out_dir_u8.clear();
    if (base_dir.empty()) return false;
    std::error_code ec;
    const auto root = u8_to_path(base_dir);
    std::filesystem::create_directories(root, ec);
    if (ec && !std::filesystem::is_directory(root, ec)) return false;
    for (uint32_t id = next_clip_id; id < 10000u; ++id) {
        const auto cand = cap_clip_dir_path(base_dir, id);
        ec.clear();
        if (std::filesystem::create_directory(cand, ec)) {
            out_clip_id = id;
            next_clip_id = id + 1u;
            out_dir_u8 = path_to_u8(cand);
            return true;
        }
        if (ec) {
            std::error_code ec2;
            if (!std::filesystem::exists(cand, ec2)) return false;   // real filesystem/permission failure
        }
    }
    return false;
}

bool Engine::cap_busy() const {
    if (!cap_.enabled || !cap_.io) return false;
    std::lock_guard<std::mutex> lock(cap_.io->mutex);
    return cap_.io->recording || cap_.io->gpu_pending > 0 || cap_.io->io_pending > 0;
}

bool Engine::cap_has_writer_thread() const {
    if (!cap_.io) return false;
    std::lock_guard<std::mutex> lock(cap_.io->mutex);
    return cap_.io->writer.joinable();
}

void Engine::cap_test_access_io(int gpu_delta, int io_delta, int set_recording, bool* out_recording, bool* out_io_error) {
    if (!cap_.io) {
        if (out_recording) *out_recording = false;
        if (out_io_error) *out_io_error = false;
        return;
    }
    std::lock_guard<std::mutex> lock(cap_.io->mutex);
    if (gpu_delta > 0) cap_.io->gpu_pending += uint32_t(gpu_delta);
    else if (gpu_delta < 0 && cap_.io->gpu_pending >= uint32_t(-gpu_delta)) cap_.io->gpu_pending -= uint32_t(-gpu_delta);
    if (io_delta > 0) cap_.io->io_pending += uint32_t(io_delta);
    else if (io_delta < 0 && cap_.io->io_pending >= uint32_t(-io_delta)) cap_.io->io_pending -= uint32_t(-io_delta);
    if (set_recording >= 0) cap_.io->recording = (set_recording != 0);
    if (out_recording) *out_recording = cap_.io->recording;
    if (out_io_error) *out_io_error = cap_.io->io_error;
}

void Engine::cap_init() {
    if (cap_.enabled) cap_destroy();
    cap_ = CaptureState{};
    const std::string env_dir = cap_env_u8("ONR_RR_CAPTURE_DIR", L"ONR_RR_CAPTURE_DIR");
    std::string hotkey_spec;
    if (!env_dir.empty()) {
        const std::string resolved = resolve_capture_dir(env_dir);
        if (resolved.empty()) return;
        cap_.enabled = true;
        cap_.dir = resolved;
        cap_.clip_frames = kCaptureDefaultFrames;
        cap_.start_frame = -1;
        cap_.ref_mode = 1;
        cap_.min_free_bytes = kCaptureDefaultMinFreeBytes;
        if (const char* s = std::getenv("ONR_RR_CAPTURE_FRAMES"); s && *s) {
            const long v = std::strtol(s, nullptr, 10);
            cap_.clip_frames = uint32_t(std::clamp<long>(v, kCaptureMinFrames, kCaptureMaxFrames));
        }
        if (const char* s = std::getenv("ONR_RR_CAPTURE_START"); s && *s) {
            cap_.start_frame = std::strtoll(s, nullptr, 10);
        }
        if (const char* s = std::getenv("ONR_RR_CAPTURE_REF"); s && *s) {
            const long v = std::strtol(s, nullptr, 10);
            cap_.ref_mode = int(std::clamp<long>(v, 0, 2));
        }
        if (const char* s = std::getenv("ONR_RR_CAPTURE_MIN_FREE_GB"); s && *s) {
            const long v = std::strtol(s, nullptr, 10);
            if (v >= 0 && v <= 1024) cap_.min_free_bytes = uint64_t(v) * 1024ull * 1024ull * 1024ull;
        }
    } else {
        const CaptureConfig cfg = get_capture_config();
        if (!cfg.enabled) return;
        const std::string resolved = resolve_capture_dir(cfg.dir);
        if (resolved.empty()) return;
        cap_.enabled = true;
        cap_.dir = resolved;
        cap_.clip_frames = uint32_t(std::clamp(cfg.frames, kCaptureMinFrames, kCaptureMaxFrames));
        cap_.start_frame = cfg.start_frame;
        cap_.ref_mode = std::clamp(cfg.ref_mode, 0, 2);
        cap_.min_free_bytes = cfg.min_free_bytes;
        hotkey_spec = cfg.hotkey;
    }
    if (const char* s = std::getenv("ONR_RR_CAPTURE_HOTKEY"); s && *s) {
        hotkey_spec = s;
    }
    const ParsedCaptureHotkey parsed_hk = parse_capture_hotkey(hotkey_spec);
    cap_.hotkey_vks = parsed_hk.vks;
    cap_.hotkey_label = parsed_hk.canonical;
    if (parsed_hk.used_fallback) {
        char wmsg[256];
        std::snprintf(wmsg, sizeof wmsg, "[openrr capture] invalid hotkey '%s', falling back to %s\n",
                      hotkey_spec.c_str(), cap_.hotkey_label.c_str());
        cap_debug_log(wmsg);
    }

    try {
        const uint32_t sentinel_words[4] = {kCapDoneMagic, kCapDoneMagic, kCapDoneMagic, kCapDoneMagic};
        cap_.done_buf = dev_->create(sizeof(sentinel_words));
        dev_->upload(cap_.done_buf, sentinel_words, sizeof(sentinel_words));
        cap_.io = std::make_unique<CapIo>();
    } catch (const std::exception& e) {
        char emsg[512];
        std::snprintf(emsg, sizeof emsg, "[openrr capture] init failed: %s\n", e.what());
        cap_debug_log(emsg);
        if (dev_ && (cap_.done_buf.res || cap_.done_buf.buf)) dev_->destroy(cap_.done_buf);
        cap_.done_buf = Buffer{};
        cap_.io.reset();
        cap_.enabled = false;
        return;
    } catch (...) {
        cap_debug_log("[openrr capture] init failed: unknown exception\n");
        if (dev_ && (cap_.done_buf.res || cap_.done_buf.buf)) dev_->destroy(cap_.done_buf);
        cap_.done_buf = Buffer{};
        cap_.io.reset();
        cap_.enabled = false;
        return;
    }

    char msg[512];
    std::snprintf(msg, sizeof msg, "[openrr capture] armed dir=%s frames=%u start=%lld ref=%d hotkey=%s min_free_gb=%.1f\n",
                  cap_.dir.c_str(), cap_.clip_frames, static_cast<long long>(cap_.start_frame), cap_.ref_mode,
                  cap_.hotkey_label.c_str(), double(cap_.min_free_bytes) / double(1024ull * 1024ull * 1024ull));
    cap_debug_log(msg);
}

void Engine::stop_capture_writer(bool discard) {
    if (!cap_.enabled || !cap_.io) return;
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lock(cap_.io->mutex);
        cap_.io->recording = false;
        cap_.io->stop = true;
        if (discard) {
            cap_.io->discard = true;
            cap_.io->q_head = 0;
            cap_.io->q_tail = 0;
            cap_.io->q_count = 0;
            cap_.io->io_pending = 0;
        }
        to_join = std::move(cap_.io->writer);
    }
    cap_.io->cv.notify_all();
    if (to_join.joinable()) to_join.join();
}

void Engine::cap_destroy() {
    if (!cap_.enabled) return;
    if (cap_.io) {
        std::lock_guard<std::mutex> lock(cap_.io->mutex);
        cap_.io->recording = false;
    }
    cap_drain_ready(true);
    stop_capture_writer();
    cap_maybe_report_clip();
    for (uint32_t i = 0; i < kCapRing; ++i) {
        auto& s = cap_.ring[i];
        if (dev_ && (s.buf.res || s.buf.buf)) dev_->destroy_readback(s.buf);
        s.buf = Buffer{};
        s.map = nullptr;
        s.clip_dir.clear();
        s.serial = 0;
        s.state = CapSlotState::Free;
        s.tracked = false;
        s.post_recorded = false;
        s.sentinel_written = false;
        s.deferred_tile = false;
    }
    if (dev_ && (cap_.done_buf.res || cap_.done_buf.buf)) dev_->destroy(cap_.done_buf);
    cap_.done_buf = Buffer{};
    cap_.active_slot = -1;
    cap_.clip_report_pending = false;
    cap_.active_clip_dir.clear();
    cap_.clip_report_dir.clear();
    cap_.io.reset();
    cap_.enabled = false;
}

bool Engine::cap_resolve_buf(const Buffer& b, const Buffer*& out_buf, VkDeviceSize& out_off, VkDeviceSize copy_bytes) const {
    if (b.res || b.buf) {
        if (copy_bytes > b.size) return false;
        out_buf = &b;
        out_off = 0;
        return true;
    }
    if ((arena_.res || arena_.buf) && b.addr >= arena_.addr) {
        const VkDeviceSize off = b.addr - arena_.addr;
        if (off <= arena_.size && copy_bytes <= arena_.size - off) {
            out_buf = &arena_;
            out_off = off;
            return true;
        }
    }
    return false;
}

bool Engine::cap_write_slot(CapSlot& s, std::vector<uint8_t>& io_buf) {
    if (!s.map || s.clip_dir.empty()) return false;
    try {
        const auto clip_dir = u8_to_path(s.clip_dir);
        std::error_code ec;
        if (!std::filesystem::is_directory(clip_dir, ec)) return false;

        uint64_t foff = sizeof(CapHeader);
        for (uint32_t i = 0; i < s.hdr.blob_count; ++i) {
            s.hdr.blobs[i].offset = foff;
            foff += s.hdr.blobs[i].bytes;
        }

        char fname[64];
        std::snprintf(fname, sizeof fname, "frame_%04u.onrcap", s.hdr.clip_frame);
        const auto final_path = clip_dir / fname;
        auto tmp_path = final_path;
        tmp_path += ".tmp";

        if (io_buf.size() < (4u << 20)) io_buf.resize(4u << 20);

        std::FILE* fp =
#ifdef _WIN32
            ::_wfopen(tmp_path.c_str(), L"wb");
#else
            std::fopen(tmp_path.c_str(), "wb");
#endif
        if (!fp) return false;

        bool write_ok = true;
        (void)std::setvbuf(fp, reinterpret_cast<char*>(io_buf.data()), _IOFBF, io_buf.size());

        auto write_all = [&](const void* data, size_t bytes) -> bool {
            const auto* p = static_cast<const uint8_t*>(data);
            size_t done = 0;
            constexpr size_t kChunk = 4u << 20;
            while (done < bytes) {
                const size_t n = std::min(kChunk, bytes - done);
                if (std::fwrite(p + done, 1, n, fp) != n) return false;
                done += n;
            }
            return true;
        };

        if (!write_all(&s.hdr, sizeof(CapHeader))) {
            write_ok = false;
        } else {
            const auto* base = static_cast<const uint8_t*>(s.map);
            for (uint32_t i = 0; i < s.hdr.blob_count; ++i) {
                if (!write_all(base + s.rb_off[i], size_t(s.hdr.blobs[i].bytes))) {
                    write_ok = false;
                    break;
                }
            }
        }

        if (write_ok && std::fflush(fp) != 0) write_ok = false;
        if (std::fclose(fp) != 0) write_ok = false;
        if (!write_ok) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }

        // Never overwrite an already-written frame file: atomic non-replacing rename.
#ifdef _WIN32
        if (!MoveFileExW(tmp_path.c_str(), final_path.c_str(), 0)) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#else
        if (std::filesystem::exists(final_path, ec) || ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#endif
        return true;
    } catch (...) {
        return false;
    }
}

void Engine::cap_writer_loop() {
    for (;;) {
        uint32_t idx = 0;
        bool skip_write = false;
        {
            std::unique_lock<std::mutex> lock(cap_.io->mutex);
            cap_.io->cv.wait(lock, [&] { return cap_.io->q_count > 0 || cap_.io->stop; });
            if (cap_.io->discard || (cap_.io->q_count == 0 && cap_.io->stop)) return;
            idx = cap_.io->queue[cap_.io->q_head];
            cap_.io->q_head = (cap_.io->q_head + 1u) % kCapRing;
            --cap_.io->q_count;
            skip_write = cap_.io->io_error;
        }

        CapSlot& s = cap_.ring[idx];
        const bool ok = skip_write ? false : cap_write_slot(s, cap_.io->io_buf);
        if (s.map) *reinterpret_cast<volatile uint32_t*>(s.map) = 0u;
        s.clip_dir.clear();
        s.serial = 0;
        s.tracked = false;
        s.post_recorded = false;
        s.sentinel_written = false;
        s.deferred_tile = false;

        bool log_io_err = false;
        {
            std::lock_guard<std::mutex> lock(cap_.io->mutex);
            if (!skip_write) {
                if (ok) {
                    ++cap_.io->clip_written_frames;
                } else {
                    cap_.io->recording = false;
                    cap_.io->io_error = true;
                    if (!cap_.io->io_error_logged) {
                        cap_.io->io_error_logged = true;
                        log_io_err = true;
                    }
                }
            }
            s.state = CapSlotState::Free;
            if (cap_.io->io_pending > 0) --cap_.io->io_pending;
        }
        cap_.io->cv.notify_all();
        if (log_io_err) cap_debug_log("[openrr capture] write error: aborting active clip safely\n");
    }
}

void Engine::cap_maybe_report_clip() {
    if (!cap_.clip_report_pending) return;
    uint32_t written = 0;
    if (cap_.io) {
        std::lock_guard<std::mutex> lock(cap_.io->mutex);
        if (cap_.io->recording || cap_.io->gpu_pending > 0 || cap_.io->io_pending > 0) return;
        written = cap_.io->clip_written_frames;
    }
    // Settle clip status only after recording ends AND every GPU/IO slot in the ring has drained,
    // so out-of-order retirement or async disk writes never prematurely report completion/incompletion.
    cap_.clip_report_pending = false;
    ++cap_.reported_clips;
    cap_.last_reported_clip_id = cap_.clip_id;
    cap_.last_reported_written = written;
    char msg[512];
    if (written == cap_.clip_frames) {
        std::snprintf(msg, sizeof msg, "[openrr capture] clip_%04u complete (%u/%u frames) -> %s\n",
                      cap_.clip_id, written, cap_.clip_frames, cap_.clip_report_dir.c_str());
        cap_debug_log(msg);
#ifdef _WIN32
        if (cap_.start_frame < 0) Beep(1320, 70);
#endif
    } else {
        std::snprintf(msg, sizeof msg, "[openrr capture] clip_%04u incomplete (wrote %u/%u frames) -> %s\n",
                      cap_.clip_id, written, cap_.clip_frames, cap_.clip_report_dir.c_str());
        cap_debug_log(msg);
#ifdef _WIN32
        if (cap_.start_frame < 0) {
            Beep(440, 60);
            Beep(440, 60);
        }
#endif
    }
    cap_.clip_report_dir.clear();
}

void Engine::cap_drain_ready(bool at_destroy) {
    if (!cap_.io) {
        cap_maybe_report_clip();
        return;
    }
    std::array<uint32_t, kCapRing> gpu_idxs{};
    uint32_t gpu_n = 0;
    {
        std::lock_guard<std::mutex> lock(cap_.io->mutex);
        if (cap_.io->gpu_pending > 0) {
            for (uint32_t step = 0; step < kCapRing; ++step) {
                const uint32_t idx = (cap_.ring_cursor + step) % kCapRing;
                if (cap_.ring[idx].state == CapSlotState::GpuPending) gpu_idxs[gpu_n++] = idx;
            }
        }
    }

    if (gpu_n > 0) {
        const bool dev_lost = dev_ && dev_->device_lost();
        for (uint32_t k = 0; k < gpu_n; ++k) {
            const uint32_t idx = gpu_idxs[k];
            auto& s = cap_.ring[idx];

            // Require explicit GPU retirement proof (or Destroy() GPU-idle contract / device loss) BEFORE
            // dereferencing s.map. On dev_lost, never dereference s.map.
            const bool retired = at_destroy || dev_lost || (s.tracked && dev_ && dev_->recording_retired(s.serial));
            if (!retired) continue;

            const bool sentinel_ok =
                !dev_lost && s.post_recorded && s.map && s.sentinel_written &&
                (*reinterpret_cast<const volatile uint32_t*>(s.map) == kCapDoneMagic);

            if (sentinel_ok) {
                bool enqueued = false;
                bool log_spawn_err = false;
                {
                    std::lock_guard<std::mutex> lock(cap_.io->mutex);
                    if (!cap_.io->io_error) {
                        if (!cap_.io->writer.joinable()) {
                            try {
                                cap_.io->stop = false;
                                cap_.io->writer = std::thread(&Engine::cap_writer_loop, this);
                            } catch (...) {
                                cap_.io->recording = false;
                                cap_.io->io_error = true;
                                if (!cap_.io->io_error_logged) {
                                    cap_.io->io_error_logged = true;
                                    log_spawn_err = true;
                                }
                            }
                        }
                        if (!cap_.io->io_error) {
                            s.state = CapSlotState::IoQueued;
                            cap_.io->queue[cap_.io->q_tail] = idx;
                            cap_.io->q_tail = (cap_.io->q_tail + 1u) % kCapRing;
                            ++cap_.io->q_count;
                            ++cap_.io->io_pending;
                            if (cap_.io->gpu_pending > 0) --cap_.io->gpu_pending;
                            enqueued = true;
                        }
                    }
                }
                if (enqueued) {
                    cap_.io->cv.notify_one();
                    continue;
                }
                if (log_spawn_err) cap_debug_log("[openrr capture] writer thread error: aborting active clip safely\n");
            } else if (s.post_recorded && !dev_lost) {
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "[openrr capture] skipped unexecuted/discarded GPU slot (clip_%04u frame %u)\n",
                              s.hdr.clip_id, s.hdr.clip_frame);
                cap_debug_log(msg);
            }

            if (s.map && !dev_lost) *reinterpret_cast<volatile uint32_t*>(s.map) = 0u;
            s.clip_dir.clear();
            s.serial = 0;
            s.tracked = false;
            s.post_recorded = false;
            s.sentinel_written = false;
            s.deferred_tile = false;
            {
                std::lock_guard<std::mutex> lock(cap_.io->mutex);
                s.state = CapSlotState::Free;
                if (cap_.io->gpu_pending > 0) --cap_.io->gpu_pending;
            }
            cap_.io->cv.notify_all();
        }
    }

    cap_maybe_report_clip();
}

void Engine::cap_copy_blob(CapSlot& s, uint32_t blob_id, const Buffer& src, uint32_t bytes) {
    if (!bytes || s.hdr.blob_count >= 12u || !dev_) return;
    const Buffer* src_buf = nullptr;
    VkDeviceSize src_off = 0;
    if (!cap_resolve_buf(src, src_buf, src_off, bytes)) return;
    const uint64_t dst_off = cap_align256(s.total_rb_bytes);
    if (dst_off + bytes > s.buf.size) return;
    dev_->copy_recorded(*src_buf, src_off, s.buf, dst_off, bytes);
    const uint32_t i = s.hdr.blob_count++;
    s.hdr.blobs[i] = CapBlobDesc{blob_id, bytes, 0};
    s.rb_off[i] = dst_off;
    s.total_rb_bytes = dst_off + bytes;
}

void Engine::cap_begin_frame(const EngineFrame& f, bool reset, bool pair_e8, bool wide, bool reset_k32,
                             const Buffer& attr_src, uint32_t attr_stride, uint32_t attr_bytes, int cur, int old) {
    cap_.active_slot = -1;
    if (!cap_.io) return;

    {
        bool need_drain = cap_.clip_report_pending;
        if (!need_drain) {
            std::lock_guard<std::mutex> lock(cap_.io->mutex);
            need_drain = (cap_.io->gpu_pending > 0 || cap_.io->io_pending > 0);
        }
        if (need_drain) cap_drain_ready(false);
    }

    bool recording = false;
    uint32_t total_pending = 0;
    {
        std::lock_guard<std::mutex> lock(cap_.io->mutex);
        recording = cap_.io->recording;
        total_pending = cap_.io->gpu_pending + cap_.io->io_pending;
        if (!recording && !cap_.active_clip_dir.empty()) cap_.active_clip_dir.clear();
    }

    if (!recording) {
        bool start_now = false;
        if (cap_.start_frame >= 0) {
            if (!cap_.auto_triggered && frame_ == uint64_t(cap_.start_frame)) {
                cap_.auto_triggered = true;
                start_now = true;
            }
        } else {
#ifdef _WIN32
            bool combo_down = !cap_.hotkey_vks.empty();
            for (uint8_t vk : cap_.hotkey_vks) {
                if ((GetAsyncKeyState(int(vk)) & 0x8000) == 0) {
                    combo_down = false;
                    break;
                }
            }
            start_now = combo_down && !cap_.hotkey_prev;
            cap_.hotkey_prev = combo_down;
#endif
        }
        if (start_now && total_pending == 0) {
            if (cap_.clip_report_pending) cap_maybe_report_clip();
            // Estimate worst-case clip size using DRS max allocated render extent AND worst-case
            // wide attribute layout (pair_e8=false, wide=true -> 64 B/px on fast, 96 B/px on legacy)
            // so mid-clip DRS upscale or transparent/SSS wide-attr switches never bypass the reserve.
            const I2 max_r = {std::max(render_.x, alloc_render_.x), std::max(render_.y, alloc_render_.y)};
            const I2 max_p = {(max_r.x + 31) & ~31, (max_r.y + 31) & ~31};
            const uint64_t est_bytes = estimate_capture_clip_bytes(max_r, max_p, internal_, cap_.clip_frames, cap_.ref_mode, fast_, /*pair_e8=*/false, /*wide=*/true);
            const uint64_t req_bytes = (UINT64_MAX - est_bytes < cap_.min_free_bytes) ? UINT64_MAX : (est_bytes + cap_.min_free_bytes);
            uint64_t avail = 0;
            if (!cap_has_enough_space(cap_.dir, req_bytes, avail)) {
                char msg[512];
                std::snprintf(msg, sizeof msg,
                              "[openrr capture] refused: free %.2f GiB < estimated clip %.2f GiB + reserve %.2f GiB on %s\n",
                              double(avail) / double(1024ull * 1024ull * 1024ull),
                              double(est_bytes) / double(1024ull * 1024ull * 1024ull),
                              double(cap_.min_free_bytes) / double(1024ull * 1024ull * 1024ull), cap_.dir.c_str());
                cap_debug_log(msg);
#ifdef _WIN32
                if (cap_.start_frame < 0) {
                    Beep(440, 60);
                    Beep(440, 60);
                }
#endif
                return;
            }
            uint32_t reserved_id = 0;
            std::string reserved_dir;
            if (!reserve_exclusive_clip_dir(cap_.dir, cap_.next_clip_id, reserved_id, reserved_dir)) {
                cap_debug_log("[openrr capture] refused: failed to atomically reserve exclusive clip directory\n");
#ifdef _WIN32
                if (cap_.start_frame < 0) {
                    Beep(440, 60);
                    Beep(440, 60);
                }
#endif
                return;
            }
            cap_.clip_id = reserved_id;
            cap_.active_clip_dir = std::move(reserved_dir);
            cap_.clip_report_dir = cap_.active_clip_dir;
            cap_.clip_frame = 0;
            cap_.clip_report_pending = true;
            {
                std::lock_guard<std::mutex> lock(cap_.io->mutex);
                cap_.io->clip_written_frames = 0;
                cap_.io->io_error = false;
                cap_.io->io_error_logged = false;
                cap_.io->recording = true;
                recording = true;
            }
            const bool deep_active = frame_lite_ && deep_on_ && deep_mode_ != 0;
            const uint32_t dmode = deep_active ? uint32_t(deep_mode_) : 0u;
            const uint32_t dlvl = deep_active ? uint32_t(deep_level_) : 0u;
            const bool hfa_active = frame_lite_ && headfa_4dec_ && lk_ != nullptr;
            const bool custom_weights = cap_.meta_custom_weights || (w_ && w_->from_onrw && !cap_.meta_patch);
            const uint32_t cap_meta = pack_capture_meta(
                cap_.meta_preset, cap_.meta_patch, hfa_active, dmode, dlvl, frame_lite_, cap_.meta_lx, custom_weights);
            const char* mode_lbl = frame_lite_ ? (cap_.meta_lx ? "standard-lx" : "standard") : "fidelity";
            const char* preset_lbl = capture_preset_name(cap_.meta_preset);
            char msg[512];
            std::snprintf(
                msg, sizeof msg,
                "[openrr capture] clip_%04u start (%ux%u -> %ux%u, frames=%u, ref=%d, mode=%s, preset=%s, patch=%d, custom_w=%d, headfa4=%d, deep=%u:L%u, est=%.2f GiB) -> %s\n",
                cap_.clip_id, render_.x, render_.y, output_.x, output_.y, cap_.clip_frames, cap_.ref_mode, mode_lbl,
                preset_lbl, cap_.meta_patch ? 1 : 0, custom_weights ? 1 : 0, hfa_active ? 1 : 0, dmode, dlvl,
                double(est_bytes) / double(1024ull * 1024ull * 1024ull), cap_.active_clip_dir.c_str());
            cap_debug_log(msg);
            if (!capture_meta_is_clean_training(cap_meta)) {
                char note[448];
                std::snprintf(
                    note, sizeof note,
                    "[openrr capture] note: recording with mode=%s preset=%s custom_w=%d (for clean training captures, set Mode = standard, Preset = full, and unset ONR_WEIGHTS_PATH; keep current settings only for bug reproduction)\n",
                    mode_lbl, preset_lbl, custom_weights ? 1 : 0);
                cap_debug_log(note);
            }
#ifdef _WIN32
            if (cap_.start_frame < 0) Beep(880, 70);
#endif
        }
    }
    if (!recording) return;

    // Pick a free slot; backpressure on the writer CV if all slots are occupied and at least one is IoQueued
    // so mid-clip frames are never silently dropped on slow disks.
    int free_idx = -1;
    bool wait_timed_out = false;
    {
        std::unique_lock<std::mutex> lock(cap_.io->mutex);
        auto find_free = [&]() -> int {
            for (uint32_t step = 0; step < kCapRing; ++step) {
                const uint32_t cand = (cap_.ring_cursor + step) % kCapRing;
                if (cap_.ring[cand].state == CapSlotState::Free) return int(cand);
            }
            return -1;
        };
        free_idx = find_free();
        if (free_idx < 0 && cap_.io->io_pending > 0) {
            const bool ready = cap_.io->cv.wait_for(lock, std::chrono::milliseconds(cap_.wait_timeout_ms), [&] {
                free_idx = find_free();
                return free_idx >= 0 || cap_.io->io_pending == 0 || !cap_.io->recording || cap_.io->stop;
            });
            if (free_idx < 0) free_idx = find_free();
            if (!ready && free_idx < 0 && cap_.io->io_pending > 0 && cap_.io->recording && !cap_.io->stop) {
                wait_timed_out = true;
                cap_.io->recording = false;
                cap_.io->io_error = true;
                cap_.io->io_error_logged = true;
            }
        }
        if (!cap_.io->recording) {
            cap_.active_clip_dir.clear();
            if (!wait_timed_out) return;
        }
    }
    if (wait_timed_out) {
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "[openrr capture] clip_%04u aborted at frame %u/%u: capture writer timed out after %u ms\n",
                      cap_.clip_id, cap_.clip_frame, cap_.clip_frames, cap_.wait_timeout_ms);
        cap_debug_log(msg);
#ifdef _WIN32
        if (cap_.start_frame < 0) {
            Beep(440, 60);
            Beep(440, 60);
        }
#endif
        return;
    }
    if (free_idx < 0) return;
    CapSlot& s = cap_.ring[free_idx];

    const bool is_first = (cap_.clip_frame == 0);
    const bool is_last = (cap_.clip_frame + 1u >= cap_.clip_frames);
    const bool want_ref = (cap_.ref_mode == 2) || (cap_.ref_mode == 1 && (is_first || is_last));
    const bool want_hist_in = want_ref && is_first;

    const uint64_t p0 = uint64_t(pad_.x) * uint64_t(pad_.y);
    const uint64_t rp = uint64_t(render_.x) * uint64_t(render_.y);
    const uint64_t ip = uint64_t(internal_.x) * uint64_t(internal_.y);

    const uint64_t max_attr_bytes = std::max<uint64_t>(
        attr_bytes,
        pair_e8 ? (p0 * 48ull) : (fast_ ? (p0 * (wide ? 64ull : 48ull)) : (rp * 96ull)));
    // First 256 bytes hold the GPU-written 4-byte completion sentinel (offset 0); blobs start at offset 256.
    uint64_t need = 256ull + cap_align256(max_attr_bytes) + cap_align256(p0 * 8ull) + cap_align256(rp * 8ull) +
                    cap_align256(rp * 4ull) + cap_align256(rp * 4ull) + cap_align256(16ull);
    if (want_hist_in) need += cap_align256(ip * 8ull);
    if (want_ref) need += cap_align256(rp * 24ull) + cap_align256(rp * 4ull) + cap_align256(rp * 4ull) +
                          cap_align256(ip * 4ull) + cap_align256(ip * 2ull);

    try {
        if (s.buf.size < need) {
            if (s.buf.res || s.buf.buf) dev_->destroy_readback(s.buf);
            s.map = nullptr;
            s.buf = dev_->create_readback(need, &s.map);
        }
    } catch (const std::exception& e) {
        char emsg[512];
        std::snprintf(emsg, sizeof emsg, "[openrr capture] readback alloc failed (need=%llu B): %s\n",
                      static_cast<unsigned long long>(need), e.what());
        cap_debug_log(emsg);
        s.map = nullptr;
        {
            std::lock_guard<std::mutex> lock(cap_.io->mutex);
            cap_.io->recording = false;
        }
        cap_.active_clip_dir.clear();
        return;
    } catch (...) {
        cap_debug_log("[openrr capture] readback alloc failed: unknown exception\n");
        s.map = nullptr;
        {
            std::lock_guard<std::mutex> lock(cap_.io->mutex);
            cap_.io->recording = false;
        }
        cap_.active_clip_dir.clear();
        return;
    }

    // Clear completion sentinel before recording any GPU copies into this slot.
    *reinterpret_cast<volatile uint32_t*>(s.map) = 0u;

    s.hdr = CapHeader{};
    std::memcpy(s.hdr.magic, "ONRCAP01", 8);
    s.hdr.version = 1u;
    s.hdr.clip_id = cap_.clip_id;
    s.hdr.clip_frame = cap_.clip_frame;
    s.hdr.flags = (reset ? 1u : 0u) | (fast_ ? 2u : 0u) | (frame_lite_ ? 4u : 0u) | (pair_e8 ? 8u : 0u) |
                  (wide ? 16u : 0u) | (reset_k32 ? 32u : 0u) | (want_ref ? 64u : 0u) | (want_hist_in ? 128u : 0u);
    s.hdr.engine_frame = frame_;
    s.hdr.render_w = render_.x;
    s.hdr.render_h = render_.y;
    s.hdr.output_w = output_.x;
    s.hdr.output_h = output_.y;
    s.hdr.pad_w = pad_.x;
    s.hdr.pad_h = pad_.y;
    s.hdr.internal_w = internal_.x;
    s.hdr.internal_h = internal_.y;
    s.hdr.ds_w = ds_.x;
    s.hdr.ds_h = ds_.y;
    s.hdr.jitter[0] = f.jitter[0];
    s.hdr.jitter[1] = f.jitter[1];
    s.hdr.prev_jitter[0] = prev_jitter_[0];
    s.hdr.prev_jitter[1] = prev_jitter_[1];
    s.hdr.mv_scale[0] = f.mv_scale[0];
    s.hdr.mv_scale[1] = f.mv_scale[1];
    s.hdr.post_gate = w_->post_gate;
    s.hdr.head_k_scale = w_->head_k_scale;
    s.hdr.head_k_tanh = w_->head_k_tanh;
    s.hdr.depth_sign = f.depth_sign;
    s.hdr.attr_stride_bytes = attr_stride;
    s.hdr.blob_count = 0;
    {
        const bool deep_active = frame_lite_ && deep_on_ && deep_mode_ != 0;
        const uint32_t dmode = deep_active ? uint32_t(deep_mode_) : 0u;
        const uint32_t dlvl = deep_active ? uint32_t(deep_level_) : 0u;
        const bool hfa_active = frame_lite_ && headfa_4dec_ && lk_ != nullptr;
        const bool custom_weights = cap_.meta_custom_weights || (w_ && w_->from_onrw && !cap_.meta_patch);
        s.hdr.capture_meta = pack_capture_meta(
            cap_.meta_preset, cap_.meta_patch, hfa_active, dmode, dlvl, frame_lite_, cap_.meta_lx, custom_weights);
    }

    s.clip_dir = cap_.active_clip_dir;
    s.serial = 0;
    s.tracked = false;
    s.total_rb_bytes = 256ull;   // blobs start at offset 256; offset 0 holds the GPU completion sentinel
    s.post_recorded = false;
    s.sentinel_written = false;
    s.deferred_tile = false;
    cap_.active_slot = free_idx;

    cap_copy_blob(s, 1u, attr_src, attr_bytes);
    cap_copy_blob(s, 2u, img_, uint32_t(p0 * 8ull));
    cap_copy_blob(s, 3u, pmv2_[cur], uint32_t(rp * 8ull));
    cap_copy_blob(s, 4u, ero_, uint32_t(rp * 4ull));
    cap_copy_blob(s, 5u, nond_, uint32_t(rp * 4ull));
    cap_copy_blob(s, 6u, blk_, 16u);
    if (want_hist_in) cap_copy_blob(s, 12u, hist_[old], uint32_t(ip * 8ull));
}

void Engine::cap_after_head(int cur) {
    if (cap_.active_slot < 0) return;
    CapSlot& s = cap_.ring[cap_.active_slot];
    if ((s.hdr.flags & 64u) == 0u) return;
    const uint32_t rp = uint32_t(render_.x) * uint32_t(render_.y);
    if (!tile_late_) cap_copy_blob(s, 7u, tile_, rp * 24u);
    else s.deferred_tile = true;
    cap_copy_blob(s, 8u, mvf_, rp * 4u);
    cap_copy_blob(s, 9u, hidden_[cur], rp * 4u);
}

void Engine::cap_after_post_tile() {
    if (cap_.active_slot < 0) return;
    CapSlot& s = cap_.ring[cap_.active_slot];
    if (!s.deferred_tile) return;
    s.deferred_tile = false;
    const uint32_t rp = uint32_t(render_.x) * uint32_t(render_.y);
    cap_copy_blob(s, 7u, tile_, rp * 24u);
}

void Engine::cap_after_post() {
    if (cap_.active_slot < 0) return;
    CapSlot& s = cap_.ring[cap_.active_slot];
    if ((s.hdr.flags & 64u) != 0u) {
        const uint32_t ip = uint32_t(internal_.x) * uint32_t(internal_.y);
        cap_copy_blob(s, 10u, frg_, ip * 4u);
        cap_copy_blob(s, 11u, fb_, ip * 2u);
    }
    // Order all prior data copies before writing the GPU completion sentinel, then establish
    // the TRANSFER_WRITE -> HOST_READ memory dependency (Vulkan).
    if (dev_ && (cap_.done_buf.res || cap_.done_buf.buf)) {
        dev_->barrier_wide();
        dev_->copy_recorded(cap_.done_buf, 0, s.buf, 0, 4u);
        dev_->flush_readback_host();
        s.sentinel_written = true;
    }
    s.serial = dev_ ? dev_->recording_serial() : 0;
    s.tracked = dev_ && dev_->recording_tracked(s.serial);
    s.post_recorded = true;
    if (cap_.io) {
        std::lock_guard<std::mutex> lock(cap_.io->mutex);
        s.state = CapSlotState::GpuPending;
        ++cap_.io->gpu_pending;
        ++cap_.clip_frame;
        if (cap_.clip_frame >= cap_.clip_frames) {
            cap_.io->recording = false;
            cap_.active_clip_dir.clear();
        }
    }
    cap_.ring_cursor = (uint32_t(cap_.active_slot) + 1u) % kCapRing;
    cap_.active_slot = -1;
}

namespace {

constexpr uint32_t kSlimSdfnEnc1 = 0x409Eu;   // 2.30859375 (FP16)
constexpr uint32_t kSlimSdfnDec1 = 0x4026u;   // 2.07421875 (FP16)
constexpr uint32_t kSlimSSkip    = 0xB77Eu;   // -0.46826171875 (FP16)

std::wstring get_slim_weights_env_path() {
#ifdef _WIN32
    if (const wchar_t* w = _wgetenv(L"ONR_RR_L1_SLIM_WEIGHTS"); w && *w) {
        return std::wstring(w);
    }
#else
    if (const char* s = std::getenv("ONR_RR_L1_SLIM_WEIGHTS"); s && *s) {
        return std::filesystem::path(s).wstring();
    }
#endif
    return {};
}

std::wstring get_v2_weights_env_path() {
#ifdef OPENRR_DEV_SAFETENSORS
#ifdef _WIN32
    if (const wchar_t* w = _wgetenv(L"ONR_RR_V2_WEIGHTS"); w && *w) {
        return std::wstring(w);
    }
#else
    if (const char* s = std::getenv("ONR_RR_V2_WEIGHTS"); s && *s) {
        return std::filesystem::path(s).wstring();
    }
#endif
#endif
    return {};
}

std::string slim_path_to_u8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

}  // namespace

void Engine::diag_log(const char* fmt, ...) const {
    if (!diag_log_cb_) return;
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    diag_log_cb_(buf);
}

bool Engine::slim_env_enabled() {
    return !get_slim_weights_env_path().empty();
}

bool Engine::v2_weights_env_enabled() {
    return !get_v2_weights_env_path().empty();
}

std::vector<std::string> Engine::slim_required_stems() {
    return {"enc_slim_1p_4w", "dec_slim_1p_4w_nolf"};
}

bool Engine::slim_init_weights(bool pack_fp8) {
    slim_ = {};
    slim_w_ = {};
    slim_wb_ = {};
    const std::wstring env_path = get_slim_weights_env_path();
    const std::wstring weights_path =
        !env_path.empty() ? env_path : slim_weights_override_path_;
    if (weights_path.empty()) return true;

    OnrSlimWeights sw{};
    std::string err;
    const uint8_t* expected_base = (w_ && w_->has_base_payload_sha256) ? w_->base_payload_sha256 : nullptr;
    if (!load_onrslim1(weights_path, sw, err, expected_base)) {
        last_init_error_ = "[openrr slim] ERROR: failed to load ONRSLIM1 '" +
                           slim_path_to_u8(std::filesystem::path(weights_path)) + "': " + err;
        diag_log("%s", last_init_error_.c_str());
        return false;
    }
    if (sw.header.c_dim != 64 || sw.header.num_heads != 2 || sw.header.mlp_hid != 96 ||
        sw.lf_on || (sw.header.flags & kSlimFlagOnePass) == 0u ||
        sw.header.shift_dec_even != 0 || sw.header.shift_dec_odd != 0) {
        last_init_error_ = "[openrr slim] ERROR: unsupported ONRSLIM1 profile (production runtime supports L1 slim C=64, H=2, hid=96, LF-off, dec_shift=0)";
        diag_log("%s", last_init_error_.c_str());
        return false;
    }

    uint64_t expected_payload_bytes = 0;
    const auto specs = onrslim1_canonical_layout(sw.header.mlp_hid, sw.lf_on, &expected_payload_bytes);
    const size_t payload_bytes = sw.payload.size();
    if (expected_payload_bytes != payload_bytes) {
        last_init_error_ = "[openrr slim] ERROR: canonical layout byte-size mismatch after ONRSLIM1 load";
        diag_log("%s", last_init_error_.c_str());
        return false;
    }

    // Preserve the validated disk layout. On gfx11 each tensor starts at
    // twice its file offset; only matrix weights change element size.
    const size_t stride = pack_fp8 ? 1 : 2;
    std::vector<uint8_t> upload_buf(payload_bytes * stride + 64, 0);
    if (pack_fp8) {
        std::memcpy(upload_buf.data(), sw.payload.data(), payload_bytes);
        std::string wt_err;
        if (!tile_slim_entries_inplace(upload_buf.data(), sw.entries, 0u, payload_bytes, wt_err)) {
            last_init_error_ = "[openrr slim] ERROR: " + wt_err;
            diag_log("%s", last_init_error_.c_str());
            return false;
        }
    } else {
        for (const auto& e : sw.entries) {
            if (e.offset_rel > payload_bytes || e.byte_size > payload_bytes - e.offset_rel) {
                last_init_error_ = "gfx11 slim tensor outside payload";
                return false;
            }
            auto* dst = upload_buf.data() + e.offset_rel * stride;
            const auto* src = sw.payload.data() + e.offset_rel;
            if (e.dtype == kSlimDtypeFP16) {
                std::memcpy(dst, src, e.byte_size);
                continue;
            }
            if (e.dtype != kSlimDtypeE4M3FN) {
                last_init_error_ = "Unsupported gfx11 slim tensor type";
                return false;
            }
            for (size_t i = 0; i < e.byte_size; ++i) {
                const unsigned v = src[i], exp = (v >> 3) & 15, m = v & 7;
                if ((v & 127) == 127) {
                    last_init_error_ = "Non-finite gfx11 slim weight";
                    return false;
                }
                const float value = std::ldexp(float(exp ? 8 + m : m), exp ? int(exp) - 10 : -9);
                const uint16_t h = f2h((v & 128) ? -value : value);
                std::memcpy(dst + 2 * i, &h, sizeof(h));
            }
        }
    }
    slim_wb_ = dev_->create(upload_buf.size());
    dev_->upload(slim_wb_, upload_buf.data(), upload_buf.size());
    fixed_.push_back(slim_wb_);

    auto bind_entry = [&](const char* key, uint64_t& dst) -> bool {
        const OnrSlimDirEntry* e = sw.find(key);
        const OnrSlimTensorSpec* sp = nullptr;
        for (const auto& s : specs) {
            if (std::strcmp(s.name, key) == 0) { sp = &s; break; }
        }
        if (!e || !sp || e->offset_rel != sp->offset_rel || e->byte_size != sp->byte_size ||
            e->offset_rel + e->byte_size > payload_bytes) {
            last_init_error_ = std::string("[openrr slim] ERROR: ONRSLIM1 offset invariant mismatch for tensor ") + key;
            diag_log("%s", last_init_error_.c_str());
            return false;
        }
        dst = slim_wb_.addr + e->offset_rel * stride;
        return true;
    };

    bool bind_ok = true;
    bind_ok = bind_ok && bind_entry("enc.w_mrg_in",  slim_w_.enc_w_mrg_in);
    bind_ok = bind_ok && bind_entry("enc.b_mrg_in",  slim_w_.enc_b_mrg_in);
    bind_ok = bind_ok && bind_entry("enc.w_qkv",     slim_w_.enc_w_qkv);
    bind_ok = bind_ok && bind_entry("enc.b_qkv",     slim_w_.enc_b_qkv);
    bind_ok = bind_ok && bind_entry("enc.rpb",       slim_w_.enc_rpb);
    bind_ok = bind_ok && bind_entry("enc.w_proj",    slim_w_.enc_w_proj);
    bind_ok = bind_ok && bind_entry("enc.b_proj",    slim_w_.enc_b_proj);
    bind_ok = bind_ok && bind_entry("enc.w_fc1",     slim_w_.enc_w_fc1);
    bind_ok = bind_ok && bind_entry("enc.b_fc1",     slim_w_.enc_b_fc1);
    bind_ok = bind_ok && bind_entry("enc.w_fc2",     slim_w_.enc_w_fc2);
    bind_ok = bind_ok && bind_entry("enc.b_fc2",     slim_w_.enc_b_fc2);
    bind_ok = bind_ok && bind_entry("enc.w_dfn",     slim_w_.enc_w_dfn);
    bind_ok = bind_ok && bind_entry("enc.b_dfn",     slim_w_.enc_b_dfn);
    bind_ok = bind_ok && bind_entry("enc.w_mrg_out", slim_w_.enc_w_mrg_out);
    bind_ok = bind_ok && bind_entry("enc.b_mrg_out", slim_w_.enc_b_mrg_out);
    bind_ok = bind_ok && bind_entry("dec.w_up",      slim_w_.dec_w_up);
    bind_ok = bind_ok && bind_entry("dec.b_up",      slim_w_.dec_b_up);
    bind_ok = bind_ok && bind_entry("dec.w_qkv",     slim_w_.dec_w_qkv);
    bind_ok = bind_ok && bind_entry("dec.b_qkv",     slim_w_.dec_b_qkv);
    bind_ok = bind_ok && bind_entry("dec.rpb",       slim_w_.dec_rpb);
    bind_ok = bind_ok && bind_entry("dec.w_proj",    slim_w_.dec_w_proj);
    bind_ok = bind_ok && bind_entry("dec.b_proj",    slim_w_.dec_b_proj);
    bind_ok = bind_ok && bind_entry("dec.w_fc1",     slim_w_.dec_w_fc1);
    bind_ok = bind_ok && bind_entry("dec.b_fc1",     slim_w_.dec_b_fc1);
    bind_ok = bind_ok && bind_entry("dec.w_fc2",     slim_w_.dec_w_fc2);
    bind_ok = bind_ok && bind_entry("dec.b_fc2",     slim_w_.dec_b_fc2);
    bind_ok = bind_ok && bind_entry("dec.w_dfn",     slim_w_.dec_w_dfn);
    bind_ok = bind_ok && bind_entry("dec.b_dfn",     slim_w_.dec_b_dfn);
    if (!bind_ok) {
        slim_ = {};
        slim_w_ = {};
        return false;
    }

    slim_.enabled = true;
    slim_.hid = sw.header.mlp_hid;
    slim_.shift_enc_even = sw.header.shift_enc_even;
    slim_.shift_enc_odd = sw.header.shift_enc_odd;
    slim_.shift_dec_even = sw.header.shift_dec_even;
    slim_.shift_dec_odd = sw.header.shift_dec_odd;
    slim_.profile_tag = sw.profile_tag;

    diag_log("[openrr slim] loaded ONRSLIM1 profile=%s hid=%u lf=0 shift=(%u,%u,%u,%u) payload=%lluB gpu_alloc=%lluB payload_sha256=%s file_sha256=%s base_sha_ok=%d",
             slim_.profile_tag.empty() ? "<unnamed>" : slim_.profile_tag.c_str(),
             slim_.hid,
             unsigned(slim_.shift_enc_even), unsigned(slim_.shift_enc_odd),
             unsigned(slim_.shift_dec_even), unsigned(slim_.shift_dec_odd),
             (unsigned long long)payload_bytes,
             (unsigned long long)slim_wb_.size,
             sw.payload_sha256_hex.c_str(),
             sw.file_sha256_hex.c_str(),
             sw.base_sha_checked ? 1 : 0);
    return true;
}

void Engine::record_slim_enc1(Gpu& d, bool odd) {
    const I2 sz0 = pad_, sz1 = shr(pad_, 1), sz2 = shr(pad_, 2);
    const int32_t sh = odd ? int32_t(slim_.shift_enc_odd) : int32_t(slim_.shift_enc_even);
    if (sh != 0 && sh != 2) throw std::runtime_error("invalid slim shift_enc");
    const int32_t nwx = (sz1.x + 2 * sh) / 4;
    const int32_t nwy = (sz1.y + 2 * sh) / 4;
    SlimEnc1pPC pc{
        enc_l_[0].tensor.addr, enc_l_[1].tensor.addr, enc_l_[0].dfn_pool.addr,
        enc_l_[1].dfn.addr, enc_l_[1].dfn_pool.addr, enc_l_[1].pooled.addr,
        slim_w_.enc_w_mrg_in, slim_w_.enc_b_mrg_in, slim_w_.enc_w_qkv, slim_w_.enc_b_qkv,
        slim_w_.enc_rpb, slim_w_.enc_w_proj, slim_w_.enc_b_proj,
        slim_w_.enc_w_fc1, slim_w_.enc_b_fc1, slim_w_.enc_w_fc2, slim_w_.enc_b_fc2,
        slim_w_.enc_w_dfn, slim_w_.enc_b_dfn, slim_w_.enc_w_mrg_out, slim_w_.enc_b_mrg_out,
        sz0, sz1, sz2, sh, nwx, nwy, slim_.hid, v2_scales_.s_dfn_enc1, 0u
    };
    const uint32_t groups = uint32_t(((nwx + 1) / 2) * ((nwy + 1) / 2));
    const char* kn = v2_l1_qk_ ? "enc_slim_1p_4w_shqk" : "enc_slim_1p_4w";
    if (!lk_ || !lk_->has(kn)) throw std::runtime_error(std::string("missing slim kernel: ") + kn);
    lk_->run(d, kn, &pc, sizeof pc, groups);
    d.barrier();
}

void Engine::record_slim_dec1(Gpu& d, bool odd, uint64_t bt, uint64_t bd) {
    const I2 sz1 = shr(pad_, 1), sz2 = shr(pad_, 2);
    const size_t p1 = size_t(sz1.x) * sz1.y;
    const int32_t sh = odd ? int32_t(slim_.shift_dec_odd) : int32_t(slim_.shift_dec_even);
    if (sh != 0) throw std::runtime_error("L1 slim requires shift_dec == 0");
    const uint64_t dec2_bytes = size_t(sz2.x) * sz2.y * 96;
    const uint64_t dec2_dfn_bytes = size_t(sz2.x) * sz2.y * 8;
    const uint64_t dfn_bytes = p1 * 8;
    const uint64_t top_bytes = p1 * 64;
    auto iv_ov = [](uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) { return a0 < b1 && b0 < a1; };
    if (enc_l_[1].tensor.addr != dec1_l_[1].tensor.addr ||
        iv_ov(bt, bt + dec2_bytes, dec1_l_[1].dfn.addr, dec1_l_[1].dfn.addr + dfn_bytes) ||
        iv_ov(bt, bt + dec2_bytes, dec1_l_[1].tensor.addr, dec1_l_[1].tensor.addr + top_bytes) ||
        iv_ov(bd, bd + dec2_dfn_bytes, dec1_l_[1].dfn.addr, dec1_l_[1].dfn.addr + dfn_bytes) ||
        iv_ov(bd, bd + dec2_dfn_bytes, dec1_l_[1].tensor.addr, dec1_l_[1].tensor.addr + top_bytes) ||
        iv_ov(bd, bd + dec2_dfn_bytes, enc_l_[1].dfn.addr, enc_l_[1].dfn.addr + dfn_bytes) ||
        (dec1_l_[1].dfn.addr + dfn_bytes > dec1_l_[1].tensor.addr)) {
        throw std::runtime_error("DecL1Slim runtime physical-interval invariant violated");
    }
    SlimDec1pPC pc{
        bt, dec1_l_[1].tensor.addr, 0ull,
        bd, enc_l_[1].dfn.addr, dec1_l_[1].dfn.addr,
        slim_w_.dec_w_up, slim_w_.dec_b_up, slim_w_.dec_w_qkv, slim_w_.dec_b_qkv,
        slim_w_.dec_rpb, slim_w_.dec_w_proj, slim_w_.dec_b_proj,
        slim_w_.dec_w_fc1, slim_w_.dec_b_fc1, slim_w_.dec_w_fc2, slim_w_.dec_b_fc2,
        slim_w_.dec_w_dfn, slim_w_.dec_b_dfn,
        sz2, sz1, slim_.hid, v2_scales_.s_skip_dec1, v2_scales_.s_dfn_dec1, 0u
    };
    const uint32_t groups = uint32_t((sz1.x / 8) * (sz1.y / 8));
    const char* kn = v2_l1_qk_ ? "dec_slim_1p_4w_nolf_shqk" : "dec_slim_1p_4w_nolf";
    if (!lk_ || !lk_->has(kn)) throw std::runtime_error(std::string("missing slim kernel: ") + kn);
    lk_->run(d, kn, &pc, sizeof pc, groups);
    d.barrier();
}

namespace {

int v2_parse_env_int(const char* name) {
    const char* s = std::getenv(name);
    if (!s || !*s) return 0;
    return std::atoi(s);
}

bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

// Deterministic SplitMix64 + Box-Muller Gaussian generator for realistic non-zero E4M3/FP16 benchmark weights.
struct V2DetRng {
    uint64_t state;
    bool has_spare = false;
    double spare = 0.0;

    explicit V2DetRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    double next_u01() {
        // Strictly in (0, 1) to keep log() finite.
        const uint64_t r = next_u64() >> 11;
        return (double(r) + 0.5) * (1.0 / 9007199254740992.0);
    }

    float next_gauss(float mean, float stddev) {
        if (has_spare) {
            has_spare = false;
            return float(mean + stddev * spare);
        }
        const double u1 = next_u01();
        const double u2 = next_u01();
        const double mag = std::sqrt(-2.0 * std::log(u1));
        const double ang = 6.28318530717958647692 * u2;
        spare = mag * std::sin(ang);
        has_spare = true;
        return float(mean + stddev * (mag * std::cos(ang)));
    }
};

// Canonical byte offsets (must match gpu/shaders/include/onr_slim_v2.glsl).
constexpr size_t kOffL2eWQkv    = 0;
constexpr size_t kOffL2eBQkv    = 27648;
constexpr size_t kOffL2eRpb     = 28416;
constexpr size_t kOffL2eWProj   = 29952;
constexpr size_t kOffL2eBProj   = 39168;
constexpr size_t kOffL2eWFc1    = 39424;
constexpr size_t kOffL2eBFc1    = 67072;
constexpr size_t kOffL2eWFc2    = 67840;
constexpr size_t kOffL2eBFc2    = 81664;
constexpr size_t kOffL2eWDfn    = 81920;
constexpr size_t kOffL2eBDfn    = 83456;
constexpr size_t kOffL2eWMrgOut = 83712;
constexpr size_t kOffL2eBMrgOut = 132864;
constexpr size_t kSizeL2eBlob   = 133120;

constexpr size_t kOffL2dWUp     = 0;
constexpr size_t kOffL2dBUp     = 49152;
constexpr size_t kOffL2dWQkv    = 49920;
constexpr size_t kOffL2dBQkv    = 77568;
constexpr size_t kOffL2dRpb     = 78336;
constexpr size_t kOffL2dWProj   = 79872;
constexpr size_t kOffL2dBProj   = 89088;
constexpr size_t kOffL2dWFc1    = 89344;
constexpr size_t kOffL2dBFc1    = 116992;
constexpr size_t kOffL2dWFc2    = 117760;
constexpr size_t kOffL2dBFc2    = 131584;
constexpr size_t kOffL2dWDfn    = 131840;
constexpr size_t kOffL2dBDfn    = 133376;
constexpr size_t kSizeL2dBlob   = 133632;

constexpr size_t kOffL3eWQkv    = 0;
constexpr size_t kOffL3eBQkv    = 49152;
constexpr size_t kOffL3eRpb     = 49920;
constexpr size_t kOffL3eWProj   = 51968;
constexpr size_t kOffL3eBProj   = 68352;
constexpr size_t kOffL3eWFc1    = 68608;
constexpr size_t kOffL3eBFc1    = 117760;
constexpr size_t kOffL3eWFc2    = 118528;
constexpr size_t kOffL3eBFc2    = 143104;
constexpr size_t kOffL3eWDfn    = 143360;
constexpr size_t kOffL3eBDfn    = 145408;
constexpr size_t kOffL3eWMrgOut = 145664;
constexpr size_t kOffL3eBMrgOut = 227584;
constexpr size_t kSizeL3eBlob   = 228096;

constexpr size_t kOffL3dWUp     = 0;
constexpr size_t kOffL3dBUp     = 81920;
constexpr size_t kOffL3dWQkv    = 82944;
constexpr size_t kOffL3dBQkv    = 132096;
constexpr size_t kOffL3dRpb     = 132864;
constexpr size_t kOffL3dWProj   = 134912;
constexpr size_t kOffL3dBProj   = 151296;
constexpr size_t kOffL3dWFc1    = 151552;
constexpr size_t kOffL3dBFc1    = 200704;
constexpr size_t kOffL3dWFc2    = 201472;
constexpr size_t kOffL3dBFc2    = 226048;
constexpr size_t kOffL3dWDfn    = 226304;
constexpr size_t kOffL3dBDfn    = 228352;
constexpr size_t kSizeL3dBlob   = 228608;

void v2_fill_e4m3_gauss(uint8_t* dst, size_t n, float stddev, V2DetRng& rng, size_t& nz_out) {
    for (size_t i = 0; i < n; ++i) {
        const float v = std::clamp(rng.next_gauss(0.0f, stddev), -4.0f, 4.0f);
        const uint8_t code = e4m3_rne(f2h(v));
        if ((code & 0x7fu) == 0x7fu) throw std::runtime_error("v2_fill_e4m3_gauss produced NaN code");
        dst[i] = code;
        if ((code & 0x7fu) != 0u) ++nz_out;
    }
}

void v2_fill_f16_gauss(uint8_t* dst, size_t count, float mean, float stddev, V2DetRng& rng) {
    uint16_t* p = reinterpret_cast<uint16_t*>(dst);
    for (size_t i = 0; i < count; ++i) {
        const float v = std::clamp(rng.next_gauss(mean, stddev), -4.0f, 4.0f);
        const uint16_t h = f2h(v);
        if ((h & 0x7c00u) == 0x7c00u) throw std::runtime_error("v2_fill_f16_gauss produced non-finite fp16");
        p[i] = h;
    }
}

void v2_fill_rpb_gauss(uint8_t* dst, size_t heads, V2DetRng& rng) {
    uint16_t* p = reinterpret_cast<uint16_t*>(dst);
    for (size_t h = 0; h < heads; ++h) {
        for (size_t r = 0; r < 16; ++r) {
            for (size_t c = 0; c < 16; ++c) {
                const float mean = (r == c) ? 0.55f : 0.15f;
                const float v = std::clamp(rng.next_gauss(mean, 0.25f), -3.0f, 3.0f);
                p[h * 256 + r * 16 + c] = f2h(v);
            }
        }
    }
}

}  // namespace

#ifdef OPENRR_DEV_SAFETENSORS
bool Engine::v2_dec0_half_env_enabled() { return env_flag_on("ONR_RR_V2_DEC0_HALF"); }

uint32_t Engine::v2_dec0_hid_env() {
    const char* v = std::getenv("ONR_RR_V2_DEC0_HID");
    if (v && std::atoi(v) == 64) return 64u;
    return 96u;
}

bool Engine::v2_k32_steady_env_enabled() { return env_flag_on("ONR_RR_V2_K32_STEADY"); }

bool Engine::v2_l1_qk_env_enabled() { return env_flag_on("ONR_RR_V2_L1_QK"); }

static bool v2_parse_env_bool_default(const char* name, bool def) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    return std::atoi(s) != 0;
}
#else
bool Engine::v2_dec0_half_env_enabled() { return false; }
uint32_t Engine::v2_dec0_hid_env() { return 96u; }
bool Engine::v2_k32_steady_env_enabled() { return false; }
bool Engine::v2_l1_qk_env_enabled() { return false; }
#endif

std::vector<std::string> Engine::v2_required_stems(bool direct_guides, const std::wstring& bundled_v2_path, bool bundled_a_pp, bool gfx11) {
    std::vector<std::string> stems;
    auto add_unique = [&](const std::string& s) {
        if (std::find(stems.begin(), stems.end(), s) == stems.end()) stems.push_back(s);
    };
    const std::wstring env_v2 = get_v2_weights_env_path();
    const std::wstring v2_path = !env_v2.empty() ? env_v2 : bundled_v2_path;
    const bool use_bundled_defaults = env_v2.empty() && !bundled_v2_path.empty() && bundled_a_pp;
    if (!v2_path.empty()) {
        uint16_t dec0_hid = 96u;
        bool want_k32_sss = false;
#ifdef OPENRR_DEV_SAFETENSORS
        bool want_hfa_dec0 = v2_parse_env_bool_default("ONR_RR_V2_HFA_DEC0", use_bundled_defaults);
        bool want_hfa_dec1_only = false;
        bool want_enc2_relu = v2_parse_env_bool_default("ONR_RR_V2_ENC2_RELU", false);
        bool want_l0_mlp_relu = v2_parse_env_bool_default("ONR_RR_V2_L0_MLP_RELU", false);
        if (is_safetensors_path(v2_path)) {
            V2SafetensorsMeta st_meta{};
            std::string st_err;
            if (probe_v2_safetensors_meta(v2_path, st_meta, st_err)) {
                dec0_hid = st_meta.dec0_hid;
                want_k32_sss = st_meta.k32_sss && !gfx11;
                want_hfa_dec0 = st_meta.hfa_dec0;
                want_hfa_dec1_only = st_meta.hfa_dec1_only;
                want_enc2_relu = st_meta.enc2_relu;
                want_l0_mlp_relu = st_meta.l0_mlp_relu;
            }
        } else {
            uint32_t v2_flags = 0u;
            if (probe_onrv2c1_dec0_hid(v2_path, dec0_hid, &v2_flags)) {
                want_k32_sss = ((v2_flags & kV2FlagK32Steady) != 0u) && ((v2_flags & kV2FlagK32Sss) != 0u) && !gfx11;
            }
        }
        const int env_l2 = v2_parse_env_int("ONR_RR_V2_L2_1P");
        if (env_l2 == 1) {
            add_unique("enc_l2_1p_1w");
            add_unique("dec_l2_1p_1w");
        } else {
            add_unique("enc_l2_1p_2w");
            add_unique("dec_l2_1p_2w");
        }
#else
        bool want_hfa_dec0 = use_bundled_defaults;
        bool want_hfa_dec1_only = false;
        bool want_enc2_relu = false;
        bool want_l0_mlp_relu = false;
        uint32_t v2_flags = 0u;
        if (probe_onrv2c1_dec0_hid(v2_path, dec0_hid, &v2_flags)) {
            want_k32_sss = ((v2_flags & kV2FlagK32Steady) != 0u) && ((v2_flags & kV2FlagK32Sss) != 0u) && !gfx11;
        }
        add_unique("enc_l2_1p_2w");
        add_unique("dec_l2_1p_2w");
#endif
        add_unique("enc_l3_1p_1w");
        add_unique("dec_l3_1p_1w");
        add_unique("enc_stage_160_256_160_f_relu");
        add_unique("enc_stage_160_256_0_f_relu");
        add_unique("dec_up_160_256_160_f_relu");
        add_unique("dec_dfn_160_256_f_relu");
        add_unique(dec0_hid == 64u ? "dec0_half_1p_4w_h64" : "dec0_half_1p_4w_h96");
        if (!gfx11 && want_k32_sss) {
            add_unique("enc0_attr_f_k32sss");
            if (direct_guides) add_unique("d3d_enc0_attr_f_k32sss");
        }
        add_unique("enc_slim_1p_4w_shqk");
        add_unique("dec_slim_1p_4w_nolf_shqk");
        if (want_hfa_dec0) {
            add_unique("dec_up_32_64_64_f_hfa");
            add_unique("dec_head_32_64_f_hfa");
        } else if (want_hfa_dec1_only) {
            add_unique("dec_head_32_64_f_hfa");
        }
        if (want_enc2_relu) {
            add_unique("enc_stage_96_128_128_f_relu");
        }
        if (want_l0_mlp_relu) {
            add_unique("enc0_stage_32_64_f_relu");
            add_unique("enc0_stage_32_64_f_w_relu");
            add_unique("enc0_stage_32_64_k32_f_relu");
            add_unique("dec_up_32_64_64_f_hfa_relu");
            add_unique("dec_head_32_64_f_hfa_relu");
        }
        return stems;
    }
#ifdef OPENRR_DEV_SAFETENSORS
    const int l2 = v2_parse_env_int("ONR_RR_V2_L2_1P");
    if (l2 == 1) {
        add_unique("enc_l2_1p_1w");
        add_unique("dec_l2_1p_1w");
    } else if (l2 == 2) {
        add_unique("enc_l2_1p_2w");
        add_unique("dec_l2_1p_2w");
    }
    const int l3 = v2_parse_env_int("ONR_RR_V2_L3_1P");
    if (l3 != 0) {
        add_unique("enc_l3_1p_1w");
        add_unique("dec_l3_1p_1w");
    }
    if (v2_parse_env_int("ONR_RR_V2_DEEP_RELU") != 0) {
        add_unique("enc_stage_160_256_160_f_relu");
        add_unique("enc_stage_160_256_0_f_relu");
        add_unique("dec_up_160_256_160_f_relu");
        add_unique("dec_dfn_160_256_f_relu");
    }
    if (v2_dec0_half_env_enabled()) {
        add_unique(v2_dec0_hid_env() == 64u ? "dec0_half_1p_4w_h64" : "dec0_half_1p_4w_h96");
    }
    if (!gfx11 && v2_k32_steady_env_enabled()) {
        // Legacy k32steady kernels are not shipped; only require K32+SSS when dev metadata enables it.
    }
    if (v2_l1_qk_env_enabled()) {
        add_unique("enc_slim_1p_4w_shqk");
        add_unique("dec_slim_1p_4w_nolf_shqk");
    }
#endif
    return stems;
}

bool Engine::expand_gfx11_headfa_prob_table(const H16& bias, H16& out, float* out_min_sum, float* out_max_sum) {
    if (bias.size() != 8192) return false;
    const auto* raw = reinterpret_cast<const uint8_t*>(bias.data());
    if (std::any_of(raw, raw + 4096, [](uint8_t v) { return v >= 0x7f && v != 0x80; })) return false;
    out = bias;
    float min_sum = 64.f, max_sum = 0.f;
    for (size_t row = 0; row < 64; ++row) {
        float sum = 0.f;
        for (size_t i = row * 64; i < (row + 1) * 64; ++i) {
            const unsigned e = (raw[i] >> 3) & 15, m = raw[i] & 7;
            const float prob = std::ldexp(float(e ? 8 + m : m), e ? int(e) - 18 : -17);
            out[i] = f2h(prob);
            sum += prob;
        }
        min_sum = std::min(min_sum, sum);
        max_sum = std::max(max_sum, sum);
    }
    if (out_min_sum) *out_min_sum = min_sum;
    if (out_max_sum) *out_max_sum = max_sum;
    return true;
}

bool Engine::v2_init_weights(const Weights& w, bool pack_fp8) {
    v2_loaded_ = false;
    v2_profile_tag_.clear();
    v2_stock_enc2_ = v2_stock_enc3_ = v2_stock_dec0_ = false;
    v2_hfa_dec0_ = v2_hfa_dec1_only_ = false;
    v2_enc2_relu_ = v2_l0_mlp_relu_ = false;
    v2_k32_sss_ = false;
    v2_l2_wb_ = {};
    v2_l3_wb_ = {};
    v2_l2e_addr_ = v2_l2d_addr_ = 0;
    v2_l3e_addr_ = v2_l3d_addr_ = 0;
    v2_dec0_wb_ = {};
    embed_w_k32steady_ = {};
    embed_b_k32steady_ = {};

    const std::wstring v2_path =
        !v2_weights_override_path_.empty() ? v2_weights_override_path_ : get_v2_weights_env_path();
    if (!v2_path.empty()) {
        if (slim_.enabled) {
            last_init_error_ = "[openrr v2] ERROR: v2 weights cannot be combined with L1 slim weights";
            diag_log("%s", last_init_error_.c_str());
            return false;
        }
        OnrV2C1Weights v2w{};
        std::string err;
        const uint8_t* expected_base = w.has_base_payload_sha256 ? w.base_payload_sha256 : nullptr;
#ifdef OPENRR_DEV_SAFETENSORS
        const bool is_st = is_safetensors_path(v2_path);
        if (is_st) {
            V2SafetensorsMeta st_meta{};
            if (!load_v2_safetensors_payload(v2_path, v2w, st_meta, err, expected_base)) {
                last_init_error_ = "[openrr v2] ERROR: failed to load safetensors '" +
                                   slim_path_to_u8(std::filesystem::path(v2_path)) + "': " + err;
                diag_log("%s", last_init_error_.c_str());
                return false;
            }
            if (!check_v2_env_conflict("ONR_RR_V2_STOCK_ENC2", st_meta.stock_enc2, err) ||
                !check_v2_env_conflict("ONR_RR_V2_STOCK_ENC3", st_meta.stock_enc3, err) ||
                !check_v2_env_conflict("ONR_RR_V2_STOCK_DEC0", st_meta.stock_dec0, err) ||
                !check_v2_env_conflict("ONR_RR_V2_HFA_DEC0", st_meta.hfa_dec0, err) ||
                !check_v2_env_conflict("ONR_RR_V2_ENC2_RELU", st_meta.enc2_relu, err) ||
                !check_v2_env_conflict("ONR_RR_V2_L0_MLP_RELU", st_meta.l0_mlp_relu, err)) {
                last_init_error_ = err;
                diag_log("%s", last_init_error_.c_str());
                return false;
            }
            v2_stock_enc2_ = st_meta.stock_enc2;
            v2_stock_enc3_ = st_meta.stock_enc3;
            v2_stock_dec0_ = st_meta.stock_dec0;
            v2_hfa_dec0_ = st_meta.hfa_dec0;
            v2_hfa_dec1_only_ = st_meta.hfa_dec1_only;
            v2_enc2_relu_ = st_meta.enc2_relu;
            v2_l0_mlp_relu_ = st_meta.l0_mlp_relu;
        } else {
            if (!load_onrv2c1(v2_path, v2w, err, expected_base)) {
                last_init_error_ = "[openrr v2] ERROR: failed to load ONRV2C1 '" +
                                   slim_path_to_u8(std::filesystem::path(v2_path)) + "': " + err;
                diag_log("%s", last_init_error_.c_str());
                return false;
            }
            const bool app_def = !v2_weights_override_path_.empty() && v2_bundled_a_pp_;
            v2_stock_enc2_ = v2_parse_env_bool_default("ONR_RR_V2_STOCK_ENC2", app_def);
            v2_stock_enc3_ = v2_parse_env_bool_default("ONR_RR_V2_STOCK_ENC3", app_def);
            v2_stock_dec0_ = v2_parse_env_bool_default("ONR_RR_V2_STOCK_DEC0", app_def);
            v2_hfa_dec0_ = v2_parse_env_bool_default("ONR_RR_V2_HFA_DEC0", app_def);
            v2_enc2_relu_ = v2_parse_env_bool_default("ONR_RR_V2_ENC2_RELU", false);
            v2_l0_mlp_relu_ = v2_parse_env_bool_default("ONR_RR_V2_L0_MLP_RELU", false);
        }

        const OnrV2C1Header& hdr = v2w.header;
        const int env_l2 = v2_parse_env_int("ONR_RR_V2_L2_1P");
        v2_l2_mode_ = (env_l2 == 1) ? 1 : 2;
        if (const char* env_ip = std::getenv("ONR_RR_V2_L2_INPLACE"); env_ip && *env_ip) {
            const bool want_ip = std::atoi(env_ip) != 0;
            if (want_ip && (hdr.flags & kV2FlagL2InplaceOk) == 0u) {
                last_init_error_ = "[openrr v2] ERROR: ONR_RR_V2_L2_INPLACE=1 requested but ONRV2C1 lacks L2_INPLACE_OK flag";
                diag_log("%s", last_init_error_.c_str());
                return false;
            }
            v2_l2_inplace_ = want_ip;
        } else {
            v2_l2_inplace_ = (hdr.flags & kV2FlagL2InplaceOk) != 0u;
        }
        const int env_l3 = v2_parse_env_int("ONR_RR_V2_L3_1P");
        v2_l3_mode_ = (env_l3 == 2) ? 2 : 1;
#else
        if (!load_onrv2c1(v2_path, v2w, err, expected_base)) {
            last_init_error_ = "[openrr v2] ERROR: failed to load ONRV2C1 '" +
                               slim_path_to_u8(std::filesystem::path(v2_path)) + "': " + err;
            diag_log("%s", last_init_error_.c_str());
            return false;
        }
        const bool app_def = !v2_weights_override_path_.empty() && v2_bundled_a_pp_;
        v2_stock_enc2_ = app_def;
        v2_stock_enc3_ = app_def;
        v2_stock_dec0_ = app_def;
        v2_hfa_dec0_ = app_def;
        v2_enc2_relu_ = false;
        v2_l0_mlp_relu_ = false;

        const OnrV2C1Header& hdr = v2w.header;
        v2_l2_mode_ = 2;
        v2_l2_inplace_ = (hdr.flags & kV2FlagL2InplaceOk) != 0u;
        v2_l3_mode_ = 1;
#endif
        v2_deep_relu_ = (hdr.flags & kV2FlagDeepReluL45) != 0u;
        v2_k32_steady_ = (hdr.flags & kV2FlagK32Steady) != 0u;
        v2_k32_sss_ = v2_k32_steady_ && ((hdr.flags & kV2FlagK32Sss) != 0u);
        v2_l1_qk_ = (hdr.flags & kV2FlagL1Shqk) != 0u;
        v2_dec0_half_ = ((hdr.flags & kV2FlagDec0Half) != 0u) && !v2_stock_dec0_;
        v2_dec0_hid_ = hdr.dec0_hid;

        v2_scales_.s_dfn_enc1 = hdr.s_dfn_enc1_f16;
        v2_scales_.s_dfn_dec1 = hdr.s_dfn_dec1_f16;
        v2_scales_.s_skip_dec1 = hdr.s_skip_dec1_f16;
        v2_scales_.s_dfn_enc2 = hdr.s_dfn_enc2_f16;
        v2_scales_.s_dfn_dec2 = hdr.s_dfn_dec2_f16;
        v2_scales_.s_skip_dec2 = hdr.s_skip_dec2_f16;
        v2_scales_.s_dfn_enc3 = hdr.s_dfn_enc3_f16;
        v2_scales_.s_dfn_dec3 = hdr.s_dfn_dec3_f16;
        v2_scales_.s_skip_dec3 = hdr.s_skip_dec3_f16;
        v2_scales_.s_dfn_dec0 = hdr.s_dfn_dec0_f16;
        v2_scales_.s_skip_dec0 = hdr.s_skip_dec0_f16;
        v2_scales_.head_k_scale = hdr.head_k_scale;
        v2_scales_.head_k_tanh = hdr.head_k_tanh;

        const size_t stride = pack_fp8 ? 1u : 2u;
        auto upload_sec = [&](uint64_t off, uint64_t len) -> Buffer {
            std::vector<uint8_t> tmp(size_t(len) + 64u, 0u);
            std::memcpy(tmp.data(), v2w.payload.data() + off, size_t(len));
            Buffer b = dev_->create(tmp.size());
            dev_->upload(b, tmp.data(), tmp.size());
            fixed_.push_back(b);
            return b;
        };
        auto upload_v2_sec = [&](uint64_t sec_off, uint64_t sec_len, Buffer& out_buf) -> bool {
            std::vector<uint8_t> tmp(size_t(sec_len) * stride + 64u, 0u);
            if (pack_fp8) {
                std::memcpy(tmp.data(), v2w.payload.data() + sec_off, size_t(sec_len));
                std::string wt_err;
                if (!tile_slim_entries_inplace(tmp.data(), v2w.entries, sec_off, sec_len, wt_err)) {
                    last_init_error_ = "[openrr v2] ERROR: " + wt_err;
                    diag_log("%s", last_init_error_.c_str());
                    return false;
                }
            } else {
                for (const auto& e : v2w.entries) {
                    if (e.offset_rel < sec_off || e.offset_rel >= sec_off + sec_len) continue;
                    if (e.byte_size > (sec_off + sec_len) - e.offset_rel) {
                        last_init_error_ = "[openrr v2] ERROR: gfx11 v2 tensor exceeds section bounds";
                        diag_log("%s", last_init_error_.c_str());
                        return false;
                    }
                    auto* dst = tmp.data() + (e.offset_rel - sec_off) * stride;
                    const auto* src = v2w.payload.data() + e.offset_rel;
                    if (e.dtype == kSlimDtypeFP16) {
                        std::memcpy(dst, src, size_t(e.byte_size));
                        continue;
                    }
                    if (e.dtype != kSlimDtypeE4M3FN) {
                        last_init_error_ = "[openrr v2] ERROR: unsupported gfx11 v2 tensor dtype";
                        diag_log("%s", last_init_error_.c_str());
                        return false;
                    }
                    for (size_t i = 0; i < size_t(e.byte_size); ++i) {
                        const unsigned v = src[i], exp = (v >> 3) & 15u, m = v & 7u;
                        if ((v & 127u) == 127u) {
                            last_init_error_ = "[openrr v2] ERROR: non-finite gfx11 v2 weight";
                            diag_log("%s", last_init_error_.c_str());
                            return false;
                        }
                        const float value = std::ldexp(float(exp ? 8u + m : m), exp ? int(exp) - 10 : -9);
                        const uint16_t h = f2h((v & 128u) ? -value : value);
                        std::memcpy(dst + 2u * i, &h, sizeof(h));
                    }
                }
            }
            out_buf = dev_->create(tmp.size());
            dev_->upload(out_buf, tmp.data(), tmp.size());
            fixed_.push_back(out_buf);
            return true;
        };

        // Section 1: K32_STEADY embed weights + independent embed_b_k32steady_ (FP8 path only)
        if (pack_fp8) {
            embed_w_k32steady_ = upload_sec(kV2SecOffK32Embed, kV2SecBytesK32Embed);
            embed_b_k32steady_ = upload_sec(kV2SecOffK32EmbedB, kV2SecBytesK32EmbedB);
        }

        // Section 2: L1 L1 slim SHQK (28 canonical tensors enc1.*/dec1.*)
        if (!upload_v2_sec(kV2SecOffL1Slim, kV2SecBytesL1Slim, slim_wb_)) return false;
        auto bind_v2_l1 = [&](const char* key, uint64_t& dst) -> bool {
            const OnrSlimDirEntry* e = v2w.find(key);
            if (!e || e->offset_rel < kV2SecOffL1Slim ||
                (e->offset_rel - kV2SecOffL1Slim) + e->byte_size > kV2SecBytesL1Slim) {
                last_init_error_ = std::string("[openrr v2] ERROR: ONRV2C1 L1 tensor binding failed for ") + key;
                diag_log("%s", last_init_error_.c_str());
                return false;
            }
            dst = slim_wb_.addr + (e->offset_rel - kV2SecOffL1Slim) * stride;
            return true;
        };
        bool l1_ok = true;
        l1_ok = l1_ok && bind_v2_l1("enc1.w_mrg_in",  slim_w_.enc_w_mrg_in);
        l1_ok = l1_ok && bind_v2_l1("enc1.b_mrg_in",  slim_w_.enc_b_mrg_in);
        l1_ok = l1_ok && bind_v2_l1("enc1.w_qkv",     slim_w_.enc_w_qkv);
        l1_ok = l1_ok && bind_v2_l1("enc1.b_qkv",     slim_w_.enc_b_qkv);
        l1_ok = l1_ok && bind_v2_l1("enc1.rpb",       slim_w_.enc_rpb);
        l1_ok = l1_ok && bind_v2_l1("enc1.w_proj",    slim_w_.enc_w_proj);
        l1_ok = l1_ok && bind_v2_l1("enc1.b_proj",    slim_w_.enc_b_proj);
        l1_ok = l1_ok && bind_v2_l1("enc1.w_fc1",     slim_w_.enc_w_fc1);
        l1_ok = l1_ok && bind_v2_l1("enc1.b_fc1",     slim_w_.enc_b_fc1);
        l1_ok = l1_ok && bind_v2_l1("enc1.w_fc2",     slim_w_.enc_w_fc2);
        l1_ok = l1_ok && bind_v2_l1("enc1.b_fc2",     slim_w_.enc_b_fc2);
        l1_ok = l1_ok && bind_v2_l1("enc1.w_dfn",     slim_w_.enc_w_dfn);
        l1_ok = l1_ok && bind_v2_l1("enc1.b_dfn",     slim_w_.enc_b_dfn);
        l1_ok = l1_ok && bind_v2_l1("enc1.w_mrg_out", slim_w_.enc_w_mrg_out);
        l1_ok = l1_ok && bind_v2_l1("enc1.b_mrg_out", slim_w_.enc_b_mrg_out);
        l1_ok = l1_ok && bind_v2_l1("dec1.w_up",      slim_w_.dec_w_up);
        l1_ok = l1_ok && bind_v2_l1("dec1.b_up",      slim_w_.dec_b_up);
        l1_ok = l1_ok && bind_v2_l1("dec1.w_qkv",     slim_w_.dec_w_qkv);
        l1_ok = l1_ok && bind_v2_l1("dec1.b_qkv",     slim_w_.dec_b_qkv);
        l1_ok = l1_ok && bind_v2_l1("dec1.rpb",       slim_w_.dec_rpb);
        l1_ok = l1_ok && bind_v2_l1("dec1.w_proj",    slim_w_.dec_w_proj);
        l1_ok = l1_ok && bind_v2_l1("dec1.b_proj",    slim_w_.dec_b_proj);
        l1_ok = l1_ok && bind_v2_l1("dec1.w_fc1",     slim_w_.dec_w_fc1);
        l1_ok = l1_ok && bind_v2_l1("dec1.b_fc1",     slim_w_.dec_b_fc1);
        l1_ok = l1_ok && bind_v2_l1("dec1.w_fc2",     slim_w_.dec_w_fc2);
        l1_ok = l1_ok && bind_v2_l1("dec1.b_fc2",     slim_w_.dec_b_fc2);
        l1_ok = l1_ok && bind_v2_l1("dec1.w_dfn",     slim_w_.dec_w_dfn);
        l1_ok = l1_ok && bind_v2_l1("dec1.b_dfn",     slim_w_.dec_b_dfn);
        if (!l1_ok) return false;
        slim_.enabled = true;
        slim_.hid = hdr.l1_hid;
        slim_.shift_enc_even = 2;
        slim_.shift_enc_odd = 2;
        slim_.shift_dec_even = 0;
        slim_.shift_dec_odd = 0;
        slim_.profile_tag = v2w.profile_tag;

        // Section 3: L2-1P (266,752 B = 133,120 l2e + 133,632 l2d)
        if (!upload_v2_sec(kV2SecOffL21p, kV2SecBytesL21p, v2_l2_wb_)) return false;
        v2_l2e_addr_ = v2_l2_wb_.addr;
        v2_l2d_addr_ = v2_l2_wb_.addr + kSizeL2eBlob * stride;

        // Section 4: L3-1P (456,704 B = 228,096 l3e + 228,608 l3d)
        if (!upload_v2_sec(kV2SecOffL31p, kV2SecBytesL31p, v2_l3_wb_)) return false;
        v2_l3e_addr_ = v2_l3_wb_.addr;
        v2_l3d_addr_ = v2_l3_wb_.addr + kSizeL3eBlob * stride;

        // Section 5: Dec0-Half-1P (51,456 B H96 / 45,056 B H64)
        const uint64_t dec0_bytes = (v2_dec0_hid_ == 64u) ? kV2SecBytesDec0H64 : kV2SecBytesDec0H96;
        if (!upload_v2_sec(kV2SecOffDec0Half, dec0_bytes, v2_dec0_wb_)) return false;

        v2_loaded_ = true;
        v2_profile_tag_ = v2w.profile_tag;
        diag_log("[openrr v2] loaded %s profile=%s dec0_hid=%u l2_mode=%d inplace=%d l3_mode=%d stock=%d/%d/%d k32=%d k32_sss=%d dr=%d hfa_dec0=%d hfa_dec1_only=%d enc2_relu=%d l0_mlp_relu=%d payload=%lluB payload_sha256=%s file_sha256=%s base_sha_ok=%d",
#ifdef OPENRR_DEV_SAFETENSORS
                 is_st ? "SAFETENSORS" : "ONRV2C1",
#else
                 "ONRV2C1",
#endif
                 v2_profile_tag_.empty() ? "<unnamed>" : v2_profile_tag_.c_str(),
                 v2_dec0_hid_, v2_l2_mode_, v2_l2_inplace_ ? 1 : 0, v2_l3_mode_,
                 v2_stock_enc2_ ? 1 : 0, v2_stock_enc3_ ? 1 : 0, v2_stock_dec0_ ? 1 : 0,
                 v2_k32_steady_ ? 1 : 0, v2_k32_sss_ ? 1 : 0, v2_deep_relu_ ? 1 : 0,
                 v2_hfa_dec0_ ? 1 : 0, v2_hfa_dec1_only_ ? 1 : 0,
                 v2_enc2_relu_ ? 1 : 0, v2_l0_mlp_relu_ ? 1 : 0,
                 (unsigned long long)v2w.payload.size(),
                 v2w.payload_sha256_hex.c_str(),
                 v2w.file_sha256_hex.c_str(),
                 v2w.base_sha_checked ? 1 : 0);
        return true;
    }

#ifdef OPENRR_DEV_SAFETENSORS
    v2_l2_mode_ = v2_parse_env_int("ONR_RR_V2_L2_1P");
    v2_l2_inplace_ = v2_parse_env_int("ONR_RR_V2_L2_INPLACE") != 0;
    v2_l3_mode_ = v2_parse_env_int("ONR_RR_V2_L3_1P");
    v2_deep_relu_ = v2_parse_env_int("ONR_RR_V2_DEEP_RELU") != 0;

    if (v2_l2_mode_ != 0) {
        const size_t total = kSizeL2eBlob + kSizeL2dBlob;
        std::vector<uint8_t> buf(total + 64, 0);
        V2DetRng rng(0x56324C325F315001ull);
        size_t nz = 0;
        uint8_t* e = buf.data();
        v2_fill_e4m3_gauss(e + kOffL2eWQkv,    288u * 96u,  1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (e + kOffL2eBQkv,    288u,        0.0f, 0.05f,              rng);
        v2_fill_rpb_gauss (e + kOffL2eRpb,     3u,                                    rng);
        v2_fill_e4m3_gauss(e + kOffL2eWProj,   96u * 96u,   1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (e + kOffL2eBProj,   96u,         0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(e + kOffL2eWFc1,    288u * 96u,  1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (e + kOffL2eBFc1,    144u,        0.0f, 0.05f,              rng);
        v2_fill_f16_gauss (e + kOffL2eBFc1 + 288u, 144u,    0.30f, 0.10f,             rng);
        v2_fill_e4m3_gauss(e + kOffL2eWFc2,    96u * 144u,  1.0f / std::sqrt(144.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL2eBFc2,    96u,         0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(e + kOffL2eWDfn,    3u * 96u,    1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (e + kOffL2eBDfn,    3u,          0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(e + kOffL2eWMrgOut, 128u * 384u, 1.0f / std::sqrt(384.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL2eBMrgOut, 128u,        0.0f, 0.05f,              rng);

        uint8_t* d = buf.data() + kSizeL2eBlob;
        v2_fill_e4m3_gauss(d + kOffL2dWUp,     384u * 128u, 1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL2dBUp,     384u,        0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(d + kOffL2dWQkv,    288u * 96u,  1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (d + kOffL2dBQkv,    288u,        0.0f, 0.05f,              rng);
        v2_fill_rpb_gauss (d + kOffL2dRpb,     3u,                                    rng);
        v2_fill_e4m3_gauss(d + kOffL2dWProj,   96u * 96u,   1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (d + kOffL2dBProj,   96u,         0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(d + kOffL2dWFc1,    288u * 96u,  1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (d + kOffL2dBFc1,    144u,        0.0f, 0.05f,              rng);
        v2_fill_f16_gauss (d + kOffL2dBFc1 + 288u, 144u,    0.30f, 0.10f,             rng);
        v2_fill_e4m3_gauss(d + kOffL2dWFc2,    96u * 144u,  1.0f / std::sqrt(144.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL2dBFc2,    96u,         0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(d + kOffL2dWDfn,    4u * 96u,    1.0f / std::sqrt(96.0f),  rng, nz);
        v2_fill_f16_gauss (d + kOffL2dBDfn,    4u,          0.0f, 0.05f,              rng);

        if (pack_fp8) {
            tile_wt16_inplace(e + kOffL2eWQkv,    288u, 96u);
            tile_wt16_inplace(e + kOffL2eWProj,   96u,  96u,  false, true);
            tile_wt16_inplace(e + kOffL2eWFc1,    288u, 96u,  false, true);
            tile_wt16_inplace(e + kOffL2eWFc2,    96u,  144u, true,  true);
            tile_wt16_inplace(e + kOffL2eWDfn,    16u,  96u);
            tile_wt16_inplace(e + kOffL2eWMrgOut, 128u, 384u);
            tile_wt16_inplace(d + kOffL2dWUp,     384u, 128u);
            tile_wt16_inplace(d + kOffL2dWQkv,    288u, 96u);
            tile_wt16_inplace(d + kOffL2dWProj,   96u,  96u,  false, true);
            tile_wt16_inplace(d + kOffL2dWFc1,    288u, 96u,  false, true);
            tile_wt16_inplace(d + kOffL2dWFc2,    96u,  144u, true,  true);
            tile_wt16_inplace(d + kOffL2dWDfn,    16u,  96u);
        }

        v2_l2_wb_ = dev_->create(buf.size());
        dev_->upload(v2_l2_wb_, buf.data(), buf.size());
        fixed_.push_back(v2_l2_wb_);
        v2_l2e_addr_ = v2_l2_wb_.addr;
        v2_l2d_addr_ = v2_l2_wb_.addr + kSizeL2eBlob;
        diag_log("[openrr v2] L2-1P enabled mode=%d (%s) inplace=%d weights=%lluB nz_e4m3=%llu",
                 v2_l2_mode_, v2_l2_mode_ == 2 ? "2w/ls=64" : "1w/ls=128",
                 v2_l2_inplace_ ? 1 : 0, (unsigned long long)v2_l2_wb_.size, (unsigned long long)nz);
    }

    if (v2_l3_mode_ != 0) {
        const size_t total = kSizeL3eBlob + kSizeL3dBlob;
        std::vector<uint8_t> buf(total + 64, 0);
        V2DetRng rng(0x56324C335F315002ull);
        size_t nz = 0;
        uint8_t* e = buf.data();
        v2_fill_e4m3_gauss(e + kOffL3eWQkv,    384u * 128u, 1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL3eBQkv,    384u,        0.0f, 0.05f,              rng);
        v2_fill_rpb_gauss (e + kOffL3eRpb,     4u,                                    rng);
        v2_fill_e4m3_gauss(e + kOffL3eWProj,   128u * 128u, 1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL3eBProj,   128u,        0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(e + kOffL3eWFc1,    384u * 128u, 1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL3eBFc1,    192u,        0.0f, 0.05f,              rng);
        v2_fill_f16_gauss (e + kOffL3eBFc1 + 384u, 192u,    0.30f, 0.10f,             rng);
        v2_fill_e4m3_gauss(e + kOffL3eWFc2,    128u * 192u, 1.0f / std::sqrt(192.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL3eBFc2,    128u,        0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(e + kOffL3eWDfn,    3u * 128u,   1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL3eBDfn,    3u,          0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(e + kOffL3eWMrgOut, 160u * 512u, 1.0f / std::sqrt(512.0f), rng, nz);
        v2_fill_f16_gauss (e + kOffL3eBMrgOut, 160u,        0.0f, 0.05f,              rng);

        uint8_t* d = buf.data() + kSizeL3eBlob;
        v2_fill_e4m3_gauss(d + kOffL3dWUp,     512u * 160u, 1.0f / std::sqrt(160.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL3dBUp,     512u,        0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(d + kOffL3dWQkv,    384u * 128u, 1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL3dBQkv,    384u,        0.0f, 0.05f,              rng);
        v2_fill_rpb_gauss (d + kOffL3dRpb,     4u,                                    rng);
        v2_fill_e4m3_gauss(d + kOffL3dWProj,   128u * 128u, 1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL3dBProj,   128u,        0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(d + kOffL3dWFc1,    384u * 128u, 1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL3dBFc1,    192u,        0.0f, 0.05f,              rng);
        v2_fill_f16_gauss (d + kOffL3dBFc1 + 384u, 192u,    0.30f, 0.10f,             rng);
        v2_fill_e4m3_gauss(d + kOffL3dWFc2,    128u * 192u, 1.0f / std::sqrt(192.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL3dBFc2,    128u,        0.0f, 0.05f,              rng);
        v2_fill_e4m3_gauss(d + kOffL3dWDfn,    4u * 128u,   1.0f / std::sqrt(128.0f), rng, nz);
        v2_fill_f16_gauss (d + kOffL3dBDfn,    4u,          0.0f, 0.05f,              rng);

        if (pack_fp8) {
            tile_wt16_inplace(e + kOffL3eWQkv,    384u, 128u);
            tile_wt16_inplace(e + kOffL3eWProj,   128u, 128u, false, true);
            tile_wt16_inplace(e + kOffL3eWFc1,    384u, 128u, false, true);
            tile_wt16_inplace(e + kOffL3eWFc2,    128u, 192u, true,  true);
            tile_wt16_inplace(e + kOffL3eWDfn,    16u,  128u);
            tile_wt16_inplace(e + kOffL3eWMrgOut, 160u, 512u);
            tile_wt16_inplace(d + kOffL3dWUp,     512u, 160u);
            tile_wt16_inplace(d + kOffL3dWQkv,    384u, 128u);
            tile_wt16_inplace(d + kOffL3dWProj,   128u, 128u, false, true);
            tile_wt16_inplace(d + kOffL3dWFc1,    384u, 128u, false, true);
            tile_wt16_inplace(d + kOffL3dWFc2,    128u, 192u, true,  true);
            tile_wt16_inplace(d + kOffL3dWDfn,    16u,  128u);
        }

        v2_l3_wb_ = dev_->create(buf.size());
        dev_->upload(v2_l3_wb_, buf.data(), buf.size());
        fixed_.push_back(v2_l3_wb_);
        v2_l3e_addr_ = v2_l3_wb_.addr;
        v2_l3d_addr_ = v2_l3_wb_.addr + kSizeL3eBlob;
        diag_log("[openrr v2] L3-1P enabled mode=%d (%s) weights=%lluB nz_e4m3=%llu",
                 v2_l3_mode_, v2_l3_mode_ == 2 ? "full-frame" : "m5-halfband",
                 (unsigned long long)v2_l3_wb_.size, (unsigned long long)nz);
    }

    if (v2_deep_relu_) {
        diag_log("[openrr v2] DeepReLU L4..L5 enabled");
    }

    if (v2_dec0_half_) {
        const uint32_t hid = v2_dec0_hid_;
        const size_t off_w_mrg_in    = 0;
        const size_t off_b_mrg_in    = 8192;
        const size_t off_w_qkv       = 8448;
        const size_t off_b_qkv       = 20736;
        const size_t off_rpb         = 21248;
        const size_t off_w_proj      = 22272;
        const size_t off_b_proj      = 26368;
        const size_t off_w_fc1       = 26624;
        const size_t off_b_fc1       = off_w_fc1 + size_t(2u * hid * 64u);
        const size_t off_w_fc2       = (off_b_fc1 + size_t(4u * hid) + 255u) & ~size_t(255u);
        const size_t off_b_fc2       = off_w_fc2 + size_t(64u * hid);
        const size_t off_w_head_main = off_b_fc2 + 256u;
        const size_t off_b_head_main = off_w_head_main + 4096u;
        const size_t off_w_head_tail = off_b_head_main + 256u;
        const size_t off_b_head_tail = off_w_head_tail + 1024u;
        const size_t total_bytes     = off_b_head_tail + 256u;

        std::vector<uint8_t> buf(total_bytes + 64u, 0u);
        std::mt19937 rng(0x56324430u ^ hid);
        auto fill_e4m3 = [&](size_t off, size_t n_rows, size_t n_cols, size_t active_rows) {
            const float sigma = 1.0f / std::sqrt(float(n_cols));
            std::normal_distribution<float> dist(0.0f, sigma);
            for (size_t r = 0; r < active_rows; ++r) {
                for (size_t c = 0; c < n_cols; ++c) {
                    const float v = std::clamp(dist(rng), -4.0f, 4.0f);
                    buf[off + r * n_cols + c] = e4m3_rne(f2h(v));
                }
            }
            (void)n_rows;
        };
        auto fill_fp16 = [&](size_t off, size_t count, float sigma) {
            std::normal_distribution<float> dist(0.0f, sigma);
            uint16_t* dst = reinterpret_cast<uint16_t*>(buf.data() + off);
            for (size_t i = 0; i < count; ++i) {
                const float v = std::clamp(dist(rng), -2.0f, 2.0f);
                dst[i] = f2h(v);
            }
        };
        fill_e4m3(off_w_mrg_in, 64, 128, 64);
        fill_fp16(off_b_mrg_in, 64, 0.05f);
        fill_e4m3(off_w_qkv, 192, 64, 192);
        fill_fp16(off_b_qkv, 192, 0.05f);
        fill_fp16(off_rpb, 512, 0.20f);
        fill_e4m3(off_w_proj, 64, 64, 64);
        fill_fp16(off_b_proj, 64, 0.05f);
        fill_e4m3(off_w_fc1, size_t(2u * hid), 64, size_t(2u * hid));
        fill_fp16(off_b_fc1, size_t(2u * hid), 0.05f);
        fill_e4m3(off_w_fc2, 64, hid, 64);
        fill_fp16(off_b_fc2, 64, 0.05f);
        fill_e4m3(off_w_head_main, 64, 64, 64);
        fill_fp16(off_b_head_main, 64, 0.05f);
        fill_e4m3(off_w_head_tail, 16, 64, 8);
        fill_fp16(off_b_head_tail, 8, 0.05f);

        if (pack_fp8) {
            tile_wt16_inplace(buf.data() + off_w_mrg_in,    64u,              128u, false, true);
            tile_wt16_inplace(buf.data() + off_w_qkv,       192u,             64u);
            tile_wt16_inplace(buf.data() + off_w_proj,      64u,              64u,  false, true);
            tile_wt16_inplace(buf.data() + off_w_fc1,       size_t(2u * hid), 64u,  false, true);
            tile_wt16_inplace(buf.data() + off_w_fc2,       64u,              hid,  true,  true);
            tile_wt16_inplace(buf.data() + off_w_head_main, 64u,              64u,  false, true);
            tile_wt16_inplace(buf.data() + off_w_head_tail, 16u,              64u);
        }

        v2_dec0_wb_ = dev_->create(buf.size());
        dev_->upload(v2_dec0_wb_, buf.data(), buf.size());
        fixed_.push_back(v2_dec0_wb_);
    }

    if (v2_k32_steady_ && pack_fp8 && w.embed_w.size() >= 6144) {
        // Linear-folded steady K=32 embed weights packed for existing enc0_stage_32_64_k32_f_lt (100% pure GELU intact!):
        //   cols 0..15  <- compact [0..5, 6+9..8+11, 34..36, 12..15]
        //   cols 48..63 <- compact [16..25, 26+39..29+42, 37..38]
        //   fc2 [32][64] copied verbatim from stock embed_w.
        std::vector<uint8_t> d(w.embed_w.size() * 3, 0u);
        std::memcpy(d.data(), w.embed_w.data(), w.embed_w.size() * 2);
        const size_t e8 = w.embed_w.size() * 2;
        for (size_t i = 0; i < w.embed_w.size(); ++i) d[e8 + i] = e4m3_rne(w.embed_w[i]);
        auto w_at = [&](size_t r, size_t c) -> float { return h2f(w.embed_w[r * 64 + c]); };
        for (size_t r = 0; r < 64; ++r) {
            float k32[32];
            for (size_t c = 0; c < 6; ++c)  k32[c] = w_at(r, c);
            for (size_t c = 6; c < 9; ++c)  k32[c] = w_at(r, c) + w_at(r, c + 3);
            for (size_t c = 9; c < 12; ++c) k32[c] = w_at(r, c + 25);
            for (size_t c = 12; c < 26; ++c) k32[c] = w_at(r, c);
            for (size_t c = 26; c < 30; ++c) k32[c] = w_at(r, c) + w_at(r, c + 13);
            k32[30] = w_at(r, 37);
            k32[31] = w_at(r, 38);
            for (size_t c = 0; c < 16; ++c) {
                d[e8 + r * 64 + c]      = e4m3_rne(f2h(std::clamp(k32[c], -448.0f, 448.0f)));
                d[e8 + r * 64 + 48 + c] = e4m3_rne(f2h(std::clamp(k32[16 + c], -448.0f, 448.0f)));
            }
        }
        embed_w_k32steady_ = dev_->create(d.size() + 64u);
        dev_->upload(embed_w_k32steady_, d.data(), d.size());
        fixed_.push_back(embed_w_k32steady_);
        if (w.embed_b.size() >= 96) {
            std::vector<uint8_t> btmp(192u + 64u, 0u);
            std::memcpy(btmp.data(), w.embed_b.data(), 192u);
            embed_b_k32steady_ = dev_->create(btmp.size());
            dev_->upload(embed_b_k32steady_, btmp.data(), btmp.size());
            fixed_.push_back(embed_b_k32steady_);
        }
    }

    if (v2_dec0_half_ || v2_k32_steady_ || v2_l1_qk_) {
        diag_log("[openrr v2] shallow flags: dec0_half=%d(hid=%u,wb=%lluB) k32_steady=%d(k32_sss=%d,emb=%lluB,embb=%lluB) l1_qk=%d",
                 v2_dec0_half_ ? 1 : 0, v2_dec0_hid_, (unsigned long long)v2_dec0_wb_.size,
                 v2_k32_steady_ ? 1 : 0, v2_k32_sss_ ? 1 : 0, (unsigned long long)embed_w_k32steady_.size,
                 (unsigned long long)embed_b_k32steady_.size,
                 v2_l1_qk_ ? 1 : 0);
    }
#else
    (void)w;
    (void)pack_fp8;
#endif
    return true;
}

void Engine::record_v2_enc2(Gpu& d, bool /*odd*/) {
    const I2 sz2 = shr(pad_, 2), sz3 = shr(pad_, 3);
    const int32_t sh = 2;  // constant shift=2 matching L1 slim (eliminates 8x8 tile seam isolation)
    const int32_t nwx = (sz2.x + 2 * sh) / 4;
    const int32_t nwy = (sz2.y + 2 * sh) / 4;
    V2EncL2PC pc{
        enc_l_[1].pooled.addr, enc_l_[2].tensor.addr,
        enc_l_[1].dfn_pool.addr, enc_l_[2].dfn.addr,
        enc_l_[2].dfn_pool.addr, enc_l_[2].pooled.addr,
        v2_l2e_addr_, sz2, sz3, sh, nwx, nwy, v2_scales_.s_dfn_enc2
    };
    const uint32_t groups = uint32_t(((nwx + 1) / 2) * ((nwy + 1) / 2));
    const char* kn = (v2_l2_mode_ == 2) ? "enc_l2_1p_2w" : "enc_l2_1p_1w";
    if (!lk_ || !lk_->has(kn)) throw std::runtime_error(std::string("missing v2 kernel: ") + kn);
    lk_->run(d, kn, &pc, sizeof pc, groups);
    d.barrier();
}

void Engine::record_v2_dec2(Gpu& d, uint64_t bt, uint64_t bd) {
    const I2 sz2 = shr(pad_, 2), sz3 = shr(pad_, 3);
    const uint64_t x_skip = enc_l_[2].tensor.addr;
    const uint64_t x_out = dec1_l_[2].tensor.addr;
    const uint64_t t2_bytes = uint64_t(sz2.x) * sz2.y * 96ull;
    const uint64_t t3_bytes = uint64_t(sz3.x) * sz3.y * 128ull;
    const uint64_t d2_bytes = uint64_t(sz2.x) * sz2.y * 8ull;
    auto iv_ov = [](uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) { return a0 < b1 && b0 < a1; };
    if (iv_ov(bt, bt + t3_bytes, x_out, x_out + t2_bytes) ||
        iv_ov(bt, bt + t3_bytes, dec1_l_[2].dfn.addr, dec1_l_[2].dfn.addr + d2_bytes) ||
        (!v2_l2_inplace_ && iv_ov(x_skip, x_skip + t2_bytes, x_out, x_out + t2_bytes)) ||
        (v2_l2_inplace_ && x_skip != x_out)) {
        throw std::runtime_error("DecL2-1P physical-interval invariant violated");
    }
    V2DecL2PC pc{
        bt, x_skip, x_out, bd, enc_l_[2].dfn.addr, dec1_l_[2].dfn.addr,
        v2_l2d_addr_, sz3, sz2, v2_scales_.s_skip_dec2, v2_scales_.s_dfn_dec2, 0u, 0u
    };
    const uint32_t groups = uint32_t((sz2.x / 8) * (sz2.y / 8));
    const char* kn = (v2_l2_mode_ == 2) ? "dec_l2_1p_2w" : "dec_l2_1p_1w";
    if (!lk_ || !lk_->has(kn)) throw std::runtime_error(std::string("missing v2 kernel: ") + kn);
    lk_->run(d, kn, &pc, sizeof pc, groups);
    d.barrier();
}

void Engine::record_v2_enc3(Gpu& d, bool /*odd*/, const Level& l2_src, bool use_p, bool half_active) {
    const I2 sz3 = shr(pad_, 3), sz4 = shr(pad_, 4);
    const Level& dst = use_p ? p_enc_[3] : enc_l_[3];
    const int32_t sh = 2;
    const int32_t nwx = (sz3.x + 2 * sh) / 4;
    const int32_t nwy = (sz3.y + 2 * sh) / 4;
    const int32_t nsx = (nwx + 1) / 2;
    const int32_t nsy = (nwy + 1) / 2;
    int32_t sy0 = 0, sy1 = nsy;
    if (half_active) {
        const bool top = (frame_ & 1u) == 0u;
        const int32_t mid_y = sz3.y / 2;
        sy0 = top ? 0 : std::max(0, (mid_y + sh) / 8);
        sy1 = top ? std::min(nsy, (mid_y + sh + 7) / 8) : nsy;
    }
    V2EncL3PC pc{
        l2_src.pooled.addr, dst.tensor.addr,
        l2_src.dfn_pool.addr, dst.dfn.addr,
        dst.dfn_pool.addr, dst.pooled.addr,
        v2_l3e_addr_, sz3, sz4, sh, nwx, nwy, sy0, v2_scales_.s_dfn_enc3, 0u
    };
    const uint32_t groups = uint32_t(nsx * std::max(0, sy1 - sy0));
    if (!lk_ || !lk_->has("enc_l3_1p_1w")) throw std::runtime_error("missing v2 kernel: enc_l3_1p_1w");
    lk_->run(d, "enc_l3_1p_1w", &pc, sizeof pc, groups);
    d.barrier();
}

void Engine::record_v2_dec3(Gpu& d, uint64_t bt, uint64_t bd, bool use_p, bool half_active,
                            uint64_t dst_t_override, uint64_t dst_d_override) {
    const I2 sz3 = shr(pad_, 3), sz4 = shr(pad_, 4);
    const uint64_t x_skip = use_p ? p_enc_[3].tensor.addr : enc_l_[3].tensor.addr;
    const uint64_t x_out = dst_t_override ? dst_t_override : (use_p ? p_dec1_[3].tensor.addr : dec1_l_[3].tensor.addr);
    const uint64_t skip_d = use_p ? p_enc_[3].dfn.addr : enc_l_[3].dfn.addr;
    const uint64_t dst_d = dst_d_override ? dst_d_override : (use_p ? p_dec1_[3].dfn.addr : dec1_l_[3].dfn.addr);
    const int32_t nsx = (sz3.x + 7) / 8;
    const int32_t nsy = (sz3.y + 7) / 8;
    int32_t sy0 = 0, sy1 = nsy;
    if (half_active) {
        const bool top = (frame_ & 1u) == 0u;
        const int32_t mid_y = sz3.y / 2;
        sy0 = top ? 0 : std::max(0, mid_y / 8);
        sy1 = top ? std::min(nsy, (mid_y + 7) / 8) : nsy;
    }
    V2DecL3PC pc{
        bt, x_skip, x_out, bd, skip_d, dst_d,
        v2_l3d_addr_, sz4, sz3, sy0, v2_scales_.s_skip_dec3, v2_scales_.s_dfn_dec3, 0u
    };
    const uint32_t groups = uint32_t(nsx * std::max(0, sy1 - sy0));
    if (!lk_ || !lk_->has("dec_l3_1p_1w")) throw std::runtime_error("missing v2 kernel: dec_l3_1p_1w");
    lk_->run(d, "dec_l3_1p_1w", &pc, sizeof pc, groups);
    d.barrier();
}

void Engine::record_v2_dec0_half(Gpu& d, uint64_t bt, uint64_t bd, uint64_t dfn_out_addr, int cur) {
    const I2 sz0 = pad_, sz1 = shr(pad_, 1);
    Dec0Half1pPC pc{
        enc_l_[0].tensor.addr, bt, bd, enc_l_[0].dfn.addr, dfn_out_addr,
        tile_.addr, mvf_.addr, hidden_[cur].addr, v2_dec0_wb_.addr,
        sz0, sz1, render_.x, render_.y,
        v2_scales_.s_skip_dec0, v2_scales_.s_dfn_dec0,
        v2_scales_.head_k_scale, v2_scales_.head_k_tanh
    };
    const uint32_t groups = uint32_t((sz1.x / 8) * (sz1.y / 8));
    const char* kn = (v2_dec0_hid_ == 64u) ? "dec0_half_1p_4w_h64" : "dec0_half_1p_4w_h96";
    lk_->run(d, kn, &pc, sizeof pc, groups);
}

}  // namespace onr
