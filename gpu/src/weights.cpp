// SPDX-License-Identifier: MIT
#include "opennr_rr/weights.hpp"
#include "onr_zlib_inflate.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#ifdef _MSC_VER
#pragma comment(lib, "bcrypt.lib")
#endif

namespace onr {

namespace {

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

struct LayoutRecord { uint32_t slot, count, offset; };
struct DllLayout {
    const char* version;
    const LayoutRecord* records;
    size_t nrecords;
    const LayoutRecord* imms;   // count = bytes
    size_t nimms;
    uint32_t lut_offset, lut_bytes;
    const char* sha256;         // of the records, the immediates and the LUT, in that order
};
#include "dlssd_layout_310_9_1_0.inc"
const DllLayout* const kLayouts[] = {&kLayout_310_9_1_0};

// Authoritative canonical ONRW01 payload SHA-256 for each known DllLayout (index matches kLayouts).
const char* const kLayoutBasePayloadSha256[] = {
    "f0791e4269f2165075f9129aab09d07303b6a3238db6333ab04b70f92e58f660",
};
static_assert(sizeof(kLayouts) / sizeof(kLayouts[0]) ==
              sizeof(kLayoutBasePayloadSha256) / sizeof(kLayoutBasePayloadSha256[0]),
              "kLayoutBasePayloadSha256 must match kLayouts");

// Authoritative canonical ONRW01 header base_version for each known DllLayout (index matches kLayouts).
// Distinct from DllLayout::version, which is a human-readable display label (e.g. "310.9.1.0 / 310.9.16.0").
const char* const kLayoutCanonicalBaseVersion[] = {
    "310.9.1.0",
};
static_assert(sizeof(kLayouts) / sizeof(kLayouts[0]) ==
              sizeof(kLayoutCanonicalBaseVersion) / sizeof(kLayoutCanonicalBaseVersion[0]),
              "kLayoutCanonicalBaseVersion must match kLayouts");

constexpr uint32_t kStride = 0x238;
constexpr int kWidth[11] = {32, 64, 96, 128, 160, 160, 160, 128, 96, 64, 32};

void sha256_bytes(const uint8_t* data, size_t size, uint8_t out[32]) {
    if (size > 0xFFFFFFFFull) throw std::runtime_error("SHA-256 input exceeds 4 GiB");
    NTSTATUS st = BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                             const_cast<uint8_t*>(data), ULONG(size), out, 32);
    if (st != 0) throw std::runtime_error("BCryptHash(SHA-256) failed");
}

std::string hex_encode(const uint8_t* bytes, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(n * 2, '\0');
    for (size_t i = 0; i < n; ++i) {
        s[2 * i] = kHex[bytes[i] >> 4];
        s[2 * i + 1] = kHex[bytes[i] & 0x0F];
    }
    return s;
}

bool hex_decode_32(const char* hex, uint8_t out[32]) {
    if (!hex || std::strlen(hex) != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(hex[2 * i]);
        const int lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

bool all_zero_bytes(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

std::string sha256_hex(const uint8_t* data, size_t size) {
    uint8_t h[32] = {};
    sha256_bytes(data, size, h);
    return hex_encode(h, 32);
}

std::string sha256_hex(const std::vector<uint8_t>& d) {
    return sha256_hex(d.data(), d.size());
}

std::string pe_version(const std::vector<uint8_t>& d) {
    const char16_t key[] = u"VS_VERSION_INFO";
    const uint8_t* k = reinterpret_cast<const uint8_t*>(key);
    auto it = std::search(d.begin(), d.end(), k, k + 30);
    if (it == d.end()) return "unknown";
    const uint8_t sig[4] = {0xBD, 0x04, 0xEF, 0xFE};
    auto s = std::search(it, d.end(), sig, sig + 4);
    if (s == d.end() || size_t(d.end() - s) < 16) return "unknown";
    uint32_t ms, ls;
    memcpy(&ms, &*s + 8, 4);
    memcpy(&ls, &*s + 12, 4);
    char b[64];
    snprintf(b, sizeof b, "%u.%u.%u.%u", ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF);
    return b;
}

// FP16 -> E4M3 (round to nearest even, saturate to 448) -> FP16, as the uploads store matrices
uint16_t q8(uint16_t h) {
    // built once, thread-safe: two features build their weights at the same time
    static const std::array<float, 0x7F> pos = [] {
        std::array<float, 0x7F> p{};
        for (int b = 0; b < 0x7F; ++b) {
            int e = (b >> 3) & 15, m = b & 7;
            p[b] = e ? std::ldexp(1.0f + float(m) / 8.0f, e - 7) : float(m) / 8.0f * std::ldexp(1.0f, -6);
        }
        return p;
    }();
    float x = h2f(h);
    if (std::isnan(x)) return 0x7E00;
    double a = std::min(std::fabs(double(x)), 448.0);
    int i = int(std::lower_bound(pos.begin(), pos.end(), a) - pos.begin());   // pos[i-1] < a <= pos[i]
    i = std::clamp(i, 1, 0x7E);
    double lo = pos[i - 1], hi = pos[i];
    bool pick_hi = (a - lo > hi - a) || ((a - lo == hi - a) && (i & 1) == 0);
    int code = a == 0 ? 0 : (pick_hi ? i : i - 1);
    float v = pos[code];
    return f2h(std::signbit(x) ? -v : v);
}

struct Table {
    std::map<uint32_t, H16> T;
    std::map<uint32_t, uint32_t> imm;   // slot -> immediate bits
    const H16& at(uint32_t slot) const {
        auto it = T.find(slot);
        if (it == T.end()) throw std::runtime_error("weight table has no slot " + std::to_string(slot));
        return it->second;
    }
    uint32_t im(uint32_t slot) const {
        auto it = imm.find(slot);
        if (it == imm.end()) throw std::runtime_error("no inline scalar for slot " + std::to_string(slot));
        return it->second;
    }
};

// rows x K matrix (q8 = E4M3 rounding of the stored value)
H16 mat(const Table& t, uint32_t slot, bool q = true) {
    H16 v = t.at(slot);
    if (q)
        for (auto& x : v) x = q8(x);
    return v;
}

void attn(const Table& t, uint32_t base, int C, BlockWeights& b, uint32_t rq, uint32_t ro, uint32_t rob, uint32_t rbias) {
    H16 qv = mat(t, base + rq);
    int X = int(qv.size() / C) / 2;
    b.C = C, b.X = X;
    b.in_a.assign(qv.begin(), qv.begin() + size_t(X) * C);
    b.in_b.assign(qv.begin() + size_t(X) * C, qv.end());
    b.out = mat(t, base + ro);
    b.out_b = t.at(base + rob);
    const H16& A = t.at(base + rbias);   // [H][64][64]
    int H = X / 32;
    b.bias.resize(size_t(H) * 4096);
    const float r2 = float(std::sqrt(2.0));
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j) {
                float a = h2f(A[size_t(h) * 4096 + i * 64 + j]), c = h2f(A[size_t(h) * 4096 + j * 64 + i]);
                volatile float s = a + c;   // fp32 sum, then fp32 product, then one rounding to fp16
                volatile float p = s * r2;
                b.bias[size_t(h) * 4096 + i * 64 + j] = f2h(p);
            }
}

void mlp(const Table& t, uint32_t base, BlockWeights& b, uint32_t r1, uint32_t rb1, uint32_t r2, uint32_t rb2) {
    b.fc1 = mat(t, base + r1);
    b.fc1_b = t.at(base + rb1);
    b.fc2 = mat(t, base + r2);
    b.fc2_b = t.at(base + rb2);
}

// Conv2d(C, Co, 2, stride 2) [Co][C][2][2] -> [Co][pos][C], K = pos * C + ci
void merge(const Table& t, uint32_t base, int C, H16& w, H16& bias, int& Co) {
    const H16& b = t.at(base + 0x190);
    Co = int(b.size());
    H16 src = mat(t, base + 0x180);
    size_t o = w.size();
    w.resize(o + size_t(Co) * 4 * C);
    for (int co = 0; co < Co; ++co)
        for (int ci = 0; ci < C; ++ci)
            for (int pos = 0; pos < 4; ++pos) w[o + size_t(co) * 4 * C + pos * C + ci] = src[(size_t(co) * C + ci) * 4 + pos];
    bias.insert(bias.end(), b.begin(), b.end());
}

// Linear(Cp, 4C) + PixelShuffle(2): [C][pos][Cp] -> [pos][C][Cp]; bias [C][pos] -> [pos][C]
void up(const Table& t, uint32_t base, int C, int Cp, StageWeights& s) {
    H16 w = mat(t, base + 0x1a0);
    const H16& b = t.at(base + 0x1b0);
    s.up_w.resize(w.size());
    s.up_b.resize(b.size());
    for (int c = 0; c < C; ++c)
        for (int pos = 0; pos < 4; ++pos) {
            for (int k = 0; k < Cp; ++k) s.up_w[(size_t(pos) * C + c) * Cp + k] = w[(size_t(c) * 4 + pos) * Cp + k];
            s.up_b[size_t(pos) * C + c] = b[size_t(c) * 4 + pos];
        }
    s.Cp = Cp;
}

void dfn(const Table& t, uint32_t base, int C, StageWeights& s) {
    const H16& b = t.at(base + 0x1d0);
    H16 w = mat(t, base + 0x1c0);
    s.dfn_w.assign(size_t(16) * C, 0);
    s.dfn_b.assign(16, 0);
    std::copy(w.begin(), w.end(), s.dfn_w.begin());
    std::copy(b.begin(), b.end(), s.dfn_b.begin());
}

#pragma pack(push, 1)
struct OnrwHeader {
    char magic[8];
    uint32_t format_ver;
    uint32_t flags;
    uint32_t tensor_count;
    uint32_t meta_bytes;
    char base_version[32];
    float enc0_scalars[4];
    float head_k_scale;
    float head_k_tanh;
    float post_gate;
    float reserved_f32;
    uint8_t payload_sha256[32];
    uint64_t payload_bytes;
    uint32_t reserved_u32[4];
};
struct OnrwStageMeta {
    int32_t C, X, Co, Cp;
    uint32_t ls;
    uint16_t s_dfn, s98;
};
struct OnrwDirEntry {
    char name[32];
    uint16_t dtype;
    uint16_t reserved;
    uint32_t elem_count;
    uint64_t offset_rel;
    uint64_t byte_size;
    uint64_t reserved64;
};

struct OnrwDiffHeader {
    char magic[12];
    uint32_t format_ver;
    uint32_t flags;
    uint32_t codec;
    uint32_t changed_tensor_count;
    uint32_t base_tensor_count;
    uint8_t base_onrw_sha256[32];
    uint8_t base_payload_sha256[32];
    uint8_t target_onrw_sha256[32];
    uint8_t target_payload_sha256[32];
    uint8_t body_sha256[32];
    uint64_t uncompressed_body_bytes;
    uint64_t compressed_body_bytes;
    char profile_tag[32];
    uint32_t reserved[4];
};
struct OnrwDiffRecHeader {
    uint32_t tensor_index;
    uint16_t name_len;
    uint16_t rec_mode;
    uint32_t zero_range_count;
    uint32_t reserved;
    uint64_t byte_size;
};
struct OnrwDiffZeroRange {
    uint32_t off;
    uint32_t len;
};
#pragma pack(pop)

static_assert(sizeof(OnrwHeader) == 144, "OnrwHeader size mismatch");
static_assert(sizeof(OnrwStageMeta) == 24, "OnrwStageMeta size mismatch");
static_assert(sizeof(OnrwDirEntry) == 64, "OnrwDirEntry size mismatch");
static_assert(sizeof(OnrwDiffHeader) == 256, "OnrwDiffHeader size mismatch");
static_assert(sizeof(OnrwDiffRecHeader) == 24, "OnrwDiffRecHeader size mismatch");
static_assert(sizeof(OnrwDiffZeroRange) == 8, "OnrwDiffZeroRange size mismatch");

constexpr size_t kOnrwHeaderMetaBytes = 88;  // offsetof(OnrwHeader, payload_sha256)
static_assert(offsetof(OnrwHeader, payload_sha256) == kOnrwHeaderMetaBytes, "payload_sha256 offset mismatch");

constexpr uint32_t kDiffFlagHasMetaXor = 1u << 0;
constexpr uint32_t kDiffKnownFlags = kDiffFlagHasMetaXor;
constexpr uint32_t kDiffCodecRaw = 0;
constexpr uint32_t kDiffCodecZlib = 1;
constexpr uint16_t kRecModeXor = 0;
constexpr uint16_t kRecModeZeroAndXor = 1;
constexpr size_t kMaxUncompressedDiffBody = 16ull * 1024ull * 1024ull;

const DllLayout* match_dll_layout(const std::vector<uint8_t>& d, size_t* out_idx = nullptr) {
    std::vector<uint8_t> blob;
    for (size_t li = 0; li < sizeof(kLayouts) / sizeof(kLayouts[0]); ++li) {
        const DllLayout* c = kLayouts[li];
        blob.clear();
        bool fits = size_t(c->lut_offset) + c->lut_bytes <= d.size();
        for (size_t i = 0; fits && i < c->nrecords; ++i) {
            const auto& r = c->records[i];
            fits = size_t(r.offset) + 2ull * r.count <= d.size();
            if (fits) blob.insert(blob.end(), d.begin() + r.offset, d.begin() + r.offset + 2ull * r.count);
        }
        for (size_t i = 0; fits && i < c->nimms; ++i) {
            const auto& r = c->imms[i];
            fits = size_t(r.offset) + r.count <= d.size();
            if (fits) blob.insert(blob.end(), d.begin() + r.offset, d.begin() + r.offset + r.count);
        }
        if (!fits) continue;
        blob.insert(blob.end(), d.begin() + c->lut_offset, d.begin() + c->lut_offset + c->lut_bytes);
        if (sha256_hex(blob) == c->sha256) {
            if (out_idx) *out_idx = li;
            return c;
        }
    }
    return nullptr;
}

bool build_weights_from_dll_file(const std::wstring& path, Weights& w, std::string& err) {
    try {
        std::ifstream f(std::filesystem::path(path), std::ios::binary);
        if (!f) throw std::runtime_error("cannot read the file");
        std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), {});
        Weights tmp;
        tmp.version = pe_version(d);
        size_t layout_idx = 0;
        const DllLayout* L = match_dll_layout(d, &layout_idx);
        if (!L) {
            std::string known;
            for (const DllLayout* c : kLayouts) known += std::string(known.empty() ? "" : ", ") + c->version;
            throw std::runtime_error("version " + tmp.version + " is not a build whose weight layout is known (" + known + ")");
        }
        tmp.canonical_base_version = kLayoutCanonicalBaseVersion[layout_idx];
        if (hex_decode_32(kLayoutBasePayloadSha256[layout_idx], tmp.base_payload_sha256)) {
            tmp.has_base_payload_sha256 = true;
        }
        Table t;
        for (size_t i = 0; i < L->nrecords; ++i) {
            const auto& r = L->records[i];
            H16 v(r.count);
            memcpy(v.data(), d.data() + r.offset, 2ull * r.count);
            t.T[r.slot] = std::move(v);
        }
        for (size_t i = 0; i < L->nimms; ++i) {
            uint32_t v = 0;
            memcpy(&v, d.data() + L->imms[i].offset, L->imms[i].count);
            t.imm[L->imms[i].slot] = v;
        }
        tmp.lut.resize(L->lut_bytes / 2);
        memcpy(tmp.lut.data(), d.data() + L->lut_offset, L->lut_bytes);

        // enc0: embed MLP (unquantized), block, DFN
        {
            const H16 &f1 = t.at(0x0), &f2 = t.at(0x20), &b1 = t.at(0x10), &b2 = t.at(0x30);
            tmp.embed_w.assign(64 * 64 + 32 * 64, 0);
            for (int r = 0; r < 64; ++r)
                for (int k = 0; k < 43; ++k) tmp.embed_w[r * 64 + k] = f1[r * 43 + k];
            std::copy(f2.begin(), f2.end(), tmp.embed_w.begin() + 64 * 64);
            tmp.embed_b = b1;
            tmp.embed_b.insert(tmp.embed_b.end(), b2.begin(), b2.end());
        }
        for (int s = 0; s < 6; ++s) {
            uint32_t base = s * kStride;
            StageWeights& st = tmp.enc[s];
            attn(t, base, kWidth[s], st.b, 0x50, 0x60, 0x70, 0x80);
            mlp(t, base, st.b, 0xa0, 0xb0, 0xc0, 0xd0);
            if (s >= 1 && s <= 4) merge(t, base, kWidth[s], st.mrg_w, st.mrg_b, st.Co);
            else st.mrg_w.assign(16, 0), st.mrg_b.assign(16, 0);
            if (s == 1) {
                int ci;
                merge(t, 0, kWidth[0], st.mrg_w, st.mrg_b, ci);
            }
            dfn(t, base, kWidth[s], st);
            st.s_dfn = t.at(base + 0x1e0)[0];
            st.b.ls = t.im(base + 0x220);
        }
        for (int s = 6; s <= 10; ++s) {
            uint32_t base = s * kStride;
            int lv = 10 - s, C = kWidth[s];
            StageWeights& a = tmp.dec0[lv];
            StageWeights& b = tmp.dec1[lv];
            up(t, base, C, kWidth[s - 1], a);
            attn(t, base, C, a.b, 0x50, 0x60, 0x70, 0x80);
            mlp(t, base, a.b, 0xa0, 0xb0, 0xc0, 0xd0);
            attn(t, base, C, b.b, 0xf0, 0x100, 0x110, 0x120);
            mlp(t, base, b.b, 0x140, 0x150, 0x160, 0x170);
            if (s < 10) dfn(t, base, C, b);
            a.s_dfn = b.s_dfn = t.at(base + 0x1e0)[0];
            a.b.ls = t.im(base + 0x220);
            b.b.ls = t.im(base + 0x224);
            a.s98 = b.s98 = s < 10 ? uint16_t(t.im(base + 0x228)) : uint16_t(t.im(0x1858) & 0xFFFF);
        }
        auto f32 = [](uint32_t b) { float x; memcpy(&x, &b, 4); return x; };
        tmp.enc0_scalars[0] = f32(t.im(0x230));
        tmp.enc0_scalars[1] = f32(t.im(0x234));
        tmp.enc0_scalars[2] = h2f(uint16_t(t.im(0x185c)));
        tmp.enc0_scalars[3] = h2f(uint16_t(t.im(0x1858) >> 16));
        tmp.head_k_tanh = std::exp(h2f(t.at(0x1830)[0]));
        tmp.post_gate = std::exp(h2f(t.at(0x1840)[0]));
        w = std::move(tmp);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool parse_onrw01_buffer(const uint8_t* raw_data, size_t raw_size, const std::string& source_label,
                         Weights& w, std::string& err) {
    try {
        if (raw_size < sizeof(OnrwHeader)) throw std::runtime_error("ONRW01 buffer truncated");
        OnrwHeader hdr{};
        std::memcpy(&hdr, raw_data, sizeof hdr);
        if (std::memcmp(hdr.magic, "ONRW01\0\0", 8) != 0) throw std::runtime_error("bad ONRW01 magic");
        if (hdr.format_ver != 1) throw std::runtime_error("unsupported ONRW01 version");
        if (hdr.meta_bytes != 16 * sizeof(OnrwStageMeta)) throw std::runtime_error("unexpected ONRW01 meta_bytes");
        if (raw_size - sizeof(OnrwHeader) != hdr.payload_bytes) throw std::runtime_error("ONRW01 payload size mismatch");
        const size_t dir_end = size_t(hdr.meta_bytes) + size_t(hdr.tensor_count) * sizeof(OnrwDirEntry);
        if (dir_end > hdr.payload_bytes)
            throw std::runtime_error("ONRW01 directory out of bounds");
        if (hdr.tensor_count != 16 * 15 + 3) throw std::runtime_error("unexpected ONRW01 tensor count");

        const uint8_t* payload = raw_data + sizeof(OnrwHeader);
        uint8_t digest[32] = {};
        sha256_bytes(payload, size_t(hdr.payload_bytes), digest);
        if (std::memcmp(digest, hdr.payload_sha256, 32) != 0) throw std::runtime_error("ONRW01 payload SHA-256 mismatch");

        Weights tmp{};
        tmp.from_onrw = true;
        tmp.onrw_flags = hdr.flags;
        tmp.onrw_path = source_label;
        tmp.onrw_sha256_hex = sha256_hex(raw_data, raw_size);
        tmp.version = std::string(hdr.base_version, strnlen(hdr.base_version, sizeof hdr.base_version));
        for (int i = 0; i < 4; ++i) tmp.enc0_scalars[i] = hdr.enc0_scalars[i];
        tmp.head_k_scale = hdr.head_k_scale;
        tmp.head_k_tanh = hdr.head_k_tanh;
        tmp.post_gate = hdr.post_gate;

        StageWeights* stages[16] = {
            &tmp.enc[0], &tmp.enc[1], &tmp.enc[2], &tmp.enc[3], &tmp.enc[4], &tmp.enc[5],
            &tmp.dec0[0], &tmp.dec0[1], &tmp.dec0[2], &tmp.dec0[3], &tmp.dec0[4],
            &tmp.dec1[0], &tmp.dec1[1], &tmp.dec1[2], &tmp.dec1[3], &tmp.dec1[4],
        };
        constexpr int attention_width[] = {64, 64, 128, 128, 256, 256};
        for (int i = 0; i < 16; ++i) {
            OnrwStageMeta sm{};
            std::memcpy(&sm, payload + size_t(i) * sizeof(OnrwStageMeta), sizeof sm);
            const int level = i < 6 ? i : (i - 6) % 5;
            const int co = i >= 1 && i <= 4 ? kWidth[level + 1] : 0;
            const int cp = i >= 6 && i < 11 ? kWidth[level + 1] : 0;
            if (sm.C != kWidth[level] || sm.X != attention_width[level] || sm.Co != co || sm.Cp != cp)
                throw std::runtime_error("invalid ONRW01 stage dimensions: " + std::to_string(i));
            stages[i]->b.C = sm.C;
            stages[i]->b.X = sm.X;
            stages[i]->Co = sm.Co;
            stages[i]->Cp = sm.Cp;
            stages[i]->b.ls = sm.ls;
            stages[i]->s_dfn = sm.s_dfn;
            stages[i]->s98 = sm.s98;
        }

        std::map<std::string, OnrwDirEntry> tmap;
        const uint8_t* dir_ptr = payload + hdr.meta_bytes;
        for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
            OnrwDirEntry de{};
            std::memcpy(&de, dir_ptr + size_t(i) * sizeof(OnrwDirEntry), sizeof de);
            if (de.dtype != 0) throw std::runtime_error("unsupported ONRW01 tensor dtype");
            if (de.byte_size != uint64_t(de.elem_count) * 2 ||
                de.offset_rel < dir_end ||
                de.offset_rel > hdr.payload_bytes ||
                de.byte_size > hdr.payload_bytes - de.offset_rel) {
                throw std::runtime_error("corrupt ONRW01 tensor bounds");
            }
            std::string name(de.name, strnlen(de.name, sizeof de.name));
            if (name.empty() || !tmap.emplace(std::move(name), de).second)
                throw std::runtime_error("invalid or duplicate ONRW01 tensor name");
        }

        auto take = [&](const std::string& key, size_t count) -> H16 {
            auto it = tmap.find(key);
            if (it == tmap.end()) throw std::runtime_error("missing ONRW01 tensor: " + key);
            const auto& de = it->second;
            if (de.elem_count != count) throw std::runtime_error("invalid ONRW01 tensor size: " + key);
            H16 vec(count);
            if (de.byte_size) std::memcpy(vec.data(), payload + de.offset_rel, size_t(de.byte_size));
            return vec;
        };
        auto bind_stage = [&](StageWeights& st, const std::string& pfx, bool enc, bool dfn, bool merge_in) {
            const size_t c = st.b.C, x = st.b.X, co = st.Co, cp = st.Cp;
            const size_t merge_w = co ? co * 4 * c : enc ? 16 : 0;
            const size_t merge_b = co ? co : enc ? 16 : 0;
            st.b.in_a = take(pfx + ".b.in_a", c * x);
            st.b.in_b = take(pfx + ".b.in_b", c * x);
            st.b.out = take(pfx + ".b.out", c * x);
            st.b.out_b = take(pfx + ".b.out_b", c);
            st.b.fc1 = take(pfx + ".b.fc1", 4 * c * c);
            st.b.fc1_b = take(pfx + ".b.fc1_b", 4 * c);
            st.b.fc2 = take(pfx + ".b.fc2", 4 * c * c);
            st.b.fc2_b = take(pfx + ".b.fc2_b", c);
            st.b.bias = take(pfx + ".b.bias", (x / 32) * 4096);
            st.dfn_w = take(pfx + ".dfn_w", dfn ? 16 * c : 0);
            st.dfn_b = take(pfx + ".dfn_b", dfn ? 16 : 0);
            st.mrg_w = take(pfx + ".mrg_w", merge_w + (merge_in ? 4 * kWidth[0] * kWidth[1] : 0));
            st.mrg_b = take(pfx + ".mrg_b", merge_b + (merge_in ? kWidth[1] : 0));
            st.up_w = take(pfx + ".up_w", 4 * c * cp);
            st.up_b = take(pfx + ".up_b", cp ? 4 * c : 0);
        };
        for (int i = 0; i < 6; ++i) bind_stage(tmp.enc[i], "enc." + std::to_string(i), true, true, i == 1);
        for (int i = 0; i < 5; ++i) bind_stage(tmp.dec0[i], "dec0." + std::to_string(i), false, false, false);
        for (int i = 0; i < 5; ++i) bind_stage(tmp.dec1[i], "dec1." + std::to_string(i), false, i != 0, false);
        tmp.embed_w = take("embed_w", 64 * 64 + 32 * 64);
        tmp.embed_b = take("embed_b", 64 + 32);
        tmp.lut = take("lut", 2048);
        w = std::move(tmp);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

struct CanonicalTensorView {
    std::string name;
    const H16* vec;
};

std::vector<uint8_t> serialize_canonical_onrw01(const Weights& w,
                                                std::vector<OnrwDirEntry>& out_dirs,
                                                uint8_t out_file_sha[32],
                                                uint8_t out_payload_sha[32]) {
    const StageWeights* stages[16] = {
        &w.enc[0], &w.enc[1], &w.enc[2], &w.enc[3], &w.enc[4], &w.enc[5],
        &w.dec0[0], &w.dec0[1], &w.dec0[2], &w.dec0[3], &w.dec0[4],
        &w.dec1[0], &w.dec1[1], &w.dec1[2], &w.dec1[3], &w.dec1[4],
    };
    const char* stage_names[16] = {
        "enc.0", "enc.1", "enc.2", "enc.3", "enc.4", "enc.5",
        "dec0.0", "dec0.1", "dec0.2", "dec0.3", "dec0.4",
        "dec1.0", "dec1.1", "dec1.2", "dec1.3", "dec1.4",
    };

    std::vector<CanonicalTensorView> views;
    views.reserve(243);
    for (int i = 0; i < 16; ++i) {
        const std::string pfx = stage_names[i];
        const StageWeights* st = stages[i];
        views.push_back({pfx + ".b.in_a", &st->b.in_a});
        views.push_back({pfx + ".b.in_b", &st->b.in_b});
        views.push_back({pfx + ".b.out", &st->b.out});
        views.push_back({pfx + ".b.out_b", &st->b.out_b});
        views.push_back({pfx + ".b.fc1", &st->b.fc1});
        views.push_back({pfx + ".b.fc1_b", &st->b.fc1_b});
        views.push_back({pfx + ".b.fc2", &st->b.fc2});
        views.push_back({pfx + ".b.fc2_b", &st->b.fc2_b});
        views.push_back({pfx + ".b.bias", &st->b.bias});
        views.push_back({pfx + ".dfn_w", &st->dfn_w});
        views.push_back({pfx + ".dfn_b", &st->dfn_b});
        views.push_back({pfx + ".mrg_w", &st->mrg_w});
        views.push_back({pfx + ".mrg_b", &st->mrg_b});
        views.push_back({pfx + ".up_w", &st->up_w});
        views.push_back({pfx + ".up_b", &st->up_b});
    }
    views.push_back({"embed_w", &w.embed_w});
    views.push_back({"embed_b", &w.embed_b});
    views.push_back({"lut", &w.lut});

    const uint32_t meta_bytes = uint32_t(16 * sizeof(OnrwStageMeta));
    const uint32_t tcount = uint32_t(views.size());
    uint64_t cur_off = uint64_t(meta_bytes) + uint64_t(tcount) * sizeof(OnrwDirEntry);
    out_dirs.clear();
    out_dirs.reserve(tcount);
    for (const auto& v : views) {
        OnrwDirEntry de{};
        if (v.name.size() > sizeof(de.name)) throw std::runtime_error("tensor name exceeds 32 bytes");
        std::memcpy(de.name, v.name.data(), v.name.size());
        de.dtype = 0;
        de.reserved = 0;
        de.elem_count = uint32_t(v.vec->size());
        de.offset_rel = cur_off;
        de.byte_size = uint64_t(v.vec->size()) * 2ull;
        de.reserved64 = 0;
        out_dirs.push_back(de);
        cur_off += de.byte_size;
    }

    const uint64_t payload_bytes = cur_off;
    std::vector<uint8_t> raw(sizeof(OnrwHeader) + size_t(payload_bytes), 0);
    uint8_t* payload = raw.data() + sizeof(OnrwHeader);

    for (int i = 0; i < 16; ++i) {
        OnrwStageMeta sm{};
        sm.C = stages[i]->b.C;
        sm.X = stages[i]->b.X;
        sm.Co = stages[i]->Co;
        sm.Cp = stages[i]->Cp;
        sm.ls = stages[i]->b.ls;
        sm.s_dfn = stages[i]->s_dfn;
        sm.s98 = stages[i]->s98;
        std::memcpy(payload + size_t(i) * sizeof(OnrwStageMeta), &sm, sizeof sm);
    }
    std::memcpy(payload + meta_bytes, out_dirs.data(), out_dirs.size() * sizeof(OnrwDirEntry));
    for (size_t i = 0; i < views.size(); ++i) {
        if (out_dirs[i].byte_size) {
            std::memcpy(payload + out_dirs[i].offset_rel, views[i].vec->data(), size_t(out_dirs[i].byte_size));
        }
    }

    sha256_bytes(payload, size_t(payload_bytes), out_payload_sha);

    OnrwHeader hdr{};
    std::memcpy(hdr.magic, "ONRW01\0\0", 8);
    hdr.format_ver = 1;
    hdr.flags = 0;
    hdr.tensor_count = tcount;
    hdr.meta_bytes = meta_bytes;
    const std::string& header_ver = !w.canonical_base_version.empty() ? w.canonical_base_version : w.version;
    std::memcpy(hdr.base_version, header_ver.data(), std::min(header_ver.size(), sizeof(hdr.base_version)));
    for (int i = 0; i < 4; ++i) hdr.enc0_scalars[i] = w.enc0_scalars[i];
    hdr.head_k_scale = w.head_k_scale;
    hdr.head_k_tanh = w.head_k_tanh;
    hdr.post_gate = w.post_gate;
    hdr.reserved_f32 = 0.0f;
    std::memcpy(hdr.payload_sha256, out_payload_sha, 32);
    hdr.payload_bytes = payload_bytes;
    std::memcpy(raw.data(), &hdr, sizeof hdr);

    sha256_bytes(raw.data(), raw.size(), out_file_sha);
    return raw;
}

bool validate_diff_header(const OnrwDiffHeader& h, uint64_t file_size, std::string& err) {
    if (std::memcmp(h.magic, "ONRWDIFF1\0\0\0", 12) != 0) {
        err = "bad ONRWDIFF1 magic";
        return false;
    }
    if (h.format_ver != 1) {
        err = "unsupported ONRWDIFF1 format_ver";
        return false;
    }
    if ((h.flags & ~kDiffKnownFlags) != 0) {
        err = "unsupported ONRWDIFF1 flags";
        return false;
    }
    if (h.codec != kDiffCodecRaw && h.codec != kDiffCodecZlib) {
        err = "unsupported ONRWDIFF1 codec (only raw=0 and zlib=1 are supported)";
        return false;
    }
    if (h.reserved[0] || h.reserved[1] || h.reserved[2] || h.reserved[3]) {
        err = "non-zero reserved fields in ONRWDIFF1 header";
        return false;
    }
    if (h.uncompressed_body_bytes > kMaxUncompressedDiffBody) {
        err = "ONRWDIFF1 uncompressed body exceeds safety cap";
        return false;
    }
    if (file_size != sizeof(OnrwDiffHeader) + h.compressed_body_bytes) {
        err = "ONRWDIFF1 file size mismatch";
        return false;
    }
    return true;
}

struct DllProbeCacheEntry {
    uint64_t file_size = 0;
    int64_t mtime_ticks = 0;
    bool ok = false;
    std::string base_payload_sha256;
    std::string pe_ver;
    std::string err;
};

std::mutex g_dll_probe_mu;
std::map<std::wstring, DllProbeCacheEntry> g_dll_probe_cache;

}  // namespace

float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
uint16_t f2h(float f) { return uint16_t(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT))); }

bool build_weights_onrw(const std::wstring& onrw_path, Weights& w, std::string& err) {
    try {
        std::ifstream f(std::filesystem::path(onrw_path), std::ios::binary);
        if (!f) throw std::runtime_error("cannot read ONRW01 file");
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
        return parse_onrw01_buffer(raw.data(), raw.size(), std::filesystem::path(onrw_path).string(), w, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool build_weights(const std::wstring& path, Weights& w, std::string& err) {
    try {
        if (const char* env_onrw = std::getenv("ONR_WEIGHTS_PATH"); env_onrw && *env_onrw) {
            return build_weights_onrw(std::filesystem::path(std::string(env_onrw)).wstring(), w, err);
        }
        {
            std::ifstream probe(std::filesystem::path(path), std::ios::binary);
            char magic[8] = {};
            if (probe && probe.read(magic, 8) && std::memcmp(magic, "ONRW01\0\0", 8) == 0) {
                return build_weights_onrw(path, w, err);
            }
        }
        return build_weights_from_dll_file(path, w, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

OnrwDiffProbe probe_onrwdiff_header(const std::wstring& diff_path) {
    OnrwDiffProbe out{};
    try {
        std::error_code ec;
        std::filesystem::path p(diff_path);
        const uint64_t fsz = std::filesystem::file_size(p, ec);
        if (ec) {
            out.error = "patch file not found";
            return out;
        }
        if (fsz < sizeof(OnrwDiffHeader)) {
            out.error = "ONRWDIFF1 header truncated";
            return out;
        }
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            out.error = "cannot open ONRWDIFF1 file";
            return out;
        }
        OnrwDiffHeader h{};
        f.read(reinterpret_cast<char*>(&h), sizeof h);
        if (!f || size_t(f.gcount()) != sizeof h) {
            out.error = "failed to read ONRWDIFF1 header";
            return out;
        }
        if (!validate_diff_header(h, fsz, out.error)) return out;
        out.valid = true;
        out.codec = h.codec;
        out.changed_tensors = h.changed_tensor_count;
        out.profile_tag = std::string(h.profile_tag, strnlen(h.profile_tag, sizeof h.profile_tag));
        out.base_onrw_sha256 = hex_encode(h.base_onrw_sha256, 32);
        out.base_payload_sha256 = hex_encode(h.base_payload_sha256, 32);
        out.target_onrw_sha256 = hex_encode(h.target_onrw_sha256, 32);
        return out;
    } catch (const std::exception& e) {
        out.error = e.what();
        return out;
    }
}

bool probe_dll_base_fingerprint(const std::wstring& dll_path,
                                std::string& out_base_payload_sha256,
                                std::string& out_pe_version,
                                std::string& err) {
    try {
        std::error_code ec;
        std::filesystem::path p(dll_path);
        const uint64_t fsz = std::filesystem::file_size(p, ec);
        if (ec) {
            err = "DLL file not found";
            return false;
        }
        const auto mtime = std::filesystem::last_write_time(p, ec);
        const int64_t mtime_ticks = ec ? 0 : int64_t(mtime.time_since_epoch().count());

        {
            std::lock_guard<std::mutex> lk(g_dll_probe_mu);
            auto it = g_dll_probe_cache.find(dll_path);
            if (it != g_dll_probe_cache.end() &&
                it->second.file_size == fsz &&
                it->second.mtime_ticks == mtime_ticks) {
                if (it->second.ok) {
                    out_base_payload_sha256 = it->second.base_payload_sha256;
                    out_pe_version = it->second.pe_ver;
                    return true;
                }
                err = it->second.err;
                return false;
            }
        }

        std::ifstream f(p, std::ios::binary);
        if (!f) {
            err = "cannot read DLL file";
            return false;
        }
        std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), {});
        DllProbeCacheEntry entry{};
        entry.file_size = fsz;
        entry.mtime_ticks = mtime_ticks;
        entry.pe_ver = pe_version(d);
        size_t layout_idx = 0;
        const DllLayout* L = match_dll_layout(d, &layout_idx);
        if (!L) {
            entry.ok = false;
            entry.err = "DLL weight layout does not match any known base build";
        } else {
            entry.ok = true;
            entry.base_payload_sha256 = kLayoutBasePayloadSha256[layout_idx];
        }

        {
            std::lock_guard<std::mutex> lk(g_dll_probe_mu);
            g_dll_probe_cache[dll_path] = entry;
        }
        if (!entry.ok) {
            err = entry.err;
            return false;
        }
        out_base_payload_sha256 = entry.base_payload_sha256;
        out_pe_version = entry.pe_ver;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

const char* canonical_base_version_for_payload_sha256(const char* payload_sha256_hex) {
    if (!payload_sha256_hex || !*payload_sha256_hex) return nullptr;
    for (size_t i = 0; i < sizeof(kLayouts) / sizeof(kLayouts[0]); ++i) {
        if (std::strcmp(kLayoutBasePayloadSha256[i], payload_sha256_hex) == 0) {
            return kLayoutCanonicalBaseVersion[i];
        }
    }
    return nullptr;
}

namespace {

void read_and_validate_diff_file(const std::wstring& diff_path,
                                 std::vector<uint8_t>& out_patch,
                                 OnrwDiffHeader& out_hdr,
                                 uint8_t out_patch_file_sha[32]) {
    std::ifstream pf(std::filesystem::path(diff_path), std::ios::binary);
    if (!pf) throw std::runtime_error("cannot open ONRWDIFF1 patch file");
    out_patch.assign((std::istreambuf_iterator<char>(pf)), {});
    if (out_patch.size() < sizeof(OnrwDiffHeader)) throw std::runtime_error("ONRWDIFF1 patch truncated");

    std::memcpy(&out_hdr, out_patch.data(), sizeof out_hdr);
    std::string hdr_err;
    if (!validate_diff_header(out_hdr, uint64_t(out_patch.size()), hdr_err)) {
        throw std::runtime_error(hdr_err);
    }

    const uint8_t* comp_body = out_patch.data() + sizeof(OnrwDiffHeader);
    const size_t comp_size = size_t(out_hdr.compressed_body_bytes);
    uint8_t actual_body_sha[32] = {};
    sha256_bytes(comp_body, comp_size, actual_body_sha);
    if (std::memcmp(actual_body_sha, out_hdr.body_sha256, 32) != 0) {
        throw std::runtime_error("ONRWDIFF1 wire body SHA-256 mismatch");
    }
    sha256_bytes(out_patch.data(), out_patch.size(), out_patch_file_sha);
}

void apply_validated_diff_to_base(const std::vector<uint8_t>& patch,
                                  const OnrwDiffHeader& hdr,
                                  const uint8_t patch_file_sha[32],
                                  const std::wstring& diff_path,
                                  const Weights& base_w,
                                  Weights& w) {
    const uint8_t* comp_body = patch.data() + sizeof(OnrwDiffHeader);
    const size_t comp_size = size_t(hdr.compressed_body_bytes);

    std::vector<OnrwDirEntry> base_dirs;
    uint8_t base_file_sha[32] = {};
    uint8_t base_payload_sha[32] = {};
    std::vector<uint8_t> out = serialize_canonical_onrw01(base_w, base_dirs, base_file_sha, base_payload_sha);

    if (base_dirs.size() != hdr.base_tensor_count) {
        throw std::runtime_error("ONRWDIFF1 base tensor_count mismatch");
    }
    if (std::memcmp(base_payload_sha, hdr.base_payload_sha256, 32) != 0) {
        throw std::runtime_error("ONRWDIFF1 base_payload_sha256 mismatch (unsupported DLL build)");
    }
    if (std::memcmp(base_file_sha, hdr.base_onrw_sha256, 32) != 0) {
        throw std::runtime_error("ONRWDIFF1 base_onrw_sha256 mismatch");
    }

    // 3. Decompress wire body into memory.
    std::vector<uint8_t> body;
    const size_t expected_body = size_t(hdr.uncompressed_body_bytes);
    if (hdr.codec == kDiffCodecRaw) {
        if (comp_size != expected_body) throw std::runtime_error("raw ONRWDIFF1 body size mismatch");
        body.assign(comp_body, comp_body + comp_size);
    } else if (hdr.codec == kDiffCodecZlib) {
        std::string zerr;
        if (!detail::zlib_inflate_exact(comp_body, comp_size, expected_body, body, zerr)) {
            throw std::runtime_error("ONRWDIFF1 zlib inflate failed: " + zerr);
        }
    } else {
        throw std::runtime_error("unsupported ONRWDIFF1 codec");
    }

    // 4. Optional header/stage_meta XOR.
    size_t pos = 0;
    const size_t kStageMetaBytes = 16 * sizeof(OnrwStageMeta);
    if (hdr.flags & kDiffFlagHasMetaXor) {
        if (pos + kOnrwHeaderMetaBytes + kStageMetaBytes > body.size()) {
            throw std::runtime_error("ONRWDIFF1 truncated meta-XOR block");
        }
        for (size_t i = 0; i < kOnrwHeaderMetaBytes; ++i) out[i] ^= body[pos + i];
        pos += kOnrwHeaderMetaBytes;
        for (size_t i = 0; i < kStageMetaBytes; i += sizeof(OnrwStageMeta)) {
            const uint8_t* dims = body.data() + pos + i;
            if (std::any_of(dims, dims + offsetof(OnrwStageMeta, ls), [](uint8_t b) { return b != 0; }))
                throw std::runtime_error("ONRWDIFF1 cannot change stage dimensions");
        }
        for (size_t i = 0; i < kStageMetaBytes; ++i) out[sizeof(OnrwHeader) + i] ^= body[pos + i];
        pos += kStageMetaBytes;
    }

    // 5. Apply changed tensor XOR (+ optional zero_ranges) strictly in ascending index order.
    int64_t prev_idx = -1;
    for (uint32_t rec_i = 0; rec_i < hdr.changed_tensor_count; ++rec_i) {
        if (pos + sizeof(OnrwDiffRecHeader) > body.size()) {
            throw std::runtime_error("ONRWDIFF1 truncated record header");
        }
        OnrwDiffRecHeader rh{};
        std::memcpy(&rh, body.data() + pos, sizeof rh);
        pos += sizeof rh;

        if (rh.reserved != 0) throw std::runtime_error("non-zero reserved field in ONRWDIFF1 record");
        if (rh.rec_mode != kRecModeXor && rh.rec_mode != kRecModeZeroAndXor) {
            throw std::runtime_error("unsupported ONRWDIFF1 rec_mode");
        }
        if (rh.rec_mode == kRecModeXor && rh.zero_range_count != 0) {
            throw std::runtime_error("rec_mode=0 must have zero_range_count=0");
        }
        if (rh.rec_mode == kRecModeZeroAndXor && rh.zero_range_count == 0) {
            throw std::runtime_error("rec_mode=1 must have zero_range_count>0");
        }
        if (int64_t(rh.tensor_index) <= prev_idx || rh.tensor_index >= base_dirs.size()) {
            throw std::runtime_error("invalid or non-ascending tensor_index in ONRWDIFF1");
        }
        prev_idx = int64_t(rh.tensor_index);

        const uint64_t z_bytes = uint64_t(rh.zero_range_count) * sizeof(OnrwDiffZeroRange);
        if (rh.name_len == 0 || rh.name_len > 32 ||
            z_bytes > body.size() - pos ||
            rh.name_len > body.size() - pos - z_bytes ||
            rh.byte_size > body.size() - pos - z_bytes - rh.name_len) {
            throw std::runtime_error("corrupt ONRWDIFF1 record bounds");
        }

        std::string name(reinterpret_cast<const char*>(body.data() + pos), rh.name_len);
        pos += rh.name_len;

        std::vector<OnrwDiffZeroRange> zranges(rh.zero_range_count);
        uint64_t prev_z_end = 0;
        for (uint32_t zi = 0; zi < rh.zero_range_count; ++zi) {
            std::memcpy(&zranges[zi], body.data() + pos, sizeof(OnrwDiffZeroRange));
            pos += sizeof(OnrwDiffZeroRange);
            if (zranges[zi].len == 0 ||
                uint64_t(zranges[zi].off) < prev_z_end ||
                uint64_t(zranges[zi].off) + uint64_t(zranges[zi].len) > rh.byte_size) {
                throw std::runtime_error("invalid zero_range in ONRWDIFF1 record");
            }
            prev_z_end = uint64_t(zranges[zi].off) + uint64_t(zranges[zi].len);
        }

        const uint8_t* rec_xor = body.data() + pos;
        pos += size_t(rh.byte_size);

        const OnrwDirEntry& bd = base_dirs[rh.tensor_index];
        std::string base_name(bd.name, strnlen(bd.name, sizeof bd.name));
        if (name != base_name) {
            throw std::runtime_error("ONRWDIFF1 tensor name mismatch: " + name + " vs " + base_name);
        }
        if (rh.byte_size == 0 || rh.byte_size != bd.byte_size) {
            throw std::runtime_error("ONRWDIFF1 tensor byte_size mismatch for " + name);
        }

        const size_t abs_off = sizeof(OnrwHeader) + size_t(bd.offset_rel);
        const size_t nbytes = size_t(rh.byte_size);
        if (abs_off + nbytes > out.size()) throw std::runtime_error("ONRWDIFF1 tensor write out of bounds");

        bool any_xor_nonzero = false;
        bool any_diff_from_base = false;
        std::vector<uint8_t> orig(out.begin() + abs_off, out.begin() + abs_off + nbytes);
        for (size_t i = 0; i < nbytes; ++i) {
            if (rec_xor[i] != 0) any_xor_nonzero = true;
            out[abs_off + i] = uint8_t(orig[i] ^ rec_xor[i]);
        }
        if (rh.rec_mode == kRecModeXor && !any_xor_nonzero) {
            throw std::runtime_error("illegal all-zero XOR record in ONRWDIFF1: " + name);
        }
        for (const auto& zr : zranges) {
            for (uint32_t k = 0; k < zr.len; ++k) {
                if (rec_xor[zr.off + k] != 0) {
                    throw std::runtime_error("non-zero XOR byte inside zero_range: " + name);
                }
                out[abs_off + zr.off + k] = 0;
            }
        }
        for (size_t i = 0; i < nbytes; ++i) {
            if (out[abs_off + i] != orig[i]) {
                any_diff_from_base = true;
                break;
            }
        }
        if (!any_diff_from_base) {
            throw std::runtime_error("illegal no-op record in ONRWDIFF1: " + name);
        }
    }

    if (pos != body.size()) {
        throw std::runtime_error("ONRWDIFF1 trailing garbage after records");
    }

    // 6. Recompute target payload SHA-256 and full file SHA-256; fail closed on any mismatch.
    uint8_t new_payload_sha[32] = {};
    sha256_bytes(out.data() + sizeof(OnrwHeader), out.size() - sizeof(OnrwHeader), new_payload_sha);
    if (std::memcmp(new_payload_sha, hdr.target_payload_sha256, 32) != 0) {
        throw std::runtime_error("reconstructed target payload SHA-256 mismatch");
    }
    std::memcpy(out.data() + kOnrwHeaderMetaBytes, new_payload_sha, 32);

    uint8_t new_file_sha[32] = {};
    sha256_bytes(out.data(), out.size(), new_file_sha);
    if (std::memcmp(new_file_sha, hdr.target_onrw_sha256, 32) != 0) {
        throw std::runtime_error("reconstructed target ONRW01 SHA-256 mismatch");
    }

    // 7. Parse reconstructed in-memory ONRW01 into temporary Weights and commit atomically.
    Weights rebuilt;
    std::string parse_err;
    if (!parse_onrw01_buffer(out.data(), out.size(), wide_to_utf8(diff_path), rebuilt, parse_err)) {
        throw std::runtime_error("reconstructed ONRW01 parse failed: " + parse_err);
    }
    rebuilt.canonical_base_version = base_w.canonical_base_version;
    if (!base_w.version.empty()) rebuilt.version = base_w.version;
    rebuilt.diff_profile_tag = std::string(hdr.profile_tag, strnlen(hdr.profile_tag, sizeof hdr.profile_tag));
    rebuilt.diff_file_sha256_hex = hex_encode(patch_file_sha, 32);
    std::memcpy(rebuilt.base_payload_sha256, base_payload_sha, 32);
    rebuilt.has_base_payload_sha256 = true;
    w = std::move(rebuilt);
}

}  // namespace

bool build_weights_with_diff(const std::wstring& dll_path,
                             const std::wstring& diff_path,
                             Weights& w,
                             std::string& err) {
    try {
        // 1. Read and validate ONRWDIFF1 file + wire body SHA-256 BEFORE touching the DLL.
        std::vector<uint8_t> patch;
        OnrwDiffHeader hdr{};
        uint8_t patch_file_sha[32] = {};
        read_and_validate_diff_file(diff_path, patch, hdr, patch_file_sha);

        // 2. Rebuild canonical base weights from player's nvngx_dlssd.dll (never via ONR_WEIGHTS_PATH).
        Weights base_w;
        std::string dll_err;
        if (!build_weights_from_dll_file(dll_path, base_w, dll_err)) {
            throw std::runtime_error("base DLL rebuild failed: " + dll_err);
        }

        apply_validated_diff_to_base(patch, hdr, patch_file_sha, diff_path, base_w, w);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool apply_weights_diff(const Weights& base_w,
                        const std::wstring& diff_path,
                        Weights& w,
                        std::string& err) {
    try {
        std::vector<uint8_t> patch;
        OnrwDiffHeader hdr{};
        uint8_t patch_file_sha[32] = {};
        read_and_validate_diff_file(diff_path, patch, hdr, patch_file_sha);
        apply_validated_diff_to_base(patch, hdr, patch_file_sha, diff_path, base_w, w);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

const OnrSlimDirEntry* OnrSlimWeights::find(const char* key) const {
    if (!key) return nullptr;
    const size_t klen = std::strlen(key);
    if (klen == 0 || klen >= sizeof(OnrSlimDirEntry::name)) return nullptr;
    for (const auto& e : entries) {
        if (std::strncmp(e.name, key, sizeof(e.name)) == 0) return &e;
    }
    return nullptr;
}

std::vector<OnrSlimTensorSpec> onrslim1_canonical_layout(uint16_t mlp_hid, bool lf_on, uint64_t* out_payload_bytes) {
    std::vector<OnrSlimTensorSpec> specs;
    if (mlp_hid != 96u && mlp_hid != 128u) {
        if (out_payload_bytes) *out_payload_bytes = 0;
        return specs;
    }
    specs.reserve(lf_on ? 34 : 28);
    uint64_t cur = 0;
    auto push = [&](const char* name, uint16_t dtype, uint16_t rank,
                    uint32_t d0, uint32_t d1, uint32_t d2,
                    uint32_t active_rows = 0, uint32_t row_bytes = 0) {
        const uint64_t elem_bytes = (dtype == kSlimDtypeE4M3FN) ? 1ull : 2ull;
        uint64_t elems = uint64_t(d0);
        if (rank >= 2) elems *= uint64_t(d1);
        if (rank >= 3) elems *= uint64_t(d2);
        const uint64_t bsz = elems * elem_bytes;
        const uint64_t off = (cur + 255ull) & ~255ull;
        specs.push_back(OnrSlimTensorSpec{name, dtype, rank, {d0, d1, d2}, off, bsz, active_rows, row_bytes});
        cur = off + bsz;
    };

    const uint32_t hid = uint32_t(mlp_hid);
    const uint32_t hid2 = hid * 2u;

    // EncL1 (15 tensors)
    push("enc.w_mrg_in",  kSlimDtypeE4M3FN, 2, 64,   128, 0);
    push("enc.b_mrg_in",  kSlimDtypeFP16,   1, 64,   0,   0);
    push("enc.w_qkv",     kSlimDtypeE4M3FN, 2, 192,  64,  0);
    push("enc.b_qkv",     kSlimDtypeFP16,   1, 192,  0,   0);
    push("enc.rpb",       kSlimDtypeFP16,   3, 2,    16,  16);
    push("enc.w_proj",    kSlimDtypeE4M3FN, 2, 64,   64,  0);
    push("enc.b_proj",    kSlimDtypeFP16,   1, 64,   0,   0);
    push("enc.w_fc1",     kSlimDtypeE4M3FN, 2, hid2, 64,  0);
    push("enc.b_fc1",     kSlimDtypeFP16,   1, hid2, 0,   0);
    push("enc.w_fc2",     kSlimDtypeE4M3FN, 2, 64,   hid, 0);
    push("enc.b_fc2",     kSlimDtypeFP16,   1, 64,   0,   0);
    push("enc.w_dfn",     kSlimDtypeE4M3FN, 2, 16,   64,  0, 3u, 64u);
    push("enc.b_dfn",     kSlimDtypeFP16,   1, 16,   0,   0, 3u, 2u);
    push("enc.w_mrg_out", kSlimDtypeE4M3FN, 2, 96,   256, 0);
    push("enc.b_mrg_out", kSlimDtypeFP16,   1, 96,   0,   0);

    // DecL1 up-proj (2 tensors)
    push("dec.w_up",      kSlimDtypeE4M3FN, 3, 4,    64,  96);
    push("dec.b_up",      kSlimDtypeFP16,   2, 4,    64,  0);

    // Optional DecL1 LF branch (6 tensors)
    if (lf_on) {
        push("dec.w_lf_in",  kSlimDtypeE4M3FN, 2, 64, 96, 0);
        push("dec.b_lf_in",  kSlimDtypeFP16,   1, 64, 0,  0);
        push("dec.w_lf_dw",  kSlimDtypeFP16,   2, 9,  64, 0);
        push("dec.b_lf_dw",  kSlimDtypeFP16,   1, 64, 0,  0);
        push("dec.w_lf_out", kSlimDtypeE4M3FN, 2, 64, 64, 0);
        push("dec.b_lf_out", kSlimDtypeFP16,   1, 64, 0,  0);
    }

    // DecL1 attention + MLP + DFN (11 tensors)
    push("dec.w_qkv",     kSlimDtypeE4M3FN, 2, 192,  64,  0);
    push("dec.b_qkv",     kSlimDtypeFP16,   1, 192,  0,   0);
    push("dec.rpb",       kSlimDtypeFP16,   3, 2,    16,  16);
    push("dec.w_proj",    kSlimDtypeE4M3FN, 2, 64,   64,  0);
    push("dec.b_proj",    kSlimDtypeFP16,   1, 64,   0,   0);
    push("dec.w_fc1",     kSlimDtypeE4M3FN, 2, hid2, 64,  0);
    push("dec.b_fc1",     kSlimDtypeFP16,   1, hid2, 0,   0);
    push("dec.w_fc2",     kSlimDtypeE4M3FN, 2, 64,   hid, 0);
    push("dec.b_fc2",     kSlimDtypeFP16,   1, 64,   0,   0);
    push("dec.w_dfn",     kSlimDtypeE4M3FN, 2, 16,   64,  0, 4u, 64u);
    push("dec.b_dfn",     kSlimDtypeFP16,   1, 16,   0,   0, 4u, 2u);

    if (out_payload_bytes) *out_payload_bytes = cur;
    return specs;
}

bool parse_onrslim1(const uint8_t* raw_data,
                    size_t raw_size,
                    OnrSlimWeights& out,
                    std::string& err,
                    const uint8_t* expected_base_payload_sha256) {
    try {
        if (!raw_data || raw_size < sizeof(OnrSlimHeader)) {
            throw std::runtime_error("ONRSLIM1 buffer truncated (< 256 B header)");
        }
        OnrSlimHeader hdr{};
        std::memcpy(&hdr, raw_data, sizeof hdr);

        if (std::memcmp(hdr.magic, "ONRSLIM1", 8) != 0) {
            throw std::runtime_error("bad ONRSLIM1 magic");
        }
        if (hdr.format_ver != 1u) {
            throw std::runtime_error("unsupported ONRSLIM1 format_ver: " + std::to_string(hdr.format_ver));
        }
        if ((hdr.flags & ~kSlimKnownFlags) != 0u) {
            throw std::runtime_error("unknown ONRSLIM1 flag bits set");
        }
        if ((hdr.flags & kSlimFlagOnePass) == 0u) {
            throw std::runtime_error("ONRSLIM1 requires kSlimFlagOnePass (L1 slim)");
        }
        if ((hdr.flags & kSlimFlagHasEmbeddedDiff) != 0u) {
            throw std::runtime_error("ONRSLIM1 embedded ONRWDIFF1 is not supported in v1 loader");
        }
        if ((hdr.flags & kSlimFlagRequiresCompanionDiff) != 0u) {
            throw std::runtime_error("ONRSLIM1 companion ONRWDIFF1 enforcement is not supported in v1 loader");
        }
        if (hdr.diff_offset != 0u || hdr.diff_bytes != 0u ||
            !all_zero_bytes(hdr.companion_diff_sha256, sizeof hdr.companion_diff_sha256)) {
            throw std::runtime_error("non-zero diff fields in ONRSLIM1 without diff flags");
        }

        if (hdr.c_dim != 64u) {
            throw std::runtime_error("unsupported ONRSLIM1 c_dim: " + std::to_string(hdr.c_dim));
        }
        if (hdr.num_heads != 2u) {
            throw std::runtime_error("unsupported ONRSLIM1 num_heads: " + std::to_string(hdr.num_heads));
        }
        if (hdr.mlp_hid != 96u && hdr.mlp_hid != 128u) {
            throw std::runtime_error("unsupported ONRSLIM1 mlp_hid: " + std::to_string(hdr.mlp_hid));
        }
        const bool lf_on = (hdr.flags & kSlimFlagLfOn) != 0u;
        const uint16_t expected_tensors = lf_on ? 34u : 28u;
        if (hdr.tensor_count != expected_tensors) {
            throw std::runtime_error("ONRSLIM1 tensor_count mismatch: got " + std::to_string(hdr.tensor_count) +
                                     ", expected " + std::to_string(expected_tensors));
        }
        if ((hdr.shift_enc_even != 0u && hdr.shift_enc_even != 2u) ||
            (hdr.shift_enc_odd != 0u && hdr.shift_enc_odd != 2u)) {
            throw std::runtime_error("invalid ONRSLIM1 shift_enc (must be 0 or 2)");
        }
        if (hdr.shift_dec_even != 0u || hdr.shift_dec_odd != 0u) {
            throw std::runtime_error("invalid ONRSLIM1 shift_dec (must be 0 for L1 slim in-place safety)");
        }
        if (hdr.ls_f16 != 0x3800u ||
            hdr.s_dfn_enc1_f16 != 0x409Eu ||
            hdr.s_dfn_dec1_f16 != 0x4026u ||
            hdr.s_skip_dec1_f16 != 0xB77Eu) {
            throw std::runtime_error("ONRSLIM1 FP16 scale/constant mismatch");
        }
        if (!all_zero_bytes(hdr.reserved, sizeof hdr.reserved)) {
            throw std::runtime_error("non-zero reserved bytes in ONRSLIM1 header");
        }

        // Validate NUL-padded ASCII profile_tag (no trailing garbage after first NUL).
        size_t tag_len = 0;
        while (tag_len < sizeof(hdr.profile_tag) && hdr.profile_tag[tag_len] != '\0') {
            const unsigned char ch = static_cast<unsigned char>(hdr.profile_tag[tag_len]);
            if (ch < 0x20u || ch > 0x7Eu) {
                throw std::runtime_error("non-ASCII byte in ONRSLIM1 profile_tag");
            }
            ++tag_len;
        }
        for (size_t i = tag_len; i < sizeof(hdr.profile_tag); ++i) {
            if (hdr.profile_tag[i] != '\0') {
                throw std::runtime_error("trailing garbage after NUL in ONRSLIM1 profile_tag");
            }
        }

        if (hdr.dir_offset != sizeof(OnrSlimHeader)) {
            throw std::runtime_error("ONRSLIM1 dir_offset must be 256");
        }
        const uint64_t dir_bytes = uint64_t(hdr.tensor_count) * sizeof(OnrSlimDirEntry);
        const uint64_t dir_end = uint64_t(hdr.dir_offset) + dir_bytes;
        const uint64_t expected_payload_offset = (dir_end + 255ull) & ~255ull;
        if (hdr.payload_offset != expected_payload_offset) {
            throw std::runtime_error("ONRSLIM1 payload_offset mismatch");
        }

        uint64_t expected_payload_bytes = 0;
        const auto specs = onrslim1_canonical_layout(hdr.mlp_hid, lf_on, &expected_payload_bytes);
        if (specs.size() != hdr.tensor_count) {
            throw std::runtime_error("ONRSLIM1 internal canonical layout size mismatch");
        }
        if (hdr.payload_bytes != expected_payload_bytes) {
            throw std::runtime_error("ONRSLIM1 payload_bytes mismatch: got " + std::to_string(hdr.payload_bytes) +
                                     ", expected " + std::to_string(expected_payload_bytes));
        }
        if (hdr.payload_offset > uint64_t(raw_size) ||
            hdr.payload_bytes != uint64_t(raw_size) - hdr.payload_offset) {
            throw std::runtime_error("ONRSLIM1 file size mismatch (truncated or trailing bytes)");
        }

        // Padding between directory end and payload_offset must be strictly all-zero.
        if (!all_zero_bytes(raw_data + dir_end, size_t(hdr.payload_offset - dir_end))) {
            throw std::runtime_error("non-zero alignment padding between ONRSLIM1 directory and payload");
        }

        // SHA-256 of [dir_offset .. payload_offset + payload_bytes) must match hdr.payload_sha256.
        const size_t hash_len = size_t(hdr.payload_offset + hdr.payload_bytes - hdr.dir_offset);
        uint8_t calc_payload_sha[32] = {};
        sha256_bytes(raw_data + hdr.dir_offset, hash_len, calc_payload_sha);
        if (std::memcmp(calc_payload_sha, hdr.payload_sha256, 32) != 0) {
            throw std::runtime_error("ONRSLIM1 payload SHA-256 mismatch");
        }

        // Base DLL payload SHA-256 verification: fail closed on all-zero or mismatch when expected is provided.
        bool base_sha_checked = false;
        if (expected_base_payload_sha256 != nullptr) {
            if (all_zero_bytes(hdr.base_payload_sha256, sizeof hdr.base_payload_sha256)) {
                throw std::runtime_error("ONRSLIM1 missing base_payload_sha256 (all-zero)");
            }
            if (std::memcmp(hdr.base_payload_sha256, expected_base_payload_sha256, 32) != 0) {
                throw std::runtime_error("ONRSLIM1 base_payload_sha256 mismatch (incompatible base DLL)");
            }
            base_sha_checked = true;
        }

        // Validate every directory entry in exact canonical order, inter-tensor zero-padding,
        // NaN/Inf absence, and DFN zero-padded rows.
        const uint8_t* payload_ptr = raw_data + hdr.payload_offset;
        std::vector<OnrSlimDirEntry> entries;
        entries.reserve(specs.size());
        uint64_t prev_end = 0;

        for (size_t i = 0; i < specs.size(); ++i) {
            const OnrSlimTensorSpec& sp = specs[i];
            OnrSlimDirEntry de{};
            std::memcpy(&de, raw_data + hdr.dir_offset + i * sizeof(OnrSlimDirEntry), sizeof de);

            if (de.reserved != 0u) {
                throw std::runtime_error(std::string("non-zero reserved field in ONRSLIM1 dir entry: ") + sp.name);
            }

            // Name must be NUL-terminated within 24 bytes with zero trailing garbage after NUL.
            size_t nlen = 0;
            while (nlen < sizeof(de.name) && de.name[nlen] != '\0') {
                const unsigned char ch = static_cast<unsigned char>(de.name[nlen]);
                if (ch < 0x20u || ch > 0x7Eu) {
                    throw std::runtime_error("non-ASCII byte in ONRSLIM1 dir entry name");
                }
                ++nlen;
            }
            if (nlen == 0 || nlen == sizeof(de.name)) {
                throw std::runtime_error("invalid or unterminated ONRSLIM1 dir entry name");
            }
            for (size_t j = nlen; j < sizeof(de.name); ++j) {
                if (de.name[j] != '\0') {
                    throw std::runtime_error("trailing garbage after NUL in ONRSLIM1 dir entry name");
                }
            }
            if (std::strcmp(de.name, sp.name) != 0) {
                throw std::runtime_error(std::string("ONRSLIM1 dir entry ") + std::to_string(i) +
                                         " name mismatch: got '" + de.name + "', expected '" + sp.name + "'");
            }
            if (de.dtype != sp.dtype) {
                throw std::runtime_error(std::string("ONRSLIM1 dtype mismatch for ") + sp.name);
            }
            if (de.rank != sp.rank ||
                de.dims[0] != sp.dims[0] || de.dims[1] != sp.dims[1] || de.dims[2] != sp.dims[2]) {
                throw std::runtime_error(std::string("ONRSLIM1 shape mismatch for ") + sp.name);
            }
            if ((de.offset_rel & 255ull) != 0ull || de.offset_rel != sp.offset_rel) {
                throw std::runtime_error(std::string("ONRSLIM1 offset_rel mismatch for ") + sp.name);
            }
            if (de.byte_size != sp.byte_size ||
                de.offset_rel > hdr.payload_bytes ||
                de.byte_size > hdr.payload_bytes - de.offset_rel) {
                throw std::runtime_error(std::string("ONRSLIM1 byte_size/bounds mismatch for ") + sp.name);
            }

            if (de.offset_rel < prev_end) {
                throw std::runtime_error(std::string("ONRSLIM1 overlapping tensor payload at ") + sp.name);
            }
            if (!all_zero_bytes(payload_ptr + prev_end, size_t(de.offset_rel - prev_end))) {
                throw std::runtime_error(std::string("non-zero inter-tensor alignment padding before ") + sp.name);
            }
            prev_end = de.offset_rel + de.byte_size;

            const uint8_t* tdata = payload_ptr + de.offset_rel;
            if (de.dtype == kSlimDtypeE4M3FN) {
                for (uint64_t b = 0; b < de.byte_size; ++b) {
                    if ((tdata[b] & 0x7Fu) == 0x7Fu) {
                        throw std::runtime_error(std::string("OCP E4M3FN NaN code detected in ") + sp.name);
                    }
                }
            } else if (de.dtype == kSlimDtypeFP16) {
                for (uint64_t b = 0; b < de.byte_size; b += 2) {
                    const uint16_t u = uint16_t(tdata[b]) | (uint16_t(tdata[b + 1]) << 8);
                    if ((u & 0x7C00u) == 0x7C00u) {
                        throw std::runtime_error(std::string("IEEE FP16 NaN/Inf detected in ") + sp.name);
                    }
                }
            } else {
                throw std::runtime_error(std::string("unsupported ONRSLIM1 dtype for ") + sp.name);
            }

            if (sp.active_rows > 0u) {
                const uint64_t active_bytes = uint64_t(sp.active_rows) * uint64_t(sp.row_bytes);
                if (active_bytes > de.byte_size ||
                    !all_zero_bytes(tdata + active_bytes, size_t(de.byte_size - active_bytes))) {
                    throw std::runtime_error(std::string("non-zero DFN padding rows in ") + sp.name);
                }
            }

            entries.push_back(de);
        }

        if (prev_end != hdr.payload_bytes) {
            throw std::runtime_error("ONRSLIM1 payload_bytes does not match end of final tensor");
        }

        OnrSlimWeights tmp{};
        tmp.header = hdr;
        tmp.entries = std::move(entries);
        tmp.payload.assign(payload_ptr, payload_ptr + size_t(hdr.payload_bytes));
        tmp.profile_tag.assign(hdr.profile_tag, tag_len);
        tmp.payload_sha256_hex = hex_encode(hdr.payload_sha256, 32);
        sha256_bytes(raw_data, raw_size, tmp.file_sha256);
        tmp.file_sha256_hex = hex_encode(tmp.file_sha256, 32);
        tmp.lf_on = lf_on;
        tmp.base_sha_checked = base_sha_checked;

        out = std::move(tmp);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool load_onrslim1(const std::wstring& path,
                   OnrSlimWeights& out,
                   std::string& err,
                   const uint8_t* expected_base_payload_sha256) {
    try {
        std::error_code ec;
        const std::filesystem::path p(path);
        const uint64_t fsz = std::filesystem::file_size(p, ec);
        if (ec) {
            err = "cannot stat ONRSLIM1 file";
            return false;
        }
        constexpr uint64_t kMaxOnrSlimBytes = 16ull * 1024ull * 1024ull;
        if (fsz < sizeof(OnrSlimHeader) || fsz > kMaxOnrSlimBytes) {
            err = "ONRSLIM1 file size out of valid bounds (" + std::to_string(fsz) + " B)";
            return false;
        }
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            err = "cannot open ONRSLIM1 file";
            return false;
        }
        std::vector<uint8_t> raw(static_cast<size_t>(fsz));
        f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
        if (!f || size_t(f.gcount()) != raw.size()) {
            err = "short read on ONRSLIM1 file";
            return false;
        }
        return parse_onrslim1(raw.data(), raw.size(), out, err, expected_base_payload_sha256);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

const OnrSlimDirEntry* OnrV2C1Weights::find(const char* key) const {
    if (!key) return nullptr;
    const size_t klen = std::strlen(key);
    if (klen == 0 || klen >= sizeof(OnrSlimDirEntry::name)) return nullptr;
    for (const auto& e : entries) {
        if (std::strncmp(e.name, key, sizeof(e.name)) == 0) return &e;
    }
    return nullptr;
}

std::vector<OnrV2C1TensorSpec> onrv2c1_canonical_layout(uint16_t dec0_hid, uint64_t* out_payload_bytes) {
    std::vector<OnrV2C1TensorSpec> specs;
    if (dec0_hid != 96u && dec0_hid != 64u) {
        if (out_payload_bytes) *out_payload_bytes = 0;
        return specs;
    }
    specs.reserve(kV2CanonicalTensorCount);
    uint64_t cur = 0;
    auto push = [&](const char* name, uint16_t dtype, uint16_t rank,
                    uint32_t d0, uint32_t d1, uint32_t d2,
                    uint32_t active_rows = 0, uint32_t row_bytes = 0,
                    uint32_t zero_col_begin = 0, uint32_t zero_col_end = 0,
                    uint32_t zero_row_begin = 0, uint32_t zero_row_end = 0) {
        const uint64_t elem_bytes = (dtype == kSlimDtypeE4M3FN) ? 1ull : 2ull;
        uint64_t elems = uint64_t(d0);
        if (rank >= 2) elems *= uint64_t(d1);
        if (rank >= 3) elems *= uint64_t(d2);
        const uint64_t bsz = elems * elem_bytes;
        const uint64_t off = (cur + 255ull) & ~255ull;
        specs.push_back(OnrV2C1TensorSpec{
            name, dtype, rank, {d0, d1, d2}, off, bsz,
            active_rows, row_bytes, zero_col_begin, zero_col_end, zero_row_begin, zero_row_end
        });
        cur = off + bsz;
    };

    // Section 1: k32_embed (base = 0, 18,688 B aligned; 4 tensors)
    push("enc0.embed_fp16",    kSlimDtypeFP16,   1, 6144, 0,  0);
    push("enc0.embed_fc1_k32", kSlimDtypeE4M3FN, 2, 64,   64, 0, 0u, 64u, 16u, 48u, 0u, 0u);
    push("enc0.embed_fc2",     kSlimDtypeE4M3FN, 2, 32,   64, 0);
    push("enc0.embed_b_k32",   kSlimDtypeFP16,   1, 96,   0,  0);

    // Section 2: l1_slim_shqk (base = 18,688, 135,456 B -> padded 135,680 B; 28 tensors)
    // Aligns byte-for-byte with onrslim1_canonical_layout(hid=96, lf_on=false) + kV2SecOffL1Slim.
    push("enc1.w_mrg_in",  kSlimDtypeE4M3FN, 2, 64,  128, 0);
    push("enc1.b_mrg_in",  kSlimDtypeFP16,   1, 64,  0,   0);
    push("enc1.w_qkv",     kSlimDtypeE4M3FN, 2, 192, 64,  0, 0u, 64u, 0u, 0u, 64u, 128u);
    push("enc1.b_qkv",     kSlimDtypeFP16,   1, 192, 0,   0, 0u, 2u,  0u, 0u, 64u, 128u);
    push("enc1.rpb",       kSlimDtypeFP16,   3, 2,   16,  16);
    push("enc1.w_proj",    kSlimDtypeE4M3FN, 2, 64,  64,  0);
    push("enc1.b_proj",    kSlimDtypeFP16,   1, 64,  0,   0);
    push("enc1.w_fc1",     kSlimDtypeE4M3FN, 2, 192, 64,  0);
    push("enc1.b_fc1",     kSlimDtypeFP16,   1, 192, 0,   0);
    push("enc1.w_fc2",     kSlimDtypeE4M3FN, 2, 64,  96,  0);
    push("enc1.b_fc2",     kSlimDtypeFP16,   1, 64,  0,   0);
    push("enc1.w_dfn",     kSlimDtypeE4M3FN, 2, 16,  64,  0, 3u, 64u);
    push("enc1.b_dfn",     kSlimDtypeFP16,   1, 16,  0,   0, 3u, 2u);
    push("enc1.w_mrg_out", kSlimDtypeE4M3FN, 2, 96,  256, 0);
    push("enc1.b_mrg_out", kSlimDtypeFP16,   1, 96,  0,   0);
    push("dec1.w_up",      kSlimDtypeE4M3FN, 3, 4,   64,  96);
    push("dec1.b_up",      kSlimDtypeFP16,   2, 4,   64,  0);
    push("dec1.w_qkv",     kSlimDtypeE4M3FN, 2, 192, 64,  0, 0u, 64u, 0u, 0u, 64u, 128u);
    push("dec1.b_qkv",     kSlimDtypeFP16,   1, 192, 0,   0, 0u, 2u,  0u, 0u, 64u, 128u);
    push("dec1.rpb",       kSlimDtypeFP16,   3, 2,   16,  16);
    push("dec1.w_proj",    kSlimDtypeE4M3FN, 2, 64,  64,  0);
    push("dec1.b_proj",    kSlimDtypeFP16,   1, 64,  0,   0);
    push("dec1.w_fc1",     kSlimDtypeE4M3FN, 2, 192, 64,  0);
    push("dec1.b_fc1",     kSlimDtypeFP16,   1, 192, 0,   0);
    push("dec1.w_fc2",     kSlimDtypeE4M3FN, 2, 64,  96,  0);
    push("dec1.b_fc2",     kSlimDtypeFP16,   1, 64,  0,   0);
    push("dec1.w_dfn",     kSlimDtypeE4M3FN, 2, 16,  64,  0, 4u, 64u);
    push("dec1.b_dfn",     kSlimDtypeFP16,   1, 16,  0,   0, 4u, 2u);

    // Section 3: l2_1p (base = 154,368, 266,752 B = 133,120 l2e + 133,632 l2d; 26 tensors)
    push("enc2.w_qkv",     kSlimDtypeE4M3FN, 2, 288, 96,  0);
    push("enc2.b_qkv",     kSlimDtypeFP16,   1, 288, 0,   0);
    push("enc2.rpb",       kSlimDtypeFP16,   3, 3,   16,  16);
    push("enc2.w_proj",    kSlimDtypeE4M3FN, 2, 96,  96,  0);
    push("enc2.b_proj",    kSlimDtypeFP16,   1, 96,  0,   0);
    push("enc2.w_fc1",     kSlimDtypeE4M3FN, 2, 288, 96,  0);
    push("enc2.b_fc1",     kSlimDtypeFP16,   1, 288, 0,   0);
    push("enc2.w_fc2",     kSlimDtypeE4M3FN, 2, 96,  144, 0);
    push("enc2.b_fc2",     kSlimDtypeFP16,   1, 96,  0,   0);
    push("enc2.w_dfn",     kSlimDtypeE4M3FN, 2, 16,  96,  0, 3u, 96u);
    push("enc2.b_dfn",     kSlimDtypeFP16,   1, 16,  0,   0, 3u, 2u);
    push("enc2.w_mrg_out", kSlimDtypeE4M3FN, 2, 128, 384, 0);
    push("enc2.b_mrg_out", kSlimDtypeFP16,   1, 128, 0,   0);
    push("dec2.w_up",      kSlimDtypeE4M3FN, 3, 4,   96,  128);
    push("dec2.b_up",      kSlimDtypeFP16,   2, 4,   96,  0);
    push("dec2.w_qkv",     kSlimDtypeE4M3FN, 2, 288, 96,  0);
    push("dec2.b_qkv",     kSlimDtypeFP16,   1, 288, 0,   0);
    push("dec2.rpb",       kSlimDtypeFP16,   3, 3,   16,  16);
    push("dec2.w_proj",    kSlimDtypeE4M3FN, 2, 96,  96,  0);
    push("dec2.b_proj",    kSlimDtypeFP16,   1, 96,  0,   0);
    push("dec2.w_fc1",     kSlimDtypeE4M3FN, 2, 288, 96,  0);
    push("dec2.b_fc1",     kSlimDtypeFP16,   1, 288, 0,   0);
    push("dec2.w_fc2",     kSlimDtypeE4M3FN, 2, 96,  144, 0);
    push("dec2.b_fc2",     kSlimDtypeFP16,   1, 96,  0,   0);
    push("dec2.w_dfn",     kSlimDtypeE4M3FN, 2, 16,  96,  0, 4u, 96u);
    push("dec2.b_dfn",     kSlimDtypeFP16,   1, 16,  0,   0, 4u, 2u);

    // Section 4: l3_1p (base = 421,120, 456,704 B = 228,096 l3e + 228,608 l3d; 26 tensors)
    push("enc3.w_qkv",     kSlimDtypeE4M3FN, 2, 384, 128, 0);
    push("enc3.b_qkv",     kSlimDtypeFP16,   1, 384, 0,   0);
    push("enc3.rpb",       kSlimDtypeFP16,   3, 4,   16,  16);
    push("enc3.w_proj",    kSlimDtypeE4M3FN, 2, 128, 128, 0);
    push("enc3.b_proj",    kSlimDtypeFP16,   1, 128, 0,   0);
    push("enc3.w_fc1",     kSlimDtypeE4M3FN, 2, 384, 128, 0);
    push("enc3.b_fc1",     kSlimDtypeFP16,   1, 384, 0,   0);
    push("enc3.w_fc2",     kSlimDtypeE4M3FN, 2, 128, 192, 0);
    push("enc3.b_fc2",     kSlimDtypeFP16,   1, 128, 0,   0);
    push("enc3.w_dfn",     kSlimDtypeE4M3FN, 2, 16,  128, 0, 3u, 128u);
    push("enc3.b_dfn",     kSlimDtypeFP16,   1, 16,  0,   0, 3u, 2u);
    push("enc3.w_mrg_out", kSlimDtypeE4M3FN, 2, 160, 512, 0);
    push("enc3.b_mrg_out", kSlimDtypeFP16,   1, 160, 0,   0);
    push("dec3.w_up",      kSlimDtypeE4M3FN, 3, 4,   128, 160);
    push("dec3.b_up",      kSlimDtypeFP16,   2, 4,   128, 0);
    push("dec3.w_qkv",     kSlimDtypeE4M3FN, 2, 384, 128, 0);
    push("dec3.b_qkv",     kSlimDtypeFP16,   1, 384, 0,   0);
    push("dec3.rpb",       kSlimDtypeFP16,   3, 4,   16,  16);
    push("dec3.w_proj",    kSlimDtypeE4M3FN, 2, 128, 128, 0);
    push("dec3.b_proj",    kSlimDtypeFP16,   1, 128, 0,   0);
    push("dec3.w_fc1",     kSlimDtypeE4M3FN, 2, 384, 128, 0);
    push("dec3.b_fc1",     kSlimDtypeFP16,   1, 384, 0,   0);
    push("dec3.w_fc2",     kSlimDtypeE4M3FN, 2, 128, 192, 0);
    push("dec3.b_fc2",     kSlimDtypeFP16,   1, 128, 0,   0);
    push("dec3.w_dfn",     kSlimDtypeE4M3FN, 2, 16,  128, 0, 4u, 128u);
    push("dec3.b_dfn",     kSlimDtypeFP16,   1, 16,  0,   0, 4u, 2u);

    // Section 5: dec0_half (base = 877,824, 51,456 B H96 / 45,056 B H64; 15 tensors)
    const uint32_t dhid = uint32_t(dec0_hid);
    push("dec0.w_mrg_in",    kSlimDtypeE4M3FN, 2, 64,       128,  0);
    push("dec0.b_mrg_in",    kSlimDtypeFP16,   1, 64,       0,    0);
    push("dec0.w_qkv",       kSlimDtypeE4M3FN, 2, 192,      64,   0);
    push("dec0.b_qkv",       kSlimDtypeFP16,   1, 192,      0,    0);
    push("dec0.rpb",         kSlimDtypeFP16,   3, 2,        16,   16);
    push("dec0.w_proj",      kSlimDtypeE4M3FN, 2, 64,       64,   0);
    push("dec0.b_proj",      kSlimDtypeFP16,   1, 64,       0,    0);
    push("dec0.w_fc1",       kSlimDtypeE4M3FN, 2, 2u * dhid, 64,  0);
    push("dec0.b_fc1",       kSlimDtypeFP16,   1, 2u * dhid, 0,   0);
    push("dec0.w_fc2",       kSlimDtypeE4M3FN, 2, 64,       dhid, 0);
    push("dec0.b_fc2",       kSlimDtypeFP16,   1, 64,       0,    0);
    push("dec0.w_head_main", kSlimDtypeE4M3FN, 2, 64,       64,   0);
    push("dec0.b_head_main", kSlimDtypeFP16,   1, 64,       0,    0);
    push("dec0.w_head_tail", kSlimDtypeE4M3FN, 2, 16,       64,   0, 8u, 64u);
    push("dec0.b_head_tail", kSlimDtypeFP16,   1, 16,       0,    0, 8u, 2u);

    const uint64_t total_aligned = (cur + 255ull) & ~255ull;
    if (out_payload_bytes) *out_payload_bytes = total_aligned;
    return specs;
}

bool parse_onrv2c1(const uint8_t* raw_data,
                   size_t raw_size,
                   OnrV2C1Weights& out,
                   std::string& err,
                   const uint8_t* expected_base_payload_sha256) {
    try {
        if (!raw_data || raw_size < sizeof(OnrV2C1Header)) {
            throw std::runtime_error("ONRV2C1 buffer truncated (< 256 B header)");
        }
        OnrV2C1Header hdr{};
        std::memcpy(&hdr, raw_data, sizeof hdr);

        if (std::memcmp(hdr.magic, "ONRV2C1\0", 8) != 0) {
            throw std::runtime_error("bad ONRV2C1 magic");
        }
        if (hdr.format_ver != 1u) {
            throw std::runtime_error("unsupported ONRV2C1 format_ver: " + std::to_string(hdr.format_ver));
        }
        if ((hdr.flags & ~kV2KnownFlags) != 0u) {
            throw std::runtime_error("unknown ONRV2C1 flag bits set");
        }
        if ((hdr.flags & kV2RequiredFlags) != kV2RequiredFlags) {
            throw std::runtime_error("ONRV2C1 missing required v2 feature flags");
        }
        if (hdr.l1_hid != 96u || hdr.l2_hid != 144u || hdr.l3_hid != 192u) {
            throw std::runtime_error("unsupported ONRV2C1 L1/L2/L3 hid dims");
        }
        if (hdr.dec0_hid != 96u && hdr.dec0_hid != 64u) {
            throw std::runtime_error("unsupported ONRV2C1 dec0_hid: " + std::to_string(hdr.dec0_hid));
        }
        if (hdr.tensor_count != kV2CanonicalTensorCount) {
            throw std::runtime_error("ONRV2C1 tensor_count mismatch: got " + std::to_string(hdr.tensor_count) +
                                     ", expected " + std::to_string(kV2CanonicalTensorCount));
        }
        auto check_f16 = [](uint16_t u, const char* name) {
            if ((u & 0x7C00u) == 0x7C00u) {
                throw std::runtime_error(std::string("non-finite FP16 scalar in ONRV2C1 header: ") + name);
            }
        };
        check_f16(hdr.s_dfn_enc1_f16, "s_dfn_enc1_f16");
        check_f16(hdr.s_dfn_dec1_f16, "s_dfn_dec1_f16");
        check_f16(hdr.s_skip_dec1_f16, "s_skip_dec1_f16");
        check_f16(hdr.s_dfn_enc2_f16, "s_dfn_enc2_f16");
        check_f16(hdr.s_dfn_dec2_f16, "s_dfn_dec2_f16");
        check_f16(hdr.s_skip_dec2_f16, "s_skip_dec2_f16");
        check_f16(hdr.s_dfn_enc3_f16, "s_dfn_enc3_f16");
        check_f16(hdr.s_dfn_dec3_f16, "s_dfn_dec3_f16");
        check_f16(hdr.s_skip_dec3_f16, "s_skip_dec3_f16");
        check_f16(hdr.s_dfn_dec0_f16, "s_dfn_dec0_f16");
        check_f16(hdr.s_skip_dec0_f16, "s_skip_dec0_f16");
        if (!std::isfinite(hdr.head_k_scale) || !std::isfinite(hdr.head_k_tanh)) {
            throw std::runtime_error("non-finite FP32 head_k scalar in ONRV2C1 header");
        }
        if (hdr.reserved0 != 0u || !all_zero_bytes(hdr.reserved, sizeof hdr.reserved)) {
            throw std::runtime_error("non-zero reserved bytes in ONRV2C1 header");
        }
        if (hdr.diff_offset != 0u || hdr.diff_bytes != 0u) {
            throw std::runtime_error("ONRV2C1 embedded ONRWDIFF1 is not supported in v1 loader");
        }

        // Validate NUL-padded ASCII profile_tag (no trailing garbage after first NUL).
        size_t tag_len = 0;
        while (tag_len < sizeof(hdr.profile_tag) && hdr.profile_tag[tag_len] != '\0') {
            const unsigned char ch = static_cast<unsigned char>(hdr.profile_tag[tag_len]);
            if (ch < 0x20u || ch > 0x7Eu) {
                throw std::runtime_error("non-ASCII byte in ONRV2C1 profile_tag");
            }
            ++tag_len;
        }
        for (size_t i = tag_len; i < sizeof(hdr.profile_tag); ++i) {
            if (hdr.profile_tag[i] != '\0') {
                throw std::runtime_error("trailing garbage after NUL in ONRV2C1 profile_tag");
            }
        }

        if (hdr.dir_offset != sizeof(OnrV2C1Header)) {
            throw std::runtime_error("ONRV2C1 dir_offset must be 256");
        }
        const uint64_t dir_bytes = uint64_t(hdr.tensor_count) * sizeof(OnrSlimDirEntry);
        const uint64_t dir_end = uint64_t(hdr.dir_offset) + dir_bytes;
        const uint64_t expected_payload_offset = (dir_end + 255ull) & ~255ull;
        if (hdr.payload_offset != expected_payload_offset) {
            throw std::runtime_error("ONRV2C1 payload_offset mismatch");
        }

        uint64_t expected_payload_bytes = 0;
        const auto specs = onrv2c1_canonical_layout(hdr.dec0_hid, &expected_payload_bytes);
        if (specs.size() != hdr.tensor_count) {
            throw std::runtime_error("ONRV2C1 internal canonical layout size mismatch");
        }
        const uint64_t hard_expected = (hdr.dec0_hid == 96u) ? kV2PayloadBytesH96 : kV2PayloadBytesH64;
        if (expected_payload_bytes != hard_expected || hdr.payload_bytes != expected_payload_bytes) {
            throw std::runtime_error("ONRV2C1 payload_bytes mismatch: got " + std::to_string(hdr.payload_bytes) +
                                     ", expected " + std::to_string(hard_expected));
        }
        if (hdr.payload_offset > uint64_t(raw_size) ||
            hdr.payload_bytes != uint64_t(raw_size) - hdr.payload_offset) {
            throw std::runtime_error("ONRV2C1 file size mismatch (truncated or trailing bytes)");
        }

        if (!all_zero_bytes(raw_data + dir_end, size_t(hdr.payload_offset - dir_end))) {
            throw std::runtime_error("non-zero alignment padding between ONRV2C1 directory and payload");
        }

        // SHA-256 of [dir_offset .. payload_offset + payload_bytes) must match hdr.payload_sha256.
        const size_t hash_len = size_t(hdr.payload_offset + hdr.payload_bytes - hdr.dir_offset);
        uint8_t calc_payload_sha[32] = {};
        sha256_bytes(raw_data + hdr.dir_offset, hash_len, calc_payload_sha);
        if (std::memcmp(calc_payload_sha, hdr.payload_sha256, 32) != 0) {
            throw std::runtime_error("ONRV2C1 payload SHA-256 mismatch");
        }

        bool base_sha_checked = false;
        if (expected_base_payload_sha256 != nullptr) {
            if (all_zero_bytes(hdr.base_payload_sha256, sizeof hdr.base_payload_sha256)) {
                throw std::runtime_error("ONRV2C1 missing base_payload_sha256 (all-zero)");
            }
            if (std::memcmp(hdr.base_payload_sha256, expected_base_payload_sha256, 32) != 0) {
                throw std::runtime_error("ONRV2C1 base_payload_sha256 mismatch (incompatible base DLL)");
            }
            base_sha_checked = true;
        }

        // Verify exact section bases match shader constants.
        if (specs[0].offset_rel != kV2SecOffK32Embed ||
            specs[4].offset_rel != kV2SecOffL1Slim ||
            specs[32].offset_rel != kV2SecOffL21p ||
            specs[58].offset_rel != kV2SecOffL31p ||
            specs[84].offset_rel != kV2SecOffDec0Half) {
            throw std::runtime_error("ONRV2C1 internal section base invariant mismatch");
        }

        const uint8_t* payload_ptr = raw_data + hdr.payload_offset;
        std::vector<OnrSlimDirEntry> entries;
        entries.reserve(specs.size());
        uint64_t prev_end = 0;

        for (size_t i = 0; i < specs.size(); ++i) {
            const OnrV2C1TensorSpec& sp = specs[i];
            OnrSlimDirEntry de{};
            std::memcpy(&de, raw_data + hdr.dir_offset + i * sizeof(OnrSlimDirEntry), sizeof de);

            if (de.reserved != 0u) {
                throw std::runtime_error(std::string("non-zero reserved field in ONRV2C1 dir entry: ") + sp.name);
            }
            size_t nlen = 0;
            while (nlen < sizeof(de.name) && de.name[nlen] != '\0') {
                const unsigned char ch = static_cast<unsigned char>(de.name[nlen]);
                if (ch < 0x20u || ch > 0x7Eu) {
                    throw std::runtime_error("non-ASCII byte in ONRV2C1 dir entry name");
                }
                ++nlen;
            }
            if (nlen == 0 || nlen == sizeof(de.name)) {
                throw std::runtime_error("invalid or unterminated ONRV2C1 dir entry name");
            }
            for (size_t j = nlen; j < sizeof(de.name); ++j) {
                if (de.name[j] != '\0') {
                    throw std::runtime_error("trailing garbage after NUL in ONRV2C1 dir entry name");
                }
            }
            if (std::strcmp(de.name, sp.name) != 0) {
                throw std::runtime_error(std::string("ONRV2C1 dir entry ") + std::to_string(i) +
                                         " name mismatch: got '" + de.name + "', expected '" + sp.name + "'");
            }
            if (de.dtype != sp.dtype) {
                throw std::runtime_error(std::string("ONRV2C1 dtype mismatch for ") + sp.name);
            }
            if (de.rank != sp.rank ||
                de.dims[0] != sp.dims[0] || de.dims[1] != sp.dims[1] || de.dims[2] != sp.dims[2]) {
                throw std::runtime_error(std::string("ONRV2C1 shape mismatch for ") + sp.name);
            }
            if ((de.offset_rel & 255ull) != 0ull || de.offset_rel != sp.offset_rel) {
                throw std::runtime_error(std::string("ONRV2C1 offset_rel mismatch for ") + sp.name);
            }
            if (de.byte_size != sp.byte_size ||
                de.offset_rel > hdr.payload_bytes ||
                de.byte_size > hdr.payload_bytes - de.offset_rel) {
                throw std::runtime_error(std::string("ONRV2C1 byte_size/bounds mismatch for ") + sp.name);
            }
            if (de.offset_rel < prev_end) {
                throw std::runtime_error(std::string("ONRV2C1 overlapping tensor payload at ") + sp.name);
            }
            if (!all_zero_bytes(payload_ptr + prev_end, size_t(de.offset_rel - prev_end))) {
                throw std::runtime_error(std::string("non-zero inter-tensor alignment padding before ") + sp.name);
            }
            prev_end = de.offset_rel + de.byte_size;

            const uint8_t* tdata = payload_ptr + de.offset_rel;
            if (de.dtype == kSlimDtypeE4M3FN) {
                for (uint64_t b = 0; b < de.byte_size; ++b) {
                    if ((tdata[b] & 0x7Fu) == 0x7Fu) {
                        throw std::runtime_error(std::string("OCP E4M3FN NaN code detected in ") + sp.name);
                    }
                }
            } else if (de.dtype == kSlimDtypeFP16) {
                for (uint64_t b = 0; b < de.byte_size; b += 2) {
                    const uint16_t u = uint16_t(tdata[b]) | (uint16_t(tdata[b + 1]) << 8);
                    if ((u & 0x7C00u) == 0x7C00u) {
                        throw std::runtime_error(std::string("IEEE FP16 NaN/Inf detected in ") + sp.name);
                    }
                }
            } else {
                throw std::runtime_error(std::string("unsupported ONRV2C1 dtype for ") + sp.name);
            }

            if (sp.active_rows > 0u) {
                const uint64_t active_bytes = uint64_t(sp.active_rows) * uint64_t(sp.row_bytes);
                if (active_bytes > de.byte_size ||
                    !all_zero_bytes(tdata + active_bytes, size_t(de.byte_size - active_bytes))) {
                    throw std::runtime_error(std::string("non-zero padded tail rows in ") + sp.name);
                }
            }
            if (sp.zero_col_end > sp.zero_col_begin) {
                const uint32_t nrows = sp.dims[0];
                const size_t zlen = size_t(sp.zero_col_end - sp.zero_col_begin);
                for (uint32_t r = 0; r < nrows; ++r) {
                    if (!all_zero_bytes(tdata + uint64_t(r) * sp.row_bytes + sp.zero_col_begin, zlen)) {
                        throw std::runtime_error(std::string("non-zero unused K32 columns in ") + sp.name);
                    }
                }
            }
            if (sp.zero_row_end > sp.zero_row_begin) {
                const uint64_t zoff = uint64_t(sp.zero_row_begin) * uint64_t(sp.row_bytes);
                const uint64_t zlen = uint64_t(sp.zero_row_end - sp.zero_row_begin) * uint64_t(sp.row_bytes);
                if (zoff + zlen > de.byte_size || !all_zero_bytes(tdata + zoff, size_t(zlen))) {
                    throw std::runtime_error(std::string("non-zero L1 SHQK K-slot rows in ") + sp.name);
                }
            }

            entries.push_back(de);
        }

        if (prev_end > hdr.payload_bytes ||
            !all_zero_bytes(payload_ptr + prev_end, size_t(hdr.payload_bytes - prev_end))) {
            throw std::runtime_error("non-zero trailing section alignment padding in ONRV2C1 payload");
        }

        OnrV2C1Weights tmp{};
        tmp.header = hdr;
        tmp.entries = std::move(entries);
        tmp.payload.assign(payload_ptr, payload_ptr + size_t(hdr.payload_bytes));
        tmp.profile_tag.assign(hdr.profile_tag, tag_len);
        tmp.payload_sha256_hex = hex_encode(hdr.payload_sha256, 32);
        sha256_bytes(raw_data, raw_size, tmp.file_sha256);
        tmp.file_sha256_hex = hex_encode(tmp.file_sha256, 32);
        tmp.base_sha_checked = base_sha_checked;

        out = std::move(tmp);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool load_onrv2c1(const std::wstring& path,
                  OnrV2C1Weights& out,
                  std::string& err,
                  const uint8_t* expected_base_payload_sha256) {
    try {
        std::error_code ec;
        const std::filesystem::path p(path);
        const uint64_t fsz = std::filesystem::file_size(p, ec);
        if (ec) {
            err = "cannot stat ONRV2C1 file";
            return false;
        }
        constexpr uint64_t kMaxOnrV2Bytes = 32ull * 1024ull * 1024ull;
        if (fsz < sizeof(OnrV2C1Header) || fsz > kMaxOnrV2Bytes) {
            err = "ONRV2C1 file size out of valid bounds (" + std::to_string(fsz) + " B)";
            return false;
        }
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            err = "cannot open ONRV2C1 file";
            return false;
        }
        std::vector<uint8_t> raw(static_cast<size_t>(fsz));
        f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
        if (!f || size_t(f.gcount()) != raw.size()) {
            err = "short read on ONRV2C1 file";
            return false;
        }
        return parse_onrv2c1(raw.data(), raw.size(), out, err, expected_base_payload_sha256);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool probe_onrv2c1_dec0_hid(const std::wstring& path, uint16_t& out_dec0_hid, uint32_t* out_flags) {
    try {
        std::ifstream f(std::filesystem::path(path), std::ios::binary);
        if (!f) return false;
        OnrV2C1Header hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof hdr);
        if (!f || size_t(f.gcount()) != sizeof hdr) return false;
        if (std::memcmp(hdr.magic, "ONRV2C1\0", 8) != 0 || hdr.format_ver != 1u) return false;
        if (hdr.dec0_hid != 96u && hdr.dec0_hid != 64u) return false;
        out_dec0_hid = hdr.dec0_hid;
        if (out_flags) *out_flags = hdr.flags;
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace onr
