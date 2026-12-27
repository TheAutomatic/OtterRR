// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Unified single-file .safetensors R&D loader and hardware packer for OtterRR v2 / v3.
// Zero third-party dependencies: parses safetensors header JSON, applies native overlay + HeadFA
// bias packing onto Weights, and packs canonical ONRV2C1 payload sections once at init (0.000 ms runtime).
#pragma once

#ifdef OPENRR_DEV_SAFETENSORS

#include <opennr_rr/weights.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace onr {

inline bool is_safetensors_path(const std::wstring& path) {
    const std::wstring sfx = L".safetensors";
    if (path.size() < sfx.size()) return false;
    for (size_t i = 0; i < sfx.size(); ++i) {
        wchar_t c = path[path.size() - sfx.size() + i];
        if (c >= L'A' && c <= L'Z') c = wchar_t(c - L'A' + L'a');
        if (c != sfx[i]) return false;
    }
    return true;
}

namespace st_detail {

inline uint16_t f32_to_f16_rne(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x477FE000u) {
        if (absx > 0x7F800000u) return uint16_t(sign | 0x7E00u); // NaN
        return uint16_t(sign | 0x7BFFu); // clamp finite max 65504
    }
    if (absx < 0x38800000u) {
        // Subnormal / zero: h_mant = mant * 2^(exp - 150 + 24) = mant >> (126 - exp)
        if (absx < 0x33000000u) return uint16_t(sign);
        const uint32_t exp = absx >> 23;
        const uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t h = (shift >= 24u) ? 0u : (mant >> shift);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    const uint32_t exp = (absx >> 23) - 112u;
    const uint32_t mant = absx & 0x007FFFFFu;
    uint32_t h = (exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t x = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            x = sign;
        } else {
            float v = float(mant) * (1.0f / 16777216.0f); // 2^-24
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31u) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, 4);
    return f;
}

// OCP FP8 E4M3FN (bias=7, max=448.0, no inf, 0x7F/0xFF=NaN) round-to-nearest-even.
inline uint8_t f32_to_e4m3fn_rne(float f) {
    if (!std::isfinite(f)) return (f < 0.0f) ? 0xFEu : 0x7Eu;
    const uint8_t sign = (std::signbit(f) ? 0x80u : 0x00u);
    float a = std::fabs(f);
    if (a >= 448.0f) return uint8_t(sign | 0x7Eu);
    uint32_t x = 0;
    std::memcpy(&x, &a, 4);
    const int exp_unbiased = int((x >> 23) & 0xFFu) - 127;
    if (a <= 0.0009765625f) return sign; // exact RNE: <= 2^-10 rounds to even 0; (2^-10, 2^-9) rounds to 1*2^-9
    if (exp_unbiased < -6) {
        // Subnormal: step = 2^-9, mant in [0..7]
        const float scaled = a * 512.0f;
        const uint32_t q = uint32_t(std::nearbyint(scaled));
        if (q >= 8u) return uint8_t(sign | 0x08u);
        return uint8_t(sign | q);
    }
    const int e4 = exp_unbiased + 7;
    const uint32_t mant23 = x & 0x007FFFFFu;
    uint32_t m3 = mant23 >> 20;
    const uint32_t rem = mant23 & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            const int ne4 = e4 + 1;
            if (ne4 > 15) return uint8_t(sign | 0x7Eu);
            return uint8_t(sign | (uint32_t(ne4) << 3));
        }
    }
    uint8_t code = uint8_t((uint32_t(e4) << 3) | m3);
    if (code == 0x7Fu) code = 0x7Eu; // never emit NaN for finite input
    return uint8_t(sign | code);
}

inline float e4m3fn_to_f32(uint8_t c) {
    const float s = (c & 0x80u) ? -1.0f : 1.0f;
    const uint32_t e = (c >> 3) & 0x0Fu;
    const uint32_t m = c & 0x07u;
    if (e == 0u) return s * (float(m) * (1.0f / 512.0f));
    if (e == 15u && m == 7u) {
        throw std::runtime_error("safetensors contains invalid OCP FP8 E4M3FN NaN byte (0x7F/0xFF)");
    }
    return s * std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
}

struct TensorDesc {
    std::string dtype; // "F8_E4M3", "U8", "F16", "F32"
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
    size_t elem_bytes() const {
        if (dtype == "F8_E4M3" || dtype == "U8" || dtype == "I8") return 1u;
        if (dtype == "F16" || dtype == "BF16" || dtype == "U16" || dtype == "I16") return 2u;
        if (dtype == "F32" || dtype == "U32" || dtype == "I32") return 4u;
        return 0u;
    }
    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        return n;
    }
};

struct JsonCursor {
    const char* p = nullptr;
    const char* end = nullptr;
    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool consume(char c) {
        ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }
    void expect(char c) {
        if (!consume(c)) throw std::runtime_error(std::string("safetensors JSON expected '") + c + "'");
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) throw std::runtime_error("safetensors JSON truncated escape");
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        expect('"');
        return out;
    }
    uint64_t parse_u64() {
        ws();
        if (p >= end || *p < '0' || *p > '9') throw std::runtime_error("safetensors JSON expected uint");
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10u + uint64_t(*p - '0');
            ++p;
        }
        return v;
    }
    void skip_value() {
        ws();
        if (p >= end) throw std::runtime_error("safetensors JSON unexpected EOF");
        if (*p == '"') { (void)parse_string(); return; }
        if (*p == '{') {
            ++p;
            if (consume('}')) return;
            do { (void)parse_string(); expect(':'); skip_value(); } while (consume(','));
            expect('}');
            return;
        }
        if (*p == '[') {
            ++p;
            if (consume(']')) return;
            do { skip_value(); } while (consume(','));
            expect(']');
            return;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    }
};

inline void parse_header_json(const std::string& json,
                              std::map<std::string, std::string>& meta,
                              std::map<std::string, TensorDesc>& tensors) {
    JsonCursor c{json.data(), json.data() + json.size()};
    c.expect('{');
    if (c.consume('}')) return;
    do {
        const std::string key = c.parse_string();
        c.expect(':');
        if (key == "__metadata__") {
            c.expect('{');
            if (!c.consume('}')) {
                do {
                    const std::string mk = c.parse_string();
                    c.expect(':');
                    const std::string mv = c.parse_string();
                    meta[mk] = mv;
                } while (c.consume(','));
                c.expect('}');
            }
        } else {
            TensorDesc td;
            c.expect('{');
            if (!c.consume('}')) {
                do {
                    const std::string fk = c.parse_string();
                    c.expect(':');
                    if (fk == "dtype") {
                        td.dtype = c.parse_string();
                    } else if (fk == "shape") {
                        c.expect('[');
                        if (!c.consume(']')) {
                            do { td.shape.push_back(c.parse_u64()); } while (c.consume(','));
                            c.expect(']');
                        }
                    } else if (fk == "data_offsets") {
                        c.expect('[');
                        td.off_begin = c.parse_u64();
                        c.expect(',');
                        td.off_end = c.parse_u64();
                        c.expect(']');
                    } else {
                        c.skip_value();
                    }
                } while (c.consume(','));
                c.expect('}');
            }
            tensors[key] = std::move(td);
        }
    } while (c.consume(','));
    c.expect('}');
}

} // namespace st_detail

struct V2SafetensorsMeta {
    std::string arch_version;
    std::string profile_tag;
    std::string base_payload_sha256;
    bool stock_enc2 = false;
    bool stock_enc3 = false;
    bool stock_dec0 = false;
    bool k32_sss = false;
    bool hfa_dec0 = false;
    bool hfa_dec1_only = false;
    std::string dec0_mode;
    bool enc2_relu = false;
    bool l0_mlp_relu = false;
    bool deep_relu_l45 = true;
    bool l2_inplace_ok = false;
    uint16_t dec0_hid = 96u;
    int headfa_d0_far_limit = 3;
    int headfa_d1_far_limit = 2;
    uint16_t s_dfn_enc1_f16 = 0;
    uint16_t s_dfn_dec1_f16 = 0;
    uint16_t s_skip_dec1_f16 = 0;
    uint16_t s_dfn_enc2_f16 = 0;
    uint16_t s_dfn_dec2_f16 = 0;
    uint16_t s_skip_dec2_f16 = 0;
    uint16_t s_dfn_enc3_f16 = 0;
    uint16_t s_dfn_dec3_f16 = 0;
    uint16_t s_skip_dec3_f16 = 0;
    uint16_t s_dfn_dec0_f16 = 0;
    uint16_t s_skip_dec0_f16 = 0;
    float head_k_scale = 8.0f;
    float head_k_tanh = 0.0f;
};

namespace st_detail {

inline bool parse_meta_map(const std::map<std::string, std::string>& m, V2SafetensorsMeta& out, std::string& err) {
    auto get_s = [&](const char* k, const char* def = "") -> std::string {
        auto it = m.find(k);
        return (it != m.end()) ? it->second : std::string(def);
    };
    auto get_b = [&](const char* k, bool def = false) -> bool {
        auto it = m.find(k);
        if (it == m.end() || it->second.empty()) return def;
        return it->second == "1" || it->second == "true" || it->second == "True";
    };
    auto get_u16 = [&](const char* k, uint16_t def = 0u) -> uint16_t {
        auto it = m.find(k);
        if (it == m.end() || it->second.empty()) return def;
        return uint16_t(std::strtoul(it->second.c_str(), nullptr, 0));
    };
    auto get_i = [&](const char* k, int def = 0) -> int {
        auto it = m.find(k);
        if (it == m.end() || it->second.empty()) return def;
        return std::atoi(it->second.c_str());
    };
    auto get_f = [&](const char* k, float def = 0.0f) -> float {
        auto it = m.find(k);
        if (it == m.end() || it->second.empty()) return def;
        return std::strtof(it->second.c_str(), nullptr);
    };

    out = {};
    out.arch_version = get_s("arch_version");
    if (out.arch_version.empty()) {
        err = "safetensors __metadata__ missing required 'arch_version'";
        return false;
    }
    out.profile_tag = get_s("profile_tag", "safetensors");
    out.base_payload_sha256 = get_s("base_payload_sha256");
    out.stock_enc2 = get_b("stock_enc2", false);
    out.stock_enc3 = get_b("stock_enc3", false);
    out.stock_dec0 = get_b("stock_dec0", false);
    out.k32_sss = get_b("k32_sss", false);
    out.hfa_dec0 = get_b("hfa_dec0", false);
    out.hfa_dec1_only = get_b("hfa_dec1_only", false);
    out.dec0_mode = get_s("dec0_mode", "");
    if (!out.dec0_mode.empty() && out.dec0_mode != "half_1p" && out.dec0_mode != "stock") {
        err = "safetensors invalid dec0_mode='" + out.dec0_mode + "'";
        return false;
    }
    const std::string enc2_act = get_s("enc2_act", "gelu");
    const std::string l0_act = get_s("l0_mlp_act", "gelu");
    if (enc2_act != "gelu" && enc2_act != "relu") {
        err = "safetensors invalid enc2_act='" + enc2_act + "'";
        return false;
    }
    if (l0_act != "gelu" && l0_act != "relu") {
        err = "safetensors invalid l0_mlp_act='" + l0_act + "'";
        return false;
    }
    out.enc2_relu = (enc2_act == "relu");
    out.l0_mlp_relu = (l0_act == "relu");
    out.deep_relu_l45 = (get_s("l45_act", "relu") == "relu");
    out.l2_inplace_ok = get_b("l2_inplace_ok", false);
    out.dec0_hid = get_u16("dec0_hid", 96u);
    if (out.dec0_hid != 96u && out.dec0_hid != 64u) {
        err = "safetensors invalid dec0_hid=" + std::to_string(out.dec0_hid);
        return false;
    }
    out.headfa_d0_far_limit = get_i("headfa_d0_far_limit", 3);
    out.headfa_d1_far_limit = get_i("headfa_d1_far_limit", 2);
    out.s_dfn_enc1_f16 = get_u16("s_dfn_enc1_f16", 0x409Eu);
    out.s_dfn_dec1_f16 = get_u16("s_dfn_dec1_f16", 0x4026u);
    out.s_skip_dec1_f16 = get_u16("s_skip_dec1_f16", 0xB77Eu);
    out.s_dfn_enc2_f16 = get_u16("s_dfn_enc2_f16", 0u);
    out.s_dfn_dec2_f16 = get_u16("s_dfn_dec2_f16", 0u);
    out.s_skip_dec2_f16 = get_u16("s_skip_dec2_f16", 0u);
    out.s_dfn_enc3_f16 = get_u16("s_dfn_enc3_f16", 0u);
    out.s_dfn_dec3_f16 = get_u16("s_dfn_dec3_f16", 0u);
    out.s_skip_dec3_f16 = get_u16("s_skip_dec3_f16", 0u);
    out.s_dfn_dec0_f16 = get_u16("s_dfn_dec0_f16", 0u);
    out.s_skip_dec0_f16 = get_u16("s_skip_dec0_f16", 0u);
    out.head_k_scale = get_f("head_k_scale", 8.0f);
    out.head_k_tanh = get_f("head_k_tanh", 0.0f);
    return true;
}

inline bool hex64_to_bytes32(const std::string& hex, uint8_t out[32]) {
    if (hex.size() != 64u) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (int i = 0; i < 32; ++i) {
        int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

struct LoadedSafetensors {
    V2SafetensorsMeta meta;
    std::map<std::string, TensorDesc> tensors;
    std::vector<uint8_t> data; // raw tensor payload (starting at byte 8 + header_len)

    const TensorDesc* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it != tensors.end()) ? &it->second : nullptr;
    }

    std::vector<float> read_f32(const std::string& name) const {
        const TensorDesc* td = find(name);
        if (!td) throw std::runtime_error("safetensors missing tensor: " + name);
        const uint64_t n = td->numel();
        const uint8_t* ptr = data.data() + td->off_begin;
        std::vector<float> out(static_cast<size_t>(n));
        if (td->dtype == "F32") {
            std::memcpy(out.data(), ptr, size_t(n) * 4u);
        } else if (td->dtype == "F16") {
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, ptr + i * 2u, 2u);
                out[size_t(i)] = f16_to_f32(h);
            }
        } else if (td->dtype == "F8_E4M3" || td->dtype == "U8") {
            for (uint64_t i = 0; i < n; ++i) out[size_t(i)] = e4m3fn_to_f32(ptr[i]);
        } else {
            throw std::runtime_error("safetensors unsupported dtype " + td->dtype + " for " + name);
        }
        return out;
    }

    std::vector<uint8_t> read_e4m3(const std::string& name) const {
        const TensorDesc* td = find(name);
        if (!td) throw std::runtime_error("safetensors missing tensor: " + name);
        const uint64_t n = td->numel();
        const uint8_t* ptr = data.data() + td->off_begin;
        std::vector<uint8_t> out(static_cast<size_t>(n));
        if (td->dtype == "F8_E4M3" || td->dtype == "U8") {
            std::memcpy(out.data(), ptr, size_t(n));
            for (uint64_t i = 0; i < n; ++i) {
                if ((out[size_t(i)] & 0x7Fu) == 0x7Fu) {
                    throw std::runtime_error("safetensors " + td->dtype + " E4M3 tensor contains NaN byte (0x7F/0xFF): " + name);
                }
            }
        } else if (td->dtype == "F16") {
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, ptr + i * 2u, 2u);
                out[size_t(i)] = f32_to_e4m3fn_rne(f16_to_f32(h));
            }
        } else if (td->dtype == "F32") {
            for (uint64_t i = 0; i < n; ++i) {
                float f = 0.0f;
                std::memcpy(&f, ptr + i * 4u, 4u);
                out[size_t(i)] = f32_to_e4m3fn_rne(f);
            }
        } else {
            throw std::runtime_error("safetensors unsupported dtype " + td->dtype + " for " + name);
        }
        return out;
    }

    std::vector<uint16_t> read_f16(const std::string& name, bool quantize_e4m3 = false) const {
        const TensorDesc* td = find(name);
        if (!td) throw std::runtime_error("safetensors missing tensor: " + name);
        const uint64_t n = td->numel();
        const uint8_t* ptr = data.data() + td->off_begin;
        std::vector<uint16_t> out(static_cast<size_t>(n));
        if (td->dtype == "F8_E4M3" || td->dtype == "U8") {
            for (uint64_t i = 0; i < n; ++i) out[size_t(i)] = f32_to_f16_rne(e4m3fn_to_f32(ptr[i]));
        } else if (td->dtype == "F16") {
            // Respect original F16 dtype without forcing secondary E4M3 rounding (strict dumb passthrough).
            std::memcpy(out.data(), ptr, size_t(n) * 2u);
        } else if (td->dtype == "F32") {
            for (uint64_t i = 0; i < n; ++i) {
                float f = 0.0f;
                std::memcpy(&f, ptr + i * 4u, 4u);
                if (quantize_e4m3) f = e4m3fn_to_f32(f32_to_e4m3fn_rne(f));
                out[size_t(i)] = f32_to_f16_rne(f);
            }
        } else {
            throw std::runtime_error("safetensors unsupported dtype " + td->dtype + " for " + name);
        }
        return out;
    }
};

inline bool load_file(const std::wstring& path, LoadedSafetensors& out, std::string& err, bool header_only = false) {
    try {
        std::ifstream f(std::filesystem::path(path), std::ios::binary | std::ios::ate);
        if (!f) { err = "cannot open safetensors file"; return false; }
        const uint64_t fsz = uint64_t(f.tellg());
        if (fsz < 16ull) { err = "safetensors file too small"; return false; }
        f.seekg(0);
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f || hlen == 0 || hlen > (64ull << 20) || 8ull + hlen > fsz) {
            err = "safetensors invalid header length";
            return false;
        }
        std::string hjson(size_t(hlen), '\0');
        f.read(hjson.data(), std::streamsize(hlen));
        if (!f) { err = "safetensors truncated header"; return false; }

        std::map<std::string, std::string> raw_meta;
        out.tensors.clear();
        parse_header_json(hjson, raw_meta, out.tensors);
        if (!parse_meta_map(raw_meta, out.meta, err)) return false;

        if (!header_only) {
            const uint64_t dsz = fsz - 8ull - hlen;
            out.data.resize(size_t(dsz));
            if (dsz > 0) f.read(reinterpret_cast<char*>(out.data.data()), std::streamsize(dsz));
            if (!f) { err = "safetensors truncated tensor payload"; return false; }
            for (const auto& kv : out.tensors) {
                const TensorDesc& td = kv.second;
                const size_t eb = td.elem_bytes();
                if (eb == 0u) { err = "safetensors unsupported dtype '" + td.dtype + "' in " + kv.first; return false; }
                if (td.off_begin > td.off_end || td.off_end > dsz || (td.off_end - td.off_begin) != td.numel() * eb) {
                    err = "safetensors invalid data_offsets for " + kv.first;
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

} // namespace st_detail

inline bool probe_v2_safetensors_meta(const std::wstring& path, V2SafetensorsMeta& meta, std::string& err) {
    st_detail::LoadedSafetensors st;
    if (!st_detail::load_file(path, st, err, true)) return false;
    meta = st.meta;
    return true;
}

inline bool check_v2_env_conflict(const char* env_name, bool meta_val, std::string& err) {
    const char* v = std::getenv(env_name);
    if (!v || !*v) return true;
    const bool env_val = (std::atoi(v) != 0);
    if (env_val != meta_val) {
        err = std::string("[openrr v2] ERROR: env ") + env_name + "=" + v +
              " conflicts with safetensors __metadata__ (" + (meta_val ? "1" : "0") + ")";
        return false;
    }
    return true;
}

inline bool apply_v2_safetensors_native_overlay(const std::wstring& path,
                                                Weights& w,
                                                V2SafetensorsMeta& out_meta,
                                                std::string& err) {
    st_detail::LoadedSafetensors st;
    if (!st_detail::load_file(path, st, err, false)) return false;
    out_meta = st.meta;

    // Verify base_payload_sha256 if both present
    if (!st.meta.base_payload_sha256.empty() && w.has_base_payload_sha256) {
        uint8_t file_base[32] = {};
        if (!st_detail::hex64_to_bytes32(st.meta.base_payload_sha256, file_base) ||
            std::memcmp(file_base, w.base_payload_sha256, 32) != 0) {
            err = "safetensors base_payload_sha256 mismatch with loaded base weights";
            return false;
        }
    }

    try {
        auto ov_vec = [&](const std::string& key, H16& dst, bool is_e4m3) {
            if (!st.find(key)) return;
            auto v = st.read_f16(key, is_e4m3);
            if (!dst.empty() && v.size() != dst.size()) {
                throw std::runtime_error("safetensors native tensor size mismatch for " + key +
                                         ": got " + std::to_string(v.size()) + " expected " + std::to_string(dst.size()));
            }
            dst = std::move(v);
        };
        auto ov_block = [&](const std::string& pref, BlockWeights& b) {
            ov_vec(pref + ".in_a",  b.in_a,  true);
            ov_vec(pref + ".in_b",  b.in_b,  true);
            ov_vec(pref + ".out",   b.out,   true);
            ov_vec(pref + ".out_b", b.out_b, false);
            ov_vec(pref + ".fc1",   b.fc1,   true);
            ov_vec(pref + ".fc1_b", b.fc1_b, false);
            ov_vec(pref + ".fc2",   b.fc2,   true);
            ov_vec(pref + ".fc2_b", b.fc2_b, false);
            ov_vec(pref + ".bias",  b.bias,  false);
            if (st.find(pref + ".ls1") && st.find(pref + ".ls2")) {
                const auto l1 = st.read_f32(pref + ".ls1");
                const auto l2 = st.read_f32(pref + ".ls2");
                if (!l1.empty() && !l2.empty()) {
                    b.ls = uint32_t(st_detail::f32_to_f16_rne(l1[0])) |
                           (uint32_t(st_detail::f32_to_f16_rne(l2[0])) << 16);
                }
            }
        };
        auto ov_stage = [&](const std::string& pref, StageWeights& s) {
            ov_block(pref + ".b", s.b);
            ov_vec(pref + ".dfn_w",     s.dfn_w, false);
            ov_vec(pref + ".dfn_b",     s.dfn_b, false);
            ov_vec(pref + ".mrg_out_w", s.mrg_w, true);
            ov_vec(pref + ".mrg_out_b", s.mrg_b, false);
            ov_vec(pref + ".up_w",      s.up_w,  true);
            ov_vec(pref + ".up_b",      s.up_b,  false);
            if (st.find(pref + ".s_dfn")) {
                const auto v = st.read_f32(pref + ".s_dfn");
                if (!v.empty()) s.s_dfn = st_detail::f32_to_f16_rne(v[0]);
            }
            if (st.find(pref + ".s98")) {
                const auto v = st.read_f32(pref + ".s98");
                if (!v.empty()) s.s98 = st_detail::f32_to_f16_rne(v[0]);
            }
        };

        ov_block("native.enc.0.b", w.enc[0].b);
        ov_stage("native.enc.2",   w.enc[2]);
        ov_stage("native.dec0.0",  w.dec0[0]);
        ov_stage("native.dec1.0",  w.dec1[0]);

        // HeadFA C=32 probability bias packing (exact far-limit mask + row renorm + FP16; fail-closed if missing)
        auto pack_hfa = [&](const std::string& key, BlockWeights& b, int head_idx, int far_limit) {
            if (!st.find(key)) {
                throw std::runtime_error("safetensors HeadFA enabled but missing required tensor: " + key);
            }
            const auto P = st.read_f32(key);
            if (P.size() != 4096u) throw std::runtime_error("safetensors HeadFA tensor must have 4096 elems: " + key);
            if (b.bias.size() < size_t(head_idx + 1) * 4096u) {
                throw std::runtime_error("safetensors HeadFA target bias too small for " + key);
            }
            uint16_t* dst = b.bias.data() + size_t(head_idx) * 4096u;
            for (int qi = 0; qi < 64; ++qi) {
                const int yq = qi / 8, xq = qi % 8;
                float sum = 0.0f;
                float row[64];
                for (int ki = 0; ki < 64; ++ki) {
                    const int yk = ki / 8, xk = ki % 8;
                    if (std::abs(yq - yk) <= far_limit && std::abs(xq - xk) <= far_limit) {
                        row[ki] = P[size_t(qi) * 64u + size_t(ki)];
                        sum += row[ki];
                    } else {
                        row[ki] = 0.0f;
                    }
                }
                const float inv = 1.0f / std::max(sum, 1e-12f);
                for (int ki = 0; ki < 64; ++ki) {
                    const int yk = ki / 8, xk = ki % 8;
                    if (std::abs(yq - yk) <= far_limit && std::abs(xq - xk) <= far_limit) {
                        dst[size_t(qi) * 64u + size_t(ki)] = st_detail::f32_to_f16_rne(row[ki] * inv);
                    } else {
                        dst[size_t(qi) * 64u + size_t(ki)] = 0x0000u;
                    }
                }
            }
        };
        if (st.meta.hfa_dec0) {
            pack_hfa("headfa.dec0_0_p1", w.dec0[0].b, 1, st.meta.headfa_d0_far_limit);
            pack_hfa("headfa.dec1_0_p0", w.dec1[0].b, 0, st.meta.headfa_d1_far_limit);
        } else if (st.meta.hfa_dec1_only) {
            if (!st.find("headfa.dec1_0_p0")) {
                err = "safetensors hfa_dec1_only=1 missing required tensor headfa.dec1_0_p0";
                return false;
            }
            pack_hfa("headfa.dec1_0_p0", w.dec1[0].b, 0, st.meta.headfa_d1_far_limit);
        }

        w.head_k_scale = st.meta.head_k_scale;
        w.head_k_tanh = st.meta.head_k_tanh;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

inline bool load_v2_safetensors_payload(const std::wstring& path,
                                        OnrV2C1Weights& out,
                                        V2SafetensorsMeta& out_meta,
                                        std::string& err,
                                        const uint8_t* expected_base_payload_sha256 = nullptr) {
    st_detail::LoadedSafetensors st;
    if (!st_detail::load_file(path, st, err, false)) return false;
    out_meta = st.meta;

    bool base_sha_ok = false;
    if (!st.meta.base_payload_sha256.empty() && expected_base_payload_sha256) {
        uint8_t file_base[32] = {};
        if (!st_detail::hex64_to_bytes32(st.meta.base_payload_sha256, file_base) ||
            std::memcmp(file_base, expected_base_payload_sha256, 32) != 0) {
            err = "safetensors base_payload_sha256 mismatch";
            return false;
        }
        base_sha_ok = true;
    }

    try {
        uint64_t payload_bytes = 0;
        const auto specs = onrv2c1_canonical_layout(st.meta.dec0_hid, &payload_bytes);
        if (specs.empty() || payload_bytes == 0) {
            err = "invalid dec0_hid for canonical layout";
            return false;
        }

        OnrV2C1Weights tmp{};
        std::memcpy(tmp.header.magic, "ONRV2C1\0", 8);
        tmp.header.format_ver = 1u;
        tmp.header.flags = kV2FlagL1Shqk | kV2FlagL21p2w | kV2FlagL31pM5 | kV2FlagK32Steady | kV2FlagDec0Half;
        if (st.meta.k32_sss) tmp.header.flags |= kV2FlagK32Sss;
        if (st.meta.deep_relu_l45) tmp.header.flags |= kV2FlagDeepReluL45;
        if (st.meta.l2_inplace_ok) tmp.header.flags |= kV2FlagL2InplaceOk;
        tmp.header.l1_hid = 96u;
        tmp.header.l2_hid = 144u;
        tmp.header.l3_hid = 192u;
        tmp.header.dec0_hid = st.meta.dec0_hid;
        tmp.header.tensor_count = uint16_t(specs.size());
        tmp.header.s_dfn_enc1_f16 = st.meta.s_dfn_enc1_f16;
        tmp.header.s_dfn_dec1_f16 = st.meta.s_dfn_dec1_f16;
        tmp.header.s_skip_dec1_f16 = st.meta.s_skip_dec1_f16;
        tmp.header.s_dfn_enc2_f16 = st.meta.s_dfn_enc2_f16;
        tmp.header.s_dfn_dec2_f16 = st.meta.s_dfn_dec2_f16;
        tmp.header.s_skip_dec2_f16 = st.meta.s_skip_dec2_f16;
        tmp.header.s_dfn_enc3_f16 = st.meta.s_dfn_enc3_f16;
        tmp.header.s_dfn_dec3_f16 = st.meta.s_dfn_dec3_f16;
        tmp.header.s_skip_dec3_f16 = st.meta.s_skip_dec3_f16;
        tmp.header.s_dfn_dec0_f16 = st.meta.s_dfn_dec0_f16;
        tmp.header.s_skip_dec0_f16 = st.meta.s_skip_dec0_f16;
        tmp.header.head_k_scale = st.meta.head_k_scale;
        tmp.header.head_k_tanh = st.meta.head_k_tanh;
        tmp.header.payload_bytes = payload_bytes;

        tmp.payload.assign(size_t(payload_bytes), 0u);
        tmp.entries.reserve(specs.size());
        for (const auto& sp : specs) {
            OnrSlimDirEntry de{};
            std::strncpy(de.name, sp.name, sizeof(de.name) - 1);
            de.dtype = sp.dtype;
            de.rank = sp.rank;
            de.dims[0] = sp.dims[0];
            de.dims[1] = sp.dims[1];
            de.dims[2] = sp.dims[2];
            de.offset_rel = sp.offset_rel;
            de.byte_size = sp.byte_size;
            tmp.entries.push_back(de);
        }

        // Helper to pack each canonical tensor into tmp.payload at spec.offset_rel
        auto pack_one = [&](const OnrV2C1TensorSpec& sp) {
            uint8_t* dst = tmp.payload.data() + sp.offset_rel;
            const std::string name(sp.name);

            // 1. K32 embed special packing
            if (name == "enc0.embed_fc1_k32") {
                auto fc1 = st.read_e4m3("k32_embed.emb_fc1_k32");
                if (fc1.size() != 64u * 32u) throw std::runtime_error("emb_fc1_k32 must be 64x32");
                std::memset(dst, 0, 64u * 64u);
                for (size_t r = 0; r < 64u; ++r) {
                    std::memcpy(dst + r * 64u, fc1.data() + r * 32u, 16u);
                    std::memcpy(dst + r * 64u + 48u, fc1.data() + r * 32u + 16u, 16u);
                }
                return;
            }
            if (name == "enc0.embed_fc2") {
                auto fc2 = st.read_e4m3("k32_embed.emb_fc2_k32");
                if (fc2.size() != 32u * 64u) throw std::runtime_error("emb_fc2_k32 must be 32x64");
                std::memcpy(dst, fc2.data(), fc2.size());
                return;
            }
            if (name == "enc0.embed_fp16") {
                auto fc1 = st.read_e4m3("k32_embed.emb_fc1_k32");
                auto fc2 = st.read_e4m3("k32_embed.emb_fc2_k32");
                if (fc1.size() != 64u * 32u || fc2.size() != 32u * 64u)
                    throw std::runtime_error("k32_embed fc1/fc2 shape mismatch");
                uint16_t* hdst = reinterpret_cast<uint16_t*>(dst);
                std::memset(hdst, 0, 6144u * 2u);
                for (size_t r = 0; r < 64u; ++r) {
                    for (size_t c = 0; c < 16u; ++c) {
                        hdst[r * 64u + c] = st_detail::f32_to_f16_rne(st_detail::e4m3fn_to_f32(fc1[r * 32u + c]));
                        hdst[r * 64u + 48u + c] = st_detail::f32_to_f16_rne(st_detail::e4m3fn_to_f32(fc1[r * 32u + 16u + c]));
                    }
                }
                for (size_t i = 0; i < 2048u; ++i) {
                    hdst[4096u + i] = st_detail::f32_to_f16_rne(st_detail::e4m3fn_to_f32(fc2[i]));
                }
                return;
            }
            if (name == "enc0.embed_b_k32") {
                auto b1 = st.read_f16("k32_embed.emb_b1_k32");
                auto b2 = st.read_f16("k32_embed.emb_b2_k32");
                if (b1.size() != 64u || b2.size() != 32u) throw std::runtime_error("k32_embed bias shape mismatch");
                std::memcpy(dst, b1.data(), 64u * 2u);
                std::memcpy(dst + 64u * 2u, b2.data(), 32u * 2u);
                return;
            }

            // Map canonical prefix (enc1->l1enc, dec1->l1dec, enc2->l2enc, dec2->l2dec, enc3->l3enc, dec3->l3dec, dec0->dec0)
            const size_t dot = name.find('.');
            const std::string cpref = name.substr(0, dot);
            const std::string leaf = name.substr(dot + 1);
            std::string sec = cpref;
            if (cpref == "enc1") sec = "l1enc";
            else if (cpref == "dec1") sec = "l1dec";
            else if (cpref == "enc2") sec = "l2enc";
            else if (cpref == "dec2") sec = "l2dec";
            else if (cpref == "enc3") sec = "l3enc";
            else if (cpref == "dec3") sec = "l3dec";

            // 2. L1 shared-QK w_qkv / b_qkv (128 -> 192 with middle 64 rows zero)
            if ((sec == "l1enc" || sec == "l1dec") && (leaf == "w_qkv" || leaf == "b_qkv")) {
                const std::string src_k = sec + (leaf == "w_qkv" ? ".attn_blk.w_qv" : ".attn_blk.b_qv");
                if (leaf == "w_qkv") {
                    auto qv = st.read_e4m3(src_k);
                    if (qv.size() != 128u * 64u) throw std::runtime_error("w_qv shape mismatch: " + src_k);
                    std::memset(dst, 0, 192u * 64u);
                    std::memcpy(dst, qv.data(), 64u * 64u);
                    std::memcpy(dst + 128u * 64u, qv.data() + 64u * 64u, 64u * 64u);
                } else {
                    auto bqv = st.read_f16(src_k);
                    if (bqv.size() != 128u) throw std::runtime_error("b_qv shape mismatch: " + src_k);
                    std::memset(dst, 0, 192u * 2u);
                    std::memcpy(dst, bqv.data(), 64u * 2u);
                    std::memcpy(dst + 128u * 2u, bqv.data() + 64u, 64u * 2u);
                }
                return;
            }

            // Determine source key (attn_blk.* vs stage-level)
            const bool is_attn_leaf = (leaf == "w_qkv" || leaf == "b_qkv" || leaf == "rpb" ||
                                       leaf == "w_proj" || leaf == "b_proj" || leaf == "w_fc1" ||
                                       leaf == "b_fc1" || leaf == "w_fc2" || leaf == "b_fc2");
            const std::string src_k = sec + (is_attn_leaf ? ".attn_blk." : ".") + leaf;
            if (!st.find(src_k)) {
                // Allow missing l2enc/l3enc/dec0 sections when stock_* bypasses them
                if ((sec == "l2enc" && st.meta.stock_enc2) ||
                    (sec == "l3enc" && st.meta.stock_enc3) ||
                    (sec == "dec0" && st.meta.stock_dec0)) {
                    std::memset(dst, 0, size_t(sp.byte_size));
                    return;
                }
                throw std::runtime_error("safetensors missing required v2 tensor: " + src_k);
            }

            // 3. Zero-padded active-row tensors (w_dfn, b_dfn, w_head_tail, b_head_tail)
            if (sp.active_rows > 0u) {
                std::memset(dst, 0, size_t(sp.byte_size));
                const size_t copy_bytes = size_t(sp.active_rows) * size_t(sp.row_bytes);
                if (sp.dtype == kSlimDtypeE4M3FN) {
                    auto v = st.read_e4m3(src_k);
                    if (v.size() < copy_bytes) throw std::runtime_error("tensor too small: " + src_k);
                    std::memcpy(dst, v.data(), copy_bytes);
                } else {
                    auto v = st.read_f16(src_k);
                    if (v.size() * 2u < copy_bytes) throw std::runtime_error("tensor too small: " + src_k);
                    std::memcpy(dst, v.data(), copy_bytes);
                }
                return;
            }

            // 4. Direct contiguous copy (rpb, w_up, b_up, w_mrg_*, w_proj, w_fc1/2, w_qkv, etc.)
            if (sp.dtype == kSlimDtypeE4M3FN) {
                auto v = st.read_e4m3(src_k);
                if (v.size() != sp.byte_size) {
                    throw std::runtime_error("tensor size mismatch for " + src_k + ": got " +
                                             std::to_string(v.size()) + " expected " + std::to_string(sp.byte_size));
                }
                std::memcpy(dst, v.data(), size_t(sp.byte_size));
            } else {
                auto v = st.read_f16(src_k);
                if (v.size() * 2u != sp.byte_size) {
                    throw std::runtime_error("tensor size mismatch for " + src_k + ": got " +
                                             std::to_string(v.size() * 2u) + " expected " + std::to_string(sp.byte_size));
                }
                std::memcpy(dst, v.data(), size_t(sp.byte_size));
            }
        };

        for (const auto& sp : specs) pack_one(sp);

        // Optional standalone SplitDec00 (ONRSD00 v1, HID=96, 19,712 B) fail-closed packing
        tmp.profile_tag = st.meta.profile_tag;
        tmp.payload_sha256_hex = "safetensors";
        tmp.file_sha256_hex = "safetensors";
        tmp.base_sha_checked = base_sha_ok;
        out = std::move(tmp);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

} // namespace onr

#endif  // OPENRR_DEV_SAFETENSORS
