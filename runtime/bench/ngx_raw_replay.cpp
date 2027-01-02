// SPDX-License-Identifier: MIT
// Standalone D3D12 Raw NGX-DLSSD Multi-Backend Offline Replay Runner.
// Supports NativeNgxHost (_nvngx.dll + nvngx_dlssd.dll) and OptiScalerNgxHost (OptiScaler dxgi.dll).
// Preloads & SHA-256 verifies all frames into RAM before entering the GPU loop so no disk I/O
// triggers stale-history resets (>250 ms).

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <psapi.h>
#include <wrl/client.h>

#include "rr_ngx_abi.hpp"
#include "rr_path_u8.hpp"
#include "rr_raw_capture_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void check_hr(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s failed (HRESULT=0x%08lX)", what, static_cast<unsigned long>(hr));
        throw std::runtime_error(buf);
    }
}

uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1ull) & ~(a - 1ull); }

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > (std::numeric_limits<uint64_t>::max)() / b) return false;
    out = a * b;
    return true;
}

using openrr::rawcap::sha256_hex;
using openrr::rawcap::json_escape;
using openrr::rawcap::float_bits_hex;

const char* g_phase = "startup";

LONG WINAPI replay_seh_filter(EXCEPTION_POINTERS* ep) {
    const DWORD code = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0;
    void* addr = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr;
    HMODULE hm = nullptr;
    wchar_t mod_path[MAX_PATH]{};
    uint64_t rva = 0;
    if (addr && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   reinterpret_cast<LPCWSTR>(addr), &hm) && hm) {
        GetModuleFileNameW(hm, mod_path, MAX_PATH);
        rva = uint64_t(reinterpret_cast<uintptr_t>(addr) - reinterpret_cast<uintptr_t>(hm));
    }
    const std::string m_u8 = mod_path[0] ? openrr::u8::narrow(mod_path) : std::string("unknown");
    std::fprintf(stderr, "[CRASH] phase=%s code=0x%08lX addr=%p module=%s rva=0x%llX\n",
                 g_phase, static_cast<unsigned long>(code), addr, m_u8.c_str(),
                 static_cast<unsigned long long>(rva));
    std::fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}

std::string sha256_file_hex(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "";
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), {});
    return sha256_hex(buf.data(), buf.size());
}

std::string read_file_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(bool(f), "Cannot open file: " + openrr::u8::text(p));
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

std::vector<uint8_t> read_file_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    require(bool(f), "Cannot open file: " + openrr::u8::text(p));
    const std::streamoff sz = f.tellg();
    require(sz >= 0, "Invalid file size: " + openrr::u8::text(p));
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0) require(bool(f.read(reinterpret_cast<char*>(buf.data()), sz)), "Read failed: " + openrr::u8::text(p));
    return buf;
}

void write_file_bytes(const fs::path& p, const void* data, size_t n) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(bool(f), "Cannot create output file: " + openrr::u8::text(p));
    if (n > 0) f.write(static_cast<const char*>(data), std::streamsize(n));
    require(bool(f), "Write failed: " + openrr::u8::text(p));
}

bool is_safe_filename(const std::string& name) {
    if (name.empty() || name.size() > 160) return false;
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find(':') != std::string::npos || name.find("..") != std::string::npos) return false;
    return true;
}

// ============================================================================
// Minimal Strict JSON Parser
// ============================================================================

struct JsonVal {
    enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_obj() const { return type == Type::Object; }
    bool is_arr() const { return type == Type::Array; }
    bool has(const char* k) const { return is_obj() && obj.find(k) != obj.end(); }
    const JsonVal& at(const char* k) const {
        static const JsonVal kNull{};
        if (!is_obj()) return kNull;
        auto it = obj.find(k);
        return it == obj.end() ? kNull : it->second;
    }
    bool as_bool(bool def = false) const { return type == Type::Bool ? b : def; }
    uint32_t as_u32(uint32_t def = 0) const { return type == Type::Number ? uint32_t(std::llround(n)) : def; }
    int32_t as_i32(int32_t def = 0) const { return type == Type::Number ? int32_t(std::llround(n)) : def; }
    uint64_t as_u64(uint64_t def = 0) const { return type == Type::Number ? uint64_t(std::max(0.0, n)) : def; }
    double as_double(double def = 0.0) const { return type == Type::Number ? n : def; }
    std::string as_str(const std::string& def = {}) const { return type == Type::String ? s : def; }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}
    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        require(pos_ == s_.size(), "Unexpected trailing JSON bytes at offset " + std::to_string(pos_));
        return v;
    }
private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) ++pos_;
    }
    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    char get() { require(pos_ < s_.size(), "Unexpected EOF in JSON"); return s_[pos_++]; }
    void expect(char c) { require(get() == c, std::string("Expected '") + c + "' in JSON"); }

    std::string parse_str() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    require(pos_ + 4 <= s_.size(), "Truncated \\u escape");
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = s_[pos_++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= unsigned(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= unsigned(10 + h - 'a');
                        else if (h >= 'A' && h <= 'F') code |= unsigned(10 + h - 'A');
                        else throw std::runtime_error("Invalid hex in \\u escape");
                    }
                    if (code < 0x80) out.push_back(char(code));
                    else if (code < 0x800) {
                        out.push_back(char(0xC0 | (code >> 6)));
                        out.push_back(char(0x80 | (code & 0x3F)));
                    } else {
                        out.push_back(char(0xE0 | (code >> 12)));
                        out.push_back(char(0x80 | ((code >> 6) & 0x3F)));
                        out.push_back(char(0x80 | (code & 0x3F)));
                    }
                    break;
                }
                default: throw std::runtime_error("Invalid JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonVal parse_val(int depth = 0) {
        require(depth <= 64, "JSON nesting depth limit exceeded");
        skip_ws();
        const char c = peek();
        if (c == '"') { JsonVal v; v.type = JsonVal::Type::String; v.s = parse_str(); return v; }
        if (c == '{') {
            get();
            JsonVal v; v.type = JsonVal::Type::Object;
            skip_ws();
            if (peek() == '}') { get(); return v; }
            for (;;) {
                skip_ws();
                std::string k = parse_str();
                skip_ws(); expect(':');
                v.obj[std::move(k)] = parse_val(depth + 1);
                skip_ws();
                char d = get();
                if (d == '}') break;
                require(d == ',', "Expected ',' or '}' in JSON object");
            }
            return v;
        }
        if (c == '[') {
            get();
            JsonVal v; v.type = JsonVal::Type::Array;
            skip_ws();
            if (peek() == ']') { get(); return v; }
            for (;;) {
                v.arr.push_back(parse_val(depth + 1));
                skip_ws();
                char d = get();
                if (d == ']') break;
                require(d == ',', "Expected ',' or ']' in JSON array");
            }
            return v;
        }
        if (c == 't') { require(s_.compare(pos_, 4, "true") == 0, "Invalid token"); pos_ += 4; JsonVal v; v.type = JsonVal::Type::Bool; v.b = true; return v; }
        if (c == 'f') { require(s_.compare(pos_, 5, "false") == 0, "Invalid token"); pos_ += 5; JsonVal v; v.type = JsonVal::Type::Bool; v.b = false; return v; }
        if (c == 'n') { require(s_.compare(pos_, 4, "null") == 0, "Invalid token"); pos_ += 4; return JsonVal{}; }
        // Number
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (peek() == '.') { ++pos_; while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_; }
        if (peek() == 'e' || peek() == 'E') {
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        require(pos_ > start, "Unexpected character in JSON at " + std::to_string(pos_));
        JsonVal v;
        v.type = JsonVal::Type::Number;
        v.n = std::strtod(s_.substr(start, pos_ - start).c_str(), nullptr);
        return v;
    }
};

float parse_hex_float(const std::string& hex) {
    unsigned long bits = std::strtoul(hex.c_str(), nullptr, 16);
    uint32_t u = uint32_t(bits);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_fp16(float v) {
    uint32_t x = 0;
    std::memcpy(&x, &v, 4);
    const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint16_t(exp) << 10) | uint16_t((mant + 0x1000u) >> 13));
}

// ============================================================================
// Format Helpers (fp16, r11g11b10f, rgb10a2, rgba8 decoding for live_ref check)
// ============================================================================

float fp16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

float f11_to_f32(uint32_t v) {
    uint32_t exp = (v >> 6) & 0x1Fu;
    uint32_t mant = v & 0x3Fu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) return 0.0f;
        exp = 1;
        while ((mant & 0x40u) == 0) { mant <<= 1; --exp; }
        mant &= 0x3Fu;
        bits = ((exp + 112u) << 23) | (mant << 17);
    } else if (exp == 31u) {
        bits = 0x7F800000u | (mant << 17);
    } else {
        bits = ((exp + 112u) << 23) | (mant << 17);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

float f10_to_f32(uint32_t v) {
    uint32_t exp = (v >> 5) & 0x1Fu;
    uint32_t mant = v & 0x1Fu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) return 0.0f;
        exp = 1;
        while ((mant & 0x20u) == 0) { mant <<= 1; --exp; }
        mant &= 0x1Fu;
        bits = ((exp + 112u) << 23) | (mant << 18);
    } else if (exp == 31u) {
        bits = 0x7F800000u | (mant << 18);
    } else {
        bits = ((exp + 112u) << 23) | (mant << 18);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

bool decode_to_rgba_f32(const std::vector<uint8_t>& raw, DXGI_FORMAT fmt, uint32_t w, uint32_t h, std::vector<float>& out) {
    const size_t n = size_t(w) * size_t(h);
    out.resize(n * 4);
    if (fmt == DXGI_FORMAT_R16G16B16A16_FLOAT && raw.size() == n * 8) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n * 4; ++i) out[i] = fp16_to_f32(src[i]);
        return true;
    }
    if (fmt == DXGI_FORMAT_R11G11B10_FLOAT && raw.size() == n * 4) {
        const auto* src = reinterpret_cast<const uint32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) {
            const uint32_t p = src[i];
            out[i * 4 + 0] = f11_to_f32(p & 0x7FFu);
            out[i * 4 + 1] = f11_to_f32((p >> 11) & 0x7FFu);
            out[i * 4 + 2] = f10_to_f32((p >> 22) & 0x3FFu);
            out[i * 4 + 3] = 1.0f;
        }
        return true;
    }
    if (fmt == DXGI_FORMAT_R10G10B10A2_UNORM && raw.size() == n * 4) {
        const auto* src = reinterpret_cast<const uint32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) {
            const uint32_t p = src[i];
            out[i * 4 + 0] = float(p & 0x3FFu) / 1023.0f;
            out[i * 4 + 1] = float((p >> 10) & 0x3FFu) / 1023.0f;
            out[i * 4 + 2] = float((p >> 20) & 0x3FFu) / 1023.0f;
            out[i * 4 + 3] = float((p >> 30) & 0x3u) / 3.0f;
        }
        return true;
    }
    if ((fmt == DXGI_FORMAT_R8G8B8A8_UNORM || fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) && raw.size() == n * 4) {
        for (size_t i = 0; i < n; ++i) {
            out[i * 4 + 0] = float(raw[i * 4 + 0]) / 255.0f;
            out[i * 4 + 1] = float(raw[i * 4 + 1]) / 255.0f;
            out[i * 4 + 2] = float(raw[i * 4 + 2]) / 255.0f;
            out[i * 4 + 3] = float(raw[i * 4 + 3]) / 255.0f;
        }
        return true;
    }
    if ((fmt == DXGI_FORMAT_B8G8R8A8_UNORM || fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) && raw.size() == n * 4) {
        for (size_t i = 0; i < n; ++i) {
            out[i * 4 + 0] = float(raw[i * 4 + 2]) / 255.0f;
            out[i * 4 + 1] = float(raw[i * 4 + 1]) / 255.0f;
            out[i * 4 + 2] = float(raw[i * 4 + 0]) / 255.0f;
            out[i * 4 + 3] = float(raw[i * 4 + 3]) / 255.0f;
        }
        return true;
    }
    return false;
}

DXGI_FORMAT replay_backing_format(DXGI_FORMAT rec_fmt, bool& out_adapted) {
    out_adapted = false;
    switch (rec_fmt) {
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
        out_adapted = true;
        return DXGI_FORMAT_R24G8_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        out_adapted = true;
        return DXGI_FORMAT_R32G8X24_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT:
        out_adapted = true;
        return DXGI_FORMAT_R32_TYPELESS;
    case DXGI_FORMAT_D16_UNORM:
        out_adapted = true;
        return DXGI_FORMAT_R16_TYPELESS;
    default:
        return rec_fmt;
    }
}

struct RefMetrics {
    double psnr01_db = 0.0;
    double psnrR_db = 0.0;
    double max_abs = 0.0;
    double exact_pct = 0.0;
};

RefMetrics compute_ref_metrics(const std::vector<float>& out_f, const std::vector<float>& ref_f, size_t px_n) {
    require(out_f.size() == px_n * 4 && ref_f.size() == px_n * 4, "Metric buffer size mismatch");
    double se01 = 0.0, seR = 0.0, max_abs = 0.0;
    uint64_t exact = 0;
    for (size_t p = 0; p < px_n; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double a = out_f[p * 4 + c], b = ref_f[p * 4 + c];
            require(std::isfinite(a) && std::isfinite(b), "NaN/Inf detected in output or live reference pixels");
            const double d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
            if (d == 0.0) ++exact;
            const double a01 = std::clamp(a, 0.0, 1.0), b01 = std::clamp(b, 0.0, 1.0);
            se01 += (a01 - b01) * (a01 - b01);
            const double ar = a / (1.0 + std::max(0.0, a));
            const double br = b / (1.0 + std::max(0.0, b));
            seR += (ar - br) * (ar - br);
        }
    }
    const double mse01 = se01 / double(px_n * 3);
    const double mseR = seR / double(px_n * 3);
    require(std::isfinite(mse01) && std::isfinite(mseR) && std::isfinite(max_abs), "Non-finite MSE detected");
    return RefMetrics{
        mse01 > 0.0 ? 10.0 * std::log10(1.0 / mse01) : 999.0,
        mseR > 0.0 ? 10.0 * std::log10(1.0 / mseR) : 999.0,
        max_abs,
        100.0 * double(exact) / double(px_n * 3),
    };
}

// ============================================================================
// Preloaded Clip Data Structures
// ============================================================================

struct LoadedScalar {
    std::string key;
    bool present = false;
    bool has_f = false, has_u = false, has_i = false;
    float f = 0.0f;
    uint32_t u = 0;
    int32_t i = 0;
};

struct LoadedMatrix {
    bool present = false;
    std::string matched_key;
    float vals[16]{};
};

struct LoadedTexture {
    std::string role;
    std::string ngx_key;
    std::string presence;
    int resource_id = -1;
    bool is_output = false;
    DXGI_FORMAT resource_format = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT footprint_format = DXGI_FORMAT_UNKNOWN;
    uint32_t full_w = 0, full_h = 0;
    uint32_t sub_x = 0, sub_y = 0, width = 0, height = 0;
    uint32_t bpp = 0;
    std::string file;
    std::string sha256;
    std::vector<uint8_t> bytes;
};

struct LoadedFrame {
    uint32_t clip_frame = 0;
    uint32_t render_w = 0, render_h = 0;
    uint32_t output_w = 0, output_h = 0;
    uint32_t reset_original = 0;
    uint32_t reset_effective = 0;
    bool forced_f0_reset = false;
    std::string frame_input_sha256;
    std::vector<LoadedScalar> scalars;
    LoadedMatrix w2v, v2c;
    std::vector<LoadedTexture> textures;
    bool has_live_ref = false;
    DXGI_FORMAT live_ref_fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t live_ref_w = 0, live_ref_h = 0;
    std::vector<uint8_t> live_ref_bytes;
};

struct AliasDesc {
    DXGI_FORMAT resource_format = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT footprint_format = DXGI_FORMAT_UNKNOWN;
    uint32_t full_w = 0, full_h = 0, bpp = 0;
    std::string role;
};

void validate_texture_bounds_and_alias(const LoadedTexture& tr,
                                       std::map<int, AliasDesc>& seen_alias) {
    if (tr.presence != "present") return;
    require(tr.full_w > 0 && tr.full_h > 0 && tr.width > 0 && tr.height > 0 && tr.bpp > 0,
            "Invalid zero texture dimension/bpp on role " + tr.role);
    require(tr.bpp <= 16u, "Unexpected bpp on role " + tr.role);
    require(uint64_t(tr.sub_x) + uint64_t(tr.width) <= uint64_t(tr.full_w) &&
            uint64_t(tr.sub_y) + uint64_t(tr.height) <= uint64_t(tr.full_h),
            "Subrect out of bounds on role " + tr.role);
    uint64_t full_px = 0, full_bytes = 0, crop_px = 0, crop_bytes = 0;
    require(checked_mul_u64(tr.full_w, tr.full_h, full_px) &&
            checked_mul_u64(full_px, tr.bpp, full_bytes) &&
            full_bytes <= (512ull * 1024ull * 1024ull),
            "Texture allocation overflow/limit exceeded on role " + tr.role);
    require(checked_mul_u64(tr.width, tr.height, crop_px) &&
            checked_mul_u64(crop_px, tr.bpp, crop_bytes),
            "Texture crop byte overflow on role " + tr.role);
    if (!tr.is_output) {
        require(tr.resource_id >= 0, "Present input missing valid resource_id on role " + tr.role);
        require(!tr.file.empty(), "Present input missing pixel payload file on role " + tr.role);
        require(tr.bytes.size() == crop_bytes, "Size mismatch on " + tr.file);
    } else if (!tr.file.empty()) {
        require(tr.bytes.size() == crop_bytes, "Size mismatch on " + tr.file);
    }
    if (!tr.is_output) {
        auto [it, inserted] = seen_alias.emplace(
            tr.resource_id, AliasDesc{tr.resource_format, tr.footprint_format, tr.full_w, tr.full_h, tr.bpp, tr.role});
        if (!inserted) {
            const AliasDesc& prev = it->second;
            require(prev.resource_format == tr.resource_format &&
                    prev.footprint_format == tr.footprint_format &&
                    prev.full_w == tr.full_w && prev.full_h == tr.full_h &&
                    prev.bpp == tr.bpp,
                    "Conflicting alias resource_id=" + std::to_string(tr.resource_id) +
                    " between " + prev.role + " and " + tr.role);
        }
    }
}

struct LoadedClip {
    std::string status;
    std::string session_sha256;
    std::string clip_sha256;
    uint32_t create_w = 0, create_h = 0, create_out_w = 0, create_out_h = 0;
    uint32_t create_flags = 0;
    std::vector<LoadedScalar> create_scalars;
    std::vector<LoadedScalar> preset_hints;
    std::vector<LoadedFrame> frames;
};

LoadedClip preload_and_verify_clip(const fs::path& dir, bool allow_incomplete) {
    LoadedClip clip{};
    const JsonVal sess = JsonParser(read_file_text(dir / "session.json")).parse();
    require(sess.at("format").as_str() == "raw_ngx_v1", "Unsupported clip format: " + sess.at("format").as_str());
    require(sess.at("protocol").as_str() == "ngx_dlssd", "Unsupported protocol: " + sess.at("protocol").as_str());
    clip.status = sess.at("status").as_str();
    if (!allow_incomplete) {
        require(clip.status == "complete", "Clip is not complete (status=" + clip.status + "); pass --allow-incomplete to override");
    }
    const auto& cr = sess.at("create");
    clip.create_w = cr.at("width").as_u32();
    clip.create_h = cr.at("height").as_u32();
    clip.create_out_w = cr.at("out_width").as_u32();
    clip.create_out_h = cr.at("out_height").as_u32();
    clip.create_flags = cr.at("create_flags").as_u32();
    if (cr.at("scalars").is_obj()) {
        for (const auto& [k, v] : cr.at("scalars").obj) {
            LoadedScalar sc{};
            sc.key = k;
            sc.present = v.at("present").as_bool();
            if (v.has("u")) { sc.has_u = true; sc.u = v.at("u").as_u32(); }
            if (v.has("i")) { sc.has_i = true; sc.i = v.at("i").as_i32(); }
            clip.create_scalars.push_back(std::move(sc));
        }
    }
    if (cr.at("preset_hints").is_obj()) {
        for (const auto& [k, v] : cr.at("preset_hints").obj) {
            LoadedScalar sc{};
            sc.key = k;
            sc.present = v.at("present").as_bool();
            if (v.has("u")) { sc.has_u = true; sc.u = v.at("u").as_u32(); }
            clip.preset_hints.push_back(std::move(sc));
        }
    }

    const uint32_t nf = sess.at("frames_written").as_u32();
    require(nf > 0, "Clip contains 0 written frames");
    if (sess.has("session_sha256")) {
        clip.session_sha256 = sess.at("session_sha256").as_str();
        std::vector<openrr::rawcap::CanonScalarEntry> ccs, cph;
        for (const auto& s : clip.create_scalars) ccs.push_back({s.key, s.present, s.has_f, s.has_u, s.has_i, s.f, s.u, s.i});
        for (const auto& s : clip.preset_hints) cph.push_back({s.key, s.present, s.has_f, s.has_u, s.has_i, s.f, s.u, s.i});
        const std::string exp_sstr = openrr::rawcap::canonical_session_string(
            clip.create_w, clip.create_h, clip.create_out_w, clip.create_out_h, clip.create_flags,
            std::move(ccs), std::move(cph));
        const std::string got_ssha = sha256_hex(exp_sstr.data(), exp_sstr.size());
        require(got_ssha == clip.session_sha256, "session_sha256 mismatch: expected " + clip.session_sha256 + ", got " + got_ssha);
    }
    if (sess.has("clip_sha256")) clip.clip_sha256 = sess.at("clip_sha256").as_str();

    std::vector<std::string> frame_shas;
    frame_shas.reserve(nf);
    clip.frames.reserve(nf);
    for (uint32_t fi = 0; fi < nf; ++fi) {
        char jname[64];
        std::snprintf(jname, sizeof jname, "frame_%04u.json", fi);
        const JsonVal jf = JsonParser(read_file_text(dir / jname)).parse();
        LoadedFrame fr{};
        fr.clip_frame = jf.at("clip_frame").as_u32();
        require(fr.clip_frame == fi, "Non-contiguous frame index in " + std::string(jname));
        fr.render_w = jf.at("render_width").as_u32();
        fr.render_h = jf.at("render_height").as_u32();
        fr.output_w = jf.at("output_width").as_u32();
        fr.output_h = jf.at("output_height").as_u32();
        fr.reset_original = jf.at("reset_original").as_u32();
        fr.reset_effective = jf.at("reset_effective").as_u32();
        fr.forced_f0_reset = jf.at("forced_f0_reset").as_bool();
        fr.frame_input_sha256 = jf.at("frame_input_sha256").as_str();

        if (jf.at("raw_params").is_obj()) {
            for (const auto& [k, v] : jf.at("raw_params").obj) {
                LoadedScalar sc{};
                sc.key = k;
                sc.present = v.at("present").as_bool();
                if (v.has("f_bits")) { sc.has_f = true; sc.f = parse_hex_float(v.at("f_bits").as_str()); }
                else if (v.has("f") && !v.at("f").is_null()) { sc.has_f = true; sc.f = float(v.at("f").as_double()); }
                if (v.has("u")) { sc.has_u = true; sc.u = v.at("u").as_u32(); }
                if (v.has("i")) { sc.has_i = true; sc.i = v.at("i").as_i32(); }
                fr.scalars.push_back(std::move(sc));
            }
        }
        auto load_mat = [&](const JsonVal& jm, LoadedMatrix& dst) {
            dst.present = jm.at("present").as_bool();
            if (!dst.present) return;
            dst.matched_key = jm.at("matched_key").as_str();
            const auto& bits = jm.at("bits");
            const auto& vals = jm.at("values");
            for (int k = 0; k < 16; ++k) {
                if (bits.is_arr() && bits.arr.size() == 16) dst.vals[k] = parse_hex_float(bits.arr[k].as_str());
                else if (vals.is_arr() && vals.arr.size() == 16) dst.vals[k] = float(vals.arr[k].as_double());
            }
        };
        load_mat(jf.at("world_to_view"), fr.w2v);
        load_mat(jf.at("view_to_clip"), fr.v2c);

        require(jf.at("textures").is_arr(), "frame JSON missing textures array");
        std::map<int, AliasDesc> seen_alias;
        for (const auto& jt : jf.at("textures").arr) {
            LoadedTexture tr{};
            tr.role = jt.at("role").as_str();
            tr.ngx_key = jt.at("ngx_key").as_str();
            tr.presence = jt.at("presence").as_str();
            tr.resource_id = jt.at("resource_id").as_i32(-1);
            tr.is_output = jt.at("is_output").as_bool();
            tr.resource_format = DXGI_FORMAT(jt.at("resource_format").as_u32());
            tr.footprint_format = DXGI_FORMAT(jt.at("footprint_format").as_u32());
            tr.full_w = jt.at("full_width").as_u32();
            tr.full_h = jt.at("full_height").as_u32();
            tr.sub_x = jt.at("subrect_x").as_u32();
            tr.sub_y = jt.at("subrect_y").as_u32();
            tr.width = jt.at("width").as_u32();
            tr.height = jt.at("height").as_u32();
            tr.bpp = jt.at("bpp").as_u32();
            if (!jt.at("file").is_null()) {
                tr.file = jt.at("file").as_str();
                require(is_safe_filename(tr.file), "Unsafe filename in frame JSON: " + tr.file);
                tr.sha256 = jt.at("sha256").as_str();
                tr.bytes = read_file_bytes(dir / tr.file);
                validate_texture_bounds_and_alias(tr, seen_alias);
                const std::string got_sha = sha256_hex(tr.bytes.data(), tr.bytes.size());
                require(got_sha == tr.sha256, "SHA-256 mismatch on " + tr.file);
                if (tr.is_output) {
                    fr.has_live_ref = true;
                    fr.live_ref_fmt = tr.resource_format;
                    fr.live_ref_w = tr.width;
                    fr.live_ref_h = tr.height;
                    fr.live_ref_bytes = tr.bytes;
                }
            } else {
                validate_texture_bounds_and_alias(tr, seen_alias);
            }
            fr.textures.push_back(std::move(tr));
        }

        // Strict order-independent canonical frame_input_sha256 verification via shared serializer.
        std::vector<openrr::rawcap::CanonTexEntry> ctex;
        for (const auto& tr : fr.textures) {
            ctex.push_back({tr.role, tr.ngx_key, tr.presence, tr.resource_id, uint32_t(tr.resource_format),
                            uint32_t(tr.footprint_format), tr.full_w, tr.full_h, tr.sub_x, tr.sub_y,
                            tr.width, tr.height, tr.is_output, tr.sha256});
        }
        std::vector<openrr::rawcap::CanonScalarEntry> csc;
        for (const auto& sc : fr.scalars) {
            csc.push_back({sc.key, sc.present, sc.has_f, sc.has_u, sc.has_i, sc.f, sc.u, sc.i});
        }
        openrr::rawcap::CanonMatrixEntry cw2v{fr.w2v.present, fr.w2v.matched_key, {}};
        openrr::rawcap::CanonMatrixEntry cv2c{fr.v2c.present, fr.v2c.matched_key, {}};
        std::memcpy(cw2v.vals, fr.w2v.vals, sizeof(cw2v.vals));
        std::memcpy(cv2c.vals, fr.v2c.vals, sizeof(cv2c.vals));
        const std::string cstr = openrr::rawcap::canonical_frame_input_string(
            fr.clip_frame, fr.render_w, fr.render_h, fr.output_w, fr.output_h, fr.reset_effective,
            std::move(ctex), std::move(csc), cw2v, cv2c);
        const std::string got_fsha = sha256_hex(cstr.data(), cstr.size());
        require(got_fsha == fr.frame_input_sha256,
                "frame_input_sha256 mismatch on frame " + std::to_string(fi) +
                ": expected " + fr.frame_input_sha256 + ", got " + got_fsha);
        frame_shas.push_back(got_fsha);
        clip.frames.push_back(std::move(fr));
    }
    if (!clip.clip_sha256.empty() && clip.status == "complete") {
        const std::string cstr = openrr::rawcap::canonical_clip_string(clip.session_sha256, frame_shas);
        const std::string got_csha = sha256_hex(cstr.data(), cstr.size());
        require(got_csha == clip.clip_sha256,
                "clip_sha256 mismatch: expected " + clip.clip_sha256 + ", got " + got_csha);
    }
    return clip;
}

// ============================================================================
// NGX Host Adapters (NativeNgxHost & OptiScalerNgxHost)
// ============================================================================

struct NgxHost {
    using PFN_Init_WithProjectID = NVSDK_NGX_Result(RR_NGX_MSABI*)(const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*, ID3D12Device*, const NVSDK_NGX_FeatureCommonInfo*, NVSDK_NGX_Version);
    using PFN_Init_ProjectID = NVSDK_NGX_Result(RR_NGX_MSABI*)(const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
    using PFN_Init_Ext = NVSDK_NGX_Result(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
    using PFN_Init_Pub = NVSDK_NGX_Result(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, ID3D12Device*, const NVSDK_NGX_FeatureCommonInfo*, NVSDK_NGX_Version);
    using PFN_Shutdown1 = NVSDK_NGX_Result(RR_NGX_MSABI*)(ID3D12Device*, unsigned int*);
    using PFN_Shutdown0 = NVSDK_NGX_Result(RR_NGX_MSABI*)();
    using PFN_GetCapParams = NVSDK_NGX_Result(RR_NGX_MSABI*)(NVSDK_NGX_Parameter**);
    using PFN_AllocParams = NVSDK_NGX_Result(RR_NGX_MSABI*)(NVSDK_NGX_Parameter**);
    using PFN_DestroyParams = NVSDK_NGX_Result(RR_NGX_MSABI*)(NVSDK_NGX_Parameter*);
    using PFN_GetScratch = NVSDK_NGX_Result(RR_NGX_MSABI*)(NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, size_t*);
    using PFN_Create = NVSDK_NGX_Result(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PFN_Eval = NVSDK_NGX_Result(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
    using PFN_Release = NVSDK_NGX_Result(RR_NGX_MSABI*)(NVSDK_NGX_Handle*);

    HMODULE mod = nullptr;
    fs::path loader_path;
    bool initialized = false;
    std::string init_branch = "none";
    PFN_Init_WithProjectID init_with_pid = nullptr;
    PFN_Init_ProjectID init_pid = nullptr;
    PFN_Init_Ext init_ext = nullptr;
    PFN_Init_Pub init_pub = nullptr;
    PFN_Shutdown1 shutdown1 = nullptr;
    PFN_Shutdown0 shutdown0 = nullptr;
    PFN_GetCapParams get_cap = nullptr;
    PFN_AllocParams alloc_p = nullptr;
    PFN_DestroyParams destroy_p = nullptr;
    PFN_GetScratch get_scratch = nullptr;
    PFN_Create create = nullptr;
    PFN_Eval eval = nullptr;
    PFN_Release release = nullptr;

    void load(const fs::path& loader) {
        loader_path = fs::absolute(loader);
        mod = LoadLibraryExW(loader_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        require(mod != nullptr, "LoadLibraryExW failed on " + openrr::u8::text(loader_path));
        auto sym = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(mod, name)); };
        init_with_pid = reinterpret_cast<PFN_Init_WithProjectID>(sym("NVSDK_NGX_D3D12_Init_with_ProjectID"));
        init_pid = reinterpret_cast<PFN_Init_ProjectID>(sym("NVSDK_NGX_D3D12_Init_ProjectID"));
        init_ext = reinterpret_cast<PFN_Init_Ext>(sym("NVSDK_NGX_D3D12_Init_Ext"));
        init_pub = reinterpret_cast<PFN_Init_Pub>(sym("NVSDK_NGX_D3D12_Init"));
        shutdown1 = reinterpret_cast<PFN_Shutdown1>(sym("NVSDK_NGX_D3D12_Shutdown1"));
        shutdown0 = reinterpret_cast<PFN_Shutdown0>(sym("NVSDK_NGX_D3D12_Shutdown"));
        get_cap = reinterpret_cast<PFN_GetCapParams>(sym("NVSDK_NGX_D3D12_GetCapabilityParameters"));
        alloc_p = reinterpret_cast<PFN_AllocParams>(sym("NVSDK_NGX_D3D12_AllocateParameters"));
        destroy_p = reinterpret_cast<PFN_DestroyParams>(sym("NVSDK_NGX_D3D12_DestroyParameters"));
        get_scratch = reinterpret_cast<PFN_GetScratch>(sym("NVSDK_NGX_D3D12_GetScratchBufferSize"));
        create = reinterpret_cast<PFN_Create>(sym("NVSDK_NGX_D3D12_CreateFeature"));
        eval = reinterpret_cast<PFN_Eval>(sym("NVSDK_NGX_D3D12_EvaluateFeature"));
        release = reinterpret_cast<PFN_Release>(sym("NVSDK_NGX_D3D12_ReleaseFeature"));
        require((init_with_pid || init_pid || init_ext || init_pub) && (shutdown1 || shutdown0) &&
                (get_cap || alloc_p) && destroy_p && create && eval && release,
                "NGX loader missing required D3D12 exports: " + openrr::u8::text(loader_path));
    }

    NVSDK_NGX_Result init(ID3D12Device* dev, const wchar_t* app_data, const NVSDK_NGX_FeatureCommonInfo* info) {
        NVSDK_NGX_Result r = NVSDK_NGX_Result_Fail;
        if (init_with_pid) {
            init_branch = "NVSDK_NGX_D3D12_Init_with_ProjectID";
            r = init_with_pid("46fc1417-66bd-5517-943a-d1993498b797", NVSDK_NGX_ENGINE_TYPE_CUSTOM,
                              "OtterRR_raw_replay_v1", app_data, dev, info, NVSDK_NGX_Version_API);
        } else if (init_pid) {
            init_branch = "NVSDK_NGX_D3D12_Init_ProjectID";
            r = init_pid("46fc1417-66bd-5517-943a-d1993498b797", NVSDK_NGX_ENGINE_TYPE_CUSTOM,
                         "OtterRR_raw_replay_v1", app_data, dev, NVSDK_NGX_Version_API, info);
        } else if (init_ext) {
            init_branch = "NVSDK_NGX_D3D12_Init_Ext";
            r = init_ext(0x4F545252ull, app_data, dev, NVSDK_NGX_Version_API, info);
        } else if (init_pub) {
            init_branch = "NVSDK_NGX_D3D12_Init";
            r = init_pub(0x4F545252ull, app_data, dev, info, NVSDK_NGX_Version_API);
        }
        initialized = NVSDK_NGX_SUCCEED(r);
        return r;
    }

    struct LoadedModuleInfo {
        std::string name;
        std::string full_path;
        std::string sha256;
    };

    std::vector<LoadedModuleInfo> enumerate_ngx_modules() const {
        std::vector<LoadedModuleInfo> out;
        HMODULE mods[512];
        DWORD needed = 0;
        if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &needed)) return out;
        const DWORD count = std::min<DWORD>(needed / sizeof(HMODULE), 512);
        for (DWORD i = 0; i < count; ++i) {
            wchar_t path[MAX_PATH]{};
            if (!GetModuleFileNameW(mods[i], path, MAX_PATH)) continue;
            const fs::path fp(path);
            const std::string name = openrr::u8::narrow(fp.filename().wstring());
            std::string low = name;
            for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
            std::string full_low = openrr::u8::narrow(fp.wstring());
            for (char& c : full_low) {
                if (c == '/') c = '\\';
                else c = char(std::tolower(static_cast<unsigned char>(c)));
            }
            const bool is_asi = (low.size() >= 4 && low.compare(low.size() - 4, 4, ".asi") == 0);
            const bool in_plugin_dir =
                (full_low.find("\\plugins\\") != std::string::npos ||
                 full_low.find("\\custom\\") != std::string::npos);
            if (is_asi || in_plugin_dir ||
                low.find("otterrr") != std::string::npos || low.find("openrr") != std::string::npos ||
                low.find("nvngx") != std::string::npos || low.find("dlss") != std::string::npos) {
                out.push_back(LoadedModuleInfo{name, openrr::u8::narrow(fp.wstring()), sha256_file_hex(fp)});
            }
        }
        return out;
    }

    std::string detect_loaded_providers() const {
        std::string found;
        for (const auto& m : enumerate_ngx_modules()) {
            std::string low = m.name;
            for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (low == "_nvngx.dll") continue;
            if (!found.empty()) found += ",";
            found += m.name;
        }
        return found.empty() ? "none" : found;
    }

    void shutdown(ID3D12Device* dev) {
        if (!initialized) return;
        if (shutdown1) {
            // Driver-core _nvngx.dll takes (ID3D12Device*, unsigned int* remaining_instances);
            // public 1-arg wrappers (e.g. OptiScaler) ignore caller-saved RDX on x64 MSABI.
            unsigned int remaining_instances = 0;
            shutdown1(dev, &remaining_instances);
        } else if (shutdown0) {
            shutdown0();
        }
        initialized = false;
    }
};

struct VramSample {
    bool ok = false;
    uint64_t local_usage = 0;
    uint64_t local_budget = 0;
    uint64_t nonlocal_usage = 0;
    uint64_t nonlocal_budget = 0;
};

struct DxCtx {
    ComPtr<IDXGIFactory6> fac;
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<IDXGIAdapter3> adapter3;
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> q;
    ComPtr<ID3D12CommandAllocator> ca;
    ComPtr<ID3D12GraphicsCommandList> cl;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12QueryHeap> ts_heap;
    ComPtr<ID3D12Resource> ts_rb;
    HANDLE ev = nullptr;
    uint64_t fence_val = 0;
    uint64_t ts_freq = 1;
    std::string adapter_name;

    ~DxCtx() { if (ev) CloseHandle(ev); }

    void init(const std::string& adapter_filter) {
        check_hr(CreateDXGIFactory1(IID_PPV_ARGS(&fac)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> pick;
        for (UINT i = 0; ; ++i) {
            ComPtr<IDXGIAdapter1> ad;
            if (fac->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 desc{};
            ad->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            const std::string name = openrr::u8::narrow(desc.Description);
            if (adapter_filter.empty()) {
                pick = ad; adapter_name = name; break;
            }
            if (std::to_string(i) == adapter_filter) {
                pick = ad; adapter_name = name; break;
            }
            std::string nl = name, fl = adapter_filter;
            for (char& c : nl) c = char(std::tolower(static_cast<unsigned char>(c)));
            for (char& c : fl) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (nl.find(fl) != std::string::npos) {
                pick = ad; adapter_name = name; break;
            }
        }
        require(pick != nullptr, "No matching D3D12 hardware adapter found");
        adapter = pick;
        adapter.As(&adapter3);
        check_hr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)), "D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check_hr(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), "CreateCommandQueue");
        check_hr(q->GetTimestampFrequency(&ts_freq), "GetTimestampFrequency");
        check_hr(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)), "CreateCommandAllocator");
        check_hr(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl)), "CreateCommandList");
        check_hr(cl->Close(), "cl->Close");
        check_hr(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        D3D12_QUERY_HEAP_DESC qhd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
        check_hr(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&ts_heap)), "CreateQueryHeap");
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = 16; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc = {1, 0}; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        check_hr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&ts_rb)), "CreateQueryReadback");
    }

    void sync() {
        check_hr(cl->Close(), "cl->Close");
        ID3D12CommandList* lists[] = {cl.Get()};
        q->ExecuteCommandLists(1, lists);
        const uint64_t val = ++fence_val;
        check_hr(q->Signal(fence.Get(), val), "q->Signal");
        if (fence->GetCompletedValue() < val) {
            check_hr(fence->SetEventOnCompletion(val, ev), "SetEventOnCompletion");
            require(WaitForSingleObject(ev, 60000) == WAIT_OBJECT_0, "GPU fence wait timed out");
        }
    }

    void sync_idle() {
        check_hr(ca->Reset(), "Idle ca->Reset");
        check_hr(cl->Reset(ca.Get(), nullptr), "Idle cl->Reset");
        sync();
    }

    VramSample query_vram() const {
        VramSample s{};
        if (!adapter3) return s;
        DXGI_QUERY_VIDEO_MEMORY_INFO loc{}, nloc{};
        const HRESULT hr_l = adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &loc);
        const HRESULT hr_n = adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nloc);
        if (SUCCEEDED(hr_l)) {
            s.ok = true;
            s.local_usage = loc.CurrentUsage;
            s.local_budget = loc.Budget;
        }
        if (SUCCEEDED(hr_n)) {
            s.ok = true;
            s.nonlocal_usage = nloc.CurrentUsage;
            s.nonlocal_budget = nloc.Budget;
        }
        return s;
    }
};

struct TexEntry {
    ComPtr<ID3D12Resource> res;
    DXGI_FORMAT backing_fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t w = 0, h = 0;
    D3D12_RESOURCE_STATES cur_state = D3D12_RESOURCE_STATE_COMMON;
};

struct Args {
    std::string capture_dir;
    std::string out_dir;
    std::string host = "native";
    std::string loader;
    std::string dlssd;
    std::string adapter;
    int start_frame = 0;
    int end_frame = -1;
    bool save_all = false;
    std::set<int> save_frames;
    uint32_t post_create_wait_ms = 0;
    bool verify_live_ref = false;
    bool allow_incomplete = false;
    bool force_reset_f0 = false;
    bool self_test = false;
    int warmup_runs = 0;
    int timed_runs = 1;
    bool preload_gpu = false;
    bool drop_exposure = false;
    bool has_override_exposure = false;
    float override_exposure = 1.0f;
    bool has_scale_exposure = false;
    float scale_exposure = 1.0f;
    bool create_match_eval = false;
    bool trace_teardown = false;
    bool skip_driver_shutdown = false;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&]() -> std::string {
            require(i + 1 < argc, "Missing argument for " + k);
            return argv[++i];
        };
        if (k == "--capture-dir") a.capture_dir = need();
        else if (k == "--out") a.out_dir = need();
        else if (k == "--host") a.host = need();
        else if (k == "--loader") a.loader = need();
        else if (k == "--dlssd") a.dlssd = need();
        else if (k == "--adapter") a.adapter = need();
        else if (k == "--post-create-wait-ms") a.post_create_wait_ms = uint32_t(std::strtoul(need().c_str(), nullptr, 10));
        else if (k == "--warmup-runs") a.warmup_runs = std::max(0, std::atoi(need().c_str()));
        else if (k == "--timed-runs") a.timed_runs = std::max(1, std::atoi(need().c_str()));
        else if (k == "--preload-gpu") a.preload_gpu = true;
        else if (k == "--drop-exposure") a.drop_exposure = true;
        else if (k == "--override-exposure") { a.has_override_exposure = true; a.override_exposure = std::strtof(need().c_str(), nullptr); }
        else if (k == "--scale-exposure") { a.has_scale_exposure = true; a.scale_exposure = std::strtof(need().c_str(), nullptr); }
        else if (k == "--create-match-eval") a.create_match_eval = true;
        else if (k == "--trace-teardown") a.trace_teardown = true;
        else if (k == "--skip-driver-shutdown") a.skip_driver_shutdown = true;
        else if (k == "--save-all") a.save_all = true;
        else if (k == "--verify-live-ref") a.verify_live_ref = true;
        else if (k == "--allow-incomplete") a.allow_incomplete = true;
        else if (k == "--force-reset-f0") a.force_reset_f0 = true;
        else if (k == "--self-test") a.self_test = true;
        else if (k == "--frames") {
            const std::string rng = need();
            const size_t colon = rng.find(':');
            require(colon != std::string::npos, "Expected --frames start:end");
            a.start_frame = std::atoi(rng.substr(0, colon).c_str());
            const std::string rhs = rng.substr(colon + 1);
            a.end_frame = rhs.empty() ? -1 : std::atoi(rhs.c_str());
        } else if (k == "--save-frames") {
            std::string list = need();
            std::stringstream ss(list);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) a.save_frames.insert(std::atoi(tok.c_str()));
        } else {
            throw std::runtime_error("Unknown option: " + k);
        }
    }
    return a;
}

int run_self_test() {
    const std::string h = sha256_hex("abc", 3);
    require(h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 self-test failed");
    const JsonVal j = JsonParser("{\"a\":1,\"b\":[true,null,\"hi\"]}").parse();
    require(j.at("a").as_u32() == 1 && j.at("b").arr.size() == 3 && j.at("b").arr[0].as_bool(), "JSON self-test failed");
    require(std::fabs(fp16_to_f32(0x3C00u) - 1.0f) < 1e-6f, "fp16 decode self-test failed");
    require(std::fabs(f11_to_f32(0x3C0u) - 1.0f) < 1e-6f, "f11 decode self-test failed");
    require(std::fabs(f10_to_f32(0x1E0u) - 1.0f) < 1e-6f, "f10 decode self-test failed");
    // Verify canonical frame hash order-independence & tamper detection (including ngx_key, output meta & reset_effective)
    const std::string c1 = openrr::rawcap::canonical_frame_input_string(
        0, 64, 48, 96, 64, 1u,
        {{"depth", "Depth", "present", 1, 45, 46, 64, 48, 2, 1, 32, 24, false, "aa"},
         {"color", "Color", "present", 0, 10, 10, 64, 48, 0, 0, 32, 24, false, "bb"},
         {"output", "Output", "present", 2, 10, 10, 96, 64, 0, 0, 96, 64, true, "ignored_ref"}},
        {{"Reset", true, false, true, false, 0.0f, 0u, 0},
         {"Jitter.Offset.X", true, true, false, false, 0.25f, 0u, 0}},
        {}, {});
    const std::string c2 = openrr::rawcap::canonical_frame_input_string(
        0, 64, 48, 96, 64, 1u,
        {{"output", "Output", "present", 2, 10, 10, 96, 64, 0, 0, 96, 64, true, "different_ref"},
         {"color", "Color", "present", 0, 10, 10, 64, 48, 0, 0, 32, 24, false, "bb"},
         {"depth", "Depth", "present", 1, 45, 46, 64, 48, 2, 1, 32, 24, false, "aa"}},
        {{"Jitter.Offset.X", true, true, false, false, 0.25f, 0u, 0},
         {"Reset", true, false, true, false, 0.0f, 0u, 0}},
        {}, {});
    require(sha256_hex(c1.data(), c1.size()) == sha256_hex(c2.data(), c2.size()), "Canonical hash order/ref-exclusion check failed");
    const std::string c3 = openrr::rawcap::canonical_frame_input_string(
        0, 64, 48, 96, 64, 0u,
        {{"color", "Color", "present", 0, 10, 10, 64, 48, 0, 0, 32, 24, false, "bb"}},
        {}, {}, {});
    require(sha256_hex(c1.data(), c1.size()) != sha256_hex(c3.data(), c3.size()), "Canonical hash tamper check failed");
    // Verify preload subrect bounds, missing-file input, and by-value alias conflict rejection
    {
        LoadedTexture bad{};
        bad.role = "color"; bad.presence = "present"; bad.resource_id = 0; bad.full_w = 16; bad.full_h = 16;
        bad.sub_x = 12; bad.width = 8; bad.height = 4; bad.bpp = 8; bad.file = "f.bin"; bad.bytes.resize(8 * 4 * 8);
        std::map<int, AliasDesc> alias;
        bool rejected = false;
        try { validate_texture_bounds_and_alias(bad, alias); } catch (...) { rejected = true; }
        require(rejected, "Bounds validator failed to reject sub_x + width > full_w");

        LoadedTexture nofile{};
        nofile.role = "color"; nofile.presence = "present"; nofile.resource_id = 0;
        nofile.full_w = 8; nofile.full_h = 8; nofile.width = 8; nofile.height = 8; nofile.bpp = 4;
        rejected = false;
        try { validate_texture_bounds_and_alias(nofile, alias); } catch (...) { rejected = true; }
        require(rejected, "Bounds validator failed to reject present input without payload file");

        LoadedTexture a1{}, a2{};
        a1.role = "normals"; a1.presence = "present"; a1.resource_id = 5; a1.resource_format = DXGI_FORMAT_R8G8B8A8_UNORM;
        a1.full_w = 8; a1.full_h = 8; a1.width = 8; a1.height = 8; a1.bpp = 4; a1.file = "a.bin"; a1.bytes.resize(8 * 8 * 4);
        a2 = a1; a2.role = "roughness"; a2.full_w = 16;
        validate_texture_bounds_and_alias(a1, alias);
        rejected = false;
        try { validate_texture_bounds_and_alias(a2, alias); } catch (...) { rejected = true; }
        require(rejected, "Alias validator failed to reject conflicting resource_id dimensions");
    }
    // Verify NaN MSE fails closed (never reports 999 dB)
    {
        bool rejected = false;
        try {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            compute_ref_metrics({nan, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, 1);
        } catch (...) { rejected = true; }
        require(rejected, "NaN metric check failed to reject non-finite pixel");
    }
    std::printf("[PASS] ngx_raw_replay self-test ok\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    SetUnhandledExceptionFilter(replay_seh_filter);
    try {
        g_phase = "parse_args";
        const Args args = parse_args(argc, argv);
        if (args.self_test) return run_self_test();
        require(!args.capture_dir.empty() && !args.out_dir.empty() && !args.loader.empty(),
                "Usage: ngx_raw_replay.exe --capture-dir <dir> --out <dir> --host <native|optiscaler> --loader <dll> [--dlssd <dll>] [--adapter <idx|name>] [--save-all|--save-frames 0,15] [--verify-live-ref] [--post-create-wait-ms ms] [--warmup-runs N] [--timed-runs N] [--preload-gpu]");
        require(args.host == "native" || args.host == "optiscaler", "--host must be 'native' or 'optiscaler'");

        const fs::path cap_dir = openrr::u8::path(args.capture_dir);
        const fs::path out_dir = openrr::u8::path(args.out_dir);
        fs::create_directories(out_dir);

        // Preload & verify ALL frames in RAM BEFORE GPU loop (zero disk I/O between frames -> no 250ms stale reset).
        std::printf("[replay] preloading clip: %s\n", args.capture_dir.c_str());
        const LoadedClip clip = preload_and_verify_clip(cap_dir, args.allow_incomplete);
        const int f0 = std::max(0, args.start_frame);
        const int f1 = (args.end_frame < 0) ? int(clip.frames.size()) : std::min(int(clip.frames.size()), args.end_frame);
        require(f0 < f1, "Empty frame range");

        DxCtx dx;
        dx.init(args.adapter);
        const VramSample vram_before_ngx = dx.query_vram();
        NgxHost ngx;
        ngx.load(openrr::u8::path(args.loader));

        std::vector<const wchar_t*> search_paths;
        std::wstring dlssd_dir_w;
        std::string expected_dlssd_sha;
        if (!args.dlssd.empty()) {
            const fs::path dlssd_abs = fs::absolute(openrr::u8::path(args.dlssd));
            expected_dlssd_sha = sha256_file_hex(dlssd_abs);
            require(!expected_dlssd_sha.empty(), "Cannot read --dlssd file: " + args.dlssd);
            dlssd_dir_w = dlssd_abs.parent_path().wstring();
            search_paths.push_back(dlssd_dir_w.c_str());
        }
        g_phase = "ngx_init";
        NVSDK_NGX_FeatureCommonInfo info{};
        if (!search_paths.empty()) {
            info.PathListInfo.Path = search_paths.data();
            info.PathListInfo.Length = static_cast<unsigned int>(search_paths.size());
        }
        const std::wstring app_data_w = out_dir.wstring();
        const NVSDK_NGX_Result ir = ngx.init(dx.dev.Get(), app_data_w.c_str(), &info);
        require(NVSDK_NGX_SUCCEED(ir), "NGX Init failed: " + std::to_string(uint32_t(ir)));
        const VramSample vram_after_ngx_init = dx.query_vram();

        g_phase = "ngx_params";
        NVSDK_NGX_Parameter* create_params = nullptr;
        NVSDK_NGX_Result pr = ngx.alloc_p ? ngx.alloc_p(&create_params) : ngx.get_cap(&create_params);
        require(NVSDK_NGX_SUCCEED(pr) && create_params != nullptr, "NGX GetParams failed");
        NVSDK_NGX_Parameter* eval_params = nullptr;
        if (ngx.alloc_p && NVSDK_NGX_SUCCEED(ngx.alloc_p(&eval_params)) && eval_params) {
            // Dedicated eval param block reset every frame prevents optional scalar/matrix/texture leaks.
        } else {
            eval_params = create_params;
        }

        const uint32_t eff_create_w = args.create_match_eval ? clip.frames[f0].render_w : clip.create_w;
        const uint32_t eff_create_h = args.create_match_eval ? clip.frames[f0].render_h : clip.create_h;
        create_params->Set(NVSDK_NGX_Parameter_Width, eff_create_w);
        create_params->Set(NVSDK_NGX_Parameter_Height, eff_create_h);
        create_params->Set(NVSDK_NGX_Parameter_OutWidth, clip.create_out_w);
        create_params->Set(NVSDK_NGX_Parameter_OutHeight, clip.create_out_h);
        create_params->Set(NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, int(clip.create_flags));
        for (const auto& sc : clip.create_scalars) {
            if (!sc.present) continue;
            if (args.create_match_eval && (sc.key == "Width" || sc.key == "Height")) continue;
            if (sc.has_i) create_params->Set(sc.key.c_str(), int(sc.i));
            else if (sc.has_u) create_params->Set(sc.key.c_str(), static_cast<unsigned int>(sc.u));
        }
        for (const auto& sc : clip.preset_hints) {
            if (sc.present && sc.has_u) create_params->Set(sc.key.c_str(), static_cast<unsigned int>(sc.u));
        }

        g_phase = "ngx_create";
        check_hr(dx.ca->Reset(), "Create ca->Reset");
        check_hr(dx.cl->Reset(dx.ca.Get(), nullptr), "Create cl->Reset");
        NVSDK_NGX_Handle* handle = nullptr;
        const NVSDK_NGX_Result cr = ngx.create(dx.cl.Get(), NVSDK_NGX_Feature_RayReconstruction, create_params, &handle);
        require(NVSDK_NGX_SUCCEED(cr) && handle != nullptr, "NGX CreateFeature(RR) failed: " + std::to_string(uint32_t(cr)));
        dx.sync();
        if (args.post_create_wait_ms > 0) Sleep(args.post_create_wait_ms);
        const VramSample vram_after_create = dx.query_vram();

        const auto loaded_mods = ngx.enumerate_ngx_modules();
        const std::string loaded_providers = ngx.detect_loaded_providers();
        if (!expected_dlssd_sha.empty() && args.host == "native") {
            bool matched_dlssd = false;
            for (const auto& m : loaded_mods) {
                std::string low = m.name;
                for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (low == "nvngx_dlssd.dll") {
                    require(m.sha256 == expected_dlssd_sha,
                            "Loaded nvngx_dlssd.dll SHA-256 mismatch! path=" + m.full_path +
                            " got=" + m.sha256 + " expected=" + expected_dlssd_sha);
                    matched_dlssd = true;
                }
            }
            require(matched_dlssd, "Expected bundled nvngx_dlssd.dll to be loaded, but it was not found in process modules");
        }
        std::printf("[replay] host=%s init=%s adapter='%s' providers='%s' create=%ux%u->%ux%u frames=%d..%d warmup=%d timed=%d preload=%d\n",
                    args.host.c_str(), ngx.init_branch.c_str(), dx.adapter_name.c_str(), loaded_providers.c_str(),
                    eff_create_w, eff_create_h, clip.create_out_w, clip.create_out_h, f0, f1 - 1,
                    args.warmup_runs, args.timed_runs, int(args.preload_gpu));

        struct DeferredOutput {
            int frame_idx = 0;
            bool want_save = false;
            bool want_ver = false;
            DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
            uint32_t w = 0, h = 0, bpp = 0;
            std::vector<uint8_t> raw_cropped;
        };
        std::vector<DeferredOutput> deferred_outputs;
        deferred_outputs.reserve(size_t(f1 - f0));

        std::unordered_map<std::string, TexEntry> tex_cache;
        std::vector<std::string> format_adaptations;
        std::vector<double> gpu_ms_list;
        std::vector<double> eval_gap_list;
        bool saw_nonzero_output = false;
        bool has_prev_eval_ts = false;
        std::chrono::steady_clock::time_point prev_eval_ts{};
        double max_eval_gap_ms = 0.0;

        ComPtr<ID3D12Resource> out_rb;
        uint64_t out_rb_sz = 0;

        struct PreloadedFrame {
            std::map<std::string, ID3D12Resource*> role_res;
            std::vector<std::pair<std::string, uint32_t>> subrect_binds;
            ComPtr<ID3D12Resource> frame_output_res;
            DXGI_FORMAT out_rec_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
            uint32_t out_sub_x = 0, out_sub_y = 0, out_w = 0, out_h = 0, out_bpp = 8;
        };

        auto build_frame_bindings = [&](int fi, bool per_frame_vram_key,
                                        std::vector<ComPtr<ID3D12Resource>>& frame_uploads,
                                        PreloadedFrame& pf) {
            const LoadedFrame& fr = clip.frames[fi];
            pf.role_res.clear();
            pf.subrect_binds.clear();
            pf.frame_output_res.Reset();
            pf.out_rec_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
            pf.out_sub_x = 0; pf.out_sub_y = 0;
            pf.out_w = fr.output_w; pf.out_h = fr.output_h; pf.out_bpp = 8;

            struct UploadBatch {
                TexEntry* entry = nullptr;
                std::vector<uint8_t> staged;
                uint32_t full_w = 0, full_h = 0, bpp = 0;
            };
            std::map<std::string, UploadBatch> batches;

            for (const auto& tr : fr.textures) {
                if (tr.presence != "present") continue;
                if (args.drop_exposure && tr.role == "exposure") continue;
                bool adapted = false;
                DXGI_FORMAT backing_fmt = replay_backing_format(tr.resource_format, adapted);
                if (adapted) {
                    const std::string note = tr.role + ":" + std::to_string(uint32_t(tr.resource_format)) + "->" + std::to_string(uint32_t(backing_fmt));
                    if (std::find(format_adaptations.begin(), format_adaptations.end(), note) == format_adaptations.end())
                        format_adaptations.push_back(note);
                }
                const std::string cache_key =
                    (tr.is_output ? "OUT_" : ((per_frame_vram_key ? ("F" + std::to_string(fi) + "_") : std::string()) + "R" + std::to_string(tr.resource_id) + "_")) +
                    std::to_string(uint32_t(backing_fmt)) + "_" +
                    std::to_string(tr.full_w) + "x" + std::to_string(tr.full_h);
                auto& te = tex_cache[cache_key];
                if (!te.res) {
                    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                    D3D12_RESOURCE_DESC rd{};
                    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                    rd.Width = tr.full_w;
                    rd.Height = tr.full_h;
                    rd.DepthOrArraySize = 1;
                    rd.MipLevels = 1;
                    rd.Format = backing_fmt;
                    rd.SampleDesc = {1, 0};
                    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
                    rd.Flags = tr.is_output ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
                    te.backing_fmt = backing_fmt;
                    te.w = tr.full_w;
                    te.h = tr.full_h;
                    te.cur_state = tr.is_output ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COMMON;
                    check_hr(dx.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, te.cur_state, nullptr, IID_PPV_ARGS(&te.res)),
                             "CreateReplayTexture");
                }
                pf.role_res[tr.ngx_key] = te.res.Get();
                const auto sk = openrr::rawcap::lookup_subrect_keys(tr.role);
                if (sk.x_key && sk.y_key) {
                    pf.subrect_binds.emplace_back(sk.x_key, tr.sub_x);
                    pf.subrect_binds.emplace_back(sk.y_key, tr.sub_y);
                }
                if (tr.is_output) {
                    pf.frame_output_res = te.res;
                    pf.out_rec_fmt = tr.resource_format;
                    pf.out_sub_x = tr.sub_x;
                    pf.out_sub_y = tr.sub_y;
                    pf.out_w = tr.width;
                    pf.out_h = tr.height;
                    pf.out_bpp = tr.bpp;
                    continue;
                }
                auto& ub = batches[cache_key];
                if (!ub.entry) {
                    ub.entry = &te;
                    ub.full_w = tr.full_w;
                    ub.full_h = tr.full_h;
                    ub.bpp = tr.bpp;
                    ub.staged.assign(size_t(tr.full_w) * size_t(tr.full_h) * size_t(tr.bpp), 0u);
                }
                const uint64_t row_dst = uint64_t(tr.full_w) * uint64_t(tr.bpp);
                const uint64_t row_src = uint64_t(tr.width) * uint64_t(tr.bpp);
                const uint64_t x_off = uint64_t(tr.sub_x) * uint64_t(tr.bpp);
                for (uint32_t y = 0; y < tr.height; ++y) {
                    std::memcpy(ub.staged.data() + uint64_t(tr.sub_y + y) * row_dst + x_off,
                                tr.bytes.data() + uint64_t(y) * row_src, size_t(row_src));
                }
                if (tr.role == "exposure" && tr.width == 1 && tr.height == 1 && tr.bpp == 4 &&
                    (args.has_override_exposure || args.has_scale_exposure)) {
                    float ev = 1.0f;
                    std::memcpy(&ev, ub.staged.data(), 4);
                    if (args.has_override_exposure) ev = args.override_exposure;
                    else if (args.has_scale_exposure) ev *= args.scale_exposure;
                    std::memcpy(ub.staged.data(), &ev, 4);
                }
            }

            for (auto& [k, ub] : batches) {
                auto& te = *ub.entry;
                D3D12_RESOURCE_DESC fp_desc = te.res->GetDesc();
                fp_desc.Alignment = 0;
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
                UINT num_rows = 0;
                UINT64 row_bytes = 0, total_bytes = 0;
                dx.dev->GetCopyableFootprints(&fp_desc, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
                const uint64_t packed_row = uint64_t(ub.full_w) * uint64_t(ub.bpp);
                require(total_bytes > 0 && total_bytes != UINT64_MAX && row_bytes >= packed_row && num_rows >= ub.full_h,
                        "GetCopyableFootprints invalid for upload " + k);

                D3D12_HEAP_PROPERTIES uhp{D3D12_HEAP_TYPE_UPLOAD};
                D3D12_RESOURCE_DESC urd{};
                urd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                urd.Width = align_up(total_bytes, 65536ull);
                urd.Height = 1; urd.DepthOrArraySize = 1; urd.MipLevels = 1;
                urd.SampleDesc = {1, 0}; urd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                ComPtr<ID3D12Resource> up;
                check_hr(dx.dev->CreateCommittedResource(&uhp, D3D12_HEAP_FLAG_NONE, &urd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up)), "CreateUploadBuf");
                uint8_t* um = nullptr;
                check_hr(up->Map(0, nullptr, reinterpret_cast<void**>(&um)), "UploadMap");
                for (uint32_t y = 0; y < ub.full_h; ++y) {
                    std::memcpy(um + fp.Offset + uint64_t(y) * fp.Footprint.RowPitch,
                                ub.staged.data() + uint64_t(y) * packed_row, size_t(packed_row));
                }
                up->Unmap(0, nullptr);
                frame_uploads.push_back(up);

                if (te.cur_state != D3D12_RESOURCE_STATE_COPY_DEST) {
                    D3D12_RESOURCE_BARRIER b{};
                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    b.Transition = {te.res.Get(), 0u, te.cur_state, D3D12_RESOURCE_STATE_COPY_DEST};
                    dx.cl->ResourceBarrier(1, &b);
                }
                D3D12_TEXTURE_COPY_LOCATION dst{te.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
                D3D12_TEXTURE_COPY_LOCATION src{up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = fp;
                dx.cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                D3D12_RESOURCE_BARRIER b2{};
                b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b2.Transition = {te.res.Get(), 0u, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
                dx.cl->ResourceBarrier(1, &b2);
                te.cur_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            }
        };

        std::vector<PreloadedFrame> preloaded;
        if (args.preload_gpu) {
            g_phase = "preload_gpu";
            preloaded.resize(size_t(f1 - f0));
            std::printf("[replay] preloading %d frames into GPU VRAM...\n", f1 - f0);
            for (int fi = f0; fi < f1; ++fi) {
                check_hr(dx.ca->Reset(), "Preload ca->Reset");
                check_hr(dx.cl->Reset(dx.ca.Get(), nullptr), "Preload cl->Reset");
                std::vector<ComPtr<ID3D12Resource>> frame_uploads;
                build_frame_bindings(fi, /*per_frame_vram_key=*/true, frame_uploads, preloaded[size_t(fi - f0)]);
                dx.sync();
            }
            std::printf("[replay] GPU preload done (%zu textures resident)\n", tex_cache.size());
        }
        const VramSample vram_after_preload = args.preload_gpu ? dx.query_vram() : vram_after_create;
        VramSample vram_after_first_eval{};
        VramSample vram_after_warmup{};
        VramSample vram_after_eval{};
        bool have_first_eval_vram = false;
        bool have_warmup_vram = false;

        g_phase = "eval_loop";
        const int total_passes = args.warmup_runs + args.timed_runs;
        for (int pass = 0; pass < total_passes; ++pass) {
            const bool is_timed_pass = (pass >= args.warmup_runs);
            const bool is_last_pass = (pass == total_passes - 1);
            if (pass == args.warmup_runs) {
                has_prev_eval_ts = false;
                gpu_ms_list.clear();
                eval_gap_list.clear();
                max_eval_gap_ms = 0.0;
            }
            for (int fi = f0; fi < f1; ++fi) {
            const LoadedFrame& fr = clip.frames[fi];
            check_hr(dx.ca->Reset(), "Eval ca->Reset");
            check_hr(dx.cl->Reset(dx.ca.Get(), nullptr), "Eval cl->Reset");

            // Reset eval parameters every frame so missing optional scalars/matrices/textures never leak.
            eval_params->Reset();

            std::vector<ComPtr<ID3D12Resource>> frame_uploads;
            PreloadedFrame live_pf;
            if (!args.preload_gpu) {
                build_frame_bindings(fi, /*per_frame_vram_key=*/false, frame_uploads, live_pf);
            }
            const PreloadedFrame& pf = args.preload_gpu ? preloaded[size_t(fi - f0)] : live_pf;
            const auto& role_res = pf.role_res;
            const auto& subrect_binds = pf.subrect_binds;
            const ComPtr<ID3D12Resource>& frame_output_res = pf.frame_output_res;
            const DXGI_FORMAT out_rec_fmt = pf.out_rec_fmt;
            const uint32_t out_sub_x = pf.out_sub_x, out_sub_y = pf.out_sub_y;
            const uint32_t out_w = pf.out_w, out_h = pf.out_h, out_bpp = pf.out_bpp;

            // Bind parameters cleanly (textures + scalars + explicit per-texture subrect bases + matrices)
            for (const auto& [k, res] : role_res) eval_params->Set(k.c_str(), res);
            for (const auto& sc : fr.scalars) {
                if (!sc.present) continue;
                if (std::strcmp(sc.key.c_str(), NVSDK_NGX_Parameter_Reset) == 0) continue;
                if (sc.has_f) eval_params->Set(sc.key.c_str(), sc.f);
                if (sc.has_u) eval_params->Set(sc.key.c_str(), static_cast<unsigned int>(sc.u));
                if (sc.has_i) eval_params->Set(sc.key.c_str(), int(sc.i));
            }
            for (const auto& [sk, sv] : subrect_binds) eval_params->Set(sk.c_str(), static_cast<unsigned int>(sv));
            const int eff_reset = (fi == f0 && args.force_reset_f0) ? 1 : int(fr.reset_effective);
            eval_params->Set(NVSDK_NGX_Parameter_Reset, eff_reset);
            if (fr.w2v.present) eval_params->Set(fr.w2v.matched_key.c_str(), const_cast<float*>(fr.w2v.vals));
            if (fr.v2c.present) eval_params->Set(fr.v2c.matched_key.c_str(), const_cast<float*>(fr.v2c.vals));

            const auto eval_now = std::chrono::steady_clock::now();
            if (has_prev_eval_ts && is_timed_pass) {
                const double gap = std::chrono::duration<double, std::milli>(eval_now - prev_eval_ts).count();
                eval_gap_list.push_back(gap);
                if (gap > max_eval_gap_ms) max_eval_gap_ms = gap;
            }
            prev_eval_ts = eval_now;
            has_prev_eval_ts = true;

            dx.cl->EndQuery(dx.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            const NVSDK_NGX_Result er = ngx.eval(dx.cl.Get(), handle, eval_params, nullptr);
            require(NVSDK_NGX_SUCCEED(er), "EvaluateFeature failed on frame " + std::to_string(fi) + ": " + std::to_string(uint32_t(er)));
            dx.cl->EndQuery(dx.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            dx.cl->ResolveQueryData(dx.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, dx.ts_rb.Get(), 0);

            const bool want_save = is_last_pass && (args.save_all || args.save_frames.count(fi) != 0);
            const bool want_ver = is_last_pass && args.verify_live_ref && fr.has_live_ref;
            const bool want_readback = is_last_pass && (want_save || want_ver || fi == f1 - 1);
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT out_fp{};
            UINT out_nr = 0;
            UINT64 out_row_bytes = 0, out_total = 0;
            if (frame_output_res && want_readback) {
                D3D12_RESOURCE_DESC od = frame_output_res->GetDesc();
                od.Alignment = 0;
                dx.dev->GetCopyableFootprints(&od, 0, 1, 0, &out_fp, &out_nr, &out_row_bytes, &out_total);
                require(out_total > 0 && out_total != UINT64_MAX && out_row_bytes > 0 &&
                        out_nr >= out_sub_y + out_h &&
                        out_row_bytes >= uint64_t(out_sub_x + out_w) * uint64_t(out_bpp) &&
                        out_fp.Footprint.RowPitch >= out_row_bytes,
                        "Output GetCopyableFootprints inconsistent with recorded subrect/bpp");
                if (!out_rb || out_rb_sz < out_total) {
                    out_rb.Reset();
                    out_rb_sz = align_up(out_total, 65536ull);
                    D3D12_HEAP_PROPERTIES rhp{D3D12_HEAP_TYPE_READBACK};
                    D3D12_RESOURCE_DESC rrd{};
                    rrd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                    rrd.Width = out_rb_sz; rrd.Height = 1; rrd.DepthOrArraySize = 1; rrd.MipLevels = 1;
                    rrd.SampleDesc = {1, 0}; rrd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                    check_hr(dx.dev->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &rrd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&out_rb)), "CreateOutReadback");
                }
                D3D12_RESOURCE_BARRIER b1{};
                b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b1.Transition = {frame_output_res.Get(), 0u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
                dx.cl->ResourceBarrier(1, &b1);
                D3D12_TEXTURE_COPY_LOCATION dloc{out_rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                dloc.PlacedFootprint = out_fp;
                D3D12_TEXTURE_COPY_LOCATION sloc{frame_output_res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
                dx.cl->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
                D3D12_RESOURCE_BARRIER b2{};
                b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b2.Transition = {frame_output_res.Get(), 0u, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
                dx.cl->ResourceBarrier(1, &b2);
            }

            dx.sync();
            if (!have_first_eval_vram && pass == 0 && fi == f0) {
                vram_after_first_eval = dx.query_vram();
                have_first_eval_vram = true;
            }
            if (!have_warmup_vram && args.warmup_runs > 0 && pass == args.warmup_runs - 1 && fi == f1 - 1) {
                vram_after_warmup = dx.query_vram();
                have_warmup_vram = true;
            }

            if (is_timed_pass) {
                uint64_t* ts = nullptr;
                check_hr(dx.ts_rb->Map(0, nullptr, reinterpret_cast<void**>(&ts)), "MapTS");
                const uint64_t t0 = ts[0], t1 = ts[1];
                dx.ts_rb->Unmap(0, nullptr);
                require(t1 > t0, "Invalid non-monotonic GPU timestamp on frame " + std::to_string(fi));
                const double gpu_ms = double(t1 - t0) * 1000.0 / double(dx.ts_freq);
                gpu_ms_list.push_back(gpu_ms);
            }

            // Only fast in-memory crop during the GPU loop (no disk I/O or PSNR math -> avoids >250ms stale reset).
            if (frame_output_res && want_readback) {
                uint8_t* om = nullptr;
                check_hr(out_rb->Map(0, nullptr, reinterpret_cast<void**>(&om)), "MapOut");
                DeferredOutput d{};
                d.frame_idx = fi;
                d.want_save = want_save;
                d.want_ver = want_ver;
                d.fmt = out_rec_fmt;
                d.w = out_w;
                d.h = out_h;
                d.bpp = out_bpp;
                const uint64_t packed_row = uint64_t(out_w) * uint64_t(out_bpp);
                const uint64_t x_off = uint64_t(out_sub_x) * uint64_t(out_bpp);
                d.raw_cropped.resize(size_t(packed_row) * size_t(out_h));
                for (uint32_t y = 0; y < out_h; ++y) {
                    std::memcpy(d.raw_cropped.data() + uint64_t(y) * packed_row,
                                om + out_fp.Offset + uint64_t(out_sub_y + y) * out_fp.Footprint.RowPitch + x_off,
                                size_t(packed_row));
                }
                out_rb->Unmap(0, nullptr);
                deferred_outputs.push_back(std::move(d));
            }
            }
        }
        vram_after_eval = dx.query_vram();
        if (!have_warmup_vram) vram_after_warmup = vram_after_first_eval;

        // Post-loop: write outputs and run verification outside the temporal GPU loop.
        g_phase = "post_write";
        std::ostringstream ver_ss;
        ver_ss << "[";
        bool ver_first = true;
        int verified_count = 0;
        std::map<std::string, std::string> output_shas;
        uint64_t total_nonfinite_rgb = 0;
        for (const auto& d : deferred_outputs) {
            if (!saw_nonzero_output) {
                for (uint8_t b : d.raw_cropped) {
                    if (b != 0) { saw_nonzero_output = true; break; }
                }
            }
            std::vector<float> out_f;
            const bool decoded = decode_to_rgba_f32(d.raw_cropped, d.fmt, d.w, d.h, out_f);
            if (decoded) {
                for (size_t i = 0; i + 3 < out_f.size(); i += 4) {
                    if (!std::isfinite(out_f[i]) || !std::isfinite(out_f[i + 1]) || !std::isfinite(out_f[i + 2]))
                        ++total_nonfinite_rgb;
                }
            }
            if (d.want_save) {
                char oname[64];
                std::snprintf(oname, sizeof oname, "f%03d.rgba16f", d.frame_idx);
                if (d.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                    write_file_bytes(out_dir / oname, d.raw_cropped.data(), d.raw_cropped.size());
                    output_shas[oname] = sha256_hex(d.raw_cropped.data(), d.raw_cropped.size());
                } else {
                    require(decoded, "Cannot convert output format " + std::to_string(uint32_t(d.fmt)) + " to RGBA16F");
                    std::vector<uint16_t> fp16(out_f.size());
                    for (size_t i = 0; i < out_f.size(); ++i) fp16[i] = f32_to_fp16(out_f[i]);
                    write_file_bytes(out_dir / oname, fp16.data(), fp16.size() * sizeof(uint16_t));
                    output_shas[oname] = sha256_hex(fp16.data(), fp16.size() * sizeof(uint16_t));
                }
            }
            const LoadedFrame& fr = clip.frames[d.frame_idx];
            if (d.want_ver && fr.live_ref_w == d.w && fr.live_ref_h == d.h) {
                std::vector<float> ref_f;
                require(decoded && decode_to_rgba_f32(fr.live_ref_bytes, fr.live_ref_fmt, d.w, d.h, ref_f),
                        "Cannot decode output or live reference for frame " + std::to_string(d.frame_idx));
                const RefMetrics m = compute_ref_metrics(out_f, ref_f, size_t(d.w) * size_t(d.h));
                std::printf("[verify] f%03d psnr01=%.2f dB psnrR=%.2f dB max_abs=%.6f exact=%.2f%%\n",
                            d.frame_idx, m.psnr01_db, m.psnrR_db, m.max_abs, m.exact_pct);
                if (!ver_first) ver_ss << ",";
                ver_first = false;
                ver_ss << "{\"frame\":" << d.frame_idx << ",\"psnr01_db\":" << m.psnr01_db
                       << ",\"psnrR_db\":" << m.psnrR_db << ",\"max_abs_diff\":" << m.max_abs
                       << ",\"exact_pct\":" << m.exact_pct << "}";
                ++verified_count;
            }
        }
        ver_ss << "]";
        const std::string verify_json = ver_ss.str();

        std::vector<double> sorted_ms = gpu_ms_list;
        std::sort(sorted_ms.begin(), sorted_ms.end());
        double med_ms = 0.0;
        if (!sorted_ms.empty()) {
            const size_t n = sorted_ms.size();
            med_ms = (n & 1u) ? sorted_ms[n / 2] : 0.5 * (sorted_ms[n / 2 - 1] + sorted_ms[n / 2]);
        }
        const double mean_ms = gpu_ms_list.empty() ? 0.0 : (std::accumulate(gpu_ms_list.begin(), gpu_ms_list.end(), 0.0) / double(gpu_ms_list.size()));
        const double p95_ms = sorted_ms.empty() ? 0.0 : sorted_ms[std::min(sorted_ms.size() - 1, size_t(std::ceil(0.95 * double(sorted_ms.size()))) - 1)];
        const double min_ms = sorted_ms.empty() ? 0.0 : sorted_ms.front();
        const double max_ms = sorted_ms.empty() ? 0.0 : sorted_ms.back();
        double var_ms = 0.0;
        if (gpu_ms_list.size() > 1 && mean_ms > 0.0) {
            for (double v : gpu_ms_list) var_ms += (v - mean_ms) * (v - mean_ms);
            var_ms /= double(gpu_ms_list.size());
        }
        const double cv_pct = (mean_ms > 0.0) ? (100.0 * std::sqrt(var_ms) / mean_ms) : 0.0;

        const bool stale_reset_risk = (max_eval_gap_ms > 250.0);
        if (stale_reset_risk) {
            std::fprintf(stderr, "WARN: max inter-frame Evaluate gap %.1f ms > 250 ms (stale-history reset may have fired; not valid for strict temporal comparison)\n",
                         max_eval_gap_ms);
        }

        auto trace = [&](const char* step) {
            g_phase = step;
            if (args.trace_teardown) std::fprintf(stderr, "[teardown] %s\n", step);
        };
        trace("ngx_release");
        ngx.release(handle);
        if (ngx.destroy_p) {
            if (eval_params && eval_params != create_params) {
                trace("ngx_destroy_eval_params");
                ngx.destroy_p(eval_params);
            }
            if (create_params) {
                trace("ngx_destroy_create_params");
                ngx.destroy_p(create_params);
            }
        }
        dx.sync_idle();
        Sleep(20);
        const VramSample vram_after_release = dx.query_vram();

        static constexpr double kMiB = 1048576.0;
        auto to_mib = [](uint64_t b) -> double { return double(b) / kMiB; };
        auto delta_mib = [](uint64_t hi, uint64_t lo) -> double { return (hi > lo) ? double(hi - lo) / kMiB : 0.0; };
        const uint64_t peak_eval_local = std::max({vram_after_first_eval.local_usage, vram_after_warmup.local_usage, vram_after_eval.local_usage});
        const uint64_t peak_eval_nonlocal = std::max({vram_after_first_eval.nonlocal_usage, vram_after_warmup.nonlocal_usage, vram_after_eval.nonlocal_usage});
        const uint64_t out_rb_bytes = out_rb_sz;
        const bool vram_ok = vram_before_ngx.ok && vram_after_create.ok && vram_after_preload.ok && vram_after_eval.ok;
        const double vram_rr_create_delta_mb = vram_ok ? delta_mib(vram_after_create.local_usage, vram_before_ngx.local_usage) : 0.0;
        const double vram_rr_eval_delta_mb = vram_ok ? delta_mib(peak_eval_local, vram_after_preload.local_usage) : 0.0;
        const double vram_rr_total_delta_mb = vram_rr_create_delta_mb + vram_rr_eval_delta_mb;
        const double vram_rr_release_freed_mb = (vram_ok && vram_after_release.ok) ? delta_mib(peak_eval_local, vram_after_release.local_usage) : 0.0;
        const double vram_preload_delta_mb = vram_ok ? delta_mib(vram_after_preload.local_usage, vram_after_create.local_usage) : 0.0;
        const double vram_peak_local_mb = vram_ok ? to_mib(peak_eval_local) : 0.0;
        const double vram_peak_nonlocal_mb = vram_ok ? to_mib(peak_eval_nonlocal) : 0.0;
        const double vram_budget_local_mb = vram_ok ? to_mib(vram_after_eval.local_budget) : 0.0;

        std::ostringstream sum;
        sum << "{\n"
            << "  \"format\": \"raw_ngx_replay_v2\",\n"
            << "  \"host\": \"" << json_escape(args.host) << "\",\n"
            << "  \"init_branch\": \"" << json_escape(ngx.init_branch) << "\",\n"
            << "  \"loader\": \"" << json_escape(args.loader) << "\",\n"
            << "  \"adapter\": \"" << json_escape(dx.adapter_name) << "\",\n"
            << "  \"loaded_providers\": \"" << json_escape(loaded_providers) << "\",\n"
            << "  \"loaded_modules\": [";
        for (size_t i = 0; i < loaded_mods.size(); ++i) {
            if (i) sum << ", ";
            sum << "{\"name\":\"" << json_escape(loaded_mods[i].name)
                << "\",\"path\":\"" << json_escape(loaded_mods[i].full_path)
                << "\",\"sha256\":\"" << json_escape(loaded_mods[i].sha256) << "\"}";
        }
        sum << "],\n"
            << "  \"clip_sha256\": \"" << json_escape(clip.clip_sha256) << "\",\n"
            << "  \"create_width\": " << eff_create_w << ",\n"
            << "  \"create_height\": " << eff_create_h << ",\n"
            << "  \"force_reset_f0\": " << (args.force_reset_f0 ? "true" : "false") << ",\n"
            << "  \"warmup_runs\": " << args.warmup_runs << ",\n"
            << "  \"timed_runs\": " << args.timed_runs << ",\n"
            << "  \"preload_gpu\": " << (args.preload_gpu ? "true" : "false") << ",\n"
            << "  \"frames_replayed\": " << (f1 - f0) << ",\n"
            << "  \"saw_nonzero_output\": " << (saw_nonzero_output ? "true" : "false") << ",\n"
            << "  \"nonfinite_rgb_pixels\": " << total_nonfinite_rgb << ",\n"
            << "  \"verified_ref_frames\": " << verified_count << ",\n"
            << "  \"median_gpu_ms\": " << med_ms << ",\n"
            << "  \"mean_gpu_ms\": " << mean_ms << ",\n"
            << "  \"p95_gpu_ms\": " << p95_ms << ",\n"
            << "  \"min_gpu_ms\": " << min_ms << ",\n"
            << "  \"max_gpu_ms\": " << max_ms << ",\n"
            << "  \"cv_pct\": " << cv_pct << ",\n"
            << "  \"vram_rr_total_delta_mb\": " << vram_rr_total_delta_mb << ",\n"
            << "  \"vram_rr_create_delta_mb\": " << vram_rr_create_delta_mb << ",\n"
            << "  \"vram_rr_eval_delta_mb\": " << vram_rr_eval_delta_mb << ",\n"
            << "  \"vram_rr_release_freed_mb\": " << vram_rr_release_freed_mb << ",\n"
            << "  \"vram_preload_delta_mb\": " << vram_preload_delta_mb << ",\n"
            << "  \"vram_peak_local_mb\": " << vram_peak_local_mb << ",\n"
            << "  \"vram_peak_nonlocal_mb\": " << vram_peak_nonlocal_mb << ",\n"
            << "  \"vram_budget_local_mb\": " << vram_budget_local_mb << ",\n"
            << "  \"vram\": {\n"
            << "    \"available\": " << (vram_ok ? "true" : "false") << ",\n"
            << "    \"before_ngx_local_mb\": " << to_mib(vram_before_ngx.local_usage) << ",\n"
            << "    \"after_ngx_init_local_mb\": " << to_mib(vram_after_ngx_init.local_usage) << ",\n"
            << "    \"after_create_local_mb\": " << to_mib(vram_after_create.local_usage) << ",\n"
            << "    \"after_preload_local_mb\": " << to_mib(vram_after_preload.local_usage) << ",\n"
            << "    \"after_first_eval_local_mb\": " << to_mib(vram_after_first_eval.local_usage) << ",\n"
            << "    \"after_warmup_local_mb\": " << to_mib(vram_after_warmup.local_usage) << ",\n"
            << "    \"after_eval_local_mb\": " << to_mib(vram_after_eval.local_usage) << ",\n"
            << "    \"after_release_local_mb\": " << to_mib(vram_after_release.local_usage) << ",\n"
            << "    \"out_readback_buf_mb\": " << to_mib(out_rb_bytes) << "\n"
            << "  },\n"
            << "  \"gpu_ms_per_frame\": [";
        for (size_t i = 0; i < gpu_ms_list.size(); ++i) {
            if (i) sum << ", ";
            sum << gpu_ms_list[i];
        }
        sum << "],\n"
            << "  \"max_eval_gap_ms\": " << max_eval_gap_ms << ",\n"
            << "  \"stale_reset_risk\": " << (stale_reset_risk ? "true" : "false") << ",\n"
            << "  \"output_sha256\": {";
        {
            bool first_o = true;
            for (const auto& [ok, ov] : output_shas) {
                if (!first_o) sum << ", ";
                first_o = false;
                sum << "\"" << json_escape(ok) << "\":\"" << json_escape(ov) << "\"";
            }
        }
        sum << "},\n"
            << "  \"format_adaptations\": [";
        for (size_t i = 0; i < format_adaptations.size(); ++i) {
            if (i) sum << ", ";
            sum << "\"" << json_escape(format_adaptations[i]) << "\"";
        }
        sum << "],\n  \"live_ref_checks\": " << verify_json << "\n}\n";
        write_file_bytes(out_dir / "replay_summary.json", sum.str().data(), sum.str().size());

        trace("release_d3d_resources");
        out_rb.Reset();
        preloaded.clear();
        tex_cache.clear();

        if (args.verify_live_ref && verified_count == 0) {
            std::fprintf(stderr, "ERROR: --verify-live-ref requested, but 0 reference frames were verified\n");
            return 1;
        }
        const int exit_rc = (saw_nonzero_output && total_nonfinite_rgb == 0) ? 0 : 2;
        std::printf("[replay] vram(MiB): rr_total=+%.1f (create=+%.1f eval=+%.1f) release_freed=%.1f preload=+%.1f peak_local=%.1f peak_nonlocal=%.1f budget=%.1f (out_rb=%.1f)\n",
                    vram_rr_total_delta_mb, vram_rr_create_delta_mb, vram_rr_eval_delta_mb,
                    vram_rr_release_freed_mb, vram_preload_delta_mb, vram_peak_local_mb,
                    vram_peak_nonlocal_mb, vram_budget_local_mb, to_mib(out_rb_bytes));
        std::printf("[replay] done: median_gpu_ms=%.3f mean=%.3f p95=%.3f min=%.3f max=%.3f cv=%.2f%% max_gap=%.2fms nonzero=%d nonfinite=%llu verified=%d\n",
                    med_ms, mean_ms, p95_ms, min_ms, max_ms, cv_pct, max_eval_gap_ms, int(saw_nonzero_output),
                    static_cast<unsigned long long>(total_nonfinite_rgb), verified_count);
        std::fflush(stdout);
        std::fflush(stderr);

        if (args.host == "native" && args.skip_driver_shutdown) {
            trace("skip_driver_shutdown");
            TerminateProcess(GetCurrentProcess(), static_cast<UINT>(exit_rc));
        } else if (args.host == "native") {
            trace("ngx_shutdown");
            struct ShutdownCtx { NgxHost* ngx; ID3D12Device* dev; };
            ShutdownCtx sctx{&ngx, dx.dev.Get()};
            HANDLE th = CreateThread(nullptr, 0, [](LPVOID p) -> DWORD {
                auto* c = reinterpret_cast<ShutdownCtx*>(p);
                c->ngx->shutdown(c->dev);
                return 0;
            }, &sctx, 0, nullptr);
            if (th) {
                const DWORD wr = WaitForSingleObject(th, 5000);
                if (wr == WAIT_OBJECT_0) {
                    CloseHandle(th);
                    trace("done");
                    return exit_rc;
                }
                std::fprintf(stderr, "[teardown] WARN: _nvngx.dll Shutdown1 timed out after 5000ms (known headless driver teardown deadlock); exiting with rc=%d\n", exit_rc);
                std::fflush(stderr);
                TerminateProcess(GetCurrentProcess(), static_cast<UINT>(exit_rc));
            }
            ngx.shutdown(dx.dev.Get());
        } else {
            trace("ngx_shutdown");
            ngx.shutdown(dx.dev.Get());
        }
        trace("done");
        return exit_rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
