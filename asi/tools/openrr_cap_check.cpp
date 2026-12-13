// OtterRR offline capture self-check tool (otterrr-cap-check.exe)
// Zero-dependency Win32/C++17 utility: drag-and-drop a capture folder, copy into a capture folder
// and double-click, or double-click anywhere to choose a folder with the native Windows dialog.
// Writes CAPTURE_CHECK_SUMMARY_CN.txt, CAPTURE_CHECK_SUMMARY_EN.txt, and CAPTURE_CHECK_DETAIL.json
// directly into the scanned capture folder.

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <objbase.h>
#include <shobjidl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Must stay bit-exact with gpu/include/opennr_rr/engine.hpp (ONRCAP01 v1, 512 bytes).
constexpr uint32_t kCapMetaPresetMask     = 0xFFu;
constexpr uint32_t kCapMetaValidBit       = 1u << 8;
constexpr uint32_t kCapMetaPatchBit       = 1u << 9;
constexpr uint32_t kCapMetaHeadFaBit      = 1u << 10;
constexpr uint32_t kCapMetaDeepModeShift  = 11u;
constexpr uint32_t kCapMetaDeepLevelShift = 15u;
constexpr uint32_t kCapMetaStandardBit      = 1u << 19;
constexpr uint32_t kCapMetaLxBit            = 1u << 20;
constexpr uint32_t kCapMetaCustomWeightsBit = 1u << 21;

constexpr uint32_t kCapFlagReset     = 1u << 0;
constexpr uint32_t kCapFlagFast      = 1u << 1;
constexpr uint32_t kCapFlagFrameLite = 1u << 2;

struct CapBlobDesc {
    uint32_t id;
    uint32_t bytes;
    uint64_t offset;
};

struct CapHeader {
    char magic[8];
    uint32_t version;
    uint32_t clip_id;
    uint32_t clip_frame;
    uint32_t flags;
    uint64_t engine_frame;
    int32_t render_w, render_h;
    int32_t output_w, output_h;
    int32_t pad_w, pad_h;
    int32_t internal_w, internal_h;
    int32_t ds_w, ds_h;
    float jitter[2];
    float prev_jitter[2];
    float mv_scale[2];
    float post_gate;
    float head_k_scale;
    float head_k_tanh;
    float depth_sign;
    uint32_t attr_stride_bytes;
    uint32_t blob_count;
    uint32_t capture_meta;
    uint32_t reserved0;
    CapBlobDesc blobs[12];
    uint8_t reserved1[192];
};

static_assert(sizeof(CapBlobDesc) == 16, "CapBlobDesc size mismatch");
static_assert(sizeof(CapHeader) == 512, "CapHeader size mismatch");
static_assert(offsetof(CapHeader, capture_meta) == 120, "CapHeader::capture_meta offset mismatch");

constexpr int kDefaultMinFrames = 24;
constexpr size_t kChunkBytes = 4u << 20; // 4 MiB bounded read buffer

inline const char* preset_name(uint32_t p) {
    switch (p) {
    case 0u: return "Full";
    case 1u: return "Quality";
    case 2u: return "Balanced";
    case 3u: return "Performance";
    case 4u: return "Ultra Performance";
    case 5u: return "v2.0 (Exp)";
    default: return "Unknown";
    }
}

inline bool meta_is_clean_training(uint32_t meta) {
    if ((meta & kCapMetaValidBit) == 0u) return false;
    const uint32_t preset = meta & kCapMetaPresetMask;
    const uint32_t dmode = (meta >> kCapMetaDeepModeShift) & 0xFu;
    return (meta & kCapMetaStandardBit) != 0u &&
           (meta & kCapMetaLxBit) == 0u &&
           (meta & kCapMetaCustomWeightsBit) == 0u &&
           preset == 0u &&
           (meta & kCapMetaPatchBit) == 0u &&
           (meta & kCapMetaHeadFaBit) == 0u &&
           dmode == 0u;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), &out[0], n, nullptr, nullptr);
    return out;
}

std::wstring strip_trailing_sep(std::wstring p) {
    while (p.size() > 1 && (p.back() == L'\\' || p.back() == L'/')) {
        if (p.size() == 3 && p[1] == L':') break; // keep "C:\"
        p.pop_back();
    }
    return p;
}

std::wstring join_path(const std::wstring& a, const std::wstring& b) {
    if (a.empty()) return b;
    if (a.back() == L'\\' || a.back() == L'/') return a + b;
    return a + L"\\" + b;
}

bool is_directory(const std::wstring& path) {
    const DWORD attr = GetFileAttributesW(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool get_file_size_u64(const std::wstring& path, uint64_t& out_size) {
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fad)) return false;
    if (fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return false;
    out_size = (static_cast<uint64_t>(fad.nFileSizeHigh) << 32) | static_cast<uint64_t>(fad.nFileSizeLow);
    return true;
}

std::wstring get_exe_dir() {
    wchar_t buf[32768]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(*buf)));
    if (!len || len >= sizeof(buf) / sizeof(*buf)) return {};
    std::wstring s(buf, len);
    const size_t pos = s.find_last_of(L"\\/");
    if (pos == std::wstring::npos) return {};
    return strip_trailing_sep(s.substr(0, pos));
}

std::wstring get_cwd() {
    wchar_t buf[32768]{};
    const DWORD len = GetCurrentDirectoryW(static_cast<DWORD>(sizeof(buf) / sizeof(*buf)), buf);
    if (!len || len >= sizeof(buf) / sizeof(*buf)) return {};
    return strip_trailing_sep(std::wstring(buf, len));
}

std::wstring get_default_captures_dir() {
    wchar_t buf[32768]{};
    const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, static_cast<DWORD>(sizeof(buf) / sizeof(*buf)));
    if (!len || len >= sizeof(buf) / sizeof(*buf)) return {};
    std::wstring cand = join_path(std::wstring(buf, len), L"OpenRR\\captures");
    if (is_directory(cand)) return cand;
    return {};
}

bool pick_folder_dialog(std::wstring& out_dir) {
    HRESULT hr_co = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    const bool need_uninit = SUCCEEDED(hr_co);
    bool picked = false;

    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg))) && dlg) {
        DWORD opts = 0;
        if (SUCCEEDED(dlg->GetOptions(&opts))) {
            dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        }
        dlg->SetTitle(L"Select OtterRR Capture Folder / \u9009\u62E9 OtterRR \u91C7\u96C6\u6587\u4EF6\u5939");
        const std::wstring def_dir = get_default_captures_dir();
        if (!def_dir.empty()) {
            IShellItem* init_item = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(def_dir.c_str(), nullptr, IID_PPV_ARGS(&init_item))) && init_item) {
                dlg->SetFolder(init_item);
                init_item->Release();
            }
        }
        if (SUCCEEDED(dlg->Show(nullptr))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item)) && item) {
                PWSTR psz = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &psz)) && psz) {
                    out_dir = strip_trailing_sep(psz);
                    CoTaskMemFree(psz);
                    picked = !out_dir.empty();
                }
                item->Release();
            }
        }
        dlg->Release();
    }

    if (need_uninit) CoUninitialize();
    return picked;
}

// Fast IEEE-754 FP16 -> FP32 LUT (65536 entries = 256 KB).
float g_fp16_lut[65536];
uint8_t g_fp16_nf[65536]; // 1 if NaN or Inf

void init_fp16_lut() {
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint32_t sign = (h >> 15) & 1u;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x3FFu;
        uint32_t f = 0;
        if (exp == 0u) {
            if (mant == 0u) {
                f = sign << 31;
            } else {
                uint32_t m = mant;
                uint32_t e = 127u - 14u;
                while ((m & 0x400u) == 0u) {
                    m <<= 1;
                    --e;
                }
                m &= 0x3FFu;
                f = (sign << 31) | (e << 23) | (m << 13);
            }
            g_fp16_nf[h] = 0u;
        } else if (exp == 31u) {
            f = (sign << 31) | (0xFFu << 23) | (mant << 13);
            g_fp16_nf[h] = 1u;
        } else {
            f = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
            g_fp16_nf[h] = 0u;
        }
        std::memcpy(&g_fp16_lut[h], &f, sizeof(float));
    }
}

struct FrameEntry {
    std::wstring path;
    std::string filename;
    uint64_t file_size = 0;
    CapHeader hdr{};
    bool hdr_ok = false;
    bool blobs_ok = false;
    bool required_blobs_ok = false;
    uint32_t img_idx = 12u;
    uint32_t pmv_idx = 12u;
};

struct ClipReport {
    std::wstring dir_w;
    std::string rel_name;
    int frame_count = 0;
    uint64_t total_bytes = 0;
    int render_w = 0, render_h = 0;
    int output_w = 0, output_h = 0;
    std::string tier_label;     // e.g. "4K Performance"
    std::string mode_label;     // e.g. "Standard + Full"
    uint32_t capture_meta = 0;
    bool meta_valid = false;
    bool meta_clean = false;
    bool meta_custom_weights = false;
    bool meta_consistent = true;
    bool res_consistent = true;
    bool clip_frames_contiguous = true;
    int engine_frame_gaps = 0;
    int reset_f0 = 0;
    int mid_resets = 0;
    int corrupt_files = 0;
    uint64_t non_finite_img = 0;
    uint64_t non_finite_mv = 0;
    double hdr_max = 0.0;
    double mean_luma = 0.0;
    double mv_p50 = 0.0;
    double mv_p95 = 0.0;
    uint64_t max_frame_mv_sat = 0;
    double max_luma_jump = 0.0;
    std::string motion_class;   // "static", "micro", "dynamic"
    bool ok = false;
    std::vector<std::string> fail_codes;
    std::vector<std::string> fail_cn;
    std::vector<std::string> fail_en;
    std::vector<std::string> warn_codes;
    std::vector<std::string> warn_cn;
    std::vector<std::string> warn_en;
};

std::string classify_res_tier(int rw, int rh, int ow, int oh) {
    if (rw <= 0 || rh <= 0 || ow <= 0 || oh <= 0) return "Unknown";
    std::string out_tag;
    if (oh >= 2000 && oh <= 2300) out_tag = "4K";
    else if (oh >= 1350 && oh <= 1650) out_tag = "1440p";
    else if (oh >= 980 && oh <= 1200) out_tag = "1080p";
    else if (oh >= 680 && oh <= 800) out_tag = "720p";
    else {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%dx%d", ow, oh);
        out_tag = buf;
    }

    const double sx = static_cast<double>(ow) / static_cast<double>(rw);
    const double sy = static_cast<double>(oh) / static_cast<double>(rh);
    const double s = 0.5 * (sx + sy);
    const char* scale_tag = "Custom";
    if (s <= 1.05) scale_tag = "DLAA";
    else if (s <= 1.38) scale_tag = "Ultra Quality";
    else if (s <= 1.60) scale_tag = "Quality";
    else if (s <= 1.85) scale_tag = "Balanced";
    else if (s <= 2.35) scale_tag = "Performance";
    else scale_tag = "Ultra Perf";
    return out_tag + " " + scale_tag;
}

std::string format_mode_label(uint32_t meta, uint32_t flags) {
    if ((meta & kCapMetaValidBit) != 0u) {
        const bool is_std = (meta & kCapMetaStandardBit) != 0u;
        const bool is_lx = (meta & kCapMetaLxBit) != 0u;
        const uint32_t preset = meta & kCapMetaPresetMask;
        const bool patch = (meta & kCapMetaPatchBit) != 0u;
        const bool hfa = (meta & kCapMetaHeadFaBit) != 0u;
        const uint32_t dmode = (meta >> kCapMetaDeepModeShift) & 0xFu;
        const bool custom_w = (meta & kCapMetaCustomWeightsBit) != 0u;
        std::string s = is_std ? (is_lx ? "Fast(_lx)" : "Standard") : "Fidelity (Legacy)";
        s += " + ";
        s += preset_name(preset);
        if (patch || hfa || dmode != 0u || custom_w) {
            s += " [";
            bool first = true;
            auto add = [&](const char* t) {
                if (!first) s += ",";
                s += t;
                first = false;
            };
            if (patch) add("patch");
            if (hfa) add("HeadFA");
            if (dmode != 0u) add("Mode5");
            if (custom_w) add("custom-weights");
            s += "]";
        }
        return s;
    }
    // Legacy ONRCAP01 (<= v0.1.8plus) without offset-120 metadata.
    const bool is_lite = (flags & kCapFlagFrameLite) != 0u;
    const bool is_fast = (flags & kCapFlagFast) != 0u;
    if (!is_lite) return "Fidelity/Legacy (old header)";
    return is_fast ? "Standard/New (old header, preset unrecorded)" : "Fidelity/Legacy (old header)";
}

// Log2-like 64-bin histogram for motion magnitude (px): bin 0 = [0, 0.05), bins 1..62 log-spaced up to 512, bin 63 = >=512.
constexpr int kMvBins = 64;
constexpr double kMvBinMax = 512.0;

inline int mv_to_bin(float mag) {
    if (mag < 0.05f) return 0;
    if (mag >= static_cast<float>(kMvBinMax)) return kMvBins - 1;
    // Map [0.05, 512] linearly in log2 space onto [1, 62]
    const double t = (std::log2(static_cast<double>(mag)) - std::log2(0.05)) / (std::log2(kMvBinMax) - std::log2(0.05));
    int b = 1 + static_cast<int>(t * 61.0);
    if (b < 1) b = 1;
    if (b > kMvBins - 2) b = kMvBins - 2;
    return b;
}

inline double bin_to_mv(int b) {
    if (b <= 0) return 0.0;
    if (b >= kMvBins - 1) return kMvBinMax;
    const double frac = static_cast<double>(b - 1) / 61.0;
    return std::pow(2.0, std::log2(0.05) + frac * (std::log2(kMvBinMax) - std::log2(0.05)));
}

double hist_quantile(const uint64_t hist[kMvBins], uint64_t total, double q) {
    if (total == 0) return 0.0;
    const uint64_t target = static_cast<uint64_t>(static_cast<double>(total) * q);
    uint64_t acc = 0;
    for (int i = 0; i < kMvBins; ++i) {
        acc += hist[i];
        if (acc >= target) return bin_to_mv(i);
    }
    return kMvBinMax;
}

void list_onrcap_in_dir(const std::wstring& dir, std::vector<std::wstring>& out_files) {
    out_files.clear();
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW(join_path(dir, L"*.onrcap").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            out_files.push_back(join_path(dir, fd.cFileName));
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(out_files.begin(), out_files.end());
}

void find_clip_dirs_rec(const std::wstring& dir, int depth, int max_depth, std::vector<std::wstring>& out_dirs) {
    std::vector<std::wstring> files;
    list_onrcap_in_dir(dir, files);
    if (!files.empty()) {
        out_dirs.push_back(dir);
        return; // treat a folder containing .onrcap as a leaf clip directory
    }
    if (depth >= max_depth) return;

    std::vector<std::wstring> subdirs;
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW(join_path(dir, L"*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            if (std::wcscmp(fd.cFileName, L".") == 0 || std::wcscmp(fd.cFileName, L"..") == 0) continue;
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) continue;
            subdirs.push_back(join_path(dir, fd.cFileName));
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(subdirs.begin(), subdirs.end());
    for (const auto& sd : subdirs) {
        find_clip_dirs_rec(sd, depth + 1, max_depth, out_dirs);
    }
}

bool dir_has_captures_quick(const std::wstring& dir) {
    std::vector<std::wstring> found;
    find_clip_dirs_rec(dir, 0, 2, found);
    return !found.empty();
}

std::string make_relative_label(const std::wstring& root, const std::wstring& clip_dir) {
    if (_wcsicmp(root.c_str(), clip_dir.c_str()) == 0) {
        const size_t pos = clip_dir.find_last_of(L"\\/");
        return wide_to_utf8(pos == std::wstring::npos ? clip_dir : clip_dir.substr(pos + 1));
    }
    std::wstring prefix = root;
    if (!prefix.empty() && prefix.back() != L'\\' && prefix.back() != L'/') prefix.push_back(L'\\');
    if (clip_dir.size() > prefix.size() && _wcsnicmp(clip_dir.c_str(), prefix.c_str(), prefix.size()) == 0) {
        std::wstring rel = clip_dir.substr(prefix.size());
        for (auto& ch : rel) {
            if (ch == L'\\') ch = L'/';
        }
        return wide_to_utf8(rel);
    }
    return wide_to_utf8(clip_dir);
}

ClipReport audit_clip(const std::wstring& root, const std::wstring& clip_dir, int min_frames, std::vector<uint8_t>& io_buf) {
    ClipReport rep{};
    rep.dir_w = clip_dir;
    rep.rel_name = make_relative_label(root, clip_dir);

    std::vector<std::wstring> paths;
    list_onrcap_in_dir(clip_dir, paths);
    rep.frame_count = static_cast<int>(paths.size());

    std::vector<FrameEntry> frames;
    frames.reserve(paths.size());

    for (const auto& p : paths) {
        FrameEntry fe{};
        fe.path = p;
        const size_t slash = p.find_last_of(L"\\/");
        fe.filename = wide_to_utf8(slash == std::wstring::npos ? p : p.substr(slash + 1));
        if (!get_file_size_u64(p, fe.file_size)) {
            ++rep.corrupt_files;
            frames.push_back(fe);
            continue;
        }
        rep.total_bytes += fe.file_size;

        FILE* fp = _wfopen(p.c_str(), L"rb");
        if (!fp) {
            ++rep.corrupt_files;
            frames.push_back(fe);
            continue;
        }
        const size_t got = std::fread(&fe.hdr, 1, sizeof(CapHeader), fp);
        std::fclose(fp);

        if (got == sizeof(CapHeader) &&
            std::memcmp(fe.hdr.magic, "ONRCAP01", 8) == 0 &&
            fe.hdr.version == 1u &&
            fe.hdr.blob_count <= 12u &&
            fe.hdr.render_w > 0 && fe.hdr.render_h > 0 &&
            fe.hdr.output_w > 0 && fe.hdr.output_h > 0) {
            fe.hdr_ok = true;
            fe.blobs_ok = true;
            uint32_t req_mask = 0u;
            uint32_t seen_mask = 0u;
            const uint64_t exp_img_bytes = (fe.hdr.pad_w > 0 && fe.hdr.pad_h > 0)
                ? static_cast<uint64_t>(fe.hdr.pad_w) * static_cast<uint64_t>(fe.hdr.pad_h) * 8ull : 0ull;
            const uint64_t exp_pmv_bytes =
                static_cast<uint64_t>(fe.hdr.render_w) * static_cast<uint64_t>(fe.hdr.render_h) * 8ull;
            for (uint32_t i = 0; i < fe.hdr.blob_count; ++i) {
                const auto& b = fe.hdr.blobs[i];
                if (b.offset < sizeof(CapHeader) || b.offset > fe.file_size ||
                    static_cast<uint64_t>(b.bytes) > fe.file_size - b.offset) {
                    fe.blobs_ok = false;
                }
                if (b.id >= 1u && b.id <= 12u) {
                    const uint32_t bit = 1u << (b.id - 1u);
                    if (seen_mask & bit) fe.blobs_ok = false; // duplicate blob id
                    seen_mask |= bit;
                }
                if (b.id >= 1u && b.id <= 6u && b.bytes > 0u) req_mask |= (1u << (b.id - 1u));
                if (b.id == 2u) {
                    fe.img_idx = i;
                    if (exp_img_bytes == 0ull || static_cast<uint64_t>(b.bytes) < exp_img_bytes || (b.bytes & 7u) != 0u) {
                        fe.blobs_ok = false;
                    }
                }
                if (b.id == 3u) {
                    fe.pmv_idx = i;
                    if (static_cast<uint64_t>(b.bytes) < exp_pmv_bytes || (b.bytes & 7u) != 0u) {
                        fe.blobs_ok = false;
                    }
                }
                if (b.id == 6u && b.bytes < 16u) fe.blobs_ok = false;
            }
            fe.required_blobs_ok = (req_mask == 0x3Fu); // blobs 1..6: attr, img, pmv2, ero, nond, blk
            if (!fe.blobs_ok || !fe.required_blobs_ok) ++rep.corrupt_files;
        } else {
            ++rep.corrupt_files;
        }
        frames.push_back(fe);
    }

    // Sort valid frames by clip_frame (falling back to filename order).
    std::stable_sort(frames.begin(), frames.end(), [](const FrameEntry& a, const FrameEntry& b) {
        if (a.hdr_ok && b.hdr_ok && a.hdr.clip_frame != b.hdr.clip_frame) {
            return a.hdr.clip_frame < b.hdr.clip_frame;
        }
        return a.filename < b.filename;
    });

    uint64_t mv_hist[kMvBins]{};
    uint64_t mv_total_pixels = 0;
    double luma_sum_frames = 0.0;
    int luma_valid_frames = 0;
    double prev_frame_luma = -1.0;

    bool have_first = false;
    uint32_t first_meta = 0;
    uint32_t first_flags = 0;
    uint64_t prev_eng = 0;
    uint32_t expected_cf = 0;

    for (size_t idx = 0; idx < frames.size(); ++idx) {
        const auto& fe = frames[idx];
        if (!fe.hdr_ok) continue;

        if (!have_first) {
            have_first = true;
            rep.render_w = fe.hdr.render_w;
            rep.render_h = fe.hdr.render_h;
            rep.output_w = fe.hdr.output_w;
            rep.output_h = fe.hdr.output_h;
            rep.tier_label = classify_res_tier(rep.render_w, rep.render_h, rep.output_w, rep.output_h);
            first_meta = fe.hdr.capture_meta;
            first_flags = fe.hdr.flags;
            rep.capture_meta = first_meta;
            rep.meta_valid = (first_meta & kCapMetaValidBit) != 0u;
            rep.meta_clean = meta_is_clean_training(first_meta);
            rep.meta_custom_weights = rep.meta_valid && (first_meta & kCapMetaCustomWeightsBit) != 0u;
            rep.mode_label = format_mode_label(first_meta, first_flags);
            prev_eng = fe.hdr.engine_frame;
            if (fe.hdr.clip_frame != 0u) rep.clip_frames_contiguous = false;
            expected_cf = 1u;
        } else {
            if (fe.hdr.render_w != rep.render_w || fe.hdr.render_h != rep.render_h ||
                fe.hdr.output_w != rep.output_w || fe.hdr.output_h != rep.output_h) {
                rep.res_consistent = false;
            }
            if (fe.hdr.capture_meta != first_meta || ((fe.hdr.flags & kCapFlagFrameLite) != (first_flags & kCapFlagFrameLite))) {
                rep.meta_consistent = false;
            }
            if (fe.hdr.clip_frame != expected_cf) {
                rep.clip_frames_contiguous = false;
            }
            ++expected_cf;
            if (fe.hdr.engine_frame != prev_eng + 1ull) {
                ++rep.engine_frame_gaps;
            }
            prev_eng = fe.hdr.engine_frame;
        }

        const bool is_reset = (fe.hdr.flags & kCapFlagReset) != 0u;
        if (is_reset) {
            if (fe.hdr.clip_frame == 0u) ++rep.reset_f0;
            else ++rep.mid_resets;
        }

        // Scan img (blob 2) and pmv2 (blob 3) in bounded chunks for NaN/Inf, HDR peak, luma, and motion.
        if (fe.blobs_ok && (fe.img_idx < fe.hdr.blob_count || fe.pmv_idx < fe.hdr.blob_count)) {
            bool read_err = false;
            FILE* fp = _wfopen(fe.path.c_str(), L"rb");
            if (!fp) {
                read_err = true;
            } else {
                if (fe.img_idx < fe.hdr.blob_count) {
                    const auto& b = fe.hdr.blobs[fe.img_idx];
                    if (_fseeki64(fp, static_cast<__int64>(b.offset), SEEK_SET) != 0) {
                        read_err = true;
                    } else {
                        uint64_t rem = b.bytes;
                        double f_luma_sum = 0.0;
                        uint64_t f_luma_cnt = 0;
                        while (rem >= 8u) {
                            const size_t want = static_cast<size_t>(std::min<uint64_t>(rem & ~7ull, io_buf.size() & ~7ull));
                            if (want == 0) break;
                            const size_t got = std::fread(io_buf.data(), 1, want, fp);
                            if (got != want) {
                                read_err = true;
                                break;
                            }
                            const size_t px_n = got / 8u;
                            const auto* h = reinterpret_cast<const uint16_t*>(io_buf.data());
                            for (size_t i = 0; i < px_n; ++i) {
                                const uint16_t hr = h[i * 4 + 0];
                                const uint16_t hg = h[i * 4 + 1];
                                const uint16_t hb = h[i * 4 + 2];
                                const uint16_t ha = h[i * 4 + 3];
                                const uint32_t nf = static_cast<uint32_t>(g_fp16_nf[hr]) +
                                                    static_cast<uint32_t>(g_fp16_nf[hg]) +
                                                    static_cast<uint32_t>(g_fp16_nf[hb]) +
                                                    static_cast<uint32_t>(g_fp16_nf[ha]);
                                if (nf) {
                                    rep.non_finite_img += nf;
                                    continue;
                                }
                                const float r = g_fp16_lut[hr];
                                const float g = g_fp16_lut[hg];
                                const float bl = g_fp16_lut[hb];
                                const float mx = std::max(r, std::max(g, bl));
                                if (static_cast<double>(mx) > rep.hdr_max) rep.hdr_max = static_cast<double>(mx);
                                // Subsample luma every 8th pixel for speed (exact enough for scene-cut/blank checks).
                                if ((i & 7u) == 0u) {
                                    const double lum = 0.2126 * std::max(0.0f, r) + 0.7152 * std::max(0.0f, g) + 0.0722 * std::max(0.0f, bl);
                                    f_luma_sum += lum;
                                    ++f_luma_cnt;
                                }
                            }
                            rem -= got;
                        }
                        if (!read_err && f_luma_cnt > 0) {
                            const double fl = f_luma_sum / static_cast<double>(f_luma_cnt);
                            luma_sum_frames += fl;
                            ++luma_valid_frames;
                            if (prev_frame_luma >= 0.0) {
                                const double denom = std::max(0.02, std::min(fl, prev_frame_luma));
                                const double rel_jump = std::fabs(fl - prev_frame_luma) / denom;
                                if (rel_jump > rep.max_luma_jump) rep.max_luma_jump = rel_jump;
                            }
                            prev_frame_luma = fl;
                        }
                    }
                }

                if (!read_err && fe.pmv_idx < fe.hdr.blob_count) {
                    const auto& b = fe.hdr.blobs[fe.pmv_idx];
                    if (_fseeki64(fp, static_cast<__int64>(b.offset), SEEK_SET) != 0) {
                        read_err = true;
                    } else {
                        uint64_t rem = b.bytes;
                        uint64_t f_sat = 0;
                        while (rem >= 8u) {
                            const size_t want = static_cast<size_t>(std::min<uint64_t>(rem & ~7ull, io_buf.size() & ~7ull));
                            if (want == 0) break;
                            const size_t got = std::fread(io_buf.data(), 1, want, fp);
                            if (got != want) {
                                read_err = true;
                                break;
                            }
                            const size_t px_n = got / 8u;
                            const auto* h = reinterpret_cast<const uint16_t*>(io_buf.data());
                            for (size_t i = 0; i < px_n; ++i) {
                                const uint16_t hx = h[i * 4 + 0];
                                const uint16_t hy = h[i * 4 + 1];
                                const uint16_t h2 = h[i * 4 + 2];
                                const uint16_t h3 = h[i * 4 + 3];
                                const uint32_t nf = static_cast<uint32_t>(g_fp16_nf[hx]) +
                                                    static_cast<uint32_t>(g_fp16_nf[hy]) +
                                                    static_cast<uint32_t>(g_fp16_nf[h2]) +
                                                    static_cast<uint32_t>(g_fp16_nf[h3]);
                                if (nf) {
                                    rep.non_finite_mv += nf;
                                    continue;
                                }
                                // Subsample motion histogram every 4th pixel, check saturation on all pixels.
                                const float mx = g_fp16_lut[hx];
                                const float my = g_fp16_lut[hy];
                                const float mag2 = mx * mx + my * my;
                                if (mag2 > 512.0f * 512.0f) ++f_sat;
                                if ((i & 3u) == 0u) {
                                    ++mv_hist[mv_to_bin(std::sqrt(mag2))];
                                    ++mv_total_pixels;
                                }
                            }
                            rem -= got;
                        }
                        if (!read_err && f_sat > rep.max_frame_mv_sat) rep.max_frame_mv_sat = f_sat;
                    }
                }
                std::fclose(fp);
            }
            if (read_err) ++rep.corrupt_files;
        }
    }

    if (luma_valid_frames > 0) rep.mean_luma = luma_sum_frames / static_cast<double>(luma_valid_frames);
    rep.mv_p50 = hist_quantile(mv_hist, mv_total_pixels, 0.50);
    rep.mv_p95 = hist_quantile(mv_hist, mv_total_pixels, 0.95);
    if (rep.mv_p95 < 0.25) rep.motion_class = "static";
    else if (rep.mv_p95 < 4.0) rep.motion_class = "micro";
    else rep.motion_class = "dynamic";

    auto add_fail = [&](const char* code, const std::string& cn, const std::string& en) {
        rep.fail_codes.push_back(code);
        rep.fail_cn.push_back(cn);
        rep.fail_en.push_back(en);
    };
    auto add_warn = [&](const char* code, const std::string& cn, const std::string& en) {
        rep.warn_codes.push_back(code);
        rep.warn_cn.push_back(cn);
        rep.warn_en.push_back(en);
    };

    if (!have_first || rep.corrupt_files > 0) {
        char cn[128], en[128];
        std::snprintf(cn, sizeof(cn), "\u5B58\u5728 %d \u4E2A\u635F\u574F/\u622A\u65AD\u6216\u7F3A\u5757\u5E27\u6587\u4EF6", rep.corrupt_files);
        std::snprintf(en, sizeof(en), "%d corrupt/truncated/incomplete frame file(s)", rep.corrupt_files);
        add_fail("CORRUPT_OR_TRUNCATED", cn, en);
    }
    if (rep.frame_count < min_frames) {
        char cn[128], en[128];
        std::snprintf(cn, sizeof(cn), "\u5E27\u6570\u4E0D\u8DB3 (%d < %d)", rep.frame_count, min_frames);
        std::snprintf(en, sizeof(en), "Too few frames (%d < %d)", rep.frame_count, min_frames);
        add_fail("TOO_SHORT", cn, en);
    }
    if (have_first && (!rep.clip_frames_contiguous || rep.engine_frame_gaps > 0)) {
        char cn[160], en[160];
        std::snprintf(cn, sizeof(cn), "\u5E27\u5E8F\u4E0D\u8FDE\u7EED/\u5B58\u5728\u6389\u5E27 (engine_frame \u65AD\u70B9=%d)", rep.engine_frame_gaps);
        std::snprintf(en, sizeof(en), "Non-contiguous frames / dropped frames (engine_frame gaps=%d)", rep.engine_frame_gaps);
        add_fail("FRAME_DROP_OR_GAP", cn, en);
    }
    if (have_first && !rep.res_consistent) {
        add_fail("RES_CHANGE",
                 "\u5F55\u5236\u4E2D\u9014\u5206\u8FA8\u7387\u53D1\u751F\u53D8\u5316 (\u8BF7\u5173\u95ED\u52A8\u6001\u5206\u8FA8\u7387\u6216\u91CD\u5F55)",
                 "Resolution changed mid-clip (disable DRS or re-record)");
    }
    if (have_first) {
        if (rep.meta_valid) {
            if (rep.meta_custom_weights) {
                add_fail("CUSTOM_WEIGHTS",
                         "\u4F7F\u7528\u4E86\u5916\u90E8\u81EA\u5B9A\u4E49\u6743\u91CD ONR_WEIGHTS_PATH (" + rep.mode_label + "\uFF0C\u8BAD\u7EC3\u91C7\u96C6\u5FC5\u987B\u4F7F\u7528\u539F\u7248 DLL \u6743\u91CD\uFF0C\u8BF7\u6E05\u9664 ONR_WEIGHTS_PATH \u5E76\u91CD\u542F\u6E38\u620F)",
                         "External custom weights loaded via ONR_WEIGHTS_PATH (" + rep.mode_label + "; unset ONR_WEIGHTS_PATH and restart game for clean training captures)");
            }
            if (!meta_is_clean_training(first_meta & ~kCapMetaCustomWeightsBit)) {
                add_fail("NOT_STANDARD_FULL",
                         "\u975E Standard + Full \u6863\u4F4D (" + rep.mode_label + "\uFF0C\u8BF7\u5207\u56DE Standard + Full \u5E76 Re-init/\u91CD\u542F\u6E38\u620F\u540E\u91CD\u5F55)",
                         "Not Standard + Full (" + rep.mode_label + "; switch to Standard + Full and Re-init/restart game)");
            }
        } else {
            if ((first_flags & kCapFlagFrameLite) == 0u) {
                add_fail("LEGACY_MODE",
                         "\u5F55\u5236\u4E8E Fidelity (\u539F Legacy) \u6A21\u5F0F (\u8BF7\u5207\u56DE Standard + Full \u91CD\u5F55)",
                         "Recorded in Fidelity (Legacy) mode (switch to Standard + Full)");
            } else {
                add_warn("LEGACY_HEADER_META",
                         "\u65E7\u7248\u63D2\u4EF6\u5E27\u5934\u672A\u8BB0\u5F55 Preset\uFF0C\u8BF7\u4EBA\u5DE5\u786E\u8BA4\u5F55\u5236\u65F6\u4E3A Standard/New + Full \u539F\u7248\u6743\u91CD",
                         "Older plugin header without Preset metadata; confirm Standard/New + Full stock weights");
            }
        }
        if (!rep.meta_consistent) {
            add_fail("MODE_CHANGED_MID_CLIP",
                     "\u5F55\u5236\u4E2D\u9014\u5207\u6362\u4E86\u6A21\u5F0F/\u6863\u4F4D",
                     "Mode/Preset changed mid-clip");
        }
    }
    if (rep.mid_resets > 0) {
        char cn[128], en[128];
        std::snprintf(cn, sizeof(cn), "\u5B58\u5728 %d \u6B21\u4E2D\u6BB5 reset (\u5207\u955C/\u6682\u505C/\u83DC\u5355\u6253\u65AD)", rep.mid_resets);
        std::snprintf(en, sizeof(en), "%d mid-clip reset(s) detected (cut/pause/menu interruption)", rep.mid_resets);
        add_fail("MID_CLIP_RESET", cn, en);
    }
    if (rep.non_finite_img > 0 || rep.non_finite_mv > 0) {
        char cn[160], en[160];
        std::snprintf(cn, sizeof(cn), "\u68C0\u51FA NaN/Inf \u5F02\u5E38\u50CF\u7D20 (img=%llu, mv=%llu)",
                      static_cast<unsigned long long>(rep.non_finite_img),
                      static_cast<unsigned long long>(rep.non_finite_mv));
        std::snprintf(en, sizeof(en), "Non-finite NaN/Inf values detected (img=%llu, mv=%llu)",
                      static_cast<unsigned long long>(rep.non_finite_img),
                      static_cast<unsigned long long>(rep.non_finite_mv));
        add_fail("NON_FINITE_PIXELS", cn, en);
    }
    if (have_first && rep.hdr_max <= 1e-6 && rep.corrupt_files == 0) {
        add_fail("BLANK_BLACK",
                 "\u753B\u9762\u5168\u9ED1/\u65E0\u6709\u6548\u56FE\u50CF\u5185\u5BB9",
                 "All-black / empty image content");
    }

    // Soft warning for possible unflagged camera cut (large MV saturation + abrupt luma jump).
    if (rep.max_frame_mv_sat >= 2000ull && rep.max_luma_jump >= 1.5) {
        char cn[192], en[192];
        std::snprintf(cn, sizeof(cn), "\u7591\u4F3C\u672A\u6807\u8BB0 reset \u7684\u753B\u9762\u7A81\u53D8/\u5207\u955C (mv_sat=%llu, luma_jump=%.2fx)\uFF0C\u5EFA\u8BAE\u590D\u6838",
                      static_cast<unsigned long long>(rep.max_frame_mv_sat), rep.max_luma_jump);
        std::snprintf(en, sizeof(en), "Possible unflagged cut/spike (mv_sat=%llu, luma_jump=%.2fx); manual review recommended",
                      static_cast<unsigned long long>(rep.max_frame_mv_sat), rep.max_luma_jump);
        add_warn("POSSIBLE_UNFLAGGED_CUT", cn, en);
    }

    rep.ok = rep.fail_codes.empty();
    return rep;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

std::string join_vec(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

bool write_text_file(const std::wstring& path, const std::string& content, bool utf8_bom) {
    FILE* fp = _wfopen(path.c_str(), L"wb");
    if (!fp) return false;
    bool ok = true;
    if (utf8_bom) {
        const uint8_t bom[3] = {0xEF, 0xBB, 0xBF};
        if (std::fwrite(bom, 1, 3, fp) != 3) ok = false;
    }
    if (ok && !content.empty()) {
        if (std::fwrite(content.data(), 1, content.size(), fp) != content.size()) ok = false;
    }
    if (std::fclose(fp) != 0) ok = false;
    return ok;
}

std::string build_summary_cn(const std::string& root_u8, const std::vector<ClipReport>& reps, int min_frames) {
    int ok_cnt = 0;
    for (const auto& r : reps) if (r.ok) ++ok_cnt;
    const int fail_cnt = static_cast<int>(reps.size()) - ok_cnt;

    std::string s;
    char buf[512];
    s += "======================================================================\r\n";
    s += "  OtterRR Capture Check - \u91C7\u96C6\u7D20\u6750\u81EA\u68C0\u6C47\u603B (CAPTURE_CHECK_SUMMARY_CN)\r\n";
    s += "======================================================================\r\n";
    s += "\u626B\u63CF\u76EE\u5F55: " + root_u8 + "\r\n";
    std::snprintf(buf, sizeof(buf),
                  "\u603B\u6BB5\u6570: %zu | \u5408\u683C / OK: %d | \u4E0D\u5408\u683C / NO: %d (\u6700\u4F4E\u5E27\u6570\u95E8\u69DB: %d)\r\n\r\n",
                  reps.size(), ok_cnt, fail_cnt, min_frames);
    s += buf;

    if (reps.empty()) {
        s += "\u672A\u5728\u8BE5\u76EE\u5F55\u4E0B\u627E\u5230\u4EFB\u4F55 .onrcap \u91C7\u96C6\u6587\u4EF6\u3002\r\n";
        return s;
    }

    for (size_t i = 0; i < reps.size(); ++i) {
        const auto& r = reps[i];
        const double gib = static_cast<double>(r.total_bytes) / (1024.0 * 1024.0 * 1024.0);
        const char* verdict = r.ok ? (r.warn_codes.empty() ? "\u5408\u683C / OK" : "\u5408\u683C(\u6709\u63D0\u793A) / OK*") : "\u4E0D\u5408\u683C / NO";
        std::snprintf(buf, sizeof(buf),
                      " | %s (%dx%d -> %dx%d, %d\u5E27, %.2f GiB) | ",
                      r.tier_label.c_str(),
                      r.render_w, r.render_h, r.output_w, r.output_h,
                      r.frame_count, gib);
        s += std::to_string(i + 1) + ". " + r.rel_name + buf + r.mode_label + " | [" + verdict + "]\r\n";
        if (!r.fail_cn.empty()) {
            s += "   -> \u4E0D\u5408\u683C\u539F\u56E0: " + join_vec(r.fail_cn, " ; ") + "\r\n";
        }
        if (!r.warn_cn.empty()) {
            s += "   -> \u63D0\u793A: " + join_vec(r.warn_cn, " ; ") + "\r\n";
        }
    }

    s += "\r\n----------------------------------------------------------------------\r\n";
    s += "\u8BF4\u660E:\r\n";
    s += "- \u8BAD\u7EC3\u91C7\u96C6/\u6D4B\u901F\u5BF9\u6BD4\u8BF7\u52A1\u5FC5\u4F7F\u7528 Mode = standard + Preset = full (\u6539\u5B8C\u540E\u5728\u83DC\u5355\u70B9 Re-init Upscaler \u6216\u91CD\u542F\u6E38\u620F)\u3002\r\n";
    s += "- \u53EA\u9700\u4E0A\u4F20\u6807\u8BB0 [\u5408\u683C / OK] \u7684 clip \u76EE\u5F55\u53CA\u672C\u6C47\u603B\u6587\u4EF6; \u8BE6\u7EC6\u6307\u6807\u89C1 CAPTURE_CHECK_DETAIL.json\u3002\r\n";
    s += "- \u82E5\u662F\u4E3A\u4E86\u53CD\u9988\u753B\u9762 Bug (\u975E\u8BAD\u7EC3\u91C7\u96C6), \u53EF\u4FDD\u7559\u51FA\u95EE\u9898\u7684 Preset \u6863\u4F4D\u53D1\u56DE\u3002\r\n";
    return s;
}

std::string build_summary_en(const std::string& root_u8, const std::vector<ClipReport>& reps, int min_frames) {
    int ok_cnt = 0;
    for (const auto& r : reps) if (r.ok) ++ok_cnt;
    const int fail_cnt = static_cast<int>(reps.size()) - ok_cnt;

    std::string s;
    char buf[512];
    s += "======================================================================\r\n";
    s += "  OtterRR Capture Check - Self-Check Summary (CAPTURE_CHECK_SUMMARY_EN)\r\n";
    s += "======================================================================\r\n";
    s += "Scanned folder: " + root_u8 + "\r\n";
    std::snprintf(buf, sizeof(buf),
                  "Total clips: %zu | OK: %d | NO (Failed): %d (min frames: %d)\r\n\r\n",
                  reps.size(), ok_cnt, fail_cnt, min_frames);
    s += buf;

    if (reps.empty()) {
        s += "No .onrcap capture files were found in this folder.\r\n";
        return s;
    }

    for (size_t i = 0; i < reps.size(); ++i) {
        const auto& r = reps[i];
        const double gib = static_cast<double>(r.total_bytes) / (1024.0 * 1024.0 * 1024.0);
        const char* verdict = r.ok ? (r.warn_codes.empty() ? "OK" : "OK (WARN)") : "NO";
        std::snprintf(buf, sizeof(buf),
                      " | %s (%dx%d -> %dx%d, %d frames, %.2f GiB) | ",
                      r.tier_label.c_str(),
                      r.render_w, r.render_h, r.output_w, r.output_h,
                      r.frame_count, gib);
        s += std::to_string(i + 1) + ". " + r.rel_name + buf + r.mode_label + " | [" + verdict + "]\r\n";
        if (!r.fail_en.empty()) {
            s += "   -> Reason: " + join_vec(r.fail_en, " ; ") + "\r\n";
        }
        if (!r.warn_en.empty()) {
            s += "   -> Note: " + join_vec(r.warn_en, " ; ") + "\r\n";
        }
    }

    s += "\r\n----------------------------------------------------------------------\r\n";
    s += "Notes:\r\n";
    s += "- For training captures & benchmark comparisons, always use Mode = standard + Preset = full\r\n";
    s += "  (click Re-init Upscaler in OptiScaler menu or restart the game after editing OtterRR.ini).\r\n";
    s += "- Share clips marked [OK] together with this summary; full telemetry is in CAPTURE_CHECK_DETAIL.json.\r\n";
    s += "- For bug reports (not training), keeping the failing Preset is fine.\r\n";
    return s;
}

std::string build_detail_json(const std::string& root_u8, const std::vector<ClipReport>& reps, int min_frames) {
    int ok_cnt = 0;
    for (const auto& r : reps) if (r.ok) ++ok_cnt;
    const int fail_cnt = static_cast<int>(reps.size()) - ok_cnt;

    std::string j;
    char buf[2048];
    j += "{\n";
    j += "  \"schema\": 1,\n";
    j += "  \"tool\": \"otterrr-cap-check\",\n";
    j += "  \"scanned_dir\": \"" + json_escape(root_u8) + "\",\n";
    std::snprintf(buf, sizeof(buf),
                  "  \"min_frames\": %d,\n  \"total_clips\": %zu,\n  \"ok_clips\": %d,\n  \"failed_clips\": %d,\n  \"clips\": [\n",
                  min_frames, reps.size(), ok_cnt, fail_cnt);
    j += buf;

    auto write_str_array = [&](const std::vector<std::string>& arr) {
        j += "[";
        for (size_t k = 0; k < arr.size(); ++k) {
            if (k) j += ", ";
            j += "\"" + json_escape(arr[k]) + "\"";
        }
        j += "]";
    };

    for (size_t i = 0; i < reps.size(); ++i) {
        const auto& r = reps[i];
        j += "    {\n";
        j += "      \"index\": " + std::to_string(i + 1) + ",\n";
        j += "      \"clip\": \"" + json_escape(r.rel_name) + "\",\n";
        j += "      \"status\": \"" + std::string(r.ok ? "OK" : "NO") + "\",\n";
        j += "      \"tier\": \"" + json_escape(r.tier_label) + "\",\n";
        j += "      \"mode\": \"" + json_escape(r.mode_label) + "\",\n";
        std::snprintf(buf, sizeof(buf),
                      "      \"render_w\": %d, \"render_h\": %d, \"output_w\": %d, \"output_h\": %d,\n"
                      "      \"frames\": %d, \"total_bytes\": %llu,\n"
                      "      \"capture_meta_hex\": \"0x%08x\", \"meta_valid\": %s, \"meta_clean_training\": %s, \"meta_custom_weights\": %s, \"meta_consistent\": %s,\n"
                      "      \"res_consistent\": %s, \"clip_frames_contiguous\": %s, \"engine_frame_gaps\": %d,\n"
                      "      \"reset_f0\": %d, \"mid_resets\": %d, \"corrupt_files\": %d,\n"
                      "      \"non_finite_img\": %llu, \"non_finite_mv\": %llu,\n"
                      "      \"hdr_max\": %.4f, \"mean_luma\": %.6f, \"mv_p50_px\": %.3f, \"mv_p95_px\": %.3f,\n"
                      "      \"max_frame_mv_sat\": %llu, \"max_luma_jump\": %.3f, \"motion_class\": \"%s\",\n",
                      r.render_w, r.render_h, r.output_w, r.output_h,
                      r.frame_count, static_cast<unsigned long long>(r.total_bytes),
                      r.capture_meta,
                      r.meta_valid ? "true" : "false",
                      r.meta_clean ? "true" : "false",
                      r.meta_custom_weights ? "true" : "false",
                      r.meta_consistent ? "true" : "false",
                      r.res_consistent ? "true" : "false",
                      r.clip_frames_contiguous ? "true" : "false",
                      r.engine_frame_gaps,
                      r.reset_f0, r.mid_resets, r.corrupt_files,
                      static_cast<unsigned long long>(r.non_finite_img),
                      static_cast<unsigned long long>(r.non_finite_mv),
                      r.hdr_max, r.mean_luma, r.mv_p50, r.mv_p95,
                      static_cast<unsigned long long>(r.max_frame_mv_sat),
                      r.max_luma_jump,
                      r.motion_class.c_str());
        j += buf;
        j += "      \"fail_codes\": "; write_str_array(r.fail_codes); j += ",\n";
        j += "      \"fail_reasons_en\": "; write_str_array(r.fail_en); j += ",\n";
        j += "      \"fail_reasons_cn\": "; write_str_array(r.fail_cn); j += ",\n";
        j += "      \"warn_codes\": "; write_str_array(r.warn_codes); j += ",\n";
        j += "      \"warn_notes_en\": "; write_str_array(r.warn_en); j += ",\n";
        j += "      \"warn_notes_cn\": "; write_str_array(r.warn_cn); j += "\n";
        j += (i + 1 < reps.size()) ? "    },\n" : "    }\n";
    }
    j += "  ]\n}\n";
    return j;
}

bool own_console_window() {
    DWORD pids[2]{};
    return GetConsoleProcessList(pids, 2) == 1;
}

void maybe_pause(int pause_mode) {
    // pause_mode: 0 = auto, 1 = force pause, -1 = no pause
    if (pause_mode < 0) return;
    if (pause_mode == 0 && !own_console_window()) return;
    std::printf("\nPress Enter to exit / \u6309\u56DE\u8F66\u952E\u9000\u51FA...");
    std::fflush(stdout);
    (void)std::getchar();
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    std::wstring target_dir;
    int pause_mode = 0; // auto
    int min_frames = kDefaultMinFrames;

    for (int i = 1; i < argc; ++i) {
        if (std::wcscmp(argv[i], L"--no-pause") == 0) {
            pause_mode = -1;
        } else if (std::wcscmp(argv[i], L"--pause") == 0) {
            pause_mode = 1;
        } else if (std::wcscmp(argv[i], L"--min-frames") == 0 && i + 1 < argc) {
            const int v = _wtoi(argv[++i]);
            if (v >= 1 && v <= 10000) min_frames = v;
        } else if (std::wcscmp(argv[i], L"-h") == 0 || std::wcscmp(argv[i], L"--help") == 0) {
            std::printf("Usage: otterrr-cap-check.exe [capture_folder] [--min-frames N] [--no-pause]\n"
                        "  - Drag-and-drop a capture folder onto otterrr-cap-check.exe, OR\n"
                        "  - Copy into a capture folder and double-click, OR\n"
                        "  - Double-click anywhere to select a folder via Windows dialog.\n");
            return 0;
        } else if (target_dir.empty()) {
            target_dir = strip_trailing_sep(argv[i]);
        }
    }

    if (target_dir.empty()) {
        const std::wstring exe_dir = get_exe_dir();
        const std::wstring cwd = get_cwd();
        if (!exe_dir.empty() && dir_has_captures_quick(exe_dir)) {
            target_dir = exe_dir;
        } else if (!cwd.empty() && _wcsicmp(cwd.c_str(), exe_dir.c_str()) != 0 && dir_has_captures_quick(cwd)) {
            target_dir = cwd;
        } else {
            if (!pick_folder_dialog(target_dir)) {
                std::printf("No folder selected. / \u672A\u9009\u62E9\u6587\u4EF6\u5939\u3002\n");
                return 0;
            }
        }
    }

    // If the user dragged an individual .onrcap file onto the exe, scan its parent folder.
    if (!is_directory(target_dir)) {
        uint64_t fsz = 0;
        if (get_file_size_u64(target_dir, fsz)) {
            const size_t pos = target_dir.find_last_of(L"\\/");
            if (pos != std::wstring::npos) {
                target_dir = strip_trailing_sep(target_dir.substr(0, pos));
            }
        }
    }

    if (!is_directory(target_dir)) {
        std::fprintf(stderr, "ERROR: Directory does not exist / \u76EE\u5F55\u4E0D\u5B58\u5728: %s\n", wide_to_utf8(target_dir).c_str());
        maybe_pause(pause_mode);
        return 2;
    }

    init_fp16_lut();

    std::vector<std::wstring> clip_dirs;
    find_clip_dirs_rec(target_dir, 0, 4, clip_dirs);

    const std::string root_u8 = wide_to_utf8(target_dir);
    std::printf("Scanning / \u6B63\u5728\u626B\u63CF: %s\n", root_u8.c_str());
    std::printf("Found %zu clip folder(s)... / \u53D1\u73B0 %zu \u4E2A\u91C7\u96C6\u7247\u6BB5...\n\n", clip_dirs.size(), clip_dirs.size());
    std::fflush(stdout);

    std::vector<uint8_t> io_buf(kChunkBytes);
    std::vector<ClipReport> reports;
    reports.reserve(clip_dirs.size());

    for (size_t i = 0; i < clip_dirs.size(); ++i) {
        const std::string label = make_relative_label(target_dir, clip_dirs[i]);
        std::printf("[%zu/%zu] Checking %s ...", i + 1, clip_dirs.size(), label.c_str());
        std::fflush(stdout);
        ClipReport r = audit_clip(target_dir, clip_dirs[i], min_frames, io_buf);
        std::printf(" [%s]\n", r.ok ? "OK" : "NO");
        std::fflush(stdout);
        reports.push_back(std::move(r));
    }

    const std::string cn_txt = build_summary_cn(root_u8, reports, min_frames);
    const std::string en_txt = build_summary_en(root_u8, reports, min_frames);
    const std::string detail_json = build_detail_json(root_u8, reports, min_frames);

    const std::wstring cn_path = join_path(target_dir, L"CAPTURE_CHECK_SUMMARY_CN.txt");
    const std::wstring en_path = join_path(target_dir, L"CAPTURE_CHECK_SUMMARY_EN.txt");
    const std::wstring js_path = join_path(target_dir, L"CAPTURE_CHECK_DETAIL.json");

    const bool w_cn = write_text_file(cn_path, cn_txt, true);
    const bool w_en = write_text_file(en_path, en_txt, false);
    const bool w_js = write_text_file(js_path, detail_json, false);

    // Print summary to console using LF so Windows text-mode stdout never doubles CR.
    std::string cn_console;
    cn_console.reserve(cn_txt.size());
    for (char ch : cn_txt) {
        if (ch != '\r') cn_console.push_back(ch);
    }
    std::printf("\n%s\n", cn_console.c_str());
    std::printf("Saved reports / \u5DF2\u8F93\u51FA\u62A5\u544A\u5230\u91C7\u96C6\u76EE\u5F55:\n");
    std::printf("  - CAPTURE_CHECK_SUMMARY_CN.txt : %s\n", w_cn ? "OK" : "WRITE FAILED");
    std::printf("  - CAPTURE_CHECK_SUMMARY_EN.txt : %s\n", w_en ? "OK" : "WRITE FAILED");
    std::printf("  - CAPTURE_CHECK_DETAIL.json    : %s\n", w_js ? "OK" : "WRITE FAILED");

    int ok_cnt = 0;
    for (const auto& r : reports) if (r.ok) ++ok_cnt;
    const bool all_ok = !reports.empty() && ok_cnt == static_cast<int>(reports.size()) && w_cn && w_en && w_js;

    maybe_pause(pause_mode);
    return all_ok ? 0 : 1;
}
