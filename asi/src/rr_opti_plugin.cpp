#include "rr_opti_plugin.hpp"

#include "rr_data_paths.hpp"
#include "rr_ini_edit.hpp"
#include "rr_lang.hpp"
#include "rr_number.hpp"
#include "rr_path_win.hpp"
#include "rr_pe_config.hpp"
#include "rr_pe_control.hpp"
#include "rr_pe_log.hpp"
#include "opennr_rr/weights.hpp"
#include "opennr_rr_api.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifndef OPENRR_BUILD_STAMP
#define OPENRR_BUILD_STAMP "dev"
#endif

namespace openrr::pe::opti_plugin {
namespace {

const OptiPluginApi* g_api = nullptr;
OptiPlugin* g_plugin = nullptr;
DeferredInitFn g_deferred_init = nullptr;
std::atomic<bool> g_active{false};
std::atomic<bool> g_provider_registered{false};
std::atomic<bool> g_disabled_at_launch{false};
std::atomic<bool> g_missing_provider_api{false};

std::string trim(std::string s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool bool_val(const std::string& s, bool def) {
    const std::string l = lower(trim(s));
    if (l == "1" || l == "true" || l == "on" || l == "yes") return true;
    if (l == "0" || l == "false" || l == "off" || l == "no") return false;
    return def;
}

bool is_existing_file(const std::string& path) {
    if (path.empty()) return false;
    const DWORD attrs = openrr::u8::attributes(path);
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

bool is_abs_path(const std::string& p) {
    return (p.size() >= 2 && p[1] == ':') || (!p.empty() && (p[0] == '\\' || p[0] == '/'));
}

std::string module_dir() {
    return std::string(openrr::pe::module_folder());
}

std::string lang_folder() {
    const std::string base = module_dir();
    if (!base.empty()) {
        const auto found = openrr::pe::installed_data_dir(openrr::u8::path(base), L"lang");
        if (!found.empty()) return openrr::u8::text(found / L"lang");
    }
    WIN32_FILE_ATTRIBUTE_DATA a{};
    if (openrr::u8::attributes_ex(base + "\\OtterRR\\lang", &a) &&
        (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
        return base + "\\OtterRR\\lang";
    return base + "\\lang";
}

std::string optiscaler_ini_path() {
    const std::string base = module_dir();
    return (base.empty() ? std::string() : base + "\\") + "OptiScaler.ini";
}

bool optiscaler_has_custom_ttf() {
    const std::string ini_path = optiscaler_ini_path();
    char hq_buf[32]{};
    openrr::u8::profile("Menu", "UseHQFont", "auto", hq_buf, sizeof(hq_buf), ini_path);
    const std::string hq = lower(trim(hq_buf));
    if (hq == "false" || hq == "0" || hq == "off" || hq == "no") return false;

    char font_buf[1024]{};
    openrr::u8::profile("Menu", "TTFFontPath", "auto", font_buf, sizeof(font_buf), ini_path);
    const std::string raw = trim(font_buf);
    if (raw.empty() || lower(raw) == "auto") return false;
    // OptiScaler passes TTFFontPath straight to ImFontAtlas::AddFontFromFileTTF (absolute or CWD-relative).
    return is_existing_file(raw);
}

bool table_needs_non_latin_font() {
    const auto& cps = openrr::lang::table().code_points;
    return std::any_of(cps.begin(), cps.end(), [](unsigned cp) { return cp > 0x00FFu; });
}

std::string pick_cjk_font_path() {
    const std::string folder = lang_folder();
    std::vector<std::string> candidates;
    const std::string& named = openrr::lang::table().font;
    if (!named.empty()) {
        candidates.push_back(is_abs_path(named) ? named : folder + "\\" + named);
    }
    candidates.push_back(folder + "\\fonts\\NotoSansCJKsc-Regular.ttf");
    candidates.push_back("C:\\Windows\\Fonts\\simhei.ttf");
    candidates.push_back("C:\\Windows\\Fonts\\msyh.ttc");
    candidates.push_back("C:\\Windows\\Fonts\\YuGothR.ttc");
    candidates.push_back("C:\\Windows\\Fonts\\meiryo.ttc");
    candidates.push_back("C:\\Windows\\Fonts\\malgun.ttf");
    for (std::string& c : candidates) {
        std::replace(c.begin(), c.end(), '/', '\\');
        if (is_existing_file(c)) return c;
    }
    return {};
}

struct IniStamp {
    uint64_t mtime = 0;
    uint64_t size = 0;
    bool valid() const { return mtime != 0; }
    bool operator==(const IniStamp& o) const { return mtime == o.mtime && size == o.size; }
    bool operator!=(const IniStamp& o) const { return !(*this == o); }
};

IniStamp ini_stamp(const std::string& path) {
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!openrr::u8::attributes_ex(path, &d)) return {};
    return {
        (uint64_t(d.ftLastWriteTime.dwHighDateTime) << 32) | d.ftLastWriteTime.dwLowDateTime,
        (uint64_t(d.nFileSizeHigh) << 32) | d.nFileSizeLow,
    };
}

enum class FontRepairResult { Unreadable, CustomFont, Ok, Repaired };

FontRepairResult repair_cjk_font_ini(const std::string& ini_path, const std::string& font_path,
                                     bool allow_create, bool force_font_path, IniStamp* out_stamp) {
    openrr::ini_edit::Ini opti_ini{openrr::u8::path(ini_path)};
    const auto refreshed = opti_ini.refresh();
    using Refresh = openrr::ini_edit::Ini::Refresh;
    if (refreshed == Refresh::Failed || (refreshed == Refresh::Missing && !allow_create))
        return FontRepairResult::Unreadable;

    auto strip_ini_val = [](std::string v) {
        v = trim(v);
        if (!v.empty() && (v.front() == '"' || v.front() == '\'')) {
            const size_t end = v.find(v.front(), 1);
            return end != std::string::npos ? v.substr(1, end - 1) : v.substr(1);
        }
        return trim(v);
    };

    const std::string hq = lower(strip_ini_val(opti_ini.get("Menu", "UseHQFont", "auto")));
    const bool hq_disabled = (hq == "false" || hq == "0" || hq == "off" || hq == "no");
    const std::string cur_font = strip_ini_val(opti_ini.get("Menu", "TTFFontPath", "auto"));
    const bool font_auto = cur_font.empty() || lower(cur_font) == "auto";

    if (!force_font_path && !font_auto) {
        if (lower(cur_font) != lower(font_path)) return FontRepairResult::CustomFont;
        if (!hq_disabled) return FontRepairResult::Ok;
    }

    opti_ini.set("Menu", "UseHQFont", "true");
    if (force_font_path || font_auto) {
        opti_ini.set("Menu", "TTFFontPath", font_path);
    }
    if (!opti_ini.save(/*notify_config=*/false)) return FontRepairResult::Unreadable;
    if (out_stamp) *out_stamp = ini_stamp(ini_path);
    return FontRepairResult::Repaired;
}

struct PendingFontGuard {
    std::mutex mutex;
    std::atomic<bool> active{false};
    bool watcher_running = false; // guarded by mutex
    std::string ini_path;
    std::string font_path;
    IniStamp last_known_stamp{};
    IniStamp pending_stamp{};
    ULONGLONG change_seen_ms = 0;
    ULONGLONG last_check_ms = 0;
    ULONGLONG last_write_ms = 0;
};

// Immortal singleton allocated lazily only when armed; never constructed or destroyed during DllMain/ExitProcess.
std::atomic<PendingFontGuard*> g_pending_font_ptr{nullptr};

void poll_pending_font();

DWORD WINAPI pending_font_watcher(void* param) {
    HMODULE self = static_cast<HMODULE>(param);
    PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
    while (g) {
        Sleep(500);
        if (g->active.load(std::memory_order_acquire)) {
            poll_pending_font();
            continue;
        }
        std::lock_guard<std::mutex> lock(g->mutex);
        if (!g->active.load(std::memory_order_relaxed)) {
            g->watcher_running = false;
            break;
        }
    }
    if (self) FreeLibraryAndExitThread(self, 0);
    return 0;
}

void arm_pending_font(const std::string& ini_path, const std::string& font_path, IniStamp stamp) {
    PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
    if (!g) {
        auto* fresh = new PendingFontGuard();
        if (g_pending_font_ptr.compare_exchange_strong(g, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
            g = fresh;
        } else {
            delete fresh;
        }
    }
    bool spawn_watcher = false;
    {
        std::lock_guard<std::mutex> lock(g->mutex);
        g->ini_path = ini_path;
        g->font_path = font_path;
        g->last_known_stamp = stamp;
        g->pending_stamp = {};
        g->change_seen_ms = 0;
        g->last_check_ms = GetTickCount64();
        g->last_write_ms = g->last_check_ms;
        g->active.store(true, std::memory_order_release);
        if (!g->watcher_running) {
            g->watcher_running = true;
            spawn_watcher = true;
        }
    }
    if (spawn_watcher) {
        HMODULE self = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                           reinterpret_cast<LPCWSTR>(&pending_font_watcher), &self);
        HANDLE t = CreateThread(nullptr, 0, &pending_font_watcher, self, 0, nullptr);
        if (t) {
            CloseHandle(t);
        } else {
            std::lock_guard<std::mutex> lock(g->mutex);
            g->watcher_running = false;
            if (self) FreeLibrary(self);
        }
    }
}

void poll_pending_font() {
    PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
    if (!g || !g->active.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lock(g->mutex, std::try_to_lock);
    if (!lock.owns_lock() || !g->active.load(std::memory_order_relaxed)) return;

    const ULONGLONG now = GetTickCount64();
    if (now >= g->last_check_ms && (now - g->last_check_ms) < 500) return;
    g->last_check_ms = now;

    const IniStamp cur_stamp = ini_stamp(g->ini_path);
    if (!cur_stamp.valid() || cur_stamp == g->last_known_stamp) {
        g->pending_stamp = {};
        g->change_seen_ms = 0;
        return;
    }
    if (cur_stamp != g->pending_stamp) {
        g->pending_stamp = cur_stamp;
        g->change_seen_ms = now;
        return;
    }
    // Wait until OptiScaler.ini has been stable for 1.5s and at least 2.0s passed since our last write.
    if (now < g->change_seen_ms || (now - g->change_seen_ms) < 1500) return;
    if (now < g->last_write_ms || (now - g->last_write_ms) < 2000) return;

    IniStamp new_stamp{};
    const FontRepairResult r = repair_cjk_font_ini(g->ini_path, g->font_path, /*allow_create=*/false,
                                                   /*force_font_path=*/false, &new_stamp);
    if (r == FontRepairResult::Repaired) {
        g->last_known_stamp = new_stamp;
        g->pending_stamp = {};
        g->change_seen_ms = 0;
        g->last_write_ms = now;
        openrr::pe::log("[OtterRR] restored OptiScaler.ini [Menu] TTFFontPath after external save");
    } else if (r == FontRepairResult::CustomFont) {
        // User manually configured a different custom TTF font; respect their edit and stop guarding.
        g->last_known_stamp = cur_stamp;
        g->pending_stamp = {};
        g->change_seen_ms = 0;
        g->active.store(false, std::memory_order_release);
    } else if (r == FontRepairResult::Ok) {
        g->last_known_stamp = cur_stamp;
        g->pending_stamp = {};
        g->change_seen_ms = 0;
    } else {
        g->last_write_ms = now;
    }
}

const char* tr_id(const char* text, const char* id_suffix) {
    thread_local char buf[512];
    std::snprintf(buf, sizeof(buf), "%s%s", text ? text : "", id_suffix ? id_suffix : "");
    return buf;
}

std::string fmt(const char* pattern, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, pattern);
    std::vsnprintf(buf, sizeof(buf), pattern, ap);
    va_end(ap);
    return std::string(buf);
}

struct TabState {
    openrr::ini_edit::Ini ini{openrr::u8::path(module_dir()) / L"OtterRR.ini"};
    openrr::ini_edit::Ini legacy_ini{openrr::u8::path(module_dir()) / L"openrr-amd.ini"};
    bool ini_missing = false;
    bool legacy_ready = false;
    bool opti_font_ready_at_launch = false;
    bool font_checked = false;
    bool font_configured_pending_restart = false;
    std::string font_error;
    float dm_scale_ini = -1.0f;
    float dm_scale_edit = 1.0f;
    ULONGLONG last_draw_ms = 0;
    bool reinit_requested_notice = false;
    ULONGLONG reinit_notice_until = 0;
    std::vector<std::pair<std::string, std::string>> cached_langs;
    ULONGLONG langs_checked_ms = 0;

    struct PresetAvailability {
        bool balanced_ok = true;
        bool performance_ok = true;
        bool v2_ok = false;
        std::string reason;
        std::string v2_reason;
        std::string probed_dlssd;
        bool gfx11 = false;
        ULONGLONG checked_ms = 0;
    } preset_probe;

    void refresh_preset_availability(const openrr::control::Shared& st) {
        const ULONGLONG now = GetTickCount64();
        const std::string cur_dlssd = st.weights_source;
        if (preset_probe.checked_ms != 0 && (now - preset_probe.checked_ms) < 2000 &&
            preset_probe.probed_dlssd == cur_dlssd && preset_probe.gfx11 == bool(st.gfx11_shaders)) {
            return;
        }
        preset_probe.checked_ms = now;
        preset_probe.probed_dlssd = cur_dlssd;
        preset_probe.gfx11 = bool(st.gfx11_shaders);
        preset_probe.balanced_ok = true;
        preset_probe.performance_ok = true;
        preset_probe.v2_ok = false;
        preset_probe.reason.clear();
        preset_probe.v2_reason.clear();

        // Runtime already confirmed HeadFA kernels are unavailable on this GPU (e.g., RDNA3 / shaders-gfx11).
        if (st.rr_active && st.preset_note[0] &&
            (std::strstr(st.preset_note, "HeadFA kernels unavailable") ||
             std::strstr(st.preset_note, "HeadFA build failed"))) {
            preset_probe.balanced_ok = false;
            preset_probe.performance_ok = false;
            preset_probe.v2_ok = false;
            preset_probe.reason = st.preset_note;
            preset_probe.v2_reason = st.preset_note;
            return;
        }

        const std::filesystem::path base = openrr::u8::path(module_dir());
        std::filesystem::path data_dir = openrr::pe::installed_data_dir(base, L"patches");
        if (data_dir.empty()) data_dir = openrr::pe::installed_data_dir(base, L"shaders");
        if (data_dir.empty()) data_dir = base / L"OtterRR";

        const std::filesystem::path shader_dir = data_dir / (st.gfx11_shaders ? L"shaders-gfx11" : L"shaders");
        const bool hfa_spvs =
            is_existing_file(openrr::u8::text(shader_dir / L"dec_up_32_64_64_f_hfa_lt.spv")) &&
            is_existing_file(openrr::u8::text(shader_dir / L"dec_head_32_64_f_hfa_lt.spv")) &&
            is_existing_file(openrr::u8::text(shader_dir / L"dec_up_64_64_96_f_hfa_lt.spv")) &&
            is_existing_file(openrr::u8::text(shader_dir / L"dec_dfn_64_64_f_hfa_lt.spv"));
        if (!hfa_spvs) {
            const char* shader_subdir = st.gfx11_shaders ? "OtterRR\\shaders-gfx11" : "OtterRR\\shaders";
            preset_probe.balanced_ok = false;
            preset_probe.performance_ok = false;
            preset_probe.v2_ok = false;
            preset_probe.reason = std::string("4-Dec HeadFA shaders missing in ") + shader_subdir;
            preset_probe.v2_reason = std::string("v2 shaders missing in ") + shader_subdir;
            return;
        }

        std::string dll_base_sha, dll_pe_ver, dll_err;
        bool dll_checked = false;
        bool dll_supported = true;
        if (!cur_dlssd.empty()) {
            const std::string clean_weights = openrr::pe::strip_weights_source_version(cur_dlssd);
            const std::string low_weights = lower(clean_weights);
            const bool is_dll = low_weights.size() >= 4 &&
                                low_weights.compare(low_weights.size() - 4, 4, ".dll") == 0;
            if (is_dll) {
                dll_checked = true;
                dll_supported = onr::probe_dll_base_fingerprint(
                    openrr::u8::path(clean_weights).wstring(), dll_base_sha, dll_pe_ver, dll_err);
            }
        }

        const auto check_patch = [&](const wchar_t* fname, std::string& out_why) -> bool {
            const auto probe = onr::probe_onrwdiff_header((data_dir / L"patches" / fname).wstring());
            if (!probe.valid) {
                out_why = probe.error;
                return false;
            }
            if (dll_checked) {
                if (!dll_supported) {
                    out_why = dll_err.empty() ? "unsupported nvngx_dlssd.dll" : dll_err;
                    return false;
                }
                if (dll_base_sha != probe.base_payload_sha256) {
                    out_why = "nvngx_dlssd.dll base version mismatch";
                    return false;
                }
            }
            return true;
        };

        std::string why_bal, why_perf, why_v2;
        preset_probe.balanced_ok = check_patch(L"balanced.onrwdiff", why_bal);
        preset_probe.performance_ok = check_patch(L"performance.onrwdiff", why_perf);
        if (!preset_probe.balanced_ok) preset_probe.reason = why_bal;
        else if (!preset_probe.performance_ok) preset_probe.reason = why_perf;

        const auto v2_c1_path = data_dir / L"patches" / L"v2.onrv2c1";
        const bool v2_c1 = is_existing_file(openrr::u8::text(v2_c1_path));
        uint16_t v2_hid = 0u;
        uint32_t v2_flags = 0u;
        const bool v2_c1_probed = v2_c1 && onr::probe_onrv2c1_dec0_hid(v2_c1_path.wstring(), v2_hid, &v2_flags);
        const bool need_k32_sss = !st.gfx11_shaders && v2_c1_probed &&
                                  ((v2_flags & onr::kV2FlagK32Steady) != 0u) &&
                                  ((v2_flags & onr::kV2FlagK32Sss) != 0u);
        const bool v2_spvs =
            is_existing_file(openrr::u8::text(shader_dir / L"enc_slim_1p_4w_shqk_lt.spv")) &&
            is_existing_file(openrr::u8::text(shader_dir / L"dec_slim_1p_4w_nolf_shqk_lt.spv")) &&
            is_existing_file(openrr::u8::text(shader_dir / L"dec_l2_1p_2w_lt.spv")) &&
            is_existing_file(openrr::u8::text(shader_dir / L"dec_l3_1p_1w_lt.spv")) &&
            is_existing_file(openrr::u8::text(shader_dir / L"enc_stage_160_256_160_f_relu_lt.spv")) &&
            (!need_k32_sss ||
             (is_existing_file(openrr::u8::text(shader_dir / L"enc0_attr_f_k32sss_lt.spv")) &&
              is_existing_file(openrr::u8::text(shader_dir / L"d3d_enc0_attr_f_k32sss_lt.spv"))));
        if (!v2_spvs) {
            preset_probe.v2_ok = false;
            preset_probe.v2_reason = "v2 shaders unavailable";
        } else if (!v2_c1) {
            preset_probe.v2_ok = false;
            preset_probe.v2_reason = "v2.onrv2c1 missing in OtterRR\\patches";
        } else if (st.rr_active && st.preset_note[0] &&
                   (std::strstr(st.preset_note, "v2 requires RDNA4") ||
                    std::strstr(st.preset_note, "v2 shaders missing") ||
                    std::strstr(st.preset_note, "v2 build failed"))) {
            preset_probe.v2_ok = false;
            preset_probe.v2_reason = st.preset_note;
        } else {
            preset_probe.v2_ok = check_patch(L"v2.onrwdiff", why_v2);
            if (!preset_probe.v2_ok) preset_probe.v2_reason = why_v2;
        }
    }

    void refresh_langs() {
        const ULONGLONG now = GetTickCount64();
        if (!cached_langs.empty() && langs_checked_ms != 0 && (now - langs_checked_ms) < 1500) return;
        langs_checked_ms = now;
        cached_langs = openrr::lang::list(lang_folder());
    }

    std::string get_opt(const char* key, const char* def = "") const {
        if (auto v = ini.try_get("OtterRR", key)) return *v;
        if (auto v = ini.try_get("OpenRR", key)) return *v;
        if (legacy_ready) {
            if (auto v = legacy_ini.try_get("OtterRR", key)) return *v;
            if (auto v = legacy_ini.try_get("OpenRR", key)) return *v;
        }
        return def ? std::string(def) : std::string();
    }

    void set_opt(const char* key, const std::string& val) {
        if (ini_missing && legacy_ready) {
            openrr::ini_edit::migrate_legacy_ini(ini, legacy_ini);
            ini_missing = false;
        } else {
            (void)ini.rename_section_if_absent("OpenRR", "OtterRR");
        }
        ini.set("OtterRR", key, val);
    }

    void sync_language() {
        if (!font_checked) {
            opti_font_ready_at_launch = optiscaler_has_custom_ttf();
            font_checked = true;
        }
        (void)openrr::lang::sync(lang_folder(), get_opt("Language", ""));
        if (table_needs_non_latin_font() && !opti_font_ready_at_launch) {
            openrr::lang::suspended() = true;
        } else {
            openrr::lang::suspended() = false;
        }
    }

    bool checkbox_ini(const char* label, const char* id_suffix, const char* key, bool def) {
        bool v = bool_val(get_opt(key, def ? "true" : "false"), def);
        if (g_api->Checkbox(tr_id(label, id_suffix), &v)) {
            set_opt(key, v ? "true" : "false");
            return true;
        }
        return false;
    }

    void draw() {
        using openrr::lang::tr;

        const ULONGLONG now_draw = GetTickCount64();
        const bool tab_reopened = (last_draw_ms == 0) || (now_draw >= last_draw_ms && (now_draw - last_draw_ms) > 250);
        last_draw_ms = now_draw;

        ini_missing = (ini.refresh() == openrr::ini_edit::Ini::Refresh::Missing);
        legacy_ready = ini_missing && (legacy_ini.refresh() == openrr::ini_edit::Ini::Refresh::Ready);
        sync_language();

        const openrr::control::Shared st = openrr::pe::control::snapshot();
        const char* api_name = st.route == 1 ? "D3D12" : st.route == 2 ? "Vulkan" : "Standby";
        const char* build_str = st.asi_build[0] ? st.asi_build : OPENRR_BUILD_STAMP;

        // ---- Status card ----
        g_api->Section(tr("Status"));
        g_api->TextDisabled(fmt("OtterRR %s (%s)  |  %s",
                                ONR_RR_RUNTIME_VERSION, build_str, api_name)
                                .c_str());

        if (g_missing_provider_api.load(std::memory_order_acquire)) {
            g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f,
                               tr("OptiScaler Plugin API v3 (RegisterProvider) is unavailable. Please update to OptiScaler v0.10 nightly."));
        } else if (g_disabled_at_launch.load(std::memory_order_acquire)) {
            g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f,
                               tr("OtterRR provider registration was disabled at startup ([OtterRR] Enabled = false). Enable it below and restart the game."));
        } else if (!g_provider_registered.load(std::memory_order_acquire)) {
            g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f,
                               tr("OtterRR could not register as an OptiScaler DLSSD provider. Check OtterRR.log."));
        } else if (!st.rr_active) {
            g_api->TextDisabled(tr("Idle: waiting for the game to create a DLSS Ray Reconstruction feature."));
            if (st.message[0]) {
                g_api->TextDisabled(fmt(tr("Note: %s"), st.message).c_str());
            }
        } else {
            const char* st_name = st.state == ONR_RR_STATE_READY    ? tr("Ready")
                                : st.state == ONR_RR_STATE_BUILDING ? tr("Building network...")
                                : st.state == ONR_RR_STATE_FAILED   ? tr("Failed")
                                                                    : tr("Unknown");
            const bool show_msg = st.message[0] &&
                                  !(st.state == ONR_RR_STATE_READY && lower(trim(st.message)) == "ready");
            const std::string state_line = fmt(tr("State: %s%s%s%s"), st_name,
                                               show_msg ? " (" : "", show_msg ? st.message : "", show_msg ? ")" : "");
            if (st.state == ONR_RR_STATE_READY) {
                g_api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, state_line.c_str());
            } else if (st.state == ONR_RR_STATE_BUILDING) {
                g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f, state_line.c_str());
            } else if (st.state == ONR_RR_STATE_FAILED) {
                g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f, state_line.c_str());
            } else {
                g_api->Text(state_line.c_str());
            }

            const char* be_name = st.backend == ONR_RR_BACKEND_D3D12       ? tr("D3D12 Direct")
                                : st.backend == ONR_RR_BACKEND_VULKAN_HOST ? tr("Vulkan Native")
                                                                           : tr("Vulkan Bridge");
            g_api->Text(fmt(tr("Backend: %s"), be_name).c_str());
            if (st.backend_message[0]) {
                g_api->TextDisabled(fmt(tr("Backend note: %s"), st.backend_message).c_str());
            }
            if (st.state == ONR_RR_STATE_READY && st.backend == ONR_RR_BACKEND_D3D12 && st.sampler_fallback) {
                g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f,
                                   tr("History sampler fallback active (manual post blend; check OtterRR.log)"));
                if (st.sampler_fallback_reason[0]) {
                    g_api->ItemTooltip(st.sampler_fallback_reason);
                }
            }
            if (st.render_width && st.output_width) {
                g_api->Text(fmt(tr("Resolution: %ux%u -> %ux%u"),
                                st.render_width, st.render_height, st.output_width, st.output_height)
                                .c_str());
            }
            g_api->Text(fmt(tr("GPU time (raw): %.2f ms (p50 %.2f ms, p95 %.2f ms)  |  Frames: %u"),
                            double(st.gpu_raw_last), double(st.gpu_raw_p50), double(st.gpu_raw_p95), st.frames)
                            .c_str());
            g_api->TextDisabled(fmt(tr("Est. w/o async preemption: %.2f ms (avg %.2f ms)"),
                                    double(st.gpu_ms_last), double(st.gpu_ms_average))
                                    .c_str());
            if (st.weights_source[0]) {
                g_api->TextDisabled(fmt(tr("Weights: %s"), st.weights_source).c_str());
            }
        }
        if (st.coexist_mochi) {
            g_api->TextDisabled(tr("Coexistence: dlssnr-amd.asi detected (Direct path active)"));
        }

        // ---- Execution & Backend card ----
        g_api->Section(tr("Execution & Backend"));
        checkbox_ini(tr("Enable OtterRR (Ray Reconstruction)"), "##rr_enabled", "Enabled", true);
        g_api->ItemTooltip(tr("Registers OtterRR as an OptiScaler Ray Reconstruction provider (restart required when toggling). Use OptiScaler's Upscalers -> RR Upscaler selector to switch providers live."));

        const std::string be = lower(trim(get_opt("Backend", "auto")));
        int32_t be_idx = (be == "d3d12") ? 1 : (be == "vulkan") ? 2 : 0;
        const char* be_items[] = {
            tr("Auto (D3D12 Direct preferred)"),
            tr("D3D12 Direct"),
            tr("Vulkan Bridge"),
        };
        if (g_api->Combo(tr_id(tr("D3D12 Backend"), "##rr_backend"), &be_idx, be_items, 3, nullptr)) {
            set_opt("Backend", be_idx == 1 ? "d3d12" : be_idx == 2 ? "vulkan" : "auto");
        }

        const std::string raw_mode = get_opt("Mode", "standard");
        const int32_t mode_idx = openrr::pe::network_mode_level(raw_mode); // 0 fidelity (alias: legacy), 1 standard
        bool trigger_reinit = false;
        const bool is_gfx11 = bool(st.gfx11_shaders);
        if (is_gfx11) {
            refresh_preset_availability(st);
        }
        const std::string raw_preset = get_opt("Preset", "");
        const int32_t parsed_preset = raw_preset.empty()
                                          ? ((lower(trim(raw_mode)) == "fast" || lower(trim(raw_mode)) == "experimental" || lower(trim(raw_mode)) == "2") ? 3 : openrr::pe::kPresetAuto)
                                          : openrr::pe::performance_preset_level(raw_preset);
        const int32_t preset_level = openrr::pe::resolve_performance_preset(parsed_preset, is_gfx11);
        bool more_presets = bool_val(get_opt("MorePresets", "false"), false);
        const int32_t current_level = (mode_idx == 0) ? -1 : preset_level;

        // Architecture-aware preset selector:
        //   RDNA4 (gfx12): Full (Default), Quality; Fidelity (Not Recommended) under More Presets.
        //   RDNA3 (gfx11): Fidelity (Best Quality), Full, Quality (Default), Ultra Performance; Balanced/Performance/v2.1 under More Presets.
        // Existing explicit INI choices stay visible even when More Presets is unchecked.
        int32_t slot_levels[7]{};
        const char* preset_items[7]{};
        bool preset_disabled[7]{};
        int32_t item_count = 0;
        auto add_slot = [&](int32_t lvl, const char* label, bool disabled) {
            slot_levels[item_count] = lvl;
            preset_items[item_count] = label;
            preset_disabled[item_count] = disabled;
            ++item_count;
        };
        if (is_gfx11) {
            add_slot(-1, tr("Fidelity (Best Quality)"), false);
            add_slot(0, tr("Full"), false);
            add_slot(1, tr("Quality (Default)"), false);
            if (more_presets || current_level == 2) add_slot(2, tr("Balanced"), !preset_probe.balanced_ok);
            if (more_presets || current_level == 3) add_slot(3, tr("Performance"), !preset_probe.performance_ok);
            add_slot(4, tr("Ultra Performance"), false);
            if (more_presets || current_level == 5) add_slot(5, tr("v2.1 (Not Recommended)"), !preset_probe.v2_ok);
        } else {
            add_slot(0, tr("Full (Default)"), false);
            add_slot(1, tr("Quality"), false);
            if (more_presets || current_level == -1) add_slot(-1, tr("Fidelity (Not Recommended)"), false);
        }

        int32_t combo_idx = 0;
        for (int32_t i = 0; i < item_count; ++i) {
            if (slot_levels[i] == current_level) { combo_idx = i; break; }
        }
        if (g_api->Combo(tr_id(tr("Performance Preset"), "##rr_preset"), &combo_idx, preset_items, item_count, preset_disabled)) {
            const int32_t clamped = std::clamp(combo_idx, int32_t(0), item_count - 1);
            const int32_t chosen = slot_levels[clamped];
            if (chosen == -1) {
                set_opt("Mode", "fidelity");
            } else {
                set_opt("Mode", "standard");
                set_opt("Preset", openrr::pe::performance_preset_key(chosen));
            }
            trigger_reinit = true;
        }
        g_api->ItemTooltip(is_gfx11
                               ? tr("Fidelity (Best Quality): unpruned reference kernels, highest visual quality & slowest. Full: fast-pipeline baseline (+0 MB VRAM). Quality (Default): recommended fast RDNA3 preset (+0 MB VRAM). Ultra Performance: maximum speed & lower VRAM. Enable More Presets below for Balanced, Performance, and v2.1 (Not Recommended).")
                               : tr("Full (Default): Wave64 stock-weight baseline (highest recommended quality). Quality: faster Wave64 preset with minimal quality impact. Enable More Presets below for Fidelity (Not Recommended)."));
        if (g_api->Checkbox(tr_id(tr("More Presets"), "##rr_more_presets"), &more_presets)) {
            set_opt("MorePresets", more_presets ? "true" : "false");
        }
        g_api->ItemTooltip(is_gfx11
                               ? tr("Show additional presets (Balanced, Performance, v2.1 (Not Recommended)) in the dropdown above.")
                               : tr("Show additional preset (Fidelity (Not Recommended)) in the dropdown above."));
        if (is_gfx11) {
            if (current_level == 5 && !preset_probe.v2_ok && !preset_probe.v2_reason.empty()) {
                g_api->TextDisabled(fmt(tr("v2.1 (Not Recommended) preset unavailable: %s"), preset_probe.v2_reason.c_str()).c_str());
            }
            if ((!preset_probe.balanced_ok || !preset_probe.performance_ok) && !preset_probe.reason.empty()) {
                g_api->TextDisabled(fmt(tr("Some performance presets unavailable: %s"), preset_probe.reason.c_str()).c_str());
            }
        }

        if (trigger_reinit && st.rr_active && OPTI_API_HAS(g_api, ReInitUpscalers)) {
            ini.save();
            if (g_api->ReInitUpscalers(g_plugin)) {
                reinit_requested_notice = true;
                reinit_notice_until = GetTickCount64() + 3000;
            }
        }

        if (st.rr_active) {
            const char* active_presets[] = {
                tr("Full"),
                tr("Quality"),
                tr("Balanced"),
                tr("Performance"),
                tr("Ultra Performance"),
                tr("v2.1 (Not Recommended)"),
            };
            if (st.fast_mode == 0) {
                g_api->TextDisabled(fmt(tr("Runtime: %s"),
                                        is_gfx11 ? tr("Fidelity (Best Quality)")
                                                 : tr("Fidelity (Not Recommended)")).c_str());
            } else if (st.fast_mode == 2) {
                g_api->TextDisabled(fmt(tr("Runtime: %s"), tr("Building fast kernels")).c_str());
            } else if (st.fast_mode == 3) {
                g_api->TextDisabled(fmt(tr("Runtime: %s"), tr("Fast kernels unavailable")).c_str());
            } else {
                const uint32_t ap = st.active_preset < 6 ? st.active_preset : 0;
                if (openrr::pe::is_preset_fallback_note(st.preset_note)) {
                    g_api->TextDisabled(fmt(tr("Runtime: Standard - %s (%s)"), active_presets[ap], st.preset_note).c_str());
                } else {
                    g_api->TextDisabled(fmt(tr("Runtime: Standard - %s"), active_presets[ap]).c_str());
                }
            }
        }

        const std::string cs = lower(trim(get_opt("CoexistSplit", "auto")));
        int32_t cs_idx = (cs == "off" || cs == "0" || cs == "false") ? 1 : 0;
        const char* cs_items[] = {
            tr("Auto (disable split when dlssnr-amd is present)"),
            tr("Off (never split command lists)"),
        };
        if (g_api->Combo(tr_id(tr("Coexist Split"), "##rr_coexist"), &cs_idx, cs_items, 2, nullptr)) {
            set_opt("CoexistSplit", cs_idx == 1 ? "off" : "auto");
        }

        const std::string hw = lower(trim(get_opt("HardwareDepth", "auto")));
        int32_t hw_idx = (hw == "true" || hw == "1" || hw == "on" || hw == "yes") ? 1
                       : (hw == "false" || hw == "0" || hw == "off" || hw == "no") ? 2
                                                                                   : 0;
        const char* hw_items[] = {
            tr("Auto"),
            tr("Hardware Depth (NDC)"),
            tr("Linear Depth"),
        };
        if (g_api->Combo(tr_id(tr("Depth Type"), "##rr_depth"), &hw_idx, hw_items, 3, nullptr)) {
            set_opt("HardwareDepth", hw_idx == 1 ? "true" : hw_idx == 2 ? "false" : "auto");
        }

        const std::string vkl = lower(trim(get_opt("VkInputLayout", "shader_read")));
        int32_t vkl_idx = (vkl == "general") ? 1 : 0;
        const char* vkl_items[] = {
            tr("Shader Read Optimal"),
            tr("General"),
        };
        if (g_api->Combo(tr_id(tr("Vulkan Input Layout"), "##rr_vk_layout"), &vkl_idx, vkl_items, 2, nullptr)) {
            set_opt("VkInputLayout", vkl_idx == 1 ? "general" : "shader_read");
        }

        if (OPTI_API_HAS(g_api, ReInitUpscalers)) {
            g_api->Spacing();
            if (g_api->Button(tr_id(tr("Re-init Upscaler"), "##rr_reinit"))) {
                ini.save();
                if (g_api->ReInitUpscalers(g_plugin)) {
                    reinit_requested_notice = true;
                    reinit_notice_until = GetTickCount64() + 3000;
                }
            }
            g_api->ItemTooltip(tr("Recreates active upscalers so backend or depth changes take effect without restarting."));
            if (reinit_requested_notice && GetTickCount64() < reinit_notice_until) {
                g_api->SameLine();
                g_api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, tr("Re-init requested"));
            }
        }

        // ---- Guides card ----
        g_api->Section(tr("Guides"));
        checkbox_ini(tr("Use Disocclusion Mask"), "##rr_dm_use", "UseDisocclusionMask", true);
        checkbox_ini(tr("Invert Disocclusion Mask"), "##rr_dm_inv", "InvertDisocclusionMask", false);
        checkbox_ini(tr("Clamp Disocclusion Mask (0..1)"), "##rr_dm_clamp", "ClampDisocclusionMask", true);

        const float ini_scale = std::clamp(openrr::parse_float(get_opt("DisocclusionMaskScale", "1.0"), 1.0f), 0.1f, 4.0f);
        if (tab_reopened || ini_scale != dm_scale_ini) {
            dm_scale_ini = ini_scale;
            dm_scale_edit = ini_scale;
        }
        (void)g_api->SliderFloat(tr_id(tr("Disocclusion Mask Scale"), "##rr_dm_scale"), &dm_scale_edit, 0.1f, 4.0f, "%.2f");
        if (g_api->ItemDeactivatedAfterEdit()) {
            dm_scale_edit = std::clamp(dm_scale_edit, 0.1f, 4.0f);
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2f", double(dm_scale_edit));
            set_opt("DisocclusionMaskScale", buf);
            dm_scale_ini = dm_scale_edit;
        }

        g_api->Separator();
        checkbox_ini(tr("Use SSS Guide (ColorBeforeFog)"), "##rr_sss", "UseSssGuide", true);
        checkbox_ini(tr("Use Responsivity Mask"), "##rr_resp", "UseResponsivityMask", false);
        checkbox_ini(tr("Use Color Before Transparency"), "##rr_cbt", "UseColorBeforeTransparency", false);
        checkbox_ini(tr("Use Depth of Field Guide"), "##rr_dof", "UseDepthOfFieldGuide", false);
        checkbox_ini(tr("Use Reflection Motion Vectors"), "##rr_smv", "UseReflectionMotionVectors", false);
        checkbox_ini(tr("Use Transparency Layer Opacity & Motion"), "##rr_tl", "UseLayerOpacityAndMotion", false);

        // ---- Language card ----
        g_api->Section(tr("Language"));
        refresh_langs();
        std::vector<const char*> lang_items;
        lang_items.reserve(cached_langs.size());
        int32_t lang_sel = 0;
        const std::string lang_cur = lower(trim(get_opt("Language", "")));
        for (const auto& [stem, shown] : cached_langs) {
            // While OptiScaler lacks a CJK font, show ASCII stem for non-ASCII language labels so the dropdown stays readable.
            const bool has_non_ascii = std::any_of(shown.begin(), shown.end(),
                                                   [](unsigned char ch) { return ch >= 0x80; });
            lang_items.push_back((!opti_font_ready_at_launch && has_non_ascii && !stem.empty())
                                     ? stem.c_str()
                                     : shown.c_str());
            if (lower(stem) == lang_cur) lang_sel = int32_t(lang_items.size()) - 1;
        }
        if (!lang_items.empty() &&
            g_api->Combo(tr_id(tr("Language"), "##rr_lang"), &lang_sel, lang_items.data(), int32_t(lang_items.size()), nullptr)) {
            if (lang_sel >= 0 && size_t(lang_sel) < cached_langs.size()) {
                set_opt("Language", cached_langs[size_t(lang_sel)].first);
                openrr::pe::log("[OtterRR] Language -> %s", cached_langs[size_t(lang_sel)].first.c_str());
            }
        }
        g_api->ItemTooltip(tr("OtterRR\\lang\\<name>.txt; the file reloads when it changes."));

        if (table_needs_non_latin_font() && !opti_font_ready_at_launch) {
            if (font_configured_pending_restart) {
                g_api->TextColored(0.45f, 0.85f, 0.45f, 1.0f,
                                   tr("Updated OptiScaler.ini ([Menu] TTFFontPath). Restart the game to display non-Latin text."));
            } else {
                g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f,
                                   tr("OptiScaler's built-in font has Latin glyphs only. Configure [Menu] TTFFontPath in OptiScaler.ini and restart to display this language."));
                if (g_api->Button(tr_id(tr("Configure CJK Font in OptiScaler.ini"), "##rr_cfg_font"))) {
                    const std::string font_path = pick_cjk_font_path();
                    if (font_path.empty()) {
                        font_error = tr("No CJK font file found in OtterRR\\lang\\fonts or C:\\Windows\\Fonts.");
                    } else {
                        const std::string opti_path = optiscaler_ini_path();
                        IniStamp stamp{};
                        if (repair_cjk_font_ini(opti_path, font_path, /*allow_create=*/true,
                                                /*force_font_path=*/true, &stamp) == FontRepairResult::Repaired) {
                            arm_pending_font(opti_path, font_path, stamp);
                            font_configured_pending_restart = true;
                            font_error.clear();
                            openrr::pe::log("[OtterRR] configured OptiScaler.ini [Menu] TTFFontPath = %s", font_path.c_str());
                        } else {
                            font_error = tr("Could not write OptiScaler.ini. Check file permissions.");
                            openrr::pe::log("[OtterRR] failed to write OptiScaler.ini for CJK font");
                        }
                    }
                }
                if (!font_error.empty()) {
                    g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f, font_error.c_str());
                }
            }
        }

        ini.save();
    }
};

void draw_tab(void*) {
    try {
        if (!g_api) return;
        if (g_deferred_init) g_deferred_init();
        poll_pending_font();
        static TabState state;
        state.draw();
    } catch (...) {
    }
}

bool has_required_tab_api(const OptiPluginApi* api) {
    return api &&
           OPTI_API_HAS(api, RegisterTab) &&
           OPTI_API_HAS(api, Section) &&
           OPTI_API_HAS(api, Separator) &&
           OPTI_API_HAS(api, SameLine) &&
           OPTI_API_HAS(api, Spacing) &&
           OPTI_API_HAS(api, ItemTooltip) &&
           OPTI_API_HAS(api, ItemDeactivatedAfterEdit) &&
           OPTI_API_HAS(api, Text) &&
           OPTI_API_HAS(api, TextDisabled) &&
           OPTI_API_HAS(api, TextColored) &&
           OPTI_API_HAS(api, Button) &&
           OPTI_API_HAS(api, Checkbox) &&
           OPTI_API_HAS(api, SliderFloat) &&
           OPTI_API_HAS(api, Combo);
}

} // namespace

bool init(const OptiPluginApi* api, OptiPlugin* plugin, OptiGetProcFn provider_get_proc,
          DeferredInitFn deferred_init) {
    try {
        if (!plugin || !has_required_tab_api(api)) return false;
        if (g_active.exchange(true, std::memory_order_acq_rel)) return true;
        g_api = api;
        g_plugin = plugin;
        g_deferred_init = deferred_init;

        const bool tab_ok = api->RegisterTab(plugin, "OtterRR", "OtterRR Ray Reconstruction for AMD GPUs", &draw_tab, nullptr);
        if (!tab_ok) {
            g_active.store(false, std::memory_order_release);
            openrr::pe::log("[OtterRR] OptiScaler RegisterTab failed");
            return false;
        }

        const openrr::pe::Config cfg = openrr::pe::current_config();
        if (!cfg.enabled) {
            g_disabled_at_launch.store(true, std::memory_order_release);
            openrr::pe::log("[OtterRR] OptiPluginInit: [OtterRR] Enabled = false; skipping OptiProvider_Dlssd registration");
            if (OPTI_API_HAS(api, Log)) {
                api->Log(plugin, OptiLog_Info, "OtterRR tab registered; DLSSD provider disabled by OtterRR.ini (Enabled = false)");
            }
            return true;
        }

        if (!OPTI_API_HAS(api, RegisterProvider) || !provider_get_proc) {
            g_missing_provider_api.store(true, std::memory_order_release);
            openrr::pe::log("[OtterRR] OptiPluginInit: OptiScaler Plugin API v%u lacks RegisterProvider (v3 required)",
                            unsigned(api->version));
            if (OPTI_API_HAS(api, Log)) {
                api->Log(plugin, OptiLog_Warn, "OptiScaler Plugin API v3 (RegisterProvider) is required for OtterRR");
            }
            return true;
        }

        const bool reg_ok = api->RegisterProvider(plugin, "OtterRR", OptiProvider_Dlssd, provider_get_proc, nullptr);
        g_provider_registered.store(reg_ok, std::memory_order_release);
        openrr::pe::log("[OtterRR] OptiPluginInit: API v%u, tab=ok, OptiProvider_Dlssd(\"OtterRR\")=%s",
                        unsigned(api->version), reg_ok ? "ok" : "failed");
        if (OPTI_API_HAS(api, Log)) {
            api->Log(plugin, reg_ok ? OptiLog_Info : OptiLog_Error,
                     reg_ok ? "Registered OtterRR tab and DLSSD provider" : "Failed to register OtterRR DLSSD provider");
        }
        return true;
    } catch (...) {
        return false;
    }
}

void flush_pending_font() {
    try {
        PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
        if (!g || !g->active.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lock(g->mutex, std::try_to_lock);
        if (!lock.owns_lock() || !g->active.load(std::memory_order_relaxed)) return;

        IniStamp new_stamp{};
        if (repair_cjk_font_ini(g->ini_path, g->font_path, /*allow_create=*/false,
                                /*force_font_path=*/false, &new_stamp) == FontRepairResult::Repaired) {
            g->last_known_stamp = new_stamp;
        }
        g->active.store(false, std::memory_order_release);
    } catch (...) {
    }
}

bool request_reinit_upscalers() {
    try {
        if (!g_active.load(std::memory_order_acquire)) return false;
        const OptiPluginApi* api = g_api;
        OptiPlugin* plugin = g_plugin;
        if (!api || !plugin || !OPTI_API_HAS(api, ReInitUpscalers)) return false;
        return api->ReInitUpscalers(plugin);
    } catch (...) {
        return false;
    }
}

} // namespace openrr::pe::opti_plugin
