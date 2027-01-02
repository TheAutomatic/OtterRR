// Adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#include "rr_pe_config.hpp"
#include "rr_path_win.hpp"
#include "rr_number.hpp"
#include "rr_pe_log.hpp"

#include <windows.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>

namespace openrr::pe {
namespace {

const bool number_reporting = [] {
    openrr::number_error = [](const std::string& value) {
        static std::mutex mutex;
        static std::set<std::string> said;
        std::lock_guard<std::mutex> guard(mutex);
        if (said.insert(value).second) log("[OtterRR] invalid number '%s': keeping the key's default", value.c_str());
    };
    return true;
}();

std::string trim(std::string s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::optional<bool> parse_bool(const std::string& v) {
    const std::string s = lower(trim(v));
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    return std::nullopt;
}

float clamp_float(const std::string& v, float lo, float hi, float def) {
    const float x = openrr::parse_float(v, def);
    return std::isnan(x) ? def : std::clamp(x, lo, hi);
}

struct FileStamp {
    uint64_t mtime = 0;
    uint64_t size = 0;
    bool operator==(const FileStamp& o) const { return mtime == o.mtime && size == o.size; }
    bool operator!=(const FileStamp& o) const { return !(*this == o); }
};

enum class StampState { Present, Missing, TransientError };

struct StampProbe {
    StampState state = StampState::Missing;
    FileStamp stamp{};
};

StampProbe probe_stamp(const std::string& path) {
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (openrr::u8::attributes_ex(path.c_str(), &data)) {
        return {
            StampState::Present,
            FileStamp{
                (uint64_t(data.ftLastWriteTime.dwHighDateTime) << 32) | data.ftLastWriteTime.dwLowDateTime,
                (uint64_t(data.nFileSizeHigh) << 32) | data.nFileSizeLow,
            },
        };
    }
    const DWORD err = GetLastError();
    if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
        return {StampState::Missing, {}};
    }
    return {StampState::TransientError, {}};
}

std::string normalize_cmp_path(std::string p) {
    for (char& c : p) {
        if (c == '/') c = '\\';
        else c = char(std::tolower(static_cast<unsigned char>(c)));
    }
    return p;
}

std::string basename_of(const std::string& p) {
    const size_t pos = p.find_last_of("\\/");
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

std::mutex g_cfg_mutex;
std::string g_cfg_path;
std::optional<FileStamp> g_cfg_stamp;
std::string g_cfg_bad_path;
std::optional<FileStamp> g_cfg_bad_stamp;
ULONGLONG g_cfg_bad_since_ms = 0;
ULONGLONG g_cfg_checked_ms = 0;
bool g_cfg_dirty = true;
bool g_cfg_initialized = false;
uint64_t g_cfg_external_reload_seq = 0;
Config g_cfg{};

void clear_bad_stamp_locked() {
    g_cfg_bad_path.clear();
    g_cfg_bad_stamp.reset();
    g_cfg_bad_since_ms = 0;
}

const char kDefaultIni[] =
    "[OtterRR]\n"
    "; OtterRR (OtterRR.asi) configuration file (falls back to reading legacy openrr-amd.ini / [OpenRR] if present).\n"
    "; Register OtterRR as an OptiScaler Ray Reconstruction (DLSSD) provider (restart required when changed).\n"
    "; To switch providers live in-game, use OptiScaler's Upscalers -> RR Upscaler selector.\n"
    "Enabled = true\n\n"
    "; Menu language inside OptiScaler's PLUGINS -> OtterRR tab:\n"
    ";   empty (English), or stem of OtterRR\\lang\\<name>.txt (e.g. zh-CN, ja, ko)\n"
    "Language =\n\n"
    "; Execution backend for D3D12 games:\n"
    ";   auto   = D3D12 Direct ELF into the game's command list (falls back to Vulkan interop bridge if unavailable)\n"
    ";   d3d12  = D3D12 Direct ELF\n"
    ";   vulkan = D3D12 <-> Vulkan shared-resource interop bridge (splits command list around Vulkan compute)\n"
    "; Native Vulkan games always run directly on the game's Vulkan device (RecordVk).\n"
    "Backend = auto\n\n"
    "; Command-list split policy when coexisting with dlssnr-amd.asi:\n"
    ";   auto = disable command-list split and use D3D12 Direct when dlssnr-amd*.asi or an external vtable hook is detected\n"
    ";   off  = never install command-list split hooks\n"
    "CoexistSplit = auto\n\n"
    "; Network execution mode:\n"
    ";   standard = Recommended fast pipeline (unlocks Performance Preset below; alias: new)\n"
    ";   fidelity = Full unpruned reference kernels (highest quality, slower; disables Performance Preset; alias: legacy)\n"
    "Mode = standard\n\n"
    "; Standard-mode performance preset (ignored in Fidelity mode; external OtterRR.ini edits auto-reload within ~0.5 s):\n"
    ";   auto              = Architecture-aware default: Full on RDNA4 (Wave64), Quality on RDNA3/3.5 (gfx11)\n"
    ";   full              = Wave64 stock-weight baseline on RDNA4 / fast-pipeline baseline on RDNA3 (default on RDNA4)\n"
    ";   quality           = Faster Wave64 preset on RDNA4 / recommended fast preset on RDNA3 (default on RDNA3/3.5)\n"
    ";   balanced          = RDNA3-only (clamps to Full on RDNA4): balance of quality & speed (+0 MB VRAM)\n"
    ";   performance       = RDNA3-only (clamps to Full on RDNA4): higher speedup (+22 MB VRAM)\n"
    ";   ultra_performance = RDNA3-only (clamps to Full on RDNA4): maximum speed & lower VRAM (L1 Slim)\n"
    ";   v2_experimental   = RDNA3-only (clamps to Full on RDNA4): experimental speed-focused OtterRR v2.1 model\n"
    "Preset = auto\n\n"
    "; Show additional presets in the UI dropdown (RDNA4: Fidelity (Not Recommended); RDNA3: Balanced, Performance, v2.1):\n"
    "MorePresets = false\n\n"
    "; Vulkan host input layout (shader_read or general)\n"
    "VkInputLayout = shader_read\n\n"
    "; Optional override for depth buffer type: auto, true (hardware depth), or false (linear depth)\n"
    "HardwareDepth = auto\n\n"
    "; Guide switches\n"
    "UseDisocclusionMask = true\n"
    "InvertDisocclusionMask = false\n"
    "ClampDisocclusionMask = true\n"
    "DisocclusionMaskScale = 1.0\n"
    "UseSssGuide = true\n"
    "UseResponsivityMask = false\n"
    "UseColorBeforeTransparency = false\n"
    "UseDepthOfFieldGuide = false\n"
    "UseReflectionMotionVectors = false\n"
    "UseLayerOpacityAndMotion = false\n"
    "\n"
    "; ============================================================================\n"
    "; [Debug] Offline Diagnostic Frame Capture (DISABLED by default; zero overhead)\n"
    "; When commented out, no VRAM/RAM/CPU overhead is incurred and no hotkey is polled.\n"
    ";\n"
    "; Usage:\n"
    ";   1. Enable: remove the leading ';' on [Debug] and the keys below, then save.\n"
    ";      OtterRR.ini edits auto-reload within ~0.5 s (or click Re-init Upscaler).\n"
    ";      Re-comment or remove the section after capturing.\n"
    ";   2. CaptureFormat:\n"
    ";      raw_ngx = Raw NGX-DLSSD inputs and parameters in original DXGI formats\n"
    ";                (~1/4 size of onrcap; recommended for cross-implementation\n"
    ";                comparison and game integration diagnostics; D3D12 Direct only).\n"
    ";      onrcap  = OtterRR internal pipeline snapshot (used for internal\n"
    ";                regression testing and pipeline diagnostics). Omitted key\n"
    ";                keeps legacy default 'onrcap'.\n"
    ";   3. Resolution: 1080p output + DLSS Quality (720p render) is recommended\n"
    ";      unless reproducing a higher-resolution issue.\n"
    ";   4. Hotkey: default F9 (active only while CaptureEnabled = true).\n"
    ";      Customize with a single key or chord (up to 4 keys), e.g.:\n"
    ";      F9, Pause, ScrollLock, F11, Numpad0, Alt+F10, Ctrl+Shift+F9, or 0x7A.\n"
    ";      - Low beep (880 Hz): recording started (move camera steadily if testing motion).\n"
    ";      - High beep (1320 Hz): clip finished and saved.\n"
    ";      - Double low beep (440 Hz): rejected (e.g. insufficient free space or unsupported path).\n"
    ";   5. Frames: 16 is recommended for diagnostics (hard cap: 60).\n"
    ";   6. CaptureRef:\n"
    ";      auto = onrcap -> 1 (keeps initial history + first/last reference),\n"
    ";             raw_ngx -> 0 (inputs only, smallest footprint).\n"
    ";      0    = inputs only.\n"
    ";      1    = also save first and last live output frames for replay self-checks.\n"
    ";   7. CaptureForceReset (raw_ngx only, default false):\n"
    ";      Never enabled implicitly by CaptureRef; when true, applies Reset=1 on\n"
    ";      clip frame 0 locally for cold-start replay checks.\n"
    ";   8. Location: avoid pointing inside the game install directory; prefer a\n"
    ";      large data drive (e.g. D:\\openrr-captures). Empty or 'auto' saves to\n"
    ";      %LOCALAPPDATA%\\OpenRR\\captures\\<ExeName>\\.\n"
    ";   9. Keep the Mode and Preset where the issue occurs when diagnosing artifacts.\n"
    ";      (Internal snapshots also record active mode/preset; raw_ngx records\n"
    ";      effective OtterRR settings separately from raw NGX parameters.)\n"
    "; ============================================================================\n"
    ";[Debug]\n"
    ";CaptureEnabled = true\n"
    ";CaptureFormat = raw_ngx\n"
    ";CaptureDir = D:\\openrr-captures\n"
    ";CaptureFrames = 16\n"
    ";CaptureRef = auto\n"
    ";CaptureForceReset = false\n"
    ";CaptureHotkey = F9\n";

void apply_main_key(Config& c, const std::string& key, const std::string& val,
                    bool& legacy_fast_mode_seen, bool& preset_explicit) {
    const std::string lval = lower(val);
    if (key == "enabled") { if (auto b = parse_bool(val)) c.enabled = *b; }
    else if (key == "language") { c.language = val; }
    else if (key == "backend") {
        if (lval == "auto" || lval == "d3d12" || lval == "vulkan") c.backend = lval;
    }
    else if (key == "coexistsplit") {
        if (lval == "auto" || lval == "off" || lval == "0" || lval == "false")
            c.coexist_split = (lval == "auto") ? "auto" : "off";
    }
    else if (key == "mode") {
        legacy_fast_mode_seen = (lval == "fast" || lval == "experimental" || lval == "2");
        c.mode = network_mode_level(lval);
    }
    else if (key == "preset") {
        c.preset = performance_preset_level(lval);
        preset_explicit = true;
    }
    else if (key == "morepresets") {
        if (auto b = parse_bool(val)) c.more_presets = *b;
    }
    else if (key == "experimentalv2") {
        // Legacy key retained for silent backward compatibility with older OtterRR.ini files.
        (void)parse_bool(val);
    }
    else if (key == "vkinputlayout") {
        if (lval == "general" || lval == "shader_read" || lval == "read")
            c.vk_input_layout = (lval == "general") ? "general" : "shader_read";
    }
    else if (key == "hardwaredepth") {
        if (lval == "auto" || lval.empty()) c.hardware_depth = std::nullopt;
        else if (auto b = parse_bool(val)) c.hardware_depth = *b;
    }
    else if (key == "usedisocclusionmask") { if (auto b = parse_bool(val)) c.use_disocclusion_mask = *b; }
    else if (key == "invertdisocclusionmask") { if (auto b = parse_bool(val)) c.invert_disocclusion_mask = *b; }
    else if (key == "clampdisocclusionmask") { if (auto b = parse_bool(val)) c.clamp_disocclusion_mask = *b; }
    else if (key == "disocclusionmaskscale") c.disocclusion_mask_scale = clamp_float(val, 0.01f, 10.0f, 1.0f);
    else if (key == "usesssguide") { if (auto b = parse_bool(val)) c.use_sss_guide = *b; }
    else if (key == "useresponsivitymask") { if (auto b = parse_bool(val)) c.use_responsivity_mask = *b; }
    else if (key == "usecolorbeforetransparency") { if (auto b = parse_bool(val)) c.use_color_before_transparency = *b; }
    else if (key == "usedepthoffieldguide") { if (auto b = parse_bool(val)) c.use_depth_of_field_guide = *b; }
    else if (key == "usereflectionmotionvectors") { if (auto b = parse_bool(val)) c.use_reflection_motion_vectors = *b; }
    else if (key == "uselayeropacityandmotion") { if (auto b = parse_bool(val)) c.use_layer_opacity_and_motion = *b; }
}

enum class LoadStatus { Ok, ReadFailed, TransientEmpty, TransientMalformed };

LoadStatus load_file_checked(const std::string& path, Config& out, bool strict_syntax, std::string* bad_line = nullptr) {
    Config c{};
    // Share read-only so concurrent non-atomic editor writes fail closed instead of returning a truncated prefix.
    const HANDLE h = openrr::u8::create_file(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return LoadStatus::ReadFailed;
    std::string raw;
    char buf[4096];
    DWORD got = 0;
    bool read_ok = true;
    while ((read_ok = (ReadFile(h, buf, sizeof buf, &got, nullptr) != 0)) && got > 0) {
        raw.append(buf, got);
    }
    CloseHandle(h);
    if (!read_ok) return LoadStatus::ReadFailed;
    openrr::u8::decode_ini_text(raw);

    if (strict_syntax) {
        bool has_any_non_ws = false;
        for (unsigned char ch : raw) {
            if (!std::isspace(ch)) { has_any_non_ws = true; break; }
        }
        if (!has_any_non_ws) return LoadStatus::TransientEmpty;
        for (size_t at = 0; at < raw.size();) {
            const size_t eol = raw.find('\n', at);
            std::string t = raw.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
            at = eol == std::string::npos ? raw.size() : eol + 1;
            openrr::u8::strip_ini_comment(t);
            t = trim(t);
            if (t.empty()) continue;
            if (t.front() == '[') {
                const auto e = t.find(']');
                if (e == std::string::npos || trim(t.substr(1, e - 1)).empty()) {
                    if (bad_line) *bad_line = t;
                    return LoadStatus::TransientMalformed;
                }
                continue;
            }
            const auto eq = t.find('=');
            if (eq == std::string::npos || trim(t.substr(0, eq)).empty()) {
                if (bad_line) *bad_line = t;
                return LoadStatus::TransientMalformed;
            }
        }
    }

    std::string section;
    bool legacy_fast_mode_seen = false;
    bool preset_explicit = false;
    // Two-pass precedence: apply legacy [OpenRR] keys first, then [OtterRR] keys so [OtterRR]
    // always wins per-key regardless of section ordering while absent keys fall back to [OpenRR].
    for (int pass = 0; pass < 2; ++pass) {
        section.clear();
        for (size_t at = 0; at < raw.size();) {
            const size_t eol = raw.find('\n', at);
            std::string t = raw.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
            at = eol == std::string::npos ? raw.size() : eol + 1;
            openrr::u8::strip_ini_comment(t);
            t = trim(t);
            if (t.empty()) continue;
            if (t.front() == '[') {
                const auto e = t.find(']');
                section = lower(trim(t.substr(1, e == std::string::npos ? std::string::npos : e - 1)));
                continue;
            }
            const auto eq = t.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = lower(trim(t.substr(0, eq)));
            const std::string val = trim(t.substr(eq + 1));

            if (pass == 0 && section == "openrr") {
                apply_main_key(c, key, val, legacy_fast_mode_seen, preset_explicit);
            } else if (pass == 1 && section == "otterrr") {
                apply_main_key(c, key, val, legacy_fast_mode_seen, preset_explicit);
            } else if (pass == 0 && section == "debug") {
                if (key == "captureenabled") {
                    if (auto b = parse_bool(val)) c.capture_enabled = *b;
                } else if (key == "captureformat") {
                    const std::string lval = lower(val);
                    if (lval == "onrcap" || lval == "raw_ngx") c.capture_format = lval;
                } else if (key == "capturedir") {
                    c.capture_dir = val;
                } else if (key == "captureframes") {
                    const int parsed = static_cast<int>(std::lround(clamp_float(val, 1.0f, 60.0f, 16.0f)));
                    c.capture_frames = std::clamp(parsed, 1, 60);
                } else if (key == "captureref") {
                    const std::string lval = lower(val);
                    if (lval == "auto" || lval.empty()) {
                        c.capture_ref = -1;
                    } else {
                        const int parsed = static_cast<int>(std::lround(clamp_float(val, 0.0f, 2.0f, -1.0f)));
                        c.capture_ref = (parsed < 0) ? -1 : std::clamp(parsed, 0, 2);
                    }
                } else if (key == "captureforcereset") {
                    if (auto b = parse_bool(val)) c.capture_force_reset = *b;
                } else if (key == "capturehotkey") {
                    c.capture_hotkey = val;
                }
            }
        }
    }
    if (legacy_fast_mode_seen && !preset_explicit) {
        c.preset = 3; // Seamless migration: legacy Mode=fast -> Standard + Performance
    }
    out = std::move(c);
    return LoadStatus::Ok;
}

std::string describe_effective_diff(const Config& a, const Config& b) {
    std::string out;
    auto add = [&](const std::string& item) {
        if (!out.empty()) out += ", ";
        out += item;
    };
    if (a.enabled != b.enabled) add(std::string("Enabled=") + (b.enabled ? "true" : "false"));
    if (a.mode != b.mode) add(std::string("Mode=") + (b.mode == 0 ? "fidelity" : "standard"));
    if (a.preset != b.preset) add(std::string("Preset=") + performance_preset_key(b.preset));
    if (a.more_presets != b.more_presets) add(std::string("MorePresets=") + (b.more_presets ? "true" : "false"));
    if (a.language != b.language) add(std::string("Language=") + (b.language.empty() ? "English" : b.language));
    if (a.backend != b.backend) add("Backend=" + b.backend);
    if (a.coexist_split != b.coexist_split) add("CoexistSplit=" + b.coexist_split);
    if (a.vk_input_layout != b.vk_input_layout) add("VkInputLayout=" + b.vk_input_layout);
    if (a.hardware_depth != b.hardware_depth) {
        add(std::string("HardwareDepth=") +
            (!b.hardware_depth.has_value() ? "auto" : (*b.hardware_depth ? "true" : "false")));
    }
    const bool guides_changed =
        a.use_disocclusion_mask != b.use_disocclusion_mask ||
        a.invert_disocclusion_mask != b.invert_disocclusion_mask ||
        a.clamp_disocclusion_mask != b.clamp_disocclusion_mask ||
        std::fabs(a.disocclusion_mask_scale - b.disocclusion_mask_scale) > 1e-4f ||
        a.use_sss_guide != b.use_sss_guide ||
        a.use_responsivity_mask != b.use_responsivity_mask ||
        a.use_color_before_transparency != b.use_color_before_transparency ||
        a.use_depth_of_field_guide != b.use_depth_of_field_guide ||
        a.use_reflection_motion_vectors != b.use_reflection_motion_vectors ||
        a.use_layer_opacity_and_motion != b.use_layer_opacity_and_motion;
    if (guides_changed) add("Guides=updated");
    if (a.capture_enabled != b.capture_enabled || a.capture_format != b.capture_format ||
        a.capture_dir != b.capture_dir || a.capture_frames != b.capture_frames ||
        effective_capture_ref(a) != effective_capture_ref(b) ||
        a.capture_force_reset != b.capture_force_reset ||
        a.capture_hotkey != b.capture_hotkey) {
        add(std::string("Capture=") + (b.capture_enabled ? "on" : "off") +
            "[" + b.capture_format + "," + b.capture_hotkey + "," +
            std::to_string(b.capture_frames) + "f,ref=" +
            std::to_string(effective_capture_ref(b)) +
            (b.capture_force_reset ? ",forceReset" : "") + "]");
    }
    return out;
}

} // namespace

int effective_capture_ref(const Config& c) {
    if (c.capture_ref >= 0) return std::clamp(c.capture_ref, 0, 2);
    return (lower(trim(c.capture_format)) == "raw_ngx") ? 0 : 1;
}

int network_mode_level(const std::string& value) {
    const auto mode = lower(trim(value));
    if (mode == "fidelity" || mode == "legacy" || mode == "0") return 0;
    // standard, new, 1, and legacy fast/experimental/2 all map to Standard (1).
    return 1;
}

int performance_preset_level(const std::string& value) {
    const auto p = lower(trim(value));
    if (p.empty() || p == "auto" || p == "default") return kPresetAuto;
    if (p == "full" || p == "off" || p == "0") return 0;
    if (p == "quality" || p == "quality+" || p == "1") return 1;
    if (p == "balanced" || p == "2") return 2;
    if (p == "performance" || p == "perf" || p == "3") return 3;
    if (p == "ultra_performance" || p == "ultra-performance" || p == "ultra" || p == "4") return 4;
    if (p == "v2_experimental" || p == "v2-experimental" || p == "v2" || p == "v2.0" || p == "v2.1" || p == "5") return 5;
    return kPresetAuto; // default: auto
}

int resolve_performance_preset(int level, bool gfx11) {
    if (!gfx11) {
        return (level == 0 || level == 1) ? level : 0;
    }
    if (level < 0 || level > 5) return 1;
    return level;
}

const char* performance_preset_key(int level) {
    switch (level) {
    case kPresetAuto: return "auto";
    case 0: return "full";
    case 1: return "quality";
    case 2: return "balanced";
    case 3: return "performance";
    case 4: return "ultra_performance";
    case 5: return "v2_experimental";
    default: return "auto";
    }
}

Config load_config_file(const std::string& path) {
    Config c{};
    if (load_file_checked(path, c, /*strict_syntax=*/false) == LoadStatus::Ok) return c;
    return Config{};
}

void restore_ini(const std::string& folder) {
    const std::string prefix = folder.empty() ? std::string() : folder + "\\";
    const std::string path = prefix + "OtterRR.ini";
    const std::string legacy_path = prefix + "openrr-amd.ini";
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (openrr::u8::attributes_ex(path.c_str(), &data)) return;
    // Do not shadow an existing legacy openrr-amd.ini with a freshly generated default OtterRR.ini;
    // reads fall back to openrr-amd.ini silently until the user saves settings from the UI.
    if (openrr::u8::attributes_ex(legacy_path.c_str(), &data)) return;
    if (FILE* f = openrr::u8::fopen(path.c_str(), "wb")) {
        std::fwrite(kDefaultIni, 1, sizeof(kDefaultIni) - 1, f);
        std::fclose(f);
        log("[OtterRR] wrote default %s", path.c_str());
    }
}

void touch_config() {
    std::lock_guard<std::mutex> lock(g_cfg_mutex);
    g_cfg_dirty = true;
    clear_bad_stamp_locked();
}

void notify_internal_save(const std::string& path) {
    const std::string folder = module_folder();
    const std::string prefix = folder.empty() ? std::string() : folder + "\\";
    const std::string primary = prefix + "OtterRR.ini";
    const std::string legacy = prefix + "openrr-amd.ini";
    const std::string norm_in = normalize_cmp_path(path);
    if (norm_in != normalize_cmp_path(primary) && norm_in != normalize_cmp_path(legacy)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_cfg_mutex);
    const StampProbe probe = probe_stamp(path);
    if (probe.state != StampState::Present) {
        g_cfg_dirty = true;
        clear_bad_stamp_locked();
        return;
    }
    Config parsed{};
    if (load_file_checked(path, parsed, /*strict_syntax=*/false) != LoadStatus::Ok) {
        g_cfg_dirty = true;
        clear_bad_stamp_locked();
        return;
    }
    g_cfg = std::move(parsed);
    g_cfg_path = path;
    g_cfg_stamp = probe.stamp;
    clear_bad_stamp_locked();
    g_cfg_checked_ms = GetTickCount64();
    g_cfg_dirty = false;
    g_cfg_initialized = true;
}

uint64_t config_external_reload_seq() {
    std::lock_guard<std::mutex> lock(g_cfg_mutex);
    return g_cfg_external_reload_seq;
}

Config current_config() {
    std::lock_guard<std::mutex> lock(g_cfg_mutex);
    const ULONGLONG now = GetTickCount64();
    if (!g_cfg_dirty && g_cfg_checked_ms && now >= g_cfg_checked_ms && (now - g_cfg_checked_ms) < 500) {
        return g_cfg;
    }
    g_cfg_checked_ms = now;
    const std::string folder = module_folder();
    const std::string prefix = folder.empty() ? std::string() : folder + "\\";
    const std::string primary = prefix + "OtterRR.ini";
    const std::string legacy = prefix + "openrr-amd.ini";
    std::string path = primary;
    std::optional<FileStamp> st;
    const StampProbe primary_probe = probe_stamp(primary);
    if (primary_probe.state == StampState::TransientError) {
        // Keep cached config on transient OS stat error (e.g. ERROR_SHARING_VIOLATION / ACCESS_DENIED / DELETE_PENDING).
        return g_cfg;
    }
    if (primary_probe.state == StampState::Present) {
        st = primary_probe.stamp;
    } else {
        const StampProbe legacy_probe = probe_stamp(legacy);
        if (legacy_probe.state == StampState::TransientError) {
            return g_cfg;
        }
        if (legacy_probe.state == StampState::Present) {
            path = legacy;
            st = legacy_probe.stamp;
        }
    }
    if (g_cfg_dirty || !g_cfg_initialized || path != g_cfg_path || st != g_cfg_stamp) {
        const Config prev_cfg = g_cfg;
        const bool was_init = g_cfg_initialized;
        if (!st) {
            Config def_cfg{};
            const std::string diff = was_init ? describe_effective_diff(prev_cfg, def_cfg) : std::string();
            g_cfg = std::move(def_cfg);
            g_cfg_path = path;
            g_cfg_stamp = std::nullopt;
            clear_bad_stamp_locked();
            g_cfg_dirty = false;
            g_cfg_initialized = true;
            if (was_init && !diff.empty()) {
                ++g_cfg_external_reload_seq;
                log("[OtterRR] config reloaded from %s (restored defaults: %s)",
                    basename_of(path).c_str(), diff.c_str());
            }
            return g_cfg;
        }
        Config next_cfg{};
        std::string bad_line;
        LoadStatus status = load_file_checked(path, next_cfg, /*strict_syntax=*/was_init, &bad_line);
        if (status == LoadStatus::TransientMalformed) {
            const bool same_bad = g_cfg_bad_stamp.has_value() && *g_cfg_bad_stamp == *st && g_cfg_bad_path == path;
            if (!same_bad) {
                g_cfg_bad_path = path;
                g_cfg_bad_stamp = st;
                g_cfg_bad_since_ms = now;
                return g_cfg;
            }
            if (now < g_cfg_bad_since_ms || (now - g_cfg_bad_since_ms) < 500) {
                return g_cfg;
            }
            // File stayed unchanged for >=500 ms with a malformed line: parse valid keys leniently and log once.
            status = load_file_checked(path, next_cfg, /*strict_syntax=*/false);
            if (status != LoadStatus::Ok) return g_cfg;
            log("[OtterRR] ignoring malformed line in %s: '%s'", basename_of(path).c_str(), bad_line.c_str());
        } else if (status != LoadStatus::Ok) {
            // Keep last known good config on concurrent lock or transient empty editor write.
            clear_bad_stamp_locked();
            return g_cfg;
        }
        const std::string diff = was_init ? describe_effective_diff(prev_cfg, next_cfg) : std::string();
        g_cfg = std::move(next_cfg);
        g_cfg_path = path;
        g_cfg_stamp = st;
        clear_bad_stamp_locked();
        g_cfg_dirty = false;
        g_cfg_initialized = true;
        if (was_init && !diff.empty()) {
            ++g_cfg_external_reload_seq;
            log("[OtterRR] config reloaded from %s (%s)", basename_of(path).c_str(), diff.c_str());
        }
    }
    return g_cfg;
}

std::string strip_weights_source_version(const std::string& raw) {
    if (raw.size() < 4 || raw.back() != ')') return raw;
    const size_t pos = raw.rfind(" (");
    if (pos == std::string::npos || pos < 4) return raw;
    const std::string inner = raw.substr(pos + 2, raw.size() - pos - 3);
    if (inner.empty() || inner.find('\\') != std::string::npos || inner.find('/') != std::string::npos) return raw;
    const std::string base = raw.substr(0, pos);
    const std::string low = lower(base);
    const bool known_ext =
        (low.size() >= 4 && low.compare(low.size() - 4, 4, ".dll") == 0) ||
        (low.size() >= 5 && low.compare(low.size() - 5, 5, ".onrw") == 0);
    return known_ext ? base : raw;
}

bool is_preset_fallback_note(const char* note) {
    if (!note || !note[0]) return false;
    const std::string low = lower(note);
    return low.find("fallback") != std::string::npos ||
           low.find("unavailable") != std::string::npos ||
           low.find("failed") != std::string::npos ||
           low.find("mismatch") != std::string::npos ||
           low.find("disabled") != std::string::npos ||
           low.find("0-step") != std::string::npos;
}

} // namespace openrr::pe
