// Adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace openrr::pe {

inline constexpr int kPresetAuto = -1;

struct Config {
    bool enabled = true;
    std::string language;                          // empty (English), or stem of OtterRR\lang\<name>.txt
    std::string backend = "auto";                  // auto, d3d12, vulkan
    std::string coexist_split = "auto";            // auto, off
    int mode = 1;                                  // 0 fidelity (alias: legacy), 1 standard (old fast/2 migrates to standard + performance -> Full on RDNA4)
    int preset = kPresetAuto;                      // -1 auto (RDNA4 -> 0 full, RDNA3/gfx11 -> 1 quality), or explicit OnrRrPreset: 0 full, 1 quality (RDNA3-only 2..5 clamp to 0 full on RDNA4)
    bool more_presets = false;                     // Show additional presets in UI dropdown (RDNA4: Fidelity; RDNA3: Balanced, Performance, v2.1)
    std::string vk_input_layout = "shader_read";   // shader_read, general
    std::optional<bool> hardware_depth = std::nullopt; // nullopt = auto, true = HW, false = linear

    bool use_disocclusion_mask = true;
    bool invert_disocclusion_mask = false;
    bool clamp_disocclusion_mask = true;
    float disocclusion_mask_scale = 1.0f;
    bool use_sss_guide = true;
    bool use_responsivity_mask = false;
    bool use_color_before_transparency = false;
    bool use_depth_of_field_guide = false;
    bool use_reflection_motion_vectors = false;
    bool use_layer_opacity_and_motion = false;

    // Hidden [Debug] offline diagnostic frame capture (disabled by default; zero overhead when off)
    bool capture_enabled = false;
    std::string capture_format = "onrcap"; // "onrcap" (legacy default when omitted) or "raw_ngx"
    std::string capture_dir;               // empty or "auto" -> %LOCALAPPDATA%\OpenRR\captures\<ExeName>
    int capture_frames = 16;               // clamped to [1, 60]
    int capture_ref = -1;                  // -1 = auto (onrcap -> 1, raw_ngx -> 0), or explicit [0, 2]
    bool capture_force_reset = false;      // explicit opt-in only: force Reset=1 on f000 (CaptureRef never mutates host params)
    std::string capture_hotkey = "F9";     // single key (e.g. F9, Pause, F11) or chord (e.g. Ctrl+Shift+F9)
};

int effective_capture_ref(const Config& c);

int network_mode_level(const std::string& value);
int performance_preset_level(const std::string& value);
int resolve_performance_preset(int level, bool gfx11);
const char* performance_preset_key(int level);
// Strip trailing display version suffix " (<ver>)" from OnrRrDirectStatus::weights_source when it follows a .dll/.onrw path.
std::string strip_weights_source_version(const std::string& raw);
// Return true when preset_note describes a fallback/warning rather than an internal profile identifier.
bool is_preset_fallback_note(const char* note);

// Ensure OtterRR.ini exists in folder (writes default template if neither OtterRR.ini nor legacy openrr-amd.ini exists).
void restore_ini(const std::string& folder);

// Read OtterRR.ini (falling back to legacy openrr-amd.ini if OtterRR.ini does not exist; cached by (mtime, size) and polled at most every 500 ms).
Config load_config_file(const std::string& path);
Config current_config();
void touch_config();
// Refresh cached config and (mtime, size) stamp after an internal UI save so self-writes never trigger an external reload event.
void notify_internal_save(const std::string& path);
// Monotonic counter incremented only when an external edit reloads OtterRR.ini / openrr-amd.ini with effective setting changes.
uint64_t config_external_reload_seq();

} // namespace openrr::pe
