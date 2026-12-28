// SPDX-License-Identifier: MIT
#include "rr_raw_capture.hpp"
#include "rr_path_u8.hpp"
#include "rr_path_win.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace openrr::rawcap {
namespace {

constexpr uint32_t kSentinelMagicBase = 0x52410000u;
constexpr uint32_t kSentinelCount = 64u;
constexpr uint64_t kPlacementOffset = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT; // 512 B

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

std::string trim_str(std::string s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string lower_str(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_quotes(std::string s) {
    s = trim_str(std::move(s));
    if (s.size() >= 2 &&
        ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        s = trim_str(s.substr(1, s.size() - 2));
    }
    return s;
}

std::string get_env_u8(const wchar_t* wname) {
    wchar_t buf[32768];
    const DWORD n = GetEnvironmentVariableW(wname, buf, 32768);
    if (n == 0 || n >= 32768) return {};
    return openrr::u8::narrow(buf);
}

std::string exe_stem_u8() {
    wchar_t buf[MAX_PATH * 2]{};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH * 2);
    if (n == 0) return "game";
    const std::filesystem::path p(buf);
    std::string stem = openrr::u8::narrow(p.stem().wstring());
    return stem.empty() ? "game" : stem;
}

std::string exe_name_u8() {
    wchar_t buf[MAX_PATH * 2]{};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH * 2);
    if (n == 0) return "unknown.exe";
    const std::filesystem::path p(buf);
    std::string name = openrr::u8::narrow(p.filename().wstring());
    return name.empty() ? "unknown.exe" : name;
}

std::string format_double_clean(double v) {
    if (std::isnan(v) || std::isinf(v)) return "null";
    char b[64];
    std::snprintf(b, sizeof b, "%.9g", v);
    return b;
}

bool atomic_write_file(const std::filesystem::path& final_path, const void* data, size_t bytes, std::string& err) {
    std::filesystem::path tmp = final_path;
    tmp += L".tmp";
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "CreateFileW failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    size_t rem = bytes;
    while (rem > 0) {
        const DWORD chunk = DWORD(std::min<size_t>(rem, 16u * 1024u * 1024u));
        DWORD written = 0;
        if (!WriteFile(h, ptr, chunk, &written, nullptr) || written != chunk) {
            err = "WriteFile failed (" + std::to_string(GetLastError()) + ")";
            CloseHandle(h);
            DeleteFileW(tmp.c_str());
            return false;
        }
        ptr += chunk;
        rem -= chunk;
    }
    CloseHandle(h);
    if (!MoveFileExW(tmp.c_str(), final_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        err = "MoveFileExW failed (" + std::to_string(GetLastError()) + ")";
        DeleteFileW(tmp.c_str());
        return false;
    }
    return true;
}

bool atomic_write_text(const std::filesystem::path& final_path, const std::string& text, std::string& err) {
    return atomic_write_file(final_path, text.data(), text.size(), err);
}

bool get_d3d12_resource(const NVSDK_NGX_Parameter& p, const char* key, ID3D12Resource*& out_res, bool& out_was_present) {
    out_res = nullptr;
    out_was_present = false;
    ID3D12Resource* r = nullptr;
    if (p.Get(key, &r) == NVSDK_NGX_Result_Success) {
        out_was_present = true;
        if (r) {
            out_res = r;
            return true;
        }
    }
    void* vp = nullptr;
    if (p.Get(key, &vp) == NVSDK_NGX_Result_Success) {
        out_was_present = true;
        if (vp) {
            out_res = static_cast<ID3D12Resource*>(vp);
            return true;
        }
    }
    return false;
}

uint32_t read_u32_param(const NVSDK_NGX_Parameter& p, const char* key, bool& present) {
    present = false;
    unsigned int u = 0;
    if (p.Get(key, &u) == NVSDK_NGX_Result_Success) {
        present = true;
        return uint32_t(u);
    }
    int i = 0;
    if (p.Get(key, &i) == NVSDK_NGX_Result_Success) {
        present = true;
        return uint32_t(i);
    }
    return 0u;
}

struct MatrixRead {
    bool present = false;
    std::string matched_key;
    float vals[16]{};
};

// Deep-copy 16 floats immediately without transposing (supports pointer-to-float[16] or NGX void*).
MatrixRead read_matrix_param(const NVSDK_NGX_Parameter& p, const char* primary, const char* alias1, const char* alias2) {
    MatrixRead out{};
    const char* keys[3] = {primary, alias1, alias2};
    for (const char* k : keys) {
        if (!k) continue;
        void* vp = nullptr;
        if (p.Get(k, &vp) == NVSDK_NGX_Result_Success && vp) {
            // Check readable memory safely inside SEH? On MinGW, just validate non-null and copy.
            std::memcpy(out.vals, vp, sizeof(out.vals));
            out.present = true;
            out.matched_key = k;
            return out;
        }
    }
    return out;
}

bool query_free_bytes(const std::string& dir_u8, uint64_t& out_free) {
    out_free = 0;
    std::error_code ec;
    const auto p = openrr::u8::path(dir_u8);
    std::filesystem::create_directories(p, ec);
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(p.c_str(), &avail, nullptr, nullptr)) return false;
    out_free = uint64_t(avail.QuadPart);
    return true;
}

void beep_async(DWORD freq, DWORD dur_ms, int count = 1) {
    std::thread([freq, dur_ms, count] {
        for (int i = 0; i < count; ++i) {
            Beep(freq, dur_ms);
            if (i + 1 < count) Sleep(40);
        }
    }).detach();
}

}  // namespace

// ============================================================================
// Pure Registries & Helpers
// ============================================================================

const std::vector<TextureRoleDef>& known_texture_roles() {
    static const std::vector<TextureRoleDef> v = {
        // Core 8
        {"color", "Color", NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, false, false, false},
        {"diffuse_albedo", NVSDK_NGX_Parameter_DiffuseAlbedo, NVSDK_NGX_Parameter_DLSS_Input_DiffuseAlbedo_Subrect_Base_X, NVSDK_NGX_Parameter_DLSS_Input_DiffuseAlbedo_Subrect_Base_Y, false, false, false},
        {"specular_albedo", NVSDK_NGX_Parameter_SpecularAlbedo, NVSDK_NGX_Parameter_DLSS_Input_SpecularAlbedo_Subrect_Base_X, NVSDK_NGX_Parameter_DLSS_Input_SpecularAlbedo_Subrect_Base_Y, false, false, false},
        {"normals", NVSDK_NGX_Parameter_GBuffer_Normals, NVSDK_NGX_Parameter_DLSS_Input_Normals_Subrect_Base_X, NVSDK_NGX_Parameter_DLSS_Input_Normals_Subrect_Base_Y, false, false, false},
        {"roughness", NVSDK_NGX_Parameter_GBuffer_Roughness, NVSDK_NGX_Parameter_DLSS_Input_Roughness_Subrect_Base_X, NVSDK_NGX_Parameter_DLSS_Input_Roughness_Subrect_Base_Y, false, false, false},
        {"depth", NVSDK_NGX_Parameter_Depth, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, false, false, false},
        {"motion", NVSDK_NGX_Parameter_MotionVectors, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, false, false, false},
        {"specular_hit_distance", NVSDK_NGX_Parameter_DLSSD_SpecularHitDistance, NVSDK_NGX_Parameter_DLSSD_SpecularHitDistance_Subrect_Base_X, NVSDK_NGX_Parameter_DLSSD_SpecularHitDistance_Subrect_Base_Y, false, false, false},
        // Extended ray/hit & motion guides
        {"specular_ray_dir_hit_dist", NVSDK_NGX_Parameter_DLSSD_SpecularRayDirectionHitDistance, NVSDK_NGX_Parameter_DLSSD_SpecularRayDirectionHitDistance_Subrect_Base_X, NVSDK_NGX_Parameter_DLSSD_SpecularRayDirectionHitDistance_Subrect_Base_Y, false, false, false},
        {"specular_ray_dir", "DLSSD.SpecularRayDirection", "DLSSD.SpecularRayDirection.Subrect.Base.X", "DLSSD.SpecularRayDirection.Subrect.Base.Y", false, true, false},
        {"diffuse_hit_distance", "DLSSD.DiffuseHitDistance", "DLSSD.DiffuseHitDistance.Subrect.Base.X", "DLSSD.DiffuseHitDistance.Subrect.Base.Y", false, true, false},
        {"diffuse_ray_dir", "DLSSD.DiffuseRayDirection", "DLSSD.DiffuseRayDirection.Subrect.Base.X", "DLSSD.DiffuseRayDirection.Subrect.Base.Y", false, true, false},
        {"diffuse_ray_dir_hit_dist", "DLSSD.DiffuseRayDirectionHitDistance", "DLSSD.DiffuseRayDirectionHitDistance.Subrect.Base.X", "DLSSD.DiffuseRayDirectionHitDistance.Subrect.Base.Y", false, true, false},
        {"specular_mvec", NVSDK_NGX_Parameter_GBuffer_SpecularMvec, "GBuffer.SpecularMvec.Subrect.Base.X", "GBuffer.SpecularMvec.Subrect.Base.Y", false, false, true},
        {"ray_tracing_hit_distance", "RayTracingHitDistance", "RayTracingHitDistance.Subrect.Base.X", "RayTracingHitDistance.Subrect.Base.Y", false, true, false},
        {"motion_vectors_reflection", "MotionVectorsReflection", "MotionVectorsReflection.Subrect.Base.X", "MotionVectorsReflection.Subrect.Base.Y", false, false, true},
        {"motion_vectors_3d", "MotionVectors3D", nullptr, nullptr, false, false, true},
        // Masks & auxiliary guides
        {"disocclusion_mask", "DLSS.DisocclusionMask", "DLSS.DisocclusionMask.Subrect.Base.X", "DLSS.DisocclusionMask.Subrect.Base.Y", false, false, false},
        {"color_before_fog", NVSDK_NGX_Parameter_DLSSD_ColorBeforeFog, "DLSSD.ColorBeforeFog.Subrect.Base.X", "DLSSD.ColorBeforeFog.Subrect.Base.Y", false, true, false},
        {"color_after_fog", "DLSSD.ColorAfterFog", "DLSSD.ColorAfterFog.Subrect.Base.X", "DLSSD.ColorAfterFog.Subrect.Base.Y", false, true, false},
        {"sss_guide", NVSDK_NGX_Parameter_DLSSD_ScreenSpaceSubsurfaceScatteringGuide, "DLSSD.ScreenSpaceSubsurfaceScatteringGuide.Subrect.Base.X", "DLSSD.ScreenSpaceSubsurfaceScatteringGuide.Subrect.Base.Y", false, true, false},
        {"color_before_sss", "DLSSD.ColorBeforeScreenSpaceSubsurfaceScattering", "DLSSD.ColorBeforeScreenSpaceSubsurfaceScattering.Subrect.Base.X", "DLSSD.ColorBeforeScreenSpaceSubsurfaceScattering.Subrect.Base.Y", false, true, false},
        {"color_after_sss", "DLSSD.ColorAfterScreenSpaceSubsurfaceScattering", "DLSSD.ColorAfterScreenSpaceSubsurfaceScattering.Subrect.Base.X", "DLSSD.ColorAfterScreenSpaceSubsurfaceScattering.Subrect.Base.Y", false, true, false},
        {"color_before_particles", NVSDK_NGX_Parameter_DLSSD_ColorBeforeParticles, "DLSSD.ColorBeforeParticles.Subrect.Base.X", "DLSSD.ColorBeforeParticles.Subrect.Base.Y", false, true, false},
        {"color_after_particles", "DLSSD.ColorAfterParticles", "DLSSD.ColorAfterParticles.Subrect.Base.X", "DLSSD.ColorAfterParticles.Subrect.Base.Y", false, true, false},
        {"transparency_layer", "DLSS.TransparencyLayer", "DLSS.TransparencyLayer.Subrect.Base.X", "DLSS.TransparencyLayer.Subrect.Base.Y", false, false, false},
        {"transparency_opacity", "DLSS.TransparencyLayerOpacity", "DLSS.TransparencyLayerOpacity.Subrect.Base.X", "DLSS.TransparencyLayerOpacity.Subrect.Base.Y", false, false, false},
        {"transparency_mvecs", "DLSS.TransparencyLayerMvecs", "DLSS.TransparencyLayerMvecs.Subrect.Base.X", "DLSS.TransparencyLayerMvecs.Subrect.Base.Y", false, false, false},
        {"transparency_mask", "TransparencyMask", "DLSS.Input.TransparencyMask.Subrect.Base.X", "DLSS.Input.TransparencyMask.Subrect.Base.Y", false, false, false},
        {"bias_current_color_mask", "DLSS.Input.Bias.Current.Color.Mask", "DLSS.Input.Bias.Current.Color.Subrect.Base.X", "DLSS.Input.Bias.Current.Color.Subrect.Base.Y", false, false, false},
        {"responsivity_mask", "DLSSD.ResponsivityMask", "DLSSD.ResponsivityMask.Subrect.Base.X", "DLSSD.ResponsivityMask.Subrect.Base.Y", false, false, false},
        {"color_before_transparency", NVSDK_NGX_Parameter_DLSSD_ColorBeforeTransparency, "DLSSD.ColorBeforeTransparency.Subrect.Base.X", "DLSSD.ColorBeforeTransparency.Subrect.Base.Y", false, true, false},
        {"color_after_transparency", "DLSSD.ColorAfterTransparency", "DLSSD.ColorAfterTransparency.Subrect.Base.X", "DLSSD.ColorAfterTransparency.Subrect.Base.Y", false, true, false},
        {"dof_guide", NVSDK_NGX_Parameter_DLSSD_DepthOfFieldGuide, "DLSSD.DepthOfFieldGuide.Subrect.Base.X", "DLSSD.DepthOfFieldGuide.Subrect.Base.Y", false, true, false},
        {"color_before_dof", "DLSSD.ColorBeforeDepthOfField", "DLSSD.ColorBeforeDepthOfField.Subrect.Base.X", "DLSSD.ColorBeforeDepthOfField.Subrect.Base.Y", false, true, false},
        {"color_after_dof", "DLSSD.ColorAfterDepthOfField", "DLSSD.ColorAfterDepthOfField.Subrect.Base.X", "DLSSD.ColorAfterDepthOfField.Subrect.Base.Y", false, true, false},
        {"refraction_guide", "DLSSD.ScreenSpaceRefractionGuide", "DLSSD.ScreenSpaceRefractionGuide.Subrect.Base.X", "DLSSD.ScreenSpaceRefractionGuide.Subrect.Base.Y", false, true, false},
        {"color_before_refraction", "DLSSD.ColorBeforeScreenSpaceRefraction", "DLSSD.ColorBeforeScreenSpaceRefraction.Subrect.Base.X", "DLSSD.ColorBeforeScreenSpaceRefraction.Subrect.Base.Y", false, true, false},
        {"color_after_refraction", "DLSSD.ColorAfterScreenSpaceRefraction", "DLSSD.ColorAfterScreenSpaceRefraction.Subrect.Base.X", "DLSSD.ColorAfterScreenSpaceRefraction.Subrect.Base.Y", false, true, false},
        {"reflected_albedo", "DLSSD.ReflectedAlbedo", "DLSSD.ReflectedAlbedo.Subrect.Base.X", "DLSSD.ReflectedAlbedo.Subrect.Base.Y", false, true, false},
        {"alpha", "DLSSD.Alpha", "DLSSD.Alpha.Subrect.Base.X", "DLSSD.Alpha.Subrect.Base.Y", false, true, false},
        {"depth_high_res", "DepthHighRes", "DepthHighRes.Subrect.Base.X", "DepthHighRes.Subrect.Base.Y", false, false, false},
        {"exposure", "ExposureTexture", nullptr, nullptr, false, false, false},
        {"emissive", "GBuffer.Emissive", "GBuffer.Emissive.Subrect.Base.X", "GBuffer.Emissive.Subrect.Base.Y", false, true, false},
        {"particle_mask", "IsParticleMask", nullptr, nullptr, false, true, false},
        {"animated_texture_mask", "AnimatedTextureMask", nullptr, nullptr, false, true, false},
        {"position_view_space", "Position.ViewSpace", nullptr, nullptr, false, true, false},
        // Output (always recorded as metadata; pixels captured only when CaptureRef requests it)
        {"output", NVSDK_NGX_Parameter_Output, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, true, false, false},
    };
    return v;
}

const std::vector<ScalarParamDef>& known_eval_scalar_params() {
    static const std::vector<ScalarParamDef> v = {
        {NVSDK_NGX_Parameter_Jitter_Offset_X, true, false, false},
        {NVSDK_NGX_Parameter_Jitter_Offset_Y, true, false, false},
        {NVSDK_NGX_Parameter_MV_Scale_X, true, false, false},
        {NVSDK_NGX_Parameter_MV_Scale_Y, true, false, false},
        {NVSDK_NGX_Parameter_Reset, false, true, true},
        {NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, false, true, true},
        {NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, false, true, true},
        {"DLSS.Pre.Exposure", true, false, false},
        {"DLSS.Exposure.Scale", true, false, false},
        {"Sharpness", true, false, false},
        {"FrameTimeDeltaInMsec", true, false, false},
        {"TonemapperType", false, true, true},
        {"DLSS.Indicator.Invert.X.Axis", false, true, true},
        {"DLSS.Indicator.Invert.Y.Axis", false, true, true},
        {NVSDK_NGX_Parameter_DLSS_Denoise_Mode, false, true, true},
        {NVSDK_NGX_Parameter_DLSS_Roughness_Mode, false, true, true},
        {NVSDK_NGX_Parameter_Use_HW_Depth, false, true, true},
        {"DLSS.Input.Color.Subrect.Base.X", false, true, true},
        {"DLSS.Input.Color.Subrect.Base.Y", false, true, true},
        {"DLSS.Output.Subrect.Base.X", false, true, true},
        {"DLSS.Output.Subrect.Base.Y", false, true, true},
    };
    return v;
}

const std::vector<const char*>& known_create_scalar_params() {
    static const std::vector<const char*> v = {
        NVSDK_NGX_Parameter_Width,
        NVSDK_NGX_Parameter_Height,
        NVSDK_NGX_Parameter_OutWidth,
        NVSDK_NGX_Parameter_OutHeight,
        NVSDK_NGX_Parameter_PerfQualityValue,
        NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags,
        NVSDK_NGX_Parameter_DLSS_Denoise_Mode,
        NVSDK_NGX_Parameter_DLSS_Roughness_Mode,
        NVSDK_NGX_Parameter_Use_HW_Depth,
        "DLSS.Enable.Output.Subrects",
        "CreationNodeMask",
        "VisibilityNodeMask",
    };
    return v;
}

const std::vector<const char*>& known_create_preset_keys() {
    static const std::vector<const char*> v = {
        "RayReconstruction.Hint.Render.Preset.DLAA",
        "RayReconstruction.Hint.Render.Preset.Quality",
        "RayReconstruction.Hint.Render.Preset.Balanced",
        "RayReconstruction.Hint.Render.Preset.Performance",
        "RayReconstruction.Hint.Render.Preset.UltraPerformance",
        "RayReconstruction.Hint.Render.Preset.UltraQuality",
        "DLSS.Hint.Render.Preset.DLAA",
        "DLSS.Hint.Render.Preset.Quality",
        "DLSS.Hint.Render.Preset.Balanced",
        "DLSS.Hint.Render.Preset.Performance",
        "DLSS.Hint.Render.Preset.UltraPerformance",
        "DLSS.Hint.Render.Preset.UltraQuality",
    };
    return v;
}

ParsedHotkey parse_hotkey(const std::string& spec) {
    auto make_default = [](bool fallback) -> ParsedHotkey {
        return ParsedHotkey{{0x78u}, "F9", fallback};
    };
    const std::string s = trim_str(spec);
    if (s.empty()) return make_default(false);

    std::vector<uint8_t> vks;
    std::vector<std::string> names;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t plus = s.find('+', pos);
        const std::string raw_tok = trim_str(s.substr(pos, plus == std::string::npos ? std::string::npos : plus - pos));
        if (raw_tok.empty()) return make_default(true);
        const std::string tok = lower_str(raw_tok);
        uint8_t vk = 0;
        std::string canon;
        if (tok == "ctrl" || tok == "control") { vk = VK_CONTROL; canon = "Ctrl"; }
        else if (tok == "shift") { vk = VK_SHIFT; canon = "Shift"; }
        else if (tok == "alt" || tok == "menu") { vk = VK_MENU; canon = "Alt"; }
        else if (tok == "pause" || tok == "break") { vk = VK_PAUSE; canon = "Pause"; }
        else if (tok == "scroll" || tok == "scrolllock") { vk = VK_SCROLL; canon = "ScrollLock"; }
        else if (tok == "insert" || tok == "ins") { vk = VK_INSERT; canon = "Insert"; }
        else if (tok == "home") { vk = VK_HOME; canon = "Home"; }
        else if (tok == "end") { vk = VK_END; canon = "End"; }
        else if (tok == "pageup" || tok == "pgup") { vk = VK_PRIOR; canon = "PageUp"; }
        else if (tok == "pagedown" || tok == "pgdn") { vk = VK_NEXT; canon = "PageDown"; }
        else if (tok == "delete" || tok == "del") { vk = VK_DELETE; canon = "Delete"; }
        else if (tok == "printscreen" || tok == "prtsc" || tok == "snapshot") { vk = VK_SNAPSHOT; canon = "PrintScreen"; }
        else if (tok.size() >= 2 && tok[0] == 'f') {
            char* endp = nullptr;
            const long fnum = std::strtol(tok.c_str() + 1, &endp, 10);
            if (!endp || *endp != '\0' || fnum < 1 || fnum > 24) return make_default(true);
            vk = uint8_t(VK_F1 + (fnum - 1));
            canon = "F" + std::to_string(fnum);
        } else if ((tok.rfind("numpad", 0) == 0 || tok.rfind("num", 0) == 0)) {
            const size_t off = (tok.rfind("numpad", 0) == 0) ? 6 : 3;
            char* endp = nullptr;
            const long d = std::strtol(tok.c_str() + off, &endp, 10);
            if (!endp || *endp != '\0' || d < 0 || d > 9) return make_default(true);
            vk = uint8_t(VK_NUMPAD0 + d);
            canon = "Numpad" + std::to_string(d);
        } else if (tok.size() > 2 && tok[0] == '0' && tok[1] == 'x') {
            char* endp = nullptr;
            const unsigned long hx = std::strtoul(tok.c_str(), &endp, 16);
            if (!endp || *endp != '\0' || hx == 0 || hx > 0xFE) return make_default(true);
            vk = uint8_t(hx);
            char b[16];
            std::snprintf(b, sizeof b, "0x%02X", unsigned(vk));
            canon = b;
        } else if (tok.size() == 1 && std::isalnum(static_cast<unsigned char>(tok[0]))) {
            const char up = char(std::toupper(static_cast<unsigned char>(tok[0])));
            vk = uint8_t(up);
            canon = std::string(1, up);
        } else {
            return make_default(true);
        }
        if (std::find(vks.begin(), vks.end(), vk) == vks.end()) {
            vks.push_back(vk);
            names.push_back(canon);
        }
        if (plus == std::string::npos) break;
        pos = plus + 1;
    }
    if (vks.empty() || vks.size() > 4) return make_default(true);
    std::string out_canon;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) out_canon += "+";
        out_canon += names[i];
    }
    return ParsedHotkey{std::move(vks), std::move(out_canon), false};
}

bool is_depth_stencil_format(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
        return true;
    default:
        return false;
    }
}

bool is_block_compressed_format(DXGI_FORMAT fmt) noexcept {
    return (fmt >= DXGI_FORMAT_BC1_TYPELESS && fmt <= DXGI_FORMAT_BC5_SNORM) ||
           (fmt >= DXGI_FORMAT_BC6H_TYPELESS && fmt <= DXGI_FORMAT_BC7_UNORM_SRGB);
}

uint32_t dxgi_plane0_bpp(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT:
        return 16;
    case DXGI_FORMAT_R32G32B32_TYPELESS:
    case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT:
        return 12;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT:
        return 8;
    // Planar depth-stencil plane 0 copies R32_FLOAT rows (4 B/texel), matching runtime/src/runtime.cpp.
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        return 4;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R8G8B8A8_SNORM:
    case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM:
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
        return 4;
    case DXGI_FORMAT_R8G8_TYPELESS:
    case DXGI_FORMAT_R8G8_UNORM:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_R16_FLOAT:
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R16_SNORM:
    case DXGI_FORMAT_R16_SINT:
        return 2;
    case DXGI_FORMAT_R8_TYPELESS:
    case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8_SNORM:
    case DXGI_FORMAT_R8_SINT:
    case DXGI_FORMAT_A8_UNORM:
        return 1;
    default:
        return 0;
    }
}

std::string resolve_capture_dir(const std::string& configured_dir) {
    const std::string cleaned = trim_quotes(configured_dir);
    if (!cleaned.empty() && lower_str(cleaned) != "auto") return cleaned;
    std::string base = get_env_u8(L"LOCALAPPDATA");
    if (base.empty()) base = get_env_u8(L"TEMP");
    if (base.empty()) return {};
    const auto p = openrr::u8::path(base) / "OpenRR" / "captures" / openrr::u8::path(exe_stem_u8());
    return openrr::u8::text(p);
}

bool reserve_exclusive_raw_clip_dir(const std::string& base_dir, uint32_t& next_clip_id,
                                    uint32_t& out_clip_id, std::string& out_dir_u8) {
    out_dir_u8.clear();
    if (base_dir.empty()) return false;
    std::error_code ec;
    const auto root = openrr::u8::path(base_dir);
    std::filesystem::create_directories(root, ec);
    for (uint32_t tries = 0; tries < 10000u; ++tries) {
        const uint32_t cand = next_clip_id++;
        char name[32];
        std::snprintf(name, sizeof name, "raw_ngx_clip_%04u", cand);
        const auto dir = root / name;
        ec.clear();
        if (std::filesystem::create_directory(dir, ec)) {
            out_clip_id = cand;
            out_dir_u8 = openrr::u8::text(dir);
            return true;
        }
        if (ec && ec != std::errc::file_exists) {
            return false;
        }
    }
    return false;
}

std::vector<BarrierResourceEntry> dedup_barrier_resources(const std::vector<BarrierResourceEntry>& in) {
    std::vector<BarrierResourceEntry> out;
    out.reserve(in.size());
    for (const auto& e : in) {
        if (!e.resource) continue;
        bool found = false;
        for (auto& existing : out) {
            if (existing.resource == e.resource) {
                existing.is_output = existing.is_output || e.is_output;
                found = true;
                break;
            }
        }
        if (!found) out.push_back(e);
    }
    return out;
}

std::string format_adapter_info_json(ID3D12Device* dev) {
    std::string name = "unknown";
    uint32_t vendor = 0, device_id = 0;
    uint64_t luid_val = 0;
    if (dev) {
        const LUID luid = dev->GetAdapterLuid();
        luid_val = (uint64_t(uint32_t(luid.HighPart)) << 32) | uint32_t(luid.LowPart);
        IDXGIFactory4* fac = nullptr;
        HMODULE dxgi = GetModuleHandleW(L"dxgi.dll");
        if (!dxgi) dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        auto create_factory = dxgi ? reinterpret_cast<decltype(&CreateDXGIFactory1)>(
            GetProcAddress(dxgi, "CreateDXGIFactory1")) : nullptr;
        if (create_factory && SUCCEEDED(create_factory(IID_PPV_ARGS(&fac))) && fac) {
            IDXGIAdapter1* ad = nullptr;
            if (SUCCEEDED(fac->EnumAdapterByLuid(luid, IID_PPV_ARGS(&ad))) && ad) {
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(ad->GetDesc1(&desc))) {
                    name = openrr::u8::narrow(desc.Description);
                    vendor = desc.VendorId;
                    device_id = desc.DeviceId;
                }
                ad->Release();
            }
            fac->Release();
        }
    }
    std::ostringstream oss;
    oss << "{\"name\":\"" << json_escape(name)
        << "\",\"vendor_id\":\"" << format_u32_hex(vendor)
        << "\",\"device_id\":\"" << format_u32_hex(device_id)
        << "\",\"luid\":\"0x" << std::hex << luid_val << std::dec << "\"}";
    return oss.str();
}

// ============================================================================
// RawNgxCapturer Implementation
// ============================================================================

struct CapturedScalar {
    std::string key;
    bool present = false;
    bool has_float = false;
    bool has_uint = false;
    bool has_int = false;
    float f = 0.0f;
    uint32_t u = 0;
    int32_t i = 0;
};

struct CapturedTexRecord {
    std::string role;
    std::string ngx_key;
    std::string presence; // "present", "null", "missing"
    int resource_id = -1;
    uint32_t resource_format = 0;
    uint32_t footprint_format = 0;
    uint32_t plane_slice = 0;
    uint32_t full_w = 0, full_h = 0;
    uint32_t sub_x = 0, sub_y = 0, width = 0, height = 0;
    uint32_t copy_w = 0, copy_h = 0;
    bool copy_used_box = false;
    bool is_output = false;
    bool has_pixels = false;
    uint64_t rb_offset = 0;
    uint64_t row_pitch = 0;
    uint64_t row_bytes = 0;
    uint32_t bpp = 0;
    std::string file;
    std::string sha256;
    uint64_t bytes = 0;
};

enum class SlotState : uint8_t {
    Free = 0,
    Recording,
    PendingGpu,
    Writing,
    Quarantined,
};

struct QuarantinedBuffer {
    ID3D12Resource* res = nullptr;
    uint8_t* map = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    uint64_t rec_epoch = 0;
    ID3D12Fence* fence = nullptr;
    uint64_t fence_val = 0;
    uint64_t dev_gen = 0;
    bool is_sentinel = false;
};

struct PendingFrameData {
    std::string clip_dir;
    uint32_t clip_id = 0;
    uint32_t clip_frame = 0;
    uint32_t clip_frames = 0;
    uint64_t engine_frame = 0;
    int64_t qpc = 0;
    int64_t qpc_freq = 0;
    uint32_t render_w = 0, render_h = 0;
    uint32_t output_w = 0, output_h = 0;
    bool reset_original_present = false;
    uint32_t reset_original = 0;
    uint32_t reset_effective = 0;
    bool forced_f0_reset = false;
    bool output_ref_copied = false;
    bool fallback_barrier_used = false;
    std::string effective_meta_json;
    std::vector<CapturedScalar> scalars;
    MatrixRead world_to_view;
    MatrixRead view_to_clip;
    std::vector<CapturedTexRecord> textures;
};

struct CapSlot {
    SlotState state = SlotState::Free;
    ID3D12Resource* rb = nullptr;
    ID3D12Device* rb_dev = nullptr;
    uint64_t rb_dev_gen = 0;
    uint64_t rb_size = 0;
    uint8_t* map = nullptr;
    ID3D12Device* dev = nullptr;
    uint64_t dev_gen = 0;
    ID3D12GraphicsCommandList* cmd = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    uint64_t rec_epoch = 0;
    ID3D12Fence* fence = nullptr;
    uint64_t fence_val = 0;
    uint32_t slot_clip_id = 0;
    uint32_t generation = 0;
    uint32_t expected_sentinel = 0;
    std::chrono::steady_clock::time_point submitted_at{};
    PendingFrameData meta{};
};

struct AllocEpochEntry {
    uint64_t epoch = 1;
    bool released = false;
};

struct SessionSnapshot {
    bool valid = false;
    bool missed_create = false;
    std::string recorder;
    std::string hooked_module_path;
    std::string hooked_module_version;
    std::string adapter_json;
    std::string game_exe;
    uint32_t width = 0, height = 0, out_width = 0, out_height = 0;
    uint32_t create_flags = 0;
    std::vector<CapturedScalar> create_scalars;
    std::vector<CapturedScalar> preset_hints;
};

struct RawNgxCapturer::Impl {
    RawCaptureConfig cfg{};
    ParsedHotkey parsed_hk = parse_hotkey(kRawCapDefaultHotkey);
    std::atomic<bool> enabled{false};
    std::atomic<bool> recording{false};
    std::atomic<bool> stop_worker{false};
    std::atomic<uint32_t> pending_gpu_count{0};
    std::atomic<LogCb> log_cb{nullptr};

    // Allocator & command-list lifecycle tracker
    std::mutex alloc_m;
    uint64_t next_epoch = 1;
    std::unordered_map<ID3D12GraphicsCommandList*, ID3D12CommandAllocator*> list_to_alloc;
    std::unordered_map<ID3D12CommandAllocator*, AllocEpochEntry> alloc_epochs;

    // Barrier tracker (pure D3D12)
    openrr::pe::CaptureBarrierTracker barriers;

    // Session & clip state (guarded by m)
    std::mutex m;
    std::condition_variable cv;
    SessionSnapshot session{};
    uint64_t session_owner_key = 0;
    uint64_t active_owner_key = 0;
    ID3D12Device* active_dev = nullptr;
    uint32_t next_clip_id = 0;
    uint32_t active_clip_id = 0;
    uint32_t active_clip_frame = 0;
    uint32_t active_clip_frames = 0;
    int active_clip_ref = 0;
    bool active_force_reset = false;
    bool forced_f0_reset_applied = false;
    std::string active_clip_dir;
    std::string last_clip_dir;
    std::string active_session_sha256;
    std::map<uint32_t, std::string> active_frame_hashes;
    bool clip_aborted = false;
    std::string abort_reason;
    bool clip_requested = false;
    bool prev_hotkey_down = false;
    bool unsupported_warned = false;
    bool fallback_barrier_warned = false;
    uint32_t next_gen = 1;
    uint32_t ring_cursor = 0;
    ID3D12Device* dev = nullptr;
    uint64_t dev_gen = 0;
    ID3D12Resource* sentinel_upload = nullptr;
    uint8_t* sentinel_map = nullptr;
    ID3D12Fence* cap_fence = nullptr;
    ID3D12Device* cap_fence_dev = nullptr;
    uint64_t next_fence_val = 0;
    std::array<CapSlot, kRawCapRing> ring{};
    std::vector<QuarantinedBuffer> quarantined;
    std::thread writer;
    bool writer_started = false;

    static bool fence_completed(ID3D12Fence* f, uint64_t fv) noexcept {
        if (!f || fv == 0) return false;
        const UINT64 done = f->GetCompletedValue();
        return done != UINT64_MAX && done >= fv;
    }

    static void release_slot_fence(CapSlot& s) noexcept {
        if (s.fence) {
            s.fence->Release();
            s.fence = nullptr;
        }
        s.fence_val = 0;
    }

    void set_slot_state_locked(CapSlot& s, SlotState next) noexcept {
        const bool was_pending = (s.state == SlotState::PendingGpu);
        const bool is_pending = (next == SlotState::PendingGpu);
        s.state = next;
        if (was_pending && !is_pending) {
            pending_gpu_count.fetch_sub(1u, std::memory_order_release);
        } else if (!was_pending && is_pending) {
            pending_gpu_count.fetch_add(1u, std::memory_order_release);
        }
    }

    ID3D12Fence* ensure_fence_locked(ID3D12Device* d) {
        if (!d) return nullptr;
        if (cap_fence && cap_fence_dev == d) return cap_fence;
        if (cap_fence) {
            cap_fence->Release();
            cap_fence = nullptr;
            cap_fence_dev = nullptr;
        }
        ID3D12Fence* f = nullptr;
        if (FAILED(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f))) || !f) {
            return nullptr;
        }
        cap_fence = f;
        cap_fence_dev = d;
        next_fence_val = 0;
        return cap_fence;
    }

    void emit_log(const std::string& msg) {
        if (auto cb = log_cb.load(std::memory_order_acquire)) cb(msg.c_str());
    }

    bool ensure_sentinel_locked(ID3D12Device* d) {
        if (sentinel_upload && dev == d) return true;
        if (sentinel_upload && dev != d) {
            // Device changed: keep old sentinel alive until every slot and quarantined buffer
            // referencing the old device generation has retired.
            quarantined.push_back(QuarantinedBuffer{sentinel_upload, sentinel_map, nullptr, 0, nullptr, 0, dev_gen, true});
            sentinel_upload = nullptr;
            sentinel_map = nullptr;
        }
        dev = d;
        ++dev_gen;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = kSentinelCount * sizeof(uint32_t);
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN;
        rd.SampleDesc = {1, 0};
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ID3D12Resource* res = nullptr;
        if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                              D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&res))) || !res) {
            return false;
        }
        void* mapped = nullptr;
        if (FAILED(res->Map(0, nullptr, &mapped)) || !mapped) {
            res->Release();
            return false;
        }
        auto* words = static_cast<uint32_t*>(mapped);
        for (uint32_t i = 0; i < kSentinelCount; ++i) words[i] = kSentinelMagicBase + i;
        sentinel_upload = res;
        sentinel_map = static_cast<uint8_t*>(mapped);
        return true;
    }

    bool alloc_is_retired(ID3D12CommandAllocator* alloc, uint64_t rec_epoch) {
        if (!alloc || rec_epoch == 0) return false;
        std::lock_guard<std::mutex> lock(alloc_m);
        auto it = alloc_epochs.find(alloc);
        return it != alloc_epochs.end() && (it->second.epoch > rec_epoch || it->second.released);
    }

    std::pair<ID3D12CommandAllocator*, uint64_t> lookup_list_alloc(ID3D12GraphicsCommandList* cl) {
        std::lock_guard<std::mutex> lock(alloc_m);
        auto lit = list_to_alloc.find(cl);
        if (lit == list_to_alloc.end() || !lit->second) return {nullptr, 0};
        ID3D12CommandAllocator* alloc = lit->second;
        auto& ae = alloc_epochs[alloc];
        if (ae.epoch == 0 || ae.released) {
            ae = AllocEpochEntry{next_epoch++, false};
        }
        return {alloc, ae.epoch};
    }

    void sweep_quarantined_locked(bool force_release) {
        // First retire non-sentinel readback buffers.
        for (auto it = quarantined.begin(); it != quarantined.end();) {
            if (it->is_sentinel) { ++it; continue; }
            const bool retired = force_release || fence_completed(it->fence, it->fence_val) ||
                                 alloc_is_retired(it->alloc, it->rec_epoch);
            if (retired) {
                if (it->fence) {
                    it->fence->Release();
                    it->fence = nullptr;
                }
                if (it->res) {
                    if (it->map) it->res->Unmap(0, nullptr);
                    it->res->Release();
                }
                it = quarantined.erase(it);
            } else {
                ++it;
            }
        }
        // Then retire quarantined sentinels only when no active slot or readback buffer shares their device generation.
        for (auto it = quarantined.begin(); it != quarantined.end();) {
            if (!it->is_sentinel) { ++it; continue; }
            bool in_use = false;
            if (!force_release) {
                for (const auto& s : ring) {
                    if (s.state != SlotState::Free && s.dev_gen == it->dev_gen) { in_use = true; break; }
                }
                if (!in_use) {
                    for (const auto& q : quarantined) {
                        if (!q.is_sentinel && q.dev_gen == it->dev_gen) { in_use = true; break; }
                    }
                }
            }
            if (!in_use) {
                if (it->fence) {
                    it->fence->Release();
                    it->fence = nullptr;
                }
                if (it->res) {
                    if (it->map) it->res->Unmap(0, nullptr);
                    it->res->Release();
                }
                it = quarantined.erase(it);
            } else {
                ++it;
            }
        }
    }

    void quarantine_slot_locked(CapSlot& s) {
        if (s.rb) {
            quarantined.push_back(QuarantinedBuffer{s.rb, s.map, s.alloc, s.rec_epoch, s.fence, s.fence_val, s.rb_dev_gen, false});
            s.rb = nullptr;
            s.rb_dev = nullptr;
            s.rb_dev_gen = 0;
            s.map = nullptr;
            s.rb_size = 0;
            s.fence = nullptr;
            s.fence_val = 0;
        } else {
            release_slot_fence(s);
        }
        s.dev = nullptr;
        s.dev_gen = 0;
        s.cmd = nullptr;
        s.alloc = nullptr;
        s.rec_epoch = 0;
        s.slot_clip_id = 0;
        set_slot_state_locked(s, SlotState::Free);
        s.meta = PendingFrameData{};
    }

    std::string build_session_json_locked(const std::string& status, const std::string& clip_sha256) const {
        std::ostringstream oss;
        oss << "{\n"
            << "  \"format\": \"" << kRawNgxFormatTag << "\",\n"
            << "  \"protocol\": \"" << kRawNgxProtocolTag << "\",\n"
            << "  \"graphics_api\": \"d3d12\",\n"
            << "  \"status\": \"" << json_escape(status) << "\",\n"
            << "  \"recorder\": \"" << json_escape(session.recorder) << "\",\n"
            << "  \"hooked_module_path\": \"" << json_escape(session.hooked_module_path) << "\",\n"
            << "  \"hooked_module_version\": \"" << json_escape(session.hooked_module_version) << "\",\n"
            << "  \"game_exe\": \"" << json_escape(session.game_exe) << "\",\n"
            << "  \"adapter\": " << (session.adapter_json.empty() ? "{}" : session.adapter_json) << ",\n"
            << "  \"missed_create\": " << (session.missed_create ? "true" : "false") << ",\n"
            << "  \"clip_id\": " << active_clip_id << ",\n"
            << "  \"frames_requested\": " << active_clip_frames << ",\n"
            << "  \"frames_written\": " << active_frame_hashes.size() << ",\n"
            << "  \"ref_mode\": " << active_clip_ref << ",\n"
            << "  \"force_reset_f0_opt_in\": " << (active_force_reset ? "true" : "false") << ",\n"
            << "  \"forced_f0_reset\": " << (forced_f0_reset_applied ? "true" : "false") << ",\n"
            << "  \"create\": {\n"
            << "    \"width\": " << session.width << ",\n"
            << "    \"height\": " << session.height << ",\n"
            << "    \"out_width\": " << session.out_width << ",\n"
            << "    \"out_height\": " << session.out_height << ",\n"
            << "    \"create_flags\": " << session.create_flags << ",\n"
            << "    \"create_flags_hex\": \"" << format_u32_hex(session.create_flags) << "\",\n"
            << "    \"flags\": {\n"
            << "      \"is_hdr\": " << (((session.create_flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) != 0) ? "true" : "false") << ",\n"
            << "      \"mv_low_res\": " << (((session.create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) != 0) ? "true" : "false") << ",\n"
            << "      \"mv_jittered\": " << (((session.create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVJittered) != 0) ? "true" : "false") << ",\n"
            << "      \"depth_inverted\": " << (((session.create_flags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0) ? "true" : "false") << ",\n"
            << "      \"do_sharpening\": " << (((session.create_flags & NVSDK_NGX_DLSS_Feature_Flags_DoSharpening) != 0) ? "true" : "false") << ",\n"
            << "      \"auto_exposure\": " << (((session.create_flags & NVSDK_NGX_DLSS_Feature_Flags_AutoExposure) != 0) ? "true" : "false") << ",\n"
            << "      \"alpha_upscaling\": " << (((session.create_flags & NVSDK_NGX_DLSS_Feature_Flags_AlphaUpscaling) != 0) ? "true" : "false") << "\n"
            << "    },\n"
            << "    \"scalars\": {";
        for (size_t i = 0; i < session.create_scalars.size(); ++i) {
            const auto& sc = session.create_scalars[i];
            if (i) oss << ",";
            oss << "\n      \"" << json_escape(sc.key) << "\": {\"present\": " << (sc.present ? "true" : "false");
            if (sc.has_uint) oss << ", \"u\": " << sc.u;
            if (sc.has_int) oss << ", \"i\": " << sc.i;
            oss << "}";
        }
        oss << "\n    },\n    \"preset_hints\": {";
        for (size_t i = 0; i < session.preset_hints.size(); ++i) {
            const auto& sc = session.preset_hints[i];
            if (i) oss << ",";
            oss << "\n      \"" << json_escape(sc.key) << "\": {\"present\": " << (sc.present ? "true" : "false");
            if (sc.has_uint) oss << ", \"u\": " << sc.u;
            oss << "}";
        }
        oss << "\n    }\n  }";
        if (!active_session_sha256.empty()) {
            oss << ",\n  \"session_sha256\": \"" << active_session_sha256 << "\"";
        }
        if (!clip_sha256.empty()) {
            oss << ",\n  \"clip_sha256\": \"" << clip_sha256 << "\"";
        }
        oss << "\n}\n";
        return oss.str();
    }

    bool write_session_status_locked(const std::string& dir, const std::string& status, const std::string& clip_sha256 = {}) {
        if (dir.empty()) return false;
        std::string err;
        const std::string text = build_session_json_locked(status, clip_sha256);
        const auto p = openrr::u8::path(dir) / "session.json";
        if (!atomic_write_text(p, text, err)) {
            emit_log("[raw_ngx] failed to update session.json: " + err);
            return false;
        }
        return true;
    }

    void write_slot_to_disk(CapSlot& s) {
        const auto& md = s.meta;
        const std::filesystem::path dir = openrr::u8::path(md.clip_dir);
        std::string write_err;
        bool ok = true;

        std::vector<CapturedTexRecord> final_tex = md.textures;
        std::string live_ref_json = "null";

        for (auto& tr : final_tex) {
            if (tr.has_pixels && ok) {
                const uint64_t dst_row_bytes = uint64_t(tr.width) * uint64_t(tr.bpp);
                const uint64_t total_bytes = dst_row_bytes * uint64_t(tr.height);
                const uint8_t* src_base = s.map + tr.rb_offset;
                std::vector<uint8_t> packed;
                try {
                    packed.resize(size_t(total_bytes));
                } catch (...) {
                    write_err = "out of memory packing texture " + tr.role;
                    ok = false;
                    break;
                }
                const uint32_t crop_x = tr.copy_used_box ? 0u : tr.sub_x;
                const uint32_t crop_y = tr.copy_used_box ? 0u : tr.sub_y;
                const uint64_t src_x_off = uint64_t(crop_x) * uint64_t(tr.bpp);
                for (uint32_t y = 0; y < tr.height; ++y) {
                    const uint8_t* src_row = src_base + uint64_t(crop_y + y) * tr.row_pitch + src_x_off;
                    std::memcpy(packed.data() + uint64_t(y) * dst_row_bytes, src_row, size_t(dst_row_bytes));
                }
                tr.bytes = total_bytes;
                tr.sha256 = sha256_hex(packed.data(), packed.size());
                char fname[128];
                if (tr.is_output) {
                    std::snprintf(fname, sizeof fname, "live_ref_f%04u.bin", md.clip_frame);
                } else {
                    std::snprintf(fname, sizeof fname, "f%04u_%s.bin", md.clip_frame, tr.role.c_str());
                }
                tr.file = fname;
                if (!atomic_write_file(dir / fname, packed.data(), packed.size(), write_err)) {
                    ok = false;
                    break;
                }
                if (tr.is_output) {
                    std::ostringstream lrs;
                    lrs << "{\"file\":\"" << json_escape(tr.file)
                        << "\",\"dxgi_format\":" << tr.resource_format
                        << ",\"footprint_format\":" << tr.footprint_format
                        << ",\"full_width\":" << tr.full_w
                        << ",\"full_height\":" << tr.full_h
                        << ",\"subrect_x\":" << tr.sub_x
                        << ",\"subrect_y\":" << tr.sub_y
                        << ",\"width\":" << tr.width
                        << ",\"height\":" << tr.height
                        << ",\"bpp\":" << tr.bpp
                        << ",\"bytes\":" << tr.bytes
                        << ",\"sha256\":\"" << tr.sha256 << "\"}";
                    live_ref_json = lrs.str();
                }
            }
        }

        std::vector<CanonTexEntry> ctex;
        ctex.reserve(final_tex.size());
        for (const auto& tr : final_tex) {
            ctex.push_back(CanonTexEntry{tr.role, tr.ngx_key, tr.presence, tr.resource_id, tr.resource_format,
                                         tr.footprint_format, tr.full_w, tr.full_h, tr.sub_x, tr.sub_y,
                                         tr.width, tr.height, tr.is_output, tr.sha256});
        }
        std::vector<CanonScalarEntry> csc;
        csc.reserve(md.scalars.size());
        for (const auto& sc : md.scalars) {
            csc.push_back(CanonScalarEntry{sc.key, sc.present, sc.has_float, sc.has_uint, sc.has_int, sc.f, sc.u, sc.i});
        }
        CanonMatrixEntry cw2v{md.world_to_view.present, md.world_to_view.matched_key, {}};
        CanonMatrixEntry cv2c{md.view_to_clip.present, md.view_to_clip.matched_key, {}};
        std::memcpy(cw2v.vals, md.world_to_view.vals, sizeof(cw2v.vals));
        std::memcpy(cv2c.vals, md.view_to_clip.vals, sizeof(cv2c.vals));
        const std::string canon_str = canonical_frame_input_string(
            md.clip_frame, md.render_w, md.render_h, md.output_w, md.output_h, md.reset_effective,
            std::move(ctex), std::move(csc), cw2v, cv2c);
        const std::string frame_input_sha = sha256_hex(canon_str.data(), canon_str.size());

        if (ok) {
            std::ostringstream js;
            js << "{\n"
               << "  \"format\": \"" << kRawNgxFormatTag << "\",\n"
               << "  \"clip_id\": " << md.clip_id << ",\n"
               << "  \"clip_frame\": " << md.clip_frame << ",\n"
               << "  \"engine_frame\": " << md.engine_frame << ",\n"
               << "  \"timestamp_qpc\": " << md.qpc << ",\n"
               << "  \"qpc_freq\": " << md.qpc_freq << ",\n"
               << "  \"render_width\": " << md.render_w << ",\n"
               << "  \"render_height\": " << md.render_h << ",\n"
               << "  \"output_width\": " << md.output_w << ",\n"
               << "  \"output_height\": " << md.output_h << ",\n"
               << "  \"reset_original_present\": " << (md.reset_original_present ? "true" : "false") << ",\n"
               << "  \"reset_original\": " << md.reset_original << ",\n"
               << "  \"reset_effective\": " << md.reset_effective << ",\n"
               << "  \"forced_f0_reset\": " << (md.forced_f0_reset ? "true" : "false") << ",\n"
               << "  \"fallback_barrier_used\": " << (md.fallback_barrier_used ? "true" : "false") << ",\n"
               << "  \"frame_input_sha256\": \"" << frame_input_sha << "\",\n"
               << "  \"live_ref\": " << live_ref_json << ",\n"
               << "  \"effective_otterrr\": " << (md.effective_meta_json.empty() ? "null" : md.effective_meta_json) << ",\n"
               << "  \"raw_params\": {";
            for (size_t i = 0; i < md.scalars.size(); ++i) {
                const auto& sc = md.scalars[i];
                if (i) js << ",";
                js << "\n    \"" << json_escape(sc.key) << "\": {\"present\": " << (sc.present ? "true" : "false");
                if (sc.has_float) {
                    js << ", \"f\": " << format_double_clean(sc.f) << ", \"f_bits\": \"" << float_bits_hex(sc.f) << "\"";
                }
                if (sc.has_uint) js << ", \"u\": " << sc.u;
                if (sc.has_int) js << ", \"i\": " << sc.i;
                js << "}";
            }
            js << "\n  },\n";
            auto emit_mat = [&](const char* field, const MatrixRead& mr, bool comma) {
                js << "  \"" << field << "\": {\"present\": " << (mr.present ? "true" : "false");
                if (mr.present) {
                    js << ", \"matched_key\": \"" << json_escape(mr.matched_key) << "\", \"values\": [";
                    for (int k = 0; k < 16; ++k) {
                        if (k) js << ", ";
                        js << format_double_clean(mr.vals[k]);
                    }
                    js << "], \"bits\": [";
                    for (int k = 0; k < 16; ++k) {
                        if (k) js << ", ";
                        js << "\"" << float_bits_hex(mr.vals[k]) << "\"";
                    }
                    js << "]";
                }
                js << "}" << (comma ? "," : "") << "\n";
            };
            emit_mat("world_to_view", md.world_to_view, true);
            emit_mat("view_to_clip", md.view_to_clip, true);
            js << "  \"textures\": [\n";
            for (size_t i = 0; i < final_tex.size(); ++i) {
                const auto& tr = final_tex[i];
                js << "    {\"role\": \"" << json_escape(tr.role)
                   << "\", \"ngx_key\": \"" << json_escape(tr.ngx_key)
                   << "\", \"presence\": \"" << tr.presence
                   << "\", \"resource_id\": " << tr.resource_id
                   << ", \"is_output\": " << (tr.is_output ? "true" : "false")
                   << ", \"resource_format\": " << tr.resource_format
                   << ", \"footprint_format\": " << tr.footprint_format
                   << ", \"plane_slice\": " << tr.plane_slice
                   << ", \"full_width\": " << tr.full_w
                   << ", \"full_height\": " << tr.full_h
                   << ", \"subrect_x\": " << tr.sub_x
                   << ", \"subrect_y\": " << tr.sub_y
                   << ", \"width\": " << tr.width
                   << ", \"height\": " << tr.height
                   << ", \"bpp\": " << tr.bpp
                   << ", \"packed_row_bytes\": " << (uint64_t(tr.width) * uint64_t(tr.bpp))
                   << ", \"bytes\": " << tr.bytes
                   << ", \"file\": " << (tr.file.empty() ? "null" : ("\"" + json_escape(tr.file) + "\""))
                   << ", \"sha256\": " << (tr.sha256.empty() ? "null" : ("\"" + tr.sha256 + "\""))
                   << "}" << (i + 1 < final_tex.size() ? "," : "") << "\n";
            }
            js << "  ]\n}\n";
            char jname[64];
            std::snprintf(jname, sizeof jname, "frame_%04u.json", md.clip_frame);
            ok = atomic_write_text(dir / jname, js.str(), write_err);
        }

        bool finish_beep = false;
        bool err_beep = false;
        bool beep_on = false;
        {
            std::lock_guard<std::mutex> lock(m);
            beep_on = cfg.beep_enabled;
            const bool is_active_clip = (md.clip_id == active_clip_id && md.clip_dir == active_clip_dir && !active_clip_dir.empty());
            if (!ok) {
                if (is_active_clip) {
                    clip_aborted = true;
                    abort_reason = write_err;
                    recording.store(false, std::memory_order_release);
                    write_session_status_locked(active_clip_dir, "incomplete: " + abort_reason);
                    active_clip_dir.clear();
                    err_beep = true;
                }
                emit_log("[raw_ngx] clip write failed at frame " + std::to_string(md.clip_frame) + ": " + write_err);
            } else if (!clip_aborted && is_active_clip) {
                active_frame_hashes[md.clip_frame] = frame_input_sha;
                if (active_frame_hashes.size() >= active_clip_frames) {
                    std::vector<std::string> ordered;
                    ordered.reserve(active_clip_frames);
                    for (uint32_t fi = 0; fi < active_clip_frames; ++fi) {
                        auto fit = active_frame_hashes.find(fi);
                        ordered.push_back(fit != active_frame_hashes.end() ? fit->second : "missing");
                    }
                    const std::string cstr = canonical_clip_string(active_session_sha256, ordered);
                    const std::string clip_sha = sha256_hex(cstr.data(), cstr.size());
                    const bool valid_complete = !session.missed_create;
                    const bool sess_ok = write_session_status_locked(
                        active_clip_dir,
                        valid_complete ? "complete" : "incomplete: missed CreateFeature",
                        clip_sha);
                    if (sess_ok && valid_complete) {
                        last_clip_dir = active_clip_dir;
                        emit_log("[raw_ngx] clip completed: " + active_clip_dir +
                                 " (" + std::to_string(active_frame_hashes.size()) + " frames, sha256=" + clip_sha.substr(0, 12) + ")");
                        finish_beep = true;
                    } else {
                        clip_aborted = true;
                        abort_reason = sess_ok ? "missed CreateFeature" : "failed to commit final session.json";
                        emit_log("[raw_ngx] clip failed to finalize: " + abort_reason);
                        err_beep = true;
                    }
                    active_clip_dir.clear();
                    active_owner_key = 0;
                    active_dev = nullptr;
                    recording.store(false, std::memory_order_release);
                }
            }
            s.meta = PendingFrameData{};
            release_slot_fence(s);
            s.cmd = nullptr;
            s.alloc = nullptr;
            s.rec_epoch = 0;
            s.slot_clip_id = 0;
            set_slot_state_locked(s, SlotState::Free);
            cv.notify_all();
        }
        if (beep_on) {
            if (finish_beep) beep_async(1320, 90, 1);
            else if (err_beep) beep_async(440, 70, 2);
        }
    }

    void writer_loop() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        for (;;) {
            int ready_idx = -1;
            {
                std::unique_lock<std::mutex> lock(m);
                sweep_quarantined_locked(false);
                if (stop_worker.load(std::memory_order_acquire)) {
                    // Never hang indefinitely on teardown waiting for an unretired GPU allocator.
                    for (uint32_t i = 0; i < kRawCapRing; ++i) {
                        if (ring[i].state == SlotState::PendingGpu) {
                            if (!alloc_is_retired(ring[i].alloc, ring[i].rec_epoch)) {
                                quarantine_slot_locked(ring[i]);
                            }
                        }
                    }
                    bool any_writing = false;
                    for (uint32_t i = 0; i < kRawCapRing; ++i) {
                        if (ring[i].state == SlotState::PendingGpu || ring[i].state == SlotState::Writing) {
                            any_writing = true;
                            break;
                        }
                    }
                    if (!any_writing) break;
                }
                const auto now = std::chrono::steady_clock::now();
                for (uint32_t i = 0; i < kRawCapRing; ++i) {
                    CapSlot& s = ring[i];
                    if (s.state != SlotState::PendingGpu) continue;
                    // Guard against device removal before touching mapped readback memory.
                    if (s.dev && s.dev->GetDeviceRemovedReason() != S_OK) {
                        if (s.slot_clip_id == active_clip_id && !active_clip_dir.empty()) {
                            clip_aborted = true;
                            abort_reason = "device removed";
                            recording.store(false, std::memory_order_release);
                            write_session_status_locked(active_clip_dir, "incomplete: device removed");
                            active_clip_dir.clear();
                            active_owner_key = 0;
                            active_dev = nullptr;
                        }
                        quarantine_slot_locked(s);
                        continue;
                    }
                    const bool retired = fence_completed(s.fence, s.fence_val) || alloc_is_retired(s.alloc, s.rec_epoch);
                    if (retired && s.map) {
                        MemoryBarrier();
                        const uint32_t seen = *reinterpret_cast<const volatile uint32_t*>(s.map);
                        if (seen == s.expected_sentinel) {
                            set_slot_state_locked(s, SlotState::Writing);
                            ready_idx = int(i);
                            break;
                        } else {
                            // Command list was dropped or allocator reset without executing this capture.
                            if (s.slot_clip_id == active_clip_id && !active_clip_dir.empty()) {
                                clip_aborted = true;
                                abort_reason = "capture sentinel missing after allocator retirement (dropped list)";
                                recording.store(false, std::memory_order_release);
                                write_session_status_locked(active_clip_dir, "incomplete: " + abort_reason);
                                active_clip_dir.clear();
                                active_owner_key = 0;
                                active_dev = nullptr;
                            }
                            emit_log("[raw_ngx] capture sentinel missing after allocator retirement (dropped list)");
                            s.meta = PendingFrameData{};
                            release_slot_fence(s);
                            s.cmd = nullptr;
                            s.alloc = nullptr;
                            s.rec_epoch = 0;
                            s.slot_clip_id = 0;
                            set_slot_state_locked(s, SlotState::Free);
                            cv.notify_all();
                        }
                    } else {
                        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - s.submitted_at).count();
                        if (elapsed_ms >= int64_t(cfg.wait_timeout_ms)) {
                            const uint32_t timed_clip = s.slot_clip_id;
                            if (timed_clip == active_clip_id && !active_clip_dir.empty()) {
                                clip_aborted = true;
                                abort_reason = "pending frame retirement timeout (" + std::to_string(cfg.wait_timeout_ms) + " ms)";
                                recording.store(false, std::memory_order_release);
                                write_session_status_locked(active_clip_dir, "incomplete: " + abort_reason);
                                active_clip_dir.clear();
                                active_owner_key = 0;
                                active_dev = nullptr;
                            }
                            for (uint32_t j = 0; j < kRawCapRing; ++j) {
                                if (ring[j].state == SlotState::PendingGpu && ring[j].slot_clip_id == timed_clip) {
                                    quarantine_slot_locked(ring[j]);
                                }
                            }
                            emit_log("[raw_ngx] pending frame retirement timeout; quarantined slot(s)");
                            cv.notify_all();
                        }
                    }
                }
                if (ready_idx < 0) {
                    cv.wait_for(lock, std::chrono::milliseconds(5));
                    continue;
                }
            }
            if (ready_idx >= 0) {
                write_slot_to_disk(ring[ready_idx]);
            }
        }
    }

    void ensure_writer_locked() {
        if (!writer_started) {
            stop_worker.store(false, std::memory_order_release);
            writer = std::thread([this] { writer_loop(); });
            writer_started = true;
        }
    }

    bool poll_hotkey_edge_locked() {
        if (!cfg.enabled || !cfg.poll_hotkey || parsed_hk.vks.empty()) return false;
        bool all_down = true;
        for (uint8_t vk : parsed_hk.vks) {
            if ((GetAsyncKeyState(int(vk)) & 0x8000) == 0) {
                all_down = false;
                break;
            }
        }
        const bool triggered = all_down && !prev_hotkey_down;
        prev_hotkey_down = all_down;
        return triggered;
    }

    void emit_barrier_transition(ID3D12GraphicsCommandList* cmd, ID3D12Resource* res,
                                 const openrr::pe::ResolvedBarrierState& prior, bool is_output, bool to_copy) {
        openrr::pe::CaptureBarrierScope scope;
        if (prior.known && prior.enhanced) {
            ID3D12GraphicsCommandList7* cl7 = nullptr;
            if (SUCCEEDED(cmd->QueryInterface(IID_PPV_ARGS(&cl7))) && cl7) {
                D3D12_TEXTURE_BARRIER tb{};
                tb.SyncBefore = to_copy ? prior.sync : D3D12_BARRIER_SYNC_COPY;
                tb.SyncAfter = to_copy ? D3D12_BARRIER_SYNC_COPY : prior.sync;
                tb.AccessBefore = to_copy ? prior.access : D3D12_BARRIER_ACCESS_COPY_SOURCE;
                tb.AccessAfter = to_copy ? D3D12_BARRIER_ACCESS_COPY_SOURCE : prior.access;
                tb.LayoutBefore = to_copy ? prior.layout : D3D12_BARRIER_LAYOUT_COPY_SOURCE;
                tb.LayoutAfter = to_copy ? D3D12_BARRIER_LAYOUT_COPY_SOURCE : prior.layout;
                tb.pResource = res;
                tb.Subresources = D3D12_BARRIER_SUBRESOURCE_RANGE{0u, 1u, 0u, 1u, 0u, 1u};
                D3D12_BARRIER_GROUP g{};
                g.Type = D3D12_BARRIER_TYPE_TEXTURE;
                g.NumBarriers = 1;
                g.pTextureBarriers = &tb;
                cl7->Barrier(1, &g);
                cl7->Release();
                return;
            }
        }
        const D3D12_RESOURCE_STATES fallback_state = is_output
                                                       ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                                                       : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        const D3D12_RESOURCE_STATES host_state = (prior.known && !prior.enhanced) ? prior.legacy_state : fallback_state;
        if (host_state == D3D12_RESOURCE_STATE_COPY_SOURCE) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.Subresource = 0u;
        b.Transition.StateBefore = to_copy ? host_state : D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter = to_copy ? D3D12_RESOURCE_STATE_COPY_SOURCE : host_state;
        cmd->ResourceBarrier(1, &b);
    }

    bool start_clip_locked(const NVSDK_NGX_Parameter& params, ID3D12Device* d) {
        const std::string base = resolve_capture_dir(cfg.dir);
        if (base.empty()) {
            emit_log("[raw_ngx] cannot resolve capture directory");
            return false;
        }
        // Estimate full clip size conservatively + reserve (5 GiB default).
        uint64_t est_frame_bytes = 0;
        const auto& roles = known_texture_roles();
        for (const auto& rd : roles) {
            if (rd.is_output && cfg.ref_mode == 0) continue;
            ID3D12Resource* res = nullptr;
            bool was_present = false;
            if (get_d3d12_resource(params, rd.ngx_key, res, was_present) && res) {
                const auto desc = res->GetDesc();
                const uint32_t bpp = dxgi_plane0_bpp(desc.Format);
                if (bpp > 0 && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
                    est_frame_bytes += uint64_t(desc.Width) * uint64_t(desc.Height) * uint64_t(bpp);
                }
            }
        }
        const uint64_t ref_frames = (cfg.ref_mode == 2) ? uint64_t(cfg.frames)
                                  : (cfg.ref_mode == 1 ? std::min<uint64_t>(2, uint64_t(cfg.frames)) : 0);
        const uint64_t est_total = est_frame_bytes * uint64_t(cfg.frames) + ref_frames * 64ull * 1024ull * 1024ull;
        uint64_t free_bytes = 0;
        if (query_free_bytes(base, free_bytes) && free_bytes < est_total + cfg.min_free_bytes) {
            char msg[256];
            std::snprintf(msg, sizeof msg,
                          "[raw_ngx] rejected capture: free=%llu MiB < est(%llu MiB) + reserve(%llu MiB)",
                          static_cast<unsigned long long>(free_bytes >> 20),
                          static_cast<unsigned long long>(est_total >> 20),
                          static_cast<unsigned long long>(cfg.min_free_bytes >> 20));
            emit_log(msg);
            if (cfg.beep_enabled) beep_async(440, 70, 2);
            return false;
        }
        uint32_t clip_id = 0;
        std::string clip_dir;
        if (!reserve_exclusive_raw_clip_dir(base, next_clip_id, clip_id, clip_dir)) {
            emit_log("[raw_ngx] failed to reserve exclusive clip directory under " + base);
            if (cfg.beep_enabled) beep_async(440, 70, 2);
            return false;
        }
        if (session.adapter_json.empty() && d) session.adapter_json = format_adapter_info_json(d);
        if (session.game_exe.empty()) session.game_exe = exe_name_u8();
        active_clip_id = clip_id;
        active_clip_frame = 0;
        active_clip_frames = uint32_t(std::clamp(cfg.frames, int(kRawCapMinFrames), int(kRawCapMaxFrames)));
        active_clip_ref = std::clamp(cfg.ref_mode, 0, 2);
        active_force_reset = cfg.force_reset_f0;
        forced_f0_reset_applied = false;
        active_clip_dir = clip_dir;
        active_frame_hashes.clear();
        clip_aborted = false;
        abort_reason.clear();
        fallback_barrier_warned = false;

        std::vector<CanonScalarEntry> ccs, cph;
        for (const auto& s : session.create_scalars) {
            ccs.push_back(CanonScalarEntry{s.key, s.present, s.has_float, s.has_uint, s.has_int, s.f, s.u, s.i});
        }
        for (const auto& s : session.preset_hints) {
            cph.push_back(CanonScalarEntry{s.key, s.present, s.has_float, s.has_uint, s.has_int, s.f, s.u, s.i});
        }
        const std::string sstr = canonical_session_string(
            session.width, session.height, session.out_width, session.out_height,
            session.create_flags, std::move(ccs), std::move(cph));
        active_session_sha256 = sha256_hex(sstr.data(), sstr.size());

        write_session_status_locked(active_clip_dir, "recording");
        ensure_writer_locked();
        recording.store(true, std::memory_order_release);
        emit_log("[raw_ngx] recording started: " + active_clip_dir + " (" + std::to_string(active_clip_frames) +
                 "f, ref=" + std::to_string(active_clip_ref) + (active_force_reset ? ", forceReset=1" : "") + ")");
        if (cfg.beep_enabled) beep_async(880, 90, 1);
        return true;
    }

    ~Impl() {
        stop_worker.store(true, std::memory_order_release);
        cv.notify_all();
        if (writer.joinable()) writer.join();
        if (sentinel_upload) {
            if (sentinel_map) sentinel_upload->Unmap(0, nullptr);
            sentinel_upload->Release();
            sentinel_upload = nullptr;
            sentinel_map = nullptr;
        }
        for (auto& s : ring) {
            release_slot_fence(s);
            if (s.rb) {
                if (s.map) s.rb->Unmap(0, nullptr);
                s.rb->Release();
                s.rb = nullptr;
                s.map = nullptr;
            }
        }
        sweep_quarantined_locked(true);
        if (cap_fence) {
            cap_fence->Release();
            cap_fence = nullptr;
            cap_fence_dev = nullptr;
        }
    }
};

RawNgxCapturer::RawNgxCapturer() : impl_(new Impl()) {}
RawNgxCapturer::~RawNgxCapturer() { delete impl_; impl_ = nullptr; }

void RawNgxCapturer::set_log_cb(LogCb cb) {
    impl_->log_cb.store(cb, std::memory_order_release);
}

void RawNgxCapturer::configure(const RawCaptureConfig& cfg) {
    std::lock_guard<std::mutex> lock(impl_->m);
    impl_->cfg = cfg;
    impl_->cfg.frames = std::clamp(cfg.frames, int(kRawCapMinFrames), int(kRawCapMaxFrames));
    impl_->cfg.ref_mode = std::clamp(cfg.ref_mode, 0, 2);
    impl_->parsed_hk = parse_hotkey(cfg.hotkey);
    impl_->enabled.store(cfg.enabled, std::memory_order_release);
    impl_->unsupported_warned = false;
    if (!cfg.enabled) {
        impl_->clip_requested = false;
        impl_->prev_hotkey_down = false;
    }
}

bool RawNgxCapturer::is_enabled() const noexcept {
    return impl_->enabled.load(std::memory_order_acquire);
}

bool RawNgxCapturer::is_busy() const noexcept {
    return impl_->recording.load(std::memory_order_acquire);
}

void RawNgxCapturer::note_list_reset(ID3D12GraphicsCommandList* cl, ID3D12CommandAllocator* alloc) {
    impl_->barriers.note_reset(cl);
    if (!cl) return;
    std::lock_guard<std::mutex> lock(impl_->alloc_m);
    impl_->list_to_alloc[cl] = alloc;
    if (alloc) {
        auto it = impl_->alloc_epochs.find(alloc);
        if (it == impl_->alloc_epochs.end() || it->second.released || it->second.epoch == 0) {
            impl_->alloc_epochs[alloc] = AllocEpochEntry{impl_->next_epoch++, false};
        }
    }
}

void RawNgxCapturer::note_list_released(ID3D12GraphicsCommandList* cl) {
    impl_->barriers.note_release(cl);
    if (!cl) return;
    std::lock_guard<std::mutex> lock(impl_->alloc_m);
    impl_->list_to_alloc.erase(cl);
}

void RawNgxCapturer::note_allocator_reset(ID3D12CommandAllocator* alloc) {
    if (!alloc) return;
    std::lock_guard<std::mutex> lock(impl_->alloc_m);
    impl_->alloc_epochs[alloc] = AllocEpochEntry{impl_->next_epoch++, false};
    impl_->cv.notify_all();
}

void RawNgxCapturer::note_allocator_released(ID3D12CommandAllocator* alloc) {
    if (!alloc) return;
    std::lock_guard<std::mutex> lock(impl_->alloc_m);
    auto& e = impl_->alloc_epochs[alloc];
    e.epoch = impl_->next_epoch++;
    e.released = true;
    impl_->cv.notify_all();
}

bool RawNgxCapturer::has_pending_gpu() const noexcept {
    return impl_->pending_gpu_count.load(std::memory_order_acquire) != 0;
}

void RawNgxCapturer::note_command_lists_executed(ID3D12CommandQueue* queue, uint32_t num_lists,
                                                 ID3D12CommandList* const* lists) {
    if (!queue || num_lists == 0 || !lists) return;
    if (impl_->pending_gpu_count.load(std::memory_order_acquire) == 0) return;
    if (queue->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT) return;

    struct MatchedSlot {
        uint32_t idx;
        uint32_t clip_id;
        uint32_t generation;
    };
    std::array<MatchedSlot, kRawCapRing> matched{};
    size_t matched_n = 0;
    ID3D12Fence* sig_fence = nullptr;
    uint64_t sig_val = 0;

    {
        std::lock_guard<std::mutex> lock(impl_->m);
        ID3D12Device* match_dev = nullptr;
        for (uint32_t i = 0; i < kRawCapRing; ++i) {
            const CapSlot& s = impl_->ring[i];
            if (s.state != SlotState::PendingGpu || !s.cmd || s.fence_val != 0) continue;
            for (uint32_t k = 0; k < num_lists; ++k) {
                if (static_cast<void*>(s.cmd) == static_cast<void*>(lists[k])) {
                    if (!match_dev) match_dev = s.dev;
                    if (s.dev == match_dev && matched_n < kRawCapRing) {
                        matched[matched_n++] = MatchedSlot{i, s.slot_clip_id, s.generation};
                    }
                    break;
                }
            }
        }
        if (matched_n == 0 || !match_dev) return;
        ID3D12Fence* f = impl_->ensure_fence_locked(match_dev);
        if (!f) return;
        f->AddRef();
        sig_fence = f;
        sig_val = ++impl_->next_fence_val;
    }

    const HRESULT hr = queue->Signal(sig_fence, sig_val);
    if (SUCCEEDED(hr)) {
        std::lock_guard<std::mutex> lock(impl_->m);
        for (size_t m = 0; m < matched_n; ++m) {
            CapSlot& s = impl_->ring[matched[m].idx];
            if (s.state == SlotState::PendingGpu && s.slot_clip_id == matched[m].clip_id &&
                s.generation == matched[m].generation && s.fence_val == 0) {
                sig_fence->AddRef();
                s.fence = sig_fence;
                s.fence_val = sig_val;
            }
        }
        impl_->cv.notify_all();
    }
    sig_fence->Release();
}

void RawNgxCapturer::note_legacy_barrier(ID3D12GraphicsCommandList* cl, const D3D12_RESOURCE_BARRIER& b) {
    if (openrr::pe::CaptureBarrierScope::active()) return;
    impl_->barriers.note_legacy_barrier(cl, b);
}

void RawNgxCapturer::note_enhanced_barrier(ID3D12GraphicsCommandList* cl, const D3D12_TEXTURE_BARRIER& b) {
    if (openrr::pe::CaptureBarrierScope::active()) return;
    impl_->barriers.note_enhanced_barrier(cl, b);
}

bool RawNgxCapturer::request_clip(const std::string& reason) {
    std::lock_guard<std::mutex> lock(impl_->m);
    if (!impl_->cfg.enabled) return false;
    impl_->clip_requested = true;
    impl_->emit_log("[raw_ngx] clip requested (" + reason + ")");
    return true;
}

void RawNgxCapturer::notify_unsupported_path(const char* where) {
    std::lock_guard<std::mutex> lock(impl_->m);
    if (!impl_->cfg.enabled) return;
    if (impl_->poll_hotkey_edge_locked() || impl_->clip_requested || !impl_->unsupported_warned) {
        impl_->clip_requested = false;
        impl_->unsupported_warned = true;
        impl_->emit_log(std::string("[raw_ngx] unsupported capture path: ") + (where ? where : "unknown") +
                        " (raw_ngx v1 supports D3D12 Direct only)");
        if (impl_->cfg.beep_enabled) beep_async(440, 70, 2);
    }
}

void RawNgxCapturer::on_create_feature(ID3D12Device* dev, const NVSDK_NGX_Parameter& params,
                                       const char* recorder_label, const char* hooked_module_path,
                                       const char* hooked_module_version, bool missed_create,
                                       uint64_t owner_key) {
    SessionSnapshot snap{};
    snap.valid = true;
    snap.missed_create = missed_create;
    snap.recorder = recorder_label ? recorder_label : "unknown";
    snap.hooked_module_path = hooked_module_path ? hooked_module_path : "";
    snap.hooked_module_version = hooked_module_version ? hooked_module_version : "";
    snap.game_exe = exe_name_u8();
    snap.adapter_json = format_adapter_info_json(dev);

    bool present = false;
    snap.width = read_u32_param(params, NVSDK_NGX_Parameter_Width, present);
    snap.height = read_u32_param(params, NVSDK_NGX_Parameter_Height, present);
    snap.out_width = read_u32_param(params, NVSDK_NGX_Parameter_OutWidth, present);
    snap.out_height = read_u32_param(params, NVSDK_NGX_Parameter_OutHeight, present);
    snap.create_flags = read_u32_param(params, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, present);

    for (const char* k : known_create_scalar_params()) {
        CapturedScalar sc{};
        sc.key = k;
        unsigned int u = 0;
        int iv = 0;
        if (params.Get(k, &u) == NVSDK_NGX_Result_Success) { sc.present = true; sc.has_uint = true; sc.u = u; }
        if (params.Get(k, &iv) == NVSDK_NGX_Result_Success) { sc.present = true; sc.has_int = true; sc.i = iv; }
        snap.create_scalars.push_back(std::move(sc));
    }
    for (const char* k : known_create_preset_keys()) {
        CapturedScalar sc{};
        sc.key = k;
        unsigned int u = 0;
        if (params.Get(k, &u) == NVSDK_NGX_Result_Success) { sc.present = true; sc.has_uint = true; sc.u = u; }
        snap.preset_hints.push_back(std::move(sc));
    }

    std::lock_guard<std::mutex> lock(impl_->m);
    if (impl_->recording.load(std::memory_order_relaxed)) {
        // Ignore unrelated secondary feature creates while a locked owner clip is recording.
        if (owner_key != 0 && impl_->active_owner_key != 0 && owner_key != impl_->active_owner_key) {
            return;
        }
        impl_->clip_aborted = true;
        impl_->abort_reason = "feature recreated mid-clip";
        impl_->recording.store(false, std::memory_order_release);
        impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
        impl_->active_clip_dir.clear();
        impl_->active_owner_key = 0;
        impl_->active_dev = nullptr;
    }
    impl_->session = std::move(snap);
    impl_->session_owner_key = owner_key;
}

bool RawNgxCapturer::begin_evaluate(ID3D12GraphicsCommandList* cmd, const NVSDK_NGX_Parameter& params,
                                    ID3D12Device* dev, uint64_t engine_frame,
                                    const char* effective_meta_json, ActiveFrameToken& out_token,
                                    uint64_t owner_key) {
    out_token = ActiveFrameToken{};
    if (!impl_->enabled.load(std::memory_order_acquire)) return false;
    if (!cmd || !dev) return false;

    const auto [list_alloc, rec_epoch] = impl_->lookup_list_alloc(cmd);

    int slot_idx = -1;
    uint32_t clip_id = 0, clip_frame = 0, generation = 0;
    int clip_ref = 0;
    bool force_reset_f0 = false;
    bool full_res = false;
    std::string clip_dir;
    bool wait_timed_out = false;
    bool beep_on = false;

    {
        std::unique_lock<std::mutex> lock(impl_->m);
        if (!impl_->cfg.enabled) return false;
        beep_on = impl_->cfg.beep_enabled;
        impl_->sweep_quarantined_locked(false);

        if (!impl_->recording.load(std::memory_order_relaxed)) {
            // Check owner eligibility BEFORE polling hotkey so a secondary handle cannot swallow F9.
            if (owner_key != 0 && impl_->session_owner_key != 0 && owner_key != impl_->session_owner_key) {
                return false;
            }
            const bool hk_edge = impl_->poll_hotkey_edge_locked();
            if (!hk_edge && !impl_->clip_requested) return false;
            impl_->clip_requested = false;
            if (!impl_->session.valid) {
                impl_->emit_log("[raw_ngx] rejected capture: CreateFeature session metadata missing");
                if (beep_on) beep_async(440, 70, 2);
                return false;
            }
            if (!list_alloc || rec_epoch == 0) {
                impl_->emit_log("[raw_ngx] rejected capture: command list has no tracked allocator epoch");
                if (beep_on) beep_async(440, 70, 2);
                return false;
            }
            if (!impl_->ensure_sentinel_locked(dev)) {
                impl_->emit_log("[raw_ngx] failed to allocate sentinel buffer");
                return false;
            }
            if (!impl_->start_clip_locked(params, dev)) return false;
            impl_->active_owner_key = owner_key;
            impl_->active_dev = dev;
        } else {
            (void)impl_->poll_hotkey_edge_locked();
            impl_->clip_requested = false;
            if ((impl_->active_owner_key != 0 && owner_key != impl_->active_owner_key) ||
                (impl_->active_dev && impl_->active_dev != dev)) {
                return false;
            }
            if (!list_alloc || rec_epoch == 0) {
                impl_->clip_aborted = true;
                impl_->abort_reason = "missing allocator epoch mid-clip";
                impl_->recording.store(false, std::memory_order_release);
                impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
                impl_->active_clip_dir.clear();
                impl_->active_owner_key = 0;
                impl_->active_dev = nullptr;
                return false;
            }
        }

        if (impl_->active_clip_frame >= impl_->active_clip_frames) return false;
        const uint32_t expected_clip_id = impl_->active_clip_id;

        auto find_free = [&]() -> int {
            for (uint32_t step = 0; step < kRawCapRing; ++step) {
                const uint32_t cand = (impl_->ring_cursor + step) % kRawCapRing;
                if (impl_->ring[cand].state == SlotState::Free) return int(cand);
            }
            return -1;
        };
        slot_idx = find_free();
        if (slot_idx < 0) {
            const uint32_t wait_ms = impl_->cfg.wait_timeout_ms;
            impl_->cv.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] {
                slot_idx = find_free();
                return slot_idx >= 0 || !impl_->recording.load(std::memory_order_relaxed) ||
                       impl_->stop_worker.load(std::memory_order_relaxed);
            });
            // Re-validate active clip state after waking (writer timeout/shutdown may have aborted & freed slots).
            if (!impl_->recording.load(std::memory_order_relaxed) || impl_->clip_aborted ||
                impl_->active_clip_dir.empty() || impl_->active_clip_id != expected_clip_id ||
                (impl_->active_owner_key != 0 && owner_key != impl_->active_owner_key) ||
                (impl_->active_dev && impl_->active_dev != dev) ||
                impl_->active_clip_frame >= impl_->active_clip_frames) {
                return false;
            }
            if (slot_idx < 0) slot_idx = find_free();
            if (slot_idx < 0 && impl_->recording.load(std::memory_order_relaxed)) {
                wait_timed_out = true;
                const uint32_t timed_clip = impl_->active_clip_id;
                impl_->clip_aborted = true;
                impl_->abort_reason = "writer slot wait timeout (" + std::to_string(wait_ms) + " ms)";
                impl_->recording.store(false, std::memory_order_release);
                impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
                impl_->active_clip_dir.clear();
                impl_->active_owner_key = 0;
                impl_->active_dev = nullptr;
                for (uint32_t j = 0; j < kRawCapRing; ++j) {
                    if (impl_->ring[j].state == SlotState::PendingGpu && impl_->ring[j].slot_clip_id == timed_clip) {
                        impl_->quarantine_slot_locked(impl_->ring[j]);
                    }
                }
            }
        }
        if (slot_idx < 0) {
            if (wait_timed_out) {
                impl_->emit_log("[raw_ngx] aborted: " + impl_->abort_reason);
                if (beep_on) beep_async(440, 70, 2);
            }
            return false;
        }
        CapSlot& s = impl_->ring[slot_idx];
        impl_->release_slot_fence(s);
        impl_->set_slot_state_locked(s, SlotState::Recording);
        s.dev = dev;
        s.dev_gen = impl_->dev_gen;
        s.cmd = cmd;
        s.alloc = list_alloc;
        s.rec_epoch = rec_epoch;
        s.slot_clip_id = impl_->active_clip_id;
        generation = impl_->next_gen++;
        s.generation = generation;
        s.expected_sentinel = kSentinelMagicBase + (generation & (kSentinelCount - 1u));
        impl_->ring_cursor = uint32_t(slot_idx + 1) % kRawCapRing;

        clip_id = impl_->active_clip_id;
        clip_frame = impl_->active_clip_frame;
        clip_ref = impl_->active_clip_ref;
        clip_dir = impl_->active_clip_dir;
        full_res = impl_->cfg.full_resource;
        force_reset_f0 = (clip_frame == 0u && impl_->active_force_reset);
        if (force_reset_f0) impl_->forced_f0_reset_applied = true;
    }

    auto release_unused_slot = [&](const char* why) {
        std::lock_guard<std::mutex> lock(impl_->m);
        CapSlot& s = impl_->ring[slot_idx];
        s.meta = PendingFrameData{};
        impl_->release_slot_fence(s);
        s.cmd = nullptr;
        s.alloc = nullptr;
        s.rec_epoch = 0;
        impl_->set_slot_state_locked(s, SlotState::Free);
        impl_->clip_aborted = true;
        impl_->abort_reason = why ? why : "begin_evaluate aborted";
        impl_->recording.store(false, std::memory_order_release);
        impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
        impl_->active_clip_dir.clear();
        impl_->cv.notify_all();
        impl_->emit_log("[raw_ngx] aborted frame " + std::to_string(clip_frame) + ": " + impl_->abort_reason);
        if (beep_on) beep_async(440, 70, 2);
    };

    // Inspect raw NGX parameters and build texture copy plan.
    PendingFrameData md{};
    md.clip_dir = clip_dir;
    md.clip_id = clip_id;
    md.clip_frame = clip_frame;
    md.engine_frame = engine_frame;
    LARGE_INTEGER qpc{}, qfreq{};
    QueryPerformanceCounter(&qpc);
    QueryPerformanceFrequency(&qfreq);
    md.qpc = qpc.QuadPart;
    md.qpc_freq = qfreq.QuadPart;
    md.effective_meta_json = effective_meta_json ? effective_meta_json : "";

    {
        std::lock_guard<std::mutex> lock(impl_->m);
        md.clip_frames = impl_->active_clip_frames;
        md.output_w = impl_->session.out_width;
        md.output_h = impl_->session.out_height;
        md.render_w = impl_->session.width;
        md.render_h = impl_->session.height;
    }

    bool p_ok = false;
    const uint32_t sub_dim_w = read_u32_param(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, p_ok);
    if (p_ok && sub_dim_w > 0) md.render_w = sub_dim_w;
    const uint32_t sub_dim_h = read_u32_param(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, p_ok);
    if (p_ok && sub_dim_h > 0) md.render_h = sub_dim_h;

    for (const auto& sd : known_eval_scalar_params()) {
        CapturedScalar sc{};
        sc.key = sd.ngx_key;
        if (sd.want_float) {
            float fv = 0.0f;
            if (params.Get(sd.ngx_key, &fv) == NVSDK_NGX_Result_Success) { sc.present = true; sc.has_float = true; sc.f = fv; }
        }
        if (sd.want_uint) {
            unsigned int uv = 0;
            if (params.Get(sd.ngx_key, &uv) == NVSDK_NGX_Result_Success) { sc.present = true; sc.has_uint = true; sc.u = uv; }
        }
        if (sd.want_int) {
            int iv = 0;
            if (params.Get(sd.ngx_key, &iv) == NVSDK_NGX_Result_Success) { sc.present = true; sc.has_int = true; sc.i = iv; }
        }
        if (std::strcmp(sd.ngx_key, NVSDK_NGX_Parameter_Reset) == 0) {
            md.reset_original_present = sc.present;
            md.reset_original = sc.has_uint ? sc.u : (sc.has_int ? uint32_t(sc.i) : 0u);
        }
        md.scalars.push_back(std::move(sc));
    }
    md.forced_f0_reset = force_reset_f0;
    md.reset_effective = force_reset_f0 ? 1u : md.reset_original;
    md.world_to_view = read_matrix_param(params, NVSDK_NGX_Parameter_DLSS_WORLD_TO_VIEW_MATRIX, "Camera.WorldToView", "WorldToView");
    md.view_to_clip = read_matrix_param(params, NVSDK_NGX_Parameter_DLSS_VIEW_TO_CLIP_MATRIX, "Camera.ViewToClip", "ViewToClip");

    const bool is_first = (clip_frame == 0u);
    const bool is_last = (clip_frame + 1u >= md.clip_frames);
    const bool want_output_pixels = (clip_ref == 2) || (clip_ref == 1 && (is_first || is_last));
    md.output_ref_copied = want_output_pixels;

    uint32_t color_sub_x = 0, color_sub_y = 0, mv_sub_x = 0, mv_sub_y = 0;
    {
        bool okx = false, oky = false;
        color_sub_x = read_u32_param(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, okx);
        color_sub_y = read_u32_param(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, oky);
        mv_sub_x = read_u32_param(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X, okx);
        mv_sub_y = read_u32_param(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, oky);
    }

    std::unordered_map<ID3D12Resource*, int> res_to_id;
    std::vector<BarrierResourceEntry> raw_barrier_list;
    struct CopyPlan {
        size_t tex_index = 0;
        ID3D12Resource* res = nullptr;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        bool use_box = false;
        D3D12_BOX box{};
    };
    std::vector<CopyPlan> input_copies;
    CopyPlan output_copy{};
    bool has_output_copy = false;
    uint64_t need_bytes = kPlacementOffset; // [0..3] sentinel, [512..] aligned footprints

    for (const auto& rd : known_texture_roles()) {
        CapturedTexRecord tr{};
        tr.role = rd.role;
        tr.ngx_key = rd.ngx_key;
        tr.is_output = rd.is_output;

        ID3D12Resource* res = nullptr;
        bool key_present = false;
        get_d3d12_resource(params, rd.ngx_key, res, key_present);
        if (!key_present) {
            tr.presence = "missing";
            md.textures.push_back(std::move(tr));
            continue;
        }
        if (!res) {
            tr.presence = "null";
            md.textures.push_back(std::move(tr));
            continue;
        }
        tr.presence = "present";
        const auto [it_id, inserted] = res_to_id.emplace(res, int(res_to_id.size()));
        tr.resource_id = it_id->second;

        D3D12_RESOURCE_DESC desc = res->GetDesc();
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count > 1) {
            release_unused_slot("unsupported resource dimension or MSAA texture");
            return false;
        }
        tr.resource_format = uint32_t(desc.Format);
        tr.footprint_format = uint32_t(desc.Format);
        tr.plane_slice = 0;
        tr.full_w = uint32_t(desc.Width);
        tr.full_h = uint32_t(desc.Height);
        tr.bpp = dxgi_plane0_bpp(desc.Format);
        if (tr.bpp == 0) {
            release_unused_slot("unsupported DXGI_FORMAT for raw capture");
            return false;
        }

        uint32_t sx = 0, sy = 0;
        if (rd.subrect_x_key) {
            bool ok = false;
            const uint32_t v = read_u32_param(params, rd.subrect_x_key, ok);
            if (ok) sx = v;
            else if (rd.inherit_color_subrect) sx = color_sub_x;
            else if (rd.inherit_motion_subrect) sx = mv_sub_x;
        } else if (rd.inherit_color_subrect) sx = color_sub_x;
        else if (rd.inherit_motion_subrect) sx = mv_sub_x;

        if (rd.subrect_y_key) {
            bool ok = false;
            const uint32_t v = read_u32_param(params, rd.subrect_y_key, ok);
            if (ok) sy = v;
            else if (rd.inherit_color_subrect) sy = color_sub_y;
            else if (rd.inherit_motion_subrect) sy = mv_sub_y;
        } else if (rd.inherit_color_subrect) sy = color_sub_y;
        else if (rd.inherit_motion_subrect) sy = mv_sub_y;

        if (sx >= tr.full_w) sx = 0;
        if (sy >= tr.full_h) sy = 0;

        uint32_t rw = tr.full_w - sx;
        uint32_t rh = tr.full_h - sy;
        if (!full_res) {
            if (rd.is_output) {
                if (md.output_w > 0 && md.output_w <= rw) rw = md.output_w;
                if (md.output_h > 0 && md.output_h <= rh) rh = md.output_h;
            } else if (std::strcmp(rd.role, "exposure") == 0 && tr.full_w == 1 && tr.full_h == 1) {
                rw = 1;
                rh = 1;
            } else if (md.render_w > 0 && md.render_h > 0 && md.render_w <= tr.full_w && md.render_h <= tr.full_h &&
                       !(std::strcmp(rd.role, "motion") == 0 && tr.full_w == md.output_w && tr.full_h == md.output_h)) {
                rw = std::min(rw, md.render_w);
                rh = std::min(rh, md.render_h);
            }
        }
        tr.sub_x = full_res ? 0u : sx;
        tr.sub_y = full_res ? 0u : sy;
        tr.width = full_res ? tr.full_w : rw;
        tr.height = full_res ? tr.full_h : rh;

        const bool want_copy = !rd.is_output || want_output_pixels;
        if (want_copy) {
            const bool is_ds = is_depth_stencil_format(desc.Format);
            const bool is_bc = is_block_compressed_format(desc.Format);
            const bool sub_smaller = (tr.sub_x != 0 || tr.sub_y != 0 || tr.width != tr.full_w || tr.height != tr.full_h);
            const bool use_box = (!is_ds && !is_bc && !full_res && sub_smaller);
            tr.copy_w = use_box ? tr.width : tr.full_w;
            tr.copy_h = use_box ? tr.height : tr.full_h;
            tr.copy_used_box = use_box;
            tr.has_pixels = true;

            // Query D3D12 with the ORIGINAL resource Format so planar depth-stencil formats (D24S8/D32S8)
            // return hardware-exact plane 0 footprint format and row sizes (matches runtime/src/runtime.cpp).
            D3D12_RESOURCE_DESC fp_desc = desc;
            fp_desc.Alignment = 0;   // D3D12 rejects USE_TIGHT_ALIGNMENT with non-zero Alignment
            fp_desc.Width = tr.copy_w;
            fp_desc.Height = tr.copy_h;
            fp_desc.MipLevels = 1;
            fp_desc.DepthOrArraySize = 1;

            need_bytes = align_up(need_bytes, kPlacementOffset);
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            UINT num_rows = 0;
            UINT64 row_bytes = 0, total_bytes = 0;
            dev->GetCopyableFootprints(&fp_desc, 0, 1, need_bytes, &fp, &num_rows, &row_bytes, &total_bytes);
            if (total_bytes == 0 || total_bytes == UINT64_MAX || row_bytes == 0 || num_rows == 0) {
                release_unused_slot("GetCopyableFootprints failed");
                return false;
            }
            tr.footprint_format = uint32_t(fp.Footprint.Format);
            if (!is_bc && tr.copy_w > 0 && (row_bytes % tr.copy_w) == 0) {
                tr.bpp = uint32_t(row_bytes / tr.copy_w);
            } else {
                tr.bpp = dxgi_plane0_bpp(fp.Footprint.Format);
            }
            if (tr.bpp == 0) {
                release_unused_slot("GetCopyableFootprints returned unsupported plane0 format");
                return false;
            }
            tr.rb_offset = fp.Offset;
            tr.row_pitch = fp.Footprint.RowPitch;
            tr.row_bytes = row_bytes;
            need_bytes = align_up(need_bytes + total_bytes, kPlacementOffset);

            CopyPlan cp{};
            cp.tex_index = md.textures.size();
            cp.res = res;
            cp.fp = fp;
            cp.use_box = use_box;
            if (use_box) {
                cp.box = D3D12_BOX{tr.sub_x, tr.sub_y, 0u, tr.sub_x + tr.width, tr.sub_y + tr.height, 1u};
            }
            if (rd.is_output) {
                output_copy = cp;
                has_output_copy = true;
            } else {
                input_copies.push_back(cp);
                raw_barrier_list.push_back({res, false});
            }
        }
        md.textures.push_back(std::move(tr));
    }

    // Allocate/grow readback buffer on this slot (quarantine old buffer if it was ever used or device changed).
    {
        std::lock_guard<std::mutex> lock(impl_->m);
        CapSlot& s = impl_->ring[slot_idx];
        if (!s.rb || s.rb_size < need_bytes || s.rb_dev != dev) {
            if (s.rb) {
                impl_->quarantined.push_back(QuarantinedBuffer{s.rb, s.map, s.alloc, s.rec_epoch, s.fence, s.fence_val, s.rb_dev_gen, false});
                s.rb = nullptr;
                s.fence = nullptr;
                s.fence_val = 0;
                s.rb_dev = nullptr;
                s.rb_dev_gen = 0;
                s.map = nullptr;
                s.rb_size = 0;
            }
            const uint64_t alloc_sz = align_up(need_bytes, 65536ull);
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC rd{};
            rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rd.Width = alloc_sz;
            rd.Height = 1;
            rd.DepthOrArraySize = 1;
            rd.MipLevels = 1;
            rd.Format = DXGI_FORMAT_UNKNOWN;
            rd.SampleDesc = {1, 0};
            rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            ID3D12Resource* new_rb = nullptr;
            if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&new_rb))) || !new_rb) {
                impl_->release_slot_fence(s);
                s.cmd = nullptr;
                impl_->set_slot_state_locked(s, SlotState::Free);
                impl_->clip_aborted = true;
                impl_->abort_reason = "readback buffer allocation failed";
                impl_->recording.store(false, std::memory_order_release);
                impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
                impl_->active_clip_dir.clear();
                impl_->active_owner_key = 0;
                impl_->active_dev = nullptr;
                return false;
            }
            void* mapped = nullptr;
            if (FAILED(new_rb->Map(0, nullptr, &mapped)) || !mapped) {
                new_rb->Release();
                impl_->release_slot_fence(s);
                s.cmd = nullptr;
                impl_->set_slot_state_locked(s, SlotState::Free);
                impl_->clip_aborted = true;
                impl_->abort_reason = "readback buffer Map failed";
                impl_->recording.store(false, std::memory_order_release);
                impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
                impl_->active_clip_dir.clear();
                impl_->active_owner_key = 0;
                impl_->active_dev = nullptr;
                return false;
            }
            s.rb = new_rb;
            s.rb_dev = dev;
            s.rb_dev_gen = impl_->dev_gen;
            s.rb_size = alloc_sz;
            s.map = static_cast<uint8_t*>(mapped);
        }
        *reinterpret_cast<volatile uint32_t*>(s.map) = 0u;
    }

    // Deduplicate input resources and verify none sit in an unresolved split barrier.
    const auto dedup_inputs = dedup_barrier_resources(raw_barrier_list);
    std::vector<openrr::pe::ResolvedBarrierState> prior_states(dedup_inputs.size());
    bool used_fallback = false;
    for (size_t i = 0; i < dedup_inputs.size(); ++i) {
        prior_states[i] = impl_->barriers.lookup(cmd, dedup_inputs[i].resource, 0);
        if (prior_states[i].known && prior_states[i].split_pending) {
            release_unused_slot("input resource in unresolved split barrier (BEGIN_ONLY)");
            return false;
        }
        if (!prior_states[i].known) used_fallback = true;
    }
    md.fallback_barrier_used = used_fallback;
    if (used_fallback) {
        std::lock_guard<std::mutex> lock(impl_->m);
        if (!impl_->fallback_barrier_warned) {
            impl_->fallback_barrier_warned = true;
            impl_->emit_log("[raw_ngx] note: one or more input resources had no observed barrier on this command list; using NGX NON_PIXEL_SHADER_RESOURCE fallback");
        }
    }

    ID3D12Resource* slot_rb = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->m);
        slot_rb = impl_->ring[slot_idx].rb;
    }

    for (size_t i = 0; i < dedup_inputs.size(); ++i) {
        impl_->emit_barrier_transition(cmd, dedup_inputs[i].resource, prior_states[i], false, true);
    }
    for (const auto& cp : input_copies) {
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = slot_rb;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = cp.fp;
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = cp.res;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;
        cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, cp.use_box ? &cp.box : nullptr);
    }
    for (size_t i = 0; i < dedup_inputs.size(); ++i) {
        impl_->emit_barrier_transition(cmd, dedup_inputs[i].resource, prior_states[i], false, false);
    }

    {
        std::lock_guard<std::mutex> lock(impl_->m);
        impl_->ring[slot_idx].meta = std::move(md);
    }

    out_token.active = true;
    out_token.force_reset_f0 = force_reset_f0;
    out_token.slot_index = slot_idx;
    out_token.clip_id = clip_id;
    out_token.clip_frame = clip_frame;
    out_token.generation = generation;
    out_token.want_output_pixels = has_output_copy;
    out_token.cmd = cmd;
    if (has_output_copy) {
        out_token.output_res = output_copy.res;
        out_token.output_fp = output_copy.fp;
        out_token.output_box = output_copy.box;
        out_token.output_use_box = output_copy.use_box;
    }
    return true;
}

void RawNgxCapturer::end_evaluate(ID3D12GraphicsCommandList* cmd, const NVSDK_NGX_Parameter& /*params*/,
                                  ActiveFrameToken& token, bool eval_accepted, const char* abort_reason) {
    if (!token.active || token.slot_index < 0 || !cmd) return;
    token.active = false;

    ID3D12Resource* slot_rb = nullptr;
    ID3D12Resource* sent_buf = nullptr;
    uint32_t sent_index = 0;
    {
        std::lock_guard<std::mutex> lock(impl_->m);
        if (token.slot_index < int(kRawCapRing)) {
            CapSlot& s = impl_->ring[token.slot_index];
            slot_rb = s.rb;
            sent_buf = impl_->sentinel_upload;
            sent_index = s.generation & (kSentinelCount - 1u);
        }
    }

    const char* eff_abort = abort_reason;
    if (eval_accepted && token.want_output_pixels) {
        // Re-query Output barrier AFTER Evaluate has executed (not pre-Evaluate).
        const auto out_prior = impl_->barriers.lookup(cmd, token.output_res, 0);
        if (!token.output_res || !slot_rb || (out_prior.known && out_prior.split_pending)) {
            eval_accepted = false;
            eff_abort = (!token.output_res || !slot_rb)
                            ? "output resource unavailable for reference capture"
                            : "output resource in unresolved split barrier after Evaluate";
        } else {
            impl_->emit_barrier_transition(cmd, token.output_res, out_prior, true, true);
            D3D12_TEXTURE_COPY_LOCATION dst{};
            dst.pResource = slot_rb;
            dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst.PlacedFootprint = token.output_fp;
            D3D12_TEXTURE_COPY_LOCATION src{};
            src.pResource = token.output_res;
            src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            src.SubresourceIndex = 0;
            cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, token.output_use_box ? &token.output_box : nullptr);
            impl_->emit_barrier_transition(cmd, token.output_res, out_prior, true, false);
        }
    }

    // ALWAYS write the generation sentinel as the final GPU command so retirement proof stays valid.
    if (slot_rb && sent_buf) {
        cmd->CopyBufferRegion(slot_rb, 0, sent_buf, uint64_t(sent_index) * sizeof(uint32_t), sizeof(uint32_t));
        token.sentinel_written = true;
    }

    bool beep_err = false;
    {
        std::lock_guard<std::mutex> lock(impl_->m);
        CapSlot& s = impl_->ring[token.slot_index];
        if (!eval_accepted) {
            const uint32_t bad_clip = s.slot_clip_id;
            impl_->quarantine_slot_locked(s);
            if (!impl_->clip_aborted && bad_clip == impl_->active_clip_id && !impl_->active_clip_dir.empty()) {
                impl_->clip_aborted = true;
                impl_->abort_reason = eff_abort ? eff_abort : "evaluate not accepted / frame skipped";
                impl_->recording.store(false, std::memory_order_release);
                impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
                impl_->active_clip_dir.clear();
                impl_->active_owner_key = 0;
                impl_->active_dev = nullptr;
                impl_->emit_log("[raw_ngx] clip aborted: " + impl_->abort_reason);
                beep_err = impl_->cfg.beep_enabled;
            }
        } else {
            s.submitted_at = std::chrono::steady_clock::now();
            impl_->set_slot_state_locked(s, SlotState::PendingGpu);
            ++impl_->active_clip_frame;
            impl_->cv.notify_all();
        }
    }
    if (beep_err) beep_async(440, 70, 2);
}

void RawNgxCapturer::flush_if_owner(uint64_t owner_key, bool allow_force_release_for_device_destroy) {
    bool match = false;
    {
        std::lock_guard<std::mutex> lock(impl_->m);
        match = impl_->recording.load(std::memory_order_relaxed) &&
                (owner_key == 0 || impl_->active_owner_key == 0 || impl_->active_owner_key == owner_key);
    }
    if (match) flush_and_shutdown(allow_force_release_for_device_destroy);
}

void RawNgxCapturer::abort_active_clip(const char* reason) {
    bool beep_err = false;
    {
        std::lock_guard<std::mutex> lock(impl_->m);
        if (!impl_->recording.load(std::memory_order_relaxed) && impl_->active_clip_dir.empty()) return;
        impl_->clip_aborted = true;
        impl_->abort_reason = reason ? reason : "aborted";
        impl_->recording.store(false, std::memory_order_release);
        impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
        impl_->active_clip_dir.clear();
        impl_->active_owner_key = 0;
        impl_->active_dev = nullptr;
        impl_->emit_log("[raw_ngx] clip aborted: " + impl_->abort_reason);
        beep_err = impl_->cfg.beep_enabled;
        impl_->cv.notify_all();
    }
    if (beep_err) beep_async(440, 70, 2);
}

void RawNgxCapturer::flush_and_shutdown(bool allow_force_release_for_device_destroy) {
    {
        std::unique_lock<std::mutex> lock(impl_->m);
        // Drain already-submitted frames before aborting an incomplete clip so a clean shutdown
        // right after submitting the final frame finishes writing session.json ("complete").
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(impl_->cfg.wait_timeout_ms);
        impl_->cv.notify_all();
        impl_->cv.wait_until(lock, deadline, [&] {
            for (const auto& s : impl_->ring) {
                if (s.state == SlotState::PendingGpu || s.state == SlotState::Writing) return false;
            }
            return true;
        });
        if (impl_->recording.load(std::memory_order_relaxed)) {
            impl_->clip_aborted = true;
            impl_->abort_reason = "shutdown during capture";
            impl_->recording.store(false, std::memory_order_release);
            impl_->write_session_status_locked(impl_->active_clip_dir, "incomplete: " + impl_->abort_reason);
            impl_->active_clip_dir.clear();
            impl_->active_owner_key = 0;
            impl_->active_dev = nullptr;
        }
        for (auto& s : impl_->ring) {
            if (s.state == SlotState::PendingGpu) {
                impl_->quarantine_slot_locked(s);
            }
        }
        impl_->sweep_quarantined_locked(allow_force_release_for_device_destroy);
        if (allow_force_release_for_device_destroy && impl_->cap_fence) {
            impl_->cap_fence->Release();
            impl_->cap_fence = nullptr;
            impl_->cap_fence_dev = nullptr;
        }
    }
}

std::string RawNgxCapturer::last_clip_dir() const {
    std::lock_guard<std::mutex> lock(impl_->m);
    return impl_->last_clip_dir;
}

size_t RawNgxCapturer::quarantined_slot_count() const {
    std::lock_guard<std::mutex> lock(impl_->m);
    return impl_->quarantined.size();
}

}  // namespace openrr::rawcap
