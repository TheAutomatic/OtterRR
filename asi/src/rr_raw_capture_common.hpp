// SPDX-License-Identifier: MIT
#pragma once

// Pure shared helpers for Raw NGX-DLSSD capture and offline replay (zero Vulkan / Engine deps).

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace openrr::rawcap {

inline constexpr const char* kRawNgxFormatTag = "raw_ngx_v1";
inline constexpr const char* kRawNgxProtocolTag = "ngx_dlssd";

inline std::string format_u32_hex(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof b, "0x%08X", v);
    return b;
}

inline std::string float_bits_hex(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    return format_u32_hex(bits);
}

inline std::string json_escape(const std::string& s) {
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
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", unsigned(c));
                out += b;
            } else {
                out.push_back(char(c));
            }
            break;
        }
    }
    return out;
}

inline std::string sha256_hex(const void* data, size_t len) {
    static BCRYPT_ALG_HANDLE s_alg = nullptr;
    static std::mutex s_alg_m;
    {
        std::lock_guard<std::mutex> lock(s_alg_m);
        if (!s_alg) {
            if (BCryptOpenAlgorithmProvider(&s_alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) s_alg = nullptr;
        }
    }
    if (!s_alg) return {};
    BCRYPT_HASH_HANDLE hh = nullptr;
    if (BCryptCreateHash(s_alg, &hh, nullptr, 0, nullptr, 0, 0) < 0) return {};
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem > 0) {
        const ULONG chunk = ULONG(std::min<size_t>(rem, 64u * 1024u * 1024u));
        if (BCryptHashData(hh, const_cast<PUCHAR>(ptr), chunk, 0) < 0) {
            BCryptDestroyHash(hh);
            return {};
        }
        ptr += chunk;
        rem -= chunk;
    }
    uint8_t digest[32]{};
    const NTSTATUS st = BCryptFinishHash(hh, digest, sizeof digest, 0);
    BCryptDestroyHash(hh);
    if (st < 0) return {};
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[i * 2] = kHex[digest[i] >> 4];
        out[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    return out;
}

struct CanonTexEntry {
    std::string role;
    std::string ngx_key;
    std::string presence;
    int resource_id = -1;
    uint32_t resource_format = 0;
    uint32_t footprint_format = 0;
    uint32_t full_w = 0, full_h = 0;
    uint32_t sub_x = 0, sub_y = 0;
    uint32_t width = 0, height = 0;
    bool is_output = false;
    std::string sha256;
};

struct CanonScalarEntry {
    std::string key;
    bool present = false;
    bool has_float = false;
    bool has_uint = false;
    bool has_int = false;
    float f = 0.0f;
    uint32_t u = 0;
    int32_t i = 0;
};

struct CanonMatrixEntry {
    bool present = false;
    std::string matched_key;
    float vals[16]{};
};

// Order-independent canonical hash inputs (textures sorted by role, scalars sorted by key).
// Includes Output format/subrect/ngx_key metadata and reset_effective, excluding only Output pixel bytes.
inline std::string canonical_frame_input_string(
    uint32_t clip_frame, uint32_t render_w, uint32_t render_h, uint32_t output_w, uint32_t output_h,
    uint32_t reset_effective,
    std::vector<CanonTexEntry> texs, std::vector<CanonScalarEntry> scalars,
    const CanonMatrixEntry& w2v, const CanonMatrixEntry& v2c) {
    std::sort(texs.begin(), texs.end(), [](const auto& a, const auto& b) { return a.role < b.role; });
    std::sort(scalars.begin(), scalars.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    std::ostringstream canon;
    canon << "raw_ngx_frame_v3|" << clip_frame << "|" << render_w << "x" << render_h << "|"
          << output_w << "x" << output_h << "|r=" << reset_effective << "|";
    for (const auto& tr : texs) {
        canon << tr.role << ":" << tr.ngx_key << ":" << tr.presence << ":" << tr.resource_id << ":"
              << tr.resource_format << ":" << tr.footprint_format << ":"
              << tr.full_w << "x" << tr.full_h << "@" << tr.sub_x << "," << tr.sub_y
              << "+" << tr.width << "x" << tr.height << ":"
              << (tr.is_output ? std::string("-") : tr.sha256) << ";";
    }
    for (const auto& sc : scalars) {
        canon << sc.key << ":" << (sc.present ? 1 : 0) << ":"
              << (sc.has_float ? float_bits_hex(sc.f) : "-") << ":"
              << (sc.has_uint ? std::to_string(sc.u) : "-") << ":"
              << (sc.has_int ? std::to_string(sc.i) : "-") << ";";
    }
    auto add_mat = [&](const char* tag, const CanonMatrixEntry& m) {
        canon << tag << ":" << (m.present ? m.matched_key : "missing");
        if (m.present) {
            for (int k = 0; k < 16; ++k) canon << ":" << float_bits_hex(m.vals[k]);
        }
        canon << ";";
    };
    add_mat("w2v", w2v);
    add_mat("v2c", v2c);
    return canon.str();
}

inline std::string canonical_session_string(
    uint32_t width, uint32_t height, uint32_t out_width, uint32_t out_height, uint32_t create_flags,
    std::vector<CanonScalarEntry> create_scalars, std::vector<CanonScalarEntry> preset_hints) {
    std::sort(create_scalars.begin(), create_scalars.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    std::sort(preset_hints.begin(), preset_hints.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    std::ostringstream sc;
    sc << kRawNgxFormatTag << "|" << kRawNgxProtocolTag << "|" << width << "x" << height
       << "|" << out_width << "x" << out_height << "|" << create_flags;
    for (const auto& s : create_scalars) {
        sc << "|" << s.key << ":" << (s.present ? 1 : 0) << ":"
           << (s.has_uint ? std::to_string(s.u) : "-") << ":"
           << (s.has_int ? std::to_string(s.i) : "-");
    }
    for (const auto& s : preset_hints) {
        sc << "|" << s.key << ":" << (s.present ? 1 : 0) << ":"
           << (s.has_uint ? std::to_string(s.u) : "-");
    }
    return sc.str();
}

inline std::string canonical_clip_string(const std::string& session_sha256, const std::vector<std::string>& frame_shas) {
    std::ostringstream cs;
    cs << session_sha256;
    for (const auto& fh : frame_shas) cs << "|" << fh;
    return cs.str();
}

struct SubrectKeyPair {
    const char* role;
    const char* x_key;
    const char* y_key;
};

// Maps every role with explicit NGX subrect base keys so replay binds subrects accurately.
inline SubrectKeyPair lookup_subrect_keys(const std::string& role) {
    static constexpr SubrectKeyPair kTable[] = {
        {"color", "DLSS.Input.Color.Subrect.Base.X", "DLSS.Input.Color.Subrect.Base.Y"},
        {"diffuse_albedo", "DLSS.Input.DiffuseAlbedo.Subrect.Base.X", "DLSS.Input.DiffuseAlbedo.Subrect.Base.Y"},
        {"specular_albedo", "DLSS.Input.SpecularAlbedo.Subrect.Base.X", "DLSS.Input.SpecularAlbedo.Subrect.Base.Y"},
        {"normals", "DLSS.Input.Normals.Subrect.Base.X", "DLSS.Input.Normals.Subrect.Base.Y"},
        {"roughness", "DLSS.Input.Roughness.Subrect.Base.X", "DLSS.Input.Roughness.Subrect.Base.Y"},
        {"depth", "DLSS.Input.Depth.Subrect.Base.X", "DLSS.Input.Depth.Subrect.Base.Y"},
        {"motion", "DLSS.Input.MV.Subrect.Base.X", "DLSS.Input.MV.Subrect.Base.Y"},
        {"specular_hit_distance", "DLSSD.SpecularHitDistance.Subrect.Base.X", "DLSSD.SpecularHitDistance.Subrect.Base.Y"},
        {"specular_ray_dir_hit_dist", "DLSSD.SpecularRayDirectionHitDistance.Subrect.Base.X", "DLSSD.SpecularRayDirectionHitDistance.Subrect.Base.Y"},
        {"specular_ray_dir", "DLSSD.SpecularRayDirection.Subrect.Base.X", "DLSSD.SpecularRayDirection.Subrect.Base.Y"},
        {"diffuse_hit_distance", "DLSSD.DiffuseHitDistance.Subrect.Base.X", "DLSSD.DiffuseHitDistance.Subrect.Base.Y"},
        {"diffuse_ray_dir", "DLSSD.DiffuseRayDirection.Subrect.Base.X", "DLSSD.DiffuseRayDirection.Subrect.Base.Y"},
        {"diffuse_ray_dir_hit_dist", "DLSSD.DiffuseRayDirectionHitDistance.Subrect.Base.X", "DLSSD.DiffuseRayDirectionHitDistance.Subrect.Base.Y"},
        {"specular_mvec", "GBuffer.SpecularMvec.Subrect.Base.X", "GBuffer.SpecularMvec.Subrect.Base.Y"},
        {"ray_tracing_hit_distance", "RayTracingHitDistance.Subrect.Base.X", "RayTracingHitDistance.Subrect.Base.Y"},
        {"motion_vectors_reflection", "MotionVectorsReflection.Subrect.Base.X", "MotionVectorsReflection.Subrect.Base.Y"},
        {"disocclusion_mask", "DLSS.DisocclusionMask.Subrect.Base.X", "DLSS.DisocclusionMask.Subrect.Base.Y"},
        {"color_before_fog", "DLSSD.ColorBeforeFog.Subrect.Base.X", "DLSSD.ColorBeforeFog.Subrect.Base.Y"},
        {"color_after_fog", "DLSSD.ColorAfterFog.Subrect.Base.X", "DLSSD.ColorAfterFog.Subrect.Base.Y"},
        {"sss_guide", "DLSSD.ScreenSpaceSubsurfaceScatteringGuide.Subrect.Base.X", "DLSSD.ScreenSpaceSubsurfaceScatteringGuide.Subrect.Base.Y"},
        {"color_before_sss", "DLSSD.ColorBeforeScreenSpaceSubsurfaceScattering.Subrect.Base.X", "DLSSD.ColorBeforeScreenSpaceSubsurfaceScattering.Subrect.Base.Y"},
        {"color_after_sss", "DLSSD.ColorAfterScreenSpaceSubsurfaceScattering.Subrect.Base.X", "DLSSD.ColorAfterScreenSpaceSubsurfaceScattering.Subrect.Base.Y"},
        {"color_before_particles", "DLSSD.ColorBeforeParticles.Subrect.Base.X", "DLSSD.ColorBeforeParticles.Subrect.Base.Y"},
        {"color_after_particles", "DLSSD.ColorAfterParticles.Subrect.Base.X", "DLSSD.ColorAfterParticles.Subrect.Base.Y"},
        {"transparency_layer", "DLSS.TransparencyLayer.Subrect.Base.X", "DLSS.TransparencyLayer.Subrect.Base.Y"},
        {"transparency_opacity", "DLSS.TransparencyLayerOpacity.Subrect.Base.X", "DLSS.TransparencyLayerOpacity.Subrect.Base.Y"},
        {"transparency_mvecs", "DLSS.TransparencyLayerMvecs.Subrect.Base.X", "DLSS.TransparencyLayerMvecs.Subrect.Base.Y"},
        {"transparency_mask", "DLSS.Input.TransparencyMask.Subrect.Base.X", "DLSS.Input.TransparencyMask.Subrect.Base.Y"},
        {"bias_current_color_mask", "DLSS.Input.Bias.Current.Color.Subrect.Base.X", "DLSS.Input.Bias.Current.Color.Subrect.Base.Y"},
        {"responsivity_mask", "DLSSD.ResponsivityMask.Subrect.Base.X", "DLSSD.ResponsivityMask.Subrect.Base.Y"},
        {"color_before_transparency", "DLSSD.ColorBeforeTransparency.Subrect.Base.X", "DLSSD.ColorBeforeTransparency.Subrect.Base.Y"},
        {"color_after_transparency", "DLSSD.ColorAfterTransparency.Subrect.Base.X", "DLSSD.ColorAfterTransparency.Subrect.Base.Y"},
        {"dof_guide", "DLSSD.DepthOfFieldGuide.Subrect.Base.X", "DLSSD.DepthOfFieldGuide.Subrect.Base.Y"},
        {"color_before_dof", "DLSSD.ColorBeforeDepthOfField.Subrect.Base.X", "DLSSD.ColorBeforeDepthOfField.Subrect.Base.Y"},
        {"color_after_dof", "DLSSD.ColorAfterDepthOfField.Subrect.Base.X", "DLSSD.ColorAfterDepthOfField.Subrect.Base.Y"},
        {"refraction_guide", "DLSSD.ScreenSpaceRefractionGuide.Subrect.Base.X", "DLSSD.ScreenSpaceRefractionGuide.Subrect.Base.Y"},
        {"color_before_refraction", "DLSSD.ColorBeforeScreenSpaceRefraction.Subrect.Base.X", "DLSSD.ColorBeforeScreenSpaceRefraction.Subrect.Base.Y"},
        {"color_after_refraction", "DLSSD.ColorAfterScreenSpaceRefraction.Subrect.Base.X", "DLSSD.ColorAfterScreenSpaceRefraction.Subrect.Base.Y"},
        {"reflected_albedo", "DLSSD.ReflectedAlbedo.Subrect.Base.X", "DLSSD.ReflectedAlbedo.Subrect.Base.Y"},
        {"alpha", "DLSSD.Alpha.Subrect.Base.X", "DLSSD.Alpha.Subrect.Base.Y"},
        {"depth_high_res", "DepthHighRes.Subrect.Base.X", "DepthHighRes.Subrect.Base.Y"},
        {"emissive", "GBuffer.Emissive.Subrect.Base.X", "GBuffer.Emissive.Subrect.Base.Y"},
        {"output", "DLSS.Output.Subrect.Base.X", "DLSS.Output.Subrect.Base.Y"},
    };
    for (const auto& e : kTable) {
        if (role == e.role) return e;
    }
    return {nullptr, nullptr, nullptr};
}

}  // namespace openrr::rawcap
