#pragma once

#include "rr_ngx_abi.hpp"

#include <algorithm>
#include <cstdint>

namespace openrr::pe {

// Read per-frame render resolution from NGX Evaluate parameters without over-clamping
// valid DLSS.Render.Subrect.Dimensions to CreateFeature's nominal width/height
// (games like Crimson Desert align render buffers up to tile boundaries, e.g. 2258x1270 -> 2272x1280).
// When available resource extents (avail_w, avail_h) are known, clamp to those instead so
// sampling stays in-bounds while preserving the full active render subrect.
inline void read_eval_render_size(const NVSDK_NGX_Parameter* p,
                                  uint32_t max_rw, uint32_t max_rh,
                                  uint32_t avail_w, uint32_t avail_h,
                                  uint32_t& rw, uint32_t& rh) {
    rw = max_rw;
    rh = max_rh;
    if (avail_w > 0 && avail_h > 0) {
        rw = std::min(rw, avail_w);
        rh = std::min(rh, avail_h);
    }
    if (!p) return;

    unsigned int sub_w = 0, sub_h = 0;
    if (p->Get(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, &sub_w) == NVSDK_NGX_Result_Success &&
        p->Get(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, &sub_h) == NVSDK_NGX_Result_Success &&
        sub_w > 0 && sub_h > 0 && sub_w <= 16384u && sub_h <= 16384u) {
        rw = (avail_w > 0) ? std::min<uint32_t>(sub_w, avail_w) : uint32_t(sub_w);
        rh = (avail_h > 0) ? std::min<uint32_t>(sub_h, avail_h) : uint32_t(sub_h);
        return;
    }

    unsigned int w = 0, h = 0, out_w = 0, out_h = 0;
    if (p->Get(NVSDK_NGX_Parameter_Width, &w) == NVSDK_NGX_Result_Success &&
        p->Get(NVSDK_NGX_Parameter_Height, &h) == NVSDK_NGX_Result_Success &&
        w > 0 && h > 0 && w <= 16384u && h <= 16384u) {
        if (p->Get(NVSDK_NGX_Parameter_OutWidth, &out_w) == NVSDK_NGX_Result_Success &&
            p->Get(NVSDK_NGX_Parameter_OutHeight, &out_h) == NVSDK_NGX_Result_Success &&
            out_w > 0 && out_h > 0 && out_w <= 16384u && out_h <= 16384u) {
            const uint32_t cand_w = std::min<uint32_t>(w, out_w);
            const uint32_t cand_h = std::min<uint32_t>(h, out_h);
            if (avail_w > 0 && avail_h > 0) {
                rw = std::min(cand_w, avail_w);
                rh = std::min(cand_h, avail_h);
            } else {
                rw = std::min(cand_w, max_rw);
                rh = std::min(cand_h, max_rh);
            }
        } else if (w <= max_rw && h <= max_rh) {
            rw = (avail_w > 0) ? std::min<uint32_t>(w, avail_w) : uint32_t(w);
            rh = (avail_h > 0) ? std::min<uint32_t>(h, avail_h) : uint32_t(h);
        }
    }
}

// Optimal DLSS-D render settings callback implementation shared with hk_dlssd_optimal_settings
// and unit tests. Keeps DLAA minW/minH strictly at 100% (Width/Height) per NGX fixed-native contract.
inline NVSDK_NGX_Result compute_dlssd_optimal_settings(NVSDK_NGX_Parameter* InParams) {
    if (!InParams) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    unsigned int Width = 0, Height = 0;
    int PerfQualityValue = 0;
    if (InParams->Get(NVSDK_NGX_Parameter_Width, &Width) != NVSDK_NGX_Result_Success ||
        InParams->Get(NVSDK_NGX_Parameter_Height, &Height) != NVSDK_NGX_Result_Success ||
        InParams->Get(NVSDK_NGX_Parameter_PerfQualityValue, &PerfQualityValue) != NVSDK_NGX_Result_Success ||
        Width == 0 || Height == 0) {
        return NVSDK_NGX_Result_Fail;
    }

    float divisor = 1.7f;
    switch (static_cast<NVSDK_NGX_PerfQuality_Value>(PerfQualityValue)) {
        case NVSDK_NGX_PerfQuality_Value_UltraPerformance: divisor = 3.0f; break;
        case NVSDK_NGX_PerfQuality_Value_MaxPerf:          divisor = 2.0f; break;
        case NVSDK_NGX_PerfQuality_Value_Balanced:         divisor = 1.7f; break;
        case NVSDK_NGX_PerfQuality_Value_MaxQuality:       divisor = 1.5f; break;
        case NVSDK_NGX_PerfQuality_Value_UltraQuality:     divisor = 1.3f; break;
        case NVSDK_NGX_PerfQuality_Value_DLAA:             divisor = 1.0f; break;
        default:                                           divisor = 1.7f; break;
    }

    const unsigned int OutWidth = std::max(1u, static_cast<unsigned int>(float(Width) / divisor));
    const unsigned int OutHeight = std::max(1u, static_cast<unsigned int>(float(Height) / divisor));
    const float scale = 1.0f / divisor;

    InParams->Set(NVSDK_NGX_Parameter_Scale, scale);
    InParams->Set(NVSDK_NGX_Parameter_SuperSampling_ScaleFactor, scale);
    InParams->Set(NVSDK_NGX_Parameter_OutWidth, OutWidth);
    InParams->Set(NVSDK_NGX_Parameter_OutHeight, OutHeight);

    const bool dlaa = static_cast<NVSDK_NGX_PerfQuality_Value>(PerfQualityValue) == NVSDK_NGX_PerfQuality_Value_DLAA;
    const unsigned int minW = dlaa ? Width : std::min(OutWidth, static_cast<unsigned int>(float(Width) * 0.5f));
    const unsigned int minH = dlaa ? Height : std::min(OutHeight, static_cast<unsigned int>(float(Height) * 0.5f));

    InParams->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width, minW);
    InParams->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height, minH);
    InParams->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width, Width);
    InParams->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height, Height);
    const unsigned long long size_in_bytes = 31ULL * Width * Height;
    InParams->Set(NVSDK_NGX_Parameter_SizeInBytes, size_in_bytes);
    InParams->Set(NVSDK_NGX_Parameter_DLSSMode, static_cast<int>(NVSDK_NGX_DLSS_Mode_DLSS_DLISP));

    InParams->Set(NVSDK_NGX_EParameter_Scale, scale);
    InParams->Set(NVSDK_NGX_EParameter_OutWidth, OutWidth);
    InParams->Set(NVSDK_NGX_EParameter_OutHeight, OutHeight);
    InParams->Set(NVSDK_NGX_EParameter_SizeInBytes, size_in_bytes);
    InParams->Set(NVSDK_NGX_EParameter_DLSSMode, static_cast<int>(NVSDK_NGX_DLSS_Mode_DLSS_DLISP));
    return NVSDK_NGX_Result_Success;
}

}  // namespace openrr::pe
