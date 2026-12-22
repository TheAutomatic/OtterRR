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

}  // namespace openrr::pe
