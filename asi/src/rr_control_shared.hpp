// Adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#pragma once

#include <cstdint>

namespace openrr::control {

struct Shared {
    // OpenRR status (written by evaluate / runtime, read by OptiScaler plugin tab)
    uint32_t route = 0;            // 0 idle, 1 D3D12, 2 Vulkan
    uint32_t rr_active = 0;        // 1 if RR feature is created and active
    uint32_t state = 0;            // OnrRrState (0 building, 1 ready, 2 failed)
    uint32_t backend = 0;          // OnrRrBackend (0 Vulkan bridge, 1 D3D12 direct, 2 Vulkan host)
    uint32_t fast_mode = 0;        // OnrRrGetFastMode (0 legacy, 1 standard, 2 building, 3 n/a, 4 experimental)
    uint32_t active_preset = 0;    // OnrRrPreset active on runtime
    uint32_t patch_applied = 0;    // 1 if an ONRWDIFF1 patch is active
    uint32_t headfa_active = 0;    // 1 if 4-Dec HeadFA kernels are active
    uint32_t frames = 0;
    float gpu_ms_last = 0.0f;
    float gpu_ms_average = 0.0f;
    float gpu_raw_last = 0.0f;
    float gpu_raw_p50 = 0.0f;
    float gpu_raw_p95 = 0.0f;
    uint32_t render_width = 0, render_height = 0;
    uint32_t output_width = 0, output_height = 0;
    uint32_t coexist_mochi = 0;    // 1 if dlssnr-amd*.asi is detected in the process
    uint32_t sampler_fallback = 0; // 1 if D3D12 hardware sampler fell back to manual post_f
    char asi_build[64]{};
    char weights_source[260]{};
    char message[256]{};
    char backend_message[128]{};
    char sampler_fallback_reason[128]{};
    char preset_note[128]{};
    uint32_t gfx11_shaders = 0;
};

} // namespace openrr::control
