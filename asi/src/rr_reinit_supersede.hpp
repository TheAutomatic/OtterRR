// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace openrr::pe {

// OptiScaler's ReInitUpscalers creates the replacement feature first and releases the old one about 2 s later
// (Util::DelayedDestroy), so both networks' buffers sit in VRAM together. A feature created before the latest
// re-init request is the one being replaced when the new feature has the same device and sizes: its runtime is
// destroyed before the new one is created, and the host's late Release only drops the handle.
struct FeatureShape {
    const void* device = nullptr;
    uint32_t render_w = 0, render_h = 0;
    uint32_t output_w = 0, output_h = 0;
    uint64_t reinit_seq = 0;  // re-init requests seen when the feature was created
};

inline bool superseded_by_reinit(const FeatureShape& old_feature, const FeatureShape& created) {
    return old_feature.reinit_seq < created.reinit_seq && old_feature.device == created.device &&
           old_feature.render_w == created.render_w && old_feature.render_h == created.render_h &&
           old_feature.output_w == created.output_w && old_feature.output_h == created.output_h;
}

}  // namespace openrr::pe
