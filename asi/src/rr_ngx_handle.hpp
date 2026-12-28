#pragma once

#include "rr_ngx_abi.hpp"
#include "opennr_rr_api.h"

#include <string>
#include <unordered_set>

namespace openrr::pe {

// Transient OOM errors must not permanently block the session; subsequent CreateFeature/Evaluate calls retry.
inline bool is_transient_oom_reason(const std::string& why) noexcept {
    return why.find(ONR_RR_OUT_OF_MEMORY) != std::string::npos;
}

// Always allocate a fresh handle for CreateFeature. Callers frequently retain a dangling
// released pointer in *out across resize/recreate cycles, so *out must never be dereferenced.
inline NVSDK_NGX_Handle* allocate_ngx_handle(unsigned int id) {
    return new NVSDK_NGX_Handle{id};
}

inline void commit_ngx_handle(NVSDK_NGX_Handle** out, NVSDK_NGX_Handle* allocated) noexcept {
    if (out) *out = allocated;
}

// Holds handles whose feature contexts were torn down by Shutdown/Shutdown1 before the host
// invokes ReleaseFeature. Keeping the handle alive until ReleaseFeature avoids UAF when the
// host reads handle->Id post-shutdown while still freeing the allocation on ReleaseFeature.
class RetiredHandlePool {
public:
    void retire(NVSDK_NGX_Handle* h) {
        if (h) retired_.insert(h);
    }

    bool take(NVSDK_NGX_Handle* h) {
        if (!h) return false;
        return retired_.erase(h) > 0;
    }

    size_t size() const noexcept { return retired_.size(); }

private:
    std::unordered_set<NVSDK_NGX_Handle*> retired_;
};

}  // namespace openrr::pe
