// SPDX-License-Identifier: MIT
#pragma once

// Pure <d3d12.h> barrier observation types shared between OtterRR.asi and standalone
// ngx_raw_capture.asi (zero Vulkan / Engine header dependencies).

#include <d3d12.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace openrr::pe {

struct ObservedTextureBarrier {
    ID3D12Resource* resource = nullptr;
    bool enhanced = false;
    UINT before = 0;
    UINT after = 0;
    UINT access_before = 0;
    UINT access_after = 0;
    UINT sync_before = 0;
    UINT sync_after = 0;
    UINT flags = 0;
    D3D12_BARRIER_SUBRESOURCE_RANGE range{};
    bool is_split_begin = false;
    bool is_split_end = false;
};

struct ResourceSubresourceKey {
    ID3D12Resource* resource = nullptr;
    uint32_t subresource = 0; // D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES or concrete subresource index
    bool operator==(const ResourceSubresourceKey& o) const noexcept {
        return resource == o.resource && subresource == o.subresource;
    }
};

struct ResourceSubresourceKeyHash {
    size_t operator()(const ResourceSubresourceKey& k) const noexcept {
        const size_t h1 = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.resource));
        const size_t h2 = std::hash<uint32_t>{}(k.subresource);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
    }
};

// Matches D3D12_BARRIER_SYNC_SPLIT (0x80000000) across MinGW header versions.
inline constexpr UINT kBarrierSyncSplitBit = 0x80000000u;

// Pure barrier state snapshot for a single (command list, resource, subresource/plane).
struct ResolvedBarrierState {
    bool known = false;
    bool enhanced = false;
    bool split_pending = false;
    bool whole_resource = false;
    // Legacy model
    D3D12_RESOURCE_STATES legacy_state = D3D12_RESOURCE_STATE_COMMON;
    // Enhanced model
    D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_COMMON;
    D3D12_BARRIER_ACCESS access = D3D12_BARRIER_ACCESS_COMMON;
    D3D12_BARRIER_SYNC sync = D3D12_BARRIER_SYNC_ALL;
    D3D12_BARRIER_SUBRESOURCE_RANGE range{};
};

inline bool enhanced_range_covers(const D3D12_BARRIER_SUBRESOURCE_RANGE& r, uint32_t mip, uint32_t slice, uint32_t plane) noexcept {
    // Special D3D12 convention: NumMipLevels == 0 means IndexOrFirstMipLevel is a flat subresource index
    // (or D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES).
    if (r.NumMipLevels == 0) {
        if (r.IndexOrFirstMipLevel == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) return true;
        return r.IndexOrFirstMipLevel == mip; // caller may pass flat index as mip when NumMipLevels == 0
    }
    const uint64_t m0 = r.IndexOrFirstMipLevel;
    const uint64_t m1 = m0 + r.NumMipLevels;
    const uint64_t s0 = r.FirstArraySlice;
    const uint64_t s1 = s0 + r.NumArraySlices;
    const uint64_t p0 = r.FirstPlane;
    const uint64_t p1 = p0 + r.NumPlanes;
    return (mip >= m0 && mip < m1) && (slice >= s0 && slice < s1) && (plane >= p0 && plane < p1);
}

// Per-command-list barrier state table keyed by (native resource, subresource).
// Entries are never invalidated outside explicit Reset/Release/Aliasing hooks.
struct CaptureListBarrierState {
    std::unordered_map<ResourceSubresourceKey, ResolvedBarrierState, ResourceSubresourceKeyHash> states;
    std::unordered_map<ID3D12Resource*, ResolvedBarrierState> whole_resource;
    bool aliased_reset = false;

    void clear() {
        states.clear();
        whole_resource.clear();
        aliased_reset = false;
    }

    void note_legacy(ID3D12Resource* res, uint32_t subresource, D3D12_RESOURCE_STATES after, UINT flags) {
        if (!res) return;
        ResolvedBarrierState st{};
        st.known = true;
        st.enhanced = false;
        st.split_pending = (flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY) != 0u;
        st.whole_resource = (subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
        st.legacy_state = after;
        if (st.whole_resource) {
            whole_resource[res] = st;
            for (auto it = states.begin(); it != states.end();) {
                if (it->first.resource == res) it = states.erase(it);
                else ++it;
            }
        } else {
            states[{res, subresource}] = st;
        }
    }

    void note_enhanced(ID3D12Resource* res, D3D12_BARRIER_LAYOUT layout_after,
                       D3D12_BARRIER_ACCESS access_after, D3D12_BARRIER_SYNC sync_after,
                       D3D12_TEXTURE_BARRIER_FLAGS flags,
                       const D3D12_BARRIER_SUBRESOURCE_RANGE& range) {
        if (!res) return;
        ResolvedBarrierState st{};
        st.known = true;
        st.enhanced = true;
        st.split_pending = ((UINT(sync_after) & kBarrierSyncSplitBit) != 0u);
        (void)flags;
        st.layout = layout_after;
        st.access = access_after;
        st.sync = sync_after;
        st.range = range;
        if (range.NumMipLevels == 0 && range.IndexOrFirstMipLevel == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) {
            st.whole_resource = true;
            whole_resource[res] = st;
            for (auto it = states.begin(); it != states.end();) {
                if (it->first.resource == res) it = states.erase(it);
                else ++it;
            }
        } else if (enhanced_range_covers(range, 0u, 0u, 0u)) {
            // Only record subresource 0 when the barrier range truly covers (mip=0, slice=0, plane=0);
            // never promote a partial or multi-slice/plane range to whole_resource.
            states[{res, 0u}] = st;
        } else if (range.NumMipLevels == 0) {
            states[{res, range.IndexOrFirstMipLevel}] = st;
        }
    }

    void note_aliasing(ID3D12Resource* after_res) {
        if (!after_res) {
            clear();
            aliased_reset = true;
            return;
        }
        whole_resource.erase(after_res);
        for (auto it = states.begin(); it != states.end();) {
            if (it->first.resource == after_res) it = states.erase(it);
            else ++it;
        }
    }

    ResolvedBarrierState lookup(ID3D12Resource* res, uint32_t subresource = 0) const {
        if (!res) return {};
        auto it = states.find({res, subresource});
        if (it != states.end()) return it->second;
        auto wit = whole_resource.find(res);
        if (wit != whole_resource.end()) return wit->second;
        return {};
    }
};

struct CaptureBarrierTracker {
    struct Shard {
        std::mutex mutex;
        std::unordered_map<ID3D12GraphicsCommandList*, CaptureListBarrierState> lists;
    };
    Shard shards[16];

    Shard& shard_for(ID3D12GraphicsCommandList* cl) noexcept {
        return shards[(reinterpret_cast<uintptr_t>(cl) >> 4) & 15u];
    }

    void note_reset(ID3D12GraphicsCommandList* cl) {
        if (!cl) return;
        Shard& s = shard_for(cl);
        std::lock_guard<std::mutex> lock(s.mutex);
        s.lists[cl].clear();
    }

    void note_release(ID3D12GraphicsCommandList* cl) {
        if (!cl) return;
        Shard& s = shard_for(cl);
        std::lock_guard<std::mutex> lock(s.mutex);
        s.lists.erase(cl);
    }

    void note_legacy_barrier(ID3D12GraphicsCommandList* cl, const D3D12_RESOURCE_BARRIER& b) {
        if (!cl) return;
        Shard& s = shard_for(cl);
        std::lock_guard<std::mutex> lock(s.mutex);
        auto& st = s.lists[cl];
        if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
            st.note_legacy(b.Transition.pResource, b.Transition.Subresource, b.Transition.StateAfter, UINT(b.Flags));
        } else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING) {
            st.note_aliasing(b.Aliasing.pResourceAfter);
        }
    }

    void note_enhanced_barrier(ID3D12GraphicsCommandList* cl, const D3D12_TEXTURE_BARRIER& b) {
        if (!cl || !b.pResource) return;
        Shard& s = shard_for(cl);
        std::lock_guard<std::mutex> lock(s.mutex);
        auto& st = s.lists[cl];
        st.note_enhanced(b.pResource, b.LayoutAfter, b.AccessAfter, b.SyncAfter, b.Flags, b.Subresources);
    }

    ResolvedBarrierState lookup(ID3D12GraphicsCommandList* cl, ID3D12Resource* res, uint32_t subresource = 0) {
        if (!cl || !res) return {};
        Shard& s = shard_for(cl);
        std::lock_guard<std::mutex> lock(s.mutex);
        auto it = s.lists.find(cl);
        if (it == s.lists.end()) return {};
        return it->second.lookup(res, subresource);
    }
};

struct CaptureBarrierScope {
    static inline thread_local int depth = 0;
    CaptureBarrierScope() noexcept { ++depth; }
    ~CaptureBarrierScope() noexcept { --depth; }
    static bool active() noexcept { return depth != 0; }
};

}  // namespace openrr::pe
