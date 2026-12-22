// SPDX-License-Identifier: MIT
#pragma once

#include "opennr_rr/d3d12.hpp"
#include "rr_d3d12_barrier_state.hpp"

#include <d3d12.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace openrr::pe {

template <class T>
struct ComPtrHold {
    T* p = nullptr;
    ComPtrHold() = default;
    explicit ComPtrHold(T* ptr) : p(ptr) {}
    ~ComPtrHold() { reset(); }
    ComPtrHold(const ComPtrHold&) = delete;
    ComPtrHold& operator=(const ComPtrHold&) = delete;
    ComPtrHold(ComPtrHold&& other) noexcept : p(std::exchange(other.p, nullptr)) {}
    ComPtrHold& operator=(ComPtrHold&& other) noexcept {
        if (this != &other) {
            reset(std::exchange(other.p, nullptr));
        }
        return *this;
    }
    void reset(T* ptr = nullptr) {
        if (p) p->Release();
        p = ptr;
    }
};

struct DirectHookTargets {
    ComPtrHold<ID3D12Device> dev_hold;
    ComPtrHold<ID3D12CommandAllocator> temp_alloc;
    ComPtrHold<ID3D12GraphicsCommandList> temp_raw_cl;
    ComPtrHold<ID3D12GraphicsCommandList> cl_hold;
    ID3D12Device* target_dev = nullptr;
    ID3D12GraphicsCommandList* target_cl = nullptr;
};

// Canonicalize wrapped (e.g. ReShade proxy) D3D12 device & command list to native objects
// so direct compute-state hooks install on native d3d12core.dll rather than a proxy wrapper.
inline DirectHookTargets resolve_direct_hook_targets(ID3D12Device* dev, ID3D12GraphicsCommandList* cl) {
    DirectHookTargets out;
    if (dev) {
        out.dev_hold.reset(onr::unwrap_d3d12_device(dev, /*allow_heap_fallback=*/false));
        out.target_dev = out.dev_hold.p ? out.dev_hold.p : dev;
    }
    if (cl) {
        out.cl_hold.reset(onr::unwrap_d3d12_command_list(cl));
        out.target_cl = out.cl_hold.p ? out.cl_hold.p : cl;
    } else if (out.target_dev) {
        ID3D12CommandAllocator* alloc = nullptr;
        ID3D12GraphicsCommandList* raw_cl = nullptr;
        if (SUCCEEDED(out.target_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) && alloc) {
            out.temp_alloc.reset(alloc);
            if (SUCCEEDED(out.target_dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&raw_cl))) && raw_cl) {
                out.temp_raw_cl.reset(raw_cl);
                raw_cl->Close();
                out.cl_hold.reset(onr::unwrap_d3d12_command_list(raw_cl));
                out.target_cl = out.cl_hold.p ? out.cl_hold.p : raw_cl;
            }
        }
    }
    return out;
}

struct DirectStateCmd {
    ComPtrHold<ID3D12GraphicsCommandList> native_hold;
    ID3D12GraphicsCommandList* state_cl = nullptr;
};

inline DirectStateCmd resolve_direct_state_cmd(ID3D12GraphicsCommandList* cmd) {
    DirectStateCmd out;
    if (!cmd) return out;
    out.native_hold.reset(onr::unwrap_d3d12_command_list(cmd));
    out.state_cl = out.native_hold.p ? out.native_hold.p : cmd;
    return out;
}

struct DirectRootArgs {
    ID3D12RootSignature* rs = nullptr;
    bool rs_set = false;
    uint64_t mask = 0;
    uint8_t kind[64]{};   // 1 table, 2 CBV, 3 SRV, 4 UAV
    uint64_t value[64]{};
    uint64_t const_param_mask = 0;
    uint64_t const_dword_mask[64]{};
    std::unique_ptr<std::array<uint32_t, 64>> const_vals[64]{};

    void clear_bindings() {
        mask = 0;
        const_param_mask = 0;
    }

    void set_rs(ID3D12RootSignature* r) {
        if (!rs_set || r != rs) clear_bindings();
        rs = r;
        rs_set = true;
    }

    void set(UINT index, uint8_t k, uint64_t v) {
        if (index >= 64) return;
        mask |= (1ull << index);
        kind[index] = k;
        value[index] = v;
    }

    void constant(UINT index, UINT offset, uint32_t v) {
        if (index >= 64 || offset >= 64) return;
        if (!const_vals[index]) const_vals[index] = std::make_unique<std::array<uint32_t, 64>>();
        if (!(const_param_mask & (1ull << index))) {
            const_dword_mask[index] = 0;
            const_param_mask |= (1ull << index);
        }
        (*const_vals[index])[offset] = v;
        const_dword_mask[index] |= (1ull << offset);
    }

    void clear_constant_range(UINT index, UINT offset, UINT count) {
        if (index >= 64 || offset >= 64 || count == 0) return;
        for (UINT i = 0; i < count && (offset + i) < 64; ++i) {
            constant(index, offset + i, 0u);
        }
    }

    void clear_root_view(UINT index, uint8_t k) {
        if (index >= 64) return;
        if ((mask & (1ull << index)) && (k == 0 || kind[index] == k)) {
            mask &= ~(1ull << index);
        }
    }
};

struct DirectListState {
    // Diagnostic history only. A command list can inherit states from earlier submissions.
    std::vector<ObservedTextureBarrier> barriers;
    size_t barrier_cursor = 0;

    void note_barrier(const ObservedTextureBarrier& b) {
        constexpr size_t capacity = 128;
        if (barriers.size() < capacity) barriers.push_back(b);
        else barriers[barrier_cursor] = b;
        barrier_cursor = (barrier_cursor + 1) % capacity;
    }

    void clear_barriers() {
        barriers.clear();
        barrier_cursor = 0;
    }

    const ObservedTextureBarrier* last_barrier(const void* resource) const {
        for (size_t i = 0; i < barriers.size(); ++i) {
            const size_t pos = (barrier_cursor + barriers.size() - i - 1) % barriers.size();
            if (barriers[pos].resource == resource) return &barriers[pos];
        }
        return nullptr;
    }

    bool valid = false;
    bool unknown = false;
    UINT heap_count = 0;
    ID3D12DescriptorHeap* heaps[2]{};
    DirectRootArgs compute_root{};
    ID3D12PipelineState* pso = nullptr;
    bool pso_set = false;
    ID3D12StateObject* state_object = nullptr;
    bool so_set = false;
    bool so_last = false;

    void reset(ID3D12PipelineState* initial) {
        valid = true;
        unknown = false;
        heap_count = 0;
        heaps[0] = heaps[1] = nullptr;
        compute_root.rs = nullptr;
        compute_root.rs_set = false;
        compute_root.clear_bindings();
        pso = initial;
        pso_set = (initial != nullptr);
        state_object = nullptr;
        so_set = false;
        so_last = false;
    }

    void clear_state(ID3D12PipelineState* initial) {
        const bool v = valid;
        const bool u = unknown;
        reset(initial);
        valid = v;
        unknown = u;
    }
};

// Entries are never freed so cached DirectListState pointers on other threads never dangle.
struct DirectStateTable {
    struct Shard {
        std::mutex mutex;
        std::unordered_map<void*, DirectListState*> map;
    };
    Shard shards[16];

    ~DirectStateTable() {
        for (auto& shard : shards) {
            std::lock_guard<std::mutex> lock(shard.mutex);
            for (auto& kv : shard.map) delete kv.second;
        }
    }

    DirectListState* of(void* list) {
        if (!list) return nullptr;
        const size_t idx = (reinterpret_cast<uintptr_t>(list) >> 4) & 15u;
        Shard& shard = shards[idx];
        std::lock_guard<std::mutex> lock(shard.mutex);
        auto& ptr = shard.map[list];
        if (!ptr) ptr = new DirectListState();
        return ptr;
    }

    void forget(void* list) {
        if (!list) return;
        const size_t idx = (reinterpret_cast<uintptr_t>(list) >> 4) & 15u;
        Shard& shard = shards[idx];
        std::lock_guard<std::mutex> lock(shard.mutex);
        auto it = shard.map.find(list);
        if (it != shard.map.end() && it->second) {
            it->second->reset(nullptr);
            it->second->clear_barriers();
            it->second->valid = false;
        }
    }
};

inline bool restore_direct_list_state(const DirectListState* s, ID3D12GraphicsCommandList* cmd, int& record_depth) {
    if (!cmd || !s || !s->valid || s->unknown) return false;
    static constexpr GUID kIID_List4 = {0x8754318e, 0xd3a9, 0x4541, {0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74}};

    ++record_depth;
    const DirectRootArgs& r = s->compute_root;
    if (r.rs_set && r.rs) {
        cmd->SetComputeRootSignature(r.rs);
        for (UINT i = 0; i < 64; ++i) {
            if (r.mask & (1ull << i)) {
                switch (r.kind[i]) {
                    case 1: cmd->SetComputeRootDescriptorTable(i, {r.value[i]}); break;
                    case 2: cmd->SetComputeRootConstantBufferView(i, r.value[i]); break;
                    case 3: cmd->SetComputeRootShaderResourceView(i, r.value[i]); break;
                    case 4: cmd->SetComputeRootUnorderedAccessView(i, r.value[i]); break;
                    default: break;
                }
            }
            if ((r.const_param_mask & (1ull << i)) && r.const_vals[i]) {
                uint64_t dm = r.const_dword_mask[i];
                while (dm) {
                    const UINT start = UINT(__builtin_ctzll(dm));
                    UINT count = 0;
                    while (start + count < 64 && (dm & (1ull << (start + count)))) ++count;
                    cmd->SetComputeRoot32BitConstants(i, count, &(*r.const_vals[i])[start], start);
                    const uint64_t run = (count == 64) ? ~0ull : ((1ull << count) - 1ull);
                    dm &= ~(run << start);
                }
            }
        }
    }
    if (s->so_last && s->so_set && s->state_object) {
        ID3D12GraphicsCommandList4* cl4 = nullptr;
        if (SUCCEEDED(cmd->QueryInterface(kIID_List4, reinterpret_cast<void**>(&cl4))) && cl4) {
            cl4->SetPipelineState1(s->state_object);
            cl4->Release();
        }
    } else if (s->pso_set && s->pso) {
        cmd->SetPipelineState(s->pso);
    }
    --record_depth;
    return true;
}

}  // namespace openrr::pe
