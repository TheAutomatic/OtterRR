// SPDX-License-Identifier: MIT
#pragma once

#include "opennr_rr/d3d12.hpp"
#include "rr_d3d12_barrier_state.hpp"

#include <d3d12.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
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

struct DirectCmdSigInfo {
    uint8_t pipeline_kind = 0; // 1 = graphics, 2 = compute
    bool touches_compute_root = false;
    uint64_t view_clear_mask = 0;
    uint8_t view_clear_kind[64]{};
    uint64_t const_clear_param_mask = 0;
    uint64_t const_clear_dword_mask[64]{};
};

inline void apply_cmd_sig_to_root(DirectRootArgs& r, const DirectCmdSigInfo* sig) {
    if (!sig) return;
    for (UINT i = 0; i < 64; ++i) {
        if (sig->view_clear_mask & (1ull << i)) {
            r.clear_root_view(i, sig->view_clear_kind[i]);
        }
        if (sig->const_clear_param_mask & (1ull << i)) {
            const uint64_t dm = sig->const_clear_dword_mask[i];
            for (UINT off = 0; off < 64; ++off) {
                if (dm & (1ull << off)) r.constant(i, off, 0u);
            }
        }
    }
}

// Pointer-stable deque pool + epoch-guarded TLS cache for ExecuteIndirect command signatures.
class DirectCmdSigTable {
public:
    DirectCmdSigTable() : instance_id_(next_instance_id().fetch_add(1, std::memory_order_relaxed)) {}

    void register_sig(void* sig, const D3D12_COMMAND_SIGNATURE_DESC* desc) {
        if (!sig || !desc) return;
        DirectCmdSigInfo info{};
        if (desc->pArgumentDescs && desc->NumArgumentDescs > 0) {
            for (UINT i = 0; i < desc->NumArgumentDescs; ++i) {
                const D3D12_INDIRECT_ARGUMENT_DESC& a = desc->pArgumentDescs[i];
                switch (static_cast<uint32_t>(a.Type)) {
                    case 0:  // D3D12_INDIRECT_ARGUMENT_TYPE_DRAW
                    case 1:  // D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED
                    case 3:  // D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW
                    case 4:  // D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW
                    case 10: // D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH
                        info.pipeline_kind = 1;
                        break;
                    case 2: // D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH
                    case 9: // D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS
                        info.pipeline_kind = 2;
                        break;
                    case 5:  // D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT
                    case 11: // D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT
                    {
                        const UINT idx = a.Constant.RootParameterIndex;
                        const UINT off = a.Constant.DestOffsetIn32BitValues;
                        const UINT cnt = (static_cast<uint32_t>(a.Type) == 11) ? 1u : a.Constant.Num32BitValuesToSet;
                        if (idx < 64 && off < 64 && cnt > 0) {
                            info.const_clear_param_mask |= (1ull << idx);
                            for (UINT k = 0; k < cnt && (off + k) < 64; ++k) {
                                info.const_clear_dword_mask[idx] |= (1ull << (off + k));
                            }
                        }
                        break;
                    }
                    case 6: { // D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW
                        const UINT idx = a.ConstantBufferView.RootParameterIndex;
                        if (idx < 64) {
                            info.view_clear_mask |= (1ull << idx);
                            info.view_clear_kind[idx] = 2;
                        }
                        break;
                    }
                    case 7: { // D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
                        const UINT idx = a.ShaderResourceView.RootParameterIndex;
                        if (idx < 64) {
                            info.view_clear_mask |= (1ull << idx);
                            info.view_clear_kind[idx] = 3;
                        }
                        break;
                    }
                    case 8: { // D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW
                        const UINT idx = a.UnorderedAccessView.RootParameterIndex;
                        if (idx < 64) {
                            info.view_clear_mask |= (1ull << idx);
                            info.view_clear_kind[idx] = 4;
                        }
                        break;
                    }
                    default:
                        break;
                }
            }
        }
        info.touches_compute_root = (info.pipeline_kind == 2) &&
                                    (info.view_clear_mask != 0 || info.const_clear_param_mask != 0);
        std::lock_guard<std::mutex> lock(mutex_);
        pool_.push_back(info);
        map_[sig] = &pool_.back();
        epoch_.fetch_add(1, std::memory_order_release);
    }

    void apply_execute_indirect(DirectListState* s, void* sig) const {
        if (!s) return;
        if (!sig) {
            s->unknown = true;
            return;
        }
        struct CmdSigTlsSlot {
            void* key = nullptr;
            const DirectCmdSigInfo* info = nullptr;
            bool filled = false;
        };
        struct CmdSigTlsCache {
            uint64_t owner_id = 0;
            uint64_t epoch = 0;
            CmdSigTlsSlot slots[8]{};
        };
        thread_local CmdSigTlsCache tls_cache;

        const uint64_t cur_epoch = epoch_.load(std::memory_order_acquire);
        if (tls_cache.owner_id != instance_id_ || tls_cache.epoch != cur_epoch) {
            tls_cache.owner_id = instance_id_;
            tls_cache.epoch = cur_epoch;
            for (auto& slot : tls_cache.slots) slot = {};
        }

        const size_t idx = (reinterpret_cast<uintptr_t>(sig) >> 4) & 7u;
        CmdSigTlsSlot& slot = tls_cache.slots[idx];
        const DirectCmdSigInfo* info = nullptr;
        if (slot.filled && slot.key == sig) {
            info = slot.info;
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            const uint64_t locked_epoch = epoch_.load(std::memory_order_relaxed);
            if (tls_cache.owner_id != instance_id_ || tls_cache.epoch != locked_epoch) {
                tls_cache.owner_id = instance_id_;
                tls_cache.epoch = locked_epoch;
                for (auto& sl : tls_cache.slots) sl = {};
            }
            auto it = map_.find(sig);
            if (it != map_.end()) info = it->second;
            tls_cache.slots[idx] = {sig, info, true};
        }

        if (!info) {
            s->unknown = true;
            return;
        }
        if (!info->touches_compute_root) return;
        apply_cmd_sig_to_root(s->compute_root, info);
    }

private:
    static std::atomic<uint64_t>& next_instance_id() {
        static std::atomic<uint64_t> counter{1};
        return counter;
    }

    uint64_t instance_id_ = 0;
    mutable std::mutex mutex_;
    std::deque<DirectCmdSigInfo> pool_;
    std::unordered_map<void*, const DirectCmdSigInfo*> map_;
    std::atomic<uint64_t> epoch_{1};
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
