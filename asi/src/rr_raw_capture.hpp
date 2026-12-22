// SPDX-License-Identifier: MIT
#pragma once

// Self-contained D3D12 Raw NGX-DLSSD diagnostic capturer (zero Vulkan / Engine dependencies).
// Shared by OtterRR.asi (CaptureFormat = raw_ngx) and standalone ngx_raw_capture.asi (NV reference).

#include "rr_d3d12_barrier_state.hpp"
#include "rr_ngx_abi.hpp"
#include "rr_raw_capture_common.hpp"

#include <d3d12.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace openrr::rawcap {

inline constexpr uint32_t kRawCapRing = 4u;
inline constexpr uint32_t kRawCapDefaultFrames = 16u;
inline constexpr uint32_t kRawCapMinFrames = 1u;
inline constexpr uint32_t kRawCapMaxFrames = 60u;
inline constexpr uint64_t kRawCapDefaultMinFreeBytes = 5ull * 1024ull * 1024ull * 1024ull;
inline constexpr uint32_t kRawCapDefaultWaitTimeoutMs = 5000u;
inline constexpr const char* kRawCapDefaultHotkey = "F9";

struct RawCaptureConfig {
    bool enabled = false;
    std::string dir;                          // empty or "auto" -> %LOCALAPPDATA%\OpenRR\captures\<ExeName>
    int frames = int(kRawCapDefaultFrames);   // clamped to [1, 60]
    int ref_mode = 0;                         // 0=inputs only, 1=first+last output ref, 2=all frames output ref
    bool force_reset_f0 = false;              // explicit opt-in only; CaptureRef never mutates host params
    std::string hotkey = kRawCapDefaultHotkey;
    uint64_t min_free_bytes = kRawCapDefaultMinFreeBytes;
    uint32_t wait_timeout_ms = kRawCapDefaultWaitTimeoutMs;
    bool poll_hotkey = true;                  // set false in unit tests driving trigger_clip() directly
    bool beep_enabled = true;                 // set false in headless unit tests
    bool full_resource = false;               // when true, keep full texture extent rather than subrect crop
};

struct ParsedHotkey {
    std::vector<uint8_t> vks;
    std::string canonical;
    bool used_fallback = false;
};

struct TextureRoleDef {
    const char* role;
    const char* ngx_key;
    const char* subrect_x_key; // nullptr -> inherits color/motion/none per NGX spec (logged explicitly)
    const char* subrect_y_key;
    bool is_output;
    bool inherit_color_subrect;
    bool inherit_motion_subrect;
};

// Complete known DLSSD texture role registry (40 input roles + Output).
const std::vector<TextureRoleDef>& known_texture_roles();

struct ScalarParamDef {
    const char* ngx_key;
    bool want_float;
    bool want_uint;
    bool want_int;
};

const std::vector<ScalarParamDef>& known_eval_scalar_params();
const std::vector<const char*>& known_create_scalar_params();
const std::vector<const char*>& known_create_preset_keys();

struct BarrierResourceEntry {
    ID3D12Resource* resource = nullptr;
    bool is_output = false;
};

struct ActiveFrameToken {
    bool active = false;
    bool force_reset_f0 = false;
    int slot_index = -1;
    uint32_t clip_id = 0;
    uint32_t clip_frame = 0;
    uint32_t generation = 0;
    bool want_output_pixels = false;
    bool sentinel_written = false;
    ID3D12GraphicsCommandList* cmd = nullptr;
    ID3D12Resource* output_res = nullptr;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT output_fp{};
    D3D12_BOX output_box{};
    bool output_use_box = false;
};

// Pure helpers exposed for unit testing.
ParsedHotkey parse_hotkey(const std::string& spec);
bool is_depth_stencil_format(DXGI_FORMAT fmt) noexcept;
uint32_t dxgi_plane0_bpp(DXGI_FORMAT fmt) noexcept;
bool is_block_compressed_format(DXGI_FORMAT fmt) noexcept;
std::string resolve_capture_dir(const std::string& configured_dir);
bool reserve_exclusive_raw_clip_dir(const std::string& base_dir, uint32_t& next_clip_id,
                                    uint32_t& out_clip_id, std::string& out_dir_u8);
std::vector<BarrierResourceEntry> dedup_barrier_resources(const std::vector<BarrierResourceEntry>& in);

// Pure D3D12 resource helpers (reusable in replay/tests).
std::string format_adapter_info_json(ID3D12Device* dev);

class RawNgxCapturer {
public:
    using LogCb = void (*)(const char* msg);

    RawNgxCapturer();
    ~RawNgxCapturer();
    RawNgxCapturer(const RawNgxCapturer&) = delete;
    RawNgxCapturer& operator=(const RawNgxCapturer&) = delete;

    void set_log_cb(LogCb cb);
    void configure(const RawCaptureConfig& cfg);
    bool is_enabled() const noexcept;
    bool is_busy() const noexcept;
    bool has_pending_gpu() const noexcept;

    // Built-in command list / allocator / queue lifecycle tracking for safe readback retirement.
    void note_list_reset(ID3D12GraphicsCommandList* cl, ID3D12CommandAllocator* alloc);
    void note_list_released(ID3D12GraphicsCommandList* cl);
    void note_allocator_reset(ID3D12CommandAllocator* alloc);
    void note_allocator_released(ID3D12CommandAllocator* alloc);
    void note_command_lists_executed(ID3D12CommandQueue* queue, uint32_t num_lists,
                                     ID3D12CommandList* const* lists);
    void note_legacy_barrier(ID3D12GraphicsCommandList* cl, const D3D12_RESOURCE_BARRIER& b);
    void note_enhanced_barrier(ID3D12GraphicsCommandList* cl, const D3D12_TEXTURE_BARRIER& b);

    // Programmatic clip trigger (bypasses hotkey polling; useful for tests).
    bool request_clip(const std::string& reason = "api");

    // Signal an active clip as rejected due to unsupported path (emits log + optional double-low beep).
    void notify_unsupported_path(const char* where);

    // Call on D3D12 CreateFeature (captures immutable session create metadata for owner_key).
    void on_create_feature(ID3D12Device* dev, const NVSDK_NGX_Parameter& params,
                           const char* recorder_label, const char* hooked_module_path = nullptr,
                           const char* hooked_module_version = nullptr,
                           bool missed_create = false, uint64_t owner_key = 0);

    // Call BEFORE fill_d3d12_frame() / native EvaluateFeature.
    // Never mutates host `params`. When owner_key != 0, binds/locks clip to that owner handle.
    bool begin_evaluate(ID3D12GraphicsCommandList* cmd, const NVSDK_NGX_Parameter& params,
                        ID3D12Device* dev, uint64_t engine_frame,
                        const char* effective_meta_json, ActiveFrameToken& out_token,
                        uint64_t owner_key = 0);

    // Call AFTER EvaluateFeature / OnrRrRecordD3d12 returns.
    // Re-queries Output barrier after Evaluate; aborts clip if requested output cannot be copied safely.
    void end_evaluate(ID3D12GraphicsCommandList* cmd, const NVSDK_NGX_Parameter& params,
                      ActiveFrameToken& token, bool eval_accepted,
                      const char* abort_reason = nullptr);

    // Flush active clip only if owned by owner_key (0 matches any owner).
    void flush_if_owner(uint64_t owner_key, bool allow_force_release_for_device_destroy = false);

    // Mark clip incomplete when session metadata (CreateFeature) was missed or feature was released mid-clip.
    void abort_active_clip(const char* reason);

    // Drain writer thread (bounded wait; never frees unretired GPU memory unless device is destroyed).
    void flush_and_shutdown(bool allow_force_release_for_device_destroy = false);

    // For unit tests: inspect last clip dir and quarantined slot count.
    std::string last_clip_dir() const;
    size_t quarantined_slot_count() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace openrr::rawcap
