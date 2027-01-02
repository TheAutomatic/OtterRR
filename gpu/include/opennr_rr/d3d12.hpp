// SPDX-License-Identifier: MIT
// The kernels on a D3D12 device, recorded into someone else's command list (FASE10-D3D12-RUNTIME.md). The pipeline
// ELF the AMD Vulkan driver builds for our SPIR-V is handed to the AMD D3D12 driver through its extension interface
// (IAmdExtD3DDevice5::CreateComputePipelineFromElf) with the push constants moved to root constants; buffers are
// reached by GPU virtual address as in Vulkan, so no descriptor heap is bound.
#pragma once
#include "opennr_rr/vk.hpp"

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12CommandAllocator;
struct ID3D12GraphicsCommandList;
struct ID3D12Fence;
struct ID3D12RootSignature;
struct ID3D12CommandSignature;
struct ID3D12QueryHeap;
struct ID3D12DescriptorHeap;
struct ID3D12Resource;
struct IUnknown;

namespace onr {

// Root constants of every kernel: push constant dwords 3..60 at their Vulkan user data entries 4..61, then dwords
// 0..2, then entry 65 (descriptor set 0, unused here). See patch_elf.
constexpr uint32_t kRootDwords = 62;
constexpr uint32_t kMaxPushBytes = 61 * 4;

// Vulkan pipeline ELF -> the D3D12 user data layout above. Throws when the ELF does not fit the scheme.
std::vector<uint8_t> patch_elf(const std::vector<uint8_t>& vk_elf);
// threadgroup dimensions from the ELF's metadata
void elf_threads(const std::vector<uint8_t>& elf, uint32_t t[3]);
// push constants -> the kRootDwords root constants
void root_constants(const void* push, uint32_t size, uint32_t* rc);

// Creates a root-constants carrier root signature directly on the native ID3D12Device obtained via a
// temporary ID3D12Heap::GetDevice(), bypassing device wrappers (e.g. ReShade + RenoDX) that rewrite
// CreateRootSignature layouts. Never falls back to dev->CreateRootSignature().
bool create_carrier_root_signature(ID3D12Device* dev, uint32_t dwords, ID3D12RootSignature** out_rs,
                                   std::string* err = nullptr);

// Unwraps ReShade/wrapper proxy objects to the underlying native D3D12 interface (always returns an
// owned COM reference that the caller must Release(), or nullptr if input is nullptr).
// allow_heap_fallback: when QueryInterface(ReShade IID_UnwrappedObject) does not unwrap a device
// (e.g. older ReShade < 6.7), fall back to a temporary ID3D12Heap::GetDevice().
ID3D12Device* unwrap_d3d12_device(ID3D12Device* dev, bool allow_heap_fallback = true);
ID3D12GraphicsCommandList* unwrap_d3d12_command_list(ID3D12GraphicsCommandList* cl);

// Game-side command allocator reset retirement tracking (Item #3 & #4)
void d3d12_note_list_reset(ID3D12GraphicsCommandList* cl, ID3D12CommandAllocator* alloc);
void d3d12_note_list_released(ID3D12GraphicsCommandList* cl);
void d3d12_note_allocator_reset(ID3D12CommandAllocator* alloc);
void d3d12_note_allocator_released(ID3D12CommandAllocator* alloc);
bool d3d12_host_tracked();
#ifdef OPENRR_TEST_HOOKS
void d3d12_test_set_host_tracked(bool tracked);
#endif

class D3dDevice : public Gpu {
public:
    static constexpr uint32_t kSlots = 64;         // recordings in flight (0..kGameSlots-1 game lists, kOwnSlot own_)
    static constexpr uint32_t kGameSlots = kSlots - 1;
    static constexpr uint32_t kOwnSlot = kSlots - 1;
    static constexpr uint64_t kUntrackedAge = 10;
    static constexpr uint32_t kOverflowDescSlots = 64;
    static constexpr uint32_t kSlotQueries = 192;  // timestamps per recording
    static constexpr uint32_t kSlotViews = 26;     // set 0 of the d3d_ kernels per recording (816 B <= 832 B): b0 SAMPLED[16]@0, b1 STORAGE[3]@512, b2 SAMPLED[6]@608, b3 SAMPLER[1]@800
    static constexpr uint32_t kTableViews = 17;    // unified LLPC & RADV/ACO set 0 (528 B <= 544 B): b0 SAMPLED[8]@0, b1 STORAGE[8]@256, b2 SAMPLER[1]@512
    static constexpr uint32_t kSlotStride = kSlotViews + kTableViews;

    ~D3dDevice() override;
    // dev: the game's device (kept referenced). compiler: the Vulkan device on the same adapter that builds the
    // pipeline ELFs (outlives this one). cache_dir: where built ELFs are kept between runs (empty: no cache).
    bool init(ID3D12Device* dev, Device* compiler, const std::wstring& cache_dir, std::string& err);
    ID3D12Device* d3d() const { return dev_; }
    uint64_t bytes() const { return bytes_; }
    uint64_t peak_bytes() const { return peak_bytes_; }
    bool vram(uint64_t& used, uint64_t& budget) const;
    uint64_t timestamp_frequency() const { return ts_freq_; }
    // ELFs taken from the cache / built since init
    uint32_t cache_hits() const { return hits_; }
    uint32_t cache_misses() const { return misses_; }
    const std::wstring& cache_dir() const { return cache_; }
    void set_rs_pso(bool on);
    bool rs_pso() const { return rs_pso_; }
    uint32_t plain_psos() const { return plain_; }
    void set_compiler(bool aco, bool strict = false);
    void set_compiler_log(std::function<void(const std::string&)> log) { compiler_log_ = std::move(log); }

    // Recording into cl until unbind(): ring slot `slot` (upload memory, timestamps). unbind resolves the timestamps.
    uint64_t bind(ID3D12GraphicsCommandList* cl, uint32_t slot);
    void unbind();
    uint32_t bound_slot() const { return slot_; }
    bool using_overflow() const { return using_overflow_; }
    bool all_retired();
    struct RetireDiag {
        uint32_t busy_slots = 0;
        uint32_t busy_overflow = 0;
        uint32_t grave = 0;
        bool tracked = false;
    };
    RetireDiag retire_diag() const;
    ID3D12GraphicsCommandList* list() const { return cl_; }
    // views of the game's textures in the bound recording's descriptor table (set 0 of the d3d_ kernels, its low
    // address in root constant 61). False without a table: the descriptor size is not the 32 bytes the ELFs assume.
    bool views() const { return heap_ != nullptr; }
    void srv(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format);
    void uav(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format);
    // Write Knife 3 history RW-image views into the bound recording's views table (slots 17..25):
    // slot 17 (b1[1]) = pmv2_uav; slot 18 (b1[2]) = tl_uav (optional);
    // slots 19..23 (b2[0..4]) = srvs[0..4]; slot 24 (b2[5]) = tl_srv (optional); slot 25 (b3 @ 800) = tex_smp_.
    void write_views_hist(const Image* const srvs[5], const Image& pmv2_uav,
                          const Image* tl_srv = nullptr, const Image* tl_uav = nullptr);
    // the slot's timestamps once its list ran (ticks of timestamp_frequency()); false while they are not written yet
    bool read_stamps(uint32_t slot, std::vector<uint64_t>& ts);
    // a list of its own on a queue of its own (create-time work and tests): begin_own(), recording, submit_own()
    void begin_own();
    void submit_own();
    bool stuck() const { return stuck_.load(std::memory_order_acquire); }
    // texture <-> buffer copies on the bound list; states are the texture's (left as given)
    void copy_texture_to_buffer(ID3D12Resource* tex, uint32_t state, const Buffer& dst, uint64_t off, uint32_t pitch, uint32_t x, uint32_t y,
                                uint32_t w, uint32_t h);
    // every resource / copy of one batch with one barrier each way
    struct TexCopy { ID3D12Resource* tex; uint32_t state; uint64_t off; uint32_t pitch, x, y; };
    void copy_textures_to_buffer(const TexCopy* c, uint32_t n, const Buffer& dst);
    void copy_buffer_to_texture(const Buffer& src, uint32_t pitch, ID3D12Resource* tex, uint32_t state, uint32_t x, uint32_t y, uint32_t w,
                                uint32_t h);

    Buffer create(VkDeviceSize size) override;
    Buffer create_unzeroed(VkDeviceSize size) override;
    bool creates_zeroed_buffers() const override { return true; }
    void destroy(Buffer& b) override;
    Buffer create_readback(VkDeviceSize size, void** map) override;
    void destroy_readback(Buffer& b) override;
    void destroy_raw(IUnknown* u) { bury(u); }
    void upload(const Buffer& b, const void* src, VkDeviceSize size, VkDeviceSize off = 0) override;
    void download(const Buffer& b, void* dst, VkDeviceSize size, VkDeviceSize off = 0) override;
    void fill(const Buffer& b, uint32_t value) override;
    void begin_batch() override;
    void end_batch() override;
    Kernel load(const std::string& spv_path, uint32_t subgroup = 0) override;
    void destroy(Kernel& k) override;
    void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) override;
    void dispatch_indirect(const Kernel& k, const void* push, uint32_t push_size, const Buffer& args, VkDeviceSize off = 0) override;
    void fill(const Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) override;
    void fill_async(const Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) override;
    void update(const Buffer& b, VkDeviceSize off, VkDeviceSize size, const void* data) override;
    void begin_staged_batch();
    void end_staged_batch();
    void abort_staged_batch();
    void copy_recorded(const Buffer& src, VkDeviceSize src_off, const Buffer& dst, VkDeviceSize dst_off, VkDeviceSize size) override;
    uint64_t recording_serial() const override { return current_serial_; }
    bool recording_tracked(uint64_t serial) override;
    bool recording_retired(uint64_t serial) override;
    bool device_lost() const override;
    void barrier() override;
    void barrier_wide() override { barrier(); }
    // per_dispatch: a timestamp before and after every dispatch too (measurements; serialises them)
    void set_stamps(bool per_dispatch) { per_dispatch_ = per_dispatch; }
    void stamp() override;
    uint32_t queries() const override { return nquery_; }
    std::vector<std::string> stamp_names;   // per_dispatch: the kernel of each stamped dispatch, this recording
    // The sampled images of the other kernels' set 0 (the fast post's history taps): a linear image over a buffer,
    // its descriptor taken from a Vulkan device of its own (VK_EXT_descriptor_buffer) with the base address moved to
    // the D3D12 buffer, in a table of the heap. init_sampler checks where the address sits in the descriptor; without
    // it alias_image returns an empty image and the post blends by hand.
    bool init_sampler(std::string& why);
    bool sampler_ready() const { return srd_ok_; }
    void sampler_off() { srd_ok_ = false; for (auto& b : tex_smp_) b = 0; srd_.reset(); ++table_gen_; }
    Image alias_image(const Buffer& b, uint32_t w, uint32_t h, VkFormat fmt, uint32_t bpp) override;
    bool supports_rw_image(VkFormat fmt) const override;
    bool format_supports_shader_load(uint32_t dxgi_fmt) const;
    bool format_supports_typed_uav_store(uint32_t dxgi_fmt) const;
#ifdef OPENRR_TEST_HOOKS
    uint64_t format_query_count_for_test() const;
    const std::string& driver_key_for_test() const { return driver_key_; }
#endif
    Image create_rw_image(uint32_t w, uint32_t h, VkFormat fmt) override;
    void destroy(Image& i) override;
    VkSampler sampler(bool linear, bool unnormalized) override;
    void destroy(VkSampler) override {}
    void set_texture(uint32_t slot, const Image& i, VkSampler s) override;
    void set_storage_image(uint32_t slot, const Image& i) override;
    void transition_rw_image(Image& i, bool for_write) override;
    void transition_rw_images(Image* const* imgs, const bool* for_write, uint32_t n);
    void barrier_and_transition_rw_images(Image* const* imgs, const bool* for_write, uint32_t n);

private:
    friend struct D3dTestAccess;
    friend struct D3dRuntimeTraceAccess;
    std::function<void(const Kernel&, const void*, uint32_t, uint32_t, uint32_t, uint32_t, bool)> dispatch_trace_;
    std::function<void(const Kernel&, const void*, uint32_t, uint32_t, uint32_t, uint32_t)> dispatch_probe_;
    std::map<uint64_t, Buffer> probe_buffers_;
    std::function<void(const std::string&)> compiler_log_;
    std::vector<uint8_t> elf_of(const std::string& spv_path, uint32_t subgroup);
    void bind_kernel(const Kernel& k, const void* push, uint32_t push_size);
    void fill_impl(const Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value, bool sync);
    void staged(const Buffer& b, uint64_t off, uint64_t size, const void* data, uint32_t fill_value, bool is_fill);
    void flush_staged_batch();
    bool wait_own();

    ID3D12Device* dev_ = nullptr;
    void* ext_ = nullptr;   // IAmdExtD3DDevice5
    void* adapter3_ = nullptr; // IDXGIAdapter3 (cached in init for low-overhead VRAM queries)
    Device* compiler_ = nullptr;
    std::wstring cache_;
    std::string driver_key_;
    ID3D12RootSignature* rs_ = nullptr;
    ID3D12CommandSignature* dispatch_sig_ = nullptr;
    ID3D12CommandQueue* q_ = nullptr;
    ID3D12CommandAllocator* ca_ = nullptr;
    ID3D12GraphicsCommandList* own_ = nullptr;
    ID3D12Fence* fence_ = nullptr;
    uint64_t fv_ = 0;
    std::atomic<bool> stuck_{false};   // an own-queue list did not finish in 10 s: keep its allocator and in-flight buffers alive
    std::atomic<bool> signal_failed_{false}; // q_->Signal() failed after ExecuteCommandLists: fv_ cannot prove completion
    struct SlotState {
        uint64_t serial = 0;
        bool own = false;
        uint64_t own_fv = 0;
        uint32_t query_count = 0;
        ID3D12CommandAllocator* alloc = nullptr;
        uint64_t alloc_epoch = 0;
        bool warned = false;
    };
    struct OverflowUpload {
        uint64_t serial = 0;
        uint32_t desc_slot = 0;
        ID3D12Resource* ring = nullptr;
        uint8_t* map = nullptr;
        ID3D12QueryHeap* qh = nullptr;
        ID3D12Resource* qrb = nullptr;
        volatile uint64_t* done = nullptr;
        bool has_query = false;
        ID3D12CommandAllocator* alloc = nullptr;
        uint64_t alloc_epoch = 0;
        bool warned = false;
    };
    struct Grave {
        std::vector<uint64_t> wait_serials;
        IUnknown* obj = nullptr;
    };
    ID3D12Resource* ring_ = nullptr;   // upload heap, kSlots regions
    uint8_t* ring_map_ = nullptr;
    ID3D12Resource* cur_ring_ = nullptr;
    uint8_t* cur_ring_map_ = nullptr;
    uint64_t ring_off_ = 0, ring_end_ = 0;
    volatile uint64_t* done_map_ = nullptr;
    SlotState slots_[kSlots] = {};
    std::vector<OverflowUpload> overflow_;
    uint32_t active_overflow_idx_ = UINT32_MAX;
    uint64_t current_serial_ = 0;
    bool using_overflow_ = false;
    ID3D12QueryHeap* qh_ = nullptr;
    ID3D12Resource* qrb_ = nullptr;    // readback of the timestamps
    uint64_t ts_freq_ = 1;
    ID3D12GraphicsCommandList* cl_ = nullptr;
    uint32_t slot_ = 0, desc_slot_ = 0, overflow_cursor_ = 0, nquery_ = 0;
    ID3D12DescriptorHeap* heap_ = nullptr;
    uint64_t heap_cpu_ = 0, heap_gpu_ = 0;
    uint32_t desc_lo_ = 0;             // root constant 61 of the bound recording (d3d_ kernels)
    uint32_t table_lo_ = 0;            // root constant 61 of the others (per-slot unified snapshot)
    uint64_t table_gen_ = 1;
    uint64_t slot_table_gen_[kSlots + kOverflowDescSlots] = {};
    bool bound_rc61_valid_ = false;
    uint32_t bound_rc61_ = 0;
    bool aco_enabled_ = false;
    bool aco_strict_ = false;
    bool rs_pso_ = true;
    uint32_t plain_ = 0;
    uint8_t tex_table_[8][48] = {};
    uint8_t tex_smp_[16] = {};
    struct RwView { ID3D12Resource* res = nullptr; uint32_t fmt = 0; };
    RwView rw_srv_[8] = {};
    RwView rw_uav_[8] = {};
    void write_sampled_tables(uint64_t base_desc);
    std::unique_ptr<Device> srd_;      // descriptors of linear images (alias_image)
    bool srd_ok_ = false;
    std::map<uint64_t, std::array<uint8_t, 48>> images_;
    uint64_t next_image_ = 1;
    bool dirty_ = false;               // a dispatch since the last barrier
    bool per_dispatch_ = false;
    const Kernel* bound_ = nullptr;
    Kernel clear_range_{};
    bool batch_ = false;
    bool batch_dirty_ = false;
    struct PendingStagedCopy {
        ID3D12Resource* res = nullptr;
        uint64_t dst_off = 0;
        uint64_t ring_off = 0;
        uint64_t size = 0;
    };
    bool staged_batch_ = false;
    std::vector<PendingStagedCopy> staged_pending_;
    std::mutex own_m_;
    uint32_t hits_ = 0, misses_ = 0;
    std::vector<Grave> grave_;
    uint64_t binds_ = 0;
    uint64_t bytes_ = 0;
    uint64_t peak_bytes_ = 0;
    bool slot_retired(SlotState& s, uint32_t idx);
    bool overflow_retired(OverflowUpload& o);
    bool serial_retired(uint64_t serial);
    void reap(bool all = false);
    void bury(IUnknown* u);

    struct CachedD3dFmt {
        bool ok = false;
        uint32_t s1 = 0;
        uint32_t s2 = 0;
    };
    mutable std::mutex fmt_cache_m_;
    mutable ID3D12Device* fmt_cache_dev_ = nullptr;
    mutable std::unordered_map<uint32_t, CachedD3dFmt> fmt_cache_;
#ifdef OPENRR_TEST_HOOKS
    mutable uint64_t fmt_query_count_ = 0;
    uint64_t sampled_table_writes_ = 0;
    uint64_t root_const_dwords_ = 0;
    uint64_t rc61_writes_ = 0;
#endif
    bool query_format_support(uint32_t dxgi_fmt, uint32_t& s1, uint32_t& s2) const;
};

}  // namespace onr
