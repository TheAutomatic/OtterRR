// SPDX-License-Identifier: MIT
// OpenNrRrRuntime.dll: the rr2 network (gpu/ library) behind the C interface of opennr_rr_api.h, on a Vulkan device
// of its own on the game's adapter. The game's textures are copied into a shared D3D12 buffer on the game's list,
// the network reads them there through Vulkan, and writes the result into a second shared buffer the game's list
// copies into its output texture. A shared fence pair orders the two queues. ABI 2 splits the network's submit at
// the denoised image (EnqueueNetwork / EnqueuePost) so the host can edit it on the game's queue in between.
// ABI 4, D3D12 backend: the same kernels (the Vulkan driver's pipeline ELFs) on the game's device, recorded into the
// game's list by Record / RecordPost; the Vulkan device then only builds the ELFs (and is the fallback).
// ABI 5, Vulkan host backend: a Vulkan game's own device (set up at its vkCreateDevice by PrepareVkDevice), the frame
// recorded into the game's command buffer by RecordVk.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef ONR_RR_BUILDING
#define ONR_RR_BUILDING
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <share.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "opennr_rr/d3d12.hpp"
#include "opennr_rr/engine.hpp"
#include "opennr_rr/gpu_arch.hpp"
#include "rr_pal_binary.hpp"
#include "w64_abi.hpp"
#include "selftest_mark.hpp"
#include "opennr_rr_api.h"
#include "vk_host.hpp"
#include "aco_runtime_trace.hpp"
#ifdef ONR_RR_STATIC
extern "C" void rr_vk_load(void);
#include "rr_pe_log.hpp"
#include "rr_d3d12_record.hpp"
#endif

using namespace onr;

#ifdef OPENRR_TEST_HOOKS
struct OnrTestFrameDiag {
    int ran_ingest = 0;
    int direct_in = 0;
    int direct_out = 0;
    int direct_buf_out = 0;
    int tl_view = 0;
    int sss_view = 0;
    int dm_view = 0;
    int network = 0;
    uint64_t out16_bytes = 0;
    int reset = 0;
};
#endif

namespace {

thread_local char t_error[1024] = {};

// contexts alive in the process. The flow kernels' windows spin on row flags, which only holds while one network runs
// at a time: two of them on two queues can fill the GPU with waiting windows whose producers never get launched (a
// GPU hang; Indiana Jones creates a second, small feature for another view). With more than one context every level
// keeps its barrier, and on a Vulkan game's device always (its features come and go with others in flight).
// ONR_RR_FLOW=0: never, =1: always (measurements).
std::atomic<int> g_live{0};
inline bool flow_env_enabled() {
    const char* e = getenv("ONR_RR_FLOW");
    return e && strcmp(e, "0") != 0;
}

std::string memory_first(const std::string& what) {
    static constexpr const char* kCodes[] = {
        "(0x8007000e)", "failed (-1)", "failed (-2)", "bad allocation", "bad_alloc"
    };
    const size_t plen = std::strlen(ONR_RR_OUT_OF_MEMORY);
    if (what.rfind(ONR_RR_OUT_OF_MEMORY, 0) == 0) return what;
    if (what.find(ONR_RR_OUT_OF_MEMORY) != std::string::npos) {
        std::string cleaned = what;
        for (size_t pos = cleaned.find(ONR_RR_OUT_OF_MEMORY); pos != std::string::npos;
             pos = cleaned.find(ONR_RR_OUT_OF_MEMORY, pos)) {
            cleaned.erase(pos, plen);
        }
        return std::string(ONR_RR_OUT_OF_MEMORY) + cleaned;
    }
    for (const char* code : kCodes) {
        if (what.find(code) != std::string::npos) return ONR_RR_OUT_OF_MEMORY + what;
    }
    return what;
}

std::string exception_what(const std::exception& e) {
    const std::string w = e.what() ? e.what() : "";
    if (dynamic_cast<const std::bad_alloc*>(&e))
        return w.rfind(ONR_RR_OUT_OF_MEMORY, 0) == 0 ? w : (std::string(ONR_RR_OUT_OF_MEMORY) + (w.empty() ? "bad_alloc" : w));
    return memory_first(w);
}

void check_hr(HRESULT hr, const char* what) {
    if (SUCCEEDED(hr)) return;
    char b[200];
    snprintf(b, sizeof b, "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
    throw std::runtime_error(b);
}

void check_vk(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
}

int32_t fail(int32_t code, const std::string& what) {
    std::snprintf(t_error, sizeof(t_error), "%s", memory_first(what).c_str());
    return code;
}

std::wstring module_dir() {
    HMODULE m = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&module_dir), &m);
    wchar_t p[MAX_PATH] = {};
    GetModuleFileNameW(m, p, MAX_PATH);
    return std::filesystem::path(p).parent_path().wstring();
}

std::string utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

void copy_str(char* dst, size_t n, const std::string& s) {
    if (!n) return;
    size_t k = std::min(n - 1, s.size());
    memcpy(dst, s.data(), k);
    dst[k] = 0;
}

class Log {
public:
    ~Log() { close(); }
    void open(const std::wstring& path, bool new_session = false) {
#ifdef ONR_RR_STATIC
        // The plugin's own logger (rr_pe_log) owns openrr::pe::log_path() (beside OptiScaler in
        // game, or beside the module when loaded standalone); a host-specified path (the bench's
        // per-run log) is still written here, so every consumer keeps its file contract.
        auto norm = [](std::string s) {
            for (char& ch : s) if (ch == '/') ch = '\\';
            return s;
        };
        if (path == module_dir() + L"\\OtterRR.log" ||
            _stricmp(norm(utf8(path)).c_str(), norm(openrr::pe::log_path()).c_str()) == 0) {
            std::lock_guard l(m_);
            if (new_session && f_) fclose(f_), f_ = nullptr;
            return;
        }
#endif
        std::lock_guard l(m_);
        if (new_session && f_) fclose(f_), f_ = nullptr;
        if (!f_) f_ = _wfsopen(path.c_str(), L"a", _SH_DENYNO);
    }
    void flush() {
#ifdef ONR_RR_STATIC
        openrr::pe::flush_log();
#endif
        std::lock_guard l(m_);
        if (f_) fflush(f_);
    }
    void close() {
        std::lock_guard l(m_);
        if (f_) fclose(f_), f_ = nullptr;
    }
    void operator()(const char* fmt, ...) {
        char b[4096];
        va_list a;
        va_start(a, fmt);
        vsnprintf(b, sizeof b, fmt, a);
        va_end(a);
#ifdef ONR_RR_STATIC
        // everything also goes to the plugin's crash-watch trail
        {
            size_t len = std::strlen(b);
            while (len > 0 && (b[len - 1] == '\n' || b[len - 1] == '\r')) b[--len] = '\0';
            openrr::pe::log("%s", b);
        }
#endif
        SYSTEMTIME t;
        GetLocalTime(&t);
        const ULONGLONG now = GetTickCount64();
        const bool urgent = std::strstr(b, "failed") || std::strstr(b, "error") || std::strstr(b, "warning") ||
                            std::strstr(b, "stall") || std::strstr(b, "crash") || std::strstr(b, "exception");
        std::lock_guard l(m_);
        if (!f_) return;
        fprintf(f_, "%02d:%02d:%02d.%03d %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, b);
        if (urgent || now - last_flush_ >= 100) {
            fflush(f_);
            last_flush_ = now;
        }
    }

private:
    std::mutex m_;
    FILE* f_ = nullptr;
    ULONGLONG last_flush_ = 0;
};
Log g_log;

// ------------------------------------------------------------------------------------------------ formats

// runtime texel format codes (gpu/shaders/include/onr_texel.glsl)
enum Tf : uint32_t {
    TF_NONE = 0, TF_RGBA16F, TF_RGBA32F, TF_R11G11B10F, TF_RGB10A2, TF_RGBA8, TF_BGRA8, TF_RG16F, TF_RG32F, TF_R16F, TF_R32F,
    TF_R8, TF_R16, TF_D24, TF_D32S8, TF_RGBA16, TF_RGBA8_SNORM, TF_RGBA16_SNORM, TF_RG8, TF_RG16, TF_RGBA8_SRGB, TF_BGRA8_SRGB,
    TF_RG16_SNORM, TF_RGB9E5
};

Tf tf_of(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: return TF_RGBA16F;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return TF_RGBA32F;
    case DXGI_FORMAT_R11G11B10_FLOAT: return TF_R11G11B10F;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return TF_RGB10A2;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return TF_RGBA8;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return TF_RGBA8_SRGB;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM: return TF_BGRA8;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return TF_BGRA8_SRGB;
    case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: return TF_RG16F;
    case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: return TF_RG32F;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: return TF_R16F;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_D32_FLOAT: return TF_R32F;
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: return TF_R8;
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_D16_UNORM: return TF_R16;
    case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: return TF_D24;
    case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: return TF_D32S8;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return TF_RGBA16;
    case DXGI_FORMAT_R8G8B8A8_SNORM: return TF_RGBA8_SNORM;
    case DXGI_FORMAT_R16G16B16A16_SNORM: return TF_RGBA16_SNORM;
    case DXGI_FORMAT_R8G8_TYPELESS: case DXGI_FORMAT_R8G8_UNORM: return TF_RG8;
    case DXGI_FORMAT_R16G16_UNORM: return TF_RG16;
    case DXGI_FORMAT_R16G16_SNORM: return TF_RG16_SNORM;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return TF_RGB9E5;
    default: return TF_NONE;
    }
}

// a Vulkan game's formats; depth formats as their depth aspect copies (D32S8 gives 4-byte texels, D24S8 the depth in
// the low 24 bits of 4)
Tf tf_of_vk(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: return TF_RGBA16F;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return TF_RGBA32F;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return TF_R11G11B10F;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return TF_RGB10A2;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_A8B8G8R8_UNORM_PACK32: return TF_RGBA8;
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return TF_RGBA8_SRGB;
    case VK_FORMAT_B8G8R8A8_UNORM: return TF_BGRA8;
    case VK_FORMAT_B8G8R8A8_SRGB: return TF_BGRA8_SRGB;
    case VK_FORMAT_R16G16_SFLOAT: return TF_RG16F;
    case VK_FORMAT_R32G32_SFLOAT: return TF_RG32F;
    case VK_FORMAT_R16_SFLOAT: return TF_R16F;
    case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: return TF_R32F;
    case VK_FORMAT_R8_UNORM: return TF_R8;
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_D16_UNORM: return TF_R16;
    case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32: return TF_D24;
    case VK_FORMAT_R16G16B16A16_UNORM: return TF_RGBA16;
    case VK_FORMAT_R8G8B8A8_SNORM: return TF_RGBA8_SNORM;
    case VK_FORMAT_R16G16B16A16_SNORM: return TF_RGBA16_SNORM;
    case VK_FORMAT_R8G8_UNORM: return TF_RG8;
    case VK_FORMAT_R16G16_UNORM: return TF_RG16;
    case VK_FORMAT_R16G16_SNORM: return TF_RG16_SNORM;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return TF_RGB9E5;
    default: return TF_NONE;
    }
}

bool vk_depth(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D16_UNORM_S8_UINT;
}
// the aspects a layout transition of the image names: depth and stencil together for a combined format
VkImageAspectFlags vk_aspects(VkFormat f) {
    if (f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT)
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    return vk_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

bool tf_unorm(Tf t) { return t == TF_RGB10A2 || t == TF_RGBA8 || t == TF_BGRA8 || t == TF_RGBA16 || t == TF_RGBA8_SRGB || t == TF_BGRA8_SRGB; }
bool tf_writable(Tf t) {
    return t == TF_RGBA16F || t == TF_RGBA32F || t == TF_R11G11B10F || t == TF_RGB10A2 || t == TF_RGBA8 || t == TF_BGRA8 ||
           t == TF_RGBA8_SRGB || t == TF_BGRA8_SRGB || t == TF_RGBA16 || t == TF_RGB9E5;
}
// as tf_bytes in onr_texel.glsl
uint32_t tf_bytes(Tf t) {
    switch (t) {
    case TF_RGBA32F: return 16;
    case TF_RGBA16F: case TF_RG32F: case TF_D32S8: case TF_RGBA16: case TF_RGBA16_SNORM: return 8;
    case TF_R16F: case TF_R16: case TF_RG8: return 2;
    case TF_R8: return 1;
    default: return 4;
    }
}

// ------------------------------------------------------------------------------------------------ interop

struct VkFns {
    PFN_vkGetMemoryWin32HandlePropertiesKHR memProps = nullptr;
    PFN_vkImportSemaphoreWin32HandleKHR importSem = nullptr;
};

// A committed D3D12 buffer of the game's device that the Vulkan device reads and writes by address.
struct SharedBuffer {
    ID3D12Resource* res = nullptr;
    HANDLE handle = nullptr;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
    UINT64 size = 0;

    void create_d3d(ID3D12Device* d, UINT64 bytes) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        // small shared buffers had their handles refused for a while in a game (E_INVALIDARG): never below 16 MB
        rd.Width = std::max((bytes + 65535) & ~UINT64(65535), UINT64(16) << 20);
        rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        HRESULT hr = d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
        check_hr(hr, "shared buffer: CreateCommittedResource");
        hr = d->CreateSharedHandle(res, nullptr, GENERIC_ALL, nullptr, &handle);
        check_hr(hr, "shared buffer: CreateSharedHandle");
        size = rd.Width;
    }

    void import(Device& dev, const VkFns& fn, ID3D12Device* d) {
        if (buf) return;
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        check_vk(vkCreateBuffer(dev.vk(), &bi, nullptr, &buf), "vkCreateBuffer (shared)");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev.vk(), buf, &req);
        VkMemoryWin32HandlePropertiesKHR props{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
        if (fn.memProps(dev.vk(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, handle, &props) != VK_SUCCESS)
            throw std::runtime_error("vkGetMemoryWin32HandlePropertiesKHR");
        VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &af};
        ded.buffer = buf;
        VkImportMemoryWin32HandleInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &ded};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        imp.handle = handle;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        D3D12_RESOURCE_DESC rd = res->GetDesc();
        ai.allocationSize = std::max<UINT64>(req.size, d->GetResourceAllocationInfo(0, 1, &rd).SizeInBytes);
        ai.memoryTypeIndex = dev.mem_type_index(req.memoryTypeBits & props.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check_vk(vkAllocateMemory(dev.vk(), &ai, nullptr, &mem), "import of a D3D12 buffer");
        vkBindBufferMemory(dev.vk(), buf, mem, 0);
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = buf;
        addr = vkGetBufferDeviceAddress(dev.vk(), &da);
    }

    void release(VkDevice v) {
        if (buf) vkDestroyBuffer(v, buf, nullptr);
        if (mem) vkFreeMemory(v, mem, nullptr);
        if (handle) CloseHandle(handle);
        if (res) res->Release();
        *this = {};
    }
};

// A shared D3D12 fence the Vulkan device sees as a timeline semaphore.
struct SharedFence {
    ID3D12Fence* fence = nullptr;
    HANDLE handle = nullptr;
    VkSemaphore sem = VK_NULL_HANDLE;

    void create(ID3D12Device* d, Device& dev, const VkFns& fn) {
        check_hr(d->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)), "shared fence");
        check_hr(d->CreateSharedHandle(fence, nullptr, GENERIC_ALL, nullptr, &handle), "shared fence handle");
        VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
        check_vk(vkCreateSemaphore(dev.vk(), &si, nullptr, &sem), "vkCreateSemaphore");
        VkImportSemaphoreWin32HandleInfoKHR im{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
        im.semaphore = sem;
        im.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
        im.handle = handle;
        if (fn.importSem(dev.vk(), &im) != VK_SUCCESS) throw std::runtime_error("import of the D3D12 fence");
    }

    void release(VkDevice v) {
        if (sem && v) vkDestroySemaphore(v, sem, nullptr);
        if (handle) CloseHandle(handle);
        if (fence) fence->Release();
        *this = {};
    }
};

void transition(ID3D12GraphicsCommandList* c, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    if (from == to) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to};
    c->ResourceBarrier(1, &b);
}

// ------------------------------------------------------------------------------------------------ context

// G_RAY is never read (rr2 has no input for it); the slots from G_RESP on get their buffers on their first frame, and
// from 16 on they are always copied (the D3D12 table holds 16 views)
enum Slot { G_COLOR, G_ALBEDO, G_SPEC, G_NORMALS, G_ROUGH, G_DEPTH, G_MV, G_HIT, G_RAY, G_TL, G_DM, G_SSS, G_RESP, G_CBT, G_DOF, G_SMV, G_TLO, G_TLMV,
           G_COUNT };

void frame_textures(const OnrRrFrame& g, const OnrRrTexture* (&tex)[G_COUNT]) {
    const OnrRrTexture* t[G_COUNT] = {&g.color, &g.diffuse_albedo, &g.specular_albedo, &g.normals, &g.roughness, &g.depth,
                                       &g.motion, &g.specular_hit_distance, &g.specular_ray_direction_hit_distance, &g.transparency_layer,
                                       &g.disocclusion_mask, &g.sss_guide, &g.responsivity_mask, &g.color_before_transparency,
                                       &g.depth_of_field_guide, &g.specular_motion, &g.transparency_opacity, &g.transparency_motion};
    std::copy(t, t + G_COUNT, tex);
}

struct Copy {
    bool present = false;
    Tf tf = TF_NONE;
    UINT64 offset = 0;
    UINT pitch = 0;
    uint32_t x = 0, y = 0;   // subrect base
    bool direct = false;     // D3D12: read from the texture itself, view `slot` of the recording's table
    uint32_t tw = 0, th = 0; // the texture's size
    uint32_t fmt = 0;        // its DXGI_FORMAT or VkFormat
    uint32_t rows = 0;       // row count of the copied/padded buffer region (>= th)
    bool padded = false;     // subrect read extends past texture bounds; buffer region is zero-padded
};

struct Job {
    uint64_t seq = 0;
    OnrRrFrame f{};
    Copy in[G_COUNT];
    std::shared_ptr<SharedBuffer> input, output, image;
    UINT64 out_bytes = 0;
    UINT out_pitch = 0;
    Tf out_tf = TF_NONE;
    bool enqueued = false, output_recorded = false;
    // ABI 2: the network ran up to the denoised image; EnqueuePost runs the rest
    bool post_pending = false;
    uint32_t edit = ONR_RR_EDIT_OFF;
    UINT image_pitch = 0;
    bool image_half = false;   // rgba16f export (the host asked for it)
    bool d3d = false;          // ABI 4: Record stopped at the image, RecordPost runs the rest
};

// a readback copy of the disocclusion mask or the SSS guide, summed up in the log some frames later
struct GuideStats {
    ID3D12Resource* rb = nullptr;
    UINT64 bytes = 0;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t tw = 0, th = 0, x = 0, y = 0, w = 0, h = 0;
    bool pending = false;
};

// frames in flight; each has a submit for the network (or the whole frame) and one for the post (ABI 2)
constexpr int kSlots = 3;
constexpr int kSubmits = 2 * kSlots;

struct Ctx {
    Ctx() { ++g_live; }
    std::mutex m;
    ID3D12Device* d3d = nullptr;
    Device dev;
    VkFns fn;
    Kernels kern;                    // ingest, pack
    Kernels net;                      // the fast network (*_f); published by `built`
    // the user's "Fast mode": the cheaper kernels (*_lt, Engine::set_lite), built once it is asked for
    Kernels net_lite, net_lx;   // net_lx: the experimental level, its _lx kernels and the mode's for the rest
    std::atomic<bool> lx_want{false};
    int lx_logged = -1;
    std::atomic<bool> lite_want{false}, lite_started{false}, lite_built{false}, lite_failed{false};
    std::atomic<bool> lx_built{false}, lx_failed{false};
    std::string lx_error;
    std::thread lite_builder;
    bool lite_logged = false;
    std::atomic<bool> f8_host_req{false};
    bool lite_has_fp8 = false;
    bool gfx11_shaders = false;
    bool requested_preset_auto = false;
    uint32_t requested_preset_raw = ONR_RR_PRESET_FULL;
    uint32_t requested_preset = ONR_RR_PRESET_FULL;
    uint32_t active_preset = ONR_RR_PRESET_FULL;
    bool hfa4_ok = false;
    bool headfa_want = false;
    bool slim_ok = false;
    bool slim_want = false;
    std::wstring slim_weights_path;
    bool v2_ok = false;
    bool v2_want = false;
    std::wstring v2_weights_path;
    bool patch_applied = false;
    bool custom_diff_applied = false;
    bool custom_weights = false;
    std::string preset_note;
    int preset_logged = -1;
    std::atomic<bool> built{false};
    std::atomic<bool> building{false};
    std::atomic<bool> quit{false};    // Destroy: the builders stop at the next kernel
    std::thread builder;
    Weights w;
    std::atomic<bool> weights_ok{false};
    Engine engine;
    RuntimeTrace trace;
    bool engine_ready = false;
    std::atomic<uint32_t> state{ONR_RR_STATE_BUILDING};
    std::string message, weights_source;
    std::wstring dlssd_path, shader_dir;
    uint32_t compiler_choice = 0;
    bool aco = false;
    bool aco_strict = false;
    I2 out_size{}, max_render{};
    SharedFence toVk, fromVk;
    uint64_t value = 0;
    std::shared_ptr<SharedBuffer> input, output, image;
    std::vector<std::shared_ptr<SharedBuffer>> retired;
    ID3D12Resource* bridge_zeros = nullptr;   // zero-filled DEFAULT buffer for D3D12 bridge padded guide copies
    UINT64 bridge_zeros_size = 0;
    std::vector<ID3D12Resource*> retired_d3d;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd[kSubmits] = {};
    VkFence done[kSubmits] = {};
    uint64_t slot_serial[kSubmits] = {};
    VkQueryPool qp[kSubmits] = {};
    bool inflight[kSubmits] = {}, timed[kSubmits] = {};
    uint32_t nq[kSubmits] = {};
    uint32_t qnet[kSubmits][2] = {};   // first and end query of the network's dispatches in the submit
    uint64_t span[kSubmits][2] = {};   // GPU ticks of the first dispatch's start and the last one's end
    uint64_t hop_of[kSubmits] = {};    // ABI 3: the hop a submit belongs to, 0 for none
    uint64_t hops = 0;
    OnrRrHopTiming hop_ring[16] = {};
    float split[3] = {};               // ingest / network / pack time, ms, summed over split_n submits since the last log
    std::vector<double> gaps;          // ONR_RR_STAMPS: every timestamp interval, summed over gaps_n recordings
    uint32_t gaps_n = 0;
    std::vector<std::string> stamp_names;   // ONR_RR_STAMPS on D3D12: the dispatches, logged once
    uint32_t split_n = 0;
    Buffer guides[G_COUNT];
    Gpu* guides_dev = nullptr;
    Buffer out16;
    I2 guide_size{};
    uint64_t seq = 0, frames = 0;
    uint64_t reset_seq = 0;            // sequence number of the newest frame whose reset was consumed/submitted
    float gpu_last = 0;
    std::vector<float> gpu_hist;
    float gpu_raw_last = 0;
    std::vector<float> gpu_raw_hist;
    uint32_t gpu_timing_key = 0;
    float gpu_base_ms = 0;
    float gpu_clean_ms = 0;
    std::map<Job*, std::unique_ptr<Job>> jobs;
    std::unordered_set<std::string> logged_guide_errors;
    uint32_t logged_edit = ONR_RR_EDIT_OFF;
    int logged_tl = -1;                // the transparency layer's presence last logged
    int logged_opt = -1;               // the disocclusion mask's and the SSS guide's presence last logged
    float logged_dm_scale = 1.0f;
    int logged_more = -1;              // the V4 guides' presence (and the hit distance's absence) last logged
    bool logged_ray = false;
    uint32_t logged_small = 0;         // bitmask of guide slots logged as smaller than render extent
    uint64_t lost_reset_seq = 0;       // earliest unconsumed reset seq from a refused, cancelled, skipped, or failed frame
    GuideStats stats[2];               // disocclusion mask, SSS guide
    std::shared_ptr<std::atomic<bool>> stats_busy = std::make_shared<std::atomic<bool>>(false);   // a summing thread runs
    std::thread stats_thread;
    uint64_t stats_seq = 0;            // the frame their copies were recorded on
    ULONGLONG stats_tick = 0;
    // D3D12 backend (ABI 4): the game's device, its own kernels and buffers; d3d says it runs the frames
    std::unique_ptr<D3dDevice> dx;
    std::atomic<bool> use_d3d{false};
    std::string d3d_message;           // why it is not used
    Kernels dkern;                     // ingest, pack, d3d_ingest, d3d_pack, selftest on dx
    bool direct_ok = false;            // d3d_ingest / d3d_pack read and write the game's textures (their check passed)
    bool sampler_ok = true;            // D3D12: true once init_sampler()+d3d_check_sampler() pass; false on post_f fallback
    std::string last_fallback_sampler; // D3D12: reason why post fell back to manual post_f (empty when sampler_ok)
    Buffer dinput, doutput, dimage;    // the guides' copies, the output's rows, the denoised image (hop)
    uint64_t drecords = 0;             // recordings into the game's lists (dx ring slots)
    // the last footprint per guide slot: GetCopyableFootprints only when the texture's description or offset changes
    struct Footprint { D3D12_RESOURCE_DESC desc; UINT64 off, total; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; };
    Footprint fps[G_COUNT] = {};
    uint32_t dq[D3dDevice::kSlots] = {}, dqnet[D3dDevice::kSlots][2] = {};
    bool dqhop[D3dDevice::kSlots] = {};   // the slot holds a hop's first half, its RecordPost the rest
    float dhop_ms = 0;                    // that first half's time, added to the RecordPost's
    std::wstring cache_dir;
    std::wstring data_dir;
    // Vulkan host backend (ABI 5): dev is the game's device, the frames recorded into its command buffers
    bool vk_host = false;
    bool small_view = false;           // Vulkan host: a secondary view's feature, the colour scaled without the network
    bool tiny_logged = false;          // render <= 16px on an axis: scaled colour bypass logged state
    bool pending_reset = false;        // history reset deferred across bypassed / non-network frames
    bool vk_direct_in_req = false;
    bool vk_direct_out_req = false;
    bool vk_direct_in_ok = false;
    bool vk_direct_out_ok = false;
    bool last_direct_in = false;
    bool last_direct_out = false;
    bool last_direct_out_downsample = false;
    uint32_t last_direct_in_mask = 0;
    std::string last_fallback_in;
    std::string last_fallback_out;
    static constexpr uint32_t kHostSlots = 64;
    VkQueryPool hqp[kHostSlots] = {};
    uint32_t hq[kHostSlots] = {}, hqnet[kHostSlots][2] = {};
    uint64_t hrecords = 0;
    Buffer vhq_seq;
    uint64_t* vhq_seq_map = nullptr;
    uint64_t hq_seq_gen = 0;
    uint64_t hq_expect[kHostSlots] = {};
    Buffer vinput, voutput;            // the guides' copies, the output's rows
    VkImageLayout logged_layout[G_COUNT + 1] = {};
    int logged_flow = -1;
    std::string logged_paths;
    uint32_t resets_interval = 0;
#ifdef OPENRR_TEST_HOOKS
    bool last_ran_ingest = false;
    OnrTestFrameDiag last_frame_diag{};
#endif

    void set_message(const std::string& s) {
        message = memory_first(s);
        g_log("%s", message.c_str());
    }
};

std::string format_pipeline_error(const Ctx* c, const char* backend, const char* stage, const std::string& kernel,
                                  const std::string& underlying) {
    if (underlying.rfind("[backend=", 0) == 0) return underlying;
    const auto& info = c->dev.info();
    const char* aco_target = onr::arch::aco_target_for_mach(info.elf_mach);
    std::string pkg = utf8(c->shader_dir);
    if (c->dev.info().is_radv && !c->use_d3d) {
        pkg = utf8(c->shader_dir) + " (radv-native-aco)";
    } else if (c->aco) {
        pkg = utf8(c->data_dir) + "\\aco\\" + (aco_target ? aco_target : "none") + "\\openrr-d3d12-v1";
#ifdef OPENRR_TEST_HOOKS
        if (const char* env_dir = getenv("ONR_ACO_DIR"); env_dir && *env_dir) pkg = env_dir;
#endif
    }
    char hdr[512];
    snprintf(hdr, sizeof hdr, "[backend=%s arch=%s mach=0x%x target=%s pkg=%s stage=%s kernel=%s]: ",
             backend, onr::arch::arch_name(info.arch), info.elf_mach, aco_target ? aco_target : "none",
             pkg.c_str(), stage, kernel.empty() ? "<none>" : kernel.c_str());
    return std::string(hdr) + underlying;
}

void load_named(Ctx* c, Kernels& k, Gpu& d, const char* backend, const char* stage, const std::vector<std::string>& names,
                const char* lite = nullptr) {
    for (const auto& n : names) {
        if (c->quit) throw std::runtime_error("destroyed while building");
        try {
            lite ? k.load_required_variants(d, utf8(c->shader_dir), {n}, lite) : k.load(d, utf8(c->shader_dir), {n});
        } catch (const std::exception& e) {
            throw std::runtime_error(format_pipeline_error(c, backend, stage, lite ? (n + lite) : n, exception_what(e)));
        }
    }
}

// optional: the enc0 halves with the 64-byte record, for a depth of field guide or a responsivity mask
void load_wide(Ctx* c, Kernels& k, Gpu& d, const char* backend) {
    for (const char* n : {"enc0_attr_f_w", "enc0_stage_32_64_f_w", "d3d_enc0_attr_f_w"}) {
        if (!strncmp(n, "d3d_", 4) && !k.has("d3d_enc0_attr_f")) continue;
        try {
            load_named(c, k, d, backend, "wide", {n});
        } catch (const std::exception& e) {
            if (c->aco || (!c->use_d3d && c->dev.info().is_radv)) throw;
            g_log("%s not loaded (the responsivity mask and the depth of field guide are left out): %s", n, e.what());
        }
    }
}

// the small levels without barriers between them (Engine::flow_kernel_names), only with ONR_RR_FLOW=1; without them
// each keeps its barrier
void load_flow(Ctx* c, Kernels& k, Gpu& d, const char* backend) {
    if (!flow_env_enabled()) return;
    try {
        load_named(c, k, d, backend, "flow", Engine::flow_kernel_names());
    } catch (const std::exception& e) {
        if (c->aco) throw;
        g_log("small levels with barriers (flow kernels not loaded): %s", e.what());
    }
}

void build_lite(Ctx* c);

void load_vk_net_all(Ctx* c, Kernels& k, const std::vector<std::string>& names) {
    const char* be = c->vk_host ? "vulkan-host" : "vulkan-bridge";
    load_named(c, k, c->dev, be, "base", names);
    if (c->vk_host && c->vk_direct_out_ok) {
        try {
            load_named(c, k, c->dev, be, "direct", {"d3d_downsample", "d3d_downsample_tl"});
        } catch (const std::exception& e) {
            if (c->aco) throw;
            g_log("downsample into the output image off: %s", e.what());
        }
    }
    if (c->vk_host && c->vk_direct_in_ok) {
        try {
            load_named(c, k, c->dev, be, "direct", {"d3d_enc0_attr_f", "d3d_ae"});
        } catch (const std::exception& e) {
            if (c->aco) throw;
            g_log("guides through the ingest: %s", e.what());
        }
    }
    load_wide(c, k, c->dev, be);
    load_flow(c, k, c->dev, be);
}

void resolve_compiler(Ctx* c, bool vulkan_backend);

const char* active_compiler_label(const Ctx* c) {
    return (c->aco || (!c->use_d3d && c->dev.info().is_radv)) ? "ACO" : "LLPC";
}

const char* preset_name(uint32_t p) {
    switch (p) {
    case ONR_RR_PRESET_FULL: return "full";
    case ONR_RR_PRESET_QUALITY: return "quality";
    case ONR_RR_PRESET_BALANCED: return "balanced";
    case ONR_RR_PRESET_PERFORMANCE: return "performance";
    case ONR_RR_PRESET_ULTRA_PERFORMANCE: return "ultra_performance";
    case ONR_RR_PRESET_V2_EXPERIMENTAL: return "v2_experimental";
    default: return "full";
    }
}

static const std::vector<std::string>& declared_hfa4_lt_stems() {
    static const std::vector<std::string> v = {
        "dec_up_32_64_64_f_hfa", "dec_head_32_64_f_hfa",
        "dec_up_64_64_96_f_hfa", "dec_dfn_64_64_f_hfa",
    };
    return v;
}

static constexpr const char* kSlimLxError =
    "L1 slim / v2 weights cannot be combined with experimental fast-mode 2 (_lx)";

static bool slim_env_requested() noexcept {
    try {
        return Engine::slim_env_enabled();
    } catch (...) {
        return true;
    }
}

static bool v2_weights_env_requested() noexcept {
    try {
        return Engine::v2_weights_env_enabled();
    } catch (...) {
        return true;
    }
}

static std::wstring get_diff_override_env_path() {
#ifdef _WIN32
    if (const wchar_t* w = _wgetenv(L"ONR_RR_DIFF_PATH"); w && *w) {
        return std::wstring(w);
    }
#else
    if (const char* s = std::getenv("ONR_RR_DIFF_PATH"); s && *s) {
        return std::filesystem::path(s).wstring();
    }
#endif
    return {};
}

bool hfa4_spvs_present(const std::wstring& shader_dir) {
    std::error_code ec;
    const std::filesystem::path dir(shader_dir);
    for (const auto& stem : declared_hfa4_lt_stems()) {
        if (!std::filesystem::is_regular_file(dir / (stem + "_lt.spv"), ec)) return false;
    }
    return true;
}

bool slim_spvs_present(const std::wstring& shader_dir) {
    std::error_code ec;
    const std::filesystem::path dir(shader_dir);
    for (const auto& stem : Engine::slim_required_stems()) {
        if (!std::filesystem::is_regular_file(dir / (stem + "_lt.spv"), ec)) return false;
    }
    return true;
}

bool v2_spvs_present(const std::wstring& shader_dir, bool gfx11, const std::wstring& v2_c1_path = {}) {
    static const char* kV2Spvs[] = {
        "enc_slim_1p_4w_shqk_lt.spv",
        "dec_slim_1p_4w_nolf_shqk_lt.spv",
        "enc_l2_1p_2w_lt.spv",
        "dec_l2_1p_2w_lt.spv",
        "enc_l3_1p_1w_lt.spv",
        "dec_l3_1p_1w_lt.spv",
        "enc_stage_160_256_160_f_relu_lt.spv",
        "enc_stage_160_256_0_f_relu_lt.spv",
        "dec_up_160_256_160_f_relu_lt.spv",
        "dec_dfn_160_256_f_relu_lt.spv",
        "dec0_half_1p_4w_h96_lt.spv",
        "dec_up_32_64_64_f_hfa_lt.spv",
        "dec_head_32_64_f_hfa_lt.spv",
    };
    const std::filesystem::path dir(shader_dir);
    std::error_code ec;
    for (const char* f : kV2Spvs) {
        if (!std::filesystem::is_regular_file(dir / f, ec)) return false;
    }
    if (!gfx11 && !v2_c1_path.empty()) {
        uint16_t hid = 0u;
        uint32_t flags = 0u;
        const bool need_k32_sss = probe_onrv2c1_dec0_hid(v2_c1_path, hid, &flags) &&
                                  ((flags & kV2FlagK32Steady) != 0u) && ((flags & kV2FlagK32Sss) != 0u);
        if (need_k32_sss &&
            (!std::filesystem::is_regular_file(dir / "enc0_attr_f_k32sss_lt.spv", ec) ||
             !std::filesystem::is_regular_file(dir / "d3d_enc0_attr_f_k32sss_lt.spv", ec))) return false;
    }
    return true;
}

bool slim_profile_supported(const OnrSlimWeights& sw) {
    return sw.header.c_dim == 64 && sw.header.num_heads == 2 && sw.header.mlp_hid == 96 &&
           !sw.lf_on && (sw.header.flags & kSlimFlagOnePass) != 0u &&
           sw.header.shift_dec_even == 0 && sw.header.shift_dec_odd == 0;
}

bool is_rdna4_w64_gpu_info(bool gfx11_shaders, const DeviceInfo& info) {
    return !gfx11_shaders && info.fp8_coopmat &&
           (info.arch == onr::arch::GpuArch::Rdna4 ||
            onr::arch::aco_target_for_mach(info.elf_mach) != nullptr);
}

bool is_rdna4_w64_gpu(const Ctx* c) {
    return c && is_rdna4_w64_gpu_info(c->gfx11_shaders, c->dev.info());
}

bool use_w64_quality_preset_eval(bool rdna4_w64_gpu, uint32_t requested_preset, bool lite_want,
                                 const w64::W64Config& base_w64_cfg, bool capture_enabled,
                                 bool has_diff_override) {
    return rdna4_w64_gpu &&
           requested_preset == ONR_RR_PRESET_QUALITY &&
           lite_want &&
           base_w64_cfg.w64 &&
           !capture_enabled &&
           !has_diff_override;
}

bool capture_env_requested() {
    const char* v = std::getenv("ONR_RR_CAPTURE_DIR");
    return v != nullptr && *v != '\0';
}

bool capture_requested() {
    return get_capture_config().enabled || capture_env_requested();
}

bool use_w64_quality_preset(const Ctx* c, const w64::W64Config& base_w64_cfg) {
    return c && use_w64_quality_preset_eval(
                    is_rdna4_w64_gpu(c), c->requested_preset, c->lite_want.load(),
                    base_w64_cfg, capture_requested(),
                    !get_diff_override_env_path().empty());
}

bool use_w64_fidelity_mode_eval(bool rdna4_w64_gpu, bool lite_want,
                                const w64::W64Config& base_w64_cfg, bool w64_fidelity_env,
                                bool capture_enabled, bool has_diff_override) {
    return rdna4_w64_gpu &&
           !lite_want &&
           base_w64_cfg.w64 &&
           w64_fidelity_env &&
           !capture_enabled &&
           !has_diff_override;
}

bool use_w64_fidelity_mode(const Ctx* c, const w64::W64Config& base_w64_cfg) {
    return c && use_w64_fidelity_mode_eval(
                    is_rdna4_w64_gpu(c), c->lite_want.load(),
                    base_w64_cfg, w64::w64_fidelity_env_enabled(),
                    capture_requested(),
                    !get_diff_override_env_path().empty());
}

bool should_rollback_quality_patch(bool patch_applied, bool custom_diff_applied, bool headfa_want, bool slim_want,
                                   bool v2_want, bool lite_want, bool lite_built, bool lite_failed) {
    return patch_applied && !custom_diff_applied && !headfa_want && !slim_want && !v2_want &&
           lite_want && (!lite_built || lite_failed);
}

void build_network(Ctx* c) {
    try {
        if (!c->weights_ok) {
            auto t0 = std::chrono::steady_clock::now();
            std::string err;
            const char* env_onrw = std::getenv("ONR_WEIGHTS_PATH");
            const bool dev_onrw_override = (env_onrw && *env_onrw);
            const std::wstring custom_diff_path = get_diff_override_env_path();
            const bool custom_diff_override = !custom_diff_path.empty();
            const uint32_t req_p = c->requested_preset;
            uint32_t resolved_preset = req_p;
            bool resolved_patch = false;
            bool resolved_hfa = false;
            bool resolved_slim_want = false;
            std::wstring resolved_slim_path;
            bool resolved_v2_want = false;
            std::wstring resolved_v2_path;
            bool resolved_custom_diff = false;
            std::string resolved_note;

            auto load_stock = [&]() {
                std::string serr;
                if (!build_weights(c->dlssd_path, c->w, serr)) throw std::runtime_error("nvngx_dlssd.dll: " + serr);
            };

            if (custom_diff_override) {
                if (dev_onrw_override) {
                    throw std::runtime_error("ONR_RR_DIFF_PATH cannot be combined with ONR_WEIGHTS_PATH");
                }
                const bool needs_hfa4 = (req_p == ONR_RR_PRESET_BALANCED ||
                                         req_p == ONR_RR_PRESET_PERFORMANCE ||
                                         req_p == ONR_RR_PRESET_ULTRA_PERFORMANCE);
                if (needs_hfa4 && !hfa4_spvs_present(c->shader_dir)) {
                    throw std::runtime_error("ONR_RR_DIFF_PATH requires 4-Dec HeadFA kernels, which are unavailable on this GPU");
                }
                std::string derr;
                if (!build_weights_with_diff(c->dlssd_path, custom_diff_path, c->w, derr)) {
                    throw std::runtime_error("ONR_RR_DIFF_PATH invalid ('" + utf8(custom_diff_path) + "'): " + derr);
                }
                resolved_patch = true;
                resolved_hfa = needs_hfa4;
                resolved_custom_diff = true;
                resolved_note = c->w.diff_profile_tag.empty() ? "custom_diff" : c->w.diff_profile_tag;
                g_log("[openrr diff] override loaded path=%s sha256=%s profile=%s",
                      utf8(custom_diff_path).c_str(),
                      c->w.diff_file_sha256_hex.c_str(),
                      resolved_note.c_str());
            } else if (dev_onrw_override || req_p == ONR_RR_PRESET_FULL) {
                load_stock();
            } else if (use_w64_quality_preset(c, w64::load_w64_config())) {
                load_stock();
                resolved_preset = ONR_RR_PRESET_QUALITY;
                resolved_patch = false;
                resolved_hfa = false;
                resolved_note = "w64_quality_stock";
            } else if (!c->gfx11_shaders) {
                // RDNA4 (gfx12) supports Full & Quality on stock DLL weights only; bypass RDNA3 patch/slim/v2 assets.
                load_stock();
                resolved_preset = (req_p == ONR_RR_PRESET_QUALITY) ? uint32_t(ONR_RR_PRESET_QUALITY)
                                                                   : uint32_t(ONR_RR_PRESET_FULL);
                resolved_patch = false;
                resolved_hfa = false;
                resolved_note = (resolved_preset == ONR_RR_PRESET_QUALITY) ? "rdna4_stock" : "";
            } else {
                const wchar_t* patch_file = nullptr;
                bool needs_hfa4 = false;
                bool fail_closed_to_full = false;
                bool tried_rdna4_slim = false;
                switch (req_p) {
                case ONR_RR_PRESET_QUALITY:
                    patch_file = L"quality.onrwdiff";
                    needs_hfa4 = false;
                    fail_closed_to_full = false;
                    break;
                case ONR_RR_PRESET_BALANCED:
                    patch_file = L"balanced.onrwdiff";
                    needs_hfa4 = true;
                    fail_closed_to_full = true;
                    break;
                case ONR_RR_PRESET_PERFORMANCE:
                    patch_file = L"performance.onrwdiff";
                    needs_hfa4 = true;
                    fail_closed_to_full = true;
                    break;
                case ONR_RR_PRESET_ULTRA_PERFORMANCE:
                    patch_file = L"ultra_perf_compat.onrwdiff";
                    needs_hfa4 = true;
                    fail_closed_to_full = c->gfx11_shaders;
                    break;
                case ONR_RR_PRESET_V2_EXPERIMENTAL:
                    patch_file = L"balanced.onrwdiff";
                    needs_hfa4 = true;
                    fail_closed_to_full = true;
                    break;
                default:
                    break;
                }

                // Ultra Performance: pair bundled ultra_perf.onrslim1 (or ONR_RR_L1_SLIM_WEIGHTS override)
                // on top of performance.onrwdiff + 4-Dec HeadFA + Mode 5 L345 (DL=3).
#ifdef OPENRR_TEST_HOOKS
                const char* slim_opt = std::getenv("ONR_RR_GFX11_SLIM");
                const bool allow_slim = !c->gfx11_shaders || !slim_opt || std::strcmp(slim_opt, "0") != 0;
#else
                const bool allow_slim = true;
#endif
                if (req_p == ONR_RR_PRESET_ULTRA_PERFORMANCE && allow_slim &&
                    hfa4_spvs_present(c->shader_dir) && slim_spvs_present(c->shader_dir)) {
                    const bool env_slim = slim_env_requested();
                    std::error_code slim_ec;
                    const std::wstring bundled_slim =
                        (std::filesystem::path(c->data_dir) / L"patches" / L"ultra_perf.onrslim1").wstring();
                    const bool has_bundled_slim = !env_slim && std::filesystem::is_regular_file(bundled_slim, slim_ec);
                    if (env_slim || has_bundled_slim) {
                        tried_rdna4_slim = true;
                        const std::wstring perf_path =
                            (std::filesystem::path(c->data_dir) / L"patches" / L"performance.onrwdiff").wstring();
                        std::string derr;
                        if (build_weights_with_diff(c->dlssd_path, perf_path, c->w, derr)) {
                            if (env_slim) {
                                resolved_patch = true;
                                resolved_hfa = true;
                                resolved_slim_want = true;
                                resolved_note = c->w.diff_profile_tag.empty() ? "L1-Slim" : (c->w.diff_profile_tag + "+L1-Slim");
                            } else {
                                OnrSlimWeights sw{};
                                std::string serr;
                                const uint8_t* expected_base =
                                    c->w.has_base_payload_sha256 ? c->w.base_payload_sha256 : nullptr;
                                if (load_onrslim1(bundled_slim, sw, serr, expected_base) && slim_profile_supported(sw)) {
                                    resolved_patch = true;
                                    resolved_hfa = true;
                                    resolved_slim_want = true;
                                    resolved_slim_path = bundled_slim;
                                    resolved_note = c->w.diff_profile_tag.empty() ? "L1-Slim" : (c->w.diff_profile_tag + "+L1-Slim");
                                } else {
                                    g_log("preset ultra_performance bundled L1 slim unavailable (%s); falling back to ultra_perf_compat Mode 5 L2",
                                          serr.empty() ? "unsupported ONRSLIM1 profile" : serr.c_str());
                                }
                            }
                        } else {
                            g_log("preset ultra_performance base patch performance.onrwdiff unavailable (%s); falling back to ultra_perf_compat Mode 5 L2",
                                  derr.c_str());
                        }
                    }
                }

                std::string v2_fail_reason;
                if (req_p == ONR_RR_PRESET_V2_EXPERIMENTAL) {
                    const bool env_v2 = v2_weights_env_requested();
                    std::error_code v2_ec;
                    const std::wstring bundled_v2 =
                        (std::filesystem::path(c->data_dir) / L"patches" / L"v2.onrv2c1").wstring();
                    const std::wstring bundled_v2_diff =
                        (std::filesystem::path(c->data_dir) / L"patches" / L"v2.onrwdiff").wstring();
                    if (!v2_spvs_present(c->shader_dir, c->gfx11_shaders, env_v2 ? std::wstring{} : bundled_v2)) {
                        v2_fail_reason = "v2 shaders missing";
                        g_log("preset v2_experimental unavailable (v2 shaders missing); falling back");
                    } else if (!env_v2 && (!std::filesystem::is_regular_file(bundled_v2, v2_ec) ||
                                           !std::filesystem::is_regular_file(bundled_v2_diff, v2_ec))) {
                        v2_fail_reason = "bundled v2 files missing";
                        g_log("preset v2_experimental unavailable (bundled v2 files missing); falling back");
                    } else if (env_v2) {
                        std::string derr;
                        if (std::filesystem::is_regular_file(bundled_v2_diff, v2_ec) &&
                            build_weights_with_diff(c->dlssd_path, bundled_v2_diff, c->w, derr)) {
                            resolved_patch = true;
                            resolved_v2_want = true;
                            resolved_note = c->w.diff_profile_tag.empty() ? "otterrr_v2" : c->w.diff_profile_tag;
                        } else {
                            load_stock();
                            resolved_patch = true;
                            resolved_v2_want = true;
                            resolved_note = "otterrr_v2_env";
                        }
                    } else {
                        std::string derr;
                        if (build_weights_with_diff(c->dlssd_path, bundled_v2_diff, c->w, derr)) {
                            OnrV2C1Weights v2w{};
                            std::string verr;
                            const uint8_t* expected_base =
                                c->w.has_base_payload_sha256 ? c->w.base_payload_sha256 : nullptr;
                            if (load_onrv2c1(bundled_v2, v2w, verr, expected_base)) {
                                resolved_patch = true;
                                resolved_hfa = false;
                                resolved_v2_want = true;
                                resolved_v2_path = bundled_v2;
                                resolved_note = c->w.diff_profile_tag.empty() ? "otterrr_v2" : c->w.diff_profile_tag;
                            } else {
                                v2_fail_reason = verr.empty() ? "v2.onrv2c1 invalid" : ("v2.onrv2c1: " + verr);
                                g_log("preset v2_experimental ONRV2C1 unavailable (%s); falling back", verr.c_str());
                            }
                        } else {
                            v2_fail_reason = derr.empty() ? "v2.onrwdiff invalid" : ("v2.onrwdiff: " + derr);
                            g_log("preset v2_experimental diff v2.onrwdiff unavailable (%s); falling back", derr.c_str());
                        }
                    }
                }

                const bool hfa_spvs_ok = !needs_hfa4 || hfa4_spvs_present(c->shader_dir);
                std::string fallback_reason;
                if (!resolved_patch) {
                    if (!hfa_spvs_ok) {
                        fallback_reason = "HeadFA kernels unavailable on this GPU";
                    } else if (patch_file) {
                        const std::wstring diff_path = (std::filesystem::path(c->data_dir) / L"patches" / patch_file).wstring();
                        std::string derr;
                        if (build_weights_with_diff(c->dlssd_path, diff_path, c->w, derr)) {
                            resolved_patch = true;
                            resolved_hfa = needs_hfa4;
                            if (req_p == ONR_RR_PRESET_V2_EXPERIMENTAL) {
                                resolved_preset = ONR_RR_PRESET_BALANCED;
                                resolved_note = "fallback to Balanced: " + (v2_fail_reason.empty() ? "v2 unavailable" : v2_fail_reason);
                            } else {
                                resolved_note = c->w.diff_profile_tag;
                            }
                        } else {
                            fallback_reason = derr;
                        }
                    }
                }
                (void)tried_rdna4_slim;

                if (!resolved_patch) {
                    load_stock();
                    resolved_hfa = false;
                    resolved_slim_want = false;
                    resolved_slim_path.clear();
                    if (fail_closed_to_full) {
                        resolved_preset = ONR_RR_PRESET_FULL;
                        resolved_note = "fallback to Full: " + fallback_reason;
                        g_log("preset %s failed closed to Full (%s)", preset_name(req_p), fallback_reason.c_str());
                    } else {
                        resolved_preset = req_p;
                        resolved_note = (req_p == ONR_RR_PRESET_ULTRA_PERFORMANCE)
                                             ? ("0-step Mode 5 L2 (" + fallback_reason + ")")
                                             : ("0-step Mode 5 L4+L5 (" + fallback_reason + ")");
                        g_log("preset %s using 0-step fallback (%s)", preset_name(req_p), fallback_reason.c_str());
                    }
                }
            }
            const bool resolved_custom_weights = (c->w.from_onrw && !resolved_patch) || resolved_custom_diff || slim_env_requested() || v2_weights_env_requested();
            {
                std::lock_guard l(c->m);
                c->active_preset = resolved_preset;
                c->patch_applied = resolved_patch;
                c->custom_diff_applied = resolved_custom_diff;
                c->custom_weights = resolved_custom_weights;
                c->headfa_want = resolved_hfa;
                c->slim_want = resolved_slim_want;
                c->slim_weights_path = resolved_slim_path;
                c->v2_want = resolved_v2_want;
                c->v2_weights_path = resolved_v2_path;
                c->preset_note = resolved_note;
            }
            c->weights_ok = true;
            g_log("weights rebuilt from %s (version %s, preset=%s, patch=%s%s%s%s%s%s) in %.0f ms",
                  c->weights_source.c_str(), c->w.version.c_str(), preset_name(resolved_preset),
                  resolved_patch ? "on" : "off",
                  resolved_custom_weights ? ", custom_weights=on" : "",
                  (resolved_patch && !c->w.diff_file_sha256_hex.empty()) ? ", sha256=" : "",
                  (resolved_patch && !c->w.diff_file_sha256_hex.empty()) ? c->w.diff_file_sha256_hex.c_str() : "",
                  resolved_note.empty() ? "" : ", ",
                  resolved_note.c_str(),
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        auto t0 = std::chrono::steady_clock::now();
        auto names = Engine::kernel_names(c->w, true);
        Kernels& k = c->net;
        if (c->use_d3d) {
            const uint32_t h0 = c->dx->cache_hits(), m0 = c->dx->cache_misses();
            auto load_d3d_net_all = [&]() {
                load_named(c, k, *c->dx, "d3d12", "base", names);
                try {   // optional: the downsample straight into the output texture (without them, d3d_pack)
                    load_named(c, k, *c->dx, "d3d12", "direct", {"d3d_downsample", "d3d_downsample_tl"});
                } catch (const std::exception& e) {
                    if (c->aco) throw;
                    g_log("downsample into the output texture off: %s", e.what());
                }
                try {   // optional: the guides read from the game's textures by the network (without them, the ingest)
                    load_named(c, k, *c->dx, "d3d12", "direct", {"d3d_enc0_attr_f", "d3d_ae"});
                } catch (const std::exception& e) {
                    if (c->aco) throw;
                    g_log("guides through the ingest: %s", e.what());
                }
                load_wide(c, k, *c->dx, "d3d12");
                load_flow(c, k, *c->dx, "d3d12");
            };
            try {
                load_d3d_net_all();
                g_log("network kernels ready on D3D12 (%zu pipelines: %u ELFs from the cache, %u built, compiler=%s) in %.1f s",
                      names.size(), c->dx->cache_hits() - h0, c->dx->cache_misses() - m0, c->aco ? "ACO" : "LLPC",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            } catch (const std::exception& e) {
                bool need_vk_util = false;
                {
                    std::lock_guard l(c->m);
                    k.unload(*c->dx);
                    // the network never ran on D3D12 here: the frames simply go to Vulkan from now on (when !aco_strict)
                    if (c->engine_ready || c->aco_strict) throw;
                    c->d3d_message = std::string("a network kernel did not build on D3D12: ") + e.what();
                    g_log("D3D12 backend off, Vulkan from now on: %s", c->d3d_message.c_str());
                    resolve_compiler(c, true);
                    need_vk_util = !c->kern.has("ingest") || !c->kern.has("pack");
                }
                if (need_vk_util) {
                    try {
                        load_named(c, c->kern, c->dev, "vulkan-bridge", "utility", {"ingest", "pack"});
                    } catch (...) {
                        std::lock_guard l(c->m);
                        c->kern.unload(c->dev);
                        throw;
                    }
                }
                {
                    std::lock_guard l(c->m);
                    c->sampler_ok = true;
                    c->last_fallback_sampler.clear();
                    c->use_d3d = false;
                    t0 = std::chrono::steady_clock::now();
                }
            }
        }
        if (!c->use_d3d) {
            try {
                load_vk_net_all(c, k, names);
            } catch (...) {
                std::lock_guard l(c->m);
                k.unload(c->dev);
                throw;
            }
            g_log("network kernels ready (%zu pipelines: %u from .nrb cache, %u built, compiler=%s) in %.1f s",
                  names.size(), c->dev.aco_cache_hits(), c->dev.aco_cache_misses(), active_compiler_label(c),
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        if (c->lite_want && !c->lite_started.exchange(true)) build_lite(c);
        // Atomic post-build HeadFA / L1 Slim / Quality fail-closed check: never upload patched weights without their kernels.
        bool need_hfa_rollback = false;
        bool need_slim_rollback = false;
        bool need_v2_rollback = false;
        bool need_quality_rollback = false;
        bool hfa4_ready_for_v2_fb = false;
        {
            std::lock_guard l(c->m);
            need_hfa_rollback = c->headfa_want && !c->hfa4_ok;
            need_slim_rollback = c->slim_want && !slim_env_requested() && (!c->slim_ok || !c->hfa4_ok);
            need_v2_rollback = c->v2_want && !v2_weights_env_requested() && !c->v2_ok;
            need_quality_rollback = should_rollback_quality_patch(
                c->patch_applied, c->custom_diff_applied, c->headfa_want, c->slim_want, c->v2_want,
                c->lite_want.load(), c->lite_built.load(), c->lite_failed.load());
            hfa4_ready_for_v2_fb = c->hfa4_ok;
        }
        if (need_quality_rollback) {
            std::string serr;
            if (!build_weights(c->dlssd_path, c->w, serr)) throw std::runtime_error("nvngx_dlssd.dll: " + serr);
            std::string rollback_note;
            {
                std::lock_guard l(c->m);
                c->patch_applied = false;
                c->custom_weights = c->w.from_onrw || slim_env_requested() || v2_weights_env_requested();
                c->active_preset = ONR_RR_PRESET_FULL;
                c->preset_note = "fallback to Full (fast kernels unavailable)";
                rollback_note = c->preset_note;
            }
            g_log("fast kernels unavailable after build_lite; reloaded stock DLL weights for quality preset (%s)", rollback_note.c_str());
        }
        if (need_v2_rollback) {
            bool bal_ok = false;
            if (hfa4_ready_for_v2_fb) {
                const std::wstring bal_path = (std::filesystem::path(c->data_dir) / L"patches" / L"balanced.onrwdiff").wstring();
                std::string derr;
                bal_ok = build_weights_with_diff(c->dlssd_path, bal_path, c->w, derr);
            }
            if (!bal_ok) {
                std::string serr;
                if (!build_weights(c->dlssd_path, c->w, serr)) throw std::runtime_error("nvngx_dlssd.dll: " + serr);
            }
            std::string rollback_note;
            {
                std::lock_guard l(c->m);
                c->v2_want = false;
                c->v2_weights_path.clear();
                c->patch_applied = bal_ok;
                c->headfa_want = bal_ok;
                c->active_preset = bal_ok ? ONR_RR_PRESET_BALANCED : ONR_RR_PRESET_FULL;
                c->preset_note = bal_ok ? "fallback to Balanced (v2 build failed)" : "fallback to Full (v2 build failed)";
                rollback_note = c->preset_note;
            }
            g_log("v2 kernels unavailable after build_lite; rolled back (%s)", rollback_note.c_str());
        }
        if (need_slim_rollback && !need_hfa_rollback) {
            const std::wstring compat_path = (std::filesystem::path(c->data_dir) / L"patches" / L"ultra_perf_compat.onrwdiff").wstring();
            std::string derr;
            bool compat_ok = build_weights_with_diff(c->dlssd_path, compat_path, c->w, derr);
            if (!compat_ok) {
                std::string serr;
                if (!build_weights(c->dlssd_path, c->w, serr)) throw std::runtime_error("nvngx_dlssd.dll: " + serr);
            }
            std::string rollback_note;
            {
                std::lock_guard l(c->m);
                c->slim_want = false;
                c->slim_weights_path.clear();
                c->patch_applied = compat_ok;
                c->headfa_want = compat_ok;
                c->active_preset = !compat_ok && c->gfx11_shaders ? ONR_RR_PRESET_FULL : ONR_RR_PRESET_ULTRA_PERFORMANCE;
                c->preset_note = compat_ok
                                     ? (c->w.diff_profile_tag.empty() ? "ultra_perf_compat (L1 slim build failed)" : c->w.diff_profile_tag)
                                     : (c->gfx11_shaders ? "fallback to Full (L1 slim and compat failed)" : "0-step Mode 5 L2 (L1 slim build failed)");
                rollback_note = c->preset_note;
            }
            g_log("L1 Slim kernels unavailable after build_lite; rolled back ultra_performance (%s)", rollback_note.c_str());
        }
        if (need_hfa_rollback) {
            bool is_custom_diff = false;
            {
                std::lock_guard l(c->m);
                is_custom_diff = c->custom_diff_applied;
            }
            if (is_custom_diff) {
                throw std::runtime_error("ONR_RR_DIFF_PATH requires 4-Dec HeadFA kernels, which failed to build");
            }
            std::string serr;
            if (!build_weights(c->dlssd_path, c->w, serr)) throw std::runtime_error("nvngx_dlssd.dll: " + serr);
            std::string rollback_note;
            {
                std::lock_guard l(c->m);
                c->patch_applied = false;
                c->custom_weights = c->w.from_onrw || slim_env_requested() || v2_weights_env_requested();
                c->headfa_want = false;
                c->slim_want = false;
                c->slim_weights_path.clear();
                if (!c->gfx11_shaders && c->requested_preset == ONR_RR_PRESET_ULTRA_PERFORMANCE) {
                    c->active_preset = ONR_RR_PRESET_ULTRA_PERFORMANCE;
                    c->preset_note = "0-step Mode 5 L2 (HeadFA build failed)";
                } else {
                    c->active_preset = ONR_RR_PRESET_FULL;
                    c->preset_note = "fallback to Full (HeadFA build failed)";
                }
                rollback_note = c->preset_note;
            }
            g_log("HeadFA kernels unavailable after build_lite; reloaded stock DLL weights (%s)", rollback_note.c_str());
        }
        c->built = true;
    } catch (const std::exception& e) {
        std::lock_guard l(c->m);
        c->state = ONR_RR_STATE_FAILED;
        c->set_message(std::string("network not built: ") + exception_what(e));
    }
    c->building = false;
}

// Build-declared fast-mode variants matching gpu/fastmode.cmake & asi/build/build_shaders.py (41 _lt, 18 _lx).
static const std::vector<std::string>& declared_core_lt_stems() {
    static const std::vector<std::string> v = {
        "pooled_history2", "enc0_attr_f", "post_f", "downsample", "downsample_tl", "dfn_export", "dfn_import",
        "post_dlt_f", "enc0_stage_32_64_f", "enc0_stage_32_64_k32_f", "enc_stage_64_64_96_f", "enc_stage_96_128_128_f",
        "enc_stage_128_128_160_f", "enc_stage_160_256_160_f", "enc_stage_160_256_0_f",
        "dec_up_160_256_160_f", "dec_dfn_160_256_f", "dec_up_128_128_160_f", "dec_dfn_128_128_f",
        "dec_up_96_128_128_f", "dec_dfn_96_128_f", "dec_up_64_64_96_f", "dec_dfn_64_64_f",
        "dec_up_32_64_64_f", "dec_head_32_64_f",
    };
    return v;
}
static const std::vector<std::string>& declared_wide_lt_stems() {
    static const std::vector<std::string> v = {"enc0_attr_f_w", "enc0_stage_32_64_f_w"};
    return v;
}
static const std::vector<std::string>& declared_direct_lt_stems() {
    static const std::vector<std::string> v = {"d3d_downsample", "d3d_downsample_tl", "d3d_enc0_attr_f", "d3d_enc0_attr_f_w"};
    return v;
}
static const std::vector<std::string>& declared_lx_stems() {
    static const std::vector<std::string> v = {
        "enc0_attr_f", "enc0_attr_f_w", "d3d_enc0_attr_f", "d3d_enc0_attr_f_w",
        "post_f", "post_dlt_f",
        "enc0_stage_32_64_f", "enc0_stage_32_64_k32_f", "dec_up_32_64_64_f", "dec_head_32_64_f", "enc0_stage_32_64_f_w",
        "enc_stage_64_64_96_f", "dec_up_64_64_96_f", "dec_dfn_64_64_f",
        "enc_stage_96_128_128_f", "dec_up_96_128_128_f", "dec_dfn_96_128_f",
        "dec_up_128_128_160_f",
    };
    return v;
}

// the cheaper kernels, beside the running ones; until they are ready the frames stay on the others
void build_lite(Ctx* c) {
    Gpu& d = c->use_d3d ? static_cast<Gpu&>(*c->dx) : static_cast<Gpu&>(c->dev);
    const char* be = c->vk_host ? "vulkan-host" : c->use_d3d ? "d3d12" : "vulkan-bridge";
    auto t0 = std::chrono::steady_clock::now();
    auto collect_lt_stems = [&]() {
        std::vector<std::string> req = declared_core_lt_stems();
        for (const auto& s : declared_wide_lt_stems()) req.push_back(s);
        if (c->use_d3d || (c->vk_host && c->direct_ok) || c->net.has("d3d_downsample") || c->net.has("d3d_enc0_attr_f")) {
            for (const auto& s : declared_direct_lt_stems()) req.push_back(s);
        }
        if (flow_env_enabled() || c->net.has("enc_stage_96_128_128_fl")) {
            for (const auto& s : Engine::flow_kernel_names()) req.push_back(s);
        }
        return req;
    };
    try {
        const bool env_slim = Engine::slim_env_enabled();
        const bool env_v2 = Engine::v2_weights_env_enabled();
        bool bundled_slim = false;
        bool bundled_v2 = false;
        std::wstring bundled_v2_path;
        {
            std::lock_guard l(c->m);
            bundled_slim = c->slim_want && !env_slim;
            bundled_v2 = c->v2_want && !env_v2;
            if (bundled_v2) bundled_v2_path = c->v2_weights_path;
        }
        const bool slim_on = env_slim || bundled_slim;
        const bool v2_on = env_v2 || bundled_v2;
        if ((slim_on || v2_on) && c->lx_want) {
            throw std::runtime_error(kSlimLxError);
        }
        const uint32_t h0 = c->use_d3d ? c->dx->cache_hits() : c->dev.aco_cache_hits(),
                       m0 = c->use_d3d ? c->dx->cache_misses() : c->dev.aco_cache_misses();
        const std::vector<std::string> lt_req = collect_lt_stems();
        load_named(c, c->net_lite, d, be, "fast_lt", lt_req, "_lt");
        if (c->net_lite.names().size() != lt_req.size())
            throw std::runtime_error(format_pipeline_error(c, be, "fast_lt", "<set>",
                "loaded fast_lt kernel count mismatch (" + std::to_string(c->net_lite.names().size()) + "/" + std::to_string(lt_req.size()) + ")"));
        bool lx_ok = false;
        size_t lx_loaded_count = 0;
        std::string lx_err;
        if (c->gfx11_shaders) {
            try {
                const std::unordered_set<std::string> lt_set(lt_req.begin(), lt_req.end());
                std::vector<std::string> lx_req;
                for (const auto& s : declared_lx_stems()) {
                    if (lt_set.count(s)) lx_req.push_back(s);
                }
                load_named(c, c->net_lx, d, be, "fast_lx", lx_req, "_lx");
                if (c->net_lx.names().size() != lx_req.size())
                    throw std::runtime_error(format_pipeline_error(c, be, "fast_lx", "<set>",
                        "loaded fast_lx kernel count mismatch (" + std::to_string(c->net_lx.names().size()) + "/" + std::to_string(lx_req.size()) + ")"));
                lx_loaded_count = lx_req.size();
                std::vector<std::string> backfill;
                for (const auto& s : lt_req) {
                    if (!c->net_lx.has(s)) backfill.push_back(s);
                }
                load_named(c, c->net_lx, d, be, "fast_lx", backfill, "_lt");
                if (c->net_lx.names().size() != lt_req.size())
                    throw std::runtime_error(format_pipeline_error(c, be, "fast_lx", "<set>",
                        "fast_lx combined kernel count mismatch (" + std::to_string(c->net_lx.names().size()) + "/" + std::to_string(lt_req.size()) + ")"));
                lx_ok = true;
            } catch (const std::exception& e) {
                c->net_lx.unload(d);
                lx_err = e.what();
            }
        }
        // RDNA3 (shaders-gfx11) 4-Dec HeadFA, L1 Slim, and v2 kernels; skipped completely on RDNA4.
        bool hfa4_loaded = false;
        if (c->gfx11_shaders && hfa4_spvs_present(c->shader_dir)) {
            try {
                load_named(c, c->net_lite, d, be, "fast_hfa4", declared_hfa4_lt_stems(), "_lt");
                hfa4_loaded = true;
                for (const auto& s : declared_hfa4_lt_stems()) {
                    if (!c->net_lite.has(s)) { hfa4_loaded = false; break; }
                }
                if (hfa4_loaded) g_log("4-Dec HeadFA kernels ready (%zu pipelines)", declared_hfa4_lt_stems().size());
            } catch (const std::exception& e) {
                hfa4_loaded = false;
                g_log("4-Dec HeadFA kernels unavailable: %s", e.what());
            }
        }
        {
            std::lock_guard l(c->m);
            c->hfa4_ok = hfa4_loaded;
        }
        bool slim_loaded = false;
        if (c->gfx11_shaders && slim_on) {
            const auto slim_stems = Engine::slim_required_stems();
            if (env_slim) {
                load_named(c, c->net_lite, d, be, "fast_slim", slim_stems, "_lt");
                slim_loaded = true;
                g_log("L1 Slim kernels ready (%zu pipelines)", slim_stems.size());
            } else {
                try {
                    load_named(c, c->net_lite, d, be, "fast_slim", slim_stems, "_lt");
                    slim_loaded = true;
                    for (const auto& s : slim_stems) {
                        if (!c->net_lite.has(s)) { slim_loaded = false; break; }
                    }
                    if (slim_loaded) g_log("L1 Slim kernels ready (%zu pipelines)", slim_stems.size());
                } catch (const std::exception& e) {
                    slim_loaded = false;
                    g_log("L1 Slim kernels unavailable: %s", e.what());
                }
            }
        }
        {
            std::lock_guard l(c->m);
            c->slim_ok = slim_loaded;
        }
        bool v2_loaded = false;
        if (c->gfx11_shaders) {
            const bool want_direct = c->use_d3d || (c->vk_host && c->direct_ok) || c->net.has("d3d_enc0_attr_f");
            const auto v2_stems = Engine::v2_required_stems(want_direct, bundled_v2_path, bundled_v2, c->gfx11_shaders);
            if (!v2_stems.empty()) {
                if (env_v2) {
                    load_named(c, c->net_lite, d, be, "fast_v2", v2_stems, "_lt");
                    v2_loaded = true;
                    g_log("OtterRR v2 kernels ready (%zu pipelines)", v2_stems.size());
                } else {
                    try {
                        load_named(c, c->net_lite, d, be, "fast_v2", v2_stems, "_lt");
                        v2_loaded = true;
                        for (const auto& s : v2_stems) {
                            if (!c->net_lite.has(s)) { v2_loaded = false; break; }
                        }
                        if (v2_loaded) g_log("OtterRR v2 kernels ready (%zu pipelines)", v2_stems.size());
                    } catch (const std::exception& e) {
                        v2_loaded = false;
                        g_log("OtterRR v2 kernels unavailable: %s", e.what());
                    }
                }
            }
        }
        {
            std::lock_guard l(c->m);
            c->v2_ok = v2_loaded;
        }
        std::string fail_msg;
        {
            std::lock_guard l(c->m);
            if (c->gfx11_shaders && (slim_on || v2_on) && c->lx_want) {
                c->engine.set_lite(nullptr);
                c->engine.set_lite_on(false);
                c->engine.set_deep_on(false);
                c->net_lite.unload(d);
                c->net_lx.unload(d);
                c->lite_built = false;
                c->lite_failed = true;
                c->lx_built = false;
                c->lx_failed = true;
                c->lx_error = kSlimLxError;
                c->state = ONR_RR_STATE_FAILED;
                fail_msg = kSlimLxError;
                c->set_message(fail_msg);
            } else if (!c->gfx11_shaders) {
                c->lx_built = false;
                c->lx_failed = false;
                c->lx_error.clear();
            } else if (lx_ok) {
                c->lx_built = true;
                c->lx_failed = false;
                c->lx_error.clear();
            } else {
                c->lx_built = false;
                c->lx_failed = true;
                c->lx_error = lx_err;
                if (c->lx_want) {
                    c->engine.set_lite(nullptr);
                    c->engine.set_lite_on(false);
                    c->engine.set_deep_on(false);
                    if (c->aco_strict) {
                        c->state = ONR_RR_STATE_FAILED;
                        fail_msg = lx_err;
                        c->set_message(fail_msg);
                    }
                }
            }
            if (fail_msg.empty()) c->lite_built = true;
        }
        if (!fail_msg.empty()) {
            g_log("experimental fast mode not available: %s", fail_msg.c_str());
            return;
        }
        if (c->gfx11_shaders) {
            g_log("experimental level: %zu kernels of its own%s",
                  lx_ok ? lx_loaded_count : size_t(0),
                  lx_ok ? "" : (std::string(" (unavailable: ") + lx_err + ")").c_str());
        }
        g_log("fast mode kernels ready (%zu pipelines: %u from cache, %u built, compiler=%s) in %.2f s",
              c->net_lite.names().size(),
              (c->use_d3d ? c->dx->cache_hits() : c->dev.aco_cache_hits()) - h0,
              (c->use_d3d ? c->dx->cache_misses() : c->dev.aco_cache_misses()) - m0,
              active_compiler_label(c),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } catch (const std::exception& e) {
        {
            std::lock_guard l(c->m);
            c->engine.set_lite(nullptr);
            c->engine.set_lite_on(false);
            c->engine.set_deep_on(false);
            c->net_lite.unload(d);
            c->net_lx.unload(d);
            c->lite_built = false;
            c->lite_failed = true;
            c->lx_built = false;
            c->lx_failed = true;
            c->lx_error = e.what();
            if (c->aco_strict || slim_env_requested() || v2_weights_env_requested()) {
                c->state = ONR_RR_STATE_FAILED;
                c->set_message(e.what());
            }
        }
        g_log("fast mode not available: %s", e.what());
    }
}

void start_build(Ctx* c) {
    if (c->building.exchange(true)) return;
    if (c->builder.joinable()) c->builder.join();
    c->builder = std::thread(build_network, c);
}

Buffer make_buffer(Gpu& d, size_t n) {
    Buffer b = d.create_unzeroed(n + 64);
    d.fill(b, 0);
    return b;
}

// the guides in the kernels' formats, on the device that runs the frames (preallocated up to max_render for DRS)
void ensure_guides(Ctx* c, Gpu& d, I2 render) {
    I2 cap{std::max({render.x, c->max_render.x, c->guide_size.x}),
           std::max({render.y, c->max_render.y, c->guide_size.y})};
    if (c->guides_dev == &d && cap.x <= c->guide_size.x && cap.y <= c->guide_size.y) return;
    if (c->guides_dev)
        for (auto& b : c->guides)
            if (b.addr) c->guides_dev->destroy(b);
    c->guide_size = {};
    c->guides_dev = &d;
    size_t px = size_t(cap.x) * cap.y;
    const size_t bpp[G_COUNT] = {8, 4, 4, 8, 2, 4, 4, 2, 0, 8, 4, 4};   // the rest: on their first frame (record_frame)
    const bool skip_prealloc_guides = (c->use_d3d && c->direct_ok) || (c->vk_host && c->vk_direct_in_ok);
    if (!skip_prealloc_guides) {
        struct BatchScope {
            Gpu& dev;
            bool active = true;
            void commit() {
                active = false;
                dev.end_batch();
            }
            ~BatchScope() {
                if (!active) return;
                try { dev.end_batch(); } catch (...) {}
            }
        } batch{d};
        d.begin_batch();
        for (int i = 0; i < G_COUNT; ++i)
            if (bpp[i]) c->guides[i] = make_buffer(d, px * bpp[i]);
        batch.commit();
    }
    c->guide_size = cap;
}

// ingest push constants (gpu/shaders/ingest.comp): every guide in one dispatch
struct IngestPC {
    uint32_t pad[3];
    float depth_sign;
    uint64_t src;
    uint64_t dst[8];
    uint32_t g[8][4];   // offset, pitch, format | kind << 8 | flags << 16 | channel << 24, base x | y << 16
    I2 size;
    float proj[4];
};
static_assert(sizeof(IngestPC) <= 256);
struct PackPC {
    uint64_t src, dst;
    I2 src_size, dst_size;
    uint32_t pitch, fmt;
};

// the projection that turns hardware depth into view depth, and the sign that makes view depth positive ahead
void depth_projection(const OnrRrFrame& f, float proj[4], float& sign) {
    const float persp[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, -0.1f, 0};
    bool zero = true;
    for (int i = 0; i < 16; ++i)
        if (f.view_to_clip[i] != 0.0f) { zero = false; break; }
    const float* m = zero ? persp : f.view_to_clip;
    proj[0] = m[10], proj[1] = m[11], proj[2] = m[14], proj[3] = m[15];
    sign = m[11] < 0 ? -1.0f : 1.0f;
}

// the part of the layer's motion vectors the downsample reads: from the subrect, at most the output size
I2 tlmv_extent(const Ctx* c, const Job& j) {
    const Copy& cp = j.in[G_TLMV];
    if (!cp.present) return {};
    const int64_t w = int64_t(cp.tw) - j.f.transparency_motion.x, h = int64_t(cp.th) - j.f.transparency_motion.y;
    return {int32_t(std::clamp<int64_t>(w, 1, c->out_size.x)), int32_t(std::clamp<int64_t>(h, 1, c->out_size.y))};
}

EngineFrame engine_frame(const Ctx* c, const Job& j) {
    const OnrRrFrame& f = j.f;
    float proj[4], sign;
    depth_projection(f, proj, sign);
    EngineFrame ef;
    ef.render = {int32_t(f.render_width), int32_t(f.render_height)}, ef.output = c->out_size;
    ef.jitter[0] = f.jitter_x, ef.jitter[1] = f.jitter_y;
    ef.mv_scale[0] = f.mv_scale_x, ef.mv_scale[1] = f.mv_scale_y;
    memcpy(ef.world_to_view, f.world_to_view, sizeof ef.world_to_view);
    memcpy(ef.view_to_clip, f.view_to_clip, sizeof ef.view_to_clip);
    ef.depth_sign = sign;
    ef.reset = (f.flags & ONR_RR_FRAME_RESET) != 0;
    ef.mv_jittered = (f.flags & ONR_RR_FRAME_MV_JITTERED) != 0;
    if (j.in[G_TL].present) ef.transparency = c->guides[G_TL].addr;
    if (j.in[G_DM].present) ef.disocclusion = c->guides[G_DM].addr;
    if (j.in[G_SSS].present) ef.sss = c->guides[G_SSS].addr;
    if (j.in[G_RESP].present) ef.responsivity = c->guides[G_RESP].addr;
    if (j.in[G_CBT].present) ef.color_before_transparency = c->guides[G_CBT].addr;
    if (j.in[G_DOF].present) ef.depth_of_field = c->guides[G_DOF].addr;
    if (j.in[G_SMV].present) ef.specular_motion = c->guides[G_SMV].addr;
    if (j.in[G_TL].present && j.in[G_TLO].present) ef.transparency_opacity = c->guides[G_TLO].addr;
    if (j.in[G_TL].present && j.in[G_TLMV].present)
        ef.transparency_motion = c->guides[G_TLMV].addr, ef.transparency_motion_size = tlmv_extent(c, j);
    ef.no_hit = !j.in[G_HIT].present;
    return ef;
}

// where one recording goes: the Vulkan device or the D3D12 one, its ingest / pack kernels, the buffers the guides
// were copied into, the output rows go to and the denoised image goes through, and the network's two queries
struct Rec {
    Gpu& d;
    const Kernels& k;
    uint64_t input, output, image;
    uint32_t* qnet;
    const char* ingest = "ingest";
    const char* pack = "pack";
    uint32_t out_fmt = 0, out_pitch = 0;   // D3D12 straight into the output texture: TF_RGBA16F | 256, x | y << 16
    ID3D12GraphicsCommandList* diagnostic_list = nullptr;
};

template <size_t N> void rr_marker(ID3D12GraphicsCommandList* list, const wchar_t (&label)[N]) {
    if (list) list->SetMarker(0, label, sizeof(label));
}

#ifdef OPENRR_TEST_HOOKS
std::atomic<bool> g_test_no_direct_guides{false};
std::atomic<bool> g_test_force_pack_out16{false};
#endif

// ONR_RR_DIRECT_GUIDES=0 (measurements): the ingest writes the guides even where the network can read them itself
const bool g_no_direct_guides = getenv("ONR_RR_DIRECT_GUIDES") && !strcmp(getenv("ONR_RR_DIRECT_GUIDES"), "0");

inline bool no_direct_guides() {
#ifdef OPENRR_TEST_HOOKS
    if (g_test_no_direct_guides.load(std::memory_order_relaxed)) return true;
#endif
    return g_no_direct_guides;
}

inline bool is_tight_rgba16f_output(const Ctx* c, const Job& j) {
#ifdef OPENRR_TEST_HOOKS
    if (g_test_force_pack_out16.load(std::memory_order_relaxed)) return false;
#endif
    return c->out_size.x > 0 && c->out_size.y > 0 &&
           j.out_tf == TF_RGBA16F &&
           j.out_pitch == uint32_t(c->out_size.x) * 8u &&
           j.out_bytes >= uint64_t(c->out_size.x) * uint64_t(c->out_size.y) * 8ull;
}

inline bool can_direct_rgba16f_buffer_output(const Ctx* c, const Rec& r, const Job& j, bool network, bool img) {
    return network && !img && !r.out_fmt && r.output != 0 && is_tight_rgba16f_output(c, j);
}

void record_pack(Ctx* c, Rec& r, Job& j) {
    rr_marker(r.diagnostic_list, L"OpenRR: pack output");
    if (!c->out16.addr) c->out16 = r.d.create(size_t(c->out_size.x) * c->out_size.y * 8 + 64);
    r.d.barrier();
    PackPC pk{c->out16.addr, r.output, c->out_size, c->out_size, r.out_fmt ? r.out_pitch : j.out_pitch, r.out_fmt ? r.out_fmt : uint32_t(j.out_tf)};
    r.d.dispatch(r.k[r.pack], &pk, sizeof pk, div_up(c->out_size.x, 16), div_up(c->out_size.y, 16));
}

// ABI 2, second submit (ABI 4: RecordPost): the host's edit back in, the post, the downsample and the output
void record_post(Ctx* c, Rec& r, Job& j, Tf edited) {
    DfnImport in;
    DfnEdit edit = DfnEdit::none;
    if (edited != TF_NONE) {
        in = DfnImport{r.image, (j.f.render_width * tf_bytes(edited) + 255) & ~255u, uint32_t(edited)};
        edit = j.edit == ONR_RR_EDIT_DISPLAY ? DfnEdit::display : DfnEdit::loop;
    }
    const bool img = r.out_fmt && c->engine.output_image_ok();
    const bool direct_buf_out = can_direct_rgba16f_buffer_output(c, r, j, true, img);
    c->engine.set_output_image(img);
    if (!img && !direct_buf_out && !c->out16.addr) c->out16 = r.d.create(size_t(c->out_size.x) * c->out_size.y * 8 + 64);
    r.qnet[0] = r.d.queries();
    r.d.stamp();
    c->engine.record_post(engine_frame(c, j), img ? uint64_t(r.out_pitch) : (direct_buf_out ? r.output : c->out16.addr), edit, in);
    c->engine.set_output_image(false);
    r.d.stamp();
    r.qnet[1] = r.d.queries();
    if (!img && !direct_buf_out) record_pack(c, r, j);
#ifdef OPENRR_TEST_HOOKS
    c->last_frame_diag.network = 1;
    c->last_frame_diag.direct_out = (r.out_fmt != 0) ? 1 : 0;
    c->last_frame_diag.direct_buf_out = direct_buf_out ? 1 : 0;
    c->last_frame_diag.out16_bytes = c->out16.addr ? c->out16.size : 0;
#endif
}

// network: the whole frame, or with split (ABI 2) only up to the denoised image, exported for the host
void record_frame(Ctx* c, Rec& r, Job& j, bool network, bool split = false) {
    Gpu& d = r.d;
    const OnrRrFrame& f = j.f;
    I2 render{int32_t(f.render_width), int32_t(f.render_height)};
    float proj[4], sign;
    depth_projection(f, proj, sign);
    IngestPC ip{{}, sign, r.input, {}, {}, render, {proj[0], proj[1], proj[2], proj[3]}};
    // guide slot from the game's texture src (absent: zeros)
    auto guide = [&](int slot, int src, uint32_t kind, uint32_t flags, uint32_t channel) {
        const Copy& cp = j.in[src];
        ip.dst[slot] = c->guides[slot].addr;
        if (!cp.present) flags = 4, channel = 0;
        if (cp.present && cp.direct) flags |= 8;
        ip.g[slot][0] = cp.direct ? uint32_t(src) : uint32_t(cp.offset), ip.g[slot][1] = cp.pitch;
        ip.g[slot][2] = uint32_t(cp.tf) | kind << 8 | flags << 16 | channel << 24;
        ip.g[slot][3] = cp.x | cp.y << 16;
    };
    const bool packed = (f.flags & ONR_RR_FRAME_ROUGHNESS_PACKED) || !j.in[G_ROUGH].present;
    const bool unpack = (f.flags & ONR_RR_FRAME_NORMALS_UNPACK) || tf_unorm(j.in[G_NORMALS].tf);
    guide(G_COLOR, G_COLOR, 0, 0, 0);
    guide(G_ALBEDO, G_ALBEDO, 1, 0, 0);
    guide(G_SPEC, G_SPEC, 1, 0, 0);
    guide(G_NORMALS, G_NORMALS, 2, unpack ? 1 : 0, 0);
    if (packed) guide(G_ROUGH, G_NORMALS, 3, 0, 3);
    else guide(G_ROUGH, G_ROUGH, 3, 0, 0);
    guide(G_DEPTH, G_DEPTH, 4, (f.flags & ONR_RR_FRAME_HW_DEPTH) ? 2 : 0, 0);
    guide(G_MV, G_MV, 5, 0, 0);
    guide(G_HIT, G_HIT, 3, 0, 0);
    // D3D12: the network reads the guides given as views (and the absent ones) itself, the same words through a table;
    // the ingest runs only for the copied ones
    GuideTable gt{};
    const bool wide = j.in[G_DOF].present || j.in[G_RESP].present;
    const bool direct_ok_for_frame = wide ? c->engine.direct_wide_guides_ok() : c->engine.direct_guides_ok();
    const bool direct = network && !strcmp(r.ingest, "d3d_ingest") && direct_ok_for_frame && !no_direct_guides();
    bool ingest = true;
    if (direct) {
        memcpy(gt.g, ip.g, sizeof gt.g);
        memcpy(gt.proj, ip.proj, sizeof gt.proj);
        gt.depth_sign = ip.depth_sign;
        ingest = false;
        const size_t bpp8[8] = {8, 4, 4, 8, 2, 4, 4, 2};
        for (int s = 0; s < 8; ++s) {
            gt.buf[s] = ip.dst[s];
            if (((ip.g[s][2] >> 16) & 12u) != 0) {
                ip.dst[s] = 0;
            } else {
                if (!c->guides[s].addr)
                    c->guides[s] = d.create(size_t(c->guide_size.x) * c->guide_size.y * bpp8[s] + 64);
                ip.dst[s] = gt.buf[s] = c->guides[s].addr;
                ingest = true;
            }
        }
        // Reclaim the temporary colour buffer lazily created during BUILDING once steady-state direct guides take over.
        if (!ingest && c->vk_host && c->guides[G_COLOR].addr) {
            d.destroy(c->guides[G_COLOR]);
            gt.buf[G_COLOR] = 0;
        }
    }
    bool ran_ingest = false;
    if (ingest) {
        rr_marker(r.diagnostic_list, L"OpenRR: ingest inputs");
        const size_t bpp8[8] = {8, 4, 4, 8, 2, 4, 4, 2};
        for (int s = 0; s < 8; ++s) {
            if (!direct && (network || s == G_COLOR) && !c->guides[s].addr)
                c->guides[s] = d.create(size_t(c->guide_size.x) * c->guide_size.y * bpp8[s] + 64), ip.dst[s] = c->guides[s].addr;
        }
        d.dispatch(r.k[r.ingest], &ip, sizeof ip, div_up(render.x, 16), div_up(render.y, 16));
        ran_ingest = true;
    }
    // the layer read by d3d_downsample_tl from the game's texture (the output written in place, no hop): not ingested
    const bool tl_view = network && !split && direct && j.in[G_TL].present && j.in[G_TL].direct && r.out_fmt && c->engine.output_image_ok();
    // the SSS guide and the mask (clamped or not; without its diagnostic invert or scale) read by d3d_enc0_attr from the game's views
    const bool sss_view = direct && j.in[G_SSS].present && j.in[G_SSS].direct;
    const bool dm_view = direct && j.in[G_DM].present && j.in[G_DM].direct &&
                         !(f.flags & ONR_RR_FRAME_DM_INVERT) && !(f.disocclusion_mask_scale > 0.0f && f.disocclusion_mask_scale != 1.0f);
    if (network) {
        // the optional guides the game gave, in dispatches of their own (eight slots each, the others without a
        // destination): the transparency layer, ColorBeforeTransparency and the layer's opacity as rgba16f, the
        // disocclusion mask, the SSS guide, the responsivity mask and the depth of field guide as r32f (kind 4 without
        // hardware depth), the reflections' and the layer's motion vectors as rg16f
        const int opt[] = {G_TL, G_DM, G_SSS, G_RESP, G_CBT, G_DOF, G_SMV, G_TLO};
        const uint32_t kind[] = {0, 4, 4, 4, 0, 4, 5, 0};
        const size_t bpp[] = {8, 4, 4, 4, 8, 4, 4, 8};
        IngestPC tp{{}, 1.0f, r.input, {}, {}, render, {}};
        const float dm_scale = f.disocclusion_mask_scale > 0.0f ? f.disocclusion_mask_scale : 1.0f;
        tp.proj[0] = dm_scale;   // read with flag 64 only
        int k = 0;
        for (int o = 0; o < int(std::size(opt)); ++o) {
            const Copy& cp = j.in[opt[o]];
            if (!cp.present || (opt[o] == G_TL && tl_view) || (opt[o] == G_SSS && sss_view) || (opt[o] == G_DM && dm_view)) continue;
            Buffer& gb = c->guides[opt[o]];
            if (!gb.addr) gb = d.create(size_t(c->guide_size.x) * c->guide_size.y * bpp[o] + 64);   // fully written below
            tp.dst[k] = gb.addr;
            tp.g[k][0] = cp.direct ? uint32_t(opt[o]) : uint32_t(cp.offset), tp.g[k][1] = cp.pitch;
            const bool invert = opt[o] == G_DM && (f.flags & ONR_RR_FRAME_DM_INVERT);
            const bool clamp01 = opt[o] == G_DM && (f.flags & ONR_RR_FRAME_DM_CLAMP);
            const bool scale = opt[o] == G_DM && dm_scale != 1.0f;
            tp.g[k][2] = uint32_t(cp.tf) | kind[o] << 8 | (cp.direct ? 8u << 16 : 0u) | (invert ? 16u << 16 : 0u) |
                         (clamp01 ? 32u << 16 : 0u) | (scale ? 64u << 16 : 0u);
            tp.g[k][3] = cp.x | cp.y << 16;
            if (++k == 8) {
                d.dispatch(r.k[r.ingest], &tp, sizeof tp, div_up(render.x, 16), div_up(render.y, 16));
                ran_ingest = true;
                k = 0;
                memset(tp.dst, 0, sizeof tp.dst);
            }
        }
        if (k) {
            d.dispatch(r.k[r.ingest], &tp, sizeof tp, div_up(render.x, 16), div_up(render.y, 16));
            ran_ingest = true;
        }
        // the layer's motion vectors: NGX reads them at the output pixel, so they come in up to the output size
        if (const Copy& cp = j.in[G_TLMV]; cp.present && j.in[G_TL].present) {
            const I2 ext = tlmv_extent(c, j);
            Buffer& gb = c->guides[G_TLMV];
            if (!gb.addr) gb = d.create(size_t(c->out_size.x) * c->out_size.y * 4 + 64);
            IngestPC mp{{}, 1.0f, r.input, {}, {}, ext, {}};
            mp.dst[0] = gb.addr;
            mp.g[0][0] = uint32_t(cp.offset), mp.g[0][1] = cp.pitch;   // slot 17: always copied
            mp.g[0][2] = uint32_t(cp.tf) | 5u << 8;
            mp.g[0][3] = cp.x | cp.y << 16;
            d.dispatch(r.k[r.ingest], &mp, sizeof mp, div_up(ext.x, 16), div_up(ext.y, 16));
            ran_ingest = true;
        }
    }
    if (network) {
#ifdef OPENRR_TEST_HOOKS
        c->last_ran_ingest = ran_ingest;
#endif
        if (ran_ingest) d.barrier();
        const bool flow = flow_env_enabled();
        c->engine.set_flow(flow);
        if (int(flow) != c->logged_flow) {
            g_log("small levels: %s", flow ? "row flags (ONR_RR_FLOW=1)" : "barriers");
            c->logged_flow = int(flow);
        }
        if (c->pending_reset) {
            j.f.flags |= ONR_RR_FRAME_RESET;
            c->pending_reset = false;
        }
        EngineFrame ef = engine_frame(c, j);
        if (ef.reset) ++c->resets_interval;
        if (tl_view) ef.transparency = 0, ef.transparency_view = G_TL + 1, ef.transparency_origin = j.in[G_TL].x | j.in[G_TL].y << 16;
        auto view = [&](int s) { return 1ull << 63 | uint64_t(j.in[s].x | j.in[s].y << 16) << 8 | uint64_t(s); };
        if (sss_view) ef.sss = view(G_SSS);
        if (dm_view) ef.disocclusion = view(G_DM) | uint64_t((f.flags & ONR_RR_FRAME_DM_CLAMP) != 0) << 40;
        Guides g{c->guides[G_COLOR].addr, c->guides[G_ALBEDO].addr, c->guides[G_SPEC].addr, c->guides[G_NORMALS].addr,
                 c->guides[G_ROUGH].addr, c->guides[G_DEPTH].addr, c->guides[G_MV].addr, c->guides[G_HIT].addr, direct ? &gt : nullptr};
        r.qnet[0] = d.queries();
        d.stamp();
        if (split) {
            c->engine.record_net(ef, g, r.image, j.image_pitch, j.edit == ONR_RR_EDIT_LOOP ? DfnEdit::loop : DfnEdit::display, j.image_half);
            d.stamp();
            r.qnet[1] = d.queries();
#ifdef OPENRR_TEST_HOOKS
            c->last_frame_diag = {ran_ingest ? 1 : 0, direct ? 1 : 0, (r.out_fmt != 0) ? 1 : 0, 0,
                                  tl_view ? 1 : 0, sss_view ? 1 : 0, dm_view ? 1 : 0, 1,
                                  c->out16.addr ? c->out16.size : 0, ef.reset ? 1 : 0};
#endif
            return;
        }
        // straight into the output texture (img) or tightly packed RGBA16F output buffer (direct_buf_out): downsample writes it, no pack
        const bool img = r.out_fmt && c->engine.output_image_ok();
        const bool direct_buf_out = can_direct_rgba16f_buffer_output(c, r, j, true, img);
        c->engine.set_output_image(img);
        if (!img && !direct_buf_out && !c->out16.addr) c->out16 = d.create(size_t(c->out_size.x) * c->out_size.y * 8 + 64);
        rr_marker(r.diagnostic_list, L"OpenRR: network and downsample");
        c->engine.record(ef, g, img ? uint64_t(r.out_pitch) : (direct_buf_out ? r.output : c->out16.addr));
        c->last_direct_in = direct;
        c->last_direct_out = (r.out_fmt != 0);
        c->last_direct_out_downsample = img;
        if (direct && !ingest && c->last_fallback_in.empty()) {
            // fully direct core guides
        } else if (!direct && c->vk_host && c->last_fallback_in.empty()) {
            if (no_direct_guides()) c->last_fallback_in = "ONR_RR_DIRECT_GUIDES=0";
            else if (!direct_ok_for_frame) c->last_fallback_in = c->engine.w64_mode_enabled()
                ? "w64 d3d_enc0/d3d_ae unavailable"
                : (wide ? "d3d_enc0_attr_f_w unavailable" : "d3d_enc0_attr_f/d3d_ae unavailable");
            else c->last_fallback_in = "ingest kernel is copy path";
        }
        if (c->use_d3d || c->vk_host) {
            const auto& fd = c->engine.last_frame_diag();
            const char* edit_str = fd.edit == DfnEdit::loop ? "loop" : (fd.edit == DfnEdit::display ? "display" : "off");
            const char* enc0_str = (fd.enc0_stem && fd.enc0_stem[0]) ? fd.enc0_stem : "none";
            const char* dec0_1_str = (fd.dec0_1_stem && fd.dec0_1_stem[0]) ? fd.dec0_1_stem : "none";
            const std::string reason_sfx = (fd.degrade_reason && fd.degrade_reason[0])
                ? (" reason=" + std::string(fd.degrade_reason)) : std::string();
            char path_buf[512];
            snprintf(path_buf, sizeof path_buf,
                     "runtime paths (%s): direct_guides=%u direct_output=%u w64=%u w64_fidelity=%u flow=%u(0x%04x) dec0_2win=%u post_turns=%u sampler=%u hist_opt=%u hist_rw=%u tl=%u(view=%u,opt=%u) edit=%s enc0=%s dec0_1=%s%s",
                     c->vk_host ? "vulkan-host" : "d3d12",
                     unsigned(direct), unsigned(img), unsigned(fd.w64_ran), unsigned(fd.w64_fidelity),
                     unsigned(fd.w64_flow), unsigned(fd.chain_mask),
                     unsigned(fd.dec0_2win), unsigned(fd.post_turns),
                     unsigned(fd.sampler), unsigned(fd.hist_opt), unsigned(fd.hist_rw_opt),
                     unsigned(fd.tl_active), unsigned(fd.tl_view), unsigned(fd.tl_hist_opt),
                     edit_str, enc0_str, dec0_1_str, reason_sfx.c_str());
            if (c->logged_paths != path_buf) {
                g_log("%s", path_buf);
                c->logged_paths = path_buf;
            }
        }
        c->engine.set_output_image(false);
        d.stamp();
        r.qnet[1] = d.queries();
        if (!img && !direct_buf_out) record_pack(c, r, j);
#ifdef OPENRR_TEST_HOOKS
        c->last_frame_diag = {ran_ingest ? 1 : 0, direct ? 1 : 0, (r.out_fmt != 0) ? 1 : 0, direct_buf_out ? 1 : 0,
                              tl_view ? 1 : 0, sss_view ? 1 : 0, dm_view ? 1 : 0, 1,
                              c->out16.addr ? c->out16.size : 0, ef.reset ? 1 : 0};
#endif
    } else {
        if ((f.flags & ONR_RR_FRAME_RESET) || (c->engine_ready && (render.x <= 16 || render.y <= 16)))
            c->pending_reset = true;
        c->last_direct_in = false;
        c->last_direct_out = (r.out_fmt != 0);
        c->last_direct_out_downsample = false;
        d.barrier();
        PackPC pk{c->guides[G_COLOR].addr, r.output, render, c->out_size, r.out_fmt ? r.out_pitch : j.out_pitch, r.out_fmt ? r.out_fmt : uint32_t(j.out_tf)};
        d.dispatch(r.k[r.pack], &pk, sizeof pk, div_up(c->out_size.x, 16), div_up(c->out_size.y, 16));
#ifdef OPENRR_TEST_HOOKS
        c->last_frame_diag = {ran_ingest ? 1 : 0, 0, (r.out_fmt != 0) ? 1 : 0, 0, 0, 0, 0, 0,
                              c->out16.addr ? c->out16.size : 0, 0};
#endif
    }
}

// ONR_RR_STAMPS (measurements): a timestamp around every dispatch, the intervals summed for the log
const bool g_stamps = getenv("ONR_RR_STAMPS") != nullptr;
// ONR_RR_GUIDE_STATS (diagnostics): the disocclusion mask and the SSS guide summed up in the log every 3 s
const bool g_guide_stats = getenv("ONR_RR_GUIDE_STATS") != nullptr;
void add_gaps(Ctx* c, const std::vector<uint64_t>& ts, double ms) {
    if (!g_stamps || ts.size() < 2) return;
    if (c->gaps.size() != ts.size() - 1) c->gaps.assign(ts.size() - 1, 0.0), c->gaps_n = 0;
    for (size_t i = 0; i + 1 < ts.size(); ++i) c->gaps[i] += double(ts[i + 1] - ts[i]) * ms;
    ++c->gaps_n;
}

// the GPU time of a submit whose work finished (0 when it was not timed); part adds its ingest / network / pack
float harvest(Ctx* c, int s, float part[3]) {
    if (!c->timed[s] || c->nq[s] < 2) return 0;
    c->timed[s] = false;
    std::vector<uint64_t> ts(c->nq[s]);
    if (vkGetQueryPoolResults(c->dev.vk(), c->qp[s], 0, c->nq[s], ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    c->span[s][0] = ts.front(), c->span[s][1] = ts.back();
    const double ms = c->dev.timestamp_period_ns() * 1e-6;
    add_gaps(c, ts, ms);
    const uint32_t a = c->qnet[s][0], b = c->qnet[s][1];
    if (b > a && b <= c->nq[s]) {
        part[0] += float(double(ts[a] - ts.front()) * ms);
        part[1] += float(double(ts[b - 1] - ts[a]) * ms);
        part[2] += float(double(ts.back() - ts[b - 1]) * ms);
    }
    return float(double(ts.back() - ts.front()) * ms);
}

// a hop's two submits, harvested, in QueryPerformanceCounter ticks (GetHopTiming)
void keep_hop_timing(Ctx* c, int s) {
    const uint64_t hop = c->hop_of[s];
    c->hop_of[s] = c->hop_of[s + kSlots] = 0;
    uint64_t gpu = 0, qpc = 0;
    LARGE_INTEGER fq;
    // a whole frame timed through ONR_RR_TIME_ALL: the post span is the network's end
    if (hop && c->span[s][1] && !c->span[s + kSlots][1]) c->span[s + kSlots][0] = c->span[s + kSlots][1] = c->span[s][1];
    if (!hop || !c->span[s][1] || !c->span[s + kSlots][1] || !c->dev.calibrate(gpu, qpc) || !QueryPerformanceFrequency(&fq)) return;
    const double k = c->dev.timestamp_period_ns() * 1e-9 * double(fq.QuadPart);
    auto at = [&](uint64_t t) { return uint64_t(int64_t(qpc) + int64_t(double(int64_t(t - gpu)) * k)); };
    c->hop_ring[hop % 16] = OnrRrHopTiming{sizeof(OnrRrHopTiming), 0, hop, at(c->span[s][0]), at(c->span[s][1]), at(c->span[s + kSlots][0]),
                                           at(c->span[s + kSlots][1])};
}

uint32_t timing_key(const Ctx* c) {
    if (!c->engine_ready) return 0;
    const I2 r = c->engine.render();
    const uint32_t tiles = uint32_t(((r.x + 31) >> 5) * ((r.y + 31) >> 5));
    uint32_t k = (tiles << 1) | uint32_t(c->engine.lite_active() ? 1u : 0u);
    k ^= uint32_t((c->logged_tl + 1) & 3) << 18;
    k ^= uint32_t((c->logged_opt + 1) & 15) << 20;
    k ^= uint32_t((c->logged_more + 1) & 255) << 24;
    return k;
}

// Filters out wall-clock timestamp inflation caused by concurrent game async-compute queues preempting between
// the start and end timestamp queries of a frame at the same grid resolution and mode, while keeping the raw
// sample and raw history alongside it (Item #5).
void record_gpu_sample(Ctx* c, float raw_ms, float part[3], bool has_parts) {
    if (raw_ms <= 0) return;
    c->gpu_raw_last = raw_ms;
    c->gpu_raw_hist.push_back(raw_ms);
    if (c->gpu_raw_hist.size() > 64) c->gpu_raw_hist.erase(c->gpu_raw_hist.begin());
    float clean_ms = raw_ms;
    const uint32_t key = timing_key(c);
    if (key && raw_ms >= 1.0f) {
        if (c->gpu_timing_key != key || c->gpu_base_ms <= 0.0f) {
            c->gpu_timing_key = key;
            c->gpu_base_ms = raw_ms;
            c->gpu_clean_ms = raw_ms;
        } else if (raw_ms < c->gpu_base_ms) {
            c->gpu_base_ms = raw_ms < c->gpu_base_ms * 0.94f ? raw_ms : (c->gpu_base_ms * 0.2f + raw_ms * 0.8f);
            c->gpu_clean_ms = raw_ms < c->gpu_clean_ms * 0.94f ? raw_ms : (c->gpu_clean_ms * 0.7f + raw_ms * 0.3f);
        } else if (raw_ms <= c->gpu_base_ms * 1.06f) {
            c->gpu_base_ms = c->gpu_base_ms * 0.99f + raw_ms * 0.01f;
            c->gpu_clean_ms = c->gpu_clean_ms * 0.85f + raw_ms * 0.15f;
        } else {
            c->gpu_base_ms += 0.002f;
            clean_ms = c->gpu_clean_ms;
        }
    }
    if (has_parts) {
        const float excess = raw_ms - clean_ms;
        if (excess > 0.0f && part[1] > excess) part[1] -= excess;
        for (int i = 0; i < 3; ++i) c->split[i] += part[i];
        ++c->split_n;
    }
    c->gpu_last = clean_ms;
    c->gpu_hist.push_back(clean_ms);
    if (c->gpu_hist.size() > 64) c->gpu_hist.erase(c->gpu_hist.begin());
}

void gpu_raw_percentiles(const std::vector<float>& hist, float& p50, float& p95) {
    if (hist.empty()) {
        p50 = p95 = 0.0f;
        return;
    }
    std::vector<float> s = hist;
    std::sort(s.begin(), s.end());
    p50 = s[(s.size() - 1) * 50 / 100];
    p95 = s[(s.size() - 1) * 95 / 100];
}

// waits for a frame slot's submits (network and post, the host's hop between them not counted) and keeps its time
void retire_slot(Ctx* c, int s) {
    float ms = 0, part[3] = {};
    for (int k : {s, s + kSlots}) {
        c->span[k][0] = c->span[k][1] = 0;
        if (!c->inflight[k]) continue;
        VkResult r = vkWaitForFences(c->dev.vk(), 1, &c->done[k], VK_TRUE, 5ull * 1000 * 1000 * 1000);
        if (r != VK_SUCCESS) throw std::runtime_error("the network's earlier frame did not finish (" + std::to_string(int(r)) + ")");
        c->dev.note_external_retired(c->slot_serial[k]);
        c->slot_serial[k] = 0;
        vkResetFences(c->dev.vk(), 1, &c->done[k]);
        c->inflight[k] = false;
        ms += harvest(c, k, part);
    }
    keep_hop_timing(c, s);
    record_gpu_sample(c, ms, part, ms > 0);
}

// the game queue signals, the Vulkan submit k runs behind that and signals back, the game queue waits for it
void submit(Ctx* c, int k, ID3D12CommandQueue* q) {
    const uint64_t v = ++c->value;
    HRESULT hr = q->Signal(c->toVk.fence, v);
    if (FAILED(hr)) {
        vkResetCommandBuffer(c->cmd[k], 0);
        c->dev.note_external_retired(c->slot_serial[k]);
        c->slot_serial[k] = 0;
        throw std::runtime_error("game queue Signal failed");
    }
    VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tl.waitSemaphoreValueCount = 1;
    tl.pWaitSemaphoreValues = &v;
    tl.signalSemaphoreValueCount = 1;
    tl.pSignalSemaphoreValues = &v;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tl};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &c->toVk.sem;
    si.pWaitDstStageMask = &stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c->cmd[k];
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &c->fromVk.sem;
    VkResult r = vkQueueSubmit(c->dev.queue(), 1, &si, c->done[k]);
    if (r != VK_SUCCESS) {
        vkResetCommandBuffer(c->cmd[k], 0);
        c->dev.note_external_retired(c->slot_serial[k]);
        c->slot_serial[k] = 0;
        throw std::runtime_error("vkQueueSubmit failed (" + std::to_string(int(r)) + ")");
    }
    c->dev.note_external_submit(c->slot_serial[k], c->done[k]);
    c->inflight[k] = true;
    hr = q->Wait(c->fromVk.fence, v);
    if (FAILED(hr)) throw std::runtime_error("game queue Wait failed");
}

template <class F>
void record_submit(Ctx* c, int k, bool timed, F&& record) {
    VkCommandBuffer cb = c->cmd[k];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    c->slot_serial[k] = 0;
    c->dev.bind(cb, c->qp[k]);
    c->dev.stamp();
    try {
        record();
    } catch (...) {
        const uint64_t aborted_serial = c->dev.recording_serial();
        c->slot_serial[k] = 0;
        c->dev.unbind();
        vkResetCommandBuffer(cb, 0);
        c->dev.note_external_retired(aborted_serial);
        throw;
    }
    c->dev.stamp();
    c->nq[k] = c->dev.queries();
    c->timed[k] = timed;
    c->dev.barrier();
    c->slot_serial[k] = c->dev.recording_serial();
    c->dev.unbind();
    const VkResult er = vkEndCommandBuffer(cb);
    if (er != VK_SUCCESS) {
        const uint64_t failed_serial = c->slot_serial[k];
        c->slot_serial[k] = 0;
        vkResetCommandBuffer(cb, 0);
        c->dev.note_external_retired(failed_serial);
        throw std::runtime_error("vkEndCommandBuffer failed (" + std::to_string(int(er)) + ")");
    }
}

void log_vram(Ctx* c);

void bump_drs_max_render(I2 render, I2 out_size, I2& max_render) {
    if (render.x > max_render.x || render.y > max_render.y) {
        const int32_t grow_x = std::min(out_size.x, int32_t(int64_t(render.x) * 5 / 4));
        const int32_t grow_y = std::min(out_size.y, int32_t(int64_t(render.y) * 5 / 4));
        max_render = {std::max({max_render.x, render.x, grow_x}),
                      std::max({max_render.y, render.y, grow_y})};
    }
}

// the network for a frame on device d: weights and kernels built in the background, the engine set up here (it
// uploads) and sized; idle() makes sure nothing of ours still runs before buffers change. Whether the network runs.
template <class F>
bool prepare_network(Ctx* c, Gpu& d, I2 render, F&& idle, bool has_opt_attr = false, DfnEdit planned_edit = DfnEdit::none,
                     bool tight_rgba16f_out = false, bool has_sss = false) {
    if (c->state != ONR_RR_STATE_FAILED && c->built && !c->engine_ready) {
        c->engine.set_diag_log_cb([](const char* msg) { g_log("%s", msg); });
        {
            std::wstring bundled_slim;
            std::wstring bundled_v2;
            // Record, RecordVk and the enqueue caller already hold the non-recursive c->m.
            if (c->slim_want && c->slim_ok && !slim_env_requested())
                bundled_slim = c->slim_weights_path;
            if (c->v2_want && c->v2_ok && !v2_weights_env_requested())
                bundled_v2 = c->v2_weights_path;
            c->engine.set_slim_weights_path(bundled_slim);
            c->engine.set_v2_weights_path(bundled_v2);
            c->engine.set_v2_bundled_a_pp(!bundled_v2.empty());
        }
        c->engine.set_headfa_4dec(c->headfa_want && c->hfa4_ok);
        const auto& info = c->dev.info();
        const bool is_gfx12 = is_rdna4_w64_gpu(c);
        const w64::W64Config base_w64_cfg = w64::load_w64_config();
        const bool w64_fidelity_want =
            use_w64_fidelity_mode(c, base_w64_cfg) && !c->patch_applied && !c->slim_want && !c->v2_want;
        const w64::W64Config w64_defaults =
            w64_fidelity_want
                ? w64::make_w64_fidelity_defaults()
                : ((is_gfx12 && c->active_preset == ONR_RR_PRESET_QUALITY && !c->patch_applied)
                       ? w64::make_w64_quality_defaults()
                       : w64::W64Config{});
        const w64::W64Config w64_cfg = w64::load_w64_config(w64_defaults);
        const bool cap_on = capture_requested();
        const bool w64_eligible = is_gfx12 && !c->gfx11_shaders && (c->lite_want || w64_fidelity_want) &&
                                  !c->patch_applied && !c->slim_want && !c->v2_want && !cap_on;
        const bool skip_w32_trunk = w64_eligible && w64_cfg.w64;
        if (!c->engine.init(d, c->net, c->w, info.fp8_coopmat, skip_w32_trunk)) {
            const std::string err = c->engine.last_init_error().empty()
                                        ? "engine initialization failed"
                                        : c->engine.last_init_error();
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(err);
            g_log("%s", err.c_str());
            return false;
        }
        c->engine.set_fp8_ok(info.fp8_coopmat);
        if (w64_eligible && !c->engine.capture_enabled()) {
            const bool allow_d3d_enc0 = c->use_d3d || (c->vk_host && c->vk_direct_in_ok) || c->net.has("d3d_enc0_attr_f");
            const bool w64_ok = c->engine.init_w64(d, utf8(c->shader_dir), is_gfx12, allow_d3d_enc0, &w64_cfg);
            if (!w64_ok && (!c->engine.last_init_error().empty() || skip_w32_trunk)) {
                const std::string err = c->engine.last_init_error().empty()
                                            ? "[openrr w64] Wave64 initialization failed (fail-closed)"
                                            : c->engine.last_init_error();
                c->state = ONR_RR_STATE_FAILED;
                c->set_message(err);
                g_log("%s", err.c_str());
                return false;
            }
        }
        c->engine.set_capture_runtime_meta(c->active_preset, c->patch_applied, false,
                                           c->custom_weights || c->engine.slim_active() || c->engine.v2_active());
        if (getenv("ONR_RR_NO_SAMPLER")) c->engine.set_history_sampler(false);   // measurements
        c->engine_ready = true;
        c->gpu_hist.clear();
        c->gpu_raw_hist.clear();
        c->gpu_raw_last = 0;
        c->gpu_timing_key = 0;
        c->gpu_base_ms = 0;
        c->gpu_clean_ms = 0;
        c->state = ONR_RR_STATE_READY;
        c->set_message("ready");
        if (!c->lite_want && get_capture_config().enabled) {
            g_log("[openrr capture] note: active mode=fidelity (for clean training captures, set Mode = standard and Preset = full; keep Fidelity only for bug reproduction)");
        }
    } else if (c->state != ONR_RR_STATE_FAILED && !c->building && !c->built && !c->small_view) {
        start_build(c);
    }
    const bool tiny = render.x <= 16 || render.y <= 16;
    if (tiny != c->tiny_logged) {
        c->tiny_logged = tiny;
        g_log(tiny ? "render %dx%d: 16 pixels or fewer on an axis, showing scaled colour until it grows"
                   : "render %dx%d: resuming network", render.x, render.y);
    }
    const bool network = c->engine_ready && c->state == ONR_RR_STATE_READY && c->engine.kernels() != nullptr && !tiny;
    if (network && c->lite_want && !c->lite_started.exchange(true)) c->lite_builder = std::thread(build_lite, c);
    if (network && c->lx_want && c->lx_failed) {
        c->engine.set_lite(nullptr);
        c->engine.set_lite_on(false);
        c->engine.set_deep_on(false);
        if (c->aco_strict) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(c->lx_error);
            return false;
        }
    }
    if (network && c->lite_built) {
        const bool lx = c->lx_want && c->lx_built && !c->net_lx.empty();
        const bool use_lite = c->lite_want && (!c->lx_want || lx);
        const bool use_hfa4 = use_lite && !lx && c->headfa_want && c->hfa4_ok;
        c->engine.set_lite(lx ? &c->net_lx : (use_lite ? &c->net_lite : nullptr));
        c->engine.set_lite_on(use_lite);
        c->engine.set_headfa_4dec(use_hfa4);
        c->engine.set_capture_runtime_meta(c->active_preset, c->patch_applied, lx,
                                           c->custom_weights || c->engine.slim_active() || c->engine.v2_active());
        const bool env_deep_override = (getenv("ONR_RR_DEEP") != nullptr);
        if (!env_deep_override) {
            if (lx) {
                c->engine.set_deep_on(true);
            } else if (use_lite && c->engine.w64_initialized()) {
                if (c->engine.w64_mode5_l45_active()) {
                    c->engine.set_deep(5, 4, 2, 4);
                    c->engine.set_deep_on(true);
                } else {
                    c->engine.set_deep(0, 4, 2, 4);
                    c->engine.set_deep_on(false);
                }
            } else if (use_lite && (c->active_preset == ONR_RR_PRESET_QUALITY || c->active_preset == ONR_RR_PRESET_BALANCED || c->active_preset == ONR_RR_PRESET_V2_EXPERIMENTAL)) {
                c->engine.set_deep(5, 4, 2, 4);
                c->engine.set_deep_on(true);
            } else if (use_lite && c->active_preset == ONR_RR_PRESET_PERFORMANCE) {
                c->engine.set_deep(5, 3, 2, 4);
                c->engine.set_deep_on(true);
            } else if (use_lite && c->active_preset == ONR_RR_PRESET_ULTRA_PERFORMANCE) {
                c->engine.set_deep(5, c->engine.slim_active() ? 3 : 2, 2, 4);
                c->engine.set_deep_on(true);
            } else {
                c->engine.set_deep_on(false);
            }
        } else {
            c->engine.set_deep_on(use_lite);
        }
        if (use_lite && !lx && c->preset_logged != int(c->active_preset)) {
            c->preset_logged = int(c->active_preset);
            if (c->gfx11_shaders)
                g_log("gfx11 requested=%s slim=%d deep_mode=%d deep_level=%d", preset_name(c->requested_preset),
                      int(c->engine.slim_active()), c->engine.deep_on() ? c->engine.deep_mode() : 0,
                      c->engine.deep_on() && c->engine.deep_mode() ? c->engine.deep_level() : 0);
            g_log("standard preset active: %s (patch=%s, headfa4=%s%s%s) at frame %llu",
                  preset_name(c->active_preset), c->patch_applied ? "on" : "off",
                  use_hfa4 ? "on" : "off",
                  c->preset_note.empty() ? "" : ", ",
                  c->preset_note.c_str(),
                  (unsigned long long)c->frames);
            if (get_capture_config().enabled && (c->active_preset != ONR_RR_PRESET_FULL || c->patch_applied || c->custom_weights)) {
                g_log("[openrr capture] note: active preset=%s custom_weights=%d (for clean training captures, set Mode = standard, Preset = full, and unset ONR_WEIGHTS_PATH; keep current settings only for bug reproduction)",
                      preset_name(c->active_preset), c->custom_weights ? 1 : 0);
            }
        }
        if (c->lite_want && c->lx_logged != int(lx)) {
            c->lx_logged = lx;
            g_log("experimental level %s at frame %llu", lx ? "on" : "off", (unsigned long long)c->frames);
        }
        if (c->lite_logged != c->lite_want) {
            c->lite_logged = c->lite_want;
            g_log("fast mode %s at frame %llu", c->lite_logged ? "on" : "off", (unsigned long long)c->frames);
            if (get_capture_config().enabled && !c->lite_logged) {
                g_log("[openrr capture] note: active mode=fidelity (for clean training captures, set Mode = standard and Preset = full; keep Fidelity only for bug reproduction)");
            }
        }
    }
    if (network) {
        if (has_opt_attr || has_sss) c->engine.note_wide_attr(has_sss && !has_opt_attr);
        c->engine.set_planned_edit(planned_edit);
    }
    if (network && (c->engine.render().x != render.x || c->engine.render().y != render.y || c->engine.output().x != c->out_size.x ||
                    c->engine.output().y != c->out_size.y || !c->engine.sized_for_mode())) {
        idle();
        // Dynamic resolution growing past the initial create size: reserve +25% headroom (capped at output)
        // so consecutive upward DRS steps avoid repeated reallocations and temporal history resets.
        bump_drs_max_render(render, c->out_size, c->max_render);
        c->engine.resize(render, c->out_size, {std::max(render.x, c->max_render.x), std::max(render.y, c->max_render.y)});
        const bool skip_prealloc_out16 =
            ((((c->use_d3d && c->direct_ok) || (c->vk_host && c->vk_direct_out_ok)) && c->engine.output_image_ok()) ||
             tight_rgba16f_out);
        bool out16_alloc = false;
        if (!skip_prealloc_out16 && !c->out16.addr) {
            c->out16 = make_buffer(d, size_t(c->out_size.x) * c->out_size.y * 8);
            out16_alloc = true;
        }
        const char* drs_vram_env = getenv("ONR_RR_LOG_DRS_VRAM");
        const bool log_drs_vram = drs_vram_env && drs_vram_env[0] && drs_vram_env[0] != '0';
        if (c->engine.last_resize_allocated() || out16_alloc || log_drs_vram) {
            g_log("network sized: render %dx%d (grid %dx%d), output %dx%d, internal %dx%d", render.x, render.y, (render.x + 31) & ~31,
                  (render.y + 31) & ~31, c->out_size.x, c->out_size.y, internal_dim(c->out_size.x), internal_dim(c->out_size.y));
            if (c->vk_host || c->use_d3d) log_vram(c);
        }
    }
    // Check AFTER resize() (once w64_active() becomes true for W64 frames) so frame 0 on RDNA4 W64
    // (Standard Full/Quality and Wave64 W8A16 Fidelity) does not re-upload the 14.83 MiB Wave32 trunk weights.
    const bool w64_serves_mode = c->engine.w64_active() &&
        (c->engine.w64_fidelity_enabled() ? (!c->lite_want && !c->engine.lite_on())
                                          : (c->lite_want && c->engine.lite_on()));
    if (network && !c->engine.w32_trunk_uploaded() &&
        (!c->engine.fast() || !w64_serves_mode || get_capture_config().enabled)) {
        idle();
        if (!c->engine.ensure_w32_trunk(c->dev.info().fp8_coopmat)) {
            const std::string err = c->engine.last_init_error().empty()
                                        ? "Wave32 trunk weight upload failed"
                                        : c->engine.last_init_error();
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(err);
            g_log("%s", err.c_str());
            return false;
        }
    }
    ensure_guides(c, d, render);
    return network;
}

void log_frame(Ctx* c, I2 render) {
    ++c->frames;
    if (c->frames != 1 && c->frames % 600 != 0) return;
    float avg = 0;
    for (float x : c->gpu_hist) avg += x;
    avg = c->gpu_hist.empty() ? 0 : avg / float(c->gpu_hist.size());
    float raw_p50 = 0, raw_p95 = 0;
    gpu_raw_percentiles(c->gpu_raw_hist, raw_p50, raw_p95);
    g_log("frame %llu: render %dx%d -> %dx%d, %s, %s, GPU raw %.2f ms (p50 %.2f, p95 %.2f of %zu), clean %.2f ms (average %.2f ms; mean since the last line: ingest %.3f, network %.2f, "
          "pack %.3f), resets=%u",
          (unsigned long long)c->frames, render.x, render.y, c->out_size.x, c->out_size.y, c->engine.lite_active() ? "fast mode on" : "fast mode off",
          c->vk_host ? "Vulkan (the game's device)" : c->use_d3d ? "D3D12" : "Vulkan", c->gpu_raw_last, raw_p50, raw_p95, c->gpu_raw_hist.size(),
          c->gpu_last, avg, c->split[0] / std::max(c->split_n, 1u),
          c->split[1] / std::max(c->split_n, 1u), c->split[2] / std::max(c->split_n, 1u),
          c->resets_interval);
    c->split[0] = c->split[1] = c->split[2] = 0, c->split_n = 0, c->resets_interval = 0;
    if (c->gaps_n) {
        std::string g;
        char b[24];
        for (double x : c->gaps) snprintf(b, sizeof b, " %.4f", x / c->gaps_n), g += b;
        g_log("timestamp intervals, mean of %u (ms):%s", c->gaps_n, g.c_str());
        if (!c->stamp_names.empty()) {
            g.clear();
            for (auto& n : c->stamp_names) g += " " + n;
            g_log("stamped dispatches:%s", g.c_str());
        }
        c->gaps.assign(c->gaps.size(), 0.0), c->gaps_n = 0;
    }
}

// Preserve ONR_RR_FRAME_RESET from a frame that never finished (refused, cancelled, skipped, or failed),
// unless a newer frame has already consumed/submitted a reset.
void record_lost_reset(Ctx* c, uint64_t seq) {
    if (seq && seq >= c->reset_seq)
        c->lost_reset_seq = c->lost_reset_seq ? std::min(c->lost_reset_seq, seq) : seq;
}

void lose_reset(Ctx* c, const Job& j) {
    if ((j.f.flags & ONR_RR_FRAME_RESET) && !j.enqueued) record_lost_reset(c, j.seq);
}

// Claim any preserved reset at execution/enqueue time when this frame is at or after the lost reset's seq.
void apply_lost_reset(Ctx* c, Job& j) {
    if (c->lost_reset_seq && j.seq >= c->lost_reset_seq) {
        j.f.flags |= ONR_RR_FRAME_RESET;
        c->lost_reset_seq = 0;
    }
    if (j.f.flags & ONR_RR_FRAME_RESET) c->reset_seq = std::max(c->reset_seq, j.seq);
}

// a prepared job (ABI 2): the network stops at the denoised image and exports it; exported says whether it did
int32_t enqueue(Ctx* c, Job& j, ID3D12CommandQueue* q, uint32_t* exported = nullptr) {
    apply_lost_reset(c, j);
    I2 render{int32_t(j.f.render_width), int32_t(j.f.render_height)};
    const int s = int(j.seq % kSlots);
    retire_slot(c, s);
    j.input->import(c->dev, c->fn, c->d3d);
    j.output->import(c->dev, c->fn, c->d3d);
    // nothing of ours may run while the buffers change
    const bool has_non_sss_opt_attr = j.in[G_RESP].present || j.in[G_CBT].present || j.in[G_DOF].present;
    const bool has_sss = j.in[G_SSS].present;
    const DfnEdit planned_edit = (exported && j.edit != ONR_RR_EDIT_OFF && j.image)
                                     ? (j.edit == ONR_RR_EDIT_LOOP ? DfnEdit::loop : DfnEdit::display)
                                     : DfnEdit::none;
    if (c->engine_ready && c->engine.display_history() && planned_edit != DfnEdit::display) {
        for (int k = 0; k < kSlots; ++k) retire_slot(c, k);
        c->engine.drop_display_history();
    }
    const bool network = prepare_network(c, c->dev, render, [&] {
        for (int k = 0; k < kSlots; ++k) retire_slot(c, k);
    }, has_non_sss_opt_attr, planned_edit, is_tight_rgba16f_output(c, j), has_sss);

    const bool split = network && exported && j.edit != ONR_RR_EDIT_OFF && j.image;
    if (split) {
        j.image->import(c->dev, c->fn, c->d3d);
        j.post_pending = true;
        *exported = 1;
    }
    // the display's own history lives only while display is asked for (a frame the host could not edit keeps it)
    if (network && c->engine.display_history() && !(split && j.edit == ONR_RR_EDIT_DISPLAY)) {
        for (int k = 0; k < kSlots; ++k) retire_slot(c, k);
        c->engine.drop_display_history();
    }
    if (network && (split ? j.edit : uint32_t(ONR_RR_EDIT_OFF)) != c->logged_edit) {
        c->logged_edit = split ? j.edit : uint32_t(ONR_RR_EDIT_OFF);
        g_log("denoised image hop: %s", c->logged_edit == ONR_RR_EDIT_LOOP ? "loop" : c->logged_edit == ONR_RR_EDIT_DISPLAY ? "display" : "off");
    }

    Rec r{c->dev, c->kern, j.input->addr, j.output->addr, j.image ? j.image->addr : 0, c->qnet[s]};
    record_submit(c, s, network, [&] { record_frame(c, r, j, network, split); });
    // validation only: whole frames numbered like hops, so GetHopTiming covers the path without the hop too
    static const bool time_all = getenv("ONR_RR_TIME_ALL") != nullptr;
    if (time_all && network && !split) c->hop_of[s] = ++c->hops;
    submit(c, s, q);
    if (network) log_frame(c, render);
    return ONR_RR_OK;
}

void stop_ctx_threads(Ctx* c) {
    c->quit = true; // Stop builders before retiring resources or returning the game device.
    if (c->builder.joinable()) c->builder.join();
    if (c->lite_builder.joinable()) c->lite_builder.join();
    if (c->stats_thread.joinable()) c->stats_thread.join();
}

void teardown_ctx_resources(Ctx* c) {
    stop_ctx_threads(c);
    if (c->dev.vk() && !c->vk_host) vkDeviceWaitIdle(c->dev.vk());
    c->dev.clear_external_fences();
    for (int s = 0; s < kSubmits; ++s) c->slot_serial[s] = 0;
    c->engine.destroy();
    if (c->dx || c->dev.vk()) {
        Gpu& net = c->use_d3d ? static_cast<Gpu&>(*c->dx) : c->dev;
        c->net_lite.unload(net);
        c->net_lx.unload(net);
        c->net.unload(net);
        if (c->out16.addr) net.destroy(c->out16);
    }
    if (c->dev.vk()) c->kern.unload(c->dev);
    VkDevice v = c->dev.vk();
    for (auto& b : c->guides)
        if (b.addr && c->guides_dev) c->guides_dev->destroy(b);
    if (c->dx) {
        c->dkern.unload(*c->dx);
        for (Buffer* b : {&c->dinput, &c->doutput, &c->dimage})
            if (b->addr) c->dx->destroy(*b);
        for (int k = 0; k < 2; ++k)
            if (c->stats[k].rb) {
                c->dx->destroy_raw(c->stats[k].rb);
                c->stats[k].rb = nullptr;
            }
    }
    if (c->dev.vk()) {
        c->vhq_seq_map = nullptr;
        for (Buffer* b : {&c->vinput, &c->voutput, &c->vhq_seq})
            if (b->addr) c->dev.destroy(*b);
    }
}

bool free_ctx(Ctx* c) {
    if (c->d3d && FAILED(c->d3d->GetDeviceRemovedReason())) {
        c->engine.stop_capture_writer(true);
        g_log("context %p left as it is: the D3D12 device was removed", static_cast<void*>(c));
        return false;
    }
    InternalVkScope vk_scope;
    teardown_ctx_resources(c);
    c->dx.reset();
    VkDevice v = c->dev.vk();
    for (VkQueryPool q : c->hqp)
        if (q) vkDestroyQueryPool(v, q, nullptr);
    for (int s = 0; s < kSubmits; ++s) {
        if (c->done[s]) vkDestroyFence(v, c->done[s], nullptr);
        if (c->qp[s]) vkDestroyQueryPool(v, c->qp[s], nullptr);
    }
    if (c->pool) vkDestroyCommandPool(v, c->pool, nullptr);
    if (c->input) c->input->release(v);
    if (c->output) c->output->release(v);
    if (c->image) c->image->release(v);
    for (auto& b : c->retired) b->release(v);
    if (c->bridge_zeros) {
        c->bridge_zeros->Release();
        c->bridge_zeros = nullptr;
        c->bridge_zeros_size = 0;
    }
    for (ID3D12Resource* r : c->retired_d3d)
        if (r) r->Release();
    c->retired_d3d.clear();
    c->toVk.release(v);
    c->fromVk.release(v);
    for (int k = 0; k < 2; ++k)
        if (c->stats[k].rb) {
            c->stats[k].rb->Release();
            c->stats[k].rb = nullptr;
        }
    if (c->d3d) c->d3d->Release();
    delete c;
    return true;
}

bool ctx_retired(Ctx* c) {
    if (c->stats_busy && c->stats_busy->load()) return false;
    if (c->d3d && FAILED(c->d3d->GetDeviceRemovedReason())) return true;
    if (c->dx && !c->dx->all_retired()) return false;
    if (c->vk_host && c->dev.vk()) {
        if (onr::vk_device_is_destroyed(c->dev.vk())) return true;
        if (!c->dev.all_retired()) return false;
        for (size_t s = 0; s < Ctx::kHostSlots; ++s) {
            if (!c->hq[s] || !c->hqp[s]) continue;
            if (!c->dev.pool_retired_cached(c->hqp[s])) return false;
            c->hq[s] = 0;
            c->hq_expect[s] = 0;
        }
    }
    return true;
}

struct RetiredCtx {
    Ctx* c = nullptr;
    ULONGLONG tick = 0;
    uint32_t sweeps = 0;
    bool warned = false;
};
std::mutex g_retired_m;
std::vector<RetiredCtx> g_retired;

uint64_t ctx_bytes(const Ctx* c) {
    return c->use_d3d && c->dx ? c->dx->bytes() : c->dev.bytes();
}

// the runtime's buffers on the game's device and the process's VRAM against its budget
void log_vram(Ctx* c) {
    uint64_t used = 0, budget = 0;
    const double mb = 1.0 / (1 << 20);
    const double self_bytes = double(ctx_bytes(c));
    const bool has_vram = c->use_d3d && c->dx ? c->dx->vram(used, budget) : c->dev.vram(used, budget);
    size_t pending_retire;
    uint64_t pending_bytes = 0;
    {
        std::lock_guard l(g_retired_m);
        pending_retire = g_retired.size();
        for (const auto& r : g_retired) pending_bytes += ctx_bytes(r.c);
    }
    char pending_buf[64];
    if (pending_retire > 0)
        snprintf(pending_buf, sizeof(pending_buf), "%zu contexts pending retire, %.0f MB", pending_retire, double(pending_bytes) * mb);
    else
        snprintf(pending_buf, sizeof(pending_buf), "0 contexts pending retire");
    if (has_vram)
        g_log("VRAM: this feature %.0f MB (%d features alive, %s); the game's process %.0f MB of a %.0f MB budget%s",
              self_bytes * mb, g_live.load(), pending_buf, double(used) * mb, double(budget) * mb,
              used > budget ? " (over it: the driver pages, frames slow down)" : "");
    else
        g_log("VRAM: this feature %.0f MB (%d features alive, %s)", self_bytes * mb, g_live.load(), pending_buf);
    if (c->engine_ready) {
        if (c->engine.v2_weights_bytes() > 0) {
            g_log("VRAM exact: ctx_bytes=%llu arena_bytes=%llu slim_weights_bytes=%llu v2_weights_bytes=%llu",
                  (unsigned long long)ctx_bytes(c),
                  (unsigned long long)c->engine.arena_bytes(),
                  (unsigned long long)c->engine.slim_weights_bytes(),
                  (unsigned long long)c->engine.v2_weights_bytes());
        } else {
            g_log("VRAM exact: ctx_bytes=%llu arena_bytes=%llu slim_weights_bytes=%llu",
                  (unsigned long long)ctx_bytes(c),
                  (unsigned long long)c->engine.arena_bytes(),
                  (unsigned long long)c->engine.slim_weights_bytes());
        }
    }
}

// A host without the lifecycle calls (e.g. 0.1.7 hosts) gives no proof, and a destroyed context
// records nothing more, so its own slots never age: it goes 2 s after Destroy, as 0.1.7 freed its
// D3D12 device.
bool untracked_host(const Ctx* c) {
    return c->use_d3d ? !onr::d3d12_host_tracked() : c->vk_host && !onr::vk_host_tracked();
}

void sweep_retired(VkDevice destroyed_vk = VK_NULL_HANDLE) {
    if (destroyed_vk != VK_NULL_HANDLE) onr::vk_note_device_destroyed(destroyed_vk);
    std::vector<Ctx*> go;
    {
        std::lock_guard l(g_retired_m);
        size_t keep = 0;
        for (auto& r : g_retired) {
            ++r.sweeps;
            if (ctx_retired(r.c)) {
                go.push_back(r.c);
            } else if (untracked_host(r.c) && !(r.c->stats_busy && r.c->stats_busy->load()) && GetTickCount64() - r.tick >= 2000) {
                g_log("retired context %p released by age (%llu ms after Destroy)", static_cast<void*>(r.c),
                      (unsigned long long)(GetTickCount64() - r.tick));
                go.push_back(r.c);
            } else {
                if (r.sweeps >= 64 && !r.warned && !untracked_host(r.c)) {
                    r.warned = true;
                    const double vram_mb = double(ctx_bytes(r.c)) / double(1 << 20);
                    const int stats_busy = (r.c->stats_busy && r.c->stats_busy->load()) ? 1 : 0;
                    if (r.c->vk_host && r.c->dev.vk()) {
                        uint32_t hqp = 0;
                        for (size_t s = 0; s < Ctx::kHostSlots; ++s) {
                            if (r.c->hq[s] && r.c->hqp[s]) ++hqp;
                        }
                        const auto d = r.c->dev.retire_diag();
                        g_log("sweep_retired: retired context %p still awaiting GPU completion proof after %u sweeps (backend=vk, vram=%.0f MB, stats_busy=%d, own_fence=%d, active_queries=%u(null_pool=%u), grave=%u, vset=%u, hqp=%u, vk_tracked=%d)",
                              static_cast<void*>(r.c), r.sweeps, vram_mb, stats_busy,
                              d.own_fence ? 1 : 0, d.active_queries, d.active_queries_null_pool,
                              d.grave, d.vset_inflight, hqp, d.tracked ? 1 : 0);
                    } else if (r.c->dx) {
                        const auto d = r.c->dx->retire_diag();
                        g_log("sweep_retired: retired context %p still awaiting GPU completion proof after %u sweeps (backend=d3d12, vram=%.0f MB, stats_busy=%d, slots=%u, overflow=%u, grave=%u, d3d_tracked=%d)",
                              static_cast<void*>(r.c), r.sweeps, vram_mb, stats_busy,
                              d.busy_slots, d.busy_overflow, d.grave, d.tracked ? 1 : 0);
                    } else {
                        g_log("sweep_retired: retired context %p still awaiting GPU completion proof after %u sweeps (vram=%.0f MB, stats_busy=%d)",
                              static_cast<void*>(r.c), r.sweeps, vram_mb, stats_busy);
                    }
                }
                g_retired[keep++] = r;
            }
        }
        g_retired.resize(keep);
    }
    for (Ctx* c : go) free_ctx(c);
}

void destroy_ctx(Ctx* c) {
    --g_live;
    stop_ctx_threads(c);
    sweep_retired();
    if (!ctx_retired(c)) {
        const bool untracked = untracked_host(c);
        {
            std::lock_guard l(g_retired_m);
            g_retired.push_back({c, GetTickCount64(), 0});
        }
        // Without proof it goes by age even when nothing records any more (pin the module meanwhile).
        HMODULE self = nullptr;
        if (untracked &&
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&destroy_ctx), &self)) {
            HANDLE t = CreateThread(nullptr, 0, [](LPVOID m) -> DWORD {
                Sleep(2100);
                sweep_retired();
                FreeLibraryAndExitThread(static_cast<HMODULE>(m), 0);
            }, self, 0, nullptr);
            if (t) CloseHandle(t);
            else FreeLibrary(self);
        }
        return;
    }
    free_ctx(c);
}

// RX 7000 / RDNA 3.5 (AMD, cooperative matrices without FP8), experimental: the kernels built for RDNA3's fragment layout
// (ONR_GFX11) in shaders-gfx11 beside shaders
bool rdna3(const Device& d, const std::wstring& shaders) {
    const auto& i = d.info();
    std::error_code ec;
    const bool is_rdna3 = i.arch == onr::arch::GpuArch::Rdna3 || (i.vendor == 0x1002 && i.coopmat && !i.fp8_coopmat);
    return is_rdna3 && std::filesystem::is_directory(shaders + L"-gfx11", ec);
}

std::string gpu_reason(const Device& d, const std::wstring& shaders) {
    const auto& i = d.info();
    if (!i.coopmat) return i.name + ": no cooperative matrices (needs an RDNA4 or RDNA3 GPU)";
    if (!i.fp8_coopmat && !rdna3(d, shaders)) return i.name + ": not an RDNA4 GPU, and no RDNA3 kernels (OtterRR\\shaders-gfx11)";
    return {};
}

uint32_t resolve_preset_for_arch(uint32_t preset_in, bool gfx11_shaders) {
    if (preset_in == uint32_t(ONR_RR_PRESET_AUTO)) {
        return gfx11_shaders ? uint32_t(ONR_RR_PRESET_QUALITY) : uint32_t(ONR_RR_PRESET_FULL);
    }
    if (!gfx11_shaders) {
        return (preset_in == uint32_t(ONR_RR_PRESET_FULL) || preset_in == uint32_t(ONR_RR_PRESET_QUALITY))
                   ? preset_in
                   : uint32_t(ONR_RR_PRESET_FULL);
    }
    return preset_in <= ONR_RR_PRESET_V2_EXPERIMENTAL ? preset_in : uint32_t(ONR_RR_PRESET_FULL);
}

void pick_kernels(Ctx* c) {
    if (rdna3(c->dev, c->shader_dir)) {
        c->shader_dir += L"-gfx11";
        c->gfx11_shaders = true;
        g_log("RDNA3 GPU (experimental): kernels from %s", utf8(c->shader_dir).c_str());
        if (c->dev.info().is_radv && !c->dev.info().fp8_coopmat &&
            c->dev.info().driver_info.find("Vulkan spoofing active") != std::string::npos) {
            g_log("note: Vulkan spoofing is active under Wine/Proton without FP8 cooperative matrix; on an RDNA4 GPU, disable [Spoofing] VulkanExtensionSpoofing in OptiScaler.ini");
        }
    }
    const uint32_t raw_preset = c->requested_preset_auto ? uint32_t(ONR_RR_PRESET_AUTO) : c->requested_preset_raw;
    c->requested_preset = resolve_preset_for_arch(raw_preset, c->gfx11_shaders);
    c->active_preset = c->requested_preset;
    if (c->requested_preset != ONR_RR_PRESET_FULL) c->lite_want = true;
    if (c->requested_preset_auto) {
        g_log("preset auto resolved: %s (gfx11=%d)", preset_name(c->requested_preset), int(c->gfx11_shaders));
    } else if (!c->gfx11_shaders && raw_preset >= ONR_RR_PRESET_BALANCED && raw_preset <= ONR_RR_PRESET_V2_EXPERIMENTAL) {
        g_log("preset %s is RDNA3-only; remapped to Full on RDNA4", preset_name(raw_preset));
    }
}

void resolve_compiler(Ctx* c, bool vulkan_backend) {
    c->dev.set_compiler_log([](const std::string& line) { g_log("%s", line.c_str()); });
    const auto& info = c->dev.info();
    if (vulkan_backend && info.is_radv) {
        // Linux Wine/Proton + Mesa RADV compiles SPIR-V directly through native ACO (with SPIR-V
        // NoContraction precision hardening in vk.cpp) rather than Windows PAL .nrp records.
        c->aco = false;
        c->aco_strict = false;
        c->dev.set_compiler(false, false, utf8(c->cache_dir), utf8(c->shader_dir));
        g_log("compiler resolved: RADV native ACO (%s, %s)", info.name.c_str(), info.driver_info.c_str());
        return;
    }
    const char* aco_target = onr::arch::aco_target_for_mach(info.elf_mach);
    const char* be = vulkan_backend ? (c->vk_host ? "vulkan-host" : "vulkan-bridge") : "d3d12";
    const bool is_rdna4 = aco_target != nullptr || info.arch == onr::arch::GpuArch::Rdna4 || info.fp8_coopmat;
    if (is_rdna4) {
        if (!aco_target) {
            std::string msg = "RDNA4 device has unresolved offline ACO target";
            if (info.vendor != 0x1002 || info.driver_info == "999.99") {
                msg += " (if running under Linux/Proton with OptiScaler, disable [Spoofing] Vulkan and VulkanExtensionSpoofing in OptiScaler.ini)";
            }
            throw std::runtime_error(format_pipeline_error(c, be, "resolve_compiler", "<none>", msg));
        }
        c->aco = true;
        c->aco_strict = true;
    } else {
        c->aco = false;
        c->aco_strict = false;
    }
    g_log("compiler resolved (%s): %s (target=%s, arch=%s, mach=0x%x)",
          vulkan_backend ? "Vulkan" : "D3D12",
          c->aco_strict ? "ACO strict" : c->aco ? "ACO" : "LLPC",
          aco_target ? aco_target : "none",
          onr::arch::arch_name(info.arch),
          info.elf_mach);
    c->dev.set_compiler(c->aco, vulkan_backend && c->aco_strict, utf8(c->cache_dir), utf8(c->shader_dir));
    if (c->aco && vulkan_backend && !c->dev.aco_ready())
        throw std::runtime_error(format_pipeline_error(c, be, "resolve_compiler", "<manifest>", c->dev.aco_reason()));
}

std::wstring default_data_dir(const std::wstring& dir) {
    std::error_code ec;
    const std::filesystem::path md(dir);
    if (std::filesystem::exists(md / L"OtterRR" / L"shaders", ec)) return (md / L"OtterRR").wstring();
    if (std::filesystem::exists(md.parent_path() / L"OtterRR" / L"shaders", ec)) return (md.parent_path() / L"OtterRR").wstring();
    if (md.has_parent_path() && md.parent_path().has_parent_path() &&
        std::filesystem::exists(md.parent_path().parent_path() / L"OtterRR" / L"shaders", ec))
        return (md.parent_path().parent_path() / L"OtterRR").wstring();
    if (std::filesystem::exists(md / L"openrr-amd", ec) ||
        std::filesystem::exists(md.parent_path() / L"openrr-amd", ec) ||
        (md.has_parent_path() && md.parent_path().has_parent_path() &&
         std::filesystem::exists(md.parent_path().parent_path() / L"openrr-amd", ec))) {
        g_log("[OtterRR] ERROR: OtterRR\\ data directory is missing while legacy openrr-amd\\ exists — install the OtterRR\\ folder and remove legacy openrr-amd\\");
    }
    return dir + L"\\OtterRR";
}

// ------------------------------------------------------------------------------------------------ API

void d3d_setup(Ctx* c);

int32_t Check(const void* luid, const wchar_t* dlssd) {
    try {
        Device d;
        std::string err;
        DeviceOptions o;
        o.luid = static_cast<const uint8_t*>(luid);
        o.interop = true;
        if (!d.init(err, o)) {
            Device d_radv;
            std::string err_radv;
            DeviceOptions o_radv;
            o_radv.luid = static_cast<const uint8_t*>(luid);
            o_radv.interop = false;
            if (err.find("VK_KHR_external_") != std::string::npos && d_radv.init(err_radv, o_radv) &&
                d_radv.info().is_radv) {
                std::string why = gpu_reason(d_radv, default_data_dir(module_dir()) + L"\\shaders");
                if (!why.empty()) return fail(ONR_RR_UNSUPPORTED, why);
                if (dlssd) {
                    Weights w;
                    if (!build_weights(dlssd, w, err)) return fail(ONR_RR_UNSUPPORTED, "nvngx_dlssd.dll: " + err);
                }
                return ONR_RR_OK;
            }
            return fail(ONR_RR_UNSUPPORTED, "Vulkan: " + err);
        }
        std::string why = gpu_reason(d, default_data_dir(module_dir()) + L"\\shaders");
        if (!why.empty()) return fail(ONR_RR_UNSUPPORTED, why);
        if (dlssd) {
            Weights w;
            if (!build_weights(dlssd, w, err)) return fail(ONR_RR_UNSUPPORTED, "nvngx_dlssd.dll: " + err);
        }
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        return fail(ONR_RR_FAILED, exception_what(e));
    }
}

// what PrepareVkDevice / FinishVkDevice did at the game's vkCreateDevice, for the log Create opens
std::mutex g_vk_setup_m;
std::string g_vk_setup;

void vk_selftest(Ctx* c);
struct VkDirectCheck {
    bool in_ok = false;
    bool out_ok = false;
    std::string why_in;
    std::string why_out;
};
VkDirectCheck vk_check_direct(Ctx* c, bool check_in, bool check_out);

void parse_vk_direct_env(bool& want_in, bool& want_out, std::string& label) {
    // Default is both-direct after real-game validation (MC RTX + Portal RTX);
    // ONR_RR_DIRECT=0|off|copy|full-copy disables it, and in|out selects half-direct.
    want_in = want_out = true;
    label = "both-direct (default)";
    const char* e = getenv("ONR_RR_DIRECT");
    if (!e || !*e) return;
    if (!_stricmp(e, "0") || !_stricmp(e, "off") || !_stricmp(e, "copy") || !_stricmp(e, "full-copy")) {
        want_in = want_out = false;
        label = "full-copy (ONR_RR_DIRECT=0)";
    } else if (!_stricmp(e, "in") || !_stricmp(e, "input") || !_stricmp(e, "input-only")) {
        want_in = true;
        want_out = false;
        label = "input-only";
    } else if (!_stricmp(e, "out") || !_stricmp(e, "output") || !_stricmp(e, "output-only")) {
        want_in = false;
        want_out = true;
        label = "output-only";
    } else if (!_stricmp(e, "1") || !_stricmp(e, "on") || !_stricmp(e, "both") || !_stricmp(e, "both-direct")) {
        want_in = want_out = true;
        label = "both-direct";
    } else {
        want_in = want_out = false;
        label = std::string("full-copy (unrecognized ONR_RR_DIRECT=") + e + ")";
    }
}

// Vulkan host backend: the game's device adopted, ingest and pack on it (and the self-test), the network built in the
// background
void create_vk_host(Ctx* c, const OnrRrVkDevice& v) {
    if (v.api_version < VK_API_VERSION_1_3) throw std::runtime_error("the game's Vulkan instance is older than 1.3");
    {
        std::lock_guard l(g_vk_setup_m);
        g_log("Vulkan device setup at the game's vkCreateDevice: %s", g_vk_setup.empty() ? "not seen (the device may lack what the kernels need)" : g_vk_setup.c_str());
    }
    if (v.queue_family == ONR_RR_VK_QUEUE_SHARED || v.queue_index == ONR_RR_VK_QUEUE_SHARED) {
        throw std::runtime_error(
            "Vulkan host device: no spare queue was reserved at vkCreateDevice; host must supply an existing compute queue with queue_lock/queue_unlock");
    }
    HostDevice h{static_cast<VkInstance>(v.instance), static_cast<VkPhysicalDevice>(v.physical_device), static_cast<VkDevice>(v.device),
                 v.queue_family, v.queue_index};
    if (v.size >= offsetof(OnrRrVkDevice, queue_unlock) + sizeof(v.queue_unlock) && v.queue_lock && v.queue_unlock) {
        h.queue_lock = [lock = v.queue_lock, user = v.queue_user] {
            if (lock(user) != ONR_RR_OK) throw std::runtime_error("could not lock the host Vulkan queue");
        };
        h.queue_unlock = [unlock = v.queue_unlock, user = v.queue_user] { unlock(user); };
    }
    std::string err;
    if (!c->dev.adopt(h, err)) throw std::runtime_error("Vulkan host device: " + err);
    c->vk_host = true;
    c->lite_has_fp8 = c->dev.info().fp8_coopmat;
    c->dev.set_stamps(g_stamps);
    g_log("Vulkan host device: %s, driver %s; the runtime's queue: family %u, index %u%s", c->dev.info().name.c_str(),
          c->dev.info().driver_info.c_str(), v.queue_family, v.queue_index,
          h.queue_lock ? " (shared queue, locked)" : "");
    if (std::string why = gpu_reason(c->dev, c->shader_dir); !why.empty()) throw std::runtime_error(why);
    pick_kernels(c);
    resolve_compiler(c, true);
    std::string direct_label;
    parse_vk_direct_env(c->vk_direct_in_req, c->vk_direct_out_req, direct_label);
    const bool try_direct_vk = c->vk_direct_in_req || c->vk_direct_out_req;
    load_named(c, c->kern, c->dev, "vulkan-host", "utility", {"ingest", "pack", "selftest"});
    load_named(c, c->kern, c->dev, "vulkan-host", "sampler", {"selftest_tex"});
    try {
        vk_selftest(c);
    } catch (const std::exception& e) {
        throw std::runtime_error(format_pipeline_error(c, "vulkan-host", "selftest", "selftest", exception_what(e)));
    }
    // Direct view path (d3d_ kernels, set 0 = per-recording retired views): enabled per ONR_RR_DIRECT after self-test.
    if (!try_direct_vk) {
        c->last_fallback_in = direct_label;
        c->last_fallback_out = direct_label;
        g_log("Vulkan host backend: %s (guides and output copied; ONR_RR_DIRECT=1|in|out enables direct views)", direct_label.c_str());
    } else {
        bool loaded = false;
        try {
            load_named(c, c->kern, c->dev, "vulkan-host", "direct", {"d3d_ingest", "d3d_pack"});
            loaded = true;
        } catch (const std::exception& e) {
            if (c->aco) throw;
            c->last_fallback_in = std::string("direct kernels unavailable: ") + e.what();
            c->last_fallback_out = c->last_fallback_in;
            g_log("Vulkan host backend: guides and output copied (%s)", e.what());
        }
        if (loaded) {
            // Throws on GPU submission/fence timeout or device loss (do not swallow hung queue into copy fallback);
            // returns non-empty why_* only on pre-submit setup refusal or bit-mismatch.
            const VkDirectCheck chk = vk_check_direct(c, c->vk_direct_in_req, c->vk_direct_out_req);
            c->vk_direct_in_ok = c->vk_direct_in_req && chk.in_ok;
            c->vk_direct_out_ok = c->vk_direct_out_req && chk.out_ok;
            c->direct_ok = c->vk_direct_in_ok || c->vk_direct_out_ok;
            if (!c->vk_direct_in_req) c->last_fallback_in = "disabled (output-only mode)";
            else if (!c->vk_direct_in_ok) c->last_fallback_in = "vk_check_direct failed: " + chk.why_in;
            if (!c->vk_direct_out_req) c->last_fallback_out = "disabled (input-only mode)";
            else if (!c->vk_direct_out_ok) c->last_fallback_out = "vk_check_direct failed: " + chk.why_out;
            if (c->direct_ok) {
                const char* active_desc = (c->vk_direct_in_ok && c->vk_direct_out_ok)
                                              ? "inputs+output"
                                              : (c->vk_direct_in_ok ? "inputs-only" : "output-only");
                g_log("Vulkan host backend: direct mode=%s enabled (%s; in=%s, out=%s; ONR_RR_DIRECT=0 disables)",
                      direct_label.c_str(), active_desc,
                      c->last_fallback_in.empty() ? "ok" : c->last_fallback_in.c_str(),
                      c->last_fallback_out.empty() ? "ok" : c->last_fallback_out.c_str());
            } else {
                const std::string why = (!chk.why_in.empty() && !chk.why_out.empty() && chk.why_in != chk.why_out)
                                            ? ("in: " + chk.why_in + "; out: " + chk.why_out)
                                            : (!chk.why_in.empty() ? chk.why_in : chk.why_out);
                g_log("Vulkan host backend: direct mode=%s rejected by self-test (%s); falling back to copy", direct_label.c_str(), why.c_str());
            }
        }
    }
    for (uint32_t s = 0; s < 8; ++s) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kMaxQueries;
        check_vk(vkCreateQueryPool(c->dev.vk(), &qi, nullptr, &c->hqp[s]), "vkCreateQueryPool");
    }
    c->vhq_seq = c->dev.create_host_coherent(Ctx::kHostSlots * sizeof(uint64_t), reinterpret_cast<void**>(&c->vhq_seq_map));
    if (c->vhq_seq_map) memset(c->vhq_seq_map, 0, Ctx::kHostSlots * sizeof(uint64_t));
    g_log("backend: Vulkan host (the game's device), kernels recorded into the game's command buffer");
    c->state = ONR_RR_STATE_BUILDING;
    // A feature for a small secondary view (Indiana Jones makes one at 640x360 or less beside the main one): its
    // network beside the main one on another queue is where the GPU timeouts came from, so it shows the scaled colour.
    // ONR_RR_SMALL_VIEWS=1 runs the network there too.
    if (c->out_size.x < 960 && !getenv("ONR_RR_SMALL_VIEWS")) {
        c->small_view = true;
        c->state = ONR_RR_STATE_READY;
        c->message = "small secondary view: colour scaled without the network";
        g_log("output %dx%d: a small secondary view, the colour is scaled without the network (ONR_RR_SMALL_VIEWS=1 runs it)", c->out_size.x,
              c->out_size.y);
        return;
    }
    c->message = "building the network";
    start_build(c);
}

int32_t Create(const OnrRrCreateInfo* in, void** out) {
    const OnrRrVkDevice* vkd = in && in->size >= ONR_RR_CREATE_INFO_SIZE_V3 ? in->vk_device : nullptr;
    if (!in || !out || in->size < ONR_RR_CREATE_INFO_SIZE_V1 || (!in->d3d12_device && !vkd) || !in->output_width || !in->output_height ||
        (vkd && (vkd->size < ONR_RR_VK_DEVICE_SIZE_V1 || !vkd->device || !vkd->physical_device)))
        return fail(ONR_RR_INVALID_ARGUMENT, "Create: missing arguments");
    sweep_retired();
    auto* c = new Ctx;
    try {
        const uint32_t compiler = in->size >= offsetof(OnrRrCreateInfo, compiler) + sizeof(in->compiler) ? in->compiler : 0;
        if (compiler != 0) throw std::runtime_error("Create: release compiler override is disabled (pass compiler=0)");
        c->compiler_choice = 0;
        const uint32_t preset_in = in->size >= offsetof(OnrRrCreateInfo, preset) + sizeof(in->preset) ? in->preset : uint32_t(ONR_RR_PRESET_FULL);
        c->requested_preset_auto = (preset_in == uint32_t(ONR_RR_PRESET_AUTO));
        c->requested_preset_raw = preset_in;
        c->requested_preset = uint32_t(ONR_RR_PRESET_FULL);
        c->active_preset = c->requested_preset;
        uint32_t choice = in->size >= offsetof(OnrRrCreateInfo, backend) + sizeof(in->backend) ? in->backend : uint32_t(ONR_RR_BACKEND_CHOICE_VULKAN);
        if (choice > ONR_RR_BACKEND_CHOICE_VULKAN && !vkd) throw std::runtime_error("Create: unsupported backend choice");
        if (choice == ONR_RR_BACKEND_CHOICE_AUTO) {
            if (const char* e = getenv("ONR_RR_BACKEND"))
                choice = !_stricmp(e, "vulkan") ? ONR_RR_BACKEND_CHOICE_VULKAN : !_stricmp(e, "d3d12") ? ONR_RR_BACKEND_CHOICE_D3D12 : choice;
        }
        if (driver_path("safe")) {
            choice = ONR_RR_BACKEND_CHOICE_VULKAN;
            c->d3d_message = "OPENNR_DRIVER_PATH=safe";
        }
        std::wstring dir = module_dir();
        g_log.open(in->log_path ? std::wstring(in->log_path) : dir + L"\\OtterRR.log", g_live.load() == 1);
        g_log("compiler requested: release policy (RDNA4=ACO strict, RDNA3=LLPC)");
        if (!vkd) {
            c->d3d = onr::unwrap_d3d12_device(static_cast<ID3D12Device*>(in->d3d12_device), /*allow_heap_fallback=*/true);
            if (!c->d3d) throw std::runtime_error("Create: null D3D12 device");
        }
        std::wstring data = in->data_dir ? std::wstring(in->data_dir) : default_data_dir(dir);
        c->data_dir = data;
        c->shader_dir = data + L"\\shaders";
        c->dlssd_path = in->dlssd_path ? in->dlssd_path : L"";
        c->weights_source = utf8(c->dlssd_path);
        wchar_t local[MAX_PATH] = {};
        c->cache_dir = in->cache_dir ? std::wstring(in->cache_dir)
                       : GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH) ? std::wstring(local) + L"\\OpenRR\\cache"
                                                                                 : std::wstring();
        c->out_size = {int32_t(in->output_width), int32_t(in->output_height)};
        c->max_render = {int32_t(in->max_render_width), int32_t(in->max_render_height)};
        g_log("OpenRR " ONR_RR_RUNTIME_VERSION " runtime: create, output %dx%d, render up to %dx%d, shaders %s, weights from %s", c->out_size.x,
              c->out_size.y, c->max_render.x, c->max_render.y, utf8(c->shader_dir).c_str(), c->weights_source.c_str());
        if (in->mode == ONR_RR_MODE_FAITHFUL) g_log("faithful mode asked for: this runtime has only the _f kernels, those it is");
        if (g_guide_stats) g_log("guide statistics on (ONR_RR_GUIDE_STATS): the disocclusion mask and the SSS guide are read back every 3 s");
        if (vkd) {
            create_vk_host(c, *vkd);
            *out = c;
            return ONR_RR_OK;
        }
        LUID luid = c->d3d->GetAdapterLuid();
        DeviceOptions o;
        o.luid = reinterpret_cast<const uint8_t*>(&luid);
        o.interop = true;
        o.descriptors = true;
        std::string err;
        if (!c->dev.init(err, o)) throw std::runtime_error("Vulkan: " + err);
        c->lite_has_fp8 = c->dev.info().fp8_coopmat;
        // timestamps only at the submit's boundaries: one around every dispatch serialises the ones without a barrier
        c->dev.set_stamps(g_stamps);
        g_log("Vulkan device: %s, driver %s%s", c->dev.info().name.c_str(), c->dev.info().driver_info.c_str(),
              c->dev.info().luid_fallback ? " (matched via unique discrete AMD GPU fallback after LUID mismatch)" : "");
        std::string why = gpu_reason(c->dev, c->shader_dir);
        if (!why.empty()) {
            destroy_ctx(c);
            return fail(ONR_RR_UNSUPPORTED, why);
        }
        pick_kernels(c);
        c->fn.memProps = reinterpret_cast<PFN_vkGetMemoryWin32HandlePropertiesKHR>(vkGetDeviceProcAddr(c->dev.vk(), "vkGetMemoryWin32HandlePropertiesKHR"));
        c->fn.importSem = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(c->dev.vk(), "vkImportSemaphoreWin32HandleKHR"));
        if (!c->fn.memProps || !c->fn.importSem) throw std::runtime_error("Win32 interop entry points missing");
        resolve_compiler(c, choice == ONR_RR_BACKEND_CHOICE_VULKAN);
        // D3D12 backend: only for a host that knows Record (ABI 4 sets the choice), and only after its self-test
        if (choice != ONR_RR_BACKEND_CHOICE_VULKAN) {
            try {
                d3d_setup(c);
                c->use_d3d = true;
                g_log("backend: D3D12 (%s), kernels recorded into the game's command list; ELF cache %s", choice == ONR_RR_BACKEND_CHOICE_D3D12 ? "asked for" : "auto",
                      utf8(c->cache_dir).c_str());
            } catch (const std::exception& e) {
                if (c->aco_strict || choice == ONR_RR_BACKEND_CHOICE_D3D12) throw;
                c->sampler_ok = true;
                c->last_fallback_sampler.clear();
                c->d3d_message = e.what();
                g_log("backend: Vulkan, the D3D12 path is not usable here: %s", e.what());
                resolve_compiler(c, true);
            }
        } else {
            g_log("backend: Vulkan (%s)", in->size > ONR_RR_CREATE_INFO_SIZE_V1 ? "asked for" : "host without the backend choice");
        }
        if (!c->use_d3d) {
            load_named(c, c->kern, c->dev, "vulkan-bridge", "utility", {"ingest", "pack"});
        }
        c->toVk.create(c->d3d, c->dev, c->fn);
        c->fromVk.create(c->d3d, c->dev, c->fn);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = c->dev.family();
        check_vk(vkCreateCommandPool(c->dev.vk(), &pci, nullptr, &c->pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = c->pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = kSubmits;
        check_vk(vkAllocateCommandBuffers(c->dev.vk(), &cai, c->cmd), "vkAllocateCommandBuffers");
        for (int s = 0; s < kSubmits; ++s) {
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            check_vk(vkCreateFence(c->dev.vk(), &fci, nullptr, &c->done[s]), "vkCreateFence");
            VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            q.queryType = VK_QUERY_TYPE_TIMESTAMP;
            q.queryCount = kMaxQueries;
            check_vk(vkCreateQueryPool(c->dev.vk(), &q, nullptr, &c->qp[s]), "vkCreateQueryPool");
        }
        c->state = ONR_RR_STATE_BUILDING;
        c->message = "building the network";
        start_build(c);
        *out = c;
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        const std::string what = exception_what(e);
        g_log("create failed: %s", what.c_str());
        const std::string driver = c->dev.info().driver_info;
        destroy_ctx(c);
        if (std::strstr(what.c_str(), pal::kOldDriver)) {
            char b[200];
            const std::string ver = driver.empty() ? std::string("unknown") : driver.substr(0, driver.find(" ("));
            snprintf(b, sizeof b, ONR_RR_OLD_DRIVER, ver.c_str());
            return fail(ONR_RR_UNSUPPORTED, b);
        }
        return fail(ONR_RR_FAILED, what);
    }
}

int32_t Destroy(void* ctx) {
    if (!ctx) return ONR_RR_OK;
    auto* c = static_cast<Ctx*>(ctx);
    g_log("destroy after %llu network frames", (unsigned long long)c->frames);
    destroy_ctx(c);
    g_log.flush();
    return ONR_RR_OK;
}

int32_t SetMode(void* ctx, uint32_t mode) {
    if (!ctx) return fail(ONR_RR_INVALID_ARGUMENT, "SetMode: no context");
    // only the fast mode is built; a host that still asks for faithful keeps fast
    static std::atomic<bool> logged{false};
    if (mode == ONR_RR_MODE_FAITHFUL && !logged.exchange(true))
        g_log("faithful mode asked for: this runtime has only the _f kernels, those it is");
    return ONR_RR_OK;
}

// ------------------------------------------------------------------------------------------------ guide stats

// bytes per texel of the formats a mask or a guide comes in (their first channel is read), 0 for others
UINT stats_texel_bytes(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: return 1;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UNORM: return 2;
    case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return 4;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT: return 8;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return 16;
    default: return 0;
    }
}

float stats_texel(const uint8_t* p, DXGI_FORMAT f) {
    uint16_t h;
    float v;
    switch (f) {
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM:
        return float(*p) / 255.0f;
    case DXGI_FORMAT_R16_UNORM: memcpy(&h, p, 2); return float(h) / 65535.0f;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT:
        memcpy(&v, p, 4);
        return v;
    default: {   // half
        memcpy(&h, p, 2);
        const uint32_t e = (h >> 10) & 31, m = h & 1023;
        v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), int(e) - 25);
        return h >> 15 ? -v : v;
    }
    }
}

// What the game puts in the disocclusion mask and the SSS guide (diagnostics, ONR_RR_GUIDE_STATS=1): every 3 s both
// are copied on the frame's list into readback buffers of ours and summed up in the log 8 frames later (the copies
// have run by then), on a thread of its own so the game's thread does not wait for the sums.
void stats_sum(GuideStats s, int k, uint64_t seq) {
    const char* name[2] = {"disocclusion mask", "SSS guide"};
    const UINT tb = stats_texel_bytes(s.format);
    if (!tb) {
        g_log("frame %llu: %s in DXGI format %d: no statistics for it", (unsigned long long)seq, name[k], int(s.format));
        return;
    }
    uint8_t* p = nullptr;
    D3D12_RANGE rr{0, SIZE_T(s.bytes)}, none{0, 0};
    if (FAILED(s.rb->Map(0, &rr, reinterpret_cast<void**>(&p)))) return;
    float mn = INFINITY, mx = -INFINITY;
    double sum = 0;
    uint64_t n = 0, half = 0, nonzero = 0, neg = 0, bad = 0;
    uint64_t hist[5] = {};   // positive values in (0,1], (1,10], (10,100], (100,1000], > 1000
    const uint32_t x1 = std::min(s.tw, s.x + s.w), y1 = std::min(s.th, s.y + s.h);
    for (uint32_t y = s.y; y < y1; ++y)
        for (uint32_t x = s.x; x < x1; ++x) {
            const float v = stats_texel(p + s.fp.Offset + UINT64(y) * s.fp.Footprint.RowPitch + UINT64(x) * tb, s.format);
            if (!std::isfinite(v)) {
                ++bad;
                continue;
            }
            mn = std::min(mn, v), mx = std::max(mx, v), sum += v, ++n;
            half += v > 0.5f, nonzero += v != 0.0f, neg += v < 0.0f;
            if (v > 0.0f) ++hist[v <= 1.0f ? 0 : v <= 10.0f ? 1 : v <= 100.0f ? 2 : v <= 1000.0f ? 3 : 4];
        }
    s.rb->Unmap(0, &none);
    const double pc = n ? 100.0 / double(n) : 0.0;
    char hs[160] = "";
    if (k == 0)
        snprintf(hs, sizeof hs, "; positive in (0,1] %llu, (1,10] %llu, (10,100] %llu, (100,1000] %llu, > 1000 %llu",
                 (unsigned long long)hist[0], (unsigned long long)hist[1], (unsigned long long)hist[2],
                 (unsigned long long)hist[3], (unsigned long long)hist[4]);
    g_log("frame %llu: %s (%ux%u at %u,%u of a %ux%u texture, DXGI format %d): min %g, max %g, mean %g, > 0.5 in %.2f%%, "
          "non-zero in %.2f%%, negative in %.2f%%, NaN/inf %llu%s",
          (unsigned long long)seq, name[k], x1 > s.x ? x1 - s.x : 0, y1 > s.y ? y1 - s.y : 0, s.x, s.y, s.tw, s.th,
          int(s.format), n ? mn : 0.0f, n ? mx : 0.0f, n ? sum / double(n) : 0.0, double(half) * pc, double(nonzero) * pc,
          double(neg) * pc, (unsigned long long)bad, hs);
}

void stats_read(Ctx* c, uint64_t seq) {
    if (!(c->stats[0].pending || c->stats[1].pending) || seq < c->stats_seq + 8) return;
    GuideStats g[2] = {c->stats[0], c->stats[1]};
    for (int k = 0; k < 2; ++k)
        if (g[k].pending) g[k].rb->AddRef();
    c->stats[0].pending = c->stats[1].pending = false;
    if (c->stats_thread.joinable()) c->stats_thread.join();
    c->stats_busy->store(true);
    c->stats_thread = std::thread([g0 = g[0], g1 = g[1], seq = c->stats_seq, busy = c->stats_busy] {
        const GuideStats g[2] = {g0, g1};
        for (int k = 0; k < 2; ++k)
            if (g[k].pending) stats_sum(g[k], k, seq), g[k].rb->Release();
        busy->store(false);
    });
}

void stats_record(Ctx* c, const Job& j, ID3D12GraphicsCommandList* cl) {
    const ULONGLONG now = GetTickCount64();
    if (!g_guide_stats || c->stats[0].pending || c->stats[1].pending || c->stats_busy->load() || now - c->stats_tick < 3000) return;
    const OnrRrTexture* tex[2] = {&j.f.disocclusion_mask, &j.f.sss_guide};
    const int slot[2] = {G_DM, G_SSS};
    for (int k = 0; k < 2; ++k) {
        if (!j.in[slot[k]].present) continue;
        auto* r = static_cast<ID3D12Resource*>(tex[k]->resource);
        D3D12_RESOURCE_DESC rd = r->GetDesc();
        rd.Alignment = 0;   // D3D12 rejects USE_TIGHT_ALIGNMENT with non-zero Alignment
        GuideStats& s = c->stats[k];
        UINT64 total = 0;
        c->d3d->GetCopyableFootprints(&rd, 0, 1, 0, &s.fp, nullptr, nullptr, &total);
        if (!s.rb || s.bytes < total) {
            if (s.rb) s.rb->Release();   // idle: its last copy was read back
            s.rb = nullptr, s.bytes = 0;
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC bd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, total, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                                   D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
            if (FAILED(c->d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                       IID_PPV_ARGS(&s.rb))))
                continue;
            s.bytes = total;
        }
        s.format = rd.Format, s.tw = uint32_t(rd.Width), s.th = rd.Height;
        s.x = tex[k]->x, s.y = tex[k]->y, s.w = j.f.render_width, s.h = j.f.render_height;
        const auto st = D3D12_RESOURCE_STATES(tex[k]->state);
        D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, D3D12_RESOURCE_STATE_COPY_SOURCE};
        if (st != D3D12_RESOURCE_STATE_COPY_SOURCE) cl->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION dst{s.rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = s.fp;
        D3D12_TEXTURE_COPY_LOCATION src{r, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        src.SubresourceIndex = 0;
        cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        if (st != D3D12_RESOURCE_STATE_COPY_SOURCE) cl->ResourceBarrier(1, &b);
        s.pending = true;
        c->stats_seq = j.seq, c->stats_tick = now;
    }
}

int32_t check_output_rect(const Ctx& c, const OnrRrTexture& output, uint64_t width, uint32_t height) {
    const auto output_width = uint32_t(c.out_size.x);
    const auto output_height = uint32_t(c.out_size.y);
    if (uint64_t(output.x) + output_width <= width && uint64_t(output.y) + output_height <= height)
        return ONR_RR_OK;
    return fail(ONR_RR_INVALID_ARGUMENT,
                "output rectangle at (" + std::to_string(output.x) + ", " + std::to_string(output.y) + ") of size " +
                    std::to_string(output_width) + "x" + std::to_string(output_height) +
                    " exceeds output texture " + std::to_string(width) + "x" + std::to_string(height));
}

// colour, depth, motion vectors, albedos and normals read as zeros would degrade or break the frame: refuse instead.
const char* required_guide(int i) {
    return i == G_COLOR ? "colour" : i == G_DEPTH ? "depth" : i == G_MV ? "motion vectors" :
           i == G_ALBEDO ? "diffuse albedo" : i == G_SPEC ? "specular albedo" : i == G_NORMALS ? "normals" : nullptr;
}

bool log_guide_error_once(Ctx* c, const std::string& tag) {
    return c->logged_guide_errors.size() < 64 && c->logged_guide_errors.insert(tag).second;
}

int32_t refuse_guide(Ctx* c, const char* name, const char* kind, uint32_t format) {
    if (log_guide_error_once(c, std::string("refuse:") + name + ":" + kind + ":" + std::to_string(format))) {
        g_log("%s has %s %u, which is not read; the frame is refused", name, kind, format);
    }
    return fail(ONR_RR_UNSUPPORTED, std::string(name) + " has " + kind + " " + std::to_string(format) + ", which is not read");
}

// a frame's job: the guides laid out as placed footprints of one buffer from offset 0 (in_bytes in all) and the
// output's rows (out_bytes); ONR_RR_UNSUPPORTED for an output format that is not written or a required guide not read
int32_t plan_job(Ctx* c, const OnrRrFrame* f, std::unique_ptr<Job>& j, D3D12_PLACED_SUBRESOURCE_FOOTPRINT* fp, UINT64& off, UINT64& obytes) {
    j = std::make_unique<Job>();
    j->seq = ++c->seq;
    // Preserve this frame's reset if plan_job refuses or throws before handing ownership to j.
    struct PlanResetGuard {
        Ctx* c;
        uint64_t seq;
        ~PlanResetGuard() { if (seq) record_lost_reset(c, seq); }
    } reset_guard{c, (f->flags & ONR_RR_FRAME_RESET) ? j->seq : 0};
    memcpy(&j->f, f, std::min<size_t>(f->size, sizeof(OnrRrFrame)));
    j->f.size = sizeof(OnrRrFrame);
    // a host from before the V4 tail gave the layer's opacity knowing it was not read: it stays unread
    if (f->size <= ONR_RR_FRAME_SIZE_V4) j->f.transparency_opacity = {};
    if (!j->f.transparency_layer.resource) j->f.transparency_opacity = {}, j->f.transparency_motion = {};
    if (j->f.flags & ONR_RR_FRAME_ROUGHNESS_PACKED) j->f.roughness = {};
    // rr2 has no input for the ray direction + hit distance (nvngx_dlssd.dll binds only DLSSD.SpecularHitDistance)
    if (j->f.specular_ray_direction_hit_distance.resource && !c->logged_ray) {
        c->logged_ray = true;
        g_log("specular ray direction + hit distance given: not read (rr2 takes only the specular hit distance)");
    }
    j->f.specular_ray_direction_hit_distance = {};
    if ((!j->f.render_width || !j->f.render_height) && c->vk_host) {
        auto* ci = static_cast<const OnrRrVkImage*>(f->color.resource);
        j->f.render_width = ci->width, j->f.render_height = ci->height;
    } else if (!j->f.render_width || !j->f.render_height) {
        D3D12_RESOURCE_DESC cd = static_cast<ID3D12Resource*>(f->color.resource)->GetDesc();
        j->f.render_width = uint32_t(cd.Width), j->f.render_height = cd.Height;
    }
    const OnrRrFrame* g = &j->f;
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(*g, tex);
    off = 0;
    auto check_small_guide = [&](int slot, uint32_t tw, uint32_t th, uint32_t req_w, uint32_t req_h,
                                 uint32_t& need_w, uint32_t& need_h, bool& padded) -> int32_t {
        if (tex[slot]->x > 65535u || tex[slot]->y > 65535u) {
            return fail(ONR_RR_INVALID_ARGUMENT,
                        "guide " + std::to_string(slot) + " subrect origin (" + std::to_string(tex[slot]->x) + ", " +
                            std::to_string(tex[slot]->y) + ") exceeds 16-bit limit");
        }
        const uint64_t end_x = uint64_t(tex[slot]->x) + req_w;
        const uint64_t end_y = uint64_t(tex[slot]->y) + req_h;
        padded = end_x > tw || end_y > th;
        const uint64_t nw = std::max<uint64_t>(tw, end_x);
        const uint64_t nh = std::max<uint64_t>(th, end_y);
        if (nw > 65535u || nh > 65535u) {
            return fail(ONR_RR_INVALID_ARGUMENT,
                        "guide " + std::to_string(slot) + " padded extent " + std::to_string(nw) + "x" +
                            std::to_string(nh) + " exceeds limit");
        }
        need_w = uint32_t(nw);
        need_h = uint32_t(nh);
        if (padded && !(c->logged_small & (1u << uint32_t(slot)))) {
            c->logged_small |= (1u << uint32_t(slot));
            g_log("guide %d (%ux%u, subrect %u,%u) is smaller than read extent %ux%u: out-of-bounds pixels read as zeros",
                  slot, tw, th, tex[slot]->x, tex[slot]->y, req_w, req_h);
        }
        return ONR_RR_OK;
    };
    for (int i = 0; i < G_COUNT; ++i) {
        const uint32_t req_w = i == G_TLMV ? 1u : j->f.render_width;
        const uint32_t req_h = i == G_TLMV ? 1u : j->f.render_height;
        if (tex[i]->resource && c->vk_host) {
            // Vulkan: the mip level's rows at 256-byte pitch, as the D3D12 footprints
            auto* im = static_cast<const OnrRrVkImage*>(tex[i]->resource);
            const Tf tf = tf_of_vk(VkFormat(im->format));
            if (tf == TF_NONE || !im->image || !im->width || !im->height) {
                if (const char* name = required_guide(i)) {
                    if (tf == TF_NONE) return refuse_guide(c, name, "VkFormat", im->format);
                    if (log_guide_error_once(c, std::string("refuse:") + name + ":null_or_zero")) {
                        g_log("%s has null Vulkan image or zero extent (%ux%u); the frame is refused", name, im->width, im->height);
                    }
                    return fail(ONR_RR_UNSUPPORTED, std::string(name) + " has null Vulkan image or zero extent");
                }
                if (log_guide_error_once(c, "vk:" + std::to_string(i) + ":" + std::to_string(im->format))) {
                    g_log("guide %d has VkFormat %u (%ux%u), which is not read; it is left out", i, im->format, im->width, im->height);
                }
                continue;
            }
            uint32_t need_w = im->width, need_h = im->height;
            bool padded = false;
            if (int32_t rc = check_small_guide(i, im->width, im->height, req_w, req_h, need_w, need_h, padded)) return rc;
            const UINT pitch = (need_w * tf_bytes(tf) + 255u) & ~255u;
            j->in[i] = Copy{true, tf, off, pitch, tex[i]->x, tex[i]->y, false, im->width, im->height, im->format, need_h, padded};
            off = (off + UINT64(pitch) * need_h + 511) & ~UINT64(511);
            continue;
        }
        auto* r = static_cast<ID3D12Resource*>(tex[i]->resource);
        if (!r) continue;
        D3D12_RESOURCE_DESC rd = r->GetDesc();
        rd.Alignment = 0;   // D3D12 rejects USE_TIGHT_ALIGNMENT with non-zero Alignment
        Tf tf = tf_of(rd.Format);
        if (tf == TF_NONE) {
            if (const char* name = required_guide(i)) return refuse_guide(c, name, "DXGI format", uint32_t(rd.Format));
            if (log_guide_error_once(c, "dxgi:" + std::to_string(i) + ":" + std::to_string(int(rd.Format)))) {
                g_log("guide %d has DXGI format %d, which is not read; it is left out", i, int(rd.Format));
            }
            continue;
        }
        uint32_t need_w = uint32_t(rd.Width), need_h = rd.Height;
        bool padded = false;
        if (int32_t rc = check_small_guide(i, uint32_t(rd.Width), rd.Height, req_w, req_h, need_w, need_h, padded)) return rc;
        auto& fc = c->fps[i];
        if (fc.off != off || memcmp(&fc.desc, &rd, sizeof rd)) {
            fc.desc = rd, fc.off = off;
            c->d3d->GetCopyableFootprints(&rd, 0, 1, off, &fc.fp, nullptr, nullptr, &fc.total);
        }
        fp[i] = fc.fp;
        // a planar depth-stencil copies its depth plane alone: R32G8X24 gives R32 rows, not 8-byte texels
        if (Tf plane = tf_of(fp[i].Footprint.Format)) tf = plane;
        UINT pitch = fp[i].Footprint.RowPitch;
        if (padded) {
            const UINT need_pitch = (need_w * tf_bytes(tf) + 255u) & ~255u;
            if (need_pitch > pitch) pitch = need_pitch;
            fp[i].Footprint.RowPitch = pitch;
        }
        const UINT64 total = padded ? UINT64(pitch) * need_h : fc.total;
        j->in[i] = Copy{true, tf, fp[i].Offset, pitch, tex[i]->x, tex[i]->y, false, uint32_t(rd.Width), rd.Height, uint32_t(rd.Format), need_h, padded};
        off = (fp[i].Offset + total + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) & ~UINT64(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1);
    }
    if (int(j->in[G_TL].present) != c->logged_tl) {
        c->logged_tl = int(j->in[G_TL].present);
        if (j->in[G_TL].present) {
            const Copy& tl = j->in[G_TL];
            g_log("frame %llu: transparency layer given (%ux%u, %s %u, subrect %u,%u): composited over the output",
                  (unsigned long long)j->seq, tl.tw, tl.th, c->vk_host ? "VkFormat" : "DXGI format", tl.fmt, g->transparency_layer.x,
                  g->transparency_layer.y);
        } else {
            g_log("frame %llu: no transparency layer", (unsigned long long)j->seq);
        }
    }
    const bool dm_invert = j->in[G_DM].present && (g->flags & ONR_RR_FRAME_DM_INVERT);
    const bool dm_clamp = j->in[G_DM].present && (g->flags & ONR_RR_FRAME_DM_CLAMP);
    const float dm_scale = j->in[G_DM].present && g->disocclusion_mask_scale > 0.0f ? g->disocclusion_mask_scale : 1.0f;
    if (const int opt = int(j->in[G_DM].present) | int(j->in[G_SSS].present) << 1 | int(dm_invert) << 2 | int(dm_clamp) << 3;
        opt != c->logged_opt || dm_scale != c->logged_dm_scale) {
        c->logged_opt = opt, c->logged_dm_scale = dm_scale;
        char sc[48] = "";
        if (dm_scale != 1.0f) snprintf(sc, sizeof sc, ", scaled by %g", dm_scale);
        g_log("frame %llu: disocclusion mask %s%s%s, SSS guide %s (both go into the first encoder)", (unsigned long long)j->seq,
              opt & 4 ? "given, read as 1 - mask (diagnostic)" : opt & 1 ? "given" : "absent", sc,
              opt & 8 ? ", clamped to 0..1" : "", opt & 2 ? "given" : "absent");
    }
    if (const int more = int(j->in[G_RESP].present) | int(j->in[G_CBT].present) << 1 | int(j->in[G_DOF].present) << 2 |
                         int(j->in[G_SMV].present) << 3 | int(j->in[G_TLO].present) << 4 | int(j->in[G_TLMV].present) << 5 |
                         int(!j->in[G_HIT].present) << 6;
        more != c->logged_more) {
        c->logged_more = more;
        const bool narrow = (more & 5) && c->engine_ready && c->engine.fast() && !c->engine.wide_attr_ok();
        g_log("frame %llu: responsivity mask %s, ColorBeforeTransparency %s, depth of field guide %s, reflection motion "
              "vectors %s (first encoder); transparency opacity %s, its motion vectors %s (downsample, with the layer); "
              "specular hit distance %s%s",
              (unsigned long long)j->seq, more & 1 ? "given" : "absent", more & 2 ? "given" : "absent", more & 4 ? "given" : "absent",
              more & 8 ? "given" : "absent", more & 16 ? "given" : "absent", more & 32 ? "given" : "absent",
              more & 64 ? "absent (the reflections take the pixel's motion vector)" : "given",
              narrow ? "; the 64-byte record kernels are missing, the mask and the depth of field guide are left out" : "");
    }
    if (c->vk_host) {
        auto* oi = static_cast<const OnrRrVkImage*>(f->output.resource);
        j->out_tf = tf_of_vk(VkFormat(oi->format));
        if (!tf_writable(j->out_tf) || !oi->image)
            return fail(ONR_RR_UNSUPPORTED, "output VkFormat " + std::to_string(oi->format) +
                                                " is not written (written: RGBA16F/32F, B10G11R11, A2B10G10R10, RGBA8/BGRA8 (sRGB too), RGBA16, E5B9G9R9)");
        if (int32_t rc = check_output_rect(*c, f->output, oi->width, oi->height)) return rc;
        j->out_pitch = (uint32_t(c->out_size.x) * tf_bytes(j->out_tf) + 255) & ~255u;
        j->out_bytes = obytes = UINT64(j->out_pitch) * uint32_t(c->out_size.y);
    } else {
        auto* outr = static_cast<ID3D12Resource*>(f->output.resource);
        D3D12_RESOURCE_DESC od = outr->GetDesc();
        j->out_tf = tf_of(od.Format);
        if (!tf_writable(j->out_tf))
            return fail(ONR_RR_UNSUPPORTED, "output texture format " + std::to_string(int(od.Format)) +
                                                " is not written (written: RGBA16F/32F, R11G11B10F, RGB10A2, RGBA8/BGRA8 (sRGB too), RGBA16, R9G9B9E5)");
        if (int32_t rc = check_output_rect(*c, f->output, od.Width, od.Height)) return rc;
        D3D12_RESOURCE_DESC box = od;
        box.Alignment = 0;   // D3D12 rejects USE_TIGHT_ALIGNMENT with non-zero Alignment
        box.Width = UINT64(c->out_size.x), box.Height = UINT(c->out_size.y);
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT ofp{};
        c->d3d->GetCopyableFootprints(&box, 0, 1, 0, &ofp, nullptr, nullptr, &obytes);
        j->out_bytes = obytes;
        j->out_pitch = ofp.Footprint.RowPitch;
    }
    reset_guard.seq = 0;
    return ONR_RR_OK;
}

int32_t RecordInputs(void* ctx, const OnrRrFrame* f, void* list, void** job) {
    if (!ctx || !f || !list || !job || f->size < ONR_RR_FRAME_SIZE_V1 || !f->color.resource || !f->output.resource)
        return fail(ONR_RR_INVALID_ARGUMENT, "RecordInputs: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    auto* cl = static_cast<ID3D12GraphicsCommandList*>(list);
    if (c->use_d3d) return fail(ONR_RR_UNSUPPORTED, "RecordInputs: the D3D12 backend runs, use Record");
    if (c->vk_host) return fail(ONR_RR_UNSUPPORTED, "RecordInputs: the Vulkan host backend runs, use RecordVk");
    std::lock_guard l(c->m);
    std::unique_ptr<Job> j;
    try {
        if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
        UINT64 off = 0, obytes = 0;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[G_COUNT]{};
        if (int32_t rc = plan_job(c, f, j, fp, off, obytes)) return rc;
        stats_read(c, j->seq);
        stats_record(c, *j, cl);
        const OnrRrFrame* g = &j->f;
        const OnrRrTexture* tex[G_COUNT];
        frame_textures(*g, tex);
        if (!c->input || c->input->size < off) {
            if (c->input) c->retired.push_back(c->input);
            c->input = std::make_shared<SharedBuffer>();
            c->input->create_d3d(c->d3d, off);
            g_log("input buffer: %llu MB", (unsigned long long)(c->input->size >> 20));
        }
        if (!c->output || c->output->size < obytes) {
            if (c->output) c->retired.push_back(c->output);
            c->output = std::make_shared<SharedBuffer>();
            c->output->create_d3d(c->d3d, obytes);
        }
        UINT64 max_pad_bytes = 0;
        for (int i = 0; i < G_COUNT; ++i) {
            if (j->in[i].present && j->in[i].padded)
                max_pad_bytes = std::max(max_pad_bytes, UINT64(j->in[i].pitch) * j->in[i].rows);
        }
        if (max_pad_bytes > 0 && (!c->bridge_zeros || c->bridge_zeros_size < max_pad_bytes)) {
            if (c->bridge_zeros) c->retired_d3d.push_back(c->bridge_zeros);
            c->bridge_zeros = nullptr;
            c->bridge_zeros_size = 0;
            const UINT64 alloc_sz = (max_pad_bytes + 65535ull) & ~65535ull;
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, alloc_sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                                   D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
            check_hr(c->d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                     IID_PPV_ARGS(&c->bridge_zeros)),
                     "bridge zeros: CreateCommittedResource");
            c->bridge_zeros_size = alloc_sz;
        }
        j->input = c->input, j->output = c->output;
        // all transitions in one barrier each way, so the copies overlap (a texture given twice is moved once)
        auto* in = c->input->res;
        D3D12_RESOURCE_BARRIER bar[G_COUNT + 1];
        UINT nb = 0;
        auto add = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
            if (a == b) return;
            for (UINT k = 0; k < nb; ++k)
                if (bar[k].Transition.pResource == r) return;
            bar[nb] = {D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            bar[nb++].Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        };
        add(in, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        for (int i = 0; i < G_COUNT; ++i)
            if (j->in[i].present) add(static_cast<ID3D12Resource*>(tex[i]->resource), D3D12_RESOURCE_STATES(tex[i]->state), D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (nb) cl->ResourceBarrier(nb, bar);
        if (max_pad_bytes > 0) {
            for (int i = 0; i < G_COUNT; ++i) {
                if (j->in[i].present && j->in[i].padded)
                    cl->CopyBufferRegion(in, j->in[i].offset, c->bridge_zeros, 0, UINT64(j->in[i].pitch) * j->in[i].rows);
            }
            transition(cl, in, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
            transition(cl, in, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        for (int i = 0; i < G_COUNT; ++i) {
            if (!j->in[i].present) continue;
            D3D12_TEXTURE_COPY_LOCATION dst{in, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            dst.PlacedFootprint = fp[i];
            D3D12_TEXTURE_COPY_LOCATION src{static_cast<ID3D12Resource*>(tex[i]->resource), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            src.SubresourceIndex = 0;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        for (UINT k = 0; k < nb; ++k) std::swap(bar[k].Transition.StateBefore, bar[k].Transition.StateAfter);
        if (nb) cl->ResourceBarrier(nb, bar);
        Job* p = j.get();
        c->jobs[p] = std::move(j);
        // jobs the host neither enqueued nor cancelled
        while (c->jobs.size() > 64) {
            auto oldest = c->jobs.begin();
            for (auto it = c->jobs.begin(); it != c->jobs.end(); ++it)
                if (it->second->seq < oldest->second->seq) oldest = it;
            lose_reset(c, *oldest->second);
            c->jobs.erase(oldest);
        }
        *job = p;
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        const std::string what = exception_what(e);
        g_log("RecordInputs: %s", what.c_str());
        if (j) lose_reset(c, *j);
        return fail(ONR_RR_FAILED, what);
    }
}

// ------------------------------------------------------------------------------------------------ D3D12 backend

constexpr D3D12_RESOURCE_STATES kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// selftest.comp: dst, k, mid[57], last (61 dwords, the most the root signature carries)
struct SelfTestPC {
    uint32_t dst[2];   // the address as two dwords: 244 bytes without tail padding
    uint32_t k, mid[57], last;
};
static_assert(sizeof(SelfTestPC) == kMaxPushBytes);

// Vulkan host backend, at Create on the runtime's queue of the game's device: selftest.comp in a direct and an
// indirect dispatch, every value checked (the device has what the kernels need, push constants and addresses reach
// them). Throws why not.
void vk_selftest(Ctx* c) {
    Device& d = c->dev;
    Buffer out[2] = {d.create(256 * 4), d.create(256 * 4)}, args = d.create(16);
    std::vector<uint32_t> got[2] = {std::vector<uint32_t>(256), std::vector<uint32_t>(256)};
    SelfTestPC p[2]{};
    const uint32_t groups[2] = {4, 3};
    auto drop = [&] {
        for (auto& b : out) d.destroy(b);
        d.destroy(args);
    };
    try {
        const uint32_t a[4] = {groups[1], 1, 1, 0};
        d.upload(args, a, 16);
        for (int t = 0; t < 2; ++t) {
            p[t].dst[0] = uint32_t(out[t].addr), p[t].dst[1] = uint32_t(out[t].addr >> 32), p[t].k = 3 + 7 * t, p[t].last = 0x5000000u + t;
            for (uint32_t i = 0; i < 57; ++i) p[t].mid[i] = 1000u * i + 11 * t;
        }
        d.begin();
        d.dispatch(c->kern["selftest"], &p[0], sizeof p[0], groups[0]);
        d.dispatch_indirect(c->kern["selftest"], &p[1], sizeof p[1], args);
        d.submit();
        for (int t = 0; t < 2; ++t) d.download(out[t], got[t].data(), 256 * 4);
    } catch (...) {
        // Hosted Device::destroy() buries buffers under wait_own_fence when submit timed out.
        drop();
        throw;
    }
    drop();
    for (int t = 0; t < 2; ++t)
        for (uint32_t i = 0; i < groups[t] * 64; ++i) {
            const uint32_t want = p[t].k * i + p[t].mid[i % 57] + p[t].last + groups[t] * 65536u;
            if (got[t][i] != want) {
                char b[160];
                snprintf(b, sizeof b, "self-test: %s dispatch, element %u is %08x, %08x expected", t ? "indirect" : "direct", i, got[t][i], want);
                throw std::runtime_error(b);
            }
        }
    g_log("Vulkan host backend: self-test passed on the game's device (push constants, addresses, workgroup count, indirect dispatch)");
    if (c->kern.has("selftest_tex")) {
        constexpr uint32_t W = 64, H = 8;
        std::vector<uint16_t> h1(W * H * 4), h2(W * H * 4), got(W * H * 4);
        for (size_t i = 0; i < h1.size(); ++i) {
            uint16_t v = uint16_t(i * 2654435761u >> 9);
            h1[i] = (v & 0x7c00) == 0x7c00 ? uint16_t(v & 0xbfff) : v;
        }
        for (uint32_t p = 0; p < W * H; ++p) {
            h2[4 * p + 0] = ((p % W) & 1u) ? 0x4200 : 0x3c00;   // 3.0 or 1.0
            h2[4 * p + 1] = 0x0000;
            h2[4 * p + 2] = 0x0000;
            h2[4 * p + 3] = 0x3c00;   // 1.0
        }
        Buffer s1 = d.create(W * H * 8), s2 = d.create(W * H * 8), dst = d.create(W * H * 8);
        Image im1, im2;
        VkSampler smp = VK_NULL_HANDLE;
        auto cleanup_tex = [&] {
            if (smp) d.destroy(smp);
            if (im1.img) d.destroy(im1);
            if (im2.img) d.destroy(im2);
            d.reset_textures();
            d.destroy(s1), d.destroy(s2), d.destroy(dst);
        };
        try {
            d.upload(s1, h1.data(), W * H * 8);
            d.upload(s2, h2.data(), W * H * 8);
            im1 = d.create_image(W, H, VK_FORMAT_R16G16B16A16_SFLOAT, s1);
            im2 = d.create_image(W, H, VK_FORMAT_R16G16B16A16_SFLOAT, s2);
            smp = d.sampler(true, true);
            d.set_texture(1, im1, smp);
            d.set_texture(2, im2, smp);
            struct { uint64_t dst; I2 size; uint32_t slot; } pc1{dst.addr, {int32_t(W), int32_t(H)}, 1u},
                                                                pc2{dst.addr, {int32_t(W), int32_t(H)}, 2u | 0x100u};
            d.begin();
            d.dispatch(c->kern["selftest_tex"], &pc1, sizeof pc1, W * H / 64);
            d.barrier();
            d.submit();
            d.download(dst, got.data(), W * H * 8);
            if (got != h1) throw std::runtime_error("self-test: separated texture binding slot 1 mismatch");

            d.begin();
            d.dispatch(c->kern["selftest_tex"], &pc2, sizeof pc2, W * H / 64);
            d.barrier();
            d.submit();
            d.download(dst, got.data(), W * H * 8);
            for (uint32_t p = 0; p < W * H; ++p) {
                const uint16_t want_r = ((p % W) + 1u < W) ? 0x4000 : 0x4200;   // linear midpoint 2.0, clamped 3.0 at right edge
                if (got[4 * p + 0] != want_r || got[4 * p + 3] != 0x3c00)
                    throw std::runtime_error("self-test: separated sampler linear interpolation mismatch");
            }
        } catch (...) {
            cleanup_tex();
            throw;
        }
        cleanup_tex();
        g_log("Vulkan host backend: separated texture+sampler probe passed (2 slots + linear midpoint)");
    }
}

bool vk_format_can_write_without_format(VkPhysicalDevice pd, VkFormat fmt) {
    if (!pd) return false;
    VkFormatProperties3 fp3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &fp3};
    vkGetPhysicalDeviceFormatProperties2(pd, fmt, &fp2);
    const VkFormatFeatureFlags2 need =
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    return (fp3.optimalTilingFeatures & need) == need;
}

// Mirrors d3d_check_direct on the adopted Vulkan host device: independently verifies d3d_ingest (SAMPLED_IMAGE views
// at binding 0) when check_in=true, and d3d_pack (formatless STORAGE_IMAGE view at binding 1) when check_out=true.
VkDirectCheck vk_check_direct(Ctx* c, bool check_in, bool check_out) {
    Device& d = c->dev;
    VkDirectCheck res{};
    bool run_in = check_in;
    bool run_out = check_out;

    if (run_in) {
        VkFormatProperties fp16{}, fp8{};
        vkGetPhysicalDeviceFormatProperties(d.physical(), VK_FORMAT_R16G16B16A16_SFLOAT, &fp16);
        vkGetPhysicalDeviceFormatProperties(d.physical(), VK_FORMAT_R8G8B8A8_UNORM, &fp8);
        if ((fp16.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0 ||
            (fp8.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
            run_in = false;
            res.why_in = "VK_FORMAT_R16G16B16A16_SFLOAT/R8G8B8A8_UNORM lacks SAMPLED_IMAGE optimal tiling feature";
        }
    }
    if (run_out && !vk_format_can_write_without_format(d.physical(), VK_FORMAT_R16G16B16A16_SFLOAT)) {
        run_out = false;
        res.why_out = "VK_FORMAT_R16G16B16A16_SFLOAT lacks STORAGE_IMAGE/STORAGE_WRITE_WITHOUT_FORMAT optimal tiling features";
    }
    if (!run_in && !run_out) return res;

    constexpr uint32_t W = 16, H = 4;
    std::vector<uint16_t> half(W * H * 4);
    std::vector<uint8_t> bytes(W * H * 4);
    for (size_t i = 0; i < half.size(); ++i) {
        uint16_t h = uint16_t(i * 2654435761u >> 7);
        if ((h & 0x7c00) == 0x7c00) h &= 0xbfff;   // no inf / NaN
        half[i] = i < 8 ? uint16_t(i + 1) : h;      // denormals first
        bytes[i] = uint8_t(i);
    }

    Image imgs[3]{};
    auto destroy_temp = [&](Image& t) {
        if (t.img || t.view || t.mem) d.destroy(t);
    };
    auto make_temp = [&](VkFormat fmt, VkImageUsageFlags usage) -> Image {
        Image t;
        t.w = W, t.h = H;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {W, H, 1};
        ici.mipLevels = ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check_vk(vkCreateImage(d.vk(), &ici, nullptr, &t.img), "vkCreateImage");
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(d.vk(), t.img, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = d.mem_type_index(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (const VkResult r = vkAllocateMemory(d.vk(), &mai, nullptr, &t.mem); r != VK_SUCCESS) {
            destroy_temp(t);
            check_vk(r, "vkAllocateMemory");
        }
        if (const VkResult r = vkBindImageMemory(d.vk(), t.img, t.mem, 0); r != VK_SUCCESS) {
            destroy_temp(t);
            check_vk(r, "vkBindImageMemory");
        }
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = t.img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (const VkResult r = vkCreateImageView(d.vk(), &vci, nullptr, &t.view); r != VK_SUCCESS) {
            destroy_temp(t);
            check_vk(r, "vkCreateImageView");
        }
        return t;
    };

    Buffer src_h, src_b, out_h, out_b, rb_t;
    bool in_flight = false;
    auto cleanup_all = [&] {
        // Hosted Device::destroy() defers destruction into Grave under wait_own_fence when submit_own() timed out,
        // and all_retired() keeps the context in g_retired until the fence completes or the VkDevice is destroyed.
        for (auto& t : imgs) destroy_temp(t);
        for (Buffer* b : {&src_h, &src_b, &out_h, &out_b, &rb_t})
            if (b->addr) d.destroy(*b);
    };
    try {
        src_h = d.create(W * H * 8);
        if (run_in) {
            src_b = d.create(W * H * 4);
            out_h = d.create(W * H * 8);
            out_b = d.create(W * H * 4);
        }
        if (run_out) rb_t = d.create(W * H * 8);

        in_flight = true;
        d.upload(src_h, half.data(), W * H * 8);
        if (run_in) d.upload(src_b, bytes.data(), W * H * 4);
        in_flight = false;

        if (run_in) {
            imgs[0] = make_temp(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            imgs[1] = make_temp(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        }
        if (run_out) {
            imgs[2] = make_temp(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        }

        d.begin();
        VkCommandBuffer cb = d.active_cmd();
        auto img_bar = [&](VkImage img, VkImageLayout oldL, VkImageLayout newL, VkPipelineStageFlags2 ss, VkAccessFlags2 sa,
                           VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = ss, b.srcAccessMask = sa, b.dstStageMask = ds, b.dstAccessMask = da;
            b.oldLayout = oldL, b.newLayout = newL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            return b;
        };
        std::vector<VkImageMemoryBarrier2> b0;
        if (run_in) {
            b0.push_back(img_bar(imgs[0].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
            b0.push_back(img_bar(imgs[1].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
        }
        if (run_out) {
            b0.push_back(img_bar(imgs[2].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT));
        }
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = uint32_t(b0.size());
        di.pImageMemoryBarriers = b0.data();
        vkCmdPipelineBarrier2(cb, &di);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {W, H, 1};
        if (run_in) {
            vkCmdCopyBufferToImage(cb, src_h.buf, imgs[0].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            vkCmdCopyBufferToImage(cb, src_b.buf, imgs[1].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

            VkImageMemoryBarrier2 b1[2] = {
                img_bar(imgs[0].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT),
                img_bar(imgs[1].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT),
            };
            di.imageMemoryBarrierCount = 2;
            di.pImageMemoryBarriers = b1;
            vkCmdPipelineBarrier2(cb, &di);
        }

        d.use_views(0);
        if (run_in) {
            d.set_view(G_COLOR, imgs[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            d.set_view(G_ALBEDO, imgs[1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        if (run_out) {
            d.set_view(16, imgs[2].view, VK_IMAGE_LAYOUT_GENERAL);
        }

        if (run_in) {
            IngestPC ip{{}, 1.0f, 0, {}, {}, I2{int32_t(W), int32_t(H)}, {}};
            ip.dst[G_COLOR] = out_h.addr, ip.dst[G_ALBEDO] = out_b.addr;
            ip.g[G_COLOR][0] = G_COLOR, ip.g[G_COLOR][2] = TF_RGBA16F | 0u << 8 | 8u << 16;
            ip.g[G_ALBEDO][0] = G_ALBEDO, ip.g[G_ALBEDO][2] = TF_RGBA8 | 1u << 8 | 8u << 16;
            d.dispatch(c->kern["d3d_ingest"], &ip, sizeof ip, 1, 1);
        }
        if (run_out) {
            PackPC pk{src_h.addr, 0, I2{int32_t(W), int32_t(H)}, I2{int32_t(W), int32_t(H)}, 0, TF_RGBA16F | 256u};
            d.dispatch(c->kern["d3d_pack"], &pk, sizeof pk, 1, 1);

            VkImageMemoryBarrier2 b2 = img_bar(imgs[2].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b2;
            vkCmdPipelineBarrier2(cb, &di);
            vkCmdCopyImageToBuffer(cb, imgs[2].img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_t.buf, 1, &bic);
        }
        in_flight = true;
        d.submit();

        if (run_in) {
            std::vector<uint16_t> got_h(W * H * 4);
            std::vector<uint8_t> got_b(W * H * 4);
            d.download(out_h, got_h.data(), W * H * 8);
            d.download(out_b, got_b.data(), W * H * 4);
            if (got_h != half) res.why_in = "rgba16f texel read through Vulkan view differs from bits";
            else if (got_b != bytes) res.why_in = "rgba8 texel read through Vulkan view does not pack back to bytes";
            else res.in_ok = true;
        }
        if (run_out) {
            std::vector<uint16_t> got_t(W * H * 4);
            d.download(rb_t, got_t.data(), W * H * 8);
            if (got_t != half) res.why_out = "rgba16f store through Vulkan storage image view changed bits";
            else res.out_ok = true;
        }
        in_flight = false;
    } catch (const std::exception& e) {
        cleanup_all();
        if (in_flight) throw;
        if (run_in && !res.in_ok && res.why_in.empty()) res.why_in = e.what();
        if (run_out && !res.out_ok && res.why_out.empty()) res.why_out = e.what();
    }
    cleanup_all();
    return res;
}

// The kernels' push constants must fit the root constants of the D3D12 path.
static_assert(sizeof(IngestPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(PackPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(Enc0AttrPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(Enc0StagePC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(EncStagePC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DecUpPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DecDfnPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(PostDltPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DownsampleTlPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DfnImportPC) <= kMaxPushBytes, "push constants past the root constants");

// The texture paths of d3d_ingest and d3d_pack on known data, on the device's own queue: an rgba16f texture (finite
// halves, denormals included) and an rgba8 one (every byte value) read as the colour and the albedo, and the colour
// stored into an rgba16f UAV; each must come out with the bits the buffer paths give. Empty when they do.
std::string d3d_check_direct(Ctx* c, D3dDevice& dx) {
    constexpr UINT W = 16, H = 4;
    std::vector<uint16_t> half(W * H * 4);
    std::vector<uint8_t> bytes(W * H * 4);
    for (size_t i = 0; i < half.size(); ++i) {
        uint16_t h = uint16_t(i * 2654435761u >> 7);
        if ((h & 0x7c00) == 0x7c00) h &= 0xbfff;   // no inf / NaN
        half[i] = i < 8 ? uint16_t(i + 1) : h;      // a few denormals first
        bytes[i] = uint8_t(i);
    }
    ID3D12Device* dev = c->d3d;
    std::vector<ID3D12Resource*> own;
    auto tex = [&](DXGI_FORMAT f, bool uav) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, W, H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                               uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE};
        ID3D12Resource* r = nullptr;
        check_hr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r)),
                 "d3d_check_direct: texture");
        own.push_back(r);
        return r;
    };
    auto buf = [&](UINT64 n, D3D12_HEAP_TYPE t) {
        D3D12_HEAP_PROPERTIES hp{t};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
        ID3D12Resource* r = nullptr;
        check_hr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                              t == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                              IID_PPV_ARGS(&r)),
                 "d3d_check_direct: buffer");
        own.push_back(r);
        return r;
    };
    Buffer out[2] = {dx.create(W * H * 8), dx.create(W * H * 4)};
    std::string why;
    try {
        ID3D12Resource *colour = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, false), *albedo = tex(DXGI_FORMAT_R8G8B8A8_UNORM, false),
                       *target = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, true), *up = buf(512 * H * 2, D3D12_HEAP_TYPE_UPLOAD),
                       *rb = buf(256 * H, D3D12_HEAP_TYPE_READBACK);
        uint8_t* m = nullptr;
        up->Map(0, nullptr, reinterpret_cast<void**>(&m));
        for (UINT y = 0; y < H; ++y) {
            memcpy(m + y * 256, half.data() + y * W * 4, W * 8);
            memcpy(m + 256 * H + y * 256, bytes.data() + y * W * 4, W * 4);
        }
        up->Unmap(0, nullptr);
        dx.begin_own();
        ID3D12GraphicsCommandList* l = dx.list();
        auto put = [&](ID3D12Resource* t, DXGI_FORMAT f, UINT64 off) {
            D3D12_TEXTURE_COPY_LOCATION to{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}}, from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            from.PlacedFootprint = {off, {f, W, H, 1, 256}};
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        };
        put(colour, DXGI_FORMAT_R16G16B16A16_FLOAT, 0);
        put(albedo, DXGI_FORMAT_R8G8B8A8_UNORM, 256 * H);
        D3D12_RESOURCE_BARRIER b[3] = {};
        ID3D12Resource* rs[3] = {colour, albedo, target};
        for (int i = 0; i < 3; ++i) {
            b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b[i].Transition = {rs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST,
                               i < 2 ? kRead : D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        }
        l->ResourceBarrier(3, b);
        dx.srv(colour, G_COLOR, DXGI_FORMAT_R16G16B16A16_FLOAT);
        dx.srv(albedo, G_ALBEDO, DXGI_FORMAT_R8G8B8A8_UNORM);
        dx.uav(target, 16, DXGI_FORMAT_R16G16B16A16_FLOAT);
        IngestPC ip{{}, 1.0f, 0, {}, {}, I2{int32_t(W), int32_t(H)}, {}};
        ip.dst[G_COLOR] = out[0].addr, ip.dst[G_ALBEDO] = out[1].addr;
        ip.g[G_COLOR][0] = G_COLOR, ip.g[G_COLOR][2] = TF_RGBA16F | 0u << 8 | 8u << 16;
        ip.g[G_ALBEDO][0] = G_ALBEDO, ip.g[G_ALBEDO][2] = TF_RGBA8 | 1u << 8 | 8u << 16;
        dx.dispatch(c->dkern["d3d_ingest"], &ip, sizeof ip, 1, 1);
        dx.barrier();
        PackPC pk{out[0].addr, 0, I2{int32_t(W), int32_t(H)}, I2{int32_t(W), int32_t(H)}, 0, TF_RGBA16F | 256u};
        dx.dispatch(c->dkern["d3d_pack"], &pk, sizeof pk, 1, 1);
        dx.barrier();
        b[2].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b[2].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        l->ResourceBarrier(1, &b[2]);
        D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        to.PlacedFootprint = {0, {DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 256}};
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        dx.submit_own();
        std::vector<uint16_t> got_h(W * H * 4), got_t(W * H * 4);
        std::vector<uint8_t> got_b(W * H * 4);
        dx.download(out[0], got_h.data(), W * H * 8);
        dx.download(out[1], got_b.data(), W * H * 4);
        rb->Map(0, nullptr, reinterpret_cast<void**>(&m));
        for (UINT y = 0; y < H; ++y) memcpy(got_t.data() + y * W * 4, m + y * 256, W * 8);
        rb->Unmap(0, nullptr);
        if (got_h != half) why = "an rgba16f texel read through the view differs from its bits";
        else if (got_b != bytes) why = "an rgba8 texel read through the view does not pack back to its byte";
        else if (got_t != half) why = "an rgba16f store through the UAV changed the bits";
    } catch (const std::exception& e) {
        why = e.what();
    }
    for (auto& b : out) dx.destroy(b);
    for (auto* r : own) dx.destroy_raw(r);
    return why;
}

// The sampled-image table on known data: an rgba16f buffer seen as a linear image (alias_image / set_texture, slot
// 1), sampled at every texel centre by selftest_tex, must give its texels back. Empty when it does.
std::string d3d_check_sampler(Ctx* c, D3dDevice& dx) {
    constexpr uint32_t W = 64, H = 8;
    std::vector<uint16_t> half(W * H * 4), half2(W * H * 4), got(W * H * 4);
    for (size_t i = 0; i < half.size(); ++i) {
        uint16_t h = uint16_t(i * 2654435761u >> 9);
        half[i] = (h & 0x7c00) == 0x7c00 ? uint16_t(h & 0xbfff) : h;
    }
    for (uint32_t p = 0; p < W * H; ++p) {
        half2[4 * p + 0] = ((p % W) & 1u) ? 0x4200 : 0x3c00;   // 3.0 or 1.0
        half2[4 * p + 1] = 0x0000;
        half2[4 * p + 2] = 0x0000;
        half2[4 * p + 3] = 0x3c00;   // 1.0
    }
    Buffer src = dx.create(W * H * 8 + 65536), src2 = dx.create(W * H * 8 + 65536), dst = dx.create(W * H * 8);
    Image im, im2;
    std::string why;
    try {
        dx.upload(src, half.data(), W * H * 8);
        dx.upload(src2, half2.data(), W * H * 8);
        im = dx.alias_image(src, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, 8);
        im2 = dx.alias_image(src2, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, 8);
        if (!im.img || !im2.img) throw std::runtime_error("no linear image");
        VkSampler smp = dx.sampler(true, true);
        dx.set_texture(1, im, smp);
        dx.set_texture(2, im2, smp);
        struct { uint64_t dst; I2 size; uint32_t slot; } pc1{dst.addr, I2{int32_t(W), int32_t(H)}, 1},
                                                            pc2{dst.addr, I2{int32_t(W), int32_t(H)}, 2 | 0x100u};
        dx.begin_own();
        dx.dispatch(c->dkern["selftest_tex"], &pc1, sizeof pc1, W * H / 64);
        dx.barrier();
        dx.submit_own();
        dx.download(dst, got.data(), W * H * 8);
        if (got != half) why = "a texel sampled through the table differs from the buffer";
        if (why.empty()) {
            dx.begin_own();
            dx.dispatch(c->dkern["selftest_tex"], &pc2, sizeof pc2, W * H / 64);
            dx.barrier();
            dx.submit_own();
            dx.download(dst, got.data(), W * H * 8);
            for (uint32_t p = 0; p < W * H; ++p) {
                const uint16_t want_r = ((p % W) + 1u < W) ? 0x4000 : 0x4200;
                if (got[4 * p + 0] != want_r || got[4 * p + 3] != 0x3c00) {
                    why = "separated sampler linear midpoint mismatch";
                    break;
                }
            }
        }
    } catch (const std::exception& e) {
        why = e.what();
    }
    if (im.img) dx.destroy(im);
    if (im2.img) dx.destroy(im2);
    dx.destroy(src), dx.destroy(src2), dx.destroy(dst);
    return why;
}

// float -> R9G9B9E5_SHAREDEXP in plain double arithmetic (rgb9e5_of in onr_texel.glsl does it in integers): clamp to
// [0, 65408], shared exponent from the largest, mantissas rounded toward zero
uint32_t rgb9e5_ref(const float c[3]) {
    double v[3], mx = 0;
    for (int i = 0; i < 3; ++i) v[i] = c[i] > 0 ? std::min(double(c[i]), 65408.0) : 0.0, mx = std::max(mx, v[i]);
    int k = 0;
    std::frexp(mx, &k);   // mx = f * 2^k, f in [0.5, 1): floor(log2(mx)) = k - 1
    const int e = std::max(-16, mx > 0 ? k - 1 : -16) + 16;
    uint32_t r = uint32_t(e) << 27;
    for (int i = 0; i < 3; ++i) r |= uint32_t(std::floor(v[i] / std::ldexp(1.0, e - 24))) << (9 * i);
    return r;
}

// ONR_RR_E5_PROBE (measurement): the R9G9B9E5 encode of the pack kernel's buffer path against rgb9e5_ref and against
// the GPU's own typed UAV store of that format, on every fp16 value in each channel (ties, exponent carries, clamps)
std::string d3d_probe_e5(Ctx* c, D3dDevice& dx) {
    constexpr UINT W = 256, H = 256, N = W * H;
    std::vector<uint16_t> half(N * 4);
    for (uint32_t i = 0; i < N; ++i)
        half[4 * i] = uint16_t(i), half[4 * i + 1] = uint16_t(i * 40503u + 7), half[4 * i + 2] = uint16_t(i * 7919u + 12345u), half[4 * i + 3] = 0;
    auto h2f = [](uint16_t h) {
        uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
        float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), int(e) - 25);
        return s ? -v : v;
    };
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{DXGI_FORMAT_R9G9B9E5_SHAREDEXP};
    const bool uav = c->direct_ok && SUCCEEDED(c->d3d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) &&
                     (fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
    Buffer src = dx.create(N * 8), dst = dx.create(N * 4);
    ID3D12Resource *tex = nullptr, *rb = nullptr;
    std::vector<uint32_t> ours(N), hw(N);
    std::string out;
    try {
        dx.upload(src, half.data(), N * 8);
        if (uav) {
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT}, hr{D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, W, H, 1, 1, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, {1, 0},
                                   D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
            D3D12_RESOURCE_DESC bd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, N * 4, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
            check_hr(c->d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&tex)),
                     "d3d_probe_e5: texture");
            check_hr(c->d3d->CreateCommittedResource(&hr, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)),
                     "d3d_probe_e5: readback");
        }
        dx.begin_own();
        PackPC pk{src.addr, dst.addr, I2{int32_t(W), int32_t(H)}, I2{int32_t(W), int32_t(H)}, W * 4, TF_RGB9E5};
        dx.dispatch(c->dkern["pack"], &pk, sizeof pk, W / 16, H / 16);
        if (uav) {
            dx.uav(tex, 16, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
            pk.pitch = 0, pk.fmt = 256u;
            dx.dispatch(c->dkern["d3d_pack"], &pk, sizeof pk, W / 16, H / 16);
            dx.barrier();
            transition(dx.list(), tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            to.PlacedFootprint = {0, {DXGI_FORMAT_R9G9B9E5_SHAREDEXP, W, H, 1, W * 4}};
            dx.list()->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        }
        dx.barrier();
        dx.submit_own();
        dx.download(dst, ours.data(), N * 4);
        if (uav) {
            void* m = nullptr;
            rb->Map(0, nullptr, &m);
            memcpy(hw.data(), m, N * 4);
            rb->Unmap(0, nullptr);
        }
        uint32_t bad_ref = 0, bad_hw = 0, bad_hw_finite = 0;
        std::string first_ref, first_hw;
        for (uint32_t i = 0; i < N; ++i) {
            const float f[3] = {h2f(half[4 * i]), h2f(half[4 * i + 1]), h2f(half[4 * i + 2])};
            char b[160];
            snprintf(b, sizeof b, "(%g, %g, %g): ours %08x, reference %08x, GPU store %08x", f[0], f[1], f[2], ours[i], rgb9e5_ref(f), hw[i]);
            if (ours[i] != rgb9e5_ref(f) && !bad_ref++) first_ref = b;
            if (uav && ours[i] != hw[i]) {
                const bool finite = std::isfinite(f[0]) && std::isfinite(f[1]) && std::isfinite(f[2]);
                bad_hw_finite += finite;
                if (!bad_hw++ || (finite && bad_hw_finite == 1)) first_hw = b;
            }
        }
        char b[640];
        snprintf(b, sizeof b, "R9G9B9E5 probe, %u texels: pack vs reference %u differ%s%s; %s", N, bad_ref, bad_ref ? ", first " : "",
                 first_ref.c_str(),
                 uav ? ("pack vs the GPU's typed UAV store " + std::to_string(bad_hw) + " differ (" + std::to_string(bad_hw_finite) +
                        " with finite inputs)" + (bad_hw ? ", e.g. " + first_hw : std::string()))
                           .c_str()
                     : "no typed UAV store of R9G9B9E5 here (or the direct paths are off)");
        out = b;
    } catch (const std::exception& e) {
        out = std::string("R9G9B9E5 probe: ") + e.what();
    }
    dx.destroy(src), dx.destroy(dst);
    if (tex) dx.destroy_raw(tex);
    if (rb) dx.destroy_raw(rb);
    return out;
}

bool d3d_gone(const Ctx* c, const char* why) {
    return (c->d3d && FAILED(c->d3d->GetDeviceRemovedReason())) || (why && strstr(why, "did not finish") != nullptr);
}

void d3d_run_selftest(Ctx* c, D3dDevice& dx, std::string& direct) {
    load_named(c, c->dkern, dx, "d3d12", "utility", {"ingest", "pack", "selftest", "clear_range"});
    try {
        load_named(c, c->dkern, dx, "d3d12", "direct", {"d3d_ingest", "d3d_pack"});
    } catch (const std::exception& e) {
        if (c->aco) throw;
        direct = e.what();
    }
    Buffer out[2] = {dx.create(256 * 4), dx.create(256 * 4)}, args = dx.create(16);
    std::vector<uint32_t> got[2] = {std::vector<uint32_t>(256), std::vector<uint32_t>(256)};
    SelfTestPC p[2]{};
    const uint32_t groups[2] = {4, 3};
    try {
        const uint32_t a[4] = {groups[1], 1, 1, 0};
        dx.upload(args, a, 16);
        for (int t = 0; t < 2; ++t) {
            p[t].dst[0] = uint32_t(out[t].addr), p[t].dst[1] = uint32_t(out[t].addr >> 32), p[t].k = 3 + 7 * t, p[t].last = 0x5000000u + t;
            for (uint32_t i = 0; i < 57; ++i) p[t].mid[i] = 1000u * i + 11 * t;
        }
        dx.begin_own();
        dx.dispatch(c->dkern["selftest"], &p[0], sizeof p[0], groups[0]);
        dx.dispatch_indirect(c->dkern["selftest"], &p[1], sizeof p[1], args);
        dx.barrier();
        dx.submit_own();
        for (int t = 0; t < 2; ++t) dx.download(out[t], got[t].data(), 256 * 4);
    } catch (const std::exception& e) {
        for (auto& b : out) dx.destroy(b);
        dx.destroy(args);
        throw std::runtime_error(format_pipeline_error(c, "d3d12", "selftest", "selftest", exception_what(e)));
    } catch (...) {
        for (auto& b : out) dx.destroy(b);
        dx.destroy(args);
        throw;
    }
    for (auto& b : out) dx.destroy(b);
    dx.destroy(args);
    for (int t = 0; t < 2; ++t)
        for (uint32_t i = 0; i < groups[t] * 64; ++i) {
            const uint32_t want = p[t].k * i + p[t].mid[i % 57] + p[t].last + groups[t] * 65536u;
            if (got[t][i] != want) {
                char b[160];
                snprintf(b, sizeof b, "self-test: %s dispatch, element %u is %08x, %08x expected", t ? "indirect" : "direct", i, got[t][i], want);
                throw std::runtime_error(format_pipeline_error(c, "d3d12", "selftest", "selftest", b));
            }
        }
}

// The D3D12 device on the game's device, ingest / pack / selftest built through it and the self-test run on its own
// queue: a direct dispatch and an indirect one of selftest.comp, every value checked. Throws why it is not usable.
void d3d_setup(Ctx* c) {
    auto t0 = std::chrono::steady_clock::now();
    auto dx = std::make_unique<D3dDevice>();
    std::string err;
    if (!dx->init(c->d3d, &c->dev, c->cache_dir, err)) throw std::runtime_error(err);
    dx->set_compiler(c->aco, c->aco_strict);
    dx->set_compiler_log([](const std::string& line) { g_log("%s", line.c_str()); });
    dx->set_stamps(g_stamps);
    struct Unload {   // the kernels go with the device when the check fails
        Ctx* c; D3dDevice* d;
        ~Unload() { if (d) c->dkern.unload(*d); }
    } unload{c, dx.get()};
    // Chain PSOs with our root signature when the self-test passes that way; fall back to plain ELF PSOs otherwise.
    dx->set_rs_pso(!getenv("ONR_ELF_ONLY"));
    std::string plain = dx->rs_pso() ? "" : "ONR_ELF_ONLY", direct;
    SelfTestMark mark(dx->cache_dir(), c->d3d);
    if (mark.left) {
        g_log("to try the D3D12 self-test again delete %s", utf8(mark.run.wstring()).c_str());
        throw std::runtime_error("the D3D12 self-test never ended on this driver");
    }
    for (;;) try {
        direct.clear();
        d3d_run_selftest(c, *dx, direct);
        break;
    } catch (const std::exception& e) {
        mark.stuck = d3d_gone(c, e.what()) || dx->stuck();
        if (mark.stuck || !dx->rs_pso()) throw;
        plain = e.what();
        c->dkern.unload(*dx);
        dx->set_rs_pso(false);
    }
    g_log("D3D12 backend: self-test passed (root constants, spill table, workgroup count, indirect dispatch); %u ELFs from the cache, "
          "%u built, in %.0f ms%s",
          dx->cache_hits(), dx->cache_misses(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
          plain.empty() ? "" : ("; PSOs without root signature (" + plain + ")").c_str());
    if (const char* e = getenv("ONR_RR_DIRECT"); e && !strcmp(e, "0")) direct = "turned off (ONR_RR_DIRECT=0)";   // measurements
    std::string why = !direct.empty() ? direct : !dx->views() ? std::string("the D3D12 descriptor size is not 32 bytes") : d3d_check_direct(c, *dx);
    if (dx->stuck()) {
        mark.stuck = true;
        throw std::runtime_error(format_pipeline_error(c, "d3d12", "direct", "d3d_ingest", why.empty() ? "own D3D12 queue timed out" : why));
    }
    c->direct_ok = why.empty();
    if (c->direct_ok) g_log("D3D12 backend: the guides are read from the game's textures and the output written in place (check passed)");
    else g_log("D3D12 backend: guides copied, output copied (%s)", why.c_str());
    if (getenv("ONR_RR_E5_PROBE")) {
        const std::string e5 = d3d_probe_e5(c, *dx);
        g_log("D3D12 backend: %s", e5.c_str());   // measurements
        if (dx->stuck()) {
            mark.stuck = true;
            throw std::runtime_error(format_pipeline_error(c, "d3d12", "probe", "d3d_pack", e5));
        }
    }
    why.clear();
    if (const char* e = getenv("ONR_RR_NO_SAMPLER")) why = "turned off (ONR_RR_NO_SAMPLER)";   // measurements
    else if (dx->init_sampler(why)) {
        try {
            load_named(c, c->dkern, *dx, "d3d12", "sampler", {"selftest_tex"});
            why = d3d_check_sampler(c, *dx);
        } catch (const std::exception& e) {
            if (c->aco) throw;
            why = e.what();
        }
        if (dx->stuck()) {
            mark.stuck = true;
            throw std::runtime_error(format_pipeline_error(c, "d3d12", "sampler", "selftest_tex", why.empty() ? "own D3D12 queue timed out" : why));
        }
    }
    if (!why.empty()) dx->sampler_off();
    c->sampler_ok = dx->sampler_ready();
    c->last_fallback_sampler = c->sampler_ok ? std::string{} : why;
    if (c->sampler_ok) g_log("D3D12 backend: the post samples its history through the sampler, as on Vulkan (check passed)");
    else g_log("D3D12 backend: the post blends its history by hand (%s)", why.c_str());
    unload.d = nullptr;
    mark.passed = true;
    c->dx = std::move(dx);
}

// a D3D12 recording's times once its slot retired: the network's span and the parts around it
void d3d_harvest(Ctx* c) {
    const double ms = 1000.0 / double(c->dx->timestamp_frequency());
    for (uint32_t slot = 0; slot < D3dDevice::kSlots; ++slot) {
        const uint32_t n = c->dq[slot];
        if (n < 2) continue;
        std::vector<uint64_t> ts(n);
        if (!c->dx->read_stamps(slot, ts)) continue;
        c->dq[slot] = 0;
        const bool hop = std::exchange(c->dqhop[slot], false);
        add_gaps(c, ts, ms);
        const float span = float(double(ts.back() - ts.front()) * ms);
        if (hop) {
            c->dhop_ms = span;
            continue;
        }
        const uint32_t a = c->dqnet[slot][0], b = c->dqnet[slot][1];
        float part[3] = {};
        const bool has_parts = b > a && b <= n;
        if (has_parts) {
            part[0] = float(double(ts[a] - ts.front()) * ms);
            part[1] = float(double(ts[b - 1] - ts[a]) * ms);
            part[2] = float(double(ts.back() - ts[b - 1]) * ms);
        }
        record_gpu_sample(c, span + std::exchange(c->dhop_ms, 0.0f), part, has_parts);
    }
}

// a D3D12 buffer of at least n bytes, kept for larger frames
void d3d_ensure(Ctx* c, Buffer& b, UINT64 n) {
    if (b.addr && b.size >= n) return;
    if (b.addr) c->dx->destroy(b);
    b = c->dx->create(n);
}

// The typed SRV format d3d_ingest / direct guides read a guide through, or UNKNOWN when a resource must be copied
// (e.g. non-typeless D16/D24 depth formats that D3D12 forbids SRVs on). Hardware SHADER_LOAD support is also checked
// in d3d_plan_direct().
DXGI_FORMAT direct_view(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R11G11B10_FLOAT: return DXGI_FORMAT_R11G11B10_FLOAT;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: case DXGI_FORMAT_B8G8R8X8_UNORM: return DXGI_FORMAT_B8G8R8X8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return DXGI_FORMAT_R16G16B16A16_UNORM;
    case DXGI_FORMAT_R8G8B8A8_SNORM: return DXGI_FORMAT_R8G8B8A8_SNORM;
    case DXGI_FORMAT_R16G16B16A16_SNORM: return DXGI_FORMAT_R16G16B16A16_SNORM;
    case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R8G8_TYPELESS: case DXGI_FORMAT_R8G8_UNORM: return DXGI_FORMAT_R8G8_UNORM;
    case DXGI_FORMAT_R16G16_UNORM: return DXGI_FORMAT_R16G16_UNORM;
    case DXGI_FORMAT_R16G16_SNORM: return DXGI_FORMAT_R16G16_SNORM;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: return DXGI_FORMAT_R16_FLOAT;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: return DXGI_FORMAT_R8_UNORM;
    case DXGI_FORMAT_R16_UNORM: return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

// The guides d3d_ingest reads from the game's textures (a view each in the bound recording's table, at the guide's
// slot), moved into a readable state; back: the moves to undo after the frame. A texture any guide must copy is
// copied for all of them.
void d3d_plan_direct(Ctx* c, Job& j, std::vector<D3D12_RESOURCE_BARRIER>& back,
                     std::vector<D3D12_RESOURCE_BARRIER>* deferred_to = nullptr) {
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    DXGI_FORMAT view[G_COUNT] = {};
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || i >= 16) continue;   // views 0..15 only
        D3D12_RESOURCE_DESC rd = static_cast<ID3D12Resource*>(tex[i]->resource)->GetDesc();
        if (rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && rd.SampleDesc.Count == 1 &&
            !(rd.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) {
            const DXGI_FORMAT vf = direct_view(rd.Format);
            if (vf != DXGI_FORMAT_UNKNOWN && c->dx->format_supports_shader_load(uint32_t(vf)))
                view[i] = vf;
        }
    }
    for (int i = 0; i < G_COUNT; ++i)
        for (int k = 0; k < G_COUNT; ++k)
            if (j.in[i].present && j.in[k].present && tex[i]->resource == tex[k]->resource && !view[k]) view[i] = DXGI_FORMAT_UNKNOWN;
    std::vector<D3D12_RESOURCE_BARRIER> to;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!view[i]) continue;
        auto* r = static_cast<ID3D12Resource*>(tex[i]->resource);
        j.in[i].direct = true;
        c->dx->srv(r, uint32_t(i), uint32_t(view[i]));
        const auto st = D3D12_RESOURCE_STATES(tex[i]->state);
        if (st & kRead) continue;
        bool seen = false;
        for (auto& b : to) seen |= b.Transition.pResource == r;
        if (seen) continue;
        D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, kRead};
        to.push_back(b);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        back.push_back(b);
    }
    if (deferred_to) {
        deferred_to->insert(deferred_to->end(), to.begin(), to.end());
    } else if (!to.empty()) {
        c->dx->list()->ResourceBarrier(UINT(to.size()), to.data());
    } else {
        c->dx->barrier();
    }
}

// the job's guides that are not read directly, copied into dinput (one barrier each way), on the bound list
void d3d_copy_inputs(Ctx* c, Job& j) {
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    D3dDevice::TexCopy cp[G_COUNT];
    uint32_t n = 0;
    uint64_t compact_off = 0;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || j.in[i].direct) continue;
        j.in[i].offset = compact_off;
        cp[n++] = {static_cast<ID3D12Resource*>(tex[i]->resource), tex[i]->state, compact_off, j.in[i].pitch, 0, 0};
        compact_off = (compact_off + uint64_t(j.in[i].pitch) * j.in[i].rows + 511) & ~uint64_t(511);
    }
    if (n) {
        d3d_ensure(c, c->dinput, compact_off);
        for (int i = 0; i < G_COUNT; ++i) {
            if (j.in[i].present && !j.in[i].direct && j.in[i].padded)
                c->dx->fill(c->dinput, j.in[i].offset, uint64_t(j.in[i].pitch) * j.in[i].rows, 0);
        }
        c->dx->copy_textures_to_buffer(cp, n, c->dinput);
    }
}

// d3d_downsample / d3d_pack straight into the output: any linear colour texture that takes a typed UAV store
// (sRGB stays on the software pack path because hardware UAV stores do not encode it; R9G9B9E5 is enabled when the
// device reports TYPED_UNORDERED_ACCESS_VIEW | UAV_TYPED_STORE); r set up, the texture moved into UNORDERED_ACCESS
// (back: the move to undo). False: the rows go through doutput and a copy.
DXGI_FORMAT direct_uav_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R11G11B10_FLOAT: return DXGI_FORMAT_R11G11B10_FLOAT;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return DXGI_FORMAT_R16G16B16A16_UNORM;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

bool d3d_direct_output(Ctx* c, const Job& j, Rec& r, std::vector<D3D12_RESOURCE_BARRIER>& back,
                       bool check_input_alias = true,
                       std::vector<D3D12_RESOURCE_BARRIER>* deferred_to = nullptr) {
    auto* out = static_cast<ID3D12Resource*>(j.f.output.resource);
    D3D12_RESOURCE_DESC od = out->GetDesc();
    const DXGI_FORMAT uav_fmt = direct_uav_format(od.Format);
    if (!c->direct_ok || uav_fmt == DXGI_FORMAT_UNKNOWN || !(od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
        od.SampleDesc.Count != 1 || j.f.output.x > 65535 || j.f.output.y > 65535)
        return false;
    if (check_input_alias) {
        const OnrRrTexture* tex[G_COUNT];
        frame_textures(j.f, tex);
        for (int i = 0; i < G_COUNT; ++i)
            if (j.in[i].present && j.in[i].direct && tex[i]->resource == out) return false;
    }
    if (!c->dx->format_supports_typed_uav_store(uint32_t(uav_fmt)))
        return false;
    c->dx->uav(out, 16, uav_fmt);
    r.out_fmt = uint32_t(j.out_tf) | 256u, r.out_pitch = j.f.output.x | j.f.output.y << 16;
    const auto st = D3D12_RESOURCE_STATES(j.f.output.state);
    if (st != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = {out, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        if (deferred_to) deferred_to->push_back(b);
        else c->dx->list()->ResourceBarrier(1, &b);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        back.push_back(b);
    }
    return true;
}

void d3d_copy_output(Ctx* c, const Job& j) {
    c->dx->copy_buffer_to_texture(c->doutput, j.out_pitch, static_cast<ID3D12Resource*>(j.f.output.resource), j.f.output.state, j.f.output.x,
                                  j.f.output.y, UINT(c->out_size.x), UINT(c->out_size.y));
}

int32_t GetBackend(void* ctx, uint32_t* backend) {
    if (!ctx || !backend) return fail(ONR_RR_INVALID_ARGUMENT, "GetBackend: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    *backend = c->vk_host ? ONR_RR_BACKEND_VULKAN_HOST : c->use_d3d ? ONR_RR_BACKEND_D3D12 : ONR_RR_BACKEND_VULKAN;
    return ONR_RR_OK;
}

int32_t record_d3d12_frame(void* ctx, const OnrRrFrame* f, void* list, uint32_t edit, OnrRrDenoisedImage* image, void** job,
                           bool& host_bound, bool trace) {
    host_bound = false;
    if (!ctx || !f || !list || !job || f->size < ONR_RR_FRAME_SIZE_V1 || !f->color.resource || !f->output.resource ||
        (image && image->size < sizeof(OnrRrDenoisedImage)))
        return fail(ONR_RR_INVALID_ARGUMENT, "Record: missing arguments");
    *job = nullptr;
    if (image) image->buffer = nullptr;
    auto* c = static_cast<Ctx*>(ctx);
    auto* cl = static_cast<ID3D12GraphicsCommandList*>(list);
    sweep_retired();
    std::lock_guard l(c->m);
    if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
    if (!c->use_d3d) return fail(ONR_RR_UNSUPPORTED, c->vk_host ? "Record: the Vulkan host backend runs, use RecordVk" : "Record: the Vulkan backend runs");
    D3dDevice& d = *c->dx;
    std::unique_ptr<Job> j;
    try {
        UINT64 in_bytes = 0, out_bytes = 0;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[G_COUNT]{};
        if (int32_t rc = plan_job(c, f, j, fp, in_bytes, out_bytes)) return rc;
        stats_read(c, j->seq);
        stats_record(c, *j, cl);
        I2 render{int32_t(j->f.render_width), int32_t(j->f.render_height)};
        // as PrepareDenoised: no hop on the frame that finds the network ready
        const bool was_ready = c->state == ONR_RR_STATE_READY;
        // our buffers outlive the lists that use them by D3dDevice's deferred release, so nothing waits here
        if (trace) {
            g_log("[d3d12 diag] frame %llu list=%p prepare_network built=%d engine_ready=%d",
                  static_cast<unsigned long long>(j->seq), static_cast<void*>(cl), int(c->built.load()), int(c->engine_ready));
            g_log.flush();
        }
        const bool has_non_sss_opt_attr = j->in[G_RESP].present || j->in[G_CBT].present || j->in[G_DOF].present;
        const bool has_sss = j->in[G_SSS].present;
        const DfnEdit planned_edit = (was_ready && image && (edit == ONR_RR_EDIT_LOOP || edit == ONR_RR_EDIT_DISPLAY))
                                         ? (edit == ONR_RR_EDIT_LOOP ? DfnEdit::loop : DfnEdit::display)
                                         : DfnEdit::none;
        if (c->engine_ready && c->engine.display_history() && planned_edit != DfnEdit::display) c->engine.drop_display_history();
        const bool network = prepare_network(c, d, render, [] {}, has_non_sss_opt_attr, planned_edit, is_tight_rgba16f_output(c, *j), has_sss);
#ifdef ONR_RR_STATIC
        trace = trace || (network && !was_ready && openrr::pe::d3d12_diagnostics_enabled());
#endif
        // dinput and doutput are allocated on demand below only when a texture is not read/written directly.
        (void)out_bytes;
        const bool hop = network && was_ready && image && (edit == ONR_RR_EDIT_LOOP || edit == ONR_RR_EDIT_DISPLAY);
        if (hop) {
            j->edit = edit;
            j->image_half = image->format == DXGI_FORMAT_R16G16B16A16_FLOAT;
            j->image_pitch = (j->f.render_width * (j->image_half ? 8 : 16) + 255) & ~255u;
            d3d_ensure(c, c->dimage, UINT64(j->image_pitch) * j->f.render_height);
        }
        if (network && c->engine.display_history() && !(hop && edit == ONR_RR_EDIT_DISPLAY)) c->engine.drop_display_history();
        if (network && (hop ? edit : uint32_t(ONR_RR_EDIT_OFF)) != c->logged_edit) {
            c->logged_edit = hop ? edit : uint32_t(ONR_RR_EDIT_OFF);
            g_log("denoised image hop: %s", c->logged_edit == ONR_RR_EDIT_LOOP ? "loop" : c->logged_edit == ONR_RR_EDIT_DISPLAY ? "display" : "off");
        }

        const uint32_t hint = uint32_t(c->drecords++ % D3dDevice::kGameSlots);
        d3d_harvest(c);
        if (!d.bind(cl, hint)) {
            static std::atomic<bool> said_full{false};
            if (!said_full.exchange(true, std::memory_order_relaxed))
                g_log("Record: all D3D12 recording slots (63 primary + 64 overflow) are in flight; skipping this frame (output not written)");
            lose_reset(c, *j);
            return ONR_RR_BUSY;
        }
        host_bound = true;
        apply_lost_reset(c, *j);
        const uint32_t slot = d.bound_slot();
        const bool overflow = d.using_overflow();
        uint32_t dummy_qnet[2] = {};
        Rec r{d, c->dkern, c->dinput.addr, c->doutput.addr, c->dimage.addr, overflow ? dummy_qnet : c->dqnet[slot]};
        if (trace) r.diagnostic_list = cl;
        std::vector<D3D12_RESOURCE_BARRIER> back;
        try {
            rr_marker(r.diagnostic_list, L"OpenRR: input texture preparation");
            d.stamp();
            std::vector<D3D12_RESOURCE_BARRIER> entry_bars;
            bool need_entry_uav = false;
            if (c->direct_ok) {
                r.ingest = "d3d_ingest", r.pack = "d3d_pack";
                d3d_plan_direct(c, *j, back, &entry_bars);
                need_entry_uav = entry_bars.empty();
            }
            bool need_copy_inputs = false;
            for (int i = 0; i < G_COUNT; ++i) {
                if (j->in[i].present && !j->in[i].direct) {
                    need_copy_inputs = true;
                    break;
                }
            }
            bool direct_out = false;
            if (need_copy_inputs) {
                if (!entry_bars.empty()) {
                    d.list()->ResourceBarrier(UINT(entry_bars.size()), entry_bars.data());
                    entry_bars.clear();
                } else if (need_entry_uav) {
                    d.barrier();
                    need_entry_uav = false;
                }
                d3d_copy_inputs(c, *j);
                r.input = c->dinput.addr;
                direct_out = !hop && d3d_direct_output(c, *j, r, back);
            } else {
                r.input = c->dinput.addr;
                direct_out = !hop && d3d_direct_output(c, *j, r, back, /*check_input_alias=*/true, &entry_bars);
                if (need_entry_uav) {
                    if (entry_bars.empty()) {
                        d.barrier();
                    } else {
                        D3D12_RESOURCE_BARRIER u{};
                        u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                        u.UAV.pResource = nullptr;
                        entry_bars.push_back(u);
                        d.list()->ResourceBarrier(UINT(entry_bars.size()), entry_bars.data());
                    }
                } else if (!entry_bars.empty()) {
                    d.list()->ResourceBarrier(UINT(entry_bars.size()), entry_bars.data());
                }
            }
            if (!direct_out && !hop) {
                d3d_ensure(c, c->doutput, out_bytes);
                r.output = c->doutput.addr;
            }
            if (network && !hop) {
                char trace_path[32768]{};
                if (GetEnvironmentVariableA("ONR_RR_TRACE_PATH",trace_path,sizeof trace_path)) {
                    if (!c->trace.path.empty()) throw std::runtime_error("runtime trace: previous frame not consumed after fence");
                    c->trace.path = onr::u8_to_path(trace_path);
                    c->trace.begin(d, c->engine);
                    for(auto b:c->guides)if(b.res)c->trace.roots.push_back(b);
                    if(c->dinput.res)c->trace.roots.push_back(c->dinput);
                    auto& m=c->trace.meta;const auto ef=engine_frame(c,*j);
                    m<<"frame engine="<<EngineRuntimeTraceAccess::phase(c->engine)<<" phase8="<<(EngineRuntimeTraceAccess::phase(c->engine)%8)
                     <<" runtime="<<c->frames<<" seq="<<j->seq<<" fresh="<<EngineRuntimeTraceAccess::fresh(c->engine)
                     <<" reset="<<(ef.reset || c->pending_reset)<<" lite="<<c->engine.lite_active()<<" render="<<render.x<<","<<render.y
                     <<" jitter="<<ef.jitter[0]<<","<<ef.jitter[1]<<" motion-scale="<<ef.mv_scale[0]<<","<<ef.mv_scale[1]
                     <<" depth-sign="<<ef.depth_sign<<"\nview-to-clip=";
                    m.precision(9);for(auto v:ef.view_to_clip)m<<v<<',';m<<"\nworld-to-view=";for(auto v:ef.world_to_view)m<<v<<',';m<<'\n';
                    const OnrRrTexture* textures[G_COUNT];frame_textures(j->f,textures);
                    for(int s=0;s<G_COUNT;++s) {
                        const auto& cp=j->in[s];
                        m<<"guide "<<s<<" present="<<cp.present<<" direct="<<cp.direct<<" format="<<cp.tf<<" pitch="<<cp.pitch
                         <<" origin="<<cp.x<<","<<cp.y<<" copied-offset="<<cp.offset<<" buffer="<<c->guides[s].addr
                         <<" resource="<<textures[s]->resource<<" texture-size="<<cp.tw<<","<<cp.th<<" view-format="<<cp.fmt<<'\n';
                        if(cp.present && cp.direct)c->trace.texture(d,"input-guide-"+std::to_string(s),
                            static_cast<ID3D12Resource*>(textures[s]->resource),
                            (textures[s]->state&kRead)?textures[s]->state:uint32_t(kRead),cp.x,cp.y,render.x,render.y);
                    }
                    if(c->dinput.addr)c->trace.snapshot(d,"input-copied-textures",c->dinput);
                }
            }
            if (trace) {
                g_log("[d3d12 diag] frame %llu list=%p network=%d slot=%u overflow=%d ingest=%s pack=%s color=%s output=%s",
                      static_cast<unsigned long long>(j->seq), static_cast<void*>(cl), int(network), slot, int(overflow),
                      r.ingest, r.pack, j->in[G_COLOR].direct ? "view" : "copy",
                      hop ? "deferred" : direct_out ? "view" : "copy");
                g_log.flush();
            }
            record_frame(c, r, *j, network, hop);
            D3dRuntimeTraceAccess::hook(d) = {};
            if(!c->trace.path.empty() && direct_out)c->trace.texture(d,"output",static_cast<ID3D12Resource*>(j->f.output.resource),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,j->f.output.x,j->f.output.y,c->out_size.x,c->out_size.y);
            if (!hop) {
                if (direct_out) {
                    d.barrier();
                    d.stamp();
                    if (!back.empty()) cl->ResourceBarrier(UINT(back.size()), back.data());
                } else {
                    if (!back.empty()) cl->ResourceBarrier(UINT(back.size()), back.data());
                    rr_marker(r.diagnostic_list, L"OpenRR: copy output texture");
                    d3d_copy_output(c, *j);
                    d.stamp();
                }
            } else {
                d.stamp();
                if (!back.empty()) cl->ResourceBarrier(UINT(back.size()), back.data());
            }
            rr_marker(r.diagnostic_list, L"OpenRR: recording complete");
        } catch (...) {
            D3dRuntimeTraceAccess::hook(d) = {};
            if (!overflow) c->dq[slot] = 0;
            d.unbind();
            throw;
        }
        // a hop's first half is timed here and added to its RecordPost's
        if (!overflow) {
            c->dq[slot] = d.queries();
            c->dqhop[slot] = hop;
        }
        if (g_stamps && !hop && !overflow && network) c->stamp_names = d.stamp_names;
        d.unbind();
        if (network) log_frame(c, render);
        if (!hop) return ONR_RR_OK;
        j->d3d = true;
        j->post_pending = true;
        image->buffer = c->dimage.res;
        image->format = j->image_half ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
        image->width = j->f.render_width, image->height = j->f.render_height;
        image->row_pitch = j->image_pitch;
        Job* p = j.get();
        c->jobs[p] = std::move(j);
        while (c->jobs.size() > 64) {
            auto oldest = c->jobs.begin();
            for (auto it = c->jobs.begin(); it != c->jobs.end(); ++it)
                if (it->second->seq < oldest->second->seq) oldest = it;
            lose_reset(c, *oldest->second);
            c->jobs.erase(oldest);
        }
        *job = p;
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        if (j) lose_reset(c, *j);
        const std::string what = exception_what(e);
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + what);
        }
        return fail(ONR_RR_FAILED, what);
    }
}

int32_t Record(void* ctx, const OnrRrFrame* f, void* list, uint32_t edit, OnrRrDenoisedImage* image, void** job) {
    bool host_bound;
    return record_d3d12_frame(ctx, f, list, edit, image, job, host_bound, false);
}

int32_t RecordPost(void* ctx, void* job, void* list, uint32_t format) {
    if (!ctx || !job || !list) return fail(ONR_RR_INVALID_ARGUMENT, "RecordPost: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end() || !it->second->d3d || !it->second->post_pending) return fail(ONR_RR_INVALID_ARGUMENT, "RecordPost: unknown job");
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    D3dDevice& d = *c->dx;
    int32_t rc = ONR_RR_OK;
    try {
        Tf tf = format ? tf_of(DXGI_FORMAT(format)) : TF_NONE;
        if (format && (tf == TF_NONE || tf_bytes(tf) > 16)) {
            static bool said = false;
            if (!std::exchange(said, true)) g_log("RecordPost: edit format %u is not read; the network's image is used", format);
            tf = TF_NONE;
        }
        const uint32_t hint = uint32_t(c->drecords++ % D3dDevice::kGameSlots);
        d3d_harvest(c);
        if (!d.bind(static_cast<ID3D12GraphicsCommandList*>(list), hint)) {
            static std::atomic<bool> said_post_full{false};
            if (!said_post_full.exchange(true, std::memory_order_relaxed))
                g_log("RecordPost: all D3D12 recording slots are in flight; skipping this frame (output not written)");
            lose_reset(c, j);
            c->jobs.erase(it);
            return ONR_RR_BUSY;
        }
        const uint32_t slot = d.bound_slot();
        const bool overflow = d.using_overflow();
        uint32_t dummy_qnet[2] = {};
        Rec r{d, c->dkern, c->dinput.addr, c->doutput.addr, c->dimage.addr, overflow ? dummy_qnet : c->dqnet[slot]};
        std::vector<D3D12_RESOURCE_BARRIER> back;
        try {
            d.stamp();
            if (c->direct_ok) r.pack = "d3d_pack";
            const bool direct_out = d3d_direct_output(c, j, r, back, /*check_input_alias=*/false);
            if (!direct_out) {
                d3d_ensure(c, c->doutput, j.out_bytes);
                r.output = c->doutput.addr;
            }
            record_post(c, r, j, tf);
            if (direct_out) d.barrier();
            else d3d_copy_output(c, j);
            d.stamp();
            if (!back.empty()) d.list()->ResourceBarrier(UINT(back.size()), back.data());
        } catch (...) {
            if (!overflow) c->dq[slot] = 0;
            d.unbind();
            throw;
        }
        if (!overflow) c->dq[slot] = d.queries();
        d.unbind();
    } catch (const std::exception& e) {
        lose_reset(c, j);
        const std::string what = exception_what(e);
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + what);
        }
        rc = fail(ONR_RR_FAILED, what);
    }
    c->jobs.erase(it);
    return rc;
}

int32_t PrepareDenoised(void* ctx, void* job, uint32_t edit, OnrRrDenoisedImage* image) {
    if (!ctx || !job || !image || image->size < sizeof(OnrRrDenoisedImage))
        return fail(ONR_RR_INVALID_ARGUMENT, "PrepareDenoised: missing arguments");
    image->buffer = nullptr;
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end()) return fail(ONR_RR_INVALID_ARGUMENT, "PrepareDenoised: unknown job");
    Job& j = *it->second;
    j.edit = ONR_RR_EDIT_OFF;
    if ((edit != ONR_RR_EDIT_LOOP && edit != ONR_RR_EDIT_DISPLAY) || c->state != ONR_RR_STATE_READY) return ONR_RR_OK;
    try {
        // rgba32f (rgba16f when asked for) rows in a buffer shared like the input and output, kept for larger frames
        j.image_half = image->format == DXGI_FORMAT_R16G16B16A16_FLOAT;
        j.image_pitch = (j.f.render_width * (j.image_half ? 8 : 16) + 255) & ~255u;
        const UINT64 bytes = UINT64(j.image_pitch) * j.f.render_height;
        if (!c->image || c->image->size < bytes) {
            if (c->image) c->retired.push_back(c->image);
            c->image = std::make_shared<SharedBuffer>();
            c->image->create_d3d(c->d3d, bytes);
            g_log("denoised image buffer: %llu MB", (unsigned long long)(c->image->size >> 20));
        }
    } catch (const std::exception& e) {
        const std::string what = exception_what(e);
        g_log("PrepareDenoised: %s", what.c_str());
        return fail(ONR_RR_FAILED, what);
    }
    j.image = c->image;
    j.edit = edit;
    image->buffer = j.image->res;
    image->format = j.image_half ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
    image->width = j.f.render_width, image->height = j.f.render_height;
    image->row_pitch = j.image_pitch;
    return ONR_RR_OK;
}

int32_t EnqueueNetwork(void* ctx, void* job, void* queue, uint32_t* exported) {
    if (!ctx || !job || !queue) return fail(ONR_RR_INVALID_ARGUMENT, "Enqueue: missing arguments");
    if (exported) *exported = 0;
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end()) return fail(ONR_RR_INVALID_ARGUMENT, "Enqueue: unknown job");
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    if (j.enqueued || j.post_pending) return ONR_RR_OK;
    int32_t rc;
    try {
        rc = enqueue(c, j, static_cast<ID3D12CommandQueue*>(queue), exported);
        j.enqueued = !j.post_pending;
    } catch (const std::exception& e) {
        lose_reset(c, j);
        const std::string what = exception_what(e);
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + what);
        }
        rc = fail(ONR_RR_FAILED, what);
        j.post_pending = false;
        if (exported) *exported = 0;
    }
    if (j.enqueued && j.output_recorded) c->jobs.erase(it);
    return rc;
}

int32_t Enqueue(void* ctx, void* job, void* queue) { return EnqueueNetwork(ctx, job, queue, nullptr); }

int32_t EnqueuePost(void* ctx, void* job, void* queue, uint32_t format) {
    if (!ctx || !job || !queue) return fail(ONR_RR_INVALID_ARGUMENT, "EnqueuePost: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    // a job EnqueueNetwork ran whole is gone once its output was recorded
    if (it == c->jobs.end()) return ONR_RR_OK;
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    if (!j.post_pending) return ONR_RR_OK;
    j.post_pending = false;
    int32_t rc = ONR_RR_OK;
    try {
        Tf tf = format ? tf_of(DXGI_FORMAT(format)) : TF_NONE;
        if (format && (tf == TF_NONE || tf_bytes(tf) > 16)) {
            static bool said = false;
            if (!std::exchange(said, true)) g_log("EnqueuePost: edit format %u is not read; the network's image is used", format);
            tf = TF_NONE;
        }
        const int s = int(j.seq % kSlots);
        Rec r{c->dev, c->kern, j.input->addr, j.output->addr, j.image->addr, c->qnet[s + kSlots]};
        record_submit(c, s + kSlots, true, [&] { record_post(c, r, j, tf); });
        c->hop_of[s] = c->hop_of[s + kSlots] = ++c->hops;
        submit(c, int(j.seq % kSlots) + kSlots, static_cast<ID3D12CommandQueue*>(queue));
        j.enqueued = true;
    } catch (const std::exception& e) {
        lose_reset(c, j);
        const std::string what = exception_what(e);
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + what);
        }
        rc = fail(ONR_RR_FAILED, what);
    }
    if (j.output_recorded) c->jobs.erase(it);
    return rc;
}

int32_t RecordOutput(void* ctx, void* job, void* list) {
    if (!ctx || !job || !list) return fail(ONR_RR_INVALID_ARGUMENT, "RecordOutput: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end()) return fail(ONR_RR_INVALID_ARGUMENT, "RecordOutput: unknown job");
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    auto* cl = static_cast<ID3D12GraphicsCommandList*>(list);
    auto* out = static_cast<ID3D12Resource*>(j.f.output.resource);
    auto st = D3D12_RESOURCE_STATES(j.f.output.state);
    D3D12_RESOURCE_DESC od = out->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    fp.Footprint = {od.Format, UINT(c->out_size.x), UINT(c->out_size.y), 1, j.out_pitch};
    transition(cl, j.output->res, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(cl, out, st, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION src{j.output->res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    src.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION dst{out, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    dst.SubresourceIndex = 0;
    D3D12_BOX box{0, 0, 0, UINT(c->out_size.x), UINT(c->out_size.y), 1};
    cl->CopyTextureRegion(&dst, j.f.output.x, j.f.output.y, 0, &src, &box);
    transition(cl, out, D3D12_RESOURCE_STATE_COPY_DEST, st);
    transition(cl, j.output->res, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    j.output_recorded = true;
    if (j.enqueued) c->jobs.erase(it);
    return ONR_RR_OK;
}

// ------------------------------------------------------------------------------------------------ Vulkan host backend

// a slot's timestamps once its command buffer actually executed on the GPU; nothing if reset/discarded without submit
void vk_harvest(Ctx* c, bool preswept = false) {
    if (!preswept) c->dev.sweep_retired();
    const double ms = c->dev.timestamp_period_ns() * 1e-6;
    for (uint32_t slot = 0; slot < Ctx::kHostSlots; ++slot) {
        const uint32_t n = c->hq[slot];
        if (n < 2 || !c->hqp[slot] || !c->dev.pool_retired_cached(c->hqp[slot])) continue;
        c->hq[slot] = 0;
        const uint64_t expect = std::exchange(c->hq_expect[slot], 0);
        if (!expect || !c->vhq_seq_map || c->vhq_seq_map[slot] != expect) continue;
        std::vector<uint64_t> raw(size_t(n) * 2);
        if (vkGetQueryPoolResults(c->dev.vk(), c->hqp[slot], 0, n, raw.size() * 8, raw.data(), 16,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS)
            continue;
        std::vector<uint64_t> ts(n);
        bool avail = true;
        for (uint32_t i = 0; i < n; ++i) {
            if (raw[size_t(i) * 2 + 1] == 0) {
                avail = false;
                break;
            }
            ts[i] = raw[size_t(i) * 2];
        }
        if (!avail) continue;
        add_gaps(c, ts, ms);
        const uint32_t a = c->hqnet[slot][0], b = c->hqnet[slot][1];
        float part[3] = {};
        const bool has_parts = b > a && b <= n;
        if (has_parts) {
            part[0] = float(double(ts[a] - ts.front()) * ms);
            part[1] = float(double(ts[b - 1] - ts[a]) * ms);
            part[2] = float(double(ts.back() - ts[b - 1]) * ms);
        }
        record_gpu_sample(c, float(double(ts.back() - ts.front()) * ms), part, has_parts);
    }
}

void vk_ensure(Ctx* c, Buffer& b, UINT64 n) {
    if (b.addr && b.size >= n) return;
    if (b.addr) c->dev.destroy(b);
    b = c->dev.create(n);
}

// the layout a texture is in: the frame's, UNDEFINED read as GENERAL (a host that does not know); logged once per slot
VkImageLayout vk_layout(Ctx* c, int slot, uint32_t state) {
    const VkImageLayout l = state ? VkImageLayout(state) : VK_IMAGE_LAYOUT_GENERAL;
    if (c->logged_layout[slot] != l + 1) {
        c->logged_layout[slot] = VkImageLayout(l + 1);
        g_log("%s %d: layout %u%s", slot == G_COUNT ? "output" : "guide", slot == G_COUNT ? 0 : slot, unsigned(l), state ? "" : " (none given, GENERAL assumed)");
    }
    return l;
}

VkImageMemoryBarrier2 vk_image_barrier(const OnrRrVkImage& im, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 ss, VkAccessFlags2 sa,
                                       VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = ss, b.srcAccessMask = sa, b.dstStageMask = ds, b.dstAccessMask = da;
    b.oldLayout = from, b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = reinterpret_cast<VkImage>(im.image);
    b.subresourceRange = {vk_aspects(VkFormat(im.format)), im.mip, 1, im.layer, 1};
    return b;
}

void vk_barrier(VkCommandBuffer cb, const VkMemoryBarrier2& mb, const std::vector<VkImageMemoryBarrier2>& ib) {
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    di.imageMemoryBarrierCount = uint32_t(ib.size());
    di.pImageMemoryBarriers = ib.data();
    vkCmdPipelineBarrier2(cb, &di);
}

// as direct_view: any linear float / SNORM / UNORM / sRGB format whose hardware texelFetch matches tf_read
bool vk_direct_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R8_UNORM: case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_D16_UNORM: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default: return false;
    }
}

bool vk_direct_output_tf(Tf t) {
    return t == TF_RGBA16F || t == TF_RGBA32F || t == TF_R11G11B10F || t == TF_RGB9E5 ||
           t == TF_RGB10A2 || t == TF_RGBA8 || t == TF_BGRA8 || t == TF_RGBA16;
}

bool vk_sampled_layout(VkImageLayout l, VkFormat f) {
    if (l == VK_IMAGE_LAYOUT_GENERAL || l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || l == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL)
        return true;
    if (vk_depth(f)) {
        return l == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL || l == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
               l == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
    }
    return false;
}

struct VkSubresKey {
    uint64_t image = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
    bool operator==(const VkSubresKey& o) const { return image == o.image && mip == o.mip && layer == o.layer; }
};

VkSubresKey vk_subres_of(const OnrRrVkImage& im) { return {im.image, im.mip, im.layer}; }

// the guides d3d_ingest (and the network) read through the game's views, at their slots of the recording's set; a
// subresource any guide must copy is copied for all of them. Returns bitmask of directly bound input slots (0..15).
uint32_t vk_plan_direct(Ctx* c, Job& j, bool allow_direct_in, std::string& fallback_reason) {
    fallback_reason.clear();
    if (!allow_direct_in) {
        fallback_reason = c->vk_direct_in_req ? "direct input self-test unavailable" : "disabled (mode)";
        return 0;
    }
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    bool ok[G_COUNT] = {};
    for (int i = 0; i < 16; ++i) {
        if (!j.in[i].present) continue;
        auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        const VkImageLayout lay = vk_layout(c, i, tex[i]->state);
        const VkFormat fmt = VkFormat(im.format);
        const bool view_ok = im.view != 0 || im.image != 0;
        const bool usage_ok = (im.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
        const bool lay_ok = vk_sampled_layout(lay, fmt);
        bool fmt_ok = vk_direct_format(fmt);
        if (fmt_ok && c->dev.physical()) {
            fmt_ok = c->dev.format_supports_sampled_optimal(fmt);
        }
        const bool rect_ok = tex[i]->x <= 65535 && tex[i]->y <= 65535 &&
                             uint64_t(tex[i]->x) + j.f.render_width <= im.width &&
                             uint64_t(tex[i]->y) + j.f.render_height <= im.height;
        ok[i] = view_ok && usage_ok && lay_ok && fmt_ok && rect_ok;
        if (!ok[i] && i < 8 && fallback_reason.empty()) {
            if (!view_ok) fallback_reason = "guide " + std::to_string(i) + ": null VkImage/VkImageView";
            else if (!usage_ok) fallback_reason = "guide " + std::to_string(i) + ": missing SAMPLED_BIT";
            else if (!lay_ok) fallback_reason = "guide " + std::to_string(i) + ": incompatible layout " + std::to_string(unsigned(lay));
            else if (!fmt_ok) fallback_reason = "guide " + std::to_string(i) + ": format " + std::to_string(im.format) + " needs copy";
            else fallback_reason = "guide " + std::to_string(i) + ": subrect exceeds image or 16-bit origin";
        }
    }
    auto demote_aliased = [&]() {
        for (int i = 0; i < G_COUNT; ++i) {
            if (!j.in[i].present || !tex[i]->resource) continue;
            const VkSubresKey ki = vk_subres_of(*static_cast<const OnrRrVkImage*>(tex[i]->resource));
            for (int k = 0; k < G_COUNT; ++k) {
                if (!j.in[k].present || !tex[k]->resource || ok[k]) continue;
                if (ki == vk_subres_of(*static_cast<const OnrRrVkImage*>(tex[k]->resource))) {
                    if (ok[i] && i < 8 && fallback_reason.empty())
                        fallback_reason = "guide " + std::to_string(i) + ": aliases copied subresource (slot " + std::to_string(k) + ")";
                    ok[i] = false;
                }
            }
        }
    };
    demote_aliased();
    VkImageView views[16] = {};
    bool synth_view[16] = {};
    bool any_view_failed = false;
    for (int i = 0; i < 16; ++i) {
        if (!ok[i]) continue;
        const auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        if (im.view != 0) {
            views[i] = reinterpret_cast<VkImageView>(im.view);
            continue;
        }
        VkImageView reused = VK_NULL_HANDLE;
        for (int k = 0; k < i; ++k) {
            if (!ok[k] || !synth_view[k]) continue;
            const auto& prev = *static_cast<const OnrRrVkImage*>(tex[k]->resource);
            if (prev.image == im.image && prev.format == im.format && prev.mip == im.mip && prev.layer == im.layer) {
                reused = views[k];
                break;
            }
        }
        if (reused) {
            views[i] = reused;
            synth_view[i] = true;
            continue;
        }
        const VkFormat fmt = VkFormat(im.format);
        const VkImageAspectFlags aspect = vk_depth(fmt) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        views[i] = c->dev.recording_view(reinterpret_cast<VkImage>(im.image), fmt, aspect, im.mip, im.layer,
                                         VK_IMAGE_USAGE_SAMPLED_BIT);
        if (!views[i]) {
            ok[i] = false;
            any_view_failed = true;
            if (i < 8 && fallback_reason.empty())
                fallback_reason = "guide " + std::to_string(i) + ": recording_view failed";
        } else {
            synth_view[i] = true;
        }
    }
    if (any_view_failed) demote_aliased();
    uint32_t mask = 0;
    for (int i = 0; i < 16; ++i) {
        if (!ok[i]) continue;
        j.in[i].direct = true;
        mask |= (1u << uint32_t(i));
        c->dev.set_view(uint32_t(i), views[i], vk_layout(c, i, tex[i]->state));
    }
    return mask;
}

// pack / downsample straight into the output: a supported linear image with a storage view in GENERAL (formatless
// storage write supported) and no input/output subresource alias; r set up. False: the rows go through voutput and a copy.
bool vk_direct_output(Ctx* c, const Job& j, Rec& r, bool allow_direct_out, std::string& fallback_reason) {
    fallback_reason.clear();
    if (!allow_direct_out) {
        fallback_reason = c->vk_direct_out_req ? "direct output self-test unavailable" : "disabled (mode)";
        return false;
    }
    auto& im = *static_cast<const OnrRrVkImage*>(j.f.output.resource);
    const VkImageLayout lay = vk_layout(c, G_COUNT, j.f.output.state);
    if (!vk_direct_output_tf(j.out_tf)) { fallback_reason = "output format needs software pack (" + std::to_string(im.format) + ")"; return false; }
    if (!c->dev.format_supports_storage_write_without_format(VkFormat(im.format))) {
        fallback_reason = "output format lacks formatless storage write (" + std::to_string(im.format) + ")";
        return false;
    }
    if (!(im.usage & VK_IMAGE_USAGE_STORAGE_BIT)) { fallback_reason = "output missing STORAGE_BIT"; return false; }
    if (lay != VK_IMAGE_LAYOUT_GENERAL) { fallback_reason = "output layout != GENERAL (" + std::to_string(unsigned(lay)) + ")"; return false; }
    if (j.f.output.x > 65535 || j.f.output.y > 65535) { fallback_reason = "output subrect origin > 65535"; return false; }
    // Never write output directly in-place if it aliases any input subresource.
    const VkSubresKey ok_out = vk_subres_of(im);
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || !tex[i]->resource) continue;
        if (ok_out == vk_subres_of(*static_cast<const OnrRrVkImage*>(tex[i]->resource))) {
            fallback_reason = "output aliases input subresource (slot " + std::to_string(i) + ")";
            return false;
        }
    }
    VkImageView view = reinterpret_cast<VkImageView>(im.view);
    if (!view && im.image) {
        view = c->dev.recording_view(reinterpret_cast<VkImage>(im.image), VkFormat(im.format),
                                     VK_IMAGE_ASPECT_COLOR_BIT, im.mip, im.layer, VK_IMAGE_USAGE_STORAGE_BIT);
    }
    if (!view) { fallback_reason = "output null VkImageView"; return false; }
    c->dev.set_view(16, view, VK_IMAGE_LAYOUT_GENERAL);
    r.out_fmt = uint32_t(j.out_tf) | 256u, r.out_pitch = j.f.output.x | j.f.output.y << 16;
    return true;
}

// the guides not read directly into vinput: every subresource to TRANSFER_SRC in one barrier (a subresource given twice
// moves once), the copies, and back; GENERAL ones are copied where they are. The first barrier also orders the game's
// work before our reads of its textures and our write of the output.
void vk_copy_inputs(Ctx* c, Job& j, VkCommandBuffer cb) {
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    uint64_t compact_off = 0;
    bool any_padded = false;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || j.in[i].direct) continue;
        j.in[i].offset = compact_off;
        any_padded |= j.in[i].padded;
        compact_off = (compact_off + uint64_t(j.in[i].pitch) * j.in[i].rows + 511) & ~uint64_t(511);
    }
    if (compact_off) vk_ensure(c, c->vinput, compact_off);
    std::vector<VkImageMemoryBarrier2> to, back;
    std::vector<VkSubresKey> moved;
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    // the transfer stages: also the fills and updates of the frame (clear stage), after the last frame's reads
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || j.in[i].direct) continue;
        auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        const VkImageLayout l = vk_layout(c, i, tex[i]->state);
        const VkSubresKey key = vk_subres_of(im);
        if (l == VK_IMAGE_LAYOUT_GENERAL || l == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || std::find(moved.begin(), moved.end(), key) != moved.end()) continue;
        moved.push_back(key);
        to.push_back(vk_image_barrier(im, l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
        back.push_back(vk_image_barrier(im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, l, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));
    }
    vk_barrier(cb, mb, to);
    bool any_copy = false;
    if (any_padded) {
        for (int i = 0; i < G_COUNT; ++i) {
            const Copy& cp = j.in[i];
            if (cp.present && !cp.direct && cp.padded) {
                vkCmdFillBuffer(cb, c->vinput.buf, cp.offset, uint64_t(cp.pitch) * cp.rows, 0);
                any_copy = true;
            }
        }
        VkMemoryBarrier2 fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        fb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        fb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        fb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        fb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        vk_barrier(cb, fb, {});
    }
    for (int i = 0; i < G_COUNT; ++i) {
        const Copy& cp = j.in[i];
        if (!cp.present || cp.direct) continue;
        auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        const VkImage img = reinterpret_cast<VkImage>(im.image);
        const VkSubresKey key = vk_subres_of(im);
        const bool here = std::find(moved.begin(), moved.end(), key) == moved.end();
        VkBufferImageCopy r{};
        r.bufferOffset = cp.offset;
        r.bufferRowLength = cp.pitch / tf_bytes(cp.tf);
        r.imageSubresource = {vk_depth(VkFormat(im.format)) ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT),
                              im.mip, im.layer, 1};
        r.imageExtent = {im.width, im.height, 1};
        const I2 tl_ext = i == G_TLMV ? tlmv_extent(c, j) : I2{int32_t(j.f.render_width), int32_t(j.f.render_height)};
        const uint32_t nw = uint32_t(tl_ext.x), nh = uint32_t(tl_ext.y);
        if (cp.x > 65535u || cp.y > 65535u) {
            throw std::runtime_error("vk_copy_inputs: guide " + std::to_string(i) + " subrect origin exceeds 16-bit limit");
        }
        if (cp.x >= im.width || cp.y >= im.height) {
            if (!cp.padded)
                throw std::runtime_error("vk_copy_inputs: guide " + std::to_string(i) + " subrect exceeds image bounds");
            continue;   // entire read region lies outside the texture and is already zero-filled
        }
        const uint32_t copy_w = std::min<uint32_t>(nw, im.width - cp.x);
        const uint32_t copy_h = std::min<uint32_t>(nh, im.height - cp.y);
        const UINT64 at = cp.offset + UINT64(cp.y) * cp.pitch + UINT64(cp.x) * tf_bytes(cp.tf);
        if (at % 4 == 0) {
            r.bufferOffset = at;
            r.imageOffset = {int32_t(cp.x), int32_t(cp.y), 0};
            r.imageExtent = {copy_w, copy_h, 1};
        }
        any_copy = true;
        vkCmdCopyImageToBuffer(cb, img, here ? vk_layout(c, i, tex[i]->state) : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c->vinput.buf, 1, &r);
    }
    if (any_copy || !back.empty()) {
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | (any_padded ? VK_PIPELINE_STAGE_2_CLEAR_BIT : 0ull);
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
        vk_barrier(cb, mb, back);
    }
}

// voutput's rows into the output image (to TRANSFER_DST and back, or where it is when GENERAL)
void vk_copy_output(Ctx* c, const Job& j, VkCommandBuffer cb) {
    auto& im = *static_cast<const OnrRrVkImage*>(j.f.output.resource);
    const VkImageLayout l = vk_layout(c, G_COUNT, j.f.output.state);
    const bool here = l == VK_IMAGE_LAYOUT_GENERAL || l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    std::vector<VkImageMemoryBarrier2> ib;
    if (here) {
        // the game's own reads and writes of the image before ours
        mb.srcStageMask |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask |= VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstAccessMask |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    } else {
        ib.push_back(vk_image_barrier(im, l, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
    }
    vk_barrier(cb, mb, ib);
    VkBufferImageCopy r{};
    r.bufferRowLength = j.out_pitch / tf_bytes(j.out_tf);
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, im.mip, im.layer, 1};
    r.imageOffset = {int32_t(j.f.output.x), int32_t(j.f.output.y), 0};
    r.imageExtent = {uint32_t(c->out_size.x), uint32_t(c->out_size.y), 1};
    vkCmdCopyBufferToImage(cb, c->voutput.buf, reinterpret_cast<VkImage>(im.image), here ? l : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    for (auto& b : ib) {
        std::swap(b.oldLayout, b.newLayout);
        b.srcStageMask = mb.srcStageMask, b.srcAccessMask = mb.srcAccessMask, b.dstStageMask = mb.dstStageMask, b.dstAccessMask = mb.dstAccessMask;
    }
    vk_barrier(cb, mb, ib);
}

// after the output was written in place: our stores before the game's next use of it
void vk_output_written(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    vk_barrier(cb, mb, {});
}

int32_t RecordVk(void* ctx, const OnrRrFrame* f, void* cmd) {
    if (!ctx || !f || !cmd || f->size < ONR_RR_FRAME_SIZE_V1 || !f->color.resource || !f->output.resource)
        return fail(ONR_RR_INVALID_ARGUMENT, "RecordVk: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    auto* cb = static_cast<VkCommandBuffer>(cmd);
    if (c->vk_host) sweep_retired();
    std::lock_guard l(c->m);
    if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
    if (!c->vk_host) return fail(ONR_RR_UNSUPPORTED, "RecordVk: the runtime was not created on a Vulkan device");
    Device& d = c->dev;
    std::unique_ptr<Job> j;
    try {
        UINT64 in_bytes = 0, out_bytes = 0;
        if (int32_t rc = plan_job(c, f, j, nullptr, in_bytes, out_bytes)) return rc;
        I2 render{int32_t(j->f.render_width), int32_t(j->f.render_height)};
        // buffers replaced here outlive the recordings that use them (the device's grave), so nothing waits
        const bool has_non_sss_opt_attr = j->in[G_RESP].present || j->in[G_CBT].present || j->in[G_DOF].present;
        const bool has_sss = j->in[G_SSS].present;
        const bool network = prepare_network(c, d, render, [] {}, has_non_sss_opt_attr, DfnEdit::none, is_tight_rgba16f_output(c, *j), has_sss);
        // vinput and voutput are allocated on demand below only when a texture is not read/written directly.
        (void)in_bytes;
        d.sweep_retired();
        vk_harvest(c, true);
        const uint32_t hint = uint32_t(c->hrecords++ % Ctx::kHostSlots);
        auto find_free_slot = [&]() -> uint32_t {
            for (uint32_t i = 0; i < Ctx::kHostSlots; ++i) {
                const uint32_t cand = (hint + i) % Ctx::kHostSlots;
                if (!c->hqp[cand] || d.pool_retired_cached(c->hqp[cand])) return cand;
            }
            return UINT32_MAX;
        };
        uint32_t slot = find_free_slot();
        if (slot == UINT32_MAX) {
            d.sweep_retired();
            vk_harvest(c, true);
            slot = find_free_slot();
        }
        if (slot == UINT32_MAX) {
            static std::atomic<bool> said_vk_full{false};
            if (!said_vk_full.exchange(true, std::memory_order_relaxed))
                g_log("RecordVk: all %u Vulkan host recording slots are in flight; skipping this frame (output not written)",
                      Ctx::kHostSlots);
            lose_reset(c, *j);
            return ONR_RR_BUSY;
        }
        if (!c->hqp[slot]) {
            VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = kMaxQueries;
            check_vk(vkCreateQueryPool(d.vk(), &qi, nullptr, &c->hqp[slot]), "vkCreateQueryPool");
        }
        apply_lost_reset(c, *j);
        const uint64_t seq = ++c->hq_seq_gen;
        if (slot < Ctx::kHostSlots) c->hq_expect[slot] = seq;
        bool bound = false;
        try {
            d.bind(cb, c->hqp[slot], true);
            bound = true;
            if (c->vk_direct_in_ok || c->vk_direct_out_ok) d.use_views(slot);
            Rec r{d, c->kern, c->vinput.addr, c->voutput.addr, 0, c->hqnet[slot]};
            d.stamp();
            std::string fb_in, fb_out;
            const uint32_t direct_in_mask = vk_plan_direct(c, *j, c->vk_direct_in_ok, fb_in);
            if (direct_in_mask != 0) r.ingest = "d3d_ingest";
            const bool direct_out = vk_direct_output(c, *j, r, c->vk_direct_out_ok, fb_out);
            if (direct_out) r.pack = "d3d_pack";
            c->last_direct_in_mask = direct_in_mask;
            c->last_fallback_in = fb_in;
            c->last_fallback_out = fb_out;
            vk_copy_inputs(c, *j, cb);
            if (network && (c->vk_direct_in_ok || c->vk_direct_out_ok) && c->engine.hist_rw_opt_active()) {
                const bool want_tl = direct_out && c->engine.wants_tl_hist_opt(
                    render, direct_out, j->in[G_TL].present, j->in[G_TLMV].present, j->in[G_TLO].present);
                c->engine.bind_vk_views_hist(d, want_tl);
            }
            r.input = c->vinput.addr;
            if (!direct_out) {
                vk_ensure(c, c->voutput, out_bytes);
                r.output = c->voutput.addr;
            }
            record_frame(c, r, *j, network);
            if (direct_out) vk_output_written(cb);
            else vk_copy_output(c, *j, cb);
            d.stamp();
            if (slot < Ctx::kHostSlots && c->vhq_seq.buf) {
                vkCmdUpdateBuffer(cb, c->vhq_seq.buf, VkDeviceSize(slot) * sizeof(uint64_t), sizeof(uint64_t), &seq);
                VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
                bb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                bb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                bb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                bb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bb.buffer = c->vhq_seq.buf;
                bb.offset = VkDeviceSize(slot) * sizeof(uint64_t);
                bb.size = sizeof(uint64_t);
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.bufferMemoryBarrierCount = 1;
                di.pBufferMemoryBarriers = &bb;
                vkCmdPipelineBarrier2(cb, &di);
            }
        } catch (...) {
            if (slot < Ctx::kHostSlots) {
                c->hq[slot] = 0;
                c->hq_expect[slot] = 0;
            }
            if (bound) d.unbind();
            throw;
        }
        if (slot < Ctx::kHostSlots) c->hq[slot] = d.queries();
        d.unbind();
        if (network) log_frame(c, render);
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        if (j) lose_reset(c, *j);
        const std::string what = exception_what(e);
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + what);
        }
        return fail(ONR_RR_FAILED, what);
    }
}

int32_t PrepareVkDevice(void* phys, const void* info, void* out, void** setup) {
    if (!phys || !info || !out || !setup) return fail(ONR_RR_INVALID_ARGUMENT, "PrepareVkDevice: missing arguments");
    *setup = nullptr;
    try {
        std::string why;
        if (onr_host::prepare(static_cast<VkPhysicalDevice>(phys), static_cast<const VkDeviceCreateInfo*>(info), static_cast<VkDeviceCreateInfo*>(out), setup,
                              why)) {
            std::lock_guard l(g_vk_setup_m);
            g_vk_setup = "not offered: " + why;
            return fail(ONR_RR_UNSUPPORTED, why);
        }
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        *static_cast<VkDeviceCreateInfo*>(out) = *static_cast<const VkDeviceCreateInfo*>(info);
        return fail(ONR_RR_FAILED, exception_what(e));
    }
}

int32_t FinishVkDevice(void* setup, void* device, uint32_t* family, uint32_t* index) {
    if (!setup) return fail(ONR_RR_INVALID_ARGUMENT, "FinishVkDevice: no setup");
    std::string added;
    uint32_t f = 0, i = 0;
    const int r = onr_host::finish(setup, static_cast<VkDevice>(device), &f, &i, &added);
    if (family) *family = f;
    if (index) *index = i;
    const bool shared_q = (f == ONR_RR_VK_QUEUE_SHARED || i == ONR_RR_VK_QUEUE_SHARED);
    std::lock_guard l(g_vk_setup_m);
    g_vk_setup = r ? std::string("the device was not created with it") :
                     "added " + (added.empty() ? std::string("nothing (the game had it all)") : added) +
                         (shared_q ? "; no spare queue left (shared queue requires host queue_lock/queue_unlock)"
                                   : ("; the runtime's queue: family " + std::to_string(f) + ", index " + std::to_string(i)));
    return r ? fail(ONR_RR_FAILED, "the device was not created") : ONR_RR_OK;
}

int32_t Cancel(void* ctx, void* job) {
    if (!ctx || !job) return ONR_RR_OK;
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    if (auto it = c->jobs.find(static_cast<Job*>(job)); it != c->jobs.end()) {
        lose_reset(c, *it->second);
        c->jobs.erase(it);
    }
    return ONR_RR_OK;
}

int32_t GetInfo(void* ctx, OnrRrInfo* info) {
    if (!ctx || !info || info->size < ONR_RR_INFO_SIZE_V1) return fail(ONR_RR_INVALID_ARGUMENT, "GetInfo: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    info->state = c->state;
    info->mode = ONR_RR_MODE_FAST;
    info->frames = uint32_t(c->frames);
    info->gpu_ms_last = c->gpu_last;
    float avg = 0;
    for (float x : c->gpu_hist) avg += x;
    info->gpu_ms_average = c->gpu_hist.empty() ? 0 : avg / float(c->gpu_hist.size());
    info->render_width = uint32_t(c->engine.render().x), info->render_height = uint32_t(c->engine.render().y);
    info->output_width = uint32_t(c->out_size.x), info->output_height = uint32_t(c->out_size.y);
    copy_str(info->weights_source, sizeof info->weights_source,
             c->weights_ok ? c->weights_source + " (" + c->w.version + ")" : c->weights_source);
    std::string msg = c->message;
    if (c->state == ONR_RR_STATE_BUILDING) msg = c->building ? "building the network (frames show the colour until it is ready)" : msg;
    copy_str(info->message, sizeof info->message, msg);
    if (info->size >= sizeof(OnrRrInfo)) {
        info->backend = c->vk_host ? ONR_RR_BACKEND_VULKAN_HOST : c->use_d3d ? ONR_RR_BACKEND_D3D12 : ONR_RR_BACKEND_VULKAN;
        copy_str(info->backend_message, sizeof info->backend_message, c->use_d3d ? std::string() : c->d3d_message);
    }
    return ONR_RR_OK;
}

int32_t GetHopTiming(void* ctx, uint64_t hop, OnrRrHopTiming* t) {
    if (!ctx || !t || t->size < sizeof(OnrRrHopTiming)) return fail(ONR_RR_INVALID_ARGUMENT, "GetHopTiming: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    const OnrRrHopTiming& h = c->hop_ring[hop % 16];
    if (!hop || h.hop != hop) return fail(ONR_RR_FAILED, "GetHopTiming: not known");
    *t = h;
    return ONR_RR_OK;
}

int32_t GetLastErrorText(char* buf, uint32_t n) {
    if (buf && n) copy_str(buf, n, t_error);
    return ONR_RR_OK;
}

}  // namespace

#ifdef ONR_RR_STATIC
int32_t openrr::pe::record_d3d12(void* context, const OnrRrFrame* frame, ID3D12GraphicsCommandList* list,
                                bool& host_bound, bool trace) {
    void* job = nullptr;
    return record_d3d12_frame(context, frame, list, ONR_RR_EDIT_OFF, nullptr, &job, host_bound, trace);
}
#endif

// the user's "Fast mode" (docs/FASE24-FASTMODE.md), outside the ABI as OnrRrSetDeltaRate: a DLL without it has no such mode.
// Safe every frame; the first frame asked starts the kernels' build, and the next recorded frame after it uses them.
extern "C" int32_t OnrRrSetFastMode(void* context, int32_t on) {
    if (!context) return ONR_RR_INVALID_ARGUMENT;
    auto* c = static_cast<Ctx*>(context);
    const bool lite = on != 0;
    bool slim_or_v2 = slim_env_requested() || v2_weights_env_requested();
    bool gfx11 = false;
    {
        std::lock_guard l(c->m);
        gfx11 = c->gfx11_shaders;
        if (!slim_or_v2) slim_or_v2 = c->slim_want || c->v2_want;
    }
    // RDNA 4 retired legacy _lx kernels; per the ABI contract, normalize unsupported level 2 to 1.
    const bool lx = (on == 2) && gfx11;
    c->lite_want = lite;
    c->lx_want = lx;   // 2: the experimental level on top of the mode (RDNA 3 / gfx11 only)
    if (lx && slim_or_v2) {
        std::lock_guard l(c->m);
        c->lx_failed = true;
        c->lx_error = kSlimLxError;
        c->engine.set_lite(nullptr);
        c->engine.set_lite_on(false);
        c->engine.set_deep_on(false);
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(c->lx_error);
        }
        return ONR_RR_INVALID_ARGUMENT;
    }
    if (lx && c->lx_failed) {
        std::lock_guard l(c->m);
        if (c->lx_want && c->lx_failed) {
            c->engine.set_lite(nullptr);
            c->engine.set_lite_on(false);
            c->engine.set_deep_on(false);
            if (c->aco_strict && c->state != ONR_RR_STATE_FAILED) {
                c->state = ONR_RR_STATE_FAILED;
                c->set_message(c->lx_error);
            }
        }
    }
    return ONR_RR_OK;
}

// 0 off, 1 on, 2 asked and its kernels still building, 3 asked and not available, 4 on at the experimental level
extern "C" int32_t OnrRrGetFastMode(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    if (!c->lite_want) return 0;
    if (c->lite_failed) return 3;
    if (c->lx_want && c->lx_failed) return 3;
    if (!c->lite_built) return 2;
    if (c->lx_want) return c->lx_built ? 4 : 2;
    return 1;
}

extern "C" int32_t OnrRrSetFp8(void* context, int32_t on) {
    if (!context) return ONR_RR_INVALID_ARGUMENT;
    static_cast<Ctx*>(context)->f8_host_req = on != 0;
    return ONR_RR_OK;
}

// 0 off, 1 on (RDNA4 Fast/New uses 16-stage ACO FP8 _lt/_lx), 2 building, 3 asked and not available, 4 Legacy does not use it
extern "C" int32_t OnrRrGetFp8(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    if (!c->lite_has_fp8) return c->f8_host_req ? 3 : 0;
    if (!c->lite_want) return c->f8_host_req ? 4 : 0;
    if (c->lite_failed || (c->lx_want && c->lx_failed)) return 3;
    if (!c->lite_built || (c->lx_want && !c->lx_built)) return 2;
    return 1;
}

extern "C" int32_t OnrRrUsesGfx11Shaders(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    return c->gfx11_shaders ? 1 : 0;
}

extern "C" int32_t OnrRrGetActivePreset(void* context, uint32_t* active_preset, uint32_t* patch_applied,
                                        uint32_t* headfa_active, char* note, uint32_t note_chars) {
    if (!context) return ONR_RR_INVALID_ARGUMENT;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    if (active_preset) *active_preset = c->active_preset;
    if (patch_applied) *patch_applied = c->patch_applied ? 1u : 0u;
    if (headfa_active) *headfa_active = (c->headfa_want && c->hfa4_ok) ? 1u : 0u;
    if (note && note_chars) copy_str(note, note_chars, c->preset_note);
    return ONR_RR_OK;
}

extern "C" int32_t OnrRrGetGpuTiming(void* context, float* raw_last, float* raw_p50, float* raw_p95, float* clean_last, float* clean_avg) {
    if (!context) return ONR_RR_INVALID_ARGUMENT;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    float p50 = 0, p95 = 0;
    gpu_raw_percentiles(c->gpu_raw_hist, p50, p95);
    if (raw_last) *raw_last = c->gpu_raw_last;
    if (raw_p50) *raw_p50 = p50;
    if (raw_p95) *raw_p95 = p95;
    if (clean_last) *clean_last = c->gpu_last;
    if (clean_avg) {
        float avg = 0;
        for (float x : c->gpu_hist) avg += x;
        *clean_avg = c->gpu_hist.empty() ? 0 : avg / float(c->gpu_hist.size());
    }
    return ONR_RR_OK;
}

extern "C" int32_t OnrRrGetDirectStatus(void* context, OnrRrDirectStatus* out) {
    if (!context || !out || out->size < ONR_RR_DIRECT_STATUS_SIZE_V1) return ONR_RR_INVALID_ARGUMENT;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    const uint32_t sz = out->size;
    const uint32_t clear_sz = sz < sizeof(OnrRrDirectStatus) ? sz : uint32_t(sizeof(OnrRrDirectStatus));
    std::memset(out, 0, clear_sz);
    out->size = sz;
    out->direct_ok = c->direct_ok ? 1u : 0u;
    out->direct_in_active = c->last_direct_in ? 1u : 0u;
    out->direct_out_active = c->last_direct_out ? 1u : 0u;
    out->direct_in_views_mask = c->last_direct_in_mask;
    out->direct_out_downsample = c->last_direct_out_downsample ? 1u : 0u;
    if (c->use_d3d && c->dx) {
        out->self_vram_bytes = c->dx->bytes();
        out->peak_self_vram_bytes = c->dx->peak_bytes();
        out->vinput_bytes = c->dinput.addr ? c->dinput.size : 0;
        out->voutput_bytes = c->doutput.addr ? c->doutput.size : 0;
    } else {
        out->self_vram_bytes = c->dev.bytes();
        out->peak_self_vram_bytes = c->dev.peak_bytes();
        out->vinput_bytes = c->vinput.addr ? c->vinput.size : 0;
        out->voutput_bytes = c->voutput.addr ? c->voutput.size : 0;
    }
    uint64_t gb = 0;
    for (const auto& b : c->guides)
        if (b.addr) gb += b.size;
    out->guides_bytes = gb;
    out->out16_bytes = c->out16.addr ? c->out16.size : 0;
    copy_str(out->fallback_in, sizeof(out->fallback_in), c->last_fallback_in);
    copy_str(out->fallback_out, sizeof(out->fallback_out), c->last_fallback_out);
    if (sz >= sizeof(OnrRrDirectStatus)) {
        bool sampler_ok = c->sampler_ok;
        std::string sampler_reason = c->last_fallback_sampler;
        if (sampler_ok && c->engine_ready && c->engine.history_sized() && !c->engine.history_sampler_active()) {
            sampler_ok = false;
            if (getenv("ONR_RR_NO_SAMPLER")) {
                sampler_reason = "turned off (ONR_RR_NO_SAMPLER)";
            } else {
                const I2 hi = c->engine.internal();
                char buf[128];
                snprintf(buf, sizeof buf, "history image alias unavailable for %dx%d", hi.x, hi.y);
                sampler_reason = buf;
            }
        }
        out->sampler_ok = sampler_ok ? 1u : 0u;
        copy_str(out->fallback_sampler, sizeof(out->fallback_sampler), sampler_reason);
    }
    return ONR_RR_OK;
}

extern "C" int32_t OnrRrIsCaptureBusy(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    return (c->engine_ready && c->engine.cap_busy()) ? 1 : 0;
}

extern "C" void OnrRrNotifyD3d12ListReset(void* list, void* allocator) {
    onr::d3d12_note_list_reset(static_cast<ID3D12GraphicsCommandList*>(list), static_cast<ID3D12CommandAllocator*>(allocator));
}

extern "C" void OnrRrNotifyD3d12ListReleased(void* list) {
    onr::d3d12_note_list_released(static_cast<ID3D12GraphicsCommandList*>(list));
}

extern "C" void OnrRrNotifyD3d12AllocatorReset(void* allocator) {
    onr::d3d12_note_allocator_reset(static_cast<ID3D12CommandAllocator*>(allocator));
}

extern "C" void OnrRrNotifyD3d12AllocatorReleased(void* allocator) {
    onr::d3d12_note_allocator_released(static_cast<ID3D12CommandAllocator*>(allocator));
}

extern "C" void OnrRrNotifyVkCommandBuffersAllocated(void* device, void* pool, uint32_t count, void* const* cmds) {
    onr::vk_note_command_buffers_allocated(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool), count,
                                           reinterpret_cast<const VkCommandBuffer*>(cmds));
}

extern "C" void OnrRrNotifyVkCommandBufferReset(void* cmd) {
    onr::vk_note_command_buffer_reset(static_cast<VkCommandBuffer>(cmd));
}

extern "C" void OnrRrNotifyVkCommandBuffersFreed(void* device, void* pool, uint32_t count, void* const* cmds) {
    onr::vk_note_command_buffers_freed(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool), count,
                                       reinterpret_cast<const VkCommandBuffer*>(cmds));
}

extern "C" void OnrRrNotifyVkCommandPoolReset(void* device, void* pool) {
    onr::vk_note_command_pool_reset(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool));
}

extern "C" void OnrRrNotifyVkCommandPoolDestroyed(void* device, void* pool) {
    onr::vk_note_command_pool_destroyed(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool));
}

extern "C" void OnrRrNotifyVkDeviceDestroyed(void* device) {
    sweep_retired(static_cast<VkDevice>(device));
}

// Optional benchmark-only export. The caller must wait for the host list's fence
// before consuming readbacks or changing the diagnostic phase.
extern "C" int32_t OnrRrDiagnostic(void* context, uint32_t action, uint64_t* phase) {
    if(!context)return ONR_RR_INVALID_ARGUMENT;
    auto* c=static_cast<Ctx*>(context);std::lock_guard l(c->m);
    try {
        if(action==1)c->trace.finish();
        else if(action==2)EngineRuntimeTraceAccess::align_phase(c->engine);
        else if(action!=0)return ONR_RR_INVALID_ARGUMENT;
        if(phase)*phase=EngineRuntimeTraceAccess::phase(c->engine);
        return ONR_RR_OK;
    } catch(const std::exception& e){return fail(ONR_RR_FAILED,e.what());}
}

extern "C" int32_t OnrRrSetDeltaRate(void* context, float rate) {
    if (!context || !(rate > 0.0f)) return ONR_RR_INVALID_ARGUMENT;
    static_cast<Ctx*>(context)->engine.set_delta_alpha(std::min(rate, 1.0f));
    return ONR_RR_OK;
}

#ifdef OPENRR_TEST_HOOKS
extern "C" void onr_test_log_vram_retirement(const wchar_t* path) {
    g_log.open(path, true);
    auto* active = new Ctx;
    auto* retired = new Ctx;
    auto busy = retired->stats_busy;
    busy->store(true);
    destroy_ctx(retired);
    log_vram(active);
    for (int i = 0; i < 65; ++i) sweep_retired();
    busy->store(false);
    sweep_retired();
    log_vram(active);
    destroy_ctx(active);
    g_log.close();
}

extern "C" size_t onr_test_gpu_sample_count(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    return c->gpu_raw_hist.size();
}

extern "C" int onr_test_last_ran_ingest(void* context) {
    if (!context) return -1;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    return c->last_ran_ingest ? 1 : 0;
}

extern "C" int onr_test_get_last_frame_diag(void* context, OnrTestFrameDiag* out) {
    if (!context || !out) return 0;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    *out = c->last_frame_diag;
    return 1;
}

extern "C" void onr_test_set_no_direct_guides(int enabled) {
    g_test_no_direct_guides.store(enabled != 0, std::memory_order_relaxed);
}

extern "C" void onr_test_set_force_pack_out16(int enabled) {
    g_test_force_pack_out16.store(enabled != 0, std::memory_order_relaxed);
}

extern "C" uint64_t onr_test_vk_sweep_count(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    return c->dev.sweep_count_for_test();
}

extern "C" void onr_test_memory_first(const char* in, char* out, size_t cap) {
    if (!out || !cap) return;
    const std::string s = memory_first(in ? in : "");
    std::snprintf(out, cap, "%s", s.c_str());
}

extern "C" void onr_test_exception_what_bad_alloc(int custom_msg, char* out, size_t cap) {
    if (!out || !cap) return;
    struct CustomBadAlloc final : std::bad_alloc {
        const char* what() const noexcept override { return "custom_allocator_exhausted"; }
    };
    try {
        if (custom_msg) throw CustomBadAlloc{};
        throw std::bad_alloc{};
    } catch (const std::exception& e) {
        const std::string s = exception_what(e);
        std::snprintf(out, cap, "%s", s.c_str());
    }
}

extern "C" int onr_test_cancel_reset_integrity() {
    auto* c = new Ctx;
    c->vk_host = true;
    c->out_size = {1280, 720};
    OnrRrVkImage color{1, 0, uint32_t(VK_FORMAT_R16G16B16A16_SFLOAT), 640, 360, 0, 0, 0};
    OnrRrVkImage out{2, 0, uint32_t(VK_FORMAT_R16G16B16A16_SFLOAT), 1280, 720, 0, 0, 0};
    OnrRrFrame f{};
    f.size = sizeof(f);
    f.render_width = 640;
    f.render_height = 360;
    f.color.resource = &color;
    f.output.resource = &out;
    UINT64 off = 0, obytes = 0;

    // 1. Refused frame with RESET records lost_reset_seq for the next executed frame.
    f.flags = ONR_RR_FRAME_RESET;
    f.output.x = 1u << 20;
    std::unique_ptr<Job> j_refused;
    if (plan_job(c, &f, j_refused, nullptr, off, obytes) == ONR_RR_OK || c->lost_reset_seq != j_refused->seq) {
        destroy_ctx(c);
        return 1;
    }

    // 2. Next valid frame (without RESET) does NOT consume lost_reset_seq at plan time;
    //    it claims it at enqueue/execute time, and cancelling before enqueue keeps lost_reset_seq intact.
    f.flags = 0;
    f.output.x = 0;
    std::unique_ptr<Job> j1;
    if (plan_job(c, &f, j1, nullptr, off, obytes) != ONR_RR_OK || (j1->f.flags & ONR_RR_FRAME_RESET) || !c->lost_reset_seq) {
        destroy_ctx(c);
        return 2;
    }
    Job* p1 = j1.get();
    c->jobs[p1] = std::move(j1);
    Cancel(c, p1);
    if (!c->lost_reset_seq) {
        destroy_ctx(c);
        return 3;
    }

    // 3. Next valid frame claims the lost reset at enqueue; once enqueued, cancelling does NOT duplicate reset.
    std::unique_ptr<Job> j2;
    if (plan_job(c, &f, j2, nullptr, off, obytes) != ONR_RR_OK || (j2->f.flags & ONR_RR_FRAME_RESET)) {
        destroy_ctx(c);
        return 4;
    }
    apply_lost_reset(c, *j2);
    if (!(j2->f.flags & ONR_RR_FRAME_RESET) || c->lost_reset_seq != 0 || c->reset_seq != j2->seq) {
        destroy_ctx(c);
        return 5;
    }
    j2->enqueued = true;
    Job* p2 = j2.get();
    c->jobs[p2] = std::move(j2);
    Cancel(c, p2);
    if (c->lost_reset_seq != 0) {
        destroy_ctx(c);
        return 6;
    }

    // 4. Older un-enqueued reset job cancelled AFTER a newer reset frame was submitted does NOT re-arm lost_reset_seq.
    {
        f.flags = ONR_RR_FRAME_RESET;
        std::unique_ptr<Job> j_old, j_new;
        if (plan_job(c, &f, j_old, nullptr, off, obytes) != ONR_RR_OK ||
            plan_job(c, &f, j_new, nullptr, off, obytes) != ONR_RR_OK) {
            destroy_ctx(c);
            return 7;
        }
        apply_lost_reset(c, *j_new);
        j_new->enqueued = true;
        Job* p_old = j_old.get();
        c->jobs[p_old] = std::move(j_old);
        Cancel(c, p_old);
        if (c->lost_reset_seq != 0) {
            destroy_ctx(c);
            return 8;
        }
    }

    // 5a. Interleaving #1: Record A(RESET), B(0) -> Cancel A -> Enqueue B => B resets.
    {
        f.flags = ONR_RR_FRAME_RESET;
        std::unique_ptr<Job> jA, jB;
        if (plan_job(c, &f, jA, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 9; }
        f.flags = 0;
        if (plan_job(c, &f, jB, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 10; }
        const uint64_t a_seq = jA->seq;
        Job* pA = jA.get();
        c->jobs[pA] = std::move(jA);
        Cancel(c, pA);
        if (c->lost_reset_seq != a_seq) { destroy_ctx(c); return 11; }
        apply_lost_reset(c, *jB);
        if (!(jB->f.flags & ONR_RR_FRAME_RESET) || c->lost_reset_seq != 0 || c->reset_seq != jB->seq) {
            destroy_ctx(c);
            return 12;
        }
        // If B fails after inheriting reset -> next frame C inherits it cleanly.
        lose_reset(c, *jB);
        if (c->lost_reset_seq != jB->seq) { destroy_ctx(c); return 13; }
        std::unique_ptr<Job> jC;
        if (plan_job(c, &f, jC, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 14; }
        apply_lost_reset(c, *jC);
        if (!(jC->f.flags & ONR_RR_FRAME_RESET) || c->lost_reset_seq != 0) { destroy_ctx(c); return 15; }
    }

    // 5b. Interleaving #2: Record A(RESET), B(0) -> Cancel A -> Record C(0) -> Enqueue B, C => B resets, C does NOT.
    {
        f.flags = ONR_RR_FRAME_RESET;
        std::unique_ptr<Job> jA, jB, jC;
        if (plan_job(c, &f, jA, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 16; }
        f.flags = 0;
        if (plan_job(c, &f, jB, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 17; }
        Job* pA = jA.get();
        c->jobs[pA] = std::move(jA);
        Cancel(c, pA);
        if (plan_job(c, &f, jC, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 18; }
        // C must NOT have stolen lost_reset_seq at plan time.
        if ((jC->f.flags & ONR_RR_FRAME_RESET) || c->lost_reset_seq == 0) { destroy_ctx(c); return 19; }
        apply_lost_reset(c, *jB);
        apply_lost_reset(c, *jC);
        if (!(jB->f.flags & ONR_RR_FRAME_RESET) || (jC->f.flags & ONR_RR_FRAME_RESET) || c->lost_reset_seq != 0) {
            destroy_ctx(c);
            return 20;
        }
    }

    // 5c. Interleaving #3: Record A(0), B(RESET) -> Cancel B -> Enqueue A -> Record & Enqueue C(0) => A does NOT reset, C resets.
    {
        f.flags = 0;
        std::unique_ptr<Job> jA, jB, jC;
        if (plan_job(c, &f, jA, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 21; }
        f.flags = ONR_RR_FRAME_RESET;
        if (plan_job(c, &f, jB, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 22; }
        const uint64_t b_seq = jB->seq;
        Job* pB = jB.get();
        c->jobs[pB] = std::move(jB);
        Cancel(c, pB);
        if (c->lost_reset_seq != b_seq) { destroy_ctx(c); return 23; }
        // Enqueue A (earlier than B): must NOT reset and must preserve lost_reset_seq = b_seq.
        apply_lost_reset(c, *jA);
        if ((jA->f.flags & ONR_RR_FRAME_RESET) || c->lost_reset_seq != b_seq) { destroy_ctx(c); return 24; }
        // Record & Enqueue C (newer than B): must reset and clear lost_reset_seq.
        f.flags = 0;
        if (plan_job(c, &f, jC, nullptr, off, obytes) != ONR_RR_OK) { destroy_ctx(c); return 25; }
        apply_lost_reset(c, *jC);
        if (!(jC->f.flags & ONR_RR_FRAME_RESET) || c->lost_reset_seq != 0 || c->reset_seq != jC->seq) {
            destroy_ctx(c);
            return 26;
        }
    }

    // 6. Smaller-than-render guide on VK Host is accepted with padded=true and expanded pitch/rows.
    OnrRrVkImage small_g{3, 0, uint32_t(VK_FORMAT_R16G16B16A16_SFLOAT), 320, 180, 0, 0, 0};
    f.flags = 0;
    f.diffuse_albedo.resource = &small_g;
    f.diffuse_albedo.x = 16;
    f.diffuse_albedo.y = 8;
    std::unique_ptr<Job> j_small;
    if (plan_job(c, &f, j_small, nullptr, off, obytes) != ONR_RR_OK ||
        !j_small->in[G_ALBEDO].padded ||
        j_small->in[G_ALBEDO].rows != 368u ||
        j_small->in[G_ALBEDO].pitch < ((656u * 8u + 255u) & ~255u)) {
        destroy_ctx(c);
        return 27;
    }

    destroy_ctx(c);
    return 0;
}

extern "C" int onr_test_ctx_retired_d3d_disabled(void* d3d12_dev) {
    auto* c = new Ctx;
    c->use_d3d = false;
    bool ok = ctx_retired(c);
    if (ok && d3d12_dev) {
        auto* dev = static_cast<ID3D12Device*>(d3d12_dev);
        LUID luid = dev->GetAdapterLuid();
        DeviceOptions opt;
        opt.luid = reinterpret_cast<const uint8_t*>(&luid);
        std::string err;
        auto dx = std::make_unique<D3dDevice>();
        if (c->dev.init(err, opt) && dx->init(dev, &c->dev, L"", err)) {
            c->dx = std::move(dx);
            ID3D12CommandQueue* cq = nullptr;
            ID3D12CommandAllocator* ca = nullptr;
            ID3D12GraphicsCommandList* cl = nullptr;
            ID3D12Fence* fence = nullptr;
            HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            D3D12_COMMAND_QUEUE_DESC qd{};
            if (ev &&
                SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq))) &&
                SUCCEEDED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca))) &&
                SUCCEEDED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl))) &&
                SUCCEEDED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) {
                onr::d3d12_note_list_reset(cl, ca);
                // Record a slot on c->dx while c->use_d3d is false (simulating D3D12 -> Vulkan switch).
                // Before allocator reset proves completion, c->dx->all_retired() is false and ctx_retired() MUST return false.
                if (c->dx->bind(cl, 0)) {
                    c->dx->unbind();
                    ok = ok && !c->dx->all_retired() && !ctx_retired(c);
                    cl->Close();
                    ID3D12CommandList* lists[] = {cl};
                    cq->ExecuteCommandLists(1, lists);
                    cq->Signal(fence, 1);
                    fence->SetEventOnCompletion(1, ev);
                    WaitForSingleObject(ev, 5000);
                    ca->Reset();
                    onr::d3d12_note_allocator_reset(ca);
                    ok = ok && c->dx->all_retired() && ctx_retired(c);
                } else {
                    ok = false;
                }
            }
            if (fence) fence->Release();
            if (cl) cl->Release();
            if (ca) ca->Release();
            if (cq) cq->Release();
            if (ev) CloseHandle(ev);
        }
    }
    destroy_ctx(c);
    return ok ? 0 : 1;
}

extern "C" int onr_test_quality_rollback_guard() {
    // QUALITY preset (patch_applied=1, no hfa/slim/v2, no custom_diff) when build_lite fails -> must roll back.
    if (!should_rollback_quality_patch(true, false, false, false, false, true, false, true)) return 1;
    // QUALITY preset when build_lite succeeded -> must NOT roll back.
    if (should_rollback_quality_patch(true, false, false, false, false, true, true, false)) return 2;
    // Custom diff override -> must NOT silently roll back.
    if (should_rollback_quality_patch(true, true, false, false, false, true, false, true)) return 3;
    // HeadFA / Slim / V2 presets have their own dedicated rollbacks -> must NOT trigger quality rollback.
    if (should_rollback_quality_patch(true, false, true, false, false, true, false, true)) return 4;
    if (should_rollback_quality_patch(true, false, false, true, false, true, false, true)) return 5;
    if (should_rollback_quality_patch(true, false, false, false, true, true, false, true)) return 6;
    // Stock weights (patch_applied=0) -> no rollback needed.
    if (should_rollback_quality_patch(false, false, false, false, false, true, false, true)) return 7;
    return 0;
}

extern "C" int onr_test_w64_quality_routing() {
    DeviceInfo rdna4{};
    rdna4.fp8_coopmat = true;
    rdna4.arch = onr::arch::GpuArch::Rdna4;
    DeviceInfo rdna3{};
    rdna3.fp8_coopmat = false;
    rdna3.arch = onr::arch::GpuArch::Rdna3;
    DeviceInfo rdna4_nofp8{};
    rdna4_nofp8.fp8_coopmat = false;
    rdna4_nofp8.arch = onr::arch::GpuArch::Rdna4;

    if (!is_rdna4_w64_gpu_info(/*gfx11_shaders=*/false, rdna4)) return 1;
    if (is_rdna4_w64_gpu_info(/*gfx11_shaders=*/true, rdna4)) return 2;
    if (is_rdna4_w64_gpu_info(/*gfx11_shaders=*/false, rdna3)) return 3;
    if (is_rdna4_w64_gpu_info(/*gfx11_shaders=*/false, rdna4_nofp8)) return 4;

    w64::W64Config w64_default{};
    if (!w64_default.w64 || !w64_default.w64_flow || !w64_default.post_turns ||
        !w64_default.w64_dec0_2win || !w64_default.w64_flow_barrier || w64_default.w64_mode5_l45) return 16;

    w64::W64Config w64_on{};
    w64_on.w64 = true;
    w64::W64Config w64_off{};
    w64_off.w64 = false;

    // Default W64Config{} on RDNA4: Quality routes to stock W64 Quality; Full stays ONR_RR_PRESET_FULL
    // (runs stock W64 Full without patch); Fidelity (!lite_want) & gfx11 (!rdna4) remain 100% Wave32!
    if (!use_w64_quality_preset_eval(true, ONR_RR_PRESET_QUALITY, true, w64_default, false, false)) return 17;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_FULL, true, w64_default, false, false)) return 18;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_QUALITY, false, w64_default, false, false)) return 19;
    if (use_w64_quality_preset_eval(false, ONR_RR_PRESET_QUALITY, true, w64_default, false, false)) return 20;

    // RDNA4 + Quality + lite_want + W64=1 + no capture + no diff override -> stock-weight W64 Quality!
    if (!use_w64_quality_preset_eval(true, ONR_RR_PRESET_QUALITY, true, w64_on, false, false)) return 5;
    // Full / Balanced / Performance / UltraPerf / V2 -> must NOT hijack!
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_FULL, true, w64_on, false, false)) return 6;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_BALANCED, true, w64_on, false, false)) return 7;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_PERFORMANCE, true, w64_on, false, false)) return 8;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_ULTRA_PERFORMANCE, true, w64_on, false, false)) return 9;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_V2_EXPERIMENTAL, true, w64_on, false, false)) return 10;
    // Legacy W64=0, gfx11 (!rdna4), Fidelity (!lite_want), capture, diff override -> untouched!
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_QUALITY, true, w64_off, false, false)) return 11;
    if (use_w64_quality_preset_eval(false, ONR_RR_PRESET_QUALITY, true, w64_on, false, false)) return 12;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_QUALITY, false, w64_on, false, false)) return 13;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_QUALITY, true, w64_on, true, false)) return 14;
    if (use_w64_quality_preset_eval(true, ONR_RR_PRESET_QUALITY, true, w64_on, false, true)) return 15;
    // Architecture-aware preset resolution:
    //   RDNA4 (gfx11=false): AUTO -> Full, Full/Quality honored, legacy RDNA3 tiers 2..5 clamp to Full.
    //   RDNA3 (gfx11=true):  AUTO -> Quality, all presets 0..5 stay 100% honored.
    if (resolve_preset_for_arch(ONR_RR_PRESET_AUTO, false) != ONR_RR_PRESET_FULL) return 21;
    if (resolve_preset_for_arch(ONR_RR_PRESET_AUTO, true) != ONR_RR_PRESET_QUALITY) return 22;
    if (resolve_preset_for_arch(ONR_RR_PRESET_FULL, false) != ONR_RR_PRESET_FULL) return 23;
    if (resolve_preset_for_arch(ONR_RR_PRESET_QUALITY, false) != ONR_RR_PRESET_QUALITY) return 23;
    for (uint32_t p = ONR_RR_PRESET_BALANCED; p <= ONR_RR_PRESET_V2_EXPERIMENTAL; ++p) {
        if (resolve_preset_for_arch(p, false) != ONR_RR_PRESET_FULL) return 23;
    }
    for (uint32_t p = ONR_RR_PRESET_FULL; p <= ONR_RR_PRESET_V2_EXPERIMENTAL; ++p) {
        if (resolve_preset_for_arch(p, true) != p) return 24;
    }
    if (resolve_preset_for_arch(99u, false) != ONR_RR_PRESET_FULL) return 25;
    if (resolve_preset_for_arch(99u, true) != ONR_RR_PRESET_FULL) return 26;

    // Wave 5B: RDNA4 Fidelity Mode (Wave64 W8A16) routing & isolation:
    //   RDNA4 + !lite_want + W64=1 + W64_FIDELITY=1 + !capture + !diff -> Wave64 W8A16 Fidelity!
    //   RDNA3 (gfx11), Standard (lite_want=true), W64=0, W64_FIDELITY=0, capture, diff -> legacy Wave32 Fidelity!
    if (!use_w64_fidelity_mode_eval(true, false, w64_default, true, false, false)) return 27;
    if (use_w64_fidelity_mode_eval(true, false, w64_default, false, false, false)) return 28;
    if (use_w64_fidelity_mode_eval(true, false, w64_off, true, false, false)) return 29;
    if (use_w64_fidelity_mode_eval(false, false, w64_default, true, false, false)) return 30;
    if (use_w64_fidelity_mode_eval(true, true, w64_default, true, false, false)) return 31;
    if (use_w64_fidelity_mode_eval(true, false, w64_default, true, true, false)) return 32;
    if (use_w64_fidelity_mode_eval(true, false, w64_default, true, false, true)) return 33;
    return 0;
}

extern "C" int onr_test_drs_grow_headroom() {
    I2 max_r{640, 360};
    const I2 out{1280, 720};
    // Intra-capacity DRS step: max_render stays unchanged.
    bump_drs_max_render({512, 288}, out, max_r);
    if (max_r.x != 640 || max_r.y != 360) return 1;
    // Upward DRS past initial create size: +25% headroom (960*5/4=1200, 540*5/4=675).
    bump_drs_max_render({960, 540}, out, max_r);
    if (max_r.x != 1200 || max_r.y != 675) return 2;
    // Next upward step within headroom (1152x648): no further bump.
    bump_drs_max_render({1152, 648}, out, max_r);
    if (max_r.x != 1200 || max_r.y != 675) return 3;
    // Step approaching output (1216x684 -> 1520x855 clamped to 1280x720).
    bump_drs_max_render({1216, 684}, out, max_r);
    if (max_r.x != 1280 || max_r.y != 720) return 4;
    // Tile-aligned render slightly exceeding output: max_render covers render cleanly.
    bump_drs_max_render({1296, 736}, out, max_r);
    if (max_r.x != 1296 || max_r.y != 736) return 5;
    return 0;
}

extern "C" int onr_test_d3d12_smaller_guide_and_tight_alignment(void* d3d12_dev) {
    if (!d3d12_dev) return 0;
    auto* dev = static_cast<ID3D12Device*>(d3d12_dev);
    auto* c = new Ctx;
    c->d3d = dev;
    dev->AddRef();
    c->out_size = {128, 128};
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC rd_color{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 64, 64, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, {1, 0},
                                 D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
    D3D12_RESOURCE_DESC rd_small{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 32, 32, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0},
                                 D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
    D3D12_RESOURCE_DESC rd_out{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 128, 128, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, {1, 0},
                               D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    ID3D12Resource *t_color = nullptr, *t_small = nullptr, *t_out = nullptr;
    int rc = 0;
    if (SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd_color, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&t_color))) &&
        SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd_small, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&t_small))) &&
        SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd_out, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&t_out)))) {
        OnrRrFrame f{};
        f.size = sizeof(f);
        f.render_width = 64;
        f.render_height = 64;
        f.color.resource = t_color;
        f.diffuse_albedo.resource = t_small;
        f.output.resource = t_out;
        std::unique_ptr<Job> j;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[G_COUNT]{};
        UINT64 off = 0, obytes = 0;
        if (plan_job(c, &f, j, fp, off, obytes) != ONR_RR_OK ||
            !j->in[G_ALBEDO].padded || j->in[G_ALBEDO].rows != 64u ||
            j->in[G_ALBEDO].pitch < 256u || fp[G_ALBEDO].Footprint.RowPitch != j->in[G_ALBEDO].pitch ||
            j->in[G_COLOR].padded || j->in[G_COLOR].rows != 64u || obytes == 0 || obytes == UINT64_MAX) {
            rc = 1;
        }
    } else {
        rc = 2;
    }
    if (t_color) t_color->Release();
    if (t_small) t_small->Release();
    if (t_out) t_out->Release();
    destroy_ctx(c);
    return rc;
}
#endif

extern "C" int32_t OnrRrGetApi(uint32_t abi, OnrRrApi* api) {
    if (abi < ONR_RR_ABI_VERSION || abi > ONR_RR_ABI_VERSION_5 || !api) return ONR_RR_INVALID_ARGUMENT;
#ifdef ONR_RR_STATIC
    rr_vk_load();
#endif
    if (abi >= ONR_RR_ABI_VERSION_5) {
        auto* a5 = reinterpret_cast<OnrRrApi5*>(api);
        a5->PrepareVkDevice = PrepareVkDevice;
        a5->FinishVkDevice = FinishVkDevice;
        a5->RecordVk = RecordVk;
    }
    if (abi >= ONR_RR_ABI_VERSION_4) {
        auto* a4 = reinterpret_cast<OnrRrApi4*>(api);
        a4->GetBackend = GetBackend;
        a4->Record = Record;
        a4->RecordPost = RecordPost;
    }
    if (abi >= ONR_RR_ABI_VERSION_3) reinterpret_cast<OnrRrApi3*>(api)->GetHopTiming = GetHopTiming;
    if (abi >= ONR_RR_ABI_VERSION_2) {
        auto* a2 = reinterpret_cast<OnrRrApi2*>(api);
        a2->PrepareDenoised = PrepareDenoised;
        a2->EnqueueNetwork = EnqueueNetwork;
        a2->EnqueuePost = EnqueuePost;
    }
    api->abi_version = abi;
    api->Check = Check;
    api->Create = Create;
    api->Destroy = Destroy;
    api->SetMode = SetMode;
    api->RecordInputs = RecordInputs;
    api->Enqueue = Enqueue;
    api->RecordOutput = RecordOutput;
    api->Cancel = Cancel;
    api->GetInfo = GetInfo;
    api->GetLastError = GetLastErrorText;
    return ONR_RR_OK;
}
