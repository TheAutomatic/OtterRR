// SPDX-License-Identifier: MIT
// Self-contained Vulkan Host (ABI 5) 4-way split direct-path correctness, lifecycle stress, 0-ULP,
// steady-state GPU timing, and peak VRAM benchmark fixture for WP-A4 (ONR_RR_DIRECT).
//
// Modes:
//   full-copy    (ONR_RR_DIRECT=0)   : inputs copied + output copied
//   input-only   (ONR_RR_DIRECT=in)  : direct input views + output copied
//   output-only  (ONR_RR_DIRECT=out) : inputs copied + direct RGBA16F/STORAGE/GENERAL output
//   both-direct  (ONR_RR_DIRECT=1)   : direct narrow inputs + direct RGBA16F/STORAGE/GENERAL output
//
// Usage:
//   openrr_vk_direct_bench.exe <OtterRR.asi> <data_dir> <nvngx_dlssd.dll> [options]
// Options:
//   --render WxH         Render extent (default 1280x720)
//   --output WxH         Output extent (default 1920x1080)
//   --fast 0|1|2         Mode: 0=Legacy, 1=New (default 1), 2=Fast
//   --modes list         Comma list of modes (default full-copy,input-only,output-only,both-direct)
//   --frames N           Correctness / 0-ULP frames per mode (default 12)
//   --validation 0|1     Enable VK_LAYER_KHRONOS_validation + VK_EXT_debug_utils error gate (default 0)
//   --stress 0|1         Run deferred submit, CB re-record, 64-slot saturation, fallback contracts,
//                        DRS/size churn, and SECOND+CHURN+DOF multi-feature stress (default 0)
//   --bench 0|1          Run steady-state GPU timing & VRAM measurement (default 0)
//   --warmup N           Warmup frames for --bench (default 16)
//   --iters N            Measured frames for --bench (default 60)
//   --abba N             Paired ABBA rounds (full-copy vs both-direct) when --bench 1 (default 0)
//   --log-dir DIR        Directory for runtime logs (default temp subdir)
//   --cache-dir DIR      Directory for pipeline cache (default temp subdir)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vulkan/vulkan.h>

#include "opennr_rr_api.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" void rr_vk_load(void);

namespace fs = std::filesystem;

namespace {

std::atomic<uint64_t> g_val_errors{0};
std::atomic<uint64_t> g_loader_errors{0};
std::atomic<uint64_t> g_val_warnings{0};

VKAPI_ATTR VkBool32 VKAPI_CALL debug_cb(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                        VkDebugUtilsMessageTypeFlagsEXT types,
                                        const VkDebugUtilsMessengerCallbackDataEXT* data,
                                        void* /*user*/) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) {
            const uint64_t n = ++g_val_errors;
            if (n <= 32) {
                std::fprintf(stderr, "[VK_VAL_ERROR #%llu] %s: %s\n",
                             static_cast<unsigned long long>(n),
                             data && data->pMessageIdName ? data->pMessageIdName : "?",
                             data && data->pMessage ? data->pMessage : "");
                std::fflush(stderr);
            }
        } else {
            const uint64_t n = ++g_loader_errors;
            if (n <= 16) {
                std::fprintf(stderr, "[VK_LOADER_ERROR #%llu] %s: %s\n",
                             static_cast<unsigned long long>(n),
                             data && data->pMessageIdName ? data->pMessageIdName : "?",
                             data && data->pMessage ? data->pMessage : "");
                std::fflush(stderr);
            }
        }
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        const uint64_t n = ++g_val_warnings;
        if (n <= 16) {
            std::fprintf(stderr, "[VK_VAL_WARN #%llu] %s: %s\n",
                         static_cast<unsigned long long>(n),
                         data && data->pMessageIdName ? data->pMessageIdName : "?",
                         data && data->pMessage ? data->pMessage : "");
            std::fflush(stderr);
        }
    }
    return VK_FALSE;
}

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed (VkResult=" + std::to_string(int(r)) + ")");
}

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

uint16_t f2h(float v) {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

bool half_is_finite(uint16_t h) { return (h & 0x7C00u) != 0x7C00u; }

int32_t half_ordered(uint16_t h) {
    return (h & 0x8000u) ? -int32_t(h & 0x7FFFu) : int32_t(h & 0x7FFFu);
}

struct CompareStats {
    uint64_t total_elems = 0;
    uint64_t diff_bits = 0;
    uint64_t non_finite = 0;
    int32_t max_ulp = 0;
    uint64_t hash = 1469598103934665603ull;
};

CompareStats compare_half_frames(const std::vector<uint16_t>& a, const std::vector<uint16_t>* ref) {
    CompareStats st;
    st.total_elems = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        const uint16_t u = a[i];
        st.hash = (st.hash ^ u) * 1099511628211ull;
        if (!half_is_finite(u)) ++st.non_finite;
        if (ref && i < ref->size()) {
            const uint16_t v = (*ref)[i];
            if (u != v) {
                ++st.diff_bits;
                if (!half_is_finite(u) || !half_is_finite(v)) {
                    st.max_ulp = 0x7FFF;
                } else {
                    const int32_t d = std::abs(half_ordered(u) - half_ordered(v));
                    if (d > st.max_ulp) st.max_ulp = d;
                }
            }
        }
    }
    return st;
}

struct Img {
    VkImage img = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0, bpp = 0;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageAspectFlags copy_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
    VkImageUsageFlags usage = 0;
    OnrRrVkImage desc{};
};

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr;
};

struct RuntimeProcs {
    HMODULE dll = nullptr;
    OnrRrApi5 api5{};
    int32_t (*SetFastMode)(void*, int32_t) = nullptr;
    int32_t (*GetFastMode)(void*) = nullptr;
    int32_t (*GetGpuTiming)(void*, float*, float*, float*, float*, float*) = nullptr;
    int32_t (*GetDirectStatus)(void*, OnrRrDirectStatus*) = nullptr;
    int32_t (*Diagnostic)(void*, uint32_t, uint64_t*) = nullptr;
    void (*NotifyAlloc)(void*, void*, uint32_t, void* const*) = nullptr;
    void (*NotifyReset)(void*) = nullptr;
    void (*NotifyFreed)(void*, void*, uint32_t, void* const*) = nullptr;
    void (*NotifyPoolReset)(void*, void*) = nullptr;
    void (*NotifyPoolDestroyed)(void*, void*) = nullptr;
    void (*NotifyDevDestroyed)(void*) = nullptr;

    void load(const std::wstring& path) {
        dll = LoadLibraryW(path.c_str());
        require(dll != nullptr, "LoadLibraryW failed for runtime DLL");
        if (auto f = reinterpret_cast<void (*)()>(GetProcAddress(dll, "rr_vk_load"))) f();
        auto get = reinterpret_cast<PFN_OnrRrGetApi>(GetProcAddress(dll, "OnrRrGetApi"));
        require(get != nullptr, "missing OnrRrGetApi");
        require(get(ONR_RR_ABI_VERSION_5, &api5.v4.v3.v2.v1) == ONR_RR_OK, "OnrRrGetApi(ABI 5) failed");
        require(api5.PrepareVkDevice && api5.FinishVkDevice && api5.RecordVk, "missing ABI 5 Vulkan entry points");
        SetFastMode = reinterpret_cast<int32_t (*)(void*, int32_t)>(GetProcAddress(dll, "OnrRrSetFastMode"));
        GetFastMode = reinterpret_cast<int32_t (*)(void*)>(GetProcAddress(dll, "OnrRrGetFastMode"));
        GetGpuTiming = reinterpret_cast<int32_t (*)(void*, float*, float*, float*, float*, float*)>(
            GetProcAddress(dll, "OnrRrGetGpuTiming"));
        GetDirectStatus = reinterpret_cast<int32_t (*)(void*, OnrRrDirectStatus*)>(
            GetProcAddress(dll, "OnrRrGetDirectStatus"));
        Diagnostic = reinterpret_cast<int32_t (*)(void*, uint32_t, uint64_t*)>(
            GetProcAddress(dll, "OnrRrDiagnostic"));
        NotifyAlloc = reinterpret_cast<void (*)(void*, void*, uint32_t, void* const*)>(
            GetProcAddress(dll, "OnrRrNotifyVkCommandBuffersAllocated"));
        NotifyReset = reinterpret_cast<void (*)(void*)>(GetProcAddress(dll, "OnrRrNotifyVkCommandBufferReset"));
        NotifyFreed = reinterpret_cast<void (*)(void*, void*, uint32_t, void* const*)>(
            GetProcAddress(dll, "OnrRrNotifyVkCommandBuffersFreed"));
        NotifyPoolReset = reinterpret_cast<void (*)(void*, void*)>(
            GetProcAddress(dll, "OnrRrNotifyVkCommandPoolReset"));
        NotifyPoolDestroyed = reinterpret_cast<void (*)(void*, void*)>(
            GetProcAddress(dll, "OnrRrNotifyVkCommandPoolDestroyed"));
        NotifyDevDestroyed = reinterpret_cast<void (*)(void*)>(GetProcAddress(dll, "OnrRrNotifyVkDeviceDestroyed"));
    }

    std::string last_err() const {
        char buf[512]{};
        if (api5.v4.v3.v2.v1.GetLastError) api5.v4.v3.v2.v1.GetLastError(buf, sizeof buf);
        return buf;
    }
};

struct VkHostEnv {
    VkInstance inst = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT dbg = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q_gfx = VK_NULL_HANDLE;
    VkQueue q_comp = VK_NULL_HANDLE;
    uint32_t gfx_fam = UINT32_MAX;
    uint32_t comp_fam = UINT32_MAX;
    uint32_t rt_fam = 0;
    uint32_t rt_idx = 0;
    double ts_ns = 1.0;
    bool has_mem_budget = false;
    bool sync_validation_active = false;
    VkPhysicalDeviceMemoryProperties memp{};
    std::string gpu_name;
    const RuntimeProcs* rt = nullptr;

    void init(const RuntimeProcs& procs, bool enable_validation, bool enable_sync_validation) {
        rt = &procs;
        std::vector<const char*> layers;
        std::vector<const char*> iexts;
        bool has_val_features_ext = false;
        if (enable_validation) {
            uint32_t lc = 0;
            vkEnumerateInstanceLayerProperties(&lc, nullptr);
            std::vector<VkLayerProperties> lp(lc);
            vkEnumerateInstanceLayerProperties(&lc, lp.data());
            bool has_val = false;
            for (const auto& l : lp)
                if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) has_val = true;
            require(has_val, "--validation 1 requested, but VK_LAYER_KHRONOS_validation is not installed");
            layers.push_back("VK_LAYER_KHRONOS_validation");

            uint32_t ec = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &ec, nullptr);
            std::vector<VkExtensionProperties> ep(ec);
            vkEnumerateInstanceExtensionProperties(nullptr, &ec, ep.data());
            for (const auto& e : ep) {
                if (std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) {
                    iexts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
                } else if (std::strcmp(e.extensionName, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) == 0) {
                    has_val_features_ext = true;
                }
            }
            if (!has_val_features_ext && enable_sync_validation) {
                uint32_t lec = 0;
                vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &lec, nullptr);
                std::vector<VkExtensionProperties> lep(lec);
                vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &lec, lep.data());
                for (const auto& e : lep) {
                    if (std::strcmp(e.extensionName, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) == 0) {
                        has_val_features_ext = true;
                        break;
                    }
                }
            }
            if (enable_sync_validation && has_val_features_ext) {
                iexts.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            }
        }

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "openrr-vk-direct-bench";
        app.apiVersion = VK_API_VERSION_1_3;

        VkDebugUtilsMessengerCreateInfoEXT dci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dci.pfnUserCallback = debug_cb;

        VkValidationFeatureEnableEXT sync_enables[] = {VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
        VkValidationFeaturesEXT vf{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
        vf.enabledValidationFeatureCount = 1;
        vf.pEnabledValidationFeatures = sync_enables;

        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = uint32_t(layers.size());
        ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
        ici.enabledExtensionCount = uint32_t(iexts.size());
        ici.ppEnabledExtensionNames = iexts.empty() ? nullptr : iexts.data();
        if (!iexts.empty()) {
            ici.pNext = &dci;
            if (enable_validation && enable_sync_validation && has_val_features_ext) {
                dci.pNext = &vf;
                sync_validation_active = true;
            }
        }
        vk_check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

        if (!iexts.empty()) {
            auto create_dbg = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(inst, "vkCreateDebugUtilsMessengerEXT"));
            if (create_dbg) vk_check(create_dbg(inst, &dci, nullptr, &dbg), "vkCreateDebugUtilsMessengerEXT");
        }

        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        require(n > 0, "no Vulkan physical devices");
        std::vector<VkPhysicalDevice> pds(n);
        vkEnumeratePhysicalDevices(inst, &n, pds.data());
        for (int pass = 0; pass < 3 && !pd; ++pass) {
            for (auto p : pds) {
                VkPhysicalDeviceProperties pp{};
                vkGetPhysicalDeviceProperties(p, &pp);
                if ((pass == 0 && pp.vendorID == 0x1002 && pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ||
                    (pass == 1 && pp.vendorID == 0x1002) ||
                    (pass == 2)) {
                    pd = p;
                    gpu_name = pp.deviceName;
                    ts_ns = pp.limits.timestampPeriod;
                    break;
                }
            }
        }
        require(pd != VK_NULL_HANDLE, "no suitable Vulkan physical device");
        vkGetPhysicalDeviceMemoryProperties(pd, &memp);

        uint32_t dec = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &dec, nullptr);
        std::vector<VkExtensionProperties> dexts(dec);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &dec, dexts.data());
        for (const auto& e : dexts)
            if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) has_mem_budget = true;

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
        for (uint32_t i = 0; i < nq; ++i) {
            if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && gfx_fam == UINT32_MAX) gfx_fam = i;
            else if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && comp_fam == UINT32_MAX) comp_fam = i;
        }
        require(gfx_fam != UINT32_MAX, "no graphics queue family");

        float prio[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo qci[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO},
                                          {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
        qci[0].queueFamilyIndex = gfx_fam;
        qci[0].queueCount = 1;
        qci[0].pQueuePriorities = &prio[0];
        qci[1].queueFamilyIndex = comp_fam;
        qci[1].queueCount = 1;
        qci[1].pQueuePriorities = &prio[1];

        VkPhysicalDeviceVulkan13Features g13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        g13.dynamicRendering = VK_TRUE;
        g13.synchronization2 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features g12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &g13};
        g12.timelineSemaphore = VK_TRUE;
        g12.descriptorIndexing = VK_TRUE;
        VkPhysicalDeviceFeatures gcore{};
        gcore.samplerAnisotropy = VK_TRUE;

        VkDeviceCreateInfo game{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &g12};
        game.queueCreateInfoCount = (comp_fam != UINT32_MAX) ? 2u : 1u;
        game.pQueueCreateInfos = qci;
        game.pEnabledFeatures = &gcore;

        VkDeviceCreateInfo mine{};
        void* setup = nullptr;
        require(procs.api5.PrepareVkDevice(pd, &game, &mine, &setup) == ONR_RR_OK,
                "PrepareVkDevice failed: " + procs.last_err());
        const VkResult cr = vkCreateDevice(pd, &mine, nullptr, &dev);
        const int32_t frc = procs.api5.FinishVkDevice(setup, cr == VK_SUCCESS ? dev : nullptr, &rt_fam, &rt_idx);
        vk_check(cr, "vkCreateDevice");
        require(frc == ONR_RR_OK, "FinishVkDevice failed");

        vkGetDeviceQueue(dev, gfx_fam, 0, &q_gfx);
        if (comp_fam != UINT32_MAX) vkGetDeviceQueue(dev, comp_fam, 0, &q_comp);
    }

    uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) const {
        for (uint32_t i = 0; i < memp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (memp.memoryTypes[i].propertyFlags & want) == want) return i;
        throw std::runtime_error("no matching Vulkan memory type");
    }

    uint64_t process_vram_bytes() const {
        if (!has_mem_budget) return 0;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vkGetPhysicalDeviceMemoryProperties2(pd, &mp);
        uint64_t used = 0;
        for (uint32_t i = 0; i < mp.memoryProperties.memoryHeapCount; ++i)
            if (mp.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                used += mb.heapUsage[i];
        return used;
    }

    Buf make_buf(VkDeviceSize sz, VkBufferUsageFlags usage, bool host) const {
        Buf b;
        b.size = sz;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = std::max<VkDeviceSize>(sz, 16);
        bci.usage = usage;
        vk_check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type(req.memoryTypeBits,
                                       host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk_check(vkAllocateMemory(dev, &mai, nullptr, &b.mem), "vkAllocateMemory(buf)");
        vk_check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
        if (host) vk_check(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
        return b;
    }

    void destroy_buf(Buf& b) const {
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = {};
    }

    Img make_img(uint32_t w, uint32_t h, VkFormat fmt, uint32_t bpp, VkImageUsageFlags usage,
                 VkImageLayout rest, bool concurrent, bool create_view = true) const {
        Img im;
        im.fmt = fmt;
        im.w = w;
        im.h = h;
        im.bpp = bpp;
        im.layout = rest;
        im.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (fmt == VK_FORMAT_D32_SFLOAT) im.aspect = im.copy_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            im.aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            im.copy_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        }
        const uint32_t fams[2] = {gfx_fam, comp_fam};
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = im.usage;
        if (concurrent && comp_fam != UINT32_MAX) {
            ci.sharingMode = VK_SHARING_MODE_CONCURRENT;
            ci.queueFamilyIndexCount = 2;
            ci.pQueueFamilyIndices = fams;
        }
        vk_check(vkCreateImage(dev, &ci, nullptr, &im.img), "vkCreateImage");
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, im.img, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk_check(vkAllocateMemory(dev, &mai, nullptr, &im.mem), "vkAllocateMemory(img)");
        vk_check(vkBindImageMemory(dev, im.img, im.mem, 0), "vkBindImageMemory");
        if (create_view) {
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.image = im.img;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = fmt;
            vci.subresourceRange = {im.copy_aspect, 0, 1, 0, 1};
            vk_check(vkCreateImageView(dev, &vci, nullptr, &im.view), "vkCreateImageView");
        }
        im.desc = OnrRrVkImage{reinterpret_cast<uint64_t>(im.img),
                               reinterpret_cast<uint64_t>(im.view),
                               uint32_t(fmt), w, h, 0, 0, uint32_t(im.usage)};
        return im;
    }

    void destroy_img(Img& im) const {
        if (im.view) vkDestroyImageView(dev, im.view, nullptr);
        if (im.img) vkDestroyImage(dev, im.img, nullptr);
        if (im.mem) vkFreeMemory(dev, im.mem, nullptr);
        im = {};
    }

    static void img_barrier(VkCommandBuffer cb, const Img& im, VkImageLayout from, VkImageLayout to) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = im.img;
        b.subresourceRange = {im.aspect, 0, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cb, &di);
    }

    void shutdown() {
        if (dev) {
            vkDeviceWaitIdle(dev);
            if (rt && rt->NotifyDevDestroyed) rt->NotifyDevDestroyed(dev);
            vkDestroyDevice(dev, nullptr);
            dev = VK_NULL_HANDLE;
        }
        if (dbg && inst) {
            auto destroy_dbg = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(inst, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy_dbg) destroy_dbg(inst, dbg, nullptr);
            dbg = VK_NULL_HANDLE;
        }
        if (inst) {
            vkDestroyInstance(inst, nullptr);
            inst = VK_NULL_HANDLE;
        }
    }
};

// Synthesizes deterministic, non-trivial multi-frame HDR G-buffer data into host staging memory.
void synth_guides(uint8_t* base, VkDeviceSize stride, uint32_t w, uint32_t h, int frame_idx) {
    const float phase = float(frame_idx) * 0.25f;
    auto* col = reinterpret_cast<uint16_t*>(base + stride * 0);
    auto* alb = reinterpret_cast<uint8_t*>(base + stride * 1);
    auto* spc = reinterpret_cast<uint8_t*>(base + stride * 2);
    auto* nrm = reinterpret_cast<uint16_t*>(base + stride * 3);
    auto* rgh = reinterpret_cast<uint16_t*>(base + stride * 4);
    auto* dep = reinterpret_cast<float*>(base + stride * 5);
    auto* mv  = reinterpret_cast<uint16_t*>(base + stride * 6);
    auto* hit = reinterpret_cast<uint16_t*>(base + stride * 7);
    auto* dof = reinterpret_cast<float*>(base + stride * 8);

    const float inv_w = 1.0f / float(std::max(w, 1u));
    const float inv_h = 1.0f / float(std::max(h, 1u));
    for (uint32_t y = 0; y < h; ++y) {
        const float v = float(y) * inv_h;
        for (uint32_t x = 0; x < w; ++x) {
            const float u = float(x) * inv_w;
            const size_t p = size_t(y) * w + x;
            const float dx = u - (0.45f + 0.03f * std::sin(phase));
            const float dy = v - (0.50f + 0.02f * std::cos(phase));
            const float r2 = dx * dx + dy * dy;
            const bool sphere = r2 < 0.055f;
            const float check = (((x >> 4) + (y >> 4) + frame_idx) & 1) ? 0.85f : 0.25f;
            const float glow = sphere ? (2.5f * std::exp(-r2 * 40.0f) + 0.4f) : (0.15f + 0.6f * u * check);
            const float cr = glow * (sphere ? 1.3f : 0.8f);
            const float cg = glow * (sphere ? 0.9f : 1.0f);
            const float cb = glow * (sphere ? 0.5f : 1.2f);
            col[p * 4 + 0] = f2h(cr);
            col[p * 4 + 1] = f2h(cg);
            col[p * 4 + 2] = f2h(cb);
            col[p * 4 + 3] = f2h(1.0f);

            alb[p * 4 + 0] = uint8_t(std::clamp(int((sphere ? 0.7f : check) * 255.0f), 0, 255));
            alb[p * 4 + 1] = uint8_t(std::clamp(int((0.3f + 0.5f * v) * 255.0f), 0, 255));
            alb[p * 4 + 2] = uint8_t(std::clamp(int((0.2f + 0.6f * u) * 255.0f), 0, 255));
            alb[p * 4 + 3] = 255;

            spc[p * 4 + 0] = sphere ? 200 : 40;
            spc[p * 4 + 1] = sphere ? 180 : 40;
            spc[p * 4 + 2] = sphere ? 160 : 40;
            spc[p * 4 + 3] = 255;

            const float nx = sphere ? dx * 3.5f : 0.0f;
            const float ny = sphere ? dy * 3.5f : 1.0f;
            const float nz = sphere ? std::sqrt(std::max(0.01f, 1.0f - nx * nx - ny * ny)) : 0.1f;
            const float inv_l = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            nrm[p * 4 + 0] = f2h(nx * inv_l);
            nrm[p * 4 + 1] = f2h(ny * inv_l);
            nrm[p * 4 + 2] = f2h(nz * inv_l);
            nrm[p * 4 + 3] = f2h(sphere ? 0.15f : 0.55f);

            rgh[p] = f2h(sphere ? 0.15f : 0.55f);
            dep[p] = sphere ? (2.0f + 1.5f * r2) : (5.0f + 15.0f * (1.0f - v));
            mv[p * 2 + 0] = f2h(-0.002f * std::cos(phase));
            mv[p * 2 + 1] = f2h(0.0015f * std::sin(phase));
            hit[p] = f2h(sphere ? 1.5f : 8.0f);
            dof[p] = sphere ? 0.1f : 0.6f;
        }
    }
}

void fill_frame_common(OnrRrFrame& fr, uint32_t rw, uint32_t rh, int f, bool reset,
                       const Img tex[8], const Img& out, const Img* dof_img = nullptr) {
    fr = {};
    fr.size = sizeof(fr);
    fr.render_width = rw;
    fr.render_height = rh;
    static const float jx[8] = {-0.25f, 0.25f, -0.125f, 0.375f, -0.375f, 0.125f, -0.0625f, 0.4375f};
    static const float jy[8] = {-0.1667f, 0.3333f, -0.3333f, 0.1667f, 0.0f, -0.25f, 0.25f, -0.0833f};
    fr.jitter_x = jx[f & 7];
    fr.jitter_y = jy[f & 7];
    fr.mv_scale_x = float(rw);
    fr.mv_scale_y = float(rh);
    for (int i = 0; i < 16; ++i) fr.world_to_view[i] = fr.view_to_clip[i] = (i % 5 == 0) ? 1.0f : 0.0f;
    // Simple perspective projection matrix (row-major)
    fr.view_to_clip[0] = 1.0f;
    fr.view_to_clip[5] = 1.0f;
    fr.view_to_clip[10] = 1.0001f;
    fr.view_to_clip[11] = 1.0f;
    fr.view_to_clip[14] = -0.1f;
    fr.view_to_clip[15] = 0.0f;
    if (reset) fr.flags |= ONR_RR_FRAME_RESET;

    OnrRrTexture* dst[8] = {&fr.color, &fr.diffuse_albedo, &fr.specular_albedo, &fr.normals,
                            &fr.roughness, &fr.depth, &fr.motion, &fr.specular_hit_distance};
    for (int i = 0; i < 8; ++i) *dst[i] = OnrRrTexture{const_cast<OnrRrVkImage*>(&tex[i].desc), uint32_t(tex[i].layout), 0, 0};
    fr.output = OnrRrTexture{const_cast<OnrRrVkImage*>(&out.desc), uint32_t(out.layout), 0, 0};
    if (dof_img) {
        fr.depth_of_field_guide = OnrRrTexture{const_cast<OnrRrVkImage*>(&dof_img->desc), uint32_t(dof_img->layout), 0, 0};
    }
}

const char* mode_to_env(const std::string& mode) {
    if (mode == "default") return "";
    if (mode == "full-copy") return "0";
    if (mode == "input-only") return "in";
    if (mode == "output-only") return "out";
    if (mode == "both-direct") return "1";
    throw std::runtime_error("unknown mode: " + mode);
}

struct ModeResult {
    std::string mode;
    std::vector<std::vector<uint16_t>> outputs;
    OnrRrDirectStatus status{};
    double host_mean_ms = 0.0;
    double host_p50_ms = 0.0;
    double host_p95_ms = 0.0;
    float rt_raw_p50 = 0.0f;
    float rt_raw_p95 = 0.0f;
    float rt_clean_avg = 0.0f;
    uint64_t proc_vram_before = 0;
    uint64_t proc_vram_peak = 0;
};

struct Config {
    std::wstring dll_path;
    std::wstring data_dir;
    std::wstring dlssd_path;
    std::wstring log_dir;
    std::wstring cache_dir;
    uint32_t rw = 1280, rh = 720;
    uint32_t ow = 1920, oh = 1080;
    int fast_mode = 1;
    int frames = 12;
    int warmup = 16;
    int iters = 60;
    int abba = 0;
    bool validation = false;
    bool sync_validation = true;
    bool stress = false;
    bool bench = false;
    std::vector<std::string> modes = {"full-copy", "default", "input-only", "output-only", "both-direct"};
};

void set_env_var(const char* name, const char* value) {
    _putenv_s(name, value ? value : "");
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), int(s.size()), nullptr, 0);
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), int(s.size()), w.data(), n);
    return w;
}

void* create_ready_ctx(const VkHostEnv& env, const RuntimeProcs& rt, const Config& cfg,
                       uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                       const std::wstring& log_path,
                       VkCommandBuffer cb, VkFence fence,
                       const Img tex[8], const Img& out) {
    OnrRrVkDevice vkd{sizeof(vkd), VK_API_VERSION_1_3, env.inst, env.pd, env.dev, env.rt_fam, env.rt_idx};
    OnrRrCreateInfo ci{sizeof(ci), ONR_RR_MODE_FAST, nullptr, rw, rh, ow, oh,
                       cfg.dlssd_path.c_str(),
                       cfg.cache_dir.empty() ? nullptr : cfg.cache_dir.c_str(),
                       cfg.data_dir.c_str(),
                       log_path.c_str(),
                       ONR_RR_BACKEND_CHOICE_AUTO, &vkd, 0};
    void* ctx = nullptr;
    require(rt.api5.v4.v3.v2.v1.Create(&ci, &ctx) == ONR_RR_OK && ctx,
            "Create failed: " + rt.last_err());
    uint32_t backend = 0;
    rt.api5.v4.GetBackend(ctx, &backend);
    require(backend == ONR_RR_BACKEND_VULKAN_HOST, "backend is not VULKAN_HOST");
    if (cfg.fast_mode > 0 && rt.SetFastMode) rt.SetFastMode(ctx, cfg.fast_mode);

    const auto t0 = std::chrono::steady_clock::now();
    OnrRrInfo info{sizeof(info)};
    for (;;) {
        vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer(ready)");
        if (rt.NotifyReset) rt.NotifyReset(cb);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(ready)");
        OnrRrFrame fr{};
        fill_frame_common(fr, rw, rh, 0, true, tex, out);
        require(rt.api5.RecordVk(ctx, &fr, cb) == ONR_RR_OK, "RecordVk(ready) failed: " + rt.last_err());
        vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(ready)");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk_check(vkQueueSubmit(env.q_gfx, 1, &si, fence), "vkQueueSubmit(ready)");
        vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(ready)");
        vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(ready)");

        rt.api5.v4.v3.v2.v1.GetInfo(ctx, &info);
        if (info.state == ONR_RR_STATE_FAILED)
            throw std::runtime_error(std::string("runtime failed while building: ") + info.message);
        const bool net_ok = (info.state == ONR_RR_STATE_READY && info.frames > 0);
        int32_t fm = 0;
        if (cfg.fast_mode > 0 && rt.GetFastMode) {
            fm = rt.GetFastMode(ctx);
            if (fm == 3) throw std::runtime_error("fast mode failed (GetFastMode=3)");
        }
        const bool fm_ok = (cfg.fast_mode == 0) || (cfg.fast_mode == 1 && fm == 1) || (cfg.fast_mode == 2 && fm == 4);
        if (net_ok && fm_ok) break;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(5))
            throw std::runtime_error("timed out waiting for network/fast mode ready");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return ctx;
}

ModeResult run_mode(const VkHostEnv& env, const RuntimeProcs& rt, const Config& cfg,
                    const std::string& mode, bool capture_frames, bool do_bench,
                    const std::vector<std::vector<uint16_t>>* ref_outputs) {
    set_env_var("ONR_RR_DIRECT", mode_to_env(mode));
    set_env_var("ONR_RR_DIRECT_GUIDES", "");
    set_env_var("ONR_RR_SMALL_VIEWS", "");

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = env.gfx_fam;
    VkCommandPool pool = VK_NULL_HANDLE;
    vk_check(vkCreateCommandPool(env.dev, &pci, nullptr, &pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(env.dev, &cai, &cb), "vkAllocateCommandBuffers");
    if (rt.NotifyAlloc) {
        void* p = cb;
        rt.NotifyAlloc(env.dev, reinterpret_cast<void*>(pool), 1, &p);
    }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vk_check(vkCreateFence(env.dev, &fci, nullptr, &fence), "vkCreateFence");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    vk_check(vkCreateQueryPool(env.dev, &qpi, nullptr, &qp), "vkCreateQueryPool");

    const VkFormat fmts[8] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R32_SFLOAT,
                              VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16_SFLOAT};
    const uint32_t bpps[8] = {8, 4, 4, 8, 2, 4, 4, 2};
    Img tex[8];
    for (int i = 0; i < 8; ++i)
        tex[i] = env.make_img(cfg.rw, cfg.rh, fmts[i], bpps[i], VK_IMAGE_USAGE_SAMPLED_BIT,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
    Img out = env.make_img(cfg.ow, cfg.oh, VK_FORMAT_R16G16B16A16_SFLOAT, 8,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, false);
    const VkDeviceSize stride = VkDeviceSize(cfg.rw) * cfg.rh * 8;
    Buf up = env.make_buf(stride * 9, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    Buf rb = env.make_buf(VkDeviceSize(cfg.ow) * cfg.oh * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

    auto upload_frame = [&](int fidx) {
        synth_guides(static_cast<uint8_t*>(up.map), stride, cfg.rw, cfg.rh, fidx);
        vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer(up)");
        if (rt.NotifyReset) rt.NotifyReset(cb);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(up)");
        for (int i = 0; i < 8; ++i) {
            VkHostEnv::img_barrier(cb, tex[i], fidx < 0 ? VK_IMAGE_LAYOUT_UNDEFINED : tex[i].layout,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy r{};
            r.bufferOffset = stride * i;
            r.imageSubresource = {tex[i].copy_aspect, 0, 0, 1};
            r.imageExtent = {cfg.rw, cfg.rh, 1};
            vkCmdCopyBufferToImage(cb, up.buf, tex[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
            VkHostEnv::img_barrier(cb, tex[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, tex[i].layout);
        }
        if (fidx < 0) VkHostEnv::img_barrier(cb, out, VK_IMAGE_LAYOUT_UNDEFINED, out.layout);
        vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(up)");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk_check(vkQueueSubmit(env.q_gfx, 1, &si, fence), "vkQueueSubmit(up)");
        vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(up)");
        vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(up)");
    };

    upload_frame(-1);

    ModeResult res;
    res.mode = mode;
    res.proc_vram_before = env.process_vram_bytes();
    res.proc_vram_peak = res.proc_vram_before;

    const std::wstring log_path = (fs::path(cfg.log_dir) / utf8_to_wide("openrr_" + mode + ".log")).wstring();
    void* ctx = create_ready_ctx(env, rt, cfg, cfg.rw, cfg.rh, cfg.ow, cfg.oh, log_path, cb, fence, tex, out);
    // Align temporal frame phase (frame_=0, fresh_=true) so every mode executes the identical sh_enc/sh_a/sh_b sequence.
    if (rt.Diagnostic) require(rt.Diagnostic(ctx, 2, nullptr) == ONR_RR_OK, "OnrRrDiagnostic(align_phase) failed");
    res.proc_vram_peak = std::max(res.proc_vram_peak, env.process_vram_bytes());

    auto run_one = [&](int fidx, bool reset, bool readback, double* out_host_ms) {
        if (capture_frames) upload_frame(fidx);
        vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer(run)");
        if (rt.NotifyReset) rt.NotifyReset(cb);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(run)");
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
        OnrRrFrame fr{};
        fill_frame_common(fr, cfg.rw, cfg.rh, fidx, reset, tex, out);
        require(rt.api5.RecordVk(ctx, &fr, cb) == ONR_RR_OK, "RecordVk failed: " + rt.last_err());
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
        if (readback) {
            VkHostEnv::img_barrier(cb, out, out.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {cfg.ow, cfg.oh, 1};
            vkCmdCopyImageToBuffer(cb, out.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &r);
            VkHostEnv::img_barrier(cb, out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out.layout);
        }
        vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(run)");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk_check(vkQueueSubmit(env.q_gfx, 1, &si, fence), "vkQueueSubmit(run)");
        vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(run)");
        vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(run)");
        res.proc_vram_peak = std::max(res.proc_vram_peak, env.process_vram_bytes());
        if (out_host_ms) {
            uint64_t ts[2]{};
            vk_check(vkGetQueryPoolResults(env.dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                     "vkGetQueryPoolResults");
            *out_host_ms = double(ts[1] - ts[0]) * env.ts_ns * 1e-6;
        }
    };

    if (capture_frames) {
        std::printf("\n=== Mode: %s (ONR_RR_DIRECT=%s, %ux%u -> %ux%u, fast=%d, %d frames) ===\n",
                    mode.c_str(), mode_to_env(mode), cfg.rw, cfg.rh, cfg.ow, cfg.oh, cfg.fast_mode, cfg.frames);
        res.outputs.resize(size_t(cfg.frames));
        for (int f = 0; f < cfg.frames; ++f) {
            double hms = 0.0;
            run_one(f, f == 0, true, &hms);
            const size_t n16 = size_t(cfg.ow) * cfg.oh * 4;
            res.outputs[size_t(f)].resize(n16);
            std::memcpy(res.outputs[size_t(f)].data(), rb.map, n16 * sizeof(uint16_t));
            OnrRrDirectStatus ds{sizeof(ds)};
            if (rt.GetDirectStatus) rt.GetDirectStatus(ctx, &ds);
            res.status = ds;
            const std::vector<uint16_t>* ref = (ref_outputs && size_t(f) < ref_outputs->size()) ? &(*ref_outputs)[size_t(f)] : nullptr;
            const CompareStats cs = compare_half_frames(res.outputs[size_t(f)], ref);
            std::printf("  frame %2d: host=%.3f ms  direct_in=%u(mask=0x%x) direct_out=%u(ds=%u)  hash=%016llx  non_finite=%llu  diff_bits=%llu  max_ulp=%d  fb_in='%s' fb_out='%s'\n",
                        f, hms, ds.direct_in_active, ds.direct_in_views_mask, ds.direct_out_active, ds.direct_out_downsample,
                        static_cast<unsigned long long>(cs.hash),
                        static_cast<unsigned long long>(cs.non_finite),
                        static_cast<unsigned long long>(cs.diff_bits),
                        cs.max_ulp, ds.fallback_in, ds.fallback_out);
            require(cs.non_finite == 0, mode + " frame " + std::to_string(f) + ": non-finite output detected");
            if (ref) {
                require(cs.diff_bits == 0 && cs.max_ulp == 0,
                        mode + " frame " + std::to_string(f) + ": 0-ULP mismatch vs full-copy (diff_bits=" +
                        std::to_string(cs.diff_bits) + ", max_ulp=" + std::to_string(cs.max_ulp) + ")");
            }
            // Verify expected path hit
            if (mode == "default") {
                require(ds.direct_in_active == 1 && (ds.direct_in_views_mask & 0xFFu) == 0xFFu &&
                        ds.direct_out_active == 1 && ds.direct_out_downsample == 1,
                        "default mode did not hit expected both-direct direct_in=1(0xff) direct_out=1(ds=1)");
            } else if (mode == "full-copy") {
                require(ds.direct_in_active == 0 && ds.direct_out_active == 0, "full-copy unexpectedly hit direct path");
            } else if (mode == "input-only") {
                require(ds.direct_in_active == 1 && (ds.direct_in_views_mask & 0xFFu) == 0xFFu && ds.direct_out_active == 0,
                        "input-only did not hit expected direct_in=1(0xff) direct_out=0");
            } else if (mode == "output-only") {
                require(ds.direct_in_active == 0 && ds.direct_out_active == 1 && ds.direct_out_downsample == 1,
                        "output-only did not hit expected direct_in=0 direct_out=1(ds=1)");
            } else if (mode == "both-direct") {
                require(ds.direct_in_active == 1 && (ds.direct_in_views_mask & 0xFFu) == 0xFFu &&
                        ds.direct_out_active == 1 && ds.direct_out_downsample == 1,
                        "both-direct did not hit expected direct_in=1(0xff) direct_out=1(ds=1)");
            }
        }
    }

    if (do_bench) {
        upload_frame(0);
        for (int i = 0; i < cfg.warmup; ++i) run_one(i & 7, i == 0, false, nullptr);
        std::vector<double> samples;
        samples.reserve(size_t(cfg.iters));
        for (int i = 0; i < cfg.iters; ++i) {
            double hms = 0.0;
            run_one((cfg.warmup + i) & 7, false, false, &hms);
            samples.push_back(hms);
        }
        std::vector<double> sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        res.host_mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) / double(samples.size());
        res.host_p50_ms = sorted[(sorted.size() - 1) * 50 / 100];
        res.host_p95_ms = sorted[(sorted.size() - 1) * 95 / 100];
        if (rt.GetGpuTiming) {
            float rl = 0, cl = 0;
            rt.GetGpuTiming(ctx, &rl, &res.rt_raw_p50, &res.rt_raw_p95, &cl, &res.rt_clean_avg);
        }
        OnrRrDirectStatus ds{sizeof(ds)};
        if (rt.GetDirectStatus) rt.GetDirectStatus(ctx, &ds);
        res.status = ds;
    }

    const double mb = 1.0 / (1024.0 * 1024.0);
    std::printf("  [VRAM %s] live=%.1f MB peak=%.1f MB (guides=%.1f out16=%.1f vinput=%.1f voutput=%.1f) proc_delta=%.1f MB\n",
                mode.c_str(),
                double(res.status.self_vram_bytes) * mb,
                double(res.status.peak_self_vram_bytes) * mb,
                double(res.status.guides_bytes) * mb,
                double(res.status.out16_bytes) * mb,
                double(res.status.vinput_bytes) * mb,
                double(res.status.voutput_bytes) * mb,
                res.proc_vram_peak >= res.proc_vram_before ? double(res.proc_vram_peak - res.proc_vram_before) * mb : 0.0);
    if (do_bench) {
        std::printf("  [TIMING %s] host_mean=%.3f ms host_p50=%.3f ms host_p95=%.3f ms | rt_raw_p50=%.3f rt_raw_p95=%.3f rt_clean_avg=%.3f ms\n",
                    mode.c_str(), res.host_mean_ms, res.host_p50_ms, res.host_p95_ms,
                    res.rt_raw_p50, res.rt_raw_p95, res.rt_clean_avg);
    }

    vkDeviceWaitIdle(env.dev);
    vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer(end)");
    if (rt.NotifyReset) rt.NotifyReset(cb);
    rt.api5.v4.v3.v2.v1.Destroy(ctx);
    vkDestroyQueryPool(env.dev, qp, nullptr);
    vkDestroyFence(env.dev, fence, nullptr);
    if (rt.NotifyPoolDestroyed) rt.NotifyPoolDestroyed(env.dev, reinterpret_cast<void*>(pool));
    vkDestroyCommandPool(env.dev, pool, nullptr);
    env.destroy_buf(up);
    env.destroy_buf(rb);
    for (int i = 0; i < 8; ++i) env.destroy_img(tex[i]);
    env.destroy_img(out);
    return res;
}

// Comprehensive stress suite for a given mode:
//  S1: Deferred submit + 64-slot saturation (65th -> ONR_RR_BUSY) + out-of-order submit + discard/re-record + pool reset recovery
//  S2: Negative / fallback contracts (non-GENERAL output, missing STORAGE_BIT, non-RGBA16F output, input/output alias, D32_SFLOAT depth)
//  S3: DRS resize churn (85% <-> 100%) & descriptor pool stress
//  S4: SECOND + CHURN + DOF concurrent dual-queue (gfx + async compute) with destroy-before-submit
void run_stress_for_mode(const VkHostEnv& env, const RuntimeProcs& rt, const Config& cfg, const std::string& mode) {
    std::printf("\n=== Stress Suite: %s (ONR_RR_DIRECT=%s) ===\n", mode.c_str(), mode_to_env(mode));
    set_env_var("ONR_RR_DIRECT", mode_to_env(mode));
    set_env_var("ONR_RR_DIRECT_GUIDES", "");
    set_env_var("ONR_RR_SMALL_VIEWS", "1");

    const uint32_t rw = cfg.rw, rh = cfg.rh, ow = cfg.ow, oh = cfg.oh;
    const uint32_t ow2 = 960, oh2 = 540;
    const uint32_t rw2 = 640, rh2 = 360;

    const VkFormat fmts[8] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R32_SFLOAT,
                              VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16_SFLOAT};
    const uint32_t bpps[8] = {8, 4, 4, 8, 2, 4, 4, 2};
    Img tex[8], tex2[8], dof_img, d32_img;
    for (int i = 0; i < 8; ++i) {
        tex[i] = env.make_img(rw, rh, fmts[i], bpps[i], VK_IMAGE_USAGE_SAMPLED_BIT,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
        tex2[i] = env.make_img(rw2, rh2, fmts[i], bpps[i], VK_IMAGE_USAGE_SAMPLED_BIT,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
    }
    dof_img = env.make_img(rw, rh, VK_FORMAT_R32_SFLOAT, 4, VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
    d32_img = env.make_img(rw, rh, VK_FORMAT_D32_SFLOAT, 4,
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, false);
    Img out = env.make_img(ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, 8,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_GENERAL, false);
    Img out2 = env.make_img(ow2, oh2, VK_FORMAT_R16G16B16A16_SFLOAT, 8,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_GENERAL, true);
    Img out_nogen = env.make_img(ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, 8,
                                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, false);
    Img out_nostorage = env.make_img(ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, 8,
                                     VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_GENERAL, false);
    Img out_rgba8 = env.make_img(ow, oh, VK_FORMAT_R8G8B8A8_UNORM, 4,
                                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_GENERAL, false);
    Img alias_img = env.make_img(ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, 8,
                                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_GENERAL, false);

    const VkDeviceSize stride = VkDeviceSize(rw) * rh * 8;
    Buf up = env.make_buf(stride * 9, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    synth_guides(static_cast<uint8_t*>(up.map), stride, rw, rh, 0);

    // Primary command pool with 72 command buffers (for 64-slot saturation + deferred submit)
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = env.gfx_fam;
    VkCommandPool pool = VK_NULL_HANDLE;
    vk_check(vkCreateCommandPool(env.dev, &pci, nullptr, &pool), "vkCreateCommandPool(stress)");
    std::vector<VkCommandBuffer> cbs(72);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = uint32_t(cbs.size());
    vk_check(vkAllocateCommandBuffers(env.dev, &cai, cbs.data()), "vkAllocateCommandBuffers(72)");
    if (rt.NotifyAlloc) {
        std::vector<void*> vp(cbs.size());
        for (size_t i = 0; i < cbs.size(); ++i) vp[i] = cbs[i];
        rt.NotifyAlloc(env.dev, reinterpret_cast<void*>(pool), uint32_t(vp.size()), vp.data());
    }

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE, fence2 = VK_NULL_HANDLE;
    vk_check(vkCreateFence(env.dev, &fci, nullptr, &fence), "vkCreateFence");
    vk_check(vkCreateFence(env.dev, &fci, nullptr, &fence2), "vkCreateFence2");

    // Initialize all images to their resting layouts & upload data
    {
        VkCommandBuffer cb = cbs[0];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(init)");
        for (int i = 0; i < 8; ++i) {
            VkHostEnv::img_barrier(cb, tex[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy r{};
            r.bufferOffset = stride * i;
            r.imageSubresource = {tex[i].copy_aspect, 0, 0, 1};
            r.imageExtent = {rw, rh, 1};
            vkCmdCopyBufferToImage(cb, up.buf, tex[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
            VkHostEnv::img_barrier(cb, tex[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, tex[i].layout);

            VkHostEnv::img_barrier(cb, tex2[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy r2{};
            r2.bufferOffset = stride * i;
            r2.bufferRowLength = rw;
            r2.imageSubresource = {tex2[i].copy_aspect, 0, 0, 1};
            r2.imageExtent = {rw2, rh2, 1};
            vkCmdCopyBufferToImage(cb, up.buf, tex2[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r2);
            VkHostEnv::img_barrier(cb, tex2[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, tex2[i].layout);
        }
        // Upload dof & d32
        VkHostEnv::img_barrier(cb, dof_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        {
            VkBufferImageCopy r{};
            r.bufferOffset = stride * 8;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {rw, rh, 1};
            vkCmdCopyBufferToImage(cb, up.buf, dof_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        }
        VkHostEnv::img_barrier(cb, dof_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, dof_img.layout);

        VkHostEnv::img_barrier(cb, d32_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        {
            VkBufferImageCopy r{};
            r.bufferOffset = stride * 5;
            r.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            r.imageExtent = {rw, rh, 1};
            vkCmdCopyBufferToImage(cb, up.buf, d32_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        }
        VkHostEnv::img_barrier(cb, d32_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, d32_img.layout);

        for (Img* im : {&out, &out2, &out_nogen, &out_nostorage, &out_rgba8, &alias_img})
            VkHostEnv::img_barrier(cb, *im, VK_IMAGE_LAYOUT_UNDEFINED, im->layout);
        vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(init)");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk_check(vkQueueSubmit(env.q_gfx, 1, &si, fence), "vkQueueSubmit(init)");
        vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(init)");
        vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(init)");
    }

    const std::wstring log_path = (fs::path(cfg.log_dir) / utf8_to_wide("openrr_stress_" + mode + ".log")).wstring();
    void* ctx = create_ready_ctx(env, rt, cfg, rw, rh, ow, oh, log_path, cbs[0], fence, tex, out);

    // ---- S1: 64-slot deferred recording saturation + re-record + out-of-order submit + pool reset recovery ----
    {
        int ok_cnt = 0;
        int32_t busy_rc = ONR_RR_OK;
        for (size_t i = 0; i < 66; ++i) {
            vk_check(vkResetCommandBuffer(cbs[i], 0), "vkResetCommandBuffer(S1)");
            if (rt.NotifyReset) rt.NotifyReset(cbs[i]);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cbs[i], &bi), "vkBeginCommandBuffer(S1)");
            OnrRrFrame fr{};
            fill_frame_common(fr, rw, rh, int(i), i == 0, tex, out);
            const int32_t rc = rt.api5.RecordVk(ctx, &fr, cbs[i]);
            vk_check(vkEndCommandBuffer(cbs[i]), "vkEndCommandBuffer(S1)");
            if (rc == ONR_RR_OK) ++ok_cnt;
            else if (rc == ONR_RR_BUSY) { busy_rc = rc; break; }
            else throw std::runtime_error("S1 RecordVk unexpected error: " + std::to_string(rc) + " " + rt.last_err());
        }
        require(ok_cnt == 64 && busy_rc == ONR_RR_BUSY,
                "S1 expected 64 OK + 65th ONR_RR_BUSY, got ok=" + std::to_string(ok_cnt) + " rc=" + std::to_string(busy_rc));

        // Submit 4 deferred CBs out-of-order (indices 3, 1, 2, 0), discard 4..63 unsubmitted via pool reset!
        VkCommandBuffer batch[4] = {cbs[3], cbs[1], cbs[2], cbs[0]};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 4;
        si.pCommandBuffers = batch;
        vk_check(vkQueueSubmit(env.q_gfx, 1, &si, fence), "vkQueueSubmit(S1 deferred)");
        vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S1)");
        vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(S1)");

        // Reset entire pool -> retires all 64 slots cleanly
        vk_check(vkResetCommandPool(env.dev, pool, 0), "vkResetCommandPool(S1)");
        if (rt.NotifyPoolReset) rt.NotifyPoolReset(env.dev, reinterpret_cast<void*>(pool));

        // Re-record cbs[0] twice (discard first, submit second) + deferred-submit grave compaction + 8 frames
        {
            // Trigger buried resource retirement while CB0 is unsubmitted: record CB0 at rw x rh,
            // trigger DRS/buffer growth (or copy/direct switch) on CB1/CB2 so sweep(false) self-compacts
            // grave_ while CB0 is still unsubmitted, then submit CB0 -> CB1 -> CB2 in order.
            const uint32_t drs_w = (rw * 85 / 100) & ~1u;
            const uint32_t drs_h = (rh * 85 / 100) & ~1u;
            for (int k = 0; k < 3; ++k) {
                vk_check(vkResetCommandBuffer(cbs[size_t(k)], 0), "vkResetCommandBuffer(S1 grave)");
                if (rt.NotifyReset) rt.NotifyReset(cbs[size_t(k)]);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cbs[size_t(k)], &bi), "vkBeginCommandBuffer(S1 grave)");
                OnrRrFrame fr{};
                const uint32_t cw = (k == 1) ? drs_w : rw;
                const uint32_t ch = (k == 1) ? drs_h : rh;
                fill_frame_common(fr, cw, ch, k, k == 0, tex, out, k == 1 ? &dof_img : nullptr);
                require(rt.api5.RecordVk(ctx, &fr, cbs[size_t(k)]) == ONR_RR_OK, "S1 grave RecordVk failed: " + rt.last_err());
                vk_check(vkEndCommandBuffer(cbs[size_t(k)]), "vkEndCommandBuffer(S1 grave)");
            }
            // Discard cbs[2] without submitting, submit cbs[0] and cbs[1] (deferred!)
            VkCommandBuffer def_batch[2] = {cbs[0], cbs[1]};
            VkSubmitInfo sid{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sid.commandBufferCount = 2;
            sid.pCommandBuffers = def_batch;
            vk_check(vkQueueSubmit(env.q_gfx, 1, &sid, fence), "vkQueueSubmit(S1 grave deferred)");
            vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S1 grave)");
            vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(S1 grave)");
            for (int k = 0; k < 3; ++k) {
                vk_check(vkResetCommandBuffer(cbs[size_t(k)], 0), "vkResetCommandBuffer(S1 grave post)");
                if (rt.NotifyReset) rt.NotifyReset(cbs[size_t(k)]);
            }
        }
        for (int r = 0; r < 8; ++r) {
            vk_check(vkResetCommandBuffer(cbs[0], 0), "vkResetCommandBuffer(S1 post)");
            if (rt.NotifyReset) rt.NotifyReset(cbs[0]);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cbs[0], &bi), "vkBeginCommandBuffer(S1 post)");
            OnrRrFrame fr{};
            fill_frame_common(fr, rw, rh, r, r == 0, tex, out);
            require(rt.api5.RecordVk(ctx, &fr, cbs[0]) == ONR_RR_OK, "S1 post-recovery RecordVk failed: " + rt.last_err());
            vk_check(vkEndCommandBuffer(cbs[0]), "vkEndCommandBuffer(S1 post)");
            if (r == 0) continue; // intentionally discard & re-record
            VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si2.commandBufferCount = 1;
            si2.pCommandBuffers = &cbs[0];
            vk_check(vkQueueSubmit(env.q_gfx, 1, &si2, fence), "vkQueueSubmit(S1 post)");
            vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S1 post)");
            vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(S1 post)");
        }
        std::printf("  [PASS S1 %s] 64-slot saturation (65th=ONR_RR_BUSY), out-of-order deferred submit, grave-compaction survival, discard/re-record, pool-reset recovery\n",
                    mode.c_str());
    }

    // ---- S2: Fallback contracts & D32_SFLOAT depth & input/output aliasing (run under both-direct) ----
    if (mode == "both-direct") {
        auto run_case = [&](const char* label, OnrRrFrame& fr, uint32_t exp_din, uint32_t exp_dout) {
            vk_check(vkResetCommandBuffer(cbs[0], 0), "vkResetCommandBuffer(S2)");
            if (rt.NotifyReset) rt.NotifyReset(cbs[0]);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cbs[0], &bi), "vkBeginCommandBuffer(S2)");
            require(rt.api5.RecordVk(ctx, &fr, cbs[0]) == ONR_RR_OK, std::string("S2 ") + label + ": " + rt.last_err());
            vk_check(vkEndCommandBuffer(cbs[0]), "vkEndCommandBuffer(S2)");
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cbs[0];
            vk_check(vkQueueSubmit(env.q_gfx, 1, &si, fence), "vkQueueSubmit(S2)");
            vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S2)");
            vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(S2)");
            OnrRrDirectStatus ds{sizeof(ds)};
            if (rt.GetDirectStatus) rt.GetDirectStatus(ctx, &ds);
            std::printf("  [S2 %-22s] direct_in=%u direct_out=%u fb_in='%s' fb_out='%s'\n",
                        label, ds.direct_in_active, ds.direct_out_active, ds.fallback_in, ds.fallback_out);
            require(ds.direct_in_active == exp_din && ds.direct_out_active == exp_dout,
                    std::string("S2 ") + label + " unexpected direct state");
        };
        OnrRrFrame fr{};
        fill_frame_common(fr, rw, rh, 1, false, tex, out_nogen);
        run_case("out_layout_not_GENERAL", fr, 1, 0);

        fill_frame_common(fr, rw, rh, 2, false, tex, out_nostorage);
        run_case("out_no_STORAGE_BIT", fr, 1, 0);

        // Linear RGBA8_UNORM is supported by direct UAV output (CONTROL Resonant SDR linear direct path)
        fill_frame_common(fr, rw, rh, 3, false, tex, out_rgba8);
        run_case("out_format_RGBA8", fr, 1, 1);

        // Input/output alias test (color == output == alias_img in GENERAL)
        fill_frame_common(fr, rw, rh, 4, false, tex, alias_img);
        fr.color = OnrRrTexture{&alias_img.desc, uint32_t(alias_img.layout), 0, 0};
        run_case("input_output_alias", fr, 1, 0);

        // D32_SFLOAT depth in DEPTH_STENCIL_READ_ONLY_OPTIMAL
        fill_frame_common(fr, rw, rh, 5, false, tex, out);
        fr.depth = OnrRrTexture{&d32_img.desc, uint32_t(d32_img.layout), 0, 0};
        run_case("depth_D32_SFLOAT", fr, 1, 1);

        // DOF wide-path direct (both direct_in and direct_out active)
        fill_frame_common(fr, rw, rh, 6, false, tex, out, &dof_img);
        run_case("wide_DOF_direct", fr, 1, 1);

        // Negative cases: illegal input subrect exceeding image bounds or 16-bit origin must be rejected cleanly
        // without corrupting runtime state or triggering OOB copy/ingest.
        auto run_reject_case = [&](const char* label, OnrRrFrame& bad_fr) {
            vk_check(vkResetCommandBuffer(cbs[0], 0), "vkResetCommandBuffer(S2-neg)");
            if (rt.NotifyReset) rt.NotifyReset(cbs[0]);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cbs[0], &bi), "vkBeginCommandBuffer(S2-neg)");
            const int32_t rc = rt.api5.RecordVk(ctx, &bad_fr, cbs[0]);
            vk_check(vkEndCommandBuffer(cbs[0]), "vkEndCommandBuffer(S2-neg)");
            std::printf("  [S2 %-22s] rc=%d err='%s'\n", label, rc, rt.last_err().c_str());
            require(rc == ONR_RR_INVALID_ARGUMENT,
                    std::string("S2 ") + label + " expected ONR_RR_INVALID_ARGUMENT, got " + std::to_string(rc));
        };
        fill_frame_common(fr, rw, rh, 7, false, tex, out);
        fr.color.x = 64;
        run_reject_case("in_subrect_oob", fr);

        fill_frame_common(fr, rw, rh, 8, false, tex, out);
        fr.color.y = 70000;
        run_reject_case("in_subrect_origin16", fr);

        // Verify context stays healthy after rejected frames.
        fill_frame_common(fr, rw, rh, 9, false, tex, out);
        run_case("post_reject_recovery", fr, 1, 1);
    }

    // ---- S3: DRS churn (85% <-> 100%, 10 switches) ----
    {
        const uint32_t drs_w = (rw * 85 / 100) & ~1u;
        const uint32_t drs_h = (rh * 85 / 100) & ~1u;
        for (int i = 0; i < 12; ++i) {
            const uint32_t cw = (i & 1) ? drs_w : rw;
            const uint32_t ch = (i & 1) ? drs_h : rh;
            vk_check(vkResetCommandBuffer(cbs[0], 0), "vkResetCommandBuffer(S3)");
            if (rt.NotifyReset) rt.NotifyReset(cbs[0]);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cbs[0], &bi), "vkBeginCommandBuffer(S3)");
            OnrRrFrame fr{};
            fill_frame_common(fr, cw, ch, i, i == 0, tex, out);
            require(rt.api5.RecordVk(ctx, &fr, cbs[0]) == ONR_RR_OK, "S3 DRS RecordVk failed: " + rt.last_err());
            vk_check(vkEndCommandBuffer(cbs[0]), "vkEndCommandBuffer(S3)");
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cbs[0];
            vk_check(vkQueueSubmit(env.q_gfx, 1, &si, fence), "vkQueueSubmit(S3)");
            vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S3)");
            vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(S3)");
        }
        std::printf("  [PASS S3 %s] DRS churn (%ux%u <-> %ux%u, 12 frames)\n", mode.c_str(), rw, rh, drs_w, drs_h);
    }

    // ---- S4: SECOND + CHURN + DOF (dual-queue concurrent gfx + async compute, destroy-before-submit) ----
    if (env.comp_fam != UINT32_MAX && env.q_comp != VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo p2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        p2.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        p2.queueFamilyIndex = env.comp_fam;
        VkCommandPool pool2 = VK_NULL_HANDLE;
        vk_check(vkCreateCommandPool(env.dev, &p2, nullptr, &pool2), "vkCreateCommandPool(comp)");
        VkCommandBuffer cb2 = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo a2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        a2.commandPool = pool2;
        a2.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        a2.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(env.dev, &a2, &cb2), "vkAllocateCommandBuffers(comp)");
        if (rt.NotifyAlloc) {
            void* p = cb2;
            rt.NotifyAlloc(env.dev, reinterpret_cast<void*>(pool2), 1, &p);
        }

        auto make_ctx2_async = [&](uint32_t r2w, uint32_t r2h, void** out_ctx2, std::atomic<int>& state, std::string& err_out) {
            OnrRrVkDevice vkd{sizeof(vkd), VK_API_VERSION_1_3, env.inst, env.pd, env.dev, env.rt_fam, env.rt_idx};
            const std::wstring lp2 = (fs::path(cfg.log_dir) / utf8_to_wide("openrr_stress2_" + mode + ".log")).wstring();
            OnrRrCreateInfo c2{sizeof(c2), ONR_RR_MODE_FAST, nullptr, r2w, r2h, ow2, oh2,
                               cfg.dlssd_path.c_str(),
                               cfg.cache_dir.empty() ? nullptr : cfg.cache_dir.c_str(),
                               cfg.data_dir.c_str(), lp2.c_str(), ONR_RR_BACKEND_CHOICE_AUTO, &vkd, 0};
            if (rt.api5.v4.v3.v2.v1.Create(&c2, out_ctx2) != ONR_RR_OK) {
                err_out = rt.last_err();
                state = -1;
            } else {
                if (cfg.fast_mode > 0 && rt.SetFastMode) rt.SetFastMode(*out_ctx2, cfg.fast_mode);
                state = 1;
            }
        };

        void* ctx2 = nullptr;
        uint32_t cw = rw, ch = rh, sw2 = rw2, sh2 = rh2;
        for (int churn = 0; churn < 3; ++churn) {
            std::atomic<int> made{0};
            std::string made_err;
            std::thread maker([&] { make_ctx2_async(sw2, sh2, &ctx2, made, made_err); });
            struct JoinGuard {
                std::thread& t;
                ~JoinGuard() { if (t.joinable()) t.join(); }
            } maker_guard{maker};

            // Run concurrent primary (with DOF!) + secondary (on async compute queue) until both run >= 16 network frames
            uint32_t f1_base = 0, f2_base = 0;
            bool got_base = false;
            const auto t0 = std::chrono::steady_clock::now();
            for (int step = 0;; ++step) {
                vk_check(vkResetCommandBuffer(cbs[0], 0), "vkResetCommandBuffer(S4-1)");
                if (rt.NotifyReset) rt.NotifyReset(cbs[0]);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cbs[0], &bi), "vkBeginCommandBuffer(S4-1)");
                OnrRrFrame fr1{};
                fill_frame_common(fr1, cw, ch, step, step == 0, tex, out, &dof_img);
                require(rt.api5.RecordVk(ctx, &fr1, cbs[0]) == ONR_RR_OK, "S4 primary RecordVk: " + rt.last_err());
                vk_check(vkEndCommandBuffer(cbs[0]), "vkEndCommandBuffer(S4-1)");

                const bool run2 = (made.load() == 1 && ctx2 != nullptr);
                if (run2) {
                    vk_check(vkResetCommandBuffer(cb2, 0), "vkResetCommandBuffer(S4-2)");
                    if (rt.NotifyReset) rt.NotifyReset(cb2);
                    vk_check(vkBeginCommandBuffer(cb2, &bi), "vkBeginCommandBuffer(S4-2)");
                    OnrRrFrame fr2{};
                    fill_frame_common(fr2, sw2, sh2, step, step == 0, tex2, out2, nullptr);
                    require(rt.api5.RecordVk(ctx2, &fr2, cb2) == ONR_RR_OK, "S4 secondary RecordVk: " + rt.last_err());
                    vk_check(vkEndCommandBuffer(cb2), "vkEndCommandBuffer(S4-2)");

                    VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si2.commandBufferCount = 1;
                    si2.pCommandBuffers = &cb2;
                    vk_check(vkQueueSubmit(env.q_comp, 1, &si2, fence2), "vkQueueSubmit(S4 comp)");
                }
                VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si1.commandBufferCount = 1;
                si1.pCommandBuffers = &cbs[0];
                vk_check(vkQueueSubmit(env.q_gfx, 1, &si1, fence), "vkQueueSubmit(S4 gfx)");
                vk_check(vkWaitForFences(env.dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S4 gfx)");
                vk_check(vkResetFences(env.dev, 1, &fence), "vkResetFences(S4 gfx)");
                if (run2) {
                    vk_check(vkWaitForFences(env.dev, 1, &fence2, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S4 comp)");
                    vk_check(vkResetFences(env.dev, 1, &fence2), "vkResetFences(S4 comp)");
                    OnrRrInfo i1{sizeof(i1)}, i2{sizeof(i2)};
                    rt.api5.v4.v3.v2.v1.GetInfo(ctx, &i1);
                    rt.api5.v4.v3.v2.v1.GetInfo(ctx2, &i2);
                    require(i1.state != ONR_RR_STATE_FAILED, std::string("S4 primary failed: ") + i1.message);
                    require(i2.state != ONR_RR_STATE_FAILED, std::string("S4 secondary failed: ") + i2.message);
                    if (i1.state == ONR_RR_STATE_READY && i2.state == ONR_RR_STATE_READY) {
                        if (!got_base) { f1_base = i1.frames; f2_base = i2.frames; got_base = true; }
                        if (i1.frames >= f1_base + 16 && i2.frames >= f2_base + 16) break;
                    }
                }
                if (made.load() < 0) break;
                require(std::chrono::steady_clock::now() - t0 < std::chrono::minutes(2), "S4 timed out");
            }
            maker.join();
            require(made.load() == 1, "S4 async Create(ctx2) failed: " + made_err);

            // Destroy ctx2 BEFORE submitting its last recorded command buffer (Indiana Jones CHURN pattern!)
            vk_check(vkResetCommandBuffer(cb2, 0), "vkResetCommandBuffer(S4-last)");
            if (rt.NotifyReset) rt.NotifyReset(cb2);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cb2, &bi), "vkBeginCommandBuffer(S4-last)");
            OnrRrFrame fr2{};
            fill_frame_common(fr2, sw2, sh2, 0, false, tex2, out2, nullptr);
            require(rt.api5.RecordVk(ctx2, &fr2, cb2) == ONR_RR_OK, "S4 last RecordVk: " + rt.last_err());
            vk_check(vkEndCommandBuffer(cb2), "vkEndCommandBuffer(S4-last)");

            rt.api5.v4.v3.v2.v1.Destroy(ctx2);
            ctx2 = nullptr;

            VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si2.commandBufferCount = 1;
            si2.pCommandBuffers = &cb2;
            vk_check(vkQueueSubmit(env.q_comp, 1, &si2, fence2), "vkQueueSubmit(S4 post-Destroy)");
            vk_check(vkWaitForFences(env.dev, 1, &fence2, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences(S4 post-Destroy)");
            vk_check(vkResetFences(env.dev, 1, &fence2), "vkResetFences(S4 post-Destroy)");
            vkDeviceWaitIdle(env.dev);
            vk_check(vkResetCommandBuffer(cb2, 0), "vkResetCommandBuffer(S4-after)");
            if (rt.NotifyReset) rt.NotifyReset(cb2);
            vk_check(vkResetCommandBuffer(cbs[0], 0), "vkResetCommandBuffer(S4-1-after)");
            if (rt.NotifyReset) rt.NotifyReset(cbs[0]);

            // Recreate primary at alternating size for next churn round
            rt.api5.v4.v3.v2.v1.Destroy(ctx);
            ctx = nullptr;
            const bool alt = (churn & 1) == 0;
            cw = alt ? ((rw * 88 / 100) & ~1u) : rw;
            ch = alt ? ((rh * 88 / 100) & ~1u) : rh;
            sw2 = alt ? ((rw2 * 85 / 100) & ~1u) : rw2;
            sh2 = alt ? ((rh2 * 85 / 100) & ~1u) : rh2;
            ctx = create_ready_ctx(env, rt, cfg, cw, ch, ow, oh, log_path, cbs[0], fence, tex, out);
            std::printf("  [PASS S4 %s] SECOND+CHURN+DOF cycle %d/3 (destroy-before-submit + recreate %ux%u / %ux%u)\n",
                        mode.c_str(), churn + 1, cw, ch, sw2, sh2);
        }
        if (rt.NotifyPoolDestroyed) rt.NotifyPoolDestroyed(env.dev, reinterpret_cast<void*>(pool2));
        vkDestroyCommandPool(env.dev, pool2, nullptr);
    }

    vkDeviceWaitIdle(env.dev);
    vk_check(vkResetCommandPool(env.dev, pool, 0), "vkResetCommandPool(end)");
    if (rt.NotifyPoolReset) rt.NotifyPoolReset(env.dev, reinterpret_cast<void*>(pool));
    if (ctx) rt.api5.v4.v3.v2.v1.Destroy(ctx);
    vkDestroyFence(env.dev, fence, nullptr);
    vkDestroyFence(env.dev, fence2, nullptr);
    if (rt.NotifyPoolDestroyed) rt.NotifyPoolDestroyed(env.dev, reinterpret_cast<void*>(pool));
    vkDestroyCommandPool(env.dev, pool, nullptr);
    env.destroy_buf(up);
    for (int i = 0; i < 8; ++i) env.destroy_img(tex[i]), env.destroy_img(tex2[i]);
    for (Img* im : {&dof_img, &d32_img, &out, &out2, &out_nogen, &out_nostorage, &out_rgba8, &alias_img})
        env.destroy_img(*im);
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t c = s.find(',', pos);
        if (c == std::string::npos) c = s.size();
        if (c > pos) out.push_back(s.substr(pos, c - pos));
        pos = c + 1;
    }
    return out;
}

bool parse_size(const char* s, uint32_t& w, uint32_t& h) {
    unsigned uw = 0, uh = 0;
    if (std::sscanf(s, "%ux%u", &uw, &uh) == 2 && uw > 0 && uh > 0) {
        w = uw; h = uh; return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: openrr_vk_direct_bench.exe <OtterRR.asi> <data_dir> <nvngx_dlssd.dll> [options]\n");
        return 2;
    }
    Config cfg;
    cfg.dll_path = utf8_to_wide(argv[1]);
    cfg.data_dir = utf8_to_wide(argv[2]);
    cfg.dlssd_path = utf8_to_wide(argv[3]);
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            require(i + 1 < argc, "missing value for " + a);
            return argv[++i];
        };
        if (a == "--render") require(parse_size(next(), cfg.rw, cfg.rh), "invalid --render WxH");
        else if (a == "--output") require(parse_size(next(), cfg.ow, cfg.oh), "invalid --output WxH");
        else if (a == "--fast") cfg.fast_mode = std::atoi(next());
        else if (a == "--frames") cfg.frames = std::atoi(next());
        else if (a == "--warmup") cfg.warmup = std::atoi(next());
        else if (a == "--iters") cfg.iters = std::atoi(next());
        else if (a == "--abba") cfg.abba = std::atoi(next());
        else if (a == "--validation") cfg.validation = std::atoi(next()) != 0;
        else if (a == "--sync-val") cfg.sync_validation = std::atoi(next()) != 0;
        else if (a == "--stress") cfg.stress = std::atoi(next()) != 0;
        else if (a == "--bench") cfg.bench = std::atoi(next()) != 0;
        else if (a == "--modes") cfg.modes = split_csv(next());
        else if (a == "--log-dir") cfg.log_dir = utf8_to_wide(next());
        else if (a == "--cache-dir") cfg.cache_dir = utf8_to_wide(next());
        else throw std::runtime_error("unknown option: " + a);
    }

    const fs::path temp_root = fs::temp_directory_path() /
                               ("openrr_vk_direct_" + std::to_string(GetCurrentProcessId()));
    fs::create_directories(temp_root);
    if (cfg.log_dir.empty()) cfg.log_dir = (temp_root / "logs").wstring();
    if (cfg.cache_dir.empty()) cfg.cache_dir = (temp_root / "cache").wstring();
    fs::create_directories(cfg.log_dir);
    fs::create_directories(cfg.cache_dir);

    int exit_code = 0;
    VkHostEnv env;
    try {
        rr_vk_load();
        RuntimeProcs rt;
        rt.load(cfg.dll_path);
        env.init(rt, cfg.validation, cfg.sync_validation);
        std::printf("openrr_vk_direct_bench: GPU='%s' render=%ux%u output=%ux%u fast=%d validation=%d sync_val=%d stress=%d bench=%d abba=%d\n",
                    env.gpu_name.c_str(), cfg.rw, cfg.rh, cfg.ow, cfg.oh, cfg.fast_mode,
                    int(cfg.validation), int(env.sync_validation_active), int(cfg.stress), int(cfg.bench), cfg.abba);

        // 1. 4-way correctness + 0-ULP + VRAM breakdown
        std::vector<std::vector<uint16_t>> ref_outputs;
        bool have_ref = false;
        if (cfg.frames > 0) {
            for (const auto& m : cfg.modes) {
                ModeResult r = run_mode(env, rt, cfg, m, true, cfg.bench && cfg.abba == 0,
                                        have_ref ? &ref_outputs : nullptr);
                if ((m == "full-copy" || m == "default") && !have_ref) {
                    ref_outputs = std::move(r.outputs);
                    have_ref = true;
                }
            }
        } else if (cfg.bench && cfg.abba == 0) {
            for (const auto& m : cfg.modes) {
                (void)run_mode(env, rt, cfg, m, false, true, nullptr);
            }
        }

        // 2. Paired ABBA steady-state timing (full-copy vs both-direct)
        if (cfg.bench && cfg.abba > 0) {
            std::printf("\n=== Paired %dxABBA Steady-State (full-copy vs both-direct, %ux%u -> %ux%u, fast=%d) ===\n",
                        cfg.abba, cfg.rw, cfg.rh, cfg.ow, cfg.oh, cfg.fast_mode);
            std::vector<double> copy_ms, direct_ms;
            for (int r = 0; r < cfg.abba; ++r) {
                const char* seq[4] = {"full-copy", "both-direct", "both-direct", "full-copy"};
                for (const char* m : seq) {
                    ModeResult mr = run_mode(env, rt, cfg, m, false, true, nullptr);
                    if (std::strcmp(m, "full-copy") == 0) copy_ms.push_back(mr.host_p50_ms);
                    else direct_ms.push_back(mr.host_p50_ms);
                }
            }
            auto avg = [](const std::vector<double>& v) {
                return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
            };
            auto max_dev_pct = [&](const std::vector<double>& v, double mean) {
                double d = 0.0;
                for (double x : v) d = std::max(d, mean > 0.0 ? std::abs(x - mean) / mean * 100.0 : 0.0);
                return d;
            };
            const double cm = avg(copy_ms), dm = avg(direct_ms);
            const double delta_us = (dm - cm) * 1000.0;
            const double delta_pct = cm > 0.0 ? (dm - cm) / cm * 100.0 : 0.0;
            std::printf("ABBA SUMMARY: full-copy=%.3f ms (max_dev=%.2f%%)  both-direct=%.3f ms (max_dev=%.2f%%)  delta=%+.1f us (%+.2f%%)\n",
                        cm, max_dev_pct(copy_ms, cm), dm, max_dev_pct(direct_ms, dm), delta_us, delta_pct);
        }

        // 3. Lifecycle & multi-feature stress suite
        if (cfg.stress) {
            for (const auto& m : cfg.modes) {
                run_stress_for_mode(env, rt, cfg, m);
            }
        }

        env.shutdown();
        const uint64_t ve = g_val_errors.load();
        const uint64_t le = g_loader_errors.load();
        const uint64_t vw = g_val_warnings.load();
        std::printf("\nSUMMARY: validation_errors=%llu loader_errors=%llu validation_warnings=%llu\n",
                    static_cast<unsigned long long>(ve), static_cast<unsigned long long>(le),
                    static_cast<unsigned long long>(vw));
        if (cfg.validation && ve > 0) {
            std::fprintf(stderr, "FAIL: %llu Vulkan validation error(s) detected\n",
                         static_cast<unsigned long long>(ve));
            exit_code = 1;
        } else {
            std::printf("ALL CHECKS PASSED\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        env.shutdown();
        exit_code = 1;
    }
    std::error_code ec;
    fs::remove_all(temp_root, ec);
    return exit_code;
}
