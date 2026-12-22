// SPDX-License-Identifier: MIT
// Standalone NVIDIA RTX 40/50 reference passthrough ASI for Raw NGX-DLSSD capture.
// Shares rr_raw_capture.cpp with OtterRR.asi; zero Vulkan, ACO, shader, or runtime dependencies.

#include "rr_ngx_abi.hpp"
#include "rr_path_u8.hpp"
#include "rr_path_win.hpp"
#include "rr_pe_log.hpp"
#include "rr_raw_capture.hpp"

#include <MinHook.h>
#include <d3d12.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef OPENRR_BUILD_STAMP
#define OPENRR_BUILD_STAMP "dev"
#endif

namespace {

HMODULE g_self = nullptr;
// Process-lifetime capturer + pinned DLL + detached worker avoid static-dtor std::terminate / loader-lock deadlock.
openrr::rawcap::RawNgxCapturer& g_cap = *new openrr::rawcap::RawNgxCapturer();

std::atomic<bool> g_exiting{false};
std::once_flag g_init_once;
std::mutex g_worker_m;
std::condition_variable g_worker_cv;
std::deque<std::wstring> g_mod_events;

// ---- Loader-lock safe DLL notification queue (NEVER call MinHook / IO inside LdrDllNotification) ----
struct UNICODE_STRING_LDR { USHORT Length; USHORT MaximumLength; PWSTR Buffer; };
struct LDR_DLL_LOADED_DATA { ULONG Flags; const UNICODE_STRING_LDR* FullDllName; const UNICODE_STRING_LDR* BaseDllName; PVOID DllBase; ULONG SizeOfImage; };
union LDR_DLL_NOTIFICATION_DATA_T { LDR_DLL_LOADED_DATA Loaded; };
using PFN_LdrDllNotification = VOID(NTAPI*)(ULONG, const LDR_DLL_NOTIFICATION_DATA_T*, PVOID);
using PFN_LdrRegisterDllNotification = LONG(NTAPI*)(ULONG, PFN_LdrDllNotification, PVOID, PVOID*);
using PFN_LdrUnregisterDllNotification = LONG(NTAPI*)(PVOID);
PVOID g_notif_cookie = nullptr;

bool is_ngx_dll_name(const wchar_t* name, size_t chars) {
    if (!name || chars == 0) return false;
    auto eq_ci = [&](const wchar_t* lit) {
        const size_t n = std::wcslen(lit);
        return chars == n && _wcsnicmp(name, lit, n) == 0;
    };
    return eq_ci(L"_nvngx.dll") || eq_ci(L"nvngx_dlssd.dll");
}

VOID NTAPI on_dll_notification(ULONG reason, const LDR_DLL_NOTIFICATION_DATA_T* data, PVOID) {
    if (reason != 1 || !data || !data->Loaded.BaseDllName || !data->Loaded.BaseDllName->Buffer) return;
    const size_t chars = data->Loaded.BaseDllName->Length / sizeof(wchar_t);
    if (!is_ngx_dll_name(data->Loaded.BaseDllName->Buffer, chars)) return;
    std::wstring base(data->Loaded.BaseDllName->Buffer, chars);
    {
        std::lock_guard<std::mutex> lock(g_worker_m);
        g_mod_events.push_back(std::move(base));
    }
    g_worker_cv.notify_one();
}

// ---- Minimal INI loader for ngx_raw_capture.ini ----
std::string trim(std::string s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

openrr::rawcap::RawCaptureConfig load_nv_ini(const std::string& path) {
    openrr::rawcap::RawCaptureConfig c{};
    c.enabled = true;
    c.frames = 16;
    c.ref_mode = 1;
    c.force_reset_f0 = false;
    c.hotkey = "F9";
    HANDLE h = openrr::u8::create_file(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return c;
    std::string raw;
    char buf[4096];
    DWORD got = 0;
    while (ReadFile(h, buf, sizeof buf, &got, nullptr) && got > 0) raw.append(buf, got);
    CloseHandle(h);
    openrr::u8::decode_ini_text(raw);
    std::string section;
    for (size_t at = 0; at < raw.size();) {
        const size_t eol = raw.find('\n', at);
        std::string line = raw.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
        at = eol == std::string::npos ? raw.size() : eol + 1;
        openrr::u8::strip_ini_comment(line);
        line = trim(line);
        if (line.empty()) continue;
        if (line.front() == '[') {
            const auto e = line.find(']');
            section = lower(trim(line.substr(1, e == std::string::npos ? std::string::npos : e - 1)));
            continue;
        }
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = lower(trim(line.substr(0, eq)));
        const std::string v = trim(line.substr(eq + 1));
        const std::string lv = lower(v);
        if (section == "debug" || section == "rawcapture" || section.empty()) {
            if (k == "captureenabled") c.enabled = (lv == "1" || lv == "true" || lv == "on" || lv == "yes");
            else if (k == "capturedir") c.dir = v;
            else if (k == "captureframes") c.frames = std::clamp(std::atoi(v.c_str()), 1, 60);
            else if (k == "captureref") {
                if (lv == "auto" || lv.empty()) c.ref_mode = 1;
                else c.ref_mode = std::clamp(std::atoi(v.c_str()), 0, 2);
            } else if (k == "captureforcereset") {
                if (lv == "1" || lv == "true" || lv == "on" || lv == "yes") {
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true, std::memory_order_relaxed)) {
                        openrr::pe::log("[ngx_raw_capture] CaptureForceReset is unsupported on NVIDIA passthrough and will be ignored");
                    }
                }
                c.force_reset_f0 = false;
            }
            else if (k == "capturehotkey") c.hotkey = v;
        }
    }
    return c;
}

std::string query_file_version_u8(const std::wstring& wpath) {
    DWORD dummy = 0;
    const DWORD sz = GetFileVersionInfoSizeW(wpath.c_str(), &dummy);
    if (!sz) return "unknown";
    std::vector<uint8_t> buf(sz);
    if (!GetFileVersionInfoW(wpath.c_str(), 0, sz, buf.data())) return "unknown";
    VS_FIXEDFILEINFO* ffi = nullptr;
    UINT len = 0;
    if (!VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&ffi), &len) || !ffi) return "unknown";
    char out[64];
    std::snprintf(out, sizeof out, "%u.%u.%u.%u",
                  unsigned(HIWORD(ffi->dwFileVersionMS)), unsigned(LOWORD(ffi->dwFileVersionMS)),
                  unsigned(HIWORD(ffi->dwFileVersionLS)), unsigned(LOWORD(ffi->dwFileVersionLS)));
    return out;
}

// ---- Lightweight D3D12 command-list & allocator hooks ----
using PFN_Dev_CreateCL = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_COMMAND_LIST_TYPE, ID3D12CommandAllocator*, ID3D12PipelineState*, REFIID, void**);
using PFN_CL_Reset = HRESULT(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandAllocator*, ID3D12PipelineState*);
using PFN_CL_Release = ULONG(STDMETHODCALLTYPE*)(void*);
using PFN_CL_Barrier = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
using PFN_CL_Barrier7 = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList7*, UINT32, const D3D12_BARRIER_GROUP*);
using PFN_CA_Reset = HRESULT(STDMETHODCALLTYPE*)(ID3D12CommandAllocator*);
using PFN_CA_Release = ULONG(STDMETHODCALLTYPE*)(void*);
using PFN_CQ_Execute = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);

PFN_Dev_CreateCL real_dev_create_cl = nullptr;
PFN_CL_Reset real_cl_reset = nullptr;
PFN_CL_Release real_cl_release = nullptr;
PFN_CL_Barrier real_cl_barrier = nullptr;
PFN_CL_Barrier7 real_cl_barrier7 = nullptr;
PFN_CA_Reset real_ca_reset = nullptr;
PFN_CA_Release real_ca_release = nullptr;
PFN_CQ_Execute real_cq_execute = nullptr;
std::atomic<bool> g_d3d_hooks_done{false};

HRESULT STDMETHODCALLTYPE hk_dev_create_cl(ID3D12Device* dev, UINT mask, D3D12_COMMAND_LIST_TYPE type,
                                           ID3D12CommandAllocator* alloc, ID3D12PipelineState* pso, REFIID riid, void** out) {
    const HRESULT hr = real_dev_create_cl(dev, mask, type, alloc, pso, riid, out);
    if (SUCCEEDED(hr) && out && *out) {
        ID3D12GraphicsCommandList* cl = nullptr;
        if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&cl))) && cl) {
            g_cap.note_list_reset(cl, alloc);
            cl->Release();
        }
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE hk_cl_reset(ID3D12GraphicsCommandList* cl, ID3D12CommandAllocator* alloc, ID3D12PipelineState* pso) {
    const HRESULT hr = real_cl_reset(cl, alloc, pso);
    if (SUCCEEDED(hr) && cl) g_cap.note_list_reset(cl, alloc);
    return hr;
}

ULONG STDMETHODCALLTYPE hk_cl_release(void* cl) {
    const ULONG left = real_cl_release(cl);
    if (left == 0 && cl) g_cap.note_list_released(static_cast<ID3D12GraphicsCommandList*>(cl));
    return left;
}

void STDMETHODCALLTYPE hk_cl_barrier(ID3D12GraphicsCommandList* cl, UINT count, const D3D12_RESOURCE_BARRIER* barriers) {
    if (cl && barriers && g_cap.is_enabled() && !openrr::pe::CaptureBarrierScope::active()) {
        for (UINT i = 0; i < count; ++i) g_cap.note_legacy_barrier(cl, barriers[i]);
    }
    real_cl_barrier(cl, count, barriers);
}

void STDMETHODCALLTYPE hk_cl_barrier7(ID3D12GraphicsCommandList7* cl, UINT32 count, const D3D12_BARRIER_GROUP* groups) {
    if (cl && groups && g_cap.is_enabled() && !openrr::pe::CaptureBarrierScope::active()) {
        auto* base = static_cast<ID3D12GraphicsCommandList*>(cl);
        for (UINT32 i = 0; i < count; ++i) {
            if (groups[i].Type != D3D12_BARRIER_TYPE_TEXTURE || !groups[i].pTextureBarriers) continue;
            for (UINT32 j = 0; j < groups[i].NumBarriers; ++j) {
                g_cap.note_enhanced_barrier(base, groups[i].pTextureBarriers[j]);
            }
        }
    }
    real_cl_barrier7(cl, count, groups);
}

HRESULT STDMETHODCALLTYPE hk_ca_reset(ID3D12CommandAllocator* alloc) {
    const HRESULT hr = real_ca_reset(alloc);
    if (SUCCEEDED(hr) && alloc) g_cap.note_allocator_reset(alloc);
    return hr;
}

ULONG STDMETHODCALLTYPE hk_ca_release(void* alloc) {
    const ULONG left = real_ca_release(alloc);
    if (left == 0 && alloc) g_cap.note_allocator_released(static_cast<ID3D12CommandAllocator*>(alloc));
    return left;
}

void STDMETHODCALLTYPE hk_cq_execute(ID3D12CommandQueue* q, UINT num_lists, ID3D12CommandList* const* lists) {
    real_cq_execute(q, num_lists, lists);
    if (g_cap.has_pending_gpu()) {
        g_cap.note_command_lists_executed(q, num_lists, lists);
    }
}

void ensure_d3d12_hooks(ID3D12GraphicsCommandList* cmd) {
    if (g_d3d_hooks_done.load(std::memory_order_acquire) || !cmd) return;
    if (g_d3d_hooks_done.exchange(true)) return;
    ID3D12Device* dev = nullptr;
    if (FAILED(cmd->GetDevice(IID_PPV_ARGS(&dev))) || !dev) { g_d3d_hooks_done.store(false); return; }
    void** lvt = *reinterpret_cast<void***>(cmd);
    void** dvt = *reinterpret_cast<void***>(dev);
    auto hk = [](void* target, void* detour, void** orig) {
        if (!target) return;
        if (MH_CreateHook(target, detour, orig) == MH_OK) MH_EnableHook(target);
    };
    hk(dvt[12], reinterpret_cast<void*>(&hk_dev_create_cl), reinterpret_cast<void**>(&real_dev_create_cl));
    hk(lvt[10], reinterpret_cast<void*>(&hk_cl_reset), reinterpret_cast<void**>(&real_cl_reset));
    hk(lvt[2], reinterpret_cast<void*>(&hk_cl_release), reinterpret_cast<void**>(&real_cl_release));
    hk(lvt[26], reinterpret_cast<void*>(&hk_cl_barrier), reinterpret_cast<void**>(&real_cl_barrier));
    ID3D12GraphicsCommandList7* cl7 = nullptr;
    if (SUCCEEDED(cmd->QueryInterface(IID_PPV_ARGS(&cl7))) && cl7) {
        void** vt7 = *reinterpret_cast<void***>(cl7);
        hk(vt7[80], reinterpret_cast<void*>(&hk_cl_barrier7), reinterpret_cast<void**>(&real_cl_barrier7));
        cl7->Release();
    }
    ID3D12CommandAllocator* ca = nullptr;
    if (SUCCEEDED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca))) && ca) {
        void** avt = *reinterpret_cast<void***>(ca);
        hk(avt[8], reinterpret_cast<void*>(&hk_ca_reset), reinterpret_cast<void**>(&real_ca_reset));
        hk(avt[2], reinterpret_cast<void*>(&hk_ca_release), reinterpret_cast<void**>(&real_ca_release));
        ca->Release();
    }
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* cq = nullptr;
    if (SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq))) && cq) {
        void** qvt = *reinterpret_cast<void***>(cq);
        hk(qvt[10], reinterpret_cast<void*>(&hk_cq_execute), reinterpret_cast<void**>(&real_cq_execute));
        cq->Release();
    }
    dev->Release();
    openrr::pe::log("[ngx_raw_capture] D3D12 observer hooks installed");
}

// ---- NGX Hook Table (up to 4 hooked modules: _nvngx.dll, nvngx_dlssd.dll, aliases) ----
using PFN_NgxCreate = NVSDK_NGX_Result(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PFN_NgxEval = NVSDK_NGX_Result(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
using PFN_NgxRelease = NVSDK_NGX_Result(RR_NGX_MSABI*)(NVSDK_NGX_Handle*);

struct NgxModHook {
    HMODULE mod = nullptr;
    std::string path;
    std::string version;
    PFN_NgxCreate orig_create = nullptr;
    PFN_NgxEval orig_eval = nullptr;
    PFN_NgxEval orig_eval_c = nullptr;
    PFN_NgxRelease orig_release = nullptr;
};

struct RrHandleMeta {
    HMODULE mod = nullptr;
    unsigned int id = 0;
    ID3D12Device* dev = nullptr;
    uint64_t generation = 0;
};

std::mutex g_ngx_m;
NgxModHook g_mod_hooks[4]{};
size_t g_mod_hook_count = 0;
std::vector<RrHandleMeta> g_rr_handles;
uint64_t g_next_handle_gen = 1;
thread_local int t_in_ngx_hook = 0;

NVSDK_NGX_Result hk_create_impl(size_t idx, ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Feature feat,
                                NVSDK_NGX_Parameter* params, NVSDK_NGX_Handle** out) {
    auto& h = g_mod_hooks[idx];
    const bool outer = (t_in_ngx_hook == 0);
    ++t_in_ngx_hook;
    const NVSDK_NGX_Result res = h.orig_create(cmd, feat, params, out);
    --t_in_ngx_hook;
    if (outer && feat == NVSDK_NGX_Feature_RayReconstruction && NVSDK_NGX_SUCCEED(res) && out && *out && cmd && params) {
        ensure_d3d12_hooks(cmd);
        ID3D12Device* dev = nullptr;
        if (SUCCEEDED(cmd->GetDevice(IID_PPV_ARGS(&dev))) && dev) {
            uint64_t gen = 0;
            {
                std::lock_guard<std::mutex> lock(g_ngx_m);
                g_rr_handles.erase(
                    std::remove_if(g_rr_handles.begin(), g_rr_handles.end(), [&](const RrHandleMeta& e) {
                        return e.mod == h.mod && e.id == (*out)->Id;
                    }),
                    g_rr_handles.end());
                gen = g_next_handle_gen++;
                g_rr_handles.push_back(RrHandleMeta{h.mod, (*out)->Id, dev, gen});
            }
            const std::string rec = std::string("ngx_raw_capture.asi ") + OPENRR_BUILD_STAMP;
            g_cap.on_create_feature(dev, *params, rec.c_str(), h.path.c_str(), h.version.c_str(), false, gen);
            openrr::pe::log("[ngx_raw_capture] CreateFeature(RR) hooked via %s (ver=%s, handle=0x%X, gen=%llu)",
                            h.path.c_str(), h.version.c_str(), (*out)->Id, static_cast<unsigned long long>(gen));
            dev->Release();
        }
    }
    return res;
}

NVSDK_NGX_Result hk_eval_impl(size_t idx, bool is_c_variant, ID3D12GraphicsCommandList* cmd,
                              const NVSDK_NGX_Handle* handle, const NVSDK_NGX_Parameter* params, void* cb) {
    auto& h = g_mod_hooks[idx];
    PFN_NgxEval orig = is_c_variant ? h.orig_eval_c : h.orig_eval;
    const bool outer = (t_in_ngx_hook == 0);
    bool is_rr = false;
    ID3D12Device* dev = nullptr;
    uint64_t gen = 0;
    if (outer && handle && cmd && params && g_cap.is_enabled()) {
        std::lock_guard<std::mutex> lock(g_ngx_m);
        for (const auto& e : g_rr_handles) {
            if (e.mod == h.mod && e.id == handle->Id) {
                is_rr = true;
                dev = e.dev;
                gen = e.generation;
                break;
            }
        }
    }
    openrr::rawcap::ActiveFrameToken tok{};
    if (outer && is_rr && dev) {
        ensure_d3d12_hooks(cmd);
        // Never mutate host const NVSDK_NGX_Parameter* on NVIDIA passthrough path.
        g_cap.begin_evaluate(cmd, *params, dev, 0, nullptr, tok, gen);
    }
    ++t_in_ngx_hook;
    const NVSDK_NGX_Result res = orig(cmd, handle, params, cb);
    --t_in_ngx_hook;
    if (tok.active) {
        g_cap.end_evaluate(cmd, *params, tok, NVSDK_NGX_SUCCEED(res), "NVIDIA EvaluateFeature failed");
    }
    return res;
}

NVSDK_NGX_Result hk_release_impl(size_t idx, NVSDK_NGX_Handle* handle) {
    auto& h = g_mod_hooks[idx];
    const bool outer = (t_in_ngx_hook == 0);
    bool was_rr = false;
    uint64_t gen = 0;
    if (outer && handle) {
        std::lock_guard<std::mutex> lock(g_ngx_m);
        for (auto it = g_rr_handles.begin(); it != g_rr_handles.end(); ++it) {
            if (it->mod == h.mod && it->id == handle->Id) {
                was_rr = true;
                gen = it->generation;
                g_rr_handles.erase(it);
                break;
            }
        }
    }
    if (was_rr) g_cap.flush_if_owner(gen, false);
    ++t_in_ngx_hook;
    const NVSDK_NGX_Result res = h.orig_release(handle);
    --t_in_ngx_hook;
    return res;
}

template <size_t I> NVSDK_NGX_Result RR_NGX_MSABI hk_create_s(ID3D12GraphicsCommandList* c, NVSDK_NGX_Feature f, NVSDK_NGX_Parameter* p, NVSDK_NGX_Handle** o) { return hk_create_impl(I, c, f, p, o); }
template <size_t I> NVSDK_NGX_Result RR_NGX_MSABI hk_eval_s(ID3D12GraphicsCommandList* c, const NVSDK_NGX_Handle* h, const NVSDK_NGX_Parameter* p, void* cb) { return hk_eval_impl(I, false, c, h, p, cb); }
template <size_t I> NVSDK_NGX_Result RR_NGX_MSABI hk_eval_c_s(ID3D12GraphicsCommandList* c, const NVSDK_NGX_Handle* h, const NVSDK_NGX_Parameter* p, void* cb) { return hk_eval_impl(I, true, c, h, p, cb); }
template <size_t I> NVSDK_NGX_Result RR_NGX_MSABI hk_rel_s(NVSDK_NGX_Handle* h) { return hk_release_impl(I, h); }

void* const kCreateDetours[4] = {reinterpret_cast<void*>(&hk_create_s<0>), reinterpret_cast<void*>(&hk_create_s<1>), reinterpret_cast<void*>(&hk_create_s<2>), reinterpret_cast<void*>(&hk_create_s<3>)};
void* const kEvalDetours[4] = {reinterpret_cast<void*>(&hk_eval_s<0>), reinterpret_cast<void*>(&hk_eval_s<1>), reinterpret_cast<void*>(&hk_eval_s<2>), reinterpret_cast<void*>(&hk_eval_s<3>)};
void* const kEvalCDetours[4] = {reinterpret_cast<void*>(&hk_eval_c_s<0>), reinterpret_cast<void*>(&hk_eval_c_s<1>), reinterpret_cast<void*>(&hk_eval_c_s<2>), reinterpret_cast<void*>(&hk_eval_c_s<3>)};
void* const kRelDetours[4] = {reinterpret_cast<void*>(&hk_rel_s<0>), reinterpret_cast<void*>(&hk_rel_s<1>), reinterpret_cast<void*>(&hk_rel_s<2>), reinterpret_cast<void*>(&hk_rel_s<3>)};

void try_hook_ngx_module(const wchar_t* name) {
    HMODULE mod = GetModuleHandleW(name);
    if (!mod) return;
    size_t slot = 0;
    {
        std::lock_guard<std::mutex> lock(g_ngx_m);
        for (size_t i = 0; i < g_mod_hook_count; ++i) {
            if (g_mod_hooks[i].mod == mod) return;
        }
        if (g_mod_hook_count >= 4) return;
        slot = g_mod_hook_count++;
        g_mod_hooks[slot].mod = mod;
    }
    wchar_t wpath[MAX_PATH * 2]{};
    GetModuleFileNameW(mod, wpath, MAX_PATH * 2);
    auto& h = g_mod_hooks[slot];
    h.path = openrr::u8::narrow(wpath);
    h.version = query_file_version_u8(wpath);

    auto hook_sym = [&](const char* sym, void* detour, void** orig) {
        void* fn = reinterpret_cast<void*>(GetProcAddress(mod, sym));
        if (!fn) return;
        if (MH_CreateHook(fn, detour, orig) == MH_OK) MH_EnableHook(fn);
    };
    hook_sym("NVSDK_NGX_D3D12_CreateFeature", kCreateDetours[slot], reinterpret_cast<void**>(&h.orig_create));
    hook_sym("NVSDK_NGX_D3D12_EvaluateFeature", kEvalDetours[slot], reinterpret_cast<void**>(&h.orig_eval));
    hook_sym("NVSDK_NGX_D3D12_EvaluateFeature_C", kEvalCDetours[slot], reinterpret_cast<void**>(&h.orig_eval_c));
    hook_sym("NVSDK_NGX_D3D12_ReleaseFeature", kRelDetours[slot], reinterpret_cast<void**>(&h.orig_release));
    openrr::pe::log("[ngx_raw_capture] hooked %s (ver=%s)", h.path.c_str(), h.version.c_str());
}

void worker_main() {
    const std::string ini_path = std::string(openrr::pe::module_folder()) + "\\ngx_raw_capture.ini";
    auto apply_ini = [&] {
        const auto cfg = load_nv_ini(ini_path);
        g_cap.configure(cfg);
    };
    g_cap.set_log_cb([](const char* msg) {
        if (msg && *msg) openrr::pe::log("%s", msg);
    });
    apply_ini();

    try_hook_ngx_module(L"_nvngx.dll");
    try_hook_ngx_module(L"nvngx_dlssd.dll");

    WIN32_FILE_ATTRIBUTE_DATA last_attr{};
    openrr::u8::attributes_ex(ini_path.c_str(), &last_attr);
    while (!g_exiting.load(std::memory_order_acquire)) {
        std::vector<std::wstring> pending;
        {
            std::unique_lock<std::mutex> lock(g_worker_m);
            g_worker_cv.wait_for(lock, std::chrono::milliseconds(500), [&] {
                return g_exiting.load(std::memory_order_relaxed) || !g_mod_events.empty();
            });
            while (!g_mod_events.empty()) {
                pending.push_back(std::move(g_mod_events.front()));
                g_mod_events.pop_front();
            }
        }
        for (const auto& name : pending) try_hook_ngx_module(name.c_str());
        WIN32_FILE_ATTRIBUTE_DATA cur{};
        if (openrr::u8::attributes_ex(ini_path.c_str(), &cur)) {
            if (cur.ftLastWriteTime.dwHighDateTime != last_attr.ftLastWriteTime.dwHighDateTime ||
                cur.ftLastWriteTime.dwLowDateTime != last_attr.ftLastWriteTime.dwLowDateTime ||
                cur.nFileSizeLow != last_attr.nFileSizeLow) {
                last_attr = cur;
                apply_ini();
            }
        }
    }
}

void init_once() {
    std::call_once(g_init_once, [] {
        // Pin module for process lifetime so detached worker and MinHook detours can never unload mid-flight.
        HMODULE pinned = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                           reinterpret_cast<LPCWSTR>(&init_once), &pinned);
        openrr::pe::set_module(g_self);
        openrr::pe::log("ngx_raw_capture %s initialized (NVIDIA reference passthrough)", OPENRR_BUILD_STAMP);
        MH_Initialize();
        if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
            auto reg = reinterpret_cast<PFN_LdrRegisterDllNotification>(GetProcAddress(ntdll, "LdrRegisterDllNotification"));
            if (reg) reg(0, &on_dll_notification, nullptr, &g_notif_cookie);
        }
        std::thread(worker_main).detach();
    });
}

}  // namespace

extern "C" __declspec(dllexport) void InitializeASI() {
    init_once();
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = inst;
        DisableThreadLibraryCalls(inst);
        // Safe deferred init on worker thread if loaded directly via LoadLibrary (no loader-lock blocking).
    } else if (reason == DLL_PROCESS_DETACH) {
        g_exiting.store(true, std::memory_order_release);
        g_worker_cv.notify_all();
        if (g_notif_cookie) {
            if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
                auto unreg = reinterpret_cast<PFN_LdrUnregisterDllNotification>(GetProcAddress(ntdll, "LdrUnregisterDllNotification"));
                if (unreg) unreg(g_notif_cookie);
            }
            g_notif_cookie = nullptr;
        }
        // Never block DllMain on GPU / writer thread.
    }
    return TRUE;
}
