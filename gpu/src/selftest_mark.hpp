// SPDX-License-Identifier: MIT
// Ported from OpenRR (Copyright (c) 2026 Matheus Ferreira de Souza, used under MIT-PERMISSION.md).
// Tracks first-run D3D12 ELF self-tests in the per-driver cache directory: two unfinished runs
// disable Direct-ELF on that driver so repeated GPU hangs do not recur on every launch.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace onr {

// OPENNR_DRIVER_PATH override for newer drivers:
//   "safe"  - skip Direct-ELF and stay on the Vulkan backend
//   "trust" - accept PAL metadata versions 3.7+ as 3.6 (self-test still gates readiness)
inline bool driver_path(const char* what) {
    if (!what) return false;
    char buf[32]{};
    const DWORD n = GetEnvironmentVariableA("OPENNR_DRIVER_PATH", buf, static_cast<DWORD>(sizeof(buf)));
    if (n > 0 && n < sizeof(buf)) return std::strcmp(buf, what) == 0;
    const char* e = std::getenv("OPENNR_DRIVER_PATH");
    return e && std::strcmp(e, what) == 0;
}

struct SelfTestMark {
    std::filesystem::path run, ok;
    HANDLE h = INVALID_HANDLE_VALUE;
    ID3D12Device* dev = nullptr;
    bool left = false;                   // two prior runs never completed
    bool passed = false, stuck = false;  // stuck: GPU timed out or device removed

    SelfTestMark(const std::wstring& cache, ID3D12Device* d, const wchar_t* name = L"selftest") : dev(d) {
        std::error_code ec;
        if (cache.empty()) return;
        run = std::filesystem::path(cache) / (std::wstring(name) + L"-running");
        ok = std::filesystem::path(cache) / (std::wstring(name) + L"-ok");
        if (std::filesystem::exists(ok, ec)) return;
        std::filesystem::create_directories(cache, ec);
        h = CreateFileW(run.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_FLAG_WRITE_THROUGH, nullptr);
        if (h == INVALID_HANDLE_VALUE) return;  // another process is currently running the self-test
        // Record one byte per started run; two unfinished strikes disable Direct-ELF on this driver.
        LARGE_INTEGER n{};
        DWORD w = 0;
        left = GetFileSizeEx(h, &n) && n.QuadPart >= 2;
        if (left) {
            CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        } else {
            SetFilePointerEx(h, {}, nullptr, FILE_END);
            WriteFile(h, "1", 1, &w, nullptr);
        }
    }

    SelfTestMark(const SelfTestMark&) = delete;
    SelfTestMark& operator=(const SelfTestMark&) = delete;

    ~SelfTestMark() {
        if (h == INVALID_HANDLE_VALUE) return;
        CloseHandle(h);
        std::error_code ec;
        if (stuck || (dev && FAILED(dev->GetDeviceRemovedReason()))) return;
        if (passed) std::filesystem::rename(run, ok, ec);
        else std::filesystem::remove(run, ec);
    }
};

}  // namespace onr
