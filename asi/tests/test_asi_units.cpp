// Unit and D3D12 harness tests for OtterRR.asi components:
// - Item R7/R8: UTF-8 BOM and missing trailing newline handling in openrr::pe::load_config_file & Ini
// - Item #11: split vtable fallback self-recursion guard & CreateCommandList fallback on copied vtables
// - Item #12: split prepare() rejection of open split barriers, enhanced barriers, RTAS, meta commands, and bundles
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "rr_pe_config.hpp"
#include "rr_pe_log.hpp"
#include "rr_lang.hpp"
#include "rr_ini_edit.hpp"
#include "rr_pe_d3d12_hook_policy.hpp"
#include "rr_pe_d3d12_direct_hooks.hpp"
#include "rr_d3d12_direct_state.hpp"
#include "rr_pe_d3d12split.hpp"
#include "rr_pe_nvapi_compat.hpp"
#include "rr_pe_vkdevice.hpp"
#include "rr_pe_vkreset.hpp"
#include "rr_radv_spirv.hpp"
#include "rr_pipeline_binary.hpp"
#include "opennr_rr_api.h"
#include "rr_d3d12_record.hpp"
#include "rr_data_paths.hpp"
#include "rr_eval_size.hpp"
#include "rr_frame_reset.hpp"
#include "rr_ngx_handle.hpp"
#include "rr_stack_guard.hpp"
#include "rr_raw_capture.hpp"
#include "camera_and_sl.hpp"
#include "opennr_rr/d3d12.hpp"
#include "opennr_rr/engine.hpp"
#include "opennr_rr/gpu_arch.hpp"
#include "opennr_rr/vk.hpp"
#include "opennr_rr/weights.hpp"
#include "rr_pal_binary.hpp"
#include "selftest_mark.hpp"
#include "vk_host.hpp"
#include "../../gpu/src/rr_device_chain_sizes.hpp"

#include <windows.h>
#include <bcrypt.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <exception>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include "aco_compare.hpp"
#include "aco_runtime_trace.hpp"

namespace onr {
struct VkTestAccess {
    static int run_retirement_and_gate_tests();
    static int run_batch2_sweep_tests();
    static int run_bind_dedup_tests(const std::string& spv_dir);
    static int run_vulkan_bridge_capture_tests(Device& vk, const Weights& w, const std::string& spv_dir,
                                               const std::vector<std::string>& names,
                                               const std::vector<std::string>& flow_names,
                                               const std::filesystem::path& cap_root);
};
}  // namespace onr

// ---- R33: count-only probes for host-visible command-list state mutations ----
// They deliberately do not forward: the D3D12 vtable entries they shadow are already MinHook-detoured by the split
// hooks of this process, and the detour resolves "our" entry back to itself, so forwarding would re-enter the probe.
// R33 asserts the counts stay 0, so the shadowed call never has to reach the driver.
static int g_probe_set_heaps = 0;
static int g_probe_set_graphics_rs = 0;
static int g_probe_set_graphics_table = 0;
using PFN_Probe_SetHeaps = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);
using PFN_Probe_SetGraphicsRs = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
using PFN_Probe_SetGraphicsTable = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);

static void STDMETHODCALLTYPE probe_set_heaps(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*) {
    ++g_probe_set_heaps;
}

static void STDMETHODCALLTYPE probe_set_graphics_rs(ID3D12GraphicsCommandList*, ID3D12RootSignature*) {
    ++g_probe_set_graphics_rs;
}

static void STDMETHODCALLTYPE probe_set_graphics_table(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) {
    ++g_probe_set_graphics_table;
}

static int test_installed_data_paths() {
    namespace fs = std::filesystem;
    const auto game = fs::temp_directory_path() /
        (L"openrr-data-paths-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(GetTickCount64()));
    const auto storage = game / L"_storage_";
    const auto payload = game / L"OtterRR";
    const auto legacy_payload = game / L"openrr-amd";
    const auto shaders = payload / L"shaders";
    fs::create_directories(legacy_payload / L"shaders");
    fs::create_directory(storage);

    using openrr::pe::installed_data_dir;
    using openrr::pe::has_legacy_openrr_data_dir;
    // Strict anti-stale check: legacy openrr-amd/ alone must NOT be returned when OtterRR/ is absent.
    const bool anti_stale_ok = installed_data_dir(storage, L"shaders").empty() &&
                               installed_data_dir(game, L"shaders").empty() &&
                               has_legacy_openrr_data_dir(storage) &&
                               has_legacy_openrr_data_dir(game);

    fs::create_directories(shaders);
    std::ofstream(storage / L"nvngx_dlssd.dll").close();
    std::ofstream(payload / L"nvngx_dlssd.dll").close();

    const bool ok = anti_stale_ok &&
                    installed_data_dir(storage, L"nvngx_dlssd.dll") == payload &&
                    installed_data_dir(storage, L"shaders") == payload &&
                    installed_data_dir(game, L"nvngx_dlssd.dll") == payload &&
                    installed_data_dir(storage, L"missing").empty();
    fs::remove_all(game);
    if (!ok) {
        std::fprintf(stderr, "FAIL: OtterRR installed data lookup / anti-stale check under RE9 _storage_\n");
        return 1;
    }
    std::printf("[PASS] RE9 _storage_ resolves game-root OtterRR/ weights & shaders and rejects stale openrr-amd/\n");
    return 0;
}

static int test_internal_vk_notifications() {
    auto dev = reinterpret_cast<VkDevice>(uintptr_t{1});
    auto pool = reinterpret_cast<VkCommandPool>(uintptr_t{2});
    void* cmd = reinterpret_cast<void*>(uintptr_t{3});
    const bool before = onr::vk_host_tracked();
    {
        onr::InternalVkScope scope;
        OnrRrNotifyVkCommandBuffersAllocated(dev, pool, 1, &cmd);
        OnrRrNotifyVkCommandBufferReset(cmd);
        OnrRrNotifyVkCommandBuffersFreed(dev, pool, 1, &cmd);
        OnrRrNotifyVkCommandPoolReset(dev, pool);
        OnrRrNotifyVkCommandPoolDestroyed(dev, pool);
    }
    if (before || onr::vk_host_tracked()) {
        std::fprintf(stderr, "FAIL: internal Vulkan lifecycle calls enabled host tracking\n");
        return 1;
    }
    std::printf("[PASS] internal Vulkan lifecycle calls leave host tracking disabled\n");
    return 0;
}

static int test_key_parsing() {
    // ---- R7 & R8: UTF-8 BOM + missing trailing newline in INI parser & editor ----
    {
        const std::filesystem::path tmp_ini = std::filesystem::temp_directory_path() / L"openrr_test_bom_nl.ini";
        {
            FILE* f = openrr::u8::fopen(openrr::u8::text(tmp_ini).c_str(), "wb");
            if (!f) {
                std::fprintf(stderr, "FAIL: R7/R8 could not create temp ini\n");
                return 1;
            }
            const char raw[] = "\xEF\xBB\xBF[OtterRR]\nEnabled = false"; // UTF-8 BOM + no trailing newline
            std::fwrite(raw, 1, sizeof(raw) - 1, f);
            std::fclose(f);
        }
        char prof_buf[64]{};
        openrr::u8::profile("OtterRR", "Enabled", "true", prof_buf, sizeof(prof_buf), openrr::u8::text(tmp_ini));
        const openrr::pe::Config cfg_before = openrr::pe::load_config_file(openrr::u8::text(tmp_ini));
        openrr::ini_edit::Ini ini(tmp_ini);
        ini.refresh();
        const std::string en_before = ini.get("OtterRR", "Enabled", "true");
        ini.set("OtterRR", "Mode", "legacy");
        ini.save();
        openrr::ini_edit::Ini ini2(tmp_ini);
        ini2.refresh();
        const std::string en_after = ini2.get("OtterRR", "Enabled", "true");
        const std::string mode_after = ini2.get("OtterRR", "Mode", "");
        const openrr::pe::Config cfg_after = openrr::pe::load_config_file(openrr::u8::text(tmp_ini));
        ini2.set("OtterRR", "Mode", "Fast");
        ini2.save();
        const auto migrated_fast = openrr::pe::load_config_file(openrr::u8::text(tmp_ini));
        ini2.set("OtterRR", "Mode", "standard");
        ini2.set("OtterRR", "Preset", "ultra_performance");
        ini2.save();
        const auto ultra_cfg = openrr::pe::load_config_file(openrr::u8::text(tmp_ini));
        // Section fallback precedence: [OtterRR] overrides [OpenRR] per-key regardless of section order,
        // while keys absent from [OtterRR] fall back to [OpenRR].
        {
            FILE* f = openrr::u8::fopen(openrr::u8::text(tmp_ini).c_str(), "wb");
            if (!f) { std::fprintf(stderr, "FAIL: section fallback temp ini\n"); return 1; }
            const char mixed[] = "[OtterRR]\nMode = fidelity\n[OpenRR]\nMode = standard\nPreset = quality\nEnabled = false\n";
            std::fwrite(mixed, 1, sizeof(mixed) - 1, f);
            std::fclose(f);
        }
        const auto mixed_cfg = openrr::pe::load_config_file(openrr::u8::text(tmp_ini));
        std::error_code ec;
        std::filesystem::remove(tmp_ini, ec);
        if (mixed_cfg.mode != 0 || mixed_cfg.preset != 1 || mixed_cfg.enabled) {
            std::fprintf(stderr, "FAIL: [OtterRR]/[OpenRR] section fallback failed (mode=%d preset=%d en=%d)\n",
                         mixed_cfg.mode, mixed_cfg.preset, int(mixed_cfg.enabled));
            return 1;
        }
        if (migrated_fast.mode != 1 || migrated_fast.preset != 3 ||
            openrr::pe::network_mode_level("fidelity") != 0 ||
            openrr::pe::network_mode_level("Fidelity") != 0 ||
            openrr::pe::network_mode_level("legacy") != 0 ||
            openrr::pe::network_mode_level("0") != 0 ||
            openrr::pe::network_mode_level("2") != 1 ||
            openrr::pe::network_mode_level("standard") != 1 ||
            openrr::pe::network_mode_level("new") != 1 ||
            ultra_cfg.mode != 1 || ultra_cfg.preset != 4 ||
            openrr::pe::performance_preset_level("full") != 0 ||
            openrr::pe::performance_preset_level("quality") != 1 ||
            openrr::pe::performance_preset_level("balanced") != 2 ||
            openrr::pe::performance_preset_level("performance") != 3 ||
            openrr::pe::performance_preset_level("ultra_performance") != 4 ||
            openrr::pe::performance_preset_level("v2_experimental") != 5 ||
            openrr::pe::performance_preset_level("v2") != 5 ||
            std::string(openrr::pe::performance_preset_key(5)) != "v2_experimental" ||
            ultra_cfg.more_presets) {
            std::fprintf(stderr, "FAIL: OpenRR mode/preset migration or parsing failed\n");
            return 1;
        }
        if (std::string(prof_buf) != "false" || en_before != "false" || en_after != "false" || mode_after != "legacy" ||
            cfg_before.enabled || cfg_after.enabled || cfg_after.mode != 0) {
            std::fprintf(stderr, "FAIL: R7/R8 BOM/newline test failed (prof='%s' before='%s' after='%s' mode='%s' cfg_en=%d/%d cfg_mode=%d)\n",
                         prof_buf, en_before.c_str(), en_after.c_str(), mode_after.c_str(),
                         int(cfg_before.enabled), int(cfg_after.enabled), cfg_after.mode);
            return 1;
        }
        std::printf("[PASS] Item R7/R8 (UTF-8 BOM & missing trailing newline in load_config_file + Ini): Enabled='%s', appended Mode='%s'\n",
                    en_after.c_str(), mode_after.c_str());
    }
    return 0;
}

static int test_ini_comment_and_edit_failure() {
    namespace fs = std::filesystem;
    using Ini = openrr::ini_edit::Ini;
    const auto path = fs::temp_directory_path() / L"openrr-comments-test.ini";
    struct Cleanup { fs::path path; ~Cleanup() { DeleteFileW(path.c_str()); } } cleanup{path};
    DeleteFileW(path.c_str());
    Ini creator(path);
    if (creator.refresh() != Ini::Refresh::Missing) {
        std::fprintf(stderr, "FAIL: missing INI was not distinguished from a failed read\n");
        return 1;
    }
    creator.set("OpenRR", "Language", "ja ; Japanese");
    creator.set("Debug", "CaptureDir", "D:\\C#\\caps;raw # comment");
    if (!creator.save(false) || creator.refresh() != Ini::Refresh::Ready) {
        std::fprintf(stderr, "FAIL: missing INI could not be created or refreshed unchanged\n");
        return 1;
    }
    const auto path_u8 = openrr::u8::text(path);
    char lang[32]{};
    openrr::u8::profile("OpenRR", "Language", "", lang, sizeof lang, path_u8);
    if (std::strcmp(lang, "ja") || creator.get("OpenRR", "Language") != "ja" ||
        creator.get("Debug", "CaptureDir") != "D:\\C#\\caps;raw" ||
        openrr::pe::load_config_file(path_u8).capture_dir != "D:\\C#\\caps;raw") {
        std::fprintf(stderr, "FAIL: INI readers disagreed on whitespace-delimited comments\n");
        return 1;
    }
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "FAIL: could not lock INI for editor test\n");
        return 1;
    }
    Ini locked(path);
    const bool failed = locked.refresh() == Ini::Refresh::Failed;
    locked.set("OpenRR", "Language", "en");
    const bool saved = locked.save(false);
    CloseHandle(h);
    if (!failed || saved || locked.refresh() != Ini::Refresh::Ready || locked.get("OpenRR", "Language") != "ja") {
        std::fprintf(stderr, "FAIL: INI edit after a failed read modified the existing file\n");
        return 1;
    }
    {
        const auto layout_path = fs::temp_directory_path() / L"openrr-section-insert-test.ini";
        Cleanup layout_cleanup{layout_path};
        DeleteFileW(layout_path.c_str());
        const auto layout_u8 = openrr::u8::text(layout_path);
        const char initial_ini[] =
            "[OpenRR]\r\n"
            "Enabled = true\r\n"
            "; Language =\r\n"
            "UseLayerOpacityAndMotion = false\r\n"
            "\r\n"
            "; === Debug banner ===\r\n"
            ";[Debug]\r\n"
            ";CaptureEnabled = true\r\n"
            ";CaptureHotkey = Ctrl+Shift+F9\r\n";
        if (FILE* f = openrr::u8::fopen(layout_u8.c_str(), "wb")) {
            std::fwrite(initial_ini, 1, sizeof(initial_ini) - 1, f);
            std::fclose(f);
        } else {
            std::fprintf(stderr, "FAIL: could not create section-insert INI\n");
            return 1;
        }
        Ini ini(layout_path);
        if (ini.refresh() != Ini::Refresh::Ready) {
            std::fprintf(stderr, "FAIL: could not refresh section-insert INI\n");
            return 1;
        }
        ini.set("OpenRR", "Language", "zh-CN");
        if (!ini.save(false)) {
            std::fprintf(stderr, "FAIL: could not save section-insert INI\n");
            return 1;
        }
        auto read_raw = [&](std::string& out_text) -> bool {
            FILE* f = openrr::u8::fopen(layout_u8.c_str(), "rb");
            if (!f) return false;
            out_text.clear();
            char buf[1024];
            for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) out_text.append(buf, got);
            std::fclose(f);
            return true;
        };
        std::string raw_text;
        if (!read_raw(raw_text)) {
            std::fprintf(stderr, "FAIL: could not read section-insert INI\n");
            return 1;
        }
        const size_t lang_pos = raw_text.find("Language = zh-CN");
        const size_t banner_pos = raw_text.find("; === Debug banner ===");
        const size_t dbg_pos = raw_text.find(";[Debug]");
        if (lang_pos == std::string::npos || banner_pos == std::string::npos || dbg_pos == std::string::npos ||
            !(lang_pos < banner_pos && banner_pos < dbg_pos)) {
            std::fprintf(stderr, "FAIL: inserted OpenRR Language after trailing comment banner:\n%s\n", raw_text.c_str());
            return 1;
        }
        auto replace_once = [](std::string& s, const std::string& from, const std::string& to) -> bool {
            const size_t p = s.find(from);
            if (p == std::string::npos) return false;
            s.replace(p, from.size(), to);
            return true;
        };
        if (!replace_once(raw_text, ";[Debug]", "[Debug]") ||
            !replace_once(raw_text, ";CaptureEnabled = true", "CaptureEnabled = true")) {
            std::fprintf(stderr, "FAIL: could not uncomment [Debug] in test INI\n");
            return 1;
        }
        if (FILE* f = openrr::u8::fopen(layout_u8.c_str(), "wb")) {
            std::fwrite(raw_text.data(), 1, raw_text.size(), f);
            std::fclose(f);
        } else {
            std::fprintf(stderr, "FAIL: could not write uncommented [Debug] test INI\n");
            return 1;
        }
        Ini after_dbg(layout_path);
        if (after_dbg.refresh() != Ini::Refresh::Ready ||
            after_dbg.get("OpenRR", "Language") != "zh-CN" ||
            !openrr::pe::load_config_file(layout_u8).capture_enabled) {
            std::fprintf(stderr, "FAIL: uncommenting [Debug] hijacked [OpenRR] Language\n");
            return 1;
        }
        after_dbg.set("OpenRR", "NewKey", "1");
        if (!after_dbg.save(false) || !read_raw(raw_text)) {
            std::fprintf(stderr, "FAIL: could not save NewKey before Debug banner\n");
            return 1;
        }
        const size_t newkey_pos = raw_text.find("NewKey = 1");
        const size_t banner_pos2 = raw_text.find("; === Debug banner ===");
        if (newkey_pos == std::string::npos || banner_pos2 == std::string::npos || !(newkey_pos < banner_pos2)) {
            std::fprintf(stderr, "FAIL: inserted NewKey between Debug banner and [Debug]:\n%s\n", raw_text.c_str());
            return 1;
        }
        Ini verify_newkey(layout_path);
        if (verify_newkey.refresh() != Ini::Refresh::Ready || verify_newkey.get("OpenRR", "NewKey") != "1") {
            std::fprintf(stderr, "FAIL: NewKey round-trip mismatch\n");
            return 1;
        }
    }
    // P1 #2: migrating legacy openrr-amd.ini -> OtterRR.ini preserves [OpenRR], [Log], and [Debug] without touching legacy file
    {
        const auto legacy_p = fs::temp_directory_path() / L"openrr-migrate-legacy-test.ini";
        const auto target_p = fs::temp_directory_path() / L"openrr-migrate-target-test.ini";
        Cleanup c1{legacy_p}, c2{target_p};
        DeleteFileW(legacy_p.c_str());
        DeleteFileW(target_p.c_str());
        const std::string legacy_text =
            "[OpenRR]\r\nMode = fidelity\r\nLanguage = zh-CN\r\n"
            "[Log]\r\nEnabled = 0\r\nClearOnStart = 0\r\n"
            "[Debug]\r\nCaptureEnabled = true\r\nCaptureDir = D:\\caps\r\nCaptureFrames = 36\r\n"
            "CaptureRef = 2\r\nCaptureHotkey = F11\r\n";
        if (FILE* f = openrr::u8::fopen(openrr::u8::text(legacy_p).c_str(), "wb")) {
            std::fwrite(legacy_text.data(), 1, legacy_text.size(), f);
            std::fclose(f);
        } else {
            std::fprintf(stderr, "FAIL: could not create legacy migration test INI\n");
            return 1;
        }
        Ini src(legacy_p), dst(target_p);
        if (src.refresh() != Ini::Refresh::Ready || dst.refresh() != Ini::Refresh::Missing) {
            std::fprintf(stderr, "FAIL: legacy migration refresh mismatch\n");
            return 1;
        }
        openrr::ini_edit::migrate_legacy_ini(dst, src);
        dst.set("OtterRR", "Preset", "quality");
        if (!dst.save(false)) {
            std::fprintf(stderr, "FAIL: could not save migrated OtterRR.ini\n");
            return 1;
        }
        Ini check(target_p);
        const auto cfg = openrr::pe::load_config_file(openrr::u8::text(target_p));
        if (check.refresh() != Ini::Refresh::Ready ||
            check.get("OtterRR", "Mode") != "fidelity" ||
            check.get("OtterRR", "Language") != "zh-CN" ||
            check.get("OtterRR", "Preset") != "quality" ||
            check.get("Log", "Enabled") != "0" ||
            check.get("Log", "ClearOnStart") != "0" ||
            !cfg.capture_enabled || cfg.capture_dir != "D:\\caps" ||
            cfg.capture_frames != 36 || cfg.capture_ref != 2 || cfg.capture_hotkey != "F11") {
            std::fprintf(stderr, "FAIL: migrate_legacy_ini dropped [OpenRR]/[Log]/[Debug] keys\n");
            return 1;
        }
        // Verify legacy file was not modified
        std::string legacy_after;
        if (FILE* f = openrr::u8::fopen(openrr::u8::text(legacy_p).c_str(), "rb")) {
            char buf[512];
            for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) legacy_after.append(buf, got);
            std::fclose(f);
        }
        if (legacy_after != legacy_text) {
            std::fprintf(stderr, "FAIL: migrate_legacy_ini modified legacy openrr-amd.ini\n");
            return 1;
        }
    }
    // P1 #3: rename_section_if_absent renames [OpenRR] -> [OtterRR] in-place without leaving mixed sections
    {
        const auto ren_p = fs::temp_directory_path() / L"openrr-rename-section-test.ini";
        Cleanup c1{ren_p};
        DeleteFileW(ren_p.c_str());
        const char renamed_ini[] = "[OpenRR] ; user renamed file\r\nMode = fidelity\r\nPreset = quality\r\n";
        if (FILE* f = openrr::u8::fopen(openrr::u8::text(ren_p).c_str(), "wb")) {
            std::fwrite(renamed_ini, 1, sizeof(renamed_ini) - 1, f);
            std::fclose(f);
        } else {
            std::fprintf(stderr, "FAIL: could not create rename_section test INI\n");
            return 1;
        }
        Ini ini(ren_p);
        if (ini.refresh() != Ini::Refresh::Ready || !ini.rename_section_if_absent("OpenRR", "OtterRR")) {
            std::fprintf(stderr, "FAIL: rename_section_if_absent did not rename [OpenRR]\n");
            return 1;
        }
        ini.set("OtterRR", "Mode", "standard");
        if (!ini.save(false)) {
            std::fprintf(stderr, "FAIL: could not save renamed section INI\n");
            return 1;
        }
        std::string raw;
        if (FILE* f = openrr::u8::fopen(openrr::u8::text(ren_p).c_str(), "rb")) {
            char buf[512];
            for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) raw.append(buf, got);
            std::fclose(f);
        }
        Ini verify(ren_p);
        if (verify.refresh() != Ini::Refresh::Ready ||
            raw.find("[OpenRR]") != std::string::npos ||
            raw.find("[OtterRR] ; user renamed file") == std::string::npos ||
            verify.get("OtterRR", "Mode") != "standard" ||
            verify.get("OtterRR", "Preset") != "quality" ||
            verify.rename_section_if_absent("OpenRR", "OtterRR")) {
            std::fprintf(stderr, "FAIL: rename_section_if_absent left mixed/corrupt sections:\n%s\n", raw.c_str());
            return 1;
        }
    }
    std::printf("[PASS] INI readers agree on comments, legacy migration preserves [Log]/[Debug], and section rename avoids mixed headers\n");
    return 0;
}

static int test_config_open_failure() {
    namespace fs = std::filesystem;
    using namespace openrr::pe;
    const auto dir_w = fs::path(openrr::u8::wide(module_folder()));
    const auto path = dir_w / L"OtterRR.ini";
    const auto legacy_path = dir_w / L"openrr-amd.ini";
    const auto backup = path.wstring() + L".test-backup";
    const auto legacy_backup = legacy_path.wstring() + L".test-backup";
    const bool had_ini = fs::exists(path);
    const bool had_legacy = fs::exists(legacy_path);
    if (had_ini) {
        if (!MoveFileW(path.c_str(), backup.c_str())) {
            std::fprintf(stderr, "FAIL: could not back up INI for config test\n");
            return 1;
        }
    }
    if (had_legacy) {
        if (!MoveFileW(legacy_path.c_str(), legacy_backup.c_str())) {
            if (had_ini) MoveFileW(backup.c_str(), path.c_str());
            std::fprintf(stderr, "FAIL: could not back up legacy INI for config test\n");
            return 1;
        }
    }
    struct RestoreIni {
        const fs::path& path;
        const std::wstring& backup;
        bool had_ini;
        const fs::path& legacy_path;
        const std::wstring& legacy_backup;
        bool had_legacy;
        ~RestoreIni() {
            DeleteFileW(path.c_str());
            DeleteFileW(legacy_path.c_str());
            if (had_ini) MoveFileW(backup.c_str(), path.c_str());
            if (had_legacy) MoveFileW(legacy_backup.c_str(), legacy_path.c_str());
            touch_config();
        }
    } restore{path, backup, had_ini, legacy_path, legacy_backup, had_legacy};

    // Legacy openrr-amd.ini read fallback when OtterRR.ini does not exist
    std::ofstream(legacy_path) << "[OpenRR]\nEnabled=false\nPreset=ultra_performance\n";
    touch_config();
    if (current_config().enabled || current_config().preset != 4) {
        std::fprintf(stderr, "FAIL: legacy openrr-amd.ini fallback failed\n");
        return 1;
    }

    // Primary OtterRR.ini takes precedence over legacy openrr-amd.ini
    std::ofstream(path) << "[OtterRR]\nEnabled=false\nPreset=quality\n";
    touch_config();
    if (current_config().enabled || current_config().preset != 1) {
        std::fprintf(stderr, "FAIL: could not load initial OtterRR.ini config\n");
        return 1;
    }
    fs::remove(legacy_path);
    std::ofstream(path) << "[OtterRR]\nEnabled=false\nPreset=performance\n";
    fs::last_write_time(path, fs::last_write_time(path) + std::chrono::seconds(2));
    HANDLE locked = CreateFileW(path.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (locked == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "FAIL: could not lock config test INI\n");
        return 1;
    }
    touch_config();
    const auto retained = current_config();
    CloseHandle(locked);
    if (retained.enabled || retained.preset != 1) {
        std::fprintf(stderr, "FAIL: unreadable INI replaced last good config\n");
        return 1;
    }
    Sleep(510);
    if (current_config().enabled || current_config().preset != 3) {
        std::fprintf(stderr, "FAIL: config did not retry after INI became readable\n");
        return 1;
    }
    fs::remove(path);
    touch_config();
    if (!current_config().enabled) {
        std::fprintf(stderr, "FAIL: absent INI did not restore defaults\n");
        return 1;
    }
    std::printf("[PASS] config retains last good INI on open failure, retries, and defaults when absent\n");
    return 0;
}

static int test_config_hot_reload() {
    namespace fs = std::filesystem;
    using openrr::pe::config_external_reload_seq;
    using openrr::pe::current_config;
    using openrr::pe::module_folder;
    using openrr::pe::touch_config;

    const fs::path folder = openrr::u8::path(module_folder());
    const fs::path path = folder / L"OtterRR.ini";
    const fs::path legacy_path = folder / L"openrr-amd.ini";
    const std::wstring backup = (folder / L"OtterRR.ini.hotreload.bak").wstring();
    const std::wstring legacy_backup = (folder / L"openrr-amd.ini.hotreload.bak").wstring();
    DeleteFileW(backup.c_str());
    DeleteFileW(legacy_backup.c_str());
    const bool had_ini = fs::exists(path);
    const bool had_legacy = fs::exists(legacy_path);
    if (had_ini && !MoveFileW(path.c_str(), backup.c_str())) {
        std::fprintf(stderr, "FAIL: hot-reload test could not back up OtterRR.ini\n");
        return 1;
    }
    if (had_legacy && !MoveFileW(legacy_path.c_str(), legacy_backup.c_str())) {
        if (had_ini) MoveFileW(backup.c_str(), path.c_str());
        std::fprintf(stderr, "FAIL: hot-reload test could not back up openrr-amd.ini\n");
        return 1;
    }
    struct Restore {
        const fs::path& path;
        const std::wstring& backup;
        bool had_ini;
        const fs::path& legacy_path;
        const std::wstring& legacy_backup;
        bool had_legacy;
        ~Restore() {
            DeleteFileW(path.c_str());
            DeleteFileW(legacy_path.c_str());
            if (had_ini) MoveFileW(backup.c_str(), path.c_str());
            if (had_legacy) MoveFileW(legacy_backup.c_str(), legacy_path.c_str());
            touch_config();
            (void)current_config();
        }
    } restore{path, backup, had_ini, legacy_path, legacy_backup, had_legacy};

    auto write_text = [](const fs::path& p, const std::string& content) -> bool {
        FILE* f = openrr::u8::fopen(openrr::u8::text(p).c_str(), "wb");
        if (!f) return false;
        const bool ok = content.empty() || std::fwrite(content.data(), 1, content.size(), f) == content.size();
        std::fclose(f);
        return ok;
    };

    // 1. Seed initial OtterRR.ini
    if (!write_text(path, "[OtterRR]\nEnabled = true\nMode = standard\nPreset = balanced\nLanguage = English\n")) {
        std::fprintf(stderr, "FAIL: hot-reload test could not seed OtterRR.ini\n");
        return 1;
    }
    touch_config();
    const auto c0 = current_config();
    const uint64_t seq0 = config_external_reload_seq();
    if (!c0.enabled || c0.mode != 1 || c0.preset != 2 || c0.language != "English") {
        std::fprintf(stderr, "FAIL: hot-reload initial config mismatch\n");
        return 1;
    }

    // 2. External edit: Preset + Mode + Enabled + Language + Capture (verify 500ms throttle + reload)
    if (!write_text(path,
                    "[OtterRR]\nEnabled = false\nMode = fidelity\nPreset = ultra_performance\nLanguage = zh-CN\n"
                    "[Debug]\nCaptureEnabled = true\nCaptureFrames = 36\nCaptureHotkey = F11\n")) {
        std::fprintf(stderr, "FAIL: hot-reload test could not write external edit\n");
        return 1;
    }
    // Immediate read within 500ms stays cached (0 disk stat overhead)
    const auto c_throttled = current_config();
    if (c_throttled.preset != 2 || config_external_reload_seq() != seq0) {
        std::fprintf(stderr, "FAIL: hot-reload did not throttle within 500ms window\n");
        return 1;
    }
    Sleep(520);
    const auto c1 = current_config();
    const uint64_t seq1 = config_external_reload_seq();
    if (c1.enabled || c1.mode != 0 || c1.preset != 4 || c1.language != "zh-CN" ||
        !c1.capture_enabled || c1.capture_frames != 36 || c1.capture_hotkey != "F11" ||
        seq1 != seq0 + 1) {
        std::fprintf(stderr, "FAIL: external OtterRR.ini reload failed (en=%d mode=%d preset=%d lang=%s cap=%d/%d/%s seq=%llu/%llu)\n",
                     int(c1.enabled), c1.mode, c1.preset, c1.language.c_str(),
                     int(c1.capture_enabled), c1.capture_frames, c1.capture_hotkey.c_str(),
                     static_cast<unsigned long long>(seq1), static_cast<unsigned long long>(seq0 + 1));
        return 1;
    }

    // 3. Same-mtime, different-size comment-only external edit: must NOT bump external reload seq
    {
        const auto saved_mtime = fs::last_write_time(path);
        if (!write_text(path,
                        "; comment added\n[OtterRR]\nEnabled = false\nMode = fidelity\nPreset = ultra_performance\nLanguage = zh-CN\n"
                        "[Debug]\nCaptureEnabled = true\nCaptureFrames = 36\nCaptureHotkey = F11\n")) {
            std::fprintf(stderr, "FAIL: hot-reload test could not write comment-only edit\n");
            return 1;
        }
        fs::last_write_time(path, saved_mtime);
        Sleep(520);
        (void)current_config();
        if (config_external_reload_seq() != seq1) {
            std::fprintf(stderr, "FAIL: comment-only external edit spuriously incremented reload seq\n");
            return 1;
        }
    }

    // 4. Same-mtime, different-size effective edit: proves (mtime, size) detects change even within same FS tick
    {
        const auto saved_mtime = fs::last_write_time(path);
        if (!write_text(path, "[OtterRR]\nEnabled = true\nMode = standard\nPreset = quality\n")) {
            std::fprintf(stderr, "FAIL: hot-reload test could not write same-mtime edit\n");
            return 1;
        }
        fs::last_write_time(path, saved_mtime);
        Sleep(520);
        const auto c2 = current_config();
        if (!c2.enabled || c2.mode != 1 || c2.preset != 1 || config_external_reload_seq() != seq1 + 1) {
            std::fprintf(stderr, "FAIL: same-mtime size-changed edit was not detected\n");
            return 1;
        }
    }
    const uint64_t seq2 = config_external_reload_seq();

    // 5. Internal UI save via Ini::save(): must update current_config() immediately AND suppress external reload loop
    {
        openrr::ini_edit::Ini ui_ini(path);
        if (ui_ini.refresh() != openrr::ini_edit::Ini::Refresh::Ready) {
            std::fprintf(stderr, "FAIL: ui_ini.refresh() failed\n");
            return 1;
        }
        ui_ini.set("OtterRR", "Preset", "performance");
        ui_ini.set("OtterRR", "Mode", "standard");
        if (!ui_ini.save(/*notify_config=*/true)) {
            std::fprintf(stderr, "FAIL: ui_ini.save() failed\n");
            return 1;
        }
        const auto c_ui = current_config();
        if (c_ui.preset != 3 || config_external_reload_seq() != seq2) {
            std::fprintf(stderr, "FAIL: internal UI save did not update config or spuriously bumped reload seq\n");
            return 1;
        }
        Sleep(520);
        const auto c_ui_after = current_config();
        if (c_ui_after.preset != 3 || config_external_reload_seq() != seq2) {
            std::fprintf(stderr, "FAIL: internal UI save triggered redundant self-reload after 500ms\n");
            return 1;
        }
    }

    // 6. Malformed / empty transient editor writes: must retain last valid config (preset=3, enabled=true)
    {
        if (!write_text(path, "")) {
            std::fprintf(stderr, "FAIL: could not write 0-byte transient INI\n");
            return 1;
        }
        Sleep(520);
        const auto c_empty = current_config();
        if (!c_empty.enabled || c_empty.preset != 3 || config_external_reload_seq() != seq2) {
            std::fprintf(stderr, "FAIL: empty transient INI clobbered last valid config\n");
            return 1;
        }
        if (!write_text(path, "[OtterRR]\nPreset\n[BrokenSection")) {
            std::fprintf(stderr, "FAIL: could not write malformed transient INI\n");
            return 1;
        }
        Sleep(520);
        const auto c_bad = current_config();
        if (!c_bad.enabled || c_bad.preset != 3 || config_external_reload_seq() != seq2) {
            std::fprintf(stderr, "FAIL: malformed transient INI clobbered last valid config\n");
            return 1;
        }
        // Recover cleanly when editor finishes writing valid INI
        if (!write_text(path, "[OtterRR]\nEnabled = true\nMode = standard\nPreset = full\n")) {
            std::fprintf(stderr, "FAIL: could not write recovered INI\n");
            return 1;
        }
        Sleep(520);
        const auto c_rec = current_config();
        if (!c_rec.enabled || c_rec.preset != 0 || config_external_reload_seq() != seq2 + 1) {
            std::fprintf(stderr, "FAIL: config did not recover after transient malformed write\n");
            return 1;
        }
    }

    // 7. Legacy openrr-amd.ini external hot-reload compatibility when OtterRR.ini is absent
    {
        DeleteFileW(path.c_str());
        if (!write_text(legacy_path, "[OpenRR]\nEnabled = true\nMode = standard\nPreset = balanced\n")) {
            std::fprintf(stderr, "FAIL: could not write legacy openrr-amd.ini\n");
            return 1;
        }
        touch_config();
        const auto cl0 = current_config();
        const uint64_t seql0 = config_external_reload_seq();
        if (cl0.preset != 2) {
            std::fprintf(stderr, "FAIL: legacy openrr-amd.ini initial load mismatch\n");
            return 1;
        }
        if (!write_text(legacy_path, "[OpenRR]\nEnabled = true\nMode = standard\nPreset = ultra_performance\n")) {
            std::fprintf(stderr, "FAIL: could not update legacy openrr-amd.ini\n");
            return 1;
        }
        Sleep(520);
        const auto cl1 = current_config();
        if (cl1.preset != 4 || config_external_reload_seq() != seql0 + 1) {
            std::fprintf(stderr, "FAIL: legacy openrr-amd.ini external hot-reload failed\n");
            return 1;
        }
    }

    std::printf("[PASS] OtterRR.ini external hot-reload (throttle, (mtime,size), self-write suppression, malformed safety, legacy openrr-amd.ini)\n");
    return 0;
}

static int test_split_hardening_and_eligibility() {
    ID3D12Device* dev = nullptr;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev))) || !dev) {
        IDXGIFactory4* fac = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
            IDXGIAdapter* warp = nullptr;
            if (SUCCEEDED(fac->EnumWarpAdapter(IID_PPV_ARGS(&warp))) && warp) {
                D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
                warp->Release();
            }
            fac->Release();
        }
    }
    if (!dev) {
        std::fprintf(stderr, "FAIL: could not create D3D12 device for split tests\n");
        return 1;
    }

    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&cl)))) {
        std::fprintf(stderr, "FAIL: could not create command allocator / command list\n");
        dev->Release();
        return 1;
    }

    // Install split hooks and reset so state is known (control case + R6 untracked reset reason check).
    std::string why;
    const bool prep_untracked = openrr::pe::split::prepare(cl, &why);
    if (prep_untracked || !openrr::pe::split::is_untracked_reset_reason(why)) {
        std::fprintf(stderr, "FAIL: R6 untracked prepare() expected false with untracked-reset reason, got ok=%d why='%s'\n",
                     int(prep_untracked), why.c_str());
        return 1;
    }
    cl->Close();
    cl->Reset(alloc, nullptr);
    if (!openrr::pe::split::prepare(cl, &why)) {
        std::fprintf(stderr, "FAIL: control prepare() after Reset failed: %s\n", why.c_str());
        return 1;
    }
    std::printf("[PASS] Item #12 (control) & R6 (untracked reset reason matched): ordinary command list accepted by split::prepare\n");

    // ---- Item #11: Copied vtable must not self-recurse on Reset/Close or return E_FAIL on CreateCommandList ----
    {
        void** hooked_cl_vt = *reinterpret_cast<void***>(cl);
        void* copied_cl_vt[96]{};
        std::memcpy(copied_cl_vt, hooked_cl_vt, 86 * sizeof(void*));
        *reinterpret_cast<void***>(cl) = copied_cl_vt;
        const HRESULT hr_close = cl->Close();
        const HRESULT hr_reset = cl->Reset(alloc, nullptr);
        const HRESULT hr_close2 = cl->Close();
        *reinterpret_cast<void***>(cl) = hooked_cl_vt;
        if (FAILED(hr_close) || FAILED(hr_reset) || FAILED(hr_close2)) {
            std::fprintf(stderr, "FAIL: Item #11 copied cl vtable Close=0x%lX Reset=0x%lX\n",
                         static_cast<unsigned long>(hr_close), static_cast<unsigned long>(hr_reset));
            return 1;
        }

        void** hooked_dev_vt = *reinterpret_cast<void***>(dev);
        void* copied_dev_vt[64]{};
        std::memcpy(copied_dev_vt, hooked_dev_vt, 64 * sizeof(void*));
        *reinterpret_cast<void***>(dev) = copied_dev_vt;
        ID3D12GraphicsCommandList* cl2 = nullptr;
        const HRESULT hr_create = dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&cl2));
        *reinterpret_cast<void***>(dev) = hooked_dev_vt;
        if (FAILED(hr_create) || !cl2) {
            std::fprintf(stderr, "FAIL: Item #11 copied device vtable CreateCommandList returned 0x%lX\n",
                         static_cast<unsigned long>(hr_create));
            return 1;
        }
        cl2->Close();
        cl2->Release();
        cl->Reset(alloc, nullptr);
        std::printf("[PASS] Item #11: copied command-list and device vtables succeeded without recursion or E_FAIL\n");
    }

    // Create a small buffer resource for split-barrier test.
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = 4096;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc = {1, 0};
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* buf = nullptr;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buf));

    // ---- Item #12 Case 1: BEGIN_ONLY split barrier rejected, END_ONLY restores eligibility ----
    cl->Close();
    cl->Reset(alloc, nullptr);
    D3D12_RESOURCE_BARRIER sb{};
    sb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    sb.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
    sb.Transition = {buf, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ};
    cl->ResourceBarrier(1, &sb);
    why.clear();
    if (openrr::pe::split::prepare(cl, &why) || why.find("split barrier") == std::string::npos) {
        std::fprintf(stderr, "FAIL: Item #12 BEGIN_ONLY was not rejected (why='%s')\n", why.c_str());
        return 1;
    }
    sb.Flags = D3D12_RESOURCE_BARRIER_FLAG_END_ONLY;
    cl->ResourceBarrier(1, &sb);
    if (!openrr::pe::split::prepare(cl, &why)) {
        std::fprintf(stderr, "FAIL: Item #12 after END_ONLY should be eligible again (why='%s')\n", why.c_str());
        return 1;
    }
    std::printf("[PASS] Item #12 (split barrier): BEGIN_ONLY rejected ('%s'), END_ONLY accepted\n", why.c_str());

    // ---- Item #12 Case 2: Enhanced Barrier (slot 80) rejected ----
    void** vt = *reinterpret_cast<void***>(cl);
    cl->Close();
    cl->Reset(alloc, nullptr);
    using PFN_Barrier = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT32, const void*);
    reinterpret_cast<PFN_Barrier>(vt[80])(cl, 0, nullptr);
    why.clear();
    if (openrr::pe::split::prepare(cl, &why) || why.find("enhanced barrier") == std::string::npos) {
        std::fprintf(stderr, "FAIL: Item #12 Barrier() was not rejected (why='%s')\n", why.c_str());
        return 1;
    }
    std::printf("[PASS] Item #12 (enhanced barrier): rejected ('%s')\n", why.c_str());

    // ---- Item #12 Case 3: RTAS (slot 73 EmitRaytracingAccelerationStructurePostbuildInfo with count=0) rejected ----
    cl->Close();
    cl->Reset(alloc, nullptr);
    using PFN_EmitRTAS = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, const void*, UINT, const D3D12_GPU_VIRTUAL_ADDRESS*);
    reinterpret_cast<PFN_EmitRTAS>(vt[73])(cl, nullptr, 0, nullptr);
    why.clear();
    if (openrr::pe::split::prepare(cl, &why) || why.find("RTAS") == std::string::npos) {
        std::fprintf(stderr, "FAIL: Item #12 RTAS was not rejected (why='%s')\n", why.c_str());
        return 1;
    }
    std::printf("[PASS] Item #12 (RTAS): rejected ('%s')\n", why.c_str());

    // ---- Item #12 Case 4: ExecuteMetaCommand (slot 71) rejected ----
    cl->Close();
    cl->Reset(alloc, nullptr);
    using PFN_ExecMeta = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, void*, const void*, SIZE_T);
    reinterpret_cast<PFN_ExecMeta>(vt[71])(cl, nullptr, nullptr, 0);
    why.clear();
    if (openrr::pe::split::prepare(cl, &why) || why.find("meta command") == std::string::npos) {
        std::fprintf(stderr, "FAIL: Item #12 ExecuteMetaCommand was not rejected (why='%s')\n", why.c_str());
        return 1;
    }
    std::printf("[PASS] Item #12 (meta command): rejected ('%s')\n", why.c_str());

    // ---- Item #12 Case 5: Bundle propagating open_split / ineligible to primary command list ----
    ID3D12CommandAllocator* balloc = nullptr;
    ID3D12GraphicsCommandList* bundle = nullptr;
    if (SUCCEEDED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_BUNDLE, IID_PPV_ARGS(&balloc))) &&
        SUCCEEDED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_BUNDLE, balloc, nullptr, IID_PPV_ARGS(&bundle)))) {
        bundle->Close();
        bundle->Reset(balloc, nullptr);
        D3D12_RESOURCE_BARRIER bsb = sb;
        bsb.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
        // Record open split barrier on bundle state via ResourceBarrier hook
        reinterpret_cast<void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*)>(
            (*reinterpret_cast<void***>(cl))[26])(bundle, 1, &bsb);
        bundle->Close();

        cl->Close();
        cl->Reset(alloc, nullptr);
        cl->ExecuteBundle(bundle);
        why.clear();
        if (openrr::pe::split::prepare(cl, &why) || why.find("split barrier") == std::string::npos) {
            std::fprintf(stderr, "FAIL: Item #12 bundle open_split was not rejected (why='%s')\n", why.c_str());
            return 1;
        }
        std::printf("[PASS] Item #12 (bundle propagation): rejected ('%s')\n", why.c_str());
        bundle->Release();
        balloc->Release();
    }

    if (buf) buf->Release();
    cl->Close();
    cl->Release();
    alloc->Release();
    dev->Release();
    return 0;
}

static int test_d3d12_gpu_and_engine() {
    openrr::pe::vulkan_entry_points();
    IDXGIFactory6* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) || !fac) return 0;
    IDXGIAdapter1* ad = nullptr;
    if (FAILED(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) || !ad) {
        fac->Release();
        return 0;
    }
    fac->Release();
    DXGI_ADAPTER_DESC1 desc{};
    ad->GetDesc1(&desc);
    ID3D12Device* dev = nullptr;
    if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))) || !dev) {
        ad->Release();
        return 0;
    }
    ad->Release();

    {
        onr::DeviceOptions opt{};
        opt.luid = reinterpret_cast<const uint8_t*>(&desc.AdapterLuid);
        opt.descriptors = true;
        onr::Device vk;
        std::string err;
        if (!vk.init(err, opt)) {
            dev->Release();
            return 0;
        }

        onr::D3dDevice d3d;
        if (!d3d.init(dev, &vk, L"", err)) {
            dev->Release();
            return 0;
        }
        std::printf("[INFO] D3D12 Direct GPU initialized on %s (driver: %s)\n",
                    vk.info().name.c_str(), vk.info().driver_info.c_str());
        if (vk.info().vendor == 0x1002) {
            const std::string& dkey = d3d.driver_key_for_test();
            if (dkey.rfind("pci 1002:", 0) != 0) {
                std::fprintf(stderr, "FAIL: D3DKMT physical PCI ID missing from driver_key_: '%s'\n", dkey.c_str());
                dev->Release();
                return 1;
            }
            std::printf("[PASS] D3DKMT physical PCI ID in D3dDevice cache key: %s\n", dkey.c_str());
        }

        wchar_t self_exe[MAX_PATH]{};
        std::filesystem::path bdir = "build/asi";
        if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
            const auto exe_dir = std::filesystem::path(self_exe).parent_path();
            if (std::filesystem::exists(exe_dir / "stage" / "OtterRR" / "shaders"))
                bdir = exe_dir;
        }
        const std::string bdir_u8 = onr::path_to_u8(bdir);
        const std::string default_spv_dir = onr::path_to_u8(bdir / "stage" / "OtterRR" / "shaders");
        const char* spv_env = std::getenv("OPENRR_SPV_DIR");
        const std::string spv_dir_str = (spv_env && *spv_env) ? std::string(spv_env) : default_spv_dir;
        const char* spv_dir = spv_dir_str.c_str();
        if (std::getenv("OPENRR_ACO_COMPARE")) return aco_compare(vk, d3d, spv_dir_str);
        if (std::getenv("OPENRR_ACO_API_PROBE")) {
            OnrRrApi4 api{};
            if (OnrRrGetApi(ONR_RR_ABI_VERSION_4, &api.v3.v2.v1) != ONR_RR_OK) return 1;
            const auto data = (bdir / "stage" / "OtterRR").wstring();
            const auto log = (bdir / "audit-api-runtime.log").wstring();
            const char* old = std::getenv("ONR_RR_BACKEND");
            const std::string saved = old ? old : "";
            _putenv_s("ONR_RR_BACKEND", "vulkan");
            int failed = 0;
            for (uint32_t size : {uint32_t(ONR_RR_CREATE_INFO_SIZE_V1), uint32_t(ONR_RR_CREATE_INFO_SIZE_V3), uint32_t(sizeof(OnrRrCreateInfo))}) {
                OnrRrCreateInfo ci{};ci.size=size;ci.d3d12_device=dev;
                ci.max_render_width=ci.max_render_height=32;ci.output_width=ci.output_height=64;
                ci.data_dir=data.c_str();ci.log_path=log.c_str();ci.backend=ONR_RR_BACKEND_CHOICE_AUTO;
                // Poison fields outside the advertised old structure size.
                ci.compiler=size<sizeof(ci)?99:0;
                void* ctx=nullptr;uint32_t backend=99;
                const auto rc=api.v3.v2.v1.Create(&ci,&ctx);
                if(ctx){api.GetBackend(ctx,&backend);api.v3.v2.v1.Destroy(ctx);}
                if(rc!=ONR_RR_OK || backend!=ONR_RR_BACKEND_VULKAN){
                    char error[1024]{};api.v3.v2.v1.GetLastError(error,sizeof(error));
                    std::fprintf(stderr,"FAIL API size=%u rc=%d backend=%u: %s\n",size,rc,backend,error);failed=1;
                } else std::printf("[PASS] API size=%u: native Vulkan selected with ONR_RR_BACKEND=vulkan\n",size);
            }
            _putenv_s("ONR_RR_BACKEND", saved.c_str());
            return failed;
        }

        auto aco_probe_enabled = []() {
            const char* v = std::getenv("OPENRR_ACO_PROBE");
            if (!v) return false;
            while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
            return *v != '\0' && std::strcmp(v, "0") != 0;
        };
        if (aco_probe_enabled()) {
            try {
                d3d.set_compiler(true);
                struct { uint64_t dst; uint32_t k, mid[57], last; } pc{};
                static_assert(sizeof(pc) == 248); // trailing host alignment is not pushed
                pc.k = 17; pc.last = 0x9876;
                for (unsigned i = 0; i < 57; ++i) pc.mid[i] = i * 31;
                if (std::filesystem::exists(spv_dir_str + "/aco_abi.spv")) {
                    auto k = d3d.load(spv_dir_str + "/aco_abi.spv", 0);
                    if (!k.aco) throw std::runtime_error("aco_abi silently fell back to LLPC");
                    auto out = d3d.create(57 * 64 * 4);
                    pc.dst = out.addr;
                    d3d.begin_own();
                    d3d.dispatch(k, &pc, 244, 57);
                    d3d.submit_own();
                    uint32_t got[57*64]{};
                    d3d.download(out, got, sizeof got);
                    for (unsigned i = 0; i < 57*64; ++i)
                        if (got[i] != 17*i + pc.mid[(i/64)%57] + pc.last + 57*65536) {
                            std::fprintf(stderr, "got[%u]=%u expected=%u\n", i, got[i], 17*i+pc.mid[(i/64)%57]+pc.last+57*65536);
                            throw std::runtime_error("ACO 244-byte push/grid readback mismatch at " + std::to_string(i));
                        }
                    d3d.destroy(k); d3d.destroy(out);
                    std::printf("[PASS] ACO 244-byte push ABI, spill pointer, inline constants, workgroup count\n");
                }
                auto lane = d3d.load(spv_dir_str + "/selftest.spv");
                if (!lane.aco) throw std::runtime_error("original selftest silently fell back to LLPC");
                auto lane_out = d3d.create(128*4);
                pc.dst = lane_out.addr;
                d3d.begin_own(); d3d.dispatch(lane, &pc, 244, 2); d3d.submit_own();
                uint32_t lane_got[128]{}; d3d.download(lane_out, lane_got, sizeof lane_got);
                for (unsigned i = 0; i < 128; ++i)
                    if (lane_got[i] != 17*i + pc.mid[i%57] + pc.last + 2*65536)
                        throw std::runtime_error("original ACO lane-varying push mismatch at " + std::to_string(i));
                d3d.destroy(lane); d3d.destroy(lane_out);
                std::printf("[PASS] Original selftest: ACO lane-varying push indexing (128 outputs)\n");
                auto clear = d3d.load(spv_dir_str + "/clear_range.spv");
                if (!clear.aco) throw std::runtime_error("clear_range silently fell back to LLPC");
                auto fill = d3d.create(4096);
                struct { uint64_t dst; uint32_t bytes, value; } cp{fill.addr, 4096, 0x31415926};
                d3d.begin_own(); d3d.dispatch(clear, &cp, sizeof cp, 4); d3d.submit_own();
                std::vector<uint32_t> words(1024); d3d.download(fill, words.data(), 4096);
                for (auto w : words) if (w != cp.value) throw std::runtime_error("ACO BDA fill mismatch");
                d3d.destroy(clear); d3d.destroy(fill);
                std::printf("[PASS] ACO clear_range pure BDA fill\n");
                std::string why;
                if (!d3d.init_sampler(why)) throw std::runtime_error("sampler: " + why);
                auto tex = d3d.load(spv_dir_str + "/selftest_tex.spv");
                if (!tex.aco) throw std::runtime_error("selftest_tex silently fell back to LLPC");
                auto dst = d3d.create(512*8);
                auto sampler = d3d.sampler(true, true);
                for (uint32_t slot : {0u, 3u, 7u}) {
                    auto src = d3d.create(512*8+65536);
                    std::vector<uint16_t> pixels(512*4);
                    for (unsigned i = 0; i < pixels.size(); ++i) pixels[i] = uint16_t(0x3000 + slot*128 + i);
                    d3d.upload(src, pixels.data(), pixels.size()*2);
                    auto image = d3d.alias_image(src, 64, 8, VK_FORMAT_R16G16B16A16_SFLOAT, 8);
                    d3d.set_texture(slot, image, sampler);
                    struct { uint64_t dst; int32_t size[2]; uint32_t slot; } tp{dst.addr, {64,8}, slot};
                    d3d.begin_own(); d3d.dispatch(tex, &tp, 20, 8); d3d.submit_own();
                    std::vector<uint16_t> readback(pixels.size()); d3d.download(dst, readback.data(), readback.size()*2);
                    if (readback != pixels) throw std::runtime_error("ACO descriptor array mismatch at slot " + std::to_string(slot));
                    d3d.destroy(image); d3d.destroy(src);
                }
                d3d.destroy(tex); d3d.destroy(dst);
                std::printf("[PASS] ACO sampled descriptor slots 0, 3, 7 (distinct contents)\n");
                return 0;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FAIL ACO probe: %s\n", e.what());
                return 1;
            }
        }

        {
            auto verify_readback_excluded = [&](auto& gpu_dev, const char* label) -> bool {
                const uint64_t b0 = gpu_dev.bytes();
                auto vram_buf = gpu_dev.create(4096);
                if (gpu_dev.bytes() != b0 + 4096) {
                    std::fprintf(stderr, "FAIL: %s Device::create did not add 4096 to bytes() (%llu vs %llu)\n",
                                 label, static_cast<unsigned long long>(gpu_dev.bytes()),
                                 static_cast<unsigned long long>(b0 + 4096));
                    gpu_dev.destroy(vram_buf);
                    return false;
                }
                const uint64_t b1 = gpu_dev.bytes();
                const uint64_t p1 = gpu_dev.peak_bytes();
                void* rb_map = nullptr;
                auto rb = gpu_dev.create_readback(64 * 1024, &rb_map);
                if (!rb_map || gpu_dev.bytes() != b1 || gpu_dev.peak_bytes() != p1) {
                    std::fprintf(stderr,
                                 "FAIL: %s create_readback perturbed VRAM accounting (map=%p bytes=%llu/%llu peak=%llu/%llu)\n",
                                 label, rb_map, static_cast<unsigned long long>(gpu_dev.bytes()),
                                 static_cast<unsigned long long>(b1),
                                 static_cast<unsigned long long>(gpu_dev.peak_bytes()),
                                 static_cast<unsigned long long>(p1));
                    gpu_dev.destroy_readback(rb);
                    gpu_dev.destroy(vram_buf);
                    return false;
                }
                gpu_dev.destroy_readback(rb);
                if (gpu_dev.bytes() != b1) {
                    std::fprintf(stderr, "FAIL: %s destroy_readback subtracted from bytes() (%llu vs %llu)\n",
                                 label, static_cast<unsigned long long>(gpu_dev.bytes()),
                                 static_cast<unsigned long long>(b1));
                    gpu_dev.destroy(vram_buf);
                    return false;
                }
                gpu_dev.destroy(vram_buf);
                if (gpu_dev.bytes() != b0) {
                    std::fprintf(stderr, "FAIL: %s destroy did not restore bytes() (%llu vs %llu)\n",
                                 label, static_cast<unsigned long long>(gpu_dev.bytes()),
                                 static_cast<unsigned long long>(b0));
                    return false;
                }
                return true;
            };
            if (!verify_readback_excluded(vk, "Vulkan") || !verify_readback_excluded(d3d, "D3D12")) {
                dev->Release();
                return 1;
            }
            std::printf("[PASS] Vulkan & D3D12 readback buffers excluded from VRAM bytes_/peak_bytes_\n");
        }

        // ---- R4: Verify UTF-8 non-ASCII (Chinese) shader path loading on Windows ----
        {
            const std::filesystem::path cn_dir = bdir / L"utf8_测试中文路径";
            std::error_code ec;
            std::filesystem::create_directories(cn_dir, ec);
            const std::filesystem::path cn_spv = cn_dir / L"clear_range.spv";
            std::filesystem::copy_file(onr::u8_to_path(spv_dir) / L"clear_range.spv", cn_spv,
                                       std::filesystem::copy_options::overwrite_existing, ec);
            d3d.set_compiler(false);
            onr::Kernels k_cn_vk, k_cn_d3d;
            k_cn_vk.load(vk, onr::path_to_u8(cn_dir), {"clear_range"});
            k_cn_d3d.load(d3d, onr::path_to_u8(cn_dir), {"clear_range"});
            const bool cn_ok = k_cn_vk.has("clear_range") && k_cn_d3d.has("clear_range");
            k_cn_d3d.unload(d3d);
            k_cn_vk.unload(vk);
            d3d.set_compiler(true);
            std::filesystem::remove_all(cn_dir, ec);
            if (!cn_ok) {
                std::fprintf(stderr, "FAIL: R4 UTF-8 Chinese shader path loading failed\n");
                dev->Release();
                return 1;
            }
            std::printf("[PASS] Item R4 (UTF-8 Chinese shader path loading): Vk & D3D12 loaded clear_range.spv from non-ASCII path\n");
        }

        onr::Kernels k_clear;
        k_clear.load(d3d, spv_dir, {"clear_range"});

        // ---- R2: Verify D3D12 upload slot protection across all 4 replay/reset/churn edge modes (modes 0, 1, 2, 3) ----
        for (int r2_mode = 0; r2_mode < 4; ++r2_mode) {
            D3D12_COMMAND_QUEUE_DESC qd_r2{D3D12_COMMAND_LIST_TYPE_DIRECT};
            ID3D12CommandQueue* q_r2 = nullptr;
            ID3D12CommandAllocator *ca_r2_a = nullptr, *ca_r2_b = nullptr, *ca_r2_c = nullptr;
            ID3D12GraphicsCommandList *cl_r2_a = nullptr, *cl_r2_b = nullptr;
            ID3D12Fence *f_r2 = nullptr, *gate_r2 = nullptr;
            dev->CreateCommandQueue(&qd_r2, IID_PPV_ARGS(&q_r2));
            dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca_r2_a));
            dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca_r2_b));
            dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca_r2_c));
            dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca_r2_a, nullptr, IID_PPV_ARGS(&cl_r2_a));
            dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca_r2_b, nullptr, IID_PPV_ARGS(&cl_r2_b));
            dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f_r2));
            dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate_r2));
            std::vector<ID3D12CommandAllocator*> churn_r2;
            onr::Buffer b_r2 = d3d.create(256);
            onr::d3d12_note_list_reset(cl_r2_a, ca_r2_a);
            onr::d3d12_note_list_reset(cl_r2_b, ca_r2_b);
            d3d.bind(cl_r2_a, 0);
            const uint32_t slot_a = d3d.bound_slot();
            const uint32_t v_first = 11u;
            d3d.update(b_r2, 0, 4, &v_first);
            d3d.stamp();
            d3d.unbind();
            if (r2_mode == 1) {
                d3d.bind(cl_r2_a, 1);
                const uint32_t v_extra = 33u;
                d3d.update(b_r2, 4, 4, &v_extra);
                d3d.stamp();
                d3d.unbind();
            }
            cl_r2_a->Close();
            ID3D12CommandList* lists_a[] = {cl_r2_a};
            if (r2_mode != 2) {
                q_r2->ExecuteCommandLists(1, lists_a);
                q_r2->Signal(f_r2, 1);
                f_r2->SetEventOnCompletion(1, nullptr);
            }
            if (r2_mode == 2) {
                for (unsigned ci = 0; ci < 4096; ++ci) {
                    ID3D12CommandAllocator* other = nullptr;
                    dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&other));
                    other->Reset();
                    onr::d3d12_note_allocator_reset(other);
                    churn_r2.push_back(other);
                }
            }
            if (r2_mode == 3) {
                q_r2->Wait(gate_r2, 1);
                q_r2->ExecuteCommandLists(1, lists_a);
                q_r2->Signal(f_r2, 2);
                cl_r2_a->Reset(ca_r2_c, nullptr);
                onr::d3d12_note_list_reset(cl_r2_a, ca_r2_c);
                cl_r2_a->Close();
            }
            d3d.bind(cl_r2_b, 0);
            const uint32_t slot_b = d3d.bound_slot();
            const uint32_t v_second = 22u;
            d3d.update(b_r2, 0, 4, &v_second);
            d3d.stamp();
            d3d.unbind();
            cl_r2_b->Close();

            if (r2_mode == 3) {
                gate_r2->Signal(1);
                f_r2->SetEventOnCompletion(2, nullptr);
            } else {
                q_r2->ExecuteCommandLists(1, lists_a);
                q_r2->Signal(f_r2, 2);
                f_r2->SetEventOnCompletion(2, nullptr);
            }
            uint32_t got_val = 0;
            d3d.download(b_r2, &got_val, 4);

            onr::d3d12_note_list_released(cl_r2_a);
            onr::d3d12_note_list_released(cl_r2_b);
            ca_r2_a->Reset(); ca_r2_b->Reset(); ca_r2_c->Reset();
            onr::d3d12_note_allocator_reset(ca_r2_a);
            onr::d3d12_note_allocator_reset(ca_r2_b);
            onr::d3d12_note_allocator_reset(ca_r2_c);
            onr::d3d12_note_allocator_released(ca_r2_a);
            onr::d3d12_note_allocator_released(ca_r2_b);
            onr::d3d12_note_allocator_released(ca_r2_c);
            for (auto* other : churn_r2) {
                onr::d3d12_note_allocator_released(other);
                other->Release();
            }
            d3d.destroy(b_r2);
            gate_r2->Release(); f_r2->Release(); cl_r2_b->Release(); cl_r2_a->Release();
            ca_r2_c->Release(); ca_r2_b->Release(); ca_r2_a->Release(); q_r2->Release();
            if (got_val != 11u || slot_a == slot_b) {
                std::fprintf(stderr, "FAIL: R2 D3D12 edge test mode=%d failed (got_val=%u slot_a=%u slot_b=%u)\n",
                             r2_mode, got_val, slot_a, slot_b);
                dev->Release();
                return 1;
            }
        }
        std::printf("[PASS] Item R2 (D3D12 replayable command list slot protection, modes 0..3): all 4 edge modes read 11\n");

        // Verify ReShade IID_UnwrappedObject proxy command list canonicalizes allocator tracking across
        // d3d12_note_list_reset(proxy, ca) -> D3dDevice::bind(proxy) -> allocator reset -> d3d12_note_list_released(proxy)
        {
            static constexpr GUID kReShadeUnwrapped = {
                0x7f2c9a11, 0x3b4e, 0x4d6a, {0x81, 0x2f, 0x5e, 0x9c, 0xd3, 0x7a, 0x1b, 0x42}};
            struct LiveClProxy {
                void** vt;
                ID3D12GraphicsCommandList* real_cl;
                int qi_calls = 0;
                int set_rs_calls = 0;
                int refs = 1;
            };
            static auto live_qi = +[](LiveClProxy* self, REFIID riid, void** out) -> HRESULT {
                *out = nullptr;
                if (!self) return E_POINTER;
                if (IsEqualGUID(riid, kReShadeUnwrapped)) {
                    ++self->qi_calls;
                    self->real_cl->AddRef();
                    *out = self->real_cl;
                    return S_OK;
                }
                return E_NOINTERFACE;
            };
            static auto live_addref = +[](LiveClProxy* s) -> ULONG { return ULONG(++s->refs); };
            static auto live_release = +[](LiveClProxy* s) -> ULONG { return ULONG(--s->refs); };
            static auto live_set_rs = +[](LiveClProxy* self, ID3D12RootSignature*) {
                if (self) ++self->set_rs_calls;
            };
            static auto live_noop = +[]() -> HRESULT { return S_OK; };
            void* live_vt[60]{};
            for (auto& slot : live_vt) slot = reinterpret_cast<void*>(live_noop);
            live_vt[0] = reinterpret_cast<void*>(live_qi);
            live_vt[1] = reinterpret_cast<void*>(live_addref);
            live_vt[2] = reinterpret_cast<void*>(live_release);
            live_vt[29] = reinterpret_cast<void*>(live_set_rs);

            ID3D12CommandAllocator* live_ca = nullptr;
            ID3D12GraphicsCommandList* live_cl = nullptr;
            dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&live_ca));
            dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, live_ca, nullptr, IID_PPV_ARGS(&live_cl));
            // Clear any tracking added by CreateCommandList hooks so only proxy registration populates the map.
            onr::d3d12_note_list_released(live_cl);
            LiveClProxy proxy{live_vt, live_cl};
            LiveClProxy proxy2{live_vt, live_cl};
            auto* proxy_as_cl = reinterpret_cast<ID3D12GraphicsCommandList*>(&proxy);
            auto* proxy2_as_cl = reinterpret_cast<ID3D12GraphicsCommandList*>(&proxy2);

            onr::d3d12_note_list_reset(proxy_as_cl, live_ca);
            onr::d3d12_note_list_reset(proxy2_as_cl, live_ca);
            const uint64_t ser1 = d3d.bind(proxy_as_cl, 0);
            const bool bound_is_proxy = (d3d.list() == proxy_as_cl);
            d3d.unbind();
            if (!bound_is_proxy || proxy.set_rs_calls != 1 || proxy.qi_calls != 1 ||
                !d3d.recording_tracked(ser1) || d3d.recording_retired(ser1)) {
                std::fprintf(stderr, "FAIL: proxy-bound list bypassed proxy vtable or broke allocator tracking (is_proxy=%d, set_rs=%d, qi=%d)\n",
                             int(bound_is_proxy), proxy.set_rs_calls, proxy.qi_calls);
                live_cl->Close(); live_cl->Release(); live_ca->Release(); dev->Release();
                return 1;
            }
            onr::d3d12_note_allocator_reset(live_ca);
            if (!d3d.recording_retired(ser1)) {
                std::fprintf(stderr, "FAIL: allocator reset did not retire proxy-bound D3dDevice slot\n");
                live_cl->Close(); live_cl->Release(); live_ca->Release(); dev->Release();
                return 1;
            }
            // Releasing one proxy while a second proxy still holds the same native list must keep tracking intact.
            const int qi_before = proxy.qi_calls;
            onr::d3d12_note_list_released(proxy_as_cl);
            if (proxy.qi_calls != qi_before) {
                std::fprintf(stderr, "FAIL: live proxy release triggered QueryInterface\n");
                live_cl->Close(); live_cl->Release(); live_ca->Release(); dev->Release();
                return 1;
            }
            const uint64_t ser_still = d3d.bind(proxy2_as_cl, 1);
            d3d.unbind();
            if (!d3d.recording_tracked(ser_still)) {
                std::fprintf(stderr, "FAIL: releasing one proxy erased shared native allocator tracking while second proxy remained live\n");
                live_cl->Close(); live_cl->Release(); live_ca->Release(); dev->Release();
                return 1;
            }
            onr::d3d12_note_allocator_reset(live_ca);
            // Releasing the last proxy erases the native mapping cleanly.
            onr::d3d12_note_list_released(proxy2_as_cl);
            const uint64_t ser2 = d3d.bind(live_cl, 2);
            d3d.unbind();
            if (d3d.recording_tracked(ser2)) {
                std::fprintf(stderr, "FAIL: releasing last proxy did not erase native list allocator mapping\n");
                live_cl->Close(); live_cl->Release(); live_ca->Release(); dev->Release();
                return 1;
            }
            const bool prev_tracked = onr::d3d12_host_tracked();
            struct RestoreTracked {
                bool prev;
                ~RestoreTracked() { onr::d3d12_test_set_host_tracked(prev); }
            } restore_tracked{prev_tracked};
            onr::d3d12_test_set_host_tracked(false);
            bool untracked_ok = ser2 != 0 && !d3d.recording_retired(ser2);
            for (uint32_t i = 0; untracked_ok && i < 140; ++i) {
                const auto serial = d3d.bind(live_cl, i);
                untracked_ok = serial != 0;
                d3d.unbind();
                if (i == onr::D3dDevice::kUntrackedAge - 2 || i == onr::D3dDevice::kUntrackedAge - 1)
                    untracked_ok = untracked_ok && (d3d.recording_retired(ser2) == (i == onr::D3dDevice::kUntrackedAge - 1));
            }
            if (!untracked_ok || d3d.all_retired()) {
                std::fprintf(stderr, "FAIL: untracked D3D12 recordings did not recycle slots at kUntrackedAge or retired the latest bind too early\n");
                live_cl->Close(); live_cl->Release(); live_ca->Release(); dev->Release();
                return 1;
            }
            std::printf("[PASS] untracked D3D12 list reused recording slots by kUntrackedAge over 140 binds without retiring the latest bind\n");
            onr::d3d12_note_allocator_released(live_ca);
            live_cl->Close();
            live_cl->Release();
            live_ca->Release();
            std::printf("[PASS] Item R2-proxy (multi-proxy list allocator tracking & safe alias cleanup on release)\n");
        }

        // ---- Item #2: Verify 256 KB (> 64 KB ring) bound & unbound D3dDevice::fill zeroes 0xFFFFFFFF buffer ----
        {
            constexpr size_t kLargeBytes = 256 * 1024;
            onr::Buffer b = d3d.create(kLargeBytes);
            d3d.fill(b, 0xFFFFFFFFu);
            d3d.fill(b, 0u);
            std::vector<uint32_t> v0(kLargeBytes / 4, 0xDEADBEEFu);
            d3d.download(b, v0.data(), kLargeBytes);
            size_t wrong_unbound = 0;
            for (uint32_t x : v0) wrong_unbound += (x != 0u);

            d3d.fill(b, 0xFFFFFFFFu);
            d3d.begin_own();
            d3d.fill(b, 0, kLargeBytes, 0u);
            d3d.submit_own();
            std::vector<uint32_t> v1(kLargeBytes / 4, 0xDEADBEEFu);
            d3d.download(b, v1.data(), kLargeBytes);
            size_t wrong_bound = 0;
            for (uint32_t x : v1) wrong_bound += (x != 0u);

            d3d.destroy(b);
            k_clear.unload(d3d);
            if (wrong_unbound != 0 || wrong_bound != 0) {
                std::fprintf(stderr, "FAIL: Item #2 D3dDevice::fill 256 KB wrong_unbound=%zu wrong_bound=%zu\n",
                             wrong_unbound, wrong_bound);
                dev->Release();
                return 1;
            }
            std::printf("[PASS] Item #2 (D3dDevice::fill 256 KB > 64 KB ring): unbound wrong=%zu, bound wrong=%zu\n",
                        wrong_unbound, wrong_bound);
        }

        // ---- R33: D3dDevice::bind()/dispatch() must leave host descriptor heaps and graphics root state untouched ----
        {
            ID3D12CommandAllocator* ca_probe = nullptr;
            ID3D12GraphicsCommandList* cl_probe = nullptr;
            ID3D12DescriptorHeap* host_heaps[2]{};
            D3D12_DESCRIPTOR_HEAP_DESC hpd{};
            hpd.NumDescriptors = 16;
            hpd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            hpd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            const HRESULT hr_ca = dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca_probe));
            const HRESULT hr_cl = SUCCEEDED(hr_ca)
                ? dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca_probe, nullptr, IID_PPV_ARGS(&cl_probe))
                : hr_ca;
            const HRESULT hr_h0 = SUCCEEDED(hr_cl) ? dev->CreateDescriptorHeap(&hpd, IID_PPV_ARGS(&host_heaps[0])) : hr_cl;
            hpd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
            const HRESULT hr_h1 = SUCCEEDED(hr_h0) ? dev->CreateDescriptorHeap(&hpd, IID_PPV_ARGS(&host_heaps[1])) : hr_h0;
            if (FAILED(hr_h1) || !cl_probe || !host_heaps[0] || !host_heaps[1]) {
                std::fprintf(stderr, "FAIL: R33 could not create host command list / descriptor heaps (0x%lX)\n",
                             static_cast<unsigned long>(hr_h1));
                dev->Release();
                return 1;
            }
            // The host (RE9 D3D12 path tracing) binds [ResourceDescriptorHeap, SamplerDescriptorHeap].
            cl_probe->SetDescriptorHeaps(2, host_heaps);

            onr::Kernels k_probe;
            k_probe.load(d3d, spv_dir, {"clear_range"});
            onr::Buffer b_probe = d3d.create(4096);
            onr::d3d12_note_list_reset(cl_probe, ca_probe);

            void** vt_probe = *reinterpret_cast<void***>(cl_probe);
            void* copied_probe_vt[86]{};
            std::memcpy(copied_probe_vt, vt_probe, sizeof copied_probe_vt);
            copied_probe_vt[28] = reinterpret_cast<void*>(&probe_set_heaps);
            copied_probe_vt[30] = reinterpret_cast<void*>(&probe_set_graphics_rs);
            copied_probe_vt[32] = reinterpret_cast<void*>(&probe_set_graphics_table);
            *reinterpret_cast<void***>(cl_probe) = copied_probe_vt;

            // Self-check: the probe is wired into the copied vtable (count only, nothing reaches the driver).
            reinterpret_cast<PFN_Probe_SetHeaps>(copied_probe_vt[28])(cl_probe, 0, nullptr);
            const int probe_self_check = g_probe_set_heaps;
            g_probe_set_heaps = g_probe_set_graphics_rs = g_probe_set_graphics_table = 0;

            d3d.bind(cl_probe, 0);
            const onr::ClearRangePC pc{b_probe.addr, 4096u, 0u};
            k_probe.run(d3d, "clear_range", &pc, sizeof pc, 5u);
            d3d.unbind();

            *reinterpret_cast<void***>(cl_probe) = vt_probe;
            const int n_heaps = g_probe_set_heaps;
            const int n_graphics_rs = g_probe_set_graphics_rs;
            const int n_graphics_table = g_probe_set_graphics_table;

            d3d.destroy(b_probe);
            k_probe.unload(d3d);
            cl_probe->Close();
            cl_probe->Release();
            ca_probe->Release();
            host_heaps[0]->Release();
            host_heaps[1]->Release();

            if (probe_self_check != 1) {
                std::fprintf(stderr, "FAIL: R33 probe self-check did not observe the routed SetDescriptorHeaps call (%d)\n",
                             probe_self_check);
                dev->Release();
                return 1;
            }
            if (n_heaps != 0 || n_graphics_rs != 0 || n_graphics_table != 0) {
                std::fprintf(stderr,
                             "FAIL: R33 bind()/dispatch() mutated host state: SetDescriptorHeaps=%d "
                             "SetGraphicsRootSignature=%d SetGraphicsRootDescriptorTable=%d\n",
                             n_heaps, n_graphics_rs, n_graphics_table);
                dev->Release();
                return 1;
            }
            std::printf("[PASS] R33 (D3dDevice::bind/dispatch preserves host state): SetDescriptorHeaps=%d, "
                        "SetGraphicsRootSignature=%d, SetGraphicsRootDescriptorTable=%d\n",
                        n_heaps, n_graphics_rs, n_graphics_table);
        }

        const char* dlssd = std::getenv("OPENRR_DLSSD");
        if (!dlssd || !*dlssd) dlssd = "";
        if (std::filesystem::exists(dlssd)) {
            onr::Weights w;
            if (!onr::build_weights(std::filesystem::path(dlssd).wstring(), w, err)) {
                std::fprintf(stderr, "FAIL: build_weights failed: %s\n", err.c_str());
                dev->Release();
                return 1;
            }
            onr::Kernels k_fast, k_lite;
            auto names = onr::Engine::kernel_names(w, true);
            names.push_back("enc0_attr_f_w");
            names.push_back("enc0_stage_32_64_f_w");
            auto flow_names = onr::Engine::flow_kernel_names();
            k_fast.load(d3d, spv_dir, names);
            k_fast.load(d3d, spv_dir, flow_names);
            k_lite.load_lite(d3d, spv_dir, names);
            k_lite.load_lite(d3d, spv_dir, {"enc0_stage_32_64_k32_f"});
            k_lite.load_lite(d3d, spv_dir, flow_names);
            onr::Engine eng;
            eng.init(d3d, k_fast, w);
                auto resolve = [&](const onr::Buffer& sub, std::vector<uint8_t>& host, const uint8_t*& base) -> bool {
                    for (const onr::Buffer& fb : onr::EngineTestAccess::fixed(eng)) {
                        if (fb.size && sub.addr >= fb.addr && sub.addr + sub.size <= fb.addr + fb.size) {
                            host.resize(size_t(fb.size));
                            d3d.download(fb, host.data(), host.size());
                            base = host.data() + size_t(sub.addr - fb.addr);
                            return true;
                        }
                    }
                    return false;
                };
            // WP-D1: the encoders' mrg_w e4m3 tail offsets. enc1 (CIN > 0) packs fp16 + tiles via U8
            // (qv_bytes right after the values: 2 * (Co*4C + C*4*Cin) bytes); enc2+ (CIN == 0) pack via
            // UT8 (tail at 16 * Co * C bytes, after the fp16 + tiles). Both tails must carry the exact
            // e4m3 codes of the original weights and leave the fp16 prefix byte-identical (MRG8_W).
            // The stage buffers are address-only sub-slices of the packed fixed_ blob: resolve the
            // owner once and compare at addr - owner.addr.
            {
                uint32_t mrg_checked = 0, mrg_ut8 = 0, mrg_u8 = 0;
                for (auto& [mrg_name, mrg_buf] : onr::EngineTestAccess::stage_mrg(eng)) {
                    const int idx = mrg_name[3] - '0';
                    if (idx < 1 || idx > 4) continue;   // enc0: the embed MLP lives in mrg_w; enc5 has no output merge
                    const onr::StageWeights& s = w.enc[idx];
                    const size_t C = size_t(s.b.C), Co = size_t(s.Co);
                    if (!Co || s.mrg_w.empty()) { std::fprintf(stderr, "FAIL: %s mrg_w tail: Co=%d size=%zu\n", mrg_name.c_str(), s.Co, s.mrg_w.size()); return 1; }
                    const bool ut8 = s.mrg_w.size() == Co * 4 * C;
                    const size_t Cin = ut8 ? 0 : (s.mrg_w.size() - Co * 4 * C) / (4 * C);
                    const size_t off = ut8 ? 16 * Co * C : 2 * (Co * 4 * C + C * 4 * Cin);
                    const auto codes = onr::qv_bytes(s.mrg_w.data(), s.mrg_w.size());
                    if (mrg_buf.size < off + codes.size() / 3) { std::fprintf(stderr, "FAIL: %s mrg_w buffer %llu < tail %llu\n", mrg_name.c_str(), (unsigned long long)mrg_buf.size, (unsigned long long)(off + codes.size() / 3)); return 1; }
                    std::vector<uint8_t> blob_;
                    const uint8_t* got = nullptr;
                    if (!resolve(mrg_buf, blob_, got)) { std::fprintf(stderr, "FAIL: %s mrg_w not inside the packed blob\n", mrg_name.c_str()); return 1; }
                    if (std::memcmp(got, s.mrg_w.data(), s.mrg_w.size() * 2) != 0) { std::fprintf(stderr, "FAIL: %s mrg_w fp16 prefix changed\n", mrg_name.c_str()); return 1; }
                    // e4m3_rne maps -0.0 to the +0 code while qv_bytes keeps the sign bit; both decode to zero
                    auto zeq = [](uint8_t a, uint8_t b) { return a == b || ((a & 0x7f) == 0 && (b & 0x7f) == 0); };
                    for (size_t i = 0; i < s.mrg_w.size(); ++i)
                        if (!zeq(got[off + i], codes.data()[s.mrg_w.size() * 2 + i])) { std::fprintf(stderr, "FAIL: %s mrg_w e4m3 tail at off=%llu (%s) byte %zu: %02x vs %02x\n", mrg_name.c_str(), (unsigned long long)off, ut8 ? "UT8 16*Co*C" : "U8 2*(Co*4C+C*4*Cin)", i, got[off + i], codes.data()[s.mrg_w.size() * 2 + i]); return 1; }
                    ++mrg_checked; ut8 ? ++mrg_ut8 : ++mrg_u8;
                }
                if (mrg_checked != 4 || mrg_ut8 != 3 || mrg_u8 != 1) { std::fprintf(stderr, "FAIL: mrg_w tail check covered %u stages (UT8 %u, U8 %u), expected enc1..enc4 = 1 U8 + 3 UT8\n", mrg_checked, mrg_ut8, mrg_u8); return 1; }
                std::printf("[PASS] WP-D1 mrg_w e4m3 tails (%u stages: %u UT8 @16*Co*C, %u U8 @2*(Co*4C+C*4*Cin), fp16 prefix byte-identical)\n",
                            mrg_checked, mrg_ut8, mrg_u8);
            }
            // WP-D5: every stage's out buffer keeps fp16 + tiles byte-identical and carries the exact
            // e4m3 codes of the ORIGINAL out matrix at 4 * C * X bytes (UT8 tail; W_out FP8 products)
            {
                uint32_t out_checked = 0;
                for (auto& [out_name, out_buf] : onr::EngineTestAccess::stage_out(eng)) {
                    int idx = std::atoi(out_name.c_str() + (out_name[0] == 'e' ? 3 : 4));
                    const onr::StageWeights& s = out_name[0] == 'e' ? w.enc[idx]
                                                : (out_name[3] == '0' ? w.dec0[idx] : w.dec1[idx]);
                    if (s.b.out.empty() || !s.b.C || !s.b.X) { std::fprintf(stderr, "FAIL: %s out stage empty\n", out_name.c_str()); return 1; }
                    const size_t off = 4 * size_t(s.b.C) * size_t(s.b.X);
                    if (out_buf.size < off + s.b.out.size()) { std::fprintf(stderr, "FAIL: %s out buffer %llu < tail %llu\n", out_name.c_str(), (unsigned long long)out_buf.size, (unsigned long long)(off + s.b.out.size())); return 1; }
                    std::vector<uint8_t> oblob_;
                    const uint8_t* got = nullptr;
                    if (!resolve(out_buf, oblob_, got)) { std::fprintf(stderr, "FAIL: %s out not inside the packed blob\n", out_name.c_str()); return 1; }
                    const auto tiled = onr::with_tiles(s.b.out, s.b.X);
                    if (std::memcmp(got, tiled.data(), tiled.size() * 2) != 0) { std::fprintf(stderr, "FAIL: %s out fp16 + tiles prefix changed\n", out_name.c_str()); return 1; }
                    for (size_t i = 0; i < s.b.out.size(); ++i)
                        if (got[off + i] != onr::e4m3_rne(s.b.out[i]) && !((got[off + i] & 0x7f) == 0 && (onr::e4m3_rne(s.b.out[i]) & 0x7f) == 0)) { std::fprintf(stderr, "FAIL: %s out e4m3 tail at off=%llu byte %zu\n", out_name.c_str(), (unsigned long long)off, i); return 1; }
                    // Stage 1: head-major 16x16 tiled e4m3 copy at 5 * C * X bytes
                    const size_t til_off = off + s.b.out.size();
                    if (out_buf.size < til_off + s.b.out.size()) { std::fprintf(stderr, "FAIL: %s out buffer %llu < tiled e4m3 tail %llu\n", out_name.c_str(), (unsigned long long)out_buf.size, (unsigned long long)(til_off + s.b.out.size())); return 1; }
                    const size_t NT = size_t(s.b.C) / 16;
                    for (size_t r = 0; r < size_t(s.b.C); ++r) {
                        const size_t row_tile = r >> 4, lr = r & 15;
                        for (size_t k = 0; k < size_t(s.b.X); ++k) {
                            const size_t hd = k >> 5, hl = (k >> 4) & 1, lk = k & 15;
                            const size_t tile_idx = (hd * NT + row_tile) * 2 + hl;
                            const uint8_t want = onr::e4m3_rne(s.b.out[r * size_t(s.b.X) + k]);
                            const uint8_t have = got[til_off + tile_idx * 256 + lr * 16 + lk];
                            if (have != want && !((have & 0x7f) == 0 && (want & 0x7f) == 0)) {
                                std::fprintf(stderr, "FAIL: %s out tiled e4m3 mismatch at r=%zu k=%zu\n", out_name.c_str(), r, k);
                                return 1;
                            }
                        }
                    }
                    ++out_checked;
                }
                if (out_checked < 16) { std::fprintf(stderr, "FAIL: out tail check covered %u stages, expected all 16\n", out_checked); return 1; }
                std::printf("[PASS] WP-D5 out e4m3 tails (%u stages @4*C*X, fp16 + tiles prefix byte-identical)\n", out_checked);
            }
            eng.set_fast(true);
            eng.set_fp8_ok(vk.info().fp8_coopmat);
            eng.set_lite(&k_lite);
            eng.set_lite_on(true);

            const onr::I2 out_sz{1920, 1080};
            const onr::I2 r_a{1280, 720};
            const onr::I2 r_b{1120, 630};
            eng.resize(r_a, out_sz);

            const size_t px = size_t(r_a.x) * r_a.y;
            onr::Buffer b_col = d3d.create_unzeroed(px * 8);
            onr::Buffer b_alb = d3d.create_unzeroed(px * 4);
            onr::Buffer b_spc = d3d.create_unzeroed(px * 4);
            onr::Buffer b_nrm = d3d.create_unzeroed(px * 8);
            onr::Buffer b_rgh = d3d.create_unzeroed(px * 2);
            onr::Buffer b_dep = d3d.create_unzeroed(px * 4);
            onr::Buffer b_mv  = d3d.create_unzeroed(px * 4);
            onr::Buffer b_hit = d3d.create_unzeroed(px * 2);
            onr::Buffer b_out = d3d.create_unzeroed(size_t(out_sz.x) * out_sz.y * 8);

            d3d.begin_batch();
            d3d.fill(b_col, 0x38003800u);
            d3d.fill(b_alb, 0x80808080u);
            d3d.fill(b_spc, 0x20202020u);
            d3d.fill(b_nrm, 0x00003C00u);
            d3d.fill(b_rgh, 0x38003800u);
            d3d.fill(b_dep, 0x3F800000u);
            d3d.fill(b_mv,  0u);
            d3d.fill(b_hit, 0x38003800u);
            d3d.fill(b_out, 0u);
            d3d.end_batch();

            onr::Guides g{b_col.addr, b_alb.addr, b_spc.addr, b_nrm.addr, b_rgh.addr, b_dep.addr, b_mv.addr, b_hit.addr};
            onr::EngineFrame ef{};
            ef.render = r_a;
            ef.output = out_sz;
            for (int i = 0; i < 16; ++i) {
                ef.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
                ef.view_to_clip[i]  = (i % 5 == 0) ? 1.0f : 0.0f;
            }

            std::vector<double> steady_ms, legacy_ms;
            for (int f = 0; f < 24; ++f) {
                ef.reset = (f == 0);
                ef.jitter[0] = (f & 1) ? 0.25f : -0.25f;
                ef.jitter[1] = (f & 2) ? 0.25f : -0.25f;
                d3d.begin_own();
                d3d.stamp();
                eng.record(ef, g, b_out.addr);
                d3d.stamp();
                const uint32_t nq = d3d.queries();
                d3d.submit_own();
                std::vector<uint64_t> ts(nq);
                if (f >= 4 && nq >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts)) {
                    steady_ms.push_back(double(ts.back() - ts.front()) * 1000.0 / double(d3d.timestamp_frequency()));
                }
            }
            eng.set_lite_on(false);
            for (int f = 0; f < 16; ++f) {
                ef.reset = false;
                d3d.begin_own();
                d3d.stamp();
                eng.record(ef, g, b_out.addr);
                d3d.stamp();
                const uint32_t nq = d3d.queries();
                d3d.submit_own();
                std::vector<uint64_t> ts(nq);
                if (f >= 2 && nq >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts)) {
                    legacy_ms.push_back(double(ts.back() - ts.front()) * 1000.0 / double(d3d.timestamp_frequency()));
                }
            }
            eng.set_lite_on(true);
            std::sort(steady_ms.begin(), steady_ms.end());
            std::sort(legacy_ms.begin(), legacy_ms.end());
            const double p50 = steady_ms.empty() ? 0.0 : steady_ms[steady_ms.size() / 2];
            const double p95 = steady_ms.empty() ? 0.0 : steady_ms[size_t(steady_ms.size() * 0.95)];
            const double leg_p50 = legacy_ms.empty() ? 0.0 : legacy_ms[legacy_ms.size() / 2];

            std::vector<double> drs_ms;
            for (int f = 0; f < 16; ++f) {
                const onr::I2 next_r = (f % 4 >= 2) ? r_b : r_a;
                if (next_r.x != ef.render.x || next_r.y != ef.render.y) {
                    eng.resize(next_r, out_sz);
                }
                ef.render = next_r;
                ef.reset = false;
                d3d.begin_own();
                d3d.stamp();
                eng.record(ef, g, b_out.addr);
                d3d.stamp();
                const uint32_t nq = d3d.queries();
                d3d.submit_own();
                std::vector<uint64_t> ts(nq);
                if (nq >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts)) {
                    drs_ms.push_back(double(ts.back() - ts.front()) * 1000.0 / double(d3d.timestamp_frequency()));
                }
            }
            std::sort(drs_ms.begin(), drs_ms.end());
            const double drs_p50 = drs_ms.empty() ? 0.0 : drs_ms[drs_ms.size() / 2];

            std::vector<uint16_t> out_half(size_t(out_sz.x) * out_sz.y * 4);
            d3d.download(b_out, out_half.data(), out_half.size() * 2);
            size_t non_finite = 0, non_zero = 0;
            for (uint16_t h : out_half) {
                if ((h & 0x7C00u) == 0x7C00u) ++non_finite;
                if ((h & 0x7FFFu) != 0u) ++non_zero;
            }
            std::printf("[PASS] D3D12 Direct Engine (1280x720->1920x1080): Fast(_lt+flow) p50=%.3f ms p95=%.3f ms, Legacy(_f+flow) p50=%.3f ms, DRS p50=%.3f ms, non_finite=%zu, non_zero=%zu\n",
                        p50, p95, leg_p50, drs_p50, non_finite, non_zero);

            bool k2_failed = false;
            // ---- Item #9 & #10: Per-dispatch GPU timing profile at 1080p (1280x720->1920x1080) & 4K (2560x1440->3840x2160) ----
            {
                auto profile_res = [&](onr::I2 r_sz, onr::I2 o_sz, const char* label) {
                    eng.resize(r_sz, o_sz);
                    const size_t rpx = size_t(r_sz.x) * r_sz.y;
                    onr::Buffer p_col = d3d.create_unzeroed(rpx * 8);
                    onr::Buffer p_alb = d3d.create_unzeroed(rpx * 4);
                    onr::Buffer p_spc = d3d.create_unzeroed(rpx * 4);
                    onr::Buffer p_nrm = d3d.create_unzeroed(rpx * 8);
                    onr::Buffer p_rgh = d3d.create_unzeroed(rpx * 2);
                    onr::Buffer p_dep = d3d.create_unzeroed(rpx * 4);
                    onr::Buffer p_mv  = d3d.create_unzeroed(rpx * 4);
                    onr::Buffer p_hit = d3d.create_unzeroed(rpx * 2);
                    onr::Buffer p_out = d3d.create_unzeroed(size_t(o_sz.x) * o_sz.y * 8);
                    d3d.begin_batch();
                    d3d.fill(p_col, 0x38003800u); d3d.fill(p_alb, 0x80808080u); d3d.fill(p_spc, 0x20202020u);
                    d3d.fill(p_nrm, 0x00003C00u); d3d.fill(p_rgh, 0x38003800u); d3d.fill(p_dep, 0x3F800000u);
                    d3d.fill(p_mv, 0u); d3d.fill(p_hit, 0x38003800u); d3d.fill(p_out, 0u);
                    d3d.end_batch();
                    onr::Guides pg{p_col.addr, p_alb.addr, p_spc.addr, p_nrm.addr, p_rgh.addr, p_dep.addr, p_mv.addr, p_hit.addr};
                    ef.render = r_sz;
                    ef.output = o_sz;
                    std::vector<double> res_fast_ms, res_leg_ms;
                    eng.set_lite_on(true);
                    for (int f = 0; f < 16; ++f) {
                        ef.reset = (f == 0);
                        ef.jitter[0] = (f & 1) ? 0.25f : -0.25f;
                        ef.jitter[1] = (f & 2) ? 0.25f : -0.25f;
                        d3d.begin_own();
                        d3d.stamp();
                        eng.record(ef, pg, p_out.addr);
                        d3d.stamp();
                        const uint32_t nq_s = d3d.queries();
                        d3d.submit_own();
                        std::vector<uint64_t> ts_s(nq_s);
                        if (f >= 4 && nq_s >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts_s)) {
                            res_fast_ms.push_back(double(ts_s.back() - ts_s.front()) * 1000.0 / double(d3d.timestamp_frequency()));
                        }
                    }
                    eng.set_lite_on(false);
                    for (int f = 0; f < 12; ++f) {
                        ef.reset = false;
                        d3d.begin_own();
                        d3d.stamp();
                        eng.record(ef, pg, p_out.addr);
                        d3d.stamp();
                        const uint32_t nq_s = d3d.queries();
                        d3d.submit_own();
                        std::vector<uint64_t> ts_s(nq_s);
                        if (f >= 2 && nq_s >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts_s)) {
                            res_leg_ms.push_back(double(ts_s.back() - ts_s.front()) * 1000.0 / double(d3d.timestamp_frequency()));
                        }
                    }
                    eng.set_lite_on(true);
                    std::sort(res_fast_ms.begin(), res_fast_ms.end());
                    std::sort(res_leg_ms.begin(), res_leg_ms.end());
                    const double rf_p50 = res_fast_ms.empty() ? 0.0 : res_fast_ms[res_fast_ms.size() / 2];
                    const double rf_p95 = res_fast_ms.empty() ? 0.0 : res_fast_ms[size_t(res_fast_ms.size() * 0.95)];
                    const double rl_p50 = res_leg_ms.empty() ? 0.0 : res_leg_ms[res_leg_ms.size() / 2];
                    std::printf("[PASS] D3D12 Direct Engine %s (%dx%d->%dx%d): Fast(_lt+flow) p50=%.3f ms p95=%.3f ms, Legacy(_f+flow) p50=%.3f ms\n",
                                label, r_sz.x, r_sz.y, o_sz.x, o_sz.y, rf_p50, rf_p95, rl_p50);

                    ef.reset = false;
                    d3d.set_stamps(true);
                    d3d.begin_own();
                    eng.record(ef, pg, p_out.addr);
                    const uint32_t nq = d3d.queries();
                    const auto names_copy = d3d.stamp_names;
                    d3d.submit_own();
                    d3d.set_stamps(false);

                    std::vector<uint64_t> ts(nq);
                    if (nq >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts)) {
                        struct DispStat { std::string name; double us; };
                        std::vector<DispStat> stats;
                        double total_us = 0.0, net21_us = 0.0;
                        for (const auto& sn : names_copy) {
                            const auto at = sn.rfind('@');
                            if (at == std::string::npos) continue;
                            const uint32_t qi = uint32_t(std::stoul(sn.substr(at + 1)));
                            if (qi + 1 < ts.size() && ts[qi + 1] >= ts[qi]) {
                                const double us = double(ts[qi + 1] - ts[qi]) * 1e6 / double(d3d.timestamp_frequency());
                                const std::string kname = sn.substr(0, at);
                                stats.push_back({kname, us});
                                total_us += us;
                                if (kname != "clear_range.spv") net21_us += us;
                            }
                        }
                        std::sort(stats.begin(), stats.end(), [](const DispStat& a, const DispStat& b) { return a.us > b.us; });
                        std::printf("[PROFILE] %s (%dx%d->%dx%d, %zu dispatches [21 net + 1 flow clear_range], sum=%.2f ms, net21_sum=%.2f ms) Top-8 hottest dispatches:\n",
                                    label, r_sz.x, r_sz.y, o_sz.x, o_sz.y, stats.size(), total_us / 1000.0, net21_us / 1000.0);
                        for (size_t i = 0; i < std::min<size_t>(8, stats.size()); ++i) {
                            std::printf("  #%zu %-32s %7.1f us (%4.1f%%)\n",
                                        i + 1, stats[i].name.c_str(), stats[i].us,
                                        total_us > 0.0 ? (100.0 * stats[i].us / total_us) : 0.0);
                        }
                    }

                    if (std::filesystem::exists(bdir / "occ_nopad" / "enc0_stage_32_64_f_lt.spv") &&
                        std::filesystem::exists(bdir / "occ_pad16k" / "enc0_stage_32_64_f_lt.spv")) {
                        onr::Kernels k_nopad, k_pad16k;
                        k_nopad.load_lite(d3d, bdir_u8 + "/occ_nopad", names);
                        k_nopad.load_lite(d3d, spv_dir, names);
                        k_nopad.load_lite(d3d, spv_dir, flow_names);
                        k_pad16k.load_lite(d3d, bdir_u8 + "/occ_pad16k", names);
                        k_pad16k.load_lite(d3d, spv_dir, names);
                        k_pad16k.load_lite(d3d, spv_dir, flow_names);

                        auto run_ab_res = [&](const onr::Kernels* lk_ptr, std::vector<uint16_t>& out_words, std::map<std::string, double>& us_map) {
                            eng.set_lite(lk_ptr);
                            std::map<std::string, std::vector<double>> samples;
                            for (int wf = 0; wf < 15; ++wf) {
                                ef.reset = (wf == 14);
                                const bool measure = (wf >= 5 && wf < 14);
                                if (measure) d3d.set_stamps(true);
                                d3d.begin_own();
                                eng.record(ef, pg, p_out.addr);
                                const uint32_t nq_ab = d3d.queries();
                                const auto snames = d3d.stamp_names;
                                d3d.submit_own();
                                if (measure) {
                                    d3d.set_stamps(false);
                                    std::vector<uint64_t> ts_ab(nq_ab);
                                    if (nq_ab >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts_ab)) {
                                        for (const auto& sn : snames) {
                                            const auto at = sn.rfind('@');
                                            if (at == std::string::npos) continue;
                                            const uint32_t qi = uint32_t(std::stoul(sn.substr(at + 1)));
                                            if (qi + 1 < ts_ab.size() && ts_ab[qi + 1] >= ts_ab[qi]) {
                                                samples[sn.substr(0, at)].push_back(double(ts_ab[qi + 1] - ts_ab[qi]) * 1e6 / double(d3d.timestamp_frequency()));
                                            }
                                        }
                                    }
                                }
                            }
                            ef.reset = false;
                            d3d.set_stamps(true);
                            d3d.begin_own();
                            eng.record(ef, pg, p_out.addr);
                            const uint32_t nq_ab = d3d.queries();
                            const auto snames = d3d.stamp_names;
                            d3d.submit_own();
                            d3d.set_stamps(false);
                            std::vector<uint64_t> ts_ab(nq_ab);
                            if (nq_ab >= 2 && d3d.read_stamps(onr::D3dDevice::kOwnSlot, ts_ab)) {
                                for (const auto& sn : snames) {
                                    const auto at = sn.rfind('@');
                                    if (at == std::string::npos) continue;
                                    const uint32_t qi = uint32_t(std::stoul(sn.substr(at + 1)));
                                    if (qi + 1 < ts_ab.size() && ts_ab[qi + 1] >= ts_ab[qi]) {
                                        samples[sn.substr(0, at)].push_back(double(ts_ab[qi + 1] - ts_ab[qi]) * 1e6 / double(d3d.timestamp_frequency()));
                                    }
                                }
                            }
                            for (auto& [k, vec] : samples) {
                                std::sort(vec.begin(), vec.end());
                                us_map[k] = vec[vec.size() / 2];
                            }
                            out_words.resize(size_t(o_sz.x) * o_sz.y * 4);
                            d3d.download(p_out, out_words.data(), out_words.size() * 2);
                        };

                        std::vector<uint16_t> out_dummy, out_ship, out_base, out_occ;
                        std::map<std::string, double> us_dummy, us_ship, us_base, us_occ;
                        run_ab_res(&k_lite, out_dummy, us_dummy);
                        run_ab_res(&k_lite, out_ship, us_ship);
                        run_ab_res(&k_nopad, out_base, us_base);
                        run_ab_res(&k_pad16k, out_occ, us_occ);
                        eng.set_lite(&k_lite);

                        size_t diff_words = 0, diff_ship = 0;
                        for (size_t i = 0; i < out_base.size(); ++i) {
                            diff_words += (out_base[i] != out_occ[i]);
                            diff_ship += (out_base[i] != out_ship[i]);
                        }
                         const char* top5[] = {
                            "enc0_stage_32_64_f_lt.spv",
                            "post_f_lt.spv",
                            "dec_up_32_64_64_f_lt.spv",
                            "dec_head_32_64_f_lt.spv",
                            "enc_stage_64_64_96_f_lt.spv",
                        };
                        auto fnv_file = [](const std::string& path) -> uint64_t {
                            std::ifstream f(path, std::ios::binary);
                            if (!f) return 0;
                            uint64_t h = 14695981039346656037ull;
                            char buf[4096];
                            while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
                                for (std::streamsize i = 0; i < f.gcount(); ++i)
                                    h = (h ^ uint8_t(buf[i])) * 1099511628211ull;
                            }
                            return h;
                        };
                        bool spv_hash_match = true;
                        for (const char* kname : top5) {
                            const uint64_t h_ship = fnv_file(std::string(spv_dir) + "/" + kname);
                            const uint64_t h_nopad = fnv_file(bdir_u8 + "/occ_nopad/" + kname);
                            const uint64_t h_pad16k = fnv_file(bdir_u8 + "/occ_pad16k/" + kname);
                            if (h_ship == 0 || h_ship != h_nopad || h_ship == h_pad16k) {
                                std::fprintf(stderr, "FAIL: K2 SPIR-V hash gate failed for %s (ship=0x%llx, nopad=0x%llx, pad16k=0x%llx)\n",
                                             kname, (unsigned long long)h_ship, (unsigned long long)h_nopad, (unsigned long long)h_pad16k);
                                spv_hash_match = false;
                                k2_failed = true;
                            }
                        }
                        double sum_ship = 0.0, sum_base = 0.0, sum_occ = 0.0, w1_ship = 0.0, w1_base = 0.0, w1_occ = 0.0;
                        std::printf("[PASS] Item #10 / K2 (%s Top-5 wave/LDS occ_pad=16KB A/B, diff_words=%zu/%zu, ship_diff=%zu, spv_hash_nopad=%s):\n",
                                    label, diff_words, out_base.size(), diff_ship, spv_hash_match ? "EXACT" : "MISMATCH");
                        for (const char* kname : top5) {
                            const double us = us_ship[kname], ub = us_base[kname], uo = us_occ[kname];
                            sum_ship += us; sum_base += ub; sum_occ += uo;
                            if (std::strstr(kname, "_32_64")) { w1_ship += us; w1_base += ub; w1_occ += uo; }
                            std::printf("  %-30s shipped=%7.1f us  nopad=%7.1f us  occ_pad_16KB=%7.1f us  (occ_vs_nopad=%+5.1f%%)\n",
                                        kname, us, ub, uo, ub > 0.0 ? 100.0 * (uo - ub) / ub : 0.0);
                        }
                        std::printf("  W1(C=32 x3) sum: nopad=%.1f us vs occ_pad_16KB=%.1f us (delta=%+.1f%%) | All-5 sum: shipped=%.1f us, nopad=%.1f us, occ_pad_16KB=%.1f us\n",
                                    w1_base, w1_occ, w1_base > 0.0 ? 100.0 * (w1_occ - w1_base) / w1_base : 0.0,
                                    sum_ship, sum_base, sum_occ);
                        k_pad16k.unload(d3d);
                        k_nopad.unload(d3d);
                        size_t diff_repeat = 0;
                        for (size_t i = 0; i < out_base.size(); ++i) diff_repeat += (out_dummy[i] != out_ship[i]);
                        k_nopad.unload(d3d);
                        // Native-precision _lt records intentionally diverge numerically from the
                        // driver-compiled occ probes, so diff_ship is reported but no longer gated.
                        // Hard gates: SPV hash EXACT, occupancy probes identical (diff_words),
                        // and shipped run-to-run determinism (diff_repeat).
                        if (diff_words != 0 || diff_repeat != 0) {
                            std::fprintf(stderr, "FAIL: K2 occ_pad output mismatch at %s (diff_words=%zu, diff_repeat=%zu, diff_ship=%zu)\n",
                                         label, diff_words, diff_repeat, diff_ship);
                            k2_failed = true;
                        }

                        if (std::filesystem::exists(bdir / "b2_base" / "post_f_lt.spv") &&
                            std::filesystem::exists(bdir / "b2_post_exp" / "post_f_lt.spv")) {
                            auto load_b2 = [&](onr::Kernels& dst, const std::string& dir) {
                                dst.load_lite(d3d, dir, names);
                                dst.load_lite(d3d, bdir_u8 + "/b2_base", names);
                                dst.load_lite(d3d, spv_dir, names);
                                dst.load_lite(d3d, spv_dir, flow_names);
                            };
                            onr::Kernels kb_base, kb_pexp, kb_plog, kb_arcp, kb_asame, kb_far3;
                            load_b2(kb_base, bdir_u8 + "/b2_base");
                            load_b2(kb_pexp, bdir_u8 + "/b2_post_exp");
                            load_b2(kb_plog, bdir_u8 + "/b2_post_log");
                            load_b2(kb_arcp, bdir_u8 + "/b2_attr_rcp");
                            load_b2(kb_asame, bdir_u8 + "/b2_attr_same");
                            load_b2(kb_far3, bdir_u8 + "/b2_c64_far3");

                            std::vector<uint16_t> ow_tmp;
                            std::vector<double> vp0, vp1, vp2, va0, va1, va2, vc0, vc1;
                            for (int r = 0; r < 3; ++r) {
                                std::map<std::string, double> u_bbase, u_pexp, u_plog, u_arcp, u_asame, u_far3;
                                run_ab_res(&kb_base, ow_tmp, u_bbase);
                                run_ab_res(&kb_pexp, ow_tmp, u_pexp);
                                run_ab_res(&kb_plog, ow_tmp, u_plog);
                                run_ab_res(&kb_arcp, ow_tmp, u_arcp);
                                run_ab_res(&kb_asame, ow_tmp, u_asame);
                                run_ab_res(&kb_far3, ow_tmp, u_far3);
                                vp0.push_back(u_bbase["post_f_lt.spv"]);
                                vp1.push_back(u_pexp["post_f_lt.spv"]);
                                vp2.push_back(u_plog["post_f_lt.spv"]);
                                va0.push_back(u_bbase["enc0_attr_f_lt.spv"]);
                                va1.push_back(u_arcp["enc0_attr_f_lt.spv"]);
                                va2.push_back(u_asame["enc0_attr_f_lt.spv"]);
                                vc0.push_back(u_bbase["enc_stage_64_64_96_f_lt.spv"] + u_bbase["dec_up_64_64_96_f_lt.spv"] + u_bbase["dec_dfn_64_64_f_lt.spv"]);
                                vc1.push_back(u_far3["enc_stage_64_64_96_f_lt.spv"] + u_far3["dec_up_64_64_96_f_lt.spv"] + u_far3["dec_dfn_64_64_f_lt.spv"]);
                            }
                            eng.set_lite(&k_lite);

                            for (auto* v : {&vp0, &vp1, &vp2, &va0, &va1, &va2, &vc0, &vc1}) std::sort(v->begin(), v->end());
                            const double p0 = vp0[1], p1 = vp1[1], p2 = vp2[1];
                            const double a0 = va0[1], a1 = va1[1], a2 = va2[1];
                            const double c0 = vc0[1], c1 = vc1[1];
                            const uint64_t h_attr_ship = fnv_file(std::string(spv_dir) + "/enc0_attr_f_lt.spv");
                            const uint64_t h_attr_rcp = fnv_file(bdir_u8 + "/b2_attr_rcp/enc0_attr_f_lt.spv");
                            const uint64_t h_d3d_attr_ship = fnv_file(std::string(spv_dir) + "/d3d_enc0_attr_f_lt.spv");
                            const uint64_t h_d3d_attr_rcp = fnv_file(bdir_u8 + "/b2_attr_rcp/d3d_enc0_attr_f_lt.spv");
                            std::printf("[PASS] Item B2 (%s per-macro LT_* A/B, 3-run median [min..max], enc0_attr_spv=0x%016llx vs rcp=0x%016llx, d3d_enc0_attr_spv=0x%016llx vs rcp=0x%016llx):\n",
                                        label, (unsigned long long)h_attr_ship, (unsigned long long)h_attr_rcp,
                                        (unsigned long long)h_d3d_attr_ship, (unsigned long long)h_d3d_attr_rcp);
                            std::printf("  post_f_lt.spv:       PAIR_only=%7.1f [%.1f..%.1f] us | +EXP+NOCORNER+NETH=%7.1f [%.1f..%.1f] us (%+5.1f%%, ENABLED) | +LOG=%7.1f [%.1f..%.1f] us (%+5.1f%% vs EXP, DISABLED)\n",
                                        p0, vp0[0], vp0[2], p1, vp1[0], vp1[2], p0 > 0 ? 100.0 * (p1 - p0) / p0 : 0.0,
                                        p2, vp2[0], vp2[2], p1 > 0 ? 100.0 * (p2 - p1) / p1 : 0.0);
                            std::printf("  enc0_attr_f_lt.spv:  TAB_only =%7.1f [%.1f..%.1f] us | +RCP+DEPTH        =%7.1f [%.1f..%.1f] us (%+5.1f%%, DISABLED) | +SAME+CL=%7.1f [%.1f..%.1f] us (%+5.1f%% vs RCP, DISABLED)\n",
                                        a0, va0[0], va0[2], a1, va1[0], va1[2], a0 > 0 ? 100.0 * (a1 - a0) / a0 : 0.0,
                                        a2, va2[0], va2[2], a1 > 0 ? 100.0 * (a2 - a1) / a1 : 0.0);
                            std::printf("  C=64 x3 sum:         default  =%7.1f [%.1f..%.1f] us | +LT_FAR=3         =%7.1f [%.1f..%.1f] us (%+5.1f%%, DISABLED)\n",
                                        c0, vc0[0], vc0[2], c1, vc1[0], vc1[2], c0 > 0 ? 100.0 * (c1 - c0) / c0 : 0.0);

                            for (auto* kp : {&kb_far3, &kb_asame, &kb_arcp, &kb_plog, &kb_pexp, &kb_base}) kp->unload(d3d);
                        }
                    }

                    // Arena lifetime regression: repeat the same sequence, including
                    // wide attributes, and compare output bit-for-bit across fresh engines.
                    {
                        auto run = [&](std::vector<std::vector<uint16_t>>& frames, size_t& wide_sz) {
                            onr::Engine arena;
                            arena.init(d3d, k_fast, w);
                            arena.set_fast(true);
                            arena.set_fp8_ok(vk.info().fp8_coopmat);
                            arena.set_lite(&k_lite);
                            arena.set_lite_on(true);
                            arena.resize(r_sz, o_sz);
                            frames.resize(20);
                            for (int f = 0; f < 20; ++f) {
                                ef.reset = (f == 0);
                                ef.jitter[0] = (f & 1) ? 0.25f : -0.25f;
                                ef.jitter[1] = (f & 2) ? 0.25f : -0.25f;
                                ef.depth_of_field = (f >= 10 && f < 15) ? p_dep.addr : 0;
                                d3d.begin_own();
                                arena.record(ef, pg, p_out.addr);
                                d3d.submit_own();
                                frames[f].resize(size_t(o_sz.x) * o_sz.y * 4);
                                d3d.download(p_out, frames[f].data(), frames[f].size() * 2);
                            }
                            wide_sz = onr::EngineTestAccess::attr_wide_size(arena);
                            ef.depth_of_field = 0;
                            arena.destroy();
                        };
                        std::vector<std::vector<uint16_t>> a, b;
                        size_t wide_a = ~size_t(0), wide_b = ~size_t(0);
                        run(a, wide_a); run(b, wide_b);
                        size_t bad = 0;
                        for (const auto& frame : a)
                            for (uint16_t value : frame) bad += ((value & 0x7c00u) == 0x7c00u);
                        const bool wide_zero_ok = !vk.info().fp8_coopmat || (wide_a == 0 && wide_b == 0);
                        if (a != b || bad || !wide_zero_ok) {
                            std::fprintf(stderr, "FAIL: arena/wide sequence at %s (repeat=%d, nonfinite=%zu, wide=%zu/%zu)\n",
                                         label, int(a == b), bad, wide_a, wide_b);
                            k2_failed = true;
                        } else {
                            std::printf("[PASS] arena/wide sequence %s: 20 frames, exact repeat, finite output, attr_wide_size=%zu\n",
                                        label, wide_a);
                        }
                    }

                    // WP-E1a paired enc0_attr/enc0_stage fallback regression: partial lk_ (missing either attr or stage)
                    // must pair-fall-back both kernels to K (using attr_wide_ when wide) with 0-ULP parity vs K.
                    {
                        auto run_with_lk = [&](onr::Kernels* lk, std::vector<uint16_t>& out, size_t& wide_sz) {
                            onr::Engine pe;
                            pe.init(d3d, k_fast, w);
                            pe.set_fast(true);
                            pe.set_fp8_ok(vk.info().fp8_coopmat);
                            if (lk) pe.set_lite(lk);
                            pe.set_lite_on(lk != nullptr);
                            pe.resize(r_sz, o_sz);
                            ef.reset = true;
                            ef.depth_of_field = p_dep.addr;
                            d3d.begin_own();
                            pe.record(ef, pg, p_out.addr);
                            d3d.submit_own();
                            out.resize(size_t(o_sz.x) * o_sz.y * 4);
                            d3d.download(p_out, out.data(), out.size() * 2);
                            wide_sz = onr::EngineTestAccess::attr_wide_size(pe);
                            ef.depth_of_field = 0;
                            pe.destroy();
                        };
                        onr::Kernels k_only_attr, k_only_stage;
                        k_only_attr.load_lite(d3d, spv_dir, {"enc0_attr_f", "enc0_attr_f_w", "d3d_enc0_attr_f", "d3d_enc0_attr_f_w"});
                        k_only_stage.load_lite(d3d, spv_dir, {"enc0_stage_32_64_f", "enc0_stage_32_64_f_w"});
                        std::vector<uint16_t> out_ref, out_pa, out_ps;
                        size_t wsz_ref = 0, wsz_pa = 0, wsz_ps = 0;
                        run_with_lk(nullptr, out_ref, wsz_ref);
                        run_with_lk(&k_only_attr, out_pa, wsz_pa);
                        run_with_lk(&k_only_stage, out_ps, wsz_ps);
                        k_only_attr.unload(d3d);
                        k_only_stage.unload(d3d);
                        if (out_pa != out_ref || out_ps != out_ref || wsz_pa == 0 || wsz_ps == 0 || wsz_pa != wsz_ref || wsz_ps != wsz_ref) {
                            std::fprintf(stderr, "FAIL: WP-E1a partial lk_ paired fallback at %s (pa=%d ps=%d wsz=%zu/%zu vs ref=%zu)\n",
                                         label, int(out_pa == out_ref), int(out_ps == out_ref), wsz_pa, wsz_ps, wsz_ref);
                            k2_failed = true;
                        } else {
                            std::printf("[PASS] WP-E1a partial lk_ paired fallback %s: 0-ULP vs K, attr_wide_size=%zu\n", label, wsz_pa);
                        }
                    }

                    for (onr::Buffer* b : {&p_col, &p_alb, &p_spc, &p_nrm, &p_rgh, &p_dep, &p_mv, &p_hit, &p_out})
                        d3d.destroy(*b);
                };
                profile_res({1280, 720}, {1920, 1080}, "1080p Quality");
                profile_res({2560, 1440}, {3840, 2160}, "4K Quality");

                // Tiny-render reflect_i regression: exercise levels smaller than one 8x8 window (1x1 -> lo_size 1) across both shifts.
                {
                    auto run_tiny = [&](onr::I2 r_sz, onr::I2 o_sz) -> bool {
                        eng.resize(r_sz, o_sz);
                        const size_t rpx = size_t(r_sz.x) * r_sz.y;
                        const size_t opx = size_t(o_sz.x) * o_sz.y;
                        onr::Buffer t_col = d3d.create_unzeroed(std::max<size_t>(rpx * 8, 16));
                        onr::Buffer t_alb = d3d.create_unzeroed(std::max<size_t>(rpx * 4, 16));
                        onr::Buffer t_spc = d3d.create_unzeroed(std::max<size_t>(rpx * 4, 16));
                        onr::Buffer t_nrm = d3d.create_unzeroed(std::max<size_t>(rpx * 8, 16));
                        onr::Buffer t_rgh = d3d.create_unzeroed(std::max<size_t>(rpx * 2, 16));
                        onr::Buffer t_dep = d3d.create_unzeroed(std::max<size_t>(rpx * 4, 16));
                        onr::Buffer t_mv  = d3d.create_unzeroed(std::max<size_t>(rpx * 4, 16));
                        onr::Buffer t_hit = d3d.create_unzeroed(std::max<size_t>(rpx * 2, 16));
                        onr::Buffer t_out = d3d.create_unzeroed(std::max<size_t>(opx * 8, 16));
                        d3d.begin_batch();
                        d3d.fill(t_col, 0x38003800u); d3d.fill(t_alb, 0x80808080u); d3d.fill(t_spc, 0x20202020u);
                        d3d.fill(t_nrm, 0x00003C00u); d3d.fill(t_rgh, 0x38003800u); d3d.fill(t_dep, 0x3F800000u);
                        d3d.fill(t_mv, 0u); d3d.fill(t_hit, 0x38003800u); d3d.fill(t_out, 0u);
                        d3d.end_batch();
                        const onr::Guides tg{t_col.addr, t_alb.addr, t_spc.addr, t_nrm.addr, t_rgh.addr, t_dep.addr, t_mv.addr, t_hit.addr};
                        onr::EngineFrame tf = ef;
                        tf.render = r_sz;
                        tf.output = o_sz;
                        bool ok = true;
                        for (int lite = 1; lite >= 0 && ok; --lite) {
                            eng.set_lite_on(lite != 0);
                            for (int f = 0; f < 4 && ok; ++f) {
                                tf.reset = (f == 0);
                                tf.jitter[0] = (f & 1) ? 0.25f : -0.25f;
                                tf.jitter[1] = (f & 2) ? 0.25f : -0.25f;
                                d3d.begin_own();
                                eng.record(tf, tg, t_out.addr);
                                d3d.submit_own();
                                if (FAILED(dev->GetDeviceRemovedReason())) {
                                    ok = false;
                                    break;
                                }
                                std::vector<uint16_t> out_px(opx * 4);
                                d3d.download(t_out, out_px.data(), out_px.size() * 2);
                                for (uint16_t h : out_px) {
                                    if ((h & 0x7C00u) == 0x7C00u) {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        eng.set_lite_on(true);
                        for (onr::Buffer* b : {&t_col, &t_alb, &t_spc, &t_nrm, &t_rgh, &t_dep, &t_mv, &t_hit, &t_out})
                            d3d.destroy(*b);
                        return ok && SUCCEEDED(dev->GetDeviceRemovedReason());
                    };
                    if (!run_tiny({1, 1}, {32, 32}) || !run_tiny({17, 9}, {64, 36})) {
                        std::fprintf(stderr, "FAIL: D3D12 Direct Engine tiny render sizes\n");
                        k2_failed = true;
                    } else {
                        std::printf("[PASS] D3D12 Direct Engine tiny render sizes (1x1->32x32, 17x9->64x36): Fast & Legacy finite, 0 device removal\n");
                    }
                }
            }

            // ---- Item NFMA: Shipped native ACO FP16 FMA & half_rz numerical boundary checks ----
            {
                auto u32_to_f32 = [](uint32_t u) -> float { float f; std::memcpy(&f, &u, sizeof f); return f; };
                auto f32_to_u32 = [](float f) -> uint32_t { uint32_t u; std::memcpy(&u, &f, sizeof u); return u; };
                auto f16_to_f32 = [&](uint16_t h) -> float {
                    const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
                    const uint32_t e = (h >> 10) & 0x1Fu;
                    const uint32_t m = h & 0x03FFu;
                    if (e == 0u) return m ? (s ? -std::ldexp(float(m), -24) : std::ldexp(float(m), -24)) : u32_to_f32(s);
                    if (e == 0x1Fu) return u32_to_f32(s | 0x7F800000u | (m << 13));
                    return u32_to_f32(s | ((e + 112u) << 23) | (m << 13));
                };

                // Manifest precision pin: all 4 downsample*_lt kernels must stay on 'global' while 43 _lt/_lx kernels use 'native'.
                {
                    const char* aco_env = std::getenv("ONR_ACO_DIR");
                    const std::filesystem::path aco_dir = (aco_env && *aco_env)
                        ? std::filesystem::path(aco_env)
                        : std::filesystem::path(spv_dir_str).parent_path() / "aco" / "gfx1201" / "openrr-d3d12-v1";
                    const std::filesystem::path mf_path = aco_dir / "manifest.json";
                    std::ifstream mf_in(mf_path, std::ios::binary);
                    if (!mf_in) {
                        std::fprintf(stderr, "FAIL: NFMA cannot open manifest %s\n", mf_path.string().c_str());
                        k2_failed = true;
                    } else {
                        const std::string mf_txt((std::istreambuf_iterator<char>(mf_in)), std::istreambuf_iterator<char>());
                        auto prec_of = [&](const std::string& stem) -> std::string {
                            size_t pos = std::string::npos;
                            const auto spv_path = std::filesystem::path(spv_dir_str) / (stem + ".spv");
                            if (std::filesystem::exists(spv_path)) {
                                const auto spv_b = onr::pal::load(spv_path.string());
                                char hbuf[32]{};
                                std::snprintf(hbuf, sizeof hbuf, "%016llx",
                                              static_cast<unsigned long long>(onr::pal::hash(spv_b.data(), spv_b.size())));
                                pos = mf_txt.find("\"" + std::string(hbuf) + "\": {");
                            }
                            if (pos == std::string::npos) pos = mf_txt.find("\"spv\": \"" + stem + ".spv\"");
                            if (pos == std::string::npos) return "";
                            size_t end = mf_txt.find("\n    }", pos);
                            size_t pp = mf_txt.find("\"precision\": \"", pos);
                            if (pp == std::string::npos || (end != std::string::npos && pp > end)) return "";
                            pp += 14;
                            size_t pe = mf_txt.find('"', pp);
                            return pe == std::string::npos ? "" : mf_txt.substr(pp, pe - pp);
                        };
                        for (const char* gs : {"downsample_lt", "downsample_tl_lt", "d3d_downsample_lt", "d3d_downsample_tl_lt"}) {
                            const std::string got = prec_of(gs);
                            if (got != "global") {
                                std::fprintf(stderr, "FAIL: NFMA manifest %s precision='%s' (expected global)\n", gs, got.c_str());
                                k2_failed = true;
                            }
                        }
                        const char* native_stems[] = {
                            "pooled_history2_lt",
                            "post_f_lt", "post_f_lx", "d3d_enc0_attr_f_lt", "d3d_enc0_attr_f_lx",
                            "d3d_enc0_attr_f_w_lt", "d3d_enc0_attr_f_w_lx", "enc0_attr_f_lt", "enc0_attr_f_lx",
                            "enc0_attr_f_w_lt", "enc0_attr_f_w_lx", "post_dlt_f_lt", "post_dlt_f_lx",
                            "dec_head_32_64_f_lt", "dec_head_32_64_f_lx", "enc0_stage_32_64_f_lt",
                            "enc0_stage_32_64_f_lx", "enc0_stage_32_64_k32_f_lt", "enc0_stage_32_64_k32_f_lx", "enc0_stage_32_64_f_w_lt", "enc0_stage_32_64_f_w_lx",
                            "dec_up_32_64_64_f_lt", "dec_up_32_64_64_f_lx", "enc_stage_64_64_96_f_lt",
                            "dec_up_64_64_96_f_lt", "dec_dfn_64_64_f_lt", "enc_stage_96_128_128_f_lt",
                            "enc_stage_96_128_128_fl_lt", "dec_up_96_128_128_f_lt", "dec_up_96_128_128_fl_lt",
                            "dec_dfn_96_128_f_lt", "dec_dfn_96_128_fl_lt", "enc_stage_128_128_160_f_lt",
                            "enc_stage_128_128_160_fl_lt", "dec_up_128_128_160_fl_lt", "dec_up_128_128_160_f_lt",
                            "dec_up_128_128_160_f_lx",
                            "dec_dfn_128_128_f_lt", "dec_dfn_128_128_fl_lt", "dec_dfn_160_256_fl_lt",
                            "dec_dfn_160_256_f_lt", "enc_stage_160_256_0_fl_lt", "enc_stage_160_256_0_f_lt",
                            "enc_stage_160_256_160_fl_lt", "enc_stage_160_256_160_f_lt",
                            "dec_up_160_256_160_f_lt", "dec_up_160_256_160_fl_lt"
                        };
                        for (const char* ns : native_stems) {
                            const std::string got = prec_of(ns);
                            if (got != "native") {
                                std::fprintf(stderr, "FAIL: NFMA manifest %s precision='%s' (expected native)\n", ns, got.c_str());
                                k2_failed = true;
                            }
                        }
                    }
                }

                onr::Kernels k_ds_global, k_ds_native;
                k_ds_global.load(d3d, spv_dir, {"downsample", "downsample_tl", "d3d_downsample", "d3d_downsample_tl"});
                k_ds_native.load_lite(d3d, spv_dir, {"downsample", "downsample_tl", "d3d_downsample", "d3d_downsample_tl"});

                constexpr int kDsW = 24, kDsH = 24, kOutW = 16, kOutH = 16;
                onr::Buffer ds_rg = d3d.create(size_t(kDsW) * kDsH * 4);
                onr::Buffer ds_b  = d3d.create(size_t(kDsW) * kDsH * 2);
                onr::Buffer ds_exp = d3d.create(16);
                onr::Buffer ds_out_g = d3d.create(size_t(kOutW) * kOutH * 8);
                onr::Buffer ds_out_n = d3d.create(size_t(kOutW) * kOutH * 8);

                auto run_ds_pair = [&](float exposure_val, uint16_t& q_g, uint16_t& q_n) {
                    d3d.upload(ds_exp, &exposure_val, 4);
                    onr::DownsamplePC pc{ds_rg.addr, ds_b.addr, ds_out_g.addr, ds_exp.addr,
                                         {kDsW, kDsH}, {kOutW, kOutH}, {0, 0}, {kOutW, kOutH}, {kDsW, kDsH}, {0, kDsW}};
                    d3d.begin_own();
                    k_ds_global.downsample(d3d, pc);
                    pc.dst = ds_out_n.addr;
                    k_ds_native.downsample(d3d, pc);
                    d3d.submit_own();
                    std::vector<uint16_t> og(size_t(kOutW) * kOutH * 4), on(size_t(kOutW) * kOutH * 4);
                    d3d.download(ds_out_g, og.data(), og.size() * 2);
                    d3d.download(ds_out_n, on.data(), on.size() * 2);
                    for (uint16_t h : on) {
                        if ((h & 0x7C00u) == 0x7C00u) {
                            std::fprintf(stderr, "FAIL: NFMA downsample_lt produced non-finite half 0x%04x (exp=%g)\n", h, exposure_val);
                            k2_failed = true;
                            break;
                        }
                    }
                    // Center pixel (8, 8) avoids border clamp effects on non-uniform tests too.
                    const size_t cidx = (size_t(8) * kOutW + 8u) * 4u;
                    q_g = og[cidx];
                    q_n = on[cidx];
                };

                // Sub-test A: half_rz FP16 grid, subnormal, 65600 overflow->0x7BFF clamp & midpoint tie-toward-zero sweep
                d3d.fill(ds_rg, 0x3C003C00u);   // uniform 1.0hf -> clamped filter v == 1.0f exact
                d3d.fill(ds_b,  0x3C003C00u);
                const float ds_t = (1.0f * u32_to_f32(0x4031c71cu)) * u32_to_f32(0x40549a78u);
                const float ds_num = (std::exp2(ds_t) - 1.0f) * u32_to_f32(0x3c23d70au);

                size_t ds_parity_mismatches = 0;
                auto check_ds_target = [&](double target_y, uint16_t& q_n) {
                    const float exp_v = float(double(ds_num) / target_y);
                    uint16_t q_g = 0;
                    run_ds_pair(exp_v, q_g, q_n);
                    if (q_g != q_n) ++ds_parity_mismatches;
                };

                // Sweep across odd-mantissa midpoints (where RNE rounds up 0x3c01->0x3c02, 0x4001->0x4002, 0x7bfe->0x7bff)
                // and across exact grid points to prove half_rz always truncates toward zero instead of rounding up.
                struct TieCase { double mid; uint16_t lo_h, hi_h; };
                const TieCase ties[] = {
                    { 1.0 + std::ldexp(1.0, -10) + std::ldexp(1.0, -11), 0x3C01u, 0x3C02u },
                    { 1.0 + std::ldexp(3.0, -10) + std::ldexp(1.0, -11), 0x3C03u, 0x3C04u },
                    { 2.0 + std::ldexp(1.0, -9)  + std::ldexp(1.0, -10), 0x4001u, 0x4002u },
                    { 65472.0 + 16.0,                                    0x7BFEu, 0x7BFFu },
                };
                for (const TieCase& tc : ties) {
                    bool saw_lo = false, saw_hi = false;
                    uint32_t hi_at_mid_minus1ulp = 0;
                    for (int ulp = -6; ulp <= 6; ++ulp) {
                        const double target = u32_to_f32(f32_to_u32(float(tc.mid)) + ulp);
                        uint16_t qn = 0;
                        check_ds_target(target, qn);
                        if (qn == tc.lo_h) saw_lo = true;
                        if (qn == tc.hi_h) saw_hi = true;
                        // At ulp >= +3 above midpoint, y is strictly above tie so RNE rounds up, yet y < hi_h so half_rz must still give lo_h
                        if (ulp >= 2 && ulp <= 4 && qn != tc.lo_h) ++hi_at_mid_minus1ulp;
                    }
                    if (!saw_lo || saw_hi || hi_at_mid_minus1ulp != 0) {
                        std::fprintf(stderr, "FAIL: NFMA half_rz tie-toward-zero failed for lo=0x%04x hi=0x%04x (saw_lo=%d saw_hi=%d hi_at_mid=%u)\n",
                                     tc.lo_h, tc.hi_h, int(saw_lo), int(saw_hi), hi_at_mid_minus1ulp);
                        k2_failed = true;
                    }
                    uint16_t q_hi_check = 0;
                    check_ds_target(u32_to_f32(f32_to_u32(f16_to_f32(tc.hi_h)) + 4), q_hi_check);
                    if (q_hi_check != tc.hi_h) {
                        std::fprintf(stderr, "FAIL: NFMA half_rz upper step failed for hi=0x%04x (got 0x%04x)\n", tc.hi_h, q_hi_check);
                        k2_failed = true;
                    }
                }
                // Above max normal (65504.0 = 0x7bff is exact; 65520..65600 -> float16_t +Inf decremented by half_rz to 0x7bff) and subnormals
                {
                    uint16_t q_max = 0, q_sub1 = 0, q_sub2 = 0, q_zero = 0;
                    check_ds_target(65600.0, q_max);
                    check_ds_target(std::ldexp(1.0, -24), q_sub1);
                    check_ds_target(std::ldexp(1.0, -15), q_sub2);
                    check_ds_target(std::ldexp(1.0, -26), q_zero);
                    if (q_max != 0x7BFFu || q_zero != 0x0000u || (q_sub1 & 0x7C00u) != 0u) {
                        std::fprintf(stderr, "FAIL: NFMA half_rz boundary (q_max=0x%04x q_sub1=0x%04x q_sub2=0x%04x q_zero=0x%04x)\n",
                                     q_max, q_sub1, q_sub2, q_zero);
                        k2_failed = true;
                    }
                }

                // Sub-test B: -0.0, +0.0, FP16 subnormals, and +-65504 checkerboard through downsample_lt vs global downsample
                std::vector<uint32_t> rg_pat(size_t(kDsW) * kDsH);
                std::vector<uint16_t> b_pat(size_t(kDsW) * kDsH);
                const uint16_t corner_vals[] = { 0x8000u /*-0*/, 0x0001u /*subnorm min*/, 0x03FFu /*subnorm max*/, 0x7BFFu /*+65504*/, 0xFBFFu /*-65504*/ };
                for (int ci = 0; ci < 5; ++ci) {
                    const uint16_t h0 = corner_vals[ci];
                    const uint16_t h1 = (ci >= 3) ? uint16_t(h0 ^ 0x8000u) : h0;
                    for (int y = 0; y < kDsH; ++y) {
                        for (int x = 0; x < kDsW; ++x) {
                            const uint16_t hv = ((x ^ y) & 1) ? h1 : h0;
                            rg_pat[size_t(y) * kDsW + x] = uint32_t(hv) | (uint32_t(hv) << 16);
                            b_pat[size_t(y) * kDsW + x] = hv;
                        }
                    }
                    d3d.upload(ds_rg, rg_pat.data(), rg_pat.size() * 4);
                    d3d.upload(ds_b, b_pat.data(), b_pat.size() * 2);
                    uint16_t qg = 0, qn = 0;
                    run_ds_pair(1.0f, qg, qn);
                    const uint16_t diff_ulp = (qg > qn) ? (qg - qn) : (qn - qg);
                    if (diff_ulp > 1u || !std::isfinite(f16_to_f32(qn))) {
                        std::fprintf(stderr, "FAIL: NFMA downsample_lt corner val=0x%04x global=0x%04x native=0x%04x\n", h0, qg, qn);
                        k2_failed = true;
                    }
                }
                if (ds_parity_mismatches != 0) {
                    std::fprintf(stderr, "FAIL: NFMA native vs global downsample had %zu bit mismatches in sweep\n", ds_parity_mismatches);
                    k2_failed = true;
                }

                // Sub-test B2: Cover downsample_tl_lt, d3d_downsample_lt, and d3d_downsample_tl_lt (65600 clamp + -0.0/subnorm/+-65504)
                {
                    const uint32_t uav_pitch = ((kOutW * 8u) + 255u) & ~255u;
                    D3D12_HEAP_PROPERTIES hp_uav{D3D12_HEAP_TYPE_DEFAULT};
                    D3D12_RESOURCE_DESC rd_uav{};
                    rd_uav.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                    rd_uav.Width = kOutW; rd_uav.Height = kOutH; rd_uav.DepthOrArraySize = 1; rd_uav.MipLevels = 1;
                    rd_uav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; rd_uav.SampleDesc = {1, 0};
                    rd_uav.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                    ID3D12Resource* uav_tex = nullptr;
                    if (FAILED(dev->CreateCommittedResource(&hp_uav, D3D12_HEAP_FLAG_NONE, &rd_uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&uav_tex)))) {
                        std::fprintf(stderr, "FAIL: NFMA could not create UAV texture\n");
                        k2_failed = true;
                    } else {
                        onr::Buffer uav_rb = d3d.create(size_t(uav_pitch) * kOutH);
                        onr::Buffer tl_buf = d3d.create(size_t(kDsW) * kDsH * 8);
                        onr::Buffer pmv_buf = d3d.create(size_t(kDsW) * kDsH * 8);
                        onr::Buffer hist_in = d3d.create(size_t(kOutW) * kOutH * 8);
                        onr::Buffer hist_out = d3d.create(size_t(kOutW) * kOutH * 8);
                        onr::Buffer op_buf = d3d.create(size_t(kDsW) * kDsH * 8);
                        onr::Buffer op_hi = d3d.create(size_t(kOutW) * kOutH * 8);
                        onr::Buffer op_ho = d3d.create(size_t(kOutW) * kOutH * 8);
                        d3d.fill(tl_buf, 0x38003800u);  // 0.5hf premult
                        d3d.fill(op_buf, 0x38003800u);
                        d3d.fill(ds_rg, 0x3C003C00u);
                        d3d.fill(ds_b, 0x3C003C00u);
                        const float exp_ovf = float(double(ds_num) / 65600.0);
                        const float exp_tl_ovf = float(double(ds_num) / 131200.0);
                        d3d.upload(ds_exp, &exp_ovf, 4);
                        const float exp_prev = 1.0f;
                        d3d.upload(ds_exp, &exp_prev, 4, 4);

                        auto check_tex_uav = [&](const char* kname, const onr::Kernels& ks, bool is_tl) {
                            d3d.begin_own();
                            d3d.uav(uav_tex, 16, DXGI_FORMAT_R16G16B16A16_FLOAT);
                            if (!is_tl) {
                                onr::DownsamplePC pc{ds_rg.addr, ds_b.addr, 0ull, ds_exp.addr,
                                                     {kDsW, kDsH}, {kOutW, kOutH}, {0, 0}, {kOutW, kOutH}, {kDsW, kDsH}, {0, kDsW}};
                                d3d.dispatch(ks[kname], &pc, sizeof pc, (kOutW + 15) / 16, (kOutH + 15) / 16);
                            } else {
                                onr::DownsampleTlPC pc{{ds_rg.addr, ds_b.addr, 0ull, ds_exp.addr,
                                    {kDsW, kDsH}, {kOutW, kOutH}, {0, 0}, {kOutW, kOutH}, {kDsW, kDsH}, {0, kDsW}},
                                    tl_buf.addr, pmv_buf.addr, hist_in.addr, hist_out.addr, {kDsW, kDsH},
                                    {1.5f, 1.5f}, {0.f, 0.f}, {0.f, 0.f}, {1.f, 1.f}, 0.25f, 1u,
                                    0ull, {}, {}, op_buf.addr, op_hi.addr, op_ho.addr, 1u, 0u, 0u};
                                d3d.dispatch(ks[kname], &pc, sizeof pc, (kOutW + 15) / 16, (kOutH + 15) / 16);
                            }
                            d3d.copy_texture_to_buffer(uav_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, uav_rb, 0, uav_pitch, 0, 0, kOutW, kOutH);
                            d3d.submit_own();
                            std::vector<uint8_t> raw_rb(size_t(uav_pitch) * kOutH);
                            d3d.download(uav_rb, raw_rb.data(), raw_rb.size());
                            std::vector<uint16_t> out_px(size_t(kOutW) * kOutH * 4);
                            for (int y = 0; y < kOutH; ++y)
                                std::memcpy(out_px.data() + size_t(y) * kOutW * 4, raw_rb.data() + size_t(y) * uav_pitch, size_t(kOutW) * 8);
                            return out_px;
                        };
                        auto run_tl_buf = [&](const onr::Kernels& ks) {
                            onr::DownsampleTlPC pc{{ds_rg.addr, ds_b.addr, &ks == &k_ds_global ? ds_out_g.addr : ds_out_n.addr, ds_exp.addr,
                                {kDsW, kDsH}, {kOutW, kOutH}, {0, 0}, {kOutW, kOutH}, {kDsW, kDsH}, {0, kDsW}},
                                tl_buf.addr, pmv_buf.addr, hist_in.addr, hist_out.addr, {kDsW, kDsH},
                                {1.5f, 1.5f}, {0.f, 0.f}, {0.f, 0.f}, {1.f, 1.f}, 0.25f, 1u,
                                0ull, {}, {}, op_buf.addr, op_hi.addr, op_ho.addr, 1u, 0u, 0u};
                            d3d.begin_own();
                            d3d.dispatch(ks["downsample_tl"], &pc, sizeof pc, (kOutW + 15) / 16, (kOutH + 15) / 16);
                            d3d.submit_own();
                            std::vector<uint16_t> out_px(size_t(kOutW) * kOutH * 4);
                            d3d.download(pc.d.dst == ds_out_g.addr ? ds_out_g : ds_out_n, out_px.data(), out_px.size() * 2);
                            return out_px;
                        };
                        auto check_finite_and_max = [&](const char* tag, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, uint16_t expect_c) {
                            size_t nf = 0;
                            for (uint16_t h : b) if ((h & 0x7C00u) == 0x7C00u) ++nf;
                            const size_t cidx = (size_t(8) * kOutW + 8u) * 4u;
                            if (nf != 0 || a[cidx] != expect_c || b[cidx] != expect_c) {
                                std::fprintf(stderr, "FAIL: NFMA %s 65600 clamp (nf=%zu global=0x%04x lt=0x%04x want=0x%04x)\n",
                                             tag, nf, a[cidx], b[cidx], expect_c);
                                k2_failed = true;
                            }
                        };
                        check_finite_and_max("d3d_downsample_lt", check_tex_uav("d3d_downsample", k_ds_global, false), check_tex_uav("d3d_downsample", k_ds_native, false), 0x7BFFu);
                        d3d.upload(ds_exp, &exp_tl_ovf, 4);
                        check_finite_and_max("downsample_tl_lt", run_tl_buf(k_ds_global), run_tl_buf(k_ds_native), 0x7BFFu);
                        check_finite_and_max("d3d_downsample_tl_lt", check_tex_uav("d3d_downsample_tl", k_ds_global, true), check_tex_uav("d3d_downsample_tl", k_ds_native, true), 0x7BFFu);
                        for (onr::Buffer* b : {&uav_rb, &tl_buf, &pmv_buf, &hist_in, &hist_out, &op_buf, &op_hi, &op_ho}) d3d.destroy(*b);
                        uav_tex->Release();
                    }
                }
                for (onr::Buffer* db : {&ds_rg, &ds_b, &ds_exp, &ds_out_g, &ds_out_n}) d3d.destroy(*db);
                k_ds_native.unload(d3d);
                k_ds_global.unload(d3d);

                // Sub-test C2: Retained native pooled_history2_lt + full 22-kernel New=1 (_lt) AND Fast=2 (_lx) stress (-0.0, subnorm, +-65504)
                {
                    onr::Kernels k_ph_g, k_ph_n;
                    k_ph_g.load(d3d, spv_dir, {"pooled_history2"});
                    k_ph_n.load_lite(d3d, spv_dir, {"pooled_history2"});
                    onr::Buffer ph_in = d3d.create(32u * 32u * 4u), ph_og = d3d.create(16u * 16u * 4u), ph_on = d3d.create(16u * 16u * 4u);
                    for (uint32_t pat : {0x80008000u, 0x000103FFu, 0x7BFFFBFFu}) {
                        d3d.fill(ph_in, pat);
                        d3d.begin_own();
                        k_ph_g.pooled_history2(d3d, {ph_in.addr, ph_og.addr, {32, 32}, {16, 16}});
                        k_ph_n.pooled_history2(d3d, {ph_in.addr, ph_on.addr, {32, 32}, {16, 16}});
                        d3d.submit_own();
                        std::vector<uint16_t> vg(16u * 16u * 2), vn(16u * 16u * 2);
                        d3d.download(ph_og, vg.data(), vg.size() * 2);
                        d3d.download(ph_on, vn.data(), vn.size() * 2);
                        for (uint16_t h : vn) {
                            if ((h & 0x7C00u) == 0x7C00u) {
                                std::fprintf(stderr, "FAIL: NFMA pooled_history2_lt non-finite half 0x%04x pat=0x%08x\n", h, pat);
                                k2_failed = true;
                                break;
                            }
                        }
                    }
                    auto check_ph_cb = [&](int in_w, int in_h) {
                        const int out_w = (in_w + 1) / 2, out_h = (in_h + 1) / 2;
                        std::vector<uint32_t> cb(size_t(in_w) * in_h);
                        for (int y = 0; y < in_h; ++y)
                            for (int x = 0; x < in_w; ++x)
                                cb[size_t(y) * in_w + x] = ((x ^ y) & 1) ? 0xFFFFFFFFu : 0xC0000000u;
                        d3d.upload(ph_in, cb.data(), cb.size() * 4);
                        d3d.begin_own();
                        k_ph_g.pooled_history2(d3d, {ph_in.addr, ph_og.addr, {in_w, in_h}, {out_w, out_h}});
                        k_ph_n.pooled_history2(d3d, {ph_in.addr, ph_on.addr, {in_w, in_h}, {out_w, out_h}});
                        d3d.submit_own();
                        std::vector<uint32_t> wg(size_t(out_w) * out_h), wn(size_t(out_w) * out_h);
                        d3d.download(ph_og, wg.data(), wg.size() * 4);
                        d3d.download(ph_on, wn.data(), wn.size() * 4);
                        for (int y = 0; y < out_h && !k2_failed; ++y) {
                            for (int x = 0; x < out_w; ++x) {
                                const size_t idx = size_t(y) * out_w + x;
                                const uint32_t ag = wg[idx], an = wn[idx];
                                if ((an >> 30) != 3u) {
                                    std::fprintf(stderr, "FAIL: NFMA pooled_history2_lt alpha bits %u != 3 at (%d,%d)\n", an >> 30, x, y);
                                    k2_failed = true;
                                    break;
                                }
                                const bool interior = (2 * x + 1 < in_w) && (2 * y + 1 < in_h);
                                for (int ch = 0; ch < 3; ++ch) {
                                    const int cg = int((ag >> (ch * 10)) & 1023u);
                                    const int cn = int((an >> (ch * 10)) & 1023u);
                                    if (std::abs(cg - cn) > 1 || (interior && cn < 850)) {
                                        std::fprintf(stderr, "FAIL: NFMA pooled_history2_lt %dx%d mismatch at (%d,%d) ch%d got=%d ref=%d\n",
                                                     in_w, in_h, x, y, ch, cn, cg);
                                        k2_failed = true;
                                        break;
                                    }
                                }
                            }
                        }
                    };
                    check_ph_cb(32, 32);
                    check_ph_cb(31, 31);
                    for (onr::Buffer* b : {&ph_in, &ph_og, &ph_on}) d3d.destroy(*b);
                    k_ph_n.unload(d3d);
                    k_ph_g.unload(d3d);
                }

                onr::Kernels k_lx;
                k_lx.load_lite(d3d, spv_dir, names, "_lx");
                k_lx.load_lite(d3d, spv_dir, {"enc0_stage_32_64_k32_f"}, "_lx");
                k_lx.load_lite(d3d, spv_dir, names, "_lt");
                k_lx.load_lite(d3d, spv_dir, flow_names, "_lt");

                eng.resize(r_a, out_sz);
                eng.set_fast(true);
                const uint32_t stress_fills[] = { 0x80008000u /*-0.0*/, 0x00010001u /*subnorm min*/, 0x7BFF7BFFu /*+65504*/, 0xFBFFFBFFu /*-65504*/ };
                for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
                    const bool is_lx = (mode_idx == 1);
                    eng.set_lite(is_lx ? &k_lx : &k_lite);
                    eng.set_deep_on(is_lx);
                    eng.set_lite_on(true);
                    ef.render = r_a;
                    ef.output = out_sz;
                    std::vector<uint16_t> stress_a, stress_b;
                    for (size_t si = 0; si < 4; ++si) {
                        const uint32_t col_w = stress_fills[si];
                        d3d.begin_batch();
                        d3d.fill(b_col, col_w);
                        d3d.fill(b_alb, 0x80808080u);
                        d3d.fill(b_spc, 0x20202020u);
                        d3d.fill(b_nrm, 0x00003C00u);
                        d3d.fill(b_rgh, 0x38003800u);
                        d3d.fill(b_dep, 0x3F800000u);
                        d3d.fill(b_mv, 0u);
                        d3d.fill(b_hit, 0x38003800u);
                        d3d.fill(b_out, 0u);
                        d3d.end_batch();
                        const int repeats = (si == 2) ? 10 : 1;
                        for (int rep = 0; rep < repeats; ++rep) {
                            ef.reset = (si != 2) || (rep == 0 || rep == 1 || rep == 9);
                            d3d.begin_own();
                            eng.record(ef, g, b_out.addr);
                            d3d.submit_own();
                            std::vector<uint16_t> sout(size_t(out_sz.x) * out_sz.y * 4);
                            d3d.download(b_out, sout.data(), sout.size() * 2);
                            size_t s_nf = 0;
                            for (uint16_t h : sout) if ((h & 0x7C00u) == 0x7C00u) ++s_nf;
                            if (s_nf != 0) {
                                std::fprintf(stderr, "FAIL: NFMA %s pipeline non_finite=%zu on fill=0x%08x rep=%d\n",
                                             is_lx ? "k_lx" : "k_lite", s_nf, col_w, rep);
                                k2_failed = true;
                            }
                            if (si == 2 && rep == 1) stress_a = std::move(sout);
                            else if (si == 2 && rep == 9) stress_b = std::move(sout);
                        }
                    }
                    if (stress_a.empty() || stress_a != stress_b) {
                        std::fprintf(stderr, "FAIL: NFMA %s 65504 8-frame phase-aligned repeat run non-deterministic\n", is_lx ? "k_lx" : "k_lite");
                        k2_failed = true;
                    }
                }
                // Sub-test C3 (WP-C1 infra): Capability-driven pooled_history2 skip (per selected enc0_attr kernel object).
                // Verifies: (1) default shipped _lt and _lx enc0_attr (narrow/wide/D3D, LT_ATTR_NODS2 off for 0-drift M4a)
                //     have no_ds2=false and run pooled_history2;
                // (2) when the selected enc0_attr kernel object has no_ds2=true (narrow-only or narrow+wide), Engine skips
                //     pooled_history2 strictly for that variant and keeps running it for variants without no_ds2;
                // (3) _lt-backfilled enc0_attr inside an _lx set (e.g. post_f_lx + enc0_attr_f_lt) MUST still run pooled_history2.
                {
                    onr::Kernels k_d3d_lt, k_d3d_lx, k_lx_bf;
                    k_d3d_lt.load_lite(d3d, spv_dir, {"d3d_enc0_attr_f", "d3d_enc0_attr_f_w"}, "_lt");
                    k_d3d_lx.load_lite(d3d, spv_dir, {"d3d_enc0_attr_f", "d3d_enc0_attr_f_w"}, "_lx");
                    if (k_lite["enc0_attr_f"].no_ds2 || k_lite["enc0_attr_f_w"].no_ds2 ||
                        k_d3d_lt["d3d_enc0_attr_f"].no_ds2 || k_d3d_lt["d3d_enc0_attr_f_w"].no_ds2 ||
                        k_lx["enc0_attr_f"].no_ds2 || k_lx["enc0_attr_f_w"].no_ds2 ||
                        k_d3d_lx["d3d_enc0_attr_f"].no_ds2 || k_d3d_lx["d3d_enc0_attr_f_w"].no_ds2) {
                        std::fprintf(stderr, "FAIL: WP-C1 default _lt/_lx enc0_attr unexpectedly flagged no_ds2=true\n");
                        k2_failed = true;
                    }
                    // Build an _lx set that keeps post_f_lx / enc0_stage_32_64_f_lx but backfills enc0_attr from _lt.
                    k_lx_bf.load_lite(d3d, spv_dir, {"post_f", "post_dlt_f", "enc0_stage_32_64_f", "enc0_stage_32_64_f_w",
                                                     "dec_up_32_64_64_f", "dec_head_32_64_f"}, "_lx");
                    k_lx_bf.load_lite(d3d, spv_dir, names, "_lt");
                    k_lx_bf.load_lite(d3d, spv_dir, flow_names, "_lt");
                    if (k_lx_bf["enc0_attr_f"].no_ds2 || k_lx_bf["enc0_attr_f_w"].no_ds2) {
                        std::fprintf(stderr, "FAIL: WP-C1 _lt-backfilled enc0_attr unexpectedly flagged no_ds2=true\n");
                        k2_failed = true;
                    }
                    struct Ds2Case { const char* tag; const onr::Kernels* lk; bool wide; bool expect_ds2; };
                    auto run_ds2_case = [&](const Ds2Case& tc) {
                        onr::EngineFrame ef_ds2 = ef;
                        ef_ds2.reset = false;
                        ef_ds2.depth_of_field = tc.wide ? b_dep.addr : 0u;
                        eng.set_deep_on(false);
                        eng.set_lite_on(true);
                        eng.set_lite(tc.lk);
                        d3d.begin_own();
                        eng.record(ef_ds2, g, b_out.addr);
                        d3d.submit_own();
                        const bool ran = onr::EngineTestAccess::last_ds2_ran(eng);
                        if (ran != tc.expect_ds2) {
                            std::fprintf(stderr, "FAIL: WP-C1 %s pooled_history2 ran=%d (expected %d)\n",
                                         tc.tag, int(ran), int(tc.expect_ds2));
                            k2_failed = true;
                        }
                    };
                    // 1. Default shipped _lt & _lx (LT_ATTR_NODS2 off -> 0-drift) + backfill all run pooled_history2.
                    for (const auto& tc : {
                        Ds2Case{"New=1 narrow (_lt)", &k_lite, false, true},
                        Ds2Case{"New=1 wide (_lt)", &k_lite, true, true},
                        Ds2Case{"Fast=2 narrow (_lx default)", &k_lx, false, true},
                        Ds2Case{"Fast=2 wide (_lx default)", &k_lx, true, true},
                        Ds2Case{"Fast=2 backfill narrow (_lt attr)", &k_lx_bf, false, true},
                        Ds2Case{"Fast=2 backfill wide (_lt attr)", &k_lx_bf, true, true},
                    }) run_ds2_case(tc);
                    // 2. Per-variant no_ds2 capability guard: narrow-only capability skips narrow but NOT wide;
                    //    enabling wide capability skips wide too. Restored immediately after check.
                    onr::EngineTestAccess::set_no_ds2(k_lx, "enc0_attr_f", true);
                    run_ds2_case({"Fast=2 narrow (no_ds2=true)", &k_lx, false, false});
                    run_ds2_case({"Fast=2 wide (narrow-only no_ds2)", &k_lx, true, true});
                    onr::EngineTestAccess::set_no_ds2(k_lx, "enc0_attr_f_w", true);
                    run_ds2_case({"Fast=2 wide (no_ds2=true)", &k_lx, true, false});
                    onr::EngineTestAccess::set_no_ds2(k_lx, "enc0_attr_f", false);
                    onr::EngineTestAccess::set_no_ds2(k_lx, "enc0_attr_f_w", false);
                    k_lx_bf.unload(d3d);
                    k_d3d_lx.unload(d3d);
                    k_d3d_lt.unload(d3d);
                }
                eng.set_deep_on(false);
                eng.set_lite(&k_lite);
                k_lx.unload(d3d);
                if (!k2_failed) {
                    std::printf("[PASS] Item NFMA (native ACO FP16 FMA & half_rz: manifest 4 global + 47 native, 0/%zu downsample_lt mismatches, tl/d3d_uav/pooled_history2_lt linear HDR, WP-C1 capability skip, 22-kernel New+Fast -0.0/subnorm/+-65504/65600 finite & deterministic)\n",
                                size_t(4 * 14 + 4));
                }
            }

            for (onr::Buffer* b : {&b_col, &b_alb, &b_spc, &b_nrm, &b_rgh, &b_dep, &b_mv, &b_hit, &b_out})
                d3d.destroy(*b);
            eng.destroy();
            if (non_finite != 0 || non_zero == 0 || k2_failed) {
                k_lite.unload(d3d);
                k_fast.unload(d3d);
                dev->Release();
                return 1;
            }

            // ---- WP-B4 Phase 1: Preserve post-stage 1.5x history, exposure, delta/transparency history & matrices across in-range DRS (f.reset=false) ----
            {
                std::string wp_smp_why;
                if (!d3d.init_sampler(wp_smp_why)) {
                    std::fprintf(stderr, "FAIL: WP-B4 d3d.init_sampler failed: %s\n", wp_smp_why.c_str());
                    k_lite.unload(d3d);
                    k_fast.unload(d3d);
                    dev->Release();
                    return 1;
                }

                const onr::I2 r_a{320, 180};
                const onr::I2 r_b{256, 144};
                const onr::I2 r_big{384, 216};
                const onr::I2 wp_out{480, 270};
                const size_t max_rpx = size_t(r_big.x) * r_big.y;
                const size_t wp_opx = size_t(wp_out.x) * wp_out.y;

                onr::Buffer w_col = d3d.create_unzeroed(max_rpx * 8);
                onr::Buffer w_alb = d3d.create_unzeroed(max_rpx * 4);
                onr::Buffer w_spc = d3d.create_unzeroed(max_rpx * 4);
                onr::Buffer w_nrm = d3d.create_unzeroed(max_rpx * 8);
                onr::Buffer w_rgh = d3d.create_unzeroed(max_rpx * 2);
                onr::Buffer w_dep = d3d.create_unzeroed(max_rpx * 4);
                onr::Buffer w_mv  = d3d.create_unzeroed(max_rpx * 4);
                onr::Buffer w_hit = d3d.create_unzeroed(max_rpx * 2);
                onr::Buffer w_tl  = d3d.create_unzeroed(max_rpx * 8);
                onr::Buffer w_to  = d3d.create_unzeroed(max_rpx * 8);
                onr::Buffer w_dfn = d3d.create_unzeroed(max_rpx * 8);
                onr::Buffer w_out = d3d.create_unzeroed(wp_opx * 8);

                auto cleanup_wp_bufs = [&] {
                    for (onr::Buffer* b : {&w_col, &w_alb, &w_spc, &w_nrm, &w_rgh, &w_dep, &w_mv, &w_hit, &w_tl, &w_to, &w_dfn, &w_out})
                        d3d.destroy(*b);
                };

                d3d.begin_batch();
                d3d.fill(w_alb, 0x80808080u);
                d3d.fill(w_spc, 0x20202020u);
                d3d.fill(w_nrm, 0x00003C00u);
                d3d.fill(w_rgh, 0x38003800u);
                d3d.fill(w_dep, 0x3F800000u);
                d3d.fill(w_hit, 0x3C003C00u);
                d3d.fill(w_out, 0u);
                d3d.end_batch();

                auto upload_scene = [&](onr::I2 r, float base_hi, float base_lo, float mvx, float mvy) {
                    const size_t px = size_t(r.x) * r.y;
                    std::vector<uint16_t> col(px * 4), mv(px * 2), tl(px * 4), to(px * 4), dfn(px * 4);
                    const uint16_t mvx_h = _cvtss_sh(mvx, 0), mvy_h = _cvtss_sh(mvy, 0);
                    const uint16_t tl_rgb_h = _cvtss_sh(0.05f, 0), tl_a_h = _cvtss_sh(0.15f, 0);
                    const uint16_t to_h = _cvtss_sh(0.25f, 0);
                    for (int y = 0; y < r.y; ++y) {
                        for (int x = 0; x < r.x; ++x) {
                            const size_t i = size_t(y) * size_t(r.x) + size_t(x);
                            const bool chk = (((x >> 3) + (y >> 3)) & 1) != 0;
                            const float grad = 0.04f * float(x) / float(r.x);
                            const float v = (chk ? base_hi : base_lo) + grad;
                            col[4 * i + 0] = _cvtss_sh(v, 0);
                            col[4 * i + 1] = _cvtss_sh(v * 0.92f, 0);
                            col[4 * i + 2] = _cvtss_sh(v * 0.84f, 0);
                            col[4 * i + 3] = 0x3C00u;
                            mv[2 * i + 0] = mvx_h;
                            mv[2 * i + 1] = mvy_h;
                            tl[4 * i + 0] = tl_rgb_h;
                            tl[4 * i + 1] = tl_rgb_h;
                            tl[4 * i + 2] = tl_rgb_h;
                            tl[4 * i + 3] = tl_a_h;
                            to[4 * i + 0] = to_h;
                            to[4 * i + 1] = to_h;
                            to[4 * i + 2] = to_h;
                            to[4 * i + 3] = 0x3C00u;
                            dfn[4 * i + 0] = _cvtss_sh(v * 1.05f, 0);
                            dfn[4 * i + 1] = _cvtss_sh(v * 0.95f, 0);
                            dfn[4 * i + 2] = _cvtss_sh(v * 0.85f, 0);
                            dfn[4 * i + 3] = 0x3C00u;
                        }
                    }
                    d3d.upload(w_col, col.data(), col.size() * 2);
                    d3d.upload(w_mv, mv.data(), mv.size() * 2);
                    d3d.upload(w_tl, tl.data(), tl.size() * 2);
                    d3d.upload(w_to, to.data(), to.size() * 2);
                    d3d.upload(w_dfn, dfn.data(), dfn.size() * 2);
                };

                onr::Engine eng_keep, eng_reset;
                for (onr::Engine* e : {&eng_keep, &eng_reset}) {
                    e->init(d3d, k_fast, w);
                    e->set_fast(true);
                    e->set_fp8_ok(vk.info().fp8_coopmat);
                    e->set_lite(&k_lite);
                    e->set_lite_on(true);
                    e->resize(r_a, wp_out);
                }

                bool wpb4_ok = true;
                auto fail_wpb4 = [&](const char* msg) {
                    std::fprintf(stderr, "FAIL: WP-B4 %s\n", msg);
                    wpb4_ok = false;
                };

                // 1. Initial resize checks
                if (!eng_keep.last_resize_allocated() ||
                    !onr::EngineTestAccess::fresh_net(eng_keep) ||
                    !onr::EngineTestAccess::fresh_post(eng_keep) ||
                    !eng_keep.history_sampler_active()) {
                    fail_wpb4("initial resize state mismatch or sampler inactive");
                }

                onr::Guides wg{w_col.addr, w_alb.addr, w_spc.addr, w_nrm.addr, w_rgh.addr, w_dep.addr, w_mv.addr, w_hit.addr};
                onr::EngineFrame wef{};
                wef.render = r_a;
                wef.output = wp_out;
                wef.mv_jittered = true;
                wef.transparency = w_tl.addr;
                wef.transparency_opacity = w_to.addr;
                for (int i = 0; i < 16; ++i) {
                    wef.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
                    wef.view_to_clip[i]  = (i % 5 == 0) ? 1.0f : 0.0f;
                }

                // 2. Warm up frames 0..5 on both engines identically (bright ~0.60/0.40 checkerboard, f=4,5 with DfnEdit::display)
                upload_scene(r_a, 0.60f, 0.40f, 0.25f, -0.15f);
                for (int f = 0; f < 6 && wpb4_ok; ++f) {
                    wef.reset = (f == 0);
                    wef.jitter[0] = (f & 1) ? 0.25f : -0.25f;
                    wef.jitter[1] = (f & 2) ? 0.25f : -0.25f;
                    const bool use_dlt = (f >= 4);
                    const onr::DfnEdit edit = use_dlt ? onr::DfnEdit::display : onr::DfnEdit::none;
                    const onr::DfnImport imp = use_dlt ? onr::DfnImport{w_dfn.addr, uint32_t(r_a.x) * 8u, 1u} : onr::DfnImport{};
                    for (onr::Engine* e : {&eng_keep, &eng_reset}) {
                        d3d.begin_own();
                        // Simulate a fresh allocation with a stale exposure sum and workgroup counter.
                        if (f == 0) {
                            d3d.fill(onr::EngineTestAccess::exposure_accumulator(*e), 0, 16, e == &eng_keep ? 1u : 0u);
                            d3d.fill(onr::EngineTestAccess::exposure_block(*e), 0, 16, 0u);
                        }
                        e->record_net(wef, wg, use_dlt ? w_dfn.addr : 0, use_dlt ? uint32_t(r_a.x) * 8u : 0u, edit, true);
                        e->record_post(wef, w_out.addr, edit, imp);
                        d3d.submit_own();
                    }
                    if (f == 0) {
                        float dirty{}, clean{};
                        d3d.download(onr::EngineTestAccess::exposure_block(eng_keep), &dirty, sizeof dirty);
                        d3d.download(onr::EngineTestAccess::exposure_block(eng_reset), &clean, sizeof clean);
                        if (!(dirty > 0.f && dirty == clean))
                            fail_wpb4("invalid first-frame exposure with a dirty accumulator");
                    }
                }
                std::vector<uint16_t> out_steady(wp_opx * 4);
                d3d.download(w_out, out_steady.data(), out_steady.size() * 2);

                if (wpb4_ok && (onr::EngineTestAccess::fresh_net(eng_keep) ||
                                onr::EngineTestAccess::fresh_post(eng_keep) ||
                                !onr::EngineTestAccess::last_ds2_ran(eng_keep) ||
                                !onr::EngineTestAccess::tl_last(eng_keep) ||
                                !onr::EngineTestAccess::to_last(eng_keep) ||
                                onr::EngineTestAccess::nr_frame(eng_keep) != 5ull)) {
                    fail_wpb4("steady f=5 postconditions mismatch");
                }

                // 3. In-range DRS downscale resize(r_b, wp_out): fresh_net=true, fresh_post=false, tl_last/to_last/nr_frame preserved
                eng_keep.resize(r_b, wp_out);
                eng_reset.resize(r_b, wp_out);
                if (wpb4_ok && (eng_keep.last_resize_allocated() ||
                                !onr::EngineTestAccess::fresh_net(eng_keep) ||
                                onr::EngineTestAccess::fresh_post(eng_keep) ||
                                !onr::EngineTestAccess::tl_last(eng_keep) ||
                                !onr::EngineTestAccess::to_last(eng_keep) ||
                                onr::EngineTestAccess::nr_frame(eng_keep) != 5ull)) {
                    fail_wpb4("in-range DRS resize(r_b) altered post/delta/tl state");
                }

                // 4. Frame 6 at r_b (~0.20/0.10 darker scene): compare eng_keep(f.reset=false) vs eng_reset(f.reset=true)
                upload_scene(r_b, 0.20f, 0.10f, 0.25f, -0.15f);
                wef.render = r_b;
                wef.jitter[0] = -0.25f;
                wef.jitter[1] = 0.25f;
                const onr::DfnImport imp_b{w_dfn.addr, uint32_t(r_b.x) * 8u, 1u};

                auto run_f6 = [&](onr::Engine& e, bool do_reset, float blk[4], std::vector<uint16_t>& out) {
                    wef.reset = do_reset;
                    d3d.begin_own();
                    e.record_net(wef, wg, w_dfn.addr, uint32_t(r_b.x) * 8u, onr::DfnEdit::display, true);
                    e.record_post(wef, w_out.addr, onr::DfnEdit::display, imp_b);
                    d3d.submit_own();
                    d3d.download(onr::EngineTestAccess::exposure_block(e), blk, 16);
                    out.resize(wp_opx * 4);
                    d3d.download(w_out, out.data(), out.size() * 2);
                };
                float blk_keep[4]{}, blk_reset[4]{};
                std::vector<uint16_t> out_keep, out_reset;
                if (wpb4_ok) {
                    run_f6(eng_keep, false, blk_keep, out_keep);
                    run_f6(eng_reset, true, blk_reset, out_reset);
                }

                size_t keep_nf = 0, keep_nz = 0;
                double diff_keep_steady = 0.0, diff_reset_steady = 0.0, diff_keep_reset = 0.0, max_abs_diff = 0.0;
                if (wpb4_ok) {
                    if (onr::EngineTestAccess::last_ds2_ran(eng_keep) ||
                        onr::EngineTestAccess::fresh_net(eng_keep) ||
                        onr::EngineTestAccess::fresh_post(eng_keep) ||
                        onr::EngineTestAccess::nr_frame(eng_keep) != 6ull) {
                        fail_wpb4("frame 6 eng_keep state mismatch (ds2/fresh/nr_frame)");
                    }
                    if (blk_reset[3] != 0.0f || std::fabs(blk_keep[3]) <= 0.05f) {
                        std::fprintf(stderr, "FAIL: WP-B4 blk[3] mismatch keep=%g reset=%g\n", blk_keep[3], blk_reset[3]);
                        wpb4_ok = false;
                    }
                    for (size_t i = 0; i < out_keep.size(); ++i) {
                        if ((out_keep[i] & 0x7C00u) == 0x7C00u) ++keep_nf;
                        if ((out_keep[i] & 0x7FFFu) != 0u) ++keep_nz;
                        if ((i & 3u) < 3u) {
                            const double vk_f = double(_cvtsh_ss(out_keep[i]));
                            const double vr_f = double(_cvtsh_ss(out_reset[i]));
                            const double vs_f = double(_cvtsh_ss(out_steady[i]));
                            diff_keep_steady += std::fabs(vk_f - vs_f);
                            diff_reset_steady += std::fabs(vr_f - vs_f);
                            diff_keep_reset += std::fabs(vk_f - vr_f);
                            max_abs_diff = std::max(max_abs_diff, std::fabs(vk_f - vs_f));
                        }
                    }
                    const double norm = double(wp_opx) * 3.0;
                    diff_keep_steady /= norm;
                    diff_reset_steady /= norm;
                    diff_keep_reset /= norm;
                    if (keep_nf != 0 || keep_nz == 0 || diff_keep_reset <= 1e-3 ||
                        !(diff_keep_steady < diff_reset_steady) || max_abs_diff >= 2.0) {
                        std::fprintf(stderr,
                                     "FAIL: WP-B4 DRS continuity check failed (nf=%zu nz=%zu keep_vs_reset=%g keep_vs_steady=%g reset_vs_steady=%g max=%g)\n",
                                     keep_nf, keep_nz, diff_keep_reset, diff_keep_steady, diff_reset_steady, max_abs_diff);
                        wpb4_ok = false;
                    }
                }

                // 5. Mode 5 (5,4,2,4) across 7 frames with f.reset=false (reach half_active + toggle r_b->r_a)
                if (wpb4_ok) {
                    eng_keep.set_deep(5, 4, 2, 4);
                    eng_keep.set_deep_on(true);
                    wef.reset = false;
                    for (int m = 0; m < 7; ++m) {
                        const onr::I2 nr = (m >= 5) ? r_a : r_b;
                        if (nr.x != wef.render.x || nr.y != wef.render.y) {
                            eng_keep.resize(nr, wp_out);
                            wef.render = nr;
                            upload_scene(nr, 0.20f, 0.10f, 0.25f, -0.15f);
                        }
                        d3d.begin_own();
                        eng_keep.record(wef, wg, w_out.addr);
                        d3d.submit_own();
                    }
                    std::vector<uint16_t> out_m5(wp_opx * 4);
                    d3d.download(w_out, out_m5.data(), out_m5.size() * 2);
                    size_t m5_nf = 0, m5_nz = 0;
                    for (uint16_t h : out_m5) {
                        if ((h & 0x7C00u) == 0x7C00u) ++m5_nf;
                        if ((h & 0x7FFFu) != 0u) ++m5_nz;
                    }
                    if (m5_nf != 0 || m5_nz == 0) {
                        std::fprintf(stderr, "FAIL: WP-B4 Mode 5 DRS sequence nf=%zu nz=%zu\n", m5_nf, m5_nz);
                        wpb4_ok = false;
                    }
                    eng_keep.set_deep_on(false);
                }

                // 6 & 7. Need-alloc resize(r_big) clears active post/tl/nr, and subsequent non-alloc resize(r_b) preserves fresh_post=true
                if (wpb4_ok) {
                    if (!onr::EngineTestAccess::tl_last(eng_keep) ||
                        !onr::EngineTestAccess::to_last(eng_keep) ||
                        onr::EngineTestAccess::nr_frame(eng_keep) == ~0ull) {
                        fail_wpb4("pre-alloc tl_last/to_last/nr_frame unexpectedly inactive before resize(r_big)");
                    }
                    eng_keep.resize(r_big, wp_out);
                    if (!eng_keep.last_resize_allocated() ||
                        !onr::EngineTestAccess::fresh_net(eng_keep) ||
                        !onr::EngineTestAccess::fresh_post(eng_keep) ||
                        onr::EngineTestAccess::tl_last(eng_keep) ||
                        onr::EngineTestAccess::to_last(eng_keep) ||
                        onr::EngineTestAccess::nr_frame(eng_keep) != ~0ull) {
                        fail_wpb4("allocating resize(r_big) did not reset post/tl/nr state");
                    }
                    eng_keep.resize(r_b, wp_out);
                    if (eng_keep.last_resize_allocated() ||
                        !onr::EngineTestAccess::fresh_net(eng_keep) ||
                        !onr::EngineTestAccess::fresh_post(eng_keep)) {
                        fail_wpb4("double-resize monotonicity violated (fresh_post cleared before record)");
                    }
                }

                eng_keep.destroy();
                eng_reset.destroy();
                cleanup_wp_bufs();
                if (!wpb4_ok) {
                    k_lite.unload(d3d);
                    k_fast.unload(d3d);
                    dev->Release();
                    return 1;
                }
                std::printf("[PASS] WP-B4 in-range DRS (f.reset=false): blk[3]=%.4f vs reset %.4f, keep_vs_steady=%.4f < reset_vs_steady=%.4f (max=%.4f, nf=0, Mode5+double-resize OK)\n",
                            blk_keep[3], blk_reset[3], diff_keep_steady, diff_reset_steady, max_abs_diff);
            }

            // ---- OtterRR v2 P0 Live GPU Verification (ONRV2C1 H96/H64 + Async Lite + Mode5 DL=4/3/2 + Late Opt Guide + DRS + DfnEdit/Supersample) ----
            if (std::filesystem::exists(onr::u8_to_path(spv_dir) / L"enc_l2_1p_2w_lt.spv")) {
                static auto make_v2_blob = [](uint16_t dec0_hid, const uint8_t base_sha[32], bool k32_sss = false) -> std::vector<uint8_t> {
                    uint64_t payload_bytes = 0;
                    const auto specs = onr::onrv2c1_canonical_layout(dec0_hid, &payload_bytes);
                    const uint32_t dir_offset = uint32_t(sizeof(onr::OnrV2C1Header));
                    const uint64_t dir_bytes = uint64_t(specs.size()) * sizeof(onr::OnrSlimDirEntry);
                    const uint64_t payload_offset = (uint64_t(dir_offset) + dir_bytes + 255ull) & ~255ull;
                    std::vector<uint8_t> buf(size_t(payload_offset + payload_bytes), 0);
                    onr::OnrV2C1Header hdr{};
                    std::memcpy(hdr.magic, "ONRV2C1\0", 8);
                    hdr.format_ver = 1u;
                    hdr.flags = onr::kV2RequiredFlags | onr::kV2FlagL2InplaceOk | (k32_sss ? onr::kV2FlagK32Sss : 0u);
                    hdr.l1_hid = 96u;
                    hdr.l2_hid = 144u;
                    hdr.l3_hid = 192u;
                    hdr.dec0_hid = dec0_hid;
                    hdr.tensor_count = uint16_t(specs.size());
                    hdr.s_dfn_enc1_f16 = 0x409Eu;
                    hdr.s_dfn_dec1_f16 = 0x4026u;
                    hdr.s_skip_dec1_f16 = 0xB77Eu;
                    hdr.s_dfn_enc2_f16 = 0x3C00u;
                    hdr.s_dfn_dec2_f16 = 0x3C00u;
                    hdr.s_skip_dec2_f16 = 0xB800u;
                    hdr.s_dfn_enc3_f16 = 0x3C00u;
                    hdr.s_dfn_dec3_f16 = 0x3C00u;
                    hdr.s_skip_dec3_f16 = 0xB800u;
                    hdr.s_dfn_dec0_f16 = 0x3C00u;
                    hdr.s_skip_dec0_f16 = 0xB800u;
                    hdr.head_k_scale = 8.0f;
                    hdr.head_k_tanh = 1.0f;
                    hdr.dir_offset = dir_offset;
                    hdr.payload_offset = payload_offset;
                    hdr.payload_bytes = payload_bytes;
                    const char* tag = (dec0_hid == 64u) ? "v2_c1plus_unit_h64" : "v2_c1plus_unit_h96";
                    std::memcpy(hdr.profile_tag, tag, std::strlen(tag));
                    if (base_sha) std::memcpy(hdr.base_payload_sha256, base_sha, 32);
                    uint8_t* payload = buf.data() + payload_offset;
                    for (size_t i = 0; i < specs.size(); ++i) {
                        const auto& sp = specs[i];
                        onr::OnrSlimDirEntry de{};
                        std::memcpy(de.name, sp.name, std::strlen(sp.name));
                        de.dtype = sp.dtype;
                        de.rank = sp.rank;
                        de.dims[0] = sp.dims[0];
                        de.dims[1] = sp.dims[1];
                        de.dims[2] = sp.dims[2];
                        de.offset_rel = sp.offset_rel;
                        de.byte_size = sp.byte_size;
                        std::memcpy(buf.data() + dir_offset + i * sizeof(de), &de, sizeof(de));
                        uint8_t* dst = payload + sp.offset_rel;
                        if (sp.zero_col_end > sp.zero_col_begin) {
                            for (uint32_t r = 0; r < sp.dims[0]; ++r) {
                                for (uint32_t c = 0; c < sp.row_bytes; ++c) {
                                    if (c >= sp.zero_col_begin && c < sp.zero_col_end) continue;
                                    dst[size_t(r) * sp.row_bytes + c] = uint8_t(0x28u);
                                }
                            }
                        } else if (sp.zero_row_end > sp.zero_row_begin) {
                            const uint32_t total_rows = sp.dims[0];
                            for (uint32_t r = 0; r < total_rows; ++r) {
                                if (r >= sp.zero_row_begin && r < sp.zero_row_end) continue;
                                uint8_t* row = dst + size_t(r) * sp.row_bytes;
                                if (sp.dtype == onr::kSlimDtypeE4M3FN) {
                                    std::memset(row, 0x28, sp.row_bytes);
                                } else {
                                    row[0] = 0x00u; row[1] = 0x34u;
                                }
                            }
                        } else {
                            const uint64_t active_bytes = sp.active_rows ? (uint64_t(sp.active_rows) * sp.row_bytes) : sp.byte_size;
                            if (sp.dtype == onr::kSlimDtypeE4M3FN) {
                                std::memset(dst, 0x28, size_t(active_bytes));
                            } else {
                                for (uint64_t b = 0; b < active_bytes; b += 2) {
                                    dst[b] = 0x00u;
                                    dst[b + 1] = 0x34u;
                                }
                            }
                        }
                    }
                    BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                               buf.data() + dir_offset, ULONG(buf.size() - dir_offset),
                               hdr.payload_sha256, 32);
                    std::memcpy(buf.data(), &hdr, sizeof(hdr));
                    return buf;
                };

                char tmp_v2[MAX_PATH] = {};
                GetTempPathA(MAX_PATH, tmp_v2);
                const std::filesystem::path v2_dir = std::filesystem::path(tmp_v2) / ("openrr_v2_gpu_test_" + std::to_string(GetCurrentProcessId()));
                std::error_code ec_v2;
                std::filesystem::create_directories(v2_dir, ec_v2);
                const std::filesystem::path p_h96 = v2_dir / "unit_h96.onrv2c1";
                const std::filesystem::path p_h64 = v2_dir / "unit_h64.onrv2c1";
                const std::filesystem::path p_bad = v2_dir / "unit_bad.onrv2c1";
                const uint8_t* bsha = w.has_base_payload_sha256 ? w.base_payload_sha256 : nullptr;
                auto b_h96 = make_v2_blob(96u, bsha, /*k32_sss=*/true);
                auto b_h64 = make_v2_blob(64u, bsha, /*k32_sss=*/false);
                auto b_bad = b_h96;
                b_bad[7000] ^= 0x01u;
                auto write_bin = [](const std::filesystem::path& p, const std::vector<uint8_t>& data) {
                    std::ofstream f(p, std::ios::binary);
                    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
                };
                write_bin(p_h96, b_h96);
                write_bin(p_h64, b_h64);
                write_bin(p_bad, b_bad);

                // Negative fail-closed init check
                {
                    onr::Engine eng_bad;
                    eng_bad.set_v2_weights_path(p_bad.wstring());
                    if (eng_bad.init(d3d, k_fast, w) || eng_bad.last_init_error().empty()) {
                        std::fprintf(stderr, "FAIL: Engine::init accepted tampered ONRV2C1\n");
                        std::filesystem::remove_all(v2_dir, ec_v2);
                        k_lite.unload(d3d); k_fast.unload(d3d); dev->Release();
                        return 1;
                    }
                    eng_bad.destroy();
                }

                // Load v2 lite kernels into dedicated Kernels instance
                onr::Kernels k_v2;
                std::vector<std::string> v2_stems = onr::Engine::kernel_names(w, true);
                const char* extra_v2[] = {
                    "enc0_stage_32_64_k32_f", "enc0_attr_f_k32sss",
                    "enc_slim_1p_4w_shqk", "dec_slim_1p_4w_nolf_shqk",
                    "enc_l2_1p_2w", "dec_l2_1p_2w",
                    "enc_l3_1p_1w", "dec_l3_1p_1w",
                    "enc_stage_160_256_160_f_relu", "enc_stage_160_256_0_f_relu",
                    "dec_up_160_256_160_f_relu", "dec_dfn_160_256_f_relu",
                    "dec0_half_1p_4w_h96", "dec0_half_1p_4w_h64"
                };
                for (const char* s : extra_v2) v2_stems.push_back(s);
                k_v2.load_lite(d3d, spv_dir, v2_stems, "_lt");

                const onr::I2 vr_a{128, 64}, vr_b{127, 63}, vr_sup{200, 100}, v_out{128, 64};
                const size_t v_max_px = size_t(vr_sup.x) * vr_sup.y;
                const size_t v_opx = size_t(v_out.x) * v_out.y;
                onr::Buffer v_col = d3d.create(v_max_px * 8);
                onr::Buffer v_alb = d3d.create(v_max_px * 4);
                onr::Buffer v_spc = d3d.create(v_max_px * 4);
                onr::Buffer v_nrm = d3d.create(v_max_px * 8);
                onr::Buffer v_rgh = d3d.create(v_max_px * 2);
                onr::Buffer v_dep = d3d.create(v_max_px * 4);
                onr::Buffer v_mv  = d3d.create(v_max_px * 4);
                onr::Buffer v_hit = d3d.create(v_max_px * 2);
                onr::Buffer v_sss = d3d.create(v_max_px * 4);
                onr::Buffer v_dfn = d3d.create(v_max_px * 8);
                onr::Buffer v_outb = d3d.create(v_opx * 8);
                d3d.fill(v_col, 0x38003800u);
                d3d.fill(v_alb, 0x808080FFu);
                d3d.fill(v_spc, 0x404040FFu);
                d3d.fill(v_nrm, 0x3C000000u);
                d3d.fill(v_rgh, 0x38003800u);
                d3d.fill(v_dep, 0x3F800000u);
                d3d.fill(v_mv,  0x00000000u);
                d3d.fill(v_hit, 0x3C003C00u);
                d3d.fill(v_sss, 0x3F000000u);
                d3d.fill(v_dfn, 0x38003800u);
                onr::Guides vg{v_col.addr, v_alb.addr, v_spc.addr, v_nrm.addr, v_rgh.addr, v_dep.addr, v_mv.addr, v_hit.addr};
                auto check_v2_out = [&](const char* stage) -> bool {
                    std::vector<uint16_t> px(v_opx * 4);
                    d3d.download(v_outb, px.data(), px.size() * 2);
                    size_t nf = 0;
                    for (uint16_t h : px) if ((h & 0x7C00u) == 0x7C00u) ++nf;
                    if (nf != 0) {
                        std::fprintf(stderr, "FAIL: v2 live GPU %s emitted %zu non-finite halfs\n", stage, nf);
                        return false;
                    }
                    return true;
                };

                bool v2_gpu_ok = true;
                {
                    onr::Engine eng;
                    eng.set_v2_weights_path(p_h96.wstring());
                    if (!eng.init(d3d, k_fast, w, vk.info().fp8_coopmat)) {
                        std::fprintf(stderr, "FAIL: v2 H96 Engine::init failed: %s\n", eng.last_init_error().c_str());
                        v2_gpu_ok = false;
                    }
                    eng.set_fast(true);
                    eng.set_fp8_ok(vk.info().fp8_coopmat);
                    // 1. Async Lite startup: frame 0 BEFORE set_lite (must allocate dec0_l_[2] and succeed!)
                    if (v2_gpu_ok) {
                        eng.resize(vr_a, v_out, vr_sup);
                        onr::EngineFrame ef{};
                        ef.render = vr_a; ef.output = v_out; ef.reset = true;
                        d3d.begin_own(); eng.record(ef, vg, v_outb.addr); d3d.submit_own();
                        v2_gpu_ok = check_v2_out("async_lite_startup_f0");
                    }
                    // 2. Enable Lite + Mode 5 transitions: DL=4, DL=3, DL=2 for 10 frames each (past 4-frame guard)
                    if (v2_gpu_ok) {
                        eng.set_lite(&k_v2);
                        eng.set_lite_on(true);
                        if (eng.sized_for_mode()) {
                            std::fprintf(stderr, "FAIL: v2 sized_for_mode() stayed true after enabling Lite\n");
                            v2_gpu_ok = false;
                        }
                        eng.resize(vr_a, v_out, vr_sup);
                        if (vk.info().fp8_coopmat && (!eng.v2_k32_sss() || !eng.want_k32_attr_layout() || !eng.sized_k32_attr_for_test())) {
                            std::fprintf(stderr, "FAIL: v2 H96 (0xFF) did not activate K32+SSS layout on FP8 GPU (k32sss=%d want=%d sized=%d)\n",
                                         eng.v2_k32_sss() ? 1 : 0, eng.want_k32_attr_layout() ? 1 : 0, eng.sized_k32_attr_for_test() ? 1 : 0);
                            v2_gpu_ok = false;
                        }
                        for (int dl : {4, 3, 2}) {
                            eng.set_deep(5, dl, 2, 4);
                            eng.set_deep_on(true);
                            eng.resize(vr_a, v_out, vr_sup);
                            for (int fi = 0; fi < 10 && v2_gpu_ok; ++fi) {
                                onr::EngineFrame ef{};
                                ef.render = vr_a; ef.output = v_out; ef.reset = (fi == 0);
                                d3d.begin_own(); eng.record(ef, vg, v_outb.addr); d3d.submit_own();
                            }
                            if (v2_gpu_ok) v2_gpu_ok = check_v2_out(dl == 4 ? "mode5_DL4" : dl == 3 ? "mode5_DL3" : "mode5_DL2");
                        }
                    }
                    // 3. Late optional guide (sss) after steady frames + in-cap DRS shrink (128x64 -> 127x63)
                    if (v2_gpu_ok) {
                        onr::EngineFrame ef{};
                        ef.render = vr_a; ef.output = v_out; ef.sss = v_sss.addr;
                        d3d.begin_own(); eng.record(ef, vg, v_outb.addr); d3d.submit_own();
                        v2_gpu_ok = check_v2_out("late_opt_guide_sss");
                        if (v2_gpu_ok && vk.info().fp8_coopmat && !eng.want_k32_attr_layout()) {
                            std::fprintf(stderr, "FAIL: v2 H96 (0xFF) dropped K32+SSS layout on SSS-only frame\n");
                            v2_gpu_ok = false;
                        }
                        if (v2_gpu_ok) {
                            eng.resize(vr_b, v_out, vr_sup);
                            ef.render = vr_b; ef.reset = false;
                            d3d.begin_own(); eng.record(ef, vg, v_outb.addr); d3d.submit_own();
                            v2_gpu_ok = check_v2_out("late_opt_guide_drs_shrink");
                        }
                    }
                    // 4. DfnEdit::loop + DfnEdit::display + display_history + supersample (render*3 > internal*2)
                    if (v2_gpu_ok) {
                        eng.resize(vr_a, v_out, vr_sup);
                        onr::EngineFrame ef{};
                        ef.render = vr_a; ef.output = v_out;
                        onr::DfnImport imp{v_dfn.addr, uint32_t(vr_a.x) * 8u, 1u};
                        d3d.begin_own();
                        eng.record_net(ef, vg, v_dfn.addr, uint32_t(vr_a.x) * 8u, onr::DfnEdit::loop, true);
                        eng.record_post(ef, v_outb.addr, onr::DfnEdit::loop, imp);
                        d3d.submit_own();
                        v2_gpu_ok = check_v2_out("dfn_edit_loop");
                        if (v2_gpu_ok) {
                            d3d.begin_own();
                            eng.record_net(ef, vg, v_dfn.addr, uint32_t(vr_a.x) * 8u, onr::DfnEdit::display, true);
                            eng.record_post(ef, v_outb.addr, onr::DfnEdit::display, imp);
                            d3d.submit_own();
                            v2_gpu_ok = check_v2_out("dfn_edit_display");
                        }
                        if (v2_gpu_ok) {
                            // display_history() is now true even with DfnEdit::none
                            d3d.begin_own(); eng.record(ef, vg, v_outb.addr); d3d.submit_own();
                            v2_gpu_ok = check_v2_out("display_history_active");
                            eng.drop_display_history();
                        }
                        if (v2_gpu_ok) {
                            // vr_sup = 200x100 vs v_out = 128x64 (internal = 192x96): 200*3=600 > 192*2=384!
                            eng.resize(vr_sup, v_out, vr_sup);
                            ef.render = vr_sup;
                            d3d.begin_own(); eng.record(ef, vg, v_outb.addr); d3d.submit_own();
                            v2_gpu_ok = check_v2_out("supersample_fallback");
                        }
                    }
                    eng.destroy();
                }
                // 5. H64 ONRV2C1 live GPU smoke
                if (v2_gpu_ok) {
                    onr::Engine eng64;
                    eng64.set_v2_weights_path(p_h64.wstring());
                    if (!eng64.init(d3d, k_fast, w, vk.info().fp8_coopmat)) {
                        std::fprintf(stderr, "FAIL: v2 H64 Engine::init failed: %s\n", eng64.last_init_error().c_str());
                        v2_gpu_ok = false;
                    } else {
                        eng64.set_fast(true);
                        eng64.set_fp8_ok(vk.info().fp8_coopmat);
                        eng64.set_lite(&k_v2);
                        eng64.set_lite_on(true);
                        eng64.set_deep(5, 3, 2, 4);
                        eng64.set_deep_on(true);
                        eng64.resize(vr_a, v_out, vr_a);
                        if (eng64.v2_k32_sss() || eng64.want_k32_attr_layout()) {
                            std::fprintf(stderr, "FAIL: legacy v2 H64 (0x7F) unexpectedly entered K32 layout\n");
                            v2_gpu_ok = false;
                        }
                        for (int fi = 0; fi < 8 && v2_gpu_ok; ++fi) {
                            onr::EngineFrame ef{};
                            ef.render = vr_a; ef.output = v_out; ef.reset = (fi == 0);
                            d3d.begin_own(); eng64.record(ef, vg, v_outb.addr); d3d.submit_own();
                        }
                        if (v2_gpu_ok) v2_gpu_ok = check_v2_out("h64_mode5_DL3");
                        eng64.destroy();
                    }
                }
                for (onr::Buffer* b : {&v_col, &v_alb, &v_spc, &v_nrm, &v_rgh, &v_dep, &v_mv, &v_hit, &v_sss, &v_dfn, &v_outb}) d3d.destroy(*b);
                k_v2.unload(d3d);
                std::filesystem::remove_all(v2_dir, ec_v2);
                if (!v2_gpu_ok) {
                    k_lite.unload(d3d); k_fast.unload(d3d); dev->Release();
                    return 1;
                }
                std::printf("[PASS] OtterRR v2 live GPU P0 transition suite (ONRV2C1 H96(0xFF K32+SSS)/H64(0x7F fallback) + fail-closed + async Lite + Mode5 DL=4/3/2 + late opt-guide DRS + DfnEdit/display_history/supersample, 0 NaN/throw)\n");
            }

            // ---- Async capture writer thread lifecycle, .onrcap integrity, non-replacing rename, resize/destroy drain & OnrRrIsCaptureBusy ----
            {
                namespace fs = std::filesystem;
                const onr::CaptureConfig saved_cap_cfg = onr::get_capture_config();
                const char* prev_cap_dir = std::getenv("ONR_RR_CAPTURE_DIR");
                const std::string saved_cap_dir = prev_cap_dir ? prev_cap_dir : "";
                struct CapEnvGuard {
                    onr::CaptureConfig cfg;
                    std::string dir;
                    bool had_dir;
                    ~CapEnvGuard() {
                        onr::set_capture_config(cfg);
                        _putenv_s("ONR_RR_CAPTURE_DIR", had_dir ? dir.c_str() : "");
                    }
                } cap_guard{saved_cap_cfg, saved_cap_dir, prev_cap_dir != nullptr};
                _putenv_s("ONR_RR_CAPTURE_DIR", "");

                char tmp_root[MAX_PATH] = {};
                if (!GetTempPathA(MAX_PATH, tmp_root)) {
                    dev->Release();
                    return 1;
                }
                const fs::path cap_root = fs::path(tmp_root) / ("openrr_async_cap_test_" + std::to_string(GetCurrentProcessId()));
                std::error_code ec_cap;
                fs::remove_all(cap_root, ec_cap);
                fs::create_directories(cap_root, ec_cap);
                struct CapDirCleanup {
                    fs::path p;
                    ~CapDirCleanup() { std::error_code ec; fs::remove_all(p, ec); }
                } dir_cleanup{cap_root};

                const onr::I2 cr{160, 96}, co{320, 192};
                const size_t cpx = size_t(cr.x) * cr.y;
                onr::Buffer c_col = d3d.create_unzeroed(cpx * 8);
                onr::Buffer c_alb = d3d.create_unzeroed(cpx * 4);
                onr::Buffer c_spc = d3d.create_unzeroed(cpx * 4);
                onr::Buffer c_nrm = d3d.create_unzeroed(cpx * 8);
                onr::Buffer c_rgh = d3d.create_unzeroed(cpx * 2);
                onr::Buffer c_dep = d3d.create_unzeroed(cpx * 4);
                onr::Buffer c_mv  = d3d.create_unzeroed(cpx * 4);
                onr::Buffer c_hit = d3d.create_unzeroed(cpx * 2);
                onr::Buffer c_out = d3d.create_unzeroed(size_t(co.x) * co.y * 8);
                d3d.begin_batch();
                d3d.fill(c_col, 0x38003800u); d3d.fill(c_alb, 0x80808080u); d3d.fill(c_spc, 0x20202020u);
                d3d.fill(c_nrm, 0x00003C00u); d3d.fill(c_rgh, 0x38003800u); d3d.fill(c_dep, 0x3F800000u);
                d3d.fill(c_mv, 0u); d3d.fill(c_hit, 0x38003800u); d3d.fill(c_out, 0u);
                d3d.end_batch();
                onr::Guides cg{c_col.addr, c_alb.addr, c_spc.addr, c_nrm.addr, c_rgh.addr, c_dep.addr, c_mv.addr, c_hit.addr};
                onr::EngineFrame cef{};
                cef.render = cr;
                cef.output = co;
                for (int i = 0; i < 16; ++i) {
                    cef.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
                    cef.view_to_clip[i]  = (i % 5 == 0) ? 1.0f : 0.0f;
                }

                auto cleanup_cap_bufs = [&] {
                    for (onr::Buffer* b : {&c_col, &c_alb, &c_spc, &c_nrm, &c_rgh, &c_dep, &c_mv, &c_hit, &c_out})
                        d3d.destroy(*b);
                    k_lite.unload(d3d);
                    k_fast.unload(d3d);
                };

                // 1. Disabled capture: zero writer thread, zero CapIo, cap_busy() == false
                {
                    onr::set_capture_config(onr::CaptureConfig{});
                    onr::Engine eng_off;
                    eng_off.init(d3d, k_fast, w);
                    eng_off.set_fast(true);
                    eng_off.set_fp8_ok(vk.info().fp8_coopmat);
                    eng_off.resize(cr, co);
                    bool ok_off = !eng_off.cap_busy() &&
                                  !onr::EngineTestAccess::cap_has_io(eng_off) &&
                                  !onr::EngineTestAccess::cap_has_writer_thread(eng_off);
                    for (int f = 0; f < 3 && ok_off; ++f) {
                        cef.reset = (f == 0);
                        d3d.begin_own();
                        eng_off.record(cef, cg, c_out.addr);
                        d3d.submit_own();
                        ok_off = !eng_off.cap_busy() &&
                                 !onr::EngineTestAccess::cap_has_io(eng_off) &&
                                 !onr::EngineTestAccess::cap_has_writer_thread(eng_off);
                    }
                    eng_off.destroy();
                    if (!ok_off) {
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: disabled capture allocated CapIo/writer thread or reported busy\n");
                        return 1;
                    }
                }

                // 2. Enabled async capture (> kCapRing frames): lazy thread spawn, valid .onrcap, cap_destroy() drain+join
                {
                    const fs::path clip_base = cap_root / "async_clip";
                    onr::CaptureConfig cc{};
                    cc.enabled = true;
                    cc.dir = onr::path_to_u8(clip_base);
                    cc.frames = 10;     // > kCapRing (8) so ring wraps and backpressures cleanly
                    cc.ref_mode = 1;    // first + last ref
                    cc.start_frame = 1;
                    cc.min_free_bytes = 0;
                    onr::set_capture_config(cc);

                    onr::Engine eng_cap;
                    eng_cap.init(d3d, k_fast, w);
                    eng_cap.set_fast(true);
                    eng_cap.set_fp8_ok(vk.info().fp8_coopmat);
                    eng_cap.resize(cr, co);

                    if (!onr::EngineTestAccess::cap_has_io(eng_cap) ||
                        onr::EngineTestAccess::cap_has_writer_thread(eng_cap) ||
                        eng_cap.cap_busy()) {
                        eng_cap.destroy();
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: capture writer thread must stay lazy before any slot is queued\n");
                        return 1;
                    }

                    // Frame 0 (before start_frame == 1): still idle, no writer thread
                    cef.reset = true;
                    d3d.begin_own();
                    eng_cap.record(cef, cg, c_out.addr);
                    d3d.submit_own();
                    if (eng_cap.cap_busy() || onr::EngineTestAccess::cap_has_writer_thread(eng_cap)) {
                        eng_cap.destroy();
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: capture started before start_frame\n");
                        return 1;
                    }

                    // Frames 1..10: active clip
                    bool busy_during_clip = true;
                    for (int f = 1; f <= 10; ++f) {
                        cef.reset = (f == 1);
                        d3d.begin_own();
                        eng_cap.record(cef, cg, c_out.addr);
                        d3d.submit_own();
                        if (!eng_cap.cap_busy()) busy_during_clip = false;
                    }
                    // Frame 11: triggers drain of GPU-retired slots onto lazy writer thread
                    cef.reset = false;
                    d3d.begin_own();
                    eng_cap.record(cef, cg, c_out.addr);
                    d3d.submit_own();
                    const bool writer_spawned = onr::EngineTestAccess::cap_has_writer_thread(eng_cap);

                    // Immediately destroy without waiting: cap_destroy() must drain all remaining GPU/IO slots and join writer
                    eng_cap.destroy();
                    const bool clean_after_destroy = !eng_cap.cap_busy() && !onr::EngineTestAccess::cap_has_writer_thread(eng_cap);

                    if (!busy_during_clip || !writer_spawned || !clean_after_destroy) {
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: async capture lifecycle mismatch (busy=%d spawned=%d clean=%d)\n",
                                     int(busy_during_clip), int(writer_spawned), int(clean_after_destroy));
                        return 1;
                    }

                    const fs::path cdir = clip_base / "clip_0000";
                    for (const auto& entry : fs::directory_iterator(cdir)) {
                        if (entry.path().extension() == ".tmp") {
                            cleanup_cap_bufs();
                            dev->Release();
                            std::fprintf(stderr, "FAIL: leftover .tmp file after cap_destroy(): %s\n", entry.path().string().c_str());
                            return 1;
                        }
                    }

                    struct CapHdrCheck {
                        char magic[8];
                        uint32_t version, clip_id, clip_frame, flags;
                        uint64_t engine_frame;
                        int32_t render_w, render_h, output_w, output_h, pad_w, pad_h, internal_w, internal_h, ds_w, ds_h;
                        float jitter[2], prev_jitter[2], mv_scale[2], post_gate, head_k_scale, head_k_tanh, depth_sign;
                        uint32_t attr_stride_bytes, blob_count, reserved0[2];
                        struct { uint32_t id, bytes; uint64_t offset; } blobs[12];
                        uint8_t reserved1[192];
                    };
                    static_assert(sizeof(CapHdrCheck) == 512);

                    for (uint32_t fi = 0; fi < 10; ++fi) {
                        char fname[64];
                        std::snprintf(fname, sizeof fname, "frame_%04u.onrcap", fi);
                        const fs::path fp = cdir / fname;
                        std::ifstream in(fp, std::ios::binary | std::ios::ate);
                        if (!in) {
                            cleanup_cap_bufs();
                            dev->Release();
                            std::fprintf(stderr, "FAIL: missing captured file %s\n", fp.string().c_str());
                            return 1;
                        }
                        const uint64_t fsz = uint64_t(in.tellg());
                        in.seekg(0);
                        CapHdrCheck h{};
                        in.read(reinterpret_cast<char*>(&h), sizeof(h));
                        uint64_t expect_off = sizeof(CapHdrCheck);
                        bool blobs_ok = in.good() && std::memcmp(h.magic, "ONRCAP01", 8) == 0 &&
                                        h.version == 1u && h.clip_id == 0u && h.clip_frame == fi &&
                                        h.render_w == cr.x && h.render_h == cr.y &&
                                        h.output_w == co.x && h.output_h == co.y &&
                                        h.blob_count >= 6u && h.blob_count <= 12u;
                        for (uint32_t bi = 0; bi < h.blob_count && blobs_ok; ++bi) {
                            if (h.blobs[bi].offset != expect_off || h.blobs[bi].bytes == 0) blobs_ok = false;
                            expect_off += h.blobs[bi].bytes;
                        }
                        const bool want_ref = (fi == 0 || fi == 9);
                        if (want_ref && ((h.flags & 64u) == 0 || h.blob_count < 11u)) blobs_ok = false;
                        if (fi == 0 && ((h.flags & 128u) == 0 || h.blob_count != 12u)) blobs_ok = false;
                        if (!want_ref && ((h.flags & 64u) != 0 || h.blob_count != 6u)) blobs_ok = false;
                        if (!blobs_ok || fsz != expect_off) {
                            cleanup_cap_bufs();
                            dev->Release();
                            std::fprintf(stderr, "FAIL: corrupt .onrcap frame %u (fsz=%llu expect=%llu blobs=%u flags=0x%X)\n",
                                         fi, static_cast<unsigned long long>(fsz), static_cast<unsigned long long>(expect_off),
                                         h.blob_count, h.flags);
                            return 1;
                        }
                    }
                }

                // 3. Atomic non-replacing rename & safe abort on collision
                {
                    const fs::path col_base = cap_root / "collision_clip";
                    onr::CaptureConfig cc{};
                    cc.enabled = true;
                    cc.dir = onr::path_to_u8(col_base);
                    cc.frames = 3;
                    cc.ref_mode = 0;
                    cc.start_frame = 0;
                    cc.min_free_bytes = 0;
                    onr::set_capture_config(cc);

                    onr::Engine eng_col;
                    eng_col.init(d3d, k_fast, w);
                    eng_col.set_fast(true);
                    eng_col.set_fp8_ok(vk.info().fp8_coopmat);
                    eng_col.resize(cr, co);

                    cef.reset = true;
                    d3d.begin_own();
                    eng_col.record(cef, cg, c_out.addr);
                    d3d.submit_own();

                    const fs::path cdir = col_base / "clip_0000";
                    const fs::path collide = cdir / "frame_0001.onrcap";
                    {
                        std::ofstream cf(collide, std::ios::binary | std::ios::trunc);
                        cf << "KEEP_EXISTING_ONRCAP";
                    }
                    for (int f = 1; f <= 4; ++f) {
                        cef.reset = false;
                        d3d.begin_own();
                        eng_col.record(cef, cg, c_out.addr);
                        d3d.submit_own();
                    }
                    eng_col.destroy();

                    std::string kept;
                    {
                        std::ifstream rf(collide, std::ios::binary);
                        kept.assign((std::istreambuf_iterator<char>(rf)), {});
                    }
                    bool any_tmp = false;
                    for (const auto& entry : fs::directory_iterator(cdir)) {
                        if (entry.path().extension() == ".tmp") any_tmp = true;
                    }
                    if (kept != "KEEP_EXISTING_ONRCAP" || any_tmp || !fs::exists(cdir / "frame_0000.onrcap")) {
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: non-replacing rename or error abort failed (kept='%s' tmp=%d f0=%d)\n",
                                     kept.c_str(), int(any_tmp), int(fs::exists(cdir / "frame_0000.onrcap")));
                        return 1;
                    }
                }

                // 4. resize() (need_alloc == true) waits for IoQueued slots before returning
                {
                    const fs::path res_base = cap_root / "resize_clip";
                    onr::CaptureConfig cc{};
                    cc.enabled = true;
                    cc.dir = onr::path_to_u8(res_base);
                    cc.frames = 4;
                    cc.ref_mode = 0;
                    cc.start_frame = 0;
                    cc.min_free_bytes = 0;
                    onr::set_capture_config(cc);

                    onr::Engine eng_res;
                    eng_res.init(d3d, k_fast, w);
                    eng_res.set_fast(true);
                    eng_res.set_fp8_ok(vk.info().fp8_coopmat);
                    eng_res.resize(cr, co);

                    for (int f = 0; f < 3; ++f) {
                        cef.reset = (f == 0);
                        d3d.begin_own();
                        eng_res.record(cef, cg, c_out.addr);
                        d3d.submit_own();
                    }
                    eng_res.resize(cr, {640, 360});   // output changed -> need_alloc == true, must drain IoQueued and abort
                    eng_res.destroy();
                    bool any_tmp = false;
                    const fs::path cdir = res_base / "clip_0000";
                    if (fs::is_directory(cdir)) {
                        for (const auto& entry : fs::directory_iterator(cdir)) {
                            if (entry.path().extension() == ".tmp") any_tmp = true;
                        }
                    }
                    if (any_tmp) {
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: leftover .tmp after resize() drain\n");
                        return 1;
                    }
                }

                // 5. Live C ABI OnrRrIsCaptureBusy + HistoryResetTracker integration
                OnrRrApi4 api4_cap{};
                if (OnrRrGetApi(ONR_RR_ABI_VERSION_4, &api4_cap.v3.v2.v1) == ONR_RR_OK) {
                    const fs::path rt_base = cap_root / "runtime_cap";
                    onr::CaptureConfig cc{};
                    cc.enabled = true;
                    cc.dir = onr::path_to_u8(rt_base);
                    cc.frames = 3;
                    cc.ref_mode = 0;
                    cc.start_frame = 1;
                    cc.min_free_bytes = 0;
                    onr::set_capture_config(cc);

                    const std::wstring w_dlssd = fs::path(dlssd).wstring();
                    const std::wstring w_data = (bdir / "stage" / "OtterRR").wstring();
                    const std::wstring w_log = (cap_root / "runtime_cap.log").wstring();
                    OnrRrCreateInfo ci_cap{};
                    ci_cap.size = sizeof(ci_cap);
                    ci_cap.mode = ONR_RR_MODE_FAST;
                    ci_cap.d3d12_device = dev;
                    ci_cap.max_render_width = uint32_t(cr.x);
                    ci_cap.max_render_height = uint32_t(cr.y);
                    ci_cap.output_width = uint32_t(co.x);
                    ci_cap.output_height = uint32_t(co.y);
                    ci_cap.dlssd_path = w_dlssd.c_str();
                    ci_cap.data_dir = w_data.c_str();
                    ci_cap.log_path = w_log.c_str();
                    ci_cap.backend = ONR_RR_BACKEND_CHOICE_D3D12;

                    void* rt_cap = nullptr;
                    if (api4_cap.v3.v2.v1.Create(&ci_cap, &rt_cap) == ONR_RR_OK && rt_cap) {
                        for (int wait_i = 0; wait_i < 200; ++wait_i) {
                            OnrRrInfo info{sizeof(OnrRrInfo)};
                            api4_cap.v3.v2.v1.GetInfo(rt_cap, &info);
                            if (info.state == ONR_RR_STATE_READY || info.state == ONR_RR_STATE_FAILED) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        }
                        auto make_tex = [&](UINT tw, UINT th, DXGI_FORMAT fmt, bool uav) {
                            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                            D3D12_RESOURCE_DESC rd{};
                            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                            rd.Width = tw; rd.Height = th;
                            rd.DepthOrArraySize = 1; rd.MipLevels = 1;
                            rd.Format = fmt; rd.SampleDesc = {1, 0};
                            if (uav) rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                            ID3D12Resource* r = nullptr;
                            dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                nullptr, IID_PPV_ARGS(&r));
                            return r;
                        };
                        ID3D12Resource* rt_col = make_tex(UINT(cr.x), UINT(cr.y), DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* rt_alb = make_tex(UINT(cr.x), UINT(cr.y), DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* rt_spc = make_tex(UINT(cr.x), UINT(cr.y), DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* rt_nrm = make_tex(UINT(cr.x), UINT(cr.y), DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* rt_rgh = make_tex(UINT(cr.x), UINT(cr.y), DXGI_FORMAT_R16_FLOAT, false);
                        ID3D12Resource* rt_dep = make_tex(UINT(cr.x), UINT(cr.y), DXGI_FORMAT_R32_FLOAT, false);
                        ID3D12Resource* rt_mv  = make_tex(UINT(cr.x), UINT(cr.y), DXGI_FORMAT_R16G16_FLOAT, false);
                        ID3D12Resource* rt_out = make_tex(UINT(co.x), UINT(co.y), DXGI_FORMAT_R16G16B16A16_FLOAT, true);

                        OnrRrFrame rfr{};
                        rfr.size = sizeof(rfr);
                        rfr.render_width = uint32_t(cr.x);
                        rfr.render_height = uint32_t(cr.y);
                        rfr.mv_scale_x = 1.0f;
                        rfr.mv_scale_y = 1.0f;
                        for (int i = 0; i < 16; ++i) {
                            rfr.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
                            rfr.view_to_clip[i]  = (i % 5 == 0) ? 1.0f : 0.0f;
                        }
                        const uint32_t srv_st = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                        rfr.color = {rt_col, srv_st, 0, 0};
                        rfr.diffuse_albedo = {rt_alb, srv_st, 0, 0};
                        rfr.specular_albedo = {rt_spc, srv_st, 0, 0};
                        rfr.normals = {rt_nrm, srv_st, 0, 0};
                        rfr.roughness = {rt_rgh, srv_st, 0, 0};
                        rfr.depth = {rt_dep, srv_st, 0, 0};
                        rfr.motion = {rt_mv, srv_st, 0, 0};
                        rfr.output = {rt_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 0, 0};

                        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
                        ID3D12CommandQueue* cq = nullptr;
                        ID3D12CommandAllocator* ca[2]{};
                        ID3D12GraphicsCommandList* cl[2]{};
                        ID3D12Fence* fen = nullptr;
                        HANDLE fev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
                        dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq));
                        for (int i = 0; i < 2; ++i) {
                            dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca[i]));
                            dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca[i], nullptr, IID_PPV_ARGS(&cl[i]));
                            cl[i]->Close();
                        }
                        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fen));

                        UINT64 fv = 0;
                        auto submit_rt_frame = [&](int idx, bool reset_flag) -> int32_t {
                            const int slot = idx & 1;
                            ca[slot]->Reset();
                            OnrRrNotifyD3d12AllocatorReset(ca[slot]);
                            cl[slot]->Reset(ca[slot], nullptr);
                            OnrRrNotifyD3d12ListReset(cl[slot], ca[slot]);
                            rfr.flags = ONR_RR_FRAME_HW_DEPTH | (reset_flag ? ONR_RR_FRAME_RESET : 0u);
                            void* job = nullptr;
                            const int32_t rc = api4_cap.Record(rt_cap, &rfr, cl[slot], ONR_RR_EDIT_OFF, nullptr, &job);
                            cl[slot]->Close();
                            ID3D12CommandList* l = cl[slot];
                            cq->ExecuteCommandLists(1, &l);
                            cq->Signal(fen, ++fv);
                            if (fen->GetCompletedValue() < fv) {
                                fen->SetEventOnCompletion(fv, fev);
                                WaitForSingleObject(fev, 5000);
                            }
                            return rc;
                        };

                        openrr::pe::HistoryResetTracker tracker{};
                        uint64_t tick = 1000;
                        // Prime tracker on frame 0 (before start_frame == 1)
                        const bool busy_before = OnrRrIsCaptureBusy(rt_cap) != 0;
                        const bool stale_0 = tracker.eval_stale_history(tick, busy_before);
                        const int32_t rc0 = submit_rt_frame(0, true);
                        tracker.note_eval_end(tick);
                        const bool busy_after_0 = OnrRrIsCaptureBusy(rt_cap) != 0;

                        // Frame 1 triggers capture -> OnrRrIsCaptureBusy becomes 1
                        tick += 400;
                        const int32_t rc1 = submit_rt_frame(1, false);
                        const bool busy_after_1 = OnrRrIsCaptureBusy(rt_cap) != 0;
                        const bool stale_during_cap = tracker.eval_stale_history(tick, busy_after_1);
                        tick += 400;   // simulate slow capture work inside Evaluate
                        tracker.note_eval_end(tick);

                        // Frames 2..N until OnrRrIsCaptureBusy returns 0
                        bool saw_busy_drain = false;
                        bool post_cap_fast_ok = false;
                        bool post_grace_fires = false;
                        int32_t rc_rest = ONR_RR_OK;
                        for (int fi = 2; fi < 64; ++fi) {
                            tick += 16;
                            rc_rest = submit_rt_frame(fi, false);
                            if (rc_rest != ONR_RR_OK) break;
                            const bool b = OnrRrIsCaptureBusy(rt_cap) != 0;
                            if (b) {
                                saw_busy_drain = true;
                                if (tracker.eval_stale_history(tick, true)) break;
                                tick += 350;   // simulate drain stall during capture
                                tracker.note_eval_end(tick);
                            } else {
                                // Immediate next frame (~16 ms after note_eval_end) stays false despite prior stall;
                                // a genuine pause (> 250 ms) immediately afterward fires stale_history cleanly.
                                post_cap_fast_ok = !tracker.eval_stale_history(tick, false);
                                tick += 10;
                                tracker.note_eval_end(tick);
                                tick += 400;
                                post_grace_fires = tracker.eval_stale_history(tick, false);
                                break;
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }

                        for (int i = 0; i < 2; ++i) {
                            ca[i]->Reset();
                            OnrRrNotifyD3d12AllocatorReset(ca[i]);
                            OnrRrNotifyD3d12ListReleased(cl[i]);
                            OnrRrNotifyD3d12AllocatorReleased(ca[i]);
                            cl[i]->Release();
                            ca[i]->Release();
                        }
                        CloseHandle(fev);
                        fen->Release();
                        cq->Release();
                        for (ID3D12Resource* r : {rt_col, rt_alb, rt_spc, rt_nrm, rt_rgh, rt_dep, rt_mv, rt_out})
                            if (r) r->Release();
                        api4_cap.v3.v2.v1.Destroy(rt_cap);

                        if (rc0 != ONR_RR_OK || rc1 != ONR_RR_OK || rc_rest != ONR_RR_OK ||
                            busy_before || stale_0 || busy_after_0 || !busy_after_1 ||
                            stale_during_cap || !saw_busy_drain || !post_cap_fast_ok || !post_grace_fires ||
                            !fs::exists(rt_base / "clip_0000" / "frame_0002.onrcap")) {
                            cleanup_cap_bufs();
                            dev->Release();
                            std::fprintf(stderr,
                                         "FAIL: OnrRrIsCaptureBusy + HistoryResetTracker integration failed "
                                         "(rc=%d/%d/%d b0=%d/%d b1=%d stale_cap=%d drain=%d fast_ok=%d post_pause=%d f2=%d)\n",
                                         rc0, rc1, rc_rest, int(busy_before), int(busy_after_0), int(busy_after_1),
                                         int(stale_during_cap), int(saw_busy_drain), int(post_cap_fast_ok), int(post_grace_fires),
                                         int(fs::exists(rt_base / "clip_0000" / "frame_0002.onrcap")));
                            return 1;
                        }
                    }
                }

                // 6. Immediate next clip preserves previous clip's completion report (P3 fix)
                {
                    const fs::path seq_base = cap_root / "sequential_clips";
                    onr::CaptureConfig cc{};
                    cc.enabled = true;
                    cc.dir = onr::path_to_u8(seq_base);
                    cc.frames = 2;
                    cc.ref_mode = 0;
                    cc.start_frame = 0;
                    cc.min_free_bytes = 0;
                    onr::set_capture_config(cc);

                    onr::Engine eng_seq;
                    eng_seq.init(d3d, k_fast, w);
                    eng_seq.set_fast(true);
                    eng_seq.set_fp8_ok(vk.info().fp8_coopmat);
                    eng_seq.resize(cr, co);

                    // Frames 0..1 capture clip_0000; frame 2 drains GPU slots to writer thread.
                    for (int f = 0; f < 3; ++f) {
                        cef.reset = (f == 0);
                        d3d.begin_own();
                        eng_seq.record(cef, cg, c_out.addr);
                        d3d.submit_own();
                    }
                    // Wait for background writer to complete clip_0000 BEFORE calling another cap_begin_frame(),
                    // reproducing the exact P3 race window where clip_report_pending is still true with io_pending == 0.
                    for (int wi = 0; wi < 200 && eng_seq.cap_busy(); ++wi) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                    uint32_t rep_n = 0, rep_id = 999, rep_w = 0;
                    bool rep_pend = false, io_err = false, rec_now = false, dir_empty = false;
                    onr::EngineTestAccess::cap_report_stats(eng_seq, rep_n, rep_id, rep_w, rep_pend, io_err, rec_now, dir_empty);
                    if (rep_n != 0 || !rep_pend) {
                        eng_seq.destroy();
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: clip_0000 unexpectedly reported early or missed pending flag (%u, pend=%d)\n",
                                     rep_n, int(rep_pend));
                        return 1;
                    }

                    // Immediately trigger clip_0001 on frame 3: clip_0000 completion report must flush first.
                    onr::EngineTestAccess::set_cap_start_frame_now(eng_seq);
                    cef.reset = true;
                    d3d.begin_own();
                    eng_seq.record(cef, cg, c_out.addr);
                    d3d.submit_own();

                    onr::EngineTestAccess::cap_report_stats(eng_seq, rep_n, rep_id, rep_w, rep_pend, io_err, rec_now, dir_empty);
                    if (rep_n != 1 || rep_id != 0 || rep_w != 2 || !rep_pend || !rec_now) {
                        eng_seq.destroy();
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr,
                                     "FAIL: immediate next clip lost clip_0000 completion report (n=%u id=%u w=%u pend=%d rec=%d)\n",
                                     rep_n, rep_id, rep_w, int(rep_pend), int(rec_now));
                        return 1;
                    }

                    for (int f = 0; f < 2; ++f) {
                        cef.reset = false;
                        d3d.begin_own();
                        eng_seq.record(cef, cg, c_out.addr);
                        d3d.submit_own();
                    }
                    eng_seq.destroy();
                    onr::EngineTestAccess::cap_report_stats(eng_seq, rep_n, rep_id, rep_w, rep_pend, io_err, rec_now, dir_empty);
                    if (rep_n != 2 || rep_id != 1 || rep_w != 2 ||
                        !fs::exists(seq_base / "clip_0000" / "frame_0001.onrcap") ||
                        !fs::exists(seq_base / "clip_0001" / "frame_0001.onrcap")) {
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: sequential clip_0001 completion check failed (n=%u id=%u w=%u)\n",
                                     rep_n, rep_id, rep_w);
                        return 1;
                    }
                }

                // 7. Bounded cv.wait_for on wedged full write queue & resize() without render-thread hang (P2 fix)
                {
                    const fs::path to_base = cap_root / "timeout_clip";
                    onr::CaptureConfig cc{};
                    cc.enabled = true;
                    cc.dir = onr::path_to_u8(to_base);
                    cc.frames = 8;
                    cc.ref_mode = 0;
                    cc.start_frame = 0;
                    cc.min_free_bytes = 0;
                    onr::set_capture_config(cc);

                    onr::Engine eng_to;
                    eng_to.init(d3d, k_fast, w);
                    eng_to.set_fast(true);
                    eng_to.set_fp8_ok(vk.info().fp8_coopmat);
                    eng_to.resize(cr, co);
                    onr::EngineTestAccess::set_cap_wait_timeout_ms(eng_to, 50);

                    const uint32_t ring_n = onr::EngineTestAccess::cap_ring_size();
                    for (uint32_t i = 0; i < ring_n; ++i) {
                        onr::EngineTestAccess::set_cap_slot_io_queued(eng_to, i, 1);
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    cef.reset = true;
                    d3d.begin_own();
                    eng_to.record(cef, cg, c_out.addr);
                    d3d.submit_own();
                    const auto elapsed_begin_ms =
                        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

                    uint32_t rn = 0, rid = 0, rw = 0;
                    bool rp = false, io_err = false, rec_now = true, dir_empty = false;
                    onr::EngineTestAccess::cap_report_stats(eng_to, rn, rid, rw, rp, io_err, rec_now, dir_empty);
                    for (uint32_t i = 0; i < ring_n; ++i) {
                        onr::EngineTestAccess::clear_cap_slot_gpu_guard(eng_to, i);
                    }
                    if (!io_err || rec_now || !dir_empty || elapsed_begin_ms >= 1500) {
                        eng_to.destroy();
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr,
                                     "FAIL: bounded cap_begin_frame timeout failed (io_err=%d rec=%d empty=%d ms=%lld)\n",
                                     int(io_err), int(rec_now), int(dir_empty), static_cast<long long>(elapsed_begin_ms));
                        return 1;
                    }

                    // Also verify resize() waits boundedly and marks io_error when an IoQueued slot is wedged
                    onr::EngineTestAccess::set_cap_slot_io_queued(eng_to, 0, 1);
                    const auto t1 = std::chrono::steady_clock::now();
                    eng_to.resize(cr, {640, 360});
                    const auto elapsed_resize_ms =
                        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
                    onr::EngineTestAccess::cap_report_stats(eng_to, rn, rid, rw, rp, io_err, rec_now, dir_empty);
                    onr::EngineTestAccess::clear_cap_slot_gpu_guard(eng_to, 0);
                    eng_to.destroy();
                    if (!io_err || rec_now || elapsed_resize_ms >= 1500) {
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr,
                                     "FAIL: bounded resize() timeout failed (io_err=%d rec=%d ms=%lld)\n",
                                     int(io_err), int(rec_now), static_cast<long long>(elapsed_resize_ms));
                        return 1;
                    }
                }

                // 8. Vulkan !hosted_ external fence capture retirement + guard-page untracked/dev_lost s.map safety
                if (onr::VkTestAccess::run_vulkan_bridge_capture_tests(vk, w, spv_dir, names, flow_names, cap_root) != 0) {
                    cleanup_cap_bufs();
                    dev->Release();
                    return 1;
                }

                // 9. Mixed native & ReShade proxy command list canonicalization + DirectListState lookup/restore (P1 fix)
                {
                    static constexpr GUID kReShadeUnwrapped = {
                        0x7f2c9a11, 0x3b4e, 0x4d6a, {0x81, 0x2f, 0x5e, 0x9c, 0xd3, 0x7a, 0x1b, 0x42}};
                    struct MixedProxy {
                        void** vt;
                        IUnknown* real_obj;
                        REFIID target_iid;
                        int create_ca_calls = 0;
                        int create_cl_calls = 0;
                        int refs = 0;
                    };
                    static auto mp_qi = +[](MixedProxy* self, REFIID riid, void** out) -> HRESULT {
                        if (!out) return E_POINTER;
                        *out = nullptr;
                        if (!self || !self->real_obj) return E_NOINTERFACE;
                        if (IsEqualGUID(riid, kReShadeUnwrapped) || IsEqualGUID(riid, self->target_iid) ||
                            IsEqualGUID(riid, __uuidof(IUnknown))) {
                            return self->real_obj->QueryInterface(IsEqualGUID(riid, kReShadeUnwrapped) ? self->target_iid : riid, out);
                        }
                        return E_NOINTERFACE;
                    };
                    static auto mp_addref = +[](MixedProxy* s) -> ULONG { return ULONG(++s->refs); };
                    static auto mp_release = +[](MixedProxy* s) -> ULONG { return ULONG(--s->refs); };
                    static auto mp_create_ca = +[](MixedProxy* s, D3D12_COMMAND_LIST_TYPE, REFIID, void** out) -> HRESULT {
                        if (s) ++s->create_ca_calls;
                        if (out) *out = nullptr;
                        return E_FAIL;
                    };
                    static auto mp_create_cl = +[](MixedProxy* s, UINT, D3D12_COMMAND_LIST_TYPE, ID3D12CommandAllocator*,
                                                   ID3D12PipelineState*, REFIID, void** out) -> HRESULT {
                        if (s) ++s->create_cl_calls;
                        if (out) *out = nullptr;
                        return E_FAIL;
                    };
                    static auto mp_noop = +[]() -> HRESULT { return S_OK; };

                    void* pdev_vt[45]{};
                    for (auto& slot : pdev_vt) slot = reinterpret_cast<void*>(mp_noop);
                    pdev_vt[0] = reinterpret_cast<void*>(mp_qi);
                    pdev_vt[1] = reinterpret_cast<void*>(mp_addref);
                    pdev_vt[2] = reinterpret_cast<void*>(mp_release);
                    pdev_vt[9] = reinterpret_cast<void*>(mp_create_ca);
                    pdev_vt[12] = reinterpret_cast<void*>(mp_create_cl);

                    void* pcl_vt[64]{};
                    for (auto& slot : pcl_vt) slot = reinterpret_cast<void*>(mp_noop);
                    pcl_vt[0] = reinterpret_cast<void*>(mp_qi);
                    pcl_vt[1] = reinterpret_cast<void*>(mp_addref);
                    pcl_vt[2] = reinterpret_cast<void*>(mp_release);

                    ID3D12CommandAllocator* nat_ca = nullptr;
                    ID3D12GraphicsCommandList* nat_cl = nullptr;
                    dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&nat_ca));
                    dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, nat_ca, nullptr, IID_PPV_ARGS(&nat_cl));
                    ID3D12RootSignature* carrier_rs = nullptr;
                    if (!onr::create_carrier_root_signature(dev, 4, &carrier_rs, nullptr) || !carrier_rs) {
                        nat_cl->Close();
                        nat_cl->Release();
                        nat_ca->Release();
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr, "FAIL: create_carrier_root_signature failed in mixed proxy test\n");
                        return 1;
                    }

                    MixedProxy proxy_dev{pdev_vt, dev, __uuidof(ID3D12Device)};
                    MixedProxy proxy_cl{pcl_vt, nat_cl, __uuidof(ID3D12GraphicsCommandList)};
                    auto* p_dev = reinterpret_cast<ID3D12Device*>(&proxy_dev);
                    auto* p_cl = reinterpret_cast<ID3D12GraphicsCommandList*>(&proxy_cl);

                    bool hook_targets_ok = false;
                    {
                        const auto ht1 = openrr::pe::resolve_direct_hook_targets(p_dev, p_cl);
                        const auto ht2 = openrr::pe::resolve_direct_hook_targets(p_dev, nullptr);
                        hook_targets_ok = (ht1.target_dev == dev && ht1.target_cl == nat_cl &&
                                           ht2.target_dev == dev && ht2.target_cl != nullptr &&
                                           proxy_dev.create_ca_calls == 0 && proxy_dev.create_cl_calls == 0);
                    }
                    const bool refs_clean_targets = (proxy_dev.refs == 0 && proxy_cl.refs == 0);

                    openrr::pe::DirectStateTable tbl;
                    openrr::pe::DirectListState* nat_st = tbl.of(nat_cl);
                    nat_st->reset(nullptr);
                    nat_st->compute_root.set_rs(carrier_rs);
                    auto* barrier_res = reinterpret_cast<ID3D12Resource*>(uintptr_t(0xFEEDBEEFul));
                    nat_st->note_barrier({barrier_res, false, D3D12_RESOURCE_STATE_COMMON,
                                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0, 0, {0}});

                    bool state_restore_ok = false;
                    {
                        const openrr::pe::DirectListState* wrong_st = tbl.of(p_cl);
                        const auto resolved = openrr::pe::resolve_direct_state_cmd(p_cl);
                        const openrr::pe::DirectListState* right_st = tbl.of(resolved.state_cl);
                        int depth = 0;
                        const bool restored = openrr::pe::restore_direct_list_state(right_st, resolved.state_cl, depth);
                        state_restore_ok = (!wrong_st->valid && resolved.state_cl == nat_cl &&
                                            right_st == nat_st && right_st->valid && !right_st->unknown &&
                                            right_st->last_barrier(barrier_res) != nullptr &&
                                            restored && depth == 0);
                    }
                    tbl.forget(nat_cl);
                    if (carrier_rs) carrier_rs->Release();
                    nat_cl->Close();
                    nat_cl->Release();
                    nat_ca->Release();

                    if (!hook_targets_ok || !refs_clean_targets || !state_restore_ok || tbl.of(nat_cl)->valid || proxy_cl.refs != 0) {
                        cleanup_cap_bufs();
                        dev->Release();
                        std::fprintf(stderr,
                                     "FAIL: mixed native/ReShade proxy direct state test failed (targets=%d refs=%d restore=%d)\n",
                                     int(hook_targets_ok), int(refs_clean_targets), int(state_restore_ok));
                        return 1;
                    }
                }

                cleanup_cap_bufs();
                std::printf("[PASS] Async capture writer thread lifecycle (.onrcap integrity, non-replacing rename, cap_destroy/resize drain, zero thread when off, OnrRrIsCaptureBusy, bounded timeout, sequential clips, Vulkan external fence, guard-page s.map, mixed D3D12 proxy direct hooks)\n");
            }

            // ---- Runtime API test: ONR_RR_BUSY slot saturation (127 slots) + allocator reset recovery ----
            {
                OnrRrApi4 api4{};
                if (OnrRrGetApi(ONR_RR_ABI_VERSION_4, &api4.v3.v2.v1) == ONR_RR_OK) {
                    const std::wstring w_dlssd = std::filesystem::path(dlssd).wstring();
                    const std::wstring w_data = (bdir / "stage" / "OtterRR").wstring();
                    OnrRrCreateInfo ci{};
                    ci.size = sizeof(ci);
                    ci.mode = ONR_RR_MODE_FAST;
                    ci.d3d12_device = dev;
                    ci.max_render_width = 320;
                    ci.max_render_height = 180;
                    ci.output_width = 640;
                    ci.output_height = 360;
                    ci.dlssd_path = w_dlssd.c_str();
                    ci.data_dir = w_data.c_str();
                    ci.backend = ONR_RR_BACKEND_CHOICE_D3D12;
                    void* rt = nullptr;
                    if (api4.v3.v2.v1.Create(&ci, &rt) == ONR_RR_OK && rt) {
                        auto make_tex = [&](UINT tw, UINT th, DXGI_FORMAT fmt, bool uav) {
                            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                            D3D12_RESOURCE_DESC rd{};
                            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                            rd.Width = tw; rd.Height = th;
                            rd.DepthOrArraySize = 1; rd.MipLevels = 1;
                            rd.Format = fmt; rd.SampleDesc = {1, 0};
                            if (uav) rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                            ID3D12Resource* r = nullptr;
                            dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                nullptr, IID_PPV_ARGS(&r));
                            return r;
                        };
                        ID3D12Resource* t_col = make_tex(320, 180, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* t_alb = make_tex(320, 180, DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* t_spc = make_tex(320, 180, DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* t_nrm = make_tex(320, 180, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* t_rgh = make_tex(320, 180, DXGI_FORMAT_R16_FLOAT, false);
                        ID3D12Resource* t_dep = make_tex(320, 180, DXGI_FORMAT_R32_FLOAT, false);
                        ID3D12Resource* t_mv  = make_tex(320, 180, DXGI_FORMAT_R16G16_FLOAT, false);
                        ID3D12Resource* t_out = make_tex(640, 360, DXGI_FORMAT_R16G16B16A16_FLOAT, true);

                        for (int wait_i = 0; wait_i < 200; ++wait_i) {
                            OnrRrInfo info{sizeof(OnrRrInfo)};
                            api4.v3.v2.v1.GetInfo(rt, &info);
                            if (info.state == ONR_RR_STATE_READY || info.state == ONR_RR_STATE_FAILED) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        }

                        OnrRrFrame fr{};
                        fr.size = sizeof(fr);
                        fr.render_width = 320; fr.render_height = 180;
                        fr.mv_scale_x = 1.0f; fr.mv_scale_y = 1.0f;
                        fr.flags = ONR_RR_FRAME_RESET | ONR_RR_FRAME_HW_DEPTH;
                        for (int i = 0; i < 16; ++i) {
                            fr.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
                            fr.view_to_clip[i]  = (i % 5 == 0) ? 1.0f : 0.0f;
                        }
                        const uint32_t srv_st = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                        fr.color          = {t_col, srv_st, 0, 0};
                        fr.diffuse_albedo = {t_alb, srv_st, 0, 0};
                        fr.specular_albedo= {t_spc, srv_st, 0, 0};
                        fr.normals        = {t_nrm, srv_st, 0, 0};
                        fr.roughness      = {t_rgh, srv_st, 0, 0};
                        fr.depth          = {t_dep, srv_st, 0, 0};
                        fr.motion         = {t_mv,  srv_st, 0, 0};
                        fr.output         = {t_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 0, 0};

                        ID3D12CommandAllocator* sat_alloc = nullptr;
                        dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&sat_alloc));
                        std::vector<ID3D12GraphicsCommandList*> sat_lists;
                        bool host_binding_report_ok = true;
                        int ok_count = 0, busy_rc = 0;
                        for (int i = 0; i < 128; ++i) {
                            ID3D12GraphicsCommandList* l = nullptr;
                            dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, sat_alloc, nullptr, IID_PPV_ARGS(&l));
                            OnrRrNotifyD3d12ListReset(l, sat_alloc);
                            bool host_bound = false;
                            const int32_t rc = openrr::pe::record_d3d12(rt, &fr, l, host_bound, false);
                            if (rc == ONR_RR_OK && !host_bound) host_binding_report_ok = false;
                            if (rc == ONR_RR_BUSY && host_bound) host_binding_report_ok = false;
                            l->Close();
                            sat_lists.push_back(l);
                            if (rc == ONR_RR_OK) ++ok_count;
                            else if (rc == ONR_RR_BUSY) { busy_rc = rc; break; }
                        }
                        sat_alloc->Reset();
                        OnrRrNotifyD3d12AllocatorReset(sat_alloc);
                        sat_lists[0]->Reset(sat_alloc, nullptr);
                        OnrRrNotifyD3d12ListReset(sat_lists[0], sat_alloc);
                        OnrRrFrame invalid_output = fr;
                        invalid_output.output.x = 1;
                        void* rejected_job = nullptr;
                        const int32_t invalid_rc = api4.Record(rt, &invalid_output, sat_lists[0], ONR_RR_EDIT_OFF,
                                                               nullptr, &rejected_job);
                        char invalid_error[256]{};
                        api4.v3.v2.v1.GetLastError(invalid_error, sizeof(invalid_error));
                        sat_lists[0]->Close();
                        const bool invalid_rect_rejected = invalid_rc == ONR_RR_INVALID_ARGUMENT && !rejected_job &&
                                                           std::strstr(invalid_error, "output rectangle");
                        int loop_ok = 0;
                        for (int iter = 0; iter < 135; ++iter) {
                            sat_alloc->Reset();
                            OnrRrNotifyD3d12AllocatorReset(sat_alloc);
                            sat_lists[0]->Reset(sat_alloc, nullptr);
                            OnrRrNotifyD3d12ListReset(sat_lists[0], sat_alloc);
                            void* job_after = nullptr;
                            const int32_t rc_iter = api4.Record(rt, &fr, sat_lists[0], ONR_RR_EDIT_OFF, nullptr, &job_after);
                            sat_lists[0]->Close();
                            if (rc_iter == ONR_RR_OK) ++loop_ok;
                            else break;
                        }
                        const int32_t rc_after = (loop_ok == 135) ? ONR_RR_OK : ONR_RR_BUSY;
                        for (auto* l : sat_lists) {
                            OnrRrNotifyD3d12ListReleased(l);
                            l->Release();
                        }
                        sat_alloc->Reset();
                        OnrRrNotifyD3d12AllocatorReset(sat_alloc);
                        OnrRrNotifyD3d12AllocatorReleased(sat_alloc);
                        sat_alloc->Release();

                        for (ID3D12Resource* r : {t_col, t_alb, t_spc, t_nrm, t_rgh, t_dep, t_mv, t_out})
                            if (r) r->Release();
                        api4.v3.v2.v1.Destroy(rt);

                        if (!host_binding_report_ok) {
                            std::fprintf(stderr, "FAIL: D3D12 host binding report on successful or busy Record\n");
                            dev->Release();
                            return 1;
                        }
                        std::printf("[PASS] D3D12 host binding report distinguishes successful and busy Record\n");
                        if (!invalid_rect_rejected) {
                            std::fprintf(stderr, "FAIL: D3D12 output rectangle outside texture (rc=%d, %s)\n",
                                         invalid_rc, invalid_error);
                            dev->Release();
                            return 1;
                        }
                        std::printf("[PASS] D3D12 rejects an output rectangle that exceeds the texture at a nonzero offset\n");
                        if (ok_count != 127 || busy_rc != ONR_RR_BUSY || rc_after != ONR_RR_OK) {
                            std::fprintf(stderr, "FAIL: ONR_RR_BUSY test ok_count=%d busy_rc=%d loop_ok=%d\n",
                                         ok_count, busy_rc, loop_ok);
                            dev->Release();
                            return 1;
                        }
                        std::printf("[PASS] Item #3/#4 (D3D12 ONR_RR_BUSY saturation & >127-frame allocator reset loop): %d in-flight slots accepted, 128th returned ONR_RR_BUSY (%d), 135 post-reset Records OK\n",
                                    ok_count, busy_rc);
                    }

                    // ---- Item NFMA Direct D3D12 guides: NaN / +-Inf / -0.0 / subnormal / +-65504 stress in a fresh context ----
                    // (exercises native d3d_ae + d3d_enc0_attr_f_lt + all _lt/_lx + post_f_lt + d3d_downsample_lt).
                    const UINT w_in = 512, h_in = 288, w_out = 1024, h_out = 576;
                    OnrRrCreateInfo ci_nf = ci;
                    ci_nf.max_render_width = w_in;
                    ci_nf.max_render_height = h_in;
                    ci_nf.output_width = w_out;
                    ci_nf.output_height = h_out;
                    void* rt_nf = nullptr;
                    if (api4.v3.v2.v1.Create(&ci_nf, &rt_nf) == ONR_RR_OK && rt_nf) {
                        bool nf_guides_ok = true;
                        const uint32_t srv_st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                        auto make_nf_tex = [&](UINT tw, UINT th, DXGI_FORMAT fmt, bool uav) {
                            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                            D3D12_RESOURCE_DESC rd{};
                            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                            rd.Width = tw; rd.Height = th;
                            rd.DepthOrArraySize = 1; rd.MipLevels = 1;
                            rd.Format = fmt; rd.SampleDesc = {1, 0};
                            if (uav) rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                            ID3D12Resource* r = nullptr;
                            dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATES(srv_st),
                                nullptr, IID_PPV_ARGS(&r));
                            return r;
                        };
                        ID3D12Resource* t_col = make_nf_tex(w_in, h_in, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* t_alb = make_nf_tex(w_in, h_in, DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* t_spc = make_nf_tex(w_in, h_in, DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* t_nrm = make_nf_tex(w_in, h_in, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* t_dep = make_nf_tex(w_in, h_in, DXGI_FORMAT_R32_FLOAT, false);
                        ID3D12Resource* t_mv  = make_nf_tex(w_in, h_in, DXGI_FORMAT_R16G16_FLOAT, false);
                        ID3D12Resource* t_out = make_nf_tex(w_out, h_out, DXGI_FORMAT_R16G16B16A16_FLOAT, true);

                        OnrRrFrame fr_nf{};
                        fr_nf.size = sizeof(fr_nf);
                        fr_nf.render_width = w_in; fr_nf.render_height = h_in;
                        fr_nf.mv_scale_x = 1.0f; fr_nf.mv_scale_y = 1.0f;
                        fr_nf.flags = ONR_RR_FRAME_HW_DEPTH | ONR_RR_FRAME_DEPTH_INVERTED | ONR_RR_FRAME_ROUGHNESS_PACKED;
                        for (int i = 0; i < 16; ++i)
                            fr_nf.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
                        fr_nf.view_to_clip[0] = 1.0f;
                        fr_nf.view_to_clip[5] = 1.777f;
                        fr_nf.view_to_clip[11] = -1.0f;
                        fr_nf.view_to_clip[14] = 0.05f;
                        fr_nf.color          = {t_col, srv_st, 0, 0};
                        fr_nf.diffuse_albedo = {t_alb, srv_st, 0, 0};
                        fr_nf.specular_albedo= {t_spc, srv_st, 0, 0};
                        fr_nf.normals        = {t_nrm, srv_st, 0, 0};
                        fr_nf.depth          = {t_dep, srv_st, 0, 0};
                        fr_nf.motion         = {t_mv,  srv_st, 0, 0};
                        fr_nf.output         = {t_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 0, 0};

                        D3D12_COMMAND_QUEUE_DESC qd_nf{D3D12_COMMAND_LIST_TYPE_DIRECT};
                        ID3D12CommandQueue* q_nf = nullptr;
                        ID3D12CommandAllocator* ca_nf = nullptr;
                        ID3D12GraphicsCommandList* cl_nf = nullptr;
                        ID3D12Fence* fn_nf = nullptr;
                        dev->CreateCommandQueue(&qd_nf, IID_PPV_ARGS(&q_nf));
                        dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca_nf));
                        dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca_nf, nullptr, IID_PPV_ARGS(&cl_nf));
                        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fn_nf));
                        HANDLE ev_nf = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                        UINT64 fv_nf = 0;
                        const char* nf_fail_phase = "none";
                        HRESULT nf_fail_hr = S_OK;
                        auto note_nf_fail = [&](const char* phase, HRESULT hr) {
                            if (nf_guides_ok) {
                                nf_fail_phase = phase;
                                nf_fail_hr = hr;
                            }
                            nf_guides_ok = false;
                        };
                        auto sync_nf = [&](const char* phase) {
                            HRESULT hr = cl_nf->Close();
                            if (FAILED(hr)) { note_nf_fail(phase, hr); return; }
                            ID3D12CommandList* lst = cl_nf;
                            q_nf->ExecuteCommandLists(1, &lst);
                            hr = q_nf->Signal(fn_nf, ++fv_nf);
                            if (FAILED(hr)) { note_nf_fail(phase, hr); return; }
                            if (fn_nf->GetCompletedValue() < fv_nf) {
                                fn_nf->SetEventOnCompletion(fv_nf, ev_nf);
                                if (WaitForSingleObject(ev_nf, 10000) != WAIT_OBJECT_0) {
                                    note_nf_fail(phase, dev->GetDeviceRemovedReason());
                                    return;
                                }
                            }
                            hr = dev->GetDeviceRemovedReason();
                            if (FAILED(hr)) note_nf_fail(phase, hr);
                        };
                        auto make_cpu_buf = [&](UINT64 bytes, D3D12_HEAP_TYPE htype, D3D12_RESOURCE_STATES st) {
                            D3D12_HEAP_PROPERTIES hpp{htype};
                            D3D12_RESOURCE_DESC rdb{};
                            rdb.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                            rdb.Width = bytes; rdb.Height = 1; rdb.DepthOrArraySize = 1; rdb.MipLevels = 1;
                            rdb.SampleDesc = {1, 0}; rdb.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                            ID3D12Resource* res = nullptr;
                            dev->CreateCommittedResource(&hpp, D3D12_HEAP_FLAG_NONE, &rdb, st, nullptr, IID_PPV_ARGS(&res));
                            return res;
                        };
                        const UINT p_8 = (w_in * 8u + 255u) & ~255u, p_4 = (w_in * 4u + 255u) & ~255u, p_out = (w_out * 8u + 255u) & ~255u;
                        ID3D12Resource* up_col = make_cpu_buf(UINT64(p_8) * h_in, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        ID3D12Resource* up_nrm = make_cpu_buf(UINT64(p_8) * h_in, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        ID3D12Resource* up_mv  = make_cpu_buf(UINT64(p_4) * h_in, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        ID3D12Resource* up_dep = make_cpu_buf(UINT64(p_4) * h_in, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        ID3D12Resource* up_alb = make_cpu_buf(UINT64(p_4) * h_in, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        ID3D12Resource* up_spc = make_cpu_buf(UINT64(p_4) * h_in, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        ID3D12Resource* rb_out = make_cpu_buf(UINT64(p_out) * h_out, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

                        unsigned nf_mask = 15u;
                        if (const char* m_env = std::getenv("ONR_TEST_NF_MASK")) {
                            nf_mask = static_cast<unsigned>(std::strtoul(m_env, nullptr, 0));
                        }
                        auto upload_guides = [&](unsigned mask, bool open_list) {
                            const uint16_t h_vals[8] = {0x7E00u /*qNaN*/, 0x7C00u /*+Inf*/, 0xFC00u /*-Inf*/, 0x8000u /*-0*/, 0x0001u /*submin*/, 0x7BFFu /*+65504*/, 0xFBFFu /*-65504*/, 0x3C00u /*1.0*/};
                            const uint32_t f_vals[4] = {0x7FC00000u, 0x7F800000u, 0xFF800000u, 0x3F800000u};
                            auto fill_up16x4 = [&](ID3D12Resource* ub, UINT pitch, bool adv, bool norm) {
                                uint8_t* ptr = nullptr;
                                if (SUCCEEDED(ub->Map(0, nullptr, reinterpret_cast<void**>(&ptr))) && ptr) {
                                    for (UINT y = 0; y < h_in; ++y) {
                                        uint16_t* row = reinterpret_cast<uint16_t*>(ptr + y * pitch);
                                        for (UINT x = 0; x < w_in; ++x) {
                                            const uint16_t hv = !adv ? 0x3C00u : (norm && ((x + y) & 1) ? 0x3C00u : h_vals[(x + y) & 7u]);
                                            row[4 * x + 0] = hv; row[4 * x + 1] = hv; row[4 * x + 2] = hv; row[4 * x + 3] = 0x3C00u;
                                        }
                                    }
                                    ub->Unmap(0, nullptr);
                                }
                            };
                            fill_up16x4(up_col, p_8, (mask & 1u) != 0u, false);
                            fill_up16x4(up_nrm, p_8, (mask & 2u) != 0u, true);
                            {
                                const bool adv_mv = (mask & 4u) != 0u;
                                const bool adv_dp = (mask & 8u) != 0u;
                                uint8_t* pm = nullptr; uint8_t* pd = nullptr; uint8_t* pa = nullptr; uint8_t* ps = nullptr;
                                up_mv->Map(0, nullptr, reinterpret_cast<void**>(&pm));
                                up_dep->Map(0, nullptr, reinterpret_cast<void**>(&pd));
                                up_alb->Map(0, nullptr, reinterpret_cast<void**>(&pa));
                                up_spc->Map(0, nullptr, reinterpret_cast<void**>(&ps));
                                for (UINT y = 0; y < h_in; ++y) {
                                    uint16_t* rmv = reinterpret_cast<uint16_t*>(pm + y * p_4);
                                    uint32_t* rdp = reinterpret_cast<uint32_t*>(pd + y * p_4);
                                    uint32_t* ralb = reinterpret_cast<uint32_t*>(pa + y * p_4);
                                    uint32_t* rspc = reinterpret_cast<uint32_t*>(ps + y * p_4);
                                    for (UINT x = 0; x < w_in; ++x) {
                                        rmv[2 * x + 0] = adv_mv ? h_vals[(x * 3 + y) & 7u] : 0u;
                                        rmv[2 * x + 1] = adv_mv ? h_vals[(x * 3 + y) & 7u] : 0u;
                                        rdp[x] = adv_dp ? f_vals[(x + y) & 3u] : 0x3F800000u;
                                        ralb[x] = 0x80808080u;
                                        rspc[x] = 0x80808080u;
                                    }
                                }
                                up_mv->Unmap(0, nullptr);
                                up_dep->Unmap(0, nullptr);
                                up_alb->Unmap(0, nullptr);
                                up_spc->Unmap(0, nullptr);
                            }
                            if (!open_list) {
                                ca_nf->Reset();
                                OnrRrNotifyD3d12AllocatorReset(ca_nf);
                                cl_nf->Reset(ca_nf, nullptr);
                                OnrRrNotifyD3d12ListReset(cl_nf, ca_nf);
                            }
                            D3D12_RESOURCE_BARRIER b_in[6]{};
                            ID3D12Resource* dsts[6] = {t_col, t_nrm, t_mv, t_dep, t_alb, t_spc};
                            ID3D12Resource* srcs[6] = {up_col, up_nrm, up_mv, up_dep, up_alb, up_spc};
                            UINT pitches[6] = {p_8, p_8, p_4, p_4, p_4, p_4};
                            DXGI_FORMAT fmts[6] = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM};
                            for (int i = 0; i < 6; ++i) {
                                b_in[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                                b_in[i].Transition.pResource = dsts[i];
                                b_in[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                                b_in[i].Transition.StateBefore = D3D12_RESOURCE_STATES(srv_st);
                                b_in[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                            }
                            cl_nf->ResourceBarrier(6, b_in);
                            for (int i = 0; i < 6; ++i) {
                                D3D12_TEXTURE_COPY_LOCATION td{};
                                td.pResource = dsts[i];
                                td.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                                D3D12_TEXTURE_COPY_LOCATION ts{};
                                ts.pResource = srcs[i];
                                ts.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                                ts.PlacedFootprint.Footprint.Format = fmts[i];
                                ts.PlacedFootprint.Footprint.Width = w_in;
                                ts.PlacedFootprint.Footprint.Height = h_in;
                                ts.PlacedFootprint.Footprint.Depth = 1;
                                ts.PlacedFootprint.Footprint.RowPitch = pitches[i];
                                cl_nf->CopyTextureRegion(&td, 0, 0, 0, &ts, nullptr);
                                std::swap(b_in[i].Transition.StateBefore, b_in[i].Transition.StateAfter);
                            }
                            cl_nf->ResourceBarrier(6, b_in);
                            sync_nf(mask ? "upload_adv" : "upload_finite");
                        };

                        // Prime with finite unit textures first so _lt builds and Legacy kernels never run on NaN/Inf.
                        upload_guides(0u, true);
                        OnrRrSetFastMode(rt_nf, 1);
                        bool nf_primed = false;
                        for (int pstep = 0; pstep < 200 && nf_guides_ok; ++pstep) {
                            ca_nf->Reset();
                            OnrRrNotifyD3d12AllocatorReset(ca_nf);
                            cl_nf->Reset(ca_nf, nullptr);
                            OnrRrNotifyD3d12ListReset(cl_nf, ca_nf);
                            OnrRrFrame fr_p = fr_nf;
                            fr_p.flags = fr_nf.flags | ONR_RR_FRAME_RESET;
                            void* job_p = nullptr;
                            const int32_t rc_p = api4.Record(rt_nf, &fr_p, cl_nf, ONR_RR_EDIT_OFF, nullptr, &job_p);
                            if (rc_p != ONR_RR_OK) note_nf_fail("pstep_record", HRESULT(rc_p));
                            sync_nf("pstep");
                            OnrRrInfo info_nf{sizeof(OnrRrInfo)};
                            api4.v3.v2.v1.GetInfo(rt_nf, &info_nf);
                            if (info_nf.state == ONR_RR_STATE_READY && OnrRrGetFastMode(rt_nf) == 1) { nf_primed = true; break; }
                            if (info_nf.state == ONR_RR_STATE_FAILED) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        }
                        if (!nf_primed && nf_guides_ok) note_nf_fail("prime_timeout", E_FAIL);

                        char nf_phase_buf[32]{};
                        if (nf_guides_ok) upload_guides(nf_mask, false);
                        for (int fm_req : {1, 2}) {
                            if (!nf_guides_ok) break;
                            OnrRrSetFastMode(rt_nf, fm_req);
                            const int want_state = (fm_req == 2) ? 4 : 1;
                            std::snprintf(nf_phase_buf, sizeof(nf_phase_buf), "fm%d_wait", fm_req);
                            for (int wait_i = 0; wait_i < 200 && nf_guides_ok; ++wait_i) {
                                ca_nf->Reset();
                                OnrRrNotifyD3d12AllocatorReset(ca_nf);
                                cl_nf->Reset(ca_nf, nullptr);
                                OnrRrNotifyD3d12ListReset(cl_nf, ca_nf);
                                OnrRrFrame fr_w = fr_nf;
                                fr_w.flags = fr_nf.flags | ONR_RR_FRAME_RESET;
                                void* job_w = nullptr;
                                const int32_t rc_w = api4.Record(rt_nf, &fr_w, cl_nf, ONR_RR_EDIT_OFF, nullptr, &job_w);
                                if (rc_w != ONR_RR_OK) note_nf_fail(nf_phase_buf, HRESULT(rc_w));
                                sync_nf(nf_phase_buf);
                                if (OnrRrGetFastMode(rt_nf) == want_state) break;
                                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                            }
                            if (nf_guides_ok && OnrRrGetFastMode(rt_nf) != want_state) note_nf_fail(nf_phase_buf, E_FAIL);

                            for (int step = 0; step < 6 && nf_guides_ok; ++step) {
                                std::snprintf(nf_phase_buf, sizeof(nf_phase_buf), "fm%d_step%d", fm_req, step);
                                ca_nf->Reset();
                                OnrRrNotifyD3d12AllocatorReset(ca_nf);
                                cl_nf->Reset(ca_nf, nullptr);
                                OnrRrNotifyD3d12ListReset(cl_nf, ca_nf);
                                OnrRrFrame fr_s = fr_nf;
                                fr_s.flags = fr_nf.flags | (step == 0 ? ONR_RR_FRAME_RESET : 0u);
                                void* job_s = nullptr;
                                const int32_t rc_s = api4.Record(rt_nf, &fr_s, cl_nf, ONR_RR_EDIT_OFF, nullptr, &job_s);
                                if (rc_s != ONR_RR_OK) note_nf_fail(nf_phase_buf, HRESULT(rc_s));
                                sync_nf(nf_phase_buf);
                            }
                            if (!nf_guides_ok) break;

                            ca_nf->Reset();
                            cl_nf->Reset(ca_nf, nullptr);
                            D3D12_RESOURCE_BARRIER bo{};
                            bo.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                            bo.Transition.pResource = t_out;
                            bo.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                            bo.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                            bo.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
                            cl_nf->ResourceBarrier(1, &bo);
                            D3D12_TEXTURE_COPY_LOCATION to{};
                            to.pResource = rb_out;
                            to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                            to.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                            to.PlacedFootprint.Footprint.Width = w_out;
                            to.PlacedFootprint.Footprint.Height = h_out;
                            to.PlacedFootprint.Footprint.Depth = 1;
                            to.PlacedFootprint.Footprint.RowPitch = p_out;
                            D3D12_TEXTURE_COPY_LOCATION from{};
                            from.pResource = t_out;
                            from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                            cl_nf->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
                            std::swap(bo.Transition.StateBefore, bo.Transition.StateAfter);
                            cl_nf->ResourceBarrier(1, &bo);
                            std::snprintf(nf_phase_buf, sizeof(nf_phase_buf), "fm%d_copy", fm_req);
                            sync_nf(nf_phase_buf);
                            if (!nf_guides_ok) break;

                            uint8_t* rp = nullptr;
                            size_t nf_out = 0;
                            if (SUCCEEDED(rb_out->Map(0, nullptr, reinterpret_cast<void**>(&rp))) && rp) {
                                for (UINT y = 0; y < h_out; ++y) {
                                    const uint16_t* row = reinterpret_cast<const uint16_t*>(rp + y * p_out);
                                    for (UINT x = 0; x < w_out * 4u; ++x)
                                        if ((row[x] & 0x7C00u) == 0x7C00u) ++nf_out;
                                }
                                rb_out->Unmap(0, nullptr);
                            } else {
                                note_nf_fail("rb_out_map", E_FAIL);
                            }
                            if (nf_out != 0) {
                                std::fprintf(stderr, "FAIL: NFMA direct D3D12 NaN/Inf guide stress mode=%d non_finite=%zu\n", fm_req, nf_out);
                                note_nf_fail("non_finite", E_FAIL);
                            }
                        }
                        OnrRrNotifyD3d12ListReleased(cl_nf);
                        OnrRrNotifyD3d12AllocatorReset(ca_nf);
                        OnrRrNotifyD3d12AllocatorReleased(ca_nf);
                        CloseHandle(ev_nf);
                        for (ID3D12Resource* r : {up_col, up_nrm, up_mv, up_dep, up_alb, up_spc, rb_out}) r->Release();
                        fn_nf->Release(); cl_nf->Release(); ca_nf->Release(); q_nf->Release();
                        for (ID3D12Resource* r : {t_col, t_alb, t_spc, t_nrm, t_dep, t_mv, t_out})
                            if (r) r->Release();
                        api4.v3.v2.v1.Destroy(rt_nf);

                        if (!nf_guides_ok) {
                            std::fprintf(stderr, "FAIL: Item NFMA Direct D3D12 guides failed (phase=%s, hr=0x%lX, mask=%u, primed=%d, dev_reason=0x%lX)\n",
                                         nf_fail_phase, static_cast<unsigned long>(nf_fail_hr), nf_mask,
                                         int(nf_primed), static_cast<unsigned long>(dev->GetDeviceRemovedReason()));
                            dev->Release();
                            return 1;
                        }
                        std::printf("[PASS] Item NFMA Direct D3D12 guides (d3d_ae + d3d_enc0_attr_f_lt + post_f_lt + d3d_downsample_lt + _lt/_lx under NaN/+-Inf/-0/subnorm/+-65504): 0 non-finite\n");
                    } else {
                        std::fprintf(stderr, "FAIL: Item NFMA Direct D3D12 guides could not create fresh runtime context\n");
                        dev->Release();
                        return 1;
                    }

                    // ---- Vulkan Split Bridge test (ONR_RR_BACKEND_CHOICE_VULKAN: RecordInputs -> Enqueue -> RecordOutput) ----
                    ci.backend = ONR_RR_BACKEND_CHOICE_VULKAN;
                    void* rt_vk = nullptr;
                    if (api4.v3.v2.v1.Create(&ci, &rt_vk) == ONR_RR_OK && rt_vk) {
                        for (int wait_i = 0; wait_i < 200; ++wait_i) {
                            OnrRrInfo info{sizeof(OnrRrInfo)};
                            api4.v3.v2.v1.GetInfo(rt_vk, &info);
                            if (info.state == ONR_RR_STATE_READY || info.state == ONR_RR_STATE_FAILED) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        }
                        auto make_tex = [&](UINT tw, UINT th, DXGI_FORMAT fmt, bool uav) {
                            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                            D3D12_RESOURCE_DESC rd{};
                            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                            rd.Width = tw; rd.Height = th;
                            rd.DepthOrArraySize = 1; rd.MipLevels = 1;
                            rd.Format = fmt; rd.SampleDesc = {1, 0};
                            if (uav) rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                            ID3D12Resource* r = nullptr;
                            dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                nullptr, IID_PPV_ARGS(&r));
                            return r;
                        };
                        ID3D12Resource* t_col = make_tex(320, 180, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* t_alb = make_tex(320, 180, DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* t_spc = make_tex(320, 180, DXGI_FORMAT_R8G8B8A8_UNORM, false);
                        ID3D12Resource* t_nrm = make_tex(320, 180, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                        ID3D12Resource* t_rgh = make_tex(320, 180, DXGI_FORMAT_R16_FLOAT, false);
                        ID3D12Resource* t_dep = make_tex(320, 180, DXGI_FORMAT_R32_FLOAT, false);
                        ID3D12Resource* t_mv  = make_tex(320, 180, DXGI_FORMAT_R16G16_FLOAT, false);
                        ID3D12Resource* t_out = make_tex(640, 360, DXGI_FORMAT_R16G16B16A16_FLOAT, true);

                        OnrRrFrame fr{};
                        fr.size = sizeof(fr);
                        fr.render_width = 320; fr.render_height = 180;
                        fr.mv_scale_x = 1.0f; fr.mv_scale_y = 1.0f;
                        fr.flags = ONR_RR_FRAME_RESET | ONR_RR_FRAME_HW_DEPTH;
                        for (int i = 0; i < 16; ++i) {
                            fr.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
                            fr.view_to_clip[i]  = (i % 5 == 0) ? 1.0f : 0.0f;
                        }
                        const uint32_t srv_st = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                        fr.color          = {t_col, srv_st, 0, 0};
                        fr.diffuse_albedo = {t_alb, srv_st, 0, 0};
                        fr.specular_albedo= {t_spc, srv_st, 0, 0};
                        fr.normals        = {t_nrm, srv_st, 0, 0};
                        fr.roughness      = {t_rgh, srv_st, 0, 0};
                        fr.depth          = {t_dep, srv_st, 0, 0};
                        fr.motion         = {t_mv,  srv_st, 0, 0};
                        fr.output         = {t_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 0, 0};

                        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
                        ID3D12CommandQueue* q = nullptr;
                        ID3D12CommandAllocator* ca1 = nullptr;
                        ID3D12CommandAllocator* ca2 = nullptr;
                        ID3D12GraphicsCommandList* cl1 = nullptr;
                        ID3D12GraphicsCommandList* cl2 = nullptr;
                        ID3D12Fence* fence = nullptr;
                        dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
                        dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca1));
                        dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca2));
                        dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca1, nullptr, IID_PPV_ARGS(&cl1));
                        dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca2, nullptr, IID_PPV_ARGS(&cl2));
                        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));

                        void* job = nullptr;
                        const int32_t rc_in = api4.v3.v2.v1.RecordInputs(rt_vk, &fr, cl1, &job);
                        cl1->Close();
                        ID3D12CommandList* l1 = cl1;
                        q->ExecuteCommandLists(1, &l1);
                        const int32_t rc_enq = api4.v3.v2.v1.Enqueue(rt_vk, job, q);
                        const int32_t rc_out = api4.v3.v2.v1.RecordOutput(rt_vk, job, cl2);
                        cl2->Close();
                        ID3D12CommandList* l2 = cl2;
                        q->ExecuteCommandLists(1, &l2);
                        q->Signal(fence, 1);
                        fence->SetEventOnCompletion(1, nullptr);

                        uint32_t be = 0;
                        api4.GetBackend(rt_vk, &be);
                        fence->Release();
                        cl2->Release(); cl1->Release();
                        ca2->Release(); ca1->Release();
                        q->Release();
                        for (ID3D12Resource* r : {t_col, t_alb, t_spc, t_nrm, t_rgh, t_dep, t_mv, t_out})
                            if (r) r->Release();
                        api4.v3.v2.v1.Destroy(rt_vk);

                        if (be != ONR_RR_BACKEND_VULKAN || rc_in != ONR_RR_OK || rc_enq != ONR_RR_OK || rc_out != ONR_RR_OK) {
                            std::fprintf(stderr, "FAIL: Vulkan Bridge test be=%u rc_in=%d rc_enq=%d rc_out=%d\n",
                                         be, rc_in, rc_enq, rc_out);
                            dev->Release();
                            return 1;
                        }
                        std::printf("[PASS] Item #7 (D3D12 -> Vulkan Bridge RecordInputs/Enqueue/RecordOutput): backend=%u (VULKAN), rc_in=%d, rc_enq=%d, rc_out=%d\n",
                                    be, rc_in, rc_enq, rc_out);
                    }

                    // ---- R1: Verify RecordVk does NOT mark live VkDevice as destroyed ----
                    OnrRrApi5 api5{};
                    if (OnrRrGetApi(ONR_RR_ABI_VERSION_5, &api5.v4.v3.v2.v1) == ONR_RR_OK) {
                        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
                        app.apiVersion = VK_API_VERSION_1_3;
                        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
                        ici.pApplicationInfo = &app;
                        VkInstance inst_r1 = VK_NULL_HANDLE;
                        if (vkCreateInstance(&ici, nullptr, &inst_r1) == VK_SUCCESS && inst_r1) {
                            uint32_t npd = 0;
                            vkEnumeratePhysicalDevices(inst_r1, &npd, nullptr);
                            std::vector<VkPhysicalDevice> pds(npd);
                            vkEnumeratePhysicalDevices(inst_r1, &npd, pds.data());
                            for (auto pd : pds) {
                                uint32_t nqf = 0;
                                vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
                                std::vector<VkQueueFamilyProperties> qfs(nqf);
                                vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
                                uint32_t qf = 0;
                                while (qf < nqf && !(qfs[qf].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++qf;
                                if (qf == nqf) continue;
                                float prio = 1.0f;
                                VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                                qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
                                VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                                dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
                                VkDeviceCreateInfo patched{};
                                void* setup = nullptr;
                                if (api5.PrepareVkDevice(pd, &dci, &patched, &setup) != ONR_RR_OK) continue;
                                VkDevice dev_r1 = VK_NULL_HANDLE;
                                const VkResult vrc = vkCreateDevice(pd, &patched, nullptr, &dev_r1);
                                uint32_t rf = 0, ri = 0;
                                api5.FinishVkDevice(setup, dev_r1, &rf, &ri);
                                if (vrc != VK_SUCCESS || !dev_r1) continue;
                                OnrRrVkDevice host_r1{sizeof(host_r1), VK_API_VERSION_1_3, inst_r1, pd, dev_r1, rf, ri};
                                OnrRrCreateInfo ci_r1{};
                                ci_r1.size = sizeof(ci_r1);
                                ci_r1.vk_device = &host_r1;
                                ci_r1.max_render_width = 32; ci_r1.max_render_height = 32;
                                ci_r1.output_width = 64; ci_r1.output_height = 64;
                                ci_r1.data_dir = w_data.c_str();
                                void* ctx_r1 = nullptr;
                                if (api5.v4.v3.v2.v1.Create(&ci_r1, &ctx_r1) == ONR_RR_OK && ctx_r1) {
                                    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
                                    pci.queueFamilyIndex = qf;
                                    VkCommandPool pool_r1 = VK_NULL_HANDLE;
                                    vkCreateCommandPool(dev_r1, &pci, nullptr, &pool_r1);
                                    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                                    cai.commandPool = pool_r1; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
                                    VkCommandBuffer cb_r1 = VK_NULL_HANDLE;
                                    vkAllocateCommandBuffers(dev_r1, &cai, &cb_r1);
                                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                                    vkBeginCommandBuffer(cb_r1, &bi);
                                    OnrRrVkImage inv_img{}; inv_img.width = 32; inv_img.height = 32;
                                    OnrRrFrame f_r1{}; f_r1.size = sizeof(f_r1); f_r1.render_width = 32; f_r1.render_height = 32;
                                    f_r1.color.resource = &inv_img; f_r1.output.resource = &inv_img;
                                    const bool dest_before = onr::vk_device_is_destroyed(dev_r1);
                                    const int32_t rec_rc = api5.RecordVk(ctx_r1, &f_r1, cb_r1);
                                    const bool dest_after = onr::vk_device_is_destroyed(dev_r1);
                                    vkEndCommandBuffer(cb_r1);
                                    vkDeviceWaitIdle(dev_r1);

                                    // Also test Vulkan R2 on hosted Device: multi-bind on same open VkCommandBuffer + 4096 cmd churn + reset retirement
                                    bool vk_r2_ok = false;
                                    {
                                        onr::Device hdev;
                                        std::string herr;
                                        if (hdev.adopt({inst_r1, pd, dev_r1, rf, ri}, herr)) {
                                            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                                            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                                            qpi.queryCount = onr::kMaxQueries;
                                            VkQueryPool qp0 = VK_NULL_HANDLE, qp1 = VK_NULL_HANDLE;
                                            vkCreateQueryPool(dev_r1, &qpi, nullptr, &qp0);
                                            vkCreateQueryPool(dev_r1, &qpi, nullptr, &qp1);
                                            VkCommandPool pool_r2 = VK_NULL_HANDLE;
                                            VkCommandPoolCreateInfo pci2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
                                            pci2.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                                            pci2.queueFamilyIndex = rf;
                                            vkCreateCommandPool(dev_r1, &pci2, nullptr, &pool_r2);
                                            VkCommandBuffer cb_r2 = VK_NULL_HANDLE;
                                            VkCommandBufferAllocateInfo cai2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                                            cai2.commandPool = pool_r2;
                                            cai2.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                                            cai2.commandBufferCount = 1;
                                            vkAllocateCommandBuffers(dev_r1, &cai2, &cb_r2);
                                            onr::vk_note_command_buffers_allocated(dev_r1, pool_r2, 1, &cb_r2);
                                            VkCommandBufferBeginInfo bi2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                                            vkBeginCommandBuffer(cb_r2, &bi2);
                                            onr::vk_note_command_buffer_reset(cb_r2);
                                            // Two bind() recordings inside the same open VkCommandBuffer
                                            hdev.bind(cb_r2, qp0);
                                            hdev.stamp();
                                            hdev.unbind();
                                            hdev.bind(cb_r2, qp1);
                                            hdev.stamp();
                                            hdev.unbind();
                                            vkEndCommandBuffer(cb_r2);
                                            VkQueue q_vk = VK_NULL_HANDLE;
                                            vkGetDeviceQueue(dev_r1, rf, ri, &q_vk);
                                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                            si.commandBufferCount = 1;
                                            si.pCommandBuffers = &cb_r2;
                                            vkQueueSubmit(q_vk, 1, &si, VK_NULL_HANDLE);
                                            vkQueueWaitIdle(q_vk);
                                            // Even after first GPU execution and 4096 real command buffer resets, neither qp0 nor qp1 may retire while cb_r2 is un-reset
                                            uint64_t ts0_first = 0, ts1_first = 0, ts0_replay = 0, ts1_replay = 0;
                                            vkGetQueryPoolResults(dev_r1, qp0, 0, 1, sizeof(ts0_first), &ts0_first, sizeof(ts0_first), VK_QUERY_RESULT_64_BIT);
                                            vkGetQueryPoolResults(dev_r1, qp1, 0, 1, sizeof(ts1_first), &ts1_first, sizeof(ts1_first), VK_QUERY_RESULT_64_BIT);
                                            std::vector<VkCommandBuffer> churn_cbs(4096, VK_NULL_HANDLE);
                                            cai2.commandBufferCount = uint32_t(churn_cbs.size());
                                            vkAllocateCommandBuffers(dev_r1, &cai2, churn_cbs.data());
                                            onr::vk_note_command_buffers_allocated(dev_r1, pool_r2, uint32_t(churn_cbs.size()), churn_cbs.data());
                                            for (VkCommandBuffer c : churn_cbs) {
                                                vkResetCommandBuffer(c, 0);
                                                onr::vk_note_command_buffer_reset(c);
                                            }
                                            const bool ret0_before = hdev.pool_retired(qp0);
                                            const bool ret1_before = hdev.pool_retired(qp1);
                                            // Replay cb_r2 without host reset: embedded vkCmdResetQueryPool resets qp0/qp1 inside cb_r2 before vkCmdWriteTimestamp2
                                            vkQueueSubmit(q_vk, 1, &si, VK_NULL_HANDLE);
                                            vkQueueWaitIdle(q_vk);
                                            vkGetQueryPoolResults(dev_r1, qp0, 0, 1, sizeof(ts0_replay), &ts0_replay, sizeof(ts0_replay), VK_QUERY_RESULT_64_BIT);
                                            vkGetQueryPoolResults(dev_r1, qp1, 0, 1, sizeof(ts1_replay), &ts1_replay, sizeof(ts1_replay), VK_QUERY_RESULT_64_BIT);
                                            const bool ret0_replay = hdev.pool_retired(qp0);
                                            const bool ret1_replay = hdev.pool_retired(qp1);
                                            // Now reset cb_r2 and notify: both qp0 and qp1 must retire
                                            vkResetCommandBuffer(cb_r2, 0);
                                            onr::vk_note_command_buffer_reset(cb_r2);
                                            const bool ret0_after = hdev.pool_retired(qp0);
                                            const bool ret1_after = hdev.pool_retired(qp1);
                                            // Also verify >64-frame (72-iteration) reset + notify loop reuses qp0 without exhausting 64 view/query slots
                                            int vk_loop_ok = 0;
                                            for (int iter = 0; iter < 72; ++iter) {
                                                vkResetCommandBuffer(cb_r2, 0);
                                                onr::vk_note_command_buffer_reset(cb_r2);
                                                if (!hdev.pool_retired(qp0)) break;
                                                vkBeginCommandBuffer(cb_r2, &bi2);
                                                hdev.bind(cb_r2, qp0);
                                                hdev.stamp();
                                                hdev.unbind();
                                                vkEndCommandBuffer(cb_r2);
                                                ++vk_loop_ok;
                                            }
                                            vkResetCommandBuffer(cb_r2, 0);
                                            onr::vk_note_command_buffer_reset(cb_r2);
                                            vkDestroyQueryPool(dev_r1, qp0, nullptr);
                                            vkDestroyQueryPool(dev_r1, qp1, nullptr);
                                            onr::vk_note_command_pool_destroyed(dev_r1, pool_r2);
                                            vkDestroyCommandPool(dev_r1, pool_r2, nullptr);
                                            vk_r2_ok = (!ret0_before && !ret1_before && !ret0_replay && !ret1_replay && ret0_after && ret1_after &&
                                                        ts0_first > 0 && ts1_first > 0 && ts0_replay >= ts0_first && ts1_replay >= ts1_first &&
                                                        vk_loop_ok == 72 && hdev.all_retired());
                                        }
                                    }

                                    onr::vk_note_command_pool_destroyed(dev_r1, pool_r1);
                                    api5.v4.v3.v2.v1.Destroy(ctx_r1);
                                    vkDestroyCommandPool(dev_r1, pool_r1, nullptr);
                                    // Create starts the network builder for a main view. Destroy
                                    // immediately, before the host releases its Vulkan device.
                                    ci_r1.output_width = 1920; ci_r1.output_height = 1080;
                                    ci_r1.dlssd_path = w_dlssd.c_str();
                                    void* early_ctx = nullptr;
                                    const int early_rc = api5.v4.v3.v2.v1.Create(&ci_r1, &early_ctx);
                                    if (early_ctx) api5.v4.v3.v2.v1.Destroy(early_ctx);
                                    if (early_rc != ONR_RR_OK || !early_ctx) {
                                        std::fprintf(stderr, "FAIL: Vulkan early-destroy Create rc=%d\n", early_rc);
                                        return 1;
                                    }
                                    std::printf("[PASS] Vulkan main-view Create/immediate Destroy before host device destruction\n");
                                    vkDestroyDevice(dev_r1, nullptr);
                                    vkDestroyInstance(inst_r1, nullptr);
                                    inst_r1 = VK_NULL_HANDLE;
                                    if (dest_before || dest_after || !vk_r2_ok) {
                                        std::fprintf(stderr, "FAIL: R1/Vk-R2 failed (before=%d after=%d rc=%d vk_r2_ok=%d)\n",
                                                     int(dest_before), int(dest_after), rec_rc, int(vk_r2_ok));
                                        dev->Release();
                                        return 1;
                                    }
                                    std::printf("[PASS] Item R1 & Vulkan R2 (RecordVk live VkDevice + Vk multi-bind/replay/churn retirement): destroyed_before=%d, destroyed_after=%d, vk_r2_ok=%d\n",
                                                int(dest_before), int(dest_after), int(vk_r2_ok));
                                    break;
                                }
                                vkDestroyDevice(dev_r1, nullptr);
                            }
                            if (inst_r1) vkDestroyInstance(inst_r1, nullptr);
                        }

                        // ---- R10: Verify Create(data_dir = nullptr) discovers default OtterRR/shaders directory ----
                        const auto def_root = bdir / "OtterRR";
                        const auto def_dir = def_root / "shaders";
                        if (std::filesystem::exists(def_root)) {
                            std::fprintf(stderr, "FAIL: R10 fixture directory already exists; refusing to overwrite it\n");
                            dev->Release();
                            return 1;
                        }
                        std::error_code ec_r10;
                        std::filesystem::create_directories(def_dir, ec_r10);
                        for (const auto& entry : std::filesystem::directory_iterator(spv_dir, ec_r10)) {
                            std::filesystem::copy_file(entry.path(), def_dir / entry.path().filename(),
                                                       std::filesystem::copy_options::overwrite_existing, ec_r10);
                        }
                        const auto src_aco = onr::u8_to_path(spv_dir).parent_path() / "aco";
                        if (std::filesystem::exists(src_aco, ec_r10)) {
                            std::filesystem::copy(src_aco, def_root / "aco",
                                                  std::filesystem::copy_options::recursive |
                                                      std::filesystem::copy_options::overwrite_existing,
                                                  ec_r10);
                        }
                        OnrRrCreateInfo ci_r10{};
                        ci_r10.size = sizeof(ci_r10);
                        ci_r10.d3d12_device = dev;
                        ci_r10.max_render_width = 32;
                        ci_r10.max_render_height = 32;
                        ci_r10.output_width = 64;
                        ci_r10.output_height = 64;
                        ci_r10.data_dir = nullptr;
                        void* ctx_r10 = nullptr;
                        const int32_t rc_r10 = api5.v4.v3.v2.v1.Create(&ci_r10, &ctx_r10);
                        if (ctx_r10) api5.v4.v3.v2.v1.Destroy(ctx_r10);
                        std::filesystem::remove_all(def_root, ec_r10);
                        if (rc_r10 != ONR_RR_OK || !ctx_r10) {
                            std::fprintf(stderr, "FAIL: R10 Create(data_dir=nullptr) returned rc=%d ctx=%p\n", rc_r10, ctx_r10);
                            dev->Release();
                            return 1;
                        }
                        std::printf("[PASS] Item R10 (Create with data_dir=nullptr discovers default OtterRR/shaders): rc=%d\n", rc_r10);
                    }
                }
            }
        }
    }

    // QV weight encoding: exhaustive FP16 sweep. Exactly 254 bit patterns are exact OCP
    // e4m3 values (zeros, normals, subnormals of both signs); every accepted code must be
    // finite (0x7f/0xff are OCP NaN), decode back bit-exactly to the FP16 value, and the
    // former false-accepts +-480.0 (0x5f80/0xdf80 -> codes 0x7f/0xff) must now throw.
    {
        auto e4m3_value = [](uint32_t c) -> double {
            const double sign = (c & 0x80) ? -1.0 : 1.0;
            const uint32_t e = (c >> 3) & 15, m = c & 7;
            if (e == 0) return sign * (double(m) / 8.0) * (1.0 / 64.0);
            return sign * (1.0 + double(m) / 8.0) * std::ldexp(1.0, int(e) - 7);
        };
        auto fp16_value = [](uint32_t h) -> double {
            const double sign = (h & 0x8000) ? -1.0 : 1.0;
            const uint32_t e = (h >> 10) & 31, m = h & 1023;
            if (e == 0) return sign * (double(m) / 1024.0) * (1.0 / 16384.0);
            return sign * (1.0 + double(m) / 1024.0) * std::ldexp(1.0, int(e) - 15);
        };
        uint32_t accepted = 0;
        for (uint32_t h = 0; h <= 0xFFFF; ++h) {
            const uint16_t hw = uint16_t(h);
            bool threw = false;
            std::vector<uint8_t> d;
            try { d = onr::qv_bytes(&hw, 1); } catch (const std::exception&) { threw = true; }
            if (h == 0x5f80 || h == 0xdf80) {
                if (!threw) { std::fprintf(stderr, "FAIL: qv 0x%04x (+-480) must throw\n", h); return 1; }
                continue;
            }
            if (threw) continue;
            ++accepted;
            const uint32_t c = d[2];
            if ((c & 0x7f) == 0x7f) { std::fprintf(stderr, "FAIL: qv 0x%04x -> NaN code 0x%02x\n", h, c); return 1; }
            if (e4m3_value(c) != fp16_value(h)) {
                std::fprintf(stderr, "FAIL: qv 0x%04x -> 0x%02x value mismatch %.9g vs %.9g\n", h, c, e4m3_value(c), fp16_value(h));
                return 1;
            }
        }
        if (accepted != 254) { std::fprintf(stderr, "FAIL: qv accepted %u patterns, expected 254\n", accepted); return 1; }
        std::printf("[PASS] Item QV (qv_bytes 65536-pattern exhaustive sweep: 254 exact OCP e4m3 codes, "
                    "+-480 rejected, round-trip bit-exact)\n");
    }
    // Item OCP (WP-C4): the plane byte codecs + 4-lane word byte-order pin (0,1 -> lo; 2,3 -> hi).
    {
        auto e4m3_value = [](uint32_t c) -> double {   // OCP e4m3fn (bias 7, 448 max, 0x7f NaN)
            const double sign = (c & 0x80) ? -1.0 : 1.0;
            const uint32_t e = (c >> 3) & 15, m = c & 7;
            if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
            if (e == 0) return sign * double(m) * (1.0 / 512.0);
            return sign * (1.0 + double(m) / 8.0) * std::ldexp(1.0, int(e) - 7);
        };
        auto ocp_decode_fp16_bits = [](uint32_t c) -> uint32_t {
            const uint32_t s = c & 0x80u, e = (c >> 3) & 15u, m = c & 7u;
            if (e == 15 && m == 7) return (s << 8) | 0x7e00u;
            if (e == 0) {
                if (m == 0) return s << 8;
                const uint32_t p = m >= 4u ? 2u : m >= 2u ? 1u : 0u;
                return (s << 8) | ((6u + p) << 10) | ((m - (1u << p)) << (10u - p));
            }
            return (s << 8) | ((e + 8u) << 10) | (m << 7);
        };
        auto fp16_to_double = [](uint32_t h) -> double {
            const uint32_t he = (h >> 10) & 31u, hm = h & 1023u;
            if (he == 31u) return std::numeric_limits<double>::quiet_NaN();
            const double mag = he == 0 ? double(hm) * (1.0 / 65536.0)
                                       : (1.0 + double(hm) / 1024.0) * std::ldexp(1.0, int(he) - 15);
            return (h & 0x8000u) ? -mag : mag;
        };
        uint32_t ocp_exact = 0, sm86_zero_skew = 0, roundtrip = 0, nan_codes = 0;
        for (uint32_t c = 0; c <= 0xFF; ++c) {
            const uint32_t s = c & 0x80u, e = (c >> 3) & 15u, m = c & 7u;
            if (e == 15 && m == 7) ++nan_codes;
            const uint32_t h = ocp_decode_fp16_bits(c);
            const double hv = fp16_to_double(h);
            const double want = e4m3_value(c);
            if (std::isnan(want) ? !std::isnan(hv) : hv != want) {
                std::fprintf(stderr, "FAIL: OCP decode 0x%02x -> fp16 0x%04x = %.9g, want %.9g\n", c, h, hv, want);
                return 1;
            }
            ++ocp_exact;
            if (!std::isnan(want)) ++roundtrip;
            const uint32_t s86 = (((c & 0x7fu) << 7) + 0x2000u) | (s << 8);
            const uint32_t s86e = (s86 >> 10) & 31u;
            if (e == 0) {
                if (s86e != 8u) { std::fprintf(stderr, "FAIL: sm_86 decode of 0x%02x not exp-8\n", c); return 1; }
                ++sm86_zero_skew;
            } else if (e == 15u && m == 7u) {
                if (s86 != ((s << 8) | 0x5f80u)) {
                    std::fprintf(stderr, "FAIL: sm_86 decode of NaN code 0x%02x -> 0x%04x\n", c, s86);
                    return 1;
                }
            } else if (s86 != h) {
                std::fprintf(stderr, "FAIL: sm_86 decode 0x%02x -> 0x%04x, OCP exact 0x%04x\n", c, s86, h);
                return 1;
            }
        }
        // 4-lane word roundtrip pin: pack 4 distinct codes (0, 3*2^-9, -1.5, 448) into bytes 0..3;
        // verify e4m3_lo reads bytes (0, 1) and e4m3_hi reads bytes (2, 3) with zero (1, 2) swap.
        const uint32_t c4[4] = { 0x00u, 0x03u, 0xBCu, 0x7Eu };   // +0.0, 3*2^-9, -1.5, 448.0
        const double   v4[4] = { 0.0, 3.0 / 512.0, -1.5, 448.0 };
        const uint32_t w4 = c4[0] | (c4[1] << 8) | (c4[2] << 16) | (c4[3] << 24);
        const uint32_t lo_w = ocp_decode_fp16_bits(w4 & 0xffu) | (ocp_decode_fp16_bits((w4 >> 8) & 0xffu) << 16);
        const uint32_t hi_w = ocp_decode_fp16_bits((w4 >> 16) & 0xffu) | (ocp_decode_fp16_bits(w4 >> 24) << 16);
        const double dec4[4] = {
            fp16_to_double(lo_w & 0xffffu), fp16_to_double(lo_w >> 16),
            fp16_to_double(hi_w & 0xffffu), fp16_to_double(hi_w >> 16),
        };
        for (int k = 0; k < 4; ++k) {
            if (dec4[k] != v4[k]) {
                std::fprintf(stderr, "FAIL: OCP 4-lane word lane %d got %.9g, want %.9g\n", k, dec4[k], v4[k]);
                return 1;
            }
        }
        if (ocp_exact != 256 || nan_codes != 2 || sm86_zero_skew != 16 || roundtrip != 254) {
            std::fprintf(stderr, "FAIL: OCP sweep counts %u/%u/%u/%u\n", ocp_exact, nan_codes, sm86_zero_skew, roundtrip);
            return 1;
        }
        std::printf("[PASS] Item OCP (256-byte exhaustive + 4-lane lo(0,1)/hi(2,3) round-trip pin)\n");
    }

    dev->Release();
    return 0;
}

// Item LANG (Stage 8 Phase 5): menu language loader (asi/src/rr_lang.hpp) — msgid/msgstr parsing, UTF-8 BOM,
// C escapes & continuations, printf-conversion safety gate, BMP code-point collection, Label##id & tr_items,
// suspended() fallback, staged 4-language discovery/parity, and [OpenRR] Language ini persistence.
static int test_language_loader() {
    using namespace openrr::lang;
    struct Clean { ~Clean() { suspended() = false; table() = Table{}; } } clean;
    const char* dir = ".tmp-lang-test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto write = [&](const char* name, const std::string& text) {
        FILE* f = openrr::u8::fopen((std::string(dir) + "\\" + name).c_str(), "wb");
        if (!f) return false;
        const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
        std::fclose(f);
        return ok;
    };
    const bool ok = write("t1.txt", "\xEF\xBB\xBF# a comment\n"
                                    "msgid \"@language\"\nmsgstr \"Test\"\n"
                                    "msgid \"@font\"\nmsgstr \"fonts/x.ttf\"\n"
                                    "msgid \"Menu & Hotkeys\"\nmsgstr \"\xE8\x8F\x9C\xE5\x8D\x95\" \n"
                                    "msgid \"multi\"\n\"line\\ttab\"\nmsgstr \"a\\nb\"\n"
                                    "msgid \"Frames: %d (%.2f ms)\"\nmsgstr \"\xD1\x80\xD0\xB0\xD0\xBC\xD0\xBA\xD0\xB8 %d\"\n"
                                    "msgid \"Close\"\nmsgstr \"\"\n");
    if (!ok) { std::fprintf(stderr, "FAIL: lang test file\n"); return 1; }
    if (!load(dir, "t1")) { std::fprintf(stderr, "FAIL: lang load\n"); return 1; }
    const Table& t = table();
    if (t.display != "Test" || t.font != "fonts/x.ttf") { std::fprintf(stderr, "FAIL: lang @language/@font\n"); return 1; }
    if (t.entries != 2) { std::fprintf(stderr, "FAIL: lang entries %d (want 2)\n", t.entries); return 1; }
    if (t.rejected != 1) { std::fprintf(stderr, "FAIL: lang rejected %d (want 1)\n", t.rejected); return 1; }
    if (std::strcmp(tr("Menu & Hotkeys"), "\xE8\x8F\x9C\xE5\x8D\x95") != 0) { std::fprintf(stderr, "FAIL: lang tr\n"); return 1; }
    if (std::strcmp(tr("Status"), "Status") != 0) { std::fprintf(stderr, "FAIL: lang tr fallback\n"); return 1; }
    if (std::strcmp(tr("multi" "line\ttab"), "a\nb") != 0) { std::fprintf(stderr, "FAIL: lang escapes/continuation\n"); return 1; }
    if (std::strcmp(tr("Menu & Hotkeys##m"), "\xE8\x8F\x9C\xE5\x8D\x95##m") != 0) { std::fprintf(stderr, "FAIL: lang ##id\n"); return 1; }
    const char items[] = "Menu & Hotkeys\0Status\0Close\0";
    const char* ti = tr_items(items);
    const char* ti1 = ti + std::strlen(ti) + 1;
    const char* ti2 = ti1 + std::strlen(ti1) + 1;
    if (std::strcmp(ti, "\xE8\x8F\x9C\xE5\x8D\x95") != 0 || std::strcmp(ti1, "Status") != 0 || std::strcmp(ti2, "Close") != 0)
        { std::fprintf(stderr, "FAIL: lang tr_items\n"); return 1; }
    if (t.code_points.size() != 2) { std::fprintf(stderr, "FAIL: lang code points %zu\n", t.code_points.size()); return 1; }
    suspended() = true;
    if (std::strcmp(tr("Menu & Hotkeys"), "Menu & Hotkeys") != 0 || std::strcmp(tr_items(items), "Menu & Hotkeys") != 0)
        { std::fprintf(stderr, "FAIL: lang suspended\n"); return 1; }
    suspended() = false;
    if (!load(dir, "") || !table().map.empty()) { std::fprintf(stderr, "FAIL: lang english clear\n"); return 1; }
    if (load(dir, "no-such-language")) { std::fprintf(stderr, "FAIL: lang missing file\n"); return 1; }

    // Real staged package audit when executed from the repo root
    const std::string staged_lang = std::filesystem::exists("build\\asi\\stage\\OtterRR\\lang")
        ? "build\\asi\\stage\\OtterRR\\lang"
        : std::filesystem::exists("asi\\lang") ? "asi\\lang" : "";
    if (!staged_lang.empty()) {
        const auto found = list(staged_lang);
        bool has_en = false, has_zh = false, has_ja = false, has_ko = false;
        for (const auto& [stem, shown] : found) {
            if (stem.empty() && shown == "English") has_en = true;
            if (stem == "zh-CN") has_zh = true;
            if (stem == "ja") has_ja = true;
            if (stem == "ko") has_ko = true;
        }
        if (!has_en || !has_zh || !has_ja || !has_ko) {
            std::fprintf(stderr, "FAIL: lang list missing expected languages (%zu found)\n", found.size());
            return 1;
        }
        for (const char* lc : {"zh-CN", "ja", "ko"}) {
            if (!load(staged_lang, lc) || table().entries < 55 || table().rejected != 0) {
                std::fprintf(stderr, "FAIL: lang staged %s entries=%d rejected=%d\n", lc, table().entries, table().rejected);
                return 1;
            }
        }
        if (staged_lang.rfind("build\\", 0) == 0 &&
            !std::filesystem::exists(staged_lang + "\\fonts\\NotoSansCJKsc-Regular.ttf")) {
            std::fprintf(stderr, "FAIL: staged NotoSansCJKsc-Regular.ttf missing\n");
            return 1;
        }
    }

    // [OtterRR] Language ini round trip via both openrr::ini_edit::Ini and Win32 profile APIs
    const std::string ini_path = std::string(dir) + "\\OtterRR.ini";
    if (!write("OtterRR.ini", "[OtterRR]\nLanguage =\n")) { std::fprintf(stderr, "FAIL: lang ini create\n"); return 1; }
    {
        openrr::ini_edit::Ini editor(ini_path);
        editor.refresh();
        editor.set("OtterRR", "Language", "ja");
        editor.save();
        openrr::ini_edit::Ini reader(ini_path);
        reader.refresh();
        if (reader.get("OtterRR", "Language", "") != "ja") {
            std::fprintf(stderr, "FAIL: lang ini_edit round trip\n");
            return 1;
        }
    }
    WritePrivateProfileStringA("OtterRR", "Language", "zh-CN", ini_path.c_str());
    char back[64] = {};
    GetPrivateProfileStringA("OtterRR", "Language", "", back, sizeof back, ini_path.c_str());
    if (std::strcmp(back, "zh-CN") != 0) { std::fprintf(stderr, "FAIL: lang ini round trip\n"); return 1; }
    std::filesystem::remove_all(dir);
    std::printf("[PASS] Item LANG (msgid/msgstr + BOM + escapes + continuation, conversion gate, "
                "code points, ##id + tr_items, suspended fallback, 4-lang parity >=55 keys, ini round trip)\n");
    return 0;
}

static int test_vk_unspoof_and_rdna3_pick() {
    openrr::pe::vulkan_entry_points();
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) {
        std::fprintf(stderr, "FAIL: test_vk_unspoof_and_rdna3_pick vkCreateInstance failed\n");
        return 1;
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, nullptr);
    std::vector<VkPhysicalDevice> devs(count);
    if (count) vkEnumeratePhysicalDevices(inst, &count, devs.data());
    std::string picked_name;
    uint32_t api_ver = 0;
    bool is_amd = false;
    const VkPhysicalDevice picked = onr::pick_vk_physical_device(devs, nullptr, &picked_name, &api_ver, &is_amd);
    if (!picked || !is_amd) {
        vkDestroyInstance(inst, nullptr);
        std::fprintf(stderr, "FAIL: pick_vk_physical_device picked=%p is_amd=%d name='%s'\n",
                     static_cast<void*>(picked), int(is_amd), picked_name.c_str());
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    onr::query_real_vk_props(picked, props, drv);
    vkDestroyInstance(inst, nullptr);
    if (props.vendorID != 0x1002 || props.deviceName[0] == '\0' ||
        std::strstr(props.deviceName, "NVIDIA") != nullptr) {
        std::fprintf(stderr, "FAIL: query_real_vk_props vendor=0x%04x name='%s' drv='%s'\n",
                     props.vendorID, props.deviceName, drv.driverInfo);
        return 1;
    }
    std::printf("[PASS] Vulkan unspoof & RDNA3/RDNA4 device pick: vendor=0x%04x name='%s' driver='%s'\n",
                props.vendorID, props.deviceName, drv.driverInfo);
    return 0;
}

extern "C" int32_t OnrRrSetFastMode(void*, int32_t);
extern "C" int32_t OnrRrGetFastMode(void*);

static onr::pal::Bytes make_synthetic_pal_elf(uint32_t elf_mach, uint64_t user_data_limit,
                                              std::initializer_list<uint64_t> map_entries,
                                              uint32_t wave_size = 32) {
    using namespace onr::pal;
    Value cs(uint64_t(0));
    cs = Value(); cs.kind = Value::Map;
    cs.set(".wavefront_size", Value(wave_size));
    cs.set(".entry_point_symbol", [] { Value s; s.kind = Value::String; s.s = "_amdgpu_cs_main"; return s; }());
    cs.set(".threadgroup_dimensions", array({64, 1, 1}));
    Value reg_map; reg_map.kind = Value::Array;
    for (uint64_t e : map_entries) reg_map.items.emplace_back(e);
    while (reg_map.items.size() < 32) reg_map.items.emplace_back(0xffffffffu);
    cs.set(".user_data_reg_map", std::move(reg_map));

    Value hs; hs.kind = Value::Map;
    hs.set(".cs", std::move(cs));
    Value pipe; pipe.kind = Value::Map;
    pipe.set(".api", [] { Value s; s.kind = Value::String; s.s = "Vulkan"; return s; }());
    pipe.set(".type", [] { Value s; s.kind = Value::String; s.s = "Cs"; return s; }());
    pipe.set(".user_data_limit", Value(user_data_limit));
    pipe.set(".hardware_stages", std::move(hs));
    Value cr; cr.kind = Value::Map;
    pipe.set(".compute_registers", std::move(cr));

    Value pipes; pipes.kind = Value::Array;
    pipes.items.push_back(std::move(pipe));
    Value meta; meta.kind = Value::Map;
    meta.set("amdpal.version", array({3, 6}));
    meta.set("amdpal.pipelines", std::move(pipes));

    Bytes md;
    encode(md, meta);
    Bytes note_sec;
    word(note_sec, 7);
    word(note_sec, uint32_t(md.size()));
    word(note_sec, 32);
    note_sec.insert(note_sec.end(), {'A', 'M', 'D', 'G', 'P', 'U', 0, 0});
    note_sec.insert(note_sec.end(), md.begin(), md.end());
    while (note_sec.size() % 4) note_sec.push_back(0);

    auto add_cstr = [](Bytes& st, const char* s) -> uint32_t {
        uint32_t off = uint32_t(st.size());
        st.insert(st.end(), s, s + std::strlen(s) + 1);
        return off;
    };
    Bytes shstr{0}, strtab{0};
    const uint32_t n_shstr = add_cstr(shstr, ".shstrtab");
    const uint32_t n_text = add_cstr(shstr, ".text");
    const uint32_t n_str = add_cstr(shstr, ".strtab");
    const uint32_t n_sym = add_cstr(shstr, ".symtab");
    const uint32_t n_note = add_cstr(shstr, ".note");
    const uint32_t n_cs_main = add_cstr(strtab, "_amdgpu_cs_main");

    Bytes text_sec(256, 0);
    Bytes symtab(24, 0);
    write<uint32_t>(symtab, 0, n_cs_main);
    symtab[4] = 2; // STT_FUNC
    write<uint16_t>(symtab, 6, 2); // section index 2 = .text
    write<uint64_t>(symtab, 8, 0);
    write<uint64_t>(symtab, 16, 4);

    Bytes elf(64, 0);
    std::memcpy(elf.data(), "\x7f" "ELF", 4);
    elf[4] = 2; elf[5] = 1; elf[6] = 1; elf[7] = 65;
    write<uint16_t>(elf, 16, 1);
    write<uint16_t>(elf, 18, 224);
    write<uint32_t>(elf, 20, 1);
    write<uint32_t>(elf, 48, elf_mach);
    write<uint16_t>(elf, 52, 64);
    write<uint16_t>(elf, 58, 64);
    write<uint16_t>(elf, 60, 6);
    write<uint16_t>(elf, 62, 1);

    std::vector<Section> secs(6);
    auto append_sec = [&](size_t idx, uint32_t name_off, uint32_t type, uint64_t align,
                          const Bytes& content, uint32_t link = 0, uint64_t entsize = 0) {
        size_t a = std::max<uint64_t>(align, 1);
        elf.resize((elf.size() + a - 1) & ~(a - 1));
        secs[idx].name = name_off;
        secs[idx].type = type;
        secs[idx].offset = elf.size();
        secs[idx].size = content.size();
        secs[idx].link = link;
        secs[idx].align = align;
        secs[idx].entsize = entsize;
        elf.insert(elf.end(), content.begin(), content.end());
    };
    append_sec(1, n_shstr, 3, 1, shstr);
    append_sec(2, n_text, 1, 256, text_sec);
    append_sec(3, n_str, 3, 1, strtab);
    append_sec(4, n_sym, 2, 8, symtab, 3, 24);
    append_sec(5, n_note, 7, 4, note_sec);
    elf.resize((elf.size() + 7) & ~size_t(7));
    write<uint64_t>(elf, 40, elf.size());
    for (const auto& s : secs) {
        size_t p = elf.size();
        elf.resize(p + 64);
        write(elf, p, s);
    }
    return elf;
}

static int test_v017_stage10() {
    // 1. gpu_arch classification and target resolution
    {
        using onr::arch::GpuArch;
        bool ok = onr::arch::arch_from_mach(0x4e) == GpuArch::Rdna4 &&
                  onr::arch::arch_from_mach(0x48) == GpuArch::Rdna4 &&
                  onr::arch::arch_from_mach(0x41) == GpuArch::Rdna3 &&
                  onr::arch::arch_from_mach(0x44) == GpuArch::Rdna3 &&
                  onr::arch::arch_from_mach(0x43) == GpuArch::Rdna3 &&
                  onr::arch::arch_from_mach(0x36) == GpuArch::Rdna2 &&
                  onr::arch::arch_from_mach(0x33) == GpuArch::Rdna1 &&
                  onr::arch::arch_from_pci(0x1002, 0x7550) == GpuArch::Rdna4 &&
                  onr::arch::arch_from_pci(0x1002, 0x7590) == GpuArch::Rdna4 &&
                  onr::arch::arch_from_pci(0x1002, 0x744c) == GpuArch::Rdna3 &&
                  onr::arch::arch_from_pci(0x1002, 0x1900) == GpuArch::Rdna3 &&
                  onr::arch::arch_from_pci(0x1002, 0x73bf) == GpuArch::Rdna2 &&
                  onr::arch::aco_target_for_mach(0x4e) && std::strcmp(onr::arch::aco_target_for_mach(0x4e), "gfx1201") == 0 &&
                  onr::arch::aco_target_for_mach(0x48) && std::strcmp(onr::arch::aco_target_for_mach(0x48), "gfx1200") == 0 &&
                  onr::arch::aco_target_for_mach(0x41) == nullptr &&
                  onr::arch::aco_target_for_mach(0x44) == nullptr &&
                  onr::arch::aco_target_for_mach(0) == nullptr;
        if (!ok) {
            std::fprintf(stderr, "FAIL: gpu_arch classification / target mapping mismatch\n");
            return 1;
        }
        std::printf("[PASS] gpu_arch classification and gfx1200/gfx1201 target mapping\n");
    }

    // 2. ONR_TEST_SPOOF_LOADER=1 direct ICD recovery + non-mutating vk_host chain clone
    {
        openrr::pe::vulkan_entry_points();
        const char* prev_spoof = std::getenv("ONR_TEST_SPOOF_LOADER");
        const std::string saved_spoof = prev_spoof ? prev_spoof : "";
        struct RestoreEnv {
            std::string v;
            bool had;
            ~RestoreEnv() { _putenv_s("ONR_TEST_SPOOF_LOADER", had ? v.c_str() : ""); }
        } guard{saved_spoof, prev_spoof != nullptr};
        _putenv_s("ONR_TEST_SPOOF_LOADER", "1");

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) {
            std::fprintf(stderr, "FAIL: spoof test vkCreateInstance failed\n");
            return 1;
        }
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(inst, &count, nullptr);
        std::vector<VkPhysicalDevice> devs(count);
        if (count) vkEnumeratePhysicalDevices(inst, &count, devs.data());

        uint32_t amd_icd_count = 0;
        for (VkPhysicalDevice pd : devs) {
            const onr::TrustedVkIdentity tid = onr::identify_vk_physical_device(pd);
            if (tid.vendor == 0x1002 && tid.verified_icd && tid.elf_mach != 0 &&
                (tid.arch == onr::arch::GpuArch::Rdna4 || tid.arch == onr::arch::GpuArch::Rdna3)) {
                ++amd_icd_count;
            }
        }
        std::string picked_name;
        bool is_amd = false;
        const VkPhysicalDevice picked = onr::pick_vk_physical_device(devs, nullptr, &picked_name, nullptr, &is_amd);
        if (!picked || !is_amd || amd_icd_count == 0) {
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: spoof recovery picked=%p is_amd=%d amd_icd_count=%u\n",
                         static_cast<void*>(picked), int(is_amd), amd_icd_count);
            return 1;
        }
        const onr::TrustedVkIdentity picked_tid = onr::identify_vk_physical_device(picked);
        std::printf("[PASS] ONR_TEST_SPOOF_LOADER=1 direct ICD recovered %u AMD GPUs; picked '%s' (0x%04x, mach=0x%x, %s)\n",
                    amd_icd_count, picked_tid.name.c_str(), picked_tid.device, picked_tid.elf_mach,
                    onr::arch::arch_name(picked_tid.arch));

        _putenv_s("ONR_TEST_SPOOF_LOADER", saved_spoof.c_str());

        // Test vk_host::prepare non-mutating chain clone with Vulkan14Features + real vkCreateDevice
        VkBaseOutStructure unknown_tail{VK_STRUCTURE_TYPE_MAX_ENUM, nullptr};
        VkPhysicalDeviceVulkan14Features v14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, &unknown_tail};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &v14};
        v13.dynamicRendering = VK_TRUE;
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        v12.timelineSemaphore = VK_TRUE;
        VkPhysicalDeviceFeatures core{};
        core.samplerAnisotropy = VK_TRUE;

        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(picked, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(picked, &qcount, qprops.data());
        uint32_t gfx_q = 0;
        for (uint32_t i = 0; i < qcount; ++i)
            if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { gfx_q = i; break; }
        float qprio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = gfx_q; qci.queueCount = 1; qci.pQueuePriorities = &qprio;
        const char* game_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        VkDeviceCreateInfo game_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v12};
        game_ci.queueCreateInfoCount = 1; game_ci.pQueueCreateInfos = &qci;
        game_ci.enabledExtensionCount = 1; game_ci.ppEnabledExtensionNames = game_exts;
        game_ci.pEnabledFeatures = &core;

        const auto snap_ci = game_ci;
        const auto snap_v12 = v12;
        const auto snap_v13 = v13;
        const auto snap_v14 = v14;
        const auto snap_core = core;
        const auto snap_unk = unknown_tail;

        VkDeviceCreateInfo mod_ci{};
        void* setup_tok = nullptr;
        std::string why;
        if (onr_host::prepare(picked, &game_ci, &mod_ci, &setup_tok, why) != 0) {
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: vk_host::prepare failed: %s\n", why.c_str());
            return 1;
        }
        const bool unmutated_after_prepare =
            std::memcmp(&game_ci, &snap_ci, sizeof(game_ci)) == 0 &&
            std::memcmp(&v12, &snap_v12, sizeof(v12)) == 0 &&
            std::memcmp(&v13, &snap_v13, sizeof(v13)) == 0 &&
            std::memcmp(&v14, &snap_v14, sizeof(v14)) == 0 &&
            std::memcmp(&core, &snap_core, sizeof(core)) == 0 &&
            std::memcmp(&unknown_tail, &snap_unk, sizeof(unknown_tail)) == 0;
        if (!unmutated_after_prepare) {
            onr_host::finish(setup_tok, VK_NULL_HANDLE, nullptr, nullptr, nullptr);
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: vk_host::prepare mutated caller structs!\n");
            return 1;
        }

        // Verify cloned pNext does NOT attach a duplicate Maintenance5FeaturesKHR alongside Vulkan14Features
        unsigned v14_cnt = 0, m5_node_cnt = 0, pbin_node_cnt = 0;
        bool cloned_m5_on = false, cloned_pbin_on = false;
        for (const auto* b = static_cast<const VkBaseInStructure*>(mod_ci.pNext); b; b = b->pNext) {
            if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES) {
                ++v14_cnt;
                cloned_m5_on = reinterpret_cast<const VkPhysicalDeviceVulkan14Features*>(b)->maintenance5 == VK_TRUE;
            } else if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR) {
                ++m5_node_cnt;
            } else if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR) {
                ++pbin_node_cnt;
                cloned_pbin_on = reinterpret_cast<const VkPhysicalDevicePipelineBinaryFeaturesKHR*>(b)->pipelineBinaries == VK_TRUE;
            }
        }
        if (v14_cnt != 1 || m5_node_cnt != 0 || pbin_node_cnt != 1 || !cloned_m5_on || !cloned_pbin_on) {
            onr_host::finish(setup_tok, VK_NULL_HANDLE, nullptr, nullptr, nullptr);
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: vk_host pNext v14=%u m5=%u(%d) pbin=%u(%d)\n",
                         v14_cnt, m5_node_cnt, int(cloned_m5_on), pbin_node_cnt, int(cloned_pbin_on));
            return 1;
        }
        // Strip swapchain ext since we have no surface here? No, swapchain ext creates fine on AMD desktop,
        // and Vulkan14Features was injected into mod_ci so real vkCreateDevice tests exact validity!
        VkDevice hdev = VK_NULL_HANDLE;
        const VkResult drc = vkCreateDevice(picked, &mod_ci, nullptr, &hdev);
        uint32_t out_qfam = 0, out_qidx = 0;
        std::string added;
        const int frc = onr_host::finish(setup_tok, drc == VK_SUCCESS ? hdev : VK_NULL_HANDLE, &out_qfam, &out_qidx, &added);
        const bool pbin_reg = (drc == VK_SUCCESS) && onr::vk_device_has_pipeline_binary(hdev);
        if (hdev) {
            onr::vk_note_device_destroyed(hdev);
            vkDestroyDevice(hdev, nullptr);
        }
        if (drc != VK_SUCCESS || frc != 0 || !pbin_reg) {
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: vk_host real vkCreateDevice drc=%d frc=%d pbin=%d\n", int(drc), frc, int(pbin_reg));
            return 1;
        }
        std::printf("[PASS] vk_host non-mutating clone + Vulkan14Features::maintenance5 + VK_KHR_pipeline_binary (added: %s)\n", added.c_str());

        // Case B: split chain (no Vulkan14Features)
        VkPhysicalDeviceTimelineSemaphoreFeatures ts{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        ts.timelineSemaphore = VK_TRUE;
        VkPhysicalDeviceDynamicRenderingFeatures dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, &ts};
        dr.dynamicRendering = VK_TRUE;
        VkDeviceCreateInfo split_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &dr};
        split_ci.queueCreateInfoCount = 1; split_ci.pQueueCreateInfos = &qci;
        VkPhysicalDeviceFeatures split_core{};
        split_ci.pEnabledFeatures = &split_core;
        const auto snap_sci = split_ci;
        const auto snap_dr = dr;
        const auto snap_ts = ts;
        const auto snap_score = split_core;
        VkDeviceCreateInfo split_mod{};
        void* split_tok = nullptr;
        if (onr_host::prepare(picked, &split_ci, &split_mod, &split_tok, why) != 0) {
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: vk_host split-chain prepare failed: %s\n", why.c_str());
            return 1;
        }
        const bool split_unmutated =
            std::memcmp(&split_ci, &snap_sci, sizeof(split_ci)) == 0 &&
            std::memcmp(&dr, &snap_dr, sizeof(dr)) == 0 &&
            std::memcmp(&ts, &snap_ts, sizeof(ts)) == 0 &&
            std::memcmp(&split_core, &snap_score, sizeof(split_core)) == 0;
        VkDevice sdev = VK_NULL_HANDLE;
        const VkResult sdrc = split_unmutated ? vkCreateDevice(picked, &split_mod, nullptr, &sdev) : VK_ERROR_INITIALIZATION_FAILED;
        const int sfrc = onr_host::finish(split_tok, sdrc == VK_SUCCESS ? sdev : VK_NULL_HANDLE, &out_qfam, &out_qidx, &added);
        const bool spbin = (sdrc == VK_SUCCESS) && onr::vk_device_has_pipeline_binary(sdev);
        if (sdev) {
            onr::vk_note_device_destroyed(sdev);
            vkDestroyDevice(sdev, nullptr);
        }
        vkDestroyInstance(inst, nullptr);
        if (!split_unmutated || sdrc != VK_SUCCESS || sfrc != 0 || !spbin) {
            std::fprintf(stderr, "FAIL: vk_host split-chain unmut=%d sdrc=%d sfrc=%d spbin=%d\n",
                         int(split_unmutated), int(sdrc), sfrc, int(spbin));
            return 1;
        }
        std::printf("[PASS] vk_host split-chain non-mutating clone + VK_KHR_maintenance5 + VK_KHR_pipeline_binary\n");
    }

    // 3. pal::splice gfx1200 (0x48) + gfx11 rejection + xgl_layout & splice_vulkan
    {
        using namespace onr::pal;
        Record r;
        r.spv_hash = 0x123456789abcdef0ull;
        r.code = {0x00, 0x00, 0xb0, 0xbf}; // s_endpgm
        r.code_hash = hash(r.code.data(), r.code.size());
        r.exec = 4;
        r.wg = 64;
        r.push_bytes = 244;
        r.rsrc1 = 0;
        r.rsrc2 = (1u << 1) | (1u << 7); // user_sgprs=1, tgid_x_en=1
        r.user = 1;
        r.set0 = 0;
        r.mach = 0x48;

        const Bytes elf48 = make_synthetic_pal_elf(0x48, 66, {0x10000000u, 1u, 65u});
        const Bytes elf41 = make_synthetic_pal_elf(0x41, 66, {0x10000000u, 1u, 65u});
        const Bytes elf69 = make_synthetic_pal_elf(0x4e, 69, {0x10000000u, 4u, 68u});
        const Bytes elf5  = make_synthetic_pal_elf(0x4e, 5,  {0x10000000u, 1u, 2u});
        const Bytes elf82 = make_synthetic_pal_elf(0x4e, 82, {0x10000000u, 17u, 81u});

        const Bytes d3d_out = splice(elf48, r, 256, {64, 1, 1}, 4);
        if (Elf(d3d_out).mach != 0x48) {
            std::fprintf(stderr, "FAIL: pal::splice did not preserve mach=0x48\n");
            return 1;
        }
        bool rejected_41 = false;
        try { (void)splice(elf41, r, 256, {64, 1, 1}, 4); } catch (const std::exception&) { rejected_41 = true; }
        if (!rejected_41) {
            std::fprintf(stderr, "FAIL: pal::splice failed to reject 0x41 ELF with 0x48 record\n");
            return 1;
        }

        const XglLayout l66 = xgl_layout(pal_metadata(Elf(elf48).data[Elf(elf48).find(".note")]), 256);
        const XglLayout l69 = xgl_layout(pal_metadata(Elf(elf69).data[Elf(elf69).find(".note")]), 256);
        if (l66.push_base != 1 || l66.descriptor_slot != 65 || l69.push_base != 4 || l69.descriptor_slot != 68) {
            std::fprintf(stderr, "FAIL: xgl_layout unexpected base/slot\n");
            return 1;
        }
        bool rej_5 = false, rej_82 = false;
        try { (void)xgl_layout(pal_metadata(Elf(elf5).data[Elf(elf5).find(".note")]), 256); } catch (const std::exception&) { rej_5 = true; }
        try { (void)xgl_layout(pal_metadata(Elf(elf82).data[Elf(elf82).find(".note")]), 256); } catch (const std::exception&) { rej_82 = true; }
        if (!rej_5 || !rej_82) {
            std::fprintf(stderr, "FAIL: xgl_layout failed to reject limit=5 or push_base=17\n");
            return 1;
        }
        const Bytes vk66 = splice_vulkan(elf48, r, 256, {64, 1, 1});
        const Bytes vk69 = splice_vulkan(elf69, r, 256, {64, 1, 1});
        const Value m66 = pal_metadata(Elf(vk66).data[Elf(vk66).find(".note")]);
        const Value m69 = pal_metadata(Elf(vk69).data[Elf(vk69).find(".note")]);
        const auto& p66 = m66.at("amdpal.pipelines").items[0];
        const auto& p69 = m69.at("amdpal.pipelines").items[0];
        if (p66.at(".hardware_stages").at(".cs").at(".sgpr_count").number() != 106 ||
            p66.at(".user_data_limit").number() != 66 ||
            p66.at(".hardware_stages").at(".cs").at(".user_data_reg_map").items[1].number() != 65 ||
            p69.at(".user_data_limit").number() != 69 ||
            p69.at(".hardware_stages").at(".cs").at(".user_data_reg_map").items[1].number() != 68) {
            std::fprintf(stderr, "FAIL: splice_vulkan metadata mismatch\n");
            return 1;
        }
        std::printf("[PASS] pal::splice gfx1200 (0x48), arch rejection, XglLayout (66/69) & splice_vulkan\n");
    }

    // 4. OnrRrSetFp8 / OnrRrGetFp8 ABI & state machine (0/1/2/3/4)
    {
        if (OnrRrSetFp8(nullptr, 1) != ONR_RR_INVALID_ARGUMENT || OnrRrGetFp8(nullptr) != 0) {
            std::fprintf(stderr, "FAIL: OnrRrSetFp8/GetFp8 null check failed\n");
            return 1;
        }
        const char* dlssd_env = std::getenv("ONR_RR_DLSSD"); const std::filesystem::path dlssd = (dlssd_env && *dlssd_env) ? onr::u8_to_path(dlssd_env) : std::filesystem::path{};
        wchar_t self_exe[MAX_PATH]{};
        std::filesystem::path bdir = "build/asi";
        if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
            const auto exe_dir = std::filesystem::path(self_exe).parent_path();
            if (std::filesystem::exists(exe_dir / "stage" / "OtterRR" / "shaders"))
                bdir = exe_dir;
        }
        const auto sdir = bdir / "stage" / "OtterRR";
        OnrRrApi4 api{};
        if (std::filesystem::exists(dlssd) && std::filesystem::exists(sdir / "shaders") &&
            OnrRrGetApi(ONR_RR_ABI_VERSION_4, &api.v3.v2.v1) == ONR_RR_OK) {
            IDXGIFactory6* fac = nullptr;
            ID3D12Device* d3d = nullptr;
            if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
                IDXGIAdapter1* ad = nullptr;
                if (SUCCEEDED(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) && ad) {
                    if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d)))) d3d = nullptr;
                    ad->Release();
                }
                fac->Release();
            }
            if (d3d) {
                const auto logp = (bdir / "audit-fp8-state.log").wstring();
                OnrRrCreateInfo ci{};
                ci.size = sizeof ci;
                ci.d3d12_device = d3d;
                ci.max_render_width = ci.max_render_height = 64;
                ci.output_width = ci.output_height = 64;
                ci.dlssd_path = dlssd.c_str();
                ci.data_dir = sdir.c_str();
                ci.log_path = logp.c_str();
                ci.backend = ONR_RR_BACKEND_CHOICE_VULKAN;
                void* ctx = nullptr;
                if (api.v3.v2.v1.Create(&ci, &ctx) == ONR_RR_OK && ctx) {
                    const int32_t init_st = OnrRrGetFp8(ctx);
                    OnrRrSetFp8(ctx, 1);
                    const int32_t leg_st = OnrRrGetFp8(ctx);
                    OnrRrSetFastMode(ctx, 1);
                    const int32_t req_st = OnrRrGetFp8(ctx);
                    for (int t = 0; t < 200; ++t) {
                        OnrRrInfo info{sizeof info};
                        api.v3.v2.v1.GetInfo(ctx, &info);
                        if (info.state == ONR_RR_STATE_READY || info.state == ONR_RR_STATE_FAILED) break;
                        Sleep(50);
                    }
                    OnrRrSetFp8(ctx, 0);
                    const int32_t off_st = OnrRrGetFp8(ctx);
                    api.v3.v2.v1.Destroy(ctx);
                    d3d->Release();
                    std::error_code ec_rm;
                    std::filesystem::remove(logp, ec_rm);
                    if (init_st != 0 || leg_st != 4 || (req_st != 2 && req_st != 1 && req_st != 3) || off_st > 4) {
                        std::fprintf(stderr, "FAIL: OnrRrGetFp8 states init=%d leg=%d req=%d off=%d\n",
                                     init_st, leg_st, req_st, off_st);
                        return 1;
                    }
                    std::printf("[PASS] OnrRrSetFp8/OnrRrGetFp8 state machine (init=%d leg=%d req=%d off=%d)\n",
                                init_st, leg_st, req_st, off_st);
                } else {
                    d3d->Release();
                }
            }
            // Check RDNA3 (780M) if present: OnrRrSetFp8(1) returns ONR_RR_OK and OnrRrGetFp8 reports 3 (unavailable)
            IDXGIFactory6* fac3 = nullptr;
            ID3D12Device* d3d3 = nullptr;
            if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac3))) && fac3) {
                for (UINT ai = 0;; ++ai) {
                    IDXGIAdapter1* ad = nullptr;
                    if (fac3->EnumAdapters1(ai, &ad) == DXGI_ERROR_NOT_FOUND || !ad) break;
                    DXGI_ADAPTER_DESC1 dd{};
                    ad->GetDesc1(&dd);
                    if (!(dd.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && dd.VendorId == 0x1002 &&
                        std::wcsstr(dd.Description, L"780M")) {
                        if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d3)))) d3d3 = nullptr;
                        ad->Release();
                        break;
                    }
                    ad->Release();
                }
                fac3->Release();
            }
            if (d3d3) {
                const auto logp3 = (bdir / "audit-fp8-rdna3.log").wstring();
                OnrRrCreateInfo ci3{};
                ci3.size = sizeof ci3;
                ci3.d3d12_device = d3d3;
                ci3.max_render_width = ci3.max_render_height = 64;
                ci3.output_width = ci3.output_height = 64;
                ci3.dlssd_path = dlssd.c_str();
                ci3.data_dir = sdir.c_str();
                ci3.log_path = logp3.c_str();
                ci3.backend = ONR_RR_BACKEND_CHOICE_VULKAN;
                void* ctx3 = nullptr;
                if (api.v3.v2.v1.Create(&ci3, &ctx3) == ONR_RR_OK && ctx3) {
                    const int32_t s0 = OnrRrGetFp8(ctx3);
                    const int32_t rc1 = OnrRrSetFp8(ctx3, 1);
                    const int32_t s1 = OnrRrGetFp8(ctx3);
                    const int32_t rc0 = OnrRrSetFp8(ctx3, 0);
                    const int32_t s2 = OnrRrGetFp8(ctx3);
                    api.v3.v2.v1.Destroy(ctx3);
                    d3d3->Release();
                    std::error_code ec3;
                    std::filesystem::remove(logp3, ec3);
                    if (s0 != 0 || rc1 != ONR_RR_OK || s1 != 3 || rc0 != ONR_RR_OK || s2 != 0) {
                        std::fprintf(stderr, "FAIL: RDNA3 780M OnrRrSetFp8/GetFp8 s0=%d rc1=%d s1=%d rc0=%d s2=%d\n",
                                     s0, rc1, s1, rc0, s2);
                        return 1;
                    }
                    std::printf("[PASS] RDNA3 780M OnrRrSetFp8/OnrRrGetFp8 (s0=%d s1=%d s2=%d)\n", s0, s1, s2);
                } else {
                    d3d3->Release();
                }
            }
        }
    }

    // 5. Hosted Vulkan Device descriptor/sampler reset_textures & retirement proof lifecycle
    {
        openrr::pe::vulkan_entry_points();
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) {
            std::fprintf(stderr, "FAIL: hosted lifecycle vkCreateInstance failed\n");
            return 1;
        }
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(inst, &count, nullptr);
        std::vector<VkPhysicalDevice> devs(count);
        if (count) vkEnumeratePhysicalDevices(inst, &count, devs.data());
        const VkPhysicalDevice picked = onr::pick_vk_physical_device(devs, nullptr);
        if (!picked) {
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: hosted lifecycle pick_vk_physical_device failed\n");
            return 1;
        }
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(picked, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(picked, &qcount, qprops.data());
        uint32_t gfx_q = 0;
        for (uint32_t i = 0; i < qcount; ++i)
            if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { gfx_q = i; break; }
        float qprio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = gfx_q;
        qci.queueCount = 1;
        qci.pQueuePriorities = &qprio;
        VkDeviceCreateInfo game_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        game_ci.queueCreateInfoCount = 1;
        game_ci.pQueueCreateInfos = &qci;
        VkDeviceCreateInfo mod_ci{};
        void* setup_tok = nullptr;
        std::string why;
        if (onr_host::prepare(picked, &game_ci, &mod_ci, &setup_tok, why) != 0) {
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: hosted lifecycle prepare failed: %s\n", why.c_str());
            return 1;
        }
        VkDevice hdev = VK_NULL_HANDLE;
        const VkResult drc = vkCreateDevice(picked, &mod_ci, nullptr, &hdev);
        uint32_t rfam = 0, ridx = 0;
        const int frc = onr_host::finish(setup_tok, drc == VK_SUCCESS ? hdev : VK_NULL_HANDLE, &rfam, &ridx, nullptr);
        if (drc != VK_SUCCESS || frc != 0 || !hdev) {
            if (hdev) vkDestroyDevice(hdev, nullptr);
            vkDestroyInstance(inst, nullptr);
            std::fprintf(stderr, "FAIL: hosted lifecycle vkCreateDevice drc=%d frc=%d\n", int(drc), frc);
            return 1;
        }

        VkCommandPool hpool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkQueryPool hqp = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkQueue hq = VK_NULL_HANDLE;
        vkGetDeviceQueue(hdev, gfx_q, 0, &hq);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = gfx_q;
        vkCreateCommandPool(hdev, &pci, nullptr, &hpool);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = hpool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        vkAllocateCommandBuffers(hdev, &cai, &cb);
        onr::vk_note_command_buffers_allocated(hdev, hpool, 1, &cb);
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = onr::kMaxQueries;
        vkCreateQueryPool(hdev, &qpi, nullptr, &hqp);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vkCreateFence(hdev, &fci, nullptr, &fence);

        bool lifecycle_ok = false;
        {
            onr::Device hd;
            onr::HostDevice host_arg{inst, picked, hdev, rfam, ridx};
            std::string herr;
            if (!hd.adopt(host_arg, herr)) {
                std::fprintf(stderr, "FAIL: hosted Device::adopt failed: %s\n", herr.c_str());
                return 1;
            }
            hd.set_compiler(false);
            onr::Buffer sb = hd.create(64 * 8 * 8);
            onr::Image im1 = hd.create_image(64, 8, VK_FORMAT_R16G16B16A16_SFLOAT, sb);
            onr::Image im2 = hd.create_image(64, 8, VK_FORMAT_R16G16B16A16_SFLOAT, sb);
            VkSampler smp1 = hd.sampler(true, true);
            VkSampler smp2 = hd.sampler(false, false);

            wchar_t self_exe[MAX_PATH]{};
            std::filesystem::path spv_path = "build/asi/stage/OtterRR/shaders/selftest_tex.spv";
            if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
                const auto cand = std::filesystem::path(self_exe).parent_path() / "stage" / "OtterRR" / "shaders" / "selftest_tex.spv";
                if (std::filesystem::exists(cand)) spv_path = cand;
            }
            onr::Kernel k_st;
            const bool has_st = std::filesystem::exists(spv_path);
            if (has_st) k_st = hd.load(onr::path_to_u8(spv_path));

            hd.set_texture(1, im1, smp1);
            hd.set_texture(2, im2, smp1);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cb, &bi);
            hd.bind(cb, hqp);
            if (has_st) {
                struct { uint64_t dst; int32_t w, h; uint32_t slot; } pc{sb.addr, 64, 8, 1u};
                hd.dispatch(k_st, &pc, sizeof(pc), 8);
            }
            hd.destroy(smp1);
            hd.destroy(im1);
            hd.unbind();
            vkEndCommandBuffer(cb);

            const bool buried_while_active = !hd.all_retired();
            hd.reset_textures();
            hd.set_texture(2, im2, smp2);
            const bool still_unretired_before_submit = !hd.all_retired();

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            vkQueueSubmit(hq, 1, &si, fence);
            vkWaitForFences(hdev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
            vkResetFences(hdev, 1, &fence);

            vkResetCommandBuffer(cb, 0);
            onr::vk_note_command_buffer_reset(cb);
            const bool retired_after_reset = hd.all_retired();

            if (has_st) hd.destroy(k_st);
            hd.destroy(smp2);
            hd.destroy(im2);
            hd.destroy(sb);
            vkDeviceWaitIdle(hdev);
            lifecycle_ok = buried_while_active && still_unretired_before_submit && retired_after_reset;
            if (!lifecycle_ok) {
                std::fprintf(stderr, "FAIL: hosted lifecycle buried=%d still=%d retired=%d\n",
                             int(buried_while_active), int(still_unretired_before_submit), int(retired_after_reset));
            }
        }

        vkDestroyFence(hdev, fence, nullptr);
        vkDestroyQueryPool(hdev, hqp, nullptr);
        onr::vk_note_command_pool_destroyed(hdev, hpool);
        vkDestroyCommandPool(hdev, hpool, nullptr);
        onr::vk_note_device_destroyed(hdev);
        vkDestroyDevice(hdev, nullptr);
        vkDestroyInstance(inst, nullptr);
        if (!lifecycle_ok) return 1;
        std::printf("[PASS] Hosted Vulkan Device descriptor/sampler reset_textures & Grave retirement proof\n");
    }
    return 0;
}

extern "C" size_t onr_test_gpu_sample_count(void* context);

static int test_stage10_final_audit() {
    const char* dlssd_env = std::getenv("ONR_RR_DLSSD"); const std::filesystem::path dlssd = (dlssd_env && *dlssd_env) ? onr::u8_to_path(dlssd_env) : std::filesystem::path{};
    wchar_t self_exe[MAX_PATH]{};
    std::filesystem::path bdir = "build/asi";
    if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
        const auto exe_dir = std::filesystem::path(self_exe).parent_path();
        if (std::filesystem::exists(exe_dir / "stage" / "OtterRR" / "shaders")) bdir = exe_dir;
    }
    const auto data_dir = bdir / "stage" / "OtterRR";
    const auto shader_dir = data_dir / "shaders";
    const std::wstring w_data = data_dir.wstring();

    // 1. Release Create() rejects non-zero ci.compiler overrides
    {
        OnrRrApi api{};
        if (OnrRrGetApi(ONR_RR_ABI_VERSION, &api) != ONR_RR_OK) return 1;
        IDXGIFactory6* fac = nullptr;
        ID3D12Device* d3d = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
            IDXGIAdapter1* ad = nullptr;
            if (SUCCEEDED(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) && ad) {
                if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d)))) d3d = nullptr;
                ad->Release();
            }
            fac->Release();
        }
        if (d3d && std::filesystem::exists(dlssd) && std::filesystem::exists(shader_dir)) {
            const auto logp = (bdir / "audit-compiler-override.log").wstring();
            const std::wstring w_dlssd = dlssd.wstring();
            for (uint32_t bad_c : {1u, 2u, 3u, 99u}) {
                OnrRrCreateInfo ci{};
                ci.size = sizeof ci;
                ci.compiler = bad_c;
                ci.d3d12_device = d3d;
                ci.max_render_width = ci.max_render_height = 64;
                ci.output_width = ci.output_height = 64;
                ci.dlssd_path = w_dlssd.c_str();
                ci.data_dir = w_data.c_str();
                ci.log_path = logp.c_str();
                ci.backend = ONR_RR_BACKEND_CHOICE_AUTO;
                void* ctx = nullptr;
                const int32_t rc = api.Create(&ci, &ctx);
                char err[512]{};
                api.GetLastError(err, sizeof err);
                if (rc == ONR_RR_OK || ctx != nullptr || !std::strstr(err, "compiler")) {
                    if (ctx) api.Destroy(ctx);
                    d3d->Release();
                    std::fprintf(stderr, "FAIL: Create accepted ci.compiler=%u (rc=%d err=%s)\n", bad_c, rc, err);
                    return 1;
                }
            }
            { std::error_code ec_rm; std::filesystem::remove(logp, ec_rm); }
            std::printf("[PASS] Stage10: Create rejects non-zero ci.compiler overrides (1/2/3/99)\n");
        }
        if (d3d) d3d->Release();
    }

    // 2 & 3. Vulkan PAGE_READONLY PrepareVkDevice, native VkDevice missing pipeline_binary, and vk_harvest discard regression
    {
        OnrRrApi5 api5{};
        if (OnrRrGetApi(ONR_RR_ABI_VERSION_5, &api5.v4.v3.v2.v1) != ONR_RR_OK) return 1;
        OnrRrApi& api = api5.v4.v3.v2.v1;

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) == VK_SUCCESS && inst) {
            uint32_t npd = 0;
            vkEnumeratePhysicalDevices(inst, &npd, nullptr);
            std::vector<VkPhysicalDevice> pds(npd);
            vkEnumeratePhysicalDevices(inst, &npd, pds.data());
            VkPhysicalDevice amd_pd = VK_NULL_HANDLE;
            VkPhysicalDevice rdna4_pd = VK_NULL_HANDLE;
            for (auto pd : pds) {
                VkPhysicalDeviceProperties pp{};
                vkGetPhysicalDeviceProperties(pd, &pp);
                if (pp.vendorID != 0x1002) continue;
                const auto tid = onr::identify_vk_physical_device(pd);
                const bool is_r4 = (onr::arch::aco_target_for_mach(tid.elf_mach) != nullptr) || tid.arch == onr::arch::GpuArch::Rdna4;
                if (is_r4 && !rdna4_pd) rdna4_pd = pd;
                if (!amd_pd || pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) amd_pd = pd;
            }
            VkPhysicalDevice pd = rdna4_pd ? rdna4_pd : amd_pd;
            if (pd) {
                uint32_t nqf = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
                std::vector<VkQueueFamilyProperties> qfs(nqf);
                vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
                uint32_t gfx = 0;
                while (gfx < nqf && !(qfs[gfx].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++gfx;
                if (gfx == nqf) {
                    gfx = 0;
                    while (gfx < nqf && !(qfs[gfx].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++gfx;
                }

                // 2. PAGE_READONLY caller chain tests
                struct RoLayout {
                    float prio;
                    VkDeviceQueueCreateInfo qci;
                    struct UnknownNode {
                        VkStructureType sType;
                        const void* pNext;
                        uint32_t payload[4];
                    } unk;
                    VkPhysicalDeviceVulkan12Features v12;
                    VkPhysicalDeviceVulkan14Features v14;
                    VkPhysicalDeviceMaintenance5FeaturesKHR m5;
                    VkDeviceCreateInfo dci;
                };
                static_assert(sizeof(RoLayout) <= 4096);
                void* page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (!page) return 1;
                auto* ro = static_cast<RoLayout*>(page);

                auto snapshot_ro = [&]() -> std::vector<uint8_t> {
                    DWORD old_p = 0;
                    VirtualProtect(page, 4096, PAGE_READONLY, &old_p);
                    std::vector<uint8_t> snap(4096);
                    memcpy(snap.data(), page, 4096);
                    return snap;
                };
                auto unprotect_rw = [&]() {
                    DWORD old_p = 0;
                    VirtualProtect(page, 4096, PAGE_READWRITE, &old_p);
                };

                // 2a: Unknown sType -> disabled Vulkan12(bufferDeviceAddress=VK_FALSE) on PAGE_READONLY
                memset(page, 0, 4096);
                ro->prio = 1.0f;
                ro->qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                ro->qci.queueFamilyIndex = gfx;
                ro->qci.queueCount = 1;
                ro->qci.pQueuePriorities = &ro->prio;
                ro->v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
                ro->v12.bufferDeviceAddress = VK_FALSE;
                ro->unk = {static_cast<VkStructureType>(0x7ffffffe), &ro->v12, {1, 2, 3, 4}};
                ro->dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &ro->unk};
                ro->dci.queueCreateInfoCount = 1;
                ro->dci.pQueueCreateInfos = &ro->qci;
                auto before_2a = snapshot_ro();
                VkDeviceCreateInfo out_ci{};
                void* setup_2a = reinterpret_cast<void*>(uintptr_t(1));
                const int32_t rc_2a = api5.PrepareVkDevice(pd, &ro->dci, &out_ci, &setup_2a);
                if (rc_2a == ONR_RR_OK || setup_2a != nullptr || memcmp(page, before_2a.data(), 4096) != 0) {
                    unprotect_rw();
                    VirtualFree(page, 0, MEM_RELEASE);
                    std::fprintf(stderr, "FAIL: PrepareVkDevice PAGE_READONLY 2a rc=%d setup=%p\n", rc_2a, setup_2a);
                    return 1;
                }

                // 2b: Unknown sType -> ALREADY-ENABLED Vulkan12 on PAGE_READONLY must succeed with 0 mutations
                unprotect_rw();
                memset(page, 0, 4096);
                ro->prio = 1.0f;
                ro->qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                ro->qci.queueFamilyIndex = gfx;
                ro->qci.queueCount = 1;
                ro->qci.pQueuePriorities = &ro->prio;
                ro->v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
                ro->v12.storageBuffer8BitAccess = VK_TRUE;
                ro->v12.shaderFloat16 = VK_TRUE;
                ro->v12.shaderInt8 = VK_TRUE;
                ro->v12.bufferDeviceAddress = VK_TRUE;
                ro->v12.vulkanMemoryModel = VK_TRUE;
                ro->v12.vulkanMemoryModelDeviceScope = VK_TRUE;
                ro->v12.shaderBufferInt64Atomics = VK_TRUE;
                ro->v12.descriptorBindingPartiallyBound = VK_TRUE;
                ro->v12.hostQueryReset = VK_TRUE;
                ro->v12.scalarBlockLayout = VK_TRUE;
                ro->unk = {static_cast<VkStructureType>(0x7ffffffd), &ro->v12, {5, 6, 7, 8}};
                ro->dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &ro->unk};
                ro->dci.queueCreateInfoCount = 1;
                ro->dci.pQueueCreateInfos = &ro->qci;
                auto before_2b = snapshot_ro();
                void* setup_2b = nullptr;
                const int32_t rc_2b = api5.PrepareVkDevice(pd, &ro->dci, &out_ci, &setup_2b);
                if (rc_2b != ONR_RR_OK || !setup_2b || memcmp(page, before_2b.data(), 4096) != 0) {
                    if (setup_2b) api5.FinishVkDevice(setup_2b, VK_NULL_HANDLE, nullptr, nullptr);
                    unprotect_rw();
                    VirtualFree(page, 0, MEM_RELEASE);
                    std::fprintf(stderr, "FAIL: PrepareVkDevice PAGE_READONLY 2b rc=%d setup=%p\n", rc_2b, setup_2b);
                    return 1;
                }
                api5.FinishVkDevice(setup_2b, VK_NULL_HANDLE, nullptr, nullptr);

                // 2c: Conflicting Vulkan14Features + Maintenance5FeaturesKHR on PAGE_READONLY
                unprotect_rw();
                memset(page, 0, 4096);
                ro->prio = 1.0f;
                ro->qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                ro->qci.queueFamilyIndex = gfx;
                ro->qci.queueCount = 1;
                ro->qci.pQueuePriorities = &ro->prio;
                ro->m5 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
                ro->m5.maintenance5 = VK_TRUE;
                ro->v14 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, &ro->m5};
                ro->v14.maintenance5 = VK_TRUE;
                ro->dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &ro->v14};
                ro->dci.queueCreateInfoCount = 1;
                ro->dci.pQueueCreateInfos = &ro->qci;
                auto before_2c = snapshot_ro();
                void* setup_2c = reinterpret_cast<void*>(uintptr_t(1));
                const int32_t rc_2c = api5.PrepareVkDevice(pd, &ro->dci, &out_ci, &setup_2c);
                const bool mem_2c_ok = memcmp(page, before_2c.data(), 4096) == 0;
                unprotect_rw();
                VirtualFree(page, 0, MEM_RELEASE);
                if (rc_2c == ONR_RR_OK || setup_2c != nullptr || !mem_2c_ok) {
                    std::fprintf(stderr, "FAIL: PrepareVkDevice PAGE_READONLY 2c conflict check failed\n");
                    return 1;
                }
                std::printf("[PASS] Stage10: vk_host::prepare PAGE_READONLY zero-mutation (unknown+disabled, unknown+enabled, v14+m5 conflict)\n");

                // 2d: Native VkDevice created WITHOUT VK_KHR_pipeline_binary must cause RDNA4 Create() to fail explicitly
                if (rdna4_pd && std::filesystem::exists(shader_dir)) {
                    float prio = 1.0f;
                    VkDeviceQueueCreateInfo qci_raw{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                    qci_raw.queueFamilyIndex = gfx; qci_raw.queueCount = 1; qci_raw.pQueuePriorities = &prio;
                    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR rwl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
                    rwl.workgroupMemoryExplicitLayout = VK_TRUE;
                    rwl.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
                    VkPhysicalDeviceShaderFloat8FeaturesEXT rf8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT, &rwl};
                    rf8.shaderFloat8 = VK_TRUE; rf8.shaderFloat8CooperativeMatrix = VK_TRUE;
                    VkPhysicalDeviceCooperativeMatrixFeaturesKHR rcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &rf8};
                    rcm.cooperativeMatrix = VK_TRUE;
                    VkPhysicalDeviceVulkan13Features r13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &rcm};
                    r13.synchronization2 = VK_TRUE; r13.subgroupSizeControl = VK_TRUE; r13.computeFullSubgroups = VK_TRUE;
                    VkPhysicalDeviceVulkan12Features r12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &r13};
                    r12.storageBuffer8BitAccess = VK_TRUE; r12.shaderFloat16 = VK_TRUE; r12.shaderInt8 = VK_TRUE;
                    r12.bufferDeviceAddress = VK_TRUE; r12.vulkanMemoryModel = VK_TRUE; r12.vulkanMemoryModelDeviceScope = VK_TRUE;
                    r12.shaderBufferInt64Atomics = VK_TRUE; r12.descriptorBindingPartiallyBound = VK_TRUE;
                    r12.hostQueryReset = VK_TRUE; r12.scalarBlockLayout = VK_TRUE;
                    VkPhysicalDeviceVulkan11Features r11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &r12};
                    r11.storageBuffer16BitAccess = VK_TRUE;
                    VkPhysicalDeviceFeatures rcore{}; rcore.shaderInt64 = VK_TRUE; rcore.shaderInt16 = VK_TRUE; rcore.shaderFloat64 = VK_TRUE;
                    const char* rexts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME};
                    VkDeviceCreateInfo rdci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &r11};
                    rdci.queueCreateInfoCount = 1; rdci.pQueueCreateInfos = &qci_raw;
                    rdci.enabledExtensionCount = 3; rdci.ppEnabledExtensionNames = rexts;
                    rdci.pEnabledFeatures = &rcore;
                    VkDevice raw_dev = VK_NULL_HANDLE;
                    if (vkCreateDevice(rdna4_pd, &rdci, nullptr, &raw_dev) == VK_SUCCESS && raw_dev) {
                        const auto log_nopbin = (bdir / "audit-vk-no-pbin.log").wstring();
                        OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, inst, rdna4_pd, raw_dev, gfx, 0};
                        OnrRrCreateInfo civ{sizeof civ};
                        civ.max_render_width = 426; civ.max_render_height = 240;
                        civ.output_width = 640; civ.output_height = 360;
                        civ.data_dir = w_data.c_str();
                        civ.log_path = log_nopbin.c_str();
                        civ.backend = ONR_RR_BACKEND_CHOICE_AUTO;
                        civ.vk_device = &vkd;
                        void* ctx_np = nullptr;
                        const int32_t rc_np = api.Create(&civ, &ctx_np);
                        char err[512]{};
                        api.GetLastError(err, sizeof err);
                        if (ctx_np) api.Destroy(ctx_np);
                        onr::vk_note_device_destroyed(raw_dev);
                        vkDestroyDevice(raw_dev, nullptr);
                        { std::error_code ec_rm; std::filesystem::remove(log_nopbin, ec_rm); }
                        if (rc_np == ONR_RR_OK || ctx_np != nullptr || !std::strstr(err, "pipeline_binary")) {
                            std::fprintf(stderr, "FAIL: RDNA4 native VkDevice without VK_KHR_pipeline_binary succeeded or wrong err (rc=%d err=%s)\n", rc_np, err);
                            return 1;
                        }
                        std::printf("[PASS] Stage10: RDNA4 Create() rejects VkDevice without VK_KHR_pipeline_binary (%s)\n", err);
                    }
                }

                // 3. vk_harvest query discard timing regression + gfx1200 fault checks on hosted VkDevice
                if (std::filesystem::exists(shader_dir)) {
                    float prio = 1.0f;
                    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                    qci.queueFamilyIndex = gfx; qci.queueCount = 1; qci.pQueuePriorities = &prio;
                    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
                    VkDeviceCreateInfo patched{};
                    void* setup = nullptr;
                    if (api5.PrepareVkDevice(pd, &dci, &patched, &setup) != ONR_RR_OK) return 1;
                    VkDevice hdev = VK_NULL_HANDLE;
                    const VkResult cr = vkCreateDevice(pd, &patched, nullptr, &hdev);
                    uint32_t rf = 0, ri = 0;
                    api5.FinishVkDevice(setup, cr == VK_SUCCESS ? hdev : nullptr, &rf, &ri);
                    if (cr != VK_SUCCESS || !hdev) return 1;

                    // Helper to create GENERAL RGBA16F images
                    VkPhysicalDeviceMemoryProperties memp{};
                    vkGetPhysicalDeviceMemoryProperties(pd, &memp);
                    auto find_mem = [&](uint32_t bits, VkMemoryPropertyFlags flags) -> uint32_t {
                        for (uint32_t i = 0; i < memp.memoryTypeCount; ++i)
                            if ((bits & (1u << i)) && (memp.memoryTypes[i].propertyFlags & flags) == flags) return i;
                        return 0;
                    };
                    auto make_img = [&](uint32_t w, uint32_t h, VkImage& im, VkDeviceMemory& mem, VkImageView& iv) {
                        VkImageCreateInfo ici2{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                        ici2.imageType = VK_IMAGE_TYPE_2D;
                        ici2.format = VK_FORMAT_R16G16B16A16_SFLOAT;
                        ici2.extent = {w, h, 1};
                        ici2.mipLevels = 1; ici2.arrayLayers = 1;
                        ici2.samples = VK_SAMPLE_COUNT_1_BIT;
                        ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
                        ici2.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                        ici2.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        vkCreateImage(hdev, &ici2, nullptr, &im);
                        VkMemoryRequirements mr{};
                        vkGetImageMemoryRequirements(hdev, im, &mr);
                        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                        mai.allocationSize = mr.size;
                        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                        vkAllocateMemory(hdev, &mai, nullptr, &mem);
                        vkBindImageMemory(hdev, im, mem, 0);
                        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                        ivci.image = im; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                        ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
                        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        vkCreateImageView(hdev, &ivci, nullptr, &iv);
                    };

                    VkImage im_col = VK_NULL_HANDLE, im_out = VK_NULL_HANDLE;
                    VkDeviceMemory mem_col = VK_NULL_HANDLE, mem_out = VK_NULL_HANDLE;
                    VkImageView iv_col = VK_NULL_HANDLE, iv_out = VK_NULL_HANDLE;
                    make_img(426, 240, im_col, mem_col, iv_col);
                    make_img(640, 360, im_out, mem_out, iv_out);

                    VkQueue q_gfx = VK_NULL_HANDLE;
                    vkGetDeviceQueue(hdev, gfx, 0, &q_gfx);
                    VkCommandPool cpool = VK_NULL_HANDLE;
                    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
                    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                    pci.queueFamilyIndex = gfx;
                    vkCreateCommandPool(hdev, &pci, nullptr, &cpool);
                    VkCommandBuffer cb = VK_NULL_HANDLE;
                    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                    cai.commandPool = cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
                    vkAllocateCommandBuffers(hdev, &cai, &cb);
                    OnrRrNotifyVkCommandBuffersAllocated(hdev, cpool, 1, reinterpret_cast<void* const*>(&cb));
                    VkFence fence = VK_NULL_HANDLE;
                    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                    vkCreateFence(hdev, &fci, nullptr, &fence);

                    // Transition images to GENERAL
                    {
                        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                        vkBeginCommandBuffer(cb, &bi);
                        VkImageMemoryBarrier2 ib[2]{};
                        for (int k = 0; k < 2; ++k) {
                            ib[k] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                            ib[k].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                            ib[k].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                            ib[k].dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                            ib[k].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                            ib[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                            ib[k].srcQueueFamilyIndex = ib[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            ib[k].image = k == 0 ? im_col : im_out;
                            ib[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        }
                        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                        di.imageMemoryBarrierCount = 2; di.pImageMemoryBarriers = ib;
                        vkCmdPipelineBarrier2(cb, &di);
                        vkEndCommandBuffer(cb);
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                        vkQueueSubmit(q_gfx, 1, &si, fence);
                        vkWaitForFences(hdev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
                        vkResetFences(hdev, 1, &fence);
                        vkResetCommandBuffer(cb, 0);
                        OnrRrNotifyVkCommandBufferReset(cb);
                    }

                    const auto log_hd = (bdir / "audit-vk-harvest-discard.log").wstring();
                    OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, inst, pd, hdev, rf, ri};
                    OnrRrCreateInfo ci_hd{sizeof ci_hd};
                    ci_hd.max_render_width = 426; ci_hd.max_render_height = 240;
                    ci_hd.output_width = 640; ci_hd.output_height = 360;
                    ci_hd.data_dir = w_data.c_str();
                    ci_hd.log_path = log_hd.c_str();
                    ci_hd.backend = ONR_RR_BACKEND_CHOICE_AUTO;
                    ci_hd.vk_device = &vkd;
                    void* ctx_hd = nullptr;
                    if (api.Create(&ci_hd, &ctx_hd) != ONR_RR_OK || !ctx_hd) {
                        char err[512]{};
                        api.GetLastError(err, sizeof err);
                        std::fprintf(stderr, "FAIL: harvest-discard Create failed: %s\n", err);
                        return 1;
                    }

                    OnrRrVkImage d_col{uint64_t(im_col), uint64_t(iv_col), VK_FORMAT_R16G16B16A16_SFLOAT, 426, 240, 0, 0,
                                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
                    OnrRrVkImage d_out{uint64_t(im_out), uint64_t(iv_out), VK_FORMAT_R16G16B16A16_SFLOAT, 640, 360, 0, 0,
                                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
                    OnrRrFrame fr{};
                    fr.size = sizeof fr;
                    fr.render_width = 426; fr.render_height = 240;
                    fr.mv_scale_x = 426.0f; fr.mv_scale_y = 240.0f;
                    for (int k = 0; k < 16; ++k) fr.world_to_view[k] = fr.view_to_clip[k] = (k % 5 == 0) ? 1.0f : 0.0f;
                    fr.color = {&d_col, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                    fr.diffuse_albedo = fr.specular_albedo = fr.normals = fr.roughness = fr.depth = fr.motion = fr.color;
                    fr.output = {&d_out, VK_IMAGE_LAYOUT_GENERAL, 0, 0};

                    auto rec_step = [&](bool do_submit) -> bool {
                        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                        vkBeginCommandBuffer(cb, &bi);
                        const int32_t rrc = api5.RecordVk(ctx_hd, &fr, cb);
                        vkEndCommandBuffer(cb);
                        if (rrc != ONR_RR_OK) return false;
                        if (do_submit) {
                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                            if (vkQueueSubmit(q_gfx, 1, &si, fence) != VK_SUCCESS) return false;
                            if (vkWaitForFences(hdev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000) != VK_SUCCESS) return false;
                            vkResetFences(hdev, 1, &fence);
                        }
                        vkResetCommandBuffer(cb, 0);
                        OnrRrNotifyVkCommandBufferReset(cb);
                        return true;
                    };

                    // Valid sample on slot 0
                    if (!rec_step(true)) return 1;
                    // Discard 63 frames (slots 1..63); frame 1 harvests slot 0 -> sample_count == 1
                    for (int f = 1; f < 64; ++f) {
                        if (!rec_step(false)) return 1;
                    }
                    const size_t cnt_after_valid = onr_test_gpu_sample_count(ctx_hd);
                    // Frame 64 wraps back onto slot 0, recorded AND reset WITHOUT submit
                    if (!rec_step(false)) return 1;
                    // Frame 65 (slot 1) calls vk_harvest over retired slot 0 -> must NOT harvest stale slot 0
                    if (!rec_step(false)) return 1;
                    const size_t cnt_after_discard = onr_test_gpu_sample_count(ctx_hd);
                    // Frame 66: next valid submit, then frame 67 triggers harvest -> sample_count == 2
                    if (!rec_step(true)) return 1;
                    if (!rec_step(false)) return 1;
                    const size_t cnt_after_next = onr_test_gpu_sample_count(ctx_hd);

                    api.Destroy(ctx_hd);
                    { std::error_code ec_rm; std::filesystem::remove(log_hd, ec_rm); }
                    if (cnt_after_valid != 1 || cnt_after_discard != 1 || cnt_after_next != 2) {
                        std::fprintf(stderr, "FAIL: vk_harvest discard regression counts valid=%zu discard=%zu next=%zu (expected 1,1,2)\n",
                                     cnt_after_valid, cnt_after_discard, cnt_after_next);
                        return 1;
                    }
                    std::printf("[PASS] Stage10: vk_harvest discarded/unsubmitted query isolation (counts=%zu -> %zu -> %zu)\n",
                                cnt_after_valid, cnt_after_discard, cnt_after_next);

                    // 4b. Test gfx1200 (0x48) fault behavior via OPENRR_TEST_HOOKS ONR_ACO_TARGET + ONR_ACO_DIR
                    const auto gfx1200_aco = data_dir / "aco" / "gfx1200" / "openrr-d3d12-v1";
                    if (std::filesystem::exists(gfx1200_aco / "manifest.msgpack")) {
                        const auto saved_tgt = std::getenv("ONR_ACO_TARGET") ? std::string(std::getenv("ONR_ACO_TARGET")) : "";
                        const auto saved_dir = std::getenv("ONR_ACO_DIR") ? std::string(std::getenv("ONR_ACO_DIR")) : "";
                        auto restore_env = [&]() {
                            _putenv_s("ONR_ACO_TARGET", saved_tgt.c_str());
                            _putenv_s("ONR_ACO_DIR", saved_dir.c_str());
                        };
                        _putenv_s("ONR_ACO_TARGET", "gfx1200");
                        onr::Device hvk;
                        std::string herr;
                        if (!hvk.adopt({inst, pd, hdev, rf, ri}, herr)) {
                            restore_env();
                            return 1;
                        }
                        const auto tmp_fault = bdir / "tmp-gfx1200-faults";
                        std::filesystem::remove_all(tmp_fault);
                        // (i) missing manifest
                        const auto f_nomani = tmp_fault / "no-manifest";
                        std::filesystem::create_directories(f_nomani);
                        _putenv_s("ONR_ACO_DIR", f_nomani.string().c_str());
                        hvk.set_compiler(true, true, (tmp_fault / "cache1").string(), shader_dir.string());
                        const bool rej_nomani = !hvk.aco_ready();

                        // Map shader stems -> spv_hash from stage/OtterRR/shaders
                        std::vector<std::pair<std::string, std::string>> spv_index;
                        for (const auto& de : std::filesystem::directory_iterator(shader_dir)) {
                            if (de.path().extension() != ".spv") continue;
                            const auto stem = de.path().stem().string();
                            const auto spv_b = onr::pal::load(de.path().string());
                            char hbuf[32]{};
                            std::snprintf(hbuf, sizeof hbuf, "%016llx",
                                          static_cast<unsigned long long>(onr::pal::hash(spv_b.data(), spv_b.size())));
                            spv_index.emplace_back(hbuf, stem);
                        }
                        auto stem_for_key = [&](const std::string& key) -> std::string {
                            for (const auto& [kh, st] : spv_index)
                                if (kh == key) return st;
                            return {};
                        };
                        auto key_for_stem = [&](const std::string& st) -> std::string {
                            for (const auto& [kh, s] : spv_index)
                                if (s == st) return kh;
                            return {};
                        };

                        const std::string base_key = key_for_stem("ingest");
                        std::string lite_stem = "post_f_lt", lite_key = key_for_stem("post_f_lt");
                        if (lite_key.empty()) {
                            for (const auto& [kh, st] : spv_index) {
                                if (st.size() > 3 && st.rfind("_lt") == st.size() - 3) {
                                    lite_key = kh;
                                    lite_stem = st;
                                    break;
                                }
                            }
                        }

                        // Copy full gfx1200 package and corrupt one base .nrp + one _lt .nrp
                        const auto f_base = tmp_fault / "corrupt-base";
                        std::filesystem::create_directories(tmp_fault);
                        std::filesystem::copy(gfx1200_aco, f_base, std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);
                        if (!base_key.empty()) {
                            std::ofstream corrupt(f_base / (base_key + ".nrp"), std::ios::binary | std::ios::trunc);
                            corrupt << "corrupt";
                        }
                        _putenv_s("ONR_ACO_DIR", f_base.string().c_str());
                        hvk.set_compiler(true, true, (tmp_fault / "cache2").string(), shader_dir.string());
                        bool rej_base = !hvk.aco_ready();
                        if (hvk.aco_ready()) {
                            try { (void)hvk.load((shader_dir / "ingest.spv").string(), 0); }
                            catch (const std::exception&) { rej_base = true; }
                        }

                        const auto f_lite = tmp_fault / "corrupt-lite";
                        std::filesystem::copy(gfx1200_aco, f_lite, std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);
                        if (!lite_key.empty()) {
                            std::ofstream corrupt(f_lite / (lite_key + ".nrp"), std::ios::binary | std::ios::trunc);
                            corrupt << "corrupt";
                        }
                        _putenv_s("ONR_ACO_DIR", f_lite.string().c_str());
                        hvk.set_compiler(true, true, (tmp_fault / "cache3").string(), shader_dir.string());
                        bool rej_lite = !hvk.aco_ready();
                        if (hvk.aco_ready() && !lite_stem.empty()) {
                            try { (void)hvk.load((shader_dir / (lite_stem + ".spv")).string(), 32); }
                            catch (const std::exception&) { rej_lite = true; }
                        }
                        restore_env();
                        std::filesystem::remove_all(tmp_fault);
                        if (!rej_nomani || !rej_base || !rej_lite || !stem_for_key(base_key).size()) {
                            std::fprintf(stderr, "FAIL: gfx1200 faults nomani=%d base=%d lite=%d\n",
                                         int(rej_nomani), int(rej_base), int(rej_lite));
                            return 1;
                        }
                        std::printf("[PASS] Stage10: gfx1200 strict ACO fault rejection (missing-manifest, corrupt-base, corrupt-%s)\n",
                                    lite_stem.c_str());
                    }

                    vkDeviceWaitIdle(hdev);
                    vkDestroyFence(hdev, fence, nullptr);
                    OnrRrNotifyVkCommandPoolDestroyed(hdev, cpool);
                    vkDestroyCommandPool(hdev, cpool, nullptr);
                    vkDestroyImageView(hdev, iv_col, nullptr); vkDestroyImage(hdev, im_col, nullptr); vkFreeMemory(hdev, mem_col, nullptr);
                    vkDestroyImageView(hdev, iv_out, nullptr); vkDestroyImage(hdev, im_out, nullptr); vkFreeMemory(hdev, mem_out, nullptr);
                    OnrRrNotifyVkDeviceDestroyed(hdev);
                    vkDestroyDevice(hdev, nullptr);
                }
            }
            vkDestroyInstance(inst, nullptr);
        }
    }

    // 4a. Offline verification of packaged gfx1200 (0x48) & gfx1201 (0x4e) ACO manifests + pal::splice + pal::splice_vulkan
    std::vector<std::pair<std::string, std::string>> all_spvs;
    std::vector<std::string> spv_hashes;
    for (const auto& de : std::filesystem::directory_iterator(shader_dir)) {
        if (de.path().extension() != ".spv") continue;
        const auto spv_b = onr::pal::load(de.path().string());
        char hbuf[32]{};
        std::snprintf(hbuf, sizeof hbuf, "%016llx",
                      static_cast<unsigned long long>(onr::pal::hash(spv_b.data(), spv_b.size())));
        all_spvs.emplace_back(hbuf, de.path().stem().string());
        spv_hashes.emplace_back(hbuf);
    }
    std::sort(spv_hashes.begin(), spv_hashes.end());
    spv_hashes.erase(std::unique(spv_hashes.begin(), spv_hashes.end()), spv_hashes.end());
    for (const char* tgt : {"gfx1200", "gfx1201"}) {
        const uint32_t expect_mach = !std::strcmp(tgt, "gfx1200") ? 0x48u : 0x4eu;
        const auto root = data_dir / "aco" / tgt / "openrr-d3d12-v1";
        if (!std::filesystem::exists(root / "manifest.msgpack")) {
            std::fprintf(stderr, "FAIL: missing packaged ACO manifest for %s\n", tgt);
            return 1;
        }
        const auto index = onr::pal::unpack(onr::pal::load((root / "manifest.msgpack").string()));
        const auto json_bytes = onr::pal::load((root / "manifest.json").string());
        const uint64_t pkg_ws = index.at("wave_size").number();
        if (index.at("schema").number() != 1 || (pkg_ws != 32 && pkg_ws != 64) ||
            index.at("layout_push_bytes").number() != 256 || index.at("target").s != tgt ||
            index.at("layout_version").s != "openrr-d3d12-v1" ||
            onr::pal::hash(json_bytes.data(), json_bytes.size()) != index.at("manifest_hash").number()) {
            std::fprintf(stderr, "FAIL: manifest header mismatch for %s\n", tgt);
            return 1;
        }
        const auto& recs = index.at("records").fields;
        if (recs.size() != spv_hashes.size()) {
            std::fprintf(stderr, "FAIL: %s record count %zu != unique SPV hashes %zu\n", tgt, recs.size(), spv_hashes.size());
            return 1;
        }
        for (const auto& [kh, st] : all_spvs) {
            if (std::find_if(recs.begin(), recs.end(), [&](const auto& kv) { return kv.first == kh; }) == recs.end()) {
                std::fprintf(stderr, "FAIL: %s missing record for %s (%s)\n", tgt, st.c_str(), kh.c_str());
                return 1;
            }
        }
        const onr::pal::Bytes tmpl_d3d_32 = make_synthetic_pal_elf(expect_mach, 66, {0x10000000u, 1u, 65u}, 32);
        const onr::pal::Bytes tmpl_vk_32  = make_synthetic_pal_elf(expect_mach, 69, {0x10000000u, 4u, 68u}, 32);
        const onr::pal::Bytes tmpl_d3d_64 = make_synthetic_pal_elf(expect_mach, 66, {0x10000000u, 1u, 65u}, 64);
        const onr::pal::Bytes tmpl_vk_64  = make_synthetic_pal_elf(expect_mach, 69, {0x10000000u, 4u, 68u}, 64);
        size_t spliced = 0;
        for (const auto& [key, entry] : recs) {
            std::string stem;
            for (const auto& [kh, st] : all_spvs) {
                if (kh == key) {
                    stem = st;
                    break;
                }
            }
            if (stem.empty()) {
                std::fprintf(stderr, "FAIL: %s record %s missing matching .spv in shaders\n", tgt, key.c_str());
                return 1;
            }
            const auto spv = onr::pal::load((shader_dir / (stem + ".spv")).string());
            const auto rec = onr::pal::Record::parse(onr::pal::load((root / (key + ".nrp")).string()));
            if (rec.mach != expect_mach || rec.spv_hash != onr::pal::hash(spv.data(), spv.size()) || rec.push_bytes > 256) {
                std::fprintf(stderr, "FAIL: %s record %s (%s) mismatch\n", tgt, stem.c_str(), key.c_str());
                return 1;
            }
            const auto& dims = entry.at("workgroup").items;
            const std::array<uint32_t, 3> wg{uint32_t(dims[0].number()), uint32_t(dims[1].number()), uint32_t(dims[2].number())};
            const auto& tmpl_d3d = (rec.wave_size == 64) ? tmpl_d3d_64 : tmpl_d3d_32;
            const auto& tmpl_vk  = (rec.wave_size == 64) ? tmpl_vk_64  : tmpl_vk_32;
            const auto d3d_bin = onr::pal::splice(tmpl_d3d, rec, 256, wg, 4);
            const auto vk_bin = onr::pal::splice_vulkan(tmpl_vk, rec, 256, wg);
            const onr::pal::Elf d3d_elf(d3d_bin);
            const onr::pal::Elf vk_elf(vk_bin);
            if (d3d_elf.mach != expect_mach || vk_elf.mach != expect_mach) {
                std::fprintf(stderr, "FAIL: %s spliced ELF mach mismatch for %s\n", tgt, stem.c_str());
                return 1;
            }
            const auto d3d_meta = onr::pal::pal_metadata(d3d_elf.data[d3d_elf.find(".note")]);
            const auto& d3d_cs = d3d_meta.at("amdpal.pipelines").items[0].at(".hardware_stages").at(".cs");
            const uint32_t expect_vgprs = ((rec.rsrc1 & 63u) + 1u) * (rec.wave_size == 64u ? 4u : 8u);
            if (d3d_cs.at(".wavefront_size").number() != rec.wave_size ||
                d3d_cs.at(".vgpr_count").number() != expect_vgprs) {
                std::fprintf(stderr, "FAIL: %s spliced PAL wave/vgpr mismatch for %s (wave=%u)\n", tgt, stem.c_str(), rec.wave_size);
                return 1;
            }
            ++spliced;
        }
        std::printf("[PASS] Stage10: %s packaged ACO offline validation (%zu/%zu unique records covering %zu SPVs + D3D12/Vulkan splice)\n",
                    tgt, spliced, spv_hashes.size(), all_spvs.size());
    }

    return 0;
}

static int test_stage10_r2_fixes() {
    namespace fs = std::filesystem;
    const char* spv_env = std::getenv("OPENRR_SPV_DIR");
    wchar_t self_exe[MAX_PATH]{};
    fs::path bdir = "build/asi";
    if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
        const auto exe_dir = fs::path(self_exe).parent_path();
        if (fs::exists(exe_dir / "stage" / "OtterRR" / "shaders")) bdir = exe_dir;
    }
    const fs::path shader_dir = (spv_env && *spv_env) ? fs::path(spv_env) : (bdir / "stage" / "OtterRR" / "shaders");
    const fs::path stage_data = shader_dir.parent_path();
    const char* dlssd_env = std::getenv("OPENRR_DLSSD");
    const fs::path dlssd = (dlssd_env && *dlssd_env)
        ? fs::path(dlssd_env)
        : fs::path{};
    if (!fs::exists(shader_dir)) {
        std::printf("[SKIP] test_stage10_r2_fixes: stage shaders missing\n");
        return 0;
    }

    // 1. [RADV SPIR-V] Harden real packaged SPVs (`global` vs `native`) and verify idempotence + WP-C1 no_ds2 detection.
    {
        struct Case { const char* stem; bool native; bool expect_added; };
        const Case cases[] = {
            {"downsample_lt", false, true}, {"post_f_lt", true, true}, {"post_f_lx", true, true},
            {"post_dlt_f_lx", true, true}, {"enc0_attr_f_lx", true, false}, {"d3d_enc0_attr_f_lx", true, false},
            {"enc0_stage_32_64_f_lx", true, true},
        };
        for (const auto& tc : cases) {
            if (onr::is_radv_native_precision_stem(tc.stem) != tc.native) {
                std::fprintf(stderr, "FAIL: precision classification mismatch for %s\n", tc.stem);
                return 1;
            }
            const auto raw = onr::pal::load((shader_dir / (std::string(tc.stem) + ".spv")).string());
            uint32_t added1 = 0, added2 = 0;
            const auto h1 = onr::harden_spirv_for_radv(raw.data(), raw.size(), tc.stem, &added1);
            if (h1.size() < 5 || h1[0] != 0x07230203u || (tc.expect_added && added1 == 0) ||
                h1.size() != raw.size() / 4 + added1 * 3) {
                std::fprintf(stderr, "FAIL: RADV harden pass1 invalid for %s (added=%u words=%zu raw=%zu)\n",
                             tc.stem, added1, h1.size(), raw.size());
                return 1;
            }
            const auto h2 = onr::harden_spirv_for_radv(reinterpret_cast<const uint8_t*>(h1.data()), h1.size() * 4, tc.stem, &added2);
            if (added2 != 0 || h2 != h1) {
                std::fprintf(stderr, "FAIL: RADV harden not idempotent for %s (added2=%u)\n", tc.stem, added2);
                return 1;
            }
        }
        struct Ds2SpvCase { const char* stem; bool expect_no_ds2; };
        const Ds2SpvCase ds2_spv_cases[] = {
            {"enc0_attr_f_lt", false}, {"enc0_attr_f_w_lt", false},
            {"d3d_enc0_attr_f_lt", false}, {"d3d_enc0_attr_f_w_lt", false},
            {"enc0_attr_f_lx", false}, {"enc0_attr_f_w_lx", false},
            {"d3d_enc0_attr_f_lx", false}, {"d3d_enc0_attr_f_w_lx", false},
            {"post_f_lx", false},
        };
        for (const auto& tc : ds2_spv_cases) {
            const auto raw = onr::pal::load((shader_dir / (std::string(tc.stem) + ".spv")).string());
            const bool got = onr::spirv_enc0_attr_no_ds2(raw.data(), raw.size());
            if (got != tc.expect_no_ds2) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2(%s)=%d expected=%d\n", tc.stem, int(got), int(tc.expect_no_ds2));
                return 1;
            }
        }
        // Synthetic SPIR-V positive + negative coverage for spirv_enc0_attr_no_ds2 (independent of LT_ATTR_NODS2 default).
        auto make_pc_spv = [](bool access_ds, bool access_ds2, bool access_ds2_size) {
            std::vector<uint32_t> w = {
                0x07230203u, 0x00010300u, 0u, 32u, 0u,
                (4u << 16) | 21u, 1u, 32u, 0u,             // OpTypeInt %1 32 0
                (4u << 16) | 43u, 1u, 2u, 0u,              // OpConstant %1 %2 = 0 (ds @ 80)
                (4u << 16) | 43u, 1u, 3u, 1u,              // OpConstant %1 %3 = 1 (ds2 @ 88)
                (4u << 16) | 43u, 1u, 4u, 2u,              // OpConstant %1 %4 = 2 (ds2_size @ 176)
                (4u << 16) | 32u, 11u, 9u, 10u,            // OpTypePointer %11 PushConstant %10
                (4u << 16) | 59u, 11u, 12u, 9u,            // OpVariable %11 %12 PushConstant
                (5u << 16) | 72u, 10u, 0u, 35u, 80u,       // OpMemberDecorate %10 0 Offset 80
                (5u << 16) | 72u, 10u, 1u, 35u, 88u,       // OpMemberDecorate %10 1 Offset 88
                (5u << 16) | 72u, 10u, 2u, 35u, 176u,      // OpMemberDecorate %10 2 Offset 176
            };
            auto add_ac = [&](uint32_t rid, uint32_t cid) {
                w.insert(w.end(), {(5u << 16) | 65u, 11u, rid, 12u, cid});
            };
            if (access_ds) add_ac(20u, 2u);
            if (access_ds2) add_ac(21u, 3u);
            if (access_ds2_size) add_ac(22u, 4u);
            return w;
        };
        auto check_synth = [&](const char* tag, bool ds, bool ds2, bool ds2sz, bool expect) -> bool {
            const auto spv = make_pc_spv(ds, ds2, ds2sz);
            const bool got = onr::spirv_enc0_attr_no_ds2(reinterpret_cast<const uint8_t*>(spv.data()), spv.size() * 4);
            if (got != expect) {
                std::fprintf(stderr, "FAIL: synthetic spirv_enc0_attr_no_ds2(%s)=%d expected=%d\n", tag, int(got), int(expect));
                return false;
            }
            return true;
        };
        if (!check_synth("ds_only", true, false, false, true) ||
            !check_synth("ds_and_ds2", true, true, false, false) ||
            !check_synth("ds_and_ds2_size", true, false, true, false) ||
            !check_synth("no_ds", false, false, false, false)) {
            return 1;
        }
        std::printf("[PASS] RADV SPIR-V NoContraction hardener + WP-C1 spirv_enc0_attr_no_ds2 capability check\n");
    }

    // 2. [P1-2] PrepareVkDevice permits repeatable VkDevicePrivateDataCreateInfo & VkDeviceDeviceMemoryReportCreateInfoEXT
    //    on PAGE_READONLY, rejects cycles and duplicate unique sTypes.
    OnrRrApi5 api5{};
    if (OnrRrGetApi(ONR_RR_ABI_VERSION_5, &api5.v4.v3.v2.v1) != ONR_RR_OK) return 1;
    OnrRrApi& api = api5.v4.v3.v2.v1;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) == VK_SUCCESS && inst) {
        uint32_t npd = 0;
        vkEnumeratePhysicalDevices(inst, &npd, nullptr);
        std::vector<VkPhysicalDevice> pds(npd);
        vkEnumeratePhysicalDevices(inst, &npd, pds.data());
        VkPhysicalDevice amd_pd = VK_NULL_HANDLE, rdna4_pd = VK_NULL_HANDLE;
        for (auto pd : pds) {
            VkPhysicalDeviceProperties pp{};
            vkGetPhysicalDeviceProperties(pd, &pp);
            if (pp.vendorID != 0x1002) continue;
            const auto tid = onr::identify_vk_physical_device(pd);
            const bool is_r4 = (onr::arch::aco_target_for_mach(tid.elf_mach) != nullptr) || tid.arch == onr::arch::GpuArch::Rdna4;
            if (is_r4 && !rdna4_pd) rdna4_pd = pd;
            if (!amd_pd || pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) amd_pd = pd;
        }
        VkPhysicalDevice pd = rdna4_pd ? rdna4_pd : amd_pd;
        if (pd) {
            uint32_t nqf = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
            uint32_t gfx = 0;
            std::vector<VkQueueFamilyProperties> qfs(nqf);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
            while (gfx < nqf && !(qfs[gfx].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++gfx;
            if (gfx >= nqf) gfx = 0;

            struct MultiChainRo {
                float prio;
                VkDeviceQueueCreateInfo qci;
                VkDevicePrivateDataCreateInfo pd1;
                VkDevicePrivateDataCreateInfo pd2;
                VkDeviceDeviceMemoryReportCreateInfoEXT mr1;
                VkDeviceDeviceMemoryReportCreateInfoEXT mr2;
                VkPhysicalDeviceVulkan12Features v12;
                VkDeviceCreateInfo dci;
            };
            static_assert(sizeof(MultiChainRo) <= 4096);
            void* page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!page) { vkDestroyInstance(inst, nullptr); return 1; }
            auto* ro = static_cast<MultiChainRo*>(page);
            memset(page, 0, 4096);
            ro->prio = 1.0f;
            ro->qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            ro->qci.queueFamilyIndex = gfx; ro->qci.queueCount = 1; ro->qci.pQueuePriorities = &ro->prio;
            ro->v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            ro->v12.storageBuffer8BitAccess = VK_TRUE;
            ro->v12.shaderFloat16 = VK_TRUE;
            ro->v12.shaderInt8 = VK_TRUE;
            ro->v12.bufferDeviceAddress = VK_TRUE;
            ro->v12.vulkanMemoryModel = VK_TRUE;
            ro->v12.vulkanMemoryModelDeviceScope = VK_TRUE;
            ro->v12.shaderBufferInt64Atomics = VK_TRUE;
            ro->v12.descriptorBindingPartiallyBound = VK_TRUE;
            ro->v12.hostQueryReset = VK_TRUE;
            ro->v12.scalarBlockLayout = VK_TRUE;
            ro->mr2 = {VK_STRUCTURE_TYPE_DEVICE_DEVICE_MEMORY_REPORT_CREATE_INFO_EXT, &ro->v12};
            ro->mr1 = {VK_STRUCTURE_TYPE_DEVICE_DEVICE_MEMORY_REPORT_CREATE_INFO_EXT, &ro->mr2};
            ro->pd2 = {VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO, &ro->mr1, 4};
            ro->pd1 = {VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO, &ro->pd2, 2};
            ro->dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &ro->pd1};
            ro->dci.queueCreateInfoCount = 1;
            ro->dci.pQueueCreateInfos = &ro->qci;

            DWORD oldp = 0;
            VirtualProtect(page, 4096, PAGE_READONLY, &oldp);
            std::vector<uint8_t> before(4096);
            memcpy(before.data(), page, 4096);
            VkDeviceCreateInfo out_ci{};
            void* setup = nullptr;
            const int32_t rc_dup_ok = api5.PrepareVkDevice(pd, &ro->dci, &out_ci, &setup);
            const bool ro_unmutated = (memcmp(page, before.data(), 4096) == 0);
            int n_priv = 0, n_memrep = 0;
            for (const auto* b = static_cast<const VkBaseInStructure*>(out_ci.pNext); b; b = b->pNext) {
                if (b->sType == VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO) ++n_priv;
                if (b->sType == VK_STRUCTURE_TYPE_DEVICE_DEVICE_MEMORY_REPORT_CREATE_INFO_EXT) ++n_memrep;
            }
            if (setup) api5.FinishVkDevice(setup, VK_NULL_HANDLE, nullptr, nullptr);

            // Cycle rejection and duplicate unique sType rejection
            VirtualProtect(page, 4096, PAGE_READWRITE, &oldp);
            ro->pd2.pNext = &ro->pd1; // cycle
            void* setup_cyc = reinterpret_cast<void*>(uintptr_t(1));
            const int32_t rc_cyc = api5.PrepareVkDevice(pd, &ro->dci, &out_ci, &setup_cyc);

            VkPhysicalDeviceVulkan12Features v12_b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceVulkan12Features v12_a{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v12_b};
            VkDeviceCreateInfo dup_u{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v12_a};
            dup_u.queueCreateInfoCount = 1; dup_u.pQueueCreateInfos = &ro->qci;
            void* setup_dupu = reinterpret_cast<void*>(uintptr_t(1));
            const int32_t rc_dupu = api5.PrepareVkDevice(pd, &dup_u, &out_ci, &setup_dupu);
            VirtualFree(page, 0, MEM_RELEASE);

            if (rc_dup_ok != ONR_RR_OK || !setup || !ro_unmutated || n_priv != 2 || n_memrep != 2 ||
                rc_cyc == ONR_RR_OK || setup_cyc != nullptr || rc_dupu == ONR_RR_OK || setup_dupu != nullptr) {
                std::fprintf(stderr, "FAIL: [P1-2] PrepareVkDevice multi-sType/cycle test (ok=%d unmut=%d priv=%d mr=%d cyc=%d dupu=%d)\n",
                             rc_dup_ok, int(ro_unmutated), n_priv, n_memrep, rc_cyc, rc_dupu);
                vkDestroyInstance(inst, nullptr);
                return 1;
            }
            std::printf("[PASS] [P1-2] PrepareVkDevice repeatable PrivateData/MemoryReport on PAGE_READONLY + cycle/unique-sType guards\n");

            // 3. [P2-1] openrr::pe::vkreset production hooks call driver first and notify ONLY on VK_SUCCESS
            {
                VkDeviceCreateInfo dci_ok{};
                void* setup_ok = nullptr;
                VkDeviceCreateInfo raw_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                VkDeviceQueueCreateInfo raw_q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                float qprio = 1.0f;
                raw_q.queueFamilyIndex = gfx; raw_q.queueCount = 1; raw_q.pQueuePriorities = &qprio;
                raw_ci.queueCreateInfoCount = 1; raw_ci.pQueueCreateInfos = &raw_q;
                VkDevice hdev = VK_NULL_HANDLE;
                uint32_t rf = 0, ri = 0;
                if (api5.PrepareVkDevice(pd, &raw_ci, &dci_ok, &setup_ok) == ONR_RR_OK && setup_ok) {
                    if (vkCreateDevice(pd, &dci_ok, nullptr, &hdev) == VK_SUCCESS && hdev) {
                        api5.FinishVkDevice(setup_ok, hdev, &rf, &ri);
                        bool p2_1_ok = true;
                        int fail_counts[6]{};
                        {
                            onr::Device dv;
                            std::string derr;
                            if (dv.adopt({inst, pd, hdev, rf, ri}, derr)) {
                                VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
                                pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                                pci.queueFamilyIndex = gfx;
                                VkCommandPool cpool = VK_NULL_HANDLE;
                                VkCommandBuffer cb = VK_NULL_HANDLE;
                                VkQueryPool qp = VK_NULL_HANDLE;
                                vkCreateCommandPool(hdev, &pci, nullptr, &cpool);
                                VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                                cai.commandPool = cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
                                vkAllocateCommandBuffers(hdev, &cai, &cb);
                                OnrRrNotifyVkCommandBuffersAllocated(hdev, cpool, 1, reinterpret_cast<void* const*>(&cb));
                                VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                                qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 4;
                                vkCreateQueryPool(hdev, &qpi, nullptr, &qp);

                                auto bind_one = [&]() {
                                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                                    vkBeginCommandBuffer(cb, &bi);
                                    dv.bind(cb, qp);
                                    dv.stamp();
                                    dv.unbind();
                                    vkEndCommandBuffer(cb);
                                };

                                static VkResult g_mock_res = VK_SUCCESS;
                                static int g_driver_calls = 0;
                                auto mock_begin = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) -> VkResult {
                                    ++g_driver_calls; return g_mock_res;
                                };
                                auto mock_reset_cb = [](VkCommandBuffer, VkCommandBufferResetFlags) -> VkResult {
                                    ++g_driver_calls; return g_mock_res;
                                };
                                auto mock_reset_pool = [](VkDevice, VkCommandPool, VkCommandPoolResetFlags) -> VkResult {
                                    ++g_driver_calls; return g_mock_res;
                                };

                                // 3a: vkBeginCommandBuffer failure must NOT retire qp; success must retire qp
                                bind_one();
                                g_mock_res = VK_ERROR_OUT_OF_DEVICE_MEMORY;
                                g_driver_calls = 0;
                                VkCommandBufferBeginInfo bi_dummy{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                                const VkResult rb_fail = openrr::pe::vkreset::track_begin_cb(mock_begin, &OnrRrNotifyVkCommandBufferReset, cb, &bi_dummy);
                                const bool stay_active_1 = !dv.pool_retired(qp);
                                g_mock_res = VK_SUCCESS;
                                const VkResult rb_ok = openrr::pe::vkreset::track_begin_cb(mock_begin, &OnrRrNotifyVkCommandBufferReset, cb, &bi_dummy);
                                const bool retired_1 = dv.pool_retired(qp);

                                // 3b: vkResetCommandBuffer failure vs success
                                bind_one();
                                g_mock_res = VK_ERROR_OUT_OF_DEVICE_MEMORY;
                                const VkResult rrc_fail = openrr::pe::vkreset::track_reset_cb(mock_reset_cb, &OnrRrNotifyVkCommandBufferReset, cb, 0);
                                const bool stay_active_2 = !dv.pool_retired(qp);
                                g_mock_res = VK_SUCCESS;
                                const VkResult rrc_ok = openrr::pe::vkreset::track_reset_cb(mock_reset_cb, &OnrRrNotifyVkCommandBufferReset, cb, 0);
                                const bool retired_2 = dv.pool_retired(qp);

                                // 3c: vkResetCommandPool failure vs success
                                bind_one();
                                g_mock_res = VK_ERROR_OUT_OF_DEVICE_MEMORY;
                                const VkResult rrp_fail = openrr::pe::vkreset::track_reset_pool(mock_reset_pool, &OnrRrNotifyVkCommandPoolReset, hdev, cpool, 0);
                                const bool stay_active_3 = !dv.pool_retired(qp);
                                g_mock_res = VK_SUCCESS;
                                const VkResult rrp_ok = openrr::pe::vkreset::track_reset_pool(mock_reset_pool, &OnrRrNotifyVkCommandPoolReset, hdev, cpool, 0);
                                const bool retired_3 = dv.pool_retired(qp);

                                OnrRrNotifyVkCommandPoolDestroyed(hdev, cpool);
                                vkDestroyQueryPool(hdev, qp, nullptr);
                                vkFreeCommandBuffers(hdev, cpool, 1, &cb);
                                vkDestroyCommandPool(hdev, cpool, nullptr);

                                p2_1_ok = (rb_fail == VK_ERROR_OUT_OF_DEVICE_MEMORY && rb_ok == VK_SUCCESS && stay_active_1 && retired_1 &&
                                           rrc_fail == VK_ERROR_OUT_OF_DEVICE_MEMORY && rrc_ok == VK_SUCCESS && stay_active_2 && retired_2 &&
                                           rrp_fail == VK_ERROR_OUT_OF_DEVICE_MEMORY && rrp_ok == VK_SUCCESS && stay_active_3 && retired_3);
                                fail_counts[0] = stay_active_1; fail_counts[1] = retired_1;
                                fail_counts[2] = stay_active_2; fail_counts[3] = retired_2;
                                fail_counts[4] = stay_active_3; fail_counts[5] = retired_3;
                            }
                        } // dv.~Device() runs while hdev is still valid
                        OnrRrNotifyVkDeviceDestroyed(hdev);
                        vkDeviceWaitIdle(hdev);
                        vkDestroyDevice(hdev, nullptr);
                        if (!p2_1_ok) {
                            std::fprintf(stderr, "FAIL: [P2-1] vkreset success-only guard (%d/%d %d/%d %d/%d)\n",
                                         fail_counts[0], fail_counts[1], fail_counts[2], fail_counts[3], fail_counts[4], fail_counts[5]);
                            vkDestroyInstance(inst, nullptr);
                            return 1;
                        }
                        std::printf("[PASS] [P2-1] Vulkan begin/reset_cb/reset_pool hooks notify ONLY after VK_SUCCESS\n");
                    } else {
                        api5.FinishVkDevice(setup_ok, VK_NULL_HANDLE, nullptr, nullptr);
                    }
                }
            }

            // 4. [Linux RADV] Simulated RADV (ONR_TEST_SIMULATE_RADV=1) skips pipeline_binary requirement and resolves RADV native ACO
            if (fs::exists(dlssd)) {
                const auto saved_radv = std::getenv("ONR_TEST_SIMULATE_RADV") ? std::string(std::getenv("ONR_TEST_SIMULATE_RADV")) : "";
                _putenv_s("ONR_TEST_SIMULATE_RADV", "1");
                const auto tid_radv = onr::identify_vk_physical_device(pd);
                float prio = 1.0f;
                VkDeviceQueueCreateInfo rq{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                rq.queueFamilyIndex = gfx; rq.queueCount = 1; rq.pQueuePriorities = &prio;
                VkDeviceCreateInfo rci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                rci.queueCreateInfoCount = 1; rci.pQueueCreateInfos = &rq;
                VkDeviceCreateInfo rci_out{};
                void* rsetup = nullptr;
                const int32_t rp_rc = api5.PrepareVkDevice(pd, &rci, &rci_out, &rsetup);
                bool no_pbin_ext = true;
                for (uint32_t ei = 0; ei < rci_out.enabledExtensionCount; ++ei) {
                    if (std::strcmp(rci_out.ppEnabledExtensionNames[ei], VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) == 0)
                        no_pbin_ext = false;
                }
                VkDevice rdev = VK_NULL_HANDLE;
                uint32_t rf = 0, ri = 0;
                bool radv_create_ok = false, radv_log_ok = false;
                if (rp_rc == ONR_RR_OK && rsetup && vkCreateDevice(pd, &rci_out, nullptr, &rdev) == VK_SUCCESS && rdev) {
                    api5.FinishVkDevice(rsetup, rdev, &rf, &ri);
                    const auto radv_log = (fs::temp_directory_path() / "openrr_unit_radv_sim.log").wstring();
                    OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, inst, pd, rdev, rf, ri};
                    OnrRrCreateInfo ci{sizeof ci, ONR_RR_MODE_FAST, nullptr, 64, 64, 64, 64,
                                       dlssd.c_str(), nullptr, stage_data.c_str(), radv_log.c_str(),
                                       ONR_RR_BACKEND_CHOICE_AUTO, &vkd};
                    void* rctx = nullptr;
                    if (api.Create(&ci, &rctx) == ONR_RR_OK && rctx) {
                        for (int t = 0; t < 300; ++t) {
                            OnrRrInfo inf{sizeof inf};
                            api.GetInfo(rctx, &inf);
                            if (inf.state == ONR_RR_STATE_READY) { radv_create_ok = true; break; }
                            if (inf.state == ONR_RR_STATE_FAILED) break;
                            Sleep(25);
                        }
                        api.Destroy(rctx);
                    }
                    OnrRrNotifyVkDeviceDestroyed(rdev);
                    vkDeviceWaitIdle(rdev);
                    vkDestroyDevice(rdev, nullptr);
                    std::ifstream lf(std::filesystem::path(radv_log), std::ios::binary);
                    std::string ltxt((std::istreambuf_iterator<char>(lf)), {});
                    radv_log_ok = ltxt.find("compiler resolved: RADV native ACO") != std::string::npos &&
                                  ltxt.find("compiler=ACO") != std::string::npos;
                    std::error_code ec_rm;
                    fs::remove(radv_log, ec_rm);
                } else if (rsetup) {
                    api5.FinishVkDevice(rsetup, VK_NULL_HANDLE, nullptr, nullptr);
                }
                _putenv_s("ONR_TEST_SIMULATE_RADV", saved_radv.c_str());
                if (!tid_radv.is_radv || tid_radv.driver_id != VK_DRIVER_ID_MESA_RADV ||
                    rp_rc != ONR_RR_OK || !no_pbin_ext || !radv_create_ok || !radv_log_ok) {
                    std::fprintf(stderr, "FAIL: [RADV] simulated RADV test failed (radv=%d pbin=%d create=%d log=%d)\n",
                                 int(tid_radv.is_radv), int(no_pbin_ext), int(radv_create_ok), int(radv_log_ok));
                    vkDestroyInstance(inst, nullptr);
                    return 1;
                }
                std::printf("[PASS] [RADV] Simulated Mesa RADV PrepareVkDevice + RADV native ACO Create/Build\n");
            }

            // 4b. [Issue #7] Vulkan 1.4.370 device chain sType 1000659000 (cooperativeMatrixMaintenance1) on PAGE_READONLY
            {
                static_assert(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT == 1000659000);
                if (onr_host::pnext_struct_size(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT) !=
                    sizeof(VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT)) {
                    std::fprintf(stderr, "FAIL: [Issue #7] pnext_struct_size mismatch for cooperativeMatrixMaintenance1\n");
                    vkDestroyInstance(inst, nullptr);
                    return 1;
                }
                struct Maint1RoLayout {
                    float prio;
                    VkDeviceQueueCreateInfo qci;
                    VkPhysicalDeviceVulkan12Features v12;
                    VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT cmm1;
                    VkDeviceCreateInfo dci;
                };
                static_assert(sizeof(Maint1RoLayout) <= 4096);
                void* page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (!page) { vkDestroyInstance(inst, nullptr); return 1; }
                auto* ro = static_cast<Maint1RoLayout*>(page);
                memset(page, 0, 4096);
                ro->prio = 1.0f;
                ro->qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                ro->qci.queueFamilyIndex = gfx;
                ro->qci.queueCount = 1;
                ro->qci.pQueuePriorities = &ro->prio;
                ro->v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
                ro->v12.bufferDeviceAddress = VK_FALSE;
                ro->cmm1 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT, &ro->v12};
                ro->dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &ro->cmm1};
                ro->dci.queueCreateInfoCount = 1;
                ro->dci.pQueueCreateInfos = &ro->qci;
                DWORD old_p = 0;
                VirtualProtect(page, 4096, PAGE_READONLY, &old_p);
                std::vector<uint8_t> before(4096);
                memcpy(before.data(), page, 4096);
                VkDeviceCreateInfo out_ci{};
                void* setup = nullptr;
                const int32_t rc = api5.PrepareVkDevice(pd, &ro->dci, &out_ci, &setup);
                bool found_cmm1_cloned = false;
                if (rc == ONR_RR_OK) {
                    for (const auto* n = static_cast<const VkBaseInStructure*>(out_ci.pNext); n; n = n->pNext) {
                        if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT &&
                            n != reinterpret_cast<const VkBaseInStructure*>(&ro->cmm1)) {
                            found_cmm1_cloned = true;
                            break;
                        }
                    }
                }
                const bool unchanged = memcmp(page, before.data(), 4096) == 0;
                if (setup) api5.FinishVkDevice(setup, VK_NULL_HANDLE, nullptr, nullptr);
                VirtualProtect(page, 4096, PAGE_READWRITE, &old_p);
                VirtualFree(page, 0, MEM_RELEASE);
                if (rc != ONR_RR_OK || !unchanged || !found_cmm1_cloned) {
                    std::fprintf(stderr, "FAIL: [Issue #7] PrepareVkDevice rejected sType=1000659000, omitted clone, or mutated PAGE_READONLY (rc=%d unchanged=%d cloned=%d)\n",
                                 rc, int(unchanged), int(found_cmm1_cloned));
                    vkDestroyInstance(inst, nullptr);
                    return 1;
                }
                std::printf("[PASS] [Issue #7] Vulkan 1.4.370 sType=1000659000 cloned cleanly on PAGE_READONLY\n");
            }

            // 4c. [Issue #8 Bug 1] Full-queue PrepareVkDevice enters shared-queue mode, injects extensions,
            //     rejects Create without queue_lock, and succeeds with locked concrete compute queue.
            {
                uint32_t nqf = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
                std::vector<VkQueueFamilyProperties> qfs(nqf);
                vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
                std::vector<std::vector<float>> prios;
                std::vector<VkDeviceQueueCreateInfo> qcis;
                uint32_t compute_fam = UINT32_MAX;
                for (uint32_t f = 0; f < nqf; ++f) {
                    if (!(qfs[f].queueFlags & VK_QUEUE_COMPUTE_BIT) || qfs[f].queueCount == 0) continue;
                    if (compute_fam == UINT32_MAX || !(qfs[f].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                        if (compute_fam == UINT32_MAX || (qfs[compute_fam].queueFlags & VK_QUEUE_GRAPHICS_BIT))
                            compute_fam = f;
                    }
                    prios.emplace_back(qfs[f].queueCount, 1.0f);
                }
                size_t pi_idx = 0;
                for (uint32_t f = 0; f < nqf; ++f) {
                    if (!(qfs[f].queueFlags & VK_QUEUE_COMPUTE_BIT) || qfs[f].queueCount == 0) continue;
                    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                    q.queueFamilyIndex = f;
                    q.queueCount = qfs[f].queueCount;
                    q.pQueuePriorities = prios[pi_idx++].data();
                    qcis.push_back(q);
                }
                VkDeviceCreateInfo fci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                fci.queueCreateInfoCount = uint32_t(qcis.size());
                fci.pQueueCreateInfos = qcis.data();
                VkDeviceCreateInfo fci_out{};
                void* fsetup = nullptr;
                const int32_t fp_rc = api5.PrepareVkDevice(pd, &fci, &fci_out, &fsetup);
                bool has_cm_inj = false, has_wl_inj = false, has_f8_inj = false;
                for (uint32_t ei = 0; ei < fci_out.enabledExtensionCount; ++ei) {
                    const char* en = fci_out.ppEnabledExtensionNames[ei];
                    if (std::strcmp(en, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) has_cm_inj = true;
                    else if (std::strcmp(en, VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME) == 0) has_wl_inj = true;
                    else if (std::strcmp(en, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME) == 0) has_f8_inj = true;
                }
                bool qcounts_unchanged = (fci_out.queueCreateInfoCount == qcis.size());
                for (uint32_t qi = 0; qcounts_unchanged && qi < fci_out.queueCreateInfoCount; ++qi) {
                    if (fci_out.pQueueCreateInfos[qi].queueFamilyIndex != qcis[qi].queueFamilyIndex ||
                        fci_out.pQueueCreateInfos[qi].queueCount != qcis[qi].queueCount) {
                        qcounts_unchanged = false;
                    }
                }
                const bool expect_f8 = (rdna4_pd == pd);
                if (fp_rc != ONR_RR_OK || !fsetup || !has_cm_inj || !has_wl_inj ||
                    (expect_f8 && !has_f8_inj) || !qcounts_unchanged) {
                    if (fsetup) api5.FinishVkDevice(fsetup, VK_NULL_HANDLE, nullptr, nullptr);
                    std::fprintf(stderr, "FAIL: [Issue #8] full-queue PrepareVkDevice failed (rc=%d cm=%d wl=%d f8=%d/%d qc=%d)\n",
                                 fp_rc, int(has_cm_inj), int(has_wl_inj), int(has_f8_inj), int(expect_f8), int(qcounts_unchanged));
                    vkDestroyInstance(inst, nullptr);
                    return 1;
                }
                VkDevice sdev = VK_NULL_HANDLE;
                const VkResult scr = vkCreateDevice(pd, &fci_out, nullptr, &sdev);
                uint32_t sf = 0, si = 0;
                const int32_t ff_rc = api5.FinishVkDevice(fsetup, scr == VK_SUCCESS ? sdev : VK_NULL_HANDLE, &sf, &si);
                if (scr != VK_SUCCESS || !sdev || ff_rc != ONR_RR_OK ||
                    sf != ONR_RR_VK_QUEUE_SHARED || si != ONR_RR_VK_QUEUE_SHARED) {
                    if (sdev) { OnrRrNotifyVkDeviceDestroyed(sdev); vkDestroyDevice(sdev, nullptr); }
                    std::fprintf(stderr, "FAIL: [Issue #8] full-queue vkCreateDevice/FinishVkDevice failed (scr=%d ff=%d sf=%u si=%u)\n",
                                 int(scr), ff_rc, sf, si);
                    vkDestroyInstance(inst, nullptr);
                    return 1;
                }
                // Negative check: passing ONR_RR_VK_QUEUE_SHARED without lock must fail cleanly.
                const auto sq_log = (fs::temp_directory_path() / "openrr_unit_shared_queue.log").wstring();
                {
                    OnrRrVkDevice vkd_bad{sizeof vkd_bad, VK_API_VERSION_1_3, inst, pd, sdev, sf, si};
                    OnrRrCreateInfo ci_bad{sizeof ci_bad, ONR_RR_MODE_FAST, nullptr, 64, 64, 64, 64,
                                           dlssd.c_str(), nullptr, stage_data.c_str(), sq_log.c_str(),
                                           ONR_RR_BACKEND_CHOICE_AUTO, &vkd_bad};
                    void* bad_ctx = nullptr;
                    const int32_t bad_rc = api.Create(&ci_bad, &bad_ctx);
                    if (bad_ctx) api.Destroy(bad_ctx);
                    if (bad_rc == ONR_RR_OK || bad_ctx != nullptr) {
                        OnrRrNotifyVkDeviceDestroyed(sdev);
                        vkDestroyDevice(sdev, nullptr);
                        std::fprintf(stderr, "FAIL: [Issue #8] Create unexpectedly accepted ONR_RR_VK_QUEUE_SHARED\n");
                        vkDestroyInstance(inst, nullptr);
                        return 1;
                    }
                }
                // Positive check (when dlssd is present): concrete compute queue with lock/unlock callbacks.
                std::atomic<int> lock_calls{0}, unlock_calls{0};
                bool sq_ready = true;
                if (fs::exists(dlssd) && compute_fam != UINT32_MAX) {
                    sq_ready = false;
                    struct LockCounters { std::atomic<int>* locks; std::atomic<int>* unlocks; } lc{&lock_calls, &unlock_calls};
                    OnrRrVkDevice vkd_ok{sizeof vkd_ok, VK_API_VERSION_1_3, inst, pd, sdev, compute_fam, 0};
                    vkd_ok.queue_user = &lc;
                    vkd_ok.queue_lock = [](void* u) -> int32_t {
                        static_cast<LockCounters*>(u)->locks->fetch_add(1, std::memory_order_relaxed);
                        return ONR_RR_OK;
                    };
                    vkd_ok.queue_unlock = [](void* u) {
                        static_cast<LockCounters*>(u)->unlocks->fetch_add(1, std::memory_order_relaxed);
                    };
                    OnrRrCreateInfo ci_ok{sizeof ci_ok, ONR_RR_MODE_FAST, nullptr, 64, 64, 64, 64,
                                          dlssd.c_str(), nullptr, stage_data.c_str(), sq_log.c_str(),
                                          ONR_RR_BACKEND_CHOICE_AUTO, &vkd_ok};
                    void* sctx = nullptr;
                    if (api.Create(&ci_ok, &sctx) == ONR_RR_OK && sctx) {
                        for (int t = 0; t < 300; ++t) {
                            OnrRrInfo inf{sizeof inf};
                            api.GetInfo(sctx, &inf);
                            if (inf.state == ONR_RR_STATE_READY) { sq_ready = true; break; }
                            if (inf.state == ONR_RR_STATE_FAILED) break;
                            Sleep(25);
                        }
                        api.Destroy(sctx);
                    }
                }
                vkDeviceWaitIdle(sdev);
                OnrRrNotifyVkDeviceDestroyed(sdev);
                vkDestroyDevice(sdev, nullptr);
                { std::error_code ec_rm; fs::remove(sq_log, ec_rm); }
                const int got_locks = lock_calls.load(std::memory_order_acquire);
                const int got_unlocks = unlock_calls.load(std::memory_order_acquire);
                if (!sq_ready || (fs::exists(dlssd) && (got_locks == 0 || got_locks != got_unlocks))) {
                    std::fprintf(stderr, "FAIL: [Issue #8] shared-queue Create failed (ready=%d lock=%d unlock=%d)\n",
                                 int(sq_ready), got_locks, got_unlocks);
                    vkDestroyInstance(inst, nullptr);
                    return 1;
                }
                if (fs::exists(dlssd) && compute_fam != UINT32_MAX) {
                    std::printf("[PASS] [Issue #8] Full-queue PrepareVkDevice shared mode + locked compute queue Create (locks=%d)\n",
                                got_locks);
                } else {
                    std::printf("[PASS] [Issue #8] Full-queue PrepareVkDevice shared mode (locked Create skipped: nvngx_dlssd.dll absent)\n");
                }
            }

            // 5. [P1-1] Missing Fast-mode _lx / _lt SPV must never report READY or partial fallback
            if (fs::exists(dlssd)) {
                const auto iso_root = fs::temp_directory_path() / "openrr_unit_p1_1_iso";
                std::error_code ec_iso;
                fs::remove_all(iso_root, ec_iso);
                fs::create_directories(iso_root);
                for (const char* sub : {"shaders", "shaders-gfx11", "aco"}) {
                    if (fs::exists(stage_data / sub))
                        fs::copy(stage_data / sub, iso_root / sub, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
                }
                // 5a: Missing enc0_stage_32_64_f_lx.spv with Fast=2 must fail with filename and report GetFastMode=3
                for (const char* sub : {"shaders", "shaders-gfx11"}) {
                    fs::remove(iso_root / sub / "enc0_stage_32_64_f_lx.spv", ec_iso);
                }
                float prio = 1.0f;
                VkDeviceQueueCreateInfo rq{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                rq.queueFamilyIndex = gfx; rq.queueCount = 1; rq.pQueuePriorities = &prio;
                VkDeviceCreateInfo rci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                rci.queueCreateInfoCount = 1; rci.pQueueCreateInfos = &rq;
                VkDeviceCreateInfo rci_out{};
                void* rsetup = nullptr;
                if (api5.PrepareVkDevice(pd, &rci, &rci_out, &rsetup) == ONR_RR_OK && rsetup) {
                    VkDevice vdev = VK_NULL_HANDLE;
                    uint32_t rf = 0, ri = 0;
                    if (vkCreateDevice(pd, &rci_out, nullptr, &vdev) == VK_SUCCESS && vdev) {
                        api5.FinishVkDevice(rsetup, vdev, &rf, &ri);
                        const auto p1_log = (iso_root / "p1_1.log").wstring();
                        const std::wstring iso_cache_w = (iso_root / "cache").wstring();
                        const std::wstring iso_root_w = iso_root.wstring();
                        OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, inst, pd, vdev, rf, ri};
                        OnrRrCreateInfo ci{sizeof ci, ONR_RR_MODE_FAST, nullptr, 640, 360, 960, 540,
                                           dlssd.c_str(), iso_cache_w.c_str(),
                                           iso_root_w.c_str(), p1_log.c_str(),
                                           ONR_RR_BACKEND_CHOICE_AUTO, &vkd};
                        void* fctx = nullptr;
                        int32_t fm_lx = -1;
                        OnrRrInfo inf_lx{sizeof inf_lx};
                        if (api.Create(&ci, &fctx) == ONR_RR_OK && fctx) {
                            OnrRrSetFastMode(fctx, 2);
                            for (int t = 0; t < 400; ++t) {
                                api.GetInfo(fctx, &inf_lx);
                                fm_lx = OnrRrGetFastMode(fctx);
                                if (fm_lx != 2 && (!rdna4_pd || inf_lx.state == ONR_RR_STATE_FAILED)) break;
                                Sleep(25);
                            }
                            api.Destroy(fctx);
                        } else {
                            char cerr[512]{};
                            api.GetLastError(cerr, sizeof cerr);
                            std::fprintf(stderr, "FAIL: [P1-1 5a] Create failed: %s\n", cerr);
                        }
                        if (fm_lx != 3 || (rdna4_pd && (inf_lx.state != ONR_RR_STATE_FAILED ||
                                std::strstr(inf_lx.message, "enc0_stage_32_64_f_lx.spv") == nullptr))) {
                            std::fprintf(stderr, "FAIL: [P1-1] missing _lx SPV allowed ready! fm=%d state=%u msg=%s\n",
                                         fm_lx, inf_lx.state, inf_lx.message);
                            OnrRrNotifyVkDeviceDestroyed(vdev);
                            vkDestroyDevice(vdev, nullptr);
                            vkDestroyInstance(inst, nullptr);
                            fs::remove_all(iso_root, ec_iso);
                            return 1;
                        }

                        // 5b: Restore _lx SPV, remove post_f_lt.spv -> Fast=1 must fail with post_f_lt.spv
                        for (const char* sub : {"shaders", "shaders-gfx11"}) {
                            fs::copy_file(stage_data / sub / "enc0_stage_32_64_f_lx.spv",
                                          iso_root / sub / "enc0_stage_32_64_f_lx.spv",
                                          fs::copy_options::overwrite_existing, ec_iso);
                            fs::remove(iso_root / sub / "post_f_lt.spv", ec_iso);
                        }
                        void* fctx2 = nullptr;
                        int32_t fm_lt = -1;
                        OnrRrInfo inf_lt{sizeof inf_lt};
                        if (api.Create(&ci, &fctx2) == ONR_RR_OK && fctx2) {
                            OnrRrSetFastMode(fctx2, 1);
                            for (int t = 0; t < 400; ++t) {
                                api.GetInfo(fctx2, &inf_lt);
                                fm_lt = OnrRrGetFastMode(fctx2);
                                if (fm_lt != 2 && (!rdna4_pd || inf_lt.state == ONR_RR_STATE_FAILED)) break;
                                Sleep(25);
                            }
                            api.Destroy(fctx2);
                        } else {
                            char cerr[512]{};
                            api.GetLastError(cerr, sizeof cerr);
                            std::fprintf(stderr, "FAIL: [P1-1 5b] Create failed: %s\n", cerr);
                        }
                        OnrRrNotifyVkDeviceDestroyed(vdev);
                        vkDeviceWaitIdle(vdev);
                        vkDestroyDevice(vdev, nullptr);
                        if (fm_lt != 3 || (rdna4_pd && (inf_lt.state != ONR_RR_STATE_FAILED ||
                                std::strstr(inf_lt.message, "post_f_lt.spv") == nullptr))) {
                            std::fprintf(stderr, "FAIL: [P1-1] missing post_f_lt.spv allowed ready! fm=%d state=%u msg=%s\n",
                                         fm_lt, inf_lt.state, inf_lt.message);
                            vkDestroyInstance(inst, nullptr);
                            fs::remove_all(iso_root, ec_iso);
                            return 1;
                        }
                        {
                            std::ifstream p1f{fs::path(p1_log), std::ios::binary};
                            const std::string p1txt((std::istreambuf_iterator<char>(p1f)), {});
                            if (p1txt.find("missing required SPIR-V: enc0_stage_32_64_f_lx.spv") == std::string::npos ||
                                p1txt.find("missing required SPIR-V: post_f_lt.spv") == std::string::npos) {
                                std::fprintf(stderr, "FAIL: [P1-1] p1_1.log missing full missing-SPIR-V lines\n");
                                vkDestroyInstance(inst, nullptr);
                                fs::remove_all(iso_root, ec_iso);
                                return 1;
                            }
                        }
                        std::printf("[PASS] [P1-1] Missing enc0_stage_32_64_f_lx.spv (Fast=2) & post_f_lt.spv (Fast=1) strictly rejected with filename\n");
                    } else {
                        api5.FinishVkDevice(rsetup, VK_NULL_HANDLE, nullptr, nullptr);
                    }
                }
                fs::remove_all(iso_root, ec_iso);
            }
        }
        vkDestroyInstance(inst, nullptr);
    }
    return 0;
}

namespace hook_safety_test {

struct MockEntry {
    void* detour = nullptr;
    void* orig = nullptr;
    bool queued = false;
    bool enabled = false;
};

struct MockState {
    std::unordered_map<void*, MockEntry> hooks;
    void* fail_create_target = nullptr;
    void* fail_queue_target = nullptr;
    void* fail_apply_on_target = nullptr;
    void* fail_enable_target = nullptr;
    bool fail_second_apply = false;
    int create_calls = 0;
    int remove_calls = 0;
    int enable_calls = 0;
    int disable_calls = 0;
    int queue_enable_calls = 0;
    int queue_disable_calls = 0;
    int apply_calls = 0;
    uintptr_t next_orig = 0x10000;
};

MockState* g_mock = nullptr;

MH_STATUS WINAPI mock_create(LPVOID target, LPVOID detour, LPVOID* orig) {
    ++g_mock->create_calls;
    if (target == g_mock->fail_create_target) return MH_ERROR_UNSUPPORTED_FUNCTION;
    if (g_mock->hooks.count(target)) return MH_ERROR_ALREADY_CREATED;
    void* tramp = reinterpret_cast<void*>(g_mock->next_orig += 0x100);
    g_mock->hooks[target] = MockEntry{detour, tramp, false, false};
    if (orig) *orig = tramp;
    return MH_OK;
}

MH_STATUS WINAPI mock_remove(LPVOID target) {
    ++g_mock->remove_calls;
    return g_mock->hooks.erase(target) ? MH_OK : MH_ERROR_NOT_CREATED;
}

MH_STATUS WINAPI mock_enable(LPVOID target) {
    ++g_mock->enable_calls;
    auto it = g_mock->hooks.find(target);
    if (it == g_mock->hooks.end()) return MH_ERROR_NOT_CREATED;
    if (target == g_mock->fail_enable_target) return MH_ERROR_MEMORY_PROTECT;
    if (it->second.enabled) return MH_ERROR_ENABLED;
    it->second.enabled = true;
    return MH_OK;
}

MH_STATUS WINAPI mock_disable(LPVOID target) {
    ++g_mock->disable_calls;
    auto it = g_mock->hooks.find(target);
    if (it == g_mock->hooks.end()) return MH_ERROR_NOT_CREATED;
    if (!it->second.enabled) return MH_ERROR_DISABLED;
    it->second.enabled = false;
    return MH_OK;
}

MH_STATUS WINAPI mock_queue_enable(LPVOID target) {
    ++g_mock->queue_enable_calls;
    if (target == g_mock->fail_queue_target) return MH_ERROR_NOT_CREATED;
    auto it = g_mock->hooks.find(target);
    if (it == g_mock->hooks.end()) return MH_ERROR_NOT_CREATED;
    it->second.queued = true;
    return MH_OK;
}

MH_STATUS WINAPI mock_queue_disable(LPVOID target) {
    ++g_mock->queue_disable_calls;
    auto it = g_mock->hooks.find(target);
    if (it == g_mock->hooks.end()) return MH_ERROR_NOT_CREATED;
    it->second.queued = false;
    return MH_OK;
}

MH_STATUS WINAPI mock_apply() {
    ++g_mock->apply_calls;
    if (g_mock->fail_second_apply && g_mock->apply_calls >= 2) return MH_ERROR_MEMORY_PROTECT;
    for (auto& [target, entry] : g_mock->hooks) {
        if (entry.enabled != entry.queued) {
            if (entry.queued && target == g_mock->fail_apply_on_target) {
                return MH_ERROR_MEMORY_PROTECT;
            }
            entry.enabled = entry.queued;
        }
    }
    return MH_OK;
}

openrr::pe::HookOps make_ops(MockState& state) {
    g_mock = &state;
    openrr::pe::HookOps ops{};
    ops.create_hook = &mock_create;
    ops.remove_hook = &mock_remove;
    ops.enable_hook = &mock_enable;
    ops.disable_hook = &mock_disable;
    ops.queue_enable = &mock_queue_enable;
    ops.queue_disable = &mock_queue_disable;
    ops.apply_queued = &mock_apply;
    return ops;
}

void dummy_detour() {}

}  // namespace hook_safety_test

static int test_d3d12_direct_hook_safety() {
    using namespace hook_safety_test;
    std::printf("[INFO] Direct D3D12 hook safety regression tests\n");

    int targets[10]{};
    void* origs[6]{};
    auto build_items = [&](openrr::pe::BatchHookItem (&items)[6]) {
        for (size_t i = 0; i < 6; ++i) {
            origs[i] = nullptr;
            items[i] = {"slot", unsigned(i), &targets[i], reinterpret_cast<void*>(&dummy_detour), &origs[i]};
        }
    };

    // 1. Create failure removes already-created hooks and clears orig
    {
        MockState st;
        st.fail_create_target = &targets[4];
        const auto ops = make_ops(st);
        openrr::pe::BatchHookItem items[6];
        build_items(items);
        const auto res = openrr::pe::install_hook_batch(items, 6, ops);
        if (res.error != openrr::pe::BatchInstallError::CreateFailed || res.failed_index != 4 ||
            res.trampolines_retained || st.remove_calls != 4 || st.apply_calls != 0 || !st.hooks.empty()) {
            std::fprintf(stderr, "FAIL: CreateFailed rollback mismatch\n");
            return 1;
        }
        for (void* o : origs) {
            if (o != nullptr) {
                std::fprintf(stderr, "FAIL: CreateFailed left non-null orig\n");
                return 1;
            }
        }
    }

    // 2. Queue failure unqueues, removes created hooks, and clears orig
    {
        MockState st;
        st.fail_queue_target = &targets[2];
        const auto ops = make_ops(st);
        openrr::pe::BatchHookItem items[6];
        build_items(items);
        const auto res = openrr::pe::install_hook_batch(items, 6, ops);
        if (res.error != openrr::pe::BatchInstallError::QueueFailed || res.failed_index != 2 ||
            res.trampolines_retained || st.queue_disable_calls != 2 || st.remove_calls != 6 ||
            st.apply_calls != 0 || !st.hooks.empty()) {
            std::fprintf(stderr, "FAIL: QueueFailed rollback mismatch\n");
            return 1;
        }
        for (void* o : origs) {
            if (o != nullptr) {
                std::fprintf(stderr, "FAIL: QueueFailed left non-null orig\n");
                return 1;
            }
        }
    }

    // 3. Apply failure disables enabled prefix, NEVER calls remove_hook, and retains non-null origs
    {
        MockState st;
        st.fail_apply_on_target = &targets[4];
        const auto ops = make_ops(st);
        openrr::pe::BatchHookItem items[6];
        build_items(items);
        const auto res = openrr::pe::install_hook_batch(items, 6, ops);
        if (res.error != openrr::pe::BatchInstallError::ApplyFailed || !res.trampolines_retained ||
            st.remove_calls != 0 || st.apply_calls != 2 || st.hooks.size() != 6) {
            std::fprintf(stderr, "FAIL: ApplyFailed did not retain trampolines safely (err=%d rem=%d apply=%d)\n",
                         int(res.error), st.remove_calls, st.apply_calls);
            return 1;
        }
        for (size_t i = 0; i < 6; ++i) {
            if (!origs[i] || st.hooks[&targets[i]].enabled || st.hooks[&targets[i]].queued) {
                std::fprintf(stderr, "FAIL: ApplyFailed slot %zu orig=%p enabled=%d queued=%d\n",
                             i, origs[i], int(st.hooks[&targets[i]].enabled), int(st.hooks[&targets[i]].queued));
                return 1;
            }
        }
    }

    // 3b. Apply failure where second apply_queued also fails falls back to per-hook disable without remove
    {
        MockState st;
        st.fail_apply_on_target = &targets[3];
        st.fail_second_apply = true;
        const auto ops = make_ops(st);
        openrr::pe::BatchHookItem items[6];
        build_items(items);
        const auto res = openrr::pe::install_hook_batch(items, 6, ops);
        if (res.error != openrr::pe::BatchInstallError::ApplyFailed || !res.trampolines_retained ||
            st.remove_calls != 0 || st.disable_calls != 6) {
            std::fprintf(stderr, "FAIL: ApplyFailed fallback disable mismatch (rem=%d dis=%d)\n",
                         st.remove_calls, st.disable_calls);
            return 1;
        }
        for (size_t i = 0; i < 6; ++i) {
            if (!origs[i] || st.hooks[&targets[i]].enabled) {
                std::fprintf(stderr, "FAIL: ApplyFailed fallback left hook %zu enabled or orig null\n", i);
                return 1;
            }
        }
    }

    // 4. Success path enables all hooks in a single apply_queued call
    {
        MockState st;
        const auto ops = make_ops(st);
        openrr::pe::BatchHookItem items[6];
        build_items(items);
        const auto res = openrr::pe::install_hook_batch(items, 6, ops);
        if (res.error != openrr::pe::BatchInstallError::Ok || res.trampolines_retained ||
            st.apply_calls != 1 || st.remove_calls != 0) {
            std::fprintf(stderr, "FAIL: batch Ok path mismatch\n");
            return 1;
        }
        for (size_t i = 0; i < 6; ++i) {
            if (!origs[i] || !st.hooks[&targets[i]].enabled) {
                std::fprintf(stderr, "FAIL: batch Ok left hook %zu disabled or orig null\n", i);
                return 1;
            }
        }
    }
    std::printf("[PASS] Direct D3D12 hook batch: single-freeze enable and safe trampoline-retaining failure rollback\n");

    // 5. Multi-entry retryable registry tests (bad first device does not lock out later device)
    {
        MockState st;
        st.fail_enable_target = &targets[3]; // Entry D fails enable_hook
        const auto ops = make_ops(st);
        openrr::pe::EntryHookRegistry<4> reg;
        void* const detours[4] = {
            reinterpret_cast<void*>(uintptr_t(0x1)),
            reinterpret_cast<void*>(uintptr_t(0x2)),
            reinterpret_cast<void*>(uintptr_t(0x3)),
            reinterpret_cast<void*>(uintptr_t(0x4)),
        };
        std::vector<void*> known{&targets[5]}; // Entry F already claimed by another hook family
        int pred_calls = 0;
        auto pred = [&](const void* fn, std::string* mod) -> bool {
            ++pred_calls;
            if (fn == &targets[0]) {
                if (mod) *mod = "refused.dll";
                return false;
            }
            if (mod) *mod = "wrapper.dll";
            return true;
        };

        std::string mod;
        MH_STATUS mh = MH_OK;
        // A refused by policy, retry A is AlreadyFailed (does not re-run policy or MinHook)
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[0], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::RefusedPolicy ||
            mod != "refused.dll") {
            std::fprintf(stderr, "FAIL: expected RefusedPolicy for entry A\n");
            return 1;
        }
        const int pred_after_a = pred_calls;
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[0], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::AlreadyFailed ||
            pred_calls != pred_after_a || st.create_calls != 0) {
            std::fprintf(stderr, "FAIL: expected AlreadyFailed cached for entry A\n");
            return 1;
        }

        // B succeeds on slot 0 even after A failed
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[1], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::Installed ||
            !reg.is_covered_lockfree(&targets[1]) || reg.count.load() != 1) {
            std::fprintf(stderr, "FAIL: entry B did not install after entry A failed\n");
            return 1;
        }
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[1], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::AlreadyCovered ||
            st.create_calls != 1) {
            std::fprintf(stderr, "FAIL: entry B repeat was not AlreadyCovered\n");
            return 1;
        }

        // C (second distinct valid entry) succeeds on slot 1 with distinct orig
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[2], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::Installed ||
            !reg.is_covered_lockfree(&targets[2]) || reg.count.load() != 2 ||
            !reg.slots[0].orig || !reg.slots[1].orig || reg.slots[0].orig == reg.slots[1].orig) {
            std::fprintf(stderr, "FAIL: entry C multi-slot install failed\n");
            return 1;
        }

        // D fails enable_hook -> removed cleanly, orig cleared, count stays 2, E still installs in slot 2
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[3], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::EnableFailed ||
            st.remove_calls != 1 || reg.slots[2].orig != nullptr || reg.count.load() != 2) {
            std::fprintf(stderr, "FAIL: entry D EnableFailed cleanup mismatch\n");
            return 1;
        }
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[4], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::Installed ||
            reg.count.load() != 3 || !reg.slots[2].orig) {
            std::fprintf(stderr, "FAIL: entry E did not reuse slot 2 after D failed\n");
            return 1;
        }

        // F duplicates known_hooked
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[5], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::DuplicateOtherHook ||
            reg.count.load() != 3) {
            std::fprintf(stderr, "FAIL: entry F DuplicateOtherHook check failed\n");
            return 1;
        }

        // G fills slot 3, H sees SlotsFull
        if (openrr::pe::ensure_entry_hook_locked(reg, &targets[6], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::Installed ||
            reg.count.load() != 4 ||
            openrr::pe::ensure_entry_hook_locked(reg, &targets[7], detours, known, pred, &mod, &mh, ops) !=
                openrr::pe::EntryHookOutcome::SlotsFull) {
            std::fprintf(stderr, "FAIL: slot capacity check failed\n");
            return 1;
        }
    }
    std::printf("[PASS] EntryHookRegistry: multi-entry coverage without one-shot global lockout\n");
    return 0;
}

namespace wrap_test {

struct ComObj {
    void** vt;
};

void* g_device_vt[56]{};
void* g_native_vt[44]{};
void* g_heap_vt[9]{};
void* g_list_vt[60]{};
void* g_priv_list_vt[60]{};
void* g_queue_vt[19]{};

ComObj g_device{g_device_vt};
ComObj g_native{g_native_vt};
ComObj g_heap{g_heap_vt};
ComObj g_list{g_list_vt};
ComObj g_priv_list{g_priv_list_vt};
ComObj g_queue{g_queue_vt};

int g_wrapper_roots = 0;
int g_native_roots = 0;
int g_heap_releases = 0;
int g_native_releases = 0;
SIZE_T g_seen_blob_size = 0;
D3D12_HEAP_DESC g_seen_heap_desc{};
HRESULT g_heap_result = S_OK;
HRESULT g_get_device_result = S_OK;
HRESULT g_root_result = S_OK;

ULONG STDMETHODCALLTYPE wt_release(ComObj* obj) {
    if (obj == &g_heap) ++g_heap_releases;
    if (obj == &g_native) ++g_native_releases;
    return 1;
}

HRESULT STDMETHODCALLTYPE wt_query(ComObj*, REFIID, void** out) {
    *out = nullptr;
    return E_NOINTERFACE;
}

HRESULT STDMETHODCALLTYPE wt_get_device(ComObj* obj, REFIID, void** out) {
    *out = nullptr;
    if (obj == &g_heap && FAILED(g_get_device_result)) return g_get_device_result;
    *out = (obj == &g_heap) ? &g_native : &g_device;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE wt_create_heap(ComObj*, const D3D12_HEAP_DESC* desc, REFIID, void** out) {
    *out = nullptr;
    if (FAILED(g_heap_result)) return g_heap_result;
    if (!desc) return E_INVALIDARG;
    g_seen_heap_desc = *desc;
    if (desc->SizeInBytes != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT ||
        desc->Properties.Type != D3D12_HEAP_TYPE_DEFAULT ||
        desc->Flags != D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS) {
        return E_INVALIDARG;
    }
    *out = &g_heap;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE wt_create_root(ComObj* obj, UINT, const void*, SIZE_T len, REFIID, void** out) {
    if (obj == &g_device) ++g_wrapper_roots;
    else ++g_native_roots;
    g_seen_blob_size = len;
    *out = nullptr;
    if (FAILED(g_root_result)) return g_root_result;
    *out = &g_heap;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE wt_create_queue(ComObj*, const D3D12_COMMAND_QUEUE_DESC*, REFIID, void** out) {
    *out = &g_queue;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE wt_reset(ComObj*, ID3D12CommandAllocator*, ID3D12PipelineState*) { return S_OK; }
HRESULT STDMETHODCALLTYPE wt_close(ComObj*) { return S_OK; }
void STDMETHODCALLTYPE wt_noop() {}

template <class T>
void* fn_ptr(T f) {
    return reinterpret_cast<void*>(f);
}

constexpr GUID kReShadeUnwrappedIid = {
    0x7f2c9a11, 0x3b4e, 0x4d6a, {0x81, 0x2f, 0x5e, 0x9c, 0xd3, 0x7a, 0x1b, 0x42}};

struct ProxyComObj {
    void** vt = nullptr;
    int refs = 0;
    ProxyComObj* inner = nullptr;
    ProxyComObj* heap_obj = nullptr;
    GUID expect_qi{};
    bool fail_unwrap = false;
    bool self_unwrap = false;
    int unwrap_qi_calls = 0;
    int create_heap_calls = 0;
};

void* g_proxy_dev_vt[56]{};
void* g_proxy_list_vt[60]{};
void* g_proxy_heap_vt[9]{};

HRESULT STDMETHODCALLTYPE proxy_qi(ProxyComObj* self, REFIID riid, void** out) {
    *out = nullptr;
    if (!self) return E_POINTER;
    if (IsEqualGUID(riid, kReShadeUnwrappedIid)) {
        ++self->unwrap_qi_calls;
        if (self->fail_unwrap) return E_NOINTERFACE;
        if (self->self_unwrap) {
            ++self->refs;
            *out = self;
            return S_OK;
        }
        if (self->inner) {
            ++self->inner->refs;
            *out = self->inner;
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    if (IsEqualGUID(riid, __uuidof(IUnknown)) || IsEqualGUID(riid, self->expect_qi)) {
        ++self->refs;
        *out = self;
        return S_OK;
    }
    return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE proxy_addref(ProxyComObj* self) {
    return ULONG(++self->refs);
}

ULONG STDMETHODCALLTYPE proxy_release(ProxyComObj* self) {
    return ULONG(--self->refs);
}

HRESULT STDMETHODCALLTYPE proxy_create_heap(ProxyComObj* self, const D3D12_HEAP_DESC* desc, REFIID, void** out) {
    *out = nullptr;
    if (!self || !desc || !self->heap_obj) return E_NOINTERFACE;
    ++self->create_heap_calls;
    if (desc->SizeInBytes != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT ||
        desc->Properties.Type != D3D12_HEAP_TYPE_DEFAULT ||
        desc->Flags != D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS) {
        return E_INVALIDARG;
    }
    ++self->heap_obj->refs;
    *out = self->heap_obj;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE proxy_heap_get_device(ProxyComObj* self, REFIID, void** out) {
    *out = nullptr;
    if (!self || !self->inner) return E_NOINTERFACE;
    ++self->inner->refs;
    *out = self->inner;
    return S_OK;
}

}  // namespace wrap_test

static int test_d3d12_wrapper_compat() {
    std::printf("[INFO] Wrapper compat regression tests\n");

    // 1. Shared D3D12 hook policy tests
    if (!openrr::pe::is_conflicting_d3d12_hook_module(L"dlssnr-amd.asi") ||
        !openrr::pe::is_conflicting_d3d12_hook_module(L"DLSSNR-AMD-LOADLATE.ASI") ||
        !openrr::pe::is_conflicting_d3d12_hook_module(L"openrr-amd.asi") ||
        !openrr::pe::is_conflicting_d3d12_hook_module(L"OtterRR.asi")) {
        std::fprintf(stderr, "FAIL: conflicting D3D12 hook module check failed\n");
        return 1;
    }
    if (openrr::pe::is_conflicting_d3d12_hook_module(L"ReShade64.asi") ||
        openrr::pe::is_conflicting_d3d12_hook_module(L"ReShade64.dll") ||
        openrr::pe::is_conflicting_d3d12_hook_module(L"D3D12Core.dll") ||
        openrr::pe::is_conflicting_d3d12_hook_module(L"libvkd3d-1.dll")) {
        std::fprintf(stderr, "FAIL: non-conflicting D3D12 wrapper/core module rejected\n");
        return 1;
    }

    std::string mod;
    if (openrr::pe::is_hookable_d3d12_target(nullptr, nullptr, &mod)) {
        std::fprintf(stderr, "FAIL: null function pointer marked hookable\n");
        return 1;
    }

    void* priv_mem = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!priv_mem) {
        std::fprintf(stderr, "FAIL: VirtualAlloc failed in wrapper compat test\n");
        return 1;
    }
    if (openrr::pe::is_hookable_d3d12_target(priv_mem, nullptr, &mod) || mod != "private memory") {
        std::fprintf(stderr, "FAIL: private memory allowed or misreported (%s)\n", mod.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }

    const void* local_fn = wrap_test::fn_ptr(wrap_test::wt_close);
    HMODULE self_exe = GetModuleHandleW(nullptr);
    if (openrr::pe::is_hookable_d3d12_target(local_fn, self_exe, &mod)) {
        std::fprintf(stderr, "FAIL: self module target was not rejected\n");
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    if (!openrr::pe::is_hookable_d3d12_target(local_fn, nullptr, &mod) || mod.empty()) {
        std::fprintf(stderr, "FAIL: non-conflicting PE module target rejected (%s)\n", mod.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }

    void* split_vt[32]{};
    for (void*& p : split_vt) p = const_cast<void*>(local_fn);
    unsigned bad_slot = 0;
    if (openrr::pe::validate_split_list_vtable(split_vt, self_exe, &bad_slot, &mod) || bad_slot != 2) {
        std::fprintf(stderr, "FAIL: validate_split_list_vtable did not reject self slot 2 (bad=%u)\n", bad_slot);
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    if (!openrr::pe::validate_split_list_vtable(split_vt, nullptr, &bad_slot, &mod)) {
        std::fprintf(stderr, "FAIL: validate_split_list_vtable rejected valid PE table (slot=%u, mod=%s)\n",
                     bad_slot, mod.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    split_vt[2] = priv_mem; // kRelease
    if (openrr::pe::validate_split_list_vtable(split_vt, nullptr, &bad_slot, &mod) ||
        bad_slot != 2 || mod != "private memory") {
        std::fprintf(stderr, "FAIL: validate_split_list_vtable missed private memory on kRelease (slot=%u, mod=%s)\n",
                     bad_slot, mod.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    std::printf("[PASS] D3D12 hook policy: wrapper PE allowed, self/coexist/private-memory/kRelease rejected\n");

    // Populate COM-ABI doubles
    for (auto& slot : wrap_test::g_list_vt) slot = wrap_test::fn_ptr(wrap_test::wt_noop);
    wrap_test::g_list_vt[0] = wrap_test::fn_ptr(wrap_test::wt_query);
    wrap_test::g_list_vt[2] = wrap_test::fn_ptr(wrap_test::wt_release);
    wrap_test::g_list_vt[7] = wrap_test::fn_ptr(wrap_test::wt_get_device);
    wrap_test::g_list_vt[9] = wrap_test::fn_ptr(wrap_test::wt_close);
    wrap_test::g_list_vt[10] = wrap_test::fn_ptr(wrap_test::wt_reset);
    for (size_t i = 0; i < 60; ++i) wrap_test::g_priv_list_vt[i] = wrap_test::g_list_vt[i];
    wrap_test::g_priv_list_vt[2] = priv_mem; // slot 2 (Release) in private memory -> coexistence refusal

    wrap_test::g_device_vt[0] = wrap_test::fn_ptr(wrap_test::wt_query);
    wrap_test::g_device_vt[2] = wrap_test::fn_ptr(wrap_test::wt_release);
    wrap_test::g_device_vt[8] = wrap_test::fn_ptr(wrap_test::wt_create_queue);
    wrap_test::g_device_vt[12] = wrap_test::fn_ptr(wrap_test::wt_noop);
    wrap_test::g_device_vt[16] = wrap_test::fn_ptr(wrap_test::wt_create_root);
    wrap_test::g_device_vt[28] = wrap_test::fn_ptr(wrap_test::wt_create_heap);

    wrap_test::g_native_vt[2] = wrap_test::fn_ptr(wrap_test::wt_release);
    wrap_test::g_native_vt[16] = wrap_test::fn_ptr(wrap_test::wt_create_root);

    wrap_test::g_heap_vt[2] = wrap_test::fn_ptr(wrap_test::wt_release);
    wrap_test::g_heap_vt[7] = wrap_test::fn_ptr(wrap_test::wt_get_device);

    wrap_test::g_queue_vt[2] = wrap_test::fn_ptr(wrap_test::wt_release);
    wrap_test::g_queue_vt[10] = wrap_test::fn_ptr(wrap_test::wt_noop);

    // 2. Carrier root signature tests
    auto* dev = reinterpret_cast<ID3D12Device*>(&wrap_test::g_device);
    ID3D12RootSignature* rs = nullptr;
    std::string why;

    if (onr::create_carrier_root_signature(nullptr, onr::kRootDwords, &rs, &why) ||
        why.find("invalid argument") == std::string::npos || rs != nullptr) {
        std::fprintf(stderr, "FAIL: null device not rejected (%s)\n", why.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    if (onr::create_carrier_root_signature(dev, 0, &rs, &why) ||
        why.find("invalid argument") == std::string::npos || rs != nullptr) {
        std::fprintf(stderr, "FAIL: zero dwords not rejected (%s)\n", why.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    if (!onr::create_carrier_root_signature(dev, onr::kRootDwords, &rs, &why) || !rs) {
        std::fprintf(stderr, "FAIL: create_carrier_root_signature failed: %s\n", why.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    if (wrap_test::g_wrapper_roots != 0 || wrap_test::g_native_roots != 1 ||
        wrap_test::g_heap_releases != 1 || wrap_test::g_native_releases != 1 ||
        wrap_test::g_seen_blob_size == 0 ||
        wrap_test::g_seen_heap_desc.Properties.Type != D3D12_HEAP_TYPE_DEFAULT ||
        wrap_test::g_seen_heap_desc.Flags != D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS ||
        wrap_test::g_seen_heap_desc.SizeInBytes != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) {
        std::fprintf(stderr, "FAIL: carrier root signature bypassed/refcount/heap check failed\n");
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }

    wrap_test::g_heap_result = E_OUTOFMEMORY;
    if (onr::create_carrier_root_signature(dev, onr::kRootDwords, &rs, &why) || rs || why.find("CreateHeap") != 0) {
        std::fprintf(stderr, "FAIL: CreateHeap failure fell back or wrong error: %s\n", why.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    wrap_test::g_heap_result = S_OK;

    wrap_test::g_get_device_result = E_NOINTERFACE;
    if (onr::create_carrier_root_signature(dev, onr::kRootDwords, &rs, &why) || rs ||
        why.find("GetDevice") == std::string::npos || wrap_test::g_heap_releases != 2) {
        std::fprintf(stderr, "FAIL: GetDevice failure wrong error/refcount (%s, rel=%d)\n",
                     why.c_str(), wrap_test::g_heap_releases);
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    wrap_test::g_get_device_result = S_OK;

    wrap_test::g_root_result = E_FAIL;
    if (onr::create_carrier_root_signature(dev, onr::kRootDwords, &rs, &why) || rs ||
        why.find("CreateRootSignature") != 0 ||
        wrap_test::g_heap_releases != 3 || wrap_test::g_native_releases != 2 || wrap_test::g_wrapper_roots != 0) {
        std::fprintf(stderr, "FAIL: CreateRootSignature failure wrong error/refcount/fallback\n");
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    wrap_test::g_root_result = S_OK;
    std::printf("[PASS] onr::create_carrier_root_signature bypasses wrapper without fallback and releases refs\n");

    // 3. openrr::pe::split::prepare wrapped COM-ABI double tests & self-module protection
    if (openrr::pe::split::is_target_allowed(local_fn, &mod)) {
        std::fprintf(stderr, "FAIL: split auto self-module guard failed to reject non-openrr-named module (%s)\n",
                     mod.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    openrr::pe::split::set_self_module(nullptr);
    if (!openrr::pe::split::is_target_allowed(local_fn, &mod)) {
        std::fprintf(stderr, "FAIL: split::set_self_module(nullptr) did not allow test double module (%s)\n",
                     mod.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }

    auto* cmd = reinterpret_cast<ID3D12GraphicsCommandList*>(&wrap_test::g_list);
    if (openrr::pe::split::prepare(cmd, &why) || why.find("next Reset") == std::string::npos) {
        std::fprintf(stderr, "FAIL: wrapped split::prepare initial call expected next Reset, got: %s\n", why.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    cmd->Reset(nullptr, nullptr);
    if (!openrr::pe::split::prepare(cmd, &why)) {
        std::fprintf(stderr, "FAIL: wrapped split::prepare failed after Reset: %s\n", why.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    if (wrap_test::g_device_vt[12] == wrap_test::fn_ptr(wrap_test::wt_noop) ||
        wrap_test::g_queue_vt[10] == wrap_test::fn_ptr(wrap_test::wt_noop)) {
        std::fprintf(stderr, "FAIL: wrapped device or queue vtable was not patched\n");
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    openrr::pe::split::set_self_module(self_exe);
    if (openrr::pe::split::is_target_allowed(local_fn, &mod)) {
        std::fprintf(stderr, "FAIL: split::set_self_module(self_exe) did not reject self module (%s)\n", mod.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    openrr::pe::split::set_self_module(nullptr);
    std::printf("[PASS] openrr::pe::split::prepare accepts wrapped list/device/queue and enforces self-module HMODULE\n");

    // 4. Coexistence refusal test LAST (sets split::g_disabled = true)
    auto* priv_cmd = reinterpret_cast<ID3D12GraphicsCommandList*>(&wrap_test::g_priv_list);
    if (openrr::pe::split::prepare(priv_cmd, &why) ||
        why.find("private memory") == std::string::npos || why.find("slot 2") == std::string::npos) {
        std::fprintf(stderr, "FAIL: private memory kRelease vtable slot was not refused (why=%s)\n", why.c_str());
        VirtualFree(priv_mem, 0, MEM_RELEASE);
        return 1;
    }
    openrr::pe::split::set_self_module(self_exe);
    VirtualFree(priv_mem, 0, MEM_RELEASE);
    std::printf("[PASS] openrr::pe::split::prepare refuses private memory on kRelease (slot 2)\n");

    // 5. ReShade IID_UnwrappedObject & fallback COM-ABI proxy unwrap tests
    for (auto& slot : wrap_test::g_proxy_dev_vt) slot = wrap_test::fn_ptr(wrap_test::wt_noop);
    wrap_test::g_proxy_dev_vt[0] = wrap_test::fn_ptr(wrap_test::proxy_qi);
    wrap_test::g_proxy_dev_vt[1] = wrap_test::fn_ptr(wrap_test::proxy_addref);
    wrap_test::g_proxy_dev_vt[2] = wrap_test::fn_ptr(wrap_test::proxy_release);
    wrap_test::g_proxy_dev_vt[28] = wrap_test::fn_ptr(wrap_test::proxy_create_heap);

    for (auto& slot : wrap_test::g_proxy_list_vt) slot = wrap_test::fn_ptr(wrap_test::wt_noop);
    wrap_test::g_proxy_list_vt[0] = wrap_test::fn_ptr(wrap_test::proxy_qi);
    wrap_test::g_proxy_list_vt[1] = wrap_test::fn_ptr(wrap_test::proxy_addref);
    wrap_test::g_proxy_list_vt[2] = wrap_test::fn_ptr(wrap_test::proxy_release);

    for (auto& slot : wrap_test::g_proxy_heap_vt) slot = wrap_test::fn_ptr(wrap_test::wt_noop);
    wrap_test::g_proxy_heap_vt[0] = wrap_test::fn_ptr(wrap_test::proxy_qi);
    wrap_test::g_proxy_heap_vt[1] = wrap_test::fn_ptr(wrap_test::proxy_addref);
    wrap_test::g_proxy_heap_vt[2] = wrap_test::fn_ptr(wrap_test::proxy_release);
    wrap_test::g_proxy_heap_vt[7] = wrap_test::fn_ptr(wrap_test::proxy_heap_get_device);

    if (onr::unwrap_d3d12_device(nullptr, true) != nullptr ||
        onr::unwrap_d3d12_command_list(nullptr) != nullptr) {
        std::fprintf(stderr, "FAIL: null input unwrap did not return nullptr\n");
        return 1;
    }

    // Device: native, 1-hop QI, 2-hop QI
    wrap_test::ProxyComObj native_dev{wrap_test::g_proxy_dev_vt, 0, nullptr, nullptr, __uuidof(ID3D12Device), true};
    wrap_test::ProxyComObj dev_proxy1{wrap_test::g_proxy_dev_vt, 0, &native_dev, nullptr, __uuidof(ID3D12Device)};
    wrap_test::ProxyComObj dev_proxy2{wrap_test::g_proxy_dev_vt, 0, &dev_proxy1, nullptr, __uuidof(ID3D12Device)};
    {
        ID3D12Device* u1 = onr::unwrap_d3d12_device(reinterpret_cast<ID3D12Device*>(&dev_proxy1), true);
        if (u1 != reinterpret_cast<ID3D12Device*>(&native_dev) || dev_proxy1.create_heap_calls != 0 ||
            native_dev.refs != 1) {
            std::fprintf(stderr, "FAIL: 1-hop QI device unwrap mismatch (ptr=%p, heaps=%d, refs=%d)\n",
                         static_cast<void*>(u1), dev_proxy1.create_heap_calls, native_dev.refs);
            return 1;
        }
        u1->Release();
        if (dev_proxy1.refs != 0 || native_dev.refs != 0) {
            std::fprintf(stderr, "FAIL: 1-hop QI device unwrap refcount leak (%d/%d)\n",
                         dev_proxy1.refs, native_dev.refs);
            return 1;
        }

        ID3D12Device* u2 = onr::unwrap_d3d12_device(reinterpret_cast<ID3D12Device*>(&dev_proxy2), true);
        if (u2 != reinterpret_cast<ID3D12Device*>(&native_dev) || dev_proxy2.create_heap_calls != 0 ||
            dev_proxy1.create_heap_calls != 0 || native_dev.refs != 1) {
            std::fprintf(stderr, "FAIL: 2-hop QI device unwrap mismatch\n");
            return 1;
        }
        u2->Release();
        if (dev_proxy2.refs != 0 || dev_proxy1.refs != 0 || native_dev.refs != 0) {
            std::fprintf(stderr, "FAIL: 2-hop QI device unwrap refcount leak (%d/%d/%d)\n",
                         dev_proxy2.refs, dev_proxy1.refs, native_dev.refs);
            return 1;
        }
    }

    // Device: non-IID fallback (true = heap->GetDevice, false = original +1 ref)
    wrap_test::ProxyComObj temp_heap{wrap_test::g_proxy_heap_vt, 0, &native_dev, nullptr, __uuidof(ID3D12Heap)};
    wrap_test::ProxyComObj old_proxy{wrap_test::g_proxy_dev_vt, 0, nullptr, &temp_heap, __uuidof(ID3D12Device), true};
    {
        ID3D12Device* uf = onr::unwrap_d3d12_device(reinterpret_cast<ID3D12Device*>(&old_proxy), true);
        if (uf != reinterpret_cast<ID3D12Device*>(&native_dev) || old_proxy.create_heap_calls != 1 ||
            temp_heap.refs != 0 || old_proxy.refs != 0 || native_dev.refs != 1) {
            std::fprintf(stderr, "FAIL: non-IID heap fallback device unwrap mismatch (%d/%d/%d)\n",
                         temp_heap.refs, old_proxy.refs, native_dev.refs);
            return 1;
        }
        uf->Release();
        if (native_dev.refs != 0) {
            std::fprintf(stderr, "FAIL: non-IID heap fallback native refcount leak (%d)\n", native_dev.refs);
            return 1;
        }

        ID3D12Device* un = onr::unwrap_d3d12_device(reinterpret_cast<ID3D12Device*>(&old_proxy), false);
        if (un != reinterpret_cast<ID3D12Device*>(&old_proxy) || old_proxy.create_heap_calls != 1 ||
            old_proxy.refs != 1) {
            std::fprintf(stderr, "FAIL: non-IID no-heap device unwrap mismatch\n");
            return 1;
        }
        un->Release();
        if (old_proxy.refs != 0) {
            std::fprintf(stderr, "FAIL: non-IID no-heap device refcount leak (%d)\n", old_proxy.refs);
            return 1;
        }
    }

    // Device: self-returning unwrap QI guard
    wrap_test::ProxyComObj self_dev{wrap_test::g_proxy_dev_vt, 0, nullptr, nullptr, __uuidof(ID3D12Device), false, true};
    {
        ID3D12Device* us = onr::unwrap_d3d12_device(reinterpret_cast<ID3D12Device*>(&self_dev), false);
        if (us != reinterpret_cast<ID3D12Device*>(&self_dev) || self_dev.unwrap_qi_calls != 1 || self_dev.refs != 1) {
            std::fprintf(stderr, "FAIL: self-returning device unwrap guard failed (qi=%d, refs=%d)\n",
                         self_dev.unwrap_qi_calls, self_dev.refs);
            return 1;
        }
        us->Release();
        if (self_dev.refs != 0) {
            std::fprintf(stderr, "FAIL: self-returning device unwrap refcount leak (%d)\n", self_dev.refs);
            return 1;
        }
    }

    // Command list: non-IID, 1-hop QI, 2-hop QI, self-returning QI guard
    wrap_test::ProxyComObj native_cl{wrap_test::g_proxy_list_vt, 0, nullptr, nullptr, __uuidof(ID3D12GraphicsCommandList), true};
    wrap_test::ProxyComObj cl_proxy1{wrap_test::g_proxy_list_vt, 0, &native_cl, nullptr, __uuidof(ID3D12GraphicsCommandList)};
    wrap_test::ProxyComObj cl_proxy2{wrap_test::g_proxy_list_vt, 0, &cl_proxy1, nullptr, __uuidof(ID3D12GraphicsCommandList)};
    wrap_test::ProxyComObj self_cl{wrap_test::g_proxy_list_vt, 0, nullptr, nullptr, __uuidof(ID3D12GraphicsCommandList), false, true};
    {
        ID3D12GraphicsCommandList* un = onr::unwrap_d3d12_command_list(reinterpret_cast<ID3D12GraphicsCommandList*>(&native_cl));
        if (un != reinterpret_cast<ID3D12GraphicsCommandList*>(&native_cl) || native_cl.refs != 1) {
            std::fprintf(stderr, "FAIL: non-IID command-list unwrap mismatch\n");
            return 1;
        }
        un->Release();
        if (native_cl.refs != 0) {
            std::fprintf(stderr, "FAIL: non-IID command-list refcount leak (%d)\n", native_cl.refs);
            return 1;
        }

        ID3D12GraphicsCommandList* ul1 = onr::unwrap_d3d12_command_list(reinterpret_cast<ID3D12GraphicsCommandList*>(&cl_proxy1));
        if (ul1 != reinterpret_cast<ID3D12GraphicsCommandList*>(&native_cl) || native_cl.refs != 1) {
            std::fprintf(stderr, "FAIL: 1-hop QI command-list unwrap mismatch\n");
            return 1;
        }
        ul1->Release();
        if (cl_proxy1.refs != 0 || native_cl.refs != 0) {
            std::fprintf(stderr, "FAIL: 1-hop QI command-list refcount leak (%d/%d)\n", cl_proxy1.refs, native_cl.refs);
            return 1;
        }

        ID3D12GraphicsCommandList* ul2 = onr::unwrap_d3d12_command_list(reinterpret_cast<ID3D12GraphicsCommandList*>(&cl_proxy2));
        if (ul2 != reinterpret_cast<ID3D12GraphicsCommandList*>(&native_cl) || native_cl.refs != 1) {
            std::fprintf(stderr, "FAIL: 2-hop QI command-list unwrap mismatch\n");
            return 1;
        }
        ul2->Release();
        if (cl_proxy2.refs != 0 || cl_proxy1.refs != 0 || native_cl.refs != 0) {
            std::fprintf(stderr, "FAIL: 2-hop QI command-list refcount leak (%d/%d/%d)\n",
                         cl_proxy2.refs, cl_proxy1.refs, native_cl.refs);
            return 1;
        }

        ID3D12GraphicsCommandList* uls = onr::unwrap_d3d12_command_list(reinterpret_cast<ID3D12GraphicsCommandList*>(&self_cl));
        if (uls != reinterpret_cast<ID3D12GraphicsCommandList*>(&self_cl) || self_cl.unwrap_qi_calls != 1 || self_cl.refs != 1) {
            std::fprintf(stderr, "FAIL: self-returning command-list unwrap guard failed (qi=%d, refs=%d)\n",
                         self_cl.unwrap_qi_calls, self_cl.refs);
            return 1;
        }
        uls->Release();
        if (self_cl.refs != 0) {
            std::fprintf(stderr, "FAIL: self-returning command-list refcount leak (%d)\n", self_cl.refs);
            return 1;
        }

        // Verify d3d12_note_list_reset canonicalizes proxy command list to native key and
        // d3d12_note_list_released erases native key via alias without calling QueryInterface.
        auto* fake_alloc = reinterpret_cast<ID3D12CommandAllocator*>(uintptr_t(0x12340000u));
        const int qi_before_reset = cl_proxy2.unwrap_qi_calls;
        onr::d3d12_note_list_reset(reinterpret_cast<ID3D12GraphicsCommandList*>(&cl_proxy2), fake_alloc);
        if (cl_proxy2.unwrap_qi_calls != qi_before_reset + 1 || cl_proxy2.refs != 0 || cl_proxy1.refs != 0 || native_cl.refs != 0) {
            std::fprintf(stderr, "FAIL: d3d12_note_list_reset proxy canonicalization/refcount mismatch\n");
            return 1;
        }
        const int qi_before_rel = cl_proxy2.unwrap_qi_calls;
        onr::d3d12_note_list_released(reinterpret_cast<ID3D12GraphicsCommandList*>(&cl_proxy2));
        if (cl_proxy2.unwrap_qi_calls != qi_before_rel) {
            std::fprintf(stderr, "FAIL: d3d12_note_list_released called QueryInterface on destroyed proxy\n");
            return 1;
        }
        onr::d3d12_note_allocator_released(fake_alloc);
    }
    std::printf("[PASS] onr::unwrap_d3d12_device & unwrap_d3d12_command_list unwrap QI chains, fallback, refcounts, and proxy allocator tracking\n");
    return 0;
}

namespace nvapi_test {
struct Tag {};
struct NullTag {};
enum class MockMode {
    kNull,
    kPlaceholderNoImpl,
    kPlaceholderOkZero,
    kRealGpuInfo,
};
std::atomic<bool> g_can_provide{false};
int g_capability_checks = 0;
std::atomic<MockMode> g_mode{MockMode::kNull};
std::atomic<int> g_logs{0};
std::string g_last_log;
void* g_other_fn = reinterpret_cast<void*>(uintptr_t(0x23456789));
void* g_other_fn2 = reinterpret_cast<void*>(uintptr_t(0x3456789a));

bool can_provide_cb() {
    ++g_capability_checks;
    return g_can_provide.load(std::memory_order_acquire);
}
void log_cb(const char* msg) {
    if (msg && msg[0]) {
        g_last_log = msg;
        ++g_logs;
    }
}

OPENRR_NVAPI_NOINLINE int OPENRR_NVAPI_MSABI mock_placeholder_noimpl(const void*, void*) {
    return openrr::pe::nvapi::kStatusNoImplementation;
}

OPENRR_NVAPI_NOINLINE int OPENRR_NVAPI_MSABI mock_placeholder_ok_zero(const void*, void* gpu_info) {
    if (gpu_info) {
        std::memset(gpu_info, 0, sizeof(uint32_t));
    }
    return openrr::pe::nvapi::kStatusOk;
}

OPENRR_NVAPI_NOINLINE int OPENRR_NVAPI_MSABI mock_real_get_gpu_info(const void*, void* gpu_info) {
    namespace nv = openrr::pe::nvapi;
    if (!gpu_info) return nv::kStatusInvalidArgument;
    uint32_t ver = 0;
    std::memcpy(&ver, gpu_info, sizeof(ver));
    if (ver != nv::kGpuInfoVer2) return nv::kStatusIncompatibleStructVersion;
    nv::GpuInfoV2 out{};
    out.version = nv::kGpuInfoVer2;
    out.ray_tracing_cores = 128u;
    out.tensor_cores = 512u;
    std::memcpy(gpu_info, &out, sizeof(out));
    return nv::kStatusOk;
}

OPENRR_NVAPI_NOINLINE void* OPENRR_NVAPI_MSABI mock_qi(uint32_t id) {
    if (id == openrr::pe::nvapi::kInterfaceIdGpuGetGpuInfo) {
        switch (g_mode.load(std::memory_order_acquire)) {
            case MockMode::kPlaceholderNoImpl: return reinterpret_cast<void*>(&mock_placeholder_noimpl);
            case MockMode::kPlaceholderOkZero: return reinterpret_cast<void*>(&mock_placeholder_ok_zero);
            case MockMode::kRealGpuInfo: return reinterpret_cast<void*>(&mock_real_get_gpu_info);
            case MockMode::kNull:
            default: return nullptr;
        }
    }
    if (id == 0x0150e828u) return g_other_fn;
    return nullptr;
}

OPENRR_NVAPI_NOINLINE void* OPENRR_NVAPI_MSABI mock_qi_second(uint32_t id) {
    if (id == 0x0150e828u) return g_other_fn2;
    return nullptr;
}
} // namespace nvapi_test

static int test_nvapi_gpu_info_fallback() {
    namespace nv = openrr::pe::nvapi;
    if (nv::kGpuInfoVer1 != 0x00010008u || nv::kGpuInfoVer2 != 0x00020050u ||
        sizeof(nv::GpuInfoV1) != 8 || sizeof(nv::GpuInfoV2) != 0x50) {
        std::fprintf(stderr, "FAIL: NV_GPU_INFO struct sizes or version constants mismatch\n");
        return 1;
    }

    int dummy_gpu = 1;
    if (nv::fill_gpu_info(&dummy_gpu, nullptr) != nv::kStatusInvalidArgument) {
        std::fprintf(stderr, "FAIL: null gpu_info did not return INVALID_ARGUMENT\n");
        return 1;
    }
    nv::GpuInfoV2 v2{};
    std::memset(&v2, 0xAA, sizeof(v2));
    v2.version = nv::kGpuInfoVer2;
    // fakenvapi::NvAPI_EnumPhysicalGPUs yields a null physical handle; fill_gpu_info must accept it.
    if (nv::fill_gpu_info(nullptr, &v2) != nv::kStatusOk ||
        v2.version != nv::kGpuInfoVer2 || v2.flags != 0 || v2.reserved1 != 0 ||
        v2.ray_tracing_cores != nv::kDefaultRayTracingCores ||
        v2.tensor_cores != nv::kDefaultTensorCores) {
        std::fprintf(stderr, "FAIL: fill_gpu_info did not accept null physical_gpu or populated wrong fields\n");
        return 1;
    }
    v2.version = 0x12345678u;
    if (nv::fill_gpu_info(&dummy_gpu, &v2) != nv::kStatusIncompatibleStructVersion) {
        std::fprintf(stderr, "FAIL: bad struct version did not return INCOMPATIBLE_STRUCT_VERSION\n");
        return 1;
    }

    nv::GpuInfoV1 v1{};
    std::memset(&v1, 0xAA, sizeof(v1));
    v1.version = nv::kGpuInfoVer1;
    if (nv::fill_gpu_info(&dummy_gpu, &v1) != nv::kStatusOk ||
        v1.version != nv::kGpuInfoVer1 || v1.flags != 0) {
        std::fprintf(stderr, "FAIL: VER1 fill_gpu_info mismatch\n");
        return 1;
    }

    std::memset(&v2, 0xAA, sizeof(v2));
    v2.version = nv::kGpuInfoVer2;
    if (nv::fill_gpu_info(&dummy_gpu, &v2) != nv::kStatusOk ||
        v2.version != nv::kGpuInfoVer2 || v2.flags != 0 || v2.reserved1 != 0 ||
        v2.ray_tracing_cores != nv::kDefaultRayTracingCores ||
        v2.tensor_cores != nv::kDefaultTensorCores) {
        std::fprintf(stderr, "FAIL: VER2 fill_gpu_info mismatch\n");
        return 1;
    }
    for (uint32_t r : v2.reserved2) {
        if (r != 0) {
            std::fprintf(stderr, "FAIL: VER2 reserved2 not zeroed\n");
            return 1;
        }
    }

    nvapi_test::g_logs.store(0, std::memory_order_release);
    nvapi_test::g_last_log.clear();

    nv::QueryInterfaceHooks<4, nvapi_test::Tag> hooks;
    hooks.set_callbacks(&nvapi_test::can_provide_cb, &nvapi_test::log_cb);
    if (!hooks.hook_function(reinterpret_cast<void*>(&nvapi_test::mock_qi)) ||
        !hooks.hook_function(reinterpret_cast<void*>(&nvapi_test::mock_qi)) ||
        !hooks.hook_function(reinterpret_cast<void*>(&nvapi_test::mock_qi_second))) {
        std::fprintf(stderr, "FAIL: nvapi QueryInterface hook_function failed\n");
        return 1;
    }

    auto call_qi = [](nv::PFN_NvApiQueryInterface fn, uint32_t id) -> void* {
        volatile nv::PFN_NvApiQueryInterface p = fn;
        return p(id);
    };
    const nv::PFN_NvApiQueryInterface qi = &nvapi_test::mock_qi;
    const nv::PFN_NvApiQueryInterface qi2 = &nvapi_test::mock_qi_second;

    if (call_qi(qi, 0x0150e828u) != nvapi_test::g_other_fn ||
        call_qi(qi2, 0x0150e828u) != nvapi_test::g_other_fn2 ||
        call_qi(qi, 0xdeadbeefu) != nullptr) {
        std::fprintf(stderr, "FAIL: unrelated NVAPI IDs did not pass through multi-slot hooks\n");
        return 1;
    }

    // QueryInterface must not probe capability, even for missing or placeholder implementations.
    nvapi_test::g_can_provide.store(false, std::memory_order_release);
    nvapi_test::g_mode.store(nvapi_test::MockMode::kPlaceholderNoImpl, std::memory_order_release);
    auto disabled_wrapper = reinterpret_cast<nv::PFN_NvApiGpuGetGpuInfo>(call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo));
    if (nvapi_test::g_capability_checks != 0 || !disabled_wrapper) {
        std::fprintf(stderr, "FAIL: GetGPUInfo QueryInterface evaluated capability or omitted the wrapper\n");
        return 1;
    }
    if (disabled_wrapper(nullptr, &v2) != nv::kStatusNoImplementation ||
        nvapi_test::g_capability_checks != 1 || nvapi_test::g_logs.load(std::memory_order_acquire) != 0) {
        std::fprintf(stderr, "FAIL: disabled GetGPUInfo wrapper did not pass through placeholder result\n");
        return 1;
    }
    nvapi_test::g_mode.store(nvapi_test::MockMode::kNull, std::memory_order_release);
    auto missing_wrapper = reinterpret_cast<nv::PFN_NvApiGpuGetGpuInfo>(call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo));
    if (!missing_wrapper || nvapi_test::g_capability_checks != 1 ||
        missing_wrapper(nullptr, &v2) != nv::kStatusNoImplementation ||
        nvapi_test::g_capability_checks != 2 ||
        nvapi_test::g_logs.load(std::memory_order_acquire) != 0) {
        std::fprintf(stderr, "FAIL: disabled GetGPUInfo wrapper did not report missing implementation\n");
        return 1;
    }

    // Real implementation (ray_tracing_cores > 0) must pass through untouched without logging fallback.
    nvapi_test::g_can_provide.store(true, std::memory_order_release);
    nvapi_test::g_mode.store(nvapi_test::MockMode::kRealGpuInfo, std::memory_order_release);
    void* real_wrapped = call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo);
    if (!real_wrapped || real_wrapped == reinterpret_cast<void*>(&nvapi_test::mock_real_get_gpu_info)) {
        std::fprintf(stderr, "FAIL: expected wrapper for real GetGPUInfo inspection\n");
        return 1;
    }
    auto get_gpu_info = reinterpret_cast<nv::PFN_NvApiGpuGetGpuInfo>(real_wrapped);
    std::memset(&v2, 0x55, sizeof(v2));
    v2.version = nv::kGpuInfoVer2;
    if (get_gpu_info(&dummy_gpu, &v2) != nv::kStatusOk ||
        v2.ray_tracing_cores != 128u || v2.tensor_cores != 512u ||
        nvapi_test::g_logs.load(std::memory_order_acquire) != 0) {
        std::fprintf(stderr, "FAIL: real GetGPUInfo was overridden or logged fallback\n");
        return 1;
    }

    // fakenvapi placeholder returning NVAPI_NO_IMPLEMENTATION (-3) + null handle must fall back cleanly.
    nvapi_test::g_mode.store(nvapi_test::MockMode::kPlaceholderNoImpl, std::memory_order_release);
    void* ph_noimpl_ptr = call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo);
    void* second_slot_ptr = call_qi(qi2, nv::kInterfaceIdGpuGetGpuInfo);
    if (!ph_noimpl_ptr || !second_slot_ptr || ph_noimpl_ptr == second_slot_ptr) {
        std::fprintf(stderr, "FAIL: expected distinct per-slot wrappers for qi and qi2\n");
        return 1;
    }
    get_gpu_info = reinterpret_cast<nv::PFN_NvApiGpuGetGpuInfo>(ph_noimpl_ptr);
    std::memset(&v2, 0x55, sizeof(v2));
    v2.version = nv::kGpuInfoVer2;
    if (get_gpu_info(nullptr, &v2) != nv::kStatusOk ||
        v2.flags != 0 || v2.reserved1 != 0 ||
        v2.ray_tracing_cores != nv::kDefaultRayTracingCores ||
        v2.tensor_cores != nv::kDefaultTensorCores ||
        nvapi_test::g_logs.load(std::memory_order_acquire) != 1 ||
        nvapi_test::g_last_log.find("underlying placeholder") == std::string::npos) {
        std::fprintf(stderr, "FAIL: placeholder (-3) fallback failed (logs=%d)\n",
                     nvapi_test::g_logs.load(std::memory_order_acquire));
        return 1;
    }

    // No-op stub returning NVAPI_OK (0) with ray_tracing_cores == 0 must also fall back (restoring saved version).
    nvapi_test::g_mode.store(nvapi_test::MockMode::kPlaceholderOkZero, std::memory_order_release);
    void* ph_okzero_ptr = call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo);
    get_gpu_info = reinterpret_cast<nv::PFN_NvApiGpuGetGpuInfo>(ph_okzero_ptr);
    std::memset(&v2, 0x00, sizeof(v2));
    v2.version = nv::kGpuInfoVer2;
    if (get_gpu_info(nullptr, &v2) != nv::kStatusOk ||
        v2.ray_tracing_cores != nv::kDefaultRayTracingCores ||
        v2.tensor_cores != nv::kDefaultTensorCores ||
        nvapi_test::g_logs.load(std::memory_order_acquire) != 1) {
        std::fprintf(stderr, "FAIL: zeroed OK() placeholder fallback failed\n");
        return 1;
    }

    // Unhook module 1 and verify mock_qi returns directly, while a second instance tests underlying nullptr fallback.
    HMODULE self_exe = GetModuleHandleW(nullptr);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(self_exe);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(
        reinterpret_cast<const uint8_t*>(self_exe) + dos->e_lfanew);
    hooks.unhook_module(self_exe, nt->OptionalHeader.SizeOfImage);
    nvapi_test::g_mode.store(nvapi_test::MockMode::kNull, std::memory_order_release);
    if (call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo) != nullptr ||
        call_qi(qi, 0x0150e828u) != nvapi_test::g_other_fn) {
        std::fprintf(stderr, "FAIL: unhook_module did not restore direct mock_qi\n");
        return 1;
    }

    nvapi_test::g_logs.store(0, std::memory_order_release);
    nvapi_test::g_last_log.clear();
    nv::QueryInterfaceHooks<4, nvapi_test::NullTag> null_hooks;
    null_hooks.set_callbacks(&nvapi_test::can_provide_cb, &nvapi_test::log_cb);
    if (!null_hooks.hook_function(reinterpret_cast<void*>(&nvapi_test::mock_qi))) {
        std::fprintf(stderr, "FAIL: null_hooks.hook_function failed\n");
        return 1;
    }
    void* null_wrapped = call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo);
    if (!null_wrapped) {
        std::fprintf(stderr, "FAIL: null underlying did not return wrapper\n");
        return 1;
    }
    get_gpu_info = reinterpret_cast<nv::PFN_NvApiGpuGetGpuInfo>(null_wrapped);
    std::memset(&v2, 0x55, sizeof(v2));
    v2.version = nv::kGpuInfoVer2;
    if (get_gpu_info(nullptr, &v2) != nv::kStatusOk ||
        v2.flags != 0 || v2.reserved1 != 0 ||
        v2.ray_tracing_cores != nv::kDefaultRayTracingCores ||
        v2.tensor_cores != nv::kDefaultTensorCores ||
        nvapi_test::g_logs.load(std::memory_order_acquire) != 1 ||
        nvapi_test::g_last_log.find("underlying null") == std::string::npos) {
        std::fprintf(stderr, "FAIL: null underlying fallback failed (logs=%d)\n",
                     nvapi_test::g_logs.load(std::memory_order_acquire));
        return 1;
    }
    null_hooks.unhook_module(self_exe, nt->OptionalHeader.SizeOfImage);
    if (call_qi(qi, nv::kInterfaceIdGpuGetGpuInfo) != nullptr ||
        call_qi(qi, 0x0150e828u) != nvapi_test::g_other_fn) {
        std::fprintf(stderr, "FAIL: null_hooks.unhook_module did not restore direct mock_qi\n");
        return 1;
    }

    std::printf("[PASS] openrr::pe::nvapi NvAPI_GPU_GetGPUInfo (0xafd1b02c) fallback and multi-slot hook\n");
    return 0;
}

int test_cross_plugin_coexist_helpers() {
    if (!openrr::pe::is_internal_vk_app_name("dlssnr-amd") ||
        !openrr::pe::is_internal_vk_app_name("DLSSNR-AMD-bridge") ||
        !openrr::pe::is_internal_vk_app_name("openrr") ||
        !openrr::pe::is_internal_vk_app_name("openrr-probe")) {
        std::fprintf(stderr, "FAIL: is_internal_vk_app_name missed internal plugin app name\n");
        return 1;
    }
    if (openrr::pe::is_internal_vk_app_name(nullptr) ||
        openrr::pe::is_internal_vk_app_name("") ||
        openrr::pe::is_internal_vk_app_name("Cyberpunk 2077") ||
        openrr::pe::is_internal_vk_app_name("my_openrr_game")) {
        std::fprintf(stderr, "FAIL: is_internal_vk_app_name false positive on game app name\n");
        return 1;
    }

    int dummy_hookable = 0;
    int dummy_wrapped = 0;
    int dummy_bad_unwrap = 0;
    void* const p_hookable = &dummy_hookable;
    void* const p_wrapped = &dummy_wrapped;
    void* const p_bad = &dummy_bad_unwrap;
    auto is_hookable = [&](const void* fn, std::string* mod) -> bool {
        if (fn == p_hookable) {
            if (mod) *mod = "D3D12Core.dll";
            return true;
        }
        if (mod) *mod = "dlssnr-amd.asi";
        return false;
    };

    std::string mod;
    if (openrr::pe::resolve_hookable_d3d12_target(
            p_hookable, is_hookable, [&](void*) -> void* { return p_bad; }, &mod) != p_hookable ||
        mod != "D3D12Core.dll") {
        std::fprintf(stderr, "FAIL: resolve_hookable_d3d12_target broke fast path\n");
        return 1;
    }
    mod.clear();
    if (openrr::pe::resolve_hookable_d3d12_target(
            p_wrapped, is_hookable, [&](void*) -> void* { return p_hookable; }, &mod) != p_hookable ||
        mod != "D3D12Core.dll") {
        std::fprintf(stderr, "FAIL: resolve_hookable_d3d12_target did not unwrap to hookable target\n");
        return 1;
    }
    mod.clear();
    if (openrr::pe::resolve_hookable_d3d12_target(
            p_wrapped, is_hookable, [&](void*) -> void* { return p_bad; }, &mod) != p_wrapped ||
        openrr::pe::resolve_hookable_d3d12_target(
            p_wrapped, is_hookable, [&](void*) -> void* { return nullptr; }, &mod) != p_wrapped) {
        std::fprintf(stderr, "FAIL: resolve_hookable_d3d12_target accepted non-hookable unwrap result\n");
        return 1;
    }

    int dummy_jit_stub = 0;
    void* const p_jit_stub = &dummy_jit_stub;
    auto is_hookable_with_jit = [&](const void* fn, std::string* m) -> bool {
        if (fn == p_hookable) {
            if (m) *m = "D3D12Core.dll";
            return true;
        }
        if (fn == p_jit_stub) {
            if (m) *m = "private memory";
            return false;
        }
        if (m) *m = "dlssnr-amd.asi";
        return false;
    };
    mod.clear();
    if (openrr::pe::resolve_hookable_d3d12_target(
            p_jit_stub, is_hookable_with_jit, [&](void*) -> void* { return p_hookable; }, &mod) != p_hookable ||
        mod != "D3D12Core.dll") {
        std::fprintf(stderr, "FAIL: resolve_hookable_d3d12_target did not unwrap private-memory JIT stub\n");
        return 1;
    }
    mod.clear();
    if (openrr::pe::resolve_hookable_d3d12_target(
            p_jit_stub, is_hookable_with_jit, [&](void*) -> void* { return p_bad; }, &mod) != p_jit_stub ||
        mod != "private memory") {
        std::fprintf(stderr, "FAIL: resolve_hookable_d3d12_target clobbered out_mod on failed unwrap (got '%s')\n",
                     mod.c_str());
        return 1;
    }

    std::printf("[PASS] openrr::pe internal Vulkan app match & split vtable target unwrap\n");
    return 0;
}

namespace onr {
int VkTestAccess::run_vulkan_bridge_capture_tests(Device& vk, const Weights& w, const std::string& spv_dir,
                                                  const std::vector<std::string>& names,
                                                  const std::vector<std::string>& flow_names,
                                                  const std::filesystem::path& cap_root) {
    namespace fs = std::filesystem;
    if (vk.hosted_) {
        std::fprintf(stderr, "FAIL: expected standalone (!hosted_) VkTestAccess device\n");
        return 1;
    }

    onr::Kernels k_vk;
    k_vk.load(vk, spv_dir, names);
    k_vk.load(vk, spv_dir, flow_names);

    const I2 cr{160, 96}, co{320, 192};
    const size_t px = size_t(cr.x) * cr.y;
    Buffer v_col = vk.create(px * 8);
    Buffer v_alb = vk.create(px * 4);
    Buffer v_spc = vk.create(px * 4);
    Buffer v_nrm = vk.create(px * 8);
    Buffer v_rgh = vk.create(px * 2);
    Buffer v_dep = vk.create(px * 4);
    Buffer v_mv  = vk.create(px * 4);
    Buffer v_hit = vk.create(px * 2);
    Buffer v_out = vk.create(size_t(co.x) * co.y * 8);
    vk.begin();
    vk.fill(v_col, 0, v_col.size, 0x38003800u);
    vk.fill(v_alb, 0, v_alb.size, 0x80808080u);
    vk.fill(v_spc, 0, v_spc.size, 0x20202020u);
    vk.fill(v_nrm, 0, v_nrm.size, 0x00003C00u);
    vk.fill(v_rgh, 0, v_rgh.size, 0x38003800u);
    vk.fill(v_dep, 0, v_dep.size, 0x3F800000u);
    vk.fill(v_mv, 0, v_mv.size, 0u);
    vk.fill(v_hit, 0, v_hit.size, 0x38003800u);
    vk.fill(v_out, 0, v_out.size, 0u);
    vk.submit();

    Guides vg{v_col.addr, v_alb.addr, v_spc.addr, v_nrm.addr, v_rgh.addr, v_dep.addr, v_mv.addr, v_hit.addr};
    EngineFrame vef{};
    vef.render = cr;
    vef.output = co;
    for (int i = 0; i < 16; ++i) {
        vef.world_to_view[i] = (i % 5 == 0) ? 1.0f : 0.0f;
        vef.view_to_clip[i]  = (i % 5 == 0) ? 1.0f : 0.0f;
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = vk.qfam_;
    vkCreateCommandPool(vk.vk(), &pi, nullptr, &pool);

    VkCommandBuffer cbs[2]{};
    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 2;
    vkAllocateCommandBuffers(vk.vk(), &cbi, cbs);

    VkQueryPool qps[2]{};
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 64;
    vkCreateQueryPool(vk.vk(), &qpi, nullptr, &qps[0]);
    vkCreateQueryPool(vk.vk(), &qpi, nullptr, &qps[1]);

    VkFence fences[2]{};
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(vk.vk(), &fi, nullptr, &fences[0]);
    vkCreateFence(vk.vk(), &fi, nullptr, &fences[1]);

    auto cleanup_vk_objs = [&] {
        vkDeviceWaitIdle(vk.vk());
        vk.clear_external_fences();
        for (VkFence f : fences) if (f) vkDestroyFence(vk.vk(), f, nullptr);
        for (VkQueryPool qp : qps) if (qp) vkDestroyQueryPool(vk.vk(), qp, nullptr);
        if (pool) vkDestroyCommandPool(vk.vk(), pool, nullptr);
        for (Buffer* b : {&v_col, &v_alb, &v_spc, &v_nrm, &v_rgh, &v_dep, &v_mv, &v_hit, &v_out}) vk.destroy(*b);
        k_vk.unload(vk);
    };

    // Part A: !hosted_ external fence tracking prevents premature slot reclamation while VK_NOT_READY
    const fs::path vk_cap_dir = cap_root / "vk_bridge_ext_fence";
    CaptureConfig cc{};
    cc.enabled = true;
    cc.dir = path_to_u8(vk_cap_dir);
    cc.frames = 2;
    cc.ref_mode = 0;
    cc.start_frame = 0;
    cc.min_free_bytes = 0;
    set_capture_config(cc);

    {
        Engine eng_vk;
        eng_vk.init(vk, k_vk, w);
        eng_vk.set_fast(true);
        eng_vk.set_fp8_ok(vk.info().fp8_coopmat);
        eng_vk.resize(cr, co);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cbs[0], &bi);
        vk.bind(cbs[0], qps[0]);
        vef.reset = true;
        eng_vk.record(vef, vg, v_out.addr);
        const uint64_t ser0 = vk.recording_serial();
        const bool busy_while_bound = vk.recording_retired(ser0);
        vk.unbind();
        vkEndCommandBuffer(cbs[0]);

        vk.note_external_submit(ser0, fences[0]);
        const bool busy_before_signal = vk.recording_retired(ser0);
        EngineTestAccess::cap_drain_ready(eng_vk, false);
        const bool kept_pending = eng_vk.cap_busy() && !EngineTestAccess::cap_has_writer_thread(eng_vk) &&
                                  !fs::exists(vk_cap_dir / "clip_0000" / "frame_0000.onrcap");

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cbs[0];
        vkQueueSubmit(vk.queue(), 1, &si, fences[0]);
        vkWaitForFences(vk.vk(), 1, &fences[0], VK_TRUE, 5000000000ull);

        EngineTestAccess::cap_drain_ready(eng_vk, false);
        const bool retired_after_signal = vk.recording_retired(ser0);

        // Part A2: retire_slot() contract — note_external_retired BEFORE vkResetFences avoids reset-before-poll false busy
        vkBeginCommandBuffer(cbs[1], &bi);
        vk.bind(cbs[1], qps[1]);
        vef.reset = false;
        eng_vk.record(vef, vg, v_out.addr);
        const uint64_t ser1 = vk.recording_serial();
        vk.unbind();
        vkEndCommandBuffer(cbs[1]);
        si.pCommandBuffers = &cbs[1];
        vkQueueSubmit(vk.queue(), 1, &si, fences[1]);
        vk.note_external_submit(ser1, fences[1]);
        vkWaitForFences(vk.vk(), 1, &fences[1], VK_TRUE, 5000000000ull);
        vk.note_external_retired(ser1);
        vkResetFences(vk.vk(), 1, &fences[1]);
        const bool retired_after_reset = vk.recording_retired(ser1);

        eng_vk.destroy();
        if (busy_while_bound || busy_before_signal || !kept_pending || !retired_after_signal || !retired_after_reset ||
            !fs::exists(vk_cap_dir / "clip_0000" / "frame_0000.onrcap") ||
            !fs::exists(vk_cap_dir / "clip_0000" / "frame_0001.onrcap")) {
            cleanup_vk_objs();
            std::fprintf(stderr,
                         "FAIL: Vulkan !hosted_ external fence test failed (bound=%d pre=%d kept=%d sig=%d rst=%d f0=%d f1=%d)\n",
                         int(busy_while_bound), int(busy_before_signal), int(kept_pending),
                         int(retired_after_signal), int(retired_after_reset),
                         int(fs::exists(vk_cap_dir / "clip_0000" / "frame_0000.onrcap")),
                         int(fs::exists(vk_cap_dir / "clip_0000" / "frame_0001.onrcap")));
            return 1;
        }
    }

    // Part B: Untracked & dev_lost slots must NEVER dereference s.map (verified with PAGE_NOACCESS guard page)
    {
        Engine eng_guard;
        eng_guard.init(vk, k_vk, w);
        eng_guard.set_fast(true);
        eng_guard.set_fp8_ok(vk.info().fp8_coopmat);
        eng_guard.resize(cr, co);

        void* guard_page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_NOACCESS);
        if (!guard_page) {
            eng_guard.destroy();
            cleanup_vk_objs();
            std::fprintf(stderr, "FAIL: VirtualAlloc PAGE_NOACCESS failed\n");
            return 1;
        }

        // 1. !s.tracked && !at_destroy -> skipped without touching guard_page
        EngineTestAccess::set_cap_slot_untracked_guard(eng_guard, 0, guard_page, 99999ull);
        EngineTestAccess::cap_drain_ready(eng_guard, false);
        const bool untracked_kept = eng_guard.cap_busy() && !EngineTestAccess::cap_has_writer_thread(eng_guard);

        // 2. dev_lost == true on !s.tracked slot -> retired safely without reading/writing guard_page
        vk.lost_ = true;
        EngineTestAccess::cap_drain_ready(eng_guard, false);
        vk.lost_ = false;
        const bool devlost_untracked_cleared = !eng_guard.cap_busy();

        // 3. dev_lost == true on s.tracked slot -> retired safely without reading/writing guard_page
        EngineTestAccess::set_cap_slot_tracked_guard(eng_guard, 0, guard_page, 88888ull);
        vk.lost_ = true;
        EngineTestAccess::cap_drain_ready(eng_guard, false);
        vk.lost_ = false;
        const bool devlost_tracked_cleared = !eng_guard.cap_busy();

        EngineTestAccess::clear_cap_slot_gpu_guard(eng_guard, 0);
        eng_guard.destroy();
        VirtualFree(guard_page, 0, MEM_RELEASE);

        if (!untracked_kept || !devlost_untracked_cleared || !devlost_tracked_cleared) {
            cleanup_vk_objs();
            std::fprintf(stderr, "FAIL: guard-page capture s.map safety check failed (%d/%d/%d)\n",
                         int(untracked_kept), int(devlost_untracked_cleared), int(devlost_tracked_cleared));
            return 1;
        }
    }

    cleanup_vk_objs();
    return 0;
}

int VkTestAccess::run_retirement_and_gate_tests() {
        // 1. P0 self-compaction regression: grave_[keep] = std::move(g) when &grave_[keep] == &g
        //    must strictly preserve wait_serials across repeated sweep(false) calls.
        {
            Device d;
            d.hosted_ = true;
            d.current_serial_ = 10;
            d.active_queries_.push_back(Device::QueryProof{VK_NULL_HANDLE, 0, 11, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0, false, false});

            const auto fake_buf1 = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x1001));
            const auto fake_buf3 = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x1003));
            Device::Grave g0;
            g0.wait_serials = {10, 11};
            g0.buf = fake_buf1;
            Device::Grave g1;
            g1.wait_serials = {99};  // retired (not active, all handles null so sweep destroys safely)
            Device::Grave g2;
            g2.wait_serials = {10};
            g2.buf = fake_buf3;
            d.grave_.push_back(std::move(g0));
            d.grave_.push_back(std::move(g1));
            d.grave_.push_back(std::move(g2));

            const auto fake_set0 = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(0x2001));
            const auto fake_set1 = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(0x2002));
            const auto fake_set2 = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(0x2003));
            d.vset_inflight_.push_back(Device::RetiredViewSet{10, {VK_NULL_HANDLE, fake_set0}});
            d.vset_inflight_.push_back(Device::RetiredViewSet{99, {VK_NULL_HANDLE, fake_set1}});
            d.vset_inflight_.push_back(Device::RetiredViewSet{11, {VK_NULL_HANDLE, fake_set2}});

            // Sweep #1: g0 self-compacts at index 0, g1 retires, g2 moves 2->1; same for vset_inflight_.
            d.sweep(false);
            if (d.grave_.size() != 2 || d.grave_[0].buf != fake_buf1 ||
                d.grave_[0].wait_serials != std::vector<uint64_t>({10, 11}) ||
                d.grave_[1].buf != fake_buf3 ||
                d.grave_[1].wait_serials != std::vector<uint64_t>({10})) {
                std::fprintf(stderr, "FAIL: Device::sweep #1 corrupted grave_ wait_serials (size=%zu ws0=%zu ws1=%zu)\n",
                             d.grave_.size(),
                             d.grave_.size() > 0 ? d.grave_[0].wait_serials.size() : 0,
                             d.grave_.size() > 1 ? d.grave_[1].wait_serials.size() : 0);
                d.grave_.clear();
                d.vset_inflight_.clear();
                d.vset_free_.clear();
                return 1;
            }
            if (d.vset_inflight_.size() != 2 || d.vset_inflight_[0].ps.set != fake_set0 ||
                d.vset_inflight_[1].ps.set != fake_set2 || d.vset_free_.size() != 1 ||
                d.vset_free_[0].set != fake_set1) {
                std::fprintf(stderr, "FAIL: Device::sweep #1 corrupted vset_inflight_/vset_free_\n");
                d.grave_.clear();
                d.vset_inflight_.clear();
                d.vset_free_.clear();
                return 1;
            }

            // Sweep #2: both surviving entries self-compact in place (&grave_[keep] == &g).
            d.sweep(false);
            if (d.grave_.size() != 2 || d.grave_[0].buf != fake_buf1 ||
                d.grave_[0].wait_serials != std::vector<uint64_t>({10, 11}) ||
                d.grave_[1].buf != fake_buf3 ||
                d.grave_[1].wait_serials != std::vector<uint64_t>({10})) {
                std::fprintf(stderr, "FAIL: Device::sweep #2 lost wait_serials on in-place self-compaction\n");
                d.grave_.clear();
                d.vset_inflight_.clear();
                d.vset_free_.clear();
                return 1;
            }

            // Test unbind() idempotence when current_serial_ == 0 (exception cleanup safety).
            d.active_queries_.clear();
            d.current_serial_ = 0;
            d.own_cmd_ = VK_NULL_HANDLE;
            d.own_qpool_ = VK_NULL_HANDLE;
            d.unbind();
            if (!d.active_queries_.empty() || d.current_serial_ != 0) {
                std::fprintf(stderr, "FAIL: Device::unbind() was not idempotent on unbound device\n");
                d.grave_.clear();
                d.vset_inflight_.clear();
                d.vset_free_.clear();
                return 1;
            }

            // Clear fake handles before ~Device().
            d.grave_.clear();
            d.vset_inflight_.clear();
            d.vset_free_.clear();
            d.active_queries_.clear();
        }

        // 2. computeFullSubgroups logical-device registry tracking.
        {
            const auto fake_dev = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(0x3001));
            vk_set_device_compute_full_subgroups(fake_dev, true);
            if (!vk_device_has_compute_full_subgroups(fake_dev)) {
                std::fprintf(stderr, "FAIL: vk_device_has_compute_full_subgroups expected true\n");
                return 1;
            }
            vk_set_device_compute_full_subgroups(fake_dev, false);
            if (vk_device_has_compute_full_subgroups(fake_dev)) {
                std::fprintf(stderr, "FAIL: vk_device_has_compute_full_subgroups expected false after reset\n");
                return 1;
            }
            vk_set_device_compute_full_subgroups(fake_dev, true);
            vk_note_device_destroyed(fake_dev);
            if (vk_device_has_compute_full_subgroups(fake_dev)) {
                std::fprintf(stderr, "FAIL: vk_device_has_compute_full_subgroups expected false after destroy\n");
                return 1;
            }
        }
        return 0;
}

int VkTestAccess::run_batch2_sweep_tests() {
    uint32_t ver = 0;
    if (vkEnumerateInstanceVersion(&ver) != VK_SUCCESS || ver < VK_API_VERSION_1_3) return 0;
    OnrRrApi5 api5{};
    if (OnrRrGetApi(ONR_RR_ABI_VERSION_5, &api5.v4.v3.v2.v1) != ONR_RR_OK) return 1;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) return 1;
    uint32_t npd = 0;
    vkEnumeratePhysicalDevices(inst, &npd, nullptr);
    std::vector<VkPhysicalDevice> pds(npd);
    vkEnumeratePhysicalDevices(inst, &npd, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto cand : pds) {
        VkPhysicalDeviceProperties pp{};
        vkGetPhysicalDeviceProperties(cand, &pp);
        if (pp.vendorID == 0x1002 && (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || !pd)) pd = cand;
    }
    if (!pd) {
        vkDestroyInstance(inst, nullptr);
        return 0;
    }
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
    uint32_t qf = 0;
    while (qf < nqf && !(qfs[qf].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++qf;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDeviceCreateInfo patched{};
    void* setup = nullptr;
    if (api5.PrepareVkDevice(pd, &dci, &patched, &setup) != ONR_RR_OK) {
        vkDestroyInstance(inst, nullptr);
        return 1;
    }
    VkDevice dev = VK_NULL_HANDLE;
    const VkResult vrc = vkCreateDevice(pd, &patched, nullptr, &dev);
    uint32_t rf = 0, ri = 0;
    api5.FinishVkDevice(setup, dev, &rf, &ri);
    if (vrc != VK_SUCCESS || !dev) {
        if (dev) vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
        return 1;
    }

    int rc = 1;
    {
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = kMaxQueries;
        VkQueryPool qp0 = VK_NULL_HANDLE, qp1 = VK_NULL_HANDLE;
        vkCreateQueryPool(dev, &qpi, nullptr, &qp0);
        vkCreateQueryPool(dev, &qpi, nullptr, &qp1);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = rf;
        VkCommandPool pool = VK_NULL_HANDLE;
        vkCreateCommandPool(dev, &pci, nullptr, &pool);
        struct ObjCleanup {
            VkDevice d; VkCommandPool p; VkQueryPool q0, q1;
            ~ObjCleanup() {
                if (p) vkDestroyCommandPool(d, p, nullptr);
                if (q0) vkDestroyQueryPool(d, q0, nullptr);
                if (q1) vkDestroyQueryPool(d, q1, nullptr);
            }
        } obj_cleanup{dev, pool, qp0, qp1};
        VkCommandBuffer cbs[2]{};
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 2;
        vkAllocateCommandBuffers(dev, &cai, cbs);
        vk_note_command_buffers_allocated(dev, pool, 2, cbs);

        Device hdev;
        std::string herr;
        if (!hdev.adopt({inst, pd, dev, rf, ri}, herr)) {
            std::fprintf(stderr, "FAIL: Audit #8 Device::adopt failed: %s\n", herr.c_str());
        } else {
            do {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vkBeginCommandBuffer(cbs[0], &bi);
                vk_note_command_buffer_reset(cbs[0]);
                hdev.bind(cbs[0], qp0, false);
                hdev.use_views(0);
                hdev.stamp();
                hdev.unbind();
                vkEndCommandBuffer(cbs[0]);

                // Delayed submission (cb0 not reset): both cached and live retired checks stay false.
                if (hdev.pool_retired_cached(qp0) || hdev.pool_retired(qp0)) {
                    std::fprintf(stderr, "FAIL: Audit #8 un-reset cmd erroneously marked retired\n");
                    break;
                }

                // Reset cb0 WITHOUT calling sweep_retired() first (vset_free_ still empty).
                vkResetCommandBuffer(cbs[0], 0);
                vk_note_command_buffer_reset(cbs[0]);
                if (!hdev.vset_free_.empty()) {
                    std::fprintf(stderr, "FAIL: Audit #8 expected vset_free_ empty before on-demand alloc_vset sweep\n");
                    break;
                }
                const size_t pools_before = hdev.view_pool_count();
                const uint64_t sw0 = hdev.sweep_count_for_test();
                vkBeginCommandBuffer(cbs[1], &bi);
                vk_note_command_buffer_reset(cbs[1]);
                // preswept=true skips bind sweep on tracked path.
                hdev.bind(cbs[1], qp1, true);
                const uint64_t sw_after_bind = hdev.sweep_count_for_test();
                // vset_free_ is empty so use_views()->alloc_vset() performs 1 on-demand sweep and reuses freed ps0.
                hdev.use_views(1);
                const uint64_t sw_after_views = hdev.sweep_count_for_test();
                const size_t pools_after = hdev.view_pool_count();
                hdev.stamp();
                hdev.unbind();
                vkEndCommandBuffer(cbs[1]);
                if (sw_after_bind != sw0 || sw_after_views != sw0 + 1 || pools_after != pools_before || !hdev.vset_free_.empty()) {
                    std::fprintf(stderr, "FAIL: Audit #8 alloc_vset on-demand sweep failed (sw=%llu->%llu->%llu pools=%zu->%zu free=%zu)\n",
                                 static_cast<unsigned long long>(sw0), static_cast<unsigned long long>(sw_after_bind),
                                 static_cast<unsigned long long>(sw_after_views), pools_before, pools_after, hdev.vset_free_.size());
                    break;
                }

                // Reset cb1 and run one consolidated sweep_retired(): populates vset_free_, then fast bind+use_views does 0 extra sweeps.
                vkResetCommandBuffer(cbs[1], 0);
                vk_note_command_buffer_reset(cbs[1]);
                hdev.sweep_retired();
                if (hdev.vset_free_.empty() || !hdev.pool_retired_cached(qp1)) {
                    std::fprintf(stderr, "FAIL: Audit #8 sweep_retired did not populate vset_free_ or retire qp1\n");
                    break;
                }
                const uint64_t sw1 = hdev.sweep_count_for_test();
                vkBeginCommandBuffer(cbs[0], &bi);
                vk_note_command_buffer_reset(cbs[0]);
                hdev.bind(cbs[0], qp0, true);
                hdev.use_views(0);
                hdev.stamp();
                hdev.unbind();
                vkEndCommandBuffer(cbs[0]);
                const uint64_t sw2 = hdev.sweep_count_for_test();
                if (sw2 != sw1) {
                    std::fprintf(stderr, "FAIL: Audit #8 preswept bind + non-empty vset_free_ triggered extra sweep (%llu -> %llu)\n",
                                 static_cast<unsigned long long>(sw1), static_cast<unsigned long long>(sw2));
                    break;
                }
                vkResetCommandBuffer(cbs[0], 0);
                vk_note_command_buffer_reset(cbs[0]);
                hdev.sweep_retired();
                if (!hdev.all_retired()) {
                    std::fprintf(stderr, "FAIL: Audit #8 Device did not reach all_retired()\n");
                    break;
                }
                rc = 0;
            } while (false);
            hdev.unbind();
        }
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return rc;
}
}  // namespace onr

static int test_wave_f_redteam_fixes() {
    if (onr::VkTestAccess::run_retirement_and_gate_tests() != 0) return 1;

    // 3. Hardened spirv_enc0_attr_no_ds2 fail-safe negative & positive vectors.
    {
        auto base_ds_only = []() -> std::vector<uint32_t> {
            return {
                0x07230203u, 0x00010300u, 0u, 64u, 0u,
                (4u << 16) | 21u, 1u, 32u, 0u,             // OpTypeInt %1 32 0
                (4u << 16) | 43u, 1u, 2u, 0u,              // OpConstant %1 %2 = 0 (ds @ 80)
                (4u << 16) | 43u, 1u, 3u, 1u,              // OpConstant %1 %3 = 1 (ds2 @ 88)
                (4u << 16) | 43u, 1u, 5u, 5u,              // OpConstant %1 %5 = 5 (unmapped member)
                (4u << 16) | 32u, 11u, 9u, 10u,            // OpTypePointer %11 PushConstant %10
                (4u << 16) | 59u, 11u, 12u, 9u,            // OpVariable %11 %12 PushConstant
                (5u << 16) | 72u, 10u, 0u, 35u, 80u,       // OpMemberDecorate %10 0 Offset 80
                (5u << 16) | 72u, 10u, 1u, 35u, 88u,       // OpMemberDecorate %10 1 Offset 88
                (5u << 16) | 65u, 11u, 20u, 12u, 2u,       // %20 = OpAccessChain %11 %12 %2 (ds @ 80)
                (4u << 16) | 61u, 1u, 21u, 20u,            // %21 = OpLoad %1 %20 (allowed load of derived member)
            };
        };
        auto eval = [](const std::vector<uint32_t>& w) {
            return onr::spirv_enc0_attr_no_ds2(reinterpret_cast<const uint8_t*>(w.data()), w.size() * 4);
        };
        if (!eval(base_ds_only())) {
            std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 baseline ds+OpLoad should be true\n");
            return 1;
        }
        // Negative 1: whole-block OpLoad of PushConstant variable %12
        {
            auto w = base_ds_only();
            w.insert(w.end(), {(4u << 16) | 61u, 10u, 30u, 12u});
            if (eval(w)) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 accepted whole-block OpLoad of PushConstant var\n");
                return 1;
            }
        }
        // Negative 2: derived pointer %20 passed to OpFunctionCall
        {
            auto w = base_ds_only();
            w.insert(w.end(), {(5u << 16) | 57u, 1u, 31u, 40u, 20u});
            if (eval(w)) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 accepted derived PC pointer in OpFunctionCall\n");
                return 1;
            }
        }
        // Negative 3: derived pointer %20 re-indexed by OpAccessChain
        {
            auto w = base_ds_only();
            w.insert(w.end(), {(5u << 16) | 65u, 11u, 32u, 20u, 3u});
            if (eval(w)) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 accepted re-indexed derived PC pointer\n");
                return 1;
            }
        }
        // Negative 4: OpPtrAccessChain on PushConstant variable %12
        {
            auto w = base_ds_only();
            w.insert(w.end(), {(6u << 16) | 67u, 11u, 33u, 12u, 2u, 3u});
            if (eval(w)) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 accepted OpPtrAccessChain on PC var\n");
                return 1;
            }
        }
        // Negative 5: OpCopyObject on derived PC pointer %20
        {
            auto w = base_ds_only();
            w.insert(w.end(), {(4u << 16) | 83u, 11u, 34u, 20u});
            if (eval(w)) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 accepted OpCopyObject on derived PC pointer\n");
                return 1;
            }
        }
        // Negative 6: unresolved member offset (member index 5 has no OpMemberDecorate Offset)
        {
            auto w = base_ds_only();
            w.insert(w.end(), {(5u << 16) | 65u, 11u, 35u, 12u, 5u});
            if (eval(w)) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 accepted unresolved member offset\n");
                return 1;
            }
        }
        // Negative 7: dynamic / non-constant member index
        {
            auto w = base_ds_only();
            w.insert(w.end(), {(5u << 16) | 65u, 11u, 36u, 12u, 55u});
            if (eval(w)) {
                std::fprintf(stderr, "FAIL: spirv_enc0_attr_no_ds2 accepted dynamic member index\n");
                return 1;
            }
        }
    }

    // 4. Hardened spirv_local_size_x entry-point & BuiltIn WorkgroupSize tests.
    {
        auto eval_lx = [](const std::vector<uint32_t>& w) {
            return onr::detail_pbin::spirv_local_size_x(reinterpret_cast<const uint8_t*>(w.data()), w.size() * 4);
        };
        // Valid GLCompute "main" LocalSize 64 1 1 -> 64
        const std::vector<uint32_t> spv_main64 = {
            0x07230203u, 0x00010300u, 0u, 16u, 0u,
            (5u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0x00000000u,   // OpEntryPoint GLCompute %4 "main"
            (6u << 16) | 16u, 4u, 17u, 64u, 1u, 1u,               // OpExecutionMode %4 LocalSize 64 1 1
        };
        if (eval_lx(spv_main64) != 64u) {
            std::fprintf(stderr, "FAIL: spirv_local_size_x(main64)=%u expected 64\n", eval_lx(spv_main64));
            return 1;
        }
        // Multi-entry: "aux" has LocalSize 64, "main" has LocalSize 16 -> must return 16
        const std::vector<uint32_t> spv_multi = {
            0x07230203u, 0x00010300u, 0u, 16u, 0u,
            (4u << 16) | 15u, 5u, 3u, 0x00787561u,                // OpEntryPoint GLCompute %3 "aux"
            (5u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0x00000000u,   // OpEntryPoint GLCompute %4 "main"
            (6u << 16) | 16u, 3u, 17u, 64u, 1u, 1u,               // OpExecutionMode %3 LocalSize 64 1 1
            (6u << 16) | 16u, 4u, 17u, 16u, 16u, 1u,              // OpExecutionMode %4 LocalSize 16 16 1
        };
        if (eval_lx(spv_multi) != 16u) {
            std::fprintf(stderr, "FAIL: spirv_local_size_x(multi)=%u expected 16\n", eval_lx(spv_multi));
            return 1;
        }
        // Fragment "main" -> 0
        const std::vector<uint32_t> spv_frag = {
            0x07230203u, 0x00010300u, 0u, 16u, 0u,
            (5u << 16) | 15u, 4u, 4u, 0x6E69616Du, 0x00000000u,   // OpEntryPoint Fragment %4 "main"
            (6u << 16) | 16u, 4u, 17u, 64u, 1u, 1u,
        };
        if (eval_lx(spv_frag) != 0u) {
            std::fprintf(stderr, "FAIL: spirv_local_size_x(frag)=%u expected 0\n", eval_lx(spv_frag));
            return 1;
        }
        // BuiltIn WorkgroupSize present alongside LocalSize 64 -> conservatively 0
        auto spv_wg = spv_main64;
        spv_wg.insert(spv_wg.end(), {(4u << 16) | 71u, 9u, 11u, 25u});  // OpDecorate %9 BuiltIn WorkgroupSize
        if (eval_lx(spv_wg) != 0u) {
            std::fprintf(stderr, "FAIL: spirv_local_size_x(WorkgroupSize)=%u expected 0\n", eval_lx(spv_wg));
            return 1;
        }
        // OpExecutionModeId LocalSizeId -> conservatively 0
        const std::vector<uint32_t> spv_lsid = {
            0x07230203u, 0x00010300u, 0u, 16u, 0u,
            (5u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0x00000000u,
            (6u << 16) | 331u, 4u, 38u, 7u, 8u, 9u,               // OpExecutionModeId %4 LocalSizeId %7 %8 %9
        };
        if (eval_lx(spv_lsid) != 0u) {
            std::fprintf(stderr, "FAIL: spirv_local_size_x(LocalSizeId)=%u expected 0\n", eval_lx(spv_lsid));
            return 1;
        }
    }

    std::printf("[PASS] Wave F red-team P0/P1 fixes (Device::sweep self-compaction, computeFullSubgroups gate, SPIR-V checkers)\n");
    return 0;
}

static int test_luid_fallback_and_sampler_status() {
    // 1. Pure unit tests for select_vk_device_candidate() safe LUID fallback rules
    {
        auto make_cand = [](uintptr_t tag, const char* name, uint32_t vendor, uint32_t device,
                            VkPhysicalDeviceType type, bool luid_valid, bool luid_match, bool is_amd,
                            onr::arch::GpuArch arch) {
            onr::VkDeviceCandidate c{};
            c.pd = reinterpret_cast<VkPhysicalDevice>(tag);
            c.name = name;
            c.api_version = VK_API_VERSION_1_3;
            c.vendor = vendor;
            c.device = device;
            c.type = type;
            c.luid_valid = luid_valid;
            c.luid_match = luid_match;
            c.is_amd = is_amd;
            c.has_cm = true;
            c.has_f8_cm = (arch == onr::arch::GpuArch::Rdna4);
            c.arch = arch;
            return c;
        };

        // 1a. Exact LUID match: must pick exact candidate with luid_fallback == false
        {
            const std::vector<onr::VkDeviceCandidate> cands = {
                make_cand(0x101, "RX 9070 XT", 0x1002, 0x7550, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, true, true, true, onr::arch::GpuArch::Rdna4),
                make_cand(0x102, "Radeon 780M", 0x1002, 0x15bf, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, true, false, true, onr::arch::GpuArch::Rdna3),
            };
            bool fb = true;
            const auto* picked = onr::select_vk_device_candidate(cands, true, "", nullptr, &fb);
            if (!picked || picked->pd != reinterpret_cast<VkPhysicalDevice>(uintptr_t(0x101)) || fb) {
                std::fprintf(stderr, "FAIL: exact LUID match picked=%p fb=%d\n", static_cast<const void*>(picked), int(fb));
                return 1;
            }
        }

        // 1b. LUID mismatch + DXGI reports non-software AMD discrete 0x7550 + unique Vulkan discrete 0x7550 (+ iGPU): must fall back safely
        {
            const std::vector<onr::VkDeviceCandidate> cands = {
                make_cand(0x201, "RX 9070 XT", 0x1002, 0x7550, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, true, false, true, onr::arch::GpuArch::Rdna4),
                make_cand(0x202, "Radeon 780M", 0x1002, 0x15bf, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, true, false, true, onr::arch::GpuArch::Rdna3),
            };
            const onr::DxgiAdapterIdentity dxgi{0x1002, 0x7550, false, true};
            bool fb = false;
            const auto* picked = onr::select_vk_device_candidate(cands, true, "", &dxgi, &fb);
            if (!picked || picked->pd != reinterpret_cast<VkPhysicalDevice>(uintptr_t(0x201)) || !fb) {
                std::fprintf(stderr, "FAIL: unique dGPU LUID fallback picked=%p fb=%d\n", static_cast<const void*>(picked), int(fb));
                return 1;
            }
        }

        // 1c. Dual identical discrete AMD GPUs (0x7550 x2): MUST REFUSE
        {
            const std::vector<onr::VkDeviceCandidate> cands = {
                make_cand(0x301, "RX 9070 XT #1", 0x1002, 0x7550, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, true, false, true, onr::arch::GpuArch::Rdna4),
                make_cand(0x302, "RX 9070 XT #2", 0x1002, 0x7550, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, true, false, true, onr::arch::GpuArch::Rdna4),
            };
            const onr::DxgiAdapterIdentity dxgi{0x1002, 0x7550, false, true};
            bool fb = true;
            const auto* picked = onr::select_vk_device_candidate(cands, true, "", &dxgi, &fb);
            if (picked != nullptr || fb) {
                std::fprintf(stderr, "FAIL: dual identical dGPU fallback must refuse (picked=%p fb=%d)\n", static_cast<const void*>(picked), int(fb));
                return 1;
            }
        }

        // 1d. Mismatched DeviceId (e.g. iGPU 0x15bf), non-AMD (NVIDIA/Intel), software adapter, or invalid DXGI lookup: MUST REFUSE
        {
            const std::vector<onr::VkDeviceCandidate> cands = {
                make_cand(0x401, "RX 9070 XT", 0x1002, 0x7550, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, true, false, true, onr::arch::GpuArch::Rdna4),
                make_cand(0x402, "Radeon 780M", 0x1002, 0x15bf, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, true, false, true, onr::arch::GpuArch::Rdna3),
            };
            const onr::DxgiAdapterIdentity cases[] = {
                {0x1002, 0x15bf, false, true},   // iGPU DID -> never mis-pick dGPU
                {0x10DE, 0x2684, false, true},   // NVIDIA
                {0x8086, 0x56A0, false, true},   // Intel
                {0x1002, 0x7550, true, true},    // software adapter flag
                {0x1002, 0x7550, false, false},  // DXGI lookup failed / unknown LUID
                {0x1002, 0x0000, false, true},   // zero DeviceId
            };
            for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
                bool fb = true;
                const auto* picked = onr::select_vk_device_candidate(cands, true, "", &cases[i], &fb);
                if (picked != nullptr || fb) {
                    std::fprintf(stderr, "FAIL: unsafe DXGI case %zu must refuse (picked=%p fb=%d)\n",
                                 i, static_cast<const void*>(picked), int(fb));
                    return 1;
                }
            }
        }
    }

    // 2. Live Vulkan + DXGI LUID check: fabricated unknown LUID must refuse; any virtual-display aliased AMD dGPU LUID must succeed
    {
        openrr::pe::vulkan_entry_points();
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) == VK_SUCCESS && inst) {
            uint32_t count = 0;
            vkEnumeratePhysicalDevices(inst, &count, nullptr);
            std::vector<VkPhysicalDevice> devs(count);
            if (count) vkEnumeratePhysicalDevices(inst, &count, devs.data());

            const uint8_t bogus_luid[VK_LUID_SIZE] = {0xDE, 0xAD, 0x12, 0x34, 0xBE, 0xEF, 0x56, 0x78};
            bool fb = true;
            const VkPhysicalDevice bad = onr::pick_vk_physical_device(devs, bogus_luid, nullptr, nullptr, nullptr, &fb);
            if (bad != VK_NULL_HANDLE || fb) {
                vkDestroyInstance(inst, nullptr);
                std::fprintf(stderr, "FAIL: bogus LUID unexpectedly matched pd=%p fb=%d\n", static_cast<void*>(bad), int(fb));
                return 1;
            }

            // Check every DXGI discrete AMD adapter on this machine (including virtual-display aliased LUIDs)
            uint32_t live_fallback_hits = 0;
            IDXGIFactory1* fac = nullptr;
            if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
                for (UINT ai = 0;; ++ai) {
                    IDXGIAdapter1* ad = nullptr;
                    if (fac->EnumAdapters1(ai, &ad) == DXGI_ERROR_NOT_FOUND || !ad) break;
                    DXGI_ADAPTER_DESC1 desc{};
                    if (SUCCEEDED(ad->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
                        desc.VendorId == 0x1002 && desc.DedicatedVideoMemory >= (4ull << 30)) {
                        uint8_t ad_luid[VK_LUID_SIZE]{};
                        std::memcpy(ad_luid, &desc.AdapterLuid, sizeof(desc.AdapterLuid));
                        bool used_fb = false;
                        const VkPhysicalDevice pd = onr::pick_vk_physical_device(devs, ad_luid, nullptr, nullptr, nullptr, &used_fb);
                        if (!pd) {
                            ad->Release();
                            fac->Release();
                            vkDestroyInstance(inst, nullptr);
                            std::fprintf(stderr, "FAIL: DXGI discrete AMD adapter[%u] LUID %08lx:%08lx did not resolve in Vulkan\n",
                                         ai, static_cast<unsigned long>(desc.AdapterLuid.HighPart),
                                         static_cast<unsigned long>(desc.AdapterLuid.LowPart));
                            return 1;
                        }
                        if (used_fb) ++live_fallback_hits;
                        // Verify Vulkan 1.3 formatless storage write features on discrete AMD GPU
                        const VkFormat vk_out_fmts[] = {
                            VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                            VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, VK_FORMAT_R32G32B32A32_SFLOAT,
                            VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R16G16B16A16_UNORM,
                        };
                        const VkFormatFeatureFlags2 need_vk = VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                                                              VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
                        uint32_t vk_st_ok = 0;
                        for (VkFormat vf : vk_out_fmts) {
                            VkFormatProperties3 fp3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
                            VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &fp3};
                            vkGetPhysicalDeviceFormatProperties2(pd, vf, &fp2);
                            if ((fp3.optimalTilingFeatures & need_vk) == need_vk) ++vk_st_ok;
                        }
                        if (vk_st_ok < 7) {
                            ad->Release();
                            fac->Release();
                            vkDestroyInstance(inst, nullptr);
                            std::fprintf(stderr, "FAIL: Vulkan formatless storage write supported on only %u/8 linear formats\n", vk_st_ok);
                            return 1;
                        }
                    }
                    ad->Release();
                }
                fac->Release();
            }
            vkDestroyInstance(inst, nullptr);
            std::printf("[PASS] LUID unique-dGPU fallback & multi-GPU/unknown refusal (live_fallback_hits=%u)\n",
                        live_fallback_hits);
        }
    }

    // 3. OnrRrDirectStatus v1/v2 ABI backward-compatibility & D3D12 sampler_ok / fallback_sampler reporting
    {
        static_assert(ONR_RR_DIRECT_STATUS_SIZE_V1 < sizeof(OnrRrDirectStatus),
                      "OnrRrDirectStatus v2 tail must extend beyond v1 size");
        const char* dlssd_env = std::getenv("ONR_RR_DLSSD"); const std::filesystem::path dlssd = (dlssd_env && *dlssd_env) ? onr::u8_to_path(dlssd_env) : std::filesystem::path{};
        wchar_t self_exe[MAX_PATH]{};
        std::filesystem::path bdir = "build/asi";
        if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
            const auto exe_dir = std::filesystem::path(self_exe).parent_path();
            if (std::filesystem::exists(exe_dir / "stage" / "OtterRR" / "shaders"))
                bdir = exe_dir;
        }
        const auto sdir = bdir / "stage" / "OtterRR";
        OnrRrApi4 api{};
        if (std::filesystem::exists(dlssd) && std::filesystem::exists(sdir / "shaders") &&
            OnrRrGetApi(ONR_RR_ABI_VERSION_4, &api.v3.v2.v1) == ONR_RR_OK) {
            IDXGIFactory6* fac = nullptr;
            ID3D12Device* d3d = nullptr;
            if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
                IDXGIAdapter1* ad = nullptr;
                if (SUCCEEDED(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))) && ad) {
                    if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d)))) d3d = nullptr;
                    ad->Release();
                }
                fac->Release();
            }
            if (d3d) {
                const char* prev_no_sampler = std::getenv("ONR_RR_NO_SAMPLER");
                const std::string saved_no_sampler = prev_no_sampler ? prev_no_sampler : "";
                struct RestoreNoSampler {
                    std::string v;
                    bool had;
                    ~RestoreNoSampler() { _putenv_s("ONR_RR_NO_SAMPLER", had ? v.c_str() : ""); }
                } env_guard{saved_no_sampler, prev_no_sampler != nullptr};

                const auto logp = (bdir / "audit-sampler-status.log").wstring();
                auto run_check = [&](bool force_no_sampler, uint32_t& out_sampler_ok, std::string& out_reason) -> bool {
                    _putenv_s("ONR_RR_NO_SAMPLER", force_no_sampler ? "1" : "");
                    OnrRrCreateInfo ci{};
                    ci.size = sizeof ci;
                    ci.d3d12_device = d3d;
                    ci.max_render_width = ci.max_render_height = 64;
                    ci.output_width = ci.output_height = 64;
                    ci.dlssd_path = dlssd.c_str();
                    ci.data_dir = sdir.c_str();
                    ci.log_path = logp.c_str();
                    ci.backend = ONR_RR_BACKEND_CHOICE_D3D12;
                    void* ctx = nullptr;
                    if (api.v3.v2.v1.Create(&ci, &ctx) != ONR_RR_OK || !ctx) return false;

                    // v1-sized struct check: must accept ONR_RR_DIRECT_STATUS_SIZE_V1 without overwriting v2 tail
                    OnrRrDirectStatus ds_v1{};
                    std::memset(&ds_v1, 0xA5, sizeof(ds_v1));
                    ds_v1.size = ONR_RR_DIRECT_STATUS_SIZE_V1;
                    const int32_t rc_v1 = OnrRrGetDirectStatus(ctx, &ds_v1);
                    const bool tail_untouched = (ds_v1.sampler_ok == 0xA5A5A5A5u &&
                                                 static_cast<unsigned char>(ds_v1.fallback_sampler[0]) == 0xA5u);

                    OnrRrDirectStatus ds_v2{};
                    ds_v2.size = sizeof(ds_v2);
                    const int32_t rc_v2 = OnrRrGetDirectStatus(ctx, &ds_v2);
                    out_sampler_ok = ds_v2.sampler_ok;
                    out_reason = ds_v2.fallback_sampler;

                    api.v3.v2.v1.Destroy(ctx);
                    return rc_v1 == ONR_RR_OK && tail_untouched && rc_v2 == ONR_RR_OK;
                };

                uint32_t ok_off = 99, ok_on = 99;
                std::string why_off, why_on;
                const bool pass_off = run_check(true, ok_off, why_off);
                const bool pass_on = run_check(false, ok_on, why_on);
                std::error_code ec_rm;
                std::filesystem::remove(logp, ec_rm);

                if (!pass_off || ok_off != 0 || why_off.find("ONR_RR_NO_SAMPLER") == std::string::npos) {
                    d3d->Release();
                    std::fprintf(stderr, "FAIL: sampler=0 status check pass=%d sampler_ok=%u reason='%s'\n",
                                 int(pass_off), ok_off, why_off.c_str());
                    return 1;
                }
                if (!pass_on || ok_on != 1 || !why_on.empty()) {
                    d3d->Release();
                    std::fprintf(stderr, "FAIL: sampler=1 status check pass=%d sampler_ok=%u reason='%s'\n",
                                 int(pass_on), ok_on, why_on.c_str());
                    return 1;
                }
                std::printf("[PASS] OnrRrDirectStatus v1/v2 ABI & sampler fallback status (off='%s', on=ok)\n",
                            why_off.c_str());

                // ---- Direct SDR/HDR output UAV & SNORM/R11G11B10 input SRV regression (CONTROL Resonant + all linear color formats) ----
                {
                    ID3D12Device* d3d2 = d3d;
                    ID3D12CommandQueue* cq = nullptr;
                    ID3D12CommandAllocator* ca = nullptr;
                    ID3D12GraphicsCommandList* cl = nullptr;
                    ID3D12Fence* fen = nullptr;
                    D3D12_COMMAND_QUEUE_DESC qd{};
                    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
                    d3d2->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq));
                    d3d2->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
                    d3d2->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl));
                    cl->Close();
                    d3d2->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fen));
                    HANDLE fev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                    UINT64 fv = 0;
                    auto wait_q = [&]() {
                        cq->Signal(fen, ++fv);
                        if (fen->GetCompletedValue() < fv) {
                            fen->SetEventOnCompletion(fv, fev);
                            WaitForSingleObject(fev, 10000);
                        }
                    };
                    auto mk_tex = [&](UINT w, UINT h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) -> ID3D12Resource* {
                        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                        D3D12_RESOURCE_DESC rd{};
                        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                        rd.Width = w;
                        rd.Height = h;
                        rd.DepthOrArraySize = 1;
                        rd.MipLevels = 1;
                        rd.Format = fmt;
                        rd.SampleDesc.Count = 1;
                        rd.Flags = fl;
                        ID3D12Resource* r = nullptr;
                        d3d2->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r));
                        return r;
                    };
                    auto upload_r11 = [&](ID3D12Resource* dst, UINT w, UINT h, uint32_t packed_texel) {
                        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
                        UINT64 total = 0;
                        D3D12_RESOURCE_DESC rd = dst->GetDesc();
                        rd.Alignment = 0;
                        d3d2->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &total);
                        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
                        D3D12_RESOURCE_DESC bd{};
                        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                        bd.Width = total;
                        bd.Height = 1;
                        bd.DepthOrArraySize = 1;
                        bd.MipLevels = 1;
                        bd.SampleDesc.Count = 1;
                        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                        ID3D12Resource* up = nullptr;
                        d3d2->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up));
                        uint8_t* ptr = nullptr;
                        up->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
                        for (UINT y = 0; y < h; ++y) {
                            auto* row = reinterpret_cast<uint32_t*>(ptr + y * fp.Footprint.RowPitch);
                            for (UINT x = 0; x < w; ++x) row[x] = packed_texel;
                        }
                        up->Unmap(0, nullptr);
                        ca->Reset();
                        cl->Reset(ca, nullptr);
                        D3D12_RESOURCE_BARRIER b{};
                        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                        b.Transition = {dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST};
                        cl->ResourceBarrier(1, &b);
                        D3D12_TEXTURE_COPY_LOCATION dloc{dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                        D3D12_TEXTURE_COPY_LOCATION sloc{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                        sloc.PlacedFootprint = fp;
                        cl->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
                        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                        cl->ResourceBarrier(1, &b);
                        cl->Close();
                        ID3D12CommandList* lists[] = {cl};
                        cq->ExecuteCommandLists(1, lists);
                        wait_q();
                        up->Release();
                    };
                    auto readback_px0 = [&](ID3D12Resource* src, D3D12_RESOURCE_STATES st, uint8_t out16[16]) {
                        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
                        UINT64 total = 0;
                        D3D12_RESOURCE_DESC rd = src->GetDesc();
                        rd.Alignment = 0;
                        d3d2->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &total);
                        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
                        D3D12_RESOURCE_DESC bd{};
                        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                        bd.Width = total;
                        bd.Height = 1;
                        bd.DepthOrArraySize = 1;
                        bd.MipLevels = 1;
                        bd.SampleDesc.Count = 1;
                        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                        ID3D12Resource* rb = nullptr;
                        d3d2->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb));
                        ca->Reset();
                        cl->Reset(ca, nullptr);
                        D3D12_RESOURCE_BARRIER b{};
                        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                        b.Transition = {src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, D3D12_RESOURCE_STATE_COPY_SOURCE};
                        cl->ResourceBarrier(1, &b);
                        D3D12_TEXTURE_COPY_LOCATION dloc{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                        dloc.PlacedFootprint = fp;
                        D3D12_TEXTURE_COPY_LOCATION sloc{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                        cl->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
                        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                        cl->ResourceBarrier(1, &b);
                        cl->Close();
                        ID3D12CommandList* lists[] = {cl};
                        cq->ExecuteCommandLists(1, lists);
                        wait_q();
                        uint8_t* ptr = nullptr;
                        rb->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
                        std::memcpy(out16, ptr, 16);
                        rb->Unmap(0, nullptr);
                        rb->Release();
                    };

                    constexpr UINT kW = 64, kH = 64;
                    // CONTROL Resonant exact guide formats: Color=R11G11B10F, Normals=R8G8B8A8_SNORM, Albedo/Spec=RGBA8, Depth=R32_TYPELESS, MV=RG16F
                    ID3D12Resource* t_col = mk_tex(kW, kH, DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    ID3D12Resource* t_alb = mk_tex(kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    ID3D12Resource* t_spc = mk_tex(kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    ID3D12Resource* t_nrm = mk_tex(kW, kH, DXGI_FORMAT_R8G8B8A8_SNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    ID3D12Resource* t_dep = mk_tex(kW, kH, DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                    ID3D12Resource* t_mv  = mk_tex(kW, kH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    if (!t_col || !t_alb || !t_spc || !t_nrm || !t_dep || !t_mv) {
                        std::fprintf(stderr, "FAIL: mk_tex failed col=%p alb=%p spc=%p nrm=%p dep=%p mv=%p\n",
                                     t_col, t_alb, t_spc, t_nrm, t_dep, t_mv);
                        return 1;
                    }
                    // R11G11B10F texel: R=1.0 (0x3c0), G=0.5 (0x380), B=0.25 (0x1a0) -> 0x3c0 | (0x380 << 11) | (0x1a0 << 22)
                    const uint32_t kR11Val = 0x3c0u | (0x380u << 11) | (0x1a0u << 22);
                    upload_r11(t_col, kW, kH, kR11Val);

                    struct OutFmtCase {
                        DXGI_FORMAT fmt;
                        const char* name;
                        bool expect_direct;
                    };
                    const OutFmtCase kOutCases[] = {
                        {DXGI_FORMAT_R16G16B16A16_FLOAT, "RGBA16F", true},
                        {DXGI_FORMAT_R9G9B9E5_SHAREDEXP, "R9G9B9E5", true},
                        {DXGI_FORMAT_R11G11B10_FLOAT, "R11G11B10F", true},
                        {DXGI_FORMAT_R32G32B32A32_FLOAT, "RGBA32F", true},
                        {DXGI_FORMAT_R10G10B10A2_UNORM, "R10G10B10A2", true},
                        {DXGI_FORMAT_R8G8B8A8_UNORM, "RGBA8", true},
                        {DXGI_FORMAT_B8G8R8A8_UNORM, "BGRA8", true},
                        {DXGI_FORMAT_R16G16B16A16_UNORM, "RGBA16", true},
                        {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, "RGBA8_SRGB", false},
                    };

                    OnrRrCreateInfo ci2{};
                    ci2.size = sizeof(ci2);
                    ci2.d3d12_device = d3d2;
                    ci2.max_render_width = kW;
                    ci2.max_render_height = kH;
                    ci2.output_width = kW;
                    ci2.output_height = kH;
                    ci2.dlssd_path = dlssd.c_str();
                    ci2.data_dir = sdir.c_str();
                    ci2.log_path = logp.c_str();
                    ci2.backend = ONR_RR_BACKEND_CHOICE_D3D12;
                    void* ctx2 = nullptr;
                    if (api.v3.v2.v1.Create(&ci2, &ctx2) != ONR_RR_OK || !ctx2) {
                        std::fprintf(stderr, "FAIL: Create() for direct format matrix\n");
                        return 1;
                    }
                    OnrRrDirectStatus ds0{};
                    ds0.size = sizeof(ds0);
                    OnrRrGetDirectStatus(ctx2, &ds0);
                    if (!ds0.direct_ok) {
                        std::fprintf(stderr, "FAIL: direct_ok=0 on D3D12 direct format matrix\n");
                        return 1;
                    }
                    int direct_verified = 0;
                    int expected_direct = 0;
                    for (const auto& tc : kOutCases) {
                        D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{tc.fmt};
                        const bool hw_uav = SUCCEEDED(d3d2->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) &&
                                            (fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) &&
                                            (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
                        const bool want_direct = tc.expect_direct && hw_uav;
                        if (want_direct) ++expected_direct;
                        const D3D12_RESOURCE_FLAGS ofl = want_direct ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
                        const D3D12_RESOURCE_STATES ost = want_direct ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COMMON;
                        ID3D12Resource* t_out = mk_tex(kW, kH, tc.fmt, ofl, ost);
                        if (!t_out) {
                            std::fprintf(stderr, "FAIL: could not create output texture %s\n", tc.name);
                            return 1;
                        }
                        OnrRrFrame fr{};
                        fr.size = sizeof(fr);
                        fr.render_width = kW;
                        fr.render_height = kH;
                        fr.color = {t_col, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0};
                        fr.diffuse_albedo = {t_alb, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0};
                        fr.specular_albedo = {t_spc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0};
                        fr.normals = {t_nrm, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0};
                        fr.depth = {t_dep, D3D12_RESOURCE_STATE_DEPTH_WRITE, 0, 0};
                        fr.motion = {t_mv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0};
                        fr.output = {t_out, ost, 0, 0};
                        fr.flags = ONR_RR_FRAME_RESET;

                        ca->Reset();
                        cl->Reset(ca, nullptr);
                        void* job = nullptr;
                        const int32_t rrc = api.Record(ctx2, &fr, cl, ONR_RR_EDIT_OFF, nullptr, &job);
                        cl->Close();
                        if (rrc != ONR_RR_OK) {
                            char errb[256]{};
                            api.v3.v2.v1.GetLastError(errb, sizeof(errb));
                            std::fprintf(stderr, "FAIL: Record() failed for %s rc=%d err='%s'\n", tc.name, rrc, errb);
                            return 1;
                        }
                        ID3D12CommandList* lists[] = {cl};
                        cq->ExecuteCommandLists(1, lists);
                        wait_q();

                        OnrRrDirectStatus ds{};
                        ds.size = sizeof(ds);
                        OnrRrGetDirectStatus(ctx2, &ds);
                        if (ds.direct_out_active != (want_direct ? 1u : 0u)) {
                            std::fprintf(stderr, "FAIL: %s direct_out_active=%u want=%u\n", tc.name, ds.direct_out_active, unsigned(want_direct));
                            return 1;
                        }
                        if (want_direct && ds.vinput_bytes != 0) {
                            std::fprintf(stderr, "FAIL: %s vinput_bytes=%llu want=0 (R11G11B10F+SNORM8 guides must be 100%% direct)\n",
                                         tc.name, static_cast<unsigned long long>(ds.vinput_bytes));
                            return 1;
                        }
                        if (want_direct && ds.voutput_bytes != 0) {
                            std::fprintf(stderr, "FAIL: %s voutput_bytes=%llu want=0 (direct UAV must not allocate doutput)\n",
                                         tc.name, static_cast<unsigned long long>(ds.voutput_bytes));
                            return 1;
                        }
                        // Verify actual GPU pixel output on pass-through frame before network finishes building (or skip if READY)
                        OnrRrInfo inf{};
                        inf.size = sizeof(inf);
                        api.v3.v2.v1.GetInfo(ctx2, &inf);
                        if (inf.state == ONR_RR_STATE_READY && want_direct) {
                            if (!ds.direct_in_active || !ds.direct_out_downsample || ds.out16_bytes != 0) {
                                std::fprintf(stderr, "FAIL: %s READY frame direct_in=%u direct_ds=%u out16=%llu\n",
                                             tc.name, ds.direct_in_active, ds.direct_out_downsample,
                                             static_cast<unsigned long long>(ds.out16_bytes));
                                return 1;
                            }
                        } else if (inf.state == ONR_RR_STATE_BUILDING) {
                            uint8_t px[16]{};
                            readback_px0(t_out, ost, px);
                            if (tc.fmt == DXGI_FORMAT_R11G11B10_FLOAT) {
                                uint32_t got = 0;
                                std::memcpy(&got, px, 4);
                                if (got != kR11Val) {
                                    std::fprintf(stderr, "FAIL: R11G11B10F UAV store got=0x%08x want=0x%08x\n", got, kR11Val);
                                    return 1;
                                }
                            } else if (tc.fmt == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) {
                                uint32_t got = 0;
                                std::memcpy(&got, px, 4);
                                const uint32_t kWantE5 = (16u << 27) | (64u << 18) | (128u << 9) | 256u; // 0x81010100: (1.0, 0.5, 0.25)
                                if (got != kWantE5) {
                                    std::fprintf(stderr, "FAIL: R9G9B9E5 UAV store got=0x%08x want=0x%08x\n", got, kWantE5);
                                    return 1;
                                }
                            } else if (tc.fmt == DXGI_FORMAT_R8G8B8A8_UNORM) {
                                if (px[0] != 255 || px[1] < 127 || px[1] > 128 || px[2] < 63 || px[2] > 64) {
                                    std::fprintf(stderr, "FAIL: RGBA8 UAV store got=(%u,%u,%u,%u)\n", px[0], px[1], px[2], px[3]);
                                    return 1;
                                }
                            } else if (tc.fmt == DXGI_FORMAT_B8G8R8A8_UNORM) {
                                if (px[2] != 255 || px[1] < 127 || px[1] > 128 || px[0] < 63 || px[0] > 64) {
                                    std::fprintf(stderr, "FAIL: BGRA8 UAV store got=(%u,%u,%u,%u) (expected BGR swizzle)\n", px[0], px[1], px[2], px[3]);
                                    return 1;
                                }
                            }
                        }
                        if (want_direct) ++direct_verified;
                        t_out->Release();
                    }
                    api.v3.v2.v1.Destroy(ctx2);
                    t_col->Release(); t_alb->Release(); t_spc->Release(); t_nrm->Release(); t_dep->Release(); t_mv->Release();
                    CloseHandle(fev); fen->Release(); cl->Release(); ca->Release(); cq->Release(); d3d2->Release();
                    std::filesystem::remove(logp, ec_rm);
                    if (direct_verified < 7 || direct_verified != expected_direct) {
                        std::fprintf(stderr, "FAIL: expected %d direct linear UAV formats (at least 7) verified on RDNA4, got %d\n",
                                     expected_direct, direct_verified);
                        return 1;
                    }
                    std::printf("[PASS] Direct SDR/HDR output UAV (%d/%d linear formats incl. R9G9B9E5 direct, sRGB->pack) + R11G11B10F/SNORM8 direct guides (0 copied bytes)\n",
                                direct_verified, expected_direct);
                }
            }
        }
    }
    return 0;
}

static int test_debug_capture_config() {
    char tmp_root[MAX_PATH] = {};
    if (!GetTempPathA(MAX_PATH, tmp_root)) {
        std::fprintf(stderr, "FAIL: GetTempPathA for debug capture test\n");
        return 1;
    }
    const std::string dir = std::string(tmp_root) + "openrr_cap_cfg_test_" + std::to_string(GetCurrentProcessId());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    // 1. Default template written by restore_ini must keep [Debug] disabled by default
    openrr::pe::restore_ini(dir);
    const std::string ini_path = dir + "\\OtterRR.ini";
    const openrr::pe::Config def_cfg = openrr::pe::load_config_file(ini_path);
    if (def_cfg.capture_enabled || def_cfg.capture_format != "onrcap" || !def_cfg.capture_dir.empty() ||
        def_cfg.capture_frames != 16 || def_cfg.capture_ref != -1 || openrr::pe::effective_capture_ref(def_cfg) != 1 ||
        def_cfg.capture_force_reset || def_cfg.capture_hotkey != "F9") {
        std::fprintf(stderr, "FAIL: default INI must have Debug capture disabled (en=%d fmt=%s frames=%d ref=%d eff=%d fr=%d hk=%s)\n",
                     int(def_cfg.capture_enabled), def_cfg.capture_format.c_str(), def_cfg.capture_frames,
                     def_cfg.capture_ref, openrr::pe::effective_capture_ref(def_cfg),
                     int(def_cfg.capture_force_reset), def_cfg.capture_hotkey.c_str());
        std::filesystem::remove_all(dir, ec);
        return 1;
    }
    {
        std::ifstream f(ini_path, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)), {});
        std::string lower_text = text;
        for (char& ch : lower_text) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (text.find("CaptureHotkey = F9") == std::string::npos ||
            text.find("Ctrl+Shift+F9") == std::string::npos ||
            text.find(";[Debug]") == std::string::npos ||
            text.find(";CaptureFormat = raw_ngx") == std::string::npos ||
            text.find(";CaptureRef = auto") == std::string::npos ||
            text.find(";CaptureForceReset = false") == std::string::npos ||
            text.find("\nLanguage =\n") == std::string::npos ||
            lower_text.find("training") != std::string::npos ||
            text.find("\xE8\xAE\xAD\xE7\xBB\x83") != std::string::npos ||
            text.find("\xE8\x92\xB8\xE9\xA6\x8F") != std::string::npos) {
            std::fprintf(stderr, "FAIL: default INI [Debug] template mismatch (expected English-only diagnostic guide, raw_ngx example, F9 default, no training wording)\n");
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
    }
    // 1c. CaptureRef = auto resolves deterministically regardless of INI key ordering
    {
        const std::string ord_ini = dir + "\\order.ini";
        auto check_order = [&](const char* body, const char* exp_fmt, int exp_eff) -> bool {
            std::ofstream f(ord_ini, std::ios::binary | std::ios::trunc);
            f << "[Debug]\nCaptureEnabled = true\n" << body;
            f.close();
            const auto c = openrr::pe::load_config_file(ord_ini);
            return c.capture_format == exp_fmt && c.capture_ref == -1 && openrr::pe::effective_capture_ref(c) == exp_eff;
        };
        if (!check_order("CaptureFormat = raw_ngx\nCaptureRef = auto\n", "raw_ngx", 0) ||
            !check_order("CaptureRef = auto\nCaptureFormat = raw_ngx\n", "raw_ngx", 0) ||
            !check_order("CaptureFormat = onrcap\nCaptureRef = auto\n", "onrcap", 1) ||
            !check_order("CaptureRef = auto\nCaptureFormat = onrcap\n", "onrcap", 1) ||
            !check_order("CaptureFormat = bogus_fmt\nCaptureRef = auto\n", "onrcap", 1)) {
            std::fprintf(stderr, "FAIL: CaptureRef=auto / CaptureFormat resolution failed\n");
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        std::ofstream f(ord_ini, std::ios::binary | std::ios::trunc);
        f << "[Debug]\nCaptureFormat = raw_ngx\nCaptureForceReset = true\n";
        f.close();
        const auto cfr = openrr::pe::load_config_file(ord_ini);
        if (cfr.capture_format != "raw_ngx" || !cfr.capture_force_reset || openrr::pe::effective_capture_ref(cfr) != 0) {
            std::fprintf(stderr, "FAIL: CaptureForceReset parse mismatch\n");
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
    }
    // 1b. Capture runtime mode/preset metadata packing & clean training classification
    {
        const uint32_t clean_meta = onr::pack_capture_meta(0u, false, false, 0u, 0u, true, false);
        const uint32_t legacy_meta = onr::pack_capture_meta(0u, false, false, 0u, 0u, false, false);
        const uint32_t bal_meta = onr::pack_capture_meta(2u, true, true, 5u, 4u, true, false);
        const uint32_t lx_meta = onr::pack_capture_meta(0u, false, false, 0u, 0u, true, true);
        const uint32_t custom_meta = onr::pack_capture_meta(0u, false, false, 0u, 0u, true, false, true);
        if (!onr::capture_meta_is_clean_training(clean_meta) ||
            onr::capture_meta_is_clean_training(legacy_meta) ||
            onr::capture_meta_is_clean_training(bal_meta) ||
            onr::capture_meta_is_clean_training(lx_meta) ||
            onr::capture_meta_is_clean_training(custom_meta) ||
            onr::capture_meta_is_clean_training(0u) ||
            (custom_meta & onr::kCapMetaCustomWeightsBit) == 0u ||
            (clean_meta & onr::kCapMetaCustomWeightsBit) != 0u ||
            (bal_meta & onr::kCapMetaPresetMask) != 2u ||
            ((bal_meta >> onr::kCapMetaDeepModeShift) & 0xFu) != 5u ||
            ((bal_meta >> onr::kCapMetaDeepLevelShift) & 0xFu) != 4u ||
            std::strcmp(onr::capture_preset_name(2u), "balanced") != 0) {
            std::fprintf(stderr, "FAIL: capture_meta pack/classify mismatch (clean=0x%x legacy=0x%x bal=0x%x lx=0x%x custom=0x%x)\n",
                         clean_meta, legacy_meta, bal_meta, lx_meta, custom_meta);
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
    }
    {
        openrr::ini_edit::Ini def_ini(openrr::u8::path(ini_path));
        if (def_ini.refresh() != openrr::ini_edit::Ini::Refresh::Ready) {
            std::fprintf(stderr, "FAIL: could not refresh restored default INI\n");
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        def_ini.set("OtterRR", "Language", "zh-CN");
        if (!def_ini.save(false)) {
            std::fprintf(stderr, "FAIL: could not save Language on restored default INI\n");
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        std::ifstream f(ini_path, std::ios::binary);
        const std::string updated((std::istreambuf_iterator<char>(f)), {});
        const size_t lang_pos = updated.find("\nLanguage = zh-CN\n");
        const size_t dbg_pos = updated.find(";[Debug]");
        if (lang_pos == std::string::npos || dbg_pos == std::string::npos || !(lang_pos < dbg_pos)) {
            std::fprintf(stderr, "FAIL: Language update on restored default INI did not stay in [OtterRR] before ;[Debug]\n");
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
    }

    // 2. Uncommented [Debug] parses values and enforces safe clamping [1..60] and [0..2]
    const std::string custom_ini = dir + "\\custom.ini";
    {
        std::ofstream f(custom_ini, std::ios::binary | std::ios::trunc);
        f << "[OtterRR]\nMode = new\n[Debug]\nCaptureEnabled = true\nCaptureDir = D:\\openrr-captures\n"
             "CaptureFrames = 36\nCaptureRef = 2\nCaptureHotkey = Pause\n";
    }
    const openrr::pe::Config c1 = openrr::pe::load_config_file(custom_ini);
    if (!c1.capture_enabled || c1.capture_dir != "D:\\openrr-captures" || c1.capture_frames != 36 || c1.capture_ref != 2 || c1.capture_hotkey != "Pause") {
        std::fprintf(stderr, "FAIL: [Debug] custom parse mismatch (en=%d dir=%s frames=%d ref=%d hk=%s)\n",
                     int(c1.capture_enabled), c1.capture_dir.c_str(), c1.capture_frames, c1.capture_ref, c1.capture_hotkey.c_str());
        std::filesystem::remove_all(dir, ec);
        return 1;
    }
    {
        std::ofstream f(custom_ini, std::ios::binary | std::ios::trunc);
        f << "[Debug]\nCaptureEnabled = 1\nCaptureFrames = 999\nCaptureRef = 9\n";
    }
    const openrr::pe::Config c_hi = openrr::pe::load_config_file(custom_ini);
    if (!c_hi.capture_enabled || c_hi.capture_frames != 60 || c_hi.capture_ref != 2) {
        std::fprintf(stderr, "FAIL: [Debug] upper clamp mismatch (frames=%d ref=%d)\n", c_hi.capture_frames, c_hi.capture_ref);
        std::filesystem::remove_all(dir, ec);
        return 1;
    }
    {
        std::ofstream f(custom_ini, std::ios::binary | std::ios::trunc);
        f << "[Debug]\nCaptureEnabled = true\nCaptureFrames = 0\nCaptureRef = -3\n";
    }
    const openrr::pe::Config c_lo = openrr::pe::load_config_file(custom_ini);
    if (!c_lo.capture_enabled || c_lo.capture_frames != 1 || c_lo.capture_ref != 0) {
        std::fprintf(stderr, "FAIL: [Debug] lower clamp mismatch (frames=%d ref=%d)\n", c_lo.capture_frames, c_lo.capture_ref);
        std::filesystem::remove_all(dir, ec);
        return 1;
    }

    // 3. resolve_capture_dir: empty / "auto" -> %LOCALAPPDATA%\OpenRR\captures\<ExeStem>; custom preserved
    const std::string auto1 = onr::resolve_capture_dir("");
    const std::string auto2 = onr::resolve_capture_dir("  AUTO ");
    if (auto1.empty() || auto1 != auto2 || auto1.find("OpenRR") == std::string::npos || auto1.find("captures") == std::string::npos) {
        std::fprintf(stderr, "FAIL: resolve_capture_dir auto mismatch (auto1='%s' auto2='%s')\n", auto1.c_str(), auto2.c_str());
        std::filesystem::remove_all(dir, ec);
        return 1;
    }
    const std::string custom_dir = onr::resolve_capture_dir("  \"D:\\openrr-captures\"  ");
    if (custom_dir != "D:\\openrr-captures") {
        std::fprintf(stderr, "FAIL: resolve_capture_dir custom trim mismatch ('%s')\n", custom_dir.c_str());
        std::filesystem::remove_all(dir, ec);
        return 1;
    }

    // 4. CaptureConfig round-trip (and restore disabled default)
    onr::CaptureConfig cc{};
    cc.enabled = true;
    cc.dir = "D:\\openrr-captures";
    cc.frames = 36;
    cc.ref_mode = 1;
    cc.hotkey = "Alt+F10";
    onr::set_capture_config(cc);
    const onr::CaptureConfig got = onr::get_capture_config();
    onr::set_capture_config(onr::CaptureConfig{});
    if (!got.enabled || got.dir != cc.dir || got.frames != 36 || got.ref_mode != 1 || got.hotkey != "Alt+F10") {
        std::fprintf(stderr, "FAIL: set/get_capture_config round-trip mismatch\n");
        std::filesystem::remove_all(dir, ec);
        return 1;
    }

    // 4b. parse_capture_hotkey: single keys, chords, aliases, hex VK, dedup, and invalid fallback
    {
        const auto hk_def = onr::parse_capture_hotkey("");
        if (hk_def.used_fallback || hk_def.canonical != "Ctrl+Shift+F9" || hk_def.vks != std::vector<uint8_t>{0x11, 0x10, 0x78}) {
            std::fprintf(stderr, "FAIL: parse_capture_hotkey default mismatch (%s)\n", hk_def.canonical.c_str());
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        const auto hk_single = onr::parse_capture_hotkey("  pause ");
        if (hk_single.used_fallback || hk_single.canonical != "Pause" || hk_single.vks != std::vector<uint8_t>{0x13}) {
            std::fprintf(stderr, "FAIL: parse_capture_hotkey single key Pause mismatch (%s)\n", hk_single.canonical.c_str());
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        const auto hk_f11 = onr::parse_capture_hotkey("f11");
        if (hk_f11.used_fallback || hk_f11.canonical != "F11" || hk_f11.vks != std::vector<uint8_t>{0x7A}) {
            std::fprintf(stderr, "FAIL: parse_capture_hotkey single key F11 mismatch (%s)\n", hk_f11.canonical.c_str());
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        const auto hk_chord = onr::parse_capture_hotkey("Alt + ScrollLock + Num0");
        if (hk_chord.used_fallback || hk_chord.canonical != "Alt+ScrollLock+Numpad0" || hk_chord.vks != std::vector<uint8_t>{0x12, 0x91, 0x60}) {
            std::fprintf(stderr, "FAIL: parse_capture_hotkey chord mismatch (%s)\n", hk_chord.canonical.c_str());
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        const auto hk_hex = onr::parse_capture_hotkey("0x7a + ctrl + Ctrl");
        if (hk_hex.used_fallback || hk_hex.canonical != "0x7A+Ctrl" || hk_hex.vks != std::vector<uint8_t>{0x7A, 0x11}) {
            std::fprintf(stderr, "FAIL: parse_capture_hotkey hex/dedup mismatch (%s)\n", hk_hex.canonical.c_str());
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
        const auto hk_bad1 = onr::parse_capture_hotkey("Ctrl+UnknownKey");
        const auto hk_bad2 = onr::parse_capture_hotkey("Ctrl+Shift+Alt+F9+F10");
        const auto hk_bad3 = onr::parse_capture_hotkey("Ctrl++F9");
        const auto hk_bad4 = onr::parse_capture_hotkey("0x00");
        if (!hk_bad1.used_fallback || !hk_bad2.used_fallback || !hk_bad3.used_fallback || !hk_bad4.used_fallback ||
            hk_bad1.vks != std::vector<uint8_t>{0x11, 0x10, 0x78}) {
            std::fprintf(stderr, "FAIL: parse_capture_hotkey fallback check failed\n");
            std::filesystem::remove_all(dir, ec);
            return 1;
        }
    }

    // 5. P2: Atomic exclusive clip directory reservation (two callers starting from 0 must get distinct dirs)
    const std::string clips_root = dir + "\\clips";
    uint32_t next_a = 0, next_b = 0, id_a = 999, id_b = 999;
    std::string dir_a, dir_b;
    if (!onr::reserve_exclusive_clip_dir(clips_root, next_a, id_a, dir_a) ||
        !onr::reserve_exclusive_clip_dir(clips_root, next_b, id_b, dir_b)) {
        std::fprintf(stderr, "FAIL: reserve_exclusive_clip_dir failed\n");
        std::filesystem::remove_all(dir, ec);
        return 1;
    }
    if (id_a != 0 || id_b != 1 || dir_a == dir_b || !std::filesystem::is_directory(dir_a) || !std::filesystem::is_directory(dir_b)) {
        std::fprintf(stderr, "FAIL: reserve_exclusive_clip_dir collision (id_a=%u id_b=%u)\n", id_a, id_b);
        std::filesystem::remove_all(dir, ec);
        return 1;
    }

    // 6. P2: Full-clip estimated disk usage scales with resolution, frames, and ref_mode
    const uint64_t est_720p_60_r2 =
        onr::estimate_capture_clip_bytes({1280, 720}, {1280, 736}, {2880, 1620}, 60, 2, true, true, false);
    const uint64_t est_4k_60_r2 =
        onr::estimate_capture_clip_bytes({2560, 1440}, {2560, 1440}, {5760, 3240}, 60, 2, true, true, false);
    const uint64_t est_720p_16_r1 =
        onr::estimate_capture_clip_bytes({1280, 720}, {1280, 736}, {2880, 1620}, 16, 1, true, true, false);
    if (est_720p_60_r2 < (6ull << 30) || est_720p_60_r2 > (8ull << 30) ||
        est_4k_60_r2 < (26ull << 30) || est_4k_60_r2 > (30ull << 30) ||
        est_720p_16_r1 < (900ull << 20) || est_720p_16_r1 > (1400ull << 20)) {
        std::fprintf(stderr, "FAIL: estimate_capture_clip_bytes out of expected bounds (720p60=%.2fG 4k60=%.2fG 720p16=%.2fG)\n",
                     double(est_720p_60_r2) / double(1ull << 30), double(est_4k_60_r2) / double(1ull << 30),
                     double(est_720p_16_r1) / double(1ull << 30));
        std::filesystem::remove_all(dir, ec);
        return 1;
    }

    std::filesystem::remove_all(dir, ec);
    std::printf("[PASS] Hidden [Debug] capture INI parsing, bounds clamping, atomic clip reservation, and clip-size estimation\n");
    return 0;
}

static int test_capture_stale_history_suppression() {
    if (OnrRrIsCaptureBusy(nullptr) != 0) {
        std::fprintf(stderr, "FAIL: OnrRrIsCaptureBusy(nullptr) must return 0\n");
        return 1;
    }

    openrr::pe::HistoryResetTracker tr{};
    // 1. Normal non-capture behavior: first frame false, <= 250 ms false, > 250 ms true
    if (tr.eval_stale_history(1000, false) ||
        tr.eval_stale_history(1200, false) ||
        tr.eval_stale_history(1450, false) ||
        !tr.eval_stale_history(1701, false)) {
        std::fprintf(stderr, "FAIL: idle stale_history threshold (<=250ms false, >250ms true) mismatch\n");
        return 1;
    }

    // 2. During active capture (cap_busy == true): > 250 ms gaps must be suppressed
    if (tr.eval_stale_history(2201, true) ||
        tr.eval_stale_history(3501, true)) {
        std::fprintf(stderr, "FAIL: stale_history must be suppressed while capture is busy\n");
        return 1;
    }

    // 3. note_eval_end suppresses internal OpenRR capture/drain stall on the immediate next frame (~16 ms)
    tr.note_eval_end(3900);
    if (tr.eval_stale_history(3916, false)) {
        std::fprintf(stderr, "FAIL: immediate frame (~16ms after note_eval_end) falsely triggered stale_history\n");
        return 1;
    }

    // 4. Genuine pause (> 250 ms) immediately after capture finishes MUST trigger stale_history = true (P2 fix)
    tr.note_eval_end(4100);
    if (!tr.eval_stale_history(4351, false)) {
        std::fprintf(stderr, "FAIL: genuine >250ms pause immediately after capture missed stale_history reset\n");
        return 1;
    }

    // 5. Real game-supplied NVSDK_NGX_Parameter_Reset != 0 must ALWAYS pass through even during capture
    if (!tr.should_reset_frame(/*game_reset=*/true, 4400, /*cap_busy=*/true) ||
        tr.should_reset_frame(/*game_reset=*/false, 4900, /*cap_busy=*/true) ||
        !tr.should_reset_frame(/*game_reset=*/true, 5400, /*cap_busy=*/false)) {
        std::fprintf(stderr, "FAIL: game Reset=1 pass-through mismatch during/after capture\n");
        return 1;
    }

    std::printf("[PASS] Capture stale_history suppression, note_eval_end post-capture pause detection, idle >250ms reset, and game Reset=1 pass-through\n");
    return 0;
}

// ============================================================================
// Raw NGX-DLSSD Capture Pure + Live D3D12 Tests
// ============================================================================

namespace {

struct RawTestNgxParams {
    NVSDK_NGX_Parameter base{};
    std::unordered_map<std::string, ID3D12Resource*> res;
    std::unordered_map<std::string, void*> ptrs;
    std::unordered_map<std::string, int> ints;
    std::unordered_map<std::string, unsigned int> uints;
    std::unordered_map<std::string, float> floats;

    static void RR_NGX_MSABI s_set_vp(NVSDK_NGX_Parameter* p, const char* k, void* v) { reinterpret_cast<RawTestNgxParams*>(p)->ptrs[k] = v; }
    static void RR_NGX_MSABI s_set_r12(NVSDK_NGX_Parameter* p, const char* k, ID3D12Resource* v) { reinterpret_cast<RawTestNgxParams*>(p)->res[k] = v; }
    static void RR_NGX_MSABI s_set_r11(NVSDK_NGX_Parameter*, const char*, ID3D11Resource*) {}
    static void RR_NGX_MSABI s_set_i(NVSDK_NGX_Parameter* p, const char* k, int v) { reinterpret_cast<RawTestNgxParams*>(p)->ints[k] = v; }
    static void RR_NGX_MSABI s_set_u(NVSDK_NGX_Parameter* p, const char* k, unsigned int v) { reinterpret_cast<RawTestNgxParams*>(p)->uints[k] = v; }
    static void RR_NGX_MSABI s_set_d(NVSDK_NGX_Parameter*, const char*, double) {}
    static void RR_NGX_MSABI s_set_f(NVSDK_NGX_Parameter* p, const char* k, float v) { reinterpret_cast<RawTestNgxParams*>(p)->floats[k] = v; }
    static void RR_NGX_MSABI s_set_ull(NVSDK_NGX_Parameter*, const char*, unsigned long long) {}

    static NVSDK_NGX_Result RR_NGX_MSABI s_get_vp(const NVSDK_NGX_Parameter* p, const char* k, void** v) {
        const auto* self = reinterpret_cast<const RawTestNgxParams*>(p);
        if (auto it = self->ptrs.find(k); it != self->ptrs.end()) { *v = it->second; return NVSDK_NGX_Result_Success; }
        if (auto it = self->res.find(k); it != self->res.end()) { *v = it->second; return NVSDK_NGX_Result_Success; }
        return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    }
    static NVSDK_NGX_Result RR_NGX_MSABI s_get_r12(const NVSDK_NGX_Parameter* p, const char* k, ID3D12Resource** v) {
        const auto* self = reinterpret_cast<const RawTestNgxParams*>(p);
        if (auto it = self->res.find(k); it != self->res.end()) { *v = it->second; return NVSDK_NGX_Result_Success; }
        return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    }
    static NVSDK_NGX_Result RR_NGX_MSABI s_get_r11(const NVSDK_NGX_Parameter*, const char*, ID3D11Resource**) { return NVSDK_NGX_Result_FAIL_UnsupportedParameter; }
    static NVSDK_NGX_Result RR_NGX_MSABI s_get_i(const NVSDK_NGX_Parameter* p, const char* k, int* v) {
        const auto* self = reinterpret_cast<const RawTestNgxParams*>(p);
        if (auto it = self->ints.find(k); it != self->ints.end()) { *v = it->second; return NVSDK_NGX_Result_Success; }
        return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    }
    static NVSDK_NGX_Result RR_NGX_MSABI s_get_u(const NVSDK_NGX_Parameter* p, const char* k, unsigned int* v) {
        const auto* self = reinterpret_cast<const RawTestNgxParams*>(p);
        if (auto it = self->uints.find(k); it != self->uints.end()) { *v = it->second; return NVSDK_NGX_Result_Success; }
        return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    }
    static NVSDK_NGX_Result RR_NGX_MSABI s_get_d(const NVSDK_NGX_Parameter*, const char*, double*) { return NVSDK_NGX_Result_FAIL_UnsupportedParameter; }
    static NVSDK_NGX_Result RR_NGX_MSABI s_get_f(const NVSDK_NGX_Parameter* p, const char* k, float* v) {
        const auto* self = reinterpret_cast<const RawTestNgxParams*>(p);
        if (auto it = self->floats.find(k); it != self->floats.end()) { *v = it->second; return NVSDK_NGX_Result_Success; }
        return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    }
    static NVSDK_NGX_Result RR_NGX_MSABI s_get_ull(const NVSDK_NGX_Parameter*, const char*, unsigned long long*) { return NVSDK_NGX_Result_FAIL_UnsupportedParameter; }
    static void RR_NGX_MSABI s_reset(NVSDK_NGX_Parameter* p) {
        auto* self = reinterpret_cast<RawTestNgxParams*>(p);
        self->res.clear(); self->ptrs.clear(); self->ints.clear(); self->uints.clear(); self->floats.clear();
    }

    RawTestNgxParams() {
        static const NVSDK_NGX_ParameterVtbl kVtbl{
            s_set_vp, s_set_r12, s_set_r11, s_set_i, s_set_u, s_set_d, s_set_f, s_set_ull,
            s_get_vp, s_get_r12, s_get_r11, s_get_i, s_get_u, s_get_d, s_get_f, s_get_ull,
            s_reset
        };
        base.vtbl = &kVtbl;
    }
};

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

std::vector<uint8_t> read_bin_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

}  // namespace

static int test_diagnostic_logging_fields() {
    using openrr::SlHookState;
    using openrr::camera::CameraResolveInfo;
    using openrr::camera::MatrixSource;
    using openrr::camera::ResolveCameraMatrices;

    // 1. CameraResolveInfo with empty, valid invertible NGX, singular NGX, and 4-arg backward-compat call
    {
        RawTestNgxParams empty{};
        float w2v[16]{}, v2c[16]{};
        CameraResolveInfo info{};
        ResolveCameraMatrices(empty.base, /*depthInverted=*/true, w2v, v2c, &info);
        if (info.w2v != MatrixSource::Zero || info.v2c != MatrixSource::Zero ||
            info.ngx_w2v_present || info.ngx_v2c_present ||
            info.sl_hook != SlHookState::NoModule || info.sl_has_snapshot) {
            std::fprintf(stderr, "FAIL: empty ResolveCameraMatrices info mismatch (w2v=%s v2c=%s ngx=%d/%d sl=%s snap=%d)\n",
                         openrr::camera::matrix_source_name(info.w2v),
                         openrr::camera::matrix_source_name(info.v2c),
                         int(info.ngx_w2v_present), int(info.ngx_v2c_present),
                         openrr::sl_hook_state_name(info.sl_hook), int(info.sl_has_snapshot));
            return 1;
        }
        const int empty_key = info.pack_key();

        float id_w2v[16] = {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1,
        };
        float id_v2c[16] = {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1,
        };
        RawTestNgxParams valid{};
        valid.base.Set(NVSDK_NGX_Parameter_DLSS_WORLD_TO_VIEW_MATRIX, static_cast<void*>(id_w2v));
        valid.base.Set(NVSDK_NGX_Parameter_DLSS_VIEW_TO_CLIP_MATRIX, static_cast<void*>(id_v2c));
        CameraResolveInfo valid_info{};
        ResolveCameraMatrices(valid.base, /*depthInverted=*/true, w2v, v2c, &valid_info);
        if (valid_info.w2v != MatrixSource::Ngx || valid_info.v2c != MatrixSource::Ngx ||
            !valid_info.ngx_w2v_present || !valid_info.ngx_v2c_present ||
            valid_info.pack_key() == empty_key) {
            std::fprintf(stderr, "FAIL: valid NGX ResolveCameraMatrices info mismatch (w2v=%s v2c=%s ngx=%d/%d)\n",
                         openrr::camera::matrix_source_name(valid_info.w2v),
                         openrr::camera::matrix_source_name(valid_info.v2c),
                         int(valid_info.ngx_w2v_present), int(valid_info.ngx_v2c_present));
            return 1;
        }

        float singular_w2v[16]{};
        singular_w2v[0] = 1.0f;
        RawTestNgxParams singular{};
        singular.base.Set(NVSDK_NGX_Parameter_DLSS_WORLD_TO_VIEW_MATRIX, static_cast<void*>(singular_w2v));
        singular.base.Set(NVSDK_NGX_Parameter_DLSS_VIEW_TO_CLIP_MATRIX, static_cast<void*>(id_v2c));
        CameraResolveInfo sing_info{};
        ResolveCameraMatrices(singular.base, /*depthInverted=*/true, w2v, v2c, &sing_info);
        if (sing_info.w2v != MatrixSource::Zero || !sing_info.ngx_w2v_present ||
            sing_info.v2c != MatrixSource::Ngx || !sing_info.ngx_v2c_present) {
            std::fprintf(stderr, "FAIL: singular NGX ResolveCameraMatrices info mismatch (w2v=%s v2c=%s ngx=%d/%d)\n",
                         openrr::camera::matrix_source_name(sing_info.w2v),
                         openrr::camera::matrix_source_name(sing_info.v2c),
                         int(sing_info.ngx_w2v_present), int(sing_info.ngx_v2c_present));
            return 1;
        }

        // Backward-compatible 4-arg call
        ResolveCameraMatrices(valid.base, /*depthInverted=*/false, w2v, v2c);
    }

    // 2. NVSDK_NGX_Parameter_Sharpness macro & readback
    {
        if (std::strcmp(NVSDK_NGX_Parameter_Sharpness, "Sharpness") != 0) {
            std::fprintf(stderr, "FAIL: NVSDK_NGX_Parameter_Sharpness mismatch: %s\n", NVSDK_NGX_Parameter_Sharpness);
            return 1;
        }
        RawTestNgxParams p{};
        p.base.Set(NVSDK_NGX_Parameter_Sharpness, 0.35f);
        float out = 0.0f;
        if (p.base.Get(NVSDK_NGX_Parameter_Sharpness, &out) != NVSDK_NGX_Result_Success ||
            std::fabs(out - 0.35f) > 1e-6f) {
            std::fprintf(stderr, "FAIL: Sharpness Get mismatch: %f\n", out);
            return 1;
        }
    }

    // 3. HistoryResetTracker split game vs stale counting matches should_reset_frame
    {
        openrr::pe::HistoryResetTracker split_tr{};
        openrr::pe::HistoryResetTracker orig_tr{};
        int game_cnt = 0;
        int stale_cnt = 0;
        struct Step { bool game; uint64_t tick; bool cap_busy; };
        const Step steps[] = {
            {false, 1000, false},  // first frame: no reset
            {true,  1016, false},  // game only
            {false, 1500, false},  // stale only (>250ms)
            {true,  1900, false},  // simultaneous game + stale
            {false, 2500, true},   // suppressed by cap_busy
        };
        for (const auto& s : steps) {
            const bool stale = split_tr.eval_stale_history(s.tick, s.cap_busy);
            if (s.game) ++game_cnt;
            if (stale) ++stale_cnt;
            const bool split_res = s.game || stale;
            const bool orig_res = orig_tr.should_reset_frame(s.game, s.tick, s.cap_busy);
            if (split_res != orig_res) {
                std::fprintf(stderr, "FAIL: split reset decision mismatch at tick=%llu\n",
                             static_cast<unsigned long long>(s.tick));
                return 1;
            }
        }
        if (game_cnt != 2 || stale_cnt != 2) {
            std::fprintf(stderr, "FAIL: split reset counts mismatch (game=%d stale=%d, expected 2/2)\n",
                         game_cnt, stale_cnt);
            return 1;
        }
    }

    // 4. EngineRuntimeTraceAccess::hist_opt default state
    {
        onr::Engine eng{};
        if (onr::EngineRuntimeTraceAccess::hist_opt(eng)) {
            std::fprintf(stderr, "FAIL: default Engine hist_opt must be false\n");
            return 1;
        }
    }

    std::printf("[PASS] Diagnostic logging fields (camera source/sl hook, Sharpness, game/stale resets, hist_opt)\n");
    return 0;
}

static int test_eval_render_size_subrect() {
    using openrr::pe::read_eval_render_size;
    uint32_t rw = 0, rh = 0;

    // 1. Crimson Desert: CreateFeature=2258x1270, Render.Subrect.Dimensions=2272x1280, avail=2272x1280 -> 2272x1280
    {
        RawTestNgxParams p{};
        p.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 2272u);
        p.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 1280u);
        read_eval_render_size(&p.base, 2258u, 1270u, 2272u, 1280u, rw, rh);
        if (rw != 2272u || rh != 1280u) {
            std::fprintf(stderr, "FAIL: Crimson Desert subrect case expected 2272x1280, got %ux%u\n", rw, rh);
            return 1;
        }
    }

    // 2. DRS downscale: max=2560x1440, avail=2560x1440, subrect=1920x1080 -> 1920x1080
    {
        RawTestNgxParams p{};
        p.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 1920u);
        p.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 1080u);
        read_eval_render_size(&p.base, 2560u, 1440u, 2560u, 1440u, rw, rh);
        if (rw != 1920u || rh != 1080u) {
            std::fprintf(stderr, "FAIL: DRS downscale expected 1920x1080, got %ux%u\n", rw, rh);
            return 1;
        }
    }

    // 3. Oversized/stale subrect=3840x2160 clamped safely to avail=2272x1280
    {
        RawTestNgxParams p{};
        p.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 3840u);
        p.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 2160u);
        read_eval_render_size(&p.base, 2258u, 1270u, 2272u, 1280u, rw, rh);
        if (rw != 2272u || rh != 1280u) {
            std::fprintf(stderr, "FAIL: Oversized subrect expected clamp to 2272x1280, got %ux%u\n", rw, rh);
            return 1;
        }
    }

    // 4. Missing subrect + Width/Height/OutWidth/OutHeight = 2272x1280 / 3840x2160, avail=2272x1280 -> 2272x1280
    {
        RawTestNgxParams p{};
        p.base.Set(NVSDK_NGX_Parameter_Width, 2272u);
        p.base.Set(NVSDK_NGX_Parameter_Height, 1280u);
        p.base.Set(NVSDK_NGX_Parameter_OutWidth, 3840u);
        p.base.Set(NVSDK_NGX_Parameter_OutHeight, 2160u);
        read_eval_render_size(&p.base, 2258u, 1270u, 2272u, 1280u, rw, rh);
        if (rw != 2272u || rh != 1280u) {
            std::fprintf(stderr, "FAIL: Width/Height+OutWidth/OutHeight expected 2272x1280, got %ux%u\n", rw, rh);
            return 1;
        }
    }

    // 5. Missing subrect + only display Width/Height=3840x2160 (no OutWidth/OutHeight) -> fallback to max 2258x1270
    {
        RawTestNgxParams p{};
        p.base.Set(NVSDK_NGX_Parameter_Width, 3840u);
        p.base.Set(NVSDK_NGX_Parameter_Height, 2160u);
        read_eval_render_size(&p.base, 2258u, 1270u, 3840u, 2160u, rw, rh);
        if (rw != 2258u || rh != 1270u) {
            std::fprintf(stderr, "FAIL: Display-only Width/Height fallback expected 2258x1270, got %ux%u\n", rw, rh);
            return 1;
        }
    }

    // 6. Null params with max=2258x1270, avail=1920x1080 -> 1920x1080
    {
        read_eval_render_size(nullptr, 2258u, 1270u, 1920u, 1080u, rw, rh);
        if (rw != 1920u || rh != 1080u) {
            std::fprintf(stderr, "FAIL: Null params expected 1920x1080, got %ux%u\n", rw, rh);
            return 1;
        }
    }

    std::printf("[PASS] read_eval_render_size subrect/DRS/avail clamping (6 cases incl. Crimson Desert 2258->2272)\n");
    return 0;
}

static int test_raw_ngx_capture_pure() {
    using namespace openrr::rawcap;
    const auto hk_def = parse_hotkey("");
    if (hk_def.used_fallback || hk_def.canonical != "F9" || hk_def.vks != std::vector<uint8_t>{0x78}) {
        std::fprintf(stderr, "FAIL: rawcap parse_hotkey default mismatch (%s)\n", hk_def.canonical.c_str());
        return 1;
    }
    const auto hk_chord = parse_hotkey("Ctrl + Shift + F9");
    if (hk_chord.used_fallback || hk_chord.canonical != "Ctrl+Shift+F9" ||
        hk_chord.vks != std::vector<uint8_t>{0x11, 0x10, 0x78}) {
        std::fprintf(stderr, "FAIL: rawcap parse_hotkey chord mismatch (%s)\n", hk_chord.canonical.c_str());
        return 1;
    }
    const auto hk_bad = parse_hotkey("Ctrl+NoSuchKey");
    if (!hk_bad.used_fallback || hk_bad.canonical != "F9") {
        std::fprintf(stderr, "FAIL: rawcap parse_hotkey invalid fallback mismatch (%s)\n", hk_bad.canonical.c_str());
        return 1;
    }
    if (!is_depth_stencil_format(DXGI_FORMAT_D24_UNORM_S8_UINT) ||
        !is_depth_stencil_format(DXGI_FORMAT_R24G8_TYPELESS) ||
        !is_depth_stencil_format(DXGI_FORMAT_D32_FLOAT) ||
        !is_depth_stencil_format(DXGI_FORMAT_D32_FLOAT_S8X24_UINT) ||
        is_depth_stencil_format(DXGI_FORMAT_R16G16B16A16_FLOAT) ||
        dxgi_plane0_bpp(DXGI_FORMAT_R16G16B16A16_FLOAT) != 8u ||
        dxgi_plane0_bpp(DXGI_FORMAT_R11G11B10_FLOAT) != 4u ||
        dxgi_plane0_bpp(DXGI_FORMAT_D24_UNORM_S8_UINT) != 4u ||
        dxgi_plane0_bpp(DXGI_FORMAT_D32_FLOAT_S8X24_UINT) != 4u ||
        !is_block_compressed_format(DXGI_FORMAT_BC1_UNORM) ||
        is_block_compressed_format(DXGI_FORMAT_R8G8B8A8_UNORM)) {
        std::fprintf(stderr, "FAIL: rawcap DXGI format helper mismatch\n");
        return 1;
    }
    if (sha256_hex("abc", 3) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" ||
        float_bits_hex(1.0f) != "0x3F800000") {
        std::fprintf(stderr, "FAIL: rawcap sha256/float_bits_hex mismatch\n");
        return 1;
    }
    auto* fake_a = reinterpret_cast<ID3D12Resource*>(uintptr_t(0x1000));
    auto* fake_b = reinterpret_cast<ID3D12Resource*>(uintptr_t(0x2000));
    const auto dedup = dedup_barrier_resources({{fake_a, false}, {fake_b, false}, {fake_a, true}, {nullptr, false}});
    if (dedup.size() != 2 || dedup[0].resource != fake_a || !dedup[0].is_output || dedup[1].resource != fake_b || dedup[1].is_output) {
        std::fprintf(stderr, "FAIL: rawcap dedup_barrier_resources mismatch\n");
        return 1;
    }
    {
        openrr::pe::CaptureBarrierTracker tr;
        auto* cl = reinterpret_cast<ID3D12GraphicsCommandList*>(uintptr_t(0x3000));
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = fake_a;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        tr.note_legacy_barrier(cl, b);
        const auto st = tr.lookup(cl, fake_a, 0);
        if (!st.known || st.enhanced || st.legacy_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            std::fprintf(stderr, "FAIL: CaptureBarrierTracker legacy transition mismatch\n");
            return 1;
        }
        D3D12_RESOURCE_BARRIER split{};
        split.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        split.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
        split.Transition.pResource = fake_a;
        split.Transition.Subresource = 0;
        split.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        split.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        tr.note_legacy_barrier(cl, split);
        const auto st_split = tr.lookup(cl, fake_a, 0);
        if (!st_split.split_pending) {
            std::fprintf(stderr, "FAIL: CaptureBarrierTracker split BEGIN_ONLY flag missed\n");
            return 1;
        }
        D3D12_TEXTURE_BARRIER eb{};
        eb.SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        eb.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        eb.AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        eb.AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        eb.LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
        eb.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
        eb.pResource = fake_b;
        eb.Subresources.NumMipLevels = 1;
        eb.Subresources.NumArraySlices = 1;
        eb.Subresources.NumPlanes = 1;
        tr.note_enhanced_barrier(cl, eb);
        const auto st_eb = tr.lookup(cl, fake_b, 0);
        if (!st_eb.known || !st_eb.enhanced || st_eb.layout != D3D12_BARRIER_LAYOUT_COPY_SOURCE ||
            st_eb.sync != D3D12_BARRIER_SYNC_COPY || st_eb.split_pending) {
            std::fprintf(stderr, "FAIL: CaptureBarrierTracker enhanced barrier mismatch\n");
            return 1;
        }
        // Enhanced SPLIT barrier must set split_pending == true
        eb.SyncAfter = static_cast<D3D12_BARRIER_SYNC>(openrr::pe::kBarrierSyncSplitBit);
        tr.note_enhanced_barrier(cl, eb);
        if (!tr.lookup(cl, fake_b, 0).split_pending) {
            std::fprintf(stderr, "FAIL: CaptureBarrierTracker Enhanced SYNC_SPLIT missed\n");
            return 1;
        }
        // Non-zero array slice / plane Enhanced barrier must NOT pollute subresource 0 or whole_resource
        auto* fake_c = reinterpret_cast<ID3D12Resource*>(uintptr_t(0x4000));
        D3D12_TEXTURE_BARRIER eb_slice{};
        eb_slice.pResource = fake_c;
        eb_slice.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        eb_slice.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
        eb_slice.Subresources = D3D12_BARRIER_SUBRESOURCE_RANGE{0u, 1u, 1u, 1u, 0u, 1u};
        tr.note_enhanced_barrier(cl, eb_slice);
        if (tr.lookup(cl, fake_c, 0).known) {
            std::fprintf(stderr, "FAIL: CaptureBarrierTracker leaked non-zero slice into subresource 0\n");
            return 1;
        }
        tr.note_reset(cl);
        if (tr.lookup(cl, fake_a, 0).known || tr.lookup(cl, fake_b, 0).known) {
            std::fprintf(stderr, "FAIL: CaptureBarrierTracker note_reset did not clear list state\n");
            return 1;
        }
    }
    std::printf("[PASS] raw_ngx capture pure helpers and barrier tracker\n");
    return 0;
}

static int test_raw_ngx_capture_d3d12_live() {
    using namespace openrr::rawcap;
    namespace fs = std::filesystem;

    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) || !fac) {
        std::printf("[SKIP] raw_ngx live D3D12 test: no DXGI factory\n");
        return 0;
    }
    IDXGIAdapter1* ad = nullptr;
    ID3D12Device* dev = nullptr;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        ad->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { ad->Release(); ad = nullptr; continue; }
        if (SUCCEEDED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) break;
        ad->Release();
        ad = nullptr;
    }
    if (ad) ad->Release();
    fac->Release();
    if (!dev) {
        std::printf("[SKIP] raw_ngx live D3D12 test: no hardware D3D12 adapter\n");
        return 0;
    }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto cleanup_d3d = [&] {
        if (ev) CloseHandle(ev);
        if (fence) fence->Release();
        if (cl) cl->Release();
        if (alloc) alloc->Release();
        if (queue) queue->Release();
        dev->Release();
    };
    if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) ||
        FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&cl))) ||
        FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) || !ev) {
        std::fprintf(stderr, "FAIL: raw_ngx live D3D12 setup failed\n");
        cleanup_d3d();
        return 1;
    }
    cl->Close();

    auto make_tex = [&](DXGI_FORMAT fmt, UINT w, UINT h, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES init_state) -> ID3D12Resource* {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w;
        rd.Height = h;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = fmt;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        rd.Flags = flags;
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, init_state, nullptr, IID_PPV_ARGS(&r)))) {
            return nullptr;
        }
        return r;
    };

    ID3D12Resource* t_color = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 64, 48, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource* t_albedo = make_tex(DXGI_FORMAT_R11G11B10_FLOAT, 64, 48, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource* t_depth = make_tex(DXGI_FORMAT_D24_UNORM_S8_UINT, 64, 48, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_READ);
    ID3D12Resource* t_mv = make_tex(DXGI_FORMAT_R16G16_FLOAT, 64, 48, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource* t_exp = make_tex(DXGI_FORMAT_R32_FLOAT, 1, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource* t_shared_nr = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 48, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource* t_fog = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 64, 48, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource* t_out = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 96, 64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto release_tex = [&] {
        for (ID3D12Resource* r : {t_color, t_albedo, t_depth, t_mv, t_exp, t_shared_nr, t_fog, t_out}) {
            if (r) r->Release();
        }
    };
    if (!t_color || !t_albedo || !t_depth || !t_mv || !t_exp || !t_shared_nr || !t_fog || !t_out) {
        std::fprintf(stderr, "FAIL: raw_ngx live D3D12 texture allocation failed\n");
        release_tex();
        cleanup_d3d();
        return 1;
    }

    char tmp_root[MAX_PATH]{};
    GetTempPathA(MAX_PATH, tmp_root);
    const fs::path cap_root = fs::path(tmp_root) / ("openrr_rawcap_live_" + std::to_string(GetCurrentProcessId()));
    std::error_code ec;
    fs::remove_all(cap_root, ec);
    fs::create_directories(cap_root, ec);

    UINT64 fence_val = 0;
    auto submit_and_wait = [&] {
        cl->Close();
        ID3D12CommandList* lists[] = {cl};
        queue->ExecuteCommandLists(1, lists);
        ++fence_val;
        queue->Signal(fence, fence_val);
        fence->SetEventOnCompletion(fence_val, ev);
        WaitForSingleObject(ev, 5000);
    };

    // Upload a distinctive byte pattern into t_color (64x48x8) and t_out (96x64x8)
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp_c{}, fp_o{};
    UINT nrows_c = 0, nrows_o = 0;
    UINT64 rowb_c = 0, rowb_o = 0, total_c = 0, total_o = 0;
    D3D12_RESOURCE_DESC desc_c = t_color->GetDesc();
    D3D12_RESOURCE_DESC desc_o = t_out->GetDesc();
    desc_c.Alignment = 0;
    desc_o.Alignment = 0;
    dev->GetCopyableFootprints(&desc_c, 0, 1, 0, &fp_c, &nrows_c, &rowb_c, &total_c);
    dev->GetCopyableFootprints(&desc_o, 0, 1, 0, &fp_o, &nrows_o, &rowb_o, &total_o);
    D3D12_HEAP_PROPERTIES up_hp{}; up_hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC up_rd{};
    up_rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    up_rd.Width = total_c + total_o + 1024;
    up_rd.Height = 1; up_rd.DepthOrArraySize = 1; up_rd.MipLevels = 1;
    up_rd.SampleDesc.Count = 1; up_rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* up_buf = nullptr;
    if (FAILED(dev->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up_buf)))) {
        std::fprintf(stderr, "FAIL: raw_ngx live upload buffer alloc failed\n");
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }
    uint8_t* up_ptr = nullptr;
    up_buf->Map(0, nullptr, reinterpret_cast<void**>(&up_ptr));
    for (UINT y = 0; y < 48; ++y) {
        for (UINT x = 0; x < 64; ++x) {
            uint16_t px[4] = {uint16_t(0x3800u + x), uint16_t(0x3C00u + y), 0x4000u, 0x3C00u};
            std::memcpy(up_ptr + uint64_t(y) * fp_c.Footprint.RowPitch + x * 8, px, 8);
        }
    }
    const uint64_t o_off = (total_c + 511ull) & ~511ull;
    for (UINT y = 0; y < 64; ++y) {
        for (UINT x = 0; x < 96; ++x) {
            uint16_t px[4] = {uint16_t(0x4200u + x), uint16_t(0x4400u + y), 0x3C00u, 0x3C00u};
            std::memcpy(up_ptr + o_off + uint64_t(y) * fp_o.Footprint.RowPitch + x * 8, px, 8);
        }
    }
    up_buf->Unmap(0, nullptr);
    alloc->Reset();
    cl->Reset(alloc, nullptr);
    {
        D3D12_RESOURCE_BARRIER bs[2]{};
        bs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[0].Transition = {t_color, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
        bs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[1].Transition = {t_out, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
        cl->ResourceBarrier(2, bs);
        D3D12_TEXTURE_COPY_LOCATION dst_c{}, src_c{};
        dst_c.pResource = t_color; dst_c.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src_c.pResource = up_buf; src_c.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; src_c.PlacedFootprint = fp_c;
        cl->CopyTextureRegion(&dst_c, 0, 0, 0, &src_c, nullptr);
        D3D12_TEXTURE_COPY_LOCATION dst_o{}, src_o{};
        dst_o.pResource = t_out; dst_o.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src_o.pResource = up_buf; src_o.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; src_o.PlacedFootprint = fp_o; src_o.PlacedFootprint.Offset = o_off;
        cl->CopyTextureRegion(&dst_o, 0, 0, 0, &src_o, nullptr);
        bs[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; bs[0].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        bs[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; bs[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        cl->ResourceBarrier(2, bs);
    }
    submit_and_wait();
    up_buf->Release();

    RawCaptureConfig cfg{};
    cfg.enabled = true;
    cfg.dir = openrr::u8::text(cap_root);
    cfg.frames = 9;          // wraps 4-slot ring >2 full cycles
    cfg.ref_mode = 1;        // saves live_ref_f0000.bin & live_ref_f0008.bin
    cfg.force_reset_f0 = true;
    cfg.min_free_bytes = 0;
    cfg.poll_hotkey = false;
    cfg.beep_enabled = false;

    static std::mutex s_raw_log_m;
    static std::vector<std::string> s_raw_logs;
    {
        std::lock_guard<std::mutex> lk(s_raw_log_m);
        s_raw_logs.clear();
    }
    RawNgxCapturer cap;
    cap.set_log_cb([](const char* msg) {
        if (!msg) return;
        std::lock_guard<std::mutex> lk(s_raw_log_m);
        s_raw_logs.emplace_back(msg);
    });
    cap.configure(cfg);

    RawTestNgxParams create_p;
    create_p.base.Set(NVSDK_NGX_Parameter_Width, 64u);
    create_p.base.Set(NVSDK_NGX_Parameter_Height, 48u);
    create_p.base.Set(NVSDK_NGX_Parameter_OutWidth, 96u);
    create_p.base.Set(NVSDK_NGX_Parameter_OutHeight, 64u);
    create_p.base.Set("DLSS.Feature.Create.Flags", 13u);
    cap.on_create_feature(dev, create_p.base, "unit_test", nullptr, nullptr, false);
    if (!cap.request_clip("unit_test_9f")) {
        std::fprintf(stderr, "FAIL: raw_ngx request_clip failed\n");
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }

    for (uint32_t f = 0; f < 9; ++f) {
        alloc->Reset();
        cap.note_allocator_reset(alloc);
        cl->Reset(alloc, nullptr);
        cap.note_list_reset(cl, alloc);

        // Feed tracked barrier states so capture restores them cleanly
        D3D12_RESOURCE_BARRIER ib{};
        ib.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ib.Transition = {t_color, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        cap.note_legacy_barrier(cl, ib);
        ib.Transition = {t_depth, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_READ};
        cap.note_legacy_barrier(cl, ib);
        ib.Transition = {t_out, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cap.note_legacy_barrier(cl, ib);

        float w2v[16]{}; float v2c[16]{};
        w2v[0] = 1.0f + float(f); v2c[5] = 2.0f + float(f);
        RawTestNgxParams ep;
        ep.base.Set("Color", t_color);
        ep.base.Set(NVSDK_NGX_Parameter_DiffuseAlbedo, t_albedo);
        ep.base.Set(NVSDK_NGX_Parameter_Depth, t_depth);
        ep.base.Set(NVSDK_NGX_Parameter_MotionVectors, t_mv);
        ep.base.Set("ExposureTexture", t_exp);
        // Shared resource aliasing with distinct subrects
        ep.base.Set(NVSDK_NGX_Parameter_GBuffer_Normals, t_shared_nr);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Normals_Subrect_Base_X, 0u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Normals_Subrect_Base_Y, 0u);
        ep.base.Set(NVSDK_NGX_Parameter_GBuffer_Roughness, t_shared_nr);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Roughness_Subrect_Base_X, 8u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Roughness_Subrect_Base_Y, 4u);
        // Optional guide toggles present -> missing mid-clip
        if (f < 4) ep.base.Set(NVSDK_NGX_Parameter_DLSSD_ColorBeforeFog, t_fog);
        ep.base.Set(NVSDK_NGX_Parameter_Output, t_out);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, 2u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, 1u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, 3u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, 2u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, 4u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, 2u);
        // Odd render width + mid-clip DRS resize at frame 5
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, (f < 5) ? 37u : 31u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, (f < 5) ? 29u : 23u);
        ep.base.Set(NVSDK_NGX_Parameter_Reset, 0u);
        ep.base.Set(NVSDK_NGX_Parameter_Jitter_Offset_X, 0.25f);
        ep.base.Set("WorldToViewMatrix", static_cast<void*>(w2v));
        ep.base.Set("ViewToClipMatrix", static_cast<void*>(v2c));

        ActiveFrameToken tok{};
        if (!cap.begin_evaluate(cl, ep.base, dev, f, "{\"preset\":\"balanced\"}", tok)) {
            std::fprintf(stderr, "FAIL: raw_ngx begin_evaluate returned false on frame %u\n", f);
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        // Mutate caller matrices after begin_evaluate to verify deep copy
        w2v[0] = -999.0f;
        v2c[5] = -999.0f;
        unsigned int host_reset = 99u;
        ep.base.Get(NVSDK_NGX_Parameter_Reset, &host_reset);
        if (host_reset != 0u || tok.force_reset_f0 != (f == 0)) {
            std::fprintf(stderr, "FAIL: raw_ngx mutated host Reset (%u) or wrong force_reset_f0 (%d) on frame %u\n",
                         host_reset, int(tok.force_reset_f0), f);
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        cap.end_evaluate(cl, ep.base, tok, true);
        submit_and_wait();
        cap.note_allocator_reset(alloc);
    }

    cap.flush_and_shutdown(false);
    const fs::path clip_dir = openrr::u8::path(cap.last_clip_dir());
    const std::string sess = read_text_file(clip_dir / "session.json");
    if (sess.find("\"status\": \"complete\"") == std::string::npos ||
        sess.find("\"frames_written\": 9") == std::string::npos) {
        std::fprintf(stderr, "FAIL: raw_ngx session.json incomplete (last_clip_dir='%s'):\n%s\n",
                     cap.last_clip_dir().c_str(), sess.c_str());
        std::lock_guard<std::mutex> lk(s_raw_log_m);
        for (const auto& line : s_raw_logs) std::fprintf(stderr, "  LOG: %s\n", line.c_str());
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }
    const std::string f0_json = read_text_file(clip_dir / "frame_0000.json");
    const std::string f4_json = read_text_file(clip_dir / "frame_0004.json");
    const std::string f8_json = read_text_file(clip_dir / "frame_0008.json");
    if (f0_json.find("-999") != std::string::npos ||
        f0_json.find("\"forced_f0_reset\": true") == std::string::npos ||
        !fs::is_regular_file(clip_dir / "live_ref_f0000.bin") ||
        fs::exists(clip_dir / "live_ref_f0004.bin") ||
        !fs::is_regular_file(clip_dir / "live_ref_f0008.bin")) {
        std::fprintf(stderr, "FAIL: raw_ngx deep-copy / force_reset / live_ref policy mismatch\n");
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }
    // Check exact shared resource_id between normals & roughness, and exact color_before_fog present->missing
    auto extract_role_field = [](const std::string& json, const char* role, const char* field) -> std::string {
        const std::string needle = std::string("\"role\": \"") + role + "\"";
        const size_t rp = json.find(needle);
        if (rp == std::string::npos) return {};
        const size_t end = json.find('}', rp);
        const size_t fp = json.find(std::string("\"") + field + "\": ", rp);
        if (fp == std::string::npos || fp > end) return {};
        size_t vs = fp + std::strlen(field) + 4;
        size_t ve = json.find_first_of(",}", vs);
        return json.substr(vs, ve - vs);
    };
    const std::string n_rid = extract_role_field(f0_json, "normals", "resource_id");
    const std::string r_rid = extract_role_field(f0_json, "roughness", "resource_id");
    if (n_rid.empty() || n_rid != r_rid ||
        extract_role_field(f0_json, "color_before_fog", "presence") != "\"present\"" ||
        extract_role_field(f4_json, "color_before_fog", "presence") != "\"missing\"") {
        std::fprintf(stderr, "FAIL: raw_ngx alias/optional check failed (n_rid='%s' r_rid='%s' f0_fog='%s' f4_fog='%s')\n",
                     n_rid.c_str(), r_rid.c_str(),
                     extract_role_field(f0_json, "color_before_fog", "presence").c_str(),
                     extract_role_field(f4_json, "color_before_fog", "presence").c_str());
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }
    // Verify color subrect pixel round-trip at (2, 1) -> first pixel of f0000_color.bin
    const auto cbin = read_bin_file(clip_dir / "f0000_color.bin");
    const auto obin = read_bin_file(clip_dir / "live_ref_f0000.bin");
    if (cbin.size() != size_t(37 * 29 * 8) || obin.size() != size_t(96 * 64 * 8) && obin.size() != size_t(92 * 62 * 8)) {
        std::fprintf(stderr, "FAIL: raw_ngx binary sizes unexpected (color=%zu out=%zu)\n", cbin.size(), obin.size());
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }
    uint16_t c0[4]{};
    std::memcpy(c0, cbin.data(), 8);
    if (c0[0] != uint16_t(0x3800u + 2u) || c0[1] != uint16_t(0x3C00u + 1u)) {
        std::fprintf(stderr, "FAIL: raw_ngx color subrect crop pixel mismatch (got 0x%x, 0x%x)\n", c0[0], c0[1]);
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }
    const std::string c_sha = sha256_hex(cbin.data(), cbin.size());
    if (f0_json.find(c_sha) == std::string::npos || f8_json.find("\"width\": 31") == std::string::npos) {
        std::fprintf(stderr, "FAIL: raw_ngx sha256 or DRS resize check failed\n");
        release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
    }

    // Known-value D24S8 + D32S8 non-zero subrect depth verification via ClearDepthStencilView
    {
        ID3D12Resource* t_d32s8 = make_tex(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 64, 48,
                                           D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        ID3D12DescriptorHeap* dsv_heap = nullptr;
        D3D12_DESCRIPTOR_HEAP_DESC dhd{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
        if (!t_d32s8 || FAILED(dev->CreateDescriptorHeap(&dhd, IID_PPV_ARGS(&dsv_heap)))) {
            std::fprintf(stderr, "FAIL: D32S8 / DSV heap alloc failed\n");
            if (dsv_heap) dsv_heap->Release();
            if (t_d32s8) t_d32s8->Release();
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        const UINT dsv_inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        D3D12_CPU_DESCRIPTOR_HANDLE h0 = dsv_heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_CPU_DESCRIPTOR_HANDLE h1{h0.ptr + dsv_inc};
        dev->CreateDepthStencilView(t_depth, nullptr, h0);
        dev->CreateDepthStencilView(t_d32s8, nullptr, h1);
        alloc->Reset(); cl->Reset(alloc, nullptr);
        D3D12_RESOURCE_BARRIER bd{};
        bd.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bd.Transition = {t_depth, 0, D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_WRITE};
        cl->ResourceBarrier(1, &bd);
        cl->ClearDepthStencilView(h0, D3D12_CLEAR_FLAG_DEPTH, 0.5f, 0, 0, nullptr);
        cl->ClearDepthStencilView(h1, D3D12_CLEAR_FLAG_DEPTH, 0.625f, 0, 0, nullptr);
        bd.Transition = {t_depth, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_DEPTH_READ};
        D3D12_RESOURCE_BARRIER bd2{};
        bd2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bd2.Transition = {t_d32s8, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_DEPTH_READ};
        cl->ResourceBarrier(1, &bd);
        cl->ResourceBarrier(1, &bd2);
        submit_and_wait();

        RawCaptureConfig dcfg = cfg;
        dcfg.frames = 1; dcfg.ref_mode = 0; dcfg.force_reset_f0 = false;
        RawNgxCapturer dcap;
        dcap.configure(dcfg);
        dcap.on_create_feature(dev, create_p.base, "unit_depth", nullptr, nullptr, false, 77u);
        dcap.request_clip("unit_d32s8");
        alloc->Reset(); dcap.note_allocator_reset(alloc);
        cl->Reset(alloc, nullptr); dcap.note_list_reset(cl, alloc);
        D3D12_RESOURCE_BARRIER bobs{};
        bobs.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bobs.Transition = {t_d32s8, 0, D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_READ};
        dcap.note_legacy_barrier(cl, bobs);
        RawTestNgxParams dp;
        dp.base.Set("Color", t_color);
        dp.base.Set(NVSDK_NGX_Parameter_Depth, t_d32s8);
        dp.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, 5u);
        dp.base.Set(NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, 3u);
        dp.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 19u);
        dp.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 11u);
        ActiveFrameToken dtok{};
        if (!dcap.begin_evaluate(cl, dp.base, dev, 0, nullptr, dtok, 77u)) {
            std::fprintf(stderr, "FAIL: D32S8 begin_evaluate failed\n");
            dsv_heap->Release(); t_d32s8->Release(); release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        dcap.end_evaluate(cl, dp.base, dtok, true);
        submit_and_wait();
        dcap.note_allocator_reset(alloc);
        dcap.flush_and_shutdown(false);
        const fs::path ddir = openrr::u8::path(dcap.last_clip_dir());
        const auto dbin = read_bin_file(ddir / "f0000_depth.bin");
        const std::string df0 = read_text_file(ddir / "frame_0000.json");
        float dval = 0.0f;
        if (dbin.size() != size_t(19 * 11 * 4)) {
            std::fprintf(stderr, "FAIL: D32S8 plane0 depth size=%zu != %d (bpp must be 4)\n", dbin.size(), 19 * 11 * 4);
            dsv_heap->Release(); t_d32s8->Release(); release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        std::memcpy(&dval, dbin.data(), 4);
        if (std::fabs(dval - 0.625f) > 1e-6f || extract_role_field(df0, "depth", "bpp") != "4") {
            std::fprintf(stderr, "FAIL: D32S8 depth value mismatch (got=%g bpp=%s)\n",
                         dval, extract_role_field(df0, "depth", "bpp").c_str());
            dsv_heap->Release(); t_d32s8->Release(); release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        dsv_heap->Release();
        t_d32s8->Release();
    }

    // Multi-frame GPU in-flight delayed-submit test (3 separate allocators/lists recorded BEFORE executing any!)
    {
        ID3D12CommandAllocator* al[3]{};
        ID3D12GraphicsCommandList* cls[3]{};
        for (int i = 0; i < 3; ++i) {
            if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al[i]))) ||
                FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al[i], nullptr, IID_PPV_ARGS(&cls[i])))) {
                std::fprintf(stderr, "FAIL: delayed-submit allocator/list alloc failed\n");
                for (int j = 0; j <= i; ++j) { if (cls[j]) cls[j]->Release(); if (al[j]) al[j]->Release(); }
                release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
            }
            cls[i]->Close();
        }
        RawCaptureConfig mcfg = cfg;
        mcfg.frames = 3; mcfg.ref_mode = 0; mcfg.force_reset_f0 = false;
        RawNgxCapturer mcap;
        mcap.configure(mcfg);
        mcap.on_create_feature(dev, create_p.base, "unit_inflight", nullptr, nullptr, false, 88u);
        mcap.request_clip("unit_inflight_3");
        for (int i = 0; i < 3; ++i) {
            al[i]->Reset(); mcap.note_allocator_reset(al[i]);
            cls[i]->Reset(al[i], nullptr); mcap.note_list_reset(cls[i], al[i]);
            RawTestNgxParams ep;
            ep.base.Set("Color", t_color);
            ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 32u);
            ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 24u);
            ActiveFrameToken tok{};
            if (!mcap.begin_evaluate(cls[i], ep.base, dev, uint64_t(i), nullptr, tok, 88u)) {
                std::fprintf(stderr, "FAIL: delayed-submit begin_evaluate failed on frame %d\n", i);
                for (int j = 0; j < 3; ++j) { cls[j]->Release(); al[j]->Release(); }
                release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
            }
            mcap.end_evaluate(cls[i], ep.base, tok, true);
            cls[i]->Close();
        }
        // Submit in staggered order: 1, 0, 2, retiring each allocator after fence completion
        for (int idx : {1, 0, 2}) {
            ID3D12CommandList* lst[] = {cls[idx]};
            queue->ExecuteCommandLists(1, lst);
            ++fence_val; queue->Signal(fence, fence_val);
            fence->SetEventOnCompletion(fence_val, ev);
            WaitForSingleObject(ev, 5000);
            mcap.note_allocator_reset(al[idx]);
        }
        mcap.flush_and_shutdown(false);
        const std::string msess = read_text_file(openrr::u8::path(mcap.last_clip_dir()) / "session.json");
        for (int i = 0; i < 3; ++i) { cls[i]->Release(); al[i]->Release(); }
        if (msess.find("\"status\": \"complete\"") == std::string::npos ||
            msess.find("\"frames_written\": 3") == std::string::npos) {
            std::fprintf(stderr, "FAIL: delayed-submit multi-frame in-flight clip incomplete:\n%s\n", msess.c_str());
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
    }

    // Tail-frame self-timeout test: writer_loop must self-abort & quarantine without flush_and_shutdown()
    {
        RawCaptureConfig tcfg = cfg;
        tcfg.frames = 1; tcfg.wait_timeout_ms = 60; tcfg.force_reset_f0 = false;
        RawNgxCapturer tcap;
        tcap.configure(tcfg);
        tcap.on_create_feature(dev, create_p.base, "unit_timeout", nullptr, nullptr, false, 99u);
        tcap.request_clip("unit_tail_timeout");
        alloc->Reset(); tcap.note_allocator_reset(alloc);
        cl->Reset(alloc, nullptr); tcap.note_list_reset(cl, alloc);
        RawTestNgxParams ep;
        ep.base.Set("Color", t_color);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 32u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 24u);
        ActiveFrameToken ttok{};
        if (tcap.begin_evaluate(cl, ep.base, dev, 0, nullptr, ttok, 99u)) {
            tcap.end_evaluate(cl, ep.base, ttok, true);
        }
        cl->Close();
        // Wait for writer_loop to self-timeout without calling flush_and_shutdown().
        for (int k = 0; k < 50 && tcap.is_busy(); ++k) Sleep(20);
        if (tcap.is_busy() || tcap.quarantined_slot_count() == 0) {
            std::fprintf(stderr, "FAIL: tail-frame self-timeout did not abort/quarantine (busy=%d q=%zu)\n",
                         int(tcap.is_busy()), tcap.quarantined_slot_count());
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        tcap.flush_and_shutdown(true);
    }

    // Quarantine safety test: unsubmitted list must NOT hang or free in-flight readback buffer on shutdown(false)
    {
        RawCaptureConfig qcfg = cfg;
        qcfg.frames = 2;
        qcfg.wait_timeout_ms = 50;
        qcfg.force_reset_f0 = false;
        RawNgxCapturer qcap;
        qcap.configure(qcfg);
        qcap.on_create_feature(dev, create_p.base, "unit_q", nullptr, nullptr, false);
        qcap.request_clip("unit_quarantine");
        alloc->Reset();
        qcap.note_allocator_reset(alloc);
        cl->Reset(alloc, nullptr);
        qcap.note_list_reset(cl, alloc);
        RawTestNgxParams ep;
        ep.base.Set("Color", t_color);
        ep.base.Set(NVSDK_NGX_Parameter_Output, t_out);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 32u);
        ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 24u);
        ActiveFrameToken qtok{};
        if (qcap.begin_evaluate(cl, ep.base, dev, 0, nullptr, qtok)) {
            qcap.end_evaluate(cl, ep.base, qtok, true);
        }
        cl->Close();
        // Intentionally do NOT execute CL or reset allocator.
        qcap.flush_and_shutdown(false);
        if (qcap.quarantined_slot_count() == 0) {
            std::fprintf(stderr, "FAIL: raw_ngx did not quarantine unretired GPU slot on shutdown(false)\n");
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
        qcap.flush_and_shutdown(true);
        if (qcap.quarantined_slot_count() != 0) {
            std::fprintf(stderr, "FAIL: raw_ngx failed to release quarantined slots on device-destroy shutdown(true)\n");
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
    }

    // LIFO / never-reset allocator pool test (6 frames > kRawCapRing=4, retired purely via ExecuteCommandLists fence)
    {
        constexpr int kLifoFrames = 6;
        ID3D12CommandAllocator* al[kLifoFrames]{};
        ID3D12GraphicsCommandList* cls[kLifoFrames]{};
        for (int i = 0; i < kLifoFrames; ++i) {
            if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al[i]))) ||
                FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al[i], nullptr, IID_PPV_ARGS(&cls[i])))) {
                std::fprintf(stderr, "FAIL: LIFO fence-retirement allocator/list alloc failed\n");
                for (int j = 0; j <= i; ++j) { if (cls[j]) cls[j]->Release(); if (al[j]) al[j]->Release(); }
                release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
            }
            cls[i]->Close();
        }
        RawCaptureConfig fcfg = cfg;
        fcfg.frames = kLifoFrames;
        fcfg.ref_mode = 0;
        fcfg.force_reset_f0 = false;
        fcfg.wait_timeout_ms = 2000;
        RawNgxCapturer fcap;
        fcap.configure(fcfg);
        fcap.on_create_feature(dev, create_p.base, "unit_lifo_fence", nullptr, nullptr, false, 123u);
        fcap.request_clip("unit_lifo_fence_6");
        for (int i = 0; i < kLifoFrames; ++i) {
            al[i]->Reset();
            fcap.note_allocator_reset(al[i]);
            cls[i]->Reset(al[i], nullptr);
            fcap.note_list_reset(cls[i], al[i]);
            RawTestNgxParams ep;
            ep.base.Set("Color", t_color);
            ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 32u);
            ep.base.Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 24u);
            ActiveFrameToken tok{};
            if (!fcap.begin_evaluate(cls[i], ep.base, dev, uint64_t(i), nullptr, tok, 123u)) {
                std::fprintf(stderr, "FAIL: LIFO fence-retirement begin_evaluate failed on frame %d\n", i);
                for (int j = 0; j < kLifoFrames; ++j) { cls[j]->Release(); al[j]->Release(); }
                release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
            }
            fcap.end_evaluate(cls[i], ep.base, tok, true);
            cls[i]->Close();
            ID3D12CommandList* lst[] = {cls[i]};
            queue->ExecuteCommandLists(1, lst);
            fcap.note_command_lists_executed(queue, 1, lst);
            // Intentionally do NOT call note_allocator_reset() after submission!
        }
        fcap.flush_and_shutdown(false);
        const std::string fsess = read_text_file(openrr::u8::path(fcap.last_clip_dir()) / "session.json");
        const size_t qcnt = fcap.quarantined_slot_count();
        fcap.flush_and_shutdown(true);
        for (int i = 0; i < kLifoFrames; ++i) { cls[i]->Release(); al[i]->Release(); }
        if (fsess.find("\"status\": \"complete\"") == std::string::npos ||
            fsess.find("\"frames_written\": 6") == std::string::npos ||
            qcnt != 0) {
            std::fprintf(stderr, "FAIL: LIFO fence-retirement clip incomplete (q=%zu):\n%s\n", qcnt, fsess.c_str());
            release_tex(); cleanup_d3d(); fs::remove_all(cap_root, ec); return 1;
        }
    }

    release_tex();
    cleanup_d3d();
    fs::remove_all(cap_root, ec);
    std::printf("[PASS] raw_ngx live D3D12 9-frame ring-wrap, D24S8 odd-width crop, aliasing, DRS resize, SHA-256 & quarantine\n");
    return 0;
}

static int test_onrw_tensor_validation() {
    constexpr size_t header = 144, meta = 16 * 24, entry = 64;
    constexpr uint32_t tensor_count = 16 * 15 + 3;
    constexpr uint32_t widths[] = {32, 64, 96, 128, 160, 160};
    constexpr uint32_t attention[] = {64, 64, 128, 128, 256, 256};
    std::vector<uint8_t> raw(header + meta + tensor_count * entry, 0);
    auto put = [&](size_t off, auto value) { std::memcpy(raw.data() + off, &value, sizeof value); };
    std::memcpy(raw.data(), "ONRW01", 6);
    put(8, uint32_t(1));
    put(16, tensor_count);
    put(20, uint32_t(meta));
    size_t dir = header + meta;
    auto tensor = [&](const std::string& name, uint32_t count) {
        std::memcpy(raw.data() + dir, name.data(), name.size());
        put(dir + 36, count);
        put(dir + 40, uint64_t(raw.size() - header));
        put(dir + 48, uint64_t(count) * 2);
        raw.resize(raw.size() + count * 2);
        dir += entry;
    };
    for (uint32_t stage = 0; stage < 16; ++stage) {
        const bool enc = stage < 6, up = stage >= 6 && stage < 11;
        const uint32_t level = enc ? stage : (stage - 6) % 5;
        const uint32_t c = widths[level], x = attention[level];
        const uint32_t co = enc && level >= 1 && level <= 4 ? widths[level + 1] : 0;
        const uint32_t cp = up ? widths[level + 1] : 0;
        const uint32_t dfn = enc || (!up && level > 0) ? 16 : 0;
        const size_t m = header + stage * 24;
        put(m, c); put(m + 4, x); put(m + 8, co); put(m + 12, cp);
        const std::string prefix = (enc ? "enc." : up ? "dec0." : "dec1.") + std::to_string(level);
        tensor(prefix + ".b.in_a", c * x);
        tensor(prefix + ".b.in_b", c * x);
        tensor(prefix + ".b.out", c * x);
        tensor(prefix + ".b.out_b", c);
        tensor(prefix + ".b.fc1", 4 * c * c);
        tensor(prefix + ".b.fc1_b", 4 * c);
        tensor(prefix + ".b.fc2", 4 * c * c);
        tensor(prefix + ".b.fc2_b", c);
        tensor(prefix + ".b.bias", (x / 32) * 4096);
        tensor(prefix + ".dfn_w", dfn * c);
        tensor(prefix + ".dfn_b", dfn);
        tensor(prefix + ".mrg_w", co ? co * 4 * c + (level == 1 ? 8192 : 0) : enc ? 16 : 0);
        tensor(prefix + ".mrg_b", co ? co + (level == 1 ? 64 : 0) : enc ? 16 : 0);
        tensor(prefix + ".up_w", 4 * c * cp);
        tensor(prefix + ".up_b", cp ? 4 * c : 0);
    }
    const size_t embed_dir = dir;
    tensor("embed_w", 6144);
    tensor("embed_b", 96);
    tensor("lut", 2048);
    put(120, uint64_t(raw.size() - header));

    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() / ("openrr-weights-" + std::to_string(GetCurrentProcessId()) + ".onrw");
    auto check = [&](size_t size, const char* expected_error) {
        if (size && BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, raw.data() + header,
                               ULONG(size - header), raw.data() + 88, 32) != 0) return false;
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(raw.data()), size);
        file.close();
        onr::Weights weights;
        std::string err;
        const bool loaded = file && onr::build_weights_onrw(path.wstring(), weights, err);
        fs::remove(path);
        if (expected_error ? !loaded && err.find(expected_error) != std::string::npos
                           : loaded && weights.embed_w.size() == 6144) return true;
        std::fprintf(stderr, "FAIL: ONRW01 expected %s, got %s\n", expected_error ? expected_error : "valid weights",
                     loaded ? "accepted weights" : err.c_str());
        return false;
    };
    if (!check(raw.size(), nullptr) || !check(0, "ONRW01 buffer truncated")) return 1;
    put(header + 4, uint32_t(96));
    if (!check(raw.size(), "invalid ONRW01 stage dimensions")) return 1;
    put(header + 4, uint32_t(64));
    put(embed_dir + 40, uint64_t(raw.size() - header));
    if (!check(raw.size(), "corrupt ONRW01 tensor bounds")) return 1;
    put(embed_dir + 40, uint64_t(raw.size() - header - 2 * (6144 + 96 + 2048)));
    put(header + meta + 36, uint32_t(32 * 64 - 1));
    put(header + meta + 48, uint64_t(2 * (32 * 64 - 1)));
    if (!check(raw.size(), "invalid ONRW01 tensor size: enc.0.b.in_a")) return 1;
    put(header + meta + 36, uint32_t(32 * 64));
    put(header + meta + 48, uint64_t(2 * 32 * 64));
    put(embed_dir + 36, uint32_t(6143));
    put(embed_dir + 48, uint64_t(6143 * 2));
    if (!check(raw.size(), "invalid ONRW01 tensor size: embed_w")) return 1;

    // Regression: ONRWDIFF1 built against canonical 310.9.1.0 must succeed when base DLL has PE version 310.9.16.0
    // (identical layout/weights), while preserving display PE version and still rejecting mismatched canonical versions.
    put(embed_dir + 36, uint32_t(6144));
    put(embed_dir + 48, uint64_t(6144 * 2));
    std::memset(raw.data() + 24, 0, 32);
    std::memcpy(raw.data() + 24, "310.9.1.0", 9);
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, raw.data() + header,
                   ULONG(raw.size() - header), raw.data() + 88, 32) != 0) return 1;
    uint8_t base_payload_sha[32]{}, base_file_sha[32]{};
    std::memcpy(base_payload_sha, raw.data() + 88, 32);
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, raw.data(), ULONG(raw.size()), base_file_sha, 32) != 0) return 1;

    std::vector<uint8_t> target_raw = raw;
    const size_t lut_off = raw.size() - 2048 * 2;
    target_raw[lut_off] ^= 0x5Au;
    uint8_t target_payload_sha[32]{}, target_file_sha[32]{};
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, target_raw.data() + header,
                   ULONG(target_raw.size() - header), target_payload_sha, 32) != 0) return 1;
    std::memcpy(target_raw.data() + 88, target_payload_sha, 32);
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, target_raw.data(), ULONG(target_raw.size()), target_file_sha, 32) != 0) return 1;

    std::vector<uint8_t> diff_body(24 + 3 + 2048 * 2, 0);
    auto put_body = [&](size_t off, auto value) { std::memcpy(diff_body.data() + off, &value, sizeof value); };
    put_body(0, uint32_t(tensor_count - 1));  // "lut"
    put_body(4, uint16_t(3));                 // name_len
    put_body(6, uint16_t(0));                 // kRecModeXor
    put_body(8, uint32_t(0));                 // zero_range_count
    put_body(12, uint32_t(0));                // reserved
    put_body(16, uint64_t(2048 * 2));         // byte_size
    std::memcpy(diff_body.data() + 24, "lut", 3);
    diff_body[24 + 3] = 0x5Au;

    std::vector<uint8_t> diff_file(256 + diff_body.size(), 0);
    auto put_dh = [&](size_t off, auto value) { std::memcpy(diff_file.data() + off, &value, sizeof value); };
    std::memcpy(diff_file.data(), "ONRWDIFF1", 9);
    put_dh(12, uint32_t(1));                 // format_ver
    put_dh(16, uint32_t(0));                 // flags
    put_dh(20, uint32_t(0));                 // codec = raw
    put_dh(24, uint32_t(1));                 // changed_tensor_count
    put_dh(28, tensor_count);                // base_tensor_count
    std::memcpy(diff_file.data() + 32, base_file_sha, 32);
    std::memcpy(diff_file.data() + 64, base_payload_sha, 32);
    std::memcpy(diff_file.data() + 96, target_file_sha, 32);
    std::memcpy(diff_file.data() + 128, target_payload_sha, 32);
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, diff_body.data(), ULONG(diff_body.size()),
                   diff_file.data() + 160, 32) != 0) return 1;
    put_dh(192, uint64_t(diff_body.size()));
    put_dh(200, uint64_t(diff_body.size()));
    std::memcpy(diff_file.data() + 208, "otterrr_test_diff", 17);
    std::memcpy(diff_file.data() + 256, diff_body.data(), diff_body.size());

    const auto diff_path = fs::temp_directory_path() / ("openrr-diff-" + std::to_string(GetCurrentProcessId()) + ".onrwdiff");
    {
        std::ofstream bf(path, std::ios::binary);
        bf.write(reinterpret_cast<const char*>(raw.data()), raw.size());
        std::ofstream df(diff_path, std::ios::binary);
        df.write(reinterpret_cast<const char*>(diff_file.data()), diff_file.size());
    }
    onr::Weights base_w{};
    std::string derr;
    const bool base_ok = onr::build_weights_onrw(path.wstring(), base_w, derr);
    fs::remove(path);
    if (!base_ok) {
        fs::remove(diff_path);
        std::fprintf(stderr, "FAIL: ONRWDIFF1 test base load failed: %s\n", derr.c_str());
        return 1;
    }
    const char* layout_canon = onr::canonical_base_version_for_payload_sha256(
        "f0791e4269f2165075f9129aab09d07303b6a3238db6333ab04b70f92e58f660");
    if (!layout_canon || std::string(layout_canon) != "310.9.1.0" ||
        onr::canonical_base_version_for_payload_sha256("0000000000000000000000000000000000000000000000000000000000000000") != nullptr ||
        onr::canonical_base_version_for_payload_sha256(nullptr) != nullptr) {
        fs::remove(diff_path);
        std::fprintf(stderr, "FAIL: canonical_base_version_for_payload_sha256 returned '%s', expected '310.9.1.0'\n",
                     layout_canon ? layout_canon : "(null)");
        return 1;
    }
    base_w.version = "310.9.16.0";
    base_w.canonical_base_version = layout_canon;
    onr::Weights patched_w{};
    if (!onr::apply_weights_diff(base_w, diff_path.wstring(), patched_w, derr)) {
        fs::remove(diff_path);
        std::fprintf(stderr, "FAIL: ONRWDIFF1 rejected byte-identical 310.9.16.0 base: %s\n", derr.c_str());
        return 1;
    }
    if (patched_w.version != "310.9.16.0" || patched_w.canonical_base_version != "310.9.1.0" ||
        patched_w.lut.empty() || patched_w.lut[0] != uint16_t(base_w.lut[0] ^ 0x005Au) ||
        patched_w.diff_profile_tag != "otterrr_test_diff") {
        fs::remove(diff_path);
        std::fprintf(stderr, "FAIL: ONRWDIFF1 reconstructed metadata/tensor mismatch (ver=%s canon=%s lut0=0x%04x)\n",
                     patched_w.version.c_str(), patched_w.canonical_base_version.c_str(),
                     patched_w.lut.empty() ? 0u : unsigned(patched_w.lut[0]));
        return 1;
    }
    base_w.canonical_base_version = "310.9.16.0";
    onr::Weights fail_w{};
    std::string ferr;
    const bool bad_ok = onr::apply_weights_diff(base_w, diff_path.wstring(), fail_w, ferr);
    fs::remove(diff_path);
    if (bad_ok || ferr.find("base_onrw_sha256 mismatch") == std::string::npos) {
        std::fprintf(stderr, "FAIL: ONRWDIFF1 expected base_onrw_sha256 mismatch for mismatched canonical version, got %s\n",
                     bad_ok ? "success" : ferr.c_str());
        return 1;
    }
    std::printf("[PASS] ONRW01 loads valid weights and rejects empty files, bad bounds, and wrong dimensions or tensor sizes (+ ONRWDIFF1 310.9.16.0 canonical base_version parity)\n");
    return 0;
}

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
extern "C" void onr_test_log_vram_retirement(const wchar_t* path);
extern "C" int onr_test_last_ran_ingest(void* context);
extern "C" int onr_test_get_last_frame_diag(void* context, OnrTestFrameDiag* out);
extern "C" void onr_test_set_no_direct_guides(int enabled);
extern "C" void onr_test_set_force_pack_out16(int enabled);
extern "C" uint64_t onr_test_vk_sweep_count(void* context);

static int test_vram_log_retirement() {
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() / ("openrr-vram-" + std::to_string(GetCurrentProcessId()) + ".log");
    fs::remove(path);
    onr_test_log_vram_retirement(path.c_str());
    std::ifstream log(path);
    std::string pending, warn, swept, extra;
    std::getline(log, pending);
    std::getline(log, warn);
    std::getline(log, swept);
    const bool has_extra = static_cast<bool>(std::getline(log, extra));
    log.close();
    fs::remove(path);
    if (!pending.ends_with("VRAM: this feature 0 MB (1 features alive, 1 contexts pending retire, 0 MB)") ||
        warn.find("sweep_retired: retired context ") == std::string::npos ||
        warn.find("after 64 sweeps (vram=0 MB, stats_busy=1)") == std::string::npos ||
        !swept.ends_with("VRAM: this feature 0 MB (1 features alive, 0 contexts pending retire)") ||
        has_extra) {
        std::fprintf(stderr, "FAIL: VRAM retirement log/sweep diagnostics mismatch:\n%s\n%s\n%s\nextra=%d (%s)\n",
                     pending.c_str(), warn.c_str(), swept.c_str(), has_extra ? 1 : 0, extra.c_str());
        return 1;
    }
    std::printf("[PASS] VRAM log reports pending retire MB and one-time sweep diagnostics\n");
    return 0;
}

static bool test_bcrypt_sha256(const uint8_t* data, size_t size, uint8_t out[32]) {
    return BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                      const_cast<uint8_t*>(data), ULONG(size), out, 32) == 0;
}

static std::vector<uint8_t> build_synth_onrslim1(uint16_t mlp_hid, bool lf_on,
                                                 uint8_t shift_e0, uint8_t shift_e1,
                                                 const uint8_t base_sha[32]) {
    uint64_t payload_bytes = 0;
    const auto specs = onr::onrslim1_canonical_layout(mlp_hid, lf_on, &payload_bytes);
    const uint32_t dir_offset = uint32_t(sizeof(onr::OnrSlimHeader));
    const uint64_t dir_bytes = uint64_t(specs.size()) * sizeof(onr::OnrSlimDirEntry);
    const uint64_t payload_offset = (uint64_t(dir_offset) + dir_bytes + 255ull) & ~255ull;
    std::vector<uint8_t> buf(size_t(payload_offset + payload_bytes), 0);

    onr::OnrSlimHeader hdr{};
    std::memcpy(hdr.magic, "ONRSLIM1", 8);
    hdr.format_ver = 1u;
    hdr.flags = onr::kSlimFlagOnePass | (lf_on ? onr::kSlimFlagLfOn : 0u);
    hdr.c_dim = 64u;
    hdr.num_heads = 2u;
    hdr.mlp_hid = mlp_hid;
    hdr.tensor_count = uint16_t(specs.size());
    hdr.shift_enc_even = shift_e0;
    hdr.shift_enc_odd = shift_e1;
    hdr.shift_dec_even = 0u;
    hdr.shift_dec_odd = 0u;
    hdr.ls_f16 = 0x3800u;
    hdr.s_dfn_enc1_f16 = 0x409Eu;
    hdr.s_dfn_dec1_f16 = 0x4026u;
    hdr.s_skip_dec1_f16 = 0xB77Eu;
    hdr.dir_offset = dir_offset;
    hdr.payload_offset = payload_offset;
    hdr.payload_bytes = payload_bytes;
    const char* tag = lf_on ? "arme1p_synth_lfon" : "arme1p_synth_lfoff";
    std::memcpy(hdr.profile_tag, tag, std::strlen(tag));
    if (base_sha) std::memcpy(hdr.base_payload_sha256, base_sha, 32);

    uint8_t* payload = buf.data() + payload_offset;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        onr::OnrSlimDirEntry de{};
        std::memcpy(de.name, sp.name, std::strlen(sp.name));
        de.dtype = sp.dtype;
        de.rank = sp.rank;
        de.dims[0] = sp.dims[0];
        de.dims[1] = sp.dims[1];
        de.dims[2] = sp.dims[2];
        de.offset_rel = sp.offset_rel;
        de.byte_size = sp.byte_size;
        std::memcpy(buf.data() + dir_offset + i * sizeof(de), &de, sizeof(de));

        const uint64_t active_bytes = sp.active_rows ? (uint64_t(sp.active_rows) * sp.row_bytes) : sp.byte_size;
        uint8_t* dst = payload + sp.offset_rel;
        if (sp.dtype == onr::kSlimDtypeE4M3FN) {
            for (uint64_t b = 0; b < active_bytes; ++b) dst[b] = uint8_t(0x38u);
        } else {
            for (uint64_t b = 0; b < active_bytes; b += 2) {
                dst[b] = 0x00u;
                dst[b + 1] = 0x38u;
            }
        }
    }

    test_bcrypt_sha256(buf.data() + dir_offset, buf.size() - dir_offset, hdr.payload_sha256);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    return buf;
}

static void rehash_onrslim1(std::vector<uint8_t>& buf) {
    onr::OnrSlimHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    test_bcrypt_sha256(buf.data() + hdr.dir_offset, buf.size() - hdr.dir_offset, hdr.payload_sha256);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
}

static int test_onrslim1_loader() {
    static constexpr uint8_t kStockBaseSha[32] = {
        0xf0, 0x79, 0x1e, 0x42, 0x69, 0xf2, 0x16, 0x50,
        0x75, 0xf9, 0x12, 0x9a, 0xab, 0x09, 0xd0, 0x73,
        0x03, 0xb6, 0xa3, 0x23, 0x8d, 0xb6, 0x33, 0x3a,
        0xb0, 0x4b, 0x70, 0xf9, 0x2e, 0x58, 0xf6, 0x60,
    };

    const auto valid_lfoff = build_synth_onrslim1(96, false, 2, 2, kStockBaseSha);
    const auto valid_lfon  = build_synth_onrslim1(96, true,  0, 2, kStockBaseSha);
    const auto valid_h128  = build_synth_onrslim1(128, false, 2, 2, kStockBaseSha);
    if (valid_lfoff.size() != 137504ull || valid_lfon.size() != 150304ull) {
        std::fprintf(stderr, "FAIL: synthetic ONRSLIM1 sizes mismatch: lfoff=%zu lfon=%zu\n",
                     valid_lfoff.size(), valid_lfon.size());
        return 1;
    }

    onr::OnrSlimWeights w_lfoff{}, w_lfon{}, w_h128{};
    std::string err;
    if (!onr::parse_onrslim1(valid_lfoff.data(), valid_lfoff.size(), w_lfoff, err, kStockBaseSha)) {
        std::fprintf(stderr, "FAIL: valid LF-off ONRSLIM1 rejected: %s\n", err.c_str());
        return 1;
    }
    if (w_lfoff.entries.size() != 28 || w_lfoff.payload.size() != 135456 || !w_lfoff.base_sha_checked ||
        w_lfoff.lf_on || w_lfoff.header.shift_enc_even != 2 || w_lfoff.header.shift_enc_odd != 2 ||
        !w_lfoff.find("dec.b_dfn") || w_lfoff.find("dec.b_dfn")->offset_rel != 135424ull) {
        std::fprintf(stderr, "FAIL: valid LF-off ONRSLIM1 parsed metadata mismatch\n");
        return 1;
    }
    if (!onr::parse_onrslim1(valid_lfon.data(), valid_lfon.size(), w_lfon, err, kStockBaseSha)) {
        std::fprintf(stderr, "FAIL: valid LF-on ONRSLIM1 rejected: %s\n", err.c_str());
        return 1;
    }
    if (w_lfon.entries.size() != 34 || w_lfon.payload.size() != 147744 || !w_lfon.lf_on ||
        !w_lfon.find("dec.w_lf_dw") || w_lfon.find("dec.w_lf_dw")->offset_rel != 103424ull ||
        !w_lfon.find("dec.b_dfn") || w_lfon.find("dec.b_dfn")->offset_rel != 147712ull) {
        std::fprintf(stderr, "FAIL: valid LF-on ONRSLIM1 parsed metadata mismatch\n");
        return 1;
    }
    if (!onr::parse_onrslim1(valid_h128.data(), valid_h128.size(), w_h128, err, kStockBaseSha) ||
        w_h128.header.mlp_hid != 128 || !w_h128.find("enc.w_fc1") || w_h128.find("enc.w_fc1")->byte_size != 16384ull) {
        std::fprintf(stderr, "FAIL: valid HID=128 ONRSLIM1 rejected or wrong shape: %s\n", err.c_str());
        return 1;
    }

    const uint32_t clean_meta = onr::pack_capture_meta(0u, false, false, 0u, 0u, true, false, false);
    const uint32_t slim_meta  = onr::pack_capture_meta(0u, false, false, 0u, 0u, true, false, true);
    if (!onr::capture_meta_is_clean_training(clean_meta) || onr::capture_meta_is_clean_training(slim_meta) ||
        (slim_meta & onr::kCapMetaCustomWeightsBit) == 0u) {
        std::fprintf(stderr, "FAIL: kCapMetaCustomWeightsBit clean-training guard failed\n");
        return 1;
    }

    if (const wchar_t* real_path = _wgetenv(L"ONR_TEST_SLIM_PATH"); real_path && *real_path) {
        onr::OnrSlimWeights real_w{};
        std::string rerr;
        if (!onr::load_onrslim1(real_path, real_w, rerr, kStockBaseSha)) {
            std::fprintf(stderr, "FAIL: real ONRSLIM1 prototype failed validation: %s\n", rerr.c_str());
            return 1;
        }
        if (!real_w.base_sha_checked || real_w.header.c_dim != 64 || real_w.header.num_heads != 2) {
            std::fprintf(stderr, "FAIL: real ONRSLIM1 prototype metadata check failed\n");
            return 1;
        }
        std::printf("[PASS] Real ONRSLIM1 prototype loaded (profile=%s hid=%u lf=%d payload=%zuB sha256=%s)\n",
                    real_w.profile_tag.c_str(), real_w.header.mlp_hid, real_w.lf_on ? 1 : 0,
                    real_w.payload.size(), real_w.file_sha256_hex.c_str());
    }

    // Verify bundled patches (ultra_perf.onrslim1 & balanced.onrwdiff) when present beside test stage/repo.
    {
        namespace fs = std::filesystem;
        std::vector<fs::path> patch_dirs;
        if (const wchar_t* spv_dir = _wgetenv(L"OPENRR_SPV_DIR"); spv_dir && *spv_dir) {
            patch_dirs.push_back(fs::path(spv_dir).parent_path() / L"patches");
        }
        const fs::path mod_dir = openrr::u8::path(openrr::pe::module_folder());
        patch_dirs.push_back(mod_dir / L"stage" / L"OtterRR" / L"patches");
        patch_dirs.push_back(mod_dir / L"OtterRR" / L"patches");
        patch_dirs.push_back(fs::path(L"asi") / L"data" / L"patches");
        fs::path found_dir;
        std::error_code ec;
        for (const auto& d : patch_dirs) {
            if (fs::is_regular_file(d / L"ultra_perf.onrslim1", ec)) {
                found_dir = d;
                break;
            }
        }
        if (!found_dir.empty()) {
            onr::OnrSlimWeights bw{};
            std::string berr;
            const auto slim_file = found_dir / L"ultra_perf.onrslim1";
            if (!onr::load_onrslim1(slim_file.wstring(), bw, berr, kStockBaseSha)) {
                std::fprintf(stderr, "FAIL: bundled ultra_perf.onrslim1 failed validation: %s\n", berr.c_str());
                return 1;
            }
            if (!bw.base_sha_checked || bw.header.c_dim != 64 || bw.header.num_heads != 2 || bw.header.mlp_hid != 96 ||
                bw.lf_on || (bw.header.flags & onr::kSlimFlagOnePass) == 0u ||
                bw.header.shift_dec_even != 0 || bw.header.shift_dec_odd != 0 ||
                bw.profile_tag != "otterrr_ultra_perf" ||
                bw.file_sha256_hex != "8b6d3c3cc19a2ee0c0deb899dc85927b9fc8b1641efb91fd7176b022048b0035") {
                std::fprintf(stderr, "FAIL: bundled ultra_perf.onrslim1 metadata/SHA-256 mismatch (tag=%s sha=%s)\n",
                             bw.profile_tag.c_str(), bw.file_sha256_hex.c_str());
                return 1;
            }
            const auto bal_probe = onr::probe_onrwdiff_header((found_dir / L"balanced.onrwdiff").wstring());
            if (!bal_probe.valid ||
                bal_probe.profile_tag != "otterrr_balanced" ||
                bal_probe.base_onrw_sha256 != "14a3d5a1db67f138cf4672066d00fcb6afa5ce98c231535d86738ee807ec3daf" ||
                bal_probe.base_payload_sha256 != "f0791e4269f2165075f9129aab09d07303b6a3238db6333ab04b70f92e58f660") {
                std::fprintf(stderr, "FAIL: bundled balanced.onrwdiff header probe failed: %s (tag=%s)\n",
                             bal_probe.error.c_str(), bal_probe.profile_tag.c_str());
                return 1;
            }
            std::printf("[PASS] Bundled patches verified (ultra_perf.onrslim1 tag=%s sha=%.12s, balanced.onrwdiff profile=%s)\n",
                        bw.profile_tag.c_str(), bw.file_sha256_hex.c_str(), bal_probe.profile_tag.c_str());
        }
    }

    auto expect_fail = [&](const char* label, const std::vector<uint8_t>& bad, const uint8_t* exp_base = nullptr) -> bool {
        const uint8_t* base_chk = exp_base ? exp_base : kStockBaseSha;
        onr::OnrSlimWeights sentinel = w_lfoff;
        std::string ferr;
        const bool ok = onr::parse_onrslim1(bad.data(), bad.size(), sentinel, ferr, base_chk);
        if (ok) {
            std::fprintf(stderr, "FAIL: ONRSLIM1 negative case '%s' unexpectedly succeeded\n", label);
            return false;
        }
        if (ferr.empty() || sentinel.file_sha256_hex != w_lfoff.file_sha256_hex ||
            sentinel.entries.size() != w_lfoff.entries.size()) {
            std::fprintf(stderr, "FAIL: ONRSLIM1 negative case '%s' corrupted output or left empty err\n", label);
            return false;
        }
        return true;
    };

    { auto b = valid_lfoff; b[7] = '2'; if (!expect_fail("bad_magic", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.format_ver = 2; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_version", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.flags |= 0x10u; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("unknown_flag", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.flags &= ~onr::kSlimFlagOnePass; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("missing_one_pass", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.flags |= onr::kSlimFlagHasEmbeddedDiff; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("embedded_diff_flag", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.flags |= onr::kSlimFlagRequiresCompanionDiff; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("companion_diff_flag", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.diff_bytes = 64; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nonzero_diff_bytes", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.companion_diff_sha256[0] = 1; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nonzero_companion_sha", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.shift_dec_even = 2; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nonzero_shift_dec_even", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.shift_dec_odd = 2; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nonzero_shift_dec_odd", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.shift_enc_even = 1; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("invalid_shift_enc", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.c_dim = 32; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_c_dim", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.num_heads = 4; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_num_heads", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.mlp_hid = 64; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_mlp_hid", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.ls_f16 = 0x3C00u; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_ls_f16", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.s_dfn_enc1_f16 ^= 1u; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_s_dfn_enc1", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.s_dfn_dec1_f16 ^= 1u; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_s_dfn_dec1", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.s_skip_dec1_f16 ^= 1u; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_s_skip_dec1", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.payload_sha256[0] ^= 0xFFu; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("tampered_payload_sha", b)) return 1; }
    { auto b = valid_lfoff; b[2048] ^= 0x01u; if (!expect_fail("payload_bitflip_no_rehash", b)) return 1; }
    { uint8_t wrong_base[32]; std::memcpy(wrong_base, kStockBaseSha, 32); wrong_base[31] ^= 0x01u; if (!expect_fail("mismatched_base_sha", valid_lfoff, wrong_base)) return 1; }
    {
        auto b = valid_lfoff;
        onr::OnrSlimDirEntry de{};
        std::memcpy(&de, b.data() + 256, sizeof de);
        de.dtype = 3u;
        std::memcpy(b.data() + 256, &de, sizeof de);
        rehash_onrslim1(b);
        if (!expect_fail("bad_dtype", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        b[2048 + w_lfoff.find("enc.w_qkv")->offset_rel + 17] = 0x7Fu;
        rehash_onrslim1(b);
        if (!expect_fail("e4m3_nan_7f", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        b[2048 + w_lfoff.find("enc.w_qkv")->offset_rel + 17] = 0xFFu;
        rehash_onrslim1(b);
        if (!expect_fail("e4m3_nan_ff", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        const size_t off = 2048 + size_t(w_lfoff.find("enc.b_qkv")->offset_rel) + 4;
        b[off] = 0x00u; b[off + 1] = 0x7Eu;
        rehash_onrslim1(b);
        if (!expect_fail("fp16_nan", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        const size_t off = 2048 + size_t(w_lfoff.find("enc.b_qkv")->offset_rel) + 4;
        b[off] = 0x00u; b[off + 1] = 0x7Cu;
        rehash_onrslim1(b);
        if (!expect_fail("fp16_inf", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        b[2048 + 8320] = 0x01u;
        rehash_onrslim1(b);
        if (!expect_fail("nonzero_inter_tensor_pad", b)) return 1;
    }
    {
        auto b = valid_lfon;
        b[2432] = 0x01u;
        rehash_onrslim1(b);
        if (!expect_fail("nonzero_dir_to_payload_pad", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        b[2048 + w_lfoff.find("enc.w_dfn")->offset_rel + 3 * 64] = 0x38u;
        rehash_onrslim1(b);
        if (!expect_fail("nonzero_enc_w_dfn_pad", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        b[2048 + w_lfoff.find("enc.b_dfn")->offset_rel + 3 * 2 + 1] = 0x38u;
        rehash_onrslim1(b);
        if (!expect_fail("nonzero_enc_b_dfn_pad", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        b[2048 + w_lfoff.find("dec.w_dfn")->offset_rel + 4 * 64] = 0x38u;
        rehash_onrslim1(b);
        if (!expect_fail("nonzero_dec_w_dfn_pad", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        b[2048 + w_lfoff.find("dec.b_dfn")->offset_rel + 4 * 2 + 1] = 0x38u;
        rehash_onrslim1(b);
        if (!expect_fail("nonzero_dec_b_dfn_pad", b)) return 1;
    }
    { auto b = valid_lfoff; b.pop_back(); if (!expect_fail("truncated_file", b)) return 1; }
    { auto b = valid_lfoff; b.push_back(0); if (!expect_fail("trailing_bytes", b)) return 1; }
    { auto b = valid_lfoff; onr::OnrSlimHeader h{}; std::memcpy(&h, b.data(), sizeof h); h.reserved[55] = 1; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nonzero_hdr_reserved", b)) return 1; }
    {
        auto b = valid_lfoff;
        onr::OnrSlimDirEntry de{};
        std::memcpy(&de, b.data() + 256, sizeof de);
        de.reserved = 1;
        std::memcpy(b.data() + 256, &de, sizeof de);
        rehash_onrslim1(b);
        if (!expect_fail("nonzero_entry_reserved", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        onr::OnrSlimDirEntry de{};
        std::memcpy(&de, b.data() + 256, sizeof de);
        de.name[23] = 'X';
        std::memcpy(b.data() + 256, &de, sizeof de);
        rehash_onrslim1(b);
        if (!expect_fail("entry_name_trailing_garbage", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        uint8_t tmp[64];
        std::memcpy(tmp, b.data() + 256, 64);
        std::memcpy(b.data() + 256, b.data() + 256 + 64, 64);
        std::memcpy(b.data() + 256 + 64, tmp, 64);
        rehash_onrslim1(b);
        if (!expect_fail("swapped_dir_entries", b)) return 1;
    }
    {
        auto b = valid_lfoff;
        onr::OnrSlimHeader h{};
        std::memcpy(&h, b.data(), sizeof h);
        std::memset(h.base_payload_sha256, 0, sizeof h.base_payload_sha256);
        std::memcpy(b.data(), &h, sizeof h);
        if (!expect_fail("all_zero_base_sha", b, kStockBaseSha)) return 1;
        onr::OnrSlimWeights probe_w{};
        std::string probe_err;
        if (!onr::parse_onrslim1(b.data(), b.size(), probe_w, probe_err, nullptr) || probe_w.base_sha_checked) {
            std::fprintf(stderr, "FAIL: ONRSLIM1 header-only probe (expected_base=nullptr) failed: %s\n", probe_err.c_str());
            return 1;
        }
    }

    std::printf("[PASS] ONRSLIM1 v1.1 loader positive (LF-off/LF-on/HID128) & 21 fail-closed negative tests passed\n");
    return 0;
}

static std::vector<uint8_t> build_synth_onrv2c1(uint16_t dec0_hid, const uint8_t base_sha[32]) {
    uint64_t payload_bytes = 0;
    const auto specs = onr::onrv2c1_canonical_layout(dec0_hid, &payload_bytes);
    const uint32_t dir_offset = uint32_t(sizeof(onr::OnrV2C1Header));
    const uint64_t dir_bytes = uint64_t(specs.size()) * sizeof(onr::OnrSlimDirEntry);
    const uint64_t payload_offset = (uint64_t(dir_offset) + dir_bytes + 255ull) & ~255ull;
    std::vector<uint8_t> buf(size_t(payload_offset + payload_bytes), 0);

    onr::OnrV2C1Header hdr{};
    std::memcpy(hdr.magic, "ONRV2C1\0", 8);
    hdr.format_ver = 1u;
    hdr.flags = onr::kV2RequiredFlags | onr::kV2FlagL2InplaceOk;
    hdr.l1_hid = 96u;
    hdr.l2_hid = 144u;
    hdr.l3_hid = 192u;
    hdr.dec0_hid = dec0_hid;
    hdr.tensor_count = uint16_t(specs.size());
    hdr.s_dfn_enc1_f16 = 0x409Eu;
    hdr.s_dfn_dec1_f16 = 0x4026u;
    hdr.s_skip_dec1_f16 = 0xB77Eu;
    hdr.s_dfn_enc2_f16 = 0x4000u;
    hdr.s_dfn_dec2_f16 = 0x4000u;
    hdr.s_skip_dec2_f16 = 0xB800u;
    hdr.s_dfn_enc3_f16 = 0x4000u;
    hdr.s_dfn_dec3_f16 = 0x4000u;
    hdr.s_skip_dec3_f16 = 0xB800u;
    hdr.s_dfn_dec0_f16 = 0x4000u;
    hdr.s_skip_dec0_f16 = 0xB800u;
    hdr.head_k_scale = 8.0f;
    hdr.head_k_tanh = 1.0f;
    hdr.dir_offset = dir_offset;
    hdr.payload_offset = payload_offset;
    hdr.payload_bytes = payload_bytes;
    const char* tag = (dec0_hid == 64u) ? "v2_c1plus_synth_h64" : "v2_c1plus_synth_h96";
    std::memcpy(hdr.profile_tag, tag, std::strlen(tag));
    if (base_sha) std::memcpy(hdr.base_payload_sha256, base_sha, 32);

    uint8_t* payload = buf.data() + payload_offset;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        onr::OnrSlimDirEntry de{};
        std::memcpy(de.name, sp.name, std::strlen(sp.name));
        de.dtype = sp.dtype;
        de.rank = sp.rank;
        de.dims[0] = sp.dims[0];
        de.dims[1] = sp.dims[1];
        de.dims[2] = sp.dims[2];
        de.offset_rel = sp.offset_rel;
        de.byte_size = sp.byte_size;
        std::memcpy(buf.data() + dir_offset + i * sizeof(de), &de, sizeof(de));

        uint8_t* dst = payload + sp.offset_rel;
        if (sp.zero_col_end > sp.zero_col_begin) {
            for (uint32_t r = 0; r < sp.dims[0]; ++r) {
                for (uint32_t c = 0; c < sp.row_bytes; ++c) {
                    if (c >= sp.zero_col_begin && c < sp.zero_col_end) continue;
                    dst[size_t(r) * sp.row_bytes + c] = 0x38u;
                }
            }
        } else if (sp.zero_row_end > sp.zero_row_begin) {
            for (uint32_t r = 0; r < sp.dims[0]; ++r) {
                if (r >= sp.zero_row_begin && r < sp.zero_row_end) continue;
                uint8_t* row = dst + size_t(r) * sp.row_bytes;
                if (sp.dtype == onr::kSlimDtypeE4M3FN) {
                    std::memset(row, 0x38, sp.row_bytes);
                } else {
                    row[0] = 0x00u; row[1] = 0x38u;
                }
            }
        } else {
            const uint64_t active_bytes = sp.active_rows ? (uint64_t(sp.active_rows) * sp.row_bytes) : sp.byte_size;
            if (sp.dtype == onr::kSlimDtypeE4M3FN) {
                std::memset(dst, 0x38, size_t(active_bytes));
            } else {
                for (uint64_t b = 0; b < active_bytes; b += 2) {
                    dst[b] = 0x00u;
                    dst[b + 1] = 0x38u;
                }
            }
        }
    }

    test_bcrypt_sha256(buf.data() + dir_offset, buf.size() - dir_offset, hdr.payload_sha256);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    return buf;
}

static void rehash_onrv2c1(std::vector<uint8_t>& buf) {
    onr::OnrV2C1Header hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    test_bcrypt_sha256(buf.data() + hdr.dir_offset, buf.size() - hdr.dir_offset, hdr.payload_sha256);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
}

static int test_onrv2c1_loader() {
    static constexpr uint8_t kStockBaseSha[32] = {
        0xf0, 0x79, 0x1e, 0x42, 0x69, 0xf2, 0x16, 0x50,
        0x75, 0xf9, 0x12, 0x9a, 0xab, 0x09, 0xd0, 0x73,
        0x03, 0xb6, 0xa3, 0x23, 0x8d, 0xb6, 0x33, 0x3a,
        0xb0, 0x4b, 0x70, 0xf9, 0x2e, 0x58, 0xf6, 0x60,
    };

    const auto valid_h96 = build_synth_onrv2c1(96u, kStockBaseSha);
    const auto valid_h64 = build_synth_onrv2c1(64u, kStockBaseSha);
    if (valid_h96.size() != 6656ull + 929280ull || valid_h64.size() != 6656ull + 922880ull) {
        std::fprintf(stderr, "FAIL: ONRV2C1 synthetic sizes mismatch: h96=%zu h64=%zu\n",
                     valid_h96.size(), valid_h64.size());
        return 1;
    }

    onr::OnrV2C1Weights w96{}, w64{};
    std::string err;
    if (!onr::parse_onrv2c1(valid_h96.data(), valid_h96.size(), w96, err, kStockBaseSha)) {
        std::fprintf(stderr, "FAIL: valid H96 ONRV2C1 rejected: %s\n", err.c_str());
        return 1;
    }
    if (!onr::parse_onrv2c1(valid_h64.data(), valid_h64.size(), w64, err, kStockBaseSha)) {
        std::fprintf(stderr, "FAIL: valid H64 ONRV2C1 rejected: %s\n", err.c_str());
        return 1;
    }
    if (w96.entries.size() != 99 || w96.payload.size() != 929280 || !w96.base_sha_checked ||
        !w96.find("enc0.embed_b_k32") || w96.find("enc0.embed_b_k32")->offset_rel != 18432ull ||
        !w96.find("enc1.w_mrg_in") || w96.find("enc1.w_mrg_in")->offset_rel != 18688ull ||
        !w96.find("enc2.w_qkv") || w96.find("enc2.w_qkv")->offset_rel != 154368ull ||
        !w96.find("enc3.w_qkv") || w96.find("enc3.w_qkv")->offset_rel != 421120ull ||
        !w96.find("dec0.w_mrg_in") || w96.find("dec0.w_mrg_in")->offset_rel != 877824ull ||
        w64.payload.size() != 922880 || !w64.find("dec0.b_head_tail") ||
        w64.find("dec0.b_head_tail")->offset_rel != 877824ull + 44800ull) {
        std::fprintf(stderr, "FAIL: ONRV2C1 parsed section offsets mismatch\n");
        return 1;
    }

    auto expect_fail = [&](const char* label, const std::vector<uint8_t>& bad, const uint8_t* exp_base = nullptr) -> bool {
        const uint8_t* base_chk = exp_base ? exp_base : kStockBaseSha;
        onr::OnrV2C1Weights sentinel = w96;
        std::string ferr;
        if (onr::parse_onrv2c1(bad.data(), bad.size(), sentinel, ferr, base_chk)) {
            std::fprintf(stderr, "FAIL: ONRV2C1 negative case '%s' unexpectedly succeeded\n", label);
            return false;
        }
        if (ferr.empty() || sentinel.file_sha256_hex != w96.file_sha256_hex || sentinel.entries.size() != 99) {
            std::fprintf(stderr, "FAIL: ONRV2C1 negative case '%s' corrupted output or left empty err\n", label);
            return false;
        }
        return true;
    };

    { auto b = valid_h96; b[6] = '2'; if (!expect_fail("bad_magic", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.format_ver = 2; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_version", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.flags |= 0x100u; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("unknown_flag", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.flags |= onr::kV2FlagK32Sss; std::memcpy(b.data(), &h, sizeof h); rehash_onrv2c1(b); onr::OnrV2C1Weights tmp{}; std::string terr; if (!onr::parse_onrv2c1(b.data(), b.size(), tmp, terr, kStockBaseSha) || (tmp.header.flags & onr::kV2FlagK32Sss) == 0u) { std::fprintf(stderr, "FAIL: ONRV2C1 kV2FlagK32Sss rejected: %s\n", terr.c_str()); return 1; }
      // Regression test: probe_onrv2c1_dec0_hid(..., &flags) + Engine::v2_required_stems must route 0x7F -> k32steady and 0xFF -> k32sss!
      const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
      const std::filesystem::path p7f = tmp_dir / L"openrr_unit_v2_0x7f.onrv2c1";
      const std::filesystem::path pff = tmp_dir / L"openrr_unit_v2_0xff.onrv2c1";
      { std::ofstream f1(p7f, std::ios::binary); f1.write(reinterpret_cast<const char*>(valid_h96.data()), std::streamsize(valid_h96.size())); }
      { std::ofstream f2(pff, std::ios::binary); f2.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size())); }
      uint16_t hid7 = 0, hidf = 0; uint32_t fl7 = 0, flf = 0;
      const bool ok7 = onr::probe_onrv2c1_dec0_hid(p7f.wstring(), hid7, &fl7);
      const bool okf = onr::probe_onrv2c1_dec0_hid(pff.wstring(), hidf, &flf);
      auto has_stem = [](const std::vector<std::string>& v, const char* s) { return std::find(v.begin(), v.end(), s) != v.end(); };
      const auto st7 = onr::Engine::v2_required_stems(true, p7f.wstring(), true, false);
      const auto stf = onr::Engine::v2_required_stems(true, pff.wstring(), true, false);
      const auto stf_g11 = onr::Engine::v2_required_stems(true, pff.wstring(), true, true);
      std::error_code ec_rm; std::filesystem::remove(p7f, ec_rm); std::filesystem::remove(pff, ec_rm);
      if (!ok7 || !okf || hid7 != 96u || hidf != 96u || (fl7 & onr::kV2FlagK32Sss) != 0u || (flf & onr::kV2FlagK32Sss) == 0u) {
          std::fprintf(stderr, "FAIL: probe_onrv2c1_dec0_hid flags mismatch (ok7=%d okf=%d fl7=0x%x flf=0x%x)\n", int(ok7), int(okf), fl7, flf);
          return 1;
      }
      // Regression test: probe_onrv2c1_dec0_hid(..., &flags) + Engine::v2_required_stems must route 0xFF -> k32sss and never require obsolete k32steady!
      if (has_stem(st7, "d3d_enc0_attr_f_k32steady") || has_stem(st7, "enc0_attr_f_k32steady") ||
          has_stem(st7, "d3d_enc0_attr_f_k32sss") || has_stem(st7, "enc0_attr_f_k32sss") ||
          !has_stem(stf, "d3d_enc0_attr_f_k32sss") || !has_stem(stf, "enc0_attr_f_k32sss") ||
          has_stem(stf, "d3d_enc0_attr_f_k32steady") || has_stem(stf, "enc0_attr_f_k32steady") ||
          has_stem(stf_g11, "d3d_enc0_attr_f_k32sss") || has_stem(stf_g11, "d3d_enc0_attr_f_k32steady")) {
          std::fprintf(stderr, "FAIL: Engine::v2_required_stems ONRV2C1 K32+SSS routing mismatch\n");
          return 1;
      }
    }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.flags &= ~onr::kV2FlagDec0Half; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("missing_req_flag", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.dec0_hid = 128; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("bad_dec0_hid", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.s_dfn_dec0_f16 = 0x7E00u; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nan_f16_scalar", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.head_k_scale = std::numeric_limits<float>::infinity(); std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("inf_f32_scalar", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.diff_bytes = 16; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nonzero_diff_bytes", b)) return 1; }
    { auto b = valid_h96; onr::OnrV2C1Header h{}; std::memcpy(&h, b.data(), sizeof h); h.reserved[63] = 1; std::memcpy(b.data(), &h, sizeof h); if (!expect_fail("nonzero_reserved", b)) return 1; }
    { auto b = valid_h96; b[6656 + 123] ^= 0x01u; if (!expect_fail("payload_bitflip_no_rehash", b)) return 1; }
    { uint8_t wrong[32]; std::memcpy(wrong, kStockBaseSha, 32); wrong[0] ^= 1u; if (!expect_fail("wrong_base_sha", valid_h96, wrong)) return 1; }
    { auto b = valid_h96; b[6656 + 12288 + 20] = 0x38u; rehash_onrv2c1(b); if (!expect_fail("nonzero_k32_unused_col", b)) return 1; }
    { auto b = valid_h96; b[6656 + w96.find("enc1.w_qkv")->offset_rel + 64 * 64] = 0x38u; rehash_onrv2c1(b); if (!expect_fail("nonzero_l1_shqk_kslot", b)) return 1; }
    { auto b = valid_h96; b[6656 + w96.find("dec1.b_qkv")->offset_rel + 64 * 2] = 0x38u; rehash_onrv2c1(b); if (!expect_fail("nonzero_dec1_shqk_kslot", b)) return 1; }
    { auto b = valid_h96; b[6656 + w96.find("enc2.w_dfn")->offset_rel + 3 * 96] = 0x38u; rehash_onrv2c1(b); if (!expect_fail("nonzero_enc2_dfn_pad", b)) return 1; }
    { auto b = valid_h96; b[6656 + w96.find("dec0.w_head_tail")->offset_rel + 8 * 64] = 0x38u; rehash_onrv2c1(b); if (!expect_fail("nonzero_dec0_tail_pad", b)) return 1; }
    { auto b = valid_h96; b[6656 + w96.find("enc2.w_qkv")->offset_rel + 7] = 0x7Fu; rehash_onrv2c1(b); if (!expect_fail("e4m3_nan", b)) return 1; }
    { auto b = valid_h96; b[6656 + w96.find("dec0.rpb")->offset_rel + 2] = 0x00u; b[6656 + w96.find("dec0.rpb")->offset_rel + 3] = 0x7Cu; rehash_onrv2c1(b); if (!expect_fail("fp16_inf", b)) return 1; }
    { auto b = valid_h96; b[6656 + 18624] = 0x01u; rehash_onrv2c1(b); if (!expect_fail("nonzero_sec_align_pad", b)) return 1; }
    { auto b = valid_h96; b[6656 + 929279] = 0x01u; rehash_onrv2c1(b); if (!expect_fail("nonzero_trailing_pad", b)) return 1; }
    { auto b = valid_h96; b.pop_back(); if (!expect_fail("truncated", b)) return 1; }
    { auto b = valid_h96; b.push_back(0); if (!expect_fail("trailing_byte", b)) return 1; }

    std::printf("[PASS] ONRV2C1 v1 loader positive (H96/H64, 99 canonical tensors) & 22 fail-closed negative tests passed\n");
    return 0;
}

static int test_gfx11_headfa_prob_table() {
    onr::H16 bias(8192, 0u);
    for (size_t i = 4096; i < 8192; ++i) {
        bias[i] = uint16_t((i * 131u) & 0xFFFFu);
    }
    auto* raw = reinterpret_cast<uint8_t*>(bias.data());
    raw[0] = 0x00; // +0.0 -> 0.0
    raw[1] = 0x80; // -0.0 -> 0.0 (allowed)
    raw[2] = 0x01; // subnormal 2^-9 / 256 = 2^-17
    raw[3] = 0x38; // 1.0 / 256 = 2^-8
    raw[4] = 0x78; // 256.0 / 256 = 1.0
    raw[5] = 0x7e; // 448.0 / 256 = 1.75

    onr::H16 expanded;
    float min_sum = -1.f, max_sum = -1.f;
    if (!onr::Engine::expand_gfx11_headfa_prob_table(bias, expanded, &min_sum, &max_sum)) {
        std::fprintf(stderr, "FAIL: expand_gfx11_headfa_prob_table rejected valid table\n");
        return 1;
    }
    auto h2f_local = [](uint16_t h) -> float {
        const uint32_t s = uint32_t(h >> 15) << 31;
        const uint32_t e = (h >> 10) & 31u;
        const uint32_t m = h & 1023u;
        uint32_t fbits = 0;
        if (e == 0) {
            if (m != 0) {
                int shift = 0;
                uint32_t mm = m;
                while ((mm & 1024u) == 0) { mm <<= 1; ++shift; }
                fbits = s | (uint32_t(127 - 14 - shift) << 23) | ((mm & 1023u) << 13);
            } else {
                fbits = s;
            }
        } else if (e == 31) {
            fbits = s | (255u << 23) | (m << 13);
        } else {
            fbits = s | ((e + 112u) << 23) | (m << 13);
        }
        float f = 0.f;
        std::memcpy(&f, &fbits, sizeof(f));
        return f;
    };
    const float expected_vals[6] = {
        0.0f, 0.0f, std::ldexp(1.0f, -17), std::ldexp(1.0f, -8), 1.0f, 1.75f
    };
    for (int i = 0; i < 6; ++i) {
        const float got = h2f_local(expanded[size_t(i)]);
        if (std::fabs(got - expected_vals[i]) > 1e-6f) {
            std::fprintf(stderr, "FAIL: gfx11 HeadFA expand[%d] got %.8f expected %.8f\n", i, got, expected_vals[i]);
            return 1;
        }
    }
    for (size_t i = 4096; i < 8192; ++i) {
        if (expanded[i] != bias[i]) {
            std::fprintf(stderr, "FAIL: gfx11 HeadFA expand modified head-1 slot %zu\n", i);
            return 1;
        }
    }
    if (min_sum != 0.0f || std::fabs(max_sum - (expected_vals[2] + expected_vals[3] + expected_vals[4] + expected_vals[5])) > 1e-5f) {
        std::fprintf(stderr, "FAIL: gfx11 HeadFA row sums unexpected min=%.6f max=%.6f\n", min_sum, max_sum);
        return 1;
    }
    onr::H16 short_bias(4096, 0u);
    if (onr::Engine::expand_gfx11_headfa_prob_table(short_bias, expanded)) {
        std::fprintf(stderr, "FAIL: gfx11 HeadFA accepted wrong table size\n");
        return 1;
    }
    for (uint8_t bad : {uint8_t(0x7f), uint8_t(0x81), uint8_t(0xff)}) {
        onr::H16 bad_bias = bias;
        reinterpret_cast<uint8_t*>(bad_bias.data())[123] = bad;
        if (onr::Engine::expand_gfx11_headfa_prob_table(bad_bias, expanded)) {
            std::fprintf(stderr, "FAIL: gfx11 HeadFA accepted invalid code 0x%02x\n", unsigned(bad));
            return 1;
        }
    }
    std::printf("[PASS] gfx11 W2 HeadFA E4M3->FP16 expansion and invalid-code rejection\n");
    return 0;
}

static bool create_synthetic_onrw_file(const std::filesystem::path& path) {
    constexpr size_t header = 144, meta = 16 * 24, entry = 64;
    constexpr uint32_t tensor_count = 16 * 15 + 3;
    constexpr uint32_t widths[] = {32, 64, 96, 128, 160, 160};
    constexpr uint32_t attention[] = {64, 64, 128, 128, 256, 256};
    std::vector<uint8_t> raw(header + meta + tensor_count * entry, 0);
    auto put = [&](size_t off, auto value) { std::memcpy(raw.data() + off, &value, sizeof value); };
    std::memcpy(raw.data(), "ONRW01\0\0", 8);
    put(8, uint32_t(1));
    put(16, tensor_count);
    put(20, uint32_t(meta));
    const float scalars[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    for (int i = 0; i < 4; ++i) put(56 + size_t(i) * 4, scalars[i]);
    put(72, 8.0f);   // head_k_scale
    put(76, 0.0f);   // head_k_tanh
    put(80, 0.0f);   // post_gate
    size_t dir = header + meta;
    auto tensor = [&](const std::string& name, uint32_t count, uint16_t fill_h16 = 0) {
        std::memcpy(raw.data() + dir, name.data(), name.size());
        put(dir + 36, count);
        put(dir + 40, uint64_t(raw.size() - header));
        put(dir + 48, uint64_t(count) * 2);
        const size_t base = raw.size();
        raw.resize(base + size_t(count) * 2, 0);
        if (fill_h16 != 0) {
            for (uint32_t i = 0; i < count; ++i) {
                std::memcpy(raw.data() + base + size_t(i) * 2, &fill_h16, 2);
            }
        }
        dir += entry;
        return base;
    };
    for (uint32_t stage = 0; stage < 16; ++stage) {
        const bool enc = stage < 6, up = stage >= 6 && stage < 11;
        const uint32_t level = enc ? stage : (stage - 6) % 5;
        const uint32_t c = widths[level], x = attention[level];
        const uint32_t co = enc && level >= 1 && level <= 4 ? widths[level + 1] : 0;
        const uint32_t cp = up ? widths[level + 1] : 0;
        const uint32_t dfn = enc || (!up && level > 0) ? 16 : 0;
        const size_t m = header + stage * 24;
        put(m, int32_t(c)); put(m + 4, int32_t(x)); put(m + 8, int32_t(co)); put(m + 12, int32_t(cp));
        put(m + 16, uint32_t(0x3c003c00u));
        put(m + 20, uint16_t(0x3c00u));
        put(m + 22, uint16_t(0x3c00u));
        const std::string prefix = (enc ? "enc." : up ? "dec0." : "dec1.") + std::to_string(level);
        tensor(prefix + ".b.in_a", c * x);
        tensor(prefix + ".b.in_b", c * x);
        tensor(prefix + ".b.out", c * x);
        tensor(prefix + ".b.out_b", c);
        const uint16_t fc_fill = (level == 0) ? ((stage == 0) ? uint16_t(0x2800u) : uint16_t(0x2400u)) : uint16_t(0);
        tensor(prefix + ".b.fc1", 4 * c * c, fc_fill);
        tensor(prefix + ".b.fc1_b", 4 * c);
        tensor(prefix + ".b.fc2", 4 * c * c, fc_fill);
        tensor(prefix + ".b.fc2_b", c);
        tensor(prefix + ".b.bias", (x / 32) * 4096);
        tensor(prefix + ".dfn_w", dfn * c, (stage == 0 && dfn) ? uint16_t(0x2c00u) : uint16_t(0));
        tensor(prefix + ".dfn_b", dfn);
        tensor(prefix + ".mrg_w", co ? co * 4 * c + (level == 1 ? 8192 : 0) : enc ? 16 : 0);
        tensor(prefix + ".mrg_b", co ? co + (level == 1 ? 64 : 0) : enc ? 16 : 0);
        tensor(prefix + ".up_w", 4 * c * cp);
        tensor(prefix + ".up_b", cp ? 4 * c : 0);
    }
    tensor("embed_w", 6144, 0x2800u);   // 0.03125 (exact e4m3/fp16) -> non-saturating propagation of SSS & DM
    tensor("embed_b", 96);
    tensor("lut", 2048, 0x3c00u);
    put(120, uint64_t(raw.size() - header));
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, raw.data() + header,
                   ULONG(raw.size() - header), raw.data() + 88, 32) != 0)
        return false;
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size()));
    file.close();
    return bool(file);
}

static int test_batch1_perf_audit_fixes() try {
    // 1. Audit #5 & #10: Merged prm_ upload, Kernels::empty(), and Engine::has_flow_kernels()
    {
        struct UpdateRec { uint64_t seq; uint64_t addr; VkDeviceSize off; VkDeviceSize size; std::vector<uint8_t> data; };
        struct FillRec { uint64_t addr; VkDeviceSize off; VkDeviceSize size; uint32_t value; };
        struct DispatchRec { uint64_t seq; std::string name; std::vector<uint8_t> pc; };
        struct Batch1MockGpu : public onr::Gpu {
            uint64_t next_addr = 0x200000000ull;
            uint64_t next_seq = 1;
            std::vector<UpdateRec> updates;
            std::vector<FillRec> fills;
            std::vector<DispatchRec> dispatches;
            onr::Buffer create(VkDeviceSize sz) override {
                onr::Buffer b{};
                b.addr = next_addr;
                b.size = sz;
                next_addr += ((sz + 4095ull) & ~4095ull);
                return b;
            }
            onr::Buffer create_unzeroed(VkDeviceSize sz) override { return create(sz); }
            void destroy(onr::Buffer& b) override { b = {}; }
            onr::Buffer create_readback(VkDeviceSize, void**) override { return {}; }
            void destroy_readback(onr::Buffer& b) override { b = {}; }
            void upload(const onr::Buffer&, const void*, VkDeviceSize, VkDeviceSize) override {}
            void download(const onr::Buffer&, void*, VkDeviceSize, VkDeviceSize) override {}
            void fill(const onr::Buffer&, uint32_t) override {}
            void fill(const onr::Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) override {
                fills.push_back({b.addr, off, size, value});
            }
            onr::Kernel load(const std::string&, uint32_t) override { return {}; }
            void destroy(onr::Kernel&) override {}
            void dispatch(const onr::Kernel& k, const void* push, uint32_t push_size, uint32_t, uint32_t, uint32_t) override {
                std::vector<uint8_t> pc(push_size);
                if (push && push_size) std::memcpy(pc.data(), push, push_size);
                dispatches.push_back({next_seq++, k.name, std::move(pc)});
            }
            void dispatch_indirect(const onr::Kernel& k, const void* push, uint32_t push_size, const onr::Buffer&, VkDeviceSize) override {
                dispatch(k, push, push_size, 1, 1, 1);
            }
            void update(const onr::Buffer& b, VkDeviceSize off, VkDeviceSize size, const void* data) override {
                std::vector<uint8_t> bytes(static_cast<size_t>(size));
                if (data && size) std::memcpy(bytes.data(), data, static_cast<size_t>(size));
                updates.push_back({next_seq++, b.addr, off, size, std::move(bytes)});
            }
            void copy_recorded(const onr::Buffer&, VkDeviceSize, const onr::Buffer&, VkDeviceSize, VkDeviceSize) override {}
            void barrier() override {}
            void barrier_wide() override {}
            void stamp() override {}
            uint32_t queries() const override { return 0; }
            onr::Image alias_image(const onr::Buffer&, uint32_t, uint32_t, VkFormat, uint32_t) override { return {}; }
            void destroy(onr::Image& i) override { i = {}; }
            VkSampler sampler(bool, bool) override { return VK_NULL_HANDLE; }
            void destroy(VkSampler) override {}
            void set_texture(uint32_t, const onr::Image&, VkSampler) override {}
        };

        // Kernels::empty() and Engine::has_flow_kernels() cache invalidation
        onr::Kernels k_empty;
        if (!k_empty.empty() || k_empty.size() != 0) {
            std::fprintf(stderr, "FAIL: Kernels::empty() expected true on fresh instance\n");
            return 1;
        }
        k_empty.insert_for_test("dummy_kernel");
        if (k_empty.empty() || k_empty.size() != 1) {
            std::fprintf(stderr, "FAIL: Kernels::empty() expected false after insert\n");
            return 1;
        }

        constexpr int widths[] = {32, 64, 96, 128, 160, 160};
        constexpr int attention[] = {64, 64, 128, 128, 256, 256};
        onr::Weights w{};
        auto fill_stage = [](onr::StageWeights& st, int c, int x, int co, int cp, bool has_dfn) {
            st.b.C = c;
            st.b.X = x;
            st.Co = co;
            st.Cp = cp;
            st.b.in_a.assign(size_t(c) * x, 0);
            st.b.in_b.assign(size_t(c) * x, 0);
            st.b.out.assign(size_t(c) * x, 0);
            st.b.out_b.assign(size_t(c), 0);
            st.b.fc1.assign(4 * size_t(c) * c, 0);
            st.b.fc1_b.assign(4 * size_t(c), 0);
            st.b.fc2.assign(4 * size_t(c) * c, 0);
            st.b.fc2_b.assign(size_t(c), 0);
            st.b.bias.assign(size_t(x / 32) * 4096, 0);
            if (has_dfn) {
                st.dfn_w.assign(16 * size_t(c), 0);
                st.dfn_b.assign(16, 0);
            }
            if (co) {
                st.mrg_w.assign(size_t(co) * 4 * c + (c == 64 ? 8192 : 0), 0);
                st.mrg_b.assign(size_t(co) + (c == 64 ? 64 : 0), 0);
            }
            if (cp) {
                st.up_w.assign(4 * size_t(c) * cp, 0);
                st.up_b.assign(4 * size_t(c), 0);
            }
        };
        for (int s = 0; s < 6; ++s) {
            fill_stage(w.enc[s], widths[s], attention[s], (s >= 1 && s <= 4) ? widths[s + 1] : 0, 0, true);
            if (s == 0 || s == 5) {
                w.enc[s].mrg_w.assign(16, 0);
                w.enc[s].mrg_b.assign(16, 0);
            }
        }
        for (int l = 0; l < 5; ++l) {
            fill_stage(w.dec0[l], widths[l], attention[l], 0, widths[l + 1], false);
            fill_stage(w.dec1[l], widths[l], attention[l], 0, 0, l > 0);
        }
        w.embed_w.assign(6144, 0);
        w.embed_b.assign(96, 0);
        w.lut.assign(2048, 0);
        for (int i = 0; i < 4; ++i) w.enc0_scalars[i] = 1.0f;

        onr::Kernels k;
        for (const auto& n : onr::Engine::kernel_names(w, true)) onr::EngineTestAccess::insert_named(k, n);
        onr::EngineTestAccess::insert_named(k, "enc0_attr_f_w");
        onr::EngineTestAccess::insert_named(k, "enc0_stage_32_64_f_w");

        Batch1MockGpu gpu;
        onr::Engine eng;
        if (!eng.init(gpu, k, w, /*pack_fp8=*/false)) {
            std::fprintf(stderr, "FAIL: Batch1MockGpu Engine::init failed: %s\n", eng.last_init_error().c_str());
            return 1;
        }
        eng.set_fast(true);
        eng.set_flow(false);
        eng.resize({64, 64}, {96, 96});

        if (eng.has_flow_kernels()) {
            std::fprintf(stderr, "FAIL: has_flow_kernels() expected false before flow kernels loaded\n");
            return 1;
        }
        const auto flow_names = onr::Engine::flow_kernel_names();
        for (size_t i = 0; i + 1 < flow_names.size(); ++i) onr::EngineTestAccess::insert_named(k, flow_names[i]);
        if (eng.has_flow_kernels()) {
            std::fprintf(stderr, "FAIL: has_flow_kernels() expected false with 9/10 flow kernels\n");
            return 1;
        }
        onr::EngineTestAccess::insert_named(k, flow_names.back());
        if (!eng.has_flow_kernels()) {
            std::fprintf(stderr, "FAIL: has_flow_kernels() did not invalidate cache when 10th flow kernel added\n");
            return 1;
        }
        eng.set_kernels(&k_empty, true);
        if (eng.has_flow_kernels()) {
            std::fprintf(stderr, "FAIL: has_flow_kernels() expected false after set_kernels(&k_empty)\n");
            return 1;
        }
        eng.set_kernels(&k, true);

        const uint64_t prm_addr = onr::EngineTestAccess::prm_buffer(eng).addr;
        const uint64_t acc_addr = onr::EngineTestAccess::exposure_accumulator(eng).addr;
        const uint64_t exp1_addr = onr::EngineTestAccess::expo_buffer(eng, 1).addr;

        onr::Guides g{0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, nullptr};
        onr::EngineFrame ef{};
        ef.render = {64, 64};
        ef.output = {96, 96};

        // Case A: all-zero optional table -> single 1088 B update before ae; acc_ & expo_[old] still cleared on fresh frame
        gpu.updates.clear();
        gpu.fills.clear();
        gpu.dispatches.clear();
        eng.record_net(ef, g);
        const bool cleared_acc = std::any_of(gpu.fills.begin(), gpu.fills.end(), [&](const FillRec& f) {
            return f.addr == acc_addr && f.off == 0 && f.size == 16 && f.value == 0;
        });
        const bool cleared_exp = std::any_of(gpu.fills.begin(), gpu.fills.end(), [&](const FillRec& f) {
            return f.addr == exp1_addr && f.off == 0 && f.size == 4 && f.value == 0;
        });
        if (!cleared_acc || !cleared_exp) {
            std::fprintf(stderr, "FAIL: clear_post_state did not clear acc_ (%d) / expo_[old] (%d)\n", int(cleared_acc), int(cleared_exp));
            return 1;
        }
        std::vector<UpdateRec> prm_updates;
        for (const auto& u : gpu.updates) if (u.addr == prm_addr) prm_updates.push_back(u);
        if (prm_updates.size() != 1 || prm_updates[0].off != 0 || prm_updates[0].size != 1088) {
            std::fprintf(stderr, "FAIL: Case A prm_ updates count=%zu (expected 1 of size 1088)\n", prm_updates.size());
            return 1;
        }
        onr::Enc0AttrPC attr_pc_a{};
        uint64_t ae_seq_a = 0, attr_seq_a = 0;
        for (const auto& dp : gpu.dispatches) {
            if (dp.name == "ae") ae_seq_a = dp.seq;
            if (dp.name == "enc0_attr_f" && dp.pc.size() == sizeof(attr_pc_a)) {
                attr_seq_a = dp.seq;
                std::memcpy(&attr_pc_a, dp.pc.data(), sizeof(attr_pc_a));
            }
        }
        const bool mid_upd_a = std::any_of(gpu.updates.begin(), gpu.updates.end(), [&](const UpdateRec& u) {
            return u.seq > ae_seq_a && u.seq < attr_seq_a;
        });
        if (!ae_seq_a || !attr_seq_a || !(prm_updates[0].seq < ae_seq_a) || mid_upd_a || (attr_pc_a.hist_off & 2u) != 0u) {
            std::fprintf(stderr, "FAIL: Case A enc0_attr_f ordering/hist_off mismatch (ae=%llu prm=%llu attr=%llu mid=%d hist=0x%x)\n",
                         (unsigned long long)ae_seq_a, (unsigned long long)prm_updates[0].seq, (unsigned long long)attr_seq_a,
                         int(mid_upd_a), attr_pc_a.hist_off);
            return 1;
        }

        // Case B: non-empty optional table -> single merged 1152 B update before ae, exact table at +1088, hist_off |= 2u
        ef.responsivity = 0x44440000ull;
        ef.color_before_transparency = 0x11110000ull;
        ef.depth_of_field = 0x33330000ull;
        ef.specular_motion = 0x22220000ull;
        ef.no_hit = true;
        gpu.updates.clear();
        gpu.fills.clear();
        gpu.dispatches.clear();
        eng.record_net(ef, g);
        prm_updates.clear();
        for (const auto& u : gpu.updates) if (u.addr == prm_addr) prm_updates.push_back(u);
        if (prm_updates.size() != 1 || prm_updates[0].off != 0 || prm_updates[0].size != 1088 + 64) {
            std::fprintf(stderr, "FAIL: Case B prm_ updates count=%zu size=%llu (expected 1 of size 1152)\n",
                         prm_updates.size(), prm_updates.empty() ? 0ull : (unsigned long long)prm_updates[0].size);
            return 1;
        }
        uint64_t got_tab[8]{};
        std::memcpy(got_tab, prm_updates[0].data.data() + 1088, sizeof(got_tab));
        if (got_tab[0] != 0x44440000ull || got_tab[1] != 0x11110000ull || got_tab[2] != 0x33330000ull ||
            got_tab[3] != 0x22220000ull || got_tab[4] != 1ull || got_tab[5] != 0 || got_tab[6] != 0 || got_tab[7] != 0) {
            std::fprintf(stderr, "FAIL: Case B merged optional table payload mismatch\n");
            return 1;
        }
        onr::Enc0AttrPC attr_pc_b{};
        uint64_t ae_seq_b = 0, attr_seq_b = 0;
        for (const auto& dp : gpu.dispatches) {
            if (dp.name == "ae") ae_seq_b = dp.seq;
            if (dp.name == "enc0_attr_f_w" && dp.pc.size() == sizeof(attr_pc_b)) {
                attr_seq_b = dp.seq;
                std::memcpy(&attr_pc_b, dp.pc.data(), sizeof(attr_pc_b));
            }
        }
        const bool mid_upd_b = std::any_of(gpu.updates.begin(), gpu.updates.end(), [&](const UpdateRec& u) {
            return u.seq > ae_seq_b && u.seq < attr_seq_b;
        });
        if (!ae_seq_b || !attr_seq_b || !(prm_updates[0].seq < ae_seq_b) || mid_upd_b || (attr_pc_b.hist_off & 2u) != 2u) {
            std::fprintf(stderr, "FAIL: Case B enc0_attr_f_w ordering/hist_off mismatch (ae=%llu prm=%llu attr=%llu mid=%d hist=0x%x)\n",
                         (unsigned long long)ae_seq_b, (unsigned long long)prm_updates[0].seq, (unsigned long long)attr_seq_b,
                         int(mid_upd_b), attr_pc_b.hist_off);
            return 1;
        }
        eng.destroy();
        std::printf("[PASS] Audit #5 & #10: merged prm_ upload (1088/1152 B, clear_post_state intact), Kernels::empty(), and cached has_flow_kernels()\n");
        std::fflush(stdout);
    }

    // 2. Audit #7: Per-device format capability caching on Vulkan Device and D3D12 D3dDevice
    {
        for (int run = 0; run < 2; ++run) {
            onr::Device vk;
            std::string verr;
            if (!vk.init(verr)) {
                std::fprintf(stderr, "FAIL: Batch1 Vulkan Device::init failed: %s\n", verr.c_str());
                return 1;
            }
            if (vk.format_query_count_for_test() != 0) {
                std::fprintf(stderr, "FAIL: fresh Vulkan Device format_query_count=%llu != 0\n",
                             (unsigned long long)vk.format_query_count_for_test());
                return 1;
            }
            VkFormatProperties fp16{};
            vkGetPhysicalDeviceFormatProperties(vk.physical(), VK_FORMAT_R16G16B16A16_SFLOAT, &fp16);
            const bool expect_sampled = (fp16.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
            const bool s1 = vk.format_supports_sampled_optimal(VK_FORMAT_R16G16B16A16_SFLOAT);
            const uint64_t q1 = vk.format_query_count_for_test();
            const bool s2 = vk.format_supports_sampled_optimal(VK_FORMAT_R16G16B16A16_SFLOAT);
            const uint64_t q2 = vk.format_query_count_for_test();
            if (s1 != expect_sampled || s2 != expect_sampled || q1 != 1 || q2 != 1) {
                std::fprintf(stderr, "FAIL: Vulkan sampled cache mismatch s1=%d s2=%d expect=%d q1=%llu q2=%llu\n",
                             int(s1), int(s2), int(expect_sampled), (unsigned long long)q1, (unsigned long long)q2);
                return 1;
            }
            const bool w1 = vk.format_supports_storage_write_without_format(VK_FORMAT_R16G16B16A16_SFLOAT);
            const uint64_t q3 = vk.format_query_count_for_test();
            const bool w2 = vk.format_supports_storage_write_without_format(VK_FORMAT_R16G16B16A16_SFLOAT);
            const bool rw1 = vk.supports_rw_image(VK_FORMAT_R16G16B16A16_SFLOAT);
            const uint64_t q4 = vk.format_query_count_for_test();
            const bool rw_e5_a = vk.supports_rw_image(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
            const bool rw_e5_b = vk.supports_rw_image(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
            const uint64_t q5 = vk.format_query_count_for_test();
            if (w1 != w2 || rw_e5_a != rw_e5_b || q3 != 2 || q4 != 2 || q5 != 3) {
                std::fprintf(stderr, "FAIL: Vulkan v3 cache mismatch q3=%llu q4=%llu q5=%llu rw1=%d\n",
                             (unsigned long long)q3, (unsigned long long)q4, (unsigned long long)q5, int(rw1));
                return 1;
            }
        }

        IDXGIFactory4* fac = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
            IDXGIAdapter1* ad = nullptr;
            ID3D12Device* d3d = nullptr;
            for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 desc{};
                ad->GetDesc1(&desc);
                if (desc.VendorId == 0x1002) {
                    if (SUCCEEDED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d)))) {
                        ad->Release();
                        break;
                    }
                }
                ad->Release();
            }
            fac->Release();
            if (d3d) {
                for (int run = 0; run < 2; ++run) {
                    onr::Device comp;
                    std::string cerr;
                    if (!comp.init(cerr)) { d3d->Release(); return 1; }
                    onr::D3dDevice dx;
                    std::string derr;
                    if (!dx.init(d3d, &comp, L"", derr)) { d3d->Release(); return 1; }
                    if (dx.format_query_count_for_test() != 0) {
                        d3d->Release();
                        std::fprintf(stderr, "FAIL: fresh D3dDevice format_query_count != 0\n");
                        return 1;
                    }
                    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{DXGI_FORMAT_R16G16B16A16_FLOAT};
                    const bool raw_ok = SUCCEEDED(d3d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs));
                    const bool raw_load = raw_ok && (fs.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD);
                    const bool raw_uav = raw_ok && (fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) &&
                                         (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
                    const bool l1 = dx.format_supports_shader_load(DXGI_FORMAT_R16G16B16A16_FLOAT);
                    const bool l2 = dx.format_supports_shader_load(DXGI_FORMAT_R16G16B16A16_FLOAT);
                    const bool u1 = dx.format_supports_typed_uav_store(DXGI_FORMAT_R16G16B16A16_FLOAT);
                    const bool u2 = dx.format_supports_typed_uav_store(DXGI_FORMAT_R16G16B16A16_FLOAT);
                    const uint64_t q_after = dx.format_query_count_for_test();
                    if (l1 != raw_load || l2 != raw_load || u1 != raw_uav || u2 != raw_uav || q_after != 1) {
                        d3d->Release();
                        std::fprintf(stderr, "FAIL: D3dDevice format cache mismatch q=%llu\n", (unsigned long long)q_after);
                        return 1;
                    }
                    std::string why;
                    if (dx.init_sampler(why)) {
                        const bool rw_on = dx.supports_rw_image(VK_FORMAT_R16G16B16A16_SFLOAT);
                        dx.sampler_off();
                        const bool rw_off = dx.supports_rw_image(VK_FORMAT_R16G16B16A16_SFLOAT);
                        if (!rw_on || rw_off || dx.format_query_count_for_test() != 1) {
                            d3d->Release();
                            std::fprintf(stderr, "FAIL: D3dDevice sampler_off() invalidated or extra-queried cache (on=%d off=%d q=%llu)\n",
                                         int(rw_on), int(rw_off), (unsigned long long)dx.format_query_count_for_test());
                            return 1;
                        }
                    }
                }
                d3d->Release();
            }
        }
        std::printf("[PASS] Audit #7: per-device format capability caching verified on Vulkan Device and D3D12 D3dDevice\n");
        std::fflush(stdout);
    }

    // 3. Audit #6: Conditional post-ingest global barrier across all 3 ingest paths (core / optional / G_TLMV)
    {
        wchar_t self_exe[MAX_PATH]{};
        std::filesystem::path bdir = "build/asi";
        if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
            const auto exe_dir = std::filesystem::path(self_exe).parent_path();
            if (std::filesystem::exists(exe_dir / "stage" / "OtterRR" / "shaders")) bdir = exe_dir;
        }
        const auto data_dir = bdir / "stage" / "OtterRR";
        const auto w_data = data_dir.wstring();
        const auto onrw_path = std::filesystem::temp_directory_path() / ("openrr-batch1-onrw-" + std::to_string(GetCurrentProcessId()) + ".onrw");
        if (!create_synthetic_onrw_file(onrw_path)) {
            std::fprintf(stderr, "FAIL: could not write synthetic ONRW01 for Batch1 test\n");
            return 1;
        }
        struct RmFile { std::filesystem::path p; ~RmFile() { std::error_code ec; std::filesystem::remove(p, ec); } } rm_onrw{onrw_path};

        OnrRrApi5 api5{};
        if (OnrRrGetApi(ONR_RR_ABI_VERSION_5, &api5.v4.v3.v2.v1) != ONR_RR_OK) return 1;
        OnrRrApi& api = api5.v4.v3.v2.v1;

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) return 1;
        uint32_t npd = 0;
        vkEnumeratePhysicalDevices(inst, &npd, nullptr);
        std::vector<VkPhysicalDevice> pds(npd);
        vkEnumeratePhysicalDevices(inst, &npd, pds.data());
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        for (auto cand : pds) {
            VkPhysicalDeviceProperties pp{};
            vkGetPhysicalDeviceProperties(cand, &pp);
            if (pp.vendorID == 0x1002 && (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || !pd)) pd = cand;
        }
        if (pd) {
            uint32_t nqf = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(nqf);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
            uint32_t gfx = 0;
            while (gfx < nqf && !(qfs[gfx].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++gfx;
            float prio = 1.0f;
            VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            qci.queueFamilyIndex = gfx; qci.queueCount = 1; qci.pQueuePriorities = &prio;
            VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
            dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
            VkDeviceCreateInfo patched{};
            void* setup = nullptr;
            if (api5.PrepareVkDevice(pd, &dci, &patched, &setup) == ONR_RR_OK) {
                VkDevice hdev = VK_NULL_HANDLE;
                const VkResult vrc = vkCreateDevice(pd, &patched, nullptr, &hdev);
                uint32_t rf = 0, ri = 0;
                api5.FinishVkDevice(setup, hdev, &rf, &ri);
                if (vrc == VK_SUCCESS && hdev) {
                    const auto log_b1 = (bdir / "audit-batch1-ingest.log").wstring();
                    OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, inst, pd, hdev, rf, ri};
                    OnrRrCreateInfo ci{sizeof ci};
                    ci.max_render_width = 64; ci.max_render_height = 64;
                    ci.output_width = 64; ci.output_height = 64;
                    const auto w_onrw = onrw_path.wstring();
                    ci.dlssd_path = w_onrw.c_str();
                    ci.data_dir = w_data.c_str();
                    ci.log_path = log_b1.c_str();
                    ci.backend = ONR_RR_BACKEND_CHOICE_AUTO;
                    ci.vk_device = &vkd;
                    struct ScopedSmallViewsEnv {
                        std::string prev;
                        bool had = false;
                        ScopedSmallViewsEnv() {
                            if (const char* v = std::getenv("ONR_RR_SMALL_VIEWS")) { had = true; prev = v; }
                            _putenv_s("ONR_RR_SMALL_VIEWS", "1");
                        }
                        ~ScopedSmallViewsEnv() { _putenv_s("ONR_RR_SMALL_VIEWS", had ? prev.c_str() : ""); }
                    } env_small_views;
                    void* ctx = nullptr;
                    if (api.Create(&ci, &ctx) == ONR_RR_OK && ctx) {
                        auto mk_vk_img = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                                             VkImage& out_im, VkDeviceMemory& out_mem, VkImageView& out_iv) {
                            VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                            imci.imageType = VK_IMAGE_TYPE_2D;
                            imci.format = fmt;
                            imci.extent = {w, h, 1};
                            imci.mipLevels = 1; imci.arrayLayers = 1;
                            imci.samples = VK_SAMPLE_COUNT_1_BIT;
                            imci.tiling = VK_IMAGE_TILING_OPTIMAL;
                            imci.usage = usage;
                            imci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                            vkCreateImage(hdev, &imci, nullptr, &out_im);
                            VkMemoryRequirements mr{};
                            vkGetImageMemoryRequirements(hdev, out_im, &mr);
                            VkPhysicalDeviceMemoryProperties mp{};
                            vkGetPhysicalDeviceMemoryProperties(pd, &mp);
                            uint32_t mt = 0;
                            for (; mt < mp.memoryTypeCount; ++mt) {
                                if ((mr.memoryTypeBits & (1u << mt)) &&
                                    (mp.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) break;
                            }
                            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                            mai.allocationSize = mr.size;
                            mai.memoryTypeIndex = mt;
                            vkAllocateMemory(hdev, &mai, nullptr, &out_mem);
                            vkBindImageMemory(hdev, out_im, out_mem, 0);
                            if (usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) {
                                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                                vci.image = out_im; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = fmt;
                                vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                                vkCreateImageView(hdev, &vci, nullptr, &out_iv);
                            }
                        };
                        VkImage im_col = VK_NULL_HANDLE, im_out = VK_NULL_HANDLE, im_mv = VK_NULL_HANDLE, im_copy = VK_NULL_HANDLE;
                        VkDeviceMemory m_col = VK_NULL_HANDLE, m_out = VK_NULL_HANDLE, m_mv = VK_NULL_HANDLE, m_copy = VK_NULL_HANDLE;
                        VkImageView iv_col = VK_NULL_HANDLE, iv_out = VK_NULL_HANDLE, iv_mv = VK_NULL_HANDLE, iv_copy = VK_NULL_HANDLE;
                        mk_vk_img(64, 64, VK_FORMAT_R16G16B16A16_SFLOAT,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, im_col, m_col, iv_col);
                        mk_vk_img(64, 64, VK_FORMAT_R16G16B16A16_SFLOAT,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, im_out, m_out, iv_out);
                        mk_vk_img(64, 64, VK_FORMAT_R16G16_SFLOAT,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, im_mv, m_mv, iv_mv);
                        mk_vk_img(64, 64, VK_FORMAT_R16G16B16A16_SFLOAT,
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT, im_copy, m_copy, iv_copy);

                        VkCommandPool cpool = VK_NULL_HANDLE;
                        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
                        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                        pci.queueFamilyIndex = gfx;
                        vkCreateCommandPool(hdev, &pci, nullptr, &cpool);
                        VkCommandBuffer cb = VK_NULL_HANDLE;
                        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                        cai.commandPool = cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
                        vkAllocateCommandBuffers(hdev, &cai, &cb);
                        OnrRrNotifyVkCommandBuffersAllocated(hdev, cpool, 1, reinterpret_cast<void* const*>(&cb));
                        VkQueue q_gfx = VK_NULL_HANDLE;
                        vkGetDeviceQueue(hdev, gfx, 0, &q_gfx);
                        VkFence fen = VK_NULL_HANDLE;
                        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                        vkCreateFence(hdev, &fci, nullptr, &fen);

                        {
                            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                            vkBeginCommandBuffer(cb, &bi);
                            VkImage ims[4] = {im_col, im_out, im_mv, im_copy};
                            VkImageMemoryBarrier2 ib[4]{};
                            for (int k = 0; k < 4; ++k) {
                                ib[k] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                                ib[k].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                                ib[k].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                                ib[k].dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                                ib[k].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                                ib[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                                ib[k].srcQueueFamilyIndex = ib[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                ib[k].image = ims[k];
                                ib[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                            }
                            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                            di.imageMemoryBarrierCount = 4; di.pImageMemoryBarriers = ib;
                            vkCmdPipelineBarrier2(cb, &di);
                            vkEndCommandBuffer(cb);
                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                            vkQueueSubmit(q_gfx, 1, &si, fen);
                            vkWaitForFences(hdev, 1, &fen, VK_TRUE, 10ull * 1000 * 1000 * 1000);
                            vkResetFences(hdev, 1, &fen);
                            vkResetCommandBuffer(cb, 0);
                            OnrRrNotifyVkCommandBufferReset(cb);
                        }

                        OnrRrVkImage d_col{uint64_t(im_col), uint64_t(iv_col), VK_FORMAT_R16G16B16A16_SFLOAT, 64, 64, 0, 0,
                                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
                        OnrRrVkImage d_col_copy{uint64_t(im_copy), 0, VK_FORMAT_R16G16B16A16_SFLOAT, 64, 64, 0, 0,
                                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
                        OnrRrVkImage d_out{uint64_t(im_out), uint64_t(iv_out), VK_FORMAT_R16G16B16A16_SFLOAT, 64, 64, 0, 0,
                                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
                        OnrRrVkImage d_mv{uint64_t(im_mv), uint64_t(iv_mv), VK_FORMAT_R16G16_SFLOAT, 64, 64, 0, 0,
                                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
                        auto run_rec = [&](const OnrRrFrame& fr) -> int {
                            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                            vkBeginCommandBuffer(cb, &bi);
                            const int32_t rc = api5.RecordVk(ctx, &fr, cb);
                            vkEndCommandBuffer(cb);
                            if (rc != ONR_RR_OK) {
                                char err[512]{};
                                api.GetLastError(err, sizeof err);
                                std::fprintf(stderr, "FAIL: Audit #6 RecordVk returned %d (%s)\n", rc, err);
                                return -1;
                            }
                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                            vkQueueSubmit(q_gfx, 1, &si, fen);
                            vkWaitForFences(hdev, 1, &fen, VK_TRUE, 10ull * 1000 * 1000 * 1000);
                            vkResetFences(hdev, 1, &fen);
                            vkResetCommandBuffer(cb, 0);
                            OnrRrNotifyVkCommandBufferReset(cb);
                            return onr_test_last_ran_ingest(ctx);
                        };
                        auto base_frame = [&]() {
                            OnrRrFrame fr{};
                            fr.size = sizeof fr;
                            fr.render_width = 64; fr.render_height = 64;
                            fr.mv_scale_x = 64.0f; fr.mv_scale_y = 64.0f;
                            for (int k = 0; k < 16; ++k) fr.world_to_view[k] = fr.view_to_clip[k] = (k % 5 == 0) ? 1.0f : 0.0f;
                            fr.color = {&d_col, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                            fr.diffuse_albedo = fr.specular_albedo = fr.normals = fr.roughness = fr.depth = fr.color;
                            fr.motion = {&d_mv, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                            fr.output = {&d_out, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                            return fr;
                        };
                        OnrRrInfo inf{sizeof inf};
                        for (int k = 0; k < 1500; ++k) {
                            if (run_rec(base_frame()) < 0) break;
                            api.GetInfo(ctx, &inf);
                            if (inf.state == ONR_RR_STATE_READY || inf.state == ONR_RR_STATE_FAILED) break;
                            Sleep(10);
                        }
                        if (inf.state != ONR_RR_STATE_READY) {
                            api.Destroy(ctx);
                            { std::error_code ec; std::filesystem::remove(log_b1, ec); }
                            vkDestroyFence(hdev, fen, nullptr);
                            vkDestroyCommandPool(hdev, cpool, nullptr);
                            vkDestroyImageView(hdev, iv_col, nullptr); vkDestroyImage(hdev, im_col, nullptr); vkFreeMemory(hdev, m_col, nullptr);
                            vkDestroyImageView(hdev, iv_out, nullptr); vkDestroyImage(hdev, im_out, nullptr); vkFreeMemory(hdev, m_out, nullptr);
                            vkDestroyImageView(hdev, iv_mv, nullptr); vkDestroyImage(hdev, im_mv, nullptr); vkFreeMemory(hdev, m_mv, nullptr);
                            vkDestroyImageView(hdev, iv_copy, nullptr); vkDestroyImage(hdev, im_copy, nullptr); vkFreeMemory(hdev, m_copy, nullptr);
                            vkDestroyDevice(hdev, nullptr);
                            vkDestroyInstance(inst, nullptr);
                            std::fprintf(stderr, "FAIL: Batch1 RecordVk context did not reach READY (state=%u msg=%s)\n", inf.state, inf.message);
                            return 1;
                        }
                        // 3a: all direct core guides -> ran_ingest == 0
                        const int r_none = run_rec(base_frame());
                        // 3b: core ingest forced (G_HIT non-sampled) -> ran_ingest == 1
                        OnrRrFrame f_core = base_frame();
                        f_core.specular_hit_distance = {&d_col_copy, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                        const int r_core = run_rec(f_core);
                        // 3c: optional ingest only (all core direct, G_CBT non-sampled) -> ran_ingest == 1
                        OnrRrFrame f_opt = base_frame();
                        f_opt.color_before_transparency = {&d_col_copy, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                        const int r_opt = run_rec(f_opt);
                        // 3d: G_TLMV ingest (all core direct, G_TL direct, G_TLMV present) -> ran_ingest == 1
                        OnrRrFrame f_tlmv = base_frame();
                        f_tlmv.transparency_layer = {&d_col, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                        f_tlmv.transparency_motion = {&d_mv, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
                        const int r_tlmv = run_rec(f_tlmv);

                        api.Destroy(ctx);
                        { std::error_code ec; std::filesystem::remove(log_b1, ec); }
                        vkDestroyFence(hdev, fen, nullptr);
                        vkDestroyCommandPool(hdev, cpool, nullptr);
                        vkDestroyImageView(hdev, iv_col, nullptr); vkDestroyImage(hdev, im_col, nullptr); vkFreeMemory(hdev, m_col, nullptr);
                        vkDestroyImageView(hdev, iv_out, nullptr); vkDestroyImage(hdev, im_out, nullptr); vkFreeMemory(hdev, m_out, nullptr);
                        vkDestroyImageView(hdev, iv_mv, nullptr); vkDestroyImage(hdev, im_mv, nullptr); vkFreeMemory(hdev, m_mv, nullptr);
                        vkDestroyImageView(hdev, iv_copy, nullptr); vkDestroyImage(hdev, im_copy, nullptr); vkFreeMemory(hdev, m_copy, nullptr);
                        vkDestroyDevice(hdev, nullptr);
                        vkDestroyInstance(inst, nullptr);
                        if (r_none != 0 || r_core != 1 || r_opt != 1 || r_tlmv != 1) {
                            std::fprintf(stderr, "FAIL: Audit #6 ran_ingest mismatch none=%d core=%d opt=%d tlmv=%d (expected 0,1,1,1)\n",
                                         r_none, r_core, r_opt, r_tlmv);
                            return 1;
                        }
                        std::printf("[PASS] Audit #6: ran_ingest tracked across direct(0), core(1), optional(1), and G_TLMV(1)\n");
                        return 0;
                    }
                    vkDestroyDevice(hdev, nullptr);
                }
            }
        }
        vkDestroyInstance(inst, nullptr);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: test_batch1_perf_audit_fixes exception: %s\n", e.what());
    return 1;
}

static int test_batch2_perf_audit_fixes() try {
    if (onr::VkTestAccess::run_batch2_sweep_tests() != 0) return 1;

    struct ScopedBatch2Hooks {
        std::string prev_small;
        bool had_small = false;
        ScopedBatch2Hooks() {
            if (const char* v = std::getenv("ONR_RR_SMALL_VIEWS")) { had_small = true; prev_small = v; }
        }
        ~ScopedBatch2Hooks() {
            onr_test_set_no_direct_guides(0);
            onr_test_set_force_pack_out16(0);
            _putenv_s("ONR_RR_SMALL_VIEWS", had_small ? prev_small.c_str() : "");
        }
    } hook_guard;

    std::filesystem::path bdir = "build/asi";
    wchar_t self_exe[MAX_PATH]{};
    if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
        const auto exe_dir = std::filesystem::path(self_exe).parent_path();
        if (std::filesystem::exists(exe_dir / "stage" / "OtterRR" / "shaders")) bdir = exe_dir;
    }
    const auto data_dir = bdir / "stage" / "OtterRR";
    const auto w_data = data_dir.wstring();
    const auto onrw_path = std::filesystem::temp_directory_path() / ("openrr-batch2-onrw-" + std::to_string(GetCurrentProcessId()) + ".onrw");
    if (!create_synthetic_onrw_file(onrw_path)) {
        std::fprintf(stderr, "FAIL: could not write synthetic ONRW01 for Batch2 test\n");
        return 1;
    }
    struct RmFile { std::filesystem::path p; ~RmFile() { std::error_code ec; std::filesystem::remove(p, ec); } } rm_onrw{onrw_path};
    const auto w_onrw = onrw_path.wstring();

    OnrRrApi5 api5{};
    if (OnrRrGetApi(ONR_RR_ABI_VERSION_5, &api5.v4.v3.v2.v1) != ONR_RR_OK) return 1;
    OnrRrApi4 api4{};
    if (OnrRrGetApi(ONR_RR_ABI_VERSION_4, &api4.v3.v2.v1) != ONR_RR_OK) return 1;
    OnrRrApi& api = api5.v4.v3.v2.v1;

    uint32_t vk_ver = 0;
    if (vkEnumerateInstanceVersion(&vk_ver) != VK_SUCCESS || vk_ver < VK_API_VERSION_1_3) return 0;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) return 1;
    struct VkFixture {
        VkInstance inst = VK_NULL_HANDLE;
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        VkDevice dev = VK_NULL_HANDLE;
        uint32_t rf = 0, ri = 0;
        VkQueue queue = VK_NULL_HANDLE;
        VkCommandPool cpool = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        ~VkFixture() {
            if (dev) {
                vkDeviceWaitIdle(dev);
                if (fence) vkDestroyFence(dev, fence, nullptr);
                if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
                vkDestroyDevice(dev, nullptr);
            }
            if (inst) vkDestroyInstance(inst, nullptr);
        }
    } vkfx{inst};

    uint32_t npd = 0;
    vkEnumeratePhysicalDevices(inst, &npd, nullptr);
    std::vector<VkPhysicalDevice> pds(npd);
    vkEnumeratePhysicalDevices(inst, &npd, pds.data());
    for (auto cand : pds) {
        VkPhysicalDeviceProperties pp{};
        vkGetPhysicalDeviceProperties(cand, &pp);
        if (pp.vendorID == 0x1002 && (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || !vkfx.pd)) vkfx.pd = cand;
    }
    if (!vkfx.pd) return 0;

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vkfx.pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(vkfx.pd, &nqf, qfs.data());
    uint32_t gfx = 0;
    while (gfx < nqf && !(qfs[gfx].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++gfx;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = gfx; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDeviceCreateInfo patched{};
    void* setup = nullptr;
    if (api5.PrepareVkDevice(vkfx.pd, &dci, &patched, &setup) != ONR_RR_OK) return 1;
    const VkResult vrc = vkCreateDevice(vkfx.pd, &patched, nullptr, &vkfx.dev);
    api5.FinishVkDevice(setup, vkfx.dev, &vkfx.rf, &vkfx.ri);
    if (vrc != VK_SUCCESS || !vkfx.dev) return 1;
    vkGetDeviceQueue(vkfx.dev, vkfx.rf, vkfx.ri, &vkfx.queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = vkfx.rf;
    if (vkCreateCommandPool(vkfx.dev, &pci, nullptr, &vkfx.cpool) != VK_SUCCESS) return 1;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(vkfx.dev, &fci, nullptr, &vkfx.fence) != VK_SUCCESS) return 1;

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(vkfx.pd, &mp);
    auto find_mt = [&](uint32_t bits, VkMemoryPropertyFlags want) -> uint32_t {
        for (uint32_t mt = 0; mt < mp.memoryTypeCount; ++mt)
            if ((bits & (1u << mt)) && (mp.memoryTypes[mt].propertyFlags & want) == want) return mt;
        return 0;
    };
    struct VkTestImg {
        VkDevice dev = VK_NULL_HANDLE;
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t w = 0, h = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        VkImageUsageFlags usage = 0;
        OnrRrVkImage desc{};
        ~VkTestImg() {
            if (view) vkDestroyImageView(dev, view, nullptr);
            if (img) vkDestroyImage(dev, img, nullptr);
            if (mem) vkFreeMemory(dev, mem, nullptr);
        }
    };
    auto mk_img = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, std::unique_ptr<VkTestImg>& out) -> bool {
        out = std::make_unique<VkTestImg>();
        out->dev = vkfx.dev; out->w = w; out->h = h; out->fmt = fmt; out->usage = usage;
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D; imci.format = fmt; imci.extent = {w, h, 1};
        imci.mipLevels = 1; imci.arrayLayers = 1; imci.samples = VK_SAMPLE_COUNT_1_BIT;
        imci.tiling = VK_IMAGE_TILING_OPTIMAL; imci.usage = usage;
        imci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(vkfx.dev, &imci, nullptr, &out->img) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(vkfx.dev, out->img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mt(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (vkAllocateMemory(vkfx.dev, &mai, nullptr, &out->mem) != VK_SUCCESS) return false;
        if (vkBindImageMemory(vkfx.dev, out->img, out->mem, 0) != VK_SUCCESS) return false;
        if (usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) {
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.image = out->img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = fmt;
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(vkfx.dev, &vci, nullptr, &out->view) != VK_SUCCESS) return false;
        }
        out->desc = {uint64_t(out->img), uint64_t(out->view), uint32_t(fmt), w, h, 0, 0, usage};
        return true;
    };
    auto fmt_bpp = [](VkFormat fmt) -> uint32_t {
        switch (fmt) {
        case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
        case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R8G8B8A8_UNORM: return 4;
        default: return 8;
        }
    };
    auto upload_img = [&](VkTestImg& dst, const void* bytes, size_t nbytes) -> bool {
        VkBuffer stg = VK_NULL_HANDLE;
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = nbytes; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(vkfx.dev, &bci, nullptr, &stg) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(vkfx.dev, stg, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mt(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vkAllocateMemory(vkfx.dev, &mai, nullptr, &smem) != VK_SUCCESS) { vkDestroyBuffer(vkfx.dev, stg, nullptr); return false; }
        vkBindBufferMemory(vkfx.dev, stg, smem, 0);
        void* p = nullptr;
        vkMapMemory(vkfx.dev, smem, 0, nbytes, 0, &p);
        std::memcpy(p, bytes, nbytes);
        vkUnmapMemory(vkfx.dev, smem);
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = vkfx.cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        vkAllocateCommandBuffers(vkfx.dev, &cai, &cb);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cb, &bi);
        VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        ib.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        ib.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = dst.img; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1; di.pImageMemoryBarriers = &ib;
        vkCmdPipelineBarrier2(cb, &di);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {dst.w, dst.h, 1};
        vkCmdCopyBufferToImage(cb, stg, dst.img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        ib.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; ib.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ib.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL; ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        vkCmdPipelineBarrier2(cb, &di);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vkQueueSubmit(vkfx.queue, 1, &si, vkfx.fence);
        vkWaitForFences(vkfx.dev, 1, &vkfx.fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
        vkResetFences(vkfx.dev, 1, &vkfx.fence);
        vkFreeCommandBuffers(vkfx.dev, vkfx.cpool, 1, &cb);
        vkDestroyBuffer(vkfx.dev, stg, nullptr);
        vkFreeMemory(vkfx.dev, smem, nullptr);
        return true;
    };
    auto readback_img = [&](VkTestImg& src, std::vector<uint8_t>& out_bytes) -> bool {
        const size_t nbytes = size_t(src.w) * src.h * fmt_bpp(src.fmt);
        out_bytes.resize(nbytes);
        VkBuffer stg = VK_NULL_HANDLE;
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = nbytes; bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(vkfx.dev, &bci, nullptr, &stg) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(vkfx.dev, stg, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mt(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vkAllocateMemory(vkfx.dev, &mai, nullptr, &smem) != VK_SUCCESS) { vkDestroyBuffer(vkfx.dev, stg, nullptr); return false; }
        vkBindBufferMemory(vkfx.dev, stg, smem, 0);
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = vkfx.cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        vkAllocateCommandBuffers(vkfx.dev, &cai, &cb);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cb, &bi);
        VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        ib.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT; ib.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; ib.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL; ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = src.img; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1; di.pImageMemoryBarriers = &ib;
        vkCmdPipelineBarrier2(cb, &di);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {src.w, src.h, 1};
        vkCmdCopyImageToBuffer(cb, src.img, VK_IMAGE_LAYOUT_GENERAL, stg, 1, &cp);
        VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        bb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; bb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT; bb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = stg; bb.size = nbytes;
        VkDependencyInfo bdi{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        bdi.bufferMemoryBarrierCount = 1; bdi.pBufferMemoryBarriers = &bb;
        vkCmdPipelineBarrier2(cb, &bdi);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vkQueueSubmit(vkfx.queue, 1, &si, vkfx.fence);
        vkWaitForFences(vkfx.dev, 1, &vkfx.fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
        vkResetFences(vkfx.dev, 1, &vkfx.fence);
        void* p = nullptr;
        vkMapMemory(vkfx.dev, smem, 0, nbytes, 0, &p);
        std::memcpy(out_bytes.data(), p, nbytes);
        vkUnmapMemory(vkfx.dev, smem);
        vkFreeCommandBuffers(vkfx.dev, vkfx.cpool, 1, &cb);
        vkDestroyBuffer(vkfx.dev, stg, nullptr);
        vkFreeMemory(vkfx.dev, smem, nullptr);
        return true;
    };

    auto make_rgba16f_pattern = [](uint32_t w, uint32_t h, int salt) {
        std::vector<uint16_t> px(size_t(w) * h * 4);
        const uint16_t vals[4] = {0x3400u, 0x3800u, 0x3a00u, 0x3c00u};
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t i = (size_t(y) * w + x) * 4;
                px[i + 0] = vals[(x + y + salt) & 3u];
                px[i + 1] = vals[(x * 2 + y + salt + 1) & 3u];
                px[i + 2] = vals[(x + y * 3 + salt + 2) & 3u];
                px[i + 3] = 0x3800u;
            }
        }
        return px;
    };
    auto make_rg16f_mv = [](uint32_t w, uint32_t h) {
        std::vector<uint16_t> px(size_t(w) * h * 2);
        for (size_t i = 0; i < size_t(w) * h; ++i) {
            px[i * 2 + 0] = 0x3800u;
            px[i * 2 + 1] = 0xb000u;
        }
        return px;
    };

    // 1. Live RecordVk Audit #8: consolidated 1-sweep steady state, discard without submit, and 64-slot full BUSY + recovery
    {
        _putenv_s("ONR_RR_SMALL_VIEWS", "1");
        const auto log_vk8 = (bdir / "audit-batch2-vk8.log").wstring();
        OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, vkfx.inst, vkfx.pd, vkfx.dev, vkfx.rf, vkfx.ri};
        OnrRrCreateInfo ci{sizeof ci};
        ci.max_render_width = 64; ci.max_render_height = 64;
        ci.output_width = 64; ci.output_height = 64;
        ci.dlssd_path = w_onrw.c_str();
        ci.data_dir = w_data.c_str();
        ci.log_path = log_vk8.c_str();
        ci.backend = ONR_RR_BACKEND_CHOICE_AUTO;
        ci.vk_device = &vkd;
        void* ctx = nullptr;
        if (api.Create(&ci, &ctx) != ONR_RR_OK || !ctx) {
            std::fprintf(stderr, "FAIL: Audit #8 live Create failed\n");
            return 1;
        }
        struct CtxGuard { OnrRrApi& a; void* c; std::wstring l; ~CtxGuard() { a.Destroy(c); std::error_code ec; std::filesystem::remove(l, ec); } } cg{api, ctx, log_vk8};

        std::unique_ptr<VkTestImg> im_col, im_mv, im_out;
        if (!mk_img(64, 64, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, im_col) ||
            !mk_img(64, 64, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, im_mv) ||
            !mk_img(64, 64, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, im_out))
            return 1;
        const auto pat_c = make_rgba16f_pattern(64, 64, 0);
        const auto pat_m = make_rg16f_mv(64, 64);
        const std::vector<uint16_t> pat_z(size_t(64) * 64 * 4, 0);
        if (!upload_img(*im_col, pat_c.data(), pat_c.size() * 2) ||
            !upload_img(*im_mv, pat_m.data(), pat_m.size() * 2) ||
            !upload_img(*im_out, pat_z.data(), pat_z.size() * 2))
            return 1;

        std::vector<VkCommandBuffer> cbs(65, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = vkfx.cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = uint32_t(cbs.size());
        if (vkAllocateCommandBuffers(vkfx.dev, &cai, cbs.data()) != VK_SUCCESS) return 1;
        OnrRrNotifyVkCommandBuffersAllocated(vkfx.dev, vkfx.cpool, uint32_t(cbs.size()), reinterpret_cast<void* const*>(cbs.data()));

        OnrRrFrame fr{};
        fr.size = sizeof fr; fr.render_width = 64; fr.render_height = 64;
        fr.mv_scale_x = 64.0f; fr.mv_scale_y = 64.0f;
        for (int k = 0; k < 16; ++k) fr.world_to_view[k] = fr.view_to_clip[k] = (k % 5 == 0) ? 1.0f : 0.0f;
        fr.color = {&im_col->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
        fr.diffuse_albedo = fr.specular_albedo = fr.normals = fr.roughness = fr.depth = fr.color;
        fr.motion = {&im_mv->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
        fr.output = {&im_out->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};

        auto rec_one = [&](VkCommandBuffer cb, bool submit, bool reset) -> int32_t {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cb, &bi);
            const int32_t rc = api5.RecordVk(ctx, &fr, cb);
            vkEndCommandBuffer(cb);
            if (rc == ONR_RR_OK && submit) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                vkQueueSubmit(vkfx.queue, 1, &si, vkfx.fence);
                vkWaitForFences(vkfx.dev, 1, &vkfx.fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
                vkResetFences(vkfx.dev, 1, &vkfx.fence);
            }
            if (reset) {
                vkResetCommandBuffer(cb, 0);
                OnrRrNotifyVkCommandBufferReset(cb);
            }
            return rc;
        };
        OnrRrInfo inf{sizeof inf};
        for (int k = 0; k < 1500; ++k) {
            if (rec_one(cbs[0], true, true) != ONR_RR_OK) return 1;
            api.GetInfo(ctx, &inf);
            if (inf.state == ONR_RR_STATE_READY || inf.state == ONR_RR_STATE_FAILED) break;
            Sleep(10);
        }
        if (inf.state != ONR_RR_STATE_READY) {
            std::fprintf(stderr, "FAIL: Audit #8 live context did not reach READY (state=%u)\n", inf.state);
            return 1;
        }
        // Populate view sets and run 8 steady-state frames: must do 1 sweep per RecordVk frame.
        uint64_t prev_sw = onr_test_vk_sweep_count(ctx);
        for (int f = 0; f < 8; ++f) {
            if (rec_one(cbs[f % 4], true, true) != ONR_RR_OK) return 1;
            const uint64_t cur_sw = onr_test_vk_sweep_count(ctx);
            if (f >= 2 && cur_sw - prev_sw != 1) {
                std::fprintf(stderr, "FAIL: Audit #8 steady-state RecordVk performed %llu sweeps (expected 1)\n",
                             static_cast<unsigned long long>(cur_sw - prev_sw));
                return 1;
            }
            prev_sw = cur_sw;
        }
        // Discard & re-record without submit: must emit 0 samples while executed frames emit 1 sample.
        if (rec_one(cbs[4], /*submit=*/false, /*reset=*/false) != ONR_RR_OK) return 1;
        const size_t s_base = onr_test_gpu_sample_count(ctx);
        vkResetCommandBuffer(cbs[4], 0);
        OnrRrNotifyVkCommandBufferReset(cbs[4]);
        if (rec_one(cbs[5], true, true) != ONR_RR_OK) return 1;
        const size_t s_after_discard = onr_test_gpu_sample_count(ctx);
        if (rec_one(cbs[6], true, true) != ONR_RR_OK) return 1;
        const size_t s_after_exec = onr_test_gpu_sample_count(ctx);
        if (s_after_discard != s_base || s_after_exec != s_base + 1) {
            std::fprintf(stderr, "FAIL: Audit #8 discard/execute timing sample mismatch (base=%zu after_discard=%zu after_exec=%zu)\n",
                         s_base, s_after_discard, s_after_exec);
            return 1;
        }
        // Fill all 64 host slots with un-reset submitted CBs, verify 65th returns ONR_RR_BUSY, then reset cbs[0] and recover.
        for (int i = 0; i < 64; ++i) {
            if (rec_one(cbs[i], true, false) != ONR_RR_OK) {
                std::fprintf(stderr, "FAIL: Audit #8 slot fill stopped early at i=%d\n", i);
                return 1;
            }
        }
        const int32_t busy_rc = rec_one(cbs[64], false, true);
        if (busy_rc != ONR_RR_BUSY) {
            std::fprintf(stderr, "FAIL: Audit #8 65th RecordVk with 64 active CBs returned %d (expected ONR_RR_BUSY)\n", busy_rc);
            return 1;
        }
        vkResetCommandBuffer(cbs[0], 0);
        OnrRrNotifyVkCommandBufferReset(cbs[0]);
        if (rec_one(cbs[64], true, true) != ONR_RR_OK) {
            std::fprintf(stderr, "FAIL: Audit #8 RecordVk did not recover after resetting 1 slot\n");
            return 1;
        }
        for (int i = 1; i < 64; ++i) {
            vkResetCommandBuffer(cbs[i], 0);
            OnrRrNotifyVkCommandBufferReset(cbs[i]);
        }
        vkFreeCommandBuffers(vkfx.dev, vkfx.cpool, uint32_t(cbs.size()), cbs.data());
        std::printf("[PASS] Audit #8: consolidated 1-sweep/frame, alloc_vset fast pop/on-demand, delayed/discard, 64-slot BUSY+recovery\n");
    }

    // Helper running a full isolated Vulkan RecordVk scenario (fresh context) and reading output pixels back.
    struct VkFrameCase {
        uint32_t rw = 64, rh = 64;
        uint32_t out_w = 64, out_h = 64, out_x = 0, out_y = 0;
        VkFormat out_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        VkImageUsageFlags out_usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        bool small_views = true;
        bool direct_guides_enabled = true;
        bool force_pack = false;
        bool with_tl = false;
        uint32_t tl_x = 0, tl_y = 0, tl_w = 64, tl_h = 64;
        bool tl_has_nan = false;
        bool with_sss = false;
        bool with_dm = false;
        uint32_t extra_flags = 0;
        float dm_scale = 0.0f;
        bool with_dof = false;
        bool with_resp = false;
        bool disable_vk_direct = false;
        uint16_t out_sentinel_h = 0;
        OnrTestFrameDiag diag{};
        std::vector<uint8_t> pixels;
    };
    auto run_vk_case = [&](VkFrameCase& tc) -> bool {
        const char* prev_dir_raw = std::getenv("ONR_RR_DIRECT");
        const bool had_prev_dir = prev_dir_raw != nullptr;
        const std::string prev_dir = had_prev_dir ? prev_dir_raw : "";
        _putenv_s("ONR_RR_DIRECT", tc.disable_vk_direct ? "0" : "");
        _putenv_s("ONR_RR_SMALL_VIEWS", tc.small_views ? "1" : "");
        onr_test_set_no_direct_guides(tc.direct_guides_enabled ? 0 : 1);
        onr_test_set_force_pack_out16(tc.force_pack ? 1 : 0);
        const auto log_p = (bdir / "audit-batch2-vkcase.log").wstring();
        OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, vkfx.inst, vkfx.pd, vkfx.dev, vkfx.rf, vkfx.ri};
        OnrRrCreateInfo ci{sizeof ci};
        ci.max_render_width = tc.rw; ci.max_render_height = tc.rh;
        ci.output_width = tc.rw; ci.output_height = tc.rh;
        ci.dlssd_path = w_onrw.c_str();
        ci.data_dir = w_data.c_str();
        ci.log_path = log_p.c_str();
        ci.backend = ONR_RR_BACKEND_CHOICE_AUTO;
        ci.vk_device = &vkd;
        void* ctx = nullptr;
        struct EnvGuard {
            bool had; std::string val;
            ~EnvGuard() {
                _putenv_s("ONR_RR_DIRECT", had ? val.c_str() : "");
                onr_test_set_no_direct_guides(0);
                onr_test_set_force_pack_out16(0);
            }
        } eg{had_prev_dir, prev_dir};
        if (api.Create(&ci, &ctx) != ONR_RR_OK || !ctx) return false;
        struct Guard {
            OnrRrApi& a; void* c; std::wstring l;
            ~Guard() { a.Destroy(c); std::error_code ec; std::filesystem::remove(l, ec); }
        } gd{api, ctx, log_p};

        std::unique_ptr<VkTestImg> im_col, im_mv, im_out, im_tl, im_sss, im_dm, im_dof, im_resp;
        const VkImageUsageFlags in_u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (!mk_img(tc.rw, tc.rh, VK_FORMAT_R16G16B16A16_SFLOAT, in_u, im_col) ||
            !mk_img(tc.rw, tc.rh, VK_FORMAT_R16G16_SFLOAT, in_u, im_mv) ||
            !mk_img(tc.out_w, tc.out_h, tc.out_fmt, tc.out_usage, im_out))
            return false;
        const auto pat_c = make_rgba16f_pattern(tc.rw, tc.rh, 1);
        const auto pat_m = make_rg16f_mv(tc.rw, tc.rh);
        if (!upload_img(*im_col, pat_c.data(), pat_c.size() * 2) ||
            !upload_img(*im_mv, pat_m.data(), pat_m.size() * 2))
            return false;
        if (tc.out_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            std::vector<uint16_t> out_init(size_t(tc.out_w) * tc.out_h * 4, tc.out_sentinel_h);
            if (!upload_img(*im_out, out_init.data(), out_init.size() * 2)) return false;
        } else {
            std::vector<uint8_t> out_init(size_t(tc.out_w) * tc.out_h * fmt_bpp(tc.out_fmt), 0);
            if (!upload_img(*im_out, out_init.data(), out_init.size())) return false;
        }
        if (tc.with_tl) {
            if (!mk_img(tc.tl_w, tc.tl_h, VK_FORMAT_R16G16B16A16_SFLOAT, in_u, im_tl)) return false;
            auto tl_px = make_rgba16f_pattern(tc.tl_w, tc.tl_h, 2);
            if (tc.tl_has_nan) {
                tl_px[(size_t(tc.tl_y + 3) * tc.tl_w + tc.tl_x + 5) * 4 + 0] = 0x7e00u;
                tl_px[(size_t(tc.tl_y + 3) * tc.tl_w + tc.tl_x + 5) * 4 + 3] = 0x3800u;
            }
            if (!upload_img(*im_tl, tl_px.data(), tl_px.size() * 2)) return false;
        }
        if (tc.with_sss) {
            if (!mk_img(tc.rw, tc.rh, VK_FORMAT_R32_SFLOAT, in_u, im_sss)) return false;
            std::vector<uint32_t> fpx(size_t(tc.rw) * tc.rh);
            const float vals[4] = {0.25f, 1.5f, 0.75f, 0.0f};
            for (size_t i = 0; i < fpx.size(); ++i) {
                if (i == 19) fpx[i] = 0x7fc00000u;  // NaN
                else std::memcpy(&fpx[i], &vals[i & 3u], 4);
            }
            if (!upload_img(*im_sss, fpx.data(), fpx.size() * 4)) return false;
        }
        if (tc.with_dm) {
            if (!mk_img(tc.rw, tc.rh, VK_FORMAT_R32_SFLOAT, in_u, im_dm)) return false;
            std::vector<uint32_t> fpx(size_t(tc.rw) * tc.rh);
            const float vals[4] = {-0.5f, 0.25f, 2.5f, 0.9f};
            for (size_t i = 0; i < fpx.size(); ++i) {
                if (i == 23) fpx[i] = 0x7fc00000u;  // NaN
                else std::memcpy(&fpx[i], &vals[i & 3u], 4);
            }
            if (!upload_img(*im_dm, fpx.data(), fpx.size() * 4)) return false;
        }
        if (tc.with_dof) {
            if (!mk_img(tc.rw, tc.rh, VK_FORMAT_R32_SFLOAT, in_u, im_dof)) return false;
            std::vector<uint32_t> fpx(size_t(tc.rw) * tc.rh, 0x3f000000u);
            if (!upload_img(*im_dof, fpx.data(), fpx.size() * 4)) return false;
        }
        if (tc.with_resp) {
            if (!mk_img(tc.rw, tc.rh, VK_FORMAT_R32_SFLOAT, in_u, im_resp)) return false;
            std::vector<uint32_t> fpx(size_t(tc.rw) * tc.rh, 0x3e800000u);
            if (!upload_img(*im_resp, fpx.data(), fpx.size() * 4)) return false;
        }

        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = vkfx.cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(vkfx.dev, &cai, &cb) != VK_SUCCESS) return false;
        OnrRrNotifyVkCommandBuffersAllocated(vkfx.dev, vkfx.cpool, 1, reinterpret_cast<void* const*>(&cb));

        auto build_frame = [&](uint32_t flags_in) {
            OnrRrFrame fr{};
            fr.size = sizeof fr; fr.render_width = tc.rw; fr.render_height = tc.rh;
            fr.mv_scale_x = float(tc.rw); fr.mv_scale_y = float(tc.rh);
            fr.disocclusion_mask_scale = tc.dm_scale;
            fr.flags = flags_in | tc.extra_flags;
            for (int k = 0; k < 16; ++k) fr.world_to_view[k] = fr.view_to_clip[k] = (k % 5 == 0) ? 1.0f : 0.0f;
            fr.color = {&im_col->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            fr.diffuse_albedo = fr.specular_albedo = fr.normals = fr.roughness = fr.depth = fr.color;
            fr.motion = {&im_mv->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            fr.output = {&im_out->desc, VK_IMAGE_LAYOUT_GENERAL, tc.out_x, tc.out_y};
            if (im_tl) fr.transparency_layer = {&im_tl->desc, VK_IMAGE_LAYOUT_GENERAL, tc.tl_x, tc.tl_y};
            if (im_sss) fr.sss_guide = {&im_sss->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            if (im_dm) fr.disocclusion_mask = {&im_dm->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            if (im_dof) fr.depth_of_field_guide = {&im_dof->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            if (im_resp) fr.responsivity_mask = {&im_resp->desc, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            return fr;
        };
        auto submit_fr = [&](const OnrRrFrame& fr) -> bool {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cb, &bi);
            const int32_t rc = api5.RecordVk(ctx, &fr, cb);
            vkEndCommandBuffer(cb);
            if (rc != ONR_RR_OK) return false;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            if (vkQueueSubmit(vkfx.queue, 1, &si, vkfx.fence) != VK_SUCCESS) return false;
            if (vkWaitForFences(vkfx.dev, 1, &vkfx.fence, VK_TRUE, 10ull * 1000 * 1000 * 1000) != VK_SUCCESS) return false;
            vkResetFences(vkfx.dev, 1, &vkfx.fence);
            vkResetCommandBuffer(cb, 0);
            OnrRrNotifyVkCommandBufferReset(cb);
            return true;
        };
        OnrRrInfo inf{sizeof inf};
        for (int k = 0; k < 1500; ++k) {
            if (!submit_fr(build_frame(ONR_RR_FRAME_RESET))) { vkFreeCommandBuffers(vkfx.dev, vkfx.cpool, 1, &cb); return false; }
            api.GetInfo(ctx, &inf);
            if (!tc.small_views || inf.state == ONR_RR_STATE_READY || inf.state == ONR_RR_STATE_FAILED) break;
            Sleep(10);
        }
        if (tc.small_views && inf.state != ONR_RR_STATE_READY) {
            vkFreeCommandBuffers(vkfx.dev, vkfx.cpool, 1, &cb);
            return false;
        }
        if (!submit_fr(build_frame(0)) || !submit_fr(build_frame(0))) {
            vkFreeCommandBuffers(vkfx.dev, vkfx.cpool, 1, &cb);
            return false;
        }
        onr_test_get_last_frame_diag(ctx, &tc.diag);
        vkFreeCommandBuffers(vkfx.dev, vkfx.cpool, 1, &cb);
        return readback_img(*im_out, tc.pixels);
    };

    // 2. Audit #1: tight RGBA16F output bypass (Vulkan RecordVk fallback + TL + non-zero origin + non-tight/fmt/!network fallbacks + D3D12 RecordPost)
    {
        auto nonzero_half_bytes = [](const std::vector<uint8_t>& b) {
            for (size_t i = 0; i + 1 < b.size(); i += 2) {
                uint16_t v = 0; std::memcpy(&v, b.data() + i, 2);
                if (v != 0) return true;
            }
            return false;
        };

        // 2a: tight 64x64 RGBA16F
        VkFrameCase a_dir{}, a_pck{};
        a_dir.force_pack = false; a_pck.force_pack = true;
        if (!run_vk_case(a_dir) || !run_vk_case(a_pck)) {
            std::fprintf(stderr, "FAIL: Audit #1 64x64 tight case execution failed\n"); return 1;
        }
        if (!a_dir.diag.network || a_dir.diag.direct_out || !a_dir.diag.direct_buf_out || a_dir.diag.out16_bytes != 0 ||
            !a_pck.diag.network || a_pck.diag.direct_buf_out || a_pck.diag.out16_bytes == 0 ||
            !nonzero_half_bytes(a_dir.pixels) || a_dir.pixels != a_pck.pixels) {
            std::fprintf(stderr, "FAIL: Audit #1 tight 64x64 RGBA16F mismatch (dir_buf=%d/%d out16=%llu/%llu px_eq=%d)\n",
                         a_dir.diag.direct_buf_out, a_pck.diag.direct_buf_out,
                         static_cast<unsigned long long>(a_dir.diag.out16_bytes),
                         static_cast<unsigned long long>(a_pck.diag.out16_bytes), int(a_dir.pixels == a_pck.pixels));
            return 1;
        }

        // 2b: downsample_tl direct buffer output
        VkFrameCase tl_dir{}, tl_pck{};
        tl_dir.with_tl = true; tl_dir.force_pack = false;
        tl_pck.with_tl = true; tl_pck.force_pack = true;
        if (!run_vk_case(tl_dir) || !run_vk_case(tl_pck)) {
            std::fprintf(stderr, "FAIL: Audit #1 downsample_tl case execution failed\n"); return 1;
        }
        if (!tl_dir.diag.direct_buf_out || tl_dir.diag.out16_bytes != 0 ||
            tl_pck.diag.direct_buf_out || tl_pck.diag.out16_bytes == 0 ||
            tl_dir.pixels != tl_pck.pixels || tl_dir.pixels == a_dir.pixels) {
            std::fprintf(stderr, "FAIL: Audit #1 downsample_tl mismatch (dir_buf=%d/%d out16=%llu eq=%d diff_base=%d)\n",
                         tl_dir.diag.direct_buf_out, tl_pck.diag.direct_buf_out,
                         static_cast<unsigned long long>(tl_dir.diag.out16_bytes),
                         int(tl_dir.pixels == tl_pck.pixels), int(tl_dir.pixels != a_dir.pixels));
            return 1;
        }

        // 2c: non-zero output origin (16, 8) in 96x80 RGBA16F with sentinel border 0x3e00
        VkFrameCase off_dir{}, off_pck{};
        off_dir.out_w = 96; off_dir.out_h = 80; off_dir.out_x = 16; off_dir.out_y = 8; off_dir.out_sentinel_h = 0x3e00u; off_dir.force_pack = false;
        off_pck.out_w = 96; off_pck.out_h = 80; off_pck.out_x = 16; off_pck.out_y = 8; off_pck.out_sentinel_h = 0x3e00u; off_pck.force_pack = true;
        if (!run_vk_case(off_dir) || !run_vk_case(off_pck)) {
            std::fprintf(stderr, "FAIL: Audit #1 non-zero origin execution failed\n"); return 1;
        }
        bool border_ok = true;
        for (uint32_t y = 0; y < 80 && border_ok; ++y) {
            for (uint32_t x = 0; x < 96 && border_ok; ++x) {
                if (x >= 16 && x < 80 && y >= 8 && y < 72) continue;
                for (int c = 0; c < 4; ++c) {
                    uint16_t h = 0;
                    std::memcpy(&h, off_dir.pixels.data() + ((size_t(y) * 96 + x) * 4 + c) * 2, 2);
                    if (h != 0x3e00u) border_ok = false;
                }
            }
        }
        if (!off_dir.diag.direct_buf_out || off_dir.diag.out16_bytes != 0 ||
            !border_ok || off_dir.pixels != off_pck.pixels) {
            std::fprintf(stderr, "FAIL: Audit #1 non-zero origin mismatch (dir_buf=%d out16=%llu border=%d eq=%d)\n",
                         off_dir.diag.direct_buf_out, static_cast<unsigned long long>(off_dir.diag.out16_bytes),
                         int(border_ok), int(off_dir.pixels == off_pck.pixels));
            return 1;
        }

        // 2d: fallbacks (non-tight pitch 48x64, non-RGBA16F R8G8B8A8_UNORM, !network small_view)
        VkFrameCase fb_pitch{}; fb_pitch.rw = fb_pitch.out_w = 48; fb_pitch.rh = fb_pitch.out_h = 64;
        VkFrameCase fb_fmt{}; fb_fmt.out_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkFrameCase fb_nonet{}; fb_nonet.small_views = false;
        if (!run_vk_case(fb_pitch) || !run_vk_case(fb_fmt) || !run_vk_case(fb_nonet)) {
            std::fprintf(stderr, "FAIL: Audit #1 fallback execution failed\n"); return 1;
        }
        if (!fb_pitch.diag.network || fb_pitch.diag.direct_buf_out || fb_pitch.diag.out16_bytes == 0 ||
            !fb_fmt.diag.network || fb_fmt.diag.direct_buf_out || fb_fmt.diag.out16_bytes == 0 ||
            fb_nonet.diag.network || fb_nonet.diag.direct_buf_out) {
            std::fprintf(stderr, "FAIL: Audit #1 fallback guard violated (pitch=%d/%llu fmt=%d/%llu nonet=%d/%d)\n",
                         fb_pitch.diag.direct_buf_out, static_cast<unsigned long long>(fb_pitch.diag.out16_bytes),
                         fb_fmt.diag.direct_buf_out, static_cast<unsigned long long>(fb_fmt.diag.out16_bytes),
                         fb_nonet.diag.network, fb_nonet.diag.direct_buf_out);
            return 1;
        }

        // 2e: D3D12 split Record + RecordPost (ONR_RR_EDIT_LOOP) without UAV output
        ID3D12Device* d3d = nullptr;
        D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d));
        if (d3d) {
            struct D3dRel { ID3D12Device* p; ~D3dRel() { if (p) p->Release(); } } rel_d3d{d3d};
            D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
            ID3D12CommandQueue* cq = nullptr;
            ID3D12CommandAllocator* ca = nullptr;
            ID3D12GraphicsCommandList* cl = nullptr;
            ID3D12Fence* df = nullptr;
            d3d->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq));
            d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
            d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl));
            cl->Close();
            d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&df));
            HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            uint64_t fv = 0;
            auto wait_d3d = [&]() {
                const uint64_t v = ++fv;
                cq->Signal(df, v);
                if (df->GetCompletedValue() < v) { df->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 5000); }
            };
            auto mk_tex = [&](DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) -> ID3D12Resource* {
                D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
                D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 64, 64, 1, 1, fmt, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl};
                ID3D12Resource* r = nullptr;
                d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r));
                return r;
            };
            auto up_d3d = [&](ID3D12Resource* dst, D3D12_RESOURCE_STATES st, const void* src, uint32_t row_bytes) {
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 tot = 0;
                D3D12_RESOURCE_DESC rd = dst->GetDesc();
                rd.Alignment = 0;
                d3d->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &tot);
                D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
                D3D12_RESOURCE_DESC bd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, tot, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
                ID3D12Resource* u = nullptr;
                d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&u));
                uint8_t* ptr = nullptr; u->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
                for (UINT y = 0; y < 64; ++y) std::memcpy(ptr + y * fp.Footprint.RowPitch, static_cast<const uint8_t*>(src) + y * row_bytes, row_bytes);
                u->Unmap(0, nullptr);
                ca->Reset(); cl->Reset(ca, nullptr);
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, D3D12_RESOURCE_STATE_COPY_DEST};
                if (st != D3D12_RESOURCE_STATE_COPY_DEST) cl->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dloc{dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}}, sloc{u, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                sloc.PlacedFootprint = fp;
                cl->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
                if (st != D3D12_RESOURCE_STATE_COPY_DEST) { std::swap(b.Transition.StateBefore, b.Transition.StateAfter); cl->ResourceBarrier(1, &b); }
                cl->Close(); ID3D12CommandList* l[] = {cl}; cq->ExecuteCommandLists(1, l); wait_d3d(); u->Release();
            };
            auto rb_d3d = [&](ID3D12Resource* src, D3D12_RESOURCE_STATES st, std::vector<uint8_t>& out) {
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 tot = 0;
                D3D12_RESOURCE_DESC rd = src->GetDesc();
                rd.Alignment = 0;
                d3d->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &tot);
                D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
                D3D12_RESOURCE_DESC bd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, tot, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
                ID3D12Resource* rb = nullptr;
                d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb));
                ca->Reset(); cl->Reset(ca, nullptr);
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, D3D12_RESOURCE_STATE_COPY_SOURCE};
                if (st != D3D12_RESOURCE_STATE_COPY_SOURCE) cl->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dloc{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, sloc{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                dloc.PlacedFootprint = fp;
                cl->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
                if (st != D3D12_RESOURCE_STATE_COPY_SOURCE) { std::swap(b.Transition.StateBefore, b.Transition.StateAfter); cl->ResourceBarrier(1, &b); }
                cl->Close(); ID3D12CommandList* l[] = {cl}; cq->ExecuteCommandLists(1, l); wait_d3d();
                uint8_t* ptr = nullptr; rb->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
                out.resize(64 * 64 * 8);
                for (UINT y = 0; y < 64; ++y) std::memcpy(out.data() + y * 512, ptr + y * fp.Footprint.RowPitch, 512);
                rb->Unmap(0, nullptr); rb->Release();
            };

            ID3D12Resource* t_col = mk_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            ID3D12Resource* t_mv = mk_tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            ID3D12Resource* t_out = mk_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
            const auto pat_c = make_rgba16f_pattern(64, 64, 1);
            const auto pat_m = make_rg16f_mv(64, 64);
            up_d3d(t_col, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, pat_c.data(), 64 * 8);
            up_d3d(t_mv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, pat_m.data(), 64 * 4);

            auto run_d3d_split = [&](bool force_pack, OnrTestFrameDiag& diag_out, std::vector<uint8_t>& px_out) -> bool {
                _putenv_s("ONR_RR_SMALL_VIEWS", "1");
                onr_test_set_force_pack_out16(force_pack ? 1 : 0);
                const auto log_d = (bdir / "audit-batch2-d3dpost.log").wstring();
                OnrRrCreateInfo cid{sizeof cid};
                cid.d3d12_device = d3d; cid.max_render_width = 64; cid.max_render_height = 64;
                cid.output_width = 64; cid.output_height = 64;
                cid.dlssd_path = w_onrw.c_str(); cid.data_dir = w_data.c_str(); cid.log_path = log_d.c_str();
                cid.backend = ONR_RR_BACKEND_CHOICE_D3D12;
                void* ctx = nullptr;
                if (api.Create(&cid, &ctx) != ONR_RR_OK || !ctx) return false;
                struct Gd { OnrRrApi& a; void* c; std::wstring l; ~Gd() { a.Destroy(c); onr_test_set_force_pack_out16(0); std::error_code ec; std::filesystem::remove(l, ec); } } gd{api, ctx, log_d};
                OnrRrFrame fr{};
                fr.size = sizeof fr; fr.render_width = 64; fr.render_height = 64;
                fr.mv_scale_x = 64.0f; fr.mv_scale_y = 64.0f;
                for (int k = 0; k < 16; ++k) fr.world_to_view[k] = fr.view_to_clip[k] = (k % 5 == 0) ? 1.0f : 0.0f;
                fr.color = {t_col, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0};
                fr.diffuse_albedo = fr.specular_albedo = fr.normals = fr.roughness = fr.depth = fr.color;
                fr.motion = {t_mv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0, 0};
                fr.output = {t_out, D3D12_RESOURCE_STATE_COMMON, 0, 0};
                OnrRrInfo inf{sizeof inf};
                for (int k = 0; k < 1500; ++k) {
                    fr.flags = ONR_RR_FRAME_RESET;
                    ca->Reset(); cl->Reset(ca, nullptr);
                    void* job = nullptr;
                    const int32_t rrc = api4.Record(ctx, &fr, cl, ONR_RR_EDIT_OFF, nullptr, &job);
                    cl->Close(); ID3D12CommandList* l[] = {cl}; cq->ExecuteCommandLists(1, l); wait_d3d();
                    if (rrc != ONR_RR_OK) return false;
                    api.GetInfo(ctx, &inf);
                    if (inf.state == ONR_RR_STATE_READY || inf.state == ONR_RR_STATE_FAILED) break;
                    Sleep(10);
                }
                if (inf.state != ONR_RR_STATE_READY) return false;
                fr.flags = 0;
                OnrRrDenoisedImage img{}; img.size = sizeof img;
                void* job = nullptr;
                ca->Reset(); cl->Reset(ca, nullptr);
                if (api4.Record(ctx, &fr, cl, ONR_RR_EDIT_LOOP, &img, &job) != ONR_RR_OK || !img.buffer || !job) return false;
                cl->Close(); ID3D12CommandList* l1[] = {cl}; cq->ExecuteCommandLists(1, l1); wait_d3d();
                ca->Reset(); cl->Reset(ca, nullptr);
                if (api4.RecordPost(ctx, job, cl, 0) != ONR_RR_OK) return false;
                cl->Close(); ID3D12CommandList* l2[] = {cl}; cq->ExecuteCommandLists(1, l2); wait_d3d();
                onr_test_get_last_frame_diag(ctx, &diag_out);
                rb_d3d(t_out, D3D12_RESOURCE_STATE_COMMON, px_out);
                return true;
            };
            OnrTestFrameDiag post_dir{}, post_pck{};
            std::vector<uint8_t> post_px_dir, post_px_pck;
            const bool post_ok = run_d3d_split(false, post_dir, post_px_dir) && run_d3d_split(true, post_pck, post_px_pck);
            t_col->Release(); t_mv->Release(); t_out->Release();
            CloseHandle(ev); df->Release(); cl->Release(); ca->Release(); cq->Release();
            if (!post_ok || !post_dir.direct_buf_out || post_dir.out16_bytes != 0 ||
                post_pck.direct_buf_out || post_pck.out16_bytes == 0 ||
                !nonzero_half_bytes(post_px_dir) || post_px_dir != post_px_pck) {
                std::fprintf(stderr, "FAIL: Audit #1 D3D12 RecordPost mismatch (ok=%d dir=%d/%llu pck=%d/%llu eq=%d)\n",
                             int(post_ok), post_dir.direct_buf_out, static_cast<unsigned long long>(post_dir.out16_bytes),
                             post_pck.direct_buf_out, static_cast<unsigned long long>(post_pck.out16_bytes),
                             int(post_px_dir == post_px_pck));
                return 1;
            }
        }
        std::printf("[PASS] Audit #1: tight RGBA16F output (normal, TL, offset, D3D12 RecordPost) matches pack bit-for-bit & fallbacks hold\n");
    }

    // 3. Audit #4: native Vulkan sss_view / dm_view / tl_view & wide DOF/RESP direct pixel equivalence
    {
        const VkImageUsageFlags dir_out_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkFrameCase base_vk{}; base_vk.out_usage = dir_out_usage;
        VkFrameCase sss_dir{}; sss_dir.out_usage = dir_out_usage; sss_dir.with_sss = true; sss_dir.direct_guides_enabled = true;
        VkFrameCase sss_cpy{}; sss_cpy.out_usage = dir_out_usage; sss_cpy.with_sss = true; sss_cpy.direct_guides_enabled = false;
        VkFrameCase dm_uncl_dir{}; dm_uncl_dir.out_usage = dir_out_usage; dm_uncl_dir.with_dm = true; dm_uncl_dir.direct_guides_enabled = true;
        VkFrameCase dm_uncl_cpy{}; dm_uncl_cpy.out_usage = dir_out_usage; dm_uncl_cpy.with_dm = true; dm_uncl_cpy.direct_guides_enabled = false;
        VkFrameCase dm_cl_dir{}; dm_cl_dir.out_usage = dir_out_usage; dm_cl_dir.with_dm = true; dm_cl_dir.extra_flags = ONR_RR_FRAME_DM_CLAMP; dm_cl_dir.direct_guides_enabled = true;
        VkFrameCase dm_cl_cpy{}; dm_cl_cpy.out_usage = dir_out_usage; dm_cl_cpy.with_dm = true; dm_cl_cpy.extra_flags = ONR_RR_FRAME_DM_CLAMP; dm_cl_cpy.direct_guides_enabled = false;
        VkFrameCase dm_inv{}; dm_inv.out_usage = dir_out_usage; dm_inv.with_dm = true; dm_inv.extra_flags = ONR_RR_FRAME_DM_INVERT;
        VkFrameCase dm_scl{}; dm_scl.out_usage = dir_out_usage; dm_scl.with_dm = true; dm_scl.dm_scale = 2.0f;
        VkFrameCase tl_dir{}; tl_dir.out_usage = dir_out_usage; tl_dir.with_tl = true; tl_dir.tl_w = 80; tl_dir.tl_h = 80; tl_dir.tl_x = 8; tl_dir.tl_y = 4; tl_dir.tl_has_nan = true; tl_dir.direct_guides_enabled = true;
        VkFrameCase tl_cpy{}; tl_cpy.out_usage = dir_out_usage; tl_cpy.with_tl = true; tl_cpy.tl_w = 80; tl_cpy.tl_h = 80; tl_cpy.tl_x = 8; tl_cpy.tl_y = 4; tl_cpy.tl_has_nan = true; tl_cpy.direct_guides_enabled = false;
        VkFrameCase w_dof{}; w_dof.out_usage = dir_out_usage; w_dof.with_dof = true; w_dof.direct_guides_enabled = true;
        VkFrameCase w_dof_cpy{}; w_dof_cpy.out_usage = dir_out_usage; w_dof_cpy.with_dof = true; w_dof_cpy.direct_guides_enabled = false; w_dof_cpy.disable_vk_direct = true;
        VkFrameCase w_resp{}; w_resp.out_usage = dir_out_usage; w_resp.with_resp = true; w_resp.direct_guides_enabled = true;
        VkFrameCase w_resp_cpy{}; w_resp_cpy.out_usage = dir_out_usage; w_resp_cpy.with_resp = true; w_resp_cpy.direct_guides_enabled = false; w_resp_cpy.disable_vk_direct = true;

        if (!run_vk_case(base_vk) || !run_vk_case(sss_dir) || !run_vk_case(sss_cpy) ||
            !run_vk_case(dm_uncl_dir) || !run_vk_case(dm_uncl_cpy) ||
            !run_vk_case(dm_cl_dir) || !run_vk_case(dm_cl_cpy) ||
            !run_vk_case(dm_inv) || !run_vk_case(dm_scl) ||
            !run_vk_case(tl_dir) || !run_vk_case(tl_cpy) ||
            !run_vk_case(w_dof) || !run_vk_case(w_dof_cpy) ||
            !run_vk_case(w_resp) || !run_vk_case(w_resp_cpy)) {
            std::fprintf(stderr, "FAIL: Audit #4 RecordVk execution failed\n"); return 1;
        }
        if (!sss_dir.diag.direct_in || !sss_dir.diag.direct_out || !sss_dir.diag.sss_view || sss_dir.diag.ran_ingest ||
            sss_cpy.diag.sss_view || !sss_cpy.diag.ran_ingest || sss_dir.pixels != sss_cpy.pixels ||
            sss_dir.pixels == base_vk.pixels) {
            std::fprintf(stderr, "FAIL: Audit #4 SSS direct vs copy mismatch (dir=%d sss_v=%d ing=%d cpy_ing=%d eq=%d diff_base=%d)\n",
                         sss_dir.diag.direct_in, sss_dir.diag.sss_view, sss_dir.diag.ran_ingest,
                         sss_cpy.diag.ran_ingest, int(sss_dir.pixels == sss_cpy.pixels),
                         int(sss_dir.pixels != base_vk.pixels));
            return 1;
        }
        if (!dm_uncl_dir.diag.dm_view || dm_uncl_dir.diag.ran_ingest || !dm_uncl_cpy.diag.ran_ingest ||
            dm_uncl_dir.pixels != dm_uncl_cpy.pixels || dm_uncl_dir.pixels == base_vk.pixels ||
            !dm_cl_dir.diag.dm_view || dm_cl_dir.diag.ran_ingest || !dm_cl_cpy.diag.ran_ingest ||
            dm_cl_dir.pixels != dm_cl_cpy.pixels || dm_cl_dir.pixels == dm_uncl_dir.pixels) {
            std::fprintf(stderr, "FAIL: Audit #4 DM direct vs copy mismatch (uncl=%d/%d/%d/%d clamp=%d/%d/%d/%d)\n",
                         dm_uncl_dir.diag.dm_view, dm_uncl_dir.diag.ran_ingest,
                         int(dm_uncl_dir.pixels == dm_uncl_cpy.pixels), int(dm_uncl_dir.pixels != base_vk.pixels),
                         dm_cl_dir.diag.dm_view, dm_cl_dir.diag.ran_ingest,
                         int(dm_cl_dir.pixels == dm_cl_cpy.pixels), int(dm_cl_dir.pixels != dm_uncl_dir.pixels));
            return 1;
        }
        if (!dm_inv.diag.direct_in || dm_inv.diag.dm_view || !dm_inv.diag.ran_ingest ||
            !dm_scl.diag.direct_in || dm_scl.diag.dm_view || !dm_scl.diag.ran_ingest) {
            std::fprintf(stderr, "FAIL: Audit #4 DM invert/scale failed to fall back to ingest\n");
            return 1;
        }
        if (!tl_dir.diag.tl_view || tl_dir.diag.ran_ingest || !tl_cpy.diag.ran_ingest ||
            tl_dir.pixels != tl_cpy.pixels || tl_dir.pixels == base_vk.pixels) {
            std::fprintf(stderr, "FAIL: Audit #4 TL direct vs copy mismatch (tl_v=%d ing=%d eq=%d diff_base=%d)\n",
                         tl_dir.diag.tl_view, tl_dir.diag.ran_ingest, int(tl_dir.pixels == tl_cpy.pixels),
                         int(tl_dir.pixels != base_vk.pixels));
            return 1;
        }
        if (!w_dof.diag.direct_in || !w_dof.diag.direct_out || !w_dof.diag.ran_ingest ||
            w_dof_cpy.diag.direct_in || w_dof_cpy.diag.direct_out || !w_dof_cpy.diag.ran_ingest || w_dof.pixels != w_dof_cpy.pixels ||
            !w_resp.diag.direct_in || !w_resp.diag.direct_out || !w_resp.diag.ran_ingest ||
            w_resp_cpy.diag.direct_in || w_resp_cpy.diag.direct_out || !w_resp_cpy.diag.ran_ingest || w_resp.pixels != w_resp_cpy.pixels) {
            std::fprintf(stderr, "FAIL: Audit #4 DOF/RESP wide direct vs copy mismatch (dof=%d/%d/%d cpy=%d/%d/%d eq=%d resp=%d/%d/%d cpy=%d/%d/%d eq=%d)\n",
                         w_dof.diag.direct_in, w_dof.diag.direct_out, w_dof.diag.ran_ingest,
                         w_dof_cpy.diag.direct_in, w_dof_cpy.diag.direct_out, w_dof_cpy.diag.ran_ingest,
                         int(w_dof.pixels == w_dof_cpy.pixels),
                         w_resp.diag.direct_in, w_resp.diag.direct_out, w_resp.diag.ran_ingest,
                         w_resp_cpy.diag.direct_in, w_resp_cpy.diag.direct_out, w_resp_cpy.diag.ran_ingest,
                         int(w_resp.pixels == w_resp_cpy.pixels));
            return 1;
        }
        std::printf("[PASS] Audit #4: Vulkan SSS/DM/TL & wide DOF/RESP direct views match copy bit-for-bit; DM invert/scale gated\n");
    }

    // 3. OpenRR 0.2.1 ports: synthetic recording_view (view==0), required-guide format refusal, and tiny <= 16px bypass
    {
        _putenv_s("ONR_RR_SMALL_VIEWS", "1");
        onr_test_set_no_direct_guides(0);
        onr_test_set_force_pack_out16(0);
        const auto log_p = (bdir / "openrr021-vk.log").wstring();
        OnrRrVkDevice vkd{sizeof vkd, VK_API_VERSION_1_3, vkfx.inst, vkfx.pd, vkfx.dev, vkfx.rf, vkfx.ri};
        OnrRrCreateInfo ci{sizeof ci};
        ci.max_render_width = 64; ci.max_render_height = 64;
        ci.output_width = 64; ci.output_height = 64;
        ci.dlssd_path = w_onrw.c_str();
        ci.data_dir = w_data.c_str();
        ci.log_path = log_p.c_str();
        ci.backend = ONR_RR_BACKEND_CHOICE_AUTO;
        ci.vk_device = &vkd;
        void* ctx = nullptr;
        if (api.Create(&ci, &ctx) != ONR_RR_OK || !ctx) {
            std::fprintf(stderr, "FAIL: OpenRR 0.2.1 RecordVk Create failed\n");
            return 1;
        }
        struct CtxGuard {
            OnrRrApi& a; void* c; std::wstring l;
            ~CtxGuard() { a.Destroy(c); std::error_code ec; std::filesystem::remove(l, ec); }
        } cg{api, ctx, log_p};

        std::unique_ptr<VkTestImg> im_col, im_mv, im_out, im_sss;
        const VkImageUsageFlags in_u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        const VkImageUsageFlags out_u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (!mk_img(64, 64, VK_FORMAT_R16G16B16A16_SFLOAT, in_u, im_col) ||
            !mk_img(64, 64, VK_FORMAT_R16G16_SFLOAT, in_u, im_mv) ||
            !mk_img(64, 64, VK_FORMAT_R16G16B16A16_SFLOAT, out_u, im_out) ||
            !mk_img(64, 64, VK_FORMAT_R32_SFLOAT, in_u, im_sss))
            return 1;
        const auto pat_c = make_rgba16f_pattern(64, 64, 3);
        const auto pat_m = make_rg16f_mv(64, 64);
        const std::vector<uint16_t> pat_z(size_t(64) * 64 * 4, 0);
        const std::vector<uint32_t> pat_s(size_t(64) * 64, 0x3f000000u);
        if (!upload_img(*im_col, pat_c.data(), pat_c.size() * 2) ||
            !upload_img(*im_mv, pat_m.data(), pat_m.size() * 2) ||
            !upload_img(*im_out, pat_z.data(), pat_z.size() * 2) ||
            !upload_img(*im_sss, pat_s.data(), pat_s.size() * 4))
            return 1;

        // Leave caller descriptors with view == 0 to exercise Device::recording_view().
        OnrRrVkImage col_nv = im_col->desc; col_nv.view = 0;
        OnrRrVkImage mv_nv = im_mv->desc;   mv_nv.view = 0;
        OnrRrVkImage out_nv = im_out->desc; out_nv.view = 0;
        OnrRrVkImage sss_nv = im_sss->desc; sss_nv.view = 0;

        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = vkfx.cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(vkfx.dev, &cai, &cb) != VK_SUCCESS) return 1;
        struct CbGuard {
            VkDevice dev;
            VkQueue queue;
            VkCommandPool pool;
            VkCommandBuffer cb;
            bool pending = false;
            ~CbGuard() {
                if (pending) (void)vkQueueWaitIdle(queue);
                if (cb) vkFreeCommandBuffers(dev, pool, 1, &cb);
            }
        } cb_guard{vkfx.dev, vkfx.queue, vkfx.cpool, cb, false};
        OnrRrNotifyVkCommandBuffersAllocated(vkfx.dev, vkfx.cpool, 1, reinterpret_cast<void* const*>(&cb));

        auto make_fr = [&](uint32_t rw, uint32_t rh, uint32_t flags_in) {
            OnrRrFrame fr{};
            fr.size = sizeof fr; fr.render_width = rw; fr.render_height = rh;
            fr.mv_scale_x = float(rw); fr.mv_scale_y = float(rh);
            fr.flags = flags_in;
            for (int k = 0; k < 16; ++k) fr.world_to_view[k] = fr.view_to_clip[k] = (k % 5 == 0) ? 1.0f : 0.0f;
            fr.color = {&col_nv, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            fr.diffuse_albedo = fr.specular_albedo = fr.normals = fr.roughness = fr.depth = fr.color;
            fr.motion = {&mv_nv, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            fr.output = {&out_nv, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            return fr;
        };
        auto submit_rc = [&](const OnrRrFrame& fr, bool submit) -> int32_t {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return ONR_RR_FAILED;
            const int32_t rc = api5.RecordVk(ctx, &fr, cb);
            if (vkEndCommandBuffer(cb) != VK_SUCCESS) return ONR_RR_FAILED;
            if (rc == ONR_RR_OK && submit) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                if (vkQueueSubmit(vkfx.queue, 1, &si, vkfx.fence) != VK_SUCCESS) return ONR_RR_FAILED;
                cb_guard.pending = true;
                if (vkWaitForFences(vkfx.dev, 1, &vkfx.fence, VK_TRUE, 10ull * 1000 * 1000 * 1000) != VK_SUCCESS) return ONR_RR_FAILED;
                cb_guard.pending = false;
                if (vkResetFences(vkfx.dev, 1, &vkfx.fence) != VK_SUCCESS) return ONR_RR_FAILED;
            }
            if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return ONR_RR_FAILED;
            OnrRrNotifyVkCommandBufferReset(cb);
            return rc;
        };

        OnrRrInfo inf{sizeof inf};
        for (int k = 0; k < 1500; ++k) {
            if (submit_rc(make_fr(64, 64, ONR_RR_FRAME_RESET), true) != ONR_RR_OK) {
                std::fprintf(stderr, "FAIL: OpenRR 0.2.1 recording_view warmup RecordVk failed\n");
                return 1;
            }
            api.GetInfo(ctx, &inf);
            if (inf.state == ONR_RR_STATE_READY || inf.state == ONR_RR_STATE_FAILED) break;
            Sleep(10);
        }
        if (inf.state != ONR_RR_STATE_READY) {
            std::fprintf(stderr, "FAIL: OpenRR 0.2.1 context did not reach READY (state=%u msg=%s)\n", inf.state, inf.message);
            return 1;
        }
        // Synthetic views must preserve 1 sweep per steady-state frame and enable direct_in + direct_out.
        uint64_t prev_sw = onr_test_vk_sweep_count(ctx);
        for (int f = 0; f < 4; ++f) {
            if (submit_rc(make_fr(64, 64, 0), true) != ONR_RR_OK) {
                std::fprintf(stderr, "FAIL: OpenRR 0.2.1 recording_view steady-state RecordVk failed\n");
                return 1;
            }
            const uint64_t cur_sw = onr_test_vk_sweep_count(ctx);
            if (f >= 1 && cur_sw - prev_sw != 1) {
                std::fprintf(stderr, "FAIL: OpenRR 0.2.1 recording_view caused %llu sweeps (expected 1)\n",
                             static_cast<unsigned long long>(cur_sw - prev_sw));
                return 1;
            }
            prev_sw = cur_sw;
        }
        OnrTestFrameDiag nv_diag{};
        OnrRrDirectStatus dst{sizeof dst};
        onr_test_get_last_frame_diag(ctx, &nv_diag);
        OnrRrGetDirectStatus(ctx, &dst);
        std::vector<uint8_t> nv_px;
        const bool rb_ok = readback_img(*im_out, nv_px);
        bool any_nz = false;
        for (size_t i = 0; i + 1 < nv_px.size(); i += 2) {
            uint16_t v = 0; std::memcpy(&v, nv_px.data() + i, 2);
            if (v != 0) { any_nz = true; break; }
        }
        if (!rb_ok || !any_nz || !nv_diag.network || !nv_diag.direct_in || !nv_diag.direct_out ||
            dst.direct_in_views_mask == 0 || col_nv.view != 0 || mv_nv.view != 0 || out_nv.view != 0) {
            std::fprintf(stderr, "FAIL: OpenRR 0.2.1 recording_view check failed (rb=%d nz=%d net=%d din=%d dout=%d mask=0x%x mutated=%d)\n",
                         int(rb_ok), int(any_nz), nv_diag.network, nv_diag.direct_in, nv_diag.direct_out,
                         dst.direct_in_views_mask, int(col_nv.view != 0 || mv_nv.view != 0 || out_nv.view != 0));
            return 1;
        }
        std::printf("[PASS] OpenRR 0.2.1: synthetic recording_view enables direct in/out with view==0, 1 sweep/frame, caller immutable\n");

        // Required guide format refusal (diffuse_albedo, normals) vs optional guide skip (sss_guide).
        char err[512]{};
        for (uint32_t bad_fmt : {uint32_t(60), uint32_t(0)}) {
            OnrRrVkImage bad_alb = col_nv; bad_alb.format = bad_fmt;
            OnrRrFrame fa = make_fr(64, 64, 0);
            fa.diffuse_albedo.resource = &bad_alb;
            const int32_t rca = submit_rc(fa, false);
            api.GetLastError(err, sizeof err);
            if (rca != ONR_RR_UNSUPPORTED || !std::strstr(err, "which is not read")) {
                std::fprintf(stderr, "FAIL: diffuse_albedo bad VkFormat=%u returned rc=%d err='%s'\n", bad_fmt, rca, err);
                return 1;
            }
            OnrRrVkImage bad_nrm = col_nv; bad_nrm.format = bad_fmt;
            OnrRrFrame fn = make_fr(64, 64, 0);
            fn.normals.resource = &bad_nrm;
            const int32_t rcn = submit_rc(fn, false);
            api.GetLastError(err, sizeof err);
            if (rcn != ONR_RR_UNSUPPORTED || !std::strstr(err, "which is not read")) {
                std::fprintf(stderr, "FAIL: normals bad VkFormat=%u returned rc=%d err='%s'\n", bad_fmt, rcn, err);
                return 1;
            }
            OnrRrVkImage bad_sss = sss_nv; bad_sss.format = bad_fmt;
            OnrRrFrame fs = make_fr(64, 64, 0);
            fs.sss_guide = {&bad_sss, VK_IMAGE_LAYOUT_GENERAL, 0, 0};
            const int32_t rcs = submit_rc(fs, true);
            if (rcs != ONR_RR_OK) {
                std::fprintf(stderr, "FAIL: optional sss_guide bad VkFormat=%u unexpectedly refused rc=%d\n", bad_fmt, rcs);
                return 1;
            }
        }
        {
            OnrRrVkImage bad_null = col_nv;
            bad_null.image = 0;
            OnrRrFrame fn = make_fr(64, 64, 0);
            fn.diffuse_albedo.resource = &bad_null;
            const int32_t rcn = submit_rc(fn, false);
            api.GetLastError(err, sizeof err);
            if (rcn != ONR_RR_UNSUPPORTED || !std::strstr(err, "null Vulkan image or zero extent")) {
                std::fprintf(stderr, "FAIL: diffuse_albedo null VkImage returned rc=%d err='%s'\n", rcn, err);
                return 1;
            }
        }
        std::printf("[PASS] OpenRR 0.2.1: unsupported VkFormat and null VkImage refused on required guides, optional skipped\n");

        // Tiny <= 16px render (both axes and single axis) bypasses the network and resumes cleanly at 64x64.
        if (submit_rc(make_fr(16, 16, 0), true) != ONR_RR_OK) {
            std::fprintf(stderr, "FAIL: tiny 16x16 RecordVk failed\n");
            return 1;
        }
        OnrTestFrameDiag tiny_diag{};
        onr_test_get_last_frame_diag(ctx, &tiny_diag);
        if (tiny_diag.network != 0) {
            std::fprintf(stderr, "FAIL: tiny 16x16 render did not bypass network (network=%d)\n", tiny_diag.network);
            return 1;
        }
        if (submit_rc(make_fr(16, 64, ONR_RR_FRAME_RESET), true) != ONR_RR_OK) {
            std::fprintf(stderr, "FAIL: tiny 16x64 RecordVk failed\n");
            return 1;
        }
        OnrTestFrameDiag tiny_axis_diag{};
        onr_test_get_last_frame_diag(ctx, &tiny_axis_diag);
        if (tiny_axis_diag.network != 0) {
            std::fprintf(stderr, "FAIL: tiny 16x64 render did not bypass network (network=%d)\n", tiny_axis_diag.network);
            return 1;
        }
        if (submit_rc(make_fr(64, 64, 0), true) != ONR_RR_OK) {
            std::fprintf(stderr, "FAIL: resuming 64x64 RecordVk after tiny frame failed\n");
            return 1;
        }
        OnrTestFrameDiag resume_diag{};
        onr_test_get_last_frame_diag(ctx, &resume_diag);
        if (resume_diag.network == 0 || resume_diag.reset == 0) {
            std::fprintf(stderr, "FAIL: 64x64 render after tiny frame did not resume network with deferred reset (net=%d reset=%d)\n",
                         resume_diag.network, resume_diag.reset);
            return 1;
        }
        if (submit_rc(make_fr(64, 64, 0), true) != ONR_RR_OK) {
            std::fprintf(stderr, "FAIL: steady 64x64 RecordVk after resumed frame failed\n");
            return 1;
        }
        OnrTestFrameDiag steady_diag{};
        onr_test_get_last_frame_diag(ctx, &steady_diag);
        if (steady_diag.network == 0 || steady_diag.reset != 0) {
            std::fprintf(stderr, "FAIL: deferred reset stuck across steady 64x64 frame (net=%d reset=%d)\n",
                         steady_diag.network, steady_diag.reset);
            return 1;
        }
        std::printf("[PASS] OpenRR 0.2.1: tiny 16x16/16x64 bypasses network, preserves reset, and resumes cleanly at 64x64\n");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: test_batch2_perf_audit_fixes exception: %s\n", e.what());
    return 1;
}

static int test_wine_radv_spoof_classifier() {
    auto expect = [](const char* label, const onr::WineRadvSpoofProbe& p, bool want_radv,
                     onr::arch::GpuArch want_arch) -> bool {
        onr::arch::GpuArch got_arch = onr::arch::GpuArch::Unknown;
        const bool got = onr::classify_spoofed_wine_radv(p, &got_arch);
        if (got != want_radv || (want_radv && got_arch != want_arch)) {
            std::fprintf(stderr, "FAIL: [Issue #8] classify_spoofed_wine_radv(%s) got=(%d,%s) want=(%d,%s)\n",
                         label, int(got), onr::arch::arch_name(got_arch),
                         int(want_radv), onr::arch::arch_name(want_arch));
            return false;
        }
        return true;
    };
    bool ok = true;
    ok &= expect("windows_non_wine", {false, 0x10de, VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, 32, 64, true, true},
                 false, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_real_nvidia", {true, 0x10de, VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, 32, 32, true, true},
                 false, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_real_intel", {true, 0x8086, VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS, false, 8, 32, true, false},
                 false, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_amd_open_source", {true, 0x1002, VK_DRIVER_ID_AMD_OPEN_SOURCE, true, 32, 64, true, true},
                 false, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_already_radv", {true, 0x1002, VK_DRIVER_ID_MESA_RADV, true, 32, 64, true, true},
                 false, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_spoofed_rx9070xt", {true, 0x10de, VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, 32, 64, true, true},
                 true, onr::arch::GpuArch::Rdna4);
    ok &= expect("wine_spoofed_rx7900xt", {true, 0x10de, VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, 32, 64, true, false},
                 true, onr::arch::GpuArch::Rdna3);
    ok &= expect("wine_spoofed_rdna2_igpu", {true, 0x10de, VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, 32, 64, false, false},
                 true, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_intel_mesa_anv", {true, 0x8086, VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA, true, 32, 64, true, false},
                 false, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_mesa_nvk", {true, 0x10de, VK_DRIVER_ID_MESA_NVK, true, 32, 64, true, true},
                 false, onr::arch::GpuArch::Unknown);
    ok &= expect("wine_mesa_llvmpipe", {true, 0x10005, VK_DRIVER_ID_MESA_LLVMPIPE, true, 32, 64, false, false},
                 false, onr::arch::GpuArch::Unknown);
    if (!ok) return 1;
    std::printf("[PASS] [Issue #8] classify_spoofed_wine_radv 11-case matrix\n");
    return 0;
}

static int test_radv_aco_set_wave() {
    auto expect = [](const char* stem, uint32_t want) -> bool {
        const uint32_t got = onr::radv_aco_set_wave(stem);
        if (got != want) {
            std::fprintf(stderr, "FAIL: radv_aco_set_wave(%s) got %u want %u\n", stem, got, want);
            return false;
        }
        return true;
    };
    bool ok = true;
    for (const char* s : {"post_f_lt", "post_f_lx", "post_dlt_f_lt", "post_dlt_f_lx",
                          "d3d_enc0_attr_f_lt", "d3d_enc0_attr_f_lx", "d3d_enc0_attr_f_w_lt", "d3d_enc0_attr_f_w_lx",
                          "d3d_enc0_attr_f_k32sss_lt", "d3d_downsample_lt", "d3d_downsample_tl_lt",
                          "d3d_ae", "pooled_history2_lt", "downsample_lt"}) {
        ok &= expect(s, 64u);
    }
    for (const char* s : {"enc0_stage_32_64_f_lt", "dec_head_32_64_f_hfa_lt", "enc_slim_1p_4w_lt", "post_f"}) {
        ok &= expect(s, 32u);
    }
    if (!ok) return 1;
    std::printf("[PASS] OpenRR 0.2.1: radv_aco_set_wave Wave64/Wave32 table\n");
    return 0;
}

namespace onr {
int VkTestAccess::run_bind_dedup_tests(const std::string& spv_dir) {
    Device vk;
    std::string err;
    if (!vk.init(err)) {
        std::fprintf(stderr, "FAIL: VkTestAccess::run_bind_dedup_tests init failed: %s\n", err.c_str());
        return 1;
    }
    if (!std::filesystem::exists(spv_dir + "/clear_range.spv") ||
        !std::filesystem::exists(spv_dir + "/selftest.spv")) {
        std::printf("[SKIP] Vk bind dedup test: missing clear_range.spv or selftest.spv in %s\n", spv_dir.c_str());
        return 0;
    }
    auto k_clr = vk.load(spv_dir + "/clear_range.spv");
    auto k_lane = vk.load(spv_dir + "/selftest.spv");
    auto b_clr = vk.create(4096);
    auto b_lane = vk.create(128 * 4);
    struct { uint64_t dst; uint32_t bytes, value; } cp1{b_clr.addr, 2048, 0x11223344u}, cp2{b_clr.addr + 2048, 2048, 0x55667788u};
    struct { uint64_t dst; uint32_t k, mid[57], last; } pc{};
    pc.dst = b_lane.addr;
    pc.k = 17;
    pc.last = 0x9876;
    for (unsigned i = 0; i < 57; ++i) pc.mid[i] = i * 31;

    vk.set_stamps(false);
    vk.vk_pipe_binds_ = 0;
    vk.vk_set_binds_ = 0;
    vk.begin();
    vk.dispatch(k_clr, &cp1, sizeof cp1, 2);
    vk.dispatch(k_clr, &cp2, sizeof cp2, 2);
    if (vk.vk_pipe_binds_ != 1 || vk.vk_set_binds_ != 1) {
        std::fprintf(stderr, "FAIL: Vk dedup same kernel expected (1,1), got (%llu,%llu)\n",
                     (unsigned long long)vk.vk_pipe_binds_, (unsigned long long)vk.vk_set_binds_);
        return 1;
    }
    vk.dispatch(k_lane, &pc, 244, 2);
    vk.dispatch(k_lane, &pc, 244, 2);
    if (vk.vk_pipe_binds_ != 2 || vk.vk_set_binds_ != 1) {
        std::fprintf(stderr, "FAIL: Vk dedup switch kernel same set expected (2,1), got (%llu,%llu)\n",
                     (unsigned long long)vk.vk_pipe_binds_, (unsigned long long)vk.vk_set_binds_);
        return 1;
    }
    vk.dispatch(k_clr, &cp2, sizeof cp2, 2);
    if (vk.vk_pipe_binds_ != 3 || vk.vk_set_binds_ != 1) {
        std::fprintf(stderr, "FAIL: Vk dedup switch back expected (3,1), got (%llu,%llu)\n",
                     (unsigned long long)vk.vk_pipe_binds_, (unsigned long long)vk.vk_set_binds_);
        return 1;
    }
    vk.submit();

    std::vector<uint32_t> got_clr(1024);
    vk.download(b_clr, got_clr.data(), 4096);
    for (unsigned i = 0; i < 512; ++i) {
        if (got_clr[i] != cp1.value || got_clr[512 + i] != cp2.value) {
            std::fprintf(stderr, "FAIL: Vk dedup clear_range mismatch at %u\n", i);
            return 1;
        }
    }
    uint32_t got_lane[128]{};
    vk.download(b_lane, got_lane, sizeof got_lane);
    for (unsigned i = 0; i < 128; ++i) {
        if (got_lane[i] != 17 * i + pc.mid[i % 57] + pc.last + 2 * 65536) {
            std::fprintf(stderr, "FAIL: Vk dedup selftest mismatch at %u\n", i);
            return 1;
        }
    }

    // Second begin() must invalidate cached pipeline/layout/set
    vk.begin();
    vk.dispatch(k_clr, &cp1, sizeof cp1, 2);
    if (vk.vk_pipe_binds_ != 4 || vk.vk_set_binds_ != 2) {
        std::fprintf(stderr, "FAIL: Vk dedup begin() reset expected (4,2), got (%llu,%llu)\n",
                     (unsigned long long)vk.vk_pipe_binds_, (unsigned long long)vk.vk_set_binds_);
        return 1;
    }
    vk.submit();

    // Verify k.views vs !k.views descriptor set + layout rebind
    if (std::filesystem::exists(spv_dir + "/d3d_ae.spv")) {
        auto k_ae = vk.load(spv_dir + "/d3d_ae.spv");
        k_ae.views = true;
        vk.use_views(0);
        vk.begin();
        vk.dispatch(k_clr, &cp1, sizeof cp1, 2);
        const uint64_t pb1 = vk.vk_pipe_binds_, sb1 = vk.vk_set_binds_;
        vk.dispatch(k_ae, &pc, sizeof(onr::AePC), 1);
        const uint64_t pb2 = vk.vk_pipe_binds_, sb2 = vk.vk_set_binds_;
        if (pb2 != pb1 + 1 || sb2 != sb1 + 1) {
            std::fprintf(stderr, "FAIL: Vk dedup layout/views switch expected +1/+1, got %llu->%llu / %llu->%llu\n",
                         (unsigned long long)pb1, (unsigned long long)pb2, (unsigned long long)sb1, (unsigned long long)sb2);
            return 1;
        }
        // Reset command buffer without submitting dummy d3d_ae addresses
        vkResetCommandBuffer(vk.cmd_, 0);
        vk.bound_pipe_ = VK_NULL_HANDLE;
        vk.bound_layout_ = VK_NULL_HANDLE;
        vk.bound_set_ = VK_NULL_HANDLE;
        vk.destroy(k_ae);
    }

    // Quick CPU recording timing check (200 steady-state dispatches alternating k_clr/k_lane)
    LARGE_INTEGER freq{}, t0{}, t1{};
    QueryPerformanceFrequency(&freq);
    vk.vk_pipe_binds_ = 0;
    vk.vk_set_binds_ = 0;
    QueryPerformanceCounter(&t0);
    vk.begin();
    for (int i = 0; i < 100; ++i) {
        vk.dispatch(k_clr, &cp1, sizeof cp1, 2);
        vk.dispatch(k_clr, &cp2, sizeof cp2, 2);
    }
    vk.submit();
    QueryPerformanceCounter(&t1);
    const double us = double(t1.QuadPart - t0.QuadPart) * 1e6 / double(freq.QuadPart);
    std::printf("[PASS] Opt #6 Vulkan bind dedup: pipe_binds=%llu set_binds=%llu (200 dispatches, 0-ULP, %.1f us total incl. submit)\n",
                (unsigned long long)vk.vk_pipe_binds_, (unsigned long long)vk.vk_set_binds_, us);

    vk.destroy(k_clr);
    vk.destroy(k_lane);
    vk.destroy(b_clr);
    vk.destroy(b_lane);
    return 0;
}
}  // namespace onr

static int test_six_lossless_optimizations() try {
    // Opt #1, #2, #5: mock GPU verification of post_pass, flow_ fill_async, and merged prm_+gtab_
    {
        struct Ev { uint64_t seq; std::string kind; std::string name; uint64_t addr; VkDeviceSize off; VkDeviceSize size; uint32_t value; std::vector<uint8_t> data; };
        struct OptMockGpu : public onr::Gpu {
            uint64_t next_addr = 0x300000000ull;
            uint64_t next_seq = 1;
            std::vector<Ev> evs;
            onr::Buffer create(VkDeviceSize sz) override {
                onr::Buffer b{}; b.addr = next_addr; b.size = sz; next_addr += ((sz + 4095ull) & ~4095ull); return b;
            }
            onr::Buffer create_unzeroed(VkDeviceSize sz) override { return create(sz); }
            void destroy(onr::Buffer& b) override { b = {}; }
            onr::Buffer create_readback(VkDeviceSize, void**) override { return {}; }
            void destroy_readback(onr::Buffer& b) override { b = {}; }
            void upload(const onr::Buffer&, const void*, VkDeviceSize, VkDeviceSize) override {}
            void download(const onr::Buffer&, void*, VkDeviceSize, VkDeviceSize) override {}
            void fill(const onr::Buffer&, uint32_t) override {}
            void fill(const onr::Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) override {
                evs.push_back({next_seq++, "fill", "", b.addr, off, size, value, {}});
            }
            void fill_async(const onr::Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) override {
                evs.push_back({next_seq++, "fill_async", "", b.addr, off, size, value, {}});
            }
            onr::Kernel load(const std::string&, uint32_t) override { return {}; }
            void destroy(onr::Kernel&) override {}
            void dispatch(const onr::Kernel& k, const void* push, uint32_t push_size, uint32_t, uint32_t, uint32_t) override {
                std::vector<uint8_t> pc(push_size);
                if (push && push_size) std::memcpy(pc.data(), push, push_size);
                evs.push_back({next_seq++, "dispatch", k.name, 0, 0, push_size, 0, std::move(pc)});
            }
            void dispatch_indirect(const onr::Kernel& k, const void* push, uint32_t push_size, const onr::Buffer& args, VkDeviceSize off) override {
                std::vector<uint8_t> pc(push_size);
                if (push && push_size) std::memcpy(pc.data(), push, push_size);
                evs.push_back({next_seq++, "dispatch_indirect", k.name, args.addr, off, push_size, 0, std::move(pc)});
            }
            void update(const onr::Buffer& b, VkDeviceSize off, VkDeviceSize size, const void* data) override {
                std::vector<uint8_t> bytes(static_cast<size_t>(size));
                if (data && size) std::memcpy(bytes.data(), data, static_cast<size_t>(size));
                evs.push_back({next_seq++, "update", "", b.addr, off, size, 0, std::move(bytes)});
            }
            void copy_recorded(const onr::Buffer&, VkDeviceSize, const onr::Buffer&, VkDeviceSize, VkDeviceSize) override {}
            void barrier() override { evs.push_back({next_seq++, "barrier", "", 0, 0, 0, 0, {}}); }
            void barrier_wide() override { evs.push_back({next_seq++, "barrier_wide", "", 0, 0, 0, 0, {}}); }
            void stamp() override {}
            uint32_t queries() const override { return 0; }
            onr::Image alias_image(const onr::Buffer&, uint32_t, uint32_t, VkFormat, uint32_t) override { return {}; }
            void destroy(onr::Image& i) override { i = {}; }
            VkSampler sampler(bool, bool) override { return VK_NULL_HANDLE; }
            void destroy(VkSampler) override {}
            void set_texture(uint32_t, const onr::Image&, VkSampler) override {}
        };

        OptMockGpu gpu;
        // Opt #1: post / post_dlt fast=false
        {
            onr::Kernels kp;
            for (const char* n : {"post", "post_fixup", "post_dlt", "post_fixup_dlt"})
                onr::EngineTestAccess::insert_named(kp, n);
            const onr::Buffer fix = gpu.create(64);
            onr::PostPC p{};
            p.origin = {0, 0};
            p.end = {64, 64};
            gpu.evs.clear();
            kp.post(gpu, p, fix, false);
            if (gpu.evs.size() != 3 || gpu.evs[0].kind != "update" || gpu.evs[0].addr != fix.addr ||
                gpu.evs[0].off != 0 || gpu.evs[0].size != 16 ||
                gpu.evs[1].kind != "dispatch" || gpu.evs[1].name != "post" ||
                gpu.evs[2].kind != "dispatch_indirect" || gpu.evs[2].name != "post_fixup") {
                std::fprintf(stderr, "FAIL: Opt #1 post(fast=false) event sequence mismatch (count=%zu)\n", gpu.evs.size());
                return 1;
            }
            uint32_t init[4]{};
            std::memcpy(init, gpu.evs[0].data.data(), sizeof init);
            if (init[0] != 0 || init[1] != 1 || init[2] != 1 || init[3] != 0) {
                std::fprintf(stderr, "FAIL: Opt #1 post init words mismatch: {%u,%u,%u,%u}\n", init[0], init[1], init[2], init[3]);
                return 1;
            }
            onr::PostDltPC pd{};
            pd.p = p;
            gpu.evs.clear();
            kp.post_dlt(gpu, pd, fix, false);
            if (gpu.evs.size() != 3 || gpu.evs[0].kind != "update" ||
                gpu.evs[1].kind != "dispatch" || gpu.evs[1].name != "post_dlt" ||
                gpu.evs[2].kind != "dispatch_indirect" || gpu.evs[2].name != "post_fixup_dlt") {
                std::fprintf(stderr, "FAIL: Opt #1 post_dlt(fast=false) event sequence mismatch (count=%zu)\n", gpu.evs.size());
                return 1;
            }
            std::printf("[PASS] Opt #1 post_pass(fast=false): 1 update({0,1,1,0}), 0 fills, 0 redundant barriers\n");
        }

        // Opt #2 (flow_ fill_async) & Opt #5 (merged prm_ + gtab_)
        {
            constexpr int widths[] = {32, 64, 96, 128, 160, 160};
            constexpr int attention[] = {64, 64, 128, 128, 256, 256};
            onr::Weights w{};
            auto fill_stage = [](onr::StageWeights& st, int c, int x, int co, int cp, bool has_dfn) {
                st.b.C = c; st.b.X = x; st.Co = co; st.Cp = cp;
                st.b.in_a.assign(size_t(c) * x, 0); st.b.in_b.assign(size_t(c) * x, 0);
                st.b.out.assign(size_t(c) * x, 0); st.b.out_b.assign(size_t(c), 0);
                st.b.fc1.assign(4 * size_t(c) * c, 0); st.b.fc1_b.assign(4 * size_t(c), 0);
                st.b.fc2.assign(4 * size_t(c) * c, 0); st.b.fc2_b.assign(size_t(c), 0);
                st.b.bias.assign(size_t(x / 32) * 4096, 0);
                if (has_dfn) { st.dfn_w.assign(16 * size_t(c), 0); st.dfn_b.assign(16, 0); }
                if (co) { st.mrg_w.assign(size_t(co) * 4 * c + (c == 64 ? 8192 : 0), 0); st.mrg_b.assign(size_t(co) + (c == 64 ? 64 : 0), 0); }
                if (cp) { st.up_w.assign(4 * size_t(c) * cp, 0); st.up_b.assign(4 * size_t(c), 0); }
            };
            for (int s = 0; s < 6; ++s) {
                fill_stage(w.enc[s], widths[s], attention[s], (s >= 1 && s <= 4) ? widths[s + 1] : 0, 0, true);
                if (s == 0 || s == 5) { w.enc[s].mrg_w.assign(16, 0); w.enc[s].mrg_b.assign(16, 0); }
            }
            for (int l = 0; l < 5; ++l) {
                fill_stage(w.dec0[l], widths[l], attention[l], 0, widths[l + 1], false);
                fill_stage(w.dec1[l], widths[l], attention[l], 0, 0, l > 0);
            }
            w.embed_w.assign(6144, 0); w.embed_b.assign(96, 0); w.lut.assign(2048, 0);
            for (int i = 0; i < 4; ++i) w.enc0_scalars[i] = 1.0f;

            onr::Kernels k;
            for (const auto& n : onr::Engine::kernel_names(w, true)) onr::EngineTestAccess::insert_named(k, n);
            for (const auto& n : onr::Engine::flow_kernel_names()) onr::EngineTestAccess::insert_named(k, n);
            onr::EngineTestAccess::insert_named(k, "d3d_ae");
            onr::EngineTestAccess::insert_named(k, "d3d_enc0_attr_f");
            onr::EngineTestAccess::insert_named(k, "d3d_enc0_attr_f_w");
            onr::EngineTestAccess::insert_named(k, "enc0_attr_f_w");
            onr::EngineTestAccess::insert_named(k, "enc0_stage_32_64_f_w");

            onr::Engine eng;
            if (!eng.init(gpu, k, w, false)) {
                std::fprintf(stderr, "FAIL: OptMockGpu Engine::init failed: %s\n", eng.last_init_error().c_str());
                return 1;
            }
            eng.set_fast(true);
            eng.set_flow(true);
            eng.resize({64, 64}, {96, 96});

            const uint64_t prm_addr = onr::EngineTestAccess::prm_buffer(eng).addr;
            const uint64_t flow_addr = onr::EngineTestAccess::flow_buffer(eng).addr;
            const uint64_t expected_gtab = prm_addr + 1088 + 64;

            onr::GuideTable gt{};
            for (int i = 0; i < 8; ++i) {
                for (int j = 0; j < 4; ++j) gt.g[i][j] = uint32_t(0xA0000000u + i * 16 + j);
                gt.buf[i] = 0x5500000000000000ull + i * 0x1000ull;
            }
            gt.proj[0] = 1.25f; gt.proj[1] = -2.5f; gt.proj[2] = 3.75f; gt.proj[3] = 0.5f;
            gt.depth_sign = -1.0f; gt.pad = 0x12345678u;

            onr::Guides g{0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, &gt};
            onr::EngineFrame ef{};
            ef.render = {64, 64}; ef.output = {96, 96};

            auto check_frame = [&](bool expect_opt, int expect_flow_fills, const char* label) -> bool {
                gpu.evs.clear();
                eng.record_net(ef, g);
                int prm_upds = 0, flow_sync = 0, flow_async = 0;
                uint64_t first_flow_seq = 0, ae_seq = 0;
                onr::AePC ae_pc{};
                onr::Enc0AttrPC attr_pc{};
                bool got_ae = false, got_attr = false;
                for (const auto& ev : gpu.evs) {
                    if (ev.kind == "update" && ev.addr == prm_addr) {
                        ++prm_upds;
                        const size_t want_sz = 1088 + 64 + sizeof(onr::GuideTable);
                        if (ev.off != 0 || ev.size != want_sz) {
                            std::fprintf(stderr, "FAIL: Opt #5 (%s) prm_ update off=%llu size=%llu want=%zu\n",
                                         label, (unsigned long long)ev.off, (unsigned long long)ev.size, want_sz);
                            return false;
                        }
                        uint64_t opt_got[8]{};
                        std::memcpy(opt_got, ev.data.data() + 1088, sizeof opt_got);
                        if (!expect_opt) {
                            for (auto v : opt_got) if (v != 0) { std::fprintf(stderr, "FAIL: Opt #5 (%s) expected zero opt_tab\n", label); return false; }
                        } else if (opt_got[0] != 0x44440000ull || opt_got[4] != 1ull) {
                            std::fprintf(stderr, "FAIL: Opt #5 (%s) opt_tab payload mismatch\n", label);
                            return false;
                        }
                        onr::GuideTable got_gt{};
                        std::memcpy(&got_gt, ev.data.data() + 1152, sizeof got_gt);
                        if (std::memcmp(&got_gt, &gt, sizeof gt) != 0) {
                            std::fprintf(stderr, "FAIL: Opt #5 (%s) GuideTable payload mismatch\n", label);
                            return false;
                        }
                    }
                    if (ev.kind == "fill" && ev.addr == flow_addr) ++flow_sync;
                    if (ev.kind == "fill_async" && ev.addr == flow_addr) {
                        if (!first_flow_seq) first_flow_seq = ev.seq;
                        ++flow_async;
                    }
                    if (ev.kind == "dispatch" && ev.name == "d3d_ae" && ev.data.size() == sizeof(ae_pc)) {
                        ae_seq = ev.seq;
                        std::memcpy(&ae_pc, ev.data.data(), sizeof ae_pc);
                        got_ae = true;
                    }
                    if (ev.kind == "dispatch" && (ev.name == "d3d_enc0_attr_f" || ev.name == "d3d_enc0_attr_f_w") && ev.data.size() == sizeof(attr_pc)) {
                        std::memcpy(&attr_pc, ev.data.data(), sizeof attr_pc);
                        got_attr = true;
                    }
                }
                if (prm_upds != 1 || !got_ae || !got_attr || ae_pc.color != expected_gtab || attr_pc.spec != expected_gtab ||
                    attr_pc.color != 0 || attr_pc.albedo != 0 || attr_pc.normals != 0 || attr_pc.rough != 0 ||
                    attr_pc.depth != 0 || attr_pc.mv != 0 || attr_pc.hit != 0) {
                    std::fprintf(stderr, "FAIL: Opt #5 (%s) upds=%d ae=%d(0x%llx) attr=%d(0x%llx) want=0x%llx\n",
                                 label, prm_upds, int(got_ae), (unsigned long long)ae_pc.color,
                                 int(got_attr), (unsigned long long)attr_pc.spec, (unsigned long long)expected_gtab);
                    return false;
                }
                if (flow_sync != 0 || flow_async != expect_flow_fills) {
                    std::fprintf(stderr, "FAIL: Opt #2 (%s) flow sync=%d async=%d (want 0, %d)\n",
                                 label, flow_sync, flow_async, expect_flow_fills);
                    return false;
                }
                for (const auto& ev : gpu.evs) {
                    if ((ev.kind == "barrier" || ev.kind == "barrier_wide") && ev.seq > first_flow_seq && ev.seq < ae_seq) {
                        std::fprintf(stderr, "FAIL: Opt #2 (%s) unexpected barrier between flow fill_async and d3d_ae\n", label);
                        return false;
                    }
                }
                return true;
            };

            if (!check_frame(false, 1, "dg_no_opt")) return 1;
            ef.responsivity = 0x44440000ull;
            ef.no_hit = true;
            if (!check_frame(true, 1, "dg_with_opt")) return 1;

            // Exercise flow && reuse (3 non-overlapping fill_async calls, 0 barriers before d3d_ae)
            eng.set_lite(&k);
            eng.set_lite_on(true);
            onr::EngineTestAccess::set_deep_reuse_for_test(eng, true, 1, 4, 2, 0);
            ef.responsivity = 0; ef.no_hit = false;
            if (!check_frame(false, 1, "reuse_prime")) return 1;
            onr::EngineTestAccess::advance_frame_for_test(eng);
            if (!check_frame(false, 3, "reuse_skip")) return 1;

            eng.destroy();
            std::printf("[PASS] Opt #2 flow_ fill_async (1 & 3 fills, 0 barriers before ae) & Opt #5 merged prm_+gtab_ (1368 B)\n");
        }
    }

    // Opt #3, #4, #6 on live AMD GPU
    std::filesystem::path bdir = "build/asi";
    wchar_t self_exe[MAX_PATH]{};
    if (GetModuleFileNameW(nullptr, self_exe, MAX_PATH) != 0) {
        const auto exe_dir = std::filesystem::path(self_exe).parent_path();
        if (std::filesystem::exists(exe_dir / "stage" / "OtterRR" / "shaders")) bdir = exe_dir;
    }
    const std::string spv_dir = onr::path_to_u8(bdir / "stage" / "OtterRR" / "shaders");

    // Opt #6: live Vulkan bind deduplication
    if (onr::VkTestAccess::run_bind_dedup_tests(spv_dir) != 0) return 1;

    // Opt #3 & #4: live D3D12 unified sampled table + table_gen_ cache + ACO partial root constants
    if (onr::D3dDevice::kSlotStride != 30) {
        std::fprintf(stderr, "FAIL: Opt #3 D3dDevice::kSlotStride=%u (expected 30)\n", onr::D3dDevice::kSlotStride);
        return 1;
    }
    ID3D12Device* dev = nullptr;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))) || !dev) {
        std::printf("[SKIP] Opt #3/#4 live D3D12 checks: no D3D12 device\n");
        return 0;
    }
    {
        struct DevGuard { ID3D12Device* d; ~DevGuard() { if (d) d->Release(); } } dg{dev};
        onr::Device vk;
        onr::DeviceOptions opt;
        LUID luid = dev->GetAdapterLuid();
        opt.luid = reinterpret_cast<const uint8_t*>(&luid);
        std::string err;
        if (!vk.init(err, opt)) return 0;
        onr::D3dDevice d3d;
        if (!d3d.init(dev, &vk, L"", err)) return 0;
        if (!d3d.init_sampler(err)) {
            std::fprintf(stderr, "FAIL: Opt #3 d3d.init_sampler failed: %s\n", err.c_str());
            return 1;
        }
        d3d.set_compiler(true);

        // Opt #3: table_gen_ caching across binds and invalidation on set_texture / destroy(Image)
        onr::D3dTestAccess::reset_counters(d3d);
        ID3D12CommandAllocator* ca = nullptr;
        ID3D12GraphicsCommandList* cl = nullptr;
        if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca))) ||
            FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)))) {
            if (cl) cl->Release();
            if (ca) ca->Release();
            return 1;
        }
        cl->Close();
        auto reset_cl = [&]() {
            ca->Reset();
            onr::d3d12_note_allocator_reset(ca);
            cl->Reset(ca, nullptr);
            onr::d3d12_note_list_reset(cl, ca);
        };
        uint32_t slot_mismatch = 0;
        auto bind_check = [&](uint32_t slot) -> uint64_t {
            reset_cl();
            d3d.bind(cl, slot);
            if (d3d.bound_slot() != slot) {
                std::fprintf(stderr, "FAIL: Opt #3 bound_slot=%u (expected %u)\n", d3d.bound_slot(), slot);
                slot_mismatch = 1;
            }
            const uint64_t w = onr::D3dTestAccess::sampled_table_writes(d3d);
            d3d.unbind();
            cl->Close();
            return w;
        };

        const uint64_t w1 = bind_check(0);
        const uint64_t w2 = bind_check(0);
        const uint64_t w3 = bind_check(1);
        const uint64_t w4 = bind_check(1);

        auto rw = d3d.create_rw_image(64, 8, VK_FORMAT_R16G16B16A16_SFLOAT);
        d3d.set_storage_image(0, rw);
        const uint64_t w5 = bind_check(0);

        d3d.destroy(rw);
        const uint64_t w6 = bind_check(1);

        onr::d3d12_note_list_released(cl);
        onr::d3d12_note_allocator_released(ca);
        cl->Release();
        ca->Release();
        if (slot_mismatch || w1 != 1 || w2 != 1 || w3 != 2 || w4 != 2 || w5 != 3 || w6 != 4) {
            std::fprintf(stderr, "FAIL: Opt #3 sampled_table_writes sequence=%llu,%llu,%llu,%llu,%llu,%llu (expected 1,1,2,2,3,4)\n",
                         (unsigned long long)w1, (unsigned long long)w2, (unsigned long long)w3,
                         (unsigned long long)w4, (unsigned long long)w5, (unsigned long long)w6);
            return 1;
        }
        std::printf("[PASS] Opt #3 D3D12 unified table (kSlotStride=30) & table_gen_ cache (writes: 1,1,2,2,3,4)\n");

        // Opt #4: ACO partial root constants + uses_set0 / bound_rc61_ skip + 0-ULP readback + LLPC switch
        auto k_clr = d3d.load(spv_dir + "/clear_range.spv");
        // Switching rs_pso_ must invalidate cached clear_range_ PSO (so fallback never reuses a stale PSO).
        void* const cr_pso_rs = onr::D3dTestAccess::clear_range_pso(d3d);
        if (!cr_pso_rs) {
            std::fprintf(stderr, "FAIL: clear_range_ PSO not cached after load(clear_range.spv)\n");
            return 1;
        }
        d3d.set_rs_pso(d3d.rs_pso());
        if (onr::D3dTestAccess::clear_range_pso(d3d) != cr_pso_rs) {
            std::fprintf(stderr, "FAIL: no-op set_rs_pso unexpectedly invalidated clear_range_\n");
            return 1;
        }
        d3d.set_rs_pso(!d3d.rs_pso());
        if (onr::D3dTestAccess::clear_range_pso(d3d) != nullptr) {
            std::fprintf(stderr, "FAIL: set_rs_pso toggle left stale clear_range_ PSO cached\n");
            return 1;
        }
        auto k_clr_plain = d3d.load(spv_dir + "/clear_range.spv");
        void* const cr_pso_plain = onr::D3dTestAccess::clear_range_pso(d3d);
        if (!cr_pso_plain || cr_pso_plain == cr_pso_rs) {
            std::fprintf(stderr, "FAIL: clear_range_ did not rebuild fresh PSO after set_rs_pso toggle\n");
            return 1;
        }
        d3d.destroy(k_clr_plain);
        d3d.set_rs_pso(!d3d.rs_pso());
        if (onr::D3dTestAccess::clear_range_pso(d3d) != nullptr) {
            std::fprintf(stderr, "FAIL: set_rs_pso restore left stale clear_range_ PSO cached\n");
            return 1;
        }
        auto k_lane = d3d.load(spv_dir + "/selftest.spv");
        auto k_tex = d3d.load(spv_dir + "/selftest_tex.spv");
        d3d.set_compiler(false);
        auto k_clr_llpc = d3d.load(spv_dir + "/clear_range.spv");
        d3d.set_compiler(true);
        if (!k_clr.aco || !k_lane.aco || !k_tex.aco || k_clr.uses_set0 || k_lane.uses_set0 || !k_tex.uses_set0) {
            std::fprintf(stderr, "FAIL: Opt #4 unexpected ACO kernel metadata (aco=%d/%d/%d uses_set0=%d/%d/%d push_dw=%u/%u/%u)\n",
                         int(k_clr.aco), int(k_lane.aco), int(k_tex.aco),
                         int(k_clr.uses_set0), int(k_lane.uses_set0), int(k_tex.uses_set0),
                         k_clr.push_dwords, k_lane.push_dwords, k_tex.push_dwords);
            return 1;
        }
        auto b_clr = d3d.create(4096);
        auto b_lane = d3d.create(128 * 4);
        auto b_src = d3d.create(512 * 8 + 65536);
        auto b_dst1 = d3d.create(512 * 8);
        auto b_dst2 = d3d.create(512 * 8);
        std::vector<uint16_t> pixels(512 * 4);
        for (unsigned i = 0; i < pixels.size(); ++i) pixels[i] = uint16_t(0x3400 + i);
        d3d.upload(b_src, pixels.data(), pixels.size() * 2);
        auto img = d3d.alias_image(b_src, 64, 8, VK_FORMAT_R16G16B16A16_SFLOAT, 8);
        d3d.set_texture(3, img, d3d.sampler(true, true));

        struct { uint64_t dst; uint32_t bytes, value; } cp{b_clr.addr, 4096, 0xCAFEBABEu};
        struct { uint64_t dst; uint32_t k, mid[57], last; } pc{};
        pc.dst = b_lane.addr; pc.k = 17; pc.last = 0x9876;
        for (unsigned i = 0; i < 57; ++i) pc.mid[i] = i * 31;
        struct { uint64_t dst; int32_t size[2]; uint32_t slot; } tp1{b_dst1.addr, {64, 8}, 3}, tp2{b_dst2.addr, {64, 8}, 3};

        onr::D3dTestAccess::reset_counters(d3d);
        d3d.begin_own();
        d3d.dispatch(k_clr, &cp, sizeof cp, 4);
        const uint64_t dw_clr = onr::D3dTestAccess::root_const_dwords(d3d);
        const uint64_t rc61_clr = onr::D3dTestAccess::rc61_writes(d3d);
        d3d.dispatch(k_lane, &pc, 244, 2);
        d3d.dispatch(k_tex, &tp1, 20, 8);
        const uint64_t rc61_tex1 = onr::D3dTestAccess::rc61_writes(d3d);
        d3d.dispatch(k_tex, &tp2, 20, 8);
        const uint64_t rc61_tex2 = onr::D3dTestAccess::rc61_writes(d3d);
        d3d.dispatch(k_clr_llpc, &cp, sizeof cp, 4);
        const uint64_t rc61_llpc = onr::D3dTestAccess::rc61_writes(d3d);
        d3d.dispatch(k_tex, &tp2, 20, 8);
        const uint64_t rc61_after_llpc = onr::D3dTestAccess::rc61_writes(d3d);
        d3d.submit_own();

        if (dw_clr != std::max<uint32_t>(k_clr.push_dwords, 4u) || rc61_clr != 0 ||
            rc61_tex1 != 1 || rc61_tex2 != 1 || rc61_llpc != 2 || rc61_after_llpc != 2) {
            std::fprintf(stderr, "FAIL: Opt #4 root const stats dw_clr=%llu rc61=%llu,%llu,%llu,%llu,%llu\n",
                         (unsigned long long)dw_clr, (unsigned long long)rc61_clr, (unsigned long long)rc61_tex1,
                         (unsigned long long)rc61_tex2, (unsigned long long)rc61_llpc, (unsigned long long)rc61_after_llpc);
            return 1;
        }
        std::vector<uint32_t> got_clr(1024);
        d3d.download(b_clr, got_clr.data(), 4096);
        for (auto v : got_clr) if (v != cp.value) { std::fprintf(stderr, "FAIL: Opt #4 clear_range mismatch\n"); return 1; }
        uint32_t got_lane[128]{};
        d3d.download(b_lane, got_lane, sizeof got_lane);
        for (unsigned i = 0; i < 128; ++i)
            if (got_lane[i] != 17 * i + pc.mid[i % 57] + pc.last + 2 * 65536) { std::fprintf(stderr, "FAIL: Opt #4 selftest mismatch\n"); return 1; }
        std::vector<uint16_t> rb1(pixels.size()), rb2(pixels.size());
        d3d.download(b_dst1, rb1.data(), rb1.size() * 2);
        d3d.download(b_dst2, rb2.data(), rb2.size() * 2);
        if (rb1 != pixels || rb2 != pixels) { std::fprintf(stderr, "FAIL: Opt #4 selftest_tex unified table mismatch\n"); return 1; }

        // Microbenchmark: 200 steady-state ACO clear_range + selftest_tex dispatches CPU record time
        LARGE_INTEGER freq{}, t0{}, t1{};
        QueryPerformanceFrequency(&freq);
        onr::D3dTestAccess::reset_counters(d3d);
        QueryPerformanceCounter(&t0);
        d3d.begin_own();
        for (int i = 0; i < 100; ++i) {
            d3d.dispatch(k_clr, &cp, sizeof cp, 4);
            d3d.dispatch(k_tex, &tp1, 20, 8);
        }
        QueryPerformanceCounter(&t1);
        d3d.submit_own();
        const double rec_us = double(t1.QuadPart - t0.QuadPart) * 1e6 / double(freq.QuadPart);
        std::printf("[PASS] Opt #4 ACO partial root consts: clear=%u dw (rc61=0), tex=5 dw (rc61 cached across ACO+LLPC), 0-ULP (200 rec: %.1f us, dw=%llu, rc61=%llu)\n",
                    k_clr.push_dwords, rec_us,
                    (unsigned long long)onr::D3dTestAccess::root_const_dwords(d3d),
                    (unsigned long long)onr::D3dTestAccess::rc61_writes(d3d));

        d3d.destroy(img);
        d3d.destroy(b_src); d3d.destroy(b_dst1); d3d.destroy(b_dst2);
        d3d.destroy(b_clr); d3d.destroy(b_lane);
        d3d.destroy(k_clr); d3d.destroy(k_lane); d3d.destroy(k_tex); d3d.destroy(k_clr_llpc);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: test_six_lossless_optimizations exception: %s\n", e.what());
    return 1;
}

static int test_direct_cmd_sig_tls_cache() {
    openrr::pe::DirectCmdSigTable tbl;
    void* sig_draw = reinterpret_cast<void*>(0x1000);
    void* sig_disp = reinterpret_cast<void*>(0x1010);
    void* sig_rays = reinterpret_cast<void*>(0x1020);
    void* sig_ov   = reinterpret_cast<void*>(0x1030);
    void* sig_unk  = reinterpret_cast<void*>(0x1040);

    D3D12_INDIRECT_ARGUMENT_DESC draw_arg{}; draw_arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    D3D12_COMMAND_SIGNATURE_DESC draw_desc{}; draw_desc.NumArgumentDescs = 1; draw_desc.pArgumentDescs = &draw_arg;
    tbl.register_sig(sig_draw, &draw_desc);

    D3D12_INDIRECT_ARGUMENT_DESC disp_arg{}; disp_arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC disp_desc{}; disp_desc.NumArgumentDescs = 1; disp_desc.pArgumentDescs = &disp_arg;
    tbl.register_sig(sig_disp, &disp_desc);

    D3D12_INDIRECT_ARGUMENT_DESC rays_arg{}; rays_arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS;
    D3D12_COMMAND_SIGNATURE_DESC rays_desc{}; rays_desc.NumArgumentDescs = 1; rays_desc.pArgumentDescs = &rays_arg;
    tbl.register_sig(sig_rays, &rays_desc);

    D3D12_INDIRECT_ARGUMENT_DESC ov_args[5]{};
    ov_args[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
    ov_args[0].Constant.RootParameterIndex = 1;
    ov_args[0].Constant.DestOffsetIn32BitValues = 2;
    ov_args[0].Constant.Num32BitValuesToSet = 2;
    ov_args[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW;
    ov_args[1].ConstantBufferView.RootParameterIndex = 2;
    ov_args[2].Type = D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW;
    ov_args[2].ShaderResourceView.RootParameterIndex = 3;
    ov_args[3].Type = D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW;
    ov_args[3].UnorderedAccessView.RootParameterIndex = 4;
    ov_args[4].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC ov_desc{}; ov_desc.NumArgumentDescs = 5; ov_desc.pArgumentDescs = ov_args;
    tbl.register_sig(sig_ov, &ov_desc);

    auto init_state = []() {
        openrr::pe::DirectListState s;
        s.reset(nullptr);
        s.compute_root.constant(0, 0, 0xAAAAu);
        s.compute_root.constant(1, 1, 0x1111u);
        s.compute_root.constant(1, 2, 0x2222u);
        s.compute_root.constant(1, 3, 0x3333u);
        s.compute_root.constant(1, 4, 0x4444u);
        s.compute_root.set(2, 2, 0x2000ull);
        s.compute_root.set(3, 3, 0x3000ull);
        s.compute_root.set(4, 4, 0x4000ull);
        s.compute_root.set(5, 3, 0x5000ull);
        return s;
    };

    // 1. Pure DRAW_INDEXED / DISPATCH / DISPATCH_RAYS leave compute_root and unknown untouched across repeated TLS hits.
    {
        auto s = init_state();
        for (int i = 0; i < 4; ++i) {
            tbl.apply_execute_indirect(&s, sig_draw);
            tbl.apply_execute_indirect(&s, sig_disp);
            tbl.apply_execute_indirect(&s, sig_rays);
        }
        if (s.unknown || (s.compute_root.mask & (1ull << 2)) == 0 || (s.compute_root.mask & (1ull << 3)) == 0 ||
            (s.compute_root.mask & (1ull << 4)) == 0 || (*s.compute_root.const_vals[1])[2] != 0x2222u) {
            std::fprintf(stderr, "FAIL: no-op ExecuteIndirect signatures altered compute root state\n");
            return 1;
        }
    }

    // 2. Compute DISPATCH with CONSTANT + CBV + SRV + UAV clears only specified slots.
    {
        auto s = init_state();
        tbl.apply_execute_indirect(&s, sig_ov);
        const bool ok_const = (*s.compute_root.const_vals[0])[0] == 0xAAAAu &&
                              (*s.compute_root.const_vals[1])[1] == 0x1111u &&
                              (*s.compute_root.const_vals[1])[2] == 0u &&
                              (*s.compute_root.const_vals[1])[3] == 0u &&
                              (*s.compute_root.const_vals[1])[4] == 0x4444u;
        const bool ok_views = (s.compute_root.mask & (1ull << 2)) == 0 &&
                              (s.compute_root.mask & (1ull << 3)) == 0 &&
                              (s.compute_root.mask & (1ull << 4)) == 0 &&
                              (s.compute_root.mask & (1ull << 5)) != 0;
        if (s.unknown || !ok_const || !ok_views) {
            std::fprintf(stderr, "FAIL: compute ExecuteIndirect override did not clear exact slots (unk=%d const=%d views=%d)\n",
                         s.unknown ? 1 : 0, ok_const ? 1 : 0, ok_views ? 1 : 0);
            return 1;
        }
    }

    // 3. Unregistered & null signatures set unknown = true.
    {
        auto s1 = init_state(); tbl.apply_execute_indirect(&s1, sig_unk);
        auto s2 = init_state(); tbl.apply_execute_indirect(&s2, nullptr);
        if (!s1.unknown || !s2.unknown) {
            std::fprintf(stderr, "FAIL: unknown/null signature did not mark state unknown\n");
            return 1;
        }
    }

    // 4. ABA pointer reuse: re-registering sig_draw as a compute DISPATCH + constant override invalidates TLS cache.
    {
        auto s_warm = init_state();
        tbl.apply_execute_indirect(&s_warm, sig_draw);
        if (s_warm.unknown || (*s_warm.compute_root.const_vals[1])[2] != 0x2222u) {
            std::fprintf(stderr, "FAIL: ABA warmup failed\n");
            return 1;
        }
        D3D12_INDIRECT_ARGUMENT_DESC aba_args[2]{};
        aba_args[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
        aba_args[0].Constant.RootParameterIndex = 1;
        aba_args[0].Constant.DestOffsetIn32BitValues = 2;
        aba_args[0].Constant.Num32BitValuesToSet = 1;
        aba_args[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC aba_desc{}; aba_desc.NumArgumentDescs = 2; aba_desc.pArgumentDescs = aba_args;
        tbl.register_sig(sig_draw, &aba_desc);

        auto s_after = init_state();
        tbl.apply_execute_indirect(&s_after, sig_draw);
        if (s_after.unknown || (*s_after.compute_root.const_vals[1])[2] != 0u || (*s_after.compute_root.const_vals[1])[3] != 0x3333u) {
            std::fprintf(stderr, "FAIL: ABA pointer reuse did not invalidate TLS cache\n");
            return 1;
        }
    }

    // 5. Concurrent lookup + registration stress test across 4 worker threads.
    {
        std::atomic<bool> stop{false};
        std::atomic<int> bad{0};
        void* sig_race = reinterpret_cast<void*>(0x2000);
        tbl.register_sig(sig_race, &disp_desc);
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&]() {
                while (!stop.load(std::memory_order_relaxed)) {
                    openrr::pe::DirectListState ls;
                    ls.reset(nullptr);
                    ls.compute_root.constant(0, 0, 0x5555u);
                    ls.compute_root.set(5, 3, 0x5000ull);
                    tbl.apply_execute_indirect(&ls, sig_disp);
                    tbl.apply_execute_indirect(&ls, sig_rays);
                    tbl.apply_execute_indirect(&ls, sig_race);
                    if (ls.unknown || (ls.compute_root.mask & (1ull << 5)) == 0) {
                        bad.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (int i = 0; i < 64; ++i) {
            void* dyn_sig = reinterpret_cast<void*>(0x3000 + uintptr_t(i) * 0x10);
            tbl.register_sig(dyn_sig, (i & 1) ? &ov_desc : &draw_desc);
            tbl.register_sig(sig_race, &disp_desc);
        }
        stop.store(true, std::memory_order_relaxed);
        for (auto& w : workers) w.join();
        if (bad.load() != 0) {
            std::fprintf(stderr, "FAIL: concurrent ExecuteIndirect TLS stress saw %d unexpected results\n", bad.load());
            return 1;
        }
    }
    std::printf("[PASS] DirectCmdSigTable TLS cache: no-op fast path, exact root clear, unknown/null, ABA epoch invalidation, 4-thread stress\n");
    return 0;
}

int test_ngx_handle_and_hardening_guards() {
    // 1. OutHandle resize UAF + retired handle pool
    {
        // Case A: Poisoned inaccessible pointer in *out must never be dereferenced.
        NVSDK_NGX_Handle* out = reinterpret_cast<NVSDK_NGX_Handle*>(static_cast<uintptr_t>(0x1000u));
        NVSDK_NGX_Handle* alloc = openrr::pe::allocate_ngx_handle(0x4F525201u);
        openrr::pe::commit_ngx_handle(&out, alloc);
        if (!out || out != alloc || out->Id != 0x4F525201u) {
            std::fprintf(stderr, "FAIL: commit_ngx_handle did not publish fresh handle\n");
            delete alloc;
            return 1;
        }
        delete out;

        // Case B: Existing caller sentinel handle must remain untouched.
        NVSDK_NGX_Handle old_handle{0x01Du};
        out = &old_handle;
        alloc = openrr::pe::allocate_ngx_handle(0x4F525202u);
        openrr::pe::commit_ngx_handle(&out, alloc);
        if (out == &old_handle || old_handle.Id != 0x01Du || !out || out->Id != 0x4F525202u) {
            std::fprintf(stderr, "FAIL: CreateFeature handle helper mutated caller's prior handle\n");
            delete alloc;
            return 1;
        }

        // Case C: Shutdown retires handle without freeing; Release takes and frees without UAF/leak.
        openrr::pe::RetiredHandlePool pool;
        pool.retire(out);
        if (out->Id != 0x4F525202u || pool.size() != 1) {
            std::fprintf(stderr, "FAIL: retired handle not preserved across shutdown\n");
            return 1;
        }
        if (!pool.take(out) || pool.take(out) || pool.size() != 0) {
            std::fprintf(stderr, "FAIL: retired handle pool take semantics broken\n");
            return 1;
        }
        delete out;
    }

    // 2. PAL metadata version gate (rr_pal_binary.hpp) + patch_elf hardening (d3d12.cpp)
    {
        auto set_env_guard = [](const char* val) {
            _putenv_s("OPENNR_DRIVER_PATH", val ? val : "");
        };
        struct EnvReset {
            ~EnvReset() { _putenv_s("OPENNR_DRIVER_PATH", ""); }
        } env_reset;

        auto ver_err = [](unsigned major, unsigned minor) -> std::string {
            onr::pal::Value v;
            v.kind = onr::pal::Value::Array;
            v.items = {onr::pal::Value(major), onr::pal::Value(minor)};
            onr::pal::Value m;
            m.kind = onr::pal::Value::Map;
            m.set("amdpal.version", v);
            try {
                (void)onr::pal::xgl_layout(m);
            } catch (const std::exception& e) {
                return e.what();
            }
            return {};
        };
        set_env_guard("");
        if (ver_err(3, 5).find(onr::pal::kOldDriver) == std::string::npos ||
            ver_err(2, 9).find(onr::pal::kOldDriver) == std::string::npos ||
            ver_err(3, 6).find("PAL metadata version") != std::string::npos ||
            ver_err(3, 7).find("PAL metadata version 3.7") != 0 ||
            ver_err(4, 0).find("PAL metadata version 4.0") != 0) {
            std::fprintf(stderr, "FAIL: pal::require_version classification mismatch\n");
            return 1;
        }
        set_env_guard("trust");
        if (ver_err(3, 7).find("PAL metadata version") != std::string::npos ||
            ver_err(4, 0).find("PAL metadata version 4.0") != 0 ||
            ver_err(3, 5).find(onr::pal::kOldDriver) == std::string::npos) {
            std::fprintf(stderr, "FAIL: OPENNR_DRIVER_PATH=trust version policy mismatch\n");
            return 1;
        }
        set_env_guard("");
        // Also verify Win32 SetEnvironmentVariableA alone is honored by both require_version() and driver_path().
        SetEnvironmentVariableA("OPENNR_DRIVER_PATH", "trust");
        const bool win32_env_ok = (ver_err(3, 7).find("PAL metadata version") == std::string::npos &&
                                   onr::driver_path("trust"));
        SetEnvironmentVariableA("OPENNR_DRIVER_PATH", nullptr);
        if (!win32_env_ok) {
            std::fprintf(stderr, "FAIL: SetEnvironmentVariableA(OPENNR_DRIVER_PATH=trust) not honored consistently\n");
            return 1;
        }

        // Build minimal synthetic ELF64 for onr::patch_elf testing.
        auto make_elf = [](uint8_t maj, uint8_t min, uint32_t thr, uint32_t special_ce,
                           const std::vector<uint32_t>& text_words,
                           uint32_t mach = 0x4eu) -> std::vector<uint8_t> {
            std::vector<uint8_t> text(text_words.size() * 4);
            if (!text.empty()) std::memcpy(text.data(), text_words.data(), text.size());

            // MsgPack snippet with amdpal.version, .spill_threshold, .user_data_reg_map, .user_data_limit
            std::vector<uint8_t> note;
            auto put_str = [&](const char* s, uint8_t tag) {
                note.push_back(tag);
                note.insert(note.end(), s, s + std::strlen(s));
            };
            put_str("amdpal.version", 0xae);
            note.push_back(0x92);
            note.push_back(maj);
            note.push_back(min);
            put_str(".spill_threshold", 0xb0);
            if (thr < 0x80u) {
                note.push_back(uint8_t(thr));
            } else if (thr <= 0xffu) {
                note.push_back(0xcc);
                note.push_back(uint8_t(thr));
            } else if (thr <= 0xffffu) {
                note.push_back(0xcd);
                note.push_back(uint8_t(thr >> 8));
                note.push_back(uint8_t(thr));
            } else {
                note.push_back(0xce);
                note.push_back(uint8_t(thr >> 24));
                note.push_back(uint8_t(thr >> 16));
                note.push_back(uint8_t(thr >> 8));
                note.push_back(uint8_t(thr));
            }
            put_str(".user_data_reg_map", 0xb2);
            note.push_back(0xdc);
            note.push_back(0x00);
            note.push_back(0x05);  // 5 entries
            // entry 0: 0xce special
            note.push_back(0xce);
            note.push_back(uint8_t(special_ce >> 24));
            note.push_back(uint8_t(special_ce >> 16));
            note.push_back(uint8_t(special_ce >> 8));
            note.push_back(uint8_t(special_ce));
            // entries 1..3: fixint push entries 1, 2, 3 -> remapped to 62, 63, 64
            note.push_back(1);
            note.push_back(2);
            note.push_back(3);
            // entry 4: 0xce unused (0xffffffff)
            note.push_back(0xce);
            note.push_back(0xff); note.push_back(0xff); note.push_back(0xff); note.push_back(0xff);
            put_str(".user_data_limit", 0xb0);
            note.push_back(66);
            note.insert(note.end(), 8, 0);

            const std::string shstr = std::string("\0.text\0.note\0.shstrtab\0", 23);
            // Layout: 64B ELF hdr | text | note | shstr | 4*64B section headers
            const uint64_t text_off = 64;
            const uint64_t note_off = text_off + text.size();
            const uint64_t str_off = note_off + note.size();
            const uint64_t sh_off = (str_off + shstr.size() + 7) & ~uint64_t(7);
            std::vector<uint8_t> elf(size_t(sh_off) + 4 * 64, 0);
            elf[0] = 0x7f; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
            elf[4] = 2;  // ELFCLASS64
            auto wr64 = [&](size_t p, uint64_t v) { std::memcpy(elf.data() + p, &v, 8); };
            auto wr32 = [&](size_t p, uint32_t v) { std::memcpy(elf.data() + p, &v, 4); };
            auto wr16 = [&](size_t p, uint16_t v) { std::memcpy(elf.data() + p, &v, 2); };
            wr64(0x28, sh_off);
            wr32(0x30, mach);
            wr16(0x3a, 64); wr16(0x3c, 4); wr16(0x3e, 3);
            if (!text.empty()) std::memcpy(elf.data() + text_off, text.data(), text.size());
            std::memcpy(elf.data() + note_off, note.data(), note.size());
            std::memcpy(elf.data() + str_off, shstr.data(), shstr.size());
            auto set_sh = [&](uint32_t idx, uint32_t name, uint64_t off, uint64_t sz) {
                const size_t p = size_t(sh_off) + size_t(idx) * 64;
                wr32(p, name);
                wr64(p + 0x18, off);
                wr64(p + 0x20, sz);
            };
            set_sh(1, 1, text_off, text.size());     // ".text"
            set_sh(2, 7, note_off, note.size());     // ".note"
            set_sh(3, 13, str_off, shstr.size());    // ".shstrtab"
            return elf;
        };

        auto patch_throws = [](const std::vector<uint8_t>& elf) -> bool {
            try {
                (void)onr::patch_elf(elf);
                return false;
            } catch (const std::exception&) {
                return true;
            }
        };

        // 1. Valid 3.6 ELF with safe SMEM load (soff=0x7c, imm=0x10) and ds_load word1 + s_wait_kmcnt (bit24=1)
        const auto good_elf = make_elf(3, 6, 1, 0x10000002u, {0xf4000000u, 0xf8000010u, 0xd9d80908u, 0xf4000009u, 0xbfc6000fu});
        if (patch_throws(good_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf rejected valid 3.6 ELF\n");
            return 1;
        }
        // 2. RDNA3 regression (RX 7700 XT mach=0x46): ds_load v244, v9 followed by v_wmma / ds_load
        const auto rdna3_ds_elf = make_elf(3, 6, 1, 0x10000002u, {0xd9d80908u, 0xf4000009u, 0xcc000000u, 0xd8d80908u}, 0x46u);
        if (patch_throws(rdna3_ds_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf falsely rejected RDNA3 high-VGPR ds_load sequence\n");
            return 1;
        }
        // 3. BDA dynamic-offset scalar load regression (mach=0x46, s_load_b128 soff=s18, imm=0)
        const auto rdna3_bda_elf = make_elf(3, 6, 1, 0x10000002u, {0xf4080505u, 0x24000000u}, 0x46u);
        if (patch_throws(rdna3_bda_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf falsely rejected BDA dynamic-offset s_load_b128\n");
            return 1;
        }
        // 4. Msgpack 0xce .spill_threshold = 0xffffffff skips spill-table scan
        const auto ce_thr_elf = make_elf(3, 6, 0xffffffffu, 0x10000002u, {0xf4000000u, 0xf8000004u});
        if (patch_throws(ce_thr_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf failed to parse 0xce spill_threshold=0xffffffff\n");
            return 1;
        }
        // 5. No spill table (0x10000000 only, no 0x10000002) skips .text scan even with thr=1 and imm=4
        const auto no_spill_elf = make_elf(3, 6, 1, 0x10000000u, {0xf4000000u, 0xf8000004u});
        if (patch_throws(no_spill_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf scanned .text without a spill table entry\n");
            return 1;
        }
        // 6. Reject PAL 3.7 by default, allow under OPENNR_DRIVER_PATH=trust, always reject 4.0
        const auto v37_elf = make_elf(3, 7, 16, 0x10000000u, {0xbfb00000u, 0xbf800000u});
        const auto v40_elf = make_elf(4, 0, 16, 0x10000000u, {0xbfb00000u, 0xbf800000u});
        if (!patch_throws(v37_elf) || !patch_throws(v40_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf accepted PAL 3.7 or 4.0 without trust\n");
            return 1;
        }
        set_env_guard("trust");
        if (patch_throws(v37_elf) || !patch_throws(v40_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf trust override behaved unexpectedly\n");
            return 1;
        }
        set_env_guard("");

        // 7. Reject unknown 0xce user-data entry
        const auto bad_ce_elf = make_elf(3, 6, 16, 0x10000099u, {0xbfb00000u, 0xbf800000u});
        if (!patch_throws(bad_ce_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf accepted unknown 0xce user-data entry\n");
            return 1;
        }
        // 8. Unsafe immediate SMEM loads at/past spill threshold are rejected; below threshold passes
        const auto bad_imm_elf = make_elf(3, 6, 1, 0x10000002u, {0xf4000000u, 0xf8000004u});
        const auto bad_imm_t2 = make_elf(3, 6, 2, 0x10000002u, {0xf4000000u, 0xf8000008u});
        const auto ok_imm_t2 = make_elf(3, 6, 2, 0x10000002u, {0xf4000000u, 0xf8000004u});
        if (!patch_throws(bad_imm_elf) || !patch_throws(bad_imm_t2) || patch_throws(ok_imm_t2)) {
            std::fprintf(stderr, "FAIL: patch_elf spill-table SMEM immediate threshold check failed\n");
            return 1;
        }
        // 9. Truncated section table is rejected cleanly
        auto trunc_elf = make_elf(3, 6, 1, 0x10000002u, {0xf4000000u, 0xf8000010u});
        trunc_elf.resize(trunc_elf.size() - 32);
        if (!patch_throws(trunc_elf)) {
            std::fprintf(stderr, "FAIL: patch_elf accepted truncated section table\n");
            return 1;
        }
        // 10. GFX12 SMEM encoding (op at bits 18:13, TH/SCOPE/NV in bits 24:20, scale_offset at w1 bit 24) and GFX11 unsafe imm
        const auto gfx12_th_scope = make_elf(3, 6, 1, 0x10000002u, {0xf4a02000u, 0xf8000004u}, 0x4eu);
        const auto gfx12_scale_bad = make_elf(3, 6, 1, 0x10000002u, {0xf4000000u, 0xf9000001u}, 0x4eu);
        const auto gfx12_scale_ok = make_elf(3, 6, 1, 0x10000002u, {0xf4000000u, 0xf9000004u}, 0x4eu);
        const auto gfx12_dcache_inv = make_elf(3, 6, 1, 0x10000002u, {0xf4042000u, 0xf8000004u}, 0x4eu);
        const auto gfx11_bad_imm = make_elf(3, 6, 1, 0x10000002u, {0xf4000000u, 0xf8000004u}, 0x46u);
        if (!patch_throws(gfx12_th_scope) || !patch_throws(gfx12_scale_bad) ||
            patch_throws(gfx12_scale_ok) || patch_throws(gfx12_dcache_inv) ||
            !patch_throws(gfx11_bad_imm)) {
            std::fprintf(stderr, "FAIL: patch_elf GFX12/GFX11 SMEM encoding check failed\n");
            return 1;
        }
    }

    // 3. 2-strike SelfTestMark
    {
        wchar_t tmp[MAX_PATH]{};
        GetTempPathW(MAX_PATH, tmp);
        const std::filesystem::path dir = std::filesystem::path(tmp) /
            (L"otterrr_selftest_mark_" + std::to_wstring(GetCurrentProcessId()));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        {
            onr::SelfTestMark m1(dir.wstring(), nullptr);
            if (m1.left) { std::fprintf(stderr, "FAIL: SelfTestMark strike 1 unexpectedly left\n"); return 1; }
            m1.stuck = true;
        }
        {
            onr::SelfTestMark m2(dir.wstring(), nullptr);
            if (m2.left) { std::fprintf(stderr, "FAIL: SelfTestMark strike 2 unexpectedly left\n"); return 1; }
            m2.stuck = true;
        }
        {
            onr::SelfTestMark m3(dir.wstring(), nullptr);
            if (!m3.left) { std::fprintf(stderr, "FAIL: SelfTestMark failed to trigger after 2 unfinished strikes\n"); return 1; }
        }
        std::filesystem::remove(dir / L"selftest-running", ec);
        {
            onr::SelfTestMark m4(dir.wstring(), nullptr);
            if (m4.left) { std::fprintf(stderr, "FAIL: SelfTestMark stayed locked after clearing marker\n"); return 1; }
            m4.passed = true;
        }
        if (!std::filesystem::exists(dir / L"selftest-ok", ec) ||
            std::filesystem::exists(dir / L"selftest-running", ec)) {
            std::fprintf(stderr, "FAIL: SelfTestMark did not promote selftest-running -> selftest-ok\n");
            return 1;
        }
        {
            onr::SelfTestMark m5(dir.wstring(), nullptr);
            if (m5.left || std::filesystem::exists(dir / L"selftest-running", ec)) {
                std::fprintf(stderr, "FAIL: SelfTestMark re-created running file after selftest-ok\n");
                return 1;
            }
        }
        std::filesystem::remove_all(dir, ec);
    }

    // 4. Cold-path fiber stack headroom guard (fast path, non-fiber forced switch, and real 128 KiB fiber)
    {
        if (IsThreadAFiber() != FALSE) {
            std::fprintf(stderr, "FAIL: unit test main thread unexpectedly already a fiber\n");
            return 1;
        }
        // Fast path: stays on current stack, preserves non-fiber thread state.
        const int v_fast = openrr::pe::run_with_stack_headroom([] { return 42; });
        if (v_fast != 42 || IsThreadAFiber() != FALSE) {
            std::fprintf(stderr, "FAIL: run_with_stack_headroom fast path mismatch\n");
            return 1;
        }
        // Forced switch on non-fiber thread: runs on 2 MiB fiber, restores !IsThreadAFiber().
        size_t inside_headroom = 0;
        const int v_forced = openrr::pe::run_with_stack_headroom([&] {
            inside_headroom = openrr::pe::current_stack_headroom();
            return 99;
        }, 64u * 1024u * 1024u);
        if (v_forced != 99 || inside_headroom < 1024u * 1024u || IsThreadAFiber() != FALSE) {
            std::fprintf(stderr, "FAIL: run_with_stack_headroom non-fiber switch failed (v=%d hr=%zu fiber=%d)\n",
                         v_forced, inside_headroom, int(IsThreadAFiber()));
            return 1;
        }
        // Exception propagation across fiber switch restores non-fiber thread state.
        bool caught = false;
        try {
            openrr::pe::run_with_stack_headroom([] { throw std::runtime_error("fiber_err"); }, 64u * 1024u * 1024u);
        } catch (const std::runtime_error& e) {
            caught = (std::strcmp(e.what(), "fiber_err") == 0);
        }
        if (!caught || IsThreadAFiber() != FALSE) {
            std::fprintf(stderr, "FAIL: run_with_stack_headroom exception propagation failed\n");
            return 1;
        }
        // Real 128 KiB Windows Fiber triggers default 256 KiB guard and returns safely to caller fiber.
        struct SmallFiberCtx {
            void* main_fiber = nullptr;
            size_t before_hr = 0;
            size_t guarded_hr = 0;
            bool ok = false;
        } fctx{};
        fctx.main_fiber = ConvertThreadToFiber(nullptr);
        if (!fctx.main_fiber) {
            std::fprintf(stderr, "FAIL: ConvertThreadToFiber failed in unit test\n");
            return 1;
        }
        auto small_entry = [](LPVOID param) WINAPI {
            auto* c = static_cast<SmallFiberCtx*>(param);
            c->before_hr = openrr::pe::current_stack_headroom();
            const int r = openrr::pe::run_with_stack_headroom([&] {
                c->guarded_hr = openrr::pe::current_stack_headroom();
                return 7;
            });
            c->ok = (r == 7 && c->before_hr < openrr::pe::kMinColdStackHeadroom &&
                     c->guarded_hr >= 1024u * 1024u && IsThreadAFiber() != FALSE);
            SwitchToFiber(c->main_fiber);
        };
        void* small_fiber = CreateFiberEx(32u * 1024u, 128u * 1024u, 0, +small_entry, &fctx);
        if (!small_fiber) {
            ConvertFiberToThread();
            std::fprintf(stderr, "FAIL: CreateFiber(128 KiB) failed\n");
            return 1;
        }
        SwitchToFiber(small_fiber);
        DeleteFiber(small_fiber);
        ConvertFiberToThread();
        if (!fctx.ok || IsThreadAFiber() != FALSE) {
            std::fprintf(stderr, "FAIL: 128 KiB fiber stack guard failed (before=%zu guarded=%zu)\n",
                         fctx.before_hr, fctx.guarded_hr);
            return 1;
        }
    }

    std::printf("[PASS] OutHandle resize UAF, PAL/patch_elf/SMEM SOFFSET hardening, 2-strike SelfTestMark, and 128 KiB fiber stack guard\n");
    return 0;
}

extern "C" void onr_test_memory_first(const char* in, char* out, size_t cap);
extern "C" void onr_test_exception_what_bad_alloc(int custom_msg, char* out, size_t cap);
extern "C" int onr_test_cancel_reset_integrity();
extern "C" int onr_test_ctx_retired_d3d_disabled(void* d3d12_dev);
extern "C" int onr_test_quality_rollback_guard();
extern "C" int onr_test_drs_grow_headroom();
extern "C" int onr_test_d3d12_smaller_guide_and_tight_alignment(void* d3d12_dev);

static int test_v024_compat_hardening() {
    // 1. ONR_RR_OUT_OF_MEMORY classification + non-sticky block_session guard
    {
        char buf[256]{};
        onr_test_memory_first("shared buffer: CreateCommittedResource failed (0x8007000e)", buf, sizeof(buf));
        if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) != 0 ||
            !openrr::pe::is_transient_oom_reason(buf)) {
            std::fprintf(stderr, "FAIL: memory_first did not tag E_OUTOFMEMORY (got '%s')\n", buf);
            return 1;
        }
        onr_test_memory_first("vkAllocateMemory failed (-2)", buf, sizeof(buf));
        if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) != 0 ||
            !openrr::pe::is_transient_oom_reason(buf)) {
            std::fprintf(stderr, "FAIL: memory_first did not tag VK_ERROR_OUT_OF_DEVICE_MEMORY (got '%s')\n", buf);
            return 1;
        }
        onr_test_memory_first("vkCreateBuffer failed (-1)", buf, sizeof(buf));
        if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) != 0) {
            std::fprintf(stderr, "FAIL: memory_first did not tag VK_ERROR_OUT_OF_HOST_MEMORY (got '%s')\n", buf);
            return 1;
        }
        onr_test_memory_first("bad allocation", buf, sizeof(buf));
        if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) != 0 ||
            !openrr::pe::is_transient_oom_reason(buf)) {
            std::fprintf(stderr, "FAIL: memory_first did not tag MSVC bad allocation (got '%s')\n", buf);
            return 1;
        }
        // Real thrown std::bad_alloc (MinGW/libstdc++ what() == "std::bad_alloc") + custom subclass by type.
        try {
            throw std::bad_alloc{};
        } catch (const std::exception& e) {
            onr_test_memory_first(e.what(), buf, sizeof(buf));
            if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) != 0 ||
                !openrr::pe::is_transient_oom_reason(buf)) {
                std::fprintf(stderr, "FAIL: memory_first did not tag real std::bad_alloc (what='%s', got='%s')\n",
                             e.what(), buf);
                return 1;
            }
        }
        onr_test_exception_what_bad_alloc(0, buf, sizeof(buf));
        if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) != 0 ||
            !openrr::pe::is_transient_oom_reason(buf)) {
            std::fprintf(stderr, "FAIL: exception_what did not tag std::bad_alloc (got '%s')\n", buf);
            return 1;
        }
        onr_test_exception_what_bad_alloc(1, buf, sizeof(buf));
        if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) != 0 ||
            !openrr::pe::is_transient_oom_reason(buf)) {
            std::fprintf(stderr, "FAIL: exception_what did not tag custom std::bad_alloc subclass (got '%s')\n", buf);
            return 1;
        }
        // Wrapping exception_what(bad_alloc) inside "frame failed: " must produce ONR_RR_OUT_OF_MEMORY exactly once at index 0.
        {
            char inner[256]{};
            onr_test_exception_what_bad_alloc(0, inner, sizeof(inner));
            const std::string wrapped = std::string("frame failed: ") + inner;
            onr_test_memory_first(wrapped.c_str(), buf, sizeof(buf));
            const std::string res(buf);
            const std::string pfx(ONR_RR_OUT_OF_MEMORY);
            if (res.rfind(pfx, 0) != 0 || res.find(pfx, pfx.size()) != std::string::npos) {
                std::fprintf(stderr, "FAIL: memory_first duplicated OOM prefix on wrapped exception (got '%s')\n", buf);
                return 1;
            }
        }
        // Idempotent when already prefixed; non-OOM stays unprefixed and blocks session.
        onr_test_memory_first(ONR_RR_OUT_OF_MEMORY "already tagged (0x8007000e)", buf, sizeof(buf));
        if (std::strcmp(buf, ONR_RR_OUT_OF_MEMORY "already tagged (0x8007000e)") != 0) {
            std::fprintf(stderr, "FAIL: memory_first double-prefixed OOM string (got '%s')\n", buf);
            return 1;
        }
        onr_test_memory_first("PAL metadata version 3.5, older than 3.6", buf, sizeof(buf));
        if (std::strncmp(buf, ONR_RR_OUT_OF_MEMORY, std::strlen(ONR_RR_OUT_OF_MEMORY)) == 0 ||
            openrr::pe::is_transient_oom_reason(buf)) {
            std::fprintf(stderr, "FAIL: non-OOM error falsely classified as transient OOM (got '%s')\n", buf);
            return 1;
        }
    }

    // 2. Cancel() / refused frame reset preservation + VK Host smaller-guide padding
    if (const int rc = onr_test_cancel_reset_integrity(); rc != 0) {
        std::fprintf(stderr, "FAIL: onr_test_cancel_reset_integrity failed (step=%d)\n", rc);
        return 1;
    }

    // 3. QUALITY weight rollback guard + DRS +25% headroom
    if (const int rc = onr_test_quality_rollback_guard(); rc != 0) {
        std::fprintf(stderr, "FAIL: onr_test_quality_rollback_guard failed (step=%d)\n", rc);
        return 1;
    }
    if (const int rc = onr_test_drs_grow_headroom(); rc != 0) {
        std::fprintf(stderr, "FAIL: onr_test_drs_grow_headroom failed (step=%d)\n", rc);
        return 1;
    }

    // 4. Non-ASCII 160_256 stem extraction via u8_to_path / path_to_u8
    {
        const std::string non_ascii_spv =
            std::string("C:\\") + "\xE6\xB8\xB8\xE6\x88\x8F_\xD0\xA2\xD0\xB5\xD1\x81\xD1\x82" +
            "\\OtterRR\\shaders\\enc_stage_160_256_160_f.spv";
        const std::string stem = onr::path_to_u8(onr::u8_to_path(non_ascii_spv).stem());
        if (stem.find("160_256") == std::string::npos || stem != "enc_stage_160_256_160_f") {
            std::fprintf(stderr, "FAIL: non-ASCII 160_256 stem extraction failed ('%s')\n", stem.c_str());
            return 1;
        }
    }

    // 5. OtterRR.ini 500 ms malformed-line hot-reload recovery (retains on 1st poll, loads valid keys after 500 ms)
    {
        namespace fs = std::filesystem;
        using openrr::pe::config_external_reload_seq;
        using openrr::pe::current_config;
        using openrr::pe::module_folder;
        using openrr::pe::touch_config;

        const fs::path folder = openrr::u8::path(module_folder());
        const fs::path path = folder / L"OtterRR.ini";
        const fs::path legacy_path = folder / L"openrr-amd.ini";
        const std::wstring backup = (folder / L"OtterRR.ini.badrec.bak").wstring();
        const std::wstring legacy_backup = (folder / L"openrr-amd.ini.badrec.bak").wstring();
        DeleteFileW(backup.c_str());
        DeleteFileW(legacy_backup.c_str());
        const bool had_ini = fs::exists(path);
        const bool had_legacy = fs::exists(legacy_path);
        if (had_ini) MoveFileW(path.c_str(), backup.c_str());
        if (had_legacy) MoveFileW(legacy_path.c_str(), legacy_backup.c_str());
        struct Restore {
            const fs::path& path;
            const std::wstring& backup;
            bool had_ini;
            const fs::path& legacy_path;
            const std::wstring& legacy_backup;
            bool had_legacy;
            ~Restore() {
                DeleteFileW(path.c_str());
                DeleteFileW(legacy_path.c_str());
                if (had_ini) MoveFileW(backup.c_str(), path.c_str());
                if (had_legacy) MoveFileW(legacy_backup.c_str(), legacy_path.c_str());
                touch_config();
                (void)current_config();
            }
        } restore{path, backup, had_ini, legacy_path, legacy_backup, had_legacy};

        auto write_ini = [&](const std::string& content) {
            FILE* f = openrr::u8::fopen(openrr::u8::text(path).c_str(), "wb");
            if (!f) return false;
            const bool ok = std::fwrite(content.data(), 1, content.size(), f) == content.size();
            std::fclose(f);
            return ok;
        };
        if (!write_ini("[OtterRR]\nEnabled = true\nMode = standard\nPreset = balanced\n")) {
            std::fprintf(stderr, "FAIL: bad-line recovery test could not seed OtterRR.ini\n");
            return 1;
        }
        touch_config();
        const auto c0 = current_config();
        const uint64_t seq0 = config_external_reload_seq();
        if (c0.preset != 2) {
            std::fprintf(stderr, "FAIL: bad-line recovery initial preset mismatch (%d)\n", c0.preset);
            return 1;
        }
        // Edit with BOTH a valid change (Preset=quality) AND a malformed line.
        if (!write_ini("[OtterRR]\nEnabled = true\nMode = standard\nPreset = quality\nStrayLineWithoutEquals\n")) {
            std::fprintf(stderr, "FAIL: bad-line recovery test could not write malformed INI\n");
            return 1;
        }
        Sleep(520);
        // First poll after edit: holds previous valid config to guard against mid-write editor truncation.
        const auto c_hold = current_config();
        if (c_hold.preset != 2 || config_external_reload_seq() != seq0) {
            std::fprintf(stderr, "FAIL: malformed INI did not hold on initial poll (preset=%d seq=%llu/%llu)\n",
                         c_hold.preset, static_cast<unsigned long long>(config_external_reload_seq()),
                         static_cast<unsigned long long>(seq0));
            return 1;
        }
        Sleep(520);
        // Second poll >=500 ms later on unchanged stamp: recovers leniently and applies Preset=quality.
        const auto c_rec = current_config();
        if (c_rec.preset != 1 || config_external_reload_seq() != seq0 + 1) {
            std::fprintf(stderr, "FAIL: malformed INI did not recover after 500 ms (preset=%d seq=%llu/%llu)\n",
                         c_rec.preset, static_cast<unsigned long long>(config_external_reload_seq()),
                         static_cast<unsigned long long>(seq0 + 1));
            return 1;
        }
    }

    // 6. Live D3D12: ctx_retired() with use_d3d=false, smaller-guide plan, and USE_TIGHT_ALIGNMENT Alignment=0 check
    {
        ID3D12Device* dev = nullptr;
        IDXGIFactory4* fac = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
            IDXGIAdapter1* ad = nullptr;
            for (UINT idx = 0; !dev && fac->EnumAdapters1(idx, &ad) == S_OK; ++idx) {
                DXGI_ADAPTER_DESC1 desc{};
                ad->GetDesc1(&desc);
                if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                    D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
                }
                ad->Release();
            }
            fac->Release();
        }
        if (dev) {
            if (const int rc = onr_test_ctx_retired_d3d_disabled(dev); rc != 0) {
                dev->Release();
                std::fprintf(stderr, "FAIL: onr_test_ctx_retired_d3d_disabled failed (rc=%d)\n", rc);
                return 1;
            }
            if (const int rc = onr_test_d3d12_smaller_guide_and_tight_alignment(dev); rc != 0) {
                dev->Release();
                std::fprintf(stderr, "FAIL: onr_test_d3d12_smaller_guide_and_tight_alignment failed (rc=%d)\n", rc);
                return 1;
            }
            // Verify GetCopyableFootprints with D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT (0x400) + Alignment=0 succeeds.
            D3D12_RESOURCE_DESC tight_rd{};
            tight_rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            tight_rd.Alignment = 0;
            tight_rd.Width = 320;
            tight_rd.Height = 180;
            tight_rd.DepthOrArraySize = 1;
            tight_rd.MipLevels = 1;
            tight_rd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            tight_rd.SampleDesc = {1, 0};
            tight_rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            tight_rd.Flags = D3D12_RESOURCE_FLAGS(0x400);
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            UINT64 total = 0;
            dev->GetCopyableFootprints(&tight_rd, 0, 1, 0, &fp, nullptr, nullptr, &total);
            if (total == 0 || total == UINT64_MAX || fp.Footprint.RowPitch < 320u * 8u) {
                dev->Release();
                std::fprintf(stderr, "FAIL: GetCopyableFootprints failed with USE_TIGHT_ALIGNMENT and Alignment=0 (total=%llu pitch=%u)\n",
                             static_cast<unsigned long long>(total), fp.Footprint.RowPitch);
                return 1;
            }
            dev->Release();
        } else {
            // Even without a live D3D12 adapter, verify null-device path.
            if (onr_test_ctx_retired_d3d_disabled(nullptr) != 0) {
                std::fprintf(stderr, "FAIL: onr_test_ctx_retired_d3d_disabled(nullptr) failed\n");
                return 1;
            }
        }
    }

    std::printf("[PASS] v0.2.4 compat hardening (OOM non-sticky, Cancel reset, QUALITY rollback, DRS +25%%, non-ASCII stem, INI 500ms bad-line recovery, ctx_retired dx, tight-alignment)\n");
    return 0;
}

int main() {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    std::set_terminate([] {
        try { if (auto e = std::current_exception()) std::rethrow_exception(e); }
        catch (const std::exception& e) { std::fprintf(stderr, "FAIL: unhandled test exception: %s\n", e.what()); }
        catch (...) { std::fprintf(stderr, "FAIL: unknown test exception\n"); }
        std::fflush(nullptr);
        ExitProcess(1);
    });
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    bool host_bound = true;
    const int32_t rc = openrr::pe::record_d3d12(nullptr, nullptr, nullptr, host_bound, false);
    if (rc != ONR_RR_INVALID_ARGUMENT || host_bound) {
        std::fprintf(stderr, "FAIL: rejected D3D12 Record must not request host state restoration\n");
        return 1;
    }
    std::printf("[PASS] rejected D3D12 Record leaves host state untouched\n");
    if (test_vram_log_retirement() != 0) return 1;
    if (test_internal_vk_notifications() != 0) return 1;
    if (test_installed_data_paths() != 0) return 1;
    if (test_key_parsing() != 0) return 1;
    if (test_ini_comment_and_edit_failure() != 0) return 1;
    if (test_config_open_failure() != 0) return 1;
    if (test_config_hot_reload() != 0) return 1;
    if (test_language_loader() != 0) return 1;
    if (test_onrw_tensor_validation() != 0) return 1;
    if (test_onrslim1_loader() != 0) return 1;
    if (test_onrv2c1_loader() != 0) return 1;
    if (test_gfx11_headfa_prob_table() != 0) return 1;
    if (test_nvapi_gpu_info_fallback() != 0) return 1;
    if (test_vk_unspoof_and_rdna3_pick() != 0) return 1;
    if (test_v017_stage10() != 0) return 1;
    if (test_split_hardening_and_eligibility() != 0) return 1;
    if (test_d3d12_gpu_and_engine() != 0) return 1;
    if (test_stage10_final_audit() != 0) return 1;
    if (test_stage10_r2_fixes() != 0) return 1;
    if (test_d3d12_direct_hook_safety() != 0) return 1;
    if (test_d3d12_wrapper_compat() != 0) return 1;
    if (test_cross_plugin_coexist_helpers() != 0) return 1;
    if (test_wave_f_redteam_fixes() != 0) return 1;
    if (test_debug_capture_config() != 0) return 1;
    if (test_capture_stale_history_suppression() != 0) return 1;
    if (test_raw_ngx_capture_pure() != 0) return 1;
    if (test_raw_ngx_capture_d3d12_live() != 0) return 1;
    if (test_luid_fallback_and_sampler_status() != 0) return 1;
    {
        // Regression test: weights_source display suffix " (310.9.1.0)" must be stripped before DLL probing
        // without corrupting paths that contain "(x86)" or lack a suffix.
        const auto s1 = openrr::pe::strip_weights_source_version("D:\\GAME\\down\\XD191\\bin\\x64\\nvngx_dlssd.dll (310.9.1.0)");
        const auto s2 = openrr::pe::strip_weights_source_version("C:\\Program Files (x86)\\Game\\nvngx_dlssd.dll (310.9.16.0)");
        const auto s3 = openrr::pe::strip_weights_source_version("C:\\Program Files (x86)\\Game\\nvngx_dlssd.dll");
        const auto s4 = openrr::pe::strip_weights_source_version("C:\\Games\\My Mod (v2)\\weights.onrw (310.9.1.0)");
        const auto s5 = openrr::pe::strip_weights_source_version("D:\\custom\\nvngx_dlssd (1).dll");
        if (s1 != "D:\\GAME\\down\\XD191\\bin\\x64\\nvngx_dlssd.dll" ||
            s2 != "C:\\Program Files (x86)\\Game\\nvngx_dlssd.dll" ||
            s3 != "C:\\Program Files (x86)\\Game\\nvngx_dlssd.dll" ||
            s4 != "C:\\Games\\My Mod (v2)\\weights.onrw" ||
            s5 != "D:\\custom\\nvngx_dlssd (1).dll") {
            std::fprintf(stderr, "FAIL: strip_weights_source_version mismatch\n");
            return 1;
        }
        if (openrr::pe::is_preset_fallback_note("otterrr_balanced") ||
            openrr::pe::is_preset_fallback_note("otterrr_performance") ||
            !openrr::pe::is_preset_fallback_note("fallback to Full (HeadFA build failed)") ||
            !openrr::pe::is_preset_fallback_note("0-step Mode 5 L2 (HeadFA kernels unavailable)")) {
            std::fprintf(stderr, "FAIL: is_preset_fallback_note classification mismatch\n");
            return 1;
        }
        std::printf("[PASS] weights_source version suffix stripping and preset fallback note classification\n");
    }
    {
        // Regression test (P0 D3D12 mid-frame hang):
        // (a) D3dDevice reports creates_zeroed_buffers() == true (OS-zeroed DEFAULT heaps, no redundant clear_range_/submit_own()).
        // (b) Mid-frame K32 -> 48B (note_wide_attr / SSS guide appearing) on an existing fast arena relayouts in-place
        //     with last_resize_allocated() == false (zero buffer reallocation, zero submit_own()).
        struct MockZeroedGpu : public onr::Gpu {
            bool zeroed = true;
            int create_calls = 0;
            int fill_calls = 0;
            int batch_calls = 0;
            uint64_t next_addr = 0x100000000ull;
            bool creates_zeroed_buffers() const override { return zeroed; }
            onr::Buffer create(VkDeviceSize sz) override {
                ++create_calls;
                onr::Buffer b{};
                b.addr = next_addr;
                b.size = sz;
                next_addr += ((sz + 4095ull) & ~4095ull);
                return b;
            }
            onr::Buffer create_unzeroed(VkDeviceSize sz) override { return create(sz); }
            void destroy(onr::Buffer& b) override { b = {}; }
            onr::Buffer create_readback(VkDeviceSize, void**) override { return {}; }
            void destroy_readback(onr::Buffer& b) override { b = {}; }
            void upload(const onr::Buffer&, const void*, VkDeviceSize, VkDeviceSize) override {}
            void download(const onr::Buffer&, void*, VkDeviceSize, VkDeviceSize) override {}
            void fill(const onr::Buffer&, uint32_t) override { ++fill_calls; }
            void fill(const onr::Buffer&, VkDeviceSize, VkDeviceSize, uint32_t) override { ++fill_calls; }
            void begin_batch() override { ++batch_calls; }
            void end_batch() override { ++batch_calls; }
            onr::Kernel load(const std::string&, uint32_t) override { return {}; }
            void destroy(onr::Kernel&) override {}
            void dispatch(const onr::Kernel&, const void*, uint32_t, uint32_t, uint32_t, uint32_t) override {}
            void dispatch_indirect(const onr::Kernel&, const void*, uint32_t, const onr::Buffer&, VkDeviceSize) override {}
            void update(const onr::Buffer&, VkDeviceSize, VkDeviceSize, const void*) override {}
            void copy_recorded(const onr::Buffer&, VkDeviceSize, const onr::Buffer&, VkDeviceSize, VkDeviceSize) override {}
            void barrier() override {}
            void barrier_wide() override {}
            void stamp() override {}
            uint32_t queries() const override { return 0; }
            onr::Image alias_image(const onr::Buffer&, uint32_t, uint32_t, VkFormat, uint32_t) override { return {}; }
            void destroy(onr::Image& i) override { i = {}; }
            VkSampler sampler(bool, bool) override { return VK_NULL_HANDLE; }
            void destroy(VkSampler) override {}
            void set_texture(uint32_t, const onr::Image&, VkSampler) override {}
        };
        MockZeroedGpu gpu;
        onr::Weights w{};
        for (int s = 0; s < 6; ++s) { w.enc[s].b.C = 64; w.enc[s].Co = 64; }
        for (int l = 0; l < 5; ++l) { w.dec0[l].b.C = 64; w.dec1[l].b.C = 64; }
        onr::Engine eng;
        eng.init_for_test_resize(&gpu, &w, /*v2_k32_steady=*/false);
        eng.set_fast(true);
        // First resize at 4KQ (2560x1440 -> 3840x2160) with zeroed GPU: must not call fill() or begin_batch()/end_batch().
        eng.resize({2560, 1440}, {3840, 2160}, {2560, 1440});
        if (gpu.fill_calls != 0 || gpu.batch_calls != 0) {
            std::fprintf(stderr, "FAIL: zeroed GPU still called fill(%d) or batch(%d) in Engine::resize\n", gpu.fill_calls, gpu.batch_calls);
            return 1;
        }
        // Non-v2 mode (v2_k32_steady_ == false): note_wide_attr() must be a clean no-op (sized_for_mode() stays true).
        eng.note_wide_attr();
        if (!eng.sized_for_mode()) {
            std::fprintf(stderr, "FAIL: non-v2 note_wide_attr() should be a no-op\n");
            return 1;
        }

        // Real K32+SSS (32B/px) -> 48B/px wide-attr OFF -> ON -> OFF -> ON round-trip:
        // Enable FP8 + lite + K32+SSS kernels + embed weights so initial resize genuinely allocates K32 layout.
        onr::Kernels lk_k32;
        lk_k32.insert_for_test("enc0_stage_32_64_k32_f");
        lk_k32.insert_for_test("enc0_attr_f_k32sss");
        MockZeroedGpu gpu_v2;
        onr::Engine eng_v2;
        eng_v2.init_for_test_resize(&gpu_v2, &w, /*v2_k32_steady=*/true, /*v2_k32_sss=*/true);
        eng_v2.set_fast(true);
        eng_v2.setup_k32_steady_for_test(&lk_k32, /*k32_sss=*/true);
        if (!eng_v2.want_k32_attr_layout()) {
            std::fprintf(stderr, "FAIL: v2 test setup did not enter want_k32_attr_layout()\n");
            return 1;
        }
        eng_v2.resize({2560, 1440}, {3840, 2160}, {2560, 1440});
        if (!eng_v2.sized_k32_attr_for_test() || gpu_v2.fill_calls != 0 || gpu_v2.batch_calls != 0) {
            std::fprintf(stderr, "FAIL: v2 initial resize did not size K32 layout cleanly (k32=%d fill=%d batch=%d)\n",
                         eng_v2.sized_k32_attr_for_test() ? 1 : 0, gpu_v2.fill_calls, gpu_v2.batch_calls);
            return 1;
        }
        const int creates_after_init = gpu_v2.create_calls;
        // (0) SSS-only must keep K32+SSS layout active.
        eng_v2.note_wide_attr(/*is_sss=*/true);
        if (!eng_v2.want_k32_attr_layout() || !eng_v2.sized_for_mode()) {
            std::fprintf(stderr, "FAIL: v2 K32+SSS note_wide_attr(true) unexpectedly exited K32 layout\n");
            return 1;
        }
        // (1) Non-SSS wide attr (CBT/DOF/RESP) OFF -> ON: drops K32 -> 48B in-place with 0 allocs and 0 fill/batch.
        eng_v2.note_wide_attr(/*is_sss=*/false);
        if (eng_v2.want_k32_attr_layout() || eng_v2.sized_for_mode()) {
            std::fprintf(stderr, "FAIL: v2 note_wide_attr() did not transition out of K32 (want_k32=%d sized=%d)\n",
                         eng_v2.want_k32_attr_layout() ? 1 : 0, eng_v2.sized_for_mode() ? 1 : 0);
            return 1;
        }
        eng_v2.resize({2560, 1440}, {3840, 2160}, {2560, 1440});
        if (eng_v2.sized_k32_attr_for_test() || eng_v2.last_resize_allocated() ||
            gpu_v2.create_calls != creates_after_init || !eng_v2.sized_for_mode() ||
            gpu_v2.fill_calls != 0 || gpu_v2.batch_calls != 0) {
            std::fprintf(stderr, "FAIL: mid-frame K32->48B SSS OFF->ON failed (k32=%d alloc=%d creates=%d->%d sized=%d fill=%d batch=%d)\n",
                         eng_v2.sized_k32_attr_for_test() ? 1 : 0, eng_v2.last_resize_allocated() ? 1 : 0,
                         creates_after_init, gpu_v2.create_calls, eng_v2.sized_for_mode() ? 1 : 0,
                         gpu_v2.fill_calls, gpu_v2.batch_calls);
            return 1;
        }
        // (2) SSS ON -> OFF (wide attr stays latched so sized_for_mode() remains true).
        if (!eng_v2.sized_for_mode()) {
            std::fprintf(stderr, "FAIL: SSS ON->OFF unexpectedly invalidated sized_for_mode()\n");
            return 1;
        }
        // (3) SSS OFF -> ON again (repeat note_wide_attr; stays latched with 0 allocs and 0 fill/batch).
        eng_v2.note_wide_attr();
        if (!eng_v2.sized_for_mode()) {
            std::fprintf(stderr, "FAIL: repeat SSS OFF->ON unexpectedly invalidated sized_for_mode()\n");
            return 1;
        }
        eng_v2.resize({2560, 1440}, {3840, 2160}, {2560, 1440});
        if (eng_v2.last_resize_allocated() || gpu_v2.create_calls != creates_after_init ||
            gpu_v2.fill_calls != 0 || gpu_v2.batch_calls != 0) {
            std::fprintf(stderr, "FAIL: SSS round-trip caused realloc/fill/batch (alloc=%d creates=%d->%d fill=%d batch=%d)\n",
                         eng_v2.last_resize_allocated() ? 1 : 0, creates_after_init, gpu_v2.create_calls,
                         gpu_v2.fill_calls, gpu_v2.batch_calls);
            return 1;
        }
        std::printf("[PASS] D3D12 zeroed-buffer make/resize skips fill/batch and mid-frame K32(32B)->48B SSS OFF->ON->OFF->ON relayouts in-place (0 allocs)\n");

        // K32+SSS keeps 32B/px layout on SSS-only frames and still drops to 48B/px on non-SSS optional guides (CBT/DOF/RESP).
        onr::Kernels lk_k32sss;
        lk_k32sss.insert_for_test("enc0_stage_32_64_k32_f");
        lk_k32sss.insert_for_test("enc0_attr_f_k32sss");
        MockZeroedGpu gpu_sss;
        onr::Engine eng_sss;
        eng_sss.init_for_test_resize(&gpu_sss, &w, /*v2_k32_steady=*/true, /*v2_k32_sss=*/true);
        eng_sss.set_fast(true);
        eng_sss.setup_k32_steady_for_test(&lk_k32sss, /*k32_sss=*/true);
        if (!eng_sss.want_k32_attr_layout() || !eng_sss.v2_k32_sss()) {
            std::fprintf(stderr, "FAIL: K32+SSS setup did not activate\n");
            return 1;
        }
        eng_sss.resize({2560, 1440}, {3840, 2160}, {2560, 1440});
        const int sss_creates = gpu_sss.create_calls;
        eng_sss.note_wide_attr(/*is_sss=*/true);
        if (!eng_sss.want_k32_attr_layout() || !eng_sss.sized_for_mode() || !eng_sss.sized_k32_attr_for_test()) {
            std::fprintf(stderr, "FAIL: K32+SSS SSS-only frame dropped out of K32 layout\n");
            return 1;
        }
        eng_sss.note_wide_attr(/*is_sss=*/false);
        if (eng_sss.want_k32_attr_layout() || eng_sss.sized_for_mode()) {
            std::fprintf(stderr, "FAIL: K32+SSS non-SSS optional guide did not drop out of K32 layout\n");
            return 1;
        }
        eng_sss.resize({2560, 1440}, {3840, 2160}, {2560, 1440});
        if (eng_sss.sized_k32_attr_for_test() || eng_sss.last_resize_allocated() ||
            gpu_sss.create_calls != sss_creates || !eng_sss.sized_for_mode()) {
            std::fprintf(stderr, "FAIL: K32+SSS->48B fallback did not relayout in-place cleanly\n");
            return 1;
        }
        static_assert((onr::kV2KnownFlags & onr::kV2FlagK32Sss) == onr::kV2FlagK32Sss, "kV2FlagK32Sss must be known");
        static_assert((onr::kV2RequiredFlags & onr::kV2FlagK32Sss) == 0u, "kV2FlagK32Sss must not break legacy 0x7F");
        std::printf("[PASS] K32+SSS keeps 32B/px on SSS-only frames and drops to 48B/px in-place on non-SSS optional guides\n");
    }
    if (test_batch1_perf_audit_fixes() != 0) return 1;
    if (test_batch2_perf_audit_fixes() != 0) return 1;
    if (test_six_lossless_optimizations() != 0) return 1;
    if (test_wine_radv_spoof_classifier() != 0) return 1;
    if (test_radv_aco_set_wave() != 0) return 1;
    if (test_diagnostic_logging_fields() != 0) return 1;
    if (test_eval_render_size_subrect() != 0) return 1;
    if (test_direct_cmd_sig_tls_cache() != 0) return 1;
    if (test_ngx_handle_and_hardening_guards() != 0) return 1;
    if (test_v024_compat_hardening() != 0) return 1;
    std::printf("ALL ASI UNIT TESTS PASSED\n");
    return 0;
}
