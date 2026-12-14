<div align="center">
  <h1>OtterRR</h1>
  <p><strong>Previously OpenRR-ASI</strong> · AMD Radeon Ray Reconstruction Plugin</p>
  <p>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/v/release/TheAutomatic/OtterRR?include_prereleases&label=Release&color=007ec6" alt="Release" /></a>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/downloads/TheAutomatic/OtterRR/total?label=Downloads&color=4c1" alt="Downloads" /></a>
    <img src="https://img.shields.io/badge/Platform-Windows%20x64%20%7C%20Linux-555555" alt="Platform: Windows x64 | Linux" />
    <img src="https://img.shields.io/badge/GPU-AMD%20RDNA%204%20%2F%203.5%20%2F%203-ED1C24" alt="GPU: AMD RDNA 4 / 3.5 / 3" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial-007ec6" alt="License: PolyForm Noncommercial" /></a>
  </p>
  <p><a href="README.md">简体中文</a> · <strong>English</strong></p>
</div>

> [!IMPORTANT]
> **Source-Available · Completely Free · No Resale or Stripped Attribution**: Original works, modifications, the standalone ASI plugin, packaging tools, and compiled release binaries by `TheAutomatic` in this repository (**OtterRR**, formerly `OpenRR-ASI`) are licensed under **[PolyForm Noncommercial License 1.0.0](LICENSE)** for personal, noncommercial use only—commercial resale, paid bundles/groups/downloads, and paid installation services are strictly prohibited. **Noncommercial forks and derivative works must comply with [NOTICE](NOTICE)**: you may credit your own modifications, but MUST preserve attribution for the original author (`TheAutomatic`), all upstream authors (including [OpenNeuralRendering/OpenRR](https://github.com/OpenNeuralRendering/OpenRR) and [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)), the official repository URL, and all `Required Notice:` lines; stripping attribution or altering binary metadata/version numbers to claim original authorship is prohibited. If you paid for this tool, request a refund immediately! See [License](#license).

Derived from **[OpenRR](https://github.com/OpenNeuralRendering/OpenRR)** by [Matheus Ferreira (`@MatheusFerreiraS`)](https://github.com/MatheusFerreiraS), **OtterRR** builds upon its baseline Ray Reconstruction implementation with extensively rewritten and custom-built GPU compute kernels, low-level operator tuning, an RDNA 4 offline ACO & native FP8 acceleration pipeline, and the v2.0 high-speed inference architecture—packaged as a native `.asi` plugin for **[OptiScaler](https://github.com/optiscaler/OptiScaler)** (ready out of the box with **[RedOtter](https://github.com/TheAutomatic/dlss-5-amd-project)**).

**The v2.0 series (currently `v2.0.1`)** is crafted around real-world ray-traced gaming on AMD GPUs, pairing **high-precision image reproduction** with **fast, lightweight execution**: enable **`Fidelity (Best Quality)`** for full-precision reference fidelity, or run **`Standard` mode** with NVIDIA-equivalent compute precision and multiple accelerated presets for high-refresh play (in 240-frame thermal steady-state offline benchmarks on RX 9070 XT at `4K Quality`, **`v2.0 (Exp)` hits `7.121 ms`**, **`Ultra Performance` `7.847 ms`**, **`Balanced` (default) `8.978 ms`**, and **`Full` `9.355 ms`**, with round-1 process-local VRAM delta as low as **`674.3–708.6 MiB`**—over 50% lower than official NVIDIA NGX memory usage).

**Quick Links**: [1. Key Highlights](#1-key-highlights) · **[2. ⚡ Installation & Upgrade](#2--installation--upgrade)** · [3. Presets & Performance Overview](#3-presets--performance-overview) · [4. FAQ & Troubleshooting](#4-faq--troubleshooting) · [5. Building & License](#5-building--license) · [License](#license)

---

## 1. Key Highlights

- **⚡ Faster, Lighter RDNA 4 Inference Pipeline**: Powered by our offline-precompiled ACO pipeline, native RDNA 4 FP8 hardware acceleration, and unified memory reuse pool, RX 9070 XT `4K Quality` D3D12 native steady-state frame times reach **`7.121 ms`** (`v2.0 (Exp)`), **`7.847 ms`** (`Ultra Performance`), **`8.978 ms`** (`Balanced`), and **`9.355 ms`** (`Full`), while keeping round-1 DXGI process-local VRAM delta at **`674.3–708.6 MiB`** (over 50% lower than official RTX 5090 NGX `1.32–1.71 GiB`). Dynamic Resolution Scaling (DRS) within allocated capacity avoids **VRAM doubling** and preserves temporal history without flashes.
- **🎯 Unified 7-Preset Lineup from Reference Precision to Extreme Speed**:
  - **`Fidelity (Best Quality)`**: Evaluates unpruned high-precision reference kernels paired with lossless RDNA 4 speedups. Across RTX 5090-referenced cross-GPU checks, it leads all 12 tested RX 9070 XT configurations in complex motion (`49.94 dB`) and HDR (`47.32 dB`) reference consistency—making it ideal for quality purists and diagnostic comparisons.
  - **`Standard` Mode (6 Presets)**: Uses NVIDIA-equivalent compute precision across **`Full` / `Quality` / `Balanced` (Default) / `Performance` / `Ultra Performance` / `v2.0 (Exp)`**. **`Ultra Performance`** (`7.847 ms`) stays under 8 ms at `4K Quality` with a near-full network backbone, while **`v2.0 (Exp)`** (`7.121 ms`) introduces our compact high-speed architecture (`.onrv2c1`) to trade a modest amount of fidelity for **`17.9%` lower frame time than `RTX 5070`** (`8.671 ms`).
- **🔌 Native OptiScaler ASI Plugin & Runtime Hardening (Windows & Linux)**: Requires no custom OptiScaler fork—automatically registers as an OptiScaler Ray Reconstruction provider with a unified **`PLUGINS -> OtterRR`** preset selector, live GPU timings, instant switching (`Re-init Upscaler`), ~0.5 s `OtterRR.ini` hot-reload, and built-in CJK fonts. Runtime hardening prevents `DXGI_ERROR_DEVICE_HUNG` on live D3D12 `Fidelity`/`Standard` or optional-guide switches, enables native Vulkan optional-guide direct reads with lower host recording overhead, skips redundant `out16`+`pack` copies on tight `RGBA16F` fallback/bridge paths, and initializes auto-exposure from exposure history. One unified `OtterRR-v2.0.1.zip` package runs on **Windows x64** and **Linux / SteamOS (Wine / Proton, Mesa RADV >= 26.3)**.
- **🛡️ Zero-Stock-Weight Packages & Fail-Closed Integrity Verification**: Ships zero proprietary NVIDIA weights—only self-developed delta/compact packages (`.onrwdiff` / `.onrslim1` / `.onrv2c1`) are distributed. At startup, OtterRR reads the game's or user's legitimate `nvngx_dlssd.dll` (supporting **`310.9.1.0`** and **`310.9.16.0`**) and verifies SHA-256 integrity, disabling safely (fail-closed) without crashing if the file is incompatible or corrupted.

---

## 2. ⚡ Installation & Upgrade

### 2.1 System Requirements

- **Supported GPUs**:
  - **AMD Radeon RX 9000 series (RDNA 4)**: Full primary support with native RDNA 4 FP8 hardware acceleration and offline ACO pipelines (`Ultra Performance` and `v2.0 (Exp)` enable dedicated RDNA 4 paths).
  - **AMD Radeon RX 7000 series / 780M / 800M (RDNA 3 / 3.5)**: Experimental support; automatically selects the dedicated `shaders-gfx11/` pipeline path (auto-exposes `Quality` in UI and uses compatible fallbacks for fast RDNA 4 presets).
- **Supported Operating Systems** (single unified archive):
  - **Windows x64**: Recent AMD Adrenalin driver with Vulkan 1.3 and D3D12 Direct / native Vulkan support.
  - **Linux / SteamOS (Wine / Proton)**: Runs directly on system **Mesa RADV >= 26.3**—no custom driver builds or wrapper scripts needed.
- **Host Framework**: Official **[OptiScaler](https://github.com/optiscaler/OptiScaler) v0.10 nightly**.
- **Original `nvngx_dlssd.dll` File**: Supports **`310.9.1.0`** and **`310.9.16.0`** (already included in many Ray Reconstruction game folders; not distributed by this project—use your game's copy or place your own legitimate file).

### 2.2 Option 1: One-Click RedOtter Graphical Launcher (Recommended)

Use the **[RedOtter (`dlss-5-amd-project`)](https://github.com/TheAutomatic/dlss-5-amd-project)** graphical launcher (available for Windows and Linux / SteamOS) for automatic deployment, updates, checksum verification, and setup alongside other plugins.

### 2.3 Option 2: Manual Archive Installation (Unified Windows & Linux Package)

1. Make sure official **OptiScaler v0.10 nightly** is installed in your game directory (the folder containing the game `.exe`, `dxgi.dll`, and `OptiScaler.ini`).
2. Extract `OtterRR-v2.0.1.zip` directly into the game root directory and verify the folder layout:

```text
<Game Root Directory> (folder containing the game .exe and OptiScaler.ini)
├── dxgi.dll                        # Official OptiScaler v0.10 nightly (or winmm.dll / other proxy DLL)
├── OptiScaler.ini                  # Must set [Plugins] LoadAsiPlugins=true
├── nvngx_dlssd.dll                 # From the game or user-supplied (310.9.1.0 / 310.9.16.0; or inside OtterRR/)
├── OtterRR.ini                     # OtterRR config (~0.5 s auto hot-reload; reads legacy openrr-amd.ini)
├── OptiScaler/
│   └── plugins/
│       └── OtterRR.asi             # OtterRR core ASI plugin (never rename to *-loadlate.asi)
└── OtterRR/
    ├── patches/                    # 7 zero-stock-weight packages (*.onrwdiff / ultra_perf.onrslim1 / v2.onrv2c1)
    ├── shaders/                    # 137 RDNA 4 shaders (*.spv)
    ├── shaders-gfx11/              # 109 RDNA 3 / 3.5 shaders (*.spv)
    ├── aco/                        # Offline RDNA 4 ACO pipelines for Windows (gfx1201 / gfx1200; ignored on Linux)
    ├── lang/                       # Localization files (English / zh-CN / ja / ko) & bundled CJK fonts (fonts/)
    └── tools/                      # One-click capture self-check tool (otterrr-cap-check.exe / .py)
```

3. Enable ASI plugin loading in `OptiScaler.ini` (disabled by default in OptiScaler):

```ini
[Plugins]
LoadAsiPlugins=true
```

4. **Additional Notes for Linux / SteamOS (Wine / Proton)**:
   - Keep exact **`OptiScaler/plugins/OtterRR.asi`** folder casing (`O` and `S` capitalized) on case-sensitive Linux filesystems so extracting merges cleanly into OptiScaler v0.10's `OptiScaler/plugins/` directory;
   - Set Steam launch options to: `WINEDLLOVERRIDES="dxgi=n,b" %command%`.

<details>
<summary>Expand: Upgrading from Older Releases & Verifying <code>SHA256SUMS.txt</code></summary>

- **Upgrading from `v1.0.x`**: v2.0 standardized patch filenames and shader manifests. Before extracting v2.0.1, **empty your existing `OtterRR/patches/`, `OtterRR/shaders/`, `OtterRR/shaders-gfx11/`, and `OtterRR/aco/` folders** so older `v1.0.x` patch filenames or stale shaders do not remain mixed in. Your existing `OtterRR.ini` can be kept as-is.
- **Upgrading from `v0.1.x` (`openrr-amd.asi`)**: **Delete** legacy `OptiScaler/plugins/openrr-amd.asi`, the `openrr-amd/` folder, and any leftover `openrr-ngx-host.dll` (plus any manual `[Libraries] NvngxPath` override in `OptiScaler.ini`) to avoid duplicate plugin loading. Legacy `openrr-amd.ini` settings migrate automatically on first save.
- **Verifying Archive Integrity (`SHA256SUMS.txt`)**:
  - **Linux / WSL**: `sha256sum -c SHA256SUMS.txt`
  - **Windows PowerShell**: `Get-Content SHA256SUMS.txt | ForEach-Object { $h,$f = $_ -split '\s+',2; if ((Get-FileHash ($f.TrimStart('*')) -Algorithm SHA256).Hash.ToLower() -ne $h.ToLower()) { Write-Warning "MISMATCH: $f" } }`

</details>

---

## 3. Presets & Performance Overview

### 3.1 In-Game Preset Dropdown & INI Mapping

Press `Insert` in-game to open OptiScaler -> **`PLUGINS -> OtterRR`**, which uses a **single unified preset dropdown** (click `Re-init Upscaler` to apply immediately without restarting): by default it lists `Full`, `Balanced` *(Default)*, `Ultra Performance`, and `v2.0 (Exp)`; enable **`More Presets`** (`MorePresets = true` in `OtterRR.ini`) to also reveal `Fidelity (Best Quality)`, `Quality`, and `Performance` (RDNA 3 automatically exposes `Quality`).

You can also edit `[OtterRR]` in [OtterRR.ini](asi/OtterRR.ini) (`Mode` and `Preset` auto-reload within ~0.5 s):

| UI Label | INI `Mode` | INI `Preset` | Visibility in UI | Characteristics & Best For |
|---|---|---|---|---|
| **Fidelity (Best Quality)** | `fidelity` *(alias `legacy`)* | *Ignored* | With `More Presets` | Unpruned FP16 reference kernels + lossless RDNA 4 speedups; highest visual fidelity of all 7 tiers for quality purists & diagnostics |
| **Full** | `standard` | `full` | Always shown | Zero-patch baseline (fast FP8 pipeline + lossless post-FX speedups); ideal for baseline comparison & capture collection |
| **Quality** | `standard` | `quality` | With `More Presets` *(auto on RDNA 3)* | Light acceleration (`quality.onrwdiff`), keeping visual quality very close to `Full` |
| **Balanced** *(Default)* | `standard` | `balanced` | Always shown *(default)* | Recommended default (`balanced.onrwdiff`), balancing high FPS, low VRAM, and static/motion stability |
| **Performance** | `standard` | `performance` | With `More Presets` | Higher-FPS preset (`performance.onrwdiff`), tying `RTX 5070` at `4K Quality` |
| **Ultra Performance** | `standard` | `ultra_performance` | Always shown | Sub-8 ms RDNA 4 high-speed preset (`ultra_perf.onrslim1`, automatic fallback on RDNA 3) |
| **v2.0 (Exp)** | `standard` | `v2.0` / `v2_experimental` | Always shown | Extreme-speed experimental model on RDNA 4 (`v2.onrv2c1` + `v2.onrwdiff`, automatic fallback on RDNA 3); lower fidelity than `Ultra Performance` for maximum speed |

### 3.2 RX 9070 XT Performance, VRAM & Quality Overview (240-Frame Thermal Steady State)

Hardware: **AMD Radeon RX 9070 XT (RDNA 4, `gfx1201`)**, Windows 11, D3D12 native single-frame GPU interval timing (Round-2 240-frame unified median P50) with **`nvngx_dlssd.dll 310.9.1.0`** (the 186 Preset F tensors, 24 inline scalars, and noise table read by OtterRR are 100% byte-identical in `310.9.16.0`; metrics below are from the finalized `v2.0.0-alpha` benchmark baseline, whose D3D12 direct path & compute kernels remain unchanged in `v2.0.1`):

| Configuration / Preset (Sorted by `4K Quality`) | `1080p Quality` | `1440p Quality` | `4K Performance` | **`4K Quality`** | 4KQ R1 Process VRAM Delta | vs RTX 5090 `PSNR_01` *(Static / Motion / HDR)* |
|---|---:|---:|---:|---:|---:|---:|
| **`v2.0 (Exp)`** *(Extreme-Speed Exp)* | **`1.880 ms`** | **`3.235 ms`** | **`4.544 ms`** | **`7.121 ms`** | `684.5 MiB` | `42.53 / 36.66 / 34.97 dB` |
| **`Ultra Performance`** *(RDNA 4 Fast)* | `2.077 ms` | `3.575 ms` | `4.970 ms` | **`7.847 ms`** | `708.6 MiB` | `46.83 / 40.00 / 37.94 dB` |
| **`Performance`** | `2.329 ms` | `3.987 ms` | `5.482 ms` | **`8.676 ms`** | `708.4 MiB` | `51.73 / 44.25 / 42.26 dB` |
| **`Balanced` (Default)** | `2.431 ms` | `4.088 ms` | `5.658 ms` | **`8.978 ms`** | `683.1 MiB` | `52.29 / 46.06 / 43.54 dB` |
| **`Quality`** | `2.491 ms` | `4.222 ms` | `5.803 ms` | **`9.279 ms`** | `683.1 MiB` | `53.31 / 48.09 / 45.64 dB` |
| **`Full`** *(Zero-Patch Baseline)* | `2.521 ms` | `4.273 ms` | `5.887 ms` | **`9.355 ms`** | **`674.3 MiB`** | `53.67 / 48.38 / 45.69 dB` |
| **`Fidelity (Best Quality)`** | `3.477 ms` | `5.914 ms` | `8.346 ms` | **`13.040 ms`** | `810.8 MiB` | **`55.00 / 49.94 / 47.32 dB`** |

> Methodology notes: VRAM figures report Round-1 DXGI process-local net VRAM delta (`MiB`) rather than internal context estimates; `PSNR_01` values are non-DRS sample means against 24 `.rgba16f` frames rendered on `RTX 5090` (`310.9.1.0`), with zero non-finite outputs and `98/98` input hash checks passed across all 7 presets.

<details>
<summary>Expand: Full OptiScaler In-Game Chain Overhead, Cross-GPU Reference & DRS VRAM Stability</summary>

- **OptiScaler End-to-End Overhead**: When running via `OptiScaler (dxgi.dll)` (including state save/restore and host integration), observed `4K Quality` deltas vs native direct dispatch on RX 9070 XT are **`+0.004 ~ +0.087 ms`** (`v2.0 (Exp)` `7.208 ms`, `Ultra Performance` `7.873 ms`, `Balanced` `8.993 ms`, `Full` `9.416 ms`, `Fidelity` `13.044 ms`), with `~+100.3 MiB` additional process-local delta due to host swapchain/process allocations. On the same OptiScaler host path, **`Ultra Performance` (`7.873 ms`) achieves `42.7%` lower frame time than `WrongGPU v0.6.5 Fast` (`13.733 ms`)**.
- **Cross-GPU & Cross-Implementation Reference (`4K Quality` unified 240-frame P50)**:
  - **NVIDIA reference GPUs**: `RTX 5090` `2.918 ms`, `RTX 5080 FE` `5.155 ms`, `RTX 4080` `5.805 ms`, `RTX 5070 Ti` `6.161 / 6.352 ms` (two retail cards on separate hosts), `RTX 5070` `8.671 ms`. On RX 9070 XT, **`OtterRR v2.0 (Exp)` (`7.121 ms`) and `Ultra Performance` (`7.847 ms`) cut `4K Quality` frame time by `17.9%` and `9.5%` relative to `RTX 5070`**, and `Performance` cuts `4K Performance` by `3.1%` (`5.482` vs `5.658 ms`).
  - **RX 9070 XT third-party peers**: **`OtterRR Full` (`9.355 ms`) is `21.1%` faster (lower frame time) than `d4r windows.11.30` (`11.855 ms` at default `1.5×`)** with `156.4 MiB` lower process VRAM delta; `v2.0 (Exp)` cuts frame time by `38.4%` vs `d4r 1.25×` with comparable motion consistency (`36.66` vs `36.78 dB`); `WrongGPU v0.6.5` (OptiScaler plugin) measures `13.733 / 15.057 ms` (`Fast / Accurate`, `1573.3–1575.3 MiB` R1 delta).
  - **Official `FSR-RR 1.2.1 + FSR 4.1.2` synthetic-scene benchmark (16-spp target reference)**: Across all 24 same-run paired comparisons, OtterRR delivers **`+1.23 ~ +4.85 dB` higher luminance SNR**; at `4K Quality` and `4K Native AA`, `v2.0 (Exp)` averages `6.962 ms` and `14.202 ms` vs `7.323 ms` and `15.450 ms` (`-4.9%` and `-8.1%`).
- **DRS VRAM Stability (`4K Quality`, 60 steady frames + 64 DRS frames with 16 resets)**: Reported feature VRAM readings remain unchanged at **`0 MB` growth** (`Full` `653.0 → 653.0 MB`, `Ultra Performance` `653.0 → 653.0 MB`, `v2.0 (Exp)` `654.0 → 654.0 MB`), preventing VRAM doubling while retaining `1.5×` internal history and exposure within allocated capacity.

</details>

---

## 4. FAQ & Troubleshooting

1. **`OtterRR` tab does not appear on `Insert` or Ray Reconstruction is inactive**
   - Verify you are using **OptiScaler v0.10 nightly** and `[Plugins] LoadAsiPlugins=true` is enabled in `OptiScaler.ini`;
   - **Never rename `OtterRR.asi` to `*-loadlate.asi`**: delayed loading misses startup capability registration and device initialization;
   - Check `Upscalers -> RR Upscaler` in OptiScaler and make sure `auto` or `OpenRR` is selected.
2. **`OtterRR.log` reports missing or unsupported `nvngx_dlssd.dll`**
   - Place a legitimate **`nvngx_dlssd.dll`** (**`310.9.1.0`** or **`310.9.16.0`**) in the game root folder or inside `OtterRR/`. If you upgraded from `v1.0.x`, make sure stale `v1.0.x` patch files and shaders were cleared from `OtterRR/patches/` and `OtterRR/shaders/` before extracting.
3. **Can OtterRR run alongside other `.asi` plugins (such as [`dlssnr-amd.asi`](https://gitlab.com/mochizuki0323/DLSSNR-AMD))?**
   - Yes. Place the plugins together in `OptiScaler/plugins/` (without `loadlate` on either). In D3D12 titles, OtterRR automatically uses conflict-free direct execution with isolated temporal history (note: stacking `dlssnr-amd.asi` over OtterRR output is not yet supported in native Vulkan games).
4. **Why does denoising take a few seconds to kick in right after launching a game?**
   - By design, weight assembly and pipeline compilation run asynchronously on a background thread so game startup never freezes; frames pass through scaled until background compilation finishes.

<details>
<summary>Expand: 3-Step Built-In Log Diagnostics</summary>

If you encounter slowdowns, visual artifacts, or crashes, inspect **`OtterRR.log`** in the game folder:
1. **Standard Log Check (Frame 1 & Every 600 Frames)**: Confirm the active backend (`D3D12 Direct` or `Vulkan (the game's device)` rather than an unintended `Vulkan Bridge` fallback) and zero-copy status `direct_guides=1 direct_output=1` (`ingest` and `pack` stay near `0 ms` when zero-copy is active).
2. **D3D12 Deep Diagnostics (Empty Sentinel File)**: Create an empty file named **`OtterRR.dred`** next to the game `.exe` and relaunch to record `[d3d12 diag]` resource states and D3D12 device-removal breadcrumbs (delete the empty file when done).
3. **Per-Stage GPU Timestamps (Environment Variable)**: Launch with **`ONR_RR_STAMPS=1`** (Windows Steam: `cmd /c "set ONR_RR_STAMPS=1 && %command%"`; Linux Steam: `ONR_RR_STAMPS=1 %command%`) to log per-stage GPU timings every 600 frames (**remove/unset** the variable afterward rather than setting `0`).

</details>

<details>
<summary>Expand: Contributing Benchmarks & Offline Captures (With <code>otterrr-cap-check</code> Self-Check)</summary>

1. **Required Baseline Mode**: Always switch to **`Full`** (`Mode = standard` + `Preset = full`) when running baseline speed tests or recording `.onrcap` clips (click `Re-init Upscaler` or restart the game; keep the failing preset only when reporting a preset-specific visual bug).
2. **Recording Captures**: Uncomment `[Debug]` at the bottom of `OtterRR.ini`, set `CaptureEnabled = true`, optional `CaptureDir` (default `%LOCALAPPDATA%\OpenRR\captures\<ExeStem>`; on Linux Proton you can set `Z:\home\<user>\openrr_captures`), and `CaptureFrames` (default `36`), then press `Ctrl+Shift+F9` (configurable via `CaptureHotkey` or `CaptureStartFrame`).
3. **One-Click Self-Check**:
   - **Windows**: Copy `OtterRR/tools/otterrr-cap-check.exe` into the capture folder and double-click (no Python required);
   - **Linux / Cross-Platform**: Run `python3 OtterRR/tools/otterrr-cap-check.py <capture_folder>` (pure Python 3 stdlib, auto-accelerated when `numpy` is installed);
   - Share clips marked `[OK]` in `CAPTURE_CHECK_SUMMARY_{CN,EN}.txt` and `CAPTURE_CHECK_DETAIL.json`.

</details>

---

## 5. Building & License

### 5.1 Building from Source & Packaging (WSL / Linux / GitHub Actions)

Install `x86_64-w64-mingw32-g++`, `python3`, and `glslangValidator`, then run:

```bash
bash asi/build/build_asi.sh
```

Staged build artifacts are placed in `build/asi/stage/` (split debug symbols at `build/asi/OtterRR.debug`, unit tests at `build/asi/test_asi_units.exe`). When both offline ACO targets (`gfx1201` / `gfx1200`) are present or `OPENRR_PACKAGE_ZIP=1` is set, the build validates the stage tree and emits `dist/OtterRR-v<version>.zip` (currently `OtterRR-v2.0.1.zip`; or run `python asi/build/package_release.py` directly). See [`asi/build/mesa/README.md`](asi/build/mesa/README.md) for offline ACO record generation and [`.github/workflows/package.yml`](.github/workflows/package.yml) for CI packaging.

> **Hardware Validation Scope**: Runtime hardware validation is performed on AMD Radeon RX 9070 XT (`gfx1201`); `gfx1200` offline ACO records are verified via offline builds and static gates. Tested games include *Cyberpunk 2077*, *Portal with RTX*, *Resident Evil Requiem (`re9.exe`)*, *007 First Light*, *Phantom Blade Zero*, and *Indiana Jones and the Great Circle* (Vulkan).

<details>
<summary>Expand: Historical Validation Matrix & Benchmark Archives (<code>v0.1.x – v1.0.x</code>)</summary>

Historical hardware unit test logs (`test_asi_units.exe`), D3D12 Direct / Split / Vulkan bridge validation records, and prior A/B benchmark reports are archived in **[`docs/test-evidence/`](docs/test-evidence/README.md)**:
- **Foundational D3D12 / Engine Validation Log (RX 9070 XT)**: [`rx9070xt-d3d12-validation-2026-11-08.log`](docs/test-evidence/rx9070xt-d3d12-validation-2026-11-08.log).
- **`v0.1.7plus` Speed, Image Quality & VRAM Evaluation Report**: [`v017plus-speed-quality-eval.en.md`](docs/test-evidence/v017plus-speed-quality-eval.en.md) ([简体中文](docs/test-evidence/v017plus-speed-quality-eval.md)).
- **`v0.1.7` Stage 10 Validation Audit**: [`v017-stage10-audit.md`](docs/test-evidence/v017-stage10-audit.md).

</details>

---

## Acknowledgements

Special thanks to Bloodvenus, 米卡欣, 没义务回答任何问题, 一位路过的OW玩家, DovahKiinXII, 哎哟不错噢丶, and [@sbliuyongxin](https://github.com/sbliuyongxin) for their contributions to v2.0. If anyone was inadvertently left out, please feel free to reach out.

---

## License

### Free Software, Anti-Resale & Derivative Attribution Notice
This software is distributed **free of charge** for personal, noncommercial use. **Selling this plugin or its release packages, bundling it in paid modpacks or paywalled groups/downloads, or charging for "remote installation / setup / tuning" services is strictly prohibited.** If you paid for this package, request a refund immediately!

**Noncommercial forks, modifications, repackaged builds, and derivative works MUST comply with [NOTICE](NOTICE)**: derivative authors may credit their own changes, but MUST keep original author attribution (`TheAutomatic`), all upstream copyright notices, the official repository URL, and all `Required Notice:` lines intact. **Stripping attribution or altering binary metadata/version numbers to claim original authorship is strictly prohibited.**

### License Scope & Upstream Attributions
- **[This Repository (TheAutomatic / OtterRR, formerly OpenRR-ASI)](https://github.com/TheAutomatic/OtterRR)** — **[PolyForm Noncommercial License 1.0.0](LICENSE)** (see [NOTICE](NOTICE)): **Extensively rewritten and custom-built GPU compute kernels & low-level operator tuning, RDNA 4 offline ACO build/runtime pipeline, native RDNA 4 FP8 cooperative-matrix & Wave64 / post-processing / memory-compression shaders, the v2.0 high-speed inference architecture and zero-stock-weight packages (`.onrwdiff` / `.onrslim1` / `.onrv2c1`)**, D3D12 Direct / command-list splitting / native Vulkan / Linux Mesa RADV runtime hardening, native `.asi` plugin & in-game UI for OptiScaler, capture self-check & packaging tooling, and all compiled release binaries (note: `TheAutomatic` co-authored commits in upstream OpenRR `v0.1.8+` covering the OptiScaler plugin, ACO runtime pipeline, and lifecycle fixes originated from earlier work in this project under a one-way written grant for upstream integration; see [NOTICE](NOTICE) Section 7).
- **[Upstream OpenRR (OpenNeuralRendering/OpenRR，`v0.1.0–v0.1.7` MIT Baseline)](https://github.com/OpenNeuralRendering/OpenRR)** — **MIT License** (Copyright (c) 2026 OpenNR, Matheus Ferreira): Original clean-room Ray Reconstruction network reimplementation, baseline FP16 shaders (including experimental baseline `shaders-gfx11` layout), initial `nvngx_dlssd.dll` weight offset table, and foundational GPU engine, runtime, and validation test harnesses (full upstream MIT text preserved in [THIRD_PARTY.md](THIRD_PARTY.md); the offline `address32` ACO capture approach in the build scripts is adapted from Matheus Ferreira's record producer under direct authorization for offline build use only—see [NOTICE](NOTICE) Section 4).
- **Other Upstream & Third-Party Components** (`mochizuki0323/DLSSNR-AMD` ASI shell & PAL binary parser, OptiScaler Plugin SDK, MinHook, Vulkan-Headers, Mesa RADV/ACO, Noto Sans CJK SC, etc.) retain their respective open-source licenses; see [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md).

> This repository and its release packages (`.onrwdiff`, `.onrslim1`, and `.onrv2c1` self-developed zero-stock-weight packages) contain **no** proprietary NVIDIA binaries (such as `nvngx_dlssd.dll`), extracted proprietary neural network weights, or OptiScaler binaries. Users supply their own legitimate `nvngx_dlssd.dll` (`310.9.1.0` or `310.9.16.0`).
