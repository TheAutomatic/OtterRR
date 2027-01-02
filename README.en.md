<div align="center">
  <img src="assets/branding/otterrr-logo.png" alt="OtterRR" width="128" />
  <h1>OtterRR</h1>
  <p>AMD Radeon Ray Reconstruction Plugin</p>
  <p>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/v/release/TheAutomatic/OtterRR?include_prereleases&label=Release&color=007ec6" alt="Release" /></a>
    <a href="https://github.com/TheAutomatic/OtterRR/releases"><img src="https://img.shields.io/github/downloads/TheAutomatic/OtterRR/total?label=Downloads&color=4c1" alt="Downloads" /></a>
    <a href="https://github.com/TheAutomatic/OtterRR/graphs/contributors"><img src="https://img.shields.io/github/contributors/TheAutomatic/OtterRR?label=Contributors&color=007ec6" alt="Contributors" /></a>
    <img src="https://img.shields.io/badge/Platform-Windows%20x64%20%7C%20Linux-555555" alt="Platform: Windows x64 | Linux" />
    <img src="https://img.shields.io/badge/GPU-AMD%20RDNA%204%20%2F%203.5%20%2F%203-ED1C24" alt="GPU: AMD RDNA 4 / 3.5 / 3" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial-007ec6" alt="License: PolyForm Noncommercial" /></a>
  </p>
  <p><a href="README.md">简体中文</a> · <strong>English</strong></p>
</div>

> [!IMPORTANT]
> **Source-Available · Completely Free · No Resale or Stripped Attribution**
> - **Free Noncommercial License**: Code, build/packaging tools, and compiled release binaries written or modified by `TheAutomatic` in this repository (**OtterRR**, formerly `OpenRR-ASI`) are licensed under **[PolyForm Noncommercial License 1.0.0](LICENSE)** for personal, noncommercial use only—**commercial resale, paid bundles/groups/downloads, and paid installation services are strictly prohibited** (if you paid for this tool, request a refund immediately!).
> - **Attribution Required for Forks**: Noncommercial modifications and derivative distributions MUST comply with **[NOTICE](NOTICE)**—you may credit your own changes, but MUST preserve attribution for the original author (`TheAutomatic`), all upstream and authorizing project authors ([OpenNeuralRendering/OpenRR](https://github.com/OpenNeuralRendering/OpenRR), [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD), [countervolts/d4r](https://github.com/countervolts/d4r), etc.), the official repository URL, and all `Required Notice:` lines; stripping attribution or altering binary metadata/version numbers to claim authorship is prohibited. See [License](#license).

Derived from **[OpenRR](https://github.com/OpenNeuralRendering/OpenRR)** by [Matheus Ferreira (`@MatheusFerreiraS`)](https://github.com/MatheusFerreiraS), **OtterRR** builds upon its baseline Ray Reconstruction implementation with extensively rewritten and custom-built GPU compute kernels, low-level operator tuning, and an RDNA 4 offline ACO & native FP8 Wave64 acceleration pipeline—packaged as a native `.asi` plugin for **[OptiScaler](https://github.com/optiscaler/OptiScaler)** (ready out of the box with **[RedOtter](https://github.com/TheAutomatic/dlss-5-amd-project)**).

**`v2.2.0`** introduces a next-generation **Wave64 compute architecture and compact memory pipeline** for RDNA 4—drawing inspiration from **[d4r](https://github.com/countervolts/d4r) `v0.2.1`** under direct permission from its authors—substantially cutting frame times and VRAM usage without pruning model weights. It also adds architecture-aware preset routing: RDNA 4 defaults to stock-precision **`Full`** alongside a faster **`Quality`** tier and a high-precision **`Fidelity`** option, while RDNA 3 / 3.5 retains the full 7-preset lineup.

**Quick Links**: [1. Key Highlights](#1-key-highlights) · **[2. ⚡ Installation & Upgrade](#2--installation--upgrade)** · [3. Presets & Quality/Performance Benchmarks](#3-presets--qualityperformance-benchmarks) · [4. FAQ & Troubleshooting](#4-faq--troubleshooting) · [5. Building from Source](#5-building-from-source) · [License](#license)

---

## 1. Key Highlights

- **⚡ Next-Gen RDNA 4 Wave64 Pipeline**<br>
  Offline-precompiled ACO pipelines + native FP8 Wave64 cooperative-matrix kernels + compact memory arena & transparency-layer optimizations. On RX 9070 XT, default `Full` reaches **4.87 ms** at 4K Performance in *Cyberpunk 2077* (**-14.9%** vs `v2.1.2 Full`) and **6.39 ms** at 4K Balanced in *Crimson Desert*, with feature VRAM down to **~654 MiB (4K Quality) / ~447 MiB (4K Performance)**.

- **🎯 Architecture-Aware Presets: Fidelity & High FPS**<br>
  Default `Preset = auto` selects the best baseline per GPU architecture: **RDNA 4** focuses on stock-weight **`Full` (Default)**, lightweight-accelerated **`Quality`**, and Wave64 W8A16 **`Fidelity`** (under `More Presets`); **RDNA 3 / 3.5** defaults to **`Quality`** and retains all 7 presets.

- **🧩 Native OptiScaler Plugin · Windows & Linux**<br>
  Built for OptiScaler Nightly as a drop-in `.asi` plugin. Live GPU timings, instant preset switching without restart, ~0.5 s `OtterRR.ini` auto hot-reload, and built-in English / Chinese / Japanese / Korean UI (plus custom language files); one unified archive supports **Windows x64** and **Linux / SteamOS** (verified on Mesa RADV 26.2.8 & 26.3.0).

- **🛡️ Zero Stock Weights · Fail-Closed Safety**<br>
  Ships zero proprietary stock weights. Automatically reads a local legitimate `nvngx_dlssd.dll` (supports `310.9.1.0` / `310.9.16.0`) at startup and disables safely on missing or mismatched files.

---

## 2. ⚡ Installation & Upgrade

### 2.1 System Requirements

- **Supported GPUs**:
  - **AMD Radeon RX 9000 series (RDNA 4)**: Full primary support with the new Wave64 native FP8 pipeline and offline ACO records across `Full` (Default), `Quality`, and `Fidelity`.
  - **AMD Radeon RX 7000 series / 780M / 800M (RDNA 3 / 3.5)**: Automatically selects the dedicated `shaders-gfx11/` (FP16 WMMA) pipeline path, defaults to `Quality`, and retains all 7 presets (including 4-Dec HeadFA, L1 Slim, and `v2.1`).
- **Supported Operating Systems** (single unified archive):
  - **Windows x64**: Recent AMD Adrenalin driver with Vulkan 1.3 and D3D12 Direct / native Vulkan support.
  - **Linux / SteamOS (Wine / Proton)**: Runs directly on system **Mesa RADV >= 26.2.8** (verified on **26.2.8** and **26.3.0**)—no custom driver builds or wrapper scripts needed.
- **Host Framework**: Official **[OptiScaler](https://github.com/optiscaler/OptiScaler) Nightly (v0.10+)**.
- **Original `nvngx_dlssd.dll` File**: Supports **`310.9.1.0`** and **`310.9.16.0`** (already included in many Ray Reconstruction game folders; not distributed by this project—use your game's copy or place your own legitimate file).

### 2.2 Option 1: One-Click RedOtter Graphical Launcher (Recommended)

Use the **[RedOtter (`dlss-5-amd-project`)](https://github.com/TheAutomatic/dlss-5-amd-project)** graphical launcher (available for Windows and Linux / SteamOS) for automatic deployment, updates, checksum verification, and setup alongside other plugins.

### 2.3 Option 2: Manual Archive Installation (Unified Windows & Linux Package)

1. Make sure official **OptiScaler Nightly (v0.10+)** is installed in your game directory (the folder containing the game `.exe`, `dxgi.dll`, and `OptiScaler.ini`).
2. Extract `OtterRR-v2.2.0.zip` directly into the game root directory and verify the folder layout:

```text
<Game Root Directory> (folder containing the game .exe and OptiScaler.ini)
├── dxgi.dll                        # Official OptiScaler Nightly (v0.10+) (or winmm.dll / other proxy DLL)
├── OptiScaler.ini                  # Must set [Plugins] LoadAsiPlugins=true
├── nvngx_dlssd.dll                 # From the game or user-supplied (310.9.1.0 / 310.9.16.0; or inside OtterRR/)
├── OtterRR.ini                     # OtterRR config (default Preset = auto; ~0.5 s auto hot-reload)
├── OptiScaler/
│   └── plugins/
│       └── OtterRR.asi             # OtterRR core ASI plugin (never rename to *-loadlate.asi)
└── OtterRR/
    ├── patches/                    # 7 zero-stock-weight packages (used by RDNA 3 / 3.5 presets)
    ├── shaders/                    # 162 RDNA 4 shaders (*.spv, including the new Wave64 pipeline)
    ├── shaders-gfx11/              # 130 RDNA 3 / 3.5 shaders (*.spv)
    ├── aco/                        # Offline RDNA 4 ACO pipelines for Windows (gfx1201 / gfx1200; ignored on Linux)
    ├── lang/                       # Built-in EN/zh-CN/ja/ko localization (drop in <name>.txt for custom languages) & CJK fonts (fonts/)
    └── tools/                      # One-click capture self-check tool (otterrr-cap-check.exe / .py)
```

3. Enable ASI plugin loading in `OptiScaler.ini` (disabled by default in OptiScaler):

```ini
[Plugins]
LoadAsiPlugins=true
```

4. **Additional Notes for Linux / SteamOS (Wine / Proton)**:
   - Keep exact **`OptiScaler/plugins/OtterRR.asi`** folder casing (`O` and `S` capitalized) on case-sensitive Linux filesystems so extracting merges cleanly into OptiScaler's `OptiScaler/plugins/` directory;
   - Set Steam launch options to: `WINEDLLOVERRIDES="dxgi=n,b" %command%`.

<details>
<summary>Expand: Upgrading from Older Releases</summary>

- **Upgrading from `v2.1.x` or `v2.2.0-preview*`**: `v2.2.0` updates the RDNA 4 shader set and offline ACO records. Before extracting `v2.2.0`, **empty your existing `OtterRR/shaders/`, `OtterRR/shaders-gfx11/`, and `OtterRR/aco/` folders** so stale shaders do not remain mixed in. Your existing `OtterRR.ini` can be kept as-is (legacy `Preset = balanced` etc. on RDNA 4 automatically map safely to `Full`).
- **Upgrading from `v1.0.x` / `v2.0.x`**: Also empty `OtterRR/patches/` alongside `shaders/`, `shaders-gfx11/`, and `aco/` before extracting.
- **Upgrading from `v0.1.x` (`openrr-amd.asi`)**: **Delete** legacy `OptiScaler/plugins/openrr-amd.asi`, the `openrr-amd/` folder, and any leftover `openrr-ngx-host.dll` (plus any manual `[Libraries] NvngxPath` override in `OptiScaler.ini`) to avoid duplicate plugin loading. Legacy `openrr-amd.ini` settings migrate automatically on first save.

</details>

---

## 3. Presets & Quality/Performance Benchmarks

### 3.1 In-Game Preset Dropdown & INI Mapping

Press `Insert` in-game to open OptiScaler -> **`PLUGINS -> OtterRR`** and choose directly from the **preset dropdown** to apply without restarting. You can also edit `[OtterRR]` in [OtterRR.ini](asi/OtterRR.ini) (~0.5 s auto hot-reload; defaults to `Mode = standard`, `Preset = auto`):

| UI Preset | INI Setting | Architecture Support & Positioning |
|---|---|---|
| **Auto** | `Preset = auto` | Default: resolves to **`Full`** on RDNA 4 and **`Quality`** on RDNA 3 / 3.5 |
| **Full** | `Preset = full` | **RDNA 4 Default**: stock-weight Wave64 baseline with strong speed & fidelity; also the unpruned fast baseline on RDNA 3 |
| **Quality** | `Preset = quality` | **RDNA 4 Fast Tier / RDNA 3 Default**: stock-weight light acceleration on RDNA 4 keeping quality close to `Full` |
| **Fidelity** | `Mode = fidelity` | **High-Precision Reference**: on RDNA 4, placed under `More Presets` (`Not Recommended` due to higher frame time & VRAM for small precision gains); shown by default on RDNA 3 |
| **Balanced / Performance / Ultra Performance / v2.1** | `Preset = balanced` / `performance` / `ultra_performance` / `v2.1` | **Currently RDNA 3 / 3.5 only** (clamps safely to `Full` on RDNA 4; next-generation Wave64 speed presets for RDNA 4 are planned for future releases) |

### 3.2 NGX Offline Replay Quality & Performance Benchmarks (RX 9070 XT Steady State)

Measured using a unified NGX offline replay harness over identical real-game capture sequences (`64` warmup + `128` steady-state frames, median `P50`; AMD results on **RX 9070 XT · D3D12 ACO**, `nvngx_dlssd.dll 310.9.1.0`). Quality is reported separately against both a **Pure FP32 Reference** and **RTX 50-Series Native Output**:

#### Table 1: vs Pure FP32 Reference (Fidelity to Ideal Model Precision; all OtterRR runs on RX 9070 XT)

| Test Scene | Configuration / GPU | Steady Frame Time (P50) | PSNR-01 ↑ | PSNR-Reinhard ↑ | HDR-FLIP ↓ | CVVDP (JOD) ↑ |
|---|---|---:|---:|---:|---:|---:|
| ***Crimson Desert***<br>4K Balanced (`2272×1280 → 4K`) | **OtterRR v2.2.0 Quality** | **6.10 ms** | 45.06 dB | 48.96 dB | 0.0580 | 9.800 |
| | **OtterRR v2.2.0 Full (Default)** | **6.39 ms** | **45.85 dB** | **49.83 dB** | **0.0519** | **9.827** |
| | **OtterRR v2.2.0 Fidelity** | 10.18 ms | 47.09 dB | 50.99 dB | 0.0466 | 9.865 |
| | OtterRR v2.1.2 Full (Prev Gen) | 7.28 ms | 45.58 dB | 49.47 dB | 0.0556 | 9.821 |
| | RTX 5070 (Native) | 7.69 ms | 45.42 dB | 49.31 dB | 0.0549 | 9.819 |
| | RTX 5070 Ti (Native)* | 5.14–5.48 ms | 45.42 dB | 49.31 dB | 0.0549 | 9.819 |
| | RTX 40 Series (Quality Ref) | — | 45.41 dB | 49.32 dB | 0.0548 | 9.822 |
| ***Cyberpunk 2077***<br>4K Performance (`1920×1080 → 4K`) | **OtterRR v2.2.0 Quality** | **4.66 ms** | 40.37 dB | 46.00 dB | 0.0463 | 9.767 |
| | **OtterRR v2.2.0 Full (Default)** | **4.87 ms** | 41.06 dB | 46.75 dB | 0.0432 | **9.807** |
| | **OtterRR v2.2.0 Fidelity** | 7.67 ms | **42.24 dB** | **47.95 dB** | **0.0391** | **9.831** |
| | OtterRR v2.1.2 Full (Prev Gen) | 5.72 ms | 41.56 dB | 47.18 dB | 0.0451 | 9.813 |
| | RTX 5070 (Native) | 6.20 ms | 41.15 dB | 46.85 dB | 0.0414 | 9.801 |
| | RTX 5070 Ti (Native)* | 4.19–4.45 ms | 41.15 dB | 46.85 dB | 0.0414 | 9.801 |
| | RTX 40 Series (Quality Ref) | — | 41.40 dB | 47.12 dB | 0.0413 | 9.815 |

#### Table 2: vs RTX 50-Series Native Output (Parity with Native NVIDIA 50-Series Output; all OtterRR runs on RX 9070 XT)

| Test Scene | Configuration / GPU | Steady Frame Time (P50) | PSNR-01 ↑ | PSNR-Reinhard ↑ | HDR-FLIP ↓ | CVVDP (JOD) ↑ |
|---|---|---:|---:|---:|---:|---:|
| ***Crimson Desert***<br>4K Balanced (`2272×1280 → 4K`) | **OtterRR v2.2.0 Quality** | **6.10 ms** | 45.13 dB | 48.99 dB | 0.0579 | 9.804 |
| | **OtterRR v2.2.0 Full (Default)** | **6.39 ms** | 46.06 dB | 49.94 dB | 0.0517 | 9.841 |
| | **OtterRR v2.2.0 Fidelity** | 10.18 ms | **46.96 dB** | **50.84 dB** | **0.0478** | **9.863** |
| | OtterRR v2.1.2 Full (Prev Gen) | 7.28 ms | 45.42 dB | 49.30 dB | 0.0561 | 9.814 |
| | RTX 40 Series (Quality Ref) | — | 47.43 dB | 51.45 dB | 0.0459 | 9.867 |
| ***Cyberpunk 2077***<br>4K Performance (`1920×1080 → 4K`) | **OtterRR v2.2.0 Quality** | **4.66 ms** | 42.76 dB | 48.30 dB | 0.0373 | 9.810 |
| | **OtterRR v2.2.0 Full (Default)** | **4.87 ms** | 43.85 dB | 49.42 dB | 0.0333 | **9.871** |
| | **OtterRR v2.2.0 Fidelity** | 7.67 ms | **44.92 dB** | **50.58 dB** | **0.0289** | **9.881** |
| | OtterRR v2.1.2 Full (Prev Gen) | 5.72 ms | 42.96 dB | 48.53 dB | 0.0375 | 9.853 |
| | RTX 40 Series (Quality Ref) | — | 44.77 dB | 50.34 dB | 0.0288 | 9.870 |

> **How to Read These Metrics & Notes**:
> - **Metrics at a glance**: `PSNR-01` (clamped `[0, 1]`) and `PSNR-Reinhard` (tone-mapped to reflect HDR highlights) measure pixel similarity—**higher is closer**; `HDR-FLIP` is NVIDIA's open-source HDR visual error metric—**lower is better**; `CVVDP (JOD)` is Cambridge's perceptual image quality score (out of `10.0` for visually identical, with `9.7+` already very close)—**higher is better**.
> - **Cross-GPU reference notes**: *`RTX 5070 Ti` frame times are shown as the range across **two separate retail test systems** to reflect normal platform, clock, and environment variance; this test run also sits roughly ~2% behind the best observed timing state on this RX 9070 XT host. Native reference frame times for Table 2 are RTX 5070 `7.69 / 6.20 ms` and RTX 5070 Ti `5.14–5.48 / 4.19–4.45 ms`; `RTX 40 Series` is included as a series-level image quality reference without single-machine frame times.

<details>
<summary>Expand: RX 9070 XT VRAM Footprint, DRS Stability & Weight Consistency</summary>

- **Feature VRAM Footprint (RX 9070 XT, `v2.2.0` compact arena)**:
  - `Full` / `Quality`: **~653.5 MiB** at 4K Quality, **~446.5 MiB** at 4K Performance (~+1.2 MiB with transparency-layer history active).
  - `Fidelity` (Wave64 W8A16 + RGBA16F history): **~792.1 MiB** at 4K Quality, **~585.0 MiB** at 4K Performance.
- **Comparison vs Official NGX (Most Noticeable in 4K & DRS Titles)**: While VRAM differences can feel modest in single fixed-resolution runs, in 4K titles—especially with Dynamic Resolution Scaling (DRS)—official NVIDIA NGX (`310.9.1.0`) typically retains **~1.32–1.85 GiB** internally (`1.68–2.14 GiB` steady DXGI process commitment and up to `2.45 GiB` DRS peak; see [`v017plus-speed-quality-eval.en.md` §2.3](docs/test-evidence/v017plus-speed-quality-eval.en.md)). OtterRR's lifetime-aliased compact arena further reduces footprint in `v2.2.0` and cleanly retires superseded allocations across DRS and transparency-layer switches, leaving valuable headroom on 12 GB / 16 GB GPUs at 4K RT.
- **DLL Weight Equivalence**: All Preset F tensors, inline scalars, and the noise table read by OtterRR are 100% byte-identical between `nvngx_dlssd.dll 310.9.1.0` and `310.9.16.0`.

</details>

---

## 4. FAQ & Troubleshooting

1. **`OtterRR` tab does not appear on `Insert` or Ray Reconstruction is inactive**
   - Verify you are using **OptiScaler Nightly (v0.10+)** and `[Plugins] LoadAsiPlugins=true` is enabled in `OptiScaler.ini`;
   - **Never rename `OtterRR.asi` to `*-loadlate.asi`**: delayed loading misses startup capability registration and device initialization;
   - Check `Upscalers -> RR Upscaler` in OptiScaler and make sure `auto` or **`OtterRR`** is selected.
2. **`OtterRR.log` reports missing or unsupported `nvngx_dlssd.dll`**
   - Place a legitimate **`nvngx_dlssd.dll`** (**`310.9.1.0`** or **`310.9.16.0`**) in the game root folder or inside `OtterRR/`. If you upgraded from an older release, make sure stale files were cleared from `OtterRR/shaders/` and `OtterRR/aco/` before extracting.
3. **Can OtterRR run alongside other `.asi` plugins (such as [`dlssnr-amd.asi`](https://gitlab.com/mochizuki0323/DLSSNR-AMD))?**
   - Yes. Place the plugins together in `OptiScaler/plugins/` (without `loadlate` on either). In D3D12 titles, OtterRR automatically uses conflict-free direct execution with isolated temporal history (note: stacking `dlssnr-amd.asi` over OtterRR output is not yet supported in native Vulkan games).
4. **Why does denoising take a few seconds to kick in right after launching a game?**
   - By design, weight assembly and pipeline compilation run asynchronously on a background thread so game startup never freezes; frames pass through scaled until background compilation finishes.

<details>
<summary>Expand: 3-Step Built-In Log Diagnostics</summary>

If you encounter slowdowns, visual artifacts, or crashes, inspect **`OtterRR.log`** in the game folder:
1. **Standard Log Check (Frame 1 & Every 600 Frames)**: Confirm the active backend (`D3D12 Direct` or `Vulkan (the game's device)` rather than an unintended `Vulkan Bridge` fallback) and zero-copy status `direct_guides=1 direct_output=1` (RDNA 4 also logs `w64=1 flow=1 post_turns=1`; `ingest` and `pack` stay near 0 ms when zero-copy is active).
2. **D3D12 Deep Diagnostics (Empty Sentinel File)**: Create an empty file named **`OtterRR.dred`** next to the game `.exe` and relaunch to record `[d3d12 diag]` resource states and D3D12 device-removal breadcrumbs (delete the empty file when done).
3. **Per-Stage GPU Timestamps (Environment Variable)**: Launch with **`ONR_RR_STAMPS=1`** (Windows Steam: `cmd /c "set ONR_RR_STAMPS=1 && %command%"`; Linux Steam: `ONR_RR_STAMPS=1 %command%`) to log per-stage GPU timings every 600 frames (**remove/unset** the variable afterward rather than setting `0`).

</details>

<details>
<summary>Expand: Contributing Benchmarks & Offline Captures</summary>

1. **Required Baseline Mode**: Always switch to **`Full`** (select `Full` directly in the menu dropdown, or set `Mode = standard` + `Preset = full` in `OtterRR.ini` for auto hot-reload; keep the failing preset only when reporting a preset-specific visual bug).
2. **Recording Captures**: Uncomment `[Debug]` at the bottom of `OtterRR.ini` and confirm `CaptureEnabled = true` (D3D12 titles default to recommended `CaptureFormat = raw_ngx`, ~1/4 size and cross-implementation compatible; set `CaptureFormat = onrcap` for native Vulkan titles). Adjust `CaptureDir` (template example is `D:\openrr-captures`; set `auto` or leave empty for `%LOCALAPPDATA%\OpenRR\captures\<ExeStem>`, or set `Z:\home\<user>\openrr_captures` on Linux Proton) and `CaptureFrames` (`16` recommended for bug reports, hard cap `60`), then press **`F9`** (configurable via `CaptureHotkey`).
3. **One-Click Self-Check for `.onrcap` Captures** (`CaptureFormat = onrcap` only):
   - **Windows**: Copy `OtterRR/tools/otterrr-cap-check.exe` into the capture folder and double-click (no Python required);
   - **Linux / Cross-Platform**: Run `python3 OtterRR/tools/otterrr-cap-check.py <capture_folder>` (pure Python 3 stdlib, auto-accelerated when `numpy` is installed);
   - Share clips marked `[OK]` in `CAPTURE_CHECK_SUMMARY_{CN,EN}.txt` and `CAPTURE_CHECK_DETAIL.json`.

</details>

---

## 5. Building from Source

### 5.1 Building from Source & Packaging (WSL / Linux / GitHub Actions)

Install `x86_64-w64-mingw32-g++`, `python3`, and `glslangValidator`, then run:

```bash
bash asi/build/build_asi.sh
```

Staged build artifacts are placed in `build/asi/stage/` (split debug symbols at `build/asi/OtterRR.debug`, unit tests at `build/asi/test_asi_units.exe`). When both offline ACO targets (`gfx1201` / `gfx1200`) are present or `OPENRR_PACKAGE_ZIP=1` is set, the build validates the stage tree and emits `dist/OtterRR-v<version>.zip` (currently `OtterRR-v2.2.0.zip`; or run `python asi/build/package_release.py` directly). See [`asi/build/mesa/README.md`](asi/build/mesa/README.md) for offline ACO record generation and [`.github/workflows/package.yml`](.github/workflows/package.yml) for CI packaging.

> **Hardware Validation Scope**: Runtime hardware validation is performed on AMD Radeon RX 9070 XT (RDNA 4, `gfx1201`); RDNA 3 (`gfx1103`, AMD Radeon 780M) is hardware-verified on D3D12 and Vulkan spot-checks (no fallbacks, `direct_guides=1 direct_output=1 sampler=1`), and `gfx1200` offline ACO records are verified via offline builds and static gates. Tested games include *Cyberpunk 2077*, *Crimson Desert*, *Portal with RTX*, *Resident Evil Requiem (`re9.exe`)*, *007 First Light*, *Phantom Blade Zero*, and *Indiana Jones and the Great Circle* (Vulkan).

<details>
<summary>Expand: Historical Validation Matrix & Benchmark Archives (<code>v0.1.x – v1.0.x</code>)</summary>

Historical hardware unit test logs (`test_asi_units.exe`), D3D12 Direct / Split / Vulkan bridge validation records, and prior A/B benchmark reports are archived in **[`docs/test-evidence/`](docs/test-evidence/README.md)**:
- **Foundational D3D12 / Engine Validation Log (RX 9070 XT)**: [`rx9070xt-d3d12-validation-2026-11-08.log`](docs/test-evidence/rx9070xt-d3d12-validation-2026-11-08.log).
- **`v0.1.7plus` Speed, Image Quality & VRAM Evaluation Report**: [`v017plus-speed-quality-eval.en.md`](docs/test-evidence/v017plus-speed-quality-eval.en.md) ([简体中文](docs/test-evidence/v017plus-speed-quality-eval.md)).
- **`v0.1.7` Stage 10 Validation Audit**: [`v017-stage10-audit.md`](docs/test-evidence/v017-stage10-audit.md).

</details>

---

## Contributors & Acknowledgements

### Code Contributors

<a href="https://github.com/TheAutomatic/OtterRR/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=TheAutomatic/OtterRR&max=12&columns=12" height="36" alt="Contributors" />
</a>

### Community Acknowledgements

- Special thanks to [mochizuki0323](https://gitlab.com/mochizuki0323) and [@lmxxf](https://github.com/lmxxf) for their foundational contributions to the project's infrastructure.
- Special thanks to Bloodvenus, [@mikaxin](https://github.com/mikaxin), 没义务回答任何问题, 一位路过的OW玩家, DovahKiinXII, 哎哟不错噢丶, and [@sbliuyongxin](https://github.com/sbliuyongxin) for their contributions to the v2.0 series. If anyone was inadvertently left out, please feel free to reach out.
- Special thanks to the **[d4r](https://github.com/countervolts/d4r)** project and its authors for the `v0.2.1` Wave64 design inspiration and direct permission.

---

## License

### Free Software, Anti-Resale & Derivative Attribution Notice
This software is distributed **free of charge** for personal, noncommercial use. **Selling this plugin or its release packages, bundling it in paid modpacks or paywalled groups/downloads, or charging for "remote installation / setup / tuning" services is strictly prohibited.** If you paid for this package, request a refund immediately!

**Noncommercial forks, modifications, repackaged builds, and derivative works MUST comply with [NOTICE](NOTICE)**: derivative authors may credit their own changes, but MUST keep original author attribution (`TheAutomatic`), all upstream and authorizing copyright notices, the official repository URL, and all `Required Notice:` lines intact. **Stripping attribution or altering binary metadata/version numbers to claim original authorship is strictly prohibited.**

This project **does not welcome or license** Anthropic, PBC, its affiliates, employees, crawlers (including ClaudeBot), or models/services to access, scrape, or train on this repository; see [NOTICE](NOTICE) for full terms.

### License Scope & Upstream Attributions
- **[This Repository (TheAutomatic / OtterRR, formerly OpenRR-ASI)](https://github.com/TheAutomatic/OtterRR)** — **[PolyForm Noncommercial License 1.0.0](LICENSE)** (see [NOTICE](NOTICE)): **Extensively rewritten and custom-built GPU compute kernels & low-level operator tuning, RDNA 4 offline ACO build/runtime pipeline, native RDNA 4 FP8 cooperative-matrix & Wave64 / post-processing / memory-compression shaders, zero-stock-weight packages (`.onrwdiff` / `.onrslim1` / `.onrv2c1`)**, D3D12 Direct / command-list splitting / native Vulkan / Linux Mesa RADV runtime hardening, native `.asi` plugin & in-game UI for OptiScaler, capture self-check & packaging tooling, and all compiled release binaries (note: `TheAutomatic` co-authored commits in upstream OpenRR `v0.1.8+` covering the OptiScaler plugin, ACO runtime pipeline, and lifecycle fixes originated from earlier work in this project under a one-way written grant for upstream integration; see [NOTICE](NOTICE) Section 8).
- **[Upstream OpenRR (OpenNeuralRendering/OpenRR)](https://github.com/OpenNeuralRendering/OpenRR)** — **MIT License** (Copyright (c) 2026 Matheus Ferreira de Souza / OpenNR; covered across releases for OpenNR's own code under upstream's explicit MIT grant in **[MIT-PERMISSION.md](https://github.com/OpenNeuralRendering/OpenRR/blob/main/MIT-PERMISSION.md)**): Original clean-room Ray Reconstruction network reimplementation, baseline FP16 shaders (including experimental baseline `shaders-gfx11` layout), initial `nvngx_dlssd.dll` weight offset table, and foundational GPU engine, runtime, and validation test harnesses (full upstream MIT license and permission notice preserved in [THIRD_PARTY.md](THIRD_PARTY.md); the offline `address32` ACO capture approach in the build scripts is adapted from Matheus Ferreira's record producer under direct authorization for offline build use only—see [NOTICE](NOTICE) Section 5).
- **[d4r (countervolts/d4r)](https://github.com/countervolts/d4r)** — Selected RDNA 4 Wave64 compute kernel and architecture adaptations are derived from `d4r` (`v0.2.1`) under direct permission from its authors and redistributed with OtterRR (see [NOTICE](NOTICE) Section 4 and [THIRD_PARTY.md](THIRD_PARTY.md)). In return, OtterRR grants MIT permission to the `d4r` project via [MIT-PERMISSION.md](MIT-PERMISSION.md).
- **Other Upstream & Third-Party Components** (`mochizuki0323/DLSSNR-AMD` ASI shell & PAL binary parser, OptiScaler Plugin SDK, MinHook, Vulkan-Headers, Mesa RADV/ACO, Noto Sans CJK SC, etc.) retain their respective open-source licenses; see [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md).

> This repository and its release packages (`.onrwdiff`, `.onrslim1`, and `.onrv2c1` self-developed zero-stock-weight packages) contain **no** proprietary NVIDIA binaries (such as `nvngx_dlssd.dll`), extracted proprietary neural network weights, or OptiScaler binaries. Users supply their own legitimate `nvngx_dlssd.dll` (`310.9.1.0` or `310.9.16.0`).
