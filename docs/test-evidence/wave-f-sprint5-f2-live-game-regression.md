# Wave F Sprint 5 — Track F2 Live-Game Regression & Multimodal Visual Comparison

> **Worker**: `w6-game-rtmlas`  
> **Hardware**: AMD Radeon RX 9070 XT 16 GB (`gfx1201`), Adrenalin `26.11.2`, Windows 11  
> **Same-Parent Strict Attribution Comparison**:
> - **Baseline (`7d38831`)**: `C:\work\wave-f-eval\s5-stage2-sweep\base_stage_7d38831` (`openrr-amd.asi` SHA-256 `48d30f50084759db932d00aab0e88f67252f7ecaa4d91e72014e385e7047042f`, `gfx1201` manifest `f23c3050524d9974`)
> - **Candidate (`wave-f-sprint5-sweep @ d78ba9c`, 7/10 merged 0-ULP stack: A2+B1+B3-post+B2b+C2-ii+C1+C2-iii)**: `C:\work\wave-f-eval\s5-stage2-sweep\final_stage` (`openrr-amd.asi` SHA-256 `93312ccb845069803e39a99915d3a7c7b9c9f503638d4d5267b7d3355719ee62`, `gfx1201` manifest `ebb51a7a46e98df3`)
> - **WP-C4b (`02cfafd`) attribution discipline**: Historical `02cfafd` differs from `7d38831` by 66 files and is strictly excluded from same-parent attribution (not mix-compared here).
> - **Artifact Root**: `C:\Temp\s5_w6_g6\run_f2_final\`

---

## 1. Live-Game Regression Matrix (Zero-RDS, Same Scene / Pose / Resolution / Exposure)

### 1.1 Portal with RTX (`hl2.exe -steam` via `set SteamAppId=2012840`, measured on `NvRemixBridge.exe`)
- **Config**: `3840x2160` borderless Ultra, `+map testchmb_a_02`, `ONR_RR_DIRECT=1`, staged read-only `rdna4-rt-layer` (`redrt_layer.dll` SHA-256 `714932e3edfa44e5...` + `rtx-remix-universal.toml` `ff1abfcdf79f28b1...` in `C:\Temp\s5_w6_g6\layer\`).
- **Real-Hit & Layer Verification (ALL 4 runs)**: `26/85` changed candidate SPVs live-hit (e.g., `d3d_enc0_attr_f_lt: 01d9743286 -> f9dd26bfe3`, `post_f_lt: b1148cfb27 -> d59e25c5b0`, `enc_stage_64_64_96_f_lt: 6a6f36de0f -> 2c26cbcd3a`, `dec_up_64_64_96_f_lx: b201bbfd1e -> f221124727`), `101/101` `compiler=ACO`, **`0` LLPC**, **`0` scratch**, `direct_guides=1 direct_output=1 sampler=1`, `redrt.log` `vk_result=0`, `remix-dxvk.log` zero sparse-disabled warnings.

| Mode | Package | Frames (20s) | Avg FPS | Avg FT (ms) | p50 FT (ms) | 1% Low FPS (p99) | GPUBusy (ms) | OpenRR GPU avg (ms) | Consec-Frame MAD (u8) | Visual 100% Crop |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`New=1`** | `base_7d38831` | 1,034 | 51.96 | 19.244 | 19.231 | 48.80 | 18.253 | 6.35 | `[0.555, 0.537]` | `crop_portal_new_base_vs_sweep.png` |
| **`New=1`** | **`sweep d78ba9c`** | 1,045 | **52.43 (+0.47)** | **19.072 (-0.172)** | **19.063 (-0.168)** | **49.65 (+0.85)** | 18.235 | **6.34 (-0.01)** | `[0.756, 0.587]` | Clean, 0 artifacts/striping |
| **`Fast=2`** | `base_7d38831` | 1,058 | 53.11 | 18.829 | 18.812 | 50.29 | 17.954 | 6.04 | `[0.609, 0.590]` | `crop_portal_fast_base_vs_sweep.png` |
| **`Fast=2`** | **`sweep d78ba9c`** | 1,059 | **53.21 (+0.10)** | **18.792 (-0.037)** | **18.763 (-0.049)** | 50.08 (-0.21) | 17.917 | **6.00 (-0.04)** | `[0.791, 0.618]` | Clean, 0 artifacts/striping (`35.98 dB` vs base) |

### 1.2 Minecraft RTX Remix (`javaw.exe`, 100% isolated `C:\Temp\s5_w6_g6\mc_isolated`)
- **Config**: `3840x2160` (`render 1920x1080 -> 3840x2160`), `renderDistance=12`, fresh isolated copy of `NVIDIA RTX Demo` (`s5_g6_rtmlas_demo`), fixed static spectator pose (`498 125 123`, `yaw=104°`, `pitch=22°`), `DayTime=6000`.
- **Real-Hit Verification (ALL 4 runs)**: `22/72` changed candidate SPVs live-hit (`post_f_lt: b1148cfb27 -> d59e25c5b0`, `enc_stage_64_64_96_f_lt: 6a6f36de0f -> 2c26cbcd3a`, `dec_up_64_64_96_f_lx: b201bbfd1e -> f221124727`), `86/86` `compiler=ACO`, **`0` LLPC**, **`0` scratch**, `sampler=1`, `remix-dxvk.log` zero sparse-disabled warnings.

| Mode | Package | Frames (20s) | Avg FPS | Avg FT (ms) | p50 FT (ms) | 1% Low FPS (p99) | GPUBusy (ms) | OpenRR p50 (ms) | Visual 100% Crop |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`New=1`** | `base_7d38831` | 976 | 49.05 | 20.387 | 20.376 | 45.72 | 19.660 | 7.19 | `crop_mc_new_base_vs_sweep.png` |
| **`New=1`** | **`sweep d78ba9c`** | 980 | **49.27 (+0.22)** | **20.298 (-0.089)** | **20.270 (-0.106)** | **46.61 (+0.89)** | 19.655 | **7.15 (-0.04)** | Clean (`32.50 dB`, animated water/boat bob only) |
| **`Fast=2`** | `base_7d38831` | 996 | 50.04 | 19.983 | 19.966 | 47.49 | 19.340 | 6.87 | `crop_mc_fast_base_vs_sweep.png` |
| **`Fast=2`** | **`sweep d78ba9c`** | 1,000 | **50.21 (+0.17)** | **19.916 (-0.067)** | **19.895 (-0.071)** | **47.66 (+0.17)** | 19.260 | **6.82 (-0.05)** | Clean (`34.13 dB`, animated water/boat bob only) |

### 1.3 Godot Vulkan NGX Host (`godotgame_vk.exe`, 100% isolated `--runtime`)
- **Config**: `960x540 -> 1920x1080`, `--host-api vulkan --mode rr-noisy --clean-raw --frames 45`, `--scene=alley --light=day --post=aces --static`, modern OptiScaler API v3 (`version.dll` copied read-only as isolated `dxgi.dll`/`OptiScaler.dll`) + `nvngx_dlssd.dll` in isolated `C:\Temp\s5_w6_g6\godot_rt_v3_*` (zero mutation of `godot-testenv-20261031/game/`).
  - *Self-audit note*: Initial run with legacy Nov-7 `game/dxgi.dll` (`d94fb15f`, pre-API v3) did not load `openrr-amd.asi` (`orr_log=False, ACO=0`); immediately caught and re-executed with isolated modern OptiScaler API v3 runtime (`godot_orr_*`).
- **Real-Hit & Validation Verification (ALL 4 runs)**: `22/72` changed candidate SPVs live-hit (`post_f_lt`, `enc_stage_64_64_96_f_lt`, `dec_up_64_64_96_f_lx`, etc.), `86/86` `compiler=ACO`, **`0` LLPC**, **`0` scratch**, `validation_errors=0`, `general_errors=0`, `destroy after 45 network frames`.

| Mode | Output Parity (`45/45` `postGodot*.png`) | Full PSNR / MAD (`f0040`) | Base Consec MAD (`f40->41->42`) | Cand Consec MAD (`f40->41->42`) | Visual 100% Crop |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`New=1`** | **`45/45` 100% SHA-256 BIT-EXACT identical** | **∞ (`99.99 dB`) / `0.0000`** | `[10.8149, 10.7966]` | **`[10.8149, 10.7966]`** (exact) | `crop_godot_orr_new_base_vs_sweep.png` (10x Diff = pure black) |
| **`Fast=2`** | **`45/45` 100% SHA-256 BIT-EXACT identical** | **∞ (`99.99 dB`) / `0.0000`** | `[10.8408, 10.8198]` | **`[10.8408, 10.8198]`** (exact) | `crop_godot_orr_fast_base_vs_sweep.png` (10x Diff = pure black) |

---

## 2. Multimodal Visual Inspection & State Restoration Verification

- **Multimodal Inspection**: All 6 side-by-side 100% crop sheets (`crop_portal_{new,fast}`, `crop_mc_{new,fast}`, `crop_godot_orr_{new,fast}`) were directly inspected visually:
  - Zero 32×32 striping, zero NaN/black blocks, zero checkerboard artifacts, zero abnormal consecutive-frame flicker across Portal RTX, MC RTX, and Godot Vulkan.
  - Godot Vulkan (`godotgame_vk.exe`) confirmed **90/90 (`45/45 New=1` + `45/45 Fast=2`) SHA-256 bit-exact output identity** while live-executing `22` changed candidate `d78ba9c` ACO kernels (`0` LLPC, `0` scratch, `0` validation errors).
- **Clean State Restoration & Read-Only Verification**:
  - `restore_and_verify.py` verified **16/16** original MC RTX, Portal RTX, and Godot config/plugin SHA-256 hashes `[OK]` matching pre-run `C:\Temp\s5_w6_g6\provenance.json`.
  - `<USER_HOME>/work/rdna4-rt-layer` 100% untouched (read-only); staged copies & hashes preserved in `C:\Temp\s5_w6_g6\layer\`.
  - `0` lingering Windows PIDs (`0` `javaw`, `0` `hl2`, `0` `NvRemixBridge`, `0` `godotgame`, `0` `RadeonDeveloper*`).
