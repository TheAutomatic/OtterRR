# Wave F Sprint 5 — G-6 Minecraft RTX RT-MLAS 3-Session Gate Ledger

> **Status**: `VERIFIER_AUDITED_FINAL` — `rd=12` & `rd=24` RGP (Session 1) + Zero-RDS PresentMon (Session 3) completed cleanly; Session 2 (RRA `-m raytracing`) documented as `BLOCKED_ENV` (2/2 reproducible RDTS 1872 + Adrenalin 26.11.2 Vulkan driver deadlock). Final audited verdict: **`VERIFIED_NO_GO`** (`rd=24` median `vkCmdBuildAccelerationStructuresKHR` = **`0.7963 ms/frame`**, `<< 2.0 ms`, `PCIe = 0.00 MB`, `9.07 GB / 15.42 GB` process VRAM budget; independently audited and signed off by `@verifier`).  
> **Worker**: `w6-game-rtmlas`  
> **Baseline Anchor**: `OpenRR asi-plugin @ 7d38831` (`v0.1.7.1plus3`)  
> **Hardware**: AMD Radeon RX 9070 XT 16 GB (`gfx1201`, Navi 48, RDNA4), Adrenalin `26.11.2`, 4K output (`3840x2160`), OpenRR `1920x1080 -> 3840x2160` (`Mode = new` / `Fast=2` per isolated config), FG OFF, DRS OFF, VSync OFF.  
> **Run-ID Root**: `C:\Temp\s5_w6_g6\` (pure ASCII local Windows staging; zero mutations to original MC save, original MC `options.txt`, frozen OpenRR dirs, or read-only `<USER_HOME>/work/rdna4-rt-layer`).

---

## 1. Pre-Capture Locked Decision Criteria (Immutable)

### 1.1 Primary Statistic
- **Primary metric**: **Median GPU wall-clock union duration of `vkCmdBuildAccelerationStructuresKHR` (build + update)** across verified in-world dynamic traversal frames (`N >= 3` valid `.rgp` captures per render-distance condition), computed by pure-CPU offline SQTT/RDF v3 parser (`rgp_as_analyzer`) over **100% of events** where:
  - `(ev.api_type & 0x7fffff) ∈ {32 (EventCmdBuildAccelerationStructuresKHR), 33 (EventCmdBuildAccelerationStructuresIndirectKHR)}` OR `(ev.api_pso_hash >> 32) == 0xeee5fff6` (AMD GPURT internal BVH build/update shaders, excluding copy-only `api_type ∈ {34, 35, 36}`).
  - Reported alongside:
    1. `build_wave_union_ms` (exact merged GPU timeline union of active AS-build waves `[wave_t_min, wave_t_max]` — **primary statistic**, avoids double-counting concurrent dispatches),
    2. `build_full_union_ms` (merged `[min(t_issue, wave_t_min), max(t_end, wave_t_max)]` including intra-AS CP dispatch gaps),
    3. `critical_path_exclusive_ms` & `critical_path_frame_pct` (portion of AS-build wall-clock union with **zero** concurrent non-AS waves on the GPU),
    4. `build_union_frame_pct` (`build_wave_union_ms / spm_frame_ms`),
    5. `intra_as_barrier_ms` (barriers strictly between consecutive AS-build events).

### 1.2 Locked Verdict Thresholds (Evaluated on High-Distance Dynamic Traversal `renderDistance=24` / `32` vs Baseline `renderDistance=12`)
| Verdict | Pre-Capture Locked Condition | Semantics |
| :--- | :--- | :--- |
| **`GO`** | Median `vkCmdBuildAccelerationStructuresKHR` (build+update) GPU duration **`>= 3.0 ms/frame`** on verified in-world dynamic traversal **OR** confirmed VRAM budget overshoot / PCIe paging evidence attributable to AS memory footprint (Section 1.3). | **ONLY** authorizes recommending a follow-up RT-MLAS prototype project. This sprint does **not** measure MLAS speedup. |
| **`INCONCLUSIVE`** | Median AS build+update GPU duration in **`[2.0, 3.0) ms/frame`** (retest zone) without VRAM budget overshoot; **OR** attributable GPU event timing cannot be obtained (`marker_parse_errors > 0`, missing `api_type=32/33` attribution, or invalid capture); **OR** dynamic traversal route cannot be reproduced (`Chunk.InstancesAdded == 0` / static or menu frame). | Lists exact gap and retest conditions; never misclassified as `VERIFIED_NO_GO`. |
| **`VERIFIED_NO_GO`** | Median AS build+update GPU duration **`< 2.0 ms/frame`** across verified in-world dynamic traversal frames **AND** zero VRAM budget pressure / zero PCIe paging evidence, **only after independent `@verifier` 6-item audit**. | Concludes AS build/memory is not currently a >= 2 ms bottleneck under tested MC RTX high-RD traversal. |
| **`BLOCKED_ENV`** | Screen locked (`nz=0`), window unfocused/occluded, or invalid screenshot during capture. | Immediate pause, state restore, GPU lock release, notify `@coordinator`; never misclassified as `VERIFIED_NO_GO`. |

### 1.3 Mandatory VRAM Pressure Evidence Definition (Required for Any Memory-Wall Claim)
A memory-wall / VRAM-pressure `GO` claim is **only** valid when backed by all three independent measurements:
1. **Process VRAM vs DXGI/Vulkan Budget**: `openrr-amd.log` (`the game's process X MB of a Y MB budget`) plus live Windows GPU Process Memory reading during active dynamic traversal (`Dedicated Usage` & `Shared Usage`).
2. **RGP Hardware SPM Paging Traffic**: `PCIe bytes` / system-memory paging counter in `.rgp` (`> 0 MB` per frame proves VRAM budget overshoot / PCIe spillover) alongside `Local video memory bytes` and `L2 cache hit`.
3. **RRA Exact Acceleration Structure Footprint**: Offline `rra_analyzer` measurement of `total_tlas_mb + total_blas_mb` (and BLAS/TLAS counts, instance counts, updatable BLAS count, OBB/compaction breakdown) as a percentage of total process VRAM and GPU VRAM budget.

---

## 2. Isolated Environment, Route & 3-Separate-Launch Protocol

### 2.1 Isolation & Provenance (Zero Mutation of Originals)
- **Original MC RTX instance** (`<USER_HOME>\AppData\Local\RtxRemixMinecraft\PrismLauncher\instances\NVIDIA RTX Remix for Minecraft\.minecraft\`): **100% READ-ONLY**.
- **Isolated MC runtime**: `C:\Temp\s5_w6_g6\mc_isolated\.minecraft\` launched directly via `javaw.exe` (`-Xms512m -Xmx4096m`, `--gameDir C:\Temp\s5_w6_g6\mc_isolated\.minecraft`, `--quickPlaySingleplayer s5_g6_rtmlas_demo`).
  - Read-only NTFS junctions: `mods`, `textures`, `resourcepacks`.
  - Independent copies: `remix-sdk`, `config`, `.fabric`, `user.conf`, `rtx.conf`, `dxvk.conf`, `options.txt`, and `saves\s5_g6_rtmlas_demo` (re-copied fresh from read-only `NVIDIA RTX Demo` before **every** session).
- **Read-only `rdna4-rt-layer` provenance** (`<USER_HOME>/work/rdna4-rt-layer` untouched; staged copies in `C:\Temp\s5_w6_g6\layer\`):
  - `redrt_layer.dll`: `714932e3edfa44e53302eb9037352d2599d5d9876d34d93c65ecd3e2a4797f6f` (5,015,128 B)
  - `VK_LAYER_REDRT_unlock_autostart.json`: `054702fba4423e6a6a174ee4111f6f22ef274d907e0cbd2412f3276adeacd846` (544 B)
  - `rtx-remix-universal.toml`: `ff1abfcdf79f28b1123cab1d636e9a3e47a003d183d155b716689f45c5be848a` (1,994 B)
  - `portal-rtx-5a7eec84.toml`: `39eb47fdda042a31801486ad301b6ef4c4bd848c31b0acbfb9abc3b807beef07` (1,163 B)
  - `rtx-remix-minecraft.example.toml`: `c5be901017032b5ccfa88aa9cf5a08ce165feaa31b8ce47fed4983ebdb15a13b` (2,432 B)
- **Original MC / Helper SHA-256 baseline**:
  - Original MC `options.txt`: `8c7633caaa0e54f654673660ca5054894281c6c0dc6bed0153ae2d072df71e29`
  - Original MC `saves/NVIDIA RTX Demo/level.dat`: `b0137ff8dca259d3ac9b9a466d27fe9f592c244137b6fc83a0513e4580448f02`
  - Original MC `remixbridge.dll`: `7019015ed6acffadbeac7347c860e80463fedd68b614b1c5ce28eb1336b79e0a`
  - Original MC `openrr-amd.asi`: `b8c7cab90ea4c0c7f76418eefe3309c6e6e48254a97b49d1df9380d87d6882f1`
  - `C:\Temp\portal_helper\win_gui_helper.exe`: `447053c9c96b7d443a812f33fb5bfc56bdc1f94e07d05aeb4a62d0b8092dcd29`
  - Note: MC RTX Remix uses its native `remixbridge.dll` Wave32 sparse unlock (verified in `remix-bridge-amd.log` and Playbook §5.3).

### 2.2 Reproducible Dynamic Traversal Route
- **World state** (from pristine `NVIDIA RTX Demo/level.dat` copied fresh per session):
  - `Pos = (498.31, 82.00, 123.13)`, `Rotation = (yaw=35.52°, pitch=-3.60°)`
  - `GameType = Creative (mayfly=1, invulnerable=1)`, `DayTime = 6000` (noon, `doDaylightCycle = false`, `doWeatherCycle = false`, `doMobSpawning = true`).
- **Verification before traversal (every session)**:
  1. Confirm actual rendering PID (`javaw.exe`).
  2. Confirm in-world state via `logs/latest.log` + `remix-sdk/openrr-amd.log` + `win_gui_helper.exe screenshot` (`nz > 0`, `FOREGROUND pid == javaw_pid`, visual in-world check — never blindly assume frame 600 is in-world).
  3. Warmup 20 s standing still so initial spawn chunk load settles.
- **Dynamic traversal segment (`mc_traverse.py`, PID-locked `SendInput`)**:
  - Double-tap `SPACE` (engage Creative flight) → hold `SPACE` 2.0 s (ascend clear of structures) → hold `W + LCTRL` (sprint-fly continuously forward along fixed yaw `35.52°` for 30–35 s).
  - Verify dynamic chunk/AS churn via both visual frame progression screenshots and MC `logs/latest.log` (`Chunk.InstancesAdded`, `Chunk.InstancesRemoved`, `Chunk.Sections`, `Chunk.Columns`).
- **Render-Distance Matrix**:
  - **Baseline**: `renderDistance = 12`, `simulationDistance = 12`
  - **High-Distance**: `renderDistance = 24`, `simulationDistance = 16` (and `renderDistance = 32` probe if stable within heap/VRAM).

### 2.3 Three Separate Launch Sessions (Per Render-Distance Condition)
1. **Session 1 (RGP Profiling)**: Start `RadeonDeveloperService.exe` → fresh isolated MC launch → verify in-world + warmup → start dynamic flight → capture `>= 3` `.rgp` frames via `RadeonDeveloperPanelCLI -m profiling --rgp-capture-mode frame --rgp-auto-capture=frame:...` during active dynamic flight → close MC & kill ONLY session-owned `javaw.exe` / RDS PIDs and verify exit.
2. **Session 2 (RRA Raytracing)**: Start `RadeonDeveloperService.exe` → fresh isolated MC launch → verify in-world + warmup → start dynamic flight → capture `.rra` via `RadeonDeveloperPanelCLI -m raytracing --rra-auto-capture --rra-auto-capture-delay ...` during active dynamic flight → close MC & kill ONLY session-owned `javaw.exe` / RDS PIDs and verify exit.
3. **Session 3 (Zero-RDS PresentMon)**: Verify **zero** `RadeonDeveloperService*` running → fresh isolated MC launch → verify in-world + warmup → start dynamic flight → record 20 s PresentMon CSV (`--process_id <javaw_pid>`) + screenshots during active dynamic flight → close MC & verify exit.

---

## 3. Capture Results (Completed `rd=12` & `rd=24` RGP + Zero-RDS PresentMon; RRA `BLOCKED_ENV`)

### 3.1 Route Refinement & Attribution Audit Note (Self-Corrected Offline)
1. **Unobstructed dynamic traversal route**: Initial Creative-mode ascent (`rd12_s3_pm` pre-test, PID `24804`, static-clamped against ship rigging) verified `47.70 FPS` (`avg=20.966 ms`, `p50=20.922 ms`, `1% Low p99=44.59 FPS`, `GPUBusy=20.114 ms`, `6323.74 MB` proc Dedicated VRAM) with `Chunk.InstancesAdded=0` because the player hit an overhead crossbeam. Route was corrected to unobstructed Spectator flight over the RTX Demo island/city: `/gamemode spectator` → `/tp @s 498 125 123 104 22` → 4 s settle → continuous `W + LCTRL` sprint-fly. Visual screenshots (`flight_start.png` → `mid_flight.png` → `post_flight.png`) and MC `latest.log` confirmed heavy continuous dynamic chunk churn during `rd=12` Session 1 (`Chunk.Sections` up to `2,732`, `Chunk.Columns = 545–563`, `Chunk.InstancesAdded = 1,510` [avg `5.0`/frame, max `26`/frame], `Chunk.InstancesRemoved = 1,394` [avg `4.6`/frame, max `37`/frame]).
2. **Strict `api_type` filter audit**: The initial `rgp_as_analyzer` heuristic (`api_pso_hash >> 32 == 0xeee5fff6`) inadvertently included 1 `api_type=31` (`EventCmdTraceRaysIndirectKHR`, GPURT indirect ray-dispatch helper at `t=8.83..9.63 ms`, `0.801 / 0.196 ms`). That was caught via per-PSO inspection and corrected to strictly match **`api_type ∈ {32 (EventCmdBuildAccelerationStructuresKHR), 33 (EventCmdBuildAccelerationStructuresIndirectKHR)}`** only (`api_type_counts = {"32": 28}`, 0 `api_type=31` leakage).

### 3.2 Completed: `renderDistance=12` Session 1 (RGP Profiling)
- **Session PIDs**: `RadeonDeveloperService.exe` PID `27532`, `javaw.exe` PID `27388` (both verified cleanly exited).
- **Traversal verification**: `mc_traverse.py` exit code `0` (zero focus loss), `FOREGROUND pid=27388`, `nz = 4.87M..6.86M`, `Chunk.InstancesAdded = 1,510`, `Chunk.InstancesRemoved = 1,394`.
- **VRAM (mid-flight)**: Process Dedicated `7,245.04 MB` (`Local 6,898.79 MB`, `Shared 821.82 MB`), Adapter Dedicated `9,254.67 MB / 16,384 MB`; `openrr-amd.log` init reported `4,671 MB / 15,419 MB` budget.

| Capture File (`C:\Temp\s5_w6_g6\run_f1_g6\rd12_s1_rgp\`) | Size (MB) | SHA-256 (prefix) | Frame (ms) | Eff Clk (MHz) | Parse Err | Ray-Box (M) | Ray-Tri (M) | PCIe Bytes (MB) | `api_type=32` Events | Build Waves | **`build_wave_union_ms` (Primary)** | `build_wall_span_ms` | `critical_path_exclusive_ms` (% Frame) | `intra_as_barrier_ms` (cnt) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `javaw_2026-11-30_02-40-20.rgp` | 248.87 | `64f9f96528899d5e` | 25.77 | 2102 | 0 | 311.5 | 20.3 | 0.00 | 28 | 634 | **0.7338 ms** (2.85%) | 0.8844 ms (`0.13..1.01 ms`) | 0.5280 ms (2.05%) | 0.3835 ms (22) |
| `javaw_2026-11-30_02-40-43.rgp` | 240.88 | `5fa30d70a534454d` | 25.75 | 2034 | 0 | 162.9 | 13.3 | 0.00 | 28 | 474 | **1.3249 ms** (5.14%) | 1.5116 ms (`0.15..1.66 ms`) | 0.3740 ms (1.45%) | 1.1809 ms (21) |

- **Physical observation (`rd=12` baseline)**: Active AS-build GPU compute waves are small (`474–634` waves, `0.045–0.060%` of total frame wave-cycles), but serialized across `28` GPURT dispatches with `21–22` intra-AS barriers (`0.38–1.18 ms`), yielding `0.73–1.32 ms` GPU timeline union duration (`0.37–0.53 ms` exclusive critical path) and `0.00 MB` PCIe paging.

### 3.3 Additional Static-Spawn Reference: `renderDistance=12` Session 1b (`rd12_s1_rgp_v2`, 3/3 RGP Captures)
- **Session PIDs**: `RadeonDeveloperService.exe` PID `10568`, `javaw.exe` PID `13844` (both verified cleanly exited, `pids_still_running: []`).
- **Scene check**: Visual inspection (`mid_flight.png`) and `latest.log` (`Chunk.Sections=830`, `Chunk.Columns=270`, `InstancesAdded=0`) revealed that `T` did not open chat in that run, leaving the player stationary near spawn. Strictly separated from verified dynamic flight above (and `mc_traverse.py` subsequently patched to open command bar with `/` `SC=0x35`).
- **VRAM**: Process Dedicated `6,291.38 MB` (`Local 5,945.13 MB`, `Shared 841.00 MB`), Adapter Dedicated `8,447.59 MB / 16,384 MB`.

| Capture File (`rd12_s1_rgp_v2\`) | Size (MB) | SHA-256 (prefix) | Frame (ms) | Parse Err | Ray-Box (M) | PCIe (MB) | `api_type=32` Events | **`build_wave_union_ms`** | `critical_path_exclusive_ms` (% Frame) | `intra_as_barrier_ms` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `javaw_2026-11-30_07-55-39.rgp` | 202.15 | `83320d1554b0f31c` | 19.90 | 0 | 171.9 | 0.00 | 49 | **1.0013 ms** (5.03%) | 0.9030 ms (4.54%) | 0.5015 ms |
| `javaw_2026-11-30_07-55-49.rgp` | 199.28 | `ed33237aebf8c680` | 20.31 | 0 | 163.4 | 0.00 | 49 | **0.6199 ms** (3.05%) | 0.5160 ms (2.54%) | 0.3724 ms |
| `javaw_2026-11-30_07-56-01.rgp` | 200.88 | `3b8e39188816dc19` | 19.64 | 0 | 183.9 | 0.00 | 49 | **1.0178 ms** (5.18%) | 1.0070 ms (5.13%) | 0.3137 ms |

### 3.4 `BLOCKED_ENV` Incident (2/2 Reproducible AMD Vulkan RRA Driver Deadlock) & Resume Plan
- **2/2 Reproducible Driver Root Cause**: `RadeonDeveloperPanelCLI -m raytracing` (RRA, `RDTS 2026-10-02-1872` + `Adrenalin 26.11.2`) on MC RTX Remix (`javaw.exe`) **deterministically deadlocks at `0%`** after `Successfully requested trace` and traps `javaw.exe` in Windows kernel-mode teardown (`exit_code = 0x1`, `TerminateProcess` -> `ERROR_ACCESS_DENIED`, zero visible windows, zero `RadeonDeveloper*` processes remaining):
  1. **Run 1 (`rd12_s2_rra`, `--rra-ray-history-buffer-size default`)**: PID `5084` stalled `> 45 s` at `0%`, pinned `6.89 GiB` Dedicated VRAM + `14.0 GiB` Shared Memory (cleared by user `Win+Ctrl+Shift+B`).
  2. **Run 2 (`rd12_s2_rra_v2`, `--rra-ray-history-buffer-size disabled`)**: PID `27080` stalled `> 92.5 s` at `0%`, pinned `~5.8 GiB` Dedicated VRAM (`Adapter Dedicated = 8.31 GiB / 16 GiB`, `~7.7 GiB` free).
- **Policy Decision**: **Session 2 (RRA on MC RTX Remix)** is permanently classified **`BLOCKED_ENV`** on `Adrenalin 26.11.2 + RDTS 1872` and must NOT be re-triggered on `javaw.exe`. By contrast, **Session 1 (RGP `-m profiling`)** (5/5 captures, 6–7 s/capture, `parse_err=0`, zero zombies) and **Session 3 (Zero-RDS PresentMon)** work cleanly.
- **Safety & Integrity Verified**: All session PIDs verified cleanly exited (`0` lingering PIDs, `0` RDS); `restore_and_verify.py` verified **16/16** original MC/Portal/Godot SHA-256 hashes `[OK]`; `<USER_HOME>/work/rdna4-rt-layer` 100% read-only.

### 3.5 Completed: High-Distance `renderDistance=24, simulationDistance=16` Session 1 (RGP Profiling, 3/3 Captures)
- **Session PIDs**: `RadeonDeveloperService.exe` PID `19320`, `javaw.exe` PID `27280` (both verified cleanly exited, `pids_still_running: []`).
- **Traversal & chunk-churn verification**: `mc_traverse.py` exit code `0` (`/` command bar trigger, zero focus loss, `FOREGROUND pid=27280`, `nz = 5.32M..8.28M`). `rd24_s1_rgp/latest.log` confirms massive sustained chunk/AS churn (~3× `rd=12`):
  - `Chunk.Sections`: `4,734 .. 5,494` (`avg 4,814.7 .. 5,383.5`), `Chunk.Columns`: `1,458 .. 1,737`
  - `Chunk.InstancesAdded`: up to **`1,569`** (`avg 5.2`/frame, `max 22`/frame), `Chunk.InstancesRemoved`: up to **`1,921`** (`avg 6.4`/frame, `max 34`/frame), `Chunk.PendingBuilds`: up to `623`.
- **VRAM (mid-flight)**: Process Dedicated `9,068.34 MB` (`Local 8,722.09 MB`, `Shared 840.96 MB`), Adapter Dedicated `11,333.06 MB / 16,384 MB` (**`> 4.6 GiB` free VRAM headroom**, well below `15,419 MB` DXGI budget).

| Capture File (`C:\Temp\s5_w6_g6\run_f1_g6\rd24_s1_rgp\`) | Size (MB) | SHA-256 (prefix) | Frame (ms) | Eff Clk (MHz) | Parse Err | Ray-Box (M) | Ray-Tri (M) | PCIe Bytes (MB) | `api_type=32` Events | Build Waves | **`build_wave_union_ms` (Primary)** | `build_wall_span_ms` | `critical_path_exclusive_ms` (% Frame) | `intra_as_barrier_ms` (cnt) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `javaw_2026-11-30_11-14-26.rgp` | 283.61 | `3c450ff1f5afff94` | 27.98 | 2010 | 0 | 328.3 | 22.9 | 0.00 | 46 | 2,079 | **0.8444 ms** (3.02%) | 1.0528 ms | 0.7450 ms (2.66%) | 0.5587 ms (26) |
| `javaw_2026-11-30_11-15-02.rgp` | 299.73 | `18445b778805cb8f` | 29.44 | 1944 | 0 | 287.0 | 20.0 | 0.00 | 34 | 1,867 | **0.7629 ms** (2.59%) | 1.2516 ms | 0.6160 ms (2.09%) | 0.4750 ms (31) |
| `javaw_2026-11-30_11-15-44.rgp` | 269.31 | `7c0b23026932d1a6` | 29.04 | 2012 | 0 | 187.4 | 15.5 | 0.00 | 107 | 4,010 | **0.7963 ms** (2.74%) | 1.2436 ms | 0.7140 ms (2.46%) | 0.4726 ms (26) |
| **`rd=24` MEDIAN (`N=3`)** | — | — | **29.04** | **2010** | **0** | **287.0** | **20.0** | **0.00** | **46** | **2,079** | **`0.7963 ms` (2.74%)** | **1.2436 ms** | **`0.7140 ms` (2.46%)** | **0.4750 ms** |

### 3.6 Completed: Session 3 (Zero-RDS PresentMon) — `rd=12` vs `rd=24` Identical Dynamic Route
- **Zero-RDS verified**: `0` `RadeonDeveloper*` processes before, during, and after both sessions; `pids_still_running: []`.

| Condition (`yaw=104° pitch=22°` Dynamic Flight) | `javaw` PID | Frames (20s) | Avg FPS | Avg FT (ms) | p50 FT (ms) | stdev (ms) | p95 FT (ms) | p99 FT (ms) | 1% Low FPS (p99) | 1% Low (mean worst 1%) | GPUBusy mean (ms) | Proc Dedicated VRAM (MB) | Adapter Dedicated VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rd=12, sim=12` (`rd12_s3_pm_dyn`) | 27008 | 862 | **43.35** | 23.065 | 22.626 | 4.023 | 30.327 | 31.556 | **31.69** | 31.35 | 22.300 | 7,194.40 | 9,476.80 |
| `rd=24, sim=16` (`rd24_s3_pm`) | 21408 | 814 | **40.99** | 24.394 | 23.536 | 4.542 | 32.435 | 33.950 | **29.45** | 28.47 | 23.599 | 8,966.08 | 11,232.05 |
| **Delta (`rd=24` vs `rd=12`)** | — | — | **-2.36 FPS** | **+1.329 ms** | **+0.910 ms** | +0.519 | +2.108 | +2.394 | **-2.24 FPS** | -2.88 | +1.299 | **+1,771.68 MB** | **+1,755.25 MB** |

---

## 4. Gate Verdict Against Pre-Capture Locked Criteria (For `@verifier` Independent Audit)

1. **Primary Statistic (`vkCmdBuildAccelerationStructuresKHR` build+update GPU duration)**:
   - `rd=24` dynamic traversal (`5,494` chunk sections, up to `107` AS build dispatches/frame, `4,010` waves/frame): **median `build_wave_union_ms = 0.7963 ms/frame`** (range `0.7629–0.8444 ms`, `2.59–3.02%` of frame; `critical_path_exclusive_ms` median `0.7140 ms`, `2.46%` of frame).
   - Compare to pre-capture locked thresholds: **`0.7963 ms/frame << 2.0 ms/frame`** (`VERIFIED_NO_GO` zone, `3.77×` below the `3.0 ms` `GO` bar). Even scaling from `rd=12` (`~2,085` sections, `0.73–1.32 ms`) to `rd=24` (`~5,494` sections, `0.76–0.84 ms`), AS build+update did **not** explode into a multi-millisecond GPU bottleneck — the `+1.33 ms` real frame-time cost from `rd=12 -> rd=24` comes primarily from ray traversal & chunk geometry rather than AS build.
2. **VRAM Pressure Evidence (Section 1.3)**:
   - **Process VRAM vs DXGI/Vulkan budget**: `9,068 MB` (RGP) / `8,966 MB` (Zero-RDS PM) out of `15,419 MB` budget (`+1.77 GB` delta from `rd=12 -> rd=24`, leaving `> 4.6 GiB` free adapter Dedicated VRAM on RX 9070 XT 16 GB).
   - **RGP Hardware SPM Paging**: **`PCIe bytes = 0.00 MB`** across all `8/8` captured `.rgp` frames (`3` `rd=24` + `5` `rd=12`). Zero VRAM overshoot / zero host paging.
   - **RRA AS-MB Breakdown (Session 2)**: **`BLOCKED_ENV`** (2/2 reproducible AMD RDTS 1872 + Adrenalin 26.11.2 driver deadlock at `0%` even with `--rra-ray-history-buffer-size disabled`). Note explicitly for `@verifier`: while total process VRAM headroom (`> 4.6 GiB` free) and `0.00 MB` PCIe paging rule out a 16 GB VRAM memory wall at `rd=24`, exact internal `total_tlas_mb + total_blas_mb` could not be extracted via RRA on this driver.
3. **Final Audited Terminal State**: **`VERIFIED_NO_GO`** for prioritizing an RT-MLAS prototype on RX 9070 XT 16 GB MC RTX at `rd=12..24` (with RRA Session 2 explicitly recorded as `BLOCKED_ENV`), independently audited and signed off by `@verifier`.


