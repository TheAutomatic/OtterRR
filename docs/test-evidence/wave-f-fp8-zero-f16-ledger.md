# Wave F Step 3B — FP8 Zero-F16 Elimination Ledger (`exp/wave-f-fp8-zero-f16`)

> **Branch / Final Code Commit**: `exp/wave-f-fp8-zero-f16 @ 50c506f` (held on isolated worktree `<USER_HOME>/work/OpenRR-wt-fp8`, **NOT merged to `wave-f`**; baseline `wave-f @ ff8e11a` / frozen `build/s2-5-accepted/`).  
> **Hardware / Scope Disclaimer**: Runtime GPU verification performed on **AMD Radeon RX 9070 XT (`gfx1201`)**; **`gfx1200` is offline-build-only** (manifest & `scratch == 0` verified offline; no `gfx1200` silicon tested).  
> **Default Path Zero-Pollution Guarantee**: `Legacy=0` (`*_f`) and `New=1` (`*_f_lt`) have **0-byte unchanged SPIR-V & `.nrp` records** (`strictly_lx_only=True`, `93/93` non-target records byte-identical), verified `100.0% 0-ULP` (`max_ulp=0`) on RX 9070 XT and `diff == 0` on HDR overflow stress.  
> **Archived Scope**: **`HIST10` (`RGB10A2_UNORM` history compression) remains 100% archived and untouched.**

---

## 1. Executive Verdict & Cumulative Artifact Summary

Following the Chief Engineer Addendum v2 Stop-Loss Principle — *"How much FP16 remains is a statistic; full-frame net µs saved and exact quality cost paid are the verdict"* — Step 3B audited **100% of remaining FP16 WMMA sites** across all 16 U-Net matrix kernels and tested **14 isolated & stacked shader variants** on RX 9070 XT silicon.

### Final Locked 3-Stage Cumulative Stack (`exp/wave-f-fp8-zero-f16 @ 50c506f`)
1. **Stage 1B (`dd63fd9`)**: `dec_head_32_64_f_lx` `LT_W1_ELO_LDS=1` — bit-exact **`100% 0-ULP`** `16×16` LDS transpose for `E_LO` (`0.0000 dB`, removes `idb` live VGPRs → **`192 → 168 VGPR` / `8w → 9w/SIMD`**, `512 B` LDS, `-6` `f16` WMMA, `-5.1 µs` 4K `Fast=2`).
2. **Stage 4F (`8265b74`)**: `C=64` 3 `_lx` kernels (`enc_stage_64_64_96_f_lx`, `dec_up_64_64_96_f_lx`, `dec_dfn_64_64_f_lx`) `LT_W2_QK8=1 LDS_MIN=4864` — **`0.00%` weight quantization error** (exact E4M3 `W_q` already uploaded in `QV8`), single-rounding FP32 `QC8 → QB8` + `2 KB` packed `W2Q` LDS (with `LDS_MIN=4864` preserving optimal `6w/SIMD` to prevent L0/L1 cache thrashing), eliminating **`96` `f16` WMMA** (`-32` × 3), **`-27.3 µs` (`4/4` unanimous)** at `-0.0477 dB` cumulative Anchor #2.
3. **Stage 4E (`50c506f`)**: `C=96` 3 `_lx` kernels (`enc_stage_96_128_128_f_lx`, `dec_up_96_128_128_f_lx`, `dec_dfn_96_128_f_lx`) `FP8QV=1 LT_PV8=1 LT_W2_QK8=1` — **`0.00%` weight quantization error**, eliminating **`96` static / `384` dynamic `f16` WMMA** (`4` heads × `32` × 3 kernels) and boosting `dec_dfn_96_128_f_lx` from **`256 → 216 VGPR` / `9,728 → 4,096 B` LDS (`5w → 7w/SIMD`, `+40%` occupancy)**, adding **`-19.9 µs` (`4/4`) / `-8.84 µs` median (`-11.92 µs` mean, `6/6` quiet `3×ABBA`)** at `-0.0160 dB` marginal Anchor #2.

### Final Artifact Hashes & Verified Gates (`50c506f` vs Frozen `7a12109/s2-5-accepted`)
- **`openrr-amd.asi` SHA-256**: `9dd28dd6ffbb4c4aaf0db8eb5903e00734550029baa88d3f9ab82feaa164b95d`
- **`gfx1201` manifest SHA-256**: `32a1d10c3ea9cc963c8b08d9e48570ee983bac1ba71ab761aae16a1ed9f94ecc`
- **`gfx1200` manifest SHA-256**: `ad1e8f9d0ceb017d176c1ac20cdecfe712c67f1095f3aba0a6b2f823dc2b8b9a`
- **Quiet `3×ABBA` (`w64/f240, drs=0`, 18/18 unanimous wins)**:
  - **4K Quality `Fast=2` Cumulative (`50c506f` vs `s2-5-accepted`)**: `9,905.74 → 9,839.84 µs`, **`-69.38 µs` median (`-0.700%`), `-67.97 ± 10.25 µs` mean (`6/6`, `max_dev=0.070%/0.136%`)**
  - **1080p Quality `Fast=2` Cumulative (`50c506f` vs `s2-5-accepted`)**: `2,569.30 → 2,559.06 µs`, **`-10.66 µs` median (`-0.415%`), `-10.70 ± 3.08 µs` mean (`6/6`, `max_dev=0.178%/0.198%`)**
  - **4K Quality `Fast=2` Marginal (`50c506f` vs `8265b74`)**: `9,862.82 → 9,856.08 µs`, **`-8.84 µs` median (`-0.090%`), `-11.92 ± 11.96 µs` mean (`6/6`, `max_dev=0.134%/0.229%`)**
- **Track B Hard Gates (ALL PASS)**:
  - **Gate 1 (Static/Isolation/Units/VRAM)**: `106/106` `spirv-val`, `0` `shaders-gfx11` FP8 leaks, `0` scratch (`gfx1201`/`gfx1200`), `0` occ regressions, `48/48` policy tests, `deps_unchanged=True`, `Legacy=0` & `New=1` `100% 0-ULP` (`max_ulp=0`), `test_asi_units` Probe+Full PASS, byte-level VRAM **`+0 B` steady / `+0 B` DRS** (`New=1`: `829,456,848 B`, `Fast=2`: `834,295,504 B`).
  - **Gate 2 (Expanded HDR Overflow Stress)**: Default `Legacy=0` (`m=0`) + `New=1` (`m=1`) 5/5 cases **`diff == 0` (`100% 0-ULP`)**; Experimental `Fast=2` (`m=2`) 3-frame readback (`first`/`peak`/`recovery`) across `pat=0,1,2 1080p` + `pat=0 4K` **`0` non-finite on all 12/12 frames**, recovery `Reinhard = 58.16–60.89 dB >= 35.0 dB` and `p99_rel = 1.95%–2.60% <= 5%`, all 7 modified `_lx` kernel hashes hit on ACO.
  - **Gate 3 (Full 48-Case Anchor #2 47f GT)**: **`48.3746 dB`** (`mean Δ = -0.0637 dB >= -0.15 dB`, `worst Δ = -0.2338 dB >= -0.40 dB`, marginal vs `8265b74` `-0.0160 dB` mean / `-0.1090 dB` worst, `47/47` unique GT frames, `76/76 + 44/44` input hashes, `0` non-finite, `4,800` ACO hits, `0` LLPC, `0` scratch).
  - **Gate 4 (32-Frame Streaming Flicker)**: **4/4 PASS** (`mc_rms = 0.9996–1.0002× <= 1.15×`, `disocc_p99 = 0.9986–1.0179× <= 1.20×`, `hdr_p99 = 0.9956–1.0016× <= 1.20×`, `2f/4f <= 1.0003×` or `<= 1e-4` floor, `0 B` leftover pixel dumps).

---

## 2. Mode, `FLOW`, and Frame-Type Accounting

| Execution Mode | Dispatch Path | `FLOW` | Deep-Reuse (`mode=2, DL=4`) | Modified Records in `50c506f` | `f16` WMMA Impact |
|---|---|---|---|---|---|
| **`Legacy=0`** (`*_f`) | Full-compute every frame | `FLOW=0` | Off | **0 / 40** (`100%` byte-identical) | Unchanged (`0-ULP` verified) |
| **`New=1`** (`*_f_lt`) | Full-compute every frame | `FLOW=0` | Off | **0 / 40** (`100%` byte-identical) | Unchanged (`1,354` static / `499.43 Mcyc` 4K dyn; `0-ULP` verified) |
| **`Fast=2` Guard Frames** (`frame 0..3`, `reset`) | Full-compute sequential | `FLOW=0` | Guard (`deep_since < 4`, sequential) | **7 `_lx` kernels** (`dec_head` + 3×`C=64` + 3×`C=96`) | **`-198` static `f16` WMMA** (`1,330 → 1,132`, `-14.9%`); **`-486` dynamic wave-scaled `f16` WMMA** per block (`C=32`: `-6`, `C=64`: `-96`, `C=96`: `-384`) |
| **`Fast=2` Steady Frames** (`frame >= 4`) | Pipelined deep-reuse (`C=160` overlaps `dec3/dec2`, still 100% dispatched!) | `FLOW=0` | Active (`mode=2, DL=4`) | Same **7 `_lx` kernels** (all run on **100% of frames**!) | Identical **`-198` static** / **`-57.42 Mcyc` (`-12.0%`) 4K dynamic `f16` WMMA cycles eliminated** (`477.21 → 419.79 Mcyc`) |
| **`FLOW=1` (`*_fl_lt`)** | Non-default opt-in (`ONR_RR_FLOW=1`) | `FLOW=1` | N/A | **0** (`*_fl_lt` 100% untouched, `scratch == 0`) | Untouched; `enc_stage_96_128_128_fl_lt` (128T) itemized separately in §3.2 |

---

## 3. Complete Per-Kernel & Per-Site FP16 WMMA Elimination Ledger

Every FP16 WMMA site across all 16 matrix kernels (`Fast=2` `FLOW=0` active kernels + `FLOW=1` `enc_stage_96` 128T) is closed below as **`CLEARED`**, **`RETAINED_WITH_EVIDENCE`**, or **`UNTESTED`**.

### 3.1 Master Kernel Ledger (`Fast=2` Active `FLOW=0` Matrix Kernels, `50c506f` vs Frozen `s2-5-accepted`)

| Level | Kernel (`Fast=2` active stem) | Baseline `spv_hash` (`code[0:8]`) | `50c506f` `spv_hash` (`code[0:8]`) | VGPR / LDS / Occ (`base → 50c506f`) | `f16` WMMA (`base → 50c506f`) | `fp8` WMMA (`base → 50c506f`) | `cvt_pk_fp8` / `sreg` / `mx` | Site-by-Site Status |
|---|---|---|---|---|---:|---:|---|---|
| **C=32** | **`dec_head_32_64_f_lx`** | `eb1b3435034d4c26` (`07937135`) | **`a354546f45d5566d`** (`47be69bf`) | `192/0/8w` → **`168/512/9w`** | `108 → 102` (`-6`) | `16 → 16` | `48 / 1 / 12` | `E_LO` (`6`): **`CLEARED`** (`0-ULP` LDS transpose, `9w/SIMD`); `VO+PV` (`72`): **`RETAINED_WITH_EVIDENCE`** (`-0.8855 dB` FAIL, `+25.8 µs`); `Q+QK` (`30`): **`RETAINED_WITH_EVIDENCE`** (`-0.1802 dB` FAIL, `0 µs`); Full zero-F16 (`108`): **`RETAINED_WITH_EVIDENCE`** (`-1.0371 dB` FAIL, `+2.9 µs` vs `s1b_elo`) |
| **C=32** | `dec_up_32_64_64_f_lx` | `cb82631bead34b42` (`30d6fd3d`) | `cb82631bead34b42` *(unchanged)* | `192/4096/8w` | `132 → 132` | `48 → 48` | `80 / 1 / 0` | `E_LO` (`10`): **`RETAINED_WITH_EVIDENCE`** (no occ gain at `4096 B` LDS; `s4g_w1_elo_all` `+14.1 µs` noise); `VO+PV+Q+QK` (`122`): **`RETAINED_WITH_EVIDENCE`** (`s3a_decup32_zero` `-0.7703 dB` / `-2.4428 dB` worst FAIL, only `-6.4 µs` ceiling for all 132 f16w!) |
| **C=32** | `enc0_stage_32_64_f_lx` (+ `_f_w_lx`) | `2b798eab2084fc1a` (`a83e2c56`) | `2b798eab2084fc1a` *(unchanged)* | `192/0/8w` | `116 → 116` | `96 → 96` | `144 / 1 / 0` | `E_LO` (`6`): **`RETAINED_WITH_EVIDENCE`** (`peak_v=184`, stays `192 VGPR / 8w`, `s4g` neutral); `VO+PV+Q+QK` (`102`): **`RETAINED_WITH_EVIDENCE`** (`s3b_enc0_zero` `-0.5215 dB` / `-1.4570 dB` worst FAIL, only `-5.7 µs` ceiling!); `DFN` (`8`): **`RETAINED_WITH_EVIDENCE`** (3-row RGB gain head, negligible dynamic weight) |
| **C=64** | **`enc_stage_64_64_96_f_lx`** | `1881d1fbe81a7e89` (`a88ae4a9`) | **`6a6f36de0f6b856d`** (`9b2067ab`) | `240/9728/6w` → `240/9728/6w` (`LDS_MIN=4864`) | `72 → 40` (**`-32`**) | `272 → 304` (`+32`) | `280 / 1 / 0` | `QK` (`32`): **`CLEARED`** (`LT_W2_QK8=1 LDS_MIN=4864`, part of `-27.3 µs 4/4` win); `W_out` (`32`): **`RETAINED_WITH_EVIDENCE`** (`s4a_c64_wout8` `+7.7 µs` slower due to non-tiled stride + `f16↔f32` accum loop & `-0.0669 dB`); `DFN` (`8`): **`RETAINED_WITH_EVIDENCE`** (3-row RGB gain head) |
| **C=64** | **`dec_up_64_64_96_f_lx`** | `d8f0a023bef08b70` (`908ea3ab`) | **`10b3536abadbeb27`** (`72db038e`) | `240/9728/6w` → `240/9728/6w` (`LDS_MIN=4864`) | `64 → 32` (**`-32`**) | `208 → 240` (`+32`) | `256 / 1 / 0` | `QK` (`32`): **`CLEARED`** (`LT_W2_QK8=1 LDS_MIN=4864`, part of `-27.3 µs 4/4` win; note `7w/8w` without `LDS_MIN=4864` regressed `+15.7 µs` via cache thrash); `W_out` (`32`): **`RETAINED_WITH_EVIDENCE`** (`s4a` `+7.7 µs` slower) |
| **C=64** | **`dec_dfn_64_64_f_lx`** | `fdaba403a8851cf9` (`08a72b45`) | **`86a22aed91ddfeef`** (`4871071e`) | `240/9728/6w` → `240/9728/6w` (`LDS_MIN=4864`) | `72 → 40` (**`-32`**) | `160 → 192` (`+32`) | `224 / 1 / 0` | `QK` (`32`): **`CLEARED`** (`LT_W2_QK8=1 LDS_MIN=4864`, part of `-27.3 µs 4/4` win); `W_out` (`32`): **`RETAINED_WITH_EVIDENCE`** (`s4a` `+7.7 µs` slower); `DFN` (`8`): **`RETAINED_WITH_EVIDENCE`** (4-row RGB blend head) |
| **C=96** | **`enc_stage_96_128_128_f_lx`** *(64T)* | `c05eec2b4f66a9c1` (`122456ca`) | **`c89e07dd03e35454`** (`9e2db074`) | `256/12288/5w` → `256/12288/5w` | `68 → 36` (**`-32` st / `-128` dyn**) | `192 → 224` (`+32`) | `200 / 1 / 0` | `PV` (`16` st / `64` dyn) + `QK` (`16` st / `64` dyn): **`CLEARED`** (`FP8QV+LT_PV8+LT_W2_QK8`, part of `-19.9 µs 4/4` / `-8.84 µs 6/6` win); `W_out` (`24` st / `96` dyn): **`RETAINED_WITH_EVIDENCE`** (`s4c0` `+31.4 µs` slower due to 4-head `f16↔f32` accum loop); `DFN` (`12`): **`RETAINED_WITH_EVIDENCE`** |
| **C=96** | **`dec_up_96_128_128_f_lx`** | `4b94b32e11cfb263` (`7f484e0f`) | **`9e4aecbef1f5408b`** (`aa493dc5`) | `256/12288/5w` → `256/12288/5w` | `56 → 24` (**`-32` st / `-128` dyn**) | `192 → 224` (`+32`) | `224 / 1 / 0` | `PV` (`16` st / `64` dyn) + `QK` (`16` st / `64` dyn): **`CLEARED`** (`LT_PV8+LT_W2_QK8`, part of `-19.9 µs 4/4` / `-8.84 µs 6/6` win); `W_out` (`24` st / `96` dyn): **`RETAINED_WITH_EVIDENCE`** (`s4c0` `+31.4 µs` slower) |
| **C=96** | **`dec_dfn_96_128_f_lx`** | `661243695e6211e7` (`4925c018`) | **`a311be993ab4f64c`** (`a66e7377`) | `256/9728/5w` → **`216/4096/7w`** (`+40%` occ!) | `68 → 36` (**`-32` st / `-128` dyn**) | `96 → 128` (`+32`) | `176 / 1 / 0` | `PV` (`16` st / `64` dyn) + `QK` (`16` st / `64` dyn): **`CLEARED`** (`FP8QV+LT_PV8+LT_W2_QK8`, **`5w → 7w/SIMD`!**); `W_out` (`24` st / `96` dyn): **`RETAINED_WITH_EVIDENCE`** (`s4c0` `+31.4 µs` slower); `DFN` (`12`): **`RETAINED_WITH_EVIDENCE`** |
| **C=128** | `enc_stage_128_128_160_f_lt` | `0e65acae301ab518` (`05a0efda`) | *(unchanged)* | `256/29696/4w` | `136` | `192` | `96 / 1 / 11` | **`RETAINED_WITH_EVIDENCE`** (4K dynamic `f16` share only `1.6%` / `10.6–13.9 µs` 0-overhead ceiling; LDS-bound at `29,696 B` `4w/SIMD`; `W4` transposed body already uses `FP8QV=1`, `W_out` `f16↔f32` loop proven net-negative on W2) |
| **C=128** | `dec_up_128_128_160_f_lt` | `c7df11263f74f650` (`16689f99`) | *(unchanged)* | `240/21504/6w` | `128` | `170` | `104 / 1 / 4` | **`RETAINED_WITH_EVIDENCE`** (4K dynamic `f16` share `1.5%` / `9.9–13.1 µs` 0-overhead ceiling; overlaps `enc4` in `Fast=2` `mode=2`; `FP8QV=1` already active) |
| **C=128** | `dec_dfn_128_128_f_lt` | `5e7e3224b3b4ac5e` (`b122119f`) | *(unchanged)* | `192/9728/8w` | `136` | `160` | `72 / 1 / 3` | **`RETAINED_WITH_EVIDENCE`** (historical Wave D `NO-GO` for `dec_dfn_128 PV8` preserved per §4.2 reopen discipline; 4K dynamic `f16` share `1.6%`, overlaps `enc5` in `Fast=2` `mode=2`) |
| **C=160** | `enc_stage_160_256_160_f_lt` (**`SPLIT2`**) | `ff1f6a432c4ed763` (`0b103ec7`) | *(unchanged)* | `192/30208/8w` | `76` | `40` | `100 / 1 / 0` | **`RETAINED_WITH_EVIDENCE`** (`0.48%` 4K dyn `f16`, `3.1–4.1 µs` 0-overhead ceiling; `SPLIT2` overlaps `dec3_0` in `Fast=2` `mode=2`; historical `C=160 PV8` `NO-GO` preserved) |
| **C=160** | `enc_stage_160_256_0_f_lt` (**`SPLIT2`**) | `f9e0a21cd52702e9` (`c7b1db7a`) | *(unchanged)* | `192/30208/8w` | `36` | `40` | `84 / 1 / 0` | **`RETAINED_WITH_EVIDENCE`** (`0.06%` 4K dyn `f16`, `0.4–0.5 µs` 0-overhead ceiling; overlaps `dec3_1`) |
| **C=160** | `dec_up_160_256_160_f_lt` (**`SPLIT2`**) | `ed22c6a8e6038e84` (`d98dd043`) | *(unchanged)* | `192/30208/8w` | `26` | `100` | `124 / 1 / 0` | **`RETAINED_WITH_EVIDENCE`** (`0.16%` 4K dyn `f16`, `1.1–1.4 µs` 0-overhead ceiling; `FP8QV=1` already on; overlaps `dec2_0`) |
| **C=160** | `dec_dfn_160_256_f_lt` (**`SPLIT2`**) | `e730ebca79ff850c` (`e9433f91`) | *(unchanged)* | `192/30208/8w` | `36` | `40` | `84 / 1 / 0` | **`RETAINED_WITH_EVIDENCE`** (`0.23%` 4K dyn `f16`, `1.5–1.9 µs` 0-overhead ceiling; overlaps `dec2_1`) |

### 3.2 `enc_stage_96_128_128` 64T vs 128T & `C=160 SPLIT2` Dedicated Accounting

| Special Variant | Mode / `FLOW` | `spv_hash` (`code[0:8]`) | WG / 4K Waves | VGPR / LDS / Occ | `f16` WMMA | Status |
|---|---|---|---|---|---:|---|
| **`enc_stage_96_128_128_f_lx`** (`64T`, `W2=1`) | `Fast=2`, `FLOW=0` (active) | `c89e07dd03e35454` (`9e2db074`) | `64` / `7,326` | `256` / `12,288` / `5w` | **`68 → 36`** (`-128` dyn) | **`CLEARED`** (`PV8+QK8`); `W_out` & `DFN` **`RETAINED_WITH_EVIDENCE`** |
| `enc_stage_96_128_128_f_lt` (`64T`, `W2=1`) | `New=1`, `FLOW=0` | `c05eec2b4f66a9c1` (`122456ca`) | `64` / `7,326` | `256` / `12,288` / `5w` | `68` | **`RETAINED_WITH_EVIDENCE`** (`New=1` `0-ULP` iron rule — 0-byte untouched) |
| `enc_stage_96_128_128_fl_lt` (`128T`, `W2=0`) | `FLOW=1` (opt-in only) | `26b61dc805aa573c` (`52a3eb38`) | `128` / `14,652` | `256` / `25,600` / `5w` | `118` | **`RETAINED_WITH_EVIDENCE`** (non-default `FLOW=1` path; 0-byte untouched, `scratch == 0`) |
| `C=160 SPLIT2` (4 kernels combined) | `Fast=2` `mode=2` & `New=1` | `ff1f..`/`f9e0..`/`ed22..`/`e730..` | `256` / `6,452` | `192` / `30,208` / `8w` | `174` (`0.93%` dyn) | **`RETAINED_WITH_EVIDENCE`** (`6.1–7.9 µs` total 0-overhead ceiling across all 4 kernels, hidden under `mode=2` overlap; historical `NO-GO` respected) |

---

## 4. Complete Scientific Attribution: Why `C=32` FP8 Failed While `C=64`/`C=96` `QK8`(+`PV8`) Won

1. **Algebraic Fusion vs Exact E4M3 Weights**:
   - In `C=32` (`W1`), `LT_Q16` and `LT_VO` fuse two weight matrices (`W_out @ W_v` → `vo_values`, rotated `W_q` → `lr_keys`), introducing **`2.43%–2.92%` direct E4M3FN weight quantization error** (measured on real `nvngx_dlssd.dll 310.9.1.0`). That weight error causes **hard Anchor #2 failures** on ALL 3 `C=32` kernels (`dec_head`: `-0.8855 / -1.0371 dB`, `dec_up_32`: `-0.7703 dB`, `enc0_32`: `-0.5215 dB`), while real hardware speedup of eliminating all 102–132 `f16` WMMA is only **`~0 to -6 µs` per kernel** (because `C=32` is VMEM/`loadcnt`/occupancy-latency bound, NOT WMMA-issue bound!).
   - By contrast, **`dec_head` `LT_W1_ELO_LDS=1`** is **100% `0-ULP`**, drops `192 → 168 VGPR` (`8w → 9w/SIMD`), and delivers `-5.1 µs` with `0.0000 dB` cost.
2. **Exact `0.00%` Weight Error in `C=64` & `C=96` + Two Crucial Hardware Lessons**:
   - In `W2` (`C=64`, `C=96`), `W_q`, `W_v`, and `W_out` are **already exact E4M3 weights (`0.00%` weight quantization error)** in `QV8`/`UT8` (`+0 B` VRAM).
   - **Lesson A (`LT_W2_WOUT8` Regression)**: Replacing `O @ W_out` with FP8 regressed GPU time by **`+7.7 to +31.4 µs`** AND accounted for ~80% of quality drop (`-0.067 dB`) because `W2_WOUT8` breaks `WT_OUT` `16×16` contiguous weight tiling and forces a per-head `f16↔f32` accumulation conversion loop (`384` scalar ops).
   - **Lesson B (`C=64` Occupancy Cliff)**: Dropping `C=64` from `6w` (`9,728 B` LDS) to `7w/8w` (`8,192/4,096 B` LDS) regressed speed via L0/L1 cache thrashing (confirming `onr_block.glsl:374`). Restoring `LDS_MIN=4864` (`6w/SIMD`) turned `C=64 LT_W2_QK8=1` into a **`4/4` unanimous `-27.3 µs` win** at only `-0.0477 dB`!
   - **Lesson C (`C=96` `PV8+QK8` Occupancy + WMMA Win)**: On `C=96` (without `WOUT8`), `FP8QV=1 LT_PV8=1 LT_W2_QK8=1` eliminates `384` dynamic `f16` WMMA AND boosts `dec_dfn_96` from `5w → 7w/SIMD` (`256 → 216 VGPR`, `4096 B` LDS), winning **`4/4` (`-19.9 µs`) / `6/6` quiet `3×ABBA` (`-8.84 µs` med / `-11.92 µs` mean)** at only `-0.0160 dB` marginal quality cost!
