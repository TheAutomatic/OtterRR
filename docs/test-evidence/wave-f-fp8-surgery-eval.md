# Wave F FP8 Surgery & Lossless Integration — Comprehensive Evaluation Report

> **Date**: 2026-11-29  
> **Hardware / Scope Disclaimer**: All runtime GPU benchmarks, `0-ULP` parity checks, 47-frame Anchor #2 evaluations, 32-frame flicker suites, and 3-frame HDR overflow tests were executed on **AMD Radeon RX 9070 XT (`gfx1201`)** under serialized lock `/tmp/openrr-gpu.lock`. **`gfx1200` is offline-build-only** (all `manifest.json`, `test_pal_binary`, `scratch_bytes == 0`, and PAL ELF splice checks verified offline; no `gfx1200` silicon was tested).  
> **Frozen & Landed Baselines**:  
> - Pre-Wave-F lossless baseline: `build/s2-5-accepted/` (`7a12109`, untouched & frozen)  
> - Wave-F R7b baseline: `4023df2`  
> - Stage 0.1 lossless baseline: `a8b4544` (merged into `wave-f`)  
> - Final lossless `wave-f` HEAD: **`wave-f @ 649963b`** (`Stage 0.1 a8b4544 + Probe #2 649963b`; `build/s3-accepted/` atomically refreshed & SHA-256 verified)  
> - Locked FP8 surgery branch: **`exp/wave-f-fp8-surgery @ 0b47c8a`** (each winning stage as an independent commit; rejected Stage 1-v2 `67c54c9` excluded)  
> **Zero-Residual & Hygiene Guarantee**: Every silicon run enforced delete-before-run freshness, non-empty sanity hash/mean verification, zero `LLPC` fallbacks, zero `scratch`, and **`0` residual `.bin` / `.rgba16f` pixel dumps across all `<EVAL_ROOT>/s4-*` run-ids**. **`HIST10` remains 100% archived and untouched.**

---

## 1. Executive Verdict & Tiered Acceptance Table

Guided by `docs/local-plans/openrr-fp8-advice.md §1–§7`, this campaign executed a strictly staged, evidence-gated program across **lossless Wave64 / `W1 E_LO` integration** (`wave-f`) and **targeted FP8 surgery** (`exp/wave-f-fp8-surgery`, isolated from `wave-f`):

1. **Lossless Main Line (`wave-f`) — ACCEPTED**:
   - **Stage 0.1 (`a8b4544`)**: Wave64 on all 4 `post` kernels + `LT_W1_ELO_LDS=1` on `dec_head_32_64_f_{lt,lx}` passed **100% `0-ULP`** (core + `1-bit` flip + 6 holdouts + 4 DRS/tail + `ovfl 7/7` + `+0 B` VRAM), winning **`-146.00 µs` (`4K New=1`, `6/6`)** and **`-68.58 µs` (`4K Fast=2`, `6/6`)** vs `4023df2` (**`-241.60 µs` / `-210.24 µs`** cumulative vs frozen `7a12109`), and was fast-forward merged into `wave-f @ a8b4544`.
   - **Idle-Window Probe #1 (`exp/wave-f-enc0-attr-wave64 @ a6023fe`)**: **CLOSED / HOLD** — `0-ULP` PASS, but `-17.50 µs` (`4/6`) on 4K `Fast=2` sat within noise (`CI95` crosses 0; §7 predicted `+13.1%` VALU from losing `309` VOPDs).
   - **Idle-Window Probe #2 (`649963b`, MERGED INTO `wave-f`)**: **100% PASS `0-ULP` LOSSLESS WIN (`23/24` wins)** — `LT_W1_ELO_LDS=1` on `dec_up_32_64_64` (`+0 B` LDS reuse) + `enc0_stage_32_64` (`512 B` LDS) delivered **`-31.88 µs` (`4K Fast=2`, `6/6`)** and **`-23.85 µs` (`4K New=1`, `5/6`)** vs `a8b4544` with **`6/6` core+DRS/tail `0-ULP`**, **`1-bit` flip negative self-test PASS**, **`6/6` holdouts `0-ULP` PASS**, **`wave_e_ovfl_stress` `7/7` PASS**, `test_asi_units` PASS, and **`+0 B` VRAM**; fast-forward merged into **`wave-f @ 649963b`** and `build/s3-accepted/` atomically refreshed.

2. **FP8 Surgery Line (`exp/wave-f-fp8-surgery @ 0b47c8a`, locked winner) — BOTH `exp-new1` AND `exp-fast2` PASS ALL TIERED GATES**:
   - **Stage 0.2 (`3b5c716`)**: Cleanly ported `8265b74` (`C=64 QK8 + LDS_MIN=4864`) & `50c506f` (`C=96 PV8+QK8`) onto `a8b4544` with zero dead `#ifdef`s and fixed missing `kNativeOnly` entries in `gpu/src/rr_radv_spirv.hpp` (`+0.005 dB` over historical `50c506f`). **BOTH `Fast=2` AND `New=1` passed all tiered gates independently.**
   - **Stage 1 (`fa2c008`)**: 5-cell minimal ablation proved BOTH orthogonal `W_out` fixes — `engine.cpp` head-major `16×16` `UT8_OUT` pre-layout (`+268,288 B = +0.2559 MiB` static, `+0 B` dynamic, `6/6` `0-ULP` parity) AND cross-head full FP32 accumulation — stack additively: **`-109.39 µs` (`6/6`, sub-10ms 4K `New=1`)** and **`-95.26 µs` (`6/6`, 4K `Fast=2`)** marginal over Stage 0.2. Combined `C=64+96` `W_out` **PASSED `exp-fast2`** (`48.3262 dB`, `-0.1121 / -0.2781 dB`) and correctly tripped `exp-new1`'s tighter budget (`-0.0884 / -0.2701 dB`).
   - **Stage 1.5 (`0b47c8a`, LOCKED FP8 WINNER)**: Generalized Cell 4 (`UT8_OUT` + cross-head FP32 + `Q`-then-`V` split) to **`C=128` (`W4/TR`)** at **`+0 B` extra VRAM** and **`0` VGPR/occupancy regression (`256/240/192V`, `4/6/8w`)** with `3/3` `0-ULP` layout parity, while keeping `New=1` (`_lt`) at Stage 0.2 + `C=128` Cell 4 and `Fast=2` (`_lx` + `_lt`) at Stage 0.2 + `C=64+96+128` Cell 4:
     - **`exp-fast2`**: **ALL PASS** — **`9,496.60 µs` (`-176.88 µs` med / `-181.04 µs` mean, `6/6` vs `a8b4544`)** and **`-370.78 µs` (`-3.75%`, `6/6` direct cumulative vs frozen `7a12109`, `9,873.80 → 9,503.82 µs`)**, Anchor #2 **`48.3288 dB`** (`mean Δ = -0.1094 >= -0.15`, `worst = -0.2517 >= -0.40`), 32f flicker 4/4 PASS, 3f HDR 4/4 PASS.
     - **`exp-new1`**: **ALL PASS** — **`10,015.15 µs` (`-63.35 µs` med / `-64.29 µs` mean, `6/6` vs `a8b4544`)** and **`-317.90 µs` (`-3.08%`, `6/6` direct cumulative vs frozen `7a12109`, `10,336.40 → 10,021.75 µs`)**, Anchor #2 **`49.1638 dB`** (`mean Δ = -0.0339 >= -0.05`, `worst = -0.1324 >= -0.15`), 32f flicker 4/4 PASS, 3f HDR 4/4 PASS.
   - **Stage 1-v2 (`67c54c9`)**: **REJECTED ON SILICON (KEEP `0b47c8a`)** — offline writing-tax sweep confirmed zero hidden taxes across all 9 gated kernels, while `dec_dfn_96_128_f_lx` `V-before-Q` (`256V/5w -> 240V/6w`) regressed 4K `Fast=2` by `+17.68 µs (0/6)` on silicon and `C=128` `PV` direct `f32 -> e4m3` (`-64 v_cvt`) was flat (`~0 µs`).
   - **Stage 2 (`C=32` `W1` B1-v1 / B1-v2 / B2)**: **SCIENTIFICALLY CLOSED `NO-GO`** — `B1` (`O^T = W_fused × (X^T × P^T)`) fixed old-order quality by `+11.67 dB` (`49.1962 dB` on `New=1`, virtually lossless), and `B1-v2` (`d6e65e2`) eliminated all 4 writing taxes (`PredCyc -61.2 / -11.2`, recovering `~15–16 µs` on 4K), yet remained `+11.30 µs (0/6)` (`New=1`) / `+1.74 µs (2/6)` (`Fast=2`) slower than Stage 0.1 lossless `dec_head` (`B2` failed both quality and speed). Stage 0.1 + Probe #2 lossless FP16 `LT_W1_ELO_LDS=1` is confirmed as the silicon optimum for `C=32`.

### 1.1 Tiered Acceptance Summary

| Tier / Track | Candidate / Commit | Target Budget (vs Frozen C0) | Measured Anchor #2 (47f vs RTX 5090) | Flicker (32f) / HDR (3f) | VRAM Δ (Static / Dyn) | 4K `3×ABBA` vs `a8b4544` | 4K `3×ABBA` vs `7a12109` | Verdict |
|---|---|---|---|---|---|---|---|---|
| **`Legacy=0` (`*_f`)** | `wave-f @ a8b4544` (+ `0b47c8a` / `649963b`) | `100% 0-ULP` (0-byte untouched) | `100% 0-ULP` (`max_ulp=0`) | N/A (`0-ULP`) | `+0 B / +0 B` | `0-ULP` untouched | `0-ULP` untouched | **PASS (Zero Pollution)** |
| **Lossless `wave-f` (S0.1)** | `wave-f @ a8b4544` (`build/s3-accepted/`) | `100% 0-ULP` (`m0/m1/m2` + DRS/tail + `ovfl 7/7`) | `100% 0-ULP` (all 13 sequences) | `ovfl 7/7` `diff=0` | `+0 B / +0 B` | — (baseline) | **`-241.60 µs` (`m1`) / `-210.24 µs` (`m2`)** | **MERGED (`wave-f`)** |
| **Lossless `wave-f` (+Probe #2)** | **`wave-f @ 649963b`** (`build/s3-accepted/` refreshed) | `100% 0-ULP` (`m0/m1/m2` + DRS/tail + `1-bit` + 6 holdouts + `ovfl 7/7`) | **`100% 0-ULP`** (`6/6` core+DRS/tail + `1-bit` + `6/6` holdouts PASS) | **`ovfl 7/7` PASS** (`diff=0`) | **`+0 B / +0 B`** | **`-23.85 µs` (`m1`, 5/6) / `-31.88 µs` (`m2`, 6/6)** | `~-265 / -242 µs` (S0.1+P2 sum) | **MERGED (`wave-f @ 649963b`)** |
| **`exp-new1` (`New=1`, `_lt`)** | **`exp/wave-f-fp8-surgery @ 0b47c8a`** | `>= 49.1476 dB` (`mean >= -0.05`, `worst >= -0.15`) | **`49.1638 dB`** (`-0.0339 / -0.1324 dB`) | **4/4 PASS / 4/4 PASS** (`min 61.22 dB`, `p99 2.29%`) | **`+268,288 B (+0.2559 MiB) / +0 B`** | **`-63.35 µs` (`6/6`)** (`10,015.15 µs`) | **`-317.90 µs` (`-3.08%`, `6/6`)** (`10,021.75 µs`) | **PASS (`exp-new1`)** |
| **`exp-fast2` (`Fast=2`, `_lx`+`_lt`)** | **`exp/wave-f-fp8-surgery @ 0b47c8a`** | `>= 48.2882 dB` (`mean >= -0.15`, `worst >= -0.40`) | **`48.3288 dB`** (`-0.1094 / -0.2517 dB`) | **4/4 PASS / 4/4 PASS** (`min 63.73 dB`, `p99 1.63%`) | **`+268,288 B (+0.2559 MiB) / +0 B`** | **`-176.88 µs` (`6/6`)** (**`9,496.60 µs`**) | **`-370.78 µs` (`-3.75%`, `6/6`)** (**`9,503.82 µs`**) | **PASS (`exp-fast2`, LOCKED WINNER)** |
| **`Turbo` (if needed)** | Not required (`B2` rejected; `Fast=2` won `-176.88 µs` within `-0.11 dB`) | `>= 47.9382 dB` (`-0.50 / -1.00`), `>= 80 µs`, Window B blind | `B2` cleared numeric (`-0.2025 / -0.6657`) but **regressed `+34.55 µs`** | PASS | `+6,912 B` (`B2`) | `+34.55 µs` (`1/6`, FAIL) | — | **NOT PURSUED (`B2` NO-GO)** |

### 1.2 Exact Artifact SHA-256 Registry

| Milestone / Candidate | Branch & Commit | `openrr-amd.asi` SHA-256 | `gfx1201` `manifest.json` SHA-256 | `gfx1200` `manifest.json` SHA-256 (`offline-only`) | Status |
|---|---|---|---|---|---|
| **Frozen Baseline (`build/s2-5-accepted/`)** | `7a12109` (frozen) | `c001c6cb90a0974b6bb96139d39dcd185df0ab33c4809f5e88a015947f8bf529` | `873c2c0e8963bff78db5913f93a4e90ecd59730e1fa2fca97a1169e7cde779a8` | `ab51da3e16d640e91179f9359d8c197dfaaccbbf29590340a3610c36ef7a969f` | **FROZEN BASELINE** |
| **Stage 0.1 (`cand-stage01-lx-lt`)** | `wave-f @ a8b4544` | `1851ac99ca1fac4eac11d00f309ca72edad3141990734dfee393912d9729fde8` | `39a71a2496f6afb95ea82a054215826b1b829f69e7912cd0eb0ef9025306925f` | `7f965523a406762045bb962128f5631c74c1f3a8732ea5a890d866cc2bac7a07` | **MERGED (`wave-f`)** |
| **Probe #1 (`cand-enc0-attr-w64`)** | `exp/wave-f-enc0-attr-wave64 @ a6023fe` | `2b318884bda3fd95daf1158b28447974f563e840340c95aa91411d5eadd0d407` | `b73c877d763833efc8e5e766324a8ddef6aa384812564381dba1ffe34f6feb6b` | `c25053eff17649c574ebece894baf6959b0360286259a993f153191f5f1f2d03` | **CLOSED / HOLD** |
| **Probe #2 (`cand-w1-elo-all` / `build/s3-accepted/`)** | **`wave-f @ 649963b`** | **`5be361a28d1b7b47118825f6ed40e71312ce32996c7b2bf965dd47bc4f2d0b47`** | **`9fcc02daf5ccd04e31b2bcf3ee58c76627d640a6d48796d8cc61dfbeb058661b`** | **`00a226139a93df9cbf80b2bd24cd1a2edb615b50bbb54e51a4b97783e5c8412e`** | **MERGED (`wave-f` HEAD & `s3-accepted`)** |
| **Stage 0.2a (`cand-stage02-fast2`)** | `exp/wave-f-fp8-surgery @ 58c5812` | `e1c8287d4334cc660439ef3f0528dc8d21ed6791fb656534071b1621005d451f` | `9fc78455910d975475476ec634b8990b18c4978ae6f193d811e5bfbf4a663188` | `cffe691299906686703bf484c482f656770431f6429b41995d827d2855b6a0b8` | **PASS (`exp-fast2`)** |
| **Stage 0.2b (`cand-stage02-new1-fast2`)** | `exp/wave-f-fp8-surgery @ 3b5c716` | `6ed0396a0a44b7ec1e1dfde72744f9eb20f4840e120f518008673f2d4fa09404` | `a903a82c055b1d85ecce4d55e51b9d19546dcf1b9e87fb571ea3a554410136fb` | `4fd335ed876ef55e594bc2aa29536a33477610cb61a169c4e91b4b0fbdaf577b` | **PASS (`New=1` & `Fast=2`)** |
| **Stage 1 C1 (`cand-stage1-c1`)** | `exp/wave-f-fp8-stage1-wout` (`WOUT8=1`) | `42707a299bbaaf728d9eeb00205562c60de393a9f40ab5c309a0d8cd2ef88f62` | `3f0ac8460b26c4a8103deca643208ebca4102c6b87d11aae29fe27b30f9e212b` | `05bec5218154c6bf07f23ac5c34f894c30d6f19daa2a03bc38b9ff944d059ec8` | Ablation cell 1 |
| **Stage 1 C2 (`cand-stage1-c2`)** | `exp/wave-f-fp8-stage1-wout` (`WOUT8=2`) | `62cef478200914a27acd981dcd3b587bcbcfc2b0e757b610bda8b56e7ba15c75` | `66769b5df6c376d6517493bb70275b23faed03b8ae344d87560a3ce73f6fb544` | `639c7823bc9314c3d1a5f72928b0dd56cdd1a17c178f09c45146811af3ce6a24` | Ablation cell 2 (`0-ULP === C1`) |
| **Stage 1 C3 (`cand-stage1-c3`)** | `exp/wave-f-fp8-stage1-wout` (`WOUT8=3`) | `871cf867b754efe2efbc4c2cc18ad41cc345410a6fac9c1600f60a3e5d9d4d6d` | `da88c225267b9f22d77a0aa43b96dbf04d177ccee61a3007b1070c07c7ddd071` | `4f1461b98aad92fccb49a641366b302b5c2b73235e89165c3350668dbc8c68ab` | Ablation cell 3 |
| **Stage 1 C4 (`cand-stage1-c4`)** | `exp/wave-f-fp8-stage1-wout @ fa2c008` | `0cf53bbdb636b6b74f747d4b848ed94624ea55d522d455930945b7a2487f9574` | `ba7f0348f52892e2353f9ada822333758a764dfd20e6dad9cd98b1b99cd848cd` | `e40e30f9e45086e900ba733838fe2df066f7242a7c8987e5f94c22c69a45d500` | **PASS `Fast=2` (`0-ULP === C3`)** |
| **Stage 1.5 (`cand-stage1-c128-fast2`)** | **`exp/wave-f-fp8-surgery @ 0b47c8a`** | **`c5030e93fde4faaec46bbedb01ce08f704fe7fed8d18a6ab31bb370c6200ec67`** | **`5c1cbc72ca5bf035fa97567b70fb6ea490a93d33b5338dfb69bbc5c67f4b11f9`** | **`dcfb9dcc3c70243d9db592f18f17970e184139b76cbbc93697e48efa7fa3c9c8`** | **LOCKED FP8 WINNER (`New=1` & `Fast=2` PASS)** |
| **Stage 1.5 Parity (`cand-stage1-c128-c3parity`)** | `exp/wave-f-fp8-stage1-wout` (`W4_WOUT8=3`) | `cf66e673b9c036edcf0dcc08788f5e8dbdd8a77bb55535a86428fac55c80ecbd` | `6d16f51d9e3cec7fea2758f4d0ac4ee88b6680a91fe2020e3a4a35daf8868445` | `dd62163f49cd68f7c6a45533d15532819c77e0f87eb8178aab6c9af34bc7ddc1` | `3/3 0-ULP === 0b47c8a` |
| **Stage 1-v2 (`cand-stage1-v2`)** | `exp/wave-f-fp8-stage1-wout @ 67c54c9` | `cf3390696d9af0eed313e0cc96c971bc09f678ccf03f1de321979c25cc9c6887` | `11c1c52c133306be5ac3c40eb1ade04e40b2b88ee9b6f80a7c4cb3add03de813` | `72e00f5b5a769a0d3b6cc0e71a2b0943fcb2236cf28a04c4509f746570d4841d` | **REJECTED ON SILICON (`+17.68 µs` `m2`)** |
| **Stage 2 B1-v1 (`cand-c32-b1-keep-raw`)** | `exp/wave-f-c32-b1 @ ea86e5c` | `9596398f2757fad0fc62bb1ee65cc021fe02f3fd40b5c982765ad91b939befff` | `77fbc33ecffa99f2d464b1875ea3ce96569618a3ddde959d3ac216afa2bc6a71` | `f18471def838f4fd95962f0abf8e8ea2200e8ca91d6a98caa428b87d5668be1e` | Quality PASS / Timing NO-GO |
| **Stage 2 B1-v1 (`cand-c32-b1-reload-raw`)** | `exp/wave-f-c32-b1-reload @ a021996` | `980fc4507fbf3f0086e6fa9ae3ba633d37da9c715fc11fe78825baa930efffc7` | `70d7ef0060975096671959386c1bf82fcceebea7712623c526cccce9e71e77e9` | `0186183fa16598c5af8b7ac557c77359321e6b242fa9fb3b15ab39b45e8e5b16` | Timing NO-GO |
| **Stage 2 B2 (`cand-c32-b2`)** | `exp/wave-f-c32-b2 @ 18139f6` | `5a9eeac24bfc10589fc91b19ef59be8ac949209524ea11fcf05b60d03b98cd98` | `f6b273a34789ac6b530a7afe846c73844b7ddbee59864640f7be05ba3cb60c6b` | `e49fdde7886a2dad67f231afebfe85287d67797f36b42411d84536819e44de5` | **HARD NO-GO (Quality + Speed FAIL)** |
| **Stage 2 B1-v2 (`cand-c32-b1-v2`)** | `exp/wave-f-c32-b1-v2 @ d6e65e2` | `c1147510260131221435dc454256155c557abacc8c261563d7595a65e470af06` | `c575528180bc09360509c532c327a617b7c021b00aa035d87eb6c0a38dc3ef35` | `edbc5a440204f1a59287f4bb83955d7acc607681f84211298930a43f321f4d8f` | **CLOSED NO-GO (Timing + `m1` worst FAIL)** |

---

## 2. Stage 0.1 (`a8b4544`) & Lossless Idle-Window Probes (#1 & #2)

### 2.1 Stage 0.1 Lossless Landing (`wave-f @ a8b4544`)
Ported `109a755` (Wave64 ACO plumbing), `ca1693b` (4 `post` kernels Wave64: `post_f_{lt,lx}`, `post_dlt_f_{lt,lx}` at `96 VGPR`, `512 thr/SIMD`, `scratch=0`), and minimal `LT_W1_ELO_LDS=1` (`512 B` LDS `16×16` transpose, zero unused FP8 scaffolding) on `dec_head_32_64_f_lx` (`ddc2e14`) and `dec_head_32_64_f_lt` (`a8b4544`).
- **§7 ISA Diff (vs `4023df2`)**: `dec_head_32_64_f_lt` (`4bfb3fbbdef2b2f6`): `-10 f16W / +7 VALU / +80.0 LDS wb -> -73.0 cyc (-1.68%)`; `dec_head_32_64_f_lx` (`9097a709d881ccfb`): `-6 f16W / +4 VALU / +48.0 LDS wb -> -44.0 cyc (-1.19%)` (both hold `192 VGPR / 512 B LDS / 8w/SIMD`, `scratch=0`); 4/4 `post` Wave64.
- **Hard Lossless Gates (ALL PASS)**: Core 4K `0-ULP` (`m0/m1/m2` 3/3 `max_ulp=0`, `0 NF`), mandatory `1-bit` flip negative self-test PASS, 6/6 holdouts (`1440p Q`, `1080p DLAA`, `4K opt-guides` × `m1/m2`), 4/4 independent DRS+tail (`1281×721 m1/m2`, `1706×960 m1`, `2576×1450 m1`), `test_asi_units` Probe+Full PASS, `wave_e_ovfl_stress` **7/7 PASS (`diff=0`, `max_ulp=0`, `0 NF`)**, exact byte VRAM **`+0 B`** (`New=1`: `829,456,848 B`, `Fast=2`: `834,295,504 B`, `+0 B` DRS).
- **Quiet Sustained `3×ABBA` (`4K w128/f240`, `1080p w160/f320`, RX 9070 XT `2605–2625 MHz / 96–97% busy`)**:

| Comparison | Preset / Mode | Base (µs) | Cand (µs) | Median Δ (µs) | Mean ± SD (µs) | % Δ | Wins | `max_dev` (B/C) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **H2H (`_lt` marginal)** `ddc2e14 → a8b4544` | 4K `New=1` | `10,127.45` | `10,097.70` | **`-35.85`** | `-32.77 ± 12.44` | `-0.354%` | `6/6` | `0.177%/0.112%` |
| **Marginal** vs `4023df2` | 4K `New=1` | `10,240.55` | `10,096.05` | **`-146.00`** | `-145.25 ± 9.85` | `-1.426%` | `6/6` | `0.055%/0.187%` |
| **Marginal** vs `4023df2` | 4K `Fast=2` | `9,768.88` | `9,696.70` | **`-68.58`** | `-70.34 ± 11.83` | `-0.702%` | `6/6` | `0.153%/0.107%` |
| **Marginal** vs `4023df2` | 1080p `New=1` | `2,722.14` | `2,691.78` | **`-31.84`** | `-31.38 ± 2.24` | `-1.170%` | `6/6` | `0.165%/0.292%` |
| **Marginal** vs `4023df2` | 1080p `Fast=2` | `2,544.68` | `2,521.18` | **`-24.80`** | `-23.92 ± 2.35` | `-0.975%` | `6/6` | `0.263%/0.221%` |
| **Cumulative** vs `7a12109` (`s2-5-accepted`) | 4K `New=1` | `10,335.35` | `10,094.15` | **`-241.60`** | `-151.38 ± 230.57`* | `-2.338%` | `5/6`* | `0.311%/5.231%`* |
| **Cumulative** vs `7a12109` (`s2-5-accepted`) | 4K `Fast=2` | `9,890.92` | `9,681.46` | **`-210.24`** | `-208.01 ± 10.62` | `-2.126%` | `6/6` | `0.105%/0.173%` |
| **Cumulative** vs `7a12109` (`s2-5-accepted`) | 1080p `New=1` | `2,747.64` | `2,692.68` | **`-55.20`** | `-54.53 ± 2.91` | `-2.009%` | `6/6` | `0.176%/0.128%` |
| **Cumulative** vs `7a12109` (`s2-5-accepted`) | 1080p `Fast=2` | `2,578.82` | `2,535.72` | **`-47.04`** | `-44.95 ± 9.40` | `-1.824%` | `6/6` | `0.606%/0.273%` |

*\*`cum_4k_m1` had 1 transient desktop spike leg (`+319.0 µs`); the 5 clean pairs were `[-237.3, -236.5, -256.9, -250.7, -245.9] µs`, matching R7b `-100 µs` + Stage 0.1 `-146 µs` additivity.*

### 2.2 Idle-Window Probe #1: `d3d_enc0_attr` Wave64 (`a6023fe`) — CLOSED / HOLD
- **Target**: `d3d_enc0_attr_f_{lt,lx}` (`01d9743286f6f5fe`) and `d3d_enc0_attr_f_w_{lt,lx}` (`6099e0829922f9b9`); `Legacy=0` (`843584f3ad514a2c`, `801fae4e8a2b7519`) untouched (`wave=32`).
- **§7 ISA**: `VGPR 96 -> 72`, `16w32 -> 10w64` (`512 -> 640 thr/SIMD`, `+25%`), `0` scratch, but Wave64 loses all `309` (`360` wide) VOPDs → `VALU +312` (`+362`), `PredCyc 2380.0 -> 2692.0 (+13.11%)`.
- **Silicon Verdict**: `0-ULP` PASS (`4k_m1`, `4k_m2`, `4k_optg_m1`, confirmed `wave=64, ACO`), but 4K `Fast=2` `3×ABBA` (`max_dev=0.354%/0.410%`) measured **`-17.50 µs` med / `-14.21 ± 28.77 µs` mean (`4/6`, `CI95` crosses 0)** and `New=1` was within noise. **Closed / not merged.**

### 2.3 Idle-Window Probe #2: `W1 E_LO` on `dec_up_32_64_64` + `enc0_stage_32_64` (`wave-f @ 649963b`) — MERGED `0-ULP` LOSSLESS WIN
- **Design**: 4-line `gpu/fastmode.cmake` edit enabling `LT_W1_ELO_LDS=1` on `dec_up_32_64_64` (`_lt/_lx`) and `enc0_stage_32_64` (`_lt/_lx/_w_lt/_w_lx`). On `dec_up_32`, prologue `U` in `lds` is 100% dead before attention `E_LO`, so `E_LO` reuses `lds[0..255]` (`4096 -> 4096 B`, `+0 B` LDS, `192 VGPR / 8w` unchanged); `enc0` adds `512 B` LDS (`192 VGPR / 8w` unchanged). `Legacy=0` untouched.
- **§7 ISA (vs `a8b4544`, `decode_errors=0`)**:
  - `dec_up_32_64_64_f_lt` (`571fddd58571c2b7`) / `_lx` (`54c6bae424fc8d87`): `192V/4096B/8w`, **`f16W -10`**, `VALU +10`, `wb +80.0`, **`PredCyc -70.0 (-1.55% / -1.57%)`**
  - `enc0_stage_32_64_f_{lt,w_lt}` (`0f2a3d68270b7431`) / `_lx` (`c6b3ab48c64d3aa8`): `192V/512B/8w`, **`f16W -6`**, `VALU +14`, `wb +48.0`, **`PredCyc -34.0 (-0.68% / -0.69%)`**
- **Full Lossless Silicon Verification (`649963b` vs `a8b4544`, `max_dev <= 0.22%`, `2616–2621 MHz / 96–96.5% busy`) — 100% PASS**:
  - **Core + DRS/Tail `0-ULP` Parity**: **`6/6` PASS** (`4k_m0/m1/m2` + DRS/odd-tail `1281×721 m1`, `1706×960 m1`, `2576×1450 m2`; `sha_eq=True`).
  - **`1-bit` Flip Negative Self-Test** (on `4k_m1`, `33,177,600` elems): **PASS** (`raw_1bit_flip_detected_and_failed=True`, `summary_1ulp_anti_false_green_failed=True`, `differing=1`, `max_ulp_diff=1`).
  - **Holdout Sequences (`0-ULP` vs `a8b4544`)**: **`6/6` PASS** (`1440p_q_m1/m2`, `1080p_dlaa_m1/m2`, `4k_q_optguides_m1/m2`).
  - **HDR Overflow Stress (`wave_e_ovfl_stress`, `0-ULP` vs `a8b4544`)**: **`7/7` PASS**.
  - **Units & Byte VRAM**: `test_asi_units` Probe+Full **PASS**; exact byte VRAM **`+0 B`** (`m1` & `m2`).
  - **Merge & Refresh**: Fast-forward merged into **`wave-f @ 649963b`** and `build/s3-accepted/` atomically refreshed (`asi` `5be361a2...`, `gfx1201` `9fcc02da...`, `gfx1200` `00a22613...`).
  - **Sustained `3×ABBA` (`23/24` unanimous wins)**:

| Mode / Res | Base → Cand (µs) | Paired Med Δ | Paired Mean ± SD | Wins | `max_dev` |
|---|---:|---:|---:|---:|---:|
| **4K `Fast=2`** | `9,686.68 → 9,654.90` | **`-31.88 µs`** | **`-32.75 ± 14.31`** | **6/6** | `0.18%/0.11%` |
| **4K `New=1`** | `10,088.70 → 10,070.10` | **`-23.85 µs`** | **`-21.32 ± 18.68`** | **5/6** | `0.12%/0.22%` |
| **1080p `Fast=2`** | `2,529.30 → 2,523.32` | **`-5.42 µs`** | **`-5.77 ± 1.49`** | **6/6** | `0.12%/0.14%` |
| **1080p `New=1`** | `2,698.58 → 2,694.36` | **`-4.52 µs`** | **`-4.03 ± 1.83`** | **6/6** | `0.15%/0.17%` |

---

## 3. Stage 0.2 (`58c5812` & `3b5c716`) — Tiered Referee Validation

Cleanly ported `8265b74` (`C=64 QK8 + LDS_MIN=4864`) and `50c506f` (`C=96 PV8+QK8`) onto Stage 0.1 (`a8b4544`) with zero dead `#ifdef`s (only `LT_W2_QK8`; all historical `LT_W2_WOUT8` and unused `LT_W1_*` stripped) and fixed an upstream omission in `gpu/src/rr_radv_spirv.hpp` (`kNativeOnly` was missing the 6 new W2 `_lx` stems, previously causing `aco_capture` to inject `SpvDecorationNoContraction` into `_lx`; fixing it made `_lt` and `_lx` compile byte-identically, saving `-996 B` on `enc_stage_64_64_96_f_lx` and gaining `+0.005 dB` over historical `50c506f`).

- **Stage 0.2a (`cand-stage02-fast2 @ 58c5812` — `exp-fast2`, `_lx`-only)**:
  - **Anchor #2 (47f vs RTX 5090, vs C0 `48.4382 dB`)**: **`48.3796 dB`** (`mean Δ = -0.0587 dB >= -0.15`, `worst = -0.2127 dB >= -0.40`, `0 NF`, `6/6` `_lx` ACO hits, validates `tiered_referee.py`).
  - **Flicker / HDR / Units / VRAM**: 32f flicker **4/4 PASS**, 3f HDR **4/4 (12/12) PASS**, `test_asi_units` PASS, VRAM **`+0 B`**.
  - **Sustained `3×ABBA` vs `a8b4544`**: 1080p `Fast=2` **`-10.52 µs` (`6/6`, `max_dev=0.52%/0.51%`)**; clean 4K `Fast=2` legs **`-45.7 µs`** (`9,608.3 vs 9,654.0 µs`) & `-32.2 µs` live trace (full 12-leg 4K run saw intermittent WDDM desktop preemption; clean 4K cumulative confirmed in Stage 1 & Stage 1.5).
- **Stage 0.2b (`cand-stage02-new1-fast2 @ 3b5c716` — `exp-new1`, `_lt` + `_lx`, `Legacy=0` untouched)**:
  - **Anchor #2 (47f vs RTX 5090, vs C0 `49.1976 dB`)**: **`49.1730 dB`** (**`mean Δ = -0.0246 dB >= -0.05`**, **`worst = -0.1210 dB >= -0.15`**, `0 NF`, `6/6` `_lt` ACO hits) — **CLEAN PASS, no `C=96`-only split required!**
  - **Flicker / HDR / Units / VRAM**: 32f flicker **4/4 PASS**, 3f HDR **4/4 (12/12) PASS**, `test_asi_units` PASS, VRAM **`+0 B`**.
  - **Sustained `3×ABBA` vs `a8b4544`**: 1080p `New=1` **`-11.30 µs` med / `-11.65 µs` mean (`6/6`, `max_dev=0.220%/0.090%`)**; clean 4K `New=1` legs `~-55 to -61.4 µs`.

---

## 4. Stage 1 (`C=64 / C=96` `W_out` 5-Cell Minimal Ablation, `fa2c008`)

Historical `s4a/s4c0` `W_out` FP8 regressed `+7.7 to +31.4 µs` because it simultaneously broke `16×16` weight tiling AND forced a per-head `f16↔f32` accumulation loop. Following `openrr-fp8-advice.md §2 & §7`, we executed the exact `2×2` minimal ablation + FP16 control (`c0 = Stage 0.2`) fixing identical E4M3 `W_out` weights and direct `O -> E4M3` quantization:
`{natural [4*C*X, 5*C*X) stride=ENC_X, head-major 16×16 UT8_OUT [5*C*X, 6*C*X) stride=16} × {per-head narrow to FP16, cross-head full FP32 QC8}`.

### 4.1 Invariants, Layout Parity (`0-ULP`), & Exact VRAM
- **`engine.cpp` `UT8_OUT` Layout (`0496774`)**: Keeps `[0, 4*C*X)` (FP16 + tiles) and `[4*C*X, 5*C*X)` (natural E4M3) byte-identical, and appends `[5*C*X, 6*C*X)` head-major `16×16` tiled E4M3 `[hd][n][hl][lr][lk]` (`256 B/tile`) across all 16 stages when `pack_fp8 == true` (cuts `W_out` cache lines per tile from `16` to `4`; all tiles of head `hd` fit immediate load offsets `<= 4,088 B`).
- **Exact Byte VRAM (silicon-verified vs `c0`)**: **`+268,288 B` (`+262.0 KiB = +0.2559 MiB <= 2 MiB` static)** and **`+0 B` dynamic arena/DRS** on both `New=1` and `Fast=2` (`+0 B` on `gfx11`).
- **`test_asi_units.exe`**: Probe + Full **PASS** (includes new byte-exact readback verification of `[5*C*X, 6*C*X)` across all 16 stages).
- **`1×` Attention Evaluation Proof**: Verified by SPIR-V/ISA audit — every output tile evaluates `QK/PV` exactly `1×` (zero attention recomputation; `C=96` `WOUT8_F32` uses `Q`-then-`V` split with 0 extra WMMAs/loads/barriers).
- **Dual `0-ULP` Layout Parity (`c2 === c1` AND `c4 === c3`)**: **6/6 PASS (`max_ulp=0`)** across `4K New=1`, `4K Fast=2`, and odd tail+DRS `1281×721 New=1` — directly proving zero transpose/stride/tail-tile bugs.

### 4.2 5-Cell §7 Static ISA vs Sustained `3×ABBA` Silicon Results

**§7 Static ISA Audit (`gfx12_isa_audit.py --strict`, `decode_errors=0`, `sreg=1`, `mxmn=0`, `scratch=0`, vs `c0`)**:
- **`C=64` (2 heads UNROLLED → static == dynamic; all `240V/6w`, `f16W -32`, `wbC -19.2`)**:
  - `enc_stage_64_64_96` (`Base 6360.8`): C1 `6208.6 (-152.2)` | C2 `6204.6 (-156.2)` | C3 `6168.6 (-192.2)` | **C4 `6162.6 (-198.2 / -3.12%)`**
  - `dec_up_64_64_96` (`Base 5353.6`): C1 `5203.4 (-150.2)` | C2 `5207.4 (-146.2)` | C3 `5187.4 (-166.2)` | **C4 `5179.4 (-174.2 / -3.25%)`**
  - `dec_dfn_64_64` (`Base 4659.8`): C1 `4505.6 (-154.2)` | C2 `4506.6 (-153.2)` | C3 `4470.6 (-189.2)` | **C4 `4477.6 (-182.2 / -3.91%)`**
- **`C=96` (4 heads ROLLED → `f16W -24 st / -96 dyn`, `wbC -14.4 st / -57.6 dyn`)**:
  - `enc_stage_96_128_128` (`256V/5w`, `Base 5195.4`): C1/C2 `5111.0 (-84.4 st)` | C3/C4 `5143.0 (-52.4 st)`
  - `dec_up_96_128_128` (`256V/5w`, `Base 4979.2`): C1 `4897.8` | C2 `4890.8` | C3 `4942.8` | C4 `4938.8 (-40.4 st)`
  - `dec_dfn_96_128` (`Base 3615.0, 216V/7w`): C1/C2 `3534.6 (216V/7w)` | C3/C4 `3542.6 (-72.4 st, 216->256V / 7w->5w)`
  - *(Note: On `C=96`, C3/C4's `+144` static `f16↔f32` ops are **outside the 4× loop (`1×` dynamic)** while C1/C2's `+122..126` per-head narrow sits **inside (`4×` dynamic ≈ `+500` VALU)**, explaining C3/C4's huge dynamic silicon win despite higher static VALU.)*

**Sustained `3×ABBA` Factorial Silicon Results (`max_dev <= 0.44%`, 60/60 unanimous wins on clean runs)**:

| Comparison | Preset / Mode | Base (µs) | Cand (µs) | Median Δ (µs) | Mean ± SD (µs) | Wins | `max_dev` (B/C) |
|---|---|---:|---:|---:|---:|---:|---|
| **C1** (orig, per-head f16) vs `c0` | 1080p `New=1` | `2,684.26` | `2,677.94` | **`-6.38`** | `-7.40 ± 5.22` | `6/6` | `0.262%/0.202%` |
| **C2** (`UT8_OUT`, per-head f16) vs `c0` | 1080p `New=1` | `2,685.96` | `2,667.68` | **`-18.16`** | `-18.22 ± 0.94` | `6/6` | `0.185%/0.159%` |
| **C3** (orig, cross-head FP32) vs `c0` | 1080p `New=1` | `2,678.44` | `2,661.88` | **`-16.98`** | `-16.53 ± 3.19` | `6/6` | `0.203%/0.150%` |
| **C4** (`UT8_OUT` + cross-head FP32) vs `c0` | 1080p `New=1` | `2,679.72` | `2,654.30` | **`-24.66`** | `-24.78 ± 1.74` | `6/6` | `0.143%/0.197%` |
| **C3** vs `c0` (quiet) | 4K `New=1` | `10,065.00` | `9,994.80` | **`-65.31`** | `-65.88 ± 7.36` | `6/6` | `0.295%/0.436%` |
| **C4** vs `c0` (**SUB-10ms 4K `New=1`!**) | 4K `New=1` | `10,058.15` | **`9,947.18`** | **`-109.39`** | `-110.61 ± 10.95` | **`6/6`** | `0.118%/0.161%` |
| **C4** vs `c0` (marginal) | 4K `Fast=2` | `9,665.16` | **`9,572.80`** | **`-95.26`** | `-98.66 ± 14.61` | **`6/6`** | `0.207%/0.340%` |
| **C4** vs `c0` (marginal, **SUB-2.5ms!**) | 1080p `Fast=2` | `2,507.90` | **`2,488.00`** | **`-20.10`** | `-19.42 ± 2.73` | **`6/6`** | `0.049%/0.109%` |
| **C4 vs `s3-accepted` (`a8b4544`)** (S0.2+S1) | 4K `New=1` | `10,135.25` | **`9,970.04`** | **`-158.68`** | `-162.97 ± 7.22` | **`6/6`** | `0.212%/0.137%` |
| **C4 vs `s3-accepted` (`a8b4544`)** (S0.2+S1) | 4K `Fast=2` | `9,725.36` | **`9,562.42`** | **`-160.66`** | `-161.65 ± 17.54` | **`6/6`** | `0.163%/0.243%` |

- **Orthogonal Attribution**: At 1080p, `UT8_OUT` alone saved `-11.78 µs` (`C2-C1`), cross-head FP32 alone saved `-10.60 µs` (`C3-C1`), and combined C4 saved `-24.66 µs` (`-18.28 µs` over C1); at 4K, cross-head FP32 saved `-65.31 µs` and `UT8_OUT` added another `-44.08 µs` (`-109.39 µs` total).
- **Tiered Quality Verdict (`fa2c008`)**: **`exp-fast2` ALL PASS** (`48.3262 dB`, `mean Δ = -0.1121 >= -0.15`, `worst = -0.2781 >= -0.40`, flicker 4/4 PASS, HDR 4/4 PASS); **`exp-new1` FAIL** on combined `C=64+96` `W_out` (`49.1092 dB`, `mean Δ = -0.0884 < -0.05`, `worst = -0.2701 < -0.15`, flicker/HDR PASS) — motivating Stage 1.5's tiered split.

---

## 5. Stage 1.5 (`C=128` `W4/TR` Cell 4 + Tiered Split, `0b47c8a`) & Stage 1-v2 (`67c54c9`)

### 5.1 Stage 1.5 (`cand-stage1-c128-fast2 @ 0b47c8a`) — LOCKED FP8 SURGERY WINNER
Generalized Cell 4 (`LT_W4_WOUT8=4`: `UT8_OUT` 16×16 pre-layout + cross-head `QC8` FP32 + `Q`-then-`V` split) to all 3 active `C=128` (`W4/TR`) `_lt` shaders shared by `New=1` and `Fast=2` (`+0 B` extra static/dynamic VRAM since `UT8_OUT` already covers `C=128`), while assigning:
- **`New=1` (`_lt`)**: Stage 0.2 (`C=64 QK8 + C=96 PV8+QK8`) + **`C=128` Cell 4 only** (`C=64/96` `W_out` kept FP16 on `_lt`).
- **`Fast=2` (`_lx` + shared `_lt`)**: Stage 0.2 + **`C=64+96+128` Cell 4**.

- **Offline Gates & §7 ISA (4 heads UNROLLED → static == dynamic, `decode_errors=0`)**:
  - `106+106` `spirv-val`, `0` `gfx11` FP8 leaks, `23/23` `test_aco_build_policy.py`, `test_pal_binary` PASS on `100/100` `gfx1201` + `100/100` `gfx1200` (`4` w64, **`0` scratch**).
  - **`enc_stage_128_128_160_f_lt`** (`2765b4804a450faa`): **`256->256V (4->4w, 0 scr)`**, `df16W -64 / dfp8W +64`, `dVALU +248` (`dCvt8 +32, dPerm +0, dMxMn +0, dSreg +0`), `dWbC -76.8`, **`PredCyc 7133.0 -> 6792.2 (-340.8 / -4.78%)`**
  - **`dec_up_128_128_160_f_lt`** (`372c4e384a7086a1`): **`240->240V (6->6w, 0 scr)`**, `df16W -64 / dfp8W +64`, `dVALU +240` (`dCvt8 +32, dPerm +0, dMxMn +0, dSreg +0`), `dWbC -76.8`, **`PredCyc 6362.0 -> 6013.2 (-348.8 / -5.48%)`**
  - **`dec_dfn_128_128_f_lt`** (`c298f4aff86ee86a`): **`192->192V (8->8w, 0 scr)`**, `df16W -64 / dfp8W +64`, `dVALU +300` (`dCvt8 +32, dPerm +0, dMxMn +0, dSreg +0`), `dWbC -76.8`, **`PredCyc 6336.6 -> 6047.8 (-288.8 / -4.56%)`**
  - (`_fl_lt` variants also hold `256/240/192V`, `0` scratch, `-334.8 / -341.8 / -232.8` cyc.)
- **Hard & Quality Gates (ALL PASS on BOTH Tiers)**:
  - **`0-ULP` layout parity (`cand-stage1-c128-fast2 === cand-stage1-c128-c3parity`)**: **3/3 PASS** (`4k_m1`, `4k_m2`, odd tail+DRS `1281×721 m1`).
  - `test_asi_units` Probe+Full PASS; VRAM **`+268,288 B`** (`+0 B` over Stage 1 C4).
  - **`exp-new1`**: Anchor #2 **`49.1638 dB`** (`mean Δ = -0.0339 >= -0.05`, `worst = -0.1324 >= -0.15` on `v2_motion/Q_S2_4k_perf/f000`, `5/5` `_lt` ACO hits), 32f flicker **4/4 PASS**, 3f HDR **4/4 PASS** (`0 NF`, min recovery `Reinhard 61.22 dB`, max `p99_rel 2.29%`).
  - **`exp-fast2`**: Anchor #2 **`48.3288 dB`** (`mean Δ = -0.1094 >= -0.15`, `worst = -0.2517 >= -0.40` on `v1/Q_S0_1080p_dlaa/f031`, `9/9` target ACO hits — slightly better than Stage 1 C4!), 32f flicker **4/4 PASS**, 3f HDR **4/4 PASS** (`0 NF`, min recovery `Reinhard 63.73 dB`, max `p99_rel 1.63%`).
- **Sustained `3×ABBA` (`max_dev <= 0.40%`, RX 9070 XT `2614–2621 MHz / 96.5–97.0% busy / 73.5–74.0 W`)**:

| Comparison | Base → Cand (µs) | Paired Med Δ | Paired Mean ± SD | Wins | `max_dev` |
|---|---:|---:|---:|---:|---:|
| **4K `Fast=2` cum vs `s3-accepted`** | `9,670.26 → 9,496.60` | **`-176.88 µs`** | **`-181.04 ± 19.36`** | **6/6** | `0.14%/0.40%` |
| **4K `New=1` cum vs `s3-accepted`** | `10,082.10 → 10,015.15` | **`-63.35 µs`** | **`-64.29 ± 14.85`** | **6/6** | `0.15%/0.19%` |
| **1080p `Fast=2` cum vs `s3-accepted`** | `2,530.26 → 2,497.00` | **`-33.20 µs`** | **`-34.91 ± 3.89`** | **6/6** | `0.07%/0.27%` |
| **1080p `New=1` cum vs `s3-accepted`** | `2,699.22 → 2,684.96` | **`-14.08 µs`** | **`-14.39 ± 3.32`** | **6/6** | `0.06%/0.15%` |
| **4K `Fast=2` marg vs Stage 1 C4** | `9,522.66 → 9,495.84` | **`-17.30 µs`** | **`-19.50 ± 19.98`** | **5/6** | `0.23%/0.22%` |
| **1080p `Fast=2` marg vs Stage 1 C4** | `2,494.80 → 2,492.52` | **`-3.20 µs`** | `-2.92 ± 3.09` | **5/6** | `0.20%/0.08%` |
| 4K `New=1` marg vs Stage 0.2 | `10,024.40 → 10,020.40` | `-3.70 µs` | `-6.23 ± 12.46` | 3/6 | `0.10%/0.13%` |
| 1080p `New=1` marg vs Stage 0.2 | `2,685.28 → 2,684.64` | `-1.38 µs` | `-0.89 ± 5.78` | 4/6 | `0.26%/0.14%` |

### 5.2 Stage 1-v2 (`67c54c9`) & Full 9-Kernel Writing-Tax Sweep — REJECTED ON SILICON (KEEP `0b47c8a`)
- **Full 9-Kernel Writing-Tax Audit (`gfx12_isa_audit.py --strict`, `decode_errors=0`)**: Audited `dPerm`, `dCvt8`, `v_cvt_f32_f16`, `v_cvt_f16_f32`, `ds_write_{b8,b16,b32,b64,b128}`, `dWaitcnt`, `exec_bytes`, `VGPR/occ/scratch`, and `PredCyc` across all 9 gated kernels (Stage 0.2 `C=64/96`, Stage 1 `C=64/96` Cell 4, Stage 1.5 `C=128` Cell 4):
  - **ZERO hidden writing taxes** across all 9 kernels: `0` `ds_write_b8`, `0` `ds_write_b16` added (`-32` removed by Stage 0.2 on `C=96`), `dPerm` `-4..+4` (`+0/+0/+0` on `C=128`), `dMxMn = 0`, `s_setreg = 1`, `scratch = 0` on both `gfx1201` and `gfx1200`.
- **Stage 1-v2 Prototyped Fixes (`67c54c9`)**:
  1. `dec_dfn_96_128_f_lx` `V`-before-`Q` dim-half split + `W2_ATT_PV` `p0..p3 -> QB8 pb0..pb3` & sequential `o0_8 / o1_8` trimmed ACO RA peak `250 -> 236` (`256V/5w -> 240V/6w`, `-64 B`, `+8` VALU, `0-ULP`).
  2. `C=128` `PV` switched to `QC8` (`v_wmma_f32_16x16x16_f16`, same 16 cyc) -> direct `qe4_pair32`, cutting `-64 v_cvt_f32_f16` (`-32 / -40 / -92` net VALU, `-188` to `-436 B`, keeping `256/240/192V`).
- **Silicon Verdict (`max_dev <= 0.24%`, `2610–2629 MHz`)**: Passed numeric gates slightly below `0b47c8a` (`exp-new1` `49.1634 / -0.1392`, `exp-fast2` `48.3268 / -0.2633`), while `3×ABBA` vs Stage 1.5 measured:
  - **4K `Fast=2` marg vs `0b47c8a`**: `9,500.32 -> 9,517.88 µs` (**`+17.68 µs` SLOWER, `0/6`**); 1080p `Fast=2`: **`+3.82 µs` SLOWER (`0/6`)**.
  - **4K `New=1` marg vs `0b47c8a`**: `10,023.90 -> 10,022.35 µs` (`-0.80 µs`, `3/6`, flat); 1080p `New=1`: `+0.66 µs` (`3/6`, flat).
  - **Conclusion**: On RX 9070 XT silicon, `C=128` `-64 v_cvt_f32_f16` is flat (`~0 µs`), while serializing `W2_ATT_PV` / pushing `dec_dfn_96_128_f_lx` to `6w` hurts L0/LDS contention and ILP by `+17.68 µs`. **Keep Stage 1.5 (`0b47c8a`) cleanly.**

---

## 6. Stage 2 (`C=32` `W1`) — Offline Real-Weight Audit, `B1`/`B1-v2`/`B2` Silicon Gates & Scientific Close

### 6.1 Step 2A Offline Real-Weight, Activation & Algebraic Audit (`c32_step2a_master_report.md`)
Compiled directly against unmodified `gpu/src/engine.cpp` (`Engine::init(..., pack_fp8=true)`) on official `nvngx_dlssd.dll 310.9.1.0` (`48,343,664 B`, SHA-256 `4bc7ea5fcb2f32cf86bc2cb072e8d2860914a0be511cbdcb2fc206c1d9d83b80`, full `wb` blob `13,497,104 B` SHA-256 `e44b09f4e1a02966290258b3620bec18f21ad2280cb5c827ef1fb07bde3a7892`):
1. **Exact Pre-Upload Buffer Hashes (`12,288 B = 6n` each, 100% exact match vs reference derivation)**:
   - `enc0_32_64`: `in_a` `ed7c8710...707b` / `in_b` `af8995a3...c1ec`
   - `dec_up_32_64`: `in_a` `72ef52e0...c3f2` / `in_b` `e72ea3d0...208b`
   - `dec_head_32_64`: `in_a` `44482951...e99f` / `in_b` `1db45538...77cc`
   - All non-fused `C=32` weights (`in_a`/`in_b`/`out`/`fc1`/`fc2`/`dfn_w`/`up_w`) have `0` non-E4M3 elements (`0.0000%` relL2); only fused `lr_keys`, `vo_values`, and `enc0.embed_w` are non-exact E4M3.
2. **4-Class E4M3FN Error Attribution**: Across all 6 fused `C=32` tensors (`s=1` relL2 `2.428%–2.922%`), **`100.00%` of weight SSE is Category (d) normal-range 3-bit mantissa error** (`0` saturations, `0–3` `nz->0`, `2–50` subnormals `< 0.005%` SSE). Therefore per-row `2^k` scaling is identical to `s=1` (`0.000%` relL2 reduction), per-row continuous FP32 only reaches `1.668%–1.868%`, and naive `448 / max_abs` scaling saturates activations (`21.75 dB`), proving only mantissa-phase scaling `s ∈ [1.0, 2.0)` is overflow-safe.
3. **Single vs Double Rounding — CLOSED**: Branching from identical `double` fused matrices changed only `0.05%–0.44%` of weight bytes (`<= 0.0013%` weight relL2, `-0.03 to +0.08 dB` activation output delta — noise).
4. **Disjoint Calibration (`0/47` Anchor #2 Overlap)**: 6 frames (`256×160 -> 384×240`, FIT `C0/C1/C3` `f={3,5,7}`, VAL `C2/C4/C5` `f={11,19,23}` incl. custom HDR; `tuple=0/47`, `frame_idx=0/47`, `sha256=0/94`, `2,079` windows/split).
5. **Asymmetric B1 Unit Fixture (`W_fused[0] != W_fused[1]`, asymmetric one-hot `P_0, P_1`, non-zero `out_b`, `ls1=0.375`)**: Exact B1 `max_abs_err = 0.000e+00` PASS; all 5 negative controls (`W^T`, `P` vs `P^T`, double `out_b`, scaled residual, cross-head bleed) caught (`0.697–3.431`).
6. **Algebraic Scaling Proof (`FP64`, `<= 1.78e-15`)**: Shared `s_Q` must divide `1/s_Q^2` before `bias`/softmax; per-row `Q` (`D_h^2`) does NOT factor out of the `d=0..15` dot product; per-row `VO` (`g_{h,c}`) must restore `inv_g_{h,c}` per head & row BEFORE summing heads (loads via uniform `s_load`, `0` VMEM wbC).
7. **Fixed-`(P, X)` CPU Output Error (300 VAL windows)**:
   - **`dec_head_32_64`** (`100.00%` exact E4M3 `X`): `Old_FP8_s1` `43.63 dB` (`3.63%`) | `Old_FP8_row_fp32` `46.16 dB` (`2.71%`) | **`B1_New_MH` `55.30 dB` (`0.95%`, `+11.67 dB` over old!)** | `B1_New_FP32Acc` `55.31 dB` (only `+0.01 dB` at `-1w` VGPR cliff) | `B2_New_row_fp32_actopt` **`43.31 dB` (`3.76%`, `-12.0 dB` drop vs B1!)**.
   - `dec_up_32_64`: `Old_s1` `42.78 dB` → `B1_MH` `51.07 dB` → `B2` `43.92 dB`. `enc0_32_64`: `Old_s1` `39.37 dB` → `B1_MH` `45.27 dB` → `B2` `38.71 dB`.

### 6.2 Step 2B (`dec_head_32_64` B1-v1 → B1-v2) & Step 2C (`B2`) Silicon Verdicts

| Variant | Commit | VRAM Δ | Anchor #2 `New=1` (47f) | Anchor #2 `Fast=2` (47f) | `dec_head` `_lt`/`_lx` §7 PredCyc (vs S0.1 `4261.8`/`3669.0`) | 4K `New=1` `3×ABBA` vs `a8b4544` | 4K `Fast=2` `3×ABBA` vs `a8b4544` | Verdict |
|---|---|---|---|---|---|---|---|---|
| **B1-v1 `keep-raw`** | `ea86e5c` | `+0 B` | **`49.1962 dB`** (`-0.0014 / -0.0941`, **PASS**) | **`48.3856 dB`** (`-0.0526 / -0.1729`, **PASS**) | `4279.6 (+17.8)` / `3741.8 (+72.8)` (`192V/8w`, `+64 ds_w8`, `+72 perm`) | **`+26.55 µs` (`0/6`)** | **`+17.88 µs` (`0/6`)** | Quality PASS / v1 Timing NO-GO |
| **B1-v1 `reload-raw`** | `a021996` | `+0 B` | *(same math)* | *(same math)* | `4374.0 (+112.2)` / `3821.2 (+152.2)` (`v128 +8`) | `-10.20 µs` (noisy) vs keep | `+16.92 µs` (`2/6`) vs keep | Timing NO-GO |
| **B2 (marginal on B1)** | `18139f6` | `+6,912 B` | `49.1219 dB` (`-0.0757 / -0.4675`, **FAIL**) | `48.2357 dB` (`-0.2025 / -0.6657`, **FAIL**) | `4162.0 (-99.8, 216V/7w)` / `3631.2 (-37.8, 192V/8w)` | **`+22.40 µs` (`1/6`)** | **`+34.55 µs` (`1/6`)** | **HARD NO-GO** |
| **B1-v2 (all 4 taxes fixed)** | `d6e65e2` | `+12,288 B` | `49.1828 dB` (`-0.0149` / **`-0.1818` FAIL**) | **`48.3845 dB`** (`-0.0537 / -0.1616`, **PASS**) | **`4200.6 (-61.2)` / `3657.8 (-11.2)`** (`192V/8w`, `0 ds_w8`, `dPerm +0`, `dWait +0`, `-1.5 KB`) | **`+11.30 µs` (`0/6`)** | **`+1.74 µs` (`2/6`)** | **CLOSED NO-GO** |

- **`B1-v2` Key Technical Proof**: Absorbing `2^-7` (`128*P`, overflow-proof `128*448 = 57,344 < 65,504`) into `W_fused` (`0/2048` zeroed, `0.000000%` CPU error on `310.9.1.0`), replacing `64 ds_write_b8` with 2×2 DPP + `ds_write_b16/hi`, packing `v_cvt_pkrtz_f16_f32`, and restoring `40/40` (`24/24`) `ds_read_u16_d16_hi` recovered **`~15–16 µs` at 4K** vs B1-v1 (confirming §7 ISA accounting). Yet at `C=32` (`N=16`), online FP8 quantization + transpose-pack VALU/LDS overhead still outweighs `-56/-40` FP8 WMMA savings on `gfx1201` silicon. **Stage 2 (`C=32` FP8) is permanently closed; Stage 0.1 + Probe #2 lossless `LT_W1_ELO_LDS=1` is the silicon optimum.**

---

## 7. Complete 16-Kernel U-Net Residual FP16 WMMA Ledger & §7 Cycle Accounting

Computed live via `gfx12_isa_audit.py --strict` (`decode_errors=0`) across all 16 U-Net block stages (`FLOW=0`, 4K Quality `2560×1440` average shifted/unshifted wave counts: L0 `57,850.5`, L1 `29,051`, L2 `7,326`, L3 `3,726`, L4 `1,968`, L5 `504`; `C=96` 4-head rolled attention loop multiplied by `4×` for dynamic counts while `12` DFN WMMAs are outside the loop).

### 7.1 16-Kernel Residual FP16 WMMA Ledger (`New=1`)

| Stage | Active `New=1` Kernel (`_lt`) | `s2.5` (`7a12109`) st/dyn `f16W` | `s0.1` (`a8b4544`) st/dyn `f16W` | `Probe #2` (`649963b`) st `f16W` | **`s1.5` (`0b47c8a`) st/dyn `f16W`** | `s1.5` st `fp8W` | `s1.5` VGPR / LDS / Occ | `s1.5` PredCyc (`Δ vs s0.1`) | 4K `f16` Mcyc (`s2.5 → s0.1 → s1.5`) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `enc0` | `enc0_stage_32_64_f_lt` | `116 / 116` | `116 / 116` | `110` | `116 / 116` | `96` | `192 / 0 / 8w` | `4995.8` (`+0.0`) | `107.37 → 107.37 → 107.37` |
| `enc1` | `enc_stage_64_64_96_f_lt` | `72 / 72` | `72 / 72` | `72` | **`40 / 40`** | `304` | `240 / 9728 / 6w` | `6360.8` (`-157.6`) | `33.47 → 33.47 → 18.59` |
| `enc2` | `enc_stage_96_128_128_f_lt` | `68 / 236` | `68 / 236` | `68` | **`36 / 108`** | `224` | `256 / 12288 / 5w` | `5195.4` (`-142.6`) | `27.66 → 27.66 → 12.66` |
| `enc3` | `enc_stage_128_128_160_f_lt` | `136 / 136` | `136 / 136` | `136` | **`72 / 72`** | `256` | `256 / 29696 / 4w` | `6792.2` (`-340.8`) | `8.11 → 8.11 → 4.29` |
| `enc4` | `enc_stage_160_256_160_f_lt` | `76 / 76` | `76 / 76` | `76` | `76 / 76` | `40` | `192 / 30208 / 8w` | `3638.4` (`+0.0`) | `2.39 → 2.39 → 2.39` |
| `enc5` | `enc_stage_160_256_0_f_lt` | `36 / 36` | `36 / 36` | `36` | `36 / 36` | `40` | `192 / 30208 / 8w` | `2361.0` (`+0.0`) | `0.29 → 0.29 → 0.29` |
| `dec4_0` | `dec_up_160_256_160_f_lt` | `26 / 26` | `26 / 26` | `26` | `26 / 26` | `100` | `192 / 30208 / 8w` | `3244.0` (`+0.0`) | `0.82 → 0.82 → 0.82` |
| `dec4_1` | `dec_dfn_160_256_f_lt` | `36 / 36` | `36 / 36` | `36` | `36 / 36` | `40` | `192 / 30208 / 8w` | `2440.6` (`+0.0`) | `1.13 → 1.13 → 1.13` |
| `dec3_0` | `dec_up_128_128_160_f_lt` | `128 / 128` | `128 / 128` | `128` | **`64 / 64`** | `234` | `240 / 21504 / 6w` | `6013.2` (`-348.8`) | `7.63 → 7.63 → 3.82` |
| `dec3_1` | `dec_dfn_128_128_f_lt` | `136 / 136` | `136 / 136` | `136` | **`72 / 72`** | `224` | `192 / 9728 / 8w` | `6047.8` (`-288.8`) | `8.11 → 8.11 → 4.29` |
| `dec2_0` | `dec_up_96_128_128_f_lt` | `56 / 224` | `56 / 224` | `56` | **`24 / 96`** | `224` | `256 / 12288 / 5w` | `4979.2` (`-136.6`) | `26.26 → 26.26 → 11.25` |
| `dec2_1` | `dec_dfn_96_128_f_lt` | `68 / 236` | `68 / 236` | `68` | **`36 / 108`** | `128` | `216 / 4096 / 7w` | `3615.0` (`-117.6`) | `27.66 → 27.66 → 12.66` |
| `dec1_0` | `dec_up_64_64_96_f_lt` | `64 / 64` | `64 / 64` | `64` | **`32 / 32`** | `240` | `240 / 9728 / 6w` | `5353.6` (`-169.6`) | `29.75 → 29.75 → 14.87` |
| `dec1_1` | `dec_dfn_64_64_f_lt` | `72 / 72` | `72 / 72` | `72` | **`40 / 40`** | `192` | `240 / 9728 / 6w` | `4659.8` (`-144.6`) | `33.47 → 33.47 → 18.59` |
| `dec0_0` | `dec_up_32_64_64_f_lt` | `132 / 132` | `132 / 132` | `122` | `132 / 132` | `48` | `192 / 4096 / 8w` | `4511.4` (`+0.0`) | `122.18 → 122.18 → 122.18` |
| `dec0_1` | `dec_head_32_64_f_lt` | `132 / 132` | **`122 / 122`** | `122` | `122 / 122` | `16` | `192 / 512 / 8w` | `4261.8` (`+0.0`) | `122.18 → 112.92 → 112.92` |
| **TOTAL (`New=1`)** | **16 U-Net kernels** | **`1,354 / 1,858`** | **`1,344 / 1,848`** | `1,328` | **`960 / 1,176`** (`-29.1% / -36.7%`) | `2,406` | `0` scratch | *(+Probe #2: `944 / 1,160`)* | **`558.48 → 549.22 → 448.14`** (`-19.8%`; +P2 **`433.33 / -22.4%`**) |

### 7.2 16-Kernel Residual FP16 WMMA Ledger (`Fast=2`)

| Stage | Active `Fast=2` Kernel (`_lx` / shared `_lt`) | `s2.5` (`7a12109`) st/dyn `f16W` | `s0.1` (`a8b4544`) st/dyn `f16W` | `Probe #2` (`649963b`) st `f16W` | **`s1.5` (`0b47c8a`) st/dyn `f16W`** | `s1.5` st `fp8W` | `s1.5` VGPR / LDS / Occ | `s1.5` PredCyc (`Δ vs s0.1`) | 4K `f16` Mcyc (`s2.5 → s0.1 → s1.5`) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `enc0` | `enc0_stage_32_64_f_lx` | `116 / 116` | `116 / 116` | `110` | `116 / 116` | `96` | `192 / 0 / 8w` | `4931.8` (`+0.0`) | `107.37 → 107.37 → 107.37` |
| `enc1` | `enc_stage_64_64_96_f_lx` | `72 / 72` | `72 / 72` | `72` | **`8 / 8`** *(DFN only)* | `336` | `240 / 9728 / 6w` | `6162.6` (`-355.8`) | `33.47 → 33.47 → 3.72` |
| `enc2` | `enc_stage_96_128_128_f_lx` | `68 / 236` | `68 / 236` | `68` | **`12 / 12`** *(DFN only)* | `248` | `256 / 12288 / 5w` | `5143.0` (`-195.0`) | `27.66 → 27.66 → 1.41` |
| `enc3` | `enc_stage_128_128_160_f_lt` | `136 / 136` | `136 / 136` | `136` | **`72 / 72`** | `256` | `256 / 29696 / 4w` | `6792.2` (`-340.8`) | `8.11 → 8.11 → 4.29` |
| `enc4` | `enc_stage_160_256_160_f_lt` | `76 / 76` | `76 / 76` | `76` | `76 / 76` | `40` | `192 / 30208 / 8w` | `3638.4` (`+0.0`) | `2.39 → 2.39 → 2.39` |
| `enc5` | `enc_stage_160_256_0_f_lt` | `36 / 36` | `36 / 36` | `36` | `36 / 36` | `40` | `192 / 30208 / 8w` | `2361.0` (`+0.0`) | `0.29 → 0.29 → 0.29` |
| `dec4_0` | `dec_up_160_256_160_f_lt` | `26 / 26` | `26 / 26` | `26` | `26 / 26` | `100` | `192 / 30208 / 8w` | `3244.0` (`+0.0`) | `0.82 → 0.82 → 0.82` |
| `dec4_1` | `dec_dfn_160_256_f_lt` | `36 / 36` | `36 / 36` | `36` | `36 / 36` | `40` | `192 / 30208 / 8w` | `2440.6` (`+0.0`) | `1.13 → 1.13 → 1.13` |
| `dec3_0` | `dec_up_128_128_160_f_lt` | `128 / 128` | `128 / 128` | `128` | **`64 / 64`** | `234` | `240 / 21504 / 6w` | `6013.2` (`-348.8`) | `7.63 → 7.63 → 3.82` |
| `dec3_1` | `dec_dfn_128_128_f_lt` | `136 / 136` | `136 / 136` | `136` | **`72 / 72`** | `224` | `192 / 9728 / 8w` | `6047.8` (`-288.8`) | `8.11 → 8.11 → 4.29` |
| `dec2_0` | `dec_up_96_128_128_f_lx` | `56 / 224` | `56 / 224` | `56` | **`0 / 0`** (**100% ZERO-F16!**) | `248` | `256 / 12288 / 5w` | `4938.8` (`-177.0`) | `26.26 → 26.26 → 0.00` |
| `dec2_1` | `dec_dfn_96_128_f_lx` | `68 / 236` | `68 / 236` | `68` | **`12 / 12`** *(DFN only)* | `152` | `256 / 4096 / 5w` | `3542.6` (`-190.0`) | `27.66 → 27.66 → 1.41` |
| `dec1_0` | `dec_up_64_64_96_f_lx` | `64 / 64` | `64 / 64` | `64` | **`0 / 0`** (**100% ZERO-F16!**) | `272` | `240 / 9728 / 6w` | `5179.4` (`-343.8`) | `29.75 → 29.75 → 0.00` |
| `dec1_1` | `dec_dfn_64_64_f_lx` | `72 / 72` | `72 / 72` | `72` | **`8 / 8`** *(DFN only)* | `224` | `240 / 9728 / 6w` | `4477.6` (`-326.8`) | `33.47 → 33.47 → 3.72` |
| `dec0_0` | `dec_up_32_64_64_f_lx` | `132 / 132` | `132 / 132` | `122` | `132 / 132` | `48` | `192 / 4096 / 8w` | `4447.4` (`+0.0`) | `122.18 → 122.18 → 122.18` |
| `dec0_1` | `dec_head_32_64_f_lx` | `108 / 108` | **`102 / 102`** | `102` | `102 / 102` | `16` | `192 / 512 / 8w` | `3669.0` (`+0.0`) | `99.97 → 94.41 → 94.41` |
| **TOTAL (`Fast=2`)** | **16 U-Net kernels** | **`1,330 / 1,834`** | **`1,324 / 1,828`** | `1,308` | **`772 / 772`** (**`-42.0% / -57.9%`**) | `2,574` | `0` scratch | *(+Probe #2: `756 / 756`)* | **`536.26 → 530.71 → 351.25`** (**`-34.5%`**; +P2 **`336.44 / -37.3%`**) |

- **Residual Concentration**: On `Fast=2` (`0b47c8a`), **`100%` of `C=64` & `C=96` attention+MLP WMMAs are FP8** (only 3-row RGB DFN heads remain on `enc1/enc2/dec1_1/dec2_1`; `dec_up_64` and `dec_up_96` hit `0` FP16 WMMAs!), and **`92.2%` (`323.96 / 351.25 Mcyc`) of all remaining 4K dynamic FP16 WMMA cycles sit strictly inside `C=32` (`enc0`, `dec_up_32`, `dec_head`)** where Stage 2 scientifically closed FP8 as `NO-GO`.

### 7.3 Complete §7 Cycle Accounting for All Modified Kernels (`0b47c8a` vs `a8b4544`, `gfx1201`)

| Kernel (`0b47c8a` vs `a8b4544`) | VGPR / Occ | `df16W / dfp8W` | `dVALU` | `dCvt8` | `dPerm` | `dMxMn` | `dSreg` | `dWbC` | `BaseCyc → CandCyc` | `DeltaCyc` (`%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `enc_stage_64_64_96_f_lt` (S0.2) | `240→240 (6w)` | `-32 / +32` | `+124` | `+32` | `+2` | `0` | `0` | `-25.6` | `6518.4 → 6360.8` | `-157.6 (-2.42%)` |
| `dec_up_64_64_96_f_lt` (S0.2) | `240→240 (6w)` | `-32 / +32` | `+112` | `+32` | `-3` | `0` | `0` | `-25.6` | `5523.2 → 5353.6` | `-169.6 (-3.07%)` |
| `dec_dfn_64_64_f_lt` (S0.2) | `240→240 (6w)` | `-32 / +32` | `+137` | `+32` | `0` | `0` | `0` | `-25.6` | `4804.4 → 4659.8` | `-144.6 (-3.01%)` |
| `enc_stage_96_128_128_f_lt` (S0.2) | `256→256 (5w)` | `-32 / +32` | `+139` | `+64` | `0` | `0` | `0` | `-25.6` | `5338.0 → 5195.4` | `-142.6 (-2.67%)` |
| `dec_up_96_128_128_f_lt` (S0.2) | `256→256 (5w)` | `-32 / +32` | `+145` | `+64` | `+4` | `0` | `0` | `-25.6` | `5115.8 → 4979.2` | `-136.6 (-2.67%)` |
| `dec_dfn_96_128_f_lt` (S0.2) | `256→216 (5→7w)` | `-32 / +32` | `+164` | `+64` | `+4` | `0` | `0` | `-25.6` | `3732.6 → 3615.0` | `-117.6 (-3.15%)` |
| `enc_stage_64_64_96_f_lx` (S0.2+C4) | `240→240 (6w)` | `-64 / +64` | `+201` | `+64` | `+2` | `0` | `0` | `-44.8` | `6518.4 → 6162.6` | **`-355.8 (-5.46%)`** |
| `dec_up_64_64_96_f_lx` (S0.2+C4) | `240→240 (6w)` | `-64 / +64` | `+213` | `+64` | `-3` | `0` | `0` | `-44.8` | `5523.2 → 5179.4` | **`-343.8 (-6.22%)`** |
| `dec_dfn_64_64_f_lx` (S0.2+C4) | `240→240 (6w)` | `-64 / +64` | `+230` | `+64` | `0` | `0` | `0` | `-44.8` | `4804.4 → 4477.6` | **`-326.8 (-6.80%)`** |
| `enc_stage_96_128_128_f_lx` (S0.2+C4) | `256→256 (5w)` | `-56 / +56` *(st)* | `+293` | `+80` | `+2` | `0` | `0` | `-40.0` | `5338.0 → 5143.0` | **`-195.0 (-3.65%)`** *(st)* |
| `dec_up_96_128_128_f_lx` (S0.2+C4) | `256→256 (5w)` | `-56 / +56` *(st)* | `+311` | `+80` | `+7` | `0` | `0` | `-40.0` | `5115.8 → 4938.8` | **`-177.0 (-3.46%)`** *(st)* |
| `dec_dfn_96_128_f_lx` (S0.2+C4) | `256→256 (5w)` | `-56 / +56` *(st)* | `+298` | `+80` | `0` | `0` | `0` | `-40.0` | `3732.6 → 3542.6` | **`-190.0 (-5.09%)`** *(st)* |
| `enc_stage_128_128_160_f_lt` (S1.5) | `256→256 (4w)` | `-64 / +64` | `+248` | `+32` | `0` | `0` | `0` | `-76.8` | `7133.0 → 6792.2` | **`-340.8 (-4.78%)`** |
| `dec_up_128_128_160_f_lt` (S1.5) | `240→240 (6w)` | `-64 / +64` | `+240` | `+32` | `0` | `0` | `0` | `-76.8` | `6362.0 → 6013.2` | **`-348.8 (-5.48%)`** |
| `dec_dfn_128_128_f_lt` (S1.5) | `192→192 (8w)` | `-64 / +64` | `+300` | `+32` | `0` | `0` | `0` | `-76.8` | `6336.6 → 6047.8` | **`-288.8 (-4.56%)`** |

*(All `FLOW=1` `_fl_lt` variants also verified `scratch == 0` on `gfx1201` & `gfx1200`: `enc_stage_96_128_128_fl_lt` `256V/5w -160.2 cyc`, `enc_128_fl_lt` `256V/4w -334.8`, `dec_up_128_fl_lt` `240V/6w -341.8`, `dec_dfn_128_fl_lt` `192V/8w -232.8`.)*

---

## 8. Cumulative Verification Summary (`0b47c8a`)

- **Cumulative 4K & 1080p `3×ABBA` vs Stage 0.1 (`a8b4544`, measured `#56`)**:
  - **4K `Fast=2`**: `9,670.26 → 9,496.60 µs` (**`-176.88 µs` med / `-181.04 ± 19.36 µs` mean, `6/6`**, `max_dev=0.14%/0.40%`)
  - **4K `New=1`**: `10,082.10 → 10,015.15 µs` (**`-63.35 µs` med / `-64.29 ± 14.85 µs` mean, `6/6`**, `max_dev=0.15%/0.19%`)
  - **1080p `Fast=2`**: `2,530.26 → 2,497.00 µs` (**`-33.20 µs` med / `-34.91 ± 3.89 µs` mean, `6/6`**, `max_dev=0.07%/0.27%`)
  - **1080p `New=1`**: `2,699.22 → 2,684.96 µs` (**`-14.08 µs` med / `-14.39 ± 3.32 µs` mean, `6/6`**, `max_dev=0.06%/0.15%`)
- **Direct Cumulative 4K & 1080p `3×ABBA` vs Frozen `build/s2-5-accepted/` (`7a12109`, directly measured `#70`, `24/24` unanimous wins, `max_dev <= 0.22%`, RX 9070 XT `2613–2627 MHz GFX / 2505 MHz MEM / 96.0–97.0% busy / 73.5–74.0 W`, sanity hash/RGB verified)**:

| Mode / Res | `7a12109` → `0b47c8a` (µs) | Paired Med Δ | Paired Mean ± SD | Pct Δ | Wins | `max_dev` |
|---|---:|---:|---:|---:|---:|---:|
| **4K `Fast=2`** | `9,873.80 → 9,503.82` | **`-370.78 µs`** | **`-369.57 ± 23.02`** | **`-3.75%`** | **6/6** | `0.22%/0.20%` |
| **4K `New=1`** | `10,336.40 → 10,021.75` | **`-317.90 µs`** | **`-311.32 ± 16.34`** | **`-3.08%`** | **6/6** | `0.20%/0.13%` |
| **1080p `Fast=2`** | `2,580.52 → 2,492.88` | **`-87.64 µs`** | **`-87.43 ± 3.28`** | **`-3.40%`** | **6/6** | `0.11%/0.12%` |
| **1080p `New=1`** | `2,754.42 → 2,684.46` | **`-68.96 µs`** | **`-68.27 ± 2.86`** | **`-2.50%`** | **6/6** | `0.17%/0.08%` |

*(Note: Direct cumulative `0b47c8a vs 7a12109` does not yet include Probe #2 `649963b`'s additional `-31.88 µs` 4K `Fast=2` / `-23.85 µs` 4K `New=1` lossless win, which landed on `wave-f @ 649963b`.)*
- **47-Frame Anchor #2 vs RTX 5090 `310.9.1.0` (`0` NF, `0` LLPC, `0` scratch, `76/76 + 44/44` input hashes, `4,800` ACO hits)**:
  - **`exp-new1`**: **`49.1638 dB`** (`mean Δ = -0.0339 >= -0.05`, `worst = -0.1324 >= -0.15`) — **PASS**
  - **`exp-fast2`**: **`48.3288 dB`** (`mean Δ = -0.1094 >= -0.15`, `worst = -0.2517 >= -0.40`) — **PASS**
- **32-Frame Streaming Flicker & 3-Frame HDR Overflow**:
  - `exp-new1`: Flicker **4/4 PASS**; HDR **4/4 (12/12) PASS** (`0` NF, min recovery `Reinhard 61.22 dB >= 35`, max `p99_rel 2.29% <= 5%`).
  - `exp-fast2`: Flicker **4/4 PASS**; HDR **4/4 (12/12) PASS** (`0` NF, min recovery `Reinhard 63.73 dB >= 35`, max `p99_rel 1.63% <= 5%`).
- **`gfx1200` Offline Build & Static Gates**: `106+106` `spirv-val`, `0` `shaders-gfx11` FP8 leaks, `23/23` `test_aco_build_policy.py`, `test_pal_binary` PASS on `100/100` `gfx1201` + `100/100` `gfx1200` (`4` w64, **`0` scratch**), **`0` residual `.bin`/`.rgba16f` pixel dumps across all `<EVAL_ROOT>/s4-*` run-ids** verified.

---

## 9. Appendix: Concluded `310.9.1.0` Offline Facts & Next-Round Deferred Queue

### 9.1 Concluded `nvngx_dlssd.dll 310.9.1.0` Weight-Structure Facts (Closed — Do Not Re-Probe)
1. **`C=64` & `C=96` Relative-Position Attention Bias Symmetry**: Across **all 18 heads** (`6` heads at `C=64` + `12` heads at `C=96`), `b.bias` satisfies **`b.bias = FP16((A + A^T) * sqrt(2))` bit-exact symmetric (`max_asym = 0`)**, proving that attention score matrices `S = Q Q^T + b.bias` are strictly symmetric at `C=64` and `C=96` (enabling future lossless `W2` single-wave symmetry reuse).
2. **`C=64` & `C=96` `in_a` Rank Audit (`LT_Q16` Closed)**: Across **all 18 heads**, the top-16 singular-value energy fraction of `in_a` spans **`72.95%–94.42%` (`< 98%` threshold on 18/18 heads)** — proving `C=64`/`C=96` query projections are NOT rank-16 compressible. **`LT_Q16` on `C=64/96` is permanently closed.**

### 9.2 Strictly Deferred Next-Round Queue (Not Mixed Into Wave F FP8 Surgery)
1. **`dec_head_32_64` `fc2` dead-output trim**: Prune `14` dead output channels on `dec_head` (`fc2` outputs only 18 live channels out of 32) — lossless `0-ULP` candidate.
2. **`W2` (`C=64`/`C=96`) single-wave symmetry reuse**: Exploit bit-exact symmetric `b.bias` (`S = S^T`) within each `W2` subgroup's 2 token tiles (`ra, rb`) to halve cross-tile `QK` compute (`0-ULP` lossless).
3. **`DFN` 3-row dot replacement**: Replace the remaining `8` (`C=64`/`C=128`) and `12` (`C=96`) FP16 WMMAs of the 3-row RGB DFN head with direct dot products (would take `enc1`, `enc2`, `dec1_1`, `dec2_1` to `0` FP16 WMMAs!).
4. **Activation round-trip fusion bonuses** (`openrr-fp8-advice.md §1.4, §3.2`):
   - `enc_stage_64_64_96` `ENC_MERGE_IN`: quantize `y00..y13` directly from `QC8 mi00..mi13` (`-64 v_cvt_f32_f16`, single rounding).
   - `DEC_UP` (`C=64/96/128`, no DFN): fuse `W2_RES8` (`QC8 m`) + `ls2` directly into `XOUTQ` (`-128..-192 v_cvt`, single rounding).
   - `W2` `RESID1` (`QC8 c`) + `W2_XQ8` (`LT_XQ_F32`): fuse `ls1` residual straight into `x8a/x8b` (`-64..-96 v_cvt_f32_f16`).
5. ~~**Cleanup before promoting `exp/wave-f-fp8-surgery @ 0b47c8a`**~~: **COMPLETED & PROMOTED** — see **§10** below (`wave-f @ a5b173c`, `build/s4-accepted/`).

---

## 10. Final Promotion & Combined Mainline Sign-Off (`wave-f @ a5b173c`, `build/s4-accepted/`)

Promoted `exp/wave-f-fp8-surgery @ 0b47c8a` cleanly onto `wave-f @ 822c242` (preserving `649963b` Probe #2 lossless `LT_W1_ELO_LDS=1` on all three `C=32` kernels), stripped all losing ablation branches (`LT_W2_WOUT8={1,2,3}` and `LT_W4_WOUT8=3`, leaving boolean `LT_W2_WOUT8=1` and `LT_W4_WOUT8=1` with `#error` guards), and verified end-to-end in an isolated worktree before fast-forwarding `wave-f` to **`a5b173c`** and atomically archiving **`build/s4-accepted/`** (`build/s2-5-accepted/`, `build/s3-accepted/`, and `build/mesa-comparison/` 100% untouched).

### 10.1 Promoted Artifact SHA-256 & Offline / Static Parity (`gfx1201` + Offline `gfx1200`)
- **Code Commit**: `wave-f @ a5b173c` (`perf(fp8): promote Stage 0.2 + Cell 4 tiled W_out FP8 onto wave-f (clean production)`)
- **`build/s4-accepted/` SHA-256**:
  - `openrr-amd.asi`: `970970cd47e0426eef69fbf0225de1b6fccca57a405a17313c512926804a009d` (`2,263,704 B`, `2` exports, `75` lazy Vulkan entry points)
  - `gfx1201 manifest.json`: `ac0247160f341b430190ea358006d54e371f68766f028231842514b775d99912` (`100` records, `0` failures, `0` scratch, `4` Wave64 `post` kernels)
  - `gfx1200 manifest.json` *(offline-build-only)*: `05d4791331361bef2eb498879e78220ee1fdf567a65273a50afa7b7ec4fabdd4` (`100` records, `0` failures, `0` scratch, `4` Wave64 `post` kernels)
- **Zero-Regression Static & Exact `code_hash` Parity**:
  - `106/106` `shaders/*.spv` + `106/106` `shaders-gfx11/*.spv` `spirv-val` PASS; `0` FP8 leaks in `shaders-gfx11` (all `100` pre-existing gfx11 `.spv` files byte-identical to `s3-accepted`, plus the `6` newly declared `C=64/96 _lx` stems).
  - `test_aco_build_policy.py` PASS (`OK`); `test_pal_binary` PASS on `400` prologue simulations + all `100/100` `gfx1201` + all `100/100` `gfx1200` `.nrp` records.
  - **100/100 `gfx1201` and 100/100 `gfx1200` `code_hash` exact union match**: **`79/100`** byte-identical to `s3-accepted (649963b)` + **`21/100`** byte-identical to `0b47c8a` + **`0`** unexpected diffs (confirming dead-branch stripping changed zero GPU instructions).

### 10.2 RX 9070 XT (`gfx1201`) Combined Verification (`C:\work\wave-f-eval\s4-promote-wave-f\`)
- **Units (`test_asi_units.exe`)**: Probe (`OPENRR_ACO_PROBE=1`, `16.08 s`) + Full (`48.99 s`, including 16-stage `UT8_OUT` readback) — **PASS**.
- **3-Way `0-ULP` Parity (`4K w6/f8 + 4 DRS = 14 frames` each, `aco-strict`)**:
  - `Legacy=0` vs frozen `s2-5-accepted (7a12109)`: **`14/14`, `max_ulp=0`, `100% exact`, `0 NF`** — **PASS**.
  - `New=1` vs locked `0b47c8a`: **`14/14`, `max_ulp=0`, `100% exact`, `0 NF`** — **PASS**.
  - `Fast=2` vs locked `0b47c8a`: **`14/14`, `max_ulp=0`, `100% exact`, `0 NF`** — **PASS**.
- **Byte-Exact VRAM (`g0_vram_probe.exe` vs `s3-accepted`)**: Both `New=1` and `Fast=2` **`+268,288 B` steady / `+268,288 B` peak / `+268,288 B` DRS** (`+0.2559 MiB` static weights, **`+0 B`** dynamic/DRS) — **PASS**.
- **47-Frame Anchor #2 vs RTX 5090 `310.9.1.0`** (`0 NF`, `0 LLPC`, `0 scratch`, `4,800` ACO hits each):
  - **`New=1` (`fast-aco`)**: **`49.1638 dB`** (`Δ = -0.0339 >= -0.05`, worst `-0.1324 >= -0.15` on `v2_motion/Q_S2_4k_perf/f000`) — **PASS**.
  - **`Fast=2` (`exp-aco`)**: **`48.3288 dB`** (`Δ = -0.1094 >= -0.15`, worst `-0.2517 >= -0.40` on `v1/Q_S0_1080p_dlaa/f031`) — **PASS**.
- **32-Frame Streaming Flicker & 3-Frame HDR Overflow**:
  - Flicker vs `s4-flicker-ref-cache`: `New=1` **`4/4` PASS (`0 NF`)**, `Fast=2` **`4/4` PASS (`0 NF`)**.
  - HDR 3-frame stress: `Legacy=0` (`pat0_1080p` + `pat0_4k`) **`diffs=[0,0,0]` (`100% exact`)**; `New=1` **`4/4` PASS** (`0 NF`, recovery `Reinhard 61.22–70.42 dB`, `p99 0.73–2.29%`); `Fast=2` **`4/4` PASS** (`0 NF`, recovery `Reinhard 63.73–68.19 dB`, `p99 0.99–1.63%`).
- **Quiet Sustained `3×ABBA` (`ONR_RR_STAMPS` unset, no RGP, `48/48` unanimous wins, `p95` improving in lockstep across all 8 blocks)**:

| Comparison (`RX 9070 XT gfx1201`) | Base Med (µs) | `a5b173c` Med (µs) | Paired Med Δ (%) | Paired Mean ± CI95 (µs) | Wins | `p95` Med Δ (µs) | `max_dev` |
|---|---:|---:|---:|---:|:---:|---:|---:|
| **4K `New=1` vs `s3-accepted` (`649963b`)** | `10,074.40` | **`10,015.55`** | **`-62.40` (`-0.62%`)** | `-60.79 ± 16.60` | **6/6** | `-56.95` | `0.179%` |
| **4K `Fast=2` vs `s3-accepted` (`649963b`)** | `9,665.70` | **`9,489.14`** | **`-180.66` (`-1.87%`)** | `-181.46 ± 9.56` | **6/6** | `-179.68` | `0.198%` |
| **4K `New=1` vs `s2-5-accepted` (`7a12109`)** | `10,364.60` | **`10,045.55`** | **`-320.10` (`-3.09%`)** | `-319.42 ± 20.47` | **6/6** | `-323.85` | `0.329%` |
| **4K `Fast=2` vs `s2-5-accepted` (`7a12109`)** | `9,937.60` | **`9,542.72`** | **`-410.32` (`-4.13%`)** | `-407.02 ± 14.78` | **6/6** | `-417.49` | `0.342%` |
| **1080p `New=1` vs `s3-accepted` (`649963b`)** | `2,699.32` | **`2,684.20`** | **`-17.30` (`-0.64%`)** | `-17.20 ± 2.31` | **6/6** | `-19.10` | `0.265%` |
| **1080p `Fast=2` vs `s3-accepted` (`649963b`)** | `2,535.64` | **`2,495.30`** | **`-39.78` (`-1.57%`)** | `-39.26 ± 2.36` | **6/6** | `-37.72` | `0.148%` |
| **1080p `New=1` vs `s2-5-accepted` (`7a12109`)** | `2,758.80` | **`2,684.28`** | **`-74.76` (`-2.71%`)** | `-74.07 ± 3.29` | **6/6** | `-75.34` | `0.203%` |
| **1080p `Fast=2` vs `s2-5-accepted` (`7a12109`)** | `2,592.96` | **`2,494.34`** | **`-97.76` (`-3.77%`)** | `-98.05 ± 2.65` | **6/6** | `-99.24` | `0.144%` |

*(Pixel dumps cleaned to `0` `.bin`/`.rgba16f` remaining. Hardware sign-off strictly covers RX 9070 XT `gfx1201`; `gfx1200` is signed off offline-build-only.)*
