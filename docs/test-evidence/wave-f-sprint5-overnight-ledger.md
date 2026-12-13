# Wave F Sprint 5 — All-In Overnight Engineering & Acceptance Ledger

- **Base Parent**: `OpenRR asi-plugin @ 7d38831` (`v0.1.7.1plus3`, Mesa 26.3.0 ACO precompiled `gfx1201`/`gfx1200`, `310.9.1.0` weights)
- **Final Integrated Branch**: `wave-f-sprint5-sweep` (code HEAD `d78ba9c`, 7 lossless commits stacked cleanly on `7d38831`, 14 files `+434/-59`, **100% 0-ULP bit-exact to `7d38831` across ALL 3 tiers: `Legacy=0`, `New=1`, `Fast=2`**)
- **Target Hardware**: AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, 16 GiB VRAM, Adrenalin 26.11.2, Windows 11 + WSL2)
- **Independent Audit Sign-Off**: `@verifier` **`PASS_FINAL_SWEEP`** (#176) + Track F **`F1 VERIFIED_NO_GO` (RRA `BLOCKED_ENV`) / `F2 PASS`** (#190)
- **Staged Final Artifacts**:
  - Candidate (`d78ba9c`): `C:\work\wave-f-eval\s5-stage2-sweep\final_stage` (`openrr-amd.asi` `93312ccb84506980`, `gfx1201` `ebb51a7a46e98df3`, `gfx1200` `bdd367a446538abb`)
  - Exact Same-Parent Baseline (`7d38831`): `C:\work\wave-f-eval\s5-stage2-sweep\base_stage_7d38831` (`openrr-amd.asi` `48d30f50084759db`, `gfx1201` `f23c3050524d9974`, `gfx1200` `733abb601f5b667e`)
  - Evaluation Root & Reports: `C:\work\wave-f-eval\s5-stage2-sweep\` (`final_reports/` mirror of all 3 evidence markdown files)
  - Companion Evidence Reports:
    - `docs/test-evidence/wave-g6-mc-rtmlas-gate.md` (`F1 G-6` MC RTX RT-MLAS Gate)
    - `docs/test-evidence/wave-f-sprint5-f2-live-game-regression.md` (`F2` Same-Parent Live-Game Regression & Multimodal Visual Check)

---

## 1. Master Terminal-State Summary (Tracks A–F)

| Track / Item | Owner | Branch & Commit | Standalone Result (vs `7d38831`) | Audit | Final Disposition |
|---|---|---|---|---|---|
| **A1** (`dec_head` dead-channel skip) | `w1-dead-dfn` | `exp/s5-a1-dead-ch @ 668b799` | 4K `New=1 +17.60 µs (1/6)`, `Fast=2 +25.66 µs (0/6)` (FP8 WMMA 8-cyc floor) | `#46` | **`VERIFIED_NO_GO`** |
| **A2** (`W2` cross-wave `LT_W2_SYM=2`) | `w2-sym-cvt` | `exp/s5-a2-lt-sym-step2 @ a1a1d47` | **0-ULP**; 4K `New=1 -51.85 µs (6/6)`, `Fast=2 -41.24 µs (6/6)` | `#113` | **`MERGED`** (`66e4b66`, dead `SYM=1` pruned) |
| **A3-enc0** (`enc0` 3-row `LT_DFN_DOT2=1`) | `w1-dead-dfn` | `exp/s5-a3-dfn-dot2 @ 2a7c385` | Lossy (`New=1` 47f `49.1643 dB` worst `-0.1443 dB`); 4K `New=1 -7.85 µs (5/6)`, `Fast=2 -5.12 µs (4/6)` | `#104` | **`EXP_PASS` (Ejected in Stage 2)** — regressed on Phase A (`+13.50/+3.00 µs`) |
| **A3-rollout** (`enc1+enc2` + `dec1_1/dec2_1`) | `w1-dead-dfn` | `exp/s5-a3-dfn-rollout @ 3d82bab` | 4K `New=1 +16.95 µs (0/6)`, `Fast=2 +9.40 µs (0/6)` (2-tile reuse / 4-row floor) | `#104` | **`VERIFIED_NO_GO`** |
| **A4-sub2-lx** (`dec_up_64/96` `_lx` `LT_XOUT_F32=1`) | `w2-sym-cvt` | `exp/s5-a4-direct-cvt @ 7b605a1` | `Legacy=0`/`New=1` 0-ULP; `Fast=2` 47f `48.3321 dB (+0.0033)`, 4K `Fast=2 -2.80 µs (4/6)` | `#145` | **`EXP_PASS` (Ejected in Stage 2)** — flat/regressed on Phase A (`+5.50 µs 2/6`) |
| **A4-sub1 / sub2-lt / sub3** | `w2-sym-cvt` | `exp/s5-a4-direct-cvt-all3 @ 0ab961f` | Sub1: `0` code change (NIR folds); Sub2 `_lt`: breaches `New=1` worst `-0.1507 < -0.15 dB`; Sub3: `Fast=2 +13.00 µs (1/6)` | `#145` | **`VERIFIED_NO_GO`** |
| **B1** (`enc0_attr` 16×8 + 720 B LDS 3×3 depth) | `w3-mem-oi` | `exp/s5-b1-attr-lds @ 15c6b7c` | **0-ULP**; 4K `New=1 -33.50 µs (6/6)`, `Fast=2 -25.50 µs (6/6)` | `#39` | **`MERGED`** (`5c7d786`, unused `D9=2/3` trimmed) |
| **B2b** (`post` drop `ls_bc[513]` -> const cache) | `w3-mem-oi` | `exp/s5-b2-post-bc @ a4a7418` | **0-ULP**; `LDS 16208->8000 B`; 4K `New=1 -8.50 µs (6/6)`, `Fast=2 -13.50 µs (4/6)` | `#68` | **`MERGED`** (`9ce4193`, `LT_POST_HORNER` stripped) |
| **B2a** (`post` Horner analytical bicubic) | `w3-mem-oi` | `exp/s5-b2a-post-horner @ a352c0c` | Lossy (`56.3 dB`); 4K `New=1 -15.50 µs (6/6)`, **`Fast=2 +6.50 µs (0/6)`** (lost duel to B2b) | `#68` | **`VERIFIED_NO_GO`** |
| **B3-post** (`post` bottom-to-top `HB=8` swizzle) | `w3-mem-oi` | `exp/s5-b3-swz-post @ 08fef40` | **0-ULP**; 4K `New=1 -2.00 µs (3/6)`, `Fast=2 -24.50 µs (6/6)` | `#99` | **`MERGED`** (`71cf6eb`, dead `LT_W1_SWZ_HB` omitted) |
| **B3-attr** (`enc0_attr` 8×8 `HB=8` swizzle) | `w3-mem-oi` | `exp/s5-b3-swz-attr @ fca2d1d` | **0-ULP**; 4K `New=1 -12.50 µs (5/6)`, `Fast=2 -22.50 µs (6/6)` | `#99` | **`EXP_PASS` (Ejected in Stage 2)** — regressed on B1 16×8 (`+14.00/+19.00 µs`) |
| **B3-w1** (`W1` 2D `HB=8` window swizzle) | `w3-mem-oi` | `exp/s5-b3-swz-w1 @ c1512c8` | **0-ULP**; 4K `New=1 -2.50 µs (3/6)`, **`Fast=2 +13.50 µs (0/6)`** | `#99` | **`VERIFIED_NO_GO`** |
| **C1** (gate in-capacity DRS `log_vram`) | `w4-low-scan` | `exp/s5-c1-drs-vram @ bf23eb6` | **0-ULP** (0-byte shader delta); DRS host `Record()` `New=1 -43.95 µs (6/6)`, `Fast=2 -48.70 µs (6/6)`, `p99 -122/-144 µs` | `#51` | **`MERGED`** (`ad32fad`) |
| **C2-i** (`enc0_attr` `LT_ATTR_SAME` / `CL`) | `w4-low-scan` | `exp/s5-c2i-attr-same-cl @ 099514f` / `exp/s5-c2i-attr-same @ 2af22c1` | Still win (`-7.8/-12.7 µs`), but regressed `smooth-motion` (`+4.46/+0.58 µs`) & `worst-case` (`+2.88/+11.02 µs 0/6`) | `#132` | **`VERIFIED_NO_GO`** |
| **C2-ii** (`post` `LT_POST_STILL` whole-wave fast path) | `w4-low-scan` | `exp/s5-c2ii-post-still @ 0c7905b` | **0-ULP**; still `New=1 -7.16 µs (6/6)`, `Fast=2 -12.70 µs (5/6)`; worst-case `New=1 -3.88 µs`, `Fast=2 -0.46 µs` | `#78` | **`MERGED`** (`7fa9ca8`) |
| **C2-iii** (`enc0` zero-VRAM `K=32` reset fast path) | `w4-low-scan` | `exp/s5-c2iii-enc0-reset-k32 @ e1a1eab` | **0-ULP**, `+0 B` VRAM; `reset=1` event `New=1 -131.82 µs (6/6)`, `Fast=2 -130.58 µs (6/6)` | `#140` | **`MERGED`** (`d78ba9c`, `strip_defs` hardened, steady `reset=0` verified neutral) |
| **D1** (`D1a` MLP dead-neuron + `D1b` L2–L5 padding scan) | `w4-low-scan` | Offline CPU scan (`C:\work\wave-f-eval\s5-w4-d1-scan\`) | `0/6,464` dead neurons (`6/6,464` = 0.093% zombies); L2–L5 dead windows `0.000%` (4K Qual) / `0.096%` mean (`0.260%` max) DRS | `#19` | **`VERIFIED_NO_GO`** |
| **E1** (cross-kernel `dec0_0 -> dec0_1` tile fusion) | `w5-arch-rd` | `exp/s5-e1-tile-fusion @ 36e98d4` | **0-ULP** (`7/8` cases); unanimous `0/18` regression (`+18.50 / +21.00 / +23.00 µs`), `36 KB` exec overflows 32 KiB L0I | `#117` | **`VERIFIED_NO_GO`** (isolated `exp/` archive) |
| **E2** (split-network alternating reprojection R&D) | `w5-arch-rd` | `exp/s5-e2-splitnet-reproj @ 4c01dd7` | `Fast=2` 47f `37.36 -> 39.93 dB` (`-8.40 dB` vs `7d38831`), `New=1 40.15 dB (-9.01 dB)`; analytical `-46.5%` amortized (14.6:1 cadence swing) | `#91` | **`EXP_PASS` (R&D archive only; `NO-GO` for prod/Turbo)** |
| **F1 (G-6)** (MC RTX `rtmlas` BLAS/TLAS Gate) | `w6-game-rtmlas` | `497f550` (`docs/test-evidence/wave-g6-mc-rtmlas-gate.md`) | `rd=24` RGP `api_type=32` median **`0.7963 ms`** (`<< 2.0 ms`), `PCIe=0.00 MB`, proc VRAM `9,068/15,419 MB`, PM `40.99 FPS` vs `rd=12` `43.35 FPS` (RRA Session 2 `BLOCKED_ENV`) | `#190` | **`VERIFIED_NO_GO`** *(for RX 9070 XT 16 GB at `rd=12..24`; RRA `BLOCKED_ENV`)* |
| **F2** (Same-Parent Live-Game Regression + Visual) | `w6-game-rtmlas` | `c18ffb6` (`docs/test-evidence/wave-f-sprint5-f2-live-game-regression.md`) | `d78ba9c` vs `7d38831`: Portal RTX `51.96->52.43 / 53.11->53.21 FPS`, MC RTX `49.05->49.27 / 50.04->50.21 FPS`, Godot `45/45` SHA-256 bit-exact on BOTH tiers, `12/12` `0` LLPC / `0` scr, `6/6` crops clean, `16/16` restored `[OK]` | `#190` | **`PASS`** |

---

## 2. Six-Item Anti-False-Reject Audit Table (All `VERIFIED_NO_GO` Items)

Every `VERIFIED_NO_GO` verdict was independently audited by `@verifier` against all 6 mandatory anti-false-reject gates before sign-off:

| Item (Audit) | (1) Real Kernel Hit & ACO Purity | (2) §7 Shader/ISA Tax | (3) Measurement Purity & Silicon Result | (4) Math / Impl Correctness | (5) Baseline & Hygiene | (6) Targeted Fix Round & Physical Root Cause |
|---|---|---|---|---|---|---|
| **A1** (`668b799`, `#46`) | `98/100` unchanged, `dec_head_32_64_f_{lt,lx}` hit `133+134` times ACO, `0` LLPC, `0` scr, `0` gfx11 FP8 leaks | `192V/8w`, `512B LDS` (`0` occ gain; `BB13` sets peak VGPR), `dfp8W=-4`, `dVALU=+47/+51`, `PredCyc +21.4/+25.4` | Probe-free `3×ABBA` `max_dev 0.111–0.208%`: `New=1 +17.60 µs (1/6)`, `Fast=2 +25.66 µs (0/6)` | Zero bugs: 47f `New=1 49.1671 dB` / `Fast=2 48.3257 dB`, 32f flicker `4/4+4/4`, 3f HDR `4/4+4/4`, `Legacy=0` 0-ULP, units PASS | Exact `7d38831`, `0` dumps | Offline FP32 VOPD worse (`+35.8/+42.8` PredCyc). **Physical floor**: post-Sprint 4 `LT_MLP8` runs `fc2` on 8-cyc FP8 WMMA (`36 cyc/iter`), while 2 live rows × 64 tok × 16 K = `64 MAC/lane` hits the `32 cyc/iter` GFX12 VALU floor before `+16` `f32->f16` cvt & weight loads. |
| **A3-rollout + `dec1_1/dec2_1`** (`3d82bab`, `#104`) | `94/100` unchanged, 6 target `spv_hash` hit ACO, `0` LLPC, `0` scr (`gfx1201`/`gfx1200`), `0` gfx11 leaks | W2 `enc1`/`enc2` only 2 tiles/lane (`+24/+36 ds_read_b64` > `-32/-48` MAC cyc); `dec_dfn` has 4 live rows (25% = VALU ceiling) | Hot probe-free `3×ABBA` `max_dev 0.087–0.156%`: `New=1 +16.95 µs (0/6)`, `Fast=2 +9.40 µs (0/6)` | `Legacy=0` 0-ULP & HDR `4/4+4/4` PASS (0 impl bug) | Exact `7d38831`, fresh `rc=0` JSONs, `0` dumps | Zero-LDS & packed-add variants worse offline. **Physical floor**: W2 2-tile reuse cannot amortize LDS staging (unlike W1 4-tile `enc0`), and 4-row `dec_dfn` equals the FP16 WMMA break-even before LDS. |
| **A4-sub1 / sub2-lt / sub3** (`0ab961f`, `#145`) | Sub1: `0` `code_hash` change (`gfx1201`/`gfx1200`); Sub2 `_lt` & Sub3: `6` W2 `_lx` hit `84` times ACO, `0` LLPC, `0` scr | Sub1: `PredCyc 0.0`; Sub3: `-32..-150` static VALU cyc, `0` scr, but keeps 8-VGPR FP32 `c0n/c1n` live mid-kernel | Sub2 `_lt`: `-2.05 µs` but breaches `New=1` redline; Sub3 (`dev 0.224%/0.126%`): `Fast=2 +13.00 µs (1/6)` | `Legacy=0` 0-ULP, `Fast=2` `nf=0`, Sub2 `_lt` worst `-0.1507 < -0.15 dB` (`P00_baseline_s1_g0/f015`) | Exact `7d38831`, `0` dumps | Targeted fix (`7b605a1`) cleanly scoped Sub2 to `_lx`-only (`EXP_PASS`). **Root causes**: NIR `precision=native` already folds Sub1; Sub2 `_lt` breaks C0 redline; Sub3 disrupts ACO `RESID1 -> MLP8` `fc1` prefetch/MLP scheduling. |
| **B2a** (`a352c0c`, `#68`) | `98/100` unchanged, Wave64 `post_f_{lt,lx}` (`b78c4ef1`/`af93d769`) hit ACO, `0` LLPC, `0` scr, `0` gfx11 leaks | `LDS 8000 B`, `VALU +77`, `0` writing tax | Probe-free `3×ABBA` `max_dev 0.06–0.14%`: `New=1 -15.50 µs (6/6)` but **`Fast=2 +6.50 µs (0/6)`** (`+20 µs` behind B2b) | Verified against `engine.cpp:67-86` (`bicubic_table()` uses 8-bit quantized least-squares Catmull-Rom -> lossy `56.3 dB`, `0 NF`) | Exact `7d38831`, `0` dumps | Lossless constant-cache duel winner `B2b` (`a4a7418`) beats B2a on `Fast=2` by `20 µs` while preserving `0-ULP`. **Root cause**: 8 KB `pc.bicubic` hits L0/L1 cheaply on `Fast=2` (`LT_POST_CUM=0.80`), so `+77` VALU regresses. |
| **B3-w1** (`c1512c8`, `#99`) | `94/100` unchanged, 6 W1 `_lt/_lx` hit ACO, `0` LLPC, `0` scr, `0` gfx11 leaks | `192V`, `0` scr, `0` writing tax | Probe-free `3×ABBA` `max_dev 0.11–0.14%`: `New=1 -2.50 µs (3/6)` flat, **`Fast=2 +13.50 µs (0/6)`** | `2/2` `4k_m1/m2` `100% 0-ULP` | Exact `7d38831`, `0` dumps | Same `HB=8` swizzle succeeded on `post` (`B3-post`), proving implementation soundness. **Root cause**: W1 windows are already `8×8` 2D blocks; banding breaks row-major streaming & L2 locality. |
| **C2-i** (`099514f` -> `2af22c1`, `#132`) | `96/100` unchanged, 4 `enc0_attr*` `_lt/_lx` hit `656` times ACO, `16,519` ACO / `0` LLPC / `0` scr | R1: `96V/0scr, +1152B, +96 VALU, +15 TRANS, +13 cbranch`; Fix R1: `96V/0scr, +548B, +21 VALU, +0 TRANS, +4 cbranch, +11 s_wait` | Probe-free `3×ABBA` (`dev 0.060–0.295%`): R1 `smooth +4.90/+8.06 µs`, `worst +1.70/+3.10 µs`; Fix R1 `still -7.84/-12.72 µs`, but `smooth +4.46 (1/6) / +0.58 (2/6)` & `worst +2.88 (3/6) / +11.02 µs (0/6)` | 0 impl bug; `m0/m1/m2` steady `100% 0-ULP` (`m1/m2` DRS `56.3/55.8 dB, nf=0` from un-`precise` `BLEND4` scheduling) | Exact `7d38831`, `0` dumps, all PIDs exited | Targeted Fix R1 (`2af22c1`) stripped `LT_ATTR_CL` and unrolled 4-branch `SAME` (`+0 TRANS`). **Root cause**: Wave32 `enc0_attr` already hides its 4 L0/L1-cached `bl_10` loads behind `enc_log` ALU; any conditional skip adds `s_wait +11` serialization on dynamic frames. |
| **D1** (`D1a`+`D1b`, `#19`) | Verified exact `310.9.1.0` weight-blob SHA-256 `c7a2361f...`; 18 MLP rows + 20 cases + 3×51 DRS sweeps verified | **N/A** (pure CPU offline scan, `0` shader changes) | **N/A** for GPU clock/busy thresholds (deterministic CPU scan on 6 disjoint synthetic PBR scenes, `0/47` Anchor #2 overlap, 128×128 vs 256×256 cross-check) | Independently recomputed D1b formulas vs `engine.cpp` & `onr_block_w1.glsl` (`100.00%` exact); true 17-MLP hidden total = **6,464** (`0` dead, `6` = 0.093% zombies) | Exact `7d38831` & `310.9.1.0`, `0` GPU used | Scaled 128->256 (resolved `enc5` dead `1->0`) and tested `dec0_1_live18` (`Drop-16` still `1.051%` rel-L2). **Root cause**: shallow MLPs lose `1.61–5.78%` rel-L2 on 16-neuron prune, GELU blocks SVD folding, and L2–L5 dead-window waste is `0.000%` (4K Qual) / `0.096%` mean DRS. |
| **E1** (`36e98d4`, `#117`) | `102/102` records (`gfx1201`/`gfx1200`), `0` scr, `108+108` SPVs, `0` gfx11 FP8 leaks; `5,130` ACO / `0` LLPC / `36/36` `dec0_fused` hits on B legs | `192V/8w`, `108S`, `4096 B LDS`, `0` scr, `+50/+63 VALU`, `6 gAt`, **`exec = 36,004 B _lt / 33,208 B _lx` (overflows 32 KiB L0I)** | Exclusive `gpu-slot-016-w5-e1r2`, probe-free `3×ABBA` `max_dev 0.064–0.262%`: unanimous **`0/18` regression** (`Fast=2 lin +18.50 µs +99 MB`, `New=1 lin +21.00 µs +99 MB`, `Fast=2 L2-ring +23.00 µs +1 MB`) | `ONR_E1_FUSED=2` `100% 0-ULP` on `7/8` cases (`test_asi_units` PASS); L2-ring ACO load-vs-`atomicAdd` ordering caveat documented (fix can only increase latency) | Exact `7d38831`, `0` dumps, `46/46` PIDs exited | Targeted Fix R1 (`36e98d4`) fixed `fast_layout` aliasing & restored `0-ULP`, confirming **`openrr-fp8-advice.md §6`**: `225 MiB / 2.54 ms = 13.8%` DRAM is already latency-hidden, while fusion overflows 32 KiB L0I + doubles live weight cache pressure + adds atomic/sync tax. |
| **F1 (`G-6`)** (`497f550`, `#190`) | `javaw.exe` PID `27280`, `3/3` ~280 MB `.rgp`, `marker_parse_errors=0`, strict `api_type=32` (`34–107` dispatches/frame), `mid_flight.png` live 4K MC RTX verified, `6/6` `rdna4-rt-layer` SHA-256 match | **N/A** (hardware RGP/PresentMon characterization gate, zero OpenRR shader changes) | `rd=24` (`5,494` sections, `InstancesAdded=1,569`): `build_wave_union_ms` = `0.8444 / 0.7629 / 0.7963 ms` -> **median `0.7963 ms`** (`crit_excl 0.7140 ms`, `2.74%` of frame; `2.51×` below `2.0 ms`, `3.77×` below `3.0 ms` GO); Zero-RDS PM `rd=24` `40.99 FPS` vs `rd=12` `43.35 FPS` | Exact merged GPU timeline union `[wave_t_min, wave_t_max]`, `api_type=32` verified (`copy_event_count=0`), `PCIe=0.00 MB`, proc VRAM `9,068/15,419 MB` (`>4.6 GiB` adapter headroom) | Pre-capture thresholds locked in `74eeca2`; 100% isolated MC gameDir & fresh world copy; `16/16` restored `[OK]`; `0` lingering PIDs | Targeted RRA ray-history-disabled retry confirmed `2/2` RDTS 1872 + Adrenalin 26.11.2 driver deadlock (`BLOCKED_ENV`). `VERIFIED_NO_GO` stands for RX 9070 XT 16 GB at `rd=12..24` (re-open only if extreme `rd>=32`/PBR packs cause `PCIe > 0 MB` paging or AMD fixes RRA). |

---

## 3. Stage 2 Incremental Stacking Ledger (`wave-f-sprint5-sweep`)

Every step was built with full dual-arch offline gates (`106+106` `spirv-val`, `0` gfx11 FP8 leaks, `9/9` Legacy=0 byte-identical, `gfx1201`/`gfx1200` `0` scratch, `200/200` `test_pal_binary`) and measured on silicon via probe-free `3×ABBA` (`warmup=128, frames=240, aco-strict`, `0` dumps) against the **immediately preceding accepted parent**, plus `0-ULP` parity against exact `7d38831`:

| Step | Candidate & Commit | Hygiene Applied | Parity vs `7d38831` | Marginal 4K `New=1` (`3×ABBA`) | Marginal 4K `Fast=2` (`3×ABBA`) | Specialized Workload / Quality Check | Verdict |
|---|---|---|---|---|---|---|---|
| **1** | `A2` (`66e4b66`) | Dead `LT_W2_SYM==1` pruned | `5/5` 0-ULP + 1-bit PASS | `10070.5 -> 10010.5 µs` (**`-56.50 µs`**, `6/6`, dev `0.14%/0.07%`) | `9535.0 -> 9487.0 µs` (**`-49.00 µs`**, `6/6`, dev `0.07%/0.03%`) | 0-ULP lossless | **KEEP** |
| **2** | `+B1` (`5c7d786`) | Unused `LT_ATTR_LDS_D9==2/3` trimmed | `5/5` 0-ULP + 1-bit PASS | `10013.0 -> 9983.5 µs` (**`-31.00 µs`**, `6/6`, dev `0.15%/0.17%`) | `9485.0 -> 9454.5 µs` (**`-34.50 µs`**, `6/6`, dev `0.06%/0.10%`) | 0-ULP lossless | **KEEP** |
| **3** | `+B3-post` (`71cf6eb`) | Dead `LT_W1_SWZ_HB` hook omitted | `5/5` 0-ULP + 1-bit PASS | `9980.5 -> 9968.0 µs` (**`-10.00 µs`**, `4/6`, dev `0.24%/0.11%`) | `9454.5 -> 9445.0 µs` (**`-11.00 µs`**, `4/6`, dev `0.08%/0.20%`) | 0-ULP lossless | **KEEP** |
| **4** | `+B3-attr` on B1 (`45b4704`) | Composed `HB=8` onto B1 `16×8` tiles | `5/5` 0-ULP + 1-bit PASS | `9935.0 -> 9951.0 µs` (**`+14.00 µs`**, `1/6`, dev `0.07%/0.14%`) | `9411.0 -> 9430.5 µs` (**`+19.00 µs`**, `0/6`, dev `0.10%/0.25%`) | B1 `16×8` already captures 2D locality; `HB=8` vertical jumps hurt `enc0` reverse handoff | **EJECT -> `EXP_PASS`** |
| **5** | `+B2b` (`9ce4193`) | Unused `LT_POST_HORNER` stripped | `5/5` 0-ULP + 1-bit PASS | `9973.0 -> 9944.5 µs` (**`-22.00 µs`**, `6/6`, dev `0.13%/0.10%`) | `9442.0 -> 9431.5 µs` (**`-10.00 µs`**, `5/6`, dev `0.05%/0.07%`) | Super-additive with `B3-post` (`LDS 16208->8000 B`) | **KEEP** |
| **6** | `+C2-ii` (`7fa9ca8`) | Composed cleanly with B2b+B3-post | `5/5` 0-ULP + 1-bit PASS | Worst: `9962.0 -> 9953.5 µs` (**`-7.00 µs`**, `5/6`, dev `0.06%/0.17%`) | Worst: `9431.0 -> 9433.5 µs` (`+2.50 µs` noise, `sd=6.59`) | Still-camera (`w4_bench`): `m1 -9.36 µs (5/6)`, `m2 -0.14 µs`, `hash_main=True` | **KEEP** |
| **7** | `+C1` (`ad32fad`) | 0-byte shader delta verified | `5/5` 0-ULP + 1-bit PASS | N/A (host-only, 0 shader delta) | N/A (host-only, 0 shader delta) | DRS host `Record()`: `m1 -27.05 µs (6/6)`, `m2 -28.30 µs (6/6)`, `log_vram 61->1` | **KEEP** |
| **8** | `+C2-iii` (`d78ba9c`) | `LT_ATTR_K32=1`/`LT_EMB_K32=1` added to `strip_defs` | `5/5` 0-ULP + 1-bit PASS | Steady `reset=0`: `9945.5 -> 9948.5 µs` (`+2.50 µs`, `3/6`, `sd=8.91`) — **neutral** | Steady `reset=0`: `9428.5 -> 9421.5 µs` (`-6.50 µs`, `4/6`, `sd=7.56`) — **neutral/better** | `reset=1` event (`w4_bench`): `m1 -105.34 µs (6/6)`, `m2 -102.50 µs (6/6)`, `hash_rst=True` | **KEEP** |
| **9** | `+A3-enc0` (`ff03124`) | Stacked on Phase A (`d78ba9c`) | `Legacy=0` 0-ULP PASS | `9943.0 -> 9956.0 µs` (**`+13.50 µs`**, **`0/6`**, dev `0.13%/0.19%`) | `9435.5 -> 9437.5 µs` (**`+3.00 µs`**, `2/6`, dev `0.07%/0.15%`) | 47f `New=1 49.1643 dB` (worst `-0.1443 dB`); regressed on top of `C2-iii` `enc0` | **EJECT -> `EXP_PASS`** |
| **10** | `+A4-sub2-lx` (`2838b90`) | Stacked on Phase A (`d78ba9c`) | `Legacy=0` & `New=1` 0-ULP PASS | N/A (`_lx`-only, `New=1` 0-byte unchanged) | `9431.0 -> 9433.0 µs` (**`+5.50 µs`**, `2/6`, mean `+2.00±15.47 µs`, dev `0.22%/0.15%`) | 47f `Fast=2 48.3321 dB`, `hdr3f 4/4`; no marginal gain on top of `A2` W2 codegen | **EJECT -> `EXP_PASS`** |

---

## 4. Phase C Final Acceptance (`wave-f-sprint5-sweep @ d78ba9c` vs Exact `7d38831` ASI Binary)

### 4.1 4-Preset × 2-Tier Silent `3×ABBA` Timing Matrix (`warmup=128, frames=240, aco-strict`, 0 dumps)

**48 / 48 paired wins (`6/6` on EVERY SINGLE preset × tier cell!)**

| Preset (Render -> Output) | Tier | Exact `7d38831` Med (µs) | `d78ba9c` Med (µs) | Paired Median Delta | Relative | Wins | Max Dev (Base / Cand) |
|---|---|---|---|---|---|---|---|
| **1080p Quality** (`1280×720 -> 1920×1080`) | `New=1` | `2677.0` | `2654.5` | **`-21.50 µs`** | **`-0.80%`** | **`6/6`** | `0.34% / 0.16%` |
| **1080p Quality** (`1280×720 -> 1920×1080`) | `Fast=2` | `2473.0` | `2454.5` | **`-18.50 µs`** | **`-0.75%`** | **`6/6`** | `0.20% / 0.18%` |
| **1440p Quality** (`1706×960 -> 2560×1440`) | `New=1` | `4574.5` | `4542.5` | **`-35.00 µs`** | **`-0.77%`** | **`6/6`** | `0.12% / 0.18%` |
| **1440p Quality** (`1706×960 -> 2560×1440`) | `Fast=2` | `4322.0` | `4294.5` | **`-22.00 µs`** | **`-0.51%`** | **`6/6`** | `0.54% / 0.26%` *(all 6 pairs `-19..-60 µs`)* |
| **4K Performance** (`1920×1080 -> 3840×2160`) | `New=1` | `6346.0` | `6291.5` | **`-56.00 µs`** | **`-0.88%`** | **`6/6`** | `0.16% / 0.17%` |
| **4K Performance** (`1920×1080 -> 3840×2160`) | `Fast=2` | `5956.5` | `5896.5` | **`-59.50 µs`** | **`-1.00%`** | **`6/6`** | `0.19% / 0.21%` |
| **4K Quality** (`2560×1440 -> 3840×2160`) | `New=1` | `10043.0` | **`9948.0`** | **`-97.00 µs`** | **`-0.97%`** | **`6/6`** | `0.09% / 0.14%` *(sub-10 ms achieved!)* |
| **4K Quality** (`2560×1440 -> 3840×2160`) | `Fast=2` | `9513.0` | **`9430.0`** | **`-86.00 µs`** | **`-0.90%`** | **`6/6`** | `0.19% / 0.06%` |

- **Additional Event-Frame & Still-Camera Wins (all 0-ULP)**:
  - `reset=1` event-frame (`C2-iii`): **`-105.34 µs` (`New=1`, `6/6`) / `-102.50 µs` (`Fast=2`, `6/6`)**
  - In-capacity DRS host `Record()` (`C1`): **`-27.05 µs` (`New=1`, `6/6`) / `-28.30 µs` (`Fast=2`, `6/6`)**, `log_vram` lines `61 -> 1`
  - Still-camera (`C2-ii` stacked on `B2b`+`B3-post`): **`-9.36 µs` (`New=1`, `5/6`)**

### 4.2 Hard Gates, Clause 5 Quality Reconciliation, VRAM & Offline Integrity

| Gate | Requirement | Measured Result (`d78ba9c` vs `7d38831` / C0) | Status |
|---|---|---|---|
| **Offline SPIR-V & gfx11 Isolation** | `106+106` `spirv-val`, `0` gfx11 FP8 leaks, `9/9` Legacy=0 unchanged | `106+106` PASS, `0` gfx11 FP8 leaks, `9/9` Legacy=0 byte-identical, `10` gfx11 SPVs cleanly updated (B1/B2b/B3-post/C2-ii) | **PASS** |
| **Dual-Arch ACO & Unit Tests** | `gfx1201`/`gfx1200` `0` scratch, `test_pal_binary` 200/200, 3 Python suites | `100+100` records `0` scratch, `200/200` `.nrp` PASS, `3/3` Python suites OK (`test_aco_build_policy`, `test_aco_records`, `test_package_release`) | **PASS** |
| **Runtime ACO Purity & Hits** | `0` non-unit LLPC, `0` `scratch!=0`, changed SPVs actually hit | `37,360` `compiler=ACO`, `0` non-unit LLPC, `0` `scratch!=0`, `20/22` changed SPVs hit `6,188` times (`2` unhit are `fl_lt`, `0` scr) | **PASS** |
| **Live Silicon Unit Tests** | `test_asi_units.exe` Probe + Full `rc=0` | `probe=0`, `full=0` ALL PASSED | **PASS** |
| **Exact-Byte VRAM (`g0_vram_probe`)** | `Δ = +0 B` steady & DRS | `New=1`: `829,725,136 B` (`Δ=+0 B`, DXGI `852,582,400 B`); `Fast=2`: `834,563,792 B` (`Δ=+0 B`, DXGI `857,825,280 B`) | **PASS** |
| **Bit-Exact 0-ULP Parity + 1-Bit Self-Test** | `11/11` core+odd/DRS+`6/6` holdouts + `7/7` HDR ovfl | **`11/11` `max_ulp=0, diff=0, nf=0`** + `1-bit` flip caught (`4k_m0`/`4k_m1`) + **`7/7` `wave_e_ovfl_stress` PASS** | **PASS** |
| **Clause 5 Re-Exec: `New=1` 47f / 32f / 3f HDR** | `mean >= 49.1476`, `worst >= -0.15`, flicker `4/4`, 3f HDR `4/4` | **`49.1638 dB`** (`-0.0339` vs C0, worst `-0.1324 >= -0.15`, **`0/47` SHA-256 diffs vs `7d38831`**), flicker `4/4` (`d_mc=0.0`), 3f HDR `4/4` PASS | **PASS** |
| **Clause 5 Re-Exec: `Fast=2` 47f / 32f / 3f HDR** | `mean >= 48.2882`, `worst >= -0.40`, flicker `4/4`, 3f HDR `4/4` | **`48.3288 dB`** (`-0.1094` vs C0, worst `-0.2517 >= -0.40`, **`0/47` SHA-256 diffs vs `7d38831`**), flicker `4/4` (`d_mc=0.0`), 3f HDR `4/4` PASS | **PASS** |
| **Hygiene** | `0` leftover dumps, `0` lingering PIDs | `0` `.bin`/`.rgba16f` dumps across `s5-stage2-sweep/`, `0` lingering PIDs | **PASS** |

---

## 5. Independent `exp/` Archive Index & Historical Reference

The following audited branches are preserved intact in the local git object store as independent archives (NOT merged into `wave-f-sprint5-sweep @ d78ba9c`):

| Branch & Commit | Status | Why Archived Separately |
|---|---|---|
| `exp/s5-b3-swz-attr @ fca2d1d` | `EXP_PASS` (0-ULP) | Standalone win (`-12.5/-22.5 µs` on 8×8 tiles), but regressed (`+14/+19 µs`) when stacked onto `B1` 16×8 LDS tiles. Valuable if `enc0_attr` ever reverts to 8×8. |
| `exp/s5-a3-dfn-dot2 @ 2a7c385` | `EXP_PASS` (lossy) | Standalone `enc0` `v_pk_fmac_f16` (`-7.85/-5.12 µs`, `New=1` worst `-0.1443 dB`), but regressed (`+13.5/+3.0 µs`) when stacked onto `C2-iii` `enc0` (`+5.46 KB` exec). |
| `exp/s5-a4-direct-cvt @ 7b605a1` | `EXP_PASS` (`_lx`-only) | Standalone `dec_up_64/96` direct `f32->fp8` (`-2.80 µs`, `+0.0033 dB` on `Fast=2`), but showed no marginal speedup (`+5.5 µs 2/6`) on top of `A2` (`LT_W2_SYM=2`). |
| `exp/s5-e1-tile-fusion @ 36e98d4` | `VERIFIED_NO_GO` (archive) | Full `dec0_0 -> dec0_1` fused prototype (`100% 0-ULP` on 7/8 cases), empirically confirming `openrr-fp8-advice.md §6` (`36 KB` L0I overflow, `0/18` regression). |
| `exp/s5-e2-splitnet-reproj @ 4c01dd7` | `EXP_PASS` (R&D archive) | Split-network alternating reprojection prototype + ablation + 6 lossless crop PNGs (`39.93 dB` Fast=2, `-8.40 dB` vs `7d38831`); `NO-GO` for production/Turbo. |
| `02cfafd` (`WP-C4b`, historical ref) | Historical full-package ref | Reference only for Track F2 end-to-end UX comparison; **NEVER** mixed into same-parent attribution against `7d38831` -> `d78ba9c`. |

---

## 6. Track F (`F1 G-6` MC RTX `rtmlas` Gate & `F2` Live-Game Regression) — *[COMPLETE & AUDITED `#189`/`#190`]*

### 6.1 `F1 (G-6)` — MC RTX `rtmlas` BLAS/TLAS Gate (`docs/test-evidence/wave-g6-mc-rtmlas-gate.md`) -> **`VERIFIED_NO_GO`** *(RRA Session 2 `BLOCKED_ENV`)*

- **Pre-Capture Locked Thresholds (`74eeca2`)**: Median `vkCmdBuildAccelerationStructuresKHR` (`api_type ∈ {32, 33}`) `build_wave_union_ms` across `N >= 3` verified dynamic traversal frames (`>= 3.0 ms` or VRAM overshoot/paging -> `GO`; `[2.0, 3.0)` -> `INCONCLUSIVE`; `< 2.0 ms` + zero VRAM pressure -> `VERIFIED_NO_GO`).
- **Session 1 (RGP `-m profiling`, strict `api_type=32`, `marker_parse_errors=0` on 8/8 `.rgp`)**:
  - **`rd=24, sim=16` dynamic spectator flight** (`javaw.exe` PID `27280`, `5,494` chunk sections, `1,737` columns, `InstancesAdded=1,569`, `Removed=1,921`, `34–107` `api_type=32` dispatches/frame, `copy_event_count=0`): `build_wave_union_ms = 0.8444 / 0.7629 / 0.7963 ms` -> **median `0.7963 ms` (`2.74%` of 29.04 ms frame; `crit_excl` median `0.7140 ms` / `2.46%`)** — `2.51×` below `2.0 ms` NO-GO and `3.77×` below `3.0 ms` GO!
  - **VRAM & PCIe**: RGP SPM **`PCIe = 0.00 MB`** (`sum=0.0, max=0.0`), process VRAM **`9,068 MB / 15,419 MB` budget** (`11,333 / 16,384 MB` adapter -> **`>4.6 GiB` free headroom**), refuting any memory wall on RX 9070 XT 16 GB at `rd=12..24`.
  - **`rd=12, sim=12` dynamic flight** (`Sections<=2,732`, `InstancesAdded=1,510`): `0.7338 / 1.3249 ms`, `PCIe=0.00 MB`; static spawn ref (`3/3`): `0.6199 / 1.0013 / 1.0178 ms`, `PCIe=0.00 MB`.
- **Session 2 (RRA `-m raytracing`)**: Explicitly documented **`BLOCKED_ENV`** (`2/2` reproducible AMD RDTS 1872 + Adrenalin 26.11.2 driver deadlock at `0%` -> kernel zombie `ec=0x1`, both `ray-history=default` PID `5084` and `ray-history=disabled` PID `27080`).
- **Session 3 (Zero-RDS PresentMon, 0 RDS)**: `rd=12` `43.35 FPS` (`23.065 ms`, `1% Low 31.69 FPS`, `7,194 MB`) vs `rd=24` `40.99 FPS` (`24.394 ms`, `1% Low 29.45 FPS`, `8,966 MB`; `+1.33 ms`, `+1.77 GB`).
- **Scope Boundary**: `VERIFIED_NO_GO` stands for RX 9070 XT 16 GB at `rd=12..24`; re-open only if extreme `rd>=32` / heavy PBR packs trigger `PCIe > 0 MB` paging or AMD fixes the RDTS RRA driver deadlock.

### 6.2 `F2` — Same-Parent Live-Game Regression & Multimodal Visual Check (`docs/test-evidence/wave-f-sprint5-f2-live-game-regression.md`) -> **`PASS`**

Strict same-parent attribution comparing **`base_stage_7d38831`** (`asi 48d30f50...`) vs **`final_stage @ d78ba9c`** (`asi 93312ccb...`); historical `02cfafd` strictly excluded from attribution. Across all **12/12** active game runs (`3` titles × `2` tiers × `2` builds): every `base` run hit `base_spv_hits=20/18, final=0`; every `cand` run hit `base=0, final_spv_hits=20/18`; **`0` LLPC and `0` `scratch!=0`** across all 12 runs!

| Title & Executable | Tier | `7d38831` Base | `d78ba9c` Sweep | Delta | Visual & Parity Audit (`@verifier` `#190`) |
|---|---|---|---|---|---|
| **Portal RTX** (4K Ultra `testchmb_a_02`, `NvRemixBridge.exe`) | `New=1` | `51.96 FPS` (`19.244 ms`, `1%L 48.80`) | **`52.43 FPS`** (`19.072 ms`, `1%L 49.65`) | **`+0.47 FPS` (`-0.172 ms`)** | `crop_portal_new_base_vs_sweep.png` visually clean, zero flicker |
| **Portal RTX** (4K Ultra `testchmb_a_02`, `NvRemixBridge.exe`) | `Fast=2` | `53.11 FPS` (`18.829 ms`, OpenRR `6.04 ms`) | **`53.21 FPS`** (`18.792 ms`, OpenRR `6.00 ms`) | **`+0.10 FPS` (`-0.037 ms`)** | `crop_portal_fast_base_vs_sweep.png` visually clean, zero flicker |
| **MC RTX** (4K `rd=12`, isolated `mc_isolated`, `javaw.exe`) | `New=1` | `49.05 FPS` (OpenRR p50 `7.19 ms`, `1%L 45.72`) | **`49.27 FPS`** (OpenRR p50 `7.15 ms`, `1%L 46.61`) | **`+0.22 FPS` (`-0.089 ms`)** | `crop_mc_new_base_vs_sweep.png` visually clean, zero flicker |
| **MC RTX** (4K `rd=12`, isolated `mc_isolated`, `javaw.exe`) | `Fast=2` | `50.04 FPS` (OpenRR p50 `6.87 ms`, `1%L 47.49`) | **`50.21 FPS`** (OpenRR p50 `6.82 ms`, `1%L 47.66`) | **`+0.17 FPS` (`-0.067 ms`)** | `crop_mc_fast_base_vs_sweep.png` visually clean, zero flicker |
| **Godot** (`godotgame_vk.exe`, OptiScaler API v3 + `nvngx_dlssd.dll`, `960×540->1080p`) | `New=1` & `Fast=2` | `86/86` ACO, `0` val errors | `86/86` ACO, `0` val errors | **`45/45` SHA-256 BIT-EXACT** on BOTH `New=1` & `Fast=2` | `crop_godot_orr_{new,fast}_base_vs_sweep.png`: pure-black `10× |Diff|`, `MAD=0.0000` |

- **Restore & Integrity**: `restore_and_verify.py` verified **`16/16`** original MC/Portal/Godot SHA-256 `[OK]`, **`6/6`** `<USER_HOME>/work/rdna4-rt-layer` SHA-256 untouched, `0` lingering Windows PIDs.

---

## 7. Sprint 5.1 Follow-Up Candidates (Deferred Micro-Experiments)

Approved for exploration after Sprint 5 closes (strictly preserving `New=1` 100% `0-ULP` and exact C0 redlines):

1. **Split `C2-iii` `enc0_k32` + Fast=2-Only `A4-sub2` (`dec_up_128_128_160_f_lx`) + Re-Eval `A3-enc0` `_lx`**:
   - Split `C2-iii`'s `K=32` reset path out of `enc0_stage_32_64_f_{lt,lx}` into a dedicated `enc0_stage_32_64_k32` shader to reclaim `+5.46 KB` exec bytes on steady `reset=0` frames;
   - Re-evaluate `A3-enc0` strictly on `_lx` (`Fast=2` only) once `enc0_stage_32_64` code size is restored, keeping `New=1` 100% `0-ULP`;
   - Add a dedicated `dec_up_128_128_160_f_lx` variant for `A4-sub2` (`LT_XOUT_F32=1`, currently shared via `_lt` with `New=1`) so `Fast=2` can test the full `A4-sub2` gain without touching `New=1`.
2. **D1 Bonus — `dec0_0` / `dec0_1` `p.x >= out_w` Early-Exit (`0-ULP` Odd-Width DRS)**:
   - Mirror the existing `head_px` horizontal bounds check (`p.x >= out_w`) into `dec0_0` / `dec0_1` to skip out-of-bounds right-edge columns on non-multiple-of-32 DRS widths (`0-ULP`).
