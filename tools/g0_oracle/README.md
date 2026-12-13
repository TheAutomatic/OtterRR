# G-0 3-Layer Offline Oracle (`tools/g0_oracle/`)

Reusable, zero-tolerance offline oracle for OpenRR RDNA4 (`gfx1201` / `gfx1200`) kernel optimization and `Wave F WP-A3` / `Wave G` evolution.

## Architecture

1. **Layer 1 (`layer1_static.py`) — 0-GPU Static Pre-Filter & Worktree Isolation**
   - Builds `openrr-amd.asi`, `test_asi_units.exe`, `openrr_bench.exe`, `shaders/*.spv`, `shaders-gfx11/*.spv`, and both `gfx1201` & `gfx1200` ACO `.nrp` records strictly inside a detached git worktree's `build/` directory.
   - **Rule 3 Isolation**: NEVER symlinks `build/mesa-comparison` back to the main repo (only pure read-only static dirs `RR_Contrast`, `RR_Contrast_RTX5090_310.9.1.0`, `s2-5-accepted` are symlinked). Reads accepted Mesa/toolchain binaries read-only, writes `drirc` and worktree-local `aco_capture` strictly under `<worktree>/build/asi/g0-aco-tools/`, and verifies **100% unchanged SHA-256 hashes** on all main repo `build/mesa-comparison/*` and Mesa 26.3.0 dependencies before & after build.
   - Enforces `spirv-val --target-env vulkan1.3 --scalar-block-layout` across all `shaders/*.spv` and `shaders-gfx11/*.spv`, `0` FP8 leaks in `shaders-gfx11`, `scratch_bytes == 0` across `gfx1201` & `gfx1200`, VGPR/SGPR/LDS/occupancy/exec-size deltas, and CPU Python policy unit tests.
   - Auto-detects whether changes are strictly `*_lx`-only for Layer 3 target locking.

2. **Layer 2 (`layer2_hard_gate.py` + `g0_vram_probe.cpp`) — Anti-False-Green `0-ULP` Hard Gate**
   - Invokes `openrr_bench.exe` with explicit `--baseline-runtime`, `--baseline-data-dir`, `--runtime`, `--data-dir`, `--parity-all-frames 1`, `--align-engine-phase 1`, `--baseline-compiler aco-strict`, `--candidate-compiler aco-strict`.
   - Parses runtime logs to record actual loaded `.nrp` hashes and asserts `actual=ACO` (`0` LLPC) on both sides.
   - **Never trusts exit code 0 alone**: verifies expected per-frame count (`steady`, `drs`, `steady_frame_0..N-1`, `drs_frame_0..M-1`), `max_ulp_diff == 0`, `exact_percent == 100.0`, `baseline_non_finite == 0`, `candidate_non_finite == 0`, plus direct raw FP16 binary comparison before immediately deleting all `.bin`/`.rgba16f` pixel dumps.
   - Runs `test_asi_units.exe` twice in an isolated Windows directory (`OPENRR_ACO_PROBE=1` Probe + unset Full).
   - Runs the canonical `7/7` `wave_e_ovfl_stress.exe` extreme-HDR stress matrix (`0-ULP`, `0` non-finite).
   - Runs `g0_vram_probe.exe` (`OnrRrGetDirectStatus` + `IDXGIAdapter3::QueryVideoMemoryInfo`) for **exact byte-level VRAM accounting** (`self_vram_bytes`, `peak_self_vram_bytes`, `guides_bytes`, `out16_bytes`, `dxgi_delta_bytes`).
   - Built-in mandatory negative self-test (`self-test`): baseline-vs-self MUST PASS, and artificially flipping 1 single bit MUST HARD-FAIL even if PSNR > 90 dB.

3. **Layer 3 (`layer3_pareto.py`) — Quiet Steady-Clock `3×ABBA` Pareto Scorer + Ledger**
   - Asserts no RGP/RDS/RDP tracing processes are active; runs quiet `3×ABBA` (`ONR_RR_STAMPS` unset, `--parity-all-frames 0`, `--drs-frames 0`, default power policy).
   - Enforces upfront target lock:
     - `new1_primary` (default): `4K Quality New=1` primary + `Fast=2` guardrail (`<= +5.0 µs` regression).
     - `lx_only`: allowed ONLY when Layer 1 confirms strictly `*_lx` edits and non-`_lx` `.nrp` files are 0-byte unchanged; `Fast=2` primary.
   - Preserves all 12 legs and 6 paired `(B - A)` deltas, checks against A/A noise floor (`aa-noise`), supports independent rerun adjudication for borderline results, and maintains `ledger.jsonl` + `ledger.md`.

## Quick Commands

```bash
# 1. Layer 1 isolated worktree build + main-repo dependency hash invariance proof (0 GPU)
python3 -m tools.g0_oracle worktree-test --ref HEAD

# 2. Layer 2 mandatory GPU self-tests (requires GPU lock): baseline-vs-self PASS + 1-bit flip FAIL
python3 -m tools.g0_oracle self-test --run-dir <EVAL_ROOT>/s3-g0-selftest

# 3. Evaluate a candidate worktree through Layer 1 -> Layer 2 -> Layer 3
python3 -m tools.g0_oracle layer1 --worktree /path/to/worktree
python3 -m tools.g0_oracle layer2 --run-dir <EVAL_ROOT>/cand-l2 --cand-stage /path/to/worktree/build/asi/stage
python3 -m tools.g0_oracle layer3 --run-dir <EVAL_ROOT>/cand-l3 --candidate-id exp-01 --cand-stage /path/to/worktree/build/asi/stage --target-lock new1_primary

# 4. Measure quiet 3xABBA A/A noise floor (requires quiet GPU lock)
python3 -m tools.g0_oracle aa-noise --run-dir <EVAL_ROOT>/aa-noise --fast-mode 1
```
