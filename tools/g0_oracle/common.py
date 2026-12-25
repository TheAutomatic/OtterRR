"""Shared utilities for the G-0 3-layer offline oracle."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
def resolve_stage_asi(stage: Path) -> Path:
    """Resolve the staged ASI binary, preferring OtterRR.asi with fallback to legacy openrr-amd.asi."""
    otter = stage / "OptiScaler" / "plugins" / "OtterRR.asi"
    if otter.is_file():
        return otter
    legacy = stage / "OptiScaler" / "plugins" / "openrr-amd.asi"
    if legacy.is_file():
        return legacy
    return otter


def resolve_stage_data(stage: Path) -> Path:
    """Resolve the staged data directory, preferring OtterRR/ with fallback to legacy openrr-amd/."""
    otter = stage / "OtterRR"
    if otter.is_dir():
        return otter
    legacy = stage / "openrr-amd"
    if legacy.is_dir():
        return legacy
    return otter


ACCEPTED_DIR = REPO_ROOT / "build" / "s2-5-accepted"
ACCEPTED_STAGE = ACCEPTED_DIR / "stage"
ACCEPTED_ASI = resolve_stage_asi(ACCEPTED_STAGE)
ACCEPTED_DATA = resolve_stage_data(ACCEPTED_STAGE)
ACCEPTED_BENCH = ACCEPTED_DIR / "openrr_bench.exe"
ACCEPTED_UNITS = ACCEPTED_DIR / "test_asi_units.exe"
ACCEPTED_OVFL = REPO_ROOT / "build" / "wave-e" / "wave_e_ovfl_stress.exe"
DEFAULT_DLSSD_WIN = r"C:\work\wave-f-eval\c0-baseline\nvngx_dlssd.dll"
DEFAULT_MESA_WORK = Path.home() / "work" / "mesa-26.3.3"
DEFAULT_EVAL_ROOT_WSL = Path("/mnt/c/work/wave-f-eval")

# Pure read-only static directories safe to symlink into a git worktree's build/
READONLY_BUILD_SYMLINKS = (
    "RR_Contrast",
    "RR_Contrast_RTX5090_310.9.1.0",
    "s2-5-accepted",
)

TASKLIST_EXE = "/mnt/c/Windows/System32/tasklist.exe"
TASKKILL_EXE = "/mnt/c/Windows/System32/taskkill.exe"
CMD_EXE = "/mnt/c/Windows/System32/cmd.exe"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def wsl_to_win(path: Path) -> str:
    p = path.resolve()
    s = str(p)
    if s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
        drive = s[5].upper()
        rest = s[7:].replace("/", "\\")
        return f"{drive}:\\{rest}"
    out = subprocess.check_output(
        ["wslpath", "-w", s],
        stdin=subprocess.DEVNULL,
        text=True,
    ).strip()
    return out


def snapshot_main_deps(
    main_repo: Path = REPO_ROOT,
    mesa_work: Path = DEFAULT_MESA_WORK,
) -> dict[str, str]:
    """Hash every file in main_repo/build/mesa-comparison and critical Mesa work artifacts."""
    hashes: dict[str, str] = {}
    mc_dir = main_repo / "build" / "mesa-comparison"
    if mc_dir.exists():
        for p in sorted(mc_dir.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(main_repo))
                hashes[f"main:{rel}"] = sha256_file(p)
    mesa_files = [
        mesa_work / ".openrr-patched.sha256",
        mesa_work / "build/src/amd/vulkan/libvulkan_radeon.so",
        mesa_work / "build/src/amd/drm-shim/libamdgpu_noop_drm_shim.so",
        mesa_work / "build/src/amd/vulkan/radeon_devenv_icd.x86_64.json",
    ]
    for p in mesa_files:
        if p.is_file():
            hashes[f"mesa:{p}"] = sha256_file(p)
    return hashes


def verify_deps_unchanged(
    before: dict[str, str],
    main_repo: Path = REPO_ROOT,
    mesa_work: Path = DEFAULT_MESA_WORK,
) -> tuple[bool, list[str]]:
    """Verify 100% byte-level invariance of main repo mesa-comparison and Mesa work dependencies."""
    after = snapshot_main_deps(main_repo, mesa_work)
    diffs: list[str] = []
    all_keys = sorted(set(before) | set(after))
    for k in all_keys:
        if k not in before:
            diffs.append(f"ADDED: {k} ({after[k][:16]})")
        elif k not in after:
            diffs.append(f"REMOVED: {k} ({before[k][:16]})")
        elif before[k] != after[k]:
            diffs.append(f"MODIFIED: {k} ({before[k][:16]} -> {after[k][:16]})")
    return (len(diffs) == 0, diffs)


def win_pids(image_name: str) -> set[int]:
    out = subprocess.check_output(
        [TASKLIST_EXE, "/FO", "CSV", "/NH", "/FI", f"IMAGENAME eq {image_name}"],
        stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    pids: set[int] = set()
    for row in csv.reader(io.StringIO(out)):
        if len(row) >= 2 and row[0].lower() == image_name.lower():
            try:
                pids.add(int(row[1]))
            except ValueError:
                pass
    return pids


def kill_win_pids(pids: set[int]) -> None:
    for pid in sorted(pids):
        subprocess.run(
            [TASKKILL_EXE, "/PID", str(pid), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def confirm_win_pids_gone(image_name: str, pids: set[int], timeout: float = 15.0) -> None:
    if not pids:
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not (win_pids(image_name) & pids):
            return
        time.sleep(0.25)
    still = win_pids(image_name) & pids
    if still:
        raise RuntimeError(f"Registered Windows PIDs for {image_name} did not exit: {sorted(still)}")


def assert_no_rgp_or_rdts_active() -> None:
    """Guardrail for quiet Layer 3 timing runs: no RDS/RDP/RGP tracing active."""
    for img in (
        "RadeonDeveloperServiceCLI.exe",
        "RadeonDeveloperService.exe",
        "RadeonDeveloperPanelCLI.exe",
        "RadeonDeveloperPanel.exe",
    ):
        active = win_pids(img)
        if active:
            raise RuntimeError(f"Refusing quiet GPU timing run while {img} is active (PIDs={sorted(active)})")


def run_win_bat(
    bat_path_wsl: Path,
    track_image: str,
    stdout_path: Path,
    timeout_sec: int = 300,
) -> tuple[int, list[int], float]:
    """Run a Windows .bat via cmd.exe /d /c < /dev/null (NEVER powershell.exe).

    Tracks every Windows PID spawned for `track_image`; on timeout kills ONLY
    the registered PID tree and confirms exit before returning.
    """
    bat_win = wsl_to_win(bat_path_wsl)
    before = win_pids(track_image)
    t0 = time.time()
    registered: set[int] = set()
    with open(stdout_path, "wb") as log_f:
        proc = subprocess.Popen(
            [CMD_EXE, "/d", "/c", bat_win],
            cwd="/mnt/c",
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        # Poll briefly to capture spawned Windows PID(s)
        deadline = t0 + timeout_sec
        rc: int | None = None
        while time.time() < deadline:
            registered |= (win_pids(track_image) - before)
            rc = proc.poll()
            if rc is not None:
                break
            time.sleep(0.2)
        if rc is None:
            registered |= (win_pids(track_image) - before)
            kill_win_pids(registered)
            proc.kill()
            proc.wait()
            confirm_win_pids_gone(track_image, registered)
            raise TimeoutError(
                f"Windows batch {bat_path_wsl.name} timed out after {timeout_sec}s; "
                f"killed registered {track_image} PIDs {sorted(registered)}"
            )
    confirm_win_pids_gone(track_image, registered)
    return int(rc), sorted(registered), time.time() - t0


def clean_pixel_dumps(root: Path) -> int:
    """Immediately delete all temporary pixel dump files (.bin, .rgba16f)."""
    removed = 0
    if not root.exists():
        return 0
    for pattern in ("*.bin", "*.rgba16f"):
        for p in root.rglob(pattern):
            if p.is_file():
                p.unlink()
                removed += 1
    return removed


def assert_zero_pixel_dumps(root: Path) -> None:
    if not root.exists():
        return
    leftover = [str(p) for p in root.rglob("*.bin") if p.is_file()] + [
        str(p) for p in root.rglob("*.rgba16f") if p.is_file()
    ]
    if leftover:
        raise RuntimeError(f"Leftover pixel dumps in {root}: {leftover[:10]}")


def prepare_worktree(
    worktree_dir: Path,
    ref: str = "HEAD",
    main_repo: Path = REPO_ROOT,
) -> Path:
    """Create an isolated detached git worktree and symlink ONLY pure read-only data dirs."""
    worktree_dir = worktree_dir.resolve()
    if worktree_dir.exists():
        raise FileExistsError(f"Worktree path already exists: {worktree_dir}")
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "add", "--detach", str(worktree_dir), ref],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    try:
        wt_build = worktree_dir / "build"
        wt_build.mkdir(parents=True, exist_ok=True)
        for name in READONLY_BUILD_SYMLINKS:
            src = main_repo / "build" / name
            dst = wt_build / name
            if src.exists() and not dst.exists():
                dst.symlink_to(src)
        # NEVER symlink build/mesa-comparison!
        if (wt_build / "mesa-comparison").exists() or (wt_build / "mesa-comparison").is_symlink():
            raise RuntimeError("SAFETY VIOLATION: worktree build/mesa-comparison must NEVER be symlinked")
    except Exception:
        remove_worktree(worktree_dir, main_repo=main_repo)
        raise
    return worktree_dir


def _paths_overlap(a: Path, b: Path) -> bool:
    ar, br = a.resolve(), b.resolve()
    return ar == br or ar in br.parents or br in ar.parents


def sync_win_file(src: Path, dst: Path) -> Path:
    """Copy src -> dst unless dst already exists with an identical SHA-256."""
    if src.resolve() == dst.resolve():
        return dst
    src_hash = sha256_file(src)
    if not dst.is_file() or sha256_file(dst) != src_hash:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return dst


def _dir_content_signature(root: Path) -> str:
    """Deterministic SHA-256 over all relative file paths and file hashes under root."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(sha256_file(p).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def sync_win_stage(
    src_asi: Path,
    src_data: Path,
    dst_root: Path,
    protected: tuple[Path, ...] = (),
) -> tuple[Path, Path]:
    """Ensure dst_root holds an exact, up-to-date copy of (src_asi, src_data)."""
    dst_asi = dst_root / "OptiScaler" / "plugins" / src_asi.name
    dst_data = dst_root / src_data.name
    sig_file = dst_root / ".stage_sig.json"

    src_asi_r, src_data_r = src_asi.resolve(), src_data.resolve()
    dst_root_r, dst_asi_r, dst_data_r = dst_root.resolve(), dst_asi.resolve(), dst_data.resolve()
    want = {
        "asi_name": src_asi.name,
        "data_name": src_data.name,
        "asi_sha256": sha256_file(src_asi),
        "data_sig": _dir_content_signature(src_data),
    }
    # In-place reuse (e.g. --cand-stage points directly to <run_dir>/cand_stage): never delete source files.
    if src_asi_r == dst_asi_r and src_data_r == dst_data_r:
        sig_file.write_text(json.dumps(want, indent=2) + "\n", encoding="utf-8")
        return dst_asi, dst_data
    for p in (src_asi_r, src_data_r, *(q.resolve() for q in protected)):
        if _paths_overlap(dst_root_r, p):
            raise ValueError(f"Refusing to overwrite overlapping source/stage path: dst={dst_root_r} protected={p}")

    if sig_file.is_file() and dst_asi.is_file() and dst_data.is_dir():
        try:
            got = json.loads(sig_file.read_text(encoding="utf-8"))
            if (
                got == want
                and sha256_file(dst_asi) == want["asi_sha256"]
                and _dir_content_signature(dst_data) == want["data_sig"]
            ):
                return dst_asi, dst_data
        except Exception:
            pass
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_asi.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_asi, dst_asi)
    shutil.copytree(src_data, dst_data)
    sig_file.write_text(json.dumps(want, indent=2) + "\n", encoding="utf-8")
    return dst_asi, dst_data


def remove_worktree(worktree_dir: Path, main_repo: Path = REPO_ROOT) -> None:
    worktree_dir = worktree_dir.resolve()
    subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "remove", "--force", str(worktree_dir)],
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if worktree_dir.exists():
        shutil.rmtree(worktree_dir, ignore_errors=True)
    subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "prune"],
        stdin=subprocess.DEVNULL,
        check=False,
    )


def gfx12_theoretical_occupancy(
    vgprs: int,
    shared_bytes: int,
    workgroup_size: int,
    wave_size: int = 32,
) -> dict[str, Any]:
    """RDNA4 gfx1201/gfx1200 theoretical occupancy per SIMD (Wave32 or Wave64).

    Source: Mesa 26.3.0 ac_gpu_info.c:
      - Wave32: max_waves_per_simd=16, 1536 Wave32 VGPRs/SIMD, alloc granularity=24 VGPRs.
      - Wave64: max_waves_per_simd=16, 768 Wave64 VGPRs/SIMD, alloc granularity=12 VGPRs.
      - LDS: 128 KiB/WGP (4 SIMDs/WGP), 512 B granularity, max 32 workgroups/WGP.
    """
    if wave_size == 32:
        total_vgprs = 1536
        vgpr_gran = 24
    elif wave_size == 64:
        total_vgprs = 768
        vgpr_gran = 12
    else:
        raise ValueError(f"Unsupported gfx12 wave_size: {wave_size} (expected 32 or 64)")

    vgpr_alloc = ((vgprs + vgpr_gran - 1) // vgpr_gran) * vgpr_gran if vgprs > 0 else vgpr_gran
    occ_vgpr = min(16, total_vgprs // vgpr_alloc)
    waves_per_wg = max(1, (workgroup_size + wave_size - 1) // wave_size)
    if shared_bytes > 0:
        lds_alloc = ((shared_bytes + 511) // 512) * 512
        max_wg_wgp = min(32, 131072 // lds_alloc)
        occ_lds = min(16, (max_wg_wgp * waves_per_wg) // 4)
    else:
        occ_lds = 16
    occ = min(occ_vgpr, occ_lds)
    if occ_vgpr < occ_lds:
        limiter = "VGPR"
    elif occ_lds < occ_vgpr:
        limiter = "LDS"
    elif occ < 16:
        limiter = "VGPR+LDS"
    else:
        limiter = "MaxWaves"
    return {
        "wave_size": wave_size,
        "vgpr_alloc": vgpr_alloc,
        "occ_vgpr": occ_vgpr,
        "occ_lds": occ_lds,
        "waves_per_simd": occ,
        "threads_per_simd": occ * wave_size,
        "limiter": limiter,
    }


def parse_compiler_lines(text: str) -> list[dict[str, str]]:
    """Extract all `[openrr compiler] ...` records loaded during a run."""
    pat = re.compile(
        r"\[openrr compiler\]\s+(\S+)\s+spv=([0-9a-f]+)\s+compiler=(\S+)\s+"
        r"record=(\S+)\s+code=([0-9a-f]+)\s+rsrc1=([0-9a-f]+)\s+scratch=(\d+)\s+manifest=(\S+)"
    )
    out: list[dict[str, str]] = []
    for m in pat.finditer(text):
        out.append({
            "kernel": m.group(1),
            "spv_hash": m.group(2),
            "compiler": m.group(3),
            "record": m.group(4),
            "code_hash": m.group(5),
            "rsrc1": m.group(6),
            "scratch": m.group(7),
            "manifest": m.group(8),
        })
    return out
