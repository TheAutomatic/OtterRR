#!/usr/bin/env python3
"""Validate and deterministically package standalone ngx_raw_capture.asi (NVIDIA reference only)."""
import argparse
import hashlib
from pathlib import Path
import struct
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import package_release  # noqa: E402

EXPECTED_FILES = ("ngx_raw_capture.asi", "ngx_raw_capture.ini", "README.txt", "LICENSE.txt")


def _extract_pe_imports(data: bytes) -> list[str]:
    """Return lowercase imported DLL names from an x64 PE image."""
    pe_off = struct.unpack_from("<I", data, 60)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic != 0x20B:
        raise RuntimeError(f"Expected PE32+ (0x20B), got 0x{magic:04x}")
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    import_rva, import_size = struct.unpack_from("<II", data, opt_off + 112 + 8)
    if import_rva == 0 or import_size == 0:
        return []
    sec_off = opt_off + opt_size
    sections = []
    for i in range(num_sections):
        off = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((vaddr, max(vsize, rsize), rptr))

    def rva_to_off(rva: int) -> int:
        for va, span, rp in sections:
            if va <= rva < va + span:
                return rp + (rva - va)
        raise RuntimeError(f"Unmapped import RVA 0x{rva:x}")

    out = []
    cur = rva_to_off(import_rva)
    while cur + 20 <= len(data):
        ilt, ts, fwd, name_rva, iat = struct.unpack_from("<IIIII", data, cur)
        if ilt == 0 and ts == 0 and fwd == 0 and name_rva == 0 and iat == 0:
            break
        noff = rva_to_off(name_rva)
        end = data.find(b"\0", noff)
        if end < 0:
            raise RuntimeError("Unterminated import DLL name")
        out.append(data[noff:end].decode("ascii", errors="replace").lower())
        cur += 20
    return out


def validate_raw_capture_stage(stage: Path) -> list[tuple[str, Path]]:
    if not stage.is_dir():
        raise RuntimeError(f"Missing NV raw capture stage directory: {stage}")
    entries = {p.name: p for p in stage.iterdir()}
    expected = set(EXPECTED_FILES)
    if set(entries.keys()) != expected:
        raise RuntimeError(
            f"NV raw capture stage must contain exact files {sorted(expected)}, got {sorted(entries.keys())}"
        )
    asi_path = entries["ngx_raw_capture.asi"]
    asi_data = package_release._verify_pe64(asi_path)
    imports = _extract_pe_imports(asi_data)
    for bad in ("vulkan-1.dll", "winevulkan.dll", "amdvlk64.dll"):
        if bad in imports:
            raise RuntimeError(f"ngx_raw_capture.asi must NOT import {bad} (imports={imports})")
    for forbidden in package_release.FORBIDDEN_ENV_STRINGS:
        if forbidden in asi_data:
            raise RuntimeError(f"ngx_raw_capture.asi contains forbidden string: {forbidden!r}")
    return [(name, entries[name]) for name in sorted(EXPECTED_FILES)]


def build_combined_license(repo_root: Path) -> str:
    root_lic = (repo_root / "LICENSE").read_text(encoding="utf-8")
    mh_lic_path = repo_root / "asi" / "third_party" / "minhook" / "LICENSE.txt"
    mh_lic = mh_lic_path.read_text(encoding="utf-8") if mh_lic_path.is_file() else ""
    out = root_lic.rstrip() + "\n"
    if mh_lic:
        out += "\n" + ("=" * 80) + "\nTHIRD-PARTY COMPONENT: MinHook\n" + ("=" * 80) + "\n\n" + mh_lic.rstrip() + "\n"
    return out


def build_readme_text() -> str:
    return (
        "OtterRR Raw NGX-DLSSD Reference Capture Plugin (NVIDIA RTX 40/50 Only)\n"
        "=====================================================================\n\n"
        "English:\n"
        "- Optional diagnostic plugin strictly for capturing raw NGX-DLSSD inputs and\n"
        "  reference outputs from NVIDIA GPUs (RTX 40/50) running native nvngx_dlssd.dll.\n"
        "- AMD / OtterRR users do NOT need this package. Set CaptureFormat = raw_ngx\n"
        "  under [Debug] in OtterRR.ini instead.\n"
        "- Install: place ngx_raw_capture.asi and ngx_raw_capture.ini next to your game\n"
        "  ASI loader plugins folder, launch the game with DLSS Ray Reconstruction on,\n"
        "  and press F9 to record a 16-frame clip.\n\n"
        "中文说明：\n"
        "- 本包为可选诊断附件，仅用于 NVIDIA RTX 40/50 显卡在原生 nvngx_dlssd.dll 下\n"
        "  采集 Raw NGX-DLSSD 输入与参考输出帧。\n"
        "- AMD / OtterRR 普通玩家无需下载本包（直接在 OtterRR.ini 的 [Debug] 段设置\n"
        "  CaptureFormat = raw_ngx 即可）。\n"
        "- 安装：将 ngx_raw_capture.asi 与 ngx_raw_capture.ini 放入游戏 ASI 插件目录，\n"
        "  开启 DLSS 光线重建后按 F9 即可录制 16 帧。\n"
    )


def package_raw_capture(stage: Path, out_dir: Path, name: str | None = None, jobs: int = 1):
    repo_root = SCRIPT_DIR.parents[1]
    ver = package_release._read_version_header(repo_root)
    pkg_name = name or f"OtterRR-RawCapture-NV-Reference-v{ver}"
    if not pkg_name or "/" in pkg_name or "\\" in pkg_name or ".." in pkg_name:
        raise ValueError(f"Unsafe package name: {pkg_name!r}")
    entries = validate_raw_capture_stage(stage)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{pkg_name}.zip"
    sha_path = out_dir / f"{pkg_name}.zip.sha256"
    digest = package_release.write_deterministic_zip(entries, zip_path, jobs=jobs)
    return zip_path, sha_path, digest, len(entries)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    zp, sp, h, n = package_raw_capture(args.stage, args.out_dir, args.name, args.jobs)
    print(f"Packaged {zp} ({n} files, sha256={h[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
