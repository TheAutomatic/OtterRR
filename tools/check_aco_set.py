#!/usr/bin/env python3
"""check_aco_set.py <data folder> : verify every packaged RDNA4 SPIR-V kernel has its matching
ACO record for both gfx1200 and gfx1201, with exact FNV-1a 64-bit hash and layout match and no
orphan/unshipped files.

Ported from OpenRR (Copyright (c) 2026 Matheus Ferreira de Souza, used under MIT-PERMISSION.md)
and adapted to support both OtterRR's `shaders/` layout and `shaders-aco/` layouts.
"""
from __future__ import annotations

import json
import pathlib
import sys


def fnv(data: bytes) -> str:
    h = 1469598103934665603
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def check_aco_root(root: pathlib.Path, targets: tuple[str, ...] = ("gfx1200", "gfx1201")) -> tuple[int, list[str]]:
    shader_dir = root / "shaders-aco"
    if not shader_dir.is_dir():
        shader_dir = root / "shaders"
    spvs = sorted(shader_dir.glob("*.spv"))
    if not spvs:
        return 0, [f"no SPIR-V kernels found in {shader_dir}"]

    spv_entries: list[tuple[pathlib.Path, str, str]] = []
    expected_keys: set[str] = set()
    for spv in spvs:
        key = fnv(spv.read_bytes())
        layout = "views" if spv.stem.startswith(("d3d_", "w64_enc0_d3d")) else "sampled"
        spv_entries.append((spv, key, layout))
        expected_keys.add(key)

    bad: list[str] = []
    for target in targets:
        d = root / "aco" / target / "openrr-d3d12-v1"
        mani_path = d / "manifest.json"
        if not mani_path.is_file():
            bad.append(f"{target}: missing {mani_path.relative_to(root).as_posix()}")
            continue
        mani = json.loads(mani_path.read_text(encoding="utf-8"))
        if mani.get("failures"):
            bad.append(f"{target}: manifest reports {len(mani['failures'])} build failures")
        records = mani.get("records", {})
        for spv, key, layout in spv_entries:
            r = records.get(key)
            if r is None or r.get("layout") != layout or not (d / (key + ".nrp")).is_file():
                bad.append(f"{target}: {spv.name} ({key}) has no matching ACO record (layout={layout})")
        orphan_keys = sorted(set(records.keys()) - expected_keys)
        if orphan_keys:
            bad.append(f"{target}: {len(orphan_keys)} orphan manifest records (e.g. {orphan_keys[0]})")
        ship = {"manifest.json", "manifest.msgpack"} | {k + ".nrp" for k in expected_keys}
        extra = sorted(
            p for p in d.rglob("*") if p.is_file() and p.relative_to(d).as_posix() not in ship
        )
        if extra:
            bad.append(
                f"{target}: {len(extra)} files that do not ship, e.g. {extra[0].relative_to(root).as_posix()}"
            )
    return len(spvs), bad


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: check_aco_set.py <otterrr_data_folder>", file=sys.stderr)
        return 2
    root = pathlib.Path(argv[0])
    count, bad = check_aco_root(root)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    print(f"check_aco_set PASS: {count} kernels verified on gfx1200 and gfx1201 (0 missing, 0 orphans)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
