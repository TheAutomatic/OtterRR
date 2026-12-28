#!/usr/bin/env python3
"""Static gate verifying no SPIR-V module mixes saturating and plain FP8 conversions.

Under SPV_EXT_float8, mixing OpFConvert results decorated with
SaturatedToLargestFloat8NormalConversionEXT (decoration 4216) and undecorated
OpFConvert results targeting an 8-bit float (Float8E4M3EXT / Float8E5M2EXT)
inside the same shader triggers an LLPC miscompilation on RDNA4.

Usage:
    python3 tools/fp8_mix_check.py <spv_file_or_dir> [...]
"""
from __future__ import annotations

import pathlib
import struct
import sys

SPIRV_MAGIC = 0x07230203
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_DECORATE = 71
OP_GROUP_DECORATE = 75
OP_FCONVERT = 115
OP_TYPE_COOPMAT_KHR = 4456

FP_ENC_FLOAT8_E4M3_EXT = 4214
FP_ENC_FLOAT8_E5M2_EXT = 4215
DEC_SATURATED_FP8_EXT = 4216


def inspect_spv(data: bytes) -> tuple[int, int]:
    """Return (saturating_to_fp8_count, plain_to_fp8_count) for one SPIR-V binary."""
    if len(data) < 20 or len(data) % 4 != 0:
        raise ValueError("invalid SPIR-V byte length")
    words = struct.unpack(f"<{len(data) // 4}I", data)
    if words[0] != SPIRV_MAGIC:
        raise ValueError(f"bad SPIR-V magic 0x{words[0]:08x}")

    fp8_types: set[int] = set()
    vec_elem: dict[int, int] = {}
    mat_elem: dict[int, int] = {}
    sat_ids: set[int] = set()
    group_members: list[tuple[int, tuple[int, ...]]] = []
    fconverts: list[tuple[int, int]] = []  # (result_id, result_type)

    idx = 5
    nwords = len(words)
    while idx < nwords:
        hdr = words[idx]
        wc = hdr >> 16
        op = hdr & 0xFFFF
        if wc == 0 or idx + wc > nwords:
            raise ValueError(f"truncated SPIR-V instruction at word {idx}")
        ops = words[idx + 1 : idx + wc]
        if op == OP_TYPE_FLOAT and len(ops) >= 2:
            if ops[1] == 8 or (len(ops) >= 3 and ops[2] in (FP_ENC_FLOAT8_E4M3_EXT, FP_ENC_FLOAT8_E5M2_EXT)):
                fp8_types.add(ops[0])
        elif op == OP_TYPE_VECTOR and len(ops) >= 3:
            vec_elem[ops[0]] = ops[1]
        elif op == OP_TYPE_COOPMAT_KHR and len(ops) >= 2:
            mat_elem[ops[0]] = ops[1]
        elif op == OP_DECORATE and len(ops) >= 2 and ops[1] == DEC_SATURATED_FP8_EXT:
            sat_ids.add(ops[0])
        elif op == OP_GROUP_DECORATE and len(ops) >= 2:
            group_members.append((ops[0], ops[1:]))
        elif op == OP_FCONVERT and len(ops) >= 3:
            fconverts.append((ops[1], ops[0]))
        idx += wc

    for grp, targets in group_members:
        if grp in sat_ids:
            sat_ids.update(targets)

    if not fp8_types or not fconverts:
        return 0, 0

    sat_count = 0
    plain_count = 0
    for res_id, res_type in fconverts:
        if (
            res_type in fp8_types
            or vec_elem.get(res_type) in fp8_types
            or mat_elem.get(res_type) in fp8_types
        ):
            if res_id in sat_ids:
                sat_count += 1
            else:
                plain_count += 1
    return sat_count, plain_count


def collect_spvs(args: list[str]) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for raw in args:
        p = pathlib.Path(raw)
        if p.is_dir():
            out.extend(sorted(p.glob("*.spv")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"path not found: {raw}")
    return out


def check_paths(args: list[str]) -> tuple[int, list[str]]:
    spvs = collect_spvs(args)
    if not spvs:
        return 0, ["no .spv files found"]
    failures: list[str] = []
    for spv in spvs:
        sat, plain = inspect_spv(spv.read_bytes())
        if sat > 0 and plain > 0:
            failures.append(
                f"{spv}: mixes saturating ({sat}) and plain ({plain}) FP8 OpFConvert instructions"
            )
    return len(spvs), failures


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: fp8_mix_check.py <spv_file_or_dir> [...]", file=sys.stderr)
        return 2
    try:
        checked, failures = check_paths(argv)
    except Exception as exc:
        print(f"fp8_mix_check FAIL: {exc}", file=sys.stderr)
        return 1
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"fp8_mix_check PASS: {checked} SPIR-V kernels checked, 0 mixed FP8 conversions")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
