#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Stage weight offset layout matches d4r engine/rr/rr2_pack.py with D4R_RR_WAVE64=1
# (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
"""Generate the 16 static Wave64 stage weight offset headers under gpu/shaders/w64/stages/.

Each generated header matches d4r/engine/rr/rr2_pack.py byte-for-byte with D4R_RR_WAVE64=1
(D4R_RR_ULTRA=0, D4R_RR2_LAYOUT=0). Folding (QK16 / VO / foldfit) keeps identical tensor
shapes, byte offsets, and STAGE_WEIGHT_BYTES.

For enc0 only, optional tail offsets W_ENC1_WM and W_ENC1_BM_F (plus STAGE_WEIGHT_BYTES_MERGE)
are emitted strictly past STAGE_WEIGHT_BYTES (256-byte aligned) for W64_ENC0_MERGE. The default
enc0 blob (enc0_merge=false) stops at STAGE_WEIGHT_BYTES and stays byte-identical to rr2_pack.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

# Stage table matching d4r engine/rr/rr2_ref.py (ORDER, STAGES, EXPAND) and gpu/src/w64_abi.hpp.
# Tuple: (name, C, CL, CM, NH, NB, KIND, GUIDE, LEVEL)
STAGE_SPECS: List[Tuple[str, int, int, int, int, int, int, int, int]] = [
    ("enc0",    32,   0,   0, 2,  4, 4, 0, 0),
    ("enc1",    64,   0,  96, 2,  8, 1, 1, 1),
    ("enc2",    96,   0, 128, 4, 12, 0, 1, 2),
    ("enc3",   128,   0, 160, 4, 16, 0, 1, 3),
    ("enc4",   160,   0, 160, 8, 20, 0, 1, 4),
    ("enc5",   160,   0,   0, 8, 20, 0, 1, 5),
    ("dec4_0", 160, 160,   0, 8, 20, 2, 0, 4),
    ("dec4_1", 160,   0,   0, 8, 20, 3, 0, 4),
    ("dec3_0", 128, 160,   0, 4, 16, 2, 0, 3),
    ("dec3_1", 128,   0,   0, 4, 16, 3, 0, 3),
    ("dec2_0",  96, 128,   0, 4, 12, 2, 0, 2),
    ("dec2_1",  96,   0,   0, 4, 12, 3, 0, 2),
    ("dec1_0",  64,  96,   0, 2,  8, 2, 0, 1),
    ("dec1_1",  64,   0,   0, 2,  8, 3, 0, 1),
    ("dec0_0",  32,  64,   0, 2,  4, 2, 0, 0),
    ("dec0_1",  32,   0,   0, 2,  4, 5, 0, 0),
]


def align256(n: int) -> int:
    return (n + 255) & ~255


def stage_entries(
    c: int, cl: int, cm: int, nh: int, nb: int, kind: int
) -> List[Tuple[str, str, str, int]]:
    """Return ordered list of (name, code, shape_comment, byte_size) matching rr2_pack.py."""
    base: List[Tuple[str, str, str, int]] = []

    if kind == 1:
        base.append(("w1", "A", f"(128, {c})", 128 * c))
        base.append(("b1", "H", f"({c},)", 2 * c))
    if kind == 4:
        for b in range(2):
            base.append((f"ewd{b}", "A", "(64, 32)", 64 * 32))
            base.append((f"ebd{b}", "H", "(32,)", 2 * 32))
            base.append((f"ewu{b}", "A", f"(32, {c})", 32 * c))
        base.append(("ebu", "H", f"({c},)", 2 * c))
    if kind == 2:
        base.append(("we", "A", f"({cl}, {4 * c})", cl * 4 * c))
        base.append(("be", "H", f"({4 * c},)", 2 * 4 * c))
    for h in range(nh):
        base.append((f"wqk{h}", "A", f"({c}, 32)", c * 32))
        base.append((f"wv{h}", "B", f"({c}, 32)", c * 32))
        base.append((f"wo{h}", "A", f"(32, {c})", 32 * c))
        base.append((f"bias{h}", "H", "(64, 64)", 2 * 64 * 64))
    base.append(("bo", "H", f"({c},)", 2 * c))
    for b in range(nb):
        base.append((f"wd{b}", "A", f"({c}, 32)", c * 32))
        base.append((f"bd{b}", "H", "(32,)", 2 * 32))
        base.append((f"wu{b}", "A", f"(32, {c})", 32 * c))
    base.append(("bu", "H", f"({c},)", 2 * c))
    if cm:
        base.append(("wm", "A", f"({4 * c}, {cm})", 4 * c * cm))
        base.append(("bm", "H", f"({cm},)", 2 * cm))
    if kind != 2:
        # Matches rr2_pack.py: dec0_1 (kind 5) also reserves wh/bh/bh_f slots (zero-filled in OtterRR).
        base.append(("wh", "A", f"({c}, 16)", c * 16))
        base.append(("bh", "H", "(16,)", 2 * 16))
    if kind == 5:
        base.append(("tanh", "U", "(65536,)", 2 * 65536))
    base.append(("cubic", "U", "(65536,)", 2 * 65536))
    base.append(("act", "Y", "(65536,)", 65536))

    # rr2_pack.py inserts each *_f FP32 copy immediately after its H entry.
    out: List[Tuple[str, str, str, int]] = []
    for name, code, shape, nbytes in base:
        out.append((name, code, shape, nbytes))
        if code == "H":
            f_shape = "(4, 4, 16, 16)" if name.startswith("bias") else shape
            out.append((f"{name}_f", "F", f_shape, nbytes * 2))

    # D4R_RR_WAVE64=1 appends transposed 16x16 value tiles at the end.
    for h in range(nh):
        out.append((f"wvt{h}", "T", f"({c}, 32)", c * 32))

    return out


def compute_layout(spec: Tuple[str, int, int, int, int, int, int, int, int]):
    name, c, cl, cm, nh, nb, kind, guide, level = spec
    cursor = 0
    offsets: List[Tuple[str, int, str, str, int]] = []
    for entry_name, code, shape, nbytes in stage_entries(c, cl, cm, nh, nb, kind):
        cursor = align256(cursor)
        offsets.append((entry_name, cursor, code, shape, nbytes))
        cursor += nbytes
    return offsets, cursor


def render_header(spec: Tuple[str, int, int, int, int, int, int, int, int]) -> str:
    name, c, cl, cm, nh, nb, kind, guide, level = spec
    guard = f"ONR_W64_STAGE_{name.upper()}_H"
    offsets, total_bytes = compute_layout(spec)

    lines = [
        "// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0",
        f"// Generated by tools/gen_w64_stage_headers.py for {name}.",
        "// Layout matches d4r engine/rr/rr2_pack.py with D4R_RR_WAVE64=1",
        "// (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        f"#define KIND {kind}",
        f"#define C {c}",
        f"#define NH {nh}",
        f"#define NB {nb}",
        f"#define CM {cm}",
        f"#define CL {cl}",
        f"#define GUIDE {guide}",
        f"#define LEVEL {level}",
        "",
    ]
    for entry_name, off, code, shape, _ in offsets:
        lines.append(f"#define W_{entry_name.upper()} {off}u   // {code} {shape}")

    lines.append("")
    lines.append(f"#define STAGE_WEIGHT_BYTES {total_bytes}u")

    if name == "enc0":
        # Phase 2B-8 W64_ENC0_MERGE optional tail (only appended when enc0_merge == true).
        w_enc1_wm = align256(total_bytes)
        w_enc1_bm_f = align256(w_enc1_wm + 128 * 64)
        total_merge = w_enc1_bm_f + 4 * 64
        lines.extend([
            "",
            "// Optional W64_ENC0_MERGE tail (appended after STAGE_WEIGHT_BYTES only when enc0_merge=true).",
            f"#define W_ENC1_WM {w_enc1_wm}u   // A (128, 64) enc1 merge_in (w1)",
            f"#define W_ENC1_BM_F {w_enc1_bm_f}u   // F (64,) enc1 merge_in bias (b1_f)",
            f"#define STAGE_WEIGHT_BYTES_MERGE {total_merge}u",
        ])

    lines.extend(["", f"#endif  // {guard}", ""])
    return "\n".join(lines)


def render_undef_header() -> str:
    names = {
        "KIND", "C", "NH", "NB", "CM", "CL", "GUIDE", "LEVEL",
        "STAGE_WEIGHT_BYTES", "W_ENC1_WM", "W_ENC1_BM_F", "STAGE_WEIGHT_BYTES_MERGE",
    }
    for spec in STAGE_SPECS:
        _, c, cl, cm, nh, nb, kind, _, _ = spec
        for entry_name, _, _, _ in stage_entries(c, cl, cm, nh, nb, kind):
            names.add(f"W_{entry_name.upper()}")
    lines = [
        "// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0",
        "// Generated by tools/gen_w64_stage_headers.py.",
        "// Undefines macros defined by any rr2_stage_*.h header so C++ translation units",
        "// can include multiple stage headers sequentially for compile-time static_assert checks.",
        "",
    ]
    for sym in sorted(names):
        lines.append(f"#undef {sym}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_out = repo_root / "gpu" / "shaders" / "w64" / "stages"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=default_out)
    ap.add_argument("--check", action="store_true", help="Fail if generated content differs from disk")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    if not args.check:
        out_dir.mkdir(parents=True, exist_ok=True)

    mismatches = 0
    for spec in STAGE_SPECS:
        path = out_dir / f"rr2_stage_{spec[0]}.h"
        content = render_header(spec)
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                print(f"MISMATCH: {path}")
                mismatches += 1
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
            _, total = compute_layout(spec)
            print(f"{spec[0]:6s}: {path.name} ({total} bytes)")

    undef_path = out_dir / "rr2_stage_undef.h"
    undef_content = render_undef_header()
    if args.check:
        if not undef_path.exists() or undef_path.read_text(encoding="utf-8") != undef_content:
            print(f"MISMATCH: {undef_path}")
            mismatches += 1
    else:
        undef_path.write_text(undef_content, encoding="utf-8", newline="\n")
        print(f"undef : {undef_path.name}")

    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
