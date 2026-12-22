#!/usr/bin/env python3
"""Compare two directories of replayed f*.rgba16f frames (PSNR, max abs diff, directional X/Y gradient ratio)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct


def _decode_f16_rgba(path: Path, w: int, h: int) -> list[float]:
    raw = path.read_bytes()
    expected = w * h * 8
    if len(raw) != expected:
        raise ValueError(f"{path}: size {len(raw)} != expected {expected}")
    vals = struct.unpack(f"<{w * h * 4}e", raw)
    return list(vals)


def _luma(buf: list[float], idx: int) -> float:
    return 0.2126 * buf[idx] + 0.7152 * buf[idx + 1] + 0.0722 * buf[idx + 2]


def compare_dirs(dir_a: Path, dir_b: Path, w: int, h: int) -> list[dict]:
    files_a = sorted(p.name for p in dir_a.glob("f*.rgba16f"))
    common = [n for n in files_a if (dir_b / n).is_file()]
    if not common:
        raise ValueError("No overlapping f*.rgba16f frames found")
    results = []
    for n in common:
        a = _decode_f16_rgba(dir_a / n, w, h)
        b = _decode_f16_rgba(dir_b / n, w, h)
        se = 0.0
        mx = 0.0
        for p in range(w * h):
            for c in range(3):
                va_raw, vb_raw = a[p * 4 + c], b[p * 4 + c]
                if not (math.isfinite(va_raw) and math.isfinite(vb_raw)):
                    raise ValueError(f"{n}: non-finite pixel detected at pixel {p} channel {c}")
                va = max(0.0, min(1.0, va_raw))
                vb = max(0.0, min(1.0, vb_raw))
                d = abs(va - vb)
                if d > mx:
                    mx = d
                se += d * d
        mse = se / (w * h * 3)
        psnr = 10.0 * math.log10(1.0 / mse) if mse > 0.0 else 999.0
        gx_a = gy_a = gx_b = gy_b = 0.0
        for y in range(h):
            row = y * w * 4
            for x in range(w - 1):
                i0 = row + x * 4
                gx_a += (_luma(a, i0 + 4) - _luma(a, i0)) ** 2
                gx_b += (_luma(b, i0 + 4) - _luma(b, i0)) ** 2
        for y in range(h - 1):
            row = y * w * 4
            nxt = (y + 1) * w * 4
            for x in range(w):
                gy_a += (_luma(a, nxt + x * 4) - _luma(a, row + x * 4)) ** 2
                gy_b += (_luma(b, nxt + x * 4) - _luma(b, row + x * 4)) ** 2
        rx = math.sqrt(gx_a / gx_b) if gx_b > 0.0 else 1.0
        ry = math.sqrt(gy_a / gy_b) if gy_b > 0.0 else 1.0
        print(f"{n}: psnr01={psnr:.2f} dB  max_abs={mx:.6f}  grad_ratio(a/b) X={rx:.3f}x Y={ry:.3f}x")
        results.append({"frame": n, "psnr01": psnr, "max_abs": mx, "grad_x": rx, "grad_y": ry})
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare two directories of replayed f*.rgba16f frames.")
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    args = ap.parse_args()
    compare_dirs(args.a, args.b, args.width, args.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
