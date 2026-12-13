#!/usr/bin/env python3
"""OtterRR offline capture self-check tool (Linux / cross-platform Python 3).

Feature-identical counterpart to otterrr-cap-check.exe. Uses pure Python 3 stdlib
(zero required third-party dependencies; automatically accelerates pixel scans
with NumPy when installed).

Usage:
  python3 otterrr-cap-check.py [capture_folder] [--min-frames N]
  - Run with a capture folder path (or a single .onrcap file to scan its folder), OR
  - Copy into a capture folder and run without arguments to auto-detect, OR
  - Run without arguments on a desktop session to open a folder picker dialog.

Writes CAPTURE_CHECK_SUMMARY_CN.txt, CAPTURE_CHECK_SUMMARY_EN.txt, and
CAPTURE_CHECK_DETAIL.json directly into the scanned capture folder.
"""
from __future__ import annotations

import array
import json
import math
import os
from pathlib import Path
import struct
import sys

try:
    import numpy as _np  # Optional accelerator (pure stdlib fallback below)
except Exception:
    _np = None

# Must stay bit-exact with gpu/include/opennr_rr/engine.hpp (ONRCAP01 v1, 512 bytes).
CAP_META_PRESET_MASK     = 0xFF
CAP_META_VALID_BIT       = 1 << 8
CAP_META_PATCH_BIT       = 1 << 9
CAP_META_HEADFA_BIT      = 1 << 10
CAP_META_DEEP_MODE_SHIFT = 11
CAP_META_STANDARD_BIT       = 1 << 19
CAP_META_LX_BIT             = 1 << 20
CAP_META_CUSTOM_WEIGHTS_BIT = 1 << 21

CAP_FLAG_RESET      = 1 << 0
CAP_FLAG_FAST       = 1 << 1
CAP_FLAG_FRAME_LITE = 1 << 2

DEFAULT_MIN_FRAMES = 24
CHUNK_BYTES = 4 << 20  # 4 MiB bounded read buffer
HEADER_SIZE = 512
MV_BINS = 64
MV_BIN_MAX = 512.0
_LOG2_MIN = math.log2(0.05)
_LOG2_SPAN = math.log2(MV_BIN_MAX) - _LOG2_MIN

_HDR_FIXED = struct.Struct("<8sIIIIQ10i10fIIII")
_BLOB_DESC = struct.Struct("<IIQ")
assert _HDR_FIXED.size == 128, f"Unexpected fixed header size: {_HDR_FIXED.size}"
assert _HDR_FIXED.size + 12 * _BLOB_DESC.size + 192 == HEADER_SIZE


def preset_name(p: int) -> str:
    return {
        0: "Full",
        1: "Quality",
        2: "Balanced",
        3: "Performance",
        4: "Ultra Performance",
        5: "v2.0 (Exp)",
    }.get(p, "Unknown")


def meta_is_clean_training(meta: int) -> bool:
    if (meta & CAP_META_VALID_BIT) == 0:
        return False
    preset = meta & CAP_META_PRESET_MASK
    dmode = (meta >> CAP_META_DEEP_MODE_SHIFT) & 0xF
    return (
        (meta & CAP_META_STANDARD_BIT) != 0
        and (meta & CAP_META_LX_BIT) == 0
        and (meta & CAP_META_CUSTOM_WEIGHTS_BIT) == 0
        and preset == 0
        and (meta & CAP_META_PATCH_BIT) == 0
        and (meta & CAP_META_HEADFA_BIT) == 0
        and dmode == 0
    )


def classify_res_tier(rw: int, rh: int, ow: int, oh: int) -> str:
    if rw <= 0 or rh <= 0 or ow <= 0 or oh <= 0:
        return "Unknown"
    if 2000 <= oh <= 2300:
        out_tag = "4K"
    elif 1350 <= oh <= 1650:
        out_tag = "1440p"
    elif 980 <= oh <= 1200:
        out_tag = "1080p"
    elif 680 <= oh <= 800:
        out_tag = "720p"
    else:
        out_tag = f"{ow}x{oh}"

    s = 0.5 * (ow / rw + oh / rh)
    if s <= 1.05:
        scale_tag = "DLAA"
    elif s <= 1.38:
        scale_tag = "Ultra Quality"
    elif s <= 1.60:
        scale_tag = "Quality"
    elif s <= 1.85:
        scale_tag = "Balanced"
    elif s <= 2.35:
        scale_tag = "Performance"
    else:
        scale_tag = "Ultra Perf"
    return f"{out_tag} {scale_tag}"


def format_mode_label(meta: int, flags: int) -> str:
    if (meta & CAP_META_VALID_BIT) != 0:
        is_std = (meta & CAP_META_STANDARD_BIT) != 0
        is_lx = (meta & CAP_META_LX_BIT) != 0
        preset = meta & CAP_META_PRESET_MASK
        patch = (meta & CAP_META_PATCH_BIT) != 0
        hfa = (meta & CAP_META_HEADFA_BIT) != 0
        dmode = (meta >> CAP_META_DEEP_MODE_SHIFT) & 0xF
        custom_w = (meta & CAP_META_CUSTOM_WEIGHTS_BIT) != 0
        s = ("Fast(_lx)" if is_lx else "Standard") if is_std else "Fidelity (Legacy)"
        s += f" + {preset_name(preset)}"
        tags = []
        if patch:
            tags.append("patch")
        if hfa:
            tags.append("HeadFA")
        if dmode != 0:
            tags.append("Mode5")
        if custom_w:
            tags.append("custom-weights")
        if tags:
            s += " [" + ",".join(tags) + "]"
        return s
    is_lite = (flags & CAP_FLAG_FRAME_LITE) != 0
    is_fast = (flags & CAP_FLAG_FAST) != 0
    if not is_lite:
        return "Fidelity/Legacy (old header)"
    return "Standard/New (old header, preset unrecorded)" if is_fast else "Fidelity/Legacy (old header)"


def _build_fp16_luts() -> tuple[list[float], bytearray]:
    lut = [0.0] * 65536
    nf = bytearray(65536)
    unpack_f = struct.Struct("<f").unpack
    pack_i = struct.Struct("<I").pack
    for h in range(65536):
        sign = (h >> 15) & 1
        exp = (h >> 10) & 0x1F
        mant = h & 0x3FF
        if exp == 0:
            if mant == 0:
                bits = sign << 31
            else:
                m = mant
                e = 127 - 14
                while (m & 0x400) == 0:
                    m <<= 1
                    e -= 1
                m &= 0x3FF
                bits = (sign << 31) | (e << 23) | (m << 13)
        elif exp == 31:
            bits = (sign << 31) | (0xFF << 23) | (mant << 13)
            nf[h] = 1
        else:
            bits = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13)
        lut[h] = unpack_f(pack_i(bits))[0]
    return lut, nf


_FP16_LUT: list[float] | None = None
_FP16_NF: bytearray | None = None


def _ensure_fp16_luts() -> tuple[list[float], bytearray]:
    global _FP16_LUT, _FP16_NF
    if _FP16_LUT is None or _FP16_NF is None:
        _FP16_LUT, _FP16_NF = _build_fp16_luts()
    return _FP16_LUT, _FP16_NF


def _mv_to_bin(mag: float) -> int:
    if mag < 0.05:
        return 0
    if mag >= MV_BIN_MAX:
        return MV_BINS - 1
    t = (math.log2(mag) - _LOG2_MIN) / _LOG2_SPAN
    b = 1 + int(t * 61.0)
    return 1 if b < 1 else (MV_BINS - 2 if b > MV_BINS - 2 else b)


def _bin_to_mv(b: int) -> float:
    if b <= 0:
        return 0.0
    if b >= MV_BINS - 1:
        return MV_BIN_MAX
    frac = (b - 1) / 61.0
    return 2.0 ** (_LOG2_MIN + frac * _LOG2_SPAN)


def _hist_quantile(hist: list[int], total: int, q: float) -> float:
    if total == 0:
        return 0.0
    target = int(total * q)
    acc = 0
    for i, c in enumerate(hist):
        acc += c
        if acc >= target:
            return _bin_to_mv(i)
    return MV_BIN_MAX


def _list_onrcap(d: Path) -> list[Path]:
    try:
        files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".onrcap"]
    except OSError:
        return []
    files.sort(key=lambda p: p.name)
    return files


def find_clip_dirs(root: Path, depth: int = 0, max_depth: int = 4) -> list[Path]:
    if _list_onrcap(root):
        return [root]
    if depth >= max_depth:
        return []
    out: list[Path] = []
    try:
        subdirs = sorted(
            (p for p in root.iterdir() if p.is_dir() and not p.is_symlink()),
            key=lambda p: p.name,
        )
    except OSError:
        return out
    for sd in subdirs:
        out.extend(find_clip_dirs(sd, depth + 1, max_depth))
    return out


def _make_rel_label(root: Path, clip_dir: Path) -> str:
    if root.resolve() == clip_dir.resolve():
        return clip_dir.name or str(clip_dir)
    try:
        return clip_dir.relative_to(root).as_posix()
    except ValueError:
        return str(clip_dir)


def _scan_img_chunk(buf: bytes, use_numpy: bool) -> tuple[int, float, float, int]:
    """Return (non_finite_count, hdr_max, luma_sum, luma_count) for RGBA16F chunk."""
    if use_numpy and _np is not None:
        raw_u16 = _np.frombuffer(buf, dtype="<u2").reshape(-1, 4)
        nf_mask = (raw_u16 & 0x7C00) == 0x7C00
        nf_cnt = int(_np.count_nonzero(nf_mask))
        px_ok = ~_np.any(nf_mask, axis=1)
        if not _np.any(px_ok):
            return nf_cnt, 0.0, 0.0, 0
        f16 = raw_u16.view("<f2")
        rgb = f16[px_ok, :3].astype(_np.float32)
        hdr_max = float(rgb.max()) if rgb.size else 0.0
        sub_ok = px_ok[::8]
        if _np.any(sub_ok):
            sub = _np.maximum(f16[::8][sub_ok, :3].astype(_np.float32), 0.0)
            luma_sum = float((sub[:, 0] * 0.2126 + sub[:, 1] * 0.7152 + sub[:, 2] * 0.0722).sum())
            return nf_cnt, hdr_max, luma_sum, int(sub.shape[0])
        return nf_cnt, hdr_max, 0.0, 0

    lut, nf_lut = _ensure_fp16_luts()
    arr = array.array("H")
    arr.frombytes(buf)
    if sys.byteorder != "little":
        arr.byteswap()
    nf_cnt = 0
    hdr_max = 0.0
    luma_sum = 0.0
    luma_cnt = 0
    n_px = len(arr) // 4
    for i in range(n_px):
        base = i * 4
        hr = arr[base]
        hg = arr[base + 1]
        hb = arr[base + 2]
        ha = arr[base + 3]
        nf = nf_lut[hr] + nf_lut[hg] + nf_lut[hb] + nf_lut[ha]
        if nf:
            nf_cnt += nf
            continue
        r = lut[hr]
        g = lut[hg]
        bl = lut[hb]
        mx = r if r >= g and r >= bl else (g if g >= bl else bl)
        if mx > hdr_max:
            hdr_max = mx
        if (i & 7) == 0:
            luma_sum += 0.2126 * (r if r > 0.0 else 0.0) + 0.7152 * (g if g > 0.0 else 0.0) + 0.0722 * (bl if bl > 0.0 else 0.0)
            luma_cnt += 1
    return nf_cnt, hdr_max, luma_sum, luma_cnt


def _scan_mv_chunk(buf: bytes, mv_hist: list[int], use_numpy: bool) -> tuple[int, int, int]:
    """Return (non_finite_count, mv_sat_count, mv_hist_added) for RGBA16F pmv2 chunk."""
    if use_numpy and _np is not None:
        raw_u16 = _np.frombuffer(buf, dtype="<u2").reshape(-1, 4)
        nf_mask = (raw_u16 & 0x7C00) == 0x7C00
        nf_cnt = int(_np.count_nonzero(nf_mask))
        px_ok = ~_np.any(nf_mask, axis=1)
        if not _np.any(px_ok):
            return nf_cnt, 0, 0
        f16 = raw_u16.view("<f2")
        mv = f16[px_ok, :2].astype(_np.float32)
        mag2 = mv[:, 0] * mv[:, 0] + mv[:, 1] * mv[:, 1]
        sat_cnt = int(_np.count_nonzero(mag2 > (512.0 * 512.0)))
        sub_ok = px_ok[::4]
        if _np.any(sub_ok):
            sub_mv = f16[::4][sub_ok, :2].astype(_np.float32)
            sub_mag = _np.sqrt(sub_mv[:, 0] * sub_mv[:, 0] + sub_mv[:, 1] * sub_mv[:, 1])
            bins = _np.zeros(sub_mag.size, dtype=_np.int32)
            mid = (sub_mag >= 0.05) & (sub_mag < MV_BIN_MAX)
            if _np.any(mid):
                t = (_np.log2(sub_mag[mid]) - _LOG2_MIN) / _LOG2_SPAN
                b = _np.clip(1 + (t * 61.0).astype(_np.int32), 1, MV_BINS - 2)
                bins[mid] = b
            bins[sub_mag >= MV_BIN_MAX] = MV_BINS - 1
            counts = _np.bincount(bins, minlength=MV_BINS)
            for bi in range(MV_BINS):
                mv_hist[bi] += int(counts[bi])
            return nf_cnt, sat_cnt, int(sub_mag.size)
        return nf_cnt, sat_cnt, 0

    lut, nf_lut = _ensure_fp16_luts()
    arr = array.array("H")
    arr.frombytes(buf)
    if sys.byteorder != "little":
        arr.byteswap()
    nf_cnt = 0
    sat_cnt = 0
    added = 0
    n_px = len(arr) // 4
    for i in range(n_px):
        base = i * 4
        hx = arr[base]
        hy = arr[base + 1]
        h2 = arr[base + 2]
        h3 = arr[base + 3]
        nf = nf_lut[hx] + nf_lut[hy] + nf_lut[h2] + nf_lut[h3]
        if nf:
            nf_cnt += nf
            continue
        mx = lut[hx]
        my = lut[hy]
        mag2 = mx * mx + my * my
        if mag2 > 512.0 * 512.0:
            sat_cnt += 1
        if (i & 3) == 0:
            mv_hist[_mv_to_bin(math.sqrt(mag2))] += 1
            added += 1
    return nf_cnt, sat_cnt, added


def audit_clip(root: Path, clip_dir: Path, min_frames: int, *, use_numpy: bool = True) -> dict:
    paths = _list_onrcap(clip_dir)
    rel_name = _make_rel_label(root, clip_dir)

    rep: dict = {
        "clip": rel_name,
        "status": "NO",
        "tier": "Unknown",
        "mode": "",
        "render_w": 0, "render_h": 0, "output_w": 0, "output_h": 0,
        "frames": len(paths),
        "total_bytes": 0,
        "capture_meta": 0,
        "meta_valid": False,
        "meta_clean_training": False,
        "meta_custom_weights": False,
        "meta_consistent": True,
        "res_consistent": True,
        "clip_frames_contiguous": True,
        "engine_frame_gaps": 0,
        "reset_f0": 0,
        "mid_resets": 0,
        "corrupt_files": 0,
        "non_finite_img": 0,
        "non_finite_mv": 0,
        "hdr_max": 0.0,
        "mean_luma": 0.0,
        "mv_p50_px": 0.0,
        "mv_p95_px": 0.0,
        "max_frame_mv_sat": 0,
        "max_luma_jump": 0.0,
        "motion_class": "static",
        "fail_codes": [],
        "fail_reasons_en": [],
        "fail_reasons_cn": [],
        "warn_codes": [],
        "warn_notes_en": [],
        "warn_notes_cn": [],
    }

    frames: list[dict] = []
    for p in paths:
        fe = {
            "path": p,
            "filename": p.name,
            "file_size": 0,
            "hdr_ok": False,
            "blobs_ok": False,
            "required_blobs_ok": False,
            "img_blob": None,
            "pmv_blob": None,
        }
        try:
            fsize = p.stat().st_size
            fe["file_size"] = fsize
            rep["total_bytes"] += fsize
            with p.open("rb") as fp:
                raw_hdr = fp.read(HEADER_SIZE)
        except OSError:
            rep["corrupt_files"] += 1
            frames.append(fe)
            continue

        if len(raw_hdr) == HEADER_SIZE:
            vals = _HDR_FIXED.unpack_from(raw_hdr, 0)
            magic = vals[0]
            version, clip_id, clip_frame, flags, eng_frame = vals[1:6]
            rw, rh, ow, oh, pw, ph = vals[6:12]
            blob_count, capture_meta = vals[27], vals[28]
            if magic == b"ONRCAP01" and version == 1 and blob_count <= 12 and rw > 0 and rh > 0 and ow > 0 and oh > 0:
                fe["hdr_ok"] = True
                fe["clip_frame"] = clip_frame
                fe["flags"] = flags
                fe["engine_frame"] = eng_frame
                fe["rw"], fe["rh"], fe["ow"], fe["oh"], fe["pw"], fe["ph"] = rw, rh, ow, oh, pw, ph
                fe["capture_meta"] = capture_meta

                blobs_ok = True
                req_mask = 0
                seen_mask = 0
                exp_img_bytes = (pw * ph * 8) if (pw > 0 and ph > 0) else 0
                exp_pmv_bytes = rw * rh * 8
                for i in range(blob_count):
                    bid, bbytes, boff = _BLOB_DESC.unpack_from(raw_hdr, 128 + i * 16)
                    if boff < HEADER_SIZE or boff > fsize or bbytes > fsize - boff:
                        blobs_ok = False
                    if 1 <= bid <= 12:
                        bit = 1 << (bid - 1)
                        if seen_mask & bit:
                            blobs_ok = False
                        seen_mask |= bit
                    if 1 <= bid <= 6 and bbytes > 0:
                        req_mask |= 1 << (bid - 1)
                    if bid == 2:
                        fe["img_blob"] = (boff, bbytes)
                        if exp_img_bytes == 0 or bbytes < exp_img_bytes or (bbytes & 7) != 0:
                            blobs_ok = False
                    elif bid == 3:
                        fe["pmv_blob"] = (boff, bbytes)
                        if bbytes < exp_pmv_bytes or (bbytes & 7) != 0:
                            blobs_ok = False
                    elif bid == 6 and bbytes < 16:
                        blobs_ok = False

                fe["blobs_ok"] = blobs_ok
                fe["required_blobs_ok"] = req_mask == 0x3F
                if not blobs_ok or not fe["required_blobs_ok"]:
                    rep["corrupt_files"] += 1
            else:
                rep["corrupt_files"] += 1
        else:
            rep["corrupt_files"] += 1
        frames.append(fe)

    frames.sort(key=lambda fe: (0, fe["clip_frame"], fe["filename"]) if fe["hdr_ok"] else (1, 0, fe["filename"]))

    mv_hist = [0] * MV_BINS
    mv_total = 0
    luma_sum_frames = 0.0
    luma_valid_frames = 0
    prev_frame_luma = -1.0

    have_first = False
    first_meta = 0
    first_flags = 0
    prev_eng = 0
    expected_cf = 0

    for fe in frames:
        if not fe["hdr_ok"]:
            continue

        if not have_first:
            have_first = True
            rep["render_w"], rep["render_h"] = fe["rw"], fe["rh"]
            rep["output_w"], rep["output_h"] = fe["ow"], fe["oh"]
            rep["tier"] = classify_res_tier(fe["rw"], fe["rh"], fe["ow"], fe["oh"])
            first_meta = fe["capture_meta"]
            first_flags = fe["flags"]
            rep["capture_meta"] = first_meta
            rep["meta_valid"] = (first_meta & CAP_META_VALID_BIT) != 0
            rep["meta_clean_training"] = meta_is_clean_training(first_meta)
            rep["meta_custom_weights"] = rep["meta_valid"] and (first_meta & CAP_META_CUSTOM_WEIGHTS_BIT) != 0
            rep["mode"] = format_mode_label(first_meta, first_flags)
            prev_eng = fe["engine_frame"]
            if fe["clip_frame"] != 0:
                rep["clip_frames_contiguous"] = False
            expected_cf = 1
        else:
            if (fe["rw"], fe["rh"], fe["ow"], fe["oh"]) != (
                rep["render_w"], rep["render_h"], rep["output_w"], rep["output_h"]
            ):
                rep["res_consistent"] = False
            if fe["capture_meta"] != first_meta or (
                (fe["flags"] & CAP_FLAG_FRAME_LITE) != (first_flags & CAP_FLAG_FRAME_LITE)
            ):
                rep["meta_consistent"] = False
            if fe["clip_frame"] != expected_cf:
                rep["clip_frames_contiguous"] = False
            expected_cf += 1
            if fe["engine_frame"] != prev_eng + 1:
                rep["engine_frame_gaps"] += 1
            prev_eng = fe["engine_frame"]

        if (fe["flags"] & CAP_FLAG_RESET) != 0:
            if fe["clip_frame"] == 0:
                rep["reset_f0"] += 1
            else:
                rep["mid_resets"] += 1

        if fe["blobs_ok"] and (fe["img_blob"] is not None or fe["pmv_blob"] is not None):
            read_err = False
            try:
                with fe["path"].open("rb") as fp:
                    if fe["img_blob"] is not None:
                        boff, bbytes = fe["img_blob"]
                        fp.seek(boff)
                        rem = bbytes
                        f_luma_sum = 0.0
                        f_luma_cnt = 0
                        while rem >= 8:
                            want = min(rem & ~7, CHUNK_BYTES & ~7)
                            buf = fp.read(want)
                            if len(buf) != want:
                                read_err = True
                                break
                            nf, hmax, lsum, lcnt = _scan_img_chunk(buf, use_numpy)
                            rep["non_finite_img"] += nf
                            if hmax > rep["hdr_max"]:
                                rep["hdr_max"] = hmax
                            f_luma_sum += lsum
                            f_luma_cnt += lcnt
                            rem -= want
                        if not read_err and f_luma_cnt > 0:
                            fl = f_luma_sum / f_luma_cnt
                            luma_sum_frames += fl
                            luma_valid_frames += 1
                            if prev_frame_luma >= 0.0:
                                denom = max(0.02, min(fl, prev_frame_luma))
                                rel_jump = abs(fl - prev_frame_luma) / denom
                                if rel_jump > rep["max_luma_jump"]:
                                    rep["max_luma_jump"] = rel_jump
                            prev_frame_luma = fl

                    if not read_err and fe["pmv_blob"] is not None:
                        boff, bbytes = fe["pmv_blob"]
                        fp.seek(boff)
                        rem = bbytes
                        f_sat = 0
                        while rem >= 8:
                            want = min(rem & ~7, CHUNK_BYTES & ~7)
                            buf = fp.read(want)
                            if len(buf) != want:
                                read_err = True
                                break
                            nf, sat, added = _scan_mv_chunk(buf, mv_hist, use_numpy)
                            rep["non_finite_mv"] += nf
                            f_sat += sat
                            mv_total += added
                            rem -= want
                        if not read_err and f_sat > rep["max_frame_mv_sat"]:
                            rep["max_frame_mv_sat"] = f_sat
            except OSError:
                read_err = True
            if read_err:
                rep["corrupt_files"] += 1

    if luma_valid_frames > 0:
        rep["mean_luma"] = luma_sum_frames / luma_valid_frames
    rep["mv_p50_px"] = _hist_quantile(mv_hist, mv_total, 0.50)
    rep["mv_p95_px"] = _hist_quantile(mv_hist, mv_total, 0.95)
    if rep["mv_p95_px"] < 0.25:
        rep["motion_class"] = "static"
    elif rep["mv_p95_px"] < 4.0:
        rep["motion_class"] = "micro"
    else:
        rep["motion_class"] = "dynamic"

    def add_fail(code: str, cn: str, en: str) -> None:
        rep["fail_codes"].append(code)
        rep["fail_reasons_cn"].append(cn)
        rep["fail_reasons_en"].append(en)

    def add_warn(code: str, cn: str, en: str) -> None:
        rep["warn_codes"].append(code)
        rep["warn_notes_cn"].append(cn)
        rep["warn_notes_en"].append(en)

    if not have_first or rep["corrupt_files"] > 0:
        add_fail(
            "CORRUPT_OR_TRUNCATED",
            f"存在 {rep['corrupt_files']} 个损坏/截断或缺块帧文件",
            f"{rep['corrupt_files']} corrupt/truncated/incomplete frame file(s)",
        )
    if rep["frames"] < min_frames:
        add_fail(
            "TOO_SHORT",
            f"帧数不足 ({rep['frames']} < {min_frames})",
            f"Too few frames ({rep['frames']} < {min_frames})",
        )
    if have_first and (not rep["clip_frames_contiguous"] or rep["engine_frame_gaps"] > 0):
        add_fail(
            "FRAME_DROP_OR_GAP",
            f"帧序不连续/存在掉帧 (engine_frame 断点={rep['engine_frame_gaps']})",
            f"Non-contiguous frames / dropped frames (engine_frame gaps={rep['engine_frame_gaps']})",
        )
    if have_first and not rep["res_consistent"]:
        add_fail(
            "RES_CHANGE",
            "录制中途分辨率发生变化 (请关闭动态分辨率或重录)",
            "Resolution changed mid-clip (disable DRS or re-record)",
        )
    if have_first:
        if rep["meta_valid"]:
            if rep["meta_custom_weights"]:
                add_fail(
                    "CUSTOM_WEIGHTS",
                    f"使用了外部自定义权重 ONR_WEIGHTS_PATH ({rep['mode']}，训练采集必须使用原版 DLL 权重，请清除 ONR_WEIGHTS_PATH 并重启游戏)",
                    f"External custom weights loaded via ONR_WEIGHTS_PATH ({rep['mode']}; unset ONR_WEIGHTS_PATH and restart game for clean training captures)",
                )
            if not meta_is_clean_training(first_meta & ~CAP_META_CUSTOM_WEIGHTS_BIT):
                add_fail(
                    "NOT_STANDARD_FULL",
                    f"非 Standard + Full 档位 ({rep['mode']}，请切回 Standard + Full 并 Re-init/重启游戏后重录)",
                    f"Not Standard + Full ({rep['mode']}; switch to Standard + Full and Re-init/restart game)",
                )
        else:
            if (first_flags & CAP_FLAG_FRAME_LITE) == 0:
                add_fail(
                    "LEGACY_MODE",
                    "录制于 Fidelity (原 Legacy) 模式 (请切回 Standard + Full 重录)",
                    "Recorded in Fidelity (Legacy) mode (switch to Standard + Full)",
                )
            else:
                add_warn(
                    "LEGACY_HEADER_META",
                    "旧版插件帧头未记录 Preset，请人工确认录制时为 Standard/New + Full 原版权重",
                    "Older plugin header without Preset metadata; confirm Standard/New + Full stock weights",
                )
        if not rep["meta_consistent"]:
            add_fail(
                "MODE_CHANGED_MID_CLIP",
                "录制中途切换了模式/档位",
                "Mode/Preset changed mid-clip",
            )
    if rep["mid_resets"] > 0:
        add_fail(
            "MID_CLIP_RESET",
            f"存在 {rep['mid_resets']} 次中段 reset (切镜/暂停/菜单打断)",
            f"{rep['mid_resets']} mid-clip reset(s) detected (cut/pause/menu interruption)",
        )
    if rep["non_finite_img"] > 0 or rep["non_finite_mv"] > 0:
        add_fail(
            "NON_FINITE_PIXELS",
            f"检出 NaN/Inf 异常像素 (img={rep['non_finite_img']}, mv={rep['non_finite_mv']})",
            f"Non-finite NaN/Inf values detected (img={rep['non_finite_img']}, mv={rep['non_finite_mv']})",
        )
    if have_first and rep["hdr_max"] <= 1e-6 and rep["corrupt_files"] == 0:
        add_fail("BLANK_BLACK", "画面全黑/无有效图像内容", "All-black / empty image content")

    if rep["max_frame_mv_sat"] >= 2000 and rep["max_luma_jump"] >= 1.5:
        add_warn(
            "POSSIBLE_UNFLAGGED_CUT",
            f"疑似未标记 reset 的画面突变/切镜 (mv_sat={rep['max_frame_mv_sat']}, luma_jump={rep['max_luma_jump']:.2f}x)，建议复核",
            f"Possible unflagged cut/spike (mv_sat={rep['max_frame_mv_sat']}, luma_jump={rep['max_luma_jump']:.2f}x); manual review recommended",
        )

    rep["status"] = "OK" if not rep["fail_codes"] else "NO"
    return rep


def build_summary_cn(root_str: str, reps: list[dict], min_frames: int) -> str:
    ok_cnt = sum(1 for r in reps if r["status"] == "OK")
    fail_cnt = len(reps) - ok_cnt
    lines = [
        "======================================================================",
        "  OtterRR Capture Check - 采集素材自检汇总 (CAPTURE_CHECK_SUMMARY_CN)",
        "======================================================================",
        f"扫描目录: {root_str}",
        f"总段数: {len(reps)} | 合格 / OK: {ok_cnt} | 不合格 / NO: {fail_cnt} (最低帧数门槛: {min_frames})",
        "",
    ]
    if not reps:
        lines.append("未在该目录下找到任何 .onrcap 采集文件。")
        return "\n".join(lines) + "\n"

    for i, r in enumerate(reps, 1):
        gib = r["total_bytes"] / (1024.0 ** 3)
        verdict = ("合格 / OK" if not r["warn_codes"] else "合格(有提示) / OK*") if r["status"] == "OK" else "不合格 / NO"
        lines.append(
            f"{i}. {r['clip']} | {r['tier']} ({r['render_w']}x{r['render_h']} -> {r['output_w']}x{r['output_h']}, "
            f"{r['frames']}帧, {gib:.2f} GiB) | {r['mode']} | [{verdict}]"
        )
        if r["fail_reasons_cn"]:
            lines.append("   -> 不合格原因: " + " ; ".join(r["fail_reasons_cn"]))
        if r["warn_notes_cn"]:
            lines.append("   -> 提示: " + " ; ".join(r["warn_notes_cn"]))

    lines += [
        "",
        "----------------------------------------------------------------------",
        "说明:",
        "- 训练采集/测速对比请务必使用 Mode = standard + Preset = full (改完后在菜单点 Re-init Upscaler 或重启游戏)。",
        "- 只需上传标记 [合格 / OK] 的 clip 目录及本汇总文件; 详细指标见 CAPTURE_CHECK_DETAIL.json。",
        "- 若是为了反馈画面 Bug (非训练采集), 可保留出问题的 Preset 档位发回。",
        "",
    ]
    return "\n".join(lines)


def build_summary_en(root_str: str, reps: list[dict], min_frames: int) -> str:
    ok_cnt = sum(1 for r in reps if r["status"] == "OK")
    fail_cnt = len(reps) - ok_cnt
    lines = [
        "======================================================================",
        "  OtterRR Capture Check - Self-Check Summary (CAPTURE_CHECK_SUMMARY_EN)",
        "======================================================================",
        f"Scanned folder: {root_str}",
        f"Total clips: {len(reps)} | OK: {ok_cnt} | NO (Failed): {fail_cnt} (min frames: {min_frames})",
        "",
    ]
    if not reps:
        lines.append("No .onrcap capture files were found in this folder.")
        return "\n".join(lines) + "\n"

    for i, r in enumerate(reps, 1):
        gib = r["total_bytes"] / (1024.0 ** 3)
        verdict = ("OK" if not r["warn_codes"] else "OK (WARN)") if r["status"] == "OK" else "NO"
        lines.append(
            f"{i}. {r['clip']} | {r['tier']} ({r['render_w']}x{r['render_h']} -> {r['output_w']}x{r['output_h']}, "
            f"{r['frames']} frames, {gib:.2f} GiB) | {r['mode']} | [{verdict}]"
        )
        if r["fail_reasons_en"]:
            lines.append("   -> Reason: " + " ; ".join(r["fail_reasons_en"]))
        if r["warn_notes_en"]:
            lines.append("   -> Note: " + " ; ".join(r["warn_notes_en"]))

    lines += [
        "",
        "----------------------------------------------------------------------",
        "Notes:",
        "- For training captures & benchmark comparisons, always use Mode = standard + Preset = full",
        "  (click Re-init Upscaler in OptiScaler menu or restart the game after editing OtterRR.ini).",
        "- Share clips marked [OK] together with this summary; full telemetry is in CAPTURE_CHECK_DETAIL.json.",
        "- For bug reports (not training), keeping the failing Preset is fine.",
        "",
    ]
    return "\n".join(lines)


def build_detail_json(root_str: str, reps: list[dict], min_frames: int) -> str:
    ok_cnt = sum(1 for r in reps if r["status"] == "OK")
    clips_out = []
    for i, r in enumerate(reps, 1):
        clips_out.append({
            "index": i,
            "clip": r["clip"],
            "status": r["status"],
            "tier": r["tier"],
            "mode": r["mode"],
            "render_w": r["render_w"],
            "render_h": r["render_h"],
            "output_w": r["output_w"],
            "output_h": r["output_h"],
            "frames": r["frames"],
            "total_bytes": r["total_bytes"],
            "capture_meta_hex": f"0x{r['capture_meta']:08x}",
            "meta_valid": r["meta_valid"],
            "meta_clean_training": r["meta_clean_training"],
            "meta_custom_weights": r["meta_custom_weights"],
            "meta_consistent": r["meta_consistent"],
            "res_consistent": r["res_consistent"],
            "clip_frames_contiguous": r["clip_frames_contiguous"],
            "engine_frame_gaps": r["engine_frame_gaps"],
            "reset_f0": r["reset_f0"],
            "mid_resets": r["mid_resets"],
            "corrupt_files": r["corrupt_files"],
            "non_finite_img": r["non_finite_img"],
            "non_finite_mv": r["non_finite_mv"],
            "hdr_max": round(r["hdr_max"], 4),
            "mean_luma": round(r["mean_luma"], 6),
            "mv_p50_px": round(r["mv_p50_px"], 3),
            "mv_p95_px": round(r["mv_p95_px"], 3),
            "max_frame_mv_sat": r["max_frame_mv_sat"],
            "max_luma_jump": round(r["max_luma_jump"], 3),
            "motion_class": r["motion_class"],
            "fail_codes": r["fail_codes"],
            "fail_reasons_en": r["fail_reasons_en"],
            "fail_reasons_cn": r["fail_reasons_cn"],
            "warn_codes": r["warn_codes"],
            "warn_notes_en": r["warn_notes_en"],
            "warn_notes_cn": r["warn_notes_cn"],
        })
    payload = {
        "schema": 1,
        "tool": "otterrr-cap-check.py",
        "scanned_dir": root_str,
        "min_frames": min_frames,
        "total_clips": len(reps),
        "ok_clips": ok_cnt,
        "failed_clips": len(reps) - ok_cnt,
        "clips": clips_out,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _pick_folder_tk() -> Path | None:
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY") and sys.platform != "win32":
        return None
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        picked = filedialog.askdirectory(title="Select OtterRR Capture Folder / 选择 OtterRR 采集文件夹")
        root.destroy()
        return Path(picked) if picked else None
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    target: Path | None = None
    min_frames = DEFAULT_MIN_FRAMES
    use_numpy = _np is not None

    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-h", "--help"):
            print(
                "Usage: python3 otterrr-cap-check.py [capture_folder] [--min-frames N]\n"
                "  - Pass a capture folder (or a single .onrcap file), OR\n"
                "  - Copy into a capture folder and run with no args to auto-detect."
            )
            return 0
        if a == "--min-frames" and i + 1 < len(args):
            try:
                v = int(args[i + 1])
                if 1 <= v <= 10000:
                    min_frames = v
            except ValueError:
                pass
            i += 2
            continue
        if a == "--no-numpy":
            use_numpy = False
            i += 1
            continue
        if a in ("--no-pause", "--pause"):
            i += 1
            continue
        if target is None:
            target = Path(a)
        i += 1

    if target is None:
        script_dir = Path(__file__).resolve().parent
        cwd = Path.cwd().resolve()
        if find_clip_dirs(script_dir, 0, 2):
            target = script_dir
        elif cwd != script_dir and find_clip_dirs(cwd, 0, 2):
            target = cwd
        else:
            picked = _pick_folder_tk()
            if picked is None:
                print(
                    "No captures found in current directory. Pass a folder path:\n"
                    "  python3 otterrr-cap-check.py /path/to/captures"
                )
                return 0
            target = picked

    target = target.expanduser()
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        print(f"ERROR: Directory does not exist / 目录不存在: {target}", file=sys.stderr)
        return 2

    clip_dirs = find_clip_dirs(target, 0, 4)
    root_str = str(target.resolve())
    accel = "numpy" if (use_numpy and _np is not None) else "stdlib"
    print(f"Scanning / 正在扫描: {root_str} ({accel})")
    print(f"Found {len(clip_dirs)} clip folder(s)... / 发现 {len(clip_dirs)} 个采集片段...\n")

    reps: list[dict] = []
    for idx, cd in enumerate(clip_dirs, 1):
        label = _make_rel_label(target, cd)
        print(f"[{idx}/{len(clip_dirs)}] Checking {label} ...", end="", flush=True)
        r = audit_clip(target, cd, min_frames, use_numpy=use_numpy)
        print(f" [{r['status']}]", flush=True)
        reps.append(r)

    cn_txt = build_summary_cn(root_str, reps, min_frames)
    en_txt = build_summary_en(root_str, reps, min_frames)
    detail_js = build_detail_json(root_str, reps, min_frames)

    w_cn = w_en = w_js = True
    try:
        (target / "CAPTURE_CHECK_SUMMARY_CN.txt").write_bytes(b"\xef\xbb\xbf" + cn_txt.encode("utf-8"))
    except OSError:
        w_cn = False
    try:
        (target / "CAPTURE_CHECK_SUMMARY_EN.txt").write_text(en_txt, encoding="utf-8")
    except OSError:
        w_en = False
    try:
        (target / "CAPTURE_CHECK_DETAIL.json").write_text(detail_js, encoding="utf-8")
    except OSError:
        w_js = False

    print(f"\n{cn_txt}")
    print("Saved reports / 已输出报告到采集目录:")
    print(f"  - CAPTURE_CHECK_SUMMARY_CN.txt : {'OK' if w_cn else 'WRITE FAILED'}")
    print(f"  - CAPTURE_CHECK_SUMMARY_EN.txt : {'OK' if w_en else 'WRITE FAILED'}")
    print(f"  - CAPTURE_CHECK_DETAIL.json    : {'OK' if w_js else 'WRITE FAILED'}")

    ok_cnt = sum(1 for r in reps if r["status"] == "OK")
    all_ok = bool(reps) and ok_cnt == len(reps) and w_cn and w_en and w_js
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
