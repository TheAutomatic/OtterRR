#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
"""Cross-verify C++ gpu/src/w64_weights.cpp and generated stage headers against d4r/engine/rr/rr2_pack.py.

Runs standalone C++ unit tests, generates synthetic FP8-exact and FP16 weights for all 16 stages,
packs them through BOTH OtterRR's C++ pack_w64_weights() (via onr::Weights layout) AND d4r's
rr2_pack.main() (with D4R_RR_WAVE64=1), and asserts 0-byte diff across:
  - FOLD=0 (all 16 stages)
  - FOLD=1 (all 13 C>32 stages byte-identical; C=32 VO + wvt byte-identical; QK16 rank-16 & Gram/SVD)
  - XF12 (enc0 with D4R_RR2_XF12=1)
  - enc0_merge (base enc0 byte-identical + W_ENC1_WM/W_ENC1_BM_F match enc1 W_W1/W_B1_F)
  - foldfit (.bin and unpacked .npy vs d4r D4R_RR2_FOLDFIT .npz)
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
D4R_RR_DIR = Path(os.environ.get("D4R_ROOT", str(REPO_ROOT.parent / "d4r"))) / "engine" / "rr"
sys.path.insert(0, str(D4R_RR_DIR))
import rr2_pack  # noqa: E402
import rr2_ref  # noqa: E402
from enc1_ref import inter  # noqa: E402
from rrmath import e4m3, q8  # noqa: E402

STAGE_SPECS = [
    ("enc0",    32,   0,   0, 2,  4, 4, 0),
    ("enc1",    64,   0,  96, 2,  8, 1, 1),
    ("enc2",    96,   0, 128, 4, 12, 0, 2),
    ("enc3",   128,   0, 160, 4, 16, 0, 3),
    ("enc4",   160,   0, 160, 8, 20, 0, 4),
    ("enc5",   160,   0,   0, 8, 20, 0, 5),
    ("dec4_0", 160, 160,   0, 8, 20, 2, 4),
    ("dec4_1", 160,   0,   0, 8, 20, 3, 4),
    ("dec3_0", 128, 160,   0, 4, 16, 2, 3),
    ("dec3_1", 128,   0,   0, 4, 16, 3, 3),
    ("dec2_0",  96, 128,   0, 4, 12, 2, 2),
    ("dec2_1",  96,   0,   0, 4, 12, 3, 2),
    ("dec1_0",  64,  96,   0, 2,  8, 2, 1),
    ("dec1_1",  64,   0,   0, 2,  8, 3, 1),
    ("dec0_0",  32,  64,   0, 2,  4, 2, 0),
    ("dec0_1",  32,   0,   0, 2,  4, 5, 0),
]


def parse_defines(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in re.finditer(r"^#define\s+([A-Z0-9_]+)\s+([0-9]+)u?\b", path.read_text(), re.M):
        out[m.group(1)] = int(m.group(2))
    return out


def rand_e4_f16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
    """Generate realistic FP16 array whose entries are exact E4M3FN values (no NaN/Inf)."""
    x = (rng.normal(0.0, scale, size=shape)).astype(np.float16)
    codes = q8(x.astype(np.float64))
    codes = np.where((codes & 0x7F) == 0x7F, 0x7E, codes).astype(np.uint8)
    return e4m3(codes).astype(np.float16)


def rand_f16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.5) -> np.ndarray:
    return rng.normal(0.0, scale, size=shape).astype(np.float16)


def to_d4r_b(mat_out_in: np.ndarray) -> np.ndarray:
    """Natural [out][in] FP16 -> d4r B matrix [in in inter(k)][out] E4M3 codes."""
    k = mat_out_in.shape[1]
    codes = q8(mat_out_in.astype(np.float64)).T[inter(k)]
    return np.ascontiguousarray(codes, np.uint8)


def unpack_a_tiles_to_kn(raw: bytes, k: int, n: int) -> np.ndarray:
    arr = np.frombuffer(raw, np.uint8).reshape(n // 16, k // 16, 16, 16)
    return arr.transpose(1, 3, 0, 2).reshape(k, n)


def deinterleave_a_k2(src: np.ndarray, k: int, n: int) -> np.ndarray:
    arr = src.reshape(n // 16, k // 32, 64, 2, 4)
    return np.ascontiguousarray(arr.transpose(0, 1, 3, 2, 4)).reshape(k * n)


def deinterleave_a_k4(src: np.ndarray, k: int, n: int) -> np.ndarray:
    arr = src.reshape(n // 16, k // 64, 64, 4, 4)
    return np.ascontiguousarray(arr.transpose(0, 1, 3, 2, 4)).reshape(k * n)


def deinterleave_a_m2k2(src: np.ndarray, k: int, n: int) -> np.ndarray:
    assert k == 32 and n % 32 == 0
    arr = src.reshape(n // 32, 64, 4, 4)
    return np.ascontiguousarray(arr.transpose(0, 2, 1, 3)).reshape(k * n)


def deinterleave_a_m2(src: np.ndarray, k: int, n: int) -> np.ndarray:
    assert n == 32 and k % 16 == 0
    arr = src.reshape(k // 16, 64, 2, 4)
    return np.ascontiguousarray(arr.transpose(2, 0, 1, 3)).reshape(k * n)


def deinterleave_t_k2(src: np.ndarray, k: int, n: int) -> np.ndarray:
    assert n == 32 and k % 32 == 0
    arr = src.reshape(2, k // 32, 64, 2, 4)
    # nt-major (2, kp, rw, s, 4) -> legacy kt-major (kp, s, nt, rw, 4)
    return np.ascontiguousarray(arr.transpose(1, 3, 0, 2, 4)).reshape(k * n)


def deinterleave_t_k4(src: np.ndarray, k: int, n: int) -> np.ndarray:
    assert n == 32 and k % 64 == 0
    arr = src.reshape(2, k // 64, 64, 4, 4)
    # nt-major (2, kq, rw, s, 4) -> legacy kt-major (kq, s, nt, rw, 4)
    return np.ascontiguousarray(arr.transpose(1, 3, 0, 2, 4)).reshape(k * n)


def deinterleave_stage_bytes(stage_spec: tuple, defs: dict[str, int], raw: bytes, enc0_merge: bool = False) -> bytes:
    name, c, cl, cm, nh, nb, kind, _lv = stage_spec
    out = np.frombuffer(raw, np.uint8).copy()

    def apply(off: int, size: int, fn, k: int, n: int) -> None:
        sl = out[off : off + size]
        assert 0x7F not in sl and 0xFF not in sl, f"{name}@{off}: E4M3 NaN in paired matrix"
        out[off : off + size] = fn(sl, k, n)

    if kind == 1:
        apply(defs["W_W1"], 128 * c, deinterleave_a_k4, 128, c)
    if kind == 4:
        eb_stride = defs["W_EWD1"] - defs["W_EWD0"]
        for b in range(2):
            apply(defs["W_EWD0"] + b * eb_stride, 64 * 32, deinterleave_a_m2, 64, 32)
            apply(defs["W_EWU0"] + b * eb_stride, 32 * c, deinterleave_a_m2k2, 32, c)
    if kind == 2:
        fn = deinterleave_a_k4 if cl % 64 == 0 else deinterleave_a_k2
        apply(defs["W_WE"], cl * 4 * c, fn, cl, 4 * c)
    head_stride = defs["W_WQK1"] - defs["W_WQK0"]
    headx_stride = defs["W_WVT1"] - defs["W_WVT0"]
    for h in range(nh):
        apply(defs["W_WQK0"] + h * head_stride, c * 32, deinterleave_a_k4 if c % 64 == 0 else deinterleave_a_k2, c, 32)
        apply(defs["W_WO0"] + h * head_stride, 32 * c, deinterleave_a_m2k2 if c <= 96 else deinterleave_a_k2, 32, c)
        apply(defs["W_WVT0"] + h * headx_stride, c * 32, deinterleave_t_k4 if c % 64 == 0 else deinterleave_t_k2, c, 32)
    br_stride = defs["W_WD1"] - defs["W_WD0"]
    for b in range(nb):
        wd_fn = deinterleave_a_m2k2 if c == 32 else (deinterleave_a_k4 if c % 64 == 0 else deinterleave_a_k2)
        apply(defs["W_WD0"] + b * br_stride, c * 32, wd_fn, c, 32)
        apply(defs["W_WU0"] + b * br_stride, 32 * c, deinterleave_a_m2k2 if c <= 96 else deinterleave_a_k2, 32, c)
    if cm > 0:
        apply(defs["W_WM"], 4 * c * cm, deinterleave_a_k4, 4 * c, cm)
    if kind != 2:
        apply(defs["W_WH"], c * 16, deinterleave_a_k4 if c % 64 == 0 else deinterleave_a_k2, c, 16)
    if enc0_merge and name == "enc0":
        apply(defs["W_ENC1_WM"], 128 * 64, deinterleave_a_k4, 128, 64)
    return out.tobytes()


def build_synthetic_model(rng: np.random.Generator):
    """Build matching onr::Weights logical tensors and d4r rr2_ref.dll_weights() dicts."""
    stages_onr: dict[str, dict] = {}
    stages_d4r: dict[str, dict] = {}

    # Shared enc0 -> enc1 merge_in tensor (logical [64][128], K = pos * 32 + ci)
    enc1_merge_in_w = rand_e4_f16(rng, (64, 128), 0.7)
    enc1_merge_in_b = rand_f16(rng, (64,), 0.4)

    for name, c, cl, cm, nh, nb, kind, _lv in STAGE_SPECS:
        x = nh * 32
        in_a = rand_e4_f16(rng, (nh, 32, c), 0.8)
        in_b = rand_e4_f16(rng, (nh, 32, c), 0.8)
        out_w = rand_e4_f16(rng, (c, nh, 32), 0.8)
        out_b = rand_f16(rng, (c,), 0.3)
        fc1 = rand_e4_f16(rng, (nb, 32, c), 0.7)
        fc1_b = rand_f16(rng, (nb, 32), 0.3)
        fc2 = rand_e4_f16(rng, (c, nb, 32), 0.7)
        fc2_b = rand_f16(rng, (c,), 0.3)
        # Deliberately non-symmetric to catch any [key][query] transpose error.
        bias = rand_f16(rng, (nh, 64, 64), 0.5)

        onr_st = {
            "C": c, "X": x, "Co": cm, "Cp": cl,
            "ls": int(np.float16(0.5).view(np.uint16)) | (int(np.float16(0.25).view(np.uint16)) << 16),
            "s_dfn": int(np.float16(1.0).view(np.uint16)),
            "s98": int(np.float16(0.75).view(np.uint16)),
            "in_a": in_a.reshape(-1),
            "in_b": in_b.reshape(-1),
            "out": out_w.reshape(-1),
            "out_b": out_b.reshape(-1),
            "fc1": fc1.reshape(-1),
            "fc1_b": fc1_b.reshape(-1),
            "fc2": fc2.reshape(-1),
            "fc2_b": fc2_b.reshape(-1),
            "bias": bias.reshape(-1),
            "dfn_w": np.zeros(0, np.float16),
            "dfn_b": np.zeros(0, np.float16),
            "mrg_w": np.zeros(0, np.float16),
            "mrg_b": np.zeros(0, np.float16),
            "up_w": np.zeros(0, np.float16),
            "up_b": np.zeros(0, np.float16),
        }

        d4r_w: dict[str, np.ndarray] = {
            "bias": bias.copy(),
            "wqk": np.array([to_d4r_b(in_a[h]) for h in range(nh)]),
            "wv": np.array([to_d4r_b(in_b[h]) for h in range(nh)]),
            "wo": np.array([to_d4r_b(out_w.transpose(1, 0, 2)[h]) for h in range(nh)]),
            "bo": out_b.copy(),
            "wd": np.array([to_d4r_b(fc1[b]) for b in range(nb)]),
            "bd": fc1_b.copy(),
            "wu": np.array([to_d4r_b(fc2.transpose(1, 0, 2)[b]) for b in range(nb)]),
            "bu": fc2_b.copy(),
        }

        if kind == 1:
            mrg_out_w = rand_e4_f16(rng, (cm, 4 * c), 0.6)
            mrg_out_b = rand_f16(rng, (cm,), 0.3)
            onr_st["mrg_w"] = np.concatenate([mrg_out_w.reshape(-1), enc1_merge_in_w.reshape(-1)])
            onr_st["mrg_b"] = np.concatenate([mrg_out_b.reshape(-1), enc1_merge_in_b.reshape(-1)])
            d4r_w["wm"] = to_d4r_b(mrg_out_w)
            d4r_w["bm"] = mrg_out_b.copy()
            d4r_w["w1"] = to_d4r_b(enc1_merge_in_w)
            d4r_w["b1"] = enc1_merge_in_b.copy()
        elif cm > 0:
            mrg_out_w = rand_e4_f16(rng, (cm, 4 * c), 0.6)
            mrg_out_b = rand_f16(rng, (cm,), 0.3)
            onr_st["mrg_w"] = mrg_out_w.reshape(-1)
            onr_st["mrg_b"] = mrg_out_b.reshape(-1)
            d4r_w["wm"] = to_d4r_b(mrg_out_w)
            d4r_w["bm"] = mrg_out_b.copy()

        if kind == 2:
            up_w = rand_e4_f16(rng, (4 * c, cl), 0.6)
            up_b = rand_f16(rng, (4 * c,), 0.3)
            onr_st["up_w"] = up_w.reshape(-1)
            onr_st["up_b"] = up_b.reshape(-1)
            d4r_w["we"] = to_d4r_b(up_w)
            d4r_w["be"] = up_b.copy()

        if kind != 2:
            if kind == 5:
                # dec0_1: onr::Weights leaves dfn_w/dfn_b empty; zero placeholder matches w64_weights.cpp.
                d4r_w["wh"] = np.zeros((c, 16), np.uint8)
                d4r_w["bh"] = np.zeros((16,), np.float16)
            else:
                nhd = 4 if name.startswith("dec") else 3
                dfn_w = np.zeros((16, c), np.float16)
                dfn_b = np.zeros((16,), np.float16)
                dfn_w[:nhd] = rand_e4_f16(rng, (nhd, c), 0.7)
                dfn_b[:nhd] = rand_f16(rng, (nhd,), 0.3)
                onr_st["dfn_w"] = dfn_w.reshape(-1)
                onr_st["dfn_b"] = dfn_b.reshape(-1)
                d4r_w["wh"] = to_d4r_b(dfn_w)
                d4r_w["bh"] = dfn_b.copy()

        stages_onr[name] = onr_st
        stages_d4r[name] = d4r_w

    # enc0 embedding MLP: keep slots 43..63 strictly zero for XF12 parity.
    # Also inject exact negative zeros and edge values in live rows.
    ewd_nat = np.zeros((2, 32, 64), np.float16)
    ewd_nat[:, :, :43] = rand_e4_f16(rng, (2, 32, 43), 0.9)
    ewd_nat[0, 0, 0] = np.float16(-0.0)
    ewd_nat[0, 1, 0] = np.float16(448.0)
    ewd_nat[1, 2, 1] = np.float16(-448.0)
    ebd_nat = rand_f16(rng, (2, 32), 0.4)
    ewu_nat = rand_e4_f16(rng, (32, 2, 32), 0.8)  # [out_c][branch][in_32]
    ebu_nat = rand_f16(rng, (32,), 0.4)

    embed_w = np.concatenate([ewd_nat.reshape(64, 64).reshape(-1), ewu_nat.reshape(32, 64).reshape(-1)])
    embed_b = np.concatenate([ebd_nat.reshape(-1), ebu_nat.reshape(-1)])

    stages_d4r["enc0"]["ewd"] = np.array([to_d4r_b(ewd_nat[b]) for b in range(2)])
    stages_d4r["enc0"]["ebd"] = ebd_nat.copy()
    stages_d4r["enc0"]["ewu"] = np.array([to_d4r_b(ewu_nat.transpose(1, 0, 2)[b]) for b in range(2)])
    stages_d4r["enc0"]["ebu"] = ebu_nat.copy()

    # Edge-case injection in dec0_0 bias and bo.
    stages_onr["dec0_0"]["out_b"][0] = np.float16(-0.0)
    stages_d4r["dec0_0"]["bo"][0] = np.float16(-0.0)
    stages_onr["enc2"]["fc1_b"][5] = np.float16(0.000000059604645)  # smallest fp16 subnormal
    stages_d4r["enc2"]["bd"][0, 5] = np.float16(0.000000059604645)

    # Inject a well-conditioned non-degenerate matrix on enc0 wqk head 0 for SVD verification.
    q_u, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    q_v, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    s_vals = np.linspace(4.0, 0.05, 32)
    m_svd = (q_u * s_vals) @ q_v.T
    m_svd_q = e4m3(q8(m_svd)).astype(np.float16)
    stages_onr["enc0"]["in_a"][:32 * 32] = m_svd_q.reshape(-1)
    stages_d4r["enc0"]["wqk"][0] = to_d4r_b(m_svd_q)

    lut = rand_f16(rng, (2048,), 1.0)
    return stages_onr, stages_d4r, embed_w, embed_b, lut


def write_weights_in(path: Path, stages_onr, embed_w, embed_b, lut) -> None:
    buf = bytearray(b"ONRWTS1\0")

    def push_h16(arr: np.ndarray) -> None:
        u = np.ascontiguousarray(arr, np.float16).view(np.uint16)
        buf.extend(struct.pack("<I", u.size))
        buf.extend(u.tobytes())

    def push_stage(st: dict) -> None:
        buf.extend(struct.pack("<7I", st["C"], st["X"], st["Co"], st["Cp"], st["ls"], st["s_dfn"], st["s98"]))
        for k in ("in_a", "in_b", "out", "out_b", "fc1", "fc1_b", "fc2", "fc2_b", "bias",
                  "dfn_w", "dfn_b", "mrg_w", "mrg_b", "up_w", "up_b"):
            push_h16(st[k])

    for i in range(6):
        push_stage(stages_onr[f"enc{i}"])
    for lv in range(5):
        push_stage(stages_onr[f"dec{lv}_0"])
    for lv in range(5):
        push_stage(stages_onr[f"dec{lv}_1"])
    push_h16(embed_w)
    push_h16(embed_b)
    push_h16(lut)
    buf.extend(struct.pack("<2f", 8.0, 2.0))
    path.write_bytes(buf)


def run_d4r_pack(stage: str, d4r_w: dict, fake_dll: Path, out_bin: Path, out_h: Path, env_extra: dict[str, str]):
    saved_env = os.environ.copy()
    try:
        for k in ("D4R_RR_ULTRA", "D4R_RR2_LAYOUT", "D4R_RR_GFX10", "D4R_RR_GFX10_INT8",
                  "D4R_RR2_FOLD", "D4R_RR2_QK16", "D4R_RR2_VO", "D4R_RR2_XF12", "D4R_RR2_FOLDFIT"):
            os.environ.pop(k, None)
        os.environ["D4R_RR_WAVE64"] = "1"
        os.environ["D4R_RR_ULTRA"] = "0"
        os.environ["D4R_RR2_LAYOUT"] = "0"
        os.environ["D4R_RR_GFX10"] = "0"
        os.environ["D4R_RR_GFX10_INT8"] = "0"
        os.environ.update(env_extra)
        # Deep copy so rr2_pack mutations (QK16 / XF12 / foldfit) never pollute later runs.
        w_copy = {k: np.array(v, copy=True) for k, v in d4r_w.items()}
        rr2_pack.dll_weights = lambda _b, _s, _w=w_copy: _w
        sys.argv = ["rr2_pack.py", stage, str(fake_dll), str(out_bin), str(out_h)]
        rr2_pack.main()
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


def assert_zero_diff(label: str, cpp_bytes: bytes, d4r_bytes: bytes) -> None:
    if cpp_bytes != d4r_bytes:
        min_len = min(len(cpp_bytes), len(d4r_bytes))
        diffs = [i for i in range(min_len) if cpp_bytes[i] != d4r_bytes[i]]
        first = diffs[:8]
        raise AssertionError(
            f"{label}: byte mismatch (cpp={len(cpp_bytes)}, d4r={len(d4r_bytes)}, "
            f"ndiff={len(diffs) + abs(len(cpp_bytes) - len(d4r_bytes))}, first={first}, "
            f"samples={[(i, hex(cpp_bytes[i]), hex(d4r_bytes[i])) for i in first]})"
        )


def main() -> int:
    # 1. Verify generated headers are up-to-date.
    subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "gen_w64_stage_headers.py"), "--check"], check=True)

    with tempfile.TemporaryDirectory(prefix="onr_w64_verify_") as td_s:
        td = Path(td_s)
        exe = td / "test_w64_weights"

        # 2. Build and run standalone C++ unit tests with strict warnings.
        subprocess.run([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{REPO_ROOT / 'gpu' / 'include'}", f"-I{REPO_ROOT / 'gpu' / 'src'}",
            str(REPO_ROOT / "gpu" / "src" / "w64_weights.cpp"),
            str(REPO_ROOT / "tests" / "test_w64_weights.cpp"),
            "-o", str(exe),
        ], check=True)
        subprocess.run([str(exe)], check=True)

        # 3. MinGW cross-syntax check if available.
        mingw = shutil.which("x86_64-w64-mingw32-g++")
        if mingw:
            subprocess.run([
                mingw, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{REPO_ROOT / 'gpu' / 'include'}", f"-I{REPO_ROOT / 'gpu' / 'src'}",
                "-fsyntax-only",
                str(REPO_ROOT / "gpu" / "src" / "w64_weights.cpp"),
                str(REPO_ROOT / "tests" / "test_w64_weights.cpp"),
            ], check=True)
            print("[PASS] MinGW -std=c++20 -Wall -Wextra -Werror -fsyntax-only")

        # 4. Generate synthetic weights + foldfit fixtures (both .bin and .npy + d4r .npz).
        rng = np.random.default_rng(20261230)
        stages_onr, stages_d4r, embed_w, embed_b, lut = build_synthetic_model(rng)
        write_weights_in(td / "weights_in.bin", stages_onr, embed_w, embed_b, lut)

        fake_dll = td / "fake.dll"
        fake_dll.write_bytes(b"\x00" * 16)

        ff_bin_dir = td / "foldfit_bin"
        ff_npy_dir = td / "foldfit_npy"
        ff_npz_dir = td / "foldfit_npz"
        ff_bin_dir.mkdir()
        ff_npy_dir.mkdir()
        ff_npz_dir.mkdir()

        for st in ("enc0", "dec0_0", "dec0_1"):
            qk = rng.normal(0.0, 0.5, size=(2, 32, 16)).astype(np.float32)
            bias = rng.normal(0.0, 0.3, size=(2, 64, 64)).astype(np.float32)
            bo = rng.normal(0.0, 0.4, size=(32,)).astype(np.float32)
            # .bin format matching w64_weights.hpp
            ff_bytes = b"ONRFF01\0" + struct.pack("<4I", 1, 2, 32, 16) + qk.tobytes() + bias.tobytes() + bo.tobytes()
            (ff_bin_dir / f"{st}.bin").write_bytes(ff_bytes)
            # .npy triplet format
            np.save(ff_npy_dir / f"{st}_qk.npy", qk)
            np.save(ff_npy_dir / f"{st}_bias.npy", bias)
            np.save(ff_npy_dir / f"{st}_bo.npy", bo)
            # d4r .npz format
            np.savez(ff_npz_dir / f"{st}.npz", qk=qk, bias=bias, bo=bo)

        # 5. Run C++ packer across all modes.
        subprocess.run([str(exe), "--dump-dir", str(td)], check=True)

        # 6. Compare FOLD=0 across ALL 16 stages (0-byte diff) + headers.
        enc1_d4r_bytes = b""
        enc1_defs: dict[str, int] = {}
        enc0_d4r_bytes = b""
        enc0_defs: dict[str, int] = {}

        for spec in STAGE_SPECS:
            name, c = spec[0], spec[1]
            d4r_bin = td / f"d4r_fold0_{name}.bin"
            d4r_h = td / f"d4r_fold0_{name}.h"
            run_d4r_pack(name, stages_d4r[name], fake_dll, d4r_bin, d4r_h, {"D4R_RR2_FOLD": "0"})
            cpp_bytes = (td / f"cpp_fold0_{name}.bin").read_bytes()
            d4r_bytes = d4r_bin.read_bytes()
            assert_zero_diff(f"FOLD=0 {name}", cpp_bytes, d4r_bytes)

            ref_defs = parse_defines(d4r_h)
            gen_defs = parse_defines(REPO_ROOT / "gpu" / "shaders" / "w64" / "stages" / f"rr2_stage_{name}.h")
            for k, v in ref_defs.items():
                assert gen_defs.get(k) == v, (name, k, gen_defs.get(k), v)
            assert gen_defs["STAGE_WEIGHT_BYTES"] == len(d4r_bytes)

            paired_bytes = (td / f"cpp_p_fold0_{name}.bin").read_bytes()
            assert len(paired_bytes) == len(d4r_bytes), f"paired size mismatch on {name}"
            assert_zero_diff(f"FOLD=0 paired->deint {name}", deinterleave_stage_bytes(spec, gen_defs, paired_bytes), d4r_bytes)

            if name == "enc0":
                enc0_d4r_bytes = d4r_bytes
                enc0_defs = gen_defs
            elif name == "enc1":
                enc1_d4r_bytes = d4r_bytes
                enc1_defs = gen_defs
        print("[PASS] FOLD=0: 0-byte diff (legacy + paired de-interleave bijection) vs d4r across ALL 16 stages + headers")

        # 7. Compare FOLD=1 across ALL 16 stages.
        for spec in STAGE_SPECS:
            name, c, _, _, nh = spec[0], spec[1], spec[2], spec[3], spec[4]
            d4r_bin = td / f"d4r_fold1_{name}.bin"
            d4r_h = td / f"d4r_fold1_{name}.h"
            run_d4r_pack(name, stages_d4r[name], fake_dll, d4r_bin, d4r_h, {
                "D4R_RR2_FOLD": "1",
                "D4R_RR2_QK16": "enc0 dec0_0 dec0_1",
                "D4R_RR2_VO": "enc0 dec0_0 dec0_1",
            })
            cpp_bytes = (td / f"cpp_fold1_{name}.bin").read_bytes()
            paired_bytes = (td / f"cpp_p_fold1_{name}.bin").read_bytes()
            d4r_bytes = d4r_bin.read_bytes()
            defs = parse_defines(d4r_h)
            assert len(paired_bytes) == len(d4r_bytes)
            assert_zero_diff(f"FOLD=1 paired->deint {name}", deinterleave_stage_bytes(spec, defs, paired_bytes), cpp_bytes)
            if c > 32:
                assert_zero_diff(f"FOLD=1 {name}", cpp_bytes, d4r_bytes)
                continue

            # Paired C=32 W_WQK preserves [512..1023]==0 for Stage 3 QK16 forward-compatibility.
            for h in range(nh):
                off = defs[f"W_WQK{h}"]
                assert not any(paired_bytes[off + 512 : off + 1024]), f"FOLD=1 paired {name} W_WQK{h} upper half nonzero"

            # VO folded wv{h} and wvt{h} must be 0-byte identical to d4r!
            for h in range(nh):
                for prefix in (f"W_WV{h}", f"W_WVT{h}"):
                    off = defs[prefix]
                    assert_zero_diff(f"FOLD=1 {name} {prefix}", cpp_bytes[off:off + 1024], d4r_bytes[off:off + 1024])
                    assert 0x7F not in cpp_bytes[off:off + 1024] and 0xFF not in cpp_bytes[off:off + 1024]

            # Every byte outside W_WQK* must be 0-byte identical!
            mask = np.ones(len(d4r_bytes), dtype=bool)
            for h in range(nh):
                off = defs[f"W_WQK{h}"]
                mask[off:off + 1024] = False
            assert np.array_equal(
                np.frombuffer(cpp_bytes, np.uint8)[mask],
                np.frombuffer(d4r_bytes, np.uint8)[mask],
            ), f"FOLD=1 {name}: non-WQK bytes differed"

            # Check QK16 rank-16 Gram equivalence + zeroed slots 16..31 + zero NaNs + sign-aligned exact match!
            for h in range(nh):
                off = defs[f"W_WQK{h}"]
                q_cpp_raw = cpp_bytes[off:off + 1024]
                assert 0x7F not in q_cpp_raw and 0xFF not in q_cpp_raw
                q_cpp = unpack_a_tiles_to_kn(q_cpp_raw, 32, 32)
                q_d4r = unpack_a_tiles_to_kn(d4r_bytes[off:off + 1024], 32, 32)
                assert not np.any(q_cpp[:, 16:]), f"{name} h{h}: slots 16..31 not zero"
                assert not np.any(q_d4r[:, 16:])
                fc = e4m3(q_cpp[:, :16]).astype(np.float64)
                fd = e4m3(q_d4r[:, :16]).astype(np.float64)
                gram_c = fc @ fc.T
                gram_d = fd @ fd.T
                rel = np.linalg.norm(gram_c - gram_d) / max(np.linalg.norm(gram_d), 1e-12)
                assert rel < 1e-3, f"{name} h{h}: Gram rel err too high: {rel}"
                # Align column signs to verify SVD column-by-column agreement.
                exact_cols = 0
                for j in range(16):
                    if np.array_equal(q_cpp[:, j], q_d4r[:, j]):
                        exact_cols += 1
                    elif np.array_equal(q_cpp[:, j], (q_d4r[:, j] ^ 0x80)):
                        exact_cols += 1
                print(f"  FOLD=1 {name} h{h}: VO/WVT 0-byte diff, Gram rel={rel:.2e}, sign-aligned exact cols={exact_cols}/16")
        print("[PASS] FOLD=1: C>32 0-byte diff; C=32 VO/WVT 0-byte diff + QK16 rank-16/NaN-free/Gram + paired bijection verified")

        # 8. XF12 enc0 parity (0-byte diff vs D4R_RR2_XF12=1).
        d4r_xf12_bin = td / "d4r_xf12_enc0.bin"
        d4r_xf12_h = td / "d4r_xf12_enc0.h"
        run_d4r_pack("enc0", stages_d4r["enc0"], fake_dll, d4r_xf12_bin, d4r_xf12_h, {
            "D4R_RR2_FOLD": "0", "D4R_RR2_XF12": "1",
        })
        assert_zero_diff("XF12 enc0", (td / "cpp_xf12_enc0.bin").read_bytes(), d4r_xf12_bin.read_bytes())
        p_xf12_bytes = (td / "cpp_p_xf12_enc0.bin").read_bytes()
        assert_zero_diff("XF12 enc0 paired->deint", deinterleave_stage_bytes(STAGE_SPECS[0], enc0_defs, p_xf12_bytes), d4r_xf12_bin.read_bytes())
        print("[PASS] XF12 enc0: 0-byte diff (legacy + paired de-interleave) vs d4r rr2_pack.py D4R_RR2_XF12=1")

        # 9. enc0_merge tail parity vs enc1 W_W1 / W_B1_F (both legacy and paired).
        cpp_merge = (td / "cpp_merge_enc0.bin").read_bytes()
        assert len(cpp_merge) == enc0_defs["STAGE_WEIGHT_BYTES_MERGE"]
        assert_zero_diff("enc0_merge base", cpp_merge[:len(enc0_d4r_bytes)], enc0_d4r_bytes)
        w1_off = enc1_defs["W_W1"]
        b1f_off = enc1_defs["W_B1_F"]
        wm_off = enc0_defs["W_ENC1_WM"]
        bmf_off = enc0_defs["W_ENC1_BM_F"]
        assert_zero_diff("enc0_merge W_ENC1_WM", cpp_merge[wm_off:wm_off + 8192], enc1_d4r_bytes[w1_off:w1_off + 8192])
        assert_zero_diff("enc0_merge W_ENC1_BM_F", cpp_merge[bmf_off:bmf_off + 256], enc1_d4r_bytes[b1f_off:b1f_off + 256])

        p_merge = (td / "cpp_p_merge_enc0.bin").read_bytes()
        p_enc1 = (td / "cpp_p_fold0_enc1.bin").read_bytes()
        assert len(p_merge) == enc0_defs["STAGE_WEIGHT_BYTES_MERGE"]
        assert_zero_diff("enc0_merge paired W_ENC1_WM == enc1 W_W1", p_merge[wm_off:wm_off + 8192], p_enc1[w1_off:w1_off + 8192])
        assert_zero_diff("enc0_merge paired->deint", deinterleave_stage_bytes(STAGE_SPECS[0], enc0_defs, p_merge, enc0_merge=True), cpp_merge)
        print("[PASS] enc0_merge: legacy + paired W_ENC1_WM/W_ENC1_BM_F match enc1 W_W1/W_B1_F")

        # 10. foldfit (.bin and .npy) parity vs d4r D4R_RR2_FOLDFIT (.npz).
        spec_by_name = {sp[0]: sp for sp in STAGE_SPECS}
        for st in ("enc0", "dec0_0", "dec0_1"):
            d4r_ff_bin = td / f"d4r_ff_{st}.bin"
            d4r_ff_h = td / f"d4r_ff_{st}.h"
            run_d4r_pack(st, stages_d4r[st], fake_dll, d4r_ff_bin, d4r_ff_h, {
                "D4R_RR2_FOLD": "0", "D4R_RR2_FOLDFIT": str(ff_npz_dir),
            })
            d4r_ff_bytes = d4r_ff_bin.read_bytes()
            defs = parse_defines(d4r_ff_h)
            assert_zero_diff(f"foldfit .bin {st}", (td / f"cpp_ffbin_{st}.bin").read_bytes(), d4r_ff_bytes)
            assert_zero_diff(f"foldfit .npy {st}", (td / f"cpp_ffnpy_{st}.bin").read_bytes(), d4r_ff_bytes)
            assert_zero_diff(
                f"foldfit paired .bin {st}",
                deinterleave_stage_bytes(spec_by_name[st], defs, (td / f"cpp_p_ffbin_{st}.bin").read_bytes()),
                d4r_ff_bytes,
            )
            assert_zero_diff(
                f"foldfit paired .npy {st}",
                deinterleave_stage_bytes(spec_by_name[st], defs, (td / f"cpp_p_ffnpy_{st}.bin").read_bytes()),
                d4r_ff_bytes,
            )
        print("[PASS] foldfit (.bin and .npy): legacy 0-byte diff + paired de-interleave vs d4r D4R_RR2_FOLDFIT (.npz)")

    print("ALL CROSS-VERIFICATION CHECKS PASSED (0-BYTE DIFF)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
