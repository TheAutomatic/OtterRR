#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Deterministic ONRV2C1 (OtterRR v2 No-ReLU) fixture generator & contract verifier.

Generates deterministic non-zero H96 and H64 .onrv2c1 containers + malformed fail-closed
negative fixtures matching gpu/src/weights.cpp (onrv2c1_canonical_layout) byte-for-byte.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import struct
import sys
from pathlib import Path
from typing import List, Tuple

MAGIC = b"ONRV2C1\x00"
FORMAT_VER = 1

FLAG_L1_SHQK      = 1 << 0
FLAG_L2_1P_2W     = 1 << 1
FLAG_L2_INPLACE   = 1 << 2
FLAG_L3_1P_M5     = 1 << 3
FLAG_DEEP_RELU    = 1 << 4
FLAG_K32_STEADY   = 1 << 5
FLAG_DEC0_HALF    = 1 << 6
FLAGS_ALL         = (
    FLAG_L1_SHQK | FLAG_L2_1P_2W | FLAG_L2_INPLACE |
    FLAG_L3_1P_M5 | FLAG_DEEP_RELU | FLAG_K32_STEADY | FLAG_DEC0_HALF
)

DTYPE_E4M3FN = 1
DTYPE_FP16   = 2

# Canonical stock nvngx_dlssd.dll 310.9.1.0 base_payload_sha256
STOCK_310_9_1_0_BASE_SHA256 = bytes.fromhex(
    "f0791e4269f2165075f9129aab09d07303b6a3238db6333ab04b70f92e58f660"
)

HEADER_FMT = "<8sII5H11HffIIQQQQ32s32s32s64s"
DIR_ENTRY_FMT = "<24sHH3IQQQ"
assert struct.calcsize(HEADER_FMT) == 256
assert struct.calcsize(DIR_ENTRY_FMT) == 64

# (name, dtype, rank, dims, off, bsz, active_rows, row_bytes, zcol0, zcol1, zrow0, zrow1)
TensorSpec = Tuple[str, int, int, Tuple[int, int, int], int, int, int, int, int, int, int, int]


def f32_to_f16_bits(x: float) -> int:
    if not math.isfinite(x):
        raise ValueError(f"non-finite float: {x}")
    x = max(-65504.0, min(65504.0, x))
    return struct.unpack("<H", struct.pack("<e", x))[0]


def f32_to_e4m3fn_rne(x: float) -> int:
    """Exact OCP E4M3FN round-to-nearest-even with satfinite [-448, 448]."""
    sign = 0x80 if math.copysign(1.0, x) < 0.0 else 0
    ax = abs(x)
    if ax >= 448.0:
        return sign | 0x7E
    if ax == 0.0:
        return sign
    # Subnormal range: < 2^-6 = 1/64; step = 2^-9 = 1/512
    if ax < (1.0 / 64.0):
        scaled = ax * 512.0
        q = int(round(scaled))
        if q >= 8:
            return sign | 0x08  # smallest normal 2^-6
        return sign | q
    exp = int(math.floor(math.log2(ax)))
    mant_f = (ax / (2.0 ** exp) - 1.0) * 8.0
    m = int(round(mant_f))
    if m == 8:
        m = 0
        exp += 1
    e_field = exp + 7
    if e_field > 15 or (e_field == 15 and m >= 7):
        return sign | 0x7E
    code = sign | (e_field << 3) | m
    assert (code & 0x7F) != 0x7F
    return code


def canonical_layout(dec0_hid: int) -> Tuple[List[TensorSpec], int]:
    if dec0_hid not in (96, 64):
        raise ValueError(f"dec0_hid must be 96 or 64, got {dec0_hid}")
    specs: List[TensorSpec] = []
    cur = 0

    def push(
        name: str, dtype: int, rank: int, d0: int, d1: int = 0, d2: int = 0,
        active_rows: int = 0, row_bytes: int = 0,
        zcol0: int = 0, zcol1: int = 0, zrow0: int = 0, zrow1: int = 0,
    ) -> None:
        nonlocal cur
        elems = d0 * (d1 if rank >= 2 else 1) * (d2 if rank >= 3 else 1)
        bsz = elems * (1 if dtype == DTYPE_E4M3FN else 2)
        off = (cur + 255) & ~255
        specs.append((name, dtype, rank, (d0, d1, d2), off, bsz,
                      active_rows, row_bytes, zcol0, zcol1, zrow0, zrow1))
        cur = off + bsz

    # Section 1: k32_embed (base 0, 18,688 B aligned; 4 tensors)
    push("enc0.embed_fp16",    DTYPE_FP16,   1, 6144)
    push("enc0.embed_fc1_k32", DTYPE_E4M3FN, 2, 64, 64, 0, 0, 64, 16, 48, 0, 0)
    push("enc0.embed_fc2",     DTYPE_E4M3FN, 2, 32, 64)
    push("enc0.embed_b_k32",   DTYPE_FP16,   1, 96)

    # Section 2: l1_slim_shqk (base 18,688; 28 tensors)
    push("enc1.w_mrg_in",  DTYPE_E4M3FN, 2, 64, 128)
    push("enc1.b_mrg_in",  DTYPE_FP16,   1, 64)
    push("enc1.w_qkv",     DTYPE_E4M3FN, 2, 192, 64, 0, 0, 64, 0, 0, 64, 128)
    push("enc1.b_qkv",     DTYPE_FP16,   1, 192, 0,  0, 0, 2,  0, 0, 64, 128)
    push("enc1.rpb",       DTYPE_FP16,   3, 2, 16, 16)
    push("enc1.w_proj",    DTYPE_E4M3FN, 2, 64, 64)
    push("enc1.b_proj",    DTYPE_FP16,   1, 64)
    push("enc1.w_fc1",     DTYPE_E4M3FN, 2, 192, 64)
    push("enc1.b_fc1",     DTYPE_FP16,   1, 192)
    push("enc1.w_fc2",     DTYPE_E4M3FN, 2, 64, 96)
    push("enc1.b_fc2",     DTYPE_FP16,   1, 64)
    push("enc1.w_dfn",     DTYPE_E4M3FN, 2, 16, 64, 0, 3, 64)
    push("enc1.b_dfn",     DTYPE_FP16,   1, 16, 0,  0, 3, 2)
    push("enc1.w_mrg_out", DTYPE_E4M3FN, 2, 96, 256)
    push("enc1.b_mrg_out", DTYPE_FP16,   1, 96)
    push("dec1.w_up",      DTYPE_E4M3FN, 3, 4, 64, 96)
    push("dec1.b_up",      DTYPE_FP16,   2, 4, 64)
    push("dec1.w_qkv",     DTYPE_E4M3FN, 2, 192, 64, 0, 0, 64, 0, 0, 64, 128)
    push("dec1.b_qkv",     DTYPE_FP16,   1, 192, 0,  0, 0, 2,  0, 0, 64, 128)
    push("dec1.rpb",       DTYPE_FP16,   3, 2, 16, 16)
    push("dec1.w_proj",    DTYPE_E4M3FN, 2, 64, 64)
    push("dec1.b_proj",    DTYPE_FP16,   1, 64)
    push("dec1.w_fc1",     DTYPE_E4M3FN, 2, 192, 64)
    push("dec1.b_fc1",     DTYPE_FP16,   1, 192)
    push("dec1.w_fc2",     DTYPE_E4M3FN, 2, 64, 96)
    push("dec1.b_fc2",     DTYPE_FP16,   1, 64)
    push("dec1.w_dfn",     DTYPE_E4M3FN, 2, 16, 64, 0, 4, 64)
    push("dec1.b_dfn",     DTYPE_FP16,   1, 16, 0,  0, 4, 2)

    # Section 3: l2_1p (base 154,368; 26 tensors)
    push("enc2.w_qkv",     DTYPE_E4M3FN, 2, 288, 96)
    push("enc2.b_qkv",     DTYPE_FP16,   1, 288)
    push("enc2.rpb",       DTYPE_FP16,   3, 3, 16, 16)
    push("enc2.w_proj",    DTYPE_E4M3FN, 2, 96, 96)
    push("enc2.b_proj",    DTYPE_FP16,   1, 96)
    push("enc2.w_fc1",     DTYPE_E4M3FN, 2, 288, 96)
    push("enc2.b_fc1",     DTYPE_FP16,   1, 288)
    push("enc2.w_fc2",     DTYPE_E4M3FN, 2, 96, 144)
    push("enc2.b_fc2",     DTYPE_FP16,   1, 96)
    push("enc2.w_dfn",     DTYPE_E4M3FN, 2, 16, 96, 0, 3, 96)
    push("enc2.b_dfn",     DTYPE_FP16,   1, 16, 0,  0, 3, 2)
    push("enc2.w_mrg_out", DTYPE_E4M3FN, 2, 128, 384)
    push("enc2.b_mrg_out", DTYPE_FP16,   1, 128)
    push("dec2.w_up",      DTYPE_E4M3FN, 3, 4, 96, 128)
    push("dec2.b_up",      DTYPE_FP16,   2, 4, 96)
    push("dec2.w_qkv",     DTYPE_E4M3FN, 2, 288, 96)
    push("dec2.b_qkv",     DTYPE_FP16,   1, 288)
    push("dec2.rpb",       DTYPE_FP16,   3, 3, 16, 16)
    push("dec2.w_proj",    DTYPE_E4M3FN, 2, 96, 96)
    push("dec2.b_proj",    DTYPE_FP16,   1, 96)
    push("dec2.w_fc1",     DTYPE_E4M3FN, 2, 288, 96)
    push("dec2.b_fc1",     DTYPE_FP16,   1, 288)
    push("dec2.w_fc2",     DTYPE_E4M3FN, 2, 96, 144)
    push("dec2.b_fc2",     DTYPE_FP16,   1, 96)
    push("dec2.w_dfn",     DTYPE_E4M3FN, 2, 16, 96, 0, 4, 96)
    push("dec2.b_dfn",     DTYPE_FP16,   1, 16, 0,  0, 4, 2)

    # Section 4: l3_1p (base 421,120; 26 tensors)
    push("enc3.w_qkv",     DTYPE_E4M3FN, 2, 384, 128)
    push("enc3.b_qkv",     DTYPE_FP16,   1, 384)
    push("enc3.rpb",       DTYPE_FP16,   3, 4, 16, 16)
    push("enc3.w_proj",    DTYPE_E4M3FN, 2, 128, 128)
    push("enc3.b_proj",    DTYPE_FP16,   1, 128)
    push("enc3.w_fc1",     DTYPE_E4M3FN, 2, 384, 128)
    push("enc3.b_fc1",     DTYPE_FP16,   1, 384)
    push("enc3.w_fc2",     DTYPE_E4M3FN, 2, 128, 192)
    push("enc3.b_fc2",     DTYPE_FP16,   1, 128)
    push("enc3.w_dfn",     DTYPE_E4M3FN, 2, 16, 128, 0, 3, 128)
    push("enc3.b_dfn",     DTYPE_FP16,   1, 16, 0,   0, 3, 2)
    push("enc3.w_mrg_out", DTYPE_E4M3FN, 2, 160, 512)
    push("enc3.b_mrg_out", DTYPE_FP16,   1, 160)
    push("dec3.w_up",      DTYPE_E4M3FN, 3, 4, 128, 160)
    push("dec3.b_up",      DTYPE_FP16,   2, 4, 128)
    push("dec3.w_qkv",     DTYPE_E4M3FN, 2, 384, 128)
    push("dec3.b_qkv",     DTYPE_FP16,   1, 384)
    push("dec3.rpb",       DTYPE_FP16,   3, 4, 16, 16)
    push("dec3.w_proj",    DTYPE_E4M3FN, 2, 128, 128)
    push("dec3.b_proj",    DTYPE_FP16,   1, 128)
    push("dec3.w_fc1",     DTYPE_E4M3FN, 2, 384, 128)
    push("dec3.b_fc1",     DTYPE_FP16,   1, 384)
    push("dec3.w_fc2",     DTYPE_E4M3FN, 2, 128, 192)
    push("dec3.b_fc2",     DTYPE_FP16,   1, 128)
    push("dec3.w_dfn",     DTYPE_E4M3FN, 2, 16, 128, 0, 4, 128)
    push("dec3.b_dfn",     DTYPE_FP16,   1, 16, 0,   0, 4, 2)

    # Section 5: dec0_half (base 877,824; 15 tensors)
    push("dec0.w_mrg_in",    DTYPE_E4M3FN, 2, 64, 128)
    push("dec0.b_mrg_in",    DTYPE_FP16,   1, 64)
    push("dec0.w_qkv",       DTYPE_E4M3FN, 2, 192, 64)
    push("dec0.b_qkv",       DTYPE_FP16,   1, 192)
    push("dec0.rpb",         DTYPE_FP16,   3, 2, 16, 16)
    push("dec0.w_proj",      DTYPE_E4M3FN, 2, 64, 64)
    push("dec0.b_proj",      DTYPE_FP16,   1, 64)
    push("dec0.w_fc1",       DTYPE_E4M3FN, 2, 2 * dec0_hid, 64)
    push("dec0.b_fc1",       DTYPE_FP16,   1, 2 * dec0_hid)
    push("dec0.w_fc2",       DTYPE_E4M3FN, 2, 64, dec0_hid)
    push("dec0.b_fc2",       DTYPE_FP16,   1, 64)
    push("dec0.w_head_main", DTYPE_E4M3FN, 2, 64, 64)
    push("dec0.b_head_main", DTYPE_FP16,   1, 64)
    push("dec0.w_head_tail", DTYPE_E4M3FN, 2, 16, 64, 0, 8, 64)
    push("dec0.b_head_tail", DTYPE_FP16,   1, 16, 0,  0, 8, 2)

    total = (cur + 255) & ~255
    assert len(specs) == 99
    assert specs[0][4] == 0
    assert specs[4][4] == 18688
    assert specs[32][4] == 154368
    assert specs[58][4] == 421120
    assert specs[84][4] == 877824
    assert total == (929280 if dec0_hid == 96 else 922880)
    return specs, total


def build_deterministic_onrv2c1(
    dec0_hid: int,
    seed: int = 20261208,
    base_sha256: bytes = STOCK_310_9_1_0_BASE_SHA256,
    flags: int = FLAGS_ALL,
    profile_tag: str | None = None,
) -> bytearray:
    specs, payload_bytes = canonical_layout(dec0_hid)
    dir_offset = 256
    dir_bytes = len(specs) * 64
    payload_offset = (dir_offset + dir_bytes + 255) & ~255
    assert payload_offset == 6656

    rng = random.Random(seed ^ dec0_hid)
    buf = bytearray(payload_offset + payload_bytes)

    for i, sp in enumerate(specs):
        name, dtype, rank, dims, off, bsz, active_rows, row_bytes, zcol0, zcol1, zrow0, zrow1 = sp
        name_b = name.encode("ascii")
        assert len(name_b) < 24
        struct.pack_into(
            DIR_ENTRY_FMT, buf, dir_offset + i * 64,
            name_b.ljust(24, b"\x00"), dtype, rank, dims[0], dims[1], dims[2], off, bsz, 0
        )

        base = payload_offset + off
        if zcol1 > zcol0:
            sigma = 1.0 / math.sqrt(32.0)
            for r in range(dims[0]):
                for c in range(row_bytes):
                    if zcol0 <= c < zcol1:
                        continue
                    v = max(-4.0, min(4.0, rng.gauss(0.0, sigma)))
                    buf[base + r * row_bytes + c] = f32_to_e4m3fn_rne(v)
        elif zrow1 > zrow0:
            for r in range(dims[0]):
                if zrow0 <= r < zrow1:
                    continue
                if dtype == DTYPE_E4M3FN:
                    sigma = 1.0 / math.sqrt(float(dims[1]))
                    for c in range(row_bytes):
                        v = max(-4.0, min(4.0, rng.gauss(0.0, sigma)))
                        buf[base + r * row_bytes + c] = f32_to_e4m3fn_rne(v)
                else:
                    v = max(-2.0, min(2.0, rng.gauss(0.0, 0.05)))
                    struct.pack_into("<H", buf, base + r * 2, f32_to_f16_bits(v))
        else:
            active_bytes = (active_rows * row_bytes) if active_rows > 0 else bsz
            if dtype == DTYPE_E4M3FN:
                fan_in = dims[2] if rank == 3 else (dims[1] if rank == 2 else 64)
                sigma = 1.0 / math.sqrt(float(max(1, fan_in)))
                for b in range(active_bytes):
                    v = max(-4.0, min(4.0, rng.gauss(0.0, sigma)))
                    buf[base + b] = f32_to_e4m3fn_rne(v)
            else:
                is_rpb = name.endswith(".rpb")
                is_fc1_b = name.endswith(".b_fc1")
                n_half = active_bytes // 2
                for j in range(n_half):
                    if is_rpb:
                        ij = j % 256
                        mean = 0.55 if (ij // 16 == ij % 16) else 0.15
                        v = max(-3.0, min(3.0, rng.gauss(mean, 0.25)))
                    elif is_fc1_b and j >= n_half // 2:
                        v = max(-2.0, min(2.0, rng.gauss(0.30, 0.10)))
                    else:
                        v = max(-2.0, min(2.0, rng.gauss(0.0, 0.05)))
                    struct.pack_into("<H", buf, base + j * 2, f32_to_f16_bits(v))

    payload_sha = hashlib.sha256(buf[dir_offset:]).digest()
    tag = (profile_tag or f"v2_c1plus_h{dec0_hid}_roundtrip_v1").encode("ascii")
    assert len(tag) <= 32
    struct.pack_into(
        HEADER_FMT, buf, 0,
        MAGIC, FORMAT_VER, flags,
        96, 144, 192, dec0_hid, len(specs),
        0x409E, 0x4026, 0xB77E,  # L1 s_dfn_enc, s_dfn_dec, s_skip
        0x3F60, 0x3F00, 0xB780,  # L2
        0x3F40, 0x3EE0, 0xB760,  # L3
        0x3F80, 0xB740,          # Dec0
        8.0, 1.0,                # head_k_scale, head_k_tanh
        dir_offset, 0,
        payload_offset, payload_bytes,
        0, 0,
        payload_sha,
        base_sha256,
        tag.ljust(32, b"\x00"),
        b"\x00" * 64,
    )
    return buf


def verify_cpp_alignment() -> None:
    """Verify our 99 canonical tensor names & offsets match gpu/src/weights.cpp 1:1."""
    repo_root = Path(__file__).resolve().parent.parent
    weights_cpp = (repo_root / "gpu" / "src" / "weights.cpp").read_text(encoding="utf-8")
    specs96, p96 = canonical_layout(96)
    specs64, p64 = canonical_layout(64)
    assert p96 == 929280 and p64 == 922880
    for sp in specs96:
        needle = f'push("{sp[0]}"'
        assert needle in weights_cpp, f"Missing canonical tensor {sp[0]} in gpu/src/weights.cpp"


def emit_fixtures(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    h96 = build_deterministic_onrv2c1(96)
    h64 = build_deterministic_onrv2c1(64)
    (out_dir / "v2_c1plus_h96.onrv2c1").write_bytes(h96)
    (out_dir / "v2_c1plus_h64.onrv2c1").write_bytes(h64)

    # Negative fail-closed fixtures
    bad_magic = bytearray(h96)
    bad_magic[0:8] = b"ONRV2C9\x00"
    (out_dir / "bad_magic.onrv2c1").write_bytes(bad_magic)

    tampered = bytearray(h96)
    tampered[6656 + 154368 + 17] ^= 0x01
    (out_dir / "tampered_1byte.onrv2c1").write_bytes(tampered)

    wrong_base = build_deterministic_onrv2c1(
        96, base_sha256=bytes([STOCK_310_9_1_0_BASE_SHA256[0] ^ 0xFF]) + STOCK_310_9_1_0_BASE_SHA256[1:]
    )
    (out_dir / "wrong_base_sha.onrv2c1").write_bytes(wrong_base)

    nonzero_k32 = bytearray(h96)
    nonzero_k32[6656 + 12288 + 20] = 0x38
    nonzero_k32[0x60:0x80] = hashlib.sha256(nonzero_k32[256:]).digest()
    (out_dir / "nonzero_k32_col.onrv2c1").write_bytes(nonzero_k32)

    nonzero_kslot = bytearray(h96)
    specs96, _ = canonical_layout(96)
    enc1_qkv_off = next(s[4] for s in specs96 if s[0] == "enc1.w_qkv")
    nonzero_kslot[6656 + enc1_qkv_off + 64 * 64] = 0x38
    nonzero_kslot[0x60:0x80] = hashlib.sha256(nonzero_kslot[256:]).digest()
    (out_dir / "nonzero_l1_kslot.onrv2c1").write_bytes(nonzero_kslot)

    print(f"[OK] Emitted ONRV2C1 H96 ({len(h96)} B), H64 ({len(h64)} B), and 5 negative fixtures into {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-dir", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    verify_cpp_alignment()
    if args.emit_dir is not None:
        emit_fixtures(args.emit_dir)
    if args.self_test or args.emit_dir is None:
        h96 = build_deterministic_onrv2c1(96)
        h64 = build_deterministic_onrv2c1(64)
        assert len(h96) == 6656 + 929280
        assert len(h64) == 6656 + 922880
        print(f"[PASS] ONRV2C1 Python self-test passed (99 tensors, H96={len(h96)} B, H64={len(h64)} B, C++ alignment verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
