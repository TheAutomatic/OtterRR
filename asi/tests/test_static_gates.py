#!/usr/bin/env python3
"""Unit tests for tools/fp8_mix_check.py and tools/check_aco_set.py static gates."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tool(name: str):
    path = REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


fp8_mix_check = _load_tool("fp8_mix_check")
check_aco_set = _load_tool("check_aco_set")


def _spv_inst(opcode: int, *ops: int) -> bytes:
    wc = 1 + len(ops)
    return struct.pack(f"<{wc}I", (wc << 16) | opcode, *ops)


def _make_fp8_spv(*, sat_converts: int = 0, plain_converts: int = 0, use_group: bool = False, use_vec: bool = False) -> bytes:
    header = struct.pack("<5I", 0x07230203, 0x00010600, 0, 100, 0)
    body = bytearray()
    # %1 = OpTypeFloat 16, %2 = OpTypeFloat 8 Float8E4M3EXT (4214)
    # %3 = OpTypeVector %2 4 (optional), %4 = dummy src
    target_ty = 3 if use_vec else 2
    sat_ids = list(range(10, 10 + sat_converts))
    plain_ids = list(range(50, 50 + plain_converts))

    if use_group and sat_ids:
        body += _spv_inst(71, 90, 4216)  # OpDecorate %90 SaturatedToLargestFloat8NormalConversionEXT
        body += _spv_inst(75, 90, *sat_ids)  # OpGroupDecorate %90 ...
    else:
        for rid in sat_ids:
            body += _spv_inst(71, rid, 4216)

    body += _spv_inst(22, 1, 16)
    body += _spv_inst(22, 2, 8, 4214)
    if use_vec:
        body += _spv_inst(23, 3, 2, 4)
    for rid in sat_ids:
        body += _spv_inst(115, target_ty, rid, 4)
    for rid in plain_ids:
        body += _spv_inst(115, target_ty, rid, 4)
    return header + bytes(body)


class Fp8MixCheckTests(unittest.TestCase):
    def test_pure_saturating_and_pure_plain_pass(self):
        self.assertEqual(fp8_mix_check.inspect_spv(_make_fp8_spv(sat_converts=2)), (2, 0))
        self.assertEqual(fp8_mix_check.inspect_spv(_make_fp8_spv(plain_converts=3)), (0, 3))
        self.assertEqual(fp8_mix_check.inspect_spv(_make_fp8_spv()), (0, 0))

    def test_mixed_scalar_vector_and_group_fail(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "ok_sat.spv").write_bytes(_make_fp8_spv(sat_converts=2))
            (d / "ok_plain.spv").write_bytes(_make_fp8_spv(plain_converts=2))
            checked, fails = fp8_mix_check.check_paths([str(d)])
            self.assertEqual(checked, 2)
            self.assertEqual(fails, [])

            (d / "bad_mix.spv").write_bytes(_make_fp8_spv(sat_converts=1, plain_converts=1))
            (d / "bad_vec.spv").write_bytes(_make_fp8_spv(sat_converts=1, plain_converts=2, use_vec=True))
            (d / "bad_grp.spv").write_bytes(_make_fp8_spv(sat_converts=1, plain_converts=1, use_group=True))
            checked, fails = fp8_mix_check.check_paths([str(d)])
            self.assertEqual(checked, 5)
            self.assertEqual(len(fails), 3)


class CheckAcoSetTests(unittest.TestCase):
    def _build_fixture(self, root: Path, subdir: str = "shaders"):
        sdir = root / subdir
        sdir.mkdir(parents=True)
        files = {
            "enc0_stage_32_64_f_lt.spv": (b"SPV_SAMPLED_A", "sampled"),
            "d3d_ingest.spv": (b"SPV_VIEWS_B", "views"),
        }
        records = {}
        for name, (blob, layout) in files.items():
            (sdir / name).write_bytes(blob)
            key = check_aco_set.fnv(blob)
            records[key] = {"spv": name, "layout": layout, "record": f"{key}.nrp"}
        for target in ("gfx1200", "gfx1201"):
            d = root / "aco" / target / "openrr-d3d12-v1"
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps({"records": records}), encoding="utf-8")
            (d / "manifest.msgpack").write_bytes(b"\x80")
            for k in records:
                (d / f"{k}.nrp").write_bytes(b"NRPAL002")
        return records

    def test_valid_passes_both_layouts(self):
        for subdir in ("shaders", "shaders-aco"):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                self._build_fixture(root, subdir=subdir)
                count, bad = check_aco_set.check_aco_root(root)
                self.assertEqual(count, 2)
                self.assertEqual(bad, [])

    def test_missing_nrp_layout_mismatch_and_extra_file_fail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records = self._build_fixture(root)
            first_key = next(iter(records))
            d0 = root / "aco" / "gfx1200" / "openrr-d3d12-v1"
            (d0 / f"{first_key}.nrp").unlink()
            (root / "aco" / "gfx1201" / "openrr-d3d12-v1" / "stray.tmp").write_bytes(b"x")
            _, bad = check_aco_set.check_aco_root(root)
            self.assertEqual(len(bad), 2)
            self.assertTrue(any("gfx1200" in m and "no matching ACO record" in m for m in bad))
            self.assertTrue(any("gfx1201" in m and "do not ship" in m for m in bad))


if __name__ == "__main__":
    unittest.main()
