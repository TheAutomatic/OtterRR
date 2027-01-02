#!/usr/bin/env python3
"""Unit tests for tools/fp8_mix_check.py and tools/check_aco_set.py static gates."""
import ast
import importlib.util
import json
from pathlib import Path
import re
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


class W64StemLockstepTests(unittest.TestCase):
    """Enforce 1:1 lockstep between gpu/shaders/w64/w64_*.comp, build_asi.sh w64_aco_shaders,
    and gpu/src/rr_radv_spirv.hpp (both kNativeOnly and kWave64)."""

    @staticmethod
    def _extract_brace_w64_stems(text: str, marker: str):
        idx = text.find(marker)
        assert idx != -1, f"marker not found: {marker}"
        start = text.index("{", idx)
        end = text.index("};", start)
        block = text[start:end]
        return re.findall(r'"(w64_[A-Za-z0-9_]+)"', block)

    def test_w64_stems_lockstep_across_shaders_build_and_radv(self):
        w64_dir = REPO_ROOT / "gpu" / "shaders" / "w64"
        comp_list = sorted(p.stem for p in w64_dir.glob("w64_*.comp"))
        comp_set = set(comp_list)
        self.assertGreaterEqual(len(comp_set), 60)

        build_sh = (REPO_ROOT / "asi" / "build" / "build_asi.sh").read_text(encoding="utf-8")
        m_aco = re.search(r"w64_aco_shaders=\(([^)]*)\)", build_sh, re.DOTALL)
        self.assertIsNotNone(m_aco, "w64_aco_shaders=(...) not found in asi/build/build_asi.sh")
        aco_list = m_aco.group(1).split()
        self.assertEqual(len(aco_list), len(set(aco_list)), "duplicate entries in build_asi.sh w64_aco_shaders")
        self.assertEqual(set(aco_list), comp_set,
                         f"build_asi.sh w64_aco_shaders drift: missing={sorted(comp_set - set(aco_list))}, extra={sorted(set(aco_list) - comp_set)}")

        m_tw = re.search(r"w64_turns_wave64_shaders=\(([^)]*)\)", build_sh, re.DOTALL)
        m_tn = re.search(r"w64_turns_native_shaders=\(([^)]*)\)", build_sh, re.DOTALL)
        m_tl = re.search(r"w64_turns_local_shaders=\(([^)]*)\)", build_sh, re.DOTALL)
        self.assertIsNotNone(m_tw)
        self.assertIsNotNone(m_tn)
        self.assertIsNotNone(m_tl)
        tw_list, tn_list, tl_list = m_tw.group(1).split(), m_tn.group(1).split(), m_tl.group(1).split()
        self.assertEqual(len(tw_list), len(set(tw_list)), "duplicate entries in w64_turns_wave64_shaders")
        self.assertEqual(len(tn_list), len(set(tn_list)), "duplicate entries in w64_turns_native_shaders")
        self.assertEqual(len(tl_list), len(set(tl_list)), "duplicate entries in w64_turns_local_shaders")
        self.assertIn("post_turns_fidelity", tw_list)
        self.assertIn("post_turns_fidelity", tl_list)
        self.assertNotIn("post_turns_fidelity", tn_list)
        for tl_dlaa in ("downsample_tl_turns_dlaa", "d3d_downsample_tl_turns_dlaa"):
            self.assertIn(tl_dlaa, tw_list)
            self.assertNotIn(tl_dlaa, tn_list)
            self.assertNotIn(tl_dlaa, tl_list)

        radv_hpp = (REPO_ROOT / "gpu" / "src" / "rr_radv_spirv.hpp").read_text(encoding="utf-8")
        native_list = self._extract_brace_w64_stems(radv_hpp, "kNativeOnly")
        wave64_list = self._extract_brace_w64_stems(radv_hpp, "kWave64")

        self.assertEqual(len(native_list), len(set(native_list)), "duplicate w64_* entries in rr_radv_spirv.hpp kNativeOnly")
        self.assertEqual(len(wave64_list), len(set(wave64_list)), "duplicate w64_* entries in rr_radv_spirv.hpp kWave64")
        self.assertEqual(set(native_list), comp_set,
                         f"rr_radv_spirv.hpp kNativeOnly drift: missing={sorted(comp_set - set(native_list))}, extra={sorted(set(native_list) - comp_set)}")
        self.assertEqual(set(wave64_list), comp_set,
                         f"rr_radv_spirv.hpp kWave64 drift: missing={sorted(comp_set - set(wave64_list))}, extra={sorted(set(wave64_list) - comp_set)}")
        k_nat_block = radv_hpp[radv_hpp.index("{", radv_hpp.index("kNativeOnly")):radv_hpp.index("};", radv_hpp.index("kNativeOnly"))]
        k_w64_block = radv_hpp[radv_hpp.index("{", radv_hpp.index("kWave64")):radv_hpp.index("};", radv_hpp.index("kWave64"))]
        self.assertIn('"post_turns_fidelity"', k_w64_block)
        self.assertNotIn('"post_turns_fidelity"', k_nat_block)
        for tl_dlaa in ("downsample_tl_turns_dlaa", "d3d_downsample_tl_turns_dlaa"):
            self.assertIn(f'"{tl_dlaa}"', k_w64_block)
            self.assertNotIn(f'"{tl_dlaa}"', k_nat_block)


class IniAndLangLockstepTests(unittest.TestCase):
    """Enforce byte-alignment between asi/OtterRR.ini and kDefaultIni, and lang catalog completeness."""

    @staticmethod
    def _parse_lang_catalog(path: Path):
        entries = {}
        cur = None
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith('msgid "'):
                cur = ast.literal_eval(s[len("msgid "):])
            elif s.startswith('msgstr "') and cur is not None:
                entries[cur] = ast.literal_eval(s[len("msgstr "):])
                cur = None
        return entries

    def test_otterrr_ini_matches_kdefaultini_and_defaults_to_auto(self):
        ini_bytes = (REPO_ROOT / "asi" / "OtterRR.ini").read_bytes()
        cfg_src = (REPO_ROOT / "asi" / "src" / "rr_pe_config.cpp").read_text(encoding="utf-8")
        m = re.search(r"const char kDefaultIni\[\] =\s*((?:\s*\"(?:[^\"\\]|\\.)*\"\s*)+);", cfg_src)
        self.assertIsNotNone(m, "kDefaultIni not found in asi/src/rr_pe_config.cpp")
        kdef_bytes = "".join(ast.literal_eval(s) for s in re.findall(r'"(?:[^"\\]|\\.)*"', m.group(1))).encode("utf-8")
        self.assertEqual(ini_bytes, kdef_bytes, "asi/OtterRR.ini drifted from kDefaultIni in rr_pe_config.cpp")
        self.assertIn(b"\nPreset = auto\n", ini_bytes)

    def test_lang_catalogs_cover_all_english_msgids(self):
        make_lang_path = REPO_ROOT / "asi" / "build" / "make_lang.py"
        spec = importlib.util.spec_from_file_location("make_lang", make_lang_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        src_texts = set(mod.texts_of((REPO_ROOT / "asi" / "src" / "rr_opti_plugin.cpp").read_text(encoding="utf-8")))
        en = self._parse_lang_catalog(REPO_ROOT / "asi" / "lang" / "English.txt")
        en_ui_keys = {k for k in en if not k.startswith("@")}
        self.assertEqual(en_ui_keys, src_texts,
                         f"English.txt drift vs rr_opti_plugin.cpp: missing={sorted(src_texts - en_ui_keys)}, extra={sorted(en_ui_keys - src_texts)}")
        for name in ("zh-CN.txt", "ja.txt", "ko.txt"):
            cat = self._parse_lang_catalog(REPO_ROOT / "asi" / "lang" / name)
            missing = sorted(k for k in en if k not in cat or not cat[k])
            self.assertEqual(missing, [], f"{name} missing or empty translations for English.txt msgids: {missing}")


if __name__ == "__main__":
    unittest.main()
