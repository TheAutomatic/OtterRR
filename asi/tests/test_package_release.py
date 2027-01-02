"""Unit tests for asi/build/package_release.py release audit and deterministic archiving."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import package_release  # noqa: E402
from build_aco_records import fnv, msgpack  # noqa: E402


def _make_pe64(extra: bytes = b"") -> bytes:
    pe_off = 0x40
    hdr = bytearray(pe_off + 6)
    hdr[:2] = b"MZ"
    struct.pack_into("<I", hdr, 60, pe_off)
    hdr[pe_off:pe_off + 4] = b"PE\0\0"
    struct.pack_into("<H", hdr, pe_off + 4, 0x8664)
    return bytes(hdr) + extra


def _build_valid_stage(root: Path, shader_count: int = 94) -> Path:
    stage = root / "stage"
    (stage / "OptiScaler" / "plugins").mkdir(parents=True)
    (stage / "OtterRR" / "shaders").mkdir(parents=True)
    (stage / "OtterRR" / "shaders-gfx11").mkdir(parents=True)
    (stage / "OtterRR" / "lang" / "fonts").mkdir(parents=True)
    (stage / "OtterRR" / "patches").mkdir(parents=True)
    (stage / "OtterRR" / "tools").mkdir(parents=True)

    (stage / "OptiScaler" / "plugins" / "OtterRR.asi").write_bytes(
        _make_pe64(b"\0InitializeASI\0OptiPluginInit\0")
    )
    (stage / "OtterRR.ini").write_text("OtterRR.ini content\n", encoding="utf-8")
    for dname in package_release.DATA_DOC_FILES:
        (stage / "OtterRR" / dname).write_text(f"{dname} content\n", encoding="utf-8")

    for lname in package_release.LANG_FILES:
        (stage / "OtterRR" / "lang" / lname).write_text('msgid "k"\nmsgstr "v"\n', encoding="utf-8")
    for fname in package_release.FONT_FILES:
        (stage / "OtterRR" / "lang" / "fonts" / fname).write_bytes(b"FONTDATA01")
    v2_base_sha = hashlib.sha256(b"v2 base payload").digest()
    for pname in package_release.PATCH_FILES:
        body = b"DIFFBODY" * 4
        hdr = bytearray(256)
        hdr[:12] = b"ONRWDIFF1\x00\x00\x00"
        if pname == "v2.onrwdiff":
            hdr[64:96] = v2_base_sha
        hdr[160:192] = hashlib.sha256(body).digest()
        struct.pack_into("<Q", hdr, 200, len(body))
        hdr[208:240] = package_release.EXPECTED_PROFILE_TAGS[pname].encode("ascii").ljust(32, b"\x00")
        (stage / "OtterRR" / "patches" / pname).write_bytes(bytes(hdr) + body)
    for sname in package_release.SLIM_FILES:
        dir_pad = b"\x00" * (2048 - 256)
        payload = b"SLIMPAYLOAD" * 16
        hdr = bytearray(256)
        hdr[:8] = b"ONRSLIM1"
        struct.pack_into("<I", hdr, 36, 256)
        struct.pack_into("<QQ", hdr, 40, 2048, len(payload))
        hdr[72:104] = hashlib.sha256(dir_pad + payload).digest()
        hdr[136:168] = package_release.EXPECTED_PROFILE_TAGS[sname].encode("ascii").ljust(32, b"\x00")
        (stage / "OtterRR" / "patches" / sname).write_bytes(bytes(hdr) + dir_pad + payload)
    for vname in package_release.V2_FILES:
        dir_pad = b"\x00" * (2048 - 256)
        payload = b"V2PAYLOAD" * 16
        hdr = bytearray(256)
        hdr[:8] = b"ONRV2C1\x00"
        struct.pack_into("<I", hdr, 12, 0xFF)
        struct.pack_into("<I", hdr, 56, 256)
        struct.pack_into("<QQ", hdr, 64, 2048, len(payload))
        hdr[96:128] = hashlib.sha256(dir_pad + payload).digest()
        hdr[128:160] = v2_base_sha
        hdr[160:192] = package_release.EXPECTED_PROFILE_TAGS[vname].encode("ascii").ljust(32, b"\x00")
        (stage / "OtterRR" / "patches" / vname).write_bytes(bytes(hdr) + dir_pad + payload)
    for tname in package_release.TOOL_FILES:
        if tname.endswith(".exe"):
            (stage / "OtterRR" / "tools" / tname).write_bytes(_make_pe64(b"\0otterrr-cap-check\0"))
        else:
            (stage / "OtterRR" / "tools" / tname).write_text(
                "#!/usr/bin/env python3\n\"\"\"OtterRR capture checker test stub.\"\"\"\nprint('ok')\n",
                encoding="utf-8",
            )

    records_by_hash = {}
    rec_idx = 0

    def _add_spv(name: str, *, include_gfx11: bool) -> None:
        nonlocal rec_idx
        spv = struct.pack("<5I", 0x07230203, 0x00010300, 0, 10 + rec_idx, 0) + struct.pack("<I", rec_idx)
        (stage / "OtterRR" / "shaders" / name).write_bytes(spv)
        if include_gfx11:
            (stage / "OtterRR" / "shaders-gfx11" / name).write_bytes(spv)
        key = f"{fnv(spv):016x}"
        nrp_body = bytearray(104)
        struct.pack_into("<8sQQ", nrp_body, 0, b"NRPAL002", int(key, 16), 0x1234 + rec_idx)
        nrp_sha = hashlib.sha256(nrp_body).hexdigest()
        records_by_hash[key] = (
            bytes(nrp_body),
            {
                "spv": name,
                "spv_hash": key,
                "code_hash": f"{0x1234 + rec_idx:016x}",
                "workgroup": [8, 8, 1],
                "layout": "sampled",
                "record": f"{key}.nrp",
                "record_sha256": nrp_sha,
            },
        )
        rec_idx += 1

    for idx in range(shader_count):
        _add_spv(f"kernel_{idx:03d}.spv", include_gfx11=True)
    for w64_name in sorted(package_release._expected_rdna4_only_spvs()):
        _add_spv(w64_name, include_gfx11=False)

    for tgt in package_release.ACO_TARGETS:
        pkg = stage / "OtterRR" / "aco" / tgt / "openrr-d3d12-v1"
        pkg.mkdir(parents=True)
        mani = {
            "schema": 1,
            "target": tgt,
            "layout_version": 1,
            "wave_size": 32,
            "layout_push_bytes": 244,
            "mesa_commit": "fdf425f62482414d8de33b623f2519819b5cb6a0",
            "patch_version": 5,
            "failures": [],
            "records": {},
        }
        for key, (nrp_bytes, row) in records_by_hash.items():
            (pkg / row["record"]).write_bytes(nrp_bytes)
            mani["records"][key] = row
        mani_bytes = json.dumps(mani, indent=2).encode("utf-8")
        (pkg / "manifest.json").write_bytes(mani_bytes)
        idx_mpk = {k: mani[k] for k in ("schema", "target", "layout_version", "wave_size", "layout_push_bytes", "mesa_commit", "patch_version")}
        idx_mpk["manifest_hash"] = fnv(mani_bytes)
        idx_mpk["records"] = {
            k: {f: r[f] for f in ("spv_hash", "code_hash", "workgroup", "layout", "record")}
            for k, r in mani["records"].items()
        }
        (pkg / "manifest.msgpack").write_bytes(msgpack(idx_mpk))

    return stage


class PackageReleaseTests(unittest.TestCase):
    def test_rejects_unsafe_package_names_before_auditing_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("", ".", "..", "../escape", r"..\escape", "/escape", r"C:\escape"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "package name"):
                    package_release.package_release(root / "missing", root / "dist", name)

    def test_valid_stage_produces_deterministic_zip_and_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = _build_valid_stage(root)
            out1 = root / "out1"
            out2 = root / "out2"
            z1, s1, h1, count, _ = package_release.package_release(stage, out1, "OtterRR-test")
            z2, s2, h2, _, _ = package_release.package_release(stage, out2, "OtterRR-test")
            w64_only_count = len(package_release._expected_rdna4_only_spvs())
            expected_count = 386 + 3 * w64_only_count + 6 + len(package_release.PATCH_FILES) + len(package_release.SLIM_FILES) + len(package_release.V2_FILES) + len(package_release.TOOL_FILES)
            self.assertEqual(count, expected_count)
            self.assertEqual(h1, h2)
            self.assertEqual(z1.read_bytes(), z2.read_bytes())
            self.assertEqual(s1.read_text(encoding="utf-8"), f"{h1}  OtterRR-test.zip\n")
            with zipfile.ZipFile(z1, "r") as zf:
                names = zf.namelist()
                tool_info = zf.getinfo("OtterRR/tools/otterrr-cap-check.exe")
                self.assertEqual((tool_info.external_attr >> 16) & 0o777, 0o755)
                py_tool_info = zf.getinfo("OtterRR/tools/otterrr-cap-check.py")
                self.assertEqual((py_tool_info.external_attr >> 16) & 0o777, 0o755)
            self.assertEqual(package_release._read_version_header(Path(__file__).resolve().parents[2]), "2.1.3")
            self.assertEqual(len(names), expected_count)
            self.assertIn("OptiScaler/plugins/OtterRR.asi", names)
            self.assertIn("OtterRR.ini", names)
            self.assertIn("OtterRR/tools/otterrr-cap-check.exe", names)
            self.assertIn("OtterRR/tools/otterrr-cap-check.py", names)
            self.assertIn("OtterRR/OtterRR_LICENSE.txt", names)
            self.assertIn("OtterRR/OtterRR_NOTICE.txt", names)
            self.assertIn("OtterRR/OtterRR_THIRD_PARTY.md", names)
            self.assertIn("OtterRR/patches/ultra_perf.onrslim1", names)
            self.assertIn("OtterRR/patches/v2.onrv2c1", names)
            self.assertIn("OtterRR/patches/v2.onrwdiff", names)
            self.assertNotIn("openrr-ngx-host.dll", names)
            self.assertNotIn("LICENSE", names)
            self.assertNotIn("NOTICE", names)
            self.assertNotIn("THIRD_PARTY.md", names)
            self.assertNotIn("plugins/OtterRR.asi", names)
            self.assertNotIn("OptiScaler/plugins/openrr-amd.asi", names)
            self.assertTrue(all("\\" not in n for n in names))

    def test_rejects_root_license_or_wrong_doc_casing(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            (stage / "THIRD_PARTY.md").write_text("legacy\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Legacy root license/notice file"):
                package_release.validate_stage(stage)
            (stage / "THIRD_PARTY.md").unlink()

            (stage / "LICENSE").write_text("legacy\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Legacy root license/notice file"):
                package_release.validate_stage(stage)
            (stage / "LICENSE").unlink()

            (stage / "NOTICE").write_text("legacy\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Legacy root license/notice file"):
                package_release.validate_stage(stage)
            (stage / "NOTICE").unlink()

            tmp_doc = stage / "OtterRR" / "_tmp_tp.md"
            (stage / "OtterRR" / "OtterRR_THIRD_PARTY.md").rename(tmp_doc)
            tmp_doc.rename(stage / "OtterRR" / "otterrr_third_party.md")
            with self.assertRaisesRegex(RuntimeError, "Exact case mismatch"):
                package_release.validate_stage(stage)

    def test_rejects_wrong_folder_casing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = _build_valid_stage(root)
            tmp_rename = stage / "_tmp_opti"
            (stage / "OptiScaler").rename(tmp_rename)
            tmp_rename.rename(stage / "optiscaler")
            with self.assertRaisesRegex(RuntimeError, "Exact case mismatch"):
                package_release.validate_stage(stage)

    def test_rejects_log_residue(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            (stage / "OptiScaler" / "plugins" / "OtterRR.log").write_text("leftover\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Forbidden staged artifact"):
                package_release.validate_stage(stage)

    def test_rejects_missing_required_w64_or_turns_shader(self):
        for target_spv in ("w64_enc0_d3d_fl.spv", "downsample_tl_turns_dlaa.spv"):
            with self.subTest(missing=target_spv), tempfile.TemporaryDirectory() as td:
                stage = _build_valid_stage(Path(td))
                spv_path = stage / "OtterRR" / "shaders" / target_spv
                key = f"{fnv(spv_path.read_bytes()):016x}"
                spv_path.unlink()
                for tgt in package_release.ACO_TARGETS:
                    pkg = stage / "OtterRR" / "aco" / tgt / "openrr-d3d12-v1"
                    (pkg / f"{key}.nrp").unlink()
                    mani = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
                    mani["records"].pop(key, None)
                    mani_bytes = json.dumps(mani, indent=2).encode("utf-8")
                    (pkg / "manifest.json").write_bytes(mani_bytes)
                    idx_mpk = {k: mani[k] for k in ("schema", "target", "layout_version", "wave_size", "layout_push_bytes", "mesa_commit", "patch_version")}
                    idx_mpk["manifest_hash"] = fnv(mani_bytes)
                    idx_mpk["records"] = {
                        k: {f: r[f] for f in ("spv_hash", "code_hash", "workgroup", "layout", "record")}
                        for k, r in mani["records"].items()
                    }
                    (pkg / "manifest.msgpack").write_bytes(msgpack(idx_mpk))
                with self.assertRaisesRegex(RuntimeError, "Missing required RDNA 4 Wave64/turns shader"):
                    package_release.validate_stage(stage)

    def test_rejects_orphan_w64_shader_even_with_duplicate_hash(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            spv_dir = stage / "OtterRR" / "shaders"
            (spv_dir / "w64_retired_variant.spv").write_bytes((spv_dir / "w64_enc0_d3d_fl.spv").read_bytes())
            with self.assertRaisesRegex(RuntimeError, "Unexpected orphan RDNA 4 Wave64/turns shader"):
                package_release.validate_stage(stage)

    def test_rejects_forbidden_env_string_in_asi(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            asi = stage / "OptiScaler" / "plugins" / "OtterRR.asi"
            asi.write_bytes(_make_pe64(b"\0InitializeASI\0OptiPluginInit\0ONR_RR_COMPILER\0"))
            with self.assertRaisesRegex(RuntimeError, "Forbidden test/override strings"):
                package_release.validate_stage(stage)

    def test_rejects_gfx11_fp8_extension_and_corrupt_nrp(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            gfx11_spv = stage / "OtterRR" / "shaders-gfx11" / "kernel_000.spv"
            orig = gfx11_spv.read_bytes()
            gfx11_spv.write_bytes(orig + b"\0SPV_EXT_float8\0")
            with self.assertRaisesRegex(RuntimeError, "SPV_EXT_float8"):
                package_release.validate_stage(stage)
            gfx11_spv.write_bytes(orig + b"\0SPV_EXT_shader_float8\0")
            with self.assertRaisesRegex(RuntimeError, "SPV_EXT_shader_float8"):
                package_release.validate_stage(stage)

            gfx11_spv.write_bytes(orig)
            nrp = next((stage / "OtterRR" / "aco" / "gfx1200" / "openrr-d3d12-v1").glob("*.nrp"))
            nrp.write_bytes(b"CORRUPT!" + nrp.read_bytes()[8:])
            with self.assertRaisesRegex(RuntimeError, "NRPAL002"):
                package_release.validate_stage(stage)

    def test_rejects_corrupt_or_missing_tool_pe(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            tool = stage / "OtterRR" / "tools" / "otterrr-cap-check.exe"
            tool.write_bytes(b"not a PE binary")
            with self.assertRaisesRegex(RuntimeError, "Invalid DOS header"):
                package_release.validate_stage(stage)
            tool.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing required file"):
                package_release.validate_stage(stage)

    def test_rejects_corrupt_or_missing_script_tool(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            py_tool = stage / "OtterRR" / "tools" / "otterrr-cap-check.py"
            py_tool.write_bytes(b"no shebang here" + b"x" * 64)
            with self.assertRaisesRegex(RuntimeError, "Invalid script tool asset"):
                package_release.validate_stage(stage)
            py_tool.write_bytes(b"#!/usr/bin/env python3\n" + b"\xff" * 64)
            with self.assertRaisesRegex(RuntimeError, "Invalid UTF-8 in script tool asset"):
                package_release.validate_stage(stage)
            py_tool.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing required file"):
                package_release.validate_stage(stage)

    def test_rejects_corrupt_or_missing_slim_model(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            slim = stage / "OtterRR" / "patches" / "ultra_perf.onrslim1"
            slim.write_bytes(b"BADMAGIC" + b"\x00" * 2040)
            with self.assertRaisesRegex(RuntimeError, "Invalid ONRSLIM1 model asset"):
                package_release.validate_stage(stage)
            slim.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing required file"):
                package_release.validate_stage(stage)

    def test_rejects_incompatible_v2_base_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = _build_valid_stage(Path(tmp))
            patches = stage / "OtterRR" / "patches"
            model = patches / "v2.onrv2c1"
            diff = patches / "v2.onrwdiff"
            with model.open("r+b") as f:
                f.seek(128)
                f.write(hashlib.sha256(b"other base").digest())
            with self.assertRaisesRegex(RuntimeError, "base_payload_sha256.*v2.onrv2c1.*v2.onrwdiff"):
                package_release.validate_stage(stage)

            for path, offset in ((model, 128), (diff, 64)):
                with path.open("r+b") as f:
                    f.seek(offset)
                    f.write(bytes(32))
            with self.assertRaisesRegex(RuntimeError, "base_payload_sha256"):
                package_release.validate_stage(stage)

    def test_rejects_corrupt_missing_v2_or_safetensors(self):
        with tempfile.TemporaryDirectory() as td:
            stage = _build_valid_stage(Path(td))
            st_file = stage / "OtterRR" / "patches" / "dev.safetensors"
            st_file.write_bytes(b"ST")
            with self.assertRaisesRegex(RuntimeError, "Forbidden staged artifact"):
                package_release.validate_stage(stage)
            st_file.unlink()
            v2 = stage / "OtterRR" / "patches" / "v2.onrv2c1"
            orig_v2 = v2.read_bytes()
            # Truncating a valid ONRV2C1 to 2048 bytes must fail length validation.
            v2.write_bytes(orig_v2[:2048])
            with self.assertRaisesRegex(RuntimeError, "Truncated or malformed ONRV2C1"):
                package_release.validate_stage(stage)
            # Flipping a payload byte must fail SHA-256 validation.
            tampered = bytearray(orig_v2)
            tampered[-1] ^= 0xFF
            v2.write_bytes(bytes(tampered))
            with self.assertRaisesRegex(RuntimeError, "Corrupt ONRV2C1 payload SHA-256"):
                package_release.validate_stage(stage)
            # Changing only the header profile_tag (leaving payload SHA valid) must fail.
            bad_tag = bytearray(orig_v2)
            bad_tag[160:192] = b"internal_dev_tag".ljust(32, b"\x00")
            v2.write_bytes(bytes(bad_tag))
            with self.assertRaisesRegex(RuntimeError, "Unapproved ONRV2C1 profile_tag"):
                package_release.validate_stage(stage)
            v2.write_bytes(b"BADMAGIC" + b"\x00" * 2040)
            with self.assertRaisesRegex(RuntimeError, "Invalid ONRV2C1 model asset"):
                package_release.validate_stage(stage)
            v2.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing required file"):
                package_release.validate_stage(stage)

    def test_parallel_zip_matches_stdlib_zipfile_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = _build_valid_stage(root)
            entries = package_release.validate_stage(stage)

            z_ref = root / "ref.zip"
            with zipfile.ZipFile(z_ref, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
                for rel_posix, src in entries:
                    zi = zipfile.ZipInfo(filename=rel_posix, date_time=(2026, 1, 1, 0, 0, 0))
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    zi.create_system = 3
                    mode = 0o100755 if src.suffix.lower() in (".asi", ".dll", ".exe", ".py") else 0o100644
                    zi.external_attr = mode << 16
                    zf.writestr(zi, src.read_bytes())
            ref_bytes = z_ref.read_bytes()
            ref_sha = hashlib.sha256(ref_bytes).hexdigest()

            z1 = root / "j1.zip"
            z4 = root / "j4.zip"
            h1 = package_release.write_deterministic_zip(entries, z1, jobs=1)
            h4 = package_release.write_deterministic_zip(entries, z4, jobs=4)

            self.assertEqual(h1, ref_sha)
            self.assertEqual(h4, ref_sha)
            self.assertEqual(z1.read_bytes(), ref_bytes)
            self.assertEqual(z4.read_bytes(), ref_bytes)
            self.assertEqual(z4.with_name("j4.zip.sha256").read_text(encoding="utf-8"), f"{ref_sha}  j4.zip\n")

            with zipfile.ZipFile(z4, "r") as zf:
                self.assertIsNone(zf.testzip())
                for info in zf.infolist():
                    self.assertFalse(info.filename.startswith("./"))
                    self.assertNotIn("\\", info.filename)
                    self.assertEqual(info.date_time, (2026, 1, 1, 0, 0, 0))
                    expected_mode = 0o100755 if info.filename.endswith((".asi", ".dll", ".exe", ".py")) else 0o100644
                    self.assertEqual(info.external_attr >> 16, expected_mode)

    def test_deduplicated_spv_records_validate_by_hash_set(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = _build_valid_stage(root, shader_count=94)
            # Duplicate two SPV pairs (94 files -> 92 unique FNV hashes) and drop their stale records.
            spv_dir = stage / "OtterRR" / "shaders"
            gfx_dir = stage / "OtterRR" / "shaders-gfx11"
            stale_keys = set()
            for dst_idx, src_idx in ((92, 0), (93, 1)):
                dst_spv = spv_dir / f"kernel_{dst_idx:03d}.spv"
                src_bytes = (spv_dir / f"kernel_{src_idx:03d}.spv").read_bytes()
                stale_keys.add(f"{fnv(dst_spv.read_bytes()):016x}")
                dst_spv.write_bytes(src_bytes)
                (gfx_dir / f"kernel_{dst_idx:03d}.spv").write_bytes(src_bytes)
            for tgt in package_release.ACO_TARGETS:
                pkg = stage / "OtterRR" / "aco" / tgt / "openrr-d3d12-v1"
                mani_path = pkg / "manifest.json"
                mani = json.loads(mani_path.read_text(encoding="utf-8"))
                for key in stale_keys:
                    row = mani["records"].pop(key)
                    (pkg / row["record"]).unlink()
                mani_bytes = json.dumps(mani, indent=2).encode("utf-8")
                mani_path.write_bytes(mani_bytes)
            package_release.validate_stage(stage)

            # Removing one active hash must still fail coverage validation.
            tgt_pkg = stage / "OtterRR" / "aco" / "gfx1201" / "openrr-d3d12-v1"
            mani = json.loads((tgt_pkg / "manifest.json").read_text(encoding="utf-8"))
            dropped_key = next(iter(mani["records"]))
            dropped_row = mani["records"].pop(dropped_key)
            (tgt_pkg / dropped_row["record"]).unlink()
            (tgt_pkg / "manifest.json").write_bytes(json.dumps(mani, indent=2).encode("utf-8"))
            with self.assertRaisesRegex(RuntimeError, "hash coverage mismatch"):
                package_release.validate_stage(stage)


    def test_rejects_v2_dev_strings_in_binary(self):
        for token in (b"safetensors", b"v2_aplusplus", b"ONR_RR_V2_WEIGHTS", b"ONR_RR_V2_DEC0_HALF", b"ONR_RR_V2_K32_STEADY", b"ONR_RR_V2_L1_QK"):
            with tempfile.TemporaryDirectory() as tmp:
                stage = _build_valid_stage(Path(tmp))
                asi = stage / "OptiScaler" / "plugins" / "OtterRR.asi"
                asi.write_bytes(asi.read_bytes() + b"\x00" + token + b"\x00")
                with self.assertRaisesRegex(RuntimeError, "Forbidden test/override strings"):
                    package_release.validate_stage(stage)

    def test_gfx11_shader_allow_and_exclude_rules(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = _build_valid_stage(root, shader_count=94)
            spv_dir = stage / "OtterRR" / "shaders"
            gfx_dir = stage / "OtterRR" / "shaders-gfx11"

            rdna3_only_gfx11 = [
                "dec_up_32_64_64_f_hfa_lt.spv",
                "enc_slim_1p_4w_shqk_lt.spv",
                "dec0_half_1p_4w_h96_lt.spv",
                "dec_l2_1p_2w_lt.spv",
                "dec_l3_1p_1w_lt.spv",
                "enc_stage_160_256_160_f_relu_lt.spv",
                "post_f_lx.spv",
            ]
            rdna4_only = [
                "w64_enc0_d3d_fl.spv",
                "w64_enc1_fl_w8a16.spv",
                "post_turns.spv",
                "post_turns_fidelity.spv",
                "d3d_downsample_turns.spv",
                "downsample_tl_turns.spv",
                "d3d_downsample_tl_turns.spv",
                "downsample_tl_turns_dlaa.spv",
                "d3d_downsample_tl_turns_dlaa.spv",
            ]

            for i, name in enumerate(rdna3_only_gfx11, start=900):
                spv = struct.pack("<5I", 0x07230203, 0x00010300, 0, 10 + i, 0) + struct.pack("<I", i)
                (gfx_dir / name).write_bytes(spv)

            extra_records = {}
            for i, name in enumerate(rdna4_only, start=1000):
                if (spv_dir / name).exists():
                    continue
                spv = struct.pack("<5I", 0x07230203, 0x00010300, 0, 10 + i, 0) + struct.pack("<I", i)
                (spv_dir / name).write_bytes(spv)
                key = f"{fnv(spv):016x}"
                nrp_body = bytearray(104)
                struct.pack_into("<8sQQ", nrp_body, 0, b"NRPAL002", int(key, 16), 0x1234 + i)
                extra_records[key] = (
                    bytes(nrp_body),
                    {
                        "spv": name,
                        "spv_hash": key,
                        "code_hash": f"{0x1234 + i:016x}",
                        "workgroup": [8, 8, 1],
                        "layout": "sampled",
                        "record": f"{key}.nrp",
                        "record_sha256": hashlib.sha256(nrp_body).hexdigest(),
                    },
                )

            for tgt in package_release.ACO_TARGETS:
                pkg = stage / "OtterRR" / "aco" / tgt / "openrr-d3d12-v1"
                mani = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
                for key, (nrp_bytes, row) in extra_records.items():
                    (pkg / row["record"]).write_bytes(nrp_bytes)
                    mani["records"][key] = row
                mani_bytes = json.dumps(mani, indent=2).encode("utf-8")
                (pkg / "manifest.json").write_bytes(mani_bytes)
                idx_mpk = {k: mani[k] for k in ("schema", "target", "layout_version", "wave_size", "layout_push_bytes", "mesa_commit", "patch_version")}
                idx_mpk["manifest_hash"] = fnv(mani_bytes)
                idx_mpk["records"] = {
                    k: {f: r[f] for f in ("spv_hash", "code_hash", "workgroup", "layout", "record")}
                    for k, r in mani["records"].items()
                }
                (pkg / "manifest.msgpack").write_bytes(msgpack(idx_mpk))

            # Split RDNA4 (w64/turns) vs RDNA3 (hfa/slim/relu/lx) sets -> valid.
            package_release.validate_stage(stage)

            # Dropping a common shader from shaders-gfx11/ must fail validation.
            saved_common = (gfx_dir / "kernel_000.spv").read_bytes()
            (gfx_dir / "kernel_000.spv").unlink()
            with self.assertRaisesRegex(RuntimeError, "Shader filename set mismatch"):
                package_release.validate_stage(stage)
            (gfx_dir / "kernel_000.spv").write_bytes(saved_common)

            # Placing any RDNA3-only legacy preset shader into RDNA4 shaders/ must fail validation.
            for name in rdna3_only_gfx11 + [
                "dec_up_32_64_64_f_hfa_relu_lt.spv",
                "enc0_stage_32_64_f_relu_lt.spv",
                "enc0_attr_f_k32sss_lt.spv",
                "d3d_enc0_attr_f_k32sss_lt.spv",
            ]:
                (spv_dir / name).write_bytes(b"\x03\x02\x23\x07" + b"\x00" * 16)
                with self.subTest(forbidden_rdna4=name), self.assertRaisesRegex(RuntimeError, "Forbidden RDNA4 legacy shader"):
                    package_release.validate_stage(stage)
                (spv_dir / name).unlink()

            # Placing any RDNA4-only or retired shader into shaders-gfx11/ must fail validation.
            for name in rdna4_only + [
                "dec_up_32_64_64_f_hfa_relu_lt.spv",
                "enc0_stage_32_64_f_relu_lt.spv",
                "enc0_attr_f_k32sss_lt.spv",
                "d3d_enc0_attr_f_k32sss_lt.spv",
            ]:
                (gfx_dir / name).write_bytes(b"\x03\x02\x23\x07" + b"\x00" * 16)
                with self.subTest(forbidden_gfx11=name), self.assertRaisesRegex(RuntimeError, "Forbidden RDNA4-only shader"):
                    package_release.validate_stage(stage)
                (gfx_dir / name).unlink()

    def test_k32sss_and_obsolete_k32steady_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = _build_valid_stage(Path(tmp))
            for legacy_k32 in ("enc0_attr_f_k32sss_lt.spv", "d3d_enc0_attr_f_k32sss_lt.spv"):
                (stage / "OtterRR" / "shaders" / legacy_k32).write_bytes(b"\x03\x02\x23\x07" + b"\x00" * 16)
                with self.subTest(legacy_k32=legacy_k32), self.assertRaisesRegex(RuntimeError, "Forbidden RDNA4 legacy shader"):
                    package_release.validate_stage(stage)
                (stage / "OtterRR" / "shaders" / legacy_k32).unlink()

            (stage / "OtterRR" / "shaders" / "enc0_attr_f_k32steady_lt.spv").write_bytes(b"\x03\x02\x23\x07" + b"\x00" * 16)
            with self.assertRaisesRegex(RuntimeError, "Obsolete k32steady shader"):
                package_release.validate_stage(stage)

    def test_retired_3stage_turns_absent_from_rdna4_turns_list(self):
        self.assertIn("post_turns.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("post_turns_f32.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("post_turns_fidelity.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("downsample_turns.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("downsample_turns_f32.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("d3d_downsample_turns.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("d3d_downsample_turns_f32.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("downsample_tl_turns.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("d3d_downsample_tl_turns.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("downsample_tl_turns_dlaa.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertIn("d3d_downsample_tl_turns_dlaa.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertNotIn("post_turns_3stage.spv", package_release.RDNA4_ONLY_TURNS_SPVS)
        self.assertNotIn("post_turns_f32_3stage.spv", package_release.RDNA4_ONLY_TURNS_SPVS)

    def test_default_archive_name_drops_optiscaler_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _build_valid_stage(root)
            out_dir = root / "dist"
            saved_argv = sys.argv[:]
            try:
                sys.argv = ["package_release.py", "--stage", str(stage), "--out-dir", str(out_dir)]
                rc = package_release.main()
            finally:
                sys.argv = saved_argv
            self.assertEqual(rc, 0)
            expected_zip = out_dir / "OtterRR-v2.1.3.zip"
            expected_sha = out_dir / "OtterRR-v2.1.3.zip.sha256"
            self.assertTrue(expected_zip.is_file())
            self.assertTrue(expected_sha.is_file())
            self.assertEqual(
                expected_sha.read_text(encoding="utf-8"),
                f"{hashlib.sha256(expected_zip.read_bytes()).hexdigest()}  OtterRR-v2.1.3.zip\n",
            )


if __name__ == "__main__":
    unittest.main()
