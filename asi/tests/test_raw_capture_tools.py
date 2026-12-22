import hashlib
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "asi" / "build"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import package_raw_capture  # noqa: E402
import package_release  # noqa: E402
import raw_ngx_compare  # noqa: E402


def _make_minimal_pe64(dll_imports: list[str], extra: bytes = b"") -> bytes:
    """Build a minimal syntactically valid PE32+ image with the given import DLL names."""
    pe_off = 0x40
    opt_size = 240
    num_sec = 1
    sec_rva = 0x1000
    sec_raw = 0x200

    n_imp = len(dll_imports)
    desc_table_size = (n_imp + 1) * 20
    name_cur = desc_table_size
    descs = bytearray()
    names_blob = bytearray()
    for dll in dll_imports:
        rva = sec_rva + name_cur
        descs.extend(struct.pack("<IIIII", 1, 0, 0, rva, 1))
        enc = dll.encode("ascii") + b"\0"
        names_blob.extend(enc)
        name_cur += len(enc)
    descs.extend(b"\0" * 20)
    sec_data = bytes(descs) + bytes(names_blob) + extra
    sec_data_padded = sec_data + b"\0" * ((512 - (len(sec_data) % 512)) % 512)

    buf = bytearray(sec_raw)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 60, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, num_sec, 0, 0, 0, opt_size, 0x2022)
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)
    if n_imp > 0:
        struct.pack_into("<II", buf, opt_off + 112 + 8, sec_rva, desc_table_size)
    sec_off = opt_off + opt_size
    buf[sec_off : sec_off + 8] = b".rdata\0\0"
    struct.pack_into("<IIIIIIHHI", buf, sec_off + 8, len(sec_data), sec_rva, len(sec_data_padded), sec_raw, 0, 0, 0, 0, 0x40000040)
    return bytes(buf) + sec_data_padded


class TestRawCapturePackaging(unittest.TestCase):
    def test_allowlist_deterministic_zip_and_no_stray_tmp(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "stage"
            stage.mkdir()
            (stage / "ngx_raw_capture.asi").write_bytes(_make_minimal_pe64(["d3d12.dll", "KERNEL32.dll"]))
            (stage / "ngx_raw_capture.ini").write_text("[RawCapture]\nEnabled = true\n", encoding="utf-8")
            (stage / "README.txt").write_text(package_raw_capture.build_readme_text(), encoding="utf-8")
            (stage / "LICENSE.txt").write_text(package_raw_capture.build_combined_license(REPO_ROOT), encoding="utf-8")

            out1 = root / "out1"
            out2 = root / "out2"
            zp1, sp1, h1, n1 = package_raw_capture.package_raw_capture(stage, out1, jobs=1)
            zp2, sp2, h2, n2 = package_raw_capture.package_raw_capture(stage, out2, jobs=1)
            self.assertEqual(n1, 4)
            self.assertEqual(n2, 4)
            self.assertEqual(h1, h2)
            self.assertEqual(zp1.read_bytes(), zp2.read_bytes())
            self.assertEqual(sp1.read_text(encoding="utf-8").split()[0], hashlib.sha256(zp1.read_bytes()).hexdigest())
            self.assertEqual(sorted(p.name for p in out1.iterdir()), [zp1.name, sp1.name])
            with zipfile.ZipFile(zp1) as zf:
                self.assertEqual(
                    tuple(sorted(zf.namelist())),
                    ("LICENSE.txt", "README.txt", "ngx_raw_capture.asi", "ngx_raw_capture.ini"),
                )

    def test_rejects_extra_file_and_vulkan_import(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            stage.mkdir()
            (stage / "ngx_raw_capture.asi").write_bytes(_make_minimal_pe64(["d3d12.dll", "vulkan-1.dll"]))
            (stage / "ngx_raw_capture.ini").write_text("[RawCapture]\n", encoding="utf-8")
            (stage / "README.txt").write_text("ok\n", encoding="utf-8")
            (stage / "LICENSE.txt").write_text("ok\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "vulkan-1.dll"):
                package_raw_capture.validate_raw_capture_stage(stage)

            (stage / "ngx_raw_capture.asi").write_bytes(_make_minimal_pe64(["d3d12.dll"]))
            (stage / "stray.txt").write_text("no\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "exact files"):
                package_raw_capture.validate_raw_capture_stage(stage)

    def test_rejects_forbidden_strings(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            stage.mkdir()
            forbidden = package_release.FORBIDDEN_ENV_STRINGS[0]
            (stage / "ngx_raw_capture.asi").write_bytes(_make_minimal_pe64(["d3d12.dll"], extra=forbidden))
            (stage / "ngx_raw_capture.ini").write_text("[RawCapture]\n", encoding="utf-8")
            (stage / "README.txt").write_text("ok\n", encoding="utf-8")
            (stage / "LICENSE.txt").write_text("ok\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "forbidden string"):
                package_raw_capture.validate_raw_capture_stage(stage)

    def test_redotter_manifest_regex_ignores_nv_zip(self):
        ver = package_release._read_version_header(REPO_ROOT)
        pattern = re.compile(rf"^OtterRR-v{re.escape(ver)}(?:-OptiScaler)?\.zip$")
        self.assertIsNotNone(pattern.match(f"OtterRR-v{ver}.zip"))
        self.assertIsNotNone(pattern.match(f"OtterRR-v{ver}-OptiScaler.zip"))
        self.assertIsNone(pattern.match(f"OtterRR-RawCapture-NV-Reference-v{ver}.zip"))


class TestRawNgxCompare(unittest.TestCase):
    def test_compare_metrics_and_nan_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            da, db = root / "a", root / "b"
            da.mkdir()
            db.mkdir()
            w, h = 4, 2
            px_a = []
            px_b = []
            for y in range(h):
                for x in range(w):
                    v = 0.2 + 0.15 * x + 0.1 * y
                    px_a.extend([v, v, v, 1.0])
                    px_b.extend([min(1.0, v + 0.05), v, v, 1.0])
            (da / "f0000.rgba16f").write_bytes(struct.pack(f"<{w * h * 4}e", *px_a))
            (db / "f0000.rgba16f").write_bytes(struct.pack(f"<{w * h * 4}e", *px_b))
            res = raw_ngx_compare.compare_dirs(da, db, w, h)
            self.assertEqual(len(res), 1)
            self.assertGreater(res[0]["psnr01"], 20.0)
            self.assertAlmostEqual(res[0]["grad_x"], 1.0, places=3)

            px_nan = list(px_a)
            px_nan[0] = float("nan")
            (da / "f0000.rgba16f").write_bytes(struct.pack(f"<{w * h * 4}e", *px_nan))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                raw_ngx_compare.compare_dirs(da, db, w, h)


if __name__ == "__main__":
    unittest.main()
