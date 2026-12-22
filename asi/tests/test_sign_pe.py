from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "asi" / "build"))

import sign_pe  # noqa: E402


def _make_minimal_pe64(size_of_headers: int = 0x200, size_of_image: int = 0x2000) -> bytes:
    """Build a minimal valid PE32+ image for metadata/check_payload unit tests."""
    pe_off = 0x40
    opt_size = 240
    sec_rva = 0x1000
    sec_raw = 0x200
    sec_size = 0x200

    buf = bytearray(sec_raw + sec_size)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, 1, 0, 0, 0, opt_size, 0x2022)
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)
    struct.pack_into("<I", buf, opt_off + 56, size_of_image)
    struct.pack_into("<I", buf, opt_off + 60, size_of_headers)
    struct.pack_into("<I", buf, opt_off + 108, 16)
    sec_off = opt_off + opt_size
    buf[sec_off : sec_off + 8] = b".text\0\0\0"
    struct.pack_into("<IIIIIIHHI", buf, sec_off + 8, sec_size, sec_rva, sec_size, sec_raw, 0, 0, 0, 0, 0x60000020)
    return bytes(buf)


class TestSignPe(unittest.TestCase):
    def test_pe_fields_and_check_payload_guards(self):
        before = _make_minimal_pe64()
        fields = sign_pe.pe_fields(before)
        self.assertIsNotNone(fields)
        assert fields is not None
        self.assertFalse(sign_pe.has_authenticode_signature(before))
        self.assertIsNone(sign_pe.pe_fields(b"not a pe"))

        checksum_off, sec_off = fields
        pad_len = ((len(before) + 7) & ~7) - len(before)
        cert_blob = b"\x00\x00\x00\x00\x00\x02\x02\x00" + b"CERTDATA"
        after = bytearray(before + (b"\x00" * pad_len) + cert_blob)
        struct.pack_into("<I", after, checksum_off, 0x12345678)
        struct.pack_into("<II", after, sec_off, len(before) + pad_len, len(cert_blob))
        sign_pe.check_payload(before, bytes(after), fields)
        self.assertTrue(sign_pe.has_authenticode_signature(bytes(after)))

        # Modified body byte must be rejected
        bad_body = bytearray(after)
        bad_body[0x210] ^= 0x01
        with self.assertRaisesRegex(RuntimeError, "modified PE payload"):
            sign_pe.check_payload(before, bytes(bad_body), fields)

        # Non-zero padding must be rejected
        unaligned = before + b"\xAA"
        unaligned_pad = 7
        bad_pad = bytearray(unaligned + (b"\x01" + b"\x00" * (unaligned_pad - 1)) + cert_blob)
        struct.pack_into("<II", bad_pad, sec_off, len(unaligned) + unaligned_pad, len(cert_blob))
        with self.assertRaisesRegex(RuntimeError, "Non-zero padding"):
            sign_pe.check_payload(unaligned, bytes(bad_pad), fields)

        # Misaligned cert tail must be rejected
        bad_tail = bytearray(after + b"\x00")
        with self.assertRaisesRegex(RuntimeError, "not solely the appended certificate"):
            sign_pe.check_payload(before, bytes(bad_tail), fields)

    @unittest.skipUnless(
        shutil.which("openssl") and shutil.which("osslsigncode"),
        "openssl and osslsigncode required for live Authenticode test",
    )
    def test_sign_paths_end_to_end_and_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "stage"
            stage.mkdir()
            target = stage / "sample.asi"
            mingw = shutil.which("x86_64-w64-mingw32-gcc")
            if mingw:
                src = root / "sample.c"
                src.write_text("__declspec(dllexport) void InitializeASI(void) {}\n", encoding="utf-8")
                subprocess.run([mingw, "-shared", "-o", str(target), str(src)], check=True)
            else:
                target.write_bytes(_make_minimal_pe64())

            before = target.read_bytes()
            self.assertFalse(sign_pe.has_authenticode_signature(before))
            signed, kept, skipped = sign_pe.sign_paths([stage], jobs=1)
            self.assertEqual((signed, kept, skipped), (1, 0, 0))
            after = target.read_bytes()
            self.assertTrue(sign_pe.has_authenticode_signature(after))
            fields = sign_pe.pe_fields(before)
            assert fields is not None
            sign_pe.check_payload(before, after, fields)

            # Second run must leave already-signed binary untouched
            signed2, kept2, skipped2 = sign_pe.sign_paths([stage], jobs=1)
            self.assertEqual((signed2, kept2, skipped2), (0, 1, 0))
            self.assertEqual(target.read_bytes(), after)


if __name__ == "__main__":
    unittest.main()
