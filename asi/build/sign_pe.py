#!/usr/bin/env python3
"""Self-signed Authenticode signatures for OtterRR Windows PE binaries.

Some games load only DLLs/ASIs that carry an Authenticode signature entry and check presence
rather than chain trust. Every unsigned PE file under the given paths (.dll, .exe, .asi, .ocx,
.addon, .addon32, .addon64) is signed using an ephemeral self-signed code-signing certificate
(RSA 3072, SHA-256) generated for this invocation and discarded immediately afterwards.
Already-signed binaries are left untouched.

After signing, each file must match the original byte for byte apart from the PE checksum,
security directory entry, zero padding to 8 bytes, and the appended certificate, and
`osslsigncode verify -CAfile <cert>` must succeed.

Usage:
  sign_pe.py <path> [<path> ...]      (needs openssl and osslsigncode)
"""
from __future__ import annotations

import concurrent.futures
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

EXTENSIONS = (".dll", ".exe", ".asi", ".ocx", ".addon", ".addon32", ".addon64")
SUBJECT = "/CN=OtterRR (self-signed)"
APP_NAME = "OtterRR"


def pe_fields(data: bytes) -> tuple[int, int] | None:
    """Return (checksum_offset, security_dir_offset) of a PE32/PE32+ image, or None."""
    if len(data) < 256 or data[:2] != b"MZ":
        return None
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if pe < 64 or pe + 184 > len(data) or data[pe : pe + 4] != b"PE\0\0":
        return None
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic not in (0x10B, 0x20B):
        return None
    return opt + 64, opt + (144 if magic == 0x20B else 128)


def has_authenticode_signature(data: bytes) -> bool:
    """Return True when the PE security directory entry is non-zero."""
    fields = pe_fields(data)
    if not fields:
        return False
    return struct.unpack_from("<Q", data, fields[1])[0] != 0


def check_payload(before: bytes, after: bytes, fields: tuple[int, int]) -> None:
    """Verify signing touched only checksum, security directory, 8-byte zero padding, and cert tail."""
    checksum, security = fields
    start, size = struct.unpack_from("<II", after, security)
    aligned = (len(before) + 7) & ~7
    if start != aligned or size < 8 or start + size != len(after):
        raise RuntimeError("Authenticode signature is not solely the appended certificate")
    if any(after[len(before) : start]):
        raise RuntimeError("Non-zero padding before appended Authenticode certificate")
    norm = bytearray(after[: len(before)])
    norm[checksum : checksum + 4] = before[checksum : checksum + 4]
    norm[security : security + 8] = before[security : security + 8]
    if bytes(norm) != before:
        raise RuntimeError("Signing modified PE payload bytes outside checksum/security directory")


def _collect_targets(paths: list[str | os.PathLike[str]]) -> list[Path]:
    seen: set[Path] = set()
    targets: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            rp = p.resolve()
            if p.name.lower().endswith(EXTENSIONS) and rp not in seen:
                seen.add(rp)
                targets.append(p)
        elif p.is_dir():
            for d, _, fs in os.walk(p):
                for f in sorted(fs):
                    if f.lower().endswith(EXTENSIONS):
                        fp = Path(d) / f
                        rfp = fp.resolve()
                        if rfp not in seen:
                            seen.add(rfp)
                            targets.append(fp)
        else:
            raise FileNotFoundError(f"sign_pe.py: target not found: {p}")
    return sorted(targets, key=lambda item: str(item))


def sign_paths(paths: list[str | os.PathLike[str]], jobs: int | None = None) -> tuple[int, int, int]:
    """Sign unsigned PE binaries across paths. Returns (signed, kept, skipped)."""
    for tool in ("openssl", "osslsigncode"):
        if not shutil.which(tool):
            raise RuntimeError(f"sign_pe.py: {tool} not found")
    files = _collect_targets(paths)
    if not files:
        return 0, 0, 0

    first_abs = Path(paths[0]).resolve()
    scratch_parent = first_abs.parent if first_abs.parent.is_dir() else None
    env_jobs = os.environ.get("OPENRR_BUILD_JOBS", "").strip()
    if jobs is not None:
        workers = max(1, int(jobs))
    elif env_jobs.isdigit() and int(env_jobs) > 0:
        workers = int(env_jobs)
    else:
        workers = os.cpu_count() or 4

    with tempfile.TemporaryDirectory(dir=scratch_parent) as tmp:
        key = os.path.join(tmp, "key.pem")
        cert = os.path.join(tmp, "cert.pem")
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:3072",
                "-sha256",
                "-days",
                "1826",
                "-nodes",
                "-subj",
                SUBJECT,
                "-addext",
                "keyUsage=critical,digitalSignature",
                "-addext",
                "extendedKeyUsage=codeSigning",
                "-keyout",
                key,
                "-out",
                cert,
            ],
            check=True,
            capture_output=True,
        )

        def sign_one(item: tuple[int, Path]) -> tuple[str, str]:
            idx, path = item
            data = path.read_bytes()
            fields = pe_fields(data)
            if not fields:
                return "skip", ""
            if struct.unpack_from("<Q", data, fields[1])[0] != 0:
                return "kept", f"kept (signed already): {path}"
            out = os.path.join(tmp, f"signed-{idx}")
            if os.path.exists(out):
                os.remove(out)
            r = subprocess.run(
                [
                    "osslsigncode",
                    "sign",
                    "-certs",
                    cert,
                    "-key",
                    key,
                    "-h",
                    "sha256",
                    "-n",
                    APP_NAME,
                    "-in",
                    str(path),
                    "-out",
                    out,
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"{path}: osslsigncode sign failed:\n{r.stdout}{r.stderr}")
            after = Path(out).read_bytes()
            check_payload(data, after, fields)
            v = subprocess.run(
                ["osslsigncode", "verify", "-CAfile", cert, "-in", out],
                capture_output=True,
                text=True,
            )
            if v.returncode != 0:
                raise RuntimeError(f"{path}: osslsigncode verify failed:\n{v.stdout}{v.stderr}")
            mode = path.stat().st_mode
            if not (mode & 0o200):
                os.chmod(path, mode | 0o200)
            path.write_bytes(after)
            return "signed", f"signed: {path}"

        signed = kept = skipped = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for status, line in pool.map(sign_one, enumerate(files)):
                if status == "signed":
                    signed += 1
                    print(line)
                elif status == "kept":
                    kept += 1
                    print(line)
                else:
                    skipped += 1
        print(f"sign_pe.py: {signed} signed, {kept} kept with their own signature, {skipped} skipped")
        return signed, kept, skipped


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write(__doc__ or "")
        return 2
    sign_paths(sys.argv[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
