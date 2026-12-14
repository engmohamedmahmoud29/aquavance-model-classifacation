"""Download and unpack the RealWaste dataset (no account needed).

Source : https://archive.ics.uci.edu/dataset/908/realwaste
Licence: CC BY-NC-SA 4.0 (non-commercial, share-alike) - see data/README.md
Size   : ~657 MB zip, 4 752 JPEG images, 524x524 px, 9 material classes

Usage
-----
python scripts/download_data.py            # download, verify, unpack
python scripts/download_data.py --check    # only verify what is on disk
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aquavance.config import load_config  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
EXPECTED_SHA256 = "1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3"
EXPECTED_IMAGES = 4752


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """Return the SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def download(destination: Path) -> Path:
    """Download the dataset zip to ``destination`` (skipped if present)."""
    if destination.exists() and destination.stat().st_size > 600_000_000:
        print(f"[download] already present: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {URL} -> {destination}")
    with urllib.request.urlopen(URL) as response, open(destination, "wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            handle.write(block)
            done += len(block)
            if total:
                print(f"\r[download] {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
    print()
    return destination


def unpack(archive: Path, target: Path) -> Path:
    """Unpack the zip and return the folder holding the class sub-folders."""
    if target.exists() and any(target.iterdir()):
        print(f"[unpack] already unpacked: {target}")
        return target
    print(f"[unpack] {archive} -> {target}")
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(target.parent / "_unpack")
    inner = target.parent / "_unpack" / "realwaste-main" / "RealWaste"
    inner.rename(target)
    for leftover in (target.parent / "_unpack").iterdir():
        if leftover.is_dir():
            leftover.rmdir()
    (target.parent / "_unpack").rmdir()
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only verify the local copy")
    arguments = parser.parse_args()

    config = load_config()
    raw_dir = config.resolve(config.data.raw_dir)
    archive = config.resolve(Path("data/realwaste.zip"))

    if not arguments.check:
        archive = download(archive)
        digest = sha256_of(archive)
        print(f"[download] sha256 {digest}")
        if digest != EXPECTED_SHA256:
            print("[download] WARNING: checksum differs from the one recorded by the project")
        unpack(archive, raw_dir)

    images = [p for p in raw_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    print(f"[check] {len(images)} images under {raw_dir}")
    if len(images) != EXPECTED_IMAGES:
        print(f"[check] expected {EXPECTED_IMAGES} - the download may be incomplete")
        return 1
    print("[check] dataset looks complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
