#!/usr/bin/env python3
"""Download the detection evaluation photographs from Wikimedia Commons.

The images themselves are not redistributed in this repository.  Every row of
``data/detection_eval/manifest.csv`` carries the Commons file title, the licence
and the page URL, so the set can be rebuilt and every image stays attributed.

Three sets are downloaded:

``plastic``
    Waste dominated by plastic, floating on water.
``paper``
    Paper and cardboard litter.
``clean``
    Water, road and wall surfaces with no waste in them.  These are the frames
    the detector must answer with nothing at all.

Usage
-----
    python scripts/fetch_detection_eval.py --out data/detection_eval/images
"""

from __future__ import annotations

import argparse
import csv
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "aquavance-detection-eval/1.0 (graduation project)"}
ALLOWED = ("cc0", "cc by", "cc by-sa", "public domain")


def thumbnail_url(title: str, width: int = 1024) -> str | None:
    """Return a thumbnail URL for a Commons file title, or None if it is unusable."""
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": str(width),
        }
    )
    request = urllib.request.Request(f"{API}?{query}", headers=HEADERS)
    payload = urllib.request.urlopen(request, timeout=40).read()
    import json

    pages = json.loads(payload).get("query", {}).get("pages", {})
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        licence = ((info.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value", "")
        if licence and not licence.lower().startswith(ALLOWED):
            return None
        return info.get("thumburl") or info.get("url")
    return None


def main() -> int:
    """Download every manifest row into ``--out/<set>/``."""
    parser = argparse.ArgumentParser(description="Fetch the detection evaluation photographs")
    parser.add_argument("--manifest", type=Path, default=Path("data/detection_eval/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/detection_eval/images"))
    args = parser.parse_args()

    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
    for row in rows:
        folder = args.out / row["set"]
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / row["file"]
        if target.exists():
            continue
        try:
            url = thumbnail_url(row["title"])
            if not url:
                print(f"skip (licence): {row['title']}")
                continue
            data = urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60).read()
            target.write_bytes(data)
            print(f"{target}  {len(data) // 1024} kB")
        except Exception as error:  # network hiccup on one file should not stop the set
            print(f"failed {row['title']}: {error}")
        time.sleep(1.0)  # Commons throttles rapid anonymous requests
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
