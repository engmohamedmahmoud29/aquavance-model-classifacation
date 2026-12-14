"""Fetch openly licensed images of waste on water surfaces from Wikimedia Commons."""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "data" / "water"
RAW = OUT / "raw"
ALLOWED = {"cc0", "cc by", "cc by-sa", "public domain", "pd", "cc by 4.0", "cc by-sa 4.0"}
UA = "AquaVanceResearch/1.0 (university project; contact: student)"

QUERIES = [
    "plastic pollution river",
    "plastic waste floating water",
    "floating garbage river",
    "litter water surface",
    "plastic bottles floating",
    "marine debris surface",
    "trash floating canal",
    "waste water surface pollution",
    "plastic bag floating water",
    "river pollution debris",
    "floating rubbish",
    "ocean plastic surface",
]


def api(params: dict) -> dict:
    params = {**params, "format": "json"}
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)


def search(query: str, limit: int = 40) -> list[dict]:
    payload = api({
        "action": "query", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": "6", "gsrlimit": str(limit),
        "prop": "imageinfo", "iiprop": "url|extmetadata|size", "iiurlwidth": "800",
    })
    pages = (payload.get("query") or {}).get("pages") or {}
    rows = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        license_name = (meta.get("LicenseShortName", {}).get("value") or "").strip()
        rows.append({
            "title": page.get("title", ""),
            "license": license_name,
            "artist": (meta.get("Artist", {}).get("value") or "")[:180],
            "description": (meta.get("ImageDescription", {}).get("value") or "")[:300],
            "thumb": info.get("thumburl", ""),
            "page": info.get("descriptionurl", ""),
            "width": info.get("width", 0),
            "height": info.get("height", 0),
            "query": query,
        })
    return rows


def main(argv: list[str] | None = None) -> None:
    """Download candidates into ``data/water/raw`` and write ``manifest.csv``."""
    parser = argparse.ArgumentParser(description="Fetch openly licensed water-surface waste images")
    parser.add_argument("--out", default=str(OUT), help="output folder (default data/water)")
    args = parser.parse_args(argv)
    global OUT, RAW
    OUT = Path(args.out)
    RAW = OUT / "raw"
    RAW.mkdir(parents=True, exist_ok=True)
    seen: dict[str, dict] = {}
    for query in QUERIES:
        try:
            rows = search(query)
        except Exception as error:
            print(f"[warn] {query}: {error}")
            continue
        kept = 0
        for row in rows:
            licence = row["license"].lower()
            if not any(token in licence for token in ALLOWED):
                continue
            if not row["thumb"]:
                continue
            if row["title"] in seen:
                continue
            seen[row["title"]] = row
            kept += 1
        print(f"{query}: {len(rows)} results, {kept} kept")
        time.sleep(0.6)

    rows = list(seen.values())
    print(f"total unique candidates: {len(rows)}")
    downloaded = 0
    for index, row in enumerate(rows):
        name = f"c{index:03d}.jpg"
        target = RAW / name
        if target.exists():
            row["file"] = name
            downloaded += 1
            continue
        try:
            request = urllib.request.Request(row["thumb"], headers={"User-Agent": UA})
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read()
            if len(data) < 8000:
                continue
            target.write_bytes(data)
            row["file"] = name
            downloaded += 1
        except Exception as error:
            print(f"[warn] download {row['title']}: {error}")
        time.sleep(0.15)

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows([r for r in rows if r.get("file")])
    print(f"downloaded {downloaded} images to {RAW}")


if __name__ == "__main__":
    main()
