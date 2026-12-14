"""Build the index, the resized cache and the train/val/test splits.

Run once before opening the notebook (the notebook reuses the artefacts):

    python scripts/prepare_data.py                 # full run
    python scripts/prepare_data.py --budget 90     # stop after ~90 s, rerun later

The cache step is resumable: images already written are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aquavance.config import load_config  # noqa: E402
from aquavance.data import (  # noqa: E402
    build_cache,
    build_index,
    class_distribution,
    make_splits,
    split_summary,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=None, help="seconds of cache building before stopping")
    arguments = parser.parse_args()

    config = load_config()
    config.prepare_dirs()

    print("[index] scanning", config.resolve(config.data.raw_dir))
    frame = build_index(config.data)
    print(class_distribution(frame, config.data.class_names).to_string(index=False))

    frame = build_cache(frame, config.data, budget_seconds=arguments.budget)
    missing = sum(1 for path in frame["cache_path"] if not Path(path).exists())
    if missing:
        print(f"[cache] {missing} images still missing - rerun the script to finish")
        return 0

    splits_path = config.resolve(config.paths.artifacts_dir) / "splits.csv"
    splits = make_splits(frame, config.data, save_path=splits_path)
    print(split_summary(splits, config.data.class_names).to_string())
    print(f"[splits] written to {splits_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
