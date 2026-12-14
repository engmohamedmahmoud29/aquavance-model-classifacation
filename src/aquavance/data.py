"""Indexing, resizing cache, stratified splits and PyTorch datasets.

The pipeline is deliberately boring and explicit:

1. :func:`build_index` walks ``data/raw/<source class>/*.jpg`` and maps every
   source class onto a target class (``plastic`` / ``paper`` / ``other``).
2. :func:`build_cache` writes a resized JPEG copy of every image once, so
   training does not pay the cost of decoding 524x524 originals each epoch.
3. :func:`make_splits` produces stratified ``train`` / ``val`` / ``test``
   splits and verifies that no image appears twice.
4. :class:`WasteDataset` yields ``(image tensor, label, row index)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import Config, DataConfig
from .utils import format_seconds, timer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS: Tuple[str, ...] = ("train", "val", "test")
#: ImageNet statistics - used for the pretrained backbone.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# 1. Index
# ---------------------------------------------------------------------------
def build_index(cfg: DataConfig) -> pd.DataFrame:
    """Scan ``raw_dir`` and return one row per image.

    Returns
    -------
    pandas.DataFrame
        Columns: ``path`` (relative to ``raw_dir``), ``source_class``,
        ``class_name`` and ``label``.
    """
    raw_dir = cfg.raw_dir
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {raw_dir}. Run `python scripts/download_data.py` first."
        )

    available = {p.name for p in raw_dir.iterdir() if p.is_dir()}
    if not cfg.source_map:
        raise ValueError("data.source_map is empty - nothing to map onto the target classes.")
    missing = sorted(set(cfg.source_map) - available)
    if missing:
        raise ValueError(f"source_map refers to folders that do not exist: {missing}")

    unmapped = sorted(available - set(cfg.source_map))
    if unmapped:
        print(f"[data] note: {len(unmapped)} folder(s) not used by source_map: {unmapped}")

    unknown_targets = sorted(set(cfg.source_map.values()) - set(cfg.class_names))
    if unknown_targets:
        raise ValueError(f"source_map maps onto unknown classes: {unknown_targets}")

    rows: List[Dict[str, object]] = []
    for source_class, target in cfg.source_map.items():
        for path in sorted((raw_dir / source_class).iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rows.append(
                {
                    "path": path.relative_to(raw_dir).as_posix(),
                    "source_class": source_class,
                    "class_name": target,
                }
            )
    if not rows:
        raise ValueError(f"No images found under {raw_dir}")

    df = pd.DataFrame(rows)
    df["label"] = df["class_name"].map({name: i for i, name in enumerate(cfg.class_names)}).astype(int)
    return df.reset_index(drop=True)


def class_distribution(df: pd.DataFrame, class_names: Sequence[str]) -> pd.DataFrame:
    """Count images per target class, in the canonical class order."""
    counts = df["class_name"].value_counts().reindex(list(class_names), fill_value=0)
    table = counts.rename_axis("class_name").reset_index(name="images")
    table["share"] = table["images"] / max(1, int(table["images"].sum()))
    return table


# ---------------------------------------------------------------------------
# 2. Resizing cache
# ---------------------------------------------------------------------------
def cache_path_for(cfg: DataConfig, relative_path: str) -> Path:
    """Return the cache location of one image (same relative tree, ``.jpg``)."""
    return cfg.cache_dir / Path(relative_path).with_suffix(".jpg")


def build_cache(
    df: pd.DataFrame,
    cfg: DataConfig,
    budget_seconds: Optional[float] = None,
    log=print,
) -> pd.DataFrame:
    """Resize every image once into ``cfg.cache_dir`` and return ``df`` + paths.

    The function is resumable: images that already exist in the cache are
    skipped, so an interrupted run simply continues where it stopped.

    Parameters
    ----------
    df:
        Index produced by :func:`build_index`.
    cfg:
        Data configuration (``raw_dir``, ``cache_dir``, ``cache_size``).
    budget_seconds:
        Optional wall-clock budget; when exceeded the function returns early
        with whatever was written so far (used on slow CPU-only machines).
    """
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    size = int(cfg.cache_size)
    written = skipped = 0
    with timer() as clock:
        for row in df.itertuples(index=False):
            destination = cache_path_for(cfg, row.path)
            if destination.exists():
                skipped += 1
                continue
            if budget_seconds is not None and clock["seconds"] > budget_seconds:
                log(f"[cache] budget reached: {written} written, {skipped} already present")
                return _attach_cache_paths(df, cfg)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(cfg.raw_dir / row.path) as image:
                image = image.convert("RGB")
                image = image.resize((size, size), Image.BICUBIC)
                image.save(destination, format="JPEG", quality=92, optimize=True)
            written += 1

    log(f"[cache] {written} written, {skipped} already present in {format_seconds(clock['seconds'])}")
    return _attach_cache_paths(df, cfg)


def _attach_cache_paths(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Add a ``cache_path`` column (absolute) to ``df``."""
    out = df.copy()
    out["cache_path"] = [str(cache_path_for(cfg, p)) for p in out["path"]]
    return out


def load_cached_frame(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Return ``df`` with cache paths attached, raising if the cache is partial."""
    frame = _attach_cache_paths(df, cfg)
    missing = [p for p in frame["cache_path"] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} cached images are missing (e.g. {missing[0]}). "
            "Run `python scripts/prepare_data.py` to finish building the cache."
        )
    return frame


def image_statistics(
    frame: pd.DataFrame,
    raw_dir: Path,
    sample: int = 600,
    seed: int = 0,
) -> pd.DataFrame:
    """Measure width, height, brightness and contrast on a random sample.

    Width and height come from the original files (Pillow only reads the
    header), while brightness (mean grey level, 0-255) and contrast (its
    standard deviation) are measured on the resized cache copies.
    """
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(frame), size=min(sample, len(frame)), replace=False)

    records = []
    for position in picks:
        row = frame.iloc[position]
        with Image.open(raw_dir / row["path"]) as original:
            width, height = original.size
        with Image.open(row["cache_path"]) as cached:
            gray = np.asarray(cached.convert("L"), dtype=np.float32)
        records.append(
            {
                "width": width,
                "height": height,
                "brightness": float(gray.mean()),
                "contrast": float(gray.std()),
                "class_name": row["class_name"],
            }
        )
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# 3. Splits
# ---------------------------------------------------------------------------
def make_splits(
    df: pd.DataFrame,
    cfg: DataConfig,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Create stratified ``train`` / ``val`` / ``test`` splits with no overlap.

    The split is done in two stratified steps (train vs rest, then val vs
    test) so every split keeps the class proportions of the full dataset.
    Because the split is made on unique file paths, no image can appear in two
    splits - :func:`assert_no_leakage` re-checks that.
    """
    if not 0 < cfg.val_fraction < 1 or not 0 < cfg.test_fraction < 1:
        raise ValueError("val_fraction and test_fraction must be in (0, 1)")
    if cfg.val_fraction + cfg.test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must leave room for the training set")

    rest_fraction = cfg.val_fraction + cfg.test_fraction
    train_idx, rest_idx = train_test_split(
        df.index.to_numpy(),
        test_size=rest_fraction,
        stratify=df["label"].to_numpy(),
        random_state=cfg.seed,
    )
    # Split the held-out part into validation and test, again stratified.
    relative_test = cfg.test_fraction / rest_fraction
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=relative_test,
        stratify=df.loc[rest_idx, "label"].to_numpy(),
        random_state=cfg.seed,
    )

    out = df.copy()
    out["split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"
    out = out.reset_index(drop=True)

    assert_no_leakage(out)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(save_path, index=False)
    return out


def assert_no_leakage(frame: pd.DataFrame) -> None:
    """Raise if any image path appears in more than one split."""
    duplicated = frame["path"].duplicated(keep=False)
    if duplicated.any():
        raise AssertionError("Duplicate image paths in the index")
    per_split = frame.groupby("split")["path"].apply(set).to_dict()
    names = sorted(per_split)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            overlap = per_split[first] & per_split[second]
            if overlap:
                raise AssertionError(f"{len(overlap)} images leak between {first} and {second}")


def split_summary(frame: pd.DataFrame, class_names: Sequence[str]) -> pd.DataFrame:
    """Return a ``split x class`` count table plus a total row per split."""
    table = (
        frame.pivot_table(index="split", columns="class_name", values="path", aggfunc="count", fill_value=0)
        .reindex(index=list(SPLITS), columns=list(class_names), fill_value=0)
        .astype(int)
    )
    table["total"] = table.sum(axis=1)
    return table


# ---------------------------------------------------------------------------
# 4. Transforms and datasets
# ---------------------------------------------------------------------------
def build_transforms(
    image_size: int,
    train: bool,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Return the augmentation pipeline (train) or the deterministic one (eval).

    Augmentation is applied **only** to the training split; validation and test
    images are resized and centre-cropped so the metrics are comparable across
    runs.  The transforms mirror the boat's camera: the waste can be anywhere in
    the frame, slightly rotated, and lit by direct sun or shade.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=12),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.08)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(round(image_size * 1.14))),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class WasteDataset(Dataset):
    """Dataset over cached waste images.

    Parameters
    ----------
    frame:
        Rows of one split, as produced by :func:`make_splits` + :func:`load_cached_frame`.
    transform:
        Torchvision transform applied to every image.
    """

    def __init__(self, frame: pd.DataFrame, transform: Optional[transforms.Compose] = None) -> None:
        self.paths: List[str] = frame["cache_path"].tolist()
        self.labels: List[int] = frame["label"].tolist()
        self.transform = transform

    def __len__(self) -> int:  # noqa: D105
        return len(self.paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            tensor = self.transform(image) if self.transform is not None else transforms.ToTensor()(image)
        return tensor, self.labels[index], index


def build_loader(
    frame: pd.DataFrame,
    transform: transforms.Compose,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 2,
    seed: int = 0,
) -> DataLoader:
    """Wrap a split in a :class:`torch.utils.data.DataLoader`."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        WasteDataset(frame, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def compute_mean_std(frame: pd.DataFrame, image_size: int = 64, sample: int = 400, seed: int = 0) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Estimate per-channel mean and std of a split (used by the scratch CNN)."""
    rng = np.random.default_rng(seed)
    paths = frame["cache_path"].to_numpy()
    picked = rng.choice(paths, size=min(sample, len(paths)), replace=False)
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for path in picked:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB").resize((image_size, image_size)), dtype=np.float64) / 255.0
        total += array.reshape(-1, 3).sum(axis=0)
        total_sq += (array.reshape(-1, 3) ** 2).sum(axis=0)
        count += array.shape[0] * array.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 1e-8))
    return tuple(float(x) for x in mean), tuple(float(x) for x in std)


def load_external_images(folder: Path, class_names: Sequence[str]) -> pd.DataFrame:
    """Index a folder of the team's own photos laid out as ``<class>/*.jpg``.

    This is the documented drop-in point for river-surface images: copy the
    boat-camera photos into ``data/custom/plastic``, ``data/custom/paper`` and
    ``data/custom/other`` and call this function.
    """
    rows = []
    for class_name in class_names:
        class_dir = folder / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"path": path.as_posix(), "class_name": class_name})
    if not rows:
        return pd.DataFrame(columns=["path", "class_name", "label"])
    frame = pd.DataFrame(rows)
    frame["label"] = frame["class_name"].map({name: i for i, name in enumerate(class_names)}).astype(int)
    return frame
