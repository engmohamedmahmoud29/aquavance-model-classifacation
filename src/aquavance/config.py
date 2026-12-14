"""Typed configuration for the Aqua Vance waste classifier.

Everything the project needs is declared once in ``configs/default.yaml`` and
parsed into the frozen dataclasses below.  Keeping the configuration typed and
immutable means a run is fully described by one file plus the code revision.

Example
-------
>>> from aquavance.config import load_config
>>> cfg = load_config("configs/default.yaml")
>>> cfg.data.image_size, cfg.data.class_names
(128, ('plastic', 'paper', 'other'))
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import yaml

#: Repository root, derived from this file's location (``src/aquavance/``).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    """Where the images live and how source folders map onto target classes.

    Attributes
    ----------
    raw_dir:
        Folder holding one sub-folder per *source* class (the downloaded
        dataset, or a folder of the team's own river photos).
    cache_dir:
        Folder for the resized JPEG cache built from ``raw_dir``.
    custom_dir:
        Drop-in folder for photos the team captures with the boat camera.  It
        uses the target class names directly (``custom/plastic/*.jpg`` ...).
    cache_size:
        Side length (pixels) of the cached square images.
    image_size:
        Side length fed to the network during training.
    class_names:
        Ordered target classes; the model output index follows this order.
    source_map:
        ``{source folder: target class}``.  Edit this to change the classes.
    val_fraction / test_fraction:
        Share of images held out for validation and for the final test set.
    seed:
        Seed used for the split, so the same images land in the same split.
    """

    raw_dir: Path = Path("data/raw/RealWaste")
    cache_dir: Path = Path("data/cache_192")
    custom_dir: Path = Path("data/custom")
    cache_size: int = 192
    image_size: int = 128
    class_names: Tuple[str, ...] = ("plastic", "paper", "other")
    source_map: Dict[str, str] = field(default_factory=dict)
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42

    def label_of(self, class_name: str) -> int:
        """Return the integer label of ``class_name``."""
        return self.class_names.index(class_name)


@dataclass(frozen=True)
class ModelConfig:
    """The transfer-learning backbone."""

    backbone: str = "mobilenet_v3_small"
    pretrained: bool = True
    dropout: float = 0.2


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation hyper-parameters for every model in the comparison."""

    batch_size: int = 32
    num_workers: int = 2
    # -- transfer learning: stage A trains the head, stage B fine-tunes ----
    head_epochs: int = 3
    head_lr: float = 1e-3
    finetune_epochs: int = 2
    finetune_lr: float = 3e-4
    finetune_blocks: int = 3
    weight_decay: float = 1e-4
    patience: int = 3
    # -- from-scratch CNN baseline ----------------------------------------
    baseline_epochs: int = 10
    baseline_lr: float = 1e-3
    baseline_image_size: int = 96
    baseline_width: int = 32
    # -- classical baseline ------------------------------------------------
    logreg_image_size: int = 32
    logreg_max_iter: int = 300
    seed: int = 42


@dataclass(frozen=True)
class PathsConfig:
    """Output locations."""

    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports/figures")

    def figure(self, name: str) -> Path:
        """Return the full path of a figure called ``name`` (without suffix)."""
        return self.figures_dir / f"{name}.png"


@dataclass(frozen=True)
class Config:
    """Top-level configuration bundle."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    root: Path = PROJECT_ROOT

    # -- path helpers ------------------------------------------------------
    def resolve(self, path: str | Path) -> Path:
        """Resolve ``path`` against the project root when it is relative."""
        path = Path(path)
        return path if path.is_absolute() else (self.root / path)

    def prepare_dirs(self) -> None:
        """Create every output folder the pipeline writes to."""
        for path in (
            self.data.raw_dir,
            self.data.cache_dir,
            self.data.custom_dir,
            self.paths.artifacts_dir,
            self.paths.figures_dir,
        ):
            self.resolve(path).mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> Dict[str, Any]:
        """Return the configuration as a plain (JSON-serialisable) dict."""
        raw = dataclasses.asdict(self)
        raw.pop("root", None)
        return _stringify(raw)


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------
def _stringify(value: Any) -> Any:
    """Recursively convert ``Path`` and tuples into JSON/YAML friendly types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _stringify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stringify(v) for v in value]
    return value


def _build_dataclass(cls: type, payload: Mapping[str, Any] | None) -> Any:
    """Instantiate ``cls`` from ``payload``, ignoring unknown keys."""
    payload = dict(payload or {})
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(payload) - set(fields)
    if unknown:
        raise ValueError(f"Unknown configuration keys for {cls.__name__}: {sorted(unknown)}")

    kwargs: Dict[str, Any] = {}
    for name, value in payload.items():
        default = fields[name].default
        if isinstance(default, Path):
            value = Path(value)
        elif name == "class_names":
            value = tuple(value)
        elif name == "source_map":
            value = dict(value)
        kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    """Load ``configs/default.yaml`` (or ``path``) into a :class:`Config`.

    Parameters
    ----------
    path:
        YAML file to read.  Relative paths are resolved against the project
        root first, then against the current working directory.

    Returns
    -------
    Config
        A frozen configuration object.
    """
    path = Path(path)
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        path = candidate if candidate.exists() else path
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    unknown = set(raw) - {"data", "model", "train", "paths"}
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")

    config = Config(
        data=_build_dataclass(DataConfig, raw.get("data")),
        model=_build_dataclass(ModelConfig, raw.get("model")),
        train=_build_dataclass(TrainConfig, raw.get("train")),
        paths=_build_dataclass(PathsConfig, raw.get("paths")),
    )
    # Make every path absolute against the project root, so the same config
    # works whether the code runs from the project root or from notebooks/.
    return dataclasses.replace(
        config,
        data=dataclasses.replace(
            config.data,
            raw_dir=config.resolve(config.data.raw_dir),
            cache_dir=config.resolve(config.data.cache_dir),
            custom_dir=config.resolve(config.data.custom_dir),
        ),
        paths=dataclasses.replace(
            config.paths,
            artifacts_dir=config.resolve(config.paths.artifacts_dir),
            reports_dir=config.resolve(config.paths.reports_dir),
            figures_dir=config.resolve(config.paths.figures_dir),
        ),
    )
