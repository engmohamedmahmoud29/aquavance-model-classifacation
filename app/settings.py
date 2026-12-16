"""Paths and runtime knobs for the dashboard.

Everything the web layer needs is resolved once here, so no other module has
to guess where a checkpoint, a report or a figure lives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

#: Project root (the folder holding ``artifacts/`` and ``reports/``).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
APP_DIR: Path = Path(__file__).resolve().parent
TEMPLATES_DIR: Path = APP_DIR / "templates"
STATIC_DIR: Path = APP_DIR / "static"


@dataclass(frozen=True)
class DashboardSettings:
    """Resolved paths and limits for one dashboard process.

    Attributes
    ----------
    project_root:
        Folder that holds ``artifacts/`` and ``reports/``.
    detector_checkpoint:
        Fine-tuned detector loaded by the dashboard.  Never retrained here.
    detect_image_size / detect_threshold:
        Inference resolution and the confidence below which an object is not
        reported at all (so a clean frame stays clean).
    checkpoint:
        The earlier whole-frame classifier.  Kept for the comparison screen.
    metrics / comparison / splits:
        Reports written by the notebook pipeline.
    figures_dir:
        Folder with the PNG figures shown on the results screen.
    max_upload_bytes:
        Largest accepted image upload.  Keeps one bad request from eating the
        laptop's memory.
    thumbnail_side / jpeg_quality:
        Size and quality of the small preview echoed back to the browser.
    inference_threads:
        PyTorch intra-op threads.  Two keeps a laptop responsive while the
        browser is also drawing video frames.
    host / port:
        Where the server listens; loopback only by default.
    """

    project_root: Path = PROJECT_ROOT
    detector_checkpoint: Optional[Path] = None
    detect_image_size: int = 320
    detect_threshold: float = 0.35
    detection_metrics: Optional[Path] = None
    checkpoint: Optional[Path] = None
    metrics: Optional[Path] = None
    comparison: Optional[Path] = None
    splits: Optional[Path] = None
    figures_dir: Optional[Path] = None
    max_upload_bytes: int = 8 * 1024 * 1024
    thumbnail_side: int = 320
    jpeg_quality: int = 78
    inference_threads: int = 2
    host: str = "127.0.0.1"
    port: int = 8000

    def __post_init__(self) -> None:
        defaults = {
            "detector_checkpoint": self.project_root / "artifacts" / "detector_v2.pt",
            "detection_metrics": self.project_root / "reports" / "detection_metrics.json",
            "checkpoint": self.project_root / "artifacts" / "field_model.pt",
            "metrics": self.project_root / "reports" / "metrics.json",
            "comparison": self.project_root / "reports" / "comparison.csv",
            "splits": self.project_root / "artifacts" / "splits.csv",
            "figures_dir": self.project_root / "reports" / "figures",
        }
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, Path(value))

    def missing_artifacts(self) -> List[str]:
        """Return the names of required artefacts that are not on disk.

        An empty list means the dashboard has everything it needs to start.
        """
        required = {
            "detector_checkpoint": self.detector_checkpoint,
            "detection_metrics": self.detection_metrics,
            "metrics": self.metrics,
            "comparison": self.comparison,
            "figures": self.figures_dir,
        }
        return [name for name, path in required.items() if not Path(str(path)).exists()]
