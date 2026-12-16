"""Local web dashboard for the waste detector.

The dashboard is a thin presentation layer on top of the artefacts the
training pipeline already produces (the fine-tuned detector plus the reports in
``reports/``).  It never trains, never downloads and never needs a network
connection: the heavy imports (PyTorch and Ultralytics) happen once, at start-up.

Importing this package makes ``aquavance`` importable without installing the
project, which keeps ``python run_dashboard.py`` a one-command start.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

__all__ = ["__version__"]
__version__ = "1.0.0"
