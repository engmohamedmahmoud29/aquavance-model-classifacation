"""Service layer: detection and report loading, independent of the web layer."""

from __future__ import annotations

from .detector import DetectorService
from .reports import ReportsBundle, ReportsService

__all__ = ["DetectorService", "ReportsBundle", "ReportsService"]
