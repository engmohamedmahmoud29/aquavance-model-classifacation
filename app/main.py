"""FastAPI application: the local waste-detection dashboard.

Screens served by this process:

``/``
    Detect the waste objects in one uploaded image.
``/live``
    Detect the waste objects in a live camera feed, frame by frame.
``/results``
    Detection scores, model comparison, confusion matrices, per-class scores,
    dataset summary and training curves, read from the reports the pipeline
    wrote.

The app is built by :func:`create_app` so tests and scripts can point it at a
different set of paths.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional, Tuple

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from . import __version__, presentation
from .errors import ImageInputError
from .schemas import DetectionResponse, ErrorResponse
from .services import DetectorService, ReportsService
from .settings import STATIC_DIR, TEMPLATES_DIR, DashboardSettings

LOGGER = logging.getLogger("dashboard")


def _thumbnail_data_url(image: Image.Image, settings: DashboardSettings) -> str:
    """Return a small base64 JPEG preview of ``image``."""
    preview = image.convert("RGB").copy()
    preview.thumbnail((settings.thumbnail_side, settings.thumbnail_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=settings.jpeg_quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _image_data_url(image: Image.Image, quality: int = 82) -> str:
    """Return a base64 JPEG data URL of ``image`` (used for the overlay)."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_image(data: bytes, settings: DashboardSettings) -> Image.Image:
    """Validate and decode uploaded bytes into a PIL image.

    Raises
    ------
    ImageInputError
        When the upload is empty, too large or not an image Pillow can read.
    """
    if not data:
        raise ImageInputError("The file is empty.")
    if len(data) > settings.max_upload_bytes:
        limit = settings.max_upload_bytes // (1024 * 1024)
        raise ImageInputError(f"Image is larger than {limit} MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise ImageInputError("This file is not a readable image. Use JPEG, PNG or WebP.") from None
    if image.width < 16 or image.height < 16:
        raise ImageInputError(f"Image is too small ({image.width}×{image.height}).")
    return image


def create_app(settings: Optional[DashboardSettings] = None) -> FastAPI:
    """Build the dashboard application.

    Parameters
    ----------
    settings:
        Paths and limits. Defaults to :class:`DashboardSettings` resolved
        against the project this file lives in.

    Returns
    -------
    FastAPI
        The configured application, ready for ``uvicorn``.
    """
    settings = settings or DashboardSettings()
    detector = DetectorService(settings)
    reports = ReportsService(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Load the checkpoint once, before the first request arrives."""
        started = time.perf_counter()
        try:
            await run_in_threadpool(detector.load)
            LOGGER.info("detector loaded in %.2fs", time.perf_counter() - started)
        except Exception as error:  # keep serving so the page can report it
            LOGGER.error("could not load detector: %s", error)
        yield

    app = FastAPI(
        title="Local detection API",
        description="Detect and name the waste objects in an image.",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.detector = detector
    app.state.reports = reports

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["percent"] = presentation.percent
    templates.env.filters["thousands"] = presentation.thousands
    templates.env.filters["duration"] = presentation.duration
    templates.env.filters["class_label"] = presentation.class_label
    templates.env.filters["model_label"] = presentation.model_label

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if Path(str(settings.figures_dir)).exists():
        app.mount("/figures", StaticFiles(directory=str(settings.figures_dir)), name="figures")

    def base_context(request: Request, active: str) -> Dict[str, object]:
        """Shared template context: navigation state and load errors."""
        return {
            "request": request,
            "active": active,
            "load_error": detector.load_error,
        }

    async def detect_from_upload(
        upload: UploadFile, want_annotated: bool, threshold: Optional[float] = None
    ) -> Tuple[Dict[str, object], Image.Image]:
        """Decode an upload, detect the objects in it and describe them."""
        data = await upload.read(settings.max_upload_bytes + 1)
        image = _decode_image(data, settings)
        result = await run_in_threadpool(detector.detect, image, threshold)
        annotated = None
        if want_annotated:
            overlay = await run_in_threadpool(detector.annotate, image, result)
            annotated = _image_data_url(overlay)
        payload = detector.describe(result, upload.filename or "frame", image, annotated)
        payload["image"]["thumbnail"] = _thumbnail_data_url(image, settings)
        return payload, image

    # -- screens -----------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def demo_page(request: Request) -> HTMLResponse:
        """Upload screen."""
        context = base_context(request, "demo")
        context.update({"result": None, "error": None})
        return templates.TemplateResponse(request, "demo.html", context)

    @app.get("/live", response_class=HTMLResponse, include_in_schema=False)
    async def live_page(request: Request) -> HTMLResponse:
        """Live camera screen."""
        context = base_context(request, "live")
        context["threshold"] = settings.detect_threshold
        return templates.TemplateResponse(request, "live.html", context)

    @app.get("/results", response_class=HTMLResponse, include_in_schema=False)
    async def results_page(request: Request) -> HTMLResponse:
        """Results screen built from the pipeline reports."""
        context = base_context(request, "results")
        bundle = await run_in_threadpool(reports.load)
        context.update(
            {
                "reports": bundle,
                "best": bundle.models.get(bundle.best_model),
                "missing": settings.missing_artifacts(),
                "detection": reports.load_detection(),
            }
        )
        return templates.TemplateResponse(request, "results.html", context)

    # -- upload without JavaScript -----------------------------------------
    @app.post("/detect", response_class=HTMLResponse, include_in_schema=False)
    async def detect_form(
        request: Request,
        file: UploadFile = File(...),
        threshold: Optional[float] = Form(None),
    ) -> HTMLResponse:
        """Detect objects in an upload and render the result inside the page."""
        context = base_context(request, "demo")
        try:
            payload, _ = await detect_from_upload(file, want_annotated=True, threshold=threshold)
            context.update({"result": payload, "error": None})
        except ImageInputError as error:
            context.update({"result": None, "error": str(error)})
        return templates.TemplateResponse(request, "demo.html", context)

    # -- JSON API used by both screens -------------------------------------
    @app.post(
        "/api/detect",
        response_model=DetectionResponse,
        responses={400: {"model": ErrorResponse}},
        summary="Detect the waste objects in one image",
    )
    async def detect_api(
        file: UploadFile = File(..., description="JPEG, PNG or WebP image"),
        threshold: Optional[float] = Form(None, description="Minimum confidence for an object to be reported"),
        annotated: bool = Form(False, description="Include the annotated image in the response"),
    ) -> JSONResponse:
        """Detect waste objects and return one box, material and probability per object."""
        try:
            payload, _ = await detect_from_upload(file, want_annotated=annotated, threshold=threshold)
        except ImageInputError as error:
            return JSONResponse(status_code=400, content={"detail": str(error)})
        return JSONResponse(content=payload)

    @app.get("/api/health", summary="Model and server status")
    async def health() -> Dict[str, object]:
        """Report whether the detector is loaded."""
        return {
            "status": "ok" if detector.is_loaded else "degraded",
            "model_loaded": detector.is_loaded,
            "error": detector.load_error,
        }

    return app


app = create_app()
