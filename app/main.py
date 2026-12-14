"""FastAPI application: the local waste-classification dashboard.

Screens served by this process:

``/``
    Classify one uploaded image.
``/live``
    Classify the centre region of a live camera feed.
``/results``
    Model comparison, confusion matrices, per-class scores, dataset summary
    and training curves, read from the reports the pipeline wrote.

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
from .schemas import ErrorResponse, PredictionResponse
from .services import ClassifierService, ReportsService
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
    """Return a base64 JPEG data URL of ``image`` (used for the tile overlay)."""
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
    classifier = ClassifierService(settings)
    reports = ReportsService(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Load the checkpoint once, before the first request arrives."""
        started = time.perf_counter()
        try:
            await run_in_threadpool(classifier.load)
            LOGGER.info("checkpoint loaded in %.2fs", time.perf_counter() - started)
        except Exception as error:  # keep serving so the page can report it
            LOGGER.error("could not load checkpoint: %s", error)
        yield

    app = FastAPI(
        title="Local inference API",
        description="Classify an image with the trained waste-classification model.",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.classifier = classifier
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
            "load_error": classifier.load_error,
        }

    async def predict_from_upload(
        upload: UploadFile, want_thumbnail: bool
    ) -> Tuple[Dict[str, object], Image.Image]:
        """Decode an upload, classify it and return the payload with the image."""
        data = await upload.read(settings.max_upload_bytes + 1)
        image = _decode_image(data, settings)
        prediction = await run_in_threadpool(classifier.predict, image)
        thumbnail = _thumbnail_data_url(image, settings) if want_thumbnail else None
        payload = classifier.describe_prediction(prediction, upload.filename or "frame", image, thumbnail)
        return payload, image

    async def regions_for(image: Image.Image, max_tiles: int = 36) -> Dict[str, object]:
        """Run the tiled analysis and attach the annotated overlay."""
        tiled, overlay = await run_in_threadpool(classifier.analyze_regions, image, 0.34, 0.25, 0.60, max_tiles)
        regions = classifier.describe_regions(tiled)
        regions["annotated"] = _image_data_url(overlay)
        return regions

    # -- screens -----------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def demo_page(request: Request) -> HTMLResponse:
        """Upload screen."""
        context = base_context(request, "demo")
        context.update({"result": None, "regions": None, "error": None})
        return templates.TemplateResponse(request, "demo.html", context)

    @app.get("/live", response_class=HTMLResponse, include_in_schema=False)
    async def live_page(request: Request) -> HTMLResponse:
        """Live camera screen."""
        context = base_context(request, "live")
        names = classifier.class_names() if classifier.is_loaded else tuple(presentation.CLASS_LABELS)
        context["classes"] = [(name, presentation.class_label(name)) for name in names]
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
            }
        )
        return templates.TemplateResponse(request, "results.html", context)

    # -- upload without JavaScript -----------------------------------------
    @app.post("/predict", response_class=HTMLResponse, include_in_schema=False)
    async def predict_form(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
        """Classify an upload and render the result inside the page."""
        context = base_context(request, "demo")
        try:
            payload, image = await predict_from_upload(file, want_thumbnail=True)
            regions = await regions_for(image)
            context.update({"result": payload, "regions": regions, "error": None})
        except ImageInputError as error:
            context.update({"result": None, "regions": None, "error": str(error)})
        return templates.TemplateResponse(request, "demo.html", context)

    # -- JSON API used by both screens -------------------------------------
    @app.post(
        "/api/predict",
        response_model=PredictionResponse,
        responses={400: {"model": ErrorResponse}},
        summary="Classify one image",
    )
    async def predict_api(
        file: UploadFile = File(..., description="JPEG, PNG or WebP image"),
        thumbnail: bool = Form(True, description="Include a small preview in the response"),
    ) -> JSONResponse:
        """Classify one image and return the class with all probabilities."""
        try:
            payload, _ = await predict_from_upload(file, want_thumbnail=thumbnail)
        except ImageInputError as error:
            return JSONResponse(status_code=400, content={"detail": str(error)})
        return JSONResponse(content=payload)

    @app.post("/api/analyze", summary="Tiled region analysis of one image")
    async def analyze_api(
        file: UploadFile = File(..., description="JPEG, PNG or WebP image"),
        max_tiles: int = Form(36, description="Upper bound on the number of tiles"),
        tile_fraction: float = Form(0.34, description="Tile side as a fraction of the shorter side"),
        overlap: float = Form(0.25, description="Fraction shared by neighbouring tiles"),
        threshold: float = Form(0.60, description="Minimum probability for a tile to be reported"),
        include_overlay: bool = Form(True, description="Include the annotated image in the response"),
    ) -> JSONResponse:
        """Classify overlapping tiles and report the confident regions."""
        try:
            data = await file.read(settings.max_upload_bytes + 1)
            image = _decode_image(data, settings)
            tiled, overlay = await run_in_threadpool(
                classifier.analyze_regions,
                image,
                max(0.15, min(tile_fraction, 1.0)),
                max(0.0, min(overlap, 0.8)),
                max(0.3, min(threshold, 0.99)),
                max(1, min(max_tiles, 64)),
            )
        except ImageInputError as error:
            return JSONResponse(status_code=400, content={"detail": str(error)})
        payload = classifier.describe_regions(tiled)
        payload["model"] = {
            "name": str(classifier.model_info()["name"]),
            "image_size": int(classifier.model_info()["image_size"]),  # type: ignore[arg-type]
        }
        payload["image"] = {"filename": file.filename or "frame", "width": image.width, "height": image.height}
        if include_overlay:
            payload["annotated"] = _image_data_url(overlay)
        return JSONResponse(content=payload)

    @app.get("/api/health", summary="Model and server status")
    async def health() -> Dict[str, object]:
        """Report whether the model is loaded."""
        return {
            "status": "ok" if classifier.is_loaded else "degraded",
            "model_loaded": classifier.is_loaded,
            "error": classifier.load_error,
        }

    return app


app = create_app()
