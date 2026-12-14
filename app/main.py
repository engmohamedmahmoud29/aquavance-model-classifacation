"""FastAPI application: the local waste-classification dashboard.

Two screens, both served from this process:

``/`` and ``/live``
    Classify one uploaded image, or classify the centre of a live camera frame.
``/results``
    The model comparison, confusion matrices, per-class scores, training
    curves and the dataset summary, read from the reports the notebook wrote.

The app is created by :func:`create_app` so tests and scripts can build one
against a different set of paths.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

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

LOGGER = logging.getLogger("aquavance.dashboard")

ACCEPTED_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _thumbnail_data_url(image: Image.Image, settings: DashboardSettings) -> str:
    """Return a small base64 JPEG preview of ``image`` for the result card."""
    preview = image.convert("RGB").copy()
    preview.thumbnail((settings.thumbnail_side, settings.thumbnail_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=settings.jpeg_quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _decode_image(data: bytes, settings: DashboardSettings, filename: str) -> Image.Image:
    """Validate and decode uploaded bytes into a PIL image.

    Raises
    ------
    ImageInputError
        When the upload is empty, too large or not an image Pillow can read.
    """
    if not data:
        raise ImageInputError("الملف فاضي. اختار صورة تاني.")
    if len(data) > settings.max_upload_bytes:
        limit = settings.max_upload_bytes // (1024 * 1024)
        raise ImageInputError(f"حجم الصورة أكبر من {limit} ميجا. صغّرها وجرّب تاني.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise ImageInputError("الملف ده مش صورة مقروءة. المسموح: JPG أو PNG أو WEBP.") from None
    if image.width < 16 or image.height < 16:
        raise ImageInputError(f"الصورة صغيرة أوي ({image.width}×{image.height}).")
    return image


def create_app(settings: Optional[DashboardSettings] = None) -> FastAPI:
    """Build the dashboard application.

    Parameters
    ----------
    settings:
        Paths and limits.  Defaults to :class:`DashboardSettings` resolved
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
        except Exception as error:  # keep serving so the page can explain it
            LOGGER.error("could not load checkpoint: %s", error)
        yield

    app = FastAPI(
        title="تصنيف الصور — API محلي",
        description="لوحة محلية لعرض نتائج موديل تصنيف المخلفات وتجربته على صورة أو كاميرا.",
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
    templates.env.filters["class_note"] = presentation.class_note
    templates.env.filters["model_label"] = presentation.model_label

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if Path(str(settings.figures_dir)).exists():
        app.mount("/figures", StaticFiles(directory=str(settings.figures_dir)), name="figures")

    def base_context(request: Request, active: str) -> Dict[str, object]:
        """Shared template context: navigation state and model identity."""
        model_info: Optional[Dict[str, object]] = None
        if classifier.is_loaded:
            try:
                model_info = classifier.model_info()
            except Exception:  # pragma: no cover - defensive
                model_info = None
        return {
            "request": request,
            "active": active,
            "model_info": model_info,
            "load_error": classifier.load_error,
            "version": __version__,
        }

    async def predict_from_upload(upload: UploadFile, want_thumbnail: bool) -> Dict[str, object]:
        """Decode an upload, classify it and shape the response payload."""
        data = await upload.read(settings.max_upload_bytes + 1)
        image = _decode_image(data, settings, upload.filename or "frame")
        prediction = await run_in_threadpool(classifier.predict, image)
        thumbnail = _thumbnail_data_url(image, settings) if want_thumbnail else None
        return classifier.describe_prediction(prediction, upload.filename or "frame", image, thumbnail)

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
        names = classifier.class_names() if classifier.is_loaded else tuple(presentation.CLASS_LABELS_AR)
        context["classes"] = [(name, presentation.class_label(name)) for name in names]
        return templates.TemplateResponse(request, "live.html", context)

    @app.get("/results", response_class=HTMLResponse, include_in_schema=False)
    async def results_page(request: Request) -> HTMLResponse:
        """Results screen built from the notebook reports."""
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

    # -- upload without JavaScript (progressive enhancement) ---------------
    @app.post("/predict", response_class=HTMLResponse, include_in_schema=False)
    async def predict_form(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
        """Classify an upload and render the result inside the page."""
        context = base_context(request, "demo")
        try:
            payload = await predict_from_upload(file, want_thumbnail=True)
            context.update({"result": payload, "error": None})
        except ImageInputError as error:
            context.update({"result": None, "error": str(error)})
        return templates.TemplateResponse(request, "demo.html", context)

    # -- JSON API used by both screens -------------------------------------
    @app.post(
        "/api/predict",
        response_model=PredictionResponse,
        responses={400: {"model": ErrorResponse}},
        summary="صنّف صورة واحدة",
    )
    async def predict_api(
        file: UploadFile = File(..., description="صورة JPG/PNG/WEBP"),
        thumbnail: bool = Form(True, description="إرجاع معاينة صغيرة مع النتيجة"),
    ) -> JSONResponse:
        """Classify one image and return the class with all probabilities.

        Used by the upload screen (with a preview) and by the live-camera
        screen (``thumbnail=false``, several frames per second).
        """
        try:
            payload = await predict_from_upload(file, want_thumbnail=thumbnail)
        except ImageInputError as error:
            return JSONResponse(status_code=400, content={"detail": str(error)})
        return JSONResponse(content=payload)

    @app.get("/api/health", summary="حالة اللوحة والموديل")
    async def health() -> Dict[str, object]:
        """Report whether the model is loaded and which artefacts are missing."""
        return {
            "status": "ok" if classifier.is_loaded else "degraded",
            "version": __version__,
            "model_loaded": classifier.is_loaded,
            "load_error": classifier.load_error,
            "checkpoint": str(settings.checkpoint),
            "missing_artifacts": settings.missing_artifacts(),
        }

    return app


app = create_app()
