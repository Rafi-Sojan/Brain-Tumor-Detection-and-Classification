"""FastAPI application for research-only brain MRI predictions."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from .inference import DISCLAIMER, InferenceEngine
from .schemas import HealthResponse, MetricsResponse, PredictionResponse

LOGGER = logging.getLogger("brain_tumor_api")
TEMPLATE_PATH = Path(__file__).with_name("templates") / "index.html"


def create_app(engine: InferenceEngine | None = None) -> FastAPI:
    """Create the API with optional dependency injection for tests and demos."""

    state = {
        "engine": engine,
        "requests_total": 0,
        "predictions_total": 0,
        "errors_total": 0,
    }

    @asynccontextmanager
    async def lifespan(_application: FastAPI) -> AsyncIterator[None]:
        """Log startup/shutdown without forcing model loading in test imports."""

        LOGGER.info("Brain tumor inference API starting; model loads lazily on first prediction")
        yield
        LOGGER.info("Brain tumor inference API stopped")

    api = FastAPI(
        title="Brain Tumor Research Inference API",
        version="0.1.0",
        description="Research-only EfficientNet-B0 inference with optional Grad-CAM.",
        lifespan=lifespan,
    )

    def get_engine() -> InferenceEngine:
        """Return the injected engine or lazily construct the configured production engine."""

        if state["engine"] is None:
            try:
                state["engine"] = InferenceEngine.from_environment()
            except Exception as exc:
                LOGGER.exception("Unable to load inference engine")
                raise HTTPException(status_code=503, detail=f"Model is not ready: {exc}") from exc
        return state["engine"]

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        """Serve the minimal browser upload page."""

        if not TEMPLATE_PATH.exists():
            raise HTTPException(status_code=500, detail="UI template is missing")
        return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))

    @api.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        """Return liveness and whether a model is currently loaded."""

        loaded_engine = state["engine"]
        return HealthResponse(
            status="ok" if loaded_engine is not None else "starting",
            model_loaded=loaded_engine is not None,
            device=str(loaded_engine.device) if loaded_engine is not None else None,
        )

    @api.get("/readyz", response_model=HealthResponse)
    async def readyz() -> HealthResponse:
        """Load the model and return a readiness response for deployment probes."""

        loaded_engine = get_engine()
        return HealthResponse(status="ready", model_loaded=True, device=str(loaded_engine.device))

    @api.get("/metrics", response_model=MetricsResponse)
    async def metrics() -> MetricsResponse:
        """Expose process-local counters for lightweight monitoring."""

        return MetricsResponse(
            requests_total=state["requests_total"],
            predictions_total=state["predictions_total"],
            errors_total=state["errors_total"],
        )

    @api.post("/predict", response_model=PredictionResponse)
    async def predict(
        file: UploadFile = File(...),  # noqa: B008
        include_gradcam: bool = Form(True),
    ) -> PredictionResponse:
        """Validate an uploaded image and return class probabilities and explanation."""

        state["requests_total"] += 1
        try:
            payload = await file.read()
            prediction = get_engine().predict_bytes(payload, include_gradcam=include_gradcam)
            state["predictions_total"] += 1
            return PredictionResponse(
                filename=file.filename or "upload",
                predicted_class=prediction.predicted_class,
                confidence=prediction.confidence,
                probabilities=prediction.probabilities,
                grayscale_image_base64=prediction.grayscale_image_base64,
                gradcam_overlay_base64=prediction.gradcam_overlay_base64,
                disclaimer=DISCLAIMER,
            )
        except HTTPException:
            state["errors_total"] += 1
            raise
        except ValueError as exc:
            state["errors_total"] += 1
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            state["errors_total"] += 1
            LOGGER.exception("Prediction request failed")
            raise HTTPException(status_code=500, detail="Prediction failed") from exc

    return api


app = create_app()
