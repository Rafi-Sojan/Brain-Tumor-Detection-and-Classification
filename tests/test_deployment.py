"""Deployment configuration and production inference smoke checks."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.app import create_app
from app.inference import InferenceEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_vercel_function_configuration_includes_runtime_and_excludes_research_files() -> None:
    """Check that Vercel targets the API entrypoint and omits development assets."""

    config = json.loads((PROJECT_ROOT / "vercel.json").read_text(encoding="utf-8"))
    function_config = config["functions"]["app/app.py"]
    exclusions = function_config["excludeFiles"]

    for pattern in ("data/**", "notebooks/**", "tests/**", "results/**", "requirements-dev.txt"):
        assert pattern in exclusions

    assert (PROJECT_ROOT / "models" / "best.pt").is_file()
    assert (PROJECT_ROOT / "configs" / "classes.json").is_file()
    assert (PROJECT_ROOT / "app" / "templates" / "index.html").is_file()


@pytest.mark.skipif(
    os.getenv("RUN_DEPLOYMENT_SMOKE") != "1",
    reason="Production-checkpoint smoke is enabled explicitly in CI.",
)
def test_production_checkpoint_readiness_and_prediction() -> None:
    """Load the shipped checkpoint and exercise readiness plus image/Grad-CAM output."""

    engine = InferenceEngine.from_environment()
    client = TestClient(create_app(engine))

    readiness = client.get("/readyz")
    assert readiness.status_code == 200
    assert readiness.json()["model_loaded"] is True

    image_buffer = io.BytesIO()
    Image.new("L", (128, 128), color=128).save(image_buffer, format="PNG")
    response = client.post(
        "/predict",
        files={"file": ("deployment-smoke.png", image_buffer.getvalue(), "image/png")},
        data={"include_gradcam": "true"},
    )

    assert response.status_code == 200
    prediction = response.json()
    assert prediction["grayscale_image_base64"]
    assert prediction["gradcam_overlay_base64"]
    assert abs(sum(item["probability"] for item in prediction["probabilities"]) - 1.0) < 1e-5
