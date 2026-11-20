"""API contract tests that do not load the MRI checkpoint."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from app.app import create_app
from app.inference import Prediction


class FakeEngine:
    """Small deterministic engine used to test HTTP behavior without model files."""

    device = "cpu"

    def predict_bytes(self, payload: bytes, *, include_gradcam: bool = True) -> Prediction:
        """Return a stable fake prediction after checking the upload is non-empty."""

        if not payload:
            raise ValueError("Upload is empty")
        return Prediction(
            predicted_class="glioma",
            confidence=0.75,
            probabilities=[
                {"class_name": "glioma", "probability": 0.75},
                {"class_name": "meningioma", "probability": 0.15},
                {"class_name": "pituitary", "probability": 0.10},
            ],
            gradcam_overlay_base64="overlay" if include_gradcam else None,
        )


def test_health_and_readiness_with_injected_engine() -> None:
    """Health endpoints report an injected test engine without loading a checkpoint."""

    client = TestClient(create_app(FakeEngine()))
    assert client.get("/healthz").json()["model_loaded"] is True
    assert client.get("/readyz").status_code == 200


def test_predict_returns_research_response() -> None:
    """Prediction responses contain probabilities and the research disclaimer."""

    image_buffer = io.BytesIO()
    Image.new("L", (32, 32), color=128).save(image_buffer, format="PNG")
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/predict",
        files={"file": ("slice.png", image_buffer.getvalue(), "image/png")},
        data={"include_gradcam": "false"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == "glioma"
    assert body["gradcam_overlay_base64"] is None
    assert "not a medical diagnosis" in body["disclaimer"]
