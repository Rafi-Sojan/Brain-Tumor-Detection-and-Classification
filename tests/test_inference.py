"""Inference-engine tests using a tiny synthetic PyTorch model."""

from __future__ import annotations

import io

import torch
from PIL import Image

from app.inference import InferenceEngine


def test_inference_engine_predicts_image_bytes_without_gradcam() -> None:
    """The engine decodes an image and returns normalized class probabilities."""

    model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(3, 2),
    )
    engine = InferenceEngine(model, ["glioma", "pituitary"], device=torch.device("cpu"))
    image_buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color=(120, 80, 40)).save(image_buffer, format="PNG")
    prediction = engine.predict_bytes(image_buffer.getvalue(), include_gradcam=False)
    assert prediction.predicted_class in {"glioma", "pituitary"}
    assert len(prediction.probabilities) == 2
    assert abs(sum(float(item["probability"]) for item in prediction.probabilities) - 1.0) < 1e-6
