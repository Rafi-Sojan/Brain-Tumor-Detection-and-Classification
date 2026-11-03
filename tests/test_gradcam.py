from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from src.explainability.gradcam import (
    generate_gradcam,
    overlay_heatmap,
)
from src.models.efficientnet import EfficientNetB0Classifier


def test_gradcam_returns_finite_input_sized_heatmap():
    """Verify Grad-CAM produces a normalized heatmap for a synthetic input."""

    model = EfficientNetB0Classifier(pretrained=False)
    inputs = torch.randn(1, 3, 64, 64, requires_grad=True)
    heatmaps, classes = generate_gradcam(model, inputs)

    assert tuple(heatmaps.shape) == (1, 64, 64)
    assert classes.shape == (1,)
    assert torch.isfinite(heatmaps).all()
    assert float(heatmaps.min()) >= 0.0
    assert float(heatmaps.max()) <= 1.0


def test_overlay_heatmap_returns_rgb_image():
    """Verify heatmap blending creates a same-sized RGB image."""

    image = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB")
    heatmap = np.ones((8, 8), dtype=np.float32)

    overlay = overlay_heatmap(image, heatmap)

    assert overlay.mode == "RGB"
    assert overlay.size == image.size
