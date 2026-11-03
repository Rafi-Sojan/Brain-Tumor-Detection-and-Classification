from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.data.preprocessing import (
    PreprocessingConfig,
    image_array_to_pil,
    preprocess_image,
    preprocessing_contract,
)


def test_grayscale_image_becomes_rgb_pil_image():
    """Verify grayscale arrays are converted to the three-channel model input format."""

    image = image_array_to_pil(np.arange(16, dtype=np.float32).reshape(4, 4))

    assert image.mode == "RGB"
    assert image.size == (4, 4)


def test_preprocessing_returns_normalized_three_channel_tensor():
    """Verify evaluation preprocessing returns a finite, normalized CHW tensor."""

    config = PreprocessingConfig(image_size=32, rotation_degrees=0)
    tensor = preprocess_image(np.zeros((8, 8), dtype=np.uint8), config=config, train=False)

    assert tuple(tensor.shape) == (3, 32, 32)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_preprocessing_contract_is_json_serializable():
    """Verify preprocessing metadata uses JSON-friendly values for artifact storage."""

    contract = preprocessing_contract(PreprocessingConfig(image_size=64))

    assert contract["image_size"] == 64
    assert isinstance(contract["imagenet_mean"], list)
