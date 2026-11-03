"""Shared PyTorch preprocessing for training and inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image
from torchvision import transforms


@dataclass(frozen=True)
class PreprocessingConfig:
    """Image preprocessing contract used by train, evaluation, and inference."""

    image_size: int = 224
    rotation_degrees: float = 5.0
    horizontal_flip_probability: float = 0.0
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def __post_init__(self) -> None:
        """Validate preprocessing dimensions, augmentation probabilities, and statistics."""

        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 <= self.horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal_flip_probability must be between 0 and 1")
        if self.rotation_degrees < 0:
            raise ValueError("rotation_degrees cannot be negative")
        if len(self.imagenet_mean) != 3 or len(self.imagenet_std) != 3:
            raise ValueError("ImageNet mean and std must each contain three values")


def image_array_to_pil(image: np.ndarray) -> Image.Image:
    """Convert a numeric MRI array to an RGB PIL image deterministically.

    Non-uint8 arrays are min-max scaled per image for visualization/model input.
    This contract must be reused at inference time.
    """

    array = np.asarray(image)
    array = np.squeeze(array)
    if array.ndim == 2:
        channels_last = False
    elif array.ndim == 3 and array.shape[-1] in {1, 3, 4}:
        channels_last = True
    elif array.ndim == 3 and array.shape[0] in {1, 3, 4}:
        array = np.moveaxis(array, 0, -1)
        channels_last = True
    else:
        raise ValueError(f"Expected a 2D grayscale or 3D channel image, got {array.shape}")

    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError("Image must contain finite numeric values")

    if array.dtype != np.uint8:
        values = array.astype(np.float32, copy=False)
        minimum = float(values.min())
        maximum = float(values.max())
        if 0.0 <= minimum and maximum <= 1.0:
            values = values * 255.0
        elif maximum > minimum:
            values = (values - minimum) * (255.0 / (maximum - minimum))
        else:
            values = np.zeros_like(values)
        array = np.clip(values, 0.0, 255.0).astype(np.uint8)

    if not channels_last:
        return Image.fromarray(array, mode="L").convert("RGB")
    if array.shape[-1] == 1:
        return Image.fromarray(array[..., 0], mode="L").convert("RGB")
    if array.shape[-1] == 4:
        return Image.fromarray(array, mode="RGBA").convert("RGB")
    return Image.fromarray(array, mode="RGB")


def build_transforms(config: PreprocessingConfig | None = None, *, train: bool) -> transforms.Compose:
    """Build train or evaluation transforms from one shared config."""

    config = config or PreprocessingConfig()
    operations: list[Any] = [
        transforms.Resize((config.image_size, config.image_size), antialias=True),
    ]
    if train and config.rotation_degrees > 0:
        operations.append(transforms.RandomRotation(config.rotation_degrees))
    if train and config.horizontal_flip_probability > 0:
        operations.append(transforms.RandomHorizontalFlip(config.horizontal_flip_probability))
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(config.imagenet_mean, config.imagenet_std),
        ]
    )
    return transforms.Compose(operations)


def preprocess_image(
    image: np.ndarray,
    *,
    config: PreprocessingConfig | None = None,
    train: bool = False,
) -> Any:
    """Convert an MRI array to a normalized PyTorch tensor."""

    transform = build_transforms(config, train=train)
    return transform(image_array_to_pil(image))


def preprocessing_contract(config: PreprocessingConfig | None = None) -> dict[str, Any]:
    """Return a JSON-serializable record of the preprocessing settings."""

    values = asdict(config or PreprocessingConfig())
    values["imagenet_mean"] = list(values["imagenet_mean"])
    values["imagenet_std"] = list(values["imagenet_std"])
    return values
