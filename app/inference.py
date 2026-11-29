"""Model loading and single-image inference for the Phase 2 API."""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from src.data.preprocessing import PreprocessingConfig, preprocess_image
from src.explainability.gradcam import generate_gradcam, overlay_heatmap
from src.models.efficientnet import EfficientNetB0Classifier
from src.training.train import load_checkpoint, resolve_device

DISCLAIMER = (
    "Research prototype only. This output is not a medical diagnosis and must not "
    "be used for clinical decisions."
)


@dataclass(frozen=True)
class Prediction:
    """Serializable prediction values produced by :class:`InferenceEngine`."""

    predicted_class: str
    confidence: float
    probabilities: list[dict[str, float | str]]
    gradcam_overlay_base64: str | None
    grayscale_image_base64: str | None = None


class InferenceEngine:
    """Load one trained checkpoint and serve deterministic image predictions."""

    def __init__(
        self,
        model: torch.nn.Module,
        class_names: list[str],
        *,
        device: torch.device,
        preprocessing_config: PreprocessingConfig | None = None,
        max_upload_bytes: int = 10 * 1024 * 1024,
    ) -> None:
        """Initialize an inference engine around an already-loaded model."""

        if len(class_names) < 2:
            raise ValueError("At least two class names are required")
        if max_upload_bytes < 1:
            raise ValueError("max_upload_bytes must be positive")
        self.model = model.to(device).eval()
        self.class_names = class_names
        self.device = device
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.max_upload_bytes = max_upload_bytes

    @classmethod
    def from_environment(cls) -> InferenceEngine:
        """Load the checkpoint, class map, and device selected by environment variables."""

        checkpoint_path = Path(os.getenv("MODEL_PATH", "models/best.pt"))
        class_map_path = Path(os.getenv("CLASS_MAP_PATH", "configs/classes.json"))
        requested_device = os.getenv("DEVICE", "auto")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        if not class_map_path.exists():
            raise FileNotFoundError(f"Class map not found: {class_map_path}")

        class_to_index = json.loads(class_map_path.read_text(encoding="utf-8"))
        class_names = [name for name, _ in sorted(class_to_index.items(), key=lambda item: item[1])]
        device = resolve_device(requested_device)
        model = EfficientNetB0Classifier(num_classes=len(class_names), pretrained=False)
        load_checkpoint(model, checkpoint_path, device=device)
        return cls(
            model,
            class_names,
            device=device,
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        )

    @staticmethod
    def _decode_image(payload: bytes) -> Image.Image:
        """Decode a common image upload and normalize it to RGB pixels."""

        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
                return image.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Upload is not a readable PNG, JPEG, TIFF, or compatible image") from exc

    @staticmethod
    def _encode_png(image: Image.Image) -> str:
        """Encode a PIL image as a base64 PNG for JSON transport."""

        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def predict_bytes(self, payload: bytes, *, include_gradcam: bool = True) -> Prediction:
        """Predict one uploaded image and optionally return a Grad-CAM overlay."""

        if not payload:
            raise ValueError("Upload is empty")
        if len(payload) > self.max_upload_bytes:
            raise ValueError(f"Upload exceeds the {self.max_upload_bytes // (1024 * 1024)} MiB limit")

        original = self._decode_image(payload)
        grayscale_base64 = self._encode_png(original.convert("L"))
        image_array = np.asarray(original)
        tensor = preprocess_image(image_array, config=self.preprocessing_config, train=False)
        inputs = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            probabilities_tensor = torch.softmax(self.model(inputs), dim=1)[0]
        probabilities = probabilities_tensor.detach().cpu().tolist()
        predicted_index = int(np.argmax(probabilities))
        overlay_base64 = None
        if include_gradcam:
            heatmaps, _ = generate_gradcam(self.model, inputs, target_class=predicted_index)
            overlay = overlay_heatmap(original, heatmaps[0])
            overlay_base64 = self._encode_png(overlay)

        return Prediction(
            predicted_class=self.class_names[predicted_index],
            confidence=float(probabilities[predicted_index]),
            probabilities=[
                {"class_name": name, "probability": float(probability)}
                for name, probability in zip(self.class_names, probabilities, strict=True)
            ],
            grayscale_image_base64=grayscale_base64,
            gradcam_overlay_base64=overlay_base64,
        )


def build_demo_engine() -> InferenceEngine:
    """Build the production engine from the configured local checkpoint."""

    return InferenceEngine.from_environment()
