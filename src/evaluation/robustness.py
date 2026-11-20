"""Calibration, corruption robustness, and external-manifest validation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.figshare import validate_manifest
from src.data.loader import FigshareMatDataset
from src.data.preprocessing import (
    PreprocessingConfig,
    image_array_to_pil,
    preprocess_image,
)
from src.models.efficientnet import EfficientNetB0Classifier
from src.training.train import load_checkpoint, resolve_device

from .evaluation import evaluate_model


def calibration_metrics(
    labels: Sequence[int],
    probabilities: Sequence[Sequence[float]],
    *,
    bins: int = 10,
) -> dict[str, float | int]:
    """Compute expected calibration error, Brier score, and multiclass NLL."""

    if bins < 1:
        raise ValueError("bins must be positive")
    targets = np.asarray(labels, dtype=np.int64)
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or len(targets) != len(values):
        raise ValueError("labels and probabilities have incompatible shapes")
    if len(targets) == 0:
        raise ValueError("At least one prediction is required")
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("Probabilities must be in [0, 1]")

    predictions = values.argmax(axis=1)
    confidence = values.max(axis=1)
    correctness = (predictions == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        selected = (confidence > lower) & (confidence <= upper)
        if index == 0:
            selected = (confidence >= lower) & (confidence <= upper)
        if selected.any():
            ece += float(selected.mean()) * abs(float(correctness[selected].mean()) - float(confidence[selected].mean()))

    one_hot = np.zeros_like(values)
    one_hot[np.arange(len(targets)), targets] = 1.0
    brier = float(np.mean(np.sum((values - one_hot) ** 2, axis=1)))
    nll = float(-np.log(np.clip(values[np.arange(len(targets)), targets], 1e-12, 1.0)).mean())
    return {"expected_calibration_error": ece, "brier_score": brier, "negative_log_likelihood": nll, "bins": bins}


def _corruption_transform(name: str, severity: int) -> Callable[[np.ndarray], torch.Tensor]:
    """Build a deterministic image corruption transform for robustness testing."""

    if severity < 1:
        raise ValueError("severity must be positive")
    random_state = np.random.default_rng(42 + severity)

    def transform(image: np.ndarray) -> torch.Tensor:
        """Apply one corruption to an image and then use the shared preprocessing contract."""

        values = np.asarray(image_array_to_pil(image), dtype=np.float32)
        if name == "brightness":
            values = values + 24.0 * severity
        elif name == "contrast":
            mean = values.mean(axis=(0, 1), keepdims=True)
            values = (values - mean) * (1.0 + 0.25 * severity) + mean
        elif name == "gaussian_noise":
            values = values + random_state.normal(0.0, 12.0 * severity, values.shape)
        else:
            raise ValueError(f"Unsupported corruption: {name}")
        return preprocess_image(np.clip(values, 0.0, 255.0).astype(np.uint8), train=False)

    return transform


def _evaluate_manifest(
    model: torch.nn.Module,
    manifest: pd.DataFrame,
    data_dir: str | Path,
    class_to_index: dict[str, int],
    class_names: list[str],
    device: torch.device,
    *,
    batch_size: int,
    transform: Callable[[np.ndarray], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate one manifest with optional deterministic image corruption."""

    dataset = FigshareMatDataset(
        manifest,
        data_dir,
        class_to_index,
        preprocessing_config=PreprocessingConfig(),
        train=False,
        transform=transform,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return evaluate_model(model, loader, class_names, device)


def run_validation(
    *,
    manifest_path: str | Path,
    data_dir: str | Path,
    checkpoint_path: str | Path,
    class_map_path: str | Path,
    output_dir: str | Path,
    device_name: str = "auto",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run clean, calibrated, and corruption-robustness evaluation."""

    manifest = pd.read_csv(manifest_path)
    validate_manifest(manifest)
    class_to_index = json.loads(Path(class_map_path).read_text(encoding="utf-8"))
    class_names = [name for name, _ in sorted(class_to_index.items(), key=lambda item: item[1])]
    device = resolve_device(device_name)
    model = EfficientNetB0Classifier(num_classes=len(class_names), pretrained=False)
    load_checkpoint(model, checkpoint_path, device=device)
    model.to(device)

    clean = _evaluate_manifest(model, manifest, data_dir, class_to_index, class_names, device, batch_size=batch_size)
    clean_metrics = clean["metrics"]
    clean_predictions = clean["predictions"]
    result: dict[str, Any] = {
        "manifest": str(manifest_path),
        "image_count": len(manifest),
        "patient_count": int(manifest["patient_id"].nunique()),
        "clean_metrics": clean_metrics,
        "calibration": calibration_metrics(clean_predictions["labels"], clean_predictions["probabilities"]),
        "corruptions": {},
    }

    for name in ("brightness", "contrast", "gaussian_noise"):
        evaluation = _evaluate_manifest(
            model,
            manifest,
            data_dir,
            class_to_index,
            class_names,
            device,
            batch_size=batch_size,
            transform=_corruption_transform(name, severity=1),
        )
        metrics = evaluation["metrics"]
        result["corruptions"][name] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "validation_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _parse_cli() -> argparse.Namespace:
    """Parse the external or held-out manifest validation command."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--class-map", type=Path, default=Path("configs/classes.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/validation"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    """Run validation and print the JSON report."""

    args = _parse_cli()
    report = run_validation(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        class_map_path=args.class_map,
        output_dir=args.output_dir,
        device_name=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
