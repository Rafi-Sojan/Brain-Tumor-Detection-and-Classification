"""Model prediction and held-out evaluation orchestration."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.loader import FigshareMatDataset
from src.data.preprocessing import PreprocessingConfig
from src.models.efficientnet import EfficientNetB0Classifier
from src.training.train import load_checkpoint, resolve_device

from .confusion_matrix import plot_confusion_matrix
from .metrics import compute_classification_metrics, save_metrics


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Collect labels, predictions, probabilities, and metadata without gradients."""

    model.eval()
    labels: list[int] = []
    predictions: list[int] = []
    probabilities: list[list[float]] = []
    image_ids: list[str] = []
    patient_ids: list[str] = []
    for batch in loader:
        images = batch["image"].to(device)
        logits = model(images)
        batch_probabilities = torch.softmax(logits, dim=1)
        labels.extend(batch["label"].tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        probabilities.extend(batch_probabilities.cpu().tolist())
        image_ids.extend(list(batch["image_id"]))
        patient_ids.extend(list(batch["patient_id"]))
    return {
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
        "image_ids": image_ids,
        "patient_ids": patient_ids,
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    class_names: Sequence[str],
    device: torch.device,
) -> dict[str, object]:
    """Evaluate a model and combine predictions with classification metrics."""

    predictions = predict(model, loader, device)
    metrics = compute_classification_metrics(
        predictions["labels"],
        predictions["predictions"],
        class_names,
    )
    return {"metrics": metrics, "predictions": predictions}


def save_evaluation_artifacts(
    evaluation: dict[str, object],
    class_names: Sequence[str],
    output_dir: str | Path,
) -> None:
    """Save JSON metrics, raw predictions, and labeled confusion-matrix images."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics = evaluation["metrics"]
    if not isinstance(metrics, dict):
        raise TypeError("evaluation['metrics'] must be a dictionary")
    save_metrics(metrics, output_path / "metrics.json")
    predictions = evaluation["predictions"]
    if not isinstance(predictions, dict):
        raise TypeError("evaluation['predictions'] must be a dictionary")
    (output_path / "predictions.json").write_text(
        json.dumps(predictions, indent=2),
        encoding="utf-8",
    )
    matrix = np.asarray(metrics["confusion_matrix"])
    plot_confusion_matrix(matrix, class_names, output_path / "confusion_matrix.png")


def _parse_cli() -> argparse.Namespace:
    """Parse arguments for the explicit held-out test evaluation command."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--class-map", type=Path, default=Path("configs/classes.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    """Evaluate one trained checkpoint on the untouched test manifest."""

    args = _parse_cli()
    class_to_index = json.loads(args.class_map.read_text(encoding="utf-8"))
    class_names = [name for name, _ in sorted(class_to_index.items(), key=lambda item: item[1])]
    test_manifest = pd.read_csv(args.test_manifest)
    dataset = FigshareMatDataset(
        test_manifest,
        args.data_dir,
        class_to_index,
        preprocessing_config=PreprocessingConfig(),
        train=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = EfficientNetB0Classifier(num_classes=len(class_to_index), pretrained=False)
    device = resolve_device(args.device)
    load_checkpoint(model, args.checkpoint, device=device)
    model.to(device)
    evaluation = evaluate_model(model, loader, class_names, device)
    save_evaluation_artifacts(evaluation, class_names, args.output_dir)
    print(json.dumps(evaluation["metrics"], indent=2))


if __name__ == "__main__":
    main()
