"""Classification metrics for held-out model evaluation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_classification_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, object]:
    """Compute accuracy, macro F1, per-class metrics, and a confusion matrix.

    Args:
        labels: Ground-truth class indices.
        predictions: Predicted class indices.
        class_names: Ordered names corresponding to class indices.

    Returns:
        A JSON-serializable dictionary containing aggregate and per-class metrics.
    """

    if len(labels) != len(predictions):
        raise ValueError("labels and predictions must have the same length")
    if not class_names:
        raise ValueError("class_names cannot be empty")
    label_indices = list(range(len(class_names)))
    report = classification_report(
        labels,
        predictions,
        labels=label_indices,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=label_indices)
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in class_names
    }
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=label_indices, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }


def save_metrics(metrics: dict[str, object], output_path: str | Path) -> None:
    """Write computed metrics as readable, sorted JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
