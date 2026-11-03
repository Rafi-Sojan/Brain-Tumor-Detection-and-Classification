"""Confusion-matrix visualization helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    class_names: Sequence[str],
    output_path: str | Path,
    *,
    normalize: bool = False,
) -> None:
    """Render and save a labeled confusion matrix.

    Args:
        matrix: Square confusion matrix with rows as true classes.
        class_names: Labels in matrix row/column order.
        output_path: PNG or other Matplotlib-supported destination.
        normalize: Normalize each row to proportions when true.
    """

    values = np.asarray(matrix, dtype=float)
    if values.shape != (len(class_names), len(class_names)):
        raise ValueError("matrix shape must match the number of class names")
    display_values = values / np.maximum(values.sum(axis=1, keepdims=True), 1.0) if normalize else values
    annotations = np.vectorize(lambda value: f"{value:.2f}" if normalize else f"{int(value)}")(display_values)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        display_values,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axis,
    )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Normalized confusion matrix" if normalize else "Confusion matrix")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
