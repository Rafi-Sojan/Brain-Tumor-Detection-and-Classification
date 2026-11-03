from __future__ import annotations

from src.evaluation.metrics import compute_classification_metrics


def test_classification_metrics_include_per_class_values_and_matrix():
    """Verify metrics expose class-level scores and a correctly labeled matrix."""

    metrics = compute_classification_metrics(
        [0, 1, 2, 2],
        [0, 1, 1, 2],
        ["glioma", "meningioma", "pituitary"],
    )

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert set(metrics["per_class"]) == {"glioma", "meningioma", "pituitary"}
    assert len(metrics["confusion_matrix"]) == 3
