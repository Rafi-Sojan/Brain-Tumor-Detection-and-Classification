"""Tests for calibration calculations."""

from src.evaluation.robustness import calibration_metrics


def test_calibration_metrics_are_finite() -> None:
    """Calibration metrics should be finite for valid multiclass probabilities."""

    result = calibration_metrics([0, 1, 0], [[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    assert 0.0 <= result["expected_calibration_error"] <= 1.0
    assert result["brier_score"] >= 0.0
    assert result["negative_log_likelihood"] >= 0.0
