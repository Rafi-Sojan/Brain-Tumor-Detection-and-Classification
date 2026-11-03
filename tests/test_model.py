from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.models.efficientnet import EfficientNetB0Classifier


def test_efficientnet_forward_returns_three_class_logits():
    """Verify the baseline model returns one logit vector per input image."""

    model = EfficientNetB0Classifier(pretrained=False)
    outputs = model(torch.randn(2, 3, 64, 64))

    assert tuple(outputs.shape) == (2, 3)


def test_efficientnet_probabilities_sum_to_one():
    """Verify the probability helper returns normalized class probabilities."""

    model = EfficientNetB0Classifier(pretrained=False)
    probabilities = model.predict_proba(torch.randn(2, 3, 64, 64))

    assert tuple(probabilities.shape) == (2, 3)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(2), atol=1e-5)


def test_efficientnet_freeze_and_unfreeze_backbone():
    """Verify transfer-learning controls change only the intended parameters."""

    model = EfficientNetB0Classifier(pretrained=False)
    model.freeze_backbone()

    assert all(not parameter.requires_grad for parameter in model.feature_extractor.parameters())
    assert all(parameter.requires_grad for parameter in model.backbone.classifier.parameters())

    model.unfreeze_backbone()
    assert all(parameter.requires_grad for parameter in model.parameters())
