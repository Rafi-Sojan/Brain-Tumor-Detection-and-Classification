"""EfficientNet-B0 classifier used by the Phase 1 training pipeline."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class EfficientNetB0Classifier(nn.Module):
    """EfficientNet-B0 backbone with a configurable three-class head.

    The model returns logits because PyTorch's ``CrossEntropyLoss`` expects
    unnormalized logits. Use :meth:`predict_proba` for class probabilities.
    """

    def __init__(
        self,
        num_classes: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.5,
        pretrained: bool = False,
    ) -> None:
        """Initialize the backbone and replace its ImageNet classifier.

        Args:
            num_classes: Number of output classes.
            hidden_dim: Width of the hidden classification layer.
            dropout: Dropout probability before the final output layer.
            pretrained: Whether to request torchvision's ImageNet weights.

        Raises:
            ValueError: If model dimensions or dropout are invalid.
        """

        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1)")

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        input_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(input_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.dropout = dropout

    @property
    def feature_extractor(self) -> nn.Module:
        """Return the convolutional feature extractor used by Grad-CAM."""

        return self.backbone.features

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Return the final spatial layer suitable for Grad-CAM hooks."""

        return self.backbone.features[-1]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class logits for a batch of RGB tensors."""

        return self.backbone(inputs)

    def predict_proba(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return softmax class probabilities for a batch of RGB tensors."""

        return torch.softmax(self.forward(inputs), dim=1)

    def freeze_backbone(self) -> None:
        """Freeze convolutional features while leaving the classifier trainable."""

        for parameter in self.feature_extractor.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.classifier.parameters():
            parameter.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all model parameters for optional fine-tuning."""

        for parameter in self.parameters():
            parameter.requires_grad = True
