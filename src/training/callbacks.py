"""Small framework-independent training callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class EarlyStopping:
    """Track validation loss and stop after a configurable patience window."""

    patience: int = 5
    min_delta: float = 0.0
    best_value: float | None = None
    bad_epochs: int = 0

    def __post_init__(self) -> None:
        """Validate callback settings before training begins."""

        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        if self.min_delta < 0:
            raise ValueError("min_delta cannot be negative")

    def update(self, value: float) -> bool:
        """Record a validation value and return whether training should stop."""

        if self.best_value is None or value < self.best_value - self.min_delta:
            self.best_value = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


class ModelCheckpoint:
    """Persist the best model state and its reproducibility metadata."""

    def __init__(self, path: str | Path, *, min_delta: float = 0.0) -> None:
        """Initialize a validation-loss checkpoint writer.

        Args:
            path: Destination `.pt` or `.pth` file.
            min_delta: Minimum validation-loss improvement to count as better.
        """

        if min_delta < 0:
            raise ValueError("min_delta cannot be negative")
        self.path = Path(path)
        self.min_delta = min_delta
        self.best_value: float | None = None

    def save_if_best(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        validation_loss: float,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Save a checkpoint when validation loss improves and return that decision."""

        if self.best_value is not None and validation_loss >= self.best_value - self.min_delta:
            return False
        self.best_value = validation_loss
        self.path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "validation_loss": validation_loss,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metadata": metadata or {},
            },
            self.path,
        )
        return True
