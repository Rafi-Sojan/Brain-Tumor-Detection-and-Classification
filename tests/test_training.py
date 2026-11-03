from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.train import TrainingConfig, fit_model


class _TinyClassifier(nn.Module):
    """Small deterministic classifier used to smoke-test the training loop."""

    def __init__(self) -> None:
        """Create a two-class linear classifier for synthetic tensors."""

        super().__init__()
        self.layer = nn.Linear(4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return logits for a batch of four-feature synthetic examples."""

        return self.layer(inputs)


def test_fit_model_writes_a_checkpoint_for_synthetic_data(tmp_path):
    """Verify training produces history and a best-checkpoint artifact."""

    inputs = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]]
    )
    labels = torch.tensor([0, 1, 1, 0])
    dataset = TensorDataset(inputs, labels)

    def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Convert TensorDataset rows to the project training-batch contract."""

        features, targets = zip(*batch)
        return {"image": torch.stack(features), "label": torch.stack(targets)}

    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate)
    model = _TinyClassifier()
    history = fit_model(
        model,
        loader,
        loader,
        config=TrainingConfig(epochs=2, batch_size=2, device="cpu", patience=2),
        checkpoint_path=tmp_path / "best.pt",
    )

    assert history
    assert (tmp_path / "best.pt").is_file()
