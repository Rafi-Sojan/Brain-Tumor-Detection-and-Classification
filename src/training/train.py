"""PyTorch training utilities and CLI for the EfficientNet-B0 baseline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.data.loader import FigshareMatDataset
from src.data.preprocessing import PreprocessingConfig, preprocessing_contract
from src.models.efficientnet import EfficientNetB0Classifier
from src.training.callbacks import EarlyStopping, ModelCheckpoint
from src.utils.reproducibility import seed_everything


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for reproducible head-training and optional fine-tuning."""

    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 5
    min_delta: float = 0.0
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    freeze_backbone: bool = True

    def __post_init__(self) -> None:
        """Validate training values before constructing loaders or optimizers."""

        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve `auto`, CPU, or CUDA to an available PyTorch device."""

    normalized = requested.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    return torch.device(normalized)


def build_dataloaders(
    *,
    data_dir: str | Path,
    splits_dir: str | Path,
    class_to_index: dict[str, int],
    preprocessing_config: PreprocessingConfig | None = None,
    batch_size: int = 16,
    num_workers: int = 0,
) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]]]:
    """Create train and validation DataLoaders from saved split manifests."""

    split_root = Path(splits_dir)
    train_manifest = pd.read_csv(split_root / "train.csv")
    validation_manifest = pd.read_csv(split_root / "validation.csv")
    train_dataset = FigshareMatDataset(
        train_manifest,
        data_dir,
        class_to_index,
        preprocessing_config=preprocessing_config,
        train=True,
    )
    validation_dataset = FigshareMatDataset(
        validation_manifest,
        data_dir,
        class_to_index,
        preprocessing_config=preprocessing_config,
        train=False,
    )
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    return DataLoader(train_dataset, shuffle=True, **common), DataLoader(
        validation_dataset,
        shuffle=False,
        **common,
    )


def _move_batch(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Move image and label tensors from a collated dataset batch to a device."""

    return batch["image"].to(device), batch["label"].to(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Run one supervised training epoch and return loss and accuracy."""

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for batch in loader:
        images, labels = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.detach()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum())
        total_examples += batch_size
    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a model and return aggregate metrics plus predictions and labels."""

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    labels_all: list[int] = []
    predictions_all: list[int] = []
    probabilities_all: list[list[float]] = []
    for batch in loader:
        images, labels = _move_batch(batch, device)
        logits = model(images)
        loss = criterion(logits, labels)
        probabilities = torch.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1)
        batch_size = labels.size(0)
        total_loss += float(loss) * batch_size
        total_correct += int((predictions == labels).sum())
        total_examples += batch_size
        labels_all.extend(labels.cpu().tolist())
        predictions_all.extend(predictions.cpu().tolist())
        probabilities_all.extend(probabilities.cpu().tolist())
    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
        "labels": labels_all,
        "predictions": predictions_all,
        "probabilities": probabilities_all,
    }


def fit_model(
    model: nn.Module,
    train_loader: DataLoader[dict[str, Any]],
    validation_loader: DataLoader[dict[str, Any]],
    *,
    config: TrainingConfig | None = None,
    checkpoint_path: str | Path = "models/best.pt",
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, float]]:
    """Train a model with validation checkpoints and early stopping.

    This function performs real training only when explicitly called by a
    user or a training command. It does not download data or model weights.
    """

    config = config or TrainingConfig()
    seed_everything(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)
    if config.freeze_backbone and hasattr(model, "freeze_backbone"):
        model.freeze_backbone()
    optimizer = Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    checkpoint = ModelCheckpoint(checkpoint_path, min_delta=config.min_delta)
    early_stopping = EarlyStopping(config.patience, config.min_delta)
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        validation_metrics = evaluate_loader(model, validation_loader, criterion, device)
        row = {
            "epoch": float(epoch),
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
        }
        history.append(row)
        checkpoint.save_if_best(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            validation_loss=validation_metrics["loss"],
            metadata={"config": asdict(config), **(metadata or {})},
        )
        if early_stopping.update(validation_metrics["loss"]):
            break
    return history


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load model weights and return checkpoint metadata for evaluation."""

    payload = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" not in payload:
        raise ValueError("Checkpoint does not contain model_state_dict")
    model.load_state_dict(payload["model_state_dict"])
    return payload


def save_training_history(history: list[dict[str, float]], output_dir: str | Path) -> None:
    """Save training history as JSON and a loss/accuracy plot."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(epochs, [row["validation_accuracy"] for row in history], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path / "training_curves.png", dpi=150)
    plt.close(figure)


def _parse_cli() -> argparse.Namespace:
    """Parse arguments for the explicit command-line training entry point."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--class-map", type=Path, default=Path("configs/classes.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Request ImageNet weights; may download them if not cached.",
    )
    return parser.parse_args()


def main() -> None:
    """Build loaders and run explicitly requested EfficientNet training."""

    args = _parse_cli()
    class_to_index = json.loads(args.class_map.read_text(encoding="utf-8"))
    preprocessing_config = PreprocessingConfig()
    train_loader, validation_loader = build_dataloaders(
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        class_to_index=class_to_index,
        preprocessing_config=preprocessing_config,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = EfficientNetB0Classifier(
        num_classes=len(class_to_index),
        pretrained=args.pretrained,
    )
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
    )
    history = fit_model(
        model,
        train_loader,
        validation_loader,
        config=config,
        checkpoint_path=args.checkpoint,
        metadata={
            "class_to_index": class_to_index,
            "model": {
                "name": "efficientnet_b0",
                "num_classes": len(class_to_index),
                "hidden_dim": 256,
                "dropout": 0.5,
            },
            "preprocessing": preprocessing_contract(preprocessing_config),
        },
    )
    save_training_history(history, Path("results") / "training")
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
