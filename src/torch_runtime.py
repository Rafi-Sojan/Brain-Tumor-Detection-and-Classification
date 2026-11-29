"""Small PyTorch helpers shared by inference and offline training code."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto``, CPU, or CUDA to an available PyTorch device."""

    normalized = requested.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    return torch.device(normalized)


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load model weights and return the checkpoint metadata."""

    payload = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" not in payload:
        raise ValueError("Checkpoint does not contain model_state_dict")
    model.load_state_dict(payload["model_state_dict"])
    return payload
