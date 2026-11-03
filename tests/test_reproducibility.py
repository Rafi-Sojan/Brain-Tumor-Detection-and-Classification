from __future__ import annotations

import random

import numpy as np
import torch

from src.utils.reproducibility import seed_everything


def test_seed_everything_repeats_python_numpy_and_torch_values():
    """Verify the reproducibility helper resets Python, NumPy, and PyTorch RNGs."""

    seed_everything(123)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    seed_everything(123)
    second = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    assert first == second
