"""Helper methods."""

__all__ = ["as_numpy"]

from typing import Any

import numpy as np
import torch


def as_numpy(value: Any) -> np.ndarray:
    """Convert torch/numpy-like values to a NumPy array."""

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)
