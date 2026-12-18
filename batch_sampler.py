"""
Batch sampler for PINN training.

PINNs commonly use full-batch training (all data at once) because:
  - Datasets are small relative to image datasets.
  - Full-batch gradients are smoother, aiding convergence.
  - PDE residuals at collocation points are independent of the data points.

Mini-batch is supported when batch_size is set in TrainingConfig, but
the caller must ensure that:
  - Coordinate tensors for PDE collocation are NOT drawn from the same
    mini-batch as data points (they should be a fixed set or resampled
    independently).
  - requires_grad=True is set on coordinate tensors before every forward
    pass when PDE loss is active.
"""

from __future__ import annotations

import logging
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class TensorBatchSampler:
    """Yields batches of parallel PyTorch tensors.

    If batch_size is None or ≥ n, yields a single full-batch per epoch.
    Otherwise yields sequential mini-batches (last batch may be smaller).

    All tensors are moved to the specified device on each yield.
    """

    def __init__(
        self,
        tensors: List[torch.Tensor],
        batch_size: Optional[int],
        shuffle: bool = True,
        seed: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        if not tensors:
            raise ValueError("tensors list must not be empty.")
        n = tensors[0].shape[0]
        for i, t in enumerate(tensors[1:], 1):
            if t.shape[0] != n:
                raise ValueError(
                    f"Tensor {i} has {t.shape[0]} rows but tensor 0 has {n}."
                )
        self.tensors   = tensors
        self.n         = n
        self.batch_size = batch_size if (batch_size and batch_size < n) else n
        self.shuffle   = shuffle
        self.device    = device
        self._rng      = np.random.default_rng(seed)
        logger.debug(
            "TensorBatchSampler: n=%d, batch_size=%d, shuffle=%s, device=%s",
            n, self.batch_size, shuffle, device,
        )

    def __iter__(self) -> Iterator[List[torch.Tensor]]:
        idx = np.arange(self.n)
        if self.shuffle:
            idx = self._rng.permutation(idx)
        for start in range(0, self.n, self.batch_size):
            batch_idx = idx[start: start + self.batch_size]
            yield [t[batch_idx].to(self.device) for t in self.tensors]

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return (self.n + self.batch_size - 1) // self.batch_size


def arrays_to_tensors(
    arrays: List[np.ndarray],
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
) -> List[torch.Tensor]:
    """Convert a list of NumPy arrays to PyTorch tensors.

    Each array is reshaped to (N, 1) if it is 1-D.

    Args:
        arrays: List of (N,) or (N, D) NumPy arrays.
        dtype:  Target dtype (float32 by default).
        device: Target device.

    Returns:
        List of (N, D) tensors on the specified device.
    """
    result = []
    for arr in arrays:
        t = torch.tensor(arr, dtype=dtype)
        if t.ndim == 1:
            t = t.unsqueeze(1)
        result.append(t.to(device))
    return result
