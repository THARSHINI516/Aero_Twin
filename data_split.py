"""
Reproducible dataset splitting for PINN training.

Design decisions
----------------
1. Splits are performed on row indices, not on mixed data, to prevent
   data leakage.

2. The test split is extracted first (before validation), so the test
   set is never touched during training or hyperparameter selection.

3. Spatial/physical grouping:
   - EEE-HPT: blade-row identity is preserved (never mix rows from
     different blade rows into one split).
   - IR_data: neighbouring points (spatially close x/D, y/D values)
     are grouped before splitting to prevent adjacent measurements
     leaking between train and validation.
   - LS94: each test-case file is kept intact (no splitting within a
     single test run across train/val).

4. For small datasets (fewer than 20 points), only a train set is
   returned (val and test are empty).

5. Split metadata (sizes, seed, strategy) is recorded in SplitResult.

No dataset from one physical configuration is ever merged with another
(LS94 ↔ EEE-HPT is geometrically incompatible — gap analysis confirmed).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_MIN_ROWS_FOR_SPLIT = 20   # below this, return everything as train


@dataclass
class SplitResult:
    """Indices for train / validation / test partitions."""

    train_idx:   np.ndarray
    val_idx:     np.ndarray
    test_idx:    np.ndarray
    n_total:     int
    val_fraction:  float
    test_fraction: float
    seed:        Optional[int]
    strategy:    str
    dataset_id:  str

    @property
    def n_train(self) -> int:
        return len(self.train_idx)

    @property
    def n_val(self) -> int:
        return len(self.val_idx)

    @property
    def n_test(self) -> int:
        return len(self.test_idx)

    def summary(self) -> str:
        return (
            f"SplitResult [{self.dataset_id}|{self.strategy}]: "
            f"total={self.n_total} → "
            f"train={self.n_train} ({self.n_train/self.n_total:.0%}), "
            f"val={self.n_val} ({self.n_val/self.n_total:.0%}), "
            f"test={self.n_test} ({self.n_test/self.n_total:.0%}) "
            f"| seed={self.seed}"
        )

    def to_dict(self) -> dict:
        return {
            "n_total":       self.n_total,
            "n_train":       self.n_train,
            "n_val":         self.n_val,
            "n_test":        self.n_test,
            "val_fraction":  self.val_fraction,
            "test_fraction": self.test_fraction,
            "seed":          self.seed,
            "strategy":      self.strategy,
            "dataset_id":    self.dataset_id,
        }


def random_split(
    n: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.10,
    seed: Optional[int] = 42,
    dataset_id: str = "unknown",
) -> SplitResult:
    """Random index split with no spatial awareness.

    Args:
        n:             Total number of data points.
        val_fraction:  Fraction for validation.
        test_fraction: Fraction for test.
        seed:          RNG seed for reproducibility.
        dataset_id:    Label for logging/metadata.

    Returns:
        SplitResult with disjoint train/val/test index arrays.
    """
    if n < _MIN_ROWS_FOR_SPLIT:
        logger.warning(
            "random_split: n=%d < %d; returning all points as training data.",
            n, _MIN_ROWS_FOR_SPLIT,
        )
        return SplitResult(
            train_idx=np.arange(n), val_idx=np.array([], dtype=int),
            test_idx=np.array([], dtype=int),
            n_total=n, val_fraction=val_fraction, test_fraction=test_fraction,
            seed=seed, strategy="random_small", dataset_id=dataset_id,
        )

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    n_test = max(1, int(round(n * test_fraction)))
    n_val  = max(1, int(round(n * val_fraction)))
    n_train = n - n_val - n_test

    if n_train < 2:
        logger.warning(
            "random_split: after reserving val+test, only %d training points remain. "
            "Reducing val and test to 1 point each.",
            n_train,
        )
        n_val, n_test, n_train = 1, 1, n - 2

    test_idx  = np.sort(idx[:n_test])
    val_idx   = np.sort(idx[n_test: n_test + n_val])
    train_idx = np.sort(idx[n_test + n_val:])

    result = SplitResult(
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        n_total=n, val_fraction=val_fraction, test_fraction=test_fraction,
        seed=seed, strategy="random", dataset_id=dataset_id,
    )
    logger.info(result.summary())
    return result


def spatial_grid_split(
    n: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.10,
    seed: Optional[int] = 42,
    dataset_id: str = "unknown",
    n_grid_blocks: int = 10,
) -> SplitResult:
    """Block-based split for spatially structured grids (EEE-HPT MIXEDAVG).

    Divides the index space into `n_grid_blocks` contiguous blocks and
    assigns whole blocks to train / val / test.  This prevents adjacent
    measurements from appearing in both train and val.

    Args:
        n:               Total number of data points.
        val_fraction:    Fraction for validation.
        test_fraction:   Fraction for test.
        seed:            RNG seed.
        dataset_id:      Label for metadata.
        n_grid_blocks:   Number of blocks to divide the data into.

    Returns:
        SplitResult with block-aligned index arrays.
    """
    if n < _MIN_ROWS_FOR_SPLIT:
        return random_split(n, val_fraction, test_fraction, seed, dataset_id)

    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(n), n_grid_blocks)
    block_order = rng.permutation(len(blocks))

    n_test_blocks = max(1, int(round(len(blocks) * test_fraction)))
    n_val_blocks  = max(1, int(round(len(blocks) * val_fraction)))
    n_train_blocks = len(blocks) - n_test_blocks - n_val_blocks
    if n_train_blocks < 1:
        n_val_blocks, n_test_blocks = 1, 1
        n_train_blocks = len(blocks) - 2

    test_idx  = np.sort(np.concatenate([blocks[i] for i in block_order[:n_test_blocks]]))
    val_idx   = np.sort(np.concatenate([blocks[i] for i in block_order[n_test_blocks: n_test_blocks + n_val_blocks]]))
    train_idx = np.sort(np.concatenate([blocks[i] for i in block_order[n_test_blocks + n_val_blocks:]]))

    result = SplitResult(
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        n_total=n, val_fraction=val_fraction, test_fraction=test_fraction,
        seed=seed, strategy="spatial_grid", dataset_id=dataset_id,
    )
    logger.info(result.summary())
    return result


def split_arrays(
    arrays: List[np.ndarray],
    split: SplitResult,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Apply a SplitResult to a list of parallel NumPy arrays.

    Args:
        arrays: List of (N, ...) arrays with identical first dimension.
        split:  SplitResult with index arrays.

    Returns:
        (train_arrays, val_arrays, test_arrays)

    Raises:
        ValueError: If any array has a different first dimension than split.n_total.
    """
    for i, arr in enumerate(arrays):
        if len(arr) != split.n_total:
            raise ValueError(
                f"Array {i} has {len(arr)} rows but split expects {split.n_total}."
            )
    train = [a[split.train_idx] for a in arrays]
    val   = [a[split.val_idx]   for a in arrays]
    test  = [a[split.test_idx]  for a in arrays]
    return train, val, test


def choose_split_strategy(dataset_id: str, n: int) -> str:
    """Return the recommended split strategy name for a given dataset."""
    if dataset_id == "eee_hpt":
        return "spatial_grid"
    elif dataset_id == "ir_data":
        return "ir_spatial_block"
    elif dataset_id == "ls94":
        return "ls94_per_case"
    return "random"


def ir_spatial_block_split(
    x_D: np.ndarray,
    y_D: np.ndarray,
    val_fraction: float = 0.15,
    test_fraction: float = 0.10,
    seed: Optional[int] = 42,
    n_x_blocks: int = 8,
    n_y_blocks: int = 4,
) -> SplitResult:
    """Spatial block split for IR_data film-cooling measurements.

    Divides the (x/D, y/D) domain into a regular grid of blocks and assigns
    whole blocks to train/val/test to prevent spatially adjacent points
    from appearing in both train and validation sets.

    Physical rationale:
      IR_data has 307,200 measurement points on a regular FETriangle mesh.
      Random splitting would put spatially adjacent measurements in both
      train and val, causing leakage through the smooth η field.
      Block splitting ensures spatial independence.

    Args:
        x_D:          (N,) streamwise coordinate array.
        y_D:          (N,) spanwise coordinate array.
        val_fraction: Fraction for validation.
        test_fraction: Fraction for test.
        seed:         RNG seed.
        n_x_blocks:   Number of blocks in the x/D direction.
        n_y_blocks:   Number of blocks in the y/D direction.

    Returns:
        SplitResult with spatially independent train/val/test index arrays.
    """
    n = len(x_D)
    if n < _MIN_ROWS_FOR_SPLIT:
        return random_split(n, val_fraction, test_fraction, seed, "ir_data")

    rng = np.random.default_rng(seed)

    # Compute block membership for each point
    x_min, x_max = x_D.min(), x_D.max()
    y_min, y_max = y_D.min(), y_D.max()
    dx = (x_max - x_min) / n_x_blocks + 1e-10
    dy = (y_max - y_min) / n_y_blocks + 1e-10

    bx = np.floor((x_D - x_min) / dx).astype(int).clip(0, n_x_blocks - 1)
    by = np.floor((y_D - y_min) / dy).astype(int).clip(0, n_y_blocks - 1)
    block_id = bx * n_y_blocks + by   # (N,) unique block index

    unique_blocks = np.unique(block_id)
    block_order   = rng.permutation(len(unique_blocks))

    n_test_blocks = max(1, int(round(len(unique_blocks) * test_fraction)))
    n_val_blocks  = max(1, int(round(len(unique_blocks) * val_fraction)))
    n_train_blocks = len(unique_blocks) - n_test_blocks - n_val_blocks
    if n_train_blocks < 1:
        n_val_blocks, n_test_blocks = 1, 1
        n_train_blocks = len(unique_blocks) - 2

    test_blocks  = set(unique_blocks[block_order[:n_test_blocks]].tolist())
    val_blocks   = set(unique_blocks[block_order[n_test_blocks:n_test_blocks + n_val_blocks]].tolist())

    test_idx  = np.where(np.isin(block_id, list(test_blocks)))[0]
    val_idx   = np.where(np.isin(block_id, list(val_blocks)))[0]
    train_idx = np.where(~np.isin(block_id, list(test_blocks | val_blocks)))[0]

    result = SplitResult(
        train_idx=np.sort(train_idx),
        val_idx=np.sort(val_idx),
        test_idx=np.sort(test_idx),
        n_total=n,
        val_fraction=val_fraction, test_fraction=test_fraction,
        seed=seed, strategy="ir_spatial_block", dataset_id="ir_data",
    )
    logger.info(result.summary())
    return result


def ls94_per_case_split(
    n_cases: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.10,
    seed: Optional[int] = 42,
) -> SplitResult:
    """Case-level split for LS94: assign whole test-cases to train/val/test.

    Physical rationale:
      Each LS94 test case is an independent experiment (different Reynolds
      number, Mach number, coolant conditions).  Splitting within a test
      case would put measurements from the same experimental run in both
      train and val, causing leakage through the smooth T_wall(S) profile.

    Args:
        n_cases:      Total number of LS94 heat-transfer test cases (up to 94).
        val_fraction: Fraction of cases for validation.
        test_fraction: Fraction of cases for test.
        seed:         RNG seed.

    Returns:
        SplitResult at the case level (indices are case indices, not row indices).
        Call split_arrays() with per-case arrays stacked by the caller.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_cases)

    n_test  = max(1, int(round(n_cases * test_fraction)))
    n_val   = max(1, int(round(n_cases * val_fraction)))
    n_train = n_cases - n_test - n_val
    if n_train < 2:
        n_val, n_test, n_train = 1, 1, n_cases - 2

    result = SplitResult(
        train_idx=np.sort(idx[n_test + n_val:]),
        val_idx=np.sort(idx[n_test: n_test + n_val]),
        test_idx=np.sort(idx[:n_test]),
        n_total=n_cases,
        val_fraction=val_fraction, test_fraction=test_fraction,
        seed=seed, strategy="ls94_per_case", dataset_id="ls94",
    )
    logger.info(result.summary())
    return result


def choose_split_strategy(dataset_id: str, n: int) -> str:
    """Return the recommended split strategy name for a given dataset."""
    if dataset_id == "eee_hpt":
        return "spatial_grid"
    elif dataset_id == "ir_data":
        return "ir_spatial_block"
    elif dataset_id == "ls94":
        return "ls94_per_case"
    return "random"
