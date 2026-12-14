"""
Data preprocessing utilities.

Handles normalisation, train/validation splitting, and collocation-point
generation used by PINN training pipelines.

No implementation yet — this module is a structural placeholder.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split  # type: ignore

logger = logging.getLogger(__name__)


def normalise(array: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-max normalise an array to [0, 1].

    Returns:
        (normalised_array, min_values, max_values)
    """
    mn = array.min(axis=0)
    mx = array.max(axis=0)
    rng = mx - mn
    rng[rng == 0] = 1.0   # avoid division by zero for constant features
    return (array - mn) / rng, mn, mx


def split_dataset(
    df: pd.DataFrame,
    target_columns: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split a DataFrame into train/test feature and target arrays.

    Args:
        df: Source DataFrame.
        target_columns: Column names to use as targets (labels).
        test_size: Fraction of rows to hold out for testing.
        random_state: Seed for reproducibility.

    Returns:
        (X_train, X_test, y_train, y_test) as NumPy arrays.
    """
    feature_cols = [c for c in df.columns if c not in target_columns]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[target_columns].to_numpy(dtype=np.float64)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
