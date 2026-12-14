"""
Data loading utilities.

Responsible for reading raw aerodynamic datasets (CSV, NumPy arrays, HDF5)
from disk or external sources and converting them into NumPy arrays or
Pandas DataFrames ready for PINN training or evaluation.

No implementation yet — this module is a structural placeholder.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Load a CSV file into a Pandas DataFrame.

    Args:
        path: Path to the CSV file.
        **kwargs: Additional arguments forwarded to `pd.read_csv`.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    logger.info("Loading CSV dataset from %s", p)
    return pd.read_csv(p, **kwargs)


def load_numpy(path: str | Path) -> np.ndarray:
    """Load a .npy or .npz file.

    Args:
        path: Path to the NumPy file.

    Returns:
        Loaded array (or NpzFile for .npz).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"NumPy file not found: {p}")
    logger.info("Loading NumPy array from %s", p)
    return np.load(p, allow_pickle=False)
