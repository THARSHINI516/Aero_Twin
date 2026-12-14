"""
Preprocessing utilities for AeroTwin dataset records.

Operations performed here:
  1. Drop entirely-NaN columns.
  2. Remove rows where ALL numeric columns are NaN.
  3. Fill isolated NaN values with column-wise linear interpolation, only
     when the fraction of missing values is below a configurable threshold.
     Values are NEVER invented for sparse columns.
  4. Optionally clip physical outliers based on user-supplied bounds.
  5. Cast all numeric columns to float64.

None of these steps change which variables exist in a record or add
synthetic physics values.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from app.data.datasets.record import DatasetRecord

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """Controls for the preprocessing pipeline."""

    interpolate_max_gap_fraction: float = 0.05
    """Interpolate NaNs only when the column is less than this fraction missing."""

    clip_bounds: Dict[str, Tuple[float, float]] = None  # type: ignore[assignment]
    """Optional column-name → (lower, upper) clip bounds, applied after interpolation."""

    def __post_init__(self) -> None:
        if self.clip_bounds is None:
            self.clip_bounds = {}


def preprocess_record(
    rec: DatasetRecord,
    config: Optional[PreprocessingConfig] = None,
) -> DatasetRecord:
    """Return a new DatasetRecord with preprocessed data.

    The original record is not mutated.

    Args:
        rec:    Source DatasetRecord.
        config: Preprocessing configuration; uses defaults if None.

    Returns:
        New DatasetRecord with cleaned DataFrame.
    """
    if config is None:
        config = PreprocessingConfig()

    df = rec.data.copy()

    if df.empty:
        return rec  # metadata-only record; nothing to do

    rows_initial = len(df)

    # ── 1. Drop entirely-NaN columns ─────────────────────────────────────────
    cols_before = set(df.columns)
    df = df.dropna(axis=1, how="all")
    dropped_cols = cols_before - set(df.columns)
    if dropped_cols:
        logger.info(
            "[%s] Dropped %d all-NaN column(s): %s",
            rec.file_key, len(dropped_cols), sorted(dropped_cols),
        )

    # ── 2. Drop rows where all numeric values are NaN ─────────────────────────
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric_cols:
        mask_all_nan = df[numeric_cols].isnull().all(axis=1)
        df = df[~mask_all_nan]

    # ── 3. Cast numeric columns to float64 ───────────────────────────────────
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # ── 4. Interpolate sparse NaNs (only if gap fraction is small) ────────────
    for col in numeric_cols:
        if col not in df.columns:
            continue
        frac_nan = df[col].isnull().mean()
        if 0.0 < frac_nan <= config.interpolate_max_gap_fraction:
            df[col] = df[col].interpolate(method="linear", limit_direction="both")
            logger.debug(
                "[%s] Interpolated %.1f%% missing values in '%s'.",
                rec.file_key, frac_nan * 100, col,
            )
        elif frac_nan > config.interpolate_max_gap_fraction:
            logger.debug(
                "[%s] Column '%s' is %.1f%% NaN — left as-is (above threshold).",
                rec.file_key, col, frac_nan * 100,
            )

    # ── 5. Optional outlier clipping ─────────────────────────────────────────
    for col, (lo, hi) in config.clip_bounds.items():
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            before = df[col].copy()
            df[col] = df[col].clip(lower=lo, upper=hi)
            n_clipped = int((before != df[col]).sum())
            if n_clipped:
                logger.info(
                    "[%s] Clipped %d value(s) in '%s' to [%g, %g].",
                    rec.file_key, n_clipped, col, lo, hi,
                )

    rows_final = len(df)
    extra_rows_dropped = rows_initial - rows_final

    # Build updated variables list from remaining numeric columns
    updated_vars = [c for c in rec.variables if c in df.columns]

    # Return a new DatasetRecord with the cleaned data
    import dataclasses
    new_rec = dataclasses.replace(
        rec,
        data=df,
        variables=updated_vars,
        rows_dropped=rec.rows_dropped + extra_rows_dropped,
    )
    return new_rec


def preprocess_records(
    records: list[DatasetRecord],
    config: Optional[PreprocessingConfig] = None,
) -> list[DatasetRecord]:
    """Preprocess a list of DatasetRecords."""
    return [preprocess_record(r, config) for r in records]
