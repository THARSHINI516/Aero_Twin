"""
Normalization utilities for AeroTwin datasets.

Provides three strategies:
  - MinMaxNormalizer  : scale each column to [0, 1]
  - ZScoreNormalizer  : zero-mean, unit-variance per column
  - ReferenceNormalizer : divide by user-supplied reference values
                          (e.g. P / P_ref, T / T_ref)

All normalizers:
  - Only transform numeric columns that are listed in the record's `variables`.
  - Store the fitted parameters so they can be applied to new data (inverse_transform).
  - Never modify columns not in `variables` (e.g. index or string columns).
  - Raise ValueError instead of silently skipping when a required column is missing.

Units metadata is preserved; a 'normalized' flag is added to extra_metadata.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.data.datasets.record import DatasetRecord

logger = logging.getLogger(__name__)


# ── MinMax ────────────────────────────────────────────────────────────────────

@dataclass
class MinMaxNormalizer:
    """Normalize selected columns to [0, 1] using (x - min) / (max - min)."""

    columns: List[str]
    """Columns to normalize. If empty, all numeric columns in the record are used."""

    _params: Dict[str, Tuple[float, float]] = field(default_factory=dict, init=False)
    """Fitted parameters: column → (min, max)."""

    def fit(self, df: pd.DataFrame) -> "MinMaxNormalizer":
        cols = self.columns if self.columns else [
            c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
        ]
        for col in cols:
            if col not in df.columns:
                raise ValueError(f"MinMaxNormalizer: column '{col}' not in DataFrame.")
            mn = float(df[col].min())
            mx = float(df[col].max())
            self._params[col] = (mn, mx)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, (mn, mx) in self._params.items():
            rng = mx - mn
            if rng == 0.0:
                logger.warning("MinMaxNormalizer: column '%s' has zero range; set to 0.", col)
                df[col] = 0.0
            else:
                df[col] = (df[col] - mn) / rng
        return df

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, (mn, mx) in self._params.items():
            df[col] = df[col] * (mx - mn) + mn
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ── Z-score ───────────────────────────────────────────────────────────────────

@dataclass
class ZScoreNormalizer:
    """Standardize columns to zero mean and unit standard deviation."""

    columns: List[str]

    _params: Dict[str, Tuple[float, float]] = field(default_factory=dict, init=False)
    """Fitted parameters: column → (mean, std)."""

    def fit(self, df: pd.DataFrame) -> "ZScoreNormalizer":
        cols = self.columns if self.columns else [
            c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
        ]
        for col in cols:
            if col not in df.columns:
                raise ValueError(f"ZScoreNormalizer: column '{col}' not in DataFrame.")
            mean = float(df[col].mean())
            std  = float(df[col].std(ddof=0))
            self._params[col] = (mean, std)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, (mean, std) in self._params.items():
            if std == 0.0:
                logger.warning("ZScoreNormalizer: column '%s' has zero std; set to 0.", col)
                df[col] = 0.0
            else:
                df[col] = (df[col] - mean) / std
        return df

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, (mean, std) in self._params.items():
            df[col] = df[col] * std + mean
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ── Reference-value normalizer ────────────────────────────────────────────────

@dataclass
class ReferenceNormalizer:
    """Divide columns by user-supplied reference values.

    Typical use: normalize pressure by P_ref, temperature by T_ref.
    Reference values come from the dataset conditions, not from the data itself.
    """

    reference_values: Dict[str, float]
    """Mapping of column name → reference value.  Must be provided by the caller."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, ref in self.reference_values.items():
            if col not in df.columns:
                raise ValueError(f"ReferenceNormalizer: column '{col}' not in DataFrame.")
            if ref == 0.0:
                raise ValueError(
                    f"ReferenceNormalizer: reference value for '{col}' is zero."
                )
            df[col] = df[col] / ref
        return df

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, ref in self.reference_values.items():
            df[col] = df[col] * ref
        return df


# ── Record-level helpers ──────────────────────────────────────────────────────

def normalize_record_minmax(
    rec: DatasetRecord,
    columns: Optional[List[str]] = None,
) -> Tuple[DatasetRecord, MinMaxNormalizer]:
    """Apply min-max normalization to a DatasetRecord.

    Returns:
        (normalized_record, fitted_normalizer)
    """
    import dataclasses
    cols = columns or rec.variables
    normalizer = MinMaxNormalizer(columns=cols)
    new_df = normalizer.fit_transform(rec.data)
    new_rec = dataclasses.replace(
        rec,
        data=new_df,
        extra_metadata={**rec.extra_metadata, "normalized": "minmax"},
    )
    return new_rec, normalizer


def normalize_record_zscore(
    rec: DatasetRecord,
    columns: Optional[List[str]] = None,
) -> Tuple[DatasetRecord, ZScoreNormalizer]:
    """Apply z-score normalization to a DatasetRecord."""
    import dataclasses
    cols = columns or rec.variables
    normalizer = ZScoreNormalizer(columns=cols)
    new_df = normalizer.fit_transform(rec.data)
    new_rec = dataclasses.replace(
        rec,
        data=new_df,
        extra_metadata={**rec.extra_metadata, "normalized": "zscore"},
    )
    return new_rec, normalizer
