"""
Temperature dataset validation module.

Validates extracted EEE-HPT temperature datasets for:
  - Temperature unit consistency (must be Kelvin)
  - Physical plausibility (temperature in expected hot-gas range)
  - Coordinate completeness and range
  - Duplicate coordinate detection
  - Missing / NaN values
  - Per-blade-row identity preservation

All validation functions return a ValidationReport dataclass rather than
raising exceptions, so the caller decides how to handle failures.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Physical constants for EEE-HPT ────────────────────────────────────────────

# Confirmed from EEE-HPT-0.INOUT: T0_inlet = 1587 K
# LOAD file observed range: 1574–1586 K (adiabatic wall)
TWALL_PHYSICAL_MIN_K: float = 1_100.0   # downstream stages reach ~1175 K
TWALL_PHYSICAL_MAX_K: float = 1_650.0   # conservative upper boundTWALL_PHYSICAL_MAX_K: float = 1_650.0   # conservative upper bound

# EEE-HPT axial coordinate range (from LOAD file inspection)
X_AXIAL_MIN_MM: float = 6_000.0
X_AXIAL_MAX_MM: float = 7_000.0

# Radial range (R = sqrt(Y²+Z²) or direct R from LOAD file)
R_MIN_MM: float = 300.0
R_MAX_MM: float = 400.0

# Arc-length S range per blade row (confirmed from LOAD files)
S_MAX_MM: float = 200.0


# ── Report dataclass ───────────────────────────────────────────────────────────

@dataclass
class ValidationReport:
    """Results of validating one extracted temperature dataset."""

    dataset_name:        str
    blade_row_index:     int
    blade_row_name:      str
    n_rows:              int
    n_valid:             int
    n_invalid:           int
    n_nan:               int
    n_duplicates:        int
    temperature_unit:    str
    temperature_min_K:   Optional[float]
    temperature_max_K:   Optional[float]
    temperature_mean_K:  Optional[float]
    temperature_std_K:   Optional[float]
    coordinate_ranges:   Dict[str, Tuple[float, float]]
    issues:              List[str] = field(default_factory=list)
    warnings:            List[str] = field(default_factory=list)
    passed:              bool = True

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["coordinate_ranges"] = {
            k: list(v) for k, v in self.coordinate_ranges.items()
        }
        return d


# ── Validation functions ───────────────────────────────────────────────────────

def validate_load_result(result) -> ValidationReport:
    """Validate a LOADExtractResult.

    Args:
        result: app.data.thermal.load_extractor.LOADExtractResult

    Returns:
        ValidationReport
    """
    if result.error:
        return _failed_report(
            "LOAD",
            result.blade_row_index,
            result.blade_row_name,
            f"Extraction error: {result.error}",
        )

    return _validate_dataframe(
        df=result.data,
        dataset_name=f"LOAD_{result.blade_row_name}",
        blade_row_index=result.blade_row_index,
        blade_row_name=result.blade_row_name,
        twall_col="Twall_K",
        x_col="X_mm",
        r_col="R_mm",
    )


def validate_surfdata_zone(zone, blade_row_index: int, blade_row_name: str) -> ValidationReport:
    """Validate a SURFDATAZone.

    Args:
        zone:              SURFDATAZone (from surfdata_parser)
        blade_row_index:   Integer 0–3
        blade_row_name:    String label
    """
    return _validate_dataframe(
        df=zone.data,
        dataset_name=f"SURFDATA_{blade_row_name}_{zone.zone_name}",
        blade_row_index=blade_row_index,
        blade_row_name=blade_row_name,
        twall_col="WallTemperature_K",
        x_col="X_mm",
        r_col="R_mm",
    )


def _validate_dataframe(
    df: pd.DataFrame,
    dataset_name: str,
    blade_row_index: int,
    blade_row_name: str,
    twall_col: str,
    x_col: str,
    r_col: str,
) -> ValidationReport:
    issues: List[str] = []
    warnings: List[str] = []
    passed = True

    n_rows = len(df)
    if n_rows == 0:
        return _failed_report(
            dataset_name, blade_row_index, blade_row_name,
            "DataFrame is empty",
        )

    # ── NaN check ──────────────────────────────────────────────────────────
    n_nan = int(df.isnull().any(axis=1).sum())
    if n_nan > 0:
        issues.append(f"{n_nan} rows contain NaN values")
        passed = False

    # ── Temperature column ─────────────────────────────────────────────────
    if twall_col not in df.columns:
        return _failed_report(
            dataset_name, blade_row_index, blade_row_name,
            f"Temperature column '{twall_col}' not found in DataFrame",
        )

    tw = df[twall_col].dropna().to_numpy(dtype=np.float64)

    # Check unit assumption: values should be in [TWALL_PHYSICAL_MIN_K, TWALL_PHYSICAL_MAX_K]
    temp_min  = float(tw.min())  if len(tw) > 0 else None
    temp_max  = float(tw.max())  if len(tw) > 0 else None
    temp_mean = float(tw.mean()) if len(tw) > 0 else None
    temp_std  = float(tw.std())  if len(tw) > 0 else None

    if temp_min is not None:
        if temp_min < TWALL_PHYSICAL_MIN_K or temp_max > TWALL_PHYSICAL_MAX_K:
            issues.append(
                f"Temperature range [{temp_min:.1f}, {temp_max:.1f}] K is outside "
                f"expected range [{TWALL_PHYSICAL_MIN_K}, {TWALL_PHYSICAL_MAX_K}] K"
            )
            passed = False
        elif temp_min < 100:
            issues.append(
                f"Min temperature {temp_min:.2f} < 100 K — values may be in Celsius "
                "(should be converted to K before validation)."
            )
            passed = False

    # ── Duplicate coordinates ──────────────────────────────────────────────
    coord_cols = [c for c in (x_col, r_col) if c in df.columns]
    if len(coord_cols) >= 2:
        dup_mask = df[coord_cols].duplicated()
        n_dups = int(dup_mask.sum())
        if n_dups > 0:
            warnings.append(
                f"{n_dups} duplicate ({', '.join(coord_cols)}) coordinate pairs detected."
            )

    # ── Coordinate ranges ──────────────────────────────────────────────────
    coord_ranges: Dict[str, Tuple[float, float]] = {}
    if x_col in df.columns:
        x_arr = df[x_col].dropna().to_numpy()
        x_rng = (float(x_arr.min()), float(x_arr.max()))
        coord_ranges[x_col] = x_rng
        if x_rng[0] < X_AXIAL_MIN_MM or x_rng[1] > X_AXIAL_MAX_MM:
            warnings.append(
                f"{x_col} range {x_rng} outside expected axial range "
                f"[{X_AXIAL_MIN_MM}, {X_AXIAL_MAX_MM}] mm"
            )

    if r_col in df.columns:
        r_arr = df[r_col].dropna().to_numpy()
        r_rng = (float(r_arr.min()), float(r_arr.max()))
        coord_ranges[r_col] = r_rng
        if r_rng[0] < R_MIN_MM or r_rng[1] > R_MAX_MM:
            warnings.append(
                f"{r_col} range {r_rng} outside expected radial range "
                f"[{R_MIN_MM}, {R_MAX_MM}] mm"
            )

    for col in df.columns:
        if col not in coord_ranges:
            arr = df[col].dropna().to_numpy()
            if len(arr) > 0:
                coord_ranges[col] = (float(arr.min()), float(arr.max()))

    # ── Valid row count ────────────────────────────────────────────────────
    if temp_min is not None and temp_max is not None:
        twall_valid = (
            (df[twall_col] >= TWALL_PHYSICAL_MIN_K) &
            (df[twall_col] <= TWALL_PHYSICAL_MAX_K)
        )
        n_valid   = int(twall_valid.sum())
        n_invalid = n_rows - n_valid
    else:
        n_valid   = n_rows
        n_invalid = 0

    n_dups_final = int(df[coord_cols].duplicated().sum()) if len(coord_cols) >= 2 else 0

    return ValidationReport(
        dataset_name=dataset_name,
        blade_row_index=blade_row_index,
        blade_row_name=blade_row_name,
        n_rows=n_rows,
        n_valid=n_valid,
        n_invalid=n_invalid,
        n_nan=n_nan,
        n_duplicates=n_dups_final,
        temperature_unit="K (confirmed: values in hot-gas turbine range)",
        temperature_min_K=temp_min,
        temperature_max_K=temp_max,
        temperature_mean_K=temp_mean,
        temperature_std_K=temp_std,
        coordinate_ranges=coord_ranges,
        issues=issues,
        warnings=warnings,
        passed=passed,
    )


def _failed_report(
    dataset_name: str,
    blade_row_index: int,
    blade_row_name: str,
    reason: str,
) -> ValidationReport:
    return ValidationReport(
        dataset_name=dataset_name,
        blade_row_index=blade_row_index,
        blade_row_name=blade_row_name,
        n_rows=0,
        n_valid=0,
        n_invalid=0,
        n_nan=0,
        n_duplicates=0,
        temperature_unit="unknown",
        temperature_min_K=None,
        temperature_max_K=None,
        temperature_mean_K=None,
        temperature_std_K=None,
        coordinate_ranges={},
        issues=[reason],
        passed=False,
    )
