"""
Data validation for AeroTwin dataset records.

Runs a suite of checks on a DatasetRecord and returns a ValidationReport
that lists every issue found.  Rules are dataset-aware: a column that must
exist in LS94 heat-transfer data may be absent in EEE-HPT geometry data.
Nothing is silently corrected here — only reported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from app.data.datasets.record import DatasetRecord

logger = logging.getLogger(__name__)


# ── Validation result objects ─────────────────────────────────────────────────

@dataclass
class ValidationIssue:
    severity: str        # "error" | "warning" | "info"
    code: str            # short machine-readable code
    message: str


@dataclass
class ValidationReport:
    record_key: str
    dataset_id: str
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when no error-level issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    @property
    def errors(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def summary(self) -> str:
        err = len(self.errors)
        warn = len(self.warnings)
        status = "VALID" if self.is_valid else "INVALID"
        return f"[{status}] {self.record_key} — {err} error(s), {warn} warning(s)"


# ── Individual checks ─────────────────────────────────────────────────────────

def _check_not_empty(rec: DatasetRecord) -> Optional[ValidationIssue]:
    if rec.data.empty:
        # Metadata-only records (EEE_Files, szplt) are expected to be empty
        if rec.extra_metadata.get("decodable") is False:
            return None
        return ValidationIssue(
            severity="error",
            code="EMPTY_DATAFRAME",
            message="DataFrame has no rows.",
        )
    return None


def _check_min_rows(rec: DatasetRecord, min_rows: int = 3) -> Optional[ValidationIssue]:
    if rec.data.empty:
        return None
    if len(rec.data) < min_rows:
        return ValidationIssue(
            severity="warning",
            code="FEW_ROWS",
            message=f"Only {len(rec.data)} rows (expected ≥ {min_rows}).",
        )
    return None


def _check_no_all_nan_columns(rec: DatasetRecord) -> List[ValidationIssue]:
    issues = []
    for col in rec.data.columns:
        if pd.api.types.is_numeric_dtype(rec.data[col]):
            if rec.data[col].isnull().all():
                issues.append(ValidationIssue(
                    severity="error",
                    code="ALL_NAN_COLUMN",
                    message=f"Column '{col}' is entirely NaN.",
                ))
    return issues


def _check_nan_fraction(
    rec: DatasetRecord, threshold: float = 0.5
) -> List[ValidationIssue]:
    issues = []
    for col in rec.data.columns:
        if pd.api.types.is_numeric_dtype(rec.data[col]):
            frac = rec.data[col].isnull().mean()
            if frac > threshold:
                issues.append(ValidationIssue(
                    severity="warning",
                    code="HIGH_NAN_FRACTION",
                    message=f"Column '{col}' is {frac:.0%} NaN (threshold={threshold:.0%}).",
                ))
    return issues


def _check_physical_ranges(rec: DatasetRecord) -> List[ValidationIssue]:
    """Flag values that are physically implausible for known columns."""
    issues = []
    df = rec.data

    _RANGE_RULES: dict[str, tuple[float, float, str]] = {
        # (column_name_substring_lower, min, max, unit_hint)
        "t01": (200.0, 2200.0, "K"),
        "tw_in": (200.0, 2200.0, "K"),
        "h_wm2k": (0.0, 1e6,   "W/m^2/K"),
        "p2": (1e3, 2e6, "Pa"),
        "p02": (1e3, 2e6, "Pa"),
        "yaw": (-90.0, 90.0, "deg"),
        "s_mm": (-1.0, 500.0, "mm"),
        "x_mm": (-500.0, 1e5, "mm"),
    }

    for col in df.columns:
        col_lower = col.lower()
        for key, (lo, hi, unit) in _RANGE_RULES.items():
            if key in col_lower and pd.api.types.is_numeric_dtype(df[col]):
                vals = df[col].dropna()
                out_of_range = ((vals < lo) | (vals > hi)).sum()
                if out_of_range > 0:
                    issues.append(ValidationIssue(
                        severity="warning",
                        code="OUT_OF_RANGE",
                        message=(
                            f"Column '{col}': {out_of_range} value(s) outside "
                            f"expected [{lo}, {hi}] {unit}."
                        ),
                    ))
    return issues


def _check_duplicate_rows(rec: DatasetRecord) -> Optional[ValidationIssue]:
    if rec.data.empty:
        return None
    n_dupes = int(rec.data.duplicated().sum())
    if n_dupes > 0:
        return ValidationIssue(
            severity="warning",
            code="DUPLICATE_ROWS",
            message=f"{n_dupes} duplicate row(s) found.",
        )
    return None


def _check_monotone_coordinate(rec: DatasetRecord) -> Optional[ValidationIssue]:
    """Warn if the primary coordinate column is not monotonic."""
    coord_col: Optional[str] = None
    for candidate in ["X_mm", "S_mm_ss", "s_mm", "x"]:
        if candidate in rec.data.columns:
            coord_col = candidate
            break
    if coord_col is None:
        return None
    vals = rec.data[coord_col].dropna().values
    if len(vals) < 2:
        return None
    if not (np.all(np.diff(vals) >= 0) or np.all(np.diff(vals) <= 0)):
        return ValidationIssue(
            severity="info",
            code="NON_MONOTONE_COORDINATE",
            message=f"Coordinate column '{coord_col}' is not monotonically ordered.",
        )
    return None


# ── Top-level validator ───────────────────────────────────────────────────────

def validate_record(rec: DatasetRecord) -> ValidationReport:
    """Run all validation checks on a single DatasetRecord."""
    report = ValidationReport(record_key=rec.file_key, dataset_id=rec.dataset_id)

    for issue in filter(None, [
        _check_not_empty(rec),
        _check_min_rows(rec),
        _check_duplicate_rows(rec),
        _check_monotone_coordinate(rec),
    ]):
        report.issues.append(issue)

    for issue in _check_no_all_nan_columns(rec):
        report.issues.append(issue)
    for issue in _check_nan_fraction(rec):
        report.issues.append(issue)
    for issue in _check_physical_ranges(rec):
        report.issues.append(issue)

    logger.debug("Validated '%s': %s", rec.file_key, report.summary())
    return report


def validate_records(records: List[DatasetRecord]) -> List[ValidationReport]:
    """Validate a list of DatasetRecords and return all reports."""
    return [validate_record(r) for r in records]
