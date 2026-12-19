"""
NASA EEE-HPT LOAD file extractor.

Parses the NASA LEO solver .LOAD files from the EEE-HPT-2_Stage dataset.
These are ASCII files with a fixed 15-column format confirmed by direct inspection.

Confirmed column order (from file header line):
    X  R*THETA  R  S  PS  PS/PT  Cp  M-Isen  Twall  Tadb  Cf  Stn  Htc  Yplus  Kplane

Confirmed units (from file header metadata):
    X, R*THETA, R, S : mm
    PS               : kN/m²
    Twall, Tadb      : K  (range observed: 1574–1586 K)
    Htc              : W/(m²·K)   [derived from Stanton × ρ × U × Cp]
    Cf, Stn          : dimensionless
    M-Isen           : dimensionless
    Kplane           : integer index (blade row plane)

Blade row ↔ file mapping (confirmed from LEO solver numbering):
    EEE-HPT-0.LOAD → Stator 1  (Kplane values: 13, 17, 21, 25, 29)
    EEE-HPT-1.LOAD → Rotor 1
    EEE-HPT-2.LOAD → Stator 2
    EEE-HPT-3.LOAD → Rotor 2

Scientific note:
    Twall = Tadb on every row (adiabatic wall condition — no active cooling modelled).
    PDE loss for a heat-transfer PINN would use Twall as the boundary condition target.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Confirmed column metadata ─────────────────────────────────────────────────

COLUMN_NAMES: List[str] = [
    "X_mm", "RT_mm", "R_mm", "S_mm",
    "PS_kNm2", "PS_PT", "Cp", "M_isen",
    "Twall_K", "Tadb_K",
    "Cf", "Stn", "Htc_Wm2K", "Yplus", "Kplane",
]

COLUMN_UNITS: Dict[str, str] = {
    "X_mm":      "mm",
    "RT_mm":     "mm",
    "R_mm":      "mm",
    "S_mm":      "mm",
    "PS_kNm2":   "kN/m²",
    "PS_PT":     "dimensionless",
    "Cp":        "dimensionless",
    "M_isen":    "dimensionless",
    "Twall_K":   "K",
    "Tadb_K":    "K",
    "Cf":        "dimensionless",
    "Stn":       "dimensionless",
    "Htc_Wm2K":  "W/(m²·K)",
    "Yplus":     "dimensionless",
    "Kplane":    "integer index",
}

# Physical validity bounds — anything outside these is flagged
TWALL_MIN_K: float = 1_100.0   # downstream stages reach ~1175 K
TWALL_MAX_K: float = 1_650.0   # conservative upper bound

BLADE_ROW_MAP: Dict[int, str] = {
    0: "Stator_1",
    1: "Rotor_1",
    2: "Stator_2",
    3: "Rotor_2",
}


# ── Result dataclass ───────────────────────────────────────────────────────────

@dataclass
class LOADExtractResult:
    """Results from extracting one .LOAD file."""

    blade_row_index: int
    blade_row_name:  str
    source_file:     Path
    n_rows_total:    int
    n_rows_valid:    int
    n_rows_invalid:  int
    data:            pd.DataFrame          # all validated rows
    kplane_values:   List[int]             # unique Kplane integers present
    twall_stats:     Dict[str, float]      # min, max, mean, std
    coordinate_ranges: Dict[str, Tuple[float, float]]
    warnings:        List[str] = field(default_factory=list)
    error:           Optional[str] = None


# ── Core parser ────────────────────────────────────────────────────────────────

def parse_load_file(path: Path) -> LOADExtractResult:
    """Parse a single .LOAD file and return a validated LOADExtractResult.

    Args:
        path: Absolute path to the .LOAD file.

    Returns:
        LOADExtractResult with parsed data and quality metrics.
    """
    if not path.exists():
        return _error_result(path, f"File not found: {path}")

    # Determine blade row from filename: EEE-HPT-N.LOAD → N
    match = re.search(r"HPT-(\d+)\.LOAD", path.name, re.IGNORECASE)
    if not match:
        return _error_result(path, f"Cannot determine blade row from filename '{path.name}'")
    blade_row_idx = int(match.group(1))
    blade_row_name = BLADE_ROW_MAP.get(blade_row_idx, f"BladeRow_{blade_row_idx}")

    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return _error_result(path, f"Cannot read file: {exc}")

    lines = raw_text.splitlines()

    # Find the column header line
    header_line_idx: Optional[int] = None
    for i, ln in enumerate(lines):
        if re.search(r"X\s+R\*THETA\s+R\s+S", ln):
            header_line_idx = i
            break

    if header_line_idx is None:
        return _error_result(path, "Column header line 'X  R*THETA  R  S ...' not found")

    # Parse data rows — lines after header that start with whitespace + digit
    rows: List[List[float]] = []
    bad_rows: List[str] = []
    for ln in lines[header_line_idx + 1 :]:
        ln = ln.strip()
        if not ln:
            continue
        if not re.match(r"[\d\-]", ln):
            continue
        parts = re.split(r"\s+", ln)
        if len(parts) != 15:
            bad_rows.append(f"expected 15 cols, got {len(parts)}: {ln[:60]}")
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError as exc:
            bad_rows.append(f"parse error: {exc} in: {ln[:60]}")

    if not rows:
        return _error_result(path, "No data rows parsed from file")

    df_raw = pd.DataFrame(rows, columns=COLUMN_NAMES)
    n_total = len(df_raw)

    warnings: List[str] = []

    if n_total == 0:
        return _error_result(path, "File parsed but produced zero data rows.")

    # Flag Twall == Tadb (adiabatic wall) — check on raw df before filtering
    diff_max = (df_raw["Twall_K"] - df_raw["Tadb_K"]).abs().max()
    if diff_max < 0.01:
        warnings.append(
            "Twall == Tadb on all rows: adiabatic wall condition — no active cooling modelled."
        )

    # Validate Twall range
    twall_valid = (df_raw["Twall_K"] >= TWALL_MIN_K) & (df_raw["Twall_K"] <= TWALL_MAX_K)
    n_invalid_twall = int((~twall_valid).sum())
    if n_invalid_twall > 0:
        warnings.append(
            f"{n_invalid_twall} rows have Twall outside [{TWALL_MIN_K}, {TWALL_MAX_K}] K — excluded."
        )

    if bad_rows:
        warnings.append(f"{len(bad_rows)} malformed row(s) skipped.")

    df = df_raw[twall_valid].copy().reset_index(drop=True)
    n_valid = len(df)

    if n_valid == 0:
        return _error_result(
            path,
            f"All {n_total} rows were filtered out (Twall outside "
            f"[{TWALL_MIN_K}, {TWALL_MAX_K}] K). "
            f"Observed Twall range: [{df_raw['Twall_K'].min():.2f}, "
            f"{df_raw['Twall_K'].max():.2f}] K.",
        )

    # Kplane unique values
    kplane_values = sorted(df["Kplane"].astype(int).unique().tolist())

    # Temperature statistics
    tw = df["Twall_K"].to_numpy()
    twall_stats = {
        "min":  float(tw.min()),
        "max":  float(tw.max()),
        "mean": float(tw.mean()),
        "std":  float(tw.std()),
    }

    # Coordinate ranges
    coord_ranges: Dict[str, Tuple[float, float]] = {}
    for col in ("X_mm", "R_mm", "RT_mm", "S_mm"):
        arr = df[col].to_numpy()
        if len(arr) > 0:
            coord_ranges[col] = (float(arr.min()), float(arr.max()))
        else:
            coord_ranges[col] = (float("nan"), float("nan"))

    logger.info(
        "LOAD[%d] (%s): %d valid rows, Twall [%.1f–%.1f] K, Kplane=%s",
        blade_row_idx, blade_row_name, n_valid,
        twall_stats["min"], twall_stats["max"],
        kplane_values,
    )

    return LOADExtractResult(
        blade_row_index=blade_row_idx,
        blade_row_name=blade_row_name,
        source_file=path,
        n_rows_total=n_total,
        n_rows_valid=n_valid,
        n_rows_invalid=n_total - n_valid,
        data=df,
        kplane_values=kplane_values,
        twall_stats=twall_stats,
        coordinate_ranges=coord_ranges,
        warnings=warnings,
    )


def extract_all_load_files(
    data_dir: Path,
    save_dir: Optional[Path] = None,
) -> Dict[int, LOADExtractResult]:
    """Extract all four .LOAD files and optionally save as CSV.

    Args:
        data_dir:  Directory containing EEE-HPT-*.LOAD files.
        save_dir:  If provided, extracted CSVs are saved here (not modifying originals).

    Returns:
        Dict mapping blade_row_index (0-3) to LOADExtractResult.
    """
    results: Dict[int, LOADExtractResult] = {}

    for blade_idx in range(4):
        load_path = data_dir / f"EEE-HPT-{blade_idx}.LOAD"
        if not load_path.exists():
            logger.warning("LOAD file not found: %s", load_path)
            continue

        result = parse_load_file(load_path)
        results[blade_idx] = result

        if save_dir is not None and result.error is None:
            save_dir.mkdir(parents=True, exist_ok=True)
            csv_path = save_dir / f"eee_hpt_{result.blade_row_name.lower()}_load.csv"
            result.data.to_csv(csv_path, index=False)
            logger.info("Saved %d rows → %s", result.n_rows_valid, csv_path)

    return results


def _error_result(path: Path, message: str) -> LOADExtractResult:
    """Return a result object representing a failed extraction."""
    logger.error("LOAD extraction failed for %s: %s", path, message)
    return LOADExtractResult(
        blade_row_index=-1,
        blade_row_name="unknown",
        source_file=path,
        n_rows_total=0,
        n_rows_valid=0,
        n_rows_invalid=0,
        data=pd.DataFrame(),
        kplane_values=[],
        twall_stats={},
        coordinate_ranges={},
        error=message,
    )
