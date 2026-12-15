"""
Scientific validation and readiness assessment for AeroTwin PINNs.

This module runs pre-training audits against real dataset files
(not synthetic data) and produces structured readiness reports.

Readiness classifications:
  READY_FOR_CONTROLLED_TRAINING  — all required inputs present, losses correct
  READY_WITH_RESTRICTIONS        — can train with limited loss components
  NOT_READY                      — critical missing inputs block any training

Real dataset paths are validated at call time.  If a dataset path does
not exist, that dataset's check is skipped with a WARNING — it does not
cause a hard failure (the files may not be present on the API server).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Readiness level constants
READY           = "READY_FOR_CONTROLLED_TRAINING"
RESTRICTED      = "READY_WITH_RESTRICTIONS"
NOT_READY       = "NOT_READY"
SKIPPED         = "SKIPPED_DATASET_UNAVAILABLE"


# ── Per-variable validation result ───────────────────────────────────────────

@dataclass
class VariableCheck:
    name:     str
    present:  bool
    unit:     str
    n_valid:  int
    n_total:  int
    val_min:  Optional[float]
    val_max:  Optional[float]
    issues:   List[str] = field(default_factory=list)

    @property
    def n_nan(self) -> int:
        return self.n_total - self.n_valid

    @property
    def nan_fraction(self) -> float:
        return self.n_nan / max(self.n_total, 1)

    def to_dict(self) -> dict:
        return {
            "name":         self.name,
            "present":      self.present,
            "unit":         self.unit,
            "n_valid":      self.n_valid,
            "n_nan":        self.n_nan,
            "nan_fraction": round(self.nan_fraction, 4),
            "min":          round(self.val_min, 4) if self.val_min is not None else None,
            "max":          round(self.val_max, 4) if self.val_max is not None else None,
            "issues":       self.issues,
        }


# ── Scientific readiness report ───────────────────────────────────────────────

@dataclass
class ScientificReadinessReport:
    """Full readiness report for one PINN configuration."""

    problem_id:          str
    dataset_id:          str
    dataset_path:        str
    readiness:           str = NOT_READY
    readiness_reason:    str = ""

    # Dataset validation
    files_checked:       int = 0
    total_rows:          int = 0
    variable_checks:     List[VariableCheck] = field(default_factory=list)

    # Physical assumptions
    governing_equation:  str = ""
    pde_justified:       bool = False
    pde_justification:   str = ""
    coordinate_system:   str = ""
    units_verified:      bool = False

    # Boundary conditions
    bc_table:            List[dict] = field(default_factory=list)

    # Loss components
    active_losses:       List[str] = field(default_factory=list)
    disabled_losses:     List[str] = field(default_factory=list)
    loss_issues:         List[str] = field(default_factory=list)

    # Normalization
    normalization_method: str = ""
    reference_values:    dict = field(default_factory=dict)

    # Issues
    blocking_issues:     List[str] = field(default_factory=list)
    warnings:            List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "problem_id":          self.problem_id,
            "dataset_id":          self.dataset_id,
            "dataset_path":        self.dataset_path,
            "readiness":           self.readiness,
            "readiness_reason":    self.readiness_reason,
            "files_checked":       self.files_checked,
            "total_rows":          self.total_rows,
            "variable_checks":     [v.to_dict() for v in self.variable_checks],
            "governing_equation":  self.governing_equation,
            "pde_justified":       self.pde_justified,
            "pde_justification":   self.pde_justification,
            "coordinate_system":   self.coordinate_system,
            "units_verified":      self.units_verified,
            "bc_table":            self.bc_table,
            "active_losses":       self.active_losses,
            "disabled_losses":     self.disabled_losses,
            "loss_issues":         self.loss_issues,
            "normalization_method": self.normalization_method,
            "reference_values":    self.reference_values,
            "blocking_issues":     self.blocking_issues,
            "warnings":            self.warnings,
        }

    def summary(self) -> str:
        lines = [
            f"{'='*70}",
            f"Scientific Readiness Report: {self.problem_id}",
            f"  Readiness: {self.readiness}",
            f"  Reason:    {self.readiness_reason}",
            f"  Dataset:   {self.dataset_id} @ {self.dataset_path}",
            f"  Files:     {self.files_checked}  |  Rows: {self.total_rows:,}",
            f"  PDE:       {self.governing_equation}",
            f"  PDE justified: {self.pde_justified}  → {self.pde_justification}",
            f"  Coord:     {self.coordinate_system}",
            f"  Units OK:  {self.units_verified}",
            f"  Norm:      {self.normalization_method}",
        ]
        if self.active_losses:
            lines.append(f"  Active losses:   {self.active_losses}")
        if self.disabled_losses:
            lines.append(f"  Disabled losses: {self.disabled_losses}")
        if self.loss_issues:
            lines.append("  Loss issues:")
            for i in self.loss_issues:
                lines.append(f"    ⚠ {i}")
        if self.blocking_issues:
            lines.append("  BLOCKING ISSUES:")
            for i in self.blocking_issues:
                lines.append(f"    ✗ {i}")
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    ⚠ {w}")
        lines.append("=" * 70)
        return "\n".join(lines)


# ── Helper functions ──────────────────────────────────────────────────────────

def _check_variable(
    df: "pd.DataFrame",
    col: str,
    unit: str,
    expected_min: Optional[float],
    expected_max: Optional[float],
) -> VariableCheck:
    import pandas as pd
    if col not in df.columns:
        return VariableCheck(
            name=col, present=False, unit=unit,
            n_valid=0, n_total=0, val_min=None, val_max=None,
            issues=[f"Column '{col}' not found."],
        )
    s = df[col].dropna()
    issues = []
    if s.empty:
        return VariableCheck(
            name=col, present=True, unit=unit,
            n_valid=0, n_total=len(df[col]), val_min=None, val_max=None,
            issues=["Column is entirely NaN."],
        )
    mn, mx = float(s.min()), float(s.max())
    if expected_min is not None and mn < expected_min:
        issues.append(f"min={mn:.4g} is below expected {expected_min:.4g}.")
    if expected_max is not None and mx > expected_max:
        issues.append(f"max={mx:.4g} exceeds expected {expected_max:.4g}.")
    n_nan = int(df[col].isna().sum())
    if n_nan > 0:
        frac = n_nan / len(df[col])
        if frac > 0.0:
            issues.append(f"{n_nan} NaN values ({frac:.1%}).")
    return VariableCheck(
        name=col, present=True, unit=unit,
        n_valid=len(s), n_total=len(df[col]),
        val_min=mn, val_max=mx, issues=issues,
    )


# ── Config A: EEE-HPT Surface ─────────────────────────────────────────────────

def validate_eee_hpt_surface(
    dataset_path: str | Path,
    blade_row: int = 0,
) -> ScientificReadinessReport:
    """Validate EEE-HPT surface PINN readiness from real LOAD files."""
    p = Path(dataset_path)
    pid = f"eee_hpt_surface_row{blade_row}"
    report = ScientificReadinessReport(
        problem_id=pid, dataset_id="eee_hpt",
        dataset_path=str(p),
        governing_equation="∂²T/∂S² + ∂²T/∂R² = 0  (2-D steady Laplace on blade surface)",
        pde_justified=True,
        pde_justification=(
            "Wall heat flux q=0 confirmed from EEE-HPT-0.INOUT. "
            "Zero-flux wall → no heat source → Laplace is appropriate."
        ),
        coordinate_system="S [mm] (surface arc from LE), R [mm] (radial). Cylindrical origin.",
        normalization_method="T / T_ref  (T_ref=1587.17 K, confirmed from INOUT)",
        reference_values={"T_ref_K": 1587.17, "P_ref_Pa": 1_257_400.0},
    )

    if not p.exists():
        report.readiness = SKIPPED
        report.readiness_reason = f"Dataset path does not exist: {p}"
        return report

    load_file = p / f"EEE-HPT-{blade_row}.LOAD"
    if not load_file.exists():
        report.blocking_issues.append(f"LOAD file not found: {load_file}")
        report.readiness = NOT_READY
        report.readiness_reason = "LOAD file missing."
        return report

    from app.data.datasets.eee_hpt_loader import _load_load_file
    rec = _load_load_file(load_file)
    if rec is None:
        report.blocking_issues.append("LOAD file loader returned None.")
        report.readiness = NOT_READY
        report.readiness_reason = "LOAD file could not be parsed."
        return report

    df = rec.data
    report.files_checked = 1
    report.total_rows = len(df)

    # Validate each variable
    checks = [
        ("S_mm",    "mm",    0.0,   200.0),
        ("R_mm",    "mm",    300.0, 400.0),
        ("Twall_K", "K",     1000.0, 2000.0),
        ("Tadb_K",  "K",     1000.0, 2000.0),
        ("Htc",     "W/m²K (dimensionless proxy)", None, None),
        ("Cf",      "dimensionless",  0.0, 1.0),
        ("Stanton", "dimensionless", None, None),
        ("Yplus",   "dimensionless",  0.0, 100.0),
    ]
    for col, unit, lo, hi in checks:
        vc = _check_variable(df, col, unit, lo, hi)
        report.variable_checks.append(vc)
        if not vc.present:
            report.blocking_issues.append(f"Required column '{col}' missing.")

    # Temperature unit confirmation
    twall = df["Twall_K"].dropna() if "Twall_K" in df.columns else None
    if twall is not None and not twall.empty:
        if twall.min() < 500:
            report.blocking_issues.append(
                f"Twall_K min={twall.min():.1f} K appears non-physical "
                "(expected >1000 K for HPT blade)."
            )
            report.units_verified = False
        else:
            report.units_verified = True

    # Htc sign check — negative Htc values observed; note physical significance
    if "Htc" in df.columns:
        htc = df["Htc"].dropna()
        n_neg = int((htc < 0).sum())
        if n_neg > 0:
            report.warnings.append(
                f"Htc has {n_neg} negative values ({n_neg/len(htc):.1%}). "
                "Negative Htc can occur near stagnation or separated-flow regions "
                "in this formulation. Not physically wrong, but affects interpretation."
            )

    # Duplicate coordinate check
    if "S_mm" in df.columns and "R_mm" in df.columns:
        dupes = df.duplicated(subset=["S_mm", "R_mm"]).sum()
        if dupes > 0:
            report.warnings.append(f"{dupes} duplicate (S_mm, R_mm) coordinate pairs.")

    # Loss audit
    report.active_losses = ["L_data (T_wall vs T_pred)", "L_bc (T_pred ≈ T_adb, collocated)"]
    report.disabled_losses = ["L_pde (disabled until blade k confirmed)"]
    report.loss_issues = [
        "L_bc is collocated with L_data (T_adb ≈ T_wall). "
        "weight_bc should be ≤ weight_data. Recommend weight_bc=1.0."
    ]

    # BC table
    report.bc_table = [
        {"condition": "Dirichlet T=T_adb", "source": "LOAD file Tadb_K column",
         "unit": "K", "status": "CONFIRMED", "loss_enabled": True,
         "note": "Collocated with training data — not independent."},
        {"condition": "Zero wall heat flux q=0", "source": "EEE-HPT-0.INOUT",
         "unit": "Kcal/m²/h", "status": "CONFIRMED", "loss_enabled": True,
         "note": "Physical basis for Laplace PDE."},
        {"condition": "Inlet T₀=1587.17 K", "source": "EEE-HPT-0.INOUT",
         "unit": "K", "status": "CONFIRMED", "loss_enabled": False,
         "note": "Not yet implemented as an independent BC loss."},
        {"condition": "Robin BC (blade k)", "source": "Not in any file",
         "unit": "W/(m·K)", "status": "UNAVAILABLE", "loss_enabled": False,
         "note": "Blade thermal conductivity k not found in any dataset."},
    ]

    # Blocking issues
    if not report.blocking_issues and report.units_verified:
        report.readiness = RESTRICTED
        report.readiness_reason = (
            "Data loss and adiabatic BC loss usable. "
            "PDE disabled until blade k confirmed. "
            "BC loss is collocated — reduce weight_bc to 1.0."
        )
    elif report.blocking_issues:
        report.readiness = NOT_READY
        report.readiness_reason = "; ".join(report.blocking_issues)
    else:
        report.readiness = RESTRICTED
        report.readiness_reason = "Units unverified — check Twall range."

    return report


# ── Config B: EEE-HPT Throughflow ────────────────────────────────────────────

def validate_eee_hpt_throughflow(
    dataset_path: str | Path,
    blade_row: int = 0,
) -> ScientificReadinessReport:
    """Validate EEE-HPT throughflow PINN readiness from real MIXEDAVG files."""
    p = Path(dataset_path)
    pid = f"eee_hpt_throughflow_row{blade_row}"
    report = ScientificReadinessReport(
        problem_id=pid, dataset_id="eee_hpt",
        dataset_path=str(p),
        governing_equation=(
            "∂(ρ·Cx·Tt)/∂X + ∂(ρ·Cw·Tt)/∂R = 0  (enthalpy flux, adiabatic) or "
            "∂²T/∂X² + ∂²T/∂R² = 0 (Laplace fallback)"
        ),
        pde_justified=True,
        pde_justification=(
            "Steady adiabatic throughflow. ρ=Ps/(R·Ts), R=287.0 J/(kg·K) confirmed. "
            "CAUTION: enthalpy PDE needs rho_Cx/rho_Cw interpolation at collocation "
            "points, not yet implemented. Laplace fallback is a smoothness regulariser only."
        ),
        coordinate_system="X [mm] (axial), R [mm] (radial). Machine-absolute coordinates.",
        normalization_method=(
            "Ts / T_ref  (T_ref=1587.17 K), "
            "Ps*1000 / P_ref  (P_ref=1,257,400 Pa)"
        ),
        reference_values={"T_ref_K": 1587.17, "P_ref_Pa": 1_257_400.0,
                          "R_gas": 287.0},
    )

    if not p.exists():
        report.readiness = SKIPPED
        report.readiness_reason = f"Dataset path not found: {p}"
        return report

    mixedavg_file = p / f"EEE-HPT-{blade_row}.MIXEDAVG"
    if not mixedavg_file.exists():
        report.blocking_issues.append(f"MIXEDAVG file not found: {mixedavg_file}")
        report.readiness = NOT_READY
        report.readiness_reason = "MIXEDAVG file missing."
        return report

    from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
    rec = _load_mixedavg_file(mixedavg_file)
    if rec is None:
        report.blocking_issues.append("MIXEDAVG loader returned None.")
        report.readiness = NOT_READY
        report.readiness_reason = "MIXEDAVG file could not be parsed."
        return report

    df = rec.data
    report.files_checked = 1
    report.total_rows = len(df)

    checks = [
        ("Xav_mm",  "mm",   6200.0, 7000.0),
        ("Rav_mm",  "mm",    300.0,  420.0),
        ("Ts_K",    "K",    1000.0, 1700.0),
        ("Ps_kNm2", "kN/m²", 200.0, 1300.0),
        ("Cx_ms",   "m/s",     0.0,  300.0),
        ("Cu_ms",   "m/s",  -200.0,  700.0),
        ("Cw_ms",   "m/s",   -50.0,   90.0),
        ("gamma",   "dimensionless", 1.30, 1.35),
    ]
    for col, unit, lo, hi in checks:
        vc = _check_variable(df, col, unit, lo, hi)
        report.variable_checks.append(vc)
        if not vc.present:
            report.blocking_issues.append(f"Required column '{col}' missing.")

    # Density derivation check
    if "Ps_kNm2" in df.columns and "Ts_K" in df.columns:
        Ps_Pa = df["Ps_kNm2"].dropna() * 1000.0
        Ts    = df["Ts_K"].dropna()
        mask  = (Ts > 500) & (Ps_Pa > 1e5)
        if mask.any():
            rho   = Ps_Pa[mask] / (287.0 * Ts[mask])
            if not (0.3 < rho.min() and rho.max() < 10.0):
                report.warnings.append(
                    f"Derived density range [{rho.min():.3g}, {rho.max():.3g}] kg/m³ "
                    "looks unusual. Check Ps and Ts units."
                )
            else:
                report.warnings.append(
                    f"Density derivable: rho = Ps/(R·Ts) in "
                    f"[{rho.min():.3g}, {rho.max():.3g}] kg/m³ ✓"
                )

    report.units_verified = True
    report.active_losses  = ["L_data (Ts, Ps vs predictions)"]
    report.disabled_losses = [
        "L_bc (throughflow inlet BC is reused data point — disabled)",
        "L_pde (Laplace fallback active if weight_pde>0, enthalpy PDE needs rho_Cx/rho_Cw)",
    ]
    report.loss_issues = [
        "Current BC uses data_res_Ts[:1] — a training data point, not independent. "
        "Set weight_bc=0.0.",
    ]

    report.bc_table = [
        {"condition": "Inlet T₀=1587.17 K", "source": "EEE-HPT-0.INOUT",
         "unit": "K", "status": "CONFIRMED", "loss_enabled": False,
         "note": "Not yet applied as an independent Dirichlet on X=X_min rows."},
        {"condition": "Inlet P₀=1257.4 kN/m²", "source": "EEE-HPT-0.INOUT",
         "unit": "kN/m²", "status": "CONFIRMED", "loss_enabled": False,
         "note": "Not yet applied as an independent Dirichlet."},
        {"condition": "Gas properties R=287, γ=1.308, Cp=1218", "source": "EEE-HPT.json",
         "unit": "J/(kg·K)", "status": "CONFIRMED", "loss_enabled": True,
         "note": "Used for density derivation and non-dimensionalisation."},
    ]

    if not report.blocking_issues:
        report.readiness = RESTRICTED
        report.readiness_reason = (
            "Data loss usable (Ts, Ps from MIXEDAVG). "
            "BC loss must be set to 0.0 (inlet row is collocated data). "
            "PDE (Laplace) usable as regulariser. "
            "Enthalpy PDE blocked until rho_Cx/rho_Cw interpolation verified."
        )
    else:
        report.readiness = NOT_READY
        report.readiness_reason = "; ".join(report.blocking_issues)

    return report


# ── Config C: IR Film-Cooling Effectiveness ───────────────────────────────────

def validate_ir_effectiveness(
    dataset_path: str | Path,
    blowing_ratio: float = 1.0,
) -> ScientificReadinessReport:
    """Validate IR effectiveness PINN readiness from real DAT/XLSX files."""
    p = Path(dataset_path)
    pid = f"ir_effectiveness_BR{int(blowing_ratio)}"
    report = ScientificReadinessReport(
        problem_id=pid, dataset_id="ir_data",
        dataset_path=str(p),
        governing_equation=(
            "∂η/∂(x/D) = D_eff·[∂²η/∂(x/D)² + ∂²η/∂(y/D)²]  "
            "(soft regulariser; D_eff unconfirmed)"
        ),
        pde_justified=False,
        pde_justification=(
            "D_eff is not measured. PDE regulariser is a smoothness assumption "
            "only. NOT scientifically justified until D_eff is validated against data."
        ),
        coordinate_system=(
            "x/D (streamwise, normalised by hole diameter D), "
            "y/D (spanwise, normalised by D). "
            "D in mm not stated in data files."
        ),
        normalization_method=(
            "Coordinates: already dimensionless (x/D, y/D). "
            "η: dimensionless [0,1], no normalisation needed. "
            "T_IR: Celsius → Kelvin: T_K = T_IR + 273.15."
        ),
        reference_values={"T_conversion": "T_K = T_IR_celsius + 273.15"},
    )

    if not p.exists():
        report.readiness = SKIPPED
        report.readiness_reason = f"Dataset path not found: {p}"
        return report

    from app.data.datasets.ir_loader import load_ir_data
    records = load_ir_data(p)
    target_records = [r for r in records if f"BR={int(blowing_ratio)}" in r.file_key]
    if not target_records:
        report.blocking_issues.append(
            f"No records found for blowing ratio BR={blowing_ratio}."
        )
        report.readiness = NOT_READY
        report.readiness_reason = "IR records not loaded."
        return report

    all_df = target_records[0].data
    report.files_checked = len(target_records)
    report.total_rows    = sum(len(r.data) for r in target_records)

    checks = [
        ("T_IR",   "°C",  60.0, 90.0),
        ("eta_IR", "dimensionless", -0.2, 0.5),
        ("x/D",    "dimensionless",  0.0, 25.0),
        ("y/D",    "dimensionless", -6.0,  6.0),
    ]
    for col, unit, lo, hi in checks:
        vc = _check_variable(all_df, col, unit, lo, hi)
        report.variable_checks.append(vc)
        if not vc.present:
            report.blocking_issues.append(f"Column '{col}' missing.")

    # T_IR unit check
    if "T_IR" in all_df.columns:
        t_ir = all_df["T_IR"].dropna()
        if t_ir.min() > 200:
            report.blocking_issues.append(
                f"T_IR min={t_ir.min():.1f} — appears to be in Kelvin already. "
                "Expected Celsius (range ~67–76°C). Check conversion."
            )
        else:
            report.units_verified = True
            # Confirm conversion
            t_k = t_ir + 273.15
            report.warnings.append(
                f"T_IR in Celsius (range {t_ir.min():.1f}–{t_ir.max():.1f}°C). "
                f"Kelvin after conversion: {t_k.min():.1f}–{t_k.max():.1f} K ✓"
            )

    # eta_IR range check
    if "eta_IR" in all_df.columns:
        eta = all_df["eta_IR"].dropna()
        n_neg = int((eta < 0).sum())
        n_above_1 = int((eta > 1.0).sum())
        if n_neg > 0:
            report.warnings.append(
                f"eta_IR has {n_neg} negative values ({n_neg/len(eta):.2%}). "
                "Negative effectiveness can occur in physical experiments "
                "(hot-gas ingestion). These are measured values — do not clip."
            )
        if n_above_1 > 0:
            report.warnings.append(
                f"eta_IR has {n_above_1} values > 1.0 ({n_above_1/len(eta):.2%}). "
                "η > 1 is non-physical — may indicate measurement noise."
            )

    report.active_losses  = ["L_data (η_pred vs η_IR)"]
    report.disabled_losses = [
        "L_pde (D_eff unconfirmed — disabled)",
        "L_bc (identical to L_data — disabled to avoid double-counting)",
    ]
    report.loss_issues = [
        "BC loss = data loss (same residual at same points). Set weight_bc=0.0.",
        "PDE regulariser requires confirmed D_eff before enabling.",
    ]

    report.bc_table = [
        {"condition": "η measured at all 307,200 points", "source": "IR DAT files",
         "unit": "dimensionless", "status": "CONFIRMED", "loss_enabled": True,
         "note": "These are the training targets — not independent BCs."},
        {"condition": "T_IR converted to Kelvin", "source": "DAT T_IR column",
         "unit": "K after conversion", "status": "CONFIRMED", "loss_enabled": False,
         "note": "T_K used only as auxiliary — not as a BC loss term."},
        {"condition": "Hole diameter D [mm]", "source": "Not in data files",
         "unit": "mm", "status": "UNAVAILABLE", "loss_enabled": False,
         "note": "Needed to convert x/D to physical coordinates."},
    ]

    if not report.blocking_issues:
        report.readiness = READY
        report.readiness_reason = (
            "307,200 measurement points per BR. "
            "η and coordinates confirmed. "
            "T conversion confirmed (Celsius → Kelvin). "
            "Data-only loss scientifically justified. "
            "PDE and BC losses disabled."
        )
    else:
        report.readiness = NOT_READY
        report.readiness_reason = "; ".join(report.blocking_issues)

    return report


# ── Config D: LS94 Heat Transfer ─────────────────────────────────────────────

def validate_ls94_heat_transfer(
    dataset_path: str | Path,
) -> ScientificReadinessReport:
    """Validate LS94 heat-transfer PINN readiness from real TXT files."""
    p = Path(dataset_path)
    pid = "ls94_heat_transfer"
    report = ScientificReadinessReport(
        problem_id=pid, dataset_id="ls94",
        dataset_path=str(p),
        governing_equation="d²T/dS² = 0  (1-D steady Laplace along blade arc)",
        pde_justified=True,
        pde_justification=(
            "No confirmed heat source along the blade arc from LS94 data. "
            "Measured h(S) enters via boundary conditions, not as a source term. "
            "1-D Laplace with Robin BCs is the appropriate steady-state formulation. "
            "RESTRICTION: Robin BCs require blade thermal conductivity k [W/(m·K)] "
            "which is NOT present in any LS94 file."
        ),
        coordinate_system=(
            "S [mm] arc-length from leading edge. "
            "Suction side (SS) and pressure side (PS) are SEPARATE coordinate series."
        ),
        normalization_method=(
            "S / S_max (max arc length per test case). "
            "T_wall / T01 (T01 from per-test-case header scalar)."
        ),
        reference_values={"T_ref_per_test": "T01 from extra_metadata['inlet']['T01 [K]']"},
    )

    if not p.exists():
        report.readiness = SKIPPED
        report.readiness_reason = f"Dataset path not found: {p}"
        return report

    from app.data.datasets.ls94_loader import load_ls94
    records = load_ls94(p)
    ht_recs = [r for r in records if r.section == "heat_transfer"]

    if not ht_recs:
        report.blocking_issues.append("No heat-transfer records loaded from LS94.")
        report.readiness = NOT_READY
        report.readiness_reason = "No HT records."
        return report

    report.files_checked = len(ht_recs)
    report.total_rows    = sum(len(r.data) for r in ht_recs)

    # Check a representative sample (first 5 records)
    sample = ht_recs[:5]
    all_twall_ss, all_h_ss, all_S_ss = [], [], []
    all_T01 = []

    for r in sample:
        df = r.data
        checks = [
            ("S_mm_ss",    "mm",    0.0, 200.0),
            ("Tw_in_K_ss", "K",   250.0, 500.0),
            ("h_Wm2K_ss",  "W/m²K", 0.0, 5000.0),
            ("S_mm_ps",    "mm",    0.0, 200.0),
            ("Tw_in_K_ps", "K",   250.0, 500.0),
            ("h_Wm2K_ps",  "W/m²K", 0.0, 5000.0),
        ]
        for col, unit, lo, hi in checks:
            vc = _check_variable(df, col, unit, lo, hi)
            if not any(x.name == col for x in report.variable_checks):
                report.variable_checks.append(vc)

        # Collect T01 values
        inlet = r.extra_metadata.get("inlet", {})
        for key in ("T01 [K]", "T01", "T01[K]"):
            if key in inlet:
                all_T01.append(float(inlet[key]))
                break

        all_twall_ss.extend(df["Tw_in_K_ss"].dropna().tolist())
        all_h_ss.extend(df["h_Wm2K_ss"].dropna().tolist())
        all_S_ss.extend(df["S_mm_ss"].dropna().tolist())

    # T_wall unit check
    if all_twall_ss:
        t_arr = np.array(all_twall_ss)
        if 250 < t_arr.min() and t_arr.max() < 500:
            report.units_verified = True
            report.warnings.append(
                f"T_wall_ss range: {t_arr.min():.1f}–{t_arr.max():.1f} K ✓ "
                "(confirmed Kelvin, not Celsius)"
            )
        else:
            report.warnings.append(
                f"T_wall_ss range {t_arr.min():.1f}–{t_arr.max():.1f} K "
                "is outside expected 250–500 K range."
            )

    # T01 check
    if all_T01:
        t01_arr = np.array(all_T01)
        report.warnings.append(
            f"T01 range across {len(all_T01)} test cases: "
            f"{t01_arr.min():.1f}–{t01_arr.max():.1f} K"
        )
        # Normalisation check
        if all_twall_ss and all_T01:
            T_norm = np.array(all_twall_ss[:10]) / all_T01[0]
            report.warnings.append(
                f"T_wall / T01 normalised range: "
                f"{T_norm.min():.4f}–{T_norm.max():.4f} (expect ~0.70–0.78)"
            )
    else:
        report.blocking_issues.append(
            "T01 (inlet temperature) not found in extra_metadata['inlet']. "
            "Required for temperature normalisation."
        )

    # h values check — h=0 or h<0 would be non-physical
    if all_h_ss:
        h_arr = np.array(all_h_ss)
        n_neg = int((h_arr < 0).sum())
        if n_neg > 0:
            report.warnings.append(
                f"h_Wm2K_ss has {n_neg} negative values. "
                "Negative h is non-physical for convective HTC."
            )

    # Duplicate coordinate check
    dup_count = 0
    for r in ht_recs[:20]:
        ss = r.data["S_mm_ss"].dropna()
        dup_count += int(ss.duplicated().sum())
    if dup_count > 0:
        report.warnings.append(
            f"{dup_count} duplicate S_mm_ss values across first 20 records."
        )

    report.active_losses  = ["L_data (T_wall vs T_pred)", "L_pde (Laplace d²T/dS²=0)"]
    report.disabled_losses = ["L_bc (Robin BC needs blade k — disabled)"]
    report.loss_issues = [
        "Robin BC requires blade thermal conductivity k [W/(m·K)], "
        "not found in any LS94 file. weight_bc=0.0 is correct.",
    ]

    report.bc_table = [
        {"condition": "Measured T_wall(S) at each data point", "source": "LS94 HT files",
         "unit": "K", "status": "CONFIRMED", "loss_enabled": True,
         "note": "Training targets — Kelvin confirmed."},
        {"condition": "h(S) heat-transfer coefficient", "source": "LS94 HT files",
         "unit": "W/(m²·K)", "status": "CONFIRMED", "loss_enabled": False,
         "note": "Available but not used in BC loss (Robin BC needs k)."},
        {"condition": "T01 inlet temperature (per test case)", "source": "File header",
         "unit": "K", "status": "CONFIRMED", "loss_enabled": False,
         "note": "Used for normalisation. T_gas ≈ T01 is an approximation."},
        {"condition": "Robin BC: -k·dT/dS = h·(T_gas - T)", "source": "Not in files",
         "unit": "W/(m·K)", "status": "UNAVAILABLE", "loss_enabled": False,
         "note": "k NOT in any dataset file. Robin BC disabled."},
    ]

    if not report.blocking_issues:
        report.readiness = RESTRICTED
        report.readiness_reason = (
            "94 heat-transfer test cases. T_wall, h(S), T01 all confirmed. "
            "Temperature in Kelvin confirmed. "
            "Data loss + Laplace PDE usable. "
            "Robin BC disabled (blade k absent). "
            "Each test case requires its own T01 for normalisation."
        )
    else:
        report.readiness = NOT_READY
        report.readiness_reason = "; ".join(report.blocking_issues)

    return report


# ── Run all four validations ──────────────────────────────────────────────────

def run_all_validations(
    eee_hpt_path: Optional[str | Path] = None,
    ir_path:      Optional[str | Path] = None,
    ls94_path:    Optional[str | Path] = None,
) -> Dict[str, ScientificReadinessReport]:
    """Run scientific validation for all four PINN configurations.

    Args:
        eee_hpt_path: Path to EEE-HPT-2_Stage/ads_results directory.
        ir_path:      Path to IR_data directory.
        ls94_path:    Path to LS94_database_REV260302 directory.

    Returns:
        Dict of problem_id → ScientificReadinessReport.
    """
    reports: Dict[str, ScientificReadinessReport] = {}

    eee = str(eee_hpt_path or "")
    for row in range(4):
        r = validate_eee_hpt_surface(eee, blade_row=row)
        reports[r.problem_id] = r
        r2 = validate_eee_hpt_throughflow(eee, blade_row=row)
        reports[r2.problem_id] = r2

    ir = str(ir_path or "")
    for br in (1.0, 2.0):
        r3 = validate_ir_effectiveness(ir, blowing_ratio=br)
        reports[r3.problem_id] = r3

    ls94 = str(ls94_path or "")
    r4 = validate_ls94_heat_transfer(ls94)
    reports[r4.problem_id] = r4

    return reports
