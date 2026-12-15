"""
Material property configuration and PINN problem configuration system.

Design principle:
  Material properties are NEVER invented.  If a required property is unknown,
  the config is marked ``incomplete=True`` and training is blocked.

Confirmed gas properties from direct file inspection (EEE-HPT.json):
  R  = 287.0  J/(kg·K)
  γ  = 1.3083 (inlet),  range 1.308–1.313 by blade row
  Cp = 1217.9 J/(kg·K) (inlet)

For blade solid material properties: no data was found in any dataset file.
The EEE engine uses a nickel superalloy (typical), but no specific alloy or
k/ρ/Cp values were confirmed.  Those properties are marked as REQUIRED below
and cannot be assumed without a confirmed source.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Property status flags ─────────────────────────────────────────────────────

class PropertyStatus(str, Enum):
    CONFIRMED = "confirmed"     # value read directly from a dataset file
    ASSUMED   = "assumed"       # physically reasonable assumption, documented
    REQUIRED  = "required"      # must be supplied before training; no default


# ── Material property descriptor ─────────────────────────────────────────────

@dataclass
class MaterialProperty:
    """A single material or gas property with provenance tracking."""

    name: str
    symbol: str
    value: Optional[float]
    unit: str
    status: PropertyStatus
    source: str
    temperature_dependent: bool = False
    fn_of_T: Optional[Callable[[np.ndarray], np.ndarray]] = field(
        default=None, repr=False
    )
    """Optional function T → property value for temperature-dependent properties."""

    def __post_init__(self) -> None:
        if self.status == PropertyStatus.REQUIRED and self.value is None:
            # This is expected — just log it.
            logger.debug(
                "MaterialProperty '%s' is REQUIRED but has no value yet.", self.name
            )

    def evaluate(self, T: Optional[np.ndarray] = None) -> np.ndarray:
        """Return property value(s) at given temperature(s).

        If the property is constant (temperature_dependent=False), returns
        the scalar value broadcast to the shape of T.
        If temperature-dependent and fn_of_T is provided, calls it.

        Raises:
            ValueError: If the property is REQUIRED and has no value.
        """
        if self.status == PropertyStatus.REQUIRED and self.value is None:
            raise ValueError(
                f"Material property '{self.name}' ({self.symbol}) is REQUIRED "
                f"and has not been set.  Provide a value before training. "
                f"Source expected: {self.source}"
            )
        if self.temperature_dependent and self.fn_of_T is not None and T is not None:
            return self.fn_of_T(T)
        if T is not None:
            return np.full_like(T, fill_value=self.value, dtype=float)
        return np.array([self.value], dtype=float)


# ── Confirmed gas property catalogue ─────────────────────────────────────────

class GasProperties:
    """Confirmed thermodynamic properties of the working fluid.

    EEE-HPT: combustion gas mixture, properties from EEE-HPT.json.
    LS94: air at ~340 K, properties assumed (not given in files).
    """

    # ── EEE-HPT gas (combustion products, confirmed from EEE-HPT.json) ───────
    EEE_HPT_GAS: Dict[str, MaterialProperty] = {
        "R": MaterialProperty(
            name="Specific gas constant",
            symbol="R",
            value=287.0,
            unit="J/(kg·K)",
            status=PropertyStatus.CONFIRMED,
            source="EEE-HPT.json — directly confirmed by file read",
        ),
        "gamma_inlet": MaterialProperty(
            name="Ratio of specific heats at inlet",
            symbol="γ",
            value=1.3083,
            unit="dimensionless",
            status=PropertyStatus.CONFIRMED,
            source="EEE-HPT.json — directly confirmed by file read",
        ),
        "Cp": MaterialProperty(
            name="Specific heat at constant pressure (inlet)",
            symbol="Cp",
            value=1217.9,
            unit="J/(kg·K)",
            status=PropertyStatus.CONFIRMED,
            source="EEE-HPT.json — directly confirmed by file read",
        ),
        "Cv": MaterialProperty(
            name="Specific heat at constant volume (inlet)",
            symbol="Cv",
            value=930.9,
            unit="J/(kg·K)",
            status=PropertyStatus.CONFIRMED,
            source="EEE-HPT.json — directly confirmed by file read",
        ),
        "Pr_laminar": MaterialProperty(
            name="Laminar Prandtl number",
            symbol="Pr",
            value=0.70,
            unit="dimensionless",
            status=PropertyStatus.CONFIRMED,
            source="EEE-HPT-0.INOUT — directly confirmed by file read",
        ),
        "Pr_turbulent": MaterialProperty(
            name="Turbulent Prandtl number",
            symbol="Pr_t",
            value=0.90,
            unit="dimensionless",
            status=PropertyStatus.CONFIRMED,
            source="EEE-HPT-0.INOUT — directly confirmed by file read",
        ),
    }

    # ── LS94 gas (air at ~340 K, standard assumptions) ───────────────────────
    LS94_AIR: Dict[str, MaterialProperty] = {
        "R": MaterialProperty(
            name="Specific gas constant",
            symbol="R",
            value=287.0,
            unit="J/(kg·K)",
            status=PropertyStatus.ASSUMED,
            source="Standard value for dry air; not stated in LS94 files",
        ),
        "gamma": MaterialProperty(
            name="Ratio of specific heats",
            symbol="γ",
            value=1.4,
            unit="dimensionless",
            status=PropertyStatus.ASSUMED,
            source="Standard value for air at ~340 K; not stated in LS94 files",
        ),
        "Cp": MaterialProperty(
            name="Specific heat at constant pressure",
            symbol="Cp",
            value=1005.0,
            unit="J/(kg·K)",
            status=PropertyStatus.ASSUMED,
            source="Standard value for air at ~340 K; not stated in LS94 files",
        ),
    }


# ── Blade solid material (REQUIRED — not in any dataset file) ─────────────────

class BladeMaterialProperties:
    """Solid blade thermal properties.

    NONE of these values were found in any dataset file.
    The EEE engine uses nickel-based superalloy blades (typical of HPT at
    ~1500 K gas-side temperature), but no specific alloy designation or
    measured k/ρ/Cp values are available from the provided datasets.

    If you have manufacturer or test data for the blade material, supply it
    via PINNConfig.blade_material when constructing a PINN problem.
    """

    UNKNOWN: Dict[str, MaterialProperty] = {
        "k": MaterialProperty(
            name="Thermal conductivity",
            symbol="k",
            value=None,
            unit="W/(m·K)",
            status=PropertyStatus.REQUIRED,
            source=(
                "Not found in any dataset file.  "
                "Typical range for Ni superalloy: 10–25 W/(m·K) at 1000–1500 K.  "
                "Must be confirmed from material spec or literature before training."
            ),
        ),
        "rho_solid": MaterialProperty(
            name="Blade material density",
            symbol="ρ_solid",
            value=None,
            unit="kg/m³",
            status=PropertyStatus.REQUIRED,
            source=(
                "Not found in any dataset file.  "
                "Typical range for Ni superalloy: 8000–8900 kg/m³.  "
                "Not required for surface-only PINNs (no solid conduction equation)."
            ),
        ),
        "Cp_solid": MaterialProperty(
            name="Blade material specific heat",
            symbol="Cp_solid",
            value=None,
            unit="J/(kg·K)",
            status=PropertyStatus.REQUIRED,
            source=(
                "Not found in any dataset file.  "
                "Typical range for Ni superalloy: 450–550 J/(kg·K).  "
                "Not required for surface-only PINNs."
            ),
        ),
    }


# ── PINN problem configuration ────────────────────────────────────────────────

@dataclass
class PINNConfig:
    """Complete configuration for one PINN problem instance.

    ``incomplete`` is set to True automatically if any REQUIRED property is
    missing.  Training code must check this flag before starting a run.
    """

    # ── Identity ─────────────────────────────────────────────────────────────
    problem_id: str
    """Unique identifier, e.g. 'eee_hpt_surface_row0'."""

    problem_type: str
    """Short type key, e.g. 'surface_heat_transfer', 'throughflow', 'effectiveness'."""

    dataset_id: str
    """Source dataset, e.g. 'eee_hpt', 'ls94', 'ir_data'."""

    description: str = ""
    """Human-readable description of the physical problem."""

    # ── Gas properties ────────────────────────────────────────────────────────
    gas_properties: Dict[str, MaterialProperty] = field(default_factory=dict)

    # ── Blade material (optional — only needed for solid conduction PINNs) ───
    blade_material: Dict[str, MaterialProperty] = field(default_factory=dict)

    # ── Reference scales for non-dimensionalisation ──────────────────────────
    L_ref: Optional[float] = None
    """Reference length [mm].  e.g. blade chord length."""

    T_ref: Optional[float] = None
    """Reference temperature [K].  Typically inlet total temperature T₀."""

    P_ref: Optional[float] = None
    """Reference pressure [Pa].  Typically inlet total pressure P₀."""

    U_ref: Optional[float] = None
    """Reference velocity [m/s].  Typically inlet velocity or chord-based."""

    # ── Boundary condition scalars (from dataset confirmed values) ────────────
    boundary_conditions: Dict[str, float] = field(default_factory=dict)
    """
    Key → value pairs for scalar BCs, e.g.:
        'T0_K'    : 1587.17   (EEE-HPT inlet total temperature)
        'P0_Pa'   : 1257400   (EEE-HPT inlet total pressure)
        'T_wall_K': None      (surface Twall comes from LOAD data, not a scalar)
    """

    # ── Loss weights ─────────────────────────────────────────────────────────
    weight_data: float = 1.0
    weight_pde: float = 1.0
    weight_bc: float = 10.0
    weight_ic: float = 0.0   # 0 for all current problems (steady-state only)

    # ── Status ───────────────────────────────────────────────────────────────
    incomplete: bool = False
    """True if any REQUIRED property is missing.  Blocks training."""

    missing_properties: list = field(default_factory=list)
    """Names of properties that are REQUIRED but not provided."""

    def __post_init__(self) -> None:
        self._check_completeness()

    def _check_completeness(self) -> None:
        """Mark config incomplete if any REQUIRED property is missing."""
        missing = []
        for props in (self.gas_properties, self.blade_material):
            for name, prop in props.items():
                if prop.status == PropertyStatus.REQUIRED and prop.value is None:
                    missing.append(f"{name} ({prop.symbol}) [{prop.unit}]")
        if missing:
            self.incomplete = True
            self.missing_properties = missing
            logger.warning(
                "PINNConfig '%s' is INCOMPLETE. Missing properties: %s",
                self.problem_id,
                missing,
            )

    def assert_complete(self) -> None:
        """Raise an error if the config is incomplete.

        Call this at the start of any training function.
        """
        if self.incomplete:
            raise ValueError(
                f"PINNConfig '{self.problem_id}' cannot be used for training. "
                f"The following properties are REQUIRED but missing:\n"
                + "\n".join(f"  - {p}" for p in self.missing_properties)
            )


# ── Factory functions for the four PINN configurations ───────────────────────

def make_eee_hpt_surface_config(blade_row: int = 0) -> PINNConfig:
    """Configuration for EEE-HPT surface heat-transfer PINN.

    Uses LOAD file data: S_mm, R_mm, Twall_K, Tadb_K, Htc, Cf, Stanton.
    Gas properties confirmed from EEE-HPT.json and INOUT files.
    Blade material properties are REQUIRED but not in any dataset file.
    """
    return PINNConfig(
        problem_id=f"eee_hpt_surface_row{blade_row}",
        problem_type="surface_heat_transfer",
        dataset_id="eee_hpt",
        description=(
            f"Steady surface heat-transfer PINN for EEE-HPT blade row {blade_row}. "
            f"Inputs: (S_mm, R_mm). Targets: (Twall_K, Htc). "
            f"PDE: 2-D steady energy balance on blade surface. "
            f"Data from LOAD files."
        ),
        gas_properties=GasProperties.EEE_HPT_GAS,
        blade_material=BladeMaterialProperties.UNKNOWN,  # REQUIRED — not in files
        L_ref=None,     # blade chord length — not yet extracted from LOAD files
        T_ref=1587.17,  # confirmed from EEE-HPT-0.INOUT
        P_ref=1_257_400.0,  # confirmed from EEE-HPT-0.INOUT (1257.4 kN/m²)
        U_ref=153.4,    # confirmed reference velocity from EEE-HPT-0.INOUT
        boundary_conditions={
            "T0_K":          1587.17,   # inlet total temperature [K]
            "P0_Pa":         1257400.0, # inlet total pressure [Pa]
            "wall_heat_flux": 0.0,      # zero-flux wall (confirmed from INOUT)
            "blade_row":      float(blade_row),
        },
        weight_data=1.0,
        weight_pde=1.0,
        weight_bc=10.0,
        weight_ic=0.0,
    )


def make_eee_hpt_throughflow_config(blade_row: int = 0) -> PINNConfig:
    """Configuration for EEE-HPT throughflow (MIXEDAVG) PINN.

    Uses MIXEDAVG: (X_mm, R_mm) inputs, (Ts, Ps, Cx, Cu, Cw) targets.
    No blade material needed (gas-side only).
    """
    return PINNConfig(
        problem_id=f"eee_hpt_throughflow_row{blade_row}",
        problem_type="throughflow",
        dataset_id="eee_hpt",
        description=(
            f"Steady throughflow PINN for EEE-HPT blade row {blade_row}. "
            f"Inputs: (X_mm, R_mm). Targets: (Ts_K, Ps_kNm2, Cx, Cu, Cw). "
            f"PDE: 2.5-D steady energy equation. "
            f"Data from MIXEDAVG files (41×33 grid)."
        ),
        gas_properties=GasProperties.EEE_HPT_GAS,
        blade_material={},  # no solid material needed
        L_ref=None,
        T_ref=1587.17,
        P_ref=1_257_400.0,
        U_ref=153.4,
        boundary_conditions={
            "T0_K":    1587.17,
            "P0_Pa":   1257400.0,
            "blade_row": float(blade_row),
        },
        weight_data=1.0,
        weight_pde=1.0,
        weight_bc=10.0,
        weight_ic=0.0,
    )


def make_ls94_heat_transfer_config() -> PINNConfig:
    """Configuration for LS94 1-D surface heat-transfer PINN.

    Uses heat-transfer files: S_mm input, h and Twall targets.
    Gas properties assumed (air at ~340 K).
    Blade material REQUIRED but not in files.
    """
    return PINNConfig(
        problem_id="ls94_heat_transfer",
        problem_type="surface_heat_transfer",
        dataset_id="ls94",
        description=(
            "Steady 1-D surface heat-transfer PINN for LS94 cascade. "
            "Inputs: (S_mm). Targets: (h_Wm2K, Twall_K). "
            "PDE: 1-D steady convection-diffusion surface energy balance. "
            "T_ref from individual test-case header scalar T01 [K]."
        ),
        gas_properties=GasProperties.LS94_AIR,
        blade_material=BladeMaterialProperties.UNKNOWN,
        L_ref=None,     # blade chord not directly available; use S_max as proxy
        T_ref=None,     # per-test-case; set from extra_metadata["inlet"]["T01 [K]"]
        P_ref=None,     # per-test-case; set from extra_metadata["inlet"]["P01 [Pa]"]
        U_ref=None,
        boundary_conditions={},  # filled per test case at training time
        weight_data=1.0,
        weight_pde=1.0,
        weight_bc=10.0,
        weight_ic=0.0,
    )


def make_ir_effectiveness_config(blowing_ratio: float = 1.0) -> PINNConfig:
    """Configuration for IR_data film-cooling effectiveness PINN.

    Uses IR DAT files: (x/D, y/D) inputs, eta_IR target.
    No blade material (gas-side flat plate). T in Celsius — convert first.
    """
    return PINNConfig(
        problem_id=f"ir_effectiveness_BR{blowing_ratio:.0f}",
        problem_type="film_cooling_effectiveness",
        dataset_id="ir_data",
        description=(
            f"2-D film-cooling effectiveness PINN (BR={blowing_ratio}). "
            f"Inputs: (x/D, y/D). Target: eta_IR. "
            f"NOTE: T_IR in dataset is Celsius; convert with T_K = T_IR + 273.15 "
            f"before using as a temperature boundary condition. "
            f"eta_IR is dimensionless [0,1]; no PDE for eta, use data-driven "
            f"regression with smoothness regularisation."
        ),
        gas_properties={},   # IR_data has no gas property data
        blade_material={},
        L_ref=None,          # D in mm not in data files; use x/D as-is
        T_ref=None,          # no absolute reference temperature from data files
        P_ref=None,
        U_ref=None,
        boundary_conditions={
            "blowing_ratio": blowing_ratio,
            "T_IR_unit":     0.0,   # 0 = Celsius → convert to K before use
        },
        weight_data=1.0,
        weight_pde=0.0,     # no governing PDE for effectiveness; pure data fit
        weight_bc=1.0,
        weight_ic=0.0,
    )
