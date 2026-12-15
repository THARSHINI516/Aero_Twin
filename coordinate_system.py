"""
Coordinate system definitions and transformations for AeroTwin PINNs.

Each dataset uses a different coordinate system, confirmed by direct file
inspection:

  LS94        – 1-D/2-D:  S_mm (surface arc length from leading edge) [mm]
                           X_mm, Y_mm (blade profile, 2-D)
  IR_data     – 2-D norm: x/D (streamwise), y/D (spanwise) — normalised by D
  EEE-HPT     – 3-D cyl:  X_mm (axial), R_mm (radial), RT_mm = R·θ (circumf.)
                           Surface:  S_mm along blade arc from LOAD files

No transformations between coordinate systems are defined here, because the
datasets are geometrically incompatible (confirmed in gap analysis).  Any
attempt to map LS94 → EEE-HPT coordinates would require a geometric
registration that is not supported by the available data.

Provides:
  - CoordinateSystem  dataclass: documents axes, units, origin, dimensionality
  - scale_to_reference()       : non-dimensionalise coordinates by a length ref
  - celsius_to_kelvin()        : unit conversion confirmed needed for IR_data
  - density_from_ideal_gas()   : ρ = P / (R·T), R=287 confirmed from EEE-HPT.json
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── Coordinate system descriptor ─────────────────────────────────────────────

@dataclass(frozen=True)
class CoordinateSystem:
    """Documents the coordinate axes for one PINN problem.

    This is a descriptor only — it carries no data, only metadata about
    what the axes mean, their units, and what PINN dimensionality they imply.
    """

    name: str
    """Short identifier, e.g. 'ls94_surface', 'eee_hpt_surface'."""

    axes: Tuple[str, ...]
    """Ordered axis names as they appear in the data columns."""

    units: Dict[str, str]
    """axis_name → unit string."""

    origin_description: str
    """Human-readable origin definition."""

    dimensionality: int
    """Spatial dimension of the PINN problem (1, 2, or 3)."""

    coordinate_type: str
    """'cartesian' | 'cylindrical' | 'surface_arc' | 'normalised'."""

    is_time_dependent: bool = False
    """False for all current datasets — no transient data confirmed."""

    dataset_id: str = ""
    """Dataset this coordinate system belongs to."""

    notes: str = ""
    """Additional engineering notes."""


# ── Canonical coordinate systems (one per PINN configuration) ─────────────────

LS94_SURFACE = CoordinateSystem(
    name="ls94_surface",
    dataset_id="ls94",
    axes=("S_mm",),
    units={"S_mm": "mm"},
    origin_description="Leading edge of LS94 blade (arc length = 0 at LE)",
    dimensionality=1,
    coordinate_type="surface_arc",
    is_time_dependent=False,
    notes=(
        "1-D surface PINN along the blade arc length. "
        "Suction side and pressure side are separate coordinate series. "
        "No radial or spanwise dimension available in LS94."
    ),
)

EEE_HPT_SURFACE = CoordinateSystem(
    name="eee_hpt_surface",
    dataset_id="eee_hpt",
    axes=("S_mm", "R_mm"),
    units={"S_mm": "mm", "R_mm": "mm"},
    origin_description=(
        "S_mm: surface arc length along blade chord from leading edge. "
        "R_mm: radial position (% span, 33 discrete levels). "
        "Both from EEE-HPT LOAD files."
    ),
    dimensionality=2,
    coordinate_type="surface_arc",
    is_time_dependent=False,
    notes=(
        "2-D surface PINN. S encodes chordwise position (suction or pressure side). "
        "R encodes radial / spanwise position. "
        "X_mm and RT_mm are also available from LOAD files for geometric context. "
        "Justified as 2-D because LOAD data has 33 radial levels."
    ),
)

EEE_HPT_THROUGHFLOW = CoordinateSystem(
    name="eee_hpt_throughflow",
    dataset_id="eee_hpt",
    axes=("X_mm", "R_mm"),
    units={"X_mm": "mm", "R_mm": "mm"},
    origin_description=(
        "X_mm: absolute axial machine coordinate (6273–6450 mm). "
        "R_mm: absolute radial coordinate. "
        "From MIXEDAVG files: 41 axial planes × 33 radial positions."
    ),
    dimensionality=2,
    coordinate_type="cylindrical",
    is_time_dependent=False,
    notes=(
        "2.5-D PINN: circumferential variation is pitch-averaged out in MIXEDAVG. "
        "Justified because MIXEDAVG is a tangential mixed-average — the full "
        "circumferential 3-D field is not available without decoding binary files. "
        "41×33 = 1353 data points per blade row."
    ),
)

IR_EFFECTIVENESS = CoordinateSystem(
    name="ir_effectiveness",
    dataset_id="ir_data",
    axes=("x_over_D", "y_over_D"),
    units={"x_over_D": "dimensionless", "y_over_D": "dimensionless"},
    origin_description=(
        "Origin at the centre of the film-cooling hole. "
        "x/D positive downstream, y/D positive spanwise. "
        "D = hole diameter (value not in data files; needed for physical conversion)."
    ),
    dimensionality=2,
    coordinate_type="normalised",
    is_time_dependent=False,
    notes=(
        "2-D PINN on a flat-plate film-cooling geometry. "
        "Coordinates are already normalised; no length reference needed unless "
        "physical units are required. "
        "Temperature T_IR is in CELSIUS — must convert before PINN training."
    ),
)


# ── Coordinate utility functions ──────────────────────────────────────────────

def scale_to_reference(
    coords: np.ndarray,
    reference_length: float,
) -> np.ndarray:
    """Non-dimensionalise coordinate array by a reference length.

    Used to bring coordinates to O(1) range for PINN training stability.

    Args:
        coords:           (N, D) or (N,) array of coordinates in physical units.
        reference_length: Reference length in the same units as `coords`.
                          Must be positive.

    Returns:
        (N, D) array of dimensionless coordinates = coords / reference_length.

    Raises:
        ValueError: If reference_length is non-positive.
    """
    if reference_length <= 0.0:
        raise ValueError(
            f"reference_length must be positive; got {reference_length}."
        )
    return coords / reference_length


def celsius_to_kelvin(temperature_celsius: np.ndarray) -> np.ndarray:
    """Convert temperature from Celsius to Kelvin.

    Confirmed needed for IR_data: T_K = T_IR_celsius + 273.15.
    LS94 and EEE-HPT temperatures are already in Kelvin.

    Args:
        temperature_celsius: Array of temperature values in degrees Celsius.

    Returns:
        Array of temperature values in Kelvin.
    """
    return temperature_celsius + 273.15


def density_from_ideal_gas(
    pressure_pa: np.ndarray,
    temperature_k: np.ndarray,
    R_gas: float = 287.0,
) -> np.ndarray:
    """Compute density via the ideal gas law: ρ = P / (R · T).

    Gas constant R = 287.0 J/(kg·K) confirmed from EEE-HPT.json.
    Applicable for EEE-HPT with high confidence (R confirmed directly).
    Applicable for LS94 with caveat: R = 287.0 is assumed (air at ~340 K).

    Args:
        pressure_pa:    Static pressure in Pascals.
        temperature_k:  Static temperature in Kelvin.
        R_gas:          Specific gas constant in J/(kg·K).
                        Default 287.0 is confirmed for EEE-HPT.

    Returns:
        Density array in kg/m³.

    Raises:
        ValueError: If any temperature value is ≤ 0 K (non-physical).
    """
    if np.any(temperature_k <= 0.0):
        raise ValueError(
            "temperature_k must be strictly positive. "
            "Received values ≤ 0 K, which are non-physical."
        )
    if R_gas <= 0.0:
        raise ValueError(f"R_gas must be positive; got {R_gas}.")
    return pressure_pa / (R_gas * temperature_k)


def normalise_temperature(
    temperature_k: np.ndarray,
    T_ref: float,
) -> np.ndarray:
    """Non-dimensionalise temperature: θ = T / T_ref.

    For EEE-HPT use T_ref = 1587.17 K (inlet total temperature, confirmed).
    For LS94 use T_ref = T01 from the test-case header scalar.

    Args:
        temperature_k: Temperature array in Kelvin.
        T_ref:         Reference temperature in Kelvin. Must be positive.

    Returns:
        Dimensionless temperature array.
    """
    if T_ref <= 0.0:
        raise ValueError(f"T_ref must be positive; got {T_ref}.")
    return temperature_k / T_ref


def normalise_pressure(
    pressure_pa: np.ndarray,
    P_ref: float,
) -> np.ndarray:
    """Non-dimensionalise pressure: p* = P / P_ref.

    For EEE-HPT use P_ref = 1_257_400 Pa (inlet total pressure, confirmed).

    Args:
        pressure_pa: Pressure array in Pascals.
        P_ref:       Reference pressure in Pascals. Must be positive.

    Returns:
        Dimensionless pressure array.
    """
    if P_ref <= 0.0:
        raise ValueError(f"P_ref must be positive; got {P_ref}.")
    return pressure_pa / P_ref
