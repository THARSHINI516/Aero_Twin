"""
Boundary condition implementations for AeroTwin PINNs.

Each BC is a residual function that returns zero when the boundary condition
is satisfied by the network prediction.

Boundary conditions confirmed from actual dataset files:
  EEE-HPT:
    - Dirichlet T: Twall(S,R) values from LOAD files   [K, confirmed]
    - Neumann flux: q_wall = 0 (zero heat flux wall)    [confirmed from INOUT]
    - Robin convection: q = h·(T - T_adb)               [h from LOAD files]
    - Inlet: T0 = 1587.17 K, P0 = 1257.4 kN/m²         [confirmed]

  LS94:
    - Robin convection: -k·dT/dS = h·(T_gas - T)       [h from HT files]
    - Measured Twall at each S location                  [Tw_in from HT files]
    - Inlet T01 (total temperature) per test case        [from header scalars]

  IR_data:
    - Dirichlet effectiveness at inflow boundary         [eta from DAT files]
    - T_IR in Celsius — must convert before use          [confirmed from files]

No BC values are invented.  Where a BC value is unknown (e.g. blade material k),
the residual is defined but requires the caller to supply the value.
"""

from __future__ import annotations

import logging

import numpy as np

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)


# ── Dirichlet BC ──────────────────────────────────────────────────────────────

def dirichlet_residual(
    T_pred: "torch.Tensor",
    T_data: "torch.Tensor",
) -> "torch.Tensor":
    """Dirichlet (prescribed value) BC residual.

        R_D = T_pred - T_data

    Used when the wall temperature is directly measured/given.
    For EEE-HPT: T_data = Twall_K from LOAD files.
    For LS94:    T_data = Tw_in_K from heat-transfer files.

    Args:
        T_pred: (N,1) predicted temperature at boundary points.
        T_data: (N,1) observed/prescribed temperature (Kelvin).

    Returns:
        (N,1) residual tensor.
    """
    return T_pred - T_data


# ── Neumann BC (zero heat flux) ───────────────────────────────────────────────

def neumann_zero_flux_residual(
    T_pred: "torch.Tensor",
    coord: "torch.Tensor",
) -> "torch.Tensor":
    """Zero-flux Neumann BC residual: ∂T/∂n = 0.

    Confirmed for EEE-HPT: wall heat flux = 0.0 (from INOUT file).
    This means the normal gradient of temperature at the wall is zero in
    the CFD formulation (adiabatic wall condition).

    Args:
        T_pred: (N,1) predicted temperature.
        coord:  (N,1) normal coordinate at boundary, requires_grad=True.

    Returns:
        (N,1) residual tensor = ∂T/∂coord.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch required for autograd-based BC residuals.")
    import torch.autograd as autograd

    dT_dn = autograd.grad(
        T_pred, coord,
        grad_outputs=torch.ones_like(T_pred),
        create_graph=True,
        retain_graph=True,
    )[0]
    return dT_dn


# ── Robin BC (convective heat transfer) ───────────────────────────────────────

def robin_convection_residual(
    T_pred: "torch.Tensor",
    h: "torch.Tensor",
    T_reference: "torch.Tensor",
    k: float,
    coord: "torch.Tensor",
    sign: float = -1.0,
) -> "torch.Tensor":
    """Robin convection BC residual.

        R_Robin = sign · k · ∂T/∂n - h · (T_reference - T_pred)

    Represents: -k·∂T/∂n = h·(T_reference - T_wall)
    where n is the outward normal from the solid domain.

    For LS94 heat-transfer PINN:
      - h comes from h_Wm2K_ss / h_Wm2K_ps (measured, W/m²·K)
      - T_reference = T_gas (inlet total temperature T01, K)
      - k = blade thermal conductivity (REQUIRED, not in files)

    For EEE-HPT surface PINN:
      - h comes from Htc column of LOAD files
      - T_reference = Tadb_K (adiabatic wall temperature, from LOAD files)
      - k = blade thermal conductivity (REQUIRED, not in files)

    IMPORTANT: k is NOT available from any dataset file.  If k is None or 0,
    this residual cannot be used for solid-conduction BCs.  For surface-only
    PINNs where T_wall is directly measured, use dirichlet_residual() instead.

    Args:
        T_pred:      (N,1) predicted temperature.
        h:           (N,1) heat-transfer coefficient in W/(m²·K).
        T_reference: (N,1) gas-side reference temperature in K.
        k:           Blade thermal conductivity in W/(m·K).  REQUIRED.
        coord:       (N,1) normal coordinate, requires_grad=True.
        sign:        +1 or -1 depending on normal direction convention.

    Returns:
        (N,1) residual tensor.

    Raises:
        ValueError: If k == 0.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch required for autograd-based BC residuals.")
    import torch.autograd as autograd

    if k == 0.0:
        raise ValueError(
            "Blade thermal conductivity k=0 is non-physical. "
            "Provide the confirmed blade material k value."
        )
    dT_dn = autograd.grad(
        T_pred, coord,
        grad_outputs=torch.ones_like(T_pred),
        create_graph=True,
        retain_graph=True,
    )[0]
    return sign * k * dT_dn - h * (T_reference - T_pred)


def robin_convection_residual_numpy(
    T: np.ndarray,
    h: np.ndarray,
    T_reference: float,
    k: float,
    dT_dn: np.ndarray,
    sign: float = -1.0,
) -> np.ndarray:
    """NumPy version of Robin BC for unit testing.

    Args:
        T:           (N,) temperature values at boundary.
        h:           (N,) heat-transfer coefficients W/(m²·K).
        T_reference: Reference gas temperature in K.
        k:           Thermal conductivity W/(m·K).
        dT_dn:       (N,) normal gradient of T (computed externally).
        sign:        Normal direction sign.

    Returns:
        (N,) residual array.
    """
    return sign * k * dT_dn - h * (T_reference - T)


# ── Inlet / outlet BCs (confirmed scalar values) ─────────────────────────────

def inlet_temperature_residual(
    T_pred_inlet: "torch.Tensor",
    T0_K: float,
) -> "torch.Tensor":
    """Dirichlet BC at the inlet: T(x_inlet) = T0.

    EEE-HPT: T0 = 1587.17 K (confirmed from EEE-HPT-0.INOUT).
    LS94: T0 = T01 from each test-case header scalar.

    Args:
        T_pred_inlet: (N,1) predicted temperature at inlet collocation points.
        T0_K:         Inlet total temperature in Kelvin.

    Returns:
        (N,1) residual tensor.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch required.")
    import torch
    T0_tensor = torch.full_like(T_pred_inlet, T0_K)
    return T_pred_inlet - T0_tensor


def adiabatic_wall_residual(
    T_pred: "torch.Tensor",
    T_adb: "torch.Tensor",
) -> "torch.Tensor":
    """Adiabatic wall BC residual: T_wall = T_adb.

    For EEE-HPT LOAD files: Tadb_K is directly available as a data column.
    The zero-flux wall condition means T_wall must equal T_adb.

    Args:
        T_pred: (N,1) predicted wall temperature.
        T_adb:  (N,1) adiabatic wall temperature from LOAD file data.

    Returns:
        (N,1) residual tensor.
    """
    return T_pred - T_adb


# ── Film-cooling effectiveness BC ─────────────────────────────────────────────

def effectiveness_inflow_residual(
    eta_pred: "torch.Tensor",
    eta_data: "torch.Tensor",
) -> "torch.Tensor":
    """Effectiveness Dirichlet BC: η_pred = η_data at measured locations.

    For IR_data: eta_IR from the DAT files.
    Dimensionless [0, 1]. No unit conversion needed.

    Args:
        eta_pred: (N,1) predicted film-cooling effectiveness.
        eta_data: (N,1) measured eta_IR (dimensionless).

    Returns:
        (N,1) residual tensor.
    """
    return eta_pred - eta_data


# ── Celsius to Kelvin conversion (required for IR_data) ───────────────────────

def convert_T_IR_to_kelvin(T_celsius: np.ndarray) -> np.ndarray:
    """Convert IR_data T_IR from Celsius to Kelvin.

    Confirmed needed: T_IR range is 71–74°C (icebath experiment).
    T_K = T_IR + 273.15

    Args:
        T_celsius: Array of temperatures in degrees Celsius.

    Returns:
        Array of temperatures in Kelvin.
    """
    return T_celsius + 273.15
