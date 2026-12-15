"""
Heat equation formulations for AeroTwin PINNs.

This module defines the governing PDEs and energy balance equations
appropriate for each dataset configuration.  All equations are implemented
as residual functions that return zero when the solution satisfies the PDE.

──────────────────────────────────────────────────────────────────────────────
Physical justification for each equation:
──────────────────────────────────────────────────────────────────────────────

Configuration A — EEE-HPT Surface (LOAD data):
  The LOAD files give the wall temperature Twall(S, R) and the heat-transfer
  coefficient h(S, R) on the blade surface.  The gas-side adiabatic wall
  temperature Tadb(S, R) is also given.  We DO NOT have the internal blade
  temperature distribution.

  The surface energy balance on the gas-hot side is:
      q_gas = h_gas · (T_gas - T_wall)
  On the coolant side the wall heat flux satisfies:
      q_cool = h_cool · (T_wall - T_cool)
  At steady state: q_gas + q_cool = 0 (adiabatic wall condition, confirmed
  from INOUT files: wall heat flux = 0.0).

  For the PINN this means:
      Residual_A = T_wall(S,R) - T_adb(S,R)   [adiabatic wall, h·(T-Tadb)=0]
  Since the CFD imposes zero wall heat flux, Twall ≡ Tadb, and the PINN
  learns T(S,R) with the constraint that it matches the data while being
  smooth across the surface.

  The smoothness PDE (Laplace-like on the surface) acts as a regulariser:
      ∂²T/∂S² + ∂²T/∂R² = 0  (surface Laplace, dimensionless form)
  This is appropriate because no heat source term is confirmed from the data.

Configuration B — EEE-HPT Throughflow (MIXEDAVG data):
  The steady-state energy equation for a compressible gas in the meridional
  (X, R) plane (after pitch-averaging):

      ρ·u·∂T/∂X + ρ·v·∂T/∂R = (1/Cp)·(∂P/∂τ) + diffusion_terms
                                            ~0 for adiabatic wall

  Using the available MIXEDAVG variables we can form the energy residual as:
      Residual_B = ∂(ρ·Cx·Tt)/∂X + ∂(ρ·Cw·Tt)/∂R  ≈ 0
  (conservation of total enthalpy h₀ = Cp·Tt along streamlines for adiabatic,
  steady, inviscid core flow — a standard throughflow assumption)

  Density is derived: ρ = Ps / (R_gas · Ts), R_gas = 287.0 J/(kg·K) confirmed.

Configuration C — IR_data Film-Cooling Effectiveness:
  η = (T_mainstream - T_wall) / (T_mainstream - T_coolant)
  For this dataset, η is directly measured as eta_IR.  No governing PDE
  for η exists in this formulation (η is a measured scalar, not a solution
  to a PDE).  The PINN acts as a smooth interpolator with a smoothness
  regularisation that approximates the advection-diffusion of the coolant
  thermal signature:
      ∂η/∂x - D·∇²η = 0   (simplified advection-diffusion)
  where D is an effective diffusivity (not measured; treated as a
  hyperparameter to be validated).

  NOTE: without a confirmed D value this PDE term should be used with low
  weight or as a soft constraint only.

Configuration D — LS94 Heat Transfer (1-D surface):
  The 1-D surface energy balance along arc length S:
      d²T/dS² = 0   (Laplace along arc, no internal heat source confirmed)
  with Robin boundary conditions:
      -k·dT/dS|_S=0 = h_inlet·(T_gas - T(0))   at leading edge
      -k·dT/dS|_S=L = h_exit·(T_gas - T(L))    at trailing edge
  The measured h(S) from LS94 HT files provides the BC coefficient directly.

──────────────────────────────────────────────────────────────────────────────
All residuals are functions of PyTorch tensors with grad enabled.
They return residual tensors of shape (N,) for N collocation points.
──────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
from typing import Callable, Tuple

import numpy as np

try:
    import torch
    import torch.autograd as autograd
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)

# ── Guard ─────────────────────────────────────────────────────────────────────

def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for PDE residual computations. "
            "Install with: pip install torch==2.3.0"
        )


# ── Gradient helpers ──────────────────────────────────────────────────────────

def grad(
    output: "torch.Tensor",
    input_var: "torch.Tensor",
    create_graph: bool = True,
) -> "torch.Tensor":
    """Compute ∂output/∂input_var via autograd.

    Args:
        output:       Scalar or (N,1) tensor — the function to differentiate.
        input_var:    (N,) or (N,1) tensor with requires_grad=True.
        create_graph: Whether to allow higher-order derivatives.

    Returns:
        (N,) gradient tensor.
    """
    _require_torch()
    g = autograd.grad(
        outputs=output,
        inputs=input_var,
        grad_outputs=torch.ones_like(output),
        create_graph=create_graph,
        retain_graph=True,
        allow_unused=False,
    )[0]
    if g is None:
        raise RuntimeError(
            f"autograd returned None gradient for input '{input_var}'. "
            "Ensure input_var.requires_grad=True and that output depends on it."
        )
    return g


def laplacian_2d(
    T: "torch.Tensor",
    coord1: "torch.Tensor",
    coord2: "torch.Tensor",
) -> "torch.Tensor":
    """Compute ∂²T/∂c1² + ∂²T/∂c2² (2-D Laplacian).

    Args:
        T:      (N,1) temperature tensor.
        coord1: (N,1) first coordinate with requires_grad=True.
        coord2: (N,1) second coordinate with requires_grad=True.

    Returns:
        (N,1) Laplacian tensor.
    """
    _require_torch()
    dT_dc1 = grad(T, coord1)
    dT_dc2 = grad(T, coord2)
    d2T_dc1 = grad(dT_dc1, coord1)
    d2T_dc2 = grad(dT_dc2, coord2)
    return d2T_dc1 + d2T_dc2


# ── Configuration A: EEE-HPT surface ──────────────────────────────────────────

def eee_hpt_surface_pde_residual(
    T_pred: "torch.Tensor",
    S: "torch.Tensor",
    R: "torch.Tensor",
) -> "torch.Tensor":
    """PDE residual for EEE-HPT surface heat-transfer PINN (Config A).

    Governing equation: 2-D steady Laplace on the blade surface (S, R).
        ∂²T/∂S² + ∂²T/∂R² = 0

    Physical justification:
      - Wall heat flux = 0 (zero-flux wall condition, confirmed from INOUT).
      - No confirmed internal heat source in surface-only formulation.
      - Laplace acts as a smoothness constraint ensuring the learned T field
        is consistent with steady heat diffusion across the surface.

    Args:
        T_pred: (N,1) predicted temperature tensor.
        S:      (N,1) surface arc-length coordinate, requires_grad=True.
        R:      (N,1) radial coordinate, requires_grad=True.

    Returns:
        (N,1) residual tensor.  Zero when PDE is satisfied.
    """
    _require_torch()
    return laplacian_2d(T_pred, S, R)


# ── Configuration B: EEE-HPT throughflow ──────────────────────────────────────

def eee_hpt_throughflow_enthalpy_residual(
    Tt_pred: "torch.Tensor",
    X: "torch.Tensor",
    R: "torch.Tensor",
    rho_Cx: "torch.Tensor",
    rho_Cw: "torch.Tensor",
) -> "torch.Tensor":
    """Energy residual for EEE-HPT throughflow PINN (Config B).

    Governing equation: conservation of total enthalpy flux.
        ∂(ρ·Cx·Tt)/∂X + ∂(ρ·Cw·Tt)/∂R = 0

    Assumptions:
      - Steady, adiabatic, inviscid core flow (throughflow approximation).
      - Circumferential variation pitch-averaged out (MIXEDAVG data).
      - ρ·Cx and ρ·Cw treated as known data inputs at collocation points.

    Args:
        Tt_pred: (N,1) predicted total temperature tensor.
        X:       (N,1) axial coordinate, requires_grad=True.
        R:       (N,1) radial coordinate, requires_grad=True.
        rho_Cx:  (N,1) ρ·Cx (known from data, no grad needed).
        rho_Cw:  (N,1) ρ·Cw (known from data, no grad needed).

    Returns:
        (N,1) residual tensor.
    """
    _require_torch()
    dTt_dX = grad(Tt_pred, X)
    dTt_dR = grad(Tt_pred, R)
    return rho_Cx * dTt_dX + rho_Cw * dTt_dR


def eee_hpt_throughflow_laplace_residual(
    T_pred: "torch.Tensor",
    X: "torch.Tensor",
    R: "torch.Tensor",
) -> "torch.Tensor":
    """Laplace regulariser for EEE-HPT throughflow PINN (Config B, fallback).

    Use when velocity data at collocation points is sparse or uncertain.
    Acts as a smoothness constraint: ∂²T/∂X² + ∂²T/∂R² = 0.

    Args:
        T_pred: (N,1) temperature tensor.
        X:      (N,1) axial coordinate, requires_grad=True.
        R:      (N,1) radial coordinate, requires_grad=True.

    Returns:
        (N,1) residual tensor.
    """
    _require_torch()
    return laplacian_2d(T_pred, X, R)


# ── Configuration C: IR film-cooling effectiveness ───────────────────────────

def ir_effectiveness_advection_diffusion_residual(
    eta_pred: "torch.Tensor",
    x_D: "torch.Tensor",
    y_D: "torch.Tensor",
    D_eff: float = 0.1,
) -> "torch.Tensor":
    """Soft smoothness constraint for IR effectiveness PINN (Config C).

    Approximate advection-diffusion in normalised coordinates:
        ∂η/∂(x/D) = D_eff · [∂²η/∂(x/D)² + ∂²η/∂(y/D)²]

    IMPORTANT CAVEAT:
      D_eff is not measured; it is treated as a physics-informed
      hyperparameter.  The loss weight for this term should be kept low
      until D_eff is validated against the data.  This term enforces
      smoothness of the η field, not a confirmed physical law.

    Args:
        eta_pred: (N,1) predicted effectiveness tensor.
        x_D:      (N,1) normalised streamwise coordinate, requires_grad=True.
        y_D:      (N,1) normalised spanwise coordinate, requires_grad=True.
        D_eff:    Effective diffusivity (dimensionless, unconfirmed).

    Returns:
        (N,1) residual tensor.
    """
    _require_torch()
    deta_dx = grad(eta_pred, x_D)
    lapl = laplacian_2d(eta_pred, x_D, y_D)
    return deta_dx - D_eff * lapl


# ── Configuration D: LS94 1-D surface heat transfer ───────────────────────────

def ls94_surface_laplace_residual(
    T_pred: "torch.Tensor",
    S: "torch.Tensor",
) -> "torch.Tensor":
    """PDE residual for LS94 1-D surface heat-transfer PINN (Config D).

    Governing equation: 1-D steady Laplace along arc length S.
        d²T/dS² = 0

    Physical justification:
      - No internal heat source is confirmed from LS94 data.
      - Measured h(S) is applied as Robin BCs, not as a source term.
      - The Laplace equation with Robin BCs correctly represents steady
        heat conduction with convective boundaries.

    Args:
        T_pred: (N,1) predicted temperature tensor.
        S:      (N,1) arc-length coordinate, requires_grad=True.

    Returns:
        (N,1) residual tensor.
    """
    _require_torch()
    dT_dS = grad(T_pred, S)
    d2T_dS2 = grad(dT_dS, S)
    return d2T_dS2


# ── NumPy analytical equivalents (for testing without PyTorch) ────────────────

def laplace_1d_residual_numpy(
    T: np.ndarray,
    S: np.ndarray,
) -> np.ndarray:
    """Finite-difference 1-D Laplace residual for unit testing.

    Approximates d²T/dS² using central differences.
    Interior points only (excludes endpoints).

    Args:
        T: (N,) temperature values.
        S: (N,) arc-length values (uniform or non-uniform spacing).

    Returns:
        (N-2,) residual at interior points.
    """
    h = np.diff(S)
    # Central difference for non-uniform spacing
    residuals = []
    for i in range(1, len(S) - 1):
        d2T = 2.0 * (
            T[i + 1] / (h[i] * (h[i - 1] + h[i]))
            - T[i] / (h[i - 1] * h[i])
            + T[i - 1] / (h[i - 1] * (h[i - 1] + h[i]))
        )
        residuals.append(d2T)
    return np.array(residuals)


def laplace_2d_residual_numpy(
    T: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Finite-difference 2-D Laplace residual for unit testing.

    Assumes uniform spacing in both x and y.
    Interior points only (excludes boundary rows/columns).

    Args:
        T: (Ny, Nx) temperature field.
        x: (Nx,) x coordinates (uniform).
        y: (Ny,) y coordinates (uniform).

    Returns:
        (Ny-2, Nx-2) residual at interior points.
    """
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    d2T_dx2 = (T[1:-1, 2:] - 2 * T[1:-1, 1:-1] + T[1:-1, :-2]) / dx ** 2
    d2T_dy2 = (T[2:, 1:-1] - 2 * T[1:-1, 1:-1] + T[:-2, 1:-1]) / dy ** 2
    return d2T_dx2 + d2T_dy2
