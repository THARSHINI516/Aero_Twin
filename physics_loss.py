"""
Physics-informed loss function assembler for AeroTwin PINNs.

Combines four loss components:
  L_total = w_data·L_data + w_pde·L_pde + w_bc·L_bc + w_ic·L_ic

where w_ic = 0 for all current problems (steady-state only).

──────────────────────────────────────────────────────────────────────────────
Mathematical definitions:
──────────────────────────────────────────────────────────────────────────────

  L_data  = (1/N_d) · Σ_i ||T_pred(x_i) - T_data(x_i)||²
            Mean squared error between PINN output and dataset measurements.

  L_pde   = (1/N_r) · Σ_j ||R(T_pred(x_j), x_j)||²
            Mean squared PDE residual at collocation points x_j.
            R is the governing equation residual (from heat_equation.py).

  L_bc    = (1/N_b) · Σ_k ||BC_residual(T_pred(x_k), x_k)||²
            Mean squared boundary condition residual at boundary points.
            Multiple BC terms can be summed with individual sub-weights.

  L_ic    = 0 (not applicable — all problems are steady-state)

  L_total = w_data·L_data + w_pde·L_pde + w_bc·L_bc

Default weights from PINNConfig:
  w_data = 1.0  — data fidelity
  w_pde  = 1.0  — PDE residual (physics constraint)
  w_bc   = 10.0 — boundary conditions (higher weight for hard enforcement)
  w_ic   = 0.0  — initial conditions (disabled)

──────────────────────────────────────────────────────────────────────────────
All torch operations use MSE (mean, not sum) to make loss values scale-
independent of collocation point count.
──────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from app.pinn.model_config import PINNConfig

logger = logging.getLogger(__name__)


# ── Loss component result container ──────────────────────────────────────────

@dataclass
class LossComponents:
    """Stores individual loss values before aggregation.

    All values are floats (detached from the computation graph).
    Use these for logging and monitoring, not for backprop.
    """
    loss_data:  float = 0.0
    loss_pde:   float = 0.0
    loss_bc:    float = 0.0
    loss_ic:    float = 0.0
    loss_total: float = 0.0
    extras: Dict[str, float] = field(default_factory=dict)
    """Named sub-components, e.g. {'bc_dirichlet': 0.01, 'bc_neumann': 0.002}."""

    def to_dict(self) -> Dict[str, float]:
        return {
            "loss_data":  self.loss_data,
            "loss_pde":   self.loss_pde,
            "loss_bc":    self.loss_bc,
            "loss_ic":    self.loss_ic,
            "loss_total": self.loss_total,
            **{f"extra_{k}": v for k, v in self.extras.items()},
        }


# ── MSE helper ────────────────────────────────────────────────────────────────

def mse(residual: "torch.Tensor") -> "torch.Tensor":
    """Mean squared residual: (1/N) · Σ r_i²."""
    return torch.mean(residual ** 2)


# ── Core loss assembler ───────────────────────────────────────────────────────

class PINNLoss:
    """Assembles the total PINN loss from individual components.

    Usage:
        loss_fn = PINNLoss(config)
        total, components = loss_fn.compute(
            data_residuals=[...],
            pde_residuals=[...],
            bc_residuals=[...],
        )
        total.backward()

    All residual tensors must be (N, 1) or (N,) PyTorch tensors.
    """

    def __init__(self, config: PINNConfig) -> None:
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for PINNLoss.")
        self.config = config
        self.w_data = config.weight_data
        self.w_pde  = config.weight_pde
        self.w_bc   = config.weight_bc
        self.w_ic   = config.weight_ic

        if self.w_ic > 0.0:
            logger.warning(
                "weight_ic=%.2f set for problem '%s', but no transient data is "
                "confirmed in any dataset. IC loss will be non-zero only if "
                "IC residuals are explicitly supplied.",
                self.w_ic, config.problem_id,
            )

    def compute(
        self,
        data_residuals: Optional[List["torch.Tensor"]] = None,
        pde_residuals:  Optional[List["torch.Tensor"]] = None,
        bc_residuals:   Optional[List["torch.Tensor"]] = None,
        ic_residuals:   Optional[List["torch.Tensor"]] = None,
        bc_sub_weights: Optional[List[float]] = None,
    ) -> Tuple["torch.Tensor", LossComponents]:
        """Compute total PINN loss.

        Args:
            data_residuals:  List of (N,1) tensors for data-fitting loss.
            pde_residuals:   List of (N,1) tensors for PDE residual loss.
            bc_residuals:    List of (N,1) tensors for BC loss terms.
            ic_residuals:    List of (N,1) tensors for IC loss (should be []).
            bc_sub_weights:  Optional per-BC weight list (must match len(bc_residuals)).

        Returns:
            (total_loss_tensor, LossComponents_dataclass)
        """
        L_data = self._sum_mse(data_residuals)
        L_pde  = self._sum_mse(pde_residuals)
        L_bc   = self._weighted_bc_mse(bc_residuals, bc_sub_weights)
        L_ic   = self._sum_mse(ic_residuals)

        total = (
            self.w_data * L_data
            + self.w_pde  * L_pde
            + self.w_bc   * L_bc
            + self.w_ic   * L_ic
        )

        components = LossComponents(
            loss_data  = float(L_data.item()),
            loss_pde   = float(L_pde.item()),
            loss_bc    = float(L_bc.item()),
            loss_ic    = float(L_ic.item()),
            loss_total = float(total.item()),
        )

        return total, components

    @staticmethod
    def _sum_mse(
        residuals: Optional[List["torch.Tensor"]],
    ) -> "torch.Tensor":
        """Return the mean MSE across a list of residual tensors."""
        if not residuals:
            return torch.zeros(1, requires_grad=False)
        mse_values = torch.stack([mse(r) for r in residuals])
        return torch.mean(mse_values)

    @staticmethod
    def _weighted_bc_mse(
        residuals: Optional[List["torch.Tensor"]],
        weights:   Optional[List[float]],
    ) -> "torch.Tensor":
        """Return weighted mean of BC residual MSEs."""
        if not residuals:
            return torch.zeros(1, requires_grad=False)
        if weights is None:
            weights = [1.0] * len(residuals)
        if len(weights) != len(residuals):
            raise ValueError(
                f"bc_sub_weights length {len(weights)} must match "
                f"bc_residuals length {len(residuals)}."
            )
        total_w = sum(weights)
        if total_w == 0.0:
            raise ValueError("Sum of bc_sub_weights must be positive.")
        weighted = sum(w * mse(r) for w, r in zip(weights, residuals))
        return weighted / total_w


# ── NumPy loss functions (for testing without PyTorch) ───────────────────────

def data_loss_numpy(
    T_pred: np.ndarray,
    T_data: np.ndarray,
) -> float:
    """Data fitting loss: MSE between prediction and measurements.

    L_data = (1/N) · Σ (T_pred - T_data)²

    Args:
        T_pred: (N,) predicted values.
        T_data: (N,) measured values.

    Returns:
        Scalar MSE loss.
    """
    return float(np.mean((T_pred - T_data) ** 2))


def pde_loss_numpy(
    pde_residuals: np.ndarray,
) -> float:
    """PDE residual loss: MSE of governing equation residuals.

    L_pde = (1/N) · Σ R(x_i)²

    Args:
        pde_residuals: (N,) PDE residual values at collocation points.

    Returns:
        Scalar MSE of residuals.
    """
    return float(np.mean(pde_residuals ** 2))


def bc_loss_numpy(
    bc_residuals: np.ndarray,
) -> float:
    """Boundary condition loss: MSE of BC residuals.

    L_bc = (1/N_b) · Σ BC_residual(x_k)²

    Args:
        bc_residuals: (N_b,) BC residual values at boundary points.

    Returns:
        Scalar MSE of BC residuals.
    """
    return float(np.mean(bc_residuals ** 2))


def total_loss_numpy(
    T_pred: np.ndarray,
    T_data: np.ndarray,
    pde_residuals: np.ndarray,
    bc_residuals: np.ndarray,
    weight_data: float = 1.0,
    weight_pde:  float = 1.0,
    weight_bc:   float = 10.0,
) -> Tuple[float, LossComponents]:
    """Compute total PINN loss using NumPy (for testing).

    L_total = w_data·L_data + w_pde·L_pde + w_bc·L_bc

    Args:
        T_pred:        (N_d,) predictions at data points.
        T_data:        (N_d,) measured values.
        pde_residuals: (N_r,) PDE residuals at collocation points.
        bc_residuals:  (N_b,) BC residuals at boundary points.
        weight_data:   Weight for data loss.
        weight_pde:    Weight for PDE loss.
        weight_bc:     Weight for BC loss.

    Returns:
        (total_loss, LossComponents)
    """
    L_data = data_loss_numpy(T_pred, T_data)
    L_pde  = pde_loss_numpy(pde_residuals)
    L_bc   = bc_loss_numpy(bc_residuals)
    L_total = weight_data * L_data + weight_pde * L_pde + weight_bc * L_bc
    return L_total, LossComponents(
        loss_data=L_data,
        loss_pde=L_pde,
        loss_bc=L_bc,
        loss_ic=0.0,
        loss_total=L_total,
    )
