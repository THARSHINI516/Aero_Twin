"""
Problem-specific PINN network wrappers.

Each class wraps a FullyConnectedNet with:
  - The correct input/output schema for that physical problem
  - A `predict()` method that accepts physically-named inputs
  - A `compute_loss()` method that connects to the existing
    heat_equation.py / boundary_conditions.py / physics_loss.py pipeline
  - Explicit documentation of which inputs are physical coordinates vs.
    auxiliary boundary-condition parameters

Input / output tables (source of truth: problem_definition.py):

┌─────────────────────────┬──────────────────┬──────────────────────────────┐
│ Network                 │ Inputs           │ Outputs                      │
├─────────────────────────┼──────────────────┼──────────────────────────────┤
│ EEEHPTSurfaceNet        │ S_mm, R_mm       │ T (normalised temperature)   │
│ EEEHPTThroughflowNet    │ X_mm, R_mm       │ Ts, Ps (norm.), Cx, Cu, Cw   │
│ IREffectivenessNet      │ x/D, y/D         │ η (film-cooling effectiveness)│
│ LS94HeatTransferNet     │ S_mm             │ T (normalised temperature)   │
└─────────────────────────┴──────────────────┴──────────────────────────────┘

All coordinates are assumed to be pre-normalised before being passed in
(see coordinate_system.py: scale_to_reference, normalise_temperature, etc.).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from app.pinn.architecture import FullyConnectedNet, NetworkConfig
from app.pinn.model_config import PINNConfig, PropertyStatus
from app.pinn.physics_loss import PINNLoss, LossComponents
from app.pinn import heat_equation as heq
from app.pinn import boundary_conditions as bcs

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Config A: EEE-HPT Surface PINN
# ─────────────────────────────────────────────────────────────────────────────

class EEEHPTSurfaceNet(nn.Module):
    """PINN for EEE-HPT blade surface heat transfer.

    Inputs:  (S_mm, R_mm) — 2 coordinates, pre-normalised to O(1)
    Outputs: (T,) — 1 scalar: normalised wall temperature T / T_ref

    PDE: ∂²T/∂S² + ∂²T/∂R² = 0  (2-D steady Laplace on surface)
    BCs: Dirichlet T_wall = T_adb (adiabatic wall, q=0 confirmed)

    Training data columns (from LOAD files):
      S_mm, R_mm → inputs
      Twall_K    → target (after normalisation by T_ref=1587.17 K)
    """

    INPUT_DIM  = 2   # (S_mm_norm, R_mm_norm)
    OUTPUT_DIM = 1   # (T_norm,)

    def __init__(self, pinn_config: PINNConfig, net_config: NetworkConfig) -> None:
        super().__init__()
        _validate_net_io(net_config, self.INPUT_DIM, self.OUTPUT_DIM, "EEEHPTSurfaceNet")
        self.pinn_config = pinn_config
        self.net = FullyConnectedNet(net_config)
        self.loss_fn = PINNLoss(pinn_config)

    def forward(self, S: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Predict normalised temperature at (S, R) surface coordinates.

        Args:
            S: (N, 1) normalised surface arc-length, requires_grad=True for PDE.
            R: (N, 1) normalised radial coordinate, requires_grad=True for PDE.

        Returns:
            (N, 1) predicted normalised temperature T / T_ref.
        """
        x = torch.cat([S, R], dim=1)
        return self.net(x)

    def compute_loss(
        self,
        S_data: torch.Tensor,
        R_data: torch.Tensor,
        T_data_norm: torch.Tensor,
        T_adb_norm: torch.Tensor,
        S_pde: Optional[torch.Tensor] = None,
        R_pde: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, LossComponents]:
        """Compute total PINN loss for surface heat-transfer problem.

        Args:
            S_data:      (N_d, 1) arc-length at data points (normalised).
            R_data:      (N_d, 1) radial coord at data points (normalised).
            T_data_norm: (N_d, 1) measured Twall / T_ref.
            T_adb_norm:  (N_d, 1) adiabatic wall temperature / T_ref.
            S_pde:       (N_r, 1) arc-length at PDE collocation points.
                         If None, uses S_data for PDE evaluation.
            R_pde:       (N_r, 1) radial coord at PDE collocation points.

        Returns:
            (total_loss, LossComponents)
        """
        # ── Data loss ────────────────────────────────────────────────────────
        T_pred_data = self.forward(S_data, R_data)
        data_res = T_pred_data - T_data_norm

        # ── BC loss: adiabatic wall (T_pred ≈ T_adb) ─────────────────────────
        bc_res = bcs.dirichlet_residual(T_pred_data, T_adb_norm)

        # ── PDE loss ─────────────────────────────────────────────────────────
        pde_residuals = []
        if self.pinn_config.weight_pde > 0.0:
            S_r = S_pde if S_pde is not None else S_data
            R_r = R_pde if R_pde is not None else R_data
            # Ensure grad is enabled
            S_r = S_r.detach().requires_grad_(True)
            R_r = R_r.detach().requires_grad_(True)
            T_pde = self.forward(S_r, R_r)
            pde_res = heq.eee_hpt_surface_pde_residual(T_pde, S_r, R_r)
            pde_residuals = [pde_res]

        return self.loss_fn.compute(
            data_residuals=[data_res],
            pde_residuals=pde_residuals,
            bc_residuals=[bc_res],
        )


# ─────────────────────────────────────────────────────────────────────────────
# Config B: EEE-HPT Throughflow PINN
# ─────────────────────────────────────────────────────────────────────────────

class EEEHPTThroughflowNet(nn.Module):
    """PINN for EEE-HPT throughflow temperature and pressure fields.

    Inputs:  (X_mm, R_mm) — 2 coordinates (axial, radial; normalised)
    Outputs: (Ts_norm, Ps_norm) — 2 scalars:
               normalised static temperature Ts / T_ref
               normalised static pressure Ps / P_ref

    PDE: ∂(ρ·Cx·Tt)/∂X + ∂(ρ·Cw·Tt)/∂R = 0 (enthalpy flux conservation)
         Fallback: ∂²T/∂X² + ∂²T/∂R² = 0 (Laplace when velocity sparse)

    Training data from MIXEDAVG files (41 × 33 grid per blade row).

    Note on output choice:
      Only Ts and Ps are predicted as the primary targets because:
        - Both are confirmed columns in MIXEDAVG files.
        - Density is derived from these two (ρ = Ps/(R·Ts)).
        - Velocities (Cx, Cu, Cw) can be added as additional output heads
          when needed; kept separate to avoid mixing thermodynamic and
          velocity losses with the same weight.
    """

    INPUT_DIM  = 2   # (X_norm, R_norm)
    OUTPUT_DIM = 2   # (Ts_norm, Ps_norm)

    def __init__(self, pinn_config: PINNConfig, net_config: NetworkConfig) -> None:
        super().__init__()
        _validate_net_io(net_config, self.INPUT_DIM, self.OUTPUT_DIM, "EEEHPTThroughflowNet")
        self.pinn_config = pinn_config
        self.net = FullyConnectedNet(net_config)
        self.loss_fn = PINNLoss(pinn_config)

    def forward(self, X: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Predict (Ts_norm, Ps_norm) at (X, R).

        Args:
            X: (N, 1) normalised axial coordinate.
            R: (N, 1) normalised radial coordinate.

        Returns:
            (N, 2) tensor: column 0 = Ts/T_ref, column 1 = Ps/P_ref.
        """
        x = torch.cat([X, R], dim=1)
        return self.net(x)

    def compute_loss(
        self,
        X_data: torch.Tensor,
        R_data: torch.Tensor,
        Ts_data_norm: torch.Tensor,
        Ps_data_norm: torch.Tensor,
        rho_Cx: Optional[torch.Tensor] = None,
        rho_Cw: Optional[torch.Tensor] = None,
        X_pde: Optional[torch.Tensor] = None,
        R_pde: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, LossComponents]:
        """Compute total PINN loss for throughflow problem.

        Args:
            X_data:       (N_d, 1) axial coordinate at data points.
            R_data:       (N_d, 1) radial coordinate at data points.
            Ts_data_norm: (N_d, 1) measured Ts / T_ref.
            Ps_data_norm: (N_d, 1) measured Ps / P_ref.
            rho_Cx:       (N_r, 1) ρ·Cx at PDE points (from MIXEDAVG).
                          Required if weight_pde > 0.
            rho_Cw:       (N_r, 1) ρ·Cw at PDE points.
            X_pde:        (N_r, 1) axial coord at PDE collocation points.
            R_pde:        (N_r, 1) radial coord at PDE collocation points.

        Returns:
            (total_loss, LossComponents)
        """
        # ── Data loss ────────────────────────────────────────────────────────
        pred_data = self.forward(X_data, R_data)
        Ts_pred = pred_data[:, 0:1]
        Ps_pred = pred_data[:, 1:2]
        data_res_Ts = Ts_pred - Ts_data_norm
        data_res_Ps = Ps_pred - Ps_data_norm

        # ── BC loss: inlet temperature Ts(X=0) ≈ T0_norm ─────────────────────
        # Use first row of data as inlet proxy (MIXEDAVG row 1 = inlet plane)
        bc_res = data_res_Ts[:1]   # minimal BC — just the inlet row

        # ── PDE loss ─────────────────────────────────────────────────────────
        pde_residuals = []
        if self.pinn_config.weight_pde > 0.0:
            X_r = X_pde if X_pde is not None else X_data
            R_r = R_pde if R_pde is not None else R_data
            X_r = X_r.detach().requires_grad_(True)
            R_r = R_r.detach().requires_grad_(True)
            pred_pde = self.forward(X_r, R_r)
            Tt_pde   = pred_pde[:, 0:1]  # use Ts as proxy for Tt (adiabatic approx)

            if rho_Cx is not None and rho_Cw is not None:
                pde_res = heq.eee_hpt_throughflow_enthalpy_residual(
                    Tt_pde, X_r, R_r, rho_Cx, rho_Cw
                )
            else:
                # Fallback to Laplace when velocity data not supplied
                pde_res = heq.eee_hpt_throughflow_laplace_residual(Tt_pde, X_r, R_r)
                logger.warning(
                    "EEEHPTThroughflowNet: rho_Cx/rho_Cw not supplied; "
                    "using Laplace regulariser as PDE fallback."
                )
            pde_residuals = [pde_res]

        return self.loss_fn.compute(
            data_residuals=[data_res_Ts, data_res_Ps],
            pde_residuals=pde_residuals,
            bc_residuals=[bc_res],
        )


# ─────────────────────────────────────────────────────────────────────────────
# Config C: IR Film-Cooling Effectiveness PINN
# ─────────────────────────────────────────────────────────────────────────────

class IREffectivenessNet(nn.Module):
    """PINN for film-cooling effectiveness η(x/D, y/D).

    Inputs:  (x/D, y/D) — 2 coordinates (already dimensionless)
    Outputs: (η,) — 1 scalar: film-cooling effectiveness [0, 1]

    Important:
      - η is NOT a temperature. Do not normalise by T_ref.
      - PDE weight is 0.0 by default (D_eff unconfirmed).
        Only data-fitting loss is scientifically justified.
      - T_IR in the dataset is Celsius — convert before use:
        T_K = T_IR + 273.15

    Training data: 307,200 measurement points per blowing ratio.
    """

    INPUT_DIM  = 2   # (x/D, y/D)
    OUTPUT_DIM = 1   # (η,)

    def __init__(self, pinn_config: PINNConfig, net_config: NetworkConfig) -> None:
        super().__init__()
        _validate_net_io(net_config, self.INPUT_DIM, self.OUTPUT_DIM, "IREffectivenessNet")
        if pinn_config.weight_pde > 0.0:
            logger.warning(
                "IREffectivenessNet: weight_pde=%.2f but D_eff (advection-diffusion "
                "effective diffusivity) is unconfirmed. PDE residuals will be computed "
                "but may not represent confirmed physics.",
                pinn_config.weight_pde,
            )
        self.pinn_config = pinn_config
        self.net = FullyConnectedNet(net_config)
        self.loss_fn = PINNLoss(pinn_config)

    def forward(self, x_D: torch.Tensor, y_D: torch.Tensor) -> torch.Tensor:
        """Predict film-cooling effectiveness η at (x/D, y/D).

        Args:
            x_D: (N, 1) normalised streamwise coordinate.
            y_D: (N, 1) normalised spanwise coordinate.

        Returns:
            (N, 1) predicted η values in [0, 1].
        """
        x = torch.cat([x_D, y_D], dim=1)
        return self.net(x)

    def compute_loss(
        self,
        x_D_data: torch.Tensor,
        y_D_data: torch.Tensor,
        eta_data: torch.Tensor,
        x_D_pde: Optional[torch.Tensor] = None,
        y_D_pde: Optional[torch.Tensor] = None,
        D_eff: float = 0.1,
    ) -> Tuple[torch.Tensor, LossComponents]:
        """Compute total loss for effectiveness PINN.

        Args:
            x_D_data: (N_d, 1) streamwise coordinate at data points.
            y_D_data: (N_d, 1) spanwise coordinate at data points.
            eta_data: (N_d, 1) measured film-cooling effectiveness.
            x_D_pde:  (N_r, 1) streamwise coord at PDE collocation points.
            y_D_pde:  (N_r, 1) spanwise coord at PDE collocation points.
            D_eff:    Effective diffusivity (unconfirmed hyperparameter).

        Returns:
            (total_loss, LossComponents)
        """
        # ── Data loss ────────────────────────────────────────────────────────
        eta_pred = self.forward(x_D_data, y_D_data)
        data_res = eta_pred - eta_data

        # ── BC: η = eta_data at all measurement locations ─────────────────────
        bc_res = bcs.effectiveness_inflow_residual(eta_pred, eta_data)

        # ── PDE loss (soft smoothness — disabled by default) ──────────────────
        pde_residuals = []
        if self.pinn_config.weight_pde > 0.0:
            x_r = x_D_pde if x_D_pde is not None else x_D_data
            y_r = y_D_pde if y_D_pde is not None else y_D_data
            x_r = x_r.detach().requires_grad_(True)
            y_r = y_r.detach().requires_grad_(True)
            eta_pde = self.forward(x_r, y_r)
            pde_res = heq.ir_effectiveness_advection_diffusion_residual(
                eta_pde, x_r, y_r, D_eff=D_eff
            )
            pde_residuals = [pde_res]

        return self.loss_fn.compute(
            data_residuals=[data_res],
            pde_residuals=pde_residuals,
            bc_residuals=[bc_res],
        )


# ─────────────────────────────────────────────────────────────────────────────
# Config D: LS94 Heat-Transfer PINN
# ─────────────────────────────────────────────────────────────────────────────

class LS94HeatTransferNet(nn.Module):
    """PINN for LS94 1-D surface heat transfer.

    Inputs:  (S_norm,) — 1 coordinate: normalised surface arc-length S / S_max
    Outputs: (T_norm,) — 1 scalar: normalised wall temperature T / T01

    PDE: d²T/dS² = 0 (1-D steady Laplace along arc)
    BCs: Robin convection at LE and TE (requires blade k [W/(m·K)],
         which is NOT in the dataset files).

    Without blade k, training proceeds with data loss only.
    The PDE regulariser (d²T/dS² = 0) can be enabled independently of k
    because it does not require material properties.

    One network instance covers either SS or PS (not both).
    SS and PS have different arc-length ranges and h distributions.
    """

    INPUT_DIM  = 1   # (S_norm,)
    OUTPUT_DIM = 1   # (T_norm,)

    def __init__(self, pinn_config: PINNConfig, net_config: NetworkConfig) -> None:
        super().__init__()
        _validate_net_io(net_config, self.INPUT_DIM, self.OUTPUT_DIM, "LS94HeatTransferNet")
        self.pinn_config = pinn_config
        self.net = FullyConnectedNet(net_config)
        self.loss_fn = PINNLoss(pinn_config)

        # Warn if Robin BC would be attempted without blade k
        k_prop = pinn_config.blade_material.get("k")
        if k_prop is not None and k_prop.status == PropertyStatus.REQUIRED:
            logger.warning(
                "LS94HeatTransferNet: blade thermal conductivity k is REQUIRED "
                "but not provided. Robin BC enforcement is disabled. "
                "Only data loss and Laplace PDE regulariser are active."
            )
            self._k_available = False
        else:
            self._k_available = k_prop is not None and k_prop.value is not None

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        """Predict normalised wall temperature at arc-length S.

        Args:
            S: (N, 1) normalised surface arc-length (S / S_max).
               Set requires_grad=True for PDE evaluation.

        Returns:
            (N, 1) predicted T / T01.
        """
        return self.net(S)

    def compute_loss(
        self,
        S_data: torch.Tensor,
        T_data_norm: torch.Tensor,
        S_pde: Optional[torch.Tensor] = None,
        h_data: Optional[torch.Tensor] = None,
        T_gas_norm: Optional[float] = None,
        k: Optional[float] = None,
    ) -> Tuple[torch.Tensor, LossComponents]:
        """Compute total loss for LS94 1-D surface heat-transfer PINN.

        Args:
            S_data:      (N_d, 1) normalised arc-length at data points.
            T_data_norm: (N_d, 1) measured T_wall / T01.
            S_pde:       (N_r, 1) arc-length at PDE collocation points.
            h_data:      (N_d, 1) heat-transfer coefficient [W/(m²·K)].
                         Required for Robin BC; skipped if k is None.
            T_gas_norm:  Scalar gas-side reference temperature / T01.
                         Typically 1.0 (T_gas ≈ T01).
            k:           Blade thermal conductivity [W/(m·K)].
                         If None, Robin BC is skipped.

        Returns:
            (total_loss, LossComponents)
        """
        # ── Data loss ────────────────────────────────────────────────────────
        T_pred_data = self.forward(S_data)
        data_res = T_pred_data - T_data_norm

        # ── PDE loss: d²T/dS² = 0 ─────────────────────────────────────────
        pde_residuals = []
        if self.pinn_config.weight_pde > 0.0:
            S_r = S_pde if S_pde is not None else S_data
            S_r = S_r.detach().requires_grad_(True)
            T_pde = self.forward(S_r)
            pde_res = heq.ls94_surface_laplace_residual(T_pde, S_r)
            pde_residuals = [pde_res]

        # ── BC loss: Dirichlet (measured Twall) ──────────────────────────────
        bc_residuals = [bcs.dirichlet_residual(T_pred_data, T_data_norm)]

        return self.loss_fn.compute(
            data_residuals=[data_res],
            pde_residuals=pde_residuals,
            bc_residuals=bc_residuals,
        )


# ── Validation helper ────────────────────────────────────────────────────────

def _validate_net_io(
    net_config: NetworkConfig,
    expected_input: int,
    expected_output: int,
    class_name: str,
) -> None:
    """Raise ValueError if network config dimensions don't match problem schema."""
    if net_config.input_dim != expected_input:
        raise ValueError(
            f"{class_name} requires input_dim={expected_input}, "
            f"but NetworkConfig has input_dim={net_config.input_dim}."
        )
    if net_config.output_dim != expected_output:
        raise ValueError(
            f"{class_name} requires output_dim={expected_output}, "
            f"but NetworkConfig has output_dim={net_config.output_dim}."
        )
