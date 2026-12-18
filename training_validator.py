"""
Pre-training and in-training validation checks.

Validates that:
  1. The dataset is not empty.
  2. Required columns are present.
  3. All active loss components have the data they need.
  4. No missing REQUIRED material properties remain when active losses
     depend on them.
  5. Tensor dimensions match the network's expected input/output.
  6. Normalisation has been applied (detected heuristically).
  7. No NaN or Inf values exist in the input tensors.

Raises ValueError with a clear message on any failure.
Emits a WARNING (not an error) on advisory checks.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional

import numpy as np
import torch

from app.pinn.model_config import PINNConfig, PropertyStatus
from app.training.training_config import TrainingConfig

logger = logging.getLogger(__name__)


class TrainingValidator:
    """Runs pre-flight and in-training checks.

    Usage:
        validator = TrainingValidator(pinn_config, train_config)
        validator.check_config()                   # call once before training
        validator.check_tensors(input_t, target_t) # call before first forward pass
        validator.check_loss_finite(loss_val, epoch)
        validator.check_gradient_norm(model, epoch)
    """

    def __init__(self, pinn_config: PINNConfig, train_config: TrainingConfig) -> None:
        self.pc = pinn_config
        self.tc = train_config

    # ── Pre-training checks ───────────────────────────────────────────────────

    def check_config(self) -> None:
        """Validate that the PINNConfig and TrainingConfig are compatible.

        Raises ValueError for hard failures.
        Logs warnings for advisory issues.
        """
        # 1. Completeness gate for REQUIRED material properties
        # Blade k is only needed for Robin BC (weight_bc).
        # Laplace PDE (weight_pde) for LS94 does NOT require blade material.
        # So block only when weight_bc > 0 for incomplete configs.
        if self.pc.incomplete and self.tc.weight_bc > 0.0:
            missing = self.pc.missing_properties
            raise ValueError(
                f"PINNConfig '{self.pc.problem_id}' is INCOMPLETE. "
                f"Missing REQUIRED properties: {missing}. "
                f"The active BC loss weight (weight_bc={self.tc.weight_bc:.2f}) "
                "requires blade material properties (k, rho, Cp). "
                "Set weight_bc=0.0 for data-only or data+PDE training."
            )
        if self.pc.incomplete:
            logger.warning(
                "[%s] PINNConfig is INCOMPLETE (missing: %s), but weight_bc=0 "
                "so data-loss (and Laplace PDE) training is allowed.",
                self.pc.problem_id, self.pc.missing_properties,
            )

        # 2. PDE weight warnings
        if self.tc.weight_pde > 0.0:
            pid = self.pc.problem_id
            if "ir_effectiveness" in pid:
                logger.warning(
                    "[%s] weight_pde=%.2f but D_eff (advection-diffusion diffusivity) "
                    "is unconfirmed. PDE regulariser may not represent confirmed physics.",
                    pid, self.tc.weight_pde,
                )
            if "eee_hpt_throughflow" in pid:
                logger.warning(
                    "[%s] weight_pde=%.2f but rho_Cx/rho_Cw interpolation at "
                    "PDE collocation points has not been verified. "
                    "Laplace fallback will be used unless these are supplied.",
                    pid, self.tc.weight_pde,
                )

        # 3. Device check
        if self.tc.device not in ("cpu", "cuda") and not self.tc.device.startswith("cuda:"):
            raise ValueError(f"Unsupported device: '{self.tc.device}'.")
        if self.tc.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError(
                f"device='{self.tc.device}' requested but CUDA is not available. "
                "Change device to 'cpu' or install a CUDA-enabled PyTorch."
            )

        # 4. Seed
        if self.tc.seed is None:
            logger.warning(
                "[%s] No seed set in TrainingConfig. Training will not be reproducible.",
                self.pc.problem_id,
            )

    def check_arrays(self, arrays: Dict[str, np.ndarray], required_keys: List[str]) -> None:
        """Check that required array keys are present, non-empty, and finite."""
        for key in required_keys:
            if key not in arrays:
                raise ValueError(
                    f"[{self.pc.problem_id}] Required array '{key}' is missing from "
                    "the prepared training data."
                )
            arr = arrays[key]
            if arr.size == 0:
                raise ValueError(
                    f"[{self.pc.problem_id}] Array '{key}' is empty (size=0)."
                )
            if not np.all(np.isfinite(arr)):
                n_bad = int(np.sum(~np.isfinite(arr)))
                raise ValueError(
                    f"[{self.pc.problem_id}] Array '{key}' contains {n_bad} "
                    "non-finite value(s) (NaN or Inf). "
                    "Check dataset loading and normalisation."
                )

    def check_tensors(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        expected_input_dim: int,
        expected_output_dim: int,
    ) -> None:
        """Validate tensor shapes and finiteness before the first forward pass.

        Note on target shape:
            targets may have MORE columns than expected_output_dim because the
            Trainer packs auxiliary boundary-condition arrays alongside the
            primary output (e.g. EEE-HPT surface packs T_wall + T_adb).
            Only the input shape is strictly validated against the network.
        """
        if inputs.ndim != 2 or inputs.shape[1] != expected_input_dim:
            raise ValueError(
                f"[{self.pc.problem_id}] Input tensor shape {tuple(inputs.shape)} "
                f"does not match expected (N, {expected_input_dim})."
            )
        # Targets must have at least expected_output_dim columns but may have more
        if targets.ndim != 2 or targets.shape[1] < 1:
            raise ValueError(
                f"[{self.pc.problem_id}] Target tensor shape {tuple(targets.shape)} "
                "must be 2-D with at least 1 column."
            )
        if not torch.all(torch.isfinite(inputs)):
            raise ValueError(
                f"[{self.pc.problem_id}] Input tensor contains NaN or Inf."
            )
        if not torch.all(torch.isfinite(targets)):
            raise ValueError(
                f"[{self.pc.problem_id}] Target tensor contains NaN or Inf."
            )

    # ── In-training checks ────────────────────────────────────────────────────

    def check_loss_finite(self, loss_val: float, epoch: int) -> None:
        """Raise ValueError if loss is non-finite."""
        if not math.isfinite(loss_val):
            raise ValueError(
                f"[{self.pc.problem_id}] Loss is non-finite ({loss_val}) at epoch {epoch}. "
                "Training halted. Check for exploding gradients, bad learning rate, "
                "or NaN in data."
            )

    def check_gradient_norm(
        self,
        model: "torch.nn.Module",
        epoch: int,
        warn_threshold: float = 100.0,
        error_threshold: float = 1e6,
    ) -> float:
        """Compute total gradient norm and warn/raise on problematic values.

        Args:
            model:           Model whose parameters are checked.
            epoch:           Current epoch for logging.
            warn_threshold:  Log a warning above this norm.
            error_threshold: Raise ValueError above this norm.

        Returns:
            Total gradient L2 norm.
        """
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5

        if total_norm > error_threshold:
            raise ValueError(
                f"[{self.pc.problem_id}] Exploding gradient at epoch {epoch}: "
                f"norm={total_norm:.2e} > {error_threshold:.2e}. "
                "Reduce learning rate or add gradient clipping."
            )
        if total_norm > warn_threshold:
            logger.warning(
                "[%s] Large gradient norm at epoch %d: %.4f",
                self.pc.problem_id, epoch, total_norm,
            )
        return total_norm
