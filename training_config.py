"""
Training configuration for AeroTwin PINN models.

One TrainingConfig instance is created per training run.
Different problem types require different configurations — do not share a
single global config across all four models.

Per-problem default settings are documented below and cross-referenced with
the physics readiness status in model_config.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)

# ── Optimizer choices ─────────────────────────────────────────────────────────

SUPPORTED_OPTIMIZERS = {"adam", "adamw", "lbfgs", "sgd"}

# ── Scheduler choices ─────────────────────────────────────────────────────────

SUPPORTED_SCHEDULERS = {"cosine", "step", "exponential", "plateau", "none"}


@dataclass
class TrainingConfig:
    """Complete configuration for one PINN training run.

    Covers optimizer, scheduler, batch strategy, loss weights,
    checkpointing, early stopping, and reproducibility settings.

    Per-problem guidance
    --------------------
    EEE-HPT Surface:
        weight_pde disabled (data-loss only until blade k is provided).
        weight_bc=10.0 (Dirichlet Twall from LOAD files).

    EEE-HPT Throughflow:
        weight_pde disabled until MIXEDAVG interpolation at collocation
        points is confirmed and rho_Cx/rho_Cw computed.
        weight_bc=10.0.

    IR Effectiveness:
        weight_pde=0.0 (D_eff unconfirmed; PDE regulariser not justified).
        weight_bc=1.0 (data-driven only).

    LS94 Heat Transfer:
        weight_pde=1.0 (Laplace d²T/dS²=0 is safe; no material props needed).
        weight_bc=0.0 (Robin BC needs blade k; set to 0 until k confirmed).
    """

    # ── Identity ─────────────────────────────────────────────────────────────
    problem_id: str
    """Must match PINNConfig.problem_id. Used for checkpoint filenames."""

    run_name: str = ""
    """Optional descriptive tag for this run, e.g. 'run01_lr1e3'."""

    # ── Optimisation ─────────────────────────────────────────────────────────
    epochs: int = 2000
    """Total number of training epochs. Full-scale training is not started
    by this pipeline — this limit bounds software-verification runs."""

    learning_rate: float = 1e-3
    """Initial learning rate for the optimizer."""

    optimizer: str = "adam"
    """Optimizer name. One of: adam, adamw, lbfgs, sgd."""

    weight_decay: float = 0.0
    """L2 regularisation coefficient (AdamW / SGD only)."""

    batch_size: Optional[int] = None
    """None → full-batch (standard for PINNs). Positive int → mini-batch."""

    # ── Loss weights ─────────────────────────────────────────────────────────
    weight_data: float = 1.0
    weight_pde: float = 0.0
    """PDE loss weight. 0.0 by default — only enable when scientifically justified."""
    weight_bc: float = 10.0

    # ── Learning-rate scheduler ───────────────────────────────────────────────
    scheduler: str = "none"
    """LR scheduler name. One of: cosine, step, exponential, plateau, none."""

    scheduler_step_size: int = 500
    """Epoch interval for 'step' scheduler."""

    scheduler_gamma: float = 0.5
    """Decay factor for 'step' and 'exponential' schedulers."""

    scheduler_patience: int = 100
    """Patience epochs for 'plateau' scheduler."""

    # ── Validation ───────────────────────────────────────────────────────────
    val_fraction: float = 0.15
    """Fraction of data held out for validation (0.0–0.49)."""

    test_fraction: float = 0.10
    """Fraction held out as an independent test set (never used during training)."""

    val_every_n_epochs: int = 50
    """Run validation every N epochs."""

    # ── Early stopping ────────────────────────────────────────────────────────
    early_stopping: bool = True
    patience: int = 200
    """Epochs without validation improvement before stopping."""

    min_delta: float = 1e-6
    """Minimum absolute improvement to reset the patience counter."""

    # ── Checkpointing ────────────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    checkpoint_every_n_epochs: int = 500
    """Save a checkpoint every N epochs. 0 = only save final."""

    save_best: bool = True
    """Always save a 'best' checkpoint when validation loss improves."""

    # ── Device and reproducibility ────────────────────────────────────────────
    device: str = "cpu"
    seed: Optional[int] = 42

    # ── Architecture overrides ────────────────────────────────────────────────
    hidden_dims: Optional[List[int]] = None
    """If None, uses the defaults from model_factory._resolve_defaults()."""

    activation: Optional[str] = None
    """If None, uses the problem-specific default (tanh)."""

    def __post_init__(self) -> None:
        self.optimizer  = self.optimizer.lower()
        self.scheduler  = self.scheduler.lower()

        if self.optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"optimizer '{self.optimizer}' not supported. "
                f"Choose from: {sorted(SUPPORTED_OPTIMIZERS)}"
            )
        if self.scheduler not in SUPPORTED_SCHEDULERS:
            raise ValueError(
                f"scheduler '{self.scheduler}' not supported. "
                f"Choose from: {sorted(SUPPORTED_SCHEDULERS)}"
            )
        if not 0.0 <= self.val_fraction < 0.5:
            raise ValueError(f"val_fraction must be in [0, 0.5); got {self.val_fraction}.")
        if not 0.0 <= self.test_fraction < 0.5:
            raise ValueError(f"test_fraction must be in [0, 0.5); got {self.test_fraction}.")
        if self.val_fraction + self.test_fraction >= 0.9:
            raise ValueError(
                f"val_fraction + test_fraction = "
                f"{self.val_fraction + self.test_fraction:.2f} ≥ 0.9; "
                "not enough data for training."
            )
        if self.epochs < 1:
            raise ValueError(f"epochs must be ≥ 1; got {self.epochs}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive; got {self.learning_rate}.")
        if self.weight_pde > 0.0:
            logger.warning(
                "TrainingConfig '%s': weight_pde=%.4f is non-zero. "
                "Ensure the PDE term is scientifically justified before training "
                "(see docs/mathematical_model.md for per-problem readiness status).",
                self.problem_id, self.weight_pde,
            )

    @property
    def run_tag(self) -> str:
        """Unique tag for checkpoint naming: problem_id + optional run_name."""
        if self.run_name:
            return f"{self.problem_id}_{self.run_name}"
        return self.problem_id

    def to_dict(self) -> dict:
        """Serialisable summary for checkpoint metadata."""
        return {
            "problem_id":               self.problem_id,
            "run_name":                 self.run_name,
            "epochs":                   self.epochs,
            "learning_rate":            self.learning_rate,
            "optimizer":                self.optimizer,
            "batch_size":               self.batch_size,
            "weight_data":              self.weight_data,
            "weight_pde":               self.weight_pde,
            "weight_bc":                self.weight_bc,
            "scheduler":                self.scheduler,
            "val_fraction":             self.val_fraction,
            "test_fraction":            self.test_fraction,
            "early_stopping":           self.early_stopping,
            "patience":                 self.patience,
            "device":                   self.device,
            "seed":                     self.seed,
        }


# ── Per-problem default factories ─────────────────────────────────────────────

def default_config_eee_hpt_surface(blade_row: int = 0) -> TrainingConfig:
    """Conservative config for EEE-HPT surface PINN.
    Data loss only. PDE disabled until blade k is confirmed.
    """
    return TrainingConfig(
        problem_id=f"eee_hpt_surface_row{blade_row}",
        epochs=2000,
        learning_rate=1e-3,
        optimizer="adam",
        weight_data=1.0,
        weight_pde=0.0,   # blade k missing; Robin BC not possible
        weight_bc=10.0,
        scheduler="cosine",
        val_fraction=0.15,
        test_fraction=0.10,
        early_stopping=True,
        patience=200,
        device="cpu",
        seed=42,
    )


def default_config_eee_hpt_throughflow(blade_row: int = 0) -> TrainingConfig:
    """Conservative config for EEE-HPT throughflow PINN.
    Data loss only. PDE enabled only after MIXEDAVG collocation is verified.
    """
    return TrainingConfig(
        problem_id=f"eee_hpt_throughflow_row{blade_row}",
        epochs=2000,
        learning_rate=1e-3,
        optimizer="adam",
        weight_data=1.0,
        weight_pde=0.0,   # enable after confirming MIXEDAVG interpolation
        weight_bc=10.0,
        scheduler="cosine",
        val_fraction=0.15,
        test_fraction=0.10,
        early_stopping=True,
        patience=200,
        device="cpu",
        seed=42,
    )


def default_config_ir_effectiveness(blowing_ratio: float = 1.0) -> TrainingConfig:
    """Config for IR effectiveness PINN.
    Data-driven only. PDE weight=0 (D_eff unconfirmed).
    """
    br = int(blowing_ratio)
    return TrainingConfig(
        problem_id=f"ir_effectiveness_BR{br}",
        epochs=2000,
        learning_rate=1e-3,
        optimizer="adam",
        weight_data=1.0,
        weight_pde=0.0,   # D_eff unconfirmed; PDE not justified
        weight_bc=1.0,
        scheduler="cosine",
        val_fraction=0.15,
        test_fraction=0.10,
        early_stopping=True,
        patience=200,
        device="cpu",
        seed=42,
    )


def default_config_ls94(side: str = "ss") -> TrainingConfig:
    """Config for LS94 1-D heat-transfer PINN.
    Data loss + Laplace PDE (d²T/dS²=0 safe; no material props needed).
    BC loss disabled until blade k confirmed.
    """
    return TrainingConfig(
        problem_id="ls94_heat_transfer",
        run_name=side,
        epochs=2000,
        learning_rate=1e-3,
        optimizer="adam",
        weight_data=1.0,
        weight_pde=1.0,   # Laplace PDE is safe without material props
        weight_bc=0.0,    # Robin BC needs blade k; disabled
        scheduler="cosine",
        val_fraction=0.15,
        test_fraction=0.10,
        early_stopping=True,
        patience=200,
        device="cpu",
        seed=42,
    )
