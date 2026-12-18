"""
Evaluation report format for AeroTwin PINN results.

Collects and stores all evaluation metrics in a structured, serialisable
format.  No metrics are fabricated — all fields default to None until
actually computed.

Metrics included:
  - MAE, RMSE (always available when predictions exist)
  - R² (only reported when physically meaningful — not for 1-D problems
        where the output range is narrow relative to variance)
  - Training loss, validation loss, independent test loss
  - PDE residual MSE (only when weight_pde > 0)
  - BC residual MSE
  - Dataset identity and model configuration
  - Runtime and device

Usage:
    report = EvaluationReport.from_train_result(result, test_pred, test_true, ...)
    report.save(Path("results/"))
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from app.evaluation.metrics import mae as compute_mae, rmse as compute_rmse

logger = logging.getLogger(__name__)


def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R².  Returns NaN if undefined."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def _r2_is_appropriate(problem_type: str) -> bool:
    """R² is not meaningful for all PINN problem types.

    For 1-D heat-transfer (LS94) with a narrow temperature range relative
    to the mean (T_wall/T01 ≈ 0.70–0.78), R² can be misleadingly high.
    For 2-D fields with strong spatial variation, R² is more informative.
    """
    return problem_type in ("throughflow", "film_cooling_effectiveness")


@dataclass
class EvaluationReport:
    """Structured evaluation metrics for one PINN training run."""

    # ── Identity ─────────────────────────────────────────────────────────────
    problem_id:    str
    problem_type:  str
    dataset_id:    str
    run_name:      str = ""
    timestamp:     str = field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())

    # ── Data sources ──────────────────────────────────────────────────────────
    is_synthetic_data: bool = True
    """True when trained on synthetic test data; False when trained on real NASA data."""
    data_source_description: str = ""

    # ── Training configuration ────────────────────────────────────────────────
    model_config: Dict[str, Any] = field(default_factory=dict)
    device:       str = "cpu"
    seed:         Optional[int] = None
    epochs_run:   int = 0
    stopped_early: bool = False

    # ── Loss components ───────────────────────────────────────────────────────
    final_train_loss:      Optional[float] = None
    best_val_loss:         Optional[float] = None
    independent_test_loss: Optional[float] = None

    train_loss_data: Optional[float] = None
    train_loss_pde:  Optional[float] = None
    train_loss_bc:   Optional[float] = None

    val_loss_data: Optional[float] = None
    val_loss_pde:  Optional[float] = None
    val_loss_bc:   Optional[float] = None

    pde_residual_mse: Optional[float] = None
    bc_residual_mse:  Optional[float] = None

    # ── Prediction metrics ────────────────────────────────────────────────────
    # Training set
    train_mae:  Optional[float] = None
    train_rmse: Optional[float] = None
    train_r2:   Optional[float] = None   # None when not appropriate

    # Validation set
    val_mae:  Optional[float] = None
    val_rmse: Optional[float] = None
    val_r2:   Optional[float] = None

    # Independent test set (never used during training or model selection)
    test_mae:  Optional[float] = None
    test_rmse: Optional[float] = None
    test_r2:   Optional[float] = None

    # ── Runtime ──────────────────────────────────────────────────────────────
    runtime_seconds: Optional[float] = None

    # ── Notes ─────────────────────────────────────────────────────────────────
    warnings: list = field(default_factory=list)
    notes:    str = ""

    def add_train_metrics(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
    ) -> None:
        """Compute and store training set prediction metrics."""
        self.train_mae  = float(compute_mae(y_pred,  y_true))
        self.train_rmse = float(compute_rmse(y_pred, y_true))
        if _r2_is_appropriate(self.problem_type):
            r2 = _r_squared(y_true, y_pred)
            self.train_r2 = float(r2) if math.isfinite(r2) else None

    def add_val_metrics(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
    ) -> None:
        """Compute and store validation set prediction metrics."""
        self.val_mae  = float(compute_mae(y_pred,  y_true))
        self.val_rmse = float(compute_rmse(y_pred, y_true))
        if _r2_is_appropriate(self.problem_type):
            r2 = _r_squared(y_true, y_pred)
            self.val_r2 = float(r2) if math.isfinite(r2) else None

    def add_test_metrics(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
    ) -> None:
        """Compute and store independent test set prediction metrics.

        These must only be computed on data that was never used during
        training or model selection.
        """
        self.test_mae  = float(compute_mae(y_pred,  y_true))
        self.test_rmse = float(compute_rmse(y_pred, y_true))
        if _r2_is_appropriate(self.problem_type):
            r2 = _r_squared(y_true, y_pred)
            self.test_r2 = float(r2) if math.isfinite(r2) else None

    def assert_no_fabricated_metrics(self) -> None:
        """Raise if critical metrics are None for a completed run."""
        if self.final_train_loss is None:
            raise ValueError(
                f"[{self.problem_id}] final_train_loss is None. "
                "Metrics must only be reported from actual training runs."
            )

    def to_dict(self) -> dict:
        d = asdict(self)
        # Round floats for readability
        for key, val in d.items():
            if isinstance(val, float) and not math.isnan(val) and math.isfinite(val):
                d[key] = round(val, 8)
        return d

    def save(self, output_dir: str | Path, tag: str = "eval") -> Path:
        """Write the report to a JSON file."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.problem_id}_{tag}_report.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        logger.info("Evaluation report saved → %s", path)
        return path

    def print_summary(self) -> None:
        """Print a human-readable summary to the logger."""
        logger.info("=" * 60)
        logger.info("Evaluation Report: %s", self.problem_id)
        logger.info("  Data source: %s (synthetic=%s)",
                    self.data_source_description, self.is_synthetic_data)
        logger.info("  Device: %s | Epochs: %d | Stopped early: %s",
                    self.device, self.epochs_run, self.stopped_early)
        if self.final_train_loss is not None:
            logger.info("  Train loss:    %.6f", self.final_train_loss)
        if self.best_val_loss is not None:
            logger.info("  Best val loss: %.6f", self.best_val_loss)
        if self.test_mae is not None:
            logger.info("  Test MAE:  %.6f | Test RMSE: %.6f",
                        self.test_mae, self.test_rmse or float("nan"))
        if self.test_r2 is not None:
            logger.info("  Test R²: %.4f", self.test_r2)
        elif _r2_is_appropriate(self.problem_type) and self.test_mae is not None:
            logger.info("  R²: not computed (test set not evaluated)")
        elif not _r2_is_appropriate(self.problem_type):
            logger.info("  R²: not reported (not appropriate for %s)", self.problem_type)
        logger.info("=" * 60)
