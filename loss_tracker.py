"""
Per-epoch loss tracker for PINN training.

Records L_data, L_pde, L_bc, L_total (and optional extras) for every epoch
in both train and validation phases.  Provides running statistics and
detection of non-finite values (NaN / Inf) which indicate training failure.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.pinn.physics_loss import LossComponents

logger = logging.getLogger(__name__)


@dataclass
class EpochMetrics:
    """All metrics for one epoch (train or val)."""
    epoch:      int
    phase:      str           # "train" | "val" | "test"
    loss_total: float = 0.0
    loss_data:  float = 0.0
    loss_pde:   float = 0.0
    loss_bc:    float = 0.0
    mae:        float = 0.0
    rmse:       float = 0.0
    extras:     Dict[str, float] = field(default_factory=dict)

    @property
    def is_finite(self) -> bool:
        return all(
            math.isfinite(v)
            for v in [self.loss_total, self.loss_data, self.loss_pde, self.loss_bc]
        )

    def to_dict(self) -> dict:
        d = {
            "epoch":      self.epoch,
            "phase":      self.phase,
            "loss_total": self.loss_total,
            "loss_data":  self.loss_data,
            "loss_pde":   self.loss_pde,
            "loss_bc":    self.loss_bc,
            "mae":        self.mae,
            "rmse":       self.rmse,
        }
        d.update(self.extras)
        return d


class LossTracker:
    """Accumulates EpochMetrics across training and validation phases.

    Usage:
        tracker = LossTracker(problem_id="eee_hpt_throughflow_row0")
        tracker.record_train(epoch=1, components=comp, mae=0.05, rmse=0.07)
        tracker.record_val(epoch=1, components=val_comp, mae=0.06, rmse=0.08)
        tracker.check_finite(epoch=1)
    """

    def __init__(self, problem_id: str) -> None:
        self.problem_id = problem_id
        self._train: List[EpochMetrics] = []
        self._val:   List[EpochMetrics] = []

    # ── Recording ─────────────────────────────────────────────────────────────

    def record_train(
        self,
        epoch: int,
        components: LossComponents,
        mae: float = 0.0,
        rmse: float = 0.0,
    ) -> EpochMetrics:
        m = EpochMetrics(
            epoch=epoch, phase="train",
            loss_total=components.loss_total,
            loss_data=components.loss_data,
            loss_pde=components.loss_pde,
            loss_bc=components.loss_bc,
            mae=mae, rmse=rmse,
            extras=components.extras.copy(),
        )
        self._train.append(m)
        return m

    def record_val(
        self,
        epoch: int,
        components: LossComponents,
        mae: float = 0.0,
        rmse: float = 0.0,
    ) -> EpochMetrics:
        m = EpochMetrics(
            epoch=epoch, phase="val",
            loss_total=components.loss_total,
            loss_data=components.loss_data,
            loss_pde=components.loss_pde,
            loss_bc=components.loss_bc,
            mae=mae, rmse=rmse,
            extras=components.extras.copy(),
        )
        self._val.append(m)
        return m

    # ── Health check ──────────────────────────────────────────────────────────

    def check_finite(self, epoch: int) -> None:
        """Raise ValueError if the latest train or val losses are non-finite.

        Call this after each epoch to catch NaN/Inf before they propagate.
        """
        for history, label in [(self._train, "train"), (self._val, "val")]:
            if not history:
                continue
            last = history[-1]
            if not last.is_finite:
                raise ValueError(
                    f"[{self.problem_id}] {label} loss is non-finite at epoch {epoch}. "
                    f"loss_total={last.loss_total}, loss_data={last.loss_data}, "
                    f"loss_pde={last.loss_pde}, loss_bc={last.loss_bc}. "
                    "Check for exploding gradients, bad normalisation, or NaN in data."
                )

    # ── Retrieval ─────────────────────────────────────────────────────────────

    @property
    def train_history(self) -> List[EpochMetrics]:
        return list(self._train)

    @property
    def val_history(self) -> List[EpochMetrics]:
        return list(self._val)

    def best_val_loss(self) -> Optional[float]:
        """Return the lowest validation total loss seen so far."""
        if not self._val:
            return None
        return min(m.loss_total for m in self._val)

    def latest_train(self) -> Optional[EpochMetrics]:
        return self._train[-1] if self._train else None

    def latest_val(self) -> Optional[EpochMetrics]:
        return self._val[-1] if self._val else None

    def to_records(self) -> List[dict]:
        """Return all metrics as a flat list of dicts (for CSV/JSON export)."""
        return [m.to_dict() for m in self._train + self._val]

    def log_epoch(self, epoch: int) -> None:
        """Write a one-line summary of the latest train (and optional val) metrics."""
        train = self.latest_train()
        val   = self.latest_val()
        if train is None:
            return
        msg = (
            f"[{self.problem_id}] epoch {epoch:5d} | "
            f"train total={train.loss_total:.6f} "
            f"data={train.loss_data:.6f} "
            f"pde={train.loss_pde:.6f} "
            f"bc={train.loss_bc:.6f}"
        )
        if val and val.epoch == epoch:
            msg += (
                f" | val total={val.loss_total:.6f} "
                f"mae={val.mae:.6f} rmse={val.rmse:.6f}"
            )
        logger.info(msg)
