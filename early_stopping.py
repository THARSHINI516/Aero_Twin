"""
Early stopping monitor for PINN training.

Stops training when the monitored metric (default: validation total loss)
does not improve by at least `min_delta` for `patience` consecutive epochs.

A lower loss is always considered an improvement.
"""

from __future__ import annotations

import logging
import math

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Monitors a scalar metric and signals when training should stop.

    Usage:
        stopper = EarlyStopping(patience=200, min_delta=1e-6)
        for epoch in range(max_epochs):
            val_loss = compute_val_loss()
            stopper.update(val_loss, epoch)
            if stopper.should_stop:
                print(f"Early stop at epoch {epoch}")
                break

    Attributes:
        should_stop:    True once patience is exhausted.
        best_loss:      Lowest monitored value seen so far.
        best_epoch:     Epoch at which best_loss was achieved.
        epochs_no_improve: Consecutive epochs without improvement.
    """

    def __init__(
        self,
        patience: int = 200,
        min_delta: float = 1e-6,
        problem_id: str = "",
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be ≥ 1; got {patience}.")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be ≥ 0; got {min_delta}.")

        self.patience   = patience
        self.min_delta  = min_delta
        self.problem_id = problem_id

        self.best_loss:        float = math.inf
        self.best_epoch:       int   = 0
        self.epochs_no_improve: int  = 0
        self.should_stop:      bool  = False

    def update(self, monitored_value: float, epoch: int) -> bool:
        """Update the monitor with the latest value.

        Args:
            monitored_value: The metric to monitor (e.g. val total loss).
            epoch:           Current epoch number (for logging).

        Returns:
            True if the value improved (useful for saving best checkpoints).
        """
        if not math.isfinite(monitored_value):
            logger.warning(
                "[%s] EarlyStopping received non-finite value at epoch %d: %s. "
                "Incrementing no-improve counter.",
                self.problem_id, epoch, monitored_value,
            )
            self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.patience:
                self.should_stop = True
            return False

        improved = monitored_value < (self.best_loss - self.min_delta)
        if improved:
            self.best_loss         = monitored_value
            self.best_epoch        = epoch
            self.epochs_no_improve = 0
        else:
            self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.patience:
                self.should_stop = True
                logger.info(
                    "[%s] Early stopping triggered at epoch %d "
                    "(no improvement for %d epochs; best=%.6f at epoch %d).",
                    self.problem_id, epoch, self.patience,
                    self.best_loss, self.best_epoch,
                )

        return improved

    def reset(self) -> None:
        """Reset the monitor (e.g. for a fresh training run)."""
        self.best_loss         = math.inf
        self.best_epoch        = 0
        self.epochs_no_improve = 0
        self.should_stop       = False

    def state_dict(self) -> dict:
        return {
            "patience":          self.patience,
            "min_delta":         self.min_delta,
            "best_loss":         self.best_loss,
            "best_epoch":        self.best_epoch,
            "epochs_no_improve": self.epochs_no_improve,
            "should_stop":       self.should_stop,
        }

    def load_state_dict(self, d: dict) -> None:
        self.best_loss         = d["best_loss"]
        self.best_epoch        = d["best_epoch"]
        self.epochs_no_improve = d["epochs_no_improve"]
        self.should_stop       = d["should_stop"]
