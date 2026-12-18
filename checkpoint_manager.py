"""
Checkpoint manager for PINN training runs.

Saves and loads checkpoints containing:
  - model state_dict
  - optimizer state_dict
  - epoch number
  - training configuration
  - early stopping state
  - loss history (last N epochs)
  - normalization metadata
  - random seed

Each checkpoint filename encodes the problem_id and epoch number to prevent
overwriting a previous best when continuing training later.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from app.training.training_config import TrainingConfig

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages saving and loading of PINN training checkpoints.

    Args:
        checkpoint_dir: Root directory for checkpoint files.
        problem_id:     Model identifier used in filenames.
        keep_best:      If True, also maintain a 'best.pt' symlink-equivalent.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        problem_id: str,
        keep_best: bool = True,
    ) -> None:
        self.dir         = Path(checkpoint_dir) / problem_id
        self.problem_id  = problem_id
        self.keep_best   = keep_best
        self._best_loss  = float("inf")
        self._best_path: Optional[Path] = None

        self.dir.mkdir(parents=True, exist_ok=True)
        logger.info("CheckpointManager: dir=%s", self.dir)

    # ── Saving ────────────────────────────────────────────────────────────────

    def save(
        self,
        model:          nn.Module,
        optimizer:      torch.optim.Optimizer,
        epoch:          int,
        train_config:   TrainingConfig,
        val_loss:       float,
        extra_meta:     Optional[Dict[str, Any]] = None,
        early_stop_state: Optional[dict] = None,
        tag:            str = "periodic",
    ) -> Path:
        """Save a full training checkpoint.

        Args:
            model:            nn.Module whose state_dict is saved.
            optimizer:        Current optimizer (state saved for resume).
            epoch:            Current epoch number.
            train_config:     Training configuration.
            val_loss:         Validation total loss at this epoch.
            extra_meta:       Optional dict of additional metadata (e.g. norms).
            early_stop_state: Optional dict from EarlyStopping.state_dict().
            tag:              Label: 'periodic', 'best', or custom.

        Returns:
            Path to the saved file.
        """
        filename = f"epoch_{epoch:06d}_{tag}.pt"
        path = self.dir / filename

        payload: Dict[str, Any] = {
            "problem_id":        self.problem_id,
            "epoch":             epoch,
            "val_loss":          val_loss,
            "timestamp":         datetime.now(tz=timezone.utc).isoformat(),
            "state_dict":        model.state_dict(),
            "optimizer_state":   optimizer.state_dict(),
            "train_config":      train_config.to_dict(),
            "early_stop_state":  early_stop_state or {},
            "extra_meta":        extra_meta or {},
        }
        torch.save(payload, path)
        logger.info("Saved checkpoint → %s (val_loss=%.6f)", path.name, val_loss)

        # Maintain stable best.pt / final.pt files
        if tag == "final":
            final_path = self.dir / "final.pt"
            torch.save(payload, final_path)
            logger.info("Saved final checkpoint → %s", final_path)

        # Update best
        if self.keep_best and val_loss < self._best_loss:
            self._best_loss = val_loss
            self._best_path = path
            best_path = self.dir / "best.pt"
            # Copy by re-saving (no symlinks for Windows compatibility)
            torch.save(payload, best_path)
            logger.info("New best checkpoint: val_loss=%.6f → %s", val_loss, best_path)

        return path

    # ── Loading ───────────────────────────────────────────────────────────────

    def load(
        self,
        model:     nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        path:      Optional[str | Path] = None,
        tag:       str = "best",
    ) -> Dict[str, Any]:
        """Load a checkpoint into model (and optionally optimizer).

        Args:
            model:     Network to load weights into.
            optimizer: Optional optimizer to restore state.
            path:      Explicit path; if None, uses tag to find the file.
            tag:       'best' loads best.pt; 'latest' loads the latest epoch.

        Returns:
            Full checkpoint payload dict.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        if path is None:
            if tag == "best":
                path = self.dir / "best.pt"
            elif tag == "latest":
                path = self._latest_checkpoint_path()
            else:
                raise ValueError(f"Unknown tag '{tag}'. Pass an explicit path or use 'best'/'latest'.")

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
        if optimizer is not None and "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        logger.info(
            "Loaded checkpoint from %s (epoch=%d, val_loss=%.6f)",
            path.name,
            payload.get("epoch", -1),
            payload.get("val_loss", float("nan")),
        )
        return payload

    def _latest_checkpoint_path(self) -> Path:
        """Return the path to the highest-numbered periodic checkpoint."""
        checkpoints = sorted(
            [p for p in self.dir.glob("epoch_*.pt") if "best" not in p.name]
        )
        if not checkpoints:
            raise FileNotFoundError(f"No periodic checkpoints found in {self.dir}.")
        return checkpoints[-1]

    def list_checkpoints(self) -> list[Path]:
        return sorted(self.dir.glob("*.pt"))

    @property
    def best_path(self) -> Optional[Path]:
        p = self.dir / "best.pt"
        return p if p.exists() else None
