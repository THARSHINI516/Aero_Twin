"""
In-memory PINN model registry.

Stores instantiated PINN networks by their problem_id so they can be
retrieved, serialised, and deserialised without re-importing problem
configuration code from multiple call sites.

The registry does NOT own the training logic (that remains in Trainer).
It is a lightweight lookup table: problem_id → (model, pinn_config).

Serialisation uses PyTorch's state_dict mechanism.  Full model objects
are never pickled directly because that would couple the saved file to
the exact class paths at save time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

from app.pinn.model_config import PINNConfig

logger = logging.getLogger(__name__)


# ── Registry entry ────────────────────────────────────────────────────────────

@dataclass
class ModelEntry:
    """One entry in the model registry."""
    problem_id:   str
    model:        nn.Module
    pinn_config:  PINNConfig
    trained:      bool = False
    checkpoint_path: Optional[Path] = None

    def to_device(self, device: str) -> "ModelEntry":
        """Move the stored model to a different device in-place."""
        self.model.to(device)
        return self


# ── Registry ──────────────────────────────────────────────────────────────────

class PINNModelRegistry:
    """Thread-unsafe in-memory registry for PINN model instances.

    Usage:
        registry = PINNModelRegistry()
        registry.register(model, config)
        model = registry.get("eee_hpt_surface_row0")
        registry.save_checkpoint("eee_hpt_surface_row0", Path("ckpt/"))
    """

    def __init__(self) -> None:
        self._entries: Dict[str, ModelEntry] = {}

    # ── Registration ─────────────────────────────────────────────────────────

    def register(
        self,
        model: nn.Module,
        pinn_config: PINNConfig,
        overwrite: bool = False,
    ) -> None:
        """Register a model under its problem_id.

        Args:
            model:       Instantiated nn.Module.
            pinn_config: Matching PINNConfig.
            overwrite:   If False, raises if problem_id already registered.

        Raises:
            ValueError: If problem_id already registered and overwrite=False.
        """
        pid = pinn_config.problem_id
        if pid in self._entries and not overwrite:
            raise ValueError(
                f"Model '{pid}' is already registered. "
                "Pass overwrite=True to replace it."
            )
        self._entries[pid] = ModelEntry(
            problem_id=pid,
            model=model,
            pinn_config=pinn_config,
        )
        logger.info("Registered model '%s'", pid)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def get(self, problem_id: str) -> nn.Module:
        """Return the registered model for problem_id.

        Raises:
            KeyError: If problem_id is not registered.
        """
        self._require(problem_id)
        return self._entries[problem_id].model

    def get_entry(self, problem_id: str) -> ModelEntry:
        """Return the full ModelEntry for problem_id."""
        self._require(problem_id)
        return self._entries[problem_id]

    def get_config(self, problem_id: str) -> PINNConfig:
        """Return the PINNConfig for a registered model."""
        self._require(problem_id)
        return self._entries[problem_id].pinn_config

    def list_models(self) -> list[str]:
        """Return a sorted list of all registered problem_ids."""
        return sorted(self._entries)

    def is_registered(self, problem_id: str) -> bool:
        return problem_id in self._entries

    # ── Serialisation ─────────────────────────────────────────────────────────

    def save_checkpoint(
        self,
        problem_id: str,
        checkpoint_dir: str | Path,
        tag: str = "latest",
    ) -> Path:
        """Save model weights to disk using state_dict.

        Args:
            problem_id:      Registered model identifier.
            checkpoint_dir:  Directory to write to (created if absent).
            tag:             Filename suffix, e.g. 'epoch_1000' or 'best'.

        Returns:
            Path to the saved checkpoint file.
        """
        self._require(problem_id)
        entry = self._entries[problem_id]
        out_dir = Path(checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{problem_id}_{tag}.pt"
        torch.save(
            {
                "problem_id":    problem_id,
                "state_dict":    entry.model.state_dict(),
                "pinn_config":   {
                    "problem_id":   entry.pinn_config.problem_id,
                    "problem_type": entry.pinn_config.problem_type,
                    "dataset_id":   entry.pinn_config.dataset_id,
                    "weight_data":  entry.pinn_config.weight_data,
                    "weight_pde":   entry.pinn_config.weight_pde,
                    "weight_bc":    entry.pinn_config.weight_bc,
                },
            },
            path,
        )
        entry.checkpoint_path = path
        entry.trained = True
        logger.info("Saved checkpoint for '%s' → %s", problem_id, path)
        return path

    def load_checkpoint(
        self,
        problem_id: str,
        checkpoint_path: str | Path,
    ) -> None:
        """Load model weights from a saved checkpoint.

        The model must already be registered (architecture defined).

        Args:
            problem_id:      Registered model identifier.
            checkpoint_path: Path to .pt checkpoint file.

        Raises:
            KeyError:  If problem_id is not registered.
            FileNotFoundError: If the file does not exist.
        """
        self._require(problem_id)
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self._entries[problem_id].model.load_state_dict(payload["state_dict"])
        self._entries[problem_id].checkpoint_path = path
        logger.info("Loaded checkpoint for '%s' from %s", problem_id, path)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def mark_trained(self, problem_id: str) -> None:
        """Mark a model as having been trained."""
        self._require(problem_id)
        self._entries[problem_id].trained = True

    def _require(self, problem_id: str) -> None:
        if problem_id not in self._entries:
            raise KeyError(
                f"Model '{problem_id}' is not registered. "
                f"Registered: {self.list_models()}"
            )

    def summary(self) -> str:
        """Return a human-readable summary of all registered models."""
        if not self._entries:
            return "PINNModelRegistry: empty"
        lines = ["PINNModelRegistry:"]
        for pid, entry in sorted(self._entries.items()):
            status = "trained" if entry.trained else "untrained"
            n_params = sum(p.numel() for p in entry.model.parameters() if p.requires_grad)
            lines.append(
                f"  [{status}] {pid}  |  params={n_params:,}  "
                f"|  ready={not entry.pinn_config.incomplete}"
            )
        return "\n".join(lines)


# ── Module-level singleton (optional convenience) ─────────────────────────────

_global_registry: Optional[PINNModelRegistry] = None


def get_global_registry() -> PINNModelRegistry:
    """Return the module-level registry singleton, creating it if needed."""
    global _global_registry
    if _global_registry is None:
        _global_registry = PINNModelRegistry()
    return _global_registry
