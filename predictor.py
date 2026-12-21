"""
Inference engine for trained PINN models.

Loads a checkpoint and runs forward passes.  Stub until PINN models exist.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class Predictor:
    """Wraps a trained PINN model and exposes a predict() interface."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._model = None
        logger.info("Predictor ready, checkpoint=%s", self.checkpoint_path)

    def load(self) -> None:
        """Load model weights from checkpoint.

        Raises:
            NotImplementedError: Until the PINN model is defined.
        """
        raise NotImplementedError("Predictor.load() not yet implemented.")

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Run inference.

        Args:
            inputs: (N, D) array of spatial/temporal coordinates.

        Returns:
            (N, Q) array of predicted quantities.

        Raises:
            NotImplementedError: Until the PINN model is defined.
        """
        raise NotImplementedError("Predictor.predict() not yet implemented.")
