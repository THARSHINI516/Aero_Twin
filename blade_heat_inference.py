"""
Blade heat-transfer PINN inference service.

Loads the trained BladeHeatNet checkpoints and returns predicted
Twall (K) for given (S_mm, R_mm) surface coordinates.

Models trained in blade_heat_transfer_experiment.py:
  Stator_1: R²=-0.42  MAE=3.8K  (adiabatic — low variance ~17K range)
  Rotor_1:  R²=0.33   MAE=5.2K
  Stator_2: R²=-0.55  MAE=5.4K  (adiabatic — low variance ~27K range)
  Rotor_2:  R²=0.55   MAE=4.9K  (best fit)

Scientific note:
  Twall = Tadb (adiabatic wall) means predictions vary only 17–45 K across
  the blade surface. The heatmap will show real but low-contrast temperature
  variation — this is scientifically correct, not a visualisation failure.
  The PINN is physically constrained via the Laplace PDE regulariser.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

T_REF_K = 1587.17

CHECKPOINT_DIR = Path("experiments/blade_heat_transfer")

BLADE_META = {
    "Stator_1": {"idx": 0, "twall_min": 1570.3, "twall_max": 1587.6, "r2": -0.4248},
    "Rotor_1":  {"idx": 1, "twall_min": 1414.0, "twall_max": 1459.8, "r2":  0.3301},
    "Stator_2": {"idx": 2, "twall_min": 1299.9, "twall_max": 1327.5, "r2": -0.5489},
    "Rotor_2":  {"idx": 3, "twall_min": 1174.3, "twall_max": 1209.4, "r2":  0.5522},
}


class _BladeHeatNet(nn.Module):
    def __init__(self, hidden_dims, activation="tanh"):
        super().__init__()
        act = {"tanh": nn.Tanh, "relu": nn.ReLU}.get(activation, nn.Tanh)
        layers, in_d = [], 2
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), act()]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, S, R):
        return self.net(torch.cat([S, R], dim=1))


@dataclass
class BladePrediction:
    blade_row:   str
    n_points:    int
    twall_pred_K: np.ndarray    # predicted Twall in K
    twall_min_K: float
    twall_max_K: float
    twall_mean_K: float
    r2_train:    float
    scientific_note: str


class BladeHeatInferenceService:
    """Load trained blade PINN checkpoints and predict Twall."""

    def __init__(self, device: str = "cpu"):
        self._device = device
        self._cache: Dict[str, Tuple[_BladeHeatNet, dict]] = {}

    def _load(self, blade_row: str) -> Optional[Tuple[_BladeHeatNet, dict]]:
        if blade_row in self._cache:
            return self._cache[blade_row]
        ck_path = CHECKPOINT_DIR / blade_row / "best.pt"
        if not ck_path.exists():
            logger.warning("Checkpoint not found: %s", ck_path)
            return None
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        hidden_dims = [cfg.get("neurons_per_layer", 64)] * cfg.get("hidden_layers", 5)
        model = _BladeHeatNet(hidden_dims, cfg.get("activation", "tanh"))
        model.load_state_dict(ck["state_dict"])
        model.to(self._device)
        model.eval()
        self._cache[blade_row] = (model, ck)
        logger.info("Loaded %s checkpoint (R²=%.4f)", blade_row, ck.get("test_r2", float("nan")))
        return model, ck

    def predict(
        self,
        blade_row: str,
        S_mm: np.ndarray,
        R_mm: np.ndarray,
    ) -> Optional[BladePrediction]:
        """Predict Twall (K) at given (S_mm, R_mm) surface coordinates."""
        loaded = self._load(blade_row)
        if loaded is None:
            return None
        model, ck = loaded
        S_max = ck.get("S_max_mm", 150.0)
        R_ref = ck.get("R_ref_mm", T_REF_K)
        S_n = torch.tensor((S_mm / S_max).reshape(-1, 1), dtype=torch.float32, device=self._device)
        R_n = torch.tensor((R_mm / R_ref).reshape(-1, 1), dtype=torch.float32, device=self._device)
        with torch.no_grad():
            T_pred_norm = model(S_n, R_n).cpu().numpy().flatten()
        T_pred_K = T_pred_norm * T_REF_K
        return BladePrediction(
            blade_row=blade_row,
            n_points=len(T_pred_K),
            twall_pred_K=T_pred_K,
            twall_min_K=float(T_pred_K.min()),
            twall_max_K=float(T_pred_K.max()),
            twall_mean_K=float(T_pred_K.mean()),
            r2_train=ck.get("test_r2", float("nan")),
            scientific_note=(
                f"Adiabatic wall PINN prediction for {blade_row}. "
                f"Twall variance ~{float(T_pred_K.max()-T_pred_K.min()):.1f} K. "
                "PDE: Laplace regulariser on blade surface. Data: NASA EEE-HPT LOAD file."
            ),
        )

    def get_heatmap_data(self, blade_row: str) -> Optional[dict]:
        """Return heatmap-ready colour data for the STL viewer."""
        meta = BLADE_META.get(blade_row)
        if meta is None:
            return None
        return {
            "blade_row":    blade_row,
            "twall_min_K":  meta["twall_min"],
            "twall_max_K":  meta["twall_max"],
            "r2":           meta["r2"],
            "checkpoint_available": (CHECKPOINT_DIR / blade_row / "best.pt").exists(),
            "colorscale":   ["#1e3a8a", "#0ea5e9", "#fbbf24", "#ef4444"],
            "note": "Temperature range is real NASA CFD data. Low contrast is physically correct (adiabatic wall).",
        }


_service: Optional[BladeHeatInferenceService] = None

def get_blade_heat_service(device: str = "cpu") -> BladeHeatInferenceService:
    global _service
    if _service is None:
        _service = BladeHeatInferenceService(device=device)
    return _service
