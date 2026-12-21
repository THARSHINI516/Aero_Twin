"""
Per-triangle temperature heatmap generator for the STL blade meshes.

Takes a trained BladeHeatNet checkpoint and applies it to every triangle
centroid of the corresponding STL mesh file, producing one Twall_K value
per triangle for the colour-gradient heatmap renderer.

Coordinate mapping (confirmed from geometry investigation):
  Stage 1 STL (stator1.stl, rotor1.stl): stored in INCHES.
    solver_X = X_stl * 25.4   (axial, mm)
    solver_R = Z_stl * 25.4   (radial, mm)
    PINN S_norm = (solver_X - X_min) / (X_max - X_min)  → [0, 1]
    PINN R_norm = solver_R / T_REF_K

  Stage 2 STL (stator2.stl, rotor2.stl): stored in SolidWorks mm.
    solver_X = X_stl + 6305.49  (restore to absolute solver X)
    solver_R = Z_stl             (radial, mm)
    PINN S_norm = (solver_X - X_min) / (X_max - X_min)  → [0, 1]
    PINN R_norm = solver_R / T_REF_K

Scientific note:
  The PINN was trained on (S_norm, R_norm) derived from LOAD file coordinates.
  The STL centroid mapping is an approximation — the PINN sees per-triangle
  position and predicts Twall. Low temperature contrast is physically correct
  (adiabatic wall: Twall ≈ Tadb, variation only 17–46 K per blade row).
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

T_REF_K = 1587.17
X_OFF   = 6305.49   # SolidWorks X → solver X (confirmed from IGES inspection)

# Paths resolved relative to this file
_THIS = Path(__file__).resolve()
_BACKEND = _THIS.parent.parent.parent           # …/AeroTwin/backend
_FRONTEND = _BACKEND.parent / "frontend"        # …/AeroTwin/frontend

STL_DIR  = _FRONTEND / "public" / "meshes"
CKPT_DIR = _BACKEND  / "experiments" / "blade_heat_transfer"

BLADE_CONFIG = {
    "stator1": {"ckpt": CKPT_DIR / "Stator_1" / "best.pt", "is_stage1": True},
    "rotor1":  {"ckpt": CKPT_DIR / "Rotor_1"  / "best.pt", "is_stage1": True},
    "stator2": {"ckpt": CKPT_DIR / "Stator_2" / "best.pt", "is_stage1": False},
    "rotor2":  {"ckpt": CKPT_DIR / "Rotor_2"  / "best.pt", "is_stage1": False},
}

# In-memory cache
_cache: Dict[str, dict] = {}


# ── Minimal network (matches training architecture) ───────────────────────────

class _BladeNet(nn.Module):
    def __init__(self, hidden_dims, activation="tanh"):
        super().__init__()
        act = {"tanh": nn.Tanh, "relu": nn.ReLU}.get(activation, nn.Tanh)
        layers, d = [], 2
        for h in hidden_dims:
            layers += [nn.Linear(d, h), act()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ── STL centroid parser ───────────────────────────────────────────────────────

def _load_centroids(stl_path: Path) -> Optional[np.ndarray]:
    """Return (N, 3) float32 array of triangle centroids."""
    if not stl_path.exists():
        logger.warning("STL not found: %s", stl_path)
        return None
    raw = stl_path.read_bytes()
    n = struct.unpack_from("<I", raw, 80)[0]
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(n):
        base = 84 + i * 50 + 12
        x = y = z = 0.0
        for v in range(3):
            o = base + v * 12
            x += struct.unpack_from("<f", raw, o)[0]
            y += struct.unpack_from("<f", raw, o + 4)[0]
            z += struct.unpack_from("<f", raw, o + 8)[0]
        out[i] = [x / 3, y / 3, z / 3]
    return out


# ── Main heatmap function ─────────────────────────────────────────────────────

def compute_heatmap(blade_key: str, force: bool = False) -> Optional[dict]:
    """
    Compute per-triangle Twall_K for a blade mesh.

    Returns dict with keys: twall, tmin, tmax, n_triangles, note
    Returns None if checkpoint or STL file is missing.
    """
    if blade_key in _cache and not force:
        return _cache[blade_key]

    cfg = BLADE_CONFIG.get(blade_key)
    if cfg is None:
        return None

    # 1. Load STL centroids
    centroids = _load_centroids(STL_DIR / f"{blade_key}.stl")
    if centroids is None:
        return None
    logger.info("Loaded %d centroids from %s.stl", len(centroids), blade_key)

    cx = centroids[:, 0].astype(np.float64)
    cz = centroids[:, 2].astype(np.float64)

    # 2. Convert to solver mm coordinates
    if cfg["is_stage1"]:
        solver_X = cx * 25.4    # IGES inches → solver mm
        solver_R = cz * 25.4
    else:
        solver_X = cx + X_OFF   # SolidWorks mm → solver mm
        solver_R = cz           # Z ≈ radial R, already mm

    # 3. Normalise to match PINN training inputs
    #    Training: S_norm = S_mm / S_max_load,  R_norm = R_mm / T_REF_K
    #    Here: remap solver_X linearly to [0, 1] (matches S arc-length range)
    X_lo = float(solver_X.min())
    X_hi = float(solver_X.max())
    X_span = X_hi - X_lo if X_hi > X_lo else 1.0
    S_norm = ((solver_X - X_lo) / X_span).astype(np.float32)
    R_norm = (solver_R / T_REF_K).astype(np.float32)

    # 4. Load checkpoint
    ck_path = cfg["ckpt"]
    if not ck_path.exists():
        logger.warning("Checkpoint not found: %s", ck_path)
        return None
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    c  = ck.get("config", {})
    hd = [c.get("neurons_per_layer", 64)] * c.get("hidden_layers", 5)
    model = _BladeNet(hd, c.get("activation", "tanh"))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # 5. Batch inference
    batch = 50_000
    T_all = []
    for start in range(0, len(S_norm), batch):
        S_t = torch.tensor(S_norm[start:start+batch].reshape(-1, 1))
        R_t = torch.tensor(R_norm[start:start+batch].reshape(-1, 1))
        with torch.no_grad():
            T_b = model(torch.cat([S_t, R_t], dim=1)).numpy().flatten()
        T_all.append(T_b)
    T_norm_arr = np.concatenate(T_all)
    T_K = T_norm_arr * T_REF_K

    logger.info("Heatmap %s: Twall [%.1f, %.1f] K  range=%.1f K",
                blade_key, T_K.min(), T_K.max(), T_K.max() - T_K.min())

    result = {
        "twall":       [round(float(v), 2) for v in T_K],
        "tmin":        float(T_K.min()),
        "tmax":        float(T_K.max()),
        "n_triangles": int(len(T_K)),
        "note": (
            f"Per-triangle Twall from blade PINN ({blade_key}). "
            f"Range: {T_K.min():.1f}–{T_K.max():.1f} K. "
            "Adiabatic wall — small variation is physically correct."
        ),
    }
    _cache[blade_key] = result
    return result
