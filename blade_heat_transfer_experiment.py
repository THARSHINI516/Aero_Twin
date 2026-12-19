"""
EEE-HPT Blade Surface Heat-Transfer PINN Experiment.

Trains EEEHPTSurfaceNet on real NASA EEE-HPT LOAD data (confirmed in Prompt 15).

Scientific basis:
  - LOAD files provide: X_mm, R_mm, S_mm, Twall_K for all 4 blade rows
  - Twall = Tadb (adiabatic wall — no active cooling modelled)
  - Temperature range: 1174 K (Rotor 2) → 1588 K (Stator 1)
  - T_ref = 1587.17 K (inlet total temperature, confirmed from EEE-HPT-0.INOUT)
  - Network inputs: (S_mm_norm, R_mm_norm), output: T_norm = Twall / T_ref

PDE formulation:
  Steady-state heat conduction on blade surface:
  ∂²T/∂S² + ∂²T/∂R² = 0  (2-D Laplace on the surface)
  BC: Dirichlet T_wall = T_adb at all LOAD points (adiabatic condition)

Training data:
  - 640 points per blade row × 4 rows = 2560 total
  - Input normalisation: S / S_max, R / R_ref (R_ref = 1587.17 / 1000 m-scale)
  - Train/Val/Test split: 70/15/15 per blade row

GPU support:
  - Automatically uses CUDA if available (Task 3 prerequisite)
  - Falls back to CPU gracefully

Outputs saved to: experiments/blade_heat_transfer/{blade_row}/
  - best.pt        — best validation checkpoint
  - final.pt       — final epoch checkpoint
  - training_log.json

This experiment is separate from IR effectiveness — it uses a different
geometry, different physics, and a different network architecture.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

T_REF_K: float = 1587.17          # inlet T0 (confirmed EEE-HPT-0.INOUT)
LOAD_DIR = Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")

BLADE_ROWS = {
    0: "Stator_1",
    1: "Rotor_1",
    2: "Stator_2",
    3: "Rotor_2",
}

# ── Experiment config ──────────────────────────────────────────────────────────

@dataclass
class BladeHeatExperimentConfig:
    blade_row_index:   int   = 0
    output_dir:        str   = "experiments/blade_heat_transfer"
    hidden_layers:     int   = 5
    neurons_per_layer: int   = 64
    activation:        str   = "tanh"
    epochs:            int   = 800
    learning_rate:     float = 1e-3
    weight_data:       float = 1.0
    weight_pde:        float = 0.1    # Laplace regulariser — conservative
    seed:              int   = 42
    val_fraction:      float = 0.15
    test_fraction:     float = 0.15
    device:            str   = "auto"  # "auto" = use CUDA if available

    @property
    def blade_row_name(self) -> str:
        return BLADE_ROWS.get(self.blade_row_index, f"BladeRow_{self.blade_row_index}")

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.blade_row_name

    @property
    def resolved_device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


# ── Data loading ───────────────────────────────────────────────────────────────

def _load_blade_data(blade_row_index: int) -> Optional[np.ndarray]:
    """
    Load LOAD file and return (N, 3) array of [S_mm, R_mm, Twall_K].
    Returns None if the file is not found.
    """
    path = LOAD_DIR / f"EEE-HPT-{blade_row_index}.LOAD"
    if not path.exists():
        logger.error("LOAD file not found: %s", path)
        return None

    rows = []
    header_found = False
    for line in path.read_text().splitlines():
        if "R*THETA" in line and "S" in line:
            header_found = True
            continue
        if header_found:
            parts = line.split()
            if len(parts) == 15:
                try:
                    s = float(parts[3])      # S_mm (surface arc length)
                    r = float(parts[2])      # R_mm (radial position)
                    tw = float(parts[8])     # Twall_K
                    rows.append([s, r, tw])
                except ValueError:
                    continue

    if not rows:
        logger.error("No data rows parsed from %s", path)
        return None

    arr = np.array(rows, dtype=np.float64)
    logger.info("Loaded %d rows from %s (Twall: %.1f–%.1f K)",
                len(arr), path.name, arr[:, 2].min(), arr[:, 2].max())
    return arr


# ── Simple PINN network (no external dependencies) ────────────────────────────

class BladeHeatNet(nn.Module):
    """Fully-connected PINN for blade surface heat transfer.

    Inputs:  (S_norm, R_norm)  — 2 normalised surface coordinates
    Outputs: (T_norm,)         — normalised temperature T / T_ref
    """

    def __init__(self, hidden_dims: List[int], activation: str = "tanh") -> None:
        super().__init__()
        act_cls = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}.get(
            activation.lower(), nn.Tanh
        )
        layers: List[nn.Module] = []
        in_dim = 2
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), act_cls()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        # Xavier initialisation
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, S: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        x = torch.cat([S, R], dim=1)
        return self.net(x)


# ── PDE residual (Laplace on surface) ─────────────────────────────────────────

def _laplace_residual(net: BladeHeatNet, S: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Compute ∂²T/∂S² + ∂²T/∂R²  (Laplace PDE residual)."""
    S.requires_grad_(True)
    R.requires_grad_(True)
    T = net(S, R)
    gS = torch.autograd.grad(T.sum(), S, create_graph=True)[0]
    gR = torch.autograd.grad(T.sum(), R, create_graph=True)[0]
    gSS = torch.autograd.grad(gS.sum(), S, create_graph=True)[0]
    gRR = torch.autograd.grad(gR.sum(), R, create_graph=True)[0]
    return gSS + gRR


# ── Training ───────────────────────────────────────────────────────────────────

def run_blade_experiment(cfg: BladeExperimentConfig = None) -> dict:
    if cfg is None:
        cfg = BladeHeatExperimentConfig()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = cfg.resolved_device
    logger.info("BladeHeat experiment: %s on %s", cfg.blade_row_name, device)

    # ── Load data ────────────────────────────────────────────────────────────
    data = _load_blade_data(cfg.blade_row_index)
    if data is None:
        return {"status": "error", "reason": "LOAD file not found"}

    S_raw = data[:, 0]
    R_raw = data[:, 1]
    T_raw = data[:, 2]

    # Normalise inputs to O(1)
    S_max = S_raw.max() if S_raw.max() > 0 else 1.0
    R_ref = T_REF_K                       # use T_ref as R scale (∼1587 mm)
    S_norm = (S_raw / S_max).reshape(-1, 1).astype(np.float32)
    R_norm = (R_raw / R_ref).reshape(-1, 1).astype(np.float32)
    T_norm = (T_raw / T_REF_K).reshape(-1, 1).astype(np.float32)

    # Split 70/15/15
    N = len(S_norm)
    idx = np.random.permutation(N)
    n_test = max(1, int(N * cfg.test_fraction))
    n_val  = max(1, int(N * cfg.val_fraction))
    test_idx  = idx[:n_test]
    val_idx   = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    def to_t(arr, idx_):
        return torch.tensor(arr[idx_], dtype=torch.float32, device=device)

    S_tr, R_tr, T_tr = to_t(S_norm, train_idx), to_t(R_norm, train_idx), to_t(T_norm, train_idx)
    S_vl, R_vl, T_vl = to_t(S_norm, val_idx),   to_t(R_norm, val_idx),   to_t(T_norm, val_idx)
    S_te, R_te, T_te = to_t(S_norm, test_idx),   to_t(R_norm, test_idx),  to_t(T_norm, test_idx)

    logger.info("Split: train=%d  val=%d  test=%d", len(train_idx), len(val_idx), len(test_idx))

    # ── Build model ──────────────────────────────────────────────────────────
    hidden_dims = [cfg.neurons_per_layer] * cfg.hidden_layers
    model = BladeHeatNet(hidden_dims, cfg.activation).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model: %d×%d %s — %d parameters", cfg.hidden_layers, cfg.neurons_per_layer,
                cfg.activation, n_params)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # ── Training loop ────────────────────────────────────────────────────────
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    history: List[dict] = []
    best_val_loss = float("inf")
    best_state = None

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Data loss
        T_pred = model(S_tr, R_tr)
        loss_data = nn.functional.mse_loss(T_pred, T_tr)

        # PDE loss (Laplace residual on training collocation points)
        loss_pde = torch.tensor(0.0, device=device)
        if cfg.weight_pde > 0:
            res = _laplace_residual(model, S_tr.clone(), R_tr.clone())
            loss_pde = (res ** 2).mean()

        loss = cfg.weight_data * loss_data + cfg.weight_pde * loss_pde
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Validation
        if epoch % 50 == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                T_vl_pred = model(S_vl, R_vl)
                val_loss = nn.functional.mse_loss(T_vl_pred, T_vl).item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            history.append({
                "epoch": epoch,
                "train_loss": loss_data.item(),
                "pde_loss": loss_pde.item() if cfg.weight_pde > 0 else 0.0,
                "val_loss": val_loss,
            })
            logger.info("Epoch %4d | data=%.6f | pde=%.6f | val=%.6f",
                        epoch, loss_data.item(), loss_pde.item() if cfg.weight_pde > 0 else 0.0, val_loss)

    elapsed = time.time() - t0

    # ── Test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        T_te_pred = model(S_te, R_te).cpu().numpy() * T_REF_K   # back to K
        T_te_true = T_te.cpu().numpy() * T_REF_K
    test_mae  = float(np.abs(T_te_pred - T_te_true).mean())
    test_rmse = float(np.sqrt(((T_te_pred - T_te_true) ** 2).mean()))
    ss_res = ((T_te_true - T_te_pred) ** 2).sum()
    ss_tot = ((T_te_true - T_te_true.mean()) ** 2).sum()
    test_r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    logger.info("Test: MAE=%.3f K  RMSE=%.3f K  R²=%.4f", test_mae, test_rmse, test_r2)

    # ── Save checkpoints ──────────────────────────────────────────────────────
    ck_best = {
        "state_dict": best_state,
        "blade_row":  cfg.blade_row_name,
        "epoch_best": history[-1]["epoch"] if history else cfg.epochs,
        "val_loss":   best_val_loss,
        "test_mae":   test_mae,
        "test_rmse":  test_rmse,
        "test_r2":    test_r2,
        "S_max_mm":   float(S_max),
        "R_ref_mm":   float(R_ref),
        "T_ref_K":    T_REF_K,
        "n_params":   n_params,
        "config":     asdict(cfg),
    }
    torch.save(ck_best, cfg.run_dir / "best.pt")
    model.load_state_dict({k: v.clone() for k, v in model.state_dict().items()})
    final_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    ck_final = {**ck_best, "state_dict": final_state}
    torch.save(ck_final, cfg.run_dir / "final.pt")

    # ── Save training log ─────────────────────────────────────────────────────
    result = {
        "status":        "success",
        "blade_row":     cfg.blade_row_name,
        "device":        device,
        "n_train":       int(len(train_idx)),
        "n_val":         int(len(val_idx)),
        "n_test":        int(len(test_idx)),
        "best_val_loss": float(best_val_loss),
        "test_mae_K":    test_mae,
        "test_rmse_K":   test_rmse,
        "test_r2":       test_r2,
        "elapsed_s":     elapsed,
        "n_parameters":  n_params,
        "history":       history,
    }
    (cfg.run_dir / "training_log.json").write_text(json.dumps(result, indent=2))
    logger.info("Saved to %s", cfg.run_dir)
    return result


# ── Fix class name reference ───────────────────────────────────────────────────
BladeExperimentConfig = BladeHeatExperimentConfig


def run_all_blade_rows(epochs: int = 800, device: str = "auto") -> Dict[str, dict]:
    """Train blade heat-transfer PINN for all 4 blade rows."""
    results = {}
    for idx in range(4):
        cfg = BladeHeatExperimentConfig(
            blade_row_index=idx,
            epochs=epochs,
            device=device,
        )
        logger.info("=" * 60)
        logger.info("Training %s", cfg.blade_row_name)
        results[cfg.blade_row_name] = run_blade_experiment(cfg)
    return results


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    results = run_all_blade_rows(epochs=epochs)
    print("\n" + "=" * 60)
    print("BLADE HEAT TRANSFER TRAINING RESULTS")
    print("=" * 60)
    for row, r in results.items():
        if r.get("status") == "success":
            print(f"  {row}: R²={r['test_r2']:.4f}  MAE={r['test_mae_K']:.2f}K  "
                  f"val={r['best_val_loss']:.6f}  device={r['device']}")
        else:
            print(f"  {row}: ERROR — {r.get('reason')}")
