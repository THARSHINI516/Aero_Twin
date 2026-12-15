"""
AeroTwin - PINN training script (Week 2)
=========================================

Trains a Physics-Informed Neural Network by combining:

  - supervised data loss on the (SYNTHETIC) analytical dataset,
  - physics residual loss on collocation points (3D heat equation),
  - initial-condition loss (t = 0 slice, targets from the analytical
    solution),
  - boundary-condition loss (domain faces, targets from the same
    solution).

Total = data + lambda_physics * physics
            + lambda_initial  * initial
            + lambda_boundary * boundary

The network is the SAME TemperatureNet architecture as the Week 1
baseline (4 -> 64 -> 64 -> 64 -> 1, tanh) - the PINN-ness comes from
the training loss, not the architecture. The baseline remains
available for comparison (training/train.py).

All training data are SYNTHETIC (documented analytical heat-equation
solution). Nothing here is validated against real turbine
measurements.

Run from the backend folder:
    python training/train_pinn.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from models.temperature_model import TemperatureNet  # noqa: E402
from utils.preprocessing import (generate_dataset, DOMAIN,  # noqa: E402
                                 MinMaxScaler)
from physics.collocation import (sample_collocation,  # noqa: E402
                                 sample_initial, sample_boundary)
from physics.losses import total_loss  # noqa: E402
from physics.heat_equation import (heat_equation_residual,  # noqa: E402
                                    RESIDUAL_SCALE)

OUTPUT_DIR = BACKEND_DIR / "outputs"

# ----------------------------- configuration ------------------------------
PINN_CONFIG = {
    "epochs": 4000,
    "lbfgs_iters": 1200,
    "learning_rate": 1e-3,
    "n_data": 4000,            # supervised (synthetic, noisy) points
    "n_collocation": 4000,     # interior space-time points for the PDE
    "n_initial": 2000,
    "n_boundary": 2400,         # 400 per face
    "lambda_physics": 1.0,
    "lambda_initial": 2.0,
    "lambda_boundary": 2.0,
    "seed": 42,
    "data_noise_std": 0.5,     # same sensor-like noise as the baseline
}
# ---------------------------------------------------------------------------


def build_training_tensors(config: dict, out_scaler: MinMaxScaler):
    """Create all point sets (kept separate from each other)."""
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    # Supervised data (synthetic, noisy) - physical coords + labels.
    inputs, labels = generate_dataset(
        n_samples=config["n_data"], seed=config["seed"],
        noise_std=config["data_noise_std"])
    data_coords = torch.tensor(inputs, dtype=torch.float32)
    data_targets = torch.tensor(
        out_scaler.transform(labels), dtype=torch.float32)

    colloc = sample_collocation(config["n_collocation"], DOMAIN,
                                seed=111)
    initial = sample_initial(config["n_initial"], DOMAIN, seed=112)
    boundary = sample_boundary(config["n_boundary"], DOMAIN, seed=113)
    return data_coords, data_targets, colloc, initial, boundary


def train_pinn(verbose: bool = True) -> dict:
    config = dict(PINN_CONFIG)

    # Output scaler: use the SAME one as the baseline so both models
    # map normalised output -> physical temperature identically.
    npz = np.load(OUTPUT_DIR / "scalers.npz")
    out_scaler = MinMaxScaler()
    out_scaler.data_min, out_scaler.span = npz["out_min"], npz["out_span"]
    out_min, out_span = float(out_scaler.data_min[0]), float(out_scaler.span[0])

    (data_coords, data_targets, colloc, initial,
     boundary) = build_training_tensors(config, out_scaler)

    model = TemperatureNet()
    history = []
    alpha = DOMAIN["alpha"]

    def run_training(lr: float, epochs: int, lambda_physics: float,
                     base_epoch: int, tag: str):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        hist = []
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad()
            loss, comps = total_loss(
                model, data_coords, data_targets, colloc, initial,
                boundary, out_min, out_span, alpha,
                lambda_physics=lambda_physics,
                lambda_initial=config["lambda_initial"],
                lambda_boundary=config["lambda_boundary"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            comps["epoch"] = base_epoch + epoch
            comps["phase"] = tag
            hist.append(comps)
            if not np.isfinite(comps["total"]):
                return hist, False
            if verbose and (epoch == 1 or epoch % 500 == 0):
                print(f"[{tag}] ep {comps['epoch']:4d} | total {comps['total']:.5f} | "
                      f"data {comps['data']:.5f} | "
                      f"physics {comps['physics']:.5f} | "
                      f"ic {comps['initial']:.5f} | "
                      f"bc {comps['boundary']:.5f}")
        return hist, True

    def loss_closure_factory():
        def closure():
            optimizer_lbfgs.zero_grad()
            loss, comps = total_loss(
                model, data_coords, data_targets, colloc, initial,
                boundary, out_min, out_span, alpha,
                lambda_physics=config["lambda_physics"],
                lambda_initial=config["lambda_initial"],
                lambda_boundary=config["lambda_boundary"])
            loss.backward()
            comps["epoch"] = len(history) + 1
            history.append(comps)
            _last["comps"] = comps
            return loss
        return closure

    # Phase A (curriculum): fit data + IC + BC first, physics OFF.
    h, stable = run_training(config["learning_rate"], 2000, 0.0, 0,
                             "pretrain")
    history.extend(h)

    # Phase B: physics-informed training with every loss active.
    if stable:
        h, stable = run_training(config["learning_rate"],
                                 config["epochs"],
                                 config["lambda_physics"],
                                 len(history), "pinn")
        history.extend(h)
    if not stable:
        # Unstable training: retry once at half the learning rate.
        print("Training became unstable (NaN/Inf). Retrying with "
              f"lr = {config['learning_rate'] / 2}.")
        model = TemperatureNet()
        history = []
        h, stable = run_training(config["learning_rate"] / 2, 2000, 0.0,
                                 0, "pretrain")
        history.extend(h)
        if stable:
            h, stable = run_training(config["learning_rate"] / 2,
                                     config["epochs"],
                                     config["lambda_physics"],
                                     len(history), "pinn")
            history.extend(h)
        if not stable:
            raise RuntimeError("PINN training remained unstable even at "
                               "reduced learning rate.")

    # Phase 2: L-BFGS refinement (sharpens the IC/BC fit).
    if config.get("lbfgs_iters", 0) > 0:
        _last = {}
        optimizer_lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=0.5,
            max_iter=config["lbfgs_iters"],
            max_eval=config["lbfgs_iters"] * 2,
            history_size=50,
            line_search_fn="strong_wolfe")
        closure = loss_closure_factory()
        if verbose:
            print(f"\nL-BFGS refinement ({config['lbfgs_iters']} iters)...")
        optimizer_lbfgs.step(closure)
        if verbose and _last.get("comps"):
            c = _last["comps"]
            print(f"L-BFGS final | total {c['total']:.5f} | "
                  f"data {c['data']:.5f} | physics {c['physics']:.5f} | "
                  f"ic {c['initial']:.5f} | bc {c['boundary']:.5f}")
        if not np.isfinite(history[-1]["total"]):
            raise RuntimeError("L-BFGS refinement diverged.")

    # ---------------------- final evaluation (hold-out) ---------------------
    test_inputs, test_labels = generate_dataset(
        n_samples=3000, seed=7, noise_std=0.0)   # noise-free hold-out
    model.eval()
    with torch.no_grad():
        pred_norm = model(torch.tensor(test_inputs,
                                       dtype=torch.float32)).numpy()
    pred = (pred_norm * out_span + out_min).reshape(-1)   # (N,)
    exact = test_labels[:, 0]                              # (N,)
    mae = float(np.mean(np.abs(pred - exact)))
    rmse = float(np.sqrt(np.mean((pred - exact) ** 2)))
    ss_res = float(np.sum((exact - pred) ** 2))
    ss_tot = float(np.sum((exact - exact.mean()) ** 2))

    # Physics residual statistics on fresh collocation points.
    fresh = sample_collocation(1000, DOMAIN, seed=999)
    f = heat_equation_residual(model, fresh, alpha, out_min, out_span,
                               normalise=False)
    f_np = f.detach().numpy()

    # ------------------------------ artefacts -------------------------------
    config["final_mae"] = mae
    config["final_rmse"] = rmse
    config["final_r2"] = 1.0 - ss_res / ss_tot
    config["residual_mean_abs"] = float(np.abs(f_np).mean())
    config["residual_rms"] = float(np.sqrt((f_np ** 2).mean()))
    config["residual_scale"] = RESIDUAL_SCALE
    config["data_source"] = ("SYNTHETIC analytical 3D heat-equation "
                             "solution - NOT real turbine measurements")

    torch.save({"state_dict": model.state_dict(),
                "config": config,
                "out_min": out_min, "out_span": out_span,
                "domain": DOMAIN}, OUTPUT_DIR / "pinn_model.pt")
    with open(OUTPUT_DIR / "pinn_training_history.json", "w") as fh:
        json.dump(history, fh)

    if verbose:
        print("\nPINN hold-out evaluation (synthetic, noise-free):")
        print(f"  MAE  = {mae:.4f}")
        print(f"  RMSE = {rmse:.4f}")
        print(f"  R^2  = {config['final_r2']:.4f}")
        print(f"  Physics residual: mean|f| = {config['residual_mean_abs']:.4f},"
              f" RMS f = {config['residual_rms']:.4f} (physical units)")
        print(f"\nSaved: {OUTPUT_DIR / 'pinn_model.pt'}")
    return config


if __name__ == "__main__":
    train_pinn()
