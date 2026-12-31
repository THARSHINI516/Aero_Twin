"""
Day 15 – PINN Evaluation
=========================
Evaluates the Week 2 PINN checkpoint on the same 3000-point noise-free
synthetic test set used by compare_models.py and day15_baseline_evaluation.py.
Saves results to day15_results/pinn_metrics.json.

Data source: SYNTHETIC analytical 3D heat-equation solution.
NOT real turbine measurements.
"""

import sys, json
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from models.temperature_model import TemperatureNet
from utils.preprocessing import generate_dataset, synthetic_temperature

OUTPUTS = BACKEND / "outputs"
RESULTS = BACKEND / "day15_results"
RESULTS.mkdir(exist_ok=True)

N_TEST = 3000
SEED   = 7


def load_pinn():
    ck = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
    model = TemperatureNet()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, float(ck["out_min"]), float(ck["out_span"]), ck


def compute_metrics(pred, exact):
    pred  = np.asarray(pred).reshape(-1)
    exact = np.asarray(exact).reshape(-1)
    mae  = float(np.mean(np.abs(pred - exact)))
    rmse = float(np.sqrt(np.mean((pred - exact) ** 2)))
    ss_res = float(np.sum((exact - pred) ** 2))
    ss_tot = float(np.sum((exact - exact.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return {"mae": round(mae, 6), "rmse": round(rmse, 6), "r2": round(r2, 6)}


def main():
    print("=" * 60)
    print("DAY 15 – PINN EVALUATION")
    print("=" * 60)

    model, out_min, out_span, ck = load_pinn()

    inputs, _ = generate_dataset(n_samples=N_TEST, seed=SEED, noise_std=0.0)
    x, y, z, t = inputs[:,0], inputs[:,1], inputs[:,2], inputs[:,3]
    exact = synthetic_temperature(x, y, z, t).astype(np.float32)

    coords = torch.tensor(inputs, dtype=torch.float32)
    with torch.no_grad():
        pred_norm = model(coords).numpy().reshape(-1)
    pred = pred_norm * out_span + out_min

    metrics = compute_metrics(pred, exact)
    print(f"  MAE  : {metrics['mae']:.4f}")
    print(f"  RMSE : {metrics['rmse']:.4f}")
    print(f"  R²   : {metrics['r2']:.6f}")
    print(f"  Test pts: {N_TEST}  (noise-free synthetic analytical data)")

    # Checkpoint-stored training metrics for reference
    cfg = ck["config"]
    print(f"\n  Training metrics (stored in checkpoint):")
    print(f"    final_mae  : {cfg.get('final_mae', 'N/A'):.4f}")
    print(f"    final_rmse : {cfg.get('final_rmse', 'N/A'):.4f}")
    print(f"    final_r2   : {cfg.get('final_r2', 'N/A'):.6f}")
    print(f"    residual_mean_abs : {cfg.get('residual_mean_abs', 'N/A'):.4f}")
    print(f"    residual_rms      : {cfg.get('residual_rms', 'N/A'):.5f}")

    # Sample predictions
    print("\n  Sample predictions (physical K-like units):")
    print(f"  {'X':>5} {'Y':>5} {'Z':>5} {'t':>5} {'exact':>9} {'pred':>9} {'err':>8}")
    for i in [0, 300, 600, 900, 1200, 1800, 2400, 2999]:
        err = pred[i] - exact[i]
        print(f"  {inputs[i,0]:5.2f} {inputs[i,1]:5.2f} {inputs[i,2]:5.2f} "
              f"{inputs[i,3]:5.2f} {exact[i]:9.3f} {pred[i]:9.3f} {err:8.4f}")

    result = {
        "model": "PINN (pinn_model.pt)",
        "n_test": N_TEST,
        "seed": SEED,
        "noise_free": True,
        "data_source": "SYNTHETIC analytical 3D heat-equation — NOT real turbine data",
        **metrics,
        "pred_min": round(float(pred.min()), 4),
        "pred_max": round(float(pred.max()), 4),
        "exact_min": round(float(exact.min()), 4),
        "exact_max": round(float(exact.max()), 4),
        "checkpoint_training_metrics": {
            "final_mae": cfg.get("final_mae"),
            "final_rmse": cfg.get("final_rmse"),
            "final_r2": cfg.get("final_r2"),
            "residual_mean_abs": cfg.get("residual_mean_abs"),
            "residual_rms": cfg.get("residual_rms"),
        },
        "training_config": {
            "epochs": cfg.get("epochs"),
            "lbfgs_iters": cfg.get("lbfgs_iters"),
            "lambda_physics": cfg.get("lambda_physics"),
            "lambda_initial": cfg.get("lambda_initial"),
            "lambda_boundary": cfg.get("lambda_boundary"),
        }
    }
    out_path = RESULTS / "pinn_metrics.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
