"""
Day 15 – Baseline Model Evaluation
====================================
Evaluates the Week 1 baseline MLP on the same 3000-point noise-free
synthetic test set used by compare_models.py.
Saves results to day15_results/baseline_metrics.json.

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
from utils.preprocessing import MinMaxScaler, generate_dataset, synthetic_temperature

OUTPUTS = BACKEND / "outputs"
RESULTS = BACKEND / "day15_results"
RESULTS.mkdir(exist_ok=True)

N_TEST  = 3000
SEED    = 7       # same seed as compare_models.py


def load_baseline():
    model = TemperatureNet()
    model.load_state_dict(torch.load(OUTPUTS / "temperature_model.pt", map_location="cpu"))
    model.eval()
    npz = np.load(OUTPUTS / "scalers.npz")
    in_sc  = MinMaxScaler(); in_sc.data_min  = npz["in_min"];  in_sc.span  = npz["in_span"]
    out_sc = MinMaxScaler(); out_sc.data_min = npz["out_min"]; out_sc.span = npz["out_span"]
    return model, in_sc, out_sc


def compute_metrics(pred, exact):
    pred  = np.asarray(pred).reshape(-1)
    exact = np.asarray(exact).reshape(-1)
    mae  = float(np.mean(np.abs(pred - exact)))
    rmse = float(np.sqrt(np.mean((pred - exact) ** 2)))
    ss_res = float(np.sum((exact - pred) ** 2))
    ss_tot = float(np.sum((exact - exact.mean()) ** 2))
    r2   = 1.0 - ss_res / ss_tot
    return {"mae": round(mae, 6), "rmse": round(rmse, 6), "r2": round(r2, 6)}


def main():
    print("=" * 60)
    print("DAY 15 – BASELINE EVALUATION")
    print("=" * 60)

    model, in_sc, out_sc = load_baseline()

    # Generate noise-free test set (identical to compare_models.py)
    inputs, _ = generate_dataset(n_samples=N_TEST, seed=SEED, noise_std=0.0)
    x, y, z, t = inputs[:,0], inputs[:,1], inputs[:,2], inputs[:,3]
    exact = synthetic_temperature(x, y, z, t).astype(np.float32)

    coords = torch.tensor(inputs, dtype=torch.float32)
    coords_norm = torch.tensor(in_sc.transform(inputs), dtype=torch.float32)

    with torch.no_grad():
        pred_norm = model(coords_norm).numpy().reshape(-1)
    pred = pred_norm * out_sc.span[0] + out_sc.data_min[0]

    metrics = compute_metrics(pred, exact)
    print(f"  MAE  : {metrics['mae']:.4f}")
    print(f"  RMSE : {metrics['rmse']:.4f}")
    print(f"  R²   : {metrics['r2']:.6f}")
    print(f"  Test pts: {N_TEST}  (noise-free synthetic analytical data)")

    # Sample predictions
    print("\n  Sample predictions (physical K-like units):")
    print(f"  {'X':>5} {'Y':>5} {'Z':>5} {'t':>5} {'exact':>9} {'pred':>9} {'err':>8}")
    for i in [0, 300, 600, 900, 1200, 1800, 2400, 2999]:
        err = pred[i] - exact[i]
        print(f"  {inputs[i,0]:5.2f} {inputs[i,1]:5.2f} {inputs[i,2]:5.2f} "
              f"{inputs[i,3]:5.2f} {exact[i]:9.3f} {pred[i]:9.3f} {err:8.4f}")

    result = {
        "model": "Baseline MLP (temperature_model.pt)",
        "n_test": N_TEST,
        "seed": SEED,
        "noise_free": True,
        "data_source": "SYNTHETIC analytical 3D heat-equation — NOT real turbine data",
        **metrics,
        "pred_min": round(float(pred.min()), 4),
        "pred_max": round(float(pred.max()), 4),
        "exact_min": round(float(exact.min()), 4),
        "exact_max": round(float(exact.max()), 4),
    }
    out_path = RESULTS / "baseline_metrics.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
