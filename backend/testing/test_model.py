"""
AeroTwin - testing script (Week 1)
==================================

Loads the trained Week-1 model and evaluates it on:

1. A held-out synthetic validation set (metrics: MAE, RMSE, R^2).
2. A set of explicit sample (X, Y, Z, Time) combinations, printing
   predicted vs. analytical (synthetic ground-truth) temperatures.

The predictions come from a network trained on SYNTHETIC heat-equation
data. They are NOT real turbine blade temperatures.

Run from the backend folder:
    python testing/test_model.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from models.temperature_model import TemperatureNet  # noqa: E402
from utils.preprocessing import (MinMaxScaler, synthetic_temperature,  # noqa: E402
                                generate_dataset, DOMAIN)

OUTPUT_DIR = BACKEND_DIR / "outputs"

# Sample coordinate/time combinations to demo (dimensionless units).
SAMPLE_INPUTS = [
    (0.5, 0.5, 0.5, 0.0),    # domain centre, initial instant
    (0.5, 0.5, 0.5, 0.5),    # centre, mid time
    (0.5, 0.5, 0.5, 1.0),    # centre, final time (transients decayed)
    (0.0, 0.0, 0.0, 0.0),    # corner, initial instant
    (1.0, 1.0, 1.0, 0.0),    # opposite corner, initial instant
    (0.25, 0.75, 0.5, 0.25),
    (0.75, 0.25, 0.5, 0.75),
    (0.9, 0.1, 0.9, 0.1),
]


def load_model_and_scalers():
    """Restore the trained model and both scalers from outputs/."""
    model = TemperatureNet()
    model.load_state_dict(torch.load(OUTPUT_DIR / "temperature_model.pt",
                                      map_location="cpu"))
    model.eval()

    npz = np.load(OUTPUT_DIR / "scalers.npz")
    in_scaler = MinMaxScaler()
    in_scaler.data_min, in_scaler.span = npz["in_min"], npz["in_span"]
    out_scaler = MinMaxScaler()
    out_scaler.data_min, out_scaler.span = npz["out_min"], npz["out_span"]
    return model, in_scaler, out_scaler


def predict_temperature(model, in_scaler, out_scaler,
                         x, y, z, t) -> float:
    """Predict temperature (synthetic demo units) for one input point."""
    point = np.array([[x, y, z, t]], dtype=np.float32)
    norm = torch.tensor(in_scaler.transform(point))
    with torch.no_grad():
        pred_norm = model(norm).numpy()
    return float(out_scaler.inverse_transform(pred_norm)[0, 0])


def evaluate_on_validation(model, in_scaler, out_scaler, n=5000, seed=7):
    """Metrics on a fresh synthetic hold-out set."""
    inputs, labels = generate_dataset(n_samples=n, seed=seed, noise_std=0.0)
    preds = []
    for row in inputs:
        preds.append(predict_temperature(model, in_scaler, out_scaler,
                                         *row))
    preds = np.array(preds)
    mae = float(np.mean(np.abs(preds - labels[:, 0])))
    rmse = float(np.sqrt(np.mean((preds - labels[:, 0]) ** 2)))
    ss_res = float(np.sum((labels[:, 0] - preds) ** 2))
    ss_tot = float(np.sum((labels[:, 0] - labels[:, 0].mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return {"mae": mae, "rmse": rmse, "r2": r2}


def run_tests():
    print("=" * 72)
    print("AeroTwin Week 1 - model testing (SYNTHETIC heat-equation data)")
    print("=" * 72)

    model, in_scaler, out_scaler = load_model_and_scalers()

    metrics = evaluate_on_validation(model, in_scaler, out_scaler)
    print(f"\nHeld-out synthetic set (n=5000, no noise):")
    print(f"  MAE  = {metrics['mae']:.3f}  (temperature units, synthetic)")
    print(f"  RMSE = {metrics['rmse']:.3f}")
    print(f"  R^2  = {metrics['r2']:.4f}")

    print("\nSample predictions (X, Y, Z, Time -> predicted temperature):")
    print(f"{'X':>6} {'Y':>6} {'Z':>6} {'Time':>6} "
          f"{'Predicted':>12} {'Analytical':>12} {'Error':>9}")
    print("-" * 62)
    for (x, y, z, t) in SAMPLE_INPUTS:
        pred = predict_temperature(model, in_scaler, out_scaler, x, y, z, t)
        exact = float(synthetic_temperature(x, y, z, t))
        print(f"{x:6.2f} {y:6.2f} {z:6.2f} {t:6.2f} "
              f"{pred:12.3f} {exact:12.3f} {pred - exact:9.3f}")

    print("\nNOTE: all values above are from the SYNTHETIC heat-equation")
    print("demonstration dataset, NOT from real turbine measurements.")
    return metrics


if __name__ == "__main__":
    run_tests()
