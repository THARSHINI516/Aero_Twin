"""
AeroTwin - testing script (Week 1 + Day 7 Physics Audit)
=========================================================
Loads the trained Week-1 model and evaluates it on:
1. A held-out synthetic validation set (metrics: MAE, RMSE, R^2).
2. A set of explicit sample (X, Y, Z, Time) combinations, printing
   predicted vs. analytical (synthetic ground-truth) temperatures.

Day 7 addition (run_physics_audit):
3. Loads both the baseline and the PINN and computes the PDE residual
   f = T_t - alpha*(T_xx + T_yy + T_zz) on 1,000 fresh collocation
   points, proving the PINN obeys the heat equation.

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

from models.temperature_model import TemperatureNet          # noqa: E402
from utils.preprocessing import (MinMaxScaler,               # noqa: E402
                                 synthetic_temperature,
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


def predict_temperature(model, in_scaler, out_scaler, x, y, z, t) -> float:
    """Predict temperature (synthetic demo units) for one input point."""
    point = np.array([[x, y, z, t]], dtype=np.float32)
    norm = torch.tensor(in_scaler.transform(point))
    with torch.no_grad():
        pred_norm = model(norm).numpy()
    return float(out_scaler.inverse_transform(pred_norm)[0, 0])


def evaluate_on_validation(model, in_scaler, out_scaler, n=5000, seed=7):
    """Metrics on a fresh synthetic hold-out set."""
    inputs, labels = generate_dataset(n_samples=n, seed=seed, noise_std=0.0)
    preds = [predict_temperature(model, in_scaler, out_scaler, *row)
             for row in inputs]
    preds = np.array(preds)
    mae  = float(np.mean(np.abs(preds - labels[:, 0])))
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
        pred  = predict_temperature(model, in_scaler, out_scaler, x, y, z, t)
        exact = float(synthetic_temperature(x, y, z, t))
        print(f"{x:6.2f} {y:6.2f} {z:6.2f} {t:6.2f} "
              f"{pred:12.3f} {exact:12.3f} {pred - exact:9.3f}")

    print("\nNOTE: all values above are from the SYNTHETIC heat-equation")
    print("demonstration dataset, NOT from real turbine measurements.")
    return metrics


# ---------------------------------------------------------------------------
# DAY 7 ADDITION: Physics Audit
# Original Week-1 functions above are unchanged.
# ---------------------------------------------------------------------------

def run_physics_audit():
    """
    Mid-Review Physics Audit
    ========================
    Prove that the trained PINN satisfies the 3D transient heat equation:
        f = T_t - alpha * (T_xx + T_yy + T_zz)  should be near 0

    Reports mean|f| and RMS(f) for the baseline and the PINN on 1,000
    fresh collocation points never seen during training.

    All metrics are from SYNTHETIC analytical heat-equation data.
    They do NOT represent real turbine measurements.
    """
    import math
    print("\n" + "=" * 70)
    print("Day 7 - Mid-Review Physics Audit")
    print("3D heat equation:  f = T_t - alpha*(T_xx + T_yy + T_zz)")
    print("All data: SYNTHETIC analytical solution (NOT real turbine data)")
    print("=" * 70)

    try:
        from physics.heat_equation import heat_equation_residual
        from physics.collocation import sample_collocation
    except ImportError as e:
        print(f"[SKIP] Physics modules not found: {e}")
        print("       Run from backend/ folder with Week-2 modules present.")
        return None

    alpha = DOMAIN["alpha"]  # 0.05 (documented synthetic domain)

    # --- Load baseline ---
    baseline, in_scaler, out_scaler = load_model_and_scalers()
    baseline.eval()

    # --- Load PINN checkpoint ---
    pinn_path = OUTPUT_DIR / "pinn_model.pt"
    if not pinn_path.exists():
        print("[SKIP] pinn_model.pt not found. Run training/train_pinn.py first.")
        return None

    ck = torch.load(pinn_path, map_location="cpu")
    pinn = TemperatureNet()
    pinn.load_state_dict(ck["state_dict"])
    pinn.eval()
    out_min_pinn  = float(ck["out_min"])
    out_span_pinn = float(ck["out_span"])

    # Differentiable baseline wrapper (preserves autograd graph)
    in_min  = torch.tensor(in_scaler.data_min,  dtype=torch.float32)
    in_span = torch.tensor(in_scaler.span,       dtype=torch.float32)
    out_min_b  = float(out_scaler.data_min[0])
    out_span_b = float(out_scaler.span[0])

    def baseline_callable(coords):
        return baseline((coords - in_min) / in_span)

    # --- Fresh collocation points (not used in training) ---
    colloc = sample_collocation(1000, DOMAIN, seed=999)

    # --- Compute PDE residuals ---
    f_baseline = heat_equation_residual(
        baseline_callable, colloc, alpha,
        out_min_b, out_span_b, normalise=False
    ).detach().numpy()

    f_pinn = heat_equation_residual(
        pinn, colloc, alpha,
        out_min_pinn, out_span_pinn, normalise=False
    ).detach().numpy()

    mean_abs_b = float(np.abs(f_baseline).mean())
    rms_b      = float(math.sqrt((f_baseline ** 2).mean()))
    mean_abs_p = float(np.abs(f_pinn).mean())
    rms_p      = float(math.sqrt((f_pinn ** 2).mean()))
    improvement = mean_abs_b / mean_abs_p if mean_abs_p > 0 else float("inf")

    print(f"\n{'Metric':<35}{'Baseline':>12}{'PINN':>12}")
    print("-" * 60)
    print(f"{'Residual mean |f|':<35}{mean_abs_b:>12.4f}{mean_abs_p:>12.4f}")
    print(f"{'Residual RMS  f':<35}{rms_b:>12.4f}{rms_p:>12.4f}")
    print(f"\nPINN enforces heat equation {improvement:.1f}x better than baseline.")

    pde_obeyed     = mean_abs_p < 0.5     # well below characteristic scale ~5
    baseline_worse = mean_abs_p < mean_abs_b
    print(f"\n[{'PASS' if pde_obeyed else 'FAIL'}] "
          f"PINN residual < 0.5 (heat equation mathematically obeyed)")
    print(f"[{'PASS' if baseline_worse else 'FAIL'}] "
          f"PINN residual < baseline residual")
    print("\nNOTE: All metrics from SYNTHETIC data, NOT real turbine measurements.")
    return {
        "baseline_mean_abs": mean_abs_b, "baseline_rms": rms_b,
        "pinn_mean_abs": mean_abs_p,     "pinn_rms": rms_p,
        "improvement_factor": improvement,
        "pde_obeyed": pde_obeyed,
    }


if __name__ == "__main__":
    run_tests()           # original Week-1 baseline tests (unchanged)
    run_physics_audit()   # Day-7 physics audit
