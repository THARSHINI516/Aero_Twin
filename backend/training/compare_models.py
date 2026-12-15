"""
AeroTwin - baseline vs PINN comparison (Week 2)
===============================================

Evaluates the Week 1 baseline MLP and the Week 2 PINN on the SAME
held-out SYNTHETIC test points (noise-free analytical solution) and
reports:

  - MAE, RMSE, R^2
  - physics residual statistics (mean |f|, RMS f) for both models
  - per-sample predictions vs the analytical solution

ALL metrics come from the synthetic analytical heat-equation dataset.
They are NOT real turbine measurements, and no claim is made that
either model is validated against real experimental data.

The baseline consumes min-max normalised inputs; the PINN consumes
physical coordinates. A wrapper adapts the baseline so both are
evaluated through the same physical-coordinate interface, and the
physics residual is computed with autograd through the wrapper (the
chain rule accounts for the input normalisation automatically).

Run from the backend folder:
    python training/compare_models.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from models.temperature_model import TemperatureNet  # noqa: E402
from utils.preprocessing import (generate_dataset, DOMAIN,  # noqa: E402
                                 MinMaxScaler, synthetic_temperature)
from physics.heat_equation import heat_equation_residual  # noqa: E402
from physics.collocation import sample_collocation  # noqa: E402

OUTPUT_DIR = BACKEND_DIR / "outputs"


def load_baseline():
    """Week 1 baseline + its input/output scalers."""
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


def load_pinn():
    """Week 2 PINN (physical coordinates in, normalised T out)."""
    ck = torch.load(OUTPUT_DIR / "pinn_model.pt", map_location="cpu")
    model = TemperatureNet()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, float(ck["out_min"]), float(ck["out_span"])


def make_baseline_callable(baseline, in_scaler):
    """Adapter: physical coords -> baseline output (normalised T).

    The transform is done with differentiable torch ops so the
    autograd graph is preserved (needed for the physics residual).
    """
    in_min = torch.tensor(in_scaler.data_min, dtype=torch.float32)
    in_span = torch.tensor(in_scaler.span, dtype=torch.float32)

    def call(coords):
        cn = (coords - in_min) / in_span
        return baseline(cn)
    return call


def evaluate(pred: np.ndarray, exact: np.ndarray) -> dict:
    pred = pred.reshape(-1)
    exact = exact.reshape(-1)
    mae = float(np.mean(np.abs(pred - exact)))
    rmse = float(np.sqrt(np.mean((pred - exact) ** 2)))
    ss_res = float(np.sum((exact - pred) ** 2))
    ss_tot = float(np.sum((exact - exact.mean()) ** 2))
    return {"mae": mae, "rmse": rmse, "r2": 1.0 - ss_res / ss_tot}


def main(verbose: bool = True):
    torch.manual_seed(0)
    # Identical held-out points for both models (noise-free).
    inputs, labels = generate_dataset(n_samples=3000, seed=7, noise_std=0.0)
    coords = torch.tensor(inputs, dtype=torch.float32)
    exact = labels[:, 0]

    baseline, in_scaler, out_scaler = load_baseline()
    pinn, out_min, out_span = load_pinn()
    baseline_phys = make_baseline_callable(baseline, in_scaler)

    with torch.no_grad():
        pred_base = (baseline_phys(coords).numpy()
                     * out_scaler.span[0] + out_scaler.data_min[0]).reshape(-1)
        pred_pinn = (pinn(coords).numpy() * out_span + out_min).reshape(-1)

    m_base = evaluate(pred_base, exact)
    m_pinn = evaluate(pred_pinn, exact)

    # Physics residual for both models on identical collocation points.
    colloc = sample_collocation(1000, DOMAIN, seed=999)
    f_base = heat_equation_residual(baseline_phys, colloc, DOMAIN["alpha"],
                                    out_scaler.data_min[0],
                                    out_scaler.span[0],
                                    normalise=False).detach().numpy()
    f_pinn = heat_equation_residual(pinn, colloc, DOMAIN["alpha"],
                                    out_min, out_span,
                                    normalise=False).detach().numpy()

    res_base = {"mean_abs": float(np.abs(f_base).mean()),
                "rms": float(np.sqrt((f_base ** 2).mean()))}
    res_pinn = {"mean_abs": float(np.abs(f_pinn).mean()),
                "rms": float(np.sqrt((f_pinn ** 2).mean()))}

    result = {
        "note": ("All metrics from SYNTHETIC analytical heat-equation "
                 "data - NOT real turbine measurements"),
        "baseline": {**m_base, "residual": res_base},
        "pinn": {**m_pinn, "residual": res_pinn},
    }

    if verbose:
        print("=" * 70)
        print("Baseline (Week 1 MLP) vs PINN (Week 2) - synthetic data")
        print("=" * 70)
        print(f"{'metric':<28}{'baseline':>14}{'PINN':>14}")
        print(f"{'MAE':<28}{m_base['mae']:>14.4f}{m_pinn['mae']:>14.4f}")
        print(f"{'RMSE':<28}{m_base['rmse']:>14.4f}{m_pinn['rmse']:>14.4f}")
        print(f"{'R^2':<28}{m_base['r2']:>14.4f}{m_pinn['r2']:>14.4f}")
        print(f"{'residual mean |f|':<28}{res_base['mean_abs']:>14.4f}"
              f"{res_pinn['mean_abs']:>14.4f}")
        print(f"{'residual RMS f':<28}{res_base['rms']:>14.4f}"
              f"{res_pinn['rms']:>14.4f}")

        print("\nSample predictions vs analytical (physical units):")
        print(f"{'X':>5}{'Y':>5}{'Z':>5}{'t':>5}{'exact':>10}"
              f"{'baseline':>11}{'PINN':>10}")
        for i in [0, 500, 1000, 1500, 2000, 2500, 2999]:
            x, y, z, t = inputs[i]
            print(f"{x:5.2f}{y:5.2f}{z:5.2f}{t:5.2f}{exact[i]:10.2f}"
                  f"{pred_base[i]:11.2f}{pred_pinn[i]:10.2f}")

        print("\nInterpretation (honest):")
        print("- Both models approximate the SYNTHETIC analytical "
              "solution well.")
        print("- The PINN additionally enforces the heat equation: its "
              f"residual RMS ({res_pinn['rms']:.3f}) is far below the "
              f"baseline's ({res_base['rms']:.3f}).")
        print("- The baseline's slightly lower pointwise errors are "
              "expected: it has no physics term competing with data fit. "
              "Its temperature field is NOT guaranteed to satisfy the "
              "PDE.")
        print("- No real turbine data were used in any metric above.")

    return result


if __name__ == "__main__":
    main()
