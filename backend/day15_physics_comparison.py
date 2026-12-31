"""
Day 15 – Physics Consistency Comparison
=========================================
Computes 3D heat equation residuals for both models at 1000 collocation
points via PyTorch Autograd, compares them, and saves findings to
day15_results/physics_comparison.json.

PDE evaluated:  f = T_t - alpha*(T_xx + T_yy + T_zz)
For an exact solution f = 0 everywhere.
Lower |f| means better physics consistency.

Data source: SYNTHETIC analytical 3D heat-equation domain.
NOT real turbine measurements.
"""

import sys, json
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from models.temperature_model import TemperatureNet
from utils.preprocessing import MinMaxScaler, DOMAIN
from physics.heat_equation import heat_equation_residual
from physics.collocation import sample_collocation

OUTPUTS = BACKEND / "outputs"
RESULTS = BACKEND / "day15_results"
RESULTS.mkdir(exist_ok=True)

N_COLLOC = 1000
SEED     = 999


def load_baseline():
    model = TemperatureNet()
    model.load_state_dict(torch.load(OUTPUTS / "temperature_model.pt", map_location="cpu"))
    model.eval()
    npz = np.load(OUTPUTS / "scalers.npz")
    in_sc  = MinMaxScaler(); in_sc.data_min  = npz["in_min"];  in_sc.span  = npz["in_span"]
    out_sc = MinMaxScaler(); out_sc.data_min = npz["out_min"]; out_sc.span = npz["out_span"]
    # Wrap baseline to accept physical coords (differentiable transform)
    in_min  = torch.tensor(in_sc.data_min, dtype=torch.float32)
    in_span = torch.tensor(in_sc.span,     dtype=torch.float32)
    def call(c):
        return model((c - in_min) / in_span)
    return call, float(out_sc.data_min[0]), float(out_sc.span[0])


def load_pinn():
    ck = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
    model = TemperatureNet()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, float(ck["out_min"]), float(ck["out_span"])


def residual_stats(f_tensor):
    f = f_tensor.detach().numpy()
    return {
        "mean_abs":   round(float(np.abs(f).mean()), 6),
        "rms":        round(float(np.sqrt((f**2).mean())), 6),
        "max_abs":    round(float(np.abs(f).max()), 6),
        "std":        round(float(f.std()), 6),
        "pct_below_1": round(float((np.abs(f) < 1.0).mean() * 100), 2),
    }


def main():
    print("=" * 60)
    print("DAY 15 – PHYSICS CONSISTENCY COMPARISON")
    print("=" * 60)

    alpha = DOMAIN["alpha"]
    colloc = sample_collocation(N_COLLOC, DOMAIN, seed=SEED)

    baseline_fn, base_out_min, base_out_span = load_baseline()
    pinn,        pinn_out_min, pinn_out_span = load_pinn()

    print(f"\nCollocation points: {N_COLLOC}  alpha={alpha}")
    print(f"PDE: f = T_t - {alpha}*(T_xx + T_yy + T_zz)")

    # Baseline residual
    f_base = heat_equation_residual(baseline_fn, colloc, alpha,
                                    base_out_min, base_out_span, normalise=False)
    stats_base = residual_stats(f_base)

    # PINN residual
    f_pinn = heat_equation_residual(pinn, colloc, alpha,
                                    pinn_out_min, pinn_out_span, normalise=False)
    stats_pinn = residual_stats(f_pinn)

    # Improvement ratio
    ratio_mean = stats_base["mean_abs"] / stats_pinn["mean_abs"] if stats_pinn["mean_abs"] > 0 else float("inf")
    ratio_rms  = stats_base["rms"]      / stats_pinn["rms"]      if stats_pinn["rms"]      > 0 else float("inf")

    print(f"\n  {'Metric':<26} {'Baseline':>12} {'PINN':>12} {'Improvement':>14}")
    print(f"  {'mean |f|':<26} {stats_base['mean_abs']:>12.4f} {stats_pinn['mean_abs']:>12.4f} {ratio_mean:>12.1f}×")
    print(f"  {'RMS f':<26} {stats_base['rms']:>12.4f} {stats_pinn['rms']:>12.4f} {ratio_rms:>12.1f}×")
    print(f"  {'max |f|':<26} {stats_base['max_abs']:>12.4f} {stats_pinn['max_abs']:>12.4f}")
    print(f"  {'std f':<26} {stats_base['std']:>12.4f} {stats_pinn['std']:>12.4f}")
    print(f"  {'% points |f|<1':<26} {stats_base['pct_below_1']:>11.1f}% {stats_pinn['pct_below_1']:>11.1f}%")

    print("\n  Interpretation:")
    print(f"  - PINN residual mean|f| is {ratio_mean:.1f}× lower than baseline.")
    print(f"  - PINN residual RMS is {ratio_rms:.1f}× lower than baseline.")
    print(f"  - PyTorch Autograd computes T_t, T_xx, T_yy, T_zz via")
    print(f"    nested torch.autograd.grad calls (create_graph=True).")
    print(f"  - Lower residual means better satisfaction of the heat equation.")
    print(f"  - Neither model has been validated against real HPT measurements.")
    print(f"  - All residuals computed on SYNTHETIC domain (alpha={alpha},")
    print(f"    unit cube, dimensionless demo units).")

    result = {
        "pde": "T_t - alpha*(T_xx + T_yy + T_zz) = 0",
        "alpha": alpha,
        "n_collocation": N_COLLOC,
        "seed": SEED,
        "data_source": "SYNTHETIC analytical domain — NOT real turbine data",
        "differentiation_method": "PyTorch Autograd (torch.autograd.grad, create_graph=True)",
        "baseline": stats_base,
        "pinn": stats_pinn,
        "pinn_improvement": {
            "mean_abs_ratio": round(ratio_mean, 2),
            "rms_ratio": round(ratio_rms, 2),
        },
        "limitations": [
            "Residuals computed on synthetic domain, not real HPT conditions.",
            "Lower residual on synthetic domain does not guarantee real-world accuracy.",
            "alpha=0.05 is a demo value, not a physical turbine material property.",
        ]
    }
    out_path = RESULTS / "physics_comparison.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
