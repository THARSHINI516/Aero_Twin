"""
Day 15 – Model Inspection
=========================
Inspect baseline and PINN architectures, verify checkpoint loading,
check parameter counts, input/output dimensions and normalisation
compatibility. Saves findings to day15_results/model_inspection.json.
"""

import sys, json
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from models.temperature_model import TemperatureNet, count_parameters
from utils.preprocessing import MinMaxScaler

OUTPUTS   = BACKEND / "outputs"
RESULTS   = BACKEND / "day15_results"
RESULTS.mkdir(exist_ok=True)


def load_baseline():
    model = TemperatureNet()
    model.load_state_dict(torch.load(OUTPUTS / "temperature_model.pt", map_location="cpu"))
    model.eval()
    npz = np.load(OUTPUTS / "scalers.npz")
    in_sc  = MinMaxScaler(); in_sc.data_min  = npz["in_min"];  in_sc.span  = npz["in_span"]
    out_sc = MinMaxScaler(); out_sc.data_min = npz["out_min"]; out_sc.span = npz["out_span"]
    return model, in_sc, out_sc


def load_pinn():
    ck = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
    model = TemperatureNet()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def inspect_model(model, name):
    n_params = count_parameters(model)
    layers = []
    for lname, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Tanh)):
            info = {"layer": lname, "type": type(module).__name__}
            if isinstance(module, torch.nn.Linear):
                info["in_features"]  = module.in_features
                info["out_features"] = module.out_features
            layers.append(info)

    # Test forward pass
    x = torch.rand(5, 4)
    with torch.no_grad():
        y = model(x)
    all_finite = bool(torch.all(torch.isfinite(y)).item())

    return {
        "name": name,
        "architecture": "TemperatureNet (4→64→64→64→1, tanh)",
        "n_params": n_params,
        "input_dim": 4,
        "output_dim": 1,
        "forward_pass_finite": all_finite,
        "output_shape": list(y.shape),
        "layers": layers,
    }


def main():
    print("=" * 60)
    print("DAY 15 – MODEL INSPECTION")
    print("=" * 60)

    # --- Baseline ---
    baseline, in_sc, out_sc = load_baseline()
    base_info = inspect_model(baseline, "Baseline MLP (temperature_model.pt)")
    print(f"\nBaseline:  {base_info['n_params']} parameters")
    print(f"  in_scaler  in_min  : {in_sc.data_min}")
    print(f"  in_scaler  in_span : {in_sc.span}")
    print(f"  out_scaler out_min : {out_sc.data_min}  (physical T at norm=0)")
    print(f"  out_scaler out_span: {out_sc.span}  (physical T range)")
    print(f"  Forward pass finite: {base_info['forward_pass_finite']}")

    # --- PINN ---
    pinn, pinn_ck = load_pinn()
    pinn_info = inspect_model(pinn, "PINN (pinn_model.pt)")
    print(f"\nPINN:      {pinn_info['n_params']} parameters")
    print(f"  out_min  : {pinn_ck['out_min']:.5f}")
    print(f"  out_span : {pinn_ck['out_span']:.5f}")
    print(f"  training epochs  : {pinn_ck['config']['epochs']}")
    print(f"  training lbfgs   : {pinn_ck['config']['lbfgs_iters']}")
    print(f"  lambda_physics   : {pinn_ck['config']['lambda_physics']}")
    print(f"  lambda_initial   : {pinn_ck['config']['lambda_initial']}")
    print(f"  lambda_boundary  : {pinn_ck['config']['lambda_boundary']}")
    print(f"  Forward pass finite: {pinn_info['forward_pass_finite']}")

    # Normalisation compatibility check
    base_out_min  = float(out_sc.data_min[0])
    base_out_span = float(out_sc.span[0])
    pinn_out_min  = float(pinn_ck["out_min"])
    pinn_out_span = float(pinn_ck["out_span"])
    compatible = (abs(base_out_min - pinn_out_min) < 1.0 and
                  abs(base_out_span - pinn_out_span) < 1.0)

    print(f"\nNormalisation compatibility:")
    print(f"  Baseline out_min={base_out_min:.4f}  PINN out_min={pinn_out_min:.4f}")
    print(f"  Baseline out_span={base_out_span:.4f}  PINN out_span={pinn_out_span:.4f}")
    print(f"  Compatible for joint evaluation: {compatible}")

    # Save
    result = {
        "baseline": {**base_info,
                     "out_min": base_out_min, "out_span": base_out_span,
                     "in_min": in_sc.data_min.tolist(), "in_span": in_sc.span.tolist()},
        "pinn": {**pinn_info,
                 "out_min": pinn_out_min, "out_span": pinn_out_span,
                 "config": pinn_ck["config"]},
        "normalisation_compatible": compatible,
        "note": "Architectures identical (TemperatureNet). Training objective differs.",
    }
    out_path = RESULTS / "model_inspection.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
