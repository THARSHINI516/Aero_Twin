"""
Day 16 – PINN Compatibility Check
====================================
Inspects the existing PINN checkpoint and scalers. Determines whether
CFD EEE-HPT data is compatible with the existing PINN for validation.
Saves results to backend/day16_results/pinn_compatibility.json.

PINN checkpoint and scalers are read-only. Not modified.
"""

import sys, json
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from models.temperature_model import TemperatureNet, count_parameters
from utils.preprocessing import MinMaxScaler, DOMAIN

OUTPUTS = BACKEND / "outputs"
RESULTS = BACKEND / "day16_results"
RESULTS.mkdir(exist_ok=True)

EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"


def load_pinn():
    ck = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
    model = TemperatureNet()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def load_scalers():
    npz = np.load(OUTPUTS / "scalers.npz")
    in_sc  = MinMaxScaler(); in_sc.data_min  = npz["in_min"];  in_sc.span  = npz["in_span"]
    out_sc = MinMaxScaler(); out_sc.data_min = npz["out_min"]; out_sc.span = npz["out_span"]
    return in_sc, out_sc


def check_cfd_sample_ranges():
    """Read actual CFD coordinate and temperature ranges from NPZ files."""
    npz_files = [
        ("EEE-HPT-0-SURFDATA.npz", "HPT_Stator1"),
        ("EEE-HPT-1-SURFDATA.npz", "HPT_Rotor1"),
        ("EEE-HPT-3-SURFDATA.npz", "HPT_Rotor2"),
    ]
    x_ranges, y_ranges, z_ranges, t_ranges = [], [], [], []
    for fname, blade in npz_files:
        p = EXTRACTED / fname
        if not p.exists():
            continue
        npz = np.load(p, allow_pickle=True)
        zone_keys = sorted(set(k.split("_")[0] for k in npz.files if k.startswith("zone")))
        for zk in zone_keys:
            X = npz[f"{zk}_X_mm"].astype(float)
            Y = npz[f"{zk}_Y_mm"].astype(float)
            Z = npz[f"{zk}_Z_mm"].astype(float)
            fin_X = X[np.isfinite(X)]; fin_Y = Y[np.isfinite(Y)]; fin_Z = Z[np.isfinite(Z)]
            if len(fin_X): x_ranges.append((float(fin_X.min()), float(fin_X.max())))
            if len(fin_Y): y_ranges.append((float(fin_Y.min()), float(fin_Y.max())))
            if len(fin_Z): z_ranges.append((float(fin_Z.min()), float(fin_Z.max())))

    global_x = (min(r[0] for r in x_ranges), max(r[1] for r in x_ranges)) if x_ranges else (None, None)
    global_y = (min(r[0] for r in y_ranges), max(r[1] for r in y_ranges)) if y_ranges else (None, None)
    global_z = (min(r[0] for r in z_ranges), max(r[1] for r in z_ranges)) if z_ranges else (None, None)
    return global_x, global_y, global_z


def main():
    print("=" * 70)
    print("DAY 16 – PINN COMPATIBILITY CHECK")
    print("=" * 70)

    pinn, ck = load_pinn()
    in_sc, out_sc = load_scalers()

    # PINN details
    n_params = count_parameters(pinn)
    out_min   = float(ck["out_min"])
    out_span  = float(ck["out_span"])
    out_max   = out_min + out_span

    print(f"\nPINN checkpoint: pinn_model.pt")
    print(f"  Architecture : TemperatureNet (4→64→64→64→1, tanh)")
    print(f"  Parameters   : {n_params}")
    print(f"  Input        : (x, y, z, t) — dimensionless [0,1]")
    print(f"  Output       : normalised T ∈ [0,1]")
    print(f"  Output domain: T_physical = T_norm × {out_span:.3f} + {out_min:.3f}")
    print(f"                 = [{out_min:.2f}, {out_max:.2f}] K-like (synthetic units)")
    print(f"  Training data: SYNTHETIC analytical heat-equation")
    print(f"  alpha        : {ck['domain']['alpha']} (dimensionless demo)")
    print(f"  Domain       : unit cube [0,1]^3 × [0,1] (dimensionless)")

    # CFD coordinate ranges
    gx, gy, gz = check_cfd_sample_ranges()
    print(f"\nCFD coordinate ranges (files 0,1,3):")
    print(f"  X: [{gx[0]:.1f}, {gx[1]:.1f}] mm")
    print(f"  Y: [{gy[0]:.1f}, {gy[1]:.1f}] mm")
    print(f"  Z: [{gz[0]:.1f}, {gz[1]:.1f}] mm")

    # Compatibility checks
    checks = []

    def chk(label, compatible, detail, blocker=False):
        print(f"  {'✓' if compatible else '✗'} {label}: {detail}")
        checks.append({"label": label, "compatible": compatible,
                        "detail": detail, "is_blocker": blocker})

    print("\n  Compatibility checks:")
    chk("Input dimensionality",
        True,
        "Both PINN and CFD use 3D spatial + 1 temporal coordinate.")

    chk("Coordinate units",
        False,
        "PINN: dimensionless [0,1]. CFD: mm (~-85 to 6600mm). "
        "Min-max normalisation required but destroys physical aspect ratio.",
        blocker=False)

    chk("Coordinate domain meaning",
        False,
        "PINN synthetic unit cube has NO embedded turbine geometry. "
        "CFD coordinates describe real 3D HPT blade surfaces. "
        "A normalised CFD point maps to a DIFFERENT region of the PINN domain.",
        blocker=True)

    chk("Time dimension",
        False,
        "CFD is steady-state (no time). PINN requires t ∈ [0,1]. "
        "Any chosen t is arbitrary and changes PINN output significantly.",
        blocker=True)

    chk("Temperature domain",
        False,
        f"PINN trained on T=[{out_min:.1f},{out_max:.1f}]K (synthetic, ~room temperature). "
        f"CFD StaticT=[1079,1706]K (real HPT). Domains do not overlap.",
        blocker=True)

    chk("Temperature quantity",
        False,
        "PINN predicts T(x,y,z,t) from synthetic heat equation. "
        "CFD provides StaticTemperature from a Navier-Stokes simulation. "
        "Different governing equations, different physical meaning.",
        blocker=True)

    chk("No-time steady CFD workaround",
        False,
        "Setting t=0 or t=1 to approximate steady-state is not justified: "
        "the PINN's t=0 is an initial condition, not a physical steady state.",
        blocker=True)

    blockers = [c for c in checks if c["is_blocker"] and not c["compatible"]]
    n_blockers = len(blockers)

    print(f"\n  Blockers: {n_blockers}")
    print(f"  Overall compatibility: {'COMPATIBLE' if n_blockers == 0 else 'INCOMPATIBLE'}")

    if n_blockers > 0:
        print(f"\n  Direct CFD–PINN comparison is NOT scientifically valid because:")
        for b in blockers:
            print(f"    • {b['label']}: {b['detail'][:80]}...")

    # What would be needed
    requirements = [
        "A PINN retrained on the HPT temperature scale (1079–1706K) with HPT geometry.",
        "CFD coordinate normalisation using the true HPT blade bounding box.",
        "A steady-state formulation (remove t input, or fix t to a justified value).",
        "Verification that CFD StaticTemperature is the same quantity as PINN T output.",
        "Knowledge of the CFD reference temperature to interpret near-zero zone values.",
    ]

    result = {
        "pinn_summary": {
            "checkpoint": "pinn_model.pt",
            "architecture": "TemperatureNet (4→64→64→64→1, tanh)",
            "n_params": n_params,
            "input_domain": "dimensionless [0,1]^3 × [0,1]",
            "output_T_min_K": round(out_min, 4),
            "output_T_max_K": round(out_max, 4),
            "training_data": "SYNTHETIC analytical heat-equation",
            "alpha": ck["domain"]["alpha"],
        },
        "cfd_summary": {
            "coordinate_units": "mm",
            "x_range_mm": list(gx),
            "y_range_mm": list(gy),
            "z_range_mm": list(gz),
            "time_dimension": "NONE — steady-state CFD",
            "temperature_range_K": "1079–1706 (valid points)",
        },
        "compatibility_checks": checks,
        "n_blockers": n_blockers,
        "overall_compatibility": "INCOMPATIBLE" if n_blockers > 0 else "COMPATIBLE",
        "requirements_for_future_compatibility": requirements,
        "conclusion": (
            "Direct CFD–PINN comparison is NOT scientifically valid. "
            "The existing PINN cannot be validated against EEE-HPT CFD data "
            "without retraining on the HPT temperature scale and domain."
        ),
    }

    out_path = RESULTS / "pinn_compatibility.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
