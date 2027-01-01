"""
Day 16 – Coordinate Analysis
==============================
Analyses X, Y and Z coordinate ranges from all EEE-HPT NPZ zones.
Evaluates whether CFD coordinates can be mapped to the PINN's [0,1]
normalised input domain and documents all compatibility issues.
Saves results to backend/day16_results/coordinate_analysis.json.

Original NPZ files are read-only. Not modified.
"""

import sys, json
from pathlib import Path

import numpy as np

BACKEND   = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"
RESULTS   = BACKEND / "day16_results"
RESULTS.mkdir(exist_ok=True)

NPZ_FILES = [
    "EEE-HPT-0-SURFDATA.npz",
    "EEE-HPT-1-SURFDATA.npz",
    "EEE-HPT-2-SURFDATA.npz",
    "EEE-HPT-3-SURFDATA.npz",
]

BLADE_ROWS = {
    "EEE-HPT-0-SURFDATA.npz": "HPT_Stator1",
    "EEE-HPT-1-SURFDATA.npz": "HPT_Rotor1",
    "EEE-HPT-2-SURFDATA.npz": "HPT_Stator2",
    "EEE-HPT-3-SURFDATA.npz": "HPT_Rotor2",
}

# PINN input domain (from preprocessing.py DOMAIN)
PINN_DOMAIN = {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0), "t": (0.0, 1.0)}
PINN_ALPHA  = 0.05   # dimensionless demo value


def analyse_coords(X, Y, Z, zone_key):
    """Compute coordinate ranges and assess normalisation feasibility."""
    stats = {}
    for label, arr in [("X_mm", X), ("Y_mm", Y), ("Z_mm", Z)]:
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            stats[label] = {"min": None, "max": None, "span": None}
            continue
        lo, hi = float(fin.min()), float(fin.max())
        stats[label] = {
            "min":  round(lo, 4),
            "max":  round(hi, 4),
            "span": round(hi - lo, 4),
            "mean": round(float(fin.mean()), 4),
            "std":  round(float(fin.std()), 4),
            "n_negative": int((fin < 0).sum()),
        }

    # Check if bounding-box normalisation is feasible
    x_span = stats["X_mm"]["span"] if stats["X_mm"]["span"] else 0
    y_span = stats["Y_mm"]["span"] if stats["Y_mm"]["span"] else 0
    z_span = stats["Z_mm"]["span"] if stats["Z_mm"]["span"] else 0

    # Flag degenerate spans (would cause divide-by-zero)
    degenerate = [ax for ax, sp in [("X", x_span), ("Y", y_span), ("Z", z_span)] if sp < 1e-3]

    normalisation = {
        "method": "min-max per-axis: x_norm = (X - X_min) / (X_max - X_min)",
        "feasible": len(degenerate) == 0,
        "degenerate_axes": degenerate,
        "note": (
            "Min-max normalisation maps each axis independently to [0,1]. "
            "This destroys the physical aspect ratio of the blade geometry "
            "but makes coordinates compatible with the PINN input domain."
        ) if len(degenerate) == 0 else
        f"Cannot normalise — degenerate span on axes: {degenerate}",
    }

    return stats, normalisation


def main():
    print("=" * 70)
    print("DAY 16 – COORDINATE ANALYSIS")
    print("=" * 70)
    print(f"\nPINN input domain: x,y,z ∈ [0,1] (dimensionless unit cube)")
    print(f"CFD coordinate system: X,Y,Z in mm (3D turbine geometry)")

    all_results = {}

    for fname in NPZ_FILES:
        path = EXTRACTED / fname
        if not path.exists():
            all_results[fname] = {"error": "file not found"}
            continue

        npz = np.load(path, allow_pickle=True)
        blade_row = BLADE_ROWS[fname]
        zone_keys = sorted(set(k.split("_")[0] for k in npz.files if k.startswith("zone")))

        print(f"\n--- {fname} [{blade_row}] ---")
        file_result = {"blade_row": blade_row, "zones": {}}

        for zk in zone_keys:
            X = npz[f"{zk}_X_mm"].astype(float)
            Y = npz[f"{zk}_Y_mm"].astype(float)
            Z = npz[f"{zk}_Z_mm"].astype(float)

            stats, norm = analyse_coords(X, Y, Z, zk)
            print(f"  {zk}: X=[{stats['X_mm']['min']:.1f},{stats['X_mm']['max']:.1f}]mm  "
                  f"Y=[{stats['Y_mm']['min']:.1f},{stats['Y_mm']['max']:.1f}]mm  "
                  f"Z=[{stats['Z_mm']['min']:.1f},{stats['Z_mm']['max']:.1f}]mm  "
                  f"norm_feasible={norm['feasible']}")

            file_result["zones"][zk] = {"coordinate_stats": stats, "normalisation": norm}

        all_results[fname] = file_result

    # Global compatibility assessment
    compatibility = {
        "coordinate_units": {
            "cfd": "millimetres (mm)",
            "pinn": "dimensionless [0, 1] unit cube",
            "action_required": "min-max normalisation per axis using zone bounding box",
        },
        "coordinate_system": {
            "cfd": (
                "3D Cartesian (X=axial, Y=tangential/radial, Z=radial/axial) "
                "in physical turbine geometry scale (~300-6500 mm range). "
                "Negative X and Y values present — circumferential wrap-around geometry."
            ),
            "pinn": (
                "Synthetic unit cube [0,1]^3. No physical geometry embedded. "
                "The PINN has NO knowledge of the turbine blade shape."
            ),
            "compatibility": "INCOMPATIBLE for direct mapping without retraining",
            "reason": (
                "The PINN was trained on a uniform synthetic domain with no turbine "
                "geometry. Normalising CFD coordinates to [0,1] and feeding them to "
                "the PINN will produce predictions from a DIFFERENT physical regime "
                "(synthetic heat equation vs real HPT CFD). The comparison would be "
                "meaningless as a validation exercise."
            ),
        },
        "time_dimension": {
            "cfd": "No time dimension — steady-state CFD snapshot",
            "pinn": "Time input t ∈ [0,1] is required",
            "compatibility": "INCOMPATIBLE",
            "reason": (
                "The PINN is time-dependent (T(x,y,z,t) with transient heat equation). "
                "The CFD data is a single steady-state snapshot. "
                "Any chosen t value for the CFD points would be arbitrary — "
                "the PINN output changes significantly with t."
            ),
        },
        "aspect_ratio_distortion": {
            "note": (
                "Min-max normalisation per axis independently distorts the blade geometry. "
                "The blade chord (~6000mm in X) and span (~1000mm in Z) would be "
                "mapped to identical [0,1] ranges, eliminating aspect-ratio information."
            ),
        },
        "overall_verdict": (
            "CFD coordinates CAN be normalised to [0,1] using min-max per axis. "
            "However, feeding these normalised coordinates to the existing PINN "
            "does NOT constitute scientific validation because: "
            "(1) the PINN has no knowledge of turbine geometry, "
            "(2) there is no shared time dimension, "
            "(3) the physical domains are entirely different."
        ),
    }

    result = {
        "pinn_domain": PINN_DOMAIN,
        "files": all_results,
        "compatibility_assessment": compatibility,
    }
    out_path = RESULTS / "coordinate_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
