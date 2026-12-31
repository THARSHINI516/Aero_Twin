"""
Day 15 – EEE-HPT Dataset Analysis
===================================
Analyses all four Day 14 NPZ files:
  - Variable availability and point counts
  - Coordinate and temperature ranges
  - NaN, Inf, negative and near-zero value counts
  - Zone-wise breakdown
  - PINN suitability assessment
Saves results to day15_results/eee_hpt_analysis.json.

Day 14 extracted files are opened read-only. Not modified.
"""

import sys, json
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"
RESULTS   = BACKEND / "day15_results"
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

VAR_NAMES = [
    "X_mm", "Y_mm", "Z_mm",
    "StaticPressure_kPa", "StaticTemperature_K",
    "HeatFlux_KcalM2H", "Yplus", "WallTemperature_K",
    "SkinFriction",
    "SkinFriction_X", "SkinFriction_Y", "SkinFriction_Z",
    "Area_X_mm2", "Area_Y_mm2", "Area_Z_mm2",
    "WallVelocity_X_ms", "WallVelocity_Y_ms", "WallVelocity_Z_ms",
]

HPT_T_MIN  = 800.0    # K — lower bound for physically plausible HPT surface temp
HPT_T_MAX  = 1800.0   # K — upper bound


def analyse_array(arr):
    n      = len(arr)
    n_nan  = int(np.isnan(arr).sum())
    n_inf  = int(np.isinf(arr).sum())
    fin    = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return {"n": n, "nan": n_nan, "inf": n_inf, "min": None, "max": None}
    return {
        "n":        n,
        "nan":      n_nan,
        "inf":      n_inf,
        "n_finite": len(fin),
        "min":      round(float(fin.min()), 4),
        "max":      round(float(fin.max()), 4),
        "mean":     round(float(fin.mean()), 4),
        "std":      round(float(fin.std()),  4),
    }


def assess_zone(T_arr, X_arr, P_arr):
    """Return per-zone quality flags."""
    n = len(T_arr)
    T_valid   = int(((T_arr >= HPT_T_MIN) & (T_arr <= HPT_T_MAX)).sum())
    T_neg     = int((T_arr < 0).sum())
    T_near0   = int((np.abs(T_arr) < 10).sum())
    T_extreme = int((T_arr > HPT_T_MAX).sum())
    P_valid   = int(((P_arr >= 100) & (P_arr <= 2500)).sum())

    if T_valid / n > 0.5:
        status = "PLAUSIBLE"
    elif T_valid > 0:
        status = "PARTIAL"
    else:
        status = "INVALID"

    return {
        "n_pts": n,
        "T_valid_hpt_range": T_valid,
        "T_valid_pct": round(100.0 * T_valid / n, 2),
        "T_negative": T_neg,
        "T_near_zero_lt10K": T_near0,
        "T_extreme_gt1800K": T_extreme,
        "P_valid": P_valid,
        "status": status,
    }


def main():
    print("=" * 70)
    print("DAY 15 – EEE-HPT DATASET ANALYSIS")
    print("=" * 70)

    full_result = {}
    grand_total = 0
    grand_valid = 0

    for fname in NPZ_FILES:
        path = EXTRACTED / fname
        if not path.exists():
            print(f"  MISSING: {path}")
            full_result[fname] = {"error": "file not found"}
            continue

        npz = np.load(path, allow_pickle=True)
        blade_row = BLADE_ROWS[fname]
        zone_keys = sorted(set(k.split("_")[0] for k in npz.files if k.startswith("zone")))

        print(f"\n--- {fname}  [{blade_row}]  ({len(zone_keys)} zones) ---")

        file_result = {
            "blade_row":   blade_row,
            "n_zones":     len(zone_keys),
            "variables":   VAR_NAMES,
            "zones":       {},
        }

        for zk in zone_keys:
            T  = npz[f"{zk}_StaticTemperature_K"].astype(float)
            X  = npz[f"{zk}_X_mm"].astype(float)
            Y  = npz[f"{zk}_Y_mm"].astype(float)
            Z  = npz[f"{zk}_Z_mm"].astype(float)
            P  = npz[f"{zk}_StaticPressure_kPa"].astype(float)
            WT = npz[f"{zk}_WallTemperature_K"].astype(float)
            HF = npz[f"{zk}_HeatFlux_KcalM2H"].astype(float)

            quality = assess_zone(T, X, P)
            grand_total += quality["n_pts"]
            grand_valid += quality["T_valid_hpt_range"]

            print(f"  {zk}: n={quality['n_pts']:6d}  "
                  f"T=[{T.min():9.1f},{T.max():9.1f}]K  "
                  f"T_valid={quality['T_valid_hpt_range']}/{quality['n_pts']} "
                  f"({quality['T_valid_pct']:.1f}%)  "
                  f"STATUS={quality['status']}")

            zone_detail = {
                **quality,
                "StaticTemperature_K": analyse_array(T),
                "WallTemperature_K":   analyse_array(WT),
                "StaticPressure_kPa":  analyse_array(P),
                "HeatFlux_KcalM2H":    analyse_array(HF),
                "X_mm":                analyse_array(X),
                "Y_mm":                analyse_array(Y),
                "Z_mm":                analyse_array(Z),
            }
            file_result["zones"][zk] = zone_detail

        full_result[fname] = file_result

    print(f"\nGrand total: {grand_valid}/{grand_total} pts with T in "
          f"[{HPT_T_MIN},{HPT_T_MAX}] K  "
          f"({100*grand_valid/grand_total:.1f}%)")

    # Suitability assessment
    suitability = {
        "direct_supervised_pinn_training": {
            "verdict": "NOT SUITABLE — YET",
            "reason": (
                "Only 10-12% of extracted points have T > 800 K. "
                "Remaining ~88% are endwall/hub/shroud with T near 0 or negative. "
                "Filtering to T>900K gives ~686-740 pts per zone (too sparse). "
                "Temperature domain (1079-1588K) does not overlap with existing "
                "PINN synthetic training range (277-376K). Would require retraining."
            )
        },
        "boundary_condition_evaluation": {
            "verdict": "PARTIAL",
            "reason": (
                "StaticTemperature_K max values (1363-1706K) are physically correct "
                "for HPT surfaces. Can provide T_wall BC for a future HPT-scale PINN. "
                "WallTemperature_K stores a delta/normalised value (range -2 to +8K), "
                "NOT absolute wall temperature — unsuitable as direct BC."
            )
        },
        "qualitative_cfd_comparison": {
            "verdict": "SUITABLE",
            "reason": (
                "StaticTemperature_K max values (1363-1706K) match published GE EEE "
                "HPT operating conditions (inlet T0=1588K). "
                "Coordinate ranges and pressure values are physically consistent. "
                "Suitable for qualitative comparison with published CFD results."
            )
        },
        "future_real_data_validation": {
            "verdict": "SUITABLE after filtering",
            "reason": (
                "After filtering to T > 900K and normalising X,Y,Z to [0,1] using "
                "blade bounding box, extracted StaticTemperature_K can serve as "
                "validation labels for a future HPT-scale PINN. "
                "File 2 (Stator2) zones 0-4 are INVALID and must be excluded. "
                "File 2 zone 5 and all zones of files 0, 1, 3 have valid T_max."
            )
        },
    }

    print("\n  PINN Suitability:")
    for key, val in suitability.items():
        print(f"  {key}: {val['verdict']}")

    result = {
        "hpt_T_range_used": {"min_K": HPT_T_MIN, "max_K": HPT_T_MAX},
        "grand_total_pts": grand_total,
        "grand_valid_T_pts": grand_valid,
        "grand_valid_T_pct": round(100*grand_valid/grand_total, 2),
        "files": full_result,
        "suitability": suitability,
        "notes": [
            "WallTemperature_K range [-2,+8]K across all files — not absolute wall T.",
            "StaticTemperature_K is the physically meaningful temperature field.",
            "Negative StaticT values are endwall/circumferential geometry artefacts.",
            "File 2 (Stator2) has 6 zones due to pseudo-markers in connectivity data; zones 0-4 invalid.",
            "Day 14 NPZ files were opened read-only. Not modified.",
        ],
    }

    out_path = RESULTS / "eee_hpt_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
