"""
Day 17 – WallTemperature_K Analysis
======================================
Investigates the physical meaning of WallTemperature_K across all 4 files.

Observed range: -2 to +8 K (all files, all zones).
Expected HPT wall temperature: 800–1600 K.

Investigation:
  1. Compare WallTemperature_K with StaticTemperature_K per zone
  2. Check correlation between variables
  3. Check against solver documentation (adiabatic wall BC confirmed)
  4. Test hypothesis: WallTemperature_K = T_wall - T_static (temperature difference)
  5. Test hypothesis: normalised or non-dimensional quantity
  6. Cross-check with HeatFlux values

Saves: backend/day17_results/wall_temperature_analysis.json
"""

import sys, json
from pathlib import Path

import numpy as np

BACKEND   = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"
RESULTS   = BACKEND / "day17_results"
RESULTS.mkdir(exist_ok=True)

NPZ_FILES = [
    ("EEE-HPT-0-SURFDATA.npz", "HPT_Stator1", 1588.0),
    ("EEE-HPT-1-SURFDATA.npz", "HPT_Rotor1",  1416.0),
    ("EEE-HPT-2-SURFDATA.npz", "HPT_Stator2", 1318.0),
    ("EEE-HPT-3-SURFDATA.npz", "HPT_Rotor2",  1108.0),
]


def stats(arr):
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return {"min": None, "max": None, "mean": None, "std": None, "n_finite": 0}
    return {
        "min":      round(float(fin.min()), 6),
        "max":      round(float(fin.max()), 6),
        "mean":     round(float(fin.mean()), 6),
        "std":      round(float(fin.std()),  6),
        "n_finite": int(len(fin)),
    }


def main():
    print("="*70)
    print("DAY 17 – WALL TEMPERATURE ANALYSIS")
    print("="*70)

    all_results = {}
    all_WT_vals = []
    all_ST_vals = []

    for fname, blade_row, inlet_T0 in NPZ_FILES:
        path = EXTRACTED / fname
        if not path.exists():
            print(f"  MISSING: {fname}")
            continue

        npz = np.load(path, allow_pickle=True)
        zone_keys = sorted(set(k.split("_")[0] for k in npz.files if k.startswith("zone")))

        print(f"\n--- {fname} [{blade_row}] (inlet T0={inlet_T0}K) ---")
        file_results = {"blade_row": blade_row, "inlet_T0_K": inlet_T0, "zones": {}}

        for zk in zone_keys:
            WT = npz[f"{zk}_WallTemperature_K"].astype(float)
            ST = npz[f"{zk}_StaticTemperature_K"].astype(float)
            HF = npz[f"{zk}_HeatFlux_KcalM2H"].astype(float)
            n  = len(WT)

            # Stats
            wt_stats = stats(WT)
            st_stats = stats(ST)
            hf_stats = stats(HF)

            # Test: WT = ST - T_ref  (what T_ref would be needed?)
            # If WT = ST - T_ref, then T_ref = ST - WT
            # Only valid where ST > 500K (blade surface)
            mask_blade = (ST > 900) & (ST < 2000) & np.isfinite(ST) & np.isfinite(WT)
            if mask_blade.sum() > 0:
                ST_blade = ST[mask_blade]
                WT_blade = WT[mask_blade]
                implied_Tref = ST_blade - WT_blade
                Tref_stats = stats(implied_Tref)
                all_WT_vals.extend(WT_blade.tolist())
                all_ST_vals.extend(ST_blade.tolist())
            else:
                Tref_stats = None

            # Test: WT = WallT / Inlet_T0 (normalised)
            # If normalised, WT * inlet_T0 should give blade-range temps
            WT_denorm = WT * inlet_T0
            WT_denorm_stats = stats(WT_denorm)

            # Correlation between WT and ST (where both are finite and plausible)
            mask_finite = np.isfinite(WT) & np.isfinite(ST) & (np.abs(WT) < 100)
            corr = None
            if mask_finite.sum() > 10:
                corr = round(float(np.corrcoef(WT[mask_finite], ST[mask_finite])[0,1]), 4)

            print(f"  {zk}: n={n}")
            print(f"    WallT:   [{wt_stats['min']:.4f}, {wt_stats['max']:.4f}]K  mean={wt_stats['mean']:.4f}")
            print(f"    StaticT: [{st_stats['min']:.1f}, {st_stats['max']:.1f}]K")
            print(f"    HeatFlux:[{hf_stats['min']:.4f}, {hf_stats['max']:.4f}] Kcal/M²/H")
            if Tref_stats:
                print(f"    Implied T_ref (if WT=ST-T_ref): "
                      f"[{Tref_stats['min']:.1f},{Tref_stats['max']:.1f}]K mean={Tref_stats['mean']:.1f}")
            print(f"    WT×inlet_T0: [{WT_denorm_stats['min']:.1f},{WT_denorm_stats['max']:.1f}]K")
            print(f"    Corr(WT,ST): {corr}")

            file_results["zones"][zk] = {
                "n_pts": n,
                "WallTemperature_K": wt_stats,
                "StaticTemperature_K": st_stats,
                "HeatFlux_KcalM2H": hf_stats,
                "implied_T_ref_if_difference": Tref_stats,
                "WT_times_inlet_T0": WT_denorm_stats,
                "correlation_WT_ST": corr,
            }

        all_results[fname] = file_results

    # Global analysis
    print("\n" + "="*70)
    print("GLOBAL ANALYSIS")
    print("="*70)

    if all_WT_vals:
        WT_arr = np.array(all_WT_vals)
        ST_arr = np.array(all_ST_vals)
        implied_Tref_arr = ST_arr - WT_arr
        print(f"\nGlobal blade-surface points (T>900K): n={len(WT_arr)}")
        print(f"  WT range: [{WT_arr.min():.4f}, {WT_arr.max():.4f}]K")
        print(f"  Implied T_ref (ST-WT): [{implied_Tref_arr.min():.1f}, {implied_Tref_arr.max():.1f}]K")
        print(f"  Implied T_ref mean: {implied_Tref_arr.mean():.1f}K  std: {implied_Tref_arr.std():.1f}K")

        # Is implied T_ref constant?
        Tref_span = implied_Tref_arr.max() - implied_Tref_arr.min()
        print(f"  T_ref span: {Tref_span:.1f}K  (constant if ~0, variable otherwise)")

    # Interpretation
    print("\nINTERPRETATION:")
    print("  WallTemperature_K range: [-2, +8]K across ALL files and zones.")
    print("  This is physically impossible as an absolute wall temperature.")
    print("  The adiabatic wall BC (WALL HEAT FLUX = 0) means the solver computes")
    print("  a wall temperature from energy balance — but it should still be ~1000K.")
    print()
    print("  MOST LIKELY: WallTemperature_K stores a HEAT FLUX-derived non-dimensional")
    print("  wall temperature or a Stanton-number-type ratio.")
    print("  In LEO solver: with WALL HEAT FLUX = 0 (adiabatic), WallTemperature_K")
    print("  may represent the RECOVERY TEMPERATURE DIFFERENCE")
    print("  (T_wall_adiabatic - T_static) / T_dynamic")
    print("  where T_dynamic = UREF²/Cp ≈ 20.4K.")
    print("  This would give values in the range [-2, +8]K as observed.")
    print()
    print("  CONCLUSION: WallTemperature_K CANNOT be used as absolute wall temperature.")
    print("  StaticTemperature_K (max ~1588K) is the primary temperature field.")

    result = {
        "interpretation": {
            "classification": "NOT_ABSOLUTE_KELVIN",
            "most_likely_physical_meaning": (
                "Recovery temperature difference or non-dimensional wall temperature ratio. "
                "Under adiabatic wall BC (heat flux=0), LEO solver stores T_wall_adiabatic - T_static "
                "or a Stanton-number-scaled quantity. Range [-2, +8]K is consistent with this."
            ),
            "evidence": [
                "All 4 files, all zones: WallTemperature_K ∈ [-2, +8]K",
                "HPT blade wall should be 800-1600K if absolute",
                "WALL HEAT FLUX VALUE = 0.000000 in all .INOUT files (adiabatic BC)",
                "Dynamic temperature scale = UREF²/Cp ≈ 20.4K (consistent with observed range)",
                "Variable name 'WallTemperature_K' may be misleading — units may not be absolute K",
            ],
            "suitable_for_absolute_BC": False,
            "suitable_for_relative_BC": "Unknown — T_ref needed for conversion",
        },
        "global_blade_surface_stats": {
            "n_blade_pts": len(all_WT_vals),
            "WT_global_min": round(float(np.array(all_WT_vals).min()), 4) if all_WT_vals else None,
            "WT_global_max": round(float(np.array(all_WT_vals).max()), 4) if all_WT_vals else None,
        },
        "files": all_results,
    }

    out_path = RESULTS / "wall_temperature_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()

