"""
Day 16 – Temperature Validation
=================================
Analyses StaticTemperature_K and WallTemperature_K across all zones.
Classifies each zone as VALID, SUSPICIOUS or INVALID.
Investigates whether temperatures are absolute Kelvin, differences,
reference-relative or normalised values.
Saves results to backend/day16_results/temperature_validation.json.

No values are removed or modified. Original NPZ files are read-only.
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

# HPT known operating conditions (from EEE-HPT.json, Day 11)
HPT_T_INLET  = 1588.0   # K  inlet total temperature
HPT_T_OUTLET = 1079.0   # K  stage 2 rotor exit static temperature
HPT_T_VALID  = (800.0, 1800.0)   # plausible surface temperature range [K]
WALL_T_ABSOLUTE_MIN = 500.0      # K — any T_wall below this is suspicious for HPT


def classify_static_temperature(T_arr, blade_row):
    """
    Classify the StaticTemperature_K array for one zone.
    Returns classification, evidence, and percentile stats.
    """
    fin   = T_arr[np.isfinite(T_arr)]
    n     = len(T_arr)
    n_fin = len(fin)
    if n_fin == 0:
        return "INVALID", "All values are NaN or Inf", {}

    t_min = float(fin.min())
    t_max = float(fin.max())
    n_neg     = int((fin < 0).sum())
    n_near0   = int((np.abs(fin) < 10).sum())
    n_extreme = int((fin > 2000).sum())
    n_valid   = int(((fin >= HPT_T_VALID[0]) & (fin <= HPT_T_VALID[1])).sum())
    valid_pct = round(100.0 * n_valid / n_fin, 2)

    pcts = {str(p): round(float(np.percentile(fin, p)), 2) for p in [0, 1, 5, 25, 50, 75, 95, 99, 100]}

    # Classification logic
    if n_extreme > 0 and t_max > 2000:
        classification = "INVALID"
        reason = (f"T_max={t_max:.1f}K exceeds physical maximum (>2000K). "
                  f"Values ~{t_max:.0f}K are likely mesh indices or "
                  f"connectivity table data misread as temperatures.")
    elif valid_pct == 0.0 and t_max < 10.0:
        classification = "INVALID"
        reason = (f"All values in [0, {t_max:.2f}]K — near-absolute-zero "
                  f"temperatures are physically impossible for any gas-turbine surface. "
                  f"These are likely normalised values (dimensionless) or garbled data.")
    elif n_neg > 0 and valid_pct < 5.0:
        classification = "SUSPICIOUS"
        reason = (f"{n_neg}/{n_fin} negative values present. "
                  f"Only {valid_pct}% of points are in HPT range ({HPT_T_VALID[0]}-{HPT_T_VALID[1]}K). "
                  f"Bimodal distribution: ~88% near 0K (endwall), ~12% near HPT range. "
                  f"Endwall cells likely store T-T_ref (differential temperature) not absolute T.")
    elif valid_pct >= 5.0:
        if n_neg > 0:
            classification = "SUSPICIOUS"
            reason = (f"{valid_pct}% of points in HPT range ({HPT_T_VALID[0]}-{HPT_T_VALID[1]}K). "
                      f"But {n_neg} negative values present — endwall/hub points "
                      f"likely store differential or normalised temperature.")
        else:
            classification = "POTENTIALLY_VALID"
            reason = (f"{valid_pct}% of points in expected HPT surface range. "
                      f"T_max={t_max:.1f}K consistent with HPT operating conditions "
                      f"(inlet T0={HPT_T_INLET}K, outlet T≈{HPT_T_OUTLET}K).")
    else:
        classification = "SUSPICIOUS"
        reason = (f"T range [{t_min:.1f}, {t_max:.1f}]K. "
                  f"Only {valid_pct}% in HPT range. Requires further investigation.")

    return classification, reason, {
        "n": n, "n_finite": n_fin,
        "min": round(t_min, 4), "max": round(t_max, 4),
        "mean": round(float(fin.mean()), 4), "std": round(float(fin.std()), 4),
        "n_negative": n_neg, "n_near_zero_lt10K": n_near0,
        "n_extreme_gt2000K": n_extreme,
        "n_valid_hpt_range": n_valid, "valid_hpt_pct": valid_pct,
        "percentiles": pcts,
    }


def classify_wall_temperature(WT_arr):
    """
    WallTemperature_K classification.
    Observed range across all files: [-2, +8]K — clearly not absolute.
    """
    fin = WT_arr[np.isfinite(WT_arr)]
    if len(fin) == 0:
        return "INVALID", "All NaN/Inf", {}
    wt_min = float(fin.min())
    wt_max = float(fin.max())
    wt_rng = wt_max - wt_min

    if wt_max < WALL_T_ABSOLUTE_MIN:
        if wt_rng < 20.0:
            classification = "NOT_ABSOLUTE_KELVIN"
            reason = (f"Range [{wt_min:.4f}, {wt_max:.4f}]K (span={wt_rng:.4f}K). "
                      f"Physical HPT wall temperature should be 800-1600K. "
                      f"This variable stores a dimensionless, normalised or "
                      f"differential wall temperature (likely T_wall/T_ref - 1 or similar). "
                      f"NOT suitable as an absolute temperature boundary condition.")
        else:
            classification = "SUSPICIOUS"
            reason = f"Range [{wt_min:.4f}, {wt_max:.4f}]K — below expected HPT wall range."
    else:
        classification = "POTENTIALLY_VALID"
        reason = f"Range [{wt_min:.4f}, {wt_max:.4f}]K — within HPT wall temperature range."

    return classification, reason, {
        "min": round(wt_min, 6), "max": round(wt_max, 6),
        "mean": round(float(fin.mean()), 6), "std": round(float(fin.std()), 6),
        "span": round(wt_rng, 6),
        "n_finite": len(fin),
    }


def main():
    print("=" * 70)
    print("DAY 16 – TEMPERATURE VALIDATION")
    print("=" * 70)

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
            T  = npz[f"{zk}_StaticTemperature_K"].astype(float)
            WT = npz[f"{zk}_WallTemperature_K"].astype(float)

            cls_T,  reason_T,  stats_T  = classify_static_temperature(T, blade_row)
            cls_WT, reason_WT, stats_WT = classify_wall_temperature(WT)

            print(f"  {zk}: StaticT → {cls_T}")
            print(f"         WallT  → {cls_WT}")
            print(f"         StaticT stats: [{stats_T.get('min','?')}, {stats_T.get('max','?')}]K  "
                  f"valid={stats_T.get('n_valid_hpt_range','?')}/{stats_T.get('n','?')}")

            file_result["zones"][zk] = {
                "StaticTemperature_K": {
                    "classification": cls_T,
                    "reason": reason_T,
                    **stats_T,
                },
                "WallTemperature_K": {
                    "classification": cls_WT,
                    "reason": reason_WT,
                    **stats_WT,
                },
            }

        all_results[fname] = file_result

    # Summary counts
    counts = {"POTENTIALLY_VALID": 0, "SUSPICIOUS": 0, "INVALID": 0, "NOT_ABSOLUTE_KELVIN": 0}
    for fdata in all_results.values():
        if "error" in fdata:
            continue
        for zdata in fdata["zones"].values():
            cls = zdata["StaticTemperature_K"]["classification"]
            counts[cls] = counts.get(cls, 0) + 1

    print(f"\nStaticTemperature_K zone classification summary:")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    # Temperature interpretation findings
    interpretation = {
        "StaticTemperature_K": {
            "finding": "MIXED — bimodal distribution in all zones",
            "blade_surface_pts": (
                "~10-12% of points per zone have T in [800,1800]K — these are "
                "genuine CFD blade/endwall surface temperatures in absolute Kelvin."
            ),
            "endwall_pts": (
                "~88% of points have |T| < 100K or T < 0. These are most likely "
                "endwall and hub/shroud cells where the CFD stores T-T_ref "
                "(differential temperature relative to an unknown reference), "
                "or they represent a normalised quantity. Without CFD post-processing "
                "documentation the exact interpretation cannot be confirmed."
            ),
            "file2_invalid_zones": (
                "File 2 zones 0,2,3,4: T≈6400K or T≈0-2K — confirmed garbled "
                "(connectivity tables misread as temperature data)."
            ),
        },
        "WallTemperature_K": {
            "finding": "NOT absolute Kelvin in any zone",
            "evidence": (
                "Range is -2 to +8K across all 4 files and all zones. "
                "An HPT blade wall temperature of -2K is physically impossible. "
                "This variable likely stores a non-dimensional wall temperature "
                "ratio (e.g. (T_wall - T_cold)/(T_hot - T_cold)) or a normalised "
                "cooling effectiveness. It is NOT usable as an absolute wall temperature."
            ),
        },
        "reference_temperature_required": (
            "To convert near-zero StaticTemperature_K values to absolute Kelvin, "
            "the CFD reference temperature T_ref is needed. "
            "This is not available in the extracted NPZ files or the EEE-HPT.json. "
            "No conversion should be attempted without this value."
        ),
    }

    result = {
        "zone_classification_counts": counts,
        "interpretation": interpretation,
        "files": all_results,
    }
    out_path = RESULTS / "temperature_validation.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
