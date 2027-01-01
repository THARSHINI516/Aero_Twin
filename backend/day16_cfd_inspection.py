"""
Day 16 – CFD Dataset Inspection
=================================
Loads all four EEE-HPT NPZ files, generates a complete inventory of
available variables and zone statistics for every zone in every file.
Saves results to backend/day16_results/cfd_inventory.json.

Original NPZ files are opened read-only and are not modified.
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


def array_stats(arr):
    """Compute min, max, mean, std, nan count, inf count for a 1-D array."""
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    fin   = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return {"min": None, "max": None, "mean": None, "std": None,
                "nan": n_nan, "inf": n_inf, "n_finite": 0}
    return {
        "min":      round(float(fin.min()), 6),
        "max":      round(float(fin.max()), 6),
        "mean":     round(float(fin.mean()), 6),
        "std":      round(float(fin.std()),  6),
        "nan":      n_nan,
        "inf":      n_inf,
        "n_finite": int(len(fin)),
    }


def inspect_zone(npz, zone_key):
    """Return stats for all 18 variables in one zone."""
    # Collect all variable arrays for this zone
    var_keys = [k for k in npz.files if k.startswith(zone_key + "_")]
    zone_data = {"n_vars": len(var_keys), "variables": {}}
    n_pts = None
    for vk in sorted(var_keys):
        var_name = vk[len(zone_key) + 1:]  # strip "zoneN_"
        arr = npz[vk].astype(float)
        if n_pts is None:
            n_pts = len(arr)
        zone_data["variables"][var_name] = array_stats(arr)
    zone_data["n_pts"] = n_pts if n_pts is not None else 0
    return zone_data


def main():
    print("=" * 70)
    print("DAY 16 – CFD DATASET INSPECTION")
    print("=" * 70)

    inventory = {}
    grand_total = 0

    for fname in NPZ_FILES:
        path = EXTRACTED / fname
        if not path.exists():
            print(f"  MISSING: {fname}")
            inventory[fname] = {"error": "file not found"}
            continue

        npz = np.load(path, allow_pickle=True)
        blade_row = BLADE_ROWS[fname]
        zone_keys = sorted(set(k.split("_")[0] for k in npz.files if k.startswith("zone")))

        print(f"\n--- {fname}  [{blade_row}]  ({len(zone_keys)} zones) ---")

        file_data = {
            "blade_row":    blade_row,
            "n_zones":      len(zone_keys),
            "file_size_kb": round(path.stat().st_size / 1024, 1),
            "zones": {},
        }

        for zk in zone_keys:
            zdata = inspect_zone(npz, zk)
            grand_total += zdata["n_pts"]
            n = zdata["n_pts"]
            T  = zdata["variables"].get("StaticTemperature_K", {})
            X  = zdata["variables"].get("X_mm", {})
            print(f"  {zk}: n={n:6d}  "
                  f"X=[{X.get('min','?'):.1f},{X.get('max','?'):.1f}]mm  "
                  f"T=[{T.get('min','?'):.1f},{T.get('max','?'):.1f}]K  "
                  f"vars={zdata['n_vars']}")
            file_data["zones"][zk] = zdata

        inventory[fname] = file_data

    result = {
        "grand_total_pts": grand_total,
        "n_files": len(NPZ_FILES),
        "files": inventory,
    }

    out_path = RESULTS / "cfd_inventory.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nTotal points: {grand_total:,}")
    print(f"Saved: {out_path}")
    return result


if __name__ == "__main__":
    main()
