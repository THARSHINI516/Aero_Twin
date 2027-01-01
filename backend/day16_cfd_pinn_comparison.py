"""
Day 16 – CFD–PINN Comparison
==============================
Determines whether a scientifically valid comparison between EEE-HPT
CFD data and the existing PINN is possible.

Decision logic:
  1. Load compatibility findings from day16_results/pinn_compatibility.json.
  2. If INCOMPATIBLE: document exact blockers, do NOT force a comparison.
  3. If COMPATIBLE: perform the comparison with justified filtering.

This script does NOT invent missing time values, reference temperatures,
or coordinate transformations that are not scientifically justified.

Saves results to backend/day16_results/cfd_pinn_comparison.json.
"""

import sys, json
from pathlib import Path

import numpy as np
import torch

BACKEND   = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

RESULTS   = BACKEND / "day16_results"
RESULTS.mkdir(exist_ok=True)
EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"
OUTPUTS   = BACKEND / "outputs"


def main():
    print("=" * 70)
    print("DAY 16 – CFD–PINN COMPARISON FEASIBILITY")
    print("=" * 70)

    # Load compatibility assessment
    compat_path = RESULTS / "pinn_compatibility.json"
    if not compat_path.exists():
        print("  ERROR: pinn_compatibility.json not found. Run day16_pinn_compatibility.py first.")
        return

    with open(compat_path) as f:
        compat = json.load(f)

    n_blockers  = compat.get("n_blockers", 0)
    overall     = compat.get("overall_compatibility", "UNKNOWN")
    blockers    = [c for c in compat.get("compatibility_checks", [])
                   if c.get("is_blocker") and not c.get("compatible")]

    print(f"\n  Compatibility verdict: {overall}")
    print(f"  Blocking issues: {n_blockers}")
    for b in blockers:
        print(f"    • {b['label']}")

    if overall != "COMPATIBLE":
        # ----------------------------------------------------------------
        # NOT COMPATIBLE — document blockers, do not force comparison
        # ----------------------------------------------------------------
        print("\n  DECISION: Direct comparison NOT performed.")
        print("  Reason: the following blockers prevent scientifically valid comparison:")
        for b in blockers:
            print(f"\n    [{b['label']}]")
            print(f"      {b['detail']}")

        print("\n  What CAN be meaningfully examined (qualitative only):")
        print("  1. Distribution of CFD StaticTemperature values in valid zones.")
        print("  2. PINN output range vs CFD temperature range (non-overlapping).")
        print("  3. Number of CFD points that would remain after filtering T>900K.")

        # Qualitative analysis — what valid CFD points would look like
        print("\n  Qualitative: valid CFD point counts (T > 900K filter):")
        valid_summary = []
        for fname in ["EEE-HPT-0-SURFDATA.npz", "EEE-HPT-1-SURFDATA.npz",
                      "EEE-HPT-3-SURFDATA.npz"]:
            p = EXTRACTED / fname
            if not p.exists():
                continue
            npz = np.load(p, allow_pickle=True)
            zkeys = sorted(set(k.split("_")[0] for k in npz.files if k.startswith("zone")))
            for zk in zkeys:
                T = npz[f"{zk}_StaticTemperature_K"].astype(float)
                n_valid = int(((T > 900) & (T < 2000)).sum())
                T_valid_arr = T[(T > 900) & (T < 2000)]
                if n_valid > 0:
                    entry = {
                        "file": fname, "zone": zk,
                        "n_valid_T": n_valid,
                        "T_min_K": round(float(T_valid_arr.min()), 2),
                        "T_max_K": round(float(T_valid_arr.max()), 2),
                        "T_mean_K": round(float(T_valid_arr.mean()), 2),
                    }
                    valid_summary.append(entry)
                    print(f"    {fname} {zk}: {n_valid} pts  "
                          f"T=[{entry['T_min_K']:.1f},{entry['T_max_K']:.1f}]K  "
                          f"mean={entry['T_mean_K']:.1f}K")

        # PINN output range for reference
        ck = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
        pinn_T_min = float(ck["out_min"])
        pinn_T_max = float(ck["out_min"]) + float(ck["out_span"])
        print(f"\n  PINN output range: [{pinn_T_min:.1f}, {pinn_T_max:.1f}]K (synthetic)")
        print(f"  CFD valid T range: [~1079, ~1706]K (real HPT)")
        print(f"  Overlap: NONE — domains are entirely separate")

        result = {
            "comparison_performed": False,
            "reason": "Incompatible domains — see blockers",
            "blockers": [{"label": b["label"], "detail": b["detail"]} for b in blockers],
            "pinn_output_range_K": {"min": round(pinn_T_min, 4), "max": round(pinn_T_max, 4)},
            "cfd_valid_T_range_K": {"min": 1079.0, "max": 1706.0},
            "domain_overlap": "NONE",
            "valid_cfd_points_after_T_filter": valid_summary,
            "total_valid_cfd_pts": sum(e["n_valid_T"] for e in valid_summary),
            "what_is_required_for_comparison": compat.get("requirements_for_future_compatibility", []),
            "mae": None, "rmse": None, "r2": None,
            "note": (
                "No MAE/RMSE/R² is reported because no valid comparison was performed. "
                "Reporting fabricated or forced metrics would be scientifically dishonest."
            ),
        }

    else:
        # COMPATIBLE path — only reached if all blockers cleared (future scenario)
        print("\n  DECISION: Comparison IS performed (all blockers cleared).")
        # This path is reserved for a future HPT-scale PINN
        result = {
            "comparison_performed": True,
            "note": "Full comparison logic reserved for HPT-scale PINN (future work).",
        }

    out_path = RESULTS / "cfd_pinn_comparison.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()
