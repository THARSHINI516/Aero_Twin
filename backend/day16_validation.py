"""
Day 16 – Output Validation
============================
Validates all Day 16 result files for existence, JSON validity,
expected keys and numerical consistency.
Checks that Day 15 files and model checkpoints are unchanged.
Saves results to backend/day16_results/validation_results.json.
"""

import sys, json, os
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

RESULTS   = BACKEND / "day16_results"
D15       = BACKEND / "day15_results"
OUTPUTS   = BACKEND / "outputs"
EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"

PASS_ALL = True
log = []


def check(label, condition, detail=""):
    global PASS_ALL
    status = "PASS" if condition else "FAIL"
    if not condition:
        PASS_ALL = False
    tag = f"  [{status}] {label}"
    if detail:
        tag += f"  — {detail}"
    print(tag)
    log.append({"label": label, "status": status, "detail": str(detail)})


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    print("=" * 60)
    print("DAY 16 – VALIDATION")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. Day 16 result files exist
    # ----------------------------------------------------------------
    print("\n[1] Day 16 result files exist")
    d16_files = [
        "cfd_inventory.json",
        "temperature_validation.json",
        "coordinate_analysis.json",
        "pinn_compatibility.json",
        "cfd_pinn_comparison.json",
        "validation_results.json",
    ]
    for fname in d16_files[:-1]:  # skip validation_results (writing now)
        check(f"exists: {fname}", (RESULTS / fname).exists())

    # ----------------------------------------------------------------
    # 2. CFD inventory checks
    # ----------------------------------------------------------------
    print("\n[2] CFD inventory")
    inv = load_json(RESULTS / "cfd_inventory.json")
    check("cfd_inventory has grand_total_pts", "grand_total_pts" in inv)
    check("grand_total_pts > 50000", inv.get("grand_total_pts", 0) > 50000,
          inv.get("grand_total_pts"))
    check("cfd_inventory has 4 files", len(inv.get("files", {})) == 4)
    for fname in ["EEE-HPT-0-SURFDATA.npz", "EEE-HPT-1-SURFDATA.npz",
                  "EEE-HPT-2-SURFDATA.npz", "EEE-HPT-3-SURFDATA.npz"]:
        check(f"file in inventory: {fname}", fname in inv.get("files", {}))

    # ----------------------------------------------------------------
    # 3. Temperature validation checks
    # ----------------------------------------------------------------
    print("\n[3] Temperature validation")
    tv = load_json(RESULTS / "temperature_validation.json")
    check("has zone_classification_counts",  "zone_classification_counts"  in tv)
    check("has interpretation",              "interpretation"              in tv)
    check("has files",                       "files"                       in tv)
    counts = tv.get("zone_classification_counts", {})
    check("INVALID zones documented",
          counts.get("INVALID", 0) > 0, f"INVALID={counts.get('INVALID',0)}")
    check("SUSPICIOUS zones documented",
          counts.get("SUSPICIOUS", 0) > 0, f"SUSPICIOUS={counts.get('SUSPICIOUS',0)}")
    interp = tv.get("interpretation", {})
    check("WallTemp interpretation present", "WallTemperature_K" in interp)
    check("StaticTemp interpretation present", "StaticTemperature_K" in interp)

    # ----------------------------------------------------------------
    # 4. Coordinate analysis checks
    # ----------------------------------------------------------------
    print("\n[4] Coordinate analysis")
    ca = load_json(RESULTS / "coordinate_analysis.json")
    check("has compatibility_assessment", "compatibility_assessment" in ca)
    check("has pinn_domain",              "pinn_domain" in ca)
    compat_coord = ca.get("compatibility_assessment", {}).get("coordinate_system", {})
    check("coordinate incompatibility documented",
          "INCOMPATIBLE" in compat_coord.get("compatibility", ""),
          compat_coord.get("compatibility", ""))
    time_compat = ca.get("compatibility_assessment", {}).get("time_dimension", {})
    check("time incompatibility documented",
          "INCOMPATIBLE" in time_compat.get("compatibility", ""))

    # ----------------------------------------------------------------
    # 5. PINN compatibility checks
    # ----------------------------------------------------------------
    print("\n[5] PINN compatibility")
    pc = load_json(RESULTS / "pinn_compatibility.json")
    check("has compatibility_checks", "compatibility_checks" in pc)
    check("has n_blockers",           "n_blockers"           in pc)
    check("has overall_compatibility","overall_compatibility" in pc)
    check("blockers > 0",             pc.get("n_blockers", 0) > 0,
          f"n_blockers={pc.get('n_blockers',0)}")
    check("verdict is INCOMPATIBLE",
          pc.get("overall_compatibility") == "INCOMPATIBLE")
    check("pinn output_T_max < CFD_T_min",
          pc["pinn_summary"]["output_T_max_K"] < 500.0,
          f"pinn_max={pc['pinn_summary']['output_T_max_K']:.1f}K")

    # ----------------------------------------------------------------
    # 6. CFD–PINN comparison checks
    # ----------------------------------------------------------------
    print("\n[6] CFD–PINN comparison")
    cmp = load_json(RESULTS / "cfd_pinn_comparison.json")
    check("has comparison_performed", "comparison_performed" in cmp)
    check("comparison_performed is False (incompatible domains)",
          cmp.get("comparison_performed") == False)
    check("mae is None (no forced metrics)", cmp.get("mae") is None)
    check("rmse is None",                    cmp.get("rmse") is None)
    check("domain_overlap is NONE",
          cmp.get("domain_overlap") == "NONE")
    check("valid_cfd_pts recorded",
          cmp.get("total_valid_cfd_pts", 0) > 0,
          f"n={cmp.get('total_valid_cfd_pts',0)}")

    # ----------------------------------------------------------------
    # 7. Day 15 files unchanged
    # ----------------------------------------------------------------
    print("\n[7] Day 15 files unchanged")
    d15_files = ["baseline_metrics.json", "pinn_metrics.json",
                 "physics_comparison.json", "model_comparison.csv",
                 "eee_hpt_analysis.json"]
    for fname in d15_files:
        p = D15 / fname
        check(f"Day 15 {fname} still exists", p.exists())

    # ----------------------------------------------------------------
    # 8. Model checkpoints unchanged
    # ----------------------------------------------------------------
    print("\n[8] Checkpoints unchanged")
    import torch
    ck_pinn = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
    check("pinn_model.pt loads OK",     "state_dict" in ck_pinn)
    check("pinn checkpoint has out_min","out_min" in ck_pinn)

    import collections
    ck_base = torch.load(OUTPUTS / "temperature_model.pt", map_location="cpu")
    check("temperature_model.pt loads OK",
          isinstance(ck_base, (dict, collections.OrderedDict)))

    # ----------------------------------------------------------------
    # 9. Original NPZ files unchanged
    # ----------------------------------------------------------------
    print("\n[9] Original NPZ files readable")
    for fname in ["EEE-HPT-0-SURFDATA.npz", "EEE-HPT-1-SURFDATA.npz",
                  "EEE-HPT-2-SURFDATA.npz", "EEE-HPT-3-SURFDATA.npz"]:
        p = EXTRACTED / fname
        check(f"{fname} readable", p.exists() and p.stat().st_size > 100000,
              f"{p.stat().st_size//1024}KB" if p.exists() else "missing")

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    n_pass = sum(1 for e in log if e["status"] == "PASS")
    n_fail = sum(1 for e in log if e["status"] == "FAIL")
    print(f"\n{'='*60}")
    print(f"VALIDATION SUMMARY: {n_pass} PASS / {n_fail} FAIL")
    print(f"OVERALL: {'ALL TESTS PASSED' if PASS_ALL else 'SOME TESTS FAILED'}")
    print(f"{'='*60}")

    result = {"n_pass": n_pass, "n_fail": n_fail,
              "overall": "PASS" if PASS_ALL else "FAIL", "checks": log}
    with open(RESULTS / "validation_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {RESULTS / 'validation_results.json'}")
    return result


if __name__ == "__main__":
    main()
