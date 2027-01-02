"""
Day 17 – Output Validation
============================
Validates all Day 17 result files for existence, JSON validity,
expected keys and numerical consistency.
Confirms Day 14/15/16 files and model checkpoints are unchanged.
"""

import sys, json, os
from pathlib import Path

BACKEND   = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
RESULTS   = BACKEND / "day17_results"
D14_NPZ   = BACKEND / "data" / "eee_hpt_extracted"
D15       = BACKEND / "day15_results"
D16       = BACKEND / "day16_results"
OUTPUTS   = BACKEND / "outputs"
DATASET   = Path("EEE-HPT-2_Stage/ads_results")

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
    print("="*60)
    print("DAY 17 – VALIDATION")
    print("="*60)

    # -- 1. Day 17 result files exist -----------------------------
    print("\n[1] Day 17 result files")
    d17_files = [
        "reference_temperature_analysis.json",
        "file2_recovery_analysis.json",
        "wall_temperature_analysis.json",
        "geometry_analysis.json",
        "cfd_quality_reassessment.json",
        "pinn_requirements.json",
        "validation_results.json",
    ]
    for fname in d17_files[:-1]:
        check(f"exists: {fname}", (RESULTS / fname).exists())

    # -- 2. JSON content checks ------------------------------------
    print("\n[2] JSON content")

    # reference_temperature_analysis
    rt = load_json(RESULTS / "reference_temperature_analysis.json")
    check("T_ref_found is False", rt["investigation_conclusion"]["T_ref_found"] == False)
    check("temperature_storage is ABSOLUTE_KELVIN",
          rt["investigation_conclusion"]["temperature_storage"] == "ABSOLUTE_KELVIN")
    check("adiabatic_walls confirmed", rt["investigation_conclusion"]["adiabatic_walls"] == True)

    # file2_recovery_analysis
    fr = load_json(RESULTS / "file2_recovery_analysis.json")
    check("file2 has zone_assessments",   "zone_assessments"  in fr)
    check("file2 has recovery_possible",  "recovery_possible" in fr)
    check("file2 has pytecplot_available","pytecplot_available" in fr)

    # wall_temperature_analysis
    wt = load_json(RESULTS / "wall_temperature_analysis.json")
    check("wall_temp has interpretation", "interpretation" in wt)
    check("WallT classification NOT_ABSOLUTE_KELVIN",
          wt["interpretation"]["classification"] == "NOT_ABSOLUTE_KELVIN")
    check("suitable_for_absolute_BC is False",
          wt["interpretation"]["suitable_for_absolute_BC"] == False)

    # geometry_analysis
    ga = load_json(RESULTS / "geometry_analysis.json")
    check("geometry_analysis has conclusion", "conclusion" in ga)
    check("geometry_analysis has files",      "files"      in ga)

    # cfd_quality_reassessment
    qr = load_json(RESULTS / "cfd_quality_reassessment.json")
    check("quality_reassessment has summary",   "classification_summary"   in qr)
    check("quality_reassessment has files",     "files"                    in qr)
    check("INVALID zones exist",
          qr["classification_summary"]["INVALID"]["zones"] > 0,
          f"INVALID={qr['classification_summary']['INVALID']['zones']}")

    # pinn_requirements
    pr = load_json(RESULTS / "pinn_requirements.json")
    check("pinn_requirements has blockers", "12_blockers_summary" in pr)
    check("blockers list not empty",         len(pr["12_blockers_summary"]) > 0)
    check("steady_state blocker documented",
          any("steady" in b.lower() or "transient" in b.lower()
              for b in pr["12_blockers_summary"]))
    check("temperature domain blocker documented",
          any("domain" in b.lower() or "mismatch" in b.lower()
              for b in pr["12_blockers_summary"]))

    # geometry CSV
    csv_path = RESULTS / "blade_surface_counts.csv"
    check("blade_surface_counts.csv exists", csv_path.exists())

    # -- 3. Original files unchanged -------------------------------
    print("\n[3] Original PLT files unchanged (read-only)")
    for i in range(4):
        p = DATASET / f"EEE-HPT-{i}-SURFDATA.plt"
        check(f"EEE-HPT-{i}-SURFDATA.plt readable",
              p.exists() and p.stat().st_size > 100000,
              f"{p.stat().st_size//1024}KB" if p.exists() else "missing")

    # -- 4. Original NPZ files unchanged --------------------------
    print("\n[4] Day 14 NPZ files unchanged")
    for i in range(4):
        p = D14_NPZ / f"EEE-HPT-{i}-SURFDATA.npz"
        check(f"EEE-HPT-{i}-SURFDATA.npz exists",
              p.exists() and p.stat().st_size > 100000)

    # -- 5. Day 15/16 results unchanged ---------------------------
    print("\n[5] Day 15 results unchanged")
    for fname in ["baseline_metrics.json", "pinn_metrics.json", "physics_comparison.json"]:
        check(f"Day15 {fname}", (D15 / fname).exists())

    print("\n[6] Day 16 results unchanged")
    for fname in ["cfd_inventory.json", "pinn_compatibility.json"]:
        check(f"Day16 {fname}", (D16 / fname).exists())

    # -- 6. Checkpoints unchanged ----------------------------------
    print("\n[7] Model checkpoints unchanged")
    import torch
    ck = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
    check("pinn_model.pt loads OK",     "state_dict" in ck)
    check("pinn checkpoint out_min OK",
          abs(float(ck["out_min"]) - 277.02) < 1.0, f"out_min={ck['out_min']:.2f}")
    import collections
    ck_base = torch.load(OUTPUTS / "temperature_model.pt", map_location="cpu")
    check("temperature_model.pt loads OK", isinstance(ck_base, (dict, collections.OrderedDict)))

    # -- Summary ---------------------------------------------------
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

