"""
Day 17 – Results Collector
============================
Loads all Day 17 result files and prints a structured summary.
Does NOT recalculate anything. Reads existing files only.
"""

import sys, json
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
RESULTS = BACKEND / "day17_results"


def load(fname):
    with open(RESULTS / fname) as f:
        return json.load(f)


def main():
    print("="*70)
    print("DAY 17 – RESULTS SUMMARY")
    print("="*70)

    rt = load("reference_temperature_analysis.json")
    fr = load("file2_recovery_analysis.json")
    wt = load("wall_temperature_analysis.json")
    ga = load("geometry_analysis.json")
    qr = load("cfd_quality_reassessment.json")
    pr = load("pinn_requirements.json")
    vr = load("validation_results.json")

    # -- 1. Reference temperature ---------------------------------
    print(f"\n[1] REFERENCE TEMPERATURE INVESTIGATION")
    inv = rt["investigation_conclusion"]
    print(f"  T_ref found:              {inv['T_ref_found']}")
    print(f"  Temperature storage:      {inv['temperature_storage']}")
    print(f"  Adiabatic walls:          {inv['adiabatic_walls']}")
    print(f"  Wall heat flux:           {rt['solver_reference_values'].get('dynamic_temperature_scale_K', '?')}K (dynamic scale)")
    print(f"  Evidence: {inv['evidence'][:100]}")

    # -- 2. File 2 recovery ---------------------------------------
    print(f"\n[2] FILE 2 RECOVERY")
    print(f"  True zone markers:    {fr['true_zone_count']}")
    print(f"  False positives:      {fr['false_positive_count']}")
    print(f"  Recoverable zones:    {fr['n_recoverable_zones']}")
    print(f"  pytecplot available:  {fr['pytecplot_available']}")
    print(f"  Recovery possible:    {fr['recovery_possible']}")

    # -- 3. WallTemperature_K -------------------------------------
    print(f"\n[3] WALLTEMPERATURE_K")
    print(f"  Classification:       {wt['interpretation']['classification']}")
    print(f"  Suitable for abs BC:  {wt['interpretation']['suitable_for_absolute_BC']}")
    print(f"  Most likely meaning:  {wt['interpretation']['most_likely_physical_meaning'][:100]}")

    # -- 4. Geometry analysis --------------------------------------
    print(f"\n[4] GEOMETRY ANALYSIS")
    print(f"  Hub pts: {ga['hub_geometry_pts']}, Shroud pts: {ga['shroud_geometry_pts']}")
    print(f"  Separation feasible: {ga['conclusion']['separation_feasibility'][:100]}")

    # -- 5. Quality reassessment -----------------------------------
    print(f"\n[5] QUALITY REASSESSMENT")
    for cls, data in qr["classification_summary"].items():
        print(f"  {cls:<22}: {data['zones']:2d} zones  {data['total_pts']:7,} pts")

    # -- 6. PINN requirements --------------------------------------
    print(f"\n[6] FUTURE PINN REQUIREMENTS")
    for i, b in enumerate(pr["12_blockers_summary"], 1):
        print(f"  Blocker {i}: {b[:80]}")
    pts = pr["10_minimum_viable_dataset"]["available_points"]["total_T_filtered"]
    print(f"  Minimum viable dataset: {pts} pts (T>900K filter)")

    # -- 7. Validation ---------------------------------------------
    print(f"\n[7] VALIDATION: {vr['n_pass']} PASS / {vr['n_fail']} FAIL  -> {vr['overall']}")

    # -- File listing ----------------------------------------------
    print(f"\n[8] DAY 17 RESULT FILES")
    for p in sorted(RESULTS.iterdir()):
        if p.suffix in (".json", ".csv"):
            print(f"  {p.name:<45} {p.stat().st_size:>8,} bytes")


if __name__ == "__main__":
    main()

