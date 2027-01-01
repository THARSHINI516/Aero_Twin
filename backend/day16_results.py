"""
Day 16 – Results Collector
============================
Loads all Day 16 result files and prints a structured summary.
Does NOT recalculate anything. Reads existing files only.
"""

import sys, json
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
RESULTS = BACKEND / "day16_results"


def load(fname):
    with open(RESULTS / fname) as f:
        return json.load(f)


def main():
    print("=" * 70)
    print("DAY 16 – RESULTS SUMMARY")
    print("=" * 70)

    inv  = load("cfd_inventory.json")
    tv   = load("temperature_validation.json")
    ca   = load("coordinate_analysis.json")
    pc   = load("pinn_compatibility.json")
    cmp  = load("cfd_pinn_comparison.json")
    vr   = load("validation_results.json")

    # ----------------------------------------------------------------
    # 1. CFD inventory
    # ----------------------------------------------------------------
    print(f"\n[1] CFD DATASET INVENTORY")
    print(f"  Total points extracted: {inv['grand_total_pts']:,}")
    print(f"  Files: {inv['n_files']}")
    for fname, fdata in inv["files"].items():
        if "error" in fdata:
            continue
        blade = fdata["blade_row"]
        total_z = sum(z["n_pts"] for z in fdata["zones"].values())
        print(f"  {fname} [{blade}]: {fdata['n_zones']} zones, {total_z:,} pts")

    # ----------------------------------------------------------------
    # 2. Temperature classification
    # ----------------------------------------------------------------
    print(f"\n[2] TEMPERATURE CLASSIFICATION")
    counts = tv["zone_classification_counts"]
    for cls, n in counts.items():
        print(f"  {cls}: {n} zone(s)")
    wt_interp = tv["interpretation"]["WallTemperature_K"]["finding"]
    st_interp = tv["interpretation"]["StaticTemperature_K"]["finding"]
    print(f"  StaticTemperature_K: {st_interp}")
    print(f"  WallTemperature_K:   {wt_interp}")

    # ----------------------------------------------------------------
    # 3. Coordinate analysis
    # ----------------------------------------------------------------
    print(f"\n[3] COORDINATE COMPATIBILITY")
    coord_compat = ca["compatibility_assessment"]["coordinate_system"]["compatibility"]
    time_compat  = ca["compatibility_assessment"]["time_dimension"]["compatibility"]
    print(f"  Coordinate system: {coord_compat}")
    print(f"  Time dimension:    {time_compat}")
    print(f"  PINN domain:       {ca['pinn_domain']}")

    # ----------------------------------------------------------------
    # 4. PINN compatibility
    # ----------------------------------------------------------------
    print(f"\n[4] PINN COMPATIBILITY")
    print(f"  Overall: {pc['overall_compatibility']}")
    print(f"  Blockers: {pc['n_blockers']}")
    print(f"  PINN T range: [{pc['pinn_summary']['output_T_min_K']:.1f},"
          f"{pc['pinn_summary']['output_T_max_K']:.1f}]K (synthetic)")
    print(f"  CFD  T range: [{pc['cfd_summary']['temperature_range_K']}]")
    for b in [c for c in pc["compatibility_checks"] if c["is_blocker"] and not c["compatible"]]:
        print(f"  ✗ BLOCKER: {b['label']}")

    # ----------------------------------------------------------------
    # 5. CFD–PINN comparison
    # ----------------------------------------------------------------
    print(f"\n[5] CFD–PINN COMPARISON")
    print(f"  Comparison performed: {cmp['comparison_performed']}")
    print(f"  Domain overlap: {cmp.get('domain_overlap', 'N/A')}")
    print(f"  MAE:  {cmp.get('mae', 'N/A')}")
    print(f"  RMSE: {cmp.get('rmse', 'N/A')}")
    print(f"  R²:   {cmp.get('r2', 'N/A')}")
    print(f"  Valid CFD pts after T>900K filter: {cmp.get('total_valid_cfd_pts', 0):,}")
    if cmp.get("valid_cfd_points_after_T_filter"):
        for entry in cmp["valid_cfd_points_after_T_filter"]:
            print(f"    {entry['file']} {entry['zone']}: "
                  f"n={entry['n_valid_T']}  "
                  f"T=[{entry['T_min_K']:.1f},{entry['T_max_K']:.1f}]K  "
                  f"mean={entry['T_mean_K']:.1f}K")

    # ----------------------------------------------------------------
    # 6. Validation
    # ----------------------------------------------------------------
    print(f"\n[6] VALIDATION: {vr['n_pass']} PASS / {vr['n_fail']} FAIL  → {vr['overall']}")

    # ----------------------------------------------------------------
    # 7. File listing
    # ----------------------------------------------------------------
    print(f"\n[7] DAY 16 RESULT FILES")
    for p in sorted(RESULTS.iterdir()):
        if p.suffix in (".json", ".csv"):
            print(f"  {p.name:<40} {p.stat().st_size:>8,} bytes")

    print(f"\n  Note: No model_comparison.csv was generated because")
    print(f"  direct CFD–PINN comparison was not scientifically valid.")


if __name__ == "__main__":
    main()
