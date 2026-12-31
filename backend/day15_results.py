"""
Day 15 – Results Collector and Display
========================================
Loads all saved Day 15 result files and generates:
  - Baseline vs PINN comparison table (console + model_comparison.csv)
  - EEE-HPT analysis summary
Does NOT recalculate anything — reads existing result files only.
"""

import sys, json, csv
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
RESULTS = BACKEND / "day15_results"


def load(fname):
    with open(RESULTS / fname) as f:
        return json.load(f)


def main():
    print("=" * 70)
    print("DAY 15 – RESULTS SUMMARY")
    print("=" * 70)

    bm = load("baseline_metrics.json")
    pm = load("pinn_metrics.json")
    pc = load("physics_comparison.json")
    ib = load("inference_benchmark.json")
    ea = load("eee_hpt_analysis.json")

    # ----------------------------------------------------------------
    # 1. Model comparison table
    # ----------------------------------------------------------------
    print("\n╔══════════════════════════════════════════════════════════════════╗")
    print("║          BASELINE vs PINN — EVALUATION RESULTS                  ║")
    print("╠══════════════════════════════════════════════════════════════════╣")
    print(f"║  {'Metric':<32} {'Baseline':>14} {'PINN':>14} ║")
    print("╠══════════════════════════════════════════════════════════════════╣")

    rows = [
        ("MAE (K-like units)",       bm["mae"],                        pm["mae"]),
        ("RMSE (K-like units)",      bm["rmse"],                       pm["rmse"]),
        ("R²",                        bm["r2"],                         pm["r2"]),
        ("Residual mean |f|",        pc["baseline"]["mean_abs"],       pc["pinn"]["mean_abs"]),
        ("Residual RMS f",           pc["baseline"]["rms"],            pc["pinn"]["rms"]),
        ("Residual max |f|",         pc["baseline"]["max_abs"],        pc["pinn"]["max_abs"]),
    ]

    for label, bval, pval in rows:
        print(f"║  {label:<32} {bval:>14.4f} {pval:>14.4f} ║")

    print("╠══════════════════════════════════════════════════════════════════╣")
    bs1 = ib["batch_sizes"].get("1", {})
    if bs1:
        b_t = bs1["baseline"]["mean_ms"]
        p_t = bs1["pinn"]["mean_ms"]
        print(f"║  {'Inference time (batch=1, ms)':<32} {b_t:>14.4f} {p_t:>14.4f} ║")
    bs100 = ib["batch_sizes"].get("100", {})
    if bs100:
        b_t = bs100["baseline"]["mean_ms"]
        p_t = bs100["pinn"]["mean_ms"]
        print(f"║  {'Inference time (batch=100, ms)':<32} {b_t:>14.4f} {p_t:>14.4f} ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    ratio = pc["pinn_improvement"]["mean_abs_ratio"]
    print(f"\n  PINN physics residual is {ratio:.1f}× lower than baseline.")
    print(f"  Both models R² > 0.99 on SYNTHETIC test data.")
    print(f"  Test: {bm['n_test']} noise-free points, seed={bm['seed']}.")
    print(f"  Data source: {bm['data_source']}")

    # ----------------------------------------------------------------
    # 2. Save model_comparison.csv
    # ----------------------------------------------------------------
    csv_path = RESULTS / "model_comparison.csv"
    fieldnames = ["model", "mae", "rmse", "r2",
                  "residual_mean_abs", "residual_rms", "residual_max_abs",
                  "inference_batch1_ms", "inference_batch100_ms",
                  "n_test", "seed", "data_source"]

    b_row = {
        "model": "Baseline MLP (temperature_model.pt)",
        "mae":   bm["mae"], "rmse": bm["rmse"], "r2": bm["r2"],
        "residual_mean_abs": pc["baseline"]["mean_abs"],
        "residual_rms":      pc["baseline"]["rms"],
        "residual_max_abs":  pc["baseline"]["max_abs"],
        "inference_batch1_ms":   bs1["baseline"]["mean_ms"] if bs1 else "",
        "inference_batch100_ms": bs100["baseline"]["mean_ms"] if bs100 else "",
        "n_test": bm["n_test"], "seed": bm["seed"],
        "data_source": bm["data_source"],
    }
    p_row = {
        "model": "PINN (pinn_model.pt)",
        "mae":   pm["mae"], "rmse": pm["rmse"], "r2": pm["r2"],
        "residual_mean_abs": pc["pinn"]["mean_abs"],
        "residual_rms":      pc["pinn"]["rms"],
        "residual_max_abs":  pc["pinn"]["max_abs"],
        "inference_batch1_ms":   bs1["pinn"]["mean_ms"] if bs1 else "",
        "inference_batch100_ms": bs100["pinn"]["mean_ms"] if bs100 else "",
        "n_test": pm["n_test"], "seed": pm["seed"],
        "data_source": pm["data_source"],
    }
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerow(b_row)
        w.writerow(p_row)
    print(f"\n  Saved: {csv_path}")

    # ----------------------------------------------------------------
    # 3. EEE-HPT summary
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EEE-HPT DATASET ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"  Total extracted points : {ea['grand_total_pts']:,}")
    print(f"  T in [{ea['hpt_T_range_used']['min_K']:.0f},{ea['hpt_T_range_used']['max_K']:.0f}]K: "
          f"{ea['grand_valid_T_pts']:,} ({ea['grand_valid_T_pct']:.1f}%)")
    print()
    for fname, fdata in ea["files"].items():
        if "error" in fdata:
            print(f"  {fname}: ERROR — {fdata['error']}")
            continue
        blade = fdata["blade_row"]
        print(f"  {fname}  [{blade}]")
        for zk, zdata in fdata["zones"].items():
            T_info = zdata.get("StaticTemperature_K", {})
            tmin = T_info.get("min", "N/A")
            tmax = T_info.get("max", "N/A")
            print(f"    {zk}: n={zdata['n_pts']:6d}  T=[{tmin},{tmax}]K  "
                  f"T_valid={zdata['T_valid_hpt_range']:4d} ({zdata['T_valid_pct']:.1f}%)  "
                  f"STATUS={zdata['status']}")

    print("\n  Suitability assessment:")
    for key, val in ea["suitability"].items():
        print(f"    {key}: {val['verdict']}")

    # ----------------------------------------------------------------
    # 4. Inference benchmark summary
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("INFERENCE BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"  {'Batch':>8} {'Baseline mean ms':>18} {'PINN mean ms':>14}")
    for bs_key, bs_data in ib["batch_sizes"].items():
        print(f"  {bs_key:>8} {bs_data['baseline']['mean_ms']:>18.4f} "
              f"{bs_data['pinn']['mean_ms']:>14.4f}")
    print(f"  Timer: {ib['methodology']['timer']}")
    print(f"  Runs: {ib['methodology']['n_warmup']} warmup + {ib['methodology']['n_timed']} timed")

    print("\n" + "=" * 70)
    print("ALL RESULT FILES")
    print("=" * 70)
    for p in sorted(RESULTS.iterdir()):
        print(f"  {p.name:<40}  {p.stat().st_size:>8,} bytes")


if __name__ == "__main__":
    main()
