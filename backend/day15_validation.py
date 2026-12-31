"""
Day 15 – Output Validation
============================
Verifies that all Day 15 result files exist, are valid JSON/CSV,
contain expected keys and numerically consistent values.
Saves results to day15_results/validation_results.json.
"""

import sys, json, csv
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
RESULTS = BACKEND / "day15_results"

PASS_ALL = True
log = []


def check(label, condition, detail=""):
    global PASS_ALL
    status = "PASS" if condition else "FAIL"
    if not condition:
        PASS_ALL = False
    msg = f"  [{status}] {label}"
    if detail:
        msg += f"  — {detail}"
    print(msg)
    log.append({"label": label, "status": status, "detail": detail})


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    print("=" * 60)
    print("DAY 15 – VALIDATION")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. File existence
    # ----------------------------------------------------------------
    print("\n[1] File existence")
    expected_files = [
        "baseline_metrics.json",
        "pinn_metrics.json",
        "physics_comparison.json",
        "inference_benchmark.json",
        "eee_hpt_analysis.json",
        "model_comparison.csv",
        "validation_results.json",
        "model_inspection.json",
    ]
    for fname in expected_files[:-1]:  # skip validation_results (not yet written)
        p = RESULTS / fname
        check(f"exists: {fname}", p.exists())

    # ----------------------------------------------------------------
    # 2. JSON validity and key checks
    # ----------------------------------------------------------------
    print("\n[2] JSON content checks")

    # baseline_metrics
    bm = load_json(RESULTS / "baseline_metrics.json")
    check("baseline_metrics has mae",  "mae"  in bm)
    check("baseline_metrics has rmse", "rmse" in bm)
    check("baseline_metrics has r2",   "r2"   in bm)
    check("baseline mae is finite",    np.isfinite(bm["mae"]))
    check("baseline r2 > 0.99",        bm["r2"] > 0.99,       f"r2={bm['r2']:.6f}")
    check("baseline mae < 2.0",        bm["mae"] < 2.0,       f"mae={bm['mae']:.4f}")

    # pinn_metrics
    pm = load_json(RESULTS / "pinn_metrics.json")
    check("pinn_metrics has mae",  "mae"  in pm)
    check("pinn_metrics has rmse", "rmse" in pm)
    check("pinn_metrics has r2",   "r2"   in pm)
    check("pinn mae is finite",    np.isfinite(pm["mae"]))
    check("pinn r2 > 0.99",        pm["r2"] > 0.99,       f"r2={pm['r2']:.6f}")

    # Same test seed/count
    check("same n_test",     bm["n_test"]  == pm["n_test"],  f"{bm['n_test']} vs {pm['n_test']}")
    check("same seed",       bm["seed"]    == pm["seed"],    f"{bm['seed']} vs {pm['seed']}")
    check("same noise_free", bm["noise_free"] == pm["noise_free"])

    # physics_comparison
    pc = load_json(RESULTS / "physics_comparison.json")
    check("physics_comparison has baseline", "baseline" in pc)
    check("physics_comparison has pinn",     "pinn"     in pc)
    check("PINN residual mean < baseline",
          pc["pinn"]["mean_abs"] < pc["baseline"]["mean_abs"],
          f"PINN={pc['pinn']['mean_abs']:.4f} vs Baseline={pc['baseline']['mean_abs']:.4f}")
    check("PINN residual rms < baseline",
          pc["pinn"]["rms"] < pc["baseline"]["rms"])
    check("improvement ratio > 1",
          pc["pinn_improvement"]["mean_abs_ratio"] > 1.0,
          f"ratio={pc['pinn_improvement']['mean_abs_ratio']:.1f}×")

    # inference_benchmark
    ib = load_json(RESULTS / "inference_benchmark.json")
    check("benchmark has batch_sizes",  "batch_sizes"  in ib)
    check("benchmark has methodology",  "methodology"  in ib)
    for bs in ["1", "100", "1000"]:
        check(f"benchmark batch {bs} exists", bs in ib["batch_sizes"])
        if bs in ib["batch_sizes"]:
            b = ib["batch_sizes"][bs]
            check(f"batch {bs} baseline mean_ms > 0",
                  b["baseline"]["mean_ms"] > 0)
            check(f"batch {bs} pinn mean_ms > 0",
                  b["pinn"]["mean_ms"] > 0)

    # eee_hpt_analysis
    ea = load_json(RESULTS / "eee_hpt_analysis.json")
    check("eee_hpt has grand_total_pts",   "grand_total_pts"   in ea)
    check("eee_hpt total pts > 50000",     ea["grand_total_pts"] > 50000,
          f"{ea['grand_total_pts']}")
    check("eee_hpt has 4 files",           len(ea["files"]) == 4)
    check("eee_hpt has suitability",       "suitability" in ea)

    # model_comparison CSV
    csv_path = RESULTS / "model_comparison.csv"
    with open(csv_path) as f:
        reader = list(csv.DictReader(f))
    check("model_comparison.csv has 2 rows", len(reader) == 2)
    check("csv has metric columns",
          all(c in reader[0] for c in ["model", "mae", "rmse", "r2"]))

    # ----------------------------------------------------------------
    # 3. Identical evaluation samples check
    # ----------------------------------------------------------------
    print("\n[3] Identical evaluation samples")
    check("same n_test both models",   bm["n_test"]  == pm["n_test"])
    check("same seed both models",     bm["seed"]    == pm["seed"])
    check("same noise_free flag",      bm["noise_free"] == pm["noise_free"])
    check("same exact_min both models",
          abs(bm["exact_min"] - pm["exact_min"]) < 0.01,
          f"base={bm['exact_min']} pinn={pm['exact_min']}")
    check("same exact_max both models",
          abs(bm["exact_max"] - pm["exact_max"]) < 0.01,
          f"base={bm['exact_max']} pinn={pm['exact_max']}")

    # ----------------------------------------------------------------
    # 4. Physics residual reproducibility (re-run comparison)
    # ----------------------------------------------------------------
    print("\n[4] Physics residual reproducibility")
    from models.temperature_model import TemperatureNet
    from utils.preprocessing import MinMaxScaler, DOMAIN
    from physics.heat_equation import heat_equation_residual
    from physics.collocation import sample_collocation

    OUTPUTS = BACKEND / "outputs"

    baseline_model = TemperatureNet()
    baseline_model.load_state_dict(torch.load(OUTPUTS / "temperature_model.pt", map_location="cpu"))
    baseline_model.eval()
    npz = np.load(OUTPUTS / "scalers.npz")
    in_sc = MinMaxScaler(); in_sc.data_min = npz["in_min"]; in_sc.span = npz["in_span"]
    out_sc = MinMaxScaler(); out_sc.data_min = npz["out_min"]; out_sc.span = npz["out_span"]
    in_min  = torch.tensor(in_sc.data_min, dtype=torch.float32)
    in_span = torch.tensor(in_sc.span,     dtype=torch.float32)
    def base_fn(c): return baseline_model((c - in_min) / in_span)

    pinn_ck = torch.load(OUTPUTS / "pinn_model.pt", map_location="cpu")
    pinn_model = TemperatureNet(); pinn_model.load_state_dict(pinn_ck["state_dict"]); pinn_model.eval()

    colloc = sample_collocation(1000, DOMAIN, seed=999)
    f_b = heat_equation_residual(base_fn, colloc, DOMAIN["alpha"],
                                  float(out_sc.data_min[0]), float(out_sc.span[0]),
                                  normalise=False).detach().numpy()
    f_p = heat_equation_residual(pinn_model, colloc, DOMAIN["alpha"],
                                  float(pinn_ck["out_min"]), float(pinn_ck["out_span"]),
                                  normalise=False).detach().numpy()

    reproc_base = round(float(np.abs(f_b).mean()), 6)
    reproc_pinn = round(float(np.abs(f_p).mean()), 6)
    stored_base = pc["baseline"]["mean_abs"]
    stored_pinn = pc["pinn"]["mean_abs"]

    check("physics residual baseline reproducible",
          abs(reproc_base - stored_base) < 0.01,
          f"rerun={reproc_base:.4f} stored={stored_base:.4f}")
    check("physics residual pinn reproducible",
          abs(reproc_pinn - stored_pinn) < 0.01,
          f"rerun={reproc_pinn:.4f} stored={stored_pinn:.4f}")

    # ----------------------------------------------------------------
    # 5. NPZ reload
    # ----------------------------------------------------------------
    print("\n[5] EEE-HPT NPZ reload")
    EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"
    for fname in ["EEE-HPT-0-SURFDATA.npz", "EEE-HPT-1-SURFDATA.npz",
                  "EEE-HPT-2-SURFDATA.npz", "EEE-HPT-3-SURFDATA.npz"]:
        p = EXTRACTED / fname
        check(f"{fname} exists", p.exists())
        if p.exists():
            npz2 = np.load(p, allow_pickle=True)
            zkeys = [k for k in npz2.files if k.startswith("zone")]
            check(f"{fname} has zone arrays", len(zkeys) > 0, f"{len(zkeys)} arrays")

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    n_pass = sum(1 for e in log if e["status"] == "PASS")
    n_fail = sum(1 for e in log if e["status"] == "FAIL")
    print(f"\n{'='*60}")
    print(f"VALIDATION SUMMARY: {n_pass} PASS / {n_fail} FAIL")
    print(f"OVERALL: {'ALL TESTS PASSED' if PASS_ALL else 'SOME TESTS FAILED'}")
    print(f"{'='*60}")

    result = {
        "n_pass": n_pass,
        "n_fail": n_fail,
        "overall": "PASS" if PASS_ALL else "FAIL",
        "checks": log,
    }
    out_path = RESULTS / "validation_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {out_path}")
    return result


if __name__ == "__main__":
    main()
