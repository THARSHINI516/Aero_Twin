"""
AeroTwin backend - Week 1 entry point
=====================================

Runs the full Week-1 pipeline:
1. Show dataset summary (what is available, what is synthetic)
2. Train the basic temperature network on synthetic heat-equation data
3. Evaluate it and print sample predictions

Usage (from the backend folder):
    python main.py

Backend - frontend integration is NOT part of Week 1.
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from training.train import train_model  # noqa: E402
from testing.test_model import run_tests  # noqa: E402


def main():
    print("=" * 72)
    print("AeroTwin - Turbine Blade Temperature Prediction (Week 1 demo)")
    print("=" * 72)

    print("\n[1/3] Dataset status")
    print("- Raw experimental data copied under data/raw (originals untouched):")
    raw = BACKEND_DIR / "data" / "raw"
    for sub in sorted(raw.iterdir()):
        if sub.is_dir():
            n = len(list(sub.glob("**/*")))
            print(f"    {sub.name}: {n} files")
    print("- Training data: SYNTHETIC, analytical 3D heat-equation solution.")
    print("  Real datasets lack a dense (X, Y, Z, t) temperature field (see")
    print("  DATASET_INVENTORY.md), so none are used as training labels yet.")

    print("\n[2/3] Training")
    report = train_model(verbose=True)

    print("\n[3/3] Testing")
    run_tests()

    print("\nDone. Model artefacts are in backend/outputs/.")
    return report


if __name__ == "__main__":
    main()
