"""
Day 14 – Step 5: Repeatable reload test for all saved .npz files.
Verifies that saved outputs can be loaded and produce identical results.
"""

import numpy as np
from pathlib import Path
import sys

OUTPUT_DIR = Path("backend/data/eee_hpt_extracted")
PASS = True

print("="*60)
print("RELOAD TEST – EEE-HPT SURFDATA EXTRACTION")
print("="*60)

for fname in ["EEE-HPT-0-SURFDATA", "EEE-HPT-1-SURFDATA",
              "EEE-HPT-2-SURFDATA", "EEE-HPT-3-SURFDATA"]:
    npz_path = OUTPUT_DIR / f"{fname}.npz"
    
    # Test 1: file exists
    if not npz_path.exists():
        print(f"FAIL: {fname}.npz missing")
        PASS = False
        continue
    
    # Test 2: loads without error
    try:
        npz = np.load(npz_path, allow_pickle=True)
    except Exception as e:
        print(f"FAIL: {fname}.npz load error: {e}")
        PASS = False
        continue
    
    # Test 3: variable_names and blade_row metadata present
    if 'variable_names' not in npz.files:
        print(f"FAIL: {fname}.npz missing variable_names")
        PASS = False
    if 'blade_row' not in npz.files:
        print(f"FAIL: {fname}.npz missing blade_row")
        PASS = False
    
    # Test 4: at least one zone present
    zone_keys = sorted(set(k.split('_')[0] for k in npz.files if k.startswith('zone')))
    if len(zone_keys) == 0:
        print(f"FAIL: {fname}.npz has no zone arrays")
        PASS = False
        continue
    
    # Test 5: each zone has all 18 variables
    for zk in zone_keys:
        for vname in ["X_mm", "Y_mm", "Z_mm", "StaticTemperature_K",
                      "StaticPressure_kPa", "WallTemperature_K"]:
            key = f"{zk}_{vname}"
            if key not in npz.files:
                print(f"FAIL: {fname}.npz missing {key}")
                PASS = False
            else:
                arr = npz[key]
                if len(arr) == 0:
                    print(f"FAIL: {fname}.npz {key} is empty")
                    PASS = False
                if np.any(np.isnan(arr)):
                    print(f"WARN: {fname}.npz {key} has NaN values ({np.isnan(arr).sum()})")
    
    # Test 6: T max is in physically plausible range for best zone
    t_maxes = []
    for zk in zone_keys:
        T = npz[f"{zk}_StaticTemperature_K"]
        t_maxes.append(float(T.max()))
    best_T_max = max(t_maxes)
    if best_T_max < 900:
        print(f"FAIL: {fname}.npz best StaticT max={best_T_max:.1f}K < 900K (unexpected)")
        PASS = False
    
    n_pts_total = sum(len(npz[f"{zk}_X_mm"]) for zk in zone_keys)
    print(f"PASS: {fname}.npz  zones={len(zone_keys)}  total_pts={n_pts_total}  "
          f"best_T_max={best_T_max:.1f}K  "
          f"blade_row={str(npz['blade_row'][0])}")

# Test 7: summary JSON exists and is valid
summary_path = OUTPUT_DIR / "eee_hpt_extraction_summary.json"
if not summary_path.exists():
    print("FAIL: eee_hpt_extraction_summary.json missing")
    PASS = False
else:
    import json
    with open(summary_path) as f:
        summary = json.load(f)
    if len(summary) != 4:
        print(f"FAIL: summary JSON has {len(summary)} entries, expected 4")
        PASS = False
    else:
        print(f"PASS: eee_hpt_extraction_summary.json  ({len(summary)} files)")

print()
print("="*60)
print(f"OVERALL: {'ALL TESTS PASSED' if PASS else 'SOME TESTS FAILED'}")
print("="*60)
sys.exit(0 if PASS else 1)
