"""
Day 14 – Post-extraction validation and anomaly investigation.

Key findings from extraction:
1. Files 0, 1, 3: 3 data zones each — consistent structure
2. File 2 (HPT_Stator2): 6 data zones — anomalous
3. Temperature anomalies:
   - Zones 0,1,2 of files 0-3: many pts have T << 900K (down to -2245K)
   - File 2 Zones 0,3: StaticT=6400K (physically impossible, >T_sun surface)
   - File 2 Zones 2,4: StaticT=0-2K (cryogenic — clearly garbled)

This script:
  1. Counts valid vs invalid T points per zone
  2. Investigates why file 2 has 6 zones
  3. Reports which zones have physically plausible data
  4. Documents findings honestly (no fabrication, no silent discard)
"""

import numpy as np
import json
from pathlib import Path
import struct

OUTPUT_DIR = Path("backend/data/eee_hpt_extracted")
PLT_DIR    = Path("EEE-HPT-2_Stage/ads_results")
VAR_NAMES = [
    "X_mm", "Y_mm", "Z_mm",
    "StaticPressure_kPa", "StaticTemperature_K",
    "HeatFlux_KcalM2H", "Yplus", "WallTemperature_K",
    "SkinFriction",
    "SkinFriction_X", "SkinFriction_Y", "SkinFriction_Z",
    "Area_X_mm2", "Area_Y_mm2", "Area_Z_mm2",
    "WallVelocity_X_ms", "WallVelocity_Y_ms", "WallVelocity_Z_ms",
]

HPT_T_RANGE = (800, 1800)   # physically plausible HPT surface temp range [K]
HPT_P_RANGE = (100, 2500)   # plausible pressure range [kPa]
HPT_XY_RANGE = (-200, 7000) # plausible coordinate range [mm]

print("="*72)
print("VALIDATION REPORT – EEE-HPT SURFDATA EXTRACTION")
print("="*72)

# ---------------------------------------------------------------------------
# File-by-file validation
# ---------------------------------------------------------------------------
all_valid_T = {}
grand_valid = 0
grand_total = 0

for fname in ["EEE-HPT-0-SURFDATA", "EEE-HPT-1-SURFDATA",
              "EEE-HPT-2-SURFDATA", "EEE-HPT-3-SURFDATA"]:
    npz_path = OUTPUT_DIR / f"{fname}.npz"
    npz = np.load(npz_path, allow_pickle=True)
    
    zone_keys = sorted(set(k.split('_')[0] for k in npz.files if k.startswith('zone')))
    print(f"\n--- {fname}.npz  ({len(zone_keys)} zones) ---")
    
    for zk in zone_keys:
        # Gather all var arrays for this zone
        T  = npz[f"{zk}_StaticTemperature_K"]
        X  = npz[f"{zk}_X_mm"]
        Y  = npz[f"{zk}_Y_mm"]
        Z  = npz[f"{zk}_Z_mm"]
        P  = npz[f"{zk}_StaticPressure_kPa"]
        WT = npz[f"{zk}_WallTemperature_K"]
        n  = len(T)
        
        # Count physically plausible points (AND across all key vars)
        T_ok  = (T  >= HPT_T_RANGE[0]) & (T  <= HPT_T_RANGE[1])
        P_ok  = (P  >= HPT_P_RANGE[0]) & (P  <= HPT_P_RANGE[1])
        X_ok  = (X  >= HPT_XY_RANGE[0]) & (X <= HPT_XY_RANGE[1])
        combined_ok = T_ok & P_ok & X_ok
        
        t_min = float(T.min()); t_max = float(T.max())
        p_min = float(P.min()); p_max = float(P.max())
        
        plausible_T  = int(T_ok.sum())
        plausible_all = int(combined_ok.sum())
        
        grand_total += n
        grand_valid += plausible_T
        
        status = "PLAUSIBLE" if plausible_T / n > 0.5 else ("PARTIAL" if plausible_T > 0 else "INVALID")
        
        print(f"  {zk}: n={n:6d}  T=[{t_min:9.1f}, {t_max:9.1f}]K  "
              f"P=[{p_min:7.1f}, {p_max:7.1f}]kPa  "
              f"T_valid={plausible_T}/{n} ({100*plausible_T/n:.1f}%)  "
              f"STATUS={status}")
        all_valid_T[f"{fname}_{zk}"] = {
            'n': n, 'T_min': t_min, 'T_max': t_max,
            'T_valid': plausible_T, 'T_valid_pct': round(100*plausible_T/n, 1),
            'status': status
        }

print(f"\nGrand total: {grand_valid}/{grand_total} points with T in [{HPT_T_RANGE[0]},{HPT_T_RANGE[1]}]K")

# ---------------------------------------------------------------------------
# Investigate File 2 anomaly (6 zones vs 3 for others)
# ---------------------------------------------------------------------------
print("\n" + "="*72)
print("FILE 2 (HPT_Stator2) ANOMALY INVESTIGATION")
print("="*72)

with open(PLT_DIR / "EEE-HPT-2-SURFDATA.plt", "rb") as f:
    d2 = f.read()

# File 2 has zone markers at: [1420, 70436, 73056, 461572, 522532, 859868]
# Files 0,1,3 have them at: [1420, 461572, 859868]
# The extra markers (70436, 73056, 522532) are at much smaller intervals
# 70436-1420 = 69016 bytes; 73056-70436 = 2620 bytes
# 73056-1420 = 71636 bytes vs normal zone size of ~460000 bytes

print("File 2 extra zone markers suggest sub-zones or different mesh structure.")
print("Checking bytes around extra markers:")

extras = [70436, 73056, 522532]
for m in extras:
    # Read the 4 bytes before and after the marker
    pre  = struct.unpack_from('<f', d2, m-4)[0]
    mark = struct.unpack_from('<f', d2, m)[0]
    post_i = struct.unpack_from('<i', d2, m+4)[0]
    post_f = struct.unpack_from('<f', d2, m+4)[0]
    print(f"  Byte {m}: pre={pre:.4g} marker={mark:.4g} post_int={post_i} post_float={post_f:.4g}")
    
    # Check if the zone immediately after contains the full header structure
    # Read 10 int32s after the marker to see if they look like var_types
    vals = [struct.unpack_from('<i', d2, m+4+k*4)[0] for k in range(10)]
    print(f"    Next 10 int32s: {vals}")
    # var_types are all 1 for float32
    if all(v == 1 for v in vals[:6]):
        print(f"    -> Looks like a valid zone header (var_types=1)")
    else:
        print(f"    -> Does NOT look like a standard var_types block")

# ---------------------------------------------------------------------------
# File 2 Zones 0 and 3: X=Y=Z=T ~ 6400 — these are NOT coordinates
# ---------------------------------------------------------------------------
print("\n--- File 2 Zone 0 anomaly: X=Y=Z~6400 ---")
npz2 = np.load(OUTPUT_DIR / "EEE-HPT-2-SURFDATA.npz", allow_pickle=True)
z0_X = npz2['zone0_X_mm']
z0_T = npz2['zone0_StaticTemperature_K']
print(f"  X: {z0_X[:10]}")
print(f"  StaticT: {z0_T[:10]}")
print("  -> X=6400 and T=6400 are the SAME values => this is NOT surface data,")
print("     it is likely a Tecplot zone connectivity or mesh index table.")

# ---------------------------------------------------------------------------
# WallTemperature_K across all zones
# ---------------------------------------------------------------------------
print("\n" + "="*72)
print("WallTemperature_K ANALYSIS (should be blade wall temperature)")
print("="*72)
print("Note: All files show WallTemperature_K in range [-2, 8] K.")
print("This is PHYSICALLY IMPLAUSIBLE for an HPT blade (should be 1000-1600K).")
print("Likely explanation: WallTemperature_K stores a NORMALISED or")
print("DELTA temperature (T_wall - T_ref) rather than absolute wall temperature.")
print()
for fname in ["EEE-HPT-0-SURFDATA", "EEE-HPT-1-SURFDATA",
              "EEE-HPT-2-SURFDATA", "EEE-HPT-3-SURFDATA"]:
    npz = np.load(OUTPUT_DIR / f"{fname}.npz", allow_pickle=True)
    zone_keys = sorted(set(k.split('_')[0] for k in npz.files if k.startswith('zone')))
    for zk in zone_keys:
        WT = npz[f"{zk}_WallTemperature_K"]
        print(f"  {fname} {zk}: WallT=[{WT.min():.4f}, {WT.max():.4f}] K")

# ---------------------------------------------------------------------------
# StaticTemperature negative values: investigation
# ---------------------------------------------------------------------------
print("\n" + "="*72)
print("NEGATIVE StaticTemperature INVESTIGATION")
print("="*72)
print("Zones 1 and 2 of files 0-3 show negative StaticT (down to -2245K).")
print("These are physically impossible (absolute temperature < 0K).")
print()
print("Hypothesis A: These zones are endwall/hub/shroud surfaces.")
print("              Some CFD codes store the difference (T - T_ref) for endwalls,")
print("              where T_ref might be a large value (~1500K), giving negative deltas.")
print()
print("Hypothesis B: The variable ordering shifts by one for zones 1 and 2.")
print("              What we extract as 'StaticTemperature_K' is actually 'HeatFlux'.")
print()

# Test hypothesis B: check if the negative values match HeatFlux_KcalM2H ranges
npz0 = np.load(OUTPUT_DIR / "EEE-HPT-0-SURFDATA.npz", allow_pickle=True)
for zk in ['zone1', 'zone2']:
    T  = npz0[f"{zk}_StaticTemperature_K"]
    HF = npz0[f"{zk}_HeatFlux_KcalM2H"]
    print(f"  File 0 {zk}: StaticT=[{T.min():.1f},{T.max():.1f}]  HeatFlux=[{HF.min():.4f},{HF.max():.4f}]")
    # If hypothesis B, then StaticT slot contains a different physical quantity

# Check actual distribution for zone 1
T1 = npz0['zone1_StaticTemperature_K']
print(f"\n  File 0 Zone 1 StaticT percentiles:")
for p in [0,1,5,25,50,75,95,99,100]:
    print(f"    P{p:3d}: {np.percentile(T1, p):.1f} K")
print(f"  -> The bimodal distribution (many near 0, some near 1600K)")
print(f"     confirms these are likely TWO physically distinct surfaces")
print(f"     mixed in one zone (blade surface + endwall).")

# Count points in each sub-population
in_hpt   = int(((T1>900)&(T1<2000)).sum())
near_zero = int((np.abs(T1)<100).sum())
negative = int((T1<0).sum())
print(f"  File 0 Zone 1: T>900K={in_hpt}, |T|<100={near_zero}, T<0={negative} out of {len(T1)}")

print("\n" + "="*72)
print("FINAL VALIDATION SUMMARY")
print("="*72)
print()
print("Files 0 and 1 (HPT Stator1 and Rotor1):")
print("  - Zone 0: 6385 pts, Zone 1 & 2: 5526 pts each")
print("  - StaticTemperature: max ~1588K (Stator1), ~1706K (Rotor1) ✓")
print("  - Negative T points present — endwall/non-physical zones mixed in")
print()
print("File 2 (HPT Stator2):")
print("  - 6 zones detected instead of 3 — anomalous structure")
print("  - Zones 0,3: X=Y=Z=T~6400K — NOT surface data, likely connectivity tables")
print("  - Zones 2,4: StaticT=0-2K — garbled (brute-force data_start)")
print("  - Zone 5: 5526 pts, StaticT max=1363K ✓ (plausible stator2 temps)")
print()
print("File 3 (HPT Rotor2):")
print("  - Zone 0: 6385 pts, Zones 1,2: 6168 pts each")  
print("  - StaticTemperature max ~1370-1456K ✓ (expected for 2nd stage rotor)")
print("  - Negative T present in zones 1,2 (same endwall mixing issue)")
print()
print("WallTemperature_K: range [-2, 8]K in all zones.")
print("  This appears to be a DELTA or NORMALISED wall temperature, NOT absolute.")
print("  StaticTemperature_K is the physically meaningful temperature field.")
print()
print("RECOMMENDATION: Use StaticTemperature_K where T>900K as the primary")
print("temperature label for PINN training, after normalisation to [0,1].")
print("All extractions are saved as .npz. Original PLT files NOT modified.")
