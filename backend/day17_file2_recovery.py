"""
Day 17 – File 2 Recovery Investigation
========================================
Investigates why EEE-HPT-2-SURFDATA.plt produces 6 data zones instead of
3, and attempts to recover valid data from the anomalous zones.

Previous findings:
  - Zones 0,2,3,4: X=Y=Z=T≈6400 (connectivity data misread)
  - Zone 1: data_start not found
  - Zone 5: valid (StaticT max=1363K)

Investigation approach:
  1. Scan for ALL float32≈299.0 occurrences and test their validity
  2. Identify true zone markers vs false positives from connectivity tables
  3. Attempt to determine n_pts for valid zones
  4. Check pytecplot availability
  5. Document exactly which bytes contain valid data

Saves: backend/day17_results/file2_recovery_analysis.json
"""

import sys, json, struct
from pathlib import Path

import numpy as np

BACKEND   = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

DATASET   = Path("EEE-HPT-2_Stage/ads_results")
EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"
RESULTS   = BACKEND / "day17_results"
RESULTS.mkdir(exist_ok=True)

PLT_FILE  = DATASET / "EEE-HPT-2-SURFDATA.plt"
NPZ_FILE  = EXTRACTED / "EEE-HPT-2-SURFDATA.npz"
N_VARS    = 18
BPP       = N_VARS * 4  # bytes per point (all float32)

VAR_NAMES = [
    "X_mm","Y_mm","Z_mm","StaticPressure_kPa","StaticTemperature_K",
    "HeatFlux_KcalM2H","Yplus","WallTemperature_K","SkinFriction",
    "SkinFriction_X","SkinFriction_Y","SkinFriction_Z",
    "Area_X_mm2","Area_Y_mm2","Area_Z_mm2",
    "WallVelocity_X_ms","WallVelocity_Y_ms","WallVelocity_Z_ms",
]


def check_pytecplot():
    """Check whether pytecplot is installed."""
    try:
        import tecplot
        return True, str(tecplot.__version__)
    except ImportError:
        return False, "not installed"
    except Exception as e:
        return False, str(e)


def assess_zone_marker(data, marker_pos, next_pos, file_size):
    """
    Assess whether a float32=299.0 at marker_pos is a true zone marker
    or a false positive from connectivity tables.
    Returns dict with assessment.
    """
    # A true zone marker is followed by N_VARS int32=1 (var_types)
    pos = marker_pos + 4
    vtypes = []
    for k in range(min(N_VARS, 20)):
        if pos + 4 > len(data):
            break
        v = struct.unpack_from('<i', data, pos + k*4)[0]
        vtypes.append(v)

    n_ones = sum(1 for v in vtypes if v == 1)
    n_plausible = sum(1 for v in vtypes if 1 <= v <= 2)

    # True zone marker: all var_types = 1 or 2
    is_likely_zone = n_ones >= N_VARS - 2 or n_plausible >= N_VARS - 2

    # Check if float values after marker look like ~1 (as int32 = 1)
    first_int = vtypes[0] if vtypes else -1

    # For false positives: var_types are large integers (float32 coords misread as int32)
    # e.g. float 300.0 -> int32 ≈ 1133903872
    is_false_positive = (not is_likely_zone) and (first_int > 1000)

    # Try to determine n_pts if plausible
    n_pts = None
    data_start = None
    if is_likely_zone:
        # Standard header: var_types(72) + passive(4) + shared(4) + conn(4) + minmax(288) + sentinels
        for extra in range(0, 20):
            ds = marker_pos + 4 + N_VARS*4 + 12 + N_VARS*16 + extra*8
            if ds >= next_pos:
                break
            rem = (next_pos - ds) % BPP
            if rem == 0:
                cand = (next_pos - ds) // BPP
                if cand >= 100:
                    test = np.frombuffer(data, dtype='<f4', count=min(10,cand), offset=ds)
                    if np.all(np.isfinite(test)) and np.all(np.abs(test) < 1e6):
                        n_pts = cand
                        data_start = ds
                        break

    return {
        "marker_pos": marker_pos,
        "next_boundary": next_pos,
        "first_10_int32_after_marker": vtypes[:10],
        "n_int32_equals_1": n_ones,
        "is_likely_zone_marker": is_likely_zone,
        "is_likely_false_positive": is_false_positive,
        "n_pts_if_valid": n_pts,
        "data_start": data_start,
    }


def validate_data(data, data_start, n_pts):
    """Quick validation of extracted data for physical plausibility."""
    if data_start is None or n_pts is None or n_pts == 0:
        return None
    results = {}
    for vi, name in enumerate(VAR_NAMES[:5]):  # check first 5 vars
        offset = data_start + vi * n_pts * 4
        if offset + n_pts * 4 > len(data):
            results[name] = {"error": "truncated"}
            continue
        arr = np.frombuffer(data, dtype='<f4', count=n_pts, offset=offset).astype(float)
        fin = arr[np.isfinite(arr)]
        results[name] = {
            "min": round(float(fin.min()), 2) if len(fin) > 0 else None,
            "max": round(float(fin.max()), 2) if len(fin) > 0 else None,
            "n_finite": len(fin),
        }
    return results


def main():
    print("="*70)
    print("DAY 17 – FILE 2 RECOVERY INVESTIGATION")
    print("="*70)

    # Check pytecplot
    pt_avail, pt_ver = check_pytecplot()
    print(f"\n[0] pytecplot: {'AVAILABLE v'+pt_ver if pt_avail else 'NOT AVAILABLE ('+pt_ver+')'}")
    print("   pytecplot would allow correct zone parsing; manual parser used instead.")

    # Load file
    if not PLT_FILE.exists():
        print(f"ERROR: {PLT_FILE} not found")
        return {}

    print(f"\n[1] Loading {PLT_FILE.name} ({PLT_FILE.stat().st_size//1024} KB)")
    with open(PLT_FILE, 'rb') as f:
        data = f.read()
    file_size = len(data)

    # Confirm magic
    magic = data[:8]
    print(f"   Magic: {magic!r}  {'OK TDV112' if magic == b'#!TDV112' else 'FAIL UNKNOWN'}")

    # Scan ALL float32≈299.0 positions
    all_299 = []
    for i in range(0, file_size - 3, 4):
        v = struct.unpack_from('<f', data, i)[0]
        if abs(v - 299.0) < 0.01:
            all_299.append(i)

    # EOH position
    eoh = None
    for i in range(0, min(200000, file_size) - 3, 4):
        v = struct.unpack_from('<f', data, i)[0]
        if abs(v - 357.0) < 0.01:
            eoh = i
            break

    print(f"\n[2] Marker scan:")
    print(f"   EOH (357.0) at byte: {eoh}")
    print(f"   All float32=299.0 positions: {all_299}")

    hdr_markers  = [m for m in all_299 if eoh and m < eoh]
    data_markers = [m for m in all_299 if eoh and m > eoh]
    print(f"   Header zone markers (before EOH): {hdr_markers}")
    print(f"   Data zone markers (after EOH):    {data_markers}")

    print(f"\n[3] Assessing each data zone marker:")
    zone_assessments = []
    for i, m in enumerate(data_markers):
        next_m = data_markers[i+1] if i+1 < len(data_markers) else file_size
        assessment = assess_zone_marker(data, m, next_m, file_size)
        valid_data = validate_data(data, assessment['data_start'], assessment['n_pts_if_valid']) \
                     if assessment['n_pts_if_valid'] else None
        assessment['validation'] = valid_data
        zone_assessments.append(assessment)

        status = "TRUE ZONE MARKER" if assessment['is_likely_zone_marker'] else "FALSE POSITIVE"
        print(f"\n   Zone {i} (byte {m}) -> {status}")
        print(f"     first_10_int32: {assessment['first_10_int32_after_marker']}")
        print(f"     n_int32==1: {assessment['n_int32_equals_1']}/{N_VARS}")
        print(f"     n_pts: {assessment['n_pts_if_valid']}")
        if valid_data:
            for vname, vdata in valid_data.items():
                if 'min' in vdata:
                    print(f"     {vname}: [{vdata['min']}, {vdata['max']}]")

    # Identify true zones
    true_zones  = [z for z in zone_assessments if z['is_likely_zone_marker']]
    false_zones = [z for z in zone_assessments if z['is_likely_false_positive']]
    ambiguous   = [z for z in zone_assessments if not z['is_likely_zone_marker'] and not z['is_likely_false_positive']]

    print(f"\n[4] Summary:")
    print(f"   True zone markers:  {len(true_zones)}")
    print(f"   False positives:    {len(false_zones)}")
    print(f"   Ambiguous:          {len(ambiguous)}")

    # Check existing NPZ
    print(f"\n[5] Existing NPZ file check:")
    if NPZ_FILE.exists():
        npz = np.load(NPZ_FILE, allow_pickle=True)
        zkeys = sorted(set(k.split('_')[0] for k in npz.files if k.startswith('zone')))
        print(f"   Zones in NPZ: {zkeys}")
        for zk in zkeys:
            T = npz[f"{zk}_StaticTemperature_K"]
            X = npz[f"{zk}_X_mm"]
            print(f"   {zk}: n={len(T)}  X=[{X.min():.1f},{X.max():.1f}]  T=[{T.min():.1f},{T.max():.1f}]K")
    else:
        print("   NPZ not found")

    # Recovery conclusion
    print(f"\n[6] Recovery assessment:")
    n_valid_zones_with_pts = sum(1 for z in true_zones if z['n_pts_if_valid'] and z['n_pts_if_valid'] > 0)
    print(f"   Valid zones with recoverable data: {n_valid_zones_with_pts}")
    if n_valid_zones_with_pts == 0:
        print("   RECOVERY NOT POSSIBLE with current parser.")
        print("   The false-positive 299.0 values in the connectivity tables")
        print("   cannot be distinguished from true zone markers without")
        print("   reading the FEPolyhedral connectivity block sizes.")
        print("   pytecplot or Tecplot 360 is required for reliable File 2 parsing.")
    else:
        print(f"   {n_valid_zones_with_pts} zone(s) can be recovered.")

    result = {
        "file": PLT_FILE.name,
        "file_size_bytes": file_size,
        "magic_ok": magic == b'#!TDV112',
        "eoh_position": eoh,
        "all_299_positions": all_299,
        "header_zone_count": len(hdr_markers),
        "data_zone_markers": data_markers,
        "pytecplot_available": pt_avail,
        "pytecplot_version": pt_ver,
        "zone_assessments": zone_assessments,
        "true_zone_count": len(true_zones),
        "false_positive_count": len(false_zones),
        "ambiguous_count": len(ambiguous),
        "n_recoverable_zones": n_valid_zones_with_pts,
        "recovery_possible": n_valid_zones_with_pts > 0,
        "recovery_conclusion": (
            "Full recovery requires pytecplot or knowledge of FEPolyhedral connectivity block sizes. "
            "False-positive 299.0 values in the connectivity tables make zone boundary identification unreliable."
        ),
        "recommendation": (
            "Install pytecplot (requires Tecplot 360 EX licence) for correct zone parsing. "
            "File 2 Zone 5 (already extracted in Day 14) remains the only usable zone."
        ),
    }

    out_path = RESULTS / "file2_recovery_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()

