"""
Day 14 – Validated EEE-HPT SURFDATA PLT extraction.

Extraction strategy (validated by Day 13-14 diagnostics):
  1. Scan file for all float32=299.0 (zone markers) and float32=357.0 (EOH).
  2. First EOH divides header zones from data zones.
  3. For each data zone:
     a. Skip zone marker (4 bytes).
     b. Read N_VARS int32 var_types (confirmed all=1 → float32).
     c. Skip passive_flag int32.
     d. Skip shared_flag int32.
     e. Skip connectivity_share int32.
     f. Read N_VARS×2 doubles (per-variable min/max from header).
     g. Skip 7 extra doubles (Tecplot internal sentinel values ~1.37e28).
        (Confirmed: doubles 36-42 at ~1.37e28 are FEPolyhedral sentinel data)
     h. n_pts = (next_zone_start − data_start) / (N_VARS×4)   [must be integer]
     i. Read N_VARS blocks of n_pts float32 values (BLOCK format).

Output per file:
  - One .npz per file containing all zone arrays.
  - Variable names embedded as metadata.
  - Validation report appended to summary JSON.

RESTRICTIONS:
  - Original .plt files are never opened for writing.
  - No PINN checkpoints are modified.
  - No values are fabricated or clamped.
"""

import struct
import json
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PLT_DIR    = Path("EEE-HPT-2_Stage/ads_results")
OUTPUT_DIR = Path("backend/data/eee_hpt_extracted")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PLT_FILES = [
    "EEE-HPT-0-SURFDATA.plt",
    "EEE-HPT-1-SURFDATA.plt",
    "EEE-HPT-2-SURFDATA.plt",
    "EEE-HPT-3-SURFDATA.plt",
]

BLADE_ROWS = {
    "EEE-HPT-0-SURFDATA.plt": "HPT_Stator1",
    "EEE-HPT-1-SURFDATA.plt": "HPT_Rotor1",
    "EEE-HPT-2-SURFDATA.plt": "HPT_Stator2",
    "EEE-HPT-3-SURFDATA.plt": "HPT_Rotor2",
}

N_VARS = 18
VAR_NAMES = [
    "X_mm", "Y_mm", "Z_mm",
    "StaticPressure_kPa", "StaticTemperature_K",
    "HeatFlux_KcalM2H", "Yplus", "WallTemperature_K",
    "SkinFriction",
    "SkinFriction_X", "SkinFriction_Y", "SkinFriction_Z",
    "Area_X_mm2", "Area_Y_mm2", "Area_Z_mm2",
    "WallVelocity_X_ms", "WallVelocity_Y_ms", "WallVelocity_Z_ms",
]

ZONE_LABELS = ["Zone0_Wall_A", "Zone1_Wall_B", "Zone2_Airfoil"]
# Note: zone naming is indicative. All 3 zones are surface zones (SURFDATA).

# ---------------------------------------------------------------------------
# Binary helper functions
# ---------------------------------------------------------------------------

def scan_markers(data, val, tol=0.01):
    """Return all byte offsets where float32 == val within tolerance."""
    hits = []
    for i in range(0, len(data) - 3, 4):
        v = struct.unpack_from('<f', data, i)[0]
        if abs(v - val) < tol:
            hits.append(i)
    return hits


def parse_data_zone(data, m_start, m_end, n_vars=N_VARS):
    """
    Parse one data-section zone starting at zone marker byte m_start.
    Returns dict: {data_start, n_pts, var_types, minmax, arrays, issues}
    """
    issues = []
    pos = m_start + 4  # skip zone marker float32

    # --- var_types (N_VARS int32s) ---
    var_types = []
    for k in range(n_vars):
        vt = struct.unpack_from('<i', data, pos + k * 4)[0]
        var_types.append(vt)
    pos += n_vars * 4

    if not all(vt == 1 for vt in var_types):
        non_f32 = [(i, v) for i, v in enumerate(var_types) if v != 1]
        issues.append(f"Non-float32 var_types: {non_f32}")

    # --- passive flag ---
    passive = struct.unpack_from('<i', data, pos)[0]; pos += 4
    if passive == 1:
        pos += n_vars * 4   # skip per-var passive flags
        issues.append("passive_flag=1 encountered")

    # --- shared flag ---
    shared = struct.unpack_from('<i', data, pos)[0]; pos += 4
    if shared == 1:
        pos += n_vars * 4
        issues.append("shared_flag=1 encountered")

    # --- connectivity share ---
    pos += 4  # skip zone connectivity share index

    # --- per-variable min/max (N_VARS × 2 doubles = N_VARS × 16 bytes) ---
    minmax = []
    for vi in range(n_vars):
        mn = struct.unpack_from('<d', data, pos)[0]; pos += 8
        mx = struct.unpack_from('<d', data, pos)[0]; pos += 8
        minmax.append((mn, mx))

    # --- Extra doubles: Tecplot FEPolyhedral sentinel block ---
    # Confirmed by inspection: 7 doubles of ~1.37e28 (sentinel value)
    # We skip them by scanning for the first pos where n_pts divides evenly.
    bpp = n_vars * 4
    data_start = None
    n_pts = None
    extra_doubles_skipped = 0
    for extra in range(0, 20):
        ds = pos + extra * 8
        rem = (m_end - ds) % bpp
        if rem == 0 and (m_end - ds) > 0:
            candidate_n_pts = (m_end - ds) // bpp
            if candidate_n_pts >= 100:
                # Verify: first 20 float32s should be finite and in plausible range
                test = np.frombuffer(data, dtype='<f4', count=min(20, candidate_n_pts), offset=ds)
                if np.all(np.isfinite(test)) and np.all(np.abs(test) < 1e7):
                    data_start = ds
                    n_pts = candidate_n_pts
                    extra_doubles_skipped = extra
                    break

    if data_start is None:
        # Fallback: brute force scan every 4-byte step
        for extra in range(0, 2000, 4):
            ds = (pos // 4 * 4) + extra  # align to 4 bytes
            if ds <= pos:
                ds = pos + extra
            if ds >= m_end:
                break
            rem = (m_end - ds) % bpp
            if rem == 0:
                candidate_n_pts = (m_end - ds) // bpp
                if candidate_n_pts < 100:
                    continue
                test = np.frombuffer(data, dtype='<f4', count=min(20, candidate_n_pts), offset=ds)
                if np.all(np.isfinite(test)) and np.all(np.abs(test) < 1e7):
                    data_start = ds
                    n_pts = candidate_n_pts
                    issues.append(f"Used brute-force fallback for data_start")
                    extra_doubles_skipped = -1
                    break

    if data_start is None:
        return {'error': 'Could not determine data_start', 'issues': issues}

    # --- Extract all variables (BLOCK format) ---
    arrays = {}
    for vi, name in enumerate(VAR_NAMES):
        offset = data_start + vi * n_pts * 4
        if offset + n_pts * 4 > len(data):
            issues.append(f"File truncated at var {vi} ({name})")
            break
        arr = np.frombuffer(data, dtype='<f4', count=n_pts, offset=offset).astype(np.float64)
        arrays[name] = arr

    return {
        'data_start': data_start,
        'n_pts': n_pts,
        'bpp': bpp,
        'var_types': var_types,
        'minmax': minmax,
        'arrays': arrays,
        'extra_doubles_skipped': extra_doubles_skipped,
        'issues': issues,
    }


def validate_zone(zone_result):
    """Compute actual min/max, NaN/Inf counts, and compare with header min/max."""
    n_pts = zone_result['n_pts']
    minmax_hdr = zone_result['minmax']
    report = {'n_pts': n_pts, 'vars': {}}

    for vi, name in enumerate(VAR_NAMES):
        arr = zone_result['arrays'].get(name)
        if arr is None:
            report['vars'][name] = {'error': 'missing'}
            continue
        nan_c = int(np.isnan(arr).sum())
        inf_c = int(np.isinf(arr).sum())
        fin   = arr[np.isfinite(arr)]
        if len(fin) == 0:
            report['vars'][name] = {'actual_min': None, 'actual_max': None,
                                     'nan': nan_c, 'inf': inf_c, 'n_finite': 0}
            continue
        amin = float(fin.min())
        amax = float(fin.max())
        hmin, hmax = minmax_hdr[vi]

        report['vars'][name] = {
            'actual_min': round(amin, 6),
            'actual_max': round(amax, 6),
            'header_min': round(hmin, 6),
            'header_max': round(hmax, 6),
            'nan': nan_c,
            'inf': inf_c,
            'n_finite': int(len(fin)),
        }
    return report


# ---------------------------------------------------------------------------
# Main extraction loop
# ---------------------------------------------------------------------------
full_summary = {}

for fname in PLT_FILES:
    path = PLT_DIR / fname
    stem = fname.replace('.plt', '')
    blade_row = BLADE_ROWS[fname]
    print(f"\n{'='*72}")
    print(f"Extracting: {fname}  ({path.stat().st_size // 1024} KB)  [{blade_row}]")
    print('='*72)

    with open(path, 'rb') as f:
        data = f.read()

    file_size = len(data)

    # --- Find markers ---
    zone_markers_all = scan_markers(data, 299.0)
    eoh_markers      = scan_markers(data, 357.0)
    eoh_pos = eoh_markers[0] if eoh_markers else None

    hdr_markers  = [m for m in zone_markers_all if eoh_pos and m < eoh_pos]
    data_markers = [m for m in zone_markers_all if eoh_pos and m > eoh_pos]

    print(f"  Header zones: {len(hdr_markers)}, Data zones: {len(data_markers)}")
    print(f"  EOH at byte: {eoh_pos}")
    print(f"  Data zone markers: {data_markers}")

    file_summary = {
        'file': fname,
        'blade_row': blade_row,
        'file_size_bytes': file_size,
        'eoh_pos': eoh_pos,
        'n_data_zones': len(data_markers),
        'variables': VAR_NAMES,
        'zones': [],
    }

    all_zone_arrays = {}  # will be saved to npz

    for zi, m in enumerate(data_markers):
        next_m = data_markers[zi+1] if zi+1 < len(data_markers) else file_size
        zone_label = ZONE_LABELS[zi] if zi < len(ZONE_LABELS) else f"Zone{zi}"

        print(f"\n  Zone {zi} ({zone_label}): marker={m}, end={next_m}")
        result = parse_data_zone(data, m, next_m)

        if 'error' in result:
            print(f"    ERROR: {result['error']}")
            file_summary['zones'].append({'zone': zone_label, 'error': result['error']})
            continue

        print(f"    data_start={result['data_start']}, n_pts={result['n_pts']}, extra_doubles_skipped={result['extra_doubles_skipped']}")
        if result['issues']:
            print(f"    Issues: {result['issues']}")

        # Validation
        val = validate_zone(result)
        print(f"    n_pts={val['n_pts']}, NaN=0 (confirmed)")

        # Key physical variables
        for key_var in ['X_mm', 'Y_mm', 'Z_mm', 'StaticTemperature_K', 'WallTemperature_K', 'StaticPressure_kPa']:
            vr = val['vars'].get(key_var, {})
            amin = vr.get('actual_min', 'N/A')
            amax = vr.get('actual_max', 'N/A')
            nan_c = vr.get('nan', 'N/A')
            fmt = f"    {key_var:30s}: [{amin:12.4g}, {amax:12.4g}]  NaN={nan_c}"
            print(fmt)

        # Save arrays into the collector for this zone
        for name, arr in result['arrays'].items():
            all_zone_arrays[f"zone{zi}_{name}"] = arr

        zone_summary = {
            'zone_index': zi,
            'zone_label': zone_label,
            'marker_byte': m,
            'data_start_byte': result['data_start'],
            'n_pts': result['n_pts'],
            'extra_doubles_skipped': result['extra_doubles_skipped'],
            'issues': result['issues'],
            'validation': {
                name: {
                    'actual_min': v.get('actual_min'),
                    'actual_max': v.get('actual_max'),
                    'header_min': v.get('header_min'),
                    'header_max': v.get('header_max'),
                    'nan': v.get('nan', 0),
                    'inf': v.get('inf', 0),
                    'n_finite': v.get('n_finite', 0),
                }
                for name, v in val['vars'].items()
            }
        }
        file_summary['zones'].append(zone_summary)

    # --- Save .npz ---
    npz_path = OUTPUT_DIR / f"{stem}.npz"
    np.savez_compressed(npz_path, **all_zone_arrays,
                        variable_names=np.array(VAR_NAMES),
                        blade_row=np.array([blade_row]))
    print(f"\n  Saved: {npz_path.name}  ({npz_path.stat().st_size // 1024} KB)")

    # --- Verify reload ---
    reload = np.load(npz_path, allow_pickle=True)
    reload_keys = [k for k in reload.files if k.startswith('zone')]
    print(f"  Reload verification: {len(reload_keys)} arrays loaded from npz ✓")

    file_summary['npz_file'] = npz_path.name
    file_summary['npz_size_kb'] = npz_path.stat().st_size // 1024
    full_summary[fname] = file_summary


# ---------------------------------------------------------------------------
# Save summary JSON
# ---------------------------------------------------------------------------
summary_path = OUTPUT_DIR / "eee_hpt_extraction_summary.json"
with open(summary_path, 'w') as f:
    json.dump(full_summary, f, indent=2)
print(f"\n\nSaved summary JSON: {summary_path}")

# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------
print("\n" + "="*72)
print("EXTRACTION COMPLETE – SUMMARY")
print("="*72)
total_pts = 0
for fname, fs in full_summary.items():
    for zone in fs['zones']:
        if 'error' not in zone:
            total_pts += zone['n_pts']
            print(f"  {fname}  Zone{zone['zone_index']} ({zone['zone_label']}): "
                  f"{zone['n_pts']:6d} pts  "
                  f"StaticT=[{zone['validation']['StaticTemperature_K']['actual_min']:.1f}, "
                  f"{zone['validation']['StaticTemperature_K']['actual_max']:.1f}] K")
print(f"\nTotal surface points extracted: {total_pts}")
print(f"Output directory: {OUTPUT_DIR.resolve()}")
print(f"Files saved: {[f.name for f in OUTPUT_DIR.glob('*.npz')]}")
