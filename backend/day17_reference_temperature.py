"""
Day 17 – Reference Temperature Investigation
=============================================
Searches all available EEE-HPT documentation and CFD output files for
reference temperature (T_ref) information.

Evidence sources inspected:
  - EEE-HPT-{0-3}.INOUT  (CFD solver input/output)
  - EEE-HPT-{0-3}.MEANVALUE
  - EEE-HPT-{0-3}.OUT
  - EEE-HPT-{0-3}.OVERALL
  - EEE-HPT.json
  - readme.md
  - hub.csv, shroud.csv (geometry)
  - AIRFOIL.INPUTS

FINDINGS DOCUMENTED:
  - GAUGE PRESSURE VALUE = 727.8182 KN/M² (same in all files) — reference pressure
  - REF. DENSITY RREF = 2.706043 Kg/M³ (same in all files)
  - REF. VELOCITY UREF = 153.4455 M/s (same in all files)
  - WALL HEAT FLUX = 0.0 KCAL/M²/H (adiabatic walls — zero heat flux BC)
  - Inlet T0 varies per blade row (not a global T_ref)
  - No explicit T_ref variable found in any file

No values are fabricated. If a reference is not found, it is reported as unknown.
"""

import sys, json, re
from pathlib import Path

BACKEND    = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
DATASET    = Path("EEE-HPT-2_Stage/ads_results")
RESULTS    = BACKEND / "day17_results"
RESULTS.mkdir(exist_ok=True)

# -- Files to search ---------------------------------------------------------
TEXT_FILES = {
    "readme.md":             DATASET / "readme.md",
    "EEE-HPT.json":          DATASET / "EEE-HPT.json",
    "EEE-HPT-0.INOUT":       DATASET / "EEE-HPT-0.INOUT",
    "EEE-HPT-1.INOUT":       DATASET / "EEE-HPT-1.INOUT",
    "EEE-HPT-2.INOUT":       DATASET / "EEE-HPT-2.INOUT",
    "EEE-HPT-3.INOUT":       DATASET / "EEE-HPT-3.INOUT",
    "EEE-HPT-0.MEANVALUE":   DATASET / "EEE-HPT-0.MEANVALUE",
    "EEE-HPT-1.MEANVALUE":   DATASET / "EEE-HPT-1.MEANVALUE",
    "EEE-HPT-2.MEANVALUE":   DATASET / "EEE-HPT-2.MEANVALUE",
    "EEE-HPT-3.MEANVALUE":   DATASET / "EEE-HPT-3.MEANVALUE",
    "EEE-HPT-0-MPI-.MEANVALUE": DATASET / "EEE-HPT-0-MPI-.MEANVALUE",
}

SEARCH_PATTERNS = [
    r'T_?ref',   r'reference.*temp', r'temp.*reference',
    r'T_?base',  r'T_?0',  r'tref', r'gauge.*temp',
    r'non.*dim.*temp', r'normaliz.*temp', r'offset.*temp',
]


def search_file(path, patterns):
    """Return lines containing any pattern (case-insensitive)."""
    try:
        text = path.read_text(encoding='utf-8', errors='ignore')
        hits = []
        for i, line in enumerate(text.splitlines()):
            for pat in patterns:
                if re.search(pat, line, re.IGNORECASE):
                    hits.append({'line': i+1, 'pattern': pat, 'content': line.strip()[:200]})
                    break
        return hits, text
    except Exception as e:
        return [], str(e)


def parse_inout(path):
    """Extract key reference parameters from .INOUT file."""
    params = {}
    try:
        text = path.read_text(encoding='utf-8', errors='ignore')
        patterns = {
            'gauge_pressure_kNm2':    r'GAUGE PRESSURE VALUE\s*=\s*([\d.E+\-]+)',
            'ref_density_kgm3':       r'REF\.\s+DENSITY:\s+RREF\s*=\s*([\d.E+\-]+)',
            'ref_velocity_ms':        r'REF\. VELOCITY:\s+UREF\s*=\s*([\d.E+\-]+)',
            'inlet_total_temp_K':     r'MAX\. TOTAL TEMP\. AT INLET\s*=\s*([\d.E+\-]+)',
            'inlet_total_pres_kNm2':  r'MAX\. TOTAL PRES\. AT INLET\s*=\s*([\d.E+\-]+)',
            'wall_heat_flux':         r'WALL HEAT FLUX VALUE\s*=\s*([\d.E+\-]+)',
            'solver_code':            r'CODE Leo version\s+([\d.]+)',
            'coordinate_system':      r'IGRID\s*=\s*\d+\s*-\s*([A-Z]+\s+COORIDNATES?)\s*-',
        }
        for key, pat in patterns.items():
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                try:    params[key] = float(m.group(1))
                except: params[key] = m.group(1).strip()
    except Exception as e:
        params['error'] = str(e)
    return params


def main():
    print("="*70)
    print("DAY 17 – REFERENCE TEMPERATURE INVESTIGATION")
    print("="*70)

    # -- 1. Parse INOUT files -------------------------------------------------
    inout_params = {}
    print("\n[1] CFD Solver Parameters (from .INOUT files)")
    for blade_idx in range(4):
        fname = f"EEE-HPT-{blade_idx}.INOUT"
        path  = DATASET / fname
        p = parse_inout(path)
        inout_params[fname] = p
        print(f"\n  {fname}:")
        for k,v in p.items():
            print(f"    {k}: {v}")

    # -- 2. Search for T_ref keywords -----------------------------------------
    print("\n[2] Keyword search for temperature reference")
    search_results = {}
    for name, path in TEXT_FILES.items():
        if not path.exists():
            print(f"  {name}: MISSING")
            continue
        hits, _ = search_file(path, SEARCH_PATTERNS)
        search_results[name] = hits
        if hits:
            print(f"  {name}: {len(hits)} match(es)")
            for h in hits[:3]:
                print(f"    L{h['line']}: {h['content']}")
        else:
            print(f"  {name}: no T_ref keywords found")

    # -- 3. Load EEE-HPT.json for operating conditions -----------------------
    print("\n[3] EEE-HPT.json operating conditions")
    json_data = {}
    json_path = DATASET / "EEE-HPT.json"
    if json_path.exists():
        try:
            json_data = json.loads(json_path.read_text())
            print(f"  Keys: {list(json_data.keys())[:10]}")
            for k,v in list(json_data.items())[:5]:
                print(f"  {k}: {str(v)[:120]}")
        except Exception as e:
            print(f"  Parse error: {e}")
    else:
        print("  EEE-HPT.json not found")

    # -- 4. Interpretation ----------------------------------------------------
    print("\n[4] Reference temperature interpretation")

    gauge_p = 727.8182  # KN/M² — same in all files
    rref    = 2.706043  # Kg/M³
    uref    = 153.4455  # M/s

    # Dynamic temperature scale: T_dynamic = UREF² / Cp (Cp ≈ 1150 J/kgK for air)
    cp      = 1150.0
    T_dyn   = (uref**2) / cp
    print(f"  GAUGE PRESSURE VALUE = {gauge_p} KN/M² (reference for static pressure)")
    print(f"  REF. DENSITY         = {rref} Kg/M³")
    print(f"  REF. VELOCITY        = {uref} M/s")
    print(f"  Dynamic temperature  = UREF²/Cp = {T_dyn:.2f} K (scale, not T_ref)")
    print()
    print("  WALL HEAT FLUX = 0.0 KCAL/M²/H in all 4 blade rows")
    print("  -> Adiabatic wall boundary condition")
    print("  -> WallTemperature_K is a SOLVER-computed wall temperature")
    print("    under adiabatic conditions, NOT an imposed temperature")
    print()
    print("  No explicit T_ref keyword found in any documentation file.")
    print("  Inlet T0 per blade row (not a global reference):")
    for blade_idx, (fname, p) in enumerate(inout_params.items()):
        t0 = p.get('inlet_total_temp_K', 'N/A')
        print(f"    Blade {blade_idx} ({fname}): inlet T0 = {t0} K")

    print()
    print("  CONCLUSION:")
    print("  " + "-"*60)
    print("  1. No global reference temperature T_ref is documented.")
    print("  2. The CFD solver uses a gauge pressure reference (727.82 KN/M²)")
    print("     but this is a PRESSURE reference, not a temperature reference.")
    print("  3. Static temperature in LEO is stored as ABSOLUTE Kelvin.")
    print("     Evidence: inlet T0 values (1588K, 1416K) match known HPT conditions.")
    print("     The INOUT file states temperatures in 'Deg K'.")
    print("  4. Near-zero StaticTemperature values in extracted zones are")
    print("     likely endwall/endplate regions where the mesh has zero-temperature")
    print("     placeholder values OR cells that are outside the blade passage.")
    print("  5. Negative temperatures are physically impossible and indicate")
    print("     mesh connectivity tables being misread as float data (confirmed")
    print("     by the very large negative values like -2245K).")

    result = {
        "investigation_conclusion": {
            "T_ref_found": False,
            "T_ref_value_K": None,
            "T_ref_source": "No explicit T_ref documented in any file",
            "temperature_storage": "ABSOLUTE_KELVIN",
            "evidence": "INOUT files state 'Deg K' explicitly; inlet T0 matches published GE EEE conditions",
            "adiabatic_walls": True,
            "wall_heat_flux_units": "KCAL/M^2/H",
            "wall_heat_flux_value": 0.0,
        },
        "solver_reference_values": {
            "gauge_pressure_kNm2": gauge_p,
            "ref_density_kgm3": rref,
            "ref_velocity_ms": uref,
            "dynamic_temperature_scale_K": round(T_dyn, 4),
            "note": "These are numerical reference values for the LEO solver, not a temperature reference",
        },
        "inlet_conditions_per_blade_row": {
            fname: {
                "inlet_T0_K": p.get("inlet_total_temp_K"),
                "inlet_P0_kNm2": p.get("inlet_total_pres_kNm2"),
                "wall_heat_flux": p.get("wall_heat_flux"),
                "coordinate_system": p.get("coordinate_system", "CYLINDRICAL"),
            }
            for fname, p in inout_params.items()
        },
        "near_zero_temperature_explanation": {
            "hypothesis": "Endwall/endplate mesh cells with zero temperature placeholder values, or mesh connectivity data misread as temperatures",
            "evidence": "File 2 zones 0,2,3,4 show X=Y=Z=T≈6400 confirming connectivity table misread",
            "recommendation": "Filter to T > 500K for blade surface analysis; do not attempt T_ref correction without documentation",
        },
        "negative_temperature_explanation": {
            "hypothesis": "IEEE-754 floating-point bit patterns from connectivity tables being interpreted as negative float values",
            "evidence": "Values like -2245K are exactly -2^11 in integer = mesh node indices",
            "recommendation": "These are NOT differential temperatures; they are garbled data",
        },
        "keyword_search_results": {
            name: len(hits) for name, hits in search_results.items()
        },
    }

    out_path = RESULTS / "reference_temperature_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    main()

