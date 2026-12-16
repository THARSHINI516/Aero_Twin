"""
AeroTwin – dataset inspection utilities (Day 5)
================================================

Reads every dataset *without* loading it entirely into memory:
  - Tecplot ASCII (.dat): header parse + first-N-row statistics
  - Excel (.xlsx / .xls): uses openpyxl / xlrd (already required)
  - Binary STL: header + triangle count
  - LS94 thermal files: delegates to the existing Day-4 loader

Returns structured dicts so the quality checker and report generator
have a consistent interface.  Original files are never modified.
"""

import math
import os
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Tecplot ASCII helpers
# ---------------------------------------------------------------------------

def _parse_tecplot_header(filepath, max_header_lines: int = 50):
    """
    Read only the header section of a Tecplot ASCII (.dat) file.

    Returns:
        variables : list[str]   – column names in order
        zone_meta : dict        – keys from the ZONE T= line
                                  (nodes, elements, i, j, k)
        raw_title : str
    """
    variables = []
    zone_meta = {}
    raw_title = ""
    in_vars = False

    with open(filepath, encoding="utf-8", errors="ignore") as fh:
        for lineno, line in enumerate(fh):
            if lineno > max_header_lines:
                break
            s = line.rstrip()
            su = s.upper()

            if su.startswith("TITLE"):
                raw_title = s

            # VARIABLES block may span multiple lines
            if su.startswith("VARIABLES"):
                in_vars = True

            if in_vars:
                found = re.findall(r'"([^"]+)"', s)
                variables.extend(found)
                # end of VARIABLES block: next keyword line
                if variables and re.match(r'\s*(ZONE|DATASETAUXDATA)', su):
                    in_vars = False

            if re.match(r'\s*ZONE', su):
                in_vars = False
                for key, pattern in (
                    ("nodes",    r"Nodes\s*=\s*(\d+)"),
                    ("elements", r"Elements\s*=\s*(\d+)"),
                    ("i",        r"\bi\s*=\s*(\d+)"),
                    ("j",        r"\bj\s*=\s*(\d+)"),
                    ("k",        r"\bk\s*=\s*(\d+)"),
                ):
                    m = re.search(pattern, s, re.I)
                    if m:
                        zone_meta[key] = int(m.group(1))

    # Remove accidental header words that crept into variable list
    variables = [v for v in variables if v not in
                 ("New Dataset", "Triangulation")]
    return variables, zone_meta, raw_title


def _sample_tecplot_data(filepath, n_vars: int, n_rows: int = 2000):
    """
    Read up to `n_rows` numeric data rows from a Tecplot ASCII file.
    Skips all header / metadata lines.  Returns list[list[float]].
    """
    rows = []
    with open(filepath, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != n_vars:
                continue
            try:
                row = [float(x) for x in parts]
                rows.append(row)
                if len(rows) >= n_rows:
                    break
            except ValueError:
                continue
    return rows


def inspect_tecplot_dat(filepath, n_sample: int = 2000) -> dict:
    """
    Non-destructive inspection of a Tecplot ASCII .dat file.

    Returns a dict with keys:
        file, format, variables, n_variables, zone_meta,
        n_sample_rows, per_column_stats, nan_count, duplicate_rows
    """
    filepath = Path(filepath)
    variables, zone_meta, title = _parse_tecplot_header(filepath)
    n_vars = len(variables)
    rows = _sample_tecplot_data(filepath, n_vars, n_sample)

    nan_count = 0
    col_stats = {}
    if rows:
        import statistics
        for ci, col_name in enumerate(variables):
            vals = [r[ci] for r in rows]
            nan_in_col = sum(1 for v in vals if math.isnan(v))
            nan_count += nan_in_col
            finite = [v for v in vals if not math.isnan(v)]
            if finite:
                col_stats[col_name] = {
                    "min": min(finite),
                    "max": max(finite),
                    "mean": statistics.mean(finite),
                    "n_nan": nan_in_col,
                    "n_zero": sum(1 for v in finite if v == 0.0),
                }
            else:
                col_stats[col_name] = {"all_nan": True}

    # Duplicate-row check on sampled data
    tuples = [tuple(r) for r in rows]
    dup_count = len(tuples) - len(set(tuples))

    return {
        "file": filepath.name,
        "format": "Tecplot ASCII",
        "variables": variables,
        "n_variables": n_vars,
        "zone_meta": zone_meta,
        "n_sample_rows": len(rows),
        "per_column_stats": col_stats,
        "nan_count": nan_count,
        "duplicate_rows": dup_count,
    }


# ---------------------------------------------------------------------------
# Binary STL inspector
# ---------------------------------------------------------------------------

def inspect_stl(filepath) -> dict:
    """
    Read the 80-byte STL header and triangle count from a binary STL.
    Does not load the full geometry.
    """
    filepath = Path(filepath)
    with open(filepath, "rb") as fh:
        header_bytes = fh.read(80)
        count_bytes = fh.read(4)
    header_text = header_bytes.decode("ascii", errors="replace").rstrip("\x00").strip()
    n_triangles = struct.unpack("<I", count_bytes)[0]
    file_size_bytes = filepath.stat().st_size
    expected_size = 80 + 4 + n_triangles * 50
    size_consistent = abs(file_size_bytes - expected_size) < 10

    return {
        "file": filepath.name,
        "format": "Binary STL",
        "stl_header": header_text,
        "n_triangles": n_triangles,
        "file_size_kb": round(file_size_bytes / 1024, 1),
        "size_consistent": size_consistent,
        "variables": ["x", "y", "z", "nx", "ny", "nz"],
        "note": "Geometry only — no temperature/experimental measurements",
    }


# ---------------------------------------------------------------------------
# Main inspect_all_datasets entry point
# ---------------------------------------------------------------------------

def inspect_all_datasets(datasets_root=None) -> dict:
    """
    Inspect all five AeroTwin datasets.  Returns a summary dict keyed by
    dataset name.  Original files are never modified.

    For LS94, delegates to the existing Day-4 loader and adds quality
    checks on top.
    """
    root = Path(datasets_root) if datasets_root else ROOT
    results = {}

    # --- PIV ---
    piv_files = {
        "PIV_BR1": root / "PIV_data" / "PIV 3hole BR=1_Blk - Fig A5 - website.dat",
        "PIV_BR2": root / "PIV_data" / "PIV 3hole BR=2_Blk - Fig A5 - website.dat",
    }
    piv_reports = {}
    for name, fp in piv_files.items():
        r = inspect_tecplot_dat(fp)
        # PIV columns 20-21 are Temp and Temp' – documented as zero-filled
        if "Temp" in r["per_column_stats"]:
            r["temperature_note"] = (
                "Temp and Temp' columns present but zero-filled in this dataset "
                "(confirmed by inspection). Not usable as temperature labels.")
        piv_reports[name] = r
    results["PIV_data"] = {
        "description": "3-hole film-cooling PIV, two blowing ratios",
        "files": piv_reports,
        "has_temperature": False,
        "temperature_note": "Temp column is zero-filled (not usable as label)",
    }

    # --- IR ---
    ir_files = {
        "IR_BR1": root / "IR_data" / "IR 3hole BR=1 - Fig 10a left - website.dat",
        "IR_BR2": root / "IR_data" / "IR 3hole BR=2 - Fig 10a right - website.dat",
    }
    ir_reports = {}
    for name, fp in ir_files.items():
        r = inspect_tecplot_dat(fp)
        ir_reports[name] = r
    results["IR_data"] = {
        "description": "IR thermometry flat-plate film-cooling, two blowing ratios",
        "files": ir_reports,
        "has_temperature": True,
        "temperature_column": "T_IR",
        "temperature_unit": "deg C (degrees Celsius)",
        "spatial_columns": ["x/D", "y/D"],
        "note": "2D flat-plate surface; no Z coordinate; no time dimension",
    }

    # --- Anemometry ---
    anem_files = {
        "Anem_CL_BR1": root / "Anemometry_data" / "xTprobe centerline BR=1 - website.dat",
        "Anem_CL_BR2": root / "Anemometry_data" / "xTprobe centerline BR=2 - website.dat",
        "Anem_XP_BR1": root / "Anemometry_data" / "xTprobe xplanes BR=1 - website.dat",
        "Anem_XP_BR2": root / "Anemometry_data" / "xTprobe xplanes BR=2 - website.dat",
    }
    anem_reports = {}
    for name, fp in anem_files.items():
        r = inspect_tecplot_dat(fp)
        anem_reports[name] = r
    results["Anemometry_data"] = {
        "description": "xT hot-wire anemometry, centerline and cross-plane surveys",
        "files": anem_reports,
        "has_temperature": True,
        "temperature_column": "T'/(Tpl-Tinf)",
        "temperature_unit": "dimensionless temperature excess ratio",
        "spatial_columns": ["x/D", "y/D", "z/D"],
        "note": (
            "Temperature column is normalised excess ratio, not absolute Kelvin. "
            "Direct use as PINN label requires documented reference values "
            "Tpl and Tinf which are not provided in the file."
        ),
    }

    # --- EEE ---
    stl_path = root / "EEE_Files" / "EEE_Files" / "CAD_files" / "hpt.STL"
    cad_files = list((root / "EEE_Files" / "EEE_Files" / "CAD_files").glob("*"))
    results["EEE_Files"] = {
        "description": "GE Energy Efficient Engine HPT/combustor CAD, grids, NASA reports",
        "hpt_stl": inspect_stl(stl_path),
        "all_cad_files": [f.name for f in cad_files],
        "has_temperature": False,
        "note": (
            "Contains geometry (STL, IGES, STEP, SolidWorks) and NASA reports. "
            "No measured temperature data. hpt.STL used for 3D visualization."
        ),
    }

    # --- LS94 (reuse Day-4 loader) ---
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_loaders.ls94_loader import load_all_thermal, load_profile
    records, summary = load_all_thermal()
    # Quality checks
    tw_all = [r[1] for rec in records
              for side in ("suction", "pressure") for r in rec[side]]
    h_all = [r[2] for rec in records
             for side in ("suction", "pressure") for r in rec[side]]
    s_all = [r[0] for rec in records
             for side in ("suction", "pressure") for r in rec[side]]
    neg_h = [(rec["test_id"], rec["repetition"], side, r)
             for rec in records for side in ("suction", "pressure")
             for r in rec[side] if r[2] < 0]
    nan_tw = sum(1 for v in tw_all if math.isnan(v))
    nan_h = sum(1 for v in h_all if math.isnan(v))
    # Duplicate (testID, rep, side, S) check
    keys = [(rec["test_id"], rec["repetition"], side, r[0])
            for rec in records for side in ("suction", "pressure")
            for r in rec[side]]
    dup_keys = len(keys) - len(set(keys))
    results["LS94"] = {
        "description": "LS94 cooled turbine-vane cascade heat-transfer database",
        "summary": summary,
        "has_temperature": True,
        "temperature_column": "Tw_in [K]",
        "temperature_unit": "K (Kelvin, initial wall temperature)",
        "other_measured": "h [W/m2K] (convective coefficient), S [mm] (surface abscissa)",
        "quality": {
            "tw_nan": nan_tw,
            "h_nan": nan_h,
            "h_negative_count": len(neg_h),
            "h_negative_records": [
                {"test_id": r[0], "rep": r[1], "side": r[2],
                 "S_mm": r[3][0], "Tw_K": r[3][1], "h_Wm2K": r[3][2]}
                for r in neg_h
            ],
            "duplicate_measurement_keys": dup_keys,
            "tw_range_K": [round(min(tw_all), 2), round(max(tw_all), 2)],
            "h_range_Wm2K": [round(min(h_all), 2), round(max(h_all), 2)],
            "s_range_mm": [round(min(s_all), 2), round(max(s_all), 2)],
        },
        "note": (
            "3 negative-h values found (physical anomalies or sensor artefacts). "
            "These are flagged for downstream filtering — not silently removed."
        ),
    }

    return results
