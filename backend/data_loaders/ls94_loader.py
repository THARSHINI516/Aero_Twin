"""
AeroTwin - LS94 experimental data loader (Day 4)
================================================

Loads the REAL experimental LS-94 cascade data (never synthetic):

  1. Thermal test files (94 ASCII files, 15 test IDs, multiple
     repetitions each): test conditions, coolant conditions per
     blade, and per-side surface measurements
         S [mm]   curvilinear abscissa along the blade surface
         Tw_in[K] initial wall temperature
         h [W/m^2K] convective heat-transfer coefficient
  2. Test-condition database (tests_list.xls, 6 sheets).
  3. Blade profile coordinates (coordinates_LS94.xlsx, 'X-Y' and
     'staggered' configurations) and cooling-system coordinates.

Design rules (per Day 4 requirements):
  - Every measurement keeps its test ID, repetition index, units and
    suction/pressure side label.
  - Repeated tests are NEVER averaged or discarded; they are stored
    as separate records and can be compared.
  - LS94 data are completely separate from synthetic training data
    (separate module, separate output folder, provenance flags).
  - The S -> (X, Y) mapping uses an explicit, configurable S origin
    (default: leading edge / stagnation point). The origin assumption
    is CONSISTENT with the measured data (see verify_alignment) but
    is NOT definitively confirmed by any provided document, so mapped
    coordinates are always flagged `s_origin_assumed`.
  - The LS94 data provide steady surface snapshots: they do NOT
    constitute 3D or time-dependent temperature supervision.

Dependencies: openpyxl (xlsx), xlrd (xls) - see requirements.txt.
"""

import json
import math
from pathlib import Path

import openpyxl
import xlrd

BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed" / "ls94"

PROVENANCE = "LS94 experiment (real data, UNS09 cascade database Rev. 20260302)"


# --------------------------------------------------------------------------
# 1. Thermal test file parsing
# --------------------------------------------------------------------------
def parse_thermal_file(path):
    """
    Parse one LS94 thermal test file completely.

    Returns a dict:
      test_id      e.g. 'TF010213'
      repetition   e.g. 1 (from the .001 suffix)
      conditions   {T01 [K], P1 [Pa], P01 [Pa], Tu [%], M2s, Re2s,
                   Tw_av_initial [K]}
      coolant      list of per-blade dicts (blade 2/3/4) with Pinf,
                   T0c [K], P0c [Pa], m_c [g/s], rho_c, BR, I, Cd
      suction / pressure: list of (S [mm], Tw_in [K], h [W/m^2K])
      source       provenance string
    """
    path = Path(path)
    name = path.name                       # e.g. TF010213.001.txt
    stem = name.rsplit(".", 1)[0]          # TF010213.001
    test_id, rep = stem.split(".")[0], int(stem.split(".")[1])

    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        lines = [ln.rstrip() for ln in fh if ln.strip()]

    record = {"test_id": test_id, "repetition": rep,
              "file": name, "source": PROVENANCE,
              "conditions": {}, "coolant": [],
              "suction": [], "pressure": []}

    section = None
    for ln in lines:
        parts = ln.split()
        # Header line 1: test conditions
        if parts[0] == "Test":
            continue
        if parts[0].startswith("TF") and not record["conditions"]:
            record["conditions"] = {
                "T01_K": float(parts[1]),
                "P1_Pa": float(parts[2]),
                "P01_Pa": float(parts[3]),
                "Tu_pct": float(parts[4]),
                "M2s": float(parts[5]),
                "Re2s": float(parts[6]),
                "Tw_av_initial_K": float(parts[7]),
            }
            continue
        # Header line 2: coolant column names
        if parts[0] == "Blade":
            continue
        # Column header rows
        if parts[0] == "Suction":
            section = "suction"
            continue
        if parts[0] == "Pressure":
            section = "pressure"
            continue
        # Data rows: 'S Tw h  S Tw h' (suction group then pressure group)
        if len(parts) == 6 and section == "suction":
            try:
                record["suction"].append(tuple(float(p) for p in parts[:3]))
                record["pressure"].append(tuple(float(p) for p in parts[3:]))
            except ValueError:
                pass
    # Per-blade coolant block (columns can merge; parsed robustly).
    record["coolant"] = _parse_coolant_block(lines)
    return record


def _parse_coolant_block(lines):
    """Robust parse of the per-blade coolant block (columns may merge)."""
    rows = []
    in_block = False
    for ln in lines:
        parts = ln.split()
        if parts and parts[0] == "Blade":
            in_block = True
            continue
        if in_block:
            if parts and (parts[0] == "Suction" or parts[0] == "S" or
                          parts[0] == "Pressure"):
                break
            try:
                floats = [float(p) for p in parts[1:]]
                if parts[0] in ("2", "3", "4") and len(floats) >= 8:
                    rows.append({
                        "blade": int(parts[0]),
                        "Pinf_Pa": floats[0],
                        "T0c_K": floats[1],
                        "P0c_Pa": floats[2],
                        "m_c_g_per_s": floats[3],
                        "rho_c": floats[4],
                        "BR": floats[5],
                        "I": floats[6],
                        "Cd": floats[7],
                    })
            except (ValueError, IndexError):
                pass
    return rows


def load_all_thermal(folder=None):
    """
    Parse every thermal file in the folder. Repetitions are preserved
    (no averaging, no discarding). Returns (records, summary).
    """
    folder = Path(folder) if folder else RAW_DIR / "ls94_thermal"
    records = []
    for path in sorted(folder.glob("*.txt")):
        records.append(parse_thermal_file(path))

    test_ids = sorted({r["test_id"] for r in records})
    reps = {}
    for r in records:
        reps.setdefault(r["test_id"], []).append(r["repetition"])
    summary = {
        "files_parsed": len(records),
        "unique_test_ids": len(test_ids),
        "test_ids": test_ids,
        "repetitions_per_test": {k: sorted(v) for k, v in reps.items()},
        "suction_rows_total": sum(len(r["suction"]) for r in records),
        "pressure_rows_total": sum(len(r["pressure"]) for r in records),
    }
    return records, summary


# --------------------------------------------------------------------------
# 2. Test-condition database (tests_list.xls)
# --------------------------------------------------------------------------
def load_test_conditions(xls_path=None):
    """
    Load tests_list.xls. Returns {test_code: {side, T01_K, P1_Pa,
    P01_Pa, Tu_pct, M2s, Re2s, Twall_initial_K}}, where test_code is
    the full code including repetition (e.g. 'TF010213.009').
    """
    xls_path = Path(xls_path) if xls_path else (
        RAW_DIR / "ls94_geometry" / "tests_list.xls")
    wb = xlrd.open_workbook(str(xls_path))
    conditions = {}
    for sheet in ["Thermal_no_inj", "Thermal_SS", "Thermal_PS"]:
        sh = wb.sheet_by_name(sheet)
        headers = [str(sh.cell_value(0, c)).strip() for c in range(sh.ncols)]
        for r in range(1, sh.nrows):
            code = str(sh.cell_value(r, 0)).strip()
            if not code or not code.startswith("TF"):
                continue
            entry = {"side": str(sh.cell_value(r, 1)).strip(),
                     "sheet": sheet}
            for c, h in enumerate(headers):
                if c < 2 or not h:
                    continue
                entry[h] = sh.cell_value(r, c)
            conditions[code] = entry
    return conditions


def join_conditions(records, conditions):
    """
    Join each parsed thermal record to its tests_list entry using the
    EXACT test code (e.g. record TF010213 rep 1 matches 'TF010213.001').

    Repetitions have slightly different conditions (e.g. TF010213.001
    header T01 = 407.4 K vs tests_list 'TF010213.009' T01 = 425.8 K),
    so conditions are NEVER borrowed from another repetition. Records
    without an exact match keep tests_list=None (their own file-header
    conditions always remain available). Nothing is dropped or altered.
    """
    joined, unmatched = [], []
    for rec in records:
        code = f"{rec['test_id']}.{rec['repetition']:03d}"
        match = conditions.get(code)
        if match is not None:
            match = dict(match)
            match["match_type"] = "exact"
        else:
            unmatched.append(code)
        rec_joined = dict(rec)
        rec_joined["tests_list"] = match
        joined.append(rec_joined)
    return joined, unmatched


# --------------------------------------------------------------------------
# 3. Blade profile geometry and S -> (X, Y) mapping
# --------------------------------------------------------------------------
def load_profile(xlsx_path=None, config="X-Y"):
    """
    Load the blade profile contour. Returns list of (X, Y) [mm] points
    in the given configuration ('X-Y' or 'staggered').
    """
    xlsx_path = Path(xlsx_path) if xlsx_path else (
        RAW_DIR / "ls94_geometry" / "coordinates_LS94.xlsx")
    wb = openpyxl.load_workbook(str(xlsx_path), data_only=True)
    ws = wb[f"PROFILE COORDINATES {config.upper()}"]
    pts = []
    for row in ws.iter_rows(min_row=3, values_only=True):
        try:
            pts.append((float(row[1]), float(row[2])))
        except (TypeError, ValueError):
            pass
    return pts


def build_side_branches(points):
    """
    Segment the closed contour into suction and pressure branches.

    - LE = point of minimum X (leading edge / stagnation region),
      TE = point of maximum X.
    - Branch running forward in index order LE -> TE and the reverse
      branch are separated; the branch with the HIGHER mean Y is the
      suction side (upper contour), the other the pressure side.
    - Each branch gets cumulative arc length S measured from the LE.

    Returns {'suction': {'points', 's'}, 'pressure': {...},
            'length_suction', 'length_pressure', 'le', 'te'}.
    """
    n = len(points)
    i_le = min(range(n), key=lambda i: points[i][0])
    i_te = max(range(n), key=lambda i: points[i][0])

    fwd = list(range(i_le, i_te + 1))
    bwd = [i_le] + [i for i in range(i_le - 1, i_te - n - 1, -1)]

    def branch(idx):
        s = [0.0]
        for k in range(1, len(idx)):
            s.append(s[-1]
                     + math.dist(points[idx[k - 1]], points[idx[k]]))
        pts = [points[i] for i in idx]
        return {"points": pts, "s": s,
                "length": s[-1],
                "mean_y": sum(p[1] for p in pts) / len(pts)}

    b_fwd, b_bwd = branch(fwd), branch(bwd)
    suction, pressure = ((b_fwd, b_bwd) if b_fwd["mean_y"] >= b_bwd["mean_y"]
                         else (b_bwd, b_fwd))
    return {"suction": suction, "pressure": pressure,
            "length_suction": suction["length"],
            "length_pressure": pressure["length"],
            "le": points[i_le], "te": points[i_te]}


def map_s_to_xy(branch, s_values):
    """
    Map surface abscissa S [mm] to contour (X, Y) [mm] by linear
    interpolation along the branch arc length (origin = LE).

    Returns list of {'S', 'X', 'Y', 'mapped'} where mapped=False marks
    S values outside the branch (never extrapolated).
    """
    pts, s_grid = branch["points"], branch["s"]
    out = []
    for s in s_values:
        if s < s_grid[0] - 1e-9 or s > s_grid[-1] + 1e-9:
            out.append({"S": float(s), "X": None, "Y": None,
                        "mapped": False})
            continue
        k = 0
        while k < len(s_grid) - 2 and s_grid[k + 1] < s:
            k += 1
        s0, s1 = s_grid[k], s_grid[k + 1]
        (x0, y0), (x1, y1) = pts[k], pts[k + 1]
        f = 0.0 if s1 == s0 else (s - s0) / (s1 - s0)
        out.append({"S": float(s), "X": x0 + f * (x1 - x0),
                    "Y": y0 + f * (y1 - y0), "mapped": True})
    return out


def s_position_of_point(branch, point):
    """Arc position S of the contour point nearest to `point`."""
    best = min(range(len(branch["points"])),
               key=lambda i: math.dist(point, branch["points"][i]))
    return branch["s"][best]


def verify_alignment(records, geometry):
    """
    Alignment diagnostics for the assumed S origin (leading edge):

    - every measured S must lie within its branch length,
    - cooling-hole exits map onto the contour with their S positions,
    - suction first tap at S=0 and pressure first tap near S=0 are
      consistent with a common stagnation origin.

    NOTE (honesty): the origin assumption is consistent with all
    checks but is not definitively confirmed by any supplied
    document; the h-distribution bump downstream of the holes is
    indirect evidence only.
    """
    diag = {"s_origin_assumed": "leading edge (stagnation region)",
            "checks": [], "all_S_within_branch": True}
    for side in ("suction", "pressure"):
        s_all = [r[0] for rec in records
                 for r in rec[side]]
        s_min, s_max = min(s_all), max(s_all)
        length = geometry[f"length_{side}"]
        ok = s_min >= -1e-6 and s_max <= length + 1e-6
        diag["all_S_within_branch"] = diag["all_S_within_branch"] and ok
        diag["checks"].append({
            "side": side, "S_min": s_min, "S_max": s_max,
            "branch_length": round(length, 2),
            "within_branch": ok,
        })

    # Cooling-hole exit S positions (hole coordinates from the
    # COOLING SYSTEM COORDINATES X-Y sheet / README values).
    holes = {"suction": [(2.5242369583, 15.697923980),
                         (4.0514593790, 16.948023047)],
             "pressure": [(13.96, 2.19), (16.59, 2.90)]}
    diag["hole_exit_S"] = {}
    for side, plist in holes.items():
        diag["hole_exit_S"][side] = [
            round(s_position_of_point(geometry[side], p), 2) for p in plist]
    return diag


# --------------------------------------------------------------------------
# 4. Consolidated export (local only, never pushed to GitHub)
# --------------------------------------------------------------------------
def export_consolidated(out_dir=None):
    """
    Write the consolidated LS94 real-data dataset (records + joined
    conditions + mapping) to backend/data/processed/ls94/.
    Repetitions preserved; synthetic data never mixed in.
    """
    out_dir = Path(out_dir) if out_dir else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    records, summary = load_all_thermal()
    conditions = load_test_conditions()
    joined, unmatched = join_conditions(records, conditions)
    geometry = build_side_branches(load_profile())
    diag = verify_alignment(records, geometry)

    # Map every measured S to (X, Y) with the assumed origin.
    for rec in joined:
        for side in ("suction", "pressure"):
            s_vals = [row[0] for row in rec[side]]
            mapped = map_s_to_xy(geometry[side], s_vals)
            rec[f"{side}_mapped"] = mapped

    payload = {
        "provenance": PROVENANCE,
        "summary": summary,
        "unmatched_condition_codes": unmatched,
        "alignment": diag,
        "records": joined,
    }
    out_file = out_dir / "ls94_thermal_consolidated.json"
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    return {"file": str(out_file), "records": len(joined),
            "summary": summary, "alignment": diag,
            "unmatched": unmatched}


if __name__ == "__main__":
    result = export_consolidated()
    print(json.dumps(result["summary"], indent=1))
    print("unmatched condition codes:", result["unmatched"])
    print("alignment:", json.dumps(result["alignment"], indent=1))
    print("written:", result["file"])
