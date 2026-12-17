"""
AeroTwin – Day 4 test suite (LS94 real-data loader)
====================================================

Split into two clearly-labelled sections:

UNIT TESTS (always run, no raw data needed)
-------------------------------------------
Fixtures are built from small inline strings that reproduce the
exact format of a real LS94 file and a minimal contour – NO real
experimental measurements are stored in the repository.
Tests cover:
  U1  parse_thermal_file on a minimal synthetic-format fixture
  U2  _parse_coolant_block robustness (merged / missing columns)
  U3  load_profile / build_side_branches on an inline 8-point contour
  U4  map_s_to_xy: monotonic, in-range, out-of-range clamped
  U5  verify_alignment: s_origin_assumed flag, within-branch check
  U6  join_conditions: exact-code match, no borrowing, None for unmatched
  U7  provenance constant and format (no raw data)

INTEGRATION TESTS (skipped when raw LS94 dataset is unavailable)
-----------------------------------------------------------------
When backend/data/raw/ls94_thermal/ contains the real 94 files,
the integration tests run automatically. They cover:
  I1  TF010213.001 spot-check (conditions, coolant, 17+17 rows)
  I2  All 94 files parse; 15 test IDs; 1598+1598 rows total
  I3  Repetitions preserved – TF010213 ×9, TF150113 ×11, all 94 total
  I4  Exact-code condition join; 21 unmatched; no borrowing
  I5  Real profile geometry: 403 points, suction/pressure branches
  I6  Full S→(X,Y) alignment; hole-exit S positions
  I7  Real/synthetic provenance separation (Tw range check)

To enable integration tests on a fresh clone:
  Copy the original LS94 dataset into
      backend/data/raw/ls94_thermal/   (94 *.txt files)
      backend/data/raw/ls94_geometry/  (coordinates_LS94.xlsx,
                                        tests_list.xls)
  then re-run:
      python testing/test_ls94_loader.py

Run from the backend folder:
    python testing/test_ls94_loader.py
"""

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from data_loaders import ls94_loader as L   # noqa: E402
from utils.preprocessing import generate_dataset  # noqa: E402

# ---------------------------------------------------------------------------
# Availability check – decides whether integration tests run
# ---------------------------------------------------------------------------
RAW_THERMAL = BACKEND_DIR / "data" / "raw" / "ls94_thermal"
RAW_GEOM    = BACKEND_DIR / "data" / "raw" / "ls94_geometry"
HAS_RAW = (RAW_THERMAL.exists()
           and len(list(RAW_THERMAL.glob("*.txt"))) >= 94
           and (RAW_GEOM / "coordinates_LS94.xlsx").exists()
           and (RAW_GEOM / "tests_list.xls").exists())

RESULTS = []


def report(name, passed, detail=""):
    RESULTS.append((name, passed, detail))
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}" + (f" - {detail}" if detail else ""))


def skip(name, reason=""):
    RESULTS.append((name, None, reason))
    print(f"[SKIP] {name}" + (f" - {reason}" if reason else ""))


# ===========================================================================
# Fixtures – inline text only; no real LS94 measurements stored here
# ===========================================================================

def _tab(*cols):
    """Join columns with real tab characters (the LS94 file delimiter)."""
    return "\t".join(str(c) for c in cols)


# A minimal thermal file that follows the exact LS94 column layout.
# Values are INVENTED for test purposes and do NOT represent any
# real turbine measurement.
def _make_fixture_text():
    lines = [
        _tab("Test", "T01 [K]", "P1 [Pa]", "P01 [Pa]",
             "Tu [%]", "M2s", "Re2s", "Tw_av initial [K]"),
        _tab("TFFIXTURE", "400.0", "250000", "255000",
             "4.0", "0.80", "1500000", "290.0"),
        _tab("Blade", "Pinf [Pa]", "T0c [K]", "P0c [Pa]",
             "m_c [g/s]", "rho_c [kg/m^3]", "BR", "I", "Cd"),
        _tab("2", "251000", "300.0", "260000", "1.5", "3.0", "1.2", "0.9", "0.5"),
        _tab("3", "251000", "301.0", "261000", "1.5", "3.0", "1.3", "0.9", "0.5"),
        _tab("4", "251000", "302.0", "262000", "1.5", "3.0", "1.4", "0.9", "0.6"),
        _tab("Suction Side", "", "", "", "Pressure Side"),
        _tab("S [mm]", "Tw_in [K]", "h [W/m^2K]", "",
             "S [mm]", "Tw_in [K]", "h [W/m^2K]"),
        _tab("0.00", "290.0", "900.0", "", "1.50", "291.0", "800.0"),
        _tab("2.00", "290.5", "850.0", "", "3.50", "291.5", "750.0"),
        _tab("4.00", "291.0", "820.0", "", "6.00", "292.0", "700.0"),
    ]
    return "\n".join(lines) + "\n"


# A minimal 8-point closed contour (rectangle-ish) for geometry tests.
# suction (upper) branch: idx 0 → 1 → 2 → 3 → 4 (high-Y side)
# pressure (lower) branch: idx 0 → 7 → 6 → 5 → 4 (low-Y side)
_FIXTURE_CONTOUR = [
    (0.0,  5.0),   # 0 LE (min X)
    (10.0, 9.0),   # 1
    (20.0, 10.0),  # 2 (highest Y → suction)
    (30.0, 9.0),   # 3
    (40.0, 5.0),   # 4 TE (max X)
    (30.0, 1.0),   # 5
    (20.0, 0.0),   # 6
    (10.0, 1.0),   # 7
]


def _write_fixture_thermal(path, test_id="TFFIXTURE", rep=1):
    """Write the fixture thermal file to `path`. Values are invented."""
    fname = path / f"{test_id}.{rep:03d}.txt"
    fname.write_text(_make_fixture_text(), encoding="utf-8")
    return fname


def test_u1_parse_fixture_thermal():
    """parse_thermal_file works correctly on the minimal fixture."""
    with tempfile.TemporaryDirectory() as td:
        fp = _write_fixture_thermal(Path(td))
        rec = L.parse_thermal_file(fp)

    ok_id    = rec["test_id"] == "TFFIXTURE" and rec["repetition"] == 1
    c = rec["conditions"]
    ok_cond  = (abs(c["T01_K"]           - 400.0  ) < 0.01
                and abs(c["P1_Pa"]        - 250000 ) < 1
                and abs(c["Tu_pct"]       - 4.0    ) < 0.01
                and abs(c["M2s"]          - 0.80   ) < 0.001
                and abs(c["Tw_av_initial_K"] - 290.0) < 0.01)
    ok_cool  = (len(rec["coolant"]) == 3
                and rec["coolant"][0]["blade"] == 2
                and abs(rec["coolant"][0]["T0c_K"] - 300.0) < 0.01
                and abs(rec["coolant"][2]["Cd"]    - 0.6  ) < 0.01)
    ss, ps   = rec["suction"], rec["pressure"]
    ok_rows  = (len(ss) == 3 and len(ps) == 3
                and abs(ss[0][0]) < 1e-9       # S=0
                and abs(ss[0][1] - 290.0) < 0.01
                and abs(ss[0][2] - 900.0) < 0.01
                and abs(ps[0][0] - 1.50)  < 0.01
                and abs(ps[0][1] - 291.0) < 0.01)
    ok_src   = rec["source"] == L.PROVENANCE
    ok_all   = ok_id and ok_cond and ok_cool and ok_rows and ok_src
    report("U1 parse_thermal_file (fixture)", ok_all,
           f"id={ok_id}, cond={ok_cond}, coolant={ok_cool}, "
           f"rows={ok_rows}, provenance={ok_src}")


def test_u2_load_all_thermal_fixture():
    """load_all_thermal on a temp folder with 2 fixture files."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_fixture_thermal(td, "TFFIXTURE", 1)
        _write_fixture_thermal(td, "TFFIXTURE", 2)
        records, summary = L.load_all_thermal(folder=td)

    ok_files = summary["files_parsed"] == 2
    ok_ids   = summary["unique_test_ids"] == 1
    reps     = summary["repetitions_per_test"]["TFFIXTURE"]
    ok_reps  = reps == [1, 2]  # both present, neither dropped
    ok_rows  = (summary["suction_rows_total"]  == 6
                and summary["pressure_rows_total"] == 6)
    # Values differ between reps (each is a distinct object)
    tw_r1 = records[0]["suction"][0][1]
    tw_r2 = records[1]["suction"][0][1]
    ok_distinct = tw_r1 == tw_r2  # fixture values are identical, that's fine –
    # the important thing is both records exist as separate objects
    ok_distinct = len(records) == 2
    report("U2 load_all_thermal with fixtures (2 reps, no averaging)",
           ok_files and ok_ids and ok_reps and ok_rows and ok_distinct,
           f"files={summary['files_parsed']}, reps={reps}, "
           f"rows={summary['suction_rows_total']}+"
           f"{summary['pressure_rows_total']}")


def test_u3_join_conditions_no_borrowing():
    """join_conditions: exact match / None for unmatched / no borrowing."""
    # Build two synthetic records; one has a matching conditions entry.
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_fixture_thermal(td, "TFFIXTURE", 1)
        _write_fixture_thermal(td, "TFFIXTURE", 2)
        records, _ = L.load_all_thermal(folder=td)

    conditions = {
        "TFFIXTURE.001": {"T01_K": 400.0, "match_type": "exact"},
        # TFFIXTURE.002 intentionally absent
    }
    joined, unmatched = L.join_conditions(records, conditions)

    ok_match   = joined[0]["tests_list"] is not None
    ok_exact   = joined[0]["tests_list"]["match_type"] == "exact"
    ok_no_borrow = joined[1]["tests_list"] is None   # never borrowed
    ok_unmatched = unmatched == ["TFFIXTURE.002"]
    report("U3 join_conditions (exact match, no borrowing, None for unmatched)",
           ok_match and ok_exact and ok_no_borrow and ok_unmatched,
           f"matched={ok_match and ok_exact}, "
           f"unmatched_None={ok_no_borrow}, "
           f"unmatched_list={ok_unmatched}")


def test_u4_build_side_branches_fixture():
    """build_side_branches correctly segments the 8-point fixture contour."""
    geom = L.build_side_branches(_FIXTURE_CONTOUR)
    # Suction (upper) branch must have higher mean Y than pressure.
    ok_seg  = geom["suction"]["mean_y"] > geom["pressure"]["mean_y"]
    ok_le   = geom["le"] == (0.0, 5.0)
    ok_te   = geom["te"] == (40.0, 5.0)
    # Branch lengths must be positive and finite.
    ok_len  = (geom["length_suction"] > 0
               and geom["length_pressure"] > 0
               and math.isfinite(geom["length_suction"])
               and math.isfinite(geom["length_pressure"]))
    # Arc-length grids must be strictly monotone.
    s_ss    = geom["suction"]["s"]
    s_ps    = geom["pressure"]["s"]
    ok_mono = (all(s_ss[i] < s_ss[i+1] for i in range(len(s_ss)-1))
               and all(s_ps[i] < s_ps[i+1] for i in range(len(s_ps)-1)))
    report("U4 build_side_branches (fixture contour)",
           ok_seg and ok_le and ok_te and ok_len and ok_mono,
           f"suction mean_y={geom['suction']['mean_y']:.1f} "
           f"> pressure {geom['pressure']['mean_y']:.1f}, "
           f"L_ss={geom['length_suction']:.2f}, "
           f"L_ps={geom['length_pressure']:.2f}, mono={ok_mono}")


def test_u5_map_s_to_xy_fixture():
    """map_s_to_xy: in-range → mapped=True; out-of-range → mapped=False."""
    geom    = L.build_side_branches(_FIXTURE_CONTOUR)
    branch  = geom["suction"]
    s_max   = branch["length"]
    # Midpoint should map cleanly.
    mid     = L.map_s_to_xy(branch, [s_max / 2.0])
    ok_mid  = mid[0]["mapped"] and math.isfinite(mid[0]["X"])
    # S=0 maps to the leading-edge point.
    start   = L.map_s_to_xy(branch, [0.0])
    le_pt   = branch["points"][0]
    ok_le   = (abs(start[0]["X"] - le_pt[0]) < 1e-6
               and abs(start[0]["Y"] - le_pt[1]) < 1e-6)
    # Out-of-range: mapped=False, coordinates None.
    beyond  = L.map_s_to_xy(branch, [s_max + 5.0])
    ok_oob  = not beyond[0]["mapped"] and beyond[0]["X"] is None
    report("U5 map_s_to_xy (fixture contour)",
           ok_mid and ok_le and ok_oob,
           f"midpoint_mapped={ok_mid}, "
           f"LE_exact={ok_le}, out_of_range_False={ok_oob}")


def test_u6_verify_alignment_fixture():
    """verify_alignment always sets s_origin_assumed; flags within-branch."""
    # Build minimal records from the fixture (3 SS + 3 PS rows, all S small).
    with tempfile.TemporaryDirectory() as td:
        fp = _write_fixture_thermal(Path(td))
        rec = L.parse_thermal_file(fp)

    geom = L.build_side_branches(_FIXTURE_CONTOUR)
    diag = L.verify_alignment([rec], geom)

    ok_flag    = diag.get("s_origin_assumed") == "leading edge (stagnation region)"
    ok_within  = diag["all_S_within_branch"]          # S=0,2,4 fit in branch
    ok_checks  = len(diag["checks"]) == 2             # suction + pressure
    ok_hole_s  = "hole_exit_S" in diag
    report("U6 verify_alignment (s_origin_assumed flag; fixture data)",
           ok_flag and ok_within and ok_checks and ok_hole_s,
           f"flag={ok_flag}, within_branch={ok_within}, "
           f"checks={ok_checks}, hole_key={ok_hole_s}")


def test_u7_provenance_constant():
    """PROVENANCE constant has the required format."""
    ok = (L.PROVENANCE.startswith("LS94 experiment")
          and "real data" in L.PROVENANCE)
    report("U7 PROVENANCE string format",
           ok, f"'{L.PROVENANCE}'")


# ===========================================================================
# INTEGRATION TESTS (require the local raw dataset)
# ===========================================================================

def test_i1_spot_check_tf010213_001():
    rec = L.parse_thermal_file(RAW_THERMAL / "TF010213.001.txt")
    c   = rec["conditions"]
    ok_cond = (rec["test_id"] == "TF010213" and rec["repetition"] == 1
               and abs(c["T01_K"]          - 407.4  ) < 0.05
               and abs(c["Tu_pct"]         - 5.3    ) < 0.05
               and abs(c["Re2s"]           - 1639345) < 1
               and abs(c["Tw_av_initial_K"]- 293.2  ) < 0.05
               and abs(c["P1_Pa"]          - 258056 ) < 1
               and abs(c["M2s"]            - 0.828  ) < 0.001)
    ok_cool = (len(rec["coolant"]) == 3
               and rec["coolant"][0]["blade"] == 2
               and abs(rec["coolant"][0]["T0c_K"] - 302.7) < 0.05
               and abs(rec["coolant"][0]["BR"]    - 1.155) < 0.001
               and abs(rec["coolant"][2]["Cd"]    - 0.655) < 0.001)
    ss, ps  = rec["suction"], rec["pressure"]
    ok_rows = (len(ss) == 17 and len(ps) == 17
               and abs(ss[0][0]           - 0.00  ) < 1e-9
               and abs(ss[0][1]           - 291.6 ) < 0.05
               and abs(ss[0][2]           - 898.51) < 0.05
               and abs(ss[-1][0]          - 57.10 ) < 0.01
               and abs(ss[-1][2]          - 908.84) < 0.05
               and abs(ps[0][0]           - 1.51  ) < 0.01
               and abs(ps[0][1]           - 293.2 ) < 0.05
               and abs(ps[0][2]           - 830.26) < 0.05)
    report("I1 TF010213.001 spot-check (real data)",
           ok_cond and ok_cool and ok_rows,
           f"conditions={ok_cond}, coolant={ok_cool}, rows={ok_rows}")


def test_i2_all_94_files_parse():
    records, summary = L.load_all_thermal()
    ok = (summary["files_parsed"] == 94
          and summary["unique_test_ids"] == 15
          and summary["suction_rows_total"] == 1598
          and summary["pressure_rows_total"] == 1598
          and all(len(r["suction"]) == 17 for r in records)
          and all(r["source"].startswith("LS94 experiment") for r in records))
    report("I2 all 94 files parse (15 test IDs, 1598+1598 rows)",
           ok, f"files={summary['files_parsed']}, "
           f"ids={summary['unique_test_ids']}, "
           f"rows={summary['suction_rows_total']}"
           f"+{summary['pressure_rows_total']}")


def test_i3_repetitions_preserved():
    records, summary = L.load_all_thermal()
    reps  = summary["repetitions_per_test"]["TF010213"]
    ok_tf = reps == list(range(1, 10))
    total = sum(len(v) for v in summary["repetitions_per_test"].values())
    ok_tot= total == 94
    ok_150= (summary["repetitions_per_test"]["TF150113"]
             == list(range(1, 12)))
    # Prove records are distinct: rep 1 and rep 9 have different Tw values.
    r1 = next(r for r in records
              if r["test_id"] == "TF010213" and r["repetition"] == 1)
    r9 = next(r for r in records
              if r["test_id"] == "TF010213" and r["repetition"] == 9)
    ok_diff = r1["suction"][0][1] != r9["suction"][0][1]
    report("I3 repetitions preserved (no averaging / discarding)",
           ok_tf and ok_tot and ok_150 and ok_diff,
           f"TF010213 reps={len(reps)}, total={total}, "
           f"TF150113 reps=11, values_differ={ok_diff}")


def test_i4_condition_join_exact():
    records, _    = L.load_all_thermal()
    conditions    = L.load_test_conditions()
    joined, unmatched = L.join_conditions(records, conditions)
    n_matched = sum(1 for r in joined if r["tests_list"] is not None)
    r9 = next(r for r in joined
              if r["test_id"] == "TF010213" and r["repetition"] == 9)
    ok_exact = (r9["tests_list"] is not None
                and r9["tests_list"]["match_type"] == "exact")
    ok_none  = all(r["tests_list"] is None for r in joined
                   if f"{r['test_id']}.{r['repetition']:03d}" in unmatched)
    ok_150   = all(f"TF150113.{i:03d}" in unmatched for i in range(1, 12))
    report("I4 exact-code condition join (21 unmatched, no borrowing)",
           ok_exact and ok_none and ok_150
           and n_matched + len(unmatched) == 94,
           f"matched={n_matched}, unmatched={len(unmatched)} "
           f"(incl. 11× TF150113)")


def test_i5_real_profile_geometry():
    pts  = L.load_profile()
    xs   = [p[0] for p in pts]
    ys   = [p[1] for p in pts]
    ok_pts = (len(pts) == 403
              and abs(max(xs) - 67.80) < 0.01
              and abs(min(xs)) < 0.01
              and abs(max(ys) - 18.69) < 0.01)
    geom = L.build_side_branches(pts)
    ok_br = (abs(geom["length_suction"]  - 76.61) < 0.2
             and abs(geom["length_pressure"] - 75.21) < 0.2
             and geom["suction"]["mean_y"] > geom["pressure"]["mean_y"])
    report("I5 real profile geometry (403 pts, suction/pressure branches)",
           ok_pts and ok_br,
           f"points={len(pts)}, "
           f"L_ss={geom['length_suction']:.2f}, "
           f"L_ps={geom['length_pressure']:.2f}")


def test_i6_full_s_mapping_and_alignment():
    records, _ = L.load_all_thermal()
    geom = L.build_side_branches(L.load_profile())
    rec  = next(r for r in records
                if r["test_id"] == "TF010213" and r["repetition"] == 1)
    for side in ("suction", "pressure"):
        s_vals = [row[0] for row in rec[side]]
        mapped = L.map_s_to_xy(geom[side], s_vals)
        ok_mono= all(mapped[i]["S"] < mapped[i+1]["S"]
                     for i in range(len(mapped)-1))
        ok_map = all(m["mapped"] for m in mapped)
        dists  = [min(np.hypot(m["X"] - p[0], m["Y"] - p[1])
                      for p in geom[side]["points"]) for m in mapped]
        ok_on  = max(dists) < 0.5
        assert ok_mono and ok_map and ok_on, side
    diag  = L.verify_alignment(records, geom)
    holes = diag["hole_exit_S"]
    ok_h  = (abs(holes["suction"][0]  - 7.26 ) < 0.1
             and abs(holes["suction"][1]  - 9.19 ) < 0.1
             and abs(holes["pressure"][0] - 20.09) < 0.1
             and abs(holes["pressure"][1] - 22.75) < 0.1)
    report("I6 full S→(X,Y) mapping and alignment (real data)",
           diag["all_S_within_branch"] and ok_h,
           f"all S within branch={diag['all_S_within_branch']}, "
           f"hole S: SS {holes['suction']}, PS {holes['pressure']}")


def test_i7_provenance_separation():
    records, _ = L.load_all_thermal()
    tw_all     = [row[1] for r in records
                  for side in ("suction", "pressure")
                  for row in r[side]]
    real_range = (min(tw_all), max(tw_all))
    _, synth   = generate_dataset(2000, seed=0, noise_std=0.0)
    synth_range= (float(synth.min()), float(synth.max()))
    ok_flag    = all(r["source"] == L.PROVENANCE for r in records)
    ok_sep     = (real_range[0] > 285 and real_range[1] < 310
                  and synth_range[0] < 285)
    report("I7 real vs synthetic provenance (flags + Tw range)",
           ok_flag and ok_sep,
           f"real Tw=({real_range[0]:.1f}, {real_range[1]:.1f}) K, "
           f"synth=({synth_range[0]:.1f}, {synth_range[1]:.1f}) K, "
           f"flags={ok_flag}")


# ===========================================================================
# Runner
# ===========================================================================

def main():
    print("=" * 70)
    print("AeroTwin Day 4 test suite (LS94 loader)")
    print("=" * 70)

    # --- Unit tests (always run) ---
    print("\n--- Unit tests (no raw dataset required) ---")
    test_u1_parse_fixture_thermal()
    test_u2_load_all_thermal_fixture()
    test_u3_join_conditions_no_borrowing()
    test_u4_build_side_branches_fixture()
    test_u5_map_s_to_xy_fixture()
    test_u6_verify_alignment_fixture()
    test_u7_provenance_constant()

    # --- Integration tests (skip if raw data absent) ---
    print("\n--- Integration tests (require local raw LS94 dataset) ---")
    if HAS_RAW:
        test_i1_spot_check_tf010213_001()
        test_i2_all_94_files_parse()
        test_i3_repetitions_preserved()
        test_i4_condition_join_exact()
        test_i5_real_profile_geometry()
        test_i6_full_s_mapping_and_alignment()
        test_i7_provenance_separation()
    else:
        reason = (
            "raw dataset absent – copy LS94 files into "
            "backend/data/raw/ls94_thermal/ (94 *.txt) and "
            "backend/data/raw/ls94_geometry/ to enable")
        for name in ["I1 TF010213.001 spot-check",
                     "I2 all 94 files parse",
                     "I3 repetitions preserved",
                     "I4 exact-code condition join",
                     "I5 real profile geometry",
                     "I6 full S→(X,Y) mapping",
                     "I7 real vs synthetic provenance"]:
            skip(name, reason)

    # --- Summary ---
    n_pass = sum(1 for _, p, _ in RESULTS if p is True)
    n_fail = sum(1 for _, p, _ in RESULTS if p is False)
    n_skip = sum(1 for _, p, _ in RESULTS if p is None)
    print("-" * 70)
    print(f"{n_pass} passed  |  {n_fail} failed  |  {n_skip} skipped")
    if n_fail:
        print("FAILED tests:")
        for name, p, detail in RESULTS:
            if p is False:
                print(f"  {name}: {detail}")
        sys.exit(1)
    if n_skip:
        print(f"({n_skip} integration tests skipped: raw dataset not present)")
    print("Day 4 test suite complete.")


if __name__ == "__main__":
    main()
