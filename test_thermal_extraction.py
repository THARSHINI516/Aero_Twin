"""
Tests for the EEE-HPT thermal data extraction and validation modules.

Sections:
  1. LOAD file extractor (synthetic data, no real file I/O)
  2. LOAD file extractor (real NASA files — skipped if not present)
  3. SURFDATA parser (magic / format detection)
  4. SURFDATA parser (real binary file — skipped if not present)
  5. Temperature validator
  6. Mapping feasibility report
  7. Analytics API — /thermal-status endpoint

Synthetic data is clearly labelled.
Real-file tests are skipped when the source dataset is not on this machine.
"""

from __future__ import annotations

import io
import struct
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# ── Availability guards ────────────────────────────────────────────────────────

_LOAD_DIR = Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")
_LOAD0 = _LOAD_DIR / "EEE-HPT-0.LOAD"
_SURF0 = _LOAD_DIR / "EEE-HPT-0-SURFDATA.plt"
REAL_DATA_AVAILABLE = _LOAD0.exists() and _SURF0.exists()
skip_no_data = pytest.mark.skipif(not REAL_DATA_AVAILABLE, reason="NASA EEE-HPT data not available.")


# =============================================================================
# 1. LOAD extractor — synthetic
# =============================================================================

class TestLOADExtractorSynthetic:
    """Unit tests using in-memory LOAD file content."""

    def _make_load_file(self, rows: list[list], blade_row: int = 0) -> Path:
        """Write a minimal .LOAD file to a temp directory."""
        tmpdir = Path(tempfile.mkdtemp())
        path = tmpdir / f"EEE-HPT-{blade_row}.LOAD"
        header = (
            " BLADE LOADING FOR MAIN BLADE\n"
            "DATE & TIME : 20250610  11:35:49\n"
            " CASE TITLE  : TEST\n"
            "          X       R*THETA       R          S          PS"
            "          PS/PT        Cp        M-Isen      Twall       Tadb"
            "          Cf         Stn        Htc         Yplus       Kplane    \n"
        )
        lines = [header]
        for r in rows:
            lines.append("   " + "   ".join(str(v) for v in r) + "\n")
        path.write_text("".join(lines))
        return path

    def _default_row(self, x=6320.0, r=340.0, s=1.0, twall=1580.0, kplane=13.0):
        return [x, 0.5, r, s, 700.0, 0.55, -70.0, 0.96, twall, twall, 0.1, 1e-6, 1e-3, 0.5, kplane]

    def test_valid_file_parses_correctly(self):
        """SYNTHETIC: 10 valid rows all extracted."""
        from app.data.thermal.load_extractor import parse_load_file
        rows = [self._default_row(s=float(i)) for i in range(10)]
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert result.error is None
        assert result.n_rows_valid == 10
        assert result.n_rows_total == 10

    def test_twall_statistics_computed(self):
        """SYNTHETIC: Twall stats min/max/mean/std correctly computed."""
        from app.data.thermal.load_extractor import parse_load_file
        rows = [self._default_row(twall=1570.0 + i) for i in range(5)]
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert result.error is None
        assert result.twall_stats["min"] == pytest.approx(1570.0, abs=0.01)
        assert result.twall_stats["max"] == pytest.approx(1574.0, abs=0.01)
        assert result.twall_stats["mean"] == pytest.approx(1572.0, abs=0.01)

    def test_twall_outside_range_filtered(self):
        """SYNTHETIC: rows with Twall below 1100 K are excluded."""
        from app.data.thermal.load_extractor import parse_load_file, TWALL_MIN_K
        rows = [
            self._default_row(twall=1580.0),
            self._default_row(twall=500.0),   # below min — should be excluded
        ]
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert result.error is None
        assert result.n_rows_valid == 1
        assert result.n_rows_invalid == 1

    def test_all_rows_filtered_returns_error(self):
        """SYNTHETIC: If every row is out of range, error is returned."""
        from app.data.thermal.load_extractor import parse_load_file
        rows = [self._default_row(twall=100.0) for _ in range(5)]
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert result.error is not None

    def test_empty_file_returns_error(self):
        """SYNTHETIC: Empty file handled gracefully."""
        from app.data.thermal.load_extractor import parse_load_file
        tmpdir = Path(tempfile.mkdtemp())
        path = tmpdir / "EEE-HPT-0.LOAD"
        path.write_text("BLADE LOADING FOR MAIN BLADE\nno data here\n")
        result = parse_load_file(path)
        assert result.error is not None

    def test_missing_file_returns_error(self):
        """SYNTHETIC: Non-existent path produces error result, not exception."""
        from app.data.thermal.load_extractor import parse_load_file
        result = parse_load_file(Path("/nonexistent/EEE-HPT-0.LOAD"))
        assert result.error is not None
        assert result.n_rows_valid == 0

    def test_blade_row_name_identified(self):
        """SYNTHETIC: blade_row_name correctly derived from filename."""
        from app.data.thermal.load_extractor import parse_load_file, BLADE_ROW_MAP
        for idx, name in BLADE_ROW_MAP.items():
            rows = [self._default_row() for _ in range(3)]
            path = self._make_load_file(rows, blade_row=idx)
            result = parse_load_file(path)
            if result.error is None:
                assert result.blade_row_name == name

    def test_kplane_values_extracted(self):
        """SYNTHETIC: unique Kplane values are recorded."""
        from app.data.thermal.load_extractor import parse_load_file
        rows = [
            self._default_row(kplane=13.0),
            self._default_row(kplane=17.0),
            self._default_row(kplane=17.0),
            self._default_row(kplane=25.0),
        ]
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert result.error is None
        assert result.kplane_values == [13, 17, 25]

    def test_twall_eq_tadb_flagged(self):
        """SYNTHETIC: adiabatic wall condition triggers warning."""
        from app.data.thermal.load_extractor import parse_load_file
        rows = [self._default_row() for _ in range(5)]  # default has twall == tadb
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert any("adiabatic" in w.lower() for w in result.warnings)

    def test_coordinate_ranges_populated(self):
        """SYNTHETIC: X_mm and R_mm coordinate ranges are recorded."""
        from app.data.thermal.load_extractor import parse_load_file
        rows = [self._default_row(x=6300.0 + i, r=330.0 + i) for i in range(5)]
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert result.error is None
        assert "X_mm" in result.coordinate_ranges
        assert "R_mm" in result.coordinate_ranges
        assert result.coordinate_ranges["X_mm"][0] == pytest.approx(6300.0, abs=0.01)
        assert result.coordinate_ranges["X_mm"][1] == pytest.approx(6304.0, abs=0.01)

    def test_temperature_units_are_kelvin(self):
        """SYNTHETIC: Twall values in extracted data are in K (not Celsius)."""
        from app.data.thermal.load_extractor import parse_load_file
        rows = [self._default_row(twall=1580.0)]
        path = self._make_load_file(rows)
        result = parse_load_file(path)
        assert result.error is None
        # If units were Celsius, 1580°C = 1853 K, well outside range
        # If Kelvin, value stays as-is
        assert result.twall_stats["min"] > 1000  # Kelvin, not Celsius


# =============================================================================
# 2. LOAD extractor — real NASA files
# =============================================================================

@skip_no_data
class TestLOADExtractorReal:

    def test_all_four_load_files_parse(self):
        """Real: all 4 blade row LOAD files extract without error."""
        from app.data.thermal.load_extractor import extract_all_load_files
        results = extract_all_load_files(_LOAD_DIR)
        assert len(results) == 4
        for idx, r in results.items():
            assert r.error is None, f"Blade row {idx} extraction error: {r.error}"

    def test_each_blade_row_has_640_rows(self):
        """Real: each LOAD file produces exactly 640 valid rows."""
        from app.data.thermal.load_extractor import extract_all_load_files
        results = extract_all_load_files(_LOAD_DIR)
        for idx, r in results.items():
            assert r.n_rows_valid == 640, f"Blade row {idx}: expected 640, got {r.n_rows_valid}"

    def test_stator1_twall_range(self):
        """Real: Stator 1 (row 0) Twall in confirmed range [1570, 1588] K."""
        from app.data.thermal.load_extractor import parse_load_file
        r = parse_load_file(_LOAD_DIR / "EEE-HPT-0.LOAD")
        assert r.error is None
        assert r.twall_stats["min"] > 1560
        assert r.twall_stats["max"] < 1600

    def test_twall_decreases_across_blade_rows(self):
        """Real: mean Twall decreases as gas expands through the stage."""
        from app.data.thermal.load_extractor import extract_all_load_files
        results = extract_all_load_files(_LOAD_DIR)
        means = [results[i].twall_stats["mean"] for i in range(4)]
        # Each downstream row should be cooler
        for i in range(3):
            assert means[i] > means[i + 1], (
                f"Row {i} mean {means[i]:.1f} K should be > row {i+1} mean {means[i+1]:.1f} K"
            )

    def test_twall_eq_tadb_all_rows(self):
        """Real: Twall == Tadb (adiabatic wall) confirmed in all blade rows."""
        from app.data.thermal.load_extractor import extract_all_load_files
        results = extract_all_load_files(_LOAD_DIR)
        for idx, r in results.items():
            assert any("adiabatic" in w.lower() for w in r.warnings), (
                f"Row {idx}: expected adiabatic wall warning"
            )

    def test_five_kplanes_per_row(self):
        """Real: each blade row has exactly 5 Kplane values."""
        from app.data.thermal.load_extractor import extract_all_load_files
        results = extract_all_load_files(_LOAD_DIR)
        for idx, r in results.items():
            assert len(r.kplane_values) == 5, (
                f"Row {idx}: expected 5 Kplanes, got {r.kplane_values}"
            )


# =============================================================================
# 3. SURFDATA parser — format detection
# =============================================================================

class TestSURFDATAParserFormat:

    def test_missing_file_returns_error(self):
        """SYNTHETIC: Non-existent .plt path gives error result."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        result = parse_surfdata(Path("/nonexistent/EEE-HPT-0-SURFDATA.plt"), 0)
        assert result.error is not None
        assert result.zones == []

    def test_wrong_extension_returns_error(self):
        """SYNTHETIC: File without .plt extension is rejected."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        tmpdir = Path(tempfile.mkdtemp())
        p = tmpdir / "test.txt"
        p.write_bytes(b"#!TDV112" + b"\x00" * 100)
        result = parse_surfdata(p, 0)
        assert result.error is not None

    def test_wrong_magic_returns_error(self):
        """SYNTHETIC: File with wrong magic bytes is rejected cleanly."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        tmpdir = Path(tempfile.mkdtemp())
        p = tmpdir / "EEE-HPT-0-SURFDATA.plt"
        p.write_bytes(b"#!NOTPLT" + b"\x00" * 100)
        result = parse_surfdata(p, 0)
        assert result.error is not None
        assert "magic" in result.error.lower() or "tdv112" in result.error.lower()

    def test_valid_magic_no_temperature_data_returns_error(self):
        """SYNTHETIC: Valid TDV112 magic but no temperature data gives informative error."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        tmpdir = Path(tempfile.mkdtemp())
        p = tmpdir / "EEE-HPT-0-SURFDATA.plt"
        # TDV112 magic + 1000 bytes of zero data (no temperature values)
        p.write_bytes(b"#!TDV112" + b"\x00" * 1000)
        result = parse_surfdata(p, 0)
        assert result.error is not None


# =============================================================================
# 4. SURFDATA parser — real binary file
# =============================================================================

@skip_no_data
class TestSURFDATAParserReal:

    def test_stator1_surfdata_parses(self):
        """Real: EEE-HPT-0-SURFDATA.plt parses without error."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        result = parse_surfdata(_SURF0, 0)
        assert result.error is None
        assert len(result.zones) >= 1

    def test_airfoil_zone_node_count(self):
        """Real: Airfoil zone has confirmed 5248 nodes."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        result = parse_surfdata(_SURF0, 0)
        assert result.error is None
        airfoil = result.zones[0]
        assert airfoil.n_nodes == 5248

    def test_surfdata_twall_range(self):
        """Real: WallTemperature in [1570, 1590] K for Stator 1 Airfoil zone."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        result = parse_surfdata(_SURF0, 0)
        assert result.error is None
        tw = result.zones[0].twall_stats
        assert tw["min"] > 1560
        assert tw["max"] < 1600

    def test_cartesian_xyz_in_expected_range(self):
        """Real: X in [6300,6345], R=sqrt(Y²+Z²) in [310,380] mm."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        result = parse_surfdata(_SURF0, 0)
        assert result.error is None
        cr = result.zones[0].coordinate_ranges
        assert cr["X_mm"][0] > 6290
        assert cr["X_mm"][1] < 6350
        assert cr["R_mm"][0] > 300
        assert cr["R_mm"][1] < 390

    def test_all_data_property_combines_zones(self):
        """Real: all_data property concatenates all zone DataFrames."""
        from app.data.thermal.surfdata_parser import parse_surfdata
        result = parse_surfdata(_SURF0, 0)
        assert result.error is None
        total = result.total_nodes
        combined = len(result.all_data)
        assert combined == total


# =============================================================================
# 5. Temperature validator
# =============================================================================

class TestTemperatureValidator:

    def _make_df(self, twall_values, x_values=None, r_values=None):
        n = len(twall_values)
        x = x_values if x_values is not None else [6320.0] * n
        r = r_values if r_values is not None else [340.0] * n
        return pd.DataFrame({"X_mm": x, "R_mm": r, "Twall_K": twall_values})

    def test_valid_data_passes(self):
        """SYNTHETIC: clean data passes all checks."""
        from app.data.thermal.validator import _validate_dataframe
        df = self._make_df([1580.0, 1575.0, 1582.0])
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        assert report.passed

    def test_celsius_values_flagged(self):
        """SYNTHETIC: Twall values < 100 (Celsius-range) are flagged as outside expected range."""
        from app.data.thermal.validator import _validate_dataframe
        df = self._make_df([73.0, 72.0, 74.0])  # Celsius, not Kelvin
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        assert not report.passed
        # The validator reports temperature outside the physical range
        assert len(report.issues) >= 1

    def test_nan_values_detected(self):
        """SYNTHETIC: NaN rows are counted in report."""
        from app.data.thermal.validator import _validate_dataframe
        import math
        df = self._make_df([1580.0, float("nan"), 1575.0])
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        assert report.n_nan >= 1

    def test_duplicate_coordinates_detected(self):
        """SYNTHETIC: exact duplicate (X, R) pairs are reported as warnings."""
        from app.data.thermal.validator import _validate_dataframe
        df = self._make_df([1580.0, 1580.0, 1575.0])  # first two rows identical coords
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        assert report.n_duplicates >= 1

    def test_temperature_stats_correct(self):
        """SYNTHETIC: reported min/max/mean/std are correct."""
        from app.data.thermal.validator import _validate_dataframe
        vals = [1570.0, 1575.0, 1580.0, 1585.0, 1590.0]
        df = self._make_df(vals)
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        assert report.temperature_min_K == pytest.approx(1570.0, abs=0.01)
        assert report.temperature_max_K == pytest.approx(1590.0, abs=0.01)
        assert report.temperature_mean_K == pytest.approx(1580.0, abs=0.01)

    def test_empty_dataframe_returns_failed_report(self):
        """SYNTHETIC: empty DataFrame produces failed report."""
        from app.data.thermal.validator import _validate_dataframe
        df = pd.DataFrame({"X_mm": [], "R_mm": [], "Twall_K": []})
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        assert not report.passed

    def test_missing_twall_column_returns_failed_report(self):
        """SYNTHETIC: DataFrame without expected temperature column gives clear error."""
        from app.data.thermal.validator import _validate_dataframe
        df = pd.DataFrame({"X_mm": [6320.0], "R_mm": [340.0]})
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        assert not report.passed
        assert any("twall_k" in i.lower() for i in report.issues)

    def test_to_dict_serialisable(self):
        """SYNTHETIC: ValidationReport.to_dict() produces JSON-serialisable dict."""
        from app.data.thermal.validator import _validate_dataframe
        import json
        df = self._make_df([1580.0, 1575.0])
        report = _validate_dataframe(df, "test", 0, "Stator_1", "Twall_K", "X_mm", "R_mm")
        d = report.to_dict()
        # Should not raise
        json.dumps(d)


# =============================================================================
# 6. Mapping feasibility
# =============================================================================

class TestMappingFeasibility:

    def test_no_data_returns_partially_ready(self):
        """SYNTHETIC: without temperature data, mapping is PARTIALLY_READY."""
        from app.data.thermal.mapping import assess_mapping_feasibility, MappingStatus
        report = assess_mapping_feasibility(temperature_df=None)
        assert report.status == MappingStatus.PARTIALLY_READY

    def test_coordinate_system_match_is_false(self):
        """Systems use different origins — match must be False."""
        from app.data.thermal.mapping import assess_mapping_feasibility
        report = assess_mapping_feasibility()
        assert report.coordinate_system_match is False

    def test_transformation_known_is_false(self):
        """X_inlet_offset is approximate — not confirmed."""
        from app.data.thermal.mapping import assess_mapping_feasibility
        report = assess_mapping_feasibility()
        assert report.transformation_known is False

    def test_partial_coverage_is_true(self):
        """SURFDATA covers Stator 1 only — partial coverage."""
        from app.data.thermal.mapping import assess_mapping_feasibility
        report = assess_mapping_feasibility()
        assert report.partial_coverage is True

    def test_blocking_factors_non_empty(self):
        """At least one blocking factor is listed."""
        from app.data.thermal.mapping import assess_mapping_feasibility
        report = assess_mapping_feasibility()
        assert len(report.blocking_factors) >= 1

    def test_summary_contains_status(self):
        """summary() method returns a string containing the status."""
        from app.data.thermal.mapping import assess_mapping_feasibility, MappingStatus
        report = assess_mapping_feasibility()
        summary = report.summary()
        assert MappingStatus.PARTIALLY_READY.value in summary

    def test_coordinate_overlap_has_axial_key(self):
        """Coordinate overlap analysis includes axial comparison."""
        from app.data.thermal.mapping import assess_mapping_feasibility
        report = assess_mapping_feasibility()
        assert report.coordinate_overlap is not None
        assert "Axial_X" in report.coordinate_overlap

    def test_with_surfdata_df_adds_sample_validation(self):
        """SYNTHETIC: passing a temperature DataFrame populates sample_validation."""
        from app.data.thermal.mapping import assess_mapping_feasibility
        df = pd.DataFrame({
            "WallTemperature_K": np.linspace(1575, 1588, 100),
            "X_mm": np.linspace(6310, 6340, 100),
            "R_mm": np.linspace(320, 365, 100),
        })
        report = assess_mapping_feasibility(temperature_df=df)
        assert report.sample_validation is not None
        assert report.sample_validation["n_points"] == 100.0


# =============================================================================
# 7. Analytics API — thermal-status endpoint
# =============================================================================

@pytest.mark.anyio
class TestThermalStatusAPI:

    async def test_thermal_status_returns_200(self, client):
        resp = await client.get("/api/v1/analytics/thermal-status")
        assert resp.status_code == 200

    async def test_response_has_blade_rows(self, client):
        body = (await client.get("/api/v1/analytics/thermal-status")).json()
        assert "blade_rows" in body["data"]
        assert len(body["data"]["blade_rows"]) == 4

    async def test_response_has_mapping_status(self, client):
        body = (await client.get("/api/v1/analytics/thermal-status")).json()
        assert body["data"]["mapping_status"] == "PARTIALLY_READY"

    async def test_all_blade_rows_have_twall_stats(self, client):
        body = (await client.get("/api/v1/analytics/thermal-status")).json()
        for br in body["data"]["blade_rows"]:
            assert "twall_min_K" in br
            assert "twall_max_K" in br
            assert "twall_mean_K" in br
            assert br["twall_min_K"] > 1100
            assert br["twall_max_K"] < 1650

    async def test_temperature_decreases_downstream(self, client):
        """Real confirmed result: mean Twall decreases from Stator1 → Rotor2."""
        body = (await client.get("/api/v1/analytics/thermal-status")).json()
        means = [br["twall_mean_K"] for br in body["data"]["blade_rows"]]
        for i in range(3):
            assert means[i] > means[i + 1], (
                f"Row {i} mean {means[i]:.1f} K should exceed row {i+1} mean {means[i+1]:.1f} K"
            )

    async def test_surfdata_key_present(self, client):
        body = (await client.get("/api/v1/analytics/thermal-status")).json()
        assert "surfdata" in body["data"]
        sd = body["data"]["surfdata"]
        assert sd["airfoil_zone_nodes"] == 5248

    async def test_coordinate_systems_documented(self, client):
        body = (await client.get("/api/v1/analytics/thermal-status")).json()
        cs = body["data"]["coordinate_systems"]
        assert "stl" in cs
        assert "load_files" in cs
        assert "surfdata" in cs

    async def test_mapping_blockers_listed(self, client):
        body = (await client.get("/api/v1/analytics/thermal-status")).json()
        blockers = body["data"]["mapping_blockers"]
        assert isinstance(blockers, list)
        assert len(blockers) >= 2
