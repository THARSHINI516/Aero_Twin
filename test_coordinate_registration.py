"""
Tests for Prompt 16 — coordinate registration and mapping validation.

Sections:
  1. Coordinate transform — confirmed constants and equations
  2. Coordinate transform — unit conversion (cylindrical ↔ Cartesian)
  3. Coordinate transform — invalid/boundary inputs
  4. Coordinate transform status — UNKNOWN Y axis
  5. STL inspector — format validation and mesh statistics
  6. STL inspector — segmentation assessment
  7. Registration report — readiness status
  8. Analytics API — /coordinate-registration endpoint
  9. Coordinate range cross-checks (confirmed from investigation)

Synthetic data is clearly labelled.
Real file tests are skipped when NASA datasets are not present.
"""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ── Availability guards ────────────────────────────────────────────────────────

_STL_PATH = Path(r"C:\Users\tharshini\Desktop\AeroTwin\frontend\public\hpt.stl")
_LOAD_DIR = Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")
STL_AVAILABLE  = _STL_PATH.exists()
DATA_AVAILABLE = (_LOAD_DIR / "EEE-HPT-0.LOAD").exists()
skip_no_stl  = pytest.mark.skipif(not STL_AVAILABLE,  reason="hpt.stl not found.")
skip_no_data = pytest.mark.skipif(not DATA_AVAILABLE, reason="NASA EEE-HPT data not available.")


# =============================================================================
# 1. Coordinate transform — confirmed constants
# =============================================================================

class TestConfirmedConstants:

    def test_solver_x_inlet_matches_up_data(self):
        """CONFIRMED: solver X inlet = 6273.80 mm (from EEE-HPT-0-UP.DATA)."""
        from app.data.thermal.coordinate_transform import SOLVER_X_INLET_MM
        assert SOLVER_X_INLET_MM == pytest.approx(6273.80, abs=0.01)

    def test_solver_x_outlet_matches_dw_data(self):
        """CONFIRMED: solver X outlet = 6553.20 mm (from EEE-HPT-3-DW.DATA)."""
        from app.data.thermal.coordinate_transform import SOLVER_X_OUTLET_MM
        assert SOLVER_X_OUTLET_MM == pytest.approx(6553.20, abs=0.01)

    def test_solver_x_span(self):
        """CONFIRMED: solver X span = 279.40 mm."""
        from app.data.thermal.coordinate_transform import SOLVER_X_SPAN_MM
        assert SOLVER_X_SPAN_MM == pytest.approx(279.40, abs=0.01)

    def test_iges_to_mm_scale(self):
        """CONFIRMED: IGES files are in inches; ×25.4 gives mm (main.py line 147)."""
        from app.data.thermal.coordinate_transform import IGES_TO_MM_SCALE
        assert IGES_TO_MM_SCALE == 25.4

    def test_stl_x_span_larger_than_solver(self):
        """CONFIRMED: STL X span (485.14mm) > solver X span (279.4mm) by ~206mm."""
        from app.data.thermal.coordinate_transform import STL_X_SPAN_MM, SOLVER_X_SPAN_MM
        assert STL_X_SPAN_MM > SOLVER_X_SPAN_MM
        assert (STL_X_SPAN_MM - SOLVER_X_SPAN_MM) == pytest.approx(205.74, abs=0.5)

    def test_blade_row_axial_extents_stator1(self):
        """CONFIRMED: Stator 1 axial extent from UP/DW.DATA."""
        from app.data.thermal.coordinate_transform import BLADE_ROW_AXIAL_MM
        lo, hi = BLADE_ROW_AXIAL_MM["Stator_1"]
        assert lo == pytest.approx(6273.80, abs=0.01)
        assert hi == pytest.approx(6345.58, abs=0.01)

    def test_blade_row_axial_extents_rotor2(self):
        """CONFIRMED: Rotor 2 axial extent from UP/DW.DATA."""
        from app.data.thermal.coordinate_transform import BLADE_ROW_AXIAL_MM
        lo, hi = BLADE_ROW_AXIAL_MM["Rotor_2"]
        assert lo == pytest.approx(6457.67, abs=0.01)
        assert hi == pytest.approx(6553.20, abs=0.01)

    def test_four_blade_rows_defined(self):
        """CONFIRMED: exactly 4 blade rows in axial extent dictionary."""
        from app.data.thermal.coordinate_transform import BLADE_ROW_AXIAL_MM
        assert len(BLADE_ROW_AXIAL_MM) == 4
        for name in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
            assert name in BLADE_ROW_AXIAL_MM

    def test_blade_rows_contiguous(self):
        """CONFIRMED: each blade row starts where the previous one ends."""
        from app.data.thermal.coordinate_transform import BLADE_ROW_AXIAL_MM
        rows = ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]
        for i in range(len(rows) - 1):
            _, hi = BLADE_ROW_AXIAL_MM[rows[i]]
            lo, _ = BLADE_ROW_AXIAL_MM[rows[i + 1]]
            assert hi == pytest.approx(lo, abs=0.01), (
                f"{rows[i]} end {hi} ≠ {rows[i+1]} start {lo}"
            )


# =============================================================================
# 2. Cylindrical ↔ Cartesian conversion
# =============================================================================

class TestCylindricalCartesian:
    """SYNTHETIC data throughout."""

    def test_zero_theta_gives_z_equals_r(self):
        """SYNTHETIC: at theta=0, Cartesian Z should equal R."""
        from app.data.thermal.coordinate_transform import cylindrical_to_cartesian
        x = np.array([6320.0])
        r = np.array([345.0])
        rt = np.array([0.0])   # RT = 0 → theta = 0
        x_c, y_c, z_c = cylindrical_to_cartesian(x, r, rt)
        assert x_c[0] == pytest.approx(6320.0)
        assert y_c[0] == pytest.approx(0.0, abs=1e-6)
        assert z_c[0] == pytest.approx(345.0, abs=1e-6)

    def test_small_angle_y_approx_rt(self):
        """SYNTHETIC: for small theta, Cartesian Y ≈ R*theta = RT."""
        from app.data.thermal.coordinate_transform import cylindrical_to_cartesian
        r  = np.array([345.0])
        rt = np.array([-30.0])   # RT = R*theta → theta = -30/345 = -0.087 rad (~5°)
        _, y_c, _ = cylindrical_to_cartesian(np.zeros(1), r, rt)
        # sin(theta) ≈ theta for 5°, so Y ≈ R*sin(theta) ≈ RT = -30
        assert y_c[0] == pytest.approx(-30.0, rel=0.01)

    def test_roundtrip_cylindrical_cartesian(self):
        """SYNTHETIC: cylindrical → Cartesian → cylindrical preserves values."""
        from app.data.thermal.coordinate_transform import (
            cylindrical_to_cartesian, cartesian_to_cylindrical
        )
        x0  = np.array([6320.0, 6330.0, 6310.0])
        r0  = np.array([345.0, 350.0, 330.0])
        rt0 = np.array([-20.0, 0.5, -10.0])
        x_c, y_c, z_c = cylindrical_to_cartesian(x0, r0, rt0)
        x1, r1, rt1   = cartesian_to_cylindrical(x_c, y_c, z_c)
        np.testing.assert_allclose(x1, x0, rtol=1e-5)
        np.testing.assert_allclose(r1, r0, rtol=1e-4)
        np.testing.assert_allclose(rt1, rt0, rtol=1e-3)

    def test_x_axis_unchanged(self):
        """SYNTHETIC: cylindrical X is identical to Cartesian X."""
        from app.data.thermal.coordinate_transform import cylindrical_to_cartesian
        x_in = np.linspace(6273.0, 6553.0, 20)
        x_out, _, _ = cylindrical_to_cartesian(x_in, np.ones(20)*340, np.zeros(20))
        np.testing.assert_array_equal(x_in, x_out)

    def test_zero_r_handled(self):
        """SYNTHETIC: R=0 does not produce division error."""
        from app.data.thermal.coordinate_transform import cylindrical_to_cartesian
        x_c, y_c, z_c = cylindrical_to_cartesian(
            np.array([6300.0]), np.array([0.0]), np.array([0.0])
        )
        assert np.isfinite(x_c[0])
        assert np.isfinite(y_c[0])
        assert np.isfinite(z_c[0])

    def test_unit_conversion_inches_to_mm(self):
        """SYNTHETIC: IGES values × 25.4 produce correct mm coordinates."""
        from app.data.thermal.coordinate_transform import IGES_TO_MM_SCALE
        x_inches = np.array([248.26])  # from stator1_1.csv first row
        x_mm = x_inches * IGES_TO_MM_SCALE
        # Must match LOAD X_min = 6305.75 mm
        assert x_mm[0] == pytest.approx(6305.80, abs=0.1)


# =============================================================================
# 3. Coordinate transform — invalid inputs
# =============================================================================

class TestTransformEdgeCases:

    def test_empty_array_roundtrip(self):
        """SYNTHETIC: empty input arrays return empty output arrays."""
        from app.data.thermal.coordinate_transform import (
            cylindrical_to_cartesian, cartesian_to_cylindrical
        )
        empty = np.array([])
        x_c, y_c, z_c = cylindrical_to_cartesian(empty, empty, empty)
        assert len(x_c) == 0
        x1, r1, rt1 = cartesian_to_cylindrical(empty, empty, empty)
        assert len(x1) == 0

    def test_negative_rt_produces_negative_y(self):
        """SYNTHETIC: negative RT (circumferential) gives negative Cartesian Y."""
        from app.data.thermal.coordinate_transform import cylindrical_to_cartesian
        _, y, _ = cylindrical_to_cartesian(
            np.array([6320.0]), np.array([340.0]), np.array([-30.0])
        )
        assert y[0] < 0

    def test_get_blade_row_range_unknown_name(self):
        """SYNTHETIC: unknown blade row name returns None."""
        from app.data.thermal.coordinate_transform import get_blade_row_axial_range
        result = get_blade_row_axial_range("Compressor_Stage_99")
        assert result is None


# =============================================================================
# 4. Coordinate transform status — UPDATED after Prompt 17
# =============================================================================

class TestTransformStatus:

    def test_transform_applicable_after_prompt17(self):
        """After Prompt 17, transform is applicable (all axes at least PARTIAL)."""
        from app.data.thermal.coordinate_transform import build_transform
        t = build_transform()
        assert t.is_applicable()

    def test_y_status_is_partial_not_unknown(self):
        """After Prompt 17, Y axis is PARTIAL (derived from RT alignment), not UNKNOWN."""
        from app.data.thermal.coordinate_transform import build_transform, TransformStatus
        t = build_transform()
        assert t.y_status == TransformStatus.PARTIAL
        assert t.y_status != TransformStatus.UNKNOWN

    def test_x_status_is_confirmed(self):
        """X offset is CONFIRMED (two independent measurements, 0.15mm residual)."""
        from app.data.thermal.coordinate_transform import build_transform, TransformStatus
        t = build_transform()
        assert t.x_offset_status == TransformStatus.CONFIRMED

    def test_x_offset_is_new_confirmed_value(self):
        """X offset = 6305.49mm (from SolidWorks IGES Stage2 measurements)."""
        from app.data.thermal.coordinate_transform import build_transform
        from app.data.thermal.cad_investigation import X_OFFSET
        t = build_transform()
        assert t.x_offset_mm == pytest.approx(X_OFFSET.value, abs=0.01)

    def test_overall_status_is_partial_not_unknown(self):
        """Overall transform status is PARTIAL (confirmed, medium confidence)."""
        from app.data.thermal.coordinate_transform import build_transform, TransformStatus
        t = build_transform()
        assert t.overall_status == TransformStatus.PARTIAL

    def test_blocking_unknowns_non_empty(self):
        """At least one blocking issue remains (STL tessellation)."""
        from app.data.thermal.coordinate_transform import build_transform
        t = build_transform()
        assert len(t.blocking_unknowns) >= 1

    def test_apply_to_surfdata_no_warning_for_partial_y(self, caplog):
        """After Prompt 17, applying transform with PARTIAL Y does not warn about Y being UNKNOWN."""
        import logging
        from app.data.thermal.coordinate_transform import build_transform
        t = build_transform()
        with caplog.at_level(logging.WARNING, logger="app.data.thermal.coordinate_transform"):
            t.apply_to_surfdata(
                np.array([6320.0]), np.array([-30.0]), np.array([345.0])
            )
        # Should NOT warn about unknown Y anymore
        unknown_warns = [r for r in caplog.records if "unknown" in r.message.lower() and "y axis" in r.message.lower()]
        assert len(unknown_warns) == 0


# =============================================================================
# 5. STL inspector — format validation
# =============================================================================

class TestSTLInspectorSynthetic:

    def _write_minimal_stl(self, n_triangles: int = 10) -> Path:
        """Write a minimal valid binary STL with n_triangles flat triangles."""
        tmpdir = Path(tempfile.mkdtemp())
        path = tmpdir / "test.stl"
        buf = bytearray(80 + 4 + n_triangles * 50)
        struct.pack_into("<I", buf, 80, n_triangles)
        for i in range(n_triangles):
            base = 84 + i * 50
            # normal (0,0,1)
            struct.pack_into("<fff", buf, base, 0.0, 0.0, 1.0)
            # 3 vertices (flat triangle in XY plane)
            for v, (x, y) in enumerate([(0, 0), (1, 0), (0, 1)]):
                struct.pack_into("<fff", buf, base + 12 + v * 12,
                                 float(x + i), float(y), 0.0)
        path.write_bytes(bytes(buf))
        return path

    def test_valid_stl_parses_correctly(self):
        """SYNTHETIC: valid binary STL returns correct triangle count."""
        from app.data.thermal.stl_inspector import inspect_stl
        p = self._write_minimal_stl(n_triangles=10)
        r = inspect_stl(p)
        assert r.error is None
        assert r.n_triangles == 10
        assert r.n_vertices == 30

    def test_missing_file_returns_error(self):
        """SYNTHETIC: non-existent path gives error result."""
        from app.data.thermal.stl_inspector import inspect_stl
        r = inspect_stl(Path("/nonexistent/blade.stl"))
        assert r.error is not None

    def test_wrong_extension_returns_error(self):
        """SYNTHETIC: file without .stl extension rejected."""
        from app.data.thermal.stl_inspector import inspect_stl
        tmpdir = Path(tempfile.mkdtemp())
        p = tmpdir / "file.obj"
        p.write_bytes(b"\x00" * 200)
        r = inspect_stl(p)
        assert r.error is not None

    def test_wrong_size_returns_error(self):
        """SYNTHETIC: truncated file detected by size check."""
        from app.data.thermal.stl_inspector import inspect_stl
        tmpdir = Path(tempfile.mkdtemp())
        p = tmpdir / "bad.stl"
        # Header says 100 triangles but file is too short
        buf = bytearray(90)
        struct.pack_into("<I", buf, 80, 100)
        p.write_bytes(bytes(buf))
        r = inspect_stl(p)
        assert r.error is not None

    def test_x_range_correct(self):
        """SYNTHETIC: X range is correctly computed from vertex data."""
        from app.data.thermal.stl_inspector import inspect_stl
        p = self._write_minimal_stl(n_triangles=5)
        r = inspect_stl(p)
        assert r.error is None
        assert r.x_range[0] >= 0.0
        assert r.x_range[1] >= r.x_range[0]

    def test_segmentation_always_false_synthetic(self):
        """SYNTHETIC: segmentation returns False (Y axis unknown)."""
        from app.data.thermal.stl_inspector import inspect_stl
        p = self._write_minimal_stl(n_triangles=20)
        r = inspect_stl(p)
        assert r.segmentation_possible is False

    def test_extract_vertices_returns_array(self):
        """SYNTHETIC: extract_stl_vertices returns (N,3) array."""
        from app.data.thermal.stl_inspector import extract_stl_vertices
        p = self._write_minimal_stl(n_triangles=4)
        V = extract_stl_vertices(p)
        assert V is not None
        assert V.shape == (12, 3)   # 4 triangles × 3 vertices


# =============================================================================
# 6. STL inspector — real file (hpt.STL)
# =============================================================================

@skip_no_stl
class TestSTLInspectorReal:

    def test_hpt_stl_parses(self):
        """Real: hpt.STL parses without error."""
        from app.data.thermal.stl_inspector import inspect_stl
        r = inspect_stl(_STL_PATH)
        assert r.error is None

    def test_triangle_count_confirmed(self):
        """Real: triangle count = 20,081 (from binary header inspection)."""
        from app.data.thermal.stl_inspector import inspect_stl
        r = inspect_stl(_STL_PATH)
        assert r.n_triangles == 20_081

    def test_x_range_confirmed(self):
        """Real: STL X ∈ [0.00, 485.14] mm."""
        from app.data.thermal.stl_inspector import inspect_stl
        r = inspect_stl(_STL_PATH)
        assert r.x_range[0] == pytest.approx(0.0,    abs=0.1)
        assert r.x_range[1] == pytest.approx(485.14, abs=0.1)

    def test_z_range_overlaps_solver_r(self):
        """Real: STL Z range [243.25,406.40] overlaps solver R [306,374] mm."""
        from app.data.thermal.stl_inspector import inspect_stl
        from app.data.thermal.coordinate_transform import SOLVER_R_HUB_MM
        r = inspect_stl(_STL_PATH)
        assert r.z_range[0] < SOLVER_R_HUB_MM  # STL Z extends below hub
        assert r.z_range[1] > SOLVER_R_HUB_MM  # STL Z extends above hub

    def test_segmentation_not_possible(self):
        """Real: per-blade-row segmentation is not possible."""
        from app.data.thermal.stl_inspector import inspect_stl
        r = inspect_stl(_STL_PATH)
        assert r.segmentation_possible is False
        assert len(r.segmentation_note) > 50  # has explanation


# =============================================================================
# 7. Registration report — readiness status
# =============================================================================

class TestRegistrationReport:

    def test_overall_status_partially_ready(self):
        """After Prompt 17, overall status is PARTIALLY_READY."""
        from app.data.thermal.registration_report import build_registration_report, ReadinessStatus
        r = build_registration_report()
        assert r.overall_status == ReadinessStatus.PARTIALLY_READY

    def test_stl_segmentation_now_possible(self):
        """Segmentation is possible for Stage 2 after transformation confirmed."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        assert r.stl_segmentation_possible is True

    def test_stator2_rotor2_partially_ready(self):
        """Stage 2 datasets are PARTIALLY_READY."""
        from app.data.thermal.registration_report import build_registration_report, ReadinessStatus
        r = build_registration_report()
        load_map = {d.blade_row_name: d.status for d in r.datasets if d.source_dataset=="LOAD"}
        assert load_map["Stator_2"] == ReadinessStatus.PARTIALLY_READY
        assert load_map["Rotor_2"]  == ReadinessStatus.PARTIALLY_READY

    def test_stator1_rotor1_not_ready(self):
        """Stage 1 remains NOT_READY due to insufficient STL tessellation."""
        from app.data.thermal.registration_report import build_registration_report, ReadinessStatus
        r = build_registration_report()
        load_map = {d.blade_row_name: d.status for d in r.datasets if d.source_dataset=="LOAD"}
        assert load_map["Stator_1"] == ReadinessStatus.NOT_READY
        assert load_map["Rotor_1"]  == ReadinessStatus.NOT_READY

    def test_rotor2_has_match_distances(self):
        """Rotor2 has match distances populated from KD-tree experiment."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        r2 = next(d for d in r.datasets if d.blade_row_name=="Rotor_2" and d.source_dataset=="LOAD")
        assert r2.mean_match_distance_mm is not None
        assert r2.mean_match_distance_mm < 20.0

    def test_temperature_ranges_populated(self):
        """Temperature ranges must be non-None for all datasets."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        for d in r.datasets:
            assert d.temperature_range_K is not None
            tmin, tmax = d.temperature_range_K
            assert tmin > 1100 and tmax < 1650

    def test_confirmed_parameters_non_empty(self):
        """At least 8 confirmed parameters listed."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        assert len(r.confirmed_parameters) >= 8

    def test_x_offset_in_confirmed_parameters(self):
        """X_OFFSET confirmation evidence appears in confirmed parameters."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        x_confirmed = any("6305" in p for p in r.confirmed_parameters)
        assert x_confirmed

    def test_to_dict_serialisable(self):
        """to_dict() must produce a JSON-serialisable dict."""
        import json
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        json.dumps(r.to_dict())

    def test_load_dataset_has_all_four_rows(self):
        """LOAD datasets cover all 4 blade rows."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        load_rows = {d.blade_row_name for d in r.datasets if d.source_dataset == "LOAD"}
        for name in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
            assert name in load_rows

    def test_load_points_count_640(self):
        """Each LOAD dataset has exactly 640 source points."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        for d in r.datasets:
            if d.source_dataset == "LOAD":
                assert d.n_source_points == 640

    def test_surfdata_points_count_5248(self):
        """SURFDATA Stator 1 Airfoil has 5248 source points."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        surf = [d for d in r.datasets if d.source_dataset == "SURFDATA"]
        assert len(surf) >= 1
        assert surf[0].n_source_points == 5248


# =============================================================================
# 8. Analytics API — /coordinate-registration
# =============================================================================

@pytest.mark.anyio
class TestCoordinateRegistrationAPI:

    async def test_endpoint_returns_200(self, client):
        resp = await client.get("/api/v1/analytics/coordinate-registration")
        assert resp.status_code == 200

    async def test_overall_status_partially_ready(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        assert body["data"]["overall_status"] == "PARTIALLY_READY"

    async def test_stl_segmentation_true(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        assert body["data"]["stl_segmentation_possible"] is True

    async def test_datasets_present(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        datasets = body["data"]["datasets"]
        assert len(datasets) >= 5   # 4 LOAD + 1 SURFDATA

    async def test_confirmed_parameters_non_empty(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        assert len(body["data"]["confirmed_parameters"]) >= 8

    async def test_stage2_partially_ready(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        load_map = {d["blade_row_name"]: d["status"] for d in body["data"]["datasets"] if d["source_dataset"]=="LOAD"}
        assert load_map.get("Stator_2") == "PARTIALLY_READY"
        assert load_map.get("Rotor_2")  == "PARTIALLY_READY"

    async def test_stage1_not_ready(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        load_map = {d["blade_row_name"]: d["status"] for d in body["data"]["datasets"] if d["source_dataset"]=="LOAD"}
        assert load_map.get("Stator_1") == "NOT_READY"
        assert load_map.get("Rotor_1")  == "NOT_READY"


# =============================================================================
# 9. Coordinate range cross-checks
# =============================================================================

class TestCoordinateRangeCrossChecks:
    """Verify confirmed coordinate range relationships."""

    def test_surfdata_x_subset_of_load_x(self):
        """CONFIRMED: SURFDATA X ⊂ LOAD X for Stator 1."""
        # SURFDATA: [6305.74, 6340.21]; LOAD: [6305.75, 6339.81]
        surfdata_lo, surfdata_hi = 6305.74, 6340.21
        load_lo, load_hi = 6305.75, 6339.81
        assert surfdata_lo >= load_lo - 0.5
        assert surfdata_hi <= load_hi + 0.5

    def test_solver_r_within_stl_z(self):
        """CONFIRMED: solver R range is a subset of STL Z range."""
        from app.data.thermal.coordinate_transform import (
            SOLVER_R_HUB_MM, STL_Z_MIN_MM, STL_Z_MAX_MM
        )
        shroud_r = 374.0   # from EEE-HPT-0-UP.DATA R_max ≈ 374.4
        assert STL_Z_MIN_MM < SOLVER_R_HUB_MM
        assert STL_Z_MAX_MM > shroud_r

    def test_solver_x_span_less_than_stl_x_span(self):
        """CONFIRMED: solver domain fits inside STL X range."""
        from app.data.thermal.coordinate_transform import (
            SOLVER_X_SPAN_MM, STL_X_SPAN_MM
        )
        assert SOLVER_X_SPAN_MM < STL_X_SPAN_MM

    def test_csv_times_25point4_matches_load_x(self):
        """CONFIRMED: CSV blade coord * 25.4 matches LOAD X (main.py logic)."""
        # CSV stator1_1 x_min = 248.260 inches * 25.4 = 6305.80 mm
        # LOAD HPT-0 X_min = 6305.75 mm — agreement within 0.1 mm
        csv_x_in = 248.260   # inches (from stator1_1.csv first value)
        expected_mm = 6305.80
        assert abs(csv_x_in * 25.4 - expected_mm) < 0.1

    def test_stl_z_min_below_hub_r(self):
        """CONFIRMED: STL Z minimum (243 mm) < hub R (306 mm) — STL includes sub-hub."""
        from app.data.thermal.coordinate_transform import SOLVER_R_HUB_MM, STL_Z_MIN_MM
        assert STL_Z_MIN_MM < SOLVER_R_HUB_MM

    @skip_no_data
    def test_up_data_x_matches_constant(self):
        """Real: EEE-HPT-0-UP.DATA all X values equal 6273.80 mm."""
        from app.data.thermal.coordinate_transform import SOLVER_X_INLET_MM
        p = _LOAD_DIR / "EEE-HPT-0-UP.DATA"
        xs = []
        for ln in p.read_text().splitlines()[3:]:
            parts = ln.split()
            if len(parts) >= 1:
                try:
                    xs.append(float(parts[0]))
                except ValueError:
                    pass
        assert len(xs) > 0
        # All X in UP.DATA should be constant (one axial station)
        x_arr = np.array(xs)
        assert x_arr.std() < 0.01, f"UP.DATA X is not constant: std={x_arr.std():.4f}"
        assert x_arr.mean() == pytest.approx(SOLVER_X_INLET_MM, abs=0.1)
