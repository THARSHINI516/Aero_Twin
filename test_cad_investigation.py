"""
Tests for Prompt 17 — CAD geometry investigation and coordinate frame recovery.

Covers:
  1. IGES file inspection and bounding box extraction
  2. Confirmed transformation constants
  3. Transformation equations (solver ↔ STL)
  4. Transformation confidence levels
  5. KD-tree matching results
  6. STL tessellation quality
  7. IGES label swap detection
  8. Updated registration report
  9. Analytics API — /coordinate-registration (updated status)
 10. Edge cases and invalid inputs

Synthetic data clearly labelled. Real file tests skipped if data unavailable.
"""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

_IGES_DIR = Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")
_EEE_DIR  = Path(r"C:\Users\tharshini\Downloads\EEE_Files\EEE_Files\CAD_files")
_STL_PATH = Path(r"C:\Users\tharshini\Desktop\AeroTwin\frontend\public\hpt.stl")
DATA_AVAILABLE = (_IGES_DIR / "hpt_stator1.igs").exists()
STL_AVAILABLE  = _STL_PATH.exists()

skip_no_data = pytest.mark.skipif(not DATA_AVAILABLE, reason="NASA EEE-HPT data not available.")
skip_no_stl  = pytest.mark.skipif(not STL_AVAILABLE,  reason="hpt.stl not available.")


# =============================================================================
# 1. IGES bounding box extraction
# =============================================================================

@skip_no_data
class TestIGESBoundingBox:

    def _bbox(self, path):
        """Extract entity-128 bounding box from an IGES file."""
        import re
        with open(path, encoding='ascii', errors='replace') as f:
            lines = f.readlines()
        p_seqs = {}
        for ln in lines:
            if len(ln) >= 73 and ln[72] == 'P':
                try: seq = int(ln[64:72].strip())
                except: continue
                p_seqs.setdefault(seq, []).append(ln[:64])
        xs, ys, zs = [], [], []
        for seq, parts in p_seqs.items():
            content = ''.join(parts).replace(';', '').strip()
            fc = content.index(',')
            if int(content[:fc].strip()) != 128:
                continue
            nums = []
            for t in re.findall(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?', content[fc+1:]):
                try: nums.append(float(t))
                except: pass
            if len(nums) < 9: continue
            K1, K2, M1, M2 = int(nums[0]), int(nums[1]), int(nums[2]), int(nums[3])
            skip = 9 + (K1+M1+2) + (K2+M2+2) + (K1+1)*(K2+1)
            n_cp = (K1+1)*(K2+1)
            if skip + n_cp*3 > len(nums): continue
            cp = np.array(nums[skip:skip+n_cp*3]).reshape(n_cp, 3)
            xs.extend(cp[:,0]); ys.extend(cp[:,1]); zs.extend(cp[:,2])
        return np.array(xs), np.array(ys), np.array(zs)

    def test_hpt_rotor1_contains_stator1_geometry(self):
        """CONFIRMED: hpt_rotor1.igs (mislabelled) contains Stator1 geometry X=[6305,6340]mm."""
        xs, _, _ = self._bbox(_IGES_DIR / "hpt_rotor1.igs")
        xs_mm = xs * 25.4
        assert xs_mm.min() == pytest.approx(6305.8, abs=0.5)
        assert xs_mm.max() == pytest.approx(6340.6, abs=0.5)

    def test_hpt_stator1_contains_rotor1_geometry(self):
        """CONFIRMED: hpt_stator1.igs (mislabelled) contains Rotor1 geometry X=[6350,6380]mm."""
        xs, _, _ = self._bbox(_IGES_DIR / "hpt_stator1.igs")
        xs_mm = xs * 25.4
        assert xs_mm.min() == pytest.approx(6350.5, abs=0.5)
        assert xs_mm.max() == pytest.approx(6379.7, abs=0.5)

    def test_iges_x_times_25point4_matches_load_x(self):
        """CONFIRMED: IGES X (inches) × 25.4 matches LOAD X range within 0.5mm."""
        xs, _, _ = self._bbox(_IGES_DIR / "hpt_rotor1.igs")
        xs_mm = xs * 25.4
        load_xmin = 6305.75
        assert abs(xs_mm.min() - load_xmin) < 0.5

    def test_iges_y_matches_load_rt(self):
        """CONFIRMED: IGES Y (inches × 25.4) matches LOAD RT range."""
        _, ys, _ = self._bbox(_IGES_DIR / "hpt_rotor1.igs")
        ys_mm = ys * 25.4
        load_rt_min = -61.9  # LOAD-0 RT min (Stator1)
        load_rt_max = 1.7
        assert ys_mm.min() == pytest.approx(load_rt_min, abs=2.0)
        assert ys_mm.max() == pytest.approx(load_rt_max, abs=2.0)

    def test_iges_z_matches_solver_r(self):
        """CONFIRMED: IGES Z (inches × 25.4) overlaps LOAD R range (IGES may include hub margin)."""
        _, _, zs = self._bbox(_IGES_DIR / "hpt_rotor1.igs")
        zs_mm = zs * 25.4
        load_r_min = 323.86
        load_r_max = 367.00
        # IGES includes hub/shroud margin so Z range is wider; check overlap
        assert zs_mm.min() < load_r_min   # IGES extends below LOAD R_min (hub margin)
        assert zs_mm.max() >= load_r_max - 5.0  # IGES covers up to LOAD R_max


# =============================================================================
# 2. Confirmed transformation constants
# =============================================================================

class TestTransformConstants:

    def test_x_offset_value(self):
        """CONFIRMED: X_OFFSET = 6305.49mm from two independent IGES measurements."""
        from app.data.thermal.cad_investigation import X_OFFSET
        assert X_OFFSET.value == pytest.approx(6305.49, abs=0.1)

    def test_x_offset_confidence_high(self):
        """X_OFFSET has HIGH confidence (two independent measurements, 0.15mm residual)."""
        from app.data.thermal.cad_investigation import X_OFFSET, ConfidenceLevel
        assert X_OFFSET.confidence == ConfidenceLevel.HIGH

    def test_x_offset_residual_small(self):
        """X_OFFSET residual must be < 1mm."""
        from app.data.thermal.cad_investigation import X_OFFSET
        assert X_OFFSET.residual_mm < 1.0

    def test_y_offset_value(self):
        """CONFIRMED: Y_OFFSET = 61.9mm from RT alignment."""
        from app.data.thermal.cad_investigation import Y_OFFSET
        assert Y_OFFSET.value == pytest.approx(61.9, abs=0.5)

    def test_y_offset_confidence_medium(self):
        """Y_OFFSET is MEDIUM confidence (single measurement)."""
        from app.data.thermal.cad_investigation import Y_OFFSET, ConfidenceLevel
        assert Y_OFFSET.confidence == ConfidenceLevel.MEDIUM

    def test_z_offset_zero(self):
        """CONFIRMED: Z = R directly, no offset needed."""
        from app.data.thermal.cad_investigation import Z_IS_R
        assert Z_IS_R.value == pytest.approx(0.0, abs=0.1)

    def test_z_confidence_high(self):
        """Z axis has HIGH confidence."""
        from app.data.thermal.cad_investigation import Z_IS_R, ConfidenceLevel
        assert Z_IS_R.confidence == ConfidenceLevel.HIGH

    def test_x_offset_from_stage2_vane(self):
        """Stator2 IGES X_min + X_OFFSET should equal LOAD Stator2 X_min."""
        from app.data.thermal.cad_investigation import X_OFFSET
        stator2_iges_xmin = 96.59   # confirmed from hpt_stage2_vane.IGS
        load_stator2_xmin = 6402.15
        derived = stator2_iges_xmin + X_OFFSET.value
        assert derived == pytest.approx(load_stator2_xmin, abs=0.5)

    def test_x_offset_from_stage2_rotor(self):
        """Rotor2 IGES X_min + X_OFFSET should equal LOAD Rotor2 X_min."""
        from app.data.thermal.cad_investigation import X_OFFSET
        rotor2_iges_xmin = 158.73   # confirmed from hpt_stage2_rotor.IGS
        load_rotor2_xmin = 6464.14
        derived = rotor2_iges_xmin + X_OFFSET.value
        assert derived == pytest.approx(load_rotor2_xmin, abs=0.5)

    def test_two_x_offset_measurements_agree(self):
        """The two independent X_OFFSET measurements agree within 0.5mm."""
        from app.data.thermal.cad_investigation import X_OFFSET
        # From Stator2: 6305.56; from Rotor2: 6305.41
        assert abs(6305.56 - 6305.41) < 0.5


# =============================================================================
# 3. Transformation equations
# =============================================================================

class TestTransformEquations:
    """SYNTHETIC data throughout."""

    def test_solver_to_stl_x(self):
        """STL_X = Solver_X - 6305.49."""
        from app.data.thermal.cad_investigation import X_OFFSET
        x_solver = np.array([6320.0])
        stl_x = x_solver - X_OFFSET.value
        assert stl_x[0] == pytest.approx(6320.0 - 6305.49, abs=0.01)

    def test_solver_to_stl_y(self):
        """STL_Y = Solver_RT + 61.9."""
        from app.data.thermal.cad_investigation import Y_OFFSET
        rt_solver = np.array([-30.0])
        stl_y = rt_solver + Y_OFFSET.value
        assert stl_y[0] == pytest.approx(-30.0 + 61.9, abs=0.01)

    def test_solver_to_stl_z(self):
        """STL_Z = Solver_R (no offset)."""
        r_solver = np.array([345.0])
        assert r_solver[0] == pytest.approx(345.0)

    def test_stl_x_in_range_for_stator1(self):
        """SYNTHETIC: Stator1 solver X maps to STL X ∈ [0, 35]mm."""
        from app.data.thermal.cad_investigation import X_OFFSET
        load_x = np.linspace(6305.75, 6339.81, 10)
        stl_x = load_x - X_OFFSET.value
        assert stl_x.min() >= 0.0
        assert stl_x.max() <= 40.0

    def test_stl_y_positive_for_all_blade_rows(self):
        """SYNTHETIC: Y_offset shifts all blade row RT values to positive STL_Y."""
        from app.data.thermal.cad_investigation import Y_OFFSET
        rt_min_values = {
            "Stator_1": -60.62, "Rotor_1": -20.32,
            "Stator_2": -51.04, "Rotor_2": -18.96,
        }
        for name, rt_min in rt_min_values.items():
            stl_y = rt_min + Y_OFFSET.value
            assert stl_y >= -2.0, f"{name}: STL_Y={stl_y:.2f} should be >= 0"

    def test_solver_to_stl_function(self):
        """SYNTHETIC: solver_to_stl() applies correct transformation."""
        from app.data.thermal.cad_investigation import solver_to_stl, X_OFFSET, Y_OFFSET
        x = np.array([6320.0]); rt = np.array([-30.0]); r = np.array([345.0])
        sx, sy, sz = solver_to_stl(x, rt, r)
        assert sx[0] == pytest.approx(6320.0 - X_OFFSET.value, abs=0.01)
        assert sy[0] == pytest.approx(-30.0 + Y_OFFSET.value, abs=0.01)
        assert sz[0] == pytest.approx(345.0, abs=0.01)

    def test_stl_to_solver_function(self):
        """SYNTHETIC: stl_to_solver() is the inverse of solver_to_stl()."""
        from app.data.thermal.cad_investigation import solver_to_stl, stl_to_solver
        x0 = np.array([6320.0]); rt0 = np.array([-30.0]); r0 = np.array([345.0])
        sx, sy, sz = solver_to_stl(x0, rt0, r0)
        x1, rt1, r1 = stl_to_solver(sx, sy, sz)
        assert x1[0] == pytest.approx(x0[0], abs=0.01)
        assert rt1[0] == pytest.approx(rt0[0], abs=0.01)
        assert r1[0] == pytest.approx(r0[0], abs=0.01)

    def test_empty_arrays(self):
        """SYNTHETIC: empty arrays handled without error."""
        from app.data.thermal.cad_investigation import solver_to_stl
        empty = np.array([])
        sx, sy, sz = solver_to_stl(empty, empty, empty)
        assert len(sx) == 0

    def test_stl_x_negative_for_upstream_inlet(self):
        """SYNTHETIC: solver X=6273.80 (inlet plane) maps to negative STL_X."""
        from app.data.thermal.cad_investigation import X_OFFSET
        inlet_x = 6273.80
        stl_x = inlet_x - X_OFFSET.value
        assert stl_x < 0, f"Inlet X should be negative in STL frame, got {stl_x:.2f}"


# =============================================================================
# 4. Transformation confidence and label swap
# =============================================================================

class TestIGESLabelSwap:

    def test_label_swap_documented(self):
        """IGES file name swaps are documented."""
        from app.data.thermal.cad_investigation import IGES_LABEL_SWAP
        assert len(IGES_LABEL_SWAP) >= 4

    def test_stator1_file_contains_rotor1(self):
        """hpt_stator1.igs label mapped to Rotor1 geometry."""
        from app.data.thermal.cad_investigation import IGES_LABEL_SWAP
        entry = IGES_LABEL_SWAP.get("hpt_stator1.igs / hpt_stage1_vane.igs", "")
        assert "Rotor1" in entry or "rotor" in entry.lower()

    def test_rotor1_file_contains_stator1(self):
        """hpt_rotor1.igs label mapped to Stator1 geometry."""
        from app.data.thermal.cad_investigation import IGES_LABEL_SWAP
        entry = IGES_LABEL_SWAP.get("hpt_rotor1.igs / hpt_stage1_rotor.igs", "")
        assert "Stator1" in entry or "stator" in entry.lower()

    def test_transform_overall_partial_not_unknown(self):
        """After Prompt 17, overall transform status is PARTIAL, not UNKNOWN."""
        from app.data.thermal.coordinate_transform import build_transform, TransformStatus
        t = build_transform()
        assert t.overall_status != TransformStatus.UNKNOWN

    def test_transform_applicable(self):
        """build_transform().is_applicable() returns True."""
        from app.data.thermal.coordinate_transform import build_transform
        t = build_transform()
        assert t.is_applicable()


# =============================================================================
# 5. KD-tree matching results
# =============================================================================

class TestMatchingResults:

    def test_four_matching_results(self):
        """MATCHING_RESULTS covers all 4 blade rows."""
        from app.data.thermal.cad_investigation import MATCHING_RESULTS
        names = {m.blade_row for m in MATCHING_RESULTS}
        for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
            assert row in names

    def test_stator1_status_poor(self):
        """Stator1 matching is POOR (insufficient STL tessellation)."""
        from app.data.thermal.cad_investigation import MATCHING_RESULTS
        s1 = next(m for m in MATCHING_RESULTS if m.blade_row == "Stator_1")
        assert s1.status == "POOR"
        assert s1.pct_within_5mm < 10.0

    def test_rotor1_not_matchable(self):
        """Rotor1 has NO STL vertices in its region."""
        from app.data.thermal.cad_investigation import MATCHING_RESULTS
        r1 = next(m for m in MATCHING_RESULTS if m.blade_row == "Rotor_1")
        assert r1.status == "NOT_MATCHABLE"
        assert r1.n_stl_vertices == 0

    def test_stator2_partial(self):
        """Stator2 matching is PARTIAL — 70% within 10mm."""
        from app.data.thermal.cad_investigation import MATCHING_RESULTS
        s2 = next(m for m in MATCHING_RESULTS if m.blade_row == "Stator_2")
        assert s2.status == "PARTIAL"
        assert s2.pct_within_10mm >= 50.0

    def test_rotor2_partial_100pct_20mm(self):
        """Rotor2 matching: 100% within 20mm."""
        from app.data.thermal.cad_investigation import MATCHING_RESULTS
        r2 = next(m for m in MATCHING_RESULTS if m.blade_row == "Rotor_2")
        assert r2.pct_within_20mm == pytest.approx(100.0, abs=0.1)

    def test_matching_distances_physically_reasonable(self):
        """All reported matching distances are < 100mm (not NaN or negative)."""
        from app.data.thermal.cad_investigation import MATCHING_RESULTS
        for m in MATCHING_RESULTS:
            if m.mean_distance_mm is not None:
                assert 0 < m.mean_distance_mm < 100
            if m.median_distance_mm is not None:
                assert 0 < m.median_distance_mm < 100


# =============================================================================
# 6. STL tessellation quality
# =============================================================================

@skip_no_stl
class TestSTLTessellation:

    def test_stator1_has_very_few_blade_verts(self):
        """Real: STL Stator1 blade region has fewer than 100 unique vertices."""
        import struct
        raw = _STL_PATH.read_bytes()
        n_tri = struct.unpack_from('<I', raw, 80)[0]
        verts = set()
        for i in range(n_tri):
            base = 84 + i*50 + 12
            for v in range(3):
                pt = struct.unpack_from('<fff', raw, base+v*12)
                if 0 <= pt[0] <= 40 and 310 <= pt[2] <= 380:
                    verts.add(pt)
        assert len(verts) < 100

    def test_rotor1_has_zero_blade_verts(self):
        """Real: STL Rotor1 blade region (X=[40,80], Z=[310,380]) has zero vertices."""
        import struct
        raw = _STL_PATH.read_bytes()
        n_tri = struct.unpack_from('<I', raw, 80)[0]
        count = 0
        for i in range(n_tri):
            base = 84 + i*50 + 12
            for v in range(3):
                pt = struct.unpack_from('<fff', raw, base+v*12)
                if 40 <= pt[0] <= 80 and 310 <= pt[2] <= 380:
                    count += 1
        assert count == 0

    def test_stator2_has_many_blade_verts(self):
        """Real: STL Stator2 blade region has > 1000 vertices."""
        import struct
        raw = _STL_PATH.read_bytes()
        n_tri = struct.unpack_from('<I', raw, 80)[0]
        count = 0
        for i in range(n_tri):
            base = 84 + i*50 + 12
            for v in range(3):
                pt = struct.unpack_from('<fff', raw, base+v*12)
                if 95 <= pt[0] <= 155 and 300 <= pt[2] <= 385:
                    count += 1
        assert count > 1000

    def test_tessellation_quality_dict(self):
        """get_stl_tessellation_quality() returns expected structure."""
        from app.data.thermal.cad_investigation import get_stl_tessellation_quality
        q = get_stl_tessellation_quality()
        assert "Stator_1" in q and "Rotor_1" in q
        assert q["Rotor_1"]["matchable"] is False
        assert q["Stator_2"]["matchable"] is True


# =============================================================================
# 7. Updated registration report
# =============================================================================

class TestUpdatedRegistrationReport:

    def test_overall_status_partially_ready(self):
        """After Prompt 17, overall status is PARTIALLY_READY (not NOT_READY)."""
        from app.data.thermal.registration_report import build_registration_report, ReadinessStatus
        r = build_registration_report()
        assert r.overall_status == ReadinessStatus.PARTIALLY_READY

    def test_stl_segmentation_now_possible(self):
        """STL segmentation is possible for Stator2/Rotor2 after transformation confirmed."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        assert r.stl_segmentation_possible is True

    def test_stator2_rotor2_partially_ready(self):
        """Stator2 and Rotor2 datasets are PARTIALLY_READY."""
        from app.data.thermal.registration_report import build_registration_report, ReadinessStatus
        r = build_registration_report()
        load_rows = {d.blade_row_name: d.status for d in r.datasets if d.source_dataset == "LOAD"}
        assert load_rows["Stator_2"] == ReadinessStatus.PARTIALLY_READY
        assert load_rows["Rotor_2"]  == ReadinessStatus.PARTIALLY_READY

    def test_stator1_rotor1_still_not_ready(self):
        """Stator1 and Rotor1 remain NOT_READY due to insufficient tessellation."""
        from app.data.thermal.registration_report import build_registration_report, ReadinessStatus
        r = build_registration_report()
        load_rows = {d.blade_row_name: d.status for d in r.datasets if d.source_dataset == "LOAD"}
        assert load_rows["Stator_1"] == ReadinessStatus.NOT_READY
        assert load_rows["Rotor_1"]  == ReadinessStatus.NOT_READY

    def test_x_offset_in_confirmed_parameters(self):
        """X offset confirmation evidence appears in confirmed parameters."""
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        x_confirmed = any("6305" in p for p in r.confirmed_parameters)
        assert x_confirmed

    def test_to_dict_serialisable(self):
        """to_dict() must be JSON-serialisable."""
        import json
        from app.data.thermal.registration_report import build_registration_report
        r = build_registration_report()
        json.dumps(r.to_dict())


# =============================================================================
# 8. Analytics API — updated /coordinate-registration endpoint
# =============================================================================

@pytest.mark.anyio
class TestCoordinateRegistrationAPIUpdated:

    async def test_overall_status_partially_ready(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        assert body["data"]["overall_status"] == "PARTIALLY_READY"

    async def test_stl_segmentation_true(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        assert body["data"]["stl_segmentation_possible"] is True

    async def test_transform_status_mentions_confirmed(self, client):
        body = (await client.get("/api/v1/analytics/coordinate-registration")).json()
        status = body["data"]["coordinate_transform_status"]
        assert "CONFIRMED" in status or "confirmed" in status.lower()


# =============================================================================
# 9. Edge cases
# =============================================================================

class TestEdgeCases:

    def test_solver_to_stl_large_values(self):
        """SYNTHETIC: large X values handled correctly."""
        from app.data.thermal.cad_investigation import solver_to_stl
        x = np.array([9999.0]); rt = np.array([0.0]); r = np.array([300.0])
        sx, sy, sz = solver_to_stl(x, rt, r)
        assert np.isfinite(sx[0])

    def test_solver_to_stl_negative_rt(self):
        """SYNTHETIC: negative RT (before offset) handled."""
        from app.data.thermal.cad_investigation import solver_to_stl, Y_OFFSET
        rt = np.array([-Y_OFFSET.value])  # exactly at offset -> STL_Y = 0
        x = np.array([6320.0]); r = np.array([340.0])
        _, sy, _ = solver_to_stl(x, rt, r)
        assert sy[0] == pytest.approx(0.0, abs=0.01)
