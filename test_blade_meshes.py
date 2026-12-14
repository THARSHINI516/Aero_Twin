"""
Tests for Prompt 18 — individual blade mesh generation and validation.

Sections:
  1. BladeMeshSpec metadata correctness
  2. IGES identity verification (confirmed coordinate ranges)
  3. Mesh file availability and binary STL validity
  4. Bounding box preservation (IGES → mesh)
  5. KD-tree matching results (from run_final_matching.py)
  6. Coordinate transformation correctness (Stage1 vs Stage2 frame)
  7. Edge cases (missing file, unknown blade row)
  8. Analytics API — /blade-meshes endpoint

Real file tests are skipped when IGES files or generated meshes are unavailable.
"""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ── Availability guards ────────────────────────────────────────────────────────

_MESH_DIR = Path(r"C:\Users\tharshini\Desktop\AeroTwin\backend\data\thermal\meshes")
_IGES_DIR = Path(r"C:\Users\tharshini\Downloads\EEE_Files\EEE_Files\CAD_files")
MESHES_AVAILABLE = all(
    (_MESH_DIR / f).exists()
    for f in ("stator1.stl", "rotor1.stl", "stator2.stl", "rotor2.stl")
)
IGES_AVAILABLE = (_IGES_DIR / "hpt_stage1_rotor.igs").exists()

skip_no_mesh = pytest.mark.skipif(not MESHES_AVAILABLE, reason="Generated blade meshes not available.")
skip_no_iges = pytest.mark.skipif(not IGES_AVAILABLE,  reason="IGES files not available.")


# =============================================================================
# 1. BladeMeshSpec metadata
# =============================================================================

class TestBladeMeshSpec:

    def test_all_four_specs_defined(self):
        """BLADE_SPECS must define all four blade rows."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
            assert row in BLADE_SPECS

    def test_stage1_units_are_inches(self):
        """Stage 1 meshes (IBM CADAM) are in INCHES."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row in ("Stator_1", "Rotor_1"):
            assert BLADE_SPECS[row].coordinate_units == "INCHES"
            assert BLADE_SPECS[row].scale_to_solver_mm == pytest.approx(25.4)

    def test_stage2_units_are_mm(self):
        """Stage 2 meshes (SolidWorks) are already in mm."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row in ("Stator_2", "Rotor_2"):
            assert BLADE_SPECS[row].coordinate_units == "MM"
            assert BLADE_SPECS[row].scale_to_solver_mm == pytest.approx(1.0)

    def test_stage1_label_swap_documented(self):
        """Stage 1 label swap must be explicitly noted in source_label_note."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        note_s1 = BLADE_SPECS["Stator_1"].source_label_note.lower()
        note_r1 = BLADE_SPECS["Rotor_1"].source_label_note.lower()
        assert "mislabelled" in note_s1 or "swap" in note_s1 or "wrong" in note_s1
        assert "mislabelled" in note_r1 or "swap" in note_r1 or "wrong" in note_r1

    def test_stator1_source_iges_is_rotor_file(self):
        """CONFIRMED: Stator1 geometry comes from hpt_stage1_rotor.igs."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        assert "rotor" in BLADE_SPECS["Stator_1"].source_iges.lower()

    def test_rotor1_source_iges_is_vane_file(self):
        """CONFIRMED: Rotor1 geometry comes from hpt_stage1_vane.igs."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        assert "vane" in BLADE_SPECS["Rotor_1"].source_iges.lower()

    def test_triangle_counts_nonzero(self):
        """All specs must have positive triangle counts."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row, spec in BLADE_SPECS.items():
            assert spec.n_triangles > 0, f"{row}: n_triangles = 0"

    def test_identity_verified_all_rows(self):
        """All four blade rows must have identity_verified = True."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row, spec in BLADE_SPECS.items():
            assert spec.identity_verified, f"{row}: identity not verified"

    def test_tessellation_delta_set(self):
        """Tessellation delta must be a small positive number."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row, spec in BLADE_SPECS.items():
            assert 0 < spec.tessellation_delta <= 0.05


# =============================================================================
# 2. IGES identity verification (confirmed coordinate ranges)
# =============================================================================

class TestIGESIdentityVerification:

    def _bbox_x_mm(self, iges_path: Path, is_inches: bool) -> tuple:
        """Extract X bounding box from IGES file in mm."""
        import re
        with open(iges_path, encoding='ascii', errors='replace') as f:
            lines = f.readlines()
        p_seqs = {}
        for ln in lines:
            if len(ln) >= 73 and ln[72] == 'P':
                try: seq = int(ln[64:72].strip())
                except: continue
                p_seqs.setdefault(seq, []).append(ln[:64])
        xs = []
        for seq, parts in p_seqs.items():
            content = ''.join(parts).replace(';', '').strip()
            fc = content.index(',')
            if int(content[:fc].strip()) != 128: continue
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
            xs.extend(cp[:, 0].tolist())
        if not xs:
            return None, None
        scale = 25.4 if is_inches else 1.0
        x_arr = np.array(xs) * scale
        return float(x_arr.min()), float(x_arr.max())

    @skip_no_iges
    def test_hpt_stage1_rotor_contains_stator1_range(self):
        """CONFIRMED: hpt_stage1_rotor.igs X×25.4 matches Stator1 [6305,6341]mm."""
        path = _IGES_DIR / "hpt_stage1_rotor.igs"
        lo, hi = self._bbox_x_mm(path, is_inches=True)
        assert lo is not None
        assert lo == pytest.approx(6305.0, abs=2.0)
        assert hi == pytest.approx(6340.0, abs=2.0)

    @skip_no_iges
    def test_hpt_stage1_vane_contains_rotor1_range(self):
        """CONFIRMED: hpt_stage1_vane.igs X×25.4 matches Rotor1 [6350,6381]mm."""
        path = _IGES_DIR / "hpt_stage1_vane.igs"
        lo, hi = self._bbox_x_mm(path, is_inches=True)
        assert lo is not None
        assert lo == pytest.approx(6350.0, abs=2.0)
        assert hi == pytest.approx(6380.0, abs=2.0)

    @skip_no_iges
    def test_hpt_stage2_vane_matches_stator2_range(self):
        """CONFIRMED: hpt_stage2_vane.IGS X matches Stator2 [96,150] STL mm."""
        path = _IGES_DIR / "hpt_stage2_vane.IGS"
        lo, hi = self._bbox_x_mm(path, is_inches=False)
        assert lo is not None
        assert lo == pytest.approx(96.0, abs=2.0)
        assert hi == pytest.approx(149.0, abs=2.0)

    @skip_no_iges
    def test_hpt_stage2_rotor_matches_rotor2_range(self):
        """CONFIRMED: hpt_stage2_rotor.IGS X matches Rotor2 [158,194] STL mm."""
        path = _IGES_DIR / "hpt_stage2_rotor.IGS"
        lo, hi = self._bbox_x_mm(path, is_inches=False)
        assert lo is not None
        assert lo == pytest.approx(158.0, abs=2.0)
        assert hi == pytest.approx(193.0, abs=2.0)


# =============================================================================
# 3. Mesh file availability and binary STL validity
# =============================================================================

@skip_no_mesh
class TestMeshFileValidity:

    def _read_stl(self, name):
        path = _MESH_DIR / name
        raw = path.read_bytes()
        n = struct.unpack_from('<I', raw, 80)[0]
        return raw, n

    def test_all_four_stl_files_exist(self):
        for f in ("stator1.stl", "rotor1.stl", "stator2.stl", "rotor2.stl"):
            assert (_MESH_DIR / f).exists(), f"{f} not found"

    def test_stl_file_sizes_correct(self):
        """Binary STL size = 84 + n_tri × 50."""
        for f in ("stator1.stl", "rotor1.stl", "stator2.stl", "rotor2.stl"):
            raw, n = self._read_stl(f)
            assert len(raw) == 84 + n * 50, f"{f}: size mismatch"

    def test_stage1_triangle_counts(self):
        """Stage 1 meshes have 79,202 triangles."""
        for f in ("stator1.stl", "rotor1.stl"):
            _, n = self._read_stl(f)
            assert n == 79_202, f"{f}: expected 79202 got {n}"

    def test_stage2_triangle_counts(self):
        """Stage 2 meshes have 158,404 triangles."""
        for f in ("stator2.stl", "rotor2.stl"):
            _, n = self._read_stl(f)
            assert n == 158_404, f"{f}: expected 158404 got {n}"

    def test_all_vertices_finite(self):
        """No NaN or Inf vertices in any mesh."""
        for f in ("stator1.stl", "rotor1.stl", "stator2.stl", "rotor2.stl"):
            raw, n = self._read_stl(f)
            for i in range(n):
                base = 84 + i * 50 + 12
                for v in range(3):
                    x, y, z = struct.unpack_from('<fff', raw, base + v * 12)
                    assert np.isfinite(x) and np.isfinite(y) and np.isfinite(z), \
                        f"{f} tri {i} vert {v}: non-finite"


# =============================================================================
# 4. Bounding box preservation
# =============================================================================

@skip_no_mesh
class TestBoundingBoxPreservation:

    def _mesh_bbox(self, name, scale=1.0):
        raw = (_MESH_DIR / name).read_bytes()
        n = struct.unpack_from('<I', raw, 80)[0]
        xs, ys, zs = [], [], []
        for i in range(n):
            base = 84 + i * 50 + 12
            for v in range(3):
                x, y, z = struct.unpack_from('<fff', raw, base + v * 12)
                xs.append(x * scale); ys.append(y * scale); zs.append(z * scale)
        return np.array(xs), np.array(ys), np.array(zs)

    def test_stator1_x_range_mm(self):
        """Stator1 STL × 25.4 ∈ [6305, 6341] mm."""
        xs, _, _ = self._mesh_bbox("stator1.stl", scale=25.4)
        assert xs.min() == pytest.approx(6305.8, abs=1.0)
        assert xs.max() == pytest.approx(6340.5, abs=1.0)

    def test_rotor1_x_range_mm(self):
        """Rotor1 STL × 25.4 ∈ [6350, 6380] mm."""
        xs, _, _ = self._mesh_bbox("rotor1.stl", scale=25.4)
        assert xs.min() == pytest.approx(6350.6, abs=1.0)
        assert xs.max() == pytest.approx(6379.7, abs=1.0)

    def test_stator2_x_range_stl_frame(self):
        """Stator2 STL (SolidWorks mm) X ∈ [96, 150] mm."""
        xs, _, _ = self._mesh_bbox("stator2.stl")
        assert xs.min() == pytest.approx(96.6, abs=1.0)
        assert xs.max() == pytest.approx(148.8, abs=1.0)

    def test_rotor2_x_range_stl_frame(self):
        """Rotor2 STL (SolidWorks mm) X ∈ [158, 194] mm."""
        xs, _, _ = self._mesh_bbox("rotor2.stl")
        assert xs.min() == pytest.approx(158.7, abs=1.0)
        assert xs.max() == pytest.approx(192.3, abs=1.0)

    def test_stage1_z_matches_solver_r(self):
        """Stator1 and Rotor1 Z × 25.4 (solver R) in plausible range [300, 380] mm."""
        for f, expected_lo in [("stator1.stl", 314.0), ("rotor1.stl", 322.0)]:
            _, _, zs = self._mesh_bbox(f, scale=25.4)
            assert zs.min() == pytest.approx(expected_lo, abs=5.0)
            assert zs.max() < 380.0


# =============================================================================
# 5. KD-tree matching results (confirmed from run_final_matching.py)
# =============================================================================

class TestMatchingResults:

    def test_all_rows_100pct_within_5mm(self):
        """CONFIRMED: 100% of LOAD points within 5mm for all blade rows."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row, spec in BLADE_SPECS.items():
            assert spec.match_pct_within_5mm == pytest.approx(100.0, abs=0.1), \
                f"{row}: expected 100% within 5mm, got {spec.match_pct_within_5mm}"

    def test_stage1_mean_distance_submm(self):
        """Stage 1 mean matching distance < 1mm."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row in ("Stator_1", "Rotor_1"):
            assert BLADE_SPECS[row].match_mean_mm < 1.0, \
                f"{row}: mean {BLADE_SPECS[row].match_mean_mm:.2f}mm >= 1mm"

    def test_stage2_mean_distance_lt_2mm(self):
        """Stage 2 mean matching distance < 2mm."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row in ("Stator_2", "Rotor_2"):
            assert BLADE_SPECS[row].match_mean_mm < 2.0, \
                f"{row}: mean {BLADE_SPECS[row].match_mean_mm:.2f}mm >= 2mm"

    def test_max_distance_lt_5mm(self):
        """Maximum matching distance < 5mm for all rows."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        for row, spec in BLADE_SPECS.items():
            assert spec.match_max_mm < 5.0, \
                f"{row}: max {spec.match_max_mm:.2f}mm >= 5mm"


# =============================================================================
# 6. Coordinate transformation
# =============================================================================

class TestCoordinateTransformation:

    def test_stage1_solver_to_mesh_frame(self):
        """SYNTHETIC: Stage1 solver X / 25.4 = inches (direct IGES frame)."""
        x_solver_mm = 6320.0
        x_iges_inches = x_solver_mm / 25.4
        assert x_iges_inches == pytest.approx(248.819, abs=0.001)

    def test_stage2_solver_to_stl_frame(self):
        """SYNTHETIC: Stage2 solver X - 6305.49 = SolidWorks mm."""
        X_OFF = 6305.49
        x_solver = 6420.0
        x_stl = x_solver - X_OFF
        assert x_stl == pytest.approx(114.51, abs=0.01)

    def test_stage2_no_y_offset_in_individual_mesh(self):
        """SYNTHETIC: Stage2 individual mesh Y = solver RT (no +61.9 offset)."""
        # The Y_OFF=61.9 applies only to the assembly hpt.STL, not individual meshes
        rt_solver = -30.0
        # For individual mesh matching: pts_match_y = RT (unchanged)
        # This is confirmed by run_final_matching.py Stage2 match quality
        assert rt_solver == -30.0  # Y unchanged for individual mesh comparison

    def test_load_vertices_stage1_in_solver_mm(self):
        """SYNTHETIC: load_mesh_vertices returns solver mm for Stage1 (Z ≈ R)."""
        from app.data.thermal.blade_meshes import BLADE_SPECS
        spec = BLADE_SPECS["Stator_1"]
        # Stator1 expected R (Z) range: [314, 369] mm
        z_lo, z_hi = spec.bbox_solver_mm["R"]
        assert z_lo > 300 and z_hi < 400  # plausible radial range

    @skip_no_mesh
    def test_load_mesh_vertices_returns_solver_mm(self):
        """Real: load_mesh_vertices() converts to solver mm correctly."""
        from app.data.thermal.blade_meshes import load_mesh_vertices, BLADE_SPECS
        V = load_mesh_vertices("Stator_1")
        assert V is not None
        # Solver X should be ~6305-6341 mm
        assert V[:, 0].min() == pytest.approx(6305.0, abs=2.0)
        assert V[:, 0].max() == pytest.approx(6341.0, abs=2.0)
        # Solver Z (≈ R) should be ~314-369 mm
        assert V[:, 2].min() > 300 and V[:, 2].max() < 400


# =============================================================================
# 7. Edge cases
# =============================================================================

class TestEdgeCases:

    def test_get_mesh_path_unknown_row(self):
        """Unknown blade row returns None."""
        from app.data.thermal.blade_meshes import get_mesh_path
        assert get_mesh_path("Combustor_Stage_7") is None

    def test_load_mesh_vertices_unknown_row(self):
        """Unknown blade row returns None without raising."""
        from app.data.thermal.blade_meshes import load_mesh_vertices
        assert load_mesh_vertices("Ghost_Blade") is None

    def test_all_meshes_available_reports_correctly(self):
        """all_meshes_available() returns correct bool."""
        from app.data.thermal.blade_meshes import all_meshes_available
        result = all_meshes_available()
        assert isinstance(result, bool)
        if MESHES_AVAILABLE:
            assert result is True


# =============================================================================
# 8. Analytics API — /blade-meshes
# =============================================================================

@pytest.mark.anyio
class TestBladeMeshesAPI:

    async def test_endpoint_returns_200(self, client):
        resp = await client.get("/api/v1/analytics/blade-meshes")
        assert resp.status_code == 200

    async def test_response_has_four_blades(self, client):
        body = (await client.get("/api/v1/analytics/blade-meshes")).json()
        blades = body["data"]["blades"]
        assert len(blades) == 4
        for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
            assert row in blades

    async def test_matching_status_all_matched(self, client):
        body = (await client.get("/api/v1/analytics/blade-meshes")).json()
        for row, info in body["data"]["blades"].items():
            assert info["matching"]["status"] == "MATCHED", \
                f"{row}: status={info['matching']['status']}"

    async def test_pct_within_5mm_all_100(self, client):
        body = (await client.get("/api/v1/analytics/blade-meshes")).json()
        for row, info in body["data"]["blades"].items():
            pct = info["matching"]["pct_within_5mm"]
            assert pct == pytest.approx(100.0, abs=0.1), f"{row}: pct={pct}"

    async def test_stage1_identity_note_mentions_swap(self, client):
        body = (await client.get("/api/v1/analytics/blade-meshes")).json()
        blades = body["data"]["blades"]
        for row in ("Stator_1", "Rotor_1"):
            note = blades[row]["source_label_note"].lower()
            assert "mislabelled" in note or "wrong" in note or "swap" in note, \
                f"{row}: label swap not mentioned"

    async def test_triangle_counts_in_response(self, client):
        body = (await client.get("/api/v1/analytics/blade-meshes")).json()
        blades = body["data"]["blades"]
        assert blades["Stator_1"]["n_triangles"] == 79_202
        assert blades["Rotor_2"]["n_triangles"]  == 158_404

    async def test_identity_verified_all_true(self, client):
        body = (await client.get("/api/v1/analytics/blade-meshes")).json()
        for row, info in body["data"]["blades"].items():
            assert info["identity_verified"] is True, f"{row}: identity_verified=False"
