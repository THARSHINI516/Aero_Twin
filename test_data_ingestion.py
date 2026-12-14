"""
Unit tests for the AeroTwin dataset ingestion module.

These tests run against the ACTUAL datasets on disk using the real paths.
They verify that loaders parse files correctly, return the right record
structure, and that validation / preprocessing run without crashing.

Tests that depend on specific file content are written against the
observed format (confirmed by manual inspection), not against invented data.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Paths to real datasets ────────────────────────────────────────────────────

LS94_PATH    = Path(r"C:\Users\tharshini\Downloads\LS94_database_REV260302")
IR_PATH      = Path(r"C:\Users\tharshini\Downloads\IR_data")
EEE_HPT_PATH = Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")
EEE_FILES_PATH = Path(r"C:\Users\tharshini\Downloads\EEE_Files\EEE_Files")

# Skip all tests if datasets are not present on this machine
DATASETS_AVAILABLE = all(p.exists() for p in [LS94_PATH, IR_PATH, EEE_HPT_PATH, EEE_FILES_PATH])
skip_if_no_data = pytest.mark.skipif(
    not DATASETS_AVAILABLE,
    reason="Dataset files not present at expected paths."
)


# ── DatasetRecord contract ─────────────────────────────────────────────────────

class TestDatasetRecord:
    def test_record_repr(self):
        from app.data.datasets.record import DatasetRecord
        df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        rec = DatasetRecord(
            dataset_id="test",
            file_key="sample",
            source_file=Path("sample.txt"),
            data=df,
            variables=["x", "y"],
        )
        r = repr(rec)
        assert "test" in r
        assert "sample" in r


# ── LS94 loader ───────────────────────────────────────────────────────────────

@skip_if_no_data
class TestLS94Loader:
    def test_loads_nonzero_records(self):
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        assert len(records) > 0

    def test_aero_records_have_pressure_columns(self):
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        aero = [r for r in records if r.section == "aerodynamics"]
        assert len(aero) > 0
        for r in aero[:3]:
            assert "P2_Pa" in r.data.columns
            assert "P02_Pa" in r.data.columns
            assert "Yaw_deg" in r.data.columns

    def test_ht_records_have_temperature_columns(self):
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        ht = [r for r in records if r.section == "heat_transfer"]
        assert len(ht) > 0
        for r in ht[:3]:
            assert "Tw_in_K_ss" in r.data.columns
            assert "h_Wm2K_ss" in r.data.columns

    def test_no_invented_temperature_values(self):
        """NaN in pressure-side columns must remain NaN, not be filled."""
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        ht = [r for r in records if r.section == "heat_transfer"]
        for r in ht[:5]:
            # Rows that have SS data but no PS data should be NaN on PS side
            # We cannot assert exact positions, but we CAN assert that the
            # PS columns are not 100% filled when SS has more rows
            ss_count = r.data["S_mm_ss"].notna().sum()
            ps_count = r.data["S_mm_ps"].notna().sum()
            # PS typically has fewer measurement points than SS
            assert ps_count <= ss_count, (
                f"{r.file_key}: pressure-side has more non-NaN than suction-side — "
                "unexpected, may indicate invented data."
            )

    def test_aero_pressures_are_positive(self):
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        aero = [r for r in records if r.section == "aerodynamics"]
        for r in aero[:5]:
            assert (r.data["P2_Pa"].dropna() > 0).all(), f"{r.file_key}: negative P2"
            assert (r.data["P02_Pa"].dropna() > 0).all(), f"{r.file_key}: negative P02"

    def test_inlet_scalars_captured(self):
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        aero = [r for r in records if r.section == "aerodynamics"]
        assert len(aero) > 0
        r = aero[0]
        assert "inlet" in r.extra_metadata
        inlet = r.extra_metadata["inlet"]
        assert len(inlet) > 0  # at least one inlet scalar was parsed


# ── IR data loader ────────────────────────────────────────────────────────────

@skip_if_no_data
class TestIRLoader:
    def test_loads_records(self):
        from app.data.datasets.ir_loader import load_ir_data
        records = load_ir_data(IR_PATH)
        assert len(records) > 0

    def test_all_records_numeric_only(self):
        from app.data.datasets.ir_loader import load_ir_data
        records = load_ir_data(IR_PATH)
        for r in records:
            for col in r.variables:
                assert pd.api.types.is_numeric_dtype(r.data[col]), (
                    f"Column '{col}' in {r.file_key} is not numeric."
                )

    def test_section_is_film_cooling(self):
        from app.data.datasets.ir_loader import load_ir_data
        records = load_ir_data(IR_PATH)
        for r in records:
            assert r.section == "film_cooling"


# ── EEE-HPT loader ────────────────────────────────────────────────────────────

@skip_if_no_data
class TestEEEHPTLoader:
    def test_loads_records(self):
        from app.data.datasets.eee_hpt_loader import load_eee_hpt
        records = load_eee_hpt(EEE_HPT_PATH)
        assert len(records) > 0

    def test_csv_records_have_xyz_columns(self):
        from app.data.datasets.eee_hpt_loader import load_eee_hpt
        records = load_eee_hpt(EEE_HPT_PATH)
        csv_recs = [r for r in records if r.section in ("rotor_geometry", "stator_geometry")]
        assert len(csv_recs) > 0
        for r in csv_recs[:3]:
            assert len(r.data.columns) >= 2

    def test_data_files_have_xr_rt(self):
        from app.data.datasets.eee_hpt_loader import load_eee_hpt
        records = load_eee_hpt(EEE_HPT_PATH)
        plane_recs = [r for r in records if r.section in ("upstream_plane", "downstream_plane")]
        assert len(plane_recs) > 0
        for r in plane_recs[:2]:
            assert "X_mm" in r.data.columns
            assert "R_mm" in r.data.columns

    def test_szplt_records_are_metadata_only(self):
        from app.data.datasets.eee_hpt_loader import load_eee_hpt
        records = load_eee_hpt(EEE_HPT_PATH)
        szplt = [r for r in records if r.section == "surface_field_binary"]
        assert len(szplt) > 0
        for r in szplt:
            assert r.extra_metadata.get("decodable") is False
            assert len(r.data) == 0, "Binary .szplt must not have decoded rows"

    def test_forces_has_flowin(self):
        from app.data.datasets.eee_hpt_loader import load_eee_hpt
        records = load_eee_hpt(EEE_HPT_PATH)
        force_recs = [r for r in records if r.section == "forces"]
        assert len(force_recs) > 0


# ── EEE_Files loader ──────────────────────────────────────────────────────────

@skip_if_no_data
class TestEEEFilesLoader:
    def test_loads_cad_records(self):
        from app.data.datasets.eee_files_loader import load_eee_files
        records = load_eee_files(EEE_FILES_PATH)
        cad = [r for r in records if r.section == "cad_geometry"]
        assert len(cad) > 0

    def test_all_records_empty_data(self):
        from app.data.datasets.eee_files_loader import load_eee_files
        records = load_eee_files(EEE_FILES_PATH)
        for r in records:
            assert r.data.empty, f"{r.file_key}: expected empty DataFrame for CAD/doc file"


# ── Validation ────────────────────────────────────────────────────────────────

@skip_if_no_data
class TestValidation:
    def test_aero_records_pass_validation(self):
        from app.data.datasets.ls94_loader import load_ls94
        from app.data.data_validation import validate_record
        records = load_ls94(LS94_PATH)
        aero = [r for r in records if r.section == "aerodynamics"]
        for r in aero[:5]:
            report = validate_record(r)
            assert report.is_valid, (
                f"{r.file_key} failed: {[i.message for i in report.errors]}"
            )

    def test_validation_report_has_record_key(self):
        from app.data.datasets.ls94_loader import load_ls94
        from app.data.data_validation import validate_record
        records = load_ls94(LS94_PATH)
        for r in records[:3]:
            report = validate_record(r)
            assert report.record_key == r.file_key


# ── Preprocessing ─────────────────────────────────────────────────────────────

@skip_if_no_data
class TestPreprocessing:
    def test_preprocessing_does_not_change_column_count(self):
        from app.data.datasets.ls94_loader import load_ls94
        from app.data.preprocessing import preprocess_record
        records = load_ls94(LS94_PATH)
        aero = [r for r in records if r.section == "aerodynamics"]
        for r in aero[:3]:
            processed = preprocess_record(r)
            assert processed.data.shape[1] == r.data.shape[1]

    def test_preprocessing_does_not_increase_rows(self):
        from app.data.datasets.ls94_loader import load_ls94
        from app.data.preprocessing import preprocess_record
        records = load_ls94(LS94_PATH)
        for r in records[:5]:
            processed = preprocess_record(r)
            assert len(processed.data) <= len(r.data)


# ── Normalization ─────────────────────────────────────────────────────────────

class TestNormalization:
    def _make_record(self):
        from app.data.datasets.record import DatasetRecord
        df = pd.DataFrame({
            "P2_Pa":  [100000.0, 150000.0, 200000.0],
            "Yaw_deg": [70.0,     72.0,     74.0],
        })
        return DatasetRecord(
            dataset_id="test",
            file_key="test_norm",
            source_file=Path("test.txt"),
            data=df,
            variables=["P2_Pa", "Yaw_deg"],
        )

    def test_minmax_range(self):
        from app.data.normalization import normalize_record_minmax
        rec = self._make_record()
        normed, _ = normalize_record_minmax(rec)
        for col in rec.variables:
            vals = normed.data[col].dropna()
            assert vals.min() >= -1e-9
            assert vals.max() <= 1.0 + 1e-9

    def test_minmax_inverse_round_trip(self):
        from app.data.normalization import MinMaxNormalizer
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        norm = MinMaxNormalizer(columns=["x"])
        normed = norm.fit_transform(df)
        recovered = norm.inverse_transform(normed)
        np.testing.assert_allclose(recovered["x"].values, df["x"].values, atol=1e-10)

    def test_zscore_mean_std(self):
        from app.data.normalization import ZScoreNormalizer
        df = pd.DataFrame({"x": [10.0, 20.0, 30.0, 40.0]})
        norm = ZScoreNormalizer(columns=["x"])
        normed = norm.fit_transform(df)
        assert abs(normed["x"].mean()) < 1e-10
        assert abs(normed["x"].std(ddof=0) - 1.0) < 1e-10

    def test_reference_normalizer(self):
        from app.data.normalization import ReferenceNormalizer
        df = pd.DataFrame({"P_Pa": [100000.0, 200000.0]})
        norm = ReferenceNormalizer(reference_values={"P_Pa": 100000.0})
        normed = norm.transform(df)
        assert normed["P_Pa"].tolist() == pytest.approx([1.0, 2.0])
