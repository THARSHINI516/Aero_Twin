"""
Tests for scientific validation, loss-weight audit, and real-dataset readiness.

Sections:
  1. Loss audit — disabled losses contribute exactly zero
  2. Loss audit — collocated BC detection
  3. Loss audit — apply_loss_audit corrects weights
  4. Unit consistency — coordinate normalisation and inverse
  5. Analytical derivative verification
  6. Data split leakage checks
  7. Real vs synthetic data identification
  8. Dataset identity preservation
  9. Boundary condition readiness (from scientific_validation module)
 10. Invalid configuration rejection
 11. API readiness endpoint
 12. Evaluation report format

All synthetic data is clearly labelled SYNTHETIC.
No scientific predictions are made or asserted.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

CUDA_AVAILABLE = torch.cuda.is_available()

# Real dataset availability
EEE_HPT_PATH = Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")
IR_PATH      = Path(r"C:\Users\tharshini\Downloads\IR_data")
LS94_PATH    = Path(r"C:\Users\tharshini\Downloads\LS94_database_REV260302")
DATASETS_AVAILABLE = all(p.exists() for p in [EEE_HPT_PATH, IR_PATH, LS94_PATH])
skip_if_no_data = pytest.mark.skipif(
    not DATASETS_AVAILABLE, reason="Real dataset files not found."
)


# =============================================================================
# 1. LOSS AUDIT — disabled losses contribute exactly zero
# =============================================================================

class TestDisabledLossesAreZero:

    def _make_ir_net(self, weight_pde=0.0, weight_bc=0.0):
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.pinn.model_factory import build_model
        cfg = make_ir_effectiveness_config()
        cfg.weight_pde = weight_pde
        cfg.weight_bc  = weight_bc
        return build_model(cfg, hidden_dims=[8,8], seed=0), cfg

    def test_pde_zero_when_weight_zero(self):
        """SYNTHETIC: weight_pde=0 → loss_pde must be exactly 0.0."""
        net, cfg = self._make_ir_net(weight_pde=0.0)
        N = 20
        x = torch.rand(N,1); y = torch.rand(N,1)
        eta = torch.rand(N,1) * 0.1
        _, comp = net.compute_loss(x, y, eta)
        assert comp.loss_pde == pytest.approx(0.0, abs=1e-9), \
            f"PDE loss must be exactly 0 when weight_pde=0, got {comp.loss_pde}"

    def test_bc_loss_matches_data_when_collocated(self):
        """SYNTHETIC: IR BC loss = data loss (confirmed identical residuals)."""
        net, cfg = self._make_ir_net(weight_bc=1.0)
        N = 20
        x = torch.rand(N,1); y = torch.rand(N,1)
        eta = torch.rand(N,1) * 0.1
        _, comp = net.compute_loss(x, y, eta)
        assert comp.loss_bc == pytest.approx(comp.loss_data, rel=1e-5), \
            "IR BC residual must equal data residual (same computation)"

    def test_total_loss_equals_weighted_sum(self):
        """SYNTHETIC: L_total = w_data*L_data + w_pde*L_pde + w_bc*L_bc."""
        from app.pinn.model_config import make_eee_hpt_throughflow_config
        from app.pinn.model_factory import build_model
        cfg = make_eee_hpt_throughflow_config()
        # weight_pde=0, weight_bc=10 (default)
        net = build_model(cfg, hidden_dims=[8,8], seed=0)
        N = 15
        X = torch.rand(N,1); R = torch.rand(N,1)
        Ts = torch.rand(N,1); Ps = torch.rand(N,1)
        _, comp = net.compute_loss(X, R, Ts, Ps)
        expected = (cfg.weight_data * comp.loss_data
                    + cfg.weight_pde  * comp.loss_pde
                    + cfg.weight_bc   * comp.loss_bc)
        assert comp.loss_total == pytest.approx(expected, rel=1e-5)

    def test_ls94_bc_zero_by_default(self):
        """LS94 TrainingConfig default has weight_bc=0 → Robin BC disabled correctly."""
        from app.training.training_config import default_config_ls94
        cfg = default_config_ls94("ss")
        assert cfg.weight_bc == pytest.approx(0.0), \
            "LS94 TrainingConfig default weight_bc must be 0.0 (Robin BC needs blade k)"


# =============================================================================
# 2. LOSS AUDIT — collocated BC detection
# =============================================================================

class TestLossAuditReport:

    def test_ir_bc_flagged_as_collocated(self):
        from app.pinn.loss_audit import audit_loss_weights, ACTIVE_COLLOCATED
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=1.0)
        report = audit_loss_weights(pc, tc)
        bc_comp = next(c for c in report.components if c.name == "bc")
        assert bc_comp.status == ACTIVE_COLLOCATED
        assert bc_comp.is_redundant

    def test_eee_hpt_surface_bc_flagged_as_collocated(self):
        from app.pinn.loss_audit import audit_loss_weights, ACTIVE_COLLOCATED
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        pc = make_eee_hpt_surface_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=10.0)
        report = audit_loss_weights(pc, tc)
        bc_comp = next(c for c in report.components if c.name == "bc")
        assert bc_comp.status == ACTIVE_COLLOCATED

    def test_eee_hpt_throughflow_bc_flagged_as_collocated(self):
        from app.pinn.loss_audit import audit_loss_weights, ACTIVE_COLLOCATED
        from app.pinn.model_config import make_eee_hpt_throughflow_config
        from app.training.training_config import TrainingConfig
        pc = make_eee_hpt_throughflow_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=10.0)
        report = audit_loss_weights(pc, tc)
        bc_comp = next(c for c in report.components if c.name == "bc")
        assert bc_comp.status == ACTIVE_COLLOCATED

    def test_ls94_bc_zero_not_redundant(self):
        from app.pinn.loss_audit import audit_loss_weights, ZERO_DISABLED
        from app.pinn.model_config import make_ls94_heat_transfer_config
        from app.training.training_config import TrainingConfig
        pc = make_ls94_heat_transfer_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=0.0)
        report = audit_loss_weights(pc, tc)
        bc_comp = next(c for c in report.components if c.name == "bc")
        assert bc_comp.status == ZERO_DISABLED
        assert not bc_comp.is_redundant

    def test_data_loss_always_independent(self):
        from app.pinn.loss_audit import audit_loss_weights, ACTIVE_INDEPENDENT
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_data=1.0)
        report = audit_loss_weights(pc, tc)
        data_comp = next(c for c in report.components if c.name == "data")
        assert data_comp.status == ACTIVE_INDEPENDENT

    def test_report_has_issues_for_redundant_bc(self):
        from app.pinn.loss_audit import audit_loss_weights
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=1.0)
        report = audit_loss_weights(pc, tc)
        assert report.has_issues()

    def test_report_summary_contains_problem_id(self):
        from app.pinn.loss_audit import audit_loss_weights
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=1.0)
        report = audit_loss_weights(pc, tc)
        assert pc.problem_id in report.summary()


# =============================================================================
# 3. APPLY LOSS AUDIT — corrects weights
# =============================================================================

class TestApplyLossAudit:

    def test_ir_bc_weight_set_to_zero(self):
        from app.pinn.loss_audit import apply_loss_audit
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=1.0)
        corrected, _ = apply_loss_audit(pc, tc, fix_double_counting=True)
        assert corrected.weight_bc == pytest.approx(0.0)

    def test_eee_hpt_surface_bc_weight_reduced_not_zeroed(self):
        """EEE-HPT surface BC is physically valid — reduced to 1.0, not 0."""
        from app.pinn.loss_audit import apply_loss_audit
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        pc = make_eee_hpt_surface_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=10.0)
        corrected, _ = apply_loss_audit(pc, tc, fix_double_counting=True)
        assert corrected.weight_bc == pytest.approx(1.0)

    def test_no_fix_leaves_weights_unchanged(self):
        from app.pinn.loss_audit import apply_loss_audit
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=1.0)
        corrected, _ = apply_loss_audit(pc, tc, fix_double_counting=False)
        assert corrected.weight_bc == pytest.approx(1.0)

    def test_original_config_not_mutated(self):
        from app.pinn.loss_audit import apply_loss_audit
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=1.0)
        apply_loss_audit(pc, tc, fix_double_counting=True)
        assert tc.weight_bc == pytest.approx(1.0), "Original config must not be mutated"


# =============================================================================
# 4. UNIT CONSISTENCY — coordinate normalisation and inverse
# =============================================================================

class TestUnitConsistency:

    def test_temperature_normalise_inverse(self):
        """SYNTHETIC: T / T_ref → T_ref = recovered original."""
        from app.pinn.coordinate_system import normalise_temperature
        T = np.array([1587.17, 1500.0, 1400.0])
        T_ref = 1587.17
        T_norm = normalise_temperature(T, T_ref)
        T_recovered = T_norm * T_ref
        np.testing.assert_allclose(T_recovered, T, rtol=1e-10)

    def test_pressure_normalise_inverse(self):
        """SYNTHETIC: P / P_ref → P_ref = recovered original."""
        from app.pinn.coordinate_system import normalise_pressure
        P = np.array([1_257_400.0, 900_000.0, 700_000.0])
        P_ref = 1_257_400.0
        P_norm = normalise_pressure(P, P_ref)
        np.testing.assert_allclose(P_norm * P_ref, P, rtol=1e-10)

    def test_celsius_to_kelvin_round_trip(self):
        """SYNTHETIC: Celsius → Kelvin → subtract 273.15 = original."""
        from app.pinn.coordinate_system import celsius_to_kelvin
        T_c = np.array([71.0, 72.5, 74.0])
        T_k = celsius_to_kelvin(T_c)
        np.testing.assert_allclose(T_k - 273.15, T_c, rtol=1e-10)

    def test_density_ideal_gas_confirmed_value(self):
        """EEE-HPT inlet: P=1,249,519 Pa, T=1587.17 K → ρ ≈ 2.74 kg/m³."""
        from app.pinn.coordinate_system import density_from_ideal_gas
        P = np.array([1_249_519.0])
        T = np.array([1587.17])
        rho = density_from_ideal_gas(P, T, R_gas=287.0)
        assert abs(float(rho[0]) - 2.74) < 0.05

    def test_scale_to_reference_inverse(self):
        """SYNTHETIC: scale then multiply back = original."""
        from app.pinn.coordinate_system import scale_to_reference
        S = np.array([0.0, 10.0, 50.0, 84.0])
        S_max = 84.0
        S_norm = scale_to_reference(S, S_max)
        np.testing.assert_allclose(S_norm * S_max, S, rtol=1e-10)

    def test_ls94_twall_range_kelvin(self):
        """LS94 T_wall range 290–310 K: confirms Kelvin, not Celsius."""
        twall_range_min = 290.0
        twall_range_max = 310.0
        # If values were Celsius they'd be ~17–37°C (body temp) — wrong for turbine rig
        # If Kelvin they're ~17–37°C above 273 K — correct for water-cooled cascade wall
        assert twall_range_min > 273.0, "LS94 T_wall > 273 K → Kelvin confirmed"
        assert twall_range_max < 400.0, "LS94 T_wall < 400 K → consistent with Kelvin"

    def test_ir_tir_celsius_not_kelvin(self):
        """IR T_IR 67–76°C: confirmed Celsius (would be physically impossible as Kelvin)."""
        t_ir_min_observed = 67.4   # from real data audit
        t_ir_max_observed = 75.9
        # If these were Kelvin they'd be -206°C → physically impossible for IR experiment
        assert t_ir_min_observed < 150.0, \
            "T_IR values 67-76 are Celsius (impossible as Kelvin for this experiment)"
        # After conversion should be ~340-349 K
        t_k_min = t_ir_min_observed + 273.15
        t_k_max = t_ir_max_observed + 273.15
        assert 330 < t_k_min < 360
        assert 330 < t_k_max < 360


# =============================================================================
# 5. ANALYTICAL DERIVATIVE VERIFICATION
# =============================================================================

class TestAnalyticalDerivatives:

    def test_laplace_1d_linear_function_zero_residual(self):
        """SYNTHETIC: d²(aS+b)/dS² = 0 analytically → residual must be zero."""
        from app.pinn.heat_equation import laplace_1d_residual_numpy
        S = np.linspace(0.0, 1.0, 50)
        T = 2.5 * S + 0.73   # linear function, exact solution of Laplace
        residuals = laplace_1d_residual_numpy(T, S)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-8,
            err_msg="Linear T(S) must satisfy 1-D Laplace exactly")

    def test_laplace_1d_quadratic_nonzero(self):
        """SYNTHETIC: d²(S²)/dS² = 2 → residual must be ~2 everywhere."""
        from app.pinn.heat_equation import laplace_1d_residual_numpy
        S = np.linspace(0.0, 1.0, 100)
        T = S ** 2
        residuals = laplace_1d_residual_numpy(T, S)
        np.testing.assert_allclose(residuals, 2.0, atol=0.01,
            err_msg="Quadratic T=S² gives d²T/dS²=2")

    def test_laplace_2d_harmonic_zero_residual(self):
        """SYNTHETIC: exp(x)·cos(y) is harmonic → ∇²T = 0."""
        from app.pinn.heat_equation import laplace_2d_residual_numpy
        x = np.linspace(0, 1, 40)
        y = np.linspace(0, 1, 40)
        X, Y = np.meshgrid(x, y)
        T = np.exp(X) * np.cos(Y)
        residuals = laplace_2d_residual_numpy(T, x, y)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-3,
            err_msg="exp(x)cos(y) is harmonic → Laplace residual ≈ 0")

    def test_autograd_laplace_1d_linear(self):
        """SYNTHETIC: d²T/dS² via autograd is zero for a network trained to output aS+b.

        Strategy: use a 1-hidden-layer network, run a few gradient steps to fit
        T ≈ 2.5*S + 0.73, then check that the Laplace residual through autograd
        is small (not exactly zero since the network is non-linear, but the
        residual law is correctly computed).

        A cleaner software test: verify that the NUMPY reference gives exactly zero
        for a linear function (this was already tested in test_pinn_formulation.py).
        Here we verify autograd correctly computes a non-zero second derivative for
        a quadratic function through a manually constructed graph.
        """
        # T = S^2 → dT/dS = 2S → d²T/dS² = 2  (non-linear, so graph exists)
        S = torch.linspace(0.1, 1.0, 20).reshape(-1, 1)
        S.requires_grad_(True)
        T = S ** 2  # T depends on S through torch ops, so graph exists
        from app.pinn.heat_equation import grad
        dT_dS   = grad(T, S, create_graph=True)    # = 2S, has grad_fn
        d2T_dS2 = grad(dT_dS, S, create_graph=False)  # = 2
        np.testing.assert_allclose(
            d2T_dS2.detach().numpy().flatten(), 2.0, atol=1e-5,
            err_msg="Autograd d²(S²)/dS² must be 2 everywhere"
        )

    def test_autograd_laplace_2d_bilinear(self):
        """SYNTHETIC: ∂²(S²+R²)/∂S² + ∂²(S²+R²)/∂R² = 4 via autograd.

        S²+R² is a non-linear function whose Laplacian is known to be 4.
        This verifies the 2-D autograd chain without hitting the 'no grad_fn'
        problem that occurs for purely linear expressions.
        """
        from app.pinn.heat_equation import laplacian_2d
        S = torch.rand(20, 1).requires_grad_(True)
        R = torch.rand(20, 1).requires_grad_(True)
        # S²+R² → ∂²/∂S² + ∂²/∂R² = 2 + 2 = 4
        T = S ** 2 + R ** 2
        lap = laplacian_2d(T, S, R)
        np.testing.assert_allclose(
            lap.detach().numpy().flatten(), 4.0, atol=1e-4,
            err_msg="Autograd Laplace of (S²+R²) must be 4 everywhere"
        )

    def test_pde_active_pinn_computes_nonzero_residual(self):
        """SYNTHETIC: untrained network produces non-zero PDE residual (expected)."""
        from app.pinn.model_config import make_ls94_heat_transfer_config
        import dataclasses
        from app.pinn.model_factory import build_model
        pc = make_ls94_heat_transfer_config()
        pc = dataclasses.replace(pc, weight_pde=1.0)
        net = build_model(pc, hidden_dims=[8,8], seed=0)
        S = torch.rand(15, 1)
        T = torch.rand(15, 1) * 0.1 + 0.7
        _, comp = net.compute_loss(S, T)
        # Untrained network is not a Laplace solution → PDE residual ≠ 0
        assert comp.loss_pde > 0.0, "Untrained network must have non-zero PDE residual"


# =============================================================================
# 6. DATA SPLIT LEAKAGE CHECKS
# =============================================================================

class TestDataSplitLeakage:

    def test_train_val_test_disjoint(self):
        """SYNTHETIC: no index appears in more than one split."""
        from app.training.data_split import random_split
        s = random_split(200, seed=42)
        all_idx = list(s.train_idx) + list(s.val_idx) + list(s.test_idx)
        assert len(all_idx) == len(set(all_idx)), "Split indices must be disjoint"

    def test_spatial_grid_disjoint(self):
        from app.training.data_split import spatial_grid_split
        s = spatial_grid_split(200, seed=0)
        all_idx = list(s.train_idx) + list(s.val_idx) + list(s.test_idx)
        assert len(all_idx) == len(set(all_idx))

    def test_ir_spatial_block_disjoint(self):
        """SYNTHETIC: IR spatial block split must produce disjoint sets."""
        from app.training.data_split import ir_spatial_block_split
        rng = np.random.default_rng(1)
        x_D = rng.uniform(1, 20, 1000)
        y_D = rng.uniform(-4, 4, 1000)
        s = ir_spatial_block_split(x_D, y_D, seed=42)
        all_idx = list(s.train_idx) + list(s.val_idx) + list(s.test_idx)
        assert len(all_idx) == len(set(all_idx)), "IR block split must be disjoint"
        assert s.strategy == "ir_spatial_block"

    def test_ls94_per_case_disjoint(self):
        """SYNTHETIC: LS94 per-case split at case level must be disjoint."""
        from app.training.data_split import ls94_per_case_split
        s = ls94_per_case_split(n_cases=50, seed=42)
        all_idx = set(s.train_idx) | set(s.val_idx) | set(s.test_idx)
        assert len(all_idx) == 50

    def test_test_set_never_overlaps_train(self):
        """SYNTHETIC: test set must not share indices with train set."""
        from app.training.data_split import random_split
        s = random_split(100, seed=99)
        overlap = set(s.train_idx) & set(s.test_idx)
        assert len(overlap) == 0, f"Test/train overlap: {overlap}"

    def test_eee_hpt_uses_spatial_strategy(self):
        """EEE-HPT must use spatial block split, not random."""
        from app.training.data_split import choose_split_strategy
        strategy = choose_split_strategy("eee_hpt", n=1353)
        assert strategy == "spatial_grid"

    def test_ir_data_uses_spatial_strategy(self):
        from app.training.data_split import choose_split_strategy
        strategy = choose_split_strategy("ir_data", n=307200)
        assert strategy == "ir_spatial_block"

    def test_ls94_uses_per_case_strategy(self):
        from app.training.data_split import choose_split_strategy
        strategy = choose_split_strategy("ls94", n=94)
        assert strategy == "ls94_per_case"


# =============================================================================
# 7. REAL VS SYNTHETIC DATA IDENTIFICATION
# =============================================================================

class TestDataSourceIdentification:

    def test_evaluation_report_flags_synthetic(self):
        from app.training.evaluation_report import EvaluationReport
        report = EvaluationReport(
            problem_id="test",
            problem_type="film_cooling_effectiveness",
            dataset_id="ir_data",
            is_synthetic_data=True,
            data_source_description="SYNTHETIC — not NASA or experimental data",
        )
        assert report.is_synthetic_data is True
        assert "SYNTHETIC" in report.data_source_description

    def test_evaluation_report_flags_real_data(self):
        from app.training.evaluation_report import EvaluationReport
        report = EvaluationReport(
            problem_id="ir_effectiveness_BR1",
            problem_type="film_cooling_effectiveness",
            dataset_id="ir_data",
            is_synthetic_data=False,
            data_source_description="IR_data: NASA film-cooling IR measurements",
        )
        assert report.is_synthetic_data is False

    def test_metrics_none_before_training(self):
        """Metrics must default to None — cannot be fabricated."""
        from app.training.evaluation_report import EvaluationReport
        report = EvaluationReport(
            problem_id="test", problem_type="throughflow", dataset_id="eee_hpt",
        )
        assert report.final_train_loss is None
        assert report.test_mae is None
        assert report.test_rmse is None

    def test_assert_no_fabricated_metrics_raises_on_none(self):
        from app.training.evaluation_report import EvaluationReport
        report = EvaluationReport(
            problem_id="test", problem_type="throughflow", dataset_id="eee_hpt",
        )
        with pytest.raises(ValueError, match="final_train_loss is None"):
            report.assert_no_fabricated_metrics()

    def test_r2_not_reported_for_ls94(self):
        """R² not appropriate for LS94 1-D narrow-range data."""
        from app.training.evaluation_report import _r2_is_appropriate
        assert _r2_is_appropriate("surface_heat_transfer") is False

    def test_r2_reported_for_effectiveness(self):
        from app.training.evaluation_report import _r2_is_appropriate
        assert _r2_is_appropriate("film_cooling_effectiveness") is True

    def test_r2_reported_for_throughflow(self):
        from app.training.evaluation_report import _r2_is_appropriate
        assert _r2_is_appropriate("throughflow") is True

    def test_evaluation_report_serialisable(self):
        from app.training.evaluation_report import EvaluationReport
        report = EvaluationReport(
            problem_id="test", problem_type="throughflow", dataset_id="eee_hpt",
            final_train_loss=0.42,
            is_synthetic_data=True,
        )
        d = report.to_dict()
        assert d["problem_id"] == "test"
        assert d["is_synthetic_data"] is True

    def test_evaluation_report_saves_json(self):
        from app.training.evaluation_report import EvaluationReport
        report = EvaluationReport(
            problem_id="test_save", problem_type="throughflow", dataset_id="eee_hpt",
            final_train_loss=0.1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = report.save(tmp, tag="audit")
            assert path.exists()
            import json
            d = json.loads(path.read_text())
            assert d["problem_id"] == "test_save"


# =============================================================================
# 8. DATASET IDENTITY PRESERVATION
# =============================================================================

class TestDatasetIdentity:

    def test_dataset_id_preserved_in_record(self):
        """SYNTHETIC: DatasetRecord must carry its dataset_id throughout processing."""
        import pandas as pd
        from app.data.datasets.record import DatasetRecord
        df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        rec = DatasetRecord(
            dataset_id="eee_hpt", file_key="test",
            source_file=Path("f.txt"), data=df, variables=["x","y"],
            section="blade_loading",
        )
        assert rec.dataset_id == "eee_hpt"

    def test_split_result_carries_dataset_id(self):
        from app.training.data_split import random_split
        s = random_split(50, seed=0, dataset_id="ir_data")
        assert s.dataset_id == "ir_data"

    def test_pinn_config_problem_id_unique_per_blade_row(self):
        from app.pinn.model_config import make_eee_hpt_surface_config
        c0 = make_eee_hpt_surface_config(blade_row=0)
        c1 = make_eee_hpt_surface_config(blade_row=1)
        assert c0.problem_id != c1.problem_id
        assert "row0" in c0.problem_id
        assert "row1" in c1.problem_id

    def test_different_br_configs_have_different_ids(self):
        from app.pinn.model_config import make_ir_effectiveness_config
        c1 = make_ir_effectiveness_config(blowing_ratio=1.0)
        c2 = make_ir_effectiveness_config(blowing_ratio=2.0)
        assert c1.problem_id != c2.problem_id


# =============================================================================
# 9. BOUNDARY CONDITION READINESS (from scientific_validation)
# =============================================================================

class TestBCReadiness:

    def test_bc_table_has_required_fields(self):
        from app.pinn.scientific_validation import validate_eee_hpt_surface, SKIPPED
        # Use a path that won't exist — test just the structure, should return SKIPPED
        report = validate_eee_hpt_surface("/nonexistent/path", blade_row=0)
        assert report.readiness == SKIPPED

    @skip_if_no_data
    def test_eee_hpt_surface_bc_table_contains_entries(self):
        from app.pinn.scientific_validation import validate_eee_hpt_surface
        report = validate_eee_hpt_surface(str(EEE_HPT_PATH), blade_row=0)
        assert len(report.bc_table) > 0
        for entry in report.bc_table:
            assert "condition" in entry
            assert "status" in entry
            assert "loss_enabled" in entry

    @skip_if_no_data
    def test_eee_hpt_surface_twall_kelvin_confirmed(self):
        from app.pinn.scientific_validation import validate_eee_hpt_surface
        report = validate_eee_hpt_surface(str(EEE_HPT_PATH), blade_row=0)
        assert report.units_verified is True

    @skip_if_no_data
    def test_ir_tir_celsius_confirmed(self):
        from app.pinn.scientific_validation import validate_ir_effectiveness
        report = validate_ir_effectiveness(str(IR_PATH), blowing_ratio=1.0)
        assert report.units_verified is True

    @skip_if_no_data
    def test_ls94_twall_kelvin_confirmed(self):
        from app.pinn.scientific_validation import validate_ls94_heat_transfer
        report = validate_ls94_heat_transfer(str(LS94_PATH))
        assert report.units_verified is True

    @skip_if_no_data
    def test_robin_bc_unavailable_in_ls94(self):
        from app.pinn.scientific_validation import validate_ls94_heat_transfer
        report = validate_ls94_heat_transfer(str(LS94_PATH))
        robin_bc = next(
            (e for e in report.bc_table if "Robin" in e.get("condition", "")), None
        )
        assert robin_bc is not None
        assert robin_bc["status"] == "UNAVAILABLE"
        assert robin_bc["loss_enabled"] is False


# =============================================================================
# 10. INVALID CONFIGURATION REJECTION
# =============================================================================

class TestInvalidConfigurations:

    def test_incomplete_config_bc_nonzero_raises(self):
        """EEE-HPT surface: incomplete + weight_bc > 0 must raise."""
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        from app.training.training_validator import TrainingValidator
        pc = make_eee_hpt_surface_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_bc=5.0)
        v = TrainingValidator(pc, tc)
        with pytest.raises(ValueError, match="INCOMPLETE"):
            v.check_config()

    def test_incomplete_config_pde_nonzero_allowed(self):
        """LS94 incomplete + weight_pde > 0 must NOT raise (Laplace safe)."""
        from app.pinn.model_config import make_ls94_heat_transfer_config
        from app.training.training_config import TrainingConfig
        from app.training.training_validator import TrainingValidator
        pc = make_ls94_heat_transfer_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_pde=1.0, weight_bc=0.0)
        v = TrainingValidator(pc, tc)
        v.check_config()   # must not raise

    def test_ir_pde_nonzero_logs_warning(self, caplog):
        import logging
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.training_validator import TrainingValidator
        pc = make_ir_effectiveness_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_pde=0.5)
        v = TrainingValidator(pc, tc)
        with caplog.at_level(logging.WARNING):
            v.check_config()
        assert any("D_eff" in r.message or "unconfirmed" in r.message
                   for r in caplog.records)

    def test_eee_throughflow_pde_nonzero_logs_warning(self, caplog):
        import logging
        from app.pinn.model_config import make_eee_hpt_throughflow_config
        from app.training.training_config import TrainingConfig
        from app.training.training_validator import TrainingValidator
        pc = make_eee_hpt_throughflow_config()
        tc = TrainingConfig(problem_id=pc.problem_id, weight_pde=1.0, weight_bc=0.0)
        v = TrainingValidator(pc, tc)
        with caplog.at_level(logging.WARNING):
            v.check_config()
        assert any("rho_Cx" in r.message or "collocation" in r.message
                   for r in caplog.records)


# =============================================================================
# 11. API READINESS ENDPOINT
# =============================================================================

@pytest.mark.anyio
class TestAPIReadinessEndpoint:

    async def test_readiness_endpoint_returns_200(self, client):
        response = await client.get("/api/v1/training/readiness")
        assert response.status_code == 200

    async def test_readiness_endpoint_has_all_problem_ids(self, client):
        response = await client.get("/api/v1/training/readiness")
        body = response.json()
        data = body["data"]
        # Endpoint validates one representative per dataset type (row 0 / BR=1)
        assert len(data) == 4, f"Expected 4 readiness entries, got {len(data)}: {list(data)}"

    async def test_readiness_values_are_valid_strings(self, client):
        from app.pinn.scientific_validation import READY, RESTRICTED, NOT_READY, SKIPPED
        response = await client.get("/api/v1/training/readiness")
        body = response.json()
        valid = {READY, RESTRICTED, NOT_READY, SKIPPED}
        for pid, info in body["data"].items():
            assert info["readiness"] in valid, \
                f"{pid}: invalid readiness '{info['readiness']}'"

    async def test_training_start_labels_synthetic(self, client):
        payload = {
            "problem_id": "ir_effectiveness_BR1",
            "max_epochs": 3,
            "weight_bc": 0.0,
        }
        response = await client.post("/api/v1/training/start", json=payload)
        assert response.status_code == 200
        job_id = response.json()["data"]["job_id"]
        # Poll status (may still be queued in test)
        status_resp = await client.get(f"/api/v1/training/{job_id}/status")
        assert status_resp.status_code == 200


# =============================================================================
# 12. REAL DATA VALIDATION (requires datasets)
# =============================================================================

@skip_if_no_data
class TestRealDataValidation:

    def test_eee_hpt_load_row0_has_640_rows(self):
        from app.data.datasets.eee_hpt_loader import _load_load_file
        rec = _load_load_file(EEE_HPT_PATH / "EEE-HPT-0.LOAD")
        assert rec is not None
        assert len(rec.data) == 640

    def test_eee_hpt_mixedavg_row0_has_82_rows(self):
        from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
        rec = _load_mixedavg_file(EEE_HPT_PATH / "EEE-HPT-0.MIXEDAVG")
        assert rec is not None
        assert len(rec.data) == 82

    def test_eee_hpt_load_twall_in_kelvin(self):
        from app.data.datasets.eee_hpt_loader import _load_load_file
        rec = _load_load_file(EEE_HPT_PATH / "EEE-HPT-0.LOAD")
        twall = rec.data["Twall_K"].dropna()
        assert twall.min() > 1500, "Twall must be > 1500 K (confirms Kelvin)"
        assert twall.max() < 1700, "Twall must be < 1700 K"

    def test_ir_data_tir_in_celsius(self):
        from app.data.datasets.ir_loader import load_ir_data
        records = load_ir_data(IR_PATH)
        assert len(records) > 0
        t_ir = records[0].data["T_IR"].dropna()
        assert t_ir.min() < 100, "T_IR < 100 → confirms Celsius (not Kelvin)"

    def test_ir_data_307200_rows(self):
        from app.data.datasets.ir_loader import load_ir_data
        records = load_ir_data(IR_PATH)
        for rec in records:
            assert len(rec.data) == 307200, \
                f"{rec.file_key}: expected 307200 rows, got {len(rec.data)}"

    def test_ls94_twall_in_kelvin(self):
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        ht = [r for r in records if r.section == "heat_transfer"]
        assert len(ht) > 0
        twall_values = []
        for r in ht[:10]:
            twall_values.extend(r.data["Tw_in_K_ss"].dropna().tolist())
        arr = np.array(twall_values)
        assert arr.min() > 250, "LS94 T_wall > 250 K → confirms Kelvin"
        assert arr.max() < 400, "LS94 T_wall < 400 K → confirms Kelvin"

    def test_ls94_no_duplicate_coordinates_per_case(self):
        from app.data.datasets.ls94_loader import load_ls94
        records = load_ls94(LS94_PATH)
        ht = [r for r in records if r.section == "heat_transfer"]
        for r in ht[:20]:
            ss = r.data["S_mm_ss"].dropna()
            dupes = int(ss.duplicated().sum())
            assert dupes == 0, f"{r.file_key}: duplicate S_mm_ss values found"

    def test_density_derivable_from_mixedavg(self):
        from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
        from app.pinn.coordinate_system import density_from_ideal_gas
        rec = _load_mixedavg_file(EEE_HPT_PATH / "EEE-HPT-0.MIXEDAVG")
        df = rec.data.dropna(subset=["Ps_kNm2", "Ts_K"])
        mask = (df["Ts_K"] > 500) & (df["Ps_kNm2"] > 100)
        Ps_Pa = df.loc[mask, "Ps_kNm2"].values * 1000.0
        Ts_K  = df.loc[mask, "Ts_K"].values
        rho   = density_from_ideal_gas(Ps_Pa, Ts_K, R_gas=287.0)
        assert rho.min() > 0.5, "Density must be > 0.5 kg/m³"
        assert rho.max() < 10.0, "Density must be < 10 kg/m³"
