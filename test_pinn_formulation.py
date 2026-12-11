"""
Unit tests for the AeroTwin PINN mathematical formulation.

All tests use:
  - Known analytical solutions or synthetically generated data,
    clearly labelled as SYNTHETIC.
  - NumPy-only implementations (no PyTorch required for these tests),
    so they run in any environment with just numpy and scipy.
  - Physical values confirmed from dataset files (EEE-HPT.json, INOUT,
    LS94 headers) where applicable.

Tests are grouped by module:
  1. Coordinate system: unit conversions, non-dimensionalisation, density
  2. Heat equation: PDE residuals verified against analytical solutions
  3. Boundary conditions: Dirichlet, Neumann, Robin residuals
  4. Physics loss: data, PDE, BC, and total loss calculations
  5. Model config: completeness checks, confirmed property values
  6. Problem definition: readiness reports, training data extraction
  7. EEE-HPT LOAD loader: column parsing
  8. EEE-HPT MIXEDAVG loader: block parsing
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

# ── Helpers ───────────────────────────────────────────────────────────────────

SYNTHETIC = "SYNTHETIC"   # label for all synthetic test data


# =============================================================================
# 1. COORDINATE SYSTEM TESTS
# =============================================================================

class TestCelsiusToKelvin:
    """T_K = T_celsius + 273.15 — required for IR_data (confirmed range 71-74°C)."""

    def test_known_conversion(self):
        from app.pinn.coordinate_system import celsius_to_kelvin
        result = celsius_to_kelvin(np.array([0.0, 100.0, -273.15]))
        np.testing.assert_allclose(result, [273.15, 373.15, 0.0], atol=1e-10)

    def test_ir_data_range(self):
        """IR_data T_IR range 71–74°C → 344.15–347.15 K."""
        from app.pinn.coordinate_system import celsius_to_kelvin
        t_c = np.array([71.0, 72.0, 73.0, 74.0])
        t_k = celsius_to_kelvin(t_c)
        assert np.all(t_k >= 344.0)
        assert np.all(t_k <= 348.0)

    def test_array_shape_preserved(self):
        from app.pinn.coordinate_system import celsius_to_kelvin
        arr = np.zeros((5, 3))
        assert celsius_to_kelvin(arr).shape == (5, 3)


class TestDensityIdealGas:
    """rho = P / (R * T) — R=287.0 confirmed from EEE-HPT.json."""

    def test_eee_hpt_inlet_condition(self):
        """At EEE-HPT inlet: P0=1,257,400 Pa, T0=1587.17 K, rho_ref=2.706 kg/m³."""
        from app.pinn.coordinate_system import density_from_ideal_gas
        # Use static values from MIXEDAVG: Ps ≈ 1,249,519 Pa, Ts ≈ 1587 K
        # (rho_ref=2.706 from INOUT file uses slightly different conditions)
        P_Pa = np.array([1_249_519.0])
        T_K  = np.array([1587.17])
        rho  = density_from_ideal_gas(P_Pa, T_K, R_gas=287.0)
        # Expected: 1,249,519 / (287.0 × 1587.17) ≈ 2.74 kg/m³
        assert abs(float(rho[0]) - 2.74) < 0.05

    def test_known_analytical_value(self):
        """SYNTHETIC: at P=287 Pa, T=1 K → rho=1.0 kg/m³."""
        from app.pinn.coordinate_system import density_from_ideal_gas
        P = np.array([287.0])
        T = np.array([1.0])
        rho = density_from_ideal_gas(P, T, R_gas=287.0)
        np.testing.assert_allclose(rho, [1.0], rtol=1e-12)

    def test_raises_on_zero_temperature(self):
        from app.pinn.coordinate_system import density_from_ideal_gas
        with pytest.raises(ValueError, match="strictly positive"):
            density_from_ideal_gas(np.array([1e5]), np.array([0.0]))

    def test_raises_on_negative_temperature(self):
        from app.pinn.coordinate_system import density_from_ideal_gas
        with pytest.raises(ValueError):
            density_from_ideal_gas(np.array([1e5]), np.array([-100.0]))

    def test_raises_on_zero_R(self):
        from app.pinn.coordinate_system import density_from_ideal_gas
        with pytest.raises(ValueError, match="R_gas must be positive"):
            density_from_ideal_gas(np.array([1e5]), np.array([300.0]), R_gas=0.0)

    def test_vectorised(self):
        """SYNTHETIC: array input returns array output of same shape."""
        from app.pinn.coordinate_system import density_from_ideal_gas
        P = np.ones(100) * 287.0
        T = np.ones(100) * 1.0
        rho = density_from_ideal_gas(P, T, R_gas=287.0)
        assert rho.shape == (100,)
        np.testing.assert_allclose(rho, 1.0, rtol=1e-12)


class TestNonDimensionalisation:
    def test_scale_to_reference(self):
        from app.pinn.coordinate_system import scale_to_reference
        coords = np.array([0.0, 10.0, 20.0, 30.0])
        result = scale_to_reference(coords, reference_length=30.0)
        np.testing.assert_allclose(result, [0.0, 1/3, 2/3, 1.0], rtol=1e-10)

    def test_scale_raises_on_zero_ref(self):
        from app.pinn.coordinate_system import scale_to_reference
        with pytest.raises(ValueError):
            scale_to_reference(np.ones(5), 0.0)

    def test_normalise_temperature(self):
        """SYNTHETIC: T/T_ref with T_ref = 1587.17 K (EEE-HPT confirmed)."""
        from app.pinn.coordinate_system import normalise_temperature
        T = np.array([1587.17, 793.585])
        norm = normalise_temperature(T, T_ref=1587.17)
        np.testing.assert_allclose(norm, [1.0, 0.5], rtol=1e-10)

    def test_normalise_pressure(self):
        """SYNTHETIC: P/P_ref with P_ref = 1,257,400 Pa (EEE-HPT confirmed)."""
        from app.pinn.coordinate_system import normalise_pressure
        P = np.array([1_257_400.0, 628_700.0])
        norm = normalise_pressure(P, P_ref=1_257_400.0)
        np.testing.assert_allclose(norm, [1.0, 0.5], rtol=1e-10)

    def test_normalise_temperature_raises_on_zero_ref(self):
        from app.pinn.coordinate_system import normalise_temperature
        with pytest.raises(ValueError):
            normalise_temperature(np.array([300.0]), T_ref=0.0)


# =============================================================================
# 2. HEAT EQUATION PDE RESIDUAL TESTS (NumPy, no PyTorch needed)
# =============================================================================

class TestLaplace1DResidualNumpy:
    """Config D: d²T/dS² = 0.  Verified against linear T(S) = a·S + b (exact solution)."""

    def test_linear_solution_has_zero_residual(self):
        """SYNTHETIC: T = 2·S + 5 is an exact solution of d²T/dS² = 0."""
        from app.pinn.heat_equation import laplace_1d_residual_numpy
        S = np.linspace(0.0, 100.0, 50)
        T = 2.0 * S + 5.0   # linear → d²T/dS² = 0
        residuals = laplace_1d_residual_numpy(T, S)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-8)

    def test_quadratic_solution_has_nonzero_residual(self):
        """SYNTHETIC: T = S² gives d²T/dS² = 2 ≠ 0 → non-zero residual."""
        from app.pinn.heat_equation import laplace_1d_residual_numpy
        S = np.linspace(0.0, 10.0, 50)
        T = S ** 2
        residuals = laplace_1d_residual_numpy(T, S)
        # d²(S²)/dS² = 2 everywhere
        np.testing.assert_allclose(residuals, 2.0, atol=1e-4)

    def test_returns_n_minus_2_points(self):
        """Interior points only → (N-2,) output."""
        from app.pinn.heat_equation import laplace_1d_residual_numpy
        S = np.linspace(0.0, 1.0, 10)
        T = np.zeros(10)
        r = laplace_1d_residual_numpy(T, S)
        assert r.shape == (8,)

    def test_non_uniform_spacing(self):
        """SYNTHETIC: non-uniform S, T linear → still zero residual."""
        from app.pinn.heat_equation import laplace_1d_residual_numpy
        S = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
        T = 3.0 * S + 7.0
        residuals = laplace_1d_residual_numpy(T, S)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-8)


class TestLaplace2DResidualNumpy:
    """Config A/B: ∂²T/∂x² + ∂²T/∂y² = 0.  Verified against bilinear T(x,y) = ax+by+c."""

    def test_bilinear_solution_zero_residual(self):
        """SYNTHETIC: T = 3x + 2y + 1 is exact solution of Laplace → residual = 0."""
        from app.pinn.heat_equation import laplace_2d_residual_numpy
        x = np.linspace(0.0, 1.0, 20)
        y = np.linspace(0.0, 1.0, 15)
        X, Y = np.meshgrid(x, y)
        T = 3.0 * X + 2.0 * Y + 1.0
        residuals = laplace_2d_residual_numpy(T, x, y)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-10)

    def test_nonlinear_field_nonzero_residual(self):
        """SYNTHETIC: T = x²+y² gives Laplacian = 4 ≠ 0."""
        from app.pinn.heat_equation import laplace_2d_residual_numpy
        x = np.linspace(0.0, 1.0, 30)
        y = np.linspace(0.0, 1.0, 30)
        X, Y = np.meshgrid(x, y)
        T = X ** 2 + Y ** 2
        residuals = laplace_2d_residual_numpy(T, x, y)
        # d²(x²+y²)/dx² + d²(x²+y²)/dy² = 2 + 2 = 4
        np.testing.assert_allclose(residuals, 4.0, atol=1e-3)

    def test_output_shape(self):
        """SYNTHETIC: interior points = (Ny-2, Nx-2)."""
        from app.pinn.heat_equation import laplace_2d_residual_numpy
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 8)
        T = np.zeros((8, 10))
        r = laplace_2d_residual_numpy(T, x, y)
        assert r.shape == (6, 8)

    def test_harmonic_function_zero_residual(self):
        """SYNTHETIC: T = exp(x)·cos(y) is a known harmonic function (∇²T=0)."""
        from app.pinn.heat_equation import laplace_2d_residual_numpy
        x = np.linspace(0.0, 1.0, 50)
        y = np.linspace(0.0, 1.0, 50)
        X, Y = np.meshgrid(x, y)
        T = np.exp(X) * np.cos(Y)
        residuals = laplace_2d_residual_numpy(T, x, y)
        # Tolerance is loose because FD is second-order
        np.testing.assert_allclose(residuals, 0.0, atol=5e-4)


# =============================================================================
# 3. BOUNDARY CONDITION TESTS
# =============================================================================

class TestBoundaryConditionNumpy:
    """Test BC residual functions using NumPy (no PyTorch needed)."""

    def test_celsius_to_kelvin_bc(self):
        """IR_data: T_IR = 72.0°C → T_K = 345.15 K."""
        from app.pinn.boundary_conditions import convert_T_IR_to_kelvin
        result = convert_T_IR_to_kelvin(np.array([72.0]))
        np.testing.assert_allclose(result, [345.15], atol=1e-10)

    def test_robin_bc_satisfied(self):
        """SYNTHETIC: Robin BC is zero when -k·dT/dS = h·(T_ref - T)."""
        from app.pinn.boundary_conditions import robin_convection_residual_numpy
        # At balance: sign·k·dTdn = h·(T_ref - T)
        # Let T=300, T_ref=400, h=100, k=20, sign=-1
        # dTdn should equal h·(T_ref - T) / (-k) = 100*(400-300)/(-20) = -500
        T        = np.array([300.0])
        h        = np.array([100.0])
        T_ref    = 400.0
        k        = 20.0
        dT_dn    = np.array([-500.0])    # exact balance
        residual = robin_convection_residual_numpy(T, h, T_ref, k, dT_dn, sign=-1.0)
        np.testing.assert_allclose(residual, [0.0], atol=1e-10)

    def test_robin_bc_nonzero_when_unbalanced(self):
        """SYNTHETIC: Robin residual ≠ 0 when gradient does not match."""
        from app.pinn.boundary_conditions import robin_convection_residual_numpy
        T     = np.array([300.0])
        h     = np.array([100.0])
        dT_dn = np.array([0.0])         # wrong gradient
        r = robin_convection_residual_numpy(T, h, T_reference=400.0, k=20.0, dT_dn=dT_dn, sign=-1.0)
        assert float(r[0]) != 0.0

    def test_dirichlet_bc_zero_at_exact_match(self):
        """SYNTHETIC: Dirichlet residual = 0 when T_pred == T_data."""
        T_pred = np.array([1587.17, 1500.0, 1400.0])
        T_data = np.array([1587.17, 1500.0, 1400.0])
        residual = T_pred - T_data
        np.testing.assert_allclose(residual, 0.0, atol=1e-10)

    def test_dirichlet_bc_nonzero_at_mismatch(self):
        """SYNTHETIC: Dirichlet residual ≠ 0 when prediction differs."""
        T_pred = np.array([1600.0])
        T_data = np.array([1587.17])
        r = T_pred - T_data
        assert float(r[0]) == pytest.approx(12.83, abs=1e-6)


# =============================================================================
# 4. PHYSICS LOSS TESTS (NumPy only)
# =============================================================================

class TestPhysicsLossNumpy:
    """Test loss functions using the NumPy implementations in physics_loss.py."""

    def test_data_loss_perfect_prediction(self):
        """SYNTHETIC: data loss = 0 when prediction matches data exactly."""
        from app.pinn.physics_loss import data_loss_numpy
        T_pred = np.array([1.0, 2.0, 3.0])
        T_data = np.array([1.0, 2.0, 3.0])
        assert data_loss_numpy(T_pred, T_data) == pytest.approx(0.0)

    def test_data_loss_known_value(self):
        """SYNTHETIC: MSE of [1,0] - [0,0] = 0.5."""
        from app.pinn.physics_loss import data_loss_numpy
        T_pred = np.array([1.0, 0.0])
        T_data = np.array([0.0, 0.0])
        assert data_loss_numpy(T_pred, T_data) == pytest.approx(0.5)

    def test_pde_loss_zero_for_exact_pde(self):
        """SYNTHETIC: PDE loss = 0 when residuals are all zero."""
        from app.pinn.physics_loss import pde_loss_numpy
        residuals = np.zeros(50)
        assert pde_loss_numpy(residuals) == pytest.approx(0.0)

    def test_pde_loss_nonzero_for_nonzero_residuals(self):
        """SYNTHETIC: PDE loss = 1.0 for constant residual = 1.0."""
        from app.pinn.physics_loss import pde_loss_numpy
        residuals = np.ones(100)
        assert pde_loss_numpy(residuals) == pytest.approx(1.0)

    def test_bc_loss_zero(self):
        """SYNTHETIC: BC loss = 0 when BC residuals are all zero."""
        from app.pinn.physics_loss import bc_loss_numpy
        assert bc_loss_numpy(np.zeros(20)) == pytest.approx(0.0)

    def test_total_loss_weights(self):
        """SYNTHETIC: total = w_data·L_data + w_pde·L_pde + w_bc·L_bc."""
        from app.pinn.physics_loss import total_loss_numpy
        T_pred = np.ones(10)
        T_data = np.zeros(10)             # data loss = 1.0
        pde_res = np.zeros(10)            # pde loss = 0
        bc_res  = np.ones(5) * 0.5        # bc loss = 0.25
        total, comp = total_loss_numpy(
            T_pred, T_data, pde_res, bc_res,
            weight_data=1.0, weight_pde=1.0, weight_bc=10.0
        )
        # 1.0·1.0 + 1.0·0.0 + 10.0·0.25 = 3.5
        assert total == pytest.approx(3.5, abs=1e-10)
        assert comp.loss_data == pytest.approx(1.0)
        assert comp.loss_pde  == pytest.approx(0.0)
        assert comp.loss_bc   == pytest.approx(0.25)
        assert comp.loss_ic   == pytest.approx(0.0)

    def test_loss_components_to_dict(self):
        """SYNTHETIC: LossComponents.to_dict() returns all expected keys."""
        from app.pinn.physics_loss import LossComponents
        comp = LossComponents(
            loss_data=0.1, loss_pde=0.2, loss_bc=0.3, loss_ic=0.0, loss_total=0.6
        )
        d = comp.to_dict()
        for key in ("loss_data", "loss_pde", "loss_bc", "loss_ic", "loss_total"):
            assert key in d

    def test_total_loss_symmetry(self):
        """SYNTHETIC: Swapping prediction and data gives same loss (MSE is symmetric)."""
        from app.pinn.physics_loss import data_loss_numpy
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        assert data_loss_numpy(a, b) == pytest.approx(data_loss_numpy(b, a))


# =============================================================================
# 5. MODEL CONFIG TESTS
# =============================================================================

class TestGasProperties:
    """Confirmed gas properties from EEE-HPT.json and INOUT files."""

    def test_eee_hpt_R_confirmed(self):
        from app.pinn.model_config import GasProperties, PropertyStatus
        R_prop = GasProperties.EEE_HPT_GAS["R"]
        assert R_prop.value == pytest.approx(287.0)
        assert R_prop.status == PropertyStatus.CONFIRMED

    def test_eee_hpt_gamma_confirmed(self):
        from app.pinn.model_config import GasProperties, PropertyStatus
        g = GasProperties.EEE_HPT_GAS["gamma_inlet"]
        assert g.value == pytest.approx(1.3083)
        assert g.status == PropertyStatus.CONFIRMED

    def test_eee_hpt_Cp_confirmed(self):
        from app.pinn.model_config import GasProperties, PropertyStatus
        cp = GasProperties.EEE_HPT_GAS["Cp"]
        assert cp.value == pytest.approx(1217.9)
        assert cp.status == PropertyStatus.CONFIRMED

    def test_eee_hpt_prandtl_confirmed(self):
        from app.pinn.model_config import GasProperties, PropertyStatus
        pr = GasProperties.EEE_HPT_GAS["Pr_laminar"]
        assert pr.value == pytest.approx(0.70)
        assert pr.status == PropertyStatus.CONFIRMED

    def test_ls94_gas_assumed(self):
        from app.pinn.model_config import GasProperties, PropertyStatus
        R_air = GasProperties.LS94_AIR["R"]
        assert R_air.status == PropertyStatus.ASSUMED
        assert R_air.value == pytest.approx(287.0)

    def test_blade_material_required(self):
        from app.pinn.model_config import BladeMaterialProperties, PropertyStatus
        k = BladeMaterialProperties.UNKNOWN["k"]
        assert k.status == PropertyStatus.REQUIRED
        assert k.value is None

    def test_required_property_raises_on_evaluate(self):
        from app.pinn.model_config import BladeMaterialProperties
        k = BladeMaterialProperties.UNKNOWN["k"]
        with pytest.raises(ValueError, match="REQUIRED"):
            k.evaluate()

    def test_confirmed_property_evaluates(self):
        from app.pinn.model_config import GasProperties
        R = GasProperties.EEE_HPT_GAS["R"]
        val = R.evaluate()
        assert float(val[0]) == pytest.approx(287.0)


class TestPINNConfig:
    def test_eee_hpt_surface_incomplete(self):
        """EEE-HPT surface config is incomplete because blade k is missing."""
        from app.pinn.model_config import make_eee_hpt_surface_config
        cfg = make_eee_hpt_surface_config(blade_row=0)
        assert cfg.incomplete is True
        assert len(cfg.missing_properties) > 0

    def test_eee_hpt_throughflow_complete(self):
        """EEE-HPT throughflow needs no blade material → should be complete."""
        from app.pinn.model_config import make_eee_hpt_throughflow_config
        cfg = make_eee_hpt_throughflow_config(blade_row=0)
        assert cfg.incomplete is False

    def test_ir_config_complete(self):
        """IR effectiveness config has no REQUIRED properties → complete."""
        from app.pinn.model_config import make_ir_effectiveness_config
        cfg = make_ir_effectiveness_config(blowing_ratio=1.0)
        assert cfg.incomplete is False

    def test_ls94_config_incomplete(self):
        """LS94 config requires blade k → incomplete."""
        from app.pinn.model_config import make_ls94_heat_transfer_config
        cfg = make_ls94_heat_transfer_config()
        assert cfg.incomplete is True

    def test_assert_complete_raises(self):
        from app.pinn.model_config import make_eee_hpt_surface_config
        cfg = make_eee_hpt_surface_config()
        with pytest.raises(ValueError, match="REQUIRED"):
            cfg.assert_complete()

    def test_confirmed_bcs_in_eee_hpt_surface(self):
        from app.pinn.model_config import make_eee_hpt_surface_config
        cfg = make_eee_hpt_surface_config()
        assert cfg.boundary_conditions["T0_K"] == pytest.approx(1587.17)
        assert cfg.boundary_conditions["P0_Pa"] == pytest.approx(1_257_400.0)
        assert cfg.boundary_conditions["wall_heat_flux"] == pytest.approx(0.0)

    def test_weight_ic_zero_for_all_configs(self):
        """All configs must have weight_ic=0 (steady-state confirmed)."""
        from app.pinn.model_config import (
            make_eee_hpt_surface_config,
            make_eee_hpt_throughflow_config,
            make_ir_effectiveness_config,
            make_ls94_heat_transfer_config,
        )
        for cfg in [
            make_eee_hpt_surface_config(),
            make_eee_hpt_throughflow_config(),
            make_ir_effectiveness_config(),
            make_ls94_heat_transfer_config(),
        ]:
            assert cfg.weight_ic == pytest.approx(0.0), \
                f"weight_ic must be 0 for {cfg.problem_id}"


# =============================================================================
# 6. PROBLEM DEFINITION TESTS
# =============================================================================

class TestProblemDefinition:
    def test_build_all_problems_returns_correct_count(self):
        """Should build 4 surface + 4 throughflow + 2 IR + 1 LS94 = 11 problems."""
        from app.pinn.problem_definition import build_all_problems
        problems = build_all_problems()
        assert len(problems) == 11

    def test_all_problems_have_readiness_report(self):
        from app.pinn.problem_definition import get_all_readiness_reports
        reports = get_all_readiness_reports()
        for r in reports:
            assert hasattr(r, "ready_for_training")
            assert hasattr(r, "pde_equation")
            assert r.pde_equation != ""

    def test_eee_hpt_throughflow_is_ready(self):
        """Throughflow has no missing material properties → ready."""
        from app.pinn.problem_definition import EEEHPTThroughflowProblem
        from app.pinn.model_config import make_eee_hpt_throughflow_config
        from app.pinn.coordinate_system import EEE_HPT_THROUGHFLOW
        p = EEEHPTThroughflowProblem(
            config=make_eee_hpt_throughflow_config(0),
            coordinate_system=EEE_HPT_THROUGHFLOW,
        )
        rpt = p.readiness_report()
        assert rpt.ready_for_training is True

    def test_eee_hpt_surface_not_ready(self):
        """Surface PINN needs blade k → not ready."""
        from app.pinn.problem_definition import EEEHPTSurfaceProblem
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.pinn.coordinate_system import EEE_HPT_SURFACE
        p = EEEHPTSurfaceProblem(
            config=make_eee_hpt_surface_config(0),
            coordinate_system=EEE_HPT_SURFACE,
        )
        rpt = p.readiness_report()
        assert rpt.ready_for_training is False

    def test_ir_problem_ready(self):
        from app.pinn.problem_definition import IREffectivenessProblem
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.pinn.coordinate_system import IR_EFFECTIVENESS
        p = IREffectivenessProblem(
            config=make_ir_effectiveness_config(1.0),
            coordinate_system=IR_EFFECTIVENESS,
        )
        rpt = p.readiness_report()
        assert rpt.ready_for_training is True

    def test_ls94_not_ready(self):
        from app.pinn.problem_definition import LS94HeatTransferProblem
        from app.pinn.model_config import make_ls94_heat_transfer_config
        from app.pinn.coordinate_system import LS94_SURFACE
        p = LS94HeatTransferProblem(
            config=make_ls94_heat_transfer_config(),
            coordinate_system=LS94_SURFACE,
        )
        rpt = p.readiness_report()
        assert rpt.ready_for_training is False

    def test_readiness_summary_string(self):
        from app.pinn.problem_definition import get_all_readiness_reports
        reports = get_all_readiness_reports()
        for r in reports:
            s = r.summary()
            assert r.problem_id in s
            assert "READY" in s or "NOT READY" in s

    def test_ir_prepare_training_data(self):
        """SYNTHETIC: prepare_training_data extracts correct columns."""
        import pandas as pd
        from app.pinn.problem_definition import IREffectivenessProblem
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.pinn.coordinate_system import IR_EFFECTIVENESS
        from app.data.datasets.record import DatasetRecord

        df = pd.DataFrame({
            "x/D":   np.linspace(1.0, 20.0, 50),
            "y/D":   np.linspace(-4.0, 4.0, 50),
            "eta_IR": np.random.uniform(0.01, 0.1, 50),
            "T_IR":   np.full(50, 72.0),   # Celsius
        })
        rec = DatasetRecord(
            dataset_id="ir_data",
            file_key="test_synthetic",
            source_file=Path("test.dat"),
            data=df,
            variables=list(df.columns),
            section="film_cooling",
        )
        p = IREffectivenessProblem(
            config=make_ir_effectiveness_config(1.0),
            coordinate_system=IR_EFFECTIVENESS,
        )
        result = p.prepare_training_data(rec, convert_temperature=True)
        assert "x_D" in result
        assert "y_D" in result
        assert "eta" in result
        assert "T_K" in result
        # T_IR = 72°C → T_K = 345.15 K
        np.testing.assert_allclose(result["T_K"], 345.15, atol=1e-10)

    def test_ls94_prepare_training_data(self):
        """SYNTHETIC: LS94 prepare extracts S, T_wall, h with normalisation."""
        import pandas as pd
        from app.pinn.problem_definition import LS94HeatTransferProblem
        from app.pinn.model_config import make_ls94_heat_transfer_config
        from app.pinn.coordinate_system import LS94_SURFACE
        from app.data.datasets.record import DatasetRecord

        df = pd.DataFrame({
            "S_mm_ss":    np.linspace(0.0, 80.0, 25),
            "Tw_in_K_ss": np.linspace(292.0, 295.0, 25),
            "h_Wm2K_ss":  np.linspace(800.0, 1200.0, 25),
            "S_mm_ps":    np.linspace(0.0, 60.0, 25),
            "Tw_in_K_ps": np.linspace(293.0, 294.0, 25),
            "h_Wm2K_ps":  np.linspace(400.0, 900.0, 25),
        })
        rec = DatasetRecord(
            dataset_id="ls94",
            file_key="TF_synthetic",
            source_file=Path("TF.txt"),
            data=df,
            variables=list(df.columns),
            section="heat_transfer",
            extra_metadata={"inlet": {"T01 [K]": 407.4}},
        )
        p = LS94HeatTransferProblem(
            config=make_ls94_heat_transfer_config(),
            coordinate_system=LS94_SURFACE,
        )
        result = p.prepare_training_data(rec, side="ss", normalise=True)
        assert "S" in result
        assert "T_wall" in result
        assert "h" in result
        assert "T01_K" in result
        # Normalised S should be in [0,1]
        assert float(result["S"].max()) == pytest.approx(1.0, abs=1e-6)


# =============================================================================
# 7. EEE-HPT LOAD LOADER TESTS (against real files if available)
# =============================================================================

EEE_HPT_PATH = Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")
DATASETS_AVAILABLE = EEE_HPT_PATH.exists()
skip_if_no_data = pytest.mark.skipif(
    not DATASETS_AVAILABLE, reason="EEE-HPT dataset not at expected path."
)


@skip_if_no_data
class TestLoadLoader:
    def test_load_file_returns_record(self):
        from app.data.datasets.eee_hpt_loader import _load_load_file
        f = EEE_HPT_PATH / "EEE-HPT-0.LOAD"
        rec = _load_load_file(f)
        assert rec is not None

    def test_load_has_expected_columns(self):
        from app.data.datasets.eee_hpt_loader import _load_load_file
        from app.data.datasets.eee_hpt_loader import _LOAD_COLS
        rec = _load_load_file(EEE_HPT_PATH / "EEE-HPT-0.LOAD")
        for col in ["S_mm", "R_mm", "Twall_K", "Tadb_K", "Htc", "Cf", "Stanton"]:
            assert col in rec.data.columns, f"Column {col} missing from LOAD record"

    def test_load_twall_range_kelvin(self):
        """Twall in LOAD file must be in K — expected range 1574–1590 K (confirmed)."""
        from app.data.datasets.eee_hpt_loader import _load_load_file
        rec = _load_load_file(EEE_HPT_PATH / "EEE-HPT-0.LOAD")
        twall = rec.data["Twall_K"].dropna()
        assert twall.min() > 1500.0, "Twall below 1500 K — expected Kelvin range 1574-1590"
        assert twall.max() < 1700.0, "Twall above 1700 K — unexpected"

    def test_load_section_tag(self):
        from app.data.datasets.eee_hpt_loader import _load_load_file
        rec = _load_load_file(EEE_HPT_PATH / "EEE-HPT-0.LOAD")
        assert rec.section == "blade_loading"

    def test_load_blade_row_metadata(self):
        from app.data.datasets.eee_hpt_loader import _load_load_file
        rec = _load_load_file(EEE_HPT_PATH / "EEE-HPT-0.LOAD")
        assert rec.extra_metadata["blade_row"] == 0


@skip_if_no_data
class TestMixedAvgLoader:
    def test_mixedavg_returns_record(self):
        from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
        f = EEE_HPT_PATH / "EEE-HPT-0.MIXEDAVG"
        rec = _load_mixedavg_file(f)
        assert rec is not None

    def test_mixedavg_has_velocity_columns(self):
        from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
        rec = _load_mixedavg_file(EEE_HPT_PATH / "EEE-HPT-0.MIXEDAVG")
        for col in ["Cx_ms", "Cu_ms", "Cw_ms", "Ts_K", "Ps_kNm2", "Xav_mm", "Rav_mm"]:
            assert col in rec.data.columns, f"Column {col} missing from MIXEDAVG"

    def test_mixedavg_ts_range_kelvin(self):
        """Ts (static temperature) must be in Kelvin — expected ~1385–1588 K."""
        from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
        rec = _load_mixedavg_file(EEE_HPT_PATH / "EEE-HPT-0.MIXEDAVG")
        ts = rec.data["Ts_K"].dropna()
        assert ts.min() > 1000.0
        assert ts.max() < 2000.0

    def test_mixedavg_section_tag(self):
        from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
        rec = _load_mixedavg_file(EEE_HPT_PATH / "EEE-HPT-0.MIXEDAVG")
        assert rec.section == "throughflow"

    def test_density_computable_from_mixedavg(self):
        """ρ = Ps/(R·Ts) must give ~2.7 kg/m³ at inlet conditions."""
        from app.data.datasets.eee_hpt_loader import _load_mixedavg_file
        from app.pinn.coordinate_system import density_from_ideal_gas
        rec = _load_mixedavg_file(EEE_HPT_PATH / "EEE-HPT-0.MIXEDAVG")
        df = rec.data.dropna(subset=["Ps_kNm2", "Ts_K"])
        Ps_Pa = df["Ps_kNm2"].values * 1000.0
        Ts_K  = df["Ts_K"].values
        # Filter out zeros that appear in wall/boundary rows
        mask = (Ts_K > 1000.0) & (Ps_Pa > 1e5)
        rho = density_from_ideal_gas(Ps_Pa[mask], Ts_K[mask], R_gas=287.0)
        assert len(rho) > 0
        assert rho.min() > 0.5
        assert rho.max() < 20.0


@skip_if_no_data
class TestHptJsonLoader:
    def test_json_loader_returns_record(self):
        from app.data.datasets.eee_hpt_loader import _load_hpt_json
        rec = _load_hpt_json(EEE_HPT_PATH / "EEE-HPT.json")
        assert rec is not None

    def test_json_has_gas_constant(self):
        from app.data.datasets.eee_hpt_loader import _load_hpt_json
        rec = _load_hpt_json(EEE_HPT_PATH / "EEE-HPT.json")
        assert "R_J_kgK" in rec.data.columns
        R_vals = rec.data["R_J_kgK"].dropna()
        assert all(abs(v - 287.0) < 0.5 for v in R_vals)

    def test_json_confirmed_metadata(self):
        from app.data.datasets.eee_hpt_loader import _load_hpt_json
        rec = _load_hpt_json(EEE_HPT_PATH / "EEE-HPT.json")
        assert rec.extra_metadata["R_confirmed_J_kgK"] == pytest.approx(287.0)
        assert rec.extra_metadata["gamma_inlet_confirmed"] == pytest.approx(1.3083)

    def test_json_section_tag(self):
        from app.data.datasets.eee_hpt_loader import _load_hpt_json
        rec = _load_hpt_json(EEE_HPT_PATH / "EEE-HPT.json")
        assert rec.section == "gas_properties"


# =============================================================================
# 8. INITIAL CONDITIONS — VERIFY STEADY-STATE ASSUMPTION
# =============================================================================

class TestInitialConditions:
    def test_ic_residual_raises_always(self):
        """ic_residual_steady must raise NotImplementedError for all inputs."""
        from app.pinn.initial_conditions import ic_residual_steady
        with pytest.raises(NotImplementedError, match="transient"):
            ic_residual_steady(None, None)

    def test_no_time_dimension_in_ls94_columns(self):
        """LS94 column names contain no time dimension."""
        from app.pinn.initial_conditions import verify_no_time_dimension
        ls94_cols = ["S_mm_ss", "Tw_in_K_ss", "h_Wm2K_ss", "S_mm_ps", "Tw_in_K_ps", "h_Wm2K_ps"]
        assert verify_no_time_dimension(ls94_cols) is True

    def test_no_time_dimension_in_eee_hpt_columns(self):
        """EEE-HPT LOAD column names contain no time dimension."""
        from app.pinn.initial_conditions import verify_no_time_dimension
        eee_cols = ["S_mm", "R_mm", "Twall_K", "Tadb_K", "Htc", "Cf", "Stanton"]
        assert verify_no_time_dimension(eee_cols) is True

    def test_detects_time_column_if_present(self):
        """verify_no_time_dimension returns False if 't' is in column list."""
        from app.pinn.initial_conditions import verify_no_time_dimension
        cols_with_time = ["x", "y", "T", "time"]
        assert verify_no_time_dimension(cols_with_time) is False
