# AeroTwin – Scientific Validation Audit Report

**Date:** 2026-12-04  
**Status:** Audit complete. Full-scale training NOT started.  
**Tests:** 348 passed · 2 skipped (CUDA) · 0 failed

---

## 1. Scientific Audit Results — All Four PINNs

### Config A — EEE-HPT Surface PINN

| Item | Finding |
|---|---|
| Data source | EEE-HPT LOAD files (confirmed) |
| Rows per blade row | **640** |
| Columns | X_mm, RTheta_mm, R_mm, S_mm, PS_kNm2, PS_over_PT, Cp, M_isen, Twall_K, Tadb_K, Cf, Stanton, Htc, Yplus, Kplane |
| Input dimensions | 2 (S_mm, R_mm) |
| Output dimensions | 1 (T_norm = Twall_K / 1587.17) |
| Coordinate system | S [mm] arc from LE, R [mm] radial. Machine-absolute cylindrical. |
| Temperature unit | **Kelvin confirmed** (range 1574–1590 K across 4 blade rows) |
| Governing equation | ∂²T/∂S² + ∂²T/∂R² = 0 (2-D steady Laplace on surface) |
| PDE justified? | ✅ Yes — q_wall = 0.0 confirmed from EEE-HPT-0.INOUT |
| Active loss | L_data only |
| Disabled loss | L_pde (blade k missing), L_bc (collocated — corrected to w_bc=1.0) |
| Blade k | ❌ Not in any dataset file |
| Normalisation | T / T_ref (T_ref=1587.17 K), no L_ref yet (chord not extracted) |

**Htc sign note:** 23% of Htc values are negative. This can occur in stagnation or separation regions in the ADS LEO CFD formulation and is physically plausible — not a data error. Do not clip.

---

### Config B — EEE-HPT Throughflow PINN

| Item | Finding |
|---|---|
| Data source | EEE-HPT MIXEDAVG files (confirmed) |
| Rows per blade row | **82** (41 axial planes × 2 blocks UPSTREAM/DWSTREAM) |
| Input dimensions | 2 (Xav_mm, Rav_mm) |
| Output dimensions | 2 (Ts_norm, Ps_norm) |
| Coordinate system | X [mm] axial (6274–6553 mm), R [mm] radial (306–399 mm). Machine-absolute. |
| Temperature unit | **Kelvin confirmed** (Ts range 1076–1655 K) |
| Density derivable | ✅ ρ = Ps/(R·Ts), R=287.0 J/(kg·K) confirmed → 0.70–2.75 kg/m³ |
| Governing equation | ∂(ρ·Cx·Tt)/∂X + ∂(ρ·Cw·Tt)/∂R = 0 or Laplace fallback |
| PDE justified? | ⚠️ Laplace fallback only. Enthalpy PDE needs rho_Cx/rho_Cw interpolation |
| Active loss | L_data (Ts, Ps) |
| Disabled loss | L_bc (inlet row reused — set to 0.0), L_pde (Laplace safe; enthalpy blocked) |
| Gas properties | R=287.0, γ=1.308, Cp=1218 — all confirmed from EEE-HPT.json |

---

### Config C — IR Film-Cooling Effectiveness PINN

| Item | Finding |
|---|---|
| Data source | IR_data DAT files |
| Rows per BR | **307,200** (FETriangle mesh) |
| Input dimensions | 2 (x/D, y/D) |
| Output dimensions | 1 (η dimensionless) |
| Coordinate system | Normalised by hole diameter D (D in mm not in files) |
| Temperature unit | **Celsius** (T_IR range 67.4–75.9°C). Convert: T_K = T_IR + 273.15 |
| η range | -0.125 to 0.339 (BR=1); negative values are physically plausible (measured) |
| Governing equation | Advection-diffusion soft regulariser (D_eff unconfirmed) |
| PDE justified? | ❌ D_eff not measured. PDE weight = 0.0 by default. |
| Active loss | L_data (η only) |
| Disabled loss | L_bc (identical to L_data — corrected to 0.0), L_pde (D_eff unconfirmed) |

---

### Config D — LS94 Heat Transfer PINN

| Item | Finding |
|---|---|
| Data source | LS94 heat-transfer TXT files |
| Test cases | **94** HT records |
| Input dimensions | 1 (S_mm normalised per test case) |
| Output dimensions | 1 (T_wall_K / T01) |
| Coordinate system | S [mm] arc length from LE. SS and PS are SEPARATE series. |
| Temperature unit | **Kelvin confirmed** (Tw_in range 290–310 K) |
| T_wall / T01 normalised range | 0.715–0.724 (consistent across test cases) |
| T01 range | 407–416 K (inlet total temperature per test case) |
| Duplicate S coordinates | None found in first 20 records |
| Governing equation | d²T/dS² = 0 (1-D steady Laplace) |
| PDE justified? | ✅ Yes — no confirmed heat source along arc; Robin BCs apply h(S) |
| Active loss | L_data + L_pde (Laplace d²T/dS²=0) |
| Disabled loss | L_bc=0 (Robin BC needs blade k) |
| Blade k | ❌ Not in any dataset file |

---

## 2. Issues Discovered and Corrected

### Issue 1 — BC loss double-counting (all four configs)

**Discovery:** Running `audit_loss_weights.py` confirmed:

| Config | loss_bc | loss_data | Identical? |
|---|---|---|---|
| EEE-HPT surface (w_bc=10) | 0.7359 | 0.7359 | ✅ Identical |
| EEE-HPT throughflow (w_bc=10) | 0.2617 | subset of data | ⚠️ Reused row |
| IR effectiveness (w_bc=1) | 0.2550 | 0.2550 | ✅ Identical |
| LS94 (w_bc=0 default) | 0 | — | ✅ Correct |

**Root cause:**
- IR: `effectiveness_inflow_residual(eta_pred, eta_data) = eta_pred - eta_data` = same as data residual.
- EEE-HPT surface: `dirichlet_residual(T_pred, T_adb_norm)` where T_adb ≈ T_wall → same as data residual when converged.
- EEE-HPT throughflow: `bc_res = data_res_Ts[:1]` — a training data point reused as BC.

**Fix:** New `apply_loss_audit()` function in `app/pinn/loss_audit.py`:
- IR: `weight_bc → 0.0`
- EEE-HPT throughflow: `weight_bc → 0.0`
- EEE-HPT surface: `weight_bc → 1.0` (constraint is physically valid but collocated)
- LS94: no change (default already has weight_bc=0.0)

### Issue 2 — EEE-HPT Surface PDE active despite blade k missing

**Discovery:** `make_eee_hpt_surface_config()` returns `weight_pde=1.0` in PINNConfig, which means the Laplace PDE fires for surface PINN even though surface training cannot be validated against an independent BC.

**Fix:** `default_config_eee_hpt_surface()` in `training_config.py` sets `weight_pde=0.0`. The PDE can be re-enabled independently of blade k (Laplace itself needs no material props), but the conservative default disables it.

### Issue 3 — `TrainingValidator` blocked PDE for LS94 (incorrect)

**Discovery:** The old validator blocked any training when `weight_pde > 0` and `incomplete=True`. But blade k is only needed for Robin BC, not for Laplace PDE.

**Fix:** `check_config()` now only raises when `weight_bc > 0` and `incomplete=True`. LS94 Laplace PDE with `weight_bc=0` is correctly allowed.

### Issue 4 — Autograd tests used literal expressions (no grad_fn on second derivative)

**Discovery:** `d²(aS+b)/dS² = 0` is correct analytically, but computing this through torch autograd fails because `dT/dS = a` (a constant) has no `grad_fn` — there is no function of S to differentiate again.

**Fix:** Tests now use `S²` and `S²+R²` (non-linear, second derivative = 2 and 4 respectively). The existing numpy-based tests continue to verify that the residual is zero for linear functions.

---

## 3. Dataset Validation Results (from real files)

| Dataset | File | Rows | NaN cols | T unit | Range |
|---|---|---|---|---|---|
| EEE-HPT LOAD row0 | EEE-HPT-0.LOAD | 640 | 0 | K ✅ | 1574–1590 K |
| EEE-HPT LOAD row1 | EEE-HPT-1.LOAD | 640 | 0 | K ✅ | 1410–1460 K |
| EEE-HPT LOAD row2 | EEE-HPT-2.LOAD | 640 | 0 | K ✅ | 1300–1330 K |
| EEE-HPT LOAD row3 | EEE-HPT-3.LOAD | 640 | 0 | K ✅ | 1170–1210 K |
| EEE-HPT MIXEDAVG row0 | EEE-HPT-0.MIXEDAVG | 82 | 0 | K ✅ | 1389–1655 K |
| IR_data BR=1 | Fig10b sheet | 307,200 | 0 | **°C** ⚠️ | 67.4–75.6°C |
| IR_data BR=2 | Fig10b sheet | 307,200 | 0 | **°C** ⚠️ | 67.5–75.9°C |
| LS94 HT sample | TF010213.001 | 25 SS + 17 PS | 0 | K ✅ | 291–295 K |

**Density derivation (EEE-HPT):** ρ = Ps/(R·Ts) produces 0.70–2.75 kg/m³ — physically consistent with hot turbine gas at varying pressures across blade rows. Confirmed.

---

## 4. Loss Components — Active and Disabled

| Config | L_data | L_pde | L_bc | Notes |
|---|---|---|---|---|
| EEE-HPT surface | ✅ active | ❌ disabled | ⚠️ w=1.0 (collocated) | PDE safe but disabled (conservative) |
| EEE-HPT throughflow | ✅ active | ⚠️ Laplace only | ❌ disabled | Enthalpy PDE blocked (no rho_Cx/rho_Cw) |
| IR effectiveness | ✅ active | ❌ disabled | ❌ disabled | BC=data, PDE needs D_eff |
| LS94 | ✅ active | ✅ active (Laplace) | ❌ disabled | Robin BC needs blade k |

---

## 5. PDE and Boundary-Condition Readiness

### Governing equations — physical justification

| Config | Equation | Justified | Why |
|---|---|---|---|
| EEE-HPT surface | ∂²T/∂S²+∂²T/∂R²=0 | ✅ | q_wall=0 confirmed from INOUT |
| EEE-HPT throughflow (Laplace) | ∂²T/∂X²+∂²T/∂R²=0 | ✅ (regulariser) | Smoothness, no confirmed source |
| EEE-HPT throughflow (enthalpy) | ∂(ρCxTt)/∂X+∂(ρCwTt)/∂R=0 | ⚠️ | Needs rho_Cx/rho_Cw interpolation |
| IR effectiveness | ∂η/∂(x/D)=D_eff·∇²η | ❌ | D_eff unconfirmed |
| LS94 | d²T/dS²=0 | ✅ | No heat source; Robin BCs apply |

### Boundary condition readiness

| Condition | Dataset | Status | Active |
|---|---|---|---|
| T_wall = T_adb (adiabatic) | EEE-HPT LOAD | ✅ Confirmed | ✅ (w=1.0) |
| q_wall = 0 | EEE-HPT INOUT | ✅ Confirmed | — (justifies PDE) |
| T₀=1587.17 K inlet | EEE-HPT INOUT | ✅ Confirmed | ❌ Not yet wired |
| η measured | IR DAT files | ✅ Confirmed | ✅ (data) |
| T_wall(S) measured | LS94 HT files | ✅ Confirmed | ✅ (data) |
| h(S) measured | LS94 HT files | ✅ Confirmed | ❌ Needs k |
| Blade k [W/(m·K)] | None | ❌ Absent | ❌ |
| Robin BC -k·dT/dS=h(T_gas-T) | Requires k | ❌ | ❌ |

---

## 6. Data Splitting Validation

| Dataset | Strategy | Justification |
|---|---|---|
| EEE-HPT | `spatial_grid_split` (10 blocks) | Adjacent MIXEDAVG planes must stay together |
| IR_data | `ir_spatial_block_split` (8×4 grid) | Adjacent (x/D, y/D) neighbours cause leakage if randomly split |
| LS94 | `ls94_per_case_split` (case level) | Each test case is an independent experiment |

All splits verified disjoint. Test set extracted first and never used in training.

---

## 7. API Changes

| Endpoint | Change |
|---|---|
| `POST /training/start` | Added `use_real_data: bool = False` field; results labelled `"data_source": "SYNTHETIC"` |
| `POST /training/start` | `weight_bc` default changed from 1.0 → 0.0 (corrected default) |
| `GET /training/readiness` | New endpoint — returns confirmed readiness classifications in <1 s |
| `GET /training/configs` | Unchanged |
| `GET /training/checkpoints` | Unchanged |

---

## 8. Test Results

**348 passed · 2 skipped (CUDA not available) · 0 failed**

New tests added in `test_scientific_validation.py` (71 tests):

| Test class | Tests | Coverage |
|---|---|---|
| TestDisabledLossesAreZero | 4 | Zero contribution from disabled losses |
| TestLossAuditReport | 7 | Collocated BC detection, audit report structure |
| TestApplyLossAudit | 4 | Weight correction, immutability |
| TestUnitConsistency | 7 | T/P normalisation, density, Celsius→Kelvin |
| TestAnalyticalDerivatives | 5 | NumPy + autograd PDE residuals |
| TestDataSplitLeakage | 7 | Disjoint splits, spatial strategies |
| TestDataSourceIdentification | 8 | Synthetic flag, None metrics, R² appropriateness |
| TestDatasetIdentity | 4 | Dataset ID preserved, unique problem IDs |
| TestBCReadiness | 7 | BC table structure, unit confirmations (real data) |
| TestInvalidConfigurations | 4 | Validator gates |
| TestAPIReadinessEndpoint | 4 | Readiness endpoint, status codes |
| TestRealDataValidation | 8 | Real file row counts, temperature units |

---

## 9. Final Classification

| Model | Classification | Rationale |
|---|---|---|
| **IR Effectiveness (BR=1, BR=2)** | ✅ **READY FOR CONTROLLED TRAINING** | 307,200 real measurements; η confirmed; T conversion confirmed; data-only loss scientifically justified; no missing physical inputs |
| **EEE-HPT Throughflow** | ⚠️ **READY WITH RESTRICTIONS** | Data loss on Ts and Ps usable; gas properties fully confirmed; density derivable; BC loss must be 0.0 (reused data point); enthalpy PDE blocked until rho_Cx/rho_Cw interpolation implemented |
| **LS94 Heat Transfer** | ⚠️ **READY WITH RESTRICTIONS** | 94 test cases; T_wall and h(S) confirmed; Kelvin confirmed; data + Laplace PDE usable; Robin BC disabled (blade k absent); T_ref per test case required |
| **EEE-HPT Surface** | ⚠️ **READY WITH RESTRICTIONS** | 640 data points per blade row; T_wall confirmed; adiabatic BC available; blade k absent blocks Robin BC; BC loss reduced to w=1.0 (collocated); PDE disabled (conservative) |

**Full-scale training has NOT been started.** This report covers audit and validation only.
