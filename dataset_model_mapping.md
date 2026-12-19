# AeroTwin – Dataset to PINN Model Mapping

**Version:** 0.1.0  
**Purpose:** Documents exactly which dataset files feed which PINN model,
which columns are inputs/outputs, and what is confirmed vs. assumed.

---

## 1. EEE-HPT Surface PINN (Config A)

**Problem class:** `EEEHPTSurfaceProblem`  
**Config factory:** `make_eee_hpt_surface_config(blade_row=0..3)`  
**PINN readiness:** ⚠️ NOT READY (blade material k missing)

### Source files

| File pattern | Section tag in loader | Records per row |
|---|---|---|
| `EEE-HPT-{0..3}.LOAD` | `blade_loading` | 1 per blade row |

### Column mapping

| Dataset column | PINN role | Unit | Confirmed |
|---|---|---|---|
| `S_mm` | Input coordinate (chordwise) | mm | ✅ |
| `R_mm` | Input coordinate (spanwise) | mm | ✅ |
| `Twall_K` | Primary training target | K | ✅ |
| `Tadb_K` | Adiabatic wall BC | K | ✅ |
| `Htc` | Heat-transfer coefficient (auxiliary) | W/m²·K | ✅ |
| `Cf` | Skin friction (auxiliary) | — | ✅ |
| `Stanton` | Stanton number (auxiliary) | — | ✅ |
| `Yplus` | Wall distance quality check | — | ✅ |
| `Kplane` | Blade row plane index | index | ✅ |
| `PS_kNm2` | Static pressure (auxiliary BC) | kN/m² | ✅ |
| `Cp`, `M_isen` | Pressure distribution (auxiliary) | — | ✅ |

### Confirmed scalar BCs

| Parameter | Value | Source file |
|---|---|---|
| Inlet T₀ | 1587.17 K | EEE-HPT-0.INOUT |
| Wall heat flux | 0.0 | EEE-HPT-0.INOUT |
| Gas constant R | 287.0 J/(kg·K) | EEE-HPT.json |

### Missing items (blocks training)

| Item | Reason | Action needed |
|---|---|---|
| Blade thermal conductivity k | Not in any dataset file | Obtain from material spec or literature |
| Chord length L_ref | Not extracted from LOAD files | Extract from LETE-OUT.DATA (chord column) |

---

## 2. EEE-HPT Throughflow PINN (Config B)

**Problem class:** `EEEHPTThroughflowProblem`  
**Config factory:** `make_eee_hpt_throughflow_config(blade_row=0..3)`  
**PINN readiness:** ✅ READY (no blade material needed; gas properties confirmed)

### Source files

| File pattern | Section tag | Grid per row |
|---|---|---|
| `EEE-HPT-{0..3}.MIXEDAVG` | `throughflow` | 41 axial × 33 radial = 1 353 pts |
| `EEE-HPT.json` | `gas_properties` | Scalar per blade row |

### Column mapping

| Dataset column | PINN role | Unit | Confirmed |
|---|---|---|---|
| `Xav_mm` | Input coordinate (axial) | mm | ✅ |
| `Rav_mm` | Input coordinate (radial) | mm | ✅ |
| `Ts_K` | Static temperature target | K | ✅ |
| `Ps_kNm2` | Static pressure target | kN/m² | ✅ |
| `Cx_ms` | Axial velocity target | m/s | ✅ |
| `Cu_ms` | Circumferential velocity target | m/s | ✅ |
| `Cw_ms` | Radial velocity target | m/s | ✅ |
| `Tt_K` | Total temperature (BC at inlet row) | K | ✅ |
| `Pt_kNm2` | Total pressure (BC at inlet row) | kN/m² | ✅ |
| `gamma` | Ratio of specific heats | — | ✅ |
| `Mabs`, `Mrel` | Mach numbers (auxiliary) | — | ✅ |

### Derived quantity

| Derived | Formula | Confidence |
|---|---|---|
| ρ [kg/m³] | Ps_Pa / (287.0 × Ts_K) | High — R=287.0 confirmed from EEE-HPT.json |

### Missing items

| Item | Reason | Action needed |
|---|---|---|
| Outlet pressure profile | Not yet extracted from MEANVALUE | Use MEANVALUE exit PS as scalar BC |
| Inlet radial profile | Available as row 1 of MIXEDAVG upstream block | Extract programmatically |

---

## 3. IR Film-Cooling Effectiveness PINN (Config C)

**Problem class:** `IREffectivenessProblem`  
**Config factory:** `make_ir_effectiveness_config(blowing_ratio=1.0 or 2.0)`  
**PINN readiness:** ✅ READY for data-only training

### Source files

| File | Section tag | Rows | BR |
|---|---|---|---|
| `IR 3hole BR=1 - Fig 10a left - website.dat` | `film_cooling` | 307 200 | 1 |
| `IR 3hole BR=2 - Fig 10a right - website.dat` | `film_cooling` | 307 200 | 2 |
| `IR 3hole - Fig 10b - website.xlsx` (sheet BR=1) | `film_cooling` | 307 200 | 1 |
| `IR 3hole - Fig 10b - website.xlsx` (sheet BR=2) | `film_cooling` | 307 200 | 2 |

### Column mapping

| Dataset column | PINN role | Unit | Note |
|---|---|---|---|
| `x/D` | Input coordinate (streamwise) | dimensionless | ✅ |
| `y/D` | Input coordinate (spanwise) | dimensionless | ✅ |
| `eta_IR` | Training target | dimensionless [0,1] | ✅ |
| `T_IR` | Auxiliary temperature | **Celsius** ⚠️ | Convert: T_K = T_IR + 273.15 |

### Temperature unit confirmation

T_IR values are in **Celsius** (range 71–74°C, icebath experiment confirmed).  
The conversion `T_K = T_IR + 273.15` is applied by `convert_T_IR_to_kelvin()` in
`app/pinn/boundary_conditions.py` and by `IREffectivenessProblem.prepare_training_data()`.

### Missing items

| Item | Reason | Action needed |
|---|---|---|
| Hole diameter D [mm] | Not stated in any data file | Obtain from source publication |
| Mainstream T_inf | Not stated | Icebath setup implies ~73°C mainstream |
| Coolant T_cool | Not stated | Icebath implies ~0°C coolant |
| D_eff (PDE regulariser) | Unconfirmed hyperparameter | Validate before enabling PDE loss |

---

## 4. LS94 Heat Transfer PINN (Config D)

**Problem class:** `LS94HeatTransferProblem`  
**Config factory:** `make_ls94_heat_transfer_config()`  
**PINN readiness:** ⚠️ DATA LOSS ONLY (k missing for Robin BC)

### Source files

| File pattern | Section tag | Records |
|---|---|---|
| `2- heat transfer/TF*.txt` | `heat_transfer` | 98 test cases |

### Column mapping

| Dataset column | PINN role | Unit | Confirmed |
|---|---|---|---|
| `S_mm_ss` | Input coordinate (suction side) | mm | ✅ |
| `Tw_in_K_ss` | Wall temperature target (SS) | K | ✅ |
| `h_Wm2K_ss` | Heat-transfer coeff (SS) | W/m²·K | ✅ |
| `S_mm_ps` | Input coordinate (pressure side) | mm | ✅ |
| `Tw_in_K_ps` | Wall temperature target (PS) | K | ✅ |
| `h_Wm2K_ps` | Heat-transfer coeff (PS) | W/m²·K | ✅ |

### Per-test-case boundary conditions (from `extra_metadata["inlet"]`)

| Key | Description | Unit |
|---|---|---|
| `T01 [K]` | Inlet total temperature | K |
| `P1 [Pa]` | Inlet static pressure | Pa |
| `P01 [Pa]` | Inlet total pressure | Pa |
| `Tu [%]` | Inlet turbulence intensity | % |
| `M2s` | Exit isentropic Mach number | — |
| `BR` | Blowing ratio (coolant-to-gas mass flux ratio) | — |

### Confirmed gas properties (assumed, not measured)

| Property | Value | Status |
|---|---|---|
| Gas constant R | 287.0 J/(kg·K) | Assumed — standard air |
| γ | 1.4 | Assumed — air at ~340 K |
| Cp | 1005.0 J/(kg·K) | Assumed — standard air |

### Missing items

| Item | Reason | Action needed |
|---|---|---|
| Blade thermal conductivity k | Not in any LS94 file | Literature or material spec |
| Gas-side temperature profile along chord | Only T₀₁ scalar available | Use T₀₁ as isothermal gas temperature approximation |

---

## 5. Cross-Dataset Incompatibility Summary

| Pair | Compatible? | Reason |
|---|---|---|
| LS94 ↔ IR_data | ❌ | Different test articles (cascade vs flat-plate) |
| LS94 ↔ EEE-HPT | ❌ | Different geometries (2-D cascade vs 3-D turbine) |
| IR_data ↔ EEE-HPT | ❌ | Different geometry (flat-plate vs turbine blade) |
| EEE-HPT surface ↔ throughflow | ⚠️ | Same machine geometry but different data types (surface vs volume) |
| LS94 aero ↔ LS94 HT | ✅ | Same cascade, can use aero P₀₂ as pressure BC in HT PINN |

---

## 6. Architecture Recommendation

All four PINNs share a **common fully-connected network architecture**
(defined once, instantiated four times with different input/output dimensions)
but are **trained separately** with separate datasets and loss functions.

| Config | Input dim | Output dim | Recommended layers |
|---|---|---|---|
| A EEE-HPT surface | 2 (S, R) | 1 (T) or 2 (T, h) | 5 × 64 tanh |
| B EEE-HPT throughflow | 2 (X, R) | 2 (Ts, Ps) or 5 (+velocities) | 6 × 128 tanh |
| C IR effectiveness | 2 (x/D, y/D) | 1 (η) | 4 × 64 tanh |
| D LS94 surface | 1 (S) | 1 (T) or 2 (T, h) | 4 × 32 tanh |

Activation: tanh is preferred for PINNs (smooth, supports higher-order autograd).  
Weights should not be shared across configs (different physical scales and BCs).
