# AeroTwin – Mathematical Model

**Version:** 0.1.0  
**Status:** Formulation complete; training not yet started.  
**Basis:** Direct inspection of all four datasets. No values are assumed without a confirmed source.

---

## 1. Overview

AeroTwin implements four separate Physics-Informed Neural Network (PINN) problems.
Each is driven by a distinct dataset with an incompatible geometry and coordinate system.
They must not be combined or share training data.

| Config | Label | Dataset | Geometry | Dimension |
|--------|-------|---------|----------|-----------|
| A | EEE-HPT Surface | EEE-HPT LOAD files | Blade surface (S, R) | 2-D surface |
| B | EEE-HPT Throughflow | EEE-HPT MIXEDAVG files | Meridional plane (X, R) | 2.5-D |
| C | IR Effectiveness | IR_data DAT files | Flat plate (x/D, y/D) | 2-D normalised |
| D | LS94 Heat Transfer | LS94 HT TXT files | Blade arc (S) | 1-D surface |

---

## 2. Governing Equations

### 2.1 Config A — EEE-HPT Surface PINN

**Physical situation:**  
The EEE-HPT LOAD files give the blade surface temperature field T_wall(S, R) and
heat-transfer coefficient h(S, R) from a converged steady RANS CFD solution.
The wall heat flux is **zero** (confirmed from `EEE-HPT-0.INOUT`: `WALL HEAT FLUX VALUE = 0.0`).
This is an **adiabatic wall condition**: T_wall ≡ T_adb at every surface point.

**Governing equation (2-D steady Laplace on the surface):**

```
∂²T/∂S² + ∂²T/∂R² = 0
```

- S [mm]: surface arc-length coordinate along the chord (from LOAD file column `S`)
- R [mm]: radial / spanwise coordinate (from LOAD file column `R`)
- No heat source term is confirmed from the data.

**Justification for Laplace:**  
The Laplace equation with Dirichlet boundary data enforces smooth spatial interpolation
consistent with steady heat conduction. Because q_wall = 0, there is no forcing term.

**Boundary conditions (all confirmed from files):**

| BC | Type | Value | Source |
|----|------|-------|--------|
| T(S, R) at data points | Dirichlet | T_wall_K from LOAD file | LOAD data, Kelvin confirmed |
| T_wall = T_adb | Dirichlet | T_adb from LOAD file | Adiabatic wall, q=0 |
| Inlet T₀ | Dirichlet | 1587.17 K | EEE-HPT-0.INOUT |

**Coordinate system:**  
Cylindrical: X (axial), R (radial), RT = R·θ (circumferential), all in mm (machine-absolute).

---

### 2.2 Config B — EEE-HPT Throughflow PINN

**Physical situation:**  
The MIXEDAVG files give pitch-averaged (circumferentially averaged) thermodynamic
and velocity fields at 41 axial planes × 33 radial positions per blade row.
The circumferential dimension is eliminated by pitch-averaging, reducing the
problem to a 2.5-D meridional plane.

**Governing equation (conservation of total enthalpy flux):**

```
∂(ρ Cx Tt) / ∂X  +  ∂(ρ Cw Tt) / ∂R  =  0
```

- Cx [m/s]: axial velocity (MIXEDAVG column `Cx`)
- Cw [m/s]: radial velocity (MIXEDAVG column `Cw`)
- Tt [K]: total temperature (MIXEDAVG column `Tt_K` or `Ttab`)
- ρ [kg/m³]: density (derived: ρ = Ps / (R_gas · Ts), R_gas = 287.0 J/(kg·K) confirmed)

**Assumptions:**  
- Steady, adiabatic inviscid core flow (throughflow approximation).
- Circumferential variation pitch-averaged out (MIXEDAVG data).
- R_gas = 287.0 J/(kg·K) confirmed from EEE-HPT.json.

**Density derivation (confirmed possible):**

```
ρ = Ps / (R_gas · Ts)
  = Ps_kNm2 × 1000 / (287.0 × Ts_K)
```

Both Ps_kNm2 and Ts_K are columns in the MIXEDAVG files.

**Boundary conditions:**

| BC | Type | Value | Source |
|----|------|-------|--------|
| Inlet total temperature T₀ | Dirichlet | 1587.17 K | EEE-HPT-0.INOUT |
| Inlet total pressure P₀ | Dirichlet | 1 257 400 Pa | EEE-HPT-0.INOUT |
| Gas properties R, γ, Cp | Constants | 287.0 J/(kg·K), 1.3083, 1217.9 J/(kg·K) | EEE-HPT.json |

---

### 2.3 Config C — IR Film-Cooling Effectiveness PINN

**Physical situation:**  
The IR_data files give the film-cooling effectiveness η(x/D, y/D) measured
by infrared thermography on a flat-plate 3-hole configuration.
η is defined as:

```
η = (T_mainstream - T_wall) / (T_mainstream - T_coolant)
```

For this dataset η is **directly measured** (column `eta_IR`) — it is not a solution
variable of a confirmed PDE. The PINN acts as a smooth field interpolator.

**Regularisation equation (soft advection-diffusion constraint):**

```
∂η/∂(x/D)  =  D_eff · [ ∂²η/∂(x/D)²  +  ∂²η/∂(y/D)² ]
```

**Important caveat:**  
D_eff is an **unconfirmed hyperparameter** (effective diffusivity in normalised
coordinates). The PDE weight should be kept low (`weight_pde = 0.0` by default)
until D_eff is validated against the data. This term provides smoothness
regularisation only, not a confirmed physical law.

**Temperature unit:**  
T_IR is in **Celsius** (confirmed from value range 71–74°C, icebath experiment).  
Conversion: `T_K = T_IR + 273.15`  
Two blowing ratios: BR = 1 and BR = 2 (separate PINN instances).

**Available data per case:**  
307 200 measurement points (nodes from FETriangle mesh).

---

### 2.4 Config D — LS94 1-D Surface Heat Transfer PINN

**Physical situation:**  
The LS94 heat-transfer files provide measured surface heat-transfer coefficient
h(S) [W/m²K] and wall temperature T_wall(S) [K] along the blade arc length S [mm],
separately for suction side (SS) and pressure side (PS).

**Governing equation (1-D steady Laplace along arc length):**

```
d²T / dS²  =  0
```

No confirmed internal heat source in the data. The measured h(S) values enter
through Robin boundary conditions at the leading and trailing edges.

**Boundary conditions:**

| BC | Type | Equation | Source |
|----|------|----------|--------|
| Measured T_wall(S) | Dirichlet | T(S) = Tw_in_K | LS94 HT files, Kelvin |
| Gas-side convection at LE | Robin | −k·dT/dS = h·(T_gas − T) | h from HT files; k **REQUIRED** |
| Gas-side convection at TE | Robin | −k·dT/dS = h·(T_gas − T) | h from HT files; k **REQUIRED** |
| Inlet total temperature T₀₁ | Scalar | T_gas ≈ T₀₁ per test case | Header scalar per file |

**Critical gap:**  
Blade thermal conductivity k [W/(m·K)] is **not in any dataset file**.
Without k, the Robin BC cannot be enforced numerically.
If k is not supplied, training proceeds with **data loss only** (surface interpolation).

**Temperature unit:**  
Kelvin. Confirmed by value range 290–310 K (coolant-side initial wall temperature).

---

## 3. Non-Dimensionalisation

All PINN inputs should be scaled to O(1) before training.

### EEE-HPT reference scales (confirmed):

| Quantity | Reference value | Source |
|----------|----------------|--------|
| Temperature T_ref | 1 587.17 K | Inlet T₀, EEE-HPT-0.INOUT |
| Pressure P_ref | 1 257 400 Pa | Inlet P₀, EEE-HPT-0.INOUT |
| Velocity U_ref | 153.4 m/s | Reference velocity, EEE-HPT-0.INOUT |
| Gas constant R | 287.0 J/(kg·K) | EEE-HPT.json, confirmed |

### LS94 reference scales (per test case):

| Quantity | Reference value | Source |
|----------|----------------|--------|
| Temperature T_ref | T₀₁ from header scalar | Per test case |
| Length L_ref | max(S_mm) of that test | Computed from data |

### IR_data:  
Coordinates are already normalised by hole diameter D. No further length
non-dimensionalisation is needed unless D in mm is obtained from the
source publication.

---

## 4. Dimensionality Justification

| Config | Justified dimension | Reason |
|--------|--------------------|-|
| A EEE-HPT surface | **2-D (S, R)** | LOAD files have 33 radial levels; both S (chordwise) and R (spanwise) vary independently |
| B EEE-HPT throughflow | **2.5-D (X, R)** | MIXEDAVG pitch-averages out θ; 41 × 33 = 1 353 points per row |
| C IR effectiveness | **2-D (x/D, y/D)** | Flat-plate measurement; no depth dimension |
| D LS94 surface | **1-D (S)** | Single blade span, no radial data |

No 3-D formulation is currently supported because full 3-D fields are locked
in binary `.szplt` files that require `pytecplot` to decode.

---

## 5. Steady-State Justification

All four problems are steady-state. Evidence:

- EEE-HPT: CFD run to 30 000 iterations (confirmed in MEANVALUE/OVERALL headers). No time-series files.
- LS94: Steady cascade experiment. No time stamps in any file.
- IR_data: `SOLUTIONTIME=0` confirmed in DAT file headers.

Initial-condition loss weight `weight_ic = 0.0` for all configurations.

---

## 6. What Requires Confirmation Before Training

| Item | Config | Status |
|------|--------|--------|
| Blade thermal conductivity k [W/(m·K)] | A, D | ❌ REQUIRED — not in any file |
| L_ref (blade chord length) | A | ⚠️ Not extracted from LOAD yet |
| D_eff for IR PDE regulariser | C | ⚠️ Unconfirmed hyperparameter |
| Outlet pressure profile for throughflow | B | ⚠️ Not yet extracted from MEANVALUE |
| Hole diameter D in mm | C | ❌ Not in data files |
