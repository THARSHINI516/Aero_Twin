# AeroTwin ΓÇô Week 3 Day 11: Dataset Readiness and Analysis Audit

**Date:** 2026-12-21  
**Branch:** Thilagavathi  
**Scope:** Complete read-only inspection of all five AeroTwin datasets for PINN readiness

---

## 1. Objective

Perform a systematic, read-only inspection of every available AeroTwin dataset to determine:

- Which files are present and in which formats.
- Which columns, units and measurement types are available.
- Whether any dataset provides real (X, Y, Z, t) ΓåÆ T labels for PINN training.
- What data-quality issues exist (missing values, anomalies, zero-fills).
- Which datasets are suitable for PINN training, boundary conditions, or validation.

**No datasets, source files or model checkpoints were modified during this audit.**

---

## 2. Dataset Inventory

| Dataset | Folder | Files | Size | Type |
|---|---|---|---|---|
| LS94 | `LS94_database_REV260302/` | 216 (.txt ├ù213, .xlsx, .xls, .docx) | 7.4 MB | Real experiment |
| EEE-HPT-2_Stage | `EEE-HPT-2_Stage/ads_results/` | 345 (CSV ├ù19, PLT ├ù4, DATA, py, pngΓÇª) | 229 MB | CFD simulation |
| EEE_Files | `EEE_Files/` | 20 (IGS, STEP, STL, PDF, DOCX, PPTX) | 401 MB | CAD + documentation |
| IR_data | `IR_data/` | 6 (.dat ├ù2, .lpk ├ù2, .xlsx, .docx) | 136 MB | Real experiment |
| Anemometry_data | `Anemometry_data/` | 9 (.dat ├ù4, .lpk ├ù4, .docx) | 7 MB | Real experiment |
| PIV_data | `PIV_data/` | 3 (.lpk ├ù2, .docx) | 170 MB | Real experiment |

---

## 3. LS94 ΓÇö Real Experimental Temperature Measurements

**Source:** LS-94 cooled turbine-vane cascade test database  
**Data type:** Real experimental measurements

### File structure
- 94 ASCII thermal test files, 15 distinct test IDs (TF010213 ΓÇª TF290113)
- 94 total repetitions (preserved individually ΓÇö not averaged or discarded)
- 3 subfolders: `0- geometry`, `1- aerodynamics`, `2- heat transfer`

### Columns per measurement row (per blade side)

| Column | Unit | Description |
|---|---|---|
| S | mm | Curvilinear surface abscissa from leading edge |
| Tw_in | **K** | Initial wall temperature ΓÇö **REAL measurement** |
| h | W/m┬▓K | Convective heat-transfer coefficient |

### Test-condition metadata (per file header)

| Field | Unit |
|---|---|
| T01 | K |
| P1, P01 | Pa |
| Tu | % |
| M2s | ΓÇö |
| Re2s | ΓÇö |
| Coolant: T0c, P0c, m_c, BR, I, Cd | K / Pa / g/s / ΓÇö |

### Verified numerical ranges

| Variable | Min | Max |
|---|---|---|
| S [mm] | 0.00 | 63.30 |
| **Tw_in [K]** | **288.60** | **305.90** |
| h [W/m┬▓K] | ΓêÆ492.73 | 1,428.66 |
| Total rows (SS + PS) | ΓÇö | 3,196 |

### Data quality

| Check | Result |
|---|---|
| NaN in Tw_in | **0** |
| NaN in h | **0** |
| Negative h (anomalous) | **3 rows** ΓÇö flagged, not silently removed |
| Duplicate measurement keys | 0 |
| Unmatched condition codes | 21 (TF150113 absent from source database ΓÇö not a data error) |

### Blade profile geometry (from coordinates_LS94.xlsx)

- 403 ordered profile points in X-Y configuration [mm]
- Suction arc length: 76.61 mm
- Pressure arc length: 75.21 mm
- S-to-(X,Y) mapping implemented and verified in `ls94_loader.py`

### PINN suitability assessment

| Requirement | Available |
|---|---|
| Spatial X, Y | Γ£à (via S ΓåÆ X,Y mapping) |
| Spatial Z | Γ¥î Single span, no Z/span data |
| Time dimension | Γ¥î Steady initial-wall snapshots only |
| Absolute T [K] | Γ£à Real Tw_in measurements |
| Dense 3D + time labels | Γ¥î |

**Role:** Surface boundary condition candidate ΓÇö real Tw(X,Y) values usable as PINN surface BC loss.

---

## 4. EEE-HPT-2_Stage ΓÇö CFD Simulation Temperature Data

**Source:** ADS/LEO CFD simulation of GE EEE 2-stage high-pressure turbine  
**Data type:** CFD simulation results (not direct experimental measurements)

### CSV blade geometry files

- 19 files: rotor1 (├ù5), rotor2 (├ù5), stator1 (├ù5), stator2 (├ù4)
- 1,000 points per file ΓåÆ **19,000 total geometry points**
- Columns: `x` (axial [mm]), `rtheta` (tangential├ùradius [mm]), `r` (radial [mm])
- Coordinate system: **cylindrical** ΓÇö requires conversion to Cartesian for PINN

### SURFDATA.plt binary surface files

| File | Size |
|---|---|
| `EEE-HPT-0-SURFDATA.plt` | 1,229 KB |
| `EEE-HPT-1-SURFDATA.plt` | 1,229 KB |
| `EEE-HPT-2-SURFDATA.plt` | 1,229 KB |
| `EEE-HPT-3-SURFDATA.plt` | 1,319 KB |

**Variables confirmed in PLT binary header:**

`X, Y, Z, StaticPressure_kPa, StaticTemperature_K, HeatFlux_Kcal_m┬▓_h, Y_plus, WallTemperature_K, SkinFriction, SkinFriction_X/Y/Z, Area_X/Y/Z_mm┬▓, WallVelocity_X/Y/Z_ms`

### PINN suitability assessment

| Requirement | Available |
|---|---|
| Spatial X, Y, Z | Γ£à (confirmed in PLT header) |
| Temperature | Γ£à StaticTemperature_K + WallTemperature_K |
| Time dimension | Γ¥î Single steady-state snapshot |
| **Full numerical extraction** | ΓÜá∩╕Å **BLOCKED** ΓÇö binary Tecplot PLT requires `pytecplot` |

**Role:** Best available 3D temperature source ΓÇö but numerical extraction currently blocked by binary format. CSV files contain geometry only (no temperature).

---

## 5. IR_data ΓÇö Real Infrared Temperature Measurements

**Source:** Infrared thermometry on a flat-plate film-cooling model  
**Data type:** Real experimental measurements

### Files

| File | Nodes | Variables |
|---|---|---|
| `IR 3hole BR=1 - Fig 10a left - website.dat` | **307,200** | T_IR, eta_IR, x/D, y/D |
| `IR 3hole BR=2 - Fig 10a right - website.dat` | **307,200** | T_IR, eta_IR, x/D, y/D |
| `IR 3hole - Fig 10b - website.xlsx` | ΓÇö | Surface T + span-averaged ╬╖ |

### Measured variables

| Variable | Unit | Description |
|---|---|---|
| **T_IR** | **┬░C** | Surface temperature ΓÇö **REAL measurement** |
| eta_IR | ΓÇö | Film-cooling effectiveness |
| x/D | ΓÇö | Axial position normalised by hole diameter |
| y/D | ΓÇö | Lateral position normalised by hole diameter |

### Verified data quality

| Check | BR=1 | BR=2 |
|---|---|---|
| T_IR sample range | 68.6 ΓÇô 72.8 ┬░C | 68.7 ΓÇô 73.6 ┬░C |
| NaN in T_IR | 0 | 0 |
| Zero-filled T_IR | 0 | 0 |

### PINN suitability assessment

| Requirement | Available |
|---|---|
| Spatial X, Y | Γ£à (x/D, y/D ΓÇö needs ├ùD for mm) |
| Spatial Z | Γ¥î 2D flat-plate, no span |
| Time dimension | Γ¥î Steady image |
| Absolute T [K] | Γ£à after +273.15 conversion |
| Dense 3D + time labels | Γ¥î |

**Role:** 2D flat-plate surface validation source ΓÇö not turbine blade geometry, but real temperature data for validation.

---

## 6. Anemometry_data ΓÇö Real Velocity Measurements

**Source:** Hot-wire (xT-probe) surveys behind film-cooling holes  
**Data type:** Real experimental measurements

### Files and structure

| File | Type | Nodes |
|---|---|---|
| `xTprobe centerline BR=1 - website.dat` | Tecplot ASCII | 464 |
| `xTprobe centerline BR=2 - website.dat` | Tecplot ASCII | 791 |
| `xTprobe xplanes BR=1 - website.dat` | Tecplot ASCII | 465 |
| `xTprobe xplanes BR=2 - website.dat` | Tecplot ASCII | 443 |

### Available columns (24 variables)

Spatial: `x/D, y/D, z/D` (3D)  
Velocity: `u/Uinf, u'/Uinf, v/Uinf, v'/Uinf, w/Uinf, w'/Uinf`  
Turbulence: `u'v'/Uinf┬▓, u'w'/Uinf┬▓, ILS/D, DLS/D, Tu/100`  
Temperature-related: `T'/(TplΓêÆTinf)` (dimensionless ratio), `╬╕` (effectiveness)  
Heat fluxes: `u'T'/(Uinf┬╖╬öT)`, `v'T'/(Uinf┬╖╬öT)`, `w'T'/(Uinf┬╖╬öT)`

### Critical limitation

> **Absolute temperature in Kelvin is NOT available.**  
> `T'/(TplΓêÆTinf)` is a normalised excess ratio. Conversion to K requires the plenum temperature `Tpl` and freestream temperature `Tinf`, which are **not provided** in the files.

### PINN suitability assessment

| Requirement | Available |
|---|---|
| Spatial X, Y, Z | Γ£à |
| Absolute T [K] | Γ¥î Ratio only ΓÇö `Tpl`, `Tinf` missing |
| **PINN suitability** | Γ¥î **NOT suitable** without reference temperatures |

---

## 7. PIV_data ΓÇö Real Velocity Measurements

**Source:** Particle Image Velocimetry behind film-cooling holes  
**Data type:** Real experimental measurements (velocity only)

### Files

- 2 ├ù Tecplot `.lpk` layout packages (BR=1 and BR=2; `.dat` files inside `.lpk`)
- Grid: **140 ├ù 72 ├ù 25 = 252,000 points** per configuration
- 22 variables: `X/D, Y/D, Z/D, U, V, W, Velocity, UVr, Vorticity├ù3, ReynoldsStress├ù3, sigma├ù3, TotalTurb, NUM, Temp, Temp'`

### Critical finding

| Check | Result |
|---|---|
| `Temp` column | **100% zero-filled** |
| `Temp'` column | **100% zero-filled** |
| Temperature for PINN | Γ¥î **NOT available** |

**Role:** Velocity and turbulence field data only. Not suitable for temperature supervision.

---

## 8. Missing-Data and Anomaly Findings

| Dataset | Variable | Issue | Count | Action |
|---|---|---|---|---|
| LS94 | Tw_in | NaN | 0 | None required |
| LS94 | h | NaN | 0 | None required |
| LS94 | h | Negative values | 3 | Flagged, not removed |
| LS94 | Condition codes | Unmatched | 21 | TF150113 absent from source DB |
| LS94 | Duplicate keys | ΓÇö | 0 | Confirmed clean |
| IR | T_IR | NaN or zeros | 0 | None required |
| Anemometry | T absolute | Missing Tpl/Tinf | All rows | Requires external ref |
| PIV | Temp column | Zero-filled | 100% | Not usable |
| EEE-HPT PLT | All variables | Binary format | ΓÇö | Requires pytecplot |

---

## 9. PINN Suitability Assessment

| Requirement | LS94 | EEE-HPT PLT | EEE-HPT CSV | IR | Anem | PIV | Synthetic |
|---|---|---|---|---|---|---|---|
| Spatial X | Γ£à | Γ£à | Γ£à | Γ£à | Γ£à | Γ£à | Γ£à |
| Spatial Y | Γ£à | Γ£à | Γ£à | Γ£à | Γ£à | Γ£à | Γ£à |
| Spatial Z | Γ¥î | Γ£à | Γ£à | Γ¥î | Γ£à | Γ£à | Γ£à |
| Time t | Γ¥î | Γ¥î | Γ¥î | Γ¥î | Γ¥î | Γ¥î | Γ£à |
| T in Kelvin | Γ£à Real | Γ£à CFD | Γ¥î | ΓÜá∩╕Å ┬░C | Γ¥î ratio | Γ¥î zero | Γ£à derived |
| Dense 3D+t | Γ¥î | Γ¥î | Γ¥î | Γ¥î | Γ¥î | Γ¥î | Γ£à |
| **Role** | Surface BC | 3D field (blocked) | Geometry | 2D validation | Not ready | Not suitable | Current training |

### Key conclusion

> **No available dataset has yet been confirmed to provide complete dense real (X, Y, Z, t) temperature labels for direct PINN supervision.**  
>  
> The existing synthetic analytical heat-equation solution remains the only complete `(X, Y, Z, t) ΓåÆ T` training data source. All reported PINN metrics (R┬▓ = 0.9961, residual mean|f| = 0.097, etc.) are from this synthetic dataset ΓÇö **not from real turbine measurements**.

---

## 10. Recommended Next Steps for Week 3

### Priority 1 ΓÇö Immediate
**Activate LS94 real Tw(X,Y) as surface boundary conditions in the PINN loss.**

The SΓåÆ(X,Y) geometry mapping is already implemented and verified in `ls94_loader.py`. Real wall-temperature measurements (3,196 rows, 288ΓÇô306 K) are available for both suction and pressure sides. These can replace the synthetic analytical boundary conditions in the IC/BC loss terms.

### Priority 2 ΓÇö Short-term
**Extract 3D temperature from EEE-HPT binary PLT files.**

Install `pytecplot` or write a custom binary Tecplot parser to access `StaticTemperature_K` and `WallTemperature_K` from the four SURFDATA.plt files. This is currently the best source of 3D temperature data. It is a CFD simulation result, not an experiment ΓÇö this distinction must be maintained.

### Priority 3 ΓÇö Short-term
**Prepare IR dataset as validation source.**

Convert `T_IR [┬░C]` to Kelvin (+273.15). Map `x/D, y/D` to physical millimetres using the documented hole diameter D. Use as a 2D flat-plate surface validation source ΓÇö explicitly not as turbine blade labels.

### Priority 4 ΓÇö Medium-term
**Resolve Anemometry temperature references.**

Locate `Tpl` (plenum temperature) and `Tinf` (freestream temperature) from the original publication or companion dataset to convert `T'/(TplΓêÆTinf)` to absolute Kelvin.

### Scientific safety constraint
Before incorporating any real dataset as PINN training labels, explicitly document:
- Geometric compatibility (cascade Γëá flat plate Γëá HPT rotor)
- Coordinate system alignment
- Operating condition compatibility
- Physical assumptions made during preprocessing
- Clear labelling: `source = "real experiment"` vs `source = "CFD simulation"` vs `source = "synthetic"`

---

## Limitations

- EEE-HPT 3D temperature is confirmed in the PLT header but not numerically extracted.
- LS94 provides 2D surface Tw only; no span/Z variation available.
- IR temperature is 2D and from a flat-plate geometry, not a turbine blade.
- All existing PINN training, evaluation and physics-audit results are from **synthetic analytical data only**.
- No real-data PINN validation has been performed. No such claim is made.
