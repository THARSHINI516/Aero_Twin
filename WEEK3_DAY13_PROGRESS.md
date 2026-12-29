# AeroTwin – Week 3 Day 13: EEE-HPT 3D Temperature Data Extraction

**Date:** 2026-12-21  
**Branch:** Thilagavathi  
**Scope:** Read-only inspection and partial extraction of EEE-HPT CFD surface data.

**No original files were modified during this audit.**

---

## 1. Dataset Files Inspected

### PLT surface data files (primary target)

| File | Size | Format | Temperature variables |
|---|---|---|---|
| `EEE-HPT-0-SURFDATA.plt` | 1,228 KB | Tecplot TDV112 binary | StaticTemperature[K], WallTemperature[K] |
| `EEE-HPT-1-SURFDATA.plt` | 1,228 KB | Tecplot TDV112 binary | StaticTemperature[K], WallTemperature[K] |
| `EEE-HPT-2-SURFDATA.plt` | 1,228 KB | Tecplot TDV112 binary | StaticTemperature[K], WallTemperature[K] |
| `EEE-HPT-3-SURFDATA.plt` | 1,318 KB | Tecplot TDV112 binary | StaticTemperature[K], WallTemperature[K] |

### SZPLT volume data files (alternative)

| File | Size | Format |
|---|---|---|
| `EEE-HPT-0.szplt` | 17,272 KB | Tecplot SZPLT sub-zone format |
| `EEE-HPT-1.szplt` | 17,272 KB | Tecplot SZPLT sub-zone format |
| `EEE-HPT-2.szplt` | 17,272 KB | Tecplot SZPLT sub-zone format |
| `EEE-HPT-3.szplt` | 19,303 KB | Tecplot SZPLT sub-zone format |

### Supporting files (readable without special libraries)

| File | Contents |
|---|---|
| `EEE-HPT.json` | 1D CFD design conditions: T0, T, P0, massflow per blade row |
| `csv/*.csv` (19 files) | Blade section geometry: x, rtheta, r in mm |
| `AIRFOIL.INPUTS` | 3D blade profile coordinates: 5 spanwise sections × ~798 nodes |

---

## 2. File Format and Extraction Method

### PLT files

All four SURFDATA.plt files begin with the magic bytes `#!TDV112` —
**confirmed as Tecplot binary format TDV112**.

Variable names were successfully extracted from the binary header using
a custom int32-character reader (TDV112 encodes strings as sequences
of 4-byte integers):

```
SurfData, X, Y, Z, StaticPressure[kPa], StaticTemperature[K],
HeatFlux[Kcal/M^2/H], Y+, WallTemperature[K], SkinFriction,
SkinFriction-X, SkinFriction-Y, SkinFriction-Z,
Area-X[mm^2], Area-Y[mm^2], Area-Z[mm^2],
WallVelocity-X[m/s], WallVelocity-Y[m/s], WallVelocity-Z[m/s]
```

**19 variables confirmed in all 4 PLT files.** Same variable list in
all files — consistent structure.

The file contains **3 zones per file**:
- Zone 1: `Airfoil SurfData` — primary blade surface
- Zone 2: `Wall SurfData` — additional wall surface
- Zone 3: `Wall SurfData` — additional wall surface

### SZPLT files

SZPLT files begin with `#!SZPLT 105BF $Revision`. This is Tecplot's
sub-zone binary format — **not HDF5**. It cannot be opened with h5py.

### Extraction status

| Method | Status | Reason |
|---|---|---|
| Variable names from PLT header | ✅ **SUCCESSFUL** | Custom int32 parser |
| Numerical float data from PLT | ❌ **BLOCKED** | Requires `pytecplot` |
| SZPLT via h5py | ❌ **BLOCKED** | Not HDF5 format |
| pytecplot installation | ❌ **FAILED** | Not available via pip on this machine |
| CSV geometry extraction | ✅ **SUCCESSFUL** | Plain text, no library needed |
| `EEE-HPT.json` 1D conditions | ✅ **SUCCESSFUL** | Standard JSON |
| `AIRFOIL.INPUTS` geometry | ✅ **SUCCESSFUL** | Plain text |

---

## 3. Variables and Units

| Variable | Unit | Physical meaning |
|---|---|---|
| X | mm | Axial coordinate |
| Y | mm | Tangential coordinate |
| Z | mm | Radial/spanwise coordinate |
| StaticPressure | kPa | Local static pressure on blade surface |
| **StaticTemperature** | **K** | **Local static temperature on blade surface** |
| HeatFlux | Kcal/M²/H | Surface heat flux (note: not SI — conversion needed) |
| Y+ | — | Dimensionless wall distance (turbulence quality metric) |
| **WallTemperature** | **K** | **Wall (blade surface) temperature** |
| SkinFriction | — | Magnitude of wall shear stress |
| SkinFriction-X/Y/Z | — | Directional skin friction components |
| Area-X/Y/Z | mm² | Surface element area components |
| WallVelocity-X/Y/Z | m/s | Velocity at wall (should be ~0 for no-slip) |

**Note on HeatFlux units:** 1 Kcal/M²/H = 1.163 W/m² — conversion
factor must be applied before comparison with LS94 h×ΔT values.

---

## 4. Extraction Statistics

### Numerical extraction result: BLOCKED

Full numerical data could not be extracted from the PLT binary files
because `pytecplot` is not installed and no alternative binary parser
for TDV112 float data was available.

**This is an honest blocker — no numerical data was fabricated.**

### What WAS successfully extracted

**From `EEE-HPT.json` (1D CFD design conditions):**

| Blade row | Type | T0_mean [K] | T_mean [K] | P0_mean [Pa] |
|---|---|---|---|---|
| Inlet | — | 1,588.0 | 1,585.5 | 2,000,000 |
| Stage 0 Stator | HPT vane 1 | 1,588.0 | 1,514.6 | 1,980,397 |
| Stage 0 Rotor | HPT blade 1 | 1,460.1 | 1,446.8 | 1,339,061 |
| Stage 1 Stator | HPT vane 2 | 1,460.3 | 1,084.0 | 1,263,727 |
| Stage 1 Rotor | HPT blade 2 | 1,111.7 | 1,079.6 | 403,870 |
| Outlet | — | 1,112.0 | 1,079.8 | 404,027 |

**Key design conditions:**
- Inlet total temperature T0 = **1,588 K**
- Outlet static temperature = **1,079 K**
- Total temperature drop across both stages = **~508 K**
- Total massflow = **49.48 kg/s**

**From CSV blade sections (19 files):**
- 19,000 blade surface geometry points (1,000 per file)
- x (axial): 248.26 – 255.81 mm
- r (radial): 12.22 – 15.02 mm
- rtheta (tangential): −2.44 – 0.48 mm
- Duplicate coordinate triples: 19 (minor)

---

## 5. Temperature Analysis

### Expected temperature range (from JSON 1D conditions)

The CFD simulation operates at **real gas-turbine temperatures**:

| Location | Temperature |
|---|---|
| Combustor inlet T0 | **1,588 K** |
| HPT Stage 1 rotor inlet | ~1,460 K |
| HPT Stage 1 rotor exit | ~1,447 K |
| HPT Stage 2 stator passage | ~1,084 K |
| HPT Stage 2 rotor exit | ~1,080 K |

This is fundamentally different from the existing PINN's synthetic
domain (277–376 K). **No mixing of these temperature ranges is
permitted without explicit normalisation and justification.**

### Zone identification (what files 0–3 correspond to)

From `EEE-HPT.json` blade_rows and `blade0–3.agf` filenames:

| File | Blade row | Type |
|---|---|---|
| `EEE-HPT-0-SURFDATA.plt` | blade0 | HPT Stage 0 stator (vane) |
| `EEE-HPT-1-SURFDATA.plt` | blade1 | HPT Stage 0 rotor |
| `EEE-HPT-2-SURFDATA.plt` | blade2 | HPT Stage 1 stator (vane) |
| `EEE-HPT-3-SURFDATA.plt` | blade3 | HPT Stage 1 rotor |

### Surface vs volume data

The PLT files are **surface data** (`SURFDATA` in filename and zone
names). They represent the blade wall surfaces — not the full 3D flow
volume. The SZPLT files likely contain the full volume field.

---

## 6. Data Quality Results

| Check | Result |
|---|---|
| File integrity (magic bytes confirmed) | ✅ All 4 PLT files are valid TDV112 |
| Variable names extracted | ✅ 19 variables confirmed per file |
| Numerical values extracted | ❌ BLOCKED (pytecplot required) |
| NaN / non-finite values | ⚠️ UNKNOWN (data not extracted) |
| Duplicate coordinates | ✅ 19 duplicates in CSV (negligible) |
| Temperature units | ✅ K confirmed from variable name |
| HeatFlux units | ⚠️ Kcal/M²/H — requires conversion to W/m² |
| Coordinate units | ✅ mm confirmed from CSV and AIRFOIL.INPUTS |

---

## 7. 3D Visualisation Findings

**Direct visualisation: NOT POSSIBLE without pytecplot**

What could be done without pytecplot:

- Blade section geometry (CSV) can be plotted in cylindrical or
  Cartesian coordinates — 19,000 points spanning 5 spanwise sections.
- AIRFOIL.INPUTS provides 3D blade profile at 5 spanwise heights,
  ~798 nodes each = ~3,990 points per blade row.
- Temperature distribution cannot be visualised until float data is
  extracted from the PLT binary.

---

## 8. PINN Compatibility Assessment

| Requirement | EEE-HPT CFD | Assessment |
|---|---|---|
| Spatial X, Y, Z | ✅ mm — 3D coordinates | ✅ PASS (after normalisation) |
| Temperature in Kelvin | ✅ StaticTemperature[K], WallTemperature[K] | ✅ PASS |
| Time dimension | ❌ Steady-state CFD (no time) | ❌ FAIL |
| Dense 3D T labels | ⚠️ Present in PLT but not extracted | ⚠️ PARTIAL |
| Normalisation to [0,1] | Required: X,Y,Z in mm → [0,1] | Feasible |
| Temperature range compatibility | 1,079–1,588 K vs PINN 277–376 K | ⚠️ **MISMATCH** |
| Data type | CFD simulation — not experiment | Must be labelled |
| PINN training labels | ⚠️ Could be used AFTER extraction | PARTIAL |
| Boundary conditions | ⚠️ Wall T suitable for surface BC | PARTIAL |
| Independent validation | ❌ Same CFD as domain design | Not recommended |

**Critical finding — temperature domain mismatch:**

The EEE-HPT CFD temperatures (1,079–1,588 K) are **completely outside**
the existing PINN's synthetic training domain (277–376 K). Using these
values directly as PINN labels would require **retraining the PINN on
the HPT temperature scale**, or applying explicit normalisation per
dataset. This must be designed carefully.

---

## 9. Limitations and Recommendations for Day 14

### Blockers

1. **pytecplot not installed** — Full numerical extraction from PLT
   binary files is impossible without it.  
   **Resolution:** `pip install pytecplot` (requires Tecplot 360 EX
   licence OR use the data-only mode: `pytecplot.data` works without
   a GUI licence on some versions).

2. **SZPLT is not HDF5** — h5py cannot open it. The SZPLT format
   is proprietary Tecplot sub-zone format.  
   **Resolution:** pytecplot is the only supported reader.

3. **Temperature domain mismatch** — EEE-HPT CFD uses 1,079–1,588 K;
   the PINN was trained on 277–376 K synthetic data. Direct use as
   training labels requires normalisation design.

### Recommendations

**Priority 1 — Install pytecplot:**
```
pip install pytecplot  # may require Tecplot 360 EX on PATH
```
Or use the batch data extraction mode:
```python
import tecplot as tp
tp.session.connect()   # connects to running Tecplot instance
```

**Priority 2 — Alternative: write a custom TDV112 float parser**  
The header structure is now mapped. The data section starts at a
known byte offset. TDV112 stores float data as IEEE-754 single or
double precision in block format. A minimal parser can be written
to extract the float arrays without pytecplot.

**Priority 3 — After extraction, normalise carefully:**
- Normalise X,Y,Z from mm to [0,1] using the blade bounding box.
- Normalise WallTemperature[K] using [T_min_hpt, T_max_hpt] — do NOT
  use the existing synthetic scalers (277 K, 376 K).
- Label all EEE-HPT data as "CFD simulation" in every output.

**Priority 4 — Use AIRFOIL.INPUTS as geometry fallback:**  
The AIRFOIL.INPUTS file contains 3D blade coordinates without any
special library. These can provide the mesh structure for Day 14
geometry mapping even without PLT extraction.

---

## PASS / PARTIAL / FAIL Checklist

| Requirement | Result |
|---|---|
| Files located and identified | ✅ PASS |
| File format determined (TDV112 binary) | ✅ PASS |
| Variable names extracted | ✅ PASS |
| Units identified | ✅ PASS |
| Blade row identification | ✅ PASS |
| Numerical extraction | ❌ FAIL — pytecplot required |
| Temperature statistics | ❌ FAIL — data not extracted |
| Heat-flux statistics | ❌ FAIL — data not extracted |
| NaN / quality check | ❌ FAIL — data not extracted |
| 3D T distribution analysis | ❌ FAIL — data not extracted |
| PINN compatibility documented | ✅ PASS |
| Temperature domain mismatch identified | ✅ PASS |
| Extraction blocker documented honestly | ✅ PASS |
| Recommendation for next step | ✅ PASS |
| No data fabricated | ✅ PASS |
| No files modified | ✅ PASS |

---

## Completion Summary

**Day 13 objective:** Extract and analyse EEE-HPT 3D temperature data.

**Achieved:**
- All 4 PLT files confirmed as valid TDV112 binary (magic `#!TDV112`).
- All 19 variable names extracted from binary headers including
  `StaticTemperature[K]` and `WallTemperature[K]`.
- Blade row identification: files 0–3 correspond to HPT Stator 1,
  Rotor 1, Stator 2, Rotor 2 of the GE EEE 2-stage HPT.
- Design operating conditions extracted from JSON: T0=1,588 K inlet,
  T≈1,079 K outlet, massflow=49.5 kg/s.
- 19,000 blade geometry points extracted from 19 CSV files.
- h5py installed (3.16.0) for future extraction attempts.

**Not achieved (honest):**
- Numerical float data from PLT files — blocked by missing pytecplot.
- Temperature statistics — cannot fabricate.

**Critical scientific finding:**  
EEE-HPT CFD temperatures (1,079–1,588 K) are ~4–5× higher than the
existing PINN's synthetic training domain (277–376 K). Integration
requires new normalisation, potential PINN retraining, and explicit
labelling of all CFD-sourced data.
