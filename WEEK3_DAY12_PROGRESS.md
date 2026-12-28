# AeroTwin – Week 3 Day 12: LS94 Boundary Condition Suitability Audit

**Date:** 2026-12-21  
**Branch:** Thilagavathi  
**Scope:** Read-only inspection of the LS94 experimental thermal dataset to
determine suitability as PINN boundary conditions.

**No datasets, source files or model checkpoints were modified during this audit.**

---

## 1. Dataset Analysis

### File inventory

| Property | Value |
|---|---|
| Thermal test files | 94 ASCII `.txt` files |
| Test IDs | 15 (`TF010213` … `TF290113`) |
| Total repetitions | 94 (all preserved, none averaged) |
| Rows per file | 17 suction + 17 pressure (consistent in all 94 files) |
| Total suction rows | **1,598** |
| Total pressure rows | **1,598** |
| Repetitions per test | min=1, max=11 |

### Columns per measurement row (per blade side)

| Column | Unit | Description |
|---|---|---|
| S | mm | Curvilinear surface abscissa from leading edge |
| **Tw_in** | **K** | **Initial wall temperature prior to test start** |
| h | W/m²K | Local convective heat-transfer coefficient |

### Test-condition metadata (file header)

| Variable | Unit | Range in dataset |
|---|---|---|
| T01 | K | 316.2 – 426.2 |
| Tu | % | 5.3 (all thermal files in this group) |
| M2s | — | 0.123 – 1.957 |
| Re2s | — | 463,062 – 505,390,628 |
| Tw_av_initial | K | 290.5 – 295.6 |

---

## 2. Temperature Analysis — Tw_in [K]

### Physical meaning (confirmed from LS94 README.docx)

> *"Twav,in is the vane average wall temperature prior to the test start
> (shutter opening). This parameter can be employed as initial boundary
> conditions within a transient simulation, replicating exactly the
> experiment."*

**Tw_in is the PRE-TEST blade temperature — the initial thermal state before
hot gas flow begins.** It is NOT the steady-state wall temperature during heat
transfer. This distinction is critical for correct PINN usage.

### Statistical summary (from all 3,196 rows)

| Statistic | Value |
|---|---|
| NaN count | **0** |
| Range | 288.60 – 305.90 K |
| Mean | 292.22 K |
| Standard deviation | 1.455 K |
| Median | 292.10 K |
| 5th / 25th / 75th / 95th percentile | 290.1 / 291.1 / 293.1 / 295.0 K |

### Key observations

- Tw_in is **near ambient temperature** (~292 K), consistent with a blade
  that cooled to room temperature before the experiment.
- Mean inlet temperature T01 = 410.2 K → mean driving temperature difference
  **ΔT = T01 − Tw_in ≈ 118 K**.
- Very low variability (σ = 1.45 K) across all 94 tests — consistent
  pre-test protocol.
- SS Tw_in: 288.6 – 297.7 K; PS Tw_in: 289.2 – 305.9 K.

---

## 3. Heat-Transfer Coefficient Analysis — h [W/m²K]

### Statistical summary

| Statistic | Value |
|---|---|
| NaN count | **0** |
| Range | −492.73 – 1,428.66 W/m²K |
| Mean (all rows) | 646.00 W/m²K |
| Standard deviation | 198.29 W/m²K |
| Positive values | 3,193 / 3,196 |
| Positive range | 3.16 – 1,428.66 W/m²K |

### Negative h values — 3 anomalous rows

| File | Side | S [mm] | Tw_in [K] | h [W/m²K] |
|---|---|---|---|---|
| `TF110113.007.txt` | SS | 53.70 | 292.3 | **−10.06** |
| `TF150113.005.txt` | SS | 33.26 | 289.9 | **−492.73** |
| `TF201212.004.txt` | SS | 50.29 | 293.0 | **−24.42** |

**Physical interpretation:** h = q / (T_wall − T_reference). A negative h
implies the wall is cooler than the reference gas, or a measurement artefact
near a cooling hole exit (reversed heat flux). The TF150113.005 value
(−492.73 W/m²K) is likely a sensor artefact given its extreme magnitude.

**Decision:** These 3 rows must be **excluded from any PINN loss computation**
without additional experimental justification.

### Derivable heat flux

Using Newton's law of cooling: `q_wall = h × (T01 − Tw_in)` for positive-h rows.

| Statistic | Value |
|---|---|
| q_wall range [W/m²] | 357 – 172,154 |
| q_wall mean [W/m²] | 76,410 |
| q_wall stdev [W/m²] | 25,962 |

---

## 4. Suction and Pressure Side Analysis

| Property | Suction Side | Pressure Side |
|---|---|---|
| S range [mm] | 0.00 – 57.10 | 1.51 – 63.30 |
| Tw_in range [K] | 288.60 – 297.70 | 289.20 – 305.90 |
| h range [W/m²K] | −492.73 – 1,224.48 | 3.16 – 1,428.66 |
| h mean [W/m²K] | **719.99** | **572.01** |
| Negative h count | **3** | **0** |

**Key finding:** Suction-side h (mean 720 W/m²K) > Pressure-side h (mean
572 W/m²K). This is physically expected — the suction surface sees higher
flow acceleration and turbulence. All 3 negative-h values are on the
suction side.

---

## 5. Boundary Condition Suitability

| BC Type | Verdict | Detail |
|---|---|---|
| **Initial condition (Dirichlet, t=0)** | ✅ **PASS** | Tw_in [K] provides T(x,y,t=0) at ~17 pts/side. Use as PINN IC loss: `L_IC = Σ\|T_PINN(xᵢ,yᵢ,0) − Tw_in,i\|²` |
| **Surface heat flux (Neumann, t=0)** | ⚠️ **PARTIAL** | Derivable as q=h(T01−Tw_in). Requires Newton's cooling assumption. Valid at t=0 only. Not time-resolved. |
| **Steady-state Dirichlet BC** | ❌ **FAIL** | Tw_in is PRE-TEST. No steady-state surface temperature in this dataset. |
| **3D volume BC** | ❌ **FAIL** | 2D surface only. No Z/span coordinate. |
| **PINN IC loss term** | ✅ **PASS** | Scientifically appropriate. Add `L_IC_real` targeting Tw_in at the 34 mapped surface points per test. |
| **Time-resolved surface T** | ❌ **FAIL** | Only t=0 snapshot available. |

---

## 6. Coordinate Compatibility

| Property | Value |
|---|---|
| LS94 coordinate | S [mm] — curvilinear arc length from leading edge |
| PINN coordinate | X, Y ∈ [0,1] normalised (dimensionless unit cube) |
| Mapping available | ✅ `S → (X,Y)` via `build_side_branches()` in `ls94_loader.py` |
| Blade profile | 403 XY points, X=[0, 67.8] mm, Y=[0, 18.7] mm |
| Suction arc covered | 57.1 / 76.6 mm = **75%** |
| Pressure arc covered | 63.3 / 75.2 mm = **84%** |
| Measurement density | 17 pts/side — sparse (≈1 per 4.5 mm arc) |
| Z/span dimension | ❌ NOT in LS94 — Z=const assumption required |
| S-origin assumption | Leading-edge stagnation — consistent, not doc-verified |

---

## 7. Missing Information

| Missing element | Impact |
|---|---|
| Steady-state Tw_steady | Cannot use as steady Dirichlet BC |
| Z/span coordinate | 3D PINN needs Z=const (midspan) assumption |
| Time-resolved Tw(t) | Only t=0 available; no transient BC history |
| Absolute heat flux q | Derivable via Newton's law but indirect |
| Conductivity k | Required for Neumann form `∂T/∂n = q/k` |
| Tpl and Tinf | Needed to convert Anemometry T ratio to K |

---

## 8. PASS / PARTIAL / FAIL Assessment

| Requirement | Result |
|---|---|
| Dataset integrity (94 files, 3,196 rows, 0 NaN) | ✅ PASS |
| Tw_in physical meaning confirmed | ✅ PASS |
| h analysis and negative values explained | ✅ PASS |
| Suction/Pressure side analysis | ✅ PASS |
| Initial-condition suitability | ✅ PASS |
| Neumann BC suitability | ⚠️ PARTIAL |
| Steady-state BC suitability | ❌ FAIL |
| 3D/span BC suitability | ❌ FAIL |
| Coordinate mapping | ⚠️ PARTIAL |
| Scientific honesty preserved | ✅ PASS |

---

## 9. Recommendations for Day 13

### Priority 1 — Implement LS94 initial-condition loss

Map `Tw_in(S)` → `Tw_in(X,Y)` using the existing `build_side_branches()`
mapping. Add to PINN training:

```
L_IC_real = Σᵢ |T_PINN(xᵢ, yᵢ, 0) − Tw_in,i|²
```

Starting weight `λ_IC_real = 1.0`. Label as "experimentally-informed initial
conditions", NOT "experimental validation".

### Priority 2 — Neumann BC from h distribution

Derive `q_wall = h × (T01 − Tw_in)` for all 3,193 positive-h rows.
Test the relaxed Newton form:

```
L_Newton = Σᵢ |h_i × (T_PINN(xᵢ, yᵢ, 0) − T01_i) − q_i|²
```

### Priority 3 — Exclude negative-h rows

Exclude TF110113.007 (SS, S=53.7, h=−10.06), TF150113.005 (SS, S=33.26,
h=−492.73) and TF201212.004 (SS, S=50.29, h=−24.42) from all loss terms.

### Priority 4 — Span assumption

Use Z = 0.5 (midspan) for all LS94 measurements in the 3D PINN. Document
explicitly.

### Priority 5 — Start with TF010213 group

9 repetitions, Tu=5.3%, higher Re, higher T01 — closest to HPT conditions.

---

## Completion Report

**Day 12 objective achieved:** LS94 provides **experimentally-informed
initial conditions** (Tw_in at t=0) and approximate Neumann constraints
(derived q = h×ΔT). These can enrich the PINN loss without claiming
experimental validation.

**Key scientific finding:** Tw_in is confirmed as the pre-test blade
temperature from the official README — an initial condition, not a
steady-state BC.

**Remaining limitations:** Domain normalisation mismatch (mm vs [0,1]),
Z=const span assumption, and no time-resolved temperature history remain
as blockers for full experimental integration.
