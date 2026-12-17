# AeroTwin – Day 6 Progress Report

**Date:** 2026-12-11
**Branch:** Thilagavathi
**Scope:** PINN test suite and Week 2 regression tests

---

## Day 6 Objective

Write and run independent tests for every Week 2 component:
autograd derivative correctness, PDE residual calculation,
initial/boundary condition losses, total loss composition,
PINN forward pass, checkpoint round-trip, and baseline vs PINN
physics audit. Also add a full LS94 real-data loader test suite
with fixture-based unit tests (no raw dataset required) and
integration tests (run when raw data is present).

---

## Activities Completed

### 1. Week 2 PINN Test Suite (`backend/testing/run_week2_tests.py`)

11 independent tests, all passing:

| # | Test | Result |
|---|---|---|
| 1 | Collocation generation (shape, domain, reproducibility, validation) | PASS |
| 2 | Autograd first derivatives — closed-form check (max error 0.0) | PASS |
| 3 | Autograd second derivatives — closed-form check (max error 0.0) | PASS |
| 4 | Residual of exact analytical solution ≈ 0 (mean\|f\| = 1.9e-06) | PASS |
| 5 | Residual matches closed-form expression (max error 0.0) | PASS |
| 6 | IC/BC losses ≈ 0 for perfect model; large for wrong model | PASS |
| 7 | Total loss = weighted sum of components (\|diff\| = 5.96e-08) | PASS |
| 8 | PINN forward pass (shape=(10,1), all finite) | PASS |
| 9 | Training reduces loss + checkpoint round-trip (identical restore) | PASS |
| 10 | Baseline vs PINN evaluation (PINN residual lower, all finite) | PASS |
| 11 | Trained PINN residual small but non-zero (0.0974, scale ~5) | PASS |

**Total: 11/11 passed**

### 2. LS94 Real-Data Loader Test Suite (`backend/testing/test_ls94_loader.py`)

Split into unit tests (always run, no raw data needed) and
integration tests (skipped with clear message when raw data absent):

**Unit tests (7) — fixture-based, no raw dataset required:**

| # | Test | Result |
|---|---|---|
| U1 | parse_thermal_file on fixture (invented values) | PASS |
| U2 | load_all_thermal with 2 fixture files (reps preserved) | PASS |
| U3 | join_conditions: exact match, no borrowing, None for unmatched | PASS |
| U4 | build_side_branches on 8-point fixture contour | PASS |
| U5 | map_s_to_xy: in-range mapped, out-of-range flagged False | PASS |
| U6 | verify_alignment: s_origin_assumed flag, within-branch check | PASS |
| U7 | PROVENANCE string format | PASS |

**Integration tests (7) — require local raw LS94 dataset:**

| # | Test | Result (with data) |
|---|---|---|
| I1 | TF010213.001 spot-check (all 17 fields verified) | PASS |
| I2 | All 94 files parse; 15 test IDs; 1598+1598 rows | PASS |
| I3 | Repetitions preserved — no averaging or discarding | PASS |
| I4 | Exact-code condition join; 21 unmatched; no borrowing | PASS |
| I5 | Real profile geometry: 403 points, suction/pressure branches | PASS |
| I6 | Full S→(X,Y) mapping; hole-exit S positions correct | PASS |
| I7 | Real vs synthetic provenance separation (flags correct) | PASS |

**Total: 14/14 passed (with raw data present)**  
**Total: 7/7 unit tests pass + 7/7 integration tests skip cleanly (without raw data)**

### 3. Test Verification Details

**Autograd derivatives verified against:**
```
T(x,y,z,t) = x² + 2y³ + 3sin(z) + 4e^t
dT/dx = 2x,  dT/dy = 6y²,  dT/dz = 3cos(z),  dT/dt = 4e^t
d²T/dx² = 2,  d²T/dy² = 12y,  d²T/dz² = -3sin(z)
```
All max errors = 0.0 (machine precision).

**Physics residual verified against:**
```
Exact analytical solution (documented in preprocessing.py):
T(x,y,z,t) = T_base + gx·x + gy·y + gz·z
             + A1·sin(πx)·sin(πy)·sin(πz)·exp(-k1·t)
             + A2·sin(2πx)·sin(πy)·exp(-k2·t)
mean|f| = 1.9e-06 (satisfies heat equation to machine precision)
```

**Checkpoint round-trip verified:**
- Loss decreases from 0.7532 → 0.1507 (60 training epochs).
- Restored model produces identical outputs to original
  (torch.allclose = True).

**Baseline vs PINN physics audit:**
- Baseline mean|f| = 3.79 (violates PDE)
- PINN mean|f| = 0.098 (enforces PDE, 39× better)

---

## Files Created

```
backend/testing/run_week2_tests.py    — 11-test PINN suite
backend/testing/test_ls94_loader.py  — 14-test LS94 suite (7U + 7I)
WEEK2_PROGRESS.md                     — detailed Week 2 technical report
DAY6_PROGRESS.md                      — this file
```

---

## Limitations

- Tests use CPU only (CUDA not tested; not available on this machine).
- Integration tests require local raw LS94 dataset (not committed).
- All PINN metrics are from the synthetic analytical heat-equation
  dataset, not real turbine measurements.

---

## Next Steps (Day 7)

- Mid-review physics audit documentation.
- Backend API endpoint for predictions.
- Frontend integration with live PINN predictions.
