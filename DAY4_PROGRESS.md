# AeroTwin – Day 4 Progress Report

**Date:** 2026-12-08
**Branch:** Thilagavathi
**Scope:** LS94 real-data inspection, loader implementation, geometry
mapping and validation

---

## Day 4 Objective

Inspect the available LS94 experimental dataset, build a clean modular
loader that preserves every experimental measurement exactly as
supplied, verify S-to-(X,Y) geometry mapping, and lay the foundation
for using real data in later PINN validation.

---

## Activities Completed

### 1. Dataset inspection

Inspected all LS94 assets directly (file parsing + Excel reading):

**Thermal test files (`backend/data/raw/ls94_thermal/`, 94 files)**

| Property | Value |
|---|---|
| Files parsed | 94 |
| Distinct test IDs | 15 (TF010213 … TF290113) |
| Repetitions total | 94 (all preserved, nothing merged) |
| Suction rows total | 1,598 |
| Pressure rows total | 1,598 |
| Rows per file | 17 suction + 17 pressure |
| Columns per row | S [mm], Tw_in [K], h [W/m²K] |

Header block per file: test conditions (T01 [K], P1 [Pa], P01 [Pa],
Tu [%], M2s, Re2s, Tw_av_initial [K]) and per-blade coolant
conditions (Pinf, T0c [K], P0c [Pa], m_c [g/s], rho_c, BR, I, Cd
for blades 2/3/4).

Measured temperature range across all files: **Tw_in = 288.6–305.9 K**
(initial wall temperature). NOT the same quantity as the PINN's
predicted temperature field (see Limitations).

**tests_list.xls (6 sheets)**

73 exact-code matches across the thermal sheets (`Thermal_no_inj`,
`Thermal_SS`, `Thermal_PS`). TF150113 (11 repetitions) is absent from
the source database — noted, records kept with file-header conditions,
no conditions borrowed from other repetitions.

**coordinates_LS94.xlsx (4 sheets)**

- 403 ordered blade profile points, two coordinate configurations
  (X-Y and staggered). X range 0–67.80 mm, Y range 0–18.69 mm;
  chord ≈ 67.65 mm (consistent with README).
- Cooling-system coordinates for suction- and pressure-side hole rows
  and feeding chambers (2 rows × 2 sides + chambers).

### 2. Loader implementation (`backend/data_loaders/ls94_loader.py`)

Modular loader preserving all experimental detail:

| Function | Purpose |
|---|---|
| `parse_thermal_file` | Full parse: conditions, coolant block, (S, Tw, h) per side |
| `load_all_thermal` | Parse all 94 files; return records + summary |
| `load_test_conditions` | Load tests_list.xls → condition dict keyed by exact code |
| `join_conditions` | Exact-code join; never borrows from other repetitions |
| `load_profile` | Blade contour points from xlsx |
| `build_side_branches` | Segment contour into suction/pressure; compute arc lengths |
| `map_s_to_xy` | Linear interpolation S → (X, Y) on each branch |
| `s_position_of_point` | Reverse lookup: nearest-point arc position |
| `verify_alignment` | Alignment diagnostics for the assumed S origin |
| `export_consolidated` | Write full consolidated JSON (local only) |

### 3. S → (X, Y) geometry mapping

The LS94 measurements use a **curvilinear surface coordinate S [mm]**
measured from a reference point along each blade side. The blade profile
in the spreadsheet is a 403-point ordered contour in X-Y coordinates.

**Segmentation**: leading-edge (minimum X, index 25) to trailing-edge
(maximum X, index 204) forward → suction side (mean Y = 13.5 mm);
reverse → pressure side (mean Y = 3.6 mm).

**Branch lengths**: suction 76.61 mm, pressure 75.21 mm (total
contour ≈ 151.8 mm).

**Origin assumption**: S = 0 assumed at the leading edge (stagnation
region). This is **consistent** with all available data:
- First suction tap: S = 0.00 mm ✓
- First pressure tap: S = 1.51 mm ✓ (TE side, slight offset)
- All 1598+1598 measured S values fall inside their branch lengths ✓
- Cooling-hole exits at their documented (X, Y) positions map to:
  - SS row 1: S = 7.26 mm, row 2: S = 9.19 mm
  - PS row 1: S = 20.09 mm, row 2: S = 22.75 mm
  - The h distribution shows a sharp increase (bump) downstream of
    these S positions (suction ~23 mm, pressure ~21–28 mm), which is
    physically consistent with coolant injection.

**Limitation explicitly stated**: the S-origin is consistent with
all checks but is NOT definitively confirmed by any supplied
document. Mapped coordinates are flagged `s_origin_assumed` in every
output.

### 4. Test suite (`backend/testing/test_ls94_loader.py`) — 7/7 passed

| # | Test | Result |
|---|---|---|
| 1 | TF010213.001 spot-check (conditions, coolant, rows) | PASS |
| 2 | All 94 files parse; 15 test IDs; 1598+1598 rows | PASS |
| 3 | Repetitions preserved — no averaging or discarding | PASS |
| 4 | Exact-code condition join; unmatched reported, not borrowed | PASS |
| 5 | Profile geometry: 403 points, suction/pressure branches | PASS |
| 6 | S→(X,Y): monotonic, on-contour, hole-exit positions correct | PASS |
| 7 | Real/synthetic provenance separation (flags correct) | PASS |

### 5. Week 2 regression tests — 11/11 still passing

No Day 1–3 functionality was modified.

---

## TF010213.001 Spot-Check Results

| Field | Expected (from raw file) | Parsed |
|---|---|---|
| test_id | TF010213 | ✓ |
| repetition | 1 | ✓ |
| T01 [K] | 407.4 | 407.4 |
| P1 [Pa] | 258 056 | 258 056 |
| Tu [%] | 5.3 | 5.3 |
| M2s | 0.828 | 0.828 |
| Re2s | 1 639 345 | 1 639 345 |
| Tw_av_initial [K] | 293.2 | 293.2 |
| Coolant blades | 2, 3, 4 | ✓ |
| Blade 2 T0c [K] | 302.7 | 302.7 |
| Blade 2 BR | 1.155 | 1.155 |
| Blade 4 Cd | 0.655 | 0.655 |
| Suction rows | 17 | 17 |
| Pressure rows | 17 | 17 |
| SS first row | S=0, Tw=291.6, h=898.51 | ✓ |
| SS last row | S=57.1, h=908.84 | ✓ |
| PS first row | S=1.51, Tw=293.2, h=830.26 | ✓ |

---

## What LS94 Data Can and Cannot Provide

**CAN provide (confirmed):**
- Real blade-surface initial wall temperatures Tw_in [K] per S [mm]
  per test condition.
- Real convective heat-transfer coefficient h [W/m²K] per S [mm].
- Full test-condition metadata (Mach, Reynolds, Tu, blowing ratio).
- 2D blade surface coordinates after S → (X, Y) mapping (provisional
  origin).

**CANNOT provide (explicitly stated):**
- 3D temperature field (all measurements are 1D along the surface).
- Time-dependent temperature evolution (Tw_in is a pre-test snapshot).
- Dense (X, Y, Z, t) labels for direct PINN training.
- Span-wise variation (single-passage, 2D cascade).

**Intended future use:**
- Boundary conditions for PINN surface Tw loss (instead of the
  synthetic analytical values used in Day 3).
- Validation of PINN predictions at blade-surface measurement
  locations.
- h distribution as a physically-grounded constraint target.

---

## Files Created and Modified

**New files (Day 4):**
```
backend/data_loaders/__init__.py
backend/data_loaders/ls94_loader.py
backend/testing/test_ls94_loader.py
DAY4_PROGRESS.md
```

**Modified files:**
```
backend/requirements.txt    (+openpyxl>=3.1, xlrd>=2.0)
README.md                   (+Day 4 progress section)
```

**Generated (local only, NOT for GitHub):**
```
backend/data/processed/ls94/ls94_thermal_consolidated.json
```

---

## Limitations

1. TF150113 (11 reps) has no matching entry in tests_list.xls. Its
   file-header conditions are preserved; tests_list field is null.
   This gap is in the source database, not a parser error.
2. The S-origin (LE) is consistent with all checks but not
   definitively verified by a supplied document. All mapped
   coordinates carry the `s_origin_assumed` flag.
3. The blade profile is 2D (Z = 0 for all points). Span-wise
   mapping requires additional geometry not provided in the dataset.
4. Measured Tw_in values (288–306 K) partially overlap with the
   synthetic training range, so provenance separation relies on the
   `source` flag and module separation, not on disjoint value ranges.

---

## Next Steps (Day 5)

- Replace PINN surface boundary-condition targets (currently the
  synthetic analytical solution) with the LS94 Tw_in measurements.
- Investigate scaling/non-dimensionalisation of the LS94 domain
  (mm → normalised, K → normalised) to match the PINN input space.
- Span-wise extension: explore whether a 3D assumption
  (uniform span) is physically justifiable for the cascade geometry.
- Verify alignment using the staggered-configuration coordinates or
  any additional documentation about the S-origin convention.
