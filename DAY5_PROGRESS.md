# AeroTwin – Day 5 Progress Report

**Date:** 2026-12-11
**Branch:** Thilagavathi
**Scope:** Dataset preprocessing and quality pipeline

---

## Day 5 Objective

Build a reliable, reusable dataset inspection, cleaning and
preprocessing pipeline for all five available AeroTwin datasets.
The pipeline detects missing values, flags anomalies, validates
quality, and normalises data while preserving all original
experimental measurements.

---

## Activities Completed

### 1. Dataset Inspector (`backend/utils/dataset_inspector.py`)

Implemented non-destructive inspection for all five datasets:

- **Tecplot ASCII (.dat):** header parsing, variable extraction,
  zone metadata (nodes, elements, i/j/k), sampled statistics per
  column (min, max, mean, NaN count, zero count), duplicate-row
  detection.
- **Binary STL:** 80-byte header, triangle count, file-size
  consistency check.
- **LS94 thermal files:** delegates to the existing Day-4 loader,
  adds quality checks (negative h, NaN, duplicate keys).
- **EEE_Files CAD:** file inventory and size reporting.

Datasets inspected and their key findings:

| Dataset | Variables | NaN in sample | Notes |
|---|---|---|---|
| PIV_BR1 / BR2 | 22 (X/D, Y/D, Z/D, U, V, W, …) | 0 | Temp/Temp′ columns are zero-filled |
| IR_BR1 / BR2 | 4 (T_IR, eta_IR, x/D, y/D) | 0 | Real surface temperature [°C] |
| Anem_CL_BR1/2 | 24 (Tu, Pt, Ps, rho, x/D…) | 0 | Temperature is normalised ratio |
| Anem_XP_BR1/2 | 23 | 0 | Same as above |
| LS94 | S [mm], Tw [K], h [W/m²K] | 0 | 3 negative-h values flagged |
| EEE_Files CAD | Geometry only | — | hpt.STL, 11 CAD files |

### 2. Data Quality Module (`backend/utils/data_quality.py`)

Implemented independent, testable quality functions:

- `find_missing(records, field, sentinel)` — NaN / None / sentinel
  detection in dicts.
- `find_missing_in_rows(rows, col_index, sentinel)` — same for
  flat row-tuples.
- `flag_out_of_range(rows, col_index, lo, hi)` — range validation.
- `flag_negative(rows, col_index)` — negative value detection.
- `find_duplicates(rows, key_cols)` — duplicate key detection.
- `ls94_quality_report(records)` — full LS94 quality audit:
  NaN in Tw/h, negative-h flagging, duplicate-key detection.
- `filter_flagged_rows(rows, flagged_indices)` — returns a copy
  with flagged rows removed (original unchanged).
- `minmax_params(values)` / `minmax_transform` / `minmax_inverse`
  — min-max normalisation with exact inverse.
- `save_normalisation_params` / `load_normalisation_params` — JSON
  persistence of scaling parameters.
- `preprocess_ls94(records, exclude_negative_h, save_norm_path)`
  — end-to-end LS94 preprocessing pipeline: quality check →
  optional negative-h exclusion → flatten → normalise →
  return raw + normalised arrays alongside parameters.

### 3. LS94 Quality Findings (real experimental data)

| Check | Result |
|---|---|
| Total rows | 3,196 (1,598 SS + 1,598 PS) |
| NaN in Tw | 0 |
| NaN in h | 0 |
| Negative h values | 3 (flagged, NOT silently removed) |
| Duplicate measurement keys | 0 |
| Tw range | 288.6 – 305.9 K |
| h range | −492.73 – 1,428.66 W/m²K |

The 3 negative-h rows are physical anomalies or sensor artefacts.
They are recorded and flagged; callers decide whether to exclude them.
No measurement was deleted or modified.

### 4. Normalisation

Min-max normalisation implemented with:
- Parameters computed from training data only (no leakage).
- Original values always preserved.
- Exact inverse transform verified.
- Parameters saved as JSON for reproducibility.

---

## Limitations

- Full numerical extraction of large Tecplot `.dat` files
  (PIV: 140×72×25 = 252,000 points per file) uses header-only
  sampling to avoid memory issues. Full extraction deferred.
- EEE-HPT-2_Stage binary `.plt` files require `pytecplot` for full
  numeric extraction; metadata confirmed from ASCII preamble.
- Anemometry temperature column (`T′/(Tpl−Tinf)`) is a normalised
  ratio; absolute Kelvin conversion requires `Tpl` and `Tinf`
  reference values not provided in the files.
- PIV `Temp` column is zero-filled and not usable as a temperature
  label.

---

## Files Created

```
backend/utils/dataset_inspector.py
backend/utils/data_quality.py
DAY5_PROGRESS.md
```

---

## Next Steps (Day 6)

- Build the full dataset-splitting pipeline (spatial/group-based).
- Extend normalisation to EEE-HPT and IR datasets.
- Write pytest tests for the quality and normalisation functions.
- Add full numerical extraction for the IR dataset (307,200 points).
