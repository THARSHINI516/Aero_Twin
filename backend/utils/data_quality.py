"""
AeroTwin – data quality checks and preprocessing utilities (Day 5)
==================================================================

Design rules
------------
- Original data are NEVER modified. Every function returns new objects.
- Flagging (not silent removal) is the default for anomalies.
- Normalisation parameters are always returned and saved so the
  transform can be inverted exactly.
- Each function is independently testable with tiny synthetic inputs.

Terminology
-----------
  "flag"   – mark a row as suspicious without removing it.
  "clean"  – return a copy with flagged rows optionally excluded.
  "normalise" – map to [0,1] using min-max; inverse is exact.
"""

import math
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Missing-value detection
# ---------------------------------------------------------------------------

def find_missing(records: list[dict], field: str, sentinel=None) -> list[int]:
    """
    Return indices of records where `field` is missing, None, NaN,
    or equals `sentinel`.

    Parameters
    ----------
    records : list of dicts (any iterable of dicts)
    field   : key to check
    sentinel: optional extra value treated as missing (e.g. -9999.0)
    """
    missing = []
    for i, rec in enumerate(records):
        val = rec.get(field)
        if val is None:
            missing.append(i)
        elif isinstance(val, float) and math.isnan(val):
            missing.append(i)
        elif sentinel is not None and val == sentinel:
            missing.append(i)
    return missing


def find_missing_in_rows(rows: list[tuple | list],
                          col_index: int,
                          sentinel=None) -> list[int]:
    """
    Same but for flat row-tuples (e.g. LS94 (S, Tw, h) triples).
    Returns indices of rows where rows[i][col_index] is NaN or sentinel.
    """
    bad = []
    for i, row in enumerate(rows):
        val = row[col_index]
        is_nan = isinstance(val, float) and math.isnan(val)
        is_sent = (sentinel is not None and val == sentinel)
        if is_nan or is_sent:
            bad.append(i)
    return bad


# ---------------------------------------------------------------------------
# 2. Anomaly / invalid-value detection
# ---------------------------------------------------------------------------

def flag_out_of_range(rows: list[tuple | list],
                       col_index: int,
                       lo: float,
                       hi: float,
                       inclusive: bool = True) -> list[int]:
    """
    Flag rows whose value at `col_index` falls outside [lo, hi].
    Returns list of flagged indices.
    """
    flagged = []
    for i, row in enumerate(rows):
        v = row[col_index]
        if isinstance(v, float) and math.isnan(v):
            flagged.append(i)
            continue
        if inclusive:
            if not (lo <= v <= hi):
                flagged.append(i)
        else:
            if not (lo < v < hi):
                flagged.append(i)
    return flagged


def flag_negative(rows: list[tuple | list], col_index: int) -> list[int]:
    """Flag rows where col_index value is strictly < 0."""
    return [i for i, row in enumerate(rows) if row[col_index] < 0]


def find_duplicates(rows: list[tuple | list],
                     key_cols: list[int]) -> list[int]:
    """
    Find row indices that are exact duplicates on the specified key columns.
    The FIRST occurrence is not flagged; subsequent duplicates are.
    """
    seen = {}
    dups = []
    for i, row in enumerate(rows):
        key = tuple(row[c] for c in key_cols)
        if key in seen:
            dups.append(i)
        else:
            seen[key] = i
    return dups


# ---------------------------------------------------------------------------
# 3. Quality report (LS94 specialisation)
# ---------------------------------------------------------------------------

def ls94_quality_report(records: list[dict]) -> dict:
    """
    Run all quality checks on LS94 thermal records (as returned by
    data_loaders.ls94_loader.load_all_thermal).

    Returns a detailed quality report dict. Original records unmodified.
    """
    neg_h = []
    nan_tw = []
    nan_h = []
    dup_keys = []
    seen_keys = set()

    tw_vals = []
    h_vals = []

    for rec in records:
        tid, rep = rec["test_id"], rec["repetition"]
        for side in ("suction", "pressure"):
            rows = rec[side]
            for idx, (s, tw, h) in enumerate(rows):
                # NaN checks
                if isinstance(tw, float) and math.isnan(tw):
                    nan_tw.append({"test_id": tid, "rep": rep,
                                   "side": side, "idx": idx})
                if isinstance(h, float) and math.isnan(h):
                    nan_h.append({"test_id": tid, "rep": rep,
                                  "side": side, "idx": idx})
                # negative h
                if h < 0:
                    neg_h.append({"test_id": tid, "rep": rep, "side": side,
                                  "S_mm": s, "Tw_K": tw, "h_Wm2K": h})
                # duplicate key (testID, rep, side, S)
                key = (tid, rep, side, s)
                if key in seen_keys:
                    dup_keys.append({"test_id": tid, "rep": rep,
                                     "side": side, "S_mm": s})
                seen_keys.add(key)
                tw_vals.append(tw)
                h_vals.append(h)

    return {
        "total_rows": len(tw_vals),
        "nan_Tw": len(nan_tw),
        "nan_h": len(nan_h),
        "negative_h": neg_h,
        "negative_h_count": len(neg_h),
        "duplicate_keys": dup_keys,
        "duplicate_key_count": len(dup_keys),
        "Tw_range_K": [round(min(tw_vals), 3), round(max(tw_vals), 3)]
                       if tw_vals else None,
        "h_range_Wm2K": [round(min(h_vals), 3), round(max(h_vals), 3)]
                         if h_vals else None,
        "flag_policy": (
            "Negative-h rows and duplicates are FLAGGED, not silently removed. "
            "Callers decide whether to exclude them."
        ),
    }


def filter_flagged_rows(rows: list[tuple | list],
                         flagged_indices: list[int]) -> list[tuple | list]:
    """
    Return a new list with the flagged rows removed.
    Original list is not modified.
    """
    skip = set(flagged_indices)
    return [row for i, row in enumerate(rows) if i not in skip]


# ---------------------------------------------------------------------------
# 4. Normalisation (preserves originals, returns parameters)
# ---------------------------------------------------------------------------

def minmax_params(values: list[float],
                   epsilon: float = 1e-12) -> dict:
    """
    Compute min-max normalisation parameters from a flat list of values.
    Returns {'min': ..., 'span': ...}.  `span` is clamped to epsilon
    so the transform is always invertible.
    """
    v_min = min(values)
    v_max = max(values)
    span = max(v_max - v_min, epsilon)
    return {"min": v_min, "max": v_max, "span": span}


def minmax_transform(values: list[float], params: dict) -> list[float]:
    """Apply min-max normalisation using pre-computed params."""
    return [(v - params["min"]) / params["span"] for v in values]


def minmax_inverse(normed: list[float], params: dict) -> list[float]:
    """Exact inverse of minmax_transform."""
    return [v * params["span"] + params["min"] for v in normed]


def save_normalisation_params(params: dict, path) -> None:
    """Write normalisation params to a JSON file for later reuse."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)


def load_normalisation_params(path) -> dict:
    """Load previously saved normalisation params."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 5. LS94 preprocessing pipeline (end-to-end, non-destructive)
# ---------------------------------------------------------------------------

def preprocess_ls94(records: list[dict],
                     exclude_negative_h: bool = False,
                     save_norm_path=None) -> dict:
    """
    Non-destructive LS94 preprocessing pipeline.

    Steps:
      1. Run quality checks.
      2. Optionally exclude negative-h rows from the processed arrays
         (originals unchanged).
      3. Flatten all (S, Tw, h) rows from all records into arrays.
      4. Compute and optionally save normalisation parameters for
         S, Tw and h independently.
      5. Return normalised arrays alongside the originals.

    Returns a dict with:
        quality_report, raw_S, raw_Tw, raw_h,
        norm_params, norm_S, norm_Tw, norm_h,
        excluded_negative_h (count)
    """
    quality = ls94_quality_report(records)
    neg_indices_map = {}   # (test_id, rep, side) -> set of S values to skip

    if exclude_negative_h:
        for entry in quality["negative_h"]:
            k = (entry["test_id"], entry["rep"], entry["side"])
            neg_indices_map.setdefault(k, set()).add(entry["S_mm"])

    raw_S, raw_Tw, raw_h = [], [], []
    excluded = 0

    for rec in records:
        tid, rep = rec["test_id"], rec["repetition"]
        for side in ("suction", "pressure"):
            skip_s = neg_indices_map.get((tid, rep, side), set())
            for (s, tw, h) in rec[side]:
                if s in skip_s:
                    excluded += 1
                    continue
                raw_S.append(s)
                raw_Tw.append(tw)
                raw_h.append(h)

    norm_params = {
        "S_mm": minmax_params(raw_S),
        "Tw_K": minmax_params(raw_Tw),
        "h_Wm2K": minmax_params(raw_h),
    }
    if save_norm_path:
        save_normalisation_params(norm_params, save_norm_path)

    return {
        "quality_report": quality,
        "n_rows": len(raw_S),
        "excluded_negative_h": excluded,
        "raw_S": raw_S,
        "raw_Tw": raw_Tw,
        "raw_h": raw_h,
        "norm_params": norm_params,
        "norm_S": minmax_transform(raw_S, norm_params["S_mm"]),
        "norm_Tw": minmax_transform(raw_Tw, norm_params["Tw_K"]),
        "norm_h": minmax_transform(raw_h, norm_params["h_Wm2K"]),
    }
