"""
IR Effectiveness PINN — Error Analysis and Improvement Experiments.

Sections:
  1. Baseline reproduction from saved checkpoints
  2. Spatial error analysis per block
  3. Data and split quality inspection
  4. Model limitation investigation
  5. Controlled improvement experiments (one change at a time)
  6. Physics investigation (D_eff parameters)
  7. Comparison table
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

BASELINE_DIR = Path("experiments/ir_effectiveness")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. BASELINE REPRODUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def reproduce_baseline(br: int) -> dict:
    """Load checkpoint + reconstruct split, re-evaluate on the saved test set.

    Returns dict with reproduced metrics.  Saves comparison report.
    """
    import sys; sys.path.insert(0, '.')
    from app.data.datasets.ir_loader import load_ir_data
    from app.pinn.model_config import make_ir_effectiveness_config
    from app.pinn.model_factory import build_model
    from app.training.data_split import ir_spatial_block_split
    from app.evaluation.metrics import mae as compute_mae, rmse as compute_rmse
    from app.training.evaluation_report import _r_squared

    logger.info("── Reproducing baseline BR=%d ──", br)

    # Load original summary to get split params
    summary_path = BASELINE_DIR / f"ir_effectiveness_BR{br}" / "experiment_summary.json"
    with open(summary_path) as f:
        summary = json.load(f)

    split_meta_path = BASELINE_DIR / f"ir_effectiveness_BR{br}" / "split_metadata.json"
    with open(split_meta_path) as f:
        split_meta = json.load(f)

    exp_cfg = split_meta["experiment_config"]

    # Load real data
    ir_path = Path(exp_cfg["ir_data_path"])
    all_records = load_ir_data(ir_path)
    target_br = str(br)
    matching = [r for r in all_records if r.extra_metadata.get("blowing_ratio") == target_br]
    assert matching, f"No records found for BR={br}"
    record = matching[0]
    df = record.data

    x_D_arr = df["x/D"].to_numpy(dtype=np.float64)
    y_D_arr = df["y/D"].to_numpy(dtype=np.float64)
    eta_arr = df["eta_IR"].to_numpy(dtype=np.float64)

    # Reconstruct the same spatial split (identical seed + block config)
    split = ir_spatial_block_split(
        x_D=x_D_arr, y_D=y_D_arr,
        val_fraction=exp_cfg["val_fraction"],
        test_fraction=exp_cfg["test_fraction"],
        seed=exp_cfg["seed"],
        n_x_blocks=exp_cfg["n_x_blocks"],
        n_y_blocks=exp_cfg["n_y_blocks"],
    )
    logger.info("  Reconstructed split: train=%d val=%d test=%d",
                split.n_train, split.n_val, split.n_test)

    X_te = np.column_stack([x_D_arr[split.test_idx], y_D_arr[split.test_idx]])
    Y_te = eta_arr[split.test_idx]

    # Load checkpoint
    ckpt_path = Path(summary["checkpoint_path"])
    pinn_cfg = make_ir_effectiveness_config(blowing_ratio=float(br))
    model = build_model(
        pinn_cfg,
        hidden_dims=summary["architecture"]["hidden_dims"],
        activation=summary["architecture"]["activation"],
        seed=exp_cfg["seed"],
        device="cpu",
    )
    # Load weights from checkpoint
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    with torch.no_grad():
        X_te_t = torch.tensor(X_te, dtype=torch.float32)
        pred = model(X_te_t[:, 0:1], X_te_t[:, 1:2]).numpy().flatten()

    repro_mae  = float(compute_mae(pred, Y_te))
    repro_rmse = float(np.sqrt(np.mean((pred - Y_te) ** 2)))
    repro_r2   = float(_r_squared(Y_te, pred))

    reported = summary["metrics"]
    result = {
        "br": br,
        "reported": {
            "test_mae":  reported["test_mae"],
            "test_rmse": reported["test_rmse"],
            "test_r2":   reported["test_r2"],
            "n_test":    split.n_test,
        },
        "reproduced": {
            "test_mae":  round(repro_mae,  8),
            "test_rmse": round(repro_rmse, 8),
            "test_r2":   round(repro_r2,   4),
            "n_test":    len(Y_te),
        },
        "mae_diff":  abs(repro_mae  - reported["test_mae"]),
        "rmse_diff": abs(repro_rmse - reported["test_rmse"]),
        "r2_diff":   abs(repro_r2   - reported["test_r2"]),
        "split_counts_match": (split.n_test == split_meta["n_test"]),
    }

    logger.info("  Reported:   MAE=%.6f  RMSE=%.6f  R²=%.4f",
                reported["test_mae"], reported["test_rmse"], reported["test_r2"])
    logger.info("  Reproduced: MAE=%.6f  RMSE=%.6f  R²=%.4f",
                repro_mae, repro_rmse, repro_r2)
    logger.info("  Diff: MAE=%.2e  RMSE=%.2e  R²=%.4f",
                result["mae_diff"], result["rmse_diff"], result["r2_diff"])

    return result, model, split, x_D_arr, y_D_arr, eta_arr, pred, Y_te


# ═══════════════════════════════════════════════════════════════════════════════
# 2. SPATIAL ERROR ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def spatial_block_error_analysis(
    br: int,
    x_D: np.ndarray,
    y_D: np.ndarray,
    eta_true: np.ndarray,
    eta_pred: np.ndarray,
    split,
    n_x_blocks: int = 8,
    n_y_blocks: int = 4,
    output_dir: Optional[Path] = None,
) -> dict:
    """Compute MAE, RMSE, and bias per spatial block on the TEST set.

    Args:
        eta_true:  η values on the TEST SET only (len = split.n_test)
        eta_pred:  predicted η values on TEST SET (len = split.n_test)
    """
    # Work entirely on the test set
    test_x = x_D[split.test_idx]
    test_y = y_D[split.test_idx]
    # eta_true and eta_pred are already test-set arrays (len = split.n_test)
    assert len(eta_true) == split.n_test, (
        f"eta_true length {len(eta_true)} != test size {split.n_test}"
    )
    assert len(eta_pred) == split.n_test, (
        f"eta_pred length {len(eta_pred)} != test size {split.n_test}"
    )

    # Use GLOBAL coordinate range (from full dataset) for block boundaries
    # so block locations are consistent across train/val/test
    x_min, x_max = x_D.min(), x_D.max()
    y_min, y_max = y_D.min(), y_D.max()
    dx = (x_max - x_min) / n_x_blocks + 1e-10
    dy = (y_max - y_min) / n_y_blocks + 1e-10

    # Block index for each TEST point
    bx = np.floor((test_x - x_min) / dx).astype(int).clip(0, n_x_blocks - 1)
    by = np.floor((test_y - y_min) / dy).astype(int).clip(0, n_y_blocks - 1)

    block_results = []
    for ix in range(n_x_blocks):
        for iy in range(n_y_blocks):
            mask = (bx == ix) & (by == iy)
            n = mask.sum()
            if n == 0:
                continue
            err = eta_pred[mask] - eta_true[mask]
            block_results.append({
                "block_x": ix, "block_y": iy,
                "x_center": x_min + (ix + 0.5) * dx,
                "y_center": y_min + (iy + 0.5) * dy,
                "n_points": int(n),
                "mae":   float(np.mean(np.abs(err))),
                "rmse":  float(np.sqrt(np.mean(err ** 2))),
                "bias":  float(np.mean(err)),
                "eta_mean_true": float(np.mean(eta_true[mask])),
                "eta_mean_pred": float(np.mean(eta_pred[mask])),
                "pct_neg_true":  float((eta_true[mask] < 0).mean()),
            })

    block_results.sort(key=lambda b: b["mae"], reverse=True)

    all_mae  = [b["mae"]  for b in block_results]
    all_rmse = [b["rmse"] for b in block_results]
    all_bias = [b["bias"] for b in block_results]

    summary = {
        "br": br,
        "n_test_blocks": len(block_results),
        "mean_block_mae":  float(np.mean(all_mae)),
        "max_block_mae":   float(np.max(all_mae)),
        "min_block_mae":   float(np.min(all_mae)),
        "mean_block_rmse": float(np.mean(all_rmse)),
        "max_block_rmse":  float(np.max(all_rmse)),
        "mean_bias":       float(np.mean(all_bias)),
        "worst_5_blocks":  block_results[:5],
        "best_5_blocks":   block_results[-5:],
        "all_blocks":      block_results,
    }

    logger.info("Spatial error analysis BR=%d:", br)
    logger.info("  Blocks analysed: %d", len(block_results))
    logger.info("  Mean block MAE: %.5f  Max: %.5f  Min: %.5f",
                summary["mean_block_mae"], summary["max_block_mae"],
                summary["min_block_mae"])
    logger.info("  Mean bias: %.5f  (+ = over-predict, - = under-predict)",
                summary["mean_bias"])
    logger.info("  Worst 5 blocks:")
    for b in block_results[:5]:
        logger.info("    bx=%d by=%d  x_c=%.2f y_c=%.2f  n=%d  MAE=%.5f  bias=%.5f  η_mean=%.4f",
                    b["block_x"], b["block_y"],
                    b["x_center"], b["y_center"],
                    b["n_points"], b["mae"], b["bias"],
                    b["eta_mean_true"])

    neg_mask = eta_true < 0
    pos_mask = ~neg_mask
    mae_pos = float(np.mean(np.abs(eta_pred[pos_mask] - eta_true[pos_mask]))) if pos_mask.any() else float('nan')
    mae_neg = float(np.mean(np.abs(eta_pred[neg_mask] - eta_true[neg_mask]))) if neg_mask.any() else float('nan')
    summary["mae_positive_eta"] = round(mae_pos, 6)
    summary["mae_negative_eta"] = round(mae_neg, 6)
    logger.info("  MAE on η≥0 observations: %.6f  (n=%d)", mae_pos, int(pos_mask.sum()))
    logger.info("  MAE on η<0 observations: %.6f  (n=%d)", mae_neg, int(neg_mask.sum()))

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"spatial_block_errors_BR{br}.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("  Spatial error report → %s", path)

    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DATA AND SPLIT QUALITY INSPECTION
# ═══════════════════════════════════════════════════════════════════════════════

def inspect_split_quality(
    br: int,
    x_D: np.ndarray,
    y_D: np.ndarray,
    eta: np.ndarray,
    split,
    output_dir: Optional[Path] = None,
) -> dict:
    """Check coverage, η distributions and coordinate ranges per split."""

    def stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "std":  float(np.std(arr)),
            "min":  float(np.min(arr)),
            "max":  float(np.max(arr)),
            "pct_neg": float((arr < 0).mean()),
        }

    result = {
        "br": br,
        "train": {
            "n": split.n_train,
            "x_D": stats(x_D[split.train_idx]),
            "y_D": stats(y_D[split.train_idx]),
            "eta": stats(eta[split.train_idx]),
        },
        "val": {
            "n": split.n_val,
            "x_D": stats(x_D[split.val_idx]),
            "y_D": stats(y_D[split.val_idx]),
            "eta": stats(eta[split.val_idx]),
        },
        "test": {
            "n": split.n_test,
            "x_D": stats(x_D[split.test_idx]),
            "y_D": stats(y_D[split.test_idx]),
            "eta": stats(eta[split.test_idx]),
        },
    }

    # Check if test x/D range exceeds train (extrapolation risk)
    train_xd_min = x_D[split.train_idx].min()
    train_xd_max = x_D[split.train_idx].max()
    test_xd_min  = x_D[split.test_idx].min()
    test_xd_max  = x_D[split.test_idx].max()
    result["xD_extrapolation"] = {
        "train_range": [float(train_xd_min), float(train_xd_max)],
        "test_range":  [float(test_xd_min),  float(test_xd_max)],
        "test_below_train": bool(test_xd_min < train_xd_min),
        "test_above_train": bool(test_xd_max > train_xd_max),
    }

    logger.info("Split quality BR=%d:", br)
    for split_name in ("train", "val", "test"):
        s = result[split_name]
        logger.info(
            "  %-5s n=%6d  x/D=[%.2f,%.2f]  y/D=[%.2f,%.2f]  η=[%.3f,%.3f]  η<0=%.1f%%",
            split_name, s["n"],
            s["x_D"]["min"], s["x_D"]["max"],
            s["y_D"]["min"], s["y_D"]["max"],
            s["eta"]["min"],  s["eta"]["max"],
            100 * s["eta"]["pct_neg"],
        )
    xex = result["xD_extrapolation"]
    logger.info("  x/D extrapolation: train=[%.2f,%.2f] test=[%.2f,%.2f]",
                *xex["train_range"], *xex["test_range"])
    logger.info("  Test below train: %s  Test above train: %s",
                xex["test_below_train"], xex["test_above_train"])

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / f"split_quality_BR{br}.json", "w") as f:
            json.dump(result, f, indent=2)

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 4. INPUT NORMALISATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_normalisation_stats(
    x_D: np.ndarray,
    y_D: np.ndarray,
    train_idx: np.ndarray,
) -> dict:
    """Compute per-feature statistics on training set for normalisation."""
    x_tr = x_D[train_idx]
    y_tr = y_D[train_idx]
    return {
        "x_D": {"mean": float(x_tr.mean()), "std": float(x_tr.std()),
                "min": float(x_tr.min()),   "max": float(x_tr.max())},
        "y_D": {"mean": float(y_tr.mean()), "std": float(y_tr.std()),
                "min": float(y_tr.min()),   "max": float(y_tr.max())},
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. IMPROVEMENT EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ImprovementExperiment:
    """One improvement experiment — single change from baseline."""

    experiment_id:   str
    br:              int
    description:     str
    change_from_baseline: str

    # Architecture
    hidden_dims:     List[int]       = field(default_factory=lambda: [64]*4)
    activation:      str             = "tanh"

    # Training
    epochs:          int             = 1000
    learning_rate:   float           = 1e-3
    batch_size:      int             = 4096
    scheduler:       str             = "cosine"
    seed:            int             = 42
    device:          str             = "cpu"

    # Normalise inputs (z-score)
    normalise_inputs: bool           = False

    # Results (filled after training)
    best_val_loss:   Optional[float] = None
    test_mae:        Optional[float] = None
    test_rmse:       Optional[float] = None
    test_r2:         Optional[float] = None
    epochs_run:      Optional[int]   = None
    runtime_seconds: Optional[float] = None
    stopped_early:   Optional[bool]  = None


def run_improvement_experiment(
    exp: ImprovementExperiment,
    x_D: np.ndarray,
    y_D: np.ndarray,
    eta: np.ndarray,
    split,          # original split from baseline — MUST NOT CHANGE
    output_root: Path,
) -> ImprovementExperiment:
    """Run one improvement experiment, using the ORIGINAL baseline test split."""
    from app.pinn.model_config import make_ir_effectiveness_config
    from app.pinn.model_factory import build_model
    from app.training.training_config import TrainingConfig
    from app.training.trainer import Trainer
    from app.training.data_split import SplitResult
    from app.training.evaluation_report import _r_squared
    from app.evaluation.metrics import mae as compute_mae

    out_dir = output_root / exp.experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("── Experiment: %s ──", exp.experiment_id)
    logger.info("  Change: %s", exp.change_from_baseline)

    # Optionally normalise inputs (z-score on training set)
    x_input = x_D.copy()
    y_input = y_D.copy()
    norm_stats = None
    if exp.normalise_inputs:
        x_mean, x_std = x_D[split.train_idx].mean(), x_D[split.train_idx].std()
        y_mean, y_std = y_D[split.train_idx].mean(), y_D[split.train_idx].std()
        x_std = max(x_std, 1e-8); y_std = max(y_std, 1e-8)
        x_input = (x_D - x_mean) / x_std
        y_input = (y_D - y_mean) / y_std
        norm_stats = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}
        logger.info("  Input normalisation: x/D~N(%.3f,%.3f) y/D~N(%.3f,%.3f)",
                    x_mean, x_std, y_mean, y_std)

    pinn_cfg = make_ir_effectiveness_config(blowing_ratio=float(exp.br))
    import dataclasses
    pinn_cfg = dataclasses.replace(pinn_cfg, weight_data=1.0, weight_pde=0.0, weight_bc=0.0)

    train_cfg = TrainingConfig(
        problem_id=exp.experiment_id,
        run_name=exp.experiment_id,
        epochs=exp.epochs,
        learning_rate=exp.learning_rate,
        optimizer="adam",
        batch_size=exp.batch_size,
        weight_data=1.0, weight_pde=0.0, weight_bc=0.0,
        scheduler=exp.scheduler,
        val_fraction=0.15,
        test_fraction=0.10,
        val_every_n_epochs=25,
        early_stopping=True,
        patience=75,
        min_delta=1e-6,
        checkpoint_dir=str(out_dir / "checkpoints"),
        checkpoint_every_n_epochs=0,
        save_best=True,
        device=exp.device,
        seed=exp.seed,
        hidden_dims=exp.hidden_dims,
        activation=exp.activation,
    )

    t_start = time.monotonic()
    trainer = Trainer(pinn_cfg, train_cfg)
    result = trainer.train(
        arrays={"x_D": x_input, "y_D": y_input, "eta": eta},
        input_keys=["x_D", "y_D"],
        target_keys=["eta"],
        split=split,          # pass ORIGINAL split — test set unchanged
    )
    t_elapsed = time.monotonic() - t_start

    # Evaluate on ORIGINAL test set
    model = trainer.model
    model.eval()
    X_te = np.column_stack([x_input[split.test_idx], y_input[split.test_idx]])
    Y_te = eta[split.test_idx]
    with torch.no_grad():
        X_te_t = torch.tensor(X_te, dtype=torch.float32)
        pred = model(X_te_t[:, 0:1], X_te_t[:, 1:2]).numpy().flatten()

    exp.test_mae        = float(compute_mae(pred, Y_te))
    exp.test_rmse       = float(np.sqrt(np.mean((pred - Y_te) ** 2)))
    exp.test_r2         = float(_r_squared(Y_te, pred))
    exp.best_val_loss   = result.best_val_loss
    exp.epochs_run      = result.epochs_run
    exp.runtime_seconds = round(t_elapsed, 1)
    exp.stopped_early   = result.stopped_early

    logger.info("  Epochs: %d (stopped=%s)  Best val: %.6f",
                exp.epochs_run, exp.stopped_early, exp.best_val_loss or 0)
    logger.info("  Test MAE=%.6f  RMSE=%.6f  R²=%.4f",
                exp.test_mae, exp.test_rmse, exp.test_r2)

    # Save result
    exp_summary = {
        "experiment_id":      exp.experiment_id,
        "br":                 exp.br,
        "description":        exp.description,
        "change_from_baseline": exp.change_from_baseline,
        "hidden_dims":        exp.hidden_dims,
        "activation":         exp.activation,
        "learning_rate":      exp.learning_rate,
        "batch_size":         exp.batch_size,
        "scheduler":          exp.scheduler,
        "normalise_inputs":   exp.normalise_inputs,
        "epochs_configured":  exp.epochs,
        "epochs_run":         exp.epochs_run,
        "stopped_early":      exp.stopped_early,
        "best_val_loss":      exp.best_val_loss,
        "test_mae":           exp.test_mae,
        "test_rmse":          exp.test_rmse,
        "test_r2":            exp.test_r2,
        "runtime_seconds":    exp.runtime_seconds,
        "norm_stats":         norm_stats,
        "pde_disabled":       True,
        "bc_disabled":        True,
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(exp_summary, f, indent=2)

    return exp


# ═══════════════════════════════════════════════════════════════════════════════
# 6. PHYSICS INVESTIGATION
# ═══════════════════════════════════════════════════════════════════════════════

def investigate_physics_parameters() -> dict:
    """Document what is known and unknown about the IR experimental setup.

    Sources:
      - IR_data README_IR.docx (not machine-readable)
      - Experiment filename: '3hole' = 3-hole configuration
      - T_IR range: 67–76°C → mainstream ≈ 73°C (icebath setup)
      - eta_IR = (T_mainstream - T_wall) / (T_mainstream - T_coolant)
        with T_coolant ≈ 0°C (icebath)

    Returns dict with confirmed/missing parameters for PDE formulation.
    """
    return {
        "configuration": "3-hole film-cooling, flat plate",
        "blowing_ratios": [1.0, 2.0],
        "coordinate_system": "x/D (streamwise), y/D (spanwise), D = hole diameter",
        "parameters": {
            "hole_diameter_D_mm": {
                "value": None,
                "status": "MISSING",
                "source": "Not stated in DAT files. Needed to convert x/D to mm.",
                "typical_range_mm": "1–5 mm for film-cooling experiments",
            },
            "mainstream_velocity_U_ms": {
                "value": None,
                "status": "MISSING",
                "source": "Not in data files.",
                "note": "Required for advection-diffusion PDE (Peclet number).",
            },
            "mainstream_temperature_K": {
                "value": "~346 K",
                "status": "ESTIMATED",
                "source": "T_IR values 67–76°C → mainstream ≈ 73°C = 346 K (icebath assumed)",
                "note": "Not explicitly stated in files.",
            },
            "coolant_temperature_K": {
                "value": "~273 K",
                "status": "ESTIMATED",
                "source": "File title contains 'icebath' → T_coolant ≈ 0°C = 273 K",
                "note": "Not explicitly stated in files.",
            },
            "thermal_diffusivity_m2s": {
                "value": None,
                "status": "MISSING",
                "source": "Not in data files. Required for D_eff in PDE.",
                "note": "Air at ~350 K: α ≈ 2.5×10⁻⁵ m²/s (literature, unconfirmed).",
            },
            "D_eff_advection_diffusion": {
                "value": None,
                "status": "MISSING — cannot compute without U and D",
                "formula": "D_eff = α / (U × D) in dimensionless form",
                "note": "PDE remains disabled until U and D are confirmed.",
            },
            "hole_pitch_to_D": {
                "value": None,
                "status": "MISSING",
                "note": "Needed for periodicity boundary conditions.",
            },
            "hole_injection_angle_deg": {
                "value": None,
                "status": "MISSING",
                "note": "Affects local η near hole exit.",
            },
        },
        "conclusion": (
            "PDE loss remains disabled. "
            "Minimum required: D [mm] and U [m/s] from source publication. "
            "These cannot be inferred from the DAT files alone."
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 7. COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def build_comparison_table(
    br: int,
    baseline_summary: dict,
    improvement_exps: List[ImprovementExperiment],
) -> List[dict]:
    """Build a comparison table: baseline + all improvement experiments."""
    rows = []

    # Baseline row
    rows.append({
        "experiment_id":   f"baseline_BR{br}",
        "br":              br,
        "architecture":    f"4×64 tanh",
        "optimizer":       "Adam",
        "lr":              0.001,
        "normalisation":   "none",
        "epochs":          baseline_summary["training"]["epochs_run"],
        "stopped_early":   baseline_summary["training"]["stopped_early"],
        "best_val_loss":   baseline_summary["training"]["best_val_loss"],
        "test_mae":        baseline_summary["metrics"]["test_mae"],
        "test_rmse":       baseline_summary["metrics"]["test_rmse"],
        "test_r2":         baseline_summary["metrics"]["test_r2"],
        "runtime_s":       baseline_summary["training"]["runtime_seconds"],
        "pde_disabled":    True,
        "bc_disabled":     True,
        "description":     "Original baseline (Prompt 8)",
    })

    # Improvement experiment rows
    for exp in improvement_exps:
        arch = f"{len(exp.hidden_dims)}×{exp.hidden_dims[0]} {exp.activation}"
        rows.append({
            "experiment_id":   exp.experiment_id,
            "br":              exp.br,
            "architecture":    arch,
            "optimizer":       "Adam",
            "lr":              exp.learning_rate,
            "normalisation":   "z-score" if exp.normalise_inputs else "none",
            "epochs":          exp.epochs_run,
            "stopped_early":   exp.stopped_early,
            "best_val_loss":   exp.best_val_loss,
            "test_mae":        exp.test_mae,
            "test_rmse":       exp.test_rmse,
            "test_r2":         exp.test_r2,
            "runtime_s":       exp.runtime_seconds,
            "pde_disabled":    True,
            "bc_disabled":     True,
            "description":     exp.description,
        })

    return rows
