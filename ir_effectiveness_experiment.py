"""
Controlled real-data training experiment: IR Film-Cooling Effectiveness PINN.

Trains IREffectivenessNet separately for BR=1 and BR=2 using the actual
NASA IR dataset (IR_data/*.dat Tecplot ASCII files).

Scientific restrictions enforced:
  - PDE loss = 0.0 (D_eff unconfirmed — see docs/mathematical_model.md §2.3)
  - BC loss = 0.0 (identical to data loss — see app/pinn/loss_audit.py)
  - Training and validation sets are spatially independent (ir_spatial_block_split)
  - Test set is extracted first and never used during training or model selection
  - BR=1 and BR=2 are trained independently (different experimental conditions)

This is an initial controlled experiment, not final model validation.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ── Experiment configuration ──────────────────────────────────────────────────

@dataclass
class IRExperimentConfig:
    """Configuration for one IR effectiveness training experiment."""

    blowing_ratio:    float = 1.0
    ir_data_path:     str   = r"C:\Users\tharshini\Downloads\IR_data"
    output_dir:       str   = "experiments/ir_effectiveness"

    # Architecture (per task specification)
    hidden_layers:    int   = 4
    neurons_per_layer: int  = 64
    activation:       str  = "tanh"

    # Training
    epochs:           int   = 500       # initial controlled run
    learning_rate:    float = 1e-3
    optimizer:        str   = "adam"
    batch_size:       int   = 4096      # mini-batch for 307k-row dataset
    seed:             int   = 42
    device:           str   = "cpu"

    # Loss configuration (scientific restrictions)
    weight_data:      float = 1.0
    weight_pde:       float = 0.0       # D_eff unconfirmed — MUST remain 0
    weight_bc:        float = 0.0       # identical to data loss — MUST remain 0

    # Validation and stopping
    val_fraction:     float = 0.15
    test_fraction:    float = 0.10
    val_every_n_epochs: int = 25
    early_stopping:   bool  = True
    patience:         int   = 50
    min_delta:        float = 1e-5

    # Checkpointing
    checkpoint_every_n_epochs: int = 100

    # Spatial split (prevents leakage in 307k-point mesh)
    n_x_blocks: int = 8
    n_y_blocks: int = 4

    @property
    def problem_id(self) -> str:
        return f"ir_effectiveness_BR{int(self.blowing_ratio)}"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.problem_id

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


# ── Main experiment runner ────────────────────────────────────────────────────

def run_ir_experiment(config: IRExperimentConfig) -> dict:
    """Run one complete IR effectiveness training experiment.

    Returns a dict with all experiment results including metrics,
    split counts, checkpoint path, and visualisation paths.
    Does NOT fabricate any results.
    """
    from app.data.datasets.ir_loader import load_ir_data
    from app.pinn.model_config import make_ir_effectiveness_config
    from app.pinn.problem_definition import IREffectivenessProblem, EEE_HPT_SURFACE
    from app.pinn.coordinate_system import IR_EFFECTIVENESS, celsius_to_kelvin
    from app.pinn.loss_audit import apply_loss_audit
    from app.pinn.scientific_validation import validate_ir_effectiveness
    from app.training.training_config import TrainingConfig
    from app.training.trainer import Trainer
    from app.training.data_split import ir_spatial_block_split, split_arrays
    from app.training.evaluation_report import EvaluationReport, _r2_is_appropriate, _r_squared
    from app.evaluation.metrics import mae as compute_mae, rmse as compute_rmse

    t_start = time.monotonic()
    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("IR Effectiveness Experiment — BR=%s", int(config.blowing_ratio))
    logger.info("Output dir: %s", run_dir)
    logger.info("=" * 70)

    # ── Step 1: Scientific readiness check ───────────────────────────────────
    logger.info("Step 1: Scientific readiness check")
    readiness = validate_ir_effectiveness(config.ir_data_path, config.blowing_ratio)
    logger.info("  Readiness: %s", readiness.readiness)
    logger.info("  Reason:    %s", readiness.readiness_reason)
    if readiness.blocking_issues:
        raise RuntimeError(
            f"Scientific readiness check failed: {readiness.blocking_issues}"
        )

    # Save readiness report
    (run_dir / "readiness_report.json").write_text(
        json.dumps(readiness.to_dict(), indent=2, default=str), encoding="utf-8"
    )

    # ── Step 2: Load real dataset ─────────────────────────────────────────────
    logger.info("Step 2: Load real dataset from %s", config.ir_data_path)
    all_records = load_ir_data(Path(config.ir_data_path))

    target_br = str(int(config.blowing_ratio))
    matching = [
        r for r in all_records
        if r.extra_metadata.get("blowing_ratio") == target_br
    ]
    if not matching:
        raise FileNotFoundError(
            f"No IR records found for BR={config.blowing_ratio}. "
            f"Available BRs: {[r.extra_metadata.get('blowing_ratio') for r in all_records]}"
        )

    record = matching[0]
    df = record.data
    N_original = len(df)

    logger.info("  File:        %s", record.source_file.name)
    logger.info("  Rows loaded: %d", N_original)
    logger.info("  Columns:     %s", list(df.columns))
    logger.info("  Source:      %s", record.extra_metadata.get("source_format", "unknown"))

    # ── Step 3: Dataset integrity checks ─────────────────────────────────────
    logger.info("Step 3: Dataset integrity checks")

    # NaN check
    n_nan = int(df.isna().sum().sum())
    assert n_nan == 0, f"Dataset contains {n_nan} NaN values"
    logger.info("  NaN values: 0 ✓")

    # Duplicate check
    n_dupes = int(df.duplicated().sum())
    assert n_dupes == 0, f"Dataset contains {n_dupes} duplicate rows"
    logger.info("  Duplicate rows: 0 ✓")

    # Required columns
    required = ["T_IR", "eta_IR", "x/D", "y/D"]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"Missing columns: {missing}"
    logger.info("  Required columns present ✓")

    # Coordinate ranges
    xd = df["x/D"].values; yd = df["y/D"].values
    assert xd.min() > 0, f"x/D must be positive, got min={xd.min():.4f}"
    logger.info("  x/D range: [%.4f, %.4f] ✓", xd.min(), xd.max())
    logger.info("  y/D range: [%.4f, %.4f] ✓", yd.min(), yd.max())

    # T_IR unit confirmation (Celsius: 60–90°C expected)
    t_ir = df["T_IR"].values
    assert t_ir.max() < 200, (
        f"T_IR max={t_ir.max():.1f} — expected Celsius range 60–90°C. "
        "If Kelvin, do NOT apply +273.15 conversion."
    )
    t_k = celsius_to_kelvin(t_ir)
    logger.info("  T_IR: %.2f–%.2f°C → %.2f–%.2f K ✓", t_ir.min(), t_ir.max(), t_k.min(), t_k.max())

    # η dimensionless check
    eta = df["eta_IR"].values
    assert eta.max() <= 1.0 + 1e-6, f"η > 1 detected (max={eta.max():.4f}) — non-physical"
    n_neg_eta = int((eta < 0).sum())
    logger.info(
        "  η range: [%.4f, %.4f], n_negative=%d (%.1f%%) — physically possible",
        eta.min(), eta.max(), n_neg_eta, 100 * n_neg_eta / N_original
    )

    # ── Step 4: Extract arrays ────────────────────────────────────────────────
    logger.info("Step 4: Extract training arrays")
    x_D_arr  = df["x/D"].to_numpy(dtype=np.float64)
    y_D_arr  = df["y/D"].to_numpy(dtype=np.float64)
    eta_arr  = df["eta_IR"].to_numpy(dtype=np.float64)

    # η is dimensionless [~0, 1]. No normalisation needed.
    # Coordinates are already dimensionless (x/D, y/D). No normalisation.
    # T_IR is NOT used in training (not an input or target for η prediction).

    logger.info("  x/D array: shape=%s, dtype=%s", x_D_arr.shape, x_D_arr.dtype)
    logger.info("  y/D array: shape=%s, dtype=%s", y_D_arr.shape, y_D_arr.dtype)
    logger.info("  η array:   shape=%s, dtype=%s", eta_arr.shape, eta_arr.dtype)

    # ── Step 5: Spatial block split ───────────────────────────────────────────
    logger.info("Step 5: Spatial block split (n_x=%d, n_y=%d, seed=%d)",
                config.n_x_blocks, config.n_y_blocks, config.seed)

    split = ir_spatial_block_split(
        x_D=x_D_arr,
        y_D=y_D_arr,
        val_fraction=config.val_fraction,
        test_fraction=config.test_fraction,
        seed=config.seed,
        n_x_blocks=config.n_x_blocks,
        n_y_blocks=config.n_y_blocks,
    )

    # Verify disjoint
    all_idx = set(split.train_idx) | set(split.val_idx) | set(split.test_idx)
    assert len(all_idx) == N_original, "Split indices not covering all rows"
    overlap = set(split.train_idx) & set(split.test_idx)
    assert len(overlap) == 0, f"Train/test overlap: {len(overlap)} points"

    logger.info("  Total:      %d", N_original)
    logger.info("  Train:      %d (%.1f%%)", split.n_train, 100*split.n_train/N_original)
    logger.info("  Validation: %d (%.1f%%)", split.n_val,   100*split.n_val/N_original)
    logger.info("  Test:       %d (%.1f%%)", split.n_test,  100*split.n_test/N_original)
    logger.info("  Strategy:   %s", split.strategy)
    logger.info("  Seed:       %d", split.seed)

    # Save split metadata
    split_meta = split.to_dict()
    split_meta["problem_id"] = config.problem_id
    split_meta["experiment_config"] = config.to_dict()
    (run_dir / "split_metadata.json").write_text(
        json.dumps(split_meta, indent=2, default=str), encoding="utf-8"
    )

    # Apply split to arrays
    all_arrays = np.column_stack([x_D_arr, y_D_arr, eta_arr])  # (N, 3)
    (arr_tr,), (arr_val,), (arr_te,) = (
        split_arrays([all_arrays], split)
    )
    X_tr  = arr_tr[:, :2];  Y_tr  = arr_tr[:, 2:3]
    X_val = arr_val[:, :2]; Y_val = arr_val[:, 2:3]
    X_te  = arr_te[:, :2];  Y_te  = arr_te[:, 2:3]

    logger.info("  Train X shape: %s, Y shape: %s", X_tr.shape, Y_tr.shape)
    logger.info("  Val   X shape: %s, Y shape: %s", X_val.shape, Y_val.shape)
    logger.info("  Test  X shape: %s, Y shape: %s", X_te.shape, Y_te.shape)

    # ── Step 6: Build PINNConfig and apply loss audit ─────────────────────────
    logger.info("Step 6: Build PINNConfig and apply loss audit")
    pinn_cfg = make_ir_effectiveness_config(blowing_ratio=config.blowing_ratio)

    # Override loss weights to match experiment specification
    import dataclasses
    pinn_cfg = dataclasses.replace(
        pinn_cfg,
        weight_data=config.weight_data,
        weight_pde=config.weight_pde,   # 0.0 — D_eff unconfirmed
        weight_bc=config.weight_bc,     # 0.0 — identical to data loss
    )

    # Build TrainingConfig
    train_cfg = TrainingConfig(
        problem_id=config.problem_id,
        run_name=f"BR{int(config.blowing_ratio)}_controlled",
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        optimizer=config.optimizer,
        batch_size=config.batch_size,
        weight_data=config.weight_data,
        weight_pde=config.weight_pde,
        weight_bc=config.weight_bc,
        scheduler="cosine",
        val_fraction=config.val_fraction,
        test_fraction=config.test_fraction,
        val_every_n_epochs=config.val_every_n_epochs,
        early_stopping=config.early_stopping,
        patience=config.patience,
        min_delta=config.min_delta,
        checkpoint_dir=str(run_dir / "checkpoints"),
        checkpoint_every_n_epochs=config.checkpoint_every_n_epochs,
        save_best=True,
        device=config.device,
        seed=config.seed,
        hidden_dims=[config.neurons_per_layer] * config.hidden_layers,
        activation=config.activation,
    )

    # Apply loss audit to confirm BC weight should be 0
    corrected_cfg, audit_report = apply_loss_audit(pinn_cfg, train_cfg,
                                                    fix_double_counting=True)

    logger.info("  Loss audit:")
    for comp in audit_report.components:
        logger.info("    %s: w=%.2f [%s]", comp.name, comp.weight, comp.status)
    if audit_report.issues:
        for issue in audit_report.issues:
            logger.warning("    Issue: %s", issue)

    # Save audit report
    (run_dir / "loss_audit.json").write_text(
        json.dumps({"components": [{"name":c.name,"weight":c.weight,"status":c.status,"reason":c.reason} for c in audit_report.components],
                    "issues": audit_report.issues,
                    "recommendations": audit_report.recommendations}, indent=2),
        encoding="utf-8"
    )

    # Confirm active losses
    assert corrected_cfg.weight_pde == 0.0, "PDE must be 0 (D_eff unconfirmed)"
    assert corrected_cfg.weight_bc  == 0.0, "BC must be 0 (identical to data loss)"
    logger.info("  Active loss: L_data only (weight=%.1f) ✓", corrected_cfg.weight_data)
    logger.info("  PDE loss:    DISABLED (D_eff unconfirmed) ✓")
    logger.info("  BC loss:     DISABLED (identical to L_data) ✓")

    # ── Step 7: Train ─────────────────────────────────────────────────────────
    logger.info("Step 7: Training (%d epochs, batch=%d, lr=%.4f, device=%s)",
                config.epochs, config.batch_size, config.learning_rate, config.device)

    trainer = Trainer(pinn_cfg, corrected_cfg)

    train_result = trainer.train(
        arrays={"x_D": x_D_arr, "y_D": y_D_arr, "eta": eta_arr},
        input_keys=["x_D", "y_D"],
        target_keys=["eta"],
        split=split,          # pass our spatial split
    )

    t_elapsed = time.monotonic() - t_start
    logger.info("  Training complete in %.1f s", t_elapsed)
    logger.info("  Epochs run:        %d", train_result.epochs_run)
    logger.info("  Stopped early:     %s", train_result.stopped_early)
    logger.info("  Final train loss:  %.6f", train_result.final_train_loss)
    if train_result.best_val_loss is not None:
        logger.info("  Best val loss:     %.6f", train_result.best_val_loss)

    # ── Step 8: Independent test evaluation ───────────────────────────────────
    logger.info("Step 8: Independent test evaluation (test set never used in training)")
    model = trainer.model
    assert model is not None, "Model not set after training"
    model.eval()

    with torch.no_grad():
        X_te_t = torch.tensor(X_te, dtype=torch.float32).to(config.device)
        pred_te = model(X_te_t[:, 0:1], X_te_t[:, 1:2]).cpu().numpy().flatten()

    y_te_true = Y_te.flatten()
    y_te_pred = pred_te

    test_mae  = float(compute_mae(y_te_pred, y_te_true))
    test_rmse = float(compute_rmse(y_te_pred, y_te_true))
    test_r2   = float(_r_squared(y_te_true, y_te_pred))

    logger.info("  Test MAE:  %.6f", test_mae)
    logger.info("  Test RMSE: %.6f", test_rmse)
    logger.info("  Test R²:   %.4f", test_r2)
    logger.info("  Test n:    %d", len(y_te_true))

    # Validation metrics
    with torch.no_grad():
        X_val_t = torch.tensor(X_val, dtype=torch.float32).to(config.device)
        pred_val = model(X_val_t[:, 0:1], X_val_t[:, 1:2]).cpu().numpy().flatten()
    y_val_true = Y_val.flatten()
    val_mae  = float(compute_mae(pred_val, y_val_true))
    val_rmse = float(compute_rmse(pred_val, y_val_true))
    val_r2   = float(_r_squared(y_val_true, pred_val))

    # Training set metrics
    with torch.no_grad():
        X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(config.device)
        pred_tr = model(X_tr_t[:, 0:1], X_tr_t[:, 1:2]).cpu().numpy().flatten()
    y_tr_true = Y_tr.flatten()
    train_mae  = float(compute_mae(pred_tr, y_tr_true))
    train_rmse = float(compute_rmse(pred_tr, y_tr_true))

    # ── Step 9: Build evaluation report ──────────────────────────────────────
    logger.info("Step 9: Build evaluation report")
    eval_report = EvaluationReport(
        problem_id=config.problem_id,
        problem_type="film_cooling_effectiveness",
        dataset_id="ir_data",
        run_name=f"BR{int(config.blowing_ratio)}_controlled",
        is_synthetic_data=False,
        data_source_description=(
            f"NASA IR film-cooling dataset — 3-hole configuration, "
            f"BR={config.blowing_ratio}, {record.source_file.name}"
        ),
        model_config={
            "hidden_dims": [config.neurons_per_layer] * config.hidden_layers,
            "activation": config.activation,
            "input_dim": 2,
            "output_dim": 1,
            "weight_data": config.weight_data,
            "weight_pde": config.weight_pde,
            "weight_bc": config.weight_bc,
        },
        device=config.device,
        seed=config.seed,
        epochs_run=train_result.epochs_run,
        stopped_early=train_result.stopped_early,
        final_train_loss=train_result.final_train_loss,
        best_val_loss=train_result.best_val_loss,
        pde_residual_mse=0.0,
        bc_residual_mse=0.0,
        train_mae=train_mae,
        train_rmse=train_rmse,
        val_mae=val_mae,
        val_rmse=val_rmse,
        val_r2=val_r2,
        test_mae=test_mae,
        test_rmse=test_rmse,
        test_r2=test_r2,
        runtime_seconds=round(t_elapsed, 2),
        notes=(
            "PDE loss disabled (D_eff unconfirmed). "
            "BC loss disabled (identical to data loss). "
            "Data-only training. Spatial block split used. "
            "Test metrics computed on independent held-out data."
        ),
    )
    eval_path = eval_report.save(run_dir, tag="controlled_experiment")
    eval_report.print_summary()

    # ── Step 10: Save visualisations ──────────────────────────────────────────
    logger.info("Step 10: Generating visualisations")
    viz_paths = _generate_visualisations(
        config=config,
        run_dir=run_dir,
        train_result=train_result,
        X_te=X_te, y_te_true=y_te_true, y_te_pred=y_te_pred,
        x_D_all=x_D_arr, y_D_all=y_D_arr, eta_all=eta_arr,
        split=split,
    )

    # ── Step 11: Save experiment summary ─────────────────────────────────────
    summary = {
        "experiment_id":    config.problem_id,
        "blowing_ratio":    config.blowing_ratio,
        "data_source":      record.source_file.name,
        "is_real_data":     True,
        "pde_disabled":     True,
        "bc_disabled":      True,
        "dataset_integrity": {
            "n_original":   N_original,
            "n_nan":        0,
            "n_duplicates": 0,
            "eta_negative": int(n_neg_eta),
            "t_ir_unit":    "celsius",
        },
        "split": {
            "n_train":  split.n_train,
            "n_val":    split.n_val,
            "n_test":   split.n_test,
            "strategy": split.strategy,
            "seed":     split.seed,
        },
        "architecture": {
            "input_dim":   2,
            "output_dim":  1,
            "hidden_dims": [config.neurons_per_layer] * config.hidden_layers,
            "activation":  config.activation,
        },
        "training": {
            "epochs_configured": config.epochs,
            "epochs_run":        train_result.epochs_run,
            "stopped_early":     train_result.stopped_early,
            "final_train_loss":  round(train_result.final_train_loss, 8),
            "best_val_loss":     round(train_result.best_val_loss, 8) if train_result.best_val_loss else None,
            "runtime_seconds":   round(t_elapsed, 2),
            "device":            config.device,
        },
        "metrics": {
            "train_mae":  round(train_mae,  8),
            "train_rmse": round(train_rmse, 8),
            "val_mae":    round(val_mae,    8),
            "val_rmse":   round(val_rmse,   8),
            "val_r2":     round(val_r2,     4),
            "test_mae":   round(test_mae,   8),
            "test_rmse":  round(test_rmse,  8),
            "test_r2":    round(test_r2,    4),
        },
        "checkpoint_path":   str(train_result.checkpoint_path),
        "history_json":      str(train_result.history_json),
        "eval_report":       str(eval_path),
        "visualisations":    viz_paths,
        "scientific_note": (
            "This model has NOT been scientifically validated. "
            "Low test error does not constitute physical validation. "
            "PDE loss was disabled (D_eff unconfirmed). "
            "η < 0 observations (measured, physically plausible) are included."
        ),
    }

    summary_path = run_dir / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info("Experiment summary saved → %s", summary_path)

    return summary


# ── Visualisations ────────────────────────────────────────────────────────────

def _generate_visualisations(
    config: IRExperimentConfig,
    run_dir: Path,
    train_result,
    X_te: np.ndarray,
    y_te_true: np.ndarray,
    y_te_pred: np.ndarray,
    x_D_all: np.ndarray,
    y_D_all: np.ndarray,
    eta_all: np.ndarray,
    split,
) -> dict:
    """Generate and save all visualisations. Returns dict of plot paths."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        import matplotlib.cm as cm
    except ImportError:
        logger.warning("matplotlib not available; skipping visualisations.")
        return {}

    viz_dir = run_dir / "visualisations"
    viz_dir.mkdir(parents=True, exist_ok=True)
    viz_paths = {}
    br = int(config.blowing_ratio)

    # ── 1. Training and validation loss curves ────────────────────────────────
    history_path = train_result.history_json
    if history_path and Path(str(history_path)).exists():
        import json as _json
        history = _json.loads(Path(str(history_path)).read_text(encoding="utf-8"))
        train_hist = [r for r in history if r.get("phase") == "train"]
        val_hist   = [r for r in history if r.get("phase") == "val"]

        fig, ax = plt.subplots(figsize=(8, 4))
        if train_hist:
            epochs_tr = [r["epoch"] for r in train_hist]
            losses_tr = [r["loss_total"] for r in train_hist]
            ax.plot(epochs_tr, losses_tr, "b-", linewidth=1, label="Train loss")
        if val_hist:
            epochs_va = [r["epoch"] for r in val_hist]
            losses_va = [r["loss_total"] for r in val_hist]
            ax.plot(epochs_va, losses_va, "r-", linewidth=1.5, label="Val loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title(f"IR Effectiveness PINN — BR={br} — Loss Curves")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")
        p = viz_dir / f"loss_curves_BR{br}.png"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        viz_paths["loss_curves"] = str(p)
        logger.info("  Loss curves saved → %s", p.name)

    # ── 2. Actual vs predicted scatter ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 5))
    eta_range = [min(y_te_true.min(), y_te_pred.min()),
                 max(y_te_true.max(), y_te_pred.max())]
    # Subsample for large test sets (scatter plot with 30k+ pts is unreadable)
    n_scatter = min(len(y_te_true), 5000)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_te_true), n_scatter, replace=False)
    ax.scatter(y_te_true[idx], y_te_pred[idx], alpha=0.15, s=2, c="steelblue")
    ax.plot(eta_range, eta_range, "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Measured η")
    ax.set_ylabel("Predicted η")
    ax.set_title(f"BR={br} — Actual vs Predicted (test set, n={n_scatter} sample)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    p = viz_dir / f"scatter_actual_vs_pred_BR{br}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    viz_paths["scatter_actual_vs_pred"] = str(p)
    logger.info("  Scatter plot saved → %s", p.name)

    # ── 3. Spatial distribution of actual η ───────────────────────────────────
    # Use all data for spatial maps (not just test set)
    vmin = float(np.percentile(eta_all, 2))
    vmax = float(np.percentile(eta_all, 98))

    fig, ax = plt.subplots(figsize=(9, 4))
    sc = ax.scatter(x_D_all[split.test_idx], y_D_all[split.test_idx],
                    c=eta_all[split.test_idx], cmap="coolwarm",
                    s=0.5, vmin=vmin, vmax=vmax, rasterized=True)
    plt.colorbar(sc, ax=ax, label="η (effectiveness)")
    ax.set_xlabel("x/D"); ax.set_ylabel("y/D")
    ax.set_title(f"BR={br} — Actual η (test set, {split.n_test:,} pts)")
    ax.set_aspect("equal")
    p = viz_dir / f"spatial_actual_eta_BR{br}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    viz_paths["spatial_actual"] = str(p)
    logger.info("  Spatial actual η saved → %s", p.name)

    # ── 4. Spatial distribution of predicted η ───────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 4))
    sc = ax.scatter(X_te[:, 0], X_te[:, 1],
                    c=y_te_pred, cmap="coolwarm",
                    s=0.5, vmin=vmin, vmax=vmax, rasterized=True)
    plt.colorbar(sc, ax=ax, label="η (predicted)")
    ax.set_xlabel("x/D"); ax.set_ylabel("y/D")
    ax.set_title(f"BR={br} — Predicted η (test set, {split.n_test:,} pts)")
    ax.set_aspect("equal")
    p = viz_dir / f"spatial_predicted_eta_BR{br}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    viz_paths["spatial_predicted"] = str(p)
    logger.info("  Spatial predicted η saved → %s", p.name)

    # ── 5. Prediction error map ───────────────────────────────────────────────
    error = np.abs(y_te_true - y_te_pred)
    err_max = float(np.percentile(error, 98))

    fig, ax = plt.subplots(figsize=(9, 4))
    sc = ax.scatter(X_te[:, 0], X_te[:, 1],
                    c=error, cmap="Reds",
                    s=0.5, vmin=0, vmax=err_max, rasterized=True)
    plt.colorbar(sc, ax=ax, label="|η_pred − η_true|")
    ax.set_xlabel("x/D"); ax.set_ylabel("y/D")
    ax.set_title(f"BR={br} — Absolute Prediction Error (test set)")
    ax.set_aspect("equal")
    p = viz_dir / f"spatial_error_map_BR{br}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    viz_paths["spatial_error_map"] = str(p)
    logger.info("  Error map saved → %s", p.name)

    return viz_paths


# ── Entry point ───────────────────────────────────────────────────────────────

def run_all_ir_experiments(
    ir_data_path: str = r"C:\Users\tharshini\Downloads\IR_data",
    output_dir:   str = "experiments/ir_effectiveness",
    epochs:       int = 500,
    batch_size:   int = 4096,
    device:       str = "cpu",
) -> dict:
    """Run experiments for both BR=1 and BR=2.  Returns combined results."""
    results = {}
    for br in (1.0, 2.0):
        cfg = IRExperimentConfig(
            blowing_ratio=br,
            ir_data_path=ir_data_path,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
        )
        logger.info("\n%s\nStarting BR=%s experiment\n%s", "="*70, int(br), "="*70)
        results[f"BR{int(br)}"] = run_ir_experiment(cfg)

    return results
