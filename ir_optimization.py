"""
IR Effectiveness — Final Optimization Experiments (Prompt 10).

Runs:
  1. BR2 deeper-network completion (6×64, full 400 epochs, same seed as the
     truncated Prompt-9 run — deterministic restart).
  2. Combined architecture (6×128 tanh) for BR1 and BR2.
  3. Optional Fourier-feature encoding experiment.

All experiments:
  - Use the ORIGINAL baseline spatial split (test set never changes).
  - Data loss only (PDE=0, BC=0).
  - Save best.pt AND final.pt separately (new Trainer behaviour).
  - Evaluation uses the best-validation state.
  - Record best epoch, final epoch, and full block/subgroup errors.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

OPT_DIR = Path("experiments/ir_optimization")


@dataclass
class OptExperiment:
    """One optimization experiment configuration."""
    experiment_id:   str
    br:              int
    description:     str
    change:          str
    hidden_dims:     List[int]
    activation:      str = "tanh"
    epochs:          int = 400
    learning_rate:   float = 1e-3
    batch_size:      int = 4096
    seed:            int = 42
    device:          str = "cpu"
    normalise_inputs: bool = False
    fourier_features: bool = False
    fourier_dim:     int = 8
    # Results (filled by runner)
    best_val_loss:   Optional[float] = None
    best_epoch:      Optional[int]   = None
    epochs_run:      Optional[int]   = None
    stopped_early:   Optional[bool]  = None
    test_mae:        Optional[float] = None
    test_rmse:       Optional[float] = None
    test_r2:         Optional[float] = None
    runtime_seconds: Optional[float] = None
    evaluated_from:  Optional[str]    = None


def fourier_encode(X: np.ndarray, dim: int = 8) -> np.ndarray:
    """Random Fourier feature encoding of 2-D coordinates.

    Maps (x, y) → [x, y, sin(B1·[x,y]), cos(B1·[x,y]), ..., sin(Bdim·[x,y]), cos(Bdim·[x,y])]
    with fixed random frequencies B (seeded for reproducibility).
    Input dim becomes 2 + 2*dim.
    """
    rng = np.random.default_rng(123)
    B = rng.normal(0.0, 1.0, size=(dim, 2))  # (dim, 2)
    proj = X @ B.T                           # (N, dim)
    return np.column_stack([X, np.sin(proj), np.cos(proj)])


def run_opt_experiment(
    exp: OptExperiment,
    split,
    x_D: np.ndarray,
    y_D: np.ndarray,
    eta: np.ndarray,
) -> OptExperiment:
    """Run one optimization experiment on the ORIGINAL split."""
    from app.pinn.model_config import make_ir_effectiveness_config
    from app.training.training_config import TrainingConfig
    from app.training.trainer import Trainer
    from app.evaluation.metrics import mae as compute_mae
    from app.training.evaluation_report import _r_squared
    import dataclasses

    out_dir = OPT_DIR / exp.experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("═══ %s ═══", exp.experiment_id)
    logger.info("  %s", exp.description)

    # Build input features
    X_all = np.column_stack([x_D, y_D])
    if exp.fourier_features:
        X_all = fourier_encode(X_all, dim=exp.fourier_dim)
        logger.info("  Fourier encoding: input dim 2 → %d", X_all.shape[1])

    # Z-score normalisation (applied AFTER Fourier encoding if both enabled)
    if exp.normalise_inputs:
        mu = X_all[split.train_idx].mean(axis=0)
        sd = X_all[split.train_idx].std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        X_all = (X_all - mu) / sd

    # The Fourier experiment needs a network with larger input_dim.
    # The IREffectivenessNet is hard-wired to input_dim=2, so for the
    # Fourier variant we train a raw FullyConnectedNet instead and treat
    # its output as η. This is documented as a deviation.
    if exp.fourier_features:
        from app.pinn.architecture import FullyConnectedNet, NetworkConfig
        # Seed explicitly for reproducibility of the batch permutation
        torch.manual_seed(exp.seed)
        np.random.seed(exp.seed)
        net_cfg = NetworkConfig(
            input_dim=X_all.shape[1], output_dim=1,
            hidden_dims=exp.hidden_dims, activation=exp.activation,
            seed=exp.seed, device=exp.device, problem_id=exp.experiment_id,
        )
        model = FullyConnectedNet(net_cfg)
        opt_inner = torch.optim.Adam(model.parameters(), lr=exp.learning_rate)
        t0 = time.monotonic()
        Xtr = torch.tensor(X_all[split.train_idx], dtype=torch.float32)
        Ytr = torch.tensor(eta[split.train_idx], dtype=torch.float32).unsqueeze(1)
        Xva = torch.tensor(X_all[split.val_idx], dtype=torch.float32)
        Yva = torch.tensor(eta[split.val_idx], dtype=torch.float32).unsqueeze(1)
        best_val, best_state, best_ep = float("inf"), None, 0
        n_tr = len(Xtr)
        for epoch in range(1, exp.epochs + 1):
            model.train()
            perm = torch.randperm(n_tr)
            for s in range(0, n_tr, exp.batch_size):
                idx = perm[s:s + exp.batch_size]
                opt_inner.zero_grad()
                pred = model(Xtr[idx])
                loss = torch.mean((pred - Ytr[idx]) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt_inner.step()
            if epoch % 25 == 0 or epoch == exp.epochs:
                model.eval()
                with torch.no_grad():
                    pv = model(Xva)
                    vl = float(torch.mean((pv - Yva) ** 2))
                if vl < best_val:
                    best_val, best_ep = vl, epoch
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
            # Persist the best Fourier model state
            ck_dir = out_dir / "checkpoints"
            ck_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best_state, "epoch": best_ep,
                        "val_loss": best_val, "input_dim": X_all.shape[1],
                        "hidden_dims": exp.hidden_dims,
                        "fourier_dim": exp.fourier_dim,
                        "normalise_inputs": exp.normalise_inputs},
                       ck_dir / "best_fourier.pt")
        model.eval()
        Xte = torch.tensor(X_all[split.test_idx], dtype=torch.float32)
        Yte = eta[split.test_idx]
        with torch.no_grad():
            pred = model(Xte).numpy().flatten()
        exp.best_val_loss = best_val
        exp.best_epoch = best_ep
        exp.epochs_run = exp.epochs
        exp.stopped_early = False
        exp.runtime_seconds = round(time.monotonic() - t0, 1)
        exp.evaluated_from = "best"
        exp.test_mae  = float(compute_mae(pred, Yte))
        exp.test_rmse = float(np.sqrt(np.mean((pred - Yte) ** 2)))
        exp.test_r2   = float(_r_squared(Yte, pred))
        # Block + subgroup errors (blocks use the ORIGINAL x/D, y/D)
        errs = block_and_subgroup_errors(exp.br, x_D, y_D, eta, pred, split)
        (out_dir / "block_errors.json").write_text(json.dumps(errs, indent=2))
        logger.info("  Block errors: worst MAE=%.5f, neg-η MAE=%s (n=%d)",
                    errs["blocks"][0]["mae"] if errs["blocks"] else float("nan"),
                    errs["mae_neg"], errs["n_neg"])
    else:
        # Standard path through the existing Trainer pipeline
        pinn_cfg = make_ir_effectiveness_config(blowing_ratio=float(exp.br))
        pinn_cfg = dataclasses.replace(pinn_cfg,
                                       weight_data=1.0, weight_pde=0.0, weight_bc=0.0)
        train_cfg = TrainingConfig(
            problem_id=exp.experiment_id,
            run_name=exp.experiment_id,
            epochs=exp.epochs,
            learning_rate=exp.learning_rate,
            optimizer="adam",
            batch_size=exp.batch_size,
            weight_data=1.0, weight_pde=0.0, weight_bc=0.0,
            scheduler="cosine",
            val_fraction=0.15, test_fraction=0.10,
            val_every_n_epochs=25,
            early_stopping=False,
            checkpoint_dir=str(out_dir / "checkpoints"),
            checkpoint_every_n_epochs=0,
            save_best=True,
            device=exp.device,
            seed=exp.seed,
            hidden_dims=exp.hidden_dims,
            activation=exp.activation,
        )
        t0 = time.monotonic()
        # Trainer re-splits internally if split is None — pass arrays for the
        # full dataset and our split; but our input features may be
        # normalised, so build the arrays dict accordingly.
        arrays = {"x_D": X_all[:, 0], "y_D": X_all[:, 1], "eta": eta}
        trainer = Trainer(pinn_cfg, train_cfg)
        result = trainer.train(arrays, ["x_D", "y_D"], ["eta"], split=split)
        exp.runtime_seconds = round(time.monotonic() - t0, 1)
        exp.best_val_loss = result.best_val_loss
        exp.best_epoch    = result.best_epoch
        exp.epochs_run    = result.epochs_run
        exp.stopped_early = result.stopped_early
        exp.evaluated_from = result.evaluated_from

        # Test evaluation with the best state (Trainer already restored it)
        model = trainer.model
        model.eval()
        X_te = X_all[split.test_idx]
        Y_te = eta[split.test_idx]
        with torch.no_grad():
            t = torch.tensor(X_te, dtype=torch.float32)
            pred = model(t[:, 0:1], t[:, 1:2]).numpy().flatten()
        exp.test_mae  = float(compute_mae(pred, Y_te))
        exp.test_rmse = float(np.sqrt(np.mean((pred - Y_te) ** 2)))
        exp.test_r2   = float(_r_squared(Y_te, pred))

    # Save result
    result = {
        "experiment_id":  exp.experiment_id,
        "br":             exp.br,
        "description":    exp.description,
        "change":         exp.change,
        "hidden_dims":    exp.hidden_dims,
        "activation":     exp.activation,
        "fourier_features": exp.fourier_features,
        "normalise_inputs": exp.normalise_inputs,
        "epochs_configured": exp.epochs,
        "epochs_run":     exp.epochs_run,
        "best_epoch":     exp.best_epoch,
        "stopped_early":  exp.stopped_early,
        "best_val_loss":  exp.best_val_loss,
        "evaluated_from": exp.evaluated_from,
        "test_mae":       exp.test_mae,
        "test_rmse":      exp.test_rmse,
        "test_r2":        exp.test_r2,
        "runtime_seconds": exp.runtime_seconds,
        "device":         exp.device,
        "seed":           exp.seed,
        "pde_disabled":   True,
        "bc_disabled":    True,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Also save best/final checkpoint paths if produced by the Trainer path
    ck_dir = out_dir / "checkpoints" / exp.experiment_id
    if ck_dir.exists():
        result["best_checkpoint"]  = str(ck_dir / "best.pt")
        result["final_checkpoint"] = str(ck_dir / "final.pt")

    logger.info("  epochs=%s best_ep=%s val=%.6f | test MAE=%.6f RMSE=%.6f R²=%.4f (%.0fs, from %s)",
                exp.epochs_run, exp.best_epoch, exp.best_val_loss or 0,
                exp.test_mae, exp.test_rmse, exp.test_r2,
                exp.runtime_seconds or 0, exp.evaluated_from)

    return exp


def block_and_subgroup_errors(
    br: int,
    x_D: np.ndarray,
    y_D: np.ndarray,
    eta: np.ndarray,
    pred: np.ndarray,
    split,
    n_x: int = 8, n_y: int = 4,
) -> dict:
    """Per-block MAE/bias + negative-η subgroup analysis on the test set."""
    tx, ty = x_D[split.test_idx], y_D[split.test_idx]
    et, pr = eta[split.test_idx], pred
    xmin, xmax = x_D.min(), x_D.max()
    ymin, ymax = y_D.min(), y_D.max()
    dx = (xmax - xmin) / n_x + 1e-10
    dy = (ymax - ymin) / n_y + 1e-10
    bx = np.floor((tx - xmin) / dx).astype(int).clip(0, n_x - 1)
    by = np.floor((ty - ymin) / dy).astype(int).clip(0, n_y - 1)
    blocks = []
    for ix in range(n_x):
        for iy in range(n_y):
            m = (bx == ix) & (by == iy)
            if not m.any():
                continue
            err = pr[m] - et[m]
            blocks.append(dict(
                block_x=ix, block_y=iy, n=int(m.sum()),
                mae=float(np.mean(np.abs(err))),
                bias=float(np.mean(err)),
                eta_mean=float(np.mean(et[m])),
            ))
    blocks.sort(key=lambda b: b["mae"], reverse=True)
    neg = et < 0
    return dict(
        br=br,
        blocks=blocks,
        mae_neg=float(np.mean(np.abs(pr[neg] - et[neg]))) if neg.any() else None,
        n_neg=int(neg.sum()),
        mae_pos=float(np.mean(np.abs(pr[~neg] - et[~neg]))) if (~neg).any() else None,
        n_pos=int((~neg).sum()),
    )
