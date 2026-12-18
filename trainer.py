"""
AeroTwin PINN Trainer.

Implements the full training loop for all four problem configurations:
  A. EEE-HPT Surface        — EEEHPTSurfaceNet
  B. EEE-HPT Throughflow    — EEEHPTThroughflowNet
  C. IR Effectiveness       — IREffectivenessNet
  D. LS94 Heat Transfer     — LS94HeatTransferNet

The trainer does NOT own problem definition or data loading.
Callers supply pre-prepared numpy arrays via prepare_training_data() from
the relevant PINNProblem subclass, then call Trainer.train().

Full-scale training is NOT started by this implementation.
The training loop is correctly wired and tested on small synthetic datasets.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from app.pinn.model_config import PINNConfig
from app.pinn.model_factory import build_model
from app.pinn.model_registry import PINNModelRegistry
from app.pinn.physics_loss import LossComponents
from app.evaluation.metrics import rmse as compute_rmse, mae as compute_mae
from app.training.training_config import TrainingConfig
from app.training.data_split import SplitResult, random_split, spatial_grid_split, split_arrays
from app.training.batch_sampler import TensorBatchSampler, arrays_to_tensors
from app.training.loss_tracker import LossTracker, EpochMetrics
from app.training.early_stopping import EarlyStopping
from app.training.checkpoint_manager import CheckpointManager
from app.training.training_history import TrainingHistory
from app.training.training_validator import TrainingValidator

logger = logging.getLogger(__name__)


# ── Tensor-preparation helpers ────────────────────────────────────────────────

def _t(arr: np.ndarray, device: str, requires_grad: bool = False) -> torch.Tensor:
    """NumPy → float32 column tensor on device, optionally with grad."""
    t = torch.tensor(arr, dtype=torch.float32)
    if t.ndim == 1:
        t = t.unsqueeze(1)
    t = t.to(device)
    if requires_grad:
        t.requires_grad_(True)
    return t


def _build_optimizer(
    model: nn.Module,
    config: TrainingConfig,
) -> torch.optim.Optimizer:
    """Instantiate the configured optimizer."""
    params = model.parameters()
    opt = config.optimizer.lower()
    if opt == "adam":
        return torch.optim.Adam(params, lr=config.learning_rate)
    elif opt == "adamw":
        return torch.optim.AdamW(params, lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    elif opt == "sgd":
        return torch.optim.SGD(params, lr=config.learning_rate,
                               weight_decay=config.weight_decay)
    elif opt == "lbfgs":
        return torch.optim.LBFGS(params, lr=config.learning_rate,
                                  max_iter=20, history_size=50)
    raise ValueError(f"Unsupported optimizer '{config.optimizer}'.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Instantiate the configured LR scheduler (or None)."""
    sched = config.scheduler.lower()
    if sched == "none":
        return None
    elif sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )
    elif sched == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.scheduler_step_size,
            gamma=config.scheduler_gamma,
        )
    elif sched == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=config.scheduler_gamma
        )
    elif sched == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=config.scheduler_patience, factor=config.scheduler_gamma,
        )
    raise ValueError(f"Unsupported scheduler '{config.scheduler}'.")


# ── TrainResult ───────────────────────────────────────────────────────────────

class TrainResult:
    """Returned by Trainer.train() on completion."""

    def __init__(
        self,
        problem_id:   str,
        epochs_run:   int,
        stopped_early: bool,
        best_val_loss: Optional[float],
        final_train_loss: float,
        checkpoint_path: Optional[Path],
        history_json:    Optional[Path],
        train_metrics:   Optional[Dict[str, float]] = None,
        val_metrics:     Optional[Dict[str, float]] = None,
        best_epoch:      Optional[int] = None,
        best_checkpoint_path: Optional[Path] = None,
        final_checkpoint_path: Optional[Path] = None,
        evaluated_from:  str = "best",
    ) -> None:
        self.problem_id      = problem_id
        self.epochs_run      = epochs_run
        self.stopped_early   = stopped_early
        self.best_val_loss   = best_val_loss
        self.final_train_loss = final_train_loss
        self.checkpoint_path = checkpoint_path
        self.history_json    = history_json
        self.train_metrics   = train_metrics or {}
        self.val_metrics     = val_metrics or {}
        self.best_epoch      = best_epoch
        self.best_checkpoint_path  = best_checkpoint_path
        self.final_checkpoint_path = final_checkpoint_path
        self.evaluated_from  = evaluated_from  # "best" | "final"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id":        self.problem_id,
            "epochs_run":        self.epochs_run,
            "stopped_early":     self.stopped_early,
            "best_val_loss":     self.best_val_loss,
            "best_epoch":        self.best_epoch,
            "final_train_loss":  self.final_train_loss,
            "checkpoint_path":   str(self.checkpoint_path) if self.checkpoint_path else None,
            "best_checkpoint_path":  str(self.best_checkpoint_path)  if self.best_checkpoint_path  else None,
            "final_checkpoint_path": str(self.final_checkpoint_path) if self.final_checkpoint_path else None,
            "evaluated_from":    self.evaluated_from,
            "history_json":      str(self.history_json)    if self.history_json    else None,
            "train_metrics":     self.train_metrics,
            "val_metrics":       self.val_metrics,
        }


# ── Main Trainer ──────────────────────────────────────────────────────────────

class Trainer:
    """PINN training orchestrator.

    Accepts pre-prepared numpy array dictionaries (from PINNProblem.prepare_training_data)
    and executes the full training loop:
      1. Validate config and arrays.
      2. Split data into train / val / test.
      3. Build model via build_model().
      4. Construct optimizer and scheduler.
      5. Train for config.epochs, logging every loss component.
      6. Validate at config.val_every_n_epochs.
      7. Apply early stopping.
      8. Save checkpoints at config.checkpoint_every_n_epochs and on best val.
      9. Persist history to JSON/CSV.
     10. Return TrainResult.

    Important restrictions (enforced, not circumvented):
      - PINNConfig.assert_complete() is called only when weight_pde > 0 or
        weight_bc > 0 (data-only training is always allowed for incomplete configs).
      - PDE loss is never silently enabled by this class.
      - Non-finite losses raise ValueError and halt training.
      - Coordinate tensors for PDE collocation have requires_grad=True.
    """

    def __init__(
        self,
        pinn_config:   PINNConfig,
        train_config:  TrainingConfig,
        registry:      Optional[PINNModelRegistry] = None,
    ) -> None:
        self.pinn_config  = pinn_config
        self.train_config = train_config
        self.registry     = registry
        self._model: Optional[nn.Module] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def train(
        self,
        arrays: Dict[str, np.ndarray],
        input_keys:  List[str],
        target_keys: List[str],
        split: Optional[SplitResult] = None,
    ) -> TrainResult:
        """Run the training loop.

        Args:
            arrays:       Dict of pre-prepared numpy arrays from prepare_training_data().
            input_keys:   Keys in `arrays` to use as network inputs.
            target_keys:  Keys in `arrays` to use as training targets.
            split:        Optional pre-computed SplitResult. If None, one is created.

        Returns:
            TrainResult with final metrics and checkpoint path.
        """
        tc = self.train_config
        pc = self.pinn_config

        # ── 1. Seed ───────────────────────────────────────────────────────────
        if tc.seed is not None:
            torch.manual_seed(tc.seed)
            np.random.seed(tc.seed)

        # ── 2. Validate ───────────────────────────────────────────────────────
        validator = TrainingValidator(pc, tc)
        validator.check_config()
        validator.check_arrays(arrays, input_keys + target_keys)

        # ── 3. Stack arrays into X (inputs) and Y (targets) ───────────────────
        X_all = np.column_stack([arrays[k] for k in input_keys])    # (N, D_in)
        Y_all = np.column_stack([arrays[k] for k in target_keys])   # (N, D_out)
        N = len(X_all)

        # ── 4. Split ──────────────────────────────────────────────────────────
        if split is None:
            if pc.dataset_id == "eee_hpt":
                split = spatial_grid_split(
                    N, tc.val_fraction, tc.test_fraction, tc.seed, pc.dataset_id
                )
            else:
                split = random_split(
                    N, tc.val_fraction, tc.test_fraction, tc.seed, pc.dataset_id
                )
        logger.info(split.summary())

        (X_tr, X_val, _), (Y_tr, Y_val, _) = split_arrays([X_all], split), split_arrays([Y_all], split)
        X_tr, X_val = X_tr[0], X_val[0]
        Y_tr, Y_val = Y_tr[0], Y_val[0]

        # ── 5. Build model ────────────────────────────────────────────────────
        model = build_model(pc, hidden_dims=tc.hidden_dims, activation=tc.activation,
                            seed=tc.seed, device=tc.device)
        self._model = model
        if self.registry:
            self.registry.register(model, pc, overwrite=True)

        # Validate tensor shapes
        X_tr_t = _t(X_tr, tc.device)
        Y_tr_t = _t(Y_tr, tc.device)
        expected_in  = model.net.config.input_dim
        expected_out = model.net.config.output_dim
        validator.check_tensors(X_tr_t, Y_tr_t, expected_in, expected_out)

        # ── 6. Optimizer and scheduler ────────────────────────────────────────
        optimizer  = _build_optimizer(model, tc)
        scheduler  = _build_scheduler(optimizer, tc)
        stopper    = EarlyStopping(tc.patience, tc.min_delta, pc.problem_id) if tc.early_stopping else None
        tracker    = LossTracker(pc.problem_id)
        ckpt_mgr   = CheckpointManager(tc.checkpoint_dir, pc.problem_id)
        history    = TrainingHistory(tc.checkpoint_dir, pc.problem_id)

        # Build batch sampler
        sampler = TensorBatchSampler(
            tensors=[_t(X_tr, tc.device), _t(Y_tr, tc.device)],
            batch_size=tc.batch_size,
            shuffle=True,
            seed=tc.seed,
            device=tc.device,
        )

        # ── 7. Training loop ──────────────────────────────────────────────────
        final_train_loss = float("inf")
        best_val_loss    = float("inf")
        best_epoch       = 0
        best_model_state: Optional[Dict[str, "torch.Tensor"]] = None
        best_ckpt_path:  Optional[Path] = None
        ckpt_path        = None
        stopped_early    = False

        for epoch in range(1, tc.epochs + 1):
            model.train()
            epoch_components = self._train_one_epoch(model, optimizer, sampler, tc)
            train_metrics = tracker.record_train(epoch, epoch_components)
            final_train_loss = epoch_components.loss_total

            # LR scheduler step
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(epoch_components.loss_total)
                else:
                    scheduler.step()

            # Finite check
            try:
                tracker.check_finite(epoch)
            except ValueError as exc:
                logger.error(str(exc))
                break

            # Gradient norm check
            validator.check_gradient_norm(model, epoch)

            # Validation
            val_metrics_obj = None
            if X_val.size > 0 and epoch % tc.val_every_n_epochs == 0:
                val_comp, val_mae, val_rmse = self._validate(
                    model, X_val, Y_val, tc.device, tc.weight_data, tc.weight_pde, tc.weight_bc
                )
                val_metrics_obj = tracker.record_val(epoch, val_comp, val_mae, val_rmse)

                # Track best (works with or without early stopping)
                if stopper is not None:
                    improved = stopper.update(val_comp.loss_total, epoch)
                    best_val_loss = stopper.best_loss
                else:
                    improved = val_comp.loss_total < best_val_loss
                    if improved:
                        best_val_loss = val_comp.loss_total

                if improved:
                    best_epoch = epoch
                    # In-memory copy of the best model state (CPU copy)
                    best_model_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
                    if tc.save_best:
                        best_ckpt_path = ckpt_mgr.save(
                            model, optimizer, epoch, tc,
                            val_loss=val_comp.loss_total, tag="best"
                        )
                        ckpt_path = best_ckpt_path

                if stopper is not None and stopper.should_stop:
                    logger.info("[%s] Early stopping at epoch %d.", pc.problem_id, epoch)
                    stopped_early = True
                    break

            # Periodic checkpoint
            if tc.checkpoint_every_n_epochs > 0 and epoch % tc.checkpoint_every_n_epochs == 0:
                ckpt_path = ckpt_mgr.save(
                    model, optimizer, epoch, tc,
                    val_loss=val_metrics_obj.loss_total if val_metrics_obj else float("inf"),
                    tag="periodic",
                )

            # Log and append history
            tracker.log_epoch(epoch)
            history.append(train_metrics)
            if val_metrics_obj:
                history.append(val_metrics_obj)
            if epoch % 100 == 0:
                history.save()

        # ── Save final.pt (current end-of-training state) ────────────────────
        final_ckpt_path = ckpt_mgr.save(
            model, optimizer, epoch, tc,
            val_loss=best_val_loss if math.isfinite(best_val_loss) else float("inf"),
            tag="final",
        )

        history.save()
        if self.registry and ckpt_path:
            self.registry.mark_trained(pc.problem_id)

        # ── Restore the BEST model state for evaluation ──────────────────────
        # Evaluation must use the best-validation checkpoint, not the final
        # epoch, whenever a best state was recorded.
        evaluated_from = "final"
        if best_model_state is not None:
            model.load_state_dict(
                {k: v.to(tc.device) for k, v in best_model_state.items()}
            )
            evaluated_from = "best"
            logger.info(
                "[%s] Restored best-validation state (epoch %d, val=%.6f) for evaluation.",
                pc.problem_id, best_epoch, best_val_loss,
            )

        # ── 8. Final evaluation metrics on train set ──────────────────────────
        model.eval()
        with torch.no_grad():
            X_tr_t = _t(X_tr, tc.device)
            pred = self._forward(model, X_tr_t, pc)
            Y_tr_np = Y_tr[:, 0] if Y_tr.ndim > 1 else Y_tr
            pred_np = pred.cpu().numpy()[:, 0] if pred.ndim > 1 else pred.cpu().numpy()
        final_mae  = float(compute_mae(pred_np,  Y_tr_np))
        final_rmse = float(compute_rmse(pred_np, Y_tr_np))

        return TrainResult(
            problem_id=pc.problem_id,
            epochs_run=epoch,
            stopped_early=stopped_early,
            best_val_loss=best_val_loss if math.isfinite(best_val_loss) else None,
            final_train_loss=final_train_loss,
            checkpoint_path=ckpt_path,
            history_json=history.json_path if history.json_path.exists() else None,
            train_metrics={"mae": final_mae, "rmse": final_rmse},
            best_epoch=best_epoch if best_model_state is not None else None,
            best_checkpoint_path=best_ckpt_path if best_model_state is not None else None,
            final_checkpoint_path=final_ckpt_path,
            evaluated_from=evaluated_from,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _train_one_epoch(
        self,
        model:     nn.Module,
        optimizer: torch.optim.Optimizer,
        sampler:   TensorBatchSampler,
        tc:        TrainingConfig,
    ) -> LossComponents:
        """Run one training epoch. Returns the final batch's LossComponents."""
        last_comp = LossComponents()
        for batch_X, batch_Y in sampler:
            optimizer.zero_grad()
            total_loss, comp = self._compute_loss_for_batch(
                model, batch_X, batch_Y, tc
            )
            total_loss.backward()
            # Gradient clipping (conservative cap)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            last_comp = comp
        return last_comp

    def _compute_loss_for_batch(
        self,
        model:   nn.Module,
        X_batch: torch.Tensor,
        Y_batch: torch.Tensor,
        tc:      TrainingConfig,
    ) -> Tuple[torch.Tensor, LossComponents]:
        """Dispatch to the correct network's compute_loss() method."""
        pc = self.pinn_config
        pt = pc.problem_type
        ds = pc.dataset_id

        if pt == "surface_heat_transfer" and ds == "eee_hpt":
            # EEEHPTSurfaceNet: inputs=(S,R), targets=(T_wall, T_adb)
            S = X_batch[:, 0:1]
            R = X_batch[:, 1:2]
            T_wall = Y_batch[:, 0:1]
            T_adb  = Y_batch[:, 1:2] if Y_batch.shape[1] > 1 else Y_batch[:, 0:1]
            return model.compute_loss(S, R, T_wall, T_adb)

        elif pt == "throughflow" and ds == "eee_hpt":
            # EEEHPTThroughflowNet: inputs=(X,R), targets=(Ts,Ps)
            X_ = X_batch[:, 0:1]
            R_ = X_batch[:, 1:2]
            Ts = Y_batch[:, 0:1]
            Ps = Y_batch[:, 1:2] if Y_batch.shape[1] > 1 else Y_batch[:, 0:1]
            return model.compute_loss(X_, R_, Ts, Ps)

        elif pt == "film_cooling_effectiveness" and ds == "ir_data":
            # IREffectivenessNet: inputs=(x/D, y/D), targets=(η,)
            x_D  = X_batch[:, 0:1]
            y_D  = X_batch[:, 1:2]
            eta  = Y_batch[:, 0:1]
            return model.compute_loss(x_D, y_D, eta)

        elif pt == "surface_heat_transfer" and ds == "ls94":
            # LS94HeatTransferNet: inputs=(S,), targets=(T,)
            S_ = X_batch[:, 0:1]
            T_ = Y_batch[:, 0:1]
            return model.compute_loss(S_, T_)

        else:
            raise ValueError(
                f"No loss dispatch for problem_type='{pt}', dataset_id='{ds}'."
            )

    def _validate(
        self,
        model:      nn.Module,
        X_val:      np.ndarray,
        Y_val:      np.ndarray,
        device:     str,
        w_data:     float,
        w_pde:      float,
        w_bc:       float,
    ) -> Tuple[LossComponents, float, float]:
        """Run validation and return (LossComponents, mae, rmse)."""
        model.eval()
        with torch.no_grad():
            X_t = _t(X_val, device)
            Y_t = _t(Y_val, device)
            pred = self._forward(model, X_t, self.pinn_config)
            Y_v  = Y_t[:, 0:1]
            P_v  = pred[:, 0:1]
            # Simple MSE-based loss components (data only for validation)
            data_loss = float(torch.mean((P_v - Y_v) ** 2).item())
            comp = LossComponents(
                loss_data=data_loss,
                loss_pde=0.0,
                loss_bc=0.0,
                loss_total=w_data * data_loss,
            )
        Y_np   = Y_val[:, 0] if Y_val.ndim > 1 else Y_val
        P_np   = pred.cpu().numpy()[:, 0] if pred.ndim > 1 else pred.cpu().numpy()
        val_mae  = float(compute_mae(P_np,  Y_np))
        val_rmse = float(compute_rmse(P_np, Y_np))
        model.train()
        return comp, val_mae, val_rmse

    def _forward(
        self,
        model: nn.Module,
        X:     torch.Tensor,
        pc:    PINNConfig,
    ) -> torch.Tensor:
        """Call the correct forward method for a given network type."""
        pt = pc.problem_type
        ds = pc.dataset_id
        if pt == "surface_heat_transfer" and ds == "eee_hpt":
            return model(X[:, 0:1], X[:, 1:2])
        elif pt == "throughflow":
            return model(X[:, 0:1], X[:, 1:2])
        elif pt == "film_cooling_effectiveness":
            return model(X[:, 0:1], X[:, 1:2])
        elif pt == "surface_heat_transfer" and ds == "ls94":
            return model(X[:, 0:1])
        else:
            raise ValueError(f"No forward dispatch for ('{pt}', '{ds}').")

    @property
    def model(self) -> Optional[nn.Module]:
        return self._model
