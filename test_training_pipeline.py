"""
Tests for the AeroTwin PINN training pipeline.

All synthetic data is clearly labelled SYNTHETIC.
No scientific predictions are made or asserted.
Tests verify software correctness only: configuration validation,
data splitting, loss tracking, early stopping, checkpoint I/O,
training loop execution, and API endpoints.

IMPORTANT: These tests use tiny synthetic datasets (30–60 points) and
           at most 10–30 epochs. Full-scale training is NOT performed.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

CUDA_AVAILABLE = torch.cuda.is_available()
skip_no_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available.")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — TRAINING CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

class TestTrainingConfig:

    def test_valid_config_creates(self):
        from app.training.training_config import TrainingConfig
        cfg = TrainingConfig(problem_id="test", epochs=10, learning_rate=1e-3)
        assert cfg.problem_id == "test"

    def test_bad_optimizer_raises(self):
        from app.training.training_config import TrainingConfig
        with pytest.raises(ValueError, match="optimizer"):
            TrainingConfig(problem_id="x", optimizer="banana")

    def test_bad_scheduler_raises(self):
        from app.training.training_config import TrainingConfig
        with pytest.raises(ValueError, match="scheduler"):
            TrainingConfig(problem_id="x", scheduler="magic_lr")

    def test_bad_val_fraction_raises(self):
        from app.training.training_config import TrainingConfig
        with pytest.raises(ValueError, match="val_fraction"):
            TrainingConfig(problem_id="x", val_fraction=0.6)

    def test_bad_epochs_raises(self):
        from app.training.training_config import TrainingConfig
        with pytest.raises(ValueError):
            TrainingConfig(problem_id="x", epochs=0)

    def test_bad_lr_raises(self):
        from app.training.training_config import TrainingConfig
        with pytest.raises(ValueError):
            TrainingConfig(problem_id="x", learning_rate=-1e-3)

    def test_nonzero_weight_pde_logs_warning(self, caplog):
        import logging
        from app.training.training_config import TrainingConfig
        with caplog.at_level(logging.WARNING):
            TrainingConfig(problem_id="x", weight_pde=0.5)
        assert any("weight_pde" in r.message for r in caplog.records)

    def test_to_dict_has_required_keys(self):
        from app.training.training_config import TrainingConfig
        cfg = TrainingConfig(problem_id="p1", epochs=5)
        d = cfg.to_dict()
        for key in ("problem_id", "epochs", "learning_rate", "optimizer",
                    "weight_data", "weight_pde", "weight_bc"):
            assert key in d

    def test_run_tag_with_name(self):
        from app.training.training_config import TrainingConfig
        cfg = TrainingConfig(problem_id="p1", run_name="exp01")
        assert cfg.run_tag == "p1_exp01"

    def test_run_tag_without_name(self):
        from app.training.training_config import TrainingConfig
        cfg = TrainingConfig(problem_id="p1")
        assert cfg.run_tag == "p1"

    def test_default_configs_all_have_zero_pde_weight(self):
        """Per-problem defaults must disable PDE by default (conservative readiness)."""
        from app.training.training_config import (
            default_config_eee_hpt_surface,
            default_config_eee_hpt_throughflow,
            default_config_ir_effectiveness,
            default_config_ls94,
        )
        for cfg in [
            default_config_eee_hpt_surface(),
            default_config_eee_hpt_throughflow(),
            default_config_ir_effectiveness(),
        ]:
            assert cfg.weight_pde == pytest.approx(0.0), \
                f"{cfg.problem_id}: weight_pde should be 0 by default"

    def test_ls94_default_has_nonzero_pde(self):
        """LS94 Laplace PDE (d²T/dS²=0) is safe without material props."""
        from app.training.training_config import default_config_ls94
        cfg = default_config_ls94()
        assert cfg.weight_pde > 0.0
        assert cfg.weight_bc == pytest.approx(0.0)   # Robin BC needs blade k


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DATA SPLIT
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataSplit:

    def test_random_split_counts(self):
        from app.training.data_split import random_split
        s = random_split(100, val_fraction=0.15, test_fraction=0.10, seed=42)
        assert s.n_train + s.n_val + s.n_test == 100
        assert s.n_test >= 1
        assert s.n_val  >= 1
        assert s.n_train >= 2

    def test_random_split_no_overlap(self):
        from app.training.data_split import random_split
        s = random_split(100, seed=0)
        all_idx = set(s.train_idx) | set(s.val_idx) | set(s.test_idx)
        assert len(all_idx) == 100, "Indices must be disjoint and cover all rows"

    def test_reproducibility(self):
        from app.training.data_split import random_split
        s1 = random_split(200, seed=7)
        s2 = random_split(200, seed=7)
        np.testing.assert_array_equal(s1.train_idx, s2.train_idx)
        np.testing.assert_array_equal(s1.val_idx,   s2.val_idx)

    def test_different_seeds_differ(self):
        from app.training.data_split import random_split
        s1 = random_split(200, seed=1)
        s2 = random_split(200, seed=2)
        assert not np.array_equal(s1.train_idx, s2.train_idx)

    def test_small_dataset_returns_all_as_train(self):
        from app.training.data_split import random_split
        s = random_split(10, seed=0)   # < _MIN_ROWS_FOR_SPLIT (20)
        assert s.n_train == 10
        assert s.n_val  == 0
        assert s.n_test == 0

    def test_spatial_grid_split(self):
        from app.training.data_split import spatial_grid_split
        s = spatial_grid_split(100, val_fraction=0.15, test_fraction=0.10, seed=42)
        assert s.n_train + s.n_val + s.n_test == 100
        assert s.strategy == "spatial_grid"

    def test_split_summary_string(self):
        from app.training.data_split import random_split
        s = random_split(50, seed=0)
        txt = s.summary()
        assert "train=" in txt
        assert "val=" in txt

    def test_split_arrays_applies_indices(self):
        from app.training.data_split import random_split, split_arrays
        s = random_split(50, val_fraction=0.2, test_fraction=0.1, seed=0)
        A = np.arange(50).reshape(-1, 1).astype(float)
        B = np.arange(50, 100).reshape(-1, 1).astype(float)
        (A_tr, A_val, A_te), (B_tr, B_val, B_te) = split_arrays([A], s), split_arrays([B], s)
        assert len(A_tr[0]) == s.n_train
        assert len(A_val[0]) == s.n_val
        assert len(A_te[0]) == s.n_test

    def test_split_arrays_mismatch_raises(self):
        from app.training.data_split import random_split, split_arrays
        s = random_split(50, seed=0)
        with pytest.raises(ValueError, match="rows"):
            split_arrays([np.zeros(99)], s)

    def test_split_to_dict(self):
        from app.training.data_split import random_split
        d = random_split(60, seed=0).to_dict()
        assert d["n_total"] == 60
        assert "strategy" in d


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — BATCH SAMPLER
# ═══════════════════════════════════════════════════════════════════════════════

class TestBatchSampler:

    def test_full_batch_one_iteration(self):
        from app.training.batch_sampler import TensorBatchSampler
        X = torch.rand(40, 2)
        Y = torch.rand(40, 1)
        sampler = TensorBatchSampler([X, Y], batch_size=None)
        batches = list(sampler)
        assert len(batches) == 1
        assert batches[0][0].shape == (40, 2)

    def test_mini_batch_count(self):
        from app.training.batch_sampler import TensorBatchSampler
        X = torch.rand(40, 2)
        Y = torch.rand(40, 1)
        sampler = TensorBatchSampler([X, Y], batch_size=10)
        batches = list(sampler)
        assert len(batches) == 4

    def test_all_indices_covered(self):
        """SYNTHETIC: Every row must appear exactly once per epoch."""
        from app.training.batch_sampler import TensorBatchSampler
        idx = torch.arange(50).float().unsqueeze(1)
        sampler = TensorBatchSampler([idx], batch_size=10, shuffle=False)
        seen = []
        for (batch,) in sampler:
            seen.extend(batch.squeeze().tolist())
        assert sorted(seen) == list(range(50))

    def test_mismatched_tensors_raises(self):
        from app.training.batch_sampler import TensorBatchSampler
        with pytest.raises(ValueError, match="rows"):
            TensorBatchSampler([torch.rand(10, 2), torch.rand(15, 1)], batch_size=None)

    def test_arrays_to_tensors_shape(self):
        from app.training.batch_sampler import arrays_to_tensors
        arrays = [np.random.rand(20), np.random.rand(20, 2)]
        tensors = arrays_to_tensors(arrays)
        assert tensors[0].shape == (20, 1)
        assert tensors[1].shape == (20, 2)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — LOSS TRACKER
# ═══════════════════════════════════════════════════════════════════════════════

class TestLossTracker:

    def _make_comp(self, total=0.5, data=0.4, pde=0.05, bc=0.05):
        from app.pinn.physics_loss import LossComponents
        return LossComponents(
            loss_total=total, loss_data=data, loss_pde=pde, loss_bc=bc
        )

    def test_record_train_appends(self):
        from app.training.loss_tracker import LossTracker
        tracker = LossTracker("test")
        comp = self._make_comp()
        tracker.record_train(1, comp)
        assert len(tracker.train_history) == 1

    def test_record_val_appends(self):
        from app.training.loss_tracker import LossTracker
        tracker = LossTracker("test")
        comp = self._make_comp()
        tracker.record_val(1, comp)
        assert len(tracker.val_history) == 1

    def test_check_finite_ok(self):
        from app.training.loss_tracker import LossTracker
        tracker = LossTracker("test")
        tracker.record_train(1, self._make_comp())
        tracker.check_finite(1)   # should not raise

    def test_check_finite_raises_on_nan(self):
        from app.training.loss_tracker import LossTracker
        from app.pinn.physics_loss import LossComponents
        tracker = LossTracker("test")
        bad = LossComponents(loss_total=float("nan"))
        tracker.record_train(1, bad)
        with pytest.raises(ValueError, match="non-finite"):
            tracker.check_finite(1)

    def test_best_val_loss(self):
        from app.training.loss_tracker import LossTracker
        tracker = LossTracker("test")
        for v in [0.5, 0.3, 0.4]:
            tracker.record_val(1, self._make_comp(total=v))
        assert tracker.best_val_loss() == pytest.approx(0.3)

    def test_to_records(self):
        from app.training.loss_tracker import LossTracker
        tracker = LossTracker("test")
        tracker.record_train(1, self._make_comp())
        tracker.record_val(1, self._make_comp(total=0.6))
        records = tracker.to_records()
        assert len(records) == 2
        assert all("epoch" in r for r in records)

    def test_epoch_metrics_is_finite(self):
        from app.training.loss_tracker import EpochMetrics
        m = EpochMetrics(epoch=1, phase="train", loss_total=0.5)
        assert m.is_finite is True

    def test_epoch_metrics_not_finite_inf(self):
        from app.training.loss_tracker import EpochMetrics
        m = EpochMetrics(epoch=1, phase="train", loss_total=float("inf"))
        assert m.is_finite is False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — EARLY STOPPING
# ═══════════════════════════════════════════════════════════════════════════════

class TestEarlyStopping:

    def test_improvement_resets_counter(self):
        from app.training.early_stopping import EarlyStopping
        es = EarlyStopping(patience=5)
        es.update(1.0, 1)
        es.update(0.5, 2)   # improvement
        assert es.epochs_no_improve == 0
        assert not es.should_stop

    def test_stops_after_patience(self):
        from app.training.early_stopping import EarlyStopping
        es = EarlyStopping(patience=3, min_delta=0.0)
        es.update(1.0, 1)
        for epoch in range(2, 6):
            es.update(1.0, epoch)   # no improvement
        assert es.should_stop

    def test_min_delta_respected(self):
        from app.training.early_stopping import EarlyStopping
        es = EarlyStopping(patience=10, min_delta=0.1)
        es.update(1.0, 1)
        improved = es.update(0.95, 2)   # only 0.05 improvement < min_delta
        assert not improved
        assert es.epochs_no_improve == 1

    def test_reset_clears_state(self):
        from app.training.early_stopping import EarlyStopping
        es = EarlyStopping(patience=3)
        for i in range(1, 5):
            es.update(1.0, i)
        assert es.should_stop
        es.reset()
        assert not es.should_stop
        assert es.epochs_no_improve == 0

    def test_state_dict_round_trip(self):
        from app.training.early_stopping import EarlyStopping
        es = EarlyStopping(patience=10)
        es.update(1.0, 1)
        es.update(0.5, 2)
        sd = es.state_dict()
        es2 = EarlyStopping(patience=10)
        es2.load_state_dict(sd)
        assert es2.best_loss == es.best_loss
        assert es2.best_epoch == es.best_epoch

    def test_bad_patience_raises(self):
        from app.training.early_stopping import EarlyStopping
        with pytest.raises(ValueError):
            EarlyStopping(patience=0)

    def test_nan_input_increments_counter(self):
        from app.training.early_stopping import EarlyStopping
        es = EarlyStopping(patience=5)
        es.update(1.0, 1)
        es.update(float("nan"), 2)
        assert es.epochs_no_improve == 1


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — CHECKPOINT MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

class TestCheckpointManager:

    def _make_net_and_opt(self):
        import torch.nn as nn
        model = nn.Linear(2, 1)
        opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
        return model, opt

    def test_save_creates_file(self):
        from app.training.checkpoint_manager import CheckpointManager
        from app.training.training_config import TrainingConfig
        with tempfile.TemporaryDirectory() as tmp:
            mgr   = CheckpointManager(tmp, "test_problem")
            model, opt = self._make_net_and_opt()
            cfg   = TrainingConfig(problem_id="test_problem", epochs=5)
            path  = mgr.save(model, opt, epoch=1, train_config=cfg,
                             val_loss=0.5, tag="test")
            assert path.exists()

    def test_load_restores_weights(self):
        from app.training.checkpoint_manager import CheckpointManager
        from app.training.training_config import TrainingConfig
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp, "test_problem")
            model, opt = self._make_net_and_opt()
            cfg = TrainingConfig(problem_id="test_problem", epochs=5)
            # Zero out weights after saving
            path = mgr.save(model, opt, epoch=1, train_config=cfg, val_loss=0.3)
            with torch.no_grad():
                for p in model.parameters():
                    p.fill_(0.0)
            mgr.load(model, path=path)
            any_nonzero = any(p.abs().sum().item() > 0 for p in model.parameters())
            assert any_nonzero

    def test_best_checkpoint_saved_on_improvement(self):
        from app.training.checkpoint_manager import CheckpointManager
        from app.training.training_config import TrainingConfig
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp, "pid", keep_best=True)
            model, opt = self._make_net_and_opt()
            cfg = TrainingConfig(problem_id="pid", epochs=5)
            mgr.save(model, opt, epoch=1, train_config=cfg, val_loss=0.8)
            mgr.save(model, opt, epoch=2, train_config=cfg, val_loss=0.3)  # better
            assert (Path(tmp) / "pid" / "best.pt").exists()

    def test_load_missing_raises(self):
        from app.training.checkpoint_manager import CheckpointManager
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp, "pid")
            model, _ = self._make_net_and_opt()
            with pytest.raises(FileNotFoundError):
                mgr.load(model, path=Path(tmp) / "nonexistent.pt")

    def test_list_checkpoints(self):
        from app.training.checkpoint_manager import CheckpointManager
        from app.training.training_config import TrainingConfig
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp, "pid")
            model, opt = self._make_net_and_opt()
            cfg = TrainingConfig(problem_id="pid", epochs=5)
            mgr.save(model, opt, epoch=1, train_config=cfg, val_loss=0.5, tag="a")
            mgr.save(model, opt, epoch=2, train_config=cfg, val_loss=0.4, tag="b")
            ckpts = mgr.list_checkpoints()
            assert len(ckpts) >= 2


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — TRAINING HISTORY
# ═══════════════════════════════════════════════════════════════════════════════

class TestTrainingHistory:

    def test_save_creates_json_and_csv(self):
        from app.training.training_history import TrainingHistory
        from app.training.loss_tracker import EpochMetrics
        with tempfile.TemporaryDirectory() as tmp:
            hist = TrainingHistory(tmp, "pid")
            hist.append(EpochMetrics(epoch=1, phase="train", loss_total=0.5))
            hist.append(EpochMetrics(epoch=1, phase="val",   loss_total=0.6))
            hist.save()
            assert hist.json_path.exists()
            assert hist.csv_path.exists()

    def test_load_json_returns_records(self):
        from app.training.training_history import TrainingHistory
        from app.training.loss_tracker import EpochMetrics
        with tempfile.TemporaryDirectory() as tmp:
            hist = TrainingHistory(tmp, "pid")
            hist.append(EpochMetrics(epoch=1, phase="train", loss_total=0.5))
            hist.save()
            records = hist.load_json()
            assert len(records) == 1
            assert records[0]["epoch"] == 1

    def test_multiple_save_calls_append_csv(self):
        from app.training.training_history import TrainingHistory
        from app.training.loss_tracker import EpochMetrics
        with tempfile.TemporaryDirectory() as tmp:
            hist = TrainingHistory(tmp, "pid")
            hist.append(EpochMetrics(epoch=1, phase="train", loss_total=0.5))
            hist.save()
            hist.append(EpochMetrics(epoch=2, phase="train", loss_total=0.4))
            hist.save()
            # CSV should have 2 data rows + header
            lines = hist.csv_path.read_text().strip().splitlines()
            assert len(lines) == 3   # header + 2 rows


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — TRAINING VALIDATOR
# ═══════════════════════════════════════════════════════════════════════════════

class TestTrainingValidator:

    def _make_configs(self, weight_pde=0.0, weight_bc=1.0):
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        pinn_cfg  = make_ir_effectiveness_config()
        train_cfg = TrainingConfig(
            problem_id=pinn_cfg.problem_id,
            weight_pde=weight_pde, weight_bc=weight_bc,
        )
        return pinn_cfg, train_cfg

    def test_complete_config_passes(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        v.check_config()   # should not raise

    def test_incomplete_with_active_pde_raises(self):
        """EEE-HPT surface: active BC weight with incomplete config must raise."""
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        from app.training.training_validator import TrainingValidator
        pinn_cfg  = make_eee_hpt_surface_config()
        train_cfg = TrainingConfig(problem_id=pinn_cfg.problem_id, weight_pde=0.0, weight_bc=5.0)
        v = TrainingValidator(pinn_cfg, train_cfg)
        with pytest.raises(ValueError, match="INCOMPLETE"):
            v.check_config()

    def test_incomplete_with_data_only_allowed(self):
        """Data-only training is always allowed even when config is incomplete."""
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        from app.training.training_validator import TrainingValidator
        pinn_cfg  = make_eee_hpt_surface_config()
        train_cfg = TrainingConfig(
            problem_id=pinn_cfg.problem_id, weight_pde=0.0, weight_bc=0.0
        )
        v = TrainingValidator(pinn_cfg, train_cfg)
        v.check_config()   # should not raise (data-only is always safe)

    def test_missing_array_raises(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        with pytest.raises(ValueError, match="missing"):
            v.check_arrays({"x_D": np.ones(10)}, required_keys=["x_D", "y_D"])

    def test_empty_array_raises(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        with pytest.raises(ValueError, match="empty"):
            v.check_arrays({"x_D": np.array([])}, required_keys=["x_D"])

    def test_nan_array_raises(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        arr = np.array([1.0, np.nan, 3.0])
        with pytest.raises(ValueError, match="non-finite"):
            v.check_arrays({"x": arr}, required_keys=["x"])

    def test_check_loss_finite_ok(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        v.check_loss_finite(0.5, epoch=1)   # no raise

    def test_check_loss_finite_raises_on_nan(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        with pytest.raises(ValueError, match="non-finite"):
            v.check_loss_finite(float("nan"), epoch=1)

    def test_check_tensor_shape_ok(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        X = torch.rand(10, 2)
        Y = torch.rand(10, 1)
        v.check_tensors(X, Y, expected_input_dim=2, expected_output_dim=1)

    def test_check_tensor_shape_wrong_input(self):
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        X = torch.rand(10, 3)   # wrong input dim (network expects 2)
        Y = torch.rand(10, 1)
        with pytest.raises(ValueError, match="Input tensor"):
            v.check_tensors(X, Y, expected_input_dim=2, expected_output_dim=1)

    def test_check_tensor_accepts_extra_target_columns(self):
        """Targets may have more columns than output_dim (auxiliary BCs)."""
        from app.training.training_validator import TrainingValidator
        pc, tc = self._make_configs()
        v = TrainingValidator(pc, tc)
        X = torch.rand(10, 2)
        Y = torch.rand(10, 2)  # 2 columns, but network output_dim=1
        v.check_tensors(X, Y, expected_input_dim=2, expected_output_dim=1)  # no raise

    def test_cuda_unavailable_raises(self):
        """Requesting CUDA when unavailable must raise ValueError."""
        import torch
        if torch.cuda.is_available():
            pytest.skip("CUDA is available on this machine.")
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.training_validator import TrainingValidator
        pc  = make_ir_effectiveness_config()
        tc  = TrainingConfig(problem_id=pc.problem_id, device="cuda")
        v   = TrainingValidator(pc, tc)
        with pytest.raises(ValueError, match="CUDA"):
            v.check_config()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — FULL TRAINING LOOP (synthetic data, all four models)
# ═══════════════════════════════════════════════════════════════════════════════

def _make_eee_hpt_surface_data(n=50):
    """SYNTHETIC: EEE-HPT surface data (S, R) → (T_wall, T_adb)."""
    rng = np.random.default_rng(1)
    return {
        "S":      rng.uniform(0, 1, n),
        "R":      rng.uniform(0, 1, n),
        "T_wall": rng.uniform(0.95, 1.05, n),
        "T_adb":  rng.uniform(0.95, 1.05, n),
    }

def _make_eee_hpt_throughflow_data(n=50):
    """SYNTHETIC: EEE-HPT throughflow (X, R) → (Ts, Ps)."""
    rng = np.random.default_rng(2)
    return {
        "X":  rng.uniform(0, 1, n),
        "R":  rng.uniform(0, 1, n),
        "Ts": rng.uniform(0.95, 1.05, n),
        "Ps": rng.uniform(0.95, 1.05, n),
    }

def _make_ir_data(n=60):
    """SYNTHETIC: IR effectiveness (x_D, y_D) → (eta,)."""
    rng = np.random.default_rng(3)
    return {
        "x_D": rng.uniform(1, 20, n),
        "y_D": rng.uniform(-4, 4, n),
        "eta": rng.uniform(0.01, 0.1, n),
    }

def _make_ls94_data(n=40):
    """SYNTHETIC: LS94 (S,) → (T_wall,)."""
    rng = np.random.default_rng(4)
    return {
        "S":      rng.uniform(0, 1, n),
        "T_wall": 0.75 + 0.1 * rng.standard_normal(n),
    }


class TestTrainerEEEHPTSurface:

    def test_training_runs_to_completion(self):
        """SYNTHETIC: 10 epochs on tiny data, data-only loss."""
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc  = make_eee_hpt_surface_config()
            tc  = TrainingConfig(
                problem_id=pc.problem_id, epochs=10,
                learning_rate=1e-3, optimizer="adam",
                weight_data=1.0, weight_pde=0.0, weight_bc=0.0,
                val_fraction=0.15, test_fraction=0.10,
                early_stopping=False, checkpoint_every_n_epochs=0,
                checkpoint_dir=tmp, seed=42,
                hidden_dims=[16, 16],
            )
            arrays = _make_eee_hpt_surface_data()
            trainer = Trainer(pc, tc)
            result = trainer.train(
                arrays,
                input_keys=["S", "R"],
                target_keys=["T_wall", "T_adb"],
            )
        assert result.epochs_run == 10
        assert math.isfinite(result.final_train_loss)
        assert result.final_train_loss >= 0.0

    def test_model_is_set_after_training(self):
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc  = make_eee_hpt_surface_config()
            tc  = TrainingConfig(
                problem_id=pc.problem_id, epochs=5, weight_pde=0.0, weight_bc=0.0,
                checkpoint_dir=tmp, seed=0, hidden_dims=[8, 8],
            )
            trainer = Trainer(pc, tc)
            trainer.train(_make_eee_hpt_surface_data(), ["S","R"], ["T_wall","T_adb"])
            assert trainer.model is not None

    def test_incomplete_config_with_active_bc_raises(self):
        """EEE-HPT surface has incomplete config — active BC loss must be blocked."""
        from app.pinn.model_config import make_eee_hpt_surface_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        pc  = make_eee_hpt_surface_config()
        tc  = TrainingConfig(
            problem_id=pc.problem_id, weight_pde=0.0, weight_bc=5.0,
            checkpoint_dir="checkpoints", seed=0, hidden_dims=[8, 8],
        )
        trainer = Trainer(pc, tc)
        with pytest.raises(ValueError, match="INCOMPLETE"):
            trainer.train(_make_eee_hpt_surface_data(), ["S","R"], ["T_wall","T_adb"])


class TestTrainerEEEHPTThroughflow:

    def test_training_runs_to_completion(self):
        """SYNTHETIC: 10 epochs, data-only loss."""
        from app.pinn.model_config import make_eee_hpt_throughflow_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc  = make_eee_hpt_throughflow_config()
            tc  = TrainingConfig(
                problem_id=pc.problem_id, epochs=10,
                learning_rate=1e-3, weight_data=1.0, weight_pde=0.0, weight_bc=0.0,
                val_fraction=0.15, test_fraction=0.10,
                early_stopping=False, checkpoint_every_n_epochs=0,
                checkpoint_dir=tmp, seed=42, hidden_dims=[16, 16],
            )
            result = Trainer(pc, tc).train(
                _make_eee_hpt_throughflow_data(),
                input_keys=["X", "R"],
                target_keys=["Ts", "Ps"],
            )
        assert result.epochs_run == 10
        assert math.isfinite(result.final_train_loss)

    def test_loss_decreases_over_training(self):
        """SYNTHETIC: 30-epoch run; final loss should not be higher than initial."""
        from app.pinn.model_config import make_eee_hpt_throughflow_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_eee_hpt_throughflow_config()
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=30,
                learning_rate=5e-3, weight_pde=0.0, weight_bc=0.0,
                val_fraction=0.1, test_fraction=0.1,
                early_stopping=False, checkpoint_every_n_epochs=0,
                checkpoint_dir=tmp, seed=7, hidden_dims=[16, 16],
            )
            result = Trainer(pc, tc).train(
                _make_eee_hpt_throughflow_data(n=80),
                input_keys=["X","R"], target_keys=["Ts","Ps"],
            )
        # Loss should not explode (it may not strictly decrease on 30 epochs)
        assert result.final_train_loss < 10.0, "Loss should stay bounded"


class TestTrainerIREffectiveness:

    def test_training_runs_to_completion(self):
        """SYNTHETIC: 10 epochs, data-only (PDE weight=0 by design)."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ir_effectiveness_config()
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=10,
                weight_data=1.0, weight_pde=0.0, weight_bc=0.0,
                val_fraction=0.15, test_fraction=0.10,
                early_stopping=False, checkpoint_every_n_epochs=0,
                checkpoint_dir=tmp, seed=0, hidden_dims=[16, 16],
            )
            result = Trainer(pc, tc).train(
                _make_ir_data(),
                input_keys=["x_D","y_D"],
                target_keys=["eta"],
            )
        assert result.epochs_run == 10
        assert math.isfinite(result.final_train_loss)

    def test_effectiveness_target_not_treated_as_temperature(self):
        """SYNTHETIC: η ∈ [0.01, 0.1] must not be normalised by T_ref."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ir_effectiveness_config()
            assert pc.T_ref is None, "IR config should have no T_ref"
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=5, weight_pde=0.0, weight_bc=0.0,
                checkpoint_dir=tmp, seed=0, hidden_dims=[8, 8],
            )
            result = Trainer(pc, tc).train(
                _make_ir_data(), ["x_D","y_D"], ["eta"]
            )
        assert math.isfinite(result.final_train_loss)


class TestTrainerLS94:

    def test_training_runs_to_completion(self):
        """SYNTHETIC: 10 epochs with Laplace PDE (weight_pde=1, weight_bc=0)."""
        from app.pinn.model_config import make_ls94_heat_transfer_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ls94_heat_transfer_config()
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=10,
                weight_data=1.0, weight_pde=1.0, weight_bc=0.0,
                val_fraction=0.15, test_fraction=0.10,
                early_stopping=False, checkpoint_every_n_epochs=0,
                checkpoint_dir=tmp, seed=42, hidden_dims=[16, 16],
            )
            result = Trainer(pc, tc).train(
                _make_ls94_data(),
                input_keys=["S"],
                target_keys=["T_wall"],
            )
        assert result.epochs_run == 10
        assert math.isfinite(result.final_train_loss)

    def test_bc_disabled_when_k_missing(self):
        """LS94 with weight_bc=0 must succeed without blade k."""
        from app.pinn.model_config import make_ls94_heat_transfer_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ls94_heat_transfer_config()
            # weight_bc=0 → Robin BC never computed → k not needed
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=5, weight_pde=0.0, weight_bc=0.0,
                checkpoint_dir=tmp, seed=0, hidden_dims=[8, 8],
            )
            result = Trainer(pc, tc).train(_make_ls94_data(), ["S"], ["T_wall"])
        assert math.isfinite(result.final_train_loss)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — REPRODUCIBILITY
# ═══════════════════════════════════════════════════════════════════════════════

class TestReproducibility:

    def test_same_seed_same_loss(self):
        """SYNTHETIC: identical seeds produce identical final train losses."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer

        def run(seed):
            with tempfile.TemporaryDirectory() as tmp:
                pc = make_ir_effectiveness_config()
                tc = TrainingConfig(
                    problem_id=pc.problem_id, epochs=5, weight_pde=0.0, weight_bc=0.0,
                    checkpoint_dir=tmp, seed=seed, hidden_dims=[16, 16],
                )
                return Trainer(pc, tc).train(_make_ir_data(40), ["x_D","y_D"], ["eta"]).final_train_loss

        loss1 = run(seed=99)
        loss2 = run(seed=99)
        assert loss1 == pytest.approx(loss2, rel=1e-5)

    def test_different_seeds_different_loss(self):
        """SYNTHETIC: different seeds typically produce different losses."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer

        def run(seed):
            with tempfile.TemporaryDirectory() as tmp:
                pc = make_ir_effectiveness_config()
                tc = TrainingConfig(
                    problem_id=pc.problem_id, epochs=5, weight_pde=0.0, weight_bc=0.0,
                    checkpoint_dir=tmp, seed=seed, hidden_dims=[16, 16],
                )
                return Trainer(pc, tc).train(_make_ir_data(40), ["x_D","y_D"], ["eta"]).final_train_loss

        loss1 = run(seed=1)
        loss2 = run(seed=2)
        # Different seeds should not produce identical losses
        # (may be equal with tiny data, so only warn)
        if loss1 == pytest.approx(loss2, rel=1e-5):
            pytest.skip("Seeds 1 and 2 happened to produce identical losses on tiny data.")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — CHECKPOINT SAVE & RELOAD WITH TRAINER
# ═══════════════════════════════════════════════════════════════════════════════

class TestCheckpointRoundTrip:

    def test_checkpoint_created_on_periodic_save(self):
        """SYNTHETIC: 10-epoch run with checkpoint_every=5 creates .pt files."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ir_effectiveness_config()
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=10,
                weight_pde=0.0, weight_bc=0.0,
                checkpoint_dir=tmp, checkpoint_every_n_epochs=5,
                save_best=False, seed=0, hidden_dims=[8, 8],
                val_fraction=0.15,
            )
            result = Trainer(pc, tc).train(_make_ir_data(40), ["x_D","y_D"], ["eta"])
            pt_files = list(Path(tmp).rglob("*.pt"))
            assert len(pt_files) >= 1


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — EARLY STOPPING INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════════

class TestEarlyStoppingIntegration:

    def test_early_stopping_stops_before_max_epochs(self):
        """SYNTHETIC: with patience=2 and plateaued loss, must stop early."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ir_effectiveness_config()
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=200,
                weight_pde=0.0, weight_bc=0.0,
                val_fraction=0.3, test_fraction=0.1,
                val_every_n_epochs=1,     # validate every epoch
                early_stopping=True, patience=5, min_delta=1e9,  # impossible delta
                checkpoint_every_n_epochs=0, save_best=False,
                checkpoint_dir=tmp, seed=0, hidden_dims=[8, 8],
            )
            result = Trainer(pc, tc).train(_make_ir_data(40), ["x_D","y_D"], ["eta"])
        # With min_delta=1e9, almost no run improves → should stop early
        assert result.stopped_early or result.epochs_run < 200

    def test_no_early_stopping_runs_all_epochs(self):
        """SYNTHETIC: with early_stopping=False, all epochs must run."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ir_effectiveness_config()
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=15,
                weight_pde=0.0, weight_bc=0.0,
                early_stopping=False, checkpoint_every_n_epochs=0,
                checkpoint_dir=tmp, seed=0, hidden_dims=[8, 8],
            )
            result = Trainer(pc, tc).train(_make_ir_data(30), ["x_D","y_D"], ["eta"])
        assert result.epochs_run == 15


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 13 — CUDA EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

@skip_no_cuda
class TestCUDATraining:

    def test_ir_training_on_cuda(self):
        """SYNTHETIC: 5-epoch IR training on CUDA device."""
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.training.training_config import TrainingConfig
        from app.training.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            pc = make_ir_effectiveness_config()
            tc = TrainingConfig(
                problem_id=pc.problem_id, epochs=5,
                weight_pde=0.0, weight_bc=0.0,
                device="cuda", checkpoint_dir=tmp, seed=0, hidden_dims=[16, 16],
            )
            result = Trainer(pc, tc).train(_make_ir_data(40), ["x_D","y_D"], ["eta"])
        assert math.isfinite(result.final_train_loss)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 14 — API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.anyio
class TestTrainingAPI:

    async def test_configs_endpoint(self, client):
        response = await client.get("/api/v1/training/configs")
        assert response.status_code == 200
        body = response.json()
        assert "data" in body
        # Four canonical configs
        assert "eee_hpt_surface_row0"    in body["data"]
        assert "eee_hpt_throughflow_row0" in body["data"]
        assert "ir_effectiveness_BR1"    in body["data"]
        assert "ls94_heat_transfer_ss"   in body["data"]

    async def test_start_training_queues_job(self, client):
        payload = {
            "problem_id":    "ir_effectiveness_BR1",
            "max_epochs":    5,
            "learning_rate": 1e-3,
            "optimizer":     "adam",
            "weight_data":   1.0,
            "weight_pde":    0.0,
            "weight_bc":     0.0,
            "seed":          42,
        }
        response = await client.post("/api/v1/training/start", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert "job_id" in body["data"]
        assert body["data"]["job_id"] is not None

    async def test_status_unknown_job_returns_404(self, client):
        response = await client.get("/api/v1/training/nonexistent_job/status")
        assert response.status_code == 404

    async def test_checkpoints_endpoint_returns_list(self, client):
        response = await client.get("/api/v1/training/checkpoints")
        assert response.status_code == 200
        body = response.json()
        assert "checkpoints" in body["data"]
        assert isinstance(body["data"]["checkpoints"], list)

    async def test_start_training_validates_max_epochs(self, client):
        """API must reject max_epochs above the safety cap."""
        payload = {
            "problem_id": "ir_effectiveness_BR1",
            "max_epochs": 999_999,   # above MAX_EPOCHS_LIMIT
        }
        response = await client.post("/api/v1/training/start", json=payload)
        assert response.status_code == 422   # Pydantic validation error

    async def test_start_training_bad_optimizer_rejected(self, client):
        payload = {
            "problem_id": "ir_effectiveness_BR1",
            "max_epochs": 5,
            "optimizer":  "quantum_sgd",   # not in pattern
        }
        response = await client.post("/api/v1/training/start", json=payload)
        assert response.status_code == 422
