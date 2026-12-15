# AeroTwin – Day 3 Progress Report

**Date:** 2026-12-08
**Branch:** Thilagavathi
**Scope:** Physics-Informed Neural Network (PINN) implementation and
evaluation (Week 2 tasks, completed locally and verified)

## Day 3 Objective

Turn the Day 2 basic neural network into a true Physics-Informed
Neural Network: enforce the 3D transient heat equation during
training with PyTorch autograd, keep the Day 2 baseline available for
honest comparison, and verify every new component with independent
tests.

## Activities Completed (all verified by running code)

### 1. PINN architecture
- Reused the existing `TemperatureNet` (4 → 64 → 64 → 64 → 1, tanh).
  The PINN is defined by its TRAINING OBJECTIVE (physics + data + IC
  + BC losses), not a new network. The Day 2 baseline (data-only
  MSE) still runs unchanged for comparison.
- Updated the Week 1 `physics_residual` stub in
  `models/temperature_model.py` to delegate to the real
  implementation.

### 2. Collocation points (`physics/collocation.py`)
- Uniform random sampling in the space-time domain, seedable and
  reproducible; separate samplers for the initial slice (t = 0) and
  the six spatial faces; domain validation (positive lengths, valid
  time range, positive diffusivity); kept separate from supervised
  data.

### 3. 3D transient heat equation (`physics/heat_equation.py`)
- f = T_t − α (T_xx + T_yy + T_zz) computed with nested
  `torch.autograd.grad` (create_graph=True), chain rule through the
  output un-scaling, graph preserved for backpropagation.

### 4. Physics-informed loss (`physics/losses.py`)
- Components: data (supervised MSE), physics (mean squared residual,
  non-dimensionalised), initial-condition and boundary-condition
  losses with targets derived from the documented analytical
  solution (no invented values).
- Total = data + 1.0·physics + 2.0·IC + 2.0·BC (configurable).

### 5. PINN training (`training/train_pinn.py`)
- Curriculum: 2000 Adam epochs (physics off) → 4000 Adam epochs (all
  losses, gradient clipping, NaN detection with half-lr retry) →
  1200 L-BFGS iterations.
- Point counts: 4000 supervised, 4000 collocation, 2000 initial,
  2400 boundary.
- History saved (`outputs/pinn_training_history.json`); checkpoint
  with model, config, scalers and domain saved
  (`outputs/pinn_model.pt`).

### 6. Baseline vs PINN comparison (`training/compare_models.py`)
- Same 3000 noise-free hold-out points and same 1000 collocation
  points for both models. Results (SYNTHETIC analytical data, not
  real turbine measurements):

| Metric | Day 2 baseline | Day 3 PINN |
|---|---|---|
| MAE | 0.4835 | 0.6573 |
| RMSE | 0.6485 | 0.9624 |
| R² | 0.9982 | 0.9961 |
| residual mean \|f\| | 4.4213 | 0.0974 |
| residual RMS f | 6.4674 | 0.1556 |

- Honest reading: the baseline is slightly more accurate pointwise
  (no physics term competing with the fit), but its field violates
  the heat equation ~42× more than the PINN's. The PINN trades a
  small amount of pointwise accuracy for a physically consistent
  field. No real turbine data were used.

### 7. DeepXDE consideration
- Not installed in the environment. PyTorch autograd is the primary
  and only implementation; replacing the working architecture was
  unnecessary, so DeepXDE was not adopted (documented only).

### 8. Test suite (`testing/run_week2_tests.py`) — 11/11 passed
- Collocation generation (shape, domain, reproducibility, validation)
- Autograd first derivatives (closed-form check, 0.0 error)
- Autograd second derivatives (closed-form check, 0.0 error)
- Residual of the exact analytical solution ≈ 0 (1.9e-06)
- Residual matches closed form (0.0 error)
- Initial/boundary losses (≈0 for a perfect model, large for a wrong
  model)
- Total loss = weighted sum of components
- PINN forward pass (shape, finiteness)
- Training reduces loss + checkpoint round trip
- Baseline vs PINN evaluation (finite, PINN residual lower)
- Trained PINN residual small but non-zero (0.097)

## Bugs Found and Fixed During Day 3

- A tensor-broadcasting bug ((N,1) vs (N,)) inflated the IC/BC losses
  by a factor of N and blocked convergence; found by diagnostics,
  fixed, and covered by the test suite.
- The same shape bug in the hold-out evaluation code produced
  meaningless R² values; fixed and re-verified.

## Files Created for Day 3

```
backend/physics/__init__.py
backend/physics/heat_equation.py
backend/physics/collocation.py
backend/physics/losses.py
backend/training/train_pinn.py
backend/training/compare_models.py
backend/testing/run_week2_tests.py
```

## Existing Files Modified for Day 3

- `backend/models/temperature_model.py` (physics_residual stub now
  delegates to the real autograd implementation)

## Dependencies Required to Run the Day 3 Code

- `backend/models/temperature_model.py`, `backend/utils/preprocessing.py`
  (Day 2 files the PINN imports)
- `backend/training/train.py` (regenerates the baseline checkpoint and
  scalers that PINN training and the comparison need)
- `backend/requirements.txt` (numpy, torch — no NEW packages were
  introduced on Day 3)
- Frontend: no Day 3 changes; not part of this upload.

## Limitations

- Training data are entirely synthetic (documented analytical
  solution); no real experimental data were used, and no such claim
  is made.
- Dimensionless unit-cube demo domain, not engine-scale conditions.
- The residual (mean |f| ≈ 0.10) is small but non-zero — the PINN is
  an approximation.
- Model checkpoints are regenerated by running the scripts and are not
  stored in the repository.

## Next Steps (Day 4 candidates)

- Map LS94 blade-surface measurements (S, Tw, h) onto blade
  coordinates for real-data validation.
- Scale the PDE domain to physical units (mm, K, engine alpha).
- Adaptive collocation / residual-based weighting.
- Backend API + frontend integration.
