# AeroTwin – Week 2 Progress Report

**Date:** 2026-12-08
**Location:** local project only (not pushed to GitHub)
**Scope:** Physics-Informed Neural Network implementation and evaluation

## Week 2 Objective

Upgrade the Week 1 basic neural network into a true Physics-Informed
Neural Network (PINN) that enforces the 3D transient heat equation via
PyTorch autograd, while keeping the Week 1 baseline available for
honest comparison, and verify every component with independent tests.

## Tasks Completed

1. ✅ PINN architecture (reusing TemperatureNet; training now uses
   physics + data + IC + BC losses).
2. ✅ Collocation point generation (reproducible, validated).
3. ✅ 3D transient heat equation with autograd derivatives.
4. ✅ Physics-informed composite loss.
5. ✅ PINN training (curriculum pretrain → physics phase → L-BFGS
   refinement), history and checkpoints saved.
6. ✅ Baseline-vs-PINN comparison on identical held-out points.
7. ✅ DeepXDE consideration (not installed; PyTorch autograd is the
   primary and only implementation - see below).
8. ✅ Independent test suite (11 tests, all passing).
9. ✅ Modular code organization (new `physics/` package).
10. ✅ This report.

## PINN Architecture

- Network: the SAME `TemperatureNet` (4 → 64 → 64 → 64 → 1, tanh) as
  Week 1. The difference is the TRAINING OBJECTIVE, not the network.
- Input: physical coordinates (x, y, z, t) in the domain
  [0,1]³ × [0,1] (dimensionless demo units).
- Output: normalised temperature, converted to physical units by the
  Week 1 output scaler (out_min ≈ 277.0, out_span ≈ 103.2).
- The baseline (data-only MSE) remains fully working and is used for
  comparison; it is clearly distinguished from the PINN, which
  additionally enforces the PDE.

## Mathematical Heat Equation

    T_t = alpha * (T_xx + T_yy + T_zz),   alpha = 0.05 (demo value)

PDE residual:

    f = T_t - alpha * (T_xx + T_yy + T_zz)

A perfect model has f = 0 everywhere. The analytical training
solution (documented in `utils/preprocessing.py`) satisfies this
equation exactly, which the test suite verifies numerically
(mean |f| = 1.9e-06 for the exact solution).

## Collocation Point Generation

- `physics/collocation.py`: uniform random sampling in the full
  space-time domain, seedable and reproducible, with domain-limit
  validation (positive lengths, t_max ≥ t_min, alpha > 0).
- Separate samplers for the initial slice (t = 0) and the six spatial
  faces (boundary), plus a domain-membership checker.
- Collocation points are generated independently of the supervised
  dataset (never mixed).

## Autograd Derivative Implementation

- `physics/heat_equation.py` computes T_t, T_xx, T_yy, T_zz from the
  network output using nested `torch.autograd.grad` calls with
  `create_graph=True`, preserving the graph for backpropagation.
- The chain rule through the output un-scaling (× out_span + out_min)
  is handled inside the derivative computation.
- Verified against closed-form derivatives of
  T = x² + 2y³ + 3 sin z + 4 e^t (max error 0.0 in the tests).

## Physics-Informed Loss

    Total = DataLoss
          + lambda_physics * PhysicsLoss
          + lambda_initial  * InitialLoss
          + lambda_boundary * BoundaryLoss

- Data loss: MSE on supervised (synthetic, noisy) samples.
- Physics loss: mean squared residual f² at collocation points,
  non-dimensionalised by a characteristic scale α·ΔT/L² = 5.
- Initial/boundary losses: MSE against the ANALYTICAL solution's
  values at t = 0 and on the domain faces (targets derived from the
  same documented solution, not invented).
- Weights used: λ_physics = 1.0, λ_initial = 2.0, λ_boundary = 2.0.

A shape-broadcasting bug in the IC/BC losses ((N,1) vs (N,) tensors
inflating the loss to N× its value) was found by the diagnostics,
fixed, and regression-tested.

## Training Procedure

`training/train_pinn.py`, configuration saved in the checkpoint:

1. **Curriculum pretrain** (2000 Adam epochs, physics OFF): fit data
   + IC + BC first, so physics training starts from a physically
   meaningful field.
2. **PINN phase** (4000 Adam epochs, all losses, gradient-norm
   clipping at 5.0, NaN detection with an automatic half-lr retry).
3. **L-BFGS refinement** (1200 iterations, strong-Wolfe line search)
   - sharpens the fit dramatically (total loss 0.018 → 0.002).
4. Training history (per-epoch component losses) saved to
   `outputs/pinn_training_history.json`; checkpoint with model,
   config, scalers and domain to `outputs/pinn_model.pt`.

Point counts: 4000 supervised, 4000 collocation, 2000 initial,
2400 boundary (400/face).

## Test Results (all 11 tests passing)

| # | Test | Result |
|---|---|---|
| 1 | Collocation generation (shape, domain, reproducibility, validation) | PASS |
| 2 | Autograd first derivatives (closed-form check) | PASS |
| 3 | Autograd second derivatives (closed-form check) | PASS |
| 4 | Residual of exact analytical solution ≈ 0 (1.9e-06) | PASS |
| 5 | Residual matches closed form (max err 0.0) | PASS |
| 6 | Initial/boundary losses (0 for perfect model, large for wrong model) | PASS |
| 7 | Total loss = weighted sum of components | PASS |
| 8 | PINN forward pass (shape, finite) | PASS |
| 9 | Training reduces loss + checkpoint round trip | PASS |
| 10 | Baseline vs PINN evaluation (finite, PINN residual lower) | PASS |
| 11 | Trained PINN residual small but non-zero (0.097) | PASS |

## Baseline vs PINN Comparison

Identical held-out synthetic points (3000, noise-free), identical
collocation points (1000) for the residual. ALL METRICS ARE FROM
SYNTHETIC ANALYTICAL DATA - NOT real turbine measurements.

| Metric | Baseline (Week 1 MLP) | PINN (Week 2) |
|---|---|---|
| MAE | 0.4835 | 0.6573 |
| RMSE | 0.6485 | 0.9624 |
| R² | 0.9982 | 0.9961 |
| residual mean \|f\| | 4.4213 | **0.0974** |
| residual RMS f | 6.4674 | **0.1556** |

### Honest interpretation

- The baseline's pointwise accuracy is slightly better (RMSE 0.65 vs
  0.96). This is expected: it has no physics term competing with the
  data fit.
- The baseline's temperature field does NOT satisfy the heat
  equation: its residual RMS is 6.47, i.e. about 42× the PINN's 0.156.
- The PINN trades a small amount of pointwise accuracy for a
  physically consistent field. On synthetic data (where labels are
  already PDE-consistent) the trade looks mild; the real benefit of
  physics consistency appears when data are sparse or noisy, and when
  predicting in regions without labels.
- No claim is made that either model is validated against real
  turbine measurements. Real LS94/IR data still lack a common dense
  (X, Y, Z, t) temperature field.

## DeepXDE Consideration

DeepXDE is **not installed** in the current environment. The primary
implementation uses PyTorch autograd throughout, which fully satisfies
the Week 2 requirements and keeps the existing working architecture.
DeepXDE (a TensorFlow/PyTorch/PaddlePaddle PINN library) could be
evaluated later as an alternative training framework, but replacing
the working autograd implementation was unnecessary and was not done.

## Code Organization

```
backend/
├── data/ (raw copies, processed histories)
├── models/temperature_model.py      TemperatureNet (shared by both models)
├── physics/
│   ├── heat_equation.py             autograd derivatives + residual
│   ├── collocation.py               point samplers + validation
│   └── losses.py                    data/physics/IC/BC/total losses
├── training/
│   ├── train.py                     Week 1 baseline (unchanged, working)
│   ├── train_pinn.py                Week 2 PINN training
│   └── compare_models.py            baseline vs PINN evaluation
├── testing/
│   ├── test_model.py                Week 1 baseline test (unchanged)
│   └── run_week2_tests.py           Week 2 test suite (11 tests)
├── utils/preprocessing.py           synthetic data, scalers, LS94 parser
└── outputs/ (temperature_model.pt, pinn_model.pt, histories, reports)
```

The frontend was not touched and remains fully separate; no
backend-frontend integration was performed in Week 2.

## Limitations

- Training data are entirely synthetic (documented analytical
  solution); no real experimental data were used.
- The domain is a dimensionless unit cube with a demo diffusivity -
  not engine-scale geometry or conditions.
- The physics residual (mean |f| ≈ 0.10) is small but non-zero; the
  PINN is an approximation, not the exact solution.
- Corner-region accuracy (already noted in Week 1) persists in both
  models.
- Single-network, single-GPU-free CPU training; no hyperparameter
  search was performed.

## Remaining Tasks for Week 3

- Map LS94 blade-surface measurements (S, Tw, h) onto blade
  coordinates for real-data validation.
- Investigate the IR flat-plate data as a second real-data source.
- Scale the PDE domain to physical units (mm/K, engine alpha).
- Explore adaptive collocation sampling and residual-based weighting.
- Backend REST API + frontend integration (if required by then).
- Optionally evaluate DeepXDE as an alternative framework.
