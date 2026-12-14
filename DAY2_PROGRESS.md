# AeroTwin – Day 2 Progress Report

**Date:** 2026-12-06
**Branch:** Thilagavathi
**Scope:** Backend and frontend implementation (first working version, local)

## Day 2 Objective

Implement the first working version of both project halves locally:
(1) a PyTorch neural network that predicts temperature from
(X, Y, Z, Time) inputs, and (2) a React + Three.js 3D viewer that
displays turbine geometry with rotation and zoom, keeping the two
strictly separate.

## Activities Completed

### Backend (Python + PyTorch)

1. Created a modular backend structure: `models/`, `training/`,
   `testing/`, `utils/`, `outputs/`, `data/raw/`, `data/processed/`,
   plus `main.py`, `requirements.txt` and a backend README.
2. Studied the fundamentals of the 2D and 3D heat equations
   (∂T/∂t = α∇²T) and how temperature depends on spatial coordinates
   and time (documented in the preprocessing module).
3. Implemented `TemperatureNet`, a basic fully-connected network
   (4 inputs → 64 → 64 → 64 → 1 output, tanh activations). The model
   is identified as a basic MLP, NOT a completed PINN; a
   `physics_residual` stub is included so the physics-informed loss
   can be added in the next phase.
4. Implemented preprocessing: because no available dataset provides a
   dense (X, Y, Z, t) temperature field, training data are SYNTHETIC,
   generated from a documented exact analytical solution of the 3D
   heat equation (separated-solution modes plus a steady gradient,
   with small sensor-like noise). Synthetic data are clearly labelled
   and are not presented as real turbine measurements.
5. Implemented training: 200 epochs, Adam optimizer, MSE loss, 80/20
   train/validation split on 20,000 samples, min-max input/output
   scaling (scalers saved for reuse).
6. Implemented testing/evaluation: MAE, RMSE and R² on a held-out
   set, plus explicit sample (X, Y, Z, Time) inputs with predicted vs.
   analytical temperatures.
7. Saved the trained model (`temperature_model.pt`), scaler
   parameters, and a machine-readable training report.
8. Wrote an LS-94 thermal file parser (real experimental data) and
   verified it parses real blade-surface temperature/heat-transfer
   files correctly, for future real-data use.
9. Set up the Python environment (PyTorch CPU, NumPy) and resolved a
   network SSL/proxy issue during package installation.

### Frontend (React + Three.js)

1. Scaffolded a Vite + React application (`frontend/`) with a clean
   folder structure (components, pages, public assets).
2. Installed and configured React Three Fiber, drei and Three.js.
3. Built a 3D canvas that loads the real GE Energy Efficient Engine
   high-pressure turbine geometry (`hpt.STL`, about 20,000 triangles,
   from the EEE_Files CAD dataset) with metal shading, lighting and a
   grid; a procedural blade is coded as a clearly-labelled fallback.
4. Implemented 3D interactions: rotate (drag), zoom (scroll) and pan
   via OrbitControls.
5. Built a dashboard interface: project title, model viewer, X/Y/Z/Time
   sample input sliders and an information panel. The predicted-
   temperature readout honestly reports that the backend is not
   connected (integration is out of scope this week).
6. Verified the production build compiles and the dev server serves
   the page and the STL model.

## Concepts Learned

- The 2D/3D heat equation and the physical meaning of thermal
  diffusivity and the spatial curvature terms.
- How temperature fields evolve: initial spatial patterns decay
  exponentially in time toward the steady distribution.
- PyTorch workflow: Module, DataLoader, Adam, MSE, checkpointing.
- Why tanh (smooth, differentiable) activations are chosen when
  physics residuals via autograd are planned.
- Data provenance discipline: synthetic labels must never be confused
  with experimental measurements.
- Three.js basics: scene, camera, lighting, mesh materials, STL
  loading, OrbitControls interaction.
- Vite project structure and React component organization.

## Work Performed (summary)

- ~9 backend Python modules/files and ~9 frontend source files,
  all modular, commented and tested independently.
- Model trained end-to-end on CPU and evaluated.
- Frontend built, served and checked (HTTP 200 for page and model
  asset; clean production build).

## Outcomes

- The network predicts temperature from (X, Y, Z, Time) with
  held-out validation R² = 0.9982 and RMSE = 0.66 temperature units
  on the SYNTHETIC heat-equation dataset (not real turbine data).
- Example sample: input (0.5, 0.5, 0.5, 0.0) → predicted 374.9 vs
  analytical 375.0 (synthetic demo units).
- The 3D turbine viewer displays the real HPT CAD geometry with
  working rotate/zoom/pan.
- Backend and frontend are fully separate and each runs on its own.

## Next Steps

- Add the physics-informed (heat-equation residual) loss to turn the
  network into a true PINN.
- Map LS-94 blade-surface measurements onto blade coordinates for
  real-data validation.
- Connect the frontend to a backend prediction API and overlay
  predicted temperature on the blade surface.
- Note: implementation source code is intentionally kept local at this
  stage and is not part of this Day 2 documentation push.
