# AeroTwin – Day 1 Progress Report

**Date:** 2026-12-05
**Branch:** Thilagavathi
**Scope:** Project setup and dataset exploration (documentation only)

## Project Introduction

AeroTwin is a digital-twin project for gas turbine blades. The long-term
goal is a Physics-Informed Neural Network (PINN) system that predicts
the thermal distribution in a 3D turbine blade from spatial and time
inputs, paired with an interactive 3D visualization interface. The
project combines machine learning (PyTorch), heat-transfer physics,
and 3D web visualization (React + Three.js).

## Project Objective

- Predict blade temperature from coordinates (X, Y, Z) and time.
- Ground the predictions in heat-transfer physics (heat equation).
- Visualize the turbine geometry and predicted thermal state in 3D.
- Use real experimental/engineering datasets where they are compatible,
  and clearly-labelled synthetic data where they are not.

## Problem Statement

Turbine blades operate under extreme thermal loads, and blade
temperature cannot be measured directly everywhere in an operating
engine. Engineers need accurate temperature-field predictions at
arbitrary locations and times to assess cooling performance and blade
life. A purely data-driven approach lacks sufficient dense, labelled
measurements; a purely physical simulation is expensive. AeroTwin aims
to combine both: a neural network guided by the heat equation (PINN).

## Day 1 Activities Completed

1. Created the project workspace and folder structure for the five
   downloaded datasets.
2. Inspected all dataset folders and confirmed that no ZIP/RAR/7z
   archives exist (all datasets are already extracted folders of
   files).
3. Read the instruction/read-me documents supplied with each dataset
   (Readme_xT.docx, Readme_PIV.docx, Readme_IR.docx, LS94 README.docx,
   EEE-GE README and grids/BC documents).
4. Verified file counts, formats and sizes across the datasets and
   produced a dataset overview (see DATASET_OVERVIEW.md).
5. Identified which datasets contain coordinates, temperature,
   velocity, geometry, heat-transfer and boundary-condition data.
6. Assessed dataset compatibility and decided that the datasets must
   NOT be merged in the current phase (different facilities,
   coordinate systems and normalizations).
7. Established the planned project architecture
   (see PROJECT_ARCHITECTURE.md).

## Learning Outcomes

- Understood the structure and contents of experimental film-cooling
  datasets (PIV, hot-wire anemometry, infrared thermometry).
- Understood what a turbine-vane cascade test database (LS94) provides:
  surface wall temperature and heat-transfer coefficients.
- Understood the role of CAD geometry and CFD grids/boundary
  conditions (GE EEE files) in simulation-oriented work.
- Learned to judge dataset compatibility before combining data.
- Learned the basics of the 2D/3D heat equation and how temperature
  depends on space and time (foundation for the Week 1 model).

## Next Steps (planned, not yet implemented)

- Set up the Python backend (PyTorch) and the React + Three.js
  frontend.
- Basic neural network taking (X, Y, Z, Time) as input and predicting
  temperature.
- 3D turbine visualization with rotation and zoom.
