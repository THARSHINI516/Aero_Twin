"""
Individual blade mesh metadata and coordinate frame definitions.

Generated meshes (backend/data/thermal/meshes/):
  stator1.stl  — 79,202 triangles  — Stator 1
  rotor1.stl   — 79,202 triangles  — Rotor 1
  stator2.stl  — 158,404 triangles — Stator 2
  rotor2.stl   — 158,404 triangles — Rotor 2

Generation method: pyiges 0.4.0 + geomdl 5.5.1 NURBS tessellation (delta=0.005)
Source: individual IGES files from EEE_Files/CAD_files/
Label swap: Stage1 stator/rotor filenames are SWAPPED (confirmed Prompt 17).

COORDINATE FRAMES
=================
Stage 1 STL files (stator1.stl, rotor1.stl):
  UNITS: INCHES (original IBM CADAM 1994 export)
  Convert to solver mm: STL_XYZ * 25.4

Stage 2 STL files (stator2.stl, rotor2.stl):
  UNITS: MILLIMETRES (SolidWorks 2016 export, same as SolidWorks STL frame)
  X in SolidWorks mm frame = solver X - 6305.49
  Y in SolidWorks mm frame = solver RT (R*theta, circumferential arc, NO Y_OFF)
  Z in SolidWorks mm frame = solver R (radial)
  NOTE: The Y_OFF=61.9mm applies only when transforming to the ASSEMBLY hpt.STL frame.

MATCHING RESULTS (run_final_matching.py, confirmed 2026-12-05):
  Stator_1: 100% within 5mm, mean=0.46mm, max=1.33mm  → MATCHED
  Rotor_1:  100% within 5mm, mean=0.20mm, max=0.46mm  → MATCHED
  Stator_2: 100% within 5mm, mean=1.15mm, max=3.78mm  → MATCHED
  Rotor_2:  100% within 5mm, mean=0.26mm, max=0.61mm  → MATCHED
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

MESH_DIR = Path(__file__).parent.parent.parent.parent / "data" / "thermal" / "meshes"


@dataclass(frozen=True)
class BladeMeshSpec:
    """Specification for one blade-row mesh."""
    blade_row:          str
    filename:           str
    source_iges:        str
    source_label_note:  str
    coordinate_units:   str           # "INCHES" or "MM"
    scale_to_solver_mm: float         # 25.4 for INCHES, 1.0 for MM
    n_triangles:        int
    n_surfaces:         int
    tessellation_delta: float
    bbox_solver_mm:     Dict[str, tuple]   # X,Y(RT),Z(R) in solver mm
    match_mean_mm:      float
    match_max_mm:       float
    match_pct_within_5mm: float
    identity_verified:  bool


BLADE_SPECS: Dict[str, BladeMeshSpec] = {
    "Stator_1": BladeMeshSpec(
        blade_row="Stator_1",
        filename="stator1.stl",
        source_iges="hpt_stage1_rotor.igs",
        source_label_note="MISLABELLED — file named 'rotor' but contains Stator1 geometry",
        coordinate_units="INCHES",
        scale_to_solver_mm=25.4,
        n_triangles=79_202,
        n_surfaces=1,
        tessellation_delta=0.005,
        bbox_solver_mm={
            "X":  (6305.8, 6340.5),
            "RT": (-61.0,   0.4),
            "R":  (314.2,  368.8),
        },
        match_mean_mm=0.46,
        match_max_mm=1.33,
        match_pct_within_5mm=100.0,
        identity_verified=True,
    ),
    "Rotor_1": BladeMeshSpec(
        blade_row="Rotor_1",
        filename="rotor1.stl",
        source_iges="hpt_stage1_vane.igs",
        source_label_note="MISLABELLED — file named 'vane' but contains Rotor1 geometry",
        coordinate_units="INCHES",
        scale_to_solver_mm=25.4,
        n_triangles=79_202,
        n_surfaces=1,
        tessellation_delta=0.005,
        bbox_solver_mm={
            "X":  (6350.6, 6379.7),
            "RT": (-20.5,  10.4),
            "R":  (322.9,  366.3),
        },
        match_mean_mm=0.20,
        match_max_mm=0.46,
        match_pct_within_5mm=100.0,
        identity_verified=True,
    ),
    "Stator_2": BladeMeshSpec(
        blade_row="Stator_2",
        filename="stator2.stl",
        source_iges="hpt_stage2_vane.IGS",
        source_label_note="Correctly labelled — SolidWorks 2016 export",
        coordinate_units="MM",
        scale_to_solver_mm=1.0,
        n_triangles=158_404,
        n_surfaces=2,
        tessellation_delta=0.005,
        bbox_solver_mm={
            "X":  (6402.1, 6453.7),
            "RT": (-51.0,    6.1),
            "R":  (319.0,  373.6),
        },
        match_mean_mm=1.15,
        match_max_mm=3.78,
        match_pct_within_5mm=100.0,
        identity_verified=True,
    ),
    "Rotor_2": BladeMeshSpec(
        blade_row="Rotor_2",
        filename="rotor2.stl",
        source_iges="hpt_stage2_rotor.IGS",
        source_label_note="Correctly labelled — SolidWorks 2016 export",
        coordinate_units="MM",
        scale_to_solver_mm=1.0,
        n_triangles=158_404,
        n_surfaces=2,
        tessellation_delta=0.005,
        bbox_solver_mm={
            "X":  (6464.1, 6497.4),
            "RT": (-19.2,  12.4),
            "R":  (310.5,  380.5),
        },
        match_mean_mm=0.26,
        match_max_mm=0.61,
        match_pct_within_5mm=100.0,
        identity_verified=True,
    ),
}


def get_mesh_path(blade_row: str) -> Optional[Path]:
    """Return the absolute path to a blade STL mesh, or None if not found."""
    spec = BLADE_SPECS.get(blade_row)
    if spec is None:
        return None
    p = MESH_DIR / spec.filename
    return p if p.exists() else None


def all_meshes_available() -> bool:
    """Return True if all four blade meshes exist on disk."""
    return all(get_mesh_path(row) is not None for row in BLADE_SPECS)


def load_mesh_vertices(blade_row: str) -> Optional[np.ndarray]:
    """
    Load STL vertices and return as (N, 3) array in SOLVER MM.

    Stage1 vertices are in INCHES; this function multiplies by 25.4.
    Stage2 vertices are in SolidWorks mm frame; this function adds the
    X_offset back to return solver-mm coordinates.

    Returns None if the mesh file is missing.
    """
    import struct
    path = get_mesh_path(blade_row)
    if path is None:
        return None
    spec = BLADE_SPECS[blade_row]
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 80)[0]
    verts = []
    for i in range(n):
        base = 84 + i * 50 + 12
        for v in range(3):
            verts.append(struct.unpack_from("<fff", raw, base + v * 12))
    V = np.array(verts, dtype=np.float64) * spec.scale_to_solver_mm

    if spec.coordinate_units == "MM":
        # SolidWorks frame: X = solver_X - 6305.49; restore to solver X
        X_OFF = 6305.49
        V[:, 0] += X_OFF  # restore X to solver mm

    return V
