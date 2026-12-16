"""
AeroTwin - collocation point generation (Week 2)
================================================

Collocation points are the locations where the PDE residual is
enforced. They are deliberately generated independently of the
supervised training data (utils/preprocessing.generate_dataset) so
that data points and physics points never silently mix.

All samplers are reproducible via a configurable seed and validate
their inputs (positive counts, valid domain bounds).
"""

import numpy as np
import torch

from utils.preprocessing import DOMAIN


def validate_domain(domain: dict) -> None:
    """Sanity-check the domain dictionary (limits, positivity)."""
    required = ["Lx", "Ly", "Lz", "t_min", "t_max", "alpha"]
    for key in required:
        if key not in domain:
            raise ValueError(f"Domain is missing key '{key}'.")
    for key in ["Lx", "Ly", "Lz"]:
        if domain[key] <= 0:
            raise ValueError(f"Domain length {key} must be positive.")
    if domain["t_max"] < domain["t_min"]:
        raise ValueError("t_max must be >= t_min.")
    if domain["alpha"] <= 0:
        raise ValueError("Thermal diffusivity alpha must be positive.")


def sample_collocation(n_points: int, domain: dict | None = None,
                        seed: int = 123, as_tensor: bool = True):
    """
    Uniform random collocation points in the full space-time domain
    [0, Lx] x [0, Ly] x [0, Lz] x [t_min, t_max].

    Returns (N, 4) array/tensor [x, y, z, t]. If as_tensor, the tensor
    carries requires_grad=True (needed for autograd residuals).
    """
    domain = domain or DOMAIN
    validate_domain(domain)
    if n_points <= 0:
        raise ValueError("n_points must be positive.")

    rng = np.random.default_rng(seed)
    pts = rng.uniform(size=(n_points, 4)) * np.array(
        [domain["Lx"], domain["Ly"], domain["Lz"],
         domain["t_max"] - domain["t_min"]])
    pts[:, 3] += domain["t_min"]
    pts[:, :3] = np.clip(pts[:, :3], 0.0,
                         np.array([domain["Lx"], domain["Ly"], domain["Lz"]]))

    if as_tensor:
        return torch.tensor(pts, dtype=torch.float32, requires_grad=True)
    return pts


def sample_initial(n_points: int, domain: dict | None = None,
                   seed: int = 124, as_tensor: bool = True):
    """Points on the initial-time slice (t = t_min) inside the domain."""
    pts = sample_collocation(n_points, domain, seed, as_tensor=False)
    pts[:, 3] = domain["t_min"] if domain else DOMAIN["t_min"]
    if as_tensor:
        return torch.tensor(pts, dtype=torch.float32, requires_grad=True)
    return pts


def sample_boundary(n_points: int, domain: dict | None = None,
                    seed: int = 125, as_tensor: bool = True):
    """
    Points on the six spatial faces of the domain (x=0, x=Lx, y=0,
    y=Ly, z=0, z=Lz), with t drawn in [t_min, t_max]. Points are split
    evenly across the six faces.
    """
    domain = domain or DOMAIN
    validate_domain(domain)
    if n_points <= 0:
        raise ValueError("n_points must be positive.")

    rng = np.random.default_rng(seed)
    limits = np.array([domain["Lx"], domain["Ly"], domain["Lz"]])
    per_face = max(1, n_points // 6)
    rows = []
    faces = [(0, 0.0), (0, None), (1, 0.0), (1, None), (2, 0.0), (2, None)]
    for axis, value in faces:
        n = per_face
        p = rng.uniform(size=(n, 4)) * np.array(
            [domain["Lx"], domain["Ly"], domain["Lz"],
             domain["t_max"] - domain["t_min"]])
        p[:, 3] += domain["t_min"]
        p[:, axis] = limits[axis] if value is None else value
        rows.append(p)
    pts = np.vstack(rows)
    if as_tensor:
        return torch.tensor(pts, dtype=torch.float32, requires_grad=True)
    return pts


def check_points_in_domain(points, domain: dict | None = None,
                           tol: float = 1e-4) -> bool:
    """Validation helper: every point inside the closed domain."""
    domain = domain or DOMAIN
    if isinstance(points, torch.Tensor):
        points = points.detach().numpy()
    lims = np.array([[0.0, domain["Lx"]], [0.0, domain["Ly"]],
                     [0.0, domain["Lz"]],
                     [domain["t_min"], domain["t_max"]]])
    return bool(np.all(points >= lims[:, 0] - tol)
                and np.all(points <= lims[:, 1] + tol))
