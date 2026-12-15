"""
AeroTwin - physics-informed loss components (Week 2)
====================================================

Total loss = DataLoss
           + lambda_physics * PhysicsLoss
           + lambda_initial  * InitialLoss
           + lambda_boundary * BoundaryLoss

The initial and boundary TARGETS are not invented: they are the
values of the documented analytical heat-equation solution
(utils/preprocessing.synthetic_temperature) at t = t_min and on the
domain faces, respectively, so the PINN is trained on physically
consistent conditions by construction.

The model output is NORMALISED temperature; the analytical targets
are converted to normalised units with the Week 1 output scaler
(out_min / out_span) so every loss term is dimensionless and O(1)
where possible. The PDE residual itself is computed in physical
units (see physics/heat_equation.py) and non-dimensionalised by
RESIDUAL_SCALE.
"""

import torch

from utils.preprocessing import DOMAIN
from physics.heat_equation import heat_equation_residual


def analytical_temperature_torch(x, y, z, t):
    """
    Torch implementation of the documented analytical solution
    (must stay numerically identical to utils.preprocessing.
    synthetic_temperature). Tested for consistency in the test suite.
    """
    import math
    p = DOMAIN
    k1 = p["alpha"] * math.pi ** 2 * (1 / p["Lx"] ** 2
                                      + 1 / p["Ly"] ** 2
                                      + 1 / p["Lz"] ** 2)
    k2 = p["alpha"] * math.pi ** 2 * (4 / p["Lx"] ** 2 + 1 / p["Ly"] ** 2)
    mode1 = (p["A1"] * torch.sin(math.pi * x / p["Lx"])
             * torch.sin(math.pi * y / p["Ly"])
             * torch.sin(math.pi * z / p["Lz"])
             * torch.exp(-k1 * t))
    mode2 = (p["A2"] * torch.sin(2 * math.pi * x / p["Lx"])
             * torch.sin(math.pi * y / p["Ly"])
             * torch.exp(-k2 * t))
    return (p["T_base"] + p["gx"] * x + p["gy"] * y + p["gz"] * z
            + mode1 + mode2)


def data_loss(model, coords: torch.Tensor, targets_norm: torch.Tensor):
    """Supervised MSE on normalised temperature (coords = physical)."""
    pred = model(coords).squeeze(-1)            # (N,)
    targets = targets_norm.reshape(-1)          # (N,)
    return torch.mean((pred - targets) ** 2)


def physics_loss(model, coords_collocation: torch.Tensor, alpha: float,
                 out_min: float, out_span: float):
    """Mean squared (normalised) PDE residual at collocation points."""
    f = heat_equation_residual(model, coords_collocation, alpha,
                               out_min, out_span, normalise=True)
    return torch.mean(f ** 2)


def initial_condition_loss(model, initial_coords: torch.Tensor,
                           out_min: float, out_span: float):
    """
    MSE between model prediction and the analytical solution on the
    initial slice t = t_min (targets derived, not invented).
    """
    x, y, z, t = (initial_coords[:, 0], initial_coords[:, 1],
                  initial_coords[:, 2], initial_coords[:, 3])
    target = analytical_temperature_torch(x, y, z, t)
    target_norm = (target - out_min) / out_span
    pred = model(initial_coords).squeeze(-1)   # (N,) to match target
    return torch.mean((pred - target_norm) ** 2)


def boundary_condition_loss(model, boundary_coords: torch.Tensor,
                            out_min: float, out_span: float):
    """
    MSE between model prediction and the analytical solution on the
    six spatial faces (Dirichlet values from the same solution).
    """
    x, y, z, t = (boundary_coords[:, 0], boundary_coords[:, 1],
                  boundary_coords[:, 2], boundary_coords[:, 3])
    target = analytical_temperature_torch(x, y, z, t)
    target_norm = (target - out_min) / out_span
    pred = model(boundary_coords).squeeze(-1)   # (N,) to match target
    return torch.mean((pred - target_norm) ** 2)


def total_loss(model, data_coords, data_targets, collocation_coords,
               initial_coords, boundary_coords, out_min, out_span,
               alpha: float, lambda_physics: float = 1.0,
               lambda_initial: float = 1.0, lambda_boundary: float = 1.0):
    """
    Weighted sum of all loss components. Returns (total, components dict)
    so training can track every term separately.
    """
    l_data = data_loss(model, data_coords, data_targets)
    l_phys = physics_loss(model, collocation_coords, alpha,
                          out_min, out_span)
    l_ic = initial_condition_loss(model, initial_coords, out_min, out_span)
    l_bc = boundary_condition_loss(model, boundary_coords, out_min, out_span)
    total = (l_data
             + lambda_physics * l_phys
             + lambda_initial * l_ic
             + lambda_boundary * l_bc)
    components = {"data": float(l_data.item()),
                  "physics": float(l_phys.item()),
                  "initial": float(l_ic.item()),
                  "boundary": float(l_bc.item()),
                  "total": float(total.item())}
    return total, components
