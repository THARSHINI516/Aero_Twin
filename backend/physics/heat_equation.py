"""
AeroTwin - 3D transient heat equation via PyTorch Autograd (Week 2)
===================================================================

Implements the PDE

    T_t = alpha * (T_xx + T_yy + T_zz)          (3D transient heat equation)

with the residual

    f = T_t - alpha * (T_xx + T_yy + T_zz)

The derivatives are computed with torch.autograd.grad on the model
output with respect to the PHYSICAL input coordinates, so the
computation graph is preserved and the whole thing is differentiable
for training.

Conventions
-----------
- The model (TemperatureNet) outputs NORMALISED temperature
  T_norm in [0, 1]. Inside this module the output is converted back to
  physical (K-like) units via `t_scale = out_span` and `t_shift =
  out_min` (from the Week 1 output scaler) before differentiating.
- Inputs `coords` are PHYSICAL coordinates in the domain
  [0, Lx] x [0, Ly] x [0, Lz] x [0, t_max] and must carry
  requires_grad=True.
"""

import torch

# Characteristic scale used to non-dimensionalise the residual so that
# the physics loss is O(1) alongside the normalised data loss.
# R ~ alpha * dT / L^2 with dT = 100 (K-like) and L = 1.
RESIDUAL_SCALE = 100.0 * 0.05  # alpha * dT / L^2, see preprocessing DOMAIN


def _grad(y: torch.Tensor, x: torch.Tensor, retain: bool = True) -> torch.Tensor:
    """dy/dx via autograd, preserving the graph for higher derivatives."""
    return torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=retain,      # keep graph -> second derivatives possible
        retain_graph=retain,
    )[0]


def temperature_derivatives(model, coords: torch.Tensor,
                            out_min: float, out_span: float):
    """
    Compute physical T, and its derivatives T_t, T_xx, T_yy, T_zz.

    Parameters
    ----------
    model      : network mapping physical coords -> normalised temperature
    coords     : (N, 4) tensor [x, y, z, t], requires_grad=True
    out_min    : output scaler minimum (physical T at T_norm = 0)
    out_span   : output scaler span (physical T range)

    Returns dict with 'T', 'T_t', 'T_xx', 'T_yy', 'T_zz' (physical units).
    """
    if not coords.requires_grad:
        raise ValueError("coords must have requires_grad=True for autograd.")
    t_norm = model(coords)
    # Physical temperature: chain rule contributes the constant out_span.
    t_phys = t_norm * out_span + out_min

    grad_t = _grad(t_phys, coords)          # (N, 4): dT/dx, dT/dy, dT/dz, dT/dt
    t_t = grad_t[:, 3]

    # Second derivatives: differentiate each first derivative again
    # with respect to its own coordinate.
    d_dx = _grad(grad_t[:, 0], coords)
    d_dy = _grad(grad_t[:, 1], coords)
    d_dz = _grad(grad_t[:, 2], coords)
    return {
        "T": t_phys,
        "T_t": t_t,
        "T_xx": d_dx[:, 0],
        "T_yy": d_dy[:, 1],
        "T_zz": d_dz[:, 2],
    }


def heat_equation_residual(model, coords: torch.Tensor, alpha: float,
                           out_min: float, out_span: float,
                           normalise: bool = True) -> torch.Tensor:
    """
    PDE residual f = T_t - alpha * (T_xx + T_yy + T_zz) at `coords`.

    If `normalise` is True the residual is divided by RESIDUAL_SCALE so
    the physics loss is comparable to the normalised data loss.
    Returns f as (N,) tensor, graph preserved (training can backprop).
    """
    d = temperature_derivatives(model, coords, out_min, out_span)
    f = d["T_t"] - alpha * (d["T_xx"] + d["T_yy"] + d["T_zz"])
    if normalise:
        f = f / RESIDUAL_SCALE
    return f


def heat_residual_analytical_check(x, y, z, t, alpha: float,
                                   analytical_fn) -> float:
    """
    Utility used by the tests: evaluate the residual of a KNOWN
    analytical temperature function `analytical_fn(x, y, z, t)`
    (torch-friendly). For an exact solution of the heat equation the
    residual is ~0. Returns the mean absolute residual (torch tensor
    reduced to float) computed with autograd.
    """
    coords = torch.stack([x, y, z, t], dim=1).requires_grad_(True)

    def wrapped(c):
        return analytical_fn(c[:, 0], c[:, 1], c[:, 2], c[:, 3])

    t_phys = wrapped(coords)
    g = _grad(t_phys, coords)
    t_t = g[:, 3]
    xx = _grad(g[:, 0], coords)[:, 0]
    yy = _grad(g[:, 1], coords)[:, 1]
    zz = _grad(g[:, 2], coords)[:, 2]
    f = t_t - alpha * (xx + yy + zz)
    return float(f.detach().abs().mean())
