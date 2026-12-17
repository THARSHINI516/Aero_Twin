"""
AeroTwin - Week 2 test suite
=============================

Independent tests for every Week 2 component:

  1.  Collocation point generation (shape, domain, reproducibility,
      validation).
  2.  Autograd first derivatives (analytical function with known
      derivatives).
  3.  Autograd second derivatives (same).
  4.  Heat-equation residual: (a) exact solution -> ~0 residual,
      (b) known function -> matches closed-form residual.
  5.  Initial-condition and boundary-condition losses (~0 for a
      perfect model, > 0 for a wrong model).
  6.  Total loss = weighted sum of components.
  7.  PINN forward pass (shape, range, finiteness).
  8.  Training + checkpoint save/load round trip.
  9.  Baseline vs PINN evaluation (both checkpoints loadable, metrics
      finite).

Run from the backend folder:
    python testing/run_week2_tests.py
"""

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from models.temperature_model import TemperatureNet  # noqa: E402
from utils.preprocessing import DOMAIN, MinMaxScaler  # noqa: E402
from physics.collocation import (sample_collocation,  # noqa: E402
                                 sample_initial, sample_boundary,
                                 check_points_in_domain)
from physics.heat_equation import (heat_equation_residual,  # noqa: E402
                                   temperature_derivatives,
                                   heat_residual_analytical_check)
from physics.losses import (analytical_temperature_torch,  # noqa: E402
                            data_loss, initial_condition_loss,
                            boundary_condition_loss, physics_loss,
                            total_loss)
from training.compare_models import (load_baseline, load_pinn,  # noqa: E402
                                      make_baseline_callable, evaluate)

ALPHA = DOMAIN["alpha"]
RESULTS = []


def report(name, passed, detail=""):
    RESULTS.append((name, passed, detail))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}"
          + (f" - {detail}" if detail else ""))


# ---------------------------------------------------------------- models
class AnalyticalModel(nn.Module):
    """T(x,y,z,t) = x^2 + 2*y^3 + 3*sin(z) + 4*exp(t) (physical units
    output; used with out_min=0, out_span=1 so no un-scaling happens)."""

    def forward(self, coords):
        x, y, z, t = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
        return (x ** 2 + 2 * y ** 3 + 3 * torch.sin(z)
                + 4 * torch.exp(t)).unsqueeze(-1)


class PerfectModel(nn.Module):
    """Returns the EXACT normalised analytical temperature (so every
    loss component and the PDE residual should be ~0)."""

    def __init__(self, out_min, out_span):
        super().__init__()
        self.out_min, self.out_span = out_min, out_span

    def forward(self, coords):
        x, y, z, t = coords.unbind(dim=1)
        t_phys = analytical_temperature_torch(x, y, z, t)
        return ((t_phys - self.out_min) / self.out_span).unsqueeze(-1)


def torch_analytical_exact(x, y, z, t):
    """Analytical solution (torch) used for residual checks."""
    return analytical_temperature_torch(x, y, z, t)


# ------------------------------------------------------------------ tests
def test_collocation():
    pts = sample_collocation(500, DOMAIN, seed=10)
    ok_shape = pts.shape == (500, 4)
    ok_domain = check_points_in_domain(pts, DOMAIN)
    pts2 = sample_collocation(500, DOMAIN, seed=10)
    ok_repro = torch.allclose(pts, pts2)
    ok_grad = pts.requires_grad
    # initial slice: all t = t_min
    ic = sample_initial(100, DOMAIN, seed=11)
    ok_ic = bool((ic[:, 3] == DOMAIN["t_min"]).all())
    # boundary: at least one coordinate on a face
    bc = sample_boundary(600, DOMAIN, seed=12)
    on_face = ((bc[:, 0] == 0) | (bc[:, 0] == DOMAIN["Lx"])
               | (bc[:, 1] == 0) | (bc[:, 1] == DOMAIN["Ly"])
               | (bc[:, 2] == 0) | (bc[:, 2] == DOMAIN["Lz"]))
    ok_bc = bool(on_face.all())
    # validation errors
    try:
        sample_collocation(0, DOMAIN)
        raised = False
    except ValueError:
        raised = True
    bad_domain = dict(DOMAIN)
    bad_domain["Lx"] = -1.0
    try:
        sample_collocation(10, bad_domain)
        raised2 = False
    except ValueError:
        raised2 = True
    passed = all([ok_shape, ok_domain, ok_repro, ok_grad, ok_ic,
                  ok_bc, raised, raised2])
    report("collocation generation", passed,
           f"shape={ok_shape}, domain={ok_domain}, reproducible={ok_repro}, "
           f"grad={ok_grad}, IC slice={ok_ic}, faces={ok_bc}, "
           f"validations raise={raised and raised2}")


def test_first_derivatives():
    # T = x^2 + 2y^3 + 3 sin z + 4 e^t
    # dT/dx = 2x, dT/dy = 6y^2, dT/dz = 3 cos z, dT/dt = 4 e^t
    coords = torch.rand(200, 4, requires_grad=True)
    model = AnalyticalModel()
    d = temperature_derivatives(model, coords, out_min=0.0, out_span=1.0)
    x, y, z, t = coords.unbind(dim=1)
    err_t = (d["T_t"] - 4 * torch.exp(t)).abs().max().item()
    # first derivatives are inside temperature_derivatives' internals;
    # verify via the gradient vector returned by a manual call:
    t_phys = model(coords)
    g = torch.autograd.grad(t_phys.sum(), coords, create_graph=True)[0]
    err_x = (g[:, 0] - 2 * x).abs().max().item()
    err_y = (g[:, 1] - 6 * y ** 2).abs().max().item()
    err_z = (g[:, 2] - 3 * torch.cos(z)).abs().max().item()
    err_tt = (g[:, 3] - 4 * torch.exp(t)).abs().max().item()
    tol = 1e-4
    passed = max(err_x, err_y, err_z, err_tt) < tol
    report("autograd first derivatives", passed,
           f"max errors x={err_x:.2e} y={err_y:.2e} z={err_z:.2e} "
           f"t={err_tt:.2e} (tol {tol})")


def test_second_derivatives():
    # T_xx = 2, T_yy = 12y, T_zz = -3 sin z
    coords = torch.rand(200, 4, requires_grad=True)
    model = AnalyticalModel()
    d = temperature_derivatives(model, coords, out_min=0.0, out_span=1.0)
    y, z = coords[:, 1], coords[:, 2]
    err_xx = (d["T_xx"] - 2.0).abs().max().item()
    err_yy = (d["T_yy"] - 12 * y).abs().max().item()
    err_zz = (d["T_zz"] + 3 * torch.sin(z)).abs().max().item()
    tol = 1e-3
    passed = max(err_xx, err_yy, err_zz) < tol
    report("autograd second derivatives", passed,
           f"max errors xx={err_xx:.2e} yy={err_yy:.2e} zz={err_zz:.2e} "
           f"(tol {tol})")


def test_residual_exact_solution():
    # The analytical solution satisfies the heat equation exactly:
    # residual must be ~0.
    err = heat_residual_analytical_check(
        torch.rand(300), torch.rand(300), torch.rand(300),
        torch.rand(300), ALPHA, torch_analytical_exact)
    passed = err < 1e-3
    report("residual of exact solution ~ 0", passed,
           f"mean |f| = {err:.2e} (tol 1e-3)")


def test_residual_known_function():
    # Closed-form residual for T = x^2 + 2y^3 + 3 sin z + 4 e^t:
    # f = 4 e^t - alpha * (2 + 12 y - 3 sin z)
    coords = torch.rand(200, 4, requires_grad=True)
    model = AnalyticalModel()
    f = heat_equation_residual(model, coords, ALPHA,
                               out_min=0.0, out_span=1.0,
                               normalise=False)
    x, y, z, t = coords.unbind(dim=1)
    expected = (4 * torch.exp(t)
                - ALPHA * (2.0 + 12 * y - 3 * torch.sin(z)))
    err = (f - expected).abs().max().item()
    passed = err < 1e-3
    report("residual matches closed form", passed,
           f"max err = {err:.2e} (tol 1e-3)")


def test_ic_bc_losses():
    npz = np.load(BACKEND_DIR / "outputs" / "scalers.npz")
    out_min, out_span = float(npz["out_min"][0]), float(npz["out_span"][0])
    perfect = PerfectModel(out_min, out_span)
    ic = sample_initial(400, DOMAIN, seed=21)
    bc = sample_boundary(480, DOMAIN, seed=22)
    li = initial_condition_loss(perfect, ic, out_min, out_span).item()
    lb = boundary_condition_loss(perfect, bc, out_min, out_span).item()

    # A deliberately wrong model must show a LARGE loss.
    class WrongModel(nn.Module):
        def forward(self, c):
            return torch.zeros(c.shape[0], 1)

    wrong = WrongModel()
    li_w = initial_condition_loss(wrong, ic, out_min, out_span).item()
    lb_w = boundary_condition_loss(wrong, bc, out_min, out_span).item()

    passed = li < 1e-8 and lb < 1e-8 and li_w > 0.1 and lb_w > 0.1
    report("initial/boundary condition losses", passed,
           f"perfect: ic={li:.2e} bc={lb:.2e}; wrong: "
           f"ic={li_w:.3f} bc={lb_w:.3f}")


def test_total_loss():
    npz = np.load(BACKEND_DIR / "outputs" / "scalers.npz")
    out_min, out_span = float(npz["out_min"][0]), float(npz["out_span"][0])
    model = TemperatureNet()
    torch.manual_seed(3)
    data_c = torch.rand(50, 4)
    data_t = torch.rand(50, 1)
    colloc = sample_collocation(100, DOMAIN, seed=31)
    ic = sample_initial(30, DOMAIN, seed=32)
    bc = sample_boundary(36, DOMAIN, seed=33)
    lp, li_, lb_ = 2.5, 1.5, 0.5
    total, comps = total_loss(model, data_c, data_t, colloc, ic, bc,
                              out_min, out_span, ALPHA,
                              lambda_physics=lp, lambda_initial=li_,
                              lambda_boundary=lb_)
    expected = (comps["data"] + lp * comps["physics"]
                + li_ * comps["initial"] + lb_ * comps["boundary"])
    err = abs(total.item() - expected)
    passed = err < 1e-6 and all(np.isfinite(v) for v in comps.values())
    report("total loss = weighted sum", passed,
           f"|total - sum| = {err:.2e}, components finite")


def test_pinn_forward():
    model = TemperatureNet()
    coords = torch.rand(10, 4)
    with torch.no_grad():
        out = model(coords)
    ok_shape = out.shape == (10, 1)
    ok_finite = bool(torch.isfinite(out).all())
    report("PINN forward pass", ok_shape and ok_finite,
           f"shape={tuple(out.shape)}, finite={ok_finite}")


def test_training_and_checkpoint():
    # Tiny PINN training run + checkpoint round trip.
    npz = np.load(BACKEND_DIR / "outputs" / "scalers.npz")
    out_min, out_span = float(npz["out_min"][0]), float(npz["out_span"][0])
    torch.manual_seed(5)
    model = TemperatureNet()
    data_c = torch.rand(100, 4)
    data_t = torch.rand(100, 1)
    colloc = sample_collocation(200, DOMAIN, seed=41)
    ic = sample_initial(50, DOMAIN, seed=42)
    bc = sample_boundary(60, DOMAIN, seed=43)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first_loss = None
    last_loss = None
    for epoch in range(60):
        opt.zero_grad()
        loss, comps = total_loss(model, data_c, data_t, colloc, ic, bc,
                                  out_min, out_span, ALPHA)
        loss.backward()
        opt.step()
        if epoch == 0:
            first_loss = comps["total"]
        last_loss = comps["total"]
    # Save / load round trip.
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ckpt.pt"
        torch.save({"state_dict": model.state_dict(),
                    "config": {"epochs": 60}}, path)
        restored = TemperatureNet()
        restored.load_state_dict(
            torch.load(path, map_location="cpu")["state_dict"])
        coords = torch.rand(20, 4)
        with torch.no_grad():
            same = torch.allclose(model(coords), restored(coords))
    trained_down = last_loss < first_loss
    passed = trained_down and same
    report("training + checkpoint round trip", passed,
           f"loss {first_loss:.4f} -> {last_loss:.4f}, "
           f"checkpoint identical={same}")


def test_baseline_vs_pinn_eval():
    baseline, in_scaler, out_scaler = load_baseline()
    pinn, out_min, out_span = load_pinn()
    baseline_phys = make_baseline_callable(baseline, in_scaler)
    colloc = sample_collocation(200, DOMAIN, seed=77)
    f_base = heat_equation_residual(
        baseline_phys, colloc, ALPHA,
        float(out_scaler.data_min[0]), float(out_scaler.span[0]),
        normalise=False).detach().numpy()
    f_pinn = heat_equation_residual(
        pinn, colloc, ALPHA, out_min, out_span,
        normalise=False).detach().numpy()
    preds = pinn(colloc).detach().numpy()
    passed = (np.isfinite(f_base).all() and np.isfinite(f_pinn).all()
              and np.isfinite(preds).all()
              and np.abs(f_pinn).mean() < np.abs(f_base).mean())
    report("baseline vs PINN evaluation", passed,
           f"mean |f| baseline={np.abs(f_base).mean():.4f}, "
           f"PINN={np.abs(f_pinn).mean():.4f}")


def test_residual_of_trained_pinn():
    # The saved PINN must have a small (non-zero) residual: small
    # enough to demonstrate PDE enforcement, non-zero because it is a
    # trained approximation, not the exact solution.
    pinn, out_min, out_span = load_pinn()
    colloc = sample_collocation(1000, DOMAIN, seed=999)
    f = heat_equation_residual(pinn, colloc, ALPHA, out_min, out_span,
                               normalise=False).detach().numpy()
    mean_abs = float(np.abs(f).mean())
    # characteristic derivative scale ~ alpha * dT / L^2 = 5
    passed = 0 < mean_abs < 1.0
    report("trained PINN residual small but non-zero", passed,
           f"mean |f| = {mean_abs:.4f} (0 < f < 1.0, scale ~5)")


def main():
    print("=" * 70)
    print("AeroTwin Week 2 test suite (synthetic data only)")
    print("=" * 70)
    torch.manual_seed(0)
    test_collocation()
    test_first_derivatives()
    test_second_derivatives()
    test_residual_exact_solution()
    test_residual_known_function()
    test_ic_bc_losses()
    test_total_loss()
    test_pinn_forward()
    test_training_and_checkpoint()
    test_baseline_vs_pinn_eval()
    test_residual_of_trained_pinn()

    n_pass = sum(1 for _, p, _ in RESULTS if p)
    print("-" * 70)
    print(f"{n_pass}/{len(RESULTS)} tests passed")
    if n_pass != len(RESULTS):
        for name, p, _ in RESULTS:
            if not p:
                print(f"  FAILED: {name}")
        sys.exit(1)
    print("All Week 2 tests passed.")


if __name__ == "__main__":
    main()
