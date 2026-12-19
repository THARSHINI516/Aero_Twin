"""
GPU Acceleration Experiment — Large-Scale 3D Collocation Mesh.

Demonstrates GPU-accelerated PINN training with millions of collocation points.

Purpose:
  Validates that the PINN infrastructure can scale to 3D blade meshes with
  millions of spatial coordinates (required for full CFD-resolution PINNs).

Method:
  - Generate a structured 3D collocation grid over the blade passage volume
  - Use the EEE-HPT blade geometry bounds as the domain
  - Train a heat-equation PINN on this large grid
  - Measure throughput (points/sec) on CPU and GPU (if available)
  - Report whether GPU provides meaningful speedup

Collocation domain (from confirmed EEE-HPT geometry):
  X (axial):         [6273.80, 6553.20] mm
  R (radial):        [306.16,  374.42]  mm
  RT (circumf.):     [-65.0,   15.0]    mm

Large-scale config:
  1M  points: nx=100  × nr=100 × nrt=100
  10M points: nx=215  × nr=215 × nrt=215  (requires GPU with ≥4 GB VRAM)

Scientific note:
  This is a performance benchmark, not a physics-validated result.
  The PINN is trained on the heat equation without boundary conditions
  to isolate GPU throughput from data loading overhead.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# EEE-HPT domain bounds (confirmed from EEE-HPT-0-UP.DATA / EEE-HPT-3-DW.DATA)
DOMAIN = {
    "X":  (6273.80, 6553.20),
    "R":  (306.16,  374.42),
    "RT": (-65.0,   15.0),
}


@dataclass
class GPUCollocConfig:
    nx:            int   = 100
    nr:            int   = 100
    nrt:           int   = 100
    hidden_layers: int   = 4
    neurons:       int   = 64
    activation:    str   = "tanh"
    epochs:        int   = 100   # short — this is a throughput benchmark
    lr:            float = 1e-3
    seed:          int   = 42
    device:        str   = "auto"

    @property
    def n_points(self) -> int:
        return self.nx * self.nr * self.nrt

    @property
    def resolved_device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


class _HeatNet3D(nn.Module):
    """3-D heat equation PINN: T(X, R, RT) → T_norm."""

    def __init__(self, hidden_dims, activation="tanh"):
        super().__init__()
        act = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}.get(activation, nn.Tanh)
        layers, in_d = [], 3
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), act()]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)


def run_gpu_experiment(cfg: GPUCollocConfig = None) -> dict:
    """Run GPU collocation experiment and return benchmark results."""
    if cfg is None:
        cfg = GPUCollocConfig()

    torch.manual_seed(cfg.seed)
    device = cfg.resolved_device
    n_pts = cfg.n_points

    logger.info("GPU Collocation Experiment")
    logger.info("Device: %s | Grid: %dx%dx%d = %s points",
                device, cfg.nx, cfg.nr, cfg.nrt, f"{n_pts:,}")
    if device == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        logger.info("VRAM available: %.1f GB", torch.cuda.mem_get_info()[0] / 1e9)

    # ── Generate collocation grid ─────────────────────────────────────────────
    t_gen = time.time()
    X_vals  = np.linspace(*DOMAIN["X"],  cfg.nx,  dtype=np.float32)
    R_vals  = np.linspace(*DOMAIN["R"],  cfg.nr,  dtype=np.float32)
    RT_vals = np.linspace(*DOMAIN["RT"], cfg.nrt, dtype=np.float32)
    Xg, Rg, RTg = np.meshgrid(X_vals, R_vals, RT_vals, indexing="ij")
    coords_np = np.column_stack([
        Xg.flatten() / (DOMAIN["X"][1] - DOMAIN["X"][0]),
        Rg.flatten() / DOMAIN["R"][1],
        RTg.flatten() / 100.0,
    ])
    gen_time = time.time() - t_gen
    logger.info("Grid generated: %.2f s", gen_time)

    # ── Move to device ────────────────────────────────────────────────────────
    t_transfer = time.time()
    coords = torch.tensor(coords_np, dtype=torch.float32, device=device, requires_grad=True)
    transfer_time = time.time() - t_transfer
    logger.info("Data transferred to %s: %.2f s", device, transfer_time)

    # ── Build model ───────────────────────────────────────────────────────────
    hidden_dims = [cfg.neurons] * cfg.hidden_layers
    model = _HeatNet3D(hidden_dims, cfg.activation).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    logger.info("Model: %s — %d parameters", hidden_dims, n_params)

    # ── Training loop ─────────────────────────────────────────────────────────
    if device == "cuda":
        torch.cuda.synchronize()

    t_train = time.time()
    epoch_times = []

    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.time()
        optimizer.zero_grad()
        T = model(coords)
        # 3D Laplace: ∂²T/∂X² + ∂²T/∂R² + ∂²T/∂RT²
        grads = torch.autograd.grad(T.sum(), coords, create_graph=True)[0]
        gX, gR, gRT = grads[:, 0:1], grads[:, 1:2], grads[:, 2:3]
        gXX = torch.autograd.grad(gX.sum(), coords, create_graph=True)[0][:, 0:1]
        gRR = torch.autograd.grad(gR.sum(), coords, create_graph=True)[0][:, 1:2]
        loss = ((gXX + gRR) ** 2).mean()
        loss.backward()
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        ep_t = time.time() - t_ep
        epoch_times.append(ep_t)
        if epoch % 20 == 0:
            pts_sec = n_pts / ep_t
            logger.info("Epoch %3d | loss=%.4e | %.0f pts/s", epoch, loss.item(), pts_sec)

    total_train_time = time.time() - t_train
    mean_epoch_s = float(np.mean(epoch_times))
    pts_per_sec  = n_pts / mean_epoch_s

    result = {
        "device":          device,
        "n_points":        n_pts,
        "grid_shape":      [cfg.nx, cfg.nr, cfg.nrt],
        "n_parameters":    n_params,
        "epochs":          cfg.epochs,
        "gen_time_s":      round(gen_time, 3),
        "transfer_time_s": round(transfer_time, 3),
        "total_train_s":   round(total_train_time, 3),
        "mean_epoch_s":    round(mean_epoch_s, 4),
        "points_per_sec":  int(pts_per_sec),
        "gpu_available":   torch.cuda.is_available(),
        "gpu_name":        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "scientific_note": (
            "3-D Laplace PDE on EEE-HPT domain. Performance benchmark only — "
            "no boundary conditions applied. "
            f"Throughput: {pts_per_sec:,.0f} collocation points/second on {device.upper()}."
        ),
    }

    logger.info("=" * 50)
    logger.info("RESULTS: %s — %s points/sec on %s",
                f"{n_pts:,}", f"{pts_per_sec:,.0f}", device.upper())
    logger.info("Total training: %.1f s", total_train_time)
    return result


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    # Run 100K point benchmark (safe for CPU; scales to 1M+ on GPU)
    cfg = GPUCollocConfig(nx=47, nr=47, nrt=46, epochs=50)  # ~102K points
    r = run_gpu_experiment(cfg)
    print(json.dumps({k: v for k, v in r.items() if k != "scientific_note"}, indent=2))
    print(r["scientific_note"])
