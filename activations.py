"""
Activation function registry for AeroTwin PINNs.

Tanh is the default and strongly preferred for PINNs:
  - Smooth and infinitely differentiable (required by autograd for PDE residuals)
  - Bounded output prevents gradient explosion in deep networks
  - Well-studied convergence properties in PINN literature

Other activations are available but carry documented caveats for PINN use.

Usage:
    from app.pinn.activations import get_activation, ACTIVATION_REGISTRY
    act = get_activation("tanh")        # returns nn.Tanh()
    act = get_activation("sin")         # returns SineActivation()
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Type

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ── Sine activation (useful for Fourier-feature PINNs) ───────────────────────

class SineActivation(nn.Module):
    """Element-wise sin activation: f(x) = sin(x).

    Useful when encoding periodic features (e.g. circumferential variation).
    Requires careful initialization — use with `SirenInitializer`.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


# ── Swish / SiLU ─────────────────────────────────────────────────────────────

class SwishActivation(nn.Module):
    """Swish: f(x) = x · sigmoid(x).

    Smooth, non-monotonic. Good general-purpose alternative to tanh.
    Not bounded — use with batch normalisation or gradient clipping.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


# ── Registry ──────────────────────────────────────────────────────────────────

ACTIVATION_REGISTRY: Dict[str, Type[nn.Module]] = {
    "tanh":    nn.Tanh,       # default — smooth, bounded, PINN-proven
    "relu":    nn.ReLU,       # not recommended for PINNs (non-smooth at 0)
    "gelu":    nn.GELU,       # smooth; heavier than tanh
    "silu":    nn.SiLU,       # same as swish; torch built-in
    "swish":   SwishActivation,
    "sigmoid": nn.Sigmoid,
    "sin":     SineActivation,
    "leaky_relu": nn.LeakyReLU,
    "elu":     nn.ELU,
    "softplus": nn.Softplus,  # smooth approximation to ReLU; always positive
}

_PINN_WARNINGS: Dict[str, str] = {
    "relu": (
        "ReLU is C0 but not C1 at 0. Second-order PDE residuals "
        "computed through ReLU will be zero almost everywhere and "
        "numerically unreliable. Use tanh or gelu for PDE residuals."
    ),
    "leaky_relu": (
        "LeakyReLU shares the C1 discontinuity of ReLU. "
        "PDE residuals through this activation may be unreliable."
    ),
}


def get_activation(name: str) -> nn.Module:
    """Return an instantiated activation module by name.

    Args:
        name: Activation name string (case-insensitive).
              Must be one of the keys in ACTIVATION_REGISTRY.

    Returns:
        Instantiated nn.Module activation.

    Raises:
        ValueError: If the name is not in the registry.
    """
    key = name.lower().strip()
    if key not in ACTIVATION_REGISTRY:
        raise ValueError(
            f"Unknown activation '{name}'. "
            f"Available: {sorted(ACTIVATION_REGISTRY)}"
        )
    if key in _PINN_WARNINGS:
        logger.warning("Activation '%s': %s", key, _PINN_WARNINGS[key])
    return ACTIVATION_REGISTRY[key]()
