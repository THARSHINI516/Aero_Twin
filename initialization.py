"""
Weight initialisation strategies for AeroTwin PINN networks.

Xavier (Glorot) uniform initialisation is the default for tanh-activated
networks because it maintains variance across layers for saturating
activations, keeping gradients from vanishing early in training.

Kaiming (He) initialisation is provided for ReLU-based networks.

SIREN initialisation (Sitzmann et al., 2020) is provided for sin-activated
networks. It requires a specific scaling to maintain signal propagation.

All initializers operate in-place on an nn.Module's parameters.
"""

from __future__ import annotations

import math
import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def xavier_uniform_init(module: nn.Module, gain: float = 1.0) -> None:
    """Apply Xavier uniform initialisation to all Linear layers.

    Recommended for tanh, sigmoid, and softplus activations.
    Sets: W ~ Uniform(-a, a),  a = gain · sqrt(6 / (fan_in + fan_out))
    Biases initialised to zero.

    Args:
        module: nn.Module to initialise in-place.
        gain:   Scaling factor (use nn.init.calculate_gain('tanh') ≈ 5/3
                for tanh, 1.0 for linear/identity).
    """
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def xavier_normal_init(module: nn.Module, gain: float = 1.0) -> None:
    """Apply Xavier normal initialisation to all Linear layers.

    Sets: W ~ N(0, std²), std = gain · sqrt(2 / (fan_in + fan_out))

    Args:
        module: nn.Module to initialise in-place.
        gain:   Scaling factor.
    """
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def kaiming_uniform_init(module: nn.Module, nonlinearity: str = "relu") -> None:
    """Apply Kaiming (He) uniform initialisation for ReLU-type activations.

    Not recommended for PINN PDE residuals; see activations.py for caveat.

    Args:
        module:       nn.Module to initialise in-place.
        nonlinearity: Activation name passed to nn.init.kaiming_uniform_.
    """
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity=nonlinearity)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def siren_init(
    module: nn.Module,
    omega_0: float = 30.0,
    is_first_layer: bool = False,
) -> None:
    """SIREN initialisation for sin-activated networks.

    From Sitzmann et al. (2020): 'Implicit Neural Representations with
    Periodic Activation Functions'.

    First layer:  W ~ Uniform(-1/fan_in, 1/fan_in)
    Other layers: W ~ Uniform(-sqrt(6/fan_in)/omega_0, sqrt(6/fan_in)/omega_0)

    Args:
        module:         nn.Module to initialise in-place.
        omega_0:        Frequency scaling factor (default 30.0 from paper).
        is_first_layer: Set True only when initialising the first Linear layer.
    """
    for i, layer in enumerate(
        [m for m in module.modules() if isinstance(m, nn.Linear)]
    ):
        fan_in = layer.weight.shape[1]
        if i == 0 and is_first_layer:
            bound = 1.0 / fan_in
        else:
            bound = math.sqrt(6.0 / fan_in) / omega_0
        nn.init.uniform_(layer.weight, -bound, bound)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


# ── Dispatcher ────────────────────────────────────────────────────────────────

_INIT_REGISTRY = {
    "xavier_uniform": xavier_uniform_init,
    "xavier_normal":  xavier_normal_init,
    "kaiming_uniform": kaiming_uniform_init,
    "siren":          siren_init,
}


def apply_initialisation(
    module: nn.Module,
    strategy: str = "xavier_uniform",
    **kwargs,
) -> None:
    """Apply a named initialisation strategy to an nn.Module.

    Args:
        module:   Network to initialise in-place.
        strategy: Initialisation strategy name.
                  One of: 'xavier_uniform', 'xavier_normal',
                           'kaiming_uniform', 'siren'.
        **kwargs: Additional keyword arguments forwarded to the strategy fn.

    Raises:
        ValueError: If strategy name is unknown.
    """
    key = strategy.lower().strip()
    if key not in _INIT_REGISTRY:
        raise ValueError(
            f"Unknown initialisation strategy '{strategy}'. "
            f"Available: {sorted(_INIT_REGISTRY)}"
        )
    _INIT_REGISTRY[key](module, **kwargs)
    logger.debug("Applied '%s' initialisation to %s", strategy, type(module).__name__)
