"""
Core fully-connected PINN architecture (FullyConnectedNet).

Design decisions:
  - Each hidden layer is Linear → Activation (no batch normalisation;
    BN breaks autograd-based PDE residual computation by introducing
    batch-level statistics that are discontinuous w.r.t. individual inputs).
  - The final output layer is Linear with no activation, so the network
    can produce unbounded temperature/pressure/effectiveness values.
  - Coordinates are passed with requires_grad=True externally;
    the network itself does not set requires_grad — this is controlled
    by the caller (model_factory.py) so the same network can be used
    for data-only or physics-informed training.
  - Xavier uniform init is applied by default on construction.

This class is problem-agnostic: it knows nothing about physical equations.
Physical meaning is added by model_factory.py and problem_definition.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn

from app.pinn.activations import get_activation, ACTIVATION_REGISTRY
from app.pinn.initialization import apply_initialisation

logger = logging.getLogger(__name__)


# ── Network configuration ─────────────────────────────────────────────────────

@dataclass
class NetworkConfig:
    """Fully describes one fully-connected PINN network.

    All four problem configurations use this same descriptor; they differ
    only in input_dim, output_dim, and optionally hidden_dims.
    """

    input_dim: int
    """Number of input features (coordinate dimensions + optional physics inputs)."""

    output_dim: int
    """Number of predicted quantities."""

    hidden_dims: List[int] = field(default_factory=lambda: [64, 64, 64, 64, 64])
    """Width of each hidden layer. Length = number of hidden layers."""

    activation: str = "tanh"
    """Activation function name. Must be in ACTIVATION_REGISTRY."""

    initialisation: str = "xavier_uniform"
    """Weight initialisation strategy name."""

    seed: Optional[int] = None
    """Random seed for reproducibility. None = no seed set."""

    device: str = "cpu"
    """Target device: 'cpu' or 'cuda'."""

    problem_id: str = ""
    """Human-readable identifier linking this config to a PINNProblem."""

    def __post_init__(self) -> None:
        if self.input_dim < 1:
            raise ValueError(f"input_dim must be ≥ 1; got {self.input_dim}.")
        if self.output_dim < 1:
            raise ValueError(f"output_dim must be ≥ 1; got {self.output_dim}.")
        if not self.hidden_dims:
            raise ValueError("hidden_dims must not be empty.")
        if self.activation not in ACTIVATION_REGISTRY:
            raise ValueError(
                f"Unknown activation '{self.activation}'. "
                f"Available: {sorted(ACTIVATION_REGISTRY)}"
            )
        # Validate device string early
        if self.device not in ("cpu", "cuda") and not self.device.startswith("cuda:"):
            raise ValueError(
                f"device must be 'cpu', 'cuda', or 'cuda:N'; got '{self.device}'."
            )


# ── Fully-connected PINN network ──────────────────────────────────────────────

class FullyConnectedNet(nn.Module):
    """A configurable fully-connected network for PINN coordinate predictions.

    Architecture:
        Input → [Linear → Activation] × n_hidden → Linear → Output

    - No batch normalisation (would break PDE autograd).
    - No skip connections by default (can be subclassed if needed).
    - Final layer has no activation (network output is unbounded).

    Usage:
        cfg = NetworkConfig(input_dim=2, output_dim=1,
                            hidden_dims=[64]*5, activation="tanh")
        net = FullyConnectedNet(cfg)
        x = torch.tensor([[0.5, 0.3]], requires_grad=True)
        y = net(x)   # shape (1, 1)
    """

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config

        # Set seed before building layers for reproducibility
        if config.seed is not None:
            torch.manual_seed(config.seed)
            logger.debug("Set torch seed=%d for network '%s'", config.seed, config.problem_id)

        # Build layer list
        layers: List[nn.Module] = []
        in_features = config.input_dim
        for width in config.hidden_dims:
            layers.append(nn.Linear(in_features, width))
            layers.append(get_activation(config.activation))
            in_features = width
        # Final linear output layer — no activation
        layers.append(nn.Linear(in_features, config.output_dim))

        self.network = nn.Sequential(*layers)

        # Apply weight initialisation
        apply_initialisation(self, strategy=config.initialisation)

        # Move to target device
        self.to(config.device)

        param_count = sum(p.numel() for p in self.parameters())
        logger.info(
            "FullyConnectedNet '%s': %d→%s→%d | activation=%s | "
            "params=%d | device=%s",
            config.problem_id,
            config.input_dim,
            config.hidden_dims,
            config.output_dim,
            config.activation,
            param_count,
            config.device,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (N, input_dim) tensor of input coordinates / features.
               Caller must set requires_grad=True on coordinate columns
               before calling forward() when PDE residuals are needed.

        Returns:
            (N, output_dim) tensor of predicted quantities.
        """
        return self.network(x)

    @property
    def n_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_summary(self) -> str:
        """Return a compact string summary of the network architecture."""
        lines = [f"FullyConnectedNet '{self.config.problem_id}'"]
        lines.append(f"  Input:  {self.config.input_dim}")
        for i, w in enumerate(self.config.hidden_dims):
            lines.append(f"  Hidden {i+1}: {w}  [{self.config.activation}]")
        lines.append(f"  Output: {self.config.output_dim}  [linear]")
        lines.append(f"  Total params: {self.n_parameters:,}")
        lines.append(f"  Device: {self.config.device}")
        return "\n".join(lines)
