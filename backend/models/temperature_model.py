"""
AeroTwin - temperature prediction model (Week 1)
================================================

This is a BASIC fully-connected neural network (MLP), NOT a completed
physics-informed neural network (PINN).

    Input  : (X, Y, Z, Time)          4 features, scaled to [0, 1]
    Output : predicted temperature    1 value, scaled to [0, 1]

Architecture: 4 -> 64 -> 64 -> 64 -> 1 with tanh activations.
tanh is chosen because it is smooth and differentiable everywhere,
which we need in Week 2 when we add the physics-informed loss
(the heat-equation residual requires second derivatives of the
network output with respect to the inputs, via autograd).

`physics_residual` is a documented STUB kept so that the Week 2 PINN
loss can be added without restructuring this module.
"""

import torch
import torch.nn as nn


class TemperatureNet(nn.Module):
    """Basic MLP mapping (x, y, z, t) -> temperature (all normalised)."""

    def __init__(self, n_inputs: int = 4, n_hidden: int = 64, n_layers: int = 3):
        super().__init__()
        layers = []
        dim_in = n_inputs
        for _ in range(n_layers):
            layers += [nn.Linear(dim_in, n_hidden), nn.Tanh()]
            dim_in = n_hidden
        layers += [nn.Linear(dim_in, 1)]  # linear output (temperature)
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)

    def physics_residual(self, inputs: torch.Tensor, alpha: float = 0.05,
                         out_min: float = 283.0, out_span: float = 93.0):
        """
        Week 2: delegates to the real autograd implementation in
        physics/heat_equation.py. `inputs` must be PHYSICAL coordinates
        (x, y, z, t) with requires_grad=True; out_min/out_span convert
        the network's normalised output to physical temperature.
        """
        from physics.heat_equation import heat_equation_residual
        return heat_equation_residual(self, inputs, alpha, out_min,
                                      out_span, normalise=False)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (useful sanity check)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
