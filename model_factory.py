"""
PINN model factory.

Creates fully configured PINN network instances from a PINNConfig +
optional architecture overrides.  Enforces the input/output dimensionality
contracts defined in networks.py.

Default architectures (from task spec):
  EEE-HPT surface:     5 × 64 tanh  (2-D surface)
  EEE-HPT throughflow: 6 × 128 tanh (2.5-D volume)
  IR effectiveness:    4 × 64 tanh  (2-D flat plate)
  LS94 surface:        4 × 32 tanh  (1-D arc)

These defaults were chosen by:
  - Using the dimensionality guidance in docs/dataset_model_mapping.md.
  - Matching common PINN practice (5 hidden layers, 64 neurons, tanh).
  - Keeping LS94 smaller because it has only 1 input and 1-D physics.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from app.pinn.architecture import FullyConnectedNet, NetworkConfig
from app.pinn.model_config import PINNConfig
from app.pinn.networks import (
    EEEHPTSurfaceNet,
    EEEHPTThroughflowNet,
    IREffectivenessNet,
    LS94HeatTransferNet,
)

logger = logging.getLogger(__name__)


# ── Default architecture specifications ──────────────────────────────────────

_DEFAULTS: dict[str, dict] = {
    "surface_heat_transfer": {
        "eee_hpt": {
            "hidden_dims": [64] * 5,
            "activation":  "tanh",
        },
        "ls94": {
            "hidden_dims": [32] * 4,
            "activation":  "tanh",
        },
    },
    "throughflow": {
        "hidden_dims": [128] * 6,
        "activation":  "tanh",
    },
    "film_cooling_effectiveness": {
        "hidden_dims": [64] * 4,
        "activation":  "tanh",
    },
}


def _resolve_defaults(pinn_config: PINNConfig) -> dict:
    """Return default hidden_dims and activation for a given problem type."""
    ptype = pinn_config.problem_type
    ds    = pinn_config.dataset_id

    if ptype == "surface_heat_transfer":
        return _DEFAULTS["surface_heat_transfer"].get(
            ds, _DEFAULTS["surface_heat_transfer"]["eee_hpt"]
        )
    elif ptype == "throughflow":
        return _DEFAULTS["throughflow"]
    elif ptype == "film_cooling_effectiveness":
        return _DEFAULTS["film_cooling_effectiveness"]
    else:
        logger.warning(
            "No default architecture for problem_type='%s'; using 5×64 tanh.", ptype
        )
        return {"hidden_dims": [64] * 5, "activation": "tanh"}


def build_network_config(
    pinn_config: PINNConfig,
    input_dim: int,
    output_dim: int,
    hidden_dims: Optional[list[int]] = None,
    activation: Optional[str] = None,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> NetworkConfig:
    """Build a NetworkConfig for a given PINNConfig.

    Args:
        pinn_config:  Source PINNConfig (problem type, dataset, etc.).
        input_dim:    Number of input features.
        output_dim:   Number of predicted outputs.
        hidden_dims:  Optional override for layer widths.
        activation:   Optional override for activation function.
        seed:         Random seed for reproducibility.
        device:       Target device ('cpu' or 'cuda').

    Returns:
        NetworkConfig ready for FullyConnectedNet or problem network.
    """
    defaults = _resolve_defaults(pinn_config)
    return NetworkConfig(
        input_dim    = input_dim,
        output_dim   = output_dim,
        hidden_dims  = hidden_dims  or defaults["hidden_dims"],
        activation   = activation   or defaults["activation"],
        initialisation = "xavier_uniform",
        seed         = seed,
        device       = device,
        problem_id   = pinn_config.problem_id,
    )


# ── Problem-specific factory functions ───────────────────────────────────────

def make_eee_hpt_surface_network(
    pinn_config: PINNConfig,
    hidden_dims: Optional[list[int]] = None,
    activation: Optional[str] = None,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> EEEHPTSurfaceNet:
    """Create an EEE-HPT surface PINN network.

    Input:  2 (S_norm, R_norm)
    Output: 1 (T_norm)
    """
    net_cfg = build_network_config(
        pinn_config, input_dim=2, output_dim=1,
        hidden_dims=hidden_dims, activation=activation,
        seed=seed, device=device,
    )
    return EEEHPTSurfaceNet(pinn_config, net_cfg)


def make_eee_hpt_throughflow_network(
    pinn_config: PINNConfig,
    hidden_dims: Optional[list[int]] = None,
    activation: Optional[str] = None,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> EEEHPTThroughflowNet:
    """Create an EEE-HPT throughflow PINN network.

    Input:  2 (X_norm, R_norm)
    Output: 2 (Ts_norm, Ps_norm)
    """
    net_cfg = build_network_config(
        pinn_config, input_dim=2, output_dim=2,
        hidden_dims=hidden_dims, activation=activation,
        seed=seed, device=device,
    )
    return EEEHPTThroughflowNet(pinn_config, net_cfg)


def make_ir_effectiveness_network(
    pinn_config: PINNConfig,
    hidden_dims: Optional[list[int]] = None,
    activation: Optional[str] = None,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> IREffectivenessNet:
    """Create an IR film-cooling effectiveness PINN network.

    Input:  2 (x/D, y/D)
    Output: 1 (η)
    """
    net_cfg = build_network_config(
        pinn_config, input_dim=2, output_dim=1,
        hidden_dims=hidden_dims, activation=activation,
        seed=seed, device=device,
    )
    return IREffectivenessNet(pinn_config, net_cfg)


def make_ls94_heat_transfer_network(
    pinn_config: PINNConfig,
    hidden_dims: Optional[list[int]] = None,
    activation: Optional[str] = None,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> LS94HeatTransferNet:
    """Create an LS94 1-D surface heat-transfer PINN network.

    Input:  1 (S_norm)
    Output: 1 (T_norm)
    """
    net_cfg = build_network_config(
        pinn_config, input_dim=1, output_dim=1,
        hidden_dims=hidden_dims, activation=activation,
        seed=seed, device=device,
    )
    return LS94HeatTransferNet(pinn_config, net_cfg)


# ── Generic dispatcher ────────────────────────────────────────────────────────

def build_model(
    pinn_config: PINNConfig,
    hidden_dims: Optional[list[int]] = None,
    activation: Optional[str] = None,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> torch.nn.Module:
    """Build the correct network class for any PINNConfig.

    Dispatches to one of the four problem-specific factories based on
    pinn_config.problem_type and pinn_config.dataset_id.

    Args:
        pinn_config:  Fully configured PINNConfig.
        hidden_dims:  Optional hidden layer widths (overrides defaults).
        activation:   Optional activation name (overrides defaults).
        seed:         Random seed.
        device:       Target device.

    Returns:
        Problem-specific network (EEEHPTSurfaceNet, etc.).

    Raises:
        ValueError: If the problem type / dataset combination is unrecognised.
    """
    ptype = pinn_config.problem_type
    ds    = pinn_config.dataset_id

    if ptype == "surface_heat_transfer" and ds == "eee_hpt":
        return make_eee_hpt_surface_network(
            pinn_config, hidden_dims, activation, seed, device
        )
    elif ptype == "surface_heat_transfer" and ds == "ls94":
        return make_ls94_heat_transfer_network(
            pinn_config, hidden_dims, activation, seed, device
        )
    elif ptype == "throughflow" and ds == "eee_hpt":
        return make_eee_hpt_throughflow_network(
            pinn_config, hidden_dims, activation, seed, device
        )
    elif ptype == "film_cooling_effectiveness" and ds == "ir_data":
        return make_ir_effectiveness_network(
            pinn_config, hidden_dims, activation, seed, device
        )
    else:
        raise ValueError(
            f"No network factory for problem_type='{ptype}', "
            f"dataset_id='{ds}'. "
            f"Registered combinations: "
            f"(surface_heat_transfer, eee_hpt), "
            f"(surface_heat_transfer, ls94), "
            f"(throughflow, eee_hpt), "
            f"(film_cooling_effectiveness, ir_data)."
        )
