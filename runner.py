"""
Simulation runner.

Configures the computational domain and boundary conditions, then delegates
the solve to either a DeepXDE PDE solver or a classical numerical method.
Stub until domain definitions are added.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class SimulationConfig:
    """Parameters for a single simulation run."""

    simulation_id: str
    domain: Dict[str, Any] = field(default_factory=dict)
    boundary_conditions: Dict[str, Any] = field(default_factory=dict)
    pde_type: str = "navier_stokes"          # e.g. navier_stokes | euler | burgers
    max_iterations: int = 5_000
    tolerance: float = 1e-6


class SimulationRunner:
    """Orchestrates a physics simulation."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        logger.info("SimulationRunner created for id='%s'", config.simulation_id)

    def run(self) -> Dict[str, Any]:
        """Execute the simulation.

        Raises:
            NotImplementedError: Until the solver is implemented.
        """
        raise NotImplementedError("SimulationRunner.run() not yet implemented.")
