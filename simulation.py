"""
Simulation endpoints.

Placeholder routes for configuring and running digital-twin simulations.
"""

from __future__ import annotations

from fastapi import APIRouter
from app.models.schemas import InfoResponse

router = APIRouter()


@router.post(
    "/run",
    response_model=InfoResponse,
    summary="Run a simulation",
    description=(
        "Triggers a physics-informed simulation for a given aerodynamic scenario. "
        "Returns a simulation ID for async result retrieval."
    ),
)
async def run_simulation() -> InfoResponse:
    # TODO: build simulation domain, solve, store results
    return InfoResponse(message="Simulation endpoint not yet implemented.", data={"simulation_id": None})


@router.get(
    "/{simulation_id}",
    response_model=InfoResponse,
    summary="Get simulation results",
    description="Returns the field data and summary statistics for a completed simulation.",
)
async def get_simulation(simulation_id: str) -> InfoResponse:
    # TODO: retrieve results from storage
    return InfoResponse(
        message=f"Simulation '{simulation_id}' retrieval not yet implemented.",
        data={"simulation_id": simulation_id},
    )
