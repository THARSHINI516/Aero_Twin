"""
Model management endpoints.

Placeholder routes that will be backed by real logic once the PINN
model registry is implemented.  Every endpoint documents its intended
contract so the React frontend can depend on these URL shapes now.
"""

from __future__ import annotations

from fastapi import APIRouter
from app.models.schemas import InfoResponse

router = APIRouter()


@router.get(
    "",
    response_model=InfoResponse,
    summary="List registered PINN models",
    description="Returns all PINN model configurations stored in the system.",
)
async def list_models() -> InfoResponse:
    # TODO: query model registry from the database
    return InfoResponse(message="Model registry not yet implemented.", data={"models": []})


@router.get(
    "/{model_id}",
    response_model=InfoResponse,
    summary="Get a specific PINN model",
    description="Returns configuration and status of a single PINN model by ID.",
)
async def get_model(model_id: str) -> InfoResponse:
    # TODO: fetch model by ID
    return InfoResponse(
        message=f"Model '{model_id}' detail not yet implemented.",
        data={"model_id": model_id},
    )
