"""
Evaluation endpoints.

Placeholder routes for comparing PINN predictions against reference data
and computing error metrics.
"""

from __future__ import annotations

from fastapi import APIRouter
from app.models.schemas import InfoResponse

router = APIRouter()


@router.post(
    "/compare",
    response_model=InfoResponse,
    summary="Compare prediction vs reference",
    description=(
        "Accepts PINN predictions and reference (CFD or experimental) data, "
        "then returns error metrics such as L2 relative error and RMSE."
    ),
)
async def compare_results() -> InfoResponse:
    # TODO: implement metrics computation (L2, RMSE, MAE, etc.)
    return InfoResponse(message="Evaluation endpoint not yet implemented.", data={"metrics": None})
