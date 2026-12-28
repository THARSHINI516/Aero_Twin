"""
Health-check endpoint.

GET /api/v1/health  →  200 OK with application metadata and UTC timestamp.

This endpoint is intentionally dependency-free so load balancers, monitoring
agents, and CI pipelines can confirm the process is alive without touching the
database or any external service.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.models.schemas import HealthResponse
from app.utils.helpers import utc_now

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "",
    response_model=HealthResponse,
    summary="Application health check",
    description=(
        "Returns the current application status, version, environment, "
        "and a UTC timestamp.  Always returns HTTP 200 when the process is running."
    ),
)
async def health_check() -> HealthResponse:
    settings = get_settings()
    logger.debug("Health check requested")
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=utc_now(),
    )
