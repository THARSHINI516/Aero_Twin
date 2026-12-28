"""
Application info endpoint.

GET /api/v1/info  →  Human-readable project metadata.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.core.config import get_settings
from app.models.schemas import InfoResponse

router = APIRouter()


@router.get(
    "",
    response_model=InfoResponse,
    summary="Project information",
    description="Returns static metadata about the AeroTwin project.",
)
async def project_info() -> InfoResponse:
    settings = get_settings()
    return InfoResponse(
        message="AeroTwin – Physics-Informed Neural Networks for aerodynamic digital twins.",
        data={
            "app_name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.app_env,
            "docs_url": "/docs",
            "redoc_url": "/redoc",
        },
    )
