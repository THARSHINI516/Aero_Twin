"""
Unit tests for GET /api/v1/health.
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.anyio
async def test_health_returns_200(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")
    assert response.status_code == 200


@pytest.mark.anyio
async def test_health_response_shape(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")
    body = response.json()
    assert body["status"] == "ok"
    assert "app_name" in body
    assert "version" in body
    assert "environment" in body
    assert "timestamp" in body


@pytest.mark.anyio
async def test_health_app_name(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")
    assert response.json()["app_name"] == "AeroTwin"
