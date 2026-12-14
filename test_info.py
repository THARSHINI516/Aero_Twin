"""
Unit tests for GET /api/v1/info.
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.anyio
async def test_info_returns_200(client: AsyncClient) -> None:
    response = await client.get("/api/v1/info")
    assert response.status_code == 200


@pytest.mark.anyio
async def test_info_response_shape(client: AsyncClient) -> None:
    body = (await client.get("/api/v1/info")).json()
    assert "message" in body
    assert "data" in body
    assert "version" in body["data"]
