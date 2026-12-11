"""
Unit tests for app/core/config.py.
"""

from __future__ import annotations

from app.core.config import get_settings


def test_settings_singleton():
    """get_settings() must return the same object on repeated calls."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_default_app_name():
    assert get_settings().app_name == "AeroTwin"


def test_cors_origins_list_is_list():
    origins = get_settings().cors_origins_list
    assert isinstance(origins, list)
    assert len(origins) >= 1


def test_log_level_is_uppercase():
    level = get_settings().log_level
    assert level == level.upper()
