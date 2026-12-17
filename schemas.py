"""
Shared Pydantic schemas used across multiple routes.

Domain-specific schemas (e.g. for training jobs, simulation runs) will be
added in their respective modules when those features are implemented.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str = Field(..., examples=["ok"])
    app_name: str = Field(..., examples=["AeroTwin"])
    version: str = Field(..., examples=["0.1.0"])
    environment: str = Field(..., examples=["development"])
    timestamp: datetime = Field(..., description="UTC timestamp of the health check")


class ErrorResponse(BaseModel):
    """Standard error envelope returned by exception handlers."""

    error: str = Field(..., examples=["Resource not found."])
    details: Optional[Any] = Field(default=None)


class InfoResponse(BaseModel):
    """Generic info/message response."""

    message: str
    data: Optional[Dict[str, Any]] = None


# ── IR Effectiveness Prediction schemas ───────────────────────────────────────

class CoordinatePair(BaseModel):
    """One (x/D, y/D) coordinate pair."""

    x_over_D: float = Field(..., description="Streamwise coordinate normalised by hole diameter D", examples=[3.5])
    y_over_D: float = Field(..., description="Spanwise coordinate normalised by hole diameter D",   examples=[0.0])


class IRPredictionRequest(BaseModel):
    """Request body for POST /prediction/ir-effectiveness."""

    # Suppress Pydantic's protected-namespace warning for field names that
    # begin with "model_".  IRPredictionRequest is a plain data-transfer
    # object, not a model in the ORM sense, so the check is irrelevant here.
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "model_id": "br1_combined",
                "coordinates": [
                    {"x_over_D": 2.5, "y_over_D": 0.0},
                    {"x_over_D": 5.0, "y_over_D": 1.0},
                ],
            }
        },
    )

    model_id: str = Field(
        ...,
        description="Registered model identifier.",
        examples=["br1_combined"],
    )
    coordinates: List[CoordinatePair] = Field(
        ...,
        description="List of (x/D, y/D) coordinate pairs to predict at.",
        min_length=1,
    )


class IRPredictionPoint(BaseModel):
    """One predicted effectiveness value with its input coordinates."""

    x_over_D:            float
    y_over_D:            float
    eta_predicted:       float = Field(..., description="Predicted film-cooling effectiveness η")


class IRPredictionResponse(BaseModel):
    """Response body for POST /prediction/ir-effectiveness."""

    model_id:              str
    blowing_ratio:         int
    architecture:          str
    n_points:              int
    coordinate_units:      str = "dimensionless (x/D, y/D)"
    output_units:          str = "dimensionless (effectiveness η)"
    predictions:           List[IRPredictionPoint]
    is_val_selected:       bool
    scientific_note:       str
    extrapolation_warning: Optional[str] = Field(
        default=None,
        description=(
            "Present when one or more query points fall outside the "
            "training domain bounding box.  Extrapolated predictions "
            "may be unreliable."
        ),
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)
