"""
Prediction API — IR Film-Cooling Effectiveness.

Endpoints:
  POST /api/v1/prediction/ir-effectiveness   — predict η for coordinate lists
  GET  /api/v1/prediction/models             — list available models + metadata

Security:
  Checkpoint paths are resolved from a fixed internal registry.
  No user-supplied filesystem paths are accepted.

Scientific note:
  Results are data-driven interpolations, not physically validated predictions.
  PDE loss is disabled (D_eff unconfirmed).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List

import numpy as np
from fastapi import APIRouter, HTTPException, status

from app.models.schemas import (
    InfoResponse,
    IRPredictionRequest,
    IRPredictionResponse,
    IRPredictionPoint,
)
from app.prediction.ir_inference import (
    get_inference_service,
    list_model_ids,
    get_spec,
    MAX_BATCH_SIZE,
)

logger = logging.getLogger(__name__)
router = APIRouter()

# ── POST /ir-effectiveness ─────────────────────────────────────────────────────

@router.post(
    "/ir-effectiveness",
    response_model=IRPredictionResponse,
    summary="Predict film-cooling effectiveness η",
    description=(
        "Accepts a list of (x/D, y/D) coordinate pairs and returns predicted "
        "film-cooling effectiveness η for each point using the specified trained model.\n\n"
        "**Available model IDs:** `br1_combined`, `br1_fourier`, `br2_fourier`\n\n"
        "**Scientific note:** These are data-driven interpolators.  "
        "Low test error does not constitute physical validation.  "
        "PDE loss was disabled (D_eff unconfirmed).\n\n"
        f"**Maximum batch size:** {MAX_BATCH_SIZE:,} coordinate pairs."
    ),
)
async def predict_ir_effectiveness(
    request: IRPredictionRequest,
) -> IRPredictionResponse:
    # ── 1. Validate model ID ──────────────────────────────────────────────────
    model_id = request.model_id.strip().lower()
    if model_id not in list_model_ids():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": f"Unknown model_id '{request.model_id}'.",
                "available_model_ids": sorted(list_model_ids()),
            },
        )

    # ── 2. Validate coordinate count ──────────────────────────────────────────
    n_coords = len(request.coordinates)
    if n_coords == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "coordinates list must not be empty."},
        )
    if n_coords > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": f"Batch size {n_coords} exceeds maximum {MAX_BATCH_SIZE}.",
                "hint": f"Split your request into batches of ≤ {MAX_BATCH_SIZE} points.",
            },
        )

    # ── 3. Extract arrays ─────────────────────────────────────────────────────
    x_D = np.array([c.x_over_D for c in request.coordinates], dtype=np.float64)
    y_D = np.array([c.y_over_D for c in request.coordinates], dtype=np.float64)

    # Validate finite inputs
    n_bad = int(np.sum(~np.isfinite(x_D)) + np.sum(~np.isfinite(y_D)))
    if n_bad > 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": f"{n_bad} non-finite coordinate value(s) in request."},
        )

    # ── 4. Run inference ──────────────────────────────────────────────────────
    svc = get_inference_service(device="cpu")
    try:
        eta_pred, extrap_warning = svc.predict(model_id, x_D, y_D)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": str(exc)},
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": str(exc)},
        )

    # ── 5. Build response ─────────────────────────────────────────────────────
    spec = get_spec(model_id)
    points: List[IRPredictionPoint] = [
        IRPredictionPoint(
            x_over_D=float(x_D[i]),
            y_over_D=float(y_D[i]),
            eta_predicted=float(eta_pred[i]),
        )
        for i in range(len(eta_pred))
    ]

    return IRPredictionResponse(
        model_id=model_id,
        blowing_ratio=spec.blowing_ratio,
        architecture=spec.architecture,
        n_points=len(points),
        predictions=points,
        is_val_selected=spec.is_val_selected,
        scientific_note=spec.scientific_note,
        extrapolation_warning=extrap_warning,
        metadata={
            "experiment_id":  spec.experiment_id,
            "best_epoch":     spec.best_epoch,
            "val_loss":       spec.val_loss,
            "test_mae":       spec.test_mae,
            "test_rmse":      spec.test_rmse,
            "test_r2":        spec.test_r2,
            "checkpoint_type": spec.checkpoint_type,
            "is_fourier":     spec.is_fourier,
            "pde_disabled":   True,
            "bc_disabled":    True,
        },
    )


# ── GET /models ────────────────────────────────────────────────────────────────

@router.get(
    "/models",
    response_model=InfoResponse,
    summary="List available IR effectiveness models",
    description=(
        "Returns the registry of trained IR effectiveness models with their "
        "architecture, training metadata, test metrics, and known limitations."
    ),
)
async def list_available_models() -> InfoResponse:
    models: Dict[str, Any] = {}
    for mid in list_model_ids():
        spec = get_spec(mid)
        models[mid] = {
            "model_id":        mid,
            "blowing_ratio":   spec.blowing_ratio,
            "architecture":    spec.architecture,
            "experiment_id":   spec.experiment_id,
            "checkpoint_type": spec.checkpoint_type,
            "is_val_selected": spec.is_val_selected,
            "is_fourier":      spec.is_fourier,
            "best_epoch":      spec.best_epoch,
            "n_parameters":    spec.n_parameters,
            "metrics": {
                "val_loss":  spec.val_loss,
                "test_mae":  spec.test_mae,
                "test_rmse": spec.test_rmse,
                "test_r2":   spec.test_r2,
            },
            "training_domain": {
                "x_D_min": spec.train_xD_min,
                "x_D_max": spec.train_xD_max,
                "y_D_min": spec.train_yD_min,
                "y_D_max": spec.train_yD_max,
                "note": (
                    "Query coordinates outside this bounding box will trigger "
                    "an extrapolation_warning in the prediction response."
                ),
            },
            "scientific_note": spec.scientific_note,
            "known_limitations": [
                "Data-driven interpolator — not physically validated.",
                "PDE loss disabled (D_eff unconfirmed — hole diameter D and "
                "mainstream velocity U not in data files).",
                "Trained on flat-plate 3-hole film-cooling geometry only.",
                "η < 0 observations are possible (physically plausible).",
                "Coordinate input is dimensionless (x/D, y/D); "
                "D in mm is unknown so physical (mm) coordinates cannot be used.",
            ],
        }
    return InfoResponse(
        message=f"{len(models)} IR effectiveness model(s) available.",
        data={"models": models},
    )


# ── GET /run (legacy stub — kept for backward compatibility) ──────────────────

@router.post(
    "/run",
    response_model=InfoResponse,
    summary="[Deprecated] Generic PINN inference",
    description=(
        "Deprecated placeholder. Use POST /prediction/ir-effectiveness instead."
    ),
    deprecated=True,
)
async def run_prediction() -> InfoResponse:
    return InfoResponse(
        message="This endpoint is deprecated. Use POST /api/v1/prediction/ir-effectiveness.",
        data={"redirect": "/api/v1/prediction/ir-effectiveness"},
    )
