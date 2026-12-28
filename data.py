"""
Data ingestion API endpoints.

POST /api/v1/data/ingest   – trigger the ingestion pipeline for one or all datasets
GET  /api/v1/data/summary  – return the latest generated report
GET  /api/v1/data/{dataset_id}/metadata – return the stored metadata.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from app.core.config import get_settings
from app.models.schemas import InfoResponse

logger = logging.getLogger(__name__)
router = APIRouter()

# Default dataset paths — overridden via POST body or environment
_DEFAULT_PATHS = {
    "ls94":       r"C:\Users\tharshini\Downloads\LS94_database_REV260302",
    "ir_data":    r"C:\Users\tharshini\Downloads\IR_data",
    "eee_hpt":    r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results",
    "eee_files":  r"C:\Users\tharshini\Downloads\EEE_Files\EEE_Files",
}

_METADATA_BASE = Path(__file__).parent.parent.parent / "data" / "datasets"
_REPORT_PATH   = _METADATA_BASE.parent / "ingestion_report.md"
_GAP_ANALYSIS_DIR = _METADATA_BASE.parent / "gap_analysis"


class IngestRequest(BaseModel):
    """Optional body for POST /data/ingest."""
    dataset_ids: Optional[list[str]] = None
    """Restrict to specific datasets. If None, all four are processed."""
    ls94_path:       Optional[str] = None
    ir_data_path:    Optional[str] = None
    eee_hpt_path:    Optional[str] = None
    eee_files_path:  Optional[str] = None


@router.post(
    "/ingest",
    response_model=InfoResponse,
    summary="Run dataset ingestion pipeline",
    description=(
        "Loads, validates, preprocesses and writes metadata for the AeroTwin datasets. "
        "Uses default paths unless overridden in the request body."
    ),
)
async def ingest_datasets(body: IngestRequest = None) -> InfoResponse:
    from app.data.ingestion_pipeline import DatasetPaths, run_ingestion

    if body is None:
        body = IngestRequest()

    paths = DatasetPaths(
        ls94      = body.ls94_path       or _DEFAULT_PATHS["ls94"],
        ir_data   = body.ir_data_path    or _DEFAULT_PATHS["ir_data"],
        eee_hpt   = body.eee_hpt_path    or _DEFAULT_PATHS["eee_hpt"],
        eee_files = body.eee_files_path  or _DEFAULT_PATHS["eee_files"],
    )

    # Filter to requested datasets only
    if body.dataset_ids:
        allowed = set(body.dataset_ids)
        if not allowed <= {"ls94", "ir_data", "eee_hpt", "eee_files"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown dataset_id(s): {allowed - {'ls94','ir_data','eee_hpt','eee_files'}}",
            )
        if "ls94"      not in allowed:  paths.ls94      = ""
        if "ir_data"   not in allowed:  paths.ir_data   = ""
        if "eee_hpt"   not in allowed:  paths.eee_hpt   = ""
        if "eee_files" not in allowed:  paths.eee_files = ""

    try:
        result = run_ingestion(
            paths,
            preprocess=True,
            write_metadata_files=True,
            report_path=str(_REPORT_PATH),
        )
    except Exception as exc:
        logger.exception("Ingestion pipeline failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        )

    summary = {
        ds_id: {
            "records": len(recs),
            "total_rows": sum(len(r.data) for r in recs),
        }
        for ds_id, recs in result.records.items()
    }

    return InfoResponse(
        message="Ingestion pipeline completed successfully.",
        data={"summary": summary, "report_path": str(result.report_path)},
    )


@router.get(
    "/summary",
    response_model=InfoResponse,
    summary="Get latest ingestion report",
    description="Returns the Markdown summary report from the last ingestion run.",
)
async def get_summary() -> InfoResponse:
    if not _REPORT_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No ingestion report found. Run POST /data/ingest first.",
        )
    report_text = _REPORT_PATH.read_text(encoding="utf-8")
    return InfoResponse(message="Latest ingestion report.", data={"report": report_text})


@router.get(
    "/{dataset_id}/metadata",
    response_model=InfoResponse,
    summary="Get dataset metadata",
    description="Returns the metadata.json for a specific dataset.",
)
async def get_metadata(dataset_id: str) -> InfoResponse:
    meta_path = _METADATA_BASE / dataset_id / "metadata.json"
    if not meta_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No metadata found for dataset '{dataset_id}'. "
                "Run POST /data/ingest first."
            ),
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return InfoResponse(
        message=f"Metadata for dataset '{dataset_id}'.",
        data=metadata,
    )


@router.get(
    "/gap-analysis/report",
    response_model=InfoResponse,
    summary="Get dataset gap analysis report",
    description="Returns the full Markdown gap analysis report (dataset_gap_analysis.md).",
)
async def get_gap_analysis_report() -> InfoResponse:
    report_path = _GAP_ANALYSIS_DIR / "dataset_gap_analysis.md"
    if not report_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Gap analysis report not found.",
        )
    return InfoResponse(
        message="Dataset gap analysis report.",
        data={"report": report_path.read_text(encoding="utf-8")},
    )


@router.get(
    "/gap-analysis/metadata",
    response_model=InfoResponse,
    summary="Get machine-readable dataset metadata",
    description="Returns the structured dataset_metadata.json from the gap analysis.",
)
async def get_gap_analysis_metadata() -> InfoResponse:
    meta_path = _GAP_ANALYSIS_DIR / "dataset_metadata.json"
    if not meta_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Gap analysis metadata not found.",
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return InfoResponse(
        message="Structured dataset metadata from gap analysis.",
        data=metadata,
    )
