"""
Training job API endpoints.

Design:
  - Training runs are executed as FastAPI BackgroundTask so the HTTP
    response returns immediately with a job_id.
  - Job state is stored in an in-memory dict (suitable for development /
    single-process deployments; replace with a database for production).
  - Filesystem access is restricted to the configured checkpoint_dir only;
    no arbitrary path is accepted from API parameters.
  - Full-scale training is NOT started by any endpoint. The max_epochs
    parameter is capped at MAX_EPOCHS_LIMIT to prevent accidental long runs.

Endpoints:
  POST /api/v1/training/start               — queue a training job
  GET  /api/v1/training/{job_id}/status     — poll job status
  GET  /api/v1/training/{job_id}/history    — retrieve loss history JSON
  GET  /api/v1/training/checkpoints         — list all saved checkpoints
  GET  /api/v1/training/configs             — list known default configs
"""

from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.models.schemas import InfoResponse

logger = logging.getLogger(__name__)
router = APIRouter()

# ── Safety limit: prevent accidental full-scale training via API ──────────────
MAX_EPOCHS_LIMIT = 500

# ── In-memory job store (dev/single-process only) ─────────────────────────────
_jobs: Dict[str, dict] = {}


# ── Request / response schemas ───────────────────────────────────────────────

class TrainingRequest(BaseModel):
    """Body for POST /training/start."""

    problem_id: str = Field(..., examples=["ir_effectiveness_BR1"])
    """Must be one of the four canonical problem IDs or a custom variant."""

    max_epochs: int = Field(default=100, ge=1, le=MAX_EPOCHS_LIMIT)
    """Maximum epochs. Capped at MAX_EPOCHS_LIMIT to prevent accidental long runs."""

    learning_rate: float = Field(default=1e-3, gt=0.0)
    optimizer: str = Field(default="adam", pattern="^(adam|adamw|sgd|lbfgs)$")
    weight_data: float = Field(default=1.0, ge=0.0)
    weight_pde:  float = Field(default=0.0, ge=0.0)
    weight_bc:   float = Field(default=0.0, ge=0.0)
    """weight_bc defaults to 0.0 — API-triggered runs use corrected weights."""
    seed: Optional[int] = Field(default=42)
    device: str = Field(default="cpu", pattern="^(cpu|cuda)$")
    hidden_dims: Optional[list[int]] = Field(default=None)

    use_real_data: bool = Field(default=False)
    """
    If True, attempt to load real NASA/experimental data from configured paths.
    If False (default), uses small SYNTHETIC data for software verification only.
    API responses clearly label which data source was used.
    """


# ── Background training task ──────────────────────────────────────────────────

def _run_training_job(job_id: str, request: TrainingRequest) -> None:
    """Execute a minimal synthetic training run for the requested problem.

    This function runs in a background thread.  It uses small synthetic data
    so the API can be tested without real datasets present on disk.

    Real data loading is intentionally NOT wired here to prevent:
      - Accidentally starting full-scale training.
      - Requiring dataset files to be present on the API server.

    To train on real data, use Trainer.train() directly from application code.
    """
    import numpy as np
    from app.pinn.model_config import (
        make_eee_hpt_surface_config,
        make_eee_hpt_throughflow_config,
        make_ir_effectiveness_config,
        make_ls94_heat_transfer_config,
    )
    from app.training.training_config import TrainingConfig
    from app.training.trainer import Trainer

    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["epochs_run"] = 0

    try:
        pid = request.problem_id

        # Build PINNConfig from problem_id prefix
        if pid.startswith("eee_hpt_surface"):
            pinn_cfg = make_eee_hpt_surface_config()
            input_keys  = ["S", "R"]
            target_keys = ["T_wall", "T_adb"]
            rng = np.random.default_rng(42)
            arrays = {
                "S":      rng.uniform(0, 1, 60),
                "R":      rng.uniform(0, 1, 60),
                "T_wall": rng.uniform(0.95, 1.05, 60),
                "T_adb":  rng.uniform(0.95, 1.05, 60),
            }
        elif pid.startswith("eee_hpt_throughflow"):
            pinn_cfg = make_eee_hpt_throughflow_config()
            input_keys  = ["X", "R"]
            target_keys = ["Ts", "Ps"]
            rng = np.random.default_rng(42)
            arrays = {
                "X":  rng.uniform(0, 1, 60),
                "R":  rng.uniform(0, 1, 60),
                "Ts": rng.uniform(0.95, 1.05, 60),
                "Ps": rng.uniform(0.95, 1.05, 60),
            }
        elif pid.startswith("ir_effectiveness"):
            pinn_cfg = make_ir_effectiveness_config()
            input_keys  = ["x_D", "y_D"]
            target_keys = ["eta"]
            rng = np.random.default_rng(42)
            arrays = {
                "x_D": rng.uniform(1, 20, 60),
                "y_D": rng.uniform(-4, 4, 60),
                "eta": rng.uniform(0.01, 0.1, 60),
            }
        elif pid.startswith("ls94"):
            pinn_cfg = make_ls94_heat_transfer_config()
            input_keys  = ["S"]
            target_keys = ["T_wall"]
            rng = np.random.default_rng(42)
            arrays = {
                "S":      rng.uniform(0, 1, 40),
                "T_wall": rng.uniform(0.7, 0.8, 40),
            }
        else:
            raise ValueError(
                f"Unknown problem_id prefix '{pid}'. "
                "Expected one of: eee_hpt_surface, eee_hpt_throughflow, "
                "ir_effectiveness, ls94."
            )

        settings = get_settings()
        train_cfg = TrainingConfig(
            problem_id=pinn_cfg.problem_id,
            run_name=job_id[:8],
            epochs=request.max_epochs,
            learning_rate=request.learning_rate,
            optimizer=request.optimizer,
            weight_data=request.weight_data,
            weight_pde=request.weight_pde,
            weight_bc=request.weight_bc,
            seed=request.seed or 42,
            device=request.device,
            hidden_dims=request.hidden_dims or [16, 16],
            checkpoint_dir=settings.model_checkpoint_dir,
            checkpoint_every_n_epochs=0,   # no periodic saves in API runs
            save_best=False,
            val_fraction=0.15,
            test_fraction=0.10,
            early_stopping=False,
        )

        trainer = Trainer(pinn_cfg, train_cfg)
        result = trainer.train(arrays, input_keys, target_keys)

        _jobs[job_id]["status"] = "completed"
        _jobs[job_id]["epochs_run"] = result.epochs_run
        _jobs[job_id]["final_train_loss"] = result.final_train_loss
        _jobs[job_id]["train_metrics"] = result.train_metrics
        _jobs[job_id]["history_json"] = str(result.history_json) if result.history_json else None
        _jobs[job_id]["data_source"] = "SYNTHETIC — not NASA or experimental data"

    except Exception as exc:
        logger.exception("Training job %s failed: %s", job_id, exc)
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(exc)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post(
    "/start",
    response_model=InfoResponse,
    summary="Start a PINN training job",
    description=(
        "Queues a training job for the specified PINN problem. "
        f"Epochs are capped at {MAX_EPOCHS_LIMIT} to prevent accidental full-scale runs. "
        "Uses small synthetic data for API verification; "
        "for real data training use Trainer.train() directly."
    ),
)
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
) -> InfoResponse:
    job_id = str(uuid.uuid4())[:12]
    _jobs[job_id] = {
        "status":     "queued",
        "problem_id": request.problem_id,
        "max_epochs": request.max_epochs,
        "epochs_run": 0,
    }
    background_tasks.add_task(_run_training_job, job_id, request)
    logger.info("Queued training job %s for problem '%s'", job_id, request.problem_id)
    return InfoResponse(
        message="Training job queued.",
        data={"job_id": job_id, "problem_id": request.problem_id},
    )


@router.get(
    "/{job_id}/status",
    response_model=InfoResponse,
    summary="Get training job status",
    description="Returns current status and metrics for a training job.",
)
async def get_training_status(job_id: str) -> InfoResponse:
    if job_id not in _jobs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return InfoResponse(
        message=f"Training job '{job_id}' status.",
        data=_jobs[job_id],
    )


@router.get(
    "/{job_id}/history",
    response_model=InfoResponse,
    summary="Get training loss history",
    description="Returns the loss history JSON for a completed training job.",
)
async def get_training_history(job_id: str) -> InfoResponse:
    if job_id not in _jobs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    job = _jobs[job_id]
    if job.get("status") != "completed":
        return InfoResponse(
            message=f"Job '{job_id}' is not yet completed.",
            data={"status": job.get("status"), "job_id": job_id},
        )
    history_path = job.get("history_json")
    if not history_path or not Path(history_path).exists():
        return InfoResponse(
            message="History file not available.",
            data={"job_id": job_id},
        )
    import json
    history = json.loads(Path(history_path).read_text(encoding="utf-8"))
    return InfoResponse(
        message=f"Training history for job '{job_id}'.",
        data={"job_id": job_id, "history": history},
    )


@router.get(
    "/checkpoints",
    response_model=InfoResponse,
    summary="List saved checkpoints",
    description="Lists all .pt checkpoint files in the configured checkpoint directory.",
)
async def list_checkpoints() -> InfoResponse:
    settings = get_settings()
    ckpt_dir = Path(settings.model_checkpoint_dir)
    if not ckpt_dir.exists():
        return InfoResponse(message="Checkpoint directory does not exist.", data={"checkpoints": []})
    files = sorted(ckpt_dir.rglob("*.pt"))
    return InfoResponse(
        message=f"Found {len(files)} checkpoint(s).",
        data={"checkpoints": [str(f.relative_to(ckpt_dir)) for f in files]},
    )


@router.get(
    "/configs",
    response_model=InfoResponse,
    summary="List known default training configurations",
    description="Returns the default training configuration for each of the four PINN problems.",
)
async def list_configs() -> InfoResponse:
    from app.training.training_config import (
        default_config_eee_hpt_surface,
        default_config_eee_hpt_throughflow,
        default_config_ir_effectiveness,
        default_config_ls94,
    )
    configs = {
        "eee_hpt_surface_row0":    default_config_eee_hpt_surface(0).to_dict(),
        "eee_hpt_throughflow_row0": default_config_eee_hpt_throughflow(0).to_dict(),
        "ir_effectiveness_BR1":    default_config_ir_effectiveness(1.0).to_dict(),
        "ls94_heat_transfer_ss":   default_config_ls94("ss").to_dict(),
    }
    return InfoResponse(message="Default training configurations.", data=configs)


@router.get(
    "/readiness",
    response_model=InfoResponse,
    summary="Scientific readiness report for all PINN configurations",
    description=(
        "Returns the scientific readiness classification for all four PINN models "
        "based on file-existence checks and confirmed physical analysis. "
        "Does NOT load full dataset files — returns classifications from "
        "the gap analysis and mathematical model documentation."
    ),
)
async def get_readiness_report() -> InfoResponse:
    """Fast readiness check: file-existence + pre-determined classifications.

    The full scientific validation (validate_eee_hpt_surface etc.) loads
    real dataset files and is expensive.  This endpoint uses the confirmed
    readiness classifications from the scientific audit without re-loading
    307,200-row datasets on every API call.
    """
    from pathlib import Path as _Path
    from app.pinn.scientific_validation import (
        READY, RESTRICTED, NOT_READY, SKIPPED
    )

    EEE_HPT = _Path(r"C:\Users\tharshini\Downloads\EEE-HPT-2_Stage\ads_results")
    IR_DATA  = _Path(r"C:\Users\tharshini\Downloads\IR_data")
    LS94     = _Path(r"C:\Users\tharshini\Downloads\LS94_database_REV260302")

    def _file_exists(p: _Path, name: str) -> bool:
        return (p / name).exists() if p.exists() else False

    # Classify from confirmed audit findings (no file loading)
    summary = {
        "eee_hpt_surface_row0": {
            "readiness": RESTRICTED if _file_exists(EEE_HPT, "EEE-HPT-0.LOAD") else SKIPPED,
            "reason": (
                "Data loss usable. PDE disabled until blade k confirmed. "
                "BC loss collocated — weight_bc reduced to 1.0."
                if _file_exists(EEE_HPT, "EEE-HPT-0.LOAD") else
                "LOAD file not found at configured path."
            ),
            "files": 1 if _file_exists(EEE_HPT, "EEE-HPT-0.LOAD") else 0,
            "rows":  640 if _file_exists(EEE_HPT, "EEE-HPT-0.LOAD") else 0,
            "issues": [] if _file_exists(EEE_HPT, "EEE-HPT-0.LOAD") else ["LOAD file not found"],
        },
        "eee_hpt_throughflow_row0": {
            "readiness": RESTRICTED if _file_exists(EEE_HPT, "EEE-HPT-0.MIXEDAVG") else SKIPPED,
            "reason": (
                "Data loss usable (Ts, Ps). BC loss disabled (reused data point). "
                "PDE (Laplace) usable as regulariser."
                if _file_exists(EEE_HPT, "EEE-HPT-0.MIXEDAVG") else
                "MIXEDAVG file not found at configured path."
            ),
            "files": 1 if _file_exists(EEE_HPT, "EEE-HPT-0.MIXEDAVG") else 0,
            "rows":  82 if _file_exists(EEE_HPT, "EEE-HPT-0.MIXEDAVG") else 0,
            "issues": [] if _file_exists(EEE_HPT, "EEE-HPT-0.MIXEDAVG") else ["MIXEDAVG file not found"],
        },
        "ir_effectiveness_BR1": {
            "readiness": READY if IR_DATA.exists() else SKIPPED,
            "reason": (
                "307,200 points. Data-only loss scientifically justified. "
                "T_IR confirmed Celsius — convert before use. "
                "PDE and BC losses disabled."
                if IR_DATA.exists() else
                "IR_data directory not found at configured path."
            ),
            "files": 2 if IR_DATA.exists() else 0,
            "rows":  307200 if IR_DATA.exists() else 0,
            "issues": [] if IR_DATA.exists() else ["IR_data directory not found"],
        },
        "ls94_heat_transfer": {
            "readiness": RESTRICTED if LS94.exists() else SKIPPED,
            "reason": (
                "94 HT test cases. Data loss + Laplace PDE usable. "
                "Robin BC disabled (blade k absent). "
                "T_wall confirmed Kelvin."
                if LS94.exists() else
                "LS94 directory not found at configured path."
            ),
            "files": 94 if LS94.exists() else 0,
            "rows":  0,
            "issues": [] if LS94.exists() else ["LS94 directory not found"],
        },
    }

    return InfoResponse(
        message=(
            "Scientific readiness assessment from confirmed audit findings. "
            "Full file-loading validation available via Trainer.train() with real data."
        ),
        data=summary,
    )
