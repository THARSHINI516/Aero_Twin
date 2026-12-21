"""
IR Effectiveness Inference Service.

Loads trained IR effectiveness model checkpoints and runs inference.
Supports three registered model variants:

  br1_combined  — BR=1, 6×128 tanh, standard (x/D, y/D) inputs.
                  Validation-selected best model for BR=1.
                  Checkpoint: .../BR1_combined_6x128/checkpoints/
                              ir_effectiveness_BR1/best.pt

  br1_fourier   — BR=1, 4×128 tanh + 8-dim Fourier features, z-scored inputs.
                  Best observed test-performance for BR=1 (not val-selected).
                  Checkpoint: .../BR1_fourier/checkpoints/best_fourier.pt

  br2_fourier   — BR=2, 4×128 tanh + 8-dim Fourier features, z-scored inputs.
                  Validation-selected best model for BR=2.
                  Checkpoint: .../BR2_fourier/checkpoints/best_fourier.pt

Security note:
  Checkpoint paths are resolved from a fixed registry.  No user-supplied
  filesystem paths are accepted to prevent arbitrary file loading.

Scientific note:
  These models are data-driven interpolators trained on a 307,200-point
  IR measurement dataset.  Low test error does not constitute physical
  validation.  PDE loss was disabled (D_eff unconfirmed).
  η values < 0 are physically plausible and may occur in predictions.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ── Path constants (relative to backend root) ─────────────────────────────────
_OPT_DIR = Path("experiments/ir_optimization")

# Maximum allowed points per prediction request
MAX_BATCH_SIZE: int = 50_000

# Fixed random seed used when building Fourier projection matrix
_FOURIER_SEED: int = 123


# ── Model registry ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class IRModelSpec:
    """Immutable specification for one registered IR model."""

    model_id:          str
    blowing_ratio:     int              # 1 or 2
    architecture:      str
    hidden_dims:       Tuple[int, ...]
    activation:        str
    is_fourier:        bool
    fourier_dim:       int
    normalise_inputs:  bool
    checkpoint_path:   Path
    checkpoint_type:   str
    experiment_id:     str
    best_epoch:        int
    val_loss:          float
    test_mae:          float
    test_rmse:         float
    test_r2:           float
    is_val_selected:   bool
    n_parameters:      int
    scientific_note:   str
    # Training domain bounds — confirmed from training split
    train_xD_min:      float = 1.763
    train_xD_max:      float = 8.150
    train_yD_min:      float = -4.486
    train_yD_max:      float = 4.482


_REGISTRY: Dict[str, IRModelSpec] = {
    "br1_combined": IRModelSpec(
        model_id="br1_combined",
        blowing_ratio=1,
        architecture="6×128 tanh — standard (x/D, y/D) inputs",
        hidden_dims=(128,)*6,
        activation="tanh",
        is_fourier=False,
        fourier_dim=0,
        normalise_inputs=False,
        checkpoint_path=_OPT_DIR / "BR1_combined_6x128" / "checkpoints" /
                         "ir_effectiveness_BR1" / "best.pt",
        checkpoint_type="best",
        experiment_id="BR1_combined_6x128",
        best_epoch=400,
        val_loss=0.00011861,
        test_mae=0.013268,
        test_rmse=0.018045,
        test_r2=0.5699,
        is_val_selected=True,
        n_parameters=83_073,
        scientific_note=(
            "Validation-selected best model for BR=1.  Data-only training "
            "(PDE disabled — D_eff unconfirmed).  Not scientifically validated."
        ),
    ),
    "br1_fourier": IRModelSpec(
        model_id="br1_fourier",
        blowing_ratio=1,
        architecture="4×128 tanh — 18-D Fourier-encoded z-scored inputs",
        hidden_dims=(128,)*4,
        activation="tanh",
        is_fourier=True,
        fourier_dim=8,
        normalise_inputs=True,
        checkpoint_path=_OPT_DIR / "BR1_fourier" / "checkpoints" / "best_fourier_v2.pt",
        checkpoint_type="best_fourier",
        experiment_id="BR1_fourier",
        best_epoch=225,
        val_loss=0.00013067,
        test_mae=0.010715,
        test_rmse=0.013836,
        test_r2=0.7472,
        is_val_selected=False,
        n_parameters=52_097,
        scientific_note=(
            "Best observed test-performance for BR=1 — NOT validation-selected.  "
            "Validation and test distributions differ (val-to-test block mismatch). "
            "PDE disabled.  Not scientifically validated."
        ),
    ),
    "br2_fourier": IRModelSpec(
        model_id="br2_fourier",
        blowing_ratio=2,
        architecture="4×128 tanh — 18-D Fourier-encoded z-scored inputs",
        hidden_dims=(128,)*4,
        activation="tanh",
        is_fourier=True,
        fourier_dim=8,
        normalise_inputs=True,
        checkpoint_path=_OPT_DIR / "BR2_fourier" / "checkpoints" / "best_fourier_v2.pt",
        checkpoint_type="best_fourier",
        experiment_id="BR2_fourier",
        best_epoch=375,
        val_loss=0.00010920,
        test_mae=0.013146,
        test_rmse=0.018431,
        test_r2=0.3234,
        is_val_selected=True,
        n_parameters=52_097,
        scientific_note=(
            "Validation-selected best model for BR=2.  Data-only training "
            "(PDE disabled — D_eff unconfirmed).  Not scientifically validated."
        ),
    ),
}


def list_model_ids() -> List[str]:
    """Return all registered model IDs."""
    return list(_REGISTRY)


def get_spec(model_id: str) -> IRModelSpec:
    """Return the IRModelSpec for model_id.

    Raises:
        KeyError: If model_id is not registered.
    """
    if model_id not in _REGISTRY:
        raise KeyError(
            f"Unknown model_id '{model_id}'. "
            f"Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[model_id]


# ── Fourier feature encoding ──────────────────────────────────────────────────

def _fourier_matrix(fourier_dim: int) -> np.ndarray:
    """Return the fixed (fourier_dim, 2) random projection matrix.

    Uses seed _FOURIER_SEED to match the training encoding exactly.
    """
    rng = np.random.default_rng(_FOURIER_SEED)
    return rng.normal(0.0, 1.0, size=(fourier_dim, 2))


def apply_fourier_encoding(
    X: np.ndarray,
    fourier_dim: int,
) -> np.ndarray:
    """Encode (N, 2) coordinates into (N, 2 + 2*fourier_dim) features.

    Matches the encoding in app/experiments/ir_optimization.py::fourier_encode().

    Args:
        X:          (N, 2) array of [x/D, y/D] coordinates.
        fourier_dim: Number of random projection dimensions.

    Returns:
        (N, 2 + 2*fourier_dim) encoded feature array.
    """
    B = _fourier_matrix(fourier_dim)   # (fourier_dim, 2)
    proj = X @ B.T                      # (N, fourier_dim)
    return np.column_stack([X, np.sin(proj), np.cos(proj)])


# ── Normalisation helpers ──────────────────────────────────────────────────────

@dataclass
class NormStats:
    """Per-feature mean and std for z-score normalisation."""
    mean: np.ndarray
    std:  np.ndarray

    def apply(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / np.maximum(self.std, 1e-8)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


# ── Domain validation ─────────────────────────────────────────────────────────

def _check_domain(
    x_D: np.ndarray,
    y_D: np.ndarray,
    spec: "IRModelSpec",
) -> Optional[str]:
    """Check whether query coordinates fall within the training domain.

    Returns None if all points are inside the training bounding box, otherwise
    returns a human-readable warning string.  The check is intentionally
    non-blocking: out-of-domain predictions are allowed but flagged so the
    caller can surface the warning to the user.

    Domain bounds come from ``spec.train_xD_min/max`` and
    ``spec.train_yD_min/max``, which are confirmed from the spatial block
    split used during training.

    Args:
        x_D:  (N,) streamwise coordinates.
        y_D:  (N,) spanwise coordinates.
        spec: IRModelSpec containing training domain bounds.

    Returns:
        ``None`` if every point is inside the domain, otherwise a warning
        string of the form
        "K of N points are outside the training domain …".
    """
    outside_x = (x_D < spec.train_xD_min) | (x_D > spec.train_xD_max)
    outside_y = (y_D < spec.train_yD_min) | (y_D > spec.train_yD_max)
    outside   = outside_x | outside_y
    n_out     = int(outside.sum())
    if n_out == 0:
        return None

    n_total = len(x_D)
    return (
        f"{n_out} of {n_total} point(s) are outside the training domain "
        f"(x/D ∈ [{spec.train_xD_min}, {spec.train_xD_max}], "
        f"y/D ∈ [{spec.train_yD_min}, {spec.train_yD_max}]).  "
        "Extrapolated predictions may be unreliable."
    )


# ── Loaded model container ────────────────────────────────────────────────────

@dataclass
class LoadedIRModel:
    """A loaded, ready-to-use IR effectiveness model.

    Attributes:
        spec:         Immutable model specification.
        model:        PyTorch nn.Module on the target device.
        norm_stats:   Z-score normalisation params (None for non-normalised models).
        device:       Target device string.
    """
    spec:        IRModelSpec
    model:       nn.Module
    norm_stats:  Optional[NormStats]
    device:      str

    def predict(
        self,
        x_D: np.ndarray,
        y_D: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[str]]:
        """Run inference for a batch of (x/D, y/D) coordinates.

        Args:
            x_D: (N,) streamwise coordinates (dimensionless).
            y_D: (N,) spanwise coordinates (dimensionless).

        Returns:
            Tuple of:
              - (N,) array of predicted film-cooling effectiveness η.
              - Optional extrapolation warning string (None if all in-domain).

        Raises:
            ValueError: If inputs are invalid or predictions are non-finite.
        """
        N = len(x_D)
        if N == 0:
            return np.array([], dtype=np.float32), None
        if len(y_D) != N:
            raise ValueError(
                f"x_D length {N} does not match y_D length {len(y_D)}."
            )
        if N > MAX_BATCH_SIZE:
            raise ValueError(
                f"Batch size {N} exceeds maximum {MAX_BATCH_SIZE}."
            )

        # Domain check (non-blocking: return warning, don't reject)
        extrap_warning = _check_domain(x_D, y_D, self.spec)

        X = np.column_stack([x_D.astype(np.float64),
                             y_D.astype(np.float64)])

        # Apply Fourier encoding before normalisation (matches training order)
        if self.spec.is_fourier:
            X = apply_fourier_encoding(X, self.spec.fourier_dim)

        # Apply z-score normalisation (on the full feature vector)
        if self.norm_stats is not None:
            X = self.norm_stats.apply(X)

        # Tensor inference — dispatch per model type
        self.model.eval()
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32, device=self.device)
            if self.spec.is_fourier:
                raw = self.model(t)
            else:
                raw = self.model(t[:, 0:1], t[:, 1:2])
            pred = raw.squeeze(1).cpu().numpy()

        # Finite check
        n_non_finite = int(np.sum(~np.isfinite(pred)))
        if n_non_finite > 0:
            raise ValueError(
                f"Inference produced {n_non_finite} non-finite prediction(s). "
                "Check input coordinate ranges."
            )
        return pred, extrap_warning


# ── Inference service ─────────────────────────────────────────────────────────

class IRInferenceService:
    """Loads and caches IR effectiveness models by model_id.

    Usage:
        svc = IRInferenceService()
        model = svc.load("br1_combined")
        eta = model.predict(x_D, y_D)
    """

    def __init__(self, device: str = "cpu") -> None:
        self._device  = _resolve_device(device)
        self._cache:  Dict[str, LoadedIRModel] = {}

    def load(
        self,
        model_id: str,
        force_reload: bool = False,
    ) -> LoadedIRModel:
        """Load model by ID, returning a cached instance if already loaded.

        Args:
            model_id:     One of the registered model IDs.
            force_reload: If True, discard any cached instance and reload.

        Returns:
            LoadedIRModel ready for inference.

        Raises:
            KeyError:          If model_id is not registered.
            FileNotFoundError: If the checkpoint file is missing.
            RuntimeError:      If the checkpoint cannot be loaded.
        """
        if not force_reload and model_id in self._cache:
            logger.debug("Returning cached model '%s'", model_id)
            return self._cache[model_id]

        spec = get_spec(model_id)
        loaded = _load_from_spec(spec, self._device)
        self._cache[model_id] = loaded
        logger.info(
            "Loaded model '%s' (arch=%s, device=%s, epoch=%d, val=%.6f)",
            model_id, spec.architecture, self._device,
            spec.best_epoch, spec.val_loss,
        )
        return loaded

    def predict(
        self,
        model_id: str,
        x_D: np.ndarray,
        y_D: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[str]]:
        """Load (if necessary) and run inference.

        Returns:
            (predictions, extrapolation_warning_or_None)
        """
        model = self.load(model_id)
        return model.predict(x_D, y_D)

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._cache

    def unload(self, model_id: str) -> None:
        """Remove a model from the cache to free memory."""
        self._cache.pop(model_id, None)


# ── Module-level singleton ────────────────────────────────────────────────────

_global_service: Optional[IRInferenceService] = None


def get_inference_service(device: str = "cpu") -> IRInferenceService:
    """Return or create the module-level singleton inference service."""
    global _global_service
    if _global_service is None:
        _global_service = IRInferenceService(device=device)
    return _global_service


# ── Private helpers ───────────────────────────────────────────────────────────

def _resolve_device(requested: str) -> str:
    """Return 'cuda' if requested and available, else 'cpu'."""
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning(
            "CUDA requested but not available; falling back to CPU."
        )
        return "cpu"
    return requested


def _load_from_spec(spec: IRModelSpec, device: str) -> LoadedIRModel:
    """Load a model from its IRModelSpec.

    Raises:
        FileNotFoundError: If checkpoint path does not exist.
        RuntimeError:      If the state_dict cannot be applied.
    """
    ck_path = spec.checkpoint_path
    if not ck_path.exists():
        raise FileNotFoundError(
            f"Checkpoint for model '{spec.model_id}' not found: {ck_path}. "
            "Run the corresponding training experiment to generate it."
        )

    try:
        payload = torch.load(ck_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{ck_path}': {exc}"
        ) from exc

    # Build the network
    if spec.is_fourier:
        # Fourier models use a plain FullyConnectedNet with input_dim=18
        from app.pinn.architecture import FullyConnectedNet, NetworkConfig
        net_cfg = NetworkConfig(
            input_dim=payload.get("input_dim", 2 + 2 * spec.fourier_dim),
            output_dim=1,
            hidden_dims=list(spec.hidden_dims),
            activation=spec.activation,
            device=device,
            problem_id=spec.model_id,
        )
        model = FullyConnectedNet(net_cfg)
    else:
        # Standard IREffectivenessNet (input_dim=2)
        from app.pinn.model_config import make_ir_effectiveness_config
        from app.pinn.model_factory import build_model
        pinn_cfg = make_ir_effectiveness_config(
            blowing_ratio=float(spec.blowing_ratio)
        )
        model = build_model(
            pinn_cfg,
            hidden_dims=list(spec.hidden_dims),
            activation=spec.activation,
            device=device,
        )

    # Load weights
    try:
        model.load_state_dict(payload["state_dict"])
    except Exception as exc:
        raise RuntimeError(
            f"State-dict mismatch for model '{spec.model_id}': {exc}"
        ) from exc

    model.to(device)
    model.eval()

    # Restore normalisation stats if present
    norm_stats: Optional[NormStats] = None
    if spec.normalise_inputs:
        # For Fourier models the norm stats must be reconstructed from the
        # training split, since they were applied AFTER Fourier encoding.
        # They are stored in the checkpoint if available, or reconstructed
        # from the saved split metadata.
        if "norm_mean" in payload and "norm_std" in payload:
            norm_stats = NormStats(
                mean=np.array(payload["norm_mean"], dtype=np.float64),
                std=np.array(payload["norm_std"],  dtype=np.float64),
            )
        else:
            # Reconstruct from saved split + data (expensive; cached after first load)
            norm_stats = _reconstruct_norm_stats(spec)

    return LoadedIRModel(
        spec=spec, model=model, norm_stats=norm_stats, device=device
    )


def _reconstruct_norm_stats(spec: IRModelSpec) -> NormStats:
    """Reconstruct z-score normalisation statistics from the training split.

    The Fourier models were trained with z-score normalisation applied to
    the Fourier-encoded features.  The normalisation statistics are computed
    from the TRAINING split of the original IR dataset using the same seed
    and block configuration used during training.

    This function recomputes them deterministically; it only needs to run
    once per server lifetime (cached by IRInferenceService).
    """
    logger.info(
        "Reconstructing normalisation stats for model '%s' from training split...",
        spec.model_id,
    )
    from pathlib import Path as _P
    from app.data.datasets.ir_loader import load_ir_data
    from app.training.data_split import ir_spatial_block_split

    ir_path = _P(r"C:\Users\tharshini\Downloads\IR_data")
    if not ir_path.exists():
        raise FileNotFoundError(
            f"IR_data directory not found at {ir_path}. "
            "Cannot reconstruct normalisation statistics."
        )

    all_records = load_ir_data(ir_path)
    target_br = str(spec.blowing_ratio)
    matching = [r for r in all_records
                if r.extra_metadata.get("blowing_ratio") == target_br]
    if not matching:
        raise RuntimeError(
            f"No IR records found for BR={spec.blowing_ratio}."
        )

    df = matching[0].data
    x_D = df["x/D"].to_numpy(dtype=np.float64)
    y_D = df["y/D"].to_numpy(dtype=np.float64)

    # Same split parameters used during training
    split = ir_spatial_block_split(
        x_D=x_D, y_D=y_D,
        val_fraction=0.15, test_fraction=0.10,
        seed=42, n_x_blocks=8, n_y_blocks=4,
    )

    X_train = np.column_stack([x_D[split.train_idx], y_D[split.train_idx]])

    # Apply Fourier encoding BEFORE computing normalisation stats
    if spec.is_fourier:
        X_train = apply_fourier_encoding(X_train, spec.fourier_dim)

    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0)
    std  = np.where(std < 1e-8, 1.0, std)

    logger.info(
        "Normalisation stats reconstructed for '%s': input_dim=%d",
        spec.model_id, X_train.shape[1],
    )
    return NormStats(mean=mean, std=std)
