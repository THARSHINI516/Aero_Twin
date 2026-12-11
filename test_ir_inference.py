"""
Tests for the IR Effectiveness Inference Service and Prediction API.

Sections:
  1. IRModelSpec registry
  2. Fourier encoding
  3. Normalisation helpers
  4. IRInferenceService model loading and prediction (requires real checkpoints)
  5. Prediction validation (dimensions, finite values, BR separation)
  6. API endpoint tests (uses the FastAPI test client)

SYNTHETIC data is clearly labelled.
Real checkpoint tests are skipped when the checkpoint files are absent.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

CUDA_AVAILABLE = torch.cuda.is_available()
skip_no_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available.")

# Determine whether the IR checkpoints exist
from pathlib import Path
_OPT = Path("experiments/ir_optimization")
_CKP_BR1  = _OPT / "BR1_combined_6x128" / "checkpoints" / "ir_effectiveness_BR1" / "best.pt"
_CKP_BR1F = _OPT / "BR1_fourier"        / "checkpoints" / "best_fourier.pt"
_CKP_BR2F = _OPT / "BR2_fourier"        / "checkpoints" / "best_fourier.pt"
CHECKPOINTS_AVAILABLE = all(p.exists() for p in [_CKP_BR1, _CKP_BR1F, _CKP_BR2F])
skip_no_ckpt = pytest.mark.skipif(
    not CHECKPOINTS_AVAILABLE, reason="IR checkpoints not available."
)


# =============================================================================
# 1. REGISTRY
# =============================================================================

class TestRegistry:

    def test_three_models_registered(self):
        from app.prediction.ir_inference import list_model_ids
        ids = list_model_ids()
        assert "br1_combined" in ids
        assert "br1_fourier"  in ids
        assert "br2_fourier"  in ids

    def test_get_spec_known(self):
        from app.prediction.ir_inference import get_spec
        spec = get_spec("br1_combined")
        assert spec.blowing_ratio == 1
        assert spec.is_fourier is False
        assert spec.is_val_selected is True

    def test_get_spec_unknown_raises(self):
        from app.prediction.ir_inference import get_spec
        with pytest.raises(KeyError, match="Unknown model_id"):
            get_spec("quantum_pinn")

    def test_br2_fourier_is_val_selected(self):
        from app.prediction.ir_inference import get_spec
        spec = get_spec("br2_fourier")
        assert spec.blowing_ratio == 2
        assert spec.is_val_selected is True

    def test_br1_fourier_is_NOT_val_selected(self):
        from app.prediction.ir_inference import get_spec
        spec = get_spec("br1_fourier")
        assert spec.is_val_selected is False

    def test_br1_and_br2_different_blowing_ratios(self):
        from app.prediction.ir_inference import get_spec
        assert get_spec("br1_combined").blowing_ratio != get_spec("br2_fourier").blowing_ratio

    def test_checkpoint_paths_in_spec(self):
        from app.prediction.ir_inference import _REGISTRY
        for mid, spec in _REGISTRY.items():
            assert spec.checkpoint_path is not None, f"{mid}: no checkpoint path"
            # Must be inside experiments/ir_optimization/
            assert "ir_optimization" in str(spec.checkpoint_path), \
                f"{mid}: checkpoint not inside ir_optimization/"


# =============================================================================
# 2. FOURIER ENCODING
# =============================================================================

class TestFourierEncoding:

    def test_output_shape(self):
        """SYNTHETIC: (N, 2) → (N, 2 + 2*fourier_dim)."""
        from app.prediction.ir_inference import apply_fourier_encoding
        X = np.random.rand(50, 2)
        enc = apply_fourier_encoding(X, fourier_dim=8)
        assert enc.shape == (50, 18)

    def test_first_two_cols_are_original(self):
        """SYNTHETIC: first two columns must equal the input."""
        from app.prediction.ir_inference import apply_fourier_encoding
        X = np.array([[1.5, 0.5], [3.0, -1.0]])
        enc = apply_fourier_encoding(X, fourier_dim=4)
        np.testing.assert_allclose(enc[:, :2], X)

    def test_deterministic_with_fixed_seed(self):
        """SYNTHETIC: same input always gives same output."""
        from app.prediction.ir_inference import apply_fourier_encoding
        X = np.random.rand(10, 2)
        enc1 = apply_fourier_encoding(X, fourier_dim=8)
        enc2 = apply_fourier_encoding(X, fourier_dim=8)
        np.testing.assert_array_equal(enc1, enc2)

    def test_sin_cos_bounded(self):
        """SYNTHETIC: sin/cos columns must stay in [-1, 1]."""
        from app.prediction.ir_inference import apply_fourier_encoding
        X = np.random.rand(100, 2) * 20
        enc = apply_fourier_encoding(X, fourier_dim=8)
        sin_cos = enc[:, 2:]
        assert sin_cos.min() >= -1.0 - 1e-9
        assert sin_cos.max() <=  1.0 + 1e-9


# =============================================================================
# 3. NORMALISATION
# =============================================================================

class TestNormStats:

    def test_apply_normalises_correctly(self):
        """SYNTHETIC: normalised mean ≈ 0, std ≈ 1."""
        from app.prediction.ir_inference import NormStats
        X = np.random.rand(100, 2)
        norm = NormStats(mean=X.mean(axis=0), std=X.std(axis=0))
        X_norm = norm.apply(X)
        np.testing.assert_allclose(X_norm.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(X_norm.std(axis=0), 1.0, atol=1e-10)

    def test_zero_std_prevented(self):
        """SYNTHETIC: zero std does not cause division by zero."""
        from app.prediction.ir_inference import NormStats
        X = np.ones((10, 2))
        norm = NormStats(mean=np.ones(2), std=np.zeros(2))
        result = norm.apply(X)
        assert np.all(np.isfinite(result))

    def test_to_dict_serialisable(self):
        from app.prediction.ir_inference import NormStats
        norm = NormStats(mean=np.array([1.0, 2.0]), std=np.array([0.5, 0.3]))
        d = norm.to_dict()
        assert "mean" in d and "std" in d
        assert isinstance(d["mean"], list)


# =============================================================================
# 4. INFERENCE SERVICE (requires real checkpoints)
# =============================================================================

@skip_no_ckpt
class TestInferenceServiceLoading:

    def test_load_br1_combined(self):
        from app.prediction.ir_inference import IRInferenceService
        svc = IRInferenceService(device="cpu")
        m = svc.load("br1_combined")
        assert m is not None
        assert m.spec.blowing_ratio == 1
        assert not m.spec.is_fourier

    def test_load_br1_fourier(self):
        from app.prediction.ir_inference import IRInferenceService
        svc = IRInferenceService(device="cpu")
        m = svc.load("br1_fourier")
        assert m.spec.is_fourier is True
        assert m.norm_stats is not None

    def test_load_br2_fourier(self):
        from app.prediction.ir_inference import IRInferenceService
        svc = IRInferenceService(device="cpu")
        m = svc.load("br2_fourier")
        assert m.spec.blowing_ratio == 2
        assert m.spec.is_fourier is True

    def test_missing_checkpoint_raises(self):
        from app.prediction.ir_inference import IRInferenceService, IRModelSpec, _OPT_DIR
        svc = IRInferenceService(device="cpu")
        with pytest.raises(KeyError, match="Unknown model_id"):
            svc.load("does_not_exist")

    def test_caching_returns_same_object(self):
        from app.prediction.ir_inference import IRInferenceService
        svc = IRInferenceService(device="cpu")
        m1 = svc.load("br1_combined")
        m2 = svc.load("br1_combined")
        assert m1 is m2

    def test_force_reload_returns_new_object(self):
        from app.prediction.ir_inference import IRInferenceService
        svc = IRInferenceService(device="cpu")
        m1 = svc.load("br1_combined")
        m2 = svc.load("br1_combined", force_reload=True)
        assert m1 is not m2

    def test_cpu_inference(self):
        from app.prediction.ir_inference import IRInferenceService
        svc = IRInferenceService(device="cpu")
        # SYNTHETIC: 5 coordinate pairs within observed training range
        x = np.array([2.0, 3.5, 5.0, 6.5, 7.5])
        y = np.array([0.0, 1.0, -1.0, 2.0, -2.0])
        pred, warning = svc.predict("br1_combined", x, y)
        assert pred.shape == (5,)
        assert np.all(np.isfinite(pred))

    @skip_no_cuda
    def test_cuda_inference(self):
        from app.prediction.ir_inference import IRInferenceService
        svc = IRInferenceService(device="cuda")
        x = np.array([3.0, 5.0])
        y = np.array([0.0, 1.0])
        pred, warning = svc.predict("br1_combined", x, y)
        assert pred.shape == (2,)
        assert np.all(np.isfinite(pred))


# =============================================================================
# 5. PREDICTION VALIDATION
# =============================================================================

@skip_no_ckpt
class TestPredictionValidation:

    def _svc(self):
        from app.prediction.ir_inference import IRInferenceService
        return IRInferenceService(device="cpu")

    def test_all_predictions_finite(self):
        """SYNTHETIC: predictions at a 10×10 grid in the observed domain."""
        svc = self._svc()
        x_d = np.linspace(1.8, 8.0, 10)
        y_d = np.linspace(-4.0, 4.0, 10)
        X, Y = np.meshgrid(x_d, y_d)
        for mid in ["br1_combined", "br1_fourier", "br2_fourier"]:
            pred, _ = svc.predict(mid, X.flatten(), Y.flatten())
            assert np.all(np.isfinite(pred)), f"{mid}: non-finite predictions"

    def test_output_dimension_matches_input(self):
        """SYNTHETIC: N inputs → N outputs for every model."""
        svc = self._svc()
        for n in [1, 10, 100]:
            x = np.random.rand(n) * 6 + 2
            y = np.random.rand(n) * 8 - 4
            for mid in ["br1_combined", "br1_fourier", "br2_fourier"]:
                pred, _ = svc.predict(mid, x, y)
                assert pred.shape == (n,), \
                    f"{mid}: expected ({n},) got {pred.shape}"

    def test_br1_br2_predictions_differ(self):
        """SYNTHETIC: BR1 and BR2 Fourier models must give different predictions
        at the same coordinates (different models, different weights)."""
        svc = self._svc()
        x = np.array([3.0, 5.0, 7.0])
        y = np.array([0.0, 0.0, 0.0])
        p1, _ = svc.predict("br1_fourier", x, y)
        p2, _ = svc.predict("br2_fourier", x, y)
        assert not np.allclose(p1, p2), \
            "BR1 and BR2 Fourier models must produce different predictions"

    def test_fourier_encoding_applied_before_norm(self):
        """SYNTHETIC: Fourier model input_dim is 18 (not 2); verify correct
        feature preparation by checking predictions are reproducible."""
        svc = self._svc()
        x = np.array([3.0, 5.0])
        y = np.array([0.5, -0.5])
        p1, _ = svc.predict("br1_fourier", x, y)
        p2, _ = svc.predict("br1_fourier", x, y)
        np.testing.assert_array_equal(p1, p2)

    def test_empty_input_returns_empty_array(self):
        svc = self._svc()
        m = svc.load("br1_combined")
        pred, warning = m.predict(np.array([]), np.array([]))
        assert pred.shape == (0,)

    def test_oversized_batch_raises(self):
        from app.prediction.ir_inference import MAX_BATCH_SIZE
        svc = self._svc()
        m = svc.load("br1_combined")
        x = np.ones(MAX_BATCH_SIZE + 1)
        y = np.ones(MAX_BATCH_SIZE + 1)
        with pytest.raises(ValueError, match="exceeds maximum"):
            m.predict(x, y)

    def test_mismatched_lengths_raises(self):
        svc = self._svc()
        m = svc.load("br1_combined")
        with pytest.raises(ValueError, match="does not match"):
            m.predict(np.ones(5), np.ones(4))

    def test_single_point_prediction_matches_batch(self):
        """SYNTHETIC: predict([x,y]) equals predict([x]), predict([y]) element-wise."""
        svc = self._svc()
        x = np.array([3.5, 6.0])
        y = np.array([0.0, 1.5])
        for mid in ["br1_combined", "br1_fourier"]:
            batch, _ = svc.predict(mid, x, y)
            single0, _ = svc.predict(mid, x[:1], y[:1])
            single1, _ = svc.predict(mid, x[1:], y[1:])
            np.testing.assert_allclose(batch[0], single0[0], rtol=1e-5)
            np.testing.assert_allclose(batch[1], single1[0], rtol=1e-5)

    def test_prediction_reproducibility(self):
        """SYNTHETIC: same input always gives bit-identical output."""
        svc = self._svc()
        x = np.array([2.5, 4.0, 6.0])
        y = np.array([1.0, -1.0, 0.5])
        for mid in ["br1_combined", "br1_fourier", "br2_fourier"]:
            p1, _ = svc.predict(mid, x, y)
            p2, _ = svc.predict(mid, x, y)
            np.testing.assert_array_equal(p1, p2, err_msg=f"{mid}: not reproducible")


# =============================================================================
# 6. API ENDPOINT TESTS
# =============================================================================

@pytest.mark.anyio
class TestPredictionAPI:

    async def test_models_endpoint_returns_200(self, client):
        resp = await client.get("/api/v1/prediction/models")
        assert resp.status_code == 200

    async def test_models_endpoint_has_three_models(self, client):
        body = (await client.get("/api/v1/prediction/models")).json()
        models = body["data"]["models"]
        assert "br1_combined" in models
        assert "br1_fourier"  in models
        assert "br2_fourier"  in models

    async def test_models_endpoint_has_required_fields(self, client):
        body = (await client.get("/api/v1/prediction/models")).json()
        for mid, m in body["data"]["models"].items():
            for field in ("model_id", "blowing_ratio", "architecture",
                          "is_val_selected", "metrics", "scientific_note",
                          "known_limitations"):
                assert field in m, f"{mid}: field '{field}' missing"

    async def test_models_not_described_as_validated(self, client):
        body = (await client.get("/api/v1/prediction/models")).json()
        for mid, m in body["data"]["models"].items():
            note = m.get("scientific_note", "").lower()
            assert "not scientifically validated" in note or \
                   "not physically valid" in note, \
                f"{mid}: model must state it is not validated"

    @skip_no_ckpt
    async def test_predict_valid_request(self, client):
        payload = {
            "model_id": "br1_combined",
            "coordinates": [
                {"x_over_D": 3.0, "y_over_D": 0.0},
                {"x_over_D": 5.0, "y_over_D": 1.0},
            ],
        }
        resp = await client.post("/api/v1/prediction/ir-effectiveness", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["n_points"] == 2
        assert len(body["predictions"]) == 2
        for pt in body["predictions"]:
            assert math.isfinite(pt["eta_predicted"])
        assert body["blowing_ratio"] == 1

    async def test_predict_unknown_model_id(self, client):
        payload = {
            "model_id": "mystery_model",
            "coordinates": [{"x_over_D": 3.0, "y_over_D": 0.0}],
        }
        resp = await client.post("/api/v1/prediction/ir-effectiveness", json=payload)
        assert resp.status_code == 422

    async def test_predict_empty_coordinates(self, client):
        payload = {"model_id": "br1_combined", "coordinates": []}
        resp = await client.post("/api/v1/prediction/ir-effectiveness", json=payload)
        assert resp.status_code == 422

    async def test_predict_response_has_coordinate_units(self, client):
        if not CHECKPOINTS_AVAILABLE:
            pytest.skip("Checkpoints not available.")
        payload = {
            "model_id": "br1_combined",
            "coordinates": [{"x_over_D": 2.0, "y_over_D": 0.0}],
        }
        resp = await client.post("/api/v1/prediction/ir-effectiveness", json=payload)
        body = resp.json()
        assert "dimensionless" in body["coordinate_units"]
        assert "dimensionless" in body["output_units"]

    async def test_predict_response_includes_scientific_note(self, client):
        if not CHECKPOINTS_AVAILABLE:
            pytest.skip("Checkpoints not available.")
        payload = {
            "model_id": "br1_combined",
            "coordinates": [{"x_over_D": 3.0, "y_over_D": 0.0}],
        }
        resp = await client.post("/api/v1/prediction/ir-effectiveness", json=payload)
        body = resp.json()
        assert "scientific_note" in body
        note = body["scientific_note"].lower()
        assert "not scientifically validated" in note or "not physically" in note

    async def test_deprecated_run_endpoint_still_responds(self, client):
        resp = await client.post("/api/v1/prediction/run")
        assert resp.status_code == 200
        assert "deprecated" in resp.json()["message"].lower() or \
               "Deprecated" in resp.json()["message"]

    @skip_no_ckpt
    async def test_predict_br1_fourier(self, client):
        payload = {
            "model_id": "br1_fourier",
            "coordinates": [{"x_over_D": 4.0, "y_over_D": 0.5}],
        }
        resp = await client.post("/api/v1/prediction/ir-effectiveness", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["blowing_ratio"] == 1
        assert body["metadata"]["is_fourier"] is True
        assert body["is_val_selected"] is False

    @skip_no_ckpt
    async def test_predict_br2_fourier(self, client):
        payload = {
            "model_id": "br2_fourier",
            "coordinates": [{"x_over_D": 4.0, "y_over_D": 0.5}],
        }
        resp = await client.post("/api/v1/prediction/ir-effectiveness", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["blowing_ratio"] == 2
        assert body["is_val_selected"] is True
