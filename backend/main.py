"""
AeroTwin backend – Week 1 pipeline + Day 9 FastAPI prediction endpoint
=======================================================================

Usage
-----
Run the full Week-1 demo pipeline (train + test):
    python main.py

Start the REST prediction API (Day 9):
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

API endpoint:
    POST /predict
    Body: {"x": 0.5, "y": 0.5, "z": 0.5, "t": 0.0}
    Response: {"predicted_temperature": 374.86,
               "unit": "K (synthetic demo units)",
               "note": "SYNTHETIC data – NOT real turbine measurements"}

Backend-frontend integration: Day 9.
No full-scale PINN training is started here.
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

# ---------------------------------------------------------------------------
# Week-1 CLI pipeline (unchanged – import guarded for portability)
# ---------------------------------------------------------------------------
try:
    from training.train import train_model        # noqa: E402
    from testing.test_model import run_tests      # noqa: E402
    _PIPELINE_AVAILABLE = True
except ImportError:
    _PIPELINE_AVAILABLE = False


def main():
    if not _PIPELINE_AVAILABLE:
        print("Training/testing modules not found. Run from the backend/ folder.")
        return
    print("=" * 72)
    print("AeroTwin - Turbine Blade Temperature Prediction (Week 1 demo)")
    print("=" * 72)
    print("\n[1/3] Dataset status")
    print("- Training data: SYNTHETIC, analytical 3D heat-equation solution.")
    print("\n[2/3] Training")
    report = train_model(verbose=True)
    print("\n[3/3] Testing")
    run_tests()
    print("\nDone. Model artefacts are in backend/outputs/.")
    return report


# ---------------------------------------------------------------------------
# Day 9 – FastAPI REST prediction endpoint
# ---------------------------------------------------------------------------
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
    import numpy as np
    import torch
    from models.temperature_model import TemperatureNet
    from utils.preprocessing import MinMaxScaler
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False

if _FASTAPI_AVAILABLE:
    app = FastAPI(
        title="AeroTwin Prediction API",
        description=(
            "REST API for turbine blade temperature prediction. "
            "Returns SYNTHETIC heat-equation demo values – "
            "NOT real turbine measurements."
        ),
        version="1.0.0",
    )

    # Allow requests from the React Vite dev server (localhost:5173)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    _OUTPUT_DIR = BACKEND_DIR / "outputs"
    _model       = None
    _in_scaler   = None
    _out_scaler  = None

    def _load_model():
        """Load the trained baseline model and scalers (once at startup)."""
        global _model, _in_scaler, _out_scaler
        if _model is not None:
            return
        m = TemperatureNet()
        m.load_state_dict(
            torch.load(_OUTPUT_DIR / "temperature_model.pt", map_location="cpu")
        )
        m.eval()
        npz = np.load(_OUTPUT_DIR / "scalers.npz")
        ins  = MinMaxScaler()
        ins.data_min, ins.span  = npz["in_min"],  npz["in_span"]
        outs = MinMaxScaler()
        outs.data_min, outs.span = npz["out_min"], npz["out_span"]
        _model, _in_scaler, _out_scaler = m, ins, outs

    class PredictRequest(BaseModel):
        x: float = Field(..., ge=0.0, le=1.0,
                         description="X coordinate [0,1] (dimensionless domain)")
        y: float = Field(..., ge=0.0, le=1.0,
                         description="Y coordinate [0,1]")
        z: float = Field(..., ge=0.0, le=1.0,
                         description="Z coordinate [0,1]")
        t: float = Field(..., ge=0.0, le=1.0,
                         description="Time [0,1] (dimensionless)")

    class PredictResponse(BaseModel):
        x: float
        y: float
        z: float
        t: float
        predicted_temperature: float
        unit: str
        note: str

    @app.on_event("startup")
    def startup_event():
        try:
            _load_model()
        except FileNotFoundError:
            pass   # model not yet trained; /predict returns 503

    @app.get("/", summary="Health check")
    def root():
        """Returns API status and data-provenance reminder."""
        return {
            "status": "ok",
            "service": "AeroTwin Prediction API",
            "note": (
                "Predictions are from a SYNTHETIC heat-equation model. "
                "NOT real turbine measurements."
            ),
        }

    @app.get("/health", summary="Model readiness check")
    def health():
        try:
            _load_model()
            ready = _model is not None
        except Exception:
            ready = False
        return {"model_loaded": ready, "status": "ready" if ready else "not ready"}

    @app.post("/predict", response_model=PredictResponse,
              summary="Predict temperature at (x, y, z, t)")
    def predict(req: PredictRequest):
        """
        Predict temperature at a given spatial coordinate and time.

        Input values must be in [0, 1] (dimensionless demo domain).
        The returned temperature is in synthetic K-like units.

        **Important:** predictions are from a network trained on
        SYNTHETIC analytical heat-equation data, NOT real turbine data.
        """
        _load_model()
        if _model is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Model not loaded. "
                    "Run training/train.py first to generate temperature_model.pt."
                ),
            )
        point     = np.array([[req.x, req.y, req.z, req.t]], dtype=np.float32)
        norm      = torch.tensor(_in_scaler.transform(point))
        with torch.no_grad():
            pred_norm = _model(norm).numpy()
        temp = float(_out_scaler.inverse_transform(pred_norm)[0, 0])
        return PredictResponse(
            x=req.x, y=req.y, z=req.z, t=req.t,
            predicted_temperature=round(temp, 4),
            unit="K (synthetic demo domain – dimensionless)",
            note="SYNTHETIC heat-equation data. NOT real turbine measurements.",
        )

else:
    # fastapi not installed – placeholder so the module imports cleanly
    class _AppPlaceholder:
        def get(self, *a, **kw): return lambda f: f
        def post(self, *a, **kw): return lambda f: f
    app = _AppPlaceholder()

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
