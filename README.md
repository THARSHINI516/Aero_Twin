# AeroTwin – Backend

**Physics-Informed Neural Networks (PINNs) for aerodynamic digital twins.**

This backend exposes a REST API (FastAPI) that will power PINN model training,
inference, simulation, and evaluation.  The React frontend communicates with
this service over HTTP.

---

## Technology Stack

| Layer | Library |
|---|---|
| Web framework | FastAPI + Uvicorn |
| Deep learning | PyTorch + DeepXDE |
| Scientific computing | NumPy · SciPy · Pandas |
| Validation / config | Pydantic v2 · pydantic-settings |
| Database | SQLAlchemy 2 (async) + SQLite (dev) |
| Testing | pytest + pytest-asyncio + httpx |

---

## Project Structure

```
backend/
├── app/
│   ├── main.py                  # FastAPI app factory + lifespan
│   ├── api/
│   │   ├── router.py            # Central API router (mounts all sub-routers)
│   │   └── routes/
│   │       ├── health.py        # GET /api/v1/health
│   │       ├── info.py          # GET /api/v1/info
│   │       ├── models.py        # PINN model registry endpoints
│   │       ├── training.py      # Training job endpoints
│   │       ├── prediction.py    # Inference endpoints
│   │       ├── simulation.py    # Simulation run endpoints
│   │       └── evaluation.py    # Metrics / comparison endpoints
│   ├── core/
│   │   ├── config.py            # Pydantic settings (loaded from .env)
│   │   ├── logging.py           # Logging configuration
│   │   └── errors.py            # Custom exceptions + global handlers
│   ├── models/
│   │   └── schemas.py           # Shared Pydantic request/response schemas
│   ├── data/
│   │   ├── loader.py            # CSV / NumPy dataset loading
│   │   └── preprocessor.py      # Normalisation, train/test split
│   ├── training/
│   │   └── trainer.py           # TrainingConfig + Trainer class
│   ├── prediction/
│   │   └── predictor.py         # Predictor class (loads checkpoint, runs inference)
│   ├── simulation/
│   │   └── runner.py            # SimulationConfig + SimulationRunner class
│   ├── evaluation/
│   │   └── metrics.py           # L2 relative error, RMSE, MAE
│   ├── database/
│   │   ├── base.py              # SQLAlchemy DeclarativeBase
│   │   └── session.py           # Async engine + get_db() dependency
│   └── utils/
│       └── helpers.py           # utc_now, ensure_dir, dict_sha256, elapsed_ms
├── tests/
│   ├── conftest.py              # Shared fixtures (async HTTP client)
│   ├── test_health.py
│   ├── test_info.py
│   ├── test_metrics.py
│   └── test_config.py
├── .env.example                 # Environment variable template
├── pytest.ini
└── requirements.txt
```

---

## Installation

### 1. Prerequisites

- Python 3.10 or later
- `pip` or a virtual-environment manager (`venv`, `conda`)

### 2. Create and activate a virtual environment

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on DeepXDE:** DeepXDE requires a backend to be set.  For PyTorch, run:
> ```bash
> set DDE_BACKEND=pytorch       # Windows
> export DDE_BACKEND=pytorch    # macOS/Linux
> ```
> or add `DDE_BACKEND=pytorch` to your `.env` file.

### 4. Configure environment variables

```bash
# Copy the template
copy .env.example .env         # Windows
cp .env.example .env           # macOS / Linux

# Edit .env with your settings (database URL, log level, etc.)
```

---

## Running the Server

```bash
# From the backend/ directory
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:

| URL | Purpose |
|---|---|
| `http://localhost:8000/docs` | Swagger UI (interactive API docs) |
| `http://localhost:8000/redoc` | ReDoc (clean reference docs) |
| `http://localhost:8000/openapi.json` | Raw OpenAPI schema |
| `http://localhost:8000/api/v1/health` | Health check |
| `http://localhost:8000/api/v1/info` | Project info |

---

## Running Tests

```bash
# From the backend/ directory
pytest
```

Run with verbose output:

```bash
pytest -v
```

Run a specific test file:

```bash
pytest tests/test_health.py -v
pytest tests/test_metrics.py -v
```

---

## API Endpoints

### Health

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/health` | Returns app status, version, and UTC timestamp |

### Info

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/info` | Returns project metadata |

### Models

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/models` | List all registered PINN models |
| GET | `/api/v1/models/{model_id}` | Get a specific model's details |

### Training

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/training/start` | Submit a training job |
| GET | `/api/v1/training/{job_id}/status` | Poll training job status |

### Prediction

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/prediction/run` | Run PINN inference |

### Simulation

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/simulation/run` | Start a simulation |
| GET | `/api/v1/simulation/{simulation_id}` | Retrieve simulation results |

### Evaluation

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/evaluation/compare` | Compare prediction vs reference data |

---

## Development Notes

- Domain packages (`training/`, `prediction/`, `simulation/`, `evaluation/`) contain
  typed stubs.  Raise `NotImplementedError` by design until the PINN implementation
  phase begins.
- CORS is pre-configured for `http://localhost:3000` and `http://localhost:5173`
  (Vite dev server).  Edit `CORS_ORIGINS` in `.env` for other origins.
- The SQLite database (`aerotwin.db`) is created automatically in the project root on
  first run.  Switch `DATABASE_URL` to a PostgreSQL URL for production.
