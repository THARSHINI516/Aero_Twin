# AeroTwin – Day 9 Progress Report

**Date:** 2026-12-11
**Branch:** Thilagavathi
**Scope:** Backend REST API + Frontend Integration foundation

---

## Day 9 Objective

Add a FastAPI REST prediction endpoint to `backend/main.py` so that
the React frontend can fetch temperature predictions from the trained
PyTorch model. This is the first step of backend–frontend integration.

---

## Implementation

### FastAPI Endpoint (`backend/main.py` updated)

A `POST /predict` endpoint was added using FastAPI (v0.162.5) with
Uvicorn (v0.54.0). The existing Week-1 CLI pipeline (`main()`) was
kept unchanged — the API is an **addition**, not a replacement.

#### How to run the API server

```powershell
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

#### Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Health check + provenance note |
| GET | `/health` | Model load status |
| POST | `/predict` | Temperature prediction at (x, y, z, t) |

#### POST `/predict` — request and response

**Request body (JSON):**
```json
{ "x": 0.5, "y": 0.5, "z": 0.5, "t": 0.0 }
```
All values in [0.0, 1.0] (dimensionless domain).

**Response:**
```json
{
  "x": 0.5, "y": 0.5, "z": 0.5, "t": 0.0,
  "predicted_temperature": 374.8621,
  "unit": "K (synthetic demo domain)",
  "note": "SYNTHETIC heat-equation data. NOT real turbine measurements."
}
```

#### CORS configuration

Allows requests from `http://localhost:5173` (the React Vite dev
server), enabling direct fetch calls from the frontend.

#### Model loading

The trained `temperature_model.pt` and `scalers.npz` are loaded once
at startup. If not found, the `/predict` endpoint returns HTTP 503
with a clear message.

### Verified sample predictions (API tested locally)

| x | y | z | t | Predicted T |
|---|---|---|---|---|
| 0.50 | 0.50 | 0.50 | 0.00 | **374.86 K** |
| 0.25 | 0.75 | 0.50 | 0.25 | **328.64 K** |
| 0.90 | 0.10 | 0.90 | 0.10 | **346.14 K** |

> All values from SYNTHETIC analytical heat-equation data —
> NOT real turbine measurements.

---

## Frontend Integration Plan (Day 9 scope: foundation only)

The `Controls.jsx` sliders already provide X, Y, Z, Time inputs. To
connect to the API, `Dashboard.jsx` would add:

```javascript
const fetchPrediction = async (values) => {
  const res = await fetch("http://localhost:8000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(values),
  });
  const data = await res.json();
  setPredictedTemp(data.predicted_temperature);
};
```

This wire-up is documented here but not yet committed to the
frontend source, as the backend API server must be running
independently first.

---

## Changes to `backend/main.py`

| Section | Change |
|---|---|
| Week-1 `main()` | Unchanged (import guarded for robustness) |
| FastAPI `app` | New — added after existing code |
| `PredictRequest` | New Pydantic model (x, y, z, t with validation) |
| `PredictResponse` | New Pydantic model (temp + unit + note) |
| `/` root route | New — health check |
| `/predict` POST | New — temperature prediction endpoint |
| `/health` GET | New — model readiness check |
| CORS middleware | New — allows localhost:5173 |

---

## Limitations

- Full backend–frontend integration (live predictions in the browser)
  is the next step — requires the API server to be running and
  `Dashboard.jsx` to be updated with the fetch call.
- The model serves synthetic heat-equation predictions only; real
  turbine PINN predictions require the full PINN pipeline.
- Input validation enforces [0, 1] range matching the demo domain.

---

## Files Modified/Created

```
backend/main.py      updated: FastAPI REST API added
DAY9_PROGRESS.md     this file
```
