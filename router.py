"""
Central API router.

All route modules are registered here and then mounted on the FastAPI app
in main.py under the /api/v1 prefix.  Adding a new feature only requires
including its router here — nothing else in main.py needs to change.
"""

from fastapi import APIRouter

from app.api.routes import health, info, models, simulation, training, prediction, evaluation, data, analytics

api_router = APIRouter()

api_router.include_router(health.router, prefix="/health", tags=["Health"])
api_router.include_router(info.router, prefix="/info", tags=["Info"])
api_router.include_router(data.router, prefix="/data", tags=["Data Ingestion"])
api_router.include_router(models.router, prefix="/models", tags=["Models"])
api_router.include_router(training.router, prefix="/training", tags=["Training"])
api_router.include_router(prediction.router, prefix="/prediction", tags=["Prediction"])
api_router.include_router(analytics.router, prefix="/analytics", tags=["Analytics"])
api_router.include_router(simulation.router, prefix="/simulation", tags=["Simulation"])
api_router.include_router(evaluation.router, prefix="/evaluation", tags=["Evaluation"])
