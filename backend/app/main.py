from contextlib import asynccontextmanager

from fastapi import FastAPI

from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import settings

from backend.app.core.logging import (
    configure_logging,
    get_logger
)

from backend.app.database.connection import init_db

from backend.app.api.routes import (
    health,
    auth,
    config,
    patients,
    predictions,
    alerts
)

configure_logging()

logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting sepsis prediction backend.")

    init_db()

    logger.info("Database initialized.")

    # Replace with the verified inference adapter
    # after model training and integration.
    app.state.predictor = None

    logger.warning(
        "Prediction model is not yet configured."
    )

    yield

    logger.info("Backend shutting down.")

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Research API for multimodal early sepsis "
        "risk prediction using chest X-rays "
        "and ICU clinical data. "
        "Not intended for clinical decision-making."
    ),
    debug=settings.DEBUG,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=[
        "GET",
        "POST",
        "PATCH",
        "OPTIONS"
    ],
    allow_headers=[
        "Authorization",
        "Content-Type"
    ]
)

app.include_router(
    health.router,
    prefix=settings.API_PREFIX
)

app.include_router(
    auth.router,
    prefix=settings.API_PREFIX
)

app.include_router(
    config.router,
    prefix=settings.API_PREFIX
)

app.include_router(
    patients.router,
    prefix=settings.API_PREFIX
)

app.include_router(
    predictions.router,
    prefix=settings.API_PREFIX
)

app.include_router(
    alerts.router,
    prefix=settings.API_PREFIX
)

@app.get("/", tags=["Root"])
def root():

    return {
        "message": "Multimodal Sepsis Prediction API",
        "version": settings.APP_VERSION,
        "documentation": "/docs",
        "status": "running",
        "research_only": True
    }