from fastapi import APIRouter, Request, Depends

from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from backend.app.database.connection import get_db

router = APIRouter(
    prefix="/health",
    tags=["Health"]
)

@router.get("")
def health_check():

    return {
        "status": "healthy",
        "service": "sepsis-prediction-api"
    }

@router.get("/ready")
def readiness_check(
    request: Request,
    db: Session = Depends(get_db)
):

    try:

        db.execute(text("SELECT 1"))

        database_status = "connected"

    except SQLAlchemyError:

        database_status = "unavailable"

    model_ready = (
        getattr(
            request.app.state,
            "predictor",
            None
        ) is not None
    )

    return {
        "database": database_status,
        "model_loaded": model_ready,
        "prediction_ready": (
            database_status == "connected"
            and model_ready
        )
    }