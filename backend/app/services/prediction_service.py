import math
from typing import Protocol

from fastapi import HTTPException, status

from sqlalchemy.orm import Session

from backend.app.core.config import settings

from backend.app.database.repository import (
    PatientRepository,
    PredictionRepository,
    AlertRepository
)

from backend.app.schemas.prediction import (
    PredictionRequest
)

class InferenceEngine(Protocol):

    def predict(
        self,
        *,
        clinical_data: dict,
        image_bytes: bytes
    ) -> dict:
        ...

class PredictionService:

    def __init__(
        self,
        db: Session,
        predictor: InferenceEngine | None = None
    ):

        self.db = db
        self.predictor = predictor

        self.patient_repository = PatientRepository(db)

        self.prediction_repository = (
            PredictionRepository(db)
        )

        self.alert_repository = AlertRepository(db)

    def classify_risk(self, probability: float):

        if probability >= settings.HIGH_RISK_THRESHOLD:
            return "high"

        if probability >= settings.LOW_RISK_THRESHOLD:
            return "moderate"

        return "low"

    def create_prediction(
        self,
        request: PredictionRequest,
        image_bytes: bytes
    ):

        patient = self.patient_repository.get_by_id(
            request.patient_id
        )

        if patient is None:

            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Patient not found."
            )

        if self.predictor is None:

            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Trained multimodal model is not available."
                )
            )

        clinical_data = request.clinical_data.model_dump()

        clinical_data["age"] = patient.age
        clinical_data["sex"] = patient.sex

        result = self.predictor.predict(
            clinical_data=clinical_data,
            image_bytes=image_bytes
        )

        try:

            probability = float(result["probability"])

            model_version = result["model_version"]

            explanation = result.get("explanation")

            if not math.isfinite(probability):
                raise ValueError("Non-finite probability")

            if not 0 <= probability <= 1:
                raise ValueError("Invalid probability")

            if not isinstance(model_version, str):
                raise ValueError("Invalid model version")

            if not model_version.strip():
                raise ValueError("Empty model version")

            if explanation is not None:
                if not isinstance(explanation, dict):
                    raise ValueError("Invalid explanation")

        except (KeyError, TypeError, ValueError):

            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Invalid inference engine response."
            )

        risk_level = self.classify_risk(probability)

        try:

            prediction = self.prediction_repository.create(
                {
                    "patient_id": request.patient_id,
                    "probability": probability,
                    "risk_level": risk_level,
                    "clinical_data": {
                        **clinical_data,
                        "clinical_observed_at":
                            request.clinical_observed_at.isoformat(),
                        "image_observed_at":
                            request.image_observed_at.isoformat()
                    },
                    "explanation": explanation,
                    "model_version": model_version,
                    "prediction_time": request.prediction_time
                }
            )

            if risk_level in {"moderate", "high"}:

                self.alert_repository.create(
                    {
                        "prediction_id": prediction.id,
                        "severity": risk_level,
                        "message": (
                            f"Research model reported "
                            f"{risk_level} sepsis risk. "
                            "Requires qualified clinical review."
                        )
                    }
                )

            self.db.commit()

            return prediction

        except Exception:

            self.db.rollback()
            raise

    def get_prediction(self, prediction_id: int):

        prediction = (
            self.prediction_repository.get_by_id(
                prediction_id
            )
        )

        if prediction is None:

            raise HTTPException(
                status_code=404,
                detail="Prediction not found."
            )

        return prediction

    def get_predictions(
        self,
        skip: int = 0,
        limit: int = 100
    ):

        return self.prediction_repository.get_all(
            skip,
            limit
        )

    def get_patient_predictions(
        self,
        patient_id: int,
        skip: int = 0,
        limit: int = 100
    ):

        if self.patient_repository.get_by_id(patient_id) is None:

            raise HTTPException(
                status_code=404,
                detail="Patient not found."
            )

        return self.prediction_repository.get_by_patient(
            patient_id,
            skip,
            limit
        )