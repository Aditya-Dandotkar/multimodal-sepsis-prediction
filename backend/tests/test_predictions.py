from datetime import datetime, timezone

import pytest

from fastapi import HTTPException

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database.connection import Base

from backend.app.database.models import (
    Patient,
    Alert
)

from backend.app.schemas.prediction import (
    ClinicalData,
    PredictionRequest
)

from backend.app.services.prediction_service import (
    PredictionService
)

class TestPredictor:

    __test__ = False

    def predict(
        self,
        *,
        clinical_data,
        image_bytes
    ):

        return {
            "probability": 0.85,
            "model_version": "test-only",
            "explanation": {
                "test": True
            }
        }

@pytest.fixture
def db():

    engine = create_engine(
        "sqlite:///:memory:"
    )

    Base.metadata.create_all(engine)

    Session = sessionmaker(
        bind=engine,
        expire_on_commit=False
    )

    session = Session()

    patient = Patient(
        patient_code="TEST-001",
        age=55,
        sex="male"
    )

    session.add(patient)
    session.commit()

    yield session

    session.close()
    engine.dispose()

@pytest.fixture
def prediction_request():

    now = datetime.now(timezone.utc)

    return PredictionRequest(
        patient_id=1,
        clinical_data=ClinicalData(
            heart_rate=110,
            respiratory_rate=25,
            temperature=38.5,
            systolic_bp=95,
            diastolic_bp=60,
            oxygen_saturation=94,
            wbc_count=14,
            lactate=2.5
        ),
        prediction_time=now,
        clinical_observed_at=now,
        image_observed_at=now
    )

def test_model_unavailable(
    db,
    prediction_request
):

    service = PredictionService(db)

    with pytest.raises(HTTPException) as exc:

        service.create_prediction(
            prediction_request,
            b"test-image"
        )

    assert exc.value.status_code == 503

def test_successful_prediction(
    db,
    prediction_request
):

    service = PredictionService(
        db,
        TestPredictor()
    )

    prediction = service.create_prediction(
        prediction_request,
        b"test-image"
    )

    assert prediction.id is not None

    assert prediction.probability == 0.85

    assert prediction.model_version == "test-only"

def test_high_risk_alert(
    db,
    prediction_request
):

    service = PredictionService(
        db,
        TestPredictor()
    )

    prediction = service.create_prediction(
        prediction_request,
        b"test-image"
    )

    assert prediction.risk_level == "high"

    alert = db.query(Alert).filter_by(
        prediction_id=prediction.id
    ).first()

    assert alert is not None

    assert alert.severity == "high"

    assert alert.acknowledged is False

def test_risk_classification(db):

    service = PredictionService(db)

    assert service.classify_risk(0.10) == "low"

    assert service.classify_risk(0.50) == "moderate"

    assert service.classify_risk(0.90) == "high"

def test_invalid_blood_pressure():

    with pytest.raises(ValueError):

        ClinicalData(
            heart_rate=90,
            respiratory_rate=20,
            temperature=37,
            systolic_bp=80,
            diastolic_bp=100,
            oxygen_saturation=98
        )