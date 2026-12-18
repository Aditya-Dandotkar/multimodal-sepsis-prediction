from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import (
    Patient,
    Prediction,
    Alert
)

class PatientRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(self, data: dict):

        patient = Patient(**data)

        self.db.add(patient)
        self.db.flush()

        return patient

    def get_by_id(self, patient_id: int):

        return self.db.get(Patient, patient_id)

    def get_by_code(self, patient_code: str):

        query = select(Patient).where(
            Patient.patient_code == patient_code
        )

        return self.db.scalar(query)

    def get_all(self, skip: int = 0, limit: int = 100):

        query = (
            select(Patient)
            .order_by(Patient.id.desc())
            .offset(skip)
            .limit(limit)
        )

        return list(self.db.scalars(query))

    def update(self, patient: Patient, data: dict):

        for key, value in data.items():
            setattr(patient, key, value)

        self.db.flush()

        return patient

class PredictionRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(self, data: dict):

        prediction = Prediction(**data)

        self.db.add(prediction)
        self.db.flush()

        return prediction

    def get_by_id(self, prediction_id: int):

        return self.db.get(
            Prediction,
            prediction_id
        )

    def get_all(self, skip: int = 0, limit: int = 100):

        query = (
            select(Prediction)
            .order_by(Prediction.id.desc())
            .offset(skip)
            .limit(limit)
        )

        return list(self.db.scalars(query))

    def get_by_patient(
        self,
        patient_id: int,
        skip: int = 0,
        limit: int = 100
    ):

        query = (
            select(Prediction)
            .where(Prediction.patient_id == patient_id)
            .order_by(Prediction.created_at.desc())
            .offset(skip)
            .limit(limit)
        )

        return list(self.db.scalars(query))

class AlertRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(self, data: dict):

        alert = Alert(**data)

        self.db.add(alert)
        self.db.flush()

        return alert

    def get_by_id(self, alert_id: int):

        return self.db.get(Alert, alert_id)

    def get_all(
        self,
        acknowledged: bool | None = None,
        skip: int = 0,
        limit: int = 100
    ):

        query = select(Alert)

        if acknowledged is not None:

            query = query.where(
                Alert.acknowledged == acknowledged
            )

        query = (
            query
            .order_by(Alert.created_at.desc())
            .offset(skip)
            .limit(limit)
        )

        return list(self.db.scalars(query))

    def acknowledge(self, alert: Alert):

        alert.acknowledged = True

        self.db.flush()

        return alert