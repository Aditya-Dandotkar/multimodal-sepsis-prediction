from fastapi import HTTPException, status

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.database.repository import (
    PatientRepository
)

from backend.app.schemas.patient import (
    PatientCreate,
    PatientUpdate
)

class PatientService:

    def __init__(self, db: Session):

        self.db = db
        self.repository = PatientRepository(db)

    def create_patient(self, data: PatientCreate):

        existing_patient = self.repository.get_by_code(
            data.patient_code
        )

        if existing_patient:

            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Patient code already exists."
            )

        try:

            patient = self.repository.create(
                data.model_dump()
            )

            self.db.commit()

            return patient

        except IntegrityError:

            self.db.rollback()

            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Patient could not be created."
            )

    def get_patient(self, patient_id: int):

        patient = self.repository.get_by_id(
            patient_id
        )

        if patient is None:

            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Patient not found."
            )

        return patient

    def get_patients(
        self,
        skip: int = 0,
        limit: int = 100
    ):

        return self.repository.get_all(
            skip,
            limit
        )

    def update_patient(
        self,
        patient_id: int,
        data: PatientUpdate
    ):

        patient = self.get_patient(patient_id)

        updates = data.model_dump(
            exclude_unset=True,
            exclude_none=True
        )

        patient = self.repository.update(
            patient,
            updates
        )

        self.db.commit()

        return patient