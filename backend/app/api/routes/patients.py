from fastapi import (
    APIRouter,
    Depends,
    Query,
    status
)

from backend.app.dependencies import (
    get_current_user,
    get_patient_service
)

from backend.app.schemas.patient import (
    PatientCreate,
    PatientUpdate,
    PatientResponse
)

from backend.app.services.patient_service import (
    PatientService
)

router = APIRouter(
    prefix="/patients",
    tags=["Patients"],
    dependencies=[Depends(get_current_user)]
)

@router.post(
    "",
    response_model=PatientResponse,
    status_code=status.HTTP_201_CREATED
)
def create_patient(
    patient: PatientCreate,
    service: PatientService = Depends(
        get_patient_service
    )
):

    return service.create_patient(patient)

@router.get(
    "",
    response_model=list[PatientResponse]
)
def get_patients(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    service: PatientService = Depends(
        get_patient_service
    )
):

    return service.get_patients(skip, limit)

@router.get(
    "/{patient_id}",
    response_model=PatientResponse
)
def get_patient(
    patient_id: int,
    service: PatientService = Depends(
        get_patient_service
    )
):

    return service.get_patient(patient_id)

@router.patch(
    "/{patient_id}",
    response_model=PatientResponse
)
def update_patient(
    patient_id: int,
    patient: PatientUpdate,
    service: PatientService = Depends(
        get_patient_service
    )
):

    return service.update_patient(
        patient_id,
        patient
    )