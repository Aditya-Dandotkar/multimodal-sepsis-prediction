from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy.orm import Session

from backend.app.dependencies import get_current_user

from backend.app.database.connection import get_db

from backend.app.database.repository import (
    AlertRepository
)

from backend.app.schemas.alert import AlertResponse

router = APIRouter(
    prefix="/alerts",
    tags=["Alerts"],
    dependencies=[Depends(get_current_user)]
)

@router.get(
    "",
    response_model=list[AlertResponse]
)
def get_alerts(
    acknowledged: bool | None = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    db: Session = Depends(get_db)
):

    repository = AlertRepository(db)

    return repository.get_all(
        acknowledged=acknowledged,
        skip=skip,
        limit=limit
    )

@router.get(
    "/{alert_id}",
    response_model=AlertResponse
)
def get_alert(
    alert_id: int,
    db: Session = Depends(get_db)
):

    repository = AlertRepository(db)

    alert = repository.get_by_id(alert_id)

    if alert is None:

        raise HTTPException(
            status_code=404,
            detail="Alert not found."
        )

    return alert

@router.patch(
    "/{alert_id}/acknowledge",
    response_model=AlertResponse
)
def acknowledge_alert(
    alert_id: int,
    db: Session = Depends(get_db)
):

    repository = AlertRepository(db)

    alert = repository.get_by_id(alert_id)

    if alert is None:

        raise HTTPException(
            status_code=404,
            detail="Alert not found."
        )

    alert = repository.acknowledge(alert)

    db.commit()

    return alert