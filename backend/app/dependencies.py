from fastapi import (
    Depends,
    HTTPException,
    Request,
    status
)

from fastapi.security import OAuth2PasswordBearer

from jose import JWTError, jwt

from sqlalchemy.orm import Session

from backend.app.core.config import settings

from backend.app.database.connection import get_db

from backend.app.services.patient_service import (
    PatientService
)

from backend.app.services.prediction_service import (
    PredictionService
)

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_PREFIX}/auth/login"
)

def get_current_user(
    token: str = Depends(oauth2_scheme)
):

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired access token.",
        headers={"WWW-Authenticate": "Bearer"}
    )

    if len(settings.SECRET_KEY) < 32:

        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured."
        )

    try:

        payload = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.ALGORITHM],
            options={
                "require_exp": True,
                "require_sub": True
            }
        )

        username = payload.get("sub")

        if username != settings.ADMIN_USERNAME:
            raise credentials_exception

        return username

    except JWTError:

        raise credentials_exception

def get_patient_service(
    db: Session = Depends(get_db)
):

    return PatientService(db)

def get_prediction_service(
    request: Request,
    db: Session = Depends(get_db)
):

    predictor = getattr(
        request.app.state,
        "predictor",
        None
    )

    return PredictionService(
        db=db,
        predictor=predictor
    )