from datetime import datetime, timedelta, timezone

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status
)

from fastapi.security import OAuth2PasswordRequestForm

from jose import jwt

from pwdlib import PasswordHash

from pydantic import BaseModel

from backend.app.core.config import settings

from backend.app.dependencies import get_current_user

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)

password_hash = PasswordHash.recommended()

class TokenResponse(BaseModel):

    access_token: str
    token_type: str = "bearer"

@router.post("/login", response_model=TokenResponse)
def login(
    form: OAuth2PasswordRequestForm = Depends()
):

    if (
        len(settings.SECRET_KEY) < 32
        or not settings.ADMIN_PASSWORD_HASH
    ):

        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured."
        )

    try:

        valid_password = password_hash.verify(
            form.password,
            settings.ADMIN_PASSWORD_HASH
        )

    except Exception:

        valid_password = False

    if (
        form.username != settings.ADMIN_USERNAME
        or not valid_password
    ):

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    expires_at = (
        datetime.now(timezone.utc)
        + timedelta(
            minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES
        )
    )

    token = jwt.encode(
        {
            "sub": form.username,
            "exp": expires_at
        },
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM
    )

    return TokenResponse(
        access_token=token
    )

@router.get("/me")
def get_profile(
    username: str = Depends(get_current_user)
):

    return {
        "username": username
    }