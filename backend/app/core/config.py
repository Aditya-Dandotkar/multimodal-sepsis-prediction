from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):

    APP_NAME: str = "Multimodal Sepsis Prediction System"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    API_PREFIX: str = "/api/v1"

    DATABASE_URL: str = (
        f"sqlite:///{BASE_DIR / 'sepsis.db'}"
    )

    SECRET_KEY: str = ""
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD_HASH: str = ""

    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ]

    MODEL_PATH: Path = (
        BASE_DIR / "ml" / "artifacts" / "model.pt"
    )

    LOW_RISK_THRESHOLD: float = Field(
        default=0.30, gt=0, lt=1
    )

    HIGH_RISK_THRESHOLD: float = Field(
        default=0.70, gt=0, lt=1
    )

    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @model_validator(mode="after")
    def validate_thresholds(self):
        if self.LOW_RISK_THRESHOLD >= self.HIGH_RISK_THRESHOLD:
            raise ValueError(
                "Low risk threshold must be below high risk threshold."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()