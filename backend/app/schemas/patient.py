from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)

class PatientBase(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    patient_code: str = Field(
        min_length=1,
        max_length=50
    )

    age: int = Field(ge=0, le=120)

    sex: Literal[
        "male",
        "female",
        "other",
        "unknown"
    ]

class PatientCreate(PatientBase):
    pass

class PatientUpdate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(
        default=None,
        ge=0,
        le=120
    )

    sex: Literal[
        "male",
        "female",
        "other",
        "unknown"
    ] | None = None

class PatientResponse(PatientBase):

    id: int
    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )