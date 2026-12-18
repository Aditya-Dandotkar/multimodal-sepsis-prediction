from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    AwareDatetime,
    model_validator
)

class ClinicalData(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    heart_rate: float = Field(gt=0, le=300)

    respiratory_rate: float = Field(
        gt=0,
        le=100
    )

    temperature: float = Field(
        ge=25,
        le=45
    )

    systolic_bp: float = Field(
        gt=0,
        le=300
    )

    diastolic_bp: float = Field(
        gt=0,
        le=200
    )

    oxygen_saturation: float = Field(
        ge=0,
        le=100
    )

    wbc_count: float | None = Field(
        default=None,
        ge=0
    )

    lactate: float | None = Field(
        default=None,
        ge=0
    )

    creatinine: float | None = Field(
        default=None,
        ge=0
    )

    platelet_count: float | None = Field(
        default=None,
        ge=0
    )

    bilirubin: float | None = Field(
        default=None,
        ge=0
    )

    @model_validator(mode="after")
    def validate_blood_pressure(self):

        if self.diastolic_bp > self.systolic_bp:

            raise ValueError(
                "Diastolic pressure cannot exceed "
                "systolic pressure."
            )

        return self

class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    patient_id: int = Field(gt=0)

    clinical_data: ClinicalData

    prediction_time: AwareDatetime

    clinical_observed_at: AwareDatetime

    image_observed_at: AwareDatetime

    @model_validator(mode="after")
    def validate_observation_times(self):

        if self.clinical_observed_at > self.prediction_time:

            raise ValueError(
                "Clinical observation occurs after "
                "prediction time."
            )

        if self.image_observed_at > self.prediction_time:

            raise ValueError(
                "Image observation occurs after "
                "prediction time."
            )

        return self

class PredictionResponse(BaseModel):

    id: int

    patient_id: int

    probability: float = Field(
        ge=0,
        le=1
    )

    risk_level: Literal[
        "low",
        "moderate",
        "high"
    ]

    explanation: dict | None = None

    model_version: str

    prediction_time: datetime

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )