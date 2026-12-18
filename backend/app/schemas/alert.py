from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

class AlertResponse(BaseModel):

    id: int

    prediction_id: int

    severity: Literal[
        "moderate",
        "high"
    ]

    message: str

    acknowledged: bool

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )