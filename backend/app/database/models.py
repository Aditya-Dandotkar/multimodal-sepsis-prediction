from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Text,
    JSON,
    CheckConstraint
)

from sqlalchemy.orm import relationship

from backend.app.database.connection import Base

def utc_now():
    return datetime.now(timezone.utc)

class Patient(Base):

    __tablename__ = "patients"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    patient_code = Column(
        String(50),
        unique=True,
        nullable=False,
        index=True
    )

    age = Column(Integer, nullable=False)
    sex = Column(String(20), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False
    )

    predictions = relationship(
        "Prediction",
        back_populates="patient"
    )

class Prediction(Base):

    __tablename__ = "predictions"

    __table_args__ = (
        CheckConstraint(
            "probability >= 0 AND probability <= 1",
            name="valid_probability"
        ),
    )

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    patient_id = Column(
        Integer,
        ForeignKey("patients.id"),
        nullable=False,
        index=True
    )

    probability = Column(Float, nullable=False)

    risk_level = Column(
        String(20),
        nullable=False
    )

    clinical_data = Column(JSON, nullable=False)

    explanation = Column(JSON, nullable=True)

    model_version = Column(
        String(100),
        nullable=False
    )

    prediction_time = Column(
        DateTime(timezone=True),
        nullable=False
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False
    )

    patient = relationship(
        "Patient",
        back_populates="predictions"
    )

    alerts = relationship(
        "Alert",
        back_populates="prediction"
    )

class Alert(Base):

    __tablename__ = "alerts"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    prediction_id = Column(
        Integer,
        ForeignKey("predictions.id"),
        nullable=False,
        index=True
    )

    severity = Column(
        String(20),
        nullable=False
    )

    message = Column(Text, nullable=False)

    acknowledged = Column(
        Boolean,
        default=False,
        nullable=False
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False
    )

    prediction = relationship(
        "Prediction",
        back_populates="alerts"
    )