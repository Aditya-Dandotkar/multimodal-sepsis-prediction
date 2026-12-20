"""Prediction coordination for independent research inference."""

from __future__ import annotations

import json
import logging
import math
import threading

from dataclasses import dataclass, field
from typing import Any, Protocol

from agents.preprocessing_agent import PreprocessingResult


logger = logging.getLogger(__name__)


class InferenceService(Protocol):
    """Interface provided by the existing ML service."""

    def predict(
        self,
        *,
        rows: Any = None,
        image_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        ...


@dataclass
class PredictionResult:
    """Structured prediction outcome."""

    success: bool = False
    mode: str = ""

    response: dict[str, Any] | None = field(
        default=None,
        repr=False,
    )

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.success = False
        self.errors.append(message)

    def to_dict(self) -> dict[str, Any]:

        return {
            "success": self.success,
            "mode": self.mode,
            "response": (
                json.loads(json.dumps(self.response, allow_nan=False))
                if self.response is not None
                else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


class PredictionAgent:
    """Coordinate existing trained model inference.

    This agent does not train models, calculate independent
    thresholds or generate fallback probabilities.
    """

    def __init__(
        self,
        service: InferenceService | None = None,
    ) -> None:

        self._service = service
        self._initialization_lock = threading.Lock()

    @property
    def service_initialized(self) -> bool:
        return self._service is not None

    def _get_service(self) -> InferenceService:

        with self._initialization_lock:

            if self._service is None:

                from ml.inference.prediction_service import (
                    PredictionService,
                )

                self._service = PredictionService()

            return self._service

    @staticmethod
    def _is_probability(value: Any) -> bool:

        return (
            type(value) in (int, float)
            and 0 <= value <= 1
            and math.isfinite(value)
        )

    def predict(
        self,
        prepared: PreprocessingResult,
    ) -> PredictionResult:

        result = PredictionResult()

        result.metadata.update({
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
            "inference_completed": False,
        })

        if not isinstance(prepared, PreprocessingResult):
            result.add_error(
                "Expected a PreprocessingResult instance."
            )
            return result

        result.mode = prepared.mode
        result.warnings.extend(prepared.warnings)

        if not prepared.success or prepared.errors:
            result.add_error(
                "Prediction blocked because preprocessing failed."
            )
            return result

        if prepared.mode not in {"clinical", "imaging"}:
            result.add_error(
                "Unsupported prediction mode. Fusion is disabled."
            )
            return result

        try:

            kwargs = prepared.to_prediction_kwargs()

        except (ValueError, TypeError):

            result.add_error(
                "Invalid prepared prediction inputs."
            )
            return result

        try:

            service = self._get_service()

        except Exception as exc:

            logger.error(
                "Inference initialization failed: %s",
                type(exc).__name__,
            )

            result.add_error(
                "Trained research inference service is unavailable."
            )
            return result

        try:

            response = service.predict(**kwargs)

        except Exception as exc:

            logger.warning(
                "Research inference failed: %s",
                type(exc).__name__,
            )

            result.add_error(
                "Research inference failed or input was rejected."
            )
            return result

        try:

            self._validate_response(
                response=response,
                mode=prepared.mode,
                expected_hours=(
                    len(kwargs["rows"])
                    if prepared.mode == "clinical"
                    else None
                ),
            )

            safe_response = json.loads(
                json.dumps(response, allow_nan=False)
            )

        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
        ):

            result.add_error(
                "Invalid research inference response."
            )
            return result

        result.response = safe_response
        result.success = True

        result.metadata.update({
            "inference_completed": True,
            "service_initialized": True,
            "calibrated": safe_response["calibrated"],
            "task": safe_response["task"],
        })

        return result

    def _validate_response(
        self,
        response: Any,
        mode: str,
        expected_hours: int | None,
    ) -> None:

        if not isinstance(response, dict):
            raise ValueError("Expected dictionary response.")

        if response.get("research_only") is not True:
            raise ValueError("Research status missing.")

        if response.get("clinically_validated") is not False:
            raise ValueError("Invalid clinical validation status.")

        if response.get("fusion_enabled") is not False:
            raise ValueError("Unexpected fusion status.")

        payload = response.get("result")

        if not isinstance(payload, dict) or not payload:
            raise ValueError("Invalid result payload.")

        if mode == "clinical":

            if response.get("task") != "Hourly PhysioNet label":
                raise ValueError("Unexpected clinical task.")

            if response.get("calibrated") is not True:
                raise ValueError("Clinical calibration missing.")

            self._validate_clinical_response(
                response,
                payload,
                expected_hours,
            )

        elif mode == "imaging":

            if response.get("task") != "NIH X-ray findings":
                raise ValueError("Unexpected imaging task.")

            if response.get("calibrated") is not False:
                raise ValueError("Unexpected imaging calibration.")

            if (
                "threshold" in response
                or "above_research_threshold" in response
            ):
                raise ValueError(
                    "Clinical threshold supplied for imaging."
                )

        else:

            raise ValueError("Unsupported response mode.")

    def _validate_clinical_response(
        self,
        response: dict[str, Any],
        payload: dict[str, Any],
        expected_hours: int | None,
    ) -> None:

        latest = payload.get("latest_probability")
        hourly = payload.get("hourly_probabilities")
        threshold = response.get("threshold")

        if not self._is_probability(latest):
            raise ValueError("Invalid latest probability.")

        if not self._is_probability(threshold):
            raise ValueError("Invalid research threshold.")

        if not isinstance(hourly, list) or not hourly:
            raise ValueError("Missing hourly probabilities.")

        if len(hourly) != expected_hours:
            raise ValueError("Hourly prediction count mismatch.")

        if not all(
            self._is_probability(value)
            for value in hourly
        ):
            raise ValueError("Invalid hourly probability.")

        if not math.isclose(
            latest,
            hourly[-1],
            rel_tol=1e-5,
            abs_tol=1e-8,
        ):
            raise ValueError("Latest probability mismatch.")

        above_threshold = response.get(
            "above_research_threshold"
        )

        if type(above_threshold) is not bool:
            raise ValueError("Invalid threshold decision.")

        if above_threshold != (latest >= threshold):
            raise ValueError("Threshold decision mismatch.")
