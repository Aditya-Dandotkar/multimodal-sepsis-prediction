"""Research risk analysis for independent model predictions."""

from __future__ import annotations

import math
import statistics
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from agents.prediction_agent import PredictionResult


@dataclass
class RiskAnalysisResult:
    """Structured research risk analysis outcome."""

    success: bool = False
    mode: str = ""

    analysis: dict[str, Any] = field(default_factory=dict)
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
            "analysis": deepcopy(self.analysis),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metadata": deepcopy(self.metadata),
        }


class RiskAnalysisAgent:
    """Analyze research model outputs without clinical diagnosis."""

    DISCLAIMER = (
        "Research output only. Not clinically validated. "
        "Not intended for diagnosis or treatment decisions."
    )

    @staticmethod
    def _is_probability(value: Any) -> bool:
        return (
            type(value) in (int, float)
            and 0 <= value <= 1
            and math.isfinite(value)
        )

    def analyze(
        self,
        prediction: PredictionResult,
    ) -> RiskAnalysisResult:

        result = RiskAnalysisResult()

        result.metadata.update({
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
            "analysis_completed": False,
            "clinical_alert_authorized": False,
            "disclaimer": self.DISCLAIMER,
        })

        if not isinstance(prediction, PredictionResult):
            result.add_error(
                "Expected a PredictionResult instance."
            )
            return result

        result.mode = prediction.mode
        result.warnings.extend(prediction.warnings)

        if (
            not prediction.success
            or prediction.errors
            or prediction.response is None
        ):
            result.add_error(
                "Risk analysis blocked because prediction failed."
            )
            return result

        response = prediction.response

        if not isinstance(response, dict):
            result.add_error(
                "Invalid prediction response."
            )
            return result

        if (
            response.get("research_only") is not True
            or response.get("clinically_validated") is not False
            or response.get("fusion_enabled") is not False
        ):
            result.add_error(
                "Unexpected research safety status."
            )
            return result

        try:

            if prediction.mode == "clinical":

                result.analysis = self._analyze_clinical(
                    response
                )

            elif prediction.mode == "imaging":

                result.analysis = self._analyze_imaging(
                    response
                )

            else:

                result.add_error(
                    "Unsupported risk analysis mode."
                )
                return result

        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
        ):

            result.add_error(
                "Invalid research prediction data."
            )
            return result

        result.success = True

        result.metadata.update({
            "analysis_completed": True,
            "task": response.get("task"),
            "calibrated": response.get("calibrated"),
        })

        return result

    def _analyze_clinical(
        self,
        response: dict[str, Any],
    ) -> dict[str, Any]:

        if response.get("task") != "Hourly PhysioNet label":
            raise ValueError("Unexpected clinical task.")

        if response.get("calibrated") is not True:
            raise ValueError("Calibration is required.")

        payload = response.get("result")

        if not isinstance(payload, dict):
            raise ValueError("Invalid clinical payload.")

        latest = payload.get("latest_probability")
        hourly = payload.get("hourly_probabilities")
        threshold = response.get("threshold")
        decision = response.get("above_research_threshold")

        if not self._is_probability(latest):
            raise ValueError("Invalid latest probability.")

        if not self._is_probability(threshold):
            raise ValueError("Invalid threshold.")

        if not isinstance(hourly, list) or not hourly:
            raise ValueError("Missing probability history.")

        if not all(
            self._is_probability(value)
            for value in hourly
        ):
            raise ValueError("Invalid probability history.")

        if not math.isclose(
            latest,
            hourly[-1],
            rel_tol=1e-5,
            abs_tol=1e-8,
        ):
            raise ValueError("Latest probability mismatch.")

        if (
            type(decision) is not bool
            or decision != (latest >= threshold)
            or decision != (hourly[-1] >= threshold)
        ):
            raise ValueError("Threshold decision mismatch.")

        probabilities = [
            float(value)
            for value in hourly
        ]

        threshold = float(threshold)
        latest = float(latest)

        count = len(probabilities)

        above_count = sum(
            value >= threshold
            for value in probabilities
        )

        consecutive = 0

        for value in reversed(probabilities):

            if value < threshold:
                break

            consecutive += 1

        crossings = sum(
            previous < threshold <= current
            for previous, current in zip(
                probabilities,
                probabilities[1:],
            )
        )

        if count == 1:

            trend = "insufficient_history"
            overall_change = None
            latest_change = None

        else:

            overall_change = (
                probabilities[-1] - probabilities[0]
            )

            latest_change = (
                probabilities[-1] - probabilities[-2]
            )

            if math.isclose(
                overall_change,
                0.0,
                rel_tol=0.0,
                abs_tol=1e-8,
            ):
                trend = "unchanged"

            elif overall_change > 0:
                trend = "increasing"

            else:
                trend = "decreasing"

        return {
            "analysis_type": "clinical_research",
            "sepsis_score_available": True,
            "latest_probability": latest,
            "research_threshold": threshold,
            "above_research_threshold": decision,
            "threshold_status": (
                "at_or_above_threshold"
                if decision
                else "below_threshold"
            ),
            "observation_count": count,
            "hourly_probabilities": probabilities,
            "peak_probability": max(probabilities),
            "minimum_probability": min(probabilities),
            "mean_probability": statistics.fmean(
                probabilities
            ),
            "overall_trend": trend,
            "overall_probability_change": overall_change,
            "latest_probability_change": latest_change,
            "threshold_crossings": crossings,
            "observations_at_or_above_threshold": above_count,
            "consecutive_observations_at_or_above_threshold": (
                consecutive
            ),
            "threshold_observation_fraction": (
                above_count / count
            ),
            "trend_definition": "first_to_last_probability",
            "clinical_risk_category": None,
            "clinical_alert_authorized": False,
        }

    def _analyze_imaging(
        self,
        response: dict[str, Any],
    ) -> dict[str, Any]:

        if response.get("task") != "NIH X-ray findings":
            raise ValueError("Unexpected imaging task.")

        if response.get("calibrated") is not False:
            raise ValueError("Unexpected calibration status.")

        if (
            "threshold" in response
            or "above_research_threshold" in response
        ):
            raise ValueError(
                "Clinical threshold cannot be used for imaging."
            )

        findings = response.get("result")

        if not isinstance(findings, dict) or not findings:
            raise ValueError("Missing imaging findings.")

        return {
            "analysis_type": "independent_imaging_research",
            "sepsis_score_available": False,
            "latest_probability": None,
            "research_threshold": None,
            "above_research_threshold": None,
            "threshold_status": "not_applicable",
            "clinical_risk_category": None,
            "clinical_alert_authorized": False,
            "findings": deepcopy(findings),
            "findings_schema_verified": False,
            "message": (
                "Imaging findings are independent research "
                "outputs and do not establish sepsis risk."
            ),
        }
