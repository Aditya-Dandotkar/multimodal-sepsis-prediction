"""Structured explanations for independent research predictions."""

from __future__ import annotations

import math

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from agents.prediction_agent import PredictionResult

from agents.risk_analysis_agent import (
    RiskAnalysisAgent,
    RiskAnalysisResult,
)


@dataclass
class ExplanationResult:
    """Structured research explanation outcome."""

    success: bool = False
    mode: str = ""

    explanation: dict[str, Any] = field(
        default_factory=dict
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
            "explanation": deepcopy(self.explanation),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metadata": deepcopy(self.metadata),
        }


class ExplanationAgent:
    """Explain research prediction outputs.

    Descriptive explanations are not model attributions.

    Patient-specific SHAP and Grad-CAM require verified
    integration with the trained inference pipeline.
    """

    DISCLAIMER = (
        "Research use only. Not clinically validated. "
        "Not intended for diagnosis or treatment decisions."
    )

    def __init__(
        self,
        risk_agent: RiskAnalysisAgent | None = None,
    ) -> None:

        self.risk_agent = (
            risk_agent
            if risk_agent is not None
            else RiskAnalysisAgent()
        )

    def explain(
        self,
        prediction: PredictionResult,
        risk_analysis: RiskAnalysisResult | None = None,
    ) -> ExplanationResult:

        result = ExplanationResult()

        result.metadata.update({
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
            "clinical_alert_authorized": False,
            "explanation_completed": False,
            "model_attribution_available": False,
            "runtime_explainer_verified": False,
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
                "Explanation blocked because prediction failed."
            )

            return result

        if prediction.mode not in {
            "clinical",
            "imaging",
        }:

            result.add_error(
                "Unsupported explanation mode."
            )

            return result

        # Recompute analysis to verify that supplied analysis
        # corresponds to the current prediction.

        verified = self.risk_agent.analyze(prediction)

        if not verified.success:

            result.add_error(
                "Prediction could not be verified for explanation."
            )

            return result

        if risk_analysis is not None:

            if not isinstance(
                risk_analysis,
                RiskAnalysisResult,
            ):

                result.add_error(
                    "Invalid risk analysis input."
                )

                return result

            if (
                not risk_analysis.success
                or risk_analysis.errors
                or risk_analysis.mode != prediction.mode
            ):

                result.add_error(
                    "Risk analysis is invalid or incompatible."
                )

                return result

            if risk_analysis.analysis != verified.analysis:

                result.add_error(
                    "Risk analysis does not match prediction."
                )

                return result

        analysis = verified.analysis

        for warning in verified.warnings:

            if warning not in result.warnings:
                result.warnings.append(warning)

        try:

            if prediction.mode == "clinical":

                result.explanation = (
                    self._explain_clinical(analysis)
                )

            else:

                result.explanation = (
                    self._explain_imaging(analysis)
                )

        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
        ):

            result.add_error(
                "Unable to explain research prediction."
            )

            return result

        result.warnings.append(
            "Patient-specific model attribution is unavailable "
            "until trained runtime integration is verified."
        )

        result.success = True

        result.metadata.update({
            "explanation_completed": True,
            "explanation_type": "descriptive",
            "task": prediction.response.get("task"),
            "calibrated": prediction.response.get(
                "calibrated"
            ),
        })

        return result

    @staticmethod
    def _format_probability(value: float) -> str:

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):

            raise ValueError("Invalid probability.")

        return f"{value * 100:.4f}%"

    def _explain_clinical(
        self,
        analysis: dict[str, Any],
    ) -> dict[str, Any]:

        latest = analysis["latest_probability"]
        threshold = analysis["research_threshold"]
        decision = analysis["above_research_threshold"]
        count = analysis["observation_count"]
        trend = analysis["overall_trend"]

        latest_text = self._format_probability(latest)

        threshold_text = self._format_probability(
            threshold
        )

        if decision:

            threshold_message = (
                "The latest model probability meets or "
                "exceeds the frozen research threshold."
            )

        else:

            threshold_message = (
                "The latest model probability is below "
                "the frozen research threshold."
            )

        trend_messages = {
            "increasing": (
                "The final model probability is higher "
                "than the first recorded probability."
            ),
            "decreasing": (
                "The final model probability is lower "
                "than the first recorded probability."
            ),
            "unchanged": (
                "The first and final model probabilities "
                "are approximately equal."
            ),
            "insufficient_history": (
                "Only one observation is available. "
                "A temporal trend cannot be established."
            ),
        }

        if trend not in trend_messages:

            raise ValueError("Unsupported trend.")

        change = analysis["overall_probability_change"]

        return {
            "explanation_type": "descriptive",
            "summary": (
                f"The latest calibrated hourly model "
                f"probability is {latest_text}. "
                f"The frozen research threshold is "
                f"{threshold_text}."
            ),
            "latest_probability": latest,
            "research_threshold": threshold,
            "above_research_threshold": decision,
            "threshold_explanation": threshold_message,
            "observation_count": count,
            "overall_trend": trend,
            "trend_explanation": trend_messages[trend],
            "overall_change_percentage_points": (
                change * 100
                if change is not None
                else None
            ),
            "threshold_crossings": analysis[
                "threshold_crossings"
            ],
            "consecutive_observations_at_or_above_threshold": (
                analysis[
                    "consecutive_observations_at_or_above_threshold"
                ]
            ),
            "model_attribution": {
                "available": False,
                "method": "GradientSHAP",
                "implementation_available": True,
                "runtime_verified": False,
                "explanation_space": "logit",
                "feature_contributions": None,
                "hourly_importance": None,
                "reason": (
                    "Patient-specific SHAP requires the "
                    "same trained model, fitted preprocessing "
                    "and compatible real training references."
                ),
            },
            "limitations": [
                "The model estimates the hourly PhysioNet label.",
                "Threshold status does not establish diagnosis.",
                "Probability trends do not establish deterioration.",
                "Descriptive summaries are not SHAP attributions.",
                "Below-threshold output does not rule out sepsis.",
            ],
            "disclaimer": self.DISCLAIMER,
        }

    def _explain_imaging(
        self,
        analysis: dict[str, Any],
    ) -> dict[str, Any]:

        return {
            "explanation_type": "descriptive",
            "summary": (
                "The imaging model produces independent "
                "chest X-ray finding scores."
            ),
            "sepsis_score_available": False,
            "latest_probability": None,
            "research_threshold": None,
            "threshold_explanation": (
                "The clinical research threshold does "
                "not apply to imaging findings."
            ),
            "findings": deepcopy(
                analysis["findings"]
            ),
            "findings_schema_verified": False,
            "model_attribution": {
                "available": False,
                "method": "Grad-CAM",
                "implementation_available": True,
                "runtime_verified": False,
                "target_class": None,
                "heatmap": None,
                "overlay": None,
                "localization_validated": False,
                "reason": (
                    "Patient-specific Grad-CAM requires "
                    "verified trained-model, image-transform "
                    "and target-class integration."
                ),
            },
            "limitations": [
                "Imaging finding scores are uncalibrated.",
                "Imaging findings do not establish sepsis risk.",
                "Grad-CAM is not validated disease localization.",
                "No patient-specific heatmap has been generated.",
                "Multimodal fusion remains disabled.",
            ],
            "disclaimer": self.DISCLAIMER,
        }
