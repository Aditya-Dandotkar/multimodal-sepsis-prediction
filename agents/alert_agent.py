"""Research-only notification generation.

No clinical alerts, external delivery or automatic persistence.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from agents.prediction_agent import PredictionResult

from agents.risk_analysis_agent import (
    RiskAnalysisAgent,
    RiskAnalysisResult,
)

from agents.explanation_agent import (
    ExplanationAgent,
    ExplanationResult,
)


@dataclass
class AlertResult:
    """Structured research notification outcome."""

    success: bool = False
    mode: str = ""

    notifications: list[dict[str, Any]] = field(
        default_factory=list
    )

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:

        self.success = False
        self.notifications.clear()
        self.errors.append(message)

    def to_dict(self) -> dict[str, Any]:

        return {
            "success": self.success,
            "mode": self.mode,
            "notifications": deepcopy(
                self.notifications
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metadata": deepcopy(self.metadata),
        }


class AlertAgent:
    """Generate in-application research notifications."""

    DISCLAIMER = (
        "Research notification only. "
        "Not clinically validated. "
        "Not intended for diagnosis or treatment decisions."
    )

    def __init__(
        self,
        risk_agent: RiskAnalysisAgent | None = None,
        explanation_agent: ExplanationAgent | None = None,
    ) -> None:

        self.risk_agent = (
            risk_agent
            if risk_agent is not None
            else RiskAnalysisAgent()
        )

        self.explanation_agent = (
            explanation_agent
            if explanation_agent is not None
            else ExplanationAgent(
                risk_agent=self.risk_agent
            )
        )

    def generate(
        self,
        prediction: PredictionResult,
        risk_analysis: RiskAnalysisResult | None = None,
        explanation: ExplanationResult | None = None,
    ) -> AlertResult:

        result = AlertResult()

        result.metadata.update({
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
            "clinical_alert_authorized": False,
            "clinical_alert_generated": False,
            "notification_generation_completed": False,
            "notification_count": 0,
            "external_delivery_enabled": False,
            "external_delivery_performed": False,
            "automatic_persistence_enabled": False,
            "records_saved": False,
            "disclaimer": self.DISCLAIMER,
        })

        if not isinstance(
            prediction,
            PredictionResult,
        ):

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
                "Notification blocked because prediction failed."
            )

            return result

        if prediction.mode not in {
            "clinical",
            "imaging",
        }:

            result.add_error(
                "Unsupported notification mode."
            )

            return result

        verified_risk = self.risk_agent.analyze(
            prediction
        )

        if not verified_risk.success:

            result.add_error(
                "Notification blocked because risk analysis failed."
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
                or risk_analysis.analysis != verified_risk.analysis
            ):

                result.add_error(
                    "Risk analysis does not match prediction."
                )

                return result

        verified_explanation = (
            self.explanation_agent.explain(
                prediction,
                verified_risk,
            )
        )

        if not verified_explanation.success:

            result.add_error(
                "Notification blocked because explanation failed."
            )

            return result

        if explanation is not None:

            if not isinstance(
                explanation,
                ExplanationResult,
            ):

                result.add_error(
                    "Invalid explanation input."
                )

                return result

            if (
                not explanation.success
                or explanation.errors
                or explanation.mode != prediction.mode
                or explanation.explanation !=
                verified_explanation.explanation
            ):

                result.add_error(
                    "Explanation does not match prediction."
                )

                return result

        for warning in (
            verified_risk.warnings
            + verified_explanation.warnings
        ):

            if warning not in result.warnings:

                result.warnings.append(warning)

        try:

            if prediction.mode == "clinical":

                notification = (
                    self._clinical_notification(
                        verified_risk.analysis
                    )
                )

            else:

                notification = (
                    self._imaging_notification()
                )

        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
        ):

            result.add_error(
                "Unable to generate research notification."
            )

            return result

        result.notifications.append(notification)

        result.success = True

        result.metadata.update({
            "notification_generation_completed": True,
            "notification_count": len(
                result.notifications
            ),
        })

        return result

    def _base_notification(
        self,
        code: str,
        title: str,
        message: str,
        level: str,
        mode: str,
    ) -> dict[str, Any]:

        return {
            "code": code,
            "title": title,
            "message": message,
            "level": level,
            "mode": mode,
            "category": "research_notification",
            "research_only": True,
            "clinically_validated": False,
            "clinical_alert": False,
            "requires_clinical_action": False,
            "external_delivery": False,
            "persisted": False,
            "disclaimer": self.DISCLAIMER,
        }

    def _clinical_notification(
        self,
        analysis: dict[str, Any],
    ) -> dict[str, Any]:

        latest = analysis["latest_probability"]

        threshold = analysis["research_threshold"]

        decision = analysis[
            "above_research_threshold"
        ]

        if (
            type(decision) is not bool
            or decision != (latest >= threshold)
        ):

            raise ValueError(
                "Invalid threshold decision."
            )

        if decision:

            notification = self._base_notification(
                code="RESEARCH_THRESHOLD_REACHED",
                title="Research threshold reached",
                message=(
                    "The latest calibrated hourly model "
                    "probability meets or exceeds the "
                    "frozen research threshold. "
                    "This does not establish a diagnosis."
                ),
                level="research_warning",
                mode="clinical",
            )

        else:

            notification = self._base_notification(
                code="BELOW_RESEARCH_THRESHOLD",
                title="Below research threshold",
                message=(
                    "The latest calibrated hourly model "
                    "probability is below the frozen "
                    "research threshold. "
                    "This does not rule out sepsis."
                ),
                level="information",
                mode="clinical",
            )

        notification["details"] = {
            "latest_probability": latest,
            "research_threshold": threshold,
            "above_research_threshold": decision,
            "overall_trend": analysis[
                "overall_trend"
            ],
            "observation_count": analysis[
                "observation_count"
            ],
            "threshold_crossings": analysis[
                "threshold_crossings"
            ],
            "consecutive_observations_at_or_above_threshold": (
                analysis[
                    "consecutive_observations_at_or_above_threshold"
                ]
            ),
            "clinical_risk_category": None,
        }

        return notification

    def _imaging_notification(
        self,
    ) -> dict[str, Any]:

        notification = self._base_notification(
            code="IMAGING_RESEARCH_COMPLETED",
            title="Imaging analysis completed",
            message=(
                "Independent chest X-ray finding scores "
                "are available. Imaging findings do not "
                "establish sepsis risk."
            ),
            level="information",
            mode="imaging",
        )

        notification["details"] = {
            "sepsis_score_available": False,
            "latest_probability": None,
            "research_threshold": None,
            "above_research_threshold": None,
            "clinical_risk_category": None,
            "localization_validated": False,
        }

        return notification
