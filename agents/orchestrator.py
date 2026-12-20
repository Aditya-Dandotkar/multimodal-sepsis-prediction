"""Coordinate independent research inference agents.

No clinical alerts, multimodal fusion, external delivery
or automatic database persistence.
"""

from __future__ import annotations

import json
import logging

from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from uuid import uuid4

from agents.validation_agent import (
    ValidationAgent,
    ValidationResult,
)

from agents.preprocessing_agent import (
    PreprocessingAgent,
    PreprocessingResult,
)

from agents.prediction_agent import (
    PredictionAgent,
    PredictionResult,
)

from agents.risk_analysis_agent import (
    RiskAnalysisAgent,
    RiskAnalysisResult,
)

from agents.explanation_agent import (
    ExplanationAgent,
    ExplanationResult,
)

from agents.alert_agent import (
    AlertAgent,
    AlertResult,
)


logger = logging.getLogger(__name__)


@dataclass
class OrchestrationResult:
    """Complete research workflow outcome."""

    request_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    success: bool = False
    mode: str = ""
    status: str = "pending"

    failed_stage: str | None = None

    validation: dict[str, Any] | None = None
    preprocessing: dict[str, Any] | None = None
    prediction: dict[str, Any] | None = None
    risk_analysis: dict[str, Any] | None = None
    explanation: dict[str, Any] | None = None
    alerts: dict[str, Any] | None = None

    execution_trace: list[dict[str, Any]] = field(
        default_factory=list
    )

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:

        payload = {
            "request_id": self.request_id,
            "success": self.success,
            "mode": self.mode,
            "status": self.status,
            "failed_stage": self.failed_stage,
            "validation": self.validation,
            "preprocessing": self.preprocessing,
            "prediction": self.prediction,
            "risk_analysis": self.risk_analysis,
            "explanation": self.explanation,
            "alerts": self.alerts,
            "execution_trace": self.execution_trace,
            "errors": self.errors,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }

        return deepcopy(payload)


class AgentOrchestrator:
    """Execute the six-stage research workflow."""

    STAGES = (
        "validation",
        "preprocessing",
        "prediction",
        "risk_analysis",
        "explanation",
        "alerts",
    )

    DISCLAIMER = (
        "Research use only. Not clinically validated. "
        "Not intended for diagnosis or treatment decisions."
    )

    def __init__(
        self,
        validation_agent: ValidationAgent | None = None,
        preprocessing_agent: PreprocessingAgent | None = None,
        prediction_agent: PredictionAgent | None = None,
        risk_agent: RiskAnalysisAgent | None = None,
        explanation_agent: ExplanationAgent | None = None,
        alert_agent: AlertAgent | None = None,
    ) -> None:

        self.validation_agent = (
            validation_agent
            if validation_agent is not None
            else ValidationAgent()
        )

        self.preprocessing_agent = (
            preprocessing_agent
            if preprocessing_agent is not None
            else PreprocessingAgent(
                validator=self.validation_agent
            )
        )

        self.prediction_agent = (
            prediction_agent
            if prediction_agent is not None
            else PredictionAgent()
        )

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

        self.alert_agent = (
            alert_agent
            if alert_agent is not None
            else AlertAgent(
                risk_agent=self.risk_agent,
                explanation_agent=self.explanation_agent,
            )
        )

    @staticmethod
    def _add_warnings(
        result: OrchestrationResult,
        warnings: list[str],
    ) -> None:

        for warning in warnings:

            if warning not in result.warnings:

                result.warnings.append(warning)

    @staticmethod
    def _record_stage(
        result: OrchestrationResult,
        stage: str,
        success: bool,
        started_at: float,
    ) -> None:

        result.execution_trace.append({
            "stage": stage,
            "status": (
                "completed"
                if success
                else "failed"
            ),
            "duration_ms": round(
                (perf_counter() - started_at) * 1000,
                3,
            ),
        })

    def _fail(
        self,
        result: OrchestrationResult,
        stage: str,
        errors: list[str],
    ) -> OrchestrationResult:

        result.success = False
        result.status = "failed"
        result.failed_stage = stage

        result.errors.extend(
            errors or [f"{stage} failed."]
        )

        result.metadata[
            "workflow_completed"
        ] = False

        result.metadata[
            "completed_stages"
        ] = sum(
            item["status"] == "completed"
            for item in result.execution_trace
        )

        return result

    def _execute_stage(
        self,
        result: OrchestrationResult,
        stage: str,
        operation,
        expected_type,
        success_attribute: str = "success",
    ):

        started_at = perf_counter()

        try:

            output = operation()

            if not isinstance(
                output,
                expected_type,
            ):

                raise TypeError(
                    "Unexpected agent result type."
                )

            success = (
                getattr(
                    output,
                    success_attribute,
                ) is True
                and not output.errors
            )

            payload = output.to_dict()

            # Verify JSON compatibility before exposing
            # the stage response.

            payload = json.loads(
                json.dumps(
                    payload,
                    allow_nan=False,
                )
            )

            setattr(
                result,
                stage,
                payload,
            )

            self._add_warnings(
                result,
                output.warnings,
            )

            self._record_stage(
                result,
                stage,
                success,
                started_at,
            )

            if not success:

                self._fail(
                    result,
                    stage,
                    list(output.errors),
                )

                return None

            return output

        except Exception as exc:

            # Do not log patient inputs, image contents,
            # exception messages or local file paths.

            logger.warning(
                "Agent stage failed: %s (%s)",
                stage,
                type(exc).__name__,
            )

            self._record_stage(
                result,
                stage,
                False,
                started_at,
            )

            self._fail(
                result,
                stage,
                [
                    f"Unexpected failure in "
                    f"{stage} stage."
                ],
            )

            return None

    def run(
        self,
        clinical_data: Any = None,
        image_bytes: Any = None,
        mode: str = "clinical",
    ) -> OrchestrationResult:

        started_at = perf_counter()

        result = OrchestrationResult(
            status="running"
        )

        result.metadata.update({
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
            "clinical_alert_authorized": False,
            "clinical_alert_generated": False,
            "external_delivery_performed": False,
            "automatic_persistence_enabled": False,
            "records_saved": False,
            "explicit_save_required": True,
            "workflow_completed": False,
            "completed_stages": 0,
            "total_stages": len(self.STAGES),
            "disclaimer": self.DISCLAIMER,
        })

        if isinstance(mode, str):

            result.mode = mode.strip().lower()

        try:

            # Stage 1: Validation

            validation = self._execute_stage(
                result=result,
                stage="validation",
                operation=lambda: (
                    self.validation_agent.validate(
                        clinical_data=clinical_data,
                        image_bytes=image_bytes,
                        mode=mode,
                    )
                ),
                expected_type=ValidationResult,
                success_attribute="valid",
            )

            if validation is None:

                return result

            result.mode = validation.metadata.get(
                "mode",
                result.mode,
            )

            # Stage 2: Preprocessing

            prepared = self._execute_stage(
                result=result,
                stage="preprocessing",
                operation=lambda: (
                    self.preprocessing_agent.preprocess(
                        clinical_data=clinical_data,
                        image_bytes=image_bytes,
                        mode=result.mode,
                    )
                ),
                expected_type=PreprocessingResult,
            )

            if prepared is None:

                return result

            # Stage 3: Prediction

            prediction = self._execute_stage(
                result=result,
                stage="prediction",
                operation=lambda: (
                    self.prediction_agent.predict(
                        prepared
                    )
                ),
                expected_type=PredictionResult,
            )

            if prediction is None:

                return result

            # Stage 4: Risk analysis

            risk = self._execute_stage(
                result=result,
                stage="risk_analysis",
                operation=lambda: (
                    self.risk_agent.analyze(
                        prediction
                    )
                ),
                expected_type=RiskAnalysisResult,
            )

            if risk is None:

                return result

            # Stage 5: Explanation

            explanation = self._execute_stage(
                result=result,
                stage="explanation",
                operation=lambda: (
                    self.explanation_agent.explain(
                        prediction,
                        risk,
                    )
                ),
                expected_type=ExplanationResult,
            )

            if explanation is None:

                return result

            # Stage 6: Research notifications

            alerts = self._execute_stage(
                result=result,
                stage="alerts",
                operation=lambda: (
                    self.alert_agent.generate(
                        prediction,
                        risk,
                        explanation,
                    )
                ),
                expected_type=AlertResult,
            )

            if alerts is None:

                return result

            result.success = True
            result.status = "completed"

            result.metadata.update({
                "workflow_completed": True,
                "completed_stages": len(self.STAGES),
                "model_attribution_available": (
                    explanation.metadata.get(
                        "model_attribution_available",
                        False,
                    )
                ),
                "notification_count": len(
                    alerts.notifications
                ),
            })

            return result

        finally:

            executed = {
                item["stage"]
                for item in result.execution_trace
            }

            for stage in self.STAGES:

                if stage not in executed:

                    result.execution_trace.append({
                        "stage": stage,
                        "status": "skipped",
                        "duration_ms": 0.0,
                    })

            result.metadata[
                "total_duration_ms"
            ] = round(
                (perf_counter() - started_at) * 1000,
                3,
            )

    def run_clinical(
        self,
        hourly_rows: Any,
    ) -> OrchestrationResult:

        return self.run(
            clinical_data=hourly_rows,
            mode="clinical",
        )

    def run_imaging(
        self,
        image_bytes: Any,
    ) -> OrchestrationResult:

        return self.run(
            image_bytes=image_bytes,
            mode="imaging",
        )

    def get_status(self) -> dict[str, Any]:

        return {
            "orchestrator_initialized": True,
            "agents_initialized": len(self.STAGES),
            "stages": list(self.STAGES),
            "supported_modes": [
                "clinical",
                "imaging",
            ],
            "inference_service_initialized": (
                self.prediction_agent.service_initialized
            ),
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
            "clinical_alert_authorized": False,
            "runtime_explainability_verified": False,
            "automatic_persistence_enabled": False,
        }
