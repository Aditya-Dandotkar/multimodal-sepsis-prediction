"""Permanent regression tests for the research agent pipeline.

Uses mock inference services. No trained models, datasets,
external APIs or database connections are required.

Run:
    python -m unittest agents.test_agents -v
"""

from __future__ import annotations

import json
import math
import unittest

from copy import deepcopy
from uuid import UUID

from agents.validation_agent import ValidationAgent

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

from agents.orchestrator import (
    AgentOrchestrator,
    OrchestrationResult,
)


THRESHOLD = 0.017093210518970416

# Header-only fixture for mock inference.
# This is not a decodable medical image.

IMAGE_FIXTURE = (
    b"\x89PNG\r\n\x1a\n"
    + b"mock-image-fixture"
)


def make_rows(count=3):

    rows = []

    for hour in range(1, count + 1):

        row = {
            name: None
            for name in
            ValidationAgent.CLINICAL_FEATURES
        }

        row.update({
            "HR": 85.0 + hour,
            "O2Sat": 97.0,
            "Temp": 37.0,
            "SBP": 120.0,
            "MAP": 85.0,
            "Resp": 18.0,
            "Age": 55.0,
            "Gender": 1,
            "ICULOS": hour,
        })

        rows.append(row)

    return rows


def clinical_response(
    scores,
    threshold=THRESHOLD,
):

    return {
        "task": "Hourly PhysioNet label",
        "calibrated": True,
        "research_only": True,
        "clinically_validated": False,
        "fusion_enabled": False,
        "threshold": threshold,
        "above_research_threshold": (
            scores[-1] >= threshold
        ),
        "result": {
            "latest_probability": scores[-1],
            "hourly_probabilities": list(scores),
        },
    }


def imaging_response():

    return {
        "task": "NIH X-ray findings",
        "calibrated": False,
        "research_only": True,
        "clinically_validated": False,
        "fusion_enabled": False,
        "result": {
            "test_finding": 0.35,
        },
    }


def clinical_prediction(
    scores=None,
    threshold=THRESHOLD,
):

    if scores is None:

        scores = [0.005, 0.025, 0.040]

    return PredictionResult(
        success=True,
        mode="clinical",
        response=clinical_response(
            scores,
            threshold,
        ),
    )


def imaging_prediction():

    return PredictionResult(
        success=True,
        mode="imaging",
        response=imaging_response(),
    )


class MockInferenceService:

    def __init__(self):

        self.calls = []

    def predict(
        self,
        *,
        rows=None,
        image_bytes=None,
    ):

        self.calls.append({
            "rows": deepcopy(rows),
            "image_bytes": image_bytes,
        })

        if (rows is None) == (
            image_bytes is None
        ):

            raise ValueError(
                "Expected exactly one input."
            )

        if rows is not None:

            scores = [
                min(0.01 + index * 0.02, 1.0)
                for index in range(len(rows))
            ]

            return clinical_response(scores)

        return imaging_response()


class FixedResponseService:

    def __init__(self, response):

        self.response = response

    def predict(self, **kwargs):

        return deepcopy(self.response)


class FailingInferenceService:

    def predict(self, **kwargs):

        raise RuntimeError(
            "PRIVATE_INTERNAL_ERROR"
        )


class FailingPreprocessor(
    PreprocessingAgent
):

    def preprocess(self, **kwargs):

        result = PreprocessingResult()

        result.add_error(
            "Controlled preprocessing failure."
        )

        return result


class FailingRiskAgent(
    RiskAnalysisAgent
):

    def analyze(self, prediction):

        result = RiskAnalysisResult()

        result.add_error(
            "Controlled risk analysis failure."
        )

        return result


class FailingExplanationAgent(
    ExplanationAgent
):

    def explain(self, *args, **kwargs):

        result = ExplanationResult()

        result.add_error(
            "Controlled explanation failure."
        )

        return result


class FailingAlertAgent(
    AlertAgent
):

    def generate(self, *args, **kwargs):

        result = AlertResult()

        result.add_error(
            "Controlled notification failure."
        )

        return result


class TestValidationAgent(unittest.TestCase):

    def setUp(self):

        self.agent = ValidationAgent()

    def test_01_exact_feature_count(self):

        self.assertEqual(
            len(self.agent.CLINICAL_FEATURES),
            40,
        )

    def test_02_valid_clinical_input(self):

        result = self.agent.validate(
            clinical_data=make_rows()
        )

        self.assertTrue(result.valid)

    def test_03_empty_input(self):

        self.assertFalse(
            self.agent.validate(
                clinical_data=[]
            ).valid
        )

    def test_04_missing_feature(self):

        rows = make_rows()

        del rows[0]["HR"]

        self.assertFalse(
            self.agent.validate(
                clinical_data=rows
            ).valid
        )

    def test_05_unknown_feature(self):

        rows = make_rows()

        rows[0]["unknown"] = 1

        self.assertFalse(
            self.agent.validate(
                clinical_data=rows
            ).valid
        )

    def test_06_target_leakage(self):

        rows = make_rows()

        rows[0]["SepsisLabel"] = 1

        self.assertFalse(
            self.agent.validate(
                clinical_data=rows
            ).valid
        )

    def test_07_nonfinite_values(self):

        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
        ):

            with self.subTest(value=value):

                rows = make_rows()

                rows[0]["HR"] = value

                self.assertFalse(
                    self.agent.validate(
                        clinical_data=rows
                    ).valid
                )

    def test_08_boolean_rejected(self):

        rows = make_rows()

        rows[0]["HR"] = True

        self.assertFalse(
            self.agent.validate(
                clinical_data=rows
            ).valid
        )

    def test_09_nonconsecutive_hours(self):

        rows = make_rows()

        rows[1]["ICULOS"] = 5

        self.assertFalse(
            self.agent.validate(
                clinical_data=rows
            ).valid
        )

    def test_10_missing_hour(self):

        rows = make_rows()

        rows[0]["ICULOS"] = None

        self.assertFalse(
            self.agent.validate(
                clinical_data=rows
            ).valid
        )

    def test_11_image_header_accepted(self):

        self.assertTrue(
            self.agent.validate(
                image_bytes=IMAGE_FIXTURE,
                mode="imaging",
            ).valid
        )

    def test_12_invalid_image_header(self):

        self.assertFalse(
            self.agent.validate(
                image_bytes=b"invalid",
                mode="imaging",
            ).valid
        )

    def test_13_image_path_rejected(self):

        self.assertFalse(
            self.agent.validate(
                image_bytes="patient.png",
                mode="imaging",
            ).valid
        )

    def test_14_mixed_inputs_rejected(self):

        self.assertFalse(
            self.agent.validate(
                clinical_data=make_rows(),
                image_bytes=IMAGE_FIXTURE,
            ).valid
        )

    def test_15_fusion_rejected(self):

        self.assertFalse(
            self.agent.validate(
                clinical_data=make_rows(),
                mode="multimodal",
            ).valid
        )


class TestPreprocessingAgent(unittest.TestCase):

    def setUp(self):

        self.agent = PreprocessingAgent()

    def test_01_clinical_preparation(self):

        result = self.agent.preprocess(
            clinical_data=make_rows()
        )

        self.assertTrue(result.success)

    def test_02_feature_order(self):

        result = self.agent.preprocess(
            clinical_data=make_rows()
        )

        self.assertEqual(
            tuple(result.rows[0]),
            ValidationAgent.CLINICAL_FEATURES,
        )

    def test_03_missing_values_preserved(self):

        result = self.agent.preprocess(
            clinical_data=make_rows()
        )

        self.assertIsNone(
            result.rows[0]["EtCO2"]
        )

    def test_04_original_input_unchanged(self):

        rows = make_rows()

        original = deepcopy(rows)

        result = self.agent.preprocess(
            clinical_data=rows
        )

        result.rows[0]["HR"] = 100

        self.assertEqual(rows, original)

    def test_05_prediction_kwargs(self):

        rows = make_rows()

        result = self.agent.preprocess(
            clinical_data=rows
        )

        self.assertEqual(
            result.to_prediction_kwargs(),
            {"rows": rows},
        )

    def test_06_imaging_bytes_preserved(self):

        result = self.agent.preprocess(
            image_bytes=IMAGE_FIXTURE,
            mode="imaging",
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.to_prediction_kwargs(),
            {"image_bytes": IMAGE_FIXTURE},
        )

    def test_07_failed_input_blocked(self):

        result = self.agent.preprocess(
            clinical_data=[]
        )

        self.assertFalse(result.success)

        with self.assertRaises(ValueError):

            result.to_prediction_kwargs()

    def test_08_summary_excludes_raw_inputs(self):

        result = self.agent.preprocess(
            clinical_data=make_rows()
        )

        payload = result.to_dict()

        self.assertNotIn("rows", payload)

        self.assertNotIn("image_bytes", payload)

        json.dumps(payload, allow_nan=False)


class TestPredictionAgent(unittest.TestCase):

    def setUp(self):

        self.preprocessor = PreprocessingAgent()

        self.prepared = (
            self.preprocessor.preprocess(
                clinical_data=make_rows()
            )
        )

        self.service = MockInferenceService()

        self.agent = PredictionAgent(
            service=self.service
        )

    def test_01_lazy_initialization(self):

        self.assertFalse(
            PredictionAgent().service_initialized
        )

    def test_02_clinical_prediction(self):

        self.assertTrue(
            self.agent.predict(
                self.prepared
            ).success
        )

    def test_03_service_reused(self):

        self.agent.predict(self.prepared)

        self.agent.predict(self.prepared)

        self.assertEqual(
            len(self.service.calls),
            2,
        )

    def test_04_imaging_prediction(self):

        prepared = self.preprocessor.preprocess(
            image_bytes=IMAGE_FIXTURE,
            mode="imaging",
        )

        result = self.agent.predict(prepared)

        self.assertTrue(result.success)

        self.assertFalse(
            result.response["calibrated"]
        )

    def test_05_invalid_preprocessing(self):

        self.assertFalse(
            self.agent.predict(
                PreprocessingResult()
            ).success
        )

        self.assertEqual(
            len(self.service.calls),
            0,
        )

    def test_06_invalid_probability(self):

        response = clinical_response(
            [0.1, 0.2, 1.5]
        )

        agent = PredictionAgent(
            service=FixedResponseService(
                response
            )
        )

        self.assertFalse(
            agent.predict(self.prepared).success
        )

    def test_07_wrong_history_length(self):

        agent = PredictionAgent(
            service=FixedResponseService(
                clinical_response([0.1])
            )
        )

        self.assertFalse(
            agent.predict(self.prepared).success
        )

    def test_08_inconsistent_threshold(self):

        response = clinical_response(
            [0.1, 0.2, 0.3]
        )

        response[
            "above_research_threshold"
        ] = False

        agent = PredictionAgent(
            service=FixedResponseService(
                response
            )
        )

        self.assertFalse(
            agent.predict(self.prepared).success
        )

    def test_09_fusion_response_rejected(self):

        response = clinical_response(
            [0.1, 0.2, 0.3]
        )

        response["fusion_enabled"] = True

        agent = PredictionAgent(
            service=FixedResponseService(
                response
            )
        )

        self.assertFalse(
            agent.predict(self.prepared).success
        )

    def test_10_private_error_sanitized(self):

        agent = PredictionAgent(
            service=FailingInferenceService()
        )

        result = agent.predict(self.prepared)

        self.assertFalse(result.success)

        self.assertNotIn(
            "PRIVATE_INTERNAL_ERROR",
            json.dumps(result.to_dict()),
        )


class TestRiskAnalysisAgent(unittest.TestCase):

    def setUp(self):

        self.agent = RiskAnalysisAgent()

    def test_01_clinical_analysis(self):

        self.assertTrue(
            self.agent.analyze(
                clinical_prediction()
            ).success
        )

    def test_02_increasing_trend(self):

        result = self.agent.analyze(
            clinical_prediction(
                [0.01, 0.02, 0.03]
            )
        )

        self.assertEqual(
            result.analysis["overall_trend"],
            "increasing",
        )

    def test_03_decreasing_trend(self):

        result = self.agent.analyze(
            clinical_prediction(
                [0.03, 0.02, 0.01]
            )
        )

        self.assertEqual(
            result.analysis["overall_trend"],
            "decreasing",
        )

    def test_04_single_observation(self):

        result = self.agent.analyze(
            clinical_prediction([0.01])
        )

        self.assertEqual(
            result.analysis["overall_trend"],
            "insufficient_history",
        )

    def test_05_threshold_boundary(self):

        result = self.agent.analyze(
            clinical_prediction([THRESHOLD])
        )

        self.assertTrue(
            result.analysis[
                "above_research_threshold"
            ]
        )

    def test_06_threshold_crossings(self):

        result = self.agent.analyze(
            clinical_prediction(
                [0.01, 0.03, 0.01, 0.04]
            )
        )

        self.assertEqual(
            result.analysis[
                "threshold_crossings"
            ],
            2,
        )

    def test_07_imaging_has_no_sepsis_score(self):

        result = self.agent.analyze(
            imaging_prediction()
        )

        self.assertTrue(result.success)

        self.assertFalse(
            result.analysis[
                "sepsis_score_available"
            ]
        )

    def test_08_failed_prediction(self):

        self.assertFalse(
            self.agent.analyze(
                PredictionResult()
            ).success
        )

    def test_09_invalid_probability(self):

        prediction = clinical_prediction()

        prediction.response["result"][
            "latest_probability"
        ] = float("nan")

        self.assertFalse(
            self.agent.analyze(
                prediction
            ).success
        )

    def test_10_no_clinical_risk_category(self):

        result = self.agent.analyze(
            clinical_prediction()
        )

        self.assertIsNone(
            result.analysis[
                "clinical_risk_category"
            ]
        )

        self.assertFalse(
            result.metadata[
                "clinical_alert_authorized"
            ]
        )


class TestExplanationAgent(unittest.TestCase):

    def setUp(self):

        self.agent = ExplanationAgent()

    def test_01_clinical_explanation(self):

        result = self.agent.explain(
            clinical_prediction()
        )

        self.assertTrue(result.success)

    def test_02_descriptive_type(self):

        result = self.agent.explain(
            clinical_prediction()
        )

        self.assertEqual(
            result.explanation[
                "explanation_type"
            ],
            "descriptive",
        )

    def test_03_shap_not_fabricated(self):

        result = self.agent.explain(
            clinical_prediction()
        )

        attribution = result.explanation[
            "model_attribution"
        ]

        self.assertFalse(
            attribution["available"]
        )

        self.assertIsNone(
            attribution[
                "feature_contributions"
            ]
        )

    def test_04_percentage_point_change(self):

        result = self.agent.explain(
            clinical_prediction(
                [0.005, 0.040]
            )
        )

        self.assertAlmostEqual(
            result.explanation[
                "overall_change_percentage_points"
            ],
            3.5,
        )

    def test_05_gradcam_not_fabricated(self):

        result = self.agent.explain(
            imaging_prediction()
        )

        attribution = result.explanation[
            "model_attribution"
        ]

        self.assertFalse(
            attribution["available"]
        )

        self.assertIsNone(
            attribution["heatmap"]
        )

    def test_06_failed_prediction(self):

        self.assertFalse(
            self.agent.explain(
                PredictionResult()
            ).success
        )

    def test_07_mismatched_risk(self):

        prediction = clinical_prediction()

        risk = RiskAnalysisAgent().analyze(
            prediction
        )

        risk.analysis[
            "latest_probability"
        ] = 0.99

        self.assertFalse(
            self.agent.explain(
                prediction,
                risk,
            ).success
        )

    def test_08_research_safety(self):

        result = self.agent.explain(
            clinical_prediction()
        )

        self.assertTrue(
            result.metadata["research_only"]
        )

        self.assertFalse(
            result.metadata[
                "clinically_validated"
            ]
        )

        self.assertFalse(
            result.metadata[
                "clinical_alert_authorized"
            ]
        )


class TestAlertAgent(unittest.TestCase):

    def setUp(self):

        self.agent = AlertAgent()

    def test_01_threshold_notification(self):

        result = self.agent.generate(
            clinical_prediction()
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.notifications[0]["code"],
            "RESEARCH_THRESHOLD_REACHED",
        )

    def test_02_below_threshold_notification(self):

        result = self.agent.generate(
            clinical_prediction([0.001])
        )

        self.assertEqual(
            result.notifications[0]["code"],
            "BELOW_RESEARCH_THRESHOLD",
        )

    def test_03_imaging_notification(self):

        result = self.agent.generate(
            imaging_prediction()
        )

        self.assertEqual(
            result.notifications[0]["code"],
            "IMAGING_RESEARCH_COMPLETED",
        )

    def test_04_clinical_alerts_disabled(self):

        result = self.agent.generate(
            clinical_prediction()
        )

        self.assertFalse(
            result.notifications[0][
                "clinical_alert"
            ]
        )

    def test_05_external_delivery_disabled(self):

        result = self.agent.generate(
            clinical_prediction()
        )

        self.assertFalse(
            result.metadata[
                "external_delivery_performed"
            ]
        )

    def test_06_automatic_persistence_disabled(self):

        result = self.agent.generate(
            clinical_prediction()
        )

        self.assertFalse(
            result.metadata["records_saved"]
        )

    def test_07_failed_prediction(self):

        result = self.agent.generate(
            PredictionResult()
        )

        self.assertFalse(result.success)

        self.assertEqual(
            result.notifications,
            [],
        )

    def test_08_mismatched_explanation(self):

        prediction = clinical_prediction()

        explanation = ExplanationAgent().explain(
            prediction
        )

        explanation.explanation[
            "latest_probability"
        ] = 0.99

        result = self.agent.generate(
            prediction,
            explanation=explanation,
        )

        self.assertFalse(result.success)


class TestOrchestrator(unittest.TestCase):

    def setUp(self):

        self.service = MockInferenceService()

        self.agent = AgentOrchestrator(
            prediction_agent=PredictionAgent(
                service=self.service
            )
        )

    def test_01_complete_clinical_workflow(self):

        result = self.agent.run_clinical(
            make_rows()
        )

        self.assertIsInstance(
            result,
            OrchestrationResult,
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.status,
            "completed",
        )

    def test_02_complete_imaging_workflow(self):

        result = self.agent.run_imaging(
            IMAGE_FIXTURE
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.mode,
            "imaging",
        )

    def test_03_execution_order(self):

        result = self.agent.run_clinical(
            make_rows()
        )

        self.assertEqual(
            [
                item["stage"]
                for item in result.execution_trace
            ],
            list(self.agent.STAGES),
        )

        self.assertTrue(
            all(
                item["status"] == "completed"
                for item in result.execution_trace
            )
        )

    def test_04_inference_called_once(self):

        self.agent.run_clinical(make_rows())

        self.assertEqual(
            len(self.service.calls),
            1,
        )

    def test_05_unique_request_ids(self):

        first = self.agent.run_clinical(
            make_rows()
        )

        second = self.agent.run_clinical(
            make_rows()
        )

        UUID(first.request_id)

        UUID(second.request_id)

        self.assertNotEqual(
            first.request_id,
            second.request_id,
        )

    def test_06_validation_failure(self):

        result = self.agent.run_clinical([])

        self.assertFalse(result.success)

        self.assertEqual(
            result.failed_stage,
            "validation",
        )

        self.assertEqual(
            len(self.service.calls),
            0,
        )

    def test_07_skipped_stages(self):

        result = self.agent.run_clinical([])

        self.assertTrue(
            all(
                item["status"] == "skipped"
                for item in
                result.execution_trace[1:]
            )
        )

    def test_08_preprocessing_failure(self):

        agent = AgentOrchestrator(
            preprocessing_agent=(
                FailingPreprocessor()
            ),
            prediction_agent=PredictionAgent(
                service=self.service
            ),
        )

        result = agent.run_clinical(
            make_rows()
        )

        self.assertEqual(
            result.failed_stage,
            "preprocessing",
        )

        self.assertIsNone(result.prediction)

    def test_09_prediction_failure(self):

        agent = AgentOrchestrator(
            prediction_agent=PredictionAgent(
                service=FailingInferenceService()
            )
        )

        result = agent.run_clinical(
            make_rows()
        )

        self.assertEqual(
            result.failed_stage,
            "prediction",
        )

        self.assertIsNone(
            result.risk_analysis
        )

    def test_10_risk_analysis_failure(self):

        agent = AgentOrchestrator(
            prediction_agent=PredictionAgent(
                service=self.service
            ),
            risk_agent=FailingRiskAgent(),
        )

        result = agent.run_clinical(
            make_rows()
        )

        self.assertEqual(
            result.failed_stage,
            "risk_analysis",
        )

        self.assertIsNone(
            result.explanation
        )

    def test_11_explanation_failure(self):

        agent = AgentOrchestrator(
            prediction_agent=PredictionAgent(
                service=self.service
            ),
            explanation_agent=(
                FailingExplanationAgent()
            ),
        )

        result = agent.run_clinical(
            make_rows()
        )

        self.assertEqual(
            result.failed_stage,
            "explanation",
        )

        self.assertIsNone(result.alerts)

    def test_12_alert_failure(self):

        agent = AgentOrchestrator(
            prediction_agent=PredictionAgent(
                service=self.service
            ),
            alert_agent=FailingAlertAgent(),
        )

        result = agent.run_clinical(
            make_rows()
        )

        self.assertFalse(result.success)

        self.assertEqual(
            result.failed_stage,
            "alerts",
        )

    def test_13_json_serialization(self):

        result = self.agent.run_clinical(
            make_rows()
        )

        payload = json.loads(
            json.dumps(
                result.to_dict(),
                allow_nan=False,
            )
        )

        self.assertTrue(payload["success"])

    def test_14_original_input_unchanged(self):

        rows = make_rows()

        original = deepcopy(rows)

        self.agent.run_clinical(rows)

        self.assertEqual(rows, original)

    def test_15_research_safety(self):

        result = self.agent.run_clinical(
            make_rows()
        )

        self.assertTrue(
            result.metadata["research_only"]
        )

        for key in (
            "clinically_validated",
            "fusion_enabled",
            "clinical_alert_authorized",
            "clinical_alert_generated",
            "records_saved",
            "external_delivery_performed",
        ):

            with self.subTest(key=key):

                self.assertFalse(
                    result.metadata[key]
                )

    def test_16_serialized_copy_isolated(self):

        result = self.agent.run_clinical(
            make_rows()
        )

        original = deepcopy(
            result.prediction
        )

        payload = result.to_dict()

        payload["prediction"]["response"][
            "result"
        ]["latest_probability"] = 0.99

        self.assertEqual(
            result.prediction,
            original,
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
