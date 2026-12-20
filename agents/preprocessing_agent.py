"""Input preparation for independent research inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agents.validation_agent import ValidationAgent


@dataclass
class PreprocessingResult:
    """Prepared inputs and preprocessing status."""

    success: bool = False
    mode: str = ""

    rows: list[dict[str, Any]] | None = field(
        default=None,
        repr=False,
    )

    image_bytes: bytes | None = field(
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
        """Return metadata without exposing patient inputs."""

        return {
            "success": self.success,
            "mode": self.mode,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }

    def to_prediction_kwargs(self) -> dict[str, Any]:
        """Return arguments accepted by the ML service."""

        if not self.success or self.errors:
            raise ValueError(
                "Cannot use unsuccessful preprocessing output."
            )

        if (
            self.mode == "clinical"
            and self.rows is not None
            and self.image_bytes is None
        ):
            return {
                "rows": [
                    dict(row)
                    for row in self.rows
                ]
            }

        if (
            self.mode == "imaging"
            and self.image_bytes is not None
            and self.rows is None
        ):
            return {
                "image_bytes": self.image_bytes
            }

        raise ValueError(
            "Invalid or unsupported preprocessing output."
        )


class PreprocessingAgent:
    """Prepare validated inputs for the trained ML service.

    Model-specific normalization, imputation, feature
    engineering and image transformations remain the
    responsibility of the existing ML inference pipeline.
    """

    def __init__(
        self,
        validator: ValidationAgent | None = None,
    ) -> None:

        self.validator = (
            validator
            if validator is not None
            else ValidationAgent()
        )

    def preprocess(
        self,
        clinical_data: Any = None,
        image_bytes: Any = None,
        mode: str = "clinical",
    ) -> PreprocessingResult:

        result = PreprocessingResult()

        validation = self.validator.validate(
            clinical_data=clinical_data,
            image_bytes=image_bytes,
            mode=mode,
        )

        result.mode = validation.metadata.get(
            "mode",
            "",
        )

        result.errors.extend(validation.errors)
        result.warnings.extend(validation.warnings)
        result.metadata.update(validation.metadata)

        result.metadata.update({
            "validation_passed": validation.valid,
            "preprocessing_completed": False,
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
            "model_preprocessing_delegated": True,
        })

        if not validation.valid:
            return result

        if result.mode == "clinical":
            self._prepare_clinical(
                clinical_data,
                result,
            )

        elif result.mode == "imaging":
            self._prepare_image(
                image_bytes,
                result,
            )

        else:
            result.add_error(
                "Unsupported preprocessing mode."
            )

        if not result.errors:
            result.success = True
            result.metadata[
                "preprocessing_completed"
            ] = True

        return result

    def _prepare_clinical(
        self,
        clinical_data: list[dict[str, Any]],
        result: PreprocessingResult,
    ) -> None:

        columns = self.validator.CLINICAL_FEATURES

        prepared_rows = []

        for observation in clinical_data:

            prepared = {
                feature: observation[feature]
                for feature in columns
            }

            prepared_rows.append(prepared)

        result.rows = prepared_rows

        result.metadata.update({
            "prepared_observations": len(prepared_rows),
            "prepared_features": len(columns),
            "feature_order": list(columns),
            "feature_order_preserved": True,
            "missing_values_preserved": True,
            "original_input_modified": False,
            "normalization_applied": False,
            "imputation_applied": False,
            "feature_engineering_applied": False,
        })

    def _prepare_image(
        self,
        image_bytes: bytes,
        result: PreprocessingResult,
    ) -> None:

        result.image_bytes = image_bytes

        result.metadata.update({
            "prepared_image_bytes": len(image_bytes),
            "original_input_modified": False,
            "image_bytes_preserved": True,
            "image_resized": False,
            "image_normalized": False,
            "image_decoded": False,
        })
