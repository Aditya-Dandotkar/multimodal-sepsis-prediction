"""Input validation for independent sepsis research inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ValidationResult:
    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.valid = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


class ValidationAgent:
    """Validate inputs without loading or modifying ML models."""

    SUPPORTED_MODES = {"clinical", "imaging"}

    MAX_HOURS = 2048
    MAX_BYTES = 10 * 1024 * 1024
    MAX_PIXELS = 16_000_000
    MAX_NUMERIC_VALUE = 3.4e38

    CLINICAL_FEATURES = tuple("""
        HR O2Sat Temp SBP MAP DBP Resp EtCO2
        BaseExcess HCO3 FiO2 pH PaCO2 SaO2
        AST BUN Alkalinephos Calcium Chloride
        Creatinine Bilirubin_direct Glucose
        Lactate Magnesium Phosphate Potassium
        Bilirubin_total TroponinI Hct Hgb PTT
        WBC Fibrinogen Platelets Age Gender
        Unit1 Unit2 HospAdmTime ICULOS
    """.split())

    def validate(
        self,
        clinical_data: Any = None,
        image_bytes: Any = None,
        mode: str = "clinical",
    ) -> ValidationResult:

        result = ValidationResult()

        result.metadata.update({
            "research_only": True,
            "clinically_validated": False,
            "fusion_enabled": False,
        })

        if not isinstance(mode, str):
            result.add_error("Mode must be a string.")
            return result

        mode = mode.strip().lower()
        result.metadata["mode"] = mode

        if mode == "multimodal":
            result.add_error(
                "Multimodal fusion is disabled."
            )
            return result

        if mode not in self.SUPPORTED_MODES:
            result.add_error("Unsupported prediction mode.")
            return result

        if clinical_data is not None and image_bytes is not None:
            result.add_error(
                "Provide exactly one independent input."
            )
            return result

        if mode == "clinical":
            if image_bytes is not None:
                result.add_error(
                    "Image input is not allowed in clinical mode."
                )
            else:
                self._validate_clinical(clinical_data, result)

        elif mode == "imaging":
            if clinical_data is not None:
                result.add_error(
                    "Clinical input is not allowed in imaging mode."
                )
            else:
                self._validate_image(image_bytes, result)

        return result

    def _validate_clinical(
        self,
        rows: Any,
        result: ValidationResult,
    ) -> None:

        if not isinstance(rows, list):
            result.add_error(
                "Clinical input must be a list of hourly dictionaries."
            )
            return

        if not 1 <= len(rows) <= self.MAX_HOURS:
            result.add_error(
                "Expected 1 to 2048 hourly observations."
            )
            return

        expected = set(self.CLINICAL_FEATURES)

        missing = 0
        observed = 0
        previous_hour = None

        for index, row in enumerate(rows):

            if not isinstance(row, dict):
                result.add_error(
                    f"Row {index}: expected a dictionary."
                )
                return

            if "SepsisLabel" in row:
                result.add_error(
                    f"Row {index}: target label is not allowed."
                )
                return

            if set(row) != expected:
                result.add_error(
                    f"Row {index}: exactly 40 clinical fields required."
                )
                result.metadata["missing_fields"] = sorted(
                    expected - set(row)
                )
                result.metadata["unknown_fields"] = sorted(
                    str(key) for key in set(row) - expected
                )
                return

            for feature in self.CLINICAL_FEATURES:

                value = row[feature]

                if value is None:
                    missing += 1
                    continue

                if type(value) not in (int, float):
                    result.add_error(
                        f"Row {index}: invalid value for {feature}."
                    )
                    return

                if abs(value) > self.MAX_NUMERIC_VALUE:
                    result.add_error(
                        f"Row {index}: value out of range for {feature}."
                    )
                    return

                if not math.isfinite(value):
                    result.add_error(
                        f"Row {index}: non-finite value for {feature}."
                    )
                    return

                observed += 1

            hour = row["ICULOS"]

            if (
                hour is None
                or not float(hour).is_integer()
                or not 1 <= hour <= 2**24
            ):
                result.add_error(
                    f"Row {index}: invalid ICULOS."
                )
                return

            if (
                previous_hour is not None
                and hour != previous_hour + 1
            ):
                result.add_error(
                    "ICULOS must contain consecutive hours."
                )
                return

            previous_hour = hour

        total = len(rows) * len(self.CLINICAL_FEATURES)

        result.metadata.update({
            "observation_count": len(rows),
            "expected_features": len(self.CLINICAL_FEATURES),
            "missing_values": missing,
            "observed_values": observed,
            "missing_ratio": round(missing / total, 4),
            "first_icu_hour": rows[0]["ICULOS"],
            "last_icu_hour": rows[-1]["ICULOS"],
        })

        usable_measurements = sum(
            row[key] is not None
            for row in rows
            for key in self.CLINICAL_FEATURES[:34]
            if key != "EtCO2"
        )

        if usable_measurements == 0:
            result.add_error(
                "No usable physiological measurements supplied."
            )

        if missing:
            result.add_warning(
                "Missing observations will be handled by "
                "the fitted ML preprocessing pipeline."
            )

        if any(row["EtCO2"] is not None for row in rows):
            result.add_warning(
                "EtCO2 is ignored by the trained clinical predictor."
            )

    def _validate_image(
        self,
        data: Any,
        result: ValidationResult,
    ) -> None:

        if not isinstance(data, bytes):
            result.add_error(
                "Image input must contain uploaded bytes."
            )
            return

        if not 0 < len(data) <= self.MAX_BYTES:
            result.add_error(
                "Image must be non-empty and at most 10 MiB."
            )
            return

        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            image_format = "PNG"

        elif data.startswith(b"\xff\xd8\xff"):
            image_format = "JPEG"

        else:
            result.add_error(
                "Only PNG and JPEG images are supported."
            )
            return

        result.metadata.update({
            "image_format": image_format,
            "image_size_bytes": len(data),
            "image_header_valid": True,
            "full_image_validation_pending": True,
        })

        result.add_warning(
            "Full image decoding and pixel limits are "
            "enforced by the ML prediction service."
        )
