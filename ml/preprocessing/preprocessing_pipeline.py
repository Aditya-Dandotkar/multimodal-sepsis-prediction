"""
Integrated clinical preprocessing pipeline.

Combines:
    - Clinical feature engineering
    - Selective forward filling
    - Training-only statistical fitting
    - Missing-value imputation
    - Z-score normalization
    - Observation masks
    - Patient-level processing
    - Training and inference support
    - Pipeline serialization
"""

import json

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import torch

from ml.preprocessing.feature_engineering import (
    ClinicalFeatureEngineer,
)

from ml.preprocessing.icu_preprocessing import (
    ICUPreprocessor,
)


class ClinicalPreprocessingPipeline:
    """
    End-to-end preprocessing for ICU time-series data.

    Default dimensions:
        Raw clinical features: 40
        Engineered features: 18
        Combined features: 58
        Availability masks: 58
        Final model input: 116
    """

    VERSION = "1.0"

    def __init__(
        self,
        feature_names: Sequence[str],
        rolling_window: int = 6,
        forward_fill_limit: Optional[int] = 6,
        include_mask: bool = True,
        use_feature_engineering: bool = True,
        trend_features: Optional[Sequence[str]] = None,
    ):

        self.feature_names = list(feature_names)

        if not self.feature_names:
            raise ValueError(
                "Feature names cannot be empty."
            )

        if "ICULOS" not in self.feature_names:
            raise ValueError(
                "ICULOS is required for chronological processing."
            )

        if "SepsisLabel" in self.feature_names:
            raise ValueError(
                "Target leakage detected in input columns."
            )

        self.rolling_window = rolling_window

        self.forward_fill_limit = forward_fill_limit

        self.include_mask = include_mask

        self.use_feature_engineering = (
            use_feature_engineering
        )

        self.trend_features = (
            list(trend_features)
            if trend_features is not None
            else None
        )

        self.raw_dimension = len(
            self.feature_names
        )

        self.time_index = self.feature_names.index(
            "ICULOS"
        )

        if self.use_feature_engineering:

            self.engineer = ClinicalFeatureEngineer(
                feature_names=self.feature_names,
                trend_features=self.trend_features,
                rolling_window=self.rolling_window,
            )

            self.processed_feature_names = (
                self.engineer.get_feature_names()
            )

        else:

            self.engineer = None

            self.processed_feature_names = list(
                self.feature_names
            )

        self.preprocessor = ICUPreprocessor(
            feature_names=self.processed_feature_names,
            include_mask=self.include_mask,
            forward_fill_limit=self.forward_fill_limit,
        )

    @property
    def is_fitted(self):
        """
        Return pipeline fitting status.
        """

        return self.preprocessor.is_fitted

    def _check_fitted(self):
        """
        Prevent preprocessing before statistical fitting.
        """

        if not self.is_fitted:
            raise RuntimeError(
                "Clinical preprocessing pipeline "
                "must be fitted using training patients."
            )

    def _validate_raw_features(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Validate input dimensions and chronological order.
        """

        features = np.asarray(
            features,
            dtype=np.float64,
        )

        if features.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional clinical array."
            )

        if features.shape[0] == 0:
            raise ValueError(
                "Patient observations cannot be empty."
            )

        if features.shape[1] != self.raw_dimension:
            raise ValueError(
                f"Expected {self.raw_dimension} raw features, "
                f"received {features.shape[1]}."
            )

        if np.isinf(features).any():
            raise ValueError(
                "Infinite clinical values detected."
            )

        hours = features[:, self.time_index]

        if not np.isfinite(hours).all():
            raise ValueError(
                "ICULOS must contain finite values."
            )

        if (hours <= 0).any():
            raise ValueError(
                "ICULOS must be positive."
            )

        if (np.diff(hours) <= 0).any():
            raise ValueError(
                "ICU observations must be strictly "
                "chronological."
            )

        return features

    def _engineer_features(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Generate derived features when enabled.
        """

        features = self._validate_raw_features(
            features
        )

        if self.engineer is None:

            return features.astype(
                np.float32,
                copy=True,
            )

        return self.engineer.transform(
            features
        )

    def _training_iterator(
        self,
        training_patients: Iterable[dict],
    ):
        """
        Generate training features one patient at a time.

        This avoids loading the complete dataset
        into memory.
        """

        for patient in training_patients:

            if "features" not in patient:
                raise ValueError(
                    "Training record is missing features."
                )

            features = self._engineer_features(
                patient["features"]
            )

            yield {
                "features": features
            }

    def fit(
        self,
        training_patients: Iterable[dict],
    ):
        """
        Learn statistics from training observations only.
        """

        self.preprocessor.fit(
            self._training_iterator(
                training_patients
            )
        )

        return self

    def _selective_forward_fill(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Forward-fill original measurements only.

        Derived features are excluded because carrying
        old trends forward can misrepresent the
        current clinical state.

        The limit is based on elapsed ICU hours.
        """

        result = np.asarray(
            features,
            dtype=np.float64,
        ).copy()

        hours = result[:, self.time_index]

        original_values = result[
            :, :self.raw_dimension
        ]

        number_of_rows = len(original_values)

        row_indices = np.arange(
            number_of_rows
        )[:, None]

        available = ~np.isnan(
            original_values
        )

        last_observed = np.where(
            available,
            row_indices,
            -1,
        )

        last_observed = np.maximum.accumulate(
            last_observed,
            axis=0,
        )

        safe_indices = np.maximum(
            last_observed,
            0,
        )

        column_indices = np.arange(
            self.raw_dimension
        )[None, :]

        previous_values = original_values[
            safe_indices,
            column_indices,
        ]

        elapsed_hours = (
            hours[:, None]
            - hours[safe_indices]
        )

        can_fill = (
            (~available)
            & (last_observed >= 0)
        )

        if self.forward_fill_limit is not None:

            can_fill = (
                can_fill
                & (
                    elapsed_hours
                    <= self.forward_fill_limit
                )
            )

        original_values[can_fill] = (
            previous_values[can_fill]
        )

        result[:, :self.raw_dimension] = (
            original_values
        )

        return result

    def transform(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Transform one clinical patient sequence.

        Returns a finite float32 array suitable
        for LSTM input.
        """

        self._check_fitted()

        engineered = self._engineer_features(
            features
        )

        availability_mask = (
            ~np.isnan(engineered)
        ).astype(np.float32)

        filled = self._selective_forward_fill(
            engineered
        )

        imputed = self.preprocessor.impute_missing(
            filled
        )

        normalized = self.preprocessor.normalize(
            imputed
        )

        if self.include_mask:

            processed = np.concatenate(
                [
                    normalized,
                    availability_mask,
                ],
                axis=1,
            )

        else:

            processed = normalized

        processed = processed.astype(
            np.float32,
            copy=False,
        )

        if processed.shape[1] != (
            self.get_output_dimension()
        ):
            raise RuntimeError(
                "Unexpected processed feature dimension."
            )

        if not np.isfinite(processed).all():
            raise RuntimeError(
                "Clinical preprocessing generated "
                "invalid values."
            )

        return processed

    def transform_patient(
        self,
        patient: dict,
    ) -> dict:
        """
        Transform a patient record.

        Supports labelled training records and
        unlabelled inference records.
        """

        required_fields = {
            "patient_id",
            "features",
            "sequence_length",
        }

        missing = required_fields - set(
            patient.keys()
        )

        if missing:
            raise ValueError(
                f"Missing patient fields: {missing}"
            )

        raw_features = self._validate_raw_features(
            patient["features"]
        )

        sequence_length = len(raw_features)

        if sequence_length != patient["sequence_length"]:
            raise ValueError(
                "Patient sequence length mismatch."
            )

        processed = self.transform(
            raw_features
        )

        result = {
            "patient_id": patient["patient_id"],

            "source": patient.get(
                "source",
                "unknown",
            ),

            "features": processed,

            "sequence_length": sequence_length,

            "icu_hours": raw_features[
                :, self.time_index
            ].astype(
                np.float32,
                copy=True,
            ),
        }

        if self.include_mask:

            feature_count = len(
                self.processed_feature_names
            )

            result["observed_mask"] = processed[
                :, feature_count:
            ].copy()

        if "labels" in patient:

            labels = np.asarray(
                patient["labels"]
            )

            if labels.ndim != 1:
                raise ValueError(
                    "Clinical target labels must "
                    "be one-dimensional."
                )

            if len(labels) != sequence_length:
                raise ValueError(
                    "Clinical target length mismatch."
                )

            if not np.isin(
                labels,
                [0, 1],
            ).all():
                raise ValueError(
                    "Invalid clinical target labels."
                )

            result["labels"] = labels.astype(
                np.int64,
                copy=True,
            )

        return result

    def transform_to_tensor(
        self,
        features: np.ndarray,
    ) -> torch.Tensor:
        """
        Convert processed clinical observations
        into a PyTorch tensor.

        Output:
            (sequence_length, input_dimension)
        """

        processed = self.transform(
            features
        )

        return torch.from_numpy(
            processed
        )

    def prepare_inference(
        self,
        features: np.ndarray,
    ) -> torch.Tensor:
        """
        Prepare a single patient for inference.

        Output:
            (1, sequence_length, input_dimension)
        """

        tensor = self.transform_to_tensor(
            features
        )

        return tensor.unsqueeze(0)

    def iter_transformed_patients(
        self,
        patients: Iterable[dict],
    ):
        """
        Transform patients sequentially to
        reduce memory consumption.
        """

        self._check_fitted()

        for patient in patients:

            yield self.transform_patient(
                patient
            )

    def get_output_dimension(self) -> int:
        """
        Return final LSTM input dimension.
        """

        return (
            self.preprocessor.get_output_dimension()
        )

    def get_output_feature_names(self):
        """
        Return ordered processed feature names.
        """

        return (
            self.preprocessor.get_output_feature_names()
        )

    def get_pipeline_summary(self) -> dict:
        """
        Return preprocessing configuration.
        """

        return {
            "version": self.VERSION,

            "raw_features": self.raw_dimension,

            "engineered_features": (
                len(self.processed_feature_names)
                - self.raw_dimension
            ),

            "combined_features": len(
                self.processed_feature_names
            ),

            "include_mask": self.include_mask,

            "output_dimension": (
                self.get_output_dimension()
            ),

            "rolling_window": self.rolling_window,

            "forward_fill_limit": (
                self.forward_fill_limit
            ),

            "feature_engineering_enabled": (
                self.use_feature_engineering
            ),

            "fitted_patients": (
                self.preprocessor.fitted_patients_
            ),

            "is_fitted": self.is_fitted,
        }

    def save(
        self,
        directory: Union[str, Path],
    ):
        """
        Save pipeline configuration and
        fitted preprocessing statistics.
        """

        self._check_fitted()

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        configuration = {
            "version": self.VERSION,

            "feature_names": self.feature_names,

            "rolling_window": self.rolling_window,

            "forward_fill_limit": (
                self.forward_fill_limit
            ),

            "include_mask": self.include_mask,

            "use_feature_engineering": (
                self.use_feature_engineering
            ),

            "trend_features": (
                self.engineer.trend_features
                if self.engineer is not None
                else None
            ),
        }

        config_path = (
            directory
            / "clinical_pipeline_config.json"
        )

        statistics_path = (
            directory
            / "clinical_statistics.npz"
        )

        with config_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                configuration,
                file,
                indent=4,
            )

        self.preprocessor.save(
            statistics_path
        )

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
    ):
        """
        Restore a fitted clinical pipeline.
        """

        directory = Path(directory)

        config_path = (
            directory
            / "clinical_pipeline_config.json"
        )

        statistics_path = (
            directory
            / "clinical_statistics.npz"
        )

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Pipeline configuration missing: "
                f"{config_path}"
            )

        if not statistics_path.is_file():
            raise FileNotFoundError(
                f"Clinical statistics missing: "
                f"{statistics_path}"
            )

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            configuration = json.load(
                file
            )

        if configuration["version"] != cls.VERSION:
            raise ValueError(
                "Unsupported preprocessing pipeline version."
            )

        pipeline = cls(
            feature_names=configuration[
                "feature_names"
            ],

            rolling_window=configuration[
                "rolling_window"
            ],

            forward_fill_limit=configuration[
                "forward_fill_limit"
            ],

            include_mask=configuration[
                "include_mask"
            ],

            use_feature_engineering=configuration[
                "use_feature_engineering"
            ],

            trend_features=configuration[
                "trend_features"
            ],
        )

        fitted_preprocessor = ICUPreprocessor.load(
            statistics_path
        )

        if (
            fitted_preprocessor.feature_names
            != pipeline.processed_feature_names
        ):
            raise ValueError(
                "Saved feature names do not match "
                "the pipeline configuration."
            )

        if (
            fitted_preprocessor.include_mask
            != pipeline.include_mask
        ):
            raise ValueError(
                "Saved observation mask configuration mismatch."
            )

        if (
            fitted_preprocessor.forward_fill_limit
            != pipeline.forward_fill_limit
        ):
            raise ValueError(
                "Saved forward-fill configuration mismatch."
            )

        pipeline.preprocessor = fitted_preprocessor

        return pipeline


def build_clinical_pipeline(
    feature_names: Sequence[str],
    rolling_window: int = 6,
    forward_fill_limit: Optional[int] = 6,
    include_mask: bool = True,
    use_feature_engineering: bool = True,
) -> ClinicalPreprocessingPipeline:
    """
    Factory function for clinical preprocessing.
    """

    return ClinicalPreprocessingPipeline(
        feature_names=feature_names,
        rolling_window=rolling_window,
        forward_fill_limit=forward_fill_limit,
        include_mask=include_mask,
        use_feature_engineering=use_feature_engineering,
    )