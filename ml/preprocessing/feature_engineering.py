"""
Clinical feature engineering for ICU time-series data.

Supports:
    - Hourly measurement changes
    - Time-based rolling means
    - Time-based rolling standard deviations
    - Missing-value preservation
    - Patient-level temporal processing
    - Future-data leakage prevention
    - Configurable clinical features
    - Feature configuration serialization
"""

import json

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd


class ClinicalFeatureEngineer:
    """
    Generate additional clinical time-series features.

    Feature engineering is applied independently
    to each patient before imputation and normalization.

    Only current and previously recorded measurements
    are used.
    """

    DEFAULT_TREND_FEATURES = (
        "HR",
        "O2Sat",
        "Temp",
        "SBP",
        "MAP",
        "Resp",
    )

    def __init__(
        self,
        feature_names: Sequence[str],
        trend_features: Optional[Sequence[str]] = None,
        rolling_window: int = 6,
    ):

        self.feature_names = list(feature_names)

        if not self.feature_names:
            raise ValueError(
                "Feature names cannot be empty."
            )

        if len(self.feature_names) != len(
            set(self.feature_names)
        ):
            raise ValueError(
                "Duplicate feature names detected."
            )

        if "SepsisLabel" in self.feature_names:
            raise ValueError(
                "Target labels cannot be input features."
            )

        if "ICULOS" not in self.feature_names:
            raise ValueError(
                "ICULOS is required for temporal processing."
            )

        if trend_features is None:

            self.trend_features = list(
                self.DEFAULT_TREND_FEATURES
            )

        else:

            self.trend_features = list(
                trend_features
            )

        if not self.trend_features:
            raise ValueError(
                "At least one trend feature is required."
            )

        if len(self.trend_features) != len(
            set(self.trend_features)
        ):
            raise ValueError(
                "Duplicate trend features detected."
            )

        missing_features = (
            set(self.trend_features)
            - set(self.feature_names)
        )

        if missing_features:
            raise ValueError(
                f"Missing trend features: "
                f"{sorted(missing_features)}"
            )

        if (
            not isinstance(rolling_window, int)
            or isinstance(rolling_window, bool)
            or rolling_window < 2
        ):
            raise ValueError(
                "Rolling window must be at least 2 hours."
            )

        self.rolling_window = rolling_window

        self.n_features = len(
            self.feature_names
        )

        self.derived_feature_names = (
            self._create_feature_names()
        )

        self.output_feature_names = (
            self.feature_names
            + self.derived_feature_names
        )

        if len(self.output_feature_names) != len(
            set(self.output_feature_names)
        ):
            raise ValueError(
                "Generated feature names are not unique."
            )

    def _create_feature_names(self):
        """
        Generate ordered names for derived features.
        """

        names = []

        for feature in self.trend_features:

            names.extend(
                [
                    f"{feature}_delta_1h",

                    f"{feature}_mean_"
                    f"{self.rolling_window}h",

                    f"{feature}_std_"
                    f"{self.rolling_window}h",
                ]
            )

        return names

    def _validate_features(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Validate raw clinical input.
        """

        features = np.asarray(
            features,
            dtype=np.float64,
        )

        if features.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional feature array."
            )

        if features.shape[0] == 0:
            raise ValueError(
                "Patient sequence cannot be empty."
            )

        if features.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, "
                f"received {features.shape[1]}."
            )

        if np.isinf(features).any():
            raise ValueError(
                "Infinite clinical measurements detected."
            )

        return features

    def _create_dataframe(
        self,
        features: np.ndarray,
    ) -> pd.DataFrame:
        """
        Convert raw observations into a time-indexed
        clinical DataFrame.
        """

        features = self._validate_features(
            features
        )

        dataframe = pd.DataFrame(
            features.copy(),
            columns=self.feature_names,
        )

        hours = dataframe["ICULOS"]

        if hours.isna().any():
            raise ValueError(
                "Missing ICU observation hours."
            )

        if (hours <= 0).any():
            raise ValueError(
                "ICU observation hours must be positive."
            )

        if not hours.is_monotonic_increasing:
            raise ValueError(
                "Observations must be chronological."
            )

        if hours.duplicated().any():
            raise ValueError(
                "Duplicate ICU observation hours."
            )

        dataframe.index = pd.to_timedelta(
            hours.to_numpy(),
            unit="h",
        )

        return dataframe

    def calculate_hourly_change(
        self,
        series: pd.Series,
    ) -> pd.Series:
        """
        Calculate the change between the current
        and immediately preceding hour.

        The result remains missing if either
        measurement is unavailable.
        """

        previous_index = (
            series.index
            - pd.Timedelta(hours=1)
        )

        previous_values = series.reindex(
            previous_index
        ).to_numpy()

        changes = (
            series.to_numpy()
            - previous_values
        )

        return pd.Series(
            changes,
            index=series.index,
            dtype=np.float64,
        )

    def calculate_rolling_mean(
        self,
        series: pd.Series,
    ) -> pd.Series:
        """
        Calculate the historical rolling mean.

        Includes the current observation and
        excludes observations outside the window.
        """

        window = pd.Timedelta(
            hours=self.rolling_window
        )

        return series.rolling(
            window=window,
            min_periods=1,
            closed="right",
        ).mean()

    def calculate_rolling_std(
        self,
        series: pd.Series,
    ) -> pd.Series:
        """
        Calculate the historical population
        standard deviation.

        At least two observed values are required.
        """

        window = pd.Timedelta(
            hours=self.rolling_window
        )

        return series.rolling(
            window=window,
            min_periods=2,
            closed="right",
        ).std(ddof=0)

    def generate_derived_features(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Generate all additional temporal features.

        Default output:
            (number_of_hours, 18)
        """

        dataframe = self._create_dataframe(
            features
        )

        derived = {}

        for feature in self.trend_features:

            series = dataframe[feature]

            delta_name = (
                f"{feature}_delta_1h"
            )

            mean_name = (
                f"{feature}_mean_"
                f"{self.rolling_window}h"
            )

            std_name = (
                f"{feature}_std_"
                f"{self.rolling_window}h"
            )

            derived[delta_name] = (
                self.calculate_hourly_change(
                    series
                )
            )

            derived[mean_name] = (
                self.calculate_rolling_mean(
                    series
                )
            )

            derived[std_name] = (
                self.calculate_rolling_std(
                    series
                )
            )

        result = pd.DataFrame(
            derived,
            index=dataframe.index,
        )

        result = result[
            self.derived_feature_names
        ]

        values = result.to_numpy(
            dtype=np.float32,
            copy=True,
        )

        if np.isinf(values).any():
            raise ValueError(
                "Derived features contain infinite values."
            )

        return values

    def transform(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Combine original and engineered features.

        Default input:
            (number_of_hours, 40)

        Default output:
            (number_of_hours, 58)
        """

        original = self._validate_features(
            features
        )

        derived = self.generate_derived_features(
            original
        )

        combined = np.concatenate(
            [
                original.astype(np.float32),
                derived,
            ],
            axis=1,
        )

        if combined.shape[1] != self.get_output_dimension():

            raise RuntimeError(
                "Unexpected engineered feature dimension."
            )

        if np.isinf(combined).any():
            raise ValueError(
                "Invalid engineered clinical features."
            )

        return combined

    def transform_patient(
        self,
        patient: dict,
    ) -> dict:
        """
        Engineer features for a single patient
        while preserving the original target labels.
        """

        required_keys = {
            "patient_id",
            "features",
            "sequence_length",
        }

        missing_keys = required_keys - set(
            patient.keys()
        )

        if missing_keys:
            raise ValueError(
                f"Missing patient fields: {missing_keys}"
            )

        features = self._validate_features(
            patient["features"]
        )

        sequence_length = patient[
            "sequence_length"
        ]

        if len(features) != sequence_length:
            raise ValueError(
                "Incorrect patient sequence length."
            )

        engineered = self.transform(
            features
        )

        availability_mask = (
            ~np.isnan(engineered)
        ).astype(np.float32)

        result = {
            "patient_id": patient["patient_id"],

            "source": patient.get(
                "source",
                "unknown",
            ),

            "features": engineered,

            "observed_mask": availability_mask,

            "sequence_length": sequence_length,
        }

        if "labels" in patient:

            labels = np.asarray(
                patient["labels"]
            )

            if labels.ndim != 1:
                raise ValueError(
                    "Labels must be one-dimensional."
                )

            if len(labels) != sequence_length:
                raise ValueError(
                    "Feature and target lengths differ."
                )

            if not np.isin(
                labels,
                [0, 1],
            ).all():

                raise ValueError(
                    "Invalid sepsis target labels."
                )

            result["labels"] = labels.astype(
                np.int64,
                copy=True,
            )

        return result

    def get_feature_names(self):
        """
        Return all original and derived feature names.
        """

        return list(
            self.output_feature_names
        )

    def get_derived_feature_names(self):
        """
        Return names of derived features only.
        """

        return list(
            self.derived_feature_names
        )

    def get_output_dimension(self) -> int:
        """
        Return the total feature dimension.
        """

        return len(
            self.output_feature_names
        )

    def get_feature_summary(self) -> dict:
        """
        Return the feature engineering configuration.
        """

        return {
            "original_features": self.n_features,

            "trend_variables": len(
                self.trend_features
            ),

            "derived_features": len(
                self.derived_feature_names
            ),

            "total_features": (
                self.get_output_dimension()
            ),

            "rolling_window_hours": (
                self.rolling_window
            ),
        }

    def save(
        self,
        file_path: Union[str, Path],
    ):
        """
        Save feature engineering configuration.
        """

        file_path = Path(file_path)

        if file_path.suffix != ".json":
            raise ValueError(
                "Configuration must use JSON format."
            )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        configuration = {
            "feature_names": self.feature_names,

            "trend_features": self.trend_features,

            "rolling_window": self.rolling_window,
        }

        with file_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                configuration,
                file,
                indent=4,
            )

    @classmethod
    def load(
        cls,
        file_path: Union[str, Path],
    ):
        """
        Restore feature engineering configuration.
        """

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Configuration missing: {file_path}"
            )

        with file_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            configuration = json.load(
                file
            )

        return cls(
            feature_names=configuration[
                "feature_names"
            ],

            trend_features=configuration[
                "trend_features"
            ],

            rolling_window=configuration[
                "rolling_window"
            ],
        )