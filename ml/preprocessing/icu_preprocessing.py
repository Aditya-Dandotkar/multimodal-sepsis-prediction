"""
ICU clinical preprocessing pipeline.

Supports:
    - Patient-level forward filling
    - Training-only statistical fitting
    - Missing-value imputation
    - Z-score normalization
    - Observation masks
    - Memory-efficient processing
    - Saving and loading preprocessing statistics
    - Future dataset adapter compatibility
"""

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd


class ICUPreprocessor:
    """
    Preprocess variable-length ICU clinical sequences.

    Expected input:
        (number_of_hours, number_of_features)

    Default output:
        (number_of_hours, 40)

    Optional output with observation mask:
        (number_of_hours, 80)
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        include_mask: bool = True,
        forward_fill_limit: Optional[int] = 6,
        epsilon: float = 1e-8,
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

        if forward_fill_limit is not None:

            if (
                not isinstance(forward_fill_limit, int)
                or forward_fill_limit <= 0
            ):
                raise ValueError(
                    "Forward fill limit must be positive."
                )

        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError(
                "epsilon must be positive and finite."
            )

        self.include_mask = include_mask

        self.forward_fill_limit = forward_fill_limit

        self.epsilon = epsilon

        self.n_features = len(self.feature_names)

        self.mean_ = None

        self.std_ = None

        self.count_ = None

        self.fitted_patients_ = 0

        self.is_fitted = False

    def _validate_features(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Validate clinical feature dimensions and values.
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
                "Clinical features contain infinite values."
            )

        return features

    def _check_fitted(self):
        """
        Ensure training statistics are available.
        """

        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor is not fitted. "
                "Call fit() using training patients first."
            )

    def fit(
        self,
        training_patients: Iterable[dict],
    ):
        """
        Learn statistics exclusively from observed
        measurements in training patients.

        Processes one patient at a time to reduce
        memory consumption.
        """

        counts = np.zeros(
            self.n_features,
            dtype=np.int64,
        )

        means = np.zeros(
            self.n_features,
            dtype=np.float64,
        )

        m2 = np.zeros(
            self.n_features,
            dtype=np.float64,
        )

        patient_count = 0

        for patient in training_patients:

            features = self._validate_features(
                patient["features"]
            )

            observed = ~np.isnan(features)

            batch_counts = observed.sum(axis=0)

            batch_sums = np.nansum(
                features,
                axis=0,
            )

            batch_means = np.divide(
                batch_sums,
                batch_counts,
                out=np.zeros(
                    self.n_features,
                    dtype=np.float64,
                ),
                where=batch_counts > 0,
            )

            differences = np.where(
                observed,
                features - batch_means,
                0.0,
            )

            batch_m2 = np.sum(
                differences ** 2,
                axis=0,
            )

            combined_counts = counts + batch_counts

            delta = batch_means - means

            ratio = np.divide(
                batch_counts,
                combined_counts,
                out=np.zeros(
                    self.n_features,
                    dtype=np.float64,
                ),
                where=combined_counts > 0,
            )

            means = means + delta * ratio

            correction = np.divide(
                counts.astype(np.float64)
                * batch_counts,
                combined_counts,
                out=np.zeros(
                    self.n_features,
                    dtype=np.float64,
                ),
                where=combined_counts > 0,
            )

            m2 = (
                m2
                + batch_m2
                + delta ** 2 * correction
            )

            counts = combined_counts

            patient_count += 1

        if patient_count == 0:
            raise ValueError(
                "No training patients supplied."
            )

        variance = np.divide(
            m2,
            counts,
            out=np.zeros(
                self.n_features,
                dtype=np.float64,
            ),
            where=counts > 0,
        )

        variance = np.maximum(
            variance,
            0.0,
        )

        standard_deviation = np.sqrt(
            variance
        )

        # Prevent division by zero for constant
        # or completely unobserved features.
        standard_deviation[
            standard_deviation < self.epsilon
        ] = 1.0

        if not np.isfinite(means).all():
            raise ValueError(
                "Invalid feature means."
            )

        if not np.isfinite(
            standard_deviation
        ).all():
            raise ValueError(
                "Invalid feature standard deviations."
            )

        self.mean_ = means

        self.std_ = standard_deviation

        self.count_ = counts

        self.fitted_patients_ = patient_count

        self.is_fitted = True

        return self

    def forward_fill(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Fill missing measurements using earlier
        observations from the same patient.

        Future measurements are never used.
        """

        features = self._validate_features(
            features
        )

        dataframe = pd.DataFrame(
            features,
            columns=self.feature_names,
        )

        filled = dataframe.ffill(
            limit=self.forward_fill_limit
        )

        return filled.to_numpy(
            dtype=np.float64,
            copy=True,
        )

    def impute_missing(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Replace remaining missing values with
        fitted training-set means.
        """

        self._check_fitted()

        features = self._validate_features(
            features
        )

        imputed = np.where(
            np.isnan(features),
            self.mean_,
            features,
        )

        if not np.isfinite(imputed).all():
            raise ValueError(
                "Imputation produced invalid values."
            )

        return imputed

    def normalize(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Apply training-set Z-score normalization.

        Formula:
            normalized = (value - mean) / std
        """

        self._check_fitted()

        features = self._validate_features(
            features
        )

        if np.isnan(features).any():
            raise ValueError(
                "Impute missing values before normalization."
            )

        normalized = (
            features - self.mean_
        ) / self.std_

        # Suppress measurements for features that
        # were never observed during training.
        normalized[:, self.count_ == 0] = 0.0

        normalized = normalized.astype(
            np.float32
        )

        if not np.isfinite(normalized).all():
            raise ValueError(
                "Normalization produced invalid values."
            )

        return normalized

    def transform(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """
        Apply the complete preprocessing pipeline
        to a single patient's clinical sequence.
        """

        self._check_fitted()

        features = self._validate_features(
            features
        )

        observed_mask = (
            ~np.isnan(features)
        ).astype(np.float32)

        filled = self.forward_fill(
            features
        )

        imputed = self.impute_missing(
            filled
        )

        normalized = self.normalize(
            imputed
        )

        if self.include_mask:

            processed = np.concatenate(
                [
                    normalized,
                    observed_mask,
                ],
                axis=1,
            )

        else:

            processed = normalized

        if not np.isfinite(processed).all():
            raise ValueError(
                "Processed features contain invalid values."
            )

        return processed.astype(
            np.float32,
            copy=False,
        )

    def transform_patient(
        self,
        patient: dict,
    ) -> dict:
        """
        Preprocess a patient record while
        preserving identifiers and hourly labels.
        """

        required_keys = {
            "patient_id",
            "features",
            "labels",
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

        labels = np.asarray(
            patient["labels"]
        )

        if labels.ndim != 1:
            raise ValueError(
                "Labels must be one-dimensional."
            )

        if len(features) != len(labels):
            raise ValueError(
                "Feature and label lengths differ."
            )

        if len(features) != patient["sequence_length"]:
            raise ValueError(
                "Incorrect patient sequence length."
            )

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                "Invalid sepsis target labels."
            )

        processed_features = self.transform(
            features
        )

        observed_mask = (
            ~np.isnan(features)
        ).astype(np.float32)

        return {
            "patient_id": patient["patient_id"],

            "source": patient.get(
                "source",
                "unknown",
            ),

            "features": processed_features,

            "labels": labels.astype(
                np.int64,
                copy=True,
            ),

            "observed_mask": observed_mask,

            "sequence_length": len(features),
        }

    def get_output_dimension(self) -> int:
        """
        Return the final LSTM input dimension.
        """

        if self.include_mask:
            return self.n_features * 2

        return self.n_features

    def get_output_feature_names(self):
        """
        Return names of processed features
        and optional observation masks.
        """

        names = list(self.feature_names)

        if self.include_mask:

            names.extend(
                [
                    f"{name}_observed"
                    for name in self.feature_names
                ]
            )

        return names

    def get_statistics(self) -> pd.DataFrame:
        """
        Return fitted preprocessing statistics.
        """

        self._check_fitted()

        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean": self.mean_.copy(),
                "std": self.std_.copy(),
                "observations": self.count_.copy(),
            }
        )

    def get_unobserved_features(self):
        """
        Identify features absent during fitting.
        """

        self._check_fitted()

        return [
            name
            for name, count in zip(
                self.feature_names,
                self.count_,
            )
            if count == 0
        ]

    def save(
        self,
        file_path: Union[str, Path],
    ):
        """
        Save fitted statistics in NumPy format.
        """

        self._check_fitted()

        file_path = Path(file_path)

        if file_path.suffix != ".npz":
            raise ValueError(
                "Preprocessor file must use .npz format."
            )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.savez_compressed(
            file_path,

            feature_names=np.asarray(
                self.feature_names,
                dtype=str,
            ),

            include_mask=np.asarray(
                self.include_mask
            ),

            forward_fill_limit=np.asarray(
                -1
                if self.forward_fill_limit is None
                else self.forward_fill_limit
            ),

            epsilon=np.asarray(
                self.epsilon
            ),

            mean=self.mean_,

            std=self.std_,

            count=self.count_,

            fitted_patients=np.asarray(
                self.fitted_patients_
            ),
        )

    @classmethod
    def load(
        cls,
        file_path: Union[str, Path],
    ):
        """
        Restore previously fitted preprocessing
        statistics for validation or inference.
        """

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Preprocessor file missing: {file_path}"
            )

        with np.load(
            file_path,
            allow_pickle=False,
        ) as data:

            forward_limit = int(
                data["forward_fill_limit"].item()
            )

            instance = cls(
                feature_names=(
                    data["feature_names"].tolist()
                ),

                include_mask=bool(
                    data["include_mask"].item()
                ),

                forward_fill_limit=(
                    None
                    if forward_limit == -1
                    else forward_limit
                ),

                epsilon=float(
                    data["epsilon"].item()
                ),
            )

            instance.mean_ = data["mean"].copy()

            instance.std_ = data["std"].copy()

            instance.count_ = data["count"].copy()

            instance.fitted_patients_ = int(
                data["fitted_patients"].item()
            )

        expected_shape = (
            instance.n_features,
        )

        for array in (
            instance.mean_,
            instance.std_,
            instance.count_,
        ):

            if array.shape != expected_shape:
                raise ValueError(
                    "Incorrect preprocessing statistics shape."
                )

            if not np.isfinite(array).all():
                raise ValueError(
                    "Invalid preprocessing statistics."
                )

        if (instance.std_ <= 0).any():
            raise ValueError(
                "Standard deviations must be positive."
            )

        if (instance.count_ < 0).any():
            raise ValueError(
                "Observation counts cannot be negative."
            )

        instance.is_fitted = True

        return instance