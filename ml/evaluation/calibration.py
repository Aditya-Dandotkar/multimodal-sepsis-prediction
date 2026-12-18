"""
Probability calibration for binary neural network predictions.

Supports:
    - Temperature scaling
    - Monotonic logistic calibration
    - Brier score
    - Expected calibration error
    - Maximum calibration error
    - Reliability diagrams
    - Calibration comparison
    - JSON serialization

Calibration parameters must be fitted on held-out
calibration observations and evaluated independently.
"""

import json

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np
import torch

from scipy.optimize import minimize
from scipy.special import expit

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
)

from ml.evaluation.metrics import (
    to_numpy,
    validate_binary_inputs,
)


class ProbabilityCalibrator:
    """
    Binary probability calibration.

    Supported methods:
        temperature
        logistic

    Both methods preserve prediction ranking
    through a positive scaling coefficient.
    """

    VERSION = "1.0"

    SUPPORTED_METHODS = {
        "temperature",
        "logistic",
    }

    def __init__(
        self,
        method: str = "temperature",
        n_bins: int = 10,
    ):

        if method not in self.SUPPORTED_METHODS:

            raise ValueError(
                "Method must be temperature or logistic."
            )

        if (
            not isinstance(n_bins, int)
            or isinstance(n_bins, bool)
            or n_bins < 2
        ):

            raise ValueError(
                "n_bins must be an integer of at least 2."
            )

        self.method = method

        self.n_bins = n_bins

        self.scale_ = 1.0

        self.intercept_ = 0.0

        self.temperature_ = 1.0

        self.is_fitted = False

        self.fitted_samples_ = 0

        self.positive_samples_ = 0

        self.negative_samples_ = 0

    @staticmethod
    def _validate_logits(logits):
        """
        Validate one-dimensional model logits.
        """

        logits = to_numpy(
            logits
        ).astype(np.float64)

        if logits.ndim != 1:

            raise ValueError(
                "Expected one-dimensional logits."
            )

        if len(logits) == 0:

            raise ValueError(
                "Logits cannot be empty."
            )

        if not np.isfinite(logits).all():

            raise ValueError(
                "Logits contain NaN or infinite values."
            )

        return logits

    @staticmethod
    def _validate_targets(targets):
        """
        Validate binary ground-truth outcomes.
        """

        targets = to_numpy(targets)

        if targets.ndim != 1:

            raise ValueError(
                "Targets must be one-dimensional."
            )

        if len(targets) == 0:

            raise ValueError(
                "Targets cannot be empty."
            )

        if not np.isin(targets, [0, 1]).all():

            raise ValueError(
                "Targets must contain only 0 and 1."
            )

        return targets.astype(np.float64)

    @staticmethod
    def _validate_probabilities(probabilities):
        """
        Validate prediction probabilities.
        """

        probabilities = to_numpy(
            probabilities
        ).astype(np.float64)

        if probabilities.ndim != 1:

            raise ValueError(
                "Probabilities must be one-dimensional."
            )

        if len(probabilities) == 0:

            raise ValueError(
                "Probabilities cannot be empty."
            )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Invalid probability values."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):

            raise ValueError(
                "Probabilities must be between 0 and 1."
            )

        return probabilities

    def _check_fitted(self):
        """
        Prevent use before calibration fitting.
        """

        if not self.is_fitted:

            raise RuntimeError(
                "Calibrator must be fitted first."
            )

    @classmethod
    def probabilities_to_logits(
        cls,
        probabilities,
    ):
        """
        Convert probabilities to finite logits.
        """

        probabilities = cls._validate_probabilities(
            probabilities
        )

        epsilon = 1e-12

        clipped = np.clip(
            probabilities,

            epsilon,

            1.0 - epsilon,
        )

        return (
            np.log(clipped)
            - np.log1p(-clipped)
        )

    @staticmethod
    def logits_to_probabilities(
        logits,
    ):
        """
        Numerically stable sigmoid transformation.
        """

        logits = ProbabilityCalibrator._validate_logits(
            logits
        )

        return expit(logits)

    @staticmethod
    def _binary_logit_loss(
        logits,
        targets,
    ):
        """
        Numerically stable binary negative log likelihood.
        """

        losses = (
            np.logaddexp(0.0, logits)
            - targets * logits
        )

        return float(
            np.mean(losses)
        )

    def fit(
        self,
        logits,
        targets,
    ):
        """
        Fit calibration parameters using held-out data.

        Inputs must contain one scalar logit
        and one binary outcome per observation.
        """

        logits = self._validate_logits(
            logits
        )

        targets = self._validate_targets(
            targets
        )

        if logits.shape != targets.shape:

            raise ValueError(
                "Logit and target dimensions differ."
            )

        if len(np.unique(targets)) < 2:

            raise ValueError(
                "Calibration requires positive "
                "and negative outcomes."
            )

        if np.ptp(logits) < 1e-12:

            raise ValueError(
                "Calibration requires varying model scores."
            )

        initial_loss = self._binary_logit_loss(
            logits,
            targets,
        )

        if self.method == "temperature":

            def objective(parameters):

                scale = parameters[0]

                adjusted = scale * logits

                return self._binary_logit_loss(
                    adjusted,
                    targets,
                )

            def gradient(parameters):

                scale = parameters[0]

                residual = (
                    expit(scale * logits)
                    - targets
                )

                return np.array(
                    [
                        np.mean(
                            residual * logits
                        )
                    ],
                    dtype=np.float64,
                )

            result = minimize(
                objective,

                x0=np.array([1.0]),

                jac=gradient,

                method="L-BFGS-B",

                bounds=[
                    (0.001, 100.0)
                ],

                options={
                    "maxiter": 1000,
                    "ftol": 1e-12,
                },
            )

            scale = float(
                result.x[0]
            )

            intercept = 0.0

        else:

            def objective(parameters):

                scale, intercept = parameters

                adjusted = (
                    scale * logits
                    + intercept
                )

                return self._binary_logit_loss(
                    adjusted,
                    targets,
                )

            def gradient(parameters):

                scale, intercept = parameters

                adjusted = (
                    scale * logits
                    + intercept
                )

                residual = (
                    expit(adjusted)
                    - targets
                )

                return np.array(
                    [
                        np.mean(
                            residual * logits
                        ),

                        np.mean(
                            residual
                        ),
                    ],
                    dtype=np.float64,
                )

            result = minimize(
                objective,

                x0=np.array(
                    [1.0, 0.0]
                ),

                jac=gradient,

                method="L-BFGS-B",

                bounds=[
                    (0.001, 100.0),
                    (-50.0, 50.0),
                ],

                options={
                    "maxiter": 1000,
                    "ftol": 1e-12,
                },
            )

            scale = float(
                result.x[0]
            )

            intercept = float(
                result.x[1]
            )

        if not result.success:

            raise RuntimeError(
                f"Calibration optimization failed: "
                f"{result.message}"
            )

        if (
            not np.isfinite(scale)
            or scale <= 0
            or not np.isfinite(intercept)
        ):

            raise RuntimeError(
                "Invalid calibration parameters."
            )

        calibrated_logits = (
            scale * logits
            + intercept
        )

        final_loss = self._binary_logit_loss(
            calibrated_logits,
            targets,
        )

        if final_loss > initial_loss + 1e-7:

            raise RuntimeError(
                "Calibration optimization increased "
                "the fitting loss."
            )

        self.scale_ = scale

        self.intercept_ = intercept

        self.temperature_ = 1.0 / scale

        self.fitted_samples_ = int(
            len(targets)
        )

        self.positive_samples_ = int(
            targets.sum()
        )

        self.negative_samples_ = (
            self.fitted_samples_
            - self.positive_samples_
        )

        self.is_fitted = True

        return self

    def fit_probabilities(
        self,
        probabilities,
        targets,
    ):
        """
        Fit using probabilities when raw logits
        are unavailable.
        """

        logits = self.probabilities_to_logits(
            probabilities
        )

        return self.fit(
            logits,
            targets,
        )

    def transform_logits(
        self,
        logits,
    ):
        """
        Apply fitted calibration parameters
        to prediction logits.
        """

        self._check_fitted()

        logits = self._validate_logits(
            logits
        )

        adjusted = (
            self.scale_ * logits
            + self.intercept_
        )

        if not np.isfinite(adjusted).all():

            raise RuntimeError(
                "Invalid calibrated logits."
            )

        return adjusted

    def predict_proba(
        self,
        logits,
    ):
        """
        Convert raw logits into calibrated probabilities.
        """

        adjusted = self.transform_logits(
            logits
        )

        return expit(
            adjusted
        )

    def transform_probabilities(
        self,
        probabilities,
    ):
        """
        Calibrate existing prediction probabilities.
        """

        logits = self.probabilities_to_logits(
            probabilities
        )

        return self.predict_proba(
            logits
        )

    def transform_tensor(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply calibration directly to a PyTorch tensor.

        Preserves shape, device and floating-point dtype.
        """

        self._check_fitted()

        if not isinstance(logits, torch.Tensor):

            raise TypeError(
                "Expected a PyTorch tensor."
            )

        if logits.numel() == 0:

            raise ValueError(
                "Logits cannot be empty."
            )

        if not logits.is_floating_point():

            raise TypeError(
                "Logits must contain floating-point values."
            )

        if not torch.isfinite(logits).all().item():

            raise ValueError(
                "Tensor contains invalid logits."
            )

        adjusted = (
            logits * self.scale_
            + self.intercept_
        )

        if not torch.isfinite(adjusted).all().item():

            raise RuntimeError(
                "Invalid calibrated tensor values."
            )

        return torch.sigmoid(
            adjusted
        )

    def calculate_calibration_metrics(
        self,
        targets,
        probabilities,
    ):
        """
        Calculate calibration metrics using equal-width bins.

        Metrics:
            - Expected calibration error
            - Maximum calibration error
            - Brier score
            - Log loss
        """

        targets, probabilities = (
            validate_binary_inputs(
                targets,
                probabilities,
            )
        )

        edges = np.linspace(
            0.0,
            1.0,
            self.n_bins + 1,
        )

        bin_indices = np.searchsorted(
            edges,
            probabilities,
            side="right",
        ) - 1

        bin_indices = np.clip(
            bin_indices,
            0,
            self.n_bins - 1,
        )

        bins = []

        expected_error = 0.0

        maximum_error = 0.0

        total = len(targets)

        for index in range(self.n_bins):

            selected = (
                bin_indices == index
            )

            count = int(
                selected.sum()
            )

            mean_probability = None

            observed_frequency = None

            calibration_error = None

            if count > 0:

                mean_probability = float(
                    np.mean(
                        probabilities[selected]
                    )
                )

                observed_frequency = float(
                    np.mean(
                        targets[selected]
                    )
                )

                calibration_error = abs(
                    mean_probability
                    - observed_frequency
                )

                expected_error += (
                    count / total
                ) * calibration_error

                maximum_error = max(
                    maximum_error,
                    calibration_error,
                )

            bins.append(
                {
                    "bin": index + 1,

                    "lower_bound": float(
                        edges[index]
                    ),

                    "upper_bound": float(
                        edges[index + 1]
                    ),

                    "count": count,

                    "mean_probability": (
                        mean_probability
                    ),

                    "observed_frequency": (
                        observed_frequency
                    ),

                    "absolute_error": (
                        calibration_error
                    ),
                }
            )

        return {
            "sample_count": int(total),

            "prevalence": float(
                np.mean(targets)
            ),

            "mean_predicted_probability": float(
                np.mean(probabilities)
            ),

            "brier_score": float(
                brier_score_loss(
                    targets,
                    probabilities,
                )
            ),

            "log_loss": float(
                log_loss(
                    targets,
                    probabilities,
                    labels=[0, 1],
                )
            ),

            "expected_calibration_error": float(
                expected_error
            ),

            "maximum_calibration_error": float(
                maximum_error
            ),

            "number_of_bins": self.n_bins,

            "bins": bins,
        }

    def compare_calibration(
        self,
        logits,
        targets,
    ):
        """
        Compare raw and calibrated probabilities.

        Use independent observations for
        research performance comparisons.
        """

        self._check_fitted()

        logits = self._validate_logits(
            logits
        )

        targets = self._validate_targets(
            targets
        )

        if logits.shape != targets.shape:

            raise ValueError(
                "Prediction and target dimensions differ."
            )

        before_probabilities = expit(
            logits
        )

        after_probabilities = self.predict_proba(
            logits
        )

        before = self.calculate_calibration_metrics(
            targets,
            before_probabilities,
        )

        after = self.calculate_calibration_metrics(
            targets,
            after_probabilities,
        )

        return {
            "method": self.method,

            "before": before,

            "after": after,

            "brier_improvement": float(
                before["brier_score"]
                - after["brier_score"]
            ),

            "ece_improvement": float(
                before["expected_calibration_error"]
                - after["expected_calibration_error"]
            ),

            "log_loss_improvement": float(
                before["log_loss"]
                - after["log_loss"]
            ),
        }

    def plot_reliability_diagram(
        self,
        comparison: dict,
        output_path: Union[str, Path],
        title: str = "Probability Calibration",
    ):
        """
        Generate a reliability diagram comparing
        calibrated and uncalibrated predictions.
        """

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, axis = plt.subplots(
            figsize=(7, 6)
        )

        axis.plot(
            [0, 1],
            [0, 1],

            linestyle="--",

            color="gray",

            linewidth=1.5,

            label="Perfect calibration",
        )

        for key, label, color in [

            (
                "before",
                "Before calibration",
                "#365E83",
            ),

            (
                "after",
                "After calibration",
                "#30735E",
            ),
        ]:

            bins = [
                item
                for item in comparison[key]["bins"]
                if item["count"] > 0
            ]

            predicted = [
                item["mean_probability"]
                for item in bins
            ]

            observed = [
                item["observed_frequency"]
                for item in bins
            ]

            axis.plot(
                predicted,

                observed,

                marker="o",

                linewidth=2,

                markersize=5,

                color=color,

                label=label,
            )

        axis.set_xlabel(
            "Mean Predicted Probability"
        )

        axis.set_ylabel(
            "Observed Positive Fraction"
        )

        axis.set_title(title)

        axis.set_xlim(0, 1)

        axis.set_ylim(0, 1)

        axis.grid(alpha=0.25)

        axis.legend(loc="best")

        fig.tight_layout()

        fig.savefig(
            output_path,

            dpi=300,

            bbox_inches="tight",
        )

        plt.close(fig)

    def get_parameters(self):
        """
        Return fitted calibration parameters.
        """

        self._check_fitted()

        return {
            "version": self.VERSION,

            "method": self.method,

            "n_bins": self.n_bins,

            "scale": self.scale_,

            "intercept": self.intercept_,

            "temperature": self.temperature_,

            "fitted_samples": self.fitted_samples_,

            "positive_samples": self.positive_samples_,

            "negative_samples": self.negative_samples_,
        }

    def save(
        self,
        output_path: Union[str, Path],
    ):
        """
        Save fitted calibration parameters.
        """

        self._check_fitted()

        output_path = Path(
            output_path
        )

        if output_path.suffix.lower() != ".json":

            raise ValueError(
                "Calibration configuration must use JSON."
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = output_path.with_suffix(
            ".tmp"
        )

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                self.get_parameters(),

                file,

                indent=4,

                allow_nan=False,
            )

        temporary.replace(
            output_path
        )

    @classmethod
    def load(
        cls,
        input_path: Union[str, Path],
    ):
        """
        Restore fitted calibration parameters.
        """

        input_path = Path(
            input_path
        )

        if not input_path.is_file():

            raise FileNotFoundError(
                f"Calibration file missing: {input_path}"
            )

        with input_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        if data["version"] != cls.VERSION:

            raise ValueError(
                "Unsupported calibration version."
            )

        instance = cls(
            method=data["method"],

            n_bins=data["n_bins"],
        )

        scale = float(
            data["scale"]
        )

        intercept = float(
            data["intercept"]
        )

        if not np.isfinite(scale) or scale <= 0:

            raise ValueError(
                "Invalid saved calibration scale."
            )

        if not np.isfinite(intercept):

            raise ValueError(
                "Invalid saved calibration intercept."
            )

        if (
            instance.method == "temperature"
            and intercept != 0.0
        ):

            raise ValueError(
                "Temperature scaling cannot use "
                "a nonzero intercept."
            )

        instance.scale_ = scale

        instance.intercept_ = intercept

        instance.temperature_ = 1.0 / scale

        instance.fitted_samples_ = int(
            data["fitted_samples"]
        )

        instance.positive_samples_ = int(
            data["positive_samples"]
        )

        instance.negative_samples_ = int(
            data["negative_samples"]
        )

        if (
            instance.positive_samples_ <= 0
            or instance.negative_samples_ <= 0
        ):

            raise ValueError(
                "Invalid saved class counts."
            )

        if (
            instance.positive_samples_
            + instance.negative_samples_
            != instance.fitted_samples_
        ):

            raise ValueError(
                "Inconsistent saved sample counts."
            )

        instance.is_fitted = True

        return instance