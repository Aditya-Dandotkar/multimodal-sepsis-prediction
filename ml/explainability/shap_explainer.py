"""
SHAP explainability for clinical LSTM models.

Uses real clinical sequences as background references.
Explains the latest valid hourly prediction.

Attributions are calculated in logit space.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torch.nn as nn


class ClinicalSHAPWrapper(nn.Module):
    """Expose the latest hourly logit to SHAP."""

    def __init__(self, model: nn.Module):
        super().__init__()

        self.model = model

    def forward(self, features: torch.Tensor) -> torch.Tensor:

        if features.ndim != 3:
            raise ValueError(
                "Expected input shape [batch, time, features]."
            )

        lengths = torch.full(
            (features.shape[0],),
            features.shape[1],
            dtype=torch.long,
            device="cpu",
        )

        logits = self.model(features, lengths)

        if logits.ndim != 2:
            raise ValueError(
                "Clinical model must return hourly logits."
            )

        return logits[:, -1:]


class ClinicalSHAPExplainer:
    """Generate gradient-based SHAP explanations."""

    def __init__(
        self,
        model: nn.Module,
        feature_names: Sequence[str],
        background: torch.Tensor,
        device: str = "cpu",
        batch_size: int = 16,
    ):

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch module.")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.device = torch.device(device)
        self.feature_names = list(feature_names)

        if not self.feature_names:
            raise ValueError("Feature names cannot be empty.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Feature names must be unique.")

        self.feature_dim = len(self.feature_names)

        self._validate_tensor(background)

        self.background = (
            background.detach()
            .clone()
            .to(self.device, dtype=torch.float32)
        )

        self.sequence_length = self.background.shape[1]

        self.model = model.to(self.device)
        self.model.eval()

        self.wrapper = ClinicalSHAPWrapper(
            self.model
        ).to(self.device)

        self.wrapper.eval()

        with torch.no_grad():

            background_logits = self.wrapper(
                self.background
            )

            if not torch.isfinite(background_logits).all():
                raise ValueError(
                    "Background predictions contain invalid values."
                )

            self.expected_value = float(
                background_logits.mean().item()
            )

        self.explainer = shap.GradientExplainer(
            self.wrapper,
            self.background,
            batch_size=batch_size,
            local_smoothing=0,
        )

    def _validate_tensor(
        self,
        features: torch.Tensor,
    ) -> None:

        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "Clinical features must be a PyTorch tensor."
            )

        if features.ndim != 3:
            raise ValueError(
                "Expected shape [batch, time, features]."
            )

        if features.shape[0] == 0:
            raise ValueError("Empty batch detected.")

        if features.shape[1] == 0:
            raise ValueError("Empty sequence detected.")

        if features.shape[2] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} features, "
                f"received {features.shape[2]}."
            )

        if not torch.isfinite(features).all():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

    def _normalize_shap_output(
        self,
        values,
        expected_shape: tuple,
    ) -> np.ndarray:

        if isinstance(values, list):

            if len(values) != 1:
                raise ValueError(
                    "Expected a single model output."
                )

            values = values[0]

        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()

        values = np.asarray(
            values,
            dtype=np.float64,
        )

        if values.ndim == 4 and values.shape[-1] == 1:
            values = values[..., 0]

        if values.shape != expected_shape:
            raise ValueError(
                f"Unexpected SHAP shape {values.shape}. "
                f"Expected {expected_shape}."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "SHAP produced invalid numerical values."
            )

        return values

    def explain(
        self,
        features: torch.Tensor,
        nsamples: int = 64,
        top_k: int = 10,
        seed: int = 42,
    ) -> dict:

        self._validate_tensor(features)

        if features.shape[0] != 1:
            raise ValueError(
                "Explain one patient at a time."
            )

        if features.shape[1] != self.sequence_length:
            raise ValueError(
                "Patient and background sequences must "
                "have equal valid lengths."
            )

        if nsamples <= 0:
            raise ValueError(
                "nsamples must be positive."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        self.wrapper.eval()

        with torch.inference_mode(False):

            inputs = (
                features.detach()
                .clone()
                .to(self.device, dtype=torch.float32)
            )

            with torch.enable_grad():

                values = self.explainer.shap_values(
                    inputs,
                    nsamples=nsamples,
                    rseed=seed,
                )

            with torch.no_grad():

                logit = self.wrapper(inputs)

                probability = torch.sigmoid(logit)

        values = self._normalize_shap_output(
            values,
            tuple(inputs.shape),
        )

        hourly_values = values[0]

        signed_contributions = hourly_values.sum(axis=0)

        absolute_contributions = np.abs(
            hourly_values
        ).sum(axis=0)

        hourly_importance = np.abs(
            hourly_values
        ).sum(axis=1)

        ranking = np.argsort(
            -absolute_contributions
        )

        feature_contributions = []

        for index in ranking:

            contribution = float(
                signed_contributions[index]
            )

            importance = float(
                absolute_contributions[index]
            )

            if contribution > 0:
                direction = "increases_model_score"

            elif contribution < 0:
                direction = "decreases_model_score"

            else:
                direction = "neutral"

            feature_contributions.append(
                {
                    "feature": self.feature_names[index],
                    "contribution": contribution,
                    "absolute_importance": importance,
                    "direction": direction,
                }
            )

        predicted_logit = float(logit.item())

        predicted_probability = float(
            probability.item()
        )

        attribution_sum = float(
            signed_contributions.sum()
        )

        reconstructed_logit = (
            self.expected_value + attribution_sum
        )

        approximation_error = abs(
            predicted_logit - reconstructed_logit
        )

        return {
            "method": "GradientSHAP",
            "explanation_space": "logit",
            "sequence_length": self.sequence_length,
            "feature_dimension": self.feature_dim,
            "background_size": int(
                self.background.shape[0]
            ),
            "nsamples": nsamples,
            "predicted_logit": predicted_logit,
            "uncalibrated_probability": (
                predicted_probability
            ),
            "expected_value": self.expected_value,
            "attribution_sum": attribution_sum,
            "reconstructed_logit": reconstructed_logit,
            "approximation_error": approximation_error,
            "top_features": feature_contributions[
                :min(top_k, self.feature_dim)
            ],
            "feature_contributions": (
                feature_contributions
            ),
            "hourly_importance": (
                hourly_importance.tolist()
            ),
            "hourly_shap_values": (
                hourly_values.tolist()
            ),
            "feature_names": self.feature_names,
        }

    @staticmethod
    def save_explanation(
        explanation: dict,
        output_path: str | Path,
    ) -> Path:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                explanation,
                file,
                indent=4,
                allow_nan=False,
            )

        return output_path

    @staticmethod
    def load_explanation(
        input_path: str | Path,
    ) -> dict:

        input_path = Path(input_path)

        with input_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)

    @staticmethod
    def plot_feature_importance(
        explanation: dict,
        output_path: str | Path,
        top_k: int = 15,
    ) -> Path:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        contributions = explanation[
            "feature_contributions"
        ][:top_k]

        contributions = contributions[::-1]

        names = [
            item["feature"]
            for item in contributions
        ]

        values = [
            item["contribution"]
            for item in contributions
        ]

        colors = [
            "#DC4C64" if value > 0 else "#3274A1"
            for value in values
        ]

        fig, ax = plt.subplots(
            figsize=(11, 7)
        )

        ax.barh(
            names,
            values,
            color=colors,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1,
        )

        ax.set_xlabel(
            "Signed SHAP contribution (logit)"
        )

        ax.set_title(
            "Clinical Feature Contributions\n"
            "Development Model"
        )

        ax.grid(
            axis="x",
            alpha=0.25,
        )

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(fig)

        return output_path

    @staticmethod
    def plot_temporal_importance(
        explanation: dict,
        output_path: str | Path,
    ) -> Path:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        importance = np.asarray(
            explanation["hourly_importance"]
        )

        hours = np.arange(
            1,
            len(importance) + 1,
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.plot(
            hours,
            importance,
            color="#2563EB",
            marker="o",
            linewidth=2,
        )

        ax.fill_between(
            hours,
            importance,
            alpha=0.15,
            color="#2563EB",
        )

        ax.set_xlabel("Observation hour")

        ax.set_ylabel(
            "Total absolute SHAP contribution"
        )

        ax.set_title(
            "Temporal Clinical Feature Importance\n"
            "Development Model"
        )

        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(fig)

        return output_path

    @staticmethod
    def plot_heatmap(
        explanation: dict,
        output_path: str | Path,
        top_k: int = 15,
    ) -> Path:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        values = np.asarray(
            explanation["hourly_shap_values"]
        )

        names = explanation["feature_names"]

        importance = np.abs(values).sum(axis=0)

        indices = np.argsort(
            -importance
        )[:top_k]

        selected = values[:, indices].T

        selected_names = [
            names[index]
            for index in indices
        ]

        limit = max(
            float(np.abs(selected).max()),
            1e-10,
        )

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        image = ax.imshow(
            selected,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )

        ax.set_yticks(
            np.arange(len(selected_names))
        )

        ax.set_yticklabels(selected_names)

        step = max(
            1,
            selected.shape[1] // 12,
        )

        ticks = np.arange(
            0,
            selected.shape[1],
            step,
        )

        ax.set_xticks(ticks)
        ax.set_xticklabels(ticks + 1)

        ax.set_xlabel("Observation hour")

        ax.set_title(
            "Hourly SHAP Contributions\n"
            "Development Model"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="SHAP contribution (logit)",
        )

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(fig)

        return output_path