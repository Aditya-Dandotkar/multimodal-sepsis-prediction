"""
Evaluation pipeline for clinical, imaging and
patient-linked multimodal neural networks.

Supports:
    - Clinical sequence evaluation
    - Imaging multi-label evaluation
    - Verified multimodal evaluation
    - Aggregate performance reporting
    - Patient-level alert summaries
    - ROC and precision-recall plots
    - Confusion matrix plots
    - CSV and JSON export

Evaluation is intended for research use.
"""

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ml.data.nih_dataset import NIHChestXrayDataset

from ml.evaluation.metrics import (
    calculate_binary_metrics,
    calculate_multilabel_metrics,
    generate_roc_curve,
    generate_precision_recall_curve,
    save_metrics,
    validate_threshold,
)


class ModelEvaluator:
    """
    Unified evaluator for research models.
    """

    SUPPORTED_SPLITS = {
        "development",
        "validation",
        "test",
        "external_test",
    }

    def __init__(
        self,
        device=None,
        threshold: float = 0.5,
        output_dir: Union[str, Path] = (
            "artifacts/reports/evaluation"
        ),
    ):

        validate_threshold(threshold)

        self.device = torch.device(
            device
            if device is not None
            else (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.threshold = float(threshold)

        self.output_dir = Path(output_dir)

    def _validate_split(self, split: str):

        if split not in self.SUPPORTED_SPLITS:

            raise ValueError(
                f"Unsupported evaluation split: {split}"
            )

    def _prepare_model(self, model):

        if not isinstance(model, torch.nn.Module):

            raise TypeError(
                "Expected a PyTorch model."
            )

        model = model.to(self.device)

        model.eval()

        return model

    @staticmethod
    def _validate_probabilities(probabilities):

        if not torch.isfinite(
            probabilities
        ).all().item():

            raise ValueError(
                "Non-finite prediction values detected."
            )

        if (
            (probabilities < 0).any().item()
            or (probabilities > 1).any().item()
        ):

            raise ValueError(
                "Prediction probabilities must "
                "be between 0 and 1."
            )

    @staticmethod
    def _patient_alert_summary(
        patient_targets,
        patient_probabilities,
        threshold,
    ):
        """
        Calculate patient-level alert summaries.

        A patient is considered alerted when at least
        one hourly score reaches the threshold.

        This is a retrospective alert summary.
        It is not an early-warning lead-time metric.
        """

        if not patient_targets:

            raise ValueError(
                "No patient sequences supplied."
            )

        if len(patient_targets) != len(
            patient_probabilities
        ):

            raise ValueError(
                "Patient sequence count mismatch."
            )

        positive_patients = 0

        negative_patients = 0

        positive_patients_alerted = 0

        negative_patients_alerted = 0

        for targets, probabilities in zip(
            patient_targets,
            patient_probabilities,
        ):

            positive = bool(
                np.any(targets == 1)
            )

            alerted = bool(
                np.any(probabilities >= threshold)
            )

            if positive:

                positive_patients += 1

                positive_patients_alerted += int(
                    alerted
                )

            else:

                negative_patients += 1

                negative_patients_alerted += int(
                    alerted
                )

        return {
            "patient_count": len(patient_targets),

            "positive_patients": positive_patients,

            "negative_patients": negative_patients,

            "positive_patients_ever_alerted": (
                positive_patients_alerted
            ),

            "negative_patients_ever_alerted": (
                negative_patients_alerted
            ),

            "positive_patient_alert_fraction": (
                positive_patients_alerted
                / positive_patients
                if positive_patients > 0
                else None
            ),

            "negative_patient_alert_fraction": (
                negative_patients_alerted
                / negative_patients
                if negative_patients > 0
                else None
            ),

            "threshold": float(threshold),
        }

    @staticmethod
    def _generate_curves(
        targets,
        probabilities,
    ):
        """
        Generate curves when both classes are present.
        """

        if len(np.unique(targets)) < 2:

            return {
                "roc": None,
                "precision_recall": None,
            }

        return {
            "roc": generate_roc_curve(
                targets,
                probabilities,
            ),

            "precision_recall": (
                generate_precision_recall_curve(
                    targets,
                    probabilities,
                )
            ),
        }

    @torch.inference_mode()
    def evaluate_clinical(
        self,
        model,
        loader,
        split: str = "development",
    ):
        """
        Evaluate hourly clinical sepsis predictions.

        Each patient must appear once as a complete
        evaluation sequence.
        """

        self._validate_split(split)

        model = self._prepare_model(model)

        patient_targets = []

        patient_probabilities = []

        seen_patients = set()

        excluded_padding = 0

        for batch in loader:

            required = {
                "features",
                "lengths",
                "labels",
                "valid_mask",
                "patient_ids",
            }

            missing = required - set(batch.keys())

            if missing:

                raise ValueError(
                    f"Missing clinical batch fields: {missing}"
                )

            features = batch["features"].to(
                self.device
            )

            lengths = batch["lengths"]

            labels = batch["labels"].to(
                self.device
            )

            mask = batch["valid_mask"].to(
                self.device
            )

            patient_ids = batch["patient_ids"]

            if mask.dtype != torch.bool:

                raise TypeError(
                    "Clinical validity mask must be boolean."
                )

            if len(patient_ids) != features.shape[0]:

                raise ValueError(
                    "Patient identifier count mismatch."
                )

            probabilities = model.predict_proba(
                features,
                lengths,
            )

            if (
                probabilities.shape != labels.shape
                or probabilities.shape != mask.shape
            ):

                raise ValueError(
                    "Clinical prediction dimensions differ."
                )

            expected_mask = (
                torch.arange(
                    features.shape[1],
                    device=self.device,
                ).unsqueeze(0)
                < lengths.to(
                    self.device
                ).unsqueeze(1)
            )

            if not torch.equal(
                expected_mask,
                mask,
            ):

                raise ValueError(
                    "Sequence lengths and masks disagree."
                )

            self._validate_probabilities(
                probabilities[mask]
            )

            excluded_padding += int(
                (~mask).sum().item()
            )

            for index, patient_id in enumerate(
                patient_ids
            ):

                if patient_id in seen_patients:

                    raise ValueError(
                        "Duplicate clinical patient "
                        "detected during evaluation."
                    )

                seen_patients.add(patient_id)

                valid_positions = mask[index]

                if not valid_positions.any().item():

                    raise ValueError(
                        "Empty clinical patient sequence."
                    )

                valid_targets = labels[index][
                    valid_positions
                ]

                valid_probabilities = probabilities[
                    index
                ][valid_positions]

                patient_targets.append(
                    valid_targets.cpu().numpy()
                )

                patient_probabilities.append(
                    valid_probabilities.cpu().numpy()
                )

        if not patient_targets:

            raise ValueError(
                "Clinical evaluation loader is empty."
            )

        targets = np.concatenate(
            patient_targets
        )

        probabilities = np.concatenate(
            patient_probabilities
        )

        metrics = calculate_binary_metrics(
            targets,

            probabilities,

            threshold=self.threshold,
        )

        curves = self._generate_curves(
            targets,
            probabilities,
        )

        patient_summary = self._patient_alert_summary(
            patient_targets,

            patient_probabilities,

            self.threshold,
        )

        return {
            "model_type": "clinical",

            "split": split,

            "evaluation_unit": "observation_hour",

            "patient_count": len(seen_patients),

            "valid_hours": int(len(targets)),

            "excluded_padding": excluded_padding,

            "metrics": metrics,

            "patient_alert_summary": patient_summary,

            "curves": curves,
        }

    @torch.inference_mode()
    def evaluate_imaging(
        self,
        model,
        loader,
        split: str = "development",
        class_names=None,
    ):
        """
        Evaluate multi-label chest X-ray classification.
        """

        self._validate_split(split)

        model = self._prepare_model(model)

        if class_names is None:

            class_names = (
                NIHChestXrayDataset.DISEASES
            )

        class_names = list(class_names)

        all_targets = []

        all_probabilities = []

        seen_images = set()

        seen_patients = set()

        for batch in loader:

            required = {
                "image",
                "labels",
                "filename",
                "patient_id",
            }

            missing = required - set(batch.keys())

            if missing:

                raise ValueError(
                    f"Missing imaging batch fields: {missing}"
                )

            images = batch["image"].to(
                self.device
            )

            labels = batch["labels"].to(
                self.device
            )

            probabilities = model.predict_proba(
                images
            )

            if probabilities.shape != labels.shape:

                raise ValueError(
                    "Imaging prediction shape mismatch."
                )

            if probabilities.ndim != 2:

                raise ValueError(
                    "Expected multi-label predictions."
                )

            if probabilities.shape[1] != len(
                class_names
            ):

                raise ValueError(
                    "Imaging class count mismatch."
                )

            if (
                len(batch["filename"]) != len(images)
                or len(batch["patient_id"]) != len(images)
            ):

                raise ValueError(
                    "Imaging metadata count mismatch."
                )

            self._validate_probabilities(
                probabilities
            )

            for filename in batch["filename"]:

                if filename in seen_images:

                    raise ValueError(
                        "Duplicate image detected."
                    )

                seen_images.add(filename)

            seen_patients.update(
                str(value)
                for value in batch["patient_id"]
            )

            all_targets.append(
                labels.cpu().numpy()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

        if not all_targets:

            raise ValueError(
                "Imaging evaluation loader is empty."
            )

        targets = np.concatenate(
            all_targets,
            axis=0,
        )

        probabilities = np.concatenate(
            all_probabilities,
            axis=0,
        )

        metrics = calculate_multilabel_metrics(
            targets,

            probabilities,

            class_names=class_names,

            threshold=self.threshold,
        )

        curves = {}

        for index, name in enumerate(
            class_names
        ):

            curves[name] = self._generate_curves(
                targets[:, index],

                probabilities[:, index],
            )

        return {
            "model_type": "imaging",

            "split": split,

            "evaluation_unit": "chest_xray",

            "image_count": int(len(targets)),

            "patient_count": len(seen_patients),

            "class_names": class_names,

            "metrics": metrics,

            "curves": curves,
        }

    @torch.inference_mode()
    def evaluate_multimodal(
        self,
        model,
        loader,
        config,
        evaluation_records,
        split: str = "development",
    ):
        """
        Evaluate verified linked multimodal samples.

        Requires an approved linkage manifest and
        matching evaluation loader.
        """

        from ml.training.train_multimodal import (
            require_linked_data,
            validate_batch,
            validate_linkage_records,
        )

        self._validate_split(split)

        require_linked_data(config)

        if not getattr(
            model,
            "linked_data_enabled",
            False,
        ):

            raise RuntimeError(
                "Multimodal model execution is disabled."
            )

        validate_linkage_records(
            evaluation_records,
            config,
        )

        allowed_records = set(
            evaluation_records
        )

        if len(allowed_records) != len(
            evaluation_records
        ):

            raise ValueError(
                "Duplicate multimodal manifest records."
            )

        model = self._prepare_model(model)

        all_targets = []

        all_probabilities = []

        seen_records = set()

        patient_ids = set()

        for batch in loader:

            validate_batch(
                batch,

                config,

                allowed_records=allowed_records,
            )

            for record in batch["linkage"]:

                if record in seen_records:

                    raise ValueError(
                        "Duplicate multimodal observation."
                    )

                seen_records.add(record)

                patient_ids.add(
                    record.clinical_patient_id
                )

            images = batch["images"].to(
                device=self.device,
                dtype=torch.float32,
            )

            clinical = batch[
                "clinical_features"
            ].to(
                device=self.device,
                dtype=torch.float32,
            )

            lengths = batch["lengths"]

            labels = batch["labels"].to(
                self.device
            )

            probabilities = model.predict_proba(
                images=images,

                clinical_features=clinical,

                lengths=lengths,

                linkage=batch["linkage"],
            )

            if probabilities.shape != labels.shape:

                raise ValueError(
                    "Multimodal prediction shape mismatch."
                )

            self._validate_probabilities(
                probabilities
            )

            all_targets.append(
                labels.cpu().numpy()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

        if not all_targets:

            raise ValueError(
                "Multimodal evaluation loader is empty."
            )

        if seen_records != allowed_records:

            raise ValueError(
                "Evaluation records do not match "
                "the complete linkage manifest."
            )

        targets = np.concatenate(
            all_targets
        )

        probabilities = np.concatenate(
            all_probabilities
        )

        metrics = calculate_binary_metrics(
            targets,

            probabilities,

            threshold=self.threshold,
        )

        curves = self._generate_curves(
            targets,
            probabilities,
        )

        return {
            "model_type": "multimodal",

            "split": split,

            "evaluation_unit": "prediction_window",

            "patient_count": len(patient_ids),

            "window_count": int(len(targets)),

            "metrics": metrics,

            "curves": curves,
        }

    @staticmethod
    def plot_roc_curve(
        curve,
        output_path,
        title="ROC Curve",
    ):
        """
        Save ROC curve visualization.
        """

        if curve is None:
            return False

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, axis = plt.subplots(
            figsize=(7, 6)
        )

        axis.plot(
            curve["false_positive_rate"],

            curve["true_positive_rate"],

            color="#24527A",

            linewidth=2,

            label=f"AUROC = {curve['auroc']:.4f}",
        )

        axis.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            linewidth=1,
        )

        axis.set_xlabel(
            "False Positive Rate"
        )

        axis.set_ylabel(
            "True Positive Rate"
        )

        axis.set_title(title)

        axis.set_xlim(0, 1)

        axis.set_ylim(0, 1.02)

        axis.grid(
            alpha=0.25
        )

        axis.legend(
            loc="lower right"
        )

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        return True

    @staticmethod
    def plot_precision_recall_curve(
        curve,
        output_path,
        prevalence=None,
        title="Precision-Recall Curve",
    ):
        """
        Save precision-recall visualization.
        """

        if curve is None:
            return False

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, axis = plt.subplots(
            figsize=(7, 6)
        )

        axis.plot(
            curve["recall"],

            curve["precision"],

            color="#30735E",

            linewidth=2,

            label=(
                f"Average precision = "
                f"{curve['average_precision']:.4f}"
            ),
        )

        if prevalence is not None:

            axis.axhline(
                y=prevalence,

                linestyle="--",

                color="gray",

                label=f"Prevalence = {prevalence:.4f}",
            )

        axis.set_xlabel("Recall")

        axis.set_ylabel("Precision")

        axis.set_title(title)

        axis.set_xlim(0, 1)

        axis.set_ylim(0, 1.02)

        axis.grid(alpha=0.25)

        axis.legend(loc="best")

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        return True

    @staticmethod
    def plot_confusion_matrix(
        metrics,
        output_path,
        title="Confusion Matrix",
    ):
        """
        Save a binary confusion matrix.
        """

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        matrix = np.array(
            [
                [
                    metrics["true_negative"],
                    metrics["false_positive"],
                ],

                [
                    metrics["false_negative"],
                    metrics["true_positive"],
                ],
            ],
            dtype=np.int64,
        )

        fig, axis = plt.subplots(
            figsize=(6, 5)
        )

        image = axis.imshow(
            matrix,
            cmap="Blues",
        )

        fig.colorbar(
            image,
            ax=axis,
        )

        axis.set_xticks(
            [0, 1],
            labels=["Negative", "Positive"],
        )

        axis.set_yticks(
            [0, 1],
            labels=["Negative", "Positive"],
        )

        axis.set_xlabel("Predicted Class")

        axis.set_ylabel("Actual Class")

        axis.set_title(title)

        color_threshold = matrix.max() / 2

        for row in range(2):

            for column in range(2):

                value = matrix[row, column]

                axis.text(
                    column,

                    row,

                    f"{value:,}",

                    ha="center",

                    va="center",

                    fontsize=13,

                    color=(
                        "white"
                        if value > color_threshold
                        else "black"
                    ),
                )

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        return True

    @staticmethod
    def plot_imaging_performance(
        per_class_metrics,
        output_path,
        title="Disease-wise Classification Performance",
    ):
        """
        Save class-wise AUROC and average precision.
        """

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        names = []

        auroc_values = []

        ap_values = []

        for name, metrics in per_class_metrics.items():

            if (
                metrics["auroc"] is None
                or metrics["average_precision"] is None
            ):
                continue

            names.append(name)

            auroc_values.append(
                metrics["auroc"]
            )

            ap_values.append(
                metrics["average_precision"]
            )

        if not names:
            return False

        positions = np.arange(
            len(names)
        )

        width = 0.35

        fig, axis = plt.subplots(
            figsize=(10, 7)
        )

        axis.barh(
            positions - width / 2,

            auroc_values,

            width,

            label="AUROC",

            color="#365E83",
        )

        axis.barh(
            positions + width / 2,

            ap_values,

            width,

            label="Average precision",

            color="#729B8B",
        )

        axis.set_yticks(
            positions,
            labels=names,
        )

        axis.set_xlim(0, 1)

        axis.set_xlabel("Score")

        axis.set_title(title)

        axis.grid(
            axis="x",
            alpha=0.2,
        )

        axis.legend()

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        return True

    def export_report(
        self,
        report: dict,
        generate_plots: bool = True,
    ):
        """
        Export aggregate evaluation results.

        Development results are stored separately
        from validation and test results.
        """

        model_type = report["model_type"]

        split = report["split"]

        self._validate_split(split)

        if model_type not in {
            "clinical",
            "imaging",
            "multimodal",
        }:

            raise ValueError(
                "Unsupported evaluation model type."
            )

        directory = (
            self.output_dir
            / split
            / model_type
        )

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_metrics(
            report,
            directory / "evaluation_report.json",
        )

        metrics = report["metrics"]

        title_prefix = (
            f"{model_type.title()} - "
            f"{split.replace('_', ' ').title()}"
        )

        if model_type == "imaging":

            per_class = pd.DataFrame.from_dict(
                metrics["per_class"],
                orient="index",
            )

            per_class.index.name = "disease"

            per_class.to_csv(
                directory / "per_class_metrics.csv"
            )

            summary = pd.DataFrame.from_dict(
                {
                    "macro": metrics["macro"],
                    "micro": metrics["micro"],
                },
                orient="index",
            )

            summary.to_csv(
                directory / "summary_metrics.csv"
            )

            if generate_plots:

                self.plot_imaging_performance(
                    metrics["per_class"],

                    directory / "disease_performance.png",

                    title=(
                        f"{title_prefix}\n"
                        "Disease-wise Performance"
                    ),
                )

        else:

            pd.DataFrame(
                [metrics]
            ).to_csv(
                directory / "classification_metrics.csv",

                index=False,
            )

            if model_type == "clinical":

                pd.DataFrame(
                    [report["patient_alert_summary"]]
                ).to_csv(
                    directory / "patient_alert_summary.csv",

                    index=False,
                )

            if generate_plots:

                self.plot_roc_curve(
                    report["curves"]["roc"],

                    directory / "roc_curve.png",

                    title=(
                        f"{title_prefix}\nROC Curve"
                    ),
                )

                self.plot_precision_recall_curve(
                    report["curves"]["precision_recall"],

                    directory / "precision_recall_curve.png",

                    prevalence=metrics["prevalence"],

                    title=(
                        f"{title_prefix}\n"
                        "Precision-Recall Curve"
                    ),
                )

                self.plot_confusion_matrix(
                    metrics,

                    directory / "confusion_matrix.png",

                    title=(
                        f"{title_prefix}\n"
                        "Confusion Matrix"
                    ),
                )

        return directory