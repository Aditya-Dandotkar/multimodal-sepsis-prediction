"""
Clinical Logistic Regression Baseline.

Project:
Multimodal Sepsis Prediction Using Deep Learning
and Agentic AI.

Uses verified PhysioNet Set A patient partitions.

Training and validation are performed independently.
Calibration patients and Set B are excluded.

This is a research baseline.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.training.clinical_data import (
    ClinicalDataConfig,
    ClinicalDataManager,
)


# ==========================================================
# BASELINE CONFIGURATION
# ==========================================================

@dataclass
class BaselineConfig:

    development_mode: bool = True

    development_train_patients: int = 256

    development_validation_patients: int = 64

    batch_size: int = 16

    max_iterations: int = 500

    regularization_strength: float = 1.0

    threshold: float = 0.5

    seed: int = 42

    max_positive_weight: float = 50.0

    verify_file_hashes: bool = True

    output_root: str = (
        "artifacts/models/clinical_baseline"
    )

    def validate(self):

        if self.batch_size <= 0:

            raise ValueError(
                "Batch size must be positive."
            )

        if self.max_iterations <= 0:

            raise ValueError(
                "Maximum iterations must be positive."
            )

        if (
            not np.isfinite(
                self.regularization_strength
            )
            or self.regularization_strength <= 0
        ):

            raise ValueError(
                "Regularization strength must be positive."
            )

        if not 0 < self.threshold < 1:

            raise ValueError(
                "Threshold must lie between zero and one."
            )

        if self.seed < 0:

            raise ValueError(
                "Invalid random seed."
            )

        if self.development_train_patients < 2:

            raise ValueError(
                "Insufficient development training patients."
            )

        if self.development_validation_patients < 2:

            raise ValueError(
                "Insufficient development validation patients."
            )

    def output_directory(self) -> Path:

        mode = (
            "development"
            if self.development_mode
            else "full"
        )

        return Path(self.output_root) / mode


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

def extract_hourly_features(
    loader,
    partition_name: str,
):

    print(
        f"\n========== {partition_name.upper()} "
        "FEATURE EXTRACTION =========="
    )

    feature_batches = []
    target_batches = []

    total_valid_hours = 0
    total_padded_hours = 0

    total_batches = len(loader)

    if total_batches == 0:

        raise ValueError(
            "DataLoader is empty."
        )

    for index, batch in enumerate(
        loader,
        start=1,
    ):

        features = batch["features"]

        labels = batch["labels"]

        mask = batch["valid_mask"]

        if features.ndim != 3:

            raise ValueError(
                "Unexpected clinical input shape."
            )

        if features.shape[-1] != 116:

            raise ValueError(
                "Expected 116 processed features."
            )

        if labels.shape != mask.shape:

            raise ValueError(
                "Label and mask shapes differ."
            )

        if features.shape[:2] != mask.shape:

            raise ValueError(
                "Feature and mask shapes differ."
            )

        valid_features = (
            features[mask]
            .detach()
            .cpu()
            .numpy()
        )

        valid_labels = (
            labels[mask]
            .detach()
            .cpu()
            .numpy()
        )

        if not np.isfinite(valid_features).all():

            raise ValueError(
                "Invalid clinical features."
            )

        if not np.isin(
            valid_labels,
            [0, 1],
        ).all():

            raise ValueError(
                "Invalid target labels."
            )

        feature_batches.append(
            valid_features.astype(
                np.float32,
                copy=False,
            )
        )

        target_batches.append(
            valid_labels.astype(
                np.int64,
                copy=False,
            )
        )

        total_valid_hours += len(valid_labels)

        total_padded_hours += int(
            (~mask).sum().item()
        )

        if (
            index == 1
            or index % 50 == 0
            or index == total_batches
        ):

            print(
                f"Batch {index}/{total_batches} "
                f"| Valid hours: {total_valid_hours:,}"
            )

    X = np.concatenate(
        feature_batches,
        axis=0,
    )

    y = np.concatenate(
        target_batches,
        axis=0,
    )

    if len(X) != len(y):

        raise RuntimeError(
            "Feature and target counts differ."
        )

    if len(np.unique(y)) != 2:

        raise ValueError(
            "Both target classes are required."
        )

    print("\nFeature matrix:", X.shape)
    print("Target vector:", y.shape)

    print(
        "Positive hours:",
        int(np.sum(y == 1)),
    )

    print(
        "Negative hours:",
        int(np.sum(y == 0)),
    )

    print(
        "Excluded padding:",
        total_padded_hours,
    )

    print(
        "Feature memory (MB):",
        round(X.nbytes / (1024 ** 2), 2),
    )

    return X, y


# ==========================================================
# BASELINE MODEL
# ==========================================================

def build_baseline_model(
    config: BaselineConfig,
    positive_weight: float,
) -> LogisticRegression:

    config.validate()

    if (
        not np.isfinite(positive_weight)
        or positive_weight <= 0
    ):

        raise ValueError(
            "Invalid positive class weight."
        )

    model = LogisticRegression(
        solver="lbfgs",
        C=config.regularization_strength,
        max_iter=config.max_iterations,
        class_weight={
            0: 1.0,
            1: float(positive_weight),
        },
        random_state=config.seed,
        tol=1e-4,
    )

    return model


# ==========================================================
# MODEL TRAINING
# ==========================================================

def fit_baseline(
    model: LogisticRegression,
    X_train: np.ndarray,
    y_train: np.ndarray,
):

    print("\n========== LOGISTIC REGRESSION TRAINING ==========")

    if X_train.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional feature matrix."
        )

    if X_train.shape[1] != 116:

        raise ValueError(
            "Invalid input feature dimension."
        )

    if len(X_train) != len(y_train):

        raise ValueError(
            "Feature and label length mismatch."
        )

    if not np.isfinite(X_train).all():

        raise ValueError(
            "Training features contain invalid values."
        )

    if not np.isin(y_train, [0, 1]).all():

        raise ValueError(
            "Training labels must be binary."
        )

    if len(np.unique(y_train)) != 2:

        raise ValueError(
            "Both training classes are required."
        )

    start = time.time()

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        model.fit(
            X_train,
            y_train,
        )

    convergence_warnings = [
        warning
        for warning in captured
        if issubclass(
            warning.category,
            ConvergenceWarning,
        )
    ]

    training_seconds = time.time() - start

    if not np.isfinite(model.coef_).all():

        raise RuntimeError(
            "Model coefficients contain invalid values."
        )

    if not np.isfinite(model.intercept_).all():

        raise RuntimeError(
            "Model intercept contains invalid values."
        )

    converged = len(
        convergence_warnings
    ) == 0

    print("Training completed")

    print(
        "Training duration:",
        round(training_seconds, 2),
        "seconds",
    )

    print(
        "Iterations:",
        int(model.n_iter_.max()),
    )

    print("Converged:", converged)

    print(
        "Coefficient shape:",
        model.coef_.shape,
    )

    if not converged:

        print(
            "WARNING: Model convergence "
            "requires further review."
        )

        for warning in convergence_warnings:

            print(str(warning.message))

    return {
        "training_seconds": float(
            training_seconds
        ),
        "iterations": int(
            model.n_iter_.max()
        ),
        "converged": converged,
    }


# ==========================================================
# EVALUATION
# ==========================================================

def evaluate_baseline(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict:

    y_true = np.asarray(
        y_true
    ).reshape(-1)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    ).reshape(-1)

    if len(y_true) != len(probabilities):

        raise ValueError(
            "Prediction and target length mismatch."
        )

    if len(y_true) == 0:

        raise ValueError(
            "Empty evaluation inputs."
        )

    if not 0 < threshold < 1:

        raise ValueError(
            "Invalid evaluation threshold."
        )

    if not np.isin(y_true, [0, 1]).all():

        raise ValueError(
            "Evaluation labels must be binary."
        )

    if len(np.unique(y_true)) != 2:

        raise ValueError(
            "Both target classes are required."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid prediction values."
        )

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):

        raise ValueError(
            "Probabilities outside valid range."
        )

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    sensitivity = tp / (tp + fn)

    specificity = tn / (tn + fp)

    metrics = {
        "observation_hours": int(
            len(y_true)
        ),

        "positive_hours": int(
            np.sum(y_true == 1)
        ),

        "negative_hours": int(
            np.sum(y_true == 0)
        ),

        "positive_prevalence": float(
            np.mean(y_true)
        ),

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),

        "auroc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "sensitivity": float(
            sensitivity
        ),

        "specificity": float(
            specificity
        ),

        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        ),

        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1],
            )
        ),

        "true_positive": int(tp),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),
    }

    return metrics


def print_metrics(
    metrics: dict,
    title: str,
) -> None:

    print(f"\n========== {title} ==========")

    for name, value in metrics.items():

        if isinstance(value, float):

            print(
                f"{name:<24} {value:.6f}"
            )

        else:

            print(
                f"{name:<24} {value}"
            )


# ==========================================================
# FEATURE COEFFICIENTS
# ==========================================================

def export_coefficients(
    model: LogisticRegression,
    feature_names: list,
    output_directory: Path,
) -> pd.DataFrame:

    coefficients = model.coef_[0]

    if len(coefficients) != len(feature_names):

        raise ValueError(
            "Feature name and coefficient mismatch."
        )

    table = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(
                coefficients
            ),
        }
    )

    table = table.sort_values(
        "absolute_coefficient",
        ascending=False,
    ).reset_index(drop=True)

    table.to_csv(
        output_directory
        / "feature_coefficients.csv",
        index=False,
    )

    print("\n========== TOP 10 ABSOLUTE COEFFICIENTS ==========")

    print(
        table.head(10).to_string(
            index=False
        )
    )

    return table


# ==========================================================
# SAVE MODEL AND REPORTS
# ==========================================================

def save_artifacts(
    model,
    manager,
    config,
    training_info,
    train_metrics,
    validation_metrics,
    feature_names,
):

    output_directory = (
        config.output_directory()
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        output_directory
        / "logistic_regression.joblib"
    )

    preprocessing_path = (
        output_directory
        / "preprocessing"
    )

    manager.pipeline.save(
        preprocessing_path
    )

    checkpoint = {
        "model": model,
        "model_type": "LogisticRegression",
        "feature_names": feature_names,
        "feature_dimension": len(
            feature_names
        ),
        "development_run": (
            config.development_mode
        ),
        "manifest_fingerprint": (
            manager.manifest_fingerprint
        ),
        "positive_weight": float(
            manager.positive_weight.item()
        ),
        "threshold": config.threshold,
        "calibration_applied": False,
    }

    joblib.dump(
        checkpoint,
        model_path,
    )

    report = {
        "model": "LogisticRegression",
        "dataset": "PhysioNet 2019 Set A",
        "development_run": (
            config.development_mode
        ),
        "configuration": asdict(config),
        "manifest_fingerprint": (
            manager.manifest_fingerprint
        ),
        "training_information": (
            training_info
        ),
        "data_status": (
            manager.get_status()
        ),
        "training_metrics": train_metrics,
        "validation_metrics": (
            validation_metrics
        ),
        "calibration_applied": False,
        "independent_test_evaluated": False,
    }

    report_path = (
        output_directory
        / "baseline_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as stream:

        json.dump(
            report,
            stream,
            indent=4,
            allow_nan=False,
        )

    pd.DataFrame(
        [
            {
                "partition": "train",
                **train_metrics,
            },
            {
                "partition": "validation",
                **validation_metrics,
            },
        ]
    ).to_csv(
        output_directory
        / "baseline_metrics.csv",
        index=False,
    )

    export_coefficients(
        model,
        feature_names,
        output_directory,
    )

    print("\n========== SAVED ARTIFACTS ==========")

    print("Model:", model_path)

    print(
        "Preprocessing:",
        preprocessing_path,
    )

    print(
        "Report:",
        report_path,
    )

    print(
        "Metrics:",
        output_directory / "baseline_metrics.csv",
    )

    print(
        "Coefficients:",
        output_directory / "feature_coefficients.csv",
    )

    return model_path, report_path


# ==========================================================
# COMPLETE EXPERIMENT
# ==========================================================

def run_experiment(
    config: BaselineConfig,
):

    config.validate()

    start = time.time()

    print("\n==========================================")
    print(" CLINICAL LOGISTIC REGRESSION BASELINE")
    print("==========================================")

    print(
        "Development mode:",
        config.development_mode,
    )

    print("Batch size:", config.batch_size)

    print("Random seed:", config.seed)

    print(
        "Maximum iterations:",
        config.max_iterations,
    )

    data_config = ClinicalDataConfig(
        batch_size=config.batch_size,
        seed=config.seed,
        development_mode=config.development_mode,
        development_train_patients=(
            config.development_train_patients
        ),
        development_validation_patients=(
            config.development_validation_patients
        ),
        verify_file_hashes=(
            config.verify_file_hashes
        ),
        max_positive_weight=(
            config.max_positive_weight
        ),
    )

    manager = ClinicalDataManager(
        data_config
    ).prepare()

    X_train, y_train = extract_hourly_features(
        manager.train_loader,
        "training",
    )

    X_validation, y_validation = (
        extract_hourly_features(
            manager.validation_loader,
            "validation",
        )
    )

    if not config.development_mode:

        if len(y_train) != 552665:

            raise RuntimeError(
                "Unexpected training observation count."
            )

        if len(y_validation) != 118499:

            raise RuntimeError(
                "Unexpected validation observation count."
            )

        if int(y_train.sum()) != 11999:

            raise RuntimeError(
                "Unexpected training positive hours."
            )

        if int(y_validation.sum()) != 2563:

            raise RuntimeError(
                "Unexpected validation positive hours."
            )

    feature_names = list(
        manager.pipeline
        .get_clinical_feature_names()
    )

    if len(feature_names) != 116:

        raise RuntimeError(
            "Feature schema mismatch."
        )

    weight = float(
        manager.positive_weight.item()
    )

    model = build_baseline_model(
        config,
        weight,
    )

    training_info = fit_baseline(
        model,
        X_train,
        y_train,
    )

    print("\n========== GENERATING PREDICTIONS ==========")

    train_probabilities = (
        model.predict_proba(X_train)[:, 1]
    )

    validation_probabilities = (
        model.predict_proba(X_validation)[:, 1]
    )

    train_metrics = evaluate_baseline(
        y_train,
        train_probabilities,
        config.threshold,
    )

    validation_metrics = evaluate_baseline(
        y_validation,
        validation_probabilities,
        config.threshold,
    )

    print_metrics(
        train_metrics,
        "TRAINING METRICS",
    )

    print_metrics(
        validation_metrics,
        "VALIDATION METRICS",
    )

    model_path, report_path = save_artifacts(
        model,
        manager,
        config,
        training_info,
        train_metrics,
        validation_metrics,
        feature_names,
    )

    print("\n========== CHECKPOINT RESTORATION ==========")

    restored = joblib.load(
        model_path
    )

    restored_probabilities = (
        restored["model"]
        .predict_proba(X_validation)[:, 1]
    )

    np.testing.assert_allclose(
        restored_probabilities,
        validation_probabilities,
        rtol=1e-6,
        atol=1e-7,
    )

    print("Saved model restoration passed")

    print("\n========== EXPERIMENT SUMMARY ==========")

    print(
        "Training AUROC:",
        round(train_metrics["auroc"], 6),
    )

    print(
        "Validation AUROC:",
        round(validation_metrics["auroc"], 6),
    )

    print(
        "Training AP:",
        round(
            train_metrics["average_precision"],
            6,
        ),
    )

    print(
        "Validation AP:",
        round(
            validation_metrics["average_precision"],
            6,
        ),
    )

    print(
        "Total execution time:",
        round(time.time() - start, 2),
        "seconds",
    )

    print(
        "Converged:",
        training_info["converged"],
    )

    if config.development_mode:

        print("\nDEVELOPMENT BASELINE RUN COMPLETED")

        print(
            "Development metrics are not "
            "final research results."
        )

    else:

        print("\nFULL BASELINE TRAINING COMPLETED")

        print(
            "Independent Set B evaluation pending."
        )

    print("Calibration partition excluded")
    print("Set B excluded")

    return {
        "model": model,
        "manager": manager,
        "training_info": training_info,
        "training_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "model_path": model_path,
        "report_path": report_path,
    }


# ==========================================================
# COMMAND LINE
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Train clinical logistic regression baseline."
        )
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the complete training partition.",
    )

    arguments = parser.parse_args()

    configuration = BaselineConfig(
        development_mode=not arguments.full,
    )

    run_experiment(configuration)