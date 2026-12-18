"""
Evaluation metrics for multimodal sepsis prediction.

Supports:
    - Binary clinical classification
    - Multi-label chest X-ray classification
    - Masked hourly sequence evaluation
    - Confusion matrix metrics
    - AUROC
    - Average precision
    - Trapezoidal AUPRC
    - Brier score
    - Log loss
    - Threshold selection
    - JSON serialization
"""

import json

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def to_numpy(values):
    """
    Convert tensors or array-like inputs
    into NumPy arrays.
    """

    if isinstance(values, torch.Tensor):

        return values.detach().cpu().numpy()

    return np.asarray(values)


def safe_divide(
    numerator,
    denominator,
):
    """
    Return None when a metric is undefined.
    """

    if denominator == 0:

        return None

    return float(
        numerator / denominator
    )


def validate_binary_inputs(
    targets,
    probabilities,
):
    """
    Validate binary classification inputs.
    """

    targets = to_numpy(targets)

    probabilities = to_numpy(
        probabilities
    ).astype(np.float64)

    if targets.ndim != 1:

        raise ValueError(
            "Targets must be one-dimensional."
        )

    if probabilities.ndim != 1:

        raise ValueError(
            "Probabilities must be one-dimensional."
        )

    if targets.shape != probabilities.shape:

        raise ValueError(
            "Targets and probabilities must "
            "have identical shapes."
        )

    if len(targets) == 0:

        raise ValueError(
            "Evaluation inputs cannot be empty."
        )

    if not np.isin(targets, [0, 1]).all():

        raise ValueError(
            "Targets must contain only 0 and 1."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Probabilities contain NaN or infinite values."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    return (
        targets.astype(np.int64),
        probabilities,
    )


def validate_threshold(threshold):
    """
    Validate a classification threshold.
    """

    if not np.isfinite(threshold):

        raise ValueError(
            "Threshold must be finite."
        )

    if not 0.0 <= threshold <= 1.0:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )


def calculate_confusion_matrix(
    targets,
    probabilities,
    threshold: float = 0.5,
):
    """
    Calculate binary confusion matrix counts.
    """

    validate_threshold(threshold)

    targets, probabilities = (
        validate_binary_inputs(
            targets,
            probabilities,
        )
    )

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "true_positive": int(tp),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),
    }


def calculate_binary_metrics(
    targets,
    probabilities,
    threshold: float = 0.5,
):
    """
    Calculate binary classification metrics.

    Appropriate for:
        - Hourly clinical prediction
        - Individual imaging labels
        - Verified multimodal predictions

    Undefined metrics are represented by None.
    """

    validate_threshold(threshold)

    targets, probabilities = (
        validate_binary_inputs(
            targets,
            probabilities,
        )
    )

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    counts = calculate_confusion_matrix(
        targets,
        probabilities,
        threshold,
    )

    tp = counts["true_positive"]

    tn = counts["true_negative"]

    fp = counts["false_positive"]

    fn = counts["false_negative"]

    total = len(targets)

    positive_count = int(
        targets.sum()
    )

    negative_count = total - positive_count

    accuracy = safe_divide(
        tp + tn,
        total,
    )

    precision = safe_divide(
        tp,
        tp + fp,
    )

    sensitivity = safe_divide(
        tp,
        tp + fn,
    )

    specificity = safe_divide(
        tn,
        tn + fp,
    )

    negative_predictive_value = safe_divide(
        tn,
        tn + fn,
    )

    false_positive_rate = safe_divide(
        fp,
        fp + tn,
    )

    false_negative_rate = safe_divide(
        fn,
        fn + tp,
    )

    f1_score_value = safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    balanced_accuracy = None

    if (
        sensitivity is not None
        and specificity is not None
    ):

        balanced_accuracy = float(
            (sensitivity + specificity) / 2
        )

    has_both_classes = (
        positive_count > 0
        and negative_count > 0
    )

    auroc = None

    average_precision = None

    auprc = None

    mcc = None

    if has_both_classes:

        auroc = float(
            roc_auc_score(
                targets,
                probabilities,
            )
        )

        average_precision = float(
            average_precision_score(
                targets,
                probabilities,
            )
        )

        precision_curve, recall_curve, _ = (
            precision_recall_curve(
                targets,
                probabilities,
            )
        )

        auprc = float(
            auc(
                recall_curve,
                precision_curve,
            )
        )

        if len(np.unique(predictions)) == 2:

            mcc = float(
                matthews_corrcoef(
                    targets,
                    predictions,
                )
            )

    brier = float(
        brier_score_loss(
            targets,
            probabilities,
        )
    )

    logarithmic_loss = float(
        log_loss(
            targets,
            probabilities,
            labels=[0, 1],
        )
    )

    return {
        "sample_count": int(total),

        "positive_count": positive_count,

        "negative_count": negative_count,

        "prevalence": float(
            positive_count / total
        ),

        "threshold": float(threshold),

        "accuracy": accuracy,

        "balanced_accuracy": balanced_accuracy,

        "precision": precision,

        "recall": sensitivity,

        "sensitivity": sensitivity,

        "specificity": specificity,

        "f1_score": f1_score_value,

        "auroc": auroc,

        "average_precision": average_precision,

        "auprc": auprc,

        "negative_predictive_value": (
            negative_predictive_value
        ),

        "false_positive_rate": false_positive_rate,

        "false_negative_rate": false_negative_rate,

        "matthews_correlation": mcc,

        "brier_score": brier,

        "log_loss": logarithmic_loss,

        **counts,
    }


def calculate_masked_metrics(
    targets,
    probabilities,
    valid_mask,
    threshold: float = 0.5,
):
    """
    Exclude padded positions from sequence evaluation.

    Expected input shapes:
        targets: (batch, sequence)
        probabilities: (batch, sequence)
        valid_mask: (batch, sequence)
    """

    targets = to_numpy(targets)

    probabilities = to_numpy(probabilities)

    valid_mask = to_numpy(valid_mask)

    if targets.ndim != 2:

        raise ValueError(
            "Expected two-dimensional sequence targets."
        )

    if (
        targets.shape != probabilities.shape
        or targets.shape != valid_mask.shape
    ):

        raise ValueError(
            "Sequence tensor shapes do not match."
        )

    if valid_mask.dtype != np.bool_:

        raise TypeError(
            "Valid mask must contain boolean values."
        )

    if not valid_mask.any():

        raise ValueError(
            "No valid observation hours."
        )

    valid_targets = targets[valid_mask]

    valid_probabilities = probabilities[
        valid_mask
    ]

    metrics = calculate_binary_metrics(
        valid_targets,

        valid_probabilities,

        threshold=threshold,
    )

    metrics["valid_hours"] = int(
        valid_mask.sum()
    )

    metrics["excluded_padding"] = int(
        (~valid_mask).sum()
    )

    metrics["sequence_count"] = int(
        targets.shape[0]
    )

    return metrics


def calculate_multilabel_metrics(
    targets,
    probabilities,
    class_names: Sequence[str],
    threshold: float = 0.5,
):
    """
    Calculate per-class, macro and micro metrics
    for multi-label imaging classification.
    """

    validate_threshold(threshold)

    targets = to_numpy(targets)

    probabilities = to_numpy(
        probabilities
    ).astype(np.float64)

    class_names = list(class_names)

    if targets.ndim != 2:

        raise ValueError(
            "Multi-label targets must be two-dimensional."
        )

    if targets.shape != probabilities.shape:

        raise ValueError(
            "Multi-label array dimensions differ."
        )

    if targets.shape[0] == 0:

        raise ValueError(
            "No imaging samples supplied."
        )

    if targets.shape[1] == 0:

        raise ValueError(
            "No output classes supplied."
        )

    if targets.shape[1] != len(class_names):

        raise ValueError(
            "Class name count does not match labels."
        )

    if len(class_names) != len(set(class_names)):

        raise ValueError(
            "Duplicate class names detected."
        )

    per_class = {}

    for index, name in enumerate(class_names):

        metrics = calculate_binary_metrics(
            targets[:, index],

            probabilities[:, index],

            threshold=threshold,
        )

        per_class[name] = metrics

    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "sensitivity",
        "specificity",
        "f1_score",
        "auroc",
        "average_precision",
        "auprc",
        "negative_predictive_value",
        "false_positive_rate",
        "false_negative_rate",
        "matthews_correlation",
        "brier_score",
        "log_loss",
    )

    macro_metrics = {}

    contributing_classes = {}

    for metric_name in metric_names:

        values = [
            results[metric_name]
            for results in per_class.values()
            if results[metric_name] is not None
        ]

        macro_metrics[metric_name] = (
            float(np.mean(values))
            if values
            else None
        )

        contributing_classes[metric_name] = len(
            values
        )

    micro_metrics = calculate_binary_metrics(
        targets.reshape(-1),

        probabilities.reshape(-1),

        threshold=threshold,
    )

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    exact_match_accuracy = float(
        np.mean(
            np.all(
                predictions == targets,
                axis=1,
            )
        )
    )

    return {
        "sample_count": int(
            targets.shape[0]
        ),

        "class_count": int(
            targets.shape[1]
        ),

        "threshold": float(threshold),

        "exact_match_accuracy": (
            exact_match_accuracy
        ),

        "macro": macro_metrics,

        "micro": micro_metrics,

        "contributing_classes": contributing_classes,

        "per_class": per_class,
    }


def generate_roc_curve(
    targets,
    probabilities,
):
    """
    Generate ROC curve coordinates.
    """

    targets, probabilities = (
        validate_binary_inputs(
            targets,
            probabilities,
        )
    )

    if len(np.unique(targets)) < 2:

        raise ValueError(
            "ROC curve requires both target classes."
        )

    fpr, tpr, thresholds = roc_curve(
        targets,
        probabilities,
    )

    clean_thresholds = [
        float(value)
        if np.isfinite(value)
        else None
        for value in thresholds
    ]

    return {
        "false_positive_rate": fpr.tolist(),

        "true_positive_rate": tpr.tolist(),

        "thresholds": clean_thresholds,

        "auroc": float(
            auc(fpr, tpr)
        ),
    }


def generate_precision_recall_curve(
    targets,
    probabilities,
):
    """
    Generate precision-recall curve coordinates.
    """

    targets, probabilities = (
        validate_binary_inputs(
            targets,
            probabilities,
        )
    )

    if len(np.unique(targets)) < 2:

        raise ValueError(
            "Precision-recall curve requires "
            "both target classes."
        )

    precision, recall, thresholds = (
        precision_recall_curve(
            targets,
            probabilities,
        )
    )

    return {
        "precision": precision.tolist(),

        "recall": recall.tolist(),

        "thresholds": thresholds.tolist(),

        "average_precision": float(
            average_precision_score(
                targets,
                probabilities,
            )
        ),

        "auprc": float(
            auc(
                recall,
                precision,
            )
        ),
    }


def select_validation_threshold(
    targets,
    probabilities,
    method: str = "f1",
    min_sensitivity: Optional[float] = None,
):
    """
    Select a threshold using validation data only.

    Supported methods:
        - f1
        - youden
        - balanced_accuracy

    Never use held-out test labels for threshold tuning.
    """

    targets, probabilities = (
        validate_binary_inputs(
            targets,
            probabilities,
        )
    )

    supported_methods = {
        "f1",
        "youden",
        "balanced_accuracy",
    }

    if method not in supported_methods:

        raise ValueError(
            f"Unsupported threshold method: {method}"
        )

    if len(np.unique(targets)) < 2:

        raise ValueError(
            "Threshold selection requires both classes."
        )

    if min_sensitivity is not None:

        validate_threshold(
            min_sensitivity
        )

    order = np.argsort(
        -probabilities,
        kind="stable",
    )

    sorted_targets = targets[order]

    sorted_probabilities = probabilities[order]

    cumulative_tp = np.cumsum(
        sorted_targets
    )

    cumulative_fp = np.cumsum(
        1 - sorted_targets
    )

    boundaries = np.r_[
        np.where(
            np.diff(sorted_probabilities) != 0
        )[0],
        len(sorted_probabilities) - 1,
    ]

    thresholds = sorted_probabilities[
        boundaries
    ]

    tp = cumulative_tp[boundaries]

    fp = cumulative_fp[boundaries]

    positive_total = int(
        targets.sum()
    )

    negative_total = (
        len(targets) - positive_total
    )

    fn = positive_total - tp

    tn = negative_total - fp

    sensitivity = tp / positive_total

    specificity = tn / negative_total

    if method == "f1":

        scores = (
            2 * tp
            / (2 * tp + fp + fn)
        )

    elif method == "youden":

        scores = (
            sensitivity + specificity - 1
        )

    else:

        scores = (
            sensitivity + specificity
        ) / 2

    eligible = np.ones(
        len(scores),
        dtype=bool,
    )

    if min_sensitivity is not None:

        eligible &= (
            sensitivity >= min_sensitivity
        )

    if not eligible.any():

        raise ValueError(
            "No threshold satisfies the requested "
            "sensitivity constraint."
        )

    candidate_indices = np.flatnonzero(
        eligible
    )

    best_index = candidate_indices[
        np.argmax(scores[candidate_indices])
    ]

    selected_threshold = float(
        thresholds[best_index]
    )

    selected_metrics = calculate_binary_metrics(
        targets,

        probabilities,

        threshold=selected_threshold,
    )

    return {
        "method": method,

        "threshold": selected_threshold,

        "selection_score": float(
            scores[best_index]
        ),

        "minimum_sensitivity": min_sensitivity,

        "validation_metrics": selected_metrics,
    }


def save_metrics(
    metrics: dict,
    output_path: Union[str, Path],
):
    """
    Save aggregate metrics to JSON.

    Patient records and individual predictions
    should not be included in this export.
    """

    if not isinstance(metrics, dict):

        raise TypeError(
            "Metrics must be a dictionary."
        )

    output_path = Path(output_path)

    if output_path.suffix.lower() != ".json":

        raise ValueError(
            "Metrics output must use JSON format."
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
            metrics,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(
        output_path
    )


def load_metrics(
    input_path: Union[str, Path],
):
    """
    Load previously exported evaluation metrics.
    """

    input_path = Path(input_path)

    if not input_path.is_file():

        raise FileNotFoundError(
            f"Metrics file missing: {input_path}"
        )

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        metrics = json.load(
            file
        )

    if not isinstance(metrics, dict):

        raise ValueError(
            "Invalid metrics file format."
        )

    return metrics