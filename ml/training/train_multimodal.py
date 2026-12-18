"""
Multimodal training pipeline for early sepsis prediction.

Supports:
    - Verified patient-linked observations
    - Patient-level split validation
    - Temporal alignment validation
    - Multimodal optimization
    - Weighted binary classification
    - Gradient clipping
    - Validation metrics
    - Early stopping
    - Checkpoint persistence

Training requires an independently verified linked dataset.
Unrelated clinical and imaging datasets cannot be combined
through this training pipeline.
"""

import json
import random

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from torch import nn

from ml.models.fusion.feature_fusion import (
    LinkageRecord,
    FeatureFusion,
)

from ml.models.fusion.multimodal_model import (
    MultimodalSepsisModel,
    build_multimodal_model,
)

from ml.training.train_icu import (
    calculate_clinical_metrics,
)


@dataclass
class MultimodalTrainingConfig:

    output_dir: str = "artifacts/models/multimodal"

    epochs: int = 15

    learning_rate: float = 0.0001

    weight_decay: float = 0.0001

    patience: int = 4

    gradient_clip: float = 1.0

    threshold: float = 0.5

    max_positive_weight: float = 50.0

    seed: int = 42

    cpu_threads: int = 4

    linked_data_enabled: bool = False

    linkage_namespace: str = ""

    clinical_source: str = ""

    image_source: str = ""


def set_seed(seed: int):
    """
    Configure reproducible random seeds.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def get_device():
    """
    Select available computation hardware.
    """

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def validate_config(
    config: MultimodalTrainingConfig,
):
    """
    Validate training configuration.
    """

    if not isinstance(
        config,
        MultimodalTrainingConfig,
    ):

        raise TypeError(
            "Invalid multimodal training configuration."
        )

    if config.epochs <= 0:

        raise ValueError(
            "Epochs must be positive."
        )

    if config.learning_rate <= 0:

        raise ValueError(
            "Learning rate must be positive."
        )

    if config.weight_decay < 0:

        raise ValueError(
            "Weight decay cannot be negative."
        )

    if config.patience <= 0:

        raise ValueError(
            "Patience must be positive."
        )

    if config.gradient_clip <= 0:

        raise ValueError(
            "Gradient clipping value must be positive."
        )

    if not 0 < config.threshold < 1:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    if config.max_positive_weight < 1:

        raise ValueError(
            "Invalid positive weight limit."
        )

    if config.cpu_threads <= 0:

        raise ValueError(
            "CPU thread count must be positive."
        )

    if not isinstance(
        config.linked_data_enabled,
        bool,
    ):

        raise TypeError(
            "linked_data_enabled must be boolean."
        )


def require_linked_data(
    config: MultimodalTrainingConfig,
):
    """
    Require explicit linked dataset configuration.
    """

    validate_config(config)

    if not config.linked_data_enabled:

        raise RuntimeError(
            "Multimodal training is disabled. "
            "Verified patient-linked data is required."
        )

    required_metadata = (
        config.linkage_namespace,
        config.clinical_source,
        config.image_source,
    )

    if any(
        not isinstance(value, str)
        or not value.strip()
        for value in required_metadata
    ):

        raise ValueError(
            "Dataset sources and linkage namespace "
            "must be configured."
        )

    clinical_source = (
        config.clinical_source.lower()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )

    image_source = (
        config.image_source.lower()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )

    if (
        "physionet2019" in clinical_source
        and "nih" in image_source
    ):

        raise ValueError(
            "PhysioNet 2019 and NIH ChestX-ray14 "
            "cannot be used as paired patient data."
        )


def validate_linkage_records(
    records: Sequence[LinkageRecord],
    config: MultimodalTrainingConfig,
):
    """
    Check consistency of supplied linkage metadata.

    Authentic linkage must be established by the
    upstream dataset extraction process.
    """

    require_linked_data(config)

    if records is None or len(records) == 0:

        raise ValueError(
            "Linked patient records are required."
        )

    FeatureFusion.validate_linkage(
        records,
        len(records),
    )

    for record in records:

        if (
            record.linkage_namespace
            != config.linkage_namespace
        ):

            raise ValueError(
                "Patient linkage namespace mismatch."
            )

        if (
            record.clinical_source
            != config.clinical_source
        ):

            raise ValueError(
                "Unexpected clinical dataset source."
            )

        if (
            record.image_source
            != config.image_source
        ):

            raise ValueError(
                "Unexpected imaging dataset source."
            )


def validate_patient_separation(
    training_records: Sequence[LinkageRecord],
    validation_records: Sequence[LinkageRecord],
    config: MultimodalTrainingConfig,
):
    """
    Prevent patient overlap between training
    and validation partitions.
    """

    validate_linkage_records(
        training_records,
        config,
    )

    validate_linkage_records(
        validation_records,
        config,
    )

    training_ids = {
        record.clinical_patient_id
        for record in training_records
    }

    validation_ids = {
        record.clinical_patient_id
        for record in validation_records
    }

    overlap = training_ids.intersection(
        validation_ids
    )

    if overlap:

        raise RuntimeError(
            "Patient leakage detected between "
            "training and validation datasets."
        )

    return {
        "training_patients": len(training_ids),

        "validation_patients": len(validation_ids),

        "overlapping_patients": len(overlap),
    }


def validate_batch(
    batch: dict,
    config: MultimodalTrainingConfig,
    allowed_records=None,
):
    """
    Validate a linked multimodal training batch.

    Required fields:
        images
        clinical_features
        lengths
        labels
        linkage

    Each target corresponds to the prediction time
    specified in its linkage record.
    """

    require_linked_data(config)

    if not isinstance(batch, dict):

        raise TypeError(
            "Multimodal batch must be a dictionary."
        )

    required_fields = {
        "images",
        "clinical_features",
        "lengths",
        "labels",
        "linkage",
    }

    missing = required_fields - set(
        batch.keys()
    )

    if missing:

        raise ValueError(
            f"Missing multimodal fields: {missing}"
        )

    images = batch["images"]

    clinical = batch["clinical_features"]

    lengths = batch["lengths"]

    labels = batch["labels"]

    linkage = batch["linkage"]

    for name, tensor in {
        "images": images,
        "clinical_features": clinical,
        "lengths": lengths,
        "labels": labels,
    }.items():

        if not isinstance(tensor, torch.Tensor):

            raise TypeError(
                f"{name} must be a PyTorch tensor."
            )

    if images.ndim != 4:

        raise ValueError(
            "Invalid image tensor dimensions."
        )

    if images.shape[1] != 3:

        raise ValueError(
            "Expected three image channels."
        )

    if clinical.ndim != 3:

        raise ValueError(
            "Clinical inputs must be three-dimensional."
        )

    if lengths.ndim != 1:

        raise ValueError(
            "Sequence lengths must be one-dimensional."
        )

    if lengths.dtype not in (
        torch.int32,
        torch.int64,
    ):

        raise TypeError(
            "Sequence lengths must be integers."
        )

    if labels.ndim != 1:

        raise ValueError(
            "Expected one target per prediction window."
        )

    batch_size = images.shape[0]

    if batch_size == 0:

        raise ValueError(
            "Multimodal batch cannot be empty."
        )

    if (
        clinical.shape[0] != batch_size
        or lengths.shape[0] != batch_size
        or labels.shape[0] != batch_size
        or len(linkage) != batch_size
    ):

        raise ValueError(
            "Multimodal batch sizes do not match."
        )

    if (
        (lengths <= 0).any().item()
        or (lengths > clinical.shape[1]).any().item()
    ):

        raise ValueError(
            "Invalid clinical sequence lengths."
        )

    if not images.is_floating_point():

        raise TypeError(
            "Image data must be floating point."
        )

    if not clinical.is_floating_point():

        raise TypeError(
            "Clinical data must be floating point."
        )

    if not torch.isfinite(images).all().item():

        raise ValueError(
            "Invalid image values."
        )

    if not torch.isfinite(clinical).all().item():

        raise ValueError(
            "Invalid clinical values."
        )

    if not (
        (labels == 0) | (labels == 1)
    ).all().item():

        raise ValueError(
            "Training labels must be binary."
        )

    validate_linkage_records(
        linkage,
        config,
    )

    if allowed_records is not None:

        for record in linkage:

            if record not in allowed_records:

                raise ValueError(
                    "Patient record does not belong "
                    "to the authorized dataset split."
                )


def calculate_positive_weight(
    labels,
    max_weight=50.0,
):
    """
    Calculate positive class weighting from
    training prediction windows only.
    """

    labels = np.asarray(
        labels,
        dtype=np.float64,
    )

    if labels.ndim != 1 or len(labels) == 0:

        raise ValueError(
            "Expected a non-empty label array."
        )

    if not np.isin(labels, [0, 1]).all():

        raise ValueError(
            "Labels must be binary."
        )

    positive = int(
        np.sum(labels == 1)
    )

    negative = int(
        np.sum(labels == 0)
    )

    if positive == 0 or negative == 0:

        raise ValueError(
            "Both target classes are required."
        )

    weight = float(
        np.clip(
            negative / positive,
            1.0,
            max_weight,
        )
    )

    return torch.tensor(
        [weight],
        dtype=torch.float32,
    )


def build_optimizer(
    model: MultimodalSepsisModel,
    config: MultimodalTrainingConfig,
):
    """
    Create optimizer for trainable parameters.
    """

    validate_config(config)

    parameters = model.get_trainable_parameters()

    if not parameters:

        raise ValueError(
            "No trainable parameters available."
        )

    return torch.optim.AdamW(
        parameters,

        lr=config.learning_rate,

        weight_decay=config.weight_decay,
    )


def build_scheduler(optimizer):
    """
    Reduce learning rate when validation
    average precision stops improving.
    """

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,

        mode="max",

        factor=0.5,

        patience=1,
    )


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    config,
    allowed_records,
):
    """
    Train on verified paired observations.
    """

    require_linked_data(config)

    if not model.linked_data_enabled:

        raise RuntimeError(
            "Linked-data execution is disabled "
            "in the model."
        )

    model.train()

    total_loss = 0.0

    total_samples = 0

    for batch_index, batch in enumerate(loader):

        validate_batch(
            batch,
            config,
            allowed_records,
        )

        images = batch["images"].to(
            device=device,
            dtype=torch.float32,
        )

        clinical = batch["clinical_features"].to(
            device=device,
            dtype=torch.float32,
        )

        lengths = batch["lengths"]

        labels = batch["labels"].to(
            device=device,
            dtype=torch.float32,
        )

        linkage = batch["linkage"]

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            images=images,

            clinical_features=clinical,

            lengths=lengths,

            linkage=linkage,
        )

        if logits.shape != labels.shape:

            raise RuntimeError(
                "Prediction and label shapes differ."
            )

        loss = criterion(
            logits,
            labels,
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite multimodal training loss."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),

            max_norm=config.gradient_clip,

            error_if_nonfinite=True,
        )

        optimizer.step()

        batch_size = labels.shape[0]

        total_loss += loss.item() * batch_size

        total_samples += batch_size

        if (
            batch_index == 0
            or (batch_index + 1) % 25 == 0
        ):

            print(
                f"Batch {batch_index + 1} "
                f"| Loss: {loss.item():.4f}",
                flush=True,
            )

    if total_samples == 0:

        raise RuntimeError(
            "No linked training samples available."
        )

    return total_loss / total_samples


@torch.inference_mode()
def validate(
    model,
    loader,
    criterion,
    device,
    config,
    allowed_records,
):
    """
    Evaluate verified linked validation samples.
    """

    require_linked_data(config)

    if not model.linked_data_enabled:

        raise RuntimeError(
            "Linked-data execution is disabled."
        )

    model.eval()

    all_targets = []

    all_probabilities = []

    total_loss = 0.0

    total_samples = 0

    for batch in loader:

        validate_batch(
            batch,
            config,
            allowed_records,
        )

        images = batch["images"].to(
            device=device,
            dtype=torch.float32,
        )

        clinical = batch["clinical_features"].to(
            device=device,
            dtype=torch.float32,
        )

        lengths = batch["lengths"]

        labels = batch["labels"].to(
            device=device,
            dtype=torch.float32,
        )

        logits = model(
            images=images,

            clinical_features=clinical,

            lengths=lengths,

            linkage=batch["linkage"],
        )

        loss = criterion(
            logits,
            labels,
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite multimodal validation loss."
            )

        probabilities = torch.sigmoid(
            logits
        )

        batch_size = labels.shape[0]

        total_loss += loss.item() * batch_size

        total_samples += batch_size

        all_targets.append(
            labels.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    if total_samples == 0:

        raise RuntimeError(
            "No linked validation samples available."
        )

    targets = np.concatenate(
        all_targets
    )

    probabilities = np.concatenate(
        all_probabilities
    )

    metrics = calculate_clinical_metrics(
        targets,

        probabilities,

        threshold=config.threshold,
    )

    # Multimodal samples represent prediction windows.
    metrics["valid_windows"] = metrics.pop(
        "valid_hours"
    )

    metrics["positive_windows"] = metrics.pop(
        "positive_hours"
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    return metrics


def save_training_history(
    history,
    output_path,
):
    """
    Persist aggregate training results.
    """

    output_path = Path(output_path)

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
            history,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(
        output_path
    )


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    config,
    epoch,
    metrics,
    output_path,
):
    """
    Save trained multimodal model parameters.
    """

    require_linked_data(config)

    if not model.linked_data_enabled:

        raise RuntimeError(
            "Cannot save a trained multimodal "
            "checkpoint from a disabled model."
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "architecture": "MultimodalSepsisModel",

        "epoch": epoch,

        "model_config": model.get_model_config(),

        "training_config": asdict(config),

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "metrics": metrics,
    }

    temporary = output_path.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary,
    )

    temporary.replace(output_path)

    print(
        "Multimodal checkpoint saved:",
        output_path,
    )


def load_multimodal_model(
    checkpoint_path,
    device=None,
):
    """
    Restore a trusted multimodal checkpoint.

    Linked execution remains disabled by default.
    """

    if device is None:

        device = get_device()

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Checkpoint missing: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,

        map_location=device,

        weights_only=True,
    )

    if checkpoint.get("architecture") != (
        "MultimodalSepsisModel"
    ):

        raise ValueError(
            "Unsupported checkpoint architecture."
        )

    model_config = dict(
        checkpoint["model_config"]
    )

    model_config["pretrained_image"] = False

    model_config["linked_data_enabled"] = False

    model = build_multimodal_model(
        **model_config
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],

        strict=True,
    )

    model.eval()

    return model, checkpoint


def run_training(
    model,
    train_loader,
    validation_loader,
    training_records,
    validation_records,
    training_labels,
    config,
):
    """
    Execute supervised multimodal training.

    Requires verified linked datasets, split manifests
    and corresponding training labels.
    """

    require_linked_data(config)

    if not isinstance(
        model,
        MultimodalSepsisModel,
    ):

        raise TypeError(
            "Expected a MultimodalSepsisModel."
        )

    if not model.linked_data_enabled:

        raise RuntimeError(
            "Multimodal model execution is disabled."
        )

    if train_loader is None or validation_loader is None:

        raise ValueError(
            "Training and validation loaders are required."
        )

    split_summary = validate_patient_separation(
        training_records,

        validation_records,

        config,
    )

    if len(training_labels) != len(training_records):

        raise ValueError(
            "Training labels and linked records differ "
            "in length."
        )

    training_manifest = set(
        training_records
    )

    validation_manifest = set(
        validation_records
    )

    set_seed(config.seed)

    torch.set_num_threads(
        config.cpu_threads
    )

    device = get_device()

    model = model.to(device)

    output_dir = Path(
        config.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========== MULTIMODAL TRAINING ==========")

    print("Device:", device)

    print("Training configuration:", config)

    print("Patient split:", split_summary)

    positive_weight = calculate_positive_weight(
        training_labels,

        config.max_positive_weight,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = build_optimizer(
        model,
        config,
    )

    scheduler = build_scheduler(
        optimizer
    )

    best_score = float("-inf")

    best_epoch = 0

    patience_counter = 0

    history = []

    for epoch in range(1, config.epochs + 1):

        print(
            f"\n========== EPOCH "
            f"{epoch}/{config.epochs} =========="
        )

        training_loss = train_one_epoch(
            model,

            train_loader,

            criterion,

            optimizer,

            device,

            config,

            training_manifest,
        )

        metrics = validate(
            model,

            validation_loader,

            criterion,

            device,

            config,

            validation_manifest,
        )

        score = metrics["average_precision"]

        if score is None:

            raise RuntimeError(
                "Validation requires both positive "
                "and negative outcomes."
            )

        print(
            f"Training loss: {training_loss:.4f}"
        )

        print(
            f"Validation loss: "
            f"{metrics['loss']:.4f}"
        )

        print(
            f"Validation AUROC: "
            f"{metrics['auroc']:.4f}"
        )

        print(
            f"Validation average precision: "
            f"{score:.4f}"
        )

        print(
            f"Validation F1: "
            f"{metrics['f1_score']:.4f}"
        )

        history.append(
            {
                "epoch": epoch,

                "training_loss": training_loss,

                "validation": metrics,

                "learning_rate": (
                    optimizer.param_groups[0]["lr"]
                ),
            }
        )

        save_training_history(
            history,

            output_dir / "multimodal_history.json",
        )

        scheduler.step(score)

        if score > best_score:

            best_score = score

            best_epoch = epoch

            patience_counter = 0

            save_checkpoint(
                model,

                optimizer,

                scheduler,

                config,

                epoch,

                metrics,

                output_dir / "best_multimodal_model.pt",
            )

        else:

            patience_counter += 1

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{config.patience}"
            )

        if patience_counter >= config.patience:

            print("Early stopping activated.")

            break

    print("\n========== TRAINING COMPLETE ==========")

    print("Best epoch:", best_epoch)

    print(
        f"Best validation average precision: "
        f"{best_score:.4f}"
    )

    return history