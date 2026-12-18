"""
Training pipeline for NIH ChestX-ray14 classification.

Features:
    - Patient-level training and validation split
    - Frozen DenseNet121 backbone
    - Trainable image projection
    - Multi-label classification
    - Class imbalance handling
    - Validation metrics
    - Early stopping
    - Model checkpoint saving
    - Training history export
"""

import argparse
import json
import random

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from sklearn.model_selection import GroupShuffleSplit

from torch import nn
from torch.utils.data import DataLoader, Subset

from ml.data.nih_dataset import NIHChestXrayDataset

from ml.models.imaging.image_encoder import (
    build_image_encoder,
)

from ml.preprocessing.image_preprocessing import (
    get_train_transforms,
    get_validation_transforms,
)


@dataclass
class ImagingTrainingConfig:

    data_root: str = "data/raw/nih_chestxray14"

    output_dir: str = "artifacts/models/imaging"

    image_size: int = 224

    embedding_dim: int = 256

    hidden_dim: int = 512

    dropout: float = 0.3

    batch_size: int = 8

    epochs: int = 10

    learning_rate: float = 0.0001

    weight_decay: float = 0.0001

    validation_fraction: float = 0.2

    patience: int = 3

    seed: int = 42

    num_workers: int = 0

    max_positive_weight: float = 30.0

    pretrained: bool = True

    freeze_backbone: bool = True


def set_seed(seed: int):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


class ImagingClassifier(nn.Module):
    """
    Image encoder with a multi-label classification head.
    """

    def __init__(
        self,
        config: ImagingTrainingConfig,
    ):
        super().__init__()

        self.encoder = build_image_encoder(
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            pretrained=config.pretrained,
            freeze_backbone=config.freeze_backbone,
        )

        self.classifier = nn.Linear(
            config.embedding_dim,
            len(NIHChestXrayDataset.DISEASES),
        )

        nn.init.xavier_uniform_(
            self.classifier.weight
        )

        nn.init.zeros_(
            self.classifier.bias
        )

    def forward(self, images):

        embeddings = self.encoder(images)

        logits = self.classifier(embeddings)

        return logits

    @torch.inference_mode()
    def predict_proba(self, images):

        previous_mode = self.training

        self.eval()

        try:
            return torch.sigmoid(
                self.forward(images)
            )

        finally:
            self.train(previous_mode)


def create_datasets(
    config: ImagingTrainingConfig,
):
    """
    Split official train_val data by patient ID.
    """

    train_dataset = NIHChestXrayDataset(
        root_dir=config.data_root,
        split="train_val",
        transform=get_train_transforms(
            config.image_size
        ),
    )

    validation_dataset = NIHChestXrayDataset(
        root_dir=config.data_root,
        split="train_val",
        transform=get_validation_transforms(
            config.image_size
        ),
    )

    if not train_dataset.data["Image Index"].equals(
        validation_dataset.data["Image Index"]
    ):
        raise RuntimeError(
            "Dataset ordering mismatch."
        )

    groups = train_dataset.data[
        "Patient ID"
    ].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=config.validation_fraction,
        random_state=config.seed,
    )

    train_indices, validation_indices = next(
        splitter.split(
            train_dataset.data,
            groups=groups,
        )
    )

    train_patients = set(groups[train_indices])

    validation_patients = set(
        groups[validation_indices]
    )

    overlap = train_patients.intersection(
        validation_patients
    )

    if overlap:
        raise RuntimeError(
            "Patient leakage detected."
        )

    train_subset = Subset(
        train_dataset,
        train_indices.tolist(),
    )

    validation_subset = Subset(
        validation_dataset,
        validation_indices.tolist(),
    )

    print("\n========== DATASET SPLIT ==========")

    print("Training images:", len(train_subset))

    print(
        "Validation images:",
        len(validation_subset),
    )

    print("Training patients:", len(train_patients))

    print(
        "Validation patients:",
        len(validation_patients),
    )

    print("Overlapping patients:", len(overlap))

    return train_subset, validation_subset


def create_loaders(
    train_subset,
    validation_subset,
    config,
):
    """
    Create PyTorch data loaders.
    """

    generator = torch.Generator()

    generator.manual_seed(config.seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, validation_loader


def calculate_positive_weights(
    train_subset,
    max_weight=30.0,
):
    """
    Calculate class weights using training labels only.
    """

    dataset = train_subset.dataset

    indices = train_subset.indices

    findings = dataset.data.iloc[
        indices
    ]["Finding Labels"]

    labels = torch.stack(
        [
            dataset.encode_labels(value)
            for value in findings
        ]
    )

    positive = labels.sum(dim=0)

    negative = len(labels) - positive

    invalid = (positive == 0) | (negative == 0)

    if invalid.any():

        missing_classes = [
            name
            for name, flag in zip(
                NIHChestXrayDataset.DISEASES,
                invalid.tolist(),
            )
            if flag
        ]

        raise ValueError(
            "Insufficient label variation in "
            f"training classes: {missing_classes}"
        )

    weights = negative / positive

    weights = torch.clamp(
        weights,
        min=1.0,
        max=max_weight,
    )

    print("\n========== CLASS WEIGHTS ==========")

    for disease, count, weight in zip(
        NIHChestXrayDataset.DISEASES,
        positive.tolist(),
        weights.tolist(),
    ):

        print(
            f"{disease:<22} "
            f"Positive: {int(count):<5} "
            f"Weight: {weight:.3f}"
        )

    return weights


def calculate_metrics(targets, probabilities):
    """
    Calculate macro AUROC and average precision.

    Average precision is used as the PR summary metric.
    """

    targets = np.asarray(targets)

    probabilities = np.asarray(probabilities)

    if targets.shape != probabilities.shape:
        raise ValueError(
            "Target and prediction shapes differ."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid prediction values."
        )

    auc_scores = []

    ap_scores = []

    per_class = {}

    diseases = NIHChestXrayDataset.DISEASES

    for index, disease in enumerate(diseases):

        actual = targets[:, index]

        predicted = probabilities[:, index]

        positive_count = int(actual.sum())

        negative_count = len(actual) - positive_count

        result = {
            "positive_count": positive_count,
            "negative_count": negative_count,
            "auroc": None,
            "average_precision": None,
        }

        if len(np.unique(actual)) == 2:

            auc = roc_auc_score(
                actual,
                predicted,
            )

            ap = average_precision_score(
                actual,
                predicted,
            )

            result["auroc"] = float(auc)

            result["average_precision"] = float(ap)

            auc_scores.append(auc)

            ap_scores.append(ap)

        per_class[disease] = result

    return {
        "macro_auroc": (
            float(np.mean(auc_scores))
            if auc_scores
            else None
        ),
        "macro_auprc": (
            float(np.mean(ap_scores))
            if ap_scores
            else None
        ),
        "evaluated_classes": len(ap_scores),
        "per_class": per_class,
    }


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    max_batches=None,
):
    """
    Execute one training epoch.
    """

    model.train()

    running_loss = 0.0

    samples = 0

    for batch_index, batch in enumerate(loader):

        images = batch["image"].to(device)

        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        if logits.shape != labels.shape:
            raise RuntimeError(
                "Prediction and target shape mismatch."
            )

        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite training loss."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size

        samples += batch_size

        if (
            (batch_index + 1) % 25 == 0
            or batch_index == 0
        ):

            print(
                f"Batch {batch_index + 1}/{len(loader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True,
            )

        if (
            max_batches is not None
            and batch_index + 1 >= max_batches
        ):
            break

    if samples == 0:
        raise RuntimeError(
            "Empty training loader."
        )

    return running_loss / samples


@torch.inference_mode()
def validate(
    model,
    loader,
    criterion,
    device,
    max_batches=None,
):
    """
    Evaluate the model on validation data.
    """

    model.eval()

    running_loss = 0.0

    samples = 0

    all_targets = []

    all_probabilities = []

    for batch_index, batch in enumerate(loader):

        images = batch["image"].to(device)

        labels = batch["labels"].to(device)

        logits = model(images)

        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss."
            )

        probabilities = torch.sigmoid(logits)

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size

        samples += batch_size

        all_targets.append(
            labels.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

        if (
            max_batches is not None
            and batch_index + 1 >= max_batches
        ):
            break

    if samples == 0:
        raise RuntimeError(
            "Empty validation loader."
        )

    targets = np.concatenate(
        all_targets,
        axis=0,
    )

    probabilities = np.concatenate(
        all_probabilities,
        axis=0,
    )

    metrics = calculate_metrics(
        targets,
        probabilities,
    )

    metrics["loss"] = running_loss / samples

    return metrics


def save_checkpoint(
    model,
    optimizer,
    config,
    epoch,
    metrics,
    output_path,
):
    """
    Save model weights and training configuration.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "config": asdict(config),

        "class_names": list(
            NIHChestXrayDataset.DISEASES
        ),

        "metrics": metrics,

        "architecture": "DenseNet121ImageEncoder",

        "dataset": "NIH ChestX-ray14",
    }

    temporary_path = output_path.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(output_path)

    print(
        f"Checkpoint saved: {output_path}"
    )


def save_history(history, output_path):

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
            history,
            file,
            indent=4,
            allow_nan=False,
        )


def run_training(
    config: ImagingTrainingConfig,
):
    """
    Execute complete imaging model training.
    """

    if config.epochs < 1:
        raise ValueError("epochs must be positive.")

    if config.batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if config.patience < 1:
        raise ValueError("patience must be positive.")

    if not 0 < config.validation_fraction < 1:
        raise ValueError(
            "Invalid validation fraction."
        )

    set_seed(config.seed)

    device = get_device()

    print("\n========== TRAINING STARTED ==========")

    print("Device:", device)

    print("Epochs:", config.epochs)

    print("Batch size:", config.batch_size)

    print("Learning rate:", config.learning_rate)

    output_dir = Path(config.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_subset, validation_subset = create_datasets(
        config
    )

    train_loader, validation_loader = create_loaders(
        train_subset,
        validation_subset,
        config,
    )

    weights = calculate_positive_weights(
        train_subset,
        config.max_positive_weight,
    ).to(device)

    model = ImagingClassifier(config).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=weights
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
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
        )

        metrics = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        score = metrics["macro_auprc"]

        if score is None:
            raise RuntimeError(
                "No validation classes contain "
                "both positive and negative examples."
            )

        print(
            f"Training loss: {training_loss:.4f}"
        )

        print(
            f"Validation loss: {metrics['loss']:.4f}"
        )

        print(
            f"Validation AUROC: "
            f"{metrics['macro_auroc']:.4f}"
        )

        print(
            f"Validation macro AP: {score:.4f}"
        )

        print(
            "Evaluated classes:",
            metrics["evaluated_classes"],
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

        save_history(
            history,
            output_dir / "training_history.json",
        )

        scheduler.step(score)

        if score > best_score:

            best_score = score

            best_epoch = epoch

            patience_counter = 0

            save_checkpoint(
                model,
                optimizer,
                config,
                epoch,
                metrics,
                output_dir / "best_imaging_model.pt",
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
        f"Best validation macro AP: {best_score:.4f}"
    )

    print(
        "Best checkpoint:",
        output_dir / "best_imaging_model.pt",
    )

    return history


def main():

    parser = argparse.ArgumentParser(
        description="Train NIH chest X-ray classifier."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/models/imaging",
    )

    args = parser.parse_args()

    config = ImagingTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir,
    )

    run_training(config)


if __name__ == "__main__":
    main()