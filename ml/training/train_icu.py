"""
Clinical LSTM training pipeline for PhysioNet 2019.

Features:
    - Patient-level stratified splitting
    - Training-only preprocessing statistics
    - Dynamic sequence padding
    - Hourly sepsis prediction
    - Weighted binary classification
    - Padding exclusion
    - Gradient clipping
    - Validation evaluation
    - Early stopping
    - Model checkpointing
    - Training history export
    - Independent hospital-source evaluation support
"""

import argparse
import json
import random

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from sklearn.model_selection import train_test_split

from torch import nn
from torch.utils.data import DataLoader, Subset

from ml.data.physionet_loader import (
    PhysioNetDataset,
)

from ml.models.icu.icu_encoder import (
    build_icu_encoder,
)

from ml.preprocessing.pipeline import (
    build_unified_pipeline,
)


@dataclass
class ClinicalTrainingConfig:

    data_root: str = "data/raw/physionet2019"

    output_dir: str = "artifacts/models/clinical"

    hidden_dim: int = 128

    embedding_dim: int = 256

    num_layers: int = 2

    dropout: float = 0.3

    batch_size: int = 16

    epochs: int = 15

    learning_rate: float = 0.001

    weight_decay: float = 0.0001

    validation_fraction: float = 0.2

    patience: int = 4

    seed: int = 42

    num_workers: int = 0

    cpu_threads: int = 4

    max_positive_weight: float = 50.0

    threshold: float = 0.5

    rolling_window: int = 6

    forward_fill_limit: int = 6

    include_mask: bool = True

    use_feature_engineering: bool = True

    max_patients: Optional[int] = None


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
    Select available computation device.
    """

    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )


def validate_config(config):
    """
    Validate important training parameters.
    """

    if config.batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if config.epochs <= 0:
        raise ValueError("Epochs must be positive.")

    if config.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if config.patience <= 0:
        raise ValueError("Patience must be positive.")

    if not 0 < config.validation_fraction < 1:
        raise ValueError("Invalid validation fraction.")

    if not 0 < config.threshold < 1:
        raise ValueError("Invalid decision threshold.")

    if config.max_positive_weight < 1:
        raise ValueError("Invalid maximum positive weight.")

    if config.cpu_threads <= 0:
        raise ValueError("CPU threads must be positive.")

    if config.num_workers < 0:
        raise ValueError("Invalid DataLoader worker count.")

    if (
        config.max_patients is not None
        and config.max_patients < 10
    ):
        raise ValueError(
            "At least 10 patients are required."
        )


class ClinicalSepsisModel(nn.Module):
    """
    Clinical encoder with an hourly classification head.

    Input:
        (batch_size, sequence_length, input_dim)

    Output:
        (batch_size, sequence_length)
    """

    def __init__(
        self,
        input_dim: int,
        config: ClinicalTrainingConfig,
    ):

        super().__init__()

        self.input_dim = input_dim

        self.encoder = build_icu_encoder(
            input_dim=input_dim,

            hidden_dim=config.hidden_dim,

            num_layers=config.num_layers,

            embedding_dim=config.embedding_dim,

            dropout=config.dropout,

            freeze_backbone=False,
        )

        self.classifier = nn.Sequential(

            nn.Dropout(config.dropout),

            nn.Linear(
                config.embedding_dim,
                1,
            ),
        )

        nn.init.xavier_uniform_(
            self.classifier[1].weight
        )

        nn.init.zeros_(
            self.classifier[1].bias
        )

    def forward(
        self,
        features,
        lengths,
    ):

        embeddings = self.encoder.encode_sequence(
            features,
            lengths,
        )

        logits = self.classifier(
            embeddings
        ).squeeze(-1)

        valid_mask = (
            torch.arange(
                features.shape[1],
                device=features.device,
            ).unsqueeze(0)
            < lengths.to(features.device).unsqueeze(1)
        )

        logits = logits.masked_fill(
            ~valid_mask,
            0.0,
        )

        return logits

    @torch.inference_mode()
    def predict_proba(
        self,
        features,
        lengths,
    ):

        previous_mode = self.training

        self.eval()

        try:

            logits = self.forward(
                features,
                lengths,
            )

            probabilities = torch.sigmoid(
                logits
            )

            valid_mask = (
                torch.arange(
                    features.shape[1],
                    device=features.device,
                ).unsqueeze(0)
                < lengths.to(features.device).unsqueeze(1)
            )

            return probabilities.masked_fill(
                ~valid_mask,
                0.0,
            )

        finally:

            self.train(previous_mode)

    @torch.inference_mode()
    def predict_latest_proba(
        self,
        features,
        lengths,
    ):

        probabilities = self.predict_proba(
            features,
            lengths,
        )

        indices = torch.arange(
            features.shape[0],
            device=features.device,
        )

        last_indices = lengths.to(
            device=features.device,
            dtype=torch.long,
        ) - 1

        return probabilities[
            indices,
            last_indices,
        ]


def create_patient_splits(config):
    """
    Create stratified patient-level splits.

    Source B remains untouched for future evaluation.
    """

    dataset = PhysioNetDataset(
        root_dir=config.data_root,

        source="A",

        max_patients=config.max_patients,
    )

    if (
        config.max_patients is None
        and len(dataset) != 20336
    ):

        raise RuntimeError(
            "Training Set A is incomplete or has an "
            "unexpected record count. "
            f"Found {len(dataset)} records. "
            "Use max_patients for development tests."
        )

    print("\n========== PATIENT DISCOVERY ==========")

    print("Available Set A patients:", len(dataset))

    patient_labels = []

    for index in range(len(dataset)):

        record = dataset[index]

        positive = int(
            np.any(record["labels"] == 1)
        )

        patient_labels.append(positive)

        if (index + 1) % 1000 == 0:

            print(
                f"Inspected {index + 1}/{len(dataset)}",
                flush=True,
            )

    patient_labels = np.asarray(
        patient_labels,
        dtype=np.int64,
    )

    class_counts = np.bincount(
        patient_labels,
        minlength=2,
    )

    if class_counts.min() < 2:

        raise ValueError(
            "Insufficient positive or negative "
            "patients for stratified splitting."
        )

    indices = np.arange(len(dataset))

    train_indices, validation_indices = train_test_split(
        indices,

        test_size=config.validation_fraction,

        random_state=config.seed,

        stratify=patient_labels,

        shuffle=True,
    )

    train_indices = train_indices.tolist()

    validation_indices = validation_indices.tolist()

    train_ids = {
        dataset.records[index]["patient_id"]
        for index in train_indices
    }

    validation_ids = {
        dataset.records[index]["patient_id"]
        for index in validation_indices
    }

    if train_ids.intersection(validation_ids):

        raise RuntimeError(
            "Patient leakage detected."
        )

    if len(np.unique(patient_labels[train_indices])) < 2:

        raise ValueError(
            "Training split lacks both target classes."
        )

    if len(
        np.unique(patient_labels[validation_indices])
    ) < 2:

        raise ValueError(
            "Validation split lacks both target classes."
        )

    training = Subset(
        dataset,
        train_indices,
    )

    validation = Subset(
        dataset,
        validation_indices,
    )

    print("\n========== PATIENT SPLIT ==========")

    print("Training patients:", len(training))

    print("Validation patients:", len(validation))

    print(
        "Training positive patients:",
        int(patient_labels[train_indices].sum()),
    )

    print(
        "Validation positive patients:",
        int(patient_labels[validation_indices].sum()),
    )

    print("Overlapping patients: 0")

    return dataset, training, validation


def fit_clinical_pipeline(
    dataset,
    training,
    config,
):
    """
    Fit preprocessing using training patients only.
    """

    pipeline = build_unified_pipeline(
        feature_names=dataset.get_feature_names(),

        rolling_window=config.rolling_window,

        forward_fill_limit=config.forward_fill_limit,

        include_mask=config.include_mask,

        use_feature_engineering=(
            config.use_feature_engineering
        ),
    )

    print("\nFitting clinical preprocessing statistics...")

    pipeline.fit(training)

    print(
        "Clinical input dimension:",
        pipeline.get_clinical_dimension(),
    )

    print(
        "Patients used for fitting:",
        pipeline.clinical_pipeline
        .preprocessor.fitted_patients_,
    )

    return pipeline


def create_loaders(
    training,
    validation,
    pipeline,
    config,
):
    """
    Build memory-efficient clinical DataLoaders.
    """

    generator = torch.Generator()

    generator.manual_seed(config.seed)

    train_loader = DataLoader(
        training,

        batch_size=config.batch_size,

        shuffle=True,

        num_workers=config.num_workers,

        collate_fn=pipeline.prepare_clinical_batch,

        generator=generator,

        pin_memory=torch.cuda.is_available(),
    )

    validation_loader = DataLoader(
        validation,

        batch_size=config.batch_size,

        shuffle=False,

        num_workers=config.num_workers,

        collate_fn=pipeline.prepare_clinical_batch,

        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, validation_loader


def calculate_positive_weight(
    training,
    max_weight=50.0,
):
    """
    Calculate class imbalance from training hours only.
    """

    positive_hours = 0

    negative_hours = 0

    for patient in training:

        labels = patient["labels"]

        positive_hours += int(
            np.sum(labels == 1)
        )

        negative_hours += int(
            np.sum(labels == 0)
        )

    if positive_hours == 0:

        raise ValueError(
            "No positive training hours available."
        )

    if negative_hours == 0:

        raise ValueError(
            "No negative training hours available."
        )

    raw_weight = (
        negative_hours / positive_hours
    )

    weight = float(
        np.clip(
            raw_weight,
            1.0,
            max_weight,
        )
    )

    print("\n========== CLASS IMBALANCE ==========")

    print("Positive hours:", positive_hours)

    print("Negative hours:", negative_hours)

    print("Raw positive weight:", round(raw_weight, 4))

    print("Applied positive weight:", round(weight, 4))

    return torch.tensor(
        [weight],
        dtype=torch.float32,
    )


def calculate_clinical_metrics(
    targets,
    probabilities,
    threshold=0.5,
):
    """
    Calculate descriptive hourly classification metrics.
    """

    targets = np.asarray(targets)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if targets.ndim != 1 or probabilities.ndim != 1:

        raise ValueError(
            "Metrics require one-dimensional arrays."
        )

    if targets.shape != probabilities.shape:

        raise ValueError(
            "Target and probability shapes differ."
        )

    if len(targets) == 0:

        raise ValueError("Empty evaluation inputs.")

    if not np.isin(targets, [0, 1]).all():

        raise ValueError(
            "Invalid target labels."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid prediction probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not 0 < threshold < 1:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1],
    ).ravel()

    has_both_classes = (
        len(np.unique(targets)) == 2
    )

    auroc = None

    average_precision = None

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

    sensitivity = (
        float(tp / (tp + fn))
        if tp + fn > 0
        else None
    )

    specificity = (
        float(tn / (tn + fp))
        if tn + fp > 0
        else None
    )

    return {
        "auroc": auroc,

        "average_precision": average_precision,

        "precision": float(
            precision_score(
                targets,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                targets,
                predictions,
                zero_division=0,
            )
        ),

        "f1_score": float(
            f1_score(
                targets,
                predictions,
                zero_division=0,
            )
        ),

        "sensitivity": sensitivity,

        "specificity": specificity,

        "true_positive": int(tp),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "valid_hours": int(len(targets)),

        "positive_hours": int(targets.sum()),

        "threshold": float(threshold),
    }


def train_one_epoch(
    model,
    loader,
    pipeline,
    criterion,
    optimizer,
    device,
    max_batches=None,
):
    """
    Train the model using valid observation hours.
    """

    model.train()

    total_loss = 0.0

    total_hours = 0

    for batch_index, batch in enumerate(loader):

        features = batch["features"].to(device)

        labels = batch["labels"].to(device)

        mask = batch["valid_mask"].to(device)

        lengths = batch["lengths"]

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            features,
            lengths,
        )

        valid_logits, valid_targets = (
            pipeline.extract_valid_predictions(
                logits,
                labels,
                mask,
            )
        )

        loss = criterion(
            valid_logits,
            valid_targets,
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite clinical training loss."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),

            max_norm=1.0,

            error_if_nonfinite=True,
        )

        optimizer.step()

        hours = valid_targets.numel()

        total_loss += loss.item() * hours

        total_hours += hours

        if (
            batch_index == 0
            or (batch_index + 1) % 50 == 0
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

    if total_hours == 0:

        raise RuntimeError(
            "No valid training observations."
        )

    return total_loss / total_hours


@torch.inference_mode()
def validate(
    model,
    loader,
    pipeline,
    criterion,
    device,
    threshold=0.5,
    max_batches=None,
):
    """
    Evaluate valid hourly predictions.
    """

    model.eval()

    all_targets = []

    all_probabilities = []

    total_loss = 0.0

    total_hours = 0

    for batch_index, batch in enumerate(loader):

        features = batch["features"].to(device)

        labels = batch["labels"].to(device)

        mask = batch["valid_mask"].to(device)

        lengths = batch["lengths"]

        logits = model(
            features,
            lengths,
        )

        valid_logits, valid_targets = (
            pipeline.extract_valid_predictions(
                logits,
                labels,
                mask,
            )
        )

        loss = criterion(
            valid_logits,
            valid_targets,
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite validation loss."
            )

        probabilities = torch.sigmoid(
            valid_logits
        )

        hours = valid_targets.numel()

        total_loss += loss.item() * hours

        total_hours += hours

        all_targets.append(
            valid_targets.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

        if (
            max_batches is not None
            and batch_index + 1 >= max_batches
        ):
            break

    if total_hours == 0:

        raise RuntimeError(
            "No valid validation observations."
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
        threshold,
    )

    metrics["loss"] = (
        total_loss / total_hours
    )

    return metrics


def save_json(data, path):
    """
    Save JSON results without invalid numerical values.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


def save_checkpoint(
    model,
    optimizer,
    config,
    epoch,
    metrics,
    output_path,
):
    """
    Save clinical model and optimizer states.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "epoch": epoch,

        "architecture": "ClinicalSepsisModel",

        "dataset": "PhysioNet2019_SetA",

        "input_dim": model.input_dim,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "config": asdict(config),

        "metrics": metrics,

        "development_run": (
            config.max_patients is not None
        ),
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
        "Checkpoint saved:",
        output_path,
    )


def load_clinical_model(
    checkpoint_path,
    device=None,
):
    """
    Restore a locally trusted clinical checkpoint.
    """

    if device is None:
        device = get_device()

    checkpoint = torch.load(
        checkpoint_path,

        map_location=device,

        weights_only=True,
    )

    if checkpoint["architecture"] != "ClinicalSepsisModel":

        raise ValueError(
            "Unsupported model architecture."
        )

    config = ClinicalTrainingConfig(
        **checkpoint["config"]
    )

    model = ClinicalSepsisModel(
        input_dim=checkpoint["input_dim"],

        config=config,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, config, checkpoint


def run_training(
    config: ClinicalTrainingConfig,
):
    """
    Execute clinical training and validation.

    Limited-patient runs are development experiments.
    """

    validate_config(config)

    set_seed(config.seed)

    torch.set_num_threads(
        config.cpu_threads
    )

    device = get_device()

    output_dir = Path(config.output_dir)

    if config.max_patients is not None:

        output_dir = output_dir / "development"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========== CLINICAL TRAINING ==========")

    print("Device:", device)

    print("Epochs:", config.epochs)

    print("Batch size:", config.batch_size)

    print("Learning rate:", config.learning_rate)

    print(
        "Development run:",
        config.max_patients is not None,
    )

    dataset, training, validation = (
        create_patient_splits(config)
    )

    pipeline = fit_clinical_pipeline(
        dataset,
        training,
        config,
    )

    pipeline.save(
        output_dir / "preprocessing"
    )

    train_loader, validation_loader = (
        create_loaders(
            training,
            validation,
            pipeline,
            config,
        )
    )

    positive_weight = calculate_positive_weight(
        training,

        config.max_positive_weight,
    ).to(device)

    model = ClinicalSepsisModel(
        input_dim=pipeline.get_clinical_dimension(),

        config=config,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),

        lr=config.learning_rate,

        weight_decay=config.weight_decay,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,

            mode="max",

            factor=0.5,

            patience=1,
        )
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

            pipeline,

            criterion,

            optimizer,

            device,
        )

        metrics = validate(
            model,

            validation_loader,

            pipeline,

            criterion,

            device,

            threshold=config.threshold,
        )

        score = metrics["average_precision"]

        if score is None:

            raise RuntimeError(
                "Validation requires both "
                "positive and negative observations."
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

        print(
            f"Validation sensitivity: "
            f"{metrics['sensitivity']:.4f}"
        )

        print(
            f"Validation specificity: "
            f"{metrics['specificity']:.4f}"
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

        save_json(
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

                output_dir / "best_clinical_model.pt",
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

    print("Output directory:", output_dir)

    return history


def main():

    parser = argparse.ArgumentParser(
        description="Train the clinical sepsis LSTM."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/models/clinical",
    )

    config = ClinicalTrainingConfig(
        epochs=args.epochs,

        batch_size=args.batch_size,

        learning_rate=args.learning_rate,

        max_patients=args.max_patients,

        output_dir=args.output_dir,
    )

    run_training(config)


if __name__ == "__main__":
    main()