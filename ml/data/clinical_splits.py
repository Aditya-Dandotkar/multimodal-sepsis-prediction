"""
Reproducible patient-level clinical dataset splitting.

Dataset:
PhysioNet Challenge 2019 - Training Set A.

Partitions:
    Training: 70%
    Validation: 15%
    Calibration: 15%

Training Set B remains reserved for independent testing.

No synthetic patient records are generated.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


DATA_ROOT = Path(
    "data/raw/physionet2019/training_setA"
)

OUTPUT_ROOT = Path(
    "artifacts/splits/clinical"
)

MANIFEST_PATH = (
    OUTPUT_ROOT / "patient_splits.csv"
)

SUMMARY_PATH = (
    OUTPUT_ROOT / "split_summary.json"
)

SEED = 42

EXPECTED_PATIENTS = 20336

EXPECTED_POSITIVE_PATIENTS = 1790

EXPECTED_HOURS = 790215

EXPECTED_POSITIVE_HOURS = 17136

PARTITIONS = (
    "train",
    "validation",
    "calibration",
)


def discover_patients(
    root: Path = DATA_ROOT,
) -> pd.DataFrame:

    if not root.is_dir():

        raise FileNotFoundError(
            f"Dataset directory missing: {root}"
        )

    files = sorted(
        root.rglob("*.psv")
    )

    if len(files) != EXPECTED_PATIENTS:

        raise ValueError(
            f"Expected {EXPECTED_PATIENTS} files, "
            f"found {len(files)}."
        )

    if len(
        {file.stem for file in files}
    ) != len(files):

        raise ValueError(
            "Duplicate patient identifiers detected."
        )

    records = []

    print("\n========== PATIENT DISCOVERY ==========")

    for index, file in enumerate(files, start=1):

        digest = hashlib.sha256(
            file.read_bytes()
        ).hexdigest()

        with file.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as stream:

            reader = csv.reader(
                stream,
                delimiter="|",
            )

            header = next(reader, None)

            if (
                header is None
                or len(header) != 41
                or header[-1] != "SepsisLabel"
            ):

                raise ValueError(
                    f"Invalid schema: {file.name}"
                )

            labels = []

            for row in reader:

                if len(row) != 41:

                    raise ValueError(
                        f"Invalid row: {file.name}"
                    )

                label = float(row[-1])

                if label not in (0.0, 1.0):

                    raise ValueError(
                        f"Invalid label: {file.name}"
                    )

                labels.append(int(label))

        if not labels:

            raise ValueError(
                f"Empty patient record: {file.name}"
            )

        records.append(
            {
                "patient_id": file.stem,
                "filename": file.relative_to(
                    root
                ).as_posix(),
                "source": "A",
                "positive_patient": int(any(labels)),
                "observation_hours": len(labels),
                "positive_hours": sum(labels),
                "sha256": digest,
            }
        )

        if index % 2000 == 0 or index == len(files):

            print(
                f"Processed: {index}/{len(files)}"
            )

    patients = pd.DataFrame(records)

    return patients.sort_values(
        "patient_id"
    ).reset_index(drop=True)


def validate_dataset(
    patients: pd.DataFrame,
) -> None:

    print("\n========== DATASET VALIDATION ==========")

    required_columns = {
        "patient_id",
        "filename",
        "source",
        "positive_patient",
        "observation_hours",
        "positive_hours",
        "sha256",
    }

    if not required_columns.issubset(
        patients.columns
    ):

        raise ValueError(
            "Required dataset columns are missing."
        )

    if patients[
        list(required_columns)
    ].isna().any().any():

        raise ValueError(
            "Missing patient metadata detected."
        )

    if patients["patient_id"].duplicated().any():

        raise ValueError(
            "Duplicate patient identifiers."
        )

    if patients["filename"].duplicated().any():

        raise ValueError(
            "Duplicate patient filenames."
        )

    if not patients["source"].eq("A").all():

        raise ValueError(
            "Only Set A is allowed."
        )

    if not patients[
        "positive_patient"
    ].isin([0, 1]).all():

        raise ValueError(
            "Invalid patient labels."
        )

    if not (
        patients["observation_hours"] > 0
    ).all():

        raise ValueError(
            "Invalid sequence length."
        )

    if not (
        (patients["positive_hours"] >= 0)
        & (
            patients["positive_hours"]
            <= patients["observation_hours"]
        )
    ).all():

        raise ValueError(
            "Invalid positive hour counts."
        )

    expected_labels = (
        patients["positive_hours"] > 0
    ).astype(int)

    if not np.array_equal(
        expected_labels.to_numpy(),
        patients["positive_patient"].to_numpy(),
    ):

        raise ValueError(
            "Patient and hourly labels disagree."
        )

    checks = {
        "Patient count": (
            len(patients) == EXPECTED_PATIENTS
        ),

        "Positive patient count": (
            int(
                patients["positive_patient"].sum()
            ) == EXPECTED_POSITIVE_PATIENTS
        ),

        "Total observation hours": (
            int(
                patients["observation_hours"].sum()
            ) == EXPECTED_HOURS
        ),

        "Total positive hours": (
            int(
                patients["positive_hours"].sum()
            ) == EXPECTED_POSITIVE_HOURS
        ),

        "Valid SHA256 fingerprints": (
            patients["sha256"]
            .str.fullmatch(r"[a-f0-9]{64}")
            .all()
        ),
    }

    for name, passed in checks.items():

        print(
            name,
            "PASS" if passed else "FAIL",
        )

    if not all(checks.values()):

        raise ValueError(
            "Dataset validation failed."
        )


def create_splits(
    patients: pd.DataFrame,
    seed: int = SEED,
) -> pd.DataFrame:

    training, remaining = train_test_split(
        patients,
        test_size=6101,
        random_state=seed,
        stratify=patients["positive_patient"],
        shuffle=True,
    )

    validation, calibration = train_test_split(
        remaining,
        test_size=3051,
        random_state=seed,
        stratify=remaining["positive_patient"],
        shuffle=True,
    )

    training = training.copy()
    validation = validation.copy()
    calibration = calibration.copy()

    training["split"] = "train"

    validation["split"] = "validation"

    calibration["split"] = "calibration"

    combined = pd.concat(
        [
            training,
            validation,
            calibration,
        ],
        ignore_index=True,
    )

    return combined.sort_values(
        "patient_id"
    ).reset_index(drop=True)


def validate_splits(
    splits: pd.DataFrame,
) -> None:

    print("\n========== SPLIT VALIDATION ==========")

    validate_dataset(splits)

    if "split" not in splits.columns:

        raise ValueError(
            "Split column is missing."
        )

    if not splits["split"].isin(
        PARTITIONS
    ).all():

        raise ValueError(
            "Unexpected dataset partition."
        )

    expected_sizes = {
        "train": 14235,
        "validation": 3050,
        "calibration": 3051,
    }

    identifiers = {}

    overall_rate = float(
        splits["positive_patient"].mean()
    )

    for partition in PARTITIONS:

        subset = splits.loc[
            splits["split"] == partition
        ]

        if len(subset) != expected_sizes[partition]:

            raise ValueError(
                f"Unexpected size for {partition}."
            )

        identifiers[partition] = set(
            subset["patient_id"]
        )

        if subset["positive_patient"].nunique() != 2:

            raise ValueError(
                f"Both classes required in {partition}."
            )

        partition_rate = float(
            subset["positive_patient"].mean()
        )

        if abs(
            partition_rate - overall_rate
        ) > 0.005:

            raise ValueError(
                f"Class distribution mismatch "
                f"in {partition}."
            )

    train_ids = identifiers["train"]

    validation_ids = identifiers["validation"]

    calibration_ids = identifiers["calibration"]

    overlaps = {
        "Train / validation": (
            train_ids & validation_ids
        ),

        "Train / calibration": (
            train_ids & calibration_ids
        ),

        "Validation / calibration": (
            validation_ids & calibration_ids
        ),
    }

    for name, overlap in overlaps.items():

        print(
            f"{name} overlap: {len(overlap)}"
        )

        if overlap:

            raise ValueError(
                "Patient leakage detected."
            )

    combined_ids = (
        train_ids
        | validation_ids
        | calibration_ids
    )

    if len(combined_ids) != EXPECTED_PATIENTS:

        raise ValueError(
            "Patient coverage mismatch."
        )

    # Detect identical full records placed
    # into different partitions.

    hash_partitions = splits.groupby(
        "sha256"
    )["split"].nunique()

    cross_partition_duplicates = int(
        (hash_partitions > 1).sum()
    )

    print(
        "Cross-partition identical records:",
        cross_partition_duplicates,
    )

    if cross_partition_duplicates:

        raise ValueError(
            "Identical clinical records detected "
            "across partitions. Review required."
        )

    print("Patient isolation passed")
    print("Class stratification passed")
    print("Full patient coverage passed")
    print("Independent Set B protection passed")


def summarize_splits(
    splits: pd.DataFrame,
) -> dict:

    summary = {
        "dataset": "PhysioNet Challenge 2019",
        "source": "training_setA",
        "seed": SEED,
        "total_patients": len(splits),
        "independent_test_source": "training_setB",
        "partitions": {},
    }

    print("\n========== DATASET PARTITIONS ==========")

    for partition in PARTITIONS:

        subset = splits.loc[
            splits["split"] == partition
        ]

        patients = len(subset)

        positive = int(
            subset["positive_patient"].sum()
        )

        negative = patients - positive

        hours = int(
            subset["observation_hours"].sum()
        )

        positive_hours = int(
            subset["positive_hours"].sum()
        )

        negative_hours = hours - positive_hours

        result = {
            "patients": patients,
            "positive_patients": positive,
            "negative_patients": negative,
            "positive_patient_percentage": (
                positive / patients * 100
            ),
            "observation_hours": hours,
            "positive_hours": positive_hours,
            "negative_hours": negative_hours,
            "positive_hour_percentage": (
                positive_hours / hours * 100
            ),
        }

        if partition == "train":

            result["raw_positive_weight"] = (
                negative_hours / positive_hours
            )

        summary["partitions"][partition] = result

        print(f"\n--- {partition.upper()} ---")

        print("Patients:", patients)
        print("Positive patients:", positive)
        print("Negative patients:", negative)

        print(
            "Positive patient percentage:",
            f"{positive / patients * 100:.4f}%",
        )

        print("Observation hours:", hours)
        print("Positive hours:", positive_hours)
        print("Negative hours:", negative_hours)

        print(
            "Positive hour percentage:",
            f"{positive_hours / hours * 100:.4f}%",
        )

        if partition == "train":

            print(
                "Training positive weight:",
                f"{negative_hours / positive_hours:.6f}",
            )

    return summary


def calculate_fingerprint(
    splits: pd.DataFrame,
) -> str:

    ordered = splits.sort_values(
        "patient_id"
    )

    text = ordered.to_csv(
        index=False,
        lineterminator="\n",
    )

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def save_splits(
    splits: pd.DataFrame,
    summary: dict,
) -> None:

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    fingerprint = calculate_fingerprint(
        splits
    )

    summary["manifest_sha256"] = fingerprint

    if MANIFEST_PATH.exists():

        existing = pd.read_csv(
            MANIFEST_PATH,
            dtype={
                "patient_id": str,
                "sha256": str,
            },
        )

        existing_fingerprint = (
            calculate_fingerprint(existing)
        )

        if existing_fingerprint != fingerprint:

            raise RuntimeError(
                "Existing patient assignments differ. "
                "Automatic overwrite blocked."
            )

        print("\nExisting split assignments preserved.")

    else:

        splits.to_csv(
            MANIFEST_PATH,
            index=False,
            lineterminator="\n",
        )

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as stream:

        json.dump(
            summary,
            stream,
            indent=4,
            allow_nan=False,
        )

    print("\n========== SAVED OUTPUTS ==========")

    print("Manifest:", MANIFEST_PATH)
    print("Summary:", SUMMARY_PATH)
    print("Fingerprint:", fingerprint)


def load_splits() -> pd.DataFrame:

    if not MANIFEST_PATH.is_file():

        raise FileNotFoundError(
            "Patient split manifest is missing."
        )

    if not SUMMARY_PATH.is_file():

        raise FileNotFoundError(
            "Split summary is missing."
        )

    splits = pd.read_csv(
        MANIFEST_PATH,
        dtype={
            "patient_id": str,
            "sha256": str,
        },
    )

    with SUMMARY_PATH.open(
        "r",
        encoding="utf-8",
    ) as stream:

        summary = json.load(stream)

    actual = calculate_fingerprint(
        splits
    )

    if actual != summary["manifest_sha256"]:

        raise RuntimeError(
            "Patient split fingerprint mismatch."
        )

    validate_splits(splits)

    return splits


def get_partition(
    partition: str,
) -> pd.DataFrame:

    if partition not in PARTITIONS:

        raise ValueError(
            f"Invalid partition: {partition}"
        )

    splits = load_splits()

    return splits.loc[
        splits["split"] == partition
    ].reset_index(drop=True)


def main():

    start_time = time.time()

    print("\n==========================================")
    print(" CLINICAL PATIENT-LEVEL DATASET SPLITTING")
    print("==========================================")

    patients = discover_patients()

    validate_dataset(patients)

    splits = create_splits(
        patients,
        seed=SEED,
    )

    validate_splits(splits)

    print("\n========== REPRODUCIBILITY TEST ==========")

    repeated = create_splits(
        patients,
        seed=SEED,
    )

    pd.testing.assert_frame_equal(
        splits,
        repeated,
    )

    print("Reproducible splitting passed")

    summary = summarize_splits(
        splits
    )

    save_splits(
        splits,
        summary,
    )

    print("\n========== RESTORATION TEST ==========")

    restored = load_splits()

    pd.testing.assert_frame_equal(
        splits,
        restored,
    )

    print("Manifest restoration passed")

    print("\n========== FINAL RESULT ==========")

    print("ALL CLINICAL SPLIT CHECKS PASSED")
    print("Training partition prepared")
    print("Validation partition prepared")
    print("Calibration partition prepared")
    print("Set B remains untouched")

    print(
        "Execution time:",
        round(time.time() - start_time, 2),
        "seconds",
    )


if __name__ == "__main__":

    main()