"""Freeze validation-selected research thresholds before Set B evaluation."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import pandas as pd

from ml.data.clinical_splits import (
    load_splits,
    calculate_fingerprint,
)


MODEL_ROOT = Path(
    "artifacts/models/clinical_lstm/full"
)

CANDIDATE_ROOT = Path(
    "artifacts/metrics/clinical_thresholds/"
    "20261218_233941_279206"
)

OUTPUT_ROOT = Path(
    "artifacts/models/clinical_lstm/decision"
)

OUTPUT_PATH = OUTPUT_ROOT / "thresholds.json"

PRIMARY_RULE = "max_balanced_accuracy"
SECONDARY_RULE = "sensitivity_80"

EXPECTED_FINGERPRINT = (
    "7b5a0fd2b4d491748eec918c16d99876"
    "e1fd1aa77d139864be17be155c5cb86e"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def validate_rule(name, threshold, table):

    require(name in table.index, f"Missing rule {name}")

    require(
        math.isfinite(threshold) and 0 < threshold < 1,
        f"Invalid threshold for {name}",
    )

    row = table.loc[name]

    require(
        math.isclose(
            threshold,
            float(row["threshold"]),
            rel_tol=1e-12,
            abs_tol=1e-15,
        ),
        f"Threshold mismatch for {name}",
    )

    counts = {}

    for key in ["tp", "tn", "fp", "fn"]:
        value = float(row[key])

        require(
            value.is_integer() and value >= 0,
            f"Invalid count for {key}",
        )

        counts[key] = int(value)

    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]

    require(tp + fn == 2563, "Positive count mismatch")
    require(tn + fp == 115936, "Negative count mismatch")

    require(
        tp + tn + fp + fn == 118499,
        "Total hour mismatch",
    )

    require(
        tp + fp == int(row["flagged_hours"]),
        "Flagged hour mismatch",
    )

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn)

    metrics = {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2,
    }

    for key, value in metrics.items():

        require(
            math.isclose(
                value,
                float(row[key]),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ),
            f"Metric mismatch for {name} / {key}",
        )

    print(f"\nRule: {name}")
    print(f"Threshold: {threshold:.15f}")

    for key, value in metrics.items():
        print(f"{key:<22} {value:.6f}")

    return {
        "rule": name,
        "threshold": threshold,
        "validation_metrics": metrics,
        "confusion_matrix": counts,
    }


def freeze_thresholds():

    print("\n========== INPUT VERIFICATION ==========")

    candidates_path = CANDIDATE_ROOT / "candidates.json"
    table_path = CANDIDATE_ROOT / "thresholds.csv"
    model_path = MODEL_ROOT / "best_clinical_model.pt"

    for path in [
        candidates_path,
        table_path,
        model_path,
    ]:

        require(
            path.is_file() and path.stat().st_size > 0,
            f"Missing input file {path}",
        )

        print("Verified:", path)

    candidates = read_json(candidates_path)

    table = pd.read_csv(
        table_path,
        index_col="rule",
        float_precision="round_trip",
    )

    require(table.index.is_unique, "Duplicate rules")

    require(
        candidates["split"] == "Set A validation",
        "Invalid threshold source",
    )

    require(
        candidates["unit"] == "hour",
        "Unexpected prediction unit",
    )

    require(
        candidates["comparator"] == ">=",
        "Unexpected comparison operator",
    )

    require(
        candidates["clinically_validated"] is False,
        "Invalid clinical validation status",
    )

    print("\n========== MANIFEST VERIFICATION ==========")

    manifest = load_splits()

    fingerprint = calculate_fingerprint(manifest)

    require(
        fingerprint == EXPECTED_FINGERPRINT,
        "Unexpected patient manifest",
    )

    require(
        candidates["fingerprint"] == fingerprint,
        "Candidate fingerprint mismatch",
    )

    require(
        set(manifest["source"]) == {"A"},
        "Unexpected dataset source",
    )

    require(
        manifest["patient_id"].is_unique,
        "Duplicate patient identifiers",
    )

    print("Manifest fingerprint passed")
    print("Set A isolation passed")

    print("\n========== MODEL VERIFICATION ==========")

    model_hash = sha256(model_path)

    require(
        model_hash == candidates["model_sha256"],
        "Model fingerprint mismatch",
    )

    calibration_root = Path(
        candidates["calibration_folder"]
    )

    calibrator_path = calibration_root / "calibrator.json"
    report_path = calibration_root / "report.json"

    calibrator_hash = sha256(calibrator_path)

    require(
        calibrator_hash
        == candidates["calibrator_sha256"],
        "Calibrator fingerprint mismatch",
    )

    report = read_json(report_path)

    require(
        report["model_sha256"] == model_hash,
        "Calibration model mismatch",
    )

    require(
        report["fingerprint"] == fingerprint,
        "Calibration manifest mismatch",
    )

    require(
        report["method"] == "logistic",
        "Unexpected calibration method",
    )

    require(
        report["epoch"] == 5,
        "Unexpected model epoch",
    )

    print("Model SHA256 passed")
    print("Calibrator SHA256 passed")
    print("Calibration provenance passed")

    print("\n========== THRESHOLD VERIFICATION ==========")

    thresholds = candidates["calibrated_candidates"]

    required_rules = {
        "max_F1",
        "max_balanced_accuracy",
        "sensitivity_70",
        "sensitivity_80",
        "sensitivity_90",
    }

    require(
        required_rules.issubset(thresholds),
        "Missing threshold strategies",
    )

    verified = {}

    for name in sorted(required_rules):

        verified[name] = validate_rule(
            name,
            float(thresholds[name]),
            table,
        )

    primary = verified[PRIMARY_RULE]
    secondary = verified[SECONDARY_RULE]

    require(
        primary["confusion_matrix"] == {
            "tp": 1873,
            "tn": 83879,
            "fp": 32057,
            "fn": 690,
        },
        "Unexpected primary validation results",
    )

    require(
        secondary["confusion_matrix"] == {
            "tp": 2051,
            "tn": 73236,
            "fp": 42700,
            "fn": 512,
        },
        "Unexpected secondary validation results",
    )

    require(
        primary["threshold"] > secondary["threshold"],
        "Unexpected threshold ordering",
    )

    require(
        secondary["validation_metrics"]["sensitivity"]
        >= 0.80,
        "Secondary sensitivity target failed",
    )

    print("\n========== DECISION CONFIGURATION ==========")

    result = {
        "version": "1.0",
        "model": "ClinicalSepsisModel",
        "model_epoch": 5,
        "execution_mode": "research",
        "prediction_unit": "hour",
        "comparison_operator": ">=",
        "calibration_method": "logistic",
        "selection_dataset": "PhysioNet 2019 Set A validation",
        "selection_patients": 3050,
        "selection_hours": 118499,
        "manifest_sha256": fingerprint,
        "model_sha256": model_hash,
        "calibrator_sha256": calibrator_hash,
        "candidate_sha256": sha256(candidates_path),
        "model_path": model_path.as_posix(),
        "calibrator_path": calibrator_path.as_posix(),
        "preprocessing_path": (
            MODEL_ROOT / "preprocessing"
        ).as_posix(),
        "primary": primary,
        "secondary": secondary,
        "set_b_used_for_threshold_selection": False,
        "clinically_validated": False,
        "thresholds_frozen": True,
    }

    print("Primary rule:", PRIMARY_RULE)
    print("Primary threshold:", primary["threshold"])

    print("Secondary rule:", SECONDARY_RULE)
    print("Secondary threshold:", secondary["threshold"])

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT_PATH.exists():

        existing = read_json(OUTPUT_PATH)

        require(
            existing == result,
            "Different frozen configuration already exists",
        )

        print("Existing configuration matches")
        print("No replacement required")

    else:

        payload = json.dumps(
            result,
            indent=2,
            allow_nan=False,
        )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=OUTPUT_ROOT,
            delete=False,
        ) as temporary:

            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())

            temporary_path = Path(temporary.name)

        try:

            require(
                read_json(temporary_path) == result,
                "Temporary file verification failed",
            )

            os.link(temporary_path, OUTPUT_PATH)

        finally:

            temporary_path.unlink(missing_ok=True)

        print("Frozen configuration saved")

    print("\n========== RESTORATION TEST ==========")

    restored = read_json(OUTPUT_PATH)

    require(
        restored == result,
        "Threshold restoration mismatch",
    )

    require(
        restored["primary"]["threshold"]
        == thresholds[PRIMARY_RULE],
        "Primary threshold precision lost",
    )

    require(
        restored["secondary"]["threshold"]
        == thresholds[SECONDARY_RULE],
        "Secondary threshold precision lost",
    )

    print("JSON restoration passed")
    print("Threshold precision passed")
    print("Configuration integrity passed")

    print("\n========== OUTPUT ==========")

    print("Saved:", OUTPUT_PATH)
    print("SHA256:", sha256(OUTPUT_PATH))

    print("\n========== FINAL RESULT ==========")

    print("ALL THRESHOLD FREEZING TESTS PASSED")
    print("Primary research threshold frozen")
    print("Secondary research threshold frozen")
    print("Original model unchanged")
    print("Original calibrator unchanged")
    print("Set B excluded")
    print("Independent evaluation pending")

    return restored


if __name__ == "__main__":
    freeze_thresholds()
