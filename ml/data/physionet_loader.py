"""
PhysioNet 2019 clinical dataset loader.

Supports:
    - Authentic ICU patient records
    - Training Set A and Training Set B
    - Hourly clinical observations
    - Schema validation
    - Missing-value preservation
    - Clinical feature and target separation
    - Memory-efficient patient loading
"""

import csv

from pathlib import Path
from typing import Iterator, Optional, Union

import numpy as np
import pandas as pd

from torch.utils.data import Dataset


class PhysioNetDataset(Dataset):
    """
    Patient-level dataset for PhysioNet 2019.

    Each item represents one patient record
    containing a variable-length hourly sequence.
    """

    VITAL_SIGNS = (
        "HR",
        "O2Sat",
        "Temp",
        "SBP",
        "MAP",
        "DBP",
        "Resp",
        "EtCO2",
    )

    LAB_FEATURES = (
        "BaseExcess",
        "HCO3",
        "FiO2",
        "pH",
        "PaCO2",
        "SaO2",
        "AST",
        "BUN",
        "Alkalinephos",
        "Calcium",
        "Chloride",
        "Creatinine",
        "Bilirubin_direct",
        "Glucose",
        "Lactate",
        "Magnesium",
        "Phosphate",
        "Potassium",
        "Bilirubin_total",
        "TroponinI",
        "Hct",
        "Hgb",
        "PTT",
        "WBC",
        "Fibrinogen",
        "Platelets",
    )

    DEMOGRAPHIC_FEATURES = (
        "Age",
        "Gender",
        "Unit1",
        "Unit2",
        "HospAdmTime",
        "ICULOS",
    )

    FEATURE_COLUMNS = (
        VITAL_SIGNS
        + LAB_FEATURES
        + DEMOGRAPHIC_FEATURES
    )

    TARGET_COLUMN = "SepsisLabel"

    EXPECTED_COLUMNS = FEATURE_COLUMNS + (
        TARGET_COLUMN,
    )

    SOURCE_FOLDERS = {
        "A": "training_setA",
        "B": "training_setB",
    }

    def __init__(
        self,
        root_dir: Union[str, Path] = (
            "data/raw/physionet2019"
        ),
        source: str = "all",
        max_patients: Optional[int] = None,
    ):
        super().__init__()

        self.root_dir = Path(root_dir)
        self.source = source
        self.max_patients = max_patients

        if source not in {"A", "B", "all"}:
            raise ValueError(
                "source must be 'A', 'B', or 'all'."
            )

        if max_patients is not None:
            if (
                not isinstance(max_patients, int)
                or max_patients <= 0
            ):
                raise ValueError(
                    "max_patients must be a positive integer."
                )

        if not self.root_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset directory missing: {self.root_dir}"
            )

        self.records = self._discover_records()

        if not self.records:
            raise FileNotFoundError(
                "No completed PhysioNet .psv files found."
            )

    def _discover_records(self):
        """
        Discover completed patient files.
        Ignore incomplete .part downloads.
        """

        records = []

        selected_sources = (
            ("A", "B")
            if self.source == "all"
            else (self.source,)
        )

        for source_name in selected_sources:

            folder = (
                self.root_dir
                / self.SOURCE_FOLDERS[source_name]
            )

            if not folder.is_dir():

                if self.source != "all":
                    raise FileNotFoundError(
                        f"Missing source directory: {folder}"
                    )

                continue

            files = sorted(folder.glob("p*.psv"))

            for path in files:

                if not path.is_file():
                    continue

                if not path.stem[1:].isdigit():
                    continue

                records.append(
                    {
                        "patient_id": (
                            f"{source_name}_{path.stem}"
                        ),
                        "source": source_name,
                        "path": path,
                    }
                )

        identifiers = [
            record["patient_id"]
            for record in records
        ]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError(
                "Duplicate patient identifiers detected."
            )

        if self.max_patients is not None:
            records = records[:self.max_patients]

        return records

    @classmethod
    def validate_columns(
        cls,
        dataframe: pd.DataFrame,
    ) -> None:
        """
        Verify expected clinical columns.
        """

        actual_columns = set(dataframe.columns)

        expected_columns = set(cls.EXPECTED_COLUMNS)

        missing = expected_columns - actual_columns

        unexpected = actual_columns - expected_columns

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        if unexpected:
            raise ValueError(
                f"Unexpected columns: {sorted(unexpected)}"
            )

        if dataframe.columns.duplicated().any():
            raise ValueError(
                "Duplicate column names detected."
            )

    @classmethod
    def validate_patient_record(
        cls,
        dataframe: pd.DataFrame,
    ) -> None:
        """
        Validate a single patient record.
        """

        cls.validate_columns(dataframe)

        if dataframe.empty:
            raise ValueError(
                "Patient record contains no observations."
            )

        labels = dataframe[cls.TARGET_COLUMN]

        if labels.isna().any():
            raise ValueError(
                "Missing sepsis target labels."
            )

        if not labels.isin([0, 1]).all():
            raise ValueError(
                "SepsisLabel must contain only 0 or 1."
            )

        clinical_values = dataframe[
            list(cls.FEATURE_COLUMNS)
        ].to_numpy(dtype=np.float64)

        if np.isinf(clinical_values).any():
            raise ValueError(
                "Clinical record contains infinite values."
            )

        icu_hours = dataframe["ICULOS"]

        if icu_hours.isna().any():
            raise ValueError(
                "ICULOS contains missing values."
            )

        if (icu_hours <= 0).any():
            raise ValueError(
                "ICULOS must contain positive values."
            )

        if not icu_hours.is_monotonic_increasing:
            raise ValueError(
                "Clinical observations are not chronological."
            )

        if icu_hours.duplicated().any():
            raise ValueError(
                "Duplicate ICU observation hours detected."
            )

    @classmethod
    def read_patient_file(
        cls,
        file_path: Union[str, Path],
    ) -> pd.DataFrame:
        """
        Read and validate a PhysioNet PSV file.
        """

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Patient file missing: {file_path}"
            )

        if file_path.stat().st_size == 0:
            raise ValueError(
                f"Empty patient file: {file_path.name}"
            )

        try:

            with file_path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:

                reader = csv.reader(
                    file,
                    delimiter="|",
                )

                header = next(reader, None)

                if not header:
                    raise ValueError(
                        "Missing header."
                    )

                if len(header) != len(set(header)):
                    raise ValueError(
                        "Duplicate header columns."
                    )

                if len(header) != len(cls.EXPECTED_COLUMNS):
                    raise ValueError(
                        f"Expected {len(cls.EXPECTED_COLUMNS)} "
                        f"columns, found {len(header)}."
                    )

                rows = []

                for line_number, row in enumerate(
                    reader,
                    start=2,
                ):

                    if not row:
                        continue

                    if len(row) != len(header):
                        raise ValueError(
                            f"Invalid column count "
                            f"at line {line_number}."
                        )

                    rows.append(row)

            dataframe = pd.DataFrame(
                rows,
                columns=header,
            )

            cls.validate_columns(dataframe)

            dataframe = dataframe[
                list(cls.EXPECTED_COLUMNS)
            ].copy()

            # Convert empty measurements to NaN.
            # Numeric conversion also recognizes NaN strings.
            dataframe = dataframe.mask(
                dataframe.eq(""),
                np.nan,
            ).astype(np.float64)

            cls.validate_patient_record(
                dataframe
            )

            return dataframe

        except (ValueError, csv.Error) as error:

            raise ValueError(
                f"Invalid record {file_path.name}: {error}"
            ) from error

    def __len__(self):
        """
        Return the number of available patient records.
        """

        return len(self.records)

    def __getitem__(self, index):
        """
        Return a single patient record.

        Features:
            (number_of_hours, 40)

        Labels:
            (number_of_hours,)

        Observed mask:
            (number_of_hours, 40)
        """

        record = self.records[index]

        dataframe = self.read_patient_file(
            record["path"]
        )

        features = dataframe[
            list(self.FEATURE_COLUMNS)
        ].to_numpy(
            dtype=np.float32,
            copy=True,
        )

        labels = dataframe[
            self.TARGET_COLUMN
        ].to_numpy(
            dtype=np.int64,
            copy=True,
        )

        observed_mask = (
            ~np.isnan(features)
        ).astype(np.float32)

        return {
            "patient_id": record["patient_id"],
            "source": record["source"],
            "features": features,
            "labels": labels,
            "observed_mask": observed_mask,
            "sequence_length": len(dataframe),
        }

    def get_patient_dataframe(
        self,
        index: int,
    ) -> pd.DataFrame:
        """
        Return a validated patient DataFrame.
        """

        return self.read_patient_file(
            self.records[index]["path"]
        )

    def get_patient_ids(self):
        """
        Return unique patient record identifiers.
        """

        return [
            record["patient_id"]
            for record in self.records
        ]

    def get_source_counts(self):
        """
        Return the number of records per source.
        """

        counts = {
            "A": 0,
            "B": 0,
        }

        for record in self.records:
            counts[record["source"]] += 1

        return counts

    def get_feature_names(self):
        """
        Return ordered clinical feature names.
        """

        return list(self.FEATURE_COLUMNS)

    def get_feature_dimension(self):
        """
        Return clinical input dimensionality.
        """

        return len(self.FEATURE_COLUMNS)

    def iter_patients(self) -> Iterator[dict]:
        """
        Read one patient at a time.
        """

        for index in range(len(self)):
            yield self[index]

    def get_dataset_summary(
        self,
        max_records: Optional[int] = None,
    ):
        """
        Calculate descriptive statistics without
        loading the complete dataset into memory.
        """

        if max_records is not None:

            if (
                not isinstance(max_records, int)
                or max_records <= 0
            ):
                raise ValueError(
                    "max_records must be positive."
                )

        limit = (
            min(max_records, len(self))
            if max_records is not None
            else len(self)
        )

        sequence_lengths = []

        positive_patients = 0

        positive_hours = 0

        total_hours = 0

        missing_values = 0

        total_values = 0

        source_counts = {
            "A": 0,
            "B": 0,
        }

        for index in range(limit):

            patient = self[index]

            features = patient["features"]

            labels = patient["labels"]

            sequence_length = patient[
                "sequence_length"
            ]

            sequence_lengths.append(
                sequence_length
            )

            source_counts[
                patient["source"]
            ] += 1

            positive_patients += int(
                np.any(labels == 1)
            )

            positive_hours += int(
                np.sum(labels == 1)
            )

            total_hours += sequence_length

            missing_values += int(
                np.isnan(features).sum()
            )

            total_values += features.size

        return {
            "patients_analyzed": limit,

            "source_counts": source_counts,

            "positive_patients": positive_patients,

            "negative_patients": (
                limit - positive_patients
            ),

            "positive_label_hours": positive_hours,

            "total_observation_hours": total_hours,

            "minimum_sequence_length": int(
                np.min(sequence_lengths)
            ),

            "maximum_sequence_length": int(
                np.max(sequence_lengths)
            ),

            "average_sequence_length": float(
                np.mean(sequence_lengths)
            ),

            "missing_percentage": float(
                (missing_values / total_values) * 100
            ),

            "feature_dimension": (
                self.get_feature_dimension()
            ),
        }