"""
Clinical Exploratory Data Analysis.

Project:
Multimodal Sepsis Prediction Using Deep Learning
and Agentic AI.

Dataset:
PhysioNet Challenge 2019 - Training Set A.

All visualizations are generated from authentic
clinical records.

Outputs contain aggregate statistics only.
"""

from __future__ import annotations

import csv
import json
import time

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter

import numpy as np
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(
    "data/raw/physionet2019/training_setA"
)

OUTPUT = Path(
    "artifacts/eda/clinical"
)

PLOTS = OUTPUT / "plots"

PDFS = OUTPUT / "pdf"

TABLES = OUTPUT / "tables"


FEATURES = [
    "HR", "O2Sat", "Temp", "SBP",
    "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2",
    "pH", "PaCO2", "SaO2", "AST",
    "BUN", "Alkalinephos", "Calcium",
    "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose",
    "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total",
    "TroponinI", "Hct", "Hgb",
    "PTT", "WBC", "Fibrinogen",
    "Platelets", "Age", "Gender",
    "Unit1", "Unit2", "HospAdmTime",
    "ICULOS",
]

VITALS = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "Resp",
]

LABS = FEATURES[8:34]

CORRELATION_FEATURES = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "Age",
    "Glucose",
    "Creatinine",
    "Lactate",
    "WBC",
    "Platelets",
    "Hgb",
]

UNITS = {
    "HR": "beats/min",
    "O2Sat": "%",
    "Temp": "°C",
    "SBP": "mmHg",
    "MAP": "mmHg",
    "Resp": "breaths/min",
}

BLUE = "#315B7D"
RED = "#BD5353"
TEAL = "#24877B"
GRAY = "#627180"
LIGHT_BLUE = "#84B6D6"
DARK = "#203040"

GROUP_NAMES = [
    "Sepsis-negative",
    "Sepsis-positive",
]

COLORS = [BLUE, RED]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8896A3",
        "axes.labelcolor": DARK,
        "text.color": DARK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# ==========================================================
# OUTPUT MANAGEMENT
# ==========================================================

def prepare_directories():

    for directory in [
        OUTPUT,
        PLOTS,
        PDFS,
        TABLES,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def save_figure(
    fig,
    filename: str,
):

    png_path = PLOTS / f"{filename}.png"

    pdf_path = PDFS / f"{filename}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    if (
        not png_path.is_file()
        or png_path.stat().st_size == 0
    ):

        raise RuntimeError(
            f"PNG generation failed: {filename}"
        )

    if (
        not pdf_path.is_file()
        or pdf_path.stat().st_size == 0
    ):

        raise RuntimeError(
            f"PDF generation failed: {filename}"
        )

    print(f"Saved: {filename}")


def add_grid(ax):

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)


# ==========================================================
# DATA LOADING
# ==========================================================

def load_clinical_data():

    files = sorted(
        ROOT.rglob("*.psv")
    )

    if len(files) != 20336:

        raise ValueError(
            f"Expected 20336 records, "
            f"found {len(files)}."
        )

    if len({file.name for file in files}) != len(files):

        raise ValueError(
            "Duplicate patient filenames detected."
        )

    patient_rows = []

    observed = np.zeros(
        len(FEATURES),
        dtype=np.int64,
    )

    total_hours = 0
    positive_hours = 0

    vital_indices = [
        FEATURES.index(name)
        for name in VITALS
    ]

    correlation_indices = [
        FEATURES.index(name)
        for name in CORRELATION_FEATURES
    ]

    temporal_sum = np.zeros(
        (2, 24, len(VITALS)),
        dtype=np.float64,
    )

    temporal_count = np.zeros(
        (2, 24, len(VITALS)),
        dtype=np.int64,
    )

    print("\n========== LOADING CLINICAL DATA ==========")

    for index, file in enumerate(files, start=1):

        with file.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as stream:

            reader = csv.reader(
                stream,
                delimiter="|",
            )

            header = next(reader)

            if header != FEATURES + ["SepsisLabel"]:

                raise ValueError(
                    f"Invalid schema: {file.name}"
                )

            values = np.asarray(
                list(reader),
                dtype=np.float64,
            )

        if (
            values.ndim != 2
            or values.shape[1] != 41
            or len(values) == 0
        ):

            raise ValueError(
                f"Invalid record shape: {file.name}"
            )

        features = values[:, :40]

        labels = values[:, 40]

        if not np.isin(labels, [0, 1]).all():

            raise ValueError(
                f"Invalid labels: {file.name}"
            )

        if np.isinf(features).any():

            raise ValueError(
                f"Infinite feature values: {file.name}"
            )

        group = int(
            np.any(labels == 1)
        )

        hours = len(labels)

        total_hours += hours

        positive_hours += int(
            np.sum(labels == 1)
        )

        observed += np.isfinite(
            features
        ).sum(axis=0)

        patient = {
            "Sepsis": group,
            "Duration": hours,
        }

        # Each patient contributes one median
        # per feature to patient-level comparisons.

        for name, column in zip(
            CORRELATION_FEATURES,
            correlation_indices,
        ):

            column_values = features[:, column]

            available = column_values[
                np.isfinite(column_values)
            ]

            patient[name] = (
                float(np.median(available))
                if len(available)
                else np.nan
            )

        patient_rows.append(patient)

        # First 24 recorded hours.
        # Missing observations are excluded.
        # No imputation is performed for EDA.

        limit = min(hours, 24)

        vital_values = features[
            :limit,
            vital_indices,
        ]

        available = np.isfinite(
            vital_values
        )

        temporal_sum[group, :limit] += np.where(
            available,
            vital_values,
            0.0,
        )

        temporal_count[group, :limit] += (
            available.astype(np.int64)
        )

        if index % 2000 == 0 or index == len(files):

            print(
                f"Processed {index}/{len(files)}"
            )

    patients = pd.DataFrame(
        patient_rows
    )

    temporal_mean = np.divide(
        temporal_sum,
        temporal_count,
        out=np.full_like(
            temporal_sum,
            np.nan,
        ),
        where=temporal_count > 0,
    )

    return {
        "patients": patients,
        "observed": observed,
        "total_hours": total_hours,
        "positive_hours": positive_hours,
        "temporal_mean": temporal_mean,
        "temporal_count": temporal_count,
    }


# ==========================================================
# DATA VERIFICATION
# ==========================================================

def verify_statistics(data):

    print("\n========== STATISTICS VERIFICATION ==========")

    summary_path = OUTPUT / "dataset_summary.json"

    statistics_path = OUTPUT / "feature_statistics.csv"

    if not summary_path.is_file():

        raise FileNotFoundError(
            "Verified dataset summary is missing."
        )

    if not statistics_path.is_file():

        raise FileNotFoundError(
            "Verified feature statistics are missing."
        )

    with summary_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        summary = json.load(file)

    statistics = pd.read_csv(
        statistics_path
    )

    patients = data["patients"]

    checks = {
        "Patient count": (
            len(patients)
            == summary["total_patients"]
        ),

        "Positive patients": (
            int(patients["Sepsis"].sum())
            == summary["positive_patients"]
        ),

        "Observation hours": (
            data["total_hours"]
            == summary["total_hours"]
        ),

        "Positive hours": (
            data["positive_hours"]
            == summary["positive_hours"]
        ),

        "Observed values": (
            int(data["observed"].sum())
            == summary["observed_values"]
        ),

        "Missing values": (
            data["total_hours"] * 40
            - int(data["observed"].sum())
            == summary["missing_values"]
        ),
    }

    for name, passed in checks.items():

        print(
            name,
            "PASS" if passed else "FAIL",
        )

    if not all(checks.values()):

        raise RuntimeError(
            "Dataset statistics mismatch."
        )

    if (
        len(statistics) != 40
        or not statistics["Feature"].is_unique
    ):

        raise ValueError(
            "Unexpected feature statistics structure."
        )

    statistics = statistics.set_index(
        "Feature"
    ).loc[FEATURES]

    np.testing.assert_array_equal(
        statistics["Observed"].to_numpy(),
        data["observed"],
    )

    np.testing.assert_array_equal(
        statistics["Missing"].to_numpy(),
        data["total_hours"] - data["observed"],
    )

    print("Feature-level verification passed")

    return summary, statistics


# ==========================================================
# FIGURE 01 AND 02
# ==========================================================

def plot_distribution(
    negative,
    positive,
    title,
    ylabel,
    filename,
):

    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    counts = [negative, positive]

    total = sum(counts)

    bars = ax.bar(
        GROUP_NAMES,
        counts,
        color=COLORS,
        width=0.55,
    )

    for bar, value in zip(bars, counts):

        percentage = value / total * 100

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.025,
            f"{value:,}\n({percentage:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_ylim(
        0,
        max(counts) * 1.22,
    )

    ax.set_title(title, pad=18)

    ax.set_ylabel(ylabel)

    add_grid(ax)

    fig.tight_layout()

    save_figure(fig, filename)


# ==========================================================
# FIGURE 03 - MISSING VALUES
# ==========================================================

def plot_missingness(statistics):

    report = statistics.sort_values(
        "Missing_Percent"
    )

    values = report[
        "Missing_Percent"
    ].to_numpy()

    colors = [
        RED if value >= 95
        else BLUE if value >= 50
        else TEAL
        for value in values
    ]

    fig, ax = plt.subplots(
        figsize=(11, 14)
    )

    bars = ax.barh(
        report.index,
        values,
        color=colors,
        height=0.7,
    )

    for bar, value in zip(bars, values):

        ax.text(
            value + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center",
            fontsize=8,
        )

    ax.set_xlim(0, 112)

    ax.set_xlabel(
        "Missing observations (%)"
    )

    ax.set_title(
        "Missing Clinical Measurements by Feature",
        pad=16,
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(
        fig,
        "03_feature_missingness",
    )


# ==========================================================
# FIGURE 04 - ICU DURATION
# ==========================================================

def plot_duration(patients):

    duration = patients["Duration"]

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    bins = np.arange(
        0,
        duration.max() + 9,
        8,
    )

    ax.hist(
        duration,
        bins=bins,
        color=BLUE,
        edgecolor="white",
        linewidth=0.7,
    )

    ax.axvline(
        duration.median(),
        color=RED,
        linestyle="--",
        linewidth=2,
        label=(
            f"Median: "
            f"{duration.median():.0f} hours"
        ),
    )

    ax.axvline(
        duration.quantile(0.95),
        color=TEAL,
        linestyle=":",
        linewidth=2,
        label=(
            f"95th percentile: "
            f"{duration.quantile(0.95):.0f} hours"
        ),
    )

    ax.set_title(
        "Distribution of ICU Observation Duration",
        pad=16,
    )

    ax.set_xlabel("Observation hours")

    ax.set_ylabel("Number of patient records")

    ax.legend()

    add_grid(ax)

    fig.tight_layout()

    save_figure(
        fig,
        "04_icu_duration",
    )


# ==========================================================
# FIGURE 05 - CORRELATION HEATMAP
# ==========================================================

def plot_correlation(patients):

    selected = patients[
        CORRELATION_FEATURES
    ]

    correlation = selected.corr(
        method="spearman",
        min_periods=100,
    )

    available = selected.notna().astype(
        np.int64
    )

    pair_counts = available.T.dot(
        available
    )

    correlation.to_csv(
        TABLES / "spearman_correlation.csv"
    )

    pair_counts.to_csv(
        TABLES / "correlation_pair_counts.csv"
    )

    fig, ax = plt.subplots(
        figsize=(13, 11)
    )

    cmap = plt.get_cmap(
        "RdBu_r"
    ).copy()

    cmap.set_bad("#E8EBEF")

    image = ax.imshow(
        correlation.to_numpy(),
        cmap=cmap,
        vmin=-1,
        vmax=1,
        aspect="equal",
    )

    positions = np.arange(
        len(CORRELATION_FEATURES)
    )

    ax.set_xticks(positions)
    ax.set_yticks(positions)

    ax.set_xticklabels(
        CORRELATION_FEATURES,
        rotation=45,
        ha="right",
    )

    ax.set_yticklabels(
        CORRELATION_FEATURES
    )

    for row in range(len(correlation)):

        for column in range(len(correlation)):

            value = correlation.iloc[
                row,
                column,
            ]

            label = (
                f"{value:.2f}"
                if np.isfinite(value)
                else "NA"
            )

            color = (
                "white"
                if np.isfinite(value)
                and abs(value) > 0.55
                else DARK
            )

            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )

    ax.set_title(
        "Spearman Correlation of Patient-Level "
        "Clinical Medians",
        pad=20,
    )

    fig.colorbar(
        image,
        ax=ax,
        shrink=0.8,
        label="Spearman correlation",
    )

    fig.tight_layout()

    save_figure(
        fig,
        "05_clinical_correlation",
    )


# ==========================================================
# FIGURE 06 - AGE DISTRIBUTION
# ==========================================================

def plot_age(patients):

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    age = patients["Age"].dropna()

    bins = np.arange(
        np.floor(age.min() / 5) * 5,
        np.ceil(age.max() / 5) * 5 + 6,
        5,
    )

    for group in [0, 1]:

        values = patients.loc[
            patients["Sepsis"] == group,
            "Age",
        ].dropna()

        weights = np.full(
            len(values),
            100 / len(values),
        )

        ax.hist(
            values,
            bins=bins,
            weights=weights,
            color=COLORS[group],
            alpha=0.58,
            label=GROUP_NAMES[group],
            edgecolor="white",
        )

    ax.set_xlabel("Recorded age (years)")

    ax.set_ylabel("Patients within group (%)")

    ax.set_title(
        "Age Distribution by Sepsis Label Status",
        pad=16,
    )

    ax.legend()

    add_grid(ax)

    fig.tight_layout()

    save_figure(
        fig,
        "06_age_distribution",
    )


# ==========================================================
# FIGURE 07 - VITAL SIGN DISTRIBUTIONS
# ==========================================================

def plot_vitals(patients):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 9),
    )

    for ax, feature in zip(
        axes.flat,
        VITALS,
    ):

        values = [
            patients.loc[
                patients["Sepsis"] == group,
                feature,
            ].dropna().to_numpy()
            for group in [0, 1]
        ]

        boxes = ax.boxplot(
            values,
            patch_artist=True,
            showfliers=False,
            widths=0.5,
            medianprops={
                "color": DARK,
                "linewidth": 2,
            },
        )

        for box, color in zip(
            boxes["boxes"],
            COLORS,
        ):

            box.set_facecolor(color)
            box.set_alpha(0.7)

        ax.set_xticks(
            [1, 2],
            ["Negative", "Positive"],
        )

        ax.set_title(feature)

        ax.set_ylabel(UNITS[feature])

        add_grid(ax)

    fig.suptitle(
        "Patient-Level Median Vital Signs "
        "by Sepsis Label Status",
        fontsize=17,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.01,
        "Outlier markers are hidden for readability. "
        "All available observations contribute to medians.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.94]
    )

    save_figure(
        fig,
        "07_vital_sign_distributions",
    )


# ==========================================================
# FIGURE 08 - LABORATORY AVAILABILITY
# ==========================================================

def plot_laboratory_availability(statistics):

    report = statistics.loc[
        LABS
    ].sort_values(
        "Observed_Percent"
    )

    fig, ax = plt.subplots(
        figsize=(11, 10)
    )

    values = report[
        "Observed_Percent"
    ].to_numpy()

    bars = ax.barh(
        report.index,
        values,
        color=TEAL,
    )

    for bar, value in zip(bars, values):

        ax.text(
            value + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(
        0,
        max(values) * 1.22,
    )

    ax.set_xlabel(
        "Observation hours with a recorded value (%)"
    )

    ax.set_title(
        "Availability of Laboratory Measurements",
        pad=16,
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(
        fig,
        "08_laboratory_availability",
    )


# ==========================================================
# FIGURE 09 - CLASS IMBALANCE
# ==========================================================

def plot_imbalance(summary):

    patient_positive = (
        summary["positive_patients"]
        / summary["total_patients"]
        * 100
    )

    hourly_positive = (
        summary["positive_hours"]
        / summary["total_hours"]
        * 100
    )

    positive = np.array(
        [
            patient_positive,
            hourly_positive,
        ]
    )

    negative = 100 - positive

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    labels = [
        "Patient level",
        "Observation-hour level",
    ]

    positions = np.arange(2)

    ax.barh(
        positions,
        negative,
        color=BLUE,
        label="Negative",
        height=0.5,
    )

    ax.barh(
        positions,
        positive,
        left=negative,
        color=RED,
        label="Positive",
        height=0.5,
    )

    for index in range(2):

        ax.text(
            negative[index] / 2,
            index,
            f"{negative[index]:.2f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )

        ax.text(
            101,
            index,
            f"{positive[index]:.2f}% positive",
            ha="left",
            va="center",
            color=RED,
            fontweight="bold",
        )

    ax.set_yticks(
        positions,
        labels,
    )

    ax.set_xlim(0, 125)

    ax.set_xticks(
        np.arange(0, 101, 20)
    )

    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_title(
        "Class Imbalance at Patient and Hourly Levels",
        pad=18,
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.13),
        ncol=2,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "09_class_imbalance",
    )


# ==========================================================
# FIGURE 10 - TEMPORAL TRENDS
# ==========================================================

def plot_temporal_trends(data):

    means = data["temporal_mean"]

    counts = data["temporal_count"]

    hours = np.arange(1, 25)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9),
    )

    table_rows = []

    for feature_index, (ax, feature) in enumerate(
        zip(axes.flat, VITALS)
    ):

        for group in [0, 1]:

            values = means[
                group,
                :,
                feature_index,
            ]

            ax.plot(
                hours,
                values,
                color=COLORS[group],
                linewidth=2,
                label=GROUP_NAMES[group],
            )

            for hour_index in range(24):

                table_rows.append(
                    {
                        "Feature": feature,
                        "Group": GROUP_NAMES[group],
                        "Hour": hour_index + 1,
                        "Mean": values[hour_index],
                        "Observations": int(
                            counts[
                                group,
                                hour_index,
                                feature_index,
                            ]
                        ),
                    }
                )

        ax.set_title(feature)

        ax.set_xlabel(
            "Recorded observation hour"
        )

        ax.set_ylabel(
            UNITS[feature]
        )

        ax.set_xticks(
            [1, 4, 8, 12, 16, 20, 24]
        )

        ax.set_xlim(1, 24)

        add_grid(ax)

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
    )

    fig.suptitle(
        "Mean Vital Signs During the First "
        "24 Recorded Hours",
        fontsize=17,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.01,
        "Groups reflect eventual label status. "
        "Available observations only. "
        "These curves are descriptive.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.89]
    )

    pd.DataFrame(
        table_rows
    ).to_csv(
        TABLES / "temporal_vital_statistics.csv",
        index=False,
    )

    save_figure(
        fig,
        "10_temporal_vital_trends",
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    start_time = time.time()

    print("\n========================================")
    print(" CLINICAL EXPLORATORY DATA ANALYSIS")
    print("========================================")

    prepare_directories()

    data = load_clinical_data()

    summary, statistics = verify_statistics(
        data
    )

    patients = data["patients"]

    print("\n========== DATASET SUMMARY ==========")

    print(
        "Patients:",
        summary["total_patients"],
    )

    print(
        "Positive patients:",
        summary["positive_patients"],
    )

    print(
        "Negative patients:",
        summary["negative_patients"],
    )

    print(
        "Observation hours:",
        summary["total_hours"],
    )

    print(
        "Missing percentage:",
        round(summary["missing_percentage"], 4),
    )

    print("\n========== GENERATING FIGURES ==========")

    plot_distribution(
        summary["negative_patients"],
        summary["positive_patients"],
        "Patient Distribution by Sepsis Label Status",
        "Number of patient records",
        "01_patient_distribution",
    )

    plot_distribution(
        summary["negative_hours"],
        summary["positive_hours"],
        "Distribution of Hourly Sepsis Labels",
        "Number of observation hours",
        "02_hourly_distribution",
    )

    plot_missingness(statistics)

    plot_duration(patients)

    plot_correlation(patients)

    plot_age(patients)

    plot_vitals(patients)

    plot_laboratory_availability(statistics)

    plot_imbalance(summary)

    plot_temporal_trends(data)

    print("\n========== EXPORTING SUMMARY TABLES ==========")

    patients.groupby("Sepsis")[
        ["Duration"] + CORRELATION_FEATURES
    ].agg(
        [
            "count",
            "mean",
            "median",
            "std",
        ]
    ).to_csv(
        TABLES / "clinical_group_statistics.csv"
    )

    print("Clinical group statistics saved")

    png_files = list(
        PLOTS.glob("*.png")
    )

    pdf_files = list(
        PDFS.glob("*.pdf")
    )

    print("\n========== OUTPUT SUMMARY ==========")

    print("PNG figures:", len(png_files))
    print("PDF figures:", len(pdf_files))

    print(
        "CSV tables:",
        len(list(TABLES.glob("*.csv"))),
    )

    print("Output directory:", OUTPUT.resolve())

    print(
        "Execution time:",
        round(time.time() - start_time, 2),
        "seconds",
    )

    print("\n========== FINAL RESULT ==========")

    print("CLINICAL EDA COMPLETED SUCCESSFULLY")
    print("Original medical records unchanged.")
    print("No synthetic patient records generated.")


if __name__ == "__main__":

    main()