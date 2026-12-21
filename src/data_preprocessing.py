"""Data generation, cleaning, and preprocessing utilities for student segmentation."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "Study_Hours",
    "Attendance_Rate",
    "Assignments_Submitted",
    "Exam_Score",
]


def generate_synthetic_student_data(
    n_students: int = 600,
    random_state: int = 42,
    save_path: Path | str | None = None,
) -> pd.DataFrame:
    """Generate a realistic synthetic student academic performance dataset.

    Models four latent student engagement archetypes with realistic variance,
    plus a small proportion of missing values and duplicate rows so that the
    preprocessing pipeline demonstrates real-world data cleaning.

    Args:
        n_students: Number of unique student records to generate (minimum 500).
        random_state: Seed for reproducible random number generation.
        save_path: Optional CSV path to persist the raw dataset.

    Returns:
        DataFrame containing raw student records.
    """
    if n_students < 500:
        raise ValueError("n_students must be at least 500.")

    rng = np.random.default_rng(random_state)

    # Archetype proportions: High Achievers, Steady Performers, Inconsistent/Crammers, At-Risk
    proportions = [0.24, 0.34, 0.22, 0.20]
    counts = [int(n_students * p) for p in proportions]
    counts[0] += n_students - sum(counts)

    archetype_specs = [
        # (study_mean, study_sd, att_mean, att_sd, assign_mean, assign_sd, exam_mean, exam_sd)
        (26.0, 3.2, 93.0, 3.8, 18.5, 1.3, 89.0, 4.8),   # High Achievers
        (16.5, 2.8, 82.0, 4.8, 15.0, 1.8, 74.0, 5.2),   # Steady Performers
        (18.0, 3.5, 64.0, 5.5, 11.5, 2.1, 68.0, 6.0),   # Selective / Crammers
        (6.5, 2.5, 56.0, 6.5, 7.5, 2.2, 46.0, 7.0),     # At-Risk Students
    ]

    frames = []
    for count, (sm, ss, am, asd, asm, ass, em, es) in zip(counts, archetype_specs):
        study_hours = np.clip(rng.normal(sm, ss, count), 1.5, 38.0).round(1)
        attendance = np.clip(rng.normal(am, asd, count), 40.0, 100.0).round(1)
        assignments = np.clip(np.rint(rng.normal(asm, ass, count)), 0, 20).astype(int)

        # Link exam score slightly to individual study & attendance deviations for realism
        exam_noise = rng.normal(0, es * 0.75, count)
        exam_score = (
            em
            + 0.45 * (study_hours - sm)
            + 0.25 * (attendance - am)
            + 0.60 * (assignments - asm)
            + exam_noise
        )
        exam_score = np.clip(exam_score, 15.0, 100.0).round(1)

        frames.append(
            pd.DataFrame(
                {
                    "Study_Hours": study_hours,
                    "Attendance_Rate": attendance,
                    "Assignments_Submitted": assignments,
                    "Exam_Score": exam_score,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df.insert(0, "Student_ID", [f"STU_{i:04d}" for i in range(1, len(df) + 1)])

    # Inject minor realistic data imperfections (~1.5% missing values + 4 duplicates)
    for col in ["Study_Hours", "Attendance_Rate", "Assignments_Submitted"]:
        missing_idx = rng.choice(df.index, size=max(3, int(0.01 * len(df))), replace=False)
        df.loc[missing_idx, col] = np.nan

    duplicates = df.sample(n=4, random_state=random_state)
    df = pd.concat([df, duplicates], ignore_index=True)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def load_raw_data(raw_path: Path | str) -> pd.DataFrame:
    """Load raw student dataset from CSV, generating it if it does not exist."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        return generate_synthetic_student_data(n_students=600, save_path=raw_path)
    return pd.read_csv(raw_path)


def preprocess_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, dict]:
    """Clean, validate, and standardize student performance features.

    Steps:
        1. Drop exact duplicate Student_ID rows (keeping first occurrence).
        2. Impute missing numeric values with column medians.
        3. Enforce domain bounds and integer type for Assignments_Submitted.
        4. Standardize clustering features using StandardScaler.

    Args:
        df: Raw DataFrame with Student_ID and FEATURE_COLUMNS.

    Returns:
        Tuple of (cleaned_df, scaled_features_df, fitted_scaler, summary_stats).
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)
    missing_before = int(cleaned[FEATURE_COLUMNS].isna().sum().sum())

    cleaned = cleaned.drop_duplicates(subset=["Student_ID"], keep="first").reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    for col in FEATURE_COLUMNS:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    cleaned["Study_Hours"] = cleaned["Study_Hours"].clip(0.0, 45.0).round(1)
    cleaned["Attendance_Rate"] = cleaned["Attendance_Rate"].clip(0.0, 100.0).round(1)
    cleaned["Assignments_Submitted"] = cleaned["Assignments_Submitted"].clip(0, 20).round().astype(int)
    cleaned["Exam_Score"] = cleaned["Exam_Score"].clip(0.0, 100.0).round(1)

    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(cleaned[FEATURE_COLUMNS])
    scaled_df = pd.DataFrame(scaled_array, columns=FEATURE_COLUMNS, index=cleaned.index)

    summary = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_values_imputed": missing_before,
    }

    return cleaned, scaled_df, scaler, summary


def save_processed_data(
    cleaned_df: pd.DataFrame,
    scaled_df: pd.DataFrame,
    processed_dir: Path | str,
) -> Tuple[Path, Path]:
    """Save cleaned and scaled datasets to the processed data directory."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = processed_dir / "student_performance_cleaned.csv"
    scaled_path = processed_dir / "student_performance_scaled.csv"

    cleaned_df.to_csv(cleaned_path, index=False)
    scaled_out = pd.concat([cleaned_df[["Student_ID"]], scaled_df], axis=1)
    scaled_out.to_csv(scaled_path, index=False)

    return cleaned_path, scaled_path
