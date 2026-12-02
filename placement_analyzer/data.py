"""Synthetic student data generation, loading and validation (no database needed)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RANDOM_STATE, CODING_MAP, SOFT_MAP, DOMAIN_MAP, RANGES, CHOICES
from .scoring import add_scores

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "students.csv"


def generate_students(n_students: int = 300, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a synthetic dataset. 'placed' is probabilistic (not a hard cut-off)
    so the ML model has a realistic, non-trivial problem to learn."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "student_id": [f"S{i + 1:03d}" for i in range(n_students)],
        "age": rng.integers(20, 26, n_students),
        "cgpa": rng.uniform(5.0, 9.5, n_students).round(2),
        "attendance": rng.uniform(60, 100, n_students).round(1),
        "internships": rng.integers(0, 4, n_students),
        "projects": rng.integers(0, 7, n_students),
        "certifications": rng.integers(0, 5, n_students),
        "coding_skills": rng.choice(list(CODING_MAP), n_students),
        "soft_skills": rng.choice(list(SOFT_MAP), n_students),
        "communication_score": rng.integers(40, 96, n_students),
        "aptitude_score": rng.integers(40, 99, n_students),
        "domain_knowledge": rng.choice(list(DOMAIN_MAP), n_students),
    })
    df = add_scores(df)
    # Placement outcome: logistic probability around score 6 plus random noise
    prob = 1 / (1 + np.exp(-1.6 * (df["readiness_score"] - 6.0)))
    df["placed"] = (rng.random(n_students) < prob).astype(int)
    return df


def validate_students(df: pd.DataFrame) -> pd.DataFrame:
    """Basic data-quality checks: drop duplicates, missing values and out-of-range rows."""
    df = df.drop_duplicates(subset="student_id").dropna(subset=list(RANGES) + list(CHOICES))
    for col, (lo, hi) in RANGES.items():
        df = df[df[col].between(lo, hi)]
    for col, allowed in CHOICES.items():
        df = df[df[col].isin(allowed)]
    return df.reset_index(drop=True)


def load_or_create(path=DATA_PATH, n_students: int = 300, force_new: bool = False) -> pd.DataFrame:
    """Load students from CSV; generate and save them first if the file is missing."""
    path = Path(path)
    if path.exists() and not force_new:
        df = pd.read_csv(path)
        if "placed" not in df.columns:
            raise ValueError("CSV must contain a 'placed' column (0/1).")
        df = validate_students(df)
        return add_scores(df)
    df = generate_students(n_students)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
