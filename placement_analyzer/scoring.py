"""Multi-dimensional assessment: normalisation, readiness score and categories."""
import pandas as pd

from .config import WEIGHTS, CODING_MAP, SOFT_MAP, DOMAIN_MAP, CAPS


def normalise(student) -> dict:
    """Convert a student record (dict or Series) to 0-1 values per dimension."""
    s = student
    dims = {
        "cgpa": s["cgpa"] / 10,
        "attendance": s["attendance"] / 100,
        "communication_score": s["communication_score"] / 100,
        "aptitude_score": s["aptitude_score"] / 100,
        "coding_skills": CODING_MAP[s["coding_skills"]],
        "soft_skills": SOFT_MAP[s["soft_skills"]],
        "domain_knowledge": DOMAIN_MAP[s["domain_knowledge"]],
    }
    for col, cap in CAPS.items():
        dims[col] = s[col] / cap
    return {k: float(min(max(v, 0.0), 1.0)) for k, v in dims.items()}


def readiness_score(student) -> float:
    """Weighted readiness score on a 0-10 scale."""
    dims = normalise(student)
    score = sum(dims[k] * w for k, w in WEIGHTS.items()) * 10
    return round(float(min(max(score, 0), 10)), 2)


def categorize(score: float) -> str:
    if score < 4:
        return "Low"
    if score < 6:
        return "Average"
    if score < 8:
        return "Good"
    return "Excellent"


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add readiness_score and readiness_category columns."""
    df = df.copy()
    df["readiness_score"] = df.apply(readiness_score, axis=1)
    df["readiness_category"] = df["readiness_score"].apply(categorize)
    return df


def normalised_frame(df: pd.DataFrame) -> pd.DataFrame:
    """0-1 normalised dimension table for every student."""
    return pd.DataFrame([normalise(r) for _, r in df.iterrows()], index=df.index)
