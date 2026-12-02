"""PlacementReadinessAnalyzer - orchestrates data, scoring, ML, gaps and recommendations."""
import pandas as pd

from .config import (CATEGORY_ORDER, CHOICES, COMPANY_PROFILES, FEATURES, GROUPS, LABELS,
                     RANGES)
from .data import DATA_PATH, load_or_create
from .model import PlacementModel, encode_features
from .recommendations import generate_recommendations
from .scoring import categorize, normalise, normalised_frame, readiness_score


class StudentNotFound(KeyError):
    pass


class PlacementReadinessAnalyzer:
    def __init__(self, data_path=DATA_PATH):
        self.data_path = data_path
        self.data = None
        self.model = PlacementModel()
        self.metrics = {}
        self.norm = None        # 0-1 normalised dimensions of every student
        self.benchmark = None   # mean normalised dimensions of placed students

    # ------------------------------------------------------------------ data
    def load_data(self, n_students: int = 300, force_new: bool = False) -> pd.DataFrame:
        self.data = load_or_create(self.data_path, n_students, force_new)
        self.norm = normalised_frame(self.data)
        self.benchmark = self.norm[self.data["placed"] == 1].mean()
        return self.data

    # ----------------------------------------------------------------- model
    def train_model(self, tune: bool = True) -> dict:
        self.metrics = self.model.train(self.data, tune=tune)
        return self.metrics

    # ------------------------------------------------------------ validation
    @staticmethod
    def parse_profile(raw: dict) -> dict:
        """Validate/convert a raw dict (e.g. web-form values) into a clean profile."""
        profile = {}
        for col, (lo, hi) in RANGES.items():
            try:
                val = float(raw[col])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"'{LABELS.get(col, col)}' must be a number.")
            if not lo <= val <= hi:
                raise ValueError(f"'{LABELS.get(col, col)}' must be between {lo} and {hi}.")
            profile[col] = val if col in ("cgpa", "attendance") else int(val)
        for col, allowed in CHOICES.items():
            if raw.get(col) not in allowed:
                raise ValueError(f"'{LABELS.get(col, col)}' must be one of {allowed}.")
            profile[col] = raw[col]
        return profile

    # -------------------------------------------------------------- analysis
    def skill_gap(self, profile: dict) -> list:
        """Gaps vs. the average successful (placed) student, biggest first."""
        dims = normalise(profile)
        gaps = []
        for dim, value in dims.items():
            gap = self.benchmark[dim] - value
            gaps.append({"dimension": dim, "label": LABELS[dim],
                         "student": value * 100, "benchmark": float(self.benchmark[dim]) * 100,
                         "gap": gap * 100})
        return sorted([g for g in gaps if g["gap"] > 5], key=lambda g: -g["gap"])

    def group_scores(self, profile: dict) -> dict:
        dims = normalise(profile)
        return {g: round(sum(dims[d] for d in cols) / len(cols) * 100, 1)
                for g, cols in GROUPS.items()}

    def company_readiness(self, profile: dict) -> list:
        """Fit score per company type (bonus feature)."""
        dims = normalise(profile)
        out = []
        for name, cfg in COMPANY_PROFILES.items():
            total = sum(cfg["weights"].values())
            score = sum(dims[k] * w for k, w in cfg["weights"].items()) / total * 10
            eligible = profile["cgpa"] >= cfg["min_cgpa"]
            ready = eligible and score >= cfg["threshold"]
            out.append({"company_type": name, "score": round(score, 2),
                        "threshold": cfg["threshold"], "min_cgpa": cfg["min_cgpa"],
                        "cgpa_eligible": eligible, "ready": ready})
        return sorted(out, key=lambda c: -c["score"])

    def compare(self, profile: dict, score: float) -> dict:
        """Comparative analysis against the batch and against placed students."""
        scores = self.data["readiness_score"]
        dims = normalise(profile)
        batch_avg = self.norm.mean()
        rows = [{"label": LABELS[d], "student": dims[d] * 100,
                 "batch_avg": float(batch_avg[d]) * 100,
                 "placed_avg": float(self.benchmark[d]) * 100} for d in dims]
        return {"percentile": round(float((scores < score).mean() * 100), 1),
                "rank": int((scores > score).sum()) + 1, "batch_size": len(scores),
                "batch_avg_score": round(float(scores.mean()), 2),
                "placed_avg_score": round(float(self.data.loc[self.data.placed == 1, "readiness_score"].mean()), 2),
                "dimensions": rows}

    def analyze_profile(self, profile: dict, student_id: str = "CUSTOM") -> dict:
        """Full analysis for any validated profile dict."""
        score = readiness_score(profile)
        prob = self.model.predict_proba(profile)
        gaps = self.skill_gap(profile)
        return {
            "student_id": student_id,
            "profile": profile,
            "readiness_score": score,
            "readiness_category": categorize(score),
            "placement_probability": round(prob * 100, 1),
            "predicted_placement": prob >= 0.5,
            "group_scores": self.group_scores(profile),
            "skill_gaps": gaps,
            "comparison": self.compare(profile, score),
            "company_readiness": self.company_readiness(profile),
            "recommendations": generate_recommendations(profile, gaps),
        }

    def analyze_student(self, student_id: str) -> dict:
        row = self.data[self.data["student_id"] == student_id.strip().upper()]
        if row.empty:
            raise StudentNotFound(f"Student '{student_id}' not found.")
        row = row.iloc[0]
        profile = {c: row[c].item() if hasattr(row[c], "item") else row[c]
                   for c in FEATURES}
        result = self.analyze_profile(profile, row["student_id"])
        result["actual_placed"] = bool(row["placed"])
        return result

    # ----------------------------------------------------------------- batch
    def batch_analysis(self) -> dict:
        df = self.data
        probs = self.model.pipeline.predict_proba(encode_features(df))[:, 1]
        at_risk = df[df["readiness_score"] < 5]
        return {
            "total_students": len(df),
            "avg_readiness": round(float(df["readiness_score"].mean()), 2),
            "median_readiness": round(float(df["readiness_score"].median()), 2),
            "category_distribution": {c: int((df["readiness_category"] == c).sum()) for c in CATEGORY_ORDER},
            "placement_rate": round(float(df["placed"].mean() * 100), 1),
            "avg_placement_probability": round(float(probs.mean() * 100), 1),
            "top_performers": df.nlargest(5, "readiness_score")["student_id"].tolist(),
            "at_risk": at_risk["student_id"].tolist(),
            "weakest_dimensions": [LABELS[d] for d in self.norm.mean().sort_values().index[:3]],
        }

    def leaderboard(self, n: int = 10) -> pd.DataFrame:
        cols = ["student_id", "cgpa", "readiness_score", "readiness_category", "placed"]
        return self.data.nlargest(n, "readiness_score")[cols]
