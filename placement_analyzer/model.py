"""Machine-learning layer: Random Forest placement prediction + evaluation."""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, RANDOM_STATE, CODING_MAP, SOFT_MAP, DOMAIN_MAP


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-encode categorical skills (Beginner < Intermediate < Advanced ...)."""
    X = df[FEATURES].copy()
    X["coding_skills"] = X["coding_skills"].map(CODING_MAP)
    X["soft_skills"] = X["soft_skills"].map(SOFT_MAP)
    X["domain_knowledge"] = X["domain_knowledge"].map(DOMAIN_MAP)
    return X.astype(float)


class PlacementModel:
    def __init__(self):
        self.pipeline = None
        self.metrics = {}

    def train(self, df: pd.DataFrame, tune: bool = True) -> dict:
        X, y = encode_features(df), df["placed"]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

        base = Pipeline([("scaler", StandardScaler()),
                         ("clf", RandomForestClassifier(random_state=RANDOM_STATE))])
        if tune:  # small grid search = "fine-tune hyper-parameters"
            grid = {"clf__n_estimators": [100, 200],
                    "clf__max_depth": [4, 6, 8],
                    "clf__min_samples_leaf": [1, 3, 5]}
            search = GridSearchCV(base, grid, cv=3, scoring="accuracy", n_jobs=1)
            search.fit(X_tr, y_tr)
            self.pipeline, best = search.best_estimator_, search.best_params_
        else:
            base.set_params(clf__n_estimators=100, clf__max_depth=6)
            self.pipeline, best = base.fit(X_tr, y_tr), {}

        y_pred = self.pipeline.predict(X_te)
        y_proba = self.pipeline.predict_proba(X_te)[:, 1]
        importance = dict(zip(FEATURES, self.pipeline.named_steps["clf"].feature_importances_))
        self.metrics = {
            "accuracy": accuracy_score(y_te, y_pred),
            "roc_auc": roc_auc_score(y_te, y_proba),
            "confusion_matrix": confusion_matrix(y_te, y_pred),
            "report": classification_report(y_te, y_pred, target_names=["Not Placed", "Placed"]),
            "feature_importance": dict(sorted(importance.items(), key=lambda kv: -kv[1])),
            "best_params": best,
            "cv_accuracy": float(cross_val_score(self.pipeline, X, y, cv=5).mean()),
            "n_train": len(X_tr), "n_test": len(X_te),
        }
        return self.metrics

    def compare_models(self, df: pd.DataFrame) -> dict:
        """5-fold CV accuracy of alternative algorithms (for the project report)."""
        X, y = encode_features(df), df["placed"]
        models = {
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=RANDOM_STATE),
            "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "Logistic Regression": Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))]),
        }
        return {n: round(float(cross_val_score(m, X, y, cv=5).mean()), 4) for n, m in models.items()}

    def predict_proba(self, student: dict) -> float:
        """Probability (0-1) that a single student gets placed."""
        X = encode_features(pd.DataFrame([student]))
        return float(self.pipeline.predict_proba(X)[0, 1])
