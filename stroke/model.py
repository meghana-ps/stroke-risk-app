"""Model pipelines, cross-validated comparison, tuning, threshold selection
and persistence."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer, precision_recall_curve, precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from .config import CV_FOLDS, FEATURE_COLUMNS, MONOTONIC_INCREASING, RANDOM_STATE
from .features import ColumnNeutralizer, FeatureEngineer, build_preprocessor
from .logging_utils import get_logger

logger = get_logger(__name__)

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
    "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
}


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict:
    """Candidate estimators. Class imbalance (~5% positives) is handled with
    class weights rather than oversampling: same effect, no synthetic rows,
    no risk of resampling leaking into validation folds."""
    return {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=5000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=random_state),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced", learning_rate=0.05, max_depth=3, max_iter=200,
            monotonic_cst={f: 1 for f in MONOTONIC_INCREASING},
            random_state=random_state),
    }


PARAM_DISTRIBUTIONS = {
    "Logistic Regression": {"model__C": loguniform(1e-3, 1e2)},
    "Random Forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 4, 6, 8, 12],
        "model__min_samples_leaf": [1, 3, 5, 10, 20],
        "model__max_features": ["sqrt", 0.5],
    },
    "Hist Gradient Boosting": {
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_depth": [2, 3, 4, None],
        "model__max_leaf_nodes": [8, 15, 31],
        "model__min_samples_leaf": [10, 20, 50, 100],
        "model__l2_regularization": loguniform(1e-4, 10),
        "model__max_iter": [100, 200, 400],
    },
}


def build_pipeline(estimator, scale_numeric: bool = True, neutralize: list | tuple = ()) -> Pipeline:
    """Feature engineering -> preprocessing -> estimator, as one object.

    `neutralize`: raw columns whose information is removed (e.g. SOCIO_DEMOGRAPHIC
    for the clinical-only model). Input schema stays the same either way.
    """
    steps = [("neutralize", ColumnNeutralizer(tuple(neutralize)))] if neutralize else []
    steps += [
        ("features", FeatureEngineer()),
        ("preprocess", build_preprocessor(scale_numeric=scale_numeric)),
        ("model", estimator),
    ]
    return Pipeline(steps)


def make_cv(n_splits: int = CV_FOLDS, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def compare_models(X: pd.DataFrame, y: pd.Series, models: dict | None = None,
                   cv=None) -> pd.DataFrame:
    """Stratified k-fold CV of every candidate. Returns mean and std per metric."""
    models = models or get_candidate_models()
    cv = cv or make_cv()
    rows = []
    for name, est in models.items():
        res = cross_validate(build_pipeline(est), X, y, cv=cv, scoring=SCORING, n_jobs=1)
        row = {"model": name}
        for metric in SCORING:
            vals = res[f"test_{metric}"]
            row[f"{metric}_mean"], row[f"{metric}_std"] = vals.mean(), vals.std()
        row["fit_time_s"] = res["fit_time"].mean()
        rows.append(row)
        logger.info("CV %-26s ROC-AUC=%.3f PR-AUC=%.3f Recall=%.3f",
                    name, row["roc_auc_mean"], row["pr_auc_mean"], row["recall_mean"])
    return pd.DataFrame(rows).set_index("model").sort_values("pr_auc_mean", ascending=False)


def tune_model(name: str, X: pd.DataFrame, y: pd.Series, n_iter: int = 30,
               scoring: str = "average_precision", cv=None,
               random_state: int = RANDOM_STATE) -> RandomizedSearchCV:
    """Randomised hyper-parameter search optimising PR-AUC (the right metric
    for a rare positive class)."""
    est = get_candidate_models(random_state)[name]
    search = RandomizedSearchCV(
        build_pipeline(est), PARAM_DISTRIBUTIONS[name], n_iter=n_iter, scoring=scoring,
        cv=cv or make_cv(), random_state=random_state, n_jobs=-1, refit=True)
    search.fit(X, y)
    logger.info("Tuned %s: best CV %s=%.4f params=%s", name, scoring,
                search.best_score_, search.best_params_)
    return search


def out_of_fold_proba(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv=None) -> np.ndarray:
    """Out-of-fold predicted probabilities on the training set. Used for
    threshold selection so the test set is never looked at."""
    return cross_val_predict(pipeline, X, y, cv=cv or make_cv(), method="predict_proba")[:, 1]


def select_threshold(y_true, proba, beta: float = 2.0, min_recall: float | None = None) -> tuple[float, pd.DataFrame]:
    """Choose the decision threshold.

    Default: maximise F-beta with beta=2 (recall weighted 4x precision: a
    missed stroke is costlier than a false alarm). If `min_recall` is given,
    return the highest-precision threshold that still meets that recall.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    with np.errstate(divide="ignore", invalid="ignore"):
        fbeta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
    fbeta = np.nan_to_num(fbeta)
    table = pd.DataFrame({"threshold": thresholds, "precision": precision,
                          "recall": recall, f"f{beta:g}": fbeta})
    if min_recall is not None:
        ok = table[table["recall"] >= min_recall]
        if ok.empty:
            raise ValueError(f"No threshold reaches recall >= {min_recall}")
        best = ok.sort_values(["precision", "threshold"], ascending=False).iloc[0]
    else:
        best = table.loc[table[f"f{beta:g}"].idxmax()]
    logger.info("Selected threshold %.4f (precision=%.3f, recall=%.3f)",
                best["threshold"], best["precision"], best["recall"])
    return float(best["threshold"]), table


class ScoreCalibrator:
    """Maps raw model scores to calibrated probabilities.

    Class weighting makes raw scores rank patients well but overstate absolute risk
    (the model was trained as if strokes were ~50% of cases). The calibrator is fit on
    OUT-OF-FOLD training scores, so it never sees the test set and is not fit on
    scores the model produced for its own training rows.

    method="sigmoid": Platt scaling (logistic regression on logit(score)); stable
                      with few positive cases.
    method="isotonic": non-parametric, monotone step function; needs more positives.
    Both are monotone, so ranking (ROC-AUC, PR-AUC) is unchanged.
    """

    def __init__(self, method: str = "sigmoid"):
        if method not in ("sigmoid", "isotonic"):
            raise ValueError("method must be 'sigmoid' or 'isotonic'")
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, scores, y):
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e4, max_iter=1000).fit(self._logit(scores), y)
        else:
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
                np.asarray(scores, dtype=float), y)
        return self

    def predict(self, scores) -> np.ndarray:
        if self.method == "sigmoid":
            return self.model_.predict_proba(self._logit(scores))[:, 1]
        return self.model_.predict(np.asarray(scores, dtype=float))


def percentile_rank(reference_scores, scores) -> np.ndarray:
    """Percentage of reference patients with a LOWER score (0-100).
    'Higher risk score than X% of patients in the training data.'"""
    ref = np.sort(np.asarray(reference_scores, dtype=float))
    return 100.0 * np.searchsorted(ref, np.asarray(scores, dtype=float), side="left") / len(ref)


def save_model(pipeline: Pipeline, threshold: float, path: str | Path,
               metrics: dict | None = None, model_name: str = "",
               calibrator: ScoreCalibrator | None = None, reference_scores=None) -> Path:
    """Persist pipeline + threshold + metadata (+ optional calibrator and reference
    score distribution for percentiles) as a single bundle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "threshold": float(threshold),
        "model_name": model_name,
        "feature_columns": FEATURE_COLUMNS,
        "sklearn_version": sklearn.__version__,
        "metrics": metrics or {},
        "calibrator": calibrator,
        "reference_scores": None if reference_scores is None else np.sort(np.asarray(reference_scores, dtype=float)),
    }
    joblib.dump(bundle, path)
    logger.info("Saved model bundle to %s", path)
    return path


def load_model(path: str | Path) -> dict:
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        logger.warning("Model trained with scikit-learn %s but running %s",
                       bundle.get("sklearn_version"), sklearn.__version__)
    return bundle


def predict_risk(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Probability and binary flag for new patients (raw-feature DataFrame)."""
    missing = [c for c in bundle["feature_columns"] if c not in X.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    proba = bundle["pipeline"].predict_proba(X[bundle["feature_columns"]])[:, 1]
    out = pd.DataFrame({"stroke_probability": proba,
                        "high_risk": (proba >= bundle["threshold"]).astype(int)}, index=X.index)
    if bundle.get("calibrator") is not None:
        out["calibrated_probability"] = bundle["calibrator"].predict(proba)
    if bundle.get("reference_scores") is not None:
        out["risk_percentile"] = percentile_rank(bundle["reference_scores"], proba)
    return out
