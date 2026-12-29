import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from stroke.data import split_xy
from stroke.evaluate import bootstrap_ci, metrics_at_threshold
from stroke.model import (build_pipeline, compare_models, load_model, make_cv, predict_risk,
                          save_model, select_threshold)


@pytest.fixture
def xy(clean_df):
    return split_xy(clean_df)


def test_pipeline_fits_and_predicts_probabilities(xy):
    X, y = xy
    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X, y)
    p = pipe.predict_proba(X)[:, 1]
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()


def test_pipeline_handles_missing_numeric_at_inference(xy):
    X, y = xy
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    row = X.head(1).copy()
    row[["bmi", "avg_glucose_level"]] = np.nan
    assert pipe.predict_proba(row).shape == (1, 2)


def test_compare_models_returns_all_candidates(xy):
    X, y = xy
    res = compare_models(X, y, cv=make_cv(n_splits=3))
    assert "Logistic Regression" in res.index
    assert res["roc_auc_mean"].between(0, 1).all()


def test_select_threshold_respects_min_recall():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, 500)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    thr, table = select_threshold(y, p, min_recall=0.9)
    pred = (p >= thr).astype(int)
    assert (pred[y == 1] == 1).mean() >= 0.9


def test_metrics_perfect_classifier():
    y = np.array([0, 0, 1, 1])
    m = metrics_at_threshold(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["roc_auc"] == 1 and m["recall_sensitivity"] == 1 and m["fp"] == 0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    point, lo, hi = bootstrap_ci(y, p, n_boot=200)
    assert lo <= point <= hi


def test_save_load_roundtrip(tmp_path, xy):
    X, y = xy
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    path = save_model(pipe, 0.3, tmp_path / "m.joblib", model_name="LR")
    bundle = load_model(path)
    out = predict_risk(bundle, X.head(5))
    assert list(out.columns) == ["stroke_probability", "high_risk"]
    np.testing.assert_allclose(out["stroke_probability"], pipe.predict_proba(X.head(5))[:, 1])
