import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from stroke.baselines import adapted_chads_vasc_score, points_score_table
from stroke.config import SOCIO_DEMOGRAPHIC
from stroke.data import split_xy
from stroke.evaluate import paired_bootstrap_diff
from stroke.model import (ScoreCalibrator, build_pipeline, load_model, percentile_rank,
                          predict_risk, save_model)


def test_points_score_rules():
    X = pd.DataFrame({
        "age": [80, 70, 40, 30], "gender": ["Female", "Male", "Female", "Male"],
        "hypertension": [1, 0, 0, 0], "heart_disease": [1, 1, 0, 0],
        "avg_glucose_level": [250, 100, 90, np.nan]})
    assert adapted_chads_vasc_score(X).tolist() == [6, 2, 1, 0]


def test_points_table_counts_all_patients(clean_df):
    X, y = split_xy(clean_df)
    t = points_score_table(X, y)
    assert t["patients"].sum() == len(X)
    assert t["stroke_rate"].between(0, 1).all()


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrator_is_monotone_and_bounded(method):
    rng = np.random.default_rng(0)
    scores = rng.random(500)
    y = rng.binomial(1, scores * 0.2)
    cal = ScoreCalibrator(method).fit(scores, y)
    grid = np.linspace(0, 1, 50)
    out = cal.predict(grid)
    assert ((out >= 0) & (out <= 1)).all()
    assert (np.diff(out) >= -1e-12).all()


def test_sigmoid_calibration_lowers_inflated_scores():
    rng = np.random.default_rng(1)
    true_p = rng.random(2000) * 0.1                 # real risk 0-10%
    y = rng.binomial(1, true_p)
    inflated = np.clip(true_p * 6, 0, 1)            # scores overstate risk ~6x
    cal = ScoreCalibrator("sigmoid").fit(inflated, y)
    assert cal.predict(inflated).mean() == pytest.approx(y.mean(), abs=0.01)


def test_calibrator_rejects_unknown_method():
    with pytest.raises(ValueError):
        ScoreCalibrator("magic")


def test_percentile_rank_bounds():
    ref = np.arange(100) / 100
    assert percentile_rank(ref, [-1, 0.5, 2]).tolist() == [0.0, 50.0, 100.0]


def test_clinical_model_ignores_socio_demographics(clean_df):
    X, y = split_xy(clean_df)
    pipe = build_pipeline(LogisticRegression(max_iter=2000), neutralize=SOCIO_DEMOGRAPHIC).fit(X, y)
    row = X.head(3).copy()
    changed = row.assign(ever_married="No", work_type="Never_worked", Residence_type="Rural")
    np.testing.assert_allclose(pipe.predict_proba(row), pipe.predict_proba(changed))


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(2)
    y = rng.binomial(1, 0.2, 400)
    good = y * 0.5 + rng.random(400) * 0.5
    bad = rng.random(400)
    diff, lo, hi = paired_bootstrap_diff(y, good, bad, n_boot=300)
    assert diff > 0 and lo > 0


def test_bundle_with_calibrator_adds_columns(tmp_path, clean_df):
    X, y = split_xy(clean_df)
    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X, y)
    raw = pipe.predict_proba(X)[:, 1]
    cal = ScoreCalibrator().fit(raw, y)
    path = save_model(pipe, 0.5, tmp_path / "m.joblib", calibrator=cal, reference_scores=raw)
    out = predict_risk(load_model(path), X.head(5))
    assert {"calibrated_probability", "risk_percentile"} <= set(out.columns)
    assert out["risk_percentile"].between(0, 100).all()
