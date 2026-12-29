"""Behavioural tests: does the model respond to inputs the way domain knowledge
says it must? These catch problems that accuracy metrics cannot, e.g. a model
that lowers risk when a patient gains a risk factor."""
import numpy as np
import pytest

from stroke.data import split_xy
from stroke.model import build_pipeline, get_candidate_models


@pytest.fixture(scope="module")
def fitted_hgb():
    from conftest import make_fake_stroke_df
    from stroke.cleaning import clean
    X, y = split_xy(clean(make_fake_stroke_df(n=1500, seed=3))[0])
    pipe = build_pipeline(get_candidate_models()["Hist Gradient Boosting"]).fit(X, y)
    return pipe, X


@pytest.mark.parametrize("col", ["hypertension", "heart_disease"])
def test_adding_condition_never_lowers_risk(fitted_hgb, col):
    pipe, X = fitted_hgb
    base = X.sample(200, random_state=0).assign(**{col: 0})
    p0 = pipe.predict_proba(base)[:, 1]
    p1 = pipe.predict_proba(base.assign(**{col: 1}))[:, 1]
    assert (p1 >= p0 - 1e-12).all()


@pytest.mark.parametrize("col,delta", [("age", 10), ("avg_glucose_level", 40)])
def test_higher_value_never_lowers_risk(fitted_hgb, col, delta):
    pipe, X = fitted_hgb
    base = X.sample(200, random_state=1)
    p0 = pipe.predict_proba(base)[:, 1]
    p1 = pipe.predict_proba(base.assign(**{col: base[col] + delta}))[:, 1]
    assert (p1 >= p0 - 1e-12).all()
