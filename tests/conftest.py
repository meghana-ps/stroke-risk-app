"""Shared test fixtures. Tests use a small synthetic frame with the exact
Kaggle schema so they run in seconds and never depend on the real CSV."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_fake_stroke_df(n: int = 400, seed: int = 0, pos_rate: float = 0.15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.uniform(1, 85, n).round(0)
    hyper = rng.binomial(1, 0.1 + 0.2 * (age > 60), n)
    heart = rng.binomial(1, 0.05 + 0.1 * (age > 60), n)
    glucose = rng.normal(105, 40, n).clip(56, 270).round(2)
    bmi = rng.normal(29, 7, n).clip(12, 65).round(1)
    bmi[rng.random(n) < 0.04] = np.nan
    logit = -6 + 0.07 * age + 0.8 * hyper + 0.8 * heart + 0.006 * glucose
    p = 1 / (1 + np.exp(-logit))
    p = p * pos_rate / p.mean()
    stroke = rng.binomial(1, np.clip(p, 0, 1))
    stroke[:5] = 1  # guarantee positives for stratification
    return pd.DataFrame({
        "id": np.arange(n) + 1000,
        "gender": rng.choice(["Male", "Female"], n),
        "age": age,
        "hypertension": hyper,
        "heart_disease": heart,
        "ever_married": np.where(age > 25, "Yes", "No"),
        "work_type": rng.choice(["Private", "Self-employed", "Govt_job", "children", "Never_worked"], n,
                                p=[0.57, 0.16, 0.13, 0.13, 0.01]),
        "Residence_type": rng.choice(["Urban", "Rural"], n),
        "avg_glucose_level": glucose,
        "bmi": bmi,
        "smoking_status": rng.choice(["formerly smoked", "never smoked", "smokes", "Unknown"], n),
        "stroke": stroke,
    })


@pytest.fixture
def raw_df():
    return make_fake_stroke_df()


@pytest.fixture
def clean_df(raw_df):
    from stroke.cleaning import clean
    return clean(raw_df)[0]
