"""Simple clinical-style baselines to benchmark the ML model against.

Why not the real Framingham Stroke Risk Profile or CHA2DS2-VASc?
  * Framingham needs systolic blood pressure, antihypertensive treatment, diabetes,
    atrial fibrillation and left-ventricular hypertrophy — none are in this dataset.
  * CHA2DS2-VASc is validated only for patients WITH atrial fibrillation and needs
    heart failure, diabetes, prior stroke/TIA and vascular disease as separate items.
So neither can be computed faithfully. Instead we use:
  1. Age alone — the single strongest risk factor; any model must beat it to add value.
  2. An *adapted* CHA2DS2-VASc-style points score built only from available proxies.
     It is NOT a validated clinical score and must not be presented as one; it is a
     transparent, rule-based heuristic of the kind clinicians use.
"""
import numpy as np
import pandas as pd

from .config import GLUCOSE_HIGH_THRESHOLD

POINTS_SCORE_NAME = "Adapted CHA\u2082DS\u2082-VASc-style points (0-6)"

POINTS_SCORE_RULES = [
    ("Age 65-74", 1),
    ("Age >= 75", 2),
    ("Female sex", 1),
    ("Hypertension", 1),
    ("Heart disease (proxy for heart failure / vascular disease)", 1),
    (f"Average glucose >= {GLUCOSE_HIGH_THRESHOLD:.0f} mg/dL (proxy for diabetes)", 1),
]


def adapted_chads_vasc_score(X: pd.DataFrame) -> pd.Series:
    """Integer points 0-6 from the available proxies (see module docstring).
    Missing values score 0 for that item. The original score's prior-stroke item
    is omitted because stroke is the outcome being predicted."""
    age = pd.to_numeric(X["age"], errors="coerce")
    pts = np.where(age >= 75, 2, np.where(age >= 65, 1, 0))
    pts = pts + (X["gender"] == "Female").astype(int).to_numpy()
    pts = pts + pd.to_numeric(X["hypertension"], errors="coerce").fillna(0).astype(int).to_numpy()
    pts = pts + pd.to_numeric(X["heart_disease"], errors="coerce").fillna(0).astype(int).to_numpy()
    glucose = pd.to_numeric(X["avg_glucose_level"], errors="coerce")
    pts = pts + (glucose >= GLUCOSE_HIGH_THRESHOLD).astype(int).to_numpy()
    return pd.Series(pts.astype(int), index=X.index, name="points_score")


def points_score_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Observed stroke rate per points value (computed on training data only)."""
    pts = adapted_chads_vasc_score(X)
    t = (pd.DataFrame({"points": pts.values, "stroke": np.asarray(y)})
         .groupby("points")["stroke"].agg(patients="count", strokes="sum", stroke_rate="mean"))
    return t
