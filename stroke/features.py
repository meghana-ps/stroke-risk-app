"""Feature engineering and preprocessing, implemented as sklearn transformers
so they run inside the model Pipeline (identical at training and inference
time, and fit only on training data)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (AGE_BINS, AGE_LABELS, BMI_BINS, BMI_LABELS, CATEGORICAL_RAW,
                     GLUCOSE_HIGH_THRESHOLD)

ENGINEERED_NUMERIC = ["age", "avg_glucose_level", "bmi", "comorbidity_count"]
ENGINEERED_BINARY = ["hypertension", "heart_disease", "bmi_missing", "glucose_high"]
ENGINEERED_CATEGORICAL = CATEGORICAL_RAW + ["age_group", "bmi_category"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain-driven features.

    * bmi_missing     – missingness indicator (BMI is not missing at random here)
    * glucose_high    – avg glucose >= 200 mg/dL (diabetic range)
    * comorbidity_count – hypertension + heart_disease + glucose_high
    * age_group       – clinical age bands (helps linear models with non-linear age risk)
    * bmi_category    – WHO BMI classes, 'Unknown' when BMI missing
    Stateless: fit() learns nothing, so there is no leakage risk.
    """

    def __init__(self, glucose_threshold: float = GLUCOSE_HIGH_THRESHOLD):
        self.glucose_threshold = glucose_threshold

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["bmi_missing"] = X["bmi"].isna().astype(int)
        X["glucose_high"] = (X["avg_glucose_level"] >= self.glucose_threshold).astype(int)
        X["comorbidity_count"] = (X["hypertension"].fillna(0) + X["heart_disease"].fillna(0)
                                  + X["glucose_high"])
        X["age_group"] = (pd.cut(X["age"], bins=AGE_BINS, labels=AGE_LABELS)
                          .astype(object).where(X["age"].notna(), "Unknown"))
        X["bmi_category"] = (pd.cut(X["bmi"], bins=BMI_BINS, labels=BMI_LABELS)
                             .astype(object).where(X["bmi"].notna(), "Unknown"))
        for col in ENGINEERED_CATEGORICAL:
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_NUMERIC + ENGINEERED_BINARY + ENGINEERED_CATEGORICAL)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Impute -> (scale) -> encode. All statistics are learned in fit()."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), ENGINEERED_NUMERIC),
            ("bin", SimpleImputer(strategy="most_frequent"), ENGINEERED_BINARY),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), ENGINEERED_CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
