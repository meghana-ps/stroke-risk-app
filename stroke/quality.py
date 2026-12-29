"""Data-quality profiling, rule-based checks and controlled error injection.

`quality_checks` answers "what is wrong with this data?";
`inject_errors` creates realistic corruption so we can measure how well the
cleaning step recovers and how much bad data hurts the model.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CATEGORICAL_RAW, ID_COL, NUMERIC_RAW, TARGET, VALID_CATEGORIES, VALID_RANGES
from .logging_utils import get_logger

logger = get_logger(__name__)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missingness, cardinality and an example value."""
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "pct_missing": round(100 * s.isna().mean(), 2),
            "n_unique": int(s.nunique(dropna=True)),
            "example": s.dropna().iloc[0] if s.notna().any() else None,
        })
    return pd.DataFrame(rows).set_index("column")


def iqr_outlier_mask(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Tukey rule: flag values beyond Q1 - k*IQR or Q3 + k*IQR (NaN -> False)."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((s < q1 - k * iqr) | (s > q3 + k * iqr)).fillna(False)


def quality_checks(df: pd.DataFrame) -> dict:
    """Run every rule-based data-quality check and return a summary dict."""
    feature_cols = [c for c in df.columns if c != ID_COL]
    report: dict = {
        "n_rows": len(df),
        "n_duplicate_rows": int(df.duplicated(subset=feature_cols).sum()),
        "n_duplicate_ids": int(df[ID_COL].duplicated().sum()) if ID_COL in df else None,
        "missing": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
        "out_of_range": {},
        "iqr_outliers": {},
        "invalid_categories": {},
    }
    for col in NUMERIC_RAW:
        if col not in df:
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        lo, hi = VALID_RANGES[col]
        report["out_of_range"][col] = int(((num < lo) | (num > hi)).sum())
        report["iqr_outliers"][col] = int(iqr_outlier_mask(num).sum())
    for col in CATEGORICAL_RAW:
        if col not in df:
            continue
        bad = df[col].dropna()[~df[col].dropna().isin(VALID_CATEGORIES[col])]
        if len(bad):
            report["invalid_categories"][col] = bad.value_counts().to_dict()
    if "smoking_status" in df:
        report["smoking_unknown_pct"] = round(100 * (df["smoking_status"] == "Unknown").mean(), 2)
    if TARGET in df:
        report["target_positive_rate_pct"] = round(100 * df[TARGET].mean(), 2)
    return report


def consistency_checks(df: pd.DataFrame) -> dict:
    """Cross-field logic rules: each value may be valid alone but the
    combination is implausible. Returns rule -> number of violating rows."""
    age = pd.to_numeric(df["age"], errors="coerce")
    return {
        "work_type='children' but age >= 18": int(((df["work_type"] == "children") & (age >= 18)).sum()),
        "age < 16 but ever_married='Yes'": int(((age < 16) & (df["ever_married"] == "Yes")).sum()),
        "age < 10 but smoking 'smokes'/'formerly smoked'": int(
            ((age < 10) & df["smoking_status"].isin(["smokes", "formerly smoked"])).sum()),
        "non-integer age >= 2 (possible entry error)": int(((age >= 2) & (age % 1 != 0)).sum()),
    }


def coverage_table(X: pd.DataFrame, y) -> pd.DataFrame:
    """How many TRAINING patients exist for each age band x hypertension x heart
    disease combination, and how many of them had a stroke. A prediction for a
    combination with very few patients is an extrapolation, not something the data
    supports — the app warns about it."""
    from .config import AGE_BINS, AGE_LABELS
    df = pd.DataFrame({
        "age_group": pd.cut(pd.to_numeric(X["age"], errors="coerce"), AGE_BINS, labels=AGE_LABELS).astype(str),
        "hypertension": X["hypertension"].astype(int).to_numpy(),
        "heart_disease": X["heart_disease"].astype(int).to_numpy(),
        "stroke": np.asarray(y),
    })
    return (df.groupby(["age_group", "hypertension", "heart_disease"])["stroke"]
              .agg(patients="count", strokes="sum").reset_index())


@dataclass
class InjectionLog:
    """Ground truth of what was corrupted, used to score the cleaning step."""
    missing: dict = field(default_factory=dict)
    outliers: dict = field(default_factory=dict)
    typos: dict = field(default_factory=dict)
    negative_age: int = 0
    duplicates: int = 0
    label_flips: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _typo_variants(value: str, rng: np.random.Generator) -> str:
    """Return a spelling variant that is guaranteed to differ from `value`."""
    variants = {value.lower(), value.upper(), f" {value} ", value.replace("_", " "),
                value.replace("-", " ")} - {value}
    variants = sorted(variants)
    return variants[rng.integers(len(variants))]


def inject_errors(df: pd.DataFrame, seed: int = 0, missing_rate: float = 0.05,
                  outlier_rate: float = 0.01, typo_rate: float = 0.03,
                  negative_age_rate: float = 0.005, duplicate_rate: float = 0.02,
                  label_noise_rate: float = 0.0) -> tuple[pd.DataFrame, InjectionLog]:
    """Return a corrupted copy of `df` plus a log of exactly what was changed.

    Error types mimic real-world data-entry problems:
      * missing values (MCAR) in age and avg_glucose_level
      * unit/entry outliers (glucose x10, bmi x10)
      * inconsistent category spelling (case, whitespace, separators)
      * impossible values (negative age)
      * duplicated records
      * optional label noise (flipped target)
    The input frame is never modified.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    log = InjectionLog()
    n = len(out)

    def pick(rate: float, col: str | None = None) -> np.ndarray:
        """Random row labels; if `col` is given, only rows where it is not missing
        (so every injected error is a real, countable change)."""
        pool = out.index if col is None else out.index[out[col].notna()]
        k = min(int(round(rate * n)), len(pool))
        return rng.choice(pool.to_numpy(), size=k, replace=False) if k else np.array([], dtype=int)

    for col in ["age", "avg_glucose_level"]:
        idx = pick(missing_rate, col)
        out.loc[idx, col] = np.nan
        log.missing[col] = len(idx)

    for col in ["avg_glucose_level", "bmi"]:
        idx = pick(outlier_rate, col)
        out.loc[idx, col] = out.loc[idx, col] * 10
        log.outliers[col] = len(idx)

    for col in ["gender", "work_type", "smoking_status", "Residence_type"]:
        idx = pick(typo_rate, col)
        out[col] = out[col].astype(object)
        out.loc[idx, col] = [_typo_variants(str(v), rng) for v in out.loc[idx, col]]
        log.typos[col] = len(idx)

    idx = pick(negative_age_rate, "age")
    out.loc[idx, "age"] = -out.loc[idx, "age"].abs().clip(lower=1)
    log.negative_age = len(idx)

    if label_noise_rate > 0 and TARGET in out:
        idx = pick(label_noise_rate)
        out.loc[idx, TARGET] = 1 - out.loc[idx, TARGET]
        log.label_flips = len(idx)

    dup_idx = pick(duplicate_rate)
    if len(dup_idx):
        out = pd.concat([out, out.loc[dup_idx]], ignore_index=True)
    log.duplicates = len(dup_idx)

    logger.info("Injected errors (seed=%d): %s", seed, log.as_dict())
    return out, log
