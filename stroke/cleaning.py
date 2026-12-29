"""Deterministic, logged data cleaning.

Design rule: cleaning only fixes things that are *wrong* (bad spelling,
impossible values, duplicates). It does NOT impute missing values — imputation
learns statistics from data, so it lives inside the model pipeline and is fit
on training folds only (prevents train/test leakage).
"""
import re

import numpy as np
import pandas as pd

from .config import BINARY_RAW, CATEGORICAL_RAW, ID_COL, NUMERIC_RAW, TARGET, VALID_CATEGORIES, VALID_RANGES
from .logging_utils import get_logger

logger = get_logger(__name__)


def _key(value: str) -> str:
    """Normalise a category string for matching: lowercase, no spaces/_/-."""
    return re.sub(r"[\s_\-]+", "", str(value).strip().lower())


_CANONICAL = {col: {_key(v): v for v in vals} for col, vals in VALID_CATEGORIES.items()}


def standardize_categories(s: pd.Series, col: str) -> tuple[pd.Series, int, int]:
    """Map spelling variants to canonical values; unknown values become NaN.

    Returns (clean_series, n_fixed, n_invalid).
    """
    mapping = _CANONICAL[col]
    original = s.copy()
    cleaned = s.map(lambda v: mapping.get(_key(v), np.nan) if pd.notna(v) else np.nan)
    n_invalid = int((original.notna() & cleaned.isna()).sum())
    n_fixed = int((original.notna() & cleaned.notna() & (original != cleaned)).sum())
    return cleaned, n_fixed, n_invalid


def clean(df: pd.DataFrame, drop_rare_gender: bool = True,
          clip_cols: tuple[str, ...] = ("bmi",)) -> tuple[pd.DataFrame, dict]:
    """Apply all cleaning rules. Returns (clean_df, cleaning_log). Input is not modified.

    Implausible numeric values are set to missing (imputed later in the pipeline),
    EXCEPT for columns in `clip_cols`, which are clipped to the nearest plausible
    bound. BMI is clipped by default because its missingness is itself a predictive
    feature (`bmi_missing`): turning entry errors into NaN would contaminate that
    signal. This choice is tested empirically in the notebook (Part 7.3).
    """
    out = df.copy()
    log: dict = {"rows_in": len(out)}

    # 1. Categorical consistency
    log["category_fixes"], log["category_invalid"] = {}, {}
    for col in CATEGORICAL_RAW:
        out[col], fixed, invalid = standardize_categories(out[col], col)
        log["category_fixes"][col], log["category_invalid"][col] = fixed, invalid

    # 2. Numeric types and plausibility ranges
    log["out_of_range_fixed"] = {}
    for col in NUMERIC_RAW:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        lo, hi = VALID_RANGES[col]
        bad = (out[col] < lo) | (out[col] > hi)
        if col in clip_cols:
            out[col] = out[col].clip(lo, hi)
        else:
            out.loc[bad, col] = np.nan
        log["out_of_range_fixed"][col] = int(bad.sum())
    for col in BINARY_RAW:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        bad = ~out[col].isin([0, 1]) & out[col].notna()
        out.loc[bad, col] = np.nan
        log.setdefault("binary_invalid", {})[col] = int(bad.sum())

    # 3. Duplicates (ignore the id column: a copied record is still a duplicate)
    subset = [c for c in out.columns if c != ID_COL]
    dup = out.duplicated(subset=subset, keep="first")
    out = out.loc[~dup]
    log["duplicates_removed"] = int(dup.sum())

    # 4. Target must exist and be binary
    if TARGET in out:
        bad_target = ~out[TARGET].isin([0, 1])
        out = out.loc[~bad_target]
        log["invalid_target_removed"] = int(bad_target.sum())
        out[TARGET] = out[TARGET].astype(int)

    # 5. Rare category: a single 'Other' gender row cannot be learned from
    if drop_rare_gender:
        rare = out["gender"] == "Other"
        out = out.loc[~rare]
        log["rare_gender_removed"] = int(rare.sum())

    # 6. Identifier carries no predictive signal
    if ID_COL in out:
        out = out.drop(columns=ID_COL)

    out = out.reset_index(drop=True)
    log["rows_out"] = len(out)
    logger.info("Cleaning: %d -> %d rows | %s", log["rows_in"], log["rows_out"],
                {k: v for k, v in log.items() if k not in ("rows_in", "rows_out")})
    return out, log
