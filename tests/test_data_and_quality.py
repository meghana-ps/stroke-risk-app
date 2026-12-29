import numpy as np
import pandas as pd
import pytest

from stroke.config import RAW_COLUMNS
from stroke.data import SchemaError, split_xy, stratified_split, validate_schema
from stroke.quality import inject_errors, iqr_outlier_mask, profile, quality_checks


def test_validate_schema_accepts_valid(raw_df):
    validate_schema(raw_df)


def test_validate_schema_rejects_missing_column(raw_df):
    with pytest.raises(SchemaError, match="bmi"):
        validate_schema(raw_df.drop(columns="bmi"))


def test_validate_schema_rejects_empty():
    with pytest.raises(SchemaError):
        validate_schema(pd.DataFrame(columns=RAW_COLUMNS))


def test_profile_counts_missing(raw_df):
    prof = profile(raw_df)
    assert prof.loc["bmi", "n_missing"] == raw_df["bmi"].isna().sum()
    assert set(prof.index) == set(raw_df.columns)


def test_iqr_mask_flags_extreme_value():
    s = pd.Series([1, 2, 3, 4, 5, 100, np.nan])
    mask = iqr_outlier_mask(s)
    assert mask.tolist() == [False] * 5 + [True, False]


def test_quality_checks_on_clean_input_finds_no_invalid_categories(raw_df):
    rep = quality_checks(raw_df)
    assert rep["invalid_categories"] == {}
    assert rep["n_duplicate_rows"] == 0


def test_inject_errors_is_reproducible_and_does_not_mutate(raw_df):
    before = raw_df.copy()
    a, _ = inject_errors(raw_df, seed=1)
    b, _ = inject_errors(raw_df, seed=1)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(raw_df, before)


def test_inject_errors_creates_detectable_problems(raw_df):
    corrupted, log = inject_errors(raw_df, seed=2, duplicate_rate=0.05)
    assert len(corrupted) == len(raw_df) + log.duplicates
    rep = quality_checks(corrupted)
    assert rep["n_duplicate_rows"] >= log.duplicates
    assert rep["invalid_categories"]                   # typos detected
    assert rep["out_of_range"]["age"] >= log.negative_age


def test_consistency_checks_flag_child_married():
    from stroke.quality import consistency_checks
    df = pd.DataFrame({"age": [8, 40], "ever_married": ["Yes", "Yes"],
                       "work_type": ["children", "Private"], "smoking_status": ["Unknown", "smokes"]})
    res = consistency_checks(df)
    assert res["age < 16 but ever_married='Yes'"] == 1
    assert res["work_type='children' but age >= 18"] == 0


def test_stratified_split_preserves_rate(clean_df):
    X, y = split_xy(clean_df)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y, test_size=0.25)
    assert abs(y_tr.mean() - y_te.mean()) < 0.03
    assert len(X_tr) + len(X_te) == len(X)


def test_coverage_table_counts_every_patient(clean_df):
    from stroke.quality import coverage_table
    X, y = split_xy(clean_df)
    t = coverage_table(X, y)
    assert t["patients"].sum() == len(X)
    assert (t["strokes"] <= t["patients"]).all()
