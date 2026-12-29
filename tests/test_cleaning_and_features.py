import numpy as np
import pandas as pd

from stroke.cleaning import clean, standardize_categories
from stroke.config import VALID_CATEGORIES
from stroke.features import (ENGINEERED_BINARY, ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC,
                             FeatureEngineer, build_preprocessor)
from stroke.quality import inject_errors, quality_checks


def test_standardize_fixes_spelling_variants():
    s = pd.Series(["govt job", " GOVT_JOB ", "Self employed", "self-employed", "banana", None])
    out, fixed, invalid = standardize_categories(s, "work_type")
    assert out.tolist()[:4] == ["Govt_job", "Govt_job", "Self-employed", "Self-employed"]
    assert pd.isna(out.iloc[4]) and pd.isna(out.iloc[5])
    assert fixed == 4 and invalid == 1


def test_clean_drops_id_and_rare_gender(raw_df):
    df = raw_df.copy()
    df.loc[0, "gender"] = "Other"
    out, log = clean(df)
    assert "id" not in out.columns
    assert "Other" not in out["gender"].unique()
    assert log["rare_gender_removed"] == 1


def test_clean_sets_impossible_values_to_nan(raw_df):
    df = raw_df.copy()
    df.loc[0, "age"] = -5
    df.loc[1, "avg_glucose_level"] = 2500
    df.loc[2, "bmi"] = 250
    out, log = clean(df, drop_rare_gender=False)
    assert np.isnan(out.loc[0, "age"]) and np.isnan(out.loc[1, "avg_glucose_level"])
    assert out.loc[2, "bmi"] == 70          # bmi clipped by default, not set to NaN
    assert log["out_of_range_fixed"]["age"] == 1
    out2, _ = clean(df, drop_rare_gender=False, clip_cols=())
    assert np.isnan(out2.loc[2, "bmi"])


def test_clean_recovers_injected_errors(raw_df):
    corrupted, log = inject_errors(raw_df, seed=3)
    out, clog = clean(corrupted)
    assert clog["duplicates_removed"] >= log.duplicates
    rep = quality_checks(out.assign(id=range(len(out))))
    assert rep["invalid_categories"] == {}
    assert all(v == 0 for v in rep["out_of_range"].values())
    for col, valid in VALID_CATEGORIES.items():
        assert set(out[col].dropna()) <= set(valid)


def test_feature_engineer_adds_expected_columns(clean_df):
    X = FeatureEngineer().transform(clean_df)
    for col in ENGINEERED_NUMERIC + ENGINEERED_BINARY + ENGINEERED_CATEGORICAL:
        assert col in X.columns
    assert (X["bmi_missing"] == clean_df["bmi"].isna().astype(int)).all()
    assert set(X.loc[clean_df["bmi"].isna(), "bmi_category"]) <= {"Unknown"}


def test_feature_engineer_does_not_mutate_input(clean_df):
    before = clean_df.copy()
    FeatureEngineer().transform(clean_df)
    pd.testing.assert_frame_equal(clean_df, before)


def test_preprocessor_output_has_no_nans(clean_df):
    X = FeatureEngineer().transform(clean_df)
    Z = build_preprocessor().fit_transform(X)
    assert not np.isnan(np.asarray(Z, dtype=float)).any()
    assert Z.shape[0] == len(clean_df)


def test_preprocessor_handles_unseen_category(clean_df):
    fe, pre = FeatureEngineer(), build_preprocessor()
    pre.fit(fe.transform(clean_df))
    new = clean_df.head(1).copy()
    new["work_type"] = "Astronaut"
    assert pre.transform(fe.transform(new)).shape[0] == 1
