"""Data loading, schema validation and train/test splitting."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import FEATURE_COLUMNS, RANDOM_STATE, RAW_COLUMNS, TARGET, TEST_SIZE
from .logging_utils import get_logger

logger = get_logger(__name__)


class SchemaError(ValueError):
    """Raised when the input data does not have the expected structure."""


def validate_schema(df: pd.DataFrame, required: list[str] | None = None) -> None:
    """Fail fast if required columns are missing or the frame is empty."""
    required = required or RAW_COLUMNS
    if df.empty:
        raise SchemaError("DataFrame is empty.")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the Kaggle CSV. 'N/A' strings in bmi are parsed as NaN."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download 'healthcare-dataset-stroke-data.csv' from "
            "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset "
            "and place it in the data/ folder."
        )
    df = pd.read_csv(path, na_values=["N/A", "NA", "", "?"])
    validate_schema(df)
    logger.info("Loaded %d rows x %d columns from %s", *df.shape, path.name)
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model features from the target."""
    validate_schema(df, FEATURE_COLUMNS + [TARGET])
    return df[FEATURE_COLUMNS].copy(), df[TARGET].astype(int).copy()


def stratified_split(X: pd.DataFrame, y: pd.Series, test_size: float = TEST_SIZE,
                     random_state: int = RANDOM_STATE):
    """Stratified hold-out split so both sets keep the ~5% stroke rate."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state)
    logger.info("Split: train=%d (pos=%d), test=%d (pos=%d)",
                len(y_tr), int(y_tr.sum()), len(y_te), int(y_te.sum()))
    return X_tr, X_te, y_tr, y_te
