"""Central configuration: column names, valid domains and global constants.

Keeping every "magic value" in one place means the data-quality rules,
the cleaning code, the tests and the deployed app all agree on what a
valid record looks like.
"""
from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "healthcare-dataset-stroke-data.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "stroke_model.joblib"

TARGET = "stroke"
ID_COL = "id"

RAW_COLUMNS = [
    "id", "gender", "age", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "avg_glucose_level", "bmi",
    "smoking_status", "stroke",
]

NUMERIC_RAW = ["age", "avg_glucose_level", "bmi"]
BINARY_RAW = ["hypertension", "heart_disease"]
CATEGORICAL_RAW = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
FEATURE_COLUMNS = NUMERIC_RAW + BINARY_RAW + CATEGORICAL_RAW  # model input (raw form)

# Socio-demographic columns that predict stroke mainly because they correlate with age
# (older people are more often married / self-employed). The "clinical-only" model
# neutralises them to test whether the model relies on these proxies.
SOCIO_DEMOGRAPHIC = ["ever_married", "work_type", "Residence_type"]
CLINICAL_FEATURES = [c for c in FEATURE_COLUMNS if c not in SOCIO_DEMOGRAPHIC]

# Canonical category spellings as they appear in the original Kaggle file.
VALID_CATEGORIES = {
    "gender": ["Male", "Female", "Other"],
    "ever_married": ["Yes", "No"],
    "work_type": ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
    "Residence_type": ["Urban", "Rural"],
    "smoking_status": ["formerly smoked", "never smoked", "smokes", "Unknown"],
}

# Physiologically plausible ranges. Values outside are treated as data-entry
# errors and set to missing (then imputed inside the model pipeline).
VALID_RANGES = {
    "age": (0.0, 110.0),
    "avg_glucose_level": (40.0, 400.0),
    "bmi": (10.0, 70.0),
}

# Domain knowledge: stroke risk must never DECREASE when one of these goes up
# (all else equal). Enforced as monotonic constraints in gradient boosting, so the
# model cannot learn implausible dips from the few rare cases in sparse regions.
MONOTONIC_INCREASING = ["age", "age_band", "avg_glucose_level", "comorbidity_count",
                        "hypertension", "heart_disease", "glucose_high"]

# Engineered-feature thresholds (clinical conventions, documented in the report).
GLUCOSE_HIGH_THRESHOLD = 200.0   # random plasma glucose >= 200 mg/dL ~ diabetic range
AGE_BINS = [-0.01, 18, 40, 60, 80, 200]
AGE_LABELS = ["0-18", "19-40", "41-60", "61-80", "80+"]
BMI_BINS = [0, 18.5, 25, 30, 1000]
BMI_LABELS = ["Underweight", "Normal", "Overweight", "Obese"]
