"""
heart_model.py
Shared code for the heart disease demo: data loading, the leakage-free
pipeline, model choices, and input validation for new patients.

Used by train.py (training + evaluation), predict.py (command line demo)
and app.py (Streamlit demo), so all three apply exactly the same steps.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Feature definitions (same columns as the notebook after Section 1)
# ---------------------------------------------------------------------------
NUM_COLS = ["age", "trestbps", "chol", "thalch", "oldpeak", "hr_pct"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
# Columns the user gives as input (hr_pct is computed from age and thalch)
INPUT_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
              "thalch", "exang", "oldpeak", "slope", "thal"]

# Allowed values for categorical inputs (taken from the dataset)
CATEGORIES = {
    "sex": ["Male", "Female"],
    "cp": ["typical angina", "atypical angina", "non-anginal", "asymptomatic"],
    "fbs": [True, False],
    "restecg": ["normal", "st-t abnormality", "lv hypertrophy"],
    "exang": [True, False],
    "slope": ["upsloping", "flat", "downsloping"],
    "thal": ["normal", "fixed defect", "reversable defect"],
}

# Hard limits: values outside these are physically impossible or clear typos,
# so the demo refuses to predict.
HARD_LIMITS = {
    "age": (1, 120),
    "trestbps": (50, 300),   # resting blood pressure, mm Hg
    "chol": (50, 1000),      # serum cholesterol, mg/dl
    "thalch": (40, 250),     # max heart rate during exercise
    "oldpeak": (-5.0, 10.0), # ST depression
}

# Training range: values outside this range are possible, but the model has
# never seen such patients, so the demo predicts but shows a warning.
TRAINING_RANGE = {
    "age": (28, 77),
    "trestbps": (80, 200),
    "chol": (85, 603),
    "thalch": (60, 202),
    "oldpeak": (-2.6, 6.2),
}

# Fields the model can work without (imputed), but missing them lowers trust.
# These had many missing values in the original data too.
OPTIONAL_COLS = ["trestbps", "chol", "fbs", "restecg", "thalch",
                 "exang", "oldpeak", "slope", "thal"]


# ---------------------------------------------------------------------------
# Data loading and splitting
# ---------------------------------------------------------------------------
def load_data(path="heart_disease_uci.csv"):
    """Load the CSV, clean impossible zeros and build the binary target."""
    df = pd.read_csv(path)
    # id = serial number, ca = 66% missing, dataset = hospital (not a patient
    # property, see notebook Section 1)
    df = df.drop(columns=["id", "ca", "dataset"])
    # A cholesterol or blood pressure of 0 is impossible -> hidden missing value
    df["chol"] = df["chol"].replace(0, np.nan)
    df["trestbps"] = df["trestbps"].replace(0, np.nan)
    y = (df["num"] > 0).astype(int)
    X = df[INPUT_COLS].copy()
    return X, y


def split_data(X, y, test_size=0.2, random_state=RANDOM_STATE):
    """Same stratified 80/20 split as the notebook."""
    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state, stratify=y)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def add_hr_pct(X):
    """hr_pct = max heart rate reached / age-predicted max heart rate.
    Computed row by row, so it never uses information from other patients."""
    X = X.copy()
    X["hr_pct"] = X["thalch"] / (220 - X["age"])
    # bool columns with no missing values become dtype bool; make all
    # categorical columns 'object' so the imputer/encoder treat them the same
    for c in CAT_COLS:
        X[c] = X[c].astype(object)
    return X


def make_preprocessor():
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipeline, NUM_COLS),
        ("cat", cat_pipeline, CAT_COLS),
    ], sparse_threshold=0)


def make_model(name, **params):
    """Return an untrained classifier.
    Default parameters are the best ones found by the searches in notebook
    Section 3; any of them can be overridden from the command line."""
    if name == "xgboost":
        from xgboost import XGBClassifier  # imported here so other models work without it
        defaults = dict(n_estimators=272, max_depth=2, learning_rate=0.0263,
                        subsample=0.628, colsample_bytree=0.845,
                        min_child_weight=4, reg_lambda=0.971)
        defaults.update(params)
        return XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE,
                             n_jobs=-1, **defaults)
    if name == "random_forest":
        defaults = dict(n_estimators=200, max_depth=6, min_samples_leaf=1,
                        max_features="sqrt")
        defaults.update(params)
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **defaults)
    if name == "logreg":
        # Elastic Net logistic regression; notebook best: C=0.1, l1_ratio=0.25
        defaults = dict(C=0.1, l1_ratio=0.25)
        defaults.update(params)
        import sklearn
        major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
        if (major, minor) < (1, 8):
            defaults["penalty"] = "elasticnet"  # older scikit-learn needs this
        return LogisticRegression(solver="saga", max_iter=5000,
                                  random_state=RANDOM_STATE, **defaults)
    raise ValueError(f"Unknown model '{name}'. Choose xgboost, random_forest or logreg.")


def make_pipeline(model):
    """Full pipeline: raw patient columns -> hr_pct -> preprocessing -> model."""
    return Pipeline([
        ("features", FunctionTransformer(add_hr_pct)),
        ("prep", make_preprocessor()),
        ("model", model),
    ])


# ---------------------------------------------------------------------------
# Input validation for the demo (edge cases)
# ---------------------------------------------------------------------------
def _to_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "yes", "1", "y"):
        return True
    if text in ("false", "no", "0", "n"):
        return False
    raise ValueError


def validate_patient(raw):
    """Check one patient's input.

    raw: dict of column -> value (strings are fine; empty/None = missing).
    Returns (clean_row, errors, warnings).
      errors   -> do not predict (impossible or unreadable values)
      warnings -> predict, but tell the user the result is less reliable
    """
    clean, errors, warnings = {}, [], []

    for col in INPUT_COLS:
        value = raw.get(col)
        missing = value is None or (isinstance(value, float) and np.isnan(value)) \
            or str(value).strip() == ""

        if missing:
            if col in OPTIONAL_COLS:
                clean[col] = np.nan
                warnings.append(f"'{col}' is missing; it will be filled with a typical value.")
            else:
                errors.append(f"'{col}' is required.")
            continue

        if col in HARD_LIMITS:
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"'{col}' must be a number, got '{value}'.")
                continue
            if np.isnan(number) or np.isinf(number):
                errors.append(f"'{col}' must be a real number.")
                continue
            if col in ("chol", "trestbps") and number == 0:
                # Same rule as in training: 0 means "not measured"
                clean[col] = np.nan
                warnings.append(f"'{col}' = 0 is treated as not measured.")
                continue
            low, high = HARD_LIMITS[col]
            if not low <= number <= high:
                errors.append(f"'{col}' = {number:g} is not possible (allowed {low}-{high}).")
                continue
            t_low, t_high = TRAINING_RANGE[col]
            if not t_low <= number <= t_high:
                warnings.append(f"'{col}' = {number:g} is outside the training data range "
                                f"({t_low}-{t_high}); the prediction is less reliable.")
            clean[col] = number
        else:
            allowed = CATEGORIES[col]
            if col in ("fbs", "exang"):
                try:
                    clean[col] = _to_bool(value)
                except ValueError:
                    errors.append(f"'{col}' must be true or false, got '{value}'.")
                continue
            text = str(value).strip().lower()
            match = [a for a in allowed if a.lower() == text]
            if not match:
                errors.append(f"'{col}' = '{value}' is not valid. Allowed: {', '.join(allowed)}.")
                continue
            clean[col] = match[0]

    if not errors and sum(pd.isna(v) for v in clean.values()) > 4:
        warnings.append("More than 4 values are missing; treat this prediction with extra caution.")
    return clean, errors, warnings


def predict_patient(pipeline, raw, threshold=0.5):
    """Validate and predict. Returns a dict with the outcome."""
    clean, errors, warnings = validate_patient(raw)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    row = pd.DataFrame([clean], columns=INPUT_COLS)
    proba = float(pipeline.predict_proba(row)[0, 1])
    return {
        "ok": True,
        "probability": proba,
        "high_risk": proba >= threshold,
        "threshold": threshold,
        "warnings": warnings,
    }
