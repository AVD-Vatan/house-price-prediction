"""Shared helpers for the Tehran apartment price project.

Used by the notebook (training) and by the Streamlit app (inference):
data cleaning, model construction, evaluation metrics, prediction intervals.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TARGET = "Price"
NUM_COLS = ["Area", "Room", "Parking", "Warehouse", "Elevator"]
CAT_COLS = ["Address"]
FEATURES = NUM_COLS + CAT_COLS
LEAKY_COLS = ["PriceUSD"]          # PriceUSD is just Price / fixed rate -> target leakage
AREA_MIN, AREA_MAX = 20, 500       # plausible apartment sizes (m2)
TRIM_QUANTILES = (0.01, 0.99)      # drop the 1% cheapest / most expensive listings
USD_RATE = 30_000                  # Toman per USD used by the dataset itself


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the raw listings and return (clean_df, audit_table).

    The audit table lists how many rows each step removed, so the cleaning
    is transparent and reproducible.
    """
    df = raw.copy()
    log = [("raw data", len(df))]

    # Area arrives as text such as "1,200" -> number; unparsable values become NaN
    df["Area"] = pd.to_numeric(df["Area"].astype(str).str.replace(",", ""), errors="coerce")
    df = df.dropna(subset=["Area"])
    log.append(("drop rows with unparsable Area", len(df)))

    # Missing neighborhoods become their own category instead of losing rows
    df["Address"] = df["Address"].fillna("Unknown")
    for col in ["Parking", "Warehouse", "Elevator"]:
        df[col] = df[col].astype(int)
    df = df.drop(columns=LEAKY_COLS, errors="ignore")

    df = df.drop_duplicates()
    log.append(("drop duplicate rows", len(df)))

    df = df[df["Area"].between(AREA_MIN, AREA_MAX)]
    log.append((f"keep Area in [{AREA_MIN}, {AREA_MAX}] m2", len(df)))

    lo, hi = df[TARGET].quantile(TRIM_QUANTILES)
    df = df[df[TARGET].between(lo, hi)]
    log.append(("trim Price to 1st-99th percentile", len(df)))

    audit = pd.DataFrame(log, columns=["step", "rows_after"])
    audit["rows_removed"] = (-audit["rows_after"].diff()).fillna(0).astype(int)
    return df.reset_index(drop=True), audit


# --------------------------------------------------------------------------- #
# Modeling
# --------------------------------------------------------------------------- #
def _target_encoder() -> TargetEncoder:
    """TargetEncoder with a reproducible internal cross-fitting (works across sklearn versions)."""
    if "cv" in inspect.signature(TargetEncoder).parameters:      # scikit-learn >= 1.9
        return TargetEncoder(target_type="continuous",
                             cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    return TargetEncoder(target_type="continuous", random_state=RANDOM_STATE)


def build_preprocessor(scale: bool, min_frequency: int | None = None,
                       encoder: str = "onehot") -> ColumnTransformer:
    """Column-wise preprocessing.

    scale          -> StandardScaler on numeric columns (linear models need it, trees do not)
    min_frequency  -> neighborhoods with fewer listings are pooled into one 'infrequent' bucket
    encoder        -> "onehot" or "target" (TargetEncoder, fitted inside CV, so no leakage)
    """
    num_step = StandardScaler() if scale else "passthrough"
    if encoder == "target":
        cat_step = _target_encoder()
    elif min_frequency:
        cat_step = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)
    else:
        cat_step = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer(
        [("num", num_step, NUM_COLS), ("cat", cat_step, CAT_COLS)],
        sparse_threshold=0,  # always return a dense array
    )


def make_model(estimator, scale: bool, min_frequency: int | None = None,
               encoder: str = "onehot") -> Pipeline:
    """Pipeline = preprocessing -> regressor trained on log1p(price)."""
    regressor = TransformedTargetRegressor(
        regressor=estimator, func=np.log1p, inverse_func=np.expm1
    )
    return Pipeline([
        ("prep", build_preprocessor(scale, min_frequency, encoder)),
        ("model", regressor),
    ])


# --------------------------------------------------------------------------- #
# Evaluation and inference
# --------------------------------------------------------------------------- #
def evaluate(y_true, y_pred) -> dict:
    """Regression metrics on the original price scale."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_true - y_pred) / y_true
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE (M Toman)": mean_absolute_error(y_true, y_pred) / 1e6,
        "RMSE (M Toman)": float(np.sqrt(mean_squared_error(y_true, y_pred))) / 1e6,
        "MedAPE (%)": float(np.median(ape) * 100),
    }


def predict_with_interval(bundle: dict, X: pd.DataFrame):
    """Return (point, low, high) predictions; guarantees low <= point <= high."""
    point = bundle["point"].predict(X)
    low = np.minimum(bundle["low"].predict(X), point)
    high = np.maximum(bundle["high"].predict(X), point)
    return point, low, high
