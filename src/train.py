from __future__ import annotations

import datetime
import glob
import os
import re
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
CURRENT_YEAR = datetime.datetime.now().year

REQUIRED_COLS = {"name", "year", "selling_price", "km_driven", "fuel"}
OPTIONAL_NUM_COLS = ["mileage", "engine", "max_power", "seats"]
OPTIONAL_CAT_COLS = ["seller_type", "transmission", "owner"]

BRAND_MIN_COUNT = 10
MODEL_MIN_COUNT = 5
MODEL_OUTPUT_PATH = os.path.join("models", "used_car_price_model.joblib")


def extract_number(value: Any) -> float:
    """Extract the first numeric token from a string or scalar value."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


def find_compatible_csv(folder: str) -> str | None:
    """Return the best CSV path in `folder` that contains all required columns."""
    candidates: list[tuple[int, int, str]] = []
    pattern = os.path.join(folder, "**", "*.csv")

    for path in glob.glob(pattern, recursive=True):
        try:
            header = set(pd.read_csv(path, nrows=1).columns.str.strip().str.lower())
            if REQUIRED_COLS <= header:
                optional_hits = len(header & set(OPTIONAL_NUM_COLS + OPTIONAL_CAT_COLS))
                file_size = os.path.getsize(path)
                candidates.append((optional_hits, file_size, path))
        except Exception:
            continue

    if not candidates:
        return None
    return max(candidates)[2]


def load_dataset() -> pd.DataFrame:
    """Load a CarDekho-compatible dataset from `data/` or KaggleHub."""
    local_csv = find_compatible_csv("data")
    if local_csv:
        print(f"Using local dataset: {local_csv}")
        return pd.read_csv(local_csv)

    try:
        import kagglehub

        dataset_dir = kagglehub.dataset_download("nehalbirla/vehicle-dataset-from-cardekho")
        kaggle_csv = find_compatible_csv(dataset_dir)
        if kaggle_csv:
            print(f"Using Kaggle dataset: {kaggle_csv}")
            return pd.read_csv(kaggle_csv)
    except Exception as exc:
        print(f"Kaggle download unavailable: {exc}")

    required_list = ", ".join(sorted(REQUIRED_COLS))
    raise FileNotFoundError(
        f"Put a compatible CarDekho CSV in data/. Required columns: {required_list}"
    )


def prepare_data(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Clean raw listings, engineer features, filter outliers, and return feature lists."""
    df = raw_df.copy()
    df.columns = [col.strip().lower() for col in df.columns]

    missing_cols = sorted(REQUIRED_COLS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df.drop_duplicates().dropna(subset=list(REQUIRED_COLS)).copy()
    df["name"] = df["name"].astype(str).str.strip()

    for col in ["year", "selling_price", "km_driven"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["year", "selling_price", "km_driven"]).copy()
    df = df[
        (df["km_driven"] > 500)
        & (df["km_driven"] < 1_000_000)
        & (df["selling_price"] >= 20_000)
        & (df["year"] <= CURRENT_YEAR)
    ].copy()

    log_price = np.log1p(df["selling_price"])
    q1, q3 = log_price.quantile([0.25, 0.75])
    iqr = q3 - q1
    df = df[log_price.between(q1 - 2 * iqr, q3 + 2 * iqr)].copy()

    if len(df) < 50:
        raise ValueError("Fewer than 50 usable records remain after filtering.")

    df["age"] = (CURRENT_YEAR - df["year"]).clip(lower=1)
    df["fuel"] = df["fuel"].astype(str).str.strip().str.title()

    brand_raw = df["name"].str.split().str[0].str.title().replace({"Land": "Land Rover"})
    model_raw = df["name"].str.split(n=1).str[1].fillna("Other").str.strip()

    brand_counts = brand_raw.value_counts()
    model_counts = model_raw.value_counts()
    df["brand"] = brand_raw.where(brand_raw.map(brand_counts) >= BRAND_MIN_COUNT, "Other")
    df["model_name"] = model_raw.where(model_raw.map(model_counts) >= MODEL_MIN_COUNT, "Other")

    numeric_features = ["age", "km_driven"]
    categorical_features = ["brand", "model_name", "fuel"]

    for col in OPTIONAL_NUM_COLS:
        if col in df.columns:
            df[col] = df[col].map(extract_number)
            numeric_features.append(col)

    for col in OPTIONAL_CAT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip().str.title()
            categorical_features.append(col)

    all_features = numeric_features + categorical_features
    return df, numeric_features, categorical_features, all_features


def build_regressor_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    estimator: Any,
) -> TransformedTargetRegressor:
    """Wrap preprocessing and a base estimator in a log1p/expm1 target transformer."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=5,
                    sparse_output=False,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    regressor = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("reg", estimator),
        ]
    )
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def compute_defaults(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    features: list[str],
) -> dict[str, float | str]:
    """Compute fallback feature values for inference."""
    defaults: dict[str, float | str] = {}
    for col in features:
        if col in numeric_features and df[col].notna().any():
            defaults[col] = float(df[col].median())
        elif col in categorical_features and not df[col].mode().empty:
            defaults[col] = str(df[col].mode().iloc[0])
        else:
            defaults[col] = 0.0
    return defaults


def train() -> None:
    """Train candidate models via cross-validation, evaluate on holdout, and save artifact."""
    df, numeric_features, categorical_features, features = prepare_data(load_dataset())

    X = df[features]
    y = df["selling_price"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=220,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=220,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.07,
            max_leaf_nodes=20,
            l2_regularization=1.0,
            random_state=RANDOM_SEED,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_scores: dict[str, float] = {}

    for name, estimator in candidates.items():
        model = build_regressor_pipeline(numeric_features, categorical_features, estimator)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        cv_scores[name] = float(scores.mean())
        print(f"{name}: CV R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_scores, key=cv_scores.get)
    best_model = build_regressor_pipeline(
        numeric_features, categorical_features, candidates[best_name]
    )
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_val)

    metrics = {
        "r2": float(r2_score(y_val, predictions)),
        "mae": float(mean_absolute_error(y_val, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_val, predictions))),
        "mape": float(np.mean(np.abs((y_val - predictions) / y_val)) * 100),
    }

    log_residuals = np.log1p(y_val.to_numpy()) - np.log1p(predictions)
    res_lo, res_hi = np.percentile(log_residuals, [10, 90])

    extra_cats = [c for c in categorical_features if c not in {"brand", "model_name", "fuel"}]
    artifact = {
        "model": best_model,
        "features": features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "brands": sorted(df["brand"].unique().tolist()),
        "models_by_brand": {
            str(brand): sorted(group["model_name"].unique().tolist())
            for brand, group in df.groupby("brand")
        },
        "fuels": sorted(df["fuel"].unique().tolist()),
        "category_options": {
            col: sorted(df[col].astype(str).unique().tolist()) for col in extra_cats
        },
        "defaults": compute_defaults(df, numeric_features, categorical_features, features),
        "res_lo": float(res_lo),
        "res_hi": float(res_hi),
        "current_year": CURRENT_YEAR,
        "metrics": metrics,
        "best_model_name": best_name,
        "cv_scores": cv_scores,
        "training_rows": len(df),
    }

    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    joblib.dump(artifact, MODEL_OUTPUT_PATH)

    print("\nValidation metrics:", metrics)
    print(f"Saved {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    train()
