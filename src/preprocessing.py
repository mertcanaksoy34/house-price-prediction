"""Validate property features and build an unfitted preprocessing pipeline."""

from decimal import Decimal
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


INPUT_CATEGORIES = ("property_type", "city", "location")
NUMERIC_FEATURES = ("Area_in_Marla", "baths", "bedrooms")
FEATURE_COLUMNS = (*INPUT_CATEGORIES, *NUMERIC_FEATURES)
CATEGORICAL_FEATURES = ("property_type", "city", "city_location")
PREPARED_FEATURES = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)

# Interoperate with estimators that cast features to float32.
AREA_MIN = float(np.finfo(np.float32).tiny)
AREA_MAX = float(np.finfo(np.float32).max)
MAX_ROOM_COUNT = 2**24


def select_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Project a prepared dataset onto the six prediction inputs."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Property features must be supplied as a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise ValueError("Property input contains duplicate column names.")
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required property fields: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Property input must contain at least one row.")
    return frame.loc[:, list(FEATURE_COLUMNS)].copy()


def _normalize_category(value, column: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{column} must be a nonblank string.")
    normalized = " ".join(value.casefold().split())
    if not normalized:
        raise ValueError(f"{column} must be a nonblank string.")
    return normalized


def _finite_float(value, column: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Decimal, int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{column} must be a real number.")
    if isinstance(value, Decimal):
        is_finite = value.is_finite()
    else:
        is_finite = isinstance(value, (int, np.integer)) or np.isfinite(value)
    if not is_finite:
        raise ValueError(f"{column} must be finite (no NaN or infinity).")
    try:
        converted = float(value)
    except OverflowError as error:
        raise ValueError(f"{column} overflows float64.") from error
    if not np.isfinite(converted):
        raise ValueError(f"{column} overflows float64.")
    if converted == 0 and value != 0:
        raise ValueError(f"{column} underflows to zero in float64.")
    return converted


def _positive_area(value) -> float:
    area = _finite_float(value, "Area_in_Marla")
    if area <= 0:
        raise ValueError("Area_in_Marla must be positive.")
    if not AREA_MIN <= value <= AREA_MAX:
        raise ValueError("Area_in_Marla is outside the supported float32 normal range.")
    return area


def _room_count(value, column: str) -> int:
    number = _finite_float(value, column)
    if number < 0:
        raise ValueError(f"{column} must be a non-negative integer.")
    if value > MAX_ROOM_COUNT:
        raise ValueError(f"{column} exceeds the supported exact integer range.")
    count = int(number)
    if value != count:
        raise ValueError(f"{column} must be a non-negative integer.")
    return count


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the inference schema and return normalized, unencoded features."""
    features = select_features(frame)
    if len(frame.columns) != len(FEATURE_COLUMNS):
        raise ValueError("Property input contains unexpected columns. Use select_features first.")
    for column in INPUT_CATEGORIES:
        features[column] = features[column].map(lambda value: _normalize_category(value, column))
    features["city_location"] = [
        json.dumps([city, location], ensure_ascii=True, separators=(",", ":"))
        for city, location in zip(features["city"], features["location"])
    ]
    features["Area_in_Marla"] = features["Area_in_Marla"].map(_positive_area).astype("float64")
    for column in ("baths", "bedrooms"):
        features[column] = features[column].map(lambda value: _room_count(value, column)).astype("int64")
    return features.loc[:, list(PREPARED_FEATURES)]


def _prepared_names(_transformer, _input_names):
    return np.asarray(PREPARED_FEATURES, dtype=object)


def _category_name(feature: str, category: str) -> str:
    return f"{feature}={category}"


def build_preprocessor(*, scale_numeric: bool = False) -> Pipeline:
    """Create a new sparse one-hot pipeline, optionally scaling numeric columns."""
    numeric = StandardScaler() if scale_numeric else "passthrough"
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=True,
                                feature_name_combiner=_category_name)
    columns = ColumnTransformer(
        [("numeric", numeric, list(NUMERIC_FEATURES)),
         ("categorical", categorical, list(CATEGORICAL_FEATURES))],
        sparse_threshold=1.0,
    )
    return Pipeline([
        ("features", FunctionTransformer(prepare_features, feature_names_out=_prepared_names)),
        ("columns", columns),
        ("csr", FunctionTransformer(csr_matrix, accept_sparse=True, feature_names_out="one-to-one")),
    ])


def _price_array(values, label: str) -> np.ndarray:
    items = np.asarray(values, dtype=object)
    if items.ndim != 1 or items.size == 0:
        raise ValueError(f"{label} must be a nonempty one-dimensional sequence.")
    return np.asarray([_finite_float(value, label) for value in items], dtype="float64")


def transform_target(prices, *, log: bool = False) -> np.ndarray:
    """Validate observed prices and optionally map them to the log1p scale."""
    target = _price_array(prices, "Observed price")
    if np.any(target <= 0):
        raise ValueError("Observed price must be positive.")
    return np.log1p(target) if log else target


def inverse_target(predictions, *, log: bool = False) -> np.ndarray:
    """Return finite predictions in original units without clipping."""
    values = _price_array(predictions, "Prediction")
    if not log:
        return values
    with np.errstate(over="raise", invalid="raise"):
        try:
            return np.expm1(values)
        except FloatingPointError as error:
            raise ValueError("Inverse log target transformation overflows float64.") from error
