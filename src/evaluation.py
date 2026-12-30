"""Original-price evaluation and aggregate development error summaries."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .preprocessing import inverse_target


def original_predictions(predictions, *, log: bool = False) -> np.ndarray:
    """Reverse the target transform and reject nonfinite or overflowing predictions."""
    return inverse_target(predictions, log=log)


def price_metrics(actual, predicted) -> dict:
    """Evaluate finite paired arrays in the nonnegative reported price domain."""
    actual = np.asarray(actual, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("Expected nonempty, paired one-dimensional targets and predictions.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metric inputs must be finite.")
    if (actual <= 0).any() or (predicted < 0).any():
        raise ValueError("Metrics require positive observed prices and nonnegative predictions.")
    residuals = actual - predicted
    absolute = np.abs(residuals)
    log_error = np.log1p(actual) - np.log1p(predicted)
    with np.errstate(over="raise", invalid="raise"):
        return {
            "mae": float(absolute.mean()),
            "rmse": float(np.sqrt(np.mean(residuals**2))),
            "median_absolute_error": float(np.median(absolute)),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
            "log_rmse": float(np.sqrt(np.mean(log_error**2))),
            "p90_absolute_error": float(np.quantile(absolute, .9)),
            "median_signed_error": float(np.median(residuals)),
        }


def prediction_metrics(actual, original) -> dict:
    """Apply the shared lower bound and report its diagnostic effect."""
    actual = np.asarray(actual, dtype="float64")
    original = np.asarray(original, dtype="float64")
    if not np.isfinite(original).all():
        raise ValueError("Original-scale predictions must be finite.")
    predicted = np.maximum(original, 0)
    negative = original < 0
    return {
        **price_metrics(actual, predicted),
        "negative_count": int(negative.sum()),
        "negative_rate": float(negative.mean()),
        "mae_before_clip": float(np.abs(actual - original).mean()) if negative.any() else None,
        "underprediction_rate": float(np.mean(actual > predicted)),
        "overprediction_rate": float(np.mean(actual < predicted)),
    }


def assign_oof(oof: pd.Series, index: pd.Index, predictions: pd.Series) -> None:
    """Record exactly one finite prediction for each requested validation row."""
    if not index.is_unique or not predictions.index.equals(index):
        raise ValueError("Validation prediction index is duplicated or misaligned.")
    if not index.isin(oof.index).all() or oof.loc[index].notna().any():
        raise ValueError("OOF assignment contains an unknown or already predicted row.")
    if not np.isfinite(predictions.to_numpy(dtype="float64")).all():
        raise ValueError("OOF predictions must be finite.")
    oof.loc[index] = predictions


def complete_oof(oof: pd.Series, actual: pd.Series) -> np.ndarray:
    if not oof.index.is_unique or not oof.index.equals(actual.index):
        raise ValueError("OOF index must match the unique development target index.")
    values = oof.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("OOF coverage is incomplete or contains nonfinite predictions.")
    return values


def segment_metrics(metadata: pd.DataFrame, actual: pd.Series, predictions: pd.Series) -> list[dict]:
    """Summarize pooled OOF errors and support by each diagnostic dimension."""
    if not metadata.index.equals(actual.index) or not metadata.index.equals(predictions.index):
        raise ValueError("Segment metadata, targets and predictions must align.")
    rows = []
    for dimension in metadata.columns.drop("group_id"):
        for label, segment in metadata.groupby(dimension, observed=True, sort=False):
            row_actual = actual.loc[segment.index].to_numpy()
            row_predictions = predictions.loc[segment.index].to_numpy()
            rows.append({
                "dimension": dimension, "segment": str(label), "rows": len(segment),
                "groups": int(segment["group_id"].nunique()),
                **prediction_metrics(row_actual, row_predictions),
            })
    return rows
