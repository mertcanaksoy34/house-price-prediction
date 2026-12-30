"""Run the frozen Phase 04 benchmark on the verified development folds."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .evaluation import assign_oof, complete_oof, original_predictions, prediction_metrics, segment_metrics
from .preprocessing import FEATURE_COLUMNS, build_preprocessor, prepare_features, transform_target
from .preprocessing_validation import VerifiedDevelopment, load_verified_development
from .split import CV_FOLDS, SEED


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "benchmark_phase04.json"


def read_protocol(path: Path = CONFIG_PATH) -> tuple[dict, str]:
    source = path.read_bytes()
    return json.loads(source), sha256(source).hexdigest()


def validate_modeling_input(development: VerifiedDevelopment) -> None:
    X, y, groups, folds = development.features, development.target, development.groups, development.cv_fold
    if y is None or groups is None:
        raise ValueError("Load verified development data with include_modeling=True.")
    if tuple(X.columns) != FEATURE_COLUMNS:
        raise ValueError("Model input must match the ordered feature allowlist.")
    if not X.index.is_unique or any(not X.index.equals(part.index) for part in (y, groups, folds)):
        raise ValueError("Development features, targets, groups and folds must share a unique, aligned index.")
    if groups.isna().any() or folds.isna().any() or set(folds) != set(range(1, CV_FOLDS + 1)):
        raise ValueError("Expected valid groups and all five development folds.")
    if folds.groupby(groups).nunique().gt(1).any():
        raise ValueError("A development group spans multiple validation folds.")
    transform_target(y)


def global_median(y_train: pd.Series, rows: int) -> np.ndarray:
    return np.full(rows, y_train.median(), dtype="float64")


def fit_geographic_medians(train: pd.DataFrame, y_train: pd.Series, groups: pd.Series,
                           min_training_groups: int, levels: list[list[str]]) -> tuple[list, float]:
    """Learn one median table per geographic level from training profiles."""
    local = train.assign(target=y_train, group_id=groups)
    tables = []
    for columns in levels[:-1]:
        segments = local.groupby(columns)
        support = segments["group_id"].nunique()
        tables.append((columns, segments["target"].median()[support.ge(min_training_groups)]))
    return tables, float(y_train.median())


def predict_geographic_medians(validation: pd.DataFrame, tables: list,
                               global_value: float) -> tuple[np.ndarray, list[dict]]:
    labels = ("city_location_and_type", "city_and_type", "property_type", "global")
    predictions = np.full(len(validation), np.nan)
    usage = []
    for (columns, eligible), label in zip([*tables, ([], None)], labels, strict=True):
        missing = np.isnan(predictions)
        if columns:
            keys = (validation[columns[0]] if len(columns) == 1
                    else pd.MultiIndex.from_frame(validation[columns]))
            estimates = eligible.reindex(keys).to_numpy()
            matched = missing & np.isfinite(estimates)
            predictions[matched] = estimates[matched]
        else:
            matched = missing
            predictions[matched] = global_value
        usage.append({"level": label, "rows": int(matched.sum()), "share": float(matched.mean())})
    return predictions, usage


def dense_xgboost(matrix, max_bytes: int) -> np.ndarray:
    """Preserve numeric zeros and inactive indicators as actual float32 zeros."""
    required = matrix.shape[0] * matrix.shape[1] * np.dtype("float32").itemsize
    if required > max_bytes:
        raise MemoryError(f"XGBoost requires {required} dense bytes, above the {max_bytes}-byte limit.")
    dense = matrix.astype("float32", copy=False).toarray(order="C")
    if not np.isfinite(dense).all():
        raise ValueError("XGBoost input must be finite after float32 conversion.")
    return dense


def build_model(family: str, params: dict):
    if family == "ridge":
        return Ridge(**params)
    if family == "random_forest":
        return RandomForestRegressor(**params)
    if family == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**params, missing=np.nan)
    if family == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**params)
    raise ValueError(f"Unknown model family: {family}.")


def fit_predict_fold(experiment: dict, X_train: pd.DataFrame, y_train: pd.Series,
                     groups: pd.Series, X_validation: pd.DataFrame,
                     max_dense_bytes: int) -> tuple[np.ndarray, dict]:
    """Fit one independent experiment-fold and return predictions on the model scale."""
    family = experiment["family"]
    params = experiment["params"]
    started = perf_counter()
    info = {}
    if family == "global_median":
        median = global_median(y_train, 1)[0]
        fitted = perf_counter()
        predictions = np.full(len(X_validation), median, dtype="float64")
    elif family == "geographic_median":
        train = prepare_features(X_train)
        tables, global_value = fit_geographic_medians(train, y_train, groups, **params)
        fitted = perf_counter()
        predictions, info["fallback"] = predict_geographic_medians(
            prepare_features(X_validation), tables, global_value
        )
    else:
        target = transform_target(y_train, log=experiment["target"] == "log1p")
        model = build_model(family, params)
        if family == "catboost":
            train_matrix = prepare_features(X_train)
        else:
            preprocessor = build_preprocessor(scale_numeric=family == "ridge")
            train_matrix = preprocessor.fit_transform(X_train)
            if family == "xgboost":
                train_matrix = dense_xgboost(train_matrix, max_dense_bytes)
                info["training_dense_bytes"] = train_matrix.nbytes
        model.fit(train_matrix, target)
        del train_matrix
        fitted = perf_counter()
        if family == "catboost":
            predictions = model.predict(prepare_features(X_validation), thread_count=experiment["threads"])
        else:
            matrix = preprocessor.transform(X_validation)
            if family == "xgboost":
                matrix = dense_xgboost(matrix, max_dense_bytes)
                info["validation_dense_bytes"] = matrix.nbytes
            predictions = model.predict(matrix)
    info.update(training_seconds=fitted - started, prediction_seconds=perf_counter() - fitted)
    return predictions, info


def mark_unseen_locations(training: pd.DataFrame, validation: pd.DataFrame) -> pd.Series:
    return ~validation["city_location"].isin(training["city_location"].unique())


def diagnostic_segments(development: VerifiedDevelopment, bands: dict) -> pd.DataFrame:
    features = prepare_features(development.features)
    folds = development.cv_fold
    groups = development.groups
    unseen = pd.Series(False, index=features.index)
    for fold in range(1, CV_FOLDS + 1):
        validation = folds.eq(fold)
        unseen.loc[validation] = mark_unseen_locations(features.loc[~validation], features.loc[validation])
    sizes = groups.map(groups.value_counts())
    large_min = bands["large_profile_min_rows"]
    return pd.DataFrame({
        "group_id": groups, "city": features["city"], "property_type": features["property_type"],
        "price_band": pd.cut(development.target, [0, *bands["price_band_upper_edges"], np.inf]),
        "area_band": pd.cut(features["Area_in_Marla"], [0, *bands["area_band_upper_edges"], np.inf]),
        "city_location_seen": unseen.map({False: "seen", True: "unseen"}),
        "profile_size": np.select([sizes.eq(1), sizes.lt(large_min)],
                                  ["1 row", f"2–{large_min - 1} rows"], default=f"{large_min}+ rows"),
    })


def run_benchmark(development: VerifiedDevelopment, protocol: dict, config_hash: str) -> dict:
    """Run each frozen experiment in sequence and return only aggregate results."""
    validate_modeling_input(development)
    if (development.data_sha256 != protocol["data_sha256"] or development.split_id != protocol["split_id"]
            or protocol["folds"] != CV_FOLDS or protocol["seed"] != SEED):
        raise ValueError("The benchmark protocol does not match the verified development data.")
    X, y, groups, folds = development.features, development.target, development.groups, development.cv_fold
    metadata = diagnostic_segments(development, protocol["diagnostics"])
    results = []
    with threadpool_limits(limits=protocol["resources"]["blas_threads"], user_api="blas"):
        for experiment in protocol["experiments"]:
            print(f'{experiment["id"]} {experiment["model"]} / {experiment["target"]}', flush=True)
            oof = pd.Series(np.nan, index=X.index)
            fold_results = []
            for fold in range(1, CV_FOLDS + 1):
                validation = folds.eq(fold)
                if set(groups[validation]) & set(groups[~validation]):
                    raise ValueError(f"Training and validation groups overlap in fold {fold}.")
                val_index = X.index[validation]
                predicted, timing = fit_predict_fold(
                    experiment, X.loc[~validation], y.loc[~validation], groups.loc[~validation],
                    X.loc[validation], protocol["resources"]["xgboost_max_dense_bytes"]
                )
                restored = original_predictions(predicted, log=experiment["target"] == "log1p")
                assign_oof(oof, val_index, pd.Series(restored, index=val_index))
                fold_result = {
                    "fold": fold, "train_rows": int((~validation).sum()), "validation_rows": len(val_index),
                    "train_groups": int(groups[~validation].nunique()),
                    "validation_groups": int(groups[validation].nunique()), "group_overlap": 0,
                    **prediction_metrics(y.loc[val_index], restored), **timing,
                }
                fold_results.append(fold_result)
                print(f'  fold {fold}: {len(val_index):,} OOF rows, fit {timing["training_seconds"]:.2f}s', flush=True)
            pooled = prediction_metrics(y, complete_oof(oof, y))
            fold_mae = [row["mae"] for row in fold_results]
            results.append({
                "id": experiment["id"], "model": experiment["model"], "family": experiment["family"],
                "target": experiment["target"], "oof_rows": len(oof),
                "pooled": pooled, "folds": fold_results,
                "fold_mae_mean": float(np.mean(fold_mae)), "fold_mae_std": float(np.std(fold_mae, ddof=1)),
                "training_seconds": sum(row["training_seconds"] for row in fold_results),
                "prediction_seconds": sum(row["prediction_seconds"] for row in fold_results),
                "segments": segment_metrics(metadata, y, oof),
            })
    baselines = {row["id"]: row["pooled"]["mae"] for row in results if row["id"] in {"E01", "E02"}}
    for row in results:
        row["baseline_improvement"] = {
            key: {"mae_delta": score - row["pooled"]["mae"],
                  "relative": (score - row["pooled"]["mae"]) / score if score else None}
            for key, score in baselines.items()
        }
    return {
        "data_sha256": development.data_sha256, "split_id": development.split_id,
        "protocol_sha256": config_hash, "development_rows": len(X),
        "development_groups": int(groups.nunique()), "partitions": development.partitions,
        "unseen_city_location_rows": int(metadata["city_location_seen"].eq("unseen").sum()),
        "environment": {"python": platform.python_version(), **{
            package: version(package) for package in (
                "numpy", "pandas", "scipy", "scikit-learn", "xgboost-cpu", "catboost", "threadpoolctl"
            )
        }},
        "ranking": sorted(results, key=lambda row: row["pooled"]["mae"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "house_prices_2023.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Aggregate output already exists: {args.output}")
    protocol, config_hash = read_protocol()
    development = load_verified_development(args.data, include_modeling=True)
    result = run_benchmark(development, protocol, config_hash)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f"Aggregate benchmark written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
