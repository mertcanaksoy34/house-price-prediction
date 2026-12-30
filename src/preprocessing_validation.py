"""Verify the approved data split and audit preprocessing on development folds."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr

from .data import load_house_data, prepare_sales
from .preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    prepare_features,
    select_features,
    transform_target,
)
from .split import CV_FOLDS, build_split


EXPECTED_DATA_SHA256 = "ec39691461232eefd60cf32e3b72db166eb08cedebd0fbf8b748dc05d1b54ba8"
EXPECTED_SPLIT_ID = "group-holdout-v1-9d6d76f971fd588e3fe3cf55ef2b4130d676430ca401ce1bdc247c1d65874476"
EXPECTED_SCOPE_COUNTS = {
    "raw_rows": 99499, "raw_columns": 9, "for_sale": 70947, "eligible_sales": 70939,
    "exact_duplicates_removed": 27373, "analysis_rows": 43566,
}
EXPECTED_PARTITIONS = {"development": (34634, 17366), "holdout": (8932, 4342)}
EXPECTED_VALIDATION_SIZES = ((6927, 3471), (6927, 3474), (6927, 3474), (6927, 3474), (6926, 3473))


@dataclass(frozen=True)
class VerifiedDevelopment:
    features: pd.DataFrame
    cv_fold: pd.Series
    data_sha256: str
    split_id: str
    partitions: dict[str, tuple[int, int]]
    fold_support: list[dict[str, int]]
    target: pd.Series | None = None
    groups: pd.Series | None = None


def load_verified_development(path: str | Path, *, include_modeling: bool = False) -> VerifiedDevelopment:
    """Verify the approved split and optionally return aligned development targets and groups."""
    loaded = load_house_data(path)
    if loaded.sha256 != EXPECTED_DATA_SHA256:
        raise ValueError(f"Dataset SHA-256 mismatch. Expected {EXPECTED_DATA_SHA256}, "
                         f"received {loaded.sha256}.")
    sales = prepare_sales(loaded.frame)
    for name, expected in EXPECTED_SCOPE_COUNTS.items():
        actual = sales.counts[name]
        if actual != expected:
            raise ValueError(f"Approved scope mismatch for {name}: expected {expected}, received {actual}.")

    group_ids = sales.frame["group_id"]
    split = build_split(group_ids, loaded.sha256)
    if split.split_id != EXPECTED_SPLIT_ID:
        raise ValueError(f"Split ID mismatch. Expected {EXPECTED_SPLIT_ID}, received {split.split_id}.")
    assignment = split.assignment
    if not assignment.index.equals(group_ids.index) or set(assignment["partition"]) != set(EXPECTED_PARTITIONS):
        raise ValueError("Approved split has invalid partition labels or row alignment.")

    is_development = assignment["partition"].eq("development")
    dev_groups = set(group_ids[is_development])
    holdout_groups = set(group_ids[~is_development])
    partitions = {
        "development": (int(is_development.sum()), len(dev_groups)),
        "holdout": (int((~is_development).sum()), len(holdout_groups)),
    }
    if partitions != EXPECTED_PARTITIONS:
        raise ValueError(f"Approved partition counts changed: {partitions}.")
    if dev_groups & holdout_groups:
        raise ValueError("Development and holdout groups overlap.")
    cv_fold = assignment.loc[is_development, "cv_fold"]
    if cv_fold.isna().any() or not assignment.loc[~is_development, "cv_fold"].isna().all():
        raise ValueError("Only development rows must have a validation fold.")
    if set(cv_fold) != set(range(1, CV_FOLDS + 1)):
        raise ValueError("Approved development fold numbers changed.")

    fold_support = []
    labels = group_ids[is_development]
    for fold, expected in enumerate(EXPECTED_VALIDATION_SIZES, 1):
        is_validation = cv_fold.eq(fold)
        train_groups = set(labels[~is_validation])
        validation_groups = set(labels[is_validation])
        size = (int(is_validation.sum()), len(validation_groups))
        overlap = len(train_groups & validation_groups)
        if size != expected:
            raise ValueError(f"Approved validation sizes changed in fold {fold}: {size}.")
        if overlap:
            raise ValueError(f"Training and validation groups overlap in fold {fold}.")
        fold_support.append({
            "fold": fold, "train_rows": int((~is_validation).sum()), "validation_rows": size[0],
            "train_groups": len(train_groups), "validation_groups": size[1], "group_overlap": overlap,
        })
    development = sales.frame.loc[is_development]
    target = None
    if include_modeling:
        target = pd.Series(transform_target(development["price"]), index=development.index, name="price")
    return VerifiedDevelopment(select_features(development), cv_fold, loaded.sha256, split.split_id,
                               partitions, fold_support, target=target,
                               groups=labels.copy() if include_modeling else None)


def validate_preprocessing_folds(development: VerifiedDevelopment) -> list[dict]:
    """Fit independent pipelines on the training portion of each verified development fold."""
    X = development.features
    folds = development.cv_fold
    fold_numbers = list(range(1, CV_FOLDS + 1))
    if (not X.index.equals(folds.index) or folds.isna().any() or set(folds) != set(fold_numbers)
            or [support["fold"] for support in development.fold_support] != fold_numbers):
        raise ValueError("Expected aligned development features and five complete fold assignments.")

    results = []
    for support in development.fold_support:
        fold = support["fold"]
        is_validation = folds.eq(fold)
        X_train, X_validation = X.loc[~is_validation], X.loc[is_validation]
        if (len(X_train), len(X_validation)) != (support["train_rows"], support["validation_rows"]):
            raise ValueError(f"Development row counts changed in fold {fold}.")
        train_features = prepare_features(X_train)
        validation_features = prepare_features(X_validation)
        expected_categories = {
            column: sorted(train_features[column].unique()) for column in CATEGORICAL_FEATURES
        }
        numerics = train_features.loc[:, list(NUMERIC_FEATURES)].to_numpy(dtype="float64")
        names = None

        for mode in ("tree", "linear"):
            preprocessor = build_preprocessor(scale_numeric=(mode == "linear"))
            preprocessor.fit(X_train)
            output_names = preprocessor.get_feature_names_out().tolist()
            if len(output_names) != len(set(output_names)) or (names is not None and output_names != names):
                raise RuntimeError(f"Feature names or order differ in fold {fold}, {mode}.")
            names = output_names

            columns = preprocessor.named_steps["columns"].named_transformers_
            for column, learned in zip(CATEGORICAL_FEATURES, columns["categorical"].categories_, strict=True):
                if learned.tolist() != expected_categories[column]:
                    raise RuntimeError(f"Encoder vocabulary differs from training in fold {fold}, {column}.")
            if mode == "linear":
                scaler = columns["numeric"]
                if scaler.n_samples_seen_ != len(X_train):
                    raise RuntimeError(f"Scaler row count differs from training in fold {fold}.")
                np.testing.assert_allclose(scaler.mean_, numerics.mean(axis=0), rtol=1e-12)
                np.testing.assert_allclose(scaler.var_, numerics.var(axis=0), rtol=1e-12)

            for block in (X_train, X_validation):
                matrix = preprocessor.transform(block)
                if not isspmatrix_csr(matrix) or matrix.shape != (len(block), len(names)):
                    raise RuntimeError(f"Unexpected output format or shape in fold {fold}, {mode}.")
                if not np.isfinite(matrix.data).all():
                    raise RuntimeError(f"Nonfinite output in fold {fold}, {mode}.")
        results.append({
            **support,
            "features": len(names),
            "train_categories": {column: len(values) for column, values in expected_categories.items()},
            "unseen_validation_rows": {
                column: int((~validation_features[column].isin(expected_categories[column])).sum())
                for column in CATEGORICAL_FEATURES
            },
            "modes": ["tree", "linear"],
            "csr_finite": True,
            "feature_order_verified": True,
            "training_vocabulary_verified": True,
            "training_scaler_statistics_verified": True,
        })
    return results
