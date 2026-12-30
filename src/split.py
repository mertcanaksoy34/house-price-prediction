"""Freeze a group holdout and development folds without using target values."""

from dataclasses import dataclass
from hashlib import sha256
import json

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .data import GROUP_VERSION


SEED = 42
HOLDOUT_FRACTION = 0.20
CV_FOLDS = 5
SPLIT_VERSION = "group-holdout-v1"


@dataclass(frozen=True)
class ValidationSplit:
    assignment: pd.DataFrame
    split_id: str


def build_split(group_ids: pd.Series, data_sha256: str) -> ValidationSplit:
    """Return aligned partition and validation fold assignments."""
    if not group_ids.index.is_unique:
        raise ValueError("Split input must have a unique row index.")
    if group_ids.isna().any() or group_ids.eq("").any():
        raise ValueError("Every row must have a group ID.")
    groups = group_ids.unique().tolist()
    groups.sort()
    if len(groups) < CV_FOLDS + 2:
        raise ValueError("At least seven distinct groups are needed for holdout and five folds.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_FRACTION, random_state=SEED)
    development_index, holdout_index = next(splitter.split(groups, groups=groups))
    development_groups = [groups[index] for index in development_index]
    holdout_groups = [groups[index] for index in holdout_index]
    if len(development_groups) < CV_FOLDS:
        raise ValueError("The development partition has too few groups for five folds.")
    if set(development_groups).intersection(holdout_groups):
        raise RuntimeError("Development and holdout groups overlap.")

    assignment = pd.DataFrame(index=group_ids.index)
    assignment["partition"] = "development"
    assignment.loc[group_ids.isin(holdout_groups), "partition"] = "holdout"

    # Give GroupKFold actual group row counts in a stable order.
    development = group_ids[assignment["partition"].eq("development")].sort_values()
    folds_by_group = {}
    cv = GroupKFold(n_splits=CV_FOLDS)
    for fold, (train, validation) in enumerate(cv.split(development, groups=development), 1):
        train_groups = set(development.iloc[train])
        validation_groups = set(development.iloc[validation])
        if train_groups.intersection(validation_groups) or folds_by_group.keys() & validation_groups:
            raise RuntimeError(f"Validation group overlap detected in fold {fold}.")
        folds_by_group.update(dict.fromkeys(validation_groups, fold))
    if set(folds_by_group) != set(development_groups):
        raise RuntimeError("At least one development group has no validation fold.")
    assignment["cv_fold"] = group_ids.map(folds_by_group).astype("Int64")

    protocol = {
        "data_sha256": data_sha256,
        "group_version": GROUP_VERSION,
        "split_version": SPLIT_VERSION,
        "seed": SEED,
        "holdout_fraction": HOLDOUT_FRACTION,
        "holdout_groups": holdout_groups,
        "development_folds": sorted(folds_by_group.items()),
    }
    digest = sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":"))
                    .encode("utf-8")).hexdigest()
    return ValidationSplit(assignment, f"{SPLIT_VERSION}-{digest}")
