"""Export the historical group split and load it without running a splitter."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .data import GROUP_VERSION, SOURCE_INDEX, load_house_data, prepare_sales
from .preprocessing import select_features, transform_target
from .preprocessing_validation import (
    EXPECTED_DATA_SHA256, EXPECTED_PARTITIONS, EXPECTED_SCOPE_COUNTS,
    EXPECTED_SPLIT_ID, EXPECTED_VALIDATION_SIZES, VerifiedDevelopment,
)
from .split import CV_FOLDS, HOLDOUT_FRACTION, SEED, SPLIT_VERSION, ValidationSplit, build_split


ROOT = Path(__file__).resolve().parents[1]
LOCAL_STORAGE = ROOT / ".phase02-local"
SCHEMA_VERSION = 1
MANIFEST_PATH = LOCAL_STORAGE / "frozen_split/group-holdout-v1.json"
HISTORICAL_ROWS = LOCAL_STORAGE / "phase05b/approved/local_split_rows.npz"
_GROUP_ID = re.compile(r"[0-9a-f]{64}")


def local_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(LOCAL_STORAGE.resolve()) or resolved == LOCAL_STORAGE.resolve():
        raise ValueError("Split manifests and private verification outputs require ignored local storage.")
    return resolved


def protocol_fingerprint(protocol: dict) -> str:
    """Copy the approved build_split canonical JSON serialization exactly."""
    encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{SPLIT_VERSION}-{sha256(encoded).hexdigest()}"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key in the split manifest.")
        result[key] = value
    return result


def _group_set(entries: list) -> set[str]:
    if any(not isinstance(group, str) or _GROUP_ID.fullmatch(group) is None for group in entries):
        raise ValueError("Invalid group ID in the split manifest.")
    groups = set(entries)
    if len(groups) != len(entries):
        raise ValueError("Duplicate group entry in the split manifest.")
    return groups


def parse_manifest(payload: bytes, group_ids: pd.Series, *, dataset_sha256: str,
                   expected_split_id: str) -> ValidationSplit:
    """Authenticate the full ordered protocol against an external trusted split ID."""
    if not group_ids.index.is_unique or group_ids.isna().any():
        raise ValueError("Prepared group IDs must have a unique, complete row index.")
    document = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object)
    if (not isinstance(document, dict) or set(document) != {"schema_version", "split_id", "protocol"}
            or type(document["schema_version"]) is not int or document["schema_version"] != SCHEMA_VERSION
            or not isinstance(document["protocol"], dict)):
        raise ValueError("Invalid split manifest schema.")
    protocol = document["protocol"]
    metadata = {"data_sha256": dataset_sha256, "group_version": GROUP_VERSION,
                "split_version": SPLIT_VERSION, "seed": SEED, "holdout_fraction": HOLDOUT_FRACTION}
    if set(protocol) != {*metadata, "holdout_groups", "development_folds"}:
        raise ValueError("Invalid split protocol schema.")
    for key, expected in metadata.items():
        if type(protocol[key]) is not type(expected) or protocol[key] != expected:
            raise ValueError(f"Split manifest {key} mismatch.")
    if document["split_id"] != expected_split_id:
        raise ValueError("Manifest split ID differs from the approved split ID.")

    holdout_entries, folds = protocol["holdout_groups"], protocol["development_folds"]
    if not isinstance(holdout_entries, list) or not isinstance(folds, list) or not holdout_entries or not folds:
        raise ValueError("Manifest must contain both partitions.")
    if any(not isinstance(entry, list) or len(entry) != 2 for entry in folds):
        raise ValueError("Every development assignment must contain exactly a group ID and a fold.")
    if any(type(fold) is not int or not 1 <= fold <= CV_FOLDS for _, fold in folds):
        raise ValueError("Invalid development fold number in the split manifest.")
    holdout = _group_set(holdout_entries)
    development = _group_set([group for group, _ in folds])
    if holdout & development:
        raise ValueError("A holdout group also has a development fold assignment.")
    known = set(group_ids)
    if (holdout | development) - known:
        raise ValueError("Unknown group ID in the split manifest.")
    if known - (holdout | development):
        raise ValueError("Missing group ID in the split manifest.")
    if {fold for _, fold in folds} != set(range(1, CV_FOLDS + 1)):
        raise ValueError("The split manifest must contain all five development folds.")
    if holdout_entries != sorted(holdout_entries) or folds != sorted(folds):
        raise ValueError("The split protocol group ordering changed.")

    computed = protocol_fingerprint(protocol)
    if computed != expected_split_id:
        raise ValueError("Manifest protocol fingerprint differs from the approved split ID.")
    cv_fold = group_ids.map(dict(folds)).astype("Int64")
    assignment = pd.DataFrame({"partition": np.where(group_ids.isin(holdout), "holdout", "development"),
                               "cv_fold": cv_fold}, index=group_ids.index)
    return ValidationSplit(assignment, computed)


def manifest_payload(group_ids: pd.Series, split: ValidationSplit, dataset_sha256: str) -> bytes:
    """Encode a verified historical assignment using the original group ordering."""
    if not split.assignment.index.equals(group_ids.index):
        raise ValueError("Historical assignment index differs from the prepared dataset.")
    assignments = split.assignment.assign(group_id=group_ids).drop_duplicates()
    holdout = assignments["partition"].eq("holdout")
    if (not assignments.loc[holdout, "cv_fold"].isna().all()
            or not assignments.loc[~holdout, "partition"].eq("development").all()
            or assignments.loc[~holdout, "cv_fold"].isna().any()):
        raise ValueError("Invalid historical partition or fold assignment.")
    protocol = {
        "data_sha256": dataset_sha256, "group_version": GROUP_VERSION, "split_version": SPLIT_VERSION,
        "seed": SEED, "holdout_fraction": HOLDOUT_FRACTION,
        "holdout_groups": sorted(assignments.loc[holdout, "group_id"]),
        "development_folds": sorted((group, int(fold)) for group, fold in
                                    assignments.loc[~holdout, ["group_id", "cv_fold"]].itertuples(index=False, name=None)),
    }
    payload = (json.dumps({"schema_version": SCHEMA_VERSION, "split_id": split.split_id,
                           "protocol": protocol}, indent=2, sort_keys=True) + "\n").encode("utf-8")
    recreated = parse_manifest(payload, group_ids, dataset_sha256=dataset_sha256,
                               expected_split_id=split.split_id)
    if not recreated.assignment.equals(split.assignment):
        raise ValueError("Manifest did not reproduce the historical assignment.")
    return payload


def _prepared_data(path: Path) -> pd.DataFrame:
    loaded = load_house_data(path)
    if loaded.sha256 != EXPECTED_DATA_SHA256:
        raise ValueError("Dataset SHA-256 differs from the approved snapshot.")
    sales = prepare_sales(loaded.frame)
    if any(sales.counts[key] != count for key, count in EXPECTED_SCOPE_COUNTS.items()):
        raise ValueError("Approved dataset scope counts changed.")
    if not sales.frame.index.equals(pd.RangeIndex(len(sales.frame))) or not sales.frame[SOURCE_INDEX].is_unique:
        raise ValueError("Prepared row positions or original export indexes are invalid.")
    return sales.frame


def verify_historical_rows(frame: pd.DataFrame, split: ValidationSplit, historical: Path) -> dict:
    """Validate positions, export IDs, groups and folds against the preflight record."""
    assignment = split.assignment
    if not assignment.index.equals(frame.index) or not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Prepared index no longer matches the recorded row positions.")
    if not frame[SOURCE_INDEX].is_unique:
        raise ValueError("Original export indexes are not unique.")
    current = {"export_index": frame[SOURCE_INDEX].to_numpy(), "groups": frame["group_id"].to_numpy(dtype=str),
               "development": assignment["partition"].eq("development").to_numpy(),
               "fold": assignment["cv_fold"].fillna(0).to_numpy(dtype=np.int8)}
    with np.load(local_path(historical), allow_pickle=False) as approved:
        if set(approved.files) != set(current):
            raise ValueError("Unexpected historical row snapshot schema.")
        fields = {name: np.array_equal(values, approved[name]) for name, values in current.items()}
        if not all(fields.values()):
            raise ValueError("Historical assignment mismatch for " + ", ".join(k for k, v in fields.items() if not v))
        for fold in range(1, CV_FOLDS + 1):
            training = current["development"] & (current["fold"] != fold)
            historical_training = approved["development"] & (approved["fold"] != fold)
            if (not np.array_equal(frame.index[training], np.flatnonzero(historical_training))
                    or not np.array_equal(frame.index[current["fold"] == fold], np.flatnonzero(approved["fold"] == fold))):
                raise ValueError(f"Training or validation index mismatch in fold {fold}.")
    return {"rows_matched": len(frame), "prepared_index_matches": True, "export_index_unique": True,
            "aligned_fields_match": fields, "all_training_and_validation_indexes_match": True}


def _development(frame: pd.DataFrame, split: ValidationSplit, dataset_sha256: str, *,
                 include_modeling: bool) -> VerifiedDevelopment:
    assignment = split.assignment
    dev = assignment["partition"].eq("development")
    groups, folds = frame.loc[dev, "group_id"], assignment.loc[dev, "cv_fold"]
    holdout_groups = set(frame.loc[~dev, "group_id"])
    partitions = {"development": (int(dev.sum()), groups.nunique()),
                  "holdout": (int((~dev).sum()), len(holdout_groups))}
    if set(groups) & holdout_groups or (partitions != EXPECTED_PARTITIONS):
        raise ValueError("Approved partition support or isolation changed.")
    support = []
    for fold, expected in enumerate(EXPECTED_VALIDATION_SIZES, 1):
        valid = folds.eq(fold)
        train_groups, valid_groups = set(groups[~valid]), set(groups[valid])
        if (int(valid.sum()), len(valid_groups)) != expected or train_groups & valid_groups:
            raise ValueError(f"Approved validation support or isolation changed in fold {fold}.")
        support.append({"fold": fold, "train_rows": int((~valid).sum()), "validation_rows": expected[0],
                        "train_groups": len(train_groups), "validation_groups": expected[1], "group_overlap": 0})
    development = frame.loc[dev]
    target = None
    if include_modeling:
        target = pd.Series(transform_target(development["price"]), index=development.index, name="price")
    return VerifiedDevelopment(select_features(development), folds, dataset_sha256, split.split_id, partitions,
                               support, target=target, groups=groups.copy() if include_modeling else None)


def export_frozen_split(dataset: Path, manifest: Path, historical: Path = HISTORICAL_ROWS) -> str:
    if version("scikit-learn") != "1.7.1":
        raise ValueError("Export requires the historical scikit-learn 1.7.1 environment.")
    destination = local_path(manifest)
    frame = _prepared_data(dataset)
    split = build_split(frame["group_id"], EXPECTED_DATA_SHA256)
    if split.split_id != EXPECTED_SPLIT_ID:
        raise ValueError("Historical splitter did not reproduce the approved split ID.")
    verify_historical_rows(frame, split, historical)
    payload = manifest_payload(frame["group_id"], split, EXPECTED_DATA_SHA256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(payload)
    return sha256(payload).hexdigest()


def load_frozen_development(dataset: Path, manifest: Path, historical: Path = HISTORICAL_ROWS, *,
                            include_modeling: bool = False) -> tuple[VerifiedDevelopment, dict]:
    """Return the historical split evidence and expose only development data to callers."""
    payload = local_path(manifest).read_bytes()
    frame = _prepared_data(dataset)
    split = parse_manifest(payload, frame["group_id"], dataset_sha256=EXPECTED_DATA_SHA256,
                           expected_split_id=EXPECTED_SPLIT_ID)
    receipt = verify_historical_rows(frame, split, historical)
    development = _development(frame, split, EXPECTED_DATA_SHA256, include_modeling=include_modeling)
    receipt.update({"manifest_schema_version": SCHEMA_VERSION, "manifest_sha256": sha256(payload).hexdigest(),
                    "manifest_derived_split_id": split.split_id, "dataset_sha256": EXPECTED_DATA_SHA256,
                    "partition_support": {key: list(value) for key, value in development.partitions.items()},
                    "fold_support": development.fold_support, "partition_group_overlap": 0})
    return development, receipt
