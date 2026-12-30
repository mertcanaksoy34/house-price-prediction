"""Complete the frozen-split development preflight after the scaler dtype review."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np

from .environment_preflight import PREPROCESSING_ATOL, PREPROCESSING_RTOL, compare_arrays, replay_models
from .frozen_split_manifest import (
    HISTORICAL_ROWS, LOCAL_STORAGE, MANIFEST_PATH, ROOT, load_frozen_development, local_path,
)
from .frozen_split_preflight import (
    ENVIRONMENTS, compare_all_model_metrics, file_sha256, proposal_fingerprint, read_json,
    verify_environment, verify_inputs,
)
from .optimization import write_json


REVIEW_SHA256 = "5679f460cf3a6f6f5534b685f19eb99ae0be133523961ee5b0068d47a2aee7cc"
MANIFEST_SHA256 = "43b03a0d2cc7997334620e058c6886ab99e9e9817be91653dff91a294451835c"
ENVIRONMENT_SHA256 = "8ce65062a3a0f724594819ed485a09483ad96c53341d74fb921ef7df645d42fa"
SNAPSHOT_SOURCE_SHA256 = "610ddd1fbe2b5dfea8078100c96924194e555d3a3166e9fb63eda6c3d209b541"
HISTORICAL_OOF_SHA256 = "19738683d46b8405e70ee60e87518572d4025735a6cad9d5e2c5e3980e9d6651"
TRAINING_COUNTS = {f"fold_{fold}_linear_n_samples_seen_": count
                   for fold, count in enumerate((27707, 27707, 27707, 27707, 27708), 1)}
FEATURE_SNAPSHOT = "local_preprocessing_arrays.npz"
TARGET_SNAPSHOT = "local_development_targets.npz"
ACCEPTANCE_REPORT = "preprocessing_acceptance.json"
SNAPSHOT_WORK = LOCAL_STORAGE / "phase05b-resolution"
BASELINE = LOCAL_STORAGE / "phase05b/approved"


def sample_count_matches(old: np.ndarray, new: np.ndarray, training_rows: int) -> bool:
    if (old.dtype != np.dtype("int64") or new.dtype != np.dtype("float64")
            or old.shape != () or new.shape != () or type(training_rows) is not int
            or not 0 < training_rows <= 2**53):
        return False
    candidate_count = new.item()
    return (np.isfinite(candidate_count) and candidate_count.is_integer()
            and old.item() == int(candidate_count) == training_rows)


def compare_feature_snapshots(old: Path, new: Path, training_counts: dict, development_rows: int) -> dict:
    """Apply the exception to five named counters after the original strict comparison."""
    strict = compare_arrays(old, new, atol=PREPROCESSING_ATOL, rtol=PREPROCESSING_RTOL)
    exceptions = []
    with np.load(old, allow_pickle=False) as left, np.load(new, allow_pickle=False) as right:
        # The reviewed snapshot source calls fit_transform(X_train) without weights.
        # The same finite numeric input is partitioned into the five verified training sets.
        complete = all(
            source["prepared_numeric"].shape == (development_rows, 3)
            and np.isfinite(source["prepared_numeric"]).all()
            for source in (left, right)
        )
        for field, expected in TRAINING_COUNTS.items():
            before, after = left[field], right[field]
            accepted = (complete and training_counts[field] == expected
                        and sample_count_matches(before, after, training_counts[field]))
            exceptions.append({"field": field, "approved_dtype": str(before.dtype),
                               "candidate_dtype": str(after.dtype), "approved_shape": list(before.shape),
                               "candidate_shape": list(after.shape), "verified_training_rows": training_counts[field],
                               "matching_count": expected if accepted else None, "accepted": accepted})
    accepted_fields = {entry["field"] for entry in exceptions if entry["accepted"]}
    unexplained = [entry for entry in strict["differences"] if entry["field"] not in accepted_fields]
    passed = (
        complete and len(accepted_fields) == len(TRAINING_COUNTS) and not unexplained
        and strict["exactly_equal_arrays"] == 147
        and {entry["field"] for entry in strict["differences"]} == accepted_fields
    )
    return {"original_strict_comparison": strict, "dtype_exceptions": exceptions,
            "complete_numeric_training_input": complete, "unexpected_differences": unexplained,
            "passed": passed}


def verify_reviewed_snapshots(review: Path, manifest: Path, dataset: Path, environment: dict, config: dict):
    """Authenticate the blocked report and its snapshot hashes before using its evidence."""
    if (file_sha256(review) != REVIEW_SHA256 or file_sha256(manifest) != MANIFEST_SHA256
            or file_sha256(dataset) != config["dataset_sha256"]
            or environment["proposal_environment_fingerprint"] != ENVIRONMENT_SHA256
            or file_sha256(ROOT / "src/environment_preflight.py") != SNAPSHOT_SOURCE_SHA256):
        raise ValueError("Previously reviewed inputs or the live environment differ.")
    with ZipFile(review) as bundle:
        blocked_bytes = bundle.read("verification/preprocessing_parity.json")
        split_bytes = bundle.read("verification/manifest_split_parity.json")
        evidence = json.loads(bundle.read("verification/candidate_integrity.json"))
        if (blocked_bytes != (SNAPSHOT_WORK / "preprocessing_parity.json").read_bytes()
                or split_bytes != (SNAPSHOT_WORK / "manifest_split_parity.json").read_bytes()
                or evidence["environment_fingerprint_sha256"] != ENVIRONMENT_SHA256
                or evidence["packages"] != environment["packages"]):
            raise ValueError("Local receipts differ from the approved review archive.")
    blocked, split = json.loads(blocked_bytes), json.loads(split_bytes)
    if blocked["preprocessing_passed"] or not split["exact_assignment_parity"]:
        raise ValueError("Expected the historical blocked preprocessing result and passing split receipt.")
    for name in ENVIRONMENTS:
        receipt = split[name]
        if (receipt["manifest_sha256"] != MANIFEST_SHA256 or receipt["dataset_sha256"] != config["dataset_sha256"]
                or receipt["manifest_derived_split_id"] != config["split_id"]):
            raise ValueError("Manifest, dataset or split provenance changed.")
        for filename in (FEATURE_SNAPSHOT, TARGET_SNAPSHOT):
            if file_sha256(SNAPSHOT_WORK / name / filename) != blocked["snapshot_sha256"][name][filename]:
                raise ValueError("A reviewed preprocessing snapshot changed.")
        if read_json(SNAPSHOT_WORK / name / "preprocessing_summary.json") != blocked[f"{name}_summary"]:
            raise ValueError("A reviewed preprocessing summary changed.")
    context = {"dataset_sha256": config["dataset_sha256"], "split_id": config["split_id"],
               "manifest_sha256": MANIFEST_SHA256, "environment_fingerprint_sha256": ENVIRONMENT_SHA256,
               "snapshot_sha256": blocked["snapshot_sha256"], "snapshot_source_sha256": SNAPSHOT_SOURCE_SHA256,
               "source_preprocessing_report_sha256": file_sha256(SNAPSHOT_WORK / "preprocessing_parity.json")}
    return context, blocked, split


def compare_preprocessing(work: Path, context: dict, blocked: dict, split: dict) -> None:
    support = split["candidate"]["fold_support"]
    training_counts = {f"fold_{row['fold']}_linear_n_samples_seen_": row["train_rows"] for row in support}
    if training_counts != TRAINING_COUNTS:
        raise ValueError("Verified training counts differ from the authorized exception.")
    old, new = (SNAPSHOT_WORK / name for name in ENVIRONMENTS)
    row_count = split["candidate"]["partition_support"]["development"][0]
    features = compare_feature_snapshots(old / FEATURE_SNAPSHOT, new / FEATURE_SNAPSHOT, training_counts, row_count)
    targets = compare_arrays(old / TARGET_SNAPSHOT, new / TARGET_SNAPSHOT,
                             atol=PREPROCESSING_ATOL, rtol=PREPROCESSING_RTOL)
    equal_summaries = blocked["approved_summary"] == blocked["candidate_summary"]
    passed = features["passed"] and targets["passed"] and targets["exactly_equal_arrays"] == 3 and equal_summaries
    report = {"context": context, "passed": passed, "absolute_tolerance": PREPROCESSING_ATOL,
              "relative_tolerance": PREPROCESSING_RTOL, "feature_comparison": features,
              "target_transformation_comparison": targets, "dense_and_synthetic_summaries_exact": equal_summaries,
              "counter_validation": {
                  "fitted_without_sample_weights": True, "scaler_fit_input_complete": features["complete_numeric_training_input"],
                  "positive_exact_float64_integer_range": [1, 2**53], "counter_tolerance": 0,
              }}
    report["acceptance_fingerprint_sha256"] = proposal_fingerprint(report)
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / ACCEPTANCE_REPORT, report)
    if not passed:
        raise ValueError("Development preprocessing parity failed under the narrow dtype exception.")


def require_acceptance(work: Path, context: dict) -> dict:
    report = read_json(work / ACCEPTANCE_REPORT)
    fingerprint = report.pop("acceptance_fingerprint_sha256")
    if (report["passed"] is not True or report["context"] != context
            or proposal_fingerprint(report) != fingerprint):
        raise ValueError("Model replay requires a passing preprocessing receipt for these frozen inputs.")
    return {**report, "acceptance_fingerprint_sha256": fingerprint}


def verify_baseline(review: Path, dataset: Path, manifest: Path, config: dict, prior: dict,
                    candidate: dict, archived: dict, split: dict):
    """Authenticate prior OOF predictions and align both row indexes and fold labels."""
    with ZipFile(review) as bundle:
        original_review = json.loads(bundle.read("verification/git_integrity.json"))
        references = json.loads(bundle.read("verification/model_comparison.json"))
    for filename in ("local_oof_predictions.npz", "model_replays.json", "inventory.json"):
        path = BASELINE / filename
        recorded = original_review["protected_paths_unchanged"][path.relative_to(ROOT).as_posix()]
        if file_sha256(path) != recorded:
            raise ValueError("An approved-environment replay input differs from the reviewed record.")
    if file_sha256(BASELINE / "local_oof_predictions.npz") != HISTORICAL_OOF_SHA256:
        raise ValueError("Historical row-level OOF fingerprint differs.")
    inventory = read_json(BASELINE / "inventory.json")
    metadata = references["reference_provenance"]
    if ({"python": inventory["python"], "packages": inventory["packages"]} != candidate["training_environment"]
            or metadata["historical_environment"] != candidate["training_environment"]
            or read_json(ROOT / "config/benchmark_phase04.json") != prior
            or metadata["phase04_protocol_sha256"] != config["phase04_protocol_sha256"]
            or metadata["phase05a_config_sha256"] != file_sha256(ROOT / "config/optimization_phase05.json")
            or metadata["historical_replay_sha256"] != file_sha256(BASELINE / "model_replays.json")
            or metadata["dataset_sha256"] != config["dataset_sha256"] or metadata["split_id"] != config["split_id"]):
        raise ValueError("Historical model replay provenance differs from the approved run.")
    measured = read_json(BASELINE / "model_replays.json")
    if (measured["dataset_sha256"] != config["dataset_sha256"] or measured["split_id"] != config["split_id"]
            or measured["records"] != config["development_rows"]
            or measured["selected_candidate_id"] != archived["selected_candidate_id"]
            or measured["models"] != [model["approved_environment_replay"] for model in references["models"]]
            or measured["ranking"] != references["ranking"]["approved_environment_by_pooled_oof_mae"]):
        raise ValueError("Historical development metrics or ranking differ from the approved run.")

    development, receipt = load_frozen_development(dataset, manifest, HISTORICAL_ROWS, include_modeling=True)
    expected_receipt = {key: val for key, val in split["candidate"].items() if key != "environment"}
    if receipt != expected_receipt:
        raise ValueError("The live frozen development assignment differs from the reviewed split.")
    with np.load(BASELINE / "local_oof_predictions.npz", allow_pickle=False) as oof:
        expected_models = {row["id"] for row in archived["comparison"]}
        if (set(oof.files) != {"development_index", "fold", *expected_models}
                or not np.array_equal(oof["development_index"], development.features.index.to_numpy())
                or not np.array_equal(oof["fold"], development.cv_fold.to_numpy(dtype=np.int8))
                or any(oof[key].shape != (config["development_rows"],) or not np.isfinite(oof[key]).all()
                       for key in expected_models)):
            raise ValueError("Historical OOF predictions do not align with the verified development rows and folds.")
    return development, metadata


def run_candidate_replay(work: Path, context: dict, review: Path, dataset: Path, manifest: Path,
                         config: dict, prior: dict, candidate: dict, archived: dict, split: dict) -> None:
    acceptance = require_acceptance(work, context)
    development, metadata = verify_baseline(review, dataset, manifest, config, prior, candidate, archived, split)
    approved_dir, candidate_dir = (work / name for name in ENVIRONMENTS)
    approved_dir.mkdir(exist_ok=False)
    candidate_dir.mkdir(exist_ok=False)
    for filename in ("model_replays.json", "local_oof_predictions.npz"):
        shutil.copyfile(BASELINE / filename, approved_dir / filename)
    write_json(work / "replay_inputs.json", {
        "historical_baseline": metadata, "historical_oof_sha256": HISTORICAL_OOF_SHA256,
        "development_index_and_fold_alignment": True, "context": context,
        "preprocessing_acceptance_fingerprint_sha256": acceptance["acceptance_fingerprint_sha256"],
        "candidate_replay_source_sha256": file_sha256(Path(__file__)),
        "archived_effective_parameters": {row["id"]: row["effective_parameters"] for row in archived["comparison"]},
    })
    replay_models(development, config, prior, archived, candidate_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compare-preprocessing", "replay", "compare-models"))
    parser.add_argument("--dataset", type=Path, default=ROOT / "house_prices_2023.csv")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prior-review", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work, manifest = local_path(args.work), local_path(args.manifest)
    blocked, (config, prior, candidate, archived) = verify_inputs(args.archive)
    runtime = verify_environment("candidate", blocked, candidate)
    runtime_hashes = blocked["candidate_environment"]
    base = Path(sys._base_executable).parent
    if (sys.prefix == sys.base_prefix
            or file_sha256(Path(sys._base_executable)) != runtime_hashes["managed_python_executable_sha256"]
            or file_sha256(base / "python313.dll") != runtime_hashes["managed_python_dll_sha256"]):
        raise ValueError("Candidate Python runtime is not the approved isolated build.")
    context, original_report, split = verify_reviewed_snapshots(args.prior_review, manifest, args.dataset, runtime, config)
    if args.stage == "compare-preprocessing":
        compare_preprocessing(work, context, original_report, split)
    elif args.stage == "replay":
        run_candidate_replay(work, context, args.prior_review, args.dataset, manifest, config, prior, candidate, archived, split)
    else:
        acceptance = require_acceptance(work, context)
        receipt = read_json(work / "replay_inputs.json")
        if (receipt["context"] != context
                or receipt["preprocessing_acceptance_fingerprint_sha256"] != acceptance["acceptance_fingerprint_sha256"]
                or receipt["candidate_replay_source_sha256"] != file_sha256(Path(__file__))
                or file_sha256(work / "approved/local_oof_predictions.npz") != HISTORICAL_OOF_SHA256
                or file_sha256(work / "approved/model_replays.json") != receipt["historical_baseline"]["historical_replay_sha256"]):
            raise ValueError("Model comparison inputs differ from the verified replay evidence.")
        compare_all_model_metrics(work, config, prior, archived)


if __name__ == "__main__":
    main()
