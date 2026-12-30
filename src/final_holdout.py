"""Evaluate the approved final candidate and two baselines on the frozen holdout once."""

import argparse
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4
from zipfile import ZipFile

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .benchmark import (
    build_model, fit_geographic_medians, global_median, mark_unseen_locations, predict_geographic_medians,
)
from .data import SOURCE_INDEX
from .evaluation import original_predictions, prediction_metrics, segment_metrics
from .frozen_split_manifest import (
    HISTORICAL_ROWS, LOCAL_STORAGE, MANIFEST_PATH, ROOT, _development, _prepared_data,
    local_path, parse_manifest, verify_historical_rows,
)
from .frozen_split_preflight import file_sha256, proposal_fingerprint, read_json, verify_environment, verify_inputs
from .optimization import write_json
from .preprocessing import CATEGORICAL_FEATURES, FEATURE_COLUMNS, PREPARED_FEATURES, prepare_features, transform_target


RUN_DIRECTORY = LOCAL_STORAGE / "phase05b-final"
PROTOCOL = ROOT / "config/final_holdout_phase05b.json"
PROPOSAL = ROOT / "config/final_candidate_environment_proposal_v2.json"
CANDIDATE = ROOT / "config/final_candidate.json"
MODEL_IDS = ("catboost", "global_median", "geographic_median")
MODEL_FILE = "catboost_trial_11.cbm"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def verify_approved_inputs(dataset: Path, archive: Path, review: Path, security: Path, inventory: Path):
    protocol = read_json(PROTOCOL)
    head = subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    expected = {
        dataset: protocol["dataset_sha256"], CANDIDATE: protocol["candidate_sha256"],
        MANIFEST_PATH: protocol["manifest_sha256"], HISTORICAL_ROWS: protocol["historical_split_records_sha256"],
        review: protocol["preflight_review_sha256"],
        **{ROOT / key: value for key, value in protocol["approved_plan_sha256"].items()},
    }
    if head != protocol["head"] or protocol["max_attempts"] != 1:
        raise ValueError("The Git base or single-attempt protocol differs.")
    for path, digest in expected.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen input fingerprint mismatch: {path.name}.")

    blocked, (optimization, prior, candidate, archived) = verify_inputs(archive)
    proposal = read_json(PROPOSAL)
    claimed = proposal.pop("environment_proposal_fingerprint")["sha256"]
    environment = proposal["candidate_environment"]
    if (proposal_fingerprint(proposal) != claimed or claimed != protocol["environment_proposal_fingerprint"]
            or environment["fingerprint_sha256"] != protocol["environment_fingerprint"]
            or proposal["original_final_candidate_sha256"] != protocol["candidate_sha256"]
            or proposal["manifest_sha256"] != protocol["manifest_sha256"]
            or proposal["original_split_id"] != protocol["split_id"]
            or proposal["manifest_derived_split_id"] != protocol["split_id"]
            or proposal["dataset_sha256"] != protocol["dataset_sha256"]
            or environment != blocked["candidate_environment"]
            or not proposal["exact_partition_and_fold_parity"]
            or not proposal["preprocessing_parity"]["passed"]
            or not proposal["model_parity"]["passed"] or not proposal["additional_metric_and_clipping_checks"]["passed"]):
        raise ValueError("The resolved environment proposal does not approve these inputs.")
    if (candidate["candidate_id"] != protocol["candidate_id"] or candidate["source_trial_number"] != 11
            or candidate["family"] != "catboost" or candidate["target_transformation"] != "original"
            or candidate["feature_allowlist"] != list(FEATURE_COLUMNS)
            or candidate["categorical_features"] != list(CATEGORICAL_FEATURES)
            or candidate["prediction_policy"] != prior["prediction_policy"]
            or prior["primary_metric"] != "pooled_oof_mae" or protocol["primary_metric"] != "mae"):
        raise ValueError("Final candidate or evaluation rules differ from the approved contract.")
    sources = proposal["historical_frozen_source_sha256"] | proposal["preflight_source_sha256"]
    for relative, digest in (sources | proposal["configuration_sha256"]).items():
        if file_sha256(ROOT / relative) != digest:
            raise ValueError(f"Approved source or configuration changed: {relative}.")

    launch = verify_environment("candidate", blocked, candidate)
    checks = read_json(local_path(inventory))
    base = Path(sys._base_executable).parent
    if (sys.prefix == sys.base_prefix or checks["environment_fingerprint_sha256"] != protocol["environment_fingerprint"]
            or launch["packages"] != checks["packages"] or launch["python"] != checks["python"]
            or checks["pip_check"] != "No broken requirements found." or not checks["isolated"]
            or checks["wheel_hashes_verified_against_frozen_lock_and_install_receipt"] != len(launch["packages"])
            or checks["installed_record_hashes_rechecked"] != sum(environment["installed_record_hashes_verified"].values())
            or file_sha256(Path(sys._base_executable)) != environment["managed_python_executable_sha256"]
            or file_sha256(base / "python313.dll") != environment["managed_python_dll_sha256"]):
        raise ValueError("The live Python or package audit differs from the approved isolated environment.")
    with ZipFile(review) as bundle:
        if bundle.testzip() is not None or bundle.read(PROPOSAL.relative_to(ROOT).as_posix()) != PROPOSAL.read_bytes():
            raise ValueError("The approved review package does not match the proposal.")
        package_lock = ROOT / ".phase02-local/phase05b/resolved_requirements.txt"
        if (file_sha256(package_lock) != environment["hash_locked_requirements_sha256"]
                or file_sha256(ROOT / "requirements-phase05b-candidate.txt") != environment["candidate_requirements_sha256"]
                or bundle.read("verification/candidate_hash_locked_requirements.txt") != package_lock.read_bytes()):
            raise ValueError("The exact dependency lock differs from the approved environment.")

    risk = read_json(local_path(security))
    if (risk["advisory"] != protocol["pillow_risk_acceptance"]["advisory"] or risk["cve"] != "CVE-2026-137940"
            or risk["installed_version"] != launch["packages"]["pillow"]
            or risk["latest_pypi_version"] != protocol["pillow_risk_acceptance"]["installed_version"]
            or risk["reported_patched_versions"] or risk["material_change"]):
        raise ValueError("The current advisory or release status requires independent review.")

    with ZipFile(archive) as bundle:
        phase04 = bundle.read("results/phase04_benchmark_results.json")
    if sha256(phase04).hexdigest() != optimization["phase04_results_sha256"]:
        raise ValueError("The approved development baseline record has changed.")
    baseline_oof = {item["id"]: item["pooled"] for item in json.loads(phase04)["ranking"]}
    reference = next(item for item in archived["comparison"] if item["id"] == candidate["candidate_id"])
    if reference["pooled"] != candidate["development_oof"] or reference["oof_rows"] != protocol["partitions"]["development"][0]:
        raise ValueError("Approved candidate OOF reference differs from its historical record.")
    oof = dict(zip(MODEL_IDS, (reference["pooled"], *(baseline_oof[key] for key in protocol["baseline_ids"])), strict=True))
    return protocol, candidate, prior, oof, checks, risk


def verified_partitions(dataset: Path, protocol: dict):
    frame = _prepared_data(dataset)
    manifest = MANIFEST_PATH.read_bytes()
    if sha256(manifest).hexdigest() != protocol["manifest_sha256"]:
        raise ValueError("The frozen manifest changed after verification.")
    split = parse_manifest(manifest, frame["group_id"], dataset_sha256=protocol["dataset_sha256"],
                           expected_split_id=protocol["split_id"])
    receipt = verify_historical_rows(frame, split, HISTORICAL_ROWS)
    development = _development(frame, split, protocol["dataset_sha256"], include_modeling=False)
    partitions = {key: list(value) for key, value in development.partitions.items()}
    if (len(frame) != protocol["total_rows"] or frame["group_id"].nunique() != protocol["total_groups"]
            or partitions != protocol["partitions"]):
        raise ValueError("The approved analysis population or partition support changed.")
    receipt.update({"split_id": split.split_id, "partition_support": partitions, "group_overlap": 0,
                    "total_groups": int(frame["group_id"].nunique()), "fold_support": development.fold_support})
    return frame, split.assignment["partition"].eq("holdout"), receipt


def claim_run(directory: Path, inputs: dict) -> dict:
    """Create the fixed attempt record atomically; even an interrupted claim remains used."""
    directory.mkdir(parents=True, exist_ok=True)
    record = {"run_id": "phase05b-" + uuid4().hex, "claimed_utc": utc_now(), "inputs": inputs}
    write_json(directory / "run_claim.json", record)
    return record


def record_event(directory: Path, stage: str, **details) -> None:
    with (directory / "events.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"utc": utc_now(), "stage": stage, **details}, allow_nan=False) + "\n")


def vector_sha256(values) -> str:
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def freeze_predictions(path: Path, export_index: pd.Series, forecasts: pd.DataFrame) -> dict:
    if (tuple(forecasts.columns) != MODEL_IDS or forecasts.empty or not forecasts.index.is_unique
            or not export_index.index.equals(forecasts.index) or not export_index.is_unique):
        raise ValueError("Prediction frame and original export indexes must align uniquely.")
    payload = {"prepared_index": forecasts.index.to_numpy(dtype=np.int64),
               "export_index": export_index.to_numpy(dtype=np.int64),
               **{key: original_predictions(forecasts[key]) for key in MODEL_IDS}}
    with path.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    return {"rows": len(forecasts), "file_sha256": file_sha256(path),
            "vector_sha256": {key: vector_sha256(array) for key, array in payload.items()},
            "negative_count_before_clipping": {key: int(np.count_nonzero(payload[key] < 0)) for key in MODEL_IDS}}


def read_frozen_predictions(path: Path, receipt: dict, expected_export_index: pd.Series) -> pd.DataFrame:
    if file_sha256(path) != receipt["file_sha256"]:
        raise ValueError("Frozen holdout prediction file fingerprint changed.")
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) != {"prepared_index", "export_index", *MODEL_IDS}:
            raise ValueError("Unexpected frozen prediction schema.")
        if (any(vector_sha256(payload[key]) != receipt["vector_sha256"][key] for key in payload.files)
                or len(expected_export_index) != receipt["rows"]
                or not np.array_equal(payload["prepared_index"], expected_export_index.index)
                or not np.array_equal(payload["export_index"], expected_export_index.to_numpy())):
            raise ValueError("Frozen holdout vectors no longer align with the verified records.")
        return pd.DataFrame({key: original_predictions(payload[key]) for key in MODEL_IDS},
                            index=expected_export_index.index)


def persist_and_check_model(model, path: Path, prepared_development: pd.DataFrame, threads: int):
    if path.exists():
        raise FileExistsError("A native artifact already exists for this run.")
    rows = np.linspace(0, len(prepared_development) - 1, min(32, len(prepared_development)), dtype=int)
    sample = prepared_development.iloc[rows]
    expected = original_predictions(model.predict(sample, thread_count=threads))
    model.save_model(path, format="cbm")
    loaded = CatBoostRegressor()
    loaded.load_model(path, format="cbm")
    actual = original_predictions(loaded.predict(sample, thread_count=threads))
    if (not np.array_equal(expected, actual) or loaded.feature_names_ != model.feature_names_
            or loaded.get_cat_feature_indices() != model.get_cat_feature_indices()):
        raise ValueError("Native CatBoost serialization changed predictions or its feature contract.")
    return loaded, {"sample_rows": len(sample), "positions_sha256": vector_sha256(rows.astype(np.int64)),
                    "before_prediction_sha256": vector_sha256(expected), "after_prediction_sha256": vector_sha256(actual),
                    "exact_prediction_parity": True, "max_absolute_difference": 0.0}


def holdout_segments(prepared_holdout: pd.DataFrame, prepared_development: pd.DataFrame,
                     target: pd.Series, groups: pd.Series, bands: dict) -> pd.DataFrame:
    if not prepared_holdout.index.equals(target.index) or not target.index.equals(groups.index):
        raise ValueError("Holdout segments require aligned features, targets and groups.")
    sizes = groups.map(groups.value_counts())
    large = bands["large_profile_min_rows"]
    unseen = mark_unseen_locations(prepared_development, prepared_holdout)
    metadata = pd.DataFrame({
        "group_id": groups, "city": prepared_holdout["city"], "property_type": prepared_holdout["property_type"],
        "price_band": pd.cut(target, [0, *bands["price_band_upper_edges"], np.inf]),
        "area_band": pd.cut(prepared_holdout["Area_in_Marla"], [0, *bands["area_band_upper_edges"], np.inf]),
        "city_location_seen": unseen.map({False: "seen", True: "unseen"}),
        "profile_size": np.select([sizes.eq(1), sizes.lt(large)], ["1 row", f"2–{large - 1} rows"], default=f"{large}+ rows"),
    }, index=target.index)
    if metadata.isna().any().any():
        raise ValueError("At least one holdout row lacks a frozen segment assignment.")
    return metadata


def evaluate_predictions(actual: pd.Series, forecasts: pd.DataFrame, metadata: pd.DataFrame) -> tuple[dict, list]:
    if (not actual.index.is_unique or not actual.index.equals(forecasts.index)
            or not metadata.index.equals(actual.index) or tuple(forecasts.columns) != MODEL_IDS):
        raise ValueError("Frozen predictions, targets and segment metadata must share exactly the same row order.")
    non_estimable = {
        (dimension, str(value)) for dimension in metadata.columns.drop("group_id")
        for value, count in actual.groupby(metadata[dimension], observed=True).nunique().items() if count <= 1
    }
    metrics, segments = {}, []
    for key in MODEL_IDS:
        metrics[key] = prediction_metrics(actual, forecasts[key])
        if actual.nunique() <= 1:
            metrics[key]["r2"] = None
        for row in segment_metrics(metadata, actual, forecasts[key]):
            if (row["dimension"], row["segment"]) in non_estimable:
                row["r2"] = None
            segments.append({"model": key, **row})
    return metrics, segments


def evaluate_once(directory: Path, frame: pd.DataFrame, is_holdout: pd.Series, run: dict,
                  protocol: dict, candidate: dict, prior: dict, oof: dict, partition_receipt: dict) -> None:
    parameters = candidate["effective_hyperparameters"]
    threads = parameters["thread_count"]
    train = prepare_features(frame.loc[~is_holdout, list(FEATURE_COLUMNS)])
    y_train = pd.Series(transform_target(frame.loc[~is_holdout, "price"]), index=train.index)
    train_groups = frame.loc[~is_holdout, "group_id"]
    geographic = next(item for item in prior["experiments"] if item["id"] == protocol["baseline_ids"][1])
    model = build_model("catboost", parameters)
    started = perf_counter()
    with threadpool_limits(limits=prior["resources"]["blas_threads"], user_api="blas"):
        model.fit(train, y_train.to_numpy())
        fit_seconds = perf_counter() - started
        record_event(directory, "fitted_on_development", training_rows=len(train), fit_seconds=fit_seconds)
        path = directory / MODEL_FILE
        loaded, serialization = persist_and_check_model(model, path, train, threads)
        if tuple(loaded.feature_names_) != PREPARED_FEATURES:
            raise ValueError("Native model feature order differs from the frozen representation.")
        write_json(directory / "artifact_metadata.json", {
            "run_id": run["run_id"], "filename": MODEL_FILE, "format": "cbm", "sha256": file_sha256(path),
            "bytes": path.stat().st_size, "catboost_version": version("catboost"),
            "candidate_sha256": protocol["candidate_sha256"], "candidate_id": candidate["candidate_id"],
            "environment_fingerprint": protocol["environment_fingerprint"], "split_id": protocol["split_id"],
            "training_rows": len(train), "training_groups": int(train_groups.nunique()),
            "raw_feature_order": list(FEATURE_COLUMNS), "model_feature_order": loaded.feature_names_,
            "categorical_features": list(CATEGORICAL_FEATURES), "effective_hyperparameters": parameters,
            "target_transformation": "original", "prediction_policy": candidate["prediction_policy"],
            "serialization": serialization,
        })
        tables, fallback = fit_geographic_medians(train, y_train, train_groups, **geographic["params"])
        holdout = prepare_features(frame.loc[is_holdout, list(FEATURE_COLUMNS)])
        geographic_prices, fallback_support = predict_geographic_medians(holdout, tables, fallback)
        forecasts = pd.DataFrame({
            "catboost": loaded.predict(holdout, thread_count=threads),
            "global_median": global_median(y_train, len(holdout)),
            "geographic_median": geographic_prices,
        }, index=holdout.index)
    export = frame.loc[is_holdout, SOURCE_INDEX]
    prediction_path = directory / "holdout_predictions.npz"
    frozen = freeze_predictions(prediction_path, export, forecasts)
    write_json(directory / "prediction_freeze.json", {"run_id": run["run_id"], "frozen_utc": utc_now(), **frozen})
    record_event(directory, "all_predictions_frozen", file_sha256=frozen["file_sha256"])

    forecasts = read_frozen_predictions(prediction_path, frozen, export)
    record_event(directory, "holdout_targets_released_for_metrics")
    actual = pd.Series(transform_target(frame.loc[is_holdout, "price"]), index=holdout.index)
    metadata = holdout_segments(holdout, train, actual, frame.loc[is_holdout, "group_id"], prior["diagnostics"])
    metrics, segments = evaluate_predictions(actual, forecasts, metadata)
    room_rows = int(metadata["property_type"].eq("room").sum())
    if room_rows:
        raise ValueError("Unexpected Room coverage in the approved holdout.")
    improvement = {key: 100 * (metrics[key]["mae"] - metrics["catboost"]["mae"]) / metrics[key]["mae"]
                   if metrics[key]["mae"] else None for key in MODEL_IDS[1:]}
    gap = {key: {"mae_change": metrics[key]["mae"] - oof[key]["mae"],
                 "mae_change_percent": 100 * (metrics[key]["mae"] / oof[key]["mae"] - 1),
                 "rmse_change": metrics[key]["rmse"] - oof[key]["rmse"],
                 "r2_change": metrics[key]["r2"] - oof[key]["r2"]} for key in MODEL_IDS}
    write_json(directory / "segment_metrics.json", {"run_id": run["run_id"], "rows": segments})
    write_json(directory / "evaluation.json", {
        "status": "completed", "run_id": run["run_id"], "partition_verification": partition_receipt,
        "primary_metric": "mae", "signed_error_definition": "actual minus clipped prediction",
        "development_oof": oof, "holdout": metrics, "catboost_mae_improvement_percent": improvement,
        "holdout_vs_development_oof": gap, "geographic_fallback": fallback_support,
        "room_holdout_rows": room_rows, "prediction_freeze_sha256": frozen["file_sha256"],
        "model_artifact_sha256": file_sha256(path),
    })
    record_event(directory, "completed", fit_count=1, holdout_evaluation_count=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "house_prices_2023.csv")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--approved-review", type=Path, required=True)
    parser.add_argument("--security-receipt", type=Path, required=True)
    parser.add_argument("--environment-receipt", type=Path, required=True)
    args = parser.parse_args()
    directory = local_path(RUN_DIRECTORY)
    if (directory / "run_claim.json").exists():
        raise FileExistsError("The authorized holdout attempt was already claimed. Obtain independent review.")
    protocol, candidate, prior, oof, environment, security = verify_approved_inputs(
        args.dataset, args.archive, args.approved_review, args.security_receipt, args.environment_receipt,
    )
    frame, is_holdout, partition_receipt = verified_partitions(args.dataset, protocol)
    run = claim_run(directory, {
        "protocol": protocol, "protocol_sha256": file_sha256(PROTOCOL),
        "evaluation_source_sha256": file_sha256(Path(__file__)), "candidate": candidate,
        "partition_verification": partition_receipt, "environment_integrity": environment, "security": security,
    })
    print(f"Claimed {run['run_id']}", flush=True)
    try:
        evaluate_once(directory, frame, is_holdout, run, protocol, candidate, prior, oof, partition_receipt)
    except (Exception, KeyboardInterrupt) as error:
        record_event(directory, "failed_or_interrupted", error_type=type(error).__name__)
        (directory / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    print(f"Completed {run['run_id']}", flush=True)


if __name__ == "__main__":
    main()
