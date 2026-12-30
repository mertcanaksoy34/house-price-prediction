"""Compare the approved and proposed environments without evaluating the holdout."""

import argparse
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr
from threadpoolctl import threadpool_limits

from .benchmark import ROOT, dense_xgboost, fit_predict_fold, read_protocol, validate_modeling_input
from .data import SOURCE_INDEX, load_house_data, prepare_sales
from .evaluation import assign_oof, complete_oof, prediction_metrics
from .optimization import constructor_parameters, load_optimization_config, validate_frozen_candidate, verify_metrics, write_json
from .preprocessing import FEATURE_COLUMNS, build_preprocessor, inverse_target, prepare_features, transform_target
from .preprocessing_validation import load_verified_development
from .split import CV_FOLDS, build_split


APPROVED_CANDIDATE = "b1cda2f74371062196f375a84532aa84d37ed747346a6d0a34b2d47af371829b"
APPROVED_OPTIMIZATION = "7c27ebbd75ce4047473e27a83b84c9744f0daccf09c8ffa4d25b9fd178374e29"
PREPROCESSING_ATOL = 1e-12
PREPROCESSING_RTOL = 1e-12


def approved_inputs(archive: Path):
    config, digest = load_optimization_config(expected_hash=APPROVED_OPTIMIZATION)
    prior, protocol = read_protocol()
    candidate_payload = (ROOT / "config/final_candidate.json").read_bytes()
    if sha256(candidate_payload).hexdigest() != APPROVED_CANDIDATE or protocol != config["phase04_protocol_sha256"]:
        raise ValueError("Approved candidate or Phase 04 protocol fingerprint differs.")
    candidate = json.loads(candidate_payload)
    validate_frozen_candidate(candidate, config, digest, prior)
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None or bundle.read("config/final_candidate.json") != candidate_payload:
            raise ValueError("The Phase 05A review archive does not contain the approved candidate.")
        benchmark = bundle.read("results/phase04_benchmark_results.json")
        if sha256(benchmark).hexdigest() != config["phase04_results_sha256"]:
            raise ValueError("Archived Phase 04 metrics changed.")
        archived = json.loads(bundle.read("results/optimization_results.json"))
    expected = {"catboost-optimized", "xgboost-optimized", "E08", "E06"}
    records = {row["id"]: row for row in archived["comparison"]}
    if (archived["config_sha256"] != digest or archived["dataset_sha256"] != config["dataset_sha256"]
            or archived["split_id"] != config["split_id"] or set(records) != expected
            or archived["selected_candidate_id"] != candidate["candidate_id"]
            or records["catboost-optimized"]["effective_parameters"] != candidate["effective_hyperparameters"]
            or records["catboost-optimized"]["trial_number"] != 11 or records["xgboost-optimized"]["trial_number"] != 10):
        raise ValueError("Archived experiments do not match the approved four configurations.")
    return config, prior, candidate, archived


def snapshot_split(path: Path, directory: Path, config: dict) -> dict:
    loaded = load_house_data(path)
    if loaded.sha256 != config["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from the approved snapshot.")
    sales = prepare_sales(loaded.frame)
    groups = sales.frame["group_id"]
    split = build_split(groups, loaded.sha256)
    assignment = split.assignment
    dev = assignment["partition"].eq("development")
    dev_groups = set(groups[dev])
    holdout_groups = set(groups[~dev])
    write_json(directory / "split_summary.json", {
        "dataset_sha256": loaded.sha256, "split_id": split.split_id,
        "raw_rows": sales.counts["raw_rows"], "analysis_rows": len(groups), "total_groups": groups.nunique(),
        "development_rows": int(dev.sum()), "holdout_rows": int((~dev).sum()),
        "development_groups": len(dev_groups), "holdout_groups": len(holdout_groups),
        "development_holdout_overlap": len(dev_groups & holdout_groups),
        "folds": [{"fold": fold, "validation_rows": int(assignment["cv_fold"].eq(fold).sum()),
                   "validation_groups": int(groups[assignment["cv_fold"].eq(fold)].nunique())}
                  for fold in range(1, CV_FOLDS + 1)],
        "approved_split_matches": split.split_id == config["split_id"],
    })
    np.savez_compressed(directory / "local_split_rows.npz", export_index=sales.frame[SOURCE_INDEX].to_numpy(),
                        groups=groups.to_numpy(dtype=str), development=dev.to_numpy(dtype=bool),
                        fold=assignment["cv_fold"].fillna(0).to_numpy(dtype=np.int8))
    if split.split_id != config["split_id"] or dev_groups & holdout_groups:
        raise ValueError("The proposed environment differs from the approved group split. Preprocessing stopped.")
    return json.loads((directory / "split_summary.json").read_text(encoding="utf8"))


def _csr_arrays(output: dict, matrix, prefix: str) -> None:
    if not isspmatrix_csr(matrix) or not np.isfinite(matrix.data).all():
        raise ValueError(f"Invalid CSR preprocessing output at {prefix}.")
    matrix.sort_indices()
    output[f"{prefix}_shape"] = np.asarray(matrix.shape, dtype=np.int64)
    output[f"{prefix}_indices"] = matrix.indices
    output[f"{prefix}_indptr"] = matrix.indptr
    output[f"{prefix}_data"] = matrix.data


def _dense_signature(matrix, cap: int) -> dict:
    dense = dense_xgboost(matrix, cap)
    return {"dtype": str(dense.dtype), "shape": list(dense.shape), "bytes": dense.nbytes,
            "sha256": sha256(memoryview(dense).cast("B")).hexdigest(),
            "bath_zero_rows": int(np.count_nonzero(dense[:, 1] == 0)),
            "bedroom_zero_rows": int(np.count_nonzero(dense[:, 2] == 0))}


def _synthetic_preprocessing(cap: int) -> tuple[dict, dict]:
    import xgboost

    columns = list(FEATURE_COLUMNS)
    train = pd.DataFrame([
        ("  HOUSE ", " NORTH CITY ", "Central Park", Decimal("5.0"), 0, 0),
        ("Flat", "South City", "Central Park", Decimal("10"), 2, 3),
        ("House", "North City", "Harbor", Decimal("15"), 3, 4),
    ], columns=columns)
    validation = pd.DataFrame([
        ("house", "North\u00a0City", "NEW LOCATION", Decimal("7"), 0, 0),
        ("New kind", " New city ", "Central Park", Decimal("9"), 0, 2),
    ], columns=columns)
    prepared = prepare_features(validation)
    pipe = build_preprocessor().fit(train)
    output = pipe.transform(validation[columns[::-1]])
    arrays = {"feature_names": pipe.get_feature_names_out().astype(str),
              "target_original": transform_target([Decimal("0.1"), Decimal("9000")]),
              "target_log": transform_target([Decimal("0.1"), Decimal("9000")], log=True),
              "inverse_log": inverse_target([0.0, 1.0, 10.0], log=True)}
    _csr_arrays(arrays, output, "synthetic")
    dense = dense_xgboost(output, cap)
    explicit = xgboost.DMatrix(dense, missing=np.nan, nthread=1).num_nonmissing()
    with_missing = dense.copy()
    with_missing[0, 1] = np.nan
    missing = xgboost.DMatrix(with_missing, missing=np.nan, nthread=1).num_nonmissing()
    if explicit != dense.size or missing != dense.size - 1:
        raise ValueError("XGBoost observed zero and missing sentinel semantics changed.")
    invalid = {}
    for name, value in (("overflow", Decimal("1e999")), ("underflow", Decimal("1e-999")),
                        ("nan", np.nan), ("negative", -1), ("text", "3")):
        try:
            prepare_features(validation.assign(Area_in_Marla=value))
        except ValueError as error:
            invalid[name] = str(error)
        else:
            raise ValueError(f"Invalid synthetic numeric input accepted: {name}.")
    return arrays, {"normalized_features": prepared[list(("property_type","city","city_location"))].values.tolist(),
                    "invalid_cases": invalid, "dense": _dense_signature(output, cap),
                    "observed_count": explicit, "missing_example_observed_count": missing,
                    "prediction_policy": prediction_metrics([3., 4., 5.], [-2., 4., 8.])}


def snapshot_preprocessing(development, directory: Path, config: dict) -> dict:
    X, folds = development.features, development.cv_fold
    prepared = prepare_features(X)
    arrays = {"feature_input_order": np.asarray(X.columns, dtype=str),
              "prepared_order": np.asarray(prepared.columns, dtype=str),
              "prepared_text": prepared[["property_type", "city", "city_location"]].to_numpy(dtype=str),
              "prepared_numeric": prepared[["Area_in_Marla", "baths", "bedrooms"]].to_numpy(dtype=np.float64)}
    cap = config["resources"]["xgboost_max_dense_bytes"]
    summaries = []
    for fold in range(1, CV_FOLDS + 1):
        validation = folds.eq(fold)
        X_train, X_val = X.loc[~validation], X.loc[validation]
        summary = {"fold": fold, "train_rows": len(X_train), "validation_rows": len(X_val)}
        for name, scaled in (("tree", False), ("linear", True)):
            pipe = build_preprocessor(scale_numeric=scaled)
            training = pipe.fit_transform(X_train)
            valid = pipe.transform(X_val)
            prefix = f"fold_{fold}_{name}"
            names = pipe.get_feature_names_out().astype(str)
            arrays[f"{prefix}_feature_names"] = names
            fitted = pipe.named_steps["columns"].named_transformers_
            for i, values in enumerate(fitted["categorical"].categories_):
                arrays[f"{prefix}_vocab_{i}"] = values.astype(str)
            if scaled:
                scaler = fitted["numeric"]
                for attr in ("mean_", "var_", "scale_", "n_samples_seen_"):
                    arrays[f"{prefix}_{attr}"] = np.asarray(getattr(scaler, attr))
            for stage, matrix in (("train", training), ("validation", valid)):
                _csr_arrays(arrays, matrix, f"{prefix}_{stage}")
                if not scaled:
                    summary[stage] = _dense_signature(matrix, cap)
        summaries.append(summary)
        print(f"Preprocessing snapshot fold {fold} complete", flush=True)
    synthetic_arrays, synthetic = _synthetic_preprocessing(cap)
    arrays.update(synthetic_arrays)
    np.savez_compressed(directory / "local_preprocessing_arrays.npz", **arrays)
    report = {"folds": summaries, "synthetic": synthetic, "development_rows": len(X),
              "absolute_tolerance": PREPROCESSING_ATOL, "relative_tolerance": PREPROCESSING_RTOL}
    write_json(directory / "preprocessing_summary.json", report)
    return report


def compare_arrays(old: Path, new: Path, *, atol: float = 0, rtol: float = 0) -> dict:
    differences = []
    equal_arrays = 0
    max_absolute = 0.0
    with np.load(old, allow_pickle=False) as source, np.load(new, allow_pickle=False) as candidate:
        if set(source.files) != set(candidate.files):
            raise ValueError("The old and candidate snapshots have different array keys.")
        for name in sorted(source.files):
            left, right = source[name], candidate[name]
            if left.shape != right.shape or left.dtype != right.dtype:
                differences.append({"field": name, "reason": "shape or dtype", "mismatched_values": None})
                continue
            if np.array_equal(left, right):
                equal_arrays += 1
                continue
            if left.dtype.kind == "f":
                delta = np.abs(left - right)
                max_absolute = max(max_absolute, float(delta.max(initial=0)))
                changed = int((~np.isclose(left, right, atol=atol, rtol=rtol)).sum())
            else:
                changed = int((left != right).sum())
            if changed:
                differences.append({"field": name, "mismatched_values": changed})
    return {"exactly_equal_arrays": equal_arrays, "max_absolute_numeric_difference": max_absolute,
            "differences": differences, "passed": not differences}


def compare_snapshots(old: Path, new: Path, report_path: Path) -> None:
    parts = compare_arrays(old / "local_split_rows.npz", new / "local_split_rows.npz")
    left = json.loads((old / "split_summary.json").read_text(encoding="utf-8"))
    right = json.loads((new / "split_summary.json").read_text(encoding="utf-8"))
    report = {"old_split": left, "candidate_split": right, "full_assignment_parity": parts,
              "split_passed": left == right and right["approved_split_matches"] and parts["passed"]}
    if report["split_passed"]:
        prep = compare_arrays(old / "local_preprocessing_arrays.npz", new / "local_preprocessing_arrays.npz",
                              atol=PREPROCESSING_ATOL, rtol=PREPROCESSING_RTOL)
        before = json.loads((old / "preprocessing_summary.json").read_text(encoding="utf-8"))
        after = json.loads((new / "preprocessing_summary.json").read_text(encoding="utf-8"))
        report.update({"old_preprocessing": before, "candidate_preprocessing": after,
                       "preprocessing_array_parity": prep,
                       "preprocessing_passed": before == after and prep["passed"]})
    write_json(report_path, report)
    if not report.get("preprocessing_passed"):
        raise ValueError("Split or preprocessing parity failed. See the aggregate report.")


def replay_models(development, config: dict, prior: dict, archived: dict, directory: Path) -> dict:
    validate_modeling_input(development)
    if (development.data_sha256 != config["dataset_sha256"] or development.split_id != config["split_id"]
            or len(development.features) != config["development_rows"]):
        raise ValueError("Replay requires the approved development data.")
    X, y, groups, folds = development.features, development.target, development.groups, development.cv_fold
    arrays = {"development_index": X.index.to_numpy(), "fold": folds.to_numpy(dtype=np.int8)}
    rows = []
    with threadpool_limits(limits=config["resources"]["blas_threads"], user_api="blas"):
        for record in archived["comparison"]:
            identifier, family = record["id"], record["family"]
            experiment = {
                "family": family, "target": "original", "threads": config["resources"]["estimator_threads"],
                "params": constructor_parameters(family, record["effective_parameters"]),
            }
            oof = pd.Series(np.nan, index=X.index)
            fold_rows = []
            for fold in range(1, CV_FOLDS + 1):
                valid = folds.eq(fold)
                t_groups, v_groups = set(groups[~valid]), set(groups[valid])
                if t_groups & v_groups:
                    raise ValueError(f"Replay group overlap in fold {fold}.")
                predicted, timing = fit_predict_fold(
                    experiment, X.loc[~valid], y.loc[~valid], groups.loc[~valid], X.loc[valid],
                    config["resources"]["xgboost_max_dense_bytes"],
                )
                assign_oof(oof, X.index[valid], pd.Series(predicted, index=X.index[valid]))
                fold_rows.append({
                    "fold": fold, "train_rows": int((~valid).sum()), "validation_rows": int(valid.sum()),
                    "train_groups": len(t_groups), "validation_groups": len(v_groups), "group_overlap": 0,
                    **prediction_metrics(y.loc[valid], predicted), **timing,
                })
                print(f"{identifier} · fold {fold} replayed", flush=True)
            original = complete_oof(oof, y)
            arrays[identifier] = original
            row = {"id": identifier, "family": family, "oof_rows": len(oof),
                   "pooled": prediction_metrics(y, original), "folds": fold_rows}
            try:
                row["archive_metric_deltas"] = verify_metrics(row, record, prior["metrics"], config)
            except ValueError as error:
                row["archive_mismatch"] = str(error)
            rows.append(row)
    ranking = [r["id"] for r in sorted(rows, key=lambda r: r["pooled"]["mae"])]
    report = {"ranking": ranking, "models": rows, "selected_candidate_id": archived["selected_candidate_id"],
              "records": len(X), "dataset_sha256": development.data_sha256, "split_id": development.split_id}
    np.savez_compressed(directory / "local_oof_predictions.npz", **arrays)
    write_json(directory / "model_replays.json", report)
    return report


def prediction_parity(old: np.ndarray, new: np.ndarray, tolerance: dict) -> dict:
    if old.ndim != 1 or old.shape != new.shape or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("OOF predictions must align and be finite in both environments.")
    delta = np.abs(old - new)
    limits = np.maximum(tolerance["absolute_price_units"],
                        tolerance["relative"] * np.maximum(np.abs(old), np.abs(new)))
    outliers = int(np.count_nonzero(delta > limits))
    clip_changed = int(np.count_nonzero((old < 0) != (new < 0)))
    clipped_delta = np.abs(np.maximum(old, 0) - np.maximum(new, 0))
    prediction_changed = int(np.count_nonzero(old != new))
    return {"rows": len(old), "exactly_equal": len(old) - prediction_changed,
            "different_raw_predictions": prediction_changed,
            "outside_tolerance": outliers, "different_clipping_decision": clip_changed,
            "max_absolute_difference": float(delta.max(initial=0)),
            "max_absolute_difference_after_clipping": float(clipped_delta.max(initial=0)),
            "mean_absolute_difference": float(delta.mean()),
            "p99_absolute_difference": float(np.quantile(delta, .99)),
            "old_negative_count": int(np.count_nonzero(old < 0)),
            "candidate_negative_count": int(np.count_nonzero(new < 0)),
            "passed": outliers == 0 and clip_changed == 0}


def compare_replays(old: Path, new: Path, report_path: Path, config: dict, prior: dict, archived: dict) -> None:
    before = json.loads((old / "model_replays.json").read_text(encoding="utf-8"))
    after = json.loads((new / "model_replays.json").read_text(encoding="utf-8"))
    expected = [entry["id"] for entry in sorted(archived["comparison"], key=lambda row: row["pooled"]["mae"])]
    comparisons = []
    with np.load(old / "local_oof_predictions.npz", allow_pickle=False) as left, \
         np.load(new / "local_oof_predictions.npz", allow_pickle=False) as right:
        for field in ("development_index", "fold"):
            if not np.array_equal(left[field], right[field]):
                raise ValueError(f"Replay comparison index does not align: {field}.")
        candidate_rows = {row["id"]: row for row in after["models"]}
        for original in before["models"]:
            identifier = original["id"]
            current = candidate_rows[identifier]
            delta = None
            error = None
            try:
                delta = verify_metrics(current, original, prior["metrics"], config)
            except ValueError as exc:
                error = str(exc)
            comparisons.append({
                "id": identifier, "metrics_within_tolerance": error is None,
                "metric_deltas": delta, "metric_error": error,
                "old_archive_mismatch": original.get("archive_mismatch"),
                "candidate_archive_mismatch": current.get("archive_mismatch"),
                "predictions": prediction_parity(left[identifier], right[identifier], config["reference_tolerance"]),
                "old_pooled": original["pooled"], "candidate_pooled": current["pooled"],
                "old_folds": original["folds"], "candidate_folds": current["folds"],
            })
    dataset_matches = before["dataset_sha256"] == after["dataset_sha256"] == config["dataset_sha256"]
    split_matches = before["split_id"] == after["split_id"] == config["split_id"]
    ranking_matches = before["ranking"] == after["ranking"] == expected
    match = dataset_matches and split_matches and ranking_matches and all(
        row["metrics_within_tolerance"] and row["predictions"]["passed"]
        and row["old_archive_mismatch"] is None and row["candidate_archive_mismatch"] is None
        for row in comparisons
    )
    write_json(report_path, {
        "dataset_matches": dataset_matches, "split_matches": split_matches,
        "expected_ranking": expected, "old_ranking": before["ranking"], "candidate_ranking": after["ranking"],
        "ranking_matches": ranking_matches, "selected_candidate_id": archived["selected_candidate_id"],
        "tolerances": config["reference_tolerance"],
        "row_tolerance_rule": "abs(delta) <= max(1 price unit, 1e-6 * max(abs(old), abs(candidate)))",
        "models": comparisons, "passed": match,
    })
    if not match:
        raise ValueError("Development model parity failed. See the aggregate report.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("snapshot", "models", "compare-snapshot", "compare-models"))
    parser.add_argument("--dataset", type=Path, default=ROOT / "house_prices_2023.csv")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--environment", choices=("approved", "candidate"))
    args = parser.parse_args()
    config, prior, _, archived = approved_inputs(args.archive)
    work = args.work.resolve()
    if not work.is_relative_to((ROOT / ".phase02-local").resolve()):
        raise ValueError("Local row-level verification must stay in the ignored workspace directory.")
    if args.stage in ("snapshot", "models") and args.environment is None:
        parser.error("snapshot and models require --environment")
    if args.stage == "snapshot":
        directory = work / args.environment
        directory.mkdir(parents=True, exist_ok=False)
        snapshot_split(args.dataset, directory, config)
        development = load_verified_development(args.dataset)
        snapshot_preprocessing(development, directory, config)
        package_versions = {dist.metadata["Name"]: dist.version for dist in distributions()}
        write_json(directory / "inventory.json", {"python": platform.python_version(),
                   "platform": platform.platform(), "machine": platform.machine(),
                   "packages": package_versions})
    elif args.stage == "models":
        directory = work / args.environment
        if args.environment == "candidate" and not json.loads(
            (work / "split_preprocessing_parity.json").read_text(encoding="utf-8")
        ).get("preprocessing_passed"):
            raise ValueError("Candidate model replay is gated on split and preprocessing parity.")
        if (directory / "model_replays.json").exists():
            raise FileExistsError("A replay already exists in this environment directory.")
        development = load_verified_development(args.dataset, include_modeling=True)
        replay_models(development, config, prior, archived, directory)
    elif args.stage == "compare-snapshot":
        compare_snapshots(work / "approved", work / "candidate", work / "split_preprocessing_parity.json")
    else:
        compare_replays(work / "approved", work / "candidate", work / "model_parity.json", config, prior, archived)


if __name__ == "__main__":
    main()
