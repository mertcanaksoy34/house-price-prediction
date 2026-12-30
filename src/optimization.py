"""Run the frozen development-only Phase 05A studies."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import distributions
import json
from math import isclose
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .benchmark import (
    ROOT, build_model, dense_xgboost, diagnostic_segments, fit_predict_fold,
    read_protocol, run_benchmark, validate_modeling_input,
)
from .evaluation import assign_oof, complete_oof, prediction_metrics, segment_metrics
from .preprocessing import (
    CATEGORICAL_FEATURES, FEATURE_COLUMNS, build_preprocessor, prepare_features,
)
from .preprocessing_validation import load_verified_development
from .split import CV_FOLDS, SEED


CONFIG_PATH = ROOT / "config" / "optimization_phase05.json"
CANDIDATE_PATH = ROOT / "config" / "final_candidate.json"
CODE_PATHS = (
    "src/optimization.py", "src/benchmark.py", "src/evaluation.py", "src/data.py",
    "src/preprocessing_validation.py", "src/preprocessing.py", "src/split.py",
)


def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")


def load_optimization_config(path: Path = CONFIG_PATH, expected_hash: str | None = None) -> tuple[dict, str]:
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("The optimization configuration fingerprint differs from the frozen run.")
    config = json.loads(payload)
    if (set(config["families"]) != {"catboost", "xgboost"}
            or any(spec["trials"] != 12 for spec in config["families"].values())
            or config["target"] != "original" or config["objective"] != "pooled_oof_mae"
            or config["direction"] != "minimize" or config["folds"] != CV_FOLDS
            or config["random_seed"] != SEED or config["n_jobs"] != 1
            or config["pruner"] != "NopPruner" or config["sampler"]["name"] != "TPESampler"
            or config["sampler"]["seed"] != SEED):
        raise ValueError("Configuration does not match the approved Phase 05A study design.")
    return config, digest


def load_inputs(config: dict, reference_path: Path, dataset: Path):
    previous, previous_hash = read_protocol()
    if (previous_hash != config["phase04_protocol_sha256"]
            or fingerprint(reference_path) != config["phase04_results_sha256"]):
        raise ValueError("Phase 04 configuration or results fingerprint mismatch.")
    archived = json.loads(reference_path.read_text(encoding="utf-8"))
    if (archived["protocol_sha256"] != previous_hash or previous["prediction_policy"] != config["prediction_policy"]
            or previous["resources"]["xgboost_max_dense_bytes"] != config["resources"]["xgboost_max_dense_bytes"]):
        raise ValueError("The approved reference and optimization policies differ.")
    development = load_verified_development(dataset, include_modeling=True)
    validate_development(development, config)
    return development, previous, archived


def validate_development(development, config: dict) -> None:
    validate_modeling_input(development)
    if (development.data_sha256 != config["dataset_sha256"] or development.split_id != config["split_id"]
            or len(development.features) != config["development_rows"]):
        raise ValueError("Results require the frozen dataset, development size and split.")


def within_tolerance(actual: float, expected: float, config: dict, *, dimensionless: bool = False) -> bool:
    tolerance = config["reference_tolerance"]
    absolute = tolerance["absolute_dimensionless" if dimensionless else "absolute_price_units"]
    return isclose(actual, expected, rel_tol=tolerance["relative"], abs_tol=absolute)


def verify_metrics(actual: dict, expected: dict, metrics: list[str], config: dict) -> dict:
    if actual["oof_rows"] != expected["oof_rows"] or len(actual["folds"]) != CV_FOLDS:
        raise ValueError(f'{actual["id"]} has a different OOF or fold count.')
    differences = {}
    for label, left, right in [
        ("pooled", actual["pooled"], expected["pooled"]),
        *((str(a["fold"]), a, b) for a, b in zip(actual["folds"], expected["folds"], strict=True)),
    ]:
        if label != "pooled" and any(left[key] != right[key] for key in
                                   ("fold", "train_rows", "validation_rows", "train_groups", "validation_groups",
                                    "group_overlap")):
            raise ValueError(f"Fold membership support mismatch for {actual['id']}, fold {label}.")
        differences[label] = {}
        for metric in metrics:
            if not within_tolerance(left[metric], right[metric], config, dimensionless=metric in {"r2", "log_rmse"}):
                raise ValueError(f"{actual['id']} {label} {metric} differs: {left[metric]} vs {right[metric]}.")
            differences[label][metric] = left[metric] - right[metric]
    return differences


def reproduce_references(development, previous: dict, archived: dict, config: dict) -> dict:
    experiments = {entry["id"]: entry for entry in previous["experiments"]}
    refs = [experiments[spec["reference"]] for spec in config["families"].values()]
    measured = run_benchmark(development, {**previous, "experiments": refs}, config["phase04_protocol_sha256"])
    approved = {row["id"]: row for row in archived["ranking"]}
    comparison = {}
    for row in measured["ranking"]:
        comparison[row["id"]] = verify_metrics(row, approved[row["id"]], previous["metrics"], config)
    return {"verified": True, "metrics": comparison, "report": measured}


@dataclass(frozen=True)
class CachedFold:
    train_index: pd.Index
    validation_index: pd.Index
    training: object
    validation: object


def _matrix_bytes(matrix) -> int:
    if isinstance(matrix, pd.DataFrame):
        return int(matrix.memory_usage(index=False, deep=True).sum())
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _cache_size(total: int, training, validation, max_bytes: int) -> int:
    total += _matrix_bytes(training) + _matrix_bytes(validation)
    if total > max_bytes:
        raise MemoryError(f"Fold cache size {total} exceeds the {max_bytes}-byte budget.")
    return total


def build_fold_cache(development, family: str, max_bytes: int) -> tuple[dict[int, CachedFold], int]:
    """Reuse fold-local features, with no fitted transform or labels in the cache."""
    validate_modeling_input(development)
    features, folds = development.features, development.cv_fold
    cache = {}
    size = 0
    for fold in range(1, CV_FOLDS + 1):
        validation = folds.eq(fold)
        X_train, X_val = features.loc[~validation], features.loc[validation]
        if family == "catboost":
            training, valid = prepare_features(X_train), prepare_features(X_val)
        elif family == "xgboost":
            preprocessor = build_preprocessor(scale_numeric=False)
            training = preprocessor.fit_transform(X_train)
            valid = preprocessor.transform(X_val)
            if training.shape[1] != valid.shape[1] or not np.isfinite(training.data).all() or not np.isfinite(valid.data).all():
                raise ValueError(f"Invalid sparse feature cache for fold {fold}.")
        else:
            raise ValueError(f"Unknown optimization family: {family}.")
        size = _cache_size(size, training, valid, max_bytes)
        cache[fold] = CachedFold(X_train.index, X_val.index, training, valid)
    return cache, size


def merge_parameters(spec: dict, sampled: dict) -> dict:
    if set(sampled) != set(spec["search"]) or sampled.keys() & spec["fixed"].keys():
        raise ValueError("Sampled parameters do not match the disjoint frozen search space.")
    for name, limits in spec["search"].items():
        value = sampled[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not limits["low"] <= value <= limits["high"]:
            raise ValueError(f"Out-of-range value for {name}.")
        if limits["type"] == "int" and (type(value) is not int or (value - limits["low"]) % limits["step"]):
            raise ValueError(f"Invalid integer step for {name}.")
    return {**spec["fixed"], **sampled}


def sample_parameters(trial, spec: dict) -> dict:
    sampled = {}
    for name, limits in spec["search"].items():
        low, high = limits["low"], limits["high"]
        if limits["type"] == "int":
            sampled[name] = trial.suggest_int(name, low, high, step=limits["step"])
        else:
            sampled[name] = trial.suggest_float(name, low, high, log=limits["log"])
    return sampled


def constructor_parameters(family: str, effective: dict) -> dict:
    params = effective.copy()
    if family == "xgboost" and params.pop("missing") != "NaN":
        raise ValueError("XGBoost requires the approved NaN missing sentinel.")
    return params


def _fit_cached(family: str, effective: dict, cached: CachedFold, y_train: pd.Series,
                max_dense_bytes: int) -> tuple[np.ndarray, dict]:
    started = perf_counter()
    model = build_model(family, constructor_parameters(family, effective))
    timing = {}
    if family == "xgboost":
        train = dense_xgboost(cached.training, max_dense_bytes)
        timing["training_dense_bytes"] = train.nbytes
        model.fit(train, y_train.to_numpy(dtype="float64"))
        del train
        fitted = perf_counter()
        validation = dense_xgboost(cached.validation, max_dense_bytes)
        timing["validation_dense_bytes"] = validation.nbytes
        predicted = model.predict(validation)
    else:
        model.fit(cached.training, y_train.to_numpy(dtype="float64"))
        fitted = perf_counter()
        predicted = model.predict(cached.validation, thread_count=effective["thread_count"])
    return predicted, {**timing, "training_seconds": fitted - started,
                       "prediction_seconds": perf_counter() - fitted}


def complete_fold_metrics(oof: pd.Series, y: pd.Series, fold_results: list[dict]) -> dict:
    if ([row["fold"] for row in fold_results] != list(range(1, CV_FOLDS + 1))
            or sum(row["validation_rows"] for row in fold_results) != len(y)):
        raise ValueError("A trial must complete all five development folds.")
    return prediction_metrics(y, complete_oof(oof, y))


def constant_segment_r2(metadata: pd.DataFrame, y: pd.Series, rows: list[dict]) -> list[dict]:
    distinct = {}
    for column in metadata.columns.drop("group_id"):
        counts = y.groupby(metadata[column], observed=True).nunique()
        distinct[column] = {str(label): int(count) for label, count in counts.items()}
    return [{**row, "r2": (None if distinct[row["dimension"]][row["segment"]] < 2 else row["r2"])}
            for row in rows]


def evaluate(development, family: str, effective: dict, identifier: str, config: dict, *,
             cache: dict[int, CachedFold] | None = None, metadata: pd.DataFrame | None = None,
             fold_results: list[dict] | None = None) -> dict:
    X, y, groups, folds = development.features, development.target, development.groups, development.cv_fold
    oof = pd.Series(np.nan, index=X.index)
    fold_results = [] if fold_results is None else fold_results
    cap = config["resources"]["xgboost_max_dense_bytes"]
    for fold in range(1, CV_FOLDS + 1):
        valid = folds.eq(fold)
        X_train, X_val, y_train = X.loc[~valid], X.loc[valid], y.loc[~valid]
        train_groups, validation_groups = groups.loc[~valid], groups.loc[valid]
        if set(train_groups) & set(validation_groups):
            raise ValueError(f"Training and validation groups overlap in fold {fold}.")
        if cache is not None:
            cached = cache[fold]
            if not cached.train_index.equals(X_train.index) or not cached.validation_index.equals(X_val.index):
                raise ValueError(f"Cached feature rows do not match fold {fold}.")
            predicted, timing = _fit_cached(family, effective, cached, y_train, cap)
        else:
            experiment = {"family": family, "target": "original", "threads": config["resources"]["estimator_threads"],
                          "params": constructor_parameters(family, effective)}
            predicted, timing = fit_predict_fold(experiment, X_train, y_train, train_groups, X_val, cap)
        assign_oof(oof, X_val.index, pd.Series(predicted, index=X_val.index))
        fold_results.append({
            "fold": fold, "train_rows": len(train_groups), "validation_rows": len(validation_groups),
            "train_groups": int(train_groups.nunique()), "validation_groups": int(validation_groups.nunique()),
            "group_overlap": 0, **prediction_metrics(y.loc[valid], predicted), **timing,
        })
        print(f"  {identifier} fold {fold}: {len(X_val):,} OOF rows, fit {timing['training_seconds']:.2f}s",
              flush=True)
    pooled = complete_fold_metrics(oof, y, fold_results)
    output = {
        "id": identifier, "family": family, "oof_rows": len(oof), "pooled": pooled, "folds": fold_results,
        "fold_mae_std": float(np.std([entry["mae"] for entry in fold_results], ddof=1)),
        "training_seconds": sum(row["training_seconds"] for row in fold_results),
        "prediction_seconds": sum(row["prediction_seconds"] for row in fold_results),
    }
    if metadata is not None:
        output["segments"] = constant_segment_r2(metadata, y, segment_metrics(metadata, y, oof))
    return output


def verify_trial(record: dict, config: dict) -> None:
    if record["state"] != "COMPLETE" or record["error"] is not None or record["result"] is None:
        raise ValueError("Only a completed trial can supply an optimized candidate.")
    result = record["result"]
    if (result["oof_rows"] != config["development_rows"]
            or [fold["fold"] for fold in result["folds"]] != list(range(1, CV_FOLDS + 1))
            or sum(fold["validation_rows"] for fold in result["folds"]) != result["oof_rows"]
            or any(fold["group_overlap"] for fold in result["folds"])):
        raise ValueError("Optimized candidates require full, disjoint OOF coverage.")
    pooled_from_folds = sum(fold["mae"] * fold["validation_rows"] for fold in result["folds"]) / result["oof_rows"]
    if record["objective"] != result["pooled"]["mae"] or not isclose(record["objective"], pooled_from_folds, rel_tol=1e-12):
        raise ValueError("The recorded objective differs from pooled OOF MAE.")


def optimize_family(development, family: str, config: dict, work: Path) -> dict:
    import optuna

    spec = config["families"][family]
    started = perf_counter()
    cache, size = build_fold_cache(development, family, config["resources"]["fold_cache_max_bytes"])
    cache_seconds = perf_counter() - started
    sampler = optuna.samplers.TPESampler(seed=config["sampler"]["seed"],
                                        n_startup_trials=config["sampler"]["n_startup_trials"])
    study = optuna.create_study(direction=config["direction"], sampler=sampler,
                                pruner=optuna.pruners.NopPruner(), study_name=family)
    history = []
    search_started = perf_counter()
    with (work / f"{family}_trials.jsonl").open("x", encoding="utf-8") as journal:
        for _ in range(spec["trials"]):
            trial = study.ask()
            print(f"{family} trial {trial.number + 1}/{spec['trials']}", flush=True)
            sampled = sample_parameters(trial, spec)
            effective = merge_parameters(spec, sampled)
            identifier = f"{family}-trial-{trial.number}"
            fold_rows = []
            result = error = None
            trial_started = perf_counter()
            try:
                result = evaluate(development, family, effective, identifier, config,
                                  cache=cache, fold_results=fold_rows)
            except (ValueError, RuntimeError, MemoryError, FloatingPointError) as failure:
                error = f"{type(failure).__name__}: {failure}"
            objective = None if result is None else result["pooled"]["mae"]
            frozen = (study.tell(trial, state=optuna.trial.TrialState.FAIL) if result is None
                      else study.tell(trial, objective))
            record = {
                "number": trial.number, "state": frozen.state.name, "sampled": sampled,
                "fixed": spec["fixed"], "effective_parameters": effective,
                "objective": objective, "result": result, "folds_completed": len(fold_rows),
                "partial_folds": fold_rows if result is None else [], "error": error,
                "elapsed_seconds": perf_counter() - trial_started,
            }
            if result is not None:
                verify_trial(record, config)
            json.dump(record, journal, allow_nan=False)
            journal.write("\n")
            journal.flush()
            history.append(record)
            print(f"  {identifier} {frozen.state.name}: {objective if error is None else error}", flush=True)

    search_seconds = perf_counter() - search_started
    states = {name: sum(record["state"] == name for record in history) for name in ("COMPLETE", "FAIL", "PRUNED")}
    if not states["COMPLETE"]:
        raise RuntimeError(f"{family} completed no valid trials. See the local trial journal.")
    winner = history[study.best_trial.number]
    verify_trial(winner, config)
    importances, importance_error = {}, None
    try:
        importances = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=SEED)
        )
        if not all(np.isfinite(value) for value in importances.values()):
            importances, importance_error = {}, "Nonfinite importance estimates."
    except (ValueError, RuntimeError) as error:
        importance_error = str(error)
    return {"family": family, "trials": history, "states": states, "best_trial": winner["number"],
            "cache_bytes": size, "cache_seconds": cache_seconds, "search_seconds": search_seconds,
            "parameter_importance": importances, "importance_note": importance_error}


def select_candidate(candidates: list[dict], config: dict) -> tuple[dict, list[str]]:
    minimum = min(row["pooled"]["mae"] for row in candidates)
    equivalent = [row for row in candidates if within_tolerance(row["pooled"]["mae"], minimum, config)]

    def complexity(row):
        params = row["effective_parameters"]
        native = row["family"] == "catboost"
        capacity = (params["iterations"] * 2 ** params["depth"] if native
                    else params["n_estimators"] * 2 ** params["max_depth"])
        return not native, capacity, row["kind"] != "original", row["id"]

    return min(equivalent, key=complexity), [row["id"] for row in equivalent]


def freeze_candidate(winner: dict, equivalent: list[str], config: dict, digest: str, environment: dict) -> dict:
    family = winner["family"]
    dependency = "catboost" if family == "catboost" else "xgboost-cpu"
    spec = config["families"][family]
    return {
        "candidate_version": "phase05a-v1", "candidate_id": winner["id"], "kind": winner["kind"],
        "family": family, "source_trial_number": winner.get("trial_number"),
        "effective_hyperparameters": winner["effective_parameters"], "random_seed": config["random_seed"],
        "model_library": dependency, "model_library_version": environment["packages"][dependency],
        "representation": spec["representation"], "feature_allowlist": list(FEATURE_COLUMNS),
        "categorical_features": list(CATEGORICAL_FEATURES), "target_transformation": "original",
        "prediction_policy": config["prediction_policy"], "dataset_sha256": config["dataset_sha256"],
        "split_id": config["split_id"], "optimization_config_sha256": digest,
        "source_sha256": {name: fingerprint(ROOT / name) for name in CODE_PATHS},
        "training_environment": environment, "development_oof": winner["pooled"],
        "selection_rationale": {
            "rule": config["selection"], "candidates_within_tolerance": equivalent,
            "basis": "Development-only pooled OOF MAE on the five fixed folds.",
        },
    }


def validate_frozen_candidate(candidate: dict, config: dict, digest: str, previous: dict) -> None:
    family = candidate["family"]
    if (candidate["dataset_sha256"] != config["dataset_sha256"] or candidate["split_id"] != config["split_id"]
            or candidate["optimization_config_sha256"] != digest or candidate["target_transformation"] != "original"
            or candidate["random_seed"] != config["random_seed"]
            or candidate["prediction_policy"] != config["prediction_policy"]
            or candidate["feature_allowlist"] != list(FEATURE_COLUMNS)
            or candidate["categorical_features"] != list(CATEGORICAL_FEATURES)):
        raise ValueError("Frozen candidate does not match the approved modeling contract.")
    if candidate["source_sha256"] != {name: fingerprint(ROOT / name) for name in CODE_PATHS}:
        raise ValueError("Frozen candidate source fingerprints no longer match.")
    effective = candidate["effective_hyperparameters"]
    spec = config["families"][family]
    if candidate["kind"] == "optimized":
        sampled = {name: effective[name] for name in spec["search"]}
        if effective != merge_parameters(spec, sampled):
            raise ValueError("Frozen optimized parameters do not match the complete configuration.")
    elif candidate["kind"] == "original":
        original = next(row["params"] for row in previous["experiments"] if row["id"] == spec["reference"])
        if effective != {**original, **({"missing": "NaN"} if family == "xgboost" else {})}:
            raise ValueError("Frozen original parameters differ from the approved Phase 04 configuration.")
    else:
        raise ValueError("Unknown final candidate origin.")


def run_optimization(development, previous: dict, archived: dict, references: dict,
                     config: dict, digest: str, work: Path, candidate_path: Path = CANDIDATE_PATH) -> dict:
    validate_development(development, config)
    if (references["config_sha256"] != digest or not references["verified"]
            or references["report"]["split_id"] != config["split_id"]
            or references["report"]["data_sha256"] != config["dataset_sha256"]):
        raise ValueError("The exact configuration must pass the Phase 04 reference gate first.")
    approved = {row["id"]: row for row in archived["ranking"]}
    expected_references = {spec["reference"] for spec in config["families"].values()}
    if {row["id"] for row in references["report"]["ranking"]} != expected_references:
        raise ValueError("Both and only the frozen reference configurations must be reproduced.")
    for row in references["report"]["ranking"]:
        verify_metrics(row, approved[row["id"]], previous["metrics"], config)
    if candidate_path.exists() or any((work / f"{family}_trials.jsonl").exists() for family in config["families"]):
        raise FileExistsError("Phase 05A output already exists. This runner will not restart or extend a study.")

    metadata = diagnostic_segments(development, previous["diagnostics"])
    experiments = {row["id"]: row for row in previous["experiments"]}
    ref_rows = {row["id"]: row for row in references["report"]["ranking"]}
    studies, candidates = {}, []
    started = perf_counter()
    with threadpool_limits(limits=config["resources"]["blas_threads"], user_api="blas"):
        for family, spec in config["families"].items():
            original_id = spec["reference"]
            original_params = {**experiments[original_id]["params"], **({"missing": "NaN"} if family == "xgboost" else {})}
            original = {**ref_rows[original_id], "kind": "original", "effective_parameters": original_params}
            original["segments"] = constant_segment_r2(metadata, development.target, original["segments"])
            candidates.append(original)
            study = optimize_family(development, family, config, work)
            studies[family] = study
            winner = study["trials"][study["best_trial"]]
            print(f"Independent verification of {family} trial {winner['number']}", flush=True)
            optimized = evaluate(development, family, winner["effective_parameters"], f"{family}-optimized",
                                 config, metadata=metadata)
            study["independent_verification"] = verify_metrics(optimized, winner["result"], previous["metrics"], config)
            optimized.update(kind="optimized", trial_number=winner["number"],
                             effective_parameters=winner["effective_parameters"])
            candidates.append(optimized)
    selected, equivalent = select_candidate(candidates, config)
    environment = {"python": platform.python_version(),
                   "packages": {dist.metadata["Name"]: dist.version for dist in distributions()}}
    candidate = freeze_candidate(selected, equivalent, config, digest, environment)
    validate_frozen_candidate(candidate, config, digest, previous)
    baseline_rows = [{**approved[key], "segments": constant_segment_r2(
        metadata, development.target, approved[key]["segments"])} for key in ("E01", "E02")]
    output = {
        "config_sha256": digest, "dataset_sha256": development.data_sha256, "split_id": development.split_id,
        "partitions": development.partitions, "development_rows": len(development.features),
        "development_groups": int(development.groups.nunique()), "study_elapsed_seconds": perf_counter() - started,
        "studies": studies, "comparison": sorted(candidates, key=lambda row: row["pooled"]["mae"]),
        "baselines": baseline_rows, "selected_candidate_id": candidate["candidate_id"],
    }
    write_json(work / "optimization_results.json", output)
    write_json(candidate_path, candidate)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "house_prices_2023.csv")
    parser.add_argument("--phase04-results", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--candidate-output", type=Path, default=CANDIDATE_PATH)
    parser.add_argument("--use-verified-reference-gate", action="store_true")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    freeze = args.work_dir / "protocol_frozen.json"
    reference = args.work_dir / "reference_gate.json"
    if args.use_verified_reference_gate:
        protocol = json.loads(freeze.read_text(encoding="utf-8"))
        config, digest = load_optimization_config(expected_hash=protocol["sha256"])
        references = json.loads(reference.read_text(encoding="utf-8"))
    else:
        config, digest = load_optimization_config()
        write_json(freeze, {"sha256": digest, "config": config})
    development, previous, archive = load_inputs(config, args.phase04_results, args.dataset)
    if not args.use_verified_reference_gate:
        references = {"config_sha256": digest, **reproduce_references(development, previous, archive, config)}
        write_json(reference, references)
    output = run_optimization(development, previous, archive, references, config,
                              digest, args.work_dir, args.candidate_output)
    print(f"Frozen candidate: {output['selected_candidate_id']}", flush=True)


if __name__ == "__main__":
    main()
