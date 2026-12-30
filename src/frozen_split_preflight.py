"""Run the development preflight against the authenticated historical manifest."""

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import re

import numpy as np

from .benchmark import validate_modeling_input
from .environment_preflight import (
    approved_inputs, compare_arrays, compare_replays, replay_models, snapshot_preprocessing,
    PREPROCESSING_ATOL, PREPROCESSING_RTOL,
)
from .frozen_split_manifest import (
    HISTORICAL_ROWS, ROOT, export_frozen_split, load_frozen_development, local_path,
)
from .optimization import within_tolerance, write_json
from .preprocessing import inverse_target, transform_target


BLOCKED_PROPOSAL = "c86fcb5aa567b3a67b88420509b75c3622d8783f82771c4956b8492b6c78f0c7"
ARCHIVE_SHA256 = "27f0f0f412936e4bc7b6601a216db4ec99f579ac2393482e1c099d1afa206158"
EXPECTED_CLIPPING = {"catboost-optimized": 12, "xgboost-optimized": 16, "E08": 0, "E06": 0}
ENVIRONMENTS = ("approved", "candidate")


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def proposal_fingerprint(proposal: dict) -> str:
    canonical = json.dumps(proposal, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def verify_inputs(archive: Path):
    if file_sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("The historical Phase 05A review archive SHA-256 differs.")
    blocked = read_json(ROOT / "config/final_candidate_environment_proposal.json")
    recorded = blocked.pop("environment_proposal_fingerprint")["sha256"]
    if proposal_fingerprint(blocked) != recorded or recorded != BLOCKED_PROPOSAL:
        raise ValueError("Historical environment proposal fingerprint differs.")
    return blocked, approved_inputs(archive)


def verify_environment(name: str, blocked: dict, candidate: dict) -> dict:
    def normalized(packages):
        return {re.sub(r"[-_.]+", "-", key).lower(): value for key, value in packages.items()}

    proposed = name == "candidate"
    expected = blocked["candidate_environment"] if proposed else candidate["training_environment"]
    packages = normalized({item.metadata["Name"]: item.version for item in distributions()})
    required = normalized(expected["resolved_packages" if proposed else "packages"])
    if platform.python_version() != expected["python"] or packages != required:
        raise ValueError(f"Interpreter or package inventory differs for the {name} environment.")
    return {"python": expected["python"], "packages": packages,
            "proposal_environment_fingerprint": expected.get("fingerprint_sha256")}


def validate_manifest_split(dataset: Path, manifest: Path, work: Path) -> dict:
    left, right = (read_json(work / name / "manifest_receipt.json") for name in ENVIRONMENTS)
    public_left, public_right = ({key: value for key, value in receipt.items() if key != "environment"}
                                 for receipt in (left, right))
    passed = (public_left == public_right and public_left["manifest_sha256"] == file_sha256(manifest)
              and public_left["dataset_sha256"] == file_sha256(dataset))
    result = {"approved": left, "candidate": right, "exact_assignment_parity": passed}
    write_json(work / "manifest_split_parity.json", result)
    if not passed:
        raise ValueError("The two manifest loads did not preserve the same historical rows and folds.")
    return result


def passed_split_receipt(work: Path, environment: str, dataset: Path, manifest: Path) -> dict:
    comparison = read_json(work / "manifest_split_parity.json")
    receipt = comparison[environment]
    if (not comparison["exact_assignment_parity"] or receipt["manifest_sha256"] != file_sha256(manifest)
            or receipt["dataset_sha256"] != file_sha256(dataset)):
        raise ValueError("Manifest or dataset differs from the passed split gate.")
    return receipt


def preprocess(development, directory: Path, config: dict) -> None:
    validate_modeling_input(development)
    snapshot_preprocessing(development, directory, config)
    original = transform_target(development.target)
    log = transform_target(development.target, log=True)
    np.savez_compressed(directory / "local_development_targets.npz", original=original, log=log,
                        inverse_log=inverse_target(log, log=True))


def compare_preprocessing(work: Path, manifest: Path) -> None:
    split = read_json(work / "manifest_split_parity.json")
    if not split["exact_assignment_parity"] or split["approved"]["manifest_sha256"] != file_sha256(manifest):
        raise ValueError("Preprocessing comparison requires the approved manifest split.")
    old, new = (work / name for name in ENVIRONMENTS)
    files = ("local_preprocessing_arrays.npz", "local_development_targets.npz")
    features, targets = (compare_arrays(old / name, new / name,
                                       atol=PREPROCESSING_ATOL, rtol=PREPROCESSING_RTOL) for name in files)
    before, after = (read_json(directory / "preprocessing_summary.json") for directory in (old, new))
    passed = before == after and features["passed"] and targets["passed"]
    write_json(work / "preprocessing_parity.json", {
        "manifest_sha256": file_sha256(manifest), "preprocessing_passed": passed,
        "absolute_tolerance": PREPROCESSING_ATOL, "relative_tolerance": PREPROCESSING_RTOL,
        "feature_array_parity": features, "development_target_transformation_parity": targets,
        "dense_and_synthetic_summaries_exact": before == after, "approved_summary": before,
        "candidate_summary": after,
        "snapshot_sha256": {name: {file: file_sha256(work / name / file) for file in files}
                            for name in ENVIRONMENTS},
    })
    if not passed:
        raise ValueError("Development preprocessing parity failed.")


def compare_all_model_metrics(work: Path, config: dict, prior: dict, archived: dict) -> None:
    old, new = (work / name for name in ENVIRONMENTS)
    try:
        compare_replays(old, new, work / "model_parity.json", config, prior, archived)
    except ValueError:
        if not (work / "model_parity.json").exists():
            raise
    comparison = read_json(work / "model_parity.json")
    approved_models = {row["id"]: row for row in archived["comparison"]}
    compare = {
        "negative_count": None, "negative_rate": True, "mae_before_clip": False,
        "underprediction_rate": True, "overprediction_rate": True,
    }
    differences = []
    for row in comparison["models"]:
        identifier = row["id"]
        reference = approved_models[identifier]
        for label, approved, replayed, candidate in [
            ("pooled", reference["pooled"], row["old_pooled"], row["candidate_pooled"]),
            *((str(a["fold"]), a, b, c) for a, b, c in
              zip(reference["folds"], row["old_folds"], row["candidate_folds"], strict=True)),
        ]:
            for key, dimensionless in compare.items():
                for left, right in ((approved[key], replayed[key]), (approved[key], candidate[key]),
                                    (replayed[key], candidate[key])):
                    equal = left == right if dimensionless is None or left is None or right is None else (
                        within_tolerance(left, right, config, dimensionless=dimensionless)
                    )
                    if not equal:
                        differences.append({"model": identifier, "scope": label, "metric": key,
                                            "prior": approved[key], "approved_replay": replayed[key],
                                            "candidate_replay": candidate[key]})
                        break
        result = row["predictions"]
        if (result["rows"] != config["development_rows"] or result["different_clipping_decision"]
                or result["old_negative_count"] != EXPECTED_CLIPPING[identifier]
                or result["candidate_negative_count"] != EXPECTED_CLIPPING[identifier]):
            differences.append({"model": identifier, "metric": "row_count_or_clipping", "prediction_parity": result})
    write_json(work / "additional_metrics_parity.json", {
        "checked_metrics": list(compare), "expected_negative_counts": EXPECTED_CLIPPING,
        "differences": differences, "passed": not differences and comparison["passed"],
    })
    if differences or not comparison["passed"]:
        raise ValueError("One or more OOF, clipping or metric comparisons failed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "split", "compare-split", "preprocess",
                                         "compare-preprocessing", "replay", "compare-models"))
    parser.add_argument("--dataset", type=Path, default=ROOT / "house_prices_2023.csv")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--environment", choices=ENVIRONMENTS)
    args = parser.parse_args()
    work, manifest = local_path(args.work), local_path(args.manifest)
    blocked, (config, prior, candidate, archived) = verify_inputs(args.archive)
    name = args.environment
    if args.stage in ("export", "split", "preprocess", "replay"):
        if name is None:
            parser.error(f"{args.stage} requires --environment")
        environment = verify_environment(name, blocked, candidate)
    if args.stage == "export":
        if name != "approved":
            parser.error("Manifest export requires --environment approved.")
        print("Manifest SHA-256", export_frozen_split(args.dataset, manifest, HISTORICAL_ROWS), flush=True)
    elif args.stage == "compare-split":
        validate_manifest_split(args.dataset, manifest, work)
    elif args.stage == "compare-preprocessing":
        compare_preprocessing(work, manifest)
    elif args.stage == "compare-models":
        compare_all_model_metrics(work, config, prior, archived)
    else:
        directory = work / name
        verified = None
        if args.stage != "split":
            verified = passed_split_receipt(work, name, args.dataset, manifest)
        if args.stage == "replay":
            gate = read_json(work / "preprocessing_parity.json")
            if not gate["preprocessing_passed"] or gate["manifest_sha256"] != verified["manifest_sha256"]:
                raise ValueError("Model replay requires passing frozen split and preprocessing gates.")
            for filename, digest in gate["snapshot_sha256"][name].items():
                if file_sha256(directory / filename) != digest:
                    raise ValueError("The verified preprocessing snapshot changed.")
        development, receipt = load_frozen_development(args.dataset, manifest, HISTORICAL_ROWS,
                                                       include_modeling=args.stage != "split")
        receipt["environment"] = environment
        if args.stage == "split":
            directory.mkdir(parents=True, exist_ok=False)
            write_json(directory / "manifest_receipt.json", receipt)
        else:
            if receipt != verified:
                raise ValueError("Manifest assignments or environment differ from the passed split gate.")
            if args.stage == "preprocess":
                if (directory / "preprocessing_summary.json").exists():
                    raise FileExistsError("A preprocessing snapshot already exists.")
                preprocess(development, directory, config)
            else:
                if (directory / "model_replays.json").exists():
                    raise FileExistsError("A model replay already exists.")
                replay_models(development, config, prior, archived, directory)


if __name__ == "__main__":
    main()
