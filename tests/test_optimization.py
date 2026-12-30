from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import optuna
import pandas as pd

from src.benchmark import build_model, read_protocol
from src.evaluation import segment_metrics
from src.optimization import (
    CONFIG_PATH, build_fold_cache, complete_fold_metrics, constant_segment_r2,
    constructor_parameters, evaluate, freeze_candidate, load_optimization_config,
    merge_parameters, run_optimization, sample_parameters, select_candidate,
    validate_development, validate_frozen_candidate, verify_trial,
)
from src.preprocessing import FEATURE_COLUMNS
from src.preprocessing_validation import VerifiedDevelopment


def development_fixture():
    folds = [1, 2, 3, 4, 4, 5, 5, 5]
    index = pd.Index([9, 50, 12, 24, 40, 3, 110, 89])
    features = pd.DataFrame([
        ("House", "Only validation city" if fold == 1 else "City", "Park", float(i + 1), i % 2, i % 3)
        for i, fold in enumerate(folds)
    ], index=index, columns=FEATURE_COLUMNS)
    y = pd.Series([100.0 + i for i in range(len(folds))], index=index)
    groups = pd.Series([f"group-{i}" for i in index], index=index)
    return VerifiedDevelopment(features, pd.Series(folds, index=index), "data", "split",
                               {"development": (8, 8)}, [], target=y, groups=groups)


class OptimizationContractTests(unittest.TestCase):
    def setUp(self):
        self.config, self.digest = load_optimization_config()

    def test_frozen_protocol_rejects_a_changed_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_bytes(CONFIG_PATH.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_optimization_config(path, expected_hash=self.digest)

    def test_dataset_split_and_failed_reference_gate_are_rejected(self):
        data = development_fixture()
        config = {**self.config, "dataset_sha256": data.data_sha256, "split_id": data.split_id,
                  "development_rows": len(data.features)}
        validate_development(data, config)
        for field in ("data_sha256", "split_id"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "frozen dataset"):
                validate_development(replace(data, **{field: "other"}), config)
        with self.assertRaisesRegex(ValueError, "reference gate"):
            run_optimization(data, {}, {}, {"config_sha256": "other"}, config, self.digest, Path("."))

    def test_both_parameter_maps_preserve_fixed_values_and_library_settings(self):
        for family, spec in self.config["families"].items():
            with self.subTest(family=family):
                values = {name: bounds["low"] for name, bounds in spec["search"].items()}
                sampled = sample_parameters(optuna.trial.FixedTrial(values), spec)
                self.assertEqual(sampled, values)
                effective = merge_parameters(spec, sampled)
                self.assertEqual(effective, {**spec["fixed"], **values})
                model = build_model(family, constructor_parameters(family, effective))
                for name, value in effective.items():
                    if name == "missing":
                        self.assertTrue(np.isnan(model.get_params()[name]))
                    else:
                        self.assertEqual(model.get_params()[name], value)
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    merge_parameters(spec, {**sampled, **spec["fixed"]})
                count = "iterations" if family == "catboost" else "n_estimators"
                with self.assertRaisesRegex(ValueError, "integer step"):
                    merge_parameters(spec, {**sampled, count: values[count] + 1})

    def test_original_can_win_and_equivalence_prefers_native_representation(self):
        cat = {"id": "E08", "kind": "original", "family": "catboost",
               "effective_parameters": {"iterations": 400, "depth": 6}, "pooled": {"mae": 100.}}
        tuned = {"id": "cat-tuned", "kind": "optimized", "family": "catboost",
                 "effective_parameters": {"iterations": 700, "depth": 8}, "pooled": {"mae": 104.}}
        xgb = {"id": "E06", "kind": "original", "family": "xgboost",
               "effective_parameters": {"n_estimators": 300, "max_depth": 6}, "pooled": {"mae": 99.5}}
        winner, equivalent = select_candidate([tuned, xgb, cat], self.config)
        self.assertEqual(winner["id"], "E08")
        self.assertEqual(set(equivalent), {"E06", "E08"})
        tuned["pooled"]["mae"] = 97.
        self.assertEqual(select_candidate([cat, tuned, xgb], self.config)[0]["id"], "cat-tuned")

    def test_frozen_candidate_validates_complete_original_and_optimized_parameters(self):
        prior, _ = read_protocol()
        original = next(row for row in prior["experiments"] if row["id"] == "E08")
        environment = {"python": "synthetic", "packages": {"catboost": "1.2.10"}}
        spec = self.config["families"]["catboost"]
        for kind, params in (
            ("original", original["params"]),
            ("optimized", merge_parameters(spec, {k: v["low"] for k, v in spec["search"].items()})),
        ):
            row = {"id": kind, "family": "catboost", "kind": kind,
                   "effective_parameters": params, "pooled": {"mae": 100.}}
            candidate = freeze_candidate(row, [kind], self.config, self.digest, environment)
            validate_frozen_candidate(candidate, self.config, self.digest, prior)
            with self.assertRaisesRegex(ValueError, "modeling contract"):
                validate_frozen_candidate({**candidate, "split_id": "tampered"}, self.config, self.digest, prior)
            changed = {**candidate, "effective_hyperparameters": {**params, "thread_count": 8}}
            with self.assertRaisesRegex(ValueError, "parameters"):
                validate_frozen_candidate(changed, self.config, self.digest, prior)


class FoldObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.data = development_fixture()
        self.config, _ = load_optimization_config()

    def test_trial_uses_fold_local_inputs_and_pooled_objective_in_index_order(self):
        folds_seen = []

        def predict(experiment, X_train, y_train, groups, X_val, cap):
            fold = int(self.data.cv_fold.loc[X_val.index[0]])
            self.assertTrue(X_train.index.equals(self.data.features.index[self.data.cv_fold.ne(fold)]))
            self.assertTrue(X_train.index.equals(y_train.index) and X_train.index.equals(groups.index))
            folds_seen.append(fold)
            values = self.data.target.loc[X_val.index].to_numpy() + fold
            return values, {"training_seconds": 0., "prediction_seconds": 0.}

        with patch("src.optimization.fit_predict_fold", side_effect=predict):
            report = evaluate(self.data, "catboost", {"thread_count": 4}, "synthetic", self.config)
        self.assertEqual(folds_seen, [1, 2, 3, 4, 5])
        self.assertEqual(report["oof_rows"], 8)
        self.assertEqual(report["pooled"]["mae"], (1+2+3+4+4+5+5+5)/8)
        config = {**self.config, "development_rows": len(self.data.target)}
        record = {"state": "COMPLETE", "error": None, "result": report, "objective": report["pooled"]["mae"]}
        verify_trial(record, config)
        with self.assertRaisesRegex(ValueError, "completed trial"):
            verify_trial({**record, "state": "FAIL", "error": "synthetic"}, config)
        with self.assertRaisesRegex(ValueError, "full, disjoint"):
            verify_trial({**record, "result": {**report, "folds": report["folds"][:-1]}}, config)
        with self.assertRaisesRegex(ValueError, "pooled OOF MAE"):
            verify_trial({**record, "objective": 3.0}, config)

    def test_each_trial_requires_complete_oof_alignment_and_finite_values(self):
        y = self.data.target
        folds = [{"fold": fold, "validation_rows": int(self.data.cv_fold.eq(fold).sum())}
                 for fold in range(1, 6)]
        with self.assertRaisesRegex(ValueError, "all five"):
            complete_fold_metrics(y.copy(), y, folds[:-1])
        with self.assertRaisesRegex(ValueError, "index"):
            complete_fold_metrics(y.iloc[::-1], y, folds)
        bad = y.copy()
        bad.iloc[0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            complete_fold_metrics(bad, y, folds)

    def test_fold_cache_excludes_validation_categories_and_respects_memory_guard(self):
        cache, size = build_fold_cache(self.data, "xgboost", 1024 * 1024)
        complete = cache[1]
        self.assertGreater(size, 0)
        self.assertEqual(complete.training.shape[1], 6)
        self.assertEqual(complete.validation[:, 3:].nnz, 1)
        self.assertNotIn(complete.validation_index[0], complete.train_index)
        with self.assertRaisesRegex(MemoryError, "Fold cache size"):
            build_fold_cache(self.data, "xgboost", 1)
        cache[1] = cache[2]
        with self.assertRaisesRegex(ValueError, "Cached feature rows"):
            evaluate(self.data, "xgboost", {}, "synthetic", self.config, cache=cache)

    def test_constant_or_single_row_segment_r2_is_not_reported(self):
        y = pd.Series([2., 2., 3., 4., 5.])
        metadata = pd.DataFrame({"group_id": ["a", "b", "c", "d", "e"],
                                 "city": ["constant", "constant", "single", "varied", "varied"]})
        rows = constant_segment_r2(metadata, y, segment_metrics(metadata, y, y))
        by_label = {row["segment"]: row["r2"] for row in rows}
        self.assertEqual(by_label, {"constant": None, "single": None, "varied": 1.0})


if __name__ == "__main__":
    unittest.main()
