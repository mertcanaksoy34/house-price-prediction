from dataclasses import replace
from decimal import Decimal
import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from xgboost import DMatrix

from src import benchmark, preprocessing_validation
from src.data import LoadedData, SalesData
from src.evaluation import assign_oof, complete_oof, original_predictions, prediction_metrics, price_metrics
from src.preprocessing import FEATURE_COLUMNS, prepare_features
from src.preprocessing_validation import VerifiedDevelopment
from src.split import build_split


def property_rows(size):
    return pd.DataFrame([
        ("House", "North City", "Central", Decimal(i + 2), i % 3, i % 4)
        for i in range(size)
    ], columns=FEATURE_COLUMNS)


def development_fixture():
    X = property_rows(15)
    y = pd.Series(1000.0 + 200 * np.arange(len(X)), index=X.index)
    groups = pd.Series([f"group-{i}" for i in range(len(X))], index=X.index)
    folds = pd.Series(1 + np.arange(len(X)) % 5, index=X.index)
    return VerifiedDevelopment(X, folds, "a" * 64, "synthetic", {}, [], target=y, groups=groups)


class DevelopmentTests(unittest.TestCase):
    def test_aligned_modeling_interface_rejects_metadata_and_shifted_indexes(self):
        data = development_fixture()
        benchmark.validate_modeling_input(data)
        for field in ("target", "groups", "cv_fold"):
            misaligned = getattr(data, field).iloc[::-1]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "aligned index"):
                benchmark.validate_modeling_input(replace(data, **{field: misaligned}))
        with self.assertRaisesRegex(ValueError, "ordered feature allowlist"):
            benchmark.validate_modeling_input(replace(data, features=data.features.assign(group_id=data.groups)))
        with self.assertRaisesRegex(ValueError, "ordered feature allowlist"):
            benchmark.validate_modeling_input(replace(data, features=data.features.iloc[:, ::-1]))

    def test_repeated_group_in_different_folds_is_rejected(self):
        data = development_fixture()
        groups = data.groups.copy()
        groups.iloc[1] = groups.iloc[0]
        with self.assertRaisesRegex(ValueError, "spans multiple validation folds"):
            benchmark.validate_modeling_input(replace(data, groups=groups))

    def test_verified_loader_excludes_holdout_target_features_and_groups(self):
        frame = property_rows(15).assign(price=Decimal(120), group_id=[f"g{i:02}" for i in range(15)])
        data_hash = "a" * 64
        split = build_split(frame["group_id"], data_hash)
        holdout = split.assignment["partition"].eq("holdout")
        frame.loc[holdout, "price"] = Decimal("1e999")
        frame.loc[holdout, "property_type"] = None
        folds = split.assignment.loc[~holdout, "cv_fold"]
        sizes = tuple((int(folds.eq(fold).sum()), int(folds.eq(fold).sum())) for fold in range(1, 6))
        with patch.multiple(preprocessing_validation, EXPECTED_DATA_SHA256=data_hash,
                            EXPECTED_SPLIT_ID=split.split_id, EXPECTED_SCOPE_COUNTS={},
                            EXPECTED_PARTITIONS={"development": (12, 12), "holdout": (3, 3)},
                            EXPECTED_VALIDATION_SIZES=sizes), \
             patch.object(preprocessing_validation, "load_house_data",
                          return_value=LoadedData(frame, data_hash, 0)), \
             patch.object(preprocessing_validation, "prepare_sales",
                          return_value=SalesData(frame, {}, {})):
            data = preprocessing_validation.load_verified_development("synthetic.csv", include_modeling=True)
        benchmark.validate_modeling_input(data)
        self.assertTrue(data.features.index.equals(frame.index[~holdout]))
        self.assertEqual(data.target.tolist(), [120.0] * 12)
        self.assertFalse(set(data.groups) & set(frame.loc[holdout, "group_id"]))


class BaselineTests(unittest.TestCase):
    def test_global_median_uses_only_training_rows_per_fold(self):
        data = development_fixture()
        experiment = {"family": "global_median", "params": {}, "target": "original"}
        for fold in range(1, 6):
            train = data.cv_fold.ne(fold)
            pred, _ = benchmark.fit_predict_fold(
                experiment, data.features.loc[train], data.target.loc[train], data.groups.loc[train],
                data.features.loc[~train], 1024,
            )
            self.assertEqual(pred.tolist(), [float(np.median(data.target.loc[train]))] * 3)

    def test_hierarchical_fallback_counts_distinct_training_groups(self):
        locations = [("North", "Park", "House", 100+i, f"park-{i}") for i in range(5)]
        locations += [("North", "Other", "House", 200+i, f"other-{i}") for i in range(5)]
        locations += [("North", "Single", "House", 900, "one-group")] * 5
        locations += [("South", "Beach", "Flat", 300+i, f"flat-{i}") for i in range(5)]
        train = pd.DataFrame(locations, columns=["city", "city_location", "property_type", "target", "group_id"])
        val = pd.DataFrame([
            ("North", "Park", "House"), ("North", "Single", "House"),
            ("New", "New", "Flat"), ("New", "New", "Unknown"),
        ], columns=["city", "city_location", "property_type"])
        levels = [["city_location", "property_type"], ["city", "property_type"], ["property_type"], []]
        tables, fallback = benchmark.fit_geographic_medians(train, train["target"], train["group_id"], 5, levels)
        predictions, usage = benchmark.predict_geographic_medians(val, tables, fallback)
        expected = [102, train.loc[train["city"].eq("North"), "target"].median(), 302, train["target"].median()]
        np.testing.assert_array_equal(predictions, expected)
        self.assertEqual([row["rows"] for row in usage], [1, 1, 1, 1])
        self.assertNotIn(("Single", "House"), tables[0][1].index)


class OOFTests(unittest.TestCase):
    def test_oof_alignment_coverage_and_duplicate_checks(self):
        actual = pd.Series([100., 200., 400.], index=[16, 2, 40])
        oof = pd.Series(np.nan, index=actual.index)
        assign_oof(oof, pd.Index([2, 40]), pd.Series([210., 390.], index=[2, 40]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            complete_oof(oof, actual)
        with self.assertRaisesRegex(ValueError, "already predicted"):
            assign_oof(oof, pd.Index([2]), pd.Series([1.], index=[2]))
        with self.assertRaisesRegex(ValueError, "duplicated or misaligned"):
            assign_oof(oof, pd.Index([16, 16]), pd.Series([1., 2.], index=[16, 16]))
        with self.assertRaisesRegex(ValueError, "misaligned"):
            assign_oof(oof, pd.Index([16]), pd.Series([1.], index=[40]))
        assign_oof(oof, pd.Index([16]), pd.Series([105.], index=[16]))
        np.testing.assert_array_equal(complete_oof(oof, actual), [105., 210., 390.])

    def test_scale_policy_rejects_bad_predictions_and_diagnoses_negative_clipping(self):
        original = np.array([-0.5, 120., 260.])
        np.testing.assert_allclose(original_predictions(np.log1p(original), log=True), original)
        np.testing.assert_array_equal(original_predictions(original), original)
        actual = [10., 100., 300.]
        metrics = prediction_metrics(actual, original)
        self.assertEqual(metrics["negative_count"], 1)
        self.assertAlmostEqual(metrics["negative_rate"], 1 / 3)
        self.assertAlmostEqual(metrics["mae"], 70 / 3)
        self.assertAlmostEqual(metrics["mae_before_clip"], 70.5 / 3)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                original_predictions([value])
        with self.assertRaisesRegex(ValueError, "overflows"):
            original_predictions([1000.], log=True)

    def test_metrics_match_reference_formulas(self):
        result = price_metrics([2, 4, 8], [0, 5, 10])
        logs = [math.log1p(a)-math.log1p(b) for a, b in zip([2, 4, 8], [0, 5, 10])]
        expected = {"mae": 5/3, "rmse": math.sqrt(3), "median_absolute_error": 2,
                    "r2": 1-27/56, "log_rmse": math.sqrt(sum(x*x for x in logs)/3),
                    "p90_absolute_error": 2, "median_signed_error": -1}
        for key, value in expected.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(result[key], value)


class RepresentationTests(unittest.TestCase):
    def test_folds_create_independent_estimators_and_preprocessors(self):
        data = development_fixture()
        config = {"family": "ridge", "params": {"solver": "lsqr", "alpha": 1.0}, "target": "log1p"}
        pipelines, models = [], []
        create_pipeline, create_model = benchmark.build_preprocessor, benchmark.build_model

        def record_pipeline(**kwargs):
            pipelines.append(create_pipeline(**kwargs))
            return pipelines[-1]

        def record_model(*args):
            models.append(create_model(*args))
            return models[-1]

        with patch.object(benchmark, "build_preprocessor", side_effect=record_pipeline), \
             patch.object(benchmark, "build_model", side_effect=record_model):
            for fold in range(1, 6):
                train = data.cv_fold.ne(fold)
                predictions, _ = benchmark.fit_predict_fold(
                    config, data.features.loc[train], data.target.loc[train], data.groups.loc[train],
                    data.features.loc[~train], 1024,
                )
                self.assertEqual(original_predictions(predictions, log=True).shape, (3,))
        self.assertEqual(len({id(model) for model in models}), 5)
        self.assertEqual(len({id(pipeline) for pipeline in pipelines}), 5)

    def test_xgboost_dense_valid_zero_is_stored_and_nan_is_missing(self):
        sparse = csr_matrix([[0., 1., 0.], [2., 0., 3.]])
        dense = benchmark.dense_xgboost(sparse, max_bytes=24)
        self.assertEqual(dense.dtype, np.float32)
        np.testing.assert_array_equal(dense, [[0., 1., 0.], [2., 0., 3.]])
        observed = DMatrix(dense, missing=np.nan, nthread=1)
        dense[0, 0] = np.nan
        missing = DMatrix(dense, missing=np.nan, nthread=1)
        self.assertEqual(observed.num_nonmissing(), 6)
        self.assertEqual(missing.num_nonmissing(), 5)
        with self.assertRaisesRegex(MemoryError, "above"):
            benchmark.dense_xgboost(sparse, max_bytes=23)

    def test_unseen_uses_fold_training_city_location_pairs(self):
        train = property_rows(2)
        val = train.copy()
        val.loc[0, "city"] = " north  CITY "
        val.loc[1, "city"] = "South City"
        result = benchmark.mark_unseen_locations(prepare_features(train), prepare_features(val))
        self.assertEqual(result.tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
